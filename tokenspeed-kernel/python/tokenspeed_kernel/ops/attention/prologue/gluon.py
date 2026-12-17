# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Gluon GQA prologue for gfx950 (Ergo's attention prologue)."""

from __future__ import annotations

import torch
from tokenspeed_kernel.ops.attention.prologue.types import (
    BOOLS,
    ROPE_STYLES,
    GQAPrologueOutput,
    HeadKVCache,
    HeadNorm,
    RopeStyle,
    Rotary,
)
from tokenspeed_kernel.ops.tuning import is_warming_up
from tokenspeed_kernel.platform import (
    ArchVersion,
    CapabilityRequirement,
    current_platform,
)
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import format_signatures

if current_platform().is_amd:
    from tokenspeed_kernel_amd.ops.gfx950.attention.gqa_prologue import (
        GQA_PROLOGUE_HEAD_DIMS,
        launch_gluon_gqa_prologue_gfx950,
    )

    @register_kernel(
        "attention",
        "gqa_prologue",
        name="gluon_gqa_prologue_gfx950",
        solution="gluon",
        features=frozenset({"materialized_qk_norm"}),
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(9, 5),
            max_arch_version=ArchVersion(9, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=format_signatures(("q",), "dense", {torch.bfloat16}),
        priority=Priority.SPECIALIZED,
        # The cases where it rounds as the Triton and composite solutions do:
        # no norm or a materialized one (a fused norm's statistic follows the
        # Triton kernel's tile), whole-head RoPE, BF16 or unit-scale FP8 caches.
        traits={
            "head_dim": frozenset(GQA_PROLOGUE_HEAD_DIMS),
            "has_norm": BOOLS,
            "fused_qk_norm": frozenset({False}),
            "relative_norm": frozenset({False}),
            "kv_conv": frozenset({"none"}),
            "kv_format": frozenset({"native", "fp8"}),
            "kv_convert": frozenset({False}),
            "fp8_query": frozenset({False}),
            "mrope": frozenset({False}),
            "partial_rotary": frozenset({False}),
            "return_kv": BOOLS,
            "rope_style": ROPE_STYLES,
        },
    )
    def gluon_gqa_prologue_gfx950(
        *,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        norm: HeadNorm | None,
        rotary: Rotary | None,
        cache: HeadKVCache,
        query_dtype: torch.dtype,
        return_kv: bool,
        enable_pdl: bool,
    ) -> GQAPrologueOutput:
        """Normalize, rotate and write one GQA layer's heads in one Gluon
        launch, with the Triton solution's bytes."""
        if enable_pdl:
            raise ValueError("the gfx950 GQA prologue has no programmatic launch")
        if query_dtype != q.dtype:
            raise ValueError("the gfx950 GQA prologue returns the query in q's dtype")
        # Rows a projection already normalized and rotated need no query copy;
        # only the slotted K/V heads are written.
        prepared = norm is None and rotary is None
        num_tokens = q.shape[0]
        num_kv_heads, head_dim = cache.k_cache.shape[-2], cache.head_dim
        num_q_heads = q.shape[1:].numel() // head_dim
        q_out = (
            q.flatten(1)
            if prepared
            else torch.empty(
                (num_tokens, num_q_heads * head_dim), dtype=q.dtype, device=q.device
            )
        )
        if prepared:
            k_out = k
        elif return_kv:
            k_out = torch.empty(
                (num_tokens, num_kv_heads * head_dim), dtype=k.dtype, device=k.device
            )
        else:
            k_out = q_out
        launch_gluon_gqa_prologue_gfx950(
            q,
            k,
            v,
            q_out,
            k_out,
            None if norm is None else norm.q_weight,
            None if norm is None else norm.k_weight,
            0.0 if norm is None else norm.weight_offset,
            0.0 if norm is None else norm.eps,
            None if rotary is None else rotary.cos_sin_cache,
            None if rotary is None else rotary.positions,
            rotary is not None and rotary.style is RopeStyle.NEOX,
            cache.k_cache,
            cache.v_cache,
            cache.slots,
            cache.slots.numel() if prepared else num_tokens,
            0 if prepared else num_q_heads,
            return_kv and not prepared,
            warm_variants=is_warming_up(),
        )
        return GQAPrologueOutput(
            q=q_out, k=k_out if return_kv else None, v=v if return_kv else None
        )
