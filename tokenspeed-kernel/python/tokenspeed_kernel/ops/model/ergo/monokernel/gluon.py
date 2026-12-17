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

"""Shims that register the AMD Gluon Ergo monokernel."""

from __future__ import annotations

from typing import Any

import torch
from tokenspeed_kernel.platform import ArchVersion, CapabilityRequirement
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import format_signatures

try:
    from tokenspeed_kernel_amd.ops.gfx950.monokernel.ergo import layer as _ergo_layer
    from tokenspeed_kernel_amd.ops.gfx950.monokernel.ergo.dims import (
        RMS_EPS as _ERGO_RMS_EPS,
    )
except ImportError:
    _ergo_layer = None


if _ergo_layer is not None:
    _ERGO_GFX950 = CapabilityRequirement(
        min_arch_version=ArchVersion(9, 5),
        max_arch_version=ArchVersion(9, 5),
        vendors=frozenset({"amd"}),
    )
    # The rows of a launch, a compile-time row count, and the group size the
    # stages are written for (attention TP8, routed experts EP8).
    _ERGO_TRAITS = {
        "rows": frozenset(range(1, _ergo_layer.MAX_ROWS + 1)),
        "world": frozenset({8}),
    }

    @register_kernel(
        "monokernel",
        "ergo_layer_prepare",
        name="gluon_ergo_layer_prepare_gfx950",
        solution="gluon",
        capability=_ERGO_GFX950,
        signatures=format_signatures("h", "dense", {torch.bfloat16}),
        priority=Priority.SPECIALIZED,
        traits=_ERGO_TRAITS,
    )
    def gluon_ergo_layer_prepare_gfx950(
        *, tensors: dict[str, Any], max_rows: int, rank: int
    ) -> tuple[Any, int]:
        t = tensors
        local = int(_ergo_layer.LOCAL_EXPERTS)
        if t["expert_start"] != rank * local:
            raise ValueError(
                f"experts: rank {rank} holds experts {rank * local} .. under "
                f"EP8, not from {t['expert_start']}"
            )
        weights = _ergo_layer.pack_layer(
            rank=rank,
            o_proj=t["o_proj"],
            post_attn_gain=t["post_attn_gain"],
            attn_branch=t["attn_branch"],
            attn_stream=t["attn_stream"],
            ffn_gain=t["ffn_gain"],
            router=t["router"],
            router_bias=t["router_bias"],
            routed_scaling=t["routed_scaling"],
            shared_up=t["shared_up"],
            shared_down=t["shared_down"],
            expert_up=t["up_proj"],
            expert_up_scale=t["up_proj_scale"],
            expert_down=t["down_proj"],
            expert_down_scale=t["down_proj_scale"],
            expert_gain=t["expert_output_norm"],
            shared_gain=t["shared_gain"],
            post_ffn_gain=t["post_ffn_gain"],
            ffn_branch=t["ffn_branch"],
            ffn_stream=t["ffn_stream"],
        )
        # One scratch serves launches of every row count up to max_rows. Its
        # size depends on the rows, not on how they chain.
        scratch_pairs = max(
            _ergo_layer.layer_plan(rows=rows, chain=1, check_parity=False).scratch_pairs
            for rows in range(1, max_rows + 1)
        )
        return weights, scratch_pairs

    def _routed_local_sum(weights, x, ids, route_weights, out) -> None:
        """The regular path's EP8 experts on the front launch's FFN input and
        top-8: this rank's FP32 routed local sum into ``out``."""
        # Imported here: the regular MoE ops come from the kernel package.
        from tokenspeed_kernel.ops.moe import expert_norm_combine, relu2_moe_routes

        up, up_scale, down, down_scale, gain = weights.experts
        start = weights.rank * int(_ergo_layer.LOCAL_EXPERTS)
        ids = ids.long()
        expert_norm_combine(
            relu2_moe_routes(
                x,
                ids,
                start,
                up,
                down,
                up_scale,
                down_scale,
                output_dtype=torch.bfloat16,
            ),
            ids,
            route_weights,
            gain,
            start,
            float(_ERGO_RMS_EPS.value),
            out=out,
        )

    @register_kernel(
        "monokernel",
        "ergo_layer_decode",
        name="gluon_ergo_layer_gfx950",
        solution="gluon",
        capability=_ERGO_GFX950,
        signatures=format_signatures("h", "dense", {torch.bfloat16}),
        priority=Priority.SPECIALIZED,
        traits=_ERGO_TRAITS,
    )
    def gluon_ergo_layer_gfx950(
        *,
        weights: Any,
        z: torch.Tensor,
        h: torch.Tensor,
        h_out: torch.Tensor,
        a_out: torch.Tensor,
        next_gain: torch.Tensor,
        scratch: torch.Tensor,
        step: torch.Tensor,
        bases: torch.Tensor,
        layer_index: int,
        chain: int,
        compile_only: bool,
    ) -> None:
        # Serving runs the half as two launches around the regular path's
        # experts (layer.py: the split), which outpace the in-launch expert
        # stages at every measured row count but one row.
        rows, hidden, top_k = z.shape[0], int(_ergo_layer.HIDDEN), 8
        device = z.device
        x = torch.empty(rows, hidden, dtype=torch.bfloat16, device=device)
        ids = torch.empty(rows, top_k, dtype=torch.int32, device=device)
        route_weights = torch.empty(rows, top_k, dtype=torch.float32, device=device)
        routed = torch.empty(rows, hidden, dtype=torch.float32, device=device)
        common = dict(
            scratch=scratch,
            step=step,
            peer_bases=bases,
            layer=layer_index,
            chain=chain,
            trace_buf=None,
            stuck_rec=None,
            # Serving's launches alternate parity by construction: layers
            # 1-62 launch each decode step (an even count), so the next
            # step's layer 1 follows layer 62 on the other copy.
            check_parity=False,
            compile_only=compile_only,
        )
        _ergo_layer.launch_gluon_ergo_layer_front_gfx950(
            weights,
            z=z,
            h=h,
            x_out=x,
            ids_out=ids,
            weights_out=route_weights,
            **common,
        )
        if compile_only:
            # Compile the regular experts' kernels too, on inputs of these
            # shapes, so no rank compiles them between its two launches
            # while its peers poll.
            x.zero_()
            ids.zero_()
            route_weights.zero_()
        _routed_local_sum(weights, x, ids, route_weights, routed)
        _ergo_layer.launch_gluon_ergo_layer_back_gfx950(
            weights,
            routed=routed,
            h_out=h_out,
            a_out=a_out,
            next_gain=next_gain,
            **common,
        )
