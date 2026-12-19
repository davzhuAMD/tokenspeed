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
from tokenspeed_kernel.ops.attention.prologue.types import KVCacheFormat
from tokenspeed_kernel.platform import ArchVersion, CapabilityRequirement
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import format_signatures

try:
    from tokenspeed_kernel_amd.ops.gfx950.moe.relu2_routes import (
        Relu2ScaleLayout,
        Relu2WeightLayout,
    )
    from tokenspeed_kernel_amd.ops.gfx950.monokernel.ergo import layer as _ergo_layer
except ImportError:
    _ergo_layer = None


if _ergo_layer is not None:
    _ERGO_GFX950 = CapabilityRequirement(
        min_arch_version=ArchVersion(9, 5),
        max_arch_version=ArchVersion(9, 5),
        vendors=frozenset({"amd"}),
    )
    # The rows of the split's launches (the served op), a compile-time row
    # count, and the group size the stages are written for (attention TP8,
    # routed experts EP8).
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
    ) -> tuple[Any, int, frozenset[int]]:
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
            # "rows" or "tiles": the scales' order, as relu2_moe_routes or
            # relu2_moe_routes_tiled_scales reads them.
            expert_scale_layout=Relu2ScaleLayout(t["expert_scale_layout"]),
            # "rows" or "blocks": the packed weights' order, as
            # relu2_moe_routes(_tiled_scales) or
            # relu2_moe_routes_weight_blocks reads them.
            expert_weight_layout=Relu2WeightLayout(t["expert_weight_layout"]),
            # The back launch runs the expert projections itself (BLOCKS
            # weights, TILES scales) instead of the split's two launches.
            experts_in_launch=bool(t["experts_in_launch"]),
            expert_gain=t["expert_output_norm"],
            shared_gain=t["shared_gain"],
            post_ffn_gain=t["post_ffn_gain"],
            ffn_branch=t["ffn_branch"],
            ffn_stream=t["ffn_stream"],
            front=_front(t["next_front"]),
        )
        # One scratch serves the split's launches of every row count up to
        # max_rows. Its size depends on the rows, not on how they chain.
        scratch_pairs = max(
            _ergo_layer.front_plan(rows=rows, chain=1, check_parity=False).scratch_pairs
            for rows in range(1, max_rows + 1)
        )
        # The back launch folds the next layer's attention front at the row
        # counts where that is the regular path's bits.
        front_rows = (
            frozenset()
            if weights.front is None
            else frozenset(r for r in _ergo_layer.FRONT_FOLD_ROWS if r <= max_rows)
        )
        return weights, scratch_pairs, front_rows

    def _front_cache(cache):
        """The launch's view of the next layer's cache target
        (``ErgoFront.cache``), or None. It writes native BF16 and unit-scale
        FP8 (E4M3) rows only."""
        if cache is None:
            return None
        if (
            cache.format not in (KVCacheFormat.NATIVE, KVCacheFormat.FP8)
            or cache.k_cache.dtype not in _ergo_layer.FRONT_CACHE_DTYPES
        ):
            raise ValueError(
                "the launch writes native BF16 and unit-scale FP8 KV caches only, "
                f"not {cache.format.name} ({cache.k_cache.dtype})"
            )
        return _ergo_layer.FrontCache(
            k_cache=cache.k_cache, v_cache=cache.v_cache, slots=cache.slots
        )

    def _front(next_front: dict[str, Any] | None):
        """The next layer's packed attention front, or None."""
        if next_front is None:
            return None
        return _ergo_layer.pack_front(
            qkv=next_front["qkv"],
            q_norm=next_front["q_norm"],
            k_norm=next_front["k_norm"],
            cos_sin=next_front["cos_sin"],
            neox=next_front["neox"],
        )

    @register_kernel(
        "monokernel",
        "ergo_layer_buffers",
        name="gluon_ergo_layer_buffers_gfx950",
        solution="gluon",
        capability=_ERGO_GFX950,
        signatures=format_signatures("h", "dense", {torch.bfloat16}),
        priority=Priority.SPECIALIZED,
        traits=_ERGO_TRAITS,
    )
    def gluon_ergo_layer_buffers_gfx950(*, max_rows: int, device: torch.device) -> Any:
        return _ergo_layer.split_buffers(max_rows, device)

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
        buffers: Any,
        front: Any,
        compile_only: bool,
    ) -> None:
        # Serving runs the half as two launches (layer.py: the split) around
        # the regular path's expert projections, which outpace the single
        # launch's expert stages at every measured row count but one row: the
        # front launch writes the projections' inputs and route table into
        # the persistent buffers and the back launch reads their routes. A
        # layer packed with experts_in_launch runs as one launch with the
        # projections in it (layer.fused_plan).
        rows = z.shape[0]
        hand_off = buffers.head(rows)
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
        front_outputs = (
            None
            if front is None
            else _ergo_layer.FrontOutputs(
                positions=front.positions,
                q=front.q,
                k=front.k,
                v=front.v,
                cache=_front_cache(front.cache),
            )
        )
        if weights.experts_in_launch:
            _ergo_layer.launch_gluon_ergo_layer_fused_gfx950(
                weights,
                z=z,
                h=h,
                h_out=h_out,
                a_out=a_out,
                next_gain=next_gain,
                buffers=hand_off,
                front_outputs=front_outputs,
                **common,
            )
            return
        _ergo_layer.launch_gluon_ergo_layer_front_gfx950(
            weights, z=z, h=h, buffers=hand_off, **common
        )
        if compile_only:
            # Compile the expert projections too, so no rank compiles them
            # between its two launches while its peers poll. An empty route
            # table gives them no tile.
            hand_off.expert_starts.zero_()
            hand_off.tile_ends.zero_()
        _ergo_layer.launch_split_experts_gfx950(weights, hand_off)
        _ergo_layer.launch_gluon_ergo_layer_back_gfx950(
            weights,
            buffers=hand_off,
            h_out=h_out,
            a_out=a_out,
            next_gain=next_gain,
            front_outputs=front_outputs,
            **common,
        )
