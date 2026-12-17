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

"""Ergo's routed-experts stage for one EP8 rank (phase A: standalone launches).

The stage turns the rank's share of a decode step's routes into its FP32
partial of the routed sum, ``[rows, HIDDEN]``, the input of the FFN boundary's
reduction (AR3). For each route ``(row, slot)`` whose expert is local:

    up   = bf16(x[row] @ W_up[e]^T)                 # BF16 x, FP4 -> BF16 weights
    act  = bf16(max(up, 0) ** 2)                    # squared ReLU, not gated
    y    = bf16(act @ W_down[e]^T)
    norm = bf16(y * rsqrt(mean(y * y) + eps) * gain[e])
    partial[row] += norm * weight[row, slot]        # FP32, in slot order

These are the regular path's rounding points (``relu2_moe_routes`` with
``expert_norm_combine``): activations stay BF16 and each weight tile is
upcast from E2M1/E8M0 to exact BF16 with gfx950's scaled upcast, so no
activation is quantized. Products accumulate in FP32; their order differs
from the regular path's MFMA, so results agree within rounding, not bitwise.

Weights keep the checkpoint's linear layout: ``up [E, INTER, HIDDEN / 2]``,
``down [E, HIDDEN, INTER / 2]`` packed bytes with E8M0 scales
``[E, N, K / 32]``.

The two projections stream each selected local expert once: a program owns
one slot of the union of the rank's selected experts and one block of output
columns, and runs every route of that expert through the same weight tile
(the route loop re-reads the tile from cache, not HBM). Slots are ranked by
expert ID, so programs of selected experts come first in the grid and the
programs past the union's size exit at once. A launch serves at most
``MAX_ROUTES`` routes (``MAX_ROWS`` decode rows of ``TOP_K``).

Phase B moves these GEMVs onto the monokernel framework's tasks and
mailboxes; ``ergo_experts_stage`` is the standalone composition.
"""

from __future__ import annotations

import torch
from tokenspeed_kernel_amd._triton import gl, gluon
from tokenspeed_kernel_amd.ops.gfx950.monokernel.ergo.dims import (
    EXPERT_INTER,
    HIDDEN,
    LOCAL_EXPERTS,
    MX_BLOCK,
    RMS_EPS,
    TOP_K,
)

MAX_ROWS = 16
ROWS = gl.constexpr(MAX_ROWS)
MAX_ROUTES = gl.constexpr(MAX_ROWS * TOP_K)
# Slot table: [0] the union's size, [1 + i] slot i's expert, then per slot the
# route of each row (or -1): every row picks an expert at most once.
TABLE = 1 + LOCAL_EXPERTS.value * (1 + MAX_ROWS)
# Output columns and packed weight bytes per GEMV program step: 16 bytes of
# FP4 per lane (one buffer load) and one E8M0 scale per lane per row. 32
# columns on 4 warps measured fastest on gfx950 (8, 16, 32, 64 columns; 2, 4, 8
# warps).
BLOCK_N = gl.constexpr(32)
BLOCK_KB = gl.constexpr(1024)
GEMV_WARPS = gl.constexpr(4)
COMBINE_WARPS = gl.constexpr(16)


@gluon.constexpr_function
def _gemv_layouts(block_n, block_kb, num_warps):
    """Packed, expanded and scale layouts of one ``[block_n, K]`` weight tile."""
    rows = block_n // num_warps
    packed = gl.BlockedLayout([rows, block_kb // 64], [1, 64], [num_warps, 1], [1, 0])
    expanded = gl.BlockedLayout(
        [rows, 2 * block_kb // 64], [1, 64], [num_warps, 1], [1, 0]
    )
    # Each lane covers 32 expanded values of a row: one MXFP4 block, one scale.
    scale = gl.BlockedLayout([rows, 1], [1, 64], [num_warps, 1], [1, 0])
    return packed, expanded, scale


@gluon.jit
def ergo_experts_slots_gfx950(ids_ptr, slots_ptr, routes, expert_start):
    """Write the slot table of the union of selected local experts.

    ``slots[0]`` is the union's size, ``slots[1 + i]`` its ``i``-th expert by
    ID, and ``slots[1 + LOCAL_EXPERTS + i * ROWS + r]`` the route of row ``r``
    to that expert, or -1.
    """
    layout: gl.constexpr = gl.BlockedLayout([1, 1], [2, 32], [4, 1], [1, 0])
    route = gl.arange(0, MAX_ROUTES, layout=gl.SliceLayout(1, layout))
    expert = gl.arange(0, LOCAL_EXPERTS, layout=gl.SliceLayout(0, layout))
    ids = gl.load(ids_ptr + route, mask=route < routes, other=-1) - expert_start
    chosen = gl.sum(((ids[:, None] == expert[None, :]).to(gl.int32)), 0) > 0
    # The selected experts as a bit mask (distinct bits, so the sum is an OR).
    bit = gl.full([LOCAL_EXPERTS], 1, gl.int64, gl.SliceLayout(0, layout))
    mask = gl.sum(gl.where(chosen, bit << expert.to(gl.int64), 0), 0)
    tile: gl.constexpr = gl.BlockedLayout([1, 1], [8, 8], [4, 1], [1, 0])
    row = gl.arange(0, ROWS, layout=gl.SliceLayout(1, tile))
    slot_in_row = gl.arange(0, TOP_K, layout=gl.SliceLayout(0, tile))
    row_route = row[:, None] * TOP_K + slot_in_row[None, :]
    row_ids = (
        gl.load(ids_ptr + row_route, mask=row_route < routes, other=-1) - expert_start
    )
    seen = 0
    for e in gl.static_range(LOCAL_EXPERTS):
        hit = ((mask >> e) & 1) == 1
        route_of_row = gl.max(gl.where(row_ids == e, row_route, -1), 1)
        gl.store(
            slots_ptr + 1 + LOCAL_EXPERTS + seen * ROWS + row, route_of_row, mask=hit
        )
        gl.store(slots_ptr + 1 + seen, e, mask=hit)
        seen = seen + hit.to(gl.int32)
    gl.store(slots_ptr, seen)


@gluon.jit
def _route_gemv(
    x_ptr,
    w_ptr,
    s_ptr,
    x_row,
    col0,
    K: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_KB: gl.constexpr,
    NUM_WARPS: gl.constexpr,
):
    """FP32 ``x[x_row : x_row + K] @ W[col0 : col0 + BLOCK_N]^T`` for one route.

    ``w_ptr`` and ``s_ptr`` point at one expert's packed ``[N, K / 2]`` bytes
    and ``[N, K / 32]`` scales; offsets inside an expert fit int32.
    """
    layouts: gl.constexpr = _gemv_layouts(BLOCK_N, BLOCK_KB, NUM_WARPS)
    packed_layout: gl.constexpr = layouts[0]
    expanded_layout: gl.constexpr = layouts[1]
    scale_layout: gl.constexpr = layouts[2]
    col = col0 + gl.arange(0, BLOCK_N, layout=gl.SliceLayout(1, packed_layout))
    scale_col = col0 + gl.arange(0, BLOCK_N, layout=gl.SliceLayout(1, scale_layout))
    acc = gl.zeros([BLOCK_N], gl.float32, gl.SliceLayout(1, expanded_layout))
    for kb0 in range(0, K // 2, BLOCK_KB):
        byte = kb0 + gl.arange(0, BLOCK_KB, layout=gl.SliceLayout(0, packed_layout))
        k = 2 * kb0 + gl.arange(
            0, 2 * BLOCK_KB, layout=gl.SliceLayout(0, expanded_layout)
        )
        group = (2 * kb0) // MX_BLOCK + gl.arange(
            0, (2 * BLOCK_KB) // MX_BLOCK, layout=gl.SliceLayout(0, scale_layout)
        )
        x = gl.amd.cdna4.buffer_load(ptr=x_ptr, offsets=x_row + k).to(gl.float32)
        packed = gl.amd.cdna4.buffer_load(
            ptr=w_ptr, offsets=col[:, None] * (K // 2) + byte[None, :]
        )
        scales = gl.amd.cdna4.buffer_load(
            ptr=s_ptr, offsets=scale_col[:, None] * (K // MX_BLOCK) + group[None, :]
        )
        weight = gl.amd.cdna4.scaled_upcast(packed, scales, gl.bfloat16, axis=1)
        acc += gl.sum(weight.to(gl.float32) * x[None, :], axis=1)
    return acc


@gluon.jit
def ergo_experts_up_gfx950(
    x_ptr,
    ids_ptr,
    slots_ptr,
    w_ptr,
    s_ptr,
    act_ptr,
    routes,
    expert_start,
):
    """Squared-ReLU up projection of every local route into ``act [routes, INTER]``."""
    N_BLOCKS: gl.constexpr = EXPERT_INTER // BLOCK_N
    slot = gl.program_id(0) // N_BLOCKS
    col0 = (gl.program_id(0) % N_BLOCKS) * BLOCK_N
    if slot < gl.load(slots_ptr):
        expert = gl.load(slots_ptr + 1 + slot)
        # The expert-major weight bank exceeds int32 offsets only past one expert.
        w = w_ptr + expert.to(gl.int64) * (EXPERT_INTER * (HIDDEN // 2))
        s = s_ptr + expert.to(gl.int64) * (EXPERT_INTER * (HIDDEN // MX_BLOCK))
        layouts: gl.constexpr = _gemv_layouts(BLOCK_N, BLOCK_KB, GEMV_WARPS)
        out_col = col0 + gl.arange(0, BLOCK_N, layout=gl.SliceLayout(1, layouts[1]))
        for row in range(routes // TOP_K):
            route = gl.load(slots_ptr + 1 + LOCAL_EXPERTS + slot * ROWS + row)
            if route >= 0:
                acc = _route_gemv(
                    x_ptr,
                    w,
                    s,
                    (route // TOP_K) * HIDDEN,
                    col0,
                    HIDDEN,
                    BLOCK_N,
                    BLOCK_KB,
                    GEMV_WARPS,
                )
                # Round the projection to BF16 before squaring its positive part.
                positive = gl.maximum(acc.to(gl.bfloat16).to(gl.float32), 0.0)
                gl.store(
                    act_ptr + route * EXPERT_INTER + out_col,
                    (positive * positive).to(gl.bfloat16),
                )


@gluon.jit
def ergo_experts_down_gfx950(
    act_ptr,
    ids_ptr,
    slots_ptr,
    w_ptr,
    s_ptr,
    y_ptr,
    routes,
    expert_start,
):
    """Down projection of every local route's activation into BF16 ``y [routes, HIDDEN]``."""
    N_BLOCKS: gl.constexpr = HIDDEN // BLOCK_N
    slot = gl.program_id(0) // N_BLOCKS
    col0 = (gl.program_id(0) % N_BLOCKS) * BLOCK_N
    if slot < gl.load(slots_ptr):
        expert = gl.load(slots_ptr + 1 + slot)
        w = w_ptr + expert.to(gl.int64) * (HIDDEN * (EXPERT_INTER // 2))
        s = s_ptr + expert.to(gl.int64) * (HIDDEN * (EXPERT_INTER // MX_BLOCK))
        layouts: gl.constexpr = _gemv_layouts(BLOCK_N, BLOCK_KB, GEMV_WARPS)
        out_col = col0 + gl.arange(0, BLOCK_N, layout=gl.SliceLayout(1, layouts[1]))
        for row in range(routes // TOP_K):
            route = gl.load(slots_ptr + 1 + LOCAL_EXPERTS + slot * ROWS + row)
            if route >= 0:
                acc = _route_gemv(
                    act_ptr,
                    w,
                    s,
                    route * EXPERT_INTER,
                    col0,
                    EXPERT_INTER,
                    BLOCK_N,
                    BLOCK_KB,
                    GEMV_WARPS,
                )
                gl.store(y_ptr + route * HIDDEN + out_col, acc.to(gl.bfloat16))


@gluon.jit
def ergo_experts_combine_gfx950(
    y_ptr,
    ids_ptr,
    weights_ptr,
    gain_ptr,
    out_ptr,
    expert_start,
):
    """Normalize each local route's row and sum the weighted rows of a token.

    Each row is BF16; its FP32 mean square sets the RMSNorm, the per-expert
    gain applies in FP32 and the result rounds to BF16 before the routing
    weight. The token's FP32 partial accumulates its slots in order.
    """
    layout: gl.constexpr = gl.BlockedLayout(
        [HIDDEN // (64 * COMBINE_WARPS)], [64], [COMBINE_WARPS], [0]
    )
    token = gl.program_id(0)
    col = gl.arange(0, HIDDEN, layout=layout)
    total = gl.zeros([HIDDEN], gl.float32, layout)
    for slot in gl.static_range(TOP_K):
        route = token * TOP_K + slot
        expert = gl.load(ids_ptr + route) - expert_start
        if (expert >= 0) & (expert < LOCAL_EXPERTS):
            row = gl.load(y_ptr + route * HIDDEN + col).to(gl.float32)
            gain = gl.load(gain_ptr + expert.to(gl.int64) * HIDDEN + col)
            rstd = gl.rsqrt(gl.sum(row * row, 0) / HIDDEN + RMS_EPS)
            normalized = (row * rstd * gain).to(gl.bfloat16)
            weight = gl.load(weights_ptr + route).to(gl.float32)
            total += normalized.to(gl.float32) * weight
    gl.store(out_ptr + token * HIDDEN + col, total)


def ergo_experts_stage(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    expert_start: int,
    up: torch.Tensor,
    up_scale: torch.Tensor,
    down: torch.Tensor,
    down_scale: torch.Tensor,
    gain: torch.Tensor,
) -> torch.Tensor:
    """Return this rank's FP32 ``[rows, HIDDEN]`` partial of the routed sum.

    Args:
        x: Contiguous BF16 FFN input ``[rows, HIDDEN]``, ``rows <= MAX_ROWS``.
        topk_ids: Global expert IDs ``[rows, TOP_K]`` (int32 or int64).
        topk_weights: BF16 or FP32 routing weights ``[rows, TOP_K]``, routed
            scaling already applied.
        expert_start: Global ID of the rank's first local expert.
        up, up_scale: Local up projection bytes ``[LOCAL_EXPERTS, INTER,
            HIDDEN / 2]`` and E8M0 scales ``[LOCAL_EXPERTS, INTER, HIDDEN / 32]``.
        down, down_scale: Local down projection bytes ``[LOCAL_EXPERTS, HIDDEN,
            INTER / 2]`` and scales ``[LOCAL_EXPERTS, HIDDEN, INTER / 32]``.
        gain: FP32 per-expert output RMSNorm gains ``[LOCAL_EXPERTS, HIDDEN]``.
    """
    hidden, inter, local = HIDDEN.value, EXPERT_INTER.value, LOCAL_EXPERTS.value
    top_k, mx_block, block_n = TOP_K.value, MX_BLOCK.value, BLOCK_N.value
    rows = x.size(0)
    if not 0 < rows <= MAX_ROWS:
        raise ValueError(f"the experts stage serves 1 to {MAX_ROWS} rows, got {rows}")
    if x.shape != (rows, hidden) or x.dtype != torch.bfloat16:
        raise ValueError("x must be BF16 [rows, HIDDEN]")
    if topk_ids.shape != (rows, top_k) or topk_weights.shape != (rows, top_k):
        raise ValueError("top-k IDs and weights must be [rows, TOP_K]")
    shapes = (
        (up, (local, inter, hidden // 2), torch.uint8),
        (up_scale, (local, inter, hidden // mx_block), torch.uint8),
        (down, (local, hidden, inter // 2), torch.uint8),
        (down_scale, (local, hidden, inter // mx_block), torch.uint8),
        (gain, (local, hidden), torch.float32),
    )
    for tensor, shape, dtype in shapes:
        if tensor.shape != shape or tensor.dtype != dtype:
            raise ValueError(
                f"expected {dtype} {shape}, got {tensor.dtype} {tuple(tensor.shape)}"
            )
    tensors = (x, topk_ids, topk_weights, up, up_scale, down, down_scale, gain)
    if not all(t.is_contiguous() and t.device == x.device for t in tensors):
        raise ValueError("the experts stage needs contiguous tensors on one device")
    routes = rows * top_k
    ids = topk_ids.reshape(-1)
    act = torch.empty((routes, inter), dtype=torch.bfloat16, device=x.device)
    y = torch.empty((routes, hidden), dtype=torch.bfloat16, device=x.device)
    partial = torch.empty((rows, hidden), dtype=torch.float32, device=x.device)
    table = torch.empty(TABLE, dtype=torch.int32, device=x.device)
    ergo_experts_slots_gfx950[(1,)](ids, table, routes, expert_start, num_warps=4)
    # One slot per selected local expert at most: min(LOCAL_EXPERTS, routes).
    slots = min(local, routes)
    ergo_experts_up_gfx950[(slots * (inter // block_n),)](
        x,
        ids,
        table,
        up,
        up_scale,
        act,
        routes,
        expert_start,
        num_warps=GEMV_WARPS.value,
    )
    ergo_experts_down_gfx950[(slots * (hidden // block_n),)](
        act,
        ids,
        table,
        down,
        down_scale,
        y,
        routes,
        expert_start,
        num_warps=GEMV_WARPS.value,
    )
    # Unfused products, as the regular path's expert_norm_combine compiles them.
    ergo_experts_combine_gfx950[(rows,)](
        y,
        ids,
        topk_weights.reshape(-1),
        gain,
        partial,
        expert_start,
        num_warps=COMBINE_WARPS.value,
        enable_fp_fusion=False,
    )
    return partial
