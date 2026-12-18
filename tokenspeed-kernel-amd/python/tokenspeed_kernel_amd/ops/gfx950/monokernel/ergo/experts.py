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
``[E, N, K / 32]``. The stage form also reads scales stored in the regular
path's tiled blocks (``Relu2ScaleLayout.TILES``, its ``SCALE_TILES``
argument); ``ergo_experts_stage`` reads checkpoint-order scales only.

The two projections stream each selected local expert once: a program owns
one slot of the union of the rank's selected experts and one block of output
columns, and runs every route of that expert through the same weight tile
(the route loop re-reads the tile from cache, not HBM). Slots are ranked by
expert ID, so programs of selected experts come first in the grid and the
programs past the union's size exit at once. A launch serves at most
``MAX_ROUTES`` routes (``MAX_ROWS`` decode rows of ``TOP_K``).

``ergo_experts_stage`` runs the computation as standalone launches. The
stage form below (:func:`stages`, :func:`experts_stages`) runs it as stages
of the layer's monokernel launch: it reads the top-8 stage's ``route`` and
the attention boundary's ``xin`` and puts the partial into the FFN
boundary's ``red2``.
"""

from __future__ import annotations

import torch
from tokenspeed_kernel_amd import _extern
from tokenspeed_kernel_amd._triton import gl, gluon, triton
from tokenspeed_kernel_amd.ops.gfx950.moe.relu2_routes import relu2_routes_scale_tiles
from tokenspeed_kernel_amd.ops.gfx950.monokernel import (
    bf16,
    mailbox,
    mx,
    schedule,
    trace,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.ergo import attn_boundary
from tokenspeed_kernel_amd.ops.gfx950.monokernel.ergo.dims import (
    EXPERT_INTER,
    HIDDEN,
    LOCAL_EXPERTS,
    MX_BLOCK,
    OWNED,
    RMS_EPS,
    TOP_K,
    WORLD,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import Stage, placement

MAX_ROWS = 16
ROWS = gl.constexpr(MAX_ROWS)
# The (rows, E8M0 groups) blocks of tiled scales (Relu2ScaleLayout.TILES).
_UP_SCALE_TILE, _DOWN_SCALE_TILE = relu2_routes_scale_tiles()
UP_SCALE_TILE_N = gl.constexpr(_UP_SCALE_TILE[0])
UP_SCALE_TILE_G = gl.constexpr(_UP_SCALE_TILE[1] // MX_BLOCK.value)
DOWN_SCALE_TILE_N = gl.constexpr(_DOWN_SCALE_TILE[0])
DOWN_SCALE_TILE_G = gl.constexpr(_DOWN_SCALE_TILE[1] // MX_BLOCK.value)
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


# ---------------------------------------------------------------------------
# Stage form: the same computation as stages of the layer's monokernel launch.
#
# Every stage polls the rows' top-8 (``route``) and derives the slots itself:
# slot ``i`` is the ``i``-th selected local expert by ID.
#
# * eup and edown run a persistent slot schedule (:func:`_slot_share`): the
#   grid splits into one run of CTAs per slot, and a CTA stages its slot's
#   routes in LDS once, then streams blocks of 32 weight rows of the slot's
#   expert through BF16 MFMA tiles (16x16x32; 4 waves split K, 2 split the
#   columns). Each weight byte loads and upcasts once for all of the slot's
#   routes, and the next block's weights load while a block multiplies.
# * eup polls every row's FFN input flags once (``xflag``), loads the routes'
#   ``xin`` words, and puts the BF16 squared ReLU of its blocks as BF16 pairs
#   into the routes' ``eact`` (at their pick).
# * edown polls its slot's routes' ``eact`` rows, and puts the BF16 outputs of
#   its blocks as pairs into ``ey`` and their FP32 sums of squares into
#   ``ess`` (one per block).
# * ecomb, WORLD tasks a row (the owner's 1024 columns): for each local pick
#   in pick order, the mean square from ``ess``, the per-expert RMSNorm with
#   the gain, BF16, times the route weight, summed in FP32; then put into the
#   owner's ``red2`` as this rank's routed partial (kind 1). A row without a
#   local route puts zeros: the FFN boundary waits for every rank's partial.
# ---------------------------------------------------------------------------

UP_N = gl.constexpr(32)  # intermediate columns of an eup block
DOWN_N = gl.constexpr(32)  # hidden columns of an edown block
UP_BLOCKS = gl.constexpr(EXPERT_INTER // UP_N)  # eup blocks a slot
DOWN_BLOCKS = gl.constexpr(HIDDEN // DOWN_N)  # edown blocks a slot
UP_TASKS = gl.constexpr(LOCAL_EXPERTS * UP_BLOCKS)
DOWN_TASKS = gl.constexpr(LOCAL_EXPERTS * DOWN_BLOCKS)
RED2_KINDS = gl.constexpr(2)  # red2 kind 0: the shared expert; 1: the routed sum
ROUTED_KIND = gl.constexpr(1)
# Flags of a row's FFN input: one per attention-boundary task of every rank.
XFLAGS = gl.constexpr(WORLD.value * attn_boundary.TASKS.value)
# BF16 MFMA tasks (16x16x32): SPLIT waves split K and NW16 waves split the 32
# columns.
SPLIT = gl.constexpr(4)
NW16 = gl.constexpr(2)

PEERS = ("red2",)


def regions() -> tuple[tuple[str, int], ...]:
    """The experts' regions, per row. ``red2`` is the FFN boundary's input
    region (FP32 values ``[source rank][kind][owned column]``); a plan with
    the FFN boundary or the shared expert declares it once."""
    top_k, inter, hidden = int(TOP_K), int(EXPERT_INTER), int(HIDDEN)
    return (
        ("eact", top_k * inter // 2),  # BF16 pairs of the activation [pick][column]
        ("ey", top_k * hidden // 2),  # BF16 pairs of the down projection [pick][column]
        ("ess", top_k * int(DOWN_BLOCKS)),  # FP32 sums of y^2 [pick][column block]
        ("red2", int(WORLD) * int(RED2_KINDS) * int(OWNED)),
    )


def stages(bases: dict[str, int], rows: int) -> tuple[Stage, ...]:
    """eup, edown and ecomb of ``rows`` token rows, placed by ``bases``
    (task 0 of each stage on CTA ``bases["experts"]``). They read ``route``
    (the top-8 stage's output), ``xin`` and ``xflag`` (the attention
    boundary's FFN input)."""
    (base,) = placement(bases, ("experts",))
    return (
        Stage(
            "eup",
            int(UP_TASKS),
            base,
            reads=("route", "xin", "xflag"),
            writes=("eact",),
        ),
        Stage(
            "edown",
            int(DOWN_TASKS),
            base,
            reads=("route", "eact"),
            writes=("ey", "ess"),
        ),
        Stage(
            "ecomb",
            rows * int(WORLD),
            base,
            reads=("route", "ey", "ess"),
            writes=("red2",),
        ),
    )


@gluon.jit
def _or(a, b):
    return a | b


@gluon.jit
def _popcount(x):
    """Set bits of each int64 ``x`` in ``[0, 2^32)``."""
    x = x - ((x >> 1) & 0x55555555)
    x = (x & 0x33333333) + ((x >> 2) & 0x33333333)
    x = (x + (x >> 4)) & 0x0F0F0F0F
    return ((x * 0x01010101) >> 24) & 0xFF


@gluon.jit
def _local_routes(mb, RANK: gl.constexpr):
    """Poll every row's top-8. Returns ``(ids, mask, count)``: the local
    expert of each pick, ``[ROWS, TOP_K]`` int32 (-1 for another rank's
    expert or a padding row), the bit mask of the selected local experts
    (int64) and its size."""
    R: gl.constexpr = schedule.rows(mb.plan)
    # The whole tile in every wave: the row and pick reductions stay in it.
    il: gl.constexpr = gl.BlockedLayout([2, 1], [8, 8], [gl.num_warps(), 1], [1, 0])
    row = gl.arange(0, ROWS, gl.SliceLayout(1, il))[:, None]
    pick = gl.arange(0, TOP_K, gl.SliceLayout(0, il))[None, :]
    (got,) = mb.poll_many(("route",), (mb.row_offset(row) + pick,))
    local = got - RANK * LOCAL_EXPERTS
    ids = gl.where((row < R) & (local >= 0) & (local < LOCAL_EXPERTS), local, -1)
    one = gl.full(ids.shape, 1, gl.int64, il)
    bits = gl.where(ids >= 0, one << gl.maximum(ids, 0).to(gl.int64), 0)
    # A row picks an expert at most once, so its bits are distinct and their
    # sum is their OR.
    mask = gl.reduce(gl.sum(bits, 1), 0, _or)
    return ids, mask, _popcount(mask).to(gl.int32)


@gluon.jit
def _slot(ids, mask, slot):
    """``(expert, picks)``: the local expert of slot ``slot`` (the
    ``slot``-th set bit of ``mask``) and the pick of each row that chose it,
    ``[ROWS]`` (-1 for none)."""
    el: gl.constexpr = gl.BlockedLayout([1], [64], [gl.num_warps()], [0])
    e = gl.arange(0, LOCAL_EXPERTS, el).to(gl.int64)
    below = _popcount(mask & ((gl.full(e.shape, 1, gl.int64, el) << e) - 1))
    chosen = ((mask >> e) & 1) == 1
    expert = gl.max(gl.where(chosen & (below == slot), e, -1), 0).to(gl.int32)
    pick = gl.arange(0, TOP_K, gl.SliceLayout(0, ids.type.layout))[None, :]
    return expert, gl.max(gl.where(ids == expert, pick, -1), 1)


@gluon.constexpr_function
def _up_rows(rows):
    """Routes of one eup pass: FFN input rows of 16 KiB in LDS, at most 8."""
    return min(triton.next_power_of_2(rows), 8)


@gluon.constexpr_function
def _down_rows(rows):
    """Routes of one edown pass: activation rows of 8 KiB in LDS, all of a
    slot's (a row picks an expert once)."""
    return min(triton.next_power_of_2(rows), ROWS.value)


@gluon.constexpr_function
def _group_rows(rp):
    """Rows of one load or poll group of a pass: 2 (16 KiB of words, or
    8 pairs a thread)."""
    return min(rp, 2)


@gluon.constexpr_function
def _list_layout(num_warps):
    """``[RP, ROWS]`` tiles of a slot's route list, within a wave."""
    return gl.BlockedLayout([1, 1], [4, 16], [1, num_warps], [1, 0])


@gluon.jit
def _route_list(picks, RP: gl.constexpr, first):
    """``(rows, picks)`` of routes ``first .. first + RP - 1`` of a slot, in
    row order, ``[RP]`` each (-1 past the slot's routes), from its pick of
    every row (``[ROWS]``, -1 for none)."""
    ll: gl.constexpr = _list_layout(gl.num_warps())
    r = gl.arange(0, ROWS, gl.SliceLayout(0, ll))
    m = first + gl.arange(0, RP, gl.SliceLayout(1, ll))
    pk = gl.convert_layout(picks, gl.SliceLayout(0, ll))
    has = pk >= 0
    # Distinct bits, so the sum is their OR.
    rowmask = gl.sum(gl.where(has, 1 << r, 0), 0).to(gl.int64)
    one = gl.full(r.shape, 1, gl.int64, r.type.layout)
    below = _popcount(rowmask & ((one << r.to(gl.int64)) - 1))
    chosen = has[None, :] & (below[None, :] == m[:, None])
    rows = gl.max(gl.where(chosen, r[None, :], -1), 1)
    return rows, gl.max(gl.where(chosen, pk[None, :], -1), 1)


@gluon.jit
def _scalar(values, i):
    """Element ``i`` of the 1-D int32 ``values``."""
    return gl.max(
        gl.where(
            gl.arange(0, values.shape[0], values.type.layout) == i, values, -(1 << 30)
        ),
        0,
    )


@gluon.constexpr_function
def _packed_layout(split, nw16):
    """Packed weight bytes ``[SPLIT, 64, 16 NW16]`` of a chain step: lane
    ``16 g + n`` of a wave holds bytes ``16 g ..`` of row ``n``, one MX block
    of 32 E2M1 values (one 16-byte load)."""
    return gl.BlockedLayout([1, 16, 1], [1, 4, 16], [split, 1, nw16], [2, 1, 0])


@gluon.jit
def _fp4_tiles(
    w,
    s,
    expert,
    n0,
    K: gl.constexpr,
    FIRST: gl.constexpr,
    STEPS: gl.constexpr,
    live,
    SCALE_TILES: gl.constexpr,
    S_TILE_N: gl.constexpr,
    S_TILE_G: gl.constexpr,
):
    """Issue the weight loads of chain steps ``FIRST .. FIRST + STEPS - 1`` of
    one expert's MXFP4 rows ``n0 .. n0 + 16 NW16 - 1``. Step ``i`` of K-split
    wave ``v`` takes the 128 values of group ``q = i SPLIT + v`` (4
    k-iterations). Nothing waits here.

    Args:
        w, s: The rank's packed ``[32, N, K / 2]`` bytes and ``[32, N, K / 32]``
            E8M0 scales. The expert's offset goes into the per-lane offsets,
            not the base, so the buffer descriptor stays uniform (no
            waterfall loop around every load); a bank holds fewer than 2^31
            bytes.
        expert: The local expert.
        live: False to load nothing (a prefetch past the last block).
        SCALE_TILES: The scales are in ``[N / S_TILE_N, K / 32 / S_TILE_G,
            S_TILE_N, S_TILE_G]`` blocks per expert (Relu2ScaleLayout.TILES),
            not rows.

    Returns:
        ``(packed, scales)``: per step a ``[SPLIT, 64, 16 NW16]`` byte tile
        and its ``[SPLIT, 4, 16 NW16]`` scales.
    """
    N: gl.constexpr = HIDDEN * EXPERT_INTER // K  # the other dimension
    gl.static_assert(LOCAL_EXPERTS * N * (K // 2) < 2**31, "int32 bank offsets")
    pl: gl.constexpr = _packed_layout(SPLIT, NW16)
    v = gl.arange(0, SPLIT, gl.SliceLayout(1, gl.SliceLayout(2, pl)))
    b = gl.arange(0, 64, gl.SliceLayout(0, gl.SliceLayout(2, pl)))
    n = gl.arange(0, 16 * NW16, gl.SliceLayout(0, gl.SliceLayout(1, pl)))
    row = expert * N + n0 + n
    offset = row[None, None, :] * (K // 2) + ((FIRST * SPLIT + v) * 64)[:, None, None]
    offset = offset + b[None, :, None]
    packed = ()
    for i in gl.static_range(STEPS):
        # A launch reads each weight once: skip L1.
        packed += (
            gl.amd.cdna4.buffer_load(
                w, offset + i * SPLIT * 64, mask=live & (offset >= 0), cache=".cg"
            ),
        )
    sl: gl.constexpr = gl.amd.cdna4.get_scaled_upcast_fp4_scale_layout(
        packed[0], MX_BLOCK, gl.bfloat16, 1
    )
    sv = gl.arange(0, SPLIT, gl.SliceLayout(1, gl.SliceLayout(2, sl)))
    sg = gl.arange(0, 4, gl.SliceLayout(0, gl.SliceLayout(2, sl)))
    sn = gl.arange(0, 16 * NW16, gl.SliceLayout(0, gl.SliceLayout(1, sl)))
    srow = expert * N + n0 + sn
    # The E8M0 group of each scale at step 0; step i is 4 SPLIT groups on.
    group = ((FIRST * SPLIT + sv) * 4)[:, None, None] + sg[None, :, None]
    if SCALE_TILES:
        KG: gl.constexpr = K // MX_BLOCK
        # A row's part of the offset; the row's experts are whole blocks.
        row_part = srow // S_TILE_N * (S_TILE_N * KG) + srow % S_TILE_N * S_TILE_G
    scales = ()
    for i in gl.static_range(STEPS):
        g = group + i * SPLIT * 4
        if SCALE_TILES:
            soffset = (
                row_part[None, None, :]
                + g // S_TILE_G * (S_TILE_N * S_TILE_G)
                + g % S_TILE_G
            )
        else:
            soffset = srow[None, None, :] * (K // MX_BLOCK) + g
        scales += (
            gl.amd.cdna4.buffer_load(
                s, soffset, mask=live & (soffset >= 0), cache=".cg"
            ),
        )
    return packed, scales


@gluon.jit
def _a_group(smem, q0: gl.constexpr, RP: gl.constexpr):
    """The A operand of groups ``q0 .. q0 + SPLIT - 1`` (one a K-split wave),
    ``[SPLIT, 16, 128]``: MFMA row ``m`` holds row ``m % RP`` of ``smem``
    (as :func:`bf16._a_tile`, 128 values a group)."""
    al: gl.constexpr = gl.DotOperandLayout(0, bf16.mfma_layout(SPLIT, NW16), 8)
    linear: gl.constexpr = gl.to_linear_layout(al, [SPLIT, 16, 128])
    rows_layout: gl.constexpr = mx._split_mfma_rows(linear, [SPLIT, 16, 128], RP)
    view = smem.permute([1, 0, 2]).slice(q0, SPLIT, 0)
    x = view.load(gl.SliceLayout(1, rows_layout))
    x, _ = gl.broadcast(
        gl.expand_dims(x, 1), gl.zeros([SPLIT, 16 // RP, RP, 128], x.dtype, rows_layout)
    )
    return gl.convert_layout(gl.reshape(x, [SPLIT, 16, 128]), al)


@gluon.jit
def _fp4_acc(x_smem, tiles, FIRST: gl.constexpr, RP: gl.constexpr, acc):
    """``acc`` (``[SPLIT, 16, 16 NW16]``, :func:`_mfma_zeros`) plus the rows
    ``x_smem [RP, K / 128, 128]`` (in :func:`_group_word` order) times the
    weight tiles of :func:`_fp4_tiles` from chain step ``FIRST``.

    A lane's 32 upcast values of an MX block are, in memory order, values
    ``32 g + 8 t + j`` of its group (``g`` its lane quarter, ``t`` and ``j``
    its registers); the MFMA reads register ``8 t + j`` of lane quarter ``g``
    as value ``32 t + 8 g + j``. The relabeling below is free, and the
    activations are stored in the same order, so the products pair up."""
    packed, scales = tiles
    N: gl.constexpr = packed[0].shape[2]
    bl: gl.constexpr = gl.DotOperandLayout(1, bf16.mfma_layout(SPLIT, NW16), 8)
    for i in gl.static_range(len(packed)):
        weight = gl.amd.cdna4.scaled_upcast(packed[i], scales[i], gl.bfloat16, axis=1)
        weight = gl.permute(gl.reshape(weight, [SPLIT, 4, 4, 8, N]), [0, 2, 1, 3, 4])
        weight = gl.convert_layout(gl.reshape(weight, [SPLIT, 128, N]), bl)
        a = _a_group(x_smem, (FIRST + i) * SPLIT, RP)
        acc = gl.amd.cdna4.mfma(a, weight, acc)
    return acc


@gluon.jit
def _block_out(x_smem, tiles, RP: gl.constexpr):
    """FP32 ``[RP, 16 NW16]``: the rows times one block's weight tiles."""
    return mx.gemv_result(_fp4_acc(x_smem, tiles, 0, RP, _mfma_zeros()), RP)


@gluon.jit
def _up_out(
    mb,
    x_smem,
    tiles,
    RP: gl.constexpr,
    rows,
    base,
    p,
    pl: gl.constexpr,
    ol: gl.constexpr,
    b,
):
    """Block ``b`` of eup: the BF16 squared ReLU into the routes' ``eact``."""
    out = _block_out(x_smem, tiles, RP)
    pair = gl.convert_layout(_row_pairs(_relu2(out), pl), ol)
    at = (base + b * (UP_N // 2))[:, None] + p[None, :]
    mb.put("eact", at, pair, mask=(rows >= 0)[:, None])


@gluon.jit
def _down_out(
    mb,
    act,
    tiles,
    RP: gl.constexpr,
    rows,
    pks,
    base,
    p,
    pl: gl.constexpr,
    ol: gl.constexpr,
    b,
):
    """Block ``b`` of edown: its BF16 outputs into ``ey`` and their sums of
    squares into ``ess``, for every route of the slot."""
    y = _block_out(act, tiles, RP).to(gl.bfloat16).to(gl.float32)
    pair = gl.convert_layout(_row_pairs(y, pl), ol)
    at = (base + pks * (HIDDEN // 2) + b * (DOWN_N // 2))[:, None] + p[None, :]
    mb.put("ey", at, pair, mask=(rows >= 0)[:, None])
    squares = gl.convert_layout(gl.sum(y * y, axis=1), gl.SliceLayout(1, ol))
    mb.put("ess", base + pks * DOWN_BLOCKS + b, squares, mask=rows >= 0)


@gluon.jit
def _mfma_zeros():
    return gl.zeros([SPLIT, 16, 16 * NW16], gl.float32, bf16.mfma_layout(SPLIT, NW16))


@gluon.jit
def _group_word(u):
    """The source word of word ``u`` of a row in :func:`_fp4_acc`'s order:
    within each group of 64 words (128 values), the 4-word runs of value
    ``32 g + 8 t ..`` move to ``32 t + 8 g ..``."""
    return (u // 64) * 64 + ((u % 16) // 4) * 16 + ((u % 64) // 16) * 4 + u % 4


@gluon.jit
def _rows_smem(RP: gl.constexpr, K: gl.constexpr):
    """LDS for ``RP`` BF16 rows of ``K`` values: the int32 words
    ``[RP, K / 128, 64]`` and their BF16 view ``[RP, K / 128, 128]`` (each row
    padded, as :func:`bf16.load_rows`)."""
    NQ: gl.constexpr = K // 128
    words = gl.allocate_shared_memory(
        gl.int32, [RP, NQ, 64], mx._padded_rows([RP, NQ, 64], NQ * 64, 8)
    )
    view = words.reinterpret(
        gl.bfloat16, [RP, NQ, 128], mx._padded_rows([RP, NQ, 128], NQ * 128, 16)
    )
    return words, view


@gluon.jit
def _row_pairs(values, layout: gl.constexpr):
    """BF16 pair words ``[RP, N / 2]`` of FP32 ``values [RP, N]`` (rounded),
    element ``2 p`` in the low half, in ``layout``'s parent."""
    RP: gl.constexpr = values.shape[0]
    N: gl.constexpr = values.shape[1]
    values = gl.convert_layout(values.to(gl.bfloat16), layout)
    return mx.pack_bf16_pairs(gl.reshape(values, [RP, N // 2, 2]))


@gluon.jit
def _slot_share(mb, STAGE: gl.constexpr, count, BLOCKS: gl.constexpr):
    """``(slot, block, step)``: the persistent slot schedule of stage
    ``STAGE``. The grid splits into ``count`` runs of consecutive CTAs, one a
    slot; a CTA runs blocks ``block, block + step, ...`` below ``BLOCKS`` of
    its run's slot, so it stages the slot's rows in LDS once and streams its
    weight blocks back to back. Every slot carries the same work (an MFMA
    tile serves all of its routes), so the runs are as even as the grid
    allows. ``block`` is ``BLOCKS`` (no work) when the rank has no route."""
    c, _ = schedule.stage_rounds(mb.plan, STAGE)
    G: gl.constexpr = schedule.grid(mb.plan)
    slots = gl.maximum(count, 1)
    slot = c * slots // G
    lo = (slot * G + slots - 1) // slots
    hi = ((slot + 1) * G + slots - 1) // slots
    return slot, gl.where(count > 0, c - lo, BLOCKS), hi - lo


@gluon.jit
def _relu2(acc):
    """The regular path's squared ReLU: BF16 projection, then BF16 square."""
    positive = gl.maximum(acc.to(gl.bfloat16).to(gl.float32), 0.0)
    return positive * positive


@gluon.jit
def up_stage(mb, w, s, RANK: gl.constexpr, SCALE_TILES: gl.constexpr):
    """This CTA's eup work: blocks of 32 intermediate columns of its slot
    (:func:`_slot_share`).

    The slot's routes (up to 8 a pass) multiply 32 rows of the expert's up
    projection on BF16 MFMA tiles: SPLIT waves split K and NW16 waves split
    the columns, so each weight byte is loaded and upcast once for all the
    routes. The next block's weights load while a block multiplies.

    Args:
        mb: The launch's mailbox. ``xin`` / ``xflag`` hold every row's FFN
            input (the attention boundary's), ``route`` its top-8.
        w, s: The rank's up projection bytes ``[32, INTER, HIDDEN / 2]`` and
            E8M0 scales ``[32, INTER, HIDDEN / 32]``.
        RANK: This rank: local expert ``e`` is global expert ``32 RANK + e``.
        SCALE_TILES: ``s`` is in Relu2ScaleLayout.TILES order, not rows.
    """
    mb.stamp("eup", trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    nw: gl.constexpr = gl.num_warps()
    gl.static_assert(nw == SPLIT * NW16, "an MFMA task takes SPLIT * NW16 waves")
    RP: gl.constexpr = _up_rows(R)
    NQ: gl.constexpr = HIDDEN // 128
    STEPS: gl.constexpr = NQ // SPLIT  # chain steps of a block
    WORDS: gl.constexpr = HIDDEN // 2  # xin words a row
    stride: gl.constexpr = schedule.row_pairs(mb.plan)
    ids, mask, count = _local_routes(mb, RANK)
    slot, block, step = _slot_share(mb, "eup", count, UP_BLOCKS)
    mb.stamp("eup", trace.READY)
    if block < UP_BLOCKS:
        # Every row's input once: one wave waits for the last row's flags (the
        # boundary publishes the rows together), then the CTA checks them all.
        lane = gl.arange(0, 64 * nw, mailbox.lane_layout(nw))
        mb.row(R - 1).pre_poll("xflag", lane % XFLAGS)
        fl: gl.constexpr = gl.BlockedLayout([1, 1], [1, 64], [nw, 1], [1, 0])
        frow = gl.arange(0, ROWS, gl.SliceLayout(1, fl))[:, None]
        flag = gl.arange(0, XFLAGS, gl.SliceLayout(0, fl))[None, :]
        mb.poll_flags("xflag", mb.row_offset(frow) + flag)
        # No load may issue before every wave's poll returned.
        gl.barrier()
        expert, picks = _slot(ids, mask, slot)
        routes = gl.sum((picks >= 0).to(gl.int32), 0)
        words, x_smem = _rows_smem(RP, HIDDEN)
        # Two rows a load group: 16 words a thread, 4 consecutive ones a load.
        GR: gl.constexpr = _group_rows(RP)
        q = gl.arange(0, GR * WORDS, gl.BlockedLayout([4], [64], [nw], [0]))
        pl: gl.constexpr = gl.BlockedLayout([1, 2], [1, 64], [nw, 1], [1, 0])
        for first in range(0, routes, RP):
            # Two blocks' weights in flight: block b's tiles (cur) multiply
            # while the next block's (ahead) load. The loop runs two blocks a
            # trip, so each tile set keeps its registers (a register copy of
            # a tile at the loop edge would wait for its loads).
            cur = _fp4_tiles(
                w,
                s,
                expert,
                block * UP_N,
                HIDDEN,
                0,
                STEPS,
                block >= 0,
                SCALE_TILES,
                UP_SCALE_TILE_N,
                UP_SCALE_TILE_G,
            )
            rows, pks = _route_list(picks, RP, first)
            for g in gl.static_range(RP // GR):
                # Groups past the pass's routes load nothing: their MFMA rows
                # are never published.
                if g * GR < routes - first:
                    src = gl.full(q.shape, -1, gl.int32, q.type.layout)
                    for j in gl.static_range(GR):
                        src = gl.where(q // WORDS == j, _scalar(rows, g * GR + j), src)
                    got = mb.load_words(
                        "xin", 2 * gl.maximum(src, 0) * stride + _group_word(q % WORDS)
                    )
                    words.slice(g * GR, GR, 0).store(
                        gl.reshape(gl.where(src >= 0, got, 0), [GR, NQ, 64])
                    )
            gl.barrier()
            mb.stamp("eup", trace.COMPUTED)
            ol: gl.constexpr = gl.SliceLayout(
                2, gl.BlockedLayout([1, 1, 2], [1, 64, 1], [nw, 1, 1], [2, 1, 0])
            )
            p = gl.arange(0, UP_N // 2, gl.SliceLayout(0, ol))
            rows = gl.convert_layout(rows, gl.SliceLayout(1, ol))
            pks = gl.convert_layout(pks, gl.SliceLayout(1, ol))
            base = gl.maximum(rows, 0) * stride + pks * (EXPERT_INTER // 2)
            for b in range(block, UP_BLOCKS, 2 * step):
                nb = b + step
                n1 = gl.minimum(nb, UP_BLOCKS - 1) * UP_N
                ahead = _fp4_tiles(
                    w,
                    s,
                    expert,
                    n1,
                    HIDDEN,
                    0,
                    STEPS,
                    nb < UP_BLOCKS,
                    SCALE_TILES,
                    UP_SCALE_TILE_N,
                    UP_SCALE_TILE_G,
                )
                _up_out(mb, x_smem, cur, RP, rows, base, p, pl, ol, b)
                nnb = nb + step
                n2 = gl.minimum(nnb, UP_BLOCKS - 1) * UP_N
                cur = _fp4_tiles(
                    w,
                    s,
                    expert,
                    n2,
                    HIDDEN,
                    0,
                    STEPS,
                    nnb < UP_BLOCKS,
                    SCALE_TILES,
                    UP_SCALE_TILE_N,
                    UP_SCALE_TILE_G,
                )
                if nb < UP_BLOCKS:
                    _up_out(mb, x_smem, ahead, RP, rows, base, p, pl, ol, nb)
            # The next pass overwrites the rows.
            gl.barrier()
    mb.stamp("eup", trace.END)


@gluon.jit
def down_stage(mb, w, s, RANK: gl.constexpr, SCALE_TILES: gl.constexpr):
    """This CTA's edown work: blocks of 32 hidden columns of its slot
    (:func:`_slot_share`), all the slot's routes on BF16 MFMA tiles as in
    :func:`up_stage`.

    Args:
        mb: The launch's mailbox.
        w, s: The rank's down projection bytes ``[32, HIDDEN, INTER / 2]`` and
            E8M0 scales ``[32, HIDDEN, INTER / 32]``.
        RANK: This rank.
        SCALE_TILES: ``s`` is in Relu2ScaleLayout.TILES order, not rows.
    """
    mb.stamp("edown", trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    nw: gl.constexpr = gl.num_warps()
    RP: gl.constexpr = _down_rows(R)
    NQ: gl.constexpr = EXPERT_INTER // 128
    STEPS: gl.constexpr = NQ // SPLIT  # chain steps of a block
    PAIRS: gl.constexpr = EXPERT_INTER // 2  # eact pairs a pick
    stride: gl.constexpr = schedule.row_pairs(mb.plan)
    ids, mask, count = _local_routes(mb, RANK)
    slot, block, step = _slot_share(mb, "edown", count, DOWN_BLOCKS)
    mb.stamp("edown", trace.READY)
    if block < DOWN_BLOCKS:
        expert, picks = _slot(ids, mask, slot)
        # Two blocks' weights in flight, as in up_stage.
        cur = _fp4_tiles(
            w,
            s,
            expert,
            block * DOWN_N,
            EXPERT_INTER,
            0,
            STEPS,
            block >= 0,
            SCALE_TILES,
            DOWN_SCALE_TILE_N,
            DOWN_SCALE_TILE_G,
        )
        routes = gl.sum((picks >= 0).to(gl.int32), 0)
        rows, pks = _route_list(picks, RP, 0)
        lane = gl.arange(0, 64 * nw, mailbox.lane_layout(nw))
        # One wave waits for a hint pair of every other eup block of the first
        # route (one per 32 pairs) before the CTA polls the routes' rows.
        hints = gl.minimum(lane * (PAIRS // 64), PAIRS - 1)
        mb.row(_scalar(rows, 0)).pre_poll("eact", _scalar(pks, 0) * PAIRS + hints)
        words, act = _rows_smem(RP, EXPERT_INTER)
        # Two rows a poll: 8 pairs a thread, 4 consecutive ones a load.
        GR: gl.constexpr = _group_rows(RP)
        q = gl.arange(0, GR * PAIRS, gl.BlockedLayout([4], [64], [nw], [0]))
        for g in gl.static_range(RP // GR):
            if g * GR < routes:
                # A row past the slot's routes polls the group's first route,
                # which has a producer, and stores zeros.
                src = gl.full(q.shape, _scalar(rows, g * GR), gl.int32, q.type.layout)
                pick = gl.full(q.shape, _scalar(pks, g * GR), gl.int32, q.type.layout)
                valid = q < 0
                for j in gl.static_range(GR):
                    r_j = _scalar(rows, g * GR + j)
                    mine = (q // PAIRS == j) & (r_j >= 0)
                    src = gl.where(mine, r_j, src)
                    pick = gl.where(mine, _scalar(pks, g * GR + j), pick)
                    valid = valid | mine
                at = src * stride + pick * PAIRS + _group_word(q % PAIRS)
                (got,) = mb.poll_many(("eact",), (at,))
                words.slice(g * GR, GR, 0).store(
                    gl.reshape(gl.where(valid, got, 0), [GR, NQ, 64])
                )
        gl.barrier()
        mb.stamp("edown", trace.COMPUTED)
        pl: gl.constexpr = gl.BlockedLayout([1, 2], [1, 64], [nw, 1], [1, 0])
        ol: gl.constexpr = gl.SliceLayout(
            2, gl.BlockedLayout([1, 1, 2], [1, 64, 1], [nw, 1, 1], [2, 1, 0])
        )
        p = gl.arange(0, DOWN_N // 2, gl.SliceLayout(0, ol))
        rows = gl.convert_layout(rows, gl.SliceLayout(1, ol))
        pks = gl.convert_layout(pks, gl.SliceLayout(1, ol))
        base = gl.maximum(rows, 0) * stride
        for b in range(block, DOWN_BLOCKS, 2 * step):
            nb = b + step
            n1 = gl.minimum(nb, DOWN_BLOCKS - 1) * DOWN_N
            ahead = _fp4_tiles(
                w,
                s,
                expert,
                n1,
                EXPERT_INTER,
                0,
                STEPS,
                nb < DOWN_BLOCKS,
                SCALE_TILES,
                DOWN_SCALE_TILE_N,
                DOWN_SCALE_TILE_G,
            )
            _down_out(mb, act, cur, RP, rows, pks, base, p, pl, ol, b)
            nnb = nb + step
            n2 = gl.minimum(nnb, DOWN_BLOCKS - 1) * DOWN_N
            cur = _fp4_tiles(
                w,
                s,
                expert,
                n2,
                EXPERT_INTER,
                0,
                STEPS,
                nnb < DOWN_BLOCKS,
                SCALE_TILES,
                DOWN_SCALE_TILE_N,
                DOWN_SCALE_TILE_G,
            )
            if nb < DOWN_BLOCKS:
                _down_out(mb, act, ahead, RP, rows, pks, base, p, pl, ol, nb)
    mb.stamp("edown", trace.END)


@gluon.jit
def combine_stage(mb, gain, RANK: gl.constexpr):
    """This CTA's ecomb tasks: task ``t`` sums row ``t // WORLD``'s local
    routes over owner ``t % WORLD``'s columns.

    Args:
        mb: The launch's mailbox.
        gain: The rank's FP32 per-expert output norm gains ``[32, HIDDEN]``.
        RANK: This rank.
    """
    mb.stamp("ecomb", trace.START)
    G: gl.constexpr = schedule.grid(mb.plan)
    nw: gl.constexpr = gl.num_warps()
    task0, rounds = schedule.stage_rounds(mb.plan, "ecomb")
    cl: gl.constexpr = gl.BlockedLayout([1], [64], [nw], [0])
    j = gl.arange(0, OWNED // 2, cl)  # column pairs of the owner's slice
    block = gl.arange(0, DOWN_BLOCKS, cl)
    k = gl.arange(0, 2 * TOP_K, cl)
    lanes = gl.arange(0, 64 * nw, mailbox.lane_layout(nw))
    hints = gl.minimum(lanes * (DOWN_BLOCKS // 64), DOWN_BLOCKS - 1)
    for i in range(rounds):
        row, owner, _ = schedule.row_task(mb.plan, task0 + i * G, WORLD)
        rmb = mb.row(row)
        (route,) = rmb.poll_many(("route",), (k,))
        mb.stamp("ecomb", trace.READY)
        col = owner * OWNED + 2 * j
        total_lo = gl.zeros([OWNED // 2], gl.float32, cl)
        total_hi = gl.zeros([OWNED // 2], gl.float32, cl)
        for pick in range(TOP_K):
            expert = gl.sum(gl.where(k == pick, route, 0), 0) - RANK * LOCAL_EXPERTS
            if (expert >= 0) & (expert < LOCAL_EXPERTS):
                weight = gl.sum(gl.where(k == TOP_K + pick, route, 0), 0).to(
                    gl.float32, bitcast=True
                )
                rmb.pre_poll("ess", pick * DOWN_BLOCKS + hints)
                squares, y = rmb.poll_many(
                    ("ess", "ey"),
                    (pick * DOWN_BLOCKS + block, pick * (HIDDEN // 2) + col // 2),
                )
                mean = gl.sum(squares.to(gl.float32, bitcast=True), 0) / HIDDEN
                rstd = gl.rsqrt(mean + RMS_EPS)
                g = gain + expert.to(gl.int64) * HIDDEN
                y_lo = (y & 0xFFFF).to(gl.int16).to(gl.bfloat16, bitcast=True)
                y_hi = ((y >> 16) & 0xFFFF).to(gl.int16).to(gl.bfloat16, bitcast=True)
                n_lo = (y_lo.to(gl.float32) * rstd * gl.load(g + col)).to(gl.bfloat16)
                n_hi = (y_hi.to(gl.float32) * rstd * gl.load(g + col + 1)).to(
                    gl.bfloat16
                )
                # Unfused products, as the regular path's expert_norm_combine.
                total_lo += _extern.arithmetic_fence(n_lo.to(gl.float32) * weight)
                total_hi += _extern.arithmetic_fence(n_hi.to(gl.float32) * weight)
        mb.stamp("ecomb", trace.COMPUTED)
        at = (RANK * RED2_KINDS + ROUTED_KIND) * OWNED + 2 * j
        rmb.put_peer("red2", owner, at, total_lo.to(gl.int32, bitcast=True))
        rmb.put_peer("red2", owner, at + 1, total_hi.to(gl.int32, bitcast=True))
    mb.stamp("ecomb", trace.END)


@gluon.jit
def experts_stages(
    mb,
    up,
    up_scale,
    down,
    down_scale,
    gain,
    RANK: gl.constexpr,
    SCALE_TILES: gl.constexpr,
):
    """This CTA's tasks of eup, edown and ecomb, in plan order.

    Args:
        mb: The launch's mailbox (a plan with :func:`stages`).
        up, up_scale, down, down_scale: The rank's 32 local experts' MXFP4
            projections, in the checkpoint's layout (see the module doc).
        gain: The rank's FP32 per-expert output norm gains ``[32, HIDDEN]``.
        RANK: This rank.
        SCALE_TILES: The scales are in Relu2ScaleLayout.TILES order, not
            rows.
    """
    up_stage(mb, up, up_scale, RANK, SCALE_TILES)
    down_stage(mb, down, down_scale, RANK, SCALE_TILES)
    combine_stage(mb, gain, RANK)
