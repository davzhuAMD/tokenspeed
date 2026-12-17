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

``ergo_experts_stage`` runs the computation as standalone launches. The
stage form below (:func:`stages`, :func:`experts_stages`) runs it as stages
of the layer's monokernel launch: it reads the top-8 stage's ``route`` and
the attention boundary's ``xin`` and puts the partial into the FFN
boundary's ``red2``.
"""

from __future__ import annotations

import torch
from tokenspeed_kernel_amd import _extern
from tokenspeed_kernel_amd._triton import gl, gluon
from tokenspeed_kernel_amd.ops.gfx950.monokernel import mailbox, schedule, trace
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
# slot ``i`` is the ``i``-th selected local expert by ID. Its tasks run in
# rounds over the grid, slot major, so the CTAs share the union's work
# evenly and a CTA skips the tasks past the union without polling them.
#
# * eup, UP_BLOCKS tasks a slot (32 intermediate columns): polls every row's
#   FFN input flags once (``xflag``), then for each route of the slot loads the
#   row's ``xin`` words into LDS, runs the up GEMV for the even and the odd
#   columns, and puts the BF16 squared ReLU as BF16 pairs into the row's
#   ``eact`` at the route's pick.
# * edown, DOWN_BLOCKS tasks a slot (32 hidden columns): for each route of the
#   slot, polls the pick's ``eact`` into LDS, runs the down GEMV, and puts the
#   BF16 outputs as pairs into ``ey`` and their FP32 sum of squares into
#   ``ess`` (one per column block).
# * ecomb, WORLD tasks a row (the owner's 1024 columns): for each local pick
#   in pick order, the mean square from ``ess``, the per-expert RMSNorm with
#   the gain, BF16, times the route weight, summed in FP32; then put into the
#   owner's ``red2`` as this rank's routed partial (kind 1). A row without a
#   local route puts zeros: the FFN boundary waits for every rank's partial.
# ---------------------------------------------------------------------------

UP_N = gl.constexpr(32)  # intermediate columns of an eup task
DOWN_N = gl.constexpr(32)  # hidden columns of an edown task
UP_BLOCKS = gl.constexpr(EXPERT_INTER // UP_N)  # eup tasks a slot
DOWN_BLOCKS = gl.constexpr(HIDDEN // DOWN_N)  # edown tasks a slot
UP_TASKS = gl.constexpr(LOCAL_EXPERTS * UP_BLOCKS)
DOWN_TASKS = gl.constexpr(LOCAL_EXPERTS * DOWN_BLOCKS)
RED2_KINDS = gl.constexpr(2)  # red2 kind 0: the shared expert; 1: the routed sum
ROUTED_KIND = gl.constexpr(1)
# Flags of a row's FFN input: one per attention-boundary task of every rank.
XFLAGS = gl.constexpr(WORLD.value * attn_boundary.TASKS.value)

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


@gluon.jit
def _pick_of(picks, r):
    """Row ``r``'s pick of ``picks`` (``[ROWS]``)."""
    row = gl.arange(0, ROWS, picks.type.layout)
    return gl.max(gl.where(row == r, picks, -1), 0)


@gluon.jit
def _pair_gemv(
    x_smem,
    w_ptr,
    s_ptr,
    col0,
    K: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_KB: gl.constexpr,
):
    """FP32 ``x @ W[c]^T`` of the even and of the odd columns ``c`` of
    ``col0 .. col0 + BLOCK_N - 1`` (``[BLOCK_N / 2]`` each): ``x_smem`` is a
    BF16 row of ``K`` values in LDS, ``w_ptr`` / ``s_ptr`` one expert's packed
    ``[N, K / 2]`` bytes and ``[N, K / 32]`` E8M0 scales."""
    layouts: gl.constexpr = _gemv_layouts(BLOCK_N // 2, BLOCK_KB, gl.num_warps())
    packed_layout: gl.constexpr = layouts[0]
    expanded_layout: gl.constexpr = layouts[1]
    scale_layout: gl.constexpr = layouts[2]
    even = col0 + 2 * gl.arange(0, BLOCK_N // 2, gl.SliceLayout(1, packed_layout))
    even_s = col0 + 2 * gl.arange(0, BLOCK_N // 2, gl.SliceLayout(1, scale_layout))
    acc_even = gl.zeros([BLOCK_N // 2], gl.float32, gl.SliceLayout(1, expanded_layout))
    acc_odd = gl.zeros([BLOCK_N // 2], gl.float32, gl.SliceLayout(1, expanded_layout))
    for kb0 in gl.static_range(0, K // 2, BLOCK_KB):
        byte = kb0 + gl.arange(0, BLOCK_KB, gl.SliceLayout(0, packed_layout))
        group = (2 * kb0) // MX_BLOCK + gl.arange(
            0, (2 * BLOCK_KB) // MX_BLOCK, gl.SliceLayout(0, scale_layout)
        )
        x = (
            x_smem.slice(2 * kb0, 2 * BLOCK_KB)
            .load(gl.SliceLayout(0, expanded_layout))
            .to(gl.float32)
        )
        packed = gl.amd.cdna4.buffer_load(
            ptr=w_ptr, offsets=even[:, None] * (K // 2) + byte[None, :]
        )
        scales = gl.amd.cdna4.buffer_load(
            ptr=s_ptr, offsets=even_s[:, None] * (K // MX_BLOCK) + group[None, :]
        )
        weight = gl.amd.cdna4.scaled_upcast(packed, scales, gl.bfloat16, axis=1)
        acc_even += gl.sum(weight.to(gl.float32) * x[None, :], axis=1)
        packed = gl.amd.cdna4.buffer_load(
            ptr=w_ptr, offsets=(even + 1)[:, None] * (K // 2) + byte[None, :]
        )
        scales = gl.amd.cdna4.buffer_load(
            ptr=s_ptr,
            offsets=(even_s + 1)[:, None] * (K // MX_BLOCK) + group[None, :],
        )
        weight = gl.amd.cdna4.scaled_upcast(packed, scales, gl.bfloat16, axis=1)
        acc_odd += gl.sum(weight.to(gl.float32) * x[None, :], axis=1)
    return acc_even, acc_odd


@gluon.jit
def _bf16_bits(x):
    """The BF16 bits of FP32 ``x`` (rounded), in the low half of an int32."""
    return x.to(gl.bfloat16).to(gl.int16, bitcast=True).to(gl.int32) & 0xFFFF


@gluon.jit
def _relu2(acc):
    """The regular path's squared ReLU: BF16 projection, then BF16 square."""
    positive = gl.maximum(acc.to(gl.bfloat16).to(gl.float32), 0.0)
    return positive * positive


@gluon.jit
def _rows_lds(K: gl.constexpr):
    """An int32 LDS row of ``K`` BF16 values (two a word) and its BF16 view."""
    lds: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, order=[0])
    words = gl.allocate_shared_memory(gl.int32, [K // 2], lds)
    return words, words.reinterpret(gl.bfloat16, [K], lds)


@gluon.jit
def _own_tasks(mb, STAGE: gl.constexpr, active):
    """``(task, n)``: this CTA runs tasks ``task + i * grid`` of stage
    ``STAGE`` for ``i < n``, the ones below ``active``."""
    task, _ = schedule.stage_rounds(mb.plan, STAGE)
    G: gl.constexpr = schedule.grid(mb.plan)
    return task, gl.maximum(active - task + G - 1, 0) // G


@gluon.jit
def up_stage(mb, w, s, RANK: gl.constexpr):
    """This CTA's eup tasks.

    Args:
        mb: The launch's mailbox. ``xin`` / ``xflag`` hold every row's FFN
            input (the attention boundary's), ``route`` its top-8.
        w, s: The rank's up projection bytes ``[32, INTER, HIDDEN / 2]`` and
            E8M0 scales ``[32, INTER, HIDDEN / 32]``.
        RANK: This rank: local expert ``e`` is global expert ``32 RANK + e``.
    """
    mb.stamp("eup", trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    G: gl.constexpr = schedule.grid(mb.plan)
    nw: gl.constexpr = gl.num_warps()
    ids, mask, count = _local_routes(mb, RANK)
    task, n = _own_tasks(mb, "eup", count * UP_BLOCKS)
    mb.stamp("eup", trace.READY)
    words, x_smem = _rows_lds(HIDDEN)
    wl: gl.constexpr = gl.BlockedLayout([HIDDEN // (128 * nw)], [64], [nw], [0])
    word = gl.arange(0, HIDDEN // 2, wl)
    out_layout: gl.constexpr = _gemv_layouts(UP_N // 2, BLOCK_KB, nw)[1]
    j = gl.arange(0, UP_N // 2, gl.SliceLayout(1, out_layout))
    if n > 0:
        # Every row's input once: one wave waits for the last row's flags (the
        # boundary publishes the rows together), then the CTA checks them all.
        lanes = gl.arange(0, 64 * nw, mailbox.lane_layout(nw))
        mb.row(R - 1).pre_poll("xflag", lanes % XFLAGS)
        fl: gl.constexpr = gl.BlockedLayout([1, 1], [1, 64], [nw, 1], [1, 0])
        frow = gl.arange(0, ROWS, gl.SliceLayout(1, fl))[:, None]
        flag = gl.arange(0, XFLAGS, gl.SliceLayout(0, fl))[None, :]
        mb.poll_flags("xflag", mb.row_offset(frow) + flag)
        # No load may issue before every wave's poll returned.
        gl.barrier()
    for i in range(n):
        t = task + i * G
        slot = t // UP_BLOCKS
        col0 = (t % UP_BLOCKS) * UP_N
        expert, picks = _slot(ids, mask, slot)
        we = w + expert.to(gl.int64) * (EXPERT_INTER * (HIDDEN // 2))
        se = s + expert.to(gl.int64) * (EXPERT_INTER * (HIDDEN // MX_BLOCK))
        for r in range(R):
            pick = _pick_of(picks, r)
            if pick >= 0:
                rmb = mb.row(r)
                words.store(rmb.load_words("xin", word))
                gl.barrier()
                acc_even, acc_odd = _pair_gemv(
                    x_smem, we, se, col0, HIDDEN, UP_N, BLOCK_KB
                )
                # The next route overwrites the row.
                gl.barrier()
                pair = _bf16_bits(_relu2(acc_even)) | (
                    _bf16_bits(_relu2(acc_odd)) << 16
                )
                rmb.put("eact", pick * (EXPERT_INTER // 2) + col0 // 2 + j, pair)
    mb.stamp("eup", trace.END)


@gluon.jit
def down_stage(mb, w, s, RANK: gl.constexpr):
    """This CTA's edown tasks.

    Args:
        mb: The launch's mailbox.
        w, s: The rank's down projection bytes ``[32, HIDDEN, INTER / 2]`` and
            E8M0 scales ``[32, HIDDEN, INTER / 32]``.
        RANK: This rank.
    """
    mb.stamp("edown", trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    G: gl.constexpr = schedule.grid(mb.plan)
    nw: gl.constexpr = gl.num_warps()
    PAIRS: gl.constexpr = EXPERT_INTER // 2  # eact pairs a pick
    ids, mask, count = _local_routes(mb, RANK)
    task, n = _own_tasks(mb, "edown", count * DOWN_BLOCKS)
    mb.stamp("edown", trace.READY)
    words, act = _rows_lds(EXPERT_INTER)
    al: gl.constexpr = gl.BlockedLayout([PAIRS // (64 * nw)], [64], [nw], [0])
    at = gl.arange(0, PAIRS, al)
    lanes = gl.arange(0, 64 * nw, mailbox.lane_layout(nw))
    # A hint pair of every other eup task of the pick (one per 32 pairs).
    hints = gl.minimum(lanes * (PAIRS // 64), PAIRS - 1)
    out_layout: gl.constexpr = _gemv_layouts(DOWN_N // 2, BLOCK_KB, nw)[1]
    j = gl.arange(0, DOWN_N // 2, gl.SliceLayout(1, out_layout))
    sl: gl.constexpr = gl.BlockedLayout([1], [64], [nw], [0])
    first = gl.arange(0, 1, sl)
    for i in range(n):
        t = task + i * G
        slot = t // DOWN_BLOCKS
        block = t % DOWN_BLOCKS
        col0 = block * DOWN_N
        expert, picks = _slot(ids, mask, slot)
        we = w + expert.to(gl.int64) * (HIDDEN * (EXPERT_INTER // 2))
        se = s + expert.to(gl.int64) * (HIDDEN * (EXPERT_INTER // MX_BLOCK))
        for r in range(R):
            pick = _pick_of(picks, r)
            if pick >= 0:
                rmb = mb.row(r)
                rmb.pre_poll("eact", pick * PAIRS + hints)
                (got,) = rmb.poll_many(("eact",), (pick * PAIRS + at,))
                words.store(got)
                gl.barrier()
                acc_even, acc_odd = _pair_gemv(
                    act, we, se, col0, EXPERT_INTER, DOWN_N, BLOCK_KB
                )
                gl.barrier()
                y_even = acc_even.to(gl.bfloat16).to(gl.float32)
                y_odd = acc_odd.to(gl.bfloat16).to(gl.float32)
                pair = _bf16_bits(y_even) | (_bf16_bits(y_odd) << 16)
                rmb.put("ey", pick * (HIDDEN // 2) + col0 // 2 + j, pair)
                squares = gl.sum(y_even * y_even + y_odd * y_odd, axis=0)
                rmb.put(
                    "ess",
                    pick * DOWN_BLOCKS + block + first,
                    gl.full([1], 0.0, gl.float32, sl) + squares,
                )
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
def experts_stages(mb, up, up_scale, down, down_scale, gain, RANK: gl.constexpr):
    """This CTA's tasks of eup, edown and ecomb, in plan order.

    Args:
        mb: The launch's mailbox (a plan with :func:`stages`).
        up, up_scale, down, down_scale: The rank's 32 local experts' MXFP4
            projections, in the checkpoint's layout (see the module doc).
        gain: The rank's FP32 per-expert output norm gains ``[32, HIDDEN]``.
        RANK: This rank.
    """
    up_stage(mb, up, up_scale, RANK)
    down_stage(mb, down, down_scale, RANK)
    combine_stage(mb, gain, RANK)
