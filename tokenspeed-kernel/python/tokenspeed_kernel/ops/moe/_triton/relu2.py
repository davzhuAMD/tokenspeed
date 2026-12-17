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

"""Squared-ReLU expert routes, with BF16 inputs and BF16 or MXFP4 weights."""

from __future__ import annotations

import torch
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import format_signatures


@triton.jit
def _route_projection(
    X,
    W,
    S,
    SortedRoutes,
    ExpertStarts,
    TileEnds,
    Out,
    N: tl.constexpr,
    K: tl.constexpr,
    EXPERTS: tl.constexpr,
    ROUTES_PER_INPUT: tl.constexpr,
    APPLY_RELU2: tl.constexpr,
    MXFP4: tl.constexpr,
    BLOCK_E: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Project local expert routes into their original output rows.

    SortedRoutes lists flattened route indices in order of global expert ID.
    ExpertStarts[e] and ExpertStarts[e + 1] delimit local expert e's slice.
    TileEnds[e] is its exclusive end in the grid of BLOCK_M-row tiles.
    Route r reads X[r // ROUTES_PER_INPUT]. The up projection shares each input
    row across top_k routes and applies squared ReLU after BF16 rounding.
    The down projection reads one activation row per route.
    """
    # Programs run tile-major so the active tiles, which come first, are
    # dispatched before the trailing programs of the static grid bound exit.
    tile = (tl.program_id(0) // tl.cdiv(N, BLOCK_N)).to(tl.int64)
    experts = tl.arange(0, BLOCK_E)
    tile_ends = tl.load(TileEnds + experts, mask=experts < EXPERTS, other=0)
    expert = tl.sum(((tile >= tile_ends) & (experts < EXPERTS)).to(tl.int32), 0)
    if expert < EXPERTS:
        first_tile = tl.load(TileEnds + expert - 1, mask=expert > 0, other=0)
        row = (
            tl.load(ExpertStarts + expert)
            + (tile - first_tile) * BLOCK_M
            + tl.arange(0, BLOCK_M)
        )
        row_mask = row < tl.load(ExpertStarts + expert + 1)
        route = tl.load(SortedRoutes + row, mask=row_mask, other=0).to(tl.int64)
        col = tl.program_id(0) % tl.cdiv(N, BLOCK_N) * BLOCK_N + tl.arange(0, BLOCK_N)
        x_base = X + (route // ROUTES_PER_INPUT)[None, :] * K
        # An expert-major weight can span more than 2^31 elements.
        weight_row = expert.to(tl.int64) * N + col
        # Accumulate the transposed tile: output columns are the dot's rows, so
        # MXFP4 weight rows feed the scaled dot as stored, without a transpose,
        # and the input rows load directly as the [BLOCK_K, BLOCK_M] operand.
        acc = tl.full((BLOCK_N, BLOCK_M), 0, tl.float32)
        for block in range(tl.cdiv(K, BLOCK_K)):
            k = block * BLOCK_K + tl.arange(0, BLOCK_K)
            x = tl.load(
                x_base + k[:, None], mask=(k < K)[:, None] & row_mask[None, :], other=0
            )
            if MXFP4:
                byte = block * (BLOCK_K // 2) + tl.arange(0, BLOCK_K // 2)
                group = block * (BLOCK_K // 32) + tl.arange(0, BLOCK_K // 32)
                packed = tl.load(
                    W + weight_row[:, None] * (K // 2) + byte[None, :],
                    mask=(col < N)[:, None] & (byte < K // 2)[None, :],
                    other=0,
                )
                scales = tl.load(
                    S + weight_row[:, None] * (K // 32) + group[None, :],
                    mask=(col < N)[:, None] & (group < K // 32)[None, :],
                    other=0,
                )
                # gfx950 lowers the E2M1 operand to hardware scaled upcasts.
                # fast_math skips the per-element NaN select for E8M0 scale
                # 0xFF, which no finite checkpoint weight uses.
                acc = tl.dot_scaled(
                    packed,
                    scales,
                    "e2m1",
                    x,
                    None,
                    "bf16",
                    acc,
                    fast_math=True,
                )
            else:
                weight = tl.load(
                    W
                    + expert.to(tl.int64) * (K * N)
                    + k[:, None].to(tl.int64) * N
                    + col[None, :],
                    mask=(k < K)[:, None] & (col < N)[None, :],
                    other=0,
                )
                acc = tl.dot(tl.trans(weight), x, acc)
        acc = tl.trans(acc)
        if APPLY_RELU2:
            positive = tl.maximum(acc.to(tl.bfloat16).to(tl.float32), 0.0)
            acc = positive * positive
        tl.store(
            Out + route[:, None] * N + col[None, :],
            acc,
            mask=row_mask[:, None] & (col < N)[None, :],
        )


@triton.jit
def _route_plan(
    Ids,
    SortedRoutes,
    ExpertStarts,
    TileEnds,
    Out,
    routes,
    expert_start,
    routes_per_program,
    H: tl.constexpr,
    EXPERTS: tl.constexpr,
    BLOCK_E: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_R: tl.constexpr,
    COUNT_BLOCK: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Group the local routes by expert and zero the other routes' output rows.

    Ids holds the flattened global expert ID of each of the routes. Program b
    owns routes [b * routes_per_program, (b + 1) * routes_per_program).
    Program (b, c) zeroes columns [c * BLOCK_H, (c + 1) * BLOCK_H) of the H-wide
    Out rows of its nonlocal routes. Program (b, 0) also places its local routes
    into SortedRoutes, ordered by local expert and then by route index. It
    counts all routes, COUNT_BLOCK at a time, to find the expert boundaries, so
    the order needs no communication between programs; the launch caps the
    program count, which keeps the total work linear in the route count.
    Program (0, 0) also writes ExpertStarts (EXPERTS + 1 entries) and TileEnds,
    each expert's exclusive end in the grid of BLOCK_M-row tiles.
    """
    block = tl.program_id(0)
    first_route = block * routes_per_program
    end_route = tl.minimum(first_route + routes_per_program, routes)
    col = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    for first in range(first_route, end_route, BLOCK_R):
        route = first + tl.arange(0, BLOCK_R)
        expert = tl.load(Ids + route, mask=route < end_route, other=-1) - expert_start
        nonlocal_route = (route < end_route) & ((expert < 0) | (expert >= EXPERTS))
        tl.store(
            Out + route[:, None].to(tl.int64) * H + col[None, :],
            tl.zeros((BLOCK_R, BLOCK_H), Out.dtype.element_ty),
            mask=nonlocal_route[:, None] & (col < H)[None, :],
        )
    if tl.program_id(1) == 0:
        experts = tl.arange(0, BLOCK_E)
        local = (experts < EXPERTS)[None, :]
        # Histogram bins [0, BLOCK_E) count every local route by expert and
        # [BLOCK_E, 2 * BLOCK_E) those before this program's slice; nonlocal
        # routes land in the last bin, which is dropped.
        BINS: tl.constexpr = 4 * BLOCK_E
        binned = tl.zeros((BINS,), tl.int32)
        for first in range(0, routes, COUNT_BLOCK):
            counted = first + tl.arange(0, COUNT_BLOCK)
            counted_expert = (
                tl.load(Ids + counted, mask=counted < routes, other=-1) - expert_start
            )
            counted_local = (counted_expert >= 0) & (counted_expert < EXPERTS)
            binned += tl.histogram(
                tl.where(counted_local, counted_expert, BINS - 1).to(tl.int32), BINS
            )
            binned += tl.histogram(
                tl.where(
                    counted_local & (counted < first_route),
                    BLOCK_E + counted_expert,
                    BINS - 1,
                ).to(tl.int32),
                BINS,
            )
        bin_rows = tl.reshape(binned, (4, BLOCK_E))
        row = tl.arange(0, 4)[:, None]
        counts = tl.sum(tl.where(row == 0, bin_rows, 0), 0)
        earlier = tl.sum(tl.where(row == 1, bin_rows, 0), 0)
        starts = tl.cumsum(counts, 0) - counts
        if block == 0:
            tl.store(ExpertStarts + experts, starts, mask=experts < EXPERTS)
            tl.store(ExpertStarts + EXPERTS, tl.sum(counts, 0))
            tiles = (counts + BLOCK_M - 1) // BLOCK_M
            tl.store(TileEnds + experts, tl.cumsum(tiles, 0), mask=experts < EXPERTS)
        # A route's slot is its expert's start, the expert's routes before this
        # BLOCK_R-route step, and those before it within the step.
        offsets = starts + earlier
        for first in range(first_route, end_route, BLOCK_R):
            route = first + tl.arange(0, BLOCK_R)
            expert = (
                tl.load(Ids + route, mask=route < end_route, other=-1) - expert_start
            )
            hits = ((expert[:, None] == experts[None, :]) & local).to(tl.int32)
            rank = tl.cumsum(hits, 0) - hits + offsets[None, :]
            tl.store(
                SortedRoutes + tl.sum(rank * hits, 1),
                route,
                mask=tl.sum(hits, 1) > 0,
            )
            offsets += tl.sum(hits, 0)


def _plan_routes(
    topk_ids: torch.Tensor,
    expert_start: int,
    local_experts: int,
    block_rows: int,
    hidden: int,
    output_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Group local routes by expert with _route_plan.

    Returns the [routes, hidden] output with zeroed nonlocal rows (local rows
    are left for the down projection), int32 sorted routes [routes] (local
    routes first), expert starts [local_experts + 1], and the exclusive tile
    end [local_experts] of each expert in the grid of block_rows-row tiles.
    """
    routes = topk_ids.numel()
    device = topk_ids.device
    outputs = torch.empty((routes, hidden), dtype=output_dtype, device=device)
    sorted_routes = torch.empty(routes, dtype=torch.int32, device=device)
    starts = torch.empty(local_experts + 1, dtype=torch.int32, device=device)
    tile_ends = torch.empty(local_experts, dtype=torch.int32, device=device)
    # Every program counts all routes, so capping the program count keeps the
    # plan linear in the route count; the programs count in parallel. Each
    # owns a slice of whole 32-route steps: decode batches keep one step each.
    # Prefill-size batches count in wider steps on more warps.
    block_routes, max_programs, block_hidden = 32, 256, 1024
    count_block, num_warps = (512, 4) if routes <= 4096 else (2048, 8)
    steps = triton.cdiv(routes, block_routes)
    routes_per_program = triton.cdiv(steps, min(steps, max_programs)) * block_routes
    _route_plan[
        (triton.cdiv(routes, routes_per_program), triton.cdiv(hidden, block_hidden))
    ](
        topk_ids.reshape(-1).contiguous(),
        sorted_routes,
        starts,
        tile_ends,
        outputs,
        routes,
        expert_start,
        routes_per_program,
        H=hidden,
        EXPERTS=local_experts,
        BLOCK_E=triton.next_power_of_2(local_experts),
        BLOCK_M=block_rows,
        BLOCK_R=block_routes,
        COUNT_BLOCK=count_block,
        BLOCK_H=block_hidden,
        num_warps=num_warps,
    )
    return outputs, sorted_routes, starts, tile_ends


@register_kernel(
    "moe",
    "relu2_routes",
    name="triton_relu2_moe_routes",
    solution="triton",
    signatures=format_signatures("x", "dense", {torch.bfloat16}),
    priority=Priority.PORTABLE,
)
def triton_relu2_moe_routes(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    expert_start: int,
    up: torch.Tensor,
    down: torch.Tensor,
    up_scale: torch.Tensor | None,
    down_scale: torch.Tensor | None,
    output_dtype: torch.dtype,
) -> torch.Tensor:
    """Compute unweighted squared-ReLU projections for selected routes.

    E is the number of experts owned by this rank, H the hidden width, and I
    the intermediate width of its tensor-parallel shard.

    Args:
        x: Contiguous BF16 input of shape [tokens, H].
        topk_ids: Global expert IDs of shape [tokens, top_k], in route order.
        expert_start: Global ID of the first of the E consecutive local experts.
        up: BF16 weights [E, H, I] or packed MXFP4 bytes [E, I, H / 2].
        down: BF16 weights [E, I, H] or packed MXFP4 bytes [E, H, I / 2].
        up_scale: E8M0 scale bytes [E, I, H / 32] for MXFP4, or None for BF16.
        down_scale: E8M0 scale bytes [E, H, I / 32] for MXFP4, or None for BF16.
        output_dtype: BF16 for complete projections or FP32 for TP partials.

    Returns:
        Contiguous [tokens * top_k, H] projections in flattened route order.
        Rows for experts owned by another rank are zero-filled.
    """
    routes = topk_ids.numel()
    hidden = x.size(1)
    local_experts = up.size(0)
    intermediate = up.size(1) if up_scale is not None else up.size(2)
    if routes == 0:
        return torch.empty((0, hidden), dtype=output_dtype, device=x.device)
    # Each row tile streams its expert's weights once: decode batches (a few
    # routes per expert) take 16-row tiles, prefill batches 64-row tiles.
    block_rows = 16 if routes <= 4096 else 64
    # Nonlocal routes have zero contribution on this EP rank.
    outputs, sorted_routes, starts, tile_ends = _plan_routes(
        topk_ids, expert_start, local_experts, block_rows, hidden, output_dtype
    )
    # Each nonempty expert has at most one partial tile. A static upper bound
    # keeps the launch graph-capturable even when routes change every step.
    tile_bound = min(routes, routes // block_rows + local_experts)
    activated = torch.empty((routes, intermediate), device=x.device, dtype=x.dtype)
    mxfp4 = up_scale is not None
    # (BLOCK_N, BLOCK_K, stages) measured on gfx950 for MXFP4. With 16-row
    # tiles the up projection streams 512-wide K tiles of 64 columns in two
    # stages, the down projection 256-wide K tiles of 128 columns in three;
    # 64-row tiles take 128x128 tiles in two stages for both.
    if not mxfp4:
        up_tile = down_tile = (64, 64, 2)
    elif block_rows == 16:
        up_tile, down_tile = (64, 512, 2), (128, 256, 3)
    else:
        up_tile = down_tile = (128, 128, 2)
    for inp, w, scale, out, routes_per_input, relu2, (block_n, block_k, stages) in (
        (x, up, up_scale, activated, topk_ids.size(1), True, up_tile),
        (activated, down, down_scale, outputs, 1, False, down_tile),
    ):
        _route_projection[(tile_bound * triton.cdiv(out.size(1), block_n),)](
            inp,
            w,
            scale,
            sorted_routes,
            starts,
            tile_ends,
            out,
            N=out.size(1),
            K=inp.size(1),
            EXPERTS=local_experts,
            ROUTES_PER_INPUT=routes_per_input,
            APPLY_RELU2=relu2,
            MXFP4=mxfp4,
            BLOCK_E=triton.next_power_of_2(local_experts),
            BLOCK_M=block_rows,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            num_stages=stages,
        )
    return outputs


@triton.jit
def _expert_norm_combine(
    Routes,
    Ids,
    Weights,
    Scales,
    Out,
    EPS: tl.constexpr,
    START: tl.constexpr,
    EXPERTS: tl.constexpr,
    H: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Normalize expert routes and sum their weighted outputs per token.

    Route r = token * TOP_K + slot indexes a row of Routes and the matching
    entries in flattened Ids and Weights. Only experts in the local range
    [START, START + EXPERTS) contribute. Each row rounds to BF16 before RMS
    normalization across H channels in FP32. Apply the per-channel gain at
    Scales[expert_id - START] and round to BF16 before weighting. Accumulate
    the weighted rows in slot order into the FP32 output Out[token].
    """
    token = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, BLOCK)
    total = tl.full((BLOCK,), 0, tl.float32)
    for slot in range(TOP_K):
        route = token * TOP_K + slot
        expert = tl.load(Ids + route) - START
        if (expert >= 0) & (expert < EXPERTS):
            # A TP reduction can supply FP32 partial projections; the full
            # down projection rounds to BF16 before the per-expert RMSNorm.
            row = (
                tl.load(Routes + route * H + col, mask=col < H, other=0)
                .to(tl.bfloat16)
                .to(tl.float32)
            )
            gamma = tl.load(
                Scales + expert.to(tl.int64) * H + col, mask=col < H, other=0
            )
            normalized = (row * tl.rsqrt(tl.sum(row * row, 0) / H + EPS) * gamma).to(
                tl.bfloat16
            )
            total += normalized.to(tl.float32) * tl.load(Weights + route)
    tl.store(Out + token * H + col, total, mask=col < H)


@register_kernel(
    "moe",
    "expert_norm_combine",
    name="triton_expert_norm_combine",
    solution="triton",
    signatures=format_signatures("x", "dense", {torch.bfloat16, torch.float32}),
    priority=Priority.PORTABLE,
)
def triton_expert_norm_combine(
    routes: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    scale: torch.Tensor,
    expert_start: int,
    eps: float,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Normalize complete expert outputs and sum their weighted contributions.

    Args:
        routes: Contiguous BF16 or FP32 down projections [tokens * top_k, hidden].
            Completed FP32 TP sums round to BF16 before normalization.
        ids: Global int32 or int64 expert IDs [tokens, top_k].
        weights: BF16 or FP32 routing coefficients [tokens, top_k].
        scale: FP32 RMSNorm gains [experts, hidden]. Row zero corresponds to
            expert_start; IDs outside this table contribute zero.
        expert_start: First global expert ID represented in scale.
        eps: Term added to each route's mean square before normalization.
        out: Contiguous FP32 [tokens, hidden] destination, such as memory a
            later all-reduce reads in place, or None to allocate one.

    Returns:
        FP32 [tokens, hidden] weighted sum over the experts represented on this
        rank, in ``out`` when given.
    """
    hidden = scale.size(1)
    outputs = (
        torch.empty((ids.size(0), hidden), dtype=torch.float32, device=routes.device)
        if out is None
        else out
    )
    if ids.size(0):
        _expert_norm_combine[(ids.size(0),)](
            routes,
            ids,
            weights,
            scale,
            outputs,
            EPS=eps,
            START=expert_start,
            EXPERTS=scale.size(0),
            H=hidden,
            TOP_K=ids.size(1),
            BLOCK=triton.next_power_of_2(hidden),
            enable_fp_fusion=False,
        )
    return outputs
