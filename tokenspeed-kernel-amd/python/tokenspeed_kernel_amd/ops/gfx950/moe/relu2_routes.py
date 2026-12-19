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

"""Squared-ReLU expert routes with MXFP4 weights and BF16 inputs, for gfx950.

The Gluon port of the portable Triton ``_route_projection``
(``tokenspeed_kernel/ops/moe/_triton/relu2.py``). It keeps that kernel's grid
of row tiles by output column blocks, its tile shapes, and its inner product:
each packed weight tile is upcast to BF16 with its E8M0 scales by the gfx950
scaled conversion and multiplied with the BF16 input tile by a BF16 MFMA, in
the same instruction shape, operand layouts and K order, so the projections
match the Triton kernel's bit for bit. Weight, scale and input tiles stream
into LDS with direct-to-LDS loads, ``STAGES`` K blocks in flight.

The E8M0 scales come in one of two byte orders (:class:`Relu2ScaleLayout`):
the checkpoint's rows, or tile-contiguous blocks (made once at weight load)
in which each K step of a decode tile copies one contiguous 1 KiB block
instead of 8-16 bytes from each of 64-128 rows. The copies land in LDS the
same way in both, so the sums are the same.

The packed weights also come in one of two byte orders
(:class:`Relu2WeightLayout`): the checkpoint's rows, read through LDS as
above, or MFMA blocks (made once at weight load) whose 1 KiB blocks hold the
16x16x32 MFMA's operand registers lane by lane. Decode tiles (16 and 32 rows)
then load each wave's weights from HBM straight into its operand registers
(``gluon_relu2_moe_routes_blocks_gfx950``), and prefill tiles (64 rows) copy
the blocks into LDS and read them back in the 32x32x16 MFMA's operand order
(``gluon_relu2_moe_routes_blocks_lds_gfx950``). Every kernel multiplies the
same operands in the same MFMA and K order, so all of them give the same bits.
"""

from __future__ import annotations

import enum
import math

import torch
from tokenspeed_kernel_amd._extern import extern_compile_options, wave_uniform_i32
from tokenspeed_kernel_amd._triton import gl, gluon, triton
from tokenspeed_kernel_amd.ops.gfx950.moe.relu2_routes_plan import (
    plan_relu2_routes_gfx950,
)

__all__ = [
    "Relu2ScaleLayout",
    "Relu2WeightCopies",
    "Relu2WeightLayout",
    "launch_gluon_relu2_moe_routes_gfx950",
    "project_relu2_moe_routes_gfx950",
    "relu2_routes_block_rows",
    "relu2_routes_scale_tiles",
    "relu2_routes_weight_copies",
]

_NUM_WARPS = 4
_MX_BLOCK = 32
_MX_BLOCK_GL = gl.constexpr(_MX_BLOCK)
# (BLOCK_N, BLOCK_K, STAGES, COPY_FIRST) of the up and down projections for
# each row-tile height, measured on gfx950 (MI350X, Ergo EP8 rank). Decode
# batches take 16-row tiles, as in Triton: the up projection streams
# 512-wide K tiles of 64 columns in two stages, the down projection 256-wide
# K tiles of 128 columns in three. Past 3072 routes (384 rows of top-8) an
# expert's routes span several 16-row tiles that each stream its weights,
# and 32-row tiles of 128x256 in two stages are faster (5% at 448 rows,
# within 1% at 384). Prefill batches (above 4096 routes) take Triton's
# 64-row tiles of 128x128. COPY_FIRST starts each step's copies before its
# LDS reads: it pays where one block is in flight and every step waits on
# memory (the 16-row up projection: 0.962 against 0.995 of the Triton time
# at 56 rows, and 0.982 against 1.045 on recorded 7-row routing); elsewhere
# reading first measured as fast or faster. Deeper rings (3-6 stages of
# 128- to 512-wide K tiles) measured slower on average at 7-56 rows, and so
# did a persistent grid of two programs a CU running these tiles (1.01-1.48x
# up to 448 rows): the hardware dispatcher balances the programs across CUs
# better than a fixed assignment of tiles to programs.
_TILES = {
    16: ((64, 512, 2, True), (128, 256, 3, False)),
    32: ((128, 256, 2, False), (128, 256, 2, False)),
    64: ((128, 128, 2, False), (128, 128, 2, False)),
}


def relu2_routes_block_rows(routes: int) -> int:
    """Return the row-tile height for a batch of ``routes`` routes: the
    ``block_rows`` of its plan (``plan_relu2_routes_gfx950``) and of its
    projections (:func:`project_relu2_moe_routes_gfx950`)."""
    if routes <= 3072:
        return 16
    return 32 if routes <= 4096 else 64


class Relu2ScaleLayout(enum.Enum):
    """Byte order of the E8M0 scales of the packed MXFP4 expert weights.

    ROWS is the checkpoint's: ``[E, N, K / 32]``, row-major. TILES keeps that
    shape but stores each expert's ``[N, K / 32]`` scales as
    ``[N / TN, K / TK, TN, TK / 32]`` blocks, with ``(TN, TK)`` the
    projection's :func:`relu2_routes_scale_tiles` entry. The packed weights
    stay in checkpoint order in both.
    """

    ROWS = "rows"
    TILES = "tiles"


def relu2_routes_scale_tiles() -> tuple[tuple[int, int], tuple[int, int]]:
    """Return the ``(TN, TK)`` scale blocks of :attr:`Relu2ScaleLayout.TILES`
    for the up and the down projection: the (BLOCK_N, BLOCK_K) of their
    16-row decode tiles, so each K step of such a tile reads one block."""
    up, down = _TILES[16]
    return up[:2], down[:2]


class Relu2WeightLayout(enum.Enum):
    """Byte order of the packed MXFP4 expert weights.

    ROWS is the checkpoint's: ``[E, N, K / 2]``, row-major. BLOCKS keeps that
    shape but stores each expert's ``[N, K / 2]`` bytes as 1 KiB blocks of 16
    rows by 64 bytes (128 inputs): 16-row groups major, then the 128-input
    chunks, block ``(g16, c)`` at byte ``(g16 * K / 128 + c) * 1024`` of the
    expert. Byte ``256 g + 16 r + 4 m + b`` of a block holds byte
    ``16 m + 4 g + b`` of the chunk in row ``16 g16 + r`` (``m, g, b < 4``,
    ``r < 16``): a wave's 16-byte loads at lane ``16 g + r`` give each lane its
    16x16x32 MFMA operand registers for the chunk's four MFMAs.
    """

    ROWS = "rows"
    BLOCKS = "blocks"


# (BLOCK_N, BLOCK_K, STAGES, COPY_FIRST) of gluon_relu2_moe_routes_blocks_gfx950
# for the up and down projections of the decode tiles. BLOCK_N x BLOCK_K are
# the tiled scales' blocks (relu2_routes_scale_tiles), which the kernel reads
# one per K step. Measured on recorded routing with cold weights (MI350X, Ergo
# EP8 rank, moe6 round 8): the up projection keeps two stages (three CTAs a CU
# by LDS) and the down projection four at 16 rows; at 32 rows four stages of
# up take 137 KB of LDS (one CTA a CU) and lose, so both keep two.
_BLOCK_TILES = {
    16: ((64, 512, 2, True), (128, 256, 4, False)),
    32: ((64, 512, 2, True), (128, 256, 2, False)),
}


class Relu2WeightCopies(enum.IntEnum):
    """How a row tile's weight copies use the L2 cache.

    CACHED copies allocate in L2 (the default load policy), so the row tiles
    of one expert that run at the same time can share its weights there.
    NONTEMPORAL copies set the non-temporal bit (``.cg``): the weights stream
    past L2 without displacing what other loads keep there. LONE_NONTEMPORAL
    streams the weights of an expert with one row tile non-temporally and
    keeps an expert with several row tiles cached, as vLLM's Ergo expert
    kernel does. Scales and inputs stay cached in every mode: later K steps
    and other column blocks read them again.
    """

    CACHED = 0
    NONTEMPORAL = 1
    LONE_NONTEMPORAL = 2


# The weight copies' cache policy for each weight layout and row-tile height,
# both projections, measured on recorded routing with cold weights (MI350X).
# ROWS: 16-row tiles give most experts one tile, which reads each weight byte
# once, so they stream the weights past L2 (NONTEMPORAL / CACHED time: 0.95
# at 7 rows, 0.96 at 56). 32- and 64-row tiles keep cached copies: the tiles
# of a hot expert share its weights in L2, and non-temporal copies gained
# nothing at 448 rows. BLOCKS: the decode tiles' loads into registers stream
# a lone tile's weights past L2 and keep an expert with several tiles cached
# (0.88-0.91x of all-NONTEMPORAL where each expert has two tiles: 56 rows of
# recorded routing on 3 experts), and the prefill tiles copy cached as with
# ROWS.
_WEIGHT_COPIES = {
    Relu2WeightLayout.ROWS: {
        16: Relu2WeightCopies.NONTEMPORAL,
        32: Relu2WeightCopies.CACHED,
        64: Relu2WeightCopies.CACHED,
    },
    Relu2WeightLayout.BLOCKS: {
        16: Relu2WeightCopies.LONE_NONTEMPORAL,
        32: Relu2WeightCopies.LONE_NONTEMPORAL,
        64: Relu2WeightCopies.CACHED,
    },
}


def relu2_routes_weight_copies(
    block_rows: int, weight_layout: Relu2WeightLayout
) -> Relu2WeightCopies:
    """Return the cache policy of the weight loads for ``block_rows``-row
    tiles of weights in ``weight_layout``: the ``weight_copies`` of
    :func:`project_relu2_moe_routes_gfx950` that serving passes."""
    return _WEIGHT_COPIES[weight_layout][block_rows]


def _launch_metadata(grid, kernel, args):
    """Expose the weight bytes of the projection to Proton, as an upper
    bound: every program of the static grid streams its weight tile."""
    n, k = args["N"], args["K"]
    return {
        "name": kernel.name,
        "bytes": grid[0] * args["BLOCK_N"] * (k // 2 + k // _MX_BLOCK),
    }


@gluon.constexpr_function
def _log2(n):
    return int(math.log2(n))


@gluon.constexpr_function
def _mfma_layout(instr_m, num_warps):
    # The transposed MFMA of the Triton kernel's dot: weight columns are the
    # rows of the [BLOCK_N, BLOCK_M] accumulator, warps split them.
    return gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[instr_m, instr_m, 512 // instr_m],
        transposed=True,
        warps_per_cta=[num_warps, 1],
    )


@gluon.constexpr_function
def _packed_layouts(block_n, block_bytes, num_warps):
    """Return the direct-to-LDS load layout and the LDS layout of a
    [block_n, block_bytes] packed weight tile.

    A lane copies 16 bytes; the lanes of a wave cover whole rows and the rows
    one copy writes sit next to each other in LDS, so every copy lands as one
    1 KiB run. The low row bits go to the waves and then to the copies, and
    8 bytes of padding a KiB spread the operand reads over the banks.
    """
    byte_bits = _log2(block_bytes)
    warp_bits = _log2(num_warps)
    lane_byte_bits = byte_bits - 4
    lane_row_bits = 6 - lane_byte_bits
    reg_row_bits = _log2(block_n) - warp_bits - lane_row_bits
    reg_rows = [[1 << (warp_bits + i), 0] for i in range(reg_row_bits)]
    lane_rows = [[1 << (warp_bits + reg_row_bits + i), 0] for i in range(lane_row_bits)]
    warps = [[1 << i, 0] for i in range(warp_bits)]
    load = gl.DistributedLinearLayout(
        [[0, 1 << i] for i in range(4)] + reg_rows,
        [[0, 16 << i] for i in range(lane_byte_bits)] + lane_rows,
        warps,
        [],
        [block_n, block_bytes],
    )
    shared = gl.PaddedSharedLayout(
        [[1024, 8]],
        [[0, 1 << i] for i in range(byte_bits)] + lane_rows + warps + reg_rows,
        [],
        [block_n, block_bytes],
    )
    return load, shared


@gluon.constexpr_function
def _input_layouts(block_k, block_m, num_warps):
    """Return the direct-to-LDS load layout and the LDS layout of a
    [block_k, block_m] BF16 input tile (column m is one route's input row).

    A lane copies 8 consecutive K elements; a copy writes 512 contiguous
    elements of one or two routes, padded after every 512.
    """
    k_bits = _log2(block_k)
    warp_bits = _log2(num_warps)
    lane_k_bits = min(k_bits - 3, 6)
    lane_m_bits = 6 - lane_k_bits
    reg_m_bits = _log2(block_m) - warp_bits - lane_m_bits
    reg_m = [[0, 1 << (warp_bits + i)] for i in range(reg_m_bits)]
    lane_m = [[0, 1 << (warp_bits + reg_m_bits + i)] for i in range(lane_m_bits)]
    warps = [[0, 1 << i] for i in range(warp_bits)]
    load = gl.DistributedLinearLayout(
        [[1 << i, 0] for i in range(3)] + reg_m,
        [[8 << i, 0] for i in range(lane_k_bits)] + lane_m,
        warps,
        [],
        [block_k, block_m],
    )
    shared = gl.PaddedSharedLayout(
        [[512, 16 if block_m == 16 else 8]],
        [[1 << i, 0] for i in range(k_bits)] + lane_m + warps + reg_m,
        [],
        [block_k, block_m],
    )
    return load, shared


@gluon.constexpr_function
def _scale_layout(block_n, groups, instr_m, num_warps):
    """Return the register layout a [block_n, groups] E8M0 scale tile is read
    from LDS in.

    It is the scaled upcast's operand layout for one scale per 32 elements:
    a lane holds every scale of the weight row whose MFMA operand it holds.
    """
    warp_bits = _log2(num_warps)
    lane_bits = _log2(instr_m)
    reg_row_bits = _log2(block_n) - lane_bits - warp_bits
    return gl.DistributedLinearLayout(
        [[0, 1 << i] for i in range(_log2(groups))]
        + [[instr_m * num_warps << i, 0] for i in range(reg_row_bits)],
        [[1 << i, 0] for i in range(lane_bits)] + [[0, 0]] * (6 - lane_bits),
        [[instr_m << i, 0] for i in range(warp_bits)],
        [],
        [block_n, groups],
    )


@gluon.constexpr_function
def _scale_copy_layout(block_n, groups, num_warps):
    """Return the direct-to-LDS load layout of a [block_n, groups] E8M0 scale
    tile: 4 bytes a lane (rows of K / 32 bytes stay 4-byte aligned since the
    launcher requires K % 128 == 0), the lanes of a wave over whole rows."""
    lanes_k = groups // 4
    return gl.BlockedLayout([1, 4], [64 // lanes_k, lanes_k], [num_warps, 1], [1, 0])


@gluon.jit
def _tiled_offset(
    row, col, TILE_ROWS: gl.constexpr, TILE_COLS: gl.constexpr, COLS: gl.constexpr
):
    """Offset of element (row, col) of a [N, COLS] matrix stored as
    [N / TILE_ROWS, COLS / TILE_COLS, TILE_ROWS, TILE_COLS] blocks.

    Additive over a tile: offset(r0 + r, c0 + c) = offset(r0, c0) +
    offset(r, c) when r0 and c0 are multiples of the tile's rows and
    columns, and the tile's dims and the block's divide each other.
    """
    return (
        row // TILE_ROWS * (TILE_ROWS * COLS)
        + row % TILE_ROWS * TILE_COLS
        + col // TILE_COLS * (TILE_ROWS * TILE_COLS)
        + col % TILE_COLS
    )


@gluon.jit
def _copy_block(
    w_ptr,
    w_offsets,
    w_bytes,
    s_ptr,
    s_offsets,
    s_groups,
    x_ptr,
    x_offsets,
    x_cols_ok,
    x_k,
    w_slot,
    s_slot,
    x_slot,
    block,
    K: gl.constexpr,
    BLOCK_K: gl.constexpr,
    TILED_SCALES: gl.constexpr,
    S_TILE_N: gl.constexpr,
    S_TILE_K: gl.constexpr,
    W_CACHE: gl.constexpr,
):
    """Start the direct-to-LDS copies of K block ``block``'s weight, scale
    and input tiles into one stage. ``W_CACHE`` is the weight copies' cache
    modifier ("" or ".cg", see :class:`Relu2WeightCopies`).

    Masked lanes read out of bounds, which the buffer loads turn into zeros
    in LDS, so a K tail stays zero in every operand; only a partial last
    block masks K. Input columns of absent routes feed only accumulator
    columns that are never stored.
    """
    byte0 = block * (BLOCK_K // 2)
    group0 = block * (BLOCK_K // _MX_BLOCK_GL)
    k0 = block * BLOCK_K
    if TILED_SCALES:
        # The block's first scale column in the tile-contiguous storage.
        s_step = _tiled_offset(
            0, group0, S_TILE_N, S_TILE_K // _MX_BLOCK_GL, K // _MX_BLOCK_GL
        )
    else:
        s_step = group0
    if K % BLOCK_K == 0:
        gl.amd.cdna4.async_copy.buffer_load_to_shared(
            w_slot, w_ptr, w_offsets + byte0, cache_modifier=W_CACHE
        )
        gl.amd.cdna4.async_copy.buffer_load_to_shared(s_slot, s_ptr, s_offsets + s_step)
        gl.amd.cdna4.async_copy.buffer_load_to_shared(
            x_slot, x_ptr, x_offsets + k0, mask=x_cols_ok[None, :]
        )
    else:
        gl.amd.cdna4.async_copy.buffer_load_to_shared(
            w_slot,
            w_ptr,
            w_offsets + byte0,
            mask=(w_bytes < K // 2 - byte0)[None, :],
            cache_modifier=W_CACHE,
        )
        gl.amd.cdna4.async_copy.buffer_load_to_shared(
            s_slot,
            s_ptr,
            s_offsets + s_step,
            mask=(s_groups < K // _MX_BLOCK_GL - group0)[None, :],
        )
        gl.amd.cdna4.async_copy.buffer_load_to_shared(
            x_slot,
            x_ptr,
            x_offsets + k0,
            mask=(x_k < K - k0)[:, None] & x_cols_ok[None, :],
        )


@gluon.jit
def _read_stage(
    w_slot,
    s_slot,
    x_slot,
    DOT_PACKED: gl.constexpr,
    SCALES: gl.constexpr,
    DOT_X: gl.constexpr,
):
    """Read one stage's packed weights, scales and inputs from LDS."""
    return w_slot.load(DOT_PACKED), s_slot.load(SCALES), x_slot.load(DOT_X)


@gluon.jit
def _accumulate(acc, packed, scales, x):
    """Upcast the packed weights with their scales and accumulate one block."""
    weight = gl.amd.cdna4.scaled_upcast(packed, scales, gl.bfloat16, axis=1)
    return gl.amd.cdna4.mfma(weight, x, acc)


@gluon.jit
def _stream_tile(
    acc,
    w_ptr,
    w_offsets,
    w_bytes,
    s_ptr,
    s_offsets,
    s_groups,
    X,
    x_offsets,
    x_cols_ok,
    x_k,
    w_smem,
    s_smem,
    x_smem,
    dot_packed: gl.constexpr,
    scale_layout: gl.constexpr,
    dot_x: gl.constexpr,
    K: gl.constexpr,
    BLOCK_K: gl.constexpr,
    K_BLOCKS: gl.constexpr,
    STAGES: gl.constexpr,
    COPY_FIRST: gl.constexpr,
    TILED_SCALES: gl.constexpr,
    S_TILE_N: gl.constexpr,
    S_TILE_K: gl.constexpr,
    W_CACHE: gl.constexpr,
):
    """Stream one row tile's K blocks through the LDS ring and accumulate
    them into ``acc``; the weight copies use cache modifier ``W_CACHE``."""
    for stage in gl.static_range(STAGES - 1):
        if stage < K_BLOCKS:
            _copy_block(
                w_ptr,
                w_offsets,
                w_bytes,
                s_ptr,
                s_offsets,
                s_groups,
                X,
                x_offsets,
                x_cols_ok,
                x_k,
                w_smem.index(stage),
                s_smem.index(stage),
                x_smem.index(stage),
                stage,
                K,
                BLOCK_K,
                TILED_SCALES,
                S_TILE_N,
                S_TILE_K,
                W_CACHE,
            )
        gl.amd.cdna4.async_copy.commit_group()
    # Every iteration starts one block's copies and the last STAGES - 1
    # blocks run after the loop, so each wait counts a fixed number of
    # copies in flight (a conditional copy would make it count none).
    for block in range(K_BLOCKS - (STAGES - 1)):
        # This block's copies are done; the compiler's barrier after the
        # wait covers every wave's share and the stage the next copies
        # overwrite.
        gl.amd.cdna4.async_copy.wait_group(STAGES - 2)
        ahead = block + STAGES - 1
        if COPY_FIRST:
            _copy_block(
                w_ptr,
                w_offsets,
                w_bytes,
                s_ptr,
                s_offsets,
                s_groups,
                X,
                x_offsets,
                x_cols_ok,
                x_k,
                w_smem.index(ahead % STAGES),
                s_smem.index(ahead % STAGES),
                x_smem.index(ahead % STAGES),
                ahead,
                K,
                BLOCK_K,
                TILED_SCALES,
                S_TILE_N,
                S_TILE_K,
                W_CACHE,
            )
            gl.amd.cdna4.async_copy.commit_group()
        packed, scales, x = _read_stage(
            w_smem.index(block % STAGES),
            s_smem.index(block % STAGES),
            x_smem.index(block % STAGES),
            dot_packed,
            scale_layout,
            dot_x,
        )
        if not COPY_FIRST:
            _copy_block(
                w_ptr,
                w_offsets,
                w_bytes,
                s_ptr,
                s_offsets,
                s_groups,
                X,
                x_offsets,
                x_cols_ok,
                x_k,
                w_smem.index(ahead % STAGES),
                s_smem.index(ahead % STAGES),
                x_smem.index(ahead % STAGES),
                ahead,
                K,
                BLOCK_K,
                TILED_SCALES,
                S_TILE_N,
                S_TILE_K,
                W_CACHE,
            )
            gl.amd.cdna4.async_copy.commit_group()
        acc = _accumulate(acc, packed, scales, x)
    for tail in gl.static_range(STAGES - 1):
        if K_BLOCKS - (STAGES - 1) + tail >= 0:
            gl.amd.cdna4.async_copy.wait_group(STAGES - 2 - tail)
            packed, scales, x = _read_stage(
                w_smem.index((K_BLOCKS - (STAGES - 1) + tail) % STAGES),
                s_smem.index((K_BLOCKS - (STAGES - 1) + tail) % STAGES),
                x_smem.index((K_BLOCKS - (STAGES - 1) + tail) % STAGES),
                dot_packed,
                scale_layout,
                dot_x,
            )
            acc = _accumulate(acc, packed, scales, x)
    return acc


@gluon.jit(launch_metadata=_launch_metadata)
def gluon_relu2_moe_routes_gfx950(
    X,
    W,
    S,
    SortedRoutes,
    ExpertStarts,
    TileEnds,
    Out,
    N: gl.constexpr,
    K: gl.constexpr,
    EXPERTS: gl.constexpr,
    ROUTES_PER_INPUT: gl.constexpr,
    APPLY_RELU2: gl.constexpr,
    BLOCK_E: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    STAGES: gl.constexpr,
    INSTR_M: gl.constexpr,
    COPY_FIRST: gl.constexpr,
    TILED_SCALES: gl.constexpr,
    S_TILE_N: gl.constexpr,
    S_TILE_K: gl.constexpr,
    WEIGHT_COPIES: gl.constexpr,
):
    """Project local expert routes into their original output rows.

    SortedRoutes lists flattened route indices in order of local expert.
    ExpertStarts[e] and ExpertStarts[e + 1] delimit local expert e's slice,
    and TileEnds[e] is its exclusive end in the grid of BLOCK_M-row tiles.
    Route r reads input row X[r // ROUTES_PER_INPUT]. W holds packed MXFP4
    weights [EXPERTS, N, K / 2] and S their E8M0 scales [EXPERTS, N, K / 32];
    N is a multiple of BLOCK_N and K of 128. With TILED_SCALES, S holds each
    expert's scales in Relu2ScaleLayout.TILES blocks of S_TILE_N rows by
    S_TILE_K inputs.
    With APPLY_RELU2 the BF16-rounded projection's positive part is squared.
    Out rows are written in Out's dtype. COPY_FIRST starts each step's copies
    before reading its stage from LDS, instead of after. WEIGHT_COPIES is a
    :class:`Relu2WeightCopies` value.
    """
    NUM_WARPS: gl.constexpr = gl.num_warps()
    N_BLOCKS: gl.constexpr = (N + BLOCK_N - 1) // BLOCK_N
    K_BLOCKS: gl.constexpr = (K + BLOCK_K - 1) // BLOCK_K
    BLOCK_BYTES: gl.constexpr = BLOCK_K // 2
    GROUPS: gl.constexpr = BLOCK_K // _MX_BLOCK_GL
    # Programs run tile-major so the active tiles, which come first, are
    # dispatched before the trailing programs of the static grid bound exit.
    tile = gl.program_id(0) // N_BLOCKS
    lookup: gl.constexpr = gl.BlockedLayout([1], [64], [NUM_WARPS], [0])
    experts = gl.arange(0, BLOCK_E, layout=lookup)
    tile_ends = gl.load(TileEnds + experts, mask=experts < EXPERTS, other=0)
    # The expert drives the buffer descriptors' bases, which must sit in
    # SGPRs: a base the compiler cannot prove wave-uniform wraps every load
    # in a readfirstlane loop.
    expert = wave_uniform_i32(
        gl.sum(((tile >= tile_ends) & (experts < EXPERTS)).to(gl.int32), 0)
    )
    if expert < EXPERTS:
        first_tile = gl.load(TileEnds + expert - 1, mask=expert > 0, other=0)
        first_row = gl.load(ExpertStarts + expert) + (tile - first_tile) * BLOCK_M
        end_row = gl.load(ExpertStarts + expert + 1)
        col0 = gl.program_id(0) % N_BLOCKS * BLOCK_N

        mfma: gl.constexpr = _mfma_layout(INSTR_M, NUM_WARPS)
        dot_packed: gl.constexpr = gl.DotOperandLayout(
            operand_index=0, parent=mfma, k_width=4
        )
        dot_x: gl.constexpr = gl.DotOperandLayout(
            operand_index=1, parent=mfma, k_width=8
        )
        packed_layouts: gl.constexpr = _packed_layouts(BLOCK_N, BLOCK_BYTES, NUM_WARPS)
        input_layouts: gl.constexpr = _input_layouts(BLOCK_K, BLOCK_M, NUM_WARPS)
        scale_layout: gl.constexpr = _scale_layout(BLOCK_N, GROUPS, INSTR_M, NUM_WARPS)
        w_load: gl.constexpr = packed_layouts[0]
        x_load: gl.constexpr = input_layouts[0]
        s_load: gl.constexpr = _scale_copy_layout(BLOCK_N, GROUPS, NUM_WARPS)

        # Offsets inside one expert's weights fit int32; the expert-major
        # bank can exceed 2^31 bytes, so its base moves in int64.
        w_ptr = W + expert.to(gl.int64) * (N * (K // 2))
        s_ptr = S + expert.to(gl.int64) * (N * (K // _MX_BLOCK_GL))
        w_cols = col0 + gl.arange(0, BLOCK_N, layout=gl.SliceLayout(1, w_load))
        w_bytes = gl.arange(0, BLOCK_BYTES, layout=gl.SliceLayout(0, w_load))
        w_offsets = w_cols[:, None] * (K // 2) + w_bytes[None, :]
        s_groups = gl.arange(0, GROUPS, layout=gl.SliceLayout(0, s_load))
        if TILED_SCALES:
            # The tile's first row moves the base; the lanes' offsets within
            # the tile and each K block's step (_copy_block) add up.
            s_ptr += _tiled_offset(
                col0, 0, S_TILE_N, S_TILE_K // _MX_BLOCK_GL, K // _MX_BLOCK_GL
            )
            s_rows = gl.arange(0, BLOCK_N, layout=gl.SliceLayout(1, s_load))
            s_offsets = _tiled_offset(
                s_rows[:, None],
                s_groups[None, :],
                S_TILE_N,
                S_TILE_K // _MX_BLOCK_GL,
                K // _MX_BLOCK_GL,
            )
        else:
            s_cols = col0 + gl.arange(0, BLOCK_N, layout=gl.SliceLayout(1, s_load))
            s_offsets = s_cols[:, None] * (K // _MX_BLOCK_GL) + s_groups[None, :]

        x_rows = first_row + gl.arange(0, BLOCK_M, layout=gl.SliceLayout(0, x_load))
        x_cols_ok = x_rows < end_row
        x_route = gl.load(SortedRoutes + x_rows, mask=x_cols_ok, other=0)
        x_k = gl.arange(0, BLOCK_K, layout=gl.SliceLayout(1, x_load))
        # The launcher bounds X below 2^31 elements, so input offsets fit int32.
        x_offsets = (x_route // ROUTES_PER_INPUT)[None, :] * K + x_k[:, None]

        w_smem = gl.allocate_shared_memory(
            W.dtype.element_ty, [STAGES, BLOCK_N, BLOCK_BYTES], packed_layouts[1]
        )
        s_smem = gl.allocate_shared_memory(
            S.dtype.element_ty,
            [STAGES, BLOCK_N, GROUPS],
            gl.SwizzledSharedLayout(1, 1, 1, order=[1, 0]),
        )
        x_smem = gl.allocate_shared_memory(
            X.dtype.element_ty, [STAGES, BLOCK_K, BLOCK_M], input_layouts[1]
        )
        acc = gl.zeros([BLOCK_N, BLOCK_M], gl.float32, mfma)
        if WEIGHT_COPIES == 0:
            acc = _stream_tile(
                acc,
                w_ptr,
                w_offsets,
                w_bytes,
                s_ptr,
                s_offsets,
                s_groups,
                X,
                x_offsets,
                x_cols_ok,
                x_k,
                w_smem,
                s_smem,
                x_smem,
                dot_packed,
                scale_layout,
                dot_x,
                K,
                BLOCK_K,
                K_BLOCKS,
                STAGES,
                COPY_FIRST,
                TILED_SCALES,
                S_TILE_N,
                S_TILE_K,
                "",
            )
        elif WEIGHT_COPIES == 1:
            acc = _stream_tile(
                acc,
                w_ptr,
                w_offsets,
                w_bytes,
                s_ptr,
                s_offsets,
                s_groups,
                X,
                x_offsets,
                x_cols_ok,
                x_k,
                w_smem,
                s_smem,
                x_smem,
                dot_packed,
                scale_layout,
                dot_x,
                K,
                BLOCK_K,
                K_BLOCKS,
                STAGES,
                COPY_FIRST,
                TILED_SCALES,
                S_TILE_N,
                S_TILE_K,
                ".cg",
            )
        else:
            # Tiles of an expert with several run side by side and share its
            # weights in L2; a lone tile streams them past L2.
            if gl.load(TileEnds + expert) - first_tile > 1:
                acc = _stream_tile(
                    acc,
                    w_ptr,
                    w_offsets,
                    w_bytes,
                    s_ptr,
                    s_offsets,
                    s_groups,
                    X,
                    x_offsets,
                    x_cols_ok,
                    x_k,
                    w_smem,
                    s_smem,
                    x_smem,
                    dot_packed,
                    scale_layout,
                    dot_x,
                    K,
                    BLOCK_K,
                    K_BLOCKS,
                    STAGES,
                    COPY_FIRST,
                    TILED_SCALES,
                    S_TILE_N,
                    S_TILE_K,
                    "",
                )
            else:
                acc = _stream_tile(
                    acc,
                    w_ptr,
                    w_offsets,
                    w_bytes,
                    s_ptr,
                    s_offsets,
                    s_groups,
                    X,
                    x_offsets,
                    x_cols_ok,
                    x_k,
                    w_smem,
                    s_smem,
                    x_smem,
                    dot_packed,
                    scale_layout,
                    dot_x,
                    K,
                    BLOCK_K,
                    K_BLOCKS,
                    STAGES,
                    COPY_FIRST,
                    TILED_SCALES,
                    S_TILE_N,
                    S_TILE_K,
                    ".cg",
                )

        if APPLY_RELU2:
            positive = gl.maximum(acc.to(gl.bfloat16).to(gl.float32), 0.0)
            acc = positive * positive
        # Store four consecutive columns of one route a lane.
        store: gl.constexpr = gl.BlockedLayout([4, 1], [16, 4], [1, NUM_WARPS], [0, 1])
        result = gl.convert_layout(acc.to(Out.dtype.element_ty), store)
        rows = first_row + gl.arange(0, BLOCK_M, layout=gl.SliceLayout(0, store))
        rows_ok = rows < end_row
        route = gl.load(SortedRoutes + rows, mask=rows_ok, other=0).to(gl.int64)
        cols = col0 + gl.arange(0, BLOCK_N, layout=gl.SliceLayout(1, store))
        gl.store(
            Out + route[None, :] * N + cols[:, None],
            result,
            mask=rows_ok[None, :] & (cols < N)[:, None],
        )


@gluon.constexpr_function
def _block_regs_layout(block_n, block_bytes, num_warps):
    """Register layout of a [block_n / 16, block_bytes / 64, 64, 16] tile of
    weights in Relu2WeightLayout.BLOCKS order (16-row groups, 128-input
    chunks, lane slots, bytes): 16 contiguous bytes a lane, one 1 KiB block a
    wave load, the warps over the first row groups and the registers over
    the chunks and the remaining row groups."""
    group_bits = _log2(block_n // 16)
    warp_bits = _log2(num_warps)
    if group_bits < warp_bits:
        raise ValueError("A BLOCKS tile needs a 16-row group a warp")
    return gl.DistributedLinearLayout(
        [[0, 0, 0, 1 << i] for i in range(4)]
        + [[0, 1 << i, 0, 0] for i in range(_log2(block_bytes // 64))]
        + [[num_warps << i, 0, 0, 0] for i in range(group_bits - warp_bits)],
        [[0, 0, 1 << i, 0] for i in range(6)],
        [[1 << i, 0, 0, 0] for i in range(warp_bits)],
        [],
        [block_n // 16, block_bytes // 64, 64, 16],
    )


@gluon.constexpr_function
def _block_read_layout(block_n, block_bytes, num_warps):
    """Register layout a 32x32x16 MFMA operand reads a BLOCKS tile in from LDS:
    lane ``c + 32 h`` (row c of its warp's 32, K half h) reads lane slot
    ``16 g + c % 16`` of its row group, 16 bytes: K steps 0, 2, 4, 6 of a
    128-input chunk at ``g = h`` and steps 1, 3, 5, 7 at ``g = h + 2``."""
    if num_warps * 32 != block_n:
        raise ValueError("BLOCKS prefill tiles take one 32-row MFMA tile a warp")
    return gl.DistributedLinearLayout(
        [[0, 0, 0, 1], [0, 0, 0, 2], [0, 0, 0, 4], [0, 0, 0, 8], [0, 0, 32, 0]]
        + [[0, 1 << i, 0, 0] for i in range(_log2(block_bytes // 64))],
        [
            [0, 0, 1, 0],
            [0, 0, 2, 0],
            [0, 0, 4, 0],
            [0, 0, 8, 0],
            [1, 0, 0, 0],
            [0, 0, 16, 0],
        ],
        [[2 << i, 0, 0, 0] for i in range(_log2(num_warps))],
        [],
        [block_n // 16, block_bytes // 64, 64, 16],
    )


@gluon.jit
def _block_offsets(
    K: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_BYTES: gl.constexpr,
    LAYOUT: gl.constexpr,
):
    """Byte offsets of a [BLOCK_N / 16, BLOCK_BYTES / 64, 64, 16] BLOCKS tile
    from its first row group's first chunk; the tile's start and each K step
    move the base."""
    rg = gl.arange(
        0,
        BLOCK_N // 16,
        layout=gl.SliceLayout(1, gl.SliceLayout(2, gl.SliceLayout(3, LAYOUT))),
    )
    q = gl.arange(
        0,
        BLOCK_BYTES // 64,
        layout=gl.SliceLayout(0, gl.SliceLayout(2, gl.SliceLayout(3, LAYOUT))),
    )
    lane = gl.arange(
        0, 64, layout=gl.SliceLayout(0, gl.SliceLayout(1, gl.SliceLayout(3, LAYOUT)))
    )
    byte = gl.arange(
        0, 16, layout=gl.SliceLayout(0, gl.SliceLayout(1, gl.SliceLayout(2, LAYOUT)))
    )
    return (
        rg[:, None, None, None] * ((K // 128) * 1024)
        + q[None, :, None, None] * 1024
        + lane[None, None, :, None] * 16
        + byte[None, None, None, :]
    )


@gluon.jit
def _unblock(
    t, BLOCK_N: gl.constexpr, BLOCK_BYTES: gl.constexpr, DOT_PACKED: gl.constexpr
):
    """Relabel a [BLOCK_N / 16, BLOCK_BYTES / 64, 64, 16] BLOCKS tile as the
    [BLOCK_N, BLOCK_BYTES] packed MFMA operand (row ``16 g16 + r``, byte
    ``64 c + 16 m + 4 g + b``). The register layouts match, so no data moves."""
    t = t.reshape([BLOCK_N // 16, BLOCK_BYTES // 64, 4, 16, 4, 4]).permute(
        [0, 3, 1, 4, 2, 5]
    )
    return gl.convert_layout(t.reshape([BLOCK_N, BLOCK_BYTES]), DOT_PACKED)


@gluon.jit
def _tile_expert(
    TileEnds, EXPERTS: gl.constexpr, BLOCK_E: gl.constexpr, N_BLOCKS: gl.constexpr
):
    """This program's row tile and its local expert (EXPERTS past the last
    planned tile). The expert sets the buffer bases, so it is made
    wave-uniform (else every load gets a readfirstlane loop)."""
    tile = gl.program_id(0) // N_BLOCKS
    lookup: gl.constexpr = gl.BlockedLayout([1], [64], [gl.num_warps()], [0])
    experts = gl.arange(0, BLOCK_E, layout=lookup)
    tile_ends = gl.load(TileEnds + experts, mask=experts < EXPERTS, other=0)
    expert = wave_uniform_i32(
        gl.sum(((tile >= tile_ends) & (experts < EXPERTS)).to(gl.int32), 0)
    )
    return tile, expert


@gluon.jit
def _store_routes(
    acc,
    Out,
    SortedRoutes,
    first_row,
    end_row,
    col0,
    N: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    APPLY_RELU2: gl.constexpr,
):
    """Write a tile's [BLOCK_N, BLOCK_M] accumulator into its routes' rows,
    squared ReLU of the BF16-rounded value with APPLY_RELU2."""
    if APPLY_RELU2:
        positive = gl.maximum(acc.to(gl.bfloat16).to(gl.float32), 0.0)
        acc = positive * positive
    # Four consecutive columns of one route a lane.
    store: gl.constexpr = gl.BlockedLayout([4, 1], [16, 4], [1, gl.num_warps()], [0, 1])
    result = gl.convert_layout(acc.to(Out.dtype.element_ty), store)
    rows = first_row + gl.arange(0, BLOCK_M, layout=gl.SliceLayout(0, store))
    rows_ok = rows < end_row
    route = gl.load(SortedRoutes + rows, mask=rows_ok, other=0).to(gl.int64)
    cols = col0 + gl.arange(0, BLOCK_N, layout=gl.SliceLayout(1, store))
    gl.store(
        Out + route[None, :] * N + cols[:, None],
        result,
        mask=rows_ok[None, :] & (cols < N)[:, None],
    )


@gluon.jit
def _put(buffers, i: gl.constexpr, value, STAGES: gl.constexpr):
    """``buffers`` with entry ``i`` replaced by ``value`` (a tuple per stage)."""
    if STAGES == 2:
        if i == 0:
            r = (value, buffers[1])
        else:
            r = (buffers[0], value)
    else:
        if i == 0:
            r = (value, buffers[1], buffers[2], buffers[3])
        elif i == 1:
            r = (buffers[0], value, buffers[2], buffers[3])
        elif i == 2:
            r = (buffers[0], buffers[1], value, buffers[3])
        else:
            r = (buffers[0], buffers[1], buffers[2], value)
    return r


@gluon.jit
def _issue_step(
    X,
    x_offsets,
    x_cols_ok,
    x_slot,
    s_ptr,
    s_offsets,
    s_slot,
    w_ptr,
    w_offsets,
    step,
    BLOCK_K: gl.constexpr,
    W_STEP: gl.constexpr,
    S_STEP: gl.constexpr,
    W_CACHE: gl.constexpr,
    X_CACHE: gl.constexpr,
):
    """Start K step ``step``: its scale block and input tile copy into their
    LDS slots, and its weights load into registers (returned). ``W_CACHE`` and
    ``X_CACHE`` are the weight loads' and the input copies' cache modifiers."""
    gl.amd.cdna4.async_copy.buffer_load_to_shared(
        s_slot, s_ptr, s_offsets + step * S_STEP
    )
    gl.amd.cdna4.async_copy.buffer_load_to_shared(
        x_slot,
        X,
        x_offsets + step * BLOCK_K,
        mask=x_cols_ok[None, :],
        cache_modifier=X_CACHE,
    )
    return gl.amd.cdna4.buffer_load(w_ptr + step * W_STEP, w_offsets, cache=W_CACHE)


@gluon.jit
def _block_step(
    acc,
    w,
    s_slot,
    x_slot,
    BLOCK_N: gl.constexpr,
    BLOCK_BYTES: gl.constexpr,
    DOT_PACKED: gl.constexpr,
    SCALES: gl.constexpr,
    DOT_X: gl.constexpr,
):
    return _accumulate(
        acc,
        _unblock(w, BLOCK_N, BLOCK_BYTES, DOT_PACKED),
        s_slot.load(SCALES),
        x_slot.load(DOT_X),
    )


@gluon.jit
def _block_ring(
    W_REGS: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    STAGES: gl.constexpr,
):
    """The K loop's register ring of weights, one buffer a stage."""
    BLOCK_BYTES: gl.constexpr = BLOCK_K // 2
    shape: gl.constexpr = [BLOCK_N // 16, BLOCK_BYTES // 64, 64, 16]
    # One register buffer a stage. The loop is unrolled by STAGES so each
    # buffer stays in place: moving a just-loaded tile between registers
    # would wait for its load. Each starts from its own value (a loop-carried
    # value that starts as another's is dropped from the loop).
    if STAGES == 2:
        wb = (gl.zeros(shape, gl.uint8, W_REGS), gl.full(shape, 1, gl.uint8, W_REGS))
    else:
        wb = (
            gl.zeros(shape, gl.uint8, W_REGS),
            gl.full(shape, 1, gl.uint8, W_REGS),
            gl.full(shape, 2, gl.uint8, W_REGS),
            gl.full(shape, 3, gl.uint8, W_REGS),
        )
    return wb


@gluon.jit
def _block_loop(
    X,
    x_offsets,
    x_cols_ok,
    x_smem,
    s_ptr,
    s_offsets,
    s_smem,
    w_ptr,
    w_offsets,
    wb,
    MFMA: gl.constexpr,
    DOT_PACKED: gl.constexpr,
    SCALES: gl.constexpr,
    DOT_X: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    K_BLOCKS: gl.constexpr,
    STAGES: gl.constexpr,
    COPY_FIRST: gl.constexpr,
    S_STEP: gl.constexpr,
    W_CACHE: gl.constexpr,
    X_CACHE: gl.constexpr,
):
    """The K loop of :func:`_block_pipeline` once its first STAGES - 1 steps
    are issued, each committed as its own group or older (their weights in
    ``wb``). Returns the FP32 accumulator."""
    BLOCK_BYTES: gl.constexpr = BLOCK_K // 2
    W_STEP: gl.constexpr = (BLOCK_K // 128) * 1024
    acc = gl.zeros([BLOCK_N, BLOCK_M], gl.float32, MFMA)
    for outer in range(K_BLOCKS // STAGES - 1):
        for u in gl.static_range(STAGES):
            step = outer * STAGES + u
            # The scheduling fences keep the loads into a buffer below its
            # last use; hoisted above it they would force a full vmcnt wait.
            gl.amd.hint.sched_barrier()
            # A commit group counts the regular loads it holds, so this also
            # waits for this step's weights.
            gl.amd.cdna4.async_copy.wait_group(STAGES - 2)
            if COPY_FIRST:
                w = _issue_step(
                    X,
                    x_offsets,
                    x_cols_ok,
                    x_smem.index((u + STAGES - 1) % STAGES),
                    s_ptr,
                    s_offsets,
                    s_smem.index((u + STAGES - 1) % STAGES),
                    w_ptr,
                    w_offsets,
                    step + STAGES - 1,
                    BLOCK_K,
                    W_STEP,
                    S_STEP,
                    W_CACHE,
                    X_CACHE,
                )
                wb = _put(wb, (u + STAGES - 1) % STAGES, w, STAGES)
                gl.amd.cdna4.async_copy.commit_group()
            acc = _block_step(
                acc,
                wb[u],
                s_smem.index(u),
                x_smem.index(u),
                BLOCK_N,
                BLOCK_BYTES,
                DOT_PACKED,
                SCALES,
                DOT_X,
            )
            gl.amd.hint.sched_barrier()
            if not COPY_FIRST:
                w = _issue_step(
                    X,
                    x_offsets,
                    x_cols_ok,
                    x_smem.index((u + STAGES - 1) % STAGES),
                    s_ptr,
                    s_offsets,
                    s_smem.index((u + STAGES - 1) % STAGES),
                    w_ptr,
                    w_offsets,
                    step + STAGES - 1,
                    BLOCK_K,
                    W_STEP,
                    S_STEP,
                    W_CACHE,
                    X_CACHE,
                )
                wb = _put(wb, (u + STAGES - 1) % STAGES, w, STAGES)
                gl.amd.cdna4.async_copy.commit_group()
    # The last STAGES steps; only the first issues (the last step).
    for u in gl.static_range(STAGES):
        if u == 0:
            gl.amd.cdna4.async_copy.wait_group(STAGES - 2)
            w = _issue_step(
                X,
                x_offsets,
                x_cols_ok,
                x_smem.index(STAGES - 1),
                s_ptr,
                s_offsets,
                s_smem.index(STAGES - 1),
                w_ptr,
                w_offsets,
                K_BLOCKS - 1,
                BLOCK_K,
                W_STEP,
                S_STEP,
                W_CACHE,
                X_CACHE,
            )
            wb = _put(wb, STAGES - 1, w, STAGES)
            gl.amd.cdna4.async_copy.commit_group()
        else:
            gl.amd.cdna4.async_copy.wait_group(STAGES - 1 - u)
        acc = _block_step(
            acc,
            wb[u],
            s_smem.index(u),
            x_smem.index(u),
            BLOCK_N,
            BLOCK_BYTES,
            DOT_PACKED,
            SCALES,
            DOT_X,
        )
    return acc


@gluon.jit
def _block_pipeline(
    X,
    x_offsets,
    x_cols_ok,
    x_smem,
    s_ptr,
    s_offsets,
    s_smem,
    w_ptr,
    w_offsets,
    W_REGS: gl.constexpr,
    MFMA: gl.constexpr,
    DOT_PACKED: gl.constexpr,
    SCALES: gl.constexpr,
    DOT_X: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    K_BLOCKS: gl.constexpr,
    STAGES: gl.constexpr,
    COPY_FIRST: gl.constexpr,
    S_STEP: gl.constexpr,
    W_CACHE: gl.constexpr,
    X_CACHE: gl.constexpr,
):
    """A tile's K loop: a ring of STAGES steps, input tiles and scale blocks
    in LDS and weights in registers, loaded STAGES - 1 steps ahead with cache
    modifier ``W_CACHE`` (the input copies with ``X_CACHE``: ".cv" where the
    input was written by other CTAs of the same launch). Returns the FP32
    accumulator.

    The weights are a BLOCKS tile (``w_ptr`` + ``w_offsets`` at step 0, one
    step BLOCK_K / 128 blocks further). ``s_ptr`` + ``s_offsets`` address the
    tile's scales at step 0 and each step adds ``S_STEP`` (BLOCK_N x
    BLOCK_K / 32 for TILES blocks of the tile's size; a caller whose scale
    blocks are narrower passes their stride and per-row offsets)."""
    W_STEP: gl.constexpr = (BLOCK_K // 128) * 1024
    wb = _block_ring(W_REGS, BLOCK_N, BLOCK_K, STAGES)
    for stage in gl.static_range(STAGES - 1):
        w = _issue_step(
            X,
            x_offsets,
            x_cols_ok,
            x_smem.index(stage),
            s_ptr,
            s_offsets,
            s_smem.index(stage),
            w_ptr,
            w_offsets,
            stage,
            BLOCK_K,
            W_STEP,
            S_STEP,
            W_CACHE,
            X_CACHE,
        )
        wb = _put(wb, stage, w, STAGES)
        gl.amd.cdna4.async_copy.commit_group()
    return _block_loop(
        X,
        x_offsets,
        x_cols_ok,
        x_smem,
        s_ptr,
        s_offsets,
        s_smem,
        w_ptr,
        w_offsets,
        wb,
        MFMA,
        DOT_PACKED,
        SCALES,
        DOT_X,
        BLOCK_M,
        BLOCK_N,
        BLOCK_K,
        K_BLOCKS,
        STAGES,
        COPY_FIRST,
        S_STEP,
        W_CACHE,
        X_CACHE,
    )


@gluon.jit
def _block_weights_first(
    s_ptr,
    s_offsets,
    s_smem,
    w_ptr,
    w_offsets,
    W_REGS: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    STAGES: gl.constexpr,
    S_STEP: gl.constexpr,
    W_CACHE: gl.constexpr,
):
    """The first STAGES - 1 K steps' scale blocks (into ``s_smem``) and
    weights (returned in a fresh ring), without their input tiles: a caller
    that still waits for its input issues them first, as one committed group,
    then :func:`_block_inputs_first` and :func:`_block_loop`."""
    W_STEP: gl.constexpr = (BLOCK_K // 128) * 1024
    wb = _block_ring(W_REGS, BLOCK_N, BLOCK_K, STAGES)
    for stage in gl.static_range(STAGES - 1):
        gl.amd.cdna4.async_copy.buffer_load_to_shared(
            s_smem.index(stage), s_ptr, s_offsets + stage * S_STEP
        )
        w = gl.amd.cdna4.buffer_load(w_ptr + stage * W_STEP, w_offsets, cache=W_CACHE)
        wb = _put(wb, stage, w, STAGES)
    gl.amd.cdna4.async_copy.commit_group()
    return wb


@gluon.jit
def _block_inputs_first(
    X,
    x_offsets,
    x_cols_ok,
    x_smem,
    BLOCK_K: gl.constexpr,
    STAGES: gl.constexpr,
    X_CACHE: gl.constexpr,
):
    """The first STAGES - 1 K steps' input tiles, each its own committed
    group, after :func:`_block_weights_first`: :func:`_block_loop` then waits
    for each step's group as :func:`_block_pipeline`'s loop does."""
    for stage in gl.static_range(STAGES - 1):
        gl.amd.cdna4.async_copy.buffer_load_to_shared(
            x_smem.index(stage),
            X,
            x_offsets + stage * BLOCK_K,
            mask=x_cols_ok[None, :],
            cache_modifier=X_CACHE,
        )
        gl.amd.cdna4.async_copy.commit_group()


@gluon.jit(launch_metadata=_launch_metadata)
def gluon_relu2_moe_routes_blocks_gfx950(
    X,
    W,
    S,
    SortedRoutes,
    ExpertStarts,
    TileEnds,
    Out,
    N: gl.constexpr,
    K: gl.constexpr,
    EXPERTS: gl.constexpr,
    ROUTES_PER_INPUT: gl.constexpr,
    APPLY_RELU2: gl.constexpr,
    BLOCK_E: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    STAGES: gl.constexpr,
    COPY_FIRST: gl.constexpr,
    WEIGHT_COPIES: gl.constexpr,
):
    """:func:`gluon_relu2_moe_routes_gfx950` for decode tiles (16x16x32 MFMA)
    on Relu2WeightLayout.BLOCKS weights and Relu2ScaleLayout.TILES scales
    whose blocks are BLOCK_N x BLOCK_K: the same operands in the same MFMA
    and K order, so the same bits.

    Each wave loads its weights from HBM straight into its MFMA operand
    registers (one 1 KiB block a load); the scale blocks and the input tiles
    still copy into LDS (every wave reads all of them). K / BLOCK_K must be a
    multiple of STAGES (2 or 4). WEIGHT_COPIES is a
    :class:`Relu2WeightCopies` value for the weight loads.
    """
    NUM_WARPS: gl.constexpr = gl.num_warps()
    N_BLOCKS: gl.constexpr = N // BLOCK_N
    K_BLOCKS: gl.constexpr = K // BLOCK_K
    BLOCK_BYTES: gl.constexpr = BLOCK_K // 2
    GROUPS: gl.constexpr = BLOCK_K // _MX_BLOCK_GL
    gl.static_assert(N % BLOCK_N == 0 and K % BLOCK_K == 0 and BLOCK_K % 128 == 0)
    gl.static_assert((STAGES == 2 or STAGES == 4) and K_BLOCKS % STAGES == 0)
    tile, expert = _tile_expert(TileEnds, EXPERTS, BLOCK_E, N_BLOCKS)
    if expert < EXPERTS:
        first_tile = gl.load(TileEnds + expert - 1, mask=expert > 0, other=0)
        first_row = gl.load(ExpertStarts + expert) + (tile - first_tile) * BLOCK_M
        end_row = gl.load(ExpertStarts + expert + 1)
        col0 = gl.program_id(0) % N_BLOCKS * BLOCK_N

        mfma: gl.constexpr = _mfma_layout(16, NUM_WARPS)
        dot_packed: gl.constexpr = gl.DotOperandLayout(
            operand_index=0, parent=mfma, k_width=4
        )
        dot_x: gl.constexpr = gl.DotOperandLayout(
            operand_index=1, parent=mfma, k_width=8
        )
        input_layouts: gl.constexpr = _input_layouts(BLOCK_K, BLOCK_M, NUM_WARPS)
        scale_layout: gl.constexpr = _scale_layout(BLOCK_N, GROUPS, 16, NUM_WARPS)
        w_regs: gl.constexpr = _block_regs_layout(BLOCK_N, BLOCK_BYTES, NUM_WARPS)
        x_load: gl.constexpr = input_layouts[0]
        s_load: gl.constexpr = _scale_copy_layout(BLOCK_N, GROUPS, NUM_WARPS)

        # Offsets inside one expert's weights fit int32; the expert-major
        # bank can exceed 2^31 bytes, so the base moves in int64.
        w_ptr = W + (expert.to(gl.int64) * (N // 16) + col0 // 16) * ((K // 128) * 1024)
        w_offsets = _block_offsets(K, BLOCK_N, BLOCK_BYTES, w_regs)
        # The tiled scales of this tile's columns: one BLOCK_N x GROUPS block
        # a K step, back to back.
        s_ptr = S + (expert.to(gl.int64) * N_BLOCKS + col0 // BLOCK_N) * (
            K_BLOCKS * BLOCK_N * GROUPS
        )
        s_rows = gl.arange(0, BLOCK_N, layout=gl.SliceLayout(1, s_load))
        s_groups = gl.arange(0, GROUPS, layout=gl.SliceLayout(0, s_load))
        s_offsets = s_rows[:, None] * GROUPS + s_groups[None, :]

        x_rows = first_row + gl.arange(0, BLOCK_M, layout=gl.SliceLayout(0, x_load))
        x_cols_ok = x_rows < end_row
        x_route = gl.load(SortedRoutes + x_rows, mask=x_cols_ok, other=0)
        x_k = gl.arange(0, BLOCK_K, layout=gl.SliceLayout(1, x_load))
        # The launcher bounds X below 2^31 elements, so input offsets fit int32.
        x_offsets = (x_route // ROUTES_PER_INPUT)[None, :] * K + x_k[:, None]
        x_smem = gl.allocate_shared_memory(
            X.dtype.element_ty, [STAGES, BLOCK_K, BLOCK_M], input_layouts[1]
        )
        s_smem = gl.allocate_shared_memory(
            S.dtype.element_ty,
            [STAGES, BLOCK_N, GROUPS],
            gl.SwizzledSharedLayout(1, 1, 1, order=[1, 0]),
        )

        if WEIGHT_COPIES == 0:
            acc = _block_pipeline(
                X,
                x_offsets,
                x_cols_ok,
                x_smem,
                s_ptr,
                s_offsets,
                s_smem,
                w_ptr,
                w_offsets,
                w_regs,
                mfma,
                dot_packed,
                scale_layout,
                dot_x,
                BLOCK_M,
                BLOCK_N,
                BLOCK_K,
                K_BLOCKS,
                STAGES,
                COPY_FIRST,
                BLOCK_N * GROUPS,
                "",
                "",
            )
        elif WEIGHT_COPIES == 1:
            acc = _block_pipeline(
                X,
                x_offsets,
                x_cols_ok,
                x_smem,
                s_ptr,
                s_offsets,
                s_smem,
                w_ptr,
                w_offsets,
                w_regs,
                mfma,
                dot_packed,
                scale_layout,
                dot_x,
                BLOCK_M,
                BLOCK_N,
                BLOCK_K,
                K_BLOCKS,
                STAGES,
                COPY_FIRST,
                BLOCK_N * GROUPS,
                ".cg",
                "",
            )
        else:
            # Tiles of an expert with several run side by side and share its
            # weights in L2; a lone tile streams them past L2.
            if wave_uniform_i32(gl.load(TileEnds + expert) - first_tile) > 1:
                acc = _block_pipeline(
                    X,
                    x_offsets,
                    x_cols_ok,
                    x_smem,
                    s_ptr,
                    s_offsets,
                    s_smem,
                    w_ptr,
                    w_offsets,
                    w_regs,
                    mfma,
                    dot_packed,
                    scale_layout,
                    dot_x,
                    BLOCK_M,
                    BLOCK_N,
                    BLOCK_K,
                    K_BLOCKS,
                    STAGES,
                    COPY_FIRST,
                    BLOCK_N * GROUPS,
                    "",
                    "",
                )
            else:
                acc = _block_pipeline(
                    X,
                    x_offsets,
                    x_cols_ok,
                    x_smem,
                    s_ptr,
                    s_offsets,
                    s_smem,
                    w_ptr,
                    w_offsets,
                    w_regs,
                    mfma,
                    dot_packed,
                    scale_layout,
                    dot_x,
                    BLOCK_M,
                    BLOCK_N,
                    BLOCK_K,
                    K_BLOCKS,
                    STAGES,
                    COPY_FIRST,
                    BLOCK_N * GROUPS,
                    ".cg",
                    "",
                )
        _store_routes(
            acc,
            Out,
            SortedRoutes,
            first_row,
            end_row,
            col0,
            N,
            BLOCK_M,
            BLOCK_N,
            APPLY_RELU2,
        )


@gluon.jit
def _copy_blocks(
    w_ptr,
    w_offsets,
    s_ptr,
    s_offsets,
    x_ptr,
    x_offsets,
    x_cols_ok,
    w_slot,
    s_slot,
    x_slot,
    block,
    K: gl.constexpr,
    BLOCK_K: gl.constexpr,
    W_STEP: gl.constexpr,
    S_TILE_N: gl.constexpr,
    S_TILE_K: gl.constexpr,
):
    """Start the direct-to-LDS copies of K block ``block``'s BLOCKS weights,
    tiled scales and input tile into one stage (cached)."""
    s_step = _tiled_offset(
        0,
        block * (BLOCK_K // _MX_BLOCK_GL),
        S_TILE_N,
        S_TILE_K // _MX_BLOCK_GL,
        K // _MX_BLOCK_GL,
    )
    gl.amd.cdna4.async_copy.buffer_load_to_shared(
        w_slot, w_ptr, w_offsets + block * W_STEP
    )
    gl.amd.cdna4.async_copy.buffer_load_to_shared(s_slot, s_ptr, s_offsets + s_step)
    gl.amd.cdna4.async_copy.buffer_load_to_shared(
        x_slot, x_ptr, x_offsets + block * BLOCK_K, mask=x_cols_ok[None, :]
    )


@gluon.jit(launch_metadata=_launch_metadata)
def gluon_relu2_moe_routes_blocks_lds_gfx950(
    X,
    W,
    S,
    SortedRoutes,
    ExpertStarts,
    TileEnds,
    Out,
    N: gl.constexpr,
    K: gl.constexpr,
    EXPERTS: gl.constexpr,
    ROUTES_PER_INPUT: gl.constexpr,
    APPLY_RELU2: gl.constexpr,
    BLOCK_E: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    STAGES: gl.constexpr,
    S_TILE_N: gl.constexpr,
    S_TILE_K: gl.constexpr,
):
    """:func:`gluon_relu2_moe_routes_gfx950` for prefill tiles (32x32x16
    MFMA, cached copies, reads first) on Relu2WeightLayout.BLOCKS weights and
    Relu2ScaleLayout.TILES scales in S_TILE_N x S_TILE_K blocks: the same
    operands in the same MFMA and K order, so the same bits.

    A wave's direct-to-LDS copy moves one 1 KiB weight block in HBM order; a
    lane reads its 32x32x16 operand back as two 16-byte LDS reads and the
    registers are relabeled. K must be a multiple of BLOCK_K.
    """
    NUM_WARPS: gl.constexpr = gl.num_warps()
    N_BLOCKS: gl.constexpr = N // BLOCK_N
    K_BLOCKS: gl.constexpr = K // BLOCK_K
    BLOCK_BYTES: gl.constexpr = BLOCK_K // 2
    GROUPS: gl.constexpr = BLOCK_K // _MX_BLOCK_GL
    W_STEP: gl.constexpr = (BLOCK_K // 128) * 1024
    gl.static_assert(N % BLOCK_N == 0 and K % BLOCK_K == 0 and BLOCK_K % 128 == 0)
    tile, expert = _tile_expert(TileEnds, EXPERTS, BLOCK_E, N_BLOCKS)
    if expert < EXPERTS:
        first_tile = gl.load(TileEnds + expert - 1, mask=expert > 0, other=0)
        first_row = gl.load(ExpertStarts + expert) + (tile - first_tile) * BLOCK_M
        end_row = gl.load(ExpertStarts + expert + 1)
        col0 = gl.program_id(0) % N_BLOCKS * BLOCK_N

        mfma: gl.constexpr = _mfma_layout(32, NUM_WARPS)
        dot_packed: gl.constexpr = gl.DotOperandLayout(
            operand_index=0, parent=mfma, k_width=4
        )
        dot_x: gl.constexpr = gl.DotOperandLayout(
            operand_index=1, parent=mfma, k_width=8
        )
        input_layouts: gl.constexpr = _input_layouts(BLOCK_K, BLOCK_M, NUM_WARPS)
        scale_layout: gl.constexpr = _scale_layout(BLOCK_N, GROUPS, 32, NUM_WARPS)
        w_copy: gl.constexpr = _block_regs_layout(BLOCK_N, BLOCK_BYTES, NUM_WARPS)
        w_read: gl.constexpr = _block_read_layout(BLOCK_N, BLOCK_BYTES, NUM_WARPS)
        x_load: gl.constexpr = input_layouts[0]
        s_load: gl.constexpr = _scale_copy_layout(BLOCK_N, GROUPS, NUM_WARPS)

        w_ptr = W + (expert.to(gl.int64) * (N // 16) + col0 // 16) * ((K // 128) * 1024)
        w_offsets = _block_offsets(K, BLOCK_N, BLOCK_BYTES, w_copy)
        s_ptr = S + expert.to(gl.int64) * (N * (K // _MX_BLOCK_GL))
        s_ptr += _tiled_offset(
            col0, 0, S_TILE_N, S_TILE_K // _MX_BLOCK_GL, K // _MX_BLOCK_GL
        )
        s_rows = gl.arange(0, BLOCK_N, layout=gl.SliceLayout(1, s_load))
        s_groups = gl.arange(0, GROUPS, layout=gl.SliceLayout(0, s_load))
        s_offsets = _tiled_offset(
            s_rows[:, None],
            s_groups[None, :],
            S_TILE_N,
            S_TILE_K // _MX_BLOCK_GL,
            K // _MX_BLOCK_GL,
        )

        x_rows = first_row + gl.arange(0, BLOCK_M, layout=gl.SliceLayout(0, x_load))
        x_cols_ok = x_rows < end_row
        x_route = gl.load(SortedRoutes + x_rows, mask=x_cols_ok, other=0)
        x_k = gl.arange(0, BLOCK_K, layout=gl.SliceLayout(1, x_load))
        x_offsets = (x_route // ROUTES_PER_INPUT)[None, :] * K + x_k[:, None]

        # The weight tile in LDS keeps the HBM order, [row groups, chunks,
        # lane slots, bytes]: a wave copy writes one 1 KiB block, and the
        # reads of 16 lanes cover 256 contiguous bytes (no bank conflicts).
        w_smem = gl.allocate_shared_memory(
            W.dtype.element_ty,
            [STAGES, BLOCK_N // 16, BLOCK_BYTES // 64, 64, 16],
            gl.SwizzledSharedLayout(1, 1, 1, order=[3, 2, 1, 0]),
        )
        s_smem = gl.allocate_shared_memory(
            S.dtype.element_ty,
            [STAGES, BLOCK_N, GROUPS],
            gl.SwizzledSharedLayout(1, 1, 1, order=[1, 0]),
        )
        x_smem = gl.allocate_shared_memory(
            X.dtype.element_ty, [STAGES, BLOCK_K, BLOCK_M], input_layouts[1]
        )
        for stage in gl.static_range(STAGES - 1):
            _copy_blocks(
                w_ptr,
                w_offsets,
                s_ptr,
                s_offsets,
                X,
                x_offsets,
                x_cols_ok,
                w_smem.index(stage),
                s_smem.index(stage),
                x_smem.index(stage),
                stage,
                K,
                BLOCK_K,
                W_STEP,
                S_TILE_N,
                S_TILE_K,
            )
            gl.amd.cdna4.async_copy.commit_group()
        acc = gl.zeros([BLOCK_N, BLOCK_M], gl.float32, mfma)
        for block in range(K_BLOCKS - (STAGES - 1)):
            gl.amd.cdna4.async_copy.wait_group(STAGES - 2)
            ahead = block + STAGES - 1
            packed = _unblock(
                w_smem.index(block % STAGES).load(w_read),
                BLOCK_N,
                BLOCK_BYTES,
                dot_packed,
            )
            scales = s_smem.index(block % STAGES).load(scale_layout)
            x = x_smem.index(block % STAGES).load(dot_x)
            _copy_blocks(
                w_ptr,
                w_offsets,
                s_ptr,
                s_offsets,
                X,
                x_offsets,
                x_cols_ok,
                w_smem.index(ahead % STAGES),
                s_smem.index(ahead % STAGES),
                x_smem.index(ahead % STAGES),
                ahead,
                K,
                BLOCK_K,
                W_STEP,
                S_TILE_N,
                S_TILE_K,
            )
            gl.amd.cdna4.async_copy.commit_group()
            acc = _accumulate(acc, packed, scales, x)
        for tail in gl.static_range(STAGES - 1):
            if K_BLOCKS - (STAGES - 1) + tail >= 0:
                gl.amd.cdna4.async_copy.wait_group(STAGES - 2 - tail)
                slot = (K_BLOCKS - (STAGES - 1) + tail) % STAGES
                packed = _unblock(
                    w_smem.index(slot).load(w_read), BLOCK_N, BLOCK_BYTES, dot_packed
                )
                acc = _accumulate(
                    acc,
                    packed,
                    s_smem.index(slot).load(scale_layout),
                    x_smem.index(slot).load(dot_x),
                )
        _store_routes(
            acc,
            Out,
            SortedRoutes,
            first_row,
            end_row,
            col0,
            N,
            BLOCK_M,
            BLOCK_N,
            APPLY_RELU2,
        )


def _check_sizes(x: torch.Tensor, routes: int, hidden: int, intermediate: int) -> None:
    # 128-aligned widths also make every output width a multiple of the
    # tiles' BLOCK_N, so only K tails are masked.
    if hidden % 128 or intermediate % 128:
        raise ValueError(
            "Gluon relu2 routes need hidden and intermediate widths divisible by 128"
        )
    # Input offsets stay int32 in the copies (buffer loads take 32-bit
    # offsets); both inputs are bounded here instead.
    if max(x.numel(), routes * intermediate) >= 2**31:
        raise ValueError("relu2 route inputs must hold fewer than 2^31 elements")


def launch_gluon_relu2_moe_routes_gfx950(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    expert_start: int,
    up: torch.Tensor,
    down: torch.Tensor,
    up_scale: torch.Tensor,
    down_scale: torch.Tensor,
    output_dtype: torch.dtype,
    *,
    scale_layout: Relu2ScaleLayout,
    weight_layout: Relu2WeightLayout,
) -> torch.Tensor:
    """Compute unweighted squared-ReLU projections of MXFP4 expert routes.

    E is the number of experts owned by this rank, H the hidden width, and I
    the intermediate width of its tensor-parallel shard; H and I are
    multiples of 128, so each weight row's scales start 4-byte aligned for
    the direct-to-LDS copies.

    Args:
        x: Contiguous BF16 input [tokens, H].
        topk_ids: Global expert IDs [tokens, top_k], in route order.
        expert_start: Global ID of the first of the E consecutive local experts.
        up: Packed MXFP4 bytes [E, I, H / 2].
        down: Packed MXFP4 bytes [E, H, I / 2].
        up_scale: E8M0 scale bytes [E, I, H / 32].
        down_scale: E8M0 scale bytes [E, H, I / 32].
        output_dtype: BF16 for complete projections or FP32 for TP partials.
        scale_layout: The byte order of ``up_scale`` and ``down_scale``.
        weight_layout: The byte order of ``up`` and ``down``; BLOCKS needs
            TILES scales.

    Returns:
        Contiguous [tokens * top_k, H] projections in flattened route order,
        bit for bit the Triton kernel's. Rows for experts owned by another
        rank are zero-filled.
    """
    routes = topk_ids.numel()
    hidden = x.size(1)
    _check_sizes(x, routes, hidden, up.size(1))
    if routes == 0:
        return torch.empty((0, hidden), dtype=output_dtype, device=x.device)
    # Each row tile streams its expert's weights once: decode batches (a few
    # routes per expert) take 16- or 32-row tiles, prefill batches 64-row
    # tiles.
    block_rows = relu2_routes_block_rows(routes)
    # Nonlocal routes have zero contribution on this EP rank.
    outputs, sorted_routes, starts, tile_ends = plan_relu2_routes_gfx950(
        topk_ids, expert_start, up.size(0), block_rows, hidden, output_dtype
    )
    activated = torch.empty((routes, up.size(1)), device=x.device, dtype=x.dtype)
    project_relu2_moe_routes_gfx950(
        x,
        up,
        down,
        up_scale,
        down_scale,
        sorted_routes=sorted_routes,
        expert_starts=starts,
        tile_ends=tile_ends,
        activated=activated,
        out=outputs,
        top_k=topk_ids.size(1),
        block_rows=block_rows,
        scale_layout=scale_layout,
        weight_layout=weight_layout,
        weight_copies=relu2_routes_weight_copies(block_rows, weight_layout),
    )
    return outputs


def project_relu2_moe_routes_gfx950(
    x: torch.Tensor,
    up: torch.Tensor,
    down: torch.Tensor,
    up_scale: torch.Tensor,
    down_scale: torch.Tensor,
    *,
    sorted_routes: torch.Tensor,
    expert_starts: torch.Tensor,
    tile_ends: torch.Tensor,
    activated: torch.Tensor,
    out: torch.Tensor,
    top_k: int,
    block_rows: int,
    scale_layout: Relu2ScaleLayout,
    weight_layout: Relu2WeightLayout,
    weight_copies: Relu2WeightCopies,
) -> None:
    """The up and down projections of planned MXFP4 expert routes, into
    caller-owned buffers: the two launches of
    :func:`launch_gluon_relu2_moe_routes_gfx950` after its plan.

    The plan is ``plan_relu2_routes_gfx950``'s for ``block_rows``-row tiles,
    or an equal one built elsewhere (such as inside a decode monokernel). E,
    H and I are as in :func:`launch_gluon_relu2_moe_routes_gfx950`, and R =
    tokens * ``top_k`` routes.

    Args:
        x: Contiguous BF16 input [tokens, H].
        up, down, up_scale, down_scale: As in
            :func:`launch_gluon_relu2_moe_routes_gfx950`.
        sorted_routes: int32 [>= R]: the local routes' flattened indices,
            ordered by local expert and then by route index.
        expert_starts: int32 [E + 1]: local expert e's routes are
            ``sorted_routes[expert_starts[e]:expert_starts[e + 1]]``.
        tile_ends: int32 [E]: each expert's exclusive end in the grid of
            ``block_rows``-row tiles.
        activated: Contiguous BF16 [R, I] scratch: the squared-ReLU up
            projections of the local routes.
        out: Contiguous BF16 or FP32 [R, H]. The local routes' rows are
            written; the other rows are left as they are.
        top_k: Routes per input row.
        block_rows: The plan's row-tile height
            (:func:`relu2_routes_block_rows` of R for the tiles measured).
        scale_layout: The byte order of ``up_scale`` and ``down_scale``;
            TILES needs each projection's (TN, TK) block to divide its
            [N, K].
        weight_layout: The byte order of ``up`` and ``down``. BLOCKS needs
            TILES scales, and its decode tiles need each projection's K to be
            an even number of its scale blocks' K.
        weight_copies: How the weight copies use the L2 cache
            (:class:`Relu2WeightCopies`); every mode gives the same bits.
            Serving passes :func:`relu2_routes_weight_copies`. BLOCKS
            prefill tiles copy cached only.
    """
    routes, hidden = out.shape
    local_experts, intermediate = up.size(0), up.size(1)
    _check_sizes(x, routes, hidden, intermediate)
    if block_rows not in _TILES:
        raise ValueError(
            f"relu2 routes take {sorted(_TILES)}-row tiles, not {block_rows}"
        )
    if x.ndim != 2 or x.size(1) != hidden or x.size(0) * top_k != routes:
        raise ValueError(
            f"x: [{routes // max(top_k, 1)}, {hidden}] for {routes} routes"
        )
    for name, t, dtype, shape in (
        ("activated", activated, x.dtype, (routes, intermediate)),
        ("expert_starts", expert_starts, torch.int32, (local_experts + 1,)),
        ("tile_ends", tile_ends, torch.int32, (local_experts,)),
    ):
        if t.dtype != dtype or t.shape != shape or not t.is_contiguous():
            raise ValueError(f"{name}: contiguous {dtype} {list(shape)}")
    if (
        sorted_routes.dtype != torch.int32
        or sorted_routes.ndim != 1
        or sorted_routes.numel() < routes
    ):
        raise ValueError(f"sorted_routes: int32 [>= {routes}]")
    if out.dtype not in (torch.bfloat16, torch.float32) or not out.is_contiguous():
        raise ValueError("out: contiguous BF16 or FP32 [routes, hidden]")
    if routes == 0:
        return
    # Each nonempty expert has at most one partial tile. A static upper bound
    # keeps the launch graph-capturable even when routes change every step.
    tile_bound = min(routes, routes // block_rows + local_experts)
    if weight_layout is Relu2WeightLayout.BLOCKS:
        _project_blocks(
            x,
            up,
            down,
            up_scale,
            down_scale,
            sorted_routes,
            expert_starts,
            tile_ends,
            activated,
            out,
            top_k,
            block_rows,
            tile_bound,
            scale_layout,
            weight_copies,
        )
        return
    if weight_layout is not Relu2WeightLayout.ROWS:
        raise ValueError(f"Unknown relu2 routes weight layout {weight_layout}")
    up_tile, down_tile = _TILES[block_rows]
    up_blocks, down_blocks = relu2_routes_scale_tiles()
    for inp, w, scale, dst, routes_per_input, relu2, tiles, scale_block in (
        (x, up, up_scale, activated, top_k, True, up_tile, up_blocks),
        (activated, down, down_scale, out, 1, False, down_tile, down_blocks),
    ):
        block_n, block_k, stages, copy_first = tiles
        if scale_layout is Relu2ScaleLayout.TILES:
            s_tile_n, s_tile_k = scale_block
            if dst.size(1) % s_tile_n or inp.size(1) % s_tile_k:
                raise ValueError(
                    f"{s_tile_n}x{s_tile_k} scale blocks do not divide "
                    f"[{dst.size(1)}, {inp.size(1)}]"
                )
        elif scale_layout is Relu2ScaleLayout.ROWS:
            # One block per expert: the row-major order.
            s_tile_n, s_tile_k = dst.size(1), inp.size(1)
        else:
            raise ValueError(f"Unknown relu2 routes scale layout {scale_layout}")
        gluon_relu2_moe_routes_gfx950[
            (tile_bound * triton.cdiv(dst.size(1), block_n),)
        ](
            inp,
            w,
            scale,
            sorted_routes,
            expert_starts,
            tile_ends,
            dst,
            N=dst.size(1),
            K=inp.size(1),
            EXPERTS=local_experts,
            ROUTES_PER_INPUT=routes_per_input,
            APPLY_RELU2=relu2,
            BLOCK_E=triton.next_power_of_2(local_experts),
            BLOCK_M=block_rows,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            STAGES=stages,
            # Triton's MFMA shapes, so the sums match it: 16x16x32 for decode
            # tiles (any column count), 32x32x16 for prefill tiles.
            INSTR_M=32 if block_rows == 64 else 16,
            COPY_FIRST=copy_first,
            TILED_SCALES=scale_layout is Relu2ScaleLayout.TILES,
            S_TILE_N=s_tile_n,
            S_TILE_K=s_tile_k,
            WEIGHT_COPIES=int(weight_copies),
            num_warps=_NUM_WARPS,
            **extern_compile_options(),
        )


def _project_blocks(
    x: torch.Tensor,
    up: torch.Tensor,
    down: torch.Tensor,
    up_scale: torch.Tensor,
    down_scale: torch.Tensor,
    sorted_routes: torch.Tensor,
    expert_starts: torch.Tensor,
    tile_ends: torch.Tensor,
    activated: torch.Tensor,
    out: torch.Tensor,
    top_k: int,
    block_rows: int,
    tile_bound: int,
    scale_layout: Relu2ScaleLayout,
    weight_copies: Relu2WeightCopies,
) -> None:
    """:func:`project_relu2_moe_routes_gfx950` on Relu2WeightLayout.BLOCKS
    weights: decode tiles load the weights into registers, prefill tiles
    through LDS."""
    if scale_layout is not Relu2ScaleLayout.TILES:
        raise ValueError("BLOCKS weights are read with TILES scales")
    local_experts = up.size(0)
    for inp, w, scale, dst, routes_per_input, relu2, projection, scale_block in (
        (x, up, up_scale, activated, top_k, True, 0, relu2_routes_scale_tiles()[0]),
        (activated, down, down_scale, out, 1, False, 1, relu2_routes_scale_tiles()[1]),
    ):
        n, k = dst.size(1), inp.size(1)
        s_tile_n, s_tile_k = scale_block
        if n % s_tile_n or k % s_tile_k:
            raise ValueError(
                f"{s_tile_n}x{s_tile_k} scale blocks do not divide [{n}, {k}]"
            )
        common = dict(
            N=n,
            K=k,
            EXPERTS=local_experts,
            ROUTES_PER_INPUT=routes_per_input,
            APPLY_RELU2=relu2,
            BLOCK_E=triton.next_power_of_2(local_experts),
            BLOCK_M=block_rows,
            num_warps=_NUM_WARPS,
            **extern_compile_options(),
        )
        if block_rows == 64:
            if weight_copies is not Relu2WeightCopies.CACHED:
                raise ValueError("BLOCKS prefill tiles copy their weights cached")
            block_n, block_k, stages, _ = _TILES[64][projection]
            gluon_relu2_moe_routes_blocks_lds_gfx950[(tile_bound * (n // block_n),)](
                inp,
                w,
                scale,
                sorted_routes,
                expert_starts,
                tile_ends,
                dst,
                BLOCK_N=block_n,
                BLOCK_K=block_k,
                STAGES=stages,
                S_TILE_N=s_tile_n,
                S_TILE_K=s_tile_k,
                **common,
            )
            continue
        block_n, block_k, stages, copy_first = _BLOCK_TILES[block_rows][projection]
        # The kernel reads one scale block a K step.
        assert (block_n, block_k) == scale_block
        k_blocks = k // block_k
        if k_blocks % 2:
            raise ValueError(
                f"BLOCKS decode tiles need an even number of {block_k}-wide K blocks, not {k_blocks}"
            )
        if k_blocks % stages:
            # The unrolled ring needs a multiple of its stages: two divide any
            # even count (only narrower shapes than Ergo's reach this).
            stages = 2
        gluon_relu2_moe_routes_blocks_gfx950[(tile_bound * (n // block_n),)](
            inp,
            w,
            scale,
            sorted_routes,
            expert_starts,
            tile_ends,
            dst,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            STAGES=stages,
            COPY_FIRST=copy_first,
            WEIGHT_COPIES=int(weight_copies),
            **common,
        )
