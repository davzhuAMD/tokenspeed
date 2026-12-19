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

"""The rank's routed-expert projections as stages of the split's back launch.

Without them the split runs the regular path's EP8 projections
(``gluon_relu2_moe_routes_gfx950``, up then down) as two launches between its
front and back launch. These stages run the same projections inside the back
launch (or inside the one launch of :func:`layer.fused_plan`), on the FFN
input that the attention boundary published in every rank's ``xin`` (read
past the caches) and rplan's route table (read past the caches once rplan's
``rplf`` flag is up). Every output
element keeps the regular kernel's arithmetic: 16-row tiles of one expert's
routes, the weights upcast from E2M1 with their E8M0 scales
(``scaled_upcast``), one ``v_mfma_f32_16x16x32_bf16`` chain a column over the
whole K in the same order, and the squared ReLU of the BF16-rounded up
projection. So ``activated`` and ``routes`` hold that kernel's bits.

The weights are in ``Relu2WeightLayout.BLOCKS`` order: 1 KiB blocks of 16
rows by 128 inputs, whose 16-byte lane slots are a wave's MFMA operand
registers for four MFMAs. They load straight into registers, non-temporal
(``sc0 nt``). The scales are in ``Relu2ScaleLayout.TILES`` order and the input
tile goes through LDS; ``STAGES`` K steps are in flight. The K loop is
``gluon_relu2_moe_routes_blocks_gfx950``'s (``_block_pipeline``) on twice its
columns a CTA (8 waves): round 8's H018 tile, which ran 1.004x / 1.121x the
time of that kernel's prototype at 7 / 14 rows as a persistent grid.

* xup: every CTA first waits for every row's FFN input (its 64 ``xflag``
  flags) and the route table. CTA ``c`` then runs tasks ``c, c + G, ...`` of
  the tile-major list of (tile, 128 intermediate columns), 16 columns a wave.
  A task stores the BF16 squared ReLU of its routes' up projections into
  ``activated`` (write-through), then raises its flag in ``xupf``.
* xdown: the same over (tile, 256 hidden columns), 32 columns a wave, in
  reverse CTA order: CTA ``c`` runs tasks ``G - 1 - c, 2 G - 1 - c, ...``.
  A CTA past the up tasks' last full round then takes one down task more, so
  no CTA runs more than one task above the average. A task first issues its
  first ``STAGES - 1`` K steps' weights and scale blocks, which do not depend
  on the up projections and stream while it polls its tile's 32 ``xupf``
  flags; then it reads the tile's activation rows past the caches (other
  CTAs of this launch wrote them). It stores its routes' BF16
  down projections into ``routes`` (write-through). A CTA raises its
  ``xdnd`` flag after all its down tasks.
* rsum (``handoff.rsum_stage``) polls every CTA's ``xdnd`` flag, then reads
  ``routes`` past the caches.

The task lists end at the step's tile count (``tile_ends``' last entry), so
a CTA past them only raises its ``xdnd`` flag. The weight loads stream past
L2 for every tile, the regular path's policy for the 16-row tiles that serve
every row count of the split (``layer.ROUTE_BLOCK_ROWS``).
"""

from __future__ import annotations

from tokenspeed_kernel_amd._extern import wave_uniform_i32
from tokenspeed_kernel_amd._triton import gl, gluon
from tokenspeed_kernel_amd.ops.gfx950.moe.relu2_routes import (
    _block_inputs_first,
    _block_loop,
    _block_offsets,
    _block_pipeline,
    _block_regs_layout,
    _block_weights_first,
    _input_layouts,
    _mfma_layout,
    _scale_copy_layout,
    _scale_layout,
    relu2_routes_scale_tiles,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel import schedule, trace
from tokenspeed_kernel_amd.ops.gfx950.monokernel.ergo import attn_boundary
from tokenspeed_kernel_amd.ops.gfx950.monokernel.ergo.dims import (
    EXPERT_INTER,
    HIDDEN,
    LOCAL_EXPERTS,
    TOP_K,
    WORLD,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import Stage

BLOCK_M = gl.constexpr(16)  # the regular kernel's decode row tile
# The two projections' tiles on 8 waves (round 8's H018: H013's rings, twice
# its columns a CTA): columns, K step, ring stages, and whether a step starts
# its copies before its MFMAs.
UP_N, UP_K, UP_STAGES, UP_COPY_FIRST = (gl.constexpr(v) for v in (128, 512, 2, True))
DOWN_N, DOWN_K, DOWN_STAGES, DOWN_COPY_FIRST = (
    gl.constexpr(v) for v in (256, 256, 4, False)
)
UP_BLOCKS = gl.constexpr(EXPERT_INTER // UP_N)  # up tasks a tile
# The (rows, inputs) scale blocks of Relu2ScaleLayout.TILES: a K step reads
# one block's inputs and several blocks' rows.
(_UP_SCALE_N, _UP_SCALE_K), (_DOWN_SCALE_N, _DOWN_SCALE_K) = relu2_routes_scale_tiles()
UP_SCALE_N, UP_SCALE_K = gl.constexpr(_UP_SCALE_N), gl.constexpr(_UP_SCALE_K)
DOWN_SCALE_N, DOWN_SCALE_K = gl.constexpr(_DOWN_SCALE_N), gl.constexpr(_DOWN_SCALE_K)
# Pairs of one row's copy of xupf. A launch of ``rows`` rows has at most
# ``8 rows`` tiles (each holds a route), so its ``rows`` copies hold every
# flag, and a tile's flags share a copy.
XUPF_PAIRS = gl.constexpr(256)
W_CACHE = gl.constexpr(".cs")  # weight loads past L2 (sc0 nt)


def regions(grid: int) -> tuple[tuple[str, int], ...]:
    """The up tasks' flags (flag ``i`` of a launch in row ``i // XUPF_PAIRS``'s
    copy) and one down flag a CTA of the ``grid`` (row 0's copy)."""
    return (("xupf", int(XUPF_PAIRS)), ("xdnd", grid))


def stages(grid: int) -> tuple[Stage, ...]:
    """xup and xdown: each one task a CTA of the ``grid``, which loops over
    the CTA's share of the step's tiles. xup waits for the FFN input
    (``xflag``) and the route table (``rplf``)."""
    return (
        Stage("xup", grid, 0, reads=("xflag", "rplf"), writes=("xupf",)),
        Stage("xdown", grid, 0, reads=("xupf",), writes=("xdnd",)),
    )


@gluon.constexpr_function
def _pow2(n):
    return 1 << (n - 1).bit_length()


@gluon.jit
def _await_inputs(mb):
    """Wait for every row's FFN input in ``xin`` (its 64 ``xflag`` flags:
    each owner rank's 8 boundary tasks of the row) and for rplan's route
    table (``rplf``)."""
    nw: gl.constexpr = gl.num_warps()
    RP: gl.constexpr = _pow2(schedule.rows(mb.plan))
    FLAGS: gl.constexpr = WORLD * attn_boundary.TASKS
    grid: gl.constexpr = gl.BlockedLayout([1, 1], [1, 64], [nw, 1], [1, 0])
    r = gl.arange(0, RP, gl.SliceLayout(1, grid))
    f = gl.arange(0, FLAGS, gl.SliceLayout(0, grid))
    # Rows past the launch's map to its last row (Mailbox.row_offset).
    mb.poll_flags("xflag", mb.row_offset(r)[:, None] + f[None, :])
    lanes: gl.constexpr = gl.BlockedLayout([1], [64], [nw], [0])
    mb.poll_flags("rplf", gl.arange(0, 1, lanes))
    # No input copy or table load may issue before every wave's polls
    # returned.
    gl.barrier()


@gluon.jit
def _project(
    mb,
    X,
    W,
    S,
    sorted_routes,
    expert_starts,
    tile_ends,
    out,
    N: gl.constexpr,
    K: gl.constexpr,
    X_ROW_STRIDE: gl.constexpr,
    ROUTES_PER_INPUT: gl.constexpr,
    APPLY_RELU2: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    STAGES: gl.constexpr,
    COPY_FIRST: gl.constexpr,
    S_TILE_N: gl.constexpr,
    S_TILE_K: gl.constexpr,
    X_CACHE: gl.constexpr,
    WAIT_UP: gl.constexpr,
    RAISE_UP: gl.constexpr,
    REVERSED: gl.constexpr,
):
    """This CTA's tasks of one projection (see the module docstring): task
    ``t`` is tile ``t // (N / BLOCK_N)``, columns from
    ``(t % (N / BLOCK_N)) * BLOCK_N``. Route ``r``'s input row starts at
    element ``(r // ROUTES_PER_INPUT) * X_ROW_STRIDE`` of ``X``; the route
    table is read past the caches. ``WAIT_UP``: a task first polls its
    tile's ``xupf`` flags; ``RAISE_UP``: a task raises its ``xupf`` flag
    after its stores; ``REVERSED``: CTA ``c`` starts at task ``G - 1 - c``
    instead of ``c``."""
    NUM_WARPS: gl.constexpr = gl.num_warps()
    N_BLOCKS: gl.constexpr = N // BLOCK_N
    BLOCK_BYTES: gl.constexpr = BLOCK_K // 2
    GROUPS: gl.constexpr = BLOCK_K // 32
    # A K step reads one scale block's inputs and BLOCK_N / S_TILE_N blocks'
    # rows; a block's K steps lie S_STEP bytes apart.
    S_STEP: gl.constexpr = S_TILE_N * GROUPS
    K_BLOCKS: gl.constexpr = K // BLOCK_K
    gl.static_assert(S_TILE_K == BLOCK_K and BLOCK_N % S_TILE_N == 0)
    gl.static_assert(K % BLOCK_K == 0 and K_BLOCKS % STAGES == 0)
    gl.static_assert(N % BLOCK_N == 0 and XUPF_PAIRS % UP_BLOCKS == 0)
    TILES_A_COPY: gl.constexpr = XUPF_PAIRS // UP_BLOCKS
    lookup: gl.constexpr = gl.BlockedLayout([1], [64], [NUM_WARPS], [0])
    # The route table once a CTA, past the caches (rplan of this launch or
    # of the front launch wrote it): each expert's exclusive end in the grid
    # of tiles, and its first route (entry 32: the local route count).
    e = gl.arange(0, 2 * LOCAL_EXPERTS, layout=lookup)
    tile_end = gl.amd.cdna4.buffer_load(
        tile_ends, e, mask=e < LOCAL_EXPERTS, cache=".cv"
    )
    starts = gl.amd.cdna4.buffer_load(
        expert_starts, e, mask=e <= LOCAL_EXPERTS, cache=".cv"
    )
    tiles = gl.max(tile_end, 0)

    mfma: gl.constexpr = _mfma_layout(16, NUM_WARPS)
    dot_packed: gl.constexpr = gl.DotOperandLayout(
        operand_index=0, parent=mfma, k_width=4
    )
    dot_x: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=mfma, k_width=8)
    input_layouts: gl.constexpr = _input_layouts(BLOCK_K, BLOCK_M, NUM_WARPS)
    scale_layout: gl.constexpr = _scale_layout(BLOCK_N, GROUPS, 16, NUM_WARPS)
    w_regs: gl.constexpr = _block_regs_layout(BLOCK_N, BLOCK_BYTES, NUM_WARPS)
    x_load: gl.constexpr = input_layouts[0]
    s_load: gl.constexpr = _scale_copy_layout(BLOCK_N, GROUPS, NUM_WARPS)
    # Four consecutive columns of one route a lane.
    store: gl.constexpr = gl.BlockedLayout([4, 1], [16, 4], [NUM_WARPS // 4, 4], [0, 1])
    x_smem = gl.allocate_shared_memory(
        X.dtype.element_ty, [STAGES, BLOCK_K, BLOCK_M], input_layouts[1]
    )
    s_smem = gl.allocate_shared_memory(
        S.dtype.element_ty,
        [STAGES, BLOCK_N, GROUPS],
        gl.SwizzledSharedLayout(1, 1, 1, order=[1, 0]),
    )
    # Byte offsets in the tile's BLOCKS weights from its first block.
    w_offsets = _block_offsets(K, BLOCK_N, BLOCK_BYTES, w_regs)
    s_rows = gl.arange(0, BLOCK_N, layout=gl.SliceLayout(1, s_load))
    s_groups = gl.arange(0, GROUPS, layout=gl.SliceLayout(0, s_load))
    x_m = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(0, x_load))
    x_k = gl.arange(0, BLOCK_K, layout=gl.SliceLayout(1, x_load))
    o_m = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(0, store))
    o_n = gl.arange(0, BLOCK_N, layout=gl.SliceLayout(1, store))

    if REVERSED:
        first = gl.num_programs(0) - 1 - gl.program_id(0)
    else:
        first = gl.program_id(0)
    for task in range(first, tiles * N_BLOCKS, gl.num_programs(0)):
        tile = task // N_BLOCKS
        col0 = task % N_BLOCKS * BLOCK_N
        # The expert sets the buffer bases, which must sit in SGPRs: else
        # every load gets a readfirstlane loop.
        expert = wave_uniform_i32(
            gl.sum(((tile >= tile_end) & (e < LOCAL_EXPERTS)).to(gl.int32), 0)
        )
        # Entries of the expert from the CTA's copy of the table (0 before
        # the first expert's tiles).
        first_tile = gl.sum(gl.where(e == expert - 1, tile_end, 0), 0)
        first_row = (
            gl.sum(gl.where(e == expert, starts, 0), 0) + (tile - first_tile) * BLOCK_M
        )
        end_row = gl.sum(gl.where(e == expert + 1, starts, 0), 0)
        # Offsets inside one expert's weights and scales fit int32; the
        # expert-major banks can pass 2^31 bytes, so their bases move in
        # int64.
        w_base = W + (expert.to(gl.int64) * (N // 16) + col0 // 16) * (
            (K // 128) * 1024
        )
        s_base = S + expert.to(gl.int64) * (N * (K // 32))
        # Row n of the expert's scales sits in block n // S_TILE_N of the
        # TILES order, at its row n % S_TILE_N.
        n = col0 + s_rows
        s_offsets = (
            (n // S_TILE_N * (K // BLOCK_K) * S_TILE_N + n % S_TILE_N) * GROUPS
        )[:, None] + s_groups[None, :]
        x_rows = first_row + x_m
        x_cols_ok = x_rows < end_row
        x_route = gl.amd.cdna4.buffer_load(
            sorted_routes, x_rows, mask=x_cols_ok, cache=".cv"
        )
        # A split launch holds at most 56 rows (448 routes), and a row copy
        # of its mailbox far less than 2^31 / 56 elements: input offsets fit
        # int32.
        x_offsets = (x_route // ROUTES_PER_INPUT)[None, :] * X_ROW_STRIDE + x_k[:, None]
        if WAIT_UP:
            # The weights and scales do not depend on the up projections: the
            # first STAGES - 1 steps' stream while the task waits for its
            # tile's up tasks, and only the input tiles follow the poll.
            wb = _block_weights_first(
                s_base,
                s_offsets,
                s_smem,
                w_base,
                w_offsets,
                w_regs,
                BLOCK_N,
                BLOCK_K,
                STAGES,
                S_STEP,
                W_CACHE,
            )
            mb.row(tile // TILES_A_COPY).poll_flags(
                "xupf",
                tile % TILES_A_COPY * UP_BLOCKS + gl.arange(0, UP_BLOCKS, lookup),
            )
            # No input copy may issue before every wave's poll returned.
            gl.barrier()
            _block_inputs_first(
                X, x_offsets, x_cols_ok, x_smem, BLOCK_K, STAGES, X_CACHE
            )
            acc = _block_loop(
                X,
                x_offsets,
                x_cols_ok,
                x_smem,
                s_base,
                s_offsets,
                s_smem,
                w_base,
                w_offsets,
                wb,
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
                S_STEP,
                W_CACHE,
                X_CACHE,
            )
        else:
            acc = _block_pipeline(
                X,
                x_offsets,
                x_cols_ok,
                x_smem,
                s_base,
                s_offsets,
                s_smem,
                w_base,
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
                S_STEP,
                W_CACHE,
                X_CACHE,
            )
        if APPLY_RELU2:
            positive = gl.maximum(acc.to(gl.bfloat16).to(gl.float32), 0.0)
            acc = positive * positive
        result = gl.convert_layout(acc.to(gl.bfloat16), store)
        rows = first_row + o_m
        rows_ok = rows < end_row
        route = gl.amd.cdna4.buffer_load(sorted_routes, rows, mask=rows_ok, cache=".cv")
        # Write-through: other CTAs of this launch read the rows past their
        # caches after the flags. Offsets fit int32 (448 routes x 8192).
        gl.amd.cdna4.buffer_store(
            result,
            out,
            route[None, :] * N + (col0 + o_n)[:, None],
            mask=rows_ok[None, :] & (o_n < BLOCK_N)[:, None],
            cache=".wt",
        )
        if RAISE_UP:
            # It waits for the stores, then meets at a barrier: the next
            # task's copies may then overwrite the slots every wave read.
            mb.row(task // XUPF_PAIRS).raise_flag("xupf", task % XUPF_PAIRS)
        else:
            gl.barrier()


@gluon.jit
def up_stage(mb, up, up_scale, sorted_routes, expert_starts, tile_ends, activated):
    """xup (see the module docstring).

    Args:
        mb: The launch's mailbox.
        up, up_scale: The rank's 32 up projections, uint8 ``[32, 4096,
            4096]`` in ``Relu2WeightLayout.BLOCKS`` order, and their E8M0
            scales ``[32, 4096, 256]`` in ``Relu2ScaleLayout.TILES`` order.
        sorted_routes, expert_starts, tile_ends: rplan's route table.
        activated: BF16 ``[rows * 8, 4096]``: the squared ReLU of the up
            projections, one row a local route.
    """
    mb.stamp("xup", trace.START)
    _await_inputs(mb)
    mb.stamp("xup", trace.READY)
    # Row r's FFN input: the words of row r's copy of xin, two BF16 values a
    # word, owner-major: 8192 contiguous BF16 values.
    x = mb._words("xin").to(gl.pointer_type(gl.bfloat16), bitcast=True)
    _project(
        mb,
        x,
        up,
        up_scale,
        sorted_routes,
        expert_starts,
        tile_ends,
        activated,
        EXPERT_INTER,
        HIDDEN,
        schedule.row_pairs(mb.plan) * 4,
        TOP_K,
        True,
        UP_N,
        UP_K,
        UP_STAGES,
        UP_COPY_FIRST,
        UP_SCALE_N,
        UP_SCALE_K,
        ".cv",
        False,
        True,
        False,
    )
    mb.stamp("xup", trace.END)


@gluon.jit
def down_stage(
    mb, down, down_scale, activated, sorted_routes, expert_starts, tile_ends, routes
):
    """xdown (see the module docstring), then this CTA's ``xdnd`` flag.

    Args:
        mb: The launch's mailbox.
        down, down_scale: The rank's 32 down projections, uint8 ``[32, 8192,
            2048]`` in ``BLOCKS`` order, and their scales ``[32, 8192, 128]``
            in ``TILES`` order.
        activated: xup's rows (read past the caches).
        sorted_routes, expert_starts, tile_ends: rplan's route table.
        routes: BF16 ``[rows * 8, 8192]``: the down projections, one row a
            local route.
    """
    mb.stamp("xdown", trace.START)
    _project(
        mb,
        activated,
        down,
        down_scale,
        sorted_routes,
        expert_starts,
        tile_ends,
        routes,
        HIDDEN,
        EXPERT_INTER,
        EXPERT_INTER,
        1,
        False,
        DOWN_N,
        DOWN_K,
        DOWN_STAGES,
        DOWN_COPY_FIRST,
        DOWN_SCALE_N,
        DOWN_SCALE_K,
        ".cv",
        True,
        False,
        True,
    )
    mb.raise_flag("xdnd", gl.program_id(0))
    mb.stamp("xdown", trace.END)


__all__ = [
    "BLOCK_M",
    "XUPF_PAIRS",
    "down_stage",
    "regions",
    "stages",
    "up_stage",
]
