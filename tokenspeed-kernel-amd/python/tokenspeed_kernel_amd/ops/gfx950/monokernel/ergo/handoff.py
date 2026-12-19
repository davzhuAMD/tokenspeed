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

"""Hand-offs of Ergo's post-attention half when it runs as two launches
around the regular path's routed experts.

The front launch runs o_proj, the attention boundary, the router and top-8
and the shared expert's up projection. The regular path's EP8 expert
projections (``relu2_moe_routes``) then run on the front launch's FFN input
and top-8. The back launch normalizes and sums their routes, then runs the
FFN boundary. These stages carry the values across:

* xcopy (front), 8 owner ranks a row, one or two a task (two keep a launch
  of more than 32 rows in one round of tasks): waits for an owner's 8
  ``xflag`` flags of the row and copies its 1024 columns of the FFN input
  from ``xin`` into ``x_out`` (BF16 ``[rows, 8192]``, global memory).
* rcopy (front), one task a row: the row's top-8 from ``route`` into
  ``topk_ids`` (int64 ``[rows, 8]``, the regular top-k's id dtype, so the
  experts take them without a cast) and ``topk_weights`` (FP32
  ``[rows, 8]``).
* rplan (front), one task: the route table of the rank's experts that the
  regular projections (``project_relu2_moe_routes_gfx950``) read, so they
  run without their plan launch. It is ``plan_relu2_routes_gfx950``'s
  output bit for bit, for ``relu2_routes_block_rows`` row tiles: the local
  routes sorted by expert and then by route index (``sorted_routes``), each
  expert's start in that order (``expert_starts``, 33 entries) and its
  exclusive end in the grid of row tiles (``tile_ends``). It zeroes no
  route rows: rsum reads only the local routes.
* rsum (back), 8 tasks a row, one per owner rank: the owner's 1024 columns
  of this rank's FP32 routed local sum, ``expert_norm_combine`` of the
  routes bit for bit, put into the owner's ``red2`` as kind 1, as the
  in-launch experts' ecomb puts it. Spread over 8 tasks a row, the norm and
  the sum take no launch of their own. Past 32 rows its tasks run in two
  rounds. When the back launch runs the projections itself (:mod:`xroutes`),
  rsum first waits for every CTA's down projections and reads the routes
  past the caches.

The same ``copy_published`` copies the FFN boundary's next input (``xout``).
"""

from __future__ import annotations

from tokenspeed_kernel_amd import _extern
from tokenspeed_kernel_amd._triton import gl, gluon
from tokenspeed_kernel_amd.ops.gfx950.monokernel import schedule, trace
from tokenspeed_kernel_amd.ops.gfx950.monokernel.ergo.dims import (
    HIDDEN,
    LOCAL_EXPERTS,
    OWNED,
    RMS_EPS,
    TOP_K,
    WORLD,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import Stage

TASKS = gl.constexpr(8)  # flags a row of one owner: its boundary tasks
ROUTED_KIND = gl.constexpr(1)  # red2 kind of the routed local sum


def _owner_tasks(rows: int, owners: int) -> int:
    if owners not in (1, 2):
        raise ValueError(f"1 or 2 owners a task, got {owners}")
    return int(WORLD) * rows // owners


def front_stages(
    base: int, plan_base: int, rows: int, owners: int
) -> tuple[Stage, ...]:
    """xcopy and rcopy of ``rows`` token rows, task 0 of each on CTA
    ``base``, ``owners`` owner ranks an xcopy task (1 or 2), and rplan's one
    task on CTA ``plan_base``."""
    return (
        Stage(
            "xcopy",
            _owner_tasks(rows, owners),
            base,
            reads=("xin", "xflag"),
            writes=(),
        ),
        Stage("rcopy", rows, base, reads=("route",), writes=()),
        Stage("rplan", 1, plan_base, reads=("route",), writes=()),
    )


def back_stages(base: int, rows: int) -> tuple[Stage, ...]:
    """rsum of ``rows`` token rows, task 0 on CTA ``base``."""
    return (Stage("rsum", int(WORLD) * rows, base, writes=("red2",)),)


@gluon.constexpr_function
def owners_per_task(plan, name):
    """Owner ranks a task of stage ``name`` (of ``WORLD`` a row) serves."""
    return WORLD * plan.plan.rows // plan.plan.stage(name).tasks


@gluon.jit
def copy_published(
    mb, task, out, WORDS: gl.constexpr, FLAGS: gl.constexpr, OWNERS: gl.constexpr
):
    """Task ``task``: its ``OWNERS`` owner ranks' 1024 columns each of row
    ``task // (8 / OWNERS)`` (owners ``OWNERS * (task % (8 / OWNERS)) ..``),
    published as BF16 words in ``WORDS`` with 8 flags an owner in ``FLAGS``,
    into ``out`` (BF16 ``[rows, 8192]``)."""
    row, first, _ = schedule.row_task(mb.plan, task, WORLD // OWNERS)
    mb = mb.row(row)
    nw: gl.constexpr = gl.num_warps()
    lanes: gl.constexpr = gl.BlockedLayout([1], [64], [nw], [0])
    # The task's owners' flags in one poll.
    mb.poll_flags(FLAGS, first * OWNERS * TASKS + gl.arange(0, OWNERS * TASKS, lanes))
    # No word load may issue before every wave's poll returned.
    gl.barrier()
    wl: gl.constexpr = gl.BlockedLayout([OWNED // 2 // (64 * nw)], [64], [nw], [0])
    j = gl.arange(0, OWNED // 2, wl)
    words_out = out.to(gl.pointer_type(gl.int32), bitcast=True)
    for k in gl.static_range(OWNERS):
        owner = first * OWNERS + k
        words = mb.load_words(WORDS, owner * (OWNED // 2) + j)
        gl.store(words_out + row * (HIDDEN // 2) + owner * (OWNED // 2) + j, words)


@gluon.jit
def xcopy_stage(mb, task, x_out, STAGE: gl.constexpr):
    """Task ``task`` of xcopy (see the module docstring)."""
    mb.stamp(STAGE, trace.START)
    copy_published(mb, task, x_out, "xin", "xflag", owners_per_task(mb.plan, STAGE))
    mb.stamp(STAGE, trace.END)


@gluon.jit
def rcopy_stage(mb, task, topk_ids, topk_weights, STAGE: gl.constexpr):
    """Task ``task`` of rcopy: row ``task``'s top-8 ids and weights."""
    mb.stamp(STAGE, trace.START)
    mb = mb.row(task)
    lanes: gl.constexpr = gl.BlockedLayout([1], [64], [gl.num_warps()], [0])
    k = gl.arange(0, TOP_K, lanes)
    ids, weights = mb.poll_many(("route", "route"), (k, TOP_K + k))
    gl.store(topk_ids + task * TOP_K + k, ids.to(gl.int64))
    gl.store(topk_weights + task * TOP_K + k, weights.to(gl.float32, bitcast=True))
    mb.stamp(STAGE, trace.END)


@gluon.constexpr_function
def _route_regs(block_routes, num_warps):
    """Routes a thread holds in rplan's hit matrix: ``block_routes`` over
    the lane pairs and the waves."""
    return max(1, block_routes // (2 * num_warps))


@gluon.constexpr_function
def _route_block(routes):
    """Routes of the table's one pass: ``routes`` rounded up to a power of
    two."""
    return 1 << (routes - 1).bit_length()


@gluon.jit
def rplan_stage(
    mb,
    sorted_routes,
    expert_starts,
    tile_ends,
    RANK: gl.constexpr,
    BLOCK_M: gl.constexpr,
    STAGE: gl.constexpr,
):
    """rplan's one task: the route table of the launch's top-8 on the rank's
    experts (see the module docstring), as ``plan_relu2_routes_gfx950``
    computes it for ``BLOCK_M``-row tiles.

    Args:
        sorted_routes: int32 ``[>= rows * 8]``: the local routes' flattened
            indices (``8 row + slot``), by local expert, then by route.
        expert_starts: int32 ``[33]``: each local expert's first entry in
            ``sorted_routes``, then the local route count.
        tile_ends: int32 ``[32]``: each local expert's exclusive end in the
            grid of ``BLOCK_M``-row tiles.
    """
    mb.stamp(STAGE, trace.START)
    nw: gl.constexpr = gl.num_warps()
    ROWS: gl.constexpr = schedule.rows(mb.plan)
    ROUTES: gl.constexpr = ROWS * TOP_K
    BLOCK_R: gl.constexpr = _route_block(ROUTES)
    # [route, local expert] hits: the 32 experts along the lanes, the routes
    # over the lane pairs and the waves, consecutive routes in each thread's
    # registers. The scan along the routes then runs once over the registers,
    # the lane pairs and the waves; routes strided over the threads would
    # make it a chain of one cross-wave scan a register.
    hl: gl.constexpr = gl.BlockedLayout(
        [_route_regs(BLOCK_R, nw), 1], [2, 32], [nw, 1], [1, 0]
    )
    q = gl.arange(0, BLOCK_R, gl.SliceLayout(1, hl))
    # Route q is slot q % 8 of row q // 8's route; routes past the launch's
    # poll its last row again (the padding of Mailbox.row_offset).
    row = gl.minimum(q // TOP_K, ROWS - 1)
    ids = mb.poll_pairs(
        (row * schedule.row_pairs(mb.plan) + mb.pairs("route", q % TOP_K),)
    )[0]
    mb.stamp(STAGE, trace.READY)
    expert = ids - RANK * LOCAL_EXPERTS
    local = (q < ROUTES) & (expert >= 0) & (expert < LOCAL_EXPERTS)
    el: gl.constexpr = gl.SliceLayout(0, hl)
    e = gl.arange(0, LOCAL_EXPERTS, el)
    hits = ((expert[:, None] == e[None, :]) & local[:, None]).to(gl.int32)
    # Per-expert scans on a 1-D layout (a slice layout's scan does not
    # lower), as the regular plan runs them.
    vl: gl.constexpr = gl.BlockedLayout([1], [64], [nw], [0])
    counts = gl.convert_layout(gl.sum(hits, 0), vl)
    starts = gl.cumsum(counts, 0) - counts
    ev = gl.arange(0, LOCAL_EXPERTS, vl)
    gl.store(expert_starts + ev, starts)
    gl.store(expert_starts + LOCAL_EXPERTS, gl.sum(counts, 0))
    gl.store(tile_ends + ev, gl.cumsum((counts + BLOCK_M - 1) // BLOCK_M, 0))
    # A local route's entry: its expert's start plus the expert's routes
    # before it.
    starts = gl.convert_layout(starts, el)
    entry = gl.sum((gl.cumsum(hits, 0) - hits + starts[None, :]) * hits, 1)
    mb.stamp(STAGE, trace.COMPUTED)
    gl.store(sorted_routes + entry, q, mask=local)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def rsum_stage(
    mb,
    task,
    routes,
    topk_ids,
    topk_weights,
    gain,
    RANK: gl.constexpr,
    STAGE: gl.constexpr,
):
    """Task ``task`` of rsum: owner rank ``task % 8``'s 1024 columns of row
    ``task // 8`` of this rank's routed local sum into the owner's ``red2``.

    The sum is ``expert_norm_combine``'s, bit for bit. Each route of one of
    the rank's experts rounds to BF16, is RMS-normalized over its 8192
    columns with that expert's gain and rounds to BF16 again; the routes are
    weighted and summed in FP32 in slot order.

    Args:
        routes: BF16 ``[rows * 8, 8192]``, ``relu2_moe_routes``' output:
            route ``8 row + slot``. An earlier launch on this GPU wrote it,
            or this launch's xdown stage when the plan has one.
        topk_ids, topk_weights: int64 and FP32 ``[rows, 8]``, the routes'
            expert ids and weights (rcopy's).
        gain: FP32 ``[32, 8192]``, the rank's experts' output-norm gains.
    """
    mb.stamp(STAGE, trace.START)
    nw: gl.constexpr = gl.num_warps()
    if schedule.has_stage(mb.plan, "xdown"):
        # Every CTA's down projections (row 0's flags), then their routes
        # past the caches: other CTAs of this launch wrote them.
        lanes: gl.constexpr = gl.BlockedLayout([1], [64], [nw], [0])
        mb.poll_flags("xdnd", gl.arange(0, schedule.grid(mb.plan), lanes))
        # No route load may issue before every wave's poll returned.
        gl.barrier()
        ROUTES_CACHE: gl.constexpr = ".cv"
    else:
        ROUTES_CACHE: gl.constexpr = ""
    row, owner, _ = schedule.row_task(mb.plan, task, WORLD)
    mb = mb.row(row)
    # The mean square of every route, two routes at a time on the 8 waves.
    # A route spreads over 4 waves, 8 consecutive columns a lane: the layout
    # of expert_norm_combine's row load (a 4-wave program), so each sum takes
    # that kernel's reduction tree. Routes of other ranks' experts load
    # nothing.
    # Route offsets stay int32: a split plan holds at most 56 rows
    # (layer.MAX_ROWS), so ``routes`` holds at most 56 * 8 * 8192 < 2^22
    # values. Buffer loads: a ``.cv`` global load waits for itself
    # (``s_waitcnt vmcnt(0)`` after each), a buffer load does not. A masked
    # lane reads out of bounds, which a buffer load returns as zero: an
    # ``other`` would add a select after each load, which waits for it.
    rl: gl.constexpr = gl.BlockedLayout([1, 8], [1, 64], [nw // 4, 4], [1, 0])
    k = gl.arange(0, TOP_K, gl.SliceLayout(1, rl))
    expert = gl.load(topk_ids + row * TOP_K + k) - RANK * LOCAL_EXPERTS
    local = (expert >= 0) & (expert < LOCAL_EXPERTS)
    col = gl.arange(0, HIDDEN, gl.SliceLayout(0, rl))
    y = gl.amd.cdna4.buffer_load(
        routes,
        (row * TOP_K + k)[:, None] * HIDDEN + col[None, :],
        mask=local[:, None] & (col >= 0)[None, :],
        cache=ROUTES_CACHE,
    ).to(gl.float32)
    # Products unfused from the sums, as expert_norm_combine compiles them.
    rstd = gl.rsqrt(gl.sum(_extern.arithmetic_fence(y * y), axis=1) / HIDDEN + RMS_EPS)
    # The owner's columns of every route: the routes in each thread's
    # registers, the columns over the lanes.
    ol: gl.constexpr = gl.BlockedLayout(
        [1, OWNED // (64 * nw)], [1, 64], [1, nw], [1, 0]
    )
    kl: gl.constexpr = gl.SliceLayout(1, ol)
    k = gl.arange(0, TOP_K, kl)
    expert = gl.convert_layout(expert, kl)
    local = ((expert >= 0) & (expert < LOCAL_EXPERTS))[:, None]
    rstd = gl.convert_layout(rstd, kl)[:, None]
    weight = gl.load(topk_weights + row * TOP_K + k)[:, None]
    c = gl.arange(0, OWNED, gl.SliceLayout(0, ol))
    cols = owner * OWNED + c[None, :]
    y = gl.amd.cdna4.buffer_load(
        routes,
        (row * TOP_K + k)[:, None] * HIDDEN + cols,
        mask=local & (cols >= 0),
        cache=ROUTES_CACHE,
    ).to(gl.float32)
    g = gl.load(gain + expert[:, None] * HIDDEN + cols, mask=local, other=0.0)
    n = (y * rstd * g).to(gl.bfloat16).to(gl.float32)
    terms = _extern.arithmetic_fence(n * weight)
    # In slot order from +0, as expert_norm_combine adds them. A route of
    # another rank's expert adds +0, which changes no sum.
    total = gl.zeros([OWNED], gl.float32, gl.SliceLayout(0, ol))
    for q in gl.static_range(TOP_K):
        total += gl.sum(gl.where(k[:, None] == q, terms, 0.0), axis=0)
    at = (RANK * 2 + ROUTED_KIND) * OWNED + c
    mb.put_peer("red2", owner, at, total.to(gl.int32, bitcast=True))
    mb.stamp(STAGE, trace.END)


__all__ = [
    "back_stages",
    "copy_published",
    "front_stages",
    "owners_per_task",
    "rcopy_stage",
    "rplan_stage",
    "rsum_stage",
    "xcopy_stage",
]
