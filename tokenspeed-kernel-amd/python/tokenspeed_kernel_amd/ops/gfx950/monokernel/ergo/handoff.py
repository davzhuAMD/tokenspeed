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

* xcopy (front), 8 tasks a row, one per owner rank: waits for that owner's 8
  ``xflag`` flags of the row and copies its 1024 columns of the FFN input
  from ``xin`` into ``x_out`` (BF16 ``[rows, 8192]``, global memory).
* rcopy (front), one task a row: the row's top-8 from ``route`` into
  ``topk_ids`` (int64 ``[rows, 8]``, the regular top-k's id dtype, so the
  experts take them without a cast) and ``topk_weights`` (FP32
  ``[rows, 8]``).
* rsum (back), 8 tasks a row, one per owner rank: the owner's 1024 columns
  of this rank's FP32 routed local sum, ``expert_norm_combine`` of the
  routes bit for bit, put into the owner's ``red2`` as kind 1, as the
  in-launch experts' ecomb puts it. Spread over 8 tasks a row, the norm and
  the sum take no launch of their own.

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


def front_stages(base: int, rows: int) -> tuple[Stage, ...]:
    """xcopy and rcopy of ``rows`` token rows, task 0 of each on CTA ``base``."""
    return (
        Stage("xcopy", int(WORLD) * rows, base, reads=("xin", "xflag"), writes=()),
        Stage("rcopy", rows, base, reads=("route",), writes=()),
    )


def back_stages(base: int, rows: int) -> tuple[Stage, ...]:
    """rsum of ``rows`` token rows, task 0 on CTA ``base``."""
    return (Stage("rsum", int(WORLD) * rows, base, writes=("red2",)),)


@gluon.jit
def copy_published(mb, task, out, WORDS: gl.constexpr, FLAGS: gl.constexpr):
    """Task ``task``: owner rank ``task % 8``'s 1024 columns of row ``task //
    8``, published as BF16 words in ``WORDS`` with 8 flags an owner in
    ``FLAGS``, into ``out`` (BF16 ``[rows, 8192]``)."""
    row, owner, _ = schedule.row_task(mb.plan, task, WORLD)
    mb = mb.row(row)
    nw: gl.constexpr = gl.num_warps()
    lanes: gl.constexpr = gl.BlockedLayout([1], [64], [nw], [0])
    mb.poll_flags(FLAGS, owner * TASKS + gl.arange(0, TASKS, lanes))
    # No word load may issue before every wave's poll returned.
    gl.barrier()
    wl: gl.constexpr = gl.BlockedLayout([OWNED // 2 // (64 * nw)], [64], [nw], [0])
    j = gl.arange(0, OWNED // 2, wl)
    words = mb.load_words(WORDS, owner * (OWNED // 2) + j)
    words_out = out.to(gl.pointer_type(gl.int32), bitcast=True)
    gl.store(words_out + row * (HIDDEN // 2) + owner * (OWNED // 2) + j, words)


@gluon.jit
def xcopy_stage(mb, task, x_out, STAGE: gl.constexpr):
    """Task ``task`` of xcopy (see the module docstring)."""
    mb.stamp(STAGE, trace.START)
    copy_published(mb, task, x_out, "xin", "xflag")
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


@gluon.jit
def rsum_stage(
    mb, task, routes, topk_ids, topk_weights, gain, RANK: gl.constexpr, STAGE: gl.constexpr
):
    """Task ``task`` of rsum: owner rank ``task % 8``'s 1024 columns of row
    ``task // 8`` of this rank's routed local sum into the owner's ``red2``.

    The sum is ``expert_norm_combine``'s, bit for bit. Each route of one of
    the rank's experts rounds to BF16, is RMS-normalized over its 8192
    columns with that expert's gain and rounds to BF16 again; the routes are
    weighted and summed in FP32 in slot order.

    Args:
        routes: BF16 ``[rows * 8, 8192]``, ``relu2_moe_routes``' output (an
            earlier launch on this GPU): route ``8 row + slot``.
        topk_ids, topk_weights: int64 and FP32 ``[rows, 8]``, the routes'
            expert ids and weights (rcopy's).
        gain: FP32 ``[32, 8192]``, the rank's experts' output-norm gains.
    """
    mb.stamp(STAGE, trace.START)
    row, owner, _ = schedule.row_task(mb.plan, task, WORLD)
    mb = mb.row(row)
    nw: gl.constexpr = gl.num_warps()
    # The mean square of every route, two routes at a time on the 8 waves.
    # A route spreads over 4 waves, 8 consecutive columns a lane: the layout
    # of expert_norm_combine's row load (a 4-wave program), so each sum takes
    # that kernel's reduction tree. Routes of other ranks' experts load
    # nothing.
    # Route offsets stay int32: a plan holds at most 16 rows, so ``routes``
    # holds at most 2^20 values.
    rl: gl.constexpr = gl.BlockedLayout([1, 8], [1, 64], [nw // 4, 4], [1, 0])
    k = gl.arange(0, TOP_K, gl.SliceLayout(1, rl))
    expert = gl.load(topk_ids + row * TOP_K + k) - RANK * LOCAL_EXPERTS
    local = (expert >= 0) & (expert < LOCAL_EXPERTS)
    col = gl.arange(0, HIDDEN, gl.SliceLayout(0, rl))
    y = gl.load(
        routes + (row * TOP_K + k)[:, None] * HIDDEN + col[None, :],
        mask=local[:, None],
        other=0.0,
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
    y = gl.load(
        routes + (row * TOP_K + k)[:, None] * HIDDEN + cols, mask=local, other=0.0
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
    "rcopy_stage",
    "rsum_stage",
    "xcopy_stage",
]
