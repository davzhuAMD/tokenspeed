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
and the shared expert. The regular path's EP8 experts (``relu2_moe_routes``,
``expert_norm_combine``) then run on the front launch's FFN input and top-8.
The back launch runs the FFN boundary on their FP32 local sum. These stages
carry the values across:

* xcopy (front), 8 tasks a row, one per owner rank: waits for that owner's 8
  ``xflag`` flags of the row and copies its 1024 columns of the FFN input
  from ``xin`` into ``x_out`` (BF16 ``[rows, 8192]``, global memory).
* rcopy (front), one task a row: the row's top-8 from ``route`` into
  ``ids_out`` (int32 ``[rows, 8]``) and ``weights_out`` (FP32 ``[rows, 8]``).
* rsum (back), 8 tasks a row, one per owner rank: this rank's FP32 routed
  local sum of the owner's 1024 columns (the regular experts' output, read
  from global memory) put into the owner's ``red2`` as kind 1, as the
  in-launch experts' ecomb puts it.

The same ``copy_published`` copies the FFN boundary's next input (``xout``).
"""

from __future__ import annotations

from tokenspeed_kernel_amd._triton import gl, gluon
from tokenspeed_kernel_amd.ops.gfx950.monokernel import schedule, trace
from tokenspeed_kernel_amd.ops.gfx950.monokernel.ergo.dims import (
    HIDDEN,
    OWNED,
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
def rcopy_stage(mb, task, ids_out, weights_out, STAGE: gl.constexpr):
    """Task ``task`` of rcopy: row ``task``'s top-8 ids and weights."""
    mb.stamp(STAGE, trace.START)
    mb = mb.row(task)
    lanes: gl.constexpr = gl.BlockedLayout([1], [64], [gl.num_warps()], [0])
    k = gl.arange(0, TOP_K, lanes)
    ids, weights = mb.poll_many(("route", "route"), (k, TOP_K + k))
    gl.store(ids_out + task * TOP_K + k, ids)
    gl.store(weights_out + task * TOP_K + k, weights.to(gl.float32, bitcast=True))
    mb.stamp(STAGE, trace.END)


@gluon.jit
def rsum_stage(mb, task, routed, RANK: gl.constexpr, STAGE: gl.constexpr):
    """Task ``task`` of rsum: owner rank ``task % 8``'s 1024 columns of row
    ``task // 8`` of this rank's routed local sum ``routed`` (FP32 ``[rows,
    8192]``, written by an earlier launch on this GPU) into the owner's
    ``red2``."""
    mb.stamp(STAGE, trace.START)
    row, owner, _ = schedule.row_task(mb.plan, task, WORLD)
    mb = mb.row(row)
    nw: gl.constexpr = gl.num_warps()
    cl: gl.constexpr = gl.BlockedLayout([OWNED // (64 * nw)], [64], [nw], [0])
    c = gl.arange(0, OWNED, cl)
    values = gl.load(routed + row * HIDDEN + owner * OWNED + c)
    at = (RANK * 2 + ROUTED_KIND) * OWNED + c
    mb.put_peer("red2", owner, at, values.to(gl.int32, bitcast=True))
    mb.stamp(STAGE, trace.END)


__all__ = [
    "back_stages",
    "copy_published",
    "front_stages",
    "rcopy_stage",
    "rsum_stage",
    "xcopy_stage",
]
