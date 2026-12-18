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
"""Shared expert of one Ergo rank (TP8).

The shared expert is ReLU^2 and not gated:
``down(relu(up(x))^2)``. Under TP8, rank ``r`` holds intermediate columns
``1024 r .. 1024 r + 1023`` (``dims.SHARED_OWNED``). Its down projection
gives an FP32 partial of all 8192 hidden columns, which the FFN boundary
reduces together with the routed experts' partials (the regular path's
joint FP32 all-reduce).

* shu, 256 tasks: intermediate columns ``32 b ..`` over K slice ``s`` of
  1024 (task ``s * 32 + b``). One GEMV of the launch's rows of the BF16 FFN
  input (``xin``, read as the router reads it: ``route.load_xin_slice``) by
  the rank's up projection
  (BF16 ``[1024, 8192]``, 64 KiB a task) publishes FP32 partials in ``su``
  ``[slice][column]``.
* sha, one task a row: adds the 8 slices' partials in slice order, rounds to
  BF16 (the regular up projection's output), then ``relu(u)^2`` in FP32
  rounded to BF16 (the regular ``relu2``). Publishes ``sh``, BF16 pairs.
* shd, 128 tasks of 64 output columns. Each computes the rank's down
  projection (BF16 ``[8192, 1024]``, 128 KiB a task) of ``sh``, the BF16
  ReLU^2 activations ``[rows, 1024]``.
* The FP32 sums are not rounded, as in the regular path's FP32-output
  GEMM.
* A task puts its 64 columns of every row into the owner rank's ``red2``,
  kind 0: one FP32 value a pair, ``[source rank][kind][owned column]``.
  ``red2`` is the FFN boundary's input region; kind 1 holds the routed
  experts' local sum.

The up projection's FP32 sums run in another order than the regular decode
GEMM's split-K: its BF16 output can differ by one step.
"""

from __future__ import annotations

from tokenspeed_kernel_amd._triton import gl, gluon
from tokenspeed_kernel_amd.ops.gfx950.monokernel import bf16, mx, schedule, trace
from tokenspeed_kernel_amd.ops.gfx950.monokernel.ergo import route
from tokenspeed_kernel_amd.ops.gfx950.monokernel.ergo.dims import (
    HIDDEN,
    OWNED,
    SHARED_OWNED,
    WORLD,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import Stage

UP_SLICES = gl.constexpr(8)
UP_SLICE_K = gl.constexpr(HIDDEN // UP_SLICES)  # 1024
UP_COLS = gl.constexpr(32)  # intermediate columns of a shu task
UP_BLOCKS = gl.constexpr(SHARED_OWNED // UP_COLS)  # 32
UP_TASKS = gl.constexpr(UP_SLICES * UP_BLOCKS)  # 256
DOWN_TASKS = gl.constexpr(128)
DOWN_COLS = gl.constexpr(64)
RED2_KINDS = gl.constexpr(2)  # 0: the shared expert's partial; 1: the routed local sum
SHARED_KIND = gl.constexpr(0)

PEERS = ("red2",)


def regions() -> tuple[tuple[str, int], ...]:
    """The shared expert's regions, per row. ``red2`` is the FFN boundary's
    input region (FP32 values ``[source rank][kind][owned column]``); a plan
    with the FFN boundary declares it once."""
    return (
        ("su", int(UP_SLICES) * int(SHARED_OWNED)),  # FP32 partials [slice][column]
        ("sh", int(SHARED_OWNED) // 2),  # BF16 pairs of relu(u)^2
        ("red2", int(WORLD) * int(RED2_KINDS) * int(OWNED)),
    )


def stages(base: int, rows: int) -> tuple[Stage, ...]:
    """Shu, sha and shd of ``rows`` token rows, task 0 of each on CTA
    ``base``. Shu reads ``xin`` and ``xflag``, the attention boundary's peer
    regions (``attn_boundary``)."""
    return (
        Stage("shu", int(UP_TASKS), base, reads=("xin", "xflag"), writes=("su",)),
        Stage("sha", rows, base, reads=("su",), writes=("sh",)),
        Stage("shd", int(DOWN_TASKS), base, reads=("sh",), writes=("red2",)),
    )


def down_stages(base: int) -> tuple[Stage, ...]:
    """Shd alone, task 0 on CTA ``base``, ``sh`` filled by the host."""
    return (Stage("shd", int(DOWN_TASKS), base, reads=("sh",), writes=("red2",)),)


@gluon.jit
def shu_weights(w, task):
    """Issue the weight loads of shu task ``task`` (64 KiB); nothing waits.
    The tiles go to :func:`shu_compute`."""
    s = task // UP_BLOCKS
    b = task % UP_BLOCKS
    NW: gl.constexpr = UP_COLS // 16
    return bf16.load_weight_tiles(
        w,
        nb0=b * NW,
        K=HIDDEN,
        kit0=s * (UP_SLICE_K // 32),
        KITS=UP_SLICE_K // 32,
        SPLIT=gl.num_warps() // NW,
        NW=NW,
        GROUP=NW,
        GROUP_STRIDE=0,
    )


@gluon.jit
def shu_compute(mb, task, tiles, STAGE: gl.constexpr):
    """Shu task ``task`` on its issued weight tiles (:func:`shu_weights`):
    poll the K slice of ``xin``, the GEMV, the puts."""
    R: gl.constexpr = schedule.rows(mb.plan)
    s = task // UP_BLOCKS
    b = task % UP_BLOCKS
    gl.static_assert(UP_SLICE_K == route.SLICE_K)
    x_smem = route.load_xin_slice(mb, s, R)
    mb.stamp(STAGE, trace.READY)
    out = bf16.gemv(x_smem, tiles, FIRST=0, ROWS=R)  # FP32 [RP, 32]
    mb.stamp(STAGE, trace.COMPUTED)
    RP: gl.constexpr = out.shape[0]
    ol: gl.constexpr = gl.BlockedLayout([1, 1], [2, 32], [gl.num_warps(), 1], [1, 0])
    values = gl.convert_layout(out, ol)
    r = gl.arange(0, RP, gl.SliceLayout(1, ol))[:, None]
    c = gl.arange(0, UP_COLS, gl.SliceLayout(0, ol))[None, :]
    at = s * SHARED_OWNED + b * UP_COLS + c
    mb.put(
        "su",
        mb.row_offset(r) + at,
        values.to(gl.int32, bitcast=True),
        mask=(r < R) & (c >= 0),
    )
    mb.stamp(STAGE, trace.END)


@gluon.jit
def shu_stage(mb, task, w, STAGE: gl.constexpr):
    """Shu task ``task``: FP32 partials of 32 intermediate columns over one K slice.

    Args:
        mb: The launch's mailbox, with the attention boundary's ``xin`` and
            ``xflag`` peer regions.
        task: The task index, ``0 .. UP_TASKS - 1``.
        w: The rank's shared up projection, BF16 ``[1024, 8192]`` in
            ``weights.bf16_tiles`` order.
        STAGE: The stage name in the plan.
    """
    mb.stamp(STAGE, trace.START)
    shu_compute(mb, task, shu_weights(w, task), STAGE)


@gluon.jit
def sha_stage(mb, task, STAGE: gl.constexpr):
    """Sha task ``task``: ``relu(u)^2`` of row ``task``'s 1024 columns."""
    mb.stamp(STAGE, trace.START)
    mb = mb.row(task)
    nw: gl.constexpr = gl.num_warps()
    ll: gl.constexpr = gl.BlockedLayout([UP_SLICES, 2], [1, 64], [1, nw], [0, 1])
    src = gl.arange(0, UP_SLICES, gl.SliceLayout(1, ll))
    col = gl.arange(0, SHARED_OWNED, gl.SliceLayout(0, ll))
    (got,) = mb.poll_many(("su",), (src[:, None] * SHARED_OWNED + col[None, :],))
    mb.stamp(STAGE, trace.READY)
    parts = got.to(gl.float32, bitcast=True)
    # Slice order: ((p0 + p1) + p2) + ... (each column has one non-zero term
    # per pass, so the sums below are exact).
    u = gl.zeros([SHARED_OWNED], gl.float32, gl.SliceLayout(0, ll))
    for p in gl.static_range(UP_SLICES):
        u = u + gl.sum(gl.where(src[:, None] == p, parts, 0.0), axis=0)
    # The regular path rounds the up projection to BF16, then relu2 squares
    # in FP32 and rounds again.
    u = u.to(gl.bfloat16).to(gl.float32)
    h = gl.maximum(u, 0.0)
    h = (h * h).to(gl.bfloat16)
    pl: gl.constexpr = gl.BlockedLayout([2], [64], [nw], [0])
    h = gl.convert_layout(h, pl)
    word = gl.reshape(
        mx.pack_bf16_pairs(gl.reshape(h, [SHARED_OWNED // 2, 2])),
        [SHARED_OWNED // 2],
    )
    pair = gl.arange(0, SHARED_OWNED // 2, word.type.layout)
    mb.stamp(STAGE, trace.COMPUTED)
    mb.put("sh", pair, word)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def shd_stage(mb, task, w, RANK: gl.constexpr, STAGE: gl.constexpr):
    """Shd task ``task``: output columns ``64 task ..`` of every row.

    Args:
        mb: The launch's mailbox. ``sh`` holds the ReLU^2 activation rows
            (BF16 pairs), and ``red2`` is a peer region (:func:`regions`).
        task: The task index, ``0 .. DOWN_TASKS - 1``.
        w: The rank's shared down projection, BF16 ``[8192, 1024]`` in
            ``weights.bf16_tiles`` order.
        RANK: This rank, ``0 .. WORLD - 1``.
        STAGE: The stage name in the plan.
    """
    R: gl.constexpr = schedule.rows(mb.plan)
    mb.stamp(STAGE, trace.START)
    NW: gl.constexpr = DOWN_COLS // 16
    # Issue all 128 KiB of the task's weight before polling the activations.
    tiles = bf16.load_weight_tiles(
        w,
        nb0=task * NW,
        K=SHARED_OWNED,
        kit0=0,
        KITS=SHARED_OWNED // 32,
        SPLIT=gl.num_warps() // NW,
        NW=NW,
        GROUP=NW,
        GROUP_STRIDE=0,
    )
    x_smem, _ = bf16.load_rows(mb, "sh", 0, SHARED_OWNED, R)
    mb.stamp(STAGE, trace.READY)
    out = bf16.gemv(x_smem, tiles, FIRST=0, ROWS=R)  # FP32 [RP, 64]
    mb.stamp(STAGE, trace.COMPUTED)
    RP: gl.constexpr = out.shape[0]
    ol: gl.constexpr = gl.BlockedLayout([1, 1], [1, 64], [gl.num_warps(), 1], [1, 0])
    values = gl.convert_layout(out, ol)
    r = gl.arange(0, RP, gl.SliceLayout(1, ol))[:, None]
    c = gl.arange(0, DOWN_COLS, gl.SliceLayout(0, ol))[None, :]
    cols_per_rank: gl.constexpr = OWNED // DOWN_COLS
    owner = task // cols_per_rank
    at = (
        (RANK * RED2_KINDS + SHARED_KIND) * OWNED
        + (task % cols_per_rank) * DOWN_COLS
        + c
    )
    # One put serves every row. The padding rows past R are masked; (c >= 0)
    # is always true and only broadcasts the row mask to the values' shape.
    mb.put_peer(
        "red2",
        owner,
        mb.row_offset(r) + at,
        values.to(gl.int32, bitcast=True),
        mask=(r < R) & (c >= 0),
    )
    mb.stamp(STAGE, trace.END)


__all__ = [
    "DOWN_COLS",
    "DOWN_TASKS",
    "PEERS",
    "UP_TASKS",
    "down_stages",
    "regions",
    "sha_stage",
    "shd_stage",
    "shu_compute",
    "shu_stage",
    "shu_weights",
    "stages",
]
