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
"""Shared expert of one Ergo rank (TP8): the down projection.

The shared expert is ReLU^2 and not gated:
``down(relu(up(x))^2)``. Under TP8, rank ``r`` holds intermediate columns
``1024 r .. 1024 r + 1023`` (``dims.SHARED_OWNED``). Its down projection
gives an FP32 partial of all 8192 hidden columns, which the FFN boundary
reduces together with the routed experts' partials (the regular path's
joint FP32 all-reduce).

* shd, 128 tasks of 64 output columns. Each computes the rank's down
  projection (BF16 ``[8192, 1024]``, 128 KiB a task) of ``sh``, the BF16
  ReLU^2 activations ``[rows, 1024]``.
* The FP32 sums are not rounded, as in the regular path's FP32-output
  GEMM.
* A task puts its 64 columns of every row into the owner rank's ``red2``,
  kind 0: one FP32 value a pair, ``[source rank][kind][owned column]``.
  ``red2`` is the FFN boundary's input region; kind 1 holds the routed
  experts' local sum.

Phase B adds the up projection and ReLU^2 stages that fill ``sh``.
"""

from __future__ import annotations

from tokenspeed_kernel_amd._triton import gl, gluon
from tokenspeed_kernel_amd.ops.gfx950.monokernel import bf16, schedule, trace
from tokenspeed_kernel_amd.ops.gfx950.monokernel.ergo.dims import (
    OWNED,
    SHARED_OWNED,
    WORLD,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import Stage

DOWN_TASKS = gl.constexpr(128)
DOWN_COLS = gl.constexpr(64)
RED2_KINDS = gl.constexpr(2)  # 0: the shared expert's partial; 1: the routed local sum
SHARED_KIND = gl.constexpr(0)

PEERS = ("red2",)


def regions() -> tuple[tuple[str, int], ...]:
    """``red2``, the FFN boundary's input region, FP32 values
    ``[source rank][kind][owned column]``. A plan with the FFN boundary
    declares it once."""
    return (("red2", int(WORLD) * int(RED2_KINDS) * int(OWNED)),)


def stages(base: int) -> tuple[Stage, ...]:
    """The shd stage, task 0 on CTA ``base``. It reads ``sh``, the ReLU^2
    activations: ``SHARED_OWNED // 2`` BF16 pairs a row."""
    return (Stage("shd", int(DOWN_TASKS), base, reads=("sh",), writes=("red2",)),)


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


__all__ = ["DOWN_COLS", "DOWN_TASKS", "PEERS", "regions", "shd_stage", "stages"]
