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
"""Output projection of one Ergo rank: the first post-attention stage.

Rank ``r`` owns hidden columns ``1024 r .. 1024 r + 1023`` (``dims.OWNED``).
It keeps only that slice of the FP32 residual and reduces only those columns
of the output projection, a reduce-scatter as in Muse Spark's attention tail.

* oproj, 128 tasks of 64 output columns: the rank's ``o_proj`` partial of
  the attention output ``z``. ``z`` is ``[rows, 1024]`` BF16, the rank's 8
  heads, in global memory: attention runs on the regular path before the
  launch, whose boundary makes it visible. The weight is BF16
  ``[8192, 1024]``, 128 KiB a task.
* Each FP32 sum rounds to BF16, like the regular path's partial: there the
  decode GEMM writes BF16 into the Iris all-reduce buffer.
* A task puts its 64 columns of every row into the owner rank's ``red``
  slot of this rank, as BF16 pairs ``[source rank][owned column]``. The
  attention boundary stage then sums the eight partials of its owned
  columns (AR1).
"""

from __future__ import annotations

from tokenspeed_kernel_amd._triton import gl, gluon
from tokenspeed_kernel_amd.ops.gfx950.monokernel import bf16, mx, schedule, trace
from tokenspeed_kernel_amd.ops.gfx950.monokernel.ergo.dims import ATTN, OWNED, WORLD
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import Stage

OPROJ_TASKS = gl.constexpr(128)
OPROJ_COLS = gl.constexpr(64)

PEERS = ("red",)


def regions() -> tuple[tuple[str, int], ...]:
    """The peer region that oproj fills: ``red``, BF16 pairs ``[source rank][owned column]``."""
    return (("red", int(WORLD) * int(OWNED) // 2),)


def stages(base: int) -> tuple[Stage, ...]:
    """The oproj stage, with task 0 on CTA ``base``. Its input ``z`` is a
    tensor, not a mailbox region."""
    return (Stage("oproj", int(OPROJ_TASKS), base, writes=("red",)),)


@gluon.jit
def oproj_stage(mb, task, w, z, RANK: gl.constexpr, STAGE: gl.constexpr):
    """Oproj task ``task``: output columns ``64 task ..`` of every row.

    Args:
        mb: The launch's mailbox. ``red`` is a peer region (:func:`regions`).
        task: The task index, ``0 .. OPROJ_TASKS - 1``.
        w: The rank's ``o_proj``, BF16 ``[8192, 1024]`` in
            ``weights.bf16_tiles`` order.
        z: The attention output, BF16 ``[rows, 1024]`` (contiguous), written
            by an earlier launch on this GPU.
        RANK: This rank, ``0 .. WORLD - 1``.
        STAGE: The stage name in the plan.
    """
    R: gl.constexpr = schedule.rows(mb.plan)
    mb.stamp(STAGE, trace.START)
    NW: gl.constexpr = OPROJ_COLS // 16
    # Issue all 128 KiB of the task's weight before loading z.
    tiles = bf16.load_weight_tiles(
        w,
        nb0=task * NW,
        K=ATTN,
        kit0=0,
        KITS=ATTN // 32,
        SPLIT=gl.num_warps() // NW,
        NW=NW,
        GROUP=NW,
        GROUP_STRIDE=0,
    )
    x_smem = bf16.load_global_rows(z, ATTN, 0, ATTN, R)
    mb.stamp(STAGE, trace.READY)
    out = bf16.gemv(x_smem, tiles, FIRST=0, ROWS=R)  # FP32 [RP, 64]
    mb.stamp(STAGE, trace.COMPUTED)
    RP: gl.constexpr = out.shape[0]
    pairs: gl.constexpr = gl.BlockedLayout([1, 2], [1, 64], [gl.num_warps(), 1], [1, 0])
    values = gl.convert_layout(out.to(gl.bfloat16), pairs)
    word = gl.reshape(
        mx.pack_bf16_pairs(gl.reshape(values, [RP, OPROJ_COLS // 2, 2])),
        [RP, OPROJ_COLS // 2],
    )
    wl: gl.constexpr = word.type.layout
    r = gl.arange(0, RP, gl.SliceLayout(1, wl))[:, None]
    p = gl.arange(0, OPROJ_COLS // 2, gl.SliceLayout(0, wl))[None, :]
    cols_per_rank: gl.constexpr = OWNED // OPROJ_COLS
    owner = task // cols_per_rank
    at = RANK * (OWNED // 2) + (task % cols_per_rank) * (OPROJ_COLS // 2) + p
    # One put serves every row. The padding rows past R are masked; (p >= 0)
    # is always true and only broadcasts the row mask to the words' shape.
    mb.put_peer("red", owner, mb.row_offset(r) + at, word, mask=(r < R) & (p >= 0))
    mb.stamp(STAGE, trace.END)


__all__ = ["OPROJ_COLS", "OPROJ_TASKS", "PEERS", "oproj_stage", "regions", "stages"]
