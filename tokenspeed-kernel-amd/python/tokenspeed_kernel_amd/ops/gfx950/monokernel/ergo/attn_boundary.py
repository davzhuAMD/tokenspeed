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
"""Attention boundary of one Ergo rank: AR1, post-attention norm, gated residual, FFN-input norm.

Rank ``r`` owns hidden columns ``1024 r .. 1024 r + 1023``: it keeps only that
slice of the FP32 residual stream, and it reduces only those columns of the
attention output projection (a reduce-scatter). The o_proj stage puts each
rank's BF16 partial of the owned columns into the owner's ``red`` region,
source-rank major, as Muse Spark's does.

* bnd1, 8 blocks of 128 owned columns per row, one or two blocks a task
  (``stages``' ``blocks``; two keep a launch of more than 32 rows in one
  round of tasks): sums the 8 ranks' partials in rank order and rounds to
  BF16 (``b``, the all-reduced branch). It puts, per block, four partial
  sums of its columns into every rank's ``ss1``: of ``b^2``,
  ``(c_b w_p b)^2``, ``(c_s h)(c_b w_p b)`` and ``(c_s h)^2``, where ``w_p``
  is the post-attention norm's FP32 gain and ``c_b``, ``c_s`` the residual
  gate's branch and stream coefficients.
* bnd2, after one exchange: ``inv = rsqrt(mean(b^2) + eps)``, the gated
  residual ``h' = c_b (w_p (inv b)) + c_s h`` (FP32, published in ``hp``),
  and the FFN input ``u = bf16(w_f (inv2 h'))`` with ``inv2 = rsqrt(mean(h'^2)
  + eps)``. The sum of ``h'^2`` over all columns comes from the four sums
  (:func:`norm_scales`), so the stage needs one exchange, not two. ``u`` goes
  as BF16 words into every rank's ``xin`` (the shared expert, router and
  experts read the whole row), then one flag per block in ``xflag``.

A block's arithmetic does not depend on how many blocks its task runs, so a
row's values are the same bits at any row count.

Numerics against the regular path (``rms_norm_gated_residual`` after the Iris
all-reduce): the same rounding points (BF16 ``b``, FP32 ``h'``, BF16 ``u``,
gains applied after the normalization, eps 1e-12). The cross-rank sum runs
in rank order, the mean squares sum per task and then across ranks, and the
FFN norm's mean square is the expansion of ``h'^2``: each moves FP32 results
by a few ulps of their terms, which a BF16 rounding of a small ``u`` (where
the gate cancels) can show as more than one BF16 step.
"""

from __future__ import annotations

from tokenspeed_kernel_amd._triton import gl, gluon
from tokenspeed_kernel_amd.ops.gfx950.monokernel import mx, schedule, trace
from tokenspeed_kernel_amd.ops.gfx950.monokernel.ergo.dims import (
    HIDDEN,
    OWNED,
    RMS_EPS,
    WORLD,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import Stage, placement

TASKS = gl.constexpr(8)  # column blocks a row: owned columns split in eight
COLS = gl.constexpr(128)  # owned columns a block
SUMS = gl.constexpr(4)  # partial sums a block puts (see boundary_stages)

PEERS = ("red", "ss1", "xin", "xflag")
# The peer regions that hold flags (Plan.flags).
FLAGS = ("xflag",)


def regions() -> tuple[tuple[str, int], ...]:
    world, owned, tasks = int(WORLD), int(OWNED), int(TASKS)
    return (
        ("red", world * owned // 2),  # BF16 pairs [source rank][owned column]
        ("ss1", world * tasks * int(SUMS)),  # FP32 partial sums [rank][task][sum]
        ("hp", owned),  # FP32 owned slice of the residual after attention (h')
        # Words of BF16 pairs of the whole FFN input, rank-major (2 words a
        # pair of the region), and a flag per task: [rank][task].
        ("xin", world * owned // 4),
        ("xflag", world * tasks),
    )


def stages(bases: dict[str, int], rows: int, blocks: int) -> tuple[Stage, ...]:
    """bnd1 and bnd2 of ``rows`` token rows, placed by ``bases``, ``blocks``
    column blocks a task (1 or 2)."""
    (base,) = placement(bases, ("bnd",))
    if blocks not in (1, 2):
        raise ValueError(f"1 or 2 column blocks a task, got {blocks}")
    tasks = int(TASKS) * rows // blocks
    return (
        Stage("bnd1", tasks, base, reads=("red",), writes=("ss1",)),
        Stage("bnd2", tasks, base, reads=("ss1",), writes=("hp", "xin", "xflag")),
    )


@gluon.constexpr_function
def blocks_per_task(plan, name):
    """Column blocks a task of stage ``name`` (of ``TASKS`` a row) runs."""
    return TASKS * plan.plan.rows // plan.plan.stage(name).tasks


@gluon.constexpr_function
def repeated(name, n):
    """``(name,) * n``: the regions of a poll of ``n`` index tensors."""
    return (name,) * n


@gluon.constexpr_function
def sums_layout(num_warps):
    """Layout of the ``[WORLD * TASKS, SUMS]`` partial sums in ``ss1``."""
    return gl.BlockedLayout([1, SUMS], [64, 1], [num_warps, 1], [1, 0])


@gluon.jit
def sums_index(num_warps: gl.constexpr):
    """The ``ss1`` pair index of every partial sum, in :func:`sums_layout`."""
    sl: gl.constexpr = sums_layout(num_warps)
    rt = gl.arange(0, WORLD * TASKS, gl.SliceLayout(1, sl))[:, None]
    q = gl.arange(0, SUMS, gl.SliceLayout(0, sl))[None, :]
    return rt * SUMS + q


@gluon.jit
def norm_scales(got):
    """Post-attention and FFN-input norm scales from four partial sums:
    branch squares, gated-branch squares, cross term, and stream squares."""
    total = gl.sum(got.to(gl.float32, bitcast=True), axis=0)  # [SUMS]
    q = gl.arange(0, SUMS, total.type.layout)
    ss_b = gl.sum(gl.where(q == 0, total, 0.0), axis=0)
    ss_bb = gl.sum(gl.where(q == 1, total, 0.0), axis=0)
    ss_x = gl.sum(gl.where(q == 2, total, 0.0), axis=0)
    ss_sh = gl.sum(gl.where(q == 3, total, 0.0), axis=0)
    inv = gl.rsqrt(ss_b / HIDDEN + RMS_EPS)
    # The sum of h'^2 over all columns: inv^2 ss_bb + 2 inv ss_x + ss_sh.
    ss_h = gl.maximum(inv * inv * ss_bb + 2.0 * inv * ss_x + ss_sh, 0.0)
    return inv, gl.rsqrt(ss_h / HIDDEN + RMS_EPS)


@gluon.jit
def boundary_stages(
    mb,
    task,
    h,
    post_gain,
    branch_coef,
    stream_coef,
    ffn_gain,
    RANK: gl.constexpr,
):
    """Task ``task`` of bnd1 and bnd2: owned columns ``128 blk ..`` (of the
    rank's 1024) of row ``task // (8 / B)``, for its ``B`` blocks ``blk``
    (``blocks_per_task``). Both phases run every block of the task: the
    blocks of a row share bnd2's exchange.

    Args:
        h: The rank's FP32 residual slice ``[rows, 1024]`` entering the layer.
        post_gain: FP32 gain of the post-attention norm, owned columns.
        branch_coef, stream_coef: FP32 residual-gate coefficients ``sigmoid(s)``
            and ``sqrt(1 - sigmoid(s)^2)``, owned columns.
        ffn_gain: FP32 gain of the FFN-input norm, owned columns.
    """
    B: gl.constexpr = blocks_per_task(mb.plan, "bnd1")
    mb.stamp("bnd1", trace.START)
    row, task, _ = schedule.row_task(mb.plan, task, TASKS // B)
    mb = mb.row(row)
    h = h + row * OWNED
    nw: gl.constexpr = gl.num_warps()
    rl: gl.constexpr = gl.BlockedLayout([1, 1], [1, 64], [1, nw], [1, 0])
    src = gl.arange(0, WORLD, gl.SliceLayout(1, rl))
    j = gl.arange(0, COLS // 2, gl.SliceLayout(0, rl))
    # The parameters load before the first poll: a load after a poll would
    # start only when the poll returns.
    params = ()
    indices = ()
    for b in gl.static_range(B):
        blk = task * B + b
        c = blk * COLS + 2 * j
        params += (
            (
                blk,
                c,
                gl.load(post_gain + c),
                gl.load(post_gain + c + 1),
                gl.load(branch_coef + c),
                gl.load(branch_coef + c + 1),
                gl.load(stream_coef + c) * gl.load(h + c),
                gl.load(stream_coef + c + 1) * gl.load(h + c + 1),
                gl.load(ffn_gain + c),
                gl.load(ffn_gain + c + 1),
            ),
        )
        indices += (src[:, None] * (OWNED // 2) + blk * (COLS // 2) + j[None, :],)
    gots = mb.poll_many(repeated("red", B), indices)
    mb.stamp("bnd1", trace.READY)
    lanes: gl.constexpr = gl.BlockedLayout([1], [64], [nw], [0])
    q = gl.arange(0, SUMS, lanes)
    branches = ()
    for b in gl.static_range(B):
        blk, c, pg_lo, pg_hi, cb_lo, cb_hi, sh_lo, sh_hi, fg_lo, fg_hi = params[b]
        lo_all = mx.bf16_half(gots[b], 0)
        hi_all = mx.bf16_half(gots[b], 1)
        # The all-reduce in rank order: 0, then 1, ...
        lo = gl.zeros([COLS // 2], gl.float32, gl.SliceLayout(0, rl))
        hi = gl.zeros([COLS // 2], gl.float32, gl.SliceLayout(0, rl))
        for p in gl.static_range(WORLD):
            lo += gl.sum(gl.where(src[:, None] == p, lo_all, 0.0), axis=0)
            hi += gl.sum(gl.where(src[:, None] == p, hi_all, 0.0), axis=0)
        lo = lo.to(gl.bfloat16).to(gl.float32)
        hi = hi.to(gl.bfloat16).to(gl.float32)
        gb_lo = cb_lo * (pg_lo * lo)
        gb_hi = cb_hi * (pg_hi * hi)
        sums = gl.where(
            q == 0,
            gl.sum(lo * lo + hi * hi, axis=0),
            gl.where(
                q == 1,
                gl.sum(gb_lo * gb_lo + gb_hi * gb_hi, axis=0),
                gl.where(
                    q == 2,
                    gl.sum(sh_lo * gb_lo + sh_hi * gb_hi, axis=0),
                    gl.sum(sh_lo * sh_lo + sh_hi * sh_hi, axis=0),
                ),
            ),
        )
        word = gl.convert_layout(sums, lanes).to(gl.int32, bitcast=True)
        for p in gl.static_range(WORLD):
            mb.put_peer("ss1", p, (RANK * TASKS + blk) * SUMS + q, word)
        branches += ((lo, hi),)
    mb.stamp("bnd1", trace.END)

    mb.stamp("bnd2", trace.START)
    (got,) = mb.poll_many(("ss1",), (sums_index(nw),))
    mb.stamp("bnd2", trace.READY)
    inv, inv2 = norm_scales(got)
    for b in gl.static_range(B):
        blk, c, pg_lo, pg_hi, cb_lo, cb_hi, sh_lo, sh_hi, fg_lo, fg_hi = params[b]
        lo, hi = branches[b]
        # The regular path's order: the gain multiplies the normalized
        # branch, then the gate mixes it with the stream.
        hp_lo = cb_lo * (pg_lo * (inv * lo)) + sh_lo
        hp_hi = cb_hi * (pg_hi * (inv * hi)) + sh_hi
        # The FFN boundary reads h' on other CTAs: through the mailbox, not
        # memory.
        mb.put("hp", c, hp_lo.to(gl.int32, bitcast=True))
        mb.put("hp", c + 1, hp_hi.to(gl.int32, bitcast=True))
        u_lo = fg_lo * (inv2 * hp_lo)
        u_hi = fg_hi * (inv2 * hp_hi)
        word = (
            u_lo.to(gl.bfloat16).to(gl.int16, bitcast=True).to(gl.int32) & 0xFFFF
        ) | (u_hi.to(gl.bfloat16).to(gl.int16, bitcast=True).to(gl.int32) << 16)
        for p in gl.static_range(WORLD):
            mb.store_words_peer("xin", p, RANK * (OWNED // 2) + c // 2, word)
        mb.raise_flag_peers("xflag", RANK * TASKS + blk)
    mb.stamp("bnd2", trace.END)
