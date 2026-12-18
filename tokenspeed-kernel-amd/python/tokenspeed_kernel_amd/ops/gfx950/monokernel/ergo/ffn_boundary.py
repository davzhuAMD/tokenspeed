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
"""FFN boundary of one Ergo rank: AR2/AR3, shared-expert norm, post-FFN norm,
gated residual and the next layer's input norm.

Rank ``r`` owns hidden columns ``1024 r .. 1024 r + 1023`` and their FP32
residual slice, as in :mod:`attn_boundary`. The shared expert's TP partial
and the routed experts' local sum are FP32 (the regular path's joint FP32
reduction): each rank puts both of the owner's columns into the owner's
``red2`` region, ``[source rank][shared, routed][owned column]`` FP32 words.

* fb1, 8 blocks of 128 owned columns per row, one or two blocks a task
  (``stages``' ``blocks``, as in :mod:`attn_boundary`): sums the 8 ranks'
  shared and routed partials in rank order (AR2, AR3) and rounds both to BF16
  (``s``, ``t``), as the boundary rounds the regular path's FP32 sums. It
  puts each block's partial sum of ``s^2`` into every rank's ``ssa``.
* fb2: the shared norm ``q = bf16(w_s (inv_s s))``, the branch
  ``a = bf16(t + q)``, and four partial sums into every rank's ``ssb``:
  of ``a^2``, ``(c_b w_p a)^2``, ``(c_s h')(c_b w_p a)`` and ``(c_s h')^2``,
  where ``h'`` is the stream after attention (``hp``).
* fb3: the post-FFN norm, the gated residual ``h'' = c_b (w_p (inv a)) +
  c_s h'`` (FP32, stored to ``h_out``, the next layer's stream), and the
  next layer's input ``v = bf16(w_n (inv2 h''))`` as BF16 words into every
  rank's ``xnext`` with a flag per task in ``nflag``. The sum of ``h''^2``
  is the expansion of the four sums, as in :mod:`attn_boundary`.
* xout, 8 owners a row, one or two a task: waits for an owner's 8
  ``nflag`` flags of the row and copies its 1024 columns of ``xnext`` into
  ``a_out``, the next layer's BF16 input in global memory. The next layer's
  attention runs on the regular path, which reads a tensor, and the copy
  also holds the launch until every rank's part of its output has landed.

Numerics against the regular path (``rms_norm_gated_residual`` on the
FP32 joint all-reduce): the same rounding points (BF16 ``s``, ``t``, ``q``,
``a`` and ``v``, FP32 ``h''``, eps 1e-12). The cross-rank sums run in rank
order and the mean squares sum per task, then across ranks; a mean square's
last-bit change can flip the BF16 rounding of ``q`` or ``a`` (by one step).
"""

from __future__ import annotations

from tokenspeed_kernel_amd._triton import gl, gluon
from tokenspeed_kernel_amd.ops.gfx950.monokernel import schedule, trace
from tokenspeed_kernel_amd.ops.gfx950.monokernel.ergo import handoff
from tokenspeed_kernel_amd.ops.gfx950.monokernel.ergo.attn_boundary import (
    blocks_per_task,
    repeated,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.ergo.dims import (
    HIDDEN,
    OWNED,
    RMS_EPS,
    WORLD,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import Stage, placement

TASKS = gl.constexpr(8)  # column blocks a row: owned columns split in eight
COLS = gl.constexpr(128)  # owned columns a block
SUMS = gl.constexpr(4)  # partial sums a block puts into ssb

PEERS = ("red2", "ssa", "ssb", "xnext", "nflag")
# The peer regions that hold flags (Plan.flags).
FLAGS = ("nflag",)


def regions() -> tuple[tuple[str, int], ...]:
    world, owned, tasks = int(WORLD), int(OWNED), int(TASKS)
    return (
        ("red2", world * 2 * owned),  # FP32 [source rank][shared, routed][owned column]
        ("ssa", world * tasks),  # FP32 partial sums of s^2 [rank][task]
        ("ssb", world * tasks * int(SUMS)),  # FP32 partial sums [rank][task][sum]
        # Words of BF16 pairs of the next layer's whole input, rank-major (2
        # words a pair of the region), and a flag per task: [rank][task].
        ("xnext", world * owned // 4),
        ("nflag", world * tasks),
    )


def stages(bases: dict[str, int], rows: int, blocks: int) -> tuple[Stage, ...]:
    """fb1, fb2 and fb3 of ``rows`` token rows, placed by ``bases``,
    ``blocks`` column blocks a task (1 or 2)."""
    (base,) = placement(bases, ("fb",))
    if blocks not in (1, 2):
        raise ValueError(f"1 or 2 column blocks a task, got {blocks}")
    tasks = int(TASKS) * rows // blocks
    return (
        Stage("fb1", tasks, base, reads=("red2", "hp"), writes=("ssa",)),
        Stage("fb2", tasks, base, reads=("ssa",), writes=("ssb",)),
        Stage("fb3", tasks, base, reads=("ssb",), writes=("xnext", "nflag")),
    )


def xout_stages(base: int, rows: int, owners: int) -> tuple[Stage, ...]:
    """xout of ``rows`` token rows, task 0 on CTA ``base``, ``owners``
    owner ranks a task (1 or 2)."""
    if owners not in (1, 2):
        raise ValueError(f"1 or 2 owners a task, got {owners}")
    tasks = int(WORLD) * rows // owners
    return (Stage("xout", tasks, base, reads=("xnext", "nflag"), writes=()),)


@gluon.jit
def _total(got, q):
    """Sum over the ranks' tasks of partial sum ``q`` of ``got`` ``[n, SUMS]``."""
    total = gl.sum(got.to(gl.float32, bitcast=True), axis=0)
    return gl.sum(gl.where(gl.arange(0, SUMS, total.type.layout) == q, total, 0.0), 0)


@gluon.jit
def boundary_stages(
    mb,
    task,
    h_out,
    shared_gain,
    post_gain,
    branch_coef,
    stream_coef,
    next_gain,
    RANK: gl.constexpr,
):
    """Task ``task`` of fb1, fb2 and fb3: owned columns ``128 blk ..`` of
    row ``task // (8 / B)``, for its ``B`` blocks ``blk``
    (``attn_boundary.blocks_per_task``). Every phase runs every block of the
    task: the blocks of a row share fb2's and fb3's exchanges.

    Args:
        h_out: The rank's FP32 residual slice ``[rows, 1024]`` after the layer.
        shared_gain: FP32 gain of the shared expert's output norm, owned columns.
        post_gain: FP32 gain of the post-FFN norm, owned columns.
        branch_coef, stream_coef: FP32 residual-gate coefficients, owned columns.
        next_gain: FP32 gain of the next layer's input norm, owned columns.
    """
    B: gl.constexpr = blocks_per_task(mb.plan, "fb1")
    mb.stamp("fb1", trace.START)
    row, task, _ = schedule.row_task(mb.plan, task, TASKS // B)
    mb = mb.row(row)
    h_out = h_out + row * OWNED
    nw: gl.constexpr = gl.num_warps()
    rl: gl.constexpr = gl.BlockedLayout([1, 1], [1, 64], [1, nw], [1, 0])
    src = gl.arange(0, WORLD, gl.SliceLayout(1, rl))
    j = gl.arange(0, COLS // 2, gl.SliceLayout(0, rl))
    params = ()
    red2 = ()
    hps = ()
    for b in gl.static_range(B):
        blk = task * B + b
        c = blk * COLS + 2 * j
        params += (
            (
                blk,
                c,
                gl.load(shared_gain + c),
                gl.load(shared_gain + c + 1),
                gl.load(post_gain + c),
                gl.load(post_gain + c + 1),
                gl.load(branch_coef + c),
                gl.load(branch_coef + c + 1),
                gl.load(stream_coef + c),
                gl.load(stream_coef + c + 1),
                gl.load(next_gain + c),
                gl.load(next_gain + c + 1),
            ),
        )
        base = src[:, None] * (2 * OWNED) + c[None, :]
        red2 += (base, base + 1, base + OWNED, base + OWNED + 1)
        hps += (c, c + 1)
    got_red2 = mb.poll_many(repeated("red2", 4 * B), red2)
    got_hp = mb.poll_many(repeated("hp", 2 * B), hps)
    mb.stamp("fb1", trace.READY)
    lanes: gl.constexpr = gl.BlockedLayout([1], [64], [nw], [0])
    one = gl.arange(0, 1, lanes)
    partials = ()
    for b in gl.static_range(B):
        blk = params[b][0]
        got_s_lo = got_red2[4 * b]
        got_s_hi = got_red2[4 * b + 1]
        got_t_lo = got_red2[4 * b + 2]
        got_t_hi = got_red2[4 * b + 3]
        cs_lo = params[b][8]
        cs_hi = params[b][9]
        # AR2 and AR3 in rank order: 0, then 1, ...; each rounds once to BF16.
        s_lo = gl.zeros([COLS // 2], gl.float32, gl.SliceLayout(0, rl))
        s_hi = gl.zeros([COLS // 2], gl.float32, gl.SliceLayout(0, rl))
        t_lo = gl.zeros([COLS // 2], gl.float32, gl.SliceLayout(0, rl))
        t_hi = gl.zeros([COLS // 2], gl.float32, gl.SliceLayout(0, rl))
        for p in gl.static_range(WORLD):
            pick = src[:, None] == p
            s_lo += gl.sum(
                gl.where(pick, got_s_lo.to(gl.float32, bitcast=True), 0.0), 0
            )
            s_hi += gl.sum(
                gl.where(pick, got_s_hi.to(gl.float32, bitcast=True), 0.0), 0
            )
            t_lo += gl.sum(
                gl.where(pick, got_t_lo.to(gl.float32, bitcast=True), 0.0), 0
            )
            t_hi += gl.sum(
                gl.where(pick, got_t_hi.to(gl.float32, bitcast=True), 0.0), 0
            )
        s_lo = s_lo.to(gl.bfloat16).to(gl.float32)
        s_hi = s_hi.to(gl.bfloat16).to(gl.float32)
        t_lo = t_lo.to(gl.bfloat16).to(gl.float32)
        t_hi = t_hi.to(gl.bfloat16).to(gl.float32)
        sh_lo = cs_lo * got_hp[2 * b].to(gl.float32, bitcast=True)
        sh_hi = cs_hi * got_hp[2 * b + 1].to(gl.float32, bitcast=True)
        word = gl.where(one == 0, gl.sum(s_lo * s_lo + s_hi * s_hi, axis=0), 0.0).to(
            gl.int32, bitcast=True
        )
        for p in gl.static_range(WORLD):
            mb.put_peer("ssa", p, RANK * TASKS + blk + one, word)
        partials += ((s_lo, s_hi, t_lo, t_hi, sh_lo, sh_hi),)
    mb.stamp("fb1", trace.END)

    mb.stamp("fb2", trace.START)
    al: gl.constexpr = gl.BlockedLayout([1], [64], [nw], [0])
    (got,) = mb.poll_many(("ssa",), (gl.arange(0, WORLD * TASKS, al),))
    mb.stamp("fb2", trace.READY)
    inv_s = gl.rsqrt(
        gl.sum(got.to(gl.float32, bitcast=True), axis=0) / HIDDEN + RMS_EPS
    )
    q4 = gl.arange(0, SUMS, lanes)
    branches = ()
    for b in gl.static_range(B):
        blk = params[b][0]
        sg_lo = params[b][2]
        sg_hi = params[b][3]
        pg_lo = params[b][4]
        pg_hi = params[b][5]
        cb_lo = params[b][6]
        cb_hi = params[b][7]
        s_lo, s_hi, t_lo, t_hi, sh_lo, sh_hi = partials[b]
        q_lo = (sg_lo * (inv_s * s_lo)).to(gl.bfloat16).to(gl.float32)
        q_hi = (sg_hi * (inv_s * s_hi)).to(gl.bfloat16).to(gl.float32)
        a_lo = (t_lo + q_lo).to(gl.bfloat16).to(gl.float32)
        a_hi = (t_hi + q_hi).to(gl.bfloat16).to(gl.float32)
        ga_lo = cb_lo * (pg_lo * a_lo)
        ga_hi = cb_hi * (pg_hi * a_hi)
        sums = gl.where(
            q4 == 0,
            gl.sum(a_lo * a_lo + a_hi * a_hi, axis=0),
            gl.where(
                q4 == 1,
                gl.sum(ga_lo * ga_lo + ga_hi * ga_hi, axis=0),
                gl.where(
                    q4 == 2,
                    gl.sum(sh_lo * ga_lo + sh_hi * ga_hi, axis=0),
                    gl.sum(sh_lo * sh_lo + sh_hi * sh_hi, axis=0),
                ),
            ),
        )
        word = gl.convert_layout(sums, lanes).to(gl.int32, bitcast=True)
        for p in gl.static_range(WORLD):
            mb.put_peer("ssb", p, (RANK * TASKS + blk) * SUMS + q4, word)
        branches += ((a_lo, a_hi),)
    mb.stamp("fb2", trace.END)

    mb.stamp("fb3", trace.START)
    sl: gl.constexpr = gl.BlockedLayout([1, SUMS], [64, 1], [nw, 1], [1, 0])
    rt = gl.arange(0, WORLD * TASKS, gl.SliceLayout(1, sl))[:, None]
    qq = gl.arange(0, SUMS, gl.SliceLayout(0, sl))[None, :]
    (got,) = mb.poll_many(("ssb",), (rt * SUMS + qq,))
    mb.stamp("fb3", trace.READY)
    ss_a = _total(got, 0)
    ss_ga = _total(got, 1)
    ss_x = _total(got, 2)
    ss_sh = _total(got, 3)
    inv = gl.rsqrt(ss_a / HIDDEN + RMS_EPS)
    # The sum of h''^2 over all columns: inv^2 ss_ga + 2 inv ss_x + ss_sh.
    ss_h = gl.maximum(inv * inv * ss_ga + 2.0 * inv * ss_x + ss_sh, 0.0)
    inv2 = gl.rsqrt(ss_h / HIDDEN + RMS_EPS)
    for b in gl.static_range(B):
        blk = params[b][0]
        c = params[b][1]
        pg_lo = params[b][4]
        pg_hi = params[b][5]
        cb_lo = params[b][6]
        cb_hi = params[b][7]
        ng_lo = params[b][10]
        ng_hi = params[b][11]
        sh_lo = partials[b][4]
        sh_hi = partials[b][5]
        a_lo, a_hi = branches[b]
        # The regular path's order: the gain multiplies the normalized
        # branch, then the gate mixes it with the stream.
        hn_lo = cb_lo * (pg_lo * (inv * a_lo)) + sh_lo
        hn_hi = cb_hi * (pg_hi * (inv * a_hi)) + sh_hi
        gl.store(h_out + c, hn_lo)
        gl.store(h_out + c + 1, hn_hi)
        v_lo = ng_lo * (inv2 * hn_lo)
        v_hi = ng_hi * (inv2 * hn_hi)
        word = (
            v_lo.to(gl.bfloat16).to(gl.int16, bitcast=True).to(gl.int32) & 0xFFFF
        ) | (v_hi.to(gl.bfloat16).to(gl.int16, bitcast=True).to(gl.int32) << 16)
        for p in gl.static_range(WORLD):
            mb.store_words_peer("xnext", p, RANK * (OWNED // 2) + c // 2, word)
        mb.raise_flag_peers("nflag", RANK * TASKS + blk)
    mb.stamp("fb3", trace.END)


@gluon.jit
def xout_stage(mb, task, a_out, STAGE: gl.constexpr):
    """Task ``task`` of xout: its owner ranks' columns of a row of the next
    layer's input, from ``xnext`` into ``a_out`` (``handoff.copy_published``).

    Args:
        mb: The launch's mailbox.
        task: The task index, ``0 .. 8 * rows / owners - 1``.
        a_out: BF16 ``[rows, 8192]``, the next layer's input on this rank.
        STAGE: The stage name in the plan.
    """
    mb.stamp(STAGE, trace.START)
    handoff.copy_published(
        mb, task, a_out, "xnext", "nflag", handoff.owners_per_task(mb.plan, STAGE)
    )
    mb.stamp(STAGE, trace.END)
