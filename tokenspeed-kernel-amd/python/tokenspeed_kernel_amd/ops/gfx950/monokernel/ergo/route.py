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
"""Expert routing of one Ergo rank: the router GEMV and the top-8.

Every rank routes every row by itself. The router weight is replicated, as
in the regular path: BF16 ``[256, 8192]``, 4 MiB. Each rank holds the whole
BF16 MoE input, the FFN input norm's output, in ``xin``: the attention
boundary (``attn_boundary.bnd2``) puts each rank's 1024 owned columns there
as plain words and raises one ``xflag`` flag per task.

* router, 128 tasks: experts ``16 b ..`` over K slice ``s`` of 1024 (task
  ``s * 16 + b``). K slice ``s`` is rank ``s``'s owned columns: the task
  waits for that rank's 8 ``xflag`` flags of every row, then reads the
  words. One GEMV of the launch's rows splits the slice over the waves and
  adds the waves' chains at the end. The tasks publish FP32 partial logits
  in ``lg``, ``[slice][expert]``.
* topk, one task a row, matching the regular path's
  ``sigmoid_bias_topk_fp32`` on these logits:
  - The logits are the 8 slices' partials, added in slice order.
  - ``score = 1 / (1 + exp(-logit))``: libdevice ``exp``, which keeps its
    bits with FP fusion on, and an exact division.
  - It picks the 8 experts with the largest ``score + bias``; a tie goes to
    the lower expert id.
  - Each weight is the chosen score divided by the adjacent-pairwise sum of
    the 8 plus 1e-20, times the routed scaling. It rounds to BF16, as the
    regular path's weights do (``x``'s dtype).
  - It publishes ``route``: the 8 expert ids, then the 8 weights as FP32
    bits.

The logits are FP32 sums in another order than the regular decode GEMM's
split-K, so a near tie can resolve differently.
"""

from __future__ import annotations

from tokenspeed_kernel_amd._triton import gl, gluon
from tokenspeed_kernel_amd.ops.gfx950.monokernel import bf16, schedule, trace
from tokenspeed_kernel_amd.ops.gfx950.monokernel.ergo.attn_boundary import (
    TASKS as XIN_TASKS,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.ergo.dims import (
    EXPERTS,
    HIDDEN,
    OWNED,
    TOP_K,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import Stage

ROUTER_SLICES = gl.constexpr(8)
SLICE_K = gl.constexpr(HIDDEN // ROUTER_SLICES)  # 1024
ROUTER_BLOCKS = gl.constexpr(EXPERTS // 16)  # 16 experts a task
ROUTER_TASKS = gl.constexpr(ROUTER_SLICES * ROUTER_BLOCKS)  # 128
WEIGHT_EPS = gl.constexpr(1e-20)  # sigmoid_bias_topk_fp32's denominator term


def regions() -> tuple[tuple[str, int], ...]:
    """The regions that the route stages fill, per row."""
    return (
        (
            "lg",
            int(ROUTER_SLICES) * int(EXPERTS),
        ),  # FP32 partial logits [slice][expert]
        ("route", 2 * int(TOP_K)),  # int32 expert ids, then FP32 weights
    )


def stages(router_base: int, topk_base: int, rows: int) -> tuple[Stage, ...]:
    """Router and topk of ``rows`` token rows. Router reads ``xin`` and
    ``xflag``, the attention boundary's peer regions (``attn_boundary``)."""
    return (
        Stage(
            "router",
            int(ROUTER_TASKS),
            router_base,
            reads=("xin", "xflag"),
            writes=("lg",),
        ),
        Stage("topk", rows, topk_base, reads=("lg",), writes=("route",)),
    )


@gluon.jit
def load_published_slice(
    mb, WORDS: gl.constexpr, FLAGS: gl.constexpr, s, R: gl.constexpr
):
    """Rows ``0 .. R - 1`` of values ``1024 s .. 1024 s + 1023`` (rank
    ``s``'s owned columns) of whole BF16 rows that every owner publishes as
    plain words in ``WORDS`` with a flag a boundary task in ``FLAGS``
    (``[rank][task]``: the attention boundary's ``xin`` / ``xflag``, the FFN
    boundary's ``xnext`` / ``nflag``), into LDS for ``bf16.gemv``.

    It first waits for the ``XIN_TASKS`` flags that rank ``s``'s boundary
    tasks raise for every row, then reads the plain words
    (``bf16.load_local_word_rows``).
    """
    gl.static_assert(SLICE_K == OWNED)  # K slice s is rank s's owned columns
    lanes: gl.constexpr = gl.BlockedLayout([1], [64], [gl.num_warps()], [0])
    n = gl.arange(0, 64 * gl.num_warps(), lanes)
    gl.static_assert(R * XIN_TASKS <= 64 * gl.num_warps())
    flag = (
        mb.row_offset(gl.minimum(n // XIN_TASKS, R - 1)) + s * XIN_TASKS + n % XIN_TASKS
    )
    mb.poll_flags(FLAGS, flag)
    gl.barrier()
    return bf16.load_local_word_rows(mb, WORDS, s * SLICE_K, SLICE_K, R)


@gluon.jit
def load_xin_slice(mb, s, R: gl.constexpr):
    """Rows ``0 .. R - 1`` of FFN-input values ``1024 s .. 1024 s + 1023``
    from ``xin`` (:func:`load_published_slice` of the attention boundary's
    regions)."""
    return load_published_slice(mb, "xin", "xflag", s, R)


@gluon.jit
def router_stage(mb, task, w, STAGE: gl.constexpr):
    """Router task ``task``: partial logits of 16 experts over one K slice.

    Args:
        mb: The launch's mailbox, with the attention boundary's ``xin`` and
            ``xflag`` peer regions.
        task: The task index, ``0 .. ROUTER_TASKS - 1``.
        w: The router weight, BF16 ``[256, 8192]`` in ``weights.bf16_tiles``
            order.
        STAGE: The stage name in the plan.
    """
    R: gl.constexpr = schedule.rows(mb.plan)
    mb.stamp(STAGE, trace.START)
    s = task // ROUTER_BLOCKS
    b = task % ROUTER_BLOCKS
    tiles = bf16.load_weight_tiles(
        w,
        nb0=b,
        K=HIDDEN,
        kit0=s * (SLICE_K // 32),
        KITS=SLICE_K // 32,
        SPLIT=gl.num_warps(),
        NW=1,
        GROUP=1,
        GROUP_STRIDE=0,
    )
    x_smem = load_xin_slice(mb, s, R)
    mb.stamp(STAGE, trace.READY)
    out = bf16.gemv(x_smem, tiles, FIRST=0, ROWS=R)  # FP32 [RP, 16]
    mb.stamp(STAGE, trace.COMPUTED)
    RP: gl.constexpr = out.shape[0]
    ol: gl.constexpr = gl.BlockedLayout([1, 1], [4, 16], [gl.num_warps(), 1], [1, 0])
    logits = gl.convert_layout(out, ol)
    r = gl.arange(0, RP, gl.SliceLayout(1, ol))[:, None]
    e = gl.arange(0, 16, gl.SliceLayout(0, ol))[None, :]
    at = s * EXPERTS + b * 16 + e
    mb.put(
        "lg",
        mb.row_offset(r) + at,
        logits.to(gl.int32, bitcast=True),
        mask=(r < R) & (e >= 0),
    )
    mb.stamp(STAGE, trace.END)


@gluon.jit
def topk_stage(mb, task, bias, scaling, STAGE: gl.constexpr):
    """The top-8 of row ``task``.

    Args:
        mb: The launch's mailbox.
        task: The row.
        bias: The selection bias, FP32 ``[256]``.
        scaling: The routed scaling factor (FP32 scalar).
        STAGE: The stage name in the plan.
    """
    mb.stamp(STAGE, trace.START)
    mb = mb.row(task)
    nw: gl.constexpr = gl.num_warps()
    ll: gl.constexpr = gl.BlockedLayout([ROUTER_SLICES, 1], [1, 64], [1, nw], [0, 1])
    src = gl.arange(0, ROUTER_SLICES, gl.SliceLayout(1, ll))
    e = gl.arange(0, EXPERTS, gl.SliceLayout(0, ll))
    # Every wave holds all 256 experts (4 a lane), so each pass below
    # reduces within a wave.
    wl: gl.constexpr = gl.BlockedLayout([EXPERTS // 64], [64], [nw], [0])
    ew = gl.arange(0, EXPERTS, wl)
    bias_w = gl.load(bias + ew)  # before the poll, not after it
    (got,) = mb.poll_many(("lg",), (src[:, None] * EXPERTS + e[None, :],))
    mb.stamp(STAGE, trace.READY)
    parts = got.to(gl.float32, bitcast=True)
    # Slice order: ((p0 + p1) + p2) + ... (each column has one non-zero term
    # per pass, so the sums below are exact).
    logit = gl.zeros([EXPERTS], gl.float32, gl.SliceLayout(0, ll))
    for p in gl.static_range(ROUTER_SLICES):
        logit = logit + gl.sum(gl.where(src[:, None] == p, parts, 0.0), axis=0)
    logit = gl.convert_layout(logit, wl)
    score = gl.div_rn(1.0, 1.0 + gl.extra.libdevice.exp(-logit))
    choice = score + bias_w
    ids = ()
    picks = ()
    for k in gl.static_range(TOP_K):
        best = gl.max(choice, axis=0)
        expert = gl.min(gl.where(choice == best, ew, EXPERTS), axis=0)
        mine = ew == expert
        ids += (expert,)
        picks += (gl.sum(gl.where(mine, score, 0.0), axis=0),)
        choice = gl.where(mine, float("-inf"), choice)
    # The regular kernel's adjacent pairwise tree of the 8 picks.
    total = ((picks[0] + picks[1]) + (picks[2] + picks[3])) + (
        (picks[4] + picks[5]) + (picks[6] + picks[7])
    )
    denominator = total + WEIGHT_EPS
    ol: gl.constexpr = gl.BlockedLayout([1], [64], [nw], [0])
    slot = gl.arange(0, 2 * TOP_K, ol)
    payload = gl.zeros([2 * TOP_K], gl.int32, ol)
    for k in gl.static_range(TOP_K):
        weight = (
            (gl.div_rn(picks[k], denominator) * scaling).to(gl.bfloat16).to(gl.float32)
        )
        payload = gl.where(slot == k, ids[k], payload)
        payload = gl.where(
            slot == TOP_K + k, weight.to(gl.int32, bitcast=True), payload
        )
    mb.stamp(STAGE, trace.COMPUTED)
    mb.put("route", slot, payload)
    mb.stamp(STAGE, trace.END)


__all__ = [
    "ROUTER_TASKS",
    "load_published_slice",
    "load_xin_slice",
    "regions",
    "router_stage",
    "stages",
    "topk_stage",
]
