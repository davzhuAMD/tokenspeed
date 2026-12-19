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

"""The next layer's attention front at the end of the split's back launch.

When the next decoder layer launches too, the back launch computes that
layer's attention inputs from the next input it has just published, instead
of the next layer running two regular launches (the QKV GEMM
``gluon_mm_a16w16_medium_gfx950`` and the prologue
``gluon_gqa_prologue_gfx950``). The idea follows vLLM's Ergo monokernel,
whose launch ends with the next layer's front; the stages and their bits are
TokenSpeed's regular kernels'.

* qkv, 80 tasks: query, key or value head ``h`` (128 weight rows of the
  rank's ``wqkv`` shard ``[1280, 8192]``) over K slice ``s`` of 1024 (task
  ``8 h + s``).
  - A task issues its weight loads once this rank's shared-expert down
    projection has finished (each shd task raises a flag in ``shdf``). The
    20 MiB of ``wqkv`` then streams during the boundary's exchanges instead
    of slowing shd and the routed sums, and still lands long before the next
    input.
  - K slice ``s`` is owner ``s``'s columns of the next input, which the FFN
    boundary puts into every rank's ``xnext``: the task waits only for that
    owner's ``nflag`` flags of every row.
  - One MFMA chain runs over the slice's 1024 K in ascending order, the waves
    splitting the head's 128 columns: the arithmetic of one split of the
    regular QKV GEMM, whose 5-16-row decode configs split K eight ways
    (``mm.py``).
  - The FP32 partial of every row goes to ``qkvp`` as plain words. The task
    then counts its arrival at the head's counter in ``qkvc``.
* The head's last arriving task (the eighth) runs the head's steps:
  - it adds the 8 partials in split order and rounds to BF16, as the GEMM's
    last program sums them;
  - a query or key head then takes the prologue's per-head RMSNorm and RoPE
    (GPT-J pairs or NeoX halves on a sliding next layer, none on a global
    one) with the prologue's reduction layout and roundings
    (``ops/gfx950/attention/gqa_prologue.py``); the value head is copied.
  - Results go to ``q_out``, ``k_out`` and ``v_out``, which the next layer's
    ``PagedAttention.store_prepared`` writes to its cache. With ``KV`` (the
    launch writes the next layer's K/V, ``--ergo-monokernel-kv-write``) the
    key and value heads also store their rows into that layer's cache slots,
    as the prologue's store does (same values, addressing and padding rule),
    and the next layer skips ``store_prepared``.
  - Every store rounds once to its destination's dtype: BF16, or E4M3 for an
    FP8 query (``q_out``) and a unit-scale FP8 cache, from the FP32 norm and
    rotation as the prologue's store converts them (``_gqa_store_tile``; the
    value head from its BF16 GEMM output).
  - No separate task polls for the partials.
  - The counter is a running count of arrivals: every folding launch adds
    exactly 8 a head, so the eighth arrival of a launch sees the count's low
    three bits at 7. Nothing clears it between launches, and the int32 count
    may wrap.

The plan folds the front only at row counts whose regular QKV GEMM splits K
eight ways in 1024-wide slices (``layer.FRONT_FOLD_ROWS``), so q, k and v are
the regular path's bit for bit.
"""

from __future__ import annotations

from tokenspeed_kernel_amd import _extern
from tokenspeed_kernel_amd._triton import gl, gluon, triton
from tokenspeed_kernel_amd.ops.gfx950.monokernel import bf16, schedule, trace
from tokenspeed_kernel_amd.ops.gfx950.monokernel.ergo import route, shared
from tokenspeed_kernel_amd.ops.gfx950.monokernel.ergo.dims import (
    HEAD_DIM,
    HIDDEN,
    KV_HEADS,
    OWNED,
    Q_HEADS,
    RMS_EPS,
    WORLD,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import Stage

HEADS = gl.constexpr(Q_HEADS + 2 * KV_HEADS)  # 8 query, 1 key, 1 value head
QKV = gl.constexpr(HEADS * HEAD_DIM)  # 1280 columns of the rank's wqkv shard
SLICES = gl.constexpr(WORLD)  # K slices: the owners' columns, the GEMM's split
QKV_TASKS = gl.constexpr(HEADS * SLICES)  # 80
HEAD_BLOCKS = gl.constexpr(HEAD_DIM // 16)  # 16-row weight blocks a head
HALF = gl.constexpr(HEAD_DIM // 2)


def regions() -> tuple[tuple[str, int], ...]:
    """The front's regions, per row: the qkv tasks' FP32 partials as plain
    words ``[slice][column]`` (two words a pair), the heads' arrival counters
    (word 0 of pair ``h``), and the shd tasks' done flags (counters and flags
    in row 0's copy only)."""
    return (
        ("qkvp", int(SLICES) * int(QKV) // 2),
        ("qkvc", int(HEADS)),
        ("shdf", int(shared.DOWN_TASKS)),
    )


def stages(qkv_base: int) -> tuple[Stage, ...]:
    """qkv, task 0 on CTA ``qkv_base``. It polls the shd tasks' ``shdf`` flags
    (the plan's shd stage must write them) and the FFN boundary's peer regions
    ``xnext`` and ``nflag``. A head's last task reads the head's partials
    without polling: its arrival count says they are all stored."""
    return (
        Stage(
            "qkv",
            int(QKV_TASKS),
            qkv_base,
            reads=("shdf", "xnext", "nflag"),
            writes=("qkvp", "qkvc"),
        ),
    )


@gluon.jit
def _completes_head(mb, h):
    """Count this task's arrival at head ``h``'s counter: True in the task
    whose arrival is the head's eighth of this launch. Every wave of the CTA
    waits for its partial words to land first (they are write-through), as
    :meth:`Mailbox.raise_flag` does; the last task reads them past the caches
    once the add returns. So the add is relaxed: an acquire-release add would
    also write back and invalidate the XCD's L2 (``buffer_wbl2`` /
    ``buffer_inv``) in each of the 80 tasks. The CTA gets the count from one
    thread's add."""
    _extern.release_wait_vmem()
    gl.barrier()
    old = gl.atomic_add(mb._words("qkvc") + 2 * h, 1, sem="relaxed", scope="gpu")
    # The int32 count wraps after 2^31 arrivals; its low bits keep cycling.
    gl.static_assert((SLICES & (SLICES - 1)) == 0, "a power-of-two count")
    return (old & (SLICES - 1)) == SLICES - 1


@gluon.jit
def qkv_stage(
    mb,
    task,
    front_ops,
    ROPE: gl.constexpr,
    NEOX: gl.constexpr,
    KV: gl.constexpr,
    STAGE: gl.constexpr,
):
    """qkv task ``task``: head ``task // 8``'s FP32 partial over K slice
    ``task % 8``, then the head's steps in its last task (see the module
    docstring).

    Args:
        mb: The launch's mailbox.
        task: The task index, ``0 .. QKV_TASKS - 1``.
        front_ops: (the next layer's ``wqkv`` shard, BF16 ``[1280, 8192]`` in
            ``weights.bf16_tiles`` order; then :func:`_head_steps`'s).
        ROPE, NEOX, KV: :func:`_head_steps`'s.
        STAGE: The stage name in the plan.
    """
    w = front_ops[0]
    R: gl.constexpr = schedule.rows(mb.plan)
    mb.stamp(STAGE, trace.START)
    h = task // SLICES
    s = task % SLICES
    nw: gl.constexpr = gl.num_warps()
    gl.static_assert(HEAD_DIM == 16 * nw)  # the waves split a head's columns
    # Wait for this rank's shd tasks: their weights and the routed sums run
    # first, and this task's loads stream during the boundary's exchanges.
    lanes: gl.constexpr = gl.BlockedLayout([1], [64], [nw], [0])
    mb.poll_flags("shdf", gl.arange(0, shared.DOWN_TASKS, lanes))
    # No weight load may issue before every wave's poll returned.
    gl.barrier()
    # Then issue the task's 256 KiB of weight before polling the next input:
    # one chain over the slice (no K split across waves), the waves splitting
    # the head's rows.
    tiles = bf16.load_weight_tiles(
        w,
        nb0=h * HEAD_BLOCKS,
        K=HIDDEN,
        kit0=s * (OWNED // 32),
        KITS=OWNED // 32,
        SPLIT=1,
        NW=nw,
        GROUP=nw,
        GROUP_STRIDE=0,
    )
    x_smem = route.load_published_slice(mb, "xnext", "nflag", s, R)
    mb.stamp(STAGE, trace.READY)
    out = bf16.gemv(x_smem, tiles, FIRST=0, ROWS=R)  # FP32 [RP, 128]
    mb.stamp(STAGE, trace.COMPUTED)
    RP: gl.constexpr = out.shape[0]
    ol: gl.constexpr = gl.BlockedLayout([1, 2], [1, 64], [nw, 1], [1, 0])
    values = gl.convert_layout(out, ol)
    r = gl.arange(0, RP, gl.SliceLayout(1, ol))[:, None]
    c = gl.arange(0, HEAD_DIM, gl.SliceLayout(0, ol))[None, :]
    # Row r's words start at word 2 row_offset(r) (Mailbox.store_words).
    at = 2 * mb.row_offset(r) + s * QKV + h * HEAD_DIM + c
    mb.store_words(
        "qkvp", at, values.to(gl.int32, bitcast=True), mask=(r < R) & (c >= 0)
    )
    if _completes_head(mb, h):
        _head_steps(mb, h, front_ops, ROPE, NEOX, KV)
    mb.stamp(STAGE, trace.END)


@gluon.constexpr_function
def _reduce_layout(num_warps):
    """``[rows, 128]``: column ``c`` in lane ``c % 64`` of column wave
    ``c // 64``, the rows over the other waves: the prologue's reduction
    layout of a head (``gqa_prologue._reduce_layout``), with more row waves."""
    return gl.BlockedLayout([1, 1], [1, 64], [num_warps // 2, 2], [1, 0])


@gluon.constexpr_function
def _pair_layout(num_warps):
    """``[rows, 64, 2]``: a rotated pair in one lane, the rows where
    ``_reduce_layout`` has them (``gqa_prologue._pair_layout``)."""
    return gl.BlockedLayout([1, 1, 2], [1, 64, 1], [num_warps // 2, 2, 1], [2, 1, 0])


@gluon.jit
def _head_values(mb, h, R: gl.constexpr, RP: gl.constexpr):
    """Head ``h``'s BF16 QKV values ``[RP, 128]`` of every row, in
    :func:`_reduce_layout`: the 8 slices' FP32 partials added in split order
    and rounded once, as the regular GEMM's last program reduces them."""
    RL: gl.constexpr = _reduce_layout(gl.num_warps())
    t = gl.arange(0, RP, gl.SliceLayout(1, RL))
    c = gl.arange(0, HEAD_DIM, gl.SliceLayout(0, RL))
    at = (2 * mb.row_offset(t))[:, None] + h * HEAD_DIM + c[None, :]
    total = mb.load_words("qkvp", at).to(gl.float32, bitcast=True)
    for s in gl.static_range(1, SLICES):
        total = total + mb.load_words("qkvp", at + s * QKV).to(gl.float32, bitcast=True)
    return total.to(gl.bfloat16)


@gluon.constexpr_function
def _row_layout(num_warps):
    """``[rows]``: a head's rows where :func:`_pair_layout` has them."""
    return gl.SliceLayout(1, gl.SliceLayout(2, _pair_layout(num_warps)))


@gluon.jit
def _norm_rope(
    y,
    weight,
    cos_sin,
    cos_sin_stride,
    positions,
    R: gl.constexpr,
    ROPE: gl.constexpr,
    NEOX: gl.constexpr,
):
    """One head's prologue steps on its BF16 values ``y`` ``[RP, 128]``, as
    ``gluon_gqa_prologue_gfx950`` runs them: ``x * rsqrt(mean(x^2) + eps) *
    w`` with the mean square in that kernel's reduction layout, rounded to
    BF16; with ``ROPE`` the rotation ``o1 = fma(x1, cos, -x2 * sin)``, ``o2 =
    fma(x2, cos, x1 * sin)`` of GPT-J pairs (or NeoX halves with ``NEOX``).
    Returns the FP32 halves ``o1``, ``o2`` and their columns ``i1``, ``i2``
    for :func:`_store_rows`."""
    nw: gl.constexpr = gl.num_warps()
    RP: gl.constexpr = y.shape[0]
    PL: gl.constexpr = _pair_layout(nw)
    HL: gl.constexpr = gl.SliceLayout(2, PL)
    TL: gl.constexpr = gl.SliceLayout(1, HL)
    x = y.to(gl.float32)
    inv = gl.convert_layout(gl.rsqrt(gl.sum(x * x, axis=1) / HEAD_DIM + RMS_EPS), TL)
    i = gl.arange(0, HALF, gl.SliceLayout(0, HL))
    if NEOX:
        halves = gl.permute(gl.reshape(y, [RP, 2, HALF]), [0, 2, 1])
        x1, x2 = gl.split(gl.convert_layout(halves, PL))
        i1 = i
        i2 = i + HALF
    else:
        x1, x2 = gl.split(gl.convert_layout(gl.reshape(y, [RP, HALF, 2]), PL))
        i1 = 2 * i
        i2 = 2 * i + 1
    x1 = x1.to(gl.float32)
    x2 = x2.to(gl.float32)
    w1 = gl.load(weight + i1).to(gl.float32)
    w2 = gl.load(weight + i2).to(gl.float32)
    # The normalized head rounds to BF16 before the rotation.
    x1 = (x1 * inv[:, None] * w1[None, :]).to(gl.bfloat16).to(gl.float32)
    x2 = (x2 * inv[:, None] * w2[None, :]).to(gl.bfloat16).to(gl.float32)
    t = gl.arange(0, RP, TL)
    live = t < R
    ok = live[:, None]
    if ROPE:
        position = gl.load(positions + t, mask=live, other=0).to(gl.int64)
        trig = cos_sin + position[:, None] * cos_sin_stride + i[None, :]
        cos = gl.load(trig, mask=ok, other=0.0)
        sin = gl.load(trig + HALF, mask=ok, other=0.0)
        # The association the prologue (and the CUDA embedding.rope kernel)
        # compiles to.
        o1 = gl.fma(x1, cos, -x2 * sin)
        o2 = gl.fma(x2, cos, x1 * sin)
    else:
        o1 = x1
        o2 = x2
    return o1, o2, i1, i2


@gluon.jit
def _store_rows(rows, ok, o1, o2, i1, i2, NEOX: gl.constexpr):
    """Store one head's rotated FP32 halves (:func:`_norm_rope`), rounded
    once to the rows' dtype (BF16, or E4M3 at unit scale as the prologue's
    store converts them): row ``t`` at pointer ``rows[t]``
    (:func:`_row_layout`) where ``ok[t]``."""
    PL: gl.constexpr = _pair_layout(gl.num_warps())
    dt = rows.dtype.element_ty
    if NEOX:
        gl.store(rows[:, None] + i1[None, :], o1.to(dt), mask=ok[:, None])
        gl.store(rows[:, None] + i2[None, :], o2.to(dt), mask=ok[:, None])
    else:
        pairs = gl.convert_layout(gl.join(o1.to(dt), o2.to(dt)), PL)
        j = gl.arange(0, 2, gl.SliceLayout(0, gl.SliceLayout(0, PL)))
        col = (2 * gl.arange(0, HALF, gl.SliceLayout(1, gl.SliceLayout(0, PL))))[
            :, None
        ] + j[None, :]
        gl.store(rows[:, None, None] + col[None, :, :], pairs, mask=ok[:, None, None])


@gluon.jit
def _norm_rope_store(
    y,
    weight,
    cos_sin,
    cos_sin_stride,
    positions,
    dst,
    dst_stride,
    R: gl.constexpr,
    ROPE: gl.constexpr,
    NEOX: gl.constexpr,
):
    """:func:`_norm_rope`, stored to ``dst + row * dst_stride`` in ``dst``'s
    dtype (:func:`_store_rows`)."""
    RP: gl.constexpr = y.shape[0]
    o1, o2, i1, i2 = _norm_rope(
        y, weight, cos_sin, cos_sin_stride, positions, R, ROPE, NEOX
    )
    t = gl.arange(0, RP, _row_layout(gl.num_warps()))
    _store_rows(dst + t.to(gl.int64) * dst_stride, t < R, o1, o2, i1, i2, NEOX)


@gluon.jit
def _cache_rows(cache, slots, page_size, stride_p, stride_s, t, R: gl.constexpr):
    """Pointers to row ``t``'s slot of a ``[slots, 1, 128]`` or ``[pages,
    page_size, 1, 128]`` cache (this rank's one KV head), addressed as the
    prologue's store addresses them, in 64-bit offsets. ``slots`` holds the
    launch's ``R`` rows (graph padding rows land in the dummy slot 0)."""
    slot = gl.load(slots + t, mask=t < R, other=0).to(gl.int64)
    return cache + (slot // page_size) * stride_p + (slot % page_size) * stride_s


@gluon.jit
def _head_steps(
    mb, h, front_ops, ROPE: gl.constexpr, NEOX: gl.constexpr, KV: gl.constexpr
):
    """Head ``h`` (query heads 0-7, the key head 8, the value head 9) of every
    row from its 8 partials (see the module docstring); run by the head's
    last qkv task.

    Args:
        mb: The launch's mailbox.
        h: The head, ``0 .. HEADS - 1``.
        front_ops: (the next layer's ``wqkv`` tiles, q-norm gain, k-norm gain,
            FP32 RoPE table ``[positions, 128]`` (cosines, then sines),
            its row stride, the rows' positions, ``q_out`` ``[rows, 1024]``
            in the query dtype the next layer's attention reads (BF16, or
            E4M3 with ``KV``), ``k_out`` and ``v_out`` BF16 ``[rows, 128]``;
            then the next layer's cache: its ``k_cache`` and ``v_cache`` of
            this rank's KV head (BF16, or unit-scale E4M3), the rows' write
            ``slots``, the page size
            (1 for ``[slots, 1, 128]``) and each cache's page and slot
            strides in elements).
        ROPE: The next layer rotates (a sliding layer); without it the table
            and positions are not read.
        NEOX: Rotate NeoX halves instead of GPT-J pairs.
        KV: Also write the key and value rows into the cache slots; without
            it the cache operands are not read.
    """
    R: gl.constexpr = schedule.rows(mb.plan)
    RP: gl.constexpr = triton.next_power_of_2(R)
    (
        _,
        q_norm,
        k_norm,
        cos_sin,
        cos_sin_stride,
        positions,
        q_out,
        k_out,
        v_out,
        k_cache,
        v_cache,
        slots,
        page_size,
        k_stride_p,
        k_stride_s,
        v_stride_p,
        v_stride_s,
    ) = front_ops
    y = _head_values(mb, h, R, RP)
    if h < Q_HEADS:
        _norm_rope_store(
            y,
            q_norm,
            cos_sin,
            cos_sin_stride,
            positions,
            q_out + h * HEAD_DIM,
            Q_HEADS * HEAD_DIM,
            R,
            ROPE,
            NEOX,
        )
    elif h == Q_HEADS:
        # Each branch names its own rows (tk, tv): a name assigned in both
        # branches of a runtime if must keep one type (layout) across them.
        o1, o2, i1, i2 = _norm_rope(
            y, k_norm, cos_sin, cos_sin_stride, positions, R, ROPE, NEOX
        )
        tk = gl.arange(0, RP, _row_layout(gl.num_warps()))
        _store_rows(k_out + tk.to(gl.int64) * HEAD_DIM, tk < R, o1, o2, i1, i2, NEOX)
        if KV:
            k_rows = _cache_rows(
                k_cache, slots, page_size, k_stride_p, k_stride_s, tk, R
            )
            _store_rows(k_rows, tk < R, o1, o2, i1, i2, NEOX)
    else:
        # The value head: the GEMM's BF16 output, unchanged (converted once
        # into an FP8 cache, as the prologue's store converts the value rows).
        RL: gl.constexpr = _reduce_layout(gl.num_warps())
        tv = gl.arange(0, RP, gl.SliceLayout(1, RL))
        c = gl.arange(0, HEAD_DIM, gl.SliceLayout(0, RL))
        gl.store(
            v_out + tv.to(gl.int64)[:, None] * HEAD_DIM + c[None, :],
            y,
            mask=(tv < R)[:, None],
        )
        if KV:
            v_rows = _cache_rows(
                v_cache, slots, page_size, v_stride_p, v_stride_s, tv, R
            )
            gl.store(
                v_rows[:, None] + c[None, :],
                y.to(v_cache.dtype.element_ty),
                mask=(tv < R)[:, None],
            )


__all__ = [
    "HEADS",
    "QKV",
    "QKV_TASKS",
    "SLICES",
    "qkv_stage",
    "regions",
    "stages",
]
