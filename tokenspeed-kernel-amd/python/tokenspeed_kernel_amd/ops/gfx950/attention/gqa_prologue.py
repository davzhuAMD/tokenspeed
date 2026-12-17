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

"""GQA attention prologue for gfx950: per-head RMSNorm, RoPE and the K/V write.

The Gluon kernel of ``attention.gqa_prologue`` for BF16 heads (Ergo's
prologue): each query and key head is normalized when a norm is given
(``x * rsqrt(mean(x^2) + eps) * w``, rounded to BF16 before the rotation, the
``materialized_qk_norm`` contract), rotated (GPT-J or NeoX pairs over the
whole head, or no RoPE), and stored; key and value rows go to their cache
slots. It follows the
portable Triton kernel (``tokenspeed_kernel/ops/attention/prologue/triton.py``)
operation for operation, so the two agree bitwise:

* each head's mean square adds its squares in the order of a 4-wave
  reduction of the head as one row (``qk_rmsnorm``'s order): column ``c`` sits
  in lane ``c % 64`` of wave ``c // 64``, each wave reduces its lanes, and the
  waves' sums add;
* the normalized head rounds to BF16, then ``o1 = fma(x1, cos, -(x2 * sin))``
  and ``o2 = fma(x2, cos, x1 * sin)`` round once each.

One program handles ``BLOCK_T`` tokens of one head. The Triton kernel reduces
its tokens one after another; here a token's row sits in the same lanes and
waves as that one-row reduction, so the program reduces all its tokens at once
with the same order. The head loads twice: in the reduction's layout and in a
layout that keeps each rotated pair in one lane.
"""

from __future__ import annotations

import torch
from tokenspeed_kernel_amd._triton import compile_ahead, gl, gluon, triton

__all__ = [
    "GQA_PROLOGUE_HEAD_DIMS",
    "gluon_gqa_prologue_block_tokens_gfx950",
    "launch_gluon_gqa_prologue_gfx950",
]

_WAVES = gl.constexpr(4)
# Head widths whose one-row reduction holds one column a lane (as the Triton
# kernel's 4-wave row does), so the token-parallel layout keeps its order.
GQA_PROLOGUE_HEAD_DIMS = frozenset({64, 128, 256})


@gluon.constexpr_function
def _reduce_layout(head_dim):
    """``[tokens, head_dim]``: column ``c`` in lane ``c % 64`` of row wave
    ``c // 64``; the other waves and the registers hold tokens."""
    row_waves = head_dim // 64
    return gl.BlockedLayout([1, 1], [1, 64], [4 // row_waves, row_waves], [1, 0])


@gluon.constexpr_function
def _pair_layout(head_dim):
    """``[tokens, head_dim // 2, 2]``: column pairs ``(2 i, 2 i + 1)``, a pair
    (or two) in a lane, with the tokens where ``_reduce_layout`` has them, so
    a per-token value moves between the two without data movement."""
    row_waves = head_dim // 64
    return gl.BlockedLayout(
        [1, max(head_dim // 128, 1), 2],
        [1, 64, 1],
        [4 // row_waves, row_waves, 1],
        [2, 1, 0],
    )


@gluon.jit
def _inv_rms(
    src,
    stride_t,
    first,
    num_tokens,
    TL: gl.constexpr,
    BLOCK_T: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    EPS: gl.constexpr,
):
    """``rsqrt(mean(x^2) + eps)`` of each token's head at ``src``, summed in
    the one-row order (see the module docstring), as ``[BLOCK_T]`` in ``TL``."""
    RL: gl.constexpr = _reduce_layout(HEAD_DIM)
    t = first + gl.arange(0, BLOCK_T, gl.SliceLayout(1, RL)).to(gl.int64)
    c = gl.arange(0, HEAD_DIM, gl.SliceLayout(0, RL))
    x = gl.load(
        src + t[:, None] * stride_t + c[None, :],
        mask=(t < num_tokens)[:, None],
        other=0.0,
    ).to(gl.float32)
    # The token slices of the two layouts match: no data moves.
    return gl.convert_layout(gl.rsqrt(gl.sum(x * x, axis=1) / HEAD_DIM + EPS), TL)


@gluon.jit
def _head_rows(
    src,
    stride_t,
    weight_ptr,
    cos_sin_ptr,
    positions_ptr,
    cos_sin_stride,
    tokens,
    live,
    inv,
    HEAD_DIM: gl.constexpr,
    HALF_ROTARY: gl.constexpr,
    WEIGHT_OFFSET: gl.constexpr,
    HAS_NORM: gl.constexpr,
    IS_NEOX: gl.constexpr,
):
    """One head's normalized and rotated FP32 halves ``(o1, o2)``, at columns
    ``(2 i, 2 i + 1)`` (GPT-J, and without RoPE) or ``(i, i + HALF)`` (NeoX),
    in ``SliceLayout(2, _pair_layout)``; returns them with the column
    indices."""
    PL: gl.constexpr = _pair_layout(HEAD_DIM)
    HL: gl.constexpr = gl.SliceLayout(2, PL)
    HALF: gl.constexpr = HEAD_DIM // 2
    i = gl.arange(0, HALF, gl.SliceLayout(0, HL))
    rows = src + tokens[:, None] * stride_t
    ok = live[:, None]
    if IS_NEOX:
        i1 = i
        i2 = i + HALF
        x1 = gl.load(rows + i1[None, :], mask=ok, other=0.0).to(gl.float32)
        x2 = gl.load(rows + i2[None, :], mask=ok, other=0.0).to(gl.float32)
    else:
        # A pair is one 32-bit load a lane.
        pair = _pair_columns(HEAD_DIM)
        x1, x2 = gl.split(
            gl.load(rows[:, :, None] + pair[None, :, :], mask=ok[:, :, None], other=0.0)
        )
        x1 = gl.convert_layout(x1.to(gl.float32), HL)
        x2 = gl.convert_layout(x2.to(gl.float32), HL)
        i1 = 2 * i
        i2 = 2 * i + 1
    if HAS_NORM:
        w1 = gl.load(weight_ptr + i1).to(gl.float32)
        w2 = gl.load(weight_ptr + i2).to(gl.float32)
        # Adding +0.0 would turn a -0.0 weight into +0.0.
        if WEIGHT_OFFSET != 0.0:
            w1 = w1 + WEIGHT_OFFSET
            w2 = w2 + WEIGHT_OFFSET
        dtype: gl.constexpr = src.dtype.element_ty
        # The normalized head rounds to its dtype before the rotation.
        x1 = (x1 * inv[:, None] * w1[None, :]).to(dtype).to(gl.float32)
        x2 = (x2 * inv[:, None] * w2[None, :]).to(dtype).to(gl.float32)
    if HALF_ROTARY > 0:
        position = gl.load(positions_ptr + tokens, mask=live, other=0).to(gl.int64)
        trig = cos_sin_ptr + position[:, None] * cos_sin_stride + i[None, :]
        cos = gl.load(trig, mask=ok, other=0.0)
        sin = gl.load(trig + HALF_ROTARY, mask=ok, other=0.0)
        # The association the CUDA embedding.rope kernel compiles to.
        o1 = gl.fma(x1, cos, -x2 * sin)
        o2 = gl.fma(x2, cos, x1 * sin)
    else:
        o1 = x1
        o2 = x2
    return o1, o2, i1, i2


@gluon.jit
def _pair_columns(HEAD_DIM: gl.constexpr):
    """Columns ``2 i + j`` of the ``[HEAD_DIM // 2, 2]`` pairs, in the pair
    layout's column slice."""
    PL: gl.constexpr = _pair_layout(HEAD_DIM)
    i = gl.arange(0, HEAD_DIM // 2, gl.SliceLayout(1, gl.SliceLayout(0, PL)))
    j = gl.arange(0, 2, gl.SliceLayout(0, gl.SliceLayout(0, PL)))
    return 2 * i[:, None] + j[None, :]


@gluon.jit
def _store_head(dst, o1, o2, i1, i2, ok, HEAD_DIM: gl.constexpr, IS_NEOX: gl.constexpr):
    """Store ``(o1, o2)`` at columns ``(i1, i2)`` of the ``[tokens]`` rows at
    ``dst``, in ``dst``'s dtype; a GPT-J pair is one 32-bit store a lane."""
    dtype: gl.constexpr = dst.dtype.element_ty
    if IS_NEOX:
        gl.store(dst[:, None] + i1[None, :], o1.to(dtype), mask=ok[:, None])
        gl.store(dst[:, None] + i2[None, :], o2.to(dtype), mask=ok[:, None])
    else:
        PL: gl.constexpr = _pair_layout(HEAD_DIM)
        pairs = gl.convert_layout(gl.join(o1.to(dtype), o2.to(dtype)), PL)
        pair = _pair_columns(HEAD_DIM)
        gl.store(dst[:, None, None] + pair[None, :, :], pairs, mask=ok[:, None, None])


@gluon.jit(
    do_not_specialize=[
        "num_tokens",
        "num_rows",
        "k_cache_ptr",
        "v_cache_ptr",
    ],
    do_not_specialize_on_alignment=["positions_ptr", "slots_ptr"],
)
def gluon_gqa_prologue_gfx950(
    q_ptr,
    k_ptr,
    v_ptr,
    q_out_ptr,
    k_out_ptr,
    q_weight_ptr,
    k_weight_ptr,
    cos_sin_ptr,
    positions_ptr,
    k_cache_ptr,
    v_cache_ptr,
    slots_ptr,
    num_tokens,
    num_rows,
    q_stride_t,
    q_stride_h,
    k_stride_t,
    v_stride_t,
    q_out_stride_t,
    k_out_stride_t,
    cos_sin_stride,
    k_cache_stride_p,
    k_cache_stride_s,
    k_cache_stride_h,
    v_cache_stride_p,
    v_cache_stride_s,
    v_cache_stride_h,
    cache_page_size,
    NUM_Q_HEADS: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    HALF_ROTARY: gl.constexpr,
    WEIGHT_OFFSET: gl.constexpr,
    EPS: gl.constexpr,
    HAS_NORM: gl.constexpr,
    IS_NEOX: gl.constexpr,
    RETURN_K: gl.constexpr,
    BLOCK_T: gl.constexpr,
):
    """Program ``(b, h)``: tokens ``BLOCK_T b ..`` of head ``h`` (query heads,
    then key/value heads)."""
    PL: gl.constexpr = _pair_layout(HEAD_DIM)
    TL: gl.constexpr = gl.SliceLayout(1, gl.SliceLayout(2, PL))
    first = gl.program_id(0).to(gl.int64) * BLOCK_T
    tokens = first + gl.arange(0, BLOCK_T, TL).to(gl.int64)
    live = tokens < num_tokens
    head = gl.program_id(1)
    if head < NUM_Q_HEADS:
        src = q_ptr + head.to(gl.int64) * q_stride_h
        inv = 0.0
        if HAS_NORM:
            inv = _inv_rms(
                src, q_stride_t, first, num_tokens, TL, BLOCK_T, HEAD_DIM, EPS
            )
        o1, o2, i1, i2 = _head_rows(
            src,
            q_stride_t,
            q_weight_ptr,
            cos_sin_ptr,
            positions_ptr,
            cos_sin_stride,
            tokens,
            live,
            inv,
            HEAD_DIM,
            HALF_ROTARY,
            WEIGHT_OFFSET,
            HAS_NORM,
            IS_NEOX,
        )
        dst = q_out_ptr + tokens * q_out_stride_t + head * HEAD_DIM
        _store_head(dst, o1, o2, i1, i2, live, HEAD_DIM, IS_NEOX)
    else:
        kv_head = head - NUM_Q_HEADS
        # Rows past the slots (graph padding) are not written.
        write = tokens < num_rows
        slot = gl.load(slots_ptr + tokens, mask=write, other=0).to(gl.int64)
        src = k_ptr + kv_head.to(gl.int64) * HEAD_DIM
        inv = 0.0
        if HAS_NORM:
            inv = _inv_rms(
                src, k_stride_t, first, num_tokens, TL, BLOCK_T, HEAD_DIM, EPS
            )
        o1, o2, i1, i2 = _head_rows(
            src,
            k_stride_t,
            k_weight_ptr,
            cos_sin_ptr,
            positions_ptr,
            cos_sin_stride,
            tokens,
            live,
            inv,
            HEAD_DIM,
            HALF_ROTARY,
            WEIGHT_OFFSET,
            HAS_NORM,
            IS_NEOX,
        )
        if RETURN_K:
            dst = k_out_ptr + tokens * k_out_stride_t + kv_head * HEAD_DIM
            _store_head(dst, o1, o2, i1, i2, live, HEAD_DIM, IS_NEOX)
        k_rows = (
            k_cache_ptr
            + (slot // cache_page_size) * k_cache_stride_p
            + (slot % cache_page_size) * k_cache_stride_s
            + kv_head * k_cache_stride_h
        )
        _store_head(k_rows, o1, o2, i1, i2, write, HEAD_DIM, IS_NEOX)
        # Values copy into their slots unchanged, in the cache's dtype.
        pair = _pair_columns(HEAD_DIM)
        value = gl.load(
            v_ptr
            + (tokens * v_stride_t + kv_head * HEAD_DIM)[:, None, None]
            + pair[None, :, :],
            mask=write[:, None, None],
            other=0.0,
        )
        v_rows = (
            v_cache_ptr
            + (slot // cache_page_size) * v_cache_stride_p
            + (slot % cache_page_size) * v_cache_stride_s
            + kv_head * v_cache_stride_h
        )
        gl.store(
            v_rows[:, None, None] + pair[None, :, :],
            value.to(v_cache_ptr.dtype.element_ty),
            mask=write[:, None, None],
        )


# Token counts up to this run one layout tile of tokens a program (2 for a
# 128-wide head); larger ones run four tiles. On MI350X, Ergo's 9 heads of 128:
# 2 tokens a program is the fastest up to 448 tokens (2.1-3.4 us, 0.45-0.85x
# the Triton kernel), 8 from 1024 (4.8-5.4 us there, 27-34 us at 16384).
_SMALL_BATCH_TOKENS = 512


def gluon_gqa_prologue_block_tokens_gfx950(num_tokens: int, head_dim: int) -> int:
    """Tokens a program: the token slots of one layout tile (``256 // head_dim``)
    up to 512 tokens, four tiles above. Each bucket is one binary."""
    tile = 256 // head_dim
    return tile if num_tokens <= _SMALL_BATCH_TOKENS else 4 * tile


def launch_gluon_gqa_prologue_gfx950(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_out: torch.Tensor,
    k_out: torch.Tensor,
    q_weight: torch.Tensor | None,
    k_weight: torch.Tensor | None,
    weight_offset: float,
    eps: float,
    cos_sin_cache: torch.Tensor | None,
    positions: torch.Tensor | None,
    is_neox: bool,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    slots: torch.Tensor,
    num_tokens: int,
    num_q_heads: int,
    return_k: bool,
    warm_variants: bool,
) -> None:
    """Normalize, rotate and store query heads into ``q_out``, and key/value
    rows into their cache slots (and keys into ``k_out`` when ``return_k``).

    Args:
        q: Query ``[tokens, heads * head_dim]`` or ``[tokens, heads,
            head_dim]`` (BF16), rows and heads strided, each head contiguous.
        k, v: Key and value ``[tokens, kv_heads * head_dim]``, rows strided.
        q_out: Query output ``[tokens, heads * head_dim]``, rows strided.
        k_out: Key output like ``q_out`` when ``return_k``; otherwise unused.
        q_weight, k_weight: Per-head RMSNorm weights ``[head_dim]``, or None
            for no norm (both or neither).
        weight_offset: Added to each weight (1.0 for ``1 + w`` weights).
        eps: Added to each mean square.
        cos_sin_cache: ``[positions, head_dim]`` FP32 table (cosines, then
            sines), or None for no RoPE.
        positions: Token positions ``[num_tokens]`` with the table; unused
            without it.
        is_neox: Rotate NeoX halves instead of GPT-J pairs.
        k_cache, v_cache: ``[slots, kv_heads, head_dim]`` or ``[pages,
            page_size, kv_heads, head_dim]``, each row contiguous.
        slots: Destination slot of each written row; rows past its length are
            not written.
        num_tokens: Rows of ``q``/``k`` to process (up to ``slots``' length
            may be written).
        num_q_heads: Query heads to process; 0 writes only the cache.
        return_k: Also store the processed keys into ``k_out``.
        warm_variants: Also compile, without launching, this request's
            binaries for the other token buckets and the other ``return_k``,
            for startup warmup.
    """
    head_dim = k_cache.shape[-1]
    num_kv_heads = k_cache.shape[-2]
    if head_dim not in GQA_PROLOGUE_HEAD_DIMS:
        raise ValueError(f"head_dim must be one of {sorted(GQA_PROLOGUE_HEAD_DIMS)}")
    if (q_weight is None) != (k_weight is None):
        raise ValueError("query and key norm weights come together")
    if (cos_sin_cache is None) != (positions is None):
        raise ValueError("the RoPE table and the positions come together")
    if cos_sin_cache is not None and cos_sin_cache.shape[-1] != head_dim:
        raise ValueError("RoPE must rotate the whole head")
    if num_tokens == 0:
        return
    args = (
        q,
        k,
        v,
        q_out,
        k_out,
        q if q_weight is None else q_weight,
        k if k_weight is None else k_weight,
        q if cos_sin_cache is None else cos_sin_cache,
        slots if positions is None else positions,
        k_cache,
        v_cache,
        slots,
        num_tokens,
        slots.numel(),
        q.stride(0),
        q.stride(1) if q.dim() == 3 else head_dim,
        k.stride(0),
        v.stride(0),
        q_out.stride(0),
        k_out.stride(0),
        0 if cos_sin_cache is None else cos_sin_cache.stride(0),
        k_cache.stride(0),
        k_cache.stride(-3),
        k_cache.stride(-2),
        v_cache.stride(0),
        v_cache.stride(-3),
        v_cache.stride(-2),
        k_cache.shape[1] if k_cache.ndim == 4 else 1,
    )
    options = dict(
        NUM_Q_HEADS=num_q_heads,
        HEAD_DIM=head_dim,
        HALF_ROTARY=0 if cos_sin_cache is None else head_dim // 2,
        WEIGHT_OFFSET=weight_offset,
        EPS=eps,
        HAS_NORM=q_weight is not None,
        IS_NEOX=is_neox,
        RETURN_K=return_k,
        BLOCK_T=gluon_gqa_prologue_block_tokens_gfx950(num_tokens, head_dim),
        num_warps=int(_WAVES),
    )
    if warm_variants:
        buckets = {
            gluon_gqa_prologue_block_tokens_gfx950(tokens, head_dim)
            for tokens in (1, _SMALL_BATCH_TOKENS + 1)
        }
        for block_t in sorted(buckets):
            for returns_k in (False, True):
                if (block_t, returns_k) != (options["BLOCK_T"], return_k):
                    compile_ahead(
                        gluon_gqa_prologue_gfx950,
                        *args,
                        **{**options, "BLOCK_T": block_t, "RETURN_K": returns_k},
                    )
    grid = (triton.cdiv(num_tokens, options["BLOCK_T"]), num_q_heads + num_kv_heads)
    gluon_gqa_prologue_gfx950[grid](*args, **options)
