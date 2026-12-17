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

"""Sandwich-norm layer boundary with output-gain FP32 RMSNorms on gfx950.

The Gluon kernel of ``rms_norm_gated_residual`` for Ergo's layer boundary: an
optional shared-expert norm and BF16 add, the branch's RMSNorm, the
precomputed-gate FP32 residual mix, and the next input's RMSNorm. It keeps the
rounding points of the portable Triton kernel
(``tokenspeed_kernel/ops/residual/_triton/rms_gated_boundary.py``) and its
summation order for every mean square, so the two agree bitwise:

* thread ``t`` of 256 (four waves) holds columns ``1024 j + 4 t + v`` and adds
  their squares in ``(j, v)`` order, as PyTorch's vectorized FP32 RMSNorm on
  ROCm does;
* each wave folds its 64 sums with shuffle-down offsets 32 to 1, then wave 2
  into wave 0 and wave 3 into wave 1, then wave 1 into wave 0.

One program normalizes one row. Every operand of the row, and every gain and
coefficient, loads before the first reduction, so a program waits for memory
once; the Triton kernel waits again before each norm's weights and the
residual. The wave sums meet through one LDS exchange per mean square.
"""

from __future__ import annotations

import torch
from tokenspeed_kernel_amd._triton import gl, gluon, triton

cdna4 = gl.amd.cdna4

__all__ = ["launch_gluon_rms_norm_gated_residual_gfx950"]

# Geometry of the reference summation order: four waves of 64 threads, each
# adding four consecutive columns of every 1024-column chunk.
_WAVES = gl.constexpr(4)
_CHUNK = gl.constexpr(1024)


@gluon.constexpr_function
def _row_layout(iters):
    """``[iters, 256, 4]``: element ``[j, t, v]`` is column ``1024 j + 4 t + v``,
    held by thread ``t``."""
    return gl.BlockedLayout([iters, 1, 4], [1, 64, 1], [1, 4, 1], [2, 1, 0])


@gluon.jit
def _ordered_mean_square(values, WIDTH: gl.constexpr):
    """Mean of ``values**2`` over a ``[ITERS, 256, 4]`` row, in the reference order.

    Masked columns hold zeros, which add exactly.
    """
    ITERS: gl.constexpr = values.shape[0]
    L: gl.constexpr = values.type.layout
    squares = values * values
    iteration = gl.arange(0, ITERS, gl.SliceLayout(1, gl.SliceLayout(2, L)))
    lane = gl.arange(0, 4, gl.SliceLayout(0, gl.SliceLayout(1, L)))
    partial = gl.zeros([256], gl.float32, gl.SliceLayout(0, gl.SliceLayout(2, L)))
    for k in gl.static_range(ITERS * 4):
        # Exactly one term survives each pass; the selects fold away, since
        # the iteration and vector indices are per-register constants, and
        # -0.0 is the exact additive identity.
        pick = (iteration[:, None, None] == k // 4) & (lane[None, None, :] == k % 4)
        term = gl.where(pick, squares, -0.0)
        partial = partial + gl.sum(gl.sum(term, axis=2), axis=0)
    # [wave, lane bit 5, ..., lane bit 0]: each sum over a size-2 lane axis is
    # one addition, so the six sums are the shuffle-down tree, offsets 32 to 1.
    partial = gl.convert_layout(partial, gl.BlockedLayout([1], [64], [_WAVES], [0]))
    tree = gl.reshape(partial, [_WAVES, 2, 2, 2, 2, 2, 2])
    for _ in gl.static_range(6):
        tree = gl.sum(tree, axis=1)
    # Every thread reads the four wave sums (one LDS exchange), then waves 2
    # and 3 fold into waves 0 and 1, and wave 1 into wave 0.
    waves = gl.convert_layout(tree, gl.BlockedLayout([_WAVES], [64], [_WAVES], [0]))
    wave = gl.arange(0, _WAVES, waves.type.layout)
    w0 = gl.sum(gl.where(wave == 0, waves, -0.0), axis=0)
    w1 = gl.sum(gl.where(wave == 1, waves, -0.0), axis=0)
    w2 = gl.sum(gl.where(wave == 2, waves, -0.0), axis=0)
    w3 = gl.sum(gl.where(wave == 3, waves, -0.0), axis=0)
    return ((w0 + w2) + (w1 + w3)) / WIDTH


@gluon.jit
def _load_row(base, offsets, WIDTH: gl.constexpr):
    """One operand's ``[ITERS, 256, 4]`` columns; zeros past ``WIDTH``."""
    if WIDTH == offsets.shape[0] * _CHUNK:
        values = cdna4.buffer_load(base, offsets)
    else:
        values = cdna4.buffer_load(base, offsets, mask=offsets < WIDTH, other=0.0)
    return values


@gluon.jit
def _store_row(values, base, offsets, WIDTH: gl.constexpr):
    if WIDTH == offsets.shape[0] * _CHUNK:
        cdna4.buffer_store(values, base, offsets)
    else:
        cdna4.buffer_store(values, base, offsets, mask=offsets < WIDTH)


@gluon.jit
def gluon_rms_norm_gated_residual_gfx950(
    stream_ptr,
    branch_ptr,
    shared_ptr,
    shared_weight_ptr,
    branch_weight_ptr,
    branch_coefficient_ptr,
    stream_coefficient_ptr,
    next_weight_ptr,
    out_stream_ptr,
    out_next_ptr,
    eps,
    WIDTH: gl.constexpr,
    ITERS: gl.constexpr,
    HAS_SHARED: gl.constexpr,
):
    """Program ``r``: row ``r`` of the boundary (see the module docstring)."""
    L: gl.constexpr = _row_layout(ITERS)
    j = gl.arange(0, ITERS, gl.SliceLayout(1, gl.SliceLayout(2, L)))
    t = gl.arange(0, 256, gl.SliceLayout(0, gl.SliceLayout(2, L)))
    v = gl.arange(0, 4, gl.SliceLayout(0, gl.SliceLayout(1, L)))
    offsets = j[:, None, None] * 1024 + t[None, :, None] * 4 + v[None, None, :]
    # Rows advance the bases in int64; offsets within a row stay int32.
    row = gl.program_id(0).to(gl.int64) * WIDTH
    # Every load issues here, before the first reduction.
    branch = _load_row(branch_ptr + row, offsets, WIDTH)
    if HAS_SHARED:
        shared = _load_row(shared_ptr + row, offsets, WIDTH)
        shared_weight = _load_row(shared_weight_ptr, offsets, WIDTH)
    branch_weight = _load_row(branch_weight_ptr, offsets, WIDTH)
    stream = _load_row(stream_ptr + row, offsets, WIDTH)
    branch_coefficient = _load_row(branch_coefficient_ptr, offsets, WIDTH)
    stream_coefficient = _load_row(stream_coefficient_ptr, offsets, WIDTH)
    next_weight = _load_row(next_weight_ptr, offsets, WIDTH)
    # An FP32 branch rounds to BF16 first; a BF16 branch passes through.
    branch = branch.to(gl.bfloat16).to(gl.float32)
    if HAS_SHARED:
        # FP32 shared rows round to BF16 first, as a BF16 all-reduce would.
        shared = shared.to(gl.bfloat16).to(gl.float32)
        rstd = gl.rsqrt(_ordered_mean_square(shared, WIDTH) + eps)
        shared = (shared_weight * (rstd * shared)).to(gl.bfloat16).to(gl.float32)
        branch = (branch + shared).to(gl.bfloat16).to(gl.float32)
    rstd = gl.rsqrt(_ordered_mean_square(branch, WIDTH) + eps)
    branch = branch_weight * (rstd * branch)
    stream = branch_coefficient * branch + stream_coefficient * stream
    _store_row(stream, out_stream_ptr + row, offsets, WIDTH)
    rstd = gl.rsqrt(_ordered_mean_square(stream, WIDTH) + eps)
    _store_row(
        (next_weight * (rstd * stream)).to(gl.bfloat16),
        out_next_ptr + row,
        offsets,
        WIDTH,
    )


def launch_gluon_rms_norm_gated_residual_gfx950(
    stream: torch.Tensor,
    branch: torch.Tensor,
    shared: torch.Tensor | None,
    shared_weight: torch.Tensor | None,
    branch_weight: torch.Tensor,
    branch_coefficient: torch.Tensor,
    stream_coefficient: torch.Tensor,
    next_weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fuse a sandwich-norm layer boundary with output-gain FP32 RMSNorms.

    In FP32, with every product and sum rounded separately::

        branch = bf16(branch)
        shared = bf16(shared)  # with shared
        branch = bf16(branch + bf16(rms_norm(shared) * shared_weight))
        new_stream = branch_coefficient * (rms_norm(branch) * branch_weight)
                     + stream_coefficient * stream
        next_input = bf16(rms_norm(new_stream) * next_weight)

    where ``rms_norm(x) = rsqrt(mean(x**2) + eps) * x``, each mean square in
    the summation order of PyTorch's vectorized FP32 RMSNorm on ROCm.

    Args:
        stream: FP32 residual stream ``[rows, width]``.
        branch: Branch output ``[rows, width]``, BF16 or FP32 (rounded to
            BF16 first).
        shared: Rows ``[rows, width]``, BF16 or FP32 (rounded to BF16 first),
            normalized and added to the branch in BF16 before its norm, or None.
        shared_weight: FP32 gain ``[width]`` of the ``shared`` norm; None
            exactly when ``shared`` is None.
        branch_weight: FP32 gain ``[width]`` of the branch norm.
        branch_coefficient: FP32 ``[width]`` weight of the normalized branch.
        stream_coefficient: FP32 ``[width]`` weight of the incoming stream.
        next_weight: FP32 gain ``[width]`` of the norm of the next input.
        eps: Term added to each mean square.

    Returns:
        ``(new_stream, next_input)``: the FP32 stream and the BF16 normalized
        rows for the next projection, both ``[rows, width]``.
    """
    if stream.ndim != 2 or stream.dtype != torch.float32:
        raise ValueError("the residual stream must be FP32 [rows, width]")
    rows, width = stream.shape
    if branch.shape != stream.shape or branch.dtype not in (
        torch.bfloat16,
        torch.float32,
    ):
        raise ValueError("the branch must be BF16 or FP32 with the stream's shape")
    if (shared is None) != (shared_weight is None):
        raise ValueError("shared rows and their norm weight come together")
    if shared is not None and (
        shared.shape != stream.shape
        or shared.dtype not in (torch.bfloat16, torch.float32)
    ):
        raise ValueError("the shared rows must be BF16 or FP32 with the stream's shape")
    for name, vector in (
        ("shared_weight", shared_weight),
        ("branch_weight", branch_weight),
        ("branch_coefficient", branch_coefficient),
        ("stream_coefficient", stream_coefficient),
        ("next_weight", next_weight),
    ):
        if vector is not None and (
            vector.shape != (width,) or vector.dtype != torch.float32
        ):
            raise ValueError(f"{name} must be an FP32 vector over the final dimension")
    stream = stream.contiguous()
    branch = branch.contiguous()
    shared = shared.contiguous() if shared is not None else None
    out_stream = torch.empty_like(stream)
    out_next = torch.empty((rows, width), dtype=torch.bfloat16, device=stream.device)
    if rows == 0:
        return out_stream, out_next
    gluon_rms_norm_gated_residual_gfx950[(rows,)](
        stream,
        branch,
        shared if shared is not None else branch,
        shared_weight if shared_weight is not None else branch_weight,
        branch_weight.contiguous(),
        branch_coefficient.contiguous(),
        stream_coefficient.contiguous(),
        next_weight.contiguous(),
        out_stream,
        out_next,
        eps,
        WIDTH=width,
        ITERS=triton.next_power_of_2(triton.cdiv(width, int(_CHUNK))),
        HAS_SHARED=shared is not None,
        num_warps=int(_WAVES),
        # Separate roundings, no FMA, as the reference composition.
        enable_fp_fusion=False,
    )
    return out_stream, out_next
