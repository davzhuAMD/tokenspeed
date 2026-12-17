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

"""Triton layer boundary with output-gain RMSNorms and a precomputed gate.

Each row's mean square adds the squares in the order of PyTorch's vectorized
FP32 RMSNorm on ROCm: 256 threads each add, in turn, the four values of every
256th 4-value vector, then a 64-lane shuffle-down tree and a halving tree over
the four waves combine the per-thread sums. ROCm ``F.rms_norm`` rows therefore
match bitwise; other platforms get the same fixed order.
"""

from __future__ import annotations

import torch
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import dense_tensor_format, format_signature

# Thread and wave geometry of the reference summation order (see module docstring).
_THREADS = 256
_WAVE = 64
_VECTOR = 4


@triton.jit
def _ordered_mean_square(values, width: tl.constexpr, ITERS: tl.constexpr):
    """Mean of ``values**2`` for one ``[ITERS, 256, 4]`` row in the reference order.

    Element ``[j, t, v]`` is column ``1024 * j + 4 * t + v``; masked columns
    hold zeros, which add exactly.
    """
    squares = values * values
    iteration = tl.arange(0, ITERS)[:, None, None]
    lane = tl.arange(0, 4)[None, None, :]
    partial = tl.zeros([256], tl.float32)
    for k in tl.static_range(ITERS * 4):
        # Exactly one term survives; -0.0 is the exact additive identity.
        term = tl.where((iteration == k // 4) & (lane == k % 4), squares, -0.0)
        partial = partial + tl.sum(tl.sum(term, axis=2), axis=0)
    # Each size-2 sum is one addition: shuffle-down offsets 32 to 1 per wave.
    partial = tl.sum(tl.reshape(partial, [4, 2, 32]), axis=1)
    partial = tl.sum(tl.reshape(partial, [4, 2, 16]), axis=1)
    partial = tl.sum(tl.reshape(partial, [4, 2, 8]), axis=1)
    partial = tl.sum(tl.reshape(partial, [4, 2, 4]), axis=1)
    partial = tl.sum(tl.reshape(partial, [4, 2, 2]), axis=1)
    partial = tl.reshape(tl.sum(tl.reshape(partial, [4, 2, 1]), axis=1), [4])
    # Waves 2 and 3 fold into waves 0 and 1, then wave 1 into wave 0.
    partial = tl.sum(tl.reshape(partial, [2, 2]), axis=0)
    return tl.sum(partial, axis=0) / width


@triton.jit
def _rms_norm_gated_residual_kernel(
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
    width: tl.constexpr,
    ITERS: tl.constexpr,
    HAS_SHARED: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64) * width
    offsets = (
        tl.arange(0, ITERS)[:, None, None] * 1024
        + tl.arange(0, 256)[None, :, None] * 4
        + tl.arange(0, 4)[None, None, :]
    )
    mask = offsets < width
    # An FP32 branch rounds to BF16 first; a BF16 branch passes through.
    branch = (
        tl.load(branch_ptr + row + offsets, mask=mask, other=0.0)
        .to(tl.bfloat16)
        .to(tl.float32)
    )
    if HAS_SHARED:
        # FP32 shared rows round to BF16 first, as a BF16 all-reduce would.
        shared = (
            tl.load(shared_ptr + row + offsets, mask=mask, other=0.0)
            .to(tl.bfloat16)
            .to(tl.float32)
        )
        rstd = tl.rsqrt(_ordered_mean_square(shared, width, ITERS) + eps)
        weight = tl.load(shared_weight_ptr + offsets, mask=mask, other=0.0)
        shared = (weight * (rstd * shared)).to(tl.bfloat16).to(tl.float32)
        branch = (branch + shared).to(tl.bfloat16).to(tl.float32)
    rstd = tl.rsqrt(_ordered_mean_square(branch, width, ITERS) + eps)
    weight = tl.load(branch_weight_ptr + offsets, mask=mask, other=0.0)
    branch = weight * (rstd * branch)
    stream = tl.load(stream_ptr + row + offsets, mask=mask, other=0.0)
    branch_coefficient = tl.load(branch_coefficient_ptr + offsets, mask=mask, other=0.0)
    stream_coefficient = tl.load(stream_coefficient_ptr + offsets, mask=mask, other=0.0)
    stream = branch_coefficient * branch + stream_coefficient * stream
    tl.store(out_stream_ptr + row + offsets, stream, mask=mask)
    rstd = tl.rsqrt(_ordered_mean_square(stream, width, ITERS) + eps)
    weight = tl.load(next_weight_ptr + offsets, mask=mask, other=0.0)
    tl.store(
        out_next_ptr + row + offsets,
        (weight * (rstd * stream)).to(tl.bfloat16),
        mask=mask,
    )


@register_kernel(
    "residual",
    "rms_norm_gated_residual",
    name="triton_rms_norm_gated_residual",
    solution="triton",
    signatures=frozenset(
        format_signature(
            stream=dense_tensor_format(torch.float32),
            branch=dense_tensor_format(branch_dtype),
        )
        for branch_dtype in (torch.bfloat16, torch.float32)
    ),
    priority=Priority.PORTABLE,
)
def triton_rms_norm_gated_residual(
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
    """Triton kernel of :func:`tokenspeed_kernel.ops.residual.rms_norm_gated_residual`."""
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
    _rms_norm_gated_residual_kernel[(rows,)](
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
        width=width,
        ITERS=triton.next_power_of_2(triton.cdiv(width, _THREADS * _VECTOR)),
        HAS_SHARED=shared is not None,
        # The four waves of the reference order; separate roundings, no FMA.
        num_warps=_THREADS // _WAVE,
        enable_fp_fusion=False,
    )
    return out_stream, out_next


__all__ = ["triton_rms_norm_gated_residual"]
