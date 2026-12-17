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

"""One-launch FP32 sigmoid router selection with the rounding of torch ops."""

from __future__ import annotations

import torch
from tokenspeed_kernel._triton import libdevice, tl, triton
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import format_signatures


@triton.jit
def _sigmoid_bias_topk_fp32_kernel(
    logits_ptr,
    bias_ptr,
    weights_ptr,
    ids_ptr,
    logits_stride,
    scaling_factor,
    EXPERTS: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    experts = tl.arange(0, BLOCK)
    valid = experts < EXPERTS
    logits = tl.load(logits_ptr + row * logits_stride + experts, mask=valid, other=0.0)
    # torch.sigmoid's FP32 expression: IEEE division of the full-precision exp.
    scores = 1.0 / (1.0 + libdevice.exp(-logits))
    bias = tl.load(bias_ptr + experts, mask=valid, other=0.0)
    biased = tl.where(valid, scores + bias, float("-inf"))
    slots = tl.arange(0, TOP_K)
    ids = tl.zeros([TOP_K], tl.int64)
    weights = tl.zeros([TOP_K], tl.float32)
    # Descending biased score; ties go to the lower expert id.
    for slot in tl.static_range(TOP_K):
        best = tl.max(biased, axis=0)
        expert = tl.min(tl.where(biased == best, experts, BLOCK), axis=0)
        picked = experts == expert
        weight = tl.sum(tl.where(picked, scores, 0.0), axis=0)
        ids = tl.where(slots == slot, expert.to(tl.int64), ids)
        weights = tl.where(slots == slot, weight, weights)
        biased = tl.where(picked, float("-inf"), biased)
    # Adjacent pairwise tree; each size-2 sum is one addition.
    total = weights
    if TOP_K >= 16:
        total = tl.sum(tl.reshape(total, [8, 2]), axis=1)
    if TOP_K >= 8:
        total = tl.sum(tl.reshape(total, [4, 2]), axis=1)
    if TOP_K >= 4:
        total = tl.sum(tl.reshape(total, [2, 2]), axis=1)
    if TOP_K >= 2:
        total = tl.sum(tl.reshape(total, [1, 2]), axis=1)
    total = tl.sum(total, axis=0)
    weights = weights / (total + 1e-20) * scaling_factor
    tl.store(ids_ptr + row * TOP_K + slots, ids)
    tl.store(
        weights_ptr + row * TOP_K + slots,
        weights.to(weights_ptr.dtype.element_ty),
    )


@register_kernel(
    "moe",
    "sigmoid_bias_topk_fp32",
    name="triton_sigmoid_bias_topk_fp32",
    solution="triton",
    signatures=format_signatures("router_logits", "dense", {torch.float32}),
    priority=Priority.PORTABLE,
)
def triton_sigmoid_bias_topk_fp32(
    router_logits: torch.Tensor,
    correction_bias: torch.Tensor,
    topk: int,
    routed_scaling_factor: float,
    weights_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Triton kernel of :func:`tokenspeed_kernel.ops.moe.sigmoid_bias_topk_fp32`."""
    if router_logits.ndim != 2 or router_logits.dtype != torch.float32:
        raise ValueError("router logits must be FP32 [tokens, experts]")
    tokens, experts = router_logits.shape
    if correction_bias.shape != (experts,) or correction_bias.dtype != torch.float32:
        raise ValueError("the correction bias must be an FP32 [experts] vector")
    if topk not in (1, 2, 4, 8, 16) or topk > experts:
        raise ValueError("topk must be a power of two up to 16 and at most experts")
    if router_logits.stride(1) != 1:
        raise ValueError("router logits rows must be contiguous")
    weights = torch.empty(
        (tokens, topk), dtype=weights_dtype, device=router_logits.device
    )
    ids = torch.empty((tokens, topk), dtype=torch.int64, device=router_logits.device)
    if tokens == 0:
        return weights, ids
    block = triton.next_power_of_2(experts)
    _sigmoid_bias_topk_fp32_kernel[(tokens,)](
        router_logits,
        correction_bias.contiguous(),
        weights,
        ids,
        router_logits.stride(0),
        routed_scaling_factor,
        EXPERTS=experts,
        TOP_K=topk,
        BLOCK=block,
        num_warps=max(1, min(4, block // 256)),
        # Each product and sum rounds separately, as the torch ops do.
        enable_fp_fusion=False,
    )
    return weights, ids


__all__ = ["triton_sigmoid_bias_topk_fp32"]
