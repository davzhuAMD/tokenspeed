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

"""FP32 sigmoid router selection with the rounding of torch ops, for gfx950.

The Gluon kernel of ``sigmoid_bias_topk_fp32`` (Ergo's router after its FP32
logits GEMM). It follows the portable Triton kernel
(``tokenspeed_kernel/ops/moe/_triton/sigmoid_bias_topk_fp32.py``) step for
step, so the two agree bitwise:

* ``score = 1 / (1 + exp(-logit))`` with libdevice ``exp`` and an IEEE
  division, as ``torch.sigmoid`` computes it in FP32;
* ``topk`` passes over ``score + bias``: each takes the largest (a tie goes to
  the lower expert id), records the expert and its score, and drops it;
* the recorded scores add as an adjacent pairwise tree, the order of torch's
  ROCm row sum for eight slots, and every weight is ``score / (sum + 1e-20)``
  times the routed scaling, rounded to the weights' dtype.

One wave selects one row, every reduction stays inside the wave, and no
product or sum contracts into an FMA.
"""

from __future__ import annotations

import torch
from tokenspeed_kernel_amd._triton import gl, gluon, triton

__all__ = ["launch_gluon_sigmoid_bias_topk_fp32_gfx950"]

_WAVE = 64


@gluon.constexpr_function
def _experts_layout(block):
    """``[block]`` experts over one wave, consecutive experts in a lane."""
    return gl.BlockedLayout([max(block // _WAVE, 1)], [_WAVE], [1], [0])


@gluon.constexpr_function
def _slots_layout():
    """``[top_k]`` slots, slot ``s`` in lane ``s`` (the other lanes repeat
    them), so each lane divides one weight."""
    return gl.BlockedLayout([1], [_WAVE], [1], [0])


@gluon.jit
def gluon_sigmoid_bias_topk_fp32_gfx950(
    logits_ptr,
    bias_ptr,
    weights_ptr,
    ids_ptr,
    logits_stride,
    scaling_factor,
    EXPERTS: gl.constexpr,
    TOP_K: gl.constexpr,
    BLOCK: gl.constexpr,
):
    """Program ``r``: the ``TOP_K`` experts and weights of row ``r``."""
    row = gl.program_id(0).to(gl.int64)
    experts = gl.arange(0, BLOCK, _experts_layout(BLOCK))
    valid = experts < EXPERTS
    logits = gl.load(logits_ptr + row * logits_stride + experts, mask=valid, other=0.0)
    # torch.sigmoid's FP32 expression: IEEE division of the full-precision exp.
    scores = 1.0 / (1.0 + gl.extra.libdevice.exp(-logits))
    bias = gl.load(bias_ptr + experts, mask=valid, other=0.0)
    biased = gl.where(valid, scores + bias, float("-inf"))
    slots = gl.arange(0, TOP_K, _slots_layout())
    ids = gl.zeros([TOP_K], gl.int64, slots.type.layout)
    weights = gl.zeros([TOP_K], gl.float32, slots.type.layout)
    # Descending biased score; ties go to the lower expert id.
    for slot in gl.static_range(TOP_K):
        best = gl.max(biased, axis=0)
        expert = gl.min(gl.where(biased == best, experts, BLOCK), axis=0)
        picked = experts == expert
        # One term survives; the zeros add exactly.
        weight = gl.sum(gl.where(picked, scores, 0.0), axis=0)
        ids = gl.where(slots == slot, expert.to(gl.int64), ids)
        weights = gl.where(slots == slot, weight, weights)
        biased = gl.where(picked, float("-inf"), biased)
    # Adjacent pairwise tree; each size-2 sum is one addition.
    total = weights
    if TOP_K >= 16:
        total = gl.sum(gl.reshape(total, [8, 2]), axis=1)
    if TOP_K >= 8:
        total = gl.sum(gl.reshape(total, [4, 2]), axis=1)
    if TOP_K >= 4:
        total = gl.sum(gl.reshape(total, [2, 2]), axis=1)
    if TOP_K >= 2:
        total = gl.sum(gl.reshape(total, [1, 2]), axis=1)
    total = gl.sum(total, axis=0)
    weights = weights / (total + 1e-20) * scaling_factor
    gl.store(ids_ptr + row * TOP_K + slots, ids)
    gl.store(
        weights_ptr + row * TOP_K + slots,
        weights.to(weights_ptr.dtype.element_ty),
    )


def launch_gluon_sigmoid_bias_topk_fp32_gfx950(
    router_logits: torch.Tensor,
    correction_bias: torch.Tensor,
    topk: int,
    routed_scaling_factor: float,
    weights_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select sigmoid-scored experts from FP32 logits in one launch.

    Equals, bit for bit on ROCm, the torch composition::

        scores = router_logits.sigmoid()
        ids = (scores + correction_bias).topk(topk).indices
        weights = scores.gather(1, ids)
        weights = (weights / (weights.sum(1, keepdim=True) + 1e-20)
                   * routed_scaling_factor).to(weights_dtype)

    with the slots in descending biased score (ties to the lower id).

    Args:
        router_logits: FP32 ``[tokens, experts]`` logits with contiguous rows.
        correction_bias: FP32 ``[experts]`` bias added to the scores only
            for selection.
        topk: Experts per token, a power of two up to 16.
        routed_scaling_factor: Multiplier of the normalized weights.
        weights_dtype: Dtype the weights round to.

    Returns:
        ``(weights, ids)``: ``[tokens, topk]`` weights in ``weights_dtype``
        and int64 expert ids.
    """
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
    gluon_sigmoid_bias_topk_fp32_gfx950[(tokens,)](
        router_logits,
        correction_bias.contiguous(),
        weights,
        ids,
        router_logits.stride(0),
        routed_scaling_factor,
        EXPERTS=experts,
        TOP_K=topk,
        BLOCK=triton.next_power_of_2(experts),
        num_warps=1,
        # Each product and sum rounds separately, as the torch ops do.
        enable_fp_fusion=False,
    )
    return weights, ids
