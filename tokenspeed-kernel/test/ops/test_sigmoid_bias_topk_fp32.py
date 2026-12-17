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

import pytest
import torch
from tokenspeed_kernel.ops.moe import sigmoid_bias_topk_fp32
from tokenspeed_kernel.ops.moe._triton.sigmoid_bias_topk_fp32 import (
    _sigmoid_bias_topk_fp32_kernel,
)
from tokenspeed_kernel.selection import select_kernel
from tokenspeed_kernel.signature import dense_format_signature
from utils import assert_no_triton_compile

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="the router kernel needs a GPU"
)

SCALE = 2.8284271247461903


def _torch_router(logits, bias, topk, dtype):
    """The torch ops the fused router replaces, as Ergo ran them."""
    scores = logits.sigmoid()
    ids = (scores + bias).topk(topk, sorted=False).indices
    weights = scores.gather(1, ids)
    weights = (weights / (weights.sum(1, keepdim=True) + 1e-20) * SCALE).to(dtype)
    return weights, ids


def _logits(tokens, experts, seed):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    logits = torch.randn(tokens, experts, device="cuda", generator=generator) * 6
    # Saturated sigmoids tie unless the bias separates them.
    logits[:, :4] = 40.0
    bias = torch.randn(experts, device="cuda", generator=generator) * 0.05
    bias[:2] = 0.0
    return logits, bias


def _router(solution):
    """The public entry point (None), or one solution's registered kernel."""
    if solution is None:
        return sigmoid_bias_topk_fp32
    return select_kernel(
        "moe",
        "sigmoid_bias_topk_fp32",
        dense_format_signature(("router_logits",), (torch.float32,)),
        solution=solution,
    )


# The public entry point selects a platform's fastest kernel (Gluon on
# gfx950); the portable Triton kernel is tested on every platform as well.
@pytest.mark.parametrize("solution", [None, "triton"])
@pytest.mark.parametrize("tokens", [0, 1, 7, 28, 56, 112, 224, 300, 448])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_matches_torch_router(solution, tokens, dtype):
    logits, bias = _logits(tokens, 256, seed=tokens)
    weights, ids = _router(solution)(logits, bias, 8, SCALE, dtype)
    want_weights, want_ids = _torch_router(logits, bias, 8, dtype)
    assert ids.dtype == torch.int64 and weights.dtype == dtype
    if torch.version.hip is not None:
        # ROCm's topk returns these slots in descending order, as the kernel does.
        torch.testing.assert_close(ids, want_ids, atol=0, rtol=0)
        torch.testing.assert_close(weights, want_weights, atol=0, rtol=0)
    else:
        # Elsewhere topk(sorted=False) leaves the slot order unspecified.
        order, want_order = ids.argsort(1), want_ids.argsort(1)
        torch.testing.assert_close(
            ids.gather(1, order), want_ids.gather(1, want_order), atol=0, rtol=0
        )
        torch.testing.assert_close(
            weights.gather(1, order).float(),
            want_weights.gather(1, want_order).float(),
            atol=0,
            # Another slot order sums the weights in another FP32 order.
            rtol=2**-7 if dtype == torch.bfloat16 else 1e-6,
        )


@pytest.mark.parametrize("solution", [None, "triton"])
def test_ties_select_lower_ids_first(solution):
    logits = torch.zeros(2, 64, device="cuda")
    logits[1, 10:30] = 1.0
    weights, ids = _router(solution)(
        logits, torch.zeros(64, device="cuda"), 8, SCALE, torch.float32
    )
    assert ids.tolist() == [list(range(8)), list(range(10, 18))]
    torch.testing.assert_close(
        weights, torch.full((2, 8), SCALE / 8, device="cuda"), atol=1e-6, rtol=0
    )


def test_token_count_does_not_recompile():
    router = _router("triton")
    logits, bias = _logits(1, 256, seed=0)
    router(logits, bias, 8, SCALE, torch.bfloat16)
    with assert_no_triton_compile(_sigmoid_bias_topk_fp32_kernel):
        for tokens in (2, 7, 16, 28, 56, 72, 112, 224, 448):
            logits, bias = _logits(tokens, 256, seed=tokens)
            router(logits, bias, 8, SCALE, torch.bfloat16)
