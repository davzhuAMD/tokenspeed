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

"""GFX950 Gluon FP32 sigmoid router selection (``sigmoid_bias_topk_fp32``).

The public entry point takes the Gluon kernel here, so these tests also run
the portable Triton kernel explicitly, to keep it covered on gfx950."""

import pytest
import torch
from utils import assert_no_triton_compile, is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

from tokenspeed_kernel.ops.moe import sigmoid_bias_topk_fp32  # noqa: E402
from tokenspeed_kernel.ops.moe._triton.sigmoid_bias_topk_fp32 import (  # noqa: E402
    _sigmoid_bias_topk_fp32_kernel,
)
from tokenspeed_kernel.selection import select_kernel  # noqa: E402
from tokenspeed_kernel.signature import dense_format_signature  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.moe.sigmoid_bias_topk_fp32 import (  # noqa: E402
    gluon_sigmoid_bias_topk_fp32_gfx950,
    launch_gluon_sigmoid_bias_topk_fp32_gfx950,
)

# Ergo's routed scaling factor, 2 * sqrt(2).
SCALE = 2.8284271247461903
# Decode rows of 1 to 64 requests of seven tokens, and a count off the grid.
TOKENS = [0, 1, 7, 28, 56, 112, 224, 300, 448]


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


def _triton():
    return select_kernel(
        "moe",
        "sigmoid_bias_topk_fp32",
        dense_format_signature(("router_logits",), (torch.float32,)),
        solution="triton",
    )


def test_selects_gluon_router():
    kernel = select_kernel(
        "moe",
        "sigmoid_bias_topk_fp32",
        dense_format_signature(("router_logits",), (torch.float32,)),
    )
    assert kernel.name == "gluon_sigmoid_bias_topk_fp32_gfx950"


@pytest.mark.parametrize("tokens", TOKENS)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_matches_triton_and_torch_bitwise(tokens, dtype):
    logits, bias = _logits(tokens, 256, seed=tokens)
    weights, ids = sigmoid_bias_topk_fp32(logits, bias, 8, SCALE, dtype)
    triton_weights, triton_ids = _triton()(logits, bias, 8, SCALE, dtype)
    want_weights, want_ids = _torch_router(logits, bias, 8, dtype)
    assert ids.dtype == torch.int64 and weights.dtype == dtype
    torch.testing.assert_close(ids, triton_ids, atol=0, rtol=0)
    torch.testing.assert_close(weights, triton_weights, atol=0, rtol=0)
    # ROCm's topk returns these slots in descending order, as the kernel does.
    torch.testing.assert_close(ids, want_ids, atol=0, rtol=0)
    torch.testing.assert_close(weights, want_weights, atol=0, rtol=0)
    torch.testing.assert_close(triton_ids, want_ids, atol=0, rtol=0)
    torch.testing.assert_close(triton_weights, want_weights, atol=0, rtol=0)


@pytest.mark.parametrize(
    "experts, topk", [(256, 1), (256, 2), (256, 4), (256, 16), (64, 8), (384, 8)]
)
def test_other_shapes_match_triton_bitwise(experts, topk):
    logits, bias = _logits(56, experts, seed=experts + topk)
    weights, ids = launch_gluon_sigmoid_bias_topk_fp32_gfx950(
        logits, bias, topk, SCALE, torch.float32
    )
    triton_weights, triton_ids = _triton()(logits, bias, topk, SCALE, torch.float32)
    torch.testing.assert_close(ids, triton_ids, atol=0, rtol=0)
    torch.testing.assert_close(weights, triton_weights, atol=0, rtol=0)


def test_strided_rows_match_triton_bitwise():
    logits, bias = _logits(7, 320, seed=3)
    view = logits[:, :256]
    weights, ids = launch_gluon_sigmoid_bias_topk_fp32_gfx950(
        view, bias[:256], 8, SCALE, torch.bfloat16
    )
    triton_weights, triton_ids = _triton()(view, bias[:256], 8, SCALE, torch.bfloat16)
    torch.testing.assert_close(ids, triton_ids, atol=0, rtol=0)
    torch.testing.assert_close(weights, triton_weights, atol=0, rtol=0)


@pytest.mark.parametrize(
    "router",
    [launch_gluon_sigmoid_bias_topk_fp32_gfx950, None],
    ids=["gluon", "triton"],
)
def test_ties_select_lower_ids_first(router):
    router = _triton() if router is None else router
    logits = torch.zeros(2, 64, device="cuda")
    logits[1, 10:30] = 1.0
    weights, ids = router(
        logits, torch.zeros(64, device="cuda"), 8, SCALE, torch.float32
    )
    assert ids.tolist() == [list(range(8)), list(range(10, 18))]
    torch.testing.assert_close(
        weights, torch.full((2, 8), SCALE / 8, device="cuda"), atol=1e-6, rtol=0
    )


def test_token_count_does_not_recompile():
    logits, bias = _logits(1, 256, seed=0)
    launch_gluon_sigmoid_bias_topk_fp32_gfx950(logits, bias, 8, SCALE, torch.bfloat16)
    with assert_no_triton_compile(gluon_sigmoid_bias_topk_fp32_gfx950):
        for tokens in (2, 7, 16, 28, 56, 72, 112, 224, 448):
            logits, bias = _logits(tokens, 256, seed=tokens)
            launch_gluon_sigmoid_bias_topk_fp32_gfx950(
                logits, bias, 8, SCALE, torch.bfloat16
            )


def test_triton_token_count_does_not_recompile():
    router = _triton()
    logits, bias = _logits(1, 256, seed=0)
    router(logits, bias, 8, SCALE, torch.bfloat16)
    with assert_no_triton_compile(_sigmoid_bias_topk_fp32_kernel):
        for tokens in (2, 7, 16, 28, 56, 72, 112, 224, 448):
            logits, bias = _logits(tokens, 256, seed=tokens)
            router(logits, bias, 8, SCALE, torch.bfloat16)
