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
from tokenspeed_kernel.ops.moe import expert_norm_combine

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")


def test_expert_norm_combine_writes_into_a_given_output():
    torch.manual_seed(1217)
    tokens, top_k, experts, hidden, start = 5, 3, 4, 96, 2
    routes = torch.randn(tokens * top_k, hidden, device="cuda").bfloat16()
    ids = torch.randint(experts + start + 2, (tokens, top_k), device="cuda")
    weights = torch.rand(tokens, top_k, device="cuda").bfloat16()
    scale = torch.randn(experts, hidden, device="cuda")
    expected = expert_norm_combine(routes, ids, weights, scale, start, 1e-12)
    # One row of a larger buffer, as a joint all-reduce input would be.
    buffer = torch.full((2, tokens, hidden), float("nan"), device="cuda")
    result = expert_norm_combine(
        routes, ids, weights, scale, start, 1e-12, out=buffer[1]
    )
    assert result.data_ptr() == buffer[1].data_ptr()
    torch.testing.assert_close(buffer[1], expected, rtol=0, atol=0)
    assert buffer[0].isnan().all()


def test_expert_norm_combine_rejects_a_mismatched_output():
    routes = torch.zeros(6, 64, device="cuda").bfloat16()
    ids = torch.zeros(3, 2, dtype=torch.int64, device="cuda")
    weights = torch.ones(3, 2, device="cuda").bfloat16()
    scale = torch.ones(1, 64, device="cuda")
    for out in (
        torch.empty(3, 64, device="cuda").bfloat16(),
        torch.empty(4, 64, device="cuda"),
        torch.empty(64, 3, device="cuda").t(),
    ):
        with pytest.raises(ValueError):
            expert_norm_combine(routes, ids, weights, scale, 0, 1e-12, out=out)
