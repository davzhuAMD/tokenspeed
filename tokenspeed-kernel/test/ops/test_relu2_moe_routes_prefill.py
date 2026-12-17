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
from tokenspeed_kernel.ops.moe import relu2_moe_routes
from torch.nn import functional as F

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")


def _weights(experts, n, k, packed):
    if not packed:
        w = torch.randn(experts, n, k, device="cuda", dtype=torch.bfloat16) / k**0.5
        return w.transpose(1, 2).contiguous(), None, w
    w = torch.randint(256, (experts, n, k // 2), dtype=torch.uint8, device="cuda")
    scale = torch.randint(
        120, 124, (experts, n, k // 32), dtype=torch.uint8, device="cuda"
    )
    positive = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device="cuda")
    table = torch.cat((positive, -positive))
    nibbles = torch.stack((w & 15, w >> 4), dim=-1).flatten(-2)
    decoded = table[nibbles.long()] * torch.exp2(scale.float() - 127).repeat_interleave(
        32, -1
    )
    return w, scale, decoded.bfloat16()


@pytest.mark.parametrize("packed", [False, True])
def test_relu2_routes_with_prefill_sized_row_tiles(packed):
    # More than 4096 routes take the prefill row tiles; several experts get
    # more routes than one tile holds.
    torch.manual_seed(1218)
    experts, hidden, intermediate, top_k, tokens, start = 5, 96, 64, 8, 700, 2
    up, up_scale, up_ref = _weights(experts, intermediate, hidden, packed)
    down, down_scale, down_ref = _weights(experts, hidden, intermediate, packed)
    x = torch.randn(tokens, hidden, device="cuda", dtype=torch.bfloat16)
    ids = torch.randint(experts + start + 3, (tokens, top_k), device="cuda")
    routes = relu2_moe_routes(
        x, ids, start, up, down, up_scale, down_scale, output_dtype=x.dtype
    )
    reference = torch.zeros(tokens, top_k, hidden, dtype=torch.bfloat16, device="cuda")
    for expert in range(experts):
        rows, slots = torch.where(ids == expert + start)
        activated = F.linear(x[rows], up_ref[expert]).relu().square()
        reference[rows, slots] = F.linear(activated, down_ref[expert])
    torch.testing.assert_close(routes, reference.flatten(0, 1), atol=1e-3, rtol=8e-3)
