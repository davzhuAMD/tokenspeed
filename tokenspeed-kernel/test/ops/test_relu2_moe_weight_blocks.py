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

"""``block_relu2_moe_weights``: the MFMA-block order of packed MXFP4 weights
that ``relu2_moe_routes_weight_blocks`` reads, on the host."""

import pytest
import torch
from tokenspeed_kernel.ops.moe import block_relu2_moe_weights

# One Ergo projection's shapes, scaled down: 3 experts, N rows, K inputs.
EXPERTS, N, K = 3, 64, 512


def test_each_lane_slot_holds_its_mfma_operand_bytes():
    """Byte 256 g + 16 r + 4 m + b of block (g16, c) of expert e is byte
    64 c + 16 m + 4 g + b of row 16 g16 + r: lane 16 g + r's 16 bytes are its
    16x16x32 operands for the chunk's four MFMAs."""
    weights = torch.randint(256, (EXPERTS, N, K // 2), dtype=torch.uint8)
    blocked = block_relu2_moe_weights(weights)
    assert blocked.shape == weights.shape and blocked.is_contiguous()
    flat = blocked.view(EXPERTS, -1)
    g16, c, g, r, m, b = torch.meshgrid(
        *(torch.arange(n) for n in (N // 16, K // 128, 4, 16, 4, 4)), indexing="ij"
    )
    offset = (g16 * (K // 128) + c) * 1024 + 256 * g + 16 * r + 4 * m + b
    row, byte = 16 * g16 + r, 64 * c + 16 * m + 4 * g + b
    for e in range(EXPERTS):
        assert torch.equal(
            flat[e, offset.reshape(-1)], weights[e, row.reshape(-1), byte.reshape(-1)]
        )


def test_a_tensor_parallel_slice_blocks_like_a_whole_tensor():
    """A loader's narrowed (non-contiguous) shard gives the same bytes as its
    contiguous copy."""
    weights = torch.randint(256, (EXPERTS, 2 * N, K // 2), dtype=torch.uint8)
    shard = weights.narrow(1, N, N)
    assert not shard.is_contiguous()
    assert torch.equal(
        block_relu2_moe_weights(shard), block_relu2_moe_weights(shard.contiguous())
    )


@pytest.mark.parametrize("shape", [(EXPERTS, 24, K // 2), (EXPERTS, N, 96)])
def test_partial_blocks_are_refused(shape):
    with pytest.raises(ValueError):
        block_relu2_moe_weights(torch.zeros(shape, dtype=torch.uint8))


def test_non_mxfp4_storage_is_refused():
    with pytest.raises(ValueError):
        block_relu2_moe_weights(torch.zeros(EXPERTS, N, K // 2))
