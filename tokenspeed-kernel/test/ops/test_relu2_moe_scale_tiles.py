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

"""``tile_relu2_moe_scales``: the tiled E8M0 scale order of
``relu2_moe_routes_tiled_scales``, on the host."""

import pytest
import torch
from tokenspeed_kernel.ops.moe import tile_relu2_moe_scales

# One Ergo projection's shapes, scaled down: 3 experts, N rows, K inputs.
EXPERTS, N, K = 3, 256, 1024


@pytest.mark.parametrize("tile", [(64, 512), (128, 256)])
def test_each_block_holds_a_tile_of_rows_and_inputs(tile):
    """Block (i, j) of expert e is rows [i TN, (i + 1) TN) and inputs
    [j TK, (j + 1) TK) of the checkpoint's scales, one contiguous run."""
    tile_n, tile_k = tile
    scale = torch.randint(256, (EXPERTS, N, K // 32), dtype=torch.uint8)
    tiled = tile_relu2_moe_scales(scale, tile)
    assert tiled.shape == scale.shape and tiled.is_contiguous()
    blocks = tiled.view(EXPERTS, N // tile_n, K // tile_k, tile_n * tile_k // 32)
    for e in range(EXPERTS):
        for i in range(N // tile_n):
            for j in range(K // tile_k):
                want = scale[
                    e,
                    i * tile_n : (i + 1) * tile_n,
                    j * tile_k // 32 : (j + 1) * tile_k // 32,
                ]
                assert torch.equal(blocks[e, i, j], want.reshape(-1))


def test_a_tensor_parallel_slice_tiles_like_a_whole_tensor():
    """A loader's narrowed (non-contiguous) shard gives the same bytes as its
    contiguous copy."""
    scale = torch.randint(256, (EXPERTS, 2 * N, K // 32), dtype=torch.uint8)
    shard = scale.narrow(1, N, N)
    assert not shard.is_contiguous()
    assert torch.equal(
        tile_relu2_moe_scales(shard, (64, 512)),
        tile_relu2_moe_scales(shard.contiguous(), (64, 512)),
    )


@pytest.mark.parametrize("tile", [(96, 512), (64, 384), (64, 48)])
def test_blocks_that_do_not_divide_are_refused(tile):
    scale = torch.zeros(EXPERTS, N, K // 32, dtype=torch.uint8)
    with pytest.raises(ValueError):
        tile_relu2_moe_scales(scale, tile)


def test_non_e8m0_storage_is_refused():
    with pytest.raises(ValueError):
        tile_relu2_moe_scales(torch.zeros(EXPERTS, N, K // 32), (64, 512))
