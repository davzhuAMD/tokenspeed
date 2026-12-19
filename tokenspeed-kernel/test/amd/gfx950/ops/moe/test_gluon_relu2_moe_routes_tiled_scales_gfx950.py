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

"""GFX950 ``relu2_moe_routes_tiled_scales``: MXFP4 expert projections whose
E8M0 scales are stored in the kernel's tiled blocks, against
``relu2_moe_routes`` on checkpoint-order scales."""

import pytest
import torch
from utils import assert_no_triton_compile, is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

from tokenspeed_kernel.ops.moe import (  # noqa: E402
    relu2_moe_routes,
    relu2_moe_routes_tiled_scales,
    relu2_moe_scale_tiles,
    tile_relu2_moe_scales,
)
from tokenspeed_kernel.selection import NoKernelFoundError  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.moe.relu2_routes import (  # noqa: E402
    Relu2ScaleLayout,
    Relu2WeightLayout,
    gluon_relu2_moe_routes_gfx950,
    launch_gluon_relu2_moe_routes_gfx950,
    relu2_routes_scale_tiles,
)
from tokenspeed_kernel_amd.ops.gfx950.moe.relu2_routes_plan import (  # noqa: E402
    gluon_relu2_moe_routes_plan_gfx950,
)

# One EP8 rank of Ergo: 32 local experts of 256, top-8, hidden 8192 and an
# expert intermediate width of 4096.
GLOBAL_EXPERTS, LOCAL_EXPERTS, TOP_K, HIDDEN, INTER = 256, 32, 8, 8192, 4096
START = 96
# 16-row tiles up to 384 tokens, 32-row tiles at 448 and 64-row tiles at 600:
# the scale blocks are the 16-row tiles' and the others read them in pieces.
TOKENS = [1, 7, 14, 56, 448, 600]


def _mxfp4(experts, n, k, seed):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    packed = torch.randint(
        256, (experts, n, k // 2), dtype=torch.uint8, device="cuda", generator=gen
    )
    # Non-uniform scales: a misplaced scale changes the result.
    scale = torch.randint(
        118, 124, (experts, n, k // 32), dtype=torch.uint8, device="cuda", generator=gen
    )
    return packed, scale


def _ids(tokens, seed, routing):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    scores = torch.rand(tokens, GLOBAL_EXPERTS, generator=gen, device="cuda")
    if routing == "clustered":
        # Most routes land on a few of this rank's experts.
        scores[:, START : START + 4] += 1.0
    return scores.topk(TOP_K, dim=1).indices.to(torch.int32).contiguous()


@pytest.fixture(scope="module")
def ergo_weights():
    up, up_scale = _mxfp4(LOCAL_EXPERTS, INTER, HIDDEN, 1)
    down, down_scale = _mxfp4(LOCAL_EXPERTS, HIDDEN, INTER, 2)
    return up, down, up_scale, down_scale


@pytest.fixture(scope="module")
def tiled_weights(ergo_weights):
    up, down, up_scale, down_scale = ergo_weights
    up_tile, down_tile = relu2_moe_scale_tiles(hidden=HIDDEN, intermediate=INTER)
    return (
        up,
        down,
        tile_relu2_moe_scales(up_scale, up_tile),
        tile_relu2_moe_scales(down_scale, down_tile),
    )


def test_selected_kernel_reads_the_16_row_tiles_blocks():
    """The op's blocks are the gfx950 kernel's, and widths that are not whole
    blocks select no kernel instead of reading other bytes."""
    assert relu2_moe_scale_tiles(hidden=HIDDEN, intermediate=INTER) == (
        relu2_routes_scale_tiles()
    )
    with pytest.raises(NoKernelFoundError):
        relu2_moe_scale_tiles(hidden=640, intermediate=384)


@pytest.mark.parametrize("routing", ["uniform", "clustered"])
@pytest.mark.parametrize("tokens", TOKENS)
def test_tiled_scales_match_rows_bitwise(ergo_weights, tiled_weights, tokens, routing):
    """Every tile height reads the 16-row tiles' scale blocks and sums the
    same values in the same order."""
    ids = _ids(tokens, tokens + 11, routing)
    x = torch.randn(tokens, HIDDEN, device="cuda", dtype=torch.bfloat16)
    for output_dtype in (torch.bfloat16, torch.float32):
        want = relu2_moe_routes(x, ids, START, *ergo_weights, output_dtype=output_dtype)
        got = relu2_moe_routes_tiled_scales(
            x, ids, START, *tiled_weights, output_dtype=output_dtype
        )
        assert torch.equal(got, want)
        assert got.any()


def test_launcher_refuses_blocks_that_do_not_divide():
    """640 inputs are not a whole number of the up projection's 512-wide
    blocks: the launcher refuses instead of reading other bytes."""
    tokens, hidden, inter = 7, 640, 384
    up, up_scale = _mxfp4(4, inter, hidden, 3)
    down, down_scale = _mxfp4(4, hidden, inter, 4)
    x = torch.randn(tokens, hidden, device="cuda", dtype=torch.bfloat16)
    ids = torch.randint(0, 4, (tokens, 2), dtype=torch.int32, device="cuda")
    with pytest.raises(ValueError):
        launch_gluon_relu2_moe_routes_gfx950(
            x,
            ids,
            0,
            up,
            down,
            up_scale,
            down_scale,
            torch.bfloat16,
            scale_layout=Relu2ScaleLayout.TILES,
            weight_layout=Relu2WeightLayout.ROWS,
        )


def test_tiled_scales_do_not_recompile_across_rows(tiled_weights):
    """The scale blocks are per-projection constants: row counts that share a
    tile height reuse one binary."""

    def run(tokens):
        ids = _ids(tokens, tokens, "uniform")
        x = torch.randn(tokens, HIDDEN, device="cuda", dtype=torch.bfloat16)
        relu2_moe_routes_tiled_scales(
            x, ids, START, *tiled_weights, output_dtype=torch.bfloat16
        )

    # The plan specializes on whether the route count divides by 16.
    run(1)
    run(2)
    with assert_no_triton_compile(
        gluon_relu2_moe_routes_gfx950, gluon_relu2_moe_routes_plan_gfx950
    ):
        for tokens in (3, 7, 14, 28, 56, 112):
            run(tokens)
