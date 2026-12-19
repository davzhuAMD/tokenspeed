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

"""GFX950 ``relu2_moe_routes_weight_blocks``: MXFP4 expert projections whose
packed weights are stored in MFMA blocks (decode tiles load them into
registers, prefill tiles through LDS), against the served tiled-scales op on
checkpoint-order weights."""

import pytest
import torch
from utils import assert_no_triton_compile, is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

from tokenspeed_kernel.ops.moe import (  # noqa: E402
    block_relu2_moe_weights,
    relu2_moe_routes_tiled_scales,
    relu2_moe_routes_weight_blocks,
    relu2_moe_scale_tiles,
    relu2_moe_weight_blocks_scale_tiles,
    tile_relu2_moe_scales,
)
from tokenspeed_kernel.selection import NoKernelFoundError  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.moe.relu2_routes import (  # noqa: E402
    Relu2ScaleLayout,
    Relu2WeightCopies,
    Relu2WeightLayout,
    gluon_relu2_moe_routes_blocks_gfx950,
    project_relu2_moe_routes_gfx950,
    relu2_routes_block_rows,
    relu2_routes_scale_tiles,
)
from tokenspeed_kernel_amd.ops.gfx950.moe.relu2_routes_plan import (  # noqa: E402
    gluon_relu2_moe_routes_plan_gfx950,
    plan_relu2_routes_gfx950,
)

# One EP8 rank of Ergo: 32 local experts of 256, top-8, hidden 8192 and an
# expert intermediate width of 4096.
GLOBAL_EXPERTS, LOCAL_EXPERTS, TOP_K, HIDDEN, INTER = 256, 32, 8, 8192, 4096
START = 96
# 16-row tiles up to 384 tokens (registers), 32-row tiles at 448 (registers)
# and 64-row tiles at 600 (LDS).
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
        # Most routes land on a few of this rank's experts: several row tiles
        # an expert.
        scores[:, START : START + 4] += 1.0
    return scores.topk(TOP_K, dim=1).indices.to(torch.int32).contiguous()


@pytest.fixture(scope="module")
def tiled_weights():
    """Checkpoint-order weights with tiled scales: the served operands."""
    up, up_scale = _mxfp4(LOCAL_EXPERTS, INTER, HIDDEN, 1)
    down, down_scale = _mxfp4(LOCAL_EXPERTS, HIDDEN, INTER, 2)
    up_tile, down_tile = relu2_moe_scale_tiles(hidden=HIDDEN, intermediate=INTER)
    return (
        up,
        down,
        tile_relu2_moe_scales(up_scale, up_tile),
        tile_relu2_moe_scales(down_scale, down_tile),
    )


@pytest.fixture(scope="module")
def blocked_weights(tiled_weights):
    up, down, up_scale, down_scale = tiled_weights
    return (
        block_relu2_moe_weights(up),
        block_relu2_moe_weights(down),
        up_scale,
        down_scale,
    )


def test_selected_kernel_reads_the_tiled_scales():
    """The op reads the tiled-scales op's blocks, and widths without an even
    number of its K blocks select no kernel."""
    assert (
        relu2_moe_weight_blocks_scale_tiles(hidden=HIDDEN, intermediate=INTER)
        == relu2_routes_scale_tiles()
    )
    assert relu2_moe_weight_blocks_scale_tiles(
        hidden=HIDDEN, intermediate=INTER
    ) == relu2_moe_scale_tiles(hidden=HIDDEN, intermediate=INTER)
    with pytest.raises(NoKernelFoundError):
        relu2_moe_weight_blocks_scale_tiles(hidden=1536, intermediate=INTER)


@pytest.mark.parametrize("routing", ["uniform", "clustered"])
@pytest.mark.parametrize("tokens", TOKENS)
def test_weight_blocks_match_rows_bitwise(
    tiled_weights, blocked_weights, tokens, routing
):
    """Every tile height multiplies the same operands in the same MFMA and K
    order as the served op on checkpoint-order weights."""
    ids = _ids(tokens, tokens + 11, routing)
    x = torch.randn(tokens, HIDDEN, device="cuda", dtype=torch.bfloat16)
    for output_dtype in (torch.bfloat16, torch.float32):
        want = relu2_moe_routes_tiled_scales(
            x, ids, START, *tiled_weights, output_dtype=output_dtype
        )
        got = relu2_moe_routes_weight_blocks(
            x, ids, START, *blocked_weights, output_dtype=output_dtype
        )
        assert torch.equal(got, want)
        assert got.any()


def _project(x, ids, weights, block_rows, weight_copies):
    up, down, up_scale, down_scale = weights
    routes = ids.numel()
    _, sorted_routes, starts, tile_ends = plan_relu2_routes_gfx950(
        ids, START, LOCAL_EXPERTS, block_rows, HIDDEN, torch.bfloat16
    )
    out = torch.zeros(routes, HIDDEN, dtype=torch.bfloat16, device="cuda")
    activated = torch.empty(routes, INTER, dtype=torch.bfloat16, device="cuda")
    project_relu2_moe_routes_gfx950(
        x,
        up,
        down,
        up_scale,
        down_scale,
        sorted_routes=sorted_routes,
        expert_starts=starts,
        tile_ends=tile_ends,
        activated=activated,
        out=out,
        top_k=TOP_K,
        block_rows=block_rows,
        scale_layout=Relu2ScaleLayout.TILES,
        weight_layout=Relu2WeightLayout.BLOCKS,
        weight_copies=weight_copies,
    )
    return out


@pytest.mark.parametrize("routing", ["uniform", "clustered"])
@pytest.mark.parametrize("tokens", [7, 56, 448])
def test_weight_load_modes_match_cached_bitwise(blocked_weights, tokens, routing):
    """The cache policy of the register loads moves no bits. Clustered
    routing gives experts several row tiles, so LONE_NONTEMPORAL takes both
    its K loops; 16- and 32-row tiles both run at 448 tokens."""
    gen = torch.Generator(device="cuda").manual_seed(tokens)
    x = torch.randn(tokens, HIDDEN, generator=gen, device="cuda").bfloat16()
    ids = _ids(tokens, tokens + 5, routing)
    for block_rows in sorted({16, relu2_routes_block_rows(ids.numel())}):
        outs = [
            _project(x, ids, blocked_weights, block_rows, mode)
            for mode in Relu2WeightCopies
        ]
        assert torch.equal(outs[0], outs[1]) and torch.equal(outs[0], outs[2])
        assert outs[0].any()


def test_blocks_need_tiled_scales_and_cached_prefill_copies(blocked_weights):
    """BLOCKS weights are read with TILES scales, and the prefill tiles copy
    cached: other requests are refused instead of reading other bytes."""
    up, down, up_scale, down_scale = blocked_weights
    x = torch.randn(600, HIDDEN, device="cuda", dtype=torch.bfloat16)
    ids = _ids(600, 3, "uniform")
    with pytest.raises(ValueError):
        _project(x, ids, blocked_weights, 64, Relu2WeightCopies.NONTEMPORAL)
    routes = ids.numel()
    _, sorted_routes, starts, tile_ends = plan_relu2_routes_gfx950(
        ids, START, LOCAL_EXPERTS, 64, HIDDEN, torch.bfloat16
    )
    with pytest.raises(ValueError):
        project_relu2_moe_routes_gfx950(
            x,
            up,
            down,
            up_scale,
            down_scale,
            sorted_routes=sorted_routes,
            expert_starts=starts,
            tile_ends=tile_ends,
            activated=torch.empty(routes, INTER, dtype=torch.bfloat16, device="cuda"),
            out=torch.empty(routes, HIDDEN, dtype=torch.bfloat16, device="cuda"),
            top_k=TOP_K,
            block_rows=64,
            scale_layout=Relu2ScaleLayout.ROWS,
            weight_layout=Relu2WeightLayout.BLOCKS,
            weight_copies=Relu2WeightCopies.CACHED,
        )


def test_weight_blocks_do_not_recompile_across_rows(blocked_weights):
    """Row counts that share a tile height reuse one binary."""

    def run(tokens):
        ids = _ids(tokens, tokens, "uniform")
        x = torch.randn(tokens, HIDDEN, device="cuda", dtype=torch.bfloat16)
        relu2_moe_routes_weight_blocks(
            x, ids, START, *blocked_weights, output_dtype=torch.bfloat16
        )

    # The plan specializes on whether the route count divides by 16.
    run(1)
    run(2)
    with assert_no_triton_compile(
        gluon_relu2_moe_routes_blocks_gfx950, gluon_relu2_moe_routes_plan_gfx950
    ):
        for tokens in (3, 7, 14, 28, 56, 112):
            run(tokens)


def test_expert_offsets_past_int32():
    """An expert bank past 2^31 bytes: routes to its last experts read their
    weights at 64-bit offsets in both the register (16-row tiles) and the LDS
    (64-row tiles) kernels. Each expert's projection is 16 MiB, so 136
    experts reach 2.1 GiB."""
    experts = 136
    up, up_scale = _mxfp4(experts, INTER, HIDDEN, 7)
    down, down_scale = _mxfp4(experts, HIDDEN, INTER, 8)
    up_tile, down_tile = relu2_moe_scale_tiles(hidden=HIDDEN, intermediate=INTER)
    up_scale, down_scale = tile_relu2_moe_scales(
        up_scale, up_tile
    ), tile_relu2_moe_scales(down_scale, down_tile)
    assert down.numel() > 2**31
    start = 0
    # 14 and 4200 routes: 16- and 64-row tiles.
    for tokens in (7, 2100):
        gen = torch.Generator(device="cuda").manual_seed(tokens)
        # Every route on the bank's last two experts.
        ids = (
            experts
            - 1
            - torch.randint(
                0, 2, (tokens, 2), dtype=torch.int32, device="cuda", generator=gen
            )
        )
        x = torch.randn(tokens, HIDDEN, generator=gen, device="cuda").bfloat16()
        want = relu2_moe_routes_tiled_scales(
            x, ids, start, up, down, up_scale, down_scale, output_dtype=torch.bfloat16
        )
        got = relu2_moe_routes_weight_blocks(
            x,
            ids,
            start,
            block_relu2_moe_weights(up),
            block_relu2_moe_weights(down),
            up_scale,
            down_scale,
            output_dtype=torch.bfloat16,
        )
        assert torch.equal(got, want)
        assert got.any()
