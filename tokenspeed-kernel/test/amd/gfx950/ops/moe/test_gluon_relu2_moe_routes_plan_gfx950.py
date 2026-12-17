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

"""GFX950 Gluon route plan of ``relu2_moe_routes`` against the Triton plan."""

import pytest
import torch
from utils import assert_no_triton_compile, is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

from tokenspeed_kernel.ops.moe._triton.relu2 import _plan_routes  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.moe.relu2_routes_plan import (  # noqa: E402
    gluon_relu2_moe_routes_plan_gfx950,
    plan_relu2_routes_gfx950,
)

# One EP8 rank of Ergo: 32 local experts of 256, top-8, hidden 8192.
GLOBAL_EXPERTS, LOCAL_EXPERTS, TOP_K, HIDDEN = 256, 32, 8, 8192
# Decode rows of 1 to 64 requests of seven tokens, and prefill-size batches
# above 4096 routes, which count in wider steps on eight warps.
TOKENS = [1, 7, 14, 28, 56, 112, 224, 448, 625, 1125]


def _ids(tokens, global_experts, top_k, start, local_experts, dtype, seed, routing):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    scores = torch.rand(tokens, global_experts, generator=gen, device="cuda")
    if routing == "clustered":
        # Most routes land on a few of this rank's experts.
        scores[:, start : start + min(4, local_experts)] += 1.0
    elif routing == "remote":
        # No route reaches this rank.
        scores[:, start : start + local_experts] = -1.0
    return scores.topk(top_k, dim=1).indices.to(dtype).contiguous()


def _block_rows(routes):
    # The projection's row tiles: 16 rows for decode, 64 for prefill.
    return 16 if routes <= 4096 else 64


def _check(ids, start, local_experts, hidden, dtype):
    routes = ids.numel()
    block_rows = _block_rows(routes)
    expected = _plan_routes(ids, start, local_experts, block_rows, hidden, dtype)
    actual = plan_relu2_routes_gfx950(
        ids, start, local_experts, block_rows, hidden, dtype
    )
    out, sorted_routes, starts, tile_ends = actual
    ref_out, ref_sorted, ref_starts, ref_tile_ends = expected
    assert torch.equal(starts, ref_starts)
    assert torch.equal(tile_ends, ref_tile_ends)
    placed = int(ref_starts[-1])
    assert torch.equal(sorted_routes[:placed], ref_sorted[:placed])

    # The torch view of the same plan: local routes stably sorted by expert.
    expert = ids.reshape(-1).long() - start
    local = (expert >= 0) & (expert < local_experts)
    local_routes = torch.nonzero(local).flatten()
    order = torch.sort(expert[local_routes], stable=True).indices
    assert torch.equal(sorted_routes[:placed].long(), local_routes[order])
    counts = torch.bincount(expert[local], minlength=local_experts)
    assert torch.equal(starts[:-1].long(), torch.cumsum(counts, 0) - counts)
    tiles = (counts + block_rows - 1) // block_rows
    assert torch.equal(tile_ends.long(), torch.cumsum(tiles, 0))

    # Nonlocal rows are zeroed; local rows are left for the down projection.
    assert out.shape == (routes, hidden) and out.dtype == dtype
    assert torch.equal(out[~local], torch.zeros_like(out[~local]))
    assert torch.equal(ref_out[~local], out[~local])


@pytest.mark.parametrize("routing", ["uniform", "clustered", "remote"])
@pytest.mark.parametrize("ids_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("tokens", TOKENS)
def test_ergo_rank_matches_triton(tokens, ids_dtype, routing):
    for seed, start in enumerate((0, 96, 224)):
        ids = _ids(
            tokens,
            GLOBAL_EXPERTS,
            TOP_K,
            start,
            LOCAL_EXPERTS,
            ids_dtype,
            seed,
            routing,
        )
        _check(ids, start, LOCAL_EXPERTS, HIDDEN, torch.bfloat16)


@pytest.mark.parametrize("tokens", [1, 7, 448, 625])
def test_fp32_outputs_match_triton(tokens):
    ids = _ids(
        tokens, GLOBAL_EXPERTS, TOP_K, 64, LOCAL_EXPERTS, torch.int64, 4, "uniform"
    )
    _check(ids, 64, LOCAL_EXPERTS, HIDDEN, torch.float32)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("tokens", [1, 5, 19, 64, 131])
def test_small_shapes_match_triton(tokens, dtype):
    # Fewer experts than a power of two, and rows narrower than a column block.
    ids = _ids(tokens, 7, 3, 2, 3, torch.int64, tokens, "uniform")
    _check(ids, 2, 3, 96, dtype)


def test_zero_routes_are_rejected():
    ids = torch.empty((0, TOP_K), dtype=torch.int32, device="cuda")
    with pytest.raises(ValueError, match="at least one route"):
        plan_relu2_routes_gfx950(ids, 0, LOCAL_EXPERTS, 16, HIDDEN, torch.bfloat16)


def test_no_recompile_across_route_counts():
    def run(tokens):
        ids = _ids(
            tokens,
            GLOBAL_EXPERTS,
            TOP_K,
            96,
            LOCAL_EXPERTS,
            torch.int32,
            tokens,
            "uniform",
        )
        plan_relu2_routes_gfx950(ids, 96, LOCAL_EXPERTS, 16, HIDDEN, torch.bfloat16)

    # Route counts divisible by 16 or not: the two integer specializations.
    run(5)
    run(2)
    with assert_no_triton_compile(gluon_relu2_moe_routes_plan_gfx950):
        for tokens in (1, 2, 7, 14, 28, 56, 112, 224, 300, 448):
            run(tokens)
