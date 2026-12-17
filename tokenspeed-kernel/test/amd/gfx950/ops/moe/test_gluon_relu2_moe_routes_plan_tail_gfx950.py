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

"""GFX950 Gluon route plan on partial 32-route steps.

The plan's zeroing loop reads each step's expert IDs with masked-off lanes
past the last route. Every route count from 8 to 264 in steps of 8 (top-8
decode rows of 1 to 33 tokens, so every residue of the 32-route step and of
the 16-route vector) must zero the same rows and place the same routes as the
Triton plan, for the first, a middle and the last EP rank."""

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

GLOBAL_EXPERTS, LOCAL_EXPERTS, TOP_K, HIDDEN = 256, 32, 8, 8192


def _ids(tokens, start, seed):
    """Four local and four remote experts a token, in a random slot order, so
    every step mixes routes that are placed and routes whose rows are zeroed."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    local = torch.rand(tokens, LOCAL_EXPERTS, generator=gen, device="cuda")
    local = local.argsort(dim=1)[:, : TOP_K // 2] + start
    others = torch.tensor(
        [e for e in range(GLOBAL_EXPERTS) if not start <= e < start + LOCAL_EXPERTS],
        device="cuda",
    )
    remote = torch.rand(tokens, others.numel(), generator=gen, device="cuda")
    remote = others[remote.argsort(dim=1)[:, : TOP_K // 2]]
    order = torch.rand(tokens, TOP_K, generator=gen, device="cuda").argsort(dim=1)
    ids = torch.cat((local, remote), dim=1).gather(1, order)
    return ids.to(torch.int32).contiguous()


@pytest.mark.parametrize("start", [0, 96, 224])
def test_partial_steps_match_triton(start):
    for tokens in range(1, 34):
        ids = _ids(tokens, start, tokens)
        out, sorted_routes, starts, tile_ends = plan_relu2_routes_gfx950(
            ids, start, LOCAL_EXPERTS, 16, HIDDEN, torch.bfloat16
        )
        ref_out, ref_sorted, ref_starts, ref_tile_ends = _plan_routes(
            ids, start, LOCAL_EXPERTS, 16, HIDDEN, torch.bfloat16
        )
        assert torch.equal(starts, ref_starts), tokens
        assert torch.equal(tile_ends, ref_tile_ends), tokens
        placed = int(ref_starts[-1])
        assert torch.equal(sorted_routes[:placed], ref_sorted[:placed]), tokens
        expert = ids.reshape(-1).long() - start
        nonlocal_rows = (expert < 0) | (expert >= LOCAL_EXPERTS)
        assert not out[nonlocal_rows].any(), tokens
        assert torch.equal(out[nonlocal_rows], ref_out[nonlocal_rows]), tokens


def _any_ids(tokens, top_k, seed):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    scores = torch.rand(tokens, GLOBAL_EXPERTS, generator=gen, device="cuda")
    return scores.argsort(dim=1)[:, :top_k].to(torch.int32).contiguous()


def test_route_counts_of_any_divisibility_share_one_binary():
    """The route count changes with every batch. After a launch with a
    multiple of 16 routes, counts that are not (56 at seven decode rows, 49,
    8) must reuse its binary instead of compiling while serving."""
    start = 96
    warm = _any_ids(8, TOP_K, 0)
    plan_relu2_routes_gfx950(warm, start, LOCAL_EXPERTS, 16, HIDDEN, torch.bfloat16)
    with assert_no_triton_compile(gluon_relu2_moe_routes_plan_gfx950):
        for tokens, top_k in ((7, 8), (7, 7), (8, 8), (1, 8), (15, 8), (56, 8), (3, 5)):
            ids = _any_ids(tokens, top_k, tokens * top_k)
            out, sorted_routes, starts, tile_ends = plan_relu2_routes_gfx950(
                ids, start, LOCAL_EXPERTS, 16, HIDDEN, torch.bfloat16
            )
            ref_out, ref_sorted, ref_starts, ref_tile_ends = _plan_routes(
                ids, start, LOCAL_EXPERTS, 16, HIDDEN, torch.bfloat16
            )
            assert torch.equal(starts, ref_starts), ids.numel()
            assert torch.equal(tile_ends, ref_tile_ends), ids.numel()
            placed = int(ref_starts[-1])
            assert torch.equal(sorted_routes[:placed], ref_sorted[:placed])
            expert = ids.reshape(-1).long() - start
            remote = (expert < 0) | (expert >= LOCAL_EXPERTS)
            assert torch.equal(out[remote], ref_out[remote]), ids.numel()
