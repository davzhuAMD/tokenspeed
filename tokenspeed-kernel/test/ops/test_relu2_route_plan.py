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
from tokenspeed_kernel._triton import triton
from tokenspeed_kernel.ops.moe._triton.relu2 import _route_plan
from utils import assert_no_triton_compile

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")

BLOCK_ROWS = 16
BLOCK_ROUTES = 256


def _plan(ids, expert_start, experts):
    routes = ids.numel()
    # Slots past the local routes must stay untouched.
    sorted_routes = torch.full((routes,), -1, dtype=torch.int32, device="cuda")
    starts = torch.empty(experts + 1, dtype=torch.int32, device="cuda")
    tile_ends = torch.empty(experts, dtype=torch.int32, device="cuda")
    _route_plan[(triton.cdiv(routes, BLOCK_ROUTES),)](
        ids.reshape(-1),
        sorted_routes,
        starts,
        tile_ends,
        routes,
        expert_start,
        EXPERTS=experts,
        BLOCK_E=triton.next_power_of_2(experts),
        BLOCK_M=BLOCK_ROWS,
        BLOCK_R=BLOCK_ROUTES,
    )
    return sorted_routes, starts, tile_ends


def _check(ids, expert_start, experts):
    sorted_routes, starts, tile_ends = _plan(ids, expert_start, experts)
    local = ids.reshape(-1).long() - expert_start
    routes = torch.nonzero((local >= 0) & (local < experts)).flatten()
    # Local routes grouped by expert, in route order within each expert.
    expected = routes[torch.argsort(local[routes], stable=True)]
    counts = torch.bincount(local[routes], minlength=experts)
    total = expected.numel()
    torch.testing.assert_close(sorted_routes[:total].long(), expected)
    assert (sorted_routes[total:] == -1).all()
    torch.testing.assert_close(starts[:-1].long(), counts.cumsum(0) - counts)
    assert starts[-1].item() == total
    torch.testing.assert_close(
        tile_ends.long(), ((counts + BLOCK_ROWS - 1) // BLOCK_ROWS).cumsum(0)
    )


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_route_plan_groups_local_routes_across_blocks(dtype):
    torch.manual_seed(1216)
    # 24 local experts leave the power-of-two expert lanes 24..31 unused; IDs
    # just above the local range must not land in them.
    experts, expert_start, top_k = 24, 40, 8
    for tokens in (1, 7, 56, 131):
        ids = torch.randint(expert_start - 8, expert_start + 40, (tokens, top_k))
        _check(ids.to(dtype=dtype, device="cuda"), expert_start, experts)
    # Every route on one expert spans several plan blocks and tiles.
    ids = torch.full((100, top_k), expert_start + 3, dtype=dtype, device="cuda")
    _check(ids, expert_start, experts)


def test_route_plan_handles_varying_route_counts_without_recompiling():
    experts, expert_start, top_k = 32, 64, 8

    def run(tokens):
        ids = torch.randint(256, (tokens, top_k), device="cuda")
        _check(ids, expert_start, experts)

    # Warm both integer specialization classes of the route count.
    run(2)
    run(3)
    with assert_no_triton_compile(_route_plan):
        for tokens in (1, 5, 6, 56, 64, 129):
            run(tokens)
