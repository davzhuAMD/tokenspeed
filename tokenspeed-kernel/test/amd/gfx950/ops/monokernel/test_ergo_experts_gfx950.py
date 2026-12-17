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

"""Ergo's routed-experts stage of one EP8 rank against the regular path
(relu2_moe_routes + expert_norm_combine), at 7 rows (one DSpark-6 verify) and
14 rows (two requests)."""

from __future__ import annotations

import pytest
import torch
from utils import is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

from tokenspeed_kernel.ops.moe import (  # noqa: E402
    expert_norm_combine,
    relu2_moe_routes,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.ergo import experts  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.monokernel.ergo.dims import (  # noqa: E402
    EXPERT_INTER,
    EXPERTS,
    HIDDEN,
    LOCAL_EXPERTS,
    TOP_K,
)

H, I, E, GLOBAL, K = (
    HIDDEN.value,
    EXPERT_INTER.value,
    LOCAL_EXPERTS.value,
    EXPERTS.value,
    TOP_K.value,
)


@pytest.fixture(scope="module")
def weights():
    gen = torch.Generator(device="cuda").manual_seed(1217)

    def bank(n, k):
        packed = torch.randint(
            256, (E, n, k // 2), dtype=torch.uint8, device="cuda", generator=gen
        )
        # Non-uniform E8M0 scales around 2^-7..2^-4 expose scale-layout bugs.
        scale = torch.randint(
            120, 124, (E, n, k // 32), dtype=torch.uint8, device="cuda", generator=gen
        )
        return packed, scale

    up, up_scale = bank(I, H)
    down, down_scale = bank(H, I)
    gain = 1 + 0.1 * torch.randn(E, H, device="cuda", generator=gen)
    return up, up_scale, down, down_scale, gain


def _routing(rows, rank, shared_experts, gen):
    """Top-8 of 256 per row; with ``shared_experts`` the rows of one request
    pick overlapping experts, so an expert serves several routes."""
    scores = torch.rand(rows, GLOBAL, device="cuda", generator=gen)
    if shared_experts:
        favored = torch.randint(GLOBAL, (12,), device="cuda", generator=gen)
        favored[:6] = rank * E + torch.arange(6, device="cuda") * 5
        scores[:, favored] += 1.0
    ids = scores.topk(K, dim=1).indices
    weights = torch.rand(rows, K, device="cuda", generator=gen)
    weights = (weights / weights.sum(1, keepdim=True) * 2.8284271247461903).bfloat16()
    return ids, weights


@pytest.mark.parametrize("rows", [7, 14])
@pytest.mark.parametrize("rank", [0, 5])
@pytest.mark.parametrize("shared_experts", [False, True])
def test_experts_stage_matches_the_regular_path(weights, rows, rank, shared_experts):
    up, up_scale, down, down_scale, gain = weights
    gen = torch.Generator(device="cuda").manual_seed(rows * 10 + rank)
    x = (torch.randn(rows, H, device="cuda", generator=gen) * 0.5).bfloat16()
    ids, route_weights = _routing(rows, rank, shared_experts, gen)
    start = rank * E
    assert ((ids >= start) & (ids < start + E)).any()
    expected = expert_norm_combine(
        relu2_moe_routes(
            x,
            ids,
            start,
            up,
            down,
            up_scale,
            down_scale,
            output_dtype=torch.bfloat16,
        ),
        ids,
        route_weights,
        gain,
        start,
        1e-12,
    )
    actual = experts.ergo_experts_stage(
        x, ids, route_weights, start, up, up_scale, down, down_scale, gain
    )
    scale = expected.abs().max().item()
    torch.testing.assert_close(actual, expected, atol=5e-3 * max(scale, 1.0), rtol=8e-3)
    # Rows without a local route are exact zeros.
    idle = ~((ids >= start) & (ids < start + E)).any(1)
    assert (actual[idle] == 0).all()


def test_experts_stage_rejects_more_rows_than_it_serves(weights):
    up, up_scale, down, down_scale, gain = weights
    rows = experts.MAX_ROWS + 1
    x = torch.zeros(rows, H, device="cuda", dtype=torch.bfloat16)
    ids = torch.zeros(rows, K, device="cuda", dtype=torch.int64)
    with pytest.raises(ValueError, match="rows"):
        experts.ergo_experts_stage(
            x, ids, ids.bfloat16(), 0, up, up_scale, down, down_scale, gain
        )
