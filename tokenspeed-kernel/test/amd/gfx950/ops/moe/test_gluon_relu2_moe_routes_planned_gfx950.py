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

"""GFX950 planned projections of ``relu2_moe_routes`` (a plan made elsewhere,
caller-owned buffers) against the whole launcher."""

import pytest
import torch
from utils import is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

from tokenspeed_kernel_amd.ops.gfx950.moe.relu2_routes import (  # noqa: E402
    Relu2ScaleLayout,
    Relu2WeightCopies,
    Relu2WeightLayout,
    launch_gluon_relu2_moe_routes_gfx950,
    project_relu2_moe_routes_gfx950,
    relu2_routes_block_rows,
)
from tokenspeed_kernel_amd.ops.gfx950.moe.relu2_routes_plan import (  # noqa: E402
    plan_relu2_routes_gfx950,
)

# One EP8 rank of Ergo: 32 local experts of 256, top-8, hidden 8192 and an
# expert intermediate width of 4096.
GLOBAL_EXPERTS, LOCAL_EXPERTS, TOP_K, HIDDEN, INTER = 256, 32, 8, 8192, 4096
START = 96
# A sentinel the projections never write: rows they leave alone keep it.
SENTINEL = 7.0


def _mxfp4(experts, n, k, seed):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    packed = torch.randint(
        256, (experts, n, k // 2), dtype=torch.uint8, device="cuda", generator=gen
    )
    scale = torch.randint(
        118, 124, (experts, n, k // 32), dtype=torch.uint8, device="cuda", generator=gen
    )
    return packed, scale


def _ids(tokens, seed, routing):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    scores = torch.rand(tokens, GLOBAL_EXPERTS, generator=gen, device="cuda")
    if routing == "clustered":
        scores[:, START : START + 4] += 1.0
    elif routing == "remote":
        scores[:, START : START + LOCAL_EXPERTS] = -1.0
    return scores.topk(TOP_K, dim=1).indices.contiguous()


@pytest.fixture(scope="module")
def ergo_weights():
    up, up_scale = _mxfp4(LOCAL_EXPERTS, INTER, HIDDEN, 1)
    down, down_scale = _mxfp4(LOCAL_EXPERTS, HIDDEN, INTER, 2)
    return up, down, up_scale, down_scale


def _planned(x, ids, weights, out, activated, weight_copies):
    """The planned projections into ``out`` on the regular plan of ``ids``."""
    up, down, up_scale, down_scale = weights
    routes = ids.numel()
    block_rows = relu2_routes_block_rows(routes)
    _, sorted_routes, starts, tile_ends = plan_relu2_routes_gfx950(
        ids, START, LOCAL_EXPERTS, block_rows, HIDDEN, out.dtype
    )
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
        scale_layout=Relu2ScaleLayout.ROWS,
        weight_layout=Relu2WeightLayout.ROWS,
        weight_copies=weight_copies,
    )


@pytest.mark.parametrize("routing", ["uniform", "clustered", "remote"])
@pytest.mark.parametrize("tokens", [1, 7, 14, 16, 56])
def test_planned_projections_match_the_launcher(ergo_weights, tokens, routing):
    """Local rows equal the whole launcher's bit for bit; other rows keep what
    the buffer held."""
    up, down, up_scale, down_scale = ergo_weights
    gen = torch.Generator(device="cuda").manual_seed(tokens)
    x = torch.randn(tokens, HIDDEN, generator=gen, device="cuda").bfloat16()
    ids = _ids(tokens, tokens + 3, routing)
    want = launch_gluon_relu2_moe_routes_gfx950(
        x,
        ids,
        START,
        up,
        down,
        up_scale,
        down_scale,
        torch.bfloat16,
        scale_layout=Relu2ScaleLayout.ROWS,
        weight_layout=Relu2WeightLayout.ROWS,
    )
    out = torch.full(
        (ids.numel(), HIDDEN), SENTINEL, dtype=torch.bfloat16, device="cuda"
    )
    activated = torch.empty(ids.numel(), INTER, dtype=torch.bfloat16, device="cuda")
    _planned(x, ids, ergo_weights, out, activated, Relu2WeightCopies.CACHED)
    local = ((ids >= START) & (ids < START + LOCAL_EXPERTS)).reshape(-1)
    assert torch.equal(out[local], want[local])
    assert torch.all(out[~local] == SENTINEL)


def test_reused_buffers_follow_each_plan(ergo_weights):
    """Buffers sized for 16 rows serve launches of fewer rows, one after
    another, through views of their first rows."""
    up, down, up_scale, down_scale = ergo_weights
    out_all = torch.empty(16 * TOP_K, HIDDEN, dtype=torch.bfloat16, device="cuda")
    act_all = torch.empty(16 * TOP_K, INTER, dtype=torch.bfloat16, device="cuda")
    for tokens, routing in ((14, "clustered"), (7, "uniform"), (16, "uniform")):
        gen = torch.Generator(device="cuda").manual_seed(100 + tokens)
        x = torch.randn(tokens, HIDDEN, generator=gen, device="cuda").bfloat16()
        ids = _ids(tokens, 50 + tokens, routing)
        routes = ids.numel()
        out, activated = out_all[:routes], act_all[:routes]
        _planned(x, ids, ergo_weights, out, activated, Relu2WeightCopies.CACHED)
        want = launch_gluon_relu2_moe_routes_gfx950(
            x,
            ids,
            START,
            up,
            down,
            up_scale,
            down_scale,
            torch.bfloat16,
            scale_layout=Relu2ScaleLayout.ROWS,
            weight_layout=Relu2WeightLayout.ROWS,
        )
        local = ((ids >= START) & (ids < START + LOCAL_EXPERTS)).reshape(-1)
        assert torch.equal(out[local], want[local])


def test_planned_projections_reject_mismatched_buffers(ergo_weights):
    up, down, up_scale, down_scale = ergo_weights
    x = torch.zeros(7, HIDDEN, dtype=torch.bfloat16, device="cuda")
    ids = _ids(7, 1, "uniform")
    routes = ids.numel()
    _, sorted_routes, starts, tile_ends = plan_relu2_routes_gfx950(
        ids, START, LOCAL_EXPERTS, 16, HIDDEN, torch.bfloat16
    )
    good = dict(
        sorted_routes=sorted_routes,
        expert_starts=starts,
        tile_ends=tile_ends,
        activated=torch.empty(routes, INTER, dtype=torch.bfloat16, device="cuda"),
        out=torch.empty(routes, HIDDEN, dtype=torch.bfloat16, device="cuda"),
        top_k=TOP_K,
        block_rows=16,
        scale_layout=Relu2ScaleLayout.ROWS,
        weight_layout=Relu2WeightLayout.ROWS,
        weight_copies=Relu2WeightCopies.CACHED,
    )
    for change in (
        {"block_rows": 24},
        {
            "activated": torch.empty(
                routes, INTER // 2, dtype=torch.bfloat16, device="cuda"
            )
        },
        {"tile_ends": tile_ends.long()},
        {"sorted_routes": sorted_routes[: routes - 1]},
        {"top_k": 4},
    ):
        with pytest.raises(ValueError):
            project_relu2_moe_routes_gfx950(
                x, up, down, up_scale, down_scale, **{**good, **change}
            )


@pytest.mark.parametrize(
    "mode", [Relu2WeightCopies.NONTEMPORAL, Relu2WeightCopies.LONE_NONTEMPORAL]
)
@pytest.mark.parametrize("routing", ["uniform", "clustered"])
@pytest.mark.parametrize("tokens", [7, 56, 448])
def test_weight_copy_modes_match_cached_bitwise(ergo_weights, tokens, routing, mode):
    """The cache policy of the weight copies moves no bits: every mode equals
    CACHED. Clustered routing gives experts several row tiles (16-row tiles at
    56 tokens, 32-row tiles at 448), so LONE_NONTEMPORAL takes both its paths."""
    gen = torch.Generator(device="cuda").manual_seed(tokens)
    x = torch.randn(tokens, HIDDEN, generator=gen, device="cuda").bfloat16()
    ids = _ids(tokens, tokens + 5, routing)
    outs = []
    for weight_copies in (Relu2WeightCopies.CACHED, mode):
        out = torch.full(
            (ids.numel(), HIDDEN), SENTINEL, dtype=torch.bfloat16, device="cuda"
        )
        activated = torch.empty(ids.numel(), INTER, dtype=torch.bfloat16, device="cuda")
        _planned(x, ids, ergo_weights, out, activated, weight_copies)
        outs.append(out)
    assert torch.equal(outs[0], outs[1])
