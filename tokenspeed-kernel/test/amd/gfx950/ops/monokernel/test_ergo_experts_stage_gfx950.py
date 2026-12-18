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

"""Ergo's routed-experts stages (eup, edown, ecomb) in one launch on 8 ranks.

Every rank reads the same rows' top-8 (``route``) and FFN input (``xin`` words
under ``xflag`` flags), filled by the host as the top-8 stage and the
attention boundary would. Each rank puts its FP32 routed partial of every
owner's columns into the owner's ``red2`` (kind 1). Each owner's ``red2`` is
checked against the regular path of every source rank (``relu2_moe_routes``
then ``expert_norm_combine``). Rank 7 has no route at all and row 0 none on
ranks 4-7, so they must publish exact zeros: the FFN boundary waits for
every rank's partial."""

from __future__ import annotations

import socket
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from utils import is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

from monokernel_testing import fill, fill_words  # noqa: E402
from tokenspeed_kernel.ops.communication._iris import (  # noqa: E402
    IrisGroup,
    get_or_create_context,
)
from tokenspeed_kernel.ops.moe import (  # noqa: E402
    expert_norm_combine,
    relu2_moe_routes,
    relu2_moe_scale_tiles,
    tile_relu2_moe_scales,
)
from tokenspeed_kernel_amd._extern import extern_compile_options  # noqa: E402
from tokenspeed_kernel_amd._triton import gl, gluon  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.monokernel import mailbox  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.monokernel.ergo import (  # noqa: E402
    attn_boundary,
    experts,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import (  # noqa: E402
    Plan,
    launch_tag,
)

WORLD, HIDDEN, INTER, OWNED, LOCAL, TOP_K, EPS = 8, 8192, 4096, 1024, 32, 8, 1e-12
LAUNCHES = 2


@gluon.jit
def experts_kernel(
    scratch,
    step,
    bases,
    up,
    up_scale,
    down,
    down_scale,
    gain,
    PLAN: gl.constexpr,
    RANK: gl.constexpr,
    SCALE_TILES: gl.constexpr,
):
    peers = mailbox.load_peers(bases, RANK, gl.load(step) & 1, 8)
    mb = mailbox.Mailbox(scratch, mailbox.launch_tag(step, 0), PLAN, None, peers)
    experts.experts_stages(mb, up, up_scale, down, down_scale, gain, RANK, SCALE_TILES)


def _plan(rows: int) -> Plan:
    """The experts stages alone: the host fills their inputs."""
    boundary = dict(attn_boundary.regions())
    return Plan(
        grid=256,
        stages=experts.stages({"experts": 0}, rows),
        regions=(
            ("route", 2 * TOP_K),
            ("xin", boundary["xin"]),
            ("xflag", boundary["xflag"]),
        )
        + experts.regions(),
        rows=rows,
        chain=1,
        external=("route", "xin", "xflag"),
        world=WORLD,
        peers=("xin", "xflag") + experts.PEERS,
        flags=attn_boundary.FLAGS,
    )


def _rank_weights(rank: int, device: torch.device):
    """Rank ``rank``'s 32 experts: random E2M1 bytes, non-uniform E8M0 scales
    around 2^-7..2^-4, and per-expert norm gains."""
    g = torch.Generator(device=device).manual_seed(1217 + rank)

    def bank(n, k):
        packed = torch.randint(
            256, (LOCAL, n, k // 2), dtype=torch.uint8, device=device, generator=g
        )
        scale = torch.randint(
            120, 124, (LOCAL, n, k // 32), dtype=torch.uint8, device=device, generator=g
        )
        return packed, scale

    up, up_scale = bank(INTER, HIDDEN)
    down, down_scale = bank(HIDDEN, INTER)
    gain = 1 + 0.1 * torch.randn(LOCAL, HIDDEN, device=device, generator=g)
    return up, up_scale, down, down_scale, gain


def _rows(launch: int, rows: int):
    """The launch's FFN input, top-8 ids and BF16 route weights, the same on
    every rank. No row picks rank 7's experts, row 0 picks only ranks 0-3's,
    and the rows favor a few experts, so experts serve several routes."""
    g = torch.Generator().manual_seed(4000 + 10 * rows + launch)
    x = (torch.randn(rows, HIDDEN, generator=g) * 0.5).bfloat16()
    scores = torch.rand(rows, WORLD * LOCAL, generator=g)
    favored = torch.randint(0, 7 * LOCAL, (12,), generator=g)
    scores[:, favored] += 1.0
    scores[:, 7 * LOCAL :] = -1.0
    scores[0, 4 * LOCAL :] = -1.0
    ids = scores.topk(TOP_K, dim=1).indices
    weights = torch.rand(rows, TOP_K, generator=g)
    weights = (weights / weights.sum(1, keepdim=True) * 2.8284271247461903).bfloat16()
    return x, ids, weights


def _gather(t: torch.Tensor) -> torch.Tensor:
    """Every process's CPU tensor ``t``, stacked by rank."""
    parts = [torch.empty_like(t) for _ in range(dist.get_world_size())]
    dist.all_gather(parts, t.contiguous())
    return torch.stack(parts)


def _routed(scratch, plan, row: int, copy: int, tag: int) -> torch.Tensor:
    """Row ``row`` of this rank's ``red2`` kind 1, ``[source, OWNED]`` FP32,
    after checking that every pair carries ``tag``."""
    start = plan.offset("red2") + copy * plan.peer_copy("red2") + row * plan.row_pairs
    pairs = scratch[start : start + WORLD * 2 * OWNED].reshape(WORLD, 2, OWNED)[:, 1]
    assert torch.all((pairs >> 32) == tag), "a source rank's partial is missing"
    return (pairs & 0xFFFFFFFF).to(torch.int32).view(torch.float32).cpu()


def _worker(me: int, port: int, rows: int, scale_layout: str) -> None:
    """``scale_layout``: the order of the scales the stages read ("rows" or
    "tiles"); the regular path's reference reads checkpoint order."""
    torch.cuda.set_device(me)
    dist.init_process_group(
        "gloo",
        init_method=f"tcp://localhost:{port}",
        rank=me,
        world_size=WORLD,
        timeout=timedelta(seconds=300),
    )
    try:
        device = torch.device(f"cuda:{me}")
        ctx = get_or_create_context(heap_size=256 << 20)
        group = IrisGroup(ctx, dist.group.WORLD, me, device)
        plan = _plan(rows)
        scratch = ctx.zeros((plan.scratch_pairs,), dtype=torch.int64)
        group.finish_prepare()
        up, up_scale, down, down_scale, gain = _rank_weights(me, device)
        launch_up_scale, launch_down_scale = up_scale, down_scale
        if scale_layout == "tiles":
            up_tile, down_tile = relu2_moe_scale_tiles(
                hidden=HIDDEN, intermediate=INTER
            )
            launch_up_scale = tile_relu2_moe_scales(up_scale, up_tile)
            launch_down_scale = tile_relu2_moe_scales(down_scale, down_tile)
        start = me * LOCAL
        for k in range(LAUNCHES):
            step = 7 + k
            copy = step & 1
            tag = launch_tag(step, 0)
            x, ids, weights = _rows(k, rows)
            for row in range(rows):
                route = torch.cat(
                    [ids[row].int(), weights[row].float().view(torch.int32)]
                )
                fill(scratch, plan, "route", route.to(device), tag, row=row)
                fill_words(
                    scratch,
                    plan,
                    "xin",
                    x[row].contiguous().view(torch.int32).to(device),
                    row=row,
                    copy=copy,
                )
                flags = torch.ones(WORLD * attn_boundary.TASKS, dtype=torch.int32)
                fill(scratch, plan, "xflag", flags.to(device), tag, row=row, copy=copy)
            torch.cuda.synchronize()
            dist.barrier()
            experts_kernel[(plan.grid,)](
                scratch,
                torch.full((1,), step, dtype=torch.int32, device=device),
                group.bases,
                up,
                launch_up_scale,
                down,
                launch_down_scale,
                gain,
                plan.key,
                me,
                scale_layout == "tiles",
                num_warps=8,
                **extern_compile_options(),
            )
            torch.cuda.synchronize()
            dist.barrier()
            # [rows, source, OWNED] -> by source rank, the owner's columns.
            got = torch.stack(
                [_routed(scratch, plan, r, copy, tag) for r in range(rows)]
            )
            got = _gather(
                got.transpose(0, 1).contiguous()
            )  # [owner, source, rows, OWNED]
            got = torch.cat(
                [got[o] for o in range(WORLD)], dim=-1
            )  # [source, rows, HIDDEN]
            x_dev, ids_dev, weights_dev = (
                x.to(device),
                ids.to(device),
                weights.to(device),
            )
            want = expert_norm_combine(
                relu2_moe_routes(
                    x_dev,
                    ids_dev,
                    start,
                    up,
                    down,
                    up_scale,
                    down_scale,
                    output_dtype=torch.bfloat16,
                ),
                ids_dev,
                weights_dev,
                gain,
                start,
                EPS,
            ).cpu()
            want = _gather(want)  # [source, rows, HIDDEN]
            for src in range(WORLD):
                scale = want[src].abs().max().item()
                torch.testing.assert_close(
                    got[src], want[src], atol=5e-3 * max(scale, 1.0), rtol=8e-3
                )
                # Rows without a route to the source rank are exact zeros.
                local = (ids >= src * LOCAL) & (ids < (src + 1) * LOCAL)
                assert (got[src][~local.any(1)] == 0).all(), src
            assert (got[7] == 0).all() and (got[4:, 0] == 0).all()
            dist.barrier()
    finally:
        dist.destroy_process_group()


def _port() -> int:
    with socket.socket() as sock:
        sock.bind(("", 0))
        return sock.getsockname()[1]


def test_experts_plan_reads_only_earlier_regions():
    """The stages read the top-8 and the FFN input from earlier stages,
    their own outputs in order, and write the FFN boundary's red2."""
    plan = _plan(7)
    assert [s.name for s in plan.stages] == ["eup", "edown", "ecomb"]
    assert plan.stage("ecomb").tasks == 7 * WORLD
    assert plan.stage("ecomb").writes == ("red2",)


@pytest.mark.parametrize("rows", [1, 7, 14, 16])
def test_experts_stages_match_the_regular_path_on_8_ranks(rows: int):
    if torch.cuda.device_count() < WORLD:
        pytest.skip(f"requires {WORLD} GPUs")
    mp.spawn(_worker, args=(_port(), rows, "rows"), nprocs=WORLD, join=True)


@pytest.mark.parametrize("rows", [7, 16])
def test_experts_stages_read_tiled_scales_on_8_ranks(rows: int):
    """Scales in Relu2ScaleLayout.TILES order: the stages match the regular
    path on checkpoint-order scales as closely as with rows."""
    if torch.cuda.device_count() < WORLD:
        pytest.skip(f"requires {WORLD} GPUs")
    mp.spawn(_worker, args=(_port(), rows, "tiles"), nprocs=WORLD, join=True)
