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
"""Ergo FFN boundary stages (AR2/AR3, shared-expert norm, post-FFN norm,
gated residual, next-layer input norm) against the regular path's
``rms_norm_gated_residual`` on the joint FP32 all-reduce."""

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

import muse_spark_standins as standins  # noqa: E402
from monokernel_testing import fill, fill_words, payloads, words  # noqa: E402
from tokenspeed_kernel.ops.communication._iris import (  # noqa: E402
    IrisGroup,
    get_or_create_context,
)
from tokenspeed_kernel.ops.residual import rms_norm_gated_residual  # noqa: E402
from tokenspeed_kernel_amd._extern import extern_compile_options  # noqa: E402
from tokenspeed_kernel_amd._triton import gl, gluon  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.monokernel import mailbox, schedule  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.monokernel.ergo import (  # noqa: E402
    ffn_boundary,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import (  # noqa: E402
    Plan,
    launch_tag,
)

WORLD, HIDDEN, OWNED, EPS = 8, 8192, 1024, 1e-12
LAUNCHES = 2
ALL = tuple(range(WORLD))


@gluon.jit
def boundary_kernel(
    scratch,
    step,
    bases,
    h_out,
    shared_gain,
    post_gain,
    branch_coef,
    stream_coef,
    next_gain,
    PLAN: gl.constexpr,
    RANK: gl.constexpr,
):
    peers = mailbox.load_peers(bases, RANK, gl.load(step) & 1, 8)
    mb = mailbox.Mailbox(scratch, mailbox.launch_tag(step, 0), PLAN, None, peers)
    task, active = schedule.stage_task(PLAN, "fb1")
    if active:
        ffn_boundary.boundary_stages(
            mb,
            task,
            h_out,
            shared_gain,
            post_gain,
            branch_coef,
            stream_coef,
            next_gain,
            RANK,
        )


def _plan(rows: int, blocks: int) -> Plan:
    return Plan(
        grid=256,
        stages=ffn_boundary.stages({"fb": 0}, rows, blocks),
        regions=ffn_boundary.regions() + (("hp", OWNED),),
        rows=rows,
        chain=rows,
        external=("red2", "hp"),
        world=WORLD,
        peers=ffn_boundary.PEERS,
        flags=ffn_boundary.FLAGS,
    )


def _partials(launch: int, rows: int) -> torch.Tensor:
    """Every rank's FP32 shared and routed partials ``[8, 2, rows, 8192]``."""
    g = torch.Generator().manual_seed(700 + launch)
    return torch.randn(WORLD, 2, rows, HIDDEN, generator=g) * 1.5


def _shared_inputs(launch: int, rows: int, present):
    """The FP32 stream after attention ``h'`` (zero in the columns of ranks
    outside ``present``), the shared, post-FFN and next-input gains and the
    gate coefficients, the same on every rank."""
    g = torch.Generator().manual_seed(9100 + launch)
    hp = torch.randn(rows, HIDDEN, generator=g) * 30
    hp[:, standins.absent_columns(HIDDEN, OWNED, present)] = 0
    shared_gain = 1 + 0.2 * torch.randn(HIDDEN, generator=g)
    post_gain = 1 + 0.2 * torch.randn(HIDDEN, generator=g)
    scale = 4 * torch.randn(HIDDEN, generator=g)
    branch_coef = scale.sigmoid()
    stream_coef = (1 + branch_coef).sqrt() * (
        -0.5 * torch.nn.functional.softplus(scale)
    ).exp()
    next_gain = 1 + 0.2 * torch.randn(HIDDEN, generator=g)
    return hp, shared_gain, post_gain, branch_coef, stream_coef, next_gain


def _sums(partials: torch.Tensor, present) -> tuple[torch.Tensor, torch.Tensor]:
    """The joint FP32 all-reduce: shared and routed sums ``[rows, 8192]`` in
    rank order, zero in the absent ranks' columns (a zero-shard model)."""
    total = partials[0].clone()
    for p in range(1, WORLD):
        total = total + partials[p]
    total[:, :, standins.absent_columns(HIDDEN, OWNED, present)] = 0
    return total[0], total[1]


def _whole_rows(own_columns: torch.Tensor, present) -> torch.Tensor:
    """Every process's owned columns ``[rows, 1024]`` gathered into whole
    ``[rows, 8192]`` rows; the columns of ranks no process runs stay zero."""
    parts = [torch.empty_like(own_columns) for _ in range(dist.get_world_size())]
    dist.all_gather(parts, own_columns)
    whole = torch.zeros(own_columns.size(0), HIDDEN)
    for process, part in enumerate(parts):
        rank = process if present is None else present[process]
        whole[:, rank * OWNED : (rank + 1) * OWNED] = part
    return whole


def _worker(me: int, port: int, rows: int, present, blocks: int) -> None:
    torch.cuda.set_device(me)
    dist.init_process_group(
        "gloo",
        init_method=f"tcp://localhost:{port}",
        rank=me,
        world_size=WORLD if present is None else len(present),
        timeout=timedelta(seconds=300),
    )
    try:
        device = torch.device(f"cuda:{me}")
        ctx = get_or_create_context(heap_size=256 << 20)
        group = IrisGroup(ctx, dist.group.WORLD, me, device)
        plan = _plan(rows, blocks)
        scratch = ctx.zeros((plan.scratch_pairs,), dtype=torch.int64)
        if present is None:
            rank, model, bases = me, ALL, group.bases
        else:
            rank, model = present[me], present
            ghost = torch.zeros_like(scratch)
            bases = standins.peer_bases(group.bases, present, me, scratch, ghost)
        own = slice(rank * OWNED, (rank + 1) * OWNED)
        group.finish_prepare()
        for k in range(LAUNCHES):
            step = 7 + k
            copy = step & 1
            tag = launch_tag(step, 0)
            partials = _partials(k, rows)
            hp, shared_gain, post_gain, branch_coef, stream_coef, next_gain = (
                _shared_inputs(k, rows, model)
            )
            if present is not None:
                standins.standin_fill(
                    scratch,
                    plan,
                    present,
                    [(0, t) for t in range(rows)],
                    step,
                    0,
                    copy,
                    True,
                )
                # The absent ranks' columns of the next input: zero words (the
                # stand-ins write word regions only for Muse Spark's names).
                # Real peers' puts fill them; a host write could race those.
                for row in range(rows):
                    fill_words(
                        scratch,
                        plan,
                        "xnext",
                        torch.zeros(HIDDEN // 2, dtype=torch.int32, device=device),
                        row=row,
                        copy=copy,
                    )
            for row in range(rows):
                # red2: what every source rank put into this owner.
                fill(
                    scratch,
                    plan,
                    "red2",
                    partials[:, :, row, own]
                    .contiguous()
                    .view(torch.int32)
                    .reshape(-1)
                    .to(device),
                    tag,
                    row=row,
                    copy=copy,
                )
                fill(
                    scratch,
                    plan,
                    "hp",
                    hp[row, own].contiguous().view(torch.int32).to(device),
                    tag,
                    row=row,
                )
            h_out = torch.empty(rows, OWNED, device=device)
            boundary_kernel[(plan.grid,)](
                scratch,
                torch.full((1,), step, dtype=torch.int32, device=device),
                bases,
                h_out,
                shared_gain[own].to(device),
                post_gain[own].to(device),
                branch_coef[own].to(device),
                stream_coef[own].to(device),
                next_gain[own].to(device),
                plan.key,
                rank,
                num_warps=8,
                **extern_compile_options(),
            )
            torch.cuda.synchronize()
            # The peers' puts into this rank's next input land by the time
            # every rank's kernel is done.
            dist.barrier()
            shared, routed = _sums(partials, model)
            want_stream, want_next = (
                x.cpu()
                for x in rms_norm_gated_residual(
                    hp.to(device),
                    routed.to(device),
                    shared.to(device),
                    shared_gain.to(device),
                    post_gain.to(device),
                    branch_coef.to(device),
                    stream_coef.to(device),
                    next_gain.to(device),
                    EPS,
                )
            )
            # The reference's BF16 shared-norm output q and branch a: a mean
            # square summed in another order can flip either rounding by one
            # BF16 step, which the post-FFN norm and the gate carry into h''.
            s = shared.to(torch.bfloat16).float()
            q = (
                shared_gain * (torch.rsqrt(s.square().mean(-1, keepdim=True) + EPS) * s)
            ).to(torch.bfloat16)
            a = (routed.to(torch.bfloat16).float() + q.float()).to(torch.bfloat16)
            inv = torch.rsqrt(a.float().square().mean(-1, keepdim=True) + EPS)
            term = (branch_coef * post_gain * inv * a.float()).abs()
            size = term + (stream_coef * hp).abs()
            step_carried = (
                (branch_coef * post_gain * inv).abs()
                * 2**-7
                * (a.float().abs() + q.float().abs())
            )
            bound = step_carried + 2**-20 * size
            got_stream = _whole_rows(h_out.cpu(), present)
            err = (got_stream[:, own] - want_stream[:, own]).abs()
            assert torch.all(err <= bound[:, own]), float((err / bound[:, own]).max())
            got_next = torch.stack(
                [
                    words(scratch, plan, "xnext", HIDDEN // 2, row=row, copy=copy)
                    .view(torch.bfloat16)
                    .cpu()
                    for row in range(rows)
                ]
            )
            for row in range(rows):
                payloads(
                    scratch,
                    plan,
                    "nflag",
                    WORLD * ffn_boundary.TASKS,
                    tag,
                    row=row,
                    copy=copy,
                )
            # Self-consistency: the next input is the next norm of the
            # stage's own h'', up to one BF16 step.
            own_next = torch.nn.functional.rms_norm(
                got_stream, (HIDDEN,), next_gain, EPS
            ).to(torch.bfloat16)
            close = (
                own_next.float() - got_next.float()
            ).abs() <= 2**-7 * own_next.float().abs()
            assert torch.all(close), int((~close).sum())
            carried = next_gain.abs() * torch.rsqrt(
                want_stream.square().mean(-1, keepdim=True) + EPS
            )
            next_bound = 2**-7 * want_next.float().abs() + carried * bound
            err = (got_next.float() - want_next.float()).abs()
            assert torch.all(err[:, own] <= next_bound[:, own]), float(
                (err[:, own] / next_bound[:, own]).max()
            )
            absent = standins.absent_columns(HIDDEN, OWNED, model)
            assert not got_next[:, absent].float().any()
            dist.barrier()
    finally:
        dist.destroy_process_group()


def _port() -> int:
    with socket.socket() as sock:
        sock.bind(("", 0))
        return sock.getsockname()[1]


# Two column blocks a task: the tiling of launches past 32 rows.
@pytest.mark.parametrize("rows,blocks", [(7, 1), (14, 1), (14, 2)])
def test_ffn_boundary_across_ranks(rows: int, blocks: int):
    if torch.cuda.device_count() < WORLD:
        pytest.skip(f"requires {WORLD} GPUs")
    mp.spawn(_worker, args=(_port(), rows, None, blocks), nprocs=WORLD, join=True)


@pytest.mark.parametrize("rank", [0, 5])
@pytest.mark.parametrize("rows", [7, 14])
def test_ffn_boundary_on_one_gpu(rows: int, rank: int):
    """One rank program in a zero-shard model whose seven other ranks put
    exactly zero for their own columns (the host writes it); the AR2/AR3
    partials of all eight sources are real."""
    if torch.cuda.device_count() < 1:
        pytest.skip("requires a GPU")
    mp.spawn(_worker, args=(_port(), rows, (rank,), 1), nprocs=1, join=True)
