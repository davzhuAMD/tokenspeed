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
"""Ergo attention boundary stages (AR1, post-attention norm, gated residual,
FFN-input norm) against the regular path's ``rms_norm_gated_residual``."""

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
from monokernel_testing import fill, payloads, words  # noqa: E402
from tokenspeed_kernel.ops.communication._iris import (  # noqa: E402
    IrisGroup,
    get_or_create_context,
)
from tokenspeed_kernel.ops.residual import rms_norm_gated_residual  # noqa: E402
from tokenspeed_kernel_amd._extern import extern_compile_options  # noqa: E402
from tokenspeed_kernel_amd._triton import gl, gluon  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.monokernel import mailbox, schedule  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.monokernel.ergo import (  # noqa: E402
    attn_boundary,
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
    h,
    post_gain,
    branch_coef,
    stream_coef,
    ffn_gain,
    PLAN: gl.constexpr,
    RANK: gl.constexpr,
):
    peers = mailbox.load_peers(bases, RANK, gl.load(step) & 1, 8)
    mb = mailbox.Mailbox(scratch, mailbox.launch_tag(step, 0), PLAN, None, peers)
    task, active = schedule.stage_task(PLAN, "bnd1")
    if active:
        attn_boundary.boundary_stages(
            mb, task, h, post_gain, branch_coef, stream_coef, ffn_gain, RANK
        )


def _plan(rows: int, blocks: int) -> Plan:
    return Plan(
        grid=256,
        stages=attn_boundary.stages({"bnd": 0}, rows, blocks),
        regions=attn_boundary.regions(),
        rows=rows,
        chain=rows,
        external=("red",),
        world=WORLD,
        peers=attn_boundary.PEERS,
        flags=attn_boundary.FLAGS,
    )


def _partials(launch: int, rows: int) -> torch.Tensor:
    """Every rank's BF16 o_proj partial ``[8, rows, 8192]`` of the launch."""
    g = torch.Generator().manual_seed(500 + launch)
    return (torch.randn(WORLD, rows, HIDDEN, generator=g) * 2).to(torch.bfloat16)


def _shared_inputs(launch: int, rows: int, present):
    """The FP32 stream ``h`` (zero in the columns of ranks outside
    ``present``), the post-attention gain, the gate coefficients and the
    FFN-input gain, the same on every rank."""
    g = torch.Generator().manual_seed(9000 + launch)
    h = torch.randn(rows, HIDDEN, generator=g) * 30
    h[:, standins.absent_columns(HIDDEN, OWNED, present)] = 0
    post_gain = 1 + 0.2 * torch.randn(HIDDEN, generator=g)
    scale = 4 * torch.randn(HIDDEN, generator=g)
    branch_coef = scale.sigmoid()
    stream_coef = (1 + branch_coef).sqrt() * (
        -0.5 * torch.nn.functional.softplus(scale)
    ).exp()
    ffn_gain = 1 + 0.2 * torch.randn(HIDDEN, generator=g)
    return h, post_gain, branch_coef, stream_coef, ffn_gain


def _reduced(partials: torch.Tensor, present) -> torch.Tensor:
    """The all-reduced BF16 branch ``[rows, 8192]``: the 8 partials summed in
    rank order in FP32, rounded once; zero in the absent ranks' columns (a
    zero-shard model, whose absent owners publish nothing else)."""
    total = partials[0].float()
    for p in range(1, WORLD):
        total = total + partials[p].float()
    b = total.to(torch.bfloat16)
    b[:, standins.absent_columns(HIDDEN, OWNED, present)] = 0
    return b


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
    """``present``: None for the whole TP8 group, one process a rank; or the
    rank programs that run (process ``me`` runs ``present[me]``) in a
    zero-shard model whose other ranks' puts the host writes."""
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
            h, post_gain, branch_coef, stream_coef, ffn_gain = _shared_inputs(
                k, rows, model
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
            # red: what every source rank's o_proj stage put into this owner.
            for row in range(rows):
                fill(
                    scratch,
                    plan,
                    "red",
                    partials[:, row, own]
                    .contiguous()
                    .view(torch.int32)
                    .reshape(-1)
                    .to(device),
                    tag,
                    row=row,
                    copy=copy,
                )
            boundary_kernel[(plan.grid,)](
                scratch,
                torch.full((1,), step, dtype=torch.int32, device=device),
                bases,
                h[:, own].contiguous().to(device),
                post_gain[own].to(device),
                branch_coef[own].to(device),
                stream_coef[own].to(device),
                ffn_gain[own].to(device),
                plan.key,
                rank,
                num_warps=8,
                **extern_compile_options(),
            )
            torch.cuda.synchronize()
            # The peers' puts into this rank's next input land by the time
            # every rank's kernel is done.
            dist.barrier()
            b = _reduced(partials, model)
            want_stream, want_next = rms_norm_gated_residual(
                h.to(device),
                b.to(device),
                None,
                None,
                post_gain.to(device),
                branch_coef.to(device),
                stream_coef.to(device),
                ffn_gain.to(device),
                EPS,
            )
            want_stream, want_next = want_stream.cpu(), want_next.cpu()
            # Size of h''s two terms: where they cancel, the FP32 roundings
            # and the reordered mean square are an absolute error at that size.
            rstd = torch.rsqrt(b.float().square().mean(-1, keepdim=True) + EPS)
            size = (branch_coef * post_gain * rstd * b.float()).abs() + (
                stream_coef * h
            ).abs()
            got_stream = _whole_rows(
                torch.stack(
                    [
                        payloads(scratch, plan, "hp", OWNED, tag, row=row)
                        .view(torch.float32)
                        .cpu()
                        for row in range(rows)
                    ]
                ),
                present,
            )
            err = (got_stream[:, own] - want_stream[:, own]).abs()
            assert torch.all(err <= 2**-20 * size[:, own] + 1e-30), float(
                (err / size[:, own]).max()
            )
            # The whole FFN input every rank holds: this rank's columns from
            # its own tasks, the absent ranks' (zero) from their stand-ins.
            got_next = torch.stack(
                [
                    words(scratch, plan, "xin", HIDDEN // 2, row=row, copy=copy)
                    .view(torch.bfloat16)
                    .cpu()
                    for row in range(rows)
                ]
            )
            for row in range(rows):
                payloads(
                    scratch,
                    plan,
                    "xflag",
                    WORLD * attn_boundary.TASKS,
                    tag,
                    row=row,
                    copy=copy,
                )
            # Self-consistency: the next input is the FFN norm of the
            # stage's own h' (over the whole row; the absent columns are
            # zero), up to one BF16 step from the order of its mean square.
            own_next = torch.nn.functional.rms_norm(
                got_stream, (HIDDEN,), ffn_gain, EPS
            ).to(torch.bfloat16)
            steps = (
                own_next.float() - got_next.float()
            ).abs() <= 2**-7 * own_next.float().abs()
            assert torch.all(steps), int((~steps).sum())
            # Against the regular path: one BF16 step, plus h''s absolute
            # error carried through the FFN norm.
            carried = ffn_gain.abs() * torch.rsqrt(
                want_stream.square().mean(-1, keepdim=True) + EPS
            )
            bound = 2**-7 * want_next.float().abs() + carried * 2**-20 * size
            err = (got_next.float() - want_next.float()).abs()
            assert torch.all(err[:, own] <= bound[:, own]), float(
                (err[:, own] / bound[:, own]).max()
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
def test_attention_boundary_across_ranks(rows: int, blocks: int):
    if torch.cuda.device_count() < WORLD:
        pytest.skip(f"requires {WORLD} GPUs")
    mp.spawn(_worker, args=(_port(), rows, None, blocks), nprocs=WORLD, join=True)


@pytest.mark.parametrize("rank", [0, 5])
@pytest.mark.parametrize("rows", [7, 14])
def test_attention_boundary_on_one_gpu(rows: int, rank: int):
    """One rank program in a zero-shard model whose seven other ranks put
    exactly zero for their own columns (the host writes it). The red
    partials of all eight sources are real, so the rank-order AR1 sum of
    the owned columns is checked in full."""
    if torch.cuda.device_count() < 1:
        pytest.skip("requires a GPU")
    mp.spawn(_worker, args=(_port(), rows, (rank,), 1), nprocs=1, join=True)
