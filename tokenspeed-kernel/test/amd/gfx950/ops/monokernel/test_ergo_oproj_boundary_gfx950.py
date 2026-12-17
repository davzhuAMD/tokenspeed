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

"""Ergo o_proj and attention boundary stages in one launch on 8 ranks.

Each rank's o_proj stage puts its BF16 partial of every owner's columns into
the owner's ``red`` (AR1 as a reduce-scatter); the boundary stages sum them in
rank order and finish the post-attention norm, gated residual and FFN-input
norm. Checked in two parts: the partials each owner received against the
regular decode GEMM (``mm``), and the boundary against
``rms_norm_gated_residual`` of exactly those partials."""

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

from monokernel_testing import fill, payloads, words  # noqa: E402
from tokenspeed_kernel.ops.communication._iris import (  # noqa: E402
    IrisGroup,
    get_or_create_context,
)
from tokenspeed_kernel.ops.gemm import mm  # noqa: E402
from tokenspeed_kernel.ops.residual import rms_norm_gated_residual  # noqa: E402
from tokenspeed_kernel_amd._extern import extern_compile_options  # noqa: E402
from tokenspeed_kernel_amd._triton import gl, gluon  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.monokernel import mailbox, schedule  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.monokernel.ergo import (  # noqa: E402
    attn_boundary,
    oproj,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import (  # noqa: E402
    Plan,
    launch_tag,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.weights import (  # noqa: E402
    bf16_tiles,
)

WORLD, HIDDEN, ATTN, OWNED, EPS = 8, 8192, 1024, 1024, 1e-12
LAUNCHES = 2


@gluon.jit
def oproj_boundary_kernel(
    scratch,
    step,
    bases,
    w,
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
    task, active = schedule.stage_task(PLAN, "oproj")
    if active:
        oproj.oproj_stage(mb, task, w, RANK, "oproj")
    task, active = schedule.stage_task(PLAN, "bnd1")
    if active:
        attn_boundary.boundary_stages(
            mb, task, h, post_gain, branch_coef, stream_coef, ffn_gain, RANK
        )


def _plan(rows: int) -> Plan:
    """o_proj on CTAs 0-127, the boundary tasks after them. Both modules
    declare ``red`` in the same layout; the plan declares it once."""
    boundary_regions = tuple(r for r in attn_boundary.regions() if r[0] != "red")
    return Plan(
        grid=256,
        stages=oproj.stages(0)
        + attn_boundary.stages({"bnd": int(oproj.OPROJ_TASKS)}, rows),
        regions=(("z", ATTN // 2),) + oproj.regions() + boundary_regions,
        rows=rows,
        chain=rows,
        external=("z",),
        world=WORLD,
        peers=attn_boundary.PEERS,
        flags=attn_boundary.FLAGS,
    )


def _rank_inputs(launch: int, rank: int, rows: int):
    """Rank ``rank``'s attention output ``z`` and its o_proj slice."""
    g = torch.Generator().manual_seed(100 * launch + rank)
    z = torch.randn(rows, ATTN, generator=g).to(torch.bfloat16)
    w = (torch.randn(HIDDEN, ATTN, generator=g) / ATTN**0.5).to(torch.bfloat16)
    return z, w


def _shared_inputs(launch: int, rows: int):
    """The FP32 stream ``h``, the post-attention gain, the gate coefficients
    and the FFN-input gain, the same on every rank."""
    g = torch.Generator().manual_seed(9000 + launch)
    h = torch.randn(rows, HIDDEN, generator=g) * 4
    post_gain = 1 + 0.2 * torch.randn(HIDDEN, generator=g)
    scale = 4 * torch.randn(HIDDEN, generator=g)
    branch_coef = scale.sigmoid()
    stream_coef = (1 + branch_coef).sqrt() * (
        -0.5 * torch.nn.functional.softplus(scale)
    ).exp()
    ffn_gain = 1 + 0.2 * torch.randn(HIDDEN, generator=g)
    return h, post_gain, branch_coef, stream_coef, ffn_gain


def _gather(t: torch.Tensor) -> torch.Tensor:
    """Every process's CPU tensor ``t``, stacked by rank."""
    parts = [torch.empty_like(t) for _ in range(dist.get_world_size())]
    dist.all_gather(parts, t.contiguous())
    return torch.stack(parts)


def _worker(me: int, port: int, rows: int) -> None:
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
        own = slice(me * OWNED, (me + 1) * OWNED)
        for k in range(LAUNCHES):
            step = 7 + k
            copy = step & 1
            tag = launch_tag(step, 0)
            z, w = _rank_inputs(k, me, rows)
            h, post_gain, branch_coef, stream_coef, ffn_gain = _shared_inputs(k, rows)
            for row in range(rows):
                fill(
                    scratch,
                    plan,
                    "z",
                    z[row].contiguous().view(torch.int32).to(device),
                    tag,
                    row=row,
                )
            w_dev = w.to(device)
            oproj_boundary_kernel[(plan.grid,)](
                scratch,
                torch.full((1,), step, dtype=torch.int32, device=device),
                group.bases,
                bf16_tiles(w_dev),
                h[:, own].contiguous().to(device),
                post_gain[own].to(device),
                branch_coef[own].to(device),
                stream_coef[own].to(device),
                ffn_gain[own].to(device),
                plan.key,
                me,
                num_warps=8,
                **extern_compile_options(),
            )
            torch.cuda.synchronize()
            dist.barrier()
            # The partials this rank received for its columns, by source.
            got_red = torch.stack(
                [
                    payloads(
                        scratch,
                        plan,
                        "red",
                        WORLD * OWNED // 2,
                        tag,
                        row=row,
                        copy=copy,
                    )
                    .view(torch.bfloat16)
                    .cpu()
                    .reshape(WORLD, OWNED)
                    for row in range(rows)
                ],
                dim=1,
            )
            # [owner, source, rows, OWNED] -> every source's whole partial.
            received = _gather(got_red)
            parts = torch.cat([received[o] for o in range(WORLD)], dim=-1)
            # 1. The partials against the regular decode GEMM, BF16.
            want_parts = _gather(mm(z.to(device), w_dev).cpu())
            spread = _gather(z.float().abs() @ w.float().abs().T)
            bound = 2**-7 * want_parts.float().abs() + 2**-20 * spread
            err = (parts.float() - want_parts.float()).abs()
            assert torch.all(err <= bound), float((err / bound).max())
            # 2. The boundary against the regular path on exactly those
            # partials: AR1 in rank order, then rms_norm_gated_residual.
            total = parts[0].float()
            for p in range(1, WORLD):
                total = total + parts[p].float()
            b = total.to(torch.bfloat16)
            want_stream, want_next = (
                x.cpu()
                for x in rms_norm_gated_residual(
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
            )
            rstd = torch.rsqrt(b.float().square().mean(-1, keepdim=True) + EPS)
            size = (branch_coef * post_gain * rstd * b.float()).abs() + (
                stream_coef * h
            ).abs()
            own_stream = torch.stack(
                [
                    payloads(scratch, plan, "hp", OWNED, tag, row=row)
                    .view(torch.float32)
                    .cpu()
                    for row in range(rows)
                ]
            )
            got_stream = torch.cat(list(_gather(own_stream)), dim=-1)
            err = (got_stream - want_stream).abs()
            assert torch.all(err <= 2**-20 * size + 1e-30), float((err / size).max())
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
            # Self-consistency: the FFN norm of the stage's own whole h'.
            own_next = torch.nn.functional.rms_norm(
                got_stream, (HIDDEN,), ffn_gain, EPS
            ).to(torch.bfloat16)
            steps = (
                own_next.float() - got_next.float()
            ).abs() <= 2**-7 * own_next.float().abs()
            assert torch.all(steps), int((~steps).sum())
            carried = ffn_gain.abs() * torch.rsqrt(
                want_stream.square().mean(-1, keepdim=True) + EPS
            )
            bound = 2**-7 * want_next.float().abs() + carried * 2**-20 * size
            err = (got_next.float() - want_next.float()).abs()
            assert torch.all(err <= bound), float((err / bound).max())
            dist.barrier()
    finally:
        dist.destroy_process_group()


def _port() -> int:
    with socket.socket() as sock:
        sock.bind(("", 0))
        return sock.getsockname()[1]


@pytest.mark.parametrize("rows", [7])
def test_oproj_and_attention_boundary_in_one_launch(rows: int):
    if torch.cuda.device_count() < WORLD:
        pytest.skip(f"requires {WORLD} GPUs")
    mp.spawn(_worker, args=(_port(), rows), nprocs=WORLD, join=True)
