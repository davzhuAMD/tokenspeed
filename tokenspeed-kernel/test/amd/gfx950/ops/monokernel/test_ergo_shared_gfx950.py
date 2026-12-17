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

"""Ergo shared-expert stages on one GPU, against the regular path.

Eight mailbox buffers on one GPU stand in for the eight ranks' heaps, as in
``test_ergo_oproj_gfx950.py``. A rank program fills every owner's ``red2``
(kind 0) slot of its own rank with the regular path's unrounded FP32 partial
``mm(h, w_down, out_dtype=FP32)``.
"""

from __future__ import annotations

import pytest
import torch
from utils import assert_no_triton_compile, is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

from monokernel_testing import fill, payloads  # noqa: E402
from tokenspeed_kernel.ops.activation import relu2  # noqa: E402
from tokenspeed_kernel.ops.gemm import mm  # noqa: E402
from tokenspeed_kernel_amd._extern import extern_compile_options  # noqa: E402
from tokenspeed_kernel_amd._triton import gl, gluon  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.monokernel import mailbox, schedule  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.monokernel.ergo import shared  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import (  # noqa: E402
    Plan,
    launch_tag,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.weights import (  # noqa: E402
    bf16_tiles,
)

WORLD, HIDDEN, SHARED_OWNED, OWNED, KINDS = 8, 8192, 1024, 1024, 2
VERIFY_ROWS = 7  # one DSpark-6 verify


@gluon.jit
def shd_kernel(scratch, step, bases, w, PLAN: gl.constexpr, RANK: gl.constexpr):
    peers = mailbox.load_peers(bases, RANK, gl.load(step) & 1, 8)
    mb = mailbox.Mailbox(scratch, mailbox.launch_tag(step, 0), PLAN, None, peers)
    task, active = schedule.stage_task(PLAN, "shd")
    if active:
        shared.shd_stage(mb, task, w, RANK, "shd")


@gluon.jit
def shared_kernel(
    scratch, step, bases, w_up, w_down, PLAN: gl.constexpr, RANK: gl.constexpr
):
    peers = mailbox.load_peers(bases, RANK, gl.load(step) & 1, 8)
    mb = mailbox.Mailbox(scratch, mailbox.launch_tag(step, 0), PLAN, None, peers)
    task, active = schedule.stage_task(PLAN, "shu")
    if active:
        shared.shu_stage(mb, task, w_up, "shu")
    task, active = schedule.stage_task(PLAN, "sha")
    if active:
        shared.sha_stage(mb, task, "sha")
    task, active = schedule.stage_task(PLAN, "shd")
    if active:
        shared.shd_stage(mb, task, w_down, RANK, "shd")


def shared_plan(rows: int) -> Plan:
    """Shu, sha and shd, the FFN input ``x`` filled by the host."""
    return Plan(
        grid=int(shared.UP_TASKS),
        stages=shared.stages(0, rows),
        regions=(("x", HIDDEN // 2),) + shared.regions(),
        rows=rows,
        chain=VERIFY_ROWS if rows % VERIFY_ROWS == 0 else 1,
        external=("x",),
        world=WORLD,
        peers=shared.PEERS,
    )


def shd_plan(rows: int) -> Plan:
    """The shd stage alone, the ReLU^2 activations ``sh`` filled by the host."""
    return Plan(
        grid=int(shared.DOWN_TASKS),
        stages=shared.down_stages(0),
        regions=shared.regions(),
        rows=rows,
        chain=VERIFY_ROWS if rows % VERIFY_ROWS == 0 else 1,
        external=("sh",),
        world=WORLD,
        peers=shared.PEERS,
    )


def _rank_inputs(rank: int, launch: int, rows: int):
    g = torch.Generator().manual_seed(300 * launch + rank)
    # ReLU^2 activations: non-negative BF16 values.
    h = torch.relu(torch.randn(rows, SHARED_OWNED, generator=g)).square()
    w = torch.randn(HIDDEN, SHARED_OWNED, generator=g) / SHARED_OWNED**0.5
    return h.to(torch.bfloat16).cuda(), w.to(torch.bfloat16).cuda()


@pytest.mark.parametrize("rows", [1, 7, 14, 16])
def test_shd_puts_the_regular_fp32_partial_into_every_owner(rows: int):
    """Rank programs 0 and 5 over two launches. Each owner's ``red2`` kind-0
    slot of the rank holds that owner's 1024 columns of the FP32 partial,
    within FP32 reordering. The stage splits K over two waves; the regular
    GEMM runs one chain."""
    plan = shd_plan(rows)
    scratch = torch.zeros((WORLD, plan.scratch_pairs), dtype=torch.int64, device="cuda")
    bases = torch.tensor(
        [scratch[r].data_ptr() for r in range(WORLD)], dtype=torch.int64, device="cuda"
    )
    for launch in range(2):
        step = 7 + launch
        tag = launch_tag(step, 0)
        step_t = torch.full((1,), step, dtype=torch.int32, device="cuda")
        for rank in (0, 5):
            h, w = _rank_inputs(rank, launch, rows)
            for row in range(rows):
                fill(
                    scratch[rank],
                    plan,
                    "sh",
                    h[row].contiguous().view(torch.int32),
                    tag,
                    row=row,
                )
            shd_kernel[(plan.grid,)](
                scratch[rank],
                step_t,
                bases,
                bf16_tiles(w),
                plan.key,
                rank,
                num_warps=8,
                **extern_compile_options(),
            )
            torch.cuda.synchronize()
            want = mm(h, w, out_dtype=torch.float32)
            spread = h.float().abs() @ w.float().abs().T
            copy = step & 1
            for owner in range(WORLD):
                own = slice(owner * OWNED, (owner + 1) * OWNED)
                for row in range(rows):
                    start = (
                        plan.offset("red2")
                        + (copy * plan.peer_copy("red2") if copy else 0)
                        + row * plan.row_pairs
                        + (rank * KINDS + 0) * OWNED
                    )
                    pairs = scratch[owner, start : start + OWNED]
                    assert torch.all((pairs >> 32) == tag), (owner, rank, row)
                    got = (pairs & 0xFFFFFFFF).to(torch.int32).view(torch.float32)
                    err = (got - want[row, own]).abs()
                    assert torch.all(err <= 2**-16 * spread[row, own]), float(err.max())


def test_shd_relaunch_does_not_recompile():
    plan = shd_plan(7)
    scratch = torch.zeros((WORLD, plan.scratch_pairs), dtype=torch.int64, device="cuda")
    bases = torch.tensor(
        [scratch[r].data_ptr() for r in range(WORLD)], dtype=torch.int64, device="cuda"
    )
    h, w = _rank_inputs(2, 0, 7)
    tiles = bf16_tiles(w)

    def launch(step: int):
        for row in range(7):
            fill(
                scratch[2],
                plan,
                "sh",
                h[row].contiguous().view(torch.int32),
                launch_tag(step, 0),
                row=row,
            )
        shd_kernel[(plan.grid,)](
            scratch[2],
            torch.full((1,), step, dtype=torch.int32, device="cuda"),
            bases,
            tiles,
            plan.key,
            2,
            num_warps=8,
            **extern_compile_options(),
        )

    launch(9)
    with assert_no_triton_compile(shd_kernel):
        launch(10)
        torch.cuda.synchronize()


@pytest.mark.parametrize("rows", [1, 7, 14, 16])
def test_shared_expert_matches_the_regular_up_relu2_down(rows: int):
    """Shu, sha and shd in one launch of rank program 3:

    - the up projection's slice sums match ``mm(x, w_up, out_dtype=FP32)``
      within FP32 reordering;
    - ``sh`` is bit for bit the regular rounding (BF16 up output, then
      ``relu2``) of those sums;
    - ``sh`` is within the regular chain's ``relu2(mm(x, w_up))`` up to one
      BF16 step of the up output, squared;
    - the down partial is the regular FP32 down projection of ``sh``.
    """
    rank = 3
    plan = shared_plan(rows)
    scratch = torch.zeros((WORLD, plan.scratch_pairs), dtype=torch.int64, device="cuda")
    bases = torch.tensor(
        [scratch[r].data_ptr() for r in range(WORLD)], dtype=torch.int64, device="cuda"
    )
    for launch in range(2):
        step = 7 + launch
        tag = launch_tag(step, 0)
        g = torch.Generator().manual_seed(500 + launch)
        x = torch.randn(rows, HIDDEN, generator=g).to(torch.bfloat16).cuda()
        w_up = (
            (torch.randn(SHARED_OWNED, HIDDEN, generator=g) / HIDDEN**0.5)
            .to(torch.bfloat16)
            .cuda()
        )
        _, w_down = _rank_inputs(rank, launch, rows)
        for row in range(rows):
            fill(
                scratch[rank],
                plan,
                "x",
                x[row].contiguous().view(torch.int32),
                tag,
                row=row,
            )
        shared_kernel[(plan.grid,)](
            scratch[rank],
            torch.full((1,), step, dtype=torch.int32, device="cuda"),
            bases,
            bf16_tiles(w_up),
            bf16_tiles(w_down),
            plan.key,
            rank,
            num_warps=8,
            **extern_compile_options(),
        )
        torch.cuda.synchronize()
        want_up = mm(x, w_up, out_dtype=torch.float32)
        up_spread = x.float().abs() @ w_up.float().abs().T
        regular_h = relu2(
            mm(x, w_up),
            torch.empty(rows, SHARED_OWNED, dtype=torch.bfloat16, device="cuda"),
            fp8_scale=None,
        )
        sh = torch.stack(
            [
                payloads(
                    scratch[rank], plan, "sh", SHARED_OWNED // 2, tag, row=row
                ).view(torch.bfloat16)
                for row in range(rows)
            ]
        )
        for row in range(rows):
            parts = (
                payloads(scratch[rank], plan, "su", 8 * SHARED_OWNED, tag, row=row)
                .view(torch.float32)
                .view(8, SHARED_OWNED)
            )
            u = parts[0].clone()
            for p in range(1, 8):
                u = u + parts[p]
            err = (u - want_up[row]).abs()
            assert torch.all(err <= 2**-14 * up_spread[row]), float(err.max())
            own_h = torch.relu(u.to(torch.bfloat16).float()).square().to(torch.bfloat16)
            assert torch.equal(sh[row], own_h)
        torch.testing.assert_close(sh.float(), regular_h.float(), rtol=2**-5, atol=1e-6)
        want_down = mm(sh, w_down, out_dtype=torch.float32)
        spread = sh.float().abs() @ w_down.float().abs().T
        copy = step & 1
        for owner in range(WORLD):
            own = slice(owner * OWNED, (owner + 1) * OWNED)
            for row in range(rows):
                start = (
                    plan.offset("red2")
                    + (copy * plan.peer_copy("red2") if copy else 0)
                    + row * plan.row_pairs
                    + (rank * KINDS + 0) * OWNED
                )
                pairs = scratch[owner, start : start + OWNED]
                assert torch.all((pairs >> 32) == tag), (owner, row)
                got = (pairs & 0xFFFFFFFF).to(torch.int32).view(torch.float32)
                err = (got - want_down[row, own]).abs()
                assert torch.all(err <= 2**-16 * spread[row, own]), float(err.max())
