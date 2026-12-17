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

"""Ergo o_proj stage on one GPU, against the regular path's decode GEMM.

Eight mailbox buffers on one GPU stand in for the eight ranks' heaps: rank
``r``'s heap base is its buffer's address, so a put to rank ``r`` lands in
buffer ``r``. A rank program then fills every owner's ``red`` slot of its
own rank, which the test reads back.
"""

from __future__ import annotations

import pytest
import torch
from utils import assert_no_triton_compile, is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

from monokernel_testing import fill  # noqa: E402
from tokenspeed_kernel.ops.gemm import mm  # noqa: E402
from tokenspeed_kernel_amd._extern import extern_compile_options  # noqa: E402
from tokenspeed_kernel_amd._triton import gl, gluon  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.monokernel import mailbox, schedule  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.monokernel.ergo import oproj  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import (  # noqa: E402
    Plan,
    launch_tag,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.weights import (  # noqa: E402
    bf16_tiles,
)

WORLD, HIDDEN, ATTN, OWNED = 8, 8192, 1024, 1024
VERIFY_ROWS = 7  # one DSpark-6 verify: a request's 7 consecutive rows


@gluon.jit
def oproj_kernel(scratch, step, bases, w, PLAN: gl.constexpr, RANK: gl.constexpr):
    peers = mailbox.load_peers(bases, RANK, gl.load(step) & 1, 8)
    mb = mailbox.Mailbox(scratch, mailbox.launch_tag(step, 0), PLAN, None, peers)
    task, active = schedule.stage_task(PLAN, "oproj")
    if active:
        oproj.oproj_stage(mb, task, w, RANK, "oproj")


def oproj_plan(rows: int) -> Plan:
    """A launch of the oproj stage alone, the attention output ``z`` filled by the host."""
    return Plan(
        grid=int(oproj.OPROJ_TASKS),
        stages=oproj.stages(0),
        regions=(("z", ATTN // 2),) + oproj.regions(),
        rows=rows,
        chain=VERIFY_ROWS if rows % VERIFY_ROWS == 0 else 1,
        external=("z",),
        world=WORLD,
        peers=oproj.PEERS,
    )


class StandInRanks:
    """Eight rank mailboxes on one GPU (see the module docstring)."""

    def __init__(self, plan: Plan, device: torch.device):
        self.plan = plan
        self.scratch = torch.zeros(
            (WORLD, plan.scratch_pairs), dtype=torch.int64, device=device
        )
        self.bases = torch.tensor(
            [self.scratch[r].data_ptr() for r in range(WORLD)],
            dtype=torch.int64,
            device=device,
        )

    def fill_z(self, rank: int, z: torch.Tensor, step: int) -> None:
        for row in range(z.shape[0]):
            fill(
                self.scratch[rank],
                self.plan,
                "z",
                z[row].contiguous().view(torch.int32),
                launch_tag(step, 0),
                row=row,
            )

    def launch(self, rank: int, w_tiles: torch.Tensor, step: torch.Tensor) -> None:
        oproj_kernel[(self.plan.grid,)](
            self.scratch[rank],
            step,
            self.bases,
            w_tiles,
            self.plan.key,
            rank,
            num_warps=8,
            **extern_compile_options(),
        )

    def red(self, owner: int, source: int, row: int, step: int) -> torch.Tensor:
        """BF16 ``[1024]``: the partial that rank ``source`` put into rank
        ``owner``'s ``red`` slot for ``row``, after checking its tags."""
        plan = self.plan
        copy = step & 1
        start = (
            plan.offset("red")
            + (copy * plan.peer_copy("red") if copy else 0)
            + row * plan.row_pairs
            + source * (OWNED // 2)
        )
        pairs = self.scratch[owner, start : start + OWNED // 2]
        assert torch.all((pairs >> 32) == launch_tag(step, 0)), (owner, source, row)
        return (pairs & 0xFFFFFFFF).to(torch.int32).view(torch.bfloat16)


def _rank_inputs(rank: int, launch: int, rows: int):
    g = torch.Generator().manual_seed(100 * launch + rank)
    z = torch.randn(rows, ATTN, generator=g).to(torch.bfloat16)
    w = (torch.randn(HIDDEN, ATTN, generator=g) / ATTN**0.5).to(torch.bfloat16)
    return z.cuda(), w.cuda()


@pytest.mark.parametrize("rows", [1, 7, 14, 16])
def test_oproj_puts_the_regular_bf16_partial_into_every_owner(rows: int):
    """Two rank programs (0 and 5) over two launches: every owner's ``red``
    slot of the rank holds that owner's 1024 columns of the BF16 partial.

    The regular path's decode GEMM (``mm``, BF16 out) runs one FP32 chain
    over K; the stage splits K over two waves and adds the halves in a
    fixed order. Each rounds its own FP32 sum to BF16 once, so the two differ
    by at most one BF16 step (2^-7 of the value), plus FP32 reordering.
    """
    plan = oproj_plan(rows)
    ranks = StandInRanks(plan, torch.device("cuda"))
    for launch in range(2):
        step = 7 + launch
        step_t = torch.full((1,), step, dtype=torch.int32, device="cuda")
        for rank in (0, 5):
            z, w = _rank_inputs(rank, launch, rows)
            ranks.fill_z(rank, z, step)
            ranks.launch(rank, bf16_tiles(w), step_t)
            torch.cuda.synchronize()
            want = mm(z, w)  # the regular path's o_proj partial, BF16
            spread = z.float().abs() @ w.float().abs().T
            for owner in range(WORLD):
                own = slice(owner * OWNED, (owner + 1) * OWNED)
                for row in range(rows):
                    got = ranks.red(owner, rank, row, step).float()
                    ref = want[row, own].float()
                    bound = 2**-7 * ref.abs() + 2**-20 * spread[row, own]
                    err = (got - ref).abs()
                    assert torch.all(err <= bound), float((err / bound).max())


def test_oproj_relaunch_does_not_recompile():
    """The step and the inputs are runtime values: relaunching a plan with
    new inputs and a new step reuses its binary."""
    plan = oproj_plan(7)
    ranks = StandInRanks(plan, torch.device("cuda"))
    z, w = _rank_inputs(3, 0, 7)
    tiles = bf16_tiles(w)
    ranks.fill_z(3, z, 9)
    ranks.launch(3, tiles, torch.full((1,), 9, dtype=torch.int32, device="cuda"))
    z2, _ = _rank_inputs(3, 1, 7)
    ranks.fill_z(3, z2, 10)
    with assert_no_triton_compile(oproj_kernel):
        ranks.launch(3, tiles, torch.full((1,), 10, dtype=torch.int32, device="cuda"))
        torch.cuda.synchronize()
