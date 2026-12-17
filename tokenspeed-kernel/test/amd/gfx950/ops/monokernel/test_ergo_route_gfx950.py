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

"""Ergo route stages (router GEMV, top-8) on one GPU, against the regular path.

The regular path computes ``mm(x, gate, out_dtype=FP32)`` and then
``sigmoid_bias_topk_fp32``. The stages' logits are FP32 sums in another
order, so they match the regular GEMM's within FP32 reordering. The top-8 is
checked bit for bit against ``sigmoid_bias_topk_fp32`` on the stages' own
logits, and the expert ids against the whole regular path.
"""

from __future__ import annotations

import math

import pytest
import torch
from utils import assert_no_triton_compile, is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

import ergo_standins as standins  # noqa: E402
from monokernel_testing import payloads  # noqa: E402
from tokenspeed_kernel.ops.gemm import mm  # noqa: E402
from tokenspeed_kernel.ops.moe import sigmoid_bias_topk_fp32  # noqa: E402
from tokenspeed_kernel_amd._extern import extern_compile_options  # noqa: E402
from tokenspeed_kernel_amd._triton import gl, gluon  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.monokernel import mailbox, schedule  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.monokernel.ergo import route  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import (  # noqa: E402
    Plan,
    launch_tag,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.weights import (  # noqa: E402
    bf16_tiles,
)

HIDDEN, EXPERTS, TOP_K, SLICES = 8192, 256, 8, 8
ROUTED_SCALING = 2 * math.sqrt(2)
VERIFY_ROWS = 7  # one DSpark-6 verify


@gluon.jit
def route_kernel(scratch, step, bases, w, bias, scaling, PLAN: gl.constexpr):
    peers = mailbox.load_peers(bases, 0, gl.load(step) & 1, 8)
    mb = mailbox.Mailbox(scratch, mailbox.launch_tag(step, 0), PLAN, None, peers)
    task, active = schedule.stage_task(PLAN, "router")
    if active:
        route.router_stage(mb, task, w, "router")
    task, active = schedule.stage_task(PLAN, "topk")
    if active:
        route.topk_stage(mb, task, bias, scaling, "topk")


def route_plan(rows: int) -> Plan:
    """Router and topk alone, the FFN input ``xin`` (and its flags) filled
    by the host as the eight ranks' attention boundaries would."""
    return Plan(
        grid=int(route.ROUTER_TASKS),
        stages=route.stages(0, 0, rows),
        regions=standins.XIN_REGIONS + route.regions(),
        rows=rows,
        chain=VERIFY_ROWS if rows % VERIFY_ROWS == 0 else 1,
        external=standins.XIN_PEERS,
        world=8,
        peers=standins.XIN_PEERS,
        flags=standins.XIN_FLAGS,
    )


def _inputs(launch: int, rows: int):
    g = torch.Generator().manual_seed(1000 + launch)
    x = torch.randn(rows, HIDDEN, generator=g).to(torch.bfloat16)
    gate = (torch.randn(EXPERTS, HIDDEN, generator=g) * 2 / HIDDEN**0.5).to(
        torch.bfloat16
    )
    bias = torch.randn(EXPERTS, generator=g) * 0.05
    return x.cuda(), gate.cuda(), bias.cuda()


def _launch(plan: Plan, scratch, x, tiles, bias, step: int) -> None:
    standins.fill_xin(scratch, plan, x, step)
    route_kernel[(plan.grid,)](
        scratch,
        torch.full((1,), step, dtype=torch.int32, device="cuda"),
        # One rank: every peer's heap is this one (the stages only read).
        torch.full((8,), scratch.data_ptr(), dtype=torch.int64, device="cuda"),
        tiles,
        bias,
        ROUTED_SCALING,
        plan.key,
        num_warps=8,
        **extern_compile_options(),
    )


@pytest.mark.parametrize("rows", [1, 7, 14, 16])
def test_route_matches_the_regular_router_and_top8(rows: int):
    plan = route_plan(rows)
    scratch = torch.zeros(plan.scratch_pairs, dtype=torch.int64, device="cuda")
    for launch in range(2):
        step = 7 + launch
        tag = launch_tag(step, 0)
        x, gate, bias = _inputs(launch, rows)
        _launch(plan, scratch, x, bf16_tiles(gate), bias, step)
        torch.cuda.synchronize()
        want_logits = mm(x, gate, out_dtype=torch.float32)
        want_w, want_ids = sigmoid_bias_topk_fp32(
            want_logits, bias, TOP_K, ROUTED_SCALING, torch.bfloat16
        )
        spread = x.float().abs() @ gate.float().abs().T
        for row in range(rows):
            parts = (
                payloads(scratch, plan, "lg", SLICES * EXPERTS, tag, row=row)
                .view(torch.float32)
                .view(SLICES, EXPERTS)
            )
            logits = parts[0].clone()
            for p in range(1, SLICES):
                logits = logits + parts[p]  # slice order, as the topk stage
            # FP32 sums of 8192 products in another order than the GEMM's:
            # each order is about 2^-17 of the terms' size off the exact sum.
            err = (logits - want_logits[row]).abs()
            assert torch.all(err <= 2**-14 * spread[row]), float(err.max())
            got = payloads(scratch, plan, "route", 2 * TOP_K, tag, row=row)
            ids = got[:TOP_K].long()
            weights = got[TOP_K:].view(torch.float32)
            # The top-8 bit for bit on the stage's own logits.
            own_w, own_ids = sigmoid_bias_topk_fp32(
                logits[None], bias, TOP_K, ROUTED_SCALING, torch.bfloat16
            )
            assert torch.equal(ids, own_ids[0]), (ids, own_ids[0])
            assert torch.equal(weights, own_w[0].float()), (weights, own_w[0])
            # These seeds have no near tie: the ids equal the regular path's.
            assert torch.equal(ids, want_ids[row]), (ids, want_ids[row])
            assert torch.allclose(weights, want_w[row].float(), rtol=2**-7, atol=0)


def test_route_relaunch_does_not_recompile():
    """The step, the inputs and the routed scaling are runtime values."""
    plan = route_plan(7)
    scratch = torch.zeros(plan.scratch_pairs, dtype=torch.int64, device="cuda")
    x, gate, bias = _inputs(0, 7)
    tiles = bf16_tiles(gate)
    _launch(plan, scratch, x, tiles, bias, 9)
    x2, _, bias2 = _inputs(1, 7)
    with assert_no_triton_compile(route_kernel):
        _launch(plan, scratch, x2, tiles, bias2, 10)
        torch.cuda.synchronize()
