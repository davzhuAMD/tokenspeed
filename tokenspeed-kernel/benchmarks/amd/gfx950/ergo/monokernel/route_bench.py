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
"""Screening microbench: the Ergo route stages against the regular path's routing.

The router GEMV and top-8 stages run as one launch, with the FFN input
already in the mailbox (``xin`` words and ``xflag`` flags). The regular path's routing is two launches:
``mm(x, gate, out_dtype=FP32)`` (the decode GEMM's split-K FP32 output) and
``sigmoid_bias_topk_fp32``. Each is timed in a CUDA graph of 100 iterations
(median of 5 replays). The iterations cycle through 64 router weight
copies (256 MiB of BF16 tiles), so the 4 MiB weight comes mostly from HBM.

Usage: python route_bench.py [rows ...]   (default: 7 14)
"""

from __future__ import annotations

import math
import statistics
import sys

import torch
from tokenspeed_kernel.ops.gemm import mm
from tokenspeed_kernel.ops.moe import sigmoid_bias_topk_fp32
from tokenspeed_kernel_amd._extern import extern_compile_options
from tokenspeed_kernel_amd._triton import gl, gluon
from tokenspeed_kernel_amd.ops.gfx950.monokernel import mailbox, schedule
from tokenspeed_kernel_amd.ops.gfx950.monokernel.ergo import attn_boundary, route
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import Plan, launch_tag
from tokenspeed_kernel_amd.ops.gfx950.monokernel.weights import bf16_tiles

HIDDEN, EXPERTS, TOP_K = 8192, 256, 8
ROUTED_SCALING = 2 * math.sqrt(2)
REP, COPIES = 100, 64
# The attention boundary's FFN-input regions that the router and shared-up
# stages read (plain BF16 words, and a flag per [rank][task]).
XIN_REGIONS = tuple(r for r in attn_boundary.regions() if r[0] in ("xin", "xflag"))
XIN_PEERS = ("xin", "xflag")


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


def fill_xin(scratch: torch.Tensor, plan: Plan, x: torch.Tensor, step: int) -> None:
    """Publish BF16 rows ``x`` in ``xin`` (plain words) with every rank's
    boundary flags raised in ``xflag``, as the attention boundaries would for
    the launch at ``step`` (its parity's copy of the peer regions)."""
    copy = step & 1
    tag = launch_tag(step, 0)
    for name, _ in XIN_REGIONS:
        start = plan.offset(name) + (copy * plan.peer_copy(name) if copy else 0)
        for row in range(x.shape[0]):
            at = start + row * plan.row_pairs
            if name == "xin":
                words = x[row].contiguous().view(torch.int32)
                scratch.view(torch.int32)[2 * at : 2 * at + words.numel()] = words
            else:
                flags = dict(XIN_REGIONS)["xflag"]
                scratch[at : at + flags] = (tag << 32) | 1


def graph_us(fn) -> float:
    """Median µs per call of ``fn(i)`` over 5 replays of a graph of ``REP`` calls."""
    fn(0)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for i in range(REP):
            fn(i % COPIES)
    times = []
    for _ in range(5):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end) * 1000 / REP)
    return statistics.median(times)


def main(rows_list: list[int]) -> None:
    torch.manual_seed(0)
    step = 9
    gates = [
        (torch.randn(EXPERTS, HIDDEN, device="cuda") * 2 / HIDDEN**0.5).to(
            torch.bfloat16
        )
        for _ in range(COPIES)
    ]
    tiles = [bf16_tiles(g) for g in gates]
    bias = torch.randn(EXPERTS, device="cuda") * 0.05
    for rows in rows_list:
        plan = Plan(
            grid=int(route.ROUTER_TASKS),
            stages=route.stages(0, 0, rows),
            regions=XIN_REGIONS + route.regions(),
            rows=rows,
            chain=7 if rows % 7 == 0 else 1,
            external=XIN_PEERS,
            world=8,
            peers=XIN_PEERS,
            flags=("xflag",),
        )
        scratch = torch.zeros(plan.scratch_pairs, dtype=torch.int64, device="cuda")
        bases = torch.full((8,), scratch.data_ptr(), dtype=torch.int64, device="cuda")
        x = torch.randn(rows, HIDDEN, device="cuda").to(torch.bfloat16)
        fill_xin(scratch, plan, x, step)
        step_t = torch.full((1,), step, dtype=torch.int32, device="cuda")

        def stages(i):
            route_kernel[(plan.grid,)](
                scratch,
                step_t,
                bases,
                tiles[i],
                bias,
                ROUTED_SCALING,
                plan.key,
                num_warps=8,
                **extern_compile_options(),
            )

        def regular(i):
            logits = mm(x, gates[i], out_dtype=torch.float32)
            sigmoid_bias_topk_fp32(logits, bias, TOP_K, ROUTED_SCALING, torch.bfloat16)

        def regular_gemm(i):
            mm(x, gates[i], out_dtype=torch.float32)

        print(
            f"rows {rows:2d}  speed of light {EXPERTS * HIDDEN * 2 / 5.28e6:5.2f} us (4 MiB at 5.28 TB/s)"
        )
        for name, fn in (
            ("regular mm", regular_gemm),
            ("regular mm + top-k", regular),
            ("route stages", stages),
        ):
            print(f"rows {rows:2d}  {name:20s} {graph_us(fn):7.2f} us")


if __name__ == "__main__":
    main([int(a) for a in sys.argv[1:]] or [7, 14])
