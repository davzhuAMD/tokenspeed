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
"""Screening microbench: the Ergo shared-expert down stage (shd) against the regular path.

One rank's program, launched alone with the ReLU^2 activations already in
its mailbox; eight mailbox buffers on one GPU stand in for the ranks' heaps
(as in ``test_ergo_shared_gfx950.py``). The regular path's shared down
projection is the decode GEMM ``mm`` with FP32 output.
Each is timed in a CUDA graph of 100 back-to-back launches, median of 5
replays. The launches cycle through 24 weight copies (384 MiB, more than the
256 MiB last-level cache), so every launch reads its weight from HBM, as
in a decode step that streams all 64 layers.

Usage: python shared_bench.py [rows ...]   (default: 7 14)
"""

from __future__ import annotations

import statistics
import sys

import torch
from tokenspeed_kernel.ops.gemm import mm
from tokenspeed_kernel_amd._extern import extern_compile_options
from tokenspeed_kernel_amd._triton import gl, gluon
from tokenspeed_kernel_amd.ops.gfx950.monokernel import mailbox, schedule
from tokenspeed_kernel_amd.ops.gfx950.monokernel.ergo import shared
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import Plan, launch_tag
from tokenspeed_kernel_amd.ops.gfx950.monokernel.weights import bf16_tiles

WORLD, HIDDEN, ATTN = 8, 8192, 1024
REP = 100


@gluon.jit
def shd_kernel(scratch, step, bases, w, PLAN: gl.constexpr, RANK: gl.constexpr):
    peers = mailbox.load_peers(bases, RANK, gl.load(step) & 1, 8)
    mb = mailbox.Mailbox(scratch, mailbox.launch_tag(step, 0), PLAN, None, peers)
    task, active = schedule.stage_task(PLAN, "shd")
    if active:
        shared.shd_stage(mb, task, w, RANK, "shd")


COPIES = 24


def graph_us(fn) -> float:
    """Median µs per call of ``fn(i)`` (weight copy ``i % COPIES``) over 5
    replays of a graph of ``REP`` calls."""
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
    rank, step = 3, 9
    for rows in rows_list:
        plan = Plan(
            grid=int(shared.DOWN_TASKS),
            stages=shared.stages(0),
            regions=(("sh", ATTN // 2),) + shared.regions(),
            rows=rows,
            chain=7 if rows % 7 == 0 else 1,
            external=("sh",),
            world=WORLD,
            peers=shared.PEERS,
        )
        scratch = torch.zeros(
            (WORLD, plan.scratch_pairs), dtype=torch.int64, device="cuda"
        )
        bases = torch.tensor(
            [scratch[r].data_ptr() for r in range(WORLD)],
            dtype=torch.int64,
            device="cuda",
        )
        # ReLU^2 activations: the rank's 1024 shared intermediate columns.
        z = (
            torch.relu(torch.randn(rows, ATTN, device="cuda"))
            .square()
            .to(torch.bfloat16)
        )
        ws = [
            (torch.randn(HIDDEN, ATTN, device="cuda") / ATTN**0.5).to(torch.bfloat16)
            for _ in range(COPIES)
        ]
        tiles = [bf16_tiles(w) for w in ws]
        tag = launch_tag(step, 0)
        start = plan.offset("sh")
        for row in range(rows):
            words = z[row].view(torch.int32).to(torch.int64) & 0xFFFFFFFF
            at = start + row * plan.row_pairs
            scratch[rank, at : at + ATTN // 2] = (tag << 32) | words
        step_t = torch.full((1,), step, dtype=torch.int32, device="cuda")

        def stage(i):
            shd_kernel[(plan.grid,)](
                scratch[rank],
                step_t,
                bases,
                tiles[i],
                plan.key,
                rank,
                num_warps=8,
                **extern_compile_options(),
            )

        out = torch.empty(rows, HIDDEN, dtype=torch.float32, device="cuda")

        def regular(i):
            mm(z, ws[i], out_dtype=torch.float32, out=out)

        weights = HIDDEN * ATTN * 2
        print(
            f"rows {rows:2d}  speed of light {weights / 5.28e6:5.2f} us (16 MiB at 5.28 TB/s)"
        )
        for name, fn in (("regular mm", regular), ("shd stage", stage)):
            us = graph_us(fn)
            print(
                f"rows {rows:2d}  {name:12s} {us:7.2f} us  {weights / us / 1e6:5.2f} TB/s of weight"
            )


if __name__ == "__main__":
    main([int(a) for a in sys.argv[1:]] or [7, 14])
