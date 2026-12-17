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

"""Ergo's MoE all-reduce at decode batch sizes, on 8 ranks: one Iris FP32
all-reduce of the joint shared + routed partials ``[2, rows, 8192]``,
against today's path once the joint payload passes the prepared FP32
capacity (8 MiB, 128 rows). Today's path reduces the routed FP32 sum on RCCL
and the shared expert's BF16 rows on Iris.

Each figure is the median of CUDA-graph replays (``REPLAYS`` of ``CALLS``
calls each) per call, max over the ranks. The copy that refills the input
before each call is timed alone and subtracted. Iris picks its algorithm as
``IrisAllReduce.all_reduce`` does.

Run from ``tokenspeed-kernel/`` on 8 GPUs:
``python3 benchmarks/amd/gfx950/ergo/moe_allreduce_bench.py [rows ...]``.
"""

from __future__ import annotations

import socket
import sys
from datetime import timedelta

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from tokenspeed_kernel.ops.communication.iris import create_iris_state

WORLD, HIDDEN = 8, 8192
CALLS = 10
REPLAYS = 30


def _median_us(graph: torch.cuda.CUDAGraph) -> float:
    graph.replay()
    torch.cuda.synchronize()
    dist.barrier()
    start = [torch.cuda.Event(enable_timing=True) for _ in range(REPLAYS)]
    end = [torch.cuda.Event(enable_timing=True) for _ in range(REPLAYS)]
    for i in range(REPLAYS):
        start[i].record()
        graph.replay()
        end[i].record()
        if i % 8 == 7:
            torch.cuda.synchronize()
    torch.cuda.synchronize()
    times = sorted(s.elapsed_time(e) for s, e in zip(start, end))
    dist.barrier()
    return times[REPLAYS // 2] * 1e3 / CALLS


def _graph(fn) -> torch.cuda.CUDAGraph:
    fn()
    torch.cuda.synchronize()
    dist.barrier()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(CALLS):
            fn()
    return graph


def _worker(me: int, port: int, rows_list, results) -> None:
    torch.cuda.set_device(me)
    dist.init_process_group(
        "nccl",
        init_method=f"tcp://localhost:{port}",
        rank=me,
        world_size=WORLD,
        timeout=timedelta(seconds=600),
        device_id=torch.device(f"cuda:{me}"),
    )
    try:
        device = torch.device(f"cuda:{me}")
        most = max(rows_list)
        fp32, bf16 = (
            create_iris_state(
                group=dist.group.WORLD,
                rank_in_group=me,
                staged_max_numel=width * most * HIDDEN,
                producer_direct_max_numel=0,
                dtype=dtype,
                heap_size=None,
                device=device,
            )
            for width, dtype in ((2, torch.float32), (1, torch.bfloat16))
        )
        times = []
        for rows in rows_list:
            g = torch.Generator(device=device).manual_seed(rows + me)
            src = torch.randn(2, rows, HIDDEN, generator=g, device=device)
            joint = torch.empty_like(src)
            routed = torch.empty(rows, HIDDEN, device=device)
            shared = torch.empty(rows, HIDDEN, dtype=torch.bfloat16, device=device)

            def fill_joint():
                joint.copy_(src)

            def iris_joint():
                fill_joint()
                fp32.all_reduce(joint, safe=False)

            def fill_split():
                routed.copy_(src[1])
                shared.copy_(src[0])

            def split():
                fill_split()
                dist.all_reduce(routed)
                bf16.all_reduce(shared, safe=False)

            for fn, fill in ((iris_joint, fill_joint), (split, fill_split)):
                times.append(_median_us(_graph(fn)) - _median_us(_graph(fill)))
        gathered = [torch.empty(len(times), dtype=torch.float64) for _ in range(WORLD)]
        dist.all_gather_object(gathered, torch.tensor(times, dtype=torch.float64))
        if me == 0:
            results["times"] = torch.stack(gathered).amax(0).tolist()
    finally:
        dist.destroy_process_group()


def _port() -> int:
    with socket.socket() as sock:
        sock.bind(("", 0))
        return sock.getsockname()[1]


def main() -> None:
    assert torch.cuda.device_count() >= WORLD, f"requires {WORLD} GPUs"
    rows_list = [int(a) for a in sys.argv[1:]] or [128, 256, 448]
    with mp.Manager() as manager:
        results = manager.dict()
        mp.spawn(_worker, args=(_port(), rows_list, results), nprocs=WORLD, join=True)
        t = results["times"]
        for i, rows in enumerate(rows_list):
            print(
                f"BENCH8 moe all-reduce rows={rows}: Iris FP32 joint "
                f"{t[2 * i]:.1f} us | RCCL FP32 routed + Iris BF16 shared "
                f"{t[2 * i + 1]:.1f} us (CUDA graph, max over 8 ranks)",
                flush=True,
            )


if __name__ == "__main__":
    main()
