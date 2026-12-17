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

"""Stage timeline of Ergo's split layer (front launch, expert projections,
back launch) on 8 ranks, from the launches' own trace stamps.

The setup is ``layer_bench.py``'s: a CUDA graph holds the split of
``LAYERS`` layers with their own weights (cold, past the memory-side cache),
optionally routed as a recorded production step (``--routing``). Every
launch writes its stage stamps (``trace.py``: ``s_memrealtime``, 10 ns, one
clock for every launch on a GPU) to its own buffer; after a few replays the
buffers hold the last replay's.

For each rank it prints, per stage, the first task's start and the last
task's end, in us after the front launch's first stamp, and the median task
time, the median over the layers (a launch at a time reads cold weights). It
also prints the front launch's span, the gap until the back launch (the
expert projections plus two launch gaps) and the back launch's span. Then
the same spans as the max over the ranks.

Run from ``tokenspeed-kernel/`` on 8 idle GPUs:
``python3 benchmarks/amd/gfx950/ergo/monokernel/split_trace.py [--routing FILE] rows``.
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import timedelta

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from layer_bench import (  # noqa: E402
    ATTN,
    HIDDEN,
    LAYERS,
    OWNED,
    WORLD,
    Weights,
    _port,
    _recorded,
    _routed,
)
from tokenspeed_kernel.ops.communication._iris import (  # noqa: E402
    IrisGroup,
    get_or_create_context,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel import trace  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.monokernel.ergo import layer  # noqa: E402

REPLAYS = 5


def _spans(buf: torch.Tensor, plan) -> dict[str, tuple[float, float, float]]:
    """Per stage of ``plan``: (first start, last end, median task time), in
    ticks, from one launch's stamps ``buf`` (``[grid, EVENTS, waves]``)."""
    out = {}
    for index, stage in enumerate(plan.stages):
        start = buf[:, 4 * index + int(trace.START)]
        end = buf[:, 4 * index + int(trace.END)]
        ran = (start > 0).any(1) & (end > 0).any(1)
        if not ran.any():
            continue
        first = torch.where(start > 0, start, torch.iinfo(torch.int64).max).min(1)[0]
        last = end.max(1)[0]
        took = (last - first)[ran].double()
        out[stage.name] = (
            float(first[ran].min()),
            float(last[ran].max()),
            float(took.median()),
        )
    return out


def _worker(me: int, port: int, rows: int, routing, sample, results) -> None:
    torch.cuda.set_device(me)
    dist.init_process_group(
        "gloo",
        init_method=f"tcp://localhost:{port}",
        rank=me,
        world_size=WORLD,
        timeout=timedelta(seconds=600),
    )
    try:
        device = torch.device(f"cuda:{me}")
        ctx = get_or_create_context(heap_size=1 << 30)
        group = IrisGroup(ctx, dist.group.WORLD, me, device)
        front = layer.front_plan(rows=rows, chain=1, check_parity=False)
        back = layer.back_plan(rows=rows, chain=1, check_parity=False)
        scratch = ctx.zeros(
            (max(front.scratch_pairs, back.scratch_pairs),), dtype=torch.int64
        )
        group.finish_prepare()
        own = slice(me * OWNED, (me + 1) * OWNED)
        weights = [Weights(i, me, None, device) for i in range(LAYERS)]
        step = torch.full((1,), 100, dtype=torch.int32, device=device)
        g = torch.Generator().manual_seed(1000 * me + rows)
        z = [
            torch.randn(rows, ATTN, generator=g).bfloat16().to(device)
            for _ in range(LAYERS)
        ]
        if routing is None:
            sets = weights
            stream = (
                4
                * torch.randn(
                    rows, HIDDEN, generator=torch.Generator().manual_seed(rows)
                )
            ).to(device)
        else:
            sets = [
                _routed(w, ids, me)
                for w, ids in zip(weights, _recorded(routing, rows, sample))
            ]
            stream = torch.zeros(rows, HIDDEN, device=device)
            stream[torch.arange(rows), torch.arange(rows)] = 4.0
        hs = [stream[:, own].contiguous() for _ in range(LAYERS)]
        h_outs = [torch.empty_like(hs[0]) for _ in range(LAYERS)]
        a_out = [
            torch.empty(rows, HIDDEN, dtype=torch.bfloat16, device=device)
            for _ in range(LAYERS)
        ]
        size = layer.GRID * int(trace.EVENTS) * layer.WAVES
        bufs = layer.split_buffers(rows, device)
        traces = [
            [torch.zeros(size, dtype=torch.int64, device=device) for _ in range(2)]
            for _ in range(LAYERS)
        ]

        def split(compile_only: bool) -> None:
            for i in range(LAYERS):
                w = sets[i]
                common = dict(
                    scratch=scratch,
                    step=step,
                    peer_bases=group.bases,
                    layer=i,
                    chain=1,
                    stuck_rec=None,
                    check_parity=False,
                    compile_only=compile_only,
                )
                layer.launch_gluon_ergo_layer_front_gfx950(
                    w.packed,
                    z=z[i],
                    h=hs[i],
                    buffers=bufs,
                    trace_buf=traces[i][0],
                    **common,
                )
                if compile_only:
                    bufs.expert_starts.zero_()
                    bufs.tile_ends.zero_()
                layer.launch_split_experts_gfx950(w.packed, bufs)
                layer.launch_gluon_ergo_layer_back_gfx950(
                    w.packed,
                    buffers=bufs,
                    h_out=h_outs[i],
                    a_out=a_out[i],
                    next_gain=sets[(i + 1) % LAYERS].input_gain[own].contiguous(),
                    trace_buf=traces[i][1],
                    **common,
                )
                if compile_only:
                    return
            step.add_(1)

        split(True)
        dist.barrier()
        split(False)
        torch.cuda.synchronize()
        dist.barrier()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            split(False)
        for _ in range(REPLAYS):
            graph.replay()
            torch.cuda.synchronize()
            dist.barrier()
        tick_us = trace.TICK_NS / 1000
        rows_out = {}
        for i in range(LAYERS):
            fb = traces[i][0].view(layer.GRID, int(trace.EVENTS), layer.WAVES).cpu()
            bb = traces[i][1].view(layer.GRID, int(trace.EVENTS), layer.WAVES).cpu()
            fs, bs = _spans(fb, front), _spans(bb, back)
            t0 = min(v[0] for v in fs.values())
            for prefix, spans in (("F ", fs), ("B ", bs)):
                for name, (first, last, took) in spans.items():
                    rows_out.setdefault(prefix + name, []).append(
                        ((first - t0) * tick_us, (last - t0) * tick_us, took * tick_us)
                    )
            f_end = max(v[1] for v in fs.values())
            b_start = min(v[0] for v in bs.values())
            b_end = max(v[1] for v in bs.values())
            rows_out.setdefault("= front", []).append(
                (0.0, (f_end - t0) * tick_us, (f_end - t0) * tick_us)
            )
            rows_out.setdefault("= experts+gaps", []).append(
                ((f_end - t0) * tick_us, (b_start - t0) * tick_us, (b_start - f_end) * tick_us)
            )
            rows_out.setdefault("= back", []).append(
                ((b_start - t0) * tick_us, (b_end - t0) * tick_us, (b_end - b_start) * tick_us)
            )
        median = {
            k: tuple(float(torch.tensor(c).median()) for c in zip(*v))
            for k, v in rows_out.items()
        }
        gathered = [None] * WORLD
        dist.all_gather_object(gathered, median)
        if me == 0:
            results["ranks"] = gathered
    finally:
        dist.destroy_process_group()


def main() -> None:
    assert torch.cuda.device_count() >= WORLD, f"requires {WORLD} GPUs"
    parser = argparse.ArgumentParser()
    parser.add_argument("--routing", default=None, help="a recorded routing .pt")
    parser.add_argument("--sample", type=int, default=0)
    parser.add_argument("rows", type=int)
    args = parser.parse_args()
    with mp.Manager() as manager:
        results = manager.dict()
        mp.spawn(
            _worker,
            args=(_port(), args.rows, args.routing, args.sample, results),
            nprocs=WORLD,
            join=True,
        )
        ranks = results["ranks"]
    routing = "random" if args.routing is None else os.path.basename(args.routing)
    print(f"split stage timeline, {args.rows} rows, {routing} routing, median of {LAYERS} layers")
    print("us after the front launch's first stamp: first start / last end / median task")
    for rank, table in enumerate(ranks):
        print(f"-- rank {rank}")
        for name, (first, last, took) in table.items():
            print(f"   {name:16s} {first:8.1f} {last:8.1f} {took:8.1f}")
    print("-- max over ranks (span)")
    for name in ("= front", "= experts+gaps", "= back"):
        print(f"   {name:16s} {max(t[name][2] for t in ranks):8.1f}")
    print(
        "TRACE",
        args.rows,
        routing,
        " ".join(
            f"{name.strip('= ')}={max(t[name][2] for t in ranks):.1f}"
            for name in ("= front", "= experts+gaps", "= back")
        ),
    )


if __name__ == "__main__":
    main()
