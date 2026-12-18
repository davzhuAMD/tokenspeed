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

"""Ergo's routed-experts stages on 8 ranks with real peers, against the
regular path (``relu2_moe_routes`` + ``expert_norm_combine``).

A graph replay advances the device step and stamps the inputs that the host
provides in place of the producer stages (``route``, ``xflag``; the ``xin``
words carry no tag) with the new launch tag, then launches the stages. The
same graph without the stages is timed and subtracted. The ``LAUNCHES``
launches of a graph use different routings, so their experts' weights
(about 35.6 MB each) do not stay in the 256 MB MALL from one launch to the
next. The regular path runs the same routings.

Each figure is the median replay per launch, max over the ranks. The GPUs
must be otherwise idle.

Run from ``tokenspeed-kernel/`` on 8 GPUs:
``python3 benchmarks/amd/gfx950/ergo/monokernel/experts_ranks_bench.py [rows ...]
[--routing DIR]``. With ``--routing``, each launch replays a recorded
production step (``DIR/ergo_topk_c{rows // 7}.pt``) instead of uniform
routing.
"""

from __future__ import annotations

import os
import socket
import sys
from datetime import timedelta

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "../../../../../test/amd/gfx950/ops/monokernel"))
sys.path.insert(0, os.path.join(_HERE, "../../../../../test"))

from test_ergo_experts_stage_gfx950 import (  # noqa: E402
    LOCAL,
    TOP_K,
    _plan,
    _rank_weights,
    experts_kernel,
)
from tokenspeed_kernel.ops.communication._iris import (  # noqa: E402
    IrisGroup,
    get_or_create_context,
)
from tokenspeed_kernel.ops.moe import (  # noqa: E402
    expert_norm_combine,
    relu2_moe_routes,
)
from tokenspeed_kernel_amd._extern import extern_compile_options  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.monokernel.ergo import (  # noqa: E402
    attn_boundary,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import LAYER_SLOTS  # noqa: E402

WORLD, HIDDEN, EPS = 8, 8192, 1e-12
LAUNCHES = 10
REPLAYS = 50


def _median_us(graph: torch.cuda.CUDAGraph) -> float:
    """Median replay time per launch. Every rank replays at once."""
    graph.replay()
    torch.cuda.synchronize()
    dist.barrier()
    start = [torch.cuda.Event(enable_timing=True) for _ in range(REPLAYS)]
    end = [torch.cuda.Event(enable_timing=True) for _ in range(REPLAYS)]
    for i in range(REPLAYS):
        start[i].record()
        graph.replay()
        end[i].record()
        # A deep unsynced queue of replays can crash the host on gfx950.
        if i % 16 == 15:
            torch.cuda.synchronize()
    torch.cuda.synchronize()
    times = sorted(s.elapsed_time(e) for s, e in zip(start, end))
    dist.barrier()
    return times[REPLAYS // 2] * 1e3 / LAUNCHES


def _graph(launches) -> torch.cuda.CUDAGraph:
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for launch in launches:
            launch()
    return graph


def _timed(fills, launches) -> float:
    """Time each ``fill(); launch()`` minus the fills alone, both as graphs."""
    for fill, launch in zip(fills, launches):
        fill()
        launch()
    torch.cuda.synchronize()
    dist.barrier()

    def pair(fill, launch):
        def both():
            fill()
            launch()

        return both

    whole = _median_us(_graph([pair(f, g) for f, g in zip(fills, launches)]))
    alone = _median_us(_graph(fills))
    return whole - alone


def _rows(seed: int, rows: int):
    """FFN input, top-8 of all 256 experts by uniform scores (the most
    distinct experts), and BF16 route weights, the same on every rank."""
    g = torch.Generator().manual_seed(seed)
    x = (torch.randn(rows, HIDDEN, generator=g) * 0.5).bfloat16()
    ids = torch.rand(rows, WORLD * LOCAL, generator=g).topk(TOP_K, dim=1).indices
    weights = torch.rand(rows, TOP_K, generator=g)
    weights = (weights / weights.sum(1, keepdim=True) * 2.8284271247461903).bfloat16()
    return x, ids, weights


def _recorded(path: str, rows: int, launch: int):
    """Launch ``launch``'s FFN input and recorded production top-8: a step
    and MoE layer of ``path`` (R's ``bench/routing`` capture, every rank
    routes alike), spread over the capture; random BF16 input rows."""
    steps = [s for s in torch.load(path)["steps"] if s["rows"] == rows]
    step = steps[(launch * 37) % len(steps)]
    layer = (launch * 7) % step["ids"].shape[0]
    g = torch.Generator().manual_seed(4000 + launch)
    x = (torch.randn(rows, HIDDEN, generator=g) * 0.5).bfloat16()
    ids = step["ids"][layer].long()
    weights = step["weights"][layer].float().bfloat16()
    return x, ids, weights


def _stage(me: int, rows: int, weights, inputs, ctx, group) -> float:
    device = torch.device(f"cuda:{me}")
    plan = _plan(rows)
    scratch = ctx.zeros((plan.scratch_pairs,), dtype=torch.int64)
    group.finish_prepare()
    # The route pairs of every row, and the flags of both peer copies.
    route_at = torch.cat(
        [
            plan.offset("route") + r * plan.row_pairs + torch.arange(2 * TOP_K)
            for r in range(rows)
        ]
    ).to(device)
    flags = WORLD * int(attn_boundary.TASKS)
    flag_at = torch.cat(
        [
            plan.offset("xflag")
            + copy * plan.peer_copy("xflag")
            + r * plan.row_pairs
            + torch.arange(flags)
            for copy in (0, 1)
            for r in range(rows)
        ]
    ).to(device)
    # The FFN input words of every launch's rows, in both copies, once.
    words = scratch.view(torch.int32)
    for copy in (0, 1):
        for r in range(rows):
            start = 2 * (
                plan.offset("xin") + copy * plan.peer_copy("xin") + r * plan.row_pairs
            )
            x = inputs[0][0][r].contiguous().view(torch.int32).to(device)
            words[start : start + x.numel()] = x
    step = torch.full((1,), 100, dtype=torch.int32, device=device)
    fills, launches = [], []
    for x, ids, route_weights in inputs:
        payload = torch.cat(
            [ids.int(), route_weights.float().view(torch.int32)], dim=1
        ).reshape(-1)
        payload = (payload.to(torch.int64) & 0xFFFFFFFF).to(device)

        def fill(payload=payload):
            step.add_(1)
            tag = (step.to(torch.int64) * LAYER_SLOTS + 1) & 0xFFFFFFFF
            scratch.index_put_((route_at,), (tag << 32) | payload)
            scratch.index_put_((flag_at,), (tag << 32) | 1)

        def launch():
            experts_kernel[(plan.grid,)](
                scratch,
                step,
                group.bases,
                *weights,
                plan.key,
                me,
                False,  # SCALE_TILES: checkpoint-order scales
                num_warps=8,
                **extern_compile_options(),
            )

        fills.append(fill)
        launches.append(launch)
    return _timed(fills, launches)


def _regular(me: int, rows: int, weights, inputs) -> float:
    device = torch.device(f"cuda:{me}")
    up, up_scale, down, down_scale, gain = weights
    start = me * LOCAL
    out = torch.empty(rows, HIDDEN, dtype=torch.float32, device=device)
    fills, launches = [], []
    for x, ids, route_weights in inputs:
        x, ids, route_weights = x.to(device), ids.to(device), route_weights.to(device)

        def launch(x=x, ids=ids, route_weights=route_weights):
            routes = relu2_moe_routes(
                x,
                ids,
                start,
                up,
                down,
                up_scale,
                down_scale,
                output_dtype=torch.bfloat16,
            )
            expert_norm_combine(routes, ids, route_weights, gain, start, EPS, out=out)

        fills.append(lambda: None)
        launches.append(launch)
    return _timed(fills, launches)


def _worker(me: int, port: int, all_rows, routing, results) -> None:
    torch.cuda.set_device(me)
    dist.init_process_group(
        "gloo",
        init_method=f"tcp://localhost:{port}",
        rank=me,
        world_size=WORLD,
        timeout=timedelta(seconds=120),
    )
    try:
        device = torch.device(f"cuda:{me}")
        ctx = get_or_create_context(heap_size=256 << 20)
        group = IrisGroup(ctx, dist.group.WORLD, me, device)
        weights = _rank_weights(me, device)
        times = []
        for rows in all_rows:
            if routing:
                path = os.path.join(routing, f"ergo_topk_c{rows // 7}.pt")
                inputs = [_recorded(path, rows, k) for k in range(LAUNCHES)]
            else:
                inputs = [_rows(100 * rows + k, rows) for k in range(LAUNCHES)]
            times.append(_stage(me, rows, weights, inputs, ctx, group))
            times.append(_regular(me, rows, weights, inputs))
        gathered = [torch.empty(len(times), dtype=torch.float64) for _ in range(WORLD)]
        dist.all_gather(gathered, torch.tensor(times, dtype=torch.float64))
        if me == 0:
            results["times"] = torch.stack(gathered).T.tolist()
    finally:
        dist.destroy_process_group()


def _port() -> int:
    with socket.socket() as sock:
        sock.bind(("", 0))
        return sock.getsockname()[1]


def main() -> None:
    assert torch.cuda.device_count() >= WORLD, f"requires {WORLD} GPUs"
    args = sys.argv[1:]
    routing = ""
    if "--routing" in args:
        # A directory of R's captures: ergo_topk_c1.pt (7 rows), _c2.pt (14).
        routing = args[args.index("--routing") + 1]
        args = args[: args.index("--routing")] + args[args.index("--routing") + 2 :]
    all_rows = [int(a) for a in args] or [7, 14]
    with mp.Manager() as manager:
        results = manager.dict()
        mp.spawn(
            _worker, args=(_port(), all_rows, routing, results), nprocs=WORLD, join=True
        )
        times = results["times"]
    for i, rows in enumerate(all_rows):
        stage, regular = times[2 * i], times[2 * i + 1]
        print(
            f"BENCH8 experts rows={rows}: stages {max(stage):.2f} us | regular "
            f"relu2_moe_routes + expert_norm_combine {max(regular):.2f} us "
            f"(8 ranks, max over ranks, cold-ish weights, "
            f"{'recorded' if routing else 'uniform'} routing)",
            flush=True,
        )
        print(
            f"  per rank: stages {[round(t, 2) for t in stage]}, "
            f"regular {[round(t, 2) for t in regular]}",
            flush=True,
        )


if __name__ == "__main__":
    main()
