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
the same spans as the max over the ranks. With ``--fold`` each back launch
ends with the next layer's attention front (the qkv stage)
instead of writing ``a_out``. With ``--experts-in-launch`` the back launch
runs the expert projections itself (``xroutes``, on tiled scales and
MFMA-block weights), and the gap is the launch gap alone. With ``--fused``
the half runs as one launch with the projections in it (``fused_plan``):
its stages print as ``L``, its span as ``= layer``.

Run from ``tokenspeed-kernel/`` on 8 idle GPUs:
``python3 benchmarks/amd/gfx950/ergo/monokernel/split_trace.py [--routing FILE
[--from-rows N]] [--fold] [--experts-in-launch | --fused] rows``.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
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
from test_ergo_layer_gfx950 import (  # noqa: E402
    front_tensors,
    in_launch_packed,
    rope_table,
)
from tokenspeed_kernel.ops.communication._iris import (  # noqa: E402
    IrisGroup,
    get_or_create_context,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel import trace  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.monokernel.ergo import layer  # noqa: E402

REPLAYS = 5


def _spans(buf: torch.Tensor, plan) -> dict[str, tuple[float, ...]]:
    """Per stage of ``plan``, in ticks, from one launch's stamps ``buf``
    (``[grid, EVENTS, waves]``): first start, last end, median task time, and
    the median task's wait for its inputs (start to ready) where the stage
    stamps it (else 0)."""
    out = {}
    never = torch.iinfo(torch.int64).max
    for index, stage in enumerate(plan.stages):
        start = buf[:, 4 * index + int(trace.START)]
        ready = buf[:, 4 * index + int(trace.READY)]
        end = buf[:, 4 * index + int(trace.END)]
        ran = (start > 0).any(1) & (end > 0).any(1)
        if not ran.any():
            continue
        first = torch.where(start > 0, start, never).min(1)[0]
        last = end.max(1)[0]
        took = (last - first)[ran].double()
        waited = ran & (ready > 0).any(1)
        wait = (ready.max(1)[0] - first)[waited].double()
        out[stage.name] = (
            float(first[ran].min()),
            float(last[ran].max()),
            float(took.median()),
            float(wait.median()) if waited.any() else 0.0,
        )
    return out


def _with_front(w: Weights, next_w: Weights, table: torch.Tensor) -> Weights:
    """``w`` packed with ``next_w``'s attention front."""
    f = copy.copy(w)
    f.packed = dataclasses.replace(
        w.packed, front=layer.pack_front(**front_tensors(next_w, table))
    )
    return f


def _with_blocks(w: Weights) -> Weights:
    """``w`` packed with its experts' weights in the MFMA-block order."""
    f = copy.copy(w)
    f.packed = in_launch_packed(w.packed)
    return f


def _worker(
    me: int,
    port: int,
    rows: int,
    routing,
    sample,
    from_rows,
    fold: bool,
    in_launch: bool,
    fused: bool,
    results,
) -> None:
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
        back = layer.back_plan(
            rows=rows,
            chain=1,
            check_parity=False,
            fold_front=fold,
            experts_in_launch=in_launch,
        )
        one = layer.fused_plan(rows=rows, chain=1, check_parity=False, fold_front=fold)
        scratch = ctx.zeros(
            (max(front.scratch_pairs, back.scratch_pairs),), dtype=torch.int64
        )
        group.finish_prepare()
        own = slice(me * OWNED, (me + 1) * OWNED)
        # The in-launch projections read tiled scales.
        scale_layout = "tiles" if in_launch else "rows"
        weights = [Weights(i, me, None, device, scale_layout) for i in range(LAYERS)]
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
                for w, ids in zip(weights, _recorded(routing, rows, sample, from_rows))
            ]
            stream = torch.zeros(rows, HIDDEN, device=device)
            stream[torch.arange(rows), torch.arange(rows)] = 4.0
        if fold:
            # Each back launch folds the next layer's front: its packing holds
            # that layer's wqkv, norm gains and RoPE table.
            table = rope_table(device)
            sets = [
                _with_front(w, sets[(i + 1) % LAYERS], table)
                for i, w in enumerate(sets)
            ]
            positions = torch.randint(
                0, 4096, (rows,), generator=torch.Generator().manual_seed(rows)
            ).to(device)
            fronts = [
                layer.FrontOutputs(
                    positions=positions,
                    q=torch.empty(rows, ATTN, dtype=torch.bfloat16, device=device),
                    k=torch.empty(rows, 128, dtype=torch.bfloat16, device=device),
                    v=torch.empty(rows, 128, dtype=torch.bfloat16, device=device),
                    cache=None,
                )
                for _ in range(LAYERS)
            ]
        if in_launch:
            sets = [_with_blocks(w) for w in sets]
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
                if fused:
                    layer.launch_gluon_ergo_layer_fused_gfx950(
                        w.packed,
                        z=z[i],
                        h=hs[i],
                        h_out=h_outs[i],
                        a_out=a_out[i],
                        next_gain=sets[(i + 1) % LAYERS].input_gain[own].contiguous(),
                        buffers=bufs,
                        front_outputs=fronts[i] if fold else None,
                        trace_buf=traces[i][0],
                        **common,
                    )
                    if compile_only:
                        return
                    continue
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
                if not in_launch:
                    layer.launch_split_experts_gfx950(w.packed, bufs)
                layer.launch_gluon_ergo_layer_back_gfx950(
                    w.packed,
                    buffers=bufs,
                    h_out=h_outs[i],
                    a_out=a_out[i],
                    next_gain=sets[(i + 1) % LAYERS].input_gain[own].contiguous(),
                    front_outputs=fronts[i] if fold else None,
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
            if fused:
                ls = _spans(fb, one)
                t0 = min(v[0] for v in ls.values())
                for name, (first, last, took, wait) in ls.items():
                    rows_out.setdefault("L " + name, []).append(
                        tuple(v * tick_us for v in (first - t0, last - t0, took, wait))
                    )
                end = max(v[1] for v in ls.values())
                rows_out.setdefault("= layer", []).append(
                    (0.0, (end - t0) * tick_us, (end - t0) * tick_us, 0.0)
                )
                continue
            bb = traces[i][1].view(layer.GRID, int(trace.EVENTS), layer.WAVES).cpu()
            fs, bs = _spans(fb, front), _spans(bb, back)
            t0 = min(v[0] for v in fs.values())
            for prefix, spans in (("F ", fs), ("B ", bs)):
                for name, (first, last, took, wait) in spans.items():
                    rows_out.setdefault(prefix + name, []).append(
                        tuple(v * tick_us for v in (first - t0, last - t0, took, wait))
                    )
            f_end = max(v[1] for v in fs.values())
            b_start = min(v[0] for v in bs.values())
            b_end = max(v[1] for v in bs.values())
            # (first, last, span, 0): the whole launches and the gap between.
            for name, a, b in (
                ("= front", t0, f_end),
                ("= experts+gaps", f_end, b_start),
                ("= back", b_start, b_end),
                ("= layer", t0, b_end),
            ):
                rows_out.setdefault(name, []).append(
                    ((a - t0) * tick_us, (b - t0) * tick_us, (b - a) * tick_us, 0.0)
                )
        gathered = [None] * WORLD
        dist.all_gather_object(gathered, rows_out)
        if me == 0:
            results["ranks"] = gathered
    finally:
        dist.destroy_process_group()


def main() -> None:
    assert torch.cuda.device_count() >= WORLD, f"requires {WORLD} GPUs"
    parser = argparse.ArgumentParser()
    parser.add_argument("--routing", default=None, help="a recorded routing .pt")
    parser.add_argument("--sample", type=int, default=0)
    parser.add_argument(
        "--from-rows",
        type=int,
        default=None,
        help="take the first rows of recorded steps of this many rows",
    )
    parser.add_argument(
        "--fold",
        action="store_true",
        help="the back launch folds the next layer's attention front",
    )
    parser.add_argument(
        "--experts-in-launch",
        action="store_true",
        help="the back launch runs the expert projections itself",
    )
    parser.add_argument(
        "--fused",
        action="store_true",
        help="the half runs as one launch with the expert projections in it",
    )
    parser.add_argument(
        "--per-layer",
        action="store_true",
        help="also print each layer's first start and last end of the expert, "
        "shared-down, rsum and fb1 stages and the launch spans, per rank",
    )
    parser.add_argument("rows", type=int)
    args = parser.parse_args()
    with mp.Manager() as manager:
        results = manager.dict()
        mp.spawn(
            _worker,
            args=(
                _port(),
                args.rows,
                args.routing,
                args.sample,
                args.from_rows,
                args.fold,
                args.experts_in_launch or args.fused,
                args.fused,
                results,
            ),
            nprocs=WORLD,
            join=True,
        )
        per_layer = list(results["ranks"])
    routing = "random" if args.routing is None else os.path.basename(args.routing)
    print(
        f"split stage timeline, {args.rows} rows, {routing} routing"
        f"{', folded next front' if args.fold else ''}"
        f"{', experts in the back launch' if args.experts_in_launch else ''}"
        f"{', one launch with the experts in it' if args.fused else ''}, "
        f"median of {LAYERS} layers"
    )
    print(
        "us after the front launch's first stamp: first start / last end / "
        "median task / its wait for inputs"
    )
    for rank, table in enumerate(per_layer):
        print(f"-- rank {rank}")
        for name, layers in table.items():
            first, last, took, wait = (
                float(torch.tensor(c).median()) for c in zip(*layers)
            )
            print(f"   {name:16s} {first:8.1f} {last:8.1f} {took:8.1f} {wait:8.1f}")
    if args.per_layer:
        # One line a rank, layer and stage: first start, last end (us).
        stages = ("xup", "xdown", "shd", "rplan", "rsum", "fb1")
        for rank, table in enumerate(per_layer):
            for name, layers in table.items():
                if name.split()[-1] not in stages and not name.startswith("="):
                    continue
                for i, (first, last, _, _) in enumerate(layers):
                    print(
                        f"PER rank {rank} layer {i} {name.strip('= ')} "
                        f"{first:.1f} {last:.1f}"
                    )
    # Spans are durations on one GPU's clock, so they compare across ranks
    # (the GPUs' clocks do not). Per layer the slowest rank's, then the
    # median over the layers.
    spans = (
        ("= layer",)
        if args.fused
        else ("= front", "= experts+gaps", "= back", "= layer")
    )
    slowest = {
        name: float(
            torch.tensor(
                [max(table[name][i][2] for table in per_layer) for i in range(LAYERS)]
            ).median()
        )
        for name in spans
    }
    print("-- per layer, the slowest rank's span (median over layers)")
    for name in spans:
        print(f"   {name:16s} {slowest[name]:8.1f}")
    print(
        "TRACE",
        args.rows,
        routing,
        " ".join(
            f"{name.strip('= ').replace('+', '_')}={slowest[name]:.1f}"
            for name in spans
        ),
    )


if __name__ == "__main__":
    main()
