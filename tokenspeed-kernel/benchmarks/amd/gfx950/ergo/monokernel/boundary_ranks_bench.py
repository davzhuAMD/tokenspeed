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

"""Ergo monokernel boundary stages on 8 ranks with real peers, against the
regular path.

Every process runs its rank program on its own GPU. A graph replay advances
the device step, re-stamps the inputs that the host provides in place of the
producer stages (``red``; ``red2`` and ``hp``) with the new launch tag, and
launches the stage, so each poll waits for the peers' puts of that launch.
The same graph without the stage is timed and subtracted.

The regular path is timed the same way: a copy of the partial into the
all-reduce input (subtracted), the Iris all-reduce as ``IrisAllReduce``
picks it (BF16 for the attention boundary; the joint FP32 shared and routed
sums for the FFN boundary), then ``rms_norm_gated_residual``.

A graph holds ``LAUNCHES`` launches. Each figure is the median replay per
launch, max over the ranks; the per-rank medians follow.

The GPUs must be otherwise idle. A stage's grid waits on its peers while it
runs, so another workload that takes CUs on any GPU stretches every wait.

Run from ``tokenspeed-kernel/`` on 8 GPUs:
``python3 benchmarks/amd/gfx950/ergo/monokernel/boundary_ranks_bench.py``.
"""

from __future__ import annotations

import os
import socket
import sys
from datetime import timedelta

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

sys.path.insert(
    0,
    os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "../../../../../test/amd/gfx950/ops/monokernel",
    ),
)
sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../../../test")
)

from test_ergo_attn_boundary_gfx950 import _plan as attn_plan  # noqa: E402
from test_ergo_attn_boundary_gfx950 import boundary_kernel as attn_kernel  # noqa: E402
from test_ergo_ffn_boundary_gfx950 import _plan as ffn_plan  # noqa: E402
from test_ergo_ffn_boundary_gfx950 import boundary_kernel as ffn_kernel  # noqa: E402
from test_ergo_oproj_boundary_gfx950 import _plan as oproj_plan  # noqa: E402
from test_ergo_oproj_boundary_gfx950 import (  # noqa: E402
    oproj_boundary_kernel,
)
from tokenspeed_kernel.ops.communication._iris import (  # noqa: E402
    IrisGroup,
    get_or_create_context,
)
from tokenspeed_kernel.ops.communication.iris import create_iris_state  # noqa: E402
from tokenspeed_kernel.ops.gemm import mm  # noqa: E402
from tokenspeed_kernel.ops.residual import rms_norm_gated_residual  # noqa: E402
from tokenspeed_kernel_amd._extern import extern_compile_options  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import LAYER_SLOTS  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.monokernel.weights import (  # noqa: E402
    bf16_tiles,
)

HIDDEN, OWNED, WORLD, EPS, ATTN = 8192, 1024, 8, 1e-12, 1024
ROWS = {"attn": (7, 14), "ffn": (7, 14), "oproj": (7,)}
LAUNCHES = 10
REPLAYS = 100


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


def _graph(launch) -> torch.cuda.CUDAGraph:
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(LAUNCHES):
            launch()
    return graph


def _timed(fill, launch) -> float:
    """Time ``fill(); launch()`` minus ``fill()`` alone, both as graphs."""
    for _ in range(2):
        fill()
        launch()
    torch.cuda.synchronize()
    dist.barrier()

    def both():
        fill()
        launch()

    whole = _median_us(_graph(both))
    alone = _median_us(_graph(fill))
    return whole - alone


def _stamps(plan, region: str, rows: int, copies, words: torch.Tensor):
    """Pair indices of ``region``'s rows in each copy, and their payloads."""
    count = words.shape[-1]
    index = []
    for copy in copies:
        base = plan.offset(region) + (copy * plan.peer_copy(region) if copy else 0)
        for row in range(rows):
            start = base + row * plan.row_pairs
            index.append(torch.arange(start, start + count))
    payload = words.reshape(rows, count).to(torch.int64) & 0xFFFFFFFF
    return torch.cat(index), payload.repeat(len(copies), 1).reshape(-1)


def _stage_worker(me: int, rows: int, kind: str, ctx, group, out: list) -> None:
    device = torch.device(f"cuda:{me}")
    own = slice(me * OWNED, (me + 1) * OWNED)
    g = torch.Generator().manual_seed(1234 + rows)
    scale = 4 * torch.randn(HIDDEN, generator=g)
    gate = scale.sigmoid()
    carry = (1 - gate.square()).sqrt()

    def vec():
        return (1 + 0.2 * torch.randn(HIDDEN, generator=g))[own].contiguous().to(device)

    if kind == "oproj":
        # o_proj and the attention boundary in one launch; the host stands
        # in for attention's z.
        plan, kernel = oproj_plan(rows), oproj_boundary_kernel
        z = torch.randn(rows, ATTN, generator=g).bfloat16()
        w = (torch.randn(HIDDEN, ATTN, generator=g) / ATTN**0.5).bfloat16()
        sources = [("z", (0,), z.view(torch.int32))]
        stream = (4 * torch.randn(rows, OWNED, generator=g)).to(device)
        args = (
            bf16_tiles(w.to(device)),
            stream,
            vec(),
            gate[own].to(device),
            carry[own].to(device),
            vec(),
        )
    elif kind == "attn":
        plan, kernel = attn_plan(rows), attn_kernel
        partial = (2 * torch.randn(rows, WORLD * OWNED, generator=g)).bfloat16()
        sources = [("red", (0, 1), partial.view(torch.int32))]
        stream = (30 * torch.randn(rows, OWNED, generator=g)).to(device)
        args = (stream, vec(), gate[own].to(device), carry[own].to(device), vec())
    else:
        plan, kernel = ffn_plan(rows), ffn_kernel
        partial = 1.5 * torch.randn(rows, WORLD * 2 * OWNED, generator=g)
        hp = 30 * torch.randn(rows, OWNED, generator=g)
        sources = [
            ("red2", (0, 1), partial.view(torch.int32)),
            ("hp", (0,), hp.view(torch.int32)),
        ]
        h_out = torch.empty(rows, OWNED, device=device)
        args = (h_out, vec(), vec(), gate[own].to(device), carry[own].to(device), vec())
    scratch = ctx.zeros((plan.scratch_pairs,), dtype=torch.int64)
    group.finish_prepare()
    stamps = [
        tuple(t.to(device) for t in _stamps(plan, region, rows, copies, words))
        for region, copies, words in sources
    ]
    step = torch.full((1,), 100, dtype=torch.int32, device=device)

    def fill():
        # The next launch's tag, launch_tag(step, 0), on the inputs the
        # producer stages would have put.
        step.add_(1)
        tag = (step.to(torch.int64) * LAYER_SLOTS + 1) & 0xFFFFFFFF
        for index, payload in stamps:
            scratch.index_put_((index,), (tag << 32) | payload)

    def launch():
        kernel[(plan.grid,)](
            scratch,
            step,
            group.bases,
            *args,
            plan.key,
            me,
            num_warps=8,
            **extern_compile_options(),
        )

    out.append(_timed(fill, launch))


def _regular_worker(me: int, rows: int, kind: str, state, out: list) -> None:
    device = torch.device(f"cuda:{me}")
    dtype = state.dtype
    width = 2 if kind == "ffn" else 1
    g = torch.Generator().manual_seed(4321 + rows)
    scale = 4 * torch.randn(HIDDEN, generator=g)
    gate = scale.sigmoid().to(device)
    carry = (1 - gate.square()).sqrt()

    def vec():
        return (1 + 0.2 * torch.randn(HIDDEN, generator=g)).to(device)

    partial = torch.randn(width, rows, HIDDEN, generator=g).to(device, dtype)
    x = torch.empty_like(partial)
    if me == 0:
        n = x.numel()
        if state.lamport is not None and state.lamport.can_run(n):
            how = "lamport"
        elif state.tuned_staged is not None and n == state.tuned_staged.slots.shape[1]:
            how = "tuned one-shot"
        elif state.staged_two_shot is not None and state.staged_two_shot.can_run(n):
            how = "two-shot"
        else:
            how = "one-shot"
        print(f"{kind} rows={rows}: Iris {how} all-reduce of {n} {dtype}", flush=True)
    stream = (30 * torch.randn(rows, HIDDEN, generator=g)).to(device)
    gains = [vec() for _ in range(3)]

    z = torch.randn(rows, ATTN, generator=g).bfloat16().to(device)
    w = (torch.randn(HIDDEN, ATTN, generator=g) / ATTN**0.5).bfloat16().to(device)

    def fill():
        x.copy_(partial)

    def launch():
        if kind == "oproj":
            # The regular chain: the decode GEMM's BF16 partial, then the
            # all-reduce in place and the boundary.
            reduced = state.all_reduce(mm(z, w).unsqueeze(0), safe=False)
        else:
            reduced = state.all_reduce(x, safe=False)
        if kind in ("attn", "oproj"):
            rms_norm_gated_residual(
                stream, reduced[0], None, None, gains[0], gate, carry, gains[1], EPS
            )
        else:
            rms_norm_gated_residual(
                stream,
                reduced[1],
                reduced[0],
                gains[2],
                gains[0],
                gate,
                carry,
                gains[1],
                EPS,
            )

    out.append(_timed(fill, launch))


def _worker(me: int, port: int, path: str, kind: str, results) -> None:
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
        times = []
        if path == "stage":
            ctx = get_or_create_context(heap_size=256 << 20)
            group = IrisGroup(ctx, dist.group.WORLD, me, device)
            for rows in ROWS[kind]:
                _stage_worker(me, rows, kind, ctx, group, times)
        else:
            width = 2 if kind == "ffn" else 1
            state = create_iris_state(
                group=dist.group.WORLD,
                rank_in_group=me,
                staged_max_numel=width * 16 * HIDDEN,
                producer_direct_max_numel=0,
                dtype=torch.float32 if kind == "ffn" else torch.bfloat16,
                heap_size=None,
                device=device,
            )
            for rows in ROWS[kind]:
                _regular_worker(me, rows, kind, state, times)
        gathered = [torch.empty(len(times), dtype=torch.float64) for _ in range(WORLD)]
        dist.all_gather(gathered, torch.tensor(times, dtype=torch.float64))
        if me == 0:
            results[(path, kind)] = torch.stack(gathered).T.tolist()
    finally:
        dist.destroy_process_group()


def _port() -> int:
    with socket.socket() as sock:
        sock.bind(("", 0))
        return sock.getsockname()[1]


def main() -> None:
    assert torch.cuda.device_count() >= WORLD, f"requires {WORLD} GPUs"
    with mp.Manager() as manager:
        results = manager.dict()
        kinds = sys.argv[1:] or ["attn", "ffn"]
        for kind in kinds:
            for path in ("stage", "regular"):
                mp.spawn(
                    _worker,
                    args=(_port(), path, kind, results),
                    nprocs=WORLD,
                    join=True,
                )
        for kind in kinds:
            for i, rows in enumerate(ROWS[kind]):
                stage = results[("stage", kind)][i]
                regular = results[("regular", kind)][i]
                print(
                    f"BENCH8 {kind} boundary rows={rows}: stage {max(stage):.2f} us | "
                    f"regular {'mm + ' if kind == 'oproj' else ''}"
                    f"Iris all-reduce + rms_norm_gated_residual "
                    f"{max(regular):.2f} us (8 ranks, max over ranks)",
                    flush=True,
                )
                print(
                    f"  per rank: stage {[round(t, 2) for t in stage]}, "
                    f"regular {[round(t, 2) for t in regular]}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
