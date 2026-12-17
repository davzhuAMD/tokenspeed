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

"""Ergo's post-attention layer launch on 8 ranks with real peers: CUDA-graph
time per launch on cold weights.

Every process runs its rank program on its own GPU. A graph holds one launch
for each of ``LAYERS`` layers, each with its own weights (about 1.2 GB a
rank, far past the 256 MB memory-side cache), chained as in a forward (each
launch's ``h_out`` is the next one's ``h``), then advances the step, as a
forward does. So every launch streams its weights from HBM and waits for its
peers' puts of the same launch. Each figure is the median replay per launch,
max over the ranks; the per-rank medians follow.

The regular chain is timed the same way, with the same weights: the decode
GEMM ``mm`` of o_proj, the Iris BF16 all-reduce, ``rms_norm_gated_residual``,
the router ``mm`` and ``sigmoid_bias_topk_fp32``, the shared expert's ``mm``,
``relu2`` and ``mm``, the EP8 experts' ``relu2_moe_routes`` and
``expert_norm_combine``, the joint FP32 all-reduce of the shared and routed
partials (``IrisAllReduce`` picks the algorithm), and the FFN boundary's
``rms_norm_gated_residual``. Its residual holds whole rows, as the regular
path's does.

The GPUs must be otherwise idle: a launch's grid waits on its peers, so
another workload's CTAs on any GPU stretch every wait.

Run from ``tokenspeed-kernel/`` on 8 GPUs:
``python3 benchmarks/amd/gfx950/ergo/monokernel/layer_bench.py [rows ...]``.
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

from test_ergo_layer_gfx950 import Weights  # noqa: E402
from tokenspeed_kernel.ops.activation import relu2  # noqa: E402
from tokenspeed_kernel.ops.communication._iris import (  # noqa: E402
    IrisGroup,
    get_or_create_context,
)
from tokenspeed_kernel.ops.communication.iris import create_iris_state  # noqa: E402
from tokenspeed_kernel.ops.gemm import mm  # noqa: E402
from tokenspeed_kernel.ops.moe import (  # noqa: E402
    expert_norm_combine,
    relu2_moe_routes,
    sigmoid_bias_topk_fp32,
)
from tokenspeed_kernel.ops.residual import rms_norm_gated_residual  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.monokernel.ergo import layer  # noqa: E402

WORLD, HIDDEN, OWNED, ATTN, EPS = 8, 8192, 1024, 1024, 1e-12
SCALING = 2 * 2**0.5
LAYERS = 8  # an even count: the peer copy alternates across steps too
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
        if i % 8 == 7:
            torch.cuda.synchronize()
    torch.cuda.synchronize()
    times = sorted(s.elapsed_time(e) for s, e in zip(start, end))
    dist.barrier()
    return times[REPLAYS // 2] * 1e3 / LAYERS


def _worker(me: int, port: int, rows_list, results) -> None:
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
        plans = {
            r: layer.layer_plan(rows=r, chain=1, check_parity=False) for r in rows_list
        }
        scratch = ctx.zeros(
            (max(p.scratch_pairs for p in plans.values()),), dtype=torch.int64
        )
        group.finish_prepare()
        # The regular chain's all-reduces, on the same heap.
        bf16_ar, fp32_ar = (
            create_iris_state(
                group=dist.group.WORLD,
                rank_in_group=me,
                staged_max_numel=width * max(rows_list) * HIDDEN,
                producer_direct_max_numel=0,
                dtype=dtype,
                heap_size=None,
                device=device,
            )
            for width, dtype in ((1, torch.bfloat16), (2, torch.float32))
        )
        own = slice(me * OWNED, (me + 1) * OWNED)
        weights = [Weights(i, me, None, device) for i in range(LAYERS)]
        step = torch.full((1,), 100, dtype=torch.int32, device=device)
        times = []
        for rows in rows_list:
            g = torch.Generator().manual_seed(1000 * me + rows)
            z = [
                torch.randn(rows, ATTN, generator=g).bfloat16().to(device)
                for _ in range(LAYERS)
            ]
            hs = [
                (4 * torch.randn(rows, OWNED, generator=g)).to(device)
                for _ in range(LAYERS + 1)
            ]
            a_out = [
                torch.empty(rows, HIDDEN, dtype=torch.bfloat16, device=device)
                for _ in range(LAYERS)
            ]

            def forward(compile_only: bool) -> None:
                for i in range(LAYERS):
                    layer.launch_gluon_ergo_layer_gfx950(
                        weights[i].packed,
                        z=z[i],
                        h=hs[i],
                        h_out=hs[i + 1],
                        a_out=a_out[i],
                        next_gain=weights[(i + 1) % LAYERS]
                        .input_gain[own]
                        .contiguous(),
                        scratch=scratch,
                        step=step,
                        peer_bases=group.bases,
                        layer=i,
                        chain=1,
                        trace_buf=None,
                        stuck_rec=None,
                        check_parity=False,
                        compile_only=compile_only,
                    )
                    if compile_only:
                        return
                step.add_(1)

            forward(True)
            dist.barrier()
            forward(False)
            torch.cuda.synchronize()
            dist.barrier()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                forward(False)
            times.append(_median_us(graph))

            stream = [
                (4 * torch.randn(rows, HIDDEN, generator=g)).to(device)
                for _ in range(1)
            ]

            def regular() -> None:
                h = stream[0]
                for i in range(LAYERS):
                    w = weights[i]
                    b = bf16_ar.all_reduce(mm(z[i], w.o_proj), safe=False)
                    h, x = rms_norm_gated_residual(
                        h,
                        b,
                        None,
                        None,
                        w.post_attn_gain,
                        w.attn_branch,
                        w.attn_stream,
                        w.ffn_gain,
                        EPS,
                    )
                    logits = mm(x, w.router, out_dtype=torch.float32)
                    route_w, ids = sigmoid_bias_topk_fp32(
                        logits, w.router_bias, 8, SCALING, torch.bfloat16
                    )
                    joint = torch.empty(2, rows, HIDDEN, device=device)
                    sh = relu2(
                        mm(x, w.shared_up),
                        torch.empty(rows, OWNED, dtype=torch.bfloat16, device=device),
                        fp8_scale=None,
                    )
                    mm(sh, w.shared_down, out_dtype=torch.float32, out=joint[0])
                    routes = relu2_moe_routes(
                        x,
                        ids,
                        w.expert_start,
                        w.up,
                        w.down,
                        w.up_scale,
                        w.down_scale,
                        output_dtype=torch.bfloat16,
                    )
                    expert_norm_combine(
                        routes,
                        ids,
                        route_w,
                        w.expert_gain,
                        w.expert_start,
                        EPS,
                        out=joint[1],
                    )
                    joint = fp32_ar.all_reduce(joint, safe=False)
                    h, _ = rms_norm_gated_residual(
                        h,
                        joint[1],
                        joint[0],
                        w.shared_gain,
                        w.post_ffn_gain,
                        w.ffn_branch,
                        w.ffn_stream,
                        weights[(i + 1) % LAYERS].input_gain,
                        EPS,
                    )

            regular()
            torch.cuda.synchronize()
            dist.barrier()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                regular()
            times.append(_median_us(graph))
        gathered = [torch.empty(len(times), dtype=torch.float64) for _ in range(WORLD)]
        dist.all_gather(gathered, torch.tensor(times, dtype=torch.float64))
        if me == 0:
            per_case = torch.stack(gathered).T.tolist()
            results["layer"] = per_case[0::2]
            results["regular"] = per_case[1::2]
    finally:
        dist.destroy_process_group()


def _port() -> int:
    with socket.socket() as sock:
        sock.bind(("", 0))
        return sock.getsockname()[1]


def main() -> None:
    assert torch.cuda.device_count() >= WORLD, f"requires {WORLD} GPUs"
    rows_list = [int(a) for a in sys.argv[1:]] or [1, 7, 14, 16]
    with mp.Manager() as manager:
        results = manager.dict()
        mp.spawn(_worker, args=(_port(), rows_list, results), nprocs=WORLD, join=True)
        for rows, launch, chain in zip(rows_list, results["layer"], results["regular"]):
            print(
                f"BENCH8 rows={rows}: layer launch {max(launch):.2f} us, regular "
                f"chain {max(chain):.2f} us per layer (cold weights, 8 ranks, "
                f"max over ranks); per rank {[round(t, 2) for t in launch]} | "
                f"{[round(t, 2) for t in chain]}",
                flush=True,
            )


if __name__ == "__main__":
    main()
