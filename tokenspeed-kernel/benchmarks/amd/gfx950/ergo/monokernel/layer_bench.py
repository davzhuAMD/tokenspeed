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

With ``--routing FILE`` (a recorded production routing,
``ergo_topk_c{1,2,8}.pt``: per step, every MoE layer's top-8 ids), each launch
routes its rows exactly as a recorded step and layer did. ``--from-rows N``
takes the first rows of recorded steps of ``N`` rows (the first 4 requests of
a c8 step of 8 requests give a 28-row step). That routing sets
the experts' cost and the EP8 skew. To force it, the FFN input of row ``r`` is
one-hot at column ``r``: the attention gate passes the stream through
(branch coefficient 0, stream 1), the stream is one-hot, and the router
weight holds 1 at column ``r`` for row ``r``'s 8 experts. Their scores then
saturate to 1 against 0.5 for every other expert, under a zero bias. Both
paths route the same. Values do not change a GEMV's time.

The single launch serves at most 16 rows (``layer.LAYER_MAX_ROWS``); past
that only the split and the regular chain run.

The GPUs must be otherwise idle: a launch's grid waits on its peers, so
another workload's CTAs on any GPU stretch every wait.

Run from ``tokenspeed-kernel/`` on 8 GPUs:
``python3 benchmarks/amd/gfx950/ergo/monokernel/layer_bench.py [--routing FILE
[--from-rows N]] [rows ...]``.
"""

from __future__ import annotations

import argparse
import copy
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

from test_ergo_layer_gfx950 import Weights, layer_tensors  # noqa: E402
from tokenspeed_kernel.ops.activation import relu2  # noqa: E402
from tokenspeed_kernel.ops.communication._iris import (  # noqa: E402
    IrisGroup,
    get_or_create_context,
)
from tokenspeed_kernel.ops.communication.iris import create_iris_state  # noqa: E402
from tokenspeed_kernel.ops.gemm import mm  # noqa: E402
from tokenspeed_kernel.ops.model.ergo.monokernel import (  # noqa: E402
    prepare_ergo_layer,
)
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
SAMPLES = 4  # disjoint samples of a recorded routing (--sample)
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


def _routed(w: Weights, ids: torch.Tensor, rank: int) -> Weights:
    """``w`` with its routing forced to ``ids`` (``[rows, 8]``) for one-hot
    inputs (see the module docstring), packed again."""
    device = w.router.device
    f = copy.copy(w)
    f.router = torch.zeros_like(w.router)
    for r in range(ids.shape[0]):
        f.router[ids[r].to(device), r] = 1.0
    f.router_bias = torch.zeros_like(w.router_bias)
    f.attn_branch = torch.zeros_like(w.attn_branch)
    f.attn_stream = torch.ones_like(w.attn_stream)
    f.ffn_gain = torch.ones_like(w.ffn_gain)
    f.packed = prepare_ergo_layer(
        layer.MAX_ROWS, layer_tensors(f, None), WORLD, rank
    ).weights
    return f


def _recorded(
    path: str, rows: int, sample: int, from_rows: int | None = None
) -> list[torch.Tensor]:
    """``LAYERS`` recorded top-8s of ``rows`` rows: steps of that many rows
    (or the first ``rows`` rows of steps of ``from_rows`` rows), each at
    another MoE layer. Samples ``0 .. SAMPLES - 1`` take disjoint steps."""
    recorded_rows = rows if from_rows is None else from_rows
    if recorded_rows < rows:
        raise ValueError(f"{rows} rows from steps of {recorded_rows}")
    steps = [s for s in torch.load(path, map_location="cpu")["steps"]]
    steps = [s for s in steps if s["rows"] == recorded_rows]
    stride = len(steps) // (LAYERS * SAMPLES)
    if stride < 1:
        raise ValueError(f"{path}: {len(steps)} steps of {recorded_rows} rows")
    layers = steps[0]["ids"].shape[0]
    return [
        steps[(i * SAMPLES + sample) * stride]["ids"][
            (5 + 7 * i + 13 * sample) % layers
        ][:rows].long()
        for i in range(LAYERS)
    ]


def _worker(me: int, port: int, rows_list, routing, sample, from_rows, results) -> None:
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
        plans = [
            plan_of(rows=r, chain=1, check_parity=False)
            for r in rows_list
            for plan_of in (layer.layer_plan, layer.front_plan)
            if plan_of is layer.front_plan or r <= layer.LAYER_MAX_ROWS
        ]
        scratch = ctx.zeros((max(p.scratch_pairs for p in plans),), dtype=torch.int64)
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
        weights = [Weights(i, me, None, device, "rows") for i in range(LAYERS)]
        step = torch.full((1,), 100, dtype=torch.int32, device=device)
        times = []
        for rows in rows_list:
            g = torch.Generator().manual_seed(1000 * me + rows)
            z = [
                torch.randn(rows, ATTN, generator=g).bfloat16().to(device)
                for _ in range(LAYERS)
            ]
            if routing is None:
                sets = weights
                # The same stream on every rank (whole rows for the regular
                # chain, owned columns for the launch).
                stream = (
                    4
                    * torch.randn(
                        rows, HIDDEN, generator=torch.Generator().manual_seed(rows)
                    )
                ).to(device)
            else:
                sets = [
                    _routed(w, ids, me)
                    for w, ids in zip(
                        weights, _recorded(routing, rows, sample, from_rows)
                    )
                ]
                stream = torch.zeros(rows, HIDDEN, device=device)
                stream[torch.arange(rows), torch.arange(rows)] = 4.0
            # Each launch reads its own input: the layers are not chained, so a
            # forced routing holds in every launch.
            hs = [stream[:, own].contiguous() for _ in range(LAYERS)]
            h_outs = [torch.empty_like(hs[0]) for _ in range(LAYERS)]
            a_out = [
                torch.empty(rows, HIDDEN, dtype=torch.bfloat16, device=device)
                for _ in range(LAYERS)
            ]

            def forward(compile_only: bool) -> None:
                for i in range(LAYERS):
                    layer.launch_gluon_ergo_layer_gfx950(
                        sets[i].packed,
                        z=z[i],
                        h=hs[i],
                        h_out=h_outs[i],
                        a_out=a_out[i],
                        next_gain=sets[(i + 1) % LAYERS].input_gain[own].contiguous(),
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

            if rows <= layer.LAYER_MAX_ROWS:
                forward(True)
                dist.barrier()
                forward(False)
                torch.cuda.synchronize()
                dist.barrier()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    forward(False)
                times.append(_median_us(graph))
            else:
                times.append(float("nan"))

            # The split: front launch (its route table included), the regular
            # EP8 expert projections, back launch (their norm and sum
            # included), on one set of hand-off buffers, as serving runs it.
            bufs = layer.split_buffers(rows, device)

            def split(compile_only: bool) -> None:
                for i in range(LAYERS):
                    w = sets[i]
                    shared_args = dict(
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
                    layer.launch_gluon_ergo_layer_front_gfx950(
                        w.packed, z=z[i], h=hs[i], buffers=bufs, **shared_args
                    )
                    if compile_only:
                        # An empty route table: the projections compile only.
                        bufs.expert_starts.zero_()
                        bufs.tile_ends.zero_()
                    layer.launch_split_experts_gfx950(w.packed, bufs)
                    layer.launch_gluon_ergo_layer_back_gfx950(
                        w.packed,
                        buffers=bufs,
                        h_out=h_outs[i],
                        a_out=a_out[i],
                        next_gain=sets[(i + 1) % LAYERS].input_gain[own].contiguous(),
                        front_outputs=None,
                        experts_in_launch=False,
                        **shared_args,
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
            times.append(_median_us(graph))

            def regular() -> None:
                for i in range(LAYERS):
                    w = sets[i]
                    b = bf16_ar.all_reduce(mm(z[i], w.o_proj), safe=False)
                    h, x = rms_norm_gated_residual(
                        stream,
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
                    rms_norm_gated_residual(
                        h,
                        joint[1],
                        joint[0],
                        w.shared_gain,
                        w.post_ffn_gain,
                        w.ffn_branch,
                        w.ffn_stream,
                        sets[(i + 1) % LAYERS].input_gain,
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
            results["layer"] = per_case[0::3]
            results["split"] = per_case[1::3]
            results["regular"] = per_case[2::3]
    finally:
        dist.destroy_process_group()


def _port() -> int:
    with socket.socket() as sock:
        sock.bind(("", 0))
        return sock.getsockname()[1]


def main() -> None:
    assert torch.cuda.device_count() >= WORLD, f"requires {WORLD} GPUs"
    parser = argparse.ArgumentParser()
    parser.add_argument("--routing", default=None, help="a recorded routing .pt")
    parser.add_argument(
        "--sample",
        type=int,
        default=0,
        help=f"which of {SAMPLES} disjoint samples of the recorded steps",
    )
    parser.add_argument(
        "--from-rows",
        type=int,
        default=None,
        help="take the first rows of recorded steps of this many rows",
    )
    parser.add_argument("rows", type=int, nargs="*", default=[1, 7, 14, 16])
    args = parser.parse_args()
    routing = (
        "random"
        if args.routing is None
        else f"{os.path.basename(args.routing)} sample {args.sample}"
        + ("" if args.from_rows is None else f" first rows of {args.from_rows}")
    )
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
                results,
            ),
            nprocs=WORLD,
            join=True,
        )
        for rows, launch, split, chain in zip(
            args.rows, results["layer"], results["split"], results["regular"]
        ):
            print(
                f"BENCH8 rows={rows} ({routing} routing): layer launch "
                f"{max(launch):.2f} us, split {max(split):.2f} us, regular chain "
                f"{max(chain):.2f} us per layer (cold weights, 8 ranks, max over "
                f"ranks)",
                flush=True,
            )


if __name__ == "__main__":
    main()
