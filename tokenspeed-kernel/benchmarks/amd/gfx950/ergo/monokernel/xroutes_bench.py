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

"""Ergo's split layer with the expert projections in its back launch
(``xroutes``) against the split around the regular projections, on 8 ranks:
CUDA-graph time per layer on cold weights, in same-session ABBA rounds.

Every arm runs, for each of ``LAYERS`` layers with their own weights, the
split as the gold configuration serves it at 5-16 rows: tiled expert scales
and the back launch folding the next layer's attention front.

* ``split``: the front launch, the regular EP8 up and down projections
  (``launch_split_experts_gfx950``) on checkpoint-order weights, the back
  launch: four launches a layer (R8 gold).
* ``splitb``: the same on weights in the MFMA-block order
  (``Relu2WeightLayout.BLOCKS``), which the projections load into registers
  (``gluon_relu2_moe_routes_blocks_gfx950``): four launches.
* ``inlaunch``: the front launch, then the back launch running the
  projections itself on the same MFMA-block weights, with the same K loop:
  two launches.
* ``fused``: the half in one launch (``fused_plan``): the front stages,
  the projections, the back stages.

So ``splitb - split`` is the projections' kernel, ``inlaunch - splitb`` the
launch structure, ``fused - inlaunch`` the last launch boundary. A round
times ``split, splitb, inlaunch, fused`` and back; each figure is the median
replay per layer of ``REPLAYS`` replays, max over the ranks. A delta of a round is the difference of the two arms'
means in it. Before timing, one eager pass of each arm must leave the same
residual and next-layer q, k and v, bit for bit, and each arm must leave its
eager bits again after the timed replays.

``--stress N`` then runs N rounds that each move every row's routing to
another row (a seeded permutation of the rows' one-hot inputs, the same on
every rank) and replay each arm's graph ``--stress-replays`` times back to
back, the step and so every tag advancing each replay and the ranks drifting
apart between replays; after each round every arm must hold the split's
bits.

``--routing FILE`` routes each launch's rows as a recorded production step
and layer did (``layer_bench``). The GPUs must be otherwise idle.

Run from ``tokenspeed-kernel/`` on 8 GPUs:
``python3 benchmarks/amd/gfx950/ergo/monokernel/xroutes_bench.py
[--routing FILE] [--rounds N] [rows ...]``.
"""

from __future__ import annotations

import argparse
import dataclasses
import os
import socket
import statistics
import sys
from datetime import timedelta

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

from front_bench import POSITIONS, REPLAYS, VERIFY_ROWS, _median_us  # noqa: E402
from layer_bench import LAYERS, _recorded, _routed  # noqa: E402
from test_ergo_layer_gfx950 import (  # noqa: E402
    Weights,
    front_tensors,
    in_launch_packed,
    rope_table,
)
from tokenspeed_kernel.ops.communication._iris import (  # noqa: E402
    IrisGroup,
    get_or_create_context,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.ergo import layer  # noqa: E402

WORLD, HIDDEN, OWNED, ATTN, HEAD_DIM = 8, 8192, 1024, 1024, 128
ARMS = ("split", "splitb", "inlaunch", "fused")
ORDER = ARMS + ARMS[::-1]
LAUNCHES = {"split": 4, "splitb": 4, "inlaunch": 2, "fused": 1}


def _worker(
    me: int,
    port: int,
    rows_list,
    routing,
    rounds: int,
    stress: int,
    stress_replays: int,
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
        # The split's two plans share one layout, either back launch's too.
        scratch = ctx.zeros(
            (
                max(
                    layer.front_plan(
                        rows=r, chain=VERIFY_ROWS, check_parity=False
                    ).scratch_pairs
                    for r in rows_list
                ),
            ),
            dtype=torch.int64,
        )
        group.finish_prepare()
        own = slice(me * OWNED, (me + 1) * OWNED)
        weights = [Weights(i, me, None, device, "tiles") for i in range(LAYERS)]
        table = rope_table(device)
        step = torch.full((1,), 100, dtype=torch.int32, device=device)
        for rows in rows_list:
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
                    for w, ids in zip(weights, _recorded(routing, rows, 0, None))
                ]
                stream = torch.zeros(rows, HIDDEN, device=device)
                stream[torch.arange(rows), torch.arange(rows)] = 4.0
            hs = [stream[:, own].contiguous() for _ in range(LAYERS)]
            nxt = [sets[(i + 1) % LAYERS] for i in range(LAYERS)]
            folded = [
                dataclasses.replace(
                    sets[i].packed,
                    front=layer.pack_front(**front_tensors(nxt[i], table)),
                )
                for i in range(LAYERS)
            ]
            blocks = [in_launch_packed(p) for p in folded]
            packed = {
                "split": folded,
                "splitb": [
                    dataclasses.replace(p, experts_in_launch=False) for p in blocks
                ],
                "inlaunch": blocks,
                "fused": blocks,
            }
            positions = torch.randint(
                0, POSITIONS, (rows,), generator=torch.Generator().manual_seed(rows)
            ).to(device)
            # Each arm's outputs: the residual and the next layer's q, k, v.
            h_outs = {a: [torch.empty_like(hs[0]) for _ in range(LAYERS)] for a in ARMS}
            fronts = {
                a: [
                    layer.FrontOutputs(
                        positions=positions,
                        q=torch.empty(rows, ATTN, dtype=torch.bfloat16, device=device),
                        k=torch.empty(
                            rows, HEAD_DIM, dtype=torch.bfloat16, device=device
                        ),
                        v=torch.empty(
                            rows, HEAD_DIM, dtype=torch.bfloat16, device=device
                        ),
                        cache=None,
                    )
                    for _ in range(LAYERS)
                ]
                for a in ARMS
            }
            a_out = torch.empty(rows, HIDDEN, dtype=torch.bfloat16, device=device)
            bufs = layer.split_buffers(rows, device)

            def forward(arm: str, compile_only: bool) -> None:
                for i in range(LAYERS):
                    w = packed[arm][i]
                    shared_args = dict(
                        scratch=scratch,
                        step=step,
                        peer_bases=group.bases,
                        layer=i,
                        chain=VERIFY_ROWS,
                        trace_buf=None,
                        stuck_rec=None,
                        check_parity=False,
                        compile_only=compile_only,
                    )
                    if arm == "fused":
                        layer.launch_gluon_ergo_layer_fused_gfx950(
                            w,
                            z=z[i],
                            h=hs[i],
                            h_out=h_outs[arm][i],
                            a_out=a_out,
                            next_gain=nxt[i].input_gain[own].contiguous(),
                            buffers=bufs,
                            front_outputs=fronts[arm][i],
                            **shared_args,
                        )
                        if compile_only:
                            return
                        continue
                    layer.launch_gluon_ergo_layer_front_gfx950(
                        w, z=z[i], h=hs[i], buffers=bufs, **shared_args
                    )
                    if compile_only:
                        # An empty route table: the projections compile only.
                        bufs.expert_starts.zero_()
                        bufs.tile_ends.zero_()
                    if not w.experts_in_launch:
                        layer.launch_split_experts_gfx950(w, bufs)
                    layer.launch_gluon_ergo_layer_back_gfx950(
                        w,
                        buffers=bufs,
                        h_out=h_outs[arm][i],
                        a_out=a_out,
                        next_gain=nxt[i].input_gain[own].contiguous(),
                        front_outputs=fronts[arm][i],
                        **shared_args,
                    )
                    if compile_only:
                        return
                step.add_(1)

            def written(arm: str) -> list[torch.Tensor]:
                return h_outs[arm] + [
                    getattr(f, name) for f in fronts[arm] for name in ("q", "k", "v")
                ]

            for arm in ARMS:
                forward(arm, True)
                dist.barrier()
            torch.cuda.synchronize()
            dist.barrier()
            # One eager pass of each arm: the same bits.
            for arm in ARMS:
                forward(arm, False)
                torch.cuda.synchronize()
                dist.barrier()
            bits = all(
                torch.equal(a, b)
                for other in ARMS[1:]
                for a, b in zip(written("split"), written(other))
            )
            eager = {a: [t.clone() for t in written(a)] for a in ARMS}
            graphs = {}
            for arm in ARMS:
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    forward(arm, False)
                graphs[arm] = graph
            torch.cuda.synchronize()
            dist.barrier()
            times = []
            for _ in range(rounds):
                for arm in ORDER:
                    times.append(_median_us(graphs[arm]))
            # The timed replays leave each arm's eager bits.
            replayed = all(
                torch.equal(a, b)
                for arm in ARMS
                for a, b in zip(written(arm), eager[arm])
            )
            # Rounds in which each arm but the split differs from the split.
            stressed = [0] * (len(ARMS) - 1)
            base = [h.clone() for h in hs]
            for k in range(stress):
                perm = torch.randperm(
                    rows, generator=torch.Generator().manual_seed(rows * 1000 + k)
                ).to(device)
                for h, b in zip(hs, base):
                    h.copy_(b[perm])
                for arm in ORDER[: len(ARMS)]:
                    for _ in range(stress_replays):
                        graphs[arm].replay()
                    torch.cuda.synchronize()
                dist.barrier()
                for j, other in enumerate(ARMS[1:]):
                    stressed[j] += int(
                        not all(
                            torch.equal(a, b)
                            for a, b in zip(written("split"), written(other))
                        )
                    )
            for h, b in zip(hs, base):
                h.copy_(b)
            gathered = [
                torch.empty(len(times), dtype=torch.float64) for _ in range(WORLD)
            ]
            dist.all_gather(gathered, torch.tensor(times, dtype=torch.float64))
            ok = [
                torch.empty(2 + len(stressed), dtype=torch.int32) for _ in range(WORLD)
            ]
            dist.all_gather(
                ok,
                torch.tensor([int(bits), int(replayed), *stressed], dtype=torch.int32),
            )
            if me == 0:
                results[rows] = (
                    torch.stack(gathered).max(dim=0).values.tolist(),
                    all(int(o[0]) for o in ok),
                    all(int(o[1]) for o in ok),
                    [max(int(o[2 + j]) for o in ok) for j in range(len(stressed))],
                )
            del graphs
    finally:
        dist.destroy_process_group()


def _port() -> int:
    with socket.socket() as sock:
        sock.bind(("", 0))
        return sock.getsockname()[1]


def _report(
    rows: int,
    routing: str,
    times: list[float],
    bits: bool,
    replayed: bool,
    stressed: list[int],
    stress: int,
    stress_replays: int,
) -> None:
    """Print one row count's figures (``times``: the max over the ranks of
    every measurement, in ``ORDER`` per round)."""
    per = len(ORDER)
    rounds = [times[i : i + per] for i in range(0, len(times), per)]
    arm = {
        a: [r[j] for r in rounds for j, b in enumerate(ORDER) if b == a] for a in ARMS
    }

    def mean_of(r: list[float], a: str) -> float:
        return statistics.fmean(r[j] for j, b in enumerate(ORDER) if b == a)

    def compare(a: str, b: str) -> str:
        delta = [mean_of(r, a) - mean_of(r, b) for r in rounds]
        ratio = [mean_of(r, a) / mean_of(r, b) for r in rounds]
        return (
            f"{a} - {b} {statistics.median(delta):+.2f} us per layer (rounds "
            f"{min(delta):+.2f} .. {max(delta):+.2f}), ratio "
            f"{statistics.median(ratio):.4f} ({min(ratio):.4f} .. "
            f"{max(ratio):.4f})"
        )

    med = {a: statistics.median(v) for a, v in arm.items()}
    print(
        f"BENCH8X rows={rows} ({routing} routing, chain {VERIFY_ROWS}, folded "
        f"front, tiled scales, {len(rounds)} ABBA rounds x {REPLAYS} replays): "
        + ", ".join(f"{a} ({LAUNCHES[a]} launches) {med[a]:.2f} us" for a in ARMS)
        + " per layer (medians, max over ranks); "
        + "; ".join(
            compare(a, b)
            for a, b in (
                ("fused", "split"),
                ("inlaunch", "split"),
                ("fused", "inlaunch"),
                ("inlaunch", "splitb"),
                ("splitb", "split"),
            )
        )
        + f"; bits equal: {bits}, after the timed replays: {replayed}; stress "
        f"{stress} rounds x {stress_replays} replays an arm, rounds with bits "
        f"differing from the split's (max over ranks): "
        + ", ".join(f"{a} {n}" for a, n in zip(ARMS[1:], stressed)),
        flush=True,
    )


def main() -> None:
    assert torch.cuda.device_count() >= WORLD, f"requires {WORLD} GPUs"
    parser = argparse.ArgumentParser()
    parser.add_argument("--routing", default=None, help="a recorded routing .pt")
    parser.add_argument("--rounds", type=int, default=10, help="ABBA rounds")
    parser.add_argument(
        "--stress",
        type=int,
        default=0,
        help="rounds of row-permuted routing after the timing (0: none)",
    )
    parser.add_argument(
        "--stress-replays",
        type=int,
        default=25,
        help="back-to-back graph replays an arm in a stress round",
    )
    parser.add_argument("rows", type=int, nargs="*", default=[7, 14])
    args = parser.parse_args()
    for rows in args.rows:
        if rows not in layer.FRONT_FOLD_ROWS or rows % VERIFY_ROWS:
            raise SystemExit(
                f"{rows} rows: the fold takes whole {VERIFY_ROWS}-row verifies "
                f"in {min(layer.FRONT_FOLD_ROWS)}-{max(layer.FRONT_FOLD_ROWS)} rows"
            )
    routing = "random" if args.routing is None else os.path.basename(args.routing)
    with mp.Manager() as manager:
        results = manager.dict()
        mp.spawn(
            _worker,
            args=(
                _port(),
                args.rows,
                args.routing,
                args.rounds,
                args.stress,
                args.stress_replays,
                results,
            ),
            nprocs=WORLD,
            join=True,
        )
        for rows in args.rows:
            times, bits, replayed, stressed = results[rows]
            _report(
                rows,
                routing,
                times,
                bits,
                replayed,
                stressed,
                args.stress,
                args.stress_replays,
            )


if __name__ == "__main__":
    main()
