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

"""Ergo's split launch with the next layer's attention front folded into its
back launch, against the regular front after it, on 8 ranks: CUDA-graph time
per layer on cold weights, in same-session ABBA rounds.

Each arm runs, for each of ``LAYERS`` layers with their own weights, the
split as serving runs it (the front launch with its route table, the regular
EP8 expert projections, the back launch), then the next layer's attention
front up to its K/V cache write. Attention itself, the same in both arms, is
left out.

* ``regular``: the back launch writes the next input ``a_out``; the next
  layer projects it with the decode GEMM ``mm`` (its ``wqkv`` shard) and runs
  the GQA prologue (per-head RMSNorm, GPT-J RoPE on a sliding layer, the K/V
  write, the BF16 query), as ``PagedAttention.forward`` does.
* ``folded``: the back launch ends with the next layer's q, k and v; the
  prologue only writes K/V, as ``PagedAttention.store_prepared`` does.
* ``kv``: as ``folded``, and the back launch also writes the next layer's K/V
  into its cache (``--ergo-monokernel-kv-write``): no prologue launch.
* ``split``: the split alone, writing ``a_out``: the reference that the
  fronts' cost is read against.

``--experts-in-launch`` runs every arm's routed experts in the back launch
(V1b-lite, MFMA-block weights) instead of the split's expert launches;
``--fused`` runs the half as one launch with the experts in it (R9-H035).

``--kv-dtype fp8`` gives the next layer a unit-scale FP8 (E4M3) cache, whose
decode reads FP8 queries: ``regular`` runs the prologue with an FP8 query,
``kv`` folds into an FP8 query and cache (R9-H045). ``folded`` has no FP8 form
(``store_prepared`` would convert the BF16 k and v rows a second time).

``--arms A,B`` picks the pair (default ``regular,folded``); a round times
``A, B, split, split, B, A``; each figure is the median replay per layer of
``REPLAYS`` replays, max over the ranks. The delta of a round is the mean of
its two B figures minus the mean of its two A ones. Before timing, one eager
pass of each arm must leave the same query and K/V cache rows, bit for
bit. After the timed replays one replay of each must leave them again.
``--stress N`` then runs N rounds that each move every row's routing to
another row (a seeded permutation of the rows' one-hot inputs, the same on
every rank) and replay the A and the B graph ``--stress-replays`` times back
to back (the tags advancing, the ranks drifting apart between replays); after
each round both must hold the same bits.

``--routing FILE`` routes each launch's rows as a recorded production step
and layer did (``layer_bench``). The GPUs must be otherwise idle.

Run from ``tokenspeed-kernel/`` on 8 GPUs:
``python3 benchmarks/amd/gfx950/ergo/monokernel/front_bench.py --scale-layout
{rows,tiles} [--arms A,B] [--experts-in-launch | --fused] [--kv-dtype {bf16,fp8}]
[--routing FILE] [--rounds N] [--stress N] [--stress-replays R] [rows ...]``.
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

from layer_bench import LAYERS, _recorded, _routed  # noqa: E402
from test_ergo_layer_gfx950 import (  # noqa: E402
    Weights,
    front_tensors,
    in_launch_packed,
    rope_table,
)
from tokenspeed_kernel.ops.attention.prologue import gqa_prologue  # noqa: E402
from tokenspeed_kernel.ops.attention.prologue.types import (  # noqa: E402
    HeadKVCache,
    HeadNorm,
    RopeStyle,
    Rotary,
)
from tokenspeed_kernel.ops.communication._iris import (  # noqa: E402
    IrisGroup,
    get_or_create_context,
)
from tokenspeed_kernel.ops.gemm import mm  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.monokernel.ergo import layer  # noqa: E402

WORLD, HIDDEN, OWNED, ATTN, HEAD_DIM, EPS = 8, 8192, 1024, 1024, 128, 1e-12
VERIFY_ROWS = 7  # DSpark's verify rows a request: the launches' chain
POSITIONS = 4096
CACHE_SLOTS = 4096
REPLAYS = 100
FRONTS = ("regular", "folded", "kv")


def _order(arms: tuple[str, str]) -> tuple[str, ...]:
    """One round's arms: ``A, B, split, split, B, A``."""
    a, b = arms
    return (a, b, "split", "split", b, a)


def _median_us(graph: torch.cuda.CUDAGraph) -> float:
    """Median replay time per layer. Every rank replays at once."""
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


def _worker(
    me: int,
    port: int,
    rows_list,
    routing,
    rounds: int,
    scale_layout: str,
    arms: tuple[str, str],
    experts_in_launch: bool,
    fused: bool,
    kv_dtype: torch.dtype,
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
        # The split's two plans share one layout, the front's regions included.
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
        weights = [Weights(i, me, None, device, scale_layout) for i in range(LAYERS)]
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
            h_outs = [torch.empty_like(hs[0]) for _ in range(LAYERS)]
            a_out = [
                torch.empty(rows, HIDDEN, dtype=torch.bfloat16, device=device)
                for _ in range(LAYERS)
            ]
            # Layer i's next layer, whose front the arms run.
            nxt = [sets[(i + 1) % LAYERS] for i in range(LAYERS)]
            folded_packed = [
                dataclasses.replace(
                    sets[i].packed,
                    front=layer.pack_front(**front_tensors(nxt[i], table)),
                )
                for i in range(LAYERS)
            ]
            plain_packed = [sets[i].packed for i in range(LAYERS)]
            if experts_in_launch:
                folded_packed = [in_launch_packed(p) for p in folded_packed]
                plain_packed = [in_launch_packed(p) for p in plain_packed]
            positions = torch.randint(
                0, POSITIONS, (rows,), generator=torch.Generator().manual_seed(rows)
            ).to(device)
            fronts = [
                layer.FrontOutputs(
                    positions=positions,
                    # The query in the dtype the next layer's attention reads.
                    q=torch.empty(rows, ATTN, dtype=kv_dtype, device=device),
                    k=torch.empty(rows, HEAD_DIM, dtype=torch.bfloat16, device=device),
                    v=torch.empty(rows, HEAD_DIM, dtype=torch.bfloat16, device=device),
                    cache=None,
                )
                for _ in range(LAYERS)
            ]
            slots = (100 + 3 * torch.arange(rows, dtype=torch.int64)).to(device)
            caches = [
                HeadKVCache(
                    k_cache=torch.zeros(
                        CACHE_SLOTS, 1, HEAD_DIM, dtype=kv_dtype, device=device
                    ),
                    v_cache=torch.zeros(
                        CACHE_SLOTS, 1, HEAD_DIM, dtype=kv_dtype, device=device
                    ),
                    scales=None,
                    slots=slots,
                )
                for _ in range(LAYERS)
            ]
            norms = [
                HeadNorm(
                    n.q_norm,
                    n.k_norm,
                    0.0,
                    EPS,
                    round_before_rope=True,
                    batch_invariant=False,
                )
                for n in nxt
            ]
            rotaries = [
                Rotary(table, positions, RopeStyle.GPTJ, None) if n.rope else None
                for n in nxt
            ]
            # The kv arm's fronts: the same outputs, and the cache the folded
            # arm's prologue writes.
            kv_fronts = [
                dataclasses.replace(
                    f,
                    cache=layer.FrontCache(
                        k_cache=c.k_cache, v_cache=c.v_cache, slots=c.slots
                    ),
                )
                for f, c in zip(fronts, caches)
            ]
            bufs = layer.split_buffers(rows, device)

            def forward(arm: str, compile_only: bool) -> list[torch.Tensor]:
                """One pass of ``arm`` over the layers; returns each layer's
                prepared query (none for ``split``)."""
                queries = []
                for i in range(LAYERS):
                    packed = (
                        folded_packed[i] if arm in ("folded", "kv") else plain_packed[i]
                    )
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
                    front_outputs = (
                        fronts[i]
                        if arm == "folded"
                        else kv_fronts[i] if arm == "kv" else None
                    )
                    if fused:
                        # The half as one launch, the experts in it (R9-H035).
                        layer.launch_gluon_ergo_layer_fused_gfx950(
                            packed,
                            z=z[i],
                            h=hs[i],
                            h_out=h_outs[i],
                            a_out=a_out[i],
                            next_gain=nxt[i].input_gain[own].contiguous(),
                            buffers=bufs,
                            front_outputs=front_outputs,
                            **shared_args,
                        )
                    else:
                        layer.launch_gluon_ergo_layer_front_gfx950(
                            packed, z=z[i], h=hs[i], buffers=bufs, **shared_args
                        )
                        if compile_only:
                            # An empty route table: the projections compile only.
                            bufs.expert_starts.zero_()
                            bufs.tile_ends.zero_()
                        if not packed.experts_in_launch:
                            layer.launch_split_experts_gfx950(packed, bufs)
                        layer.launch_gluon_ergo_layer_back_gfx950(
                            packed,
                            buffers=bufs,
                            h_out=h_outs[i],
                            a_out=a_out[i],
                            next_gain=nxt[i].input_gain[own].contiguous(),
                            front_outputs=front_outputs,
                            **shared_args,
                        )
                    if compile_only:
                        return queries
                    if arm == "regular":
                        qkv = mm(a_out[i], nxt[i].wqkv)
                        q, k, v = qkv.split((ATTN, HEAD_DIM, HEAD_DIM), dim=-1)
                        norm, rotary = norms[i], rotaries[i]
                    elif arm == "folded":
                        q, k, v = fronts[i].q, fronts[i].k, fronts[i].v
                        norm, rotary = None, None
                    elif arm == "kv":
                        # The launch wrote the cache: the query is the front's.
                        queries.append(kv_fronts[i].q)
                        continue
                    else:
                        continue
                    out = gqa_prologue(
                        q,
                        k,
                        v,
                        norm=norm,
                        rotary=rotary,
                        cache=caches[i],
                        query_dtype=kv_dtype,
                        return_kv=False,
                        solution=None,
                        override=None,
                    )
                    queries.append(out.q)
                step.add_(1)
                return queries

            def as_compared(t: torch.Tensor) -> torch.Tensor:
                # FP8 values as their bytes, which indexing and torch.equal take.
                return t.view(torch.uint8) if t.element_size() == 1 else t

            def written(queries: list[torch.Tensor]) -> list[torch.Tensor]:
                """The prepared queries and the K/V cache rows, ``[rows, -1]``."""
                rows_kv = [
                    as_compared(t)[slots].reshape(rows, -1).clone()
                    for c in caches
                    for t in (c.k_cache, c.v_cache)
                ]
                return [
                    as_compared(q).reshape(rows, -1).clone() for q in queries
                ] + rows_kv

            for arm in (*arms, "split"):
                forward(arm, True)
                dist.barrier()
            torch.cuda.synchronize()
            dist.barrier()

            def cleared() -> None:
                # Each eager pass writes the caches from zero, so a pass that
                # writes nothing cannot pass on the other's rows.
                for c in caches:
                    c.k_cache.zero_()
                    c.v_cache.zero_()

            # One eager pass of each arm: the fronts must write the same bits.
            cleared()
            want = written(forward(arms[0], False))
            torch.cuda.synchronize()
            dist.barrier()
            cleared()
            got = written(forward(arms[1], False))
            torch.cuda.synchronize()
            dist.barrier()
            bits = len(got) == len(want) and all(
                torch.equal(a, b) for a, b in zip(got, want)
            )
            forward("split", False)
            torch.cuda.synchronize()
            dist.barrier()
            graphs, graph_queries = {}, {}
            for arm in (*arms, "split"):
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    graph_queries[arm] = forward(arm, False)
                graphs[arm] = graph
            torch.cuda.synchronize()
            dist.barrier()
            times = []
            for _ in range(rounds):
                for arm in _order(arms):
                    times.append(_median_us(graphs[arm]))

            def replayed_bits(times_each: int) -> tuple[list, list]:
                """Replay the A, then the B graph ``times_each`` times back to
                back, each from cleared caches; each one's queries and K/V
                rows."""
                out = []
                for arm in arms:
                    cleared()
                    for _ in range(times_each):
                        graphs[arm].replay()
                    torch.cuda.synchronize()
                    out.append(written(graph_queries[arm]))
                dist.barrier()
                return out[0], out[1]

            first, second = replayed_bits(1)
            replayed = all(torch.equal(a, b) for a, b in zip(first, want)) and all(
                torch.equal(a, b) for a, b in zip(second, want)
            )
            stressed = 0
            base = [h.clone() for h in hs]
            for k in range(stress):
                perm = torch.randperm(
                    rows, generator=torch.Generator().manual_seed(rows * 1000 + k)
                ).to(device)
                for h, b in zip(hs, base):
                    h.copy_(b[perm])
                first, second = replayed_bits(stress_replays)
                stressed += int(
                    not all(torch.equal(a, b) for a, b in zip(first, second))
                )
            for h, b in zip(hs, base):
                h.copy_(b)
            gathered = [
                torch.empty(len(times), dtype=torch.float64) for _ in range(WORLD)
            ]
            dist.all_gather(gathered, torch.tensor(times, dtype=torch.float64))
            ok = [torch.empty(3, dtype=torch.int32) for _ in range(WORLD)]
            dist.all_gather(
                ok,
                torch.tensor([int(bits), int(replayed), stressed], dtype=torch.int32),
            )
            if me == 0:
                results[rows] = (
                    torch.stack(gathered).max(dim=0).values.tolist(),
                    all(int(o[0]) for o in ok),
                    all(int(o[1]) for o in ok),
                    max(int(o[2]) for o in ok),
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
    arms: tuple[str, str],
    times: list[float],
    bits: bool,
    replayed: bool,
    stressed: int,
    stress: int,
    stress_replays: int,
) -> None:
    """Print one row count's figures (``times``: the max over the ranks of
    every measurement, in ``_order(arms)`` per round)."""
    order = _order(arms)
    a, b = arms
    per = len(order)
    rounds = [times[i : i + per] for i in range(0, len(times), per)]
    arm = {
        x: [r[j] for r in rounds for j, y in enumerate(order) if y == x]
        for x in (*arms, "split")
    }

    def mean_of(r: list[float], x: str) -> float:
        return statistics.fmean(r[j] for j, y in enumerate(order) if y == x)

    delta = [mean_of(r, b) - mean_of(r, a) for r in rounds]
    ratio = [mean_of(r, b) / mean_of(r, a) for r in rounds]
    med = {x: statistics.median(v) for x, v in arm.items()}
    print(
        f"BENCH8F rows={rows} ({routing} routing, chain {VERIFY_ROWS}, "
        f"{len(rounds)} ABBA rounds x {REPLAYS} replays): {a} front "
        f"{med[a]:.2f} us, {b} {med[b]:.2f} us, split alone "
        f"{med['split']:.2f} us per layer (medians, max over ranks); {b} - "
        f"{a} {statistics.median(delta):+.2f} us per layer (rounds "
        f"{min(delta):+.2f} .. {max(delta):+.2f}), ratio "
        f"{statistics.median(ratio):.4f} ({min(ratio):.4f} .. {max(ratio):.4f}); "
        f"front cost over the split: {a} {med[a] - med['split']:.2f} "
        f"us, {b} {med[b] - med['split']:.2f} us; bits equal: {bits}, "
        f"after the timed replays: {replayed}, stress {stress} rounds x "
        f"{stress_replays} replays an arm: {stressed} rounds with differing bits "
        f"(max over ranks)",
        flush=True,
    )


def main() -> None:
    assert torch.cuda.device_count() >= WORLD, f"requires {WORLD} GPUs"
    parser = argparse.ArgumentParser()
    parser.add_argument("--routing", default=None, help="a recorded routing .pt")
    parser.add_argument("--rounds", type=int, default=10, help="ABBA rounds")
    parser.add_argument(
        "--scale-layout",
        required=True,
        choices=("rows", "tiles"),
        help="the experts' scale order (serving: tiles with --ergo-expert-scale-tiles)",
    )
    parser.add_argument(
        "--arms",
        default="regular,folded",
        help=f"the pair of fronts to time, A,B from {FRONTS}",
    )
    parser.add_argument(
        "--experts-in-launch",
        action="store_true",
        help="the back launch runs the routed experts (V1b-lite)",
    )
    parser.add_argument(
        "--fused",
        action="store_true",
        help="the half as one launch with the experts in it (R9-H035; implies "
        "--experts-in-launch)",
    )
    parser.add_argument(
        "--kv-dtype",
        choices=("bf16", "fp8"),
        default="bf16",
        help="the next layer's KV cache (fp8: unit-scale E4M3 with FP8 queries)",
    )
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
    args.experts_in_launch = args.experts_in_launch or args.fused
    if args.experts_in_launch and args.scale_layout != "tiles":
        raise SystemExit("--experts-in-launch reads tiled scales: --scale-layout tiles")
    arms = tuple(args.arms.split(","))
    if len(arms) != 2 or arms[0] == arms[1] or not set(arms) <= set(FRONTS):
        raise SystemExit(f"--arms: two different fronts of {FRONTS}, got {args.arms}")
    kv_dtype = {"bf16": torch.bfloat16, "fp8": torch.float8_e4m3fn}[args.kv_dtype]
    if kv_dtype != torch.bfloat16 and "folded" in arms:
        raise SystemExit("--kv-dtype fp8: the folded front has no FP8 form; use kv")
    for rows in args.rows:
        if rows not in layer.FRONT_FOLD_ROWS or rows % VERIFY_ROWS:
            raise SystemExit(
                f"{rows} rows: the fold takes whole {VERIFY_ROWS}-row verifies "
                f"in {min(layer.FRONT_FOLD_ROWS)}-{max(layer.FRONT_FOLD_ROWS)} rows"
            )
    routing = "random" if args.routing is None else f"{os.path.basename(args.routing)}"
    if args.fused:
        routing += ", one launch with the experts in it"
    elif args.experts_in_launch:
        routing += ", experts in the back launch"
    routing += f", {args.kv_dtype} KV cache and query"
    with mp.Manager() as manager:
        results = manager.dict()
        mp.spawn(
            _worker,
            args=(
                _port(),
                args.rows,
                args.routing,
                args.rounds,
                args.scale_layout,
                arms,
                args.experts_in_launch,
                args.fused,
                kv_dtype,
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
                arms,
                times,
                bits,
                replayed,
                stressed,
                args.stress,
                args.stress_replays,
            )


if __name__ == "__main__":
    main()
