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

"""Ergo's routed-expert projections as persistent monokernel-style tiles
against the standalone kernels, on one GPU: the go/no-go of in-launch expert
stages (one EP8 rank, recorded routing, cold weights).

The standalone projections (``gluon_relu2_moe_routes_gfx950``, up then down,
16-row tiles) run 2 programs of 4 waves a CU, placed by the hardware
dispatcher. A decode monokernel runs one CTA of 8 waves a CU with a fixed
task order, so its expert stages would run the same tiles in a persistent
loop. ``persistent_relu2_routes`` is that loop: every CTA runs tasks
``program_id, program_id + grid, ...`` of the tile-major task list, each the
standalone program's body on 8 waves:

* ``p8``: an 8-wave tile of twice the standalone columns (up 128, down 256);
* ``p4``: a task of the standalone's columns (up 64, down 128) on the 8-wave
  tile with the upper half's loads masked off, so each task streams what one
  standalone program streams and the tasks spread over twice the CTAs.

Each wave keeps the standalone's per-wave work (16 or 32 columns, one MFMA
chain over K, the same operand layouts and K order), so both are its bits.
The inputs come from the host (the FFN input, the route plan), as a plan of
only these stages would take them; the up/down hand-off goes through global
memory between the two launches, as the standalone's does.

Modes: ``--check`` (every arm against the standalone, ``torch.equal``) and
``--time`` (ABBA rounds; each figure the median of ``--rep`` CUDA-graph
replays of the up and down launches over three rotated 1.1 GB weight sets,
in us per set).

Run from ``tokenspeed-kernel/`` on one GPU:
``python3 benchmarks/amd/gfx950/ergo/monokernel/expert_stage_bench.py --check
--time [--rows 7,14]``.
"""

from __future__ import annotations

import argparse
import json
import statistics

import torch
from tokenspeed_kernel_amd._extern import extern_compile_options, wave_uniform_i32
from tokenspeed_kernel_amd._triton import gl, gluon, triton
from tokenspeed_kernel_amd.ops.gfx950.moe import relu2_routes as standalone
from tokenspeed_kernel_amd.ops.gfx950.moe.relu2_routes_plan import (
    plan_relu2_routes_gfx950,
)

GLOBAL_EXPERTS, LOCAL, TOP_K, HIDDEN, INTER = 256, 32, 8, 8192, 4096
RECORDED = {7: 1, 14: 2, 28: 8, 56: 8}  # rows -> recorded concurrency file
SETS = 3
# The standalone's 16-row decode tiles: (BLOCK_N, BLOCK_K, STAGES, COPY_FIRST).
TILES = {"up": (64, 512, 2, True), "down": (128, 256, 3, False)}
ARMS = ("base", "p8", "p4")


@gluon.jit
def _copy_task_block(
    w_ptr,
    w_offsets,
    w_ok,
    s_ptr,
    s_offsets,
    s_ok,
    x_ptr,
    x_offsets,
    x_cols_ok,
    w_slot,
    s_slot,
    x_slot,
    block,
    BLOCK_K: gl.constexpr,
    FULL: gl.constexpr,
):
    """Start K block ``block``'s copies of one task into one stage; without
    ``FULL`` the weight and scale rows past the task's columns load nothing
    (zeros in LDS)."""
    byte0 = block * (BLOCK_K // 2)
    group0 = block * (BLOCK_K // 32)
    if FULL:
        gl.amd.cdna4.async_copy.buffer_load_to_shared(w_slot, w_ptr, w_offsets + byte0)
        gl.amd.cdna4.async_copy.buffer_load_to_shared(s_slot, s_ptr, s_offsets + group0)
    else:
        gl.amd.cdna4.async_copy.buffer_load_to_shared(
            w_slot, w_ptr, w_offsets + byte0, mask=w_ok
        )
        gl.amd.cdna4.async_copy.buffer_load_to_shared(
            s_slot, s_ptr, s_offsets + group0, mask=s_ok
        )
    gl.amd.cdna4.async_copy.buffer_load_to_shared(
        x_slot, x_ptr, x_offsets + block * BLOCK_K, mask=x_cols_ok[None, :]
    )


@gluon.jit
def persistent_relu2_routes(
    X,
    W,
    S,
    SortedRoutes,
    ExpertStarts,
    TileEnds,
    Out,
    N: gl.constexpr,
    K: gl.constexpr,
    EXPERTS: gl.constexpr,
    ROUTES_PER_INPUT: gl.constexpr,
    APPLY_RELU2: gl.constexpr,
    BLOCK_E: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    TASK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    STAGES: gl.constexpr,
    COPY_FIRST: gl.constexpr,
):
    """``gluon_relu2_moe_routes_gfx950``'s projection as a persistent loop
    over tile-major tasks of ``TASK_N`` columns (see the module docstring).
    ``K`` is a multiple of ``BLOCK_K``."""
    NUM_WARPS: gl.constexpr = gl.num_warps()
    TASKS_A_TILE: gl.constexpr = N // TASK_N
    K_BLOCKS: gl.constexpr = K // BLOCK_K
    BLOCK_BYTES: gl.constexpr = BLOCK_K // 2
    GROUPS: gl.constexpr = BLOCK_K // 32
    FULL: gl.constexpr = TASK_N == BLOCK_N
    gl.static_assert(K % BLOCK_K == 0)
    lookup: gl.constexpr = gl.BlockedLayout([1], [64], [NUM_WARPS], [0])
    experts = gl.arange(0, BLOCK_E, layout=lookup)
    tile_ends = gl.load(TileEnds + experts, mask=experts < EXPERTS, other=0)
    tiles = gl.max(tile_ends, 0)

    mfma: gl.constexpr = standalone._mfma_layout(16, NUM_WARPS)
    dot_packed: gl.constexpr = gl.DotOperandLayout(
        operand_index=0, parent=mfma, k_width=4
    )
    dot_x: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=mfma, k_width=8)
    packed_layouts: gl.constexpr = standalone._packed_layouts(
        BLOCK_N, BLOCK_BYTES, NUM_WARPS
    )
    input_layouts: gl.constexpr = standalone._input_layouts(BLOCK_K, BLOCK_M, NUM_WARPS)
    scale_layout: gl.constexpr = standalone._scale_layout(
        BLOCK_N, GROUPS, 16, NUM_WARPS
    )
    w_load: gl.constexpr = packed_layouts[0]
    x_load: gl.constexpr = input_layouts[0]
    s_load: gl.constexpr = standalone._scale_copy_layout(BLOCK_N, GROUPS, NUM_WARPS)
    store: gl.constexpr = gl.BlockedLayout([4, 1], [16, 4], [NUM_WARPS // 4, 4], [0, 1])

    w_smem = gl.allocate_shared_memory(
        W.dtype.element_ty, [STAGES, BLOCK_N, BLOCK_BYTES], packed_layouts[1]
    )
    s_smem = gl.allocate_shared_memory(
        S.dtype.element_ty,
        [STAGES, BLOCK_N, GROUPS],
        gl.SwizzledSharedLayout(1, 1, 1, order=[1, 0]),
    )
    x_smem = gl.allocate_shared_memory(
        X.dtype.element_ty, [STAGES, BLOCK_K, BLOCK_M], input_layouts[1]
    )
    w_n = gl.arange(0, BLOCK_N, layout=gl.SliceLayout(1, w_load))
    w_bytes = gl.arange(0, BLOCK_BYTES, layout=gl.SliceLayout(0, w_load))
    s_n = gl.arange(0, BLOCK_N, layout=gl.SliceLayout(1, s_load))
    s_groups = gl.arange(0, GROUPS, layout=gl.SliceLayout(0, s_load))
    x_m = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(0, x_load))
    x_k = gl.arange(0, BLOCK_K, layout=gl.SliceLayout(1, x_load))
    o_m = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(0, store))
    o_n = gl.arange(0, BLOCK_N, layout=gl.SliceLayout(1, store))

    for task in range(gl.program_id(0), tiles * TASKS_A_TILE, gl.num_programs(0)):
        tile = task // TASKS_A_TILE
        col0 = task % TASKS_A_TILE * TASK_N
        expert = wave_uniform_i32(
            gl.sum(((tile >= tile_ends) & (experts < EXPERTS)).to(gl.int32), 0)
        )
        first_tile = gl.load(TileEnds + expert - 1, mask=expert > 0, other=0)
        first_row = gl.load(ExpertStarts + expert) + (tile - first_tile) * BLOCK_M
        end_row = gl.load(ExpertStarts + expert + 1)
        w_ptr = W + expert.to(gl.int64) * (N * (K // 2))
        s_ptr = S + expert.to(gl.int64) * (N * (K // 32))
        w_offsets = (col0 + w_n)[:, None] * (K // 2) + w_bytes[None, :]
        w_ok = (w_n < TASK_N)[:, None]
        s_offsets = (col0 + s_n)[:, None] * (K // 32) + s_groups[None, :]
        s_ok = (s_n < TASK_N)[:, None]
        x_rows = first_row + x_m
        x_cols_ok = x_rows < end_row
        x_route = gl.load(SortedRoutes + x_rows, mask=x_cols_ok, other=0)
        x_offsets = (x_route // ROUTES_PER_INPUT)[None, :] * K + x_k[:, None]

        for stage in gl.static_range(STAGES - 1):
            _copy_task_block(
                w_ptr,
                w_offsets,
                w_ok,
                s_ptr,
                s_offsets,
                s_ok,
                X,
                x_offsets,
                x_cols_ok,
                w_smem.index(stage),
                s_smem.index(stage),
                x_smem.index(stage),
                stage,
                BLOCK_K,
                FULL,
            )
            gl.amd.cdna4.async_copy.commit_group()
        acc = gl.zeros([BLOCK_N, BLOCK_M], gl.float32, mfma)
        for block in range(K_BLOCKS - (STAGES - 1)):
            gl.amd.cdna4.async_copy.wait_group(STAGES - 2)
            ahead = block + STAGES - 1
            if COPY_FIRST:
                _copy_task_block(
                    w_ptr,
                    w_offsets,
                    w_ok,
                    s_ptr,
                    s_offsets,
                    s_ok,
                    X,
                    x_offsets,
                    x_cols_ok,
                    w_smem.index(ahead % STAGES),
                    s_smem.index(ahead % STAGES),
                    x_smem.index(ahead % STAGES),
                    ahead,
                    BLOCK_K,
                    FULL,
                )
                gl.amd.cdna4.async_copy.commit_group()
            packed, scales, x = standalone._read_stage(
                w_smem.index(block % STAGES),
                s_smem.index(block % STAGES),
                x_smem.index(block % STAGES),
                dot_packed,
                scale_layout,
                dot_x,
            )
            if not COPY_FIRST:
                _copy_task_block(
                    w_ptr,
                    w_offsets,
                    w_ok,
                    s_ptr,
                    s_offsets,
                    s_ok,
                    X,
                    x_offsets,
                    x_cols_ok,
                    w_smem.index(ahead % STAGES),
                    s_smem.index(ahead % STAGES),
                    x_smem.index(ahead % STAGES),
                    ahead,
                    BLOCK_K,
                    FULL,
                )
                gl.amd.cdna4.async_copy.commit_group()
            acc = standalone._accumulate(acc, packed, scales, x)
        for tail in gl.static_range(STAGES - 1):
            gl.amd.cdna4.async_copy.wait_group(STAGES - 2 - tail)
            last = K_BLOCKS - (STAGES - 1) + tail
            packed, scales, x = standalone._read_stage(
                w_smem.index(last % STAGES),
                s_smem.index(last % STAGES),
                x_smem.index(last % STAGES),
                dot_packed,
                scale_layout,
                dot_x,
            )
            acc = standalone._accumulate(acc, packed, scales, x)

        if APPLY_RELU2:
            positive = gl.maximum(acc.to(gl.bfloat16).to(gl.float32), 0.0)
            acc = positive * positive
        result = gl.convert_layout(acc.to(Out.dtype.element_ty), store)
        rows = first_row + o_m
        rows_ok = rows < end_row
        route = gl.load(SortedRoutes + rows, mask=rows_ok, other=0).to(gl.int64)
        gl.store(
            Out + route[None, :] * N + (col0 + o_n)[:, None],
            result,
            mask=rows_ok[None, :] & (o_n < TASK_N)[:, None],
        )
        # The next task's copies overwrite the stages every wave read.
        gl.barrier()


def _cases(rows: int, samples: list[int], path: str):
    """Recorded top-8s of ``rows`` rows, each on its critical EP rank (the
    most local experts), as moe6's H005 bench picks them."""
    steps = torch.load(path.format(RECORDED[rows]), map_location="cpu")["steps"]
    steps = [s for s in steps if s["rows"] >= rows]
    layers = steps[0]["ids"].shape[0]
    out = []
    for i in samples:
        ids = steps[(i * 7919) % len(steps)]["ids"][(i * 13) % layers][:rows]
        ids = ids.to(torch.int32).contiguous()
        experts = [
            ids[(ids >= LOCAL * r) & (ids < LOCAL * r + LOCAL)].unique().numel()
            for r in range(GLOBAL_EXPERTS // LOCAL)
        ]
        rank = max(range(len(experts)), key=lambda r: experts[r])
        out.append((f"c{RECORDED[rows]}r{rows}s{i}", ids.cuda(), LOCAL * rank))
    return out


def _weight_sets():
    """Three rotated sets of one rank's expert weights (random MXFP4 bytes,
    E8M0 scales near 1): ``{"up": (w, s), "down": (w, s)}`` each."""
    sets = []
    for i in range(SETS):
        g = torch.Generator(device="cuda").manual_seed(10 + i)
        one = {}
        for proj, (n, k) in (("up", (INTER, HIDDEN)), ("down", (HIDDEN, INTER))):
            w = torch.randint(
                256, (LOCAL, n, k // 2), dtype=torch.uint8, device="cuda", generator=g
            )
            s = torch.randint(
                118,
                124,
                (LOCAL, n, k // 32),
                dtype=torch.uint8,
                device="cuda",
                generator=g,
            )
            one[proj] = (w, s)
        sets.append(one)
    return sets


def _graph_us(fn, replays: int) -> float:
    """Median time of one replay of a CUDA graph of ``fn``, in us."""
    fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    graph.replay()
    torch.cuda.synchronize()
    start = [torch.cuda.Event(enable_timing=True) for _ in range(replays)]
    end = [torch.cuda.Event(enable_timing=True) for _ in range(replays)]
    for i in range(replays):
        start[i].record()
        graph.replay()
        end[i].record()
        # A deep unsynced queue of replays can crash the host on gfx950.
        if i % 8 == 7:
            torch.cuda.synchronize()
    torch.cuda.synchronize()
    return statistics.median(a.elapsed_time(b) for a, b in zip(start, end)) * 1e3


class Case:
    """One routed step on one rank: its route plan, input and outputs."""

    def __init__(self, name: str, ids: torch.Tensor, start: int, sets, cus: int):
        self.name, self.sets, self.cus = name, sets, cus
        rows = ids.shape[0]
        self.routes = ids.numel()
        self.mine = ((ids >= start) & (ids < start + LOCAL)).flatten()
        self.experts = ids.flatten()[self.mine].unique().numel()
        assert standalone.relu2_routes_block_rows(self.routes) == 16
        _, self.sr, self.st, self.te = plan_relu2_routes_gfx950(
            ids, start, LOCAL, 16, HIDDEN, torch.bfloat16
        )
        self.tiles = int(self.te[-1])
        self.tile_bound = min(self.routes, self.routes // 16 + LOCAL)
        g = torch.Generator(device="cuda").manual_seed(rows + 1)
        self.x = torch.randn(rows, HIDDEN, device="cuda", generator=g).bfloat16()
        self.act = {
            arm: torch.zeros(self.routes, INTER, dtype=torch.bfloat16, device="cuda")
            for arm in ARMS
        }
        self.out = {
            arm: torch.zeros(self.routes, HIDDEN, dtype=torch.bfloat16, device="cuda")
            for arm in ARMS
        }

    def _launch(self, arm: str, proj: str, s: int) -> None:
        up = proj == "up"
        w, scale = self.sets[s][proj]
        inp, dst = (self.x, self.act[arm]) if up else (self.act[arm], self.out[arm])
        n, k = dst.shape[1], inp.shape[1]
        block_n, block_k, stages, copy_first = TILES[proj]
        common = dict(
            N=n,
            K=k,
            EXPERTS=LOCAL,
            ROUTES_PER_INPUT=TOP_K if up else 1,
            APPLY_RELU2=up,
            BLOCK_E=LOCAL,
            BLOCK_M=16,
            BLOCK_K=block_k,
            STAGES=stages,
            COPY_FIRST=copy_first,
            **extern_compile_options(),
        )
        tables = (self.sr, self.st, self.te, dst)
        if arm == "base":
            # Today's served 16-row tiles: checkpoint-order scales (one scale
            # block an expert) and the served weight-copy policy.
            standalone.gluon_relu2_moe_routes_gfx950[
                (self.tile_bound * triton.cdiv(n, block_n),)
            ](
                inp,
                w,
                scale,
                *tables,
                BLOCK_N=block_n,
                INSTR_M=16,
                TILED_SCALES=False,
                S_TILE_N=n,
                S_TILE_K=k,
                WEIGHT_COPIES=int(standalone.relu2_routes_weight_copies(16)),
                num_warps=4,
                **common,
            )
        else:
            persistent_relu2_routes[(self.cus,)](
                inp,
                w,
                scale,
                *tables,
                BLOCK_N=2 * block_n,
                TASK_N=2 * block_n if arm == "p8" else block_n,
                num_warps=8,
                **common,
            )

    def run(self, arm: str, projs: tuple[str, ...]) -> None:
        for s in range(SETS):
            for proj in projs:
                self._launch(arm, proj, s)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--rows", default="7,14")
    p.add_argument("--samples", default="0,1,2,3")
    p.add_argument("--rep", type=int, default=100)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--routing", default="/root/code/bench/routing/ergo_topk_c{}.pt")
    p.add_argument("--check", action="store_true")
    p.add_argument("--time", action="store_true")
    a = p.parse_args()
    cus = torch.cuda.get_device_properties(0).multi_processor_count
    sets = _weight_sets()
    for rows in [int(r) for r in a.rows.split(",")]:
        for name, ids, start in _cases(
            rows, [int(v) for v in a.samples.split(",")], a.routing
        ):
            c = Case(name, ids, start, sets, cus)
            rec = dict(
                case=name,
                experts=c.experts,
                local_routes=int(c.mine.sum()),
                tiles=c.tiles,
                cus=cus,
            )
            if a.check:
                for arm in ARMS:
                    c.run(arm, ("up", "down"))
                torch.cuda.synchronize()
                rec["bitwise"] = {
                    arm: torch.equal(c.act[arm][c.mine], c.act["base"][c.mine])
                    and torch.equal(c.out[arm][c.mine], c.out["base"][c.mine])
                    for arm in ARMS
                    if arm != "base"
                }
            if a.time:
                for projs in (("up",), ("down",), ("up", "down")):
                    t = {arm: [] for arm in ARMS}
                    for _ in range(a.rounds):
                        for arm in ARMS + ARMS[::-1]:
                            t[arm].append(
                                _graph_us(lambda arm=arm: c.run(arm, projs), a.rep)
                                / SETS
                            )
                    key = "+".join(projs)
                    rec[key] = {
                        arm: dict(
                            us=round(statistics.median(v), 2),
                            ratio=round(
                                statistics.median(v) / statistics.median(t["base"]), 4
                            ),
                            spread=round(max(v) / min(v) - 1, 4),
                            n=len(v),
                        )
                        for arm, v in t.items()
                    }
            print("EXPSTAGE " + json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
