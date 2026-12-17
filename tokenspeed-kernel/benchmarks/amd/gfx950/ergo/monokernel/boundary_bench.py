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
"""Screening microbench of the Ergo monokernel boundary stages on one GPU.

One rank program per launch, with the other seven ranks' puts written once
by the host (a zero-shard model) and a fixed step, so every poll finds its
data: the stage's own work and mailbox traffic, not the wait for peers.
Compared with the regular path's boundary kernel (``rms_norm_gated_residual``)
at the same rows; the all-reduce that the stages also replace (Iris two-shot,
about 11 us a call at 7 rows in the i5 trace) cannot run on one GPU.

Run from ``tokenspeed-kernel/``:
``python3 benchmarks/amd/gfx950/ergo/monokernel/boundary_bench.py``.
"""

from __future__ import annotations

import os
import sys

import torch
import torch.distributed as dist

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

import muse_spark_standins as standins  # noqa: E402
from monokernel_testing import fill, fill_words  # noqa: E402
from test_ergo_attn_boundary_gfx950 import _plan as attn_plan  # noqa: E402
from test_ergo_attn_boundary_gfx950 import boundary_kernel as attn_kernel  # noqa: E402
from test_ergo_ffn_boundary_gfx950 import _plan as ffn_plan  # noqa: E402
from test_ergo_ffn_boundary_gfx950 import boundary_kernel as ffn_kernel  # noqa: E402
from tokenspeed_kernel._triton import triton  # noqa: E402
from tokenspeed_kernel.ops.communication._iris import (  # noqa: E402
    IrisGroup,
    get_or_create_context,
)
from tokenspeed_kernel.ops.residual import rms_norm_gated_residual  # noqa: E402
from tokenspeed_kernel_amd._extern import extern_compile_options  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import launch_tag  # noqa: E402

HIDDEN, OWNED, WORLD, EPS, RANK, STEP = 8192, 1024, 8, 1e-12, 0, 7


def _vec(scale=0.2):
    return (1 + scale * torch.randn(HIDDEN, device="cuda")).contiguous()


def main() -> None:
    dist.init_process_group(
        "gloo", init_method="tcp://localhost:29533", rank=0, world_size=1
    )
    device = torch.device("cuda:0")
    ctx = get_or_create_context(heap_size=256 << 20)
    group = IrisGroup(ctx, dist.group.WORLD, 0, device)
    own = slice(RANK * OWNED, (RANK + 1) * OWNED)
    gate = (4 * torch.randn(HIDDEN, device=device)).sigmoid()
    carry = (1 - gate.square()).sqrt()
    for rows in (7, 14):
        tag = launch_tag(STEP, 0)
        step = torch.full((1,), STEP, dtype=torch.int32, device=device)
        for name, make_plan, kernel in (
            ("attn", attn_plan, attn_kernel),
            ("ffn", ffn_plan, ffn_kernel),
        ):
            plan = make_plan(rows)
            scratch = ctx.zeros((plan.scratch_pairs,), dtype=torch.int64)
            ghost = torch.zeros_like(scratch)
            bases = standins.peer_bases(group.bases, (RANK,), 0, scratch, ghost)
            group.finish_prepare()
            standins.standin_fill(
                scratch,
                plan,
                (RANK,),
                [(0, t) for t in range(rows)],
                STEP,
                0,
                STEP & 1,
                True,
            )
            for row in range(rows):
                if name == "attn":
                    red = torch.randn(WORLD * OWNED, device=device).bfloat16()
                    fill(
                        scratch,
                        plan,
                        "red",
                        red.view(torch.int32),
                        tag,
                        row=row,
                        copy=STEP & 1,
                    )
                else:
                    red2 = torch.randn(WORLD * 2 * OWNED, device=device)
                    fill(
                        scratch,
                        plan,
                        "red2",
                        red2.view(torch.int32),
                        tag,
                        row=row,
                        copy=STEP & 1,
                    )
                    fill(
                        scratch,
                        plan,
                        "hp",
                        torch.randn(OWNED, device=device).view(torch.int32),
                        tag,
                        row=row,
                    )
                    fill_words(
                        scratch,
                        plan,
                        "xnext",
                        torch.zeros(HIDDEN // 2, dtype=torch.int32, device=device),
                        row=row,
                        copy=STEP & 1,
                    )
            h = 30 * torch.randn(rows, OWNED, device=device)
            vecs = [_vec()[own].contiguous() for _ in range(5)]
            if name == "attn":
                args = (
                    h,
                    vecs[0],
                    gate[own].contiguous(),
                    carry[own].contiguous(),
                    vecs[1],
                )
            else:
                args = (
                    h,
                    vecs[0],
                    vecs[1],
                    gate[own].contiguous(),
                    carry[own].contiguous(),
                    vecs[2],
                )

            def launch():
                kernel[(plan.grid,)](
                    scratch,
                    step,
                    bases,
                    *args,
                    plan.key,
                    RANK,
                    num_warps=8,
                    **extern_compile_options(),
                )

            launch()
            torch.cuda.synchronize()
            t_stage = triton.testing.do_bench_cudagraph(launch, rep=100)
            stream = 30 * torch.randn(rows, HIDDEN, device=device)
            branch = torch.randn(rows, HIDDEN, device=device)
            shared = torch.randn(rows, HIDDEN, device=device) if name == "ffn" else None
            shared_gain = _vec() if shared is not None else None
            post_gain, next_gain = _vec(), _vec()

            def regular():
                rms_norm_gated_residual(
                    stream,
                    branch,
                    shared,
                    shared_gain,
                    post_gain,
                    gate,
                    carry,
                    next_gain,
                    EPS,
                )

            t_regular = triton.testing.do_bench_cudagraph(regular, rep=100)
            print(
                f"BENCH {name} boundary rows={rows}: stage {t_stage * 1e3:.2f} us "
                f"(1 rank, stand-in peers) | regular boundary kernel "
                f"{t_regular * 1e3:.2f} us (+ the all-reduce it follows)",
                flush=True,
            )
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
