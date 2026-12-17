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

"""Screen Ergo's Gluon experts stage against the regular path it replaces.

Times ``ergo_experts_stage`` and ``relu2_moe_routes`` + ``expert_norm_combine``
for one EP8 rank (32 local MXFP4 experts) at 7 and 14 decode rows, in CUDA
graphs (rep=100) of the same session, ABBA order. With ``--copies N`` each
timed call walks N weight sets, so the weights stream from HBM as distinct
layers' would. Usage, on one gfx950 GPU::

    python3 experts_bench.py --rows 7 14 --copies 3
"""

from __future__ import annotations

import argparse

import torch
from tokenspeed_kernel._triton import triton
from tokenspeed_kernel.ops.moe import expert_norm_combine, relu2_moe_routes
from tokenspeed_kernel_amd.ops.gfx950.monokernel.ergo.dims import (
    EXPERT_INTER,
    EXPERTS,
    HIDDEN,
    LOCAL_EXPERTS,
    TOP_K,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.ergo.experts import (
    ergo_experts_stage,
)

H, I, E, K = HIDDEN.value, EXPERT_INTER.value, LOCAL_EXPERTS.value, TOP_K.value


def _bank(n, k, gen):
    packed = torch.randint(
        256, (E, n, k // 2), dtype=torch.uint8, device="cuda", generator=gen
    )
    scale = torch.randint(
        120, 124, (E, n, k // 32), dtype=torch.uint8, device="cuda", generator=gen
    )
    return packed, scale


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, nargs="+", default=[7, 14])
    parser.add_argument("--copies", type=int, default=3)
    args = parser.parse_args()
    gen = torch.Generator(device="cuda").manual_seed(1217)
    banks = []
    for _ in range(args.copies):
        up, up_scale = _bank(I, H, gen)
        down, down_scale = _bank(H, I, gen)
        gain = 1 + 0.1 * torch.randn(E, H, device="cuda", generator=gen)
        banks.append((up, up_scale, down, down_scale, gain))
    for rows in args.rows:
        x = (torch.randn(rows, H, device="cuda", generator=gen) * 0.5).bfloat16()
        ids = (
            torch.rand(rows, EXPERTS.value, device="cuda", generator=gen)
            .topk(K)
            .indices
        )
        weights = torch.rand(rows, K, device="cuda", generator=gen).bfloat16()
        local = ids < E
        experts = int(torch.unique(ids[local]).numel())

        def stage():
            for up, up_scale, down, down_scale, gain in banks:
                ergo_experts_stage(
                    x, ids, weights, 0, up, up_scale, down, down_scale, gain
                )

        def regular():
            for up, up_scale, down, down_scale, gain in banks:
                routes = relu2_moe_routes(
                    x,
                    ids,
                    0,
                    up,
                    down,
                    up_scale,
                    down_scale,
                    output_dtype=torch.bfloat16,
                )
                expert_norm_combine(routes, ids, weights, gain, 0, 1e-12)

        times = {"regular": [], "stage": []}
        for name in ("regular", "stage", "stage", "regular"):
            fn = stage if name == "stage" else regular
            times[name].append(
                triton.testing.do_bench_cudagraph(fn, rep=100) * 1e3 / args.copies
            )
        print(
            f"rows={rows} local_routes={int(local.sum())} experts={experts} "
            + " ".join(f"{k}={min(v):.1f}us" for k, v in times.items())
            + f" stage/regular={min(times['stage']) / min(times['regular']):.2f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
