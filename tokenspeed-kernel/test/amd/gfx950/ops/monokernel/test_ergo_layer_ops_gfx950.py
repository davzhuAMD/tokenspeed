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

"""Ergo's monokernel ops at the kernel boundary: the packing from the regular
modules' tensors, and a launch through the ops against the vendor launch
(which ``test_ergo_layer_gfx950.py`` checks against the regular path)."""

from __future__ import annotations

import socket
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from utils import is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

from test_ergo_layer_gfx950 import Weights  # noqa: E402
from tokenspeed_kernel.ops.communication._iris import (  # noqa: E402
    IrisGroup,
    get_or_create_context,
)
from tokenspeed_kernel.ops.model.ergo.monokernel import (  # noqa: E402
    ergo_layer_compile,
    ergo_layer_decode,
    prepare_ergo_layer,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.ergo import layer  # noqa: E402

WORLD, HIDDEN, OWNED, ATTN = 8, 8192, 1024, 1024
MAX_ROWS = 16


def _tensors(w: Weights) -> dict:
    """The roles of ``prepare_ergo_layer``, as the regular modules hold them."""
    return {
        "o_proj": w.o_proj,
        "post_attn_gain": w.post_attn_gain,
        "attn_branch": w.attn_branch,
        "attn_stream": w.attn_stream,
        "ffn_gain": w.ffn_gain,
        "router": w.router,
        "router_bias": w.router_bias,
        "routed_scaling": 2 * 2**0.5,
        "up_proj": w.up,
        "up_proj_scale": w.up_scale,
        "down_proj": w.down,
        "down_proj_scale": w.down_scale,
        "expert_output_norm": w.expert_gain,
        "expert_start": w.expert_start,
        "shared_up": w.shared_up,
        "shared_down": w.shared_down,
        "shared_gain": w.shared_gain,
        "post_ffn_gain": w.post_ffn_gain,
        "ffn_branch": w.ffn_branch,
        "ffn_stream": w.ffn_stream,
    }


def test_prepare_packs_a_rank_and_sizes_the_scratch():
    w = Weights(0, 3, None, torch.device("cuda"))
    fused = prepare_ergo_layer(MAX_ROWS, _tensors(w), WORLD, 3)
    assert fused is not None
    assert fused.scratch_pairs == max(
        layer.layer_plan(rows=r, chain=1, check_parity=False).scratch_pairs
        for r in range(1, MAX_ROWS + 1)
    )
    # The owned columns of rank 3.
    assert torch.equal(fused.weights.ffn_gain, w.ffn_gain[3 * OWNED : 4 * OWNED])
    # Only TP8 groups and up to 16 rows have a kernel.
    assert prepare_ergo_layer(MAX_ROWS, _tensors(w), 4, 3) is None
    assert prepare_ergo_layer(MAX_ROWS + 1, _tensors(w), WORLD, 3) is None
    with pytest.raises(ValueError, match="experts"):
        prepare_ergo_layer(MAX_ROWS, {**_tensors(w), "expert_start": 0}, WORLD, 3)
    with pytest.raises(ValueError, match="o_proj"):
        prepare_ergo_layer(
            MAX_ROWS, {**_tensors(w), "o_proj": w.o_proj.float()}, WORLD, 3
        )


def _worker(me: int, port: int, rows: int, chain: int) -> None:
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
        w = Weights(0, me, None, device)
        fused = prepare_ergo_layer(MAX_ROWS, _tensors(w), WORLD, me)
        scratch = ctx.zeros((fused.scratch_pairs,), dtype=torch.int64)
        group.finish_prepare()
        own = slice(me * OWNED, (me + 1) * OWNED)
        g = torch.Generator().manual_seed(1000 * me + rows)
        z = torch.randn(rows, ATTN, generator=g).bfloat16().to(device)
        h = (4 * torch.randn(rows, OWNED, generator=g)).to(device)
        next_gain = w.input_gain[own].contiguous()
        step = torch.full((1,), 7, dtype=torch.int32, device=device)
        outs = []
        for through_ops in (True, False):
            h_out = torch.empty_like(h)
            a_out = torch.empty(rows, HIDDEN, dtype=torch.bfloat16, device=device)
            operands = dict(
                z=z,
                h=h,
                h_out=h_out,
                a_out=a_out,
                next_gain=next_gain,
                scratch=scratch,
                step=step,
            )
            if through_ops:
                ergo_layer_compile(
                    fused, bases=group.bases, layer_index=1, chain=chain, **operands
                )
                dist.barrier()
                ergo_layer_decode(
                    fused, bases=group.bases, layer_index=1, chain=chain, **operands
                )
            else:
                layer.launch_gluon_ergo_layer_gfx950(
                    w.packed,
                    peer_bases=group.bases,
                    layer=1,
                    chain=chain,
                    trace_buf=None,
                    stuck_rec=None,
                    check_parity=False,
                    compile_only=False,
                    **operands,
                )
            torch.cuda.synchronize()
            dist.barrier()
            outs.append((h_out, a_out))
            # The same launch again: a cleared scratch, so no stale tag.
            scratch.zero_()
            torch.cuda.synchronize()
            dist.barrier()
        assert torch.equal(outs[0][0], outs[1][0])
        assert torch.equal(outs[0][1], outs[1][1])
        dist.barrier()
    finally:
        dist.destroy_process_group()


def _port() -> int:
    with socket.socket() as sock:
        sock.bind(("", 0))
        return sock.getsockname()[1]


def test_decode_through_the_ops_matches_the_vendor_launch():
    if torch.cuda.device_count() < WORLD:
        pytest.skip(f"requires {WORLD} GPUs")
    mp.spawn(_worker, args=(_port(), 7, 7), nprocs=WORLD, join=True)
