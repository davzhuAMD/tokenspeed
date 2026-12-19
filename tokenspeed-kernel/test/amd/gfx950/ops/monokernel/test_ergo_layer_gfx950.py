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

"""Ergo's post-attention layer launch on 8 ranks, against the regular path.

Every rank runs its rank program on its own GPU, with real peers. Each
launch is checked stage by stage, every stage against the regular path's op
on the inputs that the launch itself handed that stage (read back from the
mailbox), so a near tie in one stage neither hides nor excuses an error in a
later one:

* the o_proj partials each owner received, against ``mm``;
* ``h'`` and the FFN input, against ``rms_norm_gated_residual`` of those
  partials (AR1 in rank order);
* the router's logits against ``mm``, and the top-8 bit for bit against
  ``sigmoid_bias_topk_fp32`` of them;
* the shared expert's partials against ``relu2`` and ``mm``, the routed
  partials against ``relu2_moe_routes`` and ``expert_norm_combine`` of the
  launch's routes;
* ``h_out`` and ``a_out`` against ``rms_norm_gated_residual`` of the FP32
  partials each owner received (AR2, AR3).

Launches run one at a time (a host barrier after each, so the mailbox can be
read), then the same launches back to back on a cleared scratch, with no host
barrier: two layers of two steps. Their outputs must be equal bit for bit. One
case routes no row to rank 5's experts, whose launch must still publish its
zero partials. No poll may leave a stuck record.

The served variant runs through the kernel-boundary ops, as serving calls them
(``prepare_ergo_layer`` from the regular modules' tensors, then
``ergo_layer_compile`` and ``ergo_layer_decode``): the binary without the
parity check and the stuck-poll records, checked the same way. The split
runs the half as two launches around the regular path's EP8 expert
projections, checked the same way; its routed partials must equal
``expert_norm_combine`` of ``relu2_moe_routes`` bit for bit, and the front
launch's route table the regular plan's. The split serves up to 56 rows
(the single launch 16): past 32 rows its stages of 8 tasks a row run in
rounds, and past 16 its GEMV stages multiply 16-row MFMA blocks.

A sweep runs the served op at every tested row count from 1 to 56, after
compiling each once: no launch may compile again, and every row's outputs
must equal the 56-row launch's bit for bit (a row computes the same at any
row count).

The fold variants end each back launch with the next layer's attention front
(layer 1's RoPE front after layer 0, layer 0's front without RoPE after layer
1): the launch writes no ``a_out``, and its q, k and v must equal the regular
QKV projection and prologue of its own published next input, bit for bit.

The in-launch variants run the split's expert projections inside its back
launch (``xroutes``), on weights in the MFMA-block order and tiled scales:
the routed partials must still equal the regular path's bit for bit.
"""

from __future__ import annotations

import dataclasses
import socket
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from utils import is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

from monokernel_testing import payloads, words  # noqa: E402
from tokenspeed_kernel.ops.activation import relu2  # noqa: E402
from tokenspeed_kernel.ops.attention.prologue import (  # noqa: E402
    gqa_prologue,
    qk_norm_rope,
)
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
from tokenspeed_kernel.ops.model.ergo.monokernel import (  # noqa: E402
    ErgoFront,
    ergo_layer_buffers,
    ergo_layer_compile,
    ergo_layer_decode,
    prepare_ergo_layer,
)
from tokenspeed_kernel.ops.moe import (  # noqa: E402
    block_relu2_moe_weights,
    expert_norm_combine,
    relu2_moe_routes,
    relu2_moe_scale_tiles,
    sigmoid_bias_topk_fp32,
    tile_relu2_moe_scales,
)
from tokenspeed_kernel.ops.residual import rms_norm_gated_residual  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.moe import (  # noqa: E402
    plan_relu2_routes_gfx950,
)
from tokenspeed_kernel_amd.ops.gfx950.moe.relu2_routes import (  # noqa: E402
    Relu2ScaleLayout,
    Relu2WeightLayout,
    gluon_relu2_moe_routes_gfx950,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel import stuck  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.monokernel.ergo import layer  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import launch_tag  # noqa: E402
from utils import assert_no_triton_compile  # noqa: E402

WORLD, HIDDEN, OWNED, ATTN, EPS = 8, 8192, 1024, 1024, 1e-12
HEAD_DIM, QKV, ROPE_POSITIONS = 128, 1280, 4096
# The served_fold_kv mode's paged K/V cache: pages and rows a page.
KV_PAGES, KV_PAGE_ROWS = 32, 16
EXPERTS, LOCAL, TOP_K, INTER, SHARED_OWNED = 256, 32, 8, 4096, 1024
SCALING = 2 * 2**0.5
# The launches of a case: (step, layer). Two layers of two steps; the peer
# copy (layer & 1) alternates from one launch to the next.
LAUNCHES = ((7, 0), (7, 1), (8, 0), (8, 1))
ZERO_RANK = 5
# The served op's row bound: the split serves up to 56 rows.
MAX_ROWS = 56
# The sweep's row counts: decode rows and DSpark-6 verifies (7 a request) of
# 1 to 8 requests, around the GEMV stages' 16-row MFMA blocks and the 32 rows
# past which the stages of 8 tasks a row run in rounds.
SWEEP_ROWS = (1, 7, 14, 16, 28, 32, 56)


class Weights:
    """One layer's weights on one rank: the replicated ones (router, gains)
    the same on every rank, the sharded ones the rank's own. ``scale_layout``
    ("rows" or "tiles") is the order of the experts' scales that the launches
    read; the regular path's reference reads ``up_scale`` / ``down_scale`` in
    checkpoint order either way."""

    def __init__(
        self, layer_index: int, rank: int, no_route_rank, device, scale_layout: str
    ):
        g = torch.Generator(device=device).manual_seed(1000 + layer_index)

        def gain():
            return 1 + 0.2 * torch.randn(HIDDEN, generator=g, device=device)

        def gate():
            scale = 4 * torch.randn(HIDDEN, generator=g, device=device)
            branch = scale.sigmoid()
            return branch, (1 - branch.square()).sqrt()

        self.router = (
            torch.randn(EXPERTS, HIDDEN, generator=g, device=device) * 2 / HIDDEN**0.5
        ).bfloat16()
        self.router_bias = torch.randn(EXPERTS, generator=g, device=device) * 0.05
        if no_route_rank is not None:
            # No row picks this rank's experts.
            self.router_bias[no_route_rank * LOCAL : (no_route_rank + 1) * LOCAL] = -1e4
        # input_gain: this layer's attention-input norm, the previous
        # launch's next_gain.
        self.input_gain, self.post_attn_gain, self.ffn_gain = gain(), gain(), gain()
        self.attn_branch, self.attn_stream = gate()
        self.shared_gain, self.post_ffn_gain = gain(), gain()
        self.ffn_branch, self.ffn_stream = gate()
        r = torch.Generator(device=device).manual_seed(100 * layer_index + rank)
        self.o_proj = (
            torch.randn(HIDDEN, ATTN, generator=r, device=device) / ATTN**0.5
        ).bfloat16()
        self.shared_up = (
            torch.randn(SHARED_OWNED, HIDDEN, generator=r, device=device) / HIDDEN**0.5
        ).bfloat16()
        self.shared_down = (
            torch.randn(HIDDEN, SHARED_OWNED, generator=r, device=device)
            / SHARED_OWNED**0.5
        ).bfloat16()

        def bank(n, k):
            packed = torch.randint(
                256, (LOCAL, n, k // 2), dtype=torch.uint8, device=device, generator=r
            )
            scale = torch.randint(
                120,
                124,
                (LOCAL, n, k // 32),
                dtype=torch.uint8,
                device=device,
                generator=r,
            )
            return packed, scale

        self.up, self.up_scale = bank(INTER, HIDDEN)
        self.down, self.down_scale = bank(HIDDEN, INTER)
        self.scale_layout = scale_layout
        if scale_layout == "tiles":
            up_tile, down_tile = relu2_moe_scale_tiles(
                hidden=HIDDEN, intermediate=INTER
            )
            self.launch_up_scale = tile_relu2_moe_scales(self.up_scale, up_tile)
            self.launch_down_scale = tile_relu2_moe_scales(self.down_scale, down_tile)
        else:
            self.launch_up_scale, self.launch_down_scale = (
                self.up_scale,
                self.down_scale,
            )
        self.expert_gain = 1 + 0.1 * torch.randn(
            LOCAL, HIDDEN, generator=r, device=device
        )
        self.expert_start = rank * LOCAL
        # This layer's attention front, which the other layer's back launch
        # folds: the rank's wqkv shard, the per-head norm gains, and RoPE on
        # layer 1 only (a sliding layer after a global one).
        self.wqkv = (
            torch.randn(QKV, HIDDEN, generator=r, device=device) / HIDDEN**0.5
        ).bfloat16()
        self.q_norm = 1 + 0.2 * torch.randn(HEAD_DIM, generator=g, device=device)
        self.k_norm = 1 + 0.2 * torch.randn(HEAD_DIM, generator=g, device=device)
        self.rope = layer_index % 2 == 1
        self.packed = layer.pack_layer(
            rank=rank,
            o_proj=self.o_proj,
            post_attn_gain=self.post_attn_gain,
            attn_branch=self.attn_branch,
            attn_stream=self.attn_stream,
            ffn_gain=self.ffn_gain,
            router=self.router,
            router_bias=self.router_bias,
            routed_scaling=SCALING,
            shared_up=self.shared_up,
            shared_down=self.shared_down,
            expert_up=self.up,
            expert_up_scale=self.launch_up_scale,
            expert_down=self.down,
            expert_down_scale=self.launch_down_scale,
            expert_scale_layout=Relu2ScaleLayout(scale_layout),
            expert_weight_layout=Relu2WeightLayout.ROWS,
            experts_in_launch=False,
            expert_gain=self.expert_gain,
            shared_gain=self.shared_gain,
            post_ffn_gain=self.post_ffn_gain,
            ffn_branch=self.ffn_branch,
            ffn_stream=self.ffn_stream,
            front=None,
        )


def in_launch_packed(packed: layer.LayerWeights) -> layer.LayerWeights:
    """``packed`` with its experts' weights in the MFMA-block order
    (``Relu2WeightLayout.BLOCKS``, new copies) and its back launch running
    the expert projections (``experts_in_launch``; the scales must be
    tiled)."""
    up, up_scale, down, down_scale, gain = packed.experts
    return dataclasses.replace(
        packed,
        experts=(
            block_relu2_moe_weights(up),
            up_scale,
            block_relu2_moe_weights(down),
            down_scale,
            gain,
        ),
        expert_weight_layout=Relu2WeightLayout.BLOCKS,
        experts_in_launch=True,
    )


def in_launch_tensors(tensors: dict) -> dict:
    """``prepare_ergo_layer``'s roles of a layer whose back launch runs the
    expert projections, on its weights in the MFMA-block order (new
    copies; its scales must be tiled)."""
    return {
        **tensors,
        "up_proj": block_relu2_moe_weights(tensors["up_proj"]),
        "down_proj": block_relu2_moe_weights(tensors["down_proj"]),
        "expert_weight_layout": "blocks",
        "experts_in_launch": True,
    }


def rope_table(device) -> torch.Tensor:
    """An FP32 ``[positions, 128]`` RoPE table (cosines, then sines), as
    Ergo's sliding layers hold it."""
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, HEAD_DIM, 2).double() / HEAD_DIM))
    angles = torch.outer(torch.arange(ROPE_POSITIONS).double(), inv_freq)
    return torch.cat((angles.cos().float(), angles.sin().float()), dim=-1).to(device)


def front_tensors(next_w: Weights, table: torch.Tensor) -> dict:
    """``prepare_ergo_layer``'s ``next_front`` role of the layer ``next_w``."""
    return {
        "qkv": next_w.wqkv,
        "q_norm": next_w.q_norm,
        "k_norm": next_w.k_norm,
        "cos_sin": table if next_w.rope else None,
        "neox": False,
    }


def layer_tensors(w: Weights, next_front: dict | None) -> dict:
    """The roles of ``prepare_ergo_layer``, as the regular modules hold them,
    with the next layer's front (:func:`front_tensors`) or None."""
    return {
        "o_proj": w.o_proj,
        "post_attn_gain": w.post_attn_gain,
        "attn_branch": w.attn_branch,
        "attn_stream": w.attn_stream,
        "ffn_gain": w.ffn_gain,
        "router": w.router,
        "router_bias": w.router_bias,
        "routed_scaling": SCALING,
        "up_proj": w.up,
        "up_proj_scale": w.launch_up_scale,
        "down_proj": w.down,
        "down_proj_scale": w.launch_down_scale,
        "expert_scale_layout": w.scale_layout,
        "expert_weight_layout": "rows",
        "experts_in_launch": False,
        "expert_output_norm": w.expert_gain,
        "expert_start": w.expert_start,
        "shared_up": w.shared_up,
        "shared_down": w.shared_down,
        "shared_gain": w.shared_gain,
        "post_ffn_gain": w.post_ffn_gain,
        "ffn_branch": w.ffn_branch,
        "ffn_stream": w.ffn_stream,
        "next_front": next_front,
    }


def _gather(t: torch.Tensor) -> torch.Tensor:
    """Every process's CPU tensor ``t``, stacked by rank."""
    parts = [torch.empty_like(t) for _ in range(dist.get_world_size())]
    dist.all_gather(parts, t.contiguous())
    return torch.stack(parts)


def _whole(own: torch.Tensor) -> torch.Tensor:
    """Every rank's owned columns ``[..., 1024]`` as whole rows."""
    return torch.cat(list(_gather(own)), dim=-1)


def _rank_order_sum(parts: torch.Tensor) -> torch.Tensor:
    total = parts[0].float()
    for p in range(1, parts.shape[0]):
        total = total + parts[p].float()
    return total


def _check_launch(
    me,
    plan,
    scratch,
    w,
    z,
    h,
    h_out,
    a_out,
    next_gain,
    step,
    lay,
    routed_exact,
    folded,
):
    """Check one launch stage by stage (see the module docstring). ``h`` is
    the whole FP32 stream before the layer, on the CPU; ``next_gain`` the
    whole next input gain, on the device. ``routed_exact``: the routed
    partials are the regular ops' bit for bit (the split), not the in-launch
    experts' (within rounding). ``folded``: the launch folded the next
    layer's front and wrote no ``a_out``; the next input is checked as it
    published it. Returns the whole stream after the layer, the published
    next input (BF16 whole rows) and the launch's top-8 ids (int64
    ``[rows, 8]``), on the CPU."""
    device = z.device
    rows = z.shape[0]
    tag, copy = launch_tag(step, lay), lay & 1
    own = slice(me * OWNED, (me + 1) * OWNED)

    def regions(name, count, peer):
        return torch.stack(
            [
                payloads(
                    scratch, plan, name, count, tag, row=r, copy=copy if peer else 0
                )
                for r in range(rows)
            ]
        ).cpu()

    # 1. The o_proj partials: [owner, source, rows, owned] -> [source, rows, 8192].
    red = regions("red", WORLD * OWNED // 2, True).view(torch.bfloat16)
    parts = torch.cat(list(_gather(red.view(rows, WORLD, OWNED).transpose(0, 1))), -1)
    want = mm(z, w.o_proj).cpu()
    spread = (z.float().abs() @ w.o_proj.float().abs().T).cpu()
    err = (parts[me].float() - want.float()).abs()
    assert torch.all(err <= 2**-7 * want.float().abs() + 2**-20 * spread), "o_proj"
    # 2. The attention boundary on those partials.
    b = _rank_order_sum(parts).to(torch.bfloat16)
    cpu = {
        k: getattr(w, k).cpu()
        for k in (
            "post_attn_gain",
            "attn_branch",
            "attn_stream",
            "ffn_gain",
            "router",
            "shared_gain",
            "post_ffn_gain",
            "ffn_branch",
            "ffn_stream",
        )
    }
    want_hp, want_x = (
        t.cpu()
        for t in rms_norm_gated_residual(
            h.to(device),
            b.to(device),
            None,
            None,
            w.post_attn_gain,
            w.attn_branch,
            w.attn_stream,
            w.ffn_gain,
            EPS,
        )
    )
    rstd = torch.rsqrt(b.float().square().mean(-1, keepdim=True) + EPS)
    size = (cpu["attn_branch"] * cpu["post_attn_gain"] * rstd * b.float()).abs() + (
        cpu["attn_stream"] * h
    ).abs()
    hp = _whole(regions("hp", OWNED, False).view(torch.float32))
    assert torch.all((hp - want_hp).abs() <= 2**-20 * size + 1e-30), "h'"
    x = (
        torch.stack(
            [
                words(scratch, plan, "xin", HIDDEN // 2, row=r, copy=copy)
                for r in range(rows)
            ]
        )
        .view(torch.bfloat16)
        .cpu()
    )
    own_x = torch.nn.functional.rms_norm(hp, (HIDDEN,), cpu["ffn_gain"], EPS).to(
        torch.bfloat16
    )
    assert torch.all(
        (own_x.float() - x.float()).abs() <= 2**-7 * own_x.float().abs()
    ), "FFN input: self-consistency"
    carried = cpu["ffn_gain"].abs() * torch.rsqrt(
        want_hp.square().mean(-1, keepdim=True) + EPS
    )
    bound = 2**-7 * want_x.float().abs() + carried * 2**-20 * size
    assert torch.all((x.float() - want_x.float()).abs() <= bound), "FFN input"
    # 3. The router and the top-8 on that input.
    x_dev = x.to(device)
    lg = regions("lg", 8 * EXPERTS, False).view(torch.float32).view(rows, 8, EXPERTS)
    logits = _rank_order_sum(lg.transpose(0, 1))
    want_logits = mm(x_dev, w.router, out_dtype=torch.float32).cpu()
    spread = x.float().abs() @ cpu["router"].float().abs().T
    assert torch.all((logits - want_logits).abs() <= 2**-14 * spread), "router"
    route = regions("route", 2 * TOP_K, False)
    ids, route_w = route[:, :TOP_K].long(), route[:, TOP_K:].view(torch.float32)
    own_w, own_ids = sigmoid_bias_topk_fp32(
        logits.to(device), w.router_bias, TOP_K, SCALING, torch.bfloat16
    )
    assert torch.equal(ids, own_ids.cpu()), "top-8 ids"
    assert torch.equal(route_w, own_w.float().cpu()), "top-8 weights"
    # 4. Both FFN partials: [owner, rows, source, kind, owned] -> [source, kind, rows, 8192].
    red2 = regions("red2", WORLD * 2 * OWNED, True).view(torch.float32)
    red2 = red2.view(rows, WORLD, 2, OWNED).permute(1, 2, 0, 3)
    ffn_parts = torch.cat(list(_gather(red2.contiguous())), -1)
    sh = torch.stack(
        [
            payloads(scratch, plan, "sh", SHARED_OWNED // 2, tag, row=r)
            for r in range(rows)
        ]
    ).view(torch.bfloat16)
    regular_sh = relu2(
        mm(x_dev, w.shared_up),
        torch.empty(rows, SHARED_OWNED, dtype=torch.bfloat16, device=device),
        fp8_scale=None,
    )
    torch.testing.assert_close(sh.float(), regular_sh.float(), rtol=2**-5, atol=1e-6)
    want_shared = mm(sh, w.shared_down, out_dtype=torch.float32).cpu()
    spread = (sh.float().abs() @ w.shared_down.float().abs().T).cpu()
    err = (ffn_parts[me, 0] - want_shared).abs()
    assert torch.all(err <= 2**-16 * spread), "shared partial"
    want_routed = expert_norm_combine(
        relu2_moe_routes(
            x_dev,
            ids.to(device),
            w.expert_start,
            w.up,
            w.down,
            w.up_scale,
            w.down_scale,
            output_dtype=torch.bfloat16,
        ),
        ids.to(device),
        route_w.to(device).bfloat16(),
        w.expert_gain,
        w.expert_start,
        EPS,
    ).cpu()
    if routed_exact:
        diff = ffn_parts[me, 1] != want_routed
        assert not diff.any(), (
            f"routed partial: {int(diff.sum())} values differ, by up to "
            f"{(ffn_parts[me, 1] - want_routed).abs().max().item():.3g}"
        )
    else:
        scale = max(want_routed.abs().max().item(), 1.0)
        torch.testing.assert_close(
            ffn_parts[me, 1], want_routed, atol=5e-3 * scale, rtol=8e-3
        )
    local = (ids >= w.expert_start) & (ids < w.expert_start + LOCAL)
    assert torch.all(ffn_parts[me, 1][~local.any(1)] == 0), "rows with no local route"
    # 5. The FFN boundary on the partials every owner received.
    shared_sum = _rank_order_sum(ffn_parts[:, 0])
    routed_sum = _rank_order_sum(ffn_parts[:, 1])
    want_out, want_next = (
        t.cpu()
        for t in rms_norm_gated_residual(
            hp.to(device),
            routed_sum.to(device),
            shared_sum.to(device),
            w.shared_gain,
            w.post_ffn_gain,
            w.ffn_branch,
            w.ffn_stream,
            next_gain,
            EPS,
        )
    )
    s = shared_sum.to(torch.bfloat16).float()
    q = (
        cpu["shared_gain"] * (torch.rsqrt(s.square().mean(-1, keepdim=True) + EPS) * s)
    ).to(torch.bfloat16)
    a = (routed_sum.to(torch.bfloat16).float() + q.float()).to(torch.bfloat16)
    inv = torch.rsqrt(a.float().square().mean(-1, keepdim=True) + EPS)
    gb = (cpu["ffn_branch"] * cpu["post_ffn_gain"] * inv).abs()
    size = gb * a.float().abs() + (cpu["ffn_stream"] * hp).abs()
    bound = gb * 2**-7 * (a.float().abs() + q.float().abs()) + 2**-20 * size
    stream = _whole(h_out.cpu())
    assert torch.all((stream - want_out).abs() <= bound), "h_out"
    published = torch.stack(
        [
            words(scratch, plan, "xnext", HIDDEN // 2, row=r, copy=copy)
            for r in range(rows)
        ]
    ).cpu()
    nxt = published.view(torch.bfloat16) if folded else a_out.cpu()
    own_next = torch.nn.functional.rms_norm(stream, (HIDDEN,), next_gain.cpu(), EPS).to(
        torch.bfloat16
    )
    assert torch.all(
        (own_next.float() - nxt.float()).abs() <= 2**-7 * own_next.float().abs()
    ), "a_out: self-consistency"
    carried = next_gain.cpu().abs() * torch.rsqrt(
        want_out.square().mean(-1, keepdim=True) + EPS
    )
    bound = 2**-7 * want_next.float().abs() + carried * bound
    assert torch.all((nxt.float() - want_next.float()).abs() <= bound), "a_out"
    assert torch.equal(nxt.view(torch.int32), published), "a_out holds xnext"
    return stream, nxt, ids


def _regular_front(nxt, next_w, table, positions):
    """The regular path's front on the launch's published next input
    ``nxt``: the QKV projection ``mm`` split into q, k, v, and the head
    steps' norm and rotary."""
    qkv = mm(nxt, next_w.wqkv)
    q, k, v = qkv.split((ATTN, HEAD_DIM, HEAD_DIM), dim=-1)
    norm = HeadNorm(
        next_w.q_norm,
        next_w.k_norm,
        0.0,
        EPS,
        round_before_rope=True,
        batch_invariant=False,
    )
    rotary = Rotary(table, positions, RopeStyle.GPTJ, None) if next_w.rope else None
    return q.contiguous(), k.contiguous(), v.contiguous(), norm, rotary


def _check_front(nxt, next_w, table, positions, front):
    """The folded front's BF16 q (an FP8 one: :func:`_check_fp8_front`), k
    and v equal the regular path's on the launch's published next input
    ``nxt``: the QKV projection, then the prologue's head steps
    (``qk_norm_rope``), bit for bit."""
    rows = nxt.shape[0]
    q, k, v, norm, rotary = _regular_front(
        nxt.to(front.k.device), next_w, table, positions
    )
    want_q, want_k = qk_norm_rope(q, k, head_dim=HEAD_DIM, norm=norm, rotary=rotary)
    checks = [
        ("k", front.k, want_k.reshape(rows, HEAD_DIM)),
        ("v", front.v, v),
    ]
    if front.q.dtype == torch.bfloat16:
        checks.append(("q", front.q, want_q.reshape(rows, ATTN)))
    for name, got, want in checks:
        diff = got != want
        assert not diff.any(), (
            f"folded {name}: {int(diff.sum())} values differ, by up to "
            f"{(got.float() - want.float()).abs().max().item():.3g}"
        )


def _check_fp8_front(nxt, next_w, table, positions, front, before):
    """Under a unit-scale FP8 cache: the folded FP8 query and the next
    layer's whole K/V cache hold the bytes the regular path's prologue
    (``gqa_prologue``, FP8 query) gives the cache as it was before the
    launch (``before``: copies of its k and v caches)."""
    rows = nxt.shape[0]
    q, k, v, norm, rotary = _regular_front(
        nxt.to(front.q.device), next_w, table, positions
    )
    k_want, v_want = before
    prologue = gqa_prologue(
        q,
        k,
        v,
        norm=norm,
        rotary=rotary,
        cache=HeadKVCache(k_want, v_want, None, front.cache.slots),
        query_dtype=front.q.dtype,
        return_kv=False,
        solution=None,
        override=None,
    )
    for name, got, want in (
        ("q", front.q, prologue.q.reshape(rows, ATTN)),
        ("k_cache", front.cache.k_cache, k_want),
        ("v_cache", front.cache.v_cache, v_want),
    ):
        diff = got.view(torch.uint8) != want.view(torch.uint8)
        assert not diff.any(), f"folded {name}: {int(diff.sum())} bytes differ"


def _check_route_table(buffers, ids: torch.Tensor, expert_start: int) -> None:
    """The front launch's route table (rplan) equals the regular plan's of
    its top-8 ``ids`` (the launch's route pairs), bit for bit."""
    _, sorted_routes, starts, tile_ends = plan_relu2_routes_gfx950(
        ids.to(buffers.expert_starts.device),
        expert_start,
        LOCAL,
        int(layer.ROUTE_BLOCK_ROWS),
        HIDDEN,
        torch.bfloat16,
    )
    assert torch.equal(buffers.expert_starts, starts), "expert starts"
    assert torch.equal(buffers.tile_ends, tile_ends), "tile ends"
    local = int(starts[-1])
    assert torch.equal(buffers.sorted_routes[:local], sorted_routes[:local]), "routes"


def _worker(
    me: int,
    port: int,
    rows: int,
    chain: int,
    no_route_rank,
    mode: str,
    scale_layout: str,
) -> None:
    """``mode``: "test" (the launch with the parity check and stuck
    records), "served" (through the kernel-boundary ops), "split" (two
    launches around the regular experts), "fold" / "served_fold" (the
    split / served op ending each back launch with the next layer's front),
    "xsplit" / "xfold" / "served_x" / "served_xfold" (the split, fold or
    served op with the experts in the back launch, on MFMA-block weights;
    the served op runs them as the fused launch), "fused" / "fused_fold"
    (the half in one launch with the experts in it, with the parity check
    and stuck records), "served_fold_kv" / "served_xfold_kv":
    served_fold / served_xfold, the launch also writing the next layer's K/V
    into a paged cache, or "served_fold_kv_fp8" / "served_xfold_kv_fp8": the
    same into a unit-scale FP8 cache with an FP8 query. ``scale_layout``:
    the experts' scale order the launches read (Weights)."""
    fp8_kv = mode in ("served_fold_kv_fp8", "served_xfold_kv_fp8")
    kv = mode in ("served_fold_kv", "served_xfold_kv") or fp8_kv
    served = mode in ("served", "served_fold", "served_x", "served_xfold") or kv
    fused_launch = mode in ("fused", "fused_fold")
    fold = mode in ("fold", "served_fold", "xfold", "served_xfold", "fused_fold") or kv
    in_launch = mode in (
        "xsplit",
        "xfold",
        "served_x",
        "served_xfold",
        "served_xfold_kv",
        "served_xfold_kv_fp8",
        "fused",
        "fused_fold",
    )
    # The next layer's cache and the folded query: unit-scale FP8 under an
    # FP8 cache (whose decode reads FP8 queries), else BF16.
    kv_dtype = torch.float8_e4m3fn if fp8_kv else torch.bfloat16
    vendor_split = mode in ("split", "fold", "xsplit", "xfold")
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
        # The served binary has no parity check, so no parity region. The
        # split's launches lay the scratch out as the front plan does.
        plan_of = layer.layer_plan if mode == "test" else layer.front_plan
        plan = plan_of(rows=rows, chain=chain, check_parity=not served)
        weights = [
            Weights(i, me, no_route_rank, device, scale_layout) for i in range(2)
        ]
        table = rope_table(device)
        # Each layer's back launch folds the other layer's front.
        fronts = [
            front_tensors(weights[1 - i], table) if fold else None for i in range(2)
        ]
        fused = [
            prepare_ergo_layer(
                MAX_ROWS,
                (
                    in_launch_tensors(layer_tensors(w, f))
                    if in_launch
                    else layer_tensors(w, f)
                ),
                WORLD,
                me,
            )
            for w, f in zip(weights, fronts)
        ]
        packed = [
            (
                dataclasses.replace(
                    w.packed,
                    front=layer.pack_front(**front_tensors(weights[1 - i], table)),
                )
                if fold
                else w.packed
            )
            for i, w in enumerate(weights)
        ]
        if in_launch:
            packed = [in_launch_packed(p) for p in packed]
        scratch = ctx.zeros(
            (max(plan.scratch_pairs, fused[0].scratch_pairs),), dtype=torch.int64
        )
        group.finish_prepare()
        own = slice(me * OWNED, (me + 1) * OWNED)
        rec = stuck.stuck_buffer(layer.GRID, layer.WAVES, None, scratch.data_ptr(), me)
        # Each rank's attention output; the stream is the same on every rank.
        g = torch.Generator().manual_seed(1000 * me + rows)
        z = [
            torch.randn(rows, ATTN, generator=g).bfloat16().to(device) for _ in LAUNCHES
        ]
        h0 = (
            torch.randn(rows, HIDDEN, generator=torch.Generator().manual_seed(rows)) * 4
        )
        step_t = torch.zeros(1, dtype=torch.int32, device=device)
        # A folding launch's positions and q, k, v outputs, one set a launch.
        g_pos = torch.Generator().manual_seed(77 + rows)
        positions = [
            torch.randint(0, ROPE_POSITIONS, (rows,), generator=g_pos).to(device)
            for _ in LAUNCHES
        ]

        # With kv: each launch's next layer's paged cache (pages of 16 rows)
        # and the rows' write slots.
        g_kv = torch.Generator().manual_seed(91 + rows)
        kv_slots = [
            torch.randperm(KV_PAGES * KV_PAGE_ROWS, generator=g_kv)[:rows].to(device)
            for _ in LAUNCHES
        ]

        def kv_cache():
            return torch.randn(KV_PAGES, KV_PAGE_ROWS, 1, HEAD_DIM, generator=g_kv).to(
                device, kv_dtype
            )

        kv_caches = [
            HeadKVCache(kv_cache(), kv_cache(), None, kv_slots[i])
            for i in range(len(LAUNCHES))
        ]

        def front_outputs():
            return [
                ErgoFront(
                    positions=positions[i],
                    q=torch.empty(rows, ATTN, dtype=kv_dtype, device=device),
                    k=torch.empty(rows, HEAD_DIM, dtype=torch.bfloat16, device=device),
                    v=torch.empty(rows, HEAD_DIM, dtype=torch.bfloat16, device=device),
                    cache=kv_caches[i] if kv else None,
                )
                for i in range(len(LAUNCHES))
            ]

        front_out = front_outputs()

        # The split's hand-off buffers, one set a launch; the served op's,
        # one set for every launch, as serving keeps them.
        split_bufs = [layer.split_buffers(rows, device) for _ in LAUNCHES]
        served_bufs = ergo_layer_buffers(fused[0], MAX_ROWS, device)

        def split(i, h_in, h_out, a_out, compile_only, fronts_out):
            step, lay = LAUNCHES[i]
            w = weights[lay]
            f = fronts_out[i]
            shared = dict(
                scratch=scratch,
                step=step_t,
                peer_bases=group.bases,
                layer=lay,
                chain=chain,
                trace_buf=None,
                stuck_rec=rec.tensor,
                check_parity=True,
                compile_only=compile_only,
            )
            layer.launch_gluon_ergo_layer_front_gfx950(
                packed[lay], z=z[i], h=h_in, buffers=split_bufs[i], **shared
            )
            if compile_only:
                # An empty route table: the projections compile, no tile runs.
                split_bufs[i].expert_starts.zero_()
                split_bufs[i].tile_ends.zero_()
            if not in_launch:
                layer.launch_split_experts_gfx950(packed[lay], split_bufs[i])
            layer.launch_gluon_ergo_layer_back_gfx950(
                packed[lay],
                buffers=split_bufs[i],
                h_out=h_out,
                a_out=a_out,
                next_gain=weights[1 - lay].input_gain[own].contiguous(),
                front_outputs=(
                    layer.FrontOutputs(
                        positions=f.positions, q=f.q, k=f.k, v=f.v, cache=None
                    )
                    if fold
                    else None
                ),
                **shared,
            )

        def launch(i, h_in, h_out, a_out, compile_only=False, fronts_out=front_out):
            step, lay = LAUNCHES[i]
            step_t.fill_(step)
            if vendor_split:
                split(i, h_in, h_out, a_out, compile_only, fronts_out)
                return
            operands = dict(
                z=z[i],
                h=h_in,
                h_out=h_out,
                a_out=a_out,
                next_gain=weights[1 - lay].input_gain[own].contiguous(),
                scratch=scratch,
                step=step_t,
                chain=chain,
            )
            if served:
                op = ergo_layer_compile if compile_only else ergo_layer_decode
                op(
                    fused[lay],
                    bases=group.bases,
                    layer_index=lay,
                    buffers=served_bufs,
                    front=fronts_out[i] if fold else None,
                    **operands,
                )
                return
            if fused_launch:
                f = fronts_out[i]
                layer.launch_gluon_ergo_layer_fused_gfx950(
                    packed[lay],
                    buffers=split_bufs[i],
                    front_outputs=(
                        layer.FrontOutputs(
                            positions=f.positions, q=f.q, k=f.k, v=f.v, cache=None
                        )
                        if fold
                        else None
                    ),
                    peer_bases=group.bases,
                    layer=lay,
                    trace_buf=None,
                    stuck_rec=rec.tensor,
                    check_parity=True,
                    compile_only=compile_only,
                    **operands,
                )
                return
            layer.launch_gluon_ergo_layer_gfx950(
                weights[lay].packed,
                peer_bases=group.bases,
                layer=lay,
                trace_buf=None,
                stuck_rec=rec.tensor,
                check_parity=True,
                compile_only=compile_only,
                **operands,
            )

        def outputs():
            return (
                [torch.empty(rows, OWNED, device=device) for _ in LAUNCHES],
                [
                    torch.empty(rows, HIDDEN, dtype=torch.bfloat16, device=device)
                    for _ in LAUNCHES
                ],
            )

        # Compile on every rank before any launches: a launch polls its peers.
        launch(0, h0[:, own].contiguous().to(device), *[o[0] for o in outputs()], True)
        dist.barrier()
        # One at a time, each checked.
        hs, ys = outputs()
        h_in = h0[:, own].contiguous().to(device)
        h_whole = h0
        for i, (step, lay) in enumerate(LAUNCHES):
            before = (
                (kv_caches[i].k_cache.clone(), kv_caches[i].v_cache.clone())
                if fp8_kv
                else None
            )
            launch(i, h_in, hs[i], ys[i])
            torch.cuda.synchronize()
            dist.barrier()
            w = weights[lay]
            h_whole, nxt, ids = _check_launch(
                me,
                plan,
                scratch,
                w,
                z[i],
                h_whole,
                hs[i],
                ys[i],
                weights[1 - lay].input_gain,
                step,
                lay,
                routed_exact=mode != "test",
                folded=fold,
            )
            if fold:
                _check_front(nxt, weights[1 - lay], table, positions[i], front_out[i])
            if fp8_kv:
                _check_fp8_front(
                    nxt, weights[1 - lay], table, positions[i], front_out[i], before
                )
            elif kv:
                # The next layer's K/V rows in its cache slots, bit for bit
                # what store_prepared would write (the folded k and v).
                c = kv_caches[i]
                flat = KV_PAGES * KV_PAGE_ROWS
                for name, cache, rows_want in (
                    ("k", c.k_cache, front_out[i].k),
                    ("v", c.v_cache, front_out[i].v),
                ):
                    got_rows = cache.reshape(flat, HEAD_DIM)[c.slots]
                    assert torch.equal(
                        got_rows, rows_want
                    ), f"launch {i}: {name} cache rows"
            if vendor_split or fused_launch:
                _check_route_table(split_bufs[i], ids, w.expert_start)
            dist.barrier()
            h_in = hs[i]
        # Back to back on a cleared scratch: the same bits.
        scratch.zero_()
        torch.cuda.synchronize()
        dist.barrier()
        hb, yb = outputs()
        front_back = front_outputs()
        h_in = h0[:, own].contiguous().to(device)
        for i in range(len(LAUNCHES)):
            launch(i, h_in, hb[i], yb[i], fronts_out=front_back)
            h_in = hb[i]
        torch.cuda.synchronize()
        dist.barrier()
        for i in range(len(LAUNCHES)):
            assert torch.equal(hb[i], hs[i]), f"launch {i}: h_out back to back"
            if fold:
                for name in ("q", "k", "v"):
                    # As bytes: the query may be FP8.
                    assert torch.equal(
                        getattr(front_back[i], name).view(torch.uint8),
                        getattr(front_out[i], name).view(torch.uint8),
                    ), f"launch {i}: folded {name} back to back"
            else:
                assert torch.equal(yb[i], ys[i]), f"launch {i}: a_out back to back"
        assert not stuck.records(rec.tensor.cpu()), "stuck-poll records"
        dist.barrier()
    finally:
        dist.destroy_process_group()


def _port() -> int:
    with socket.socket() as sock:
        sock.bind(("", 0))
        return sock.getsockname()[1]


# (rows, chain): decode rows, and one or two requests of a DSpark-6 verify
# (7 tokens each). Every row of this half is independent of the others; the
# chain only selects the plan.
@pytest.mark.parametrize("rows,chain", [(1, 1), (7, 1), (7, 7), (14, 7), (16, 1)])
def test_layer_matches_the_regular_path_on_8_ranks(rows: int, chain: int):
    if torch.cuda.device_count() < WORLD:
        pytest.skip(f"requires {WORLD} GPUs")
    mp.spawn(
        _worker,
        args=(_port(), rows, chain, None, "test", "rows"),
        nprocs=WORLD,
        join=True,
    )


@pytest.mark.parametrize("rows,chain", [(1, 1), (7, 7), (14, 7), (16, 1)])
def test_served_layer_matches_the_regular_path_on_8_ranks(rows: int, chain: int):
    if torch.cuda.device_count() < WORLD:
        pytest.skip(f"requires {WORLD} GPUs")
    mp.spawn(
        _worker,
        args=(_port(), rows, chain, None, "served", "rows"),
        nprocs=WORLD,
        join=True,
    )


@pytest.mark.parametrize("rows,chain", [(1, 1), (7, 7), (14, 7), (16, 1)])
def test_split_layer_matches_the_regular_path_on_8_ranks(rows: int, chain: int):
    if torch.cuda.device_count() < WORLD:
        pytest.skip(f"requires {WORLD} GPUs")
    mp.spawn(
        _worker,
        args=(_port(), rows, chain, None, "split", "rows"),
        nprocs=WORLD,
        join=True,
    )


@pytest.mark.parametrize("mode", ["test", "split"])
def test_layer_with_a_rank_without_routes(mode: str):
    if torch.cuda.device_count() < WORLD:
        pytest.skip(f"requires {WORLD} GPUs")
    mp.spawn(
        _worker, args=(_port(), 7, 7, ZERO_RANK, mode, "rows"), nprocs=WORLD, join=True
    )


# Past 16 rows: the GEMV stages' 16-row MFMA blocks (28, 32), the stages of
# 8 tasks a row in two rounds (56), as DSpark-6 verifies of 4 and 8 requests
# and as decode rows.
@pytest.mark.parametrize("rows,chain", [(28, 7), (32, 1), (56, 7), (56, 1)])
def test_split_layer_past_16_rows_on_8_ranks(rows: int, chain: int):
    if torch.cuda.device_count() < WORLD:
        pytest.skip(f"requires {WORLD} GPUs")
    mp.spawn(
        _worker,
        args=(_port(), rows, chain, None, "split", "rows"),
        nprocs=WORLD,
        join=True,
    )


@pytest.mark.parametrize("rows,chain", [(28, 7), (56, 7)])
def test_served_layer_past_16_rows_on_8_ranks(rows: int, chain: int):
    if torch.cuda.device_count() < WORLD:
        pytest.skip(f"requires {WORLD} GPUs")
    mp.spawn(
        _worker,
        args=(_port(), rows, chain, None, "served", "rows"),
        nprocs=WORLD,
        join=True,
    )


# The single launch ("test") serves up to 16 rows; the served op (the split)
# up to 56.
@pytest.mark.parametrize(
    "mode, rows, chain",
    [("test", 7, 7), ("test", 14, 7), ("served", 7, 7), ("served", 56, 7)],
)
def test_layer_reads_tiled_scales_on_8_ranks(mode: str, rows: int, chain: int):
    """Scales in the tiled order (Relu2ScaleLayout.TILES): the in-launch
    expert stages ("test") and the split's regular experts ("served") give
    what they give on checkpoint-order scales, against the same reference."""
    if torch.cuda.device_count() < WORLD:
        pytest.skip(f"requires {WORLD} GPUs")
    mp.spawn(
        _worker,
        args=(_port(), rows, chain, None, mode, "tiles"),
        nprocs=WORLD,
        join=True,
    )


# The fold: each back launch ends with the other layer's attention front, at
# rows whose regular QKV projection the launch reproduces (5-16).
@pytest.mark.parametrize("rows,chain", [(7, 7), (14, 7), (5, 1), (16, 1)])
def test_split_layer_folds_the_next_front_on_8_ranks(rows: int, chain: int):
    if torch.cuda.device_count() < WORLD:
        pytest.skip(f"requires {WORLD} GPUs")
    mp.spawn(
        _worker,
        args=(_port(), rows, chain, None, "fold", "rows"),
        nprocs=WORLD,
        join=True,
    )


# Served as the gold configuration does too: the experts' scales tiled.
@pytest.mark.parametrize("scale_layout", ["rows", "tiles"])
@pytest.mark.parametrize("rows,chain", [(7, 7), (14, 7)])
def test_served_layer_folds_the_next_front_on_8_ranks(
    rows: int, chain: int, scale_layout: str
):
    if torch.cuda.device_count() < WORLD:
        pytest.skip(f"requires {WORLD} GPUs")
    mp.spawn(
        _worker,
        args=(_port(), rows, chain, None, "served_fold", scale_layout),
        nprocs=WORLD,
        join=True,
    )


# The experts in the split's back launch (xroutes), on MFMA-block weights and
# tiled scales: the regular projections' bits at decode and verify rows, past
# 16 rows (an expert of several 16-row tiles), with the fold, and on a rank
# that no row routes to (no tile: every CTA only raises its down flag).
@pytest.mark.parametrize(
    "rows,chain,mode",
    [
        (1, 1, "xsplit"),
        (16, 1, "xsplit"),
        (56, 7, "xsplit"),
        (7, 7, "xfold"),
        (14, 7, "xfold"),
    ],
)
def test_split_layer_runs_the_experts_in_its_back_launch_on_8_ranks(
    rows: int, chain: int, mode: str
):
    if torch.cuda.device_count() < WORLD:
        pytest.skip(f"requires {WORLD} GPUs")
    mp.spawn(
        _worker,
        args=(_port(), rows, chain, None, mode, "tiles"),
        nprocs=WORLD,
        join=True,
    )


# Served with the experts in the back launch, folded at 7 and 14 rows as the
# gold configuration serves, and unfolded past 16 rows.
@pytest.mark.parametrize(
    "rows,chain,mode",
    [(7, 7, "served_xfold"), (14, 7, "served_xfold"), (56, 7, "served_x")],
)
def test_served_layer_runs_the_experts_in_its_back_launch_on_8_ranks(
    rows: int, chain: int, mode: str
):
    if torch.cuda.device_count() < WORLD:
        pytest.skip(f"requires {WORLD} GPUs")
    mp.spawn(
        _worker,
        args=(_port(), rows, chain, None, mode, "tiles"),
        nprocs=WORLD,
        join=True,
    )


# The half in one launch, the experts in it: decode and verify rows, past 16
# rows, folded at 7 and 14 rows, and a rank that no row routes to.
@pytest.mark.parametrize(
    "rows,chain,mode,no_route_rank",
    [
        (1, 1, "fused", None),
        (16, 1, "fused", None),
        (56, 7, "fused", None),
        (7, 7, "fused_fold", None),
        (14, 7, "fused_fold", None),
        (7, 7, "fused", ZERO_RANK),
    ],
)
def test_the_half_runs_as_one_launch_on_8_ranks(
    rows: int, chain: int, mode: str, no_route_rank
):
    if torch.cuda.device_count() < WORLD:
        pytest.skip(f"requires {WORLD} GPUs")
    mp.spawn(
        _worker,
        args=(_port(), rows, chain, no_route_rank, mode, "tiles"),
        nprocs=WORLD,
        join=True,
    )


def test_in_launch_experts_with_a_rank_without_routes():
    if torch.cuda.device_count() < WORLD:
        pytest.skip(f"requires {WORLD} GPUs")
    mp.spawn(
        _worker,
        args=(_port(), 7, 7, ZERO_RANK, "xsplit", "tiles"),
        nprocs=WORLD,
        join=True,
    )


# The served fold writing the next layer's K/V (--ergo-monokernel-kv-write),
# on the gold configuration's tiled scales, with the experts in the split's
# launches and, packed with experts_in_launch, in the fused launch.
@pytest.mark.parametrize(
    "rows,chain,mode",
    [
        (7, 7, "served_fold_kv"),
        (14, 7, "served_fold_kv"),
        (7, 7, "served_xfold_kv"),
        (14, 7, "served_xfold_kv"),
    ],
)
def test_served_layer_writes_the_next_layers_kv_on_8_ranks(
    rows: int, chain: int, mode: str
):
    if torch.cuda.device_count() < WORLD:
        pytest.skip(f"requires {WORLD} GPUs")
    mp.spawn(
        _worker,
        args=(_port(), rows, chain, None, mode, "tiles"),
        nprocs=WORLD,
        join=True,
    )


# Under a unit-scale FP8 cache (R9-H045): the served fold writes the FP8
# query and K/V rows the regular path's prologue writes, with the experts in
# the split's launches and in the fused launch.
@pytest.mark.parametrize(
    "rows,chain,mode",
    [
        (7, 7, "served_fold_kv_fp8"),
        (14, 7, "served_fold_kv_fp8"),
        (7, 7, "served_xfold_kv_fp8"),
        (14, 7, "served_xfold_kv_fp8"),
    ],
)
def test_served_layer_folds_under_an_fp8_cache_on_8_ranks(
    rows: int, chain: int, mode: str
):
    if torch.cuda.device_count() < WORLD:
        pytest.skip(f"requires {WORLD} GPUs")
    mp.spawn(
        _worker,
        args=(_port(), rows, chain, None, mode, "tiles"),
        nprocs=WORLD,
        join=True,
    )


def test_split_layer_with_a_rank_without_routes_at_56_rows():
    if torch.cuda.device_count() < WORLD:
        pytest.skip(f"requires {WORLD} GPUs")
    mp.spawn(
        _worker,
        args=(_port(), 56, 7, ZERO_RANK, "split", "rows"),
        nprocs=WORLD,
        join=True,
    )


def _sweep_worker(me: int, port: int) -> None:
    """The served op at every ``SWEEP_ROWS`` row count, two layers a step,
    after compiling each row count once (see the module docstring)."""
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
        weights = [Weights(i, me, None, device, "rows") for i in range(2)]
        fused = [
            prepare_ergo_layer(MAX_ROWS, layer_tensors(w, None), WORLD, me)
            for w in weights
        ]
        scratch = ctx.zeros((fused[0].scratch_pairs,), dtype=torch.int64)
        group.finish_prepare()
        own = slice(me * OWNED, (me + 1) * OWNED)
        buffers = ergo_layer_buffers(fused[0], MAX_ROWS, device)
        g = torch.Generator().manual_seed(1000 * me + 7)
        z = [
            torch.randn(MAX_ROWS, ATTN, generator=g).bfloat16().to(device)
            for _ in fused
        ]
        h0 = (
            torch.randn(MAX_ROWS, HIDDEN, generator=torch.Generator().manual_seed(7))
            * 4
        )
        h0 = h0[:, own].contiguous().to(device)
        step_t = torch.zeros(1, dtype=torch.int32, device=device)

        def run(rows: int, step: int, compile_only: bool):
            """Layers 0 and 1 of one step on the first ``rows`` rows."""
            chain = 7 if rows % 7 == 0 else 1
            step_t.fill_(step)
            h_in, outs = h0[:rows], []
            for lay in range(2):
                h_out = torch.empty(rows, OWNED, device=device)
                a_out = torch.empty(rows, HIDDEN, dtype=torch.bfloat16, device=device)
                op = ergo_layer_compile if compile_only else ergo_layer_decode
                op(
                    fused[lay],
                    z=z[lay][:rows],
                    h=h_in,
                    h_out=h_out,
                    a_out=a_out,
                    next_gain=weights[1 - lay].input_gain[own].contiguous(),
                    scratch=scratch,
                    step=step_t,
                    bases=group.bases,
                    layer_index=lay,
                    chain=chain,
                    buffers=buffers,
                    front=None,
                )
                outs += [h_out, a_out]
                h_in = h_out
            return outs

        # Compile every row count on every rank before any launches.
        for rows in SWEEP_ROWS:
            run(rows, 0, compile_only=True)
        torch.cuda.synchronize()
        dist.barrier()
        whole = run(MAX_ROWS, 1, compile_only=False)
        torch.cuda.synchronize()
        dist.barrier()
        # Row counts out of order, as serving's steps change them.
        order = (7, 56, 1, 28, 14, 32, 16, 7, 56)
        with assert_no_triton_compile(
            layer.gluon_ergo_layer_gfx950, gluon_relu2_moe_routes_gfx950
        ):
            for i, rows in enumerate(order):
                outs = run(rows, 2 + i, compile_only=False)
                torch.cuda.synchronize()
                dist.barrier()
                for k, (got, want) in enumerate(zip(outs, whole)):
                    assert torch.equal(
                        got, want[:rows]
                    ), f"{rows} rows: output {k} differs from the 56-row launch's"
        dist.barrier()
    finally:
        dist.destroy_process_group()


def test_served_layer_sweeps_row_counts_without_compiling_on_8_ranks():
    if torch.cuda.device_count() < WORLD:
        pytest.skip(f"requires {WORLD} GPUs")
    mp.spawn(_sweep_worker, args=(_port(),), nprocs=WORLD, join=True)
