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

from test.ci_system.ci_register import register_cuda_ci

import pytest
import torch
from tokenspeed_kernel.ops.activation import relu2
from tokenspeed_kernel.ops.gemm import mm

from tokenspeed.runtime.configs.ergo_config import ErgoConfig
from tokenspeed.runtime.distributed.mapping import Mapping
from tokenspeed.runtime.model_loader.utils import set_default_torch_dtype
from tokenspeed.runtime.models import ergo
from tokenspeed.runtime.models.ergo import ErgoMoE

register_cuda_ci(est_time=60, suite="runtime-1gpu")


def _config(**overrides):
    return ErgoConfig(
        **{
            "num_hidden_layers": 2,
            "global_attention_every_n_layers": 2,
            "local_attention_window": 128,
            "rope_theta": 10000,
            "rms_norm_eps": 1e-12,
            "num_experts_per_tok": 2,
            "moe_routed_scaling_factor": 2.8284271247461903,
            "num_experts": 16,
            "moe_intermediate_size": 128,
            "shared_intermediate_size": 256,
            "hidden_size": 64,
        }
        | overrides
    )


def test_joint_reduction_needs_the_same_ranks_and_pure_ep():
    config = _config()
    assert ErgoMoE(
        config, Mapping(rank=0, world_size=8, moe_ep_size=8), "m", mxfp4=False
    ).joint_group == tuple(range(8))
    # With MoE TP the routes are reduced before normalization: no joint sum.
    mixed = Mapping(rank=0, world_size=8, moe_ep_size=4, moe_tp_size=2)
    assert ErgoMoE(config, mixed, "m", mxfp4=False).joint_group is None
    assert ErgoMoE(config, Mapping(rank=0), "m", mxfp4=False).joint_group is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
@torch.inference_mode()
def test_joint_reduction_sums_both_fp32_partials_in_one_all_reduce(monkeypatch):
    config = _config()
    torch.manual_seed(1217)
    mapping = Mapping(rank=0, world_size=8, moe_ep_size=8)
    with torch.device("cuda"), set_default_torch_dtype(torch.bfloat16):
        moe = ErgoMoE(config, mapping, "m", mxfp4=False)
    for param in moe.parameters():
        param.data.copy_(torch.randn_like(param) * 0.1)
    # One process stands for eight ranks holding the same partials, so both
    # collectives are stubbed: the all-reduce's output buffer is an ordinary
    # allocation (what a backend without producer-direct memory lends), and
    # the all-reduce multiplies by the group size.
    acquired = []

    def acquire_all_reduce_outputs(shapes, like, group):
        acquired.append((shapes, like.dtype, group))
        return tuple(like.new_empty(shape) for shape in shapes)

    calls = []

    def all_reduce(tensor, group):
        calls.append((tensor.clone(), group))
        return tensor * len(group)

    monkeypatch.setattr(ergo, "acquire_all_reduce_outputs", acquire_all_reduce_outputs)
    monkeypatch.setattr(ergo, "all_reduce", all_reduce)
    x = torch.randn(7, config.hidden_size, device="cuda").bfloat16()
    routed, shared = moe(x)

    # Both partials are written into one acquired buffer and reduced once.
    assert acquired == [
        (((2, 7, config.hidden_size),), torch.float32, mapping.moe.tp_ep_group)
    ]
    assert len(calls) == 1
    partials, group = calls[0]
    assert group == mapping.moe.tp_ep_group
    assert partials.shape == (2, 7, config.hidden_size)
    assert partials.dtype == torch.float32
    assert routed.dtype == shared.dtype == torch.float32
    torch.testing.assert_close(routed, 8 * partials[1], rtol=0, atol=0)
    torch.testing.assert_close(shared, 8 * partials[0], rtol=0, atol=0)
    torch.testing.assert_close(
        partials[1],
        moe.routed.local_sum(x, moe.routed.router_logits(x), None),
        rtol=0,
        atol=0,
    )
    activated = relu2(*(2 * (moe.shared.up(x)[0],)), fp8_scale=None)
    # The FP32 partial rounds to the BF16 GEMM output the separate path reduces.
    torch.testing.assert_close(
        partials[0].bfloat16(),
        mm(activated, moe.shared.down.weight),
        rtol=0,
        atol=0,
    )


def test_decode_batches_of_64_verify_requests_take_the_joint_reduction():
    """Up to 64 DSpark-6 verify requests (448 rows) at Ergo's width reduce the
    shared and routed partials in one FP32 all-reduce; larger (prefill)
    batches keep the separate reductions."""
    assert ergo._joint_reduction_fits(torch.empty(448, 8192))
    assert not ergo._joint_reduction_fits(torch.empty(449, 8192))


def _stub_collectives(set_attribute) -> None:
    """One process stands for eight ranks holding the same partials: the
    all-reduce's buffer is an ordinary allocation and the sum multiplies by
    the group size. ``set_attribute`` is ``monkeypatch.setattr`` or, in a
    subprocess, ``setattr``."""

    def acquire_all_reduce_outputs(shapes, like, group):
        return tuple(like.new_empty(shape) for shape in shapes)

    def all_reduce(tensor, group):
        return tensor * len(group)

    set_attribute(ergo, "acquire_all_reduce_outputs", acquire_all_reduce_outputs)
    set_attribute(ergo, "all_reduce", all_reduce)


def _ergo_width_moe() -> ErgoMoE:
    """Rank 0 of an EP8 MoE block at Ergo's router and shared-expert widths:
    256 experts over 8192 channels, and the TP8 shared expert's 8192 -> 1024
    -> 8192 a rank. The routed experts stay narrow to keep the test light."""
    config = _config(hidden_size=8192, shared_intermediate_size=8192, num_experts=256)
    with torch.device("cuda"), set_default_torch_dtype(torch.bfloat16):
        moe = ErgoMoE(
            config, Mapping(rank=0, world_size=8, moe_ep_size=8), "m", mxfp4=False
        )
    generator = torch.Generator(device="cuda").manual_seed(1218)
    for param in moe.parameters():
        param.data.copy_(
            torch.randn(param.shape, device="cuda", generator=generator) * 0.05
        )
    return moe


# 7, 21 and 448 rows run the router and the shared up in one launch on gfx950
# (mm_pair); 56 rows run them apart (the shared up takes the skinny GEMM).
@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
@torch.inference_mode()
@pytest.mark.parametrize("rows", [7, 21, 56, 448])
def test_joint_forward_at_ergo_width_keeps_each_projections_bits(monkeypatch, rows):
    _stub_collectives(monkeypatch.setattr)
    moe = _ergo_width_moe()
    x = torch.randn(rows, 8192, device="cuda").bfloat16()
    routed, shared = moe(x)
    logits = mm(x, moe.routed.gate_kernel, out_dtype=torch.float32)
    activated = mm(x, moe.shared.up.weight, activation="relu2")
    torch.testing.assert_close(
        routed, 8 * moe.routed.local_sum(x, logits, None), rtol=0, atol=0
    )
    torch.testing.assert_close(
        shared,
        8 * mm(activated, moe.shared.down.weight, out_dtype=torch.float32),
        rtol=0,
        atol=0,
    )


def _ordinary_bytes() -> int:
    return sum(
        segment["total_size"]
        for segment in torch.cuda.memory_snapshot()
        if segment["device"] == torch.cuda.current_device()
        and tuple(segment["segment_pool_id"]) == (0, 0)
    )


def _check_joint_state_placement() -> None:
    """The joint forward's GEMM state stays in the state region.

    The decode GEMM pair (router + shared up) and the shared down keep
    split-K partials and zeroed arrival counters across eager launches. A
    memory release unmaps only the memory saver's regions, so they must sit
    in the region the runtime registers with ``set_zeroed_state_region``,
    never in an ordinary Torch segment. Private pools stand in for the
    regions, as in the gfx950 GEMM scratch test.
    """
    import tokenspeed_kernel.workspace as workspace

    weights_pool = torch.cuda.MemPool()
    workspace_pool = torch.cuda.MemPool()
    inputs_pool = torch.cuda.MemPool()
    workspace.set_zeroed_state_region(lambda: torch.cuda.use_mem_pool(workspace_pool))
    _stub_collectives(setattr)
    with torch.cuda.use_mem_pool(weights_pool):
        moe = _ergo_width_moe()
    with torch.cuda.use_mem_pool(inputs_pool):
        inputs = [
            torch.randn(rows, 8192, device="cuda").bfloat16()
            for rows in (7, 21, 56, 448)
        ]

    def eager() -> list[torch.Tensor]:
        with torch.inference_mode():
            return [part.cpu() for x in inputs for part in moe(x)]

    expected = eager()
    for _ in range(3):
        torch.cuda.synchronize()
        # As the runtime's release does for eager GEMMs (Device.empty_cache):
        # drop the per-stream BLAS workspaces, then the allocator's cache.
        torch._C._cuda_clearCublasWorkspaces()
        torch.cuda.empty_cache()
        # What a release would leave mapped: nothing outside the regions.
        assert _ordinary_bytes() == 0, _ordinary_bytes()
        for got, want in zip(eager(), expected, strict=True):
            torch.testing.assert_close(got, want, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
def test_joint_forward_keeps_no_state_in_ordinary_segments():
    import subprocess
    import sys
    from pathlib import Path

    # A fresh process, so no earlier test's allocations are counted.
    subprocess.run(
        [
            sys.executable,
            "-c",
            "from test.runtime.test_ergo_moe_joint_reduction import "
            "_check_joint_state_placement; _check_joint_state_placement()",
        ],
        cwd=Path(__file__).resolve().parents[2],
        check=True,
        timeout=600,
    )
