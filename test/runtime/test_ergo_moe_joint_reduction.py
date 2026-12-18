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

register_cuda_ci(est_time=15, suite="runtime-1gpu")


def _config():
    return ErgoConfig(
        num_hidden_layers=2,
        global_attention_every_n_layers=2,
        local_attention_window=128,
        rope_theta=10000,
        rms_norm_eps=1e-12,
        num_experts_per_tok=2,
        moe_routed_scaling_factor=2.8284271247461903,
        num_experts=16,
        moe_intermediate_size=128,
        shared_intermediate_size=256,
        hidden_size=64,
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
        partials[1], moe.routed.local_sum(x, None), rtol=0, atol=0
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
