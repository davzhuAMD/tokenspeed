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

"""The Ergo decode monokernel seam: which steps launch, which layers pack,
and the startup refusal. CPU only."""

from __future__ import annotations

import json
import os
import re
import sys

import pytest
import torch
from tokenspeed_kernel.ops.attention.prologue.types import (
    FP8TensorScales,
    HeadKVCache,
)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=10, suite="runtime-1gpu")

from tokenspeed.runtime.configs.ergo_config import ErgoConfig  # noqa: E402
from tokenspeed.runtime.distributed.mapping import Mapping  # noqa: E402
from tokenspeed.runtime.execution.context import ForwardContext  # noqa: E402
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode  # noqa: E402
from tokenspeed.runtime.execution.output_layout import (  # noqa: E402
    ForwardOutputLayout,
)
from tokenspeed.runtime.model_loader.utils import set_default_torch_dtype  # noqa: E402
from tokenspeed.runtime.models.ergo import (  # noqa: E402
    ErgoDecoderLayer,
    ErgoForCausalLM,
    ErgoMonokernelDecoderLayer,
)
from tokenspeed.runtime.models.ergo_monokernel import (  # noqa: E402
    BOUNDARY_LAYER,
    DEFAULT_REQUESTS,
    DEFAULT_ROWS,
    MAX_REQUESTS,
    MAX_ROWS,
    NOT_MXFP4,
    NOT_TP8_EP8,
    OTHER_CONSTANTS,
    OTHER_SHAPES,
    RowGate,
    enable_decode_monokernels,
    experts_in_launch_switch,
    front_attention,
    front_folds,
    front_tensors,
    model_reasons,
    row_gate,
    takes_monokernels,
    whole_rows_layers,
)
from tokenspeed.runtime.utils.env import global_server_args_dict  # noqa: E402
from tokenspeed.runtime.utils.server_args import (  # noqa: E402
    ServerArgs,
    decode_monokernel_refusal,
)


def _ctx(mode: ForwardMode, bs: int, rows: int) -> ForwardContext:
    return ForwardContext(
        attn_backend=None,
        token_to_kv_pool=None,
        bs=bs,
        num_extends=bs if mode.is_extend() else 0,
        input_num_tokens=rows,
        forward_mode=mode,
        output_layout=ForwardOutputLayout(0, 0, bs, 1),
    )


def test_decode_steps_of_up_to_eight_requests_take_the_kernels() -> None:
    """1 to 8 requests of equal rows, at most 8 rows a request (a DSpark-6
    verify is 7) and 56 in all, launch under the widest gate; anything else
    keeps the regular path."""
    assert (MAX_REQUESTS, MAX_ROWS) == (8, 56)
    full = RowGate(MAX_REQUESTS, MAX_ROWS)
    assert takes_monokernels(1, _ctx(ForwardMode.DECODE, 1, 1), full)
    assert takes_monokernels(7, _ctx(ForwardMode.DECODE, 1, 7), full)
    assert takes_monokernels(14, _ctx(ForwardMode.DECODE, 2, 14), full)
    assert takes_monokernels(16, _ctx(ForwardMode.DECODE, 2, 16), full)
    assert takes_monokernels(21, _ctx(ForwardMode.DECODE, 3, 21), full)
    assert takes_monokernels(28, _ctx(ForwardMode.DECODE, 4, 28), full)
    assert takes_monokernels(8, _ctx(ForwardMode.DECODE, 8, 8), full)
    assert takes_monokernels(56, _ctx(ForwardMode.DECODE, 8, 56), full)
    assert takes_monokernels(56, _ctx(ForwardMode.DECODE, 7, 56), full)
    # Nine requests, or rows past 56 (eight requests of 8 rows).
    assert not takes_monokernels(9, _ctx(ForwardMode.DECODE, 9, 9), full)
    assert not takes_monokernels(64, _ctx(ForwardMode.DECODE, 8, 64), full)
    assert not takes_monokernels(18, _ctx(ForwardMode.DECODE, 2, 18), full)
    # One request's 16 rows: a chain the kernels do not compile.
    assert not takes_monokernels(16, _ctx(ForwardMode.DECODE, 1, 16), full)
    assert not takes_monokernels(7, _ctx(ForwardMode.EXTEND, 1, 7), full)
    assert not takes_monokernels(1, _ctx(ForwardMode.IDLE, 1, 1), full)


def test_without_the_flag_the_gate_keeps_round_5s_range(monkeypatch) -> None:
    """Without --decode-monokernel-max-rows a launch serves at most two
    requests and 16 rows, as round 5 did: three or more requests keep the
    regular path even when their rows fit."""
    monkeypatch.setitem(global_server_args_dict, "decode_monokernel_max_rows", None)
    gate = row_gate()
    assert gate == RowGate(DEFAULT_REQUESTS, DEFAULT_ROWS) == RowGate(2, 16)
    assert takes_monokernels(7, _ctx(ForwardMode.DECODE, 1, 7), gate)
    assert takes_monokernels(14, _ctx(ForwardMode.DECODE, 2, 14), gate)
    assert takes_monokernels(16, _ctx(ForwardMode.DECODE, 2, 16), gate)
    assert not takes_monokernels(3, _ctx(ForwardMode.DECODE, 3, 3), gate)
    assert not takes_monokernels(8, _ctx(ForwardMode.DECODE, 8, 8), gate)
    assert not takes_monokernels(21, _ctx(ForwardMode.DECODE, 3, 21), gate)
    assert not takes_monokernels(28, _ctx(ForwardMode.DECODE, 4, 28), gate)


def test_the_row_gate_keeps_larger_steps_regular(monkeypatch) -> None:
    """--decode-monokernel-max-rows N serves up to eight requests and N rows:
    7 launches one request's verify, not two."""
    monkeypatch.setitem(global_server_args_dict, "decode_monokernel_max_rows", 7)
    gate = row_gate()
    assert gate == RowGate(MAX_REQUESTS, 7)
    assert takes_monokernels(7, _ctx(ForwardMode.DECODE, 1, 7), gate)
    assert not takes_monokernels(14, _ctx(ForwardMode.DECODE, 2, 14), gate)
    monkeypatch.setitem(global_server_args_dict, "decode_monokernel_max_rows", 28)
    gate = row_gate()
    assert takes_monokernels(28, _ctx(ForwardMode.DECODE, 4, 28), gate)
    assert takes_monokernels(8, _ctx(ForwardMode.DECODE, 8, 8), gate)
    assert not takes_monokernels(35, _ctx(ForwardMode.DECODE, 5, 35), gate)
    monkeypatch.setitem(global_server_args_dict, "decode_monokernel_max_rows", 56)
    assert takes_monokernels(56, _ctx(ForwardMode.DECODE, 8, 56), row_gate())
    monkeypatch.setitem(global_server_args_dict, "decode_monokernel_max_rows", 57)
    with pytest.raises(ValueError, match="take 1-56 rows"):
        row_gate()


def test_the_kv_write_flag_needs_ergo_and_the_monokernel(tmp_path) -> None:
    """--ergo-monokernel-kv-write only changes Ergo's folding launches:
    without --decode-monokernel, or on another checkpoint, startup fails
    instead of the flag doing nothing."""
    from tokenspeed.runtime.utils.server_args import ServerArgs

    def resolve(architecture: str, monokernel: bool) -> None:
        (tmp_path / "config.json").write_text(
            json.dumps({"architectures": [architecture]})
        )
        args = ServerArgs(model="x")
        args.model = str(tmp_path)
        args.decode_monokernel = monokernel
        args.ergo_monokernel_kv_write = True
        args.resolve_model_defaults()

    with pytest.raises(ValueError, match="needs --decode-monokernel"):
        resolve("ErgoForCausalLM", False)
    with pytest.raises(ValueError, match="applies to Ergo only"):
        resolve("LlamaForCausalLM", False)
    resolve("ErgoForCausalLM", True)


def test_the_last_launch_and_tapped_launches_return_whole_rows() -> None:
    """Layers 1-62 launch on a 64-layer model. The launch before the regular
    last layer, and every launch whose leaving residual a draft taps
    (capture id i + 1), return whole residual rows; a tap of layer 0's
    output (id 1) leaves the launches alone."""
    fused = {i: object() for i in range(1, 63)}
    assert whole_rows_layers(fused, []) == {62}
    assert whole_rows_layers(fused, [1, 32, 63]) == {31, 62}


def _config(**overrides) -> ErgoConfig:
    """Ergo's served dimensions, without weights."""
    values = dict(
        architectures=["ErgoForCausalLM"],
        vocab_size=1024,
        hidden_size=8192,
        num_attention_heads=64,
        head_dim=128,
        num_key_value_heads=8,
        num_hidden_layers=64,
        num_dense_blocks=1,
        global_attention_every_n_layers=4,
        local_attention_window=512,
        rope_theta=10000,
        rms_norm_eps=1e-12,
        first_dense_intermediate_size=32768,
        shared_intermediate_size=8192,
        moe_intermediate_size=4096,
        num_experts=256,
        num_experts_per_tok=8,
        moe_routed_scaling_factor=2.8284271247461903,
    )
    values.update(overrides)
    return ErgoConfig(**values)


def _mapping(world: int, moe_tp: int, moe_ep: int) -> Mapping:
    return Mapping(
        rank=0,
        world_size=world,
        attn_tp_size=world,
        attn_dp_size=1,
        dense_tp_size=world,
        dense_dp_size=1,
        moe_tp_size=moe_tp,
        moe_ep_size=moe_ep,
        moe_dp_size=1,
        vision_tp_size=1,
        vision_dp_size=world,
        linear_attn_tp_size=world,
        pp_size=1,
        pp_layer_partition=None,
        nprocs_per_node=world,
        nnodes=1,
        base_gpu_id=0,
        gpu_id_step=1,
    )


def test_ergo_at_tp8_ep8_has_monokernels() -> None:
    assert model_reasons(_config(), _mapping(8, 1, 8)) == []
    assert decode_monokernel_refusal(["ErgoForCausalLM"]) is None
    assert _config(decode_monokernel=True).decode_monokernel


@pytest.mark.parametrize("moe_tp, moe_ep", [(8, 1), (4, 2)])
def test_other_moe_splits_keep_the_regular_path(moe_tp, moe_ep) -> None:
    """The experts stage reads whole local experts (EP8)."""
    assert model_reasons(_config(), _mapping(8, moe_tp, moe_ep)) == [NOT_TP8_EP8]


@pytest.mark.parametrize(
    "override, reason",
    [({"hidden_size": 4096}, OTHER_SHAPES), ({"rms_norm_eps": 1e-6}, OTHER_CONSTANTS)],
)
def test_other_dimensions_keep_the_regular_path(override, reason) -> None:
    assert model_reasons(_config(**override), _mapping(8, 1, 8)) == [reason]


def _tiny_model() -> ErgoForCausalLM:
    """A 4-layer Ergo model on one rank with BF16 experts and the switch on:
    the kernels serve none of its layers."""
    config = _config(
        vocab_size=128,
        hidden_size=256,
        num_attention_heads=2,
        num_key_value_heads=1,
        num_hidden_layers=4,
        global_attention_every_n_layers=2,
        local_attention_window=13,
        max_position_embeddings=192,
        first_dense_intermediate_size=192,
        shared_intermediate_size=128,
        intermediate_size=128,
        moe_intermediate_size=128,
        num_experts=4,
        num_experts_per_tok=2,
        moe_expert_output_rms_norm=True,
        moe_latent_size=0,
        moe_routing_method="sigmoid_topk",
        tie_word_embeddings=False,
        global_attention_scale=None,
        decode_monokernel=True,
    )
    with set_default_torch_dtype(torch.bfloat16):
        return ErgoForCausalLM(config, Mapping(rank=0, world_size=1), quant_config=None)


def test_the_switch_builds_monokernel_layers() -> None:
    model = _tiny_model()
    assert all(
        isinstance(layer, ErgoMonokernelDecoderLayer)
        and isinstance(layer, ErgoDecoderLayer)
        for layer in model.model.layers
    )
    assert model.model.monokernel_state is None


def test_a_model_the_kernels_cannot_pack_fails_startup() -> None:
    """--decode-monokernel never serves a layer without its kernel: loading
    fails and names every non-boundary layer with its reasons. The boundary
    layers (0 and the last) keep the regular code and are not reported."""
    model = _tiny_model()
    with pytest.raises(ValueError) as failure:
        enable_decode_monokernels(model.model)
    message = str(failure.value)
    for reason in (NOT_TP8_EP8, OTHER_SHAPES, NOT_MXFP4):
        assert re.search(re.escape(reason) + r": layers 1, 2\b", message), message
    assert BOUNDARY_LAYER not in message
    assert all(layer.fused is None for layer in model.model.layers)


def test_a_launch_folds_the_next_layers_front_unless_it_is_a_boundary() -> None:
    """Layer i's launch takes layer i + 1's attention front (its wqkv shard,
    per-head norm gains and RoPE table, None on a layer without RoPE) when
    layer i + 1 launches too; the launch before the last layer folds none."""
    model = _tiny_model().model
    last = len(model.layers) - 1
    for index in range(1, last):
        front = front_tensors(model, index)
        if index + 1 == last:
            assert front is None, index
            continue
        attention = model.layers[index + 1].attention
        assert front["qkv"] is attention.wqkv.weight
        assert front["q_norm"] is attention.q_norm.weight
        assert front["k_norm"] is attention.k_norm.weight
        rotary = attention.attn.rotary_emb
        if rotary is None:
            assert front["cos_sin"] is None and front["neox"] is False
        else:
            assert front["cos_sin"] is rotary.cos_sin_cache
            assert front["neox"] is rotary.is_neox_style


def test_a_launch_folds_by_the_next_layers_attention() -> None:
    """Whether a launch folds the next layer's front depends on the query
    dtype of that layer's attention, which may differ from its own (a
    sliding layer before a global one): the state keeps the next layer's
    attention of every layer packed with its front, and of no other."""
    from tokenspeed_kernel.ops.model.ergo.monokernel import FusedDecodeLayer

    model = _tiny_model().model

    def packed(front_rows: frozenset[int]) -> FusedDecodeLayer:
        return FusedDecodeLayer(
            decode=None,
            allocate_buffers=None,
            weights=None,
            scratch_pairs=0,
            front_rows=front_rows,
        )

    fused = {1: packed(frozenset(range(5, 15))), 2: packed(frozenset())}
    attention = front_attention(model, fused)
    assert list(attention) == [1]
    assert attention[1] is model.layers[2].attention.attn
    assert attention[1] is not model.layers[1].attention.attn


def _head_cache(dtype: torch.dtype, scales=None) -> HeadKVCache:
    """A one-head cache target of 16 slots, the launch's 7 rows."""
    return HeadKVCache(
        k_cache=torch.zeros(16, 1, 128, dtype=dtype),
        v_cache=torch.zeros(16, 1, 128, dtype=dtype),
        scales=scales,
        slots=torch.arange(7),
    )


def test_a_launch_folds_where_the_next_layer_gets_the_fronts_bits() -> None:
    """A launch folds the next layer's front where it rounds q, k and v once
    to the dtypes that layer reads, as the prologue's store does: a BF16
    query (store_prepared then writes its BF16 rows), or with the KV write
    an FP8 query into a unit-scale FP8 cache. An FP8 query without the KV
    write (store_prepared would convert the BF16 k and v rows again) and a
    scaled FP8 cache keep the regular front."""
    fp8 = torch.float8_e4m3fn
    bf16 = torch.bfloat16
    assert front_folds(bf16, None)
    assert not front_folds(fp8, None)
    assert front_folds(bf16, _head_cache(bf16))
    assert not front_folds(fp8, _head_cache(bf16))
    assert front_folds(fp8, _head_cache(fp8))
    assert front_folds(bf16, _head_cache(fp8))
    assert not front_folds(torch.float8_e5m2, _head_cache(fp8))
    scaled = _head_cache(fp8, FP8TensorScales(k=0.5, v=2.0))
    assert not front_folds(fp8, scaled)
    assert not front_folds(bf16, _head_cache(torch.float16))


def _ergo_args(tmp_path, **flags) -> ServerArgs:
    (tmp_path / "config.json").write_text(
        json.dumps({"architectures": ["ErgoForCausalLM"]})
    )
    args = ServerArgs(model="x")
    args.model = str(tmp_path)
    for name, value in flags.items():
        setattr(args, name, value)
    return args


def test_experts_in_launch_needs_the_monokernel_and_weight_blocks(tmp_path) -> None:
    """--decode-monokernel-experts-in-launch runs the experts in the
    monokernel's launch on MFMA-block weights: startup refuses it without
    either."""
    with pytest.raises(ValueError, match="needs --decode-monokernel$"):
        _ergo_args(
            tmp_path,
            decode_monokernel_experts_in_launch=True,
            ergo_expert_scale_tiles=True,
            ergo_expert_weight_blocks=True,
        ).resolve_model_defaults()
    with pytest.raises(ValueError, match="needs --ergo-expert-weight-blocks"):
        _ergo_args(
            tmp_path,
            decode_monokernel=True,
            decode_monokernel_experts_in_launch=True,
            ergo_expert_scale_tiles=True,
        ).resolve_model_defaults()


def test_the_experts_in_launch_switch_reads_the_flag(monkeypatch) -> None:
    """The layers pack the in-launch experts exactly when the flag is set."""
    monkeypatch.setitem(
        global_server_args_dict, "decode_monokernel_experts_in_launch", False
    )
    assert experts_in_launch_switch() is False
    monkeypatch.setitem(
        global_server_args_dict, "decode_monokernel_experts_in_launch", True
    )
    assert experts_in_launch_switch() is True
