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

"""``--ergo-expert-weight-blocks``: Ergo's routed experts load their packed
MXFP4 weights in the MFMA-block order of ``relu2_moe_routes_weight_blocks``
(with tiled scales) and give the same outputs as with checkpoint-order
weights."""

import json
from test.ci_system.ci_register import register_cuda_ci

import pytest
import torch

from tokenspeed.runtime.configs.ergo_config import ErgoConfig
from tokenspeed.runtime.distributed.mapping import Mapping
from tokenspeed.runtime.model_loader.weight_utils import default_weight_loader
from tokenspeed.runtime.models.ergo_moe import ErgoRoutedExperts

register_cuda_ci(est_time=30, suite="runtime-1gpu")

# The smallest widths the decode tiles stream (an even number of K blocks:
# up 512-wide, down 256-wide), with several 16-row groups and 128-input
# chunks a row, so the block order differs from the checkpoint's.
HIDDEN, INTER, EXPERTS = 1024, 512, 4


def _config(expert_scale_tiles: bool, expert_weight_blocks: bool) -> ErgoConfig:
    return ErgoConfig(
        num_hidden_layers=2,
        global_attention_every_n_layers=2,
        local_attention_window=128,
        rope_theta=10000,
        rms_norm_eps=1e-12,
        num_experts_per_tok=2,
        moe_routed_scaling_factor=2.8284271247461903,
        num_experts=EXPERTS,
        moe_intermediate_size=INTER,
        hidden_size=HIDDEN,
        expert_scale_tiles=expert_scale_tiles,
        expert_weight_blocks=expert_weight_blocks,
    )


def _gfx950() -> bool:
    if not torch.cuda.is_available() or torch.version.hip is None:
        return False
    return torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx950")


def _server_args(tmp_path, architecture: str, scale_tiles: bool):
    from tokenspeed.runtime.utils.server_args import ServerArgs

    (tmp_path / "config.json").write_text(json.dumps({"architectures": [architecture]}))
    args = ServerArgs(model="x")
    args.model = str(tmp_path)
    args.ergo_expert_scale_tiles = scale_tiles
    args.ergo_expert_weight_blocks = True
    return args


def test_the_flag_needs_tiled_scales_and_ergo(tmp_path) -> None:
    """--ergo-expert-weight-blocks reads tiled scales, which apply to Ergo
    only: either missing is refused at startup."""
    with pytest.raises(ValueError, match="needs --ergo-expert-scale-tiles"):
        _server_args(tmp_path, "ErgoForCausalLM", False).resolve_model_defaults()
    with pytest.raises(ValueError, match="applies to Ergo only"):
        _server_args(tmp_path, "LlamaForCausalLM", True).resolve_model_defaults()


def test_blocks_without_tiled_scales_or_mxfp4_are_refused() -> None:
    """The module refuses MFMA-block weights without tiled scales, and BF16
    experts (no packed weights) refuse both."""
    with pytest.raises(ValueError, match="tiled scales"):
        ErgoRoutedExperts(_config(False, True), Mapping(rank=0), mxfp4=True)
    with pytest.raises(ValueError, match="MXFP4"):
        ErgoRoutedExperts(_config(True, True), Mapping(rank=0), mxfp4=False)


def _checkpoint(seed: int) -> dict[str, torch.Tensor]:
    """A random MXFP4 checkpoint on the host, as the loader reads it."""
    g = torch.Generator().manual_seed(seed)
    return {
        "up_proj": torch.randint(256, (EXPERTS, INTER, HIDDEN // 2), generator=g).to(
            torch.uint8
        ),
        "down_proj": torch.randint(256, (EXPERTS, HIDDEN, INTER // 2), generator=g).to(
            torch.uint8
        ),
        # Non-uniform E8M0 scales: a misplaced scale changes the outputs.
        "up_proj_scale": torch.randint(
            118, 124, (EXPERTS, INTER, HIDDEN // 32), generator=g
        ).to(torch.uint8),
        "down_proj_scale": torch.randint(
            118, 124, (EXPERTS, HIDDEN, INTER // 32), generator=g
        ).to(torch.uint8),
        "gate_kernel": (torch.randn(HIDDEN, EXPERTS, generator=g) / HIDDEN**0.5).to(
            torch.bfloat16
        ),
        "router_bias": torch.linspace(-0.3, 0.3, EXPERTS),
        "expert_output_norm.scale": 1 + 0.1 * torch.randn(EXPERTS, HIDDEN, generator=g),
    }


def _load(layer: ErgoRoutedExperts, checkpoint: dict[str, torch.Tensor]) -> None:
    for name, tensor in checkpoint.items():
        param = layer.get_parameter(name)
        loader = getattr(param, "weight_loader", default_weight_loader)
        loader(param, tensor)


@pytest.mark.skipif(not _gfx950(), reason="the weight-blocks kernel is gfx950's")
@torch.inference_mode()
def test_weight_blocks_load_in_place_and_match_rows_bitwise() -> None:
    """The packed weights load in the MFMA-block order into the parameters'
    own storage (no extra GPU allocation, no second copy), and the routed
    sums equal the tiled-scales module's on checkpoint-order weights bit for
    bit, at decode sizes and past them (16-, 32- and 64-row tiles)."""
    from tokenspeed_kernel.ops.moe import block_relu2_moe_weights

    checkpoint = _checkpoint(2026)
    with torch.device("cuda"):
        rows_layer = ErgoRoutedExperts(
            _config(True, False), Mapping(rank=0), mxfp4=True
        )
        blocks_layer = ErgoRoutedExperts(
            _config(True, True), Mapping(rank=0), mxfp4=True
        )
    _load(rows_layer, checkpoint)
    assert not rows_layer.weight_blocks and blocks_layer.weight_blocks

    pointers = [p.data_ptr() for p in blocks_layer.parameters()]
    torch.cuda.synchronize()
    allocated = torch.cuda.memory_allocated()
    _load(blocks_layer, checkpoint)
    torch.cuda.synchronize()
    assert torch.cuda.memory_allocated() == allocated
    assert pointers == [p.data_ptr() for p in blocks_layer.parameters()]
    for param, weights in (
        (blocks_layer.up_proj, checkpoint["up_proj"]),
        (blocks_layer.down_proj, checkpoint["down_proj"]),
    ):
        assert torch.equal(param.cpu(), block_relu2_moe_weights(weights))
        assert not torch.equal(param.cpu(), weights)
    # The scales are tiled the same way in both modules.
    assert torch.equal(blocks_layer.up_proj_scale, rows_layer.up_proj_scale)

    # 2 routes a row: 16-row tiles up to 1536 rows, 32-row to 2048, 64 past.
    for rows in (1, 7, 56, 1800, 2100):
        x = torch.randn(rows, HIDDEN, device="cuda", dtype=torch.bfloat16)
        want = rows_layer.local_sum(x, rows_layer.router_logits(x), None)
        got = blocks_layer.local_sum(x, blocks_layer.router_logits(x), None)
        assert torch.equal(got, want)
        assert got.any()
