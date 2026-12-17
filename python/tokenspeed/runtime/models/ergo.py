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

"""Inference for Amazon Ergo BF16 and MXFP4 checkpoints."""

from collections.abc import Iterable
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from tokenspeed_kernel.ops.activation import relu2
from tokenspeed_kernel.ops.attention.prologue import HeadNorm
from tokenspeed_kernel.ops.gemm import mm
from tokenspeed_kernel.ops.residual import rms_norm_gated_residual
from tokenspeed_kernel.platform import current_platform
from torch import nn

from tokenspeed.runtime.configs.ergo_config import ErgoConfig
from tokenspeed.runtime.distributed.comm_backend import get_global_backend
from tokenspeed.runtime.distributed.comm_ops import (
    acquire_all_reduce_outputs,
    all_reduce,
    can_acquire_all_reduce_outputs,
    prepare_all_reduce_buffers,
)
from tokenspeed.runtime.distributed.mapping import Mapping
from tokenspeed.runtime.execution.context import ForwardContext
from tokenspeed.runtime.layers.linear import (
    ColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
)
from tokenspeed.runtime.layers.logits_processor import LogitsProcessor
from tokenspeed.runtime.layers.paged_attention import (
    PagedAttention,
    hf_sliding_window_to_window_left,
)
from tokenspeed.runtime.layers.quantization.mxfp4 import Mxfp4Config
from tokenspeed.runtime.layers.rotary_embedding import RotaryEmbedding
from tokenspeed.runtime.layers.vocab_parallel_embedding import VocabParallelEmbedding
from tokenspeed.runtime.model_loader.weight_utils import (
    bind_or_copy,
    default_weight_loader,
)
from tokenspeed.runtime.models.base import BaseCausalLM
from tokenspeed.runtime.models.base.transformer_model import notify_target_capture
from tokenspeed.runtime.models.ergo_moe import ErgoRoutedExperts
from tokenspeed.runtime.models.utils import validate_attention_partition
from tokenspeed.runtime.utils import add_prefix
from tokenspeed.runtime.utils.env import global_server_args_dict
from tokenspeed.runtime.utils.server_args import spec_rope_positions

if TYPE_CHECKING:
    from tokenspeed_kernel.ops.communication._iris.residual_rmsnorm import (
        LamportResidualRMSNorm,
    )

# FP32 all-reduce capacity prepared for the MoE sums at width 8192: routed sums
# of up to 256 rows, or ErgoMoE's joint shared + routed partials of up to 128
# rows (decode verify batches), within the gfx950 Iris window.
_MOE_FP32_ALL_REDUCE_MAX_BYTES = 8 << 20


def _joint_reduction_fits(x: torch.Tensor) -> bool:
    """Whether ErgoMoE's two FP32 partials fit the prepared FP32 all-reduce.

    Decode batches do. Larger (prefill) batches reduce the shared expert in
    BF16 on its own rather than doubling its reduction bytes in FP32.
    Collective decision: every rank of the group sees the same rows.
    """
    joint_bytes = 2 * x.size(0) * x.size(1) * torch.float32.itemsize
    return 0 < joint_bytes <= _MOE_FP32_ALL_REDUCE_MAX_BYTES


def _reduction_output(
    projection: RowParallelLinear, rows: int, like: torch.Tensor
) -> torch.Tensor | None:
    """Memory the TP all-reduce of the projection's output reads in place, or None.

    A projection that writes its partial sums there spares the all-reduce its
    staging copy. Collective: every rank of the projection's TP group calls
    this with the same rows.
    """
    if projection.tp_size == 1:
        return None
    shapes = ((rows, projection.output_size),)
    if not can_acquire_all_reduce_outputs(shapes, like, projection.tp_group):
        return None
    return acquire_all_reduce_outputs(shapes, like, projection.tp_group)[0]


class ErgoRMSNorm(nn.Module):
    """Normalize the final dimension and apply its learned gain in FP32.

    Attributes:
        weight: FP32 gain per channel.
        eps: Term added to the mean square before taking its reciprocal root.
    """

    def __init__(self, size: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(size, dtype=torch.float32))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x.float(), self.weight.shape, self.weight, self.eps)


class ErgoResidualGate(nn.Module):
    """Mix a normalized branch and FP32 residual with a gate per channel.

    One fused launch normalizes the branch, updates the residual and
    normalizes the result for the next projection (``rms_norm_gated_residual``)
    with the rounding of the unfused FP32 ops.

    Attributes:
        scale: Learned logits. Their sigmoid weights the branch, and the
            complementary coefficient ``sqrt(1 - sigmoid(scale)**2)`` weights
            the incoming residual.
        eps: Epsilon of the norms around the gate.
        branch_coefficient, stream_coefficient: FP32 ``sigmoid(scale)`` and
            its complement, derived from ``scale`` after each load, or None
            before the first load.
    """

    def __init__(self, hidden_size: int, eps: float):
        super().__init__()
        self.scale = nn.Parameter(torch.empty(hidden_size, dtype=torch.float32))
        self.eps = eps
        self.branch_coefficient: torch.Tensor | None = None
        self.stream_coefficient: torch.Tensor | None = None

    def refresh_coefficients(self) -> None:
        """Derive the gate coefficients from the loaded logits in place."""
        gate = self.scale.detach().sigmoid()
        # Stable sqrt(1 - gate**2) when sigmoid rounds to one.
        carry = (1 + gate).sqrt() * (-0.5 * F.softplus(self.scale.detach())).exp()
        self.branch_coefficient = bind_or_copy(self.branch_coefficient, gate)
        self.stream_coefficient = bind_or_copy(self.stream_coefficient, carry)

    def forward(
        self,
        residual: torch.Tensor,
        branch: torch.Tensor,
        shared: torch.Tensor | None,
        shared_norm: ErgoRMSNorm | None,
        branch_norm: ErgoRMSNorm,
        next_norm: ErgoRMSNorm,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the updated FP32 residual and the next BF16 input.

        Args:
            residual: FP32 residual rows entering the gate.
            branch: Branch output, BF16 or FP32 rounded to BF16 first.
            shared: BF16 shared-expert rows that ``shared_norm`` normalizes
                and the branch adds in BF16, or None.
            shared_norm: Norm of ``shared``; None exactly when it is None.
            branch_norm: Norm applied to the branch before gating.
            next_norm: Input norm of the next attention or of the final head.
        """
        self._check_coefficients()
        return rms_norm_gated_residual(
            residual,
            branch,
            shared,
            shared_norm.weight if shared_norm is not None else None,
            branch_norm.weight,
            self.branch_coefficient,
            self.stream_coefficient,
            next_norm.weight,
            self.eps,
        )

    def reduce_forward(
        self,
        residual: torch.Tensor,
        partial: torch.Tensor,
        reduction: "LamportResidualRMSNorm",
        branch_norm: ErgoRMSNorm,
        next_norm: ErgoRMSNorm,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``forward`` on a branch given as BF16 TP partials, summed in one launch.

        ``reduction`` is the group's prepared row-owned Lamport reduction; the
        sum is in FP32 rank order, rounded once to BF16, and both mean
        squares are summed in the kernel's own order.
        """
        # Iris collectives are prepared per group, outside the kernel registry.
        from tokenspeed_kernel.ops.communication.iris import (
            iris_lamport_gated_residual_rmsnorm,
        )

        self._check_coefficients()
        return iris_lamport_gated_residual_rmsnorm(
            reduction,
            partial,
            residual,
            branch_norm.weight,
            self.branch_coefficient,
            self.stream_coefficient,
            next_norm.weight,
            self.eps,
        )

    def _check_coefficients(self) -> None:
        if self.branch_coefficient is None or self.stream_coefficient is None:
            raise RuntimeError("Ergo gate coefficients are derived after loading")


class ErgoRotaryEmbedding(RotaryEmbedding):
    """Build interleaved RoPE from FP32 frequencies using FP64 position angles.

    Attributes:
        cos_sin_cache: FP32 cosine and sine table shared by the sliding layers.
    """

    def _compute_cos_sin_cache(self) -> torch.Tensor:
        # At one million positions the FP32 angle loses phase. The checkpoint
        # defines its frequencies in FP32, then forms angles and trig in FP64.
        inv_freq = self._compute_inv_freq(self.base).double()
        positions = torch.arange(
            self.max_position_embeddings, dtype=torch.float64, device=inv_freq.device
        )
        angles = torch.outer(positions, inv_freq)
        return torch.cat((angles.cos().float(), angles.sin().float()), dim=-1)


class ErgoAttention(nn.Module):
    """Apply grouped-query attention with head-wise Q/K normalization.

    Normalized heads round to BF16 before rotation. This fixes the reduction
    order for each head even when the prologue changes its tile size.

    Attributes:
        wqkv: Tensor-parallel fused query, key and value projection.
        q_size, kv_size: Widths of the local query and each local KV projection.
        q_norm, k_norm: Per-head gains applied before any rotary embedding.
        attn: Paged attention with interleaved RoPE for sliding layers or
            full-history attention without position embeddings for global layers.
        wo: Output projection; ``forward`` sums its TP partials or leaves
            them to the layer boundary.
    """

    def __init__(
        self,
        config: ErgoConfig,
        mapping: Mapping,
        layer_id: int,
        prefix: str,
        rotary: RotaryEmbedding | None,
    ):
        super().__init__()
        tp = mapping.attn
        heads, kv_heads, dim = (
            config.num_attention_heads,
            config.num_key_value_heads,
            config.head_dim,
        )
        validate_attention_partition(heads, kv_heads, tp.tp_size)
        parallel = dict(
            tp_rank=tp.tp_rank, tp_size=tp.tp_size, tp_group=tp.tp_group, bias=False
        )
        self.wqkv = QKVParallelLinear(
            config.hidden_size,
            dim,
            heads,
            kv_heads,
            prefix=add_prefix("wqkv", prefix),
            **parallel,
        )
        self.wo = RowParallelLinear(
            heads * dim,
            config.hidden_size,
            reduce_results=False,
            prefix=add_prefix("wo", prefix),
            **parallel,
        )
        self.q_size = self.wqkv.num_heads * dim
        self.kv_size = self.wqkv.num_kv_heads * dim
        self.q_norm = ErgoRMSNorm(dim, config.rms_norm_eps)
        self.k_norm = ErgoRMSNorm(dim, config.rms_norm_eps)
        local = rotary is not None
        scale = (
            1.0
            if local or config.global_attention_scale is None
            else config.global_attention_scale
        )
        self.attn = PagedAttention(
            self.wqkv.num_heads,
            dim,
            dim**-0.5 * scale,
            num_kv_heads=self.wqkv.num_kv_heads,
            layer_id=layer_id,
            sliding_window_size=(
                hf_sliding_window_to_window_left(config.sliding_window) if local else -1
            ),
            rotary_emb=rotary,
            qk_norm=HeadNorm(
                self.q_norm.weight,
                self.k_norm.weight,
                0.0,
                config.rms_norm_eps,
                round_before_rope=True,
                batch_invariant=False,
            ),
        )

    def forward(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        ctx: ForwardContext,
        reduce: bool,
    ) -> torch.Tensor:
        """Attend and project; sum the TP partials over the group if ``reduce``.

        Without ``reduce`` the caller sums the partials (a fused reduction).
        """
        if not x.shape[0]:
            return x
        qkv, _ = self.wqkv(x)
        q, k, v = qkv.split((self.q_size, self.kv_size, self.kv_size), dim=-1)
        attended = self.attn(q, k, v, positions, ctx).reshape(x.shape[0], self.q_size)
        if not reduce or self.wo.tp_size == 1:
            return self.wo(attended)[0]
        out = _reduction_output(self.wo, x.shape[0], attended)
        return all_reduce(self.wo(attended, out=out)[0], self.wo.tp_group)


class ErgoMLP(nn.Module):
    """Squared-ReLU feed-forward network for dense blocks and shared experts.

    Attributes:
        up: Projects into this rank's intermediate channels.
        down: Projects the squared activations back to the hidden width and
            reduces the TP partials.
    """

    def __init__(
        self, hidden_size: int, intermediate_size: int, mapping: Mapping, prefix: str
    ):
        super().__init__()
        tp = mapping.dense
        parallel = dict(
            tp_rank=tp.tp_rank, tp_size=tp.tp_size, tp_group=tp.tp_group, bias=False
        )
        self.up = ColumnParallelLinear(
            hidden_size, intermediate_size, prefix=add_prefix("up", prefix), **parallel
        )
        self.down = RowParallelLinear(
            intermediate_size,
            hidden_size,
            reduce_results=True,
            prefix=add_prefix("down", prefix),
            **parallel,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        projected, _ = self.up(x)
        # One launch squares the positive part in FP32 and rounds it to BF16
        # once, as relu().square() does.
        activated = relu2(projected, projected, fp8_scale=None)
        out = _reduction_output(self.down, x.shape[0], activated)
        return self.down(activated, out=out)[0]


class ErgoMoE(nn.Module):
    """Combine a shared expert with the normalized, weighted routed experts.

    Attributes:
        shared: Squared-ReLU expert applied to every token.
        shared_norm: RMSNorm applied to the complete shared-expert output.
        routed: Sigmoid top-k router and routed experts with per-expert output gains.
    """

    def __init__(
        self, config: ErgoConfig, mapping: Mapping, prefix: str, *, mxfp4: bool
    ):
        super().__init__()
        self.shared = ErgoMLP(
            config.hidden_size,
            config.shared_intermediate_size,
            mapping,
            add_prefix("shared", prefix),
        )
        self.shared_norm = ErgoRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.routed = ErgoRoutedExperts(config, mapping, mxfp4=mxfp4)
        # When the routed experts sum their local sums over the same ranks that
        # sum the shared expert's TP partials, one all-reduce serves both.
        self.joint_group = (
            mapping.moe.tp_ep_group
            if self.routed.sums_over_ep
            and mapping.dense.has_tp
            and mapping.dense.tp_group == mapping.moe.tp_ep_group
            else None
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the routed sum and the unnormalized shared-expert rows.

        Both are FP32 after the joint reduction (``_joint_forward``). Otherwise
        the routed sum is FP32 after an expert-parallel reduction and BF16
        without one, and the shared rows are BF16. The layer boundary rounds
        FP32 inputs to BF16, normalizes the shared rows with ``shared_norm``,
        rounds them to BF16 and adds them to the routed sum.
        """
        if self.joint_group is not None and _joint_reduction_fits(x):
            return self._joint_forward(x)
        shared = self.shared(x)
        return self.routed(x), shared

    def _joint_forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Sum the shared TP partial and the routed local sum in one all-reduce.

        Both FP32 partials land in one buffer. The shared down projection
        writes its unreduced FP32 GEMM output, so the boundary's one BF16
        rounding of the FP32 sum replaces the BF16 rounding of each rank's
        partial and of their BF16 sum. The routed local sum is unchanged.
        """
        partials = torch.empty(
            (2, x.size(0), self.shared.down.output_size),
            dtype=torch.float32,
            device=x.device,
        )
        projected, _ = self.shared.up(x)
        activated = relu2(projected, projected, fp8_scale=None)
        # The shared expert is BF16, so its down projection is a plain GEMM.
        mm(activated, self.shared.down.weight, out_dtype=torch.float32, out=partials[0])
        self.routed.local_sum(x, partials[1])
        shared, routed = all_reduce(partials, self.joint_group).unbind(0)
        return routed, shared


class ErgoDecoderLayer(nn.Module):
    """Run BF16 attention and feed-forward branches against an FP32 residual.

    Attributes:
        attention, feed_forward: GQA followed by a dense MLP or an expert block.
        attention_norm, ffn_norm: FP32 input norms for the two branches.
        post_attention_norm, post_ffn_norm: Branch output norms before gating.
        post_attention_residual, post_ffn_residual: Gates that update the
            residual after each branch.
        attention_reduction: The attention TP group's row-owned Lamport
            reduction, prepared before graph capture (gfx950 TP4/TP8), that
            sums the attention partials inside the post-attention boundary
            for up to its row capacity; None to all-reduce them first.
    """

    def __init__(
        self,
        config: ErgoConfig,
        mapping: Mapping,
        layer_id: int,
        prefix: str,
        rotary: RotaryEmbedding | None,
        *,
        mxfp4: bool,
    ):
        super().__init__()
        hidden, eps = config.hidden_size, config.rms_norm_eps
        self.attention_norm = ErgoRMSNorm(hidden, eps)
        self.attention = ErgoAttention(
            config, mapping, layer_id, add_prefix("attention", prefix), rotary
        )
        self.post_attention_norm = ErgoRMSNorm(hidden, eps)
        self.post_attention_residual = ErgoResidualGate(hidden, eps)
        self.ffn_norm = ErgoRMSNorm(hidden, eps)
        ffn_prefix = add_prefix("feed_forward", prefix)
        self.feed_forward = (
            ErgoMLP(hidden, config.first_dense_intermediate_size, mapping, ffn_prefix)
            if layer_id < config.num_dense_blocks
            else ErgoMoE(config, mapping, ffn_prefix, mxfp4=mxfp4)
        )
        self.post_ffn_norm = ErgoRMSNorm(hidden, eps)
        self.post_ffn_residual = ErgoResidualGate(hidden, eps)
        # The attention TP group's prepared fused reduction, if any.
        self.attention_reduction: LamportResidualRMSNorm | None = None

    def forward(
        self,
        residual: torch.Tensor,
        hidden: torch.Tensor,
        positions: torch.Tensor,
        ctx: ForwardContext,
        next_norm: ErgoRMSNorm,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run one layer on ``hidden``, the BF16 ``attention_norm`` of ``residual``.

        Returns the FP32 residual leaving the layer and ``next_norm`` of it
        in BF16, the input of the next layer or of the vocabulary head.
        """
        reduction = self.attention_reduction
        rows = hidden.shape[0]
        # Decode-sized batches sum the attention partials in the boundary.
        fused = reduction is not None and 0 < rows <= reduction.max_rows
        attended = self.attention(hidden, positions, ctx, reduce=not fused)
        if fused:
            residual, hidden = self.post_attention_residual.reduce_forward(
                residual, attended, reduction, self.post_attention_norm, self.ffn_norm
            )
        else:
            residual, hidden = self.post_attention_residual(
                residual, attended, None, None, self.post_attention_norm, self.ffn_norm
            )
        if isinstance(self.feed_forward, ErgoMoE):
            branch, shared = self.feed_forward(hidden)
            shared_norm = self.feed_forward.shared_norm
        else:
            branch, shared, shared_norm = self.feed_forward(hidden), None, None
        return self.post_ffn_residual(
            residual, branch, shared, shared_norm, self.post_ffn_norm, next_norm
        )


class ErgoModel(nn.Module):
    """Ergo decoder with full-width, output-normalized sigmoid top-k experts.

    A single pipeline stage holds complete token rows and each local head's
    retained KV history. Dense TP and joint MoE TP/EP widths must divide the
    attention TP width so their reductions operate on the same token rows.
    The projections use BF16. The routed expert weights can also be loaded
    from the checkpoint's packed MXFP4 representation.

    Attributes:
        embed_tokens: Vocabulary-sharded FP32 embedding that starts the residual.
        layers: Dense and MoE decoder layers in checkpoint order.
        norm: Final FP32 normalization before casting to the vocabulary head dtype.
        rope_positions: Capacity of the table allocated once for the sliding
            layers, including speculative lookahead, or None for an all-global stack.
        layers_to_capture: Residual capture positions configured by the draft model.
    """

    def __init__(self, config: ErgoConfig, mapping: Mapping, quant_config, prefix: str):
        super().__init__()
        if mapping.pp_size != 1 or mapping.attn.has_kvp or mapping.attn.has_head_tp:
            raise ValueError("Ergo requires complete token rows on one pipeline stage")
        if (
            mapping.attn.tp_size % mapping.dense.tp_size
            or mapping.attn.tp_size % mapping.moe.tp_ep_size
        ):
            raise ValueError(
                "Ergo dense and MoE groups must operate on replicated attention rows"
            )
        if (
            config.moe_latent_size
            or not config.moe_expert_output_rms_norm
            or config.moe_routing_method != "sigmoid_topk"
        ):
            raise ValueError(
                "Ergo requires full-width experts with output RMSNorm and sigmoid_topk routing"
            )
        if quant_config is not None and not (
            isinstance(quant_config, Mxfp4Config)
            and quant_config.is_checkpoint_mxfp4_serialized
        ):
            raise ValueError(
                "Ergo supports BF16 and checkpoint-quantized MXFP4 routed experts"
            )
        if torch.get_default_dtype() != torch.bfloat16:
            raise ValueError(
                "Ergo requires --dtype bfloat16 for its branch projections"
            )
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            params_dtype=torch.float32,
            prefix=add_prefix("embed_tokens", prefix),
            tp_rank=mapping.attn.tp_rank,
            tp_size=mapping.attn.tp_size,
            tp_group=mapping.attn.tp_group,
        )
        layer_types = config.layer_types
        rotary = None
        if "sliding_attention" in layer_types:
            context = (
                global_server_args_dict["max_model_len"]
                or config.max_position_embeddings
            )
            verify_width = (
                global_server_args_dict.get("speculative_num_draft_tokens") or 0
            )
            rotary = ErgoRotaryEmbedding(
                head_size=config.head_dim,
                rotary_dim=config.head_dim,
                max_position_embeddings=spec_rope_positions(context, verify_width),
                base=config.rope_theta,
                is_neox_style=False,
                dtype=torch.float32,
            )
        self.rope_positions: int | None = (
            rotary.position_capacity if rotary is not None else None
        )
        self.layers = nn.ModuleList(
            ErgoDecoderLayer(
                config,
                mapping,
                i,
                add_prefix(f"layers.{i}", prefix),
                rotary if kind == "sliding_attention" else None,
                mxfp4=quant_config is not None,
            )
            for i, kind in enumerate(layer_types)
        )
        self.norm = ErgoRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.layers_to_capture: list[int] = []
        self._dflash_capture_idx_map: dict[int, int] = {}

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        ctx: ForwardContext,
        input_embeds: torch.Tensor | None = None,
    ):
        residual = (
            self.embed_tokens(input_ids)
            if input_embeds is None
            else input_embeds.float()
        )
        # Each layer boundary also applies the next input norm.
        hidden = self.layers[0].attention_norm(residual).to(torch.bfloat16)
        taps = []
        for i, layer in enumerate(self.layers):
            next_norm = (
                self.layers[i + 1].attention_norm
                if i + 1 < len(self.layers)
                else self.norm
            )
            residual, hidden = layer(residual, hidden, positions, ctx, next_norm)
            # The base capture API numbers the residual entering the next layer.
            capture_id = i + 1 if i + 1 < len(self.layers) else len(self.layers) + 1
            if capture_id in self.layers_to_capture:
                taps.append(residual.to(torch.bfloat16))
                if ctx.target_capture_sink is not None:
                    notify_target_capture(
                        ctx.target_capture_sink,
                        self._dflash_capture_idx_map,
                        capture_id,
                        taps,
                    )
        return hidden, taps or None


class ErgoLogitsProcessor(LogitsProcessor):
    """Project hidden states with the BF16 vocabulary head into FP32 logits."""

    def _project_logits(self, hidden_states, lm_head, embedding_bias):
        return mm(
            hidden_states.to(lm_head.weight.dtype),
            lm_head.weight,
            bias=embedding_bias,
            out_dtype=torch.float32,
        )

    def sampled_shard_dtype(self, lm_head):
        return torch.float32


class ErgoForCausalLM(BaseCausalLM):
    """Serve Amazon Ergo checkpoints and expose residual taps to the drafter.

    Attributes:
        model_cls: Selects ErgoModel as the decoder backbone.
        logits_processor_cls: Selects ErgoLogitsProcessor for vocabulary scoring.
        supports_aux_capture: True when the decoder can return post-layer
            residuals requested by a drafter.
        model: Decoder backbone whose FP32 embedding and BF16 residual taps
            are available to the drafter.
        lm_head: Vocabulary projection shared with the drafter.
        logits_processor: Selects scoring rows and returns FP32 logits.
        rope_positions: Addressable rotary positions for startup validation.
    """

    model_cls = ErgoModel
    logits_processor_cls = ErgoLogitsProcessor
    supports_aux_capture = True

    @property
    def rope_positions(self) -> int | None:
        return self.model.rope_positions

    def resolve_lm_head(self, config, quant_config, prefix):
        # Both published precisions store an ordinary BF16 output matrix.
        return super().resolve_lm_head(config, None, prefix)

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        parameters = dict(self.named_parameters())
        loaded = set()
        for name, tensor in weights:
            if name == "output.weight":
                dest = "lm_head.weight"
            elif name == "tok_embeddings.weight":
                dest = "model.embed_tokens.weight"
            elif ".feed_forward." in name:
                block, leaf = name.split(".feed_forward.")
                base = f"model.{block}.feed_forward"
                if leaf in ("shared_up_proj", "shared_down_proj"):
                    projection = "up" if leaf == "shared_up_proj" else "down"
                    dest = f"{base}.shared.{projection}.weight"
                    tensor = tensor.T
                elif leaf == "shared_expert_output_norm.scale":
                    dest = f"{base}.shared_norm.weight"
                elif leaf in ("up.weight", "down.weight"):
                    dest = f"{base}.{leaf}"
                else:
                    dest = f"{base}.routed.{leaf}"
            else:
                dest = f"model.{name}"
            if dest not in parameters:
                raise ValueError(f"Unexpected Ergo checkpoint tensor {name!r}")
            param = parameters[dest]
            loader = getattr(param, "weight_loader", default_weight_loader)
            loader(param, tensor)
            loaded.add(dest)
        # Startup reads the whole checkpoint. Live weight updates can supply
        # a subset of parameters in each call within their update session.
        if not self._weight_update_active:
            missing = parameters.keys() - loaded
            if missing:
                raise ValueError(f"Missing Ergo checkpoint tensors: {sorted(missing)}")
        self.post_load_weights()
        return loaded

    def post_load_weights(self) -> None:
        for layer in self.model.layers:
            layer.post_attention_residual.refresh_coefficients()
            layer.post_ffn_residual.refresh_coefficients()

    def prepare_communication_runtime(self, max_num_tokens: int) -> bool:
        """Prepare the attention boundary's fused reduction and FP32 MoE sums.

        ``ErgoRoutedExperts`` sums FP32 outputs over the MoE TP/EP group. With
        capacity prepared there, sums up to ``_MOE_FP32_ALL_REDUCE_MAX_BYTES``
        take the backend's FP32 path (Iris on gfx950) instead of RCCL; larger
        ones keep RCCL. Collective over the attention and MoE groups: every
        rank calls it before cache planning and graph capture.
        """
        prepared = self._prepare_attention_reduction(max_num_tokens)
        moe = self.mapping.moe
        if moe.tp_ep_size == 1:
            return prepared
        # ErgoMoE's joint reduction sums two [rows, hidden] partials.
        capacity = min(
            2 * max_num_tokens * self.config.hidden_size,
            _MOE_FP32_ALL_REDUCE_MAX_BYTES // torch.float32.itemsize,
        )
        return (
            prepare_all_reduce_buffers(
                moe.tp_ep_group,
                staged_max_numel=capacity,
                producer_direct_max_numel=0,
                dtype=torch.float32,
                backend=None,
            )
            or prepared
        )

    def _prepare_attention_reduction(self, max_num_tokens: int) -> bool:
        """Prepare the attention boundary's fused reduction (gfx950 TP4/TP8).

        The row-owned Lamport reduction of the attention TP group then sums
        the ``wo`` partials of forwards of up to its row capacity inside the
        post-attention boundary (``ErgoResidualGate.reduce_forward``); larger
        forwards keep the all-reduce. Collective over the group, before cache
        planning and graph capture.
        """
        # Iris needs Gluon at import time, before its support check can run.
        if not current_platform().is_cdna4:
            return False
        from tokenspeed_kernel.ops.communication._iris.residual_rmsnorm import (
            LamportResidualRMSNorm,
        )
        from tokenspeed_kernel.ops.communication.iris import (
            iris_lamport_residual_rmsnorm_supported,
            prepare_iris_lamport_residual_rmsnorm,
        )

        from tokenspeed.runtime.distributed.comm_backend.auto import AutoBackend

        attn = self.mapping.attn
        hidden = int(self.config.hidden_size)
        backend = get_global_backend()
        if (
            not iris_lamport_residual_rmsnorm_supported(
                attn.tp_size, hidden, torch.bfloat16
            )
            or not isinstance(backend, AutoBackend)
            # Creates the group's BF16 Iris state, whose peers the reduction uses.
            or not backend.prepare_all_reduce_runtime(attn.tp_group, torch.bfloat16)
        ):
            return False
        reduction = prepare_iris_lamport_residual_rmsnorm(
            backend.iris.state(attn.tp_group, torch.bfloat16),
            min(max_num_tokens, LamportResidualRMSNorm.MAX_ROWS),
            hidden,
        )
        for layer in self.model.layers:
            layer.attention_reduction = reduction
        return True


EntryClass = ErgoForCausalLM
