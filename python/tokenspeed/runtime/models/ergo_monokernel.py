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

"""Ergo decode monokernel seam (``docs/design/monokernel.md``).

With ``--decode-monokernel``, ``ErgoModel`` builds every decoder layer from
``ErgoMonokernelDecoderLayer`` (:class:`ErgoMonokernelLayer` before the
regular layer class). A decode step that the kernels serve runs the
post-attention half of every MoE layer as one persistent launch per layer
and TP8 rank (``tokenspeed_kernel.ops.model.ergo.monokernel``):

* o_proj and the attention all-reduce;
* the attention boundary;
* the router and top-8;
* the EP8 routed experts and the TP8 shared expert;
* the joint FFN all-reduce;
* the FFN boundary with the next layer's input norm.

The attention core (QKV projection, RoPE and the attention kernel) keeps the
regular code and hands the launch its output before ``wo``, as DeepSeek
V4.1's launches take their attention sublayer's output.

* ``ErgoForCausalLM.post_quant_warmup`` calls :func:`enable_decode_monokernels`,
  which packs each layer's launch from the loaded modules. Every layer but the
  boundary layers must have one, or startup fails with the reasons.
* ``prepare_communication_runtime`` calls :func:`prepare_monokernel_state`,
  before cache sizing and graph capture. It gives the layers and the model one
  :class:`ErgoMonokernelState`, whose mailbox scratch is on the Iris symmetric
  heap: stages push to their peers. The state also holds the buffers a launch
  hands on between its kernels, one set for every layer, in the memory
  saver's ``workspace`` region: they keep their addresses and contents across
  a ``weights`` release and resume.
* ``ErgoModel.forward`` calls ``start_step()`` before its layers and
  ``finish_step()`` after them.

**Rows.** A step serves 1 to 8 requests of equal rows, at most 56 rows: a
token row each, or a DSpark verify of 7 rows each. Other steps keep the
regular path. Whether a step launches depends only on its mode and rows, so
every packed layer launches or none does.

**Boundary layers.** Layer 0 (the dense layer, after the embedding) and the
last layer (before the LM head) keep the regular code in every forward.

**The boundary between launches.** Rank ``r`` keeps hidden columns ``1024 r ..``
of the FP32 residual (``h``) from one launch to the next. It also hands the next
layer the whole BF16 attention input (``a_out``, normalized with that layer's
input norm).
- The first launch after a regular layer takes its owned columns of the whole
  residual rows.
- A launch returns the whole residual rows (an all-gather of the owned
  columns) when the next layer keeps the regular code or a draft's capture
  taps them (:meth:`ErgoMonokernelState.returns_whole_rows`). Otherwise it
  returns the input rows unchanged: the next launch reads the owned columns
  from the state.

**The next layer's front in the launch.** When the next layer launches too
(layers 1-61's launches; layer 62's next is a boundary layer), a launch of
the fold rows (``FusedDecodeLayer.front_rows``: those whose regular QKV
projection it reproduces bit for bit) ends with the next layer's QKV
projection, per-head norm and RoPE, into the state's ``front_query`` /
``front_k`` / ``front_v``, and writes no ``a_out``. The next layer then writes
them to its cache with ``PagedAttention.store_prepared`` (the prologue stays the
cache writer) and attends, instead of running its projection and prologue
(:attr:`ErgoMonokernelState.front_query`). With ``--ergo-monokernel-kv-write``
the launch also writes the next layer's key and value rows into that layer's
cache (``PagedAttention.write_target``: its padded write slots, native BF16 or
unit-scale FP8 caches), and the next layer attends without ``store_prepared``:
one launch less a layer (``attention-prologue.md``, "Who writes the KV cache").
A launch folds only where the next layer gets the regular front's bits
(:func:`front_folds`): under an FP8 cache, whose decode reads FP8 queries, the
launch rounds q, k and v once to FP8 as the prologue's store does, so it folds
there only with the KV write (``store_prepared`` would convert BF16 k and v
rows a second time).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import torch
import torch.distributed as dist
from tokenspeed_kernel.ops.attention.prologue.types import HeadKVCache, KVCacheFormat

from tokenspeed.runtime.execution.context import ForwardContext
from tokenspeed.runtime.models.monokernel import (
    NO_KERNEL,
    MonokernelLayer,
    MonokernelState,
    unserved_error,
)

logger = logging.getLogger(__name__)

# Token rows of one launch: 1 to MAX_REQUESTS requests' decode rows or
# verifies, at most CHAIN_ROWS rows a request and MAX_ROWS in all (the split
# launches' rows: eight DSpark-6 verifies of 7 rows). A step of more requests
# or rows keeps the regular path.
MAX_REQUESTS = 8
CHAIN_ROWS = 8
MAX_ROWS = 56
# Without --decode-monokernel-max-rows the launches keep the range round 5
# served: up to DEFAULT_REQUESTS requests and DEFAULT_ROWS rows. The rest of
# the range above is opt-in through the flag.
DEFAULT_REQUESTS = 2
DEFAULT_ROWS = 16
WORLD = 8
# The kernels' model dimensions and constants (tokenspeed_kernel_amd's
# ergo/dims.py). A checkpoint with other values keeps the regular path.
KERNEL_SHAPES = {
    "hidden_size": 8192,
    "num_attention_heads": 64,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "num_experts": 256,
    "num_experts_per_tok": 8,
    "moe_intermediate_size": 4096,
    "shared_intermediate_size": 8192,
}
KERNEL_CONSTANTS = {"rms_norm_eps": 1e-12}
# The rank's query heads (8 of 128) and its key or value head (one of 128)
# under TP8: the folded front's q / k / v widths.
HEAD_DIM = KERNEL_SHAPES["head_dim"]
Q_WIDTH = KERNEL_SHAPES["num_attention_heads"] // WORLD * HEAD_DIM

# Why a layer has no monokernel. The startup report groups layers by these.
BOUNDARY_LAYER = "the first and last layers hand over to the embedding and the LM head"
NOT_TP8_EP8 = (
    "attention and the dense projections are not TP8 with the routed experts "
    "EP8 over the same 8 ranks"
)
OTHER_SHAPES = "model dimensions other than the kernels'"
OTHER_CONSTANTS = "model constants other than the kernels'"
NOT_MOE = "the layer's feed-forward is not an expert block"
NOT_MXFP4 = "the routed experts are not MXFP4"
NO_JOINT = "the shared and routed partials are not one joint FP32 all-reduce"


def front_folds(query_dtype: torch.dtype, target: HeadKVCache | None) -> bool:
    """Whether a launch folding the next layer's attention front gives that
    layer the regular front's bits. The launch rounds q once to
    ``query_dtype``, the dtype the next layer's attention reads, and with the
    KV write (``target``, that layer's cache target) k and v once to the
    cache's dtype, as the prologue's store converts them: native BF16 or
    unit-scale FP8 rows. Without the KV write (``target`` None) the next
    layer's ``store_prepared`` takes the launch's BF16 rows, so only a BF16
    query folds."""
    if target is None:
        return query_dtype == torch.bfloat16
    if target.format is KVCacheFormat.NATIVE:
        return target.k_cache.dtype == torch.bfloat16 and query_dtype == torch.bfloat16
    if target.format is KVCacheFormat.FP8:
        return query_dtype in (torch.bfloat16, target.k_cache.dtype)
    return False


def model_reasons(config, mapping) -> list[str]:
    """Why no layer of a model of ``config`` on ``mapping`` has a monokernel
    (empty when the kernels can serve it)."""
    reasons = []
    if not (
        mapping.attn.tp_size == WORLD
        and mapping.dense.tp_size == WORLD
        and mapping.moe.ep_size == WORLD
        and mapping.moe.tp_size == 1
        and mapping.attn.tp_group == mapping.moe.tp_ep_group
    ):
        reasons.append(NOT_TP8_EP8)
    if any(getattr(config, k) != v for k, v in KERNEL_SHAPES.items()):
        reasons.append(OTHER_SHAPES)
    if any(getattr(config, k) != v for k, v in KERNEL_CONSTANTS.items()):
        reasons.append(OTHER_CONSTANTS)
    return reasons


def layer_reasons(config, layer: torch.nn.Module) -> list[str]:
    """Why ``layer`` (an ``ErgoDecoderLayer``) has no monokernel, past the
    model's reasons. A layer below ``config.num_dense_blocks`` is dense
    (``ErgoDecoderLayer`` builds an ``ErgoMLP`` there)."""
    if layer.layer_id < config.num_dense_blocks:
        return [NOT_MOE]
    moe = layer.feed_forward
    reasons = []
    if moe.routed.up_proj.dtype != torch.uint8:
        reasons.append(NOT_MXFP4)
    if moe.joint_group is None:
        reasons.append(NO_JOINT)
    return reasons


def front_tensors(model: torch.nn.Module, index: int) -> dict[str, object] | None:
    """Layer ``index + 1``'s attention front that layer ``index``'s launch
    folds (``prepare_ergo_layer``'s ``next_front`` role), when that layer
    launches too; None before the last layer, a boundary layer that keeps
    its regular front."""
    if index + 1 >= len(model.layers) - 1:
        return None
    attention = model.layers[index + 1].attention
    rotary = attention.attn.rotary_emb
    return {
        "qkv": attention.wqkv.weight,
        "q_norm": attention.q_norm.weight,
        "k_norm": attention.k_norm.weight,
        "cos_sin": None if rotary is None else rotary.cos_sin_cache,
        "neox": rotary is not None and rotary.is_neox_style,
    }


def front_attention(
    model: torch.nn.Module, fused: dict[int, object]
) -> dict[int, torch.nn.Module]:
    """The next layer's ``PagedAttention`` of each launching layer packed
    with its front (``FusedDecodeLayer.front_rows``): a launch folds that
    front only while that attention reads BF16 queries."""
    return {
        index: model.layers[index + 1].attention.attn
        for index, layer in fused.items()
        if layer.front_rows
    }


def layer_tensors(
    model: torch.nn.Module, index: int, experts_in_launch: bool
) -> dict[str, object]:
    """The tensors that layer ``index``'s launch packs (``prepare_ergo_layer``
    roles), as this rank's regular modules hold them: no copies, and the
    routed experts' weights and scales in the order the regular path reads
    them (``expert_weight_layout``, ``expert_scale_layout``).
    ``experts_in_launch``: the launch runs the expert projections itself
    (:func:`experts_in_launch_switch`)."""
    layer = model.layers[index]
    moe = layer.feed_forward
    routed = moe.routed
    return {
        "o_proj": layer.attention.wo.weight,
        "post_attn_gain": layer.post_attention_norm.weight,
        "attn_branch": layer.post_attention_residual.branch_coefficient,
        "attn_stream": layer.post_attention_residual.stream_coefficient,
        "ffn_gain": layer.ffn_norm.weight,
        "router": routed.gate_kernel,
        "router_bias": routed.router_bias,
        "routed_scaling": float(routed.routed_scaling_factor),
        "up_proj": routed.up_proj,
        "up_proj_scale": routed.up_proj_scale,
        "down_proj": routed.down_proj,
        "down_proj_scale": routed.down_proj_scale,
        "expert_scale_layout": "rows" if routed.scale_tiles is None else "tiles",
        "expert_weight_layout": "blocks" if routed.weight_blocks else "rows",
        "experts_in_launch": experts_in_launch,
        "expert_output_norm": routed.expert_output_norm.scale,
        "expert_start": routed.expert_start,
        "shared_up": moe.shared.up.weight,
        "shared_down": moe.shared.down.weight,
        "shared_gain": moe.shared_norm.weight,
        "post_ffn_gain": layer.post_ffn_norm.weight,
        "ffn_branch": layer.post_ffn_residual.branch_coefficient,
        "ffn_stream": layer.post_ffn_residual.stream_coefficient,
        "next_front": front_tensors(model, index),
    }


def owned_columns(rank: int) -> slice:
    """The hidden columns that TP rank ``rank`` owns."""
    owned = KERNEL_SHAPES["hidden_size"] // WORLD
    return slice(owned * rank, owned * (rank + 1))


def prepare_layer(
    model: torch.nn.Module, index: int, max_rows: int, experts_in_launch: bool
):
    """Layer ``index``'s packed launch for up to ``max_rows`` rows, or why it
    has none. ``experts_in_launch``: as :func:`layer_tensors`."""
    if index in (0, len(model.layers) - 1):
        return [BOUNDARY_LAYER]
    reasons = model_reasons(model.config, model.mapping) + layer_reasons(
        model.config, model.layers[index]
    )
    if reasons:
        return reasons
    from tokenspeed_kernel.ops.model.ergo.monokernel import prepare_ergo_layer

    fused = prepare_ergo_layer(
        max_rows,
        layer_tensors(model, index, experts_in_launch),
        WORLD,
        model.mapping.attn.tp_rank,
    )
    return [NO_KERNEL] if fused is None else fused


@dataclass(frozen=True)
class RowGate:
    """The decode steps a launch serves: at most ``requests`` requests and
    ``rows`` token rows in all."""

    requests: int
    rows: int


def takes_monokernels(rows: int, ctx: ForwardContext, gate: RowGate) -> bool:
    """Whether a forward of ``rows`` token rows launches: a decode step of 1
    to ``gate.requests`` requests of equal rows (one token each, or a DSpark
    verify), at most ``CHAIN_ROWS`` rows a request and ``gate.rows`` in all
    (the serving row gate, at most ``MAX_REQUESTS`` and ``MAX_ROWS``). A decode
    step gives every request the same rows, so ``rows / ctx.bs`` is each
    request's chain."""
    return (
        ctx.forward_mode.is_decode()
        and 1 <= ctx.bs <= gate.requests
        and 1 <= rows <= gate.rows
        and rows % ctx.bs == 0
        and rows // ctx.bs <= CHAIN_ROWS
    )


def experts_in_launch_switch() -> bool:
    """Whether each layer's half runs as one launch with the routed
    experts' projections in it (``--decode-monokernel-experts-in-launch``;
    the weights then load in the MFMA-block order) instead of the split's two
    launches around two projection launches."""
    from tokenspeed.runtime.utils.env import global_server_args_dict

    return bool(global_server_args_dict["decode_monokernel_experts_in_launch"])


def row_gate() -> RowGate:
    """The steps a launch takes: up to ``MAX_REQUESTS`` requests and
    ``--decode-monokernel-max-rows`` rows, or round 5's ``DEFAULT_REQUESTS``
    and ``DEFAULT_ROWS`` without the flag."""
    from tokenspeed.runtime.utils.env import global_server_args_dict

    rows = global_server_args_dict["decode_monokernel_max_rows"]
    if rows is None:
        return RowGate(DEFAULT_REQUESTS, DEFAULT_ROWS)
    if not 1 <= rows <= MAX_ROWS:
        raise ValueError(
            f"--decode-monokernel-max-rows {rows}: Ergo's monokernels take 1-{MAX_ROWS} rows"
        )
    return RowGate(MAX_REQUESTS, rows)


def whole_rows_layers(fused: dict[int, object], taps) -> frozenset:
    """The launching layers whose launch returns the whole residual rows:
    the last launch before a regular layer, and a launch whose leaving
    residual a draft taps (capture id ``i + 1`` is the residual leaving layer
    ``i``, as ``ErgoModel.forward`` numbers it)."""
    tapped = set(taps)
    return frozenset(i for i in fused if i + 1 not in fused or i + 1 in tapped)


class ErgoMonokernelState(MonokernelState):
    """The state that all of a backbone's launches share: the mailbox
    scratch on the Iris symmetric heap of the TP8 group, its heap bases, the
    step counter (:class:`MonokernelState`), and which launches return whole
    residual rows.

    Args:
        fused: Packed launches by layer index.
        max_rows: The most rows a launch serves (the packing's row gate).
        whole_rows: Layers whose launch returns whole residual rows
            (:func:`whole_rows_layers`).
        front_attention: The next layer's attention of each layer packed
            with its front (:func:`front_attention`).
        kv_write: A folding launch also writes the next layer's K/V into its
            cache (``--ergo-monokernel-kv-write``); otherwise that layer's
            ``store_prepared`` does.
        group, cpu_group: The TP8 device process group and its CPU twin.
        rank: This process's rank in ``group``.
    """

    def __init__(
        self,
        fused: dict[int, object],
        max_rows: int,
        whole_rows: frozenset,
        front_attention: dict[int, torch.nn.Module],
        kv_write: bool,
        tp_group,
        group: dist.ProcessGroup,
        cpu_group: dist.ProcessGroup,
        rank: int,
    ) -> None:
        from tokenspeed_kernel.ops.communication.iris import iris_symmetric_heap
        from tokenspeed_kernel.ops.model.ergo.monokernel import ergo_layer_buffers

        from tokenspeed.runtime.utils.env import global_server_args_dict
        from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
            TorchMemorySaverAdapter,
        )

        device = torch.device(f"cuda:{torch.cuda.current_device()}")
        context, iris_group = iris_symmetric_heap(group, rank, device)
        # Nothing clears the scratch: the launch tags make old pairs stale.
        super().__init__(context.zeros(self.scratch_shape(fused), dtype=torch.int64))
        # The launches' hand-off buffers persist across steps, so they live
        # in the saver's CPU-backed region, not in the ordinary allocator.
        saver = TorchMemorySaverAdapter.create(
            enable=global_server_args_dict["enable_memory_saver"],
            device=global_server_args_dict["device"],
        )
        with saver.named_region("workspace"):
            self.buffers = ergo_layer_buffers(
                next(iter(fused.values())), max_rows, device
            )
            # The next layer's q, k and v that a launch folding its front
            # writes (one set: each layer reads them before its own launch
            # writes the next layer's). The query's bytes hold it in the
            # dtype that layer's attention reads (front_query).
            self.front_q_bytes = torch.empty(
                max_rows * Q_WIDTH * torch.bfloat16.itemsize,
                dtype=torch.uint8,
                device=device,
            )
            self.front_k = torch.empty(
                max_rows, HEAD_DIM, dtype=torch.bfloat16, device=device
            )
            self.front_v = torch.empty(
                max_rows, HEAD_DIM, dtype=torch.bfloat16, device=device
            )
        self.fused = fused
        self.whole_rows = whole_rows
        self.front_attention = front_attention
        self.kv_write = kv_write
        # The TP8 group (Mapping's rank tuple) that gathers whole rows, and
        # the CPU group where ranks meet after compiling a launch.
        self.tp_group = tp_group
        self.cpu_group = cpu_group
        self.rank = rank
        self.bases = iris_group.bases.to(device)
        iris_group.finish_prepare()
        # The launch binaries every rank has compiled: (layer, rows, chain,
        # whether the launch folds the next layer's front).
        self.compiled: set[tuple[int, int, int, bool]] = set()
        # The owned residual columns that the last launch wrote, while the
        # next layer launches too. start_step resets it.
        self.owned: torch.Tensor | None = None
        # The query the last launch folded for the next layer (None when it
        # folded nothing), whether that launch also wrote the layer's K/V
        # into its cache. start_step resets them.
        self.front_query: torch.Tensor | None = None
        self.front_wrote_kv = False

    def start_step(self) -> None:
        super().start_step()
        self.owned = None
        self.front_query = None
        self.front_wrote_kv = False

    def front(
        self,
        positions: torch.Tensor,
        rows: int,
        query_dtype: torch.dtype,
        cache: HeadKVCache | None,
    ):
        """Where a launch of ``rows`` rows folds the next layer's front: the
        query in ``query_dtype`` (BF16, or the FP8 query an FP8 cache's
        decode reads) in the leading bytes of ``front_q_bytes``; ``cache``:
        the next layer's write target the launch also fills
        (``PagedAttention.write_target``), or None."""
        from tokenspeed_kernel.ops.model.ergo.monokernel import ErgoFront

        size = rows * Q_WIDTH * query_dtype.itemsize
        if size > self.front_q_bytes.numel():
            raise ValueError(f"{rows} rows of an {query_dtype} query")
        return ErgoFront(
            positions=positions[:rows],
            q=self.front_q_bytes[:size].view(query_dtype).view(rows, Q_WIDTH),
            k=self.front_k[:rows],
            v=self.front_v[:rows],
            cache=cache,
        )

    @staticmethod
    def scratch_shape(fused: dict[int, object]) -> tuple[int]:
        """One layer's launch at a time uses the scratch: the largest."""
        return (max(layer.scratch_pairs for layer in fused.values()),)

    @staticmethod
    def heap_bytes(fused: dict[int, object]) -> int:
        """The Iris heap bytes the state allocates."""
        return ErgoMonokernelState.scratch_shape(fused)[0] * 8

    def returns_whole_rows(self, index: int) -> bool:
        return index in self.whole_rows


class ErgoMonokernelLayer(MonokernelLayer):
    """The launch of an Ergo decoder layer's post-attention half (put it
    before ``ErgoDecoderLayer`` in the bases)."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # This layer's packed launch, set after loading by
        # enable_decode_monokernels. None for a boundary layer.
        self.fused: object | None = None
        # This rank's owned slice of the next layer's input norm gain (a view
        # of the weight, so live weight updates reach it), set with fused.
        self.next_gain: torch.Tensor | None = None
        # The serving row gate the layer was packed for (row_gate), set with
        # fused.
        self.gate: RowGate | None = None

    def launch_chain(self, rows: int, ctx: ForwardContext) -> int | None:
        if self.fused is None or not takes_monokernels(rows, ctx, self.gate):
            return None
        return rows // ctx.bs

    def _decode(
        self,
        chain: int,
        *,
        hidden_states: torch.Tensor,
        residual: torch.Tensor,
        positions: torch.Tensor,
        ctx: ForwardContext,
        next_norm: torch.nn.Module,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The attention core with the regular code, then the post-attention
        half as one launch. ``next_norm`` is the next layer's input norm,
        whose owned slice the launch applies (``next_gain``)."""
        from tokenspeed_kernel.ops.model.ergo.monokernel import (
            ergo_layer_compile,
            ergo_layer_decode,
        )

        from tokenspeed.runtime.distributed.comm_ops import all_gather

        state = self.monokernel_state
        rows = hidden_states.shape[0]
        if state.front_wrote_kv:
            # The last launch computed this layer's q, k and v (the QKV
            # projection, norm and RoPE, bit for bit the regular front's)
            # and wrote k and v into this layer's cache: attend (a decode
            # takes only the query; the backend reads K/V from the cache).
            z = self.attention.attn.attend(state.front_query, None, None, ctx).reshape(
                rows, self.attention.q_size
            )
        elif state.front_query is not None:
            # The last launch computed this layer's q, k and v: write them to
            # the cache and attend.
            prepared = self.attention.attn.store_prepared(
                state.front_query, state.front_k[:rows], state.front_v[:rows], ctx
            )
            z = self.attention.attn.attend(
                prepared.q, prepared.k, prepared.v, ctx
            ).reshape(rows, self.attention.q_size)
        else:
            z = self.attention.core(hidden_states, positions, ctx)
        # Fold the next layer's front where this launch reproduces its bits:
        # at the fold rows, for the query and cache dtypes front_folds takes.
        front = None
        if rows in self.fused.front_rows:
            following = state.front_attention[self.layer_id]
            query_dtype = ctx.attn_backend.query_dtype(
                following, ctx.forward_mode, torch.bfloat16
            )
            target = following.write_target(rows, ctx) if state.kv_write else None
            if front_folds(query_dtype, target):
                front = state.front(positions, rows, query_dtype, target)
        fold = front is not None
        h = (
            residual[:, owned_columns(state.rank)].contiguous()
            if state.owned is None
            else state.owned
        )
        h_out = torch.empty_like(h)
        a_out = torch.empty_like(hidden_states)
        operands = dict(
            z=z,
            h=h,
            h_out=h_out,
            a_out=a_out,
            next_gain=self.next_gain,
            scratch=state.scratch,
            step=state.step,
            bases=state.bases,
            layer_index=self.layer_id,
            chain=chain,
            buffers=state.buffers,
            front=front,
        )
        key = (self.layer_id, rows, chain, fold)
        if key not in state.compiled:
            # A launch traps when its peers' values do not come within about a
            # minute, and a first launch compiles for longer on some ranks than
            # on others: every rank compiles, then the ranks meet.
            ergo_layer_compile(self.fused, **operands)
            dist.barrier(group=state.cpu_group)
            if fold and not any(k[1] == rows and k[3] for k in state.compiled):
                logger.info(
                    f"Ergo decode monokernels (rank {state.rank}): {rows}-row "
                    "launches fold the next layer's attention front"
                )
            state.compiled.add(key)
        ergo_layer_decode(self.fused, **operands)
        state.front_query = None if front is None else front.q
        state.front_wrote_kv = fold and state.kv_write
        if state.returns_whole_rows(self.layer_id):
            state.owned = None
            return all_gather(h_out, state.tp_group, dim=-1), a_out
        state.owned = h_out
        return residual, a_out


def enable_decode_monokernels(model: torch.nn.Module) -> None:
    """Pack every launching layer of ``model`` (an ``ErgoModel``), or fail
    startup naming each layer that cannot launch, with its reasons."""
    unserved: dict[int, list[str]] = {}
    last = len(model.layers) - 1
    gate = row_gate()
    in_launch = experts_in_launch_switch()
    for index, layer in enumerate(model.layers):
        if index in (0, last):
            layer.fused = None  # a boundary layer keeps the regular code
            continue
        packed = prepare_layer(model, index, gate.rows, in_launch)
        if isinstance(packed, list):
            unserved[index] = packed
        else:
            layer.fused = packed
            layer.gate = gate
            layer.next_gain = model.layers[index + 1].attention_norm.weight[
                owned_columns(model.mapping.attn.tp_rank)
            ]
    if unserved:
        raise ValueError(unserved_error("Ergo", unserved))
    reserve_monokernel_heap(model)


def launching_layers(model: torch.nn.Module) -> dict[int, object]:
    return {i: layer.fused for i, layer in enumerate(model.layers) if layer.fused}


def reserve_monokernel_heap(model: torch.nn.Module) -> None:
    """Reserve what :class:`ErgoMonokernelState` allocates on the Iris heap,
    before the heap exists. :func:`enable_decode_monokernels` calls it."""
    fused = launching_layers(model)
    if not fused:
        return
    from tokenspeed_kernel.ops.communication.iris import reserve_iris_heap

    reserve_iris_heap("ergo_monokernel", ErgoMonokernelState.heap_bytes(fused))


def prepare_monokernel_state(
    model: torch.nn.Module,
    group: dist.ProcessGroup,
    cpu_group: dist.ProcessGroup,
    rank: int,
) -> None:
    """Give ``model``'s launching layers and the model one
    :class:`ErgoMonokernelState` on the Iris heap of ``group`` (the TP8
    device process group; ``cpu_group`` its CPU twin, ``rank`` this
    process's rank in it). Call once, after the Iris collectives are
    prepared and before graph capture."""
    from tokenspeed.runtime.utils.env import global_server_args_dict

    if model.monokernel_state is not None:
        return
    fused = launching_layers(model)
    whole_rows = whole_rows_layers(fused, model.layers_to_capture)
    state = ErgoMonokernelState(
        fused,
        max(model.layers[index].gate.rows for index in fused),
        whole_rows,
        front_attention(model, fused),
        global_server_args_dict["ergo_monokernel_kv_write"],
        model.mapping.attn.tp_group,
        group,
        cpu_group,
        rank,
    )
    for index in fused:
        model.layers[index].monokernel_state = state
    model.monokernel_state = state
    folding = sorted(i for i, layer in fused.items() if layer.front_rows)
    rows = sorted(set().union(*(fused[i].front_rows for i in folding)))
    logger.info(
        f"Ergo decode monokernels: {len(fused)} launching layers; "
        + (
            f"layers {folding[0]}-{folding[-1]} fold the next layer's attention "
            f"front at {rows[0]}-{rows[-1]} rows"
            + (
                " while attention reads BF16 queries, or FP8 ones over a unit-scale "
                "FP8 cache, and write its K/V into its cache"
                if state.kv_write
                else " while attention reads BF16 queries (its store_prepared writes "
                "the K/V)"
            )
            if folding
            else "none folds the next layer's attention front"
        )
        + (
            "; each layer's half runs as one launch, the routed experts in it"
            if experts_in_launch_switch()
            else "; the routed experts run as two launches between a layer's two"
        )
    )


__all__ = [
    "MAX_ROWS",
    "RowGate",
    "ErgoMonokernelLayer",
    "ErgoMonokernelState",
    "enable_decode_monokernels",
    "experts_in_launch_switch",
    "front_attention",
    "front_tensors",
    "layer_reasons",
    "layer_tensors",
    "model_reasons",
    "owned_columns",
    "prepare_layer",
    "prepare_monokernel_state",
    "reserve_monokernel_heap",
    "row_gate",
    "takes_monokernels",
    "whole_rows_layers",
]
