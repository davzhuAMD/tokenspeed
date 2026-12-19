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

"""Ergo's decode monokernel: the post-attention half of each MoE layer.

Each launch runs on every rank of the TP8 group at once (routed experts
EP8), and the ranks exchange values through the Iris symmetric heap. See
``docs/design/monokernel.md`` for the design and ``README.md`` in this
package for the ops.

The runtime packs each layer once after weight loading
(:func:`prepare_ergo_layer`), allocates the hand-off buffers that every
layer's launches reuse once (:func:`ergo_layer_buffers`), compiles each
launch shape on every rank before any rank launches
(:func:`ergo_layer_compile`), and then runs it per step
(:func:`ergo_layer_decode`). The prepare function returns None when the
platform has no monokernel for the layer.

A layer packed with the next layer's attention front (``next_front``) can
end its launch with that layer's q, k and v (:class:`ErgoFront`): the next
layer then writes them to its cache with ``store_prepared`` and runs its
attention, instead of its QKV projection and prologue. Given that layer's
cache target (``ErgoFront.cache``), the launch also writes the key and value
rows into its cache, and the next layer attends without ``store_prepared``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from tokenspeed_kernel.ops.attention.prologue.types import HeadKVCache
from tokenspeed_kernel.selection import NoKernelFoundError, select_kernel
from tokenspeed_kernel.signature import dense_tensor_format, format_signature

__all__ = [
    "ErgoFront",
    "FusedDecodeLayer",
    "ergo_layer_buffers",
    "ergo_layer_compile",
    "ergo_layer_decode",
    "prepare_ergo_layer",
]


@dataclass(frozen=True)
class FusedDecodeLayer:
    """A decoder layer's post-attention half packed for its monokernel.

    Attributes:
        decode: The selected kernel; :func:`ergo_layer_decode` and
            :func:`ergo_layer_compile` call it.
        allocate_buffers: The selected kernel's hand-off buffer allocator;
            :func:`ergo_layer_buffers` calls it.
        weights: The kernel's packed weights (opaque to the caller).
        scratch_pairs: int64 mailbox pairs the kernel needs for any row count
            up to the packing's ``max_rows``. One scratch buffer serves every
            layer of a step.
        front_rows: The row counts at which :func:`ergo_layer_decode` can end
            with the next layer's attention front (:class:`ErgoFront`): those
            whose regular QKV projection the launch reproduces bit for bit;
            empty when the layer was packed without ``next_front``.
    """

    decode: Any
    allocate_buffers: Any
    weights: Any
    scratch_pairs: int
    front_rows: frozenset[int]


@dataclass(frozen=True)
class ErgoFront:
    """Where a launch that folds the next layer's attention front puts its
    inputs, as that layer's ``PagedAttention.store_prepared`` takes them.

    Attributes:
        positions: The rows' positions ``[rows]`` (int32 or int64).
        q: ``[rows, 1024]``: the rank's query heads, normalized and
            rotated as the next layer's prologue does, in the dtype its
            attention reads: BF16, or FP8 (E4M3) with an FP8 ``cache``.
        k: BF16 ``[rows, 128]``: its key head, the same way.
        v: BF16 ``[rows, 128]``: its value head.
        cache: The next layer's cache target for these rows
            (``PagedAttention.write_target``: native BF16 or unit-scale FP8
            ``[slots, 1, 128]`` or ``[pages, page_size, 1, 128]`` caches of
            this rank's KV head, one slot a row), which the launch also
            writes k and v into, converted as the prologue's store converts
            them; or None when the next layer's ``store_prepared`` writes
            them.
    """

    positions: torch.Tensor
    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    cache: HeadKVCache | None


def _select(mode: str, max_rows: int, world: int, solution: str | None):
    # One forced solution selects both the prepare and the decode op, each
    # among that solution's kernels of its own mode.
    signature = format_signature(h=dense_tensor_format(torch.bfloat16))
    return select_kernel(
        "monokernel",
        mode,
        signature,
        traits={"rows": max_rows, "world": world},
        solution=solution,
    )


def prepare_ergo_layer(
    max_rows: int,
    tensors: dict[str, Any],
    world: int,
    rank: int,
    solution: str | None = None,
) -> FusedDecodeLayer | None:
    """Pack one rank's Ergo MoE layer (its post-attention half) for its
    monokernel.

    Args:
        max_rows: The most token rows a launch will serve (up to 56 on
            gfx950): requests of 1 row (decode) or ``k + 1`` (a speculative
            verify of ``k`` draft tokens) each. The scratch is sized for it.
        tensors: The rank's tensors by role, as the regular modules hold them
            (no copies): ``o_proj``, ``post_attn_gain``, ``attn_branch``,
            ``attn_stream``, ``ffn_gain``, ``router``, ``router_bias``,
            ``routed_scaling``, the routed experts' ``up_proj``,
            ``up_proj_scale``, ``down_proj``, ``down_proj_scale``,
            ``expert_output_norm`` and ``expert_start`` (EP8: the rank's 32
            experts, MXFP4 in ``expert_weight_layout`` order: ``"rows"``,
            the checkpoint's, or ``"blocks"`` as
            ``relu2_moe_routes_weight_blocks`` reads them; the scales in
            ``expert_scale_layout`` order: ``"rows"`` as ``relu2_moe_routes``
            reads them, ``"tiles"`` as ``relu2_moe_routes_tiled_scales``
            does), ``shared_up``, ``shared_down``, ``shared_gain``,
            ``post_ffn_gain``, ``ffn_branch`` and ``ffn_stream``;
            ``experts_in_launch``: whether the launch runs the routed
            experts' projections itself rather than as separate launches
            (``--decode-monokernel-experts-in-launch``; needs ``"blocks"``
            weights and ``"tiles"`` scales; the same bits); and
            ``next_front``: the next layer's attention front when its launch
            may fold it (a dict of ``qkv`` BF16 ``[1280, 8192]``, the rank's
            ``wqkv`` shard; the per-head norm gains ``q_norm`` and ``k_norm``;
            ``cos_sin``, its FP32 RoPE table, or None without RoPE; ``neox``),
            else None.
        world: Ranks of the tensor-parallel group.
        rank: This rank in it.
        solution: Optional registered solution (such as ``"gluon"``) to
            force; its kernels must serve ``max_rows`` and ``world`` here,
            else this raises ``NoKernelFoundError``.

    Returns:
        The packed layer, or None when no monokernel serves ``max_rows`` and
        ``world`` here.

    Raises:
        ValueError: A tensor is not the kernel's shape, dtype or layout.
    """
    try:
        prepare = _select("ergo_layer_prepare", max_rows, world, solution)
        allocate_buffers = _select("ergo_layer_buffers", max_rows, world, solution)
        decode = _select("ergo_layer_decode", max_rows, world, solution)
    except NoKernelFoundError:
        if solution is not None:
            raise
        return None
    weights, scratch_pairs, front_rows = prepare(
        tensors=tensors, max_rows=max_rows, rank=rank
    )
    return FusedDecodeLayer(
        decode=decode,
        allocate_buffers=allocate_buffers,
        weights=weights,
        scratch_pairs=scratch_pairs,
        front_rows=front_rows,
    )


def ergo_layer_buffers(
    layer: FusedDecodeLayer, max_rows: int, device: torch.device
) -> Any:
    """Allocate the buffers that a launch hands on between its kernels (the
    FFN input, the top-8, the routes), for launches of up to ``max_rows``
    rows on ``device``. Launches run one layer after another, so one set
    serves every layer packed alike. They persist across steps: allocate
    them once, where persistent runtime buffers belong (serving: the memory
    saver's named region), and pass them to every :func:`ergo_layer_decode`
    and :func:`ergo_layer_compile`.

    Args:
        layer: Any layer from :func:`prepare_ergo_layer`.
        max_rows: The most rows a launch serves: at most the packing's.
        device: The rank's device.

    Returns:
        The buffers (opaque to the caller).
    """
    return layer.allocate_buffers(max_rows=max_rows, device=device)


def ergo_layer_decode(
    layer: FusedDecodeLayer,
    *,
    z: torch.Tensor,
    h: torch.Tensor,
    h_out: torch.Tensor,
    a_out: torch.Tensor,
    next_gain: torch.Tensor,
    scratch: torch.Tensor,
    step: torch.Tensor,
    bases: torch.Tensor,
    layer_index: int,
    chain: int,
    buffers: Any,
    front: ErgoFront | None,
) -> None:
    """The post-attention half of one decode step of a packed layer for the
    rows of one or more requests (a decode row each, or a speculative
    verify's consecutive tokens), on every rank of the TP8 group at once (the
    launches exchange values). It runs as two launches around the regular
    path's EP8 experts kernels, which outpace the in-launch expert stages:
    the front launch (o_proj, the attention boundary, the router and top-8,
    the shared expert), the experts, then the back launch (the FFN
    boundary).

    Args:
        layer: From :func:`prepare_ergo_layer`.
        z: BF16 ``[rows, 1024]``: the rank's attention output (its 8 heads),
            the input of its o_proj slice.
        h: FP32 ``[rows, 1024]``: the rank's owned residual columns
            (``1024 rank ..``) before the layer.
        h_out: FP32 ``[rows, 1024]``: the owned residual columns after the
            layer. It aliases no input.
        a_out: BF16 ``[rows, 8192]``: the next layer's input, the residual
            after the layer normed with ``next_gain``, whole rows on every
            rank.
        next_gain: FP32 ``[1024]``: the owned columns of the next layer's
            input-norm gain.
        scratch: int64 mailbox scratch of at least ``layer.scratch_pairs``,
            on the Iris symmetric heap (the same offset on every rank).
        step: int32 ``[1]`` counter that changes once per forward (CUDA graph
            safe: the kernel reads it on device).
        bases: int64 ``[8]`` Iris heap bases of the group's ranks.
        layer_index: Decoder layer index, below 64. The launches of one
            forward alternate its parity, across forwards too.
        chain: Tokens a request: 1 for decode, ``k + 1`` for a verify of
            ``k`` draft tokens. The rows are whole requests.
        buffers: From :func:`ergo_layer_buffers`, for at least ``rows``
            rows.
        front: End the launch with the next layer's attention front into
            these outputs (``rows`` must be in ``layer.front_rows``), instead
            of writing ``a_out``; or None to write ``a_out``.
    """
    if front is not None and z.shape[0] not in layer.front_rows:
        raise ValueError(
            f"{z.shape[0]} rows: this layer folds the next front only at "
            f"{sorted(layer.front_rows)}"
        )
    layer.decode(
        weights=layer.weights,
        z=z,
        h=h,
        h_out=h_out,
        a_out=a_out,
        next_gain=next_gain,
        scratch=scratch,
        step=step,
        bases=bases,
        layer_index=layer_index,
        chain=chain,
        buffers=buffers,
        front=front,
        compile_only=False,
    )


def ergo_layer_compile(
    layer: FusedDecodeLayer,
    *,
    z: torch.Tensor,
    h: torch.Tensor,
    h_out: torch.Tensor,
    a_out: torch.Tensor,
    next_gain: torch.Tensor,
    scratch: torch.Tensor,
    step: torch.Tensor,
    bases: torch.Tensor,
    layer_index: int,
    chain: int,
    buffers: Any,
    front: ErgoFront | None,
) -> None:
    """Compile :func:`ergo_layer_decode`'s launch for these operands without
    launching it. A rank's launch polls its peers for about a minute before
    it traps, so every rank compiles each launch shape before any rank
    launches it. The arguments are :func:`ergo_layer_decode`'s."""
    layer.decode(
        weights=layer.weights,
        z=z,
        h=h,
        h_out=h_out,
        a_out=a_out,
        next_gain=next_gain,
        scratch=scratch,
        step=step,
        bases=bases,
        layer_index=layer_index,
        chain=chain,
        buffers=buffers,
        front=front,
        compile_only=True,
    )


# Register the backends (side-effect imports).
import tokenspeed_kernel.ops.model.ergo.monokernel.gluon  # noqa: E402,F401
