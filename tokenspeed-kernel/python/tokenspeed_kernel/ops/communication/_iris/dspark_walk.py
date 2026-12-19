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

"""DSpark's greedy proposal walk, every round in one launch.

The walk proposes block positions 1..ROUNDS one after another: position k
takes the first maximum over the vocabulary of the hoisted base logits of
position k-1 plus the Markov bias of the token proposed at k-1. The
vocabulary is sharded over the group. Unfused, each round is one launch that
packs each row's shard winner into an int64 word (``_dspark_walk_round`` in
the runtime's drafter) and one cross-rank MAX of those words.

Here every round runs inside one persistent launch:

* Each program computes the round's words for its vocabulary tiles with the
  unfused round's code (the same BF16 Markov GEMM tile, BF16 sum and word
  packing, so the same bits) and folds them into the rank's word with a
  device-scope atomic MAX.
* The last program to arrive at a round puts the rank's words into every
  rank's mailbox for that round, tagged with the launch and the round in the
  word's unused top bits (bits 48-62; the packed word fills bits 0-47).
* Every program polls its rank's mailbox until all ranks' words of this
  round carry this round's tag, takes their MAX, decodes the winner and goes
  on to the next round; program 0 writes the winner into the block. Where
  several waves load copies of the same mailbox words, a copy still stale
  when the wait ends is reloaded first: Triton's reductions keep only one
  copy of each value.

All programs are resident (at most one per compute unit), so a poll waits
only on programs that reach the round without waiting. A round's mailbox is
reused by the next launch only after every rank has passed that round of the
next launch, which needs every rank's words of the previous round: a rank is
never a round ahead of a peer that still reads the slot. Tags tell launches
apart, so nothing clears the mailboxes.
"""

from __future__ import annotations

import torch
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.ops.communication._iris import IrisGroup, allocation_bytes
from tokenspeed_kernel.platform import current_platform

__all__ = ["IrisDSparkWalk"]

# The packed word: key in bits 32-47, inverted token id in bits 0-31. Tags
# take bits 48-62, so a tagged word stays positive.
_TAG_SHIFT = tl.constexpr(48)
_TAG_BITS = tl.constexpr(0x7FFF)


@triton.jit
def _dspark_walk_tile_words(
    base_ptr,
    latent_table_ptr,
    bias_weight_ptr,
    previous,
    row,
    row_ok,
    tile,
    num_org,
    base_row_stride,
    vocab_start,
    RANK: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK_V: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Each row's largest packed word over one vocabulary tile: the unfused
    round kernel's body (``_dspark_walk_round_kernel``), line for line."""
    low_bits = tl.full([], 0xFFFFFFFF, tl.int64)
    vocab = tile * BLOCK_V + tl.arange(0, BLOCK_V)
    vocab_ok = vocab < num_org
    acc = tl.zeros([ROWS, BLOCK_V], dtype=tl.float32)
    for k0 in range(0, RANK, BLOCK_K):
        k = k0 + tl.arange(0, BLOCK_K)
        latent = tl.load(
            latent_table_ptr + previous[:, None] * RANK + k[None, :],
            mask=row_ok[:, None],
            other=0.0,
        )
        weight = tl.load(
            bias_weight_ptr + vocab[:, None].to(tl.int64) * RANK + k[None, :],
            mask=vocab_ok[:, None],
            other=0.0,
        )
        acc = tl.dot(latent, tl.trans(weight), acc)
    # Rounded as the reference rounds: the bias GEMM's output, then the sum.
    bias = acc.to(tl.bfloat16).to(tl.float32)
    valid = row_ok[:, None] & vocab_ok[None, :]
    base = tl.load(
        base_ptr + row[:, None] * base_row_stride + vocab[None, :],
        mask=valid,
        other=0.0,
    )
    logit = (base.to(tl.float32) + bias).to(tl.bfloat16)
    # BF16 bits mapped to an order-preserving unsigned key.
    bits = logit.to(tl.int16, bitcast=True).to(tl.int32) & 0xFFFF
    key = tl.where(bits >= 0x8000, 0xFFFF - bits, bits + 0x8000)
    word = (key.to(tl.int64) << 32) | (low_bits - (vocab_start + vocab).to(tl.int64))
    word = tl.where(valid, word, 0)
    return tl.max(word, axis=1)


# As the unfused round: the batch's row count and the shard's offset stay
# runtime values; strides and sizes specialize on their divisibility only.
@triton.jit(do_not_specialize=["rows", "vocab_start"])
def iris_dspark_walk(
    base_ptr,
    latent_table_ptr,
    bias_weight_ptr,
    tokens_ptr,
    words_ptr,
    counters_ptr,
    mailbox_ptr,
    heap_bases,
    rows,
    num_org,
    base_round_stride,
    base_row_stride,
    vocab_start,
    markov_vocab,
    tokens_stride,
    GROUP_RANK: tl.constexpr,
    WORLD_SIZE: tl.constexpr,
    ROUNDS: tl.constexpr,
    RANK: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK_V: tl.constexpr,
    BLOCK_K: tl.constexpr,
    MAX_ROWS: tl.constexpr,
):
    """Fill ``tokens[:, 1:ROUNDS + 1]`` from the anchor in column 0.

    Args:
        base_ptr: BF16 hoisted base logits of this rank's vocabulary shard,
            ``[ROUNDS, rows, num_org]`` with the given round and row strides
            and unit column stride; round k reads index k - 1.
        latent_table_ptr: BF16 ``[markov_vocab, RANK]`` Markov embedding.
        bias_weight_ptr: BF16 ``[num_org, RANK]``: this shard's rows of the
            Markov output projection.
        tokens_ptr: int32 ``[rows, tokens_stride]`` block; column 0 holds the
            anchor, columns 1..ROUNDS receive the walk.
        words_ptr: int64 ``[ROUNDS, MAX_ROWS]``, zero between launches: the
            rank's words of each round.
        counters_ptr: int32 ``[ROUNDS + 1]``: arrivals at each round (zero
            between launches), then the launches finished on this rank.
        mailbox_ptr: int64 ``[ROUNDS, WORLD_SIZE, MAX_ROWS]`` on the
            symmetric heap: every rank's tagged words of each round.
        heap_bases: int64 heap base of every group rank.
        rows: Rows of the block, at most ``ROWS``.
        num_org: Vocabulary entries of this rank's shard.
        vocab_start: Global id of the shard's first entry.
        markov_vocab: Rows of the Markov embedding (anchors clamp into it).
        GROUP_RANK, WORLD_SIZE: This rank and the group size.
        ROUNDS: Positions proposed.
        RANK: The Markov rank (columns of the embedding).
        ROWS, BLOCK_V, BLOCK_K: The unfused round's tile (rows a tile is the
            power of two the unfused walk picks), so its GEMM has the same bits.
        MAX_ROWS: Rows a mailbox slot holds.
    """
    program = tl.program_id(0)
    programs = tl.num_programs(0)
    row = tl.arange(0, ROWS).to(tl.int64)
    row_ok = row < rows
    low_bits = tl.full([], 0xFFFFFFFF, tl.int64)
    tag_mask = tl.full([], _TAG_BITS, tl.int64) << _TAG_SHIFT
    # Advanced by the previous launch's last arrival at its last round (an
    # atomic from any XCD): read past every cache.
    launch = tl.load(counters_ptr + ROUNDS, cache_modifier=".cv", volatile=True)
    previous = tl.load(tokens_ptr + row * tokens_stride, mask=row_ok, other=0)
    num_tiles = tl.cdiv(num_org, BLOCK_V)
    source = tl.arange(0, WORLD_SIZE)
    # Every rank's copy of this rank's mailbox, by the heaps' common offsets.
    heaps = tl.load(heap_bases + source)
    mailbox_offset = tl.cast(mailbox_ptr, tl.int64) - tl.load(heap_bases + GROUP_RANK)
    # A runtime loop: one copy of the round's code. (Unrolled, the polls of
    # later rounds compiled into control flow that left them before their
    # words arrived.)
    for k in range(1, ROUNDS + 1):
        tag = ((launch * (ROUNDS + 1) + k) & _TAG_BITS).to(tl.int64) << _TAG_SHIFT
        # The anchor is the target's last output (garbage in warmup), so the
        # embedding row must be clamped into the table.
        anchor = tl.minimum(tl.maximum(previous, 0), markov_vocab - 1).to(tl.int64)
        round_base = base_ptr + (k - 1).to(tl.int64) * base_round_stride
        best = tl.zeros([ROWS], dtype=tl.int64)
        for tile in range(program, num_tiles, programs):
            best = tl.maximum(
                best,
                _dspark_walk_tile_words(
                    round_base,
                    latent_table_ptr,
                    bias_weight_ptr,
                    anchor,
                    row,
                    row_ok,
                    tile,
                    num_org,
                    base_row_stride,
                    vocab_start,
                    RANK,
                    ROWS,
                    BLOCK_V,
                    BLOCK_K,
                ),
            )
        # The tag rides along: every program's word of the round has it.
        words = words_ptr + (k - 1) * MAX_ROWS + row
        tl.atomic_max(words, best | tag, mask=row_ok, sem="relaxed", scope="gpu")
        arrived = tl.atomic_add(counters_ptr + (k - 1), 1, sem="acq_rel", scope="gpu")
        if arrived == programs - 1:
            # Every program's MAX is in: take the rank's words (and leave the
            # slot zero for the next launch), then put them into every rank's
            # mailbox with one write-through store.
            mine = tl.atomic_xchg(
                words,
                tl.zeros([ROWS], dtype=tl.int64),
                mask=row_ok,
                sem="acq_rel",
                scope="gpu",
            )
            slot = ((k - 1) * WORLD_SIZE + GROUP_RANK) * MAX_ROWS * 8
            targets = heaps[:, None] + mailbox_offset + slot + row[None, :] * 8
            tl.store(
                tl.cast(targets, tl.pointer_type(tl.int64)),
                tl.broadcast_to(mine[None, :], (WORLD_SIZE, ROWS)),
                mask=row_ok[None, :],
                cache_modifier=".wt",
            )
            tl.atomic_xchg(counters_ptr + (k - 1), 0, sem="relaxed", scope="gpu")
            if k == ROUNDS:
                # Every program read the launch count when it started.
                tl.atomic_add(counters_ptr + ROUNDS, 1, sem="relaxed", scope="gpu")
        # Every rank's words of this round, all MAX_ROWS slots in bounds;
        # only the block's rows wait. Other GPUs' stores do not update the
        # local caches.
        boxes = (
            mailbox_ptr
            + ((k - 1) * WORLD_SIZE + source[:, None]) * MAX_ROWS
            + row[None, :]
        )
        seen = tl.load(boxes, cache_modifier=".cv", volatile=True)
        missing = row_ok[None, :] & ((seen & tag_mask) != tag)
        while tl.max(missing.to(tl.int32)) > 0:
            # Spinning loads can starve the stores they wait for.
            tl.inline_asm_elementwise(
                asm="s_sleep 1",
                constraints="=r",
                args=[],
                dtype=tl.int32,
                is_pure=False,
                pack=1,
            )
            seen = tl.load(boxes, cache_modifier=".cv", volatile=True)
            missing = row_ok[None, :] & ((seen & tag_mask) != tag)
        # With fewer mailbox words than threads (16-row tiles), waves hold
        # copies of the same words and load them at different times, but the
        # test above and the MAX below keep one copy of each word: the one
        # last written to shared memory. A wave whose copy is still stale
        # reloads it; the copy that ended the wait was loaded before the
        # test's barrier, so the reload sees that word.
        stale = row_ok[None, :] & ((seen & tag_mask) != tag)
        seen = tl.load(
            boxes, mask=stale, other=seen, cache_modifier=".cv", volatile=True
        )
        # Equal tags: the MAX orders by the packed words.
        winner = tl.max(tl.where(row_ok[None, :], seen, 0), axis=0)
        previous = (low_bits - (winner & low_bits)).to(tl.int32)
        if program == 0:
            tl.store(tokens_ptr + row * tokens_stride + k, previous, mask=row_ok)


class IrisDSparkWalk:
    """Own the mailboxes and counters of DSpark's walk in one launch.

    Collective: every rank of the group builds it in the same order, after the
    heap exists and before graph capture, and every rank runs the same walks
    in one stream order.
    """

    NUM_WARPS = 4
    BLOCK_V = 64
    BLOCK_K = 128
    MAX_ROWS = 64

    @staticmethod
    def supported(world_size: int) -> bool:
        """Whether the kernel serves a group of ``world_size`` ranks: a
        power of two up to 8, as the poll spans the group with one range."""
        return current_platform().is_cdna4 and world_size in (2, 4, 8)

    @staticmethod
    def heap_bytes(rounds: int, world_size: int) -> int:
        """Symmetric heap bytes the state allocates."""
        return (
            allocation_bytes((rounds, world_size, IrisDSparkWalk.MAX_ROWS), torch.int64)
            + allocation_bytes((rounds, IrisDSparkWalk.MAX_ROWS), torch.int64)
            + allocation_bytes((rounds + 1,), torch.int32)
        )

    @staticmethod
    def row_tile(rows: int) -> int:
        """Rows a tile, as the unfused walk picks them (``_dspark_walk``)."""
        return min(64, max(16, triton.next_power_of_2(rows)))

    def __init__(self, peers: IrisGroup, rounds: int):
        if not self.supported(peers.world_size) or rounds < 1:
            raise ValueError(
                f"unsupported Iris DSpark walk: world={peers.world_size}, "
                f"rounds={rounds}"
            )
        self.peers = peers
        self.rounds = rounds
        ctx = peers.ctx
        self.mailbox = ctx.zeros(
            (rounds, peers.world_size, self.MAX_ROWS), dtype=torch.int64
        )
        # The local words and counters live on the heap too, which the
        # communication lifecycle owns: no ordinary allocator segment.
        self.words = ctx.zeros((rounds, self.MAX_ROWS), dtype=torch.int64)
        self.counters = ctx.zeros((rounds + 1,), dtype=torch.int32)
        # Resident programs: at most one per compute unit.
        self.max_programs = torch.cuda.get_device_properties(
            peers.device
        ).multi_processor_count

    def serves(self, rows: int) -> bool:
        """Whether a block of ``rows`` rows fits one row tile."""
        return 0 < rows <= self.MAX_ROWS

    def run(
        self,
        base_logits: torch.Tensor,
        latent_table: torch.Tensor,
        bias_weight: torch.Tensor,
        tokens: torch.Tensor,
        vocab_start: int,
    ) -> None:
        """Fill ``tokens[:, 1:rounds + 1]`` from the anchor in column 0.

        Bit for bit the unfused walk: per round, ``_dspark_walk_round`` on
        this rank's shard and a cross-rank MAX of the words, then the decode.

        Args:
            base_logits: BF16 ``[>= rounds, rows, num_org]`` hoisted base
                logits of this rank's shard, unit column stride.
            latent_table: Contiguous BF16 ``[markov_vocab, rank]``.
            bias_weight: Contiguous BF16 ``[num_org, rank]``: the shard's rows
                of the Markov output projection.
            tokens: int32 ``[rows, >= rounds + 1]`` with unit column stride;
                column 0 holds the anchor.
            vocab_start: Global id of the shard's first vocabulary entry.
        """
        rows = tokens.shape[0]
        num_org = base_logits.shape[-1]
        rank = latent_table.shape[1]
        if not self.serves(rows):
            raise ValueError(f"the walk serves 1 to {self.MAX_ROWS} rows, got {rows}")
        if (
            base_logits.dtype != torch.bfloat16
            or base_logits.dim() != 3
            or base_logits.shape[0] < self.rounds
            or base_logits.shape[1] != rows
            or base_logits.stride(2) != 1
        ):
            raise ValueError("base logits must be BF16 [rounds, rows, num_org]")
        if (
            latent_table.dtype != torch.bfloat16
            or bias_weight.dtype != torch.bfloat16
            or not latent_table.is_contiguous()
            or not bias_weight.is_contiguous()
            or bias_weight.shape != (num_org, rank)
        ):
            raise ValueError("the Markov weights must be contiguous BF16")
        if (
            tokens.dtype != torch.int32
            or tokens.shape[1] < self.rounds + 1
            or tokens.stride(1) != 1
        ):
            raise ValueError("tokens must be int32 [rows, rounds + 1]")
        block_k = min(self.BLOCK_K, rank)
        if rank % block_k:
            raise ValueError(f"the Markov rank {rank} must be a multiple of {block_k}")
        programs = min(triton.cdiv(num_org, self.BLOCK_V), self.max_programs)
        peers = self.peers
        iris_dspark_walk[(programs,)](
            base_logits,
            latent_table,
            bias_weight,
            tokens,
            self.words,
            self.counters,
            self.mailbox,
            peers.bases,
            rows,
            num_org,
            base_logits.stride(0),
            base_logits.stride(1),
            vocab_start,
            latent_table.shape[0],
            tokens.stride(0),
            GROUP_RANK=peers.rank,
            WORLD_SIZE=peers.world_size,
            ROUNDS=self.rounds,
            RANK=rank,
            ROWS=self.row_tile(rows),
            BLOCK_V=self.BLOCK_V,
            BLOCK_K=block_k,
            MAX_ROWS=self.MAX_ROWS,
            num_warps=self.NUM_WARPS,
        )
