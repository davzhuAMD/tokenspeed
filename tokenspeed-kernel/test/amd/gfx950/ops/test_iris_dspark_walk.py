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

"""DSpark's greedy walk in one launch over a vocabulary-sharded group.

Every rank holds one shard of the vocabulary. The walk must propose the
generic walk's block token for token: the BF16 Markov GEMM, the BF16 sum and
the first maximum over the global vocabulary (the lowest token id among equal
logits, across shards too), at the block sizes a decode batch has, across
consecutive launches that reuse the mailboxes (many of them at a 16-row tile,
where the poll's waves load copies of the same mailbox words), and through
CUDA graph replay with a late rank.
"""

from __future__ import annotations

import traceback

import pytest
import torch
import torch.distributed as dist
from iris_dist_utils import (
    get_open_port,
    require_iris,
    skip_if_unsupported,
    spawn_and_collect,
)

ROUNDS = 6
RANK = 256
SHARD = 4096
ROWS = (1, 7, 8, 16, 17, 64)


@pytest.fixture(autouse=True)
def _require_iris():
    require_iris()


def _problem(rows, world_size, seed, *, scale, flat=False):
    """The whole walk's inputs, alike on every rank (built on the CPU)."""
    vocab = world_size * SHARD
    gen = torch.Generator().manual_seed(seed)
    latent_table = torch.randn((vocab, RANK), generator=gen).bfloat16()
    bias_weight = (torch.randn((vocab, RANK), generator=gen) * scale).bfloat16()
    if flat:
        base = torch.zeros((ROUNDS, rows, vocab), dtype=torch.bfloat16)
    else:
        base = (torch.randn((ROUNDS, rows, vocab), generator=gen) * 4).bfloat16()
    # In-range anchors, and the clamped ones a warmup step feeds.
    anchor = torch.randint(0, vocab, (rows,), generator=gen, dtype=torch.int32)
    anchor[::5] = torch.tensor([-5, vocab + 40, 2**30], dtype=torch.int32).repeat(
        rows
    )[: anchor[::5].numel()]
    return base, latent_table, bias_weight, anchor


def _reference_walk(base, latent_table, bias_weight, anchor):
    """The generic walk: BF16 bias GEMM, BF16 sum, the first global maximum."""
    rounds, rows, _ = base.shape
    tokens = torch.zeros((rows, rounds + 1), dtype=torch.int32, device=base.device)
    tokens[:, 0] = anchor
    for k in range(1, rounds + 1):
        prev = tokens[:, k - 1].long().clamp(0, latent_table.shape[0] - 1)
        bias = torch.matmul(latent_table[prev], bias_weight.T)
        logits = base[k - 1] + bias
        tokens[:, k] = torch.argmax(logits, dim=-1).to(torch.int32)
    return tokens


def _walk(state, problem, rank, device):
    """This rank's call on its shard; returns the block it proposed."""
    base, latent_table, bias_weight, anchor = (t.to(device) for t in problem)
    rows = anchor.numel()
    shard = slice(rank * SHARD, (rank + 1) * SHARD)
    tokens = torch.zeros((rows, ROUNDS + 1), dtype=torch.int32, device=device)
    tokens[:, 0] = anchor
    from tokenspeed_kernel.ops.communication.iris import iris_dspark_walk

    iris_dspark_walk(
        state,
        base[:, :, shard],
        latent_table,
        bias_weight[shard].contiguous(),
        tokens,
        rank * SHARD,
    )
    return tokens


def _check(ok: bool, message: str) -> None:
    """Fail on every rank at once when the check fails on any rank.

    A rank failing alone would leave its peers polling for its words in the
    next launch until the test times out.
    """
    flags = [None] * dist.get_world_size()
    dist.all_gather_object(flags, bool(ok))
    failed = [rank for rank, flag in enumerate(flags) if not flag]
    assert not failed, f"{message} (failed on ranks {failed})"


def _worker_main(rank: int, world_size: int, port: int) -> None:
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    dist.init_process_group(
        "gloo",
        init_method=f"tcp://localhost:{port}",
        rank=rank,
        world_size=world_size,
    )
    try:
        from tokenspeed_kernel.ops.communication.iris import (
            create_iris_state,
            iris_dspark_walk,
            prepare_iris_dspark_walk,
        )

        all_reduce = create_iris_state(
            group=dist.group.WORLD,
            rank_in_group=rank,
            staged_max_numel=64 * 1024,
            producer_direct_max_numel=8 * 8192,
            dtype=torch.bfloat16,
            heap_size=None,
            device=device,
        )
        state = prepare_iris_dspark_walk(all_reduce, ROUNDS)
        mailbox = state.mailbox.data_ptr()

        # Block sizes of a decode batch; each launch reuses the mailboxes.
        for step, rows in enumerate(ROWS):
            problem = _problem(rows, world_size, seed=10 * rows + step, scale=0.05)
            got = _walk(state, problem, rank, device)
            want = _reference_walk(*(t.to(device) for t in problem))
            _check(
                torch.equal(got, want),
                f"{rows} rows: {got.tolist()} != {want.tolist()}",
            )

        # Many walks at a 16-row tile: more threads than mailbox words, so
        # waves load copies of the same words at different times.
        problem = tuple(
            t.to(device) for t in _problem(8, world_size, seed=400, scale=0.05)
        )
        want = _reference_walk(*problem)
        outputs = [_walk(state, problem, rank, device) for _ in range(32)]
        wrong = [i for i, got in enumerate(outputs) if not torch.equal(got, want)]
        _check(not wrong, f"8 rows: walks {wrong} of 32 differ")

        # A strong bias carries the chain: a wrong previous token derails it.
        problem = _problem(4, world_size, seed=7, scale=1.0, flat=True)
        got = _walk(state, problem, rank, device)
        _check(
            torch.equal(got, _reference_walk(*(t.to(device) for t in problem))),
            "strong bias",
        )
        assert len({tuple(row) for row in got[:, 1:].tolist()}) > 1

        # Ties go to the lowest token id, also across shards.
        base, latent_table, bias_weight, _ = _problem(2, world_size, seed=3, scale=1.0)
        bias_weight.zero_()
        base.fill_(-3.0)
        high, low = world_size * SHARD - 100, SHARD + 7
        base[:, 0, high] = 2.0
        base[:, 0, low] = 2.0
        base[:, 1, 2 * SHARD - 1] = 1.5
        base[:, 1, 2 * SHARD - 2] = 1.5
        anchor = torch.zeros(2, dtype=torch.int32)
        got = _walk(state, (base, latent_table, bias_weight, anchor), rank, device)
        _check(
            got[:, 1:].tolist() == [[low] * ROUNDS, [2 * SHARD - 2] * ROUNDS],
            f"ties: {got.tolist()}",
        )

        # Back to back, without a host sync in between.
        problems = [
            _problem(rows, world_size, seed=100 + rows, scale=0.05)
            for rows in (7, 64, 3)
        ]
        outputs = [_walk(state, problem, rank, device) for problem in problems]
        for got, problem in zip(outputs, problems):
            want = _reference_walk(*(t.to(device) for t in problem))
            _check(torch.equal(got, want), "back to back")

        # CUDA graph: capture once, replay on new inputs, one rank late.
        rows = 7
        base, latent_table, bias_weight, anchor = (
            t.to(device) for t in _problem(rows, world_size, seed=200, scale=0.05)
        )
        shard = slice(rank * SHARD, (rank + 1) * SHARD)
        shard_base = base[:, :, shard].contiguous()
        shard_weight = bias_weight[shard].contiguous()
        tokens = torch.zeros((rows, ROUNDS + 1), dtype=torch.int32, device=device)
        tokens[:, 0] = anchor
        torch.cuda.synchronize(device)
        dist.barrier()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            iris_dspark_walk(
                state, shard_base, latent_table, shard_weight, tokens, rank * SHARD
            )
        for replay in range(4):
            problem = _problem(rows, world_size, seed=300 + replay, scale=0.05)
            base, latent_table_new, bias_weight_new, anchor = (
                t.to(device) for t in problem
            )
            shard_base.copy_(base[:, :, shard])
            latent_table.copy_(latent_table_new)
            shard_weight.copy_(bias_weight_new[shard])
            tokens.zero_()
            tokens[:, 0] = anchor
            torch.cuda.synchronize(device)
            dist.barrier()
            # A late rank finds its peers' words waiting, and its own reach
            # peers still polling.
            if rank == replay % world_size:
                torch.cuda._sleep(20000)
            graph.replay()
            torch.cuda.synchronize(device)
            want = _reference_walk(base, latent_table_new, bias_weight_new, anchor)
            _check(torch.equal(tokens, want), f"replay {replay}")
        dist.barrier()
        assert state.mailbox.data_ptr() == mailbox
        # Every launch left its per-round words and arrivals cleared.
        assert torch.all(state.words == 0)
        assert torch.all(state.counters[:ROUNDS] == 0)
        dist.barrier()
    finally:
        dist.destroy_process_group()


def _worker(rank, world_size, port, error_dict):
    try:
        _worker_main(rank, world_size, port)
    except Exception:
        error_dict[rank] = traceback.format_exc()


def test_the_walk_serves_groups_of_two_four_or_eight_ranks():
    from tokenspeed_kernel.ops.communication._iris.dspark_walk import IrisDSparkWalk

    assert [n for n in range(1, 10) if IrisDSparkWalk.supported(n)] == [2, 4, 8]


@pytest.mark.parametrize("world_size", [4, 8])
def test_the_one_launch_walk_proposes_the_generic_walks_block(world_size: int):
    skip_if_unsupported(world_size, "Iris DSpark walk")
    spawn_and_collect(_worker, (world_size, get_open_port()), world_size)
