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

"""FP32 Iris sums have the same bits from producer-direct and ordinary memory.

Ergo's joint MoE all-reduce moved its FP32 partials from an ordinary tensor,
which the staged path copies into its staging buffer, to producer-direct
memory the reduction reads in place. Both must run the two-shot at every
size, so the sums keep their bits: one row (64 KB at 8 ranks) is below the
16-bit producer pull's one-shot floor.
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

_HIDDEN = 8192
_ROWS = (1, 2, 7, 56, 448)


@pytest.fixture(autouse=True)
def _require_iris():
    require_iris()


def _worker(rank, world_size, port, error_dict):
    try:
        _worker_main(rank, world_size, port)
    except Exception:
        error_dict[rank] = traceback.format_exc()


def _worker_main(rank: int, world_size: int, port: int) -> None:
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://localhost:{port}",
        rank=rank,
        world_size=world_size,
    )
    try:
        from tokenspeed_kernel.ops.communication.iris import (
            configure_iris,
            create_iris_state,
            iris_acquire_outputs,
            iris_all_reduce,
            iris_all_reduce_symmetric,
        )

        configure_iris(heap_size=None, allocator_type=None)
        capacity = 2 * max(_ROWS) * _HIDDEN
        state = create_iris_state(
            group=dist.group.WORLD,
            rank_in_group=rank,
            staged_max_numel=capacity,
            producer_direct_max_numel=capacity,
            dtype=torch.float32,
            heap_size=None,
            device=device,
        )
        for rows in _ROWS:
            shape = (2, rows, _HIDDEN)
            generator = torch.Generator(device=device).manual_seed(rows * 8 + rank)
            partials = torch.randn(shape, device=device, generator=generator)
            (lent,) = iris_acquire_outputs(state, (shape,))
            lent.copy_(partials)
            staged = iris_all_reduce(state, partials.clone(), safe=True)
            (direct,) = iris_all_reduce_symmetric(state, (lent,))
            assert torch.equal(direct, staged), (
                f"{rows} rows: producer-direct and staged FP32 sums differ by "
                f"{(direct - staged).abs().max().item()}"
            )
            # Both are the FP32 sum of the ranks' partials, up to its order.
            total = torch.zeros(shape, device=device, dtype=torch.float64)
            for peer in range(world_size):
                peer_generator = torch.Generator(device=device).manual_seed(
                    rows * 8 + peer
                )
                total += torch.randn(
                    shape, device=device, generator=peer_generator
                ).double()
            torch.testing.assert_close(direct.double(), total, atol=1e-5, rtol=1e-6)
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("world_size", [4, 8])
def test_fp32_producer_direct_sum_has_the_staged_bits(world_size: int):
    skip_if_unsupported(world_size, "Iris FP32 producer-direct all-reduce")
    spawn_and_collect(_worker, (world_size, get_open_port()), world_size)
