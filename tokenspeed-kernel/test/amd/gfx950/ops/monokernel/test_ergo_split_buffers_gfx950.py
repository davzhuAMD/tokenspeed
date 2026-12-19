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

"""The Ergo split's hand-off buffers: allocated once through the ops, every
launch takes views of their first rows (no allocation a launch). The 8-rank
``test_ergo_layer_gfx950.py`` runs launches on them."""

from __future__ import annotations

import pytest
import torch
from utils import is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

from test_ergo_layer_gfx950 import Weights, layer_tensors  # noqa: E402
from tokenspeed_kernel.ops.model.ergo.monokernel import (  # noqa: E402
    ergo_layer_buffers,
    prepare_ergo_layer,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.ergo import layer  # noqa: E402

WORLD, HIDDEN, TOP_K, LOCAL, INTER, MAX_ROWS = 8, 8192, 8, 32, 4096, 56


def test_the_ops_allocate_buffers_for_the_packing_rows():
    device = torch.device("cuda")
    fused = prepare_ergo_layer(
        MAX_ROWS, layer_tensors(Weights(0, 2, None, device, "rows"), None), WORLD, 2
    )
    buffers = ergo_layer_buffers(fused, 14, device)
    assert buffers.x.shape == (14, HIDDEN) and buffers.x.dtype == torch.bfloat16
    assert buffers.topk_ids.shape == (14, TOP_K)
    assert buffers.topk_ids.dtype == torch.int64
    assert buffers.topk_weights.dtype == torch.float32
    assert buffers.sorted_routes.shape == (14 * TOP_K,)
    assert buffers.expert_starts.shape == (LOCAL + 1,)
    assert buffers.tile_ends.shape == (LOCAL,)
    assert buffers.activated.shape == (14 * TOP_K, INTER)
    assert buffers.routes.shape == (14 * TOP_K, HIDDEN)
    assert buffers.routes.device.type == "cuda"


@pytest.mark.parametrize("rows", [1, 7, 14, 16, 28, 32, 56])
def test_a_launch_takes_views_of_the_first_rows(rows: int):
    whole = layer.split_buffers(MAX_ROWS, torch.device("cuda"))
    before = torch.cuda.memory_allocated()
    head = whole.head(rows)
    assert torch.cuda.memory_allocated() == before
    for name in (
        "x",
        "topk_ids",
        "topk_weights",
        "sorted_routes",
        "expert_starts",
        "tile_ends",
        "activated",
        "routes",
    ):
        view, base = getattr(head, name), getattr(whole, name)
        assert view.data_ptr() == base.data_ptr(), name
        assert view.is_contiguous(), name
    assert head.x.shape == (rows, HIDDEN)
    assert head.topk_ids.shape == head.topk_weights.shape == (rows, TOP_K)
    assert head.sorted_routes.shape == (rows * TOP_K,)
    assert head.routes.shape == (rows * TOP_K, HIDDEN)
    assert head.activated.shape == (rows * TOP_K, INTER)


def test_rows_past_the_buffers_are_refused():
    whole = layer.split_buffers(7, torch.device("cuda"))
    for rows in (0, 8):
        with pytest.raises(ValueError, match="rows"):
            whole.head(rows)
    with pytest.raises(ValueError, match="max_rows"):
        layer.split_buffers(layer.MAX_ROWS + 1, torch.device("cuda"))
