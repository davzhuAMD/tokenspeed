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

"""Ergo's monokernel ops at the kernel boundary: the packing from the regular
modules' tensors. ``test_ergo_layer_gfx950.py`` runs the served launch
through the ops against the regular path on 8 ranks."""

from __future__ import annotations

import pytest
import torch
from utils import is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

from test_ergo_layer_gfx950 import Weights, layer_tensors  # noqa: E402
from tokenspeed_kernel.ops.model.ergo.monokernel import (  # noqa: E402
    prepare_ergo_layer,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.ergo import layer  # noqa: E402

WORLD, OWNED, MAX_ROWS = 8, 1024, 16


def test_prepare_packs_a_rank_and_sizes_the_scratch():
    w = Weights(0, 3, None, torch.device("cuda"))
    fused = prepare_ergo_layer(MAX_ROWS, layer_tensors(w), WORLD, 3)
    assert fused is not None
    assert fused.scratch_pairs == max(
        layer.layer_plan(rows=r, chain=1, check_parity=False).scratch_pairs
        for r in range(1, MAX_ROWS + 1)
    )
    # The owned columns of rank 3.
    assert torch.equal(fused.weights.ffn_gain, w.ffn_gain[3 * OWNED : 4 * OWNED])
    # Only TP8 groups and up to 16 rows have a kernel.
    assert prepare_ergo_layer(MAX_ROWS, layer_tensors(w), 4, 3) is None
    assert prepare_ergo_layer(MAX_ROWS + 1, layer_tensors(w), WORLD, 3) is None
    with pytest.raises(ValueError, match="experts"):
        prepare_ergo_layer(MAX_ROWS, {**layer_tensors(w), "expert_start": 0}, WORLD, 3)
    with pytest.raises(ValueError, match="o_proj"):
        prepare_ergo_layer(
            MAX_ROWS, {**layer_tensors(w), "o_proj": w.o_proj.float()}, WORLD, 3
        )
