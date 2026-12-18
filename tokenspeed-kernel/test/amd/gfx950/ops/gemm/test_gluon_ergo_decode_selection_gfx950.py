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

"""GFX950 decode GEMM LDS layout and one-row-tile programs.

- 256-deep operand tiles use an LDS layout whose MFMA operand reads hit 32
  distinct bank slots per half wave; it moves data, not arithmetic.
- A launch of one row tile takes the tile as its column tile directly; it
  computes the same tiles as the grouped order of several row tiles.
"""

import pytest
import torch
from utils import is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16 import mm as dense  # noqa: E402

_RTOL = 2**-7


def _bank_slots(offsets, padding, rows, k_steps, kn):
    """16-byte slot (of 512 bytes of banks) each half wave of every MFMA
    operand read touches: ds_read_b128 lane l reads row l % 16 of a 16-row
    block at 16-byte K chunk 4 * step + l // 16."""
    bits = len(offsets)
    where = {}
    for offset in range(1 << bits):
        row = k = 0
        for bit in range(bits):
            if offset >> bit & 1:
                a, b = offsets[bit]
                if kn:
                    a, b = b, a
                row ^= a
                k ^= b
        where[(row, k)] = offset
    for block in range(rows // 16):
        for step in range(k_steps):
            for half in range(2):
                slots = []
                for lane in range(32 * half, 32 * half + 32):
                    row = 16 * block + lane % 16
                    k = 8 * (4 * step + lane // 16)
                    element = where[(row, k)]
                    byte = 2 * (element + padding * (element // 512))
                    slots.append(byte // 16 % 32)
                yield slots


@pytest.mark.parametrize("rows", (16, 32, 64))
@pytest.mark.parametrize("operand", ("a", "b"))
def test_k256_operand_reads_hit_distinct_bank_slots(rows, operand):
    if operand == "a":
        layout = dense._mfma_lds_shared_layout_a(None, rows, 256, None)
    else:
        layout = dense._mfma_lds_shared_layout_b(None, rows, 256, None)
    ((interval, padding),) = layout.interval_padding_pairs
    assert interval == 512
    for slots in _bank_slots(layout.offset_bases, padding, rows, 8, operand == "b"):
        assert sorted(slots) == list(range(32))


def _decode_config(a, b, out_dtype, config):
    out = torch.empty((a.shape[0], b.shape[0]), device=a.device, dtype=out_dtype)
    counters = torch.zeros(1 << 16, device=a.device, dtype=torch.int32)
    dense._launch_decode_config(a, b, out, counters, config, True, warm=False)
    assert int(counters.abs().sum()) == 0
    return out


@pytest.mark.parametrize(
    "n,k,config",
    [
        # Ergo TP8 QKV at 7 rows: split-K with the XCD placement.
        (1280, 8192, (16, 16, 256, 1, 4, 3, 8, 8)),
        # Attention output at 7 rows: one K range per tile.
        (8192, 1024, (16, 32, 256, 2, 2, 4, 1, 8)),
        # Shared-expert up at 7 rows: 64-deep tiles in an LDS ring.
        (1024, 8192, (16, 32, 64, 2, 2, 8, 8, 1)),
    ],
)
def test_one_row_tile_computes_the_tiles_of_the_grouped_order(n, k, config):
    torch.manual_seed(0)
    a = torch.randn((40, k), device="cuda", dtype=torch.bfloat16) * 0.25
    b = torch.randn((n, k), device="cuda", dtype=torch.bfloat16) * 0.25
    # 7 rows are one row tile; 40 rows are three, placed in grouped order.
    one = _decode_config(a[:7], b, torch.bfloat16, config)
    three = _decode_config(a, b, torch.bfloat16, config)
    assert torch.equal(one, three[:7])
    torch.testing.assert_close(
        three.float(), a.float() @ b.float().T, atol=1e-4, rtol=_RTOL
    )
