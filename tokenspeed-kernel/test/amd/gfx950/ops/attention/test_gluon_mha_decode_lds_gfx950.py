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

"""LDS layout of the gfx950 MHA decode's K/V page tiles.

In multi-wave sliding-window work-groups, each phase of the MFMA operand
reads (ds_read_b128 for K, ds_read_b64_tr_b16 for V) reaches all 64 banks
once; the layout moves data, not arithmetic, and the decode tests check the
results.
"""

import pytest
from utils import is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

from tokenspeed_kernel_amd.ops.gfx950.attention.mha import decode  # noqa: E402

PAGE_SIZE = 64
# gfx950 serves a ds_read_b128 in four phases of 16 lanes and a ds_read_b64
# (also the transposing ds_read_b64_tr_b16) in two of 32, 256 bytes over 64
# banks of 4 bytes each.
_B128_PHASES = [
    [*range(0, 4), *range(12, 16), *range(20, 24), *range(24, 28)],
    [*range(4, 12), *range(16, 20), *range(28, 32)],
]
_B128_PHASES += [[lane + 32 for lane in phase] for phase in _B128_PHASES]
_B64_PHASES = [list(range(32)), list(range(32, 64))]


def _byte_address(layout, head_dim):
    """Byte address in LDS of each (token, dim) of a BF16 page tile."""
    ((interval, padding),) = layout.interval_padding_pairs
    where = {}
    for offset in range(PAGE_SIZE * head_dim):
        token = dim = 0
        for bit, (token_base, dim_base) in enumerate(layout.offset_bases):
            if offset >> bit & 1:
                token ^= token_base
                dim ^= dim_base
        where[(token, dim)] = 2 * (offset + padding * (offset // interval))
    return where


def _banks(address, nbytes):
    return [(address // 4 + word) % 64 for word in range(nbytes // 4)]


@pytest.mark.parametrize("head_dim", [64, 128, 256])
@pytest.mark.parametrize("num_warps", [2, 4])
def test_bf16_page_reads_reach_every_bank_once_a_phase(head_dim, num_warps):
    swizzle = decode._kv_page_swizzle(head_dim, 16, num_warps, True)
    shared, _ = decode._kv_page_lds_layouts(PAGE_SIZE, head_dim, 16, num_warps, swizzle)
    where = _byte_address(shared, head_dim)
    # K: lane l reads token l % 16 of a 16-token tile, 8 dims at 8 * (l // 16)
    # of a 32-dim step.
    for tile in range(PAGE_SIZE // 16):
        for step in range(head_dim // 32):
            for phase in _B128_PHASES:
                banks = []
                for lane in phase:
                    token = 16 * tile + lane % 16
                    dim = 32 * step + 8 * (lane // 16)
                    banks += _banks(where[(token, dim)], 16)
                assert sorted(banks) == list(range(64)), (tile, step, phase)
    # V: lane l reads dims 4 * (l % 4) up of a 16-dim tile at token
    # 4 * (l // 16) + (l % 16) // 4 of a 16-token tile; the transpose hands
    # each lane one dim of four tokens.
    for tile in range(PAGE_SIZE // 16):
        for dims in range(head_dim // 16):
            for phase in _B64_PHASES:
                banks = []
                for lane in phase:
                    token = 16 * tile + 4 * (lane // 16) + lane % 16 // 4
                    dim = 16 * dims + 4 * (lane % 4)
                    banks += _banks(where[(token, dim)], 8)
                assert sorted(banks) == list(range(64)), (tile, dims, phase)
