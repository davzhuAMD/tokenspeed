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

"""GFX950 decode GEMM LDS layout, one-row-tile programs and Ergo routes.

- 256-deep operand tiles use an LDS layout whose MFMA operand reads hit 32
  distinct bank slots per half wave; it moves data, not arithmetic.
- A launch of one row tile takes the tile as its column tile directly; it
  computes the same tiles as the grouped order of several row tiles.
- Ergo's TP8 QKV projection at 65-128 rows takes the skinny GEMM, split eight
  ways like the decode GEMM tiles that took those rows before: same bits.
- Its FP32 router at 17-24 rows takes a sixteen-way split of the decode GEMM.
- Its shared-expert up projection at 5-8 rows and its router at 33-64 rows
  take 256-deep tiles with the K split of the 64-deep tiles before: same bits.
"""

import pytest
import torch
from utils import assert_no_triton_compile, assert_warmup_covers, is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

from tokenspeed_kernel.ops.gemm import mm  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16 import mm as dense  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.skinny import (  # noqa: E402
    compile_gluon_mm_a16w16_skinny_gfx950,
    gluon_mm_a16w16_skinny_gfx950,
    gluon_mm_a16w16_skinny_reduce_gfx950,
    launch_gluon_mm_a16w16_skinny_gfx950,
    supports_gluon_mm_a16w16_skinny_gfx950,
)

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
    dense._launch_decode_config(
        a, b, out, counters, config, True, relu2=False, warm=False
    )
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


_QKV_VERIFY_ROWS = (65, 77, 80, 96, 112, 127, 128)
# The decode GEMM tiles that served 65-128 rows before: 32-row blocks with a
# 16-row tail, 64 columns, split eight ways.
_QKV_FORMER_TILE = (32, 64, 64, 1, 4, 4, 8, 8, 16)


@pytest.fixture(scope="module")
def qkv():
    torch.manual_seed(0)
    a = torch.randn((128, 8192), device="cuda", dtype=torch.bfloat16) * 0.25
    b = torch.randn((1280, 8192), device="cuda", dtype=torch.bfloat16) * 0.25
    return a, b


def test_qkv_verify_rows_take_the_skinny_gemm_with_the_former_bits(qkv):
    a, b = qkv
    assert not supports_gluon_mm_a16w16_skinny_gfx950(64, 1280, 8192)
    assert not supports_gluon_mm_a16w16_skinny_gfx950(129, 1280, 8192)
    for rows in _QKV_VERIFY_ROWS:
        assert supports_gluon_mm_a16w16_skinny_gfx950(rows, 1280, 8192)
        assert not dense.supports_gluon_mm_a16w16_decode_gfx950(rows, 1280, 8192)
        x = a[:rows]
        out = mm(x, b)
        skinny = launch_gluon_mm_a16w16_skinny_gfx950(x, b, relu2=False, out=None)
        assert torch.equal(out, skinny)
        assert torch.equal(out, _decode_config(x, b, torch.bfloat16, _QKV_FORMER_TILE))
        torch.testing.assert_close(
            out.float(), x.float() @ b.float().T, atol=1e-4, rtol=_RTOL
        )


def test_qkv_verify_rows_are_compiled_at_startup(qkv):
    a, b = qkv
    assert_warmup_covers(
        (gluon_mm_a16w16_skinny_gfx950, gluon_mm_a16w16_skinny_reduce_gfx950),
        lambda: compile_gluon_mm_a16w16_skinny_gfx950(b),
        lambda rows: mm(a[:rows], b),
        _QKV_VERIFY_ROWS,
    )


# The router's 24 sub-bucket: a sixteen-way split, 32-row tiles, and the
# same split over 64-deep tiles.
_ROUTER_SPLIT16 = (32, 16, 256, 2, 2, 2, 16, 1)
_ROUTER_SPLIT16_K64 = (32, 16, 64, 2, 2, 4, 16, 1)


def test_router_three_request_rows_take_the_split16_decode_gemm():
    torch.manual_seed(0)
    a = torch.randn((32, 8192), device="cuda", dtype=torch.bfloat16) * 0.25
    b = torch.randn((256, 8192), device="cuda", dtype=torch.bfloat16) * 0.25
    for rows in range(17, 25):
        assert dense._choose_decode_config(rows, 256, 8192) == _ROUTER_SPLIT16
        x = a[:rows]
        out = mm(x, b, out_dtype=torch.float32)
        assert torch.equal(out, _decode_config(x, b, torch.float32, _ROUTER_SPLIT16))
        k64 = _decode_config(x, b, torch.float32, _ROUTER_SPLIT16_K64)
        assert torch.equal(out, k64)
        torch.testing.assert_close(out, x.float() @ b.float().T, atol=1e-4, rtol=1e-5)
    for rows in (25, 28, 32):
        assert not dense.supports_gluon_mm_a16w16_decode_gfx950(rows, 256, 8192)
    # The row count is a runtime argument within the sub-bucket.
    with assert_no_triton_compile(dense.gluon_mm_a16w16_medium_gfx950):
        for rows in (17, 19, 21, 23, 24):
            mm(a[:rows], b, out_dtype=torch.float32)


# The shared-expert up projection's 64-deep tiles that served 5-8 rows before.
_SHARED_UP_FORMER_TILE = (16, 32, 64, 2, 2, 8, 8, 1)


def test_shared_up_one_request_rows_keep_their_bits_on_256_deep_tiles():
    torch.manual_seed(0)
    a = torch.randn((8, 8192), device="cuda", dtype=torch.bfloat16) * 0.25
    b = torch.randn((1024, 8192), device="cuda", dtype=torch.bfloat16) * 0.25
    for rows in range(5, 9):
        assert dense._choose_decode_config(rows, 1024, 8192)[2] == 256
        x = a[:rows]
        out = mm(x, b)
        former = _decode_config(x, b, torch.bfloat16, _SHARED_UP_FORMER_TILE)
        assert torch.equal(out, former)
        torch.testing.assert_close(
            out.float(), x.float() @ b.float().T, atol=1e-4, rtol=_RTOL
        )


# The router's 64-deep tiles that served 33-64 rows before.
_ROUTER_FORMER_TILE = (64, 16, 64, 4, 1, 8, 16, 1)


def test_router_verify_rows_keep_their_bits_on_256_deep_tiles():
    torch.manual_seed(0)
    a = torch.randn((64, 8192), device="cuda", dtype=torch.bfloat16) * 0.25
    b = torch.randn((256, 8192), device="cuda", dtype=torch.bfloat16) * 0.25
    for rows in (33, 40, 56, 63, 64):
        assert dense._choose_decode_config(rows, 256, 8192)[2] == 256
        x = a[:rows]
        out = mm(x, b, out_dtype=torch.float32)
        former = _decode_config(x, b, torch.float32, _ROUTER_FORMER_TILE)
        assert torch.equal(out, former)
        torch.testing.assert_close(out, x.float() @ b.float().T, atol=1e-4, rtol=1e-5)


# QKV's 16-column tiles that served 5-16 rows before.
_QKV_FORMER_SMALL_TILE = (16, 16, 256, 1, 4, 3, 8, 8)


def test_qkv_one_request_rows_keep_their_bits_on_64_column_tiles(qkv):
    a, b = qkv
    for rows in (5, 7, 8, 9, 14, 16):
        assert dense._choose_decode_config(rows, 1280, 8192)[1] == 64
        x = a[:rows]
        out = mm(x, b)
        former = _decode_config(x, b, torch.bfloat16, _QKV_FORMER_SMALL_TILE)
        assert torch.equal(out, former)
        torch.testing.assert_close(
            out.float(), x.float() @ b.float().T, atol=1e-4, rtol=_RTOL
        )
