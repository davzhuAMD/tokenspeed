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

- 128- and 256-deep K-major operand tiles use LDS layouts whose MFMA operand
  reads are free of bank conflicts (512-deep rows in order already are); the
  layouts move data, not arithmetic.
- A launch of one row tile takes the tile as its column tile directly; it
  computes the same tiles as the grouped order of several row tiles.
- Ergo's TP8 QKV projection at 65-128 rows takes the skinny GEMM, split eight
  ways like the decode GEMM tiles that took those rows before: same bits.
- Its FP32 router at 17-24 rows takes a sixteen-way split of the decode GEMM.
- Its shared-expert up projection at 5-8 rows and its router at 33-64 rows
  take 256-deep tiles with the K split of the 64-deep tiles before: same bits.
- QKV at 5-16 rows takes 128-deep tiles, and the attention output / shared
  down at 65-256 rows the XCD remap, each with the former split: same bits.
- The attention output / shared down at 33-64 rows takes 128-deep tiles,
  with K in one split as before: same bits.
- The DSpark draft model's MLP down (Muse's attention output shape) at 5-16
  rows takes 16-row 128-deep tiles, with K in one split as before: same bits.
- Its MLP gate-up takes the GEMV at 5-8 rows and decode GEMM tiles at 9-64
  rows, and its context projection decode GEMM tiles at 2-64 rows, all
  compiled during startup warmup (hipBLASLt served them before).
"""

import pytest
import torch
from utils import assert_no_triton_compile, assert_warmup_covers, is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

from tokenspeed_kernel.ops.gemm import mm  # noqa: E402
from tokenspeed_kernel.ops.tuning import kernel_warmup  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16 import mm as dense  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.gemv import (  # noqa: E402
    gluon_gemv_a16w16_gfx950,
    launch_gluon_gemv_a16w16_gfx950,
)
from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.skinny import (  # noqa: E402
    compile_gluon_mm_a16w16_skinny_gfx950,
    gluon_mm_a16w16_skinny_gfx950,
    gluon_mm_a16w16_skinny_reduce_gfx950,
    launch_gluon_mm_a16w16_skinny_gfx950,
    supports_gluon_mm_a16w16_skinny_gfx950,
)

_RTOL = 2**-7


# gfx950 LDS: 64 banks of 4 bytes; a ds_read_b128 runs in four phases of 16
# lanes, and a phase costs a cycle more for each further address another of
# its lanes puts in a bank (the rule that predicted every measured
# SQ_LDS_BANK_CONFLICT count of these tiles).
_B128_PHASES = (
    (0, 1, 2, 3, 12, 13, 14, 15, 20, 21, 22, 23, 24, 25, 26, 27),
    (4, 5, 6, 7, 8, 9, 10, 11, 16, 17, 18, 19, 28, 29, 30, 31),
)
_B128_PHASES += tuple(tuple(lane + 32 for lane in phase) for phase in _B128_PHASES)


def _extra_read_cycles(layout, rows, block_k, kn):
    """Extra LDS cycles of every MFMA operand read of a K-major tile: lane l
    reads 16 bytes of row l % 16 of a 16-row block at K chunk 4 * step + l // 16."""
    ((interval, padding),) = layout.interval_padding_pairs
    assert interval == 512
    bases = layout.offset_bases
    where = {}
    for offset in range(1 << len(bases)):
        row = k = 0
        for bit, (first, second) in enumerate(bases):
            if offset >> bit & 1:
                row ^= second if kn else first
                k ^= first if kn else second
        where[(row, k)] = offset
    extra = []
    for block in range(rows // 16):
        for step in range(block_k // 32):
            for phase in _B128_PHASES:
                banks = {}
                for lane in phase:
                    element = where[
                        (16 * block + lane % 16, 8 * (4 * step + lane // 16))
                    ]
                    byte = 2 * (element + padding * (element // 512))
                    for word in range(4):
                        banks.setdefault((byte // 4 + word) % 64, set()).add(byte // 16)
                extra.append(max(len(v) for v in banks.values()) - 1)
    return extra


@pytest.mark.parametrize(
    "rows,block_k", [(r, k) for k in (128, 256, 512) for r in (16, 32, 64)]
)
@pytest.mark.parametrize("operand", ("a", "b"))
def test_k_major_operand_reads_are_conflict_free(rows, block_k, operand):
    if operand == "a":
        layout = dense._mfma_lds_shared_layout_a(None, rows, block_k, None)
    else:
        layout = dense._mfma_lds_shared_layout_b(None, rows, block_k, None)
    assert max(_extra_read_cycles(layout, rows, block_k, operand == "b")) == 0


def test_rows_in_order_conflict_where_measured():
    """The same model on rows in order with 16 elements of padding gives the
    counts rocprofv3 measured on gfx950: 64- and 256-deep reads two ways, 128
    four ways, 512 none."""
    for block_k, extra in ((64, 1), (128, 3), (256, 1), (512, 0)):
        layout = dense._mfma_lds_manual_shared_layout_a(16, block_k)
        assert set(_extra_read_cycles(layout, 16, block_k, False)) == {extra}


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


# QKV's tiles that served 5-16 rows before: 16 columns, then 64 columns, both
# 256 deep and split eight ways like today's 128-deep tiles.
_QKV_FORMER_SMALL_TILES = ((16, 16, 256, 1, 4, 3, 8, 8), (16, 64, 256, 1, 4, 3, 8, 8))


def test_qkv_one_request_rows_keep_their_bits_on_128_deep_tiles(qkv):
    a, b = qkv
    for rows in (5, 7, 8, 9, 14, 16):
        assert dense._choose_decode_config(rows, 1280, 8192)[1:3] == (64, 128)
        x = a[:rows]
        out = mm(x, b)
        for former in _QKV_FORMER_SMALL_TILES:
            assert torch.equal(out, _decode_config(x, b, torch.bfloat16, former))
        torch.testing.assert_close(
            out.float(), x.float() @ b.float().T, atol=1e-4, rtol=_RTOL
        )


# The attention output / shared-expert down tiles of 65-256 rows before the
# XCD remap.
_O_PROJ_FORMER_TILES = {
    128: (64, 64, 64, 2, 2, 8, 1, 1),
    256: (128, 64, 64, 4, 1, 4, 1, 1),
}


@pytest.mark.parametrize("out_dtype", (torch.bfloat16, torch.float32))
def test_o_proj_verify_rows_keep_their_bits_on_one_xcd(out_dtype):
    torch.manual_seed(0)
    a = torch.randn((256, 1024), device="cuda", dtype=torch.bfloat16) * 0.25
    b = torch.randn((8192, 1024), device="cuda", dtype=torch.bfloat16) * 0.25
    for rows in (65, 112, 128, 129, 224, 256):
        bucket = dense._choose_decode_bucket(rows, 8192, 1024)
        assert dense._decode_configs(8192, 1024)[bucket][7] == 8
        x = a[:rows]
        out = mm(x, b, out_dtype=out_dtype)
        former = _decode_config(x, b, out_dtype, _O_PROJ_FORMER_TILES[bucket])
        assert torch.equal(out, former)


# The attention output / shared down tile of 33-64 rows before: 256-deep K in
# three buffers, one split.
_O_PROJ_64_FORMER_TILE = (64, 32, 256, 2, 2, 3, 1, 1)


@pytest.mark.parametrize("out_dtype", (torch.bfloat16, torch.float32))
def test_o_proj_33_to_64_rows_keep_their_bits_on_128_deep_tiles(out_dtype):
    torch.manual_seed(0)
    a = torch.randn((64, 1024), device="cuda", dtype=torch.bfloat16) * 0.25
    b = torch.randn((8192, 1024), device="cuda", dtype=torch.bfloat16) * 0.25
    for rows in (33, 35, 42, 49, 56, 64):
        assert dense._choose_decode_config(rows, 8192, 1024)[2] == 128
        x = a[:rows]
        out = mm(x, b, out_dtype=out_dtype)
        former = _decode_config(x, b, out_dtype, _O_PROJ_64_FORMER_TILE)
        assert torch.equal(out, former)


# The draft MLP down tile of 5-16 rows before: 32 rows, 256-deep K, one split.
_DRAFT_DOWN_FORMER_TILE = (32, 32, 256, 2, 2, 3, 1, 8)


def test_draft_down_rows_keep_their_bits_on_16_row_tiles():
    torch.manual_seed(0)
    a = torch.randn((16, 2048), device="cuda", dtype=torch.bfloat16) * 0.25
    b = torch.randn((8192, 2048), device="cuda", dtype=torch.bfloat16) * 0.25
    for rows in (5, 7, 8, 9, 14, 16):
        assert dense._choose_decode_config(rows, 8192, 2048)[:3] == (16, 32, 128)
        x = a[:rows]
        out = mm(x, b)
        former = _decode_config(x, b, torch.bfloat16, _DRAFT_DOWN_FORMER_TILE)
        assert torch.equal(out, former)


# The draft MLP gate-up (4096 x 8192) and context projection (1024 x 40960) at
# the row counts of one to nine requests.
_DRAFT_PROJECTIONS = (
    (4096, 8192, (5, 7, 8, 9, 14, 16, 17, 21, 28, 32, 33, 56, 64)),
    (1024, 40960, (2, 4, 5, 7, 8, 14, 16, 17, 28, 32, 33, 56, 64)),
)


def _draft_operands(n, k):
    torch.manual_seed(0)
    a = torch.randn((64, k), device="cuda", dtype=torch.bfloat16) * 0.1
    b = torch.randn((n, k), device="cuda", dtype=torch.bfloat16) * 0.1
    return a, b


@pytest.mark.parametrize("n,k,sweep", _DRAFT_PROJECTIONS)
def test_draft_projections_take_the_gemv_or_decode_gemm(n, k, sweep):
    a, b = _draft_operands(n, k)
    for rows in sweep:
        x = a[:rows]
        out = mm(x, b)
        config = dense._choose_decode_config(rows, n, k)
        if n == 4096 and rows <= 8:
            assert config is None
            expected = launch_gluon_gemv_a16w16_gfx950(x, b, torch.empty_like(out))
        else:
            expected = _decode_config(x, b, torch.bfloat16, config)
        assert torch.equal(out, expected), rows
        torch.testing.assert_close(
            out.float(), x.float() @ b.float().T, atol=1e-4, rtol=_RTOL
        )


@pytest.mark.parametrize("n,k,sweep", _DRAFT_PROJECTIONS)
def test_draft_projections_are_compiled_at_startup(n, k, sweep):
    a, b = _draft_operands(n, k)

    def warm():
        with kernel_warmup(enabled=True):
            mm(a, b)

    assert_warmup_covers(
        (dense.gluon_mm_a16w16_medium_gfx950, gluon_gemv_a16w16_gfx950),
        warm,
        lambda rows: mm(a[:rows], b),
        sweep,
    )
