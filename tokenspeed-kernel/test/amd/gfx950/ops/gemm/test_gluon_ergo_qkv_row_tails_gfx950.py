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

"""GFX950 decode GEMM row tails on Ergo's TP8 QKV projection (1280 x 8192).

Speculative verify of 16 to 64 requests sends 112 to 448 rows. The 65-128
and 385-480 row buckets of the QKV weight run tiles of a power-of-two row
block plus a row tail: 48 rows (32 + 16) and 160 rows (128 + 32); 481-512
rows keep 128-row tiles. These tests cover the rows around every tile and
tail edge, where the last tile is partly filled, ends at the block/tail
boundary or inside the tail, or is full, the bucket edges, and that the
startup compile serves every row count.
"""

import pytest
import torch
from utils import assert_no_triton_compile, assert_warmup_covers, is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

from tokenspeed_kernel.ops.gemm import mm  # noqa: E402
from tokenspeed_kernel.workspace import zeroed_state  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.mm import (  # noqa: E402
    compile_gluon_mm_a16w16_decode_gfx950,
    gluon_mm_a16w16_decode_num_counters_gfx950,
    gluon_mm_a16w16_medium_gfx950,
    launch_gluon_mm_a16w16_decode_gfx950,
)

_N, _K = 1280, 8192
_RTOL = 2**-7
# Edges of 48-row tiles (65-128) and 160-row tiles (385-480): a last tile
# with only block rows, ending at the block/tail boundary, one tail row, a
# full tile; plus the 129-256 bucket and the 481-512 rows past the tails.
_TAIL_ROWS = (
    65,
    79,
    80,
    81,
    96,
    97,
    112,
    128,
    129,
    224,
    256,
    385,
    447,
    448,
    449,
    479,
    480,
    481,
    512,
)


def _decode(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    m, k = a.shape
    counters = zeroed_state(
        gluon_mm_a16w16_decode_num_counters_gfx950(m, b.shape[0], k),
        dtype=torch.int32,
        device=a.device,
    )
    return launch_gluon_mm_a16w16_decode_gfx950(
        a, b, torch.bfloat16, counters=counters, relu2=False
    )


@pytest.fixture(scope="module")
def operands() -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(0)
    a = torch.randn((512, _K), device="cuda", dtype=torch.bfloat16) * 0.25
    b = torch.randn((_N, _K), device="cuda", dtype=torch.bfloat16) * 0.25
    return a, b


@pytest.mark.parametrize("rows", _TAIL_ROWS)
def test_mm_takes_the_tailed_decode_gemm_and_matches_reference(rows, operands):
    a, b = operands
    x = a[:rows]
    reference = x.float() @ b.float().T
    # Twice: the split-K arrival counters return to zero after each launch.
    first = mm(x, b)
    second = mm(x, b)
    assert torch.equal(first, second)
    # gemm.mm hands the rows to the decode GEMM: its own bits.
    assert torch.equal(first, _decode(x, b))
    torch.testing.assert_close(first.float(), reference, atol=1e-4, rtol=_RTOL)


def test_rows_past_the_last_tile_are_not_written(operands):
    """A partly filled tile masks its missing rows: the output rows of a
    narrower view stay as the caller left them past ``rows``."""
    a, b = operands
    for rows in (81, 97, 449, 479):
        out = torch.full((rows + 32, _N), 7.0, device="cuda", dtype=torch.bfloat16)
        mm(a[:rows], b, out=out[:rows])
        assert torch.all(out[rows:] == 7.0), rows
        torch.testing.assert_close(
            out[:rows].float(), a[:rows].float() @ b.float().T, atol=1e-4, rtol=_RTOL
        )


def test_startup_compile_covers_every_row_count(operands):
    a, b = operands
    # The tails are constexprs of their bucket's binary, not of the row
    # count: the startup compile of the weight's configs serves all rows.
    assert_warmup_covers(
        (gluon_mm_a16w16_medium_gfx950,),
        lambda: compile_gluon_mm_a16w16_decode_gfx950(b),
        lambda rows: mm(a[:rows], b),
        _TAIL_ROWS,
    )


def test_row_count_does_not_recompile(operands):
    a, b = operands
    for rows in (112, 224, 448):
        mm(a[:rows], b)
    with assert_no_triton_compile(gluon_mm_a16w16_medium_gfx950):
        for rows in (100, 120, 140, 200, 250, 400, 460, 500):
            mm(a[:rows], b)
