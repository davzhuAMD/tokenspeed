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

"""GFX950 decode GEMM on Ergo's TP8 dense projections at 65-512 rows.

Speculative verify of 16 to 64 requests sends 112 to 448 rows (seven a
request) through the QKV projection, the attention output projection, the
shared-expert up and down projections and the FP32 router; the decode GEMM's
measured buckets serve them instead of hipBLASLt."""

import pytest
import torch
from utils import assert_no_triton_compile, is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

from tokenspeed_kernel.ops.gemm import mm  # noqa: E402
from tokenspeed_kernel.workspace import zeroed_state  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.mm import (  # noqa: E402
    gluon_mm_a16w16_decode_num_counters_gfx950,
    gluon_mm_a16w16_medium_gfx950,
    launch_gluon_mm_a16w16_decode_gfx950,
    supports_gluon_mm_a16w16_decode_gfx950,
)

_RTOL = 2**-7

# (N, K, output dtype, rows): QKV past the skinny GEMM's 65-128 rows,
# attention output and FP32 shared-expert down (8192 x 1024), shared-expert
# up past the skinny GEMM's 160 rows, and the FP32 router, at bucket edges
# and at Ergo's verify rows.
_ERGO_ROWS = [
    pytest.param(
        1280,
        8192,
        torch.bfloat16,
        (129, 224, 256, 257, 448, 512),
        id="qkv",
    ),
    pytest.param(
        8192,
        1024,
        torch.bfloat16,
        (65, 112, 128, 129, 224, 256, 257, 448, 512),
        id="o_proj",
    ),
    pytest.param(8192, 1024, torch.float32, (65, 112, 224, 448), id="shared-down-fp32"),
    pytest.param(1024, 8192, torch.bfloat16, (257, 448, 512), id="shared-up"),
    pytest.param(
        256,
        8192,
        torch.float32,
        (65, 112, 128, 129, 224, 256, 257, 448, 512),
        id="router-fp32",
    ),
]


def _decode(a, b, out_dtype):
    m, k = a.shape
    counters = zeroed_state(
        gluon_mm_a16w16_decode_num_counters_gfx950(m, b.shape[0], k),
        dtype=torch.int32,
        device=a.device,
    )
    return launch_gluon_mm_a16w16_decode_gfx950(
        a, b, out_dtype, counters=counters, relu2=False
    )


@pytest.mark.parametrize("n,k,out_dtype,rows", _ERGO_ROWS)
def test_mm_takes_the_decode_gemm_and_matches_reference(n, k, out_dtype, rows):
    torch.manual_seed(0)
    b = torch.randn((n, k), device="cuda", dtype=torch.bfloat16) * 0.25
    for m in rows:
        assert supports_gluon_mm_a16w16_decode_gfx950(m, n, k), m
        # Twice: split-K arrival counters reset between launches.
        for _ in range(2):
            a = torch.randn((m, k), device="cuda", dtype=torch.bfloat16) * 0.25
            out = mm(a, b, out_dtype=out_dtype)
            # gemm.mm hands the rows to the decode GEMM: its own bits.
            assert torch.equal(out, _decode(a, b, out_dtype)), m
            assert out.dtype == out_dtype
            reference = a.float() @ b.float().T
            if out_dtype == torch.float32:
                # Only the FP32 summation order differs.
                torch.testing.assert_close(out, reference, atol=1e-4, rtol=1e-5)
            else:
                torch.testing.assert_close(
                    out.float(), reference, atol=1e-4, rtol=_RTOL
                )


def test_shared_up_keeps_the_skinny_gemm_and_hipblaslt_below_257_rows():
    """The skinny GEMM is faster at 33-160 rows and hipBLASLt at 161-256
    (MI350X, cold weights), so the decode GEMM's table starts at 257 rows."""
    for m in (33, 112, 160, 161, 224, 256):
        assert not supports_gluon_mm_a16w16_decode_gfx950(m, 1024, 8192), m
    assert supports_gluon_mm_a16w16_decode_gfx950(257, 1024, 8192)


def test_row_count_does_not_recompile():
    torch.manual_seed(0)
    b = torch.randn((1280, 8192), device="cuda", dtype=torch.bfloat16) * 0.25
    a = torch.randn((512, 8192), device="cuda", dtype=torch.bfloat16) * 0.25
    # One launch per bucket compiles its binary; the row count does not
    # specialize within a bucket.
    for rows in (112, 224, 448):
        mm(a[:rows], b)
    with assert_no_triton_compile(gluon_mm_a16w16_medium_gfx950):
        for rows in (65, 77, 98, 128, 129, 161, 196, 256, 257, 301, 399, 512):
            out = mm(a[:rows], b)
            torch.testing.assert_close(
                out.float(), a[:rows].float() @ b.float().T, atol=1e-4, rtol=_RTOL
            )
