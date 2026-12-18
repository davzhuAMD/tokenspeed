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

"""The squared-ReLU epilogue of the gfx950 decode and skinny BF16 GEMMs.

``relu2=True`` must store bitwise what the same GEMM followed by
``activation.relu2`` stores, and ``mm(activation="relu2")`` must take the
epilogue exactly where ``mm`` selects one of those GEMMs.
"""

from __future__ import annotations

import pytest
import torch
from utils import assert_no_triton_compile, assert_warmup_covers, is_cdna4

if not is_cdna4():
    pytest.skip(
        "AMD CDNA4 is required for the gfx950 GEMM epilogues",
        allow_module_level=True,
    )

from tokenspeed_kernel.ops.activation import relu2  # noqa: E402
from tokenspeed_kernel.ops.gemm import (  # noqa: E402
    _mv_alignment,
    _mv_fuses_relu2,
    _select_mv,
    _use_mv,
    mm,
)
from tokenspeed_kernel.workspace import zeroed_state  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.mm import (  # noqa: E402
    gluon_mm_a16w16_decode_num_counters_gfx950,
    gluon_mm_a16w16_medium_gfx950,
    launch_gluon_mm_a16w16_decode_gfx950,
    supports_gluon_mm_a16w16_decode_gfx950,
)
from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.skinny import (  # noqa: E402
    compile_gluon_mm_a16w16_skinny_gfx950,
    gluon_mm_a16w16_skinny_reduce_gfx950,
    launch_gluon_mm_a16w16_skinny_gfx950,
    supports_gluon_mm_a16w16_skinny_gfx950,
)

# Ergo's TP8 shared-expert up projection: 1024 of the 8192 intermediate
# channels from the 8192-wide hidden state.
_N, _K = 1024, 8192


def _operands(rows: int, n: int = _N, k: int = _K):
    generator = torch.Generator(device="cuda").manual_seed(rows)
    a = torch.randn((rows, k), device="cuda", generator=generator).bfloat16()
    b = (torch.randn((n, k), device="cuda", generator=generator) / 64).bfloat16()
    return a, b


def _decode(a, b, relu2_epilogue: bool):
    m, k = a.shape
    n = b.shape[0]
    counters = zeroed_state(
        gluon_mm_a16w16_decode_num_counters_gfx950(m, n, k),
        dtype=torch.int32,
        device=a.device,
    )
    return launch_gluon_mm_a16w16_decode_gfx950(
        a, b, torch.bfloat16, counters=counters, relu2=relu2_epilogue
    )


def _unfused(product: torch.Tensor) -> torch.Tensor:
    return relu2(product, torch.empty_like(product), fp8_scale=None)


# Ergo's shared up at its decode buckets (split-K 8 at 5-8 rows, 4 at 9-16,
# 8 at 17-32, 4 at 257-512), and a row-tail config (TAIL_M, the MLA QKV at
# 129-160 rows), whose tail rows take the epilogue too.
@pytest.mark.parametrize(
    "rows,n,k",
    [
        (5, _N, _K),
        (7, _N, _K),
        (14, _N, _K),
        (28, _N, _K),
        (257, _N, _K),
        (448, _N, _K),
        (144, 3648, 7168),
    ],
)
def test_decode_gemm_relu2_is_the_gemm_then_relu2(rows: int, n: int, k: int):
    a, b = _operands(rows, n, k)
    assert supports_gluon_mm_a16w16_decode_gfx950(rows, n, k)
    plain = _decode(a, b, relu2_epilogue=False)
    fused = _decode(a, b, relu2_epilogue=True)
    # Half the products are negative, so both branches of the ReLU run.
    assert 0.3 < (plain < 0).float().mean().item() < 0.7
    torch.testing.assert_close(fused, _unfused(plain), atol=0, rtol=0)


@pytest.mark.parametrize("rows", [33, 56, 112, 129, 160])
def test_skinny_gemm_relu2_is_the_gemm_then_relu2(rows: int):
    a, b = _operands(rows)
    assert supports_gluon_mm_a16w16_skinny_gfx950(rows, _N, _K)
    plain = launch_gluon_mm_a16w16_skinny_gfx950(a, b, relu2=False, out=None)
    fused = launch_gluon_mm_a16w16_skinny_gfx950(a, b, relu2=True, out=None)
    torch.testing.assert_close(fused, _unfused(plain), atol=0, rtol=0)


def _selected(a, b, out):
    m, k = a.shape
    return _select_mv(
        m, b.shape[0], k, True, a.dtype, b.dtype, False, *_mv_alignment(a, b, out)
    )


# Ergo's decode batches: 7 (one request of a 7-row verify) to 448 rows. The
# shared up takes the decode GEMM at 5-32 and 257-512 rows and the skinny GEMM
# at 33-160, so those launch once; 161-256 rows keep hipBLASLt and relu2.
@pytest.mark.parametrize(
    "rows,fused",
    [(7, True), (28, True), (56, True), (112, True), (224, False), (448, True)],
)
def test_mm_relu2_activation_takes_the_epilogue_where_mm_selects_it(
    rows: int, fused: bool
):
    a, b = _operands(rows)
    out = torch.empty((rows, _N), device="cuda", dtype=torch.bfloat16)
    takes_mv = _use_mv(a, b, out)
    assert (takes_mv and _mv_fuses_relu2(_selected(a, b, out))) == fused
    want = _unfused(mm(a, b))
    got = mm(a, b, activation="relu2", out=out)
    assert got.data_ptr() == out.data_ptr()
    torch.testing.assert_close(got, want, atol=0, rtol=0)


def test_mm_relu2_activation_rejects_other_rounding_points():
    a, b = _operands(7)
    with pytest.raises(ValueError, match="unknown GEMM activation"):
        mm(a, b, activation="gelu")
    with pytest.raises(ValueError, match="without bias"):
        mm(a, b, activation="relu2", bias=torch.zeros(_N, device="cuda").bfloat16())


def test_decode_gemm_relu2_warmup_compiles_every_row_bucket():
    a, b = _operands(512)

    def run(rows):
        if supports_gluon_mm_a16w16_decode_gfx950(rows, _N, _K):
            _decode(a[:rows], b, relu2_epilogue=True)

    # warm_variants compiles every bucket's relu2 binary, so no row count of
    # a served batch compiles one.
    counters = zeroed_state(
        gluon_mm_a16w16_decode_num_counters_gfx950(7, _N, _K),
        dtype=torch.int32,
        device=a.device,
    )
    assert_warmup_covers(
        (gluon_mm_a16w16_medium_gfx950,),
        lambda: launch_gluon_mm_a16w16_decode_gfx950(
            a[:7],
            b,
            torch.bfloat16,
            counters=counters,
            relu2=True,
            warm_variants=True,
        ),
        run,
        (2, 5, 7, 8, 9, 14, 16, 21, 28, 32, 257, 300, 448, 512),
    )


def test_skinny_gemm_compile_covers_the_relu2_reduce():
    a, b = _operands(160)
    gluon_mm_a16w16_skinny_reduce_gfx950.device_caches.clear()
    compile_gluon_mm_a16w16_skinny_gfx950(b)
    with assert_no_triton_compile(gluon_mm_a16w16_skinny_reduce_gfx950):
        for rows in (33, 56, 112, 160):
            launch_gluon_mm_a16w16_skinny_gfx950(a[:rows], b, relu2=True, out=None)
