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

"""Two decode GEMMs of one activation in one gfx950 launch (``mm_pair``).

Ergo's router (256 x 8192, FP32 logits) and its TP8 shared expert's up
projection (1024 x 8192, relu2 epilogue) read the same rows. One launch of
``gluon_mm_a16w16_decode_pair_gfx950`` must give each output the bits of its
own decode launch, and ``mm_pair`` must take it exactly where each ``mm``
alone selects the decode GEMM.
"""

from __future__ import annotations

import pytest
import torch
from utils import assert_warmup_covers, is_cdna4

if not is_cdna4():
    pytest.skip(
        "AMD CDNA4 is required for the gfx950 decode GEMM pair",
        allow_module_level=True,
    )

from tokenspeed_kernel.ops.gemm import _select_mm_pair, mm, mm_pair  # noqa: E402
from tokenspeed_kernel.workspace import zeroed_state  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.mm import (  # noqa: E402
    gluon_mm_a16w16_decode_num_counters_gfx950,
    gluon_mm_a16w16_decode_pair_gfx950,
    gluon_mm_a16w16_decode_pair_num_counters_gfx950,
    launch_gluon_mm_a16w16_decode_gfx950,
    launch_gluon_mm_a16w16_decode_pair_gfx950,
    supports_gluon_mm_a16w16_decode_pair_gfx950,
)

_K = 8192
_ROUTER, _SHARED_UP = 256, 1024


def _weights(seed: int):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    router = (
        torch.randn(_ROUTER, _K, device="cuda", generator=generator) / 64
    ).bfloat16()
    up = (
        torch.randn(_SHARED_UP, _K, device="cuda", generator=generator) / 64
    ).bfloat16()
    return router, up


def _rows(rows: int, seed: int) -> torch.Tensor:
    generator = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn(rows, _K, device="cuda", generator=generator).bfloat16()


def _decode(a, b, out_dtype, relu2):
    counters = zeroed_state(
        max(1, gluon_mm_a16w16_decode_num_counters_gfx950(a.shape[0], b.shape[0], _K)),
        dtype=torch.int32,
        device=a.device,
    )
    return launch_gluon_mm_a16w16_decode_gfx950(
        a, b, out_dtype, counters=counters, relu2=relu2
    )


def _pair(a, b0, b1, out_dtypes, relu2s, counters=None):
    if counters is None:
        counters = torch.zeros(
            max(
                1,
                gluon_mm_a16w16_decode_pair_num_counters_gfx950(
                    a.shape[0], b0.shape[0], b1.shape[0], _K
                ),
            ),
            dtype=torch.int32,
            device=a.device,
        )
    return launch_gluon_mm_a16w16_decode_pair_gfx950(
        a,
        b0,
        b1,
        *out_dtypes,
        relu2_0=relu2s[0],
        relu2_1=relu2s[1],
        counters=counters,
        warm_variants=False,
    )


# Every bucket pair the router and the shared up share: 5-8, 9-16 (the
# shared up remaps XCDs), 17-24 (router sub-bucket, shared up remaps) and
# 257-512 rows.
_PAIR_ROWS = [5, 7, 8, 9, 14, 16, 17, 21, 24, 257, 300, 448, 512]


@pytest.mark.parametrize("rows", _PAIR_ROWS)
def test_pair_launch_gives_each_gemm_its_own_bits(rows: int):
    router, up = _weights(rows)
    x = _rows(rows, rows + 1)
    assert supports_gluon_mm_a16w16_decode_pair_gfx950(rows, _ROUTER, _SHARED_UP, _K)
    counters = torch.zeros(
        max(
            1,
            gluon_mm_a16w16_decode_pair_num_counters_gfx950(
                rows, _ROUTER, _SHARED_UP, _K
            ),
        ),
        dtype=torch.int32,
        device="cuda",
    )
    for _ in range(2):
        logits, activated = _pair(
            x, router, up, (torch.float32, torch.bfloat16), (False, True), counters
        )
        torch.testing.assert_close(
            logits, _decode(x, router, torch.float32, False), atol=0, rtol=0
        )
        torch.testing.assert_close(
            activated, _decode(x, up, torch.bfloat16, True), atol=0, rtol=0
        )
        # The launch leaves its arrival counters zeroed for the next one.
        assert not bool(counters.any())


@pytest.mark.parametrize("rows", [9, 21, 448])
def test_pair_launch_in_either_order(rows: int):
    """The remapped shared up first, the router second (the second half's
    programs start on an XCD-aligned offset)."""
    router, up = _weights(rows + 7)
    x = _rows(rows, rows + 8)
    activated, logits = _pair(
        x, up, router, (torch.bfloat16, torch.float32), (True, False)
    )
    torch.testing.assert_close(
        logits, _decode(x, router, torch.float32, False), atol=0, rtol=0
    )
    torch.testing.assert_close(
        activated, _decode(x, up, torch.bfloat16, True), atol=0, rtol=0
    )


# Ergo's decode batches: 7 rows a request. The shared up takes the skinny
# GEMM at 33-160 rows and hipBLASLt at 161-256, and the router has no decode
# config at 25-32, so mm_pair runs two launches there.
@pytest.mark.parametrize(
    "rows,paired",
    [(7, True), (21, True), (28, False), (56, False), (224, False), (448, True)],
)
def test_mm_pair_takes_one_launch_where_both_gemms_are_the_decode_gemm(
    rows: int, paired: bool
):
    router, up = _weights(rows + 3)
    x = _rows(rows, rows + 4)
    out_dtypes = (torch.float32, torch.bfloat16)
    assert (_select_mm_pair(x, router, up, out_dtypes) is not None) == paired
    logits, activated = mm_pair(
        x, router, up, out_dtypes=out_dtypes, activations=(None, "relu2")
    )
    torch.testing.assert_close(
        logits, mm(x, router, out_dtype=torch.float32), atol=0, rtol=0
    )
    torch.testing.assert_close(activated, mm(x, up, activation="relu2"), atol=0, rtol=0)


def test_pair_warmup_compiles_every_bucket_pair():
    router, up = _weights(11)
    x = _rows(512, 12)
    counters = torch.zeros(4096, dtype=torch.int32, device="cuda")

    def run(rows):
        if supports_gluon_mm_a16w16_decode_pair_gfx950(rows, _ROUTER, _SHARED_UP, _K):
            _pair(
                x[:rows],
                router,
                up,
                (torch.float32, torch.bfloat16),
                (False, True),
                counters,
            )

    # The row count itself does not specialize: one binary per bucket pair.
    assert_warmup_covers(
        (gluon_mm_a16w16_decode_pair_gfx950,),
        lambda: launch_gluon_mm_a16w16_decode_pair_gfx950(
            x[:7],
            router,
            up,
            torch.float32,
            torch.bfloat16,
            relu2_0=False,
            relu2_1=True,
            counters=counters,
            warm_variants=True,
        ),
        run,
        (5, 7, 8, 9, 13, 16, 17, 21, 24, 257, 300, 448, 512),
    )
