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

"""GFX950 Gluon GQA prologue (``attention.gqa_prologue``, Ergo's decode prologue)."""

import dataclasses
import itertools

import pytest
import torch
from utils import (
    ARENA_DIM,
    ARENA_HKV,
    ARENA_HQ,
    ARENA_LARGE_SLOTS,
    ARENA_SMALL_SLOTS,
    ARENA_TOKENS,
    arena_caches,
    arena_slots,
    assert_no_triton_compile,
    assert_warmup_covers,
    is_cdna4,
    skip_without_arena_memory,
)

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

from attention_prologue_helpers import (  # noqa: E402
    BF16,
    FP8,
    assert_bytes_equal,
    cos_sin_cache,
    head_norm,
    poisoned,
    qkv,
    slots,
    split,
)
from tokenspeed_kernel.ops.attention.prologue import (  # noqa: E402
    HeadKVCache,
    HeadNorm,
    RopeStyle,
    Rotary,
    gqa_prologue,
)
from tokenspeed_kernel.ops.tuning import kernel_warmup  # noqa: E402
from tokenspeed_kernel.profiling import ShapeCapture  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.attention.gqa_prologue import (  # noqa: E402
    gluon_gqa_prologue_gfx950,
)

GLUON = "gluon_gqa_prologue_gfx950"
# Ergo's attention on one rank of eight: 8 query heads, 1 KV head, 128 wide.
ERGO = (8, 1, 128)


def _ergo_norm(dim: int, seed: int) -> HeadNorm:
    """FP32 per-head gains, rounded before the rotation, as Ergo's."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    weights = [torch.rand(dim, device="cuda", generator=g) + 0.5 for _ in range(2)]
    return HeadNorm(*weights, 0.0, 1e-12, round_before_rope=True, batch_invariant=False)


def _norm(kind: str | None, dim: int, seed: int) -> HeadNorm | None:
    if kind == "ergo":
        return _ergo_norm(dim, seed)
    if kind == "offset":
        return dataclasses.replace(head_norm(dim, 1.0, seed), round_before_rope=True)
    return None


def _run(
    solution,
    inputs,
    heads,
    norm,
    rotary,
    locations,
    total,
    paged,
    return_kv,
    cache_dtype=BF16,
):
    hq, hkv, dim = heads
    q, k, v = split(inputs.clone(), hq, hkv, dim)
    rows = (total // 16 + 1, 16) if paged else (total,)
    k_cache = poisoned((*rows, hkv, dim), cache_dtype)
    v_cache = poisoned((*rows, hkv, dim), cache_dtype)
    out = gqa_prologue(
        q,
        k,
        v,
        norm=norm,
        rotary=rotary,
        cache=HeadKVCache(k_cache, v_cache, None, locations),
        query_dtype=q.dtype,
        return_kv=return_kv,
        solution=solution,
        override=None,
    )
    produced = [out.q.flatten(1), k_cache, v_cache]
    if return_kv:
        produced += [out.k.flatten(1), out.v.flatten(1)]
    return produced


def _case(heads, tokens, style, norm_kind, seed, scale=1.0, offset=0):
    """Inputs of one request; ``offset`` leaves the position and slot vectors
    off 16-byte alignment, as slices of a batch do."""
    hq, hkv, dim = heads
    inputs = qkv(tokens, hq, hkv, dim, seed=seed) * scale
    norm = _norm(norm_kind, dim, seed + 1)
    g = torch.Generator(device="cuda").manual_seed(seed + 2)
    rotary = (
        None
        if style is None
        else Rotary(
            cos_sin_cache(dim, 8192),
            torch.randint(0, 8192, (offset + tokens,), device="cuda", generator=g)[
                offset:
            ],
            style,
            None,
        )
    )
    total = tokens + 37
    # Graph padding: the last row has no slot.
    locations = slots(offset + max(tokens - 1, 1), offset + total, seed + 3)[offset:]
    return inputs, norm, rotary, locations, offset + total


def _selected(heads, tokens, style, norm):
    """The kernel the public entry runs for an Ergo-shaped decode request."""
    inputs, _, rotary, locations, total = _case(heads, tokens, style, None, 1)
    capture = ShapeCapture.get()
    previous = capture.enabled
    capture.enabled = True
    capture.clear()
    try:
        _run(None, inputs, heads, norm, rotary, locations, total, True, False)
        (record,) = capture._records
    finally:
        capture.enabled = previous
        capture.clear()
    return record.kernel_name


@pytest.mark.parametrize("style", [RopeStyle.GPTJ, None])
@pytest.mark.parametrize("norm_kind", ["ergo", None])
def test_selects_gluon_for_ergo_prologues(style, norm_kind):
    assert _selected(ERGO, 7, style, _norm(norm_kind, 128, 1)) == GLUON


def test_declines_a_fused_norm():
    """A norm that rounds after the rotation sums its statistic in the
    Triton kernel's tile order, which the Gluon kernel does not reproduce."""
    norm = dataclasses.replace(_ergo_norm(128, 1), round_before_rope=False)
    assert _selected(ERGO, 7, RopeStyle.GPTJ, norm) != GLUON


@pytest.mark.parametrize(
    "heads, tokens",
    [(ERGO, t) for t in (1, 7, 28, 56, 112, 224, 448, 520)]
    + [((4, 2, 64), 7), ((4, 2, 64), 520), ((12, 2, 256), 7), ((12, 2, 256), 520)],
)
@pytest.mark.parametrize("style", [RopeStyle.GPTJ, RopeStyle.NEOX, None])
@pytest.mark.parametrize("norm_kind", ["ergo", "offset", None])
def test_matches_triton_bytes(heads, tokens, style, norm_kind):
    seed = tokens * 31 + heads[2]
    inputs, norm, rotary, locations, total = _case(
        heads, tokens, style, norm_kind, seed, scale=1.0 + seed % 7
    )
    for paged, return_kv in itertools.product((False, True), (False, True)):
        args = (heads, norm, rotary, locations, total, paged, return_kv)
        got = _run("gluon", inputs, *args)
        want = _run("triton", inputs, *args)
        for name, a, b in zip(("q", "k_cache", "v_cache", "k", "v"), got, want):
            assert_bytes_equal(a, b, name=f"{name} paged={paged} return_kv={return_kv}")


def test_fp8_cache_matches_triton_bytes():
    inputs, norm, rotary, locations, total = _case(ERGO, 56, RopeStyle.GPTJ, "ergo", 5)
    args = (ERGO, norm, rotary, locations, total, True, True, FP8)
    for name, a, b in zip(
        ("q", "k_cache", "v_cache", "k", "v"),
        _run("gluon", inputs, *args),
        _run("triton", inputs, *args),
    ):
        assert_bytes_equal(a, b, name=name)


def test_large_batches_keep_the_reduction_order():
    """A different summation order moves about one element in a million by a
    unit in the last place; 8192 tokens of nine heads expose it."""
    inputs, norm, rotary, locations, total = _case(
        ERGO, 8192, RopeStyle.GPTJ, "ergo", 11, scale=30.0
    )
    args = (ERGO, norm, rotary, locations, total, True, True)
    for name, a, b in zip(
        ("q", "k_cache", "v_cache", "k", "v"),
        _run("gluon", inputs, *args),
        _run("triton", inputs, *args),
    ):
        assert_bytes_equal(a, b, name=name)


def _run_ergo(tokens, return_kv, offset):
    inputs, norm, rotary, locations, total = _case(
        ERGO, tokens, RopeStyle.GPTJ, "ergo", tokens, offset=offset
    )
    _run(None, inputs, ERGO, norm, rotary, locations, total, True, return_kv)


def test_token_count_does_not_recompile():
    # One binary per token bucket (2 tokens a program up to 512, 8 above).
    for tokens in (1, 513):
        _run_ergo(tokens, False, 0)
    with assert_no_triton_compile(gluon_gqa_prologue_gfx950):
        for tokens in (2, 7, 16, 28, 56, 64, 112, 224, 448, 512, 1000, 2048):
            for offset in (0, 1):
                _run_ergo(tokens, False, offset)


def test_startup_warmup_covers_every_token_bucket():
    """One decode launch under startup warmup compiles the binaries of every
    token bucket, with and without returned keys (prefill)."""

    def warm():
        with kernel_warmup(enabled=True):
            _run_ergo(7, False, 0)

    assert_warmup_covers(
        [gluon_gqa_prologue_gfx950],
        warm,
        lambda case: _run_ergo(*case, 0),
        itertools.product((1, 7, 448, 513, 2048), (False, True)),
    )


# Serving sizes the KV arena after startup's warm-up; the kernel does not
# specialize the cache pointers, so a past-2-GiB arena reuses the small
# arena's binary, and its far rows (byte offsets past 2^31) land in place.
@pytest.mark.parametrize("ergo_steps", [False, True])
def test_large_arena_reuses_the_small_arenas_binary(ergo_steps):
    skip_without_arena_memory()
    q, k, v = split(
        qkv(ARENA_TOKENS, ARENA_HQ, ARENA_HKV, ARENA_DIM, seed=3),
        ARENA_HQ,
        ARENA_HKV,
        ARENA_DIM,
    )
    norm = _ergo_norm(ARENA_DIM, 4) if ergo_steps else None
    rotary = (
        Rotary(
            cos_sin_cache(ARENA_DIM),
            torch.arange(ARENA_TOKENS, device="cuda") + 5,
            RopeStyle.GPTJ,
            None,
        )
        if ergo_steps
        else None
    )

    def write(rows: int, first: int):
        k_cache, v_cache = arena_caches(rows)
        loc = arena_slots(first)
        gqa_prologue(
            q,
            k,
            v,
            norm=norm,
            rotary=rotary,
            cache=HeadKVCache(k_cache, v_cache, None, loc),
            query_dtype=q.dtype,
            return_kv=False,
            solution="gluon",
            override=None,
        )
        return k_cache[loc].clone(), v_cache[loc].clone()

    small = write(ARENA_SMALL_SLOTS, 0)
    with assert_no_triton_compile(gluon_gqa_prologue_gfx950):
        large = write(ARENA_LARGE_SLOTS, ARENA_LARGE_SLOTS - ARENA_SMALL_SLOTS)
    torch.cuda.synchronize()
    assert_bytes_equal(small[0], large[0], name="k_cache")
    assert_bytes_equal(small[1], large[1], name="v_cache")
