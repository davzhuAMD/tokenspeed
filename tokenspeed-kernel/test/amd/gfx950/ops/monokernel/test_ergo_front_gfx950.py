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

"""The next layer's attention front of Ergo's back launch, on one GPU,
against the regular path bit for bit.

The qkv stage (with each head's steps in its last task) runs alone, the FFN boundary's next input ``xnext``
and its flags filled by the host as the eight ranks' fb3 tasks would. q, k
and v must equal the regular path's: the QKV projection ``mm`` (the decode
GEMM that serves it at these rows) and the prologue's per-head norm and RoPE
(``qk_norm_rope``), with ``torch.equal``. With the cache write (``KV``) the
key and value rows must land in the next layer's cache slots as the
prologue's store puts them, and nothing else in the cache may change. Under
a unit-scale FP8 cache with an FP8 query the query and the cache must hold
the bytes the regular path's prologue (``gqa_prologue``) gives them.
"""

from __future__ import annotations

import pytest
import torch
from utils import assert_no_triton_compile, is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

from monokernel_testing import fill, fill_words  # noqa: E402
from tokenspeed_kernel.ops.attention.prologue import (  # noqa: E402
    gqa_prologue,
    qk_norm_rope,
)
from tokenspeed_kernel.ops.attention.prologue.types import (  # noqa: E402
    HeadKVCache,
    HeadNorm,
    RopeStyle,
    Rotary,
)
from tokenspeed_kernel.ops.gemm import mm  # noqa: E402
from tokenspeed_kernel_amd._extern import extern_compile_options  # noqa: E402
from tokenspeed_kernel_amd._triton import gl, gluon  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16 import mm as gemm16  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.monokernel import mailbox, schedule  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.monokernel.ergo import (  # noqa: E402
    ffn_boundary,
    front,
    layer,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import (  # noqa: E402
    Plan,
    launch_tag,
)

WORLD, HIDDEN, HEAD_DIM, QKV, Q_WIDTH, EPS = 8, 8192, 128, 1280, 1024, 1e-12
POSITIONS = 4096
VERIFY_ROWS = 7
XNEXT_REGIONS = tuple(r for r in ffn_boundary.regions() if r[0] in ("xnext", "nflag"))


@gluon.jit
def front_kernel(
    scratch,
    step,
    bases,
    front_ops,
    PLAN: gl.constexpr,
    RANK: gl.constexpr,
    ROPE: gl.constexpr,
    NEOX: gl.constexpr,
    KV: gl.constexpr,
):
    peers = mailbox.load_peers(bases, RANK, gl.load(step) & 1, 8)
    mb = mailbox.Mailbox(scratch, mailbox.launch_tag(step, 0), PLAN, None, peers)
    task, active = schedule.stage_task(PLAN, "qkv")
    if active:
        front.qkv_stage(mb, task, front_ops, ROPE, NEOX, KV, "qkv")


def front_plan(rows: int) -> Plan:
    """qkv, the next input ``xnext`` and its flags and the shd
    tasks' done flags ``shdf`` filled by the host."""
    return Plan(
        grid=256,
        stages=front.stages(layer.BASES["qkv"]),
        regions=XNEXT_REGIONS + front.regions(),
        rows=rows,
        chain=VERIFY_ROWS if rows % VERIFY_ROWS == 0 else 1,
        external=("shdf", "xnext", "nflag"),
        world=WORLD,
        peers=("xnext", "nflag"),
        flags=("nflag",),
    )


def _fill_xnext(scratch: torch.Tensor, plan: Plan, x: torch.Tensor, step: int):
    """Publish BF16 rows ``x [rows, 8192]`` in ``xnext`` with every owner's
    flags raised, as the eight ranks' fb3 tasks would at ``step``, and raise
    the shd tasks' done flags (row 0's copy), as the shd stage would."""
    fill(
        scratch,
        plan,
        "shdf",
        torch.ones(
            dict(front.regions())["shdf"], dtype=torch.int32, device=scratch.device
        ),
        launch_tag(step, 0),
    )
    copy = step & 1
    flags = torch.ones(
        dict(XNEXT_REGIONS)["nflag"], dtype=torch.int32, device=scratch.device
    )
    for row in range(x.shape[0]):
        fill_words(
            scratch,
            plan,
            "xnext",
            x[row].contiguous().view(torch.int32),
            row=row,
            copy=copy,
        )
        fill(scratch, plan, "nflag", flags, launch_tag(step, 0), row=row, copy=copy)


def _rope_table(neox: bool) -> torch.Tensor:
    """An FP32 ``[positions, 128]`` RoPE table: cosines, then sines."""
    del neox  # the table is the same; the pairing differs
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, HEAD_DIM, 2).double() / HEAD_DIM))
    angles = torch.outer(torch.arange(POSITIONS).double(), inv_freq)
    return torch.cat((angles.cos().float(), angles.sin().float()), dim=-1).cuda()


def _inputs(rows: int, seed: int):
    g = torch.Generator().manual_seed(seed)
    x = (torch.randn(rows, HIDDEN, generator=g) * 2).to(torch.bfloat16).cuda()
    w = (torch.randn(QKV, HIDDEN, generator=g) / HIDDEN**0.5).to(torch.bfloat16).cuda()
    q_norm = (1 + 0.2 * torch.randn(HEAD_DIM, generator=g)).cuda()
    k_norm = (1 + 0.2 * torch.randn(HEAD_DIM, generator=g)).cuda()
    positions = torch.randint(0, POSITIONS, (rows,), generator=g).cuda()
    return x, w, q_norm, k_norm, positions


def _cache_ops(cache):
    """The heads stage's cache operands of ``(k_cache, v_cache, slots)``
    (``[pages, page_size, 1, 128]`` or ``[slots, 1, 128]``), or placeholders
    (not read) for ``None``."""
    if cache is None:
        p = torch.empty(1, dtype=torch.bfloat16, device="cuda")
        return (p, p, torch.zeros(1, dtype=torch.int64, device="cuda"), 1, 0, 0, 0, 0)
    k_cache, v_cache, slots = cache
    page_size = k_cache.shape[1] if k_cache.ndim == 4 else 1
    return (
        k_cache,
        v_cache,
        slots,
        page_size,
        k_cache.stride(0),
        k_cache.stride(-3),
        v_cache.stride(0),
        v_cache.stride(-3),
    )


def _run(
    rows: int,
    rope: bool,
    neox: bool,
    step: int,
    seed: int,
    query_dtype: torch.dtype,
    cache=None,
):
    """One launch of the front stages; returns (got q, k, v), (want q, k, v)
    and the regular path's (QKV projection, norm, rotary). The query comes in
    ``query_dtype`` (BF16, or FP8 with an FP8 cache; ``want`` q is BF16).
    ``cache``: ``(k_cache, v_cache, slots)`` the heads also write, or None."""
    plan = front_plan(rows)
    scratch = torch.zeros((plan.scratch_pairs,), dtype=torch.int64, device="cuda")
    bases = torch.full((WORLD,), scratch.data_ptr(), dtype=torch.int64, device="cuda")
    x, w, q_norm, k_norm, positions = _inputs(rows, seed)
    table = _rope_table(neox) if rope else None
    packed = layer.pack_front(
        qkv=w, q_norm=q_norm, k_norm=k_norm, cos_sin=table, neox=neox
    )
    q = torch.empty(rows, Q_WIDTH, dtype=query_dtype, device="cuda")
    k = torch.empty(rows, HEAD_DIM, dtype=torch.bfloat16, device="cuda")
    v = torch.empty(rows, HEAD_DIM, dtype=torch.bfloat16, device="cuda")
    _fill_xnext(scratch, plan, x, step)
    cos_sin = table if rope else q_norm
    front_kernel[(plan.grid,)](
        scratch,
        torch.full((1,), step, dtype=torch.int32, device="cuda"),
        bases,
        (
            packed.qkv,
            q_norm,
            k_norm,
            cos_sin,
            cos_sin.stride(0) if rope else 0,
            positions,
            q,
            k,
            v,
            *_cache_ops(cache),
        ),
        plan.key,
        3,
        rope,
        neox and rope,
        cache is not None,
        num_warps=8,
        **extern_compile_options(),
    )
    torch.cuda.synchronize()
    # The regular path: the QKV projection, then the prologue's head steps.
    qkv = mm(x, w)
    want_q, want_k, want_v = qkv.split((Q_WIDTH, HEAD_DIM, HEAD_DIM), dim=-1)
    norm = HeadNorm(
        q_norm, k_norm, 0.0, EPS, round_before_rope=True, batch_invariant=False
    )
    rotary = (
        Rotary(table, positions, RopeStyle.NEOX if neox else RopeStyle.GPTJ, None)
        if rope
        else None
    )
    want_q, want_k = qk_norm_rope(
        want_q.contiguous(),
        want_k.contiguous(),
        head_dim=HEAD_DIM,
        norm=norm,
        rotary=rotary,
    )
    return (
        (q, k, v),
        (want_q.reshape(rows, Q_WIDTH), want_k.reshape(rows, HEAD_DIM), want_v),
        (qkv, norm, rotary),
    )


def test_fold_rows_are_the_qkv_gemm_eight_way_split():
    """The rows the back launch folds at are those whose regular QKV GEMM
    splits K eight ways in 1024-wide slices, one MFMA chain each."""
    for rows in layer.FRONT_FOLD_ROWS:
        config = gemm16._choose_decode_config(rows, QKV, HIDDEN)
        assert config is not None, rows
        block_k, split_k = config[2], config[6]
        assert split_k == 8 and (HIDDEN // split_k) % block_k == 0, (rows, config)
    for rows in (4, 17, 28):
        config = gemm16._choose_decode_config(rows, QKV, HIDDEN)
        assert config is None or config[6] != 8, rows


@pytest.mark.parametrize("rows", [5, 7, 8, 14, 16])
@pytest.mark.parametrize("rope", [True, False])
def test_front_matches_the_regular_qkv_and_prologue(rows: int, rope: bool):
    """q, k and v of a sliding (GPT-J RoPE) or global (no RoPE) next layer,
    over two launches (both peer copies), bit for bit."""
    for launch in range(2):
        got, want, _ = _run(
            rows, rope, False, 7 + launch, 100 * rows + launch, torch.bfloat16
        )
        for name, a, b in zip("qkv", got, want):
            diff = a != b
            assert not diff.any(), (
                f"{name}: {int(diff.sum())} values differ, by up to "
                f"{(a.float() - b.float()).abs().max().item():.3g}"
            )


def test_front_neox_rotation_matches_the_prologue():
    got, want, _ = _run(VERIFY_ROWS, True, True, 9, 4242, torch.bfloat16)
    for name, a, b in zip("qkv", got, want):
        assert torch.equal(a, b), name


# Cache geometries: [slots, 1, 128]; [pages, 16, 1, 128]; and pages whose
# stride is not 16 rows (each page padded by a row), which only the page
# stride addresses right.
@pytest.mark.parametrize("page_size, pad", [(1, 0), (16, 0), (16, 1)])
@pytest.mark.parametrize("rope", [True, False])
def test_front_writes_the_next_layers_cache(page_size: int, pad: int, rope: bool):
    """With the cache write the key and value rows land in the next layer's
    cache slots (pages of ``page_size`` rows, the prologue's addressing),
    equal to k_out and v_out bit for bit; every other cache row keeps its
    bytes."""
    rows, pages = VERIFY_ROWS, 64
    g = torch.Generator().manual_seed(77 + page_size + pad)

    def cache():
        if page_size == 1:
            return (
                torch.randn(pages, 1, HEAD_DIM, generator=g).to(torch.bfloat16).cuda()
            )
        whole = torch.randn(pages, page_size + pad, 1, HEAD_DIM, generator=g)
        return whole.to(torch.bfloat16).cuda()[:, :page_size]

    k_cache, v_cache = cache(), cache()
    k_before, v_before = k_cache.clone(), v_cache.clone()
    total = pages * page_size
    slots = torch.randperm(total, generator=g)[:rows].cuda()
    got, want, _ = _run(
        rows, rope, False, 13, 99, torch.bfloat16, (k_cache, v_cache, slots)
    )
    for name, a, b in zip("qkv", got, want):
        assert torch.equal(a, b), name
    flat_k = k_cache.reshape(total, HEAD_DIM)
    flat_v = v_cache.reshape(total, HEAD_DIM)
    assert torch.equal(flat_k[slots], got[1]), "k rows in their slots"
    assert torch.equal(flat_v[slots], got[2]), "v rows in their slots"
    untouched = torch.ones(total, dtype=torch.bool, device="cuda")
    untouched[slots] = False
    assert torch.equal(flat_k[untouched], k_before.reshape(total, HEAD_DIM)[untouched])
    assert torch.equal(flat_v[untouched], v_before.reshape(total, HEAD_DIM)[untouched])


@pytest.mark.parametrize("page_size, pad", [(1, 0), (16, 1)])
@pytest.mark.parametrize("rope, neox", [(True, False), (True, True), (False, False)])
def test_front_writes_an_fp8_cache_as_the_prologue(
    page_size: int, pad: int, rope: bool, neox: bool
):
    """Under a unit-scale FP8 (E4M3) cache, whose decode reads FP8 queries,
    the query and the key and value rows round once to E4M3 as the regular
    path's prologue converts them: q and both caches (every row, written or
    not) equal the bytes ``gqa_prologue`` gives a copy of the caches from the
    regular QKV projection, with the query dtype FP8. k_out and v_out stay
    the BF16 rows."""
    fp8 = torch.float8_e4m3fn
    rows, pages = VERIFY_ROWS, 64
    g = torch.Generator().manual_seed(177 + page_size + pad + 2 * rope + neox)

    def cache():
        whole = torch.randn(pages, page_size + pad, 1, HEAD_DIM, generator=g)
        whole = whole.to(fp8).cuda()[:, :page_size]
        return whole.squeeze(1) if page_size == 1 else whole

    k_cache, v_cache = cache(), cache()
    k_want, v_want = k_cache.clone(), v_cache.clone()
    slots = torch.randperm(pages * page_size, generator=g)[:rows].cuda()
    got, want, (qkv, norm, rotary) = _run(
        rows, rope, neox, 15, 4343, fp8, (k_cache, v_cache, slots)
    )
    assert torch.equal(got[1], want[1]) and torch.equal(got[2], want[2]), "k/v out"
    q, k, v = qkv.split((Q_WIDTH, HEAD_DIM, HEAD_DIM), dim=-1)
    prologue = gqa_prologue(
        q.contiguous(),
        k.contiguous(),
        v.contiguous(),
        norm=norm,
        rotary=rotary,
        cache=HeadKVCache(k_want, v_want, None, slots),
        query_dtype=fp8,
        return_kv=False,
        solution=None,
        override=None,
    )
    for name, a, b in (
        ("q", got[0], prologue.q.reshape(rows, Q_WIDTH)),
        ("k_cache", k_cache, k_want),
        ("v_cache", v_cache, v_want),
    ):
        diff = a.view(torch.uint8) != b.view(torch.uint8)
        assert not diff.any(), f"{name}: {int(diff.sum())} bytes differ"


def test_front_relaunch_does_not_recompile():
    """New positions, inputs and steps reuse the binary."""
    _run(VERIFY_ROWS, True, False, 11, 1, torch.bfloat16)
    with assert_no_triton_compile(front_kernel):
        _run(VERIFY_ROWS, True, False, 12, 2, torch.bfloat16)
