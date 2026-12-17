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

"""The post-attention half of one Ergo decode layer on one rank of eight, as
one persistent launch.

Rank ``r`` owns hidden columns ``1024 r ..``: it keeps that slice of the FP32
residual. Attention runs on the regular path before the launch; the launch
reads its output ``z`` (the rank's 8 heads, BF16 ``[rows, 1024]``) and
writes the next layer's input ``a_out`` (BF16 whole rows) for the next
layer's attention. The stages, in plan order (see each module):

* oproj: the rank's o_proj slice, BF16 partials put to their owners' ``red``
  (:mod:`oproj`);
* bnd1, bnd2: AR1, the post-attention norm, the gated residual and the FFN
  input norm; the FFN input goes to every rank's ``xin`` (:mod:`attn_boundary`);
* router, topk: the replicated router and the top-8 of every row (:mod:`route`);
* shu, sha, shd: the TP8 shared expert; its FP32 partial goes to the owners'
  ``red2``, kind 0 (:mod:`shared`);
* the EP8 routed experts; their FP32 local sum goes to the owners' ``red2``,
  kind 1 (:mod:`experts`);
* fb1, fb2, fb3: AR2 and AR3, the shared norm, the post-FFN norm, the gated
  residual (``h_out``) and the next layer's input norm; xout copies every
  rank's part of the next input into ``a_out`` (:mod:`ffn_boundary`).

The peer regions' copy of a launch is ``layer & 1``. Every Ergo layer
launches (64, an even count), so the copy alternates from one launch to the
next, across steps too.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass

import torch
from tokenspeed_kernel_amd._extern import extern_compile_options
from tokenspeed_kernel_amd._triton import gl, gluon
from tokenspeed_kernel_amd.ops.gfx950.monokernel import (
    code_warm,
    mailbox,
    schedule,
    stuck,
    trace,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.ergo import (
    attn_boundary,
    experts,
    ffn_boundary,
    oproj,
    route,
    shared,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.ergo.dims import (
    ATTN,
    EXPERT_INTER,
    EXPERTS,
    HIDDEN,
    LOCAL_EXPERTS,
    OWNED,
    WORLD,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import (
    DEFAULT_POLL_CHECK,
    DEFAULT_POLL_TIMEOUT_SHIFT,
    Plan,
    Stage,
)

# The launch's grid (CTAs, one per compute unit) and waves a CTA.
GRID = 256
WAVES = 8
MAX_ROWS = 16
# Rows of a launch's stuck-poll record buffer: a record per wave, then the
# header.
STUCK_ROWS = stuck.buffer_rows(GRID, WAVES)
# CTAs 0 .. CODE_TASKS - 1 first read the launch's own code into the L2s
# (code_warm.py): 8 tasks on each XCD. The experts' weight streams would
# evict it from the L2 otherwise, and every later stage would first wait on
# its instructions.
CODE_TASKS = 64

# The first placement: each stage's task 0. The boundary tasks (8 a row)
# start past o_proj's 128 CTAs, so their polls do not wait behind o_proj's
# weight streams; the router and the shared expert's up projection then
# issue their weight loads on o_proj's CTAs while the boundary runs.
BASES = {
    "oproj": 0,
    "bnd": 128,
    "router": 0,
    "topk": 128,
    "shared": 0,
    "experts": 0,
    "fb": 128,
    "xout": 0,
}


# A plan is immutable; the launcher asks for it on every launch.
@functools.cache
def layer_plan(
    *,
    rows: int,
    chain: int,
    check_parity: bool,
    poll_check: int = DEFAULT_POLL_CHECK,
    poll_timeout_shift: int = DEFAULT_POLL_TIMEOUT_SHIFT,
) -> Plan:
    """The plan of the post-attention half for ``rows`` token rows: requests
    of ``chain`` tokens each, 1 for decode, ``k + 1`` for a speculative
    verify of ``k`` draft tokens. Sliding and global layers share it: their
    post-attention halves are the same.

    ``check_parity``: the scratch keeps the last launch's parity
    (``Mailbox.check_parity``). ``poll_check`` and ``poll_timeout_shift``
    select the plan's poll bound; omission uses the production bound."""
    if not 1 <= rows <= MAX_ROWS or rows % chain:
        raise ValueError(
            f"a launch serves 1 to {MAX_ROWS} rows of requests of {chain}, got {rows}"
        )
    # red and red2 are declared once: o_proj and the attention boundary
    # share red, the shared expert, the experts and the FFN boundary red2.
    regions = (
        oproj.regions()
        + tuple(r for r in attn_boundary.regions() if r[0] != "red")
        + route.regions()
        + tuple(r for r in shared.regions() if r[0] != "red2")
        + tuple(r for r in experts.regions() if r[0] != "red2")
        + ffn_boundary.regions()
        + ((("parity", 1),) if check_parity else ())
    )
    stages = (
        (Stage("code", CODE_TASKS, 0),)
        + oproj.stages(BASES["oproj"])
        + attn_boundary.stages({"bnd": BASES["bnd"]}, rows)
        + route.stages(BASES["router"], BASES["topk"], rows)
        + shared.stages(BASES["shared"], rows)
        + experts.stages({"experts": BASES["experts"]}, rows)
        + ffn_boundary.stages({"fb": BASES["fb"]}, rows)
        + ffn_boundary.xout_stages(BASES["xout"], rows)
    )
    peers = tuple(
        dict.fromkeys(
            attn_boundary.PEERS + shared.PEERS + experts.PEERS + ffn_boundary.PEERS
        )
    )
    return Plan(
        grid=GRID,
        stages=stages,
        regions=regions,
        rows=rows,
        chain=chain,
        world=int(WORLD),
        peers=peers,
        flags=attn_boundary.FLAGS + ffn_boundary.FLAGS,
        poll_check=poll_check,
        poll_timeout_shift=poll_timeout_shift,
    )


@gluon.jit(do_not_specialize=("layer", "code_offset", "code_quads"))
def gluon_ergo_layer_gfx950(
    scratch,
    step,
    layer,
    bases,
    code_offset,
    code_quads,
    attn_ops,
    route_ops,
    scaling,
    shared_ops,
    expert_ops,
    ffn_ops,
    trace_buf,
    stuck_rec,
    PLAN: gl.constexpr,
    RANK: gl.constexpr,
    CHECK_PARITY: gl.constexpr,
):
    """The post-attention half of one decode step of one layer on rank
    ``RANK``.

    ``attn_ops``: (o_proj tiles, ``z``, residual slice ``h``, post-attention
    gain, the gate's branch and stream coefficients, FFN-input gain).
    ``route_ops``: (router tiles, router bias); ``scaling``: the routed
    scaling factor. ``shared_ops``: (shared up tiles, shared down tiles).
    ``expert_ops``: (up, up scales, down, down scales, per-expert gains) of
    the rank's 32 experts (:func:`pack_layer`).
    ``ffn_ops``: (residual output ``h_out``, shared-norm gain, post-FFN gain,
    the gate's branch and stream coefficients, next input gain, ``a_out``).
    Every gain and coefficient holds the rank's owned columns.
    ``code_offset``, ``code_quads``: this binary's ``code_warm.text_range``.
    """
    table = trace.allocate(trace_buf)
    peers = mailbox.load_peers(bases, RANK, layer & 1, WORLD)
    mb = mailbox.Mailbox(
        scratch, mailbox.launch_tag(step, layer), PLAN, table, peers, stuck_rec
    )
    if CHECK_PARITY:
        if gl.program_id(0) == 0:
            mb.check_parity(layer & 1)
    task, active = schedule.stage_task(PLAN, "code")
    if active:
        code_warm.code_warm_stage(
            mb,
            task,
            schedule.stage_tasks(PLAN, "code"),
            scratch,
            code_offset,
            code_quads,
            "code",
        )
    w_o, z, h, post_gain, branch_coef, stream_coef, ffn_gain = attn_ops
    task, active = schedule.stage_task(PLAN, "oproj")
    if active:
        oproj.oproj_stage(mb, task, w_o, z, RANK, "oproj")
    task, active = schedule.stage_task(PLAN, "bnd1")
    if active:
        attn_boundary.boundary_stages(
            mb, task, h, post_gain, branch_coef, stream_coef, ffn_gain, RANK
        )
    w_router, router_bias = route_ops
    task, active = schedule.stage_task(PLAN, "router")
    if active:
        route.router_stage(mb, task, w_router, "router")
    task, active = schedule.stage_task(PLAN, "topk")
    if active:
        route.topk_stage(mb, task, router_bias, scaling, "topk")
    w_up, w_down = shared_ops
    task, active = schedule.stage_task(PLAN, "shu")
    if active:
        shared.shu_stage(mb, task, w_up, "shu")
    task, active = schedule.stage_task(PLAN, "sha")
    if active:
        shared.sha_stage(mb, task, "sha")
    task, active = schedule.stage_task(PLAN, "shd")
    if active:
        shared.shd_stage(mb, task, w_down, RANK, "shd")
    w_up_e, s_up_e, w_down_e, s_down_e, expert_gain = expert_ops
    experts.up_stage(mb, w_up_e, s_up_e, RANK)
    experts.down_stage(mb, w_down_e, s_down_e, RANK)
    experts.combine_stage(mb, expert_gain, RANK)
    h_out, shared_gain, post_gain2, branch_coef2, stream_coef2, next_gain, a_out = (
        ffn_ops
    )
    task, active = schedule.stage_task(PLAN, "fb1")
    if active:
        ffn_boundary.boundary_stages(
            mb,
            task,
            h_out,
            shared_gain,
            post_gain2,
            branch_coef2,
            stream_coef2,
            next_gain,
            RANK,
        )
    task, active = schedule.stage_task(PLAN, "xout")
    if active:
        ffn_boundary.xout_stage(mb, task, a_out, "xout")
    trace.flush(table, trace_buf)


@dataclass(frozen=True)
class LayerWeights:
    """One layer's operands on one rank, packed once after loading
    (:func:`pack_layer`). Gains and gate coefficients hold the rank's owned
    columns, FP32 ``[1024]``."""

    rank: int
    oproj: torch.Tensor
    post_attn_gain: torch.Tensor
    attn_branch: torch.Tensor
    attn_stream: torch.Tensor
    ffn_gain: torch.Tensor
    router: torch.Tensor
    router_bias: torch.Tensor
    routed_scaling: float
    shared_up: torch.Tensor
    shared_down: torch.Tensor
    experts: tuple[torch.Tensor, ...]
    shared_gain: torch.Tensor
    post_ffn_gain: torch.Tensor
    ffn_branch: torch.Tensor
    ffn_stream: torch.Tensor


def _owned(rank: int, t: torch.Tensor, name: str) -> torch.Tensor:
    if t.dtype != torch.float32 or t.shape != (int(HIDDEN),):
        raise ValueError(f"{name}: FP32 [{int(HIDDEN)}]")
    owned = int(OWNED)
    return t[rank * owned : (rank + 1) * owned].contiguous()


def pack_layer(
    *,
    rank: int,
    o_proj: torch.Tensor,
    post_attn_gain: torch.Tensor,
    attn_branch: torch.Tensor,
    attn_stream: torch.Tensor,
    ffn_gain: torch.Tensor,
    router: torch.Tensor,
    router_bias: torch.Tensor,
    routed_scaling: float,
    shared_up: torch.Tensor,
    shared_down: torch.Tensor,
    expert_up: torch.Tensor,
    expert_up_scale: torch.Tensor,
    expert_down: torch.Tensor,
    expert_down_scale: torch.Tensor,
    expert_gain: torch.Tensor,
    shared_gain: torch.Tensor,
    post_ffn_gain: torch.Tensor,
    ffn_branch: torch.Tensor,
    ffn_stream: torch.Tensor,
) -> LayerWeights:
    """Pack one layer of rank ``rank`` from the regular path's tensors.

    Args:
        o_proj: BF16 ``[8192, 1024]``, the rank's o_proj (its input columns).
        post_attn_gain, attn_branch, attn_stream, ffn_gain: FP32 ``[8192]``,
            what the regular path passes to ``rms_norm_gated_residual`` at the
            attention boundary (post-attention gain, the gate's branch and
            stream coefficients, the FFN-input gain).
        router: BF16 ``[256, 8192]``, the router weight; router_bias: FP32
            ``[256]``; routed_scaling: the routed scaling factor.
        shared_up: BF16 ``[1024, 8192]``, the rank's shared up projection;
            shared_down: BF16 ``[8192, 1024]``, its shared down projection.
        expert_up, expert_up_scale: The rank's 32 experts' MXFP4 up
            projections, uint8 ``[32, 4096, 4096]`` (two values a byte) and
            their E8M0 scales ``[32, 4096, 256]``, in checkpoint layout (read
            in place).
        expert_down, expert_down_scale: Their down projections, uint8
            ``[32, 8192, 2048]``, and scales ``[32, 8192, 128]``.
        expert_gain: FP32 ``[32, 8192]``, the rank's experts' output-norm
            gains.
        shared_gain, post_ffn_gain, ffn_branch, ffn_stream: FP32 ``[8192]``,
            what the regular path passes to ``rms_norm_gated_residual`` at
            the FFN boundary (shared-norm gain, post-FFN gain, the gate's
            coefficients).
    """
    from tokenspeed_kernel_amd.ops.gfx950.monokernel.weights import bf16_tiles

    hidden, owned = int(HIDDEN), int(OWNED)
    for name, t, shape in (
        ("o_proj", o_proj, (hidden, int(ATTN))),
        ("router", router, (int(EXPERTS), hidden)),
        ("shared_up", shared_up, (owned, hidden)),
        ("shared_down", shared_down, (hidden, owned)),
    ):
        if t.dtype != torch.bfloat16 or t.shape != shape:
            raise ValueError(f"{name}: BF16 {list(shape)}")
    if router_bias.dtype != torch.float32 or router_bias.shape != (int(EXPERTS),):
        raise ValueError(f"router_bias: FP32 [{int(EXPERTS)}]")
    local, inter = int(LOCAL_EXPERTS), int(EXPERT_INTER)
    for name, t, dtype, shape in (
        ("expert_up", expert_up, torch.uint8, (local, inter, hidden // 2)),
        ("expert_up_scale", expert_up_scale, torch.uint8, (local, inter, hidden // 32)),
        ("expert_down", expert_down, torch.uint8, (local, hidden, inter // 2)),
        (
            "expert_down_scale",
            expert_down_scale,
            torch.uint8,
            (local, hidden, inter // 32),
        ),
        ("expert_gain", expert_gain, torch.float32, (local, hidden)),
    ):
        if t.dtype != dtype or t.shape != shape or not t.is_contiguous():
            raise ValueError(f"{name}: contiguous {dtype} {list(shape)}")
    return LayerWeights(
        rank=rank,
        oproj=bf16_tiles(o_proj),
        post_attn_gain=_owned(rank, post_attn_gain, "post_attn_gain"),
        attn_branch=_owned(rank, attn_branch, "attn_branch"),
        attn_stream=_owned(rank, attn_stream, "attn_stream"),
        ffn_gain=_owned(rank, ffn_gain, "ffn_gain"),
        router=bf16_tiles(router),
        router_bias=router_bias.contiguous(),
        routed_scaling=float(routed_scaling),
        shared_up=bf16_tiles(shared_up),
        shared_down=bf16_tiles(shared_down),
        experts=(
            expert_up,
            expert_up_scale,
            expert_down,
            expert_down_scale,
            expert_gain,
        ),
        shared_gain=_owned(rank, shared_gain, "shared_gain"),
        post_ffn_gain=_owned(rank, post_ffn_gain, "post_ffn_gain"),
        ffn_branch=_owned(rank, ffn_branch, "ffn_branch"),
        ffn_stream=_owned(rank, ffn_stream, "ffn_stream"),
    )


def launch_gluon_ergo_layer_gfx950(
    weights: LayerWeights,
    *,
    z: torch.Tensor,
    h: torch.Tensor,
    h_out: torch.Tensor,
    a_out: torch.Tensor,
    next_gain: torch.Tensor,
    scratch: torch.Tensor,
    step: torch.Tensor,
    peer_bases: torch.Tensor,
    layer: int,
    chain: int,
    trace_buf,
    stuck_rec,
    check_parity: bool,
    compile_only: bool,
) -> None:
    """The post-attention half of one decode step of a packed layer for the
    rows of one or more requests of ``chain`` tokens each. The row count
    ``rows`` comes from ``z``; ``rows`` and ``chain`` select the plan.

    Args:
        weights: From :func:`pack_layer`.
        z: BF16 ``[rows, 1024]``, the rank's attention output (o_proj input).
        h: FP32 ``[rows, 1024]``, the owned residual columns before the layer.
        h_out: FP32 ``[rows, 1024]``, the owned residual columns after it.
        a_out: BF16 ``[rows, 8192]``, the next layer's input: the residual
            after the layer, normed with ``next_gain`` (whole rows).
        next_gain: FP32 ``[1024]``, the owned columns of the next layer's
            input-norm gain (the final norm's after the last layer).
        scratch: int64 mailbox pairs on the Iris symmetric heap, at least
            ``layer_plan(...).scratch_pairs``.
        step: int32 ``[1]``, the step counter (it moves once a forward).
        peer_bases: int64 ``[8]``, the heap bases of the group's ranks.
        layer: The decoder layer index (the tag and the peer copy).
        chain: Tokens a request: 1 for decode, ``k + 1`` for a verify.
        trace_buf: None, or a trace buffer (``trace.py``).
        stuck_rec: None, or a host-visible ``int64 [STUCK_ROWS,
            mailbox.STUCK_WORDS]`` stuck-poll record buffer.
        check_parity: Trap when this launch's parity (``layer & 1``) repeats
            the last launch's on this rank (tests and benches).
        compile_only: Only compile the launch for these operands. A rank's
            launch polls its peers for about a minute before it traps, so the
            ranks compile before any of them launches.
    """
    rows = z.shape[0] if z.dim() == 2 else 0
    owned, hidden = int(OWNED), int(HIDDEN)
    if (
        z.dtype != torch.bfloat16
        or z.shape != (rows, int(ATTN))
        or not z.is_contiguous()
    ):
        raise ValueError(f"z: contiguous BF16 [rows, {int(ATTN)}]")
    # The launch reads h while other CTAs already write h_out.
    if (
        h.dtype != torch.float32
        or h.shape != (rows, owned)
        or not h.is_contiguous()
        or h.data_ptr() == h_out.data_ptr()
    ):
        raise ValueError(
            f"h: contiguous FP32 [rows, {owned}] that does not alias h_out"
        )
    if (
        h_out.dtype != torch.float32
        or h_out.shape != (rows, owned)
        or not h_out.is_contiguous()
    ):
        raise ValueError(f"h_out: contiguous FP32 [rows, {owned}]")
    if (
        a_out.dtype != torch.bfloat16
        or a_out.shape != (rows, hidden)
        or not a_out.is_contiguous()
    ):
        raise ValueError(f"a_out: contiguous BF16 [rows, {hidden}]")
    if (
        next_gain.dtype != torch.float32
        or next_gain.shape != (owned,)
        or not next_gain.is_contiguous()
    ):
        raise ValueError(f"next_gain: contiguous FP32 [{owned}]")
    if stuck_rec is not None and stuck_rec.shape[0] < STUCK_ROWS:
        raise ValueError(f"stuck_rec: int64 [>= {STUCK_ROWS}, STUCK_WORDS]")
    plan = layer_plan(rows=rows, chain=chain, check_parity=check_parity)
    if scratch.dtype != torch.int64 or scratch.numel() < plan.scratch_pairs:
        raise ValueError(f"scratch: int64 [>= {plan.scratch_pairs}]")
    w = weights

    def args(code: tuple[int, int]) -> tuple:
        return (
            scratch,
            step,
            layer,
            peer_bases,
            *code,
            (w.oproj, z, h, w.post_attn_gain, w.attn_branch, w.attn_stream, w.ffn_gain),
            (w.router, w.router_bias),
            w.routed_scaling,
            (w.shared_up, w.shared_down),
            w.experts,
            (
                h_out,
                w.shared_gain,
                w.post_ffn_gain,
                w.ffn_branch,
                w.ffn_stream,
                next_gain,
                a_out,
            ),
            trace_buf,
            stuck_rec,
            plan.key,
            w.rank,
            check_parity,
        )

    kernel = gluon_ergo_layer_gfx950.warmup(
        *args((0, 0)), num_warps=WAVES, grid=(plan.grid,), **extern_compile_options()
    )
    if compile_only:
        return
    # The code range is a runtime argument: the same binary.
    gluon_ergo_layer_gfx950[(plan.grid,)](
        *args(code_warm.text_range(kernel)),
        num_warps=WAVES,
        **extern_compile_options(),
    )


__all__ = [
    "BASES",
    "GRID",
    "LayerWeights",
    "MAX_ROWS",
    "STUCK_ROWS",
    "WAVES",
    "gluon_ergo_layer_gfx950",
    "launch_gluon_ergo_layer_gfx950",
    "layer_plan",
    "pack_layer",
]
