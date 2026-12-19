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
  kind 1 (:mod:`experts`; in the split's back launch :mod:`xroutes` and
  :mod:`handoff`);
* fb1, fb2, fb3: AR2 and AR3, the shared norm, the post-FFN norm, the gated
  residual (``h_out``) and the next layer's input norm; xout copies every
  rank's part of the next input into ``a_out`` (:mod:`ffn_boundary`).

The peer regions' copy of a launch is ``layer & 1``. Every Ergo layer
launches (64, an even count), so the copy alternates from one launch to the
next, across steps too.
"""

from __future__ import annotations

import dataclasses
import functools
from dataclasses import dataclass

import torch
from tokenspeed_kernel_amd._extern import extern_compile_options
from tokenspeed_kernel_amd._triton import gl, gluon
from tokenspeed_kernel_amd.ops.gfx950.moe.relu2_routes import (
    Relu2ScaleLayout,
    Relu2WeightLayout,
    project_relu2_moe_routes_gfx950,
    relu2_routes_block_rows,
    relu2_routes_weight_copies,
)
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
    front,
    handoff,
    oproj,
    route,
    shared,
    xroutes,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.ergo.dims import (
    ATTN,
    EXPERT_INTER,
    EXPERTS,
    HEAD_DIM,
    HIDDEN,
    KV_HEADS,
    LOCAL_EXPERTS,
    OWNED,
    Q_HEADS,
    TOP_K,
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
# The most rows of the split's launches (the served op): eight requests of a
# DSpark-6 verify (7 tokens each). Past 32 rows a task of the stages of 8
# column blocks or owners a row runs two of them (:func:`_blocks`), and past
# 16 the GEMV stages' MFMA rows are the rows themselves.
MAX_ROWS = 56
# The most rows of the single launch: its in-launch expert stages serve at
# most 16 (experts.MAX_ROWS).
LAYER_MAX_ROWS = experts.MAX_ROWS
# Rows of a launch's stuck-poll record buffer: a record per wave, then the
# header.
STUCK_ROWS = stuck.buffer_rows(GRID, WAVES)
# The row tiles of the split's expert projections, for every launch's
# routes (at most MAX_ROWS * 8): rplan builds their route table for them.
ROUTE_BLOCK_ROWS = gl.constexpr(relu2_routes_block_rows(MAX_ROWS * int(TOP_K)))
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
    # The split's hand-offs: the front's copies from CTA 0, its route table
    # on the last CTA (past the boundary's and top-8's tasks), the back's
    # puts from CTA 0.
    "copy": 0,
    "rplan": 255,
    "rsum": 0,
    # The split's back launch: shd's 128 tasks past rsum's.
    "shd": 128,
    # The next layer's front in the back launch: the qkv tasks on CTAs
    # 48-127, which at 7-14 rows hold only rsum tasks (or none) before them,
    # so they reach their task early and poll shd's flags there; each head's
    # last task runs the head's steps.
    "qkv": 48,
}

# The row counts whose back launch may fold the next layer's front: those
# whose regular QKV GEMM (gluon_mm_a16w16_medium_gfx950, the [1280, 8192]
# decode configs in gemm/fp16/mm.py) splits K eight ways in 1024-wide
# slices, one MFMA chain each, so the folded q, k and v are its bits. At 1-4
# rows another GEMM serves the projection; at 17-32 rows the decode config
# splits K four ways.
FRONT_FOLD_ROWS = frozenset(range(5, 17))

# The next layer's cache dtypes a folding launch writes: native BF16 and
# unit-scale FP8 (E4M3), as the GQA prologue's store converts them; a query
# in E4M3 goes with an E4M3 cache (FrontOutputs).
FRONT_CACHE_DTYPES = (torch.bfloat16, torch.float8_e4m3fn)


# The split's two plans lay the scratch out alike: the back launch reads
# what its front launch wrote (red2 kind 0, hp) at the same offsets, and a
# peer copy holds the values of one layer for both. The single launch's plan
# holds its in-launch experts' regions instead of the split's (xroutes).
def _regions(check_parity: bool, experts_stages: bool) -> tuple[tuple[str, int], ...]:
    # red and red2 are declared once: o_proj and the attention boundary
    # share red, the shared expert, the experts and the FFN boundary red2.
    expert_regions = (
        tuple(r for r in experts.regions() if r[0] != "red2") if experts_stages else ()
    )
    return (
        oproj.regions()
        + tuple(r for r in attn_boundary.regions() if r[0] != "red")
        + route.regions()
        + tuple(r for r in shared.regions() if r[0] != "red2")
        + expert_regions
        + ffn_boundary.regions()
        + front.regions()
        + (() if experts_stages else handoff.regions() + xroutes.regions(GRID))
        + ((("parity", 1),) if check_parity else ())
    )


def _plan(
    stages: tuple[Stage, ...],
    rows: int,
    chain: int,
    check_parity: bool,
    experts_stages: bool,
    external: tuple[str, ...],
    poll_check: int,
    poll_timeout_shift: int,
) -> Plan:
    max_rows = LAYER_MAX_ROWS if experts_stages else MAX_ROWS
    if not 1 <= rows <= max_rows or rows % chain:
        raise ValueError(
            f"a launch serves 1 to {max_rows} rows of requests of {chain}, got {rows}"
        )
    peers = tuple(
        dict.fromkeys(
            attn_boundary.PEERS + shared.PEERS + experts.PEERS + ffn_boundary.PEERS
        )
    )
    return Plan(
        grid=GRID,
        stages=((Stage("code", CODE_TASKS, 0),) + stages),
        regions=_regions(check_parity, experts_stages),
        rows=rows,
        chain=chain,
        external=external,
        world=int(WORLD),
        peers=peers,
        flags=attn_boundary.FLAGS + ffn_boundary.FLAGS,
        poll_check=poll_check,
        poll_timeout_shift=poll_timeout_shift,
    )


def _blocks(rows: int) -> int:
    """Column blocks (or owner ranks) a task of the boundaries and the
    copies, which split a row in 8: one, or two past 32 rows, so they run in
    one round of tasks and a row's blocks share one exchange. A block's
    arithmetic is the same either way."""
    return 1 if int(WORLD) * rows <= GRID else 2


def _attn_stages(rows: int) -> tuple[Stage, ...]:
    return (
        oproj.stages(BASES["oproj"])
        + attn_boundary.stages({"bnd": BASES["bnd"]}, rows, _blocks(rows))
        + route.stages(BASES["router"], BASES["topk"], rows)
    )


def _back_stages(rows: int) -> tuple[Stage, ...]:
    return ffn_boundary.stages(
        {"fb": BASES["fb"]}, rows, _blocks(rows)
    ) + ffn_boundary.xout_stages(BASES["xout"], rows, _blocks(rows))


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
    stages = (
        _attn_stages(rows)
        + shared.stages(BASES["shared"], rows)
        + experts.stages({"experts": BASES["experts"]}, rows)
        + _back_stages(rows)
    )
    return _plan(
        stages, rows, chain, check_parity, True, (), poll_check, poll_timeout_shift
    )


@functools.cache
def front_plan(
    *,
    rows: int,
    chain: int,
    check_parity: bool,
    poll_check: int = DEFAULT_POLL_CHECK,
    poll_timeout_shift: int = DEFAULT_POLL_TIMEOUT_SHIFT,
) -> Plan:
    """The split's front launch (see :func:`launch_gluon_ergo_layer_front_gfx950`):
    the stages up to the shared expert's up projection, then the FFN input
    copied out and the route table for the regular path's experts (a back
    launch that runs the projections itself reads the FFN input from
    ``xin``). The shared expert's down projection waits for the back launch:
    there it streams its weight beside rsum, here it would hold the front
    launch's end. Arguments as :func:`layer_plan`'s."""
    up_stages = tuple(
        s for s in shared.stages(BASES["shared"], rows) if s.name != "shd"
    )
    stages = (
        _attn_stages(rows)
        + up_stages
        + handoff.front_stages(BASES["copy"], BASES["rplan"], rows, _blocks(rows))
    )
    return _plan(
        stages, rows, chain, check_parity, False, (), poll_check, poll_timeout_shift
    )


@functools.cache
def back_plan(
    *,
    rows: int,
    chain: int,
    check_parity: bool,
    fold_front: bool,
    experts_in_launch: bool,
    poll_check: int = DEFAULT_POLL_CHECK,
    poll_timeout_shift: int = DEFAULT_POLL_TIMEOUT_SHIFT,
) -> Plan:
    """The split's back launch (see :func:`launch_gluon_ergo_layer_back_gfx950`):
    the routed local sum of the experts' routes put to its owners, then the
    FFN boundary. It reads the front launch's ``red2`` kind 0 and ``hp``.
    ``check_parity`` lays the scratch out as the front plan does (the back
    launch shares the front launch's peer copy and checks no parity itself).

    ``fold_front``: the launch ends with the next layer's attention front
    (:mod:`front`) instead of copying the next input to ``a_out`` (xout);
    only at :data:`FRONT_FOLD_ROWS`.

    ``experts_in_launch``: the launch starts with the rank's expert
    projections (:mod:`xroutes`), which rsum then waits for, instead of
    reading the routes of the regular projections' launches."""
    if fold_front and rows not in FRONT_FOLD_ROWS:
        raise ValueError(
            f"the back launch folds the next layer's front at "
            f"{min(FRONT_FOLD_ROWS)}-{max(FRONT_FOLD_ROWS)} rows, not {rows}"
        )
    tail = (
        front.stages(BASES["qkv"])
        if fold_front
        else ffn_boundary.xout_stages(BASES["xout"], rows, _blocks(rows))
    )
    (shd,) = shared.down_stages(BASES["shd"])
    if fold_front:
        # Each shd task raises its done flag for the front's qkv tasks.
        shd = dataclasses.replace(shd, writes=shd.writes + ("shdf",))
    (rsum,) = handoff.back_stages(BASES["rsum"], rows)
    experts_stages = ()
    external = ("hp", "sh", "route")
    if experts_in_launch:
        experts_stages = xroutes.stages(GRID)
        # rsum waits for every CTA's down projections.
        rsum = dataclasses.replace(rsum, reads=rsum.reads + ("xdnd",))
        # xup's flags come from the front launch (the same tag).
        external += ("xflag", "rplf")
    stages = (
        experts_stages
        + (shd, rsum)
        + ffn_boundary.stages({"fb": BASES["fb"]}, rows, _blocks(rows))
        + tail
    )
    return _plan(
        stages,
        rows,
        chain,
        check_parity,
        False,
        external,
        poll_check,
        poll_timeout_shift,
    )


@functools.cache
def fused_plan(
    *,
    rows: int,
    chain: int,
    check_parity: bool,
    fold_front: bool,
    poll_check: int = DEFAULT_POLL_CHECK,
    poll_timeout_shift: int = DEFAULT_POLL_TIMEOUT_SHIFT,
) -> Plan:
    """The half as one launch with the rank's expert projections in it
    (see :func:`launch_gluon_ergo_layer_fused_gfx950`): the front launch's
    stages up to the shared expert's up projection and rplan's route table,
    the projections (:mod:`xroutes`, which wait for the FFN input in ``xin``
    and for the table), then the back launch's stages. It lays the scratch
    out as the split's plans do. Arguments as :func:`back_plan`'s."""
    if fold_front and rows not in FRONT_FOLD_ROWS:
        raise ValueError(
            f"the launch folds the next layer's front at "
            f"{min(FRONT_FOLD_ROWS)}-{max(FRONT_FOLD_ROWS)} rows, not {rows}"
        )
    up_stages = tuple(
        s for s in shared.stages(BASES["shared"], rows) if s.name != "shd"
    )
    (rplan,) = tuple(
        s
        for s in handoff.front_stages(BASES["copy"], BASES["rplan"], rows, 1)
        if s.name == "rplan"
    )
    tail = (
        front.stages(BASES["qkv"])
        if fold_front
        else ffn_boundary.xout_stages(BASES["xout"], rows, _blocks(rows))
    )
    (shd,) = shared.down_stages(BASES["shd"])
    if fold_front:
        shd = dataclasses.replace(shd, writes=shd.writes + ("shdf",))
    (rsum,) = handoff.back_stages(BASES["rsum"], rows)
    rsum = dataclasses.replace(rsum, reads=rsum.reads + ("xdnd",))
    stages = (
        _attn_stages(rows)
        + up_stages
        + (rplan,)
        + xroutes.stages(GRID)
        + (shd, rsum)
        + ffn_boundary.stages({"fb": BASES["fb"]}, rows, _blocks(rows))
        + tail
    )
    return _plan(
        stages, rows, chain, check_parity, False, (), poll_check, poll_timeout_shift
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
    split_ops,
    front_ops,
    trace_buf,
    stuck_rec,
    PLAN: gl.constexpr,
    RANK: gl.constexpr,
    CHECK_PARITY: gl.constexpr,
    EXPERT_SCALE_TILES: gl.constexpr,
    FRONT_ROPE: gl.constexpr,
    FRONT_NEOX: gl.constexpr,
    FRONT_KV: gl.constexpr,
):
    """The post-attention half of one decode step of one layer on rank
    ``RANK``, or the part of it in ``PLAN``: the whole half
    (:func:`layer_plan`), or the split's front or back launch
    (:func:`front_plan`, :func:`back_plan`). The operands of the stages that
    ``PLAN`` lacks are not read.

    ``attn_ops``: (o_proj tiles, ``z``, residual slice ``h``, post-attention
    gain, the gate's branch and stream coefficients, FFN-input gain).
    ``route_ops``: (router tiles, router bias); ``scaling``: the routed
    scaling factor. ``shared_ops``: (shared up tiles, shared down tiles).
    ``expert_ops``: (up, up scales, down, down scales, per-expert gains) of
    the rank's 32 experts (:func:`pack_layer`); with ``EXPERT_SCALE_TILES``
    the scales are in Relu2ScaleLayout.TILES order.
    ``ffn_ops``: (residual output ``h_out``, shared-norm gain, post-FFN gain,
    the gate's branch and stream coefficients, next input gain, ``a_out``).
    Every gain and coefficient holds the rank's owned columns.
    ``split_ops``: the split's hand-offs (``x_out``, ``routes``,
    ``sorted_routes``, ``expert_starts``, ``tile_ends``, ``activated``;
    :mod:`handoff`, :mod:`xroutes`). The
    in-launch projections (:mod:`xroutes`) read ``expert_ops``' weights in
    ``Relu2WeightLayout.BLOCKS`` order and scales in TILES order.
    ``front_ops``: the next layer's front (:func:`front.qkv_stage`), read
    when ``PLAN`` has its stages; ``FRONT_ROPE`` and ``FRONT_NEOX``: the next
    layer's rotation; ``FRONT_KV``: the head steps also write the next
    layer's K/V into its cache (``front_ops``' cache operands).
    ``code_offset``, ``code_quads``: this binary's ``code_warm.text_range``.

    A stage of more tasks than CTAs (rsum past 32 rows) runs in rounds: a CTA
    runs its tasks ``task + i * GRID`` one after another. rsum polls nothing,
    so its rounds keep the plan's deadlock freedom. (rsum keeps one owner a
    task: two owners a task, each route's norm computed once, measured
    slower at 56 rows.)
    """
    G: gl.constexpr = schedule.grid(PLAN)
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
    w_up, w_down = shared_ops
    w_up_e, s_up_e, w_down_e, s_down_e, expert_gain = expert_ops
    x_out, routes, sorted_routes, expert_starts, tile_ends, activated = split_ops
    if schedule.has_stage(PLAN, "oproj"):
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
            if schedule.has_stage(PLAN, "shu"):
                # A top-8 CTA issues its shu task's weight loads before the
                # top-8: they land while it waits for the logits, and its shu
                # task (the next stage) then waits only for xin. Every CTA has
                # a shu task.
                gl.static_assert(schedule.stage_tasks(PLAN, "shu") == G)
                shu_task, _ = schedule.stage_task(PLAN, "shu")
                tiles = shared.shu_weights(w_up, shu_task)
                route.topk_stage(mb, task, router_bias, scaling, "topk")
                mb.stamp("shu", trace.START)
                shared.shu_compute(mb, shu_task, tiles, "shu")
            else:
                route.topk_stage(mb, task, router_bias, scaling, "topk")
    if schedule.has_stage(PLAN, "shu"):
        task, active = schedule.stage_task(PLAN, "shu")
        # A top-8 CTA ran its shu task after the top-8.
        _, ran_topk = schedule.stage_task(PLAN, "topk")
        if active & (ran_topk == 0):
            shared.shu_stage(mb, task, w_up, "shu")
        task, active = schedule.stage_task(PLAN, "sha")
        if active:
            shared.sha_stage(mb, task, "sha")
    if schedule.has_stage(PLAN, "xcopy"):
        task, active = schedule.stage_task(PLAN, "xcopy")
        if active:
            handoff.xcopy_stage(mb, task, x_out, "xcopy")
    if schedule.has_stage(PLAN, "rplan"):
        _, active = schedule.stage_task(PLAN, "rplan")
        if active:
            handoff.rplan_stage(
                mb,
                sorted_routes,
                expert_starts,
                tile_ends,
                RANK,
                ROUTE_BLOCK_ROWS,
                "rplan",
            )
    if schedule.has_stage(PLAN, "xup"):
        # Every CTA runs its share of the up, then of the down projections.
        xroutes.up_stage(
            mb,
            w_up_e,
            s_up_e,
            sorted_routes,
            expert_starts,
            tile_ends,
            activated,
        )
        xroutes.down_stage(
            mb,
            w_down_e,
            s_down_e,
            activated,
            sorted_routes,
            expert_starts,
            tile_ends,
            routes,
        )
    if schedule.has_stage(PLAN, "shd"):
        task, active = schedule.stage_task(PLAN, "shd")
        if active:
            shared.shd_stage(mb, task, w_down, RANK, "shd")
            if schedule.has_stage(PLAN, "qkv"):
                # The front's qkv tasks issue their weight loads after it.
                mb.raise_flag("shdf", task)
    if schedule.has_stage(PLAN, "eup"):
        experts.up_stage(mb, w_up_e, s_up_e, RANK, EXPERT_SCALE_TILES)
        experts.down_stage(mb, w_down_e, s_down_e, RANK, EXPERT_SCALE_TILES)
        experts.combine_stage(mb, expert_gain, RANK)
    if schedule.has_stage(PLAN, "rsum"):
        task, rounds = schedule.stage_rounds(PLAN, "rsum")
        for i in range(rounds):
            handoff.rsum_stage(
                mb,
                task + i * G,
                routes,
                expert_gain,
                RANK,
                "rsum",
            )
    if schedule.has_stage(PLAN, "fb1"):
        h_out, shared_gain, post_gain2, branch_coef2, stream_coef2, next_gain, _ = (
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
    if schedule.has_stage(PLAN, "qkv"):
        task, active = schedule.stage_task(PLAN, "qkv")
        if active:
            front.qkv_stage(
                mb, task, front_ops, FRONT_ROPE, FRONT_NEOX, FRONT_KV, "qkv"
            )
    if schedule.has_stage(PLAN, "xout"):
        a_out = ffn_ops[6]
        task, active = schedule.stage_task(PLAN, "xout")
        if active:
            ffn_boundary.xout_stage(mb, task, a_out, "xout")
    trace.flush(table, trace_buf)


@dataclass(frozen=True)
class FrontWeights:
    """The next layer's attention front that a back launch folds
    (:func:`pack_front`), on one rank.

    Attributes:
        qkv: The next layer's ``wqkv`` shard, BF16 ``[1280, 8192]`` in
            ``weights.bf16_tiles`` order.
        q_norm, k_norm: Its per-head RMSNorm gains ``[128]``.
        cos_sin: Its FP32 RoPE table ``[positions, 128]`` (cosines, then
            sines), or None for a layer without RoPE.
        neox: The table rotates NeoX halves, not GPT-J pairs.
    """

    qkv: torch.Tensor
    q_norm: torch.Tensor
    k_norm: torch.Tensor
    cos_sin: torch.Tensor | None
    neox: bool


@dataclass(frozen=True)
class FrontCache:
    """The next layer's KV cache that a folding back launch also writes: its
    ``k_cache`` and ``v_cache`` of this rank's KV head, native BF16 or
    unit-scale FP8 (E4M3), ``[slots, 1, 128]`` or ``[pages, page_size, 1,
    128]`` with contiguous rows, and the write ``slots`` of the launch's rows
    (int32 or int64 ``[rows]``; graph padding rows hold the dummy slot 0),
    addressed and converted as the GQA prologue's store writes them."""

    k_cache: torch.Tensor
    v_cache: torch.Tensor
    slots: torch.Tensor


@dataclass(frozen=True)
class FrontOutputs:
    """Where a folding back launch puts the next layer's attention inputs:
    the rows' ``positions``, ``q`` ``[rows, 1024]`` and BF16 ``k`` and ``v``
    ``[rows, 128]``, which the next layer's ``store_prepared`` takes; with
    ``cache``, k and v also go into that layer's cache (and the next layer
    skips ``store_prepared``), else ``cache`` is None. ``q`` is BF16, or FP8
    (E4M3, the query an FP8 cache's decode reads) with an FP8 ``cache``: the
    launch rounds q, k and v once to the dtype each is read in, which
    ``store_prepared`` from BF16 rows would not."""

    positions: torch.Tensor
    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    cache: FrontCache | None


def pack_front(
    *,
    qkv: torch.Tensor,
    q_norm: torch.Tensor,
    k_norm: torch.Tensor,
    cos_sin: torch.Tensor | None,
    neox: bool,
) -> FrontWeights:
    """Pack the next layer's attention front from its regular tensors.

    Args:
        qkv: BF16 ``[1280, 8192]``, the next layer's rank shard of ``wqkv``
            (8 query heads, then the key and the value head).
        q_norm, k_norm: Its per-head RMSNorm gains ``[128]`` (Ergo's norms
            take no weight offset, eps 1e-12).
        cos_sin: Its FP32 ``[positions, 128]`` RoPE table, or None.
        neox: The rotation pairs NeoX halves instead of GPT-J pairs.
    """
    from tokenspeed_kernel_amd.ops.gfx950.monokernel.weights import bf16_tiles

    rows = (int(Q_HEADS) + 2 * int(KV_HEADS)) * int(HEAD_DIM)
    if qkv.dtype != torch.bfloat16 or qkv.shape != (rows, int(HIDDEN)):
        raise ValueError(f"qkv: BF16 [{rows}, {int(HIDDEN)}]")
    for name, t in (("q_norm", q_norm), ("k_norm", k_norm)):
        if t.shape != (int(HEAD_DIM),) or not t.is_contiguous():
            raise ValueError(f"{name}: contiguous [{int(HEAD_DIM)}]")
    if cos_sin is not None and (
        cos_sin.dtype != torch.float32
        or cos_sin.ndim != 2
        or cos_sin.shape[1] != int(HEAD_DIM)
        or cos_sin.stride(1) != 1
    ):
        raise ValueError(f"cos_sin: FP32 [positions, {int(HEAD_DIM)}], rows contiguous")
    return FrontWeights(
        qkv=bf16_tiles(qkv),
        q_norm=q_norm,
        k_norm=k_norm,
        cos_sin=cos_sin,
        neox=neox,
    )


@dataclass(frozen=True)
class LayerWeights:
    """One layer's operands on one rank, packed once after loading
    (:func:`pack_layer`). Gains and gate coefficients hold the rank's owned
    columns, FP32 ``[1024]``. ``front`` is the next layer's attention front
    when the layer's back launch may fold it (:func:`pack_front`), else
    None. ``experts_in_launch``: the split's back launch runs the expert
    projections itself (:mod:`xroutes`) instead of
    :func:`launch_split_experts_gfx950` between the launches."""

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
    expert_scale_layout: Relu2ScaleLayout
    expert_weight_layout: Relu2WeightLayout
    experts_in_launch: bool
    shared_gain: torch.Tensor
    post_ffn_gain: torch.Tensor
    ffn_branch: torch.Tensor
    ffn_stream: torch.Tensor
    front: FrontWeights | None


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
    expert_scale_layout: Relu2ScaleLayout,
    expert_weight_layout: Relu2WeightLayout,
    experts_in_launch: bool,
    expert_gain: torch.Tensor,
    shared_gain: torch.Tensor,
    post_ffn_gain: torch.Tensor,
    ffn_branch: torch.Tensor,
    ffn_stream: torch.Tensor,
    front: FrontWeights | None,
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
            projections, uint8 ``[32, 4096, 4096]`` (two values a byte) in
            ``expert_weight_layout`` order, and their E8M0 scales
            ``[32, 4096, 256]``, in ``expert_scale_layout`` order (both read
            in place).
        expert_down, expert_down_scale: Their down projections, uint8
            ``[32, 8192, 2048]``, and scales ``[32, 8192, 128]``.
        expert_scale_layout: The byte order of the experts' scales, as the
            regular path reads them.
        expert_weight_layout: The byte order of the experts' packed weights,
            as the regular path reads them. The split's projections read
            either; the single launch's expert stages read ROWS only.
        experts_in_launch: The split's back launch runs the expert
            projections itself (:mod:`xroutes`; two launches a layer instead
            of four), on BLOCKS weights and TILES scales only.
        expert_gain: FP32 ``[32, 8192]``, the rank's experts' output-norm
            gains.
        shared_gain, post_ffn_gain, ffn_branch, ffn_stream: FP32 ``[8192]``,
            what the regular path passes to ``rms_norm_gated_residual`` at
            the FFN boundary (shared-norm gain, post-FFN gain, the gate's
            coefficients).
        front: The next layer's attention front (:func:`pack_front`) when
            the next layer launches too, else None.
    """
    from tokenspeed_kernel_amd.ops.gfx950.monokernel.weights import bf16_tiles

    if experts_in_launch:
        _check_in_launch_layouts(expert_weight_layout, expert_scale_layout)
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
        expert_scale_layout=expert_scale_layout,
        expert_weight_layout=expert_weight_layout,
        experts_in_launch=experts_in_launch,
        shared_gain=_owned(rank, shared_gain, "shared_gain"),
        post_ffn_gain=_owned(rank, post_ffn_gain, "post_ffn_gain"),
        ffn_branch=_owned(rank, ffn_branch, "ffn_branch"),
        ffn_stream=_owned(rank, ffn_stream, "ffn_stream"),
        front=front,
    )


def _check_in_launch_layouts(
    weight_layout: Relu2WeightLayout, scale_layout: Relu2ScaleLayout
) -> None:
    if weight_layout is not Relu2WeightLayout.BLOCKS:
        raise ValueError("the in-launch expert projections read BLOCKS weights")
    if scale_layout is not Relu2ScaleLayout.TILES:
        raise ValueError("the in-launch expert projections read TILES scales")


def _check(name: str, t: torch.Tensor, dtype: torch.dtype, shape: tuple) -> None:
    if t.dtype != dtype or t.shape != shape or not t.is_contiguous():
        raise ValueError(f"{name}: contiguous {dtype} {list(shape)}")


def _cache_ops(cache: FrontCache | None, rows: int, placeholder: torch.Tensor) -> tuple:
    """The head steps' cache operands of ``cache`` (``front._head_steps``),
    or placeholders (not read) without it."""
    if cache is None:
        return (placeholder, placeholder, placeholder, 1, 0, 0, 0, 0)
    k, v = cache.k_cache, cache.v_cache
    head = int(HEAD_DIM)
    for name, t in (("k_cache", k), ("v_cache", v)):
        if (
            t.dtype not in FRONT_CACHE_DTYPES
            or t.ndim not in (3, 4)
            or tuple(t.shape[-2:]) != (1, head)
            or t.stride(-1) != 1
        ):
            raise ValueError(
                f"{name}: BF16 or FP8 (E4M3) [slots, 1, {head}] or [pages, "
                f"page_size, 1, {head}] with contiguous rows, got {t.dtype} "
                f"{list(t.shape)}"
            )
    if k.shape != v.shape or k.dtype != v.dtype:
        raise ValueError(
            f"k_cache {k.dtype} {list(k.shape)} and v_cache {v.dtype} {list(v.shape)}"
        )
    if cache.slots.shape != (rows,) or cache.slots.dtype not in (
        torch.int32,
        torch.int64,
    ):
        raise ValueError(f"slots: int32 or int64 [{rows}]")
    return (
        k,
        v,
        cache.slots,
        k.shape[1] if k.ndim == 4 else 1,
        k.stride(0),
        k.stride(-3),
        v.stride(0),
        v.stride(-3),
    )


def _front_ops(
    w: LayerWeights, outputs: FrontOutputs | None
) -> tuple[tuple, bool, bool, bool]:
    """The kernel's ``front_ops`` bundle and its ``FRONT_ROPE``,
    ``FRONT_NEOX`` and ``FRONT_KV`` for a back launch that folds the next
    layer's front into ``outputs``, or placeholders (not read) without
    ``outputs``."""
    if outputs is None:
        g = w.post_attn_gain
        ops = (w.oproj, g, g, g, 0, g, g, g, g) + _cache_ops(None, 0, g)
        return ops, False, False, False
    f = w.front
    if f is None:
        raise ValueError("this layer was packed without the next layer's front")
    rows = outputs.q.shape[0]
    head, q_width = int(HEAD_DIM), int(Q_HEADS) * int(HEAD_DIM)
    if outputs.q.dtype != torch.bfloat16 and (
        outputs.cache is None or outputs.cache.k_cache.dtype != outputs.q.dtype
    ):
        # store_prepared would convert the BF16 k and v rows a second time.
        raise ValueError(
            f"a folded {outputs.q.dtype} query goes with the launch writing a "
            "cache of that dtype"
        )
    _check("q", outputs.q, outputs.q.dtype, (rows, q_width))
    _check("k", outputs.k, torch.bfloat16, (rows, head))
    _check("v", outputs.v, torch.bfloat16, (rows, head))
    if outputs.positions.shape != (rows,) or outputs.positions.dtype not in (
        torch.int32,
        torch.int64,
    ):
        raise ValueError(f"positions: int32 or int64 [{rows}]")
    rope = f.cos_sin is not None
    cos_sin = f.cos_sin if rope else f.q_norm
    ops = (
        f.qkv,
        f.q_norm,
        f.k_norm,
        cos_sin,
        cos_sin.stride(0) if rope else 0,
        outputs.positions,
        outputs.q,
        outputs.k,
        outputs.v,
    ) + _cache_ops(outputs.cache, rows, outputs.positions)
    return ops, rope, f.neox and rope, outputs.cache is not None


def _launch(
    weights: LayerWeights,
    plan: Plan,
    attn: tuple,
    ffn: tuple,
    split: tuple,
    front_outputs: FrontOutputs | None,
    scratch: torch.Tensor,
    step: torch.Tensor,
    peer_bases: torch.Tensor,
    layer: int,
    trace_buf,
    stuck_rec,
    check_parity: bool,
    compile_only: bool,
) -> None:
    """Launch ``plan`` (or with ``compile_only`` only compile it). The
    operand bundles of stages the plan lacks hold placeholders."""
    if stuck_rec is not None and stuck_rec.shape[0] < STUCK_ROWS:
        raise ValueError(f"stuck_rec: int64 [>= {STUCK_ROWS}, STUCK_WORDS]")
    if scratch.dtype != torch.int64 or scratch.numel() < plan.scratch_pairs:
        raise ValueError(f"scratch: int64 [>= {plan.scratch_pairs}]")
    w = weights
    if (front_outputs is not None) != plan.has_stage("qkv"):
        raise ValueError("front outputs go with a plan that folds the front")
    front_ops, front_rope, front_neox, front_kv = _front_ops(w, front_outputs)

    def args(code: tuple[int, int]) -> tuple:
        return (
            scratch,
            step,
            layer,
            peer_bases,
            *code,
            attn,
            (w.router, w.router_bias),
            w.routed_scaling,
            (w.shared_up, w.shared_down),
            w.experts,
            ffn,
            split,
            front_ops,
            trace_buf,
            stuck_rec,
            plan.key,
            w.rank,
            check_parity,
            w.expert_scale_layout is Relu2ScaleLayout.TILES,
            front_rope,
            front_neox,
            front_kv,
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


def _attn_ops(w: LayerWeights, z: torch.Tensor, h: torch.Tensor) -> tuple:
    rows, owned = z.shape[0], int(OWNED)
    _check("z", z, torch.bfloat16, (rows, int(ATTN)))
    _check("h", h, torch.float32, (rows, owned))
    return (w.oproj, z, h, w.post_attn_gain, w.attn_branch, w.attn_stream, w.ffn_gain)


def _ffn_ops(
    w: LayerWeights,
    h_out: torch.Tensor,
    a_out: torch.Tensor,
    next_gain: torch.Tensor,
) -> tuple:
    rows, owned, hidden = h_out.shape[0], int(OWNED), int(HIDDEN)
    _check("h_out", h_out, torch.float32, (rows, owned))
    _check("a_out", a_out, torch.bfloat16, (rows, hidden))
    _check("next_gain", next_gain, torch.float32, (owned,))
    return (
        h_out,
        w.shared_gain,
        w.post_ffn_gain,
        w.ffn_branch,
        w.ffn_stream,
        next_gain,
        a_out,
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
    rows of one or more requests of ``chain`` tokens each, as one launch.
    The row count ``rows`` comes from ``z``; ``rows`` and ``chain`` select
    the plan.

    Args:
        weights: From :func:`pack_layer`.
        z: BF16 ``[rows, 1024]``, the rank's attention output (o_proj input).
        h: FP32 ``[rows, 1024]``, the owned residual columns before the layer.
        h_out: FP32 ``[rows, 1024]``, the owned residual columns after it. It
            does not alias ``h``: other CTAs write it while the launch reads
            ``h``.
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
    if h.data_ptr() == h_out.data_ptr():
        raise ValueError("h and h_out: two buffers (the launch reads h)")
    if weights.expert_weight_layout is not Relu2WeightLayout.ROWS:
        raise ValueError("The single launch's expert stages read ROWS weights")
    plan = layer_plan(rows=z.shape[0], chain=chain, check_parity=check_parity)
    _launch(
        weights,
        plan,
        _attn_ops(weights, z, h),
        _ffn_ops(weights, h_out, a_out, next_gain),
        # No hand-offs in one launch: placeholders.
        (a_out, a_out, z, z, z, a_out),
        None,
        scratch,
        step,
        peer_bases,
        layer,
        trace_buf,
        stuck_rec,
        check_parity,
        compile_only,
    )


@dataclass(frozen=True)
class SplitBuffers:
    """What the split's launches and the regular expert projections between
    them hand on, for ``rows`` token rows (:func:`split_buffers`). Persistent
    buffers: every layer's launches reuse them, one layer after another.

    Attributes:
        x: BF16 ``[rows, 8192]``: the FFN input, whole rows (xcopy).
        sorted_routes, expert_starts, tile_ends: int32 ``[rows * 8]``,
            ``[33]`` and ``[32]``: the route table of the rank's experts
            (rplan), for ``ROUTE_BLOCK_ROWS``-row tiles.
        activated: BF16 ``[rows * 8, 4096]``: the squared-ReLU up
            projections of the local routes.
        routes: BF16 ``[rows * 8, 8192]``: the down projections of the local
            routes; rsum reads no other route's row.
    """

    x: torch.Tensor
    sorted_routes: torch.Tensor
    expert_starts: torch.Tensor
    tile_ends: torch.Tensor
    activated: torch.Tensor
    routes: torch.Tensor

    def head(self, rows: int) -> "SplitBuffers":
        """Views of the first ``rows`` rows (and their routes)."""
        if not 1 <= rows <= self.x.shape[0]:
            raise ValueError(f"rows: 1 to {self.x.shape[0]}, got {rows}")
        routes = rows * int(TOP_K)
        return SplitBuffers(
            x=self.x[:rows],
            sorted_routes=self.sorted_routes[:routes],
            expert_starts=self.expert_starts,
            tile_ends=self.tile_ends,
            activated=self.activated[:routes],
            routes=self.routes[:routes],
        )


def split_buffers(max_rows: int, device: torch.device) -> SplitBuffers:
    """Allocate :class:`SplitBuffers` for launches of up to ``max_rows``
    rows on ``device``. Callers that keep them across steps allocate them
    where persistent buffers belong (serving: the memory saver's named
    region)."""
    if not 1 <= max_rows <= MAX_ROWS:
        raise ValueError(f"max_rows: 1 to {MAX_ROWS}, got {max_rows}")
    routes, hidden, local = max_rows * int(TOP_K), int(HIDDEN), int(LOCAL_EXPERTS)
    return SplitBuffers(
        x=torch.empty(max_rows, hidden, dtype=torch.bfloat16, device=device),
        sorted_routes=torch.empty(routes, dtype=torch.int32, device=device),
        expert_starts=torch.empty(local + 1, dtype=torch.int32, device=device),
        tile_ends=torch.empty(local, dtype=torch.int32, device=device),
        activated=torch.empty(
            routes, int(EXPERT_INTER), dtype=torch.bfloat16, device=device
        ),
        routes=torch.empty(routes, hidden, dtype=torch.bfloat16, device=device),
    )


def _split_ops(buffers: SplitBuffers, rows: int) -> tuple:
    b = buffers
    routes = rows * int(TOP_K)
    _check("x", b.x, torch.bfloat16, (rows, int(HIDDEN)))
    _check("sorted_routes", b.sorted_routes, torch.int32, (routes,))
    _check("expert_starts", b.expert_starts, torch.int32, (int(LOCAL_EXPERTS) + 1,))
    _check("tile_ends", b.tile_ends, torch.int32, (int(LOCAL_EXPERTS),))
    _check("routes", b.routes, torch.bfloat16, (routes, int(HIDDEN)))
    _check("activated", b.activated, torch.bfloat16, (routes, int(EXPERT_INTER)))
    return (
        b.x,
        b.routes,
        b.sorted_routes,
        b.expert_starts,
        b.tile_ends,
        b.activated,
    )


def launch_gluon_ergo_layer_front_gfx950(
    weights: LayerWeights,
    *,
    z: torch.Tensor,
    h: torch.Tensor,
    buffers: SplitBuffers,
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
    """The split's front launch: the post-attention half up to the shared
    expert's up projection. It fills ``buffers``' FFN input, top-8 and route
    table for the rank's expert projections
    (:func:`launch_split_experts_gfx950`), then the back launch
    (:func:`launch_gluon_ergo_layer_back_gfx950`) of the same ``layer`` and
    ``step``. The two launches share the layer's peer copy.

    Args:
        buffers: :class:`SplitBuffers` of the launch's rows
            (:meth:`SplitBuffers.head`).
        The other arguments are :func:`launch_gluon_ergo_layer_gfx950`'s.
    """
    rows = z.shape[0]
    plan = front_plan(rows=rows, chain=chain, check_parity=check_parity)
    w = weights
    _launch(
        weights,
        plan,
        _attn_ops(weights, z, h),
        # No FFN boundary in the front launch: placeholders.
        (h, w.shared_gain, w.post_ffn_gain, w.ffn_branch, w.ffn_stream, h, z),
        _split_ops(buffers, rows),
        None,
        scratch,
        step,
        peer_bases,
        layer,
        trace_buf,
        stuck_rec,
        check_parity,
        compile_only,
    )


def launch_split_experts_gfx950(weights: LayerWeights, buffers: SplitBuffers) -> None:
    """The split's routed experts between its launches: the regular path's
    up and down projections (``project_relu2_moe_routes_gfx950``) of the
    rank's experts on the front launch's FFN input, into ``buffers.routes``.
    They run on the front launch's route table: no plan launch. The back
    launch normalizes and sums the routes.

    Bypasses the ``relu2_routes`` registry op, which plans by itself: rplan
    builds that op's gfx950 plan, so its gfx950 projections are the ones
    that take it.
    """
    if weights.experts_in_launch:
        raise ValueError("this layer's back launch runs its expert projections")
    up, up_scale, down, down_scale, _ = weights.experts
    rows = buffers.x.shape[0]
    if relu2_routes_block_rows(rows * int(TOP_K)) != ROUTE_BLOCK_ROWS:
        raise ValueError(f"{rows} rows take other row tiles than rplan's")
    project_relu2_moe_routes_gfx950(
        buffers.x,
        up,
        down,
        up_scale,
        down_scale,
        sorted_routes=buffers.sorted_routes,
        expert_starts=buffers.expert_starts,
        tile_ends=buffers.tile_ends,
        activated=buffers.activated,
        out=buffers.routes,
        top_k=int(TOP_K),
        block_rows=int(ROUTE_BLOCK_ROWS),
        scale_layout=weights.expert_scale_layout,
        weight_layout=weights.expert_weight_layout,
        weight_copies=relu2_routes_weight_copies(
            int(ROUTE_BLOCK_ROWS), weights.expert_weight_layout
        ),
    )


def launch_gluon_ergo_layer_back_gfx950(
    weights: LayerWeights,
    *,
    buffers: SplitBuffers,
    h_out: torch.Tensor,
    a_out: torch.Tensor,
    next_gain: torch.Tensor,
    front_outputs: FrontOutputs | None,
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
    """The split's back launch: this rank's routed local sum of
    ``buffers.routes`` (``expert_norm_combine``'s of the front launch's
    top-8, bit for bit) put to its owners, then the FFN boundary. Same
    ``layer`` and ``step`` as the front launch, whose ``red2`` kind 0 and
    ``hp`` it reads.

    Args:
        buffers: The front launch's :class:`SplitBuffers`: after
            :func:`launch_split_experts_gfx950`, or right after the front
            launch when ``weights.experts_in_launch``: the launch then first
            runs the rank's expert projections itself (:mod:`xroutes`, the
            bits of :func:`launch_split_experts_gfx950`'s).
        front_outputs: Fold the next layer's attention front into these
            outputs (``weights.front`` holds its weights; the rows must be in
            :data:`FRONT_FOLD_ROWS`) instead of writing ``a_out``; None
            writes ``a_out``.
        check_parity: As the front launch's: it lays the scratch out alike.
            The back launch shares the front launch's peer copy and checks no
            parity itself.
        The other arguments are :func:`launch_gluon_ergo_layer_gfx950`'s.
    """
    rows = h_out.shape[0]
    experts_in_launch = weights.experts_in_launch
    if experts_in_launch:
        # A packing replaced after pack_layer is checked again here.
        _check_in_launch_layouts(
            weights.expert_weight_layout, weights.expert_scale_layout
        )
        if int(ROUTE_BLOCK_ROWS) != int(xroutes.BLOCK_M):
            raise ValueError("rplan's row tiles differ from the in-launch tiles")
    plan = back_plan(
        rows=rows,
        chain=chain,
        check_parity=check_parity,
        fold_front=front_outputs is not None,
        experts_in_launch=experts_in_launch,
    )
    w = weights
    _launch(
        weights,
        plan,
        # No attention boundary in the back launch: placeholders.
        (
            w.oproj,
            a_out,
            h_out,
            w.post_attn_gain,
            w.attn_branch,
            w.attn_stream,
            w.ffn_gain,
        ),
        _ffn_ops(weights, h_out, a_out, next_gain),
        _split_ops(buffers, rows),
        front_outputs,
        scratch,
        step,
        peer_bases,
        layer,
        trace_buf,
        stuck_rec,
        False,
        compile_only,
    )


def launch_gluon_ergo_layer_fused_gfx950(
    weights: LayerWeights,
    *,
    z: torch.Tensor,
    h: torch.Tensor,
    h_out: torch.Tensor,
    a_out: torch.Tensor,
    next_gain: torch.Tensor,
    buffers: SplitBuffers,
    front_outputs: FrontOutputs | None,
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
    """The post-attention half of one decode step of a layer packed with
    ``experts_in_launch``, as one launch: the split's two launches and the
    rank's expert projections between them (:func:`fused_plan`). The route
    table, the activations and the routes go through ``buffers`` inside the
    launch (written through and read past the caches); the FFN input comes
    from ``xin``.

    Args:
        weights: From :func:`pack_layer` with ``experts_in_launch``.
        buffers: :class:`SplitBuffers` of the launch's rows (``x`` unused).
        front_outputs: As :func:`launch_gluon_ergo_layer_back_gfx950`'s.
        The other arguments are :func:`launch_gluon_ergo_layer_gfx950`'s.
    """
    if not weights.experts_in_launch:
        raise ValueError("the fused launch runs layers packed with experts_in_launch")
    _check_in_launch_layouts(weights.expert_weight_layout, weights.expert_scale_layout)
    if int(ROUTE_BLOCK_ROWS) != int(xroutes.BLOCK_M):
        raise ValueError("rplan's row tiles differ from the in-launch tiles")
    if h.data_ptr() == h_out.data_ptr():
        raise ValueError("h and h_out: two buffers (the launch reads h)")
    rows = z.shape[0]
    plan = fused_plan(
        rows=rows,
        chain=chain,
        check_parity=check_parity,
        fold_front=front_outputs is not None,
    )
    _launch(
        weights,
        plan,
        _attn_ops(weights, z, h),
        _ffn_ops(weights, h_out, a_out, next_gain),
        _split_ops(buffers, rows),
        front_outputs,
        scratch,
        step,
        peer_bases,
        layer,
        trace_buf,
        stuck_rec,
        check_parity,
        compile_only,
    )


__all__ = [
    "BASES",
    "FRONT_CACHE_DTYPES",
    "FRONT_FOLD_ROWS",
    "FrontCache",
    "FrontOutputs",
    "FrontWeights",
    "GRID",
    "LayerWeights",
    "MAX_ROWS",
    "ROUTE_BLOCK_ROWS",
    "STUCK_ROWS",
    "SplitBuffers",
    "WAVES",
    "back_plan",
    "front_plan",
    "fused_plan",
    "gluon_ergo_layer_gfx950",
    "launch_gluon_ergo_layer_back_gfx950",
    "launch_gluon_ergo_layer_front_gfx950",
    "launch_gluon_ergo_layer_fused_gfx950",
    "launch_gluon_ergo_layer_gfx950",
    "launch_split_experts_gfx950",
    "layer_plan",
    "pack_front",
    "pack_layer",
    "split_buffers",
]
