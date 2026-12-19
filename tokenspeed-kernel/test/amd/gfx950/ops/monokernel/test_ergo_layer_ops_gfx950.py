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

"""Ergo's monokernel ops at the kernel boundary: the packing from the regular
modules' tensors. ``test_ergo_layer_gfx950.py`` runs the served launch
through the ops against the regular path on 8 ranks."""

from __future__ import annotations

import dataclasses

import pytest
import torch
from utils import is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

from test_ergo_layer_gfx950 import (  # noqa: E402
    Weights,
    front_tensors,
    in_launch_packed,
    in_launch_tensors,
    layer_tensors,
    rope_table,
)
from tokenspeed_kernel.ops.model.ergo.monokernel import (  # noqa: E402
    prepare_ergo_layer,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.ergo import layer  # noqa: E402

WORLD, OWNED, MAX_ROWS = 8, 1024, 56


def _back_plan(*, rows: int, chain: int, check_parity: bool):
    """The back launch's plan without the next layer's front, after the
    regular expert projections."""
    return layer.back_plan(
        rows=rows,
        chain=chain,
        check_parity=check_parity,
        fold_front=False,
        experts_in_launch=False,
    )


@pytest.mark.parametrize("max_rows", [16, MAX_ROWS])
def test_prepare_packs_a_rank_and_sizes_the_scratch(max_rows: int):
    w = Weights(0, 3, None, torch.device("cuda"), "rows")
    fused = prepare_ergo_layer(max_rows, layer_tensors(w, None), WORLD, 3)
    assert fused is not None
    # The served split's launches, which lay the scratch out alike.
    for plan_of in (layer.front_plan, _back_plan):
        assert fused.scratch_pairs == max(
            plan_of(rows=r, chain=1, check_parity=False).scratch_pairs
            for r in range(1, max_rows + 1)
        )
    # The owned columns of rank 3.
    assert torch.equal(fused.weights.ffn_gain, w.ffn_gain[3 * OWNED : 4 * OWNED])
    # Only TP8 groups and up to 56 rows have a kernel.
    assert prepare_ergo_layer(max_rows, layer_tensors(w, None), 4, 3) is None
    assert prepare_ergo_layer(MAX_ROWS + 1, layer_tensors(w, None), WORLD, 3) is None
    with pytest.raises(ValueError, match="experts"):
        prepare_ergo_layer(
            MAX_ROWS, {**layer_tensors(w, None), "expert_start": 0}, WORLD, 3
        )
    with pytest.raises(ValueError, match="o_proj"):
        prepare_ergo_layer(
            MAX_ROWS, {**layer_tensors(w, None), "o_proj": w.o_proj.float()}, WORLD, 3
        )


def test_the_single_launch_keeps_16_rows_and_the_split_takes_56():
    """The single launch's in-launch experts serve 16 rows; the split's
    launches 56, the boundaries and copies in one round of tasks (two
    column blocks or owners a task past 32 rows)."""
    assert layer.MAX_ROWS == MAX_ROWS and layer.LAYER_MAX_ROWS == 16
    layer.layer_plan(rows=16, chain=1, check_parity=False)
    with pytest.raises(ValueError, match="1 to 16 rows"):
        layer.layer_plan(rows=17, chain=1, check_parity=False)
    for rows in (1, 7, 28, 32, 33, 56):
        for plan_of in (layer.front_plan, _back_plan):
            plan = plan_of(rows=rows, chain=1, check_parity=True)
            split = 8 if rows <= 32 else 4
            for name in ("bnd1", "bnd2", "xcopy", "fb1", "fb3", "xout"):
                if plan.has_stage(name):
                    assert plan.stage(name).tasks == split * rows, (rows, name)
            # rsum runs one owner a task, in two rounds past 32 rows.
            if plan.has_stage("rsum"):
                assert plan.stage("rsum").tasks == 8 * rows
    for plan_of in (layer.front_plan, _back_plan):
        with pytest.raises(ValueError, match="1 to 56 rows"):
            plan_of(rows=MAX_ROWS + 1, chain=1, check_parity=True)
    # The split's plans hold no regions of the single launch's in-launch
    # experts, and the single launch none of the split's.
    front = layer.front_plan(rows=1, chain=1, check_parity=False)
    single = layer.layer_plan(rows=1, chain=1, check_parity=False)
    names = {name for name, _ in front.regions}
    assert not names & {"eact", "ey", "ess"}
    assert not {name for name, _ in single.regions} & {"xupf", "xdnd"}
    assert front.row_pairs < single.row_pairs


def test_the_back_launch_folds_the_next_front_at_5_to_16_rows():
    """With the fold the back launch ends with qkv (each head's steps in its
    last task) instead of
    xout, lays the scratch out as the front launch does, and takes only
    the fold rows."""
    for rows in (5, 7, 14, 16):
        plan = layer.back_plan(
            rows=rows,
            chain=1,
            check_parity=False,
            fold_front=True,
            experts_in_launch=False,
        )
        names = [stage.name for stage in plan.stages]
        assert names[-1] == "qkv" and "xout" not in names
        front = layer.front_plan(rows=rows, chain=1, check_parity=False)
        assert plan.row_pairs == front.row_pairs
    for rows in (4, 17, 56):
        with pytest.raises(ValueError, match="folds the next layer's front"):
            layer.back_plan(
                rows=rows,
                chain=1,
                check_parity=False,
                fold_front=True,
                experts_in_launch=False,
            )


@pytest.mark.parametrize("fold_front", [False, True])
def test_the_back_launch_runs_the_expert_projections_first(fold_front: bool):
    """With the experts in the launch, every CTA runs its up, then its
    down tasks before any other stage, rsum waits for the down flags, and
    the scratch keeps the front launch's layout (whose size the prepared op
    reports) at every row count of the split, up to 56."""
    for rows in (7, 14, 16) if fold_front else (1, 7, 14, 16, 28, 56):
        plan = layer.back_plan(
            rows=rows,
            chain=1,
            check_parity=False,
            fold_front=fold_front,
            experts_in_launch=True,
        )
        names = [stage.name for stage in plan.stages]
        assert names[:5] == ["code", "xup", "xdown", "shd", "rsum"], names
        for name in ("xup", "xdown"):
            assert plan.stage(name).tasks == layer.GRID
            assert plan.stage(name).base == 0
        assert "xdnd" in plan.stage("rsum").reads
        assert names[-1] == ("qkv" if fold_front else "xout")
        front = layer.front_plan(rows=rows, chain=1, check_parity=False)
        assert plan.row_pairs == front.row_pairs


def test_prepare_with_the_next_front_reports_the_fold_rows():
    """A layer packed with the next layer's front folds it at the fold rows up
    to its max_rows; without it, at no rows."""
    from test_ergo_layer_gfx950 import front_tensors, rope_table

    device = torch.device("cuda")
    w, next_w = Weights(0, 3, None, device, "rows"), Weights(1, 3, None, device, "rows")
    nf = front_tensors(next_w, rope_table(device))
    assert prepare_ergo_layer(14, layer_tensors(w, None), WORLD, 3).front_rows == (
        frozenset()
    )
    fused = prepare_ergo_layer(14, layer_tensors(w, nf), WORLD, 3)
    assert fused.front_rows == frozenset(range(5, 15))
    assert fused.weights.front is not None and fused.weights.front.cos_sin is not None
    fused = prepare_ergo_layer(MAX_ROWS, layer_tensors(w, nf), WORLD, 3)
    assert fused.front_rows == layer.FRONT_FOLD_ROWS


@pytest.mark.parametrize("fold_front", [False, True])
def test_the_fused_launch_runs_the_route_table_then_the_experts(fold_front: bool):
    """The half in one launch: the front's stages up to the shared expert's
    up projection, rplan (no copies out), the expert projections, which wait
    for the FFN input and rplan's flag, then the back's stages; the scratch
    keeps the split's layout."""
    for rows in (7, 14, 16) if fold_front else (1, 7, 14, 16, 28, 56):
        plan = layer.fused_plan(
            rows=rows, chain=1, check_parity=False, fold_front=fold_front
        )
        names = [stage.name for stage in plan.stages]
        assert "xcopy" not in names and "rcopy" not in names
        assert names.index("sha") < names.index("rplan") < names.index("xup")
        assert names[names.index("xup") :][:5] == [
            "xup",
            "xdown",
            "shd",
            "rsum",
            "fb1",
        ], names
        assert set(plan.stage("xup").reads) == {"xflag", "rplf"}
        assert "xdnd" in plan.stage("rsum").reads
        assert plan.external == ()
        assert names[-1] == ("qkv" if fold_front else "xout")
        front = layer.front_plan(rows=rows, chain=1, check_parity=False)
        assert plan.row_pairs == front.row_pairs
    with pytest.raises(ValueError, match="folds the next layer's front"):
        layer.fused_plan(rows=56, chain=1, check_parity=False, fold_front=True)


def test_the_fused_launch_takes_layers_packed_with_the_experts_in_launch():
    """A layer packed for the split's regular projections has no fused
    launch: it fails before any launch."""
    device = torch.device("cuda")
    w = Weights(0, 3, None, device, "tiles")
    rows = 7
    plan = layer.front_plan(rows=rows, chain=rows, check_parity=False)
    with pytest.raises(ValueError, match="experts_in_launch"):
        layer.launch_gluon_ergo_layer_fused_gfx950(
            w.packed,
            z=torch.zeros(rows, 1024, dtype=torch.bfloat16, device=device),
            h=torch.zeros(rows, OWNED, device=device),
            h_out=torch.zeros(rows, OWNED, device=device),
            a_out=torch.zeros(rows, 8192, dtype=torch.bfloat16, device=device),
            next_gain=torch.ones(OWNED, device=device),
            buffers=layer.split_buffers(rows, device),
            front_outputs=None,
            scratch=torch.zeros(plan.scratch_pairs, dtype=torch.int64, device=device),
            step=torch.zeros(1, dtype=torch.int32, device=device),
            peer_bases=torch.zeros(WORLD, dtype=torch.int64, device=device),
            layer=0,
            chain=rows,
            trace_buf=None,
            stuck_rec=None,
            check_parity=False,
            compile_only=True,
        )


@pytest.mark.parametrize("cache_dtype", [None, torch.bfloat16])
def test_an_fp8_folded_query_goes_with_an_fp8_cache(cache_dtype):
    """A folded FP8 query needs the launch to write the next layer's cache
    in that dtype: store_prepared would convert the launch's BF16 k and v
    rows a second time. Without a cache, or with a BF16 one, the back launch
    fails before any launch."""
    device = torch.device("cuda")
    w = Weights(0, 3, None, device, "tiles")
    following = Weights(1, 3, None, device, "tiles")
    packed = dataclasses.replace(
        w.packed,
        front=layer.pack_front(**front_tensors(following, rope_table(device))),
    )
    rows = 7
    plan = layer.front_plan(rows=rows, chain=rows, check_parity=False)
    cache = (
        None
        if cache_dtype is None
        else layer.FrontCache(
            k_cache=torch.zeros(16, 1, 128, dtype=cache_dtype, device=device),
            v_cache=torch.zeros(16, 1, 128, dtype=cache_dtype, device=device),
            slots=torch.arange(rows, device=device),
        )
    )
    front = layer.FrontOutputs(
        positions=torch.arange(rows, device=device),
        q=torch.zeros(rows, 1024, dtype=torch.float8_e4m3fn, device=device),
        k=torch.zeros(rows, 128, dtype=torch.bfloat16, device=device),
        v=torch.zeros(rows, 128, dtype=torch.bfloat16, device=device),
        cache=cache,
    )
    with pytest.raises(ValueError, match="query goes with the launch writing"):
        layer.launch_gluon_ergo_layer_back_gfx950(
            packed,
            buffers=layer.split_buffers(rows, device),
            h_out=torch.zeros(rows, OWNED, device=device),
            a_out=torch.zeros(rows, 8192, dtype=torch.bfloat16, device=device),
            next_gain=torch.ones(OWNED, device=device),
            front_outputs=front,
            scratch=torch.zeros(plan.scratch_pairs, dtype=torch.int64, device=device),
            step=torch.zeros(1, dtype=torch.int32, device=device),
            peer_bases=torch.zeros(WORLD, dtype=torch.int64, device=device),
            layer=0,
            chain=rows,
            trace_buf=None,
            stuck_rec=None,
            check_parity=False,
            compile_only=True,
        )


@pytest.mark.parametrize(
    "blocks, match", [(False, "BLOCKS weights"), (True, "TILES scales")]
)
def test_the_in_launch_experts_refuse_other_layouts(blocks: bool, match: str):
    """The back launch's in-launch projections read MFMA-block weights and
    tiled scales only: a layer packed otherwise fails before any launch."""
    device = torch.device("cuda")
    w = Weights(0, 3, None, device, "rows")
    packed = (
        in_launch_packed(w.packed)
        if blocks
        else dataclasses.replace(w.packed, experts_in_launch=True)
    )
    rows = 7
    buffers = layer.split_buffers(rows, device)
    plan = layer.front_plan(rows=rows, chain=rows, check_parity=False)
    with pytest.raises(ValueError, match=match):
        layer.launch_gluon_ergo_layer_back_gfx950(
            packed,
            buffers=buffers,
            h_out=torch.zeros(rows, OWNED, device=device),
            a_out=torch.zeros(rows, 8192, dtype=torch.bfloat16, device=device),
            next_gain=torch.ones(OWNED, device=device),
            front_outputs=None,
            scratch=torch.zeros(plan.scratch_pairs, dtype=torch.int64, device=device),
            step=torch.zeros(1, dtype=torch.int32, device=device),
            peer_bases=torch.zeros(WORLD, dtype=torch.int64, device=device),
            layer=0,
            chain=rows,
            trace_buf=None,
            stuck_rec=None,
            check_parity=False,
            compile_only=True,
        )


def test_prepare_packs_the_in_launch_experts_on_blocks_and_tiles_only():
    """A layer whose back launch runs the expert projections packs with
    MFMA-block weights and tiled scales; prepare refuses it on checkpoint-
    order weights or scales, before any launch."""
    device = torch.device("cuda")
    rows_w = Weights(0, 3, None, device, "rows")
    tiles_w = Weights(0, 3, None, device, "tiles")
    with pytest.raises(ValueError, match="BLOCKS weights"):
        prepare_ergo_layer(
            16, {**layer_tensors(tiles_w, None), "experts_in_launch": True}, WORLD, 3
        )
    with pytest.raises(ValueError, match="TILES scales"):
        prepare_ergo_layer(16, in_launch_tensors(layer_tensors(rows_w, None)), WORLD, 3)
    fused = prepare_ergo_layer(
        16, in_launch_tensors(layer_tensors(tiles_w, None)), WORLD, 3
    )
    assert fused.weights.experts_in_launch
    # Its back launch lays the scratch out as the front launch does.
    assert fused.scratch_pairs == max(
        layer.front_plan(rows=r, chain=1, check_parity=False).scratch_pairs
        for r in range(1, 17)
    )
