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

"""GFX950 Gluon layer boundary of Ergo (``rms_norm_gated_residual``).

The public entry point takes the Gluon kernel here, so these tests also run
the portable Triton kernel explicitly, to keep it covered on gfx950."""

import pytest
import torch
import torch.nn.functional as F
from utils import assert_no_triton_compile, is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

from tokenspeed_kernel.ops.residual import rms_norm_gated_residual  # noqa: E402
from tokenspeed_kernel.ops.residual._triton.rms_gated_boundary import (  # noqa: E402
    _rms_norm_gated_residual_kernel,
)
from tokenspeed_kernel.selection import select_kernel  # noqa: E402
from tokenspeed_kernel.signature import dense_format_signature  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.residual.rms_gated_boundary import (  # noqa: E402
    gluon_rms_norm_gated_residual_gfx950,
    launch_gluon_rms_norm_gated_residual_gfx950,
)

EPS = 1e-12
# Decode rows of 1 to 64 requests of seven tokens, and a count off the grid.
ROWS = [0, 1, 7, 28, 56, 112, 129, 224, 448]


def _unfused(
    stream, branch, shared, shared_weight, branch_weight, gate, carry, next_weight
):
    """The PyTorch composition the fused boundary replaces, op for op."""
    width = (stream.size(1),)
    branch = branch.to(torch.bfloat16)
    if shared is not None:
        shared = shared.to(torch.bfloat16)
        branch = branch + F.rms_norm(shared.float(), width, shared_weight, EPS).to(
            torch.bfloat16
        )
    normalized = F.rms_norm(branch.float(), width, branch_weight, EPS)
    stream = gate * normalized + carry * stream
    return stream, F.rms_norm(stream, width, next_weight, EPS).to(torch.bfloat16)


def _operands(rows, width, with_shared, seed, branch_dtype, shared_dtype):
    generator = torch.Generator(device="cuda").manual_seed(seed)

    def normal(*shape, scale=1.0):
        return torch.randn(*shape, device="cuda", generator=generator) * scale

    # Rows of very different magnitudes, as residual streams grow with depth.
    stream = normal(rows, width) * normal(rows, 1).abs().mul(40).add(0.1)
    branch = normal(rows, width, scale=3.0).to(branch_dtype)
    shared = normal(rows, width, scale=0.5).to(shared_dtype) if with_shared else None
    gains = [1 + normal(width, scale=0.2) for _ in range(3)]
    shared_weight = 1 + normal(width, scale=0.2) if with_shared else None
    scale = normal(width, scale=4.0)
    gate = scale.sigmoid()
    carry = (1 + gate).sqrt() * (-0.5 * F.softplus(scale)).exp()
    return stream, branch, shared, shared_weight, gains[0], gate, carry, gains[1]


def _kernel(solution, branch_dtype):
    return select_kernel(
        "residual",
        "rms_norm_gated_residual",
        dense_format_signature(("stream", "branch"), (torch.float32, branch_dtype)),
        solution=solution,
    )


@pytest.mark.parametrize("branch_dtype", [torch.bfloat16, torch.float32])
def test_selects_gluon_boundary(branch_dtype):
    kernel = _kernel(None, branch_dtype)
    assert kernel.name == "gluon_rms_norm_gated_residual_gfx950"


@pytest.mark.parametrize("width", [8192, 3072, 1000])
@pytest.mark.parametrize("rows", ROWS)
@pytest.mark.parametrize("with_shared", [False, True])
@pytest.mark.parametrize(
    "branch_dtype, shared_dtype",
    [
        (torch.bfloat16, torch.bfloat16),
        (torch.float32, torch.float32),
        (torch.float32, torch.bfloat16),
    ],
)
def test_matches_triton_and_unfused_bitwise(
    rows, width, with_shared, branch_dtype, shared_dtype
):
    operands = _operands(
        rows, width, with_shared, rows * 7 + width, branch_dtype, shared_dtype
    )
    got_stream, got_next = rms_norm_gated_residual(*operands, EPS)
    triton_stream, triton_next = _kernel("triton", branch_dtype)(*operands, EPS)
    want_stream, want_next = _unfused(*operands)
    assert got_stream.dtype == torch.float32 and got_next.dtype == torch.bfloat16
    # Same rounding points and summation order as the Triton kernel and as
    # ROCm's F.rms_norm: equal bits.
    torch.testing.assert_close(got_stream, triton_stream, atol=0, rtol=0)
    torch.testing.assert_close(got_next, triton_next, atol=0, rtol=0)
    torch.testing.assert_close(got_stream, want_stream, atol=0, rtol=0)
    torch.testing.assert_close(got_next, want_next, atol=0, rtol=0)
    torch.testing.assert_close(triton_stream, want_stream, atol=0, rtol=0)
    torch.testing.assert_close(triton_next, want_next, atol=0, rtol=0)


def test_row_count_does_not_recompile():
    for with_shared in (False, True):
        operands = _operands(1, 8192, with_shared, 0, torch.float32, torch.float32)
        launch_gluon_rms_norm_gated_residual_gfx950(*operands, EPS)
    with assert_no_triton_compile(gluon_rms_norm_gated_residual_gfx950):
        for rows in (2, 7, 16, 28, 56, 72, 112, 224, 448):
            for with_shared in (False, True):
                operands = _operands(
                    rows, 8192, with_shared, rows, torch.float32, torch.float32
                )
                launch_gluon_rms_norm_gated_residual_gfx950(*operands, EPS)


def test_triton_row_count_does_not_recompile():
    boundary = _kernel("triton", torch.bfloat16)
    boundary(*_operands(1, 8192, True, 0, torch.bfloat16, torch.bfloat16), EPS)
    with assert_no_triton_compile(_rms_norm_gated_residual_kernel):
        for rows in (2, 7, 16, 28, 56, 72, 112, 224, 448):
            operands = _operands(rows, 8192, True, rows, torch.bfloat16, torch.bfloat16)
            boundary(*operands, EPS)


@pytest.mark.parametrize("solution", ["gluon", "triton"])
def test_rejects_unpaired_shared_rows(solution):
    stream, branch, shared, _, *rest = _operands(
        2, 1024, True, 1, torch.bfloat16, torch.bfloat16
    )
    with pytest.raises(ValueError, match="come together"):
        _kernel(solution, torch.bfloat16)(stream, branch, shared, None, *rest, EPS)
