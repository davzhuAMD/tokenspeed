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

import pytest
import torch
import torch.nn.functional as F
from tokenspeed_kernel.ops.residual import rms_norm_gated_residual
from tokenspeed_kernel.ops.residual._triton.rms_gated_boundary import (
    _rms_norm_gated_residual_kernel,
)
from tokenspeed_kernel.selection import select_kernel
from tokenspeed_kernel.signature import dense_format_signature
from utils import assert_no_triton_compile

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="the boundary kernel needs a GPU"
)

EPS = 1e-12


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


def _operands(
    rows, width, with_shared, seed, branch_dtype=torch.bfloat16, shared_dtype=None
):
    # FP32 branch and shared rows stand for FP32 all-reduce outputs. The shared
    # rows default to the branch's dtype.
    generator = torch.Generator(device="cuda").manual_seed(seed)

    def normal(*shape, scale=1.0):
        return torch.randn(*shape, device="cuda", generator=generator) * scale

    # Rows of very different magnitudes, as residual streams grow with depth.
    stream = normal(rows, width) * normal(rows, 1).abs().mul(40).add(0.1)
    branch = normal(rows, width, scale=3.0).to(branch_dtype)
    shared_dtype = branch_dtype if shared_dtype is None else shared_dtype
    shared = normal(rows, width, scale=0.5).to(shared_dtype) if with_shared else None
    gains = [1 + normal(width, scale=0.2) for _ in range(3)]
    shared_weight = 1 + normal(width, scale=0.2) if with_shared else None
    scale = normal(width, scale=4.0)
    gate = scale.sigmoid()
    carry = (1 + gate).sqrt() * (-0.5 * F.softplus(scale)).exp()
    return stream, branch, shared, shared_weight, gains[0], gate, carry, gains[1]


def _boundary(solution, branch_dtype):
    """The public entry point (None), or one solution's registered kernel."""
    if solution is None:
        return rms_norm_gated_residual
    return select_kernel(
        "residual",
        "rms_norm_gated_residual",
        dense_format_signature(("stream", "branch"), (torch.float32, branch_dtype)),
        solution=solution,
    )


# The public entry point selects a platform's fastest kernel (Gluon on
# gfx950); the portable Triton kernel is tested on every platform as well.
@pytest.mark.parametrize("solution", [None, "triton"])
@pytest.mark.parametrize("width", [8192, 3072, 1000])
@pytest.mark.parametrize("rows", [0, 1, 7, 28, 56, 112, 129, 224, 448])
@pytest.mark.parametrize("with_shared", [False, True])
@pytest.mark.parametrize(
    "branch_dtype, shared_dtype",
    [
        (torch.bfloat16, torch.bfloat16),
        # Ergo decode with the joint FP32 all-reduce: both FP32.
        (torch.float32, torch.float32),
        # Ergo prefill and decode above the joint reduction's row limit: an FP32
        # routed sum with BF16 shared rows.
        (torch.float32, torch.bfloat16),
    ],
)
def test_matches_unfused_pytorch_boundary(
    solution, rows, width, with_shared, branch_dtype, shared_dtype
):
    operands = _operands(
        rows,
        width,
        with_shared,
        seed=rows * 7 + width,
        branch_dtype=branch_dtype,
        shared_dtype=shared_dtype,
    )
    got_stream, got_next = _boundary(solution, branch_dtype)(*operands, EPS)
    want_stream, want_next = _unfused(*operands)
    assert got_stream.dtype == torch.float32 and got_next.dtype == torch.bfloat16
    if torch.version.hip is not None:
        # The kernel adds squares in the order of ROCm's F.rms_norm.
        torch.testing.assert_close(got_stream, want_stream, atol=0, rtol=0)
        torch.testing.assert_close(got_next, want_next, atol=0, rtol=0)
    else:
        torch.testing.assert_close(got_stream, want_stream, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(
            got_next.float(), want_next.float(), atol=0, rtol=2**-7
        )


def test_row_count_does_not_recompile():
    boundary = _boundary("triton", torch.bfloat16)
    operands = _operands(1, 8192, True, seed=0)
    boundary(*operands, EPS)
    with assert_no_triton_compile(_rms_norm_gated_residual_kernel):
        for rows in (2, 7, 16, 28, 56, 72, 112, 224, 448):
            boundary(*_operands(rows, 8192, True, seed=rows), EPS)


@pytest.mark.parametrize("solution", [None, "triton"])
def test_rejects_unpaired_shared_rows(solution):
    stream, branch, shared, _, *rest = _operands(2, 1024, True, seed=1)
    with pytest.raises(ValueError, match="come together"):
        _boundary(solution, branch.dtype)(stream, branch, shared, None, *rest, EPS)
