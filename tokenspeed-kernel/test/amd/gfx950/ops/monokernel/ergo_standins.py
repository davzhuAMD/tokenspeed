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

"""Host stand-ins for the Ergo stages' producers in single-stage tests."""

from __future__ import annotations

import torch
from monokernel_testing import fill, fill_words
from tokenspeed_kernel_amd.ops.gfx950.monokernel.ergo import attn_boundary
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import Plan, launch_tag

# The attention boundary's FFN-input regions that the router and shared-up
# stages read: whole BF16 rows as plain words, and a flag per [rank][task].
XIN_REGIONS = tuple(r for r in attn_boundary.regions() if r[0] in ("xin", "xflag"))
XIN_PEERS = ("xin", "xflag")
XIN_FLAGS = ("xflag",)


def fill_xin(scratch: torch.Tensor, plan: Plan, x: torch.Tensor, step: int) -> None:
    """Publish BF16 rows ``x [rows, 8192]`` in ``xin`` with every rank's
    boundary flags raised, as the eight ranks' ``bnd2`` tasks would for the
    launch at ``step`` (its parity's copy of the peer regions)."""
    copy = step & 1
    flags = torch.ones(
        dict(XIN_REGIONS)["xflag"], dtype=torch.int32, device=scratch.device
    )
    for row in range(x.shape[0]):
        fill_words(
            scratch,
            plan,
            "xin",
            x[row].contiguous().view(torch.int32),
            row=row,
            copy=copy,
        )
        fill(scratch, plan, "xflag", flags, launch_tag(step, 0), row=row, copy=copy)
