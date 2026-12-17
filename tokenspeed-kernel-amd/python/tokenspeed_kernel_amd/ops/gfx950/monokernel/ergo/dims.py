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
"""Model dimensions of one Ergo rank of eight (attention TP8, routed experts EP8, shared expert TP8)."""

from tokenspeed_kernel_amd._triton import gl

WORLD = gl.constexpr(8)
HIDDEN = gl.constexpr(8192)
OWNED = gl.constexpr(HIDDEN // WORLD)  # hidden columns a rank owns: 1024
HEAD_DIM = gl.constexpr(128)
Q_HEADS = gl.constexpr(8)  # 64 / 8 query heads a rank
KV_HEADS = gl.constexpr(1)  # 8 / 8 KV heads a rank
ATTN = gl.constexpr(Q_HEADS * HEAD_DIM)  # 1024: the rank's slice of o_proj's input
# Sliding (RoPE) layers; every 4th layer is global (NoPE).
SLIDING_WINDOW = gl.constexpr(512)
EXPERTS = gl.constexpr(256)  # routed experts
TOP_K = gl.constexpr(8)
LOCAL_EXPERTS = gl.constexpr(EXPERTS // WORLD)  # 32 a rank under EP8
EXPERT_INTER = gl.constexpr(4096)  # routed expert intermediate (ReLU^2, not gated)
SHARED_INTER = gl.constexpr(8192)  # shared expert intermediate
SHARED_OWNED = gl.constexpr(SHARED_INTER // WORLD)  # 1024 a rank under TP8
MX_BLOCK = gl.constexpr(32)  # MXFP4 elements per E8M0 scale
# Every Ergo RMSNorm, including the per-expert output norm.
RMS_EPS = gl.constexpr(1e-12)
# The regular path's routed scaling factor (2 * sqrt(2)) is a runtime argument
# of the route stage.
