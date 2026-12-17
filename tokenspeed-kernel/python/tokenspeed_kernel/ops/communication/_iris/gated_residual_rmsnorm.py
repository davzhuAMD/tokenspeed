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

"""Row-owned Lamport all-reduce fused with a gated sandwich-norm boundary.

The reduction is ``LamportResidualRMSNorm``'s (same mailboxes and chunk
workgroups); only the workgroup that finishes each row differs. It applies
an output-gain RMSNorm to the reduced BF16 row, updates the FP32 residual
stream with per-channel gate coefficients and normalizes the result for the
next projection, as ``rms_norm_gated_residual`` does for a reduced branch.
"""

import torch
from tokenspeed_kernel._triton import gl, gluon, triton
from tokenspeed_kernel.ops.communication._iris.all_reduce import (
    _iris_subgroup_any,
    iris_arch_policy,
)
from tokenspeed_kernel.ops.communication._iris.residual_rmsnorm import (
    LamportResidualRMSNorm,
    _iris_residual_rmsnorm_chunk,
)


@gluon.jit
def _iris_gated_residual_finish(
    gather_ptr,
    stream_ptr,
    branch_weight_ptr,
    branch_coefficient_ptr,
    stream_coefficient_ptr,
    next_weight_ptr,
    out_stream_ptr,
    out_next_ptr,
    row,
    WIDTH: gl.constexpr,
    EPS: gl.constexpr,
    ELEMENTS_PER_THREAD: gl.constexpr,
    NUM_WARPS: gl.constexpr,
):
    """Wait for a reduced BF16 row, then run the gated boundary on it.

    ``stream = c_branch * (rmsnorm(reduced) * w_branch) + c_stream * stream``
    and ``next = bf16(rmsnorm(stream) * w_next)``, every product and sum
    rounded separately in FP32. Columns past ``WIDTH`` load as zeros and are
    neither awaited nor stored.
    """
    PAIRS: gl.constexpr = WIDTH // 2
    THREADS: gl.constexpr = 64 * NUM_WARPS
    BLOCK: gl.constexpr = THREADS * ELEMENTS_PER_THREAD
    WORDS: gl.constexpr = ELEMENTS_PER_THREAD // 2
    gl.static_assert(WIDTH <= BLOCK)
    layout: gl.constexpr = gl.BlockedLayout(
        [ELEMENTS_PER_THREAD], [64], [NUM_WARPS], [0]
    )
    word_layout: gl.constexpr = gl.BlockedLayout(
        [1, WORDS], [64, 1], [NUM_WARPS, 1], [1, 0]
    )
    # Overlap the stream, gain and coefficient reads with the wait.
    columns = gl.arange(0, BLOCK, layout=layout)
    in_row = columns < WIDTH
    offsets = row * WIDTH + columns
    stream = gl.amd.cdna4.buffer_load(stream_ptr, offsets, mask=in_row, other=0.0)
    branch_weight = gl.amd.cdna4.buffer_load(
        branch_weight_ptr, columns, mask=in_row, other=0.0
    )
    branch_coefficient = gl.amd.cdna4.buffer_load(
        branch_coefficient_ptr, columns, mask=in_row, other=0.0
    )
    stream_coefficient = gl.amd.cdna4.buffer_load(
        stream_coefficient_ptr, columns, mask=in_row, other=0.0
    )
    next_weight = gl.amd.cdna4.buffer_load(
        next_weight_ptr, columns, mask=in_row, other=0.0
    )
    lane = gl.arange(0, THREADS, layout=gl.SliceLayout(1, word_layout))
    word = gl.arange(0, WORDS, layout=gl.SliceLayout(0, word_layout))
    pair = lane[:, None] * WORDS + word[None, :]
    pair_in_row = pair < PAIRS
    word_offsets = row * PAIRS + pair
    mailbox = gather_ptr.to(gl.pointer_type(gl.uint32), bitcast=True)
    words = gl.amd.cdna4.buffer_load(
        mailbox, word_offsets, mask=pair_in_row, other=0, cache=".cv"
    )
    missing = gl.max(((words >> 16) == 0x8000).to(gl.int32), 1)
    while _iris_subgroup_any(missing):
        words = gl.amd.cdna4.buffer_load(
            mailbox, word_offsets, mask=pair_in_row, other=0, cache=".cv"
        )
        missing = gl.max(((words >> 16) == 0x8000).to(gl.int32), 1)
    # Restore the empty markers for the row's next launch.
    gl.amd.cdna4.buffer_store(
        gl.full_like(words, 0x80000000),
        mailbox,
        word_offsets,
        mask=pair_in_row,
        cache=".wt",
    )
    even = (words << 16).to(gl.float32, bitcast=True)
    odd = (words & 0xFFFF0000).to(gl.float32, bitcast=True)
    reduced = gl.convert_layout(gl.reshape(gl.join(even, odd), [BLOCK]), layout)
    rstd = gl.rsqrt(gl.sum(reduced * reduced, 0) / WIDTH + EPS)
    branch = branch_weight * (rstd * reduced)
    stream = branch_coefficient * branch + stream_coefficient * stream
    gl.amd.cdna4.buffer_store(stream, out_stream_ptr, offsets, mask=in_row)
    rstd = gl.rsqrt(gl.sum(stream * stream, 0) / WIDTH + EPS)
    gl.amd.cdna4.buffer_store(
        (next_weight * (rstd * stream)).to(gl.bfloat16),
        out_next_ptr,
        offsets,
        mask=in_row,
    )


@gluon.jit(do_not_specialize=["rows"])
def iris_lamport_gated_residual_rmsnorm(
    input_ptr,
    stream_ptr,
    branch_weight_ptr,
    branch_coefficient_ptr,
    stream_coefficient_ptr,
    next_weight_ptr,
    out_stream_ptr,
    out_next_ptr,
    scatter_ptr,
    gather_ptr,
    heaps,
    rows,
    RANK: gl.constexpr,
    WIDTH: gl.constexpr,
    MAX_LOCAL_ROWS: gl.constexpr,
    EPS: gl.constexpr,
    CHUNKS: gl.constexpr,
    ELEMENTS_PER_THREAD: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    PEER_SIGNAL_STORE_CACHE: gl.constexpr,
    WAIT_STORES: gl.constexpr,
):
    """All-reduce BF16 branch rows across TP4/TP8, then run the gated boundary.

    Grid (rows, CHUNKS + 1). Workgroups (row, c < CHUNKS) are
    ``LamportResidualRMSNorm``'s: they move column chunk c of the row to its
    owner, which sums the partials in FP32 rank order, rounds once to BF16
    and broadcasts the row. Workgroup (row, CHUNKS) waits for the reduced row
    and writes the new FP32 stream and the BF16 next input
    (``_iris_gated_residual_finish``). Negative zero is sent as zero.
    """
    gl.static_assert(len(heaps) == 4 or len(heaps) == 8)
    row = gl.program_id(0)
    role = gl.program_id(1)
    if role == CHUNKS:
        _iris_gated_residual_finish(
            gather_ptr,
            stream_ptr,
            branch_weight_ptr,
            branch_coefficient_ptr,
            stream_coefficient_ptr,
            next_weight_ptr,
            out_stream_ptr,
            out_next_ptr,
            row,
            WIDTH,
            EPS,
            ELEMENTS_PER_THREAD,
            NUM_WARPS,
        )
    else:
        # The chunk workgroups read no route weights or shared rows here.
        _iris_residual_rmsnorm_chunk(
            input_ptr,
            input_ptr,
            input_ptr,
            scatter_ptr,
            gather_ptr,
            heaps,
            row,
            role,
            rows,
            RANK,
            WIDTH,
            MAX_LOCAL_ROWS,
            CHUNKS,
            NUM_WARPS,
            PEER_SIGNAL_STORE_CACHE,
            WAIT_STORES,
            False,
            1,
            False,
        )


def lamport_gated_residual_rmsnorm(
    state: LamportResidualRMSNorm,
    tensor: torch.Tensor,
    stream: torch.Tensor,
    branch_weight: torch.Tensor,
    branch_coefficient: torch.Tensor,
    stream_coefficient: torch.Tensor,
    next_weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Launch the fused reduction and gated boundary on ``state``'s mailboxes.

    See ``tokenspeed_kernel.ops.communication.iris.iris_lamport_gated_residual_rmsnorm``.
    """
    rows, width = tensor.shape
    if not 0 < rows <= state.max_rows or width != state.width:
        raise ValueError(
            f"{rows} rows of width {width} exceed the prepared "
            f"{state.max_rows} x {state.width} reduction"
        )
    if tensor.dtype != torch.bfloat16:
        raise ValueError("the branch partial must be BF16")
    if stream.shape != (rows, width) or stream.dtype != torch.float32:
        raise ValueError("the residual stream must be FP32 with the partial's shape")
    for name, vector in (
        ("branch_weight", branch_weight),
        ("branch_coefficient", branch_coefficient),
        ("stream_coefficient", stream_coefficient),
        ("next_weight", next_weight),
    ):
        if vector.shape != (width,) or vector.dtype != torch.float32:
            raise ValueError(f"{name} must be an FP32 vector over the row width")
    # Local layout fix-ups only: every rank still runs the same launch.
    if not tensor.is_contiguous() or tensor.data_ptr() % 4:
        tensor = tensor.clone(memory_format=torch.contiguous_format)
    stream = stream.contiguous()
    out_stream = torch.empty_like(stream)
    out_next = torch.empty((rows, width), dtype=torch.bfloat16, device=stream.device)
    world_size = state.peers.world_size
    policy = iris_arch_policy()
    iris_lamport_gated_residual_rmsnorm[(rows, state.CHUNKS + 1)](
        tensor,
        stream,
        branch_weight.contiguous(),
        branch_coefficient.contiguous(),
        stream_coefficient.contiguous(),
        next_weight.contiguous(),
        out_stream,
        out_next,
        state.scatter,
        state.gather,
        state.peers.addresses[:world_size],
        rows,
        RANK=state.peers.rank,
        WIDTH=width,
        MAX_LOCAL_ROWS=state.max_local_rows,
        EPS=eps,
        CHUNKS=state.CHUNKS,
        ELEMENTS_PER_THREAD=triton.next_power_of_2(
            triton.cdiv(width, 64 * state.NUM_WARPS)
        ),
        NUM_WARPS=state.NUM_WARPS,
        PEER_SIGNAL_STORE_CACHE=policy.peer_signal_store,
        WAIT_STORES=policy.wait_stores,
        num_warps=state.NUM_WARPS,
        # Each product and sum of the boundary rounds separately.
        enable_fp_fusion=False,
    )
    return out_stream, out_next
