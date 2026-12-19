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

"""Device facts and launch-side helpers shared by the gfx950 and gfx1250 kernels."""

import functools

import torch
from tokenspeed_kernel_amd._triton import gluon

# A gfx950 and a gfx1250 GPU each have 8 XCDs (chiplets), every one with its own
# L2. Workgroup i of a launch runs on XCD i % NUM_XCDS.
NUM_XCDS = 8
# Compute units of a whole gfx950 or gfx1250 GPU, for configurations tuned on
# one. A launch that follows the GPU it runs on uses ``num_compute_units``.
NUM_COMPUTE_UNITS = 256


@functools.cache
def _compute_units(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def num_compute_units(device: torch.device | int) -> int:
    """Compute units of ``device``: a GPU index, or a device, which means the
    current GPU when it has no index. Each GPU is queried once."""
    index = device if isinstance(device, int) else device.index
    return _compute_units(torch.cuda.current_device() if index is None else index)


@gluon.constexpr_function
def next_power_of_2(n: int) -> int:
    """Smallest power of two at least ``n``, and at least 1, so that an empty
    batch still gets a valid tile (``triton.next_power_of_2(0)`` is 0)."""
    return 1 << (max(n, 1) - 1).bit_length()


def check_aligned(kernel: str, alignment: int, **tensors: torch.Tensor) -> None:
    """Raise unless every tensor starts on an ``alignment``-byte boundary, for a
    kernel that states this alignment instead of specializing on it."""
    for name, tensor in tensors.items():
        if tensor.data_ptr() % alignment:
            raise ValueError(
                f"{kernel} needs a {alignment}-byte aligned {name}; got "
                f"{tensor.data_ptr():#x}"
            )
