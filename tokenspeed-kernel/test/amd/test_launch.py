# MIT License
#
# Copyright (c) 2026 LightSeek Foundation <contact@lightseek.org>
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""CPU-only contracts of the launch helpers the AMD kernels share."""

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("tokenspeed_kernel_amd", reason="AMD kernel package is optional")

from tokenspeed_kernel_amd.ops import _launch  # noqa: E402


@pytest.mark.parametrize(
    "n, expected",
    [(0, 1), (1, 1), (2, 2), (3, 4), (64, 64), (65, 128), (2**31 + 1, 2**32)],
)
def test_next_power_of_2(n, expected):
    assert _launch.next_power_of_2(n) == expected


def test_num_compute_units_follows_the_current_gpu(monkeypatch):
    units = [256, 128]
    current = 0
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda index: SimpleNamespace(multi_processor_count=units[index]),
    )
    monkeypatch.setattr(torch.cuda, "current_device", lambda: current)
    _launch._compute_units.cache_clear()
    try:
        assert _launch.num_compute_units(1) == 128
        assert _launch.num_compute_units(torch.device("cuda", 1)) == 128
        # A device without an index is whichever GPU is current at the call.
        assert _launch.num_compute_units(torch.device("cuda")) == 256
        current = 1
        assert _launch.num_compute_units(torch.device("cuda")) == 128
    finally:
        _launch._compute_units.cache_clear()
