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

"""``--drafter-attention-split-grid`` is an opt-in for the draft's decode."""

import argparse
import sys
from pathlib import Path

import pytest

from tokenspeed.runtime.utils.server_args import ServerArgs

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ci_system.ci_register import register_cuda_ci

register_cuda_ci(est_time=10, suite="runtime-1gpu")


def dflash(**overrides):
    options = dict(
        model="x",
        speculative_algorithm="DFLASH",
        speculative_draft_model_path="draft",
        sampling_backend="flashinfer",
        enable_speculative_sampling=True,
    )
    options.update(overrides)
    return ServerArgs(**options)


def test_off_by_default():
    parser = argparse.ArgumentParser()
    ServerArgs.add_cli_args(parser)
    assert not parser.parse_args(["--model", "x"]).drafter_attention_split_grid
    on = parser.parse_args(["--model", "x", "--drafter-attention-split-grid"])
    assert on.drafter_attention_split_grid
    # A bitwise envelope does not turn it on: the flag is the opt-in.
    assert not ServerArgs(model="x", numerics="rl-bitwise").drafter_attention_split_grid


def test_the_batch_invariant_draft_refuses_it():
    """The batch-invariant leaf has no key split to widen."""
    with pytest.raises(ValueError, match="select different draft decode kernels"):
        dflash(
            drafter_attention_split_grid=True,
            enable_draft_forward_batch_invariant=True,
            numerics="rl-bitwise",
        )


def test_the_flag_reaches_the_runtime_dict():
    from tokenspeed.runtime.utils.env import (
        global_server_args_dict,
        global_server_args_dict_update,
    )

    key = "drafter_attention_split_grid"
    previous = global_server_args_dict[key]
    try:
        global_server_args_dict_update(ServerArgs(model="x"))
        assert global_server_args_dict[key] is False
        global_server_args_dict_update(dflash(drafter_attention_split_grid=True))
        assert global_server_args_dict[key] is True
    finally:
        global_server_args_dict[key] = previous
