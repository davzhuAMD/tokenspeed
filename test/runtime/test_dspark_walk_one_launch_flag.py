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

"""``--dspark-walk-one-launch`` is an opt-in for a DSpark drafter's walk."""

import argparse
import sys
from pathlib import Path

import pytest

from tokenspeed.runtime.utils.server_args import ServerArgs

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ci_system.ci_register import register_cuda_ci

register_cuda_ci(est_time=10, suite="runtime-1gpu")


def test_off_by_default():
    parser = argparse.ArgumentParser()
    ServerArgs.add_cli_args(parser)
    assert not parser.parse_args(["--model", "x"]).dspark_walk_one_launch
    on = parser.parse_args(["--model", "x", "--dspark-walk-one-launch"])
    assert on.dspark_walk_one_launch
    assert not ServerArgs(model="x").dspark_walk_one_launch


def test_other_drafters_refuse_it():
    """Only a DSpark drafter walks a Markov chain over the vocab shards."""
    with pytest.raises(ValueError, match="applies to --speculative-algorithm DSPARK"):
        ServerArgs(
            model="x",
            speculative_algorithm="DFLASH",
            speculative_draft_model_path="draft",
            sampling_backend="flashinfer",
            enable_speculative_sampling=True,
            dspark_walk_one_launch=True,
        )
    with pytest.raises(ValueError, match="applies to --speculative-algorithm DSPARK"):
        ServerArgs(model="x", dspark_walk_one_launch=True)
