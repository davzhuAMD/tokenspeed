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

"""``--drafter-fused-reduce-norm`` is an opt-in for the draft's layer boundaries."""

import argparse
import sys
from pathlib import Path

from tokenspeed.runtime.utils.server_args import ServerArgs

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ci_system.ci_register import register_cuda_ci

register_cuda_ci(est_time=10, suite="runtime-1gpu")


def test_off_by_default():
    parser = argparse.ArgumentParser()
    ServerArgs.add_cli_args(parser)
    assert not parser.parse_args(["--model", "x"]).drafter_fused_reduce_norm
    on = parser.parse_args(["--model", "x", "--drafter-fused-reduce-norm"])
    assert on.drafter_fused_reduce_norm


def test_the_flag_reaches_the_runtime_dict():
    from tokenspeed.runtime.utils.env import (
        global_server_args_dict,
        global_server_args_dict_update,
    )

    key = "drafter_fused_reduce_norm"
    previous = global_server_args_dict[key]
    try:
        global_server_args_dict_update(ServerArgs(model="x"))
        assert global_server_args_dict[key] is False
        global_server_args_dict_update(
            ServerArgs(model="x", drafter_fused_reduce_norm=True)
        )
        assert global_server_args_dict[key] is True
    finally:
        global_server_args_dict[key] = previous
