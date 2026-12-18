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
"""--host-memory-policy sets a Linux memory policy the engine ranks inherit."""

import argparse
import platform
import subprocess
import sys

import pytest

from tokenspeed.runtime.utils.launcher import (
    HOST_MEMORY_POLICIES,
    allowed_numa_nodes,
    set_process_memory_policy,
)
from tokenspeed.runtime.utils.server_args import ServerArgs

pytestmark = pytest.mark.skipif(
    platform.system() != "Linux" or platform.machine() not in ("x86_64", "aarch64"),
    reason="set_mempolicy(2) is called through the Linux x86_64/aarch64 syscall",
)


def _policies(numa_maps: str) -> set[str]:
    """The policy column of /proc/<pid>/numa_maps, without the node list."""
    return {line.split()[1].split(":")[0] for line in numa_maps.splitlines()}


def test_allowed_numa_nodes_parses_ranges(tmp_path):
    status = tmp_path / "status"
    status.write_text("Name:\tpython\nMems_allowed_list:\t0,2-3\nVmRSS:\t1 kB\n")
    assert allowed_numa_nodes(str(status)) == (0, 2, 3)
    status.write_text("Name:\tpython\n")
    with pytest.raises(ValueError, match="Mems_allowed_list"):
        allowed_numa_nodes(str(status))


def test_interleave_applies_and_is_inherited_across_exec():
    # A fresh interpreter, so this test process keeps its own policy.
    script = (
        "import subprocess\n"
        "from tokenspeed.runtime.utils.launcher import set_process_memory_policy\n"
        "set_process_memory_policy('interleave')\n"
        "print(open('/proc/self/numa_maps').read(), end='')\n"
        "print('---')\n"
        "print(subprocess.run(['cat', '/proc/self/numa_maps'], capture_output=True,"
        " text=True, check=True).stdout, end='')\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=True
    ).stdout
    own, child = out.split("---\n")
    # Areas without a policy of their own report the process policy.
    assert "interleave" in _policies(own)
    assert _policies(child) == {"interleave"}, child


def test_unknown_policy_is_refused():
    with pytest.raises(ValueError, match="memory policy"):
        set_process_memory_policy("bind")


def test_cli_option_is_opt_in():
    parser = argparse.ArgumentParser()
    ServerArgs.add_cli_args(parser)
    assert parser.parse_args(["--model", "x"]).host_memory_policy is None
    for policy in HOST_MEMORY_POLICIES:
        parsed = parser.parse_args(["--model", "x", "--host-memory-policy", policy])
        assert parsed.host_memory_policy == policy
    with pytest.raises(SystemExit):
        parser.parse_args(["--model", "x", "--host-memory-policy", "typo"])
