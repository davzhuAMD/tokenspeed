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

"""--pinned-host-memory driver: pinned host buffers Linux cannot migrate."""

import argparse
import errno
import json
import os
import platform
import subprocess
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

from tokenspeed.runtime.utils import launcher  # noqa: E402
from tokenspeed.runtime.utils.server_args import ServerArgs  # noqa: E402

register_cuda_ci(est_time=60, suite="runtime-1gpu")

rocm_only = pytest.mark.skipif(
    not torch.version.hip, reason="only ROCm lets a process choose who owns pages"
)


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    for key in (launcher.ROCR_PAGED_USERPTR_ENV, *launcher._ALLOCATOR_CONFIG_VARIABLES):
        monkeypatch.delenv(key, raising=False)


def test_unknown_owner_is_refused():
    with pytest.raises(ValueError, match="pinned host memory owner"):
        launcher.set_pinned_host_memory_owner("process")
    assert launcher.ROCR_PAGED_USERPTR_ENV not in os.environ


@pytest.mark.skipif(bool(torch.version.hip), reason="ROCm accepts the option")
def test_non_rocm_build_is_refused():
    with pytest.raises(ValueError, match="ROCm only"):
        launcher.set_pinned_host_memory_owner("driver")
    assert launcher.ROCR_PAGED_USERPTR_ENV not in os.environ


@rocm_only
def test_driver_owner_reaches_worker_processes():
    launcher.set_pinned_host_memory_owner("driver")
    child = subprocess.run(
        [
            sys.executable,
            "-c",
            f"import os; print(os.environ[{launcher.ROCR_PAGED_USERPTR_ENV!r}])",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert child.stdout.strip() == "0"


@rocm_only
def test_conflicting_rocr_setting_is_refused(monkeypatch):
    monkeypatch.setenv(launcher.ROCR_PAGED_USERPTR_ENV, "1")
    with pytest.raises(ValueError, match="needs HSA_USERPTR_FOR_PAGED_MEM=0"):
        launcher.set_pinned_host_memory_owner("driver")
    assert os.environ[launcher.ROCR_PAGED_USERPTR_ENV] == "1"


@rocm_only
@pytest.mark.parametrize("key", launcher._ALLOCATOR_CONFIG_VARIABLES)
@pytest.mark.parametrize("switch", launcher._HOST_REGISTRATION_SWITCHES)
def test_explicit_host_registration_is_refused(monkeypatch, key, switch):
    # malloc plus hipHostRegister pins ordinary pages, which can move again.
    monkeypatch.setenv(key, f"max_split_size_mb:64,{switch}:True")
    with pytest.raises(ValueError, match="registered pages can move"):
        launcher.set_pinned_host_memory_owner("driver")
    assert launcher.ROCR_PAGED_USERPTR_ENV not in os.environ


@rocm_only
def test_only_the_variable_pytorch_reads_counts(monkeypatch):
    # PyTorch reads the first defined variable; a later one is ignored.
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "pinned_use_hip_host_register:False")
    monkeypatch.setenv("PYTORCH_ALLOC_CONF", "pinned_use_hip_host_register:True")
    launcher.set_pinned_host_memory_owner("driver")
    assert os.environ[launcher.ROCR_PAGED_USERPTR_ENV] == "0"
    assert os.environ["PYTORCH_CUDA_ALLOC_CONF"] == "pinned_use_hip_host_register:False"


def test_cli_option_is_opt_in():
    parser = argparse.ArgumentParser()
    ServerArgs.add_cli_args(parser)
    assert parser.parse_args(["--model", "x"]).pinned_host_memory is None
    for owner in launcher.PINNED_HOST_MEMORY_OWNERS:
        parsed = parser.parse_args(["--model", "x", "--pinned-host-memory", owner])
        assert parsed.pinned_host_memory == owner
    with pytest.raises(SystemExit):
        parser.parse_args(["--model", "x", "--pinned-host-memory", "typo"])


# A fresh worker allocates a pinned buffer the way the retraction snapshot pool
# and Host L2 do, then asks Linux to migrate its pages with move_pages(2), the
# migration path compaction and NUMA balancing share. Driver pages are refused
# (EFAULT: the mapping is not migratable); ordinary pages would be moved.
_WORKER = """
import ctypes, json, os, sys
import torch
nbytes = 64 << 20
buffer = torch.empty(nbytes, dtype=torch.uint8, pin_memory=True)
buffer.copy_(torch.randint(0, 256, (nbytes,), dtype=torch.uint8))
first = (buffer.data_ptr() + 4095) // 4096 * 4096
pages = [first + offset for offset in range(0, nbytes - 4096, nbytes // 16)]
syscall = ctypes.CDLL(None, use_errno=True).syscall
syscall.restype = ctypes.c_long
status = (ctypes.c_int * len(pages))()
nodes = (ctypes.c_int * len(pages))()  # node 0: present on every host
result = syscall(
    ctypes.c_long(int(sys.argv[1])), ctypes.c_int(0), ctypes.c_ulong(len(pages)),
    (ctypes.c_void_p * len(pages))(*pages), nodes, status, ctypes.c_int(2))
device = buffer.to("cuda", non_blocking=True)
torch.cuda.synchronize()
print(json.dumps({
    "result": result,
    "status": list(status),
    "is_pinned": buffer.is_pinned(),
    "round_trip": bool(torch.equal(device.cpu(), buffer)),
}))
"""
_MOVE_PAGES_SYSCALL = {"x86_64": 279, "aarch64": 239}


@rocm_only
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a ROCm GPU")
@pytest.mark.skipif(
    platform.machine() not in _MOVE_PAGES_SYSCALL, reason="move_pages(2) number"
)
def test_driver_owned_pinned_buffer_cannot_migrate():
    launcher.set_pinned_host_memory_owner("driver")
    child = subprocess.run(
        [sys.executable, "-c", _WORKER, str(_MOVE_PAGES_SYSCALL[platform.machine()])],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert child.returncode == 0, child.stdout + child.stderr
    outcome = json.loads(child.stdout.strip().splitlines()[-1])
    assert outcome["is_pinned"] and outcome["round_trip"]
    assert outcome["status"] == [-errno.EFAULT] * len(outcome["status"]), outcome
