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

"""Launcher environment defaults and cluster topology discovery."""

from __future__ import annotations

import contextlib
import ctypes
import dataclasses
import os
import platform
import re
import socket
import subprocess
import sys
from collections.abc import Callable
from typing import TYPE_CHECKING

import psutil

if TYPE_CHECKING:
    from tokenspeed.runtime.distributed.mapping import Mapping

SLURM_STEP_NUM_NODES = "SLURM_STEP_NUM_NODES"
SLURM_NODEID = "SLURM_NODEID"
SLURM_STEP_NODELIST = "SLURM_STEP_NODELIST"

# Every node must compute the same rendezvous port without talking to any other
# node, so it is a constant rather than a function of any per-node value.
# TODO: a constant can still collide on the head node. The clean fix is for rank
# 0 to bind port 0 and publish the result to the followers, retrying on the
# close()->bind() race.
DIST_INIT_DEFAULT_PORT = 23456

_BRACKET_RE = re.compile(r"\[([^\]]*)\]")
_EPHEMERAL_RANGE_PATH = "/proc/sys/net/ipv4/ip_local_port_range"
# How long the allocator probe's child interpreter may take to import torch.
_ALLOCATOR_PROBE_TIMEOUT_S = 60


def _supports_allocator_setting(setting: str) -> bool:
    """Check the native parser without changing the launcher's allocator state."""
    # Even reading a snapshot initializes allocator settings, so keep capability
    # detection in a child without visible GPUs before worker processes fork.
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            f"import torch; torch.cuda.memory._set_allocator_settings({setting!r})",
        ],
        env=dict(
            os.environ,
            CUDA_VISIBLE_DEVICES="",
            HIP_VISIBLE_DEVICES="",
            ROCR_VISIBLE_DEVICES="",
        ),
        capture_output=True,
        text=True,
        timeout=_ALLOCATOR_PROBE_TIMEOUT_S,
    )
    if result.returncode == 0:
        return True
    name = setting.split(":", 1)[0]
    if (
        f"Unrecognized CachingAllocator option: {name}" in result.stderr
        or f"Unrecognized key '{name}'" in result.stderr
    ):
        return False
    raise RuntimeError(
        f"Cannot probe pinned allocator setting: {result.stderr.strip()}"
    )


# Pinned-allocator options that choose how a buffer is page-locked; either
# spelling of the registration switch counts as an explicit choice.
_HOST_REGISTRATION_SWITCHES = (
    "pinned_use_cuda_host_register",
    "pinned_use_hip_host_register",
)
_HOST_REGISTRATION_OPTIONS = (
    *_HOST_REGISTRATION_SWITCHES,
    "pinned_num_register_threads",
)
# PyTorch reads the first of these variables that is defined.
_ALLOCATOR_CONFIG_VARIABLES = (
    "PYTORCH_CUDA_ALLOC_CONF",
    "PYTORCH_HIP_ALLOC_CONF",
    "PYTORCH_ALLOC_CONF",
)
# hipHostMalloc page-locks a large buffer serially; malloc plus parallel
# hipHostRegister is faster, most of all on cloud VMs behind a virtualizing
# IOMMU, where serial allocation of a large Host L2 can hold startup for a long
# time.
ROCM_HOST_REGISTRATION_DEFAULT = (
    "pinned_use_hip_host_register:True",
    "pinned_num_register_threads:64",
)
# Kernel NUMA balancing migrates private anonymous pages between NUMA nodes.
# Registered pinned buffers (malloc plus hipHostRegister) are such pages, and
# each migration makes the GPU driver suspend all of the process's queues while
# it revalidates the registered range, stalling the forward pass. With the ROCm
# 7.2 runtime that PyTorch 2.14 bundles, hipHostMalloc memory is private
# anonymous memory too, so the serial hipHostMalloc that ROCm keeps while
# balancing is on does not avoid these migrations; set_process_memory_policy
# and set_pinned_host_memory_owner do.
NUMA_BALANCING_SYSCTL = "/proc/sys/kernel/numa_balancing"
# --pinned-host-memory values: who owns the pages behind pinned host buffers.
PINNED_HOST_MEMORY_OWNERS = ("driver",)
# ROCr reads this when it initializes. Unset or nonzero, hipHostMalloc maps
# ordinary pages and registers them with the GPU driver; 0 makes the driver
# allocate the pages itself (GTT memory).
ROCR_PAGED_USERPTR_ENV = "HSA_USERPTR_FOR_PAGED_MEM"


def numa_balancing_enabled(sysctl_path: str) -> bool:
    """Return whether kernel NUMA balancing is on.

    Args:
        sysctl_path: The ``kernel.numa_balancing`` sysctl file. Any nonzero
            mode (1 balances, 2 tiers memory) migrates pages. A kernel built
            without NUMA balancing has no such file.

    Returns:
        True when the sysctl holds a nonzero mode.
    """
    try:
        with open(sysctl_path) as sysctl:
            return sysctl.read().strip() != "0"
    except FileNotFoundError:
        return False


# --host-memory-policy values: the Linux memory policy the engine launcher sets
# before it starts the ranks (each rank inherits it).
HOST_MEMORY_POLICIES = ("interleave",)
# set_mempolicy(2) mode numbers (include/uapi/linux/mempolicy.h).
_MPOL_MODES = {"interleave": 3}
# set_mempolicy(2) system call numbers; glibc has no wrapper for it.
_SET_MEMPOLICY_SYSCALL = {"x86_64": 238, "aarch64": 237}


def allowed_numa_nodes(status_path: str) -> tuple[int, ...]:
    """Return the NUMA nodes this process may allocate from.

    Args:
        status_path: A ``/proc/<pid>/status`` file; its ``Mems_allowed_list``
            line (for example ``0-1`` or ``0,2-3``) lists the nodes the
            process's cpuset allows.

    Returns:
        The allowed node ids in ascending order.
    """
    with open(status_path) as status:
        for line in status:
            if line.startswith("Mems_allowed_list:"):
                nodes = []
                for part in line.split(":", 1)[1].strip().split(","):
                    first, _, last = part.partition("-")
                    nodes.extend(range(int(first), int(last or first) + 1))
                return tuple(nodes)
    raise ValueError(f"{status_path} has no Mems_allowed_list line")


def set_process_memory_policy(policy: str) -> None:
    """Set the calling thread's Linux memory policy over the allowed nodes.

    Processes started afterwards from this thread inherit the policy, and it
    survives exec, so the engine launcher calls this before it starts the
    ranks. Under an explicit policy, kernel NUMA balancing leaves a process's
    pages where they are (it only scans memory under the default,
    migrate-on-fault policy). On ROCm, migrating a page that the GPU driver
    has registered makes it suspend all of the process's queues while it
    revalidates the range (see ``NUMA_BALANCING_SYSCTL``).

    Args:
        policy: One of ``HOST_MEMORY_POLICIES``. ``interleave`` spreads
            allocations page by page over the nodes in ``Mems_allowed_list``.

    Raises:
        ValueError: For an unknown policy or a CPU architecture without a
            known ``set_mempolicy`` system call number.
        OSError: When the kernel refuses the policy.
    """
    if policy not in HOST_MEMORY_POLICIES:
        raise ValueError(
            f"memory policy must be one of {list(HOST_MEMORY_POLICIES)}, got {policy!r}"
        )
    machine = platform.machine()
    if machine not in _SET_MEMPOLICY_SYSCALL:
        raise ValueError(f"--host-memory-policy is not supported on {machine}")
    nodes = allowed_numa_nodes("/proc/self/status")
    word_bits = ctypes.sizeof(ctypes.c_ulong) * 8
    words = max(nodes) // word_bits + 1
    mask = (ctypes.c_ulong * words)()
    for node in nodes:
        mask[node // word_bits] |= 1 << (node % word_bits)
    libc = ctypes.CDLL(None, use_errno=True)
    # maxnode counts the mask's bits plus one: the kernel reads maxnode - 1.
    result = libc.syscall(
        ctypes.c_long(_SET_MEMPOLICY_SYSCALL[machine]),
        ctypes.c_int(_MPOL_MODES[policy]),
        mask,
        ctypes.c_ulong(words * word_bits + 1),
    )
    if result != 0:
        errno = ctypes.get_errno()
        raise OSError(
            errno,
            f"set_mempolicy({policy}, nodes {nodes}) failed: {os.strerror(errno)}",
        )


def set_pinned_host_memory_owner(owner: str) -> None:
    """Make the GPU driver own the pages of worker processes' pinned buffers.

    On ROCm, ``hipHostMalloc`` (PyTorch's pinned memory, so the retraction
    snapshot pool and Host L2 too, and communication libraries' host
    buffers) maps ordinary pages and registers them with the GPU driver.
    Linux may migrate such pages, for NUMA balancing or when it compacts
    memory for huge pages, and each migration makes the driver suspend all
    of the process's GPU queues while it revalidates the range (see
    ``NUMA_BALANCING_SYSCTL``). Pages the driver allocates itself (GTT
    memory) never move. They count against the driver's GTT size (about half
    of system memory by default), come from the GPU's NUMA node whatever the
    process's memory policy, and cannot be registered for RDMA.

    Processes started afterwards inherit the choice through
    ``ROCR_PAGED_USERPTR_ENV``. PyTorch must keep allocating pinned buffers
    with ``hipHostMalloc``: its malloc plus ``hipHostRegister`` path
    registers ordinary pages again, so ``set_pinned_allocator_default`` adds
    no registration default afterwards, and an explicit one is refused.

    Args:
        owner: One of ``PINNED_HOST_MEMORY_OWNERS``.

    Raises:
        ValueError: For an unknown owner, a PyTorch build without ROCm (CUDA
            pinned memory always belongs to the driver), a conflicting
            ``ROCR_PAGED_USERPTR_ENV`` value, or PyTorch host registration
            switched on in the allocator configuration.
    """
    import torch

    if owner not in PINNED_HOST_MEMORY_OWNERS:
        raise ValueError(
            f"pinned host memory owner must be one of "
            f"{list(PINNED_HOST_MEMORY_OWNERS)}, got {owner!r}"
        )
    if not torch.version.hip:
        raise ValueError(
            "--pinned-host-memory applies to ROCm only: CUDA pinned memory "
            "always belongs to the driver"
        )
    prior = os.environ.get(ROCR_PAGED_USERPTR_ENV)
    if prior not in (None, "0"):
        raise ValueError(
            f"--pinned-host-memory {owner} needs {ROCR_PAGED_USERPTR_ENV}=0, "
            f"got {prior!r}"
        )
    key = next(
        (name for name in _ALLOCATOR_CONFIG_VARIABLES if name in os.environ), None
    )
    if key is not None:
        for option in os.environ[key].split(","):
            name, _, value = option.strip().partition(":")
            if name in _HOST_REGISTRATION_SWITCHES and value.strip() == "True":
                raise ValueError(
                    f"--pinned-host-memory {owner} conflicts with {key}'s "
                    f"{option.strip()}: registered pages can move"
                )
    os.environ[ROCR_PAGED_USERPTR_ENV] = "0"


def set_pinned_allocator_default() -> None:
    """Default the pinned host allocator for fresh worker processes.

    Large pinned buffers take exact sizes. A helper thread checks freed
    blocks' events: when the forward thread checks them itself, for its
    per-step staging copies, a CUDA host function in flight (the captured
    grammar fill) can hold its ``cudaEventQuery`` for tens of milliseconds.
    On ROCm, buffers are also page-locked by parallel registration
    (``ROCM_HOST_REGISTRATION_DEFAULT``) unless any registration option is
    set, kernel NUMA balancing is on (see ``NUMA_BALANCING_SYSCTL``), or the
    GPU driver owns pinned pages (``ROCR_PAGED_USERPTR_ENV`` is 0, see
    ``set_pinned_host_memory_owner``), which registration would undo. Each
    setting applies only where the native allocator parses it.
    """
    import torch

    key = next(
        (name for name in _ALLOCATOR_CONFIG_VARIABLES if name in os.environ),
        "PYTORCH_ALLOC_CONF",
    )
    config = os.environ.get(key, "").strip().rstrip(",")
    added = False
    for default in (
        "pinned_max_round_threshold_mb:1024",
        "pinned_use_background_threads:True",
    ):
        if default.split(":", 1)[0] not in config and _supports_allocator_setting(
            default
        ):
            config = f"{config},{default}" if config else default
            added = True
    if (
        torch.version.hip
        and not any(option in config for option in _HOST_REGISTRATION_OPTIONS)
        and not numa_balancing_enabled(NUMA_BALANCING_SYSCTL)
        and os.environ.get(ROCR_PAGED_USERPTR_ENV) != "0"
        and _supports_allocator_setting(ROCM_HOST_REGISTRATION_DEFAULT[0])
    ):
        config = ",".join(filter(None, (config, *ROCM_HOST_REGISTRATION_DEFAULT)))
        added = True
    if added:
        os.environ[key] = config


def set_rocm_tool_registration_default() -> None:
    """Default ROCm worker processes to no profiler-tool registration with ROCr.

    Once a profiler tool registers with ROCr -- PyTorch's kineto does on every
    import -- ROCm 7.2 wraps each queue in an ``InterceptQueue`` whose staging
    buffer holds 256 packets. A larger backlog that wraps the ring is copied
    past that buffer and corrupts the host heap (fixed upstream after 7.2 by
    ROCm/rocm-systems#4066). Serving builds such a backlog whenever the host
    enqueues far ahead of a stalled stream, e.g. a forward that waits on a
    large Host KV cache load, and then crashes inside the HIP runtime.

    Unregistered, GPU profilers record no kernels. An explicit
    ``HSA_TOOLS_DISABLE_REGISTER`` (``0`` keeps GPU profiling, and the bug) and
    a tool attached at launch through ``ROCP_TOOL_LIBRARIES`` (``rocprofv3``)
    are kept.
    """
    import torch

    if not torch.version.hip:
        return
    if (
        "HSA_TOOLS_DISABLE_REGISTER" in os.environ
        or "ROCP_TOOL_LIBRARIES" in os.environ
    ):
        return
    os.environ["HSA_TOOLS_DISABLE_REGISTER"] = "1"


def _split_top_level(hostlist: str) -> list[str]:
    """Split a hostlist on commas that are outside ``[...]`` groups."""
    tokens: list[str] = []
    depth = 0
    current: list[str] = []
    for char in hostlist:
        if char == "[":
            depth += 1
        elif char == "]":
            depth -= 1
        if char == "," and depth == 0:
            tokens.append("".join(current))
            current = []
        else:
            current.append(char)
    tokens.append("".join(current))
    return [token.strip() for token in tokens if token.strip()]


def first_host(hostlist: str) -> str:
    """Return the first hostname of a Slurm-compressed hostlist.

    Args:
        hostlist: A hostlist such as ``cn10``, ``cn[10,15]``, ``cn[01-03,07]``
            or ``cn[01-02],dgx[1-2]``.

    Returns:
        The first hostname, with any range notation replaced by its lowest
        member and zero padding preserved.

    Raises:
        ValueError: If ``hostlist`` is empty.
    """
    tokens = _split_top_level(hostlist)
    if not tokens:
        raise ValueError(f"cannot parse an empty hostlist: {hostlist!r}")

    def take_first(match: re.Match[str]) -> str:
        spec = match.group(1)
        return spec.split(",")[0].split("-")[0]

    return _BRACKET_RE.sub(take_first, tokens[0])


def local_ipv4_addresses() -> set[str]:
    """Return every IPv4 address bound to a local interface."""
    return {
        addr.address
        for addrs in psutil.net_if_addrs().values()
        for addr in addrs
        if addr.family == socket.AF_INET
    }


def _interface_ipv4(iface: str) -> str | None:
    for addr in psutil.net_if_addrs().get(iface, ()):
        if addr.family == socket.AF_INET:
            return addr.address
    return None


def _local_routable_ipv4(env: dict[str, str]) -> str | None:
    """Return this node's own routable IPv4 address, or ``None``."""
    iface = env.get("NCCL_SOCKET_IFNAME")
    if iface:
        address = _interface_ipv4(iface)
        if address and not address.startswith("127."):
            return address
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            # No packet is sent; this only asks the kernel which source
            # address the default route would use.
            sock.connect(("8.8.8.8", 80))
            address = sock.getsockname()[0]
    except OSError:
        return None
    return None if address.startswith("127.") else address


def interface_for_host(host: str) -> str | None:
    """Return the local interface that carries the route to ``host``.

    Args:
        host: Address or hostname of the peer to be reached.

    Returns:
        The interface name, or ``None`` if no local interface owns the source
        address the kernel would use.
    """
    try:
        family, _, _, _, target = socket.getaddrinfo(
            host.strip("[]"), 9, socket.AF_UNSPEC, socket.SOCK_DGRAM
        )[0]
        with socket.socket(family, socket.SOCK_DGRAM) as sock:
            # No packet is sent; this only asks the kernel which source
            # address it would route from.
            sock.connect(target)
            source = sock.getsockname()[0]
    except OSError:
        return None

    for name, addrs in psutil.net_if_addrs().items():
        for addr in addrs:
            # psutil gives an IPv6 address with its zone ID (fe80::1%eth0).
            address = addr.address.split("%", 1)[0]
            if addr.family == family and address == source.split("%", 1)[0]:
                return name
    return None


def _resolve_head_ipv4(host: str, node_rank: int, env: dict[str, str]) -> str:
    try:
        address = socket.gethostbyname(host)
    except OSError as exc:
        raise ValueError(
            f"cannot resolve the head node {host!r} to an address "
            f"({exc}); pass --dist-init-addr <host>:<port> explicitly"
        ) from exc

    if address.startswith("127."):
        if node_rank != 0:
            raise ValueError(
                f"the head node {host!r} resolves to loopback ({address}) on this "
                "node, so it cannot be reached; pass --dist-init-addr "
                "<host>:<port> explicitly"
            )
        address = _local_routable_ipv4(env)
        if address is None:
            raise ValueError(
                f"the head node {host!r} resolves to loopback and no routable "
                "local address was found; set NCCL_SOCKET_IFNAME or pass "
                "--dist-init-addr <host>:<port> explicitly"
            )

    if node_rank == 0 and address not in local_ipv4_addresses():
        raise ValueError(
            f"derived head address {address} (from {host!r}) is not bound to any "
            "local interface, but this is node rank 0; pass --dist-init-addr "
            "<host>:<port> explicitly"
        )
    return address


def _ephemeral_port_range() -> tuple[int, int] | None:
    try:
        with open(_EPHEMERAL_RANGE_PATH) as handle:
            low, high = handle.read().split()[:2]
        return int(low), int(high)
    except (OSError, ValueError):
        return None


def check_dist_init_port(port: int) -> None:
    """Reject a rendezvous port the kernel may hand out to something else.

    Args:
        port: The port the distributed rendezvous would bind.

    Raises:
        ValueError: If ``port`` lies in the local ephemeral port range.
    """
    span = _ephemeral_port_range()
    if span is None:
        return
    low, high = span
    if low <= port <= high:
        raise ValueError(
            f"rendezvous port {port} lies in this host's ephemeral port range "
            f"({low}-{high}) and may be taken by an unrelated connection; pass "
            "--dist-init-addr <host>:<port> with a port outside that range"
        )


@dataclasses.dataclass(frozen=True)
class LauncherTopology:
    """Multi-node topology as reported by the launcher."""

    nnodes: int
    node_rank: int
    head_host: str
    dist_init_port: int
    source: str

    @property
    def dist_init_addr(self) -> str:
        return f"{self.head_host}:{self.dist_init_port}"


def _require_int(env: dict[str, str], name: str) -> int:
    raw = env.get(name)
    if raw is None:
        raise ValueError(
            f"{name} is unset but a multi-node step was detected; pass "
            "--nnodes/--node-rank/--dist-init-addr explicitly"
        )
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"{name}={raw!r} is not an integer") from exc


def detect_topology(env: dict[str, str] | None = None) -> LauncherTopology | None:
    """Derive the multi-node topology from the launcher environment.

    Args:
        env: Environment mapping to read; defaults to ``os.environ``.

    Returns:
        A :class:`LauncherTopology`, or ``None`` when the environment shows no
        evidence of a multi-node launch.

    Raises:
        ValueError: If a multi-node launch is detected but the topology cannot
            be resolved from it.
    """
    env = os.environ if env is None else env

    if env.get(SLURM_STEP_NUM_NODES) is None:
        return None
    nnodes = _require_int(env, SLURM_STEP_NUM_NODES)
    if nnodes <= 1:
        return None

    node_rank = _require_int(env, SLURM_NODEID)
    if not 0 <= node_rank < nnodes:
        raise ValueError(
            f"{SLURM_NODEID}={node_rank} is out of range for {SLURM_STEP_NUM_NODES}={nnodes}"
        )

    nodelist = env.get(SLURM_STEP_NODELIST)
    if not nodelist:
        raise ValueError(
            f"{SLURM_STEP_NODELIST} is unset but a multi-node step was detected; "
            "pass --dist-init-addr <host>:<port> explicitly"
        )

    return LauncherTopology(
        nnodes=nnodes,
        node_rank=node_rank,
        head_host=_resolve_head_ipv4(first_host(nodelist), node_rank, env),
        dist_init_port=DIST_INIT_DEFAULT_PORT,
        source="Slurm",
    )


def prepare_worker_start_context(
    device: str,
    mapping: Mapping,
    worker_count: int,
    configure_subprocess: Callable[[], contextlib.AbstractContextManager],
    *,
    stop_requested: Callable[[], bool] | None = None,
) -> Callable[[Mapping], contextlib.AbstractContextManager]:
    """Return the subprocess context for a worker's rank mapping."""
    # CPU affinity is a launch policy, so it uses the platform API directly.
    from tokenspeed_kernel.platform import prepare_worker_cpu_affinity

    device_ids = tuple(
        mapping.base_gpu_id + i * mapping.gpu_id_step for i in range(worker_count)
    )
    bind_cpu = prepare_worker_cpu_affinity(
        device, device_ids, stop_requested=stop_requested
    )
    if bind_cpu is None:
        return lambda _: configure_subprocess()

    @contextlib.contextmanager
    def start_context(rank_mapping: Mapping):
        # The native host and its new threads inherit the spawning thread's mask.
        with bind_cpu(rank_mapping.gpu_id), configure_subprocess():
            yield

    return start_context
