"""Current and peak memory of a process of the same user, read while it runs (contract 8.6).

One process cannot read another's ``ru_maxrss`` (only its own and its waited-for children's),
and sampling misses short peaks (psutil sampling saw at most 250.5 MB of a 300 MB touch that
macOS reported as a 317.0 MB peak [TS3]); every platform keeps a peak counter of its own:

* **macOS**: ``proc_pid_rusage(pid, RUSAGE_INFO_V4)``: ``ri_phys_footprint`` (the current
  footprint, what Activity Monitor shows: resident plus compressed and swapped anonymous
  memory) and ``ri_lifetime_max_phys_footprint`` (its peak over the process's life).
* **Linux**: ``/proc/<pid>/status``: ``VmRSS`` and ``VmHWM`` (the peak resident set).
  :func:`reset_peak` writes ``5`` to ``/proc/<pid>/clear_refs``, which sets ``VmHWM`` back to
  the current ``VmRSS`` (proc(5)), so a peak counts from the baseline on.
* **Windows**: psutil ``memory_info()``: ``wset`` and ``peak_wset`` (working set), plus
  ``private`` and ``peak_pagefile`` (committed private bytes) as extras.

:func:`cgroup_memory` reads the cgroup v2 limits and counters of the calling process on Linux
(``memory.max``, ``memory.peak``, ``memory.events``), which the CI ``memory-cap`` job checks.
No sampling thread anywhere: a third GIL-active thread raised UI stalls [G13].
"""

from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path
from typing import Any, Final

__all__ = ["cgroup_memory", "peak", "reset_peak", "sample"]

#: The platform the counters come from (a plain ``str``, so every branch stays type-checked).
PLATFORM: str = sys.platform

RUSAGE_INFO_V4: Final = 4

#: The ``rusage_info_v4`` fields up to ``ri_runnable_time`` (``<sys/resource.h>``), all
#: ``uint64_t`` after the 16-byte UUID.
_V4_FIELDS: Final = (
    "ri_user_time",
    "ri_system_time",
    "ri_pkg_idle_wkups",
    "ri_interrupt_wkups",
    "ri_pageins",
    "ri_wired_size",
    "ri_resident_size",
    "ri_phys_footprint",
    "ri_proc_start_abstime",
    "ri_proc_exit_abstime",
    "ri_child_user_time",
    "ri_child_system_time",
    "ri_child_pkg_idle_wkups",
    "ri_child_interrupt_wkups",
    "ri_child_pageins",
    "ri_child_elapsed_abstime",
    "ri_diskio_bytesread",
    "ri_diskio_byteswritten",
    "ri_cpu_time_qos_default",
    "ri_cpu_time_qos_maintenance",
    "ri_cpu_time_qos_background",
    "ri_cpu_time_qos_utility",
    "ri_cpu_time_qos_legacy",
    "ri_cpu_time_qos_user_initiated",
    "ri_cpu_time_qos_user_interactive",
    "ri_billed_system_time",
    "ri_serviced_system_time",
    "ri_logical_writes",
    "ri_lifetime_max_phys_footprint",
    "ri_instructions",
    "ri_cycles",
    "ri_billed_energy",
    "ri_serviced_energy",
    "ri_interval_max_phys_footprint",
    "ri_runnable_time",
)


class _RusageInfoV4(ctypes.Structure):
    _fields_ = [("ri_uuid", ctypes.c_uint8 * 16)] + [(name, ctypes.c_uint64) for name in _V4_FIELDS]


_libproc: Any = None


def _mac_sample(pid: int) -> dict[str, int]:
    global _libproc  # noqa: PLW0603  (loaded once, on first use)
    if _libproc is None:
        lib = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
        lib.proc_pid_rusage.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        lib.proc_pid_rusage.restype = ctypes.c_int
        _libproc = lib
    info = _RusageInfoV4()
    if _libproc.proc_pid_rusage(pid, RUSAGE_INFO_V4, ctypes.byref(info)) != 0:
        err = ctypes.get_errno()
        raise OSError(err, f"proc_pid_rusage({pid}): {os.strerror(err)}")
    return {
        "current": int(info.ri_phys_footprint),
        "peak": int(info.ri_lifetime_max_phys_footprint),
        "rss": int(info.ri_resident_size),
    }


def _linux_sample(pid: int) -> dict[str, int]:
    values: dict[str, int] = {}
    with Path(f"/proc/{pid}/status").open(encoding="ascii", errors="replace") as fh:
        for line in fh:
            key, _, rest = line.partition(":")
            if key in ("VmRSS", "VmHWM"):
                values[key] = int(rest.split()[0]) * 1024  # kB
    return {"current": values.get("VmRSS", 0), "peak": values.get("VmHWM", 0)}


def _windows_sample(pid: int) -> dict[str, int]:
    import psutil

    info: Any = psutil.Process(pid).memory_info()
    return {
        "current": int(info.wset),
        "peak": int(info.peak_wset),
        "private": int(getattr(info, "private", 0)),
        "peak_pagefile": int(getattr(info, "peak_pagefile", 0)),
    }


def sample(pid: int) -> dict[str, int]:
    """``{"current": bytes, "peak": bytes, ...}`` of process ``pid`` (see the module notes for
    what each platform counts); extra keys are platform-specific."""
    if PLATFORM == "darwin":
        return _mac_sample(pid)
    if PLATFORM.startswith("linux"):
        return _linux_sample(pid)
    return _windows_sample(pid)


def peak(pid: int) -> int:
    """The peak counter of process ``pid`` in bytes."""
    return sample(pid)["peak"]


def reset_peak(pid: int) -> bool:
    """Start the peak counter of ``pid`` again from its current size where the platform allows
    it (Linux ``clear_refs``); False elsewhere (macOS and Windows keep the lifetime peak, so a
    baseline taken later is compared against a peak that may include start-up)."""
    if not PLATFORM.startswith("linux"):
        return False
    try:
        Path(f"/proc/{pid}/clear_refs").write_text("5", encoding="ascii")
    except OSError:
        return False
    return True


def _cgroup_dir() -> Path | None:
    """The cgroup v2 directory of this process (``0::/path`` in ``/proc/self/cgroup``)."""
    try:
        lines = Path("/proc/self/cgroup").read_text(encoding="ascii").splitlines()
    except OSError:
        return None
    for line in lines:
        hierarchy, _, rest = line.partition(":")
        _controllers, _, path = rest.partition(":")
        if hierarchy == "0":
            folder = Path("/sys/fs/cgroup") / path.lstrip("/")
            return folder if folder.is_dir() else None
    return None


def _read_int(path: Path) -> int | None:
    try:
        text = path.read_text(encoding="ascii").strip()
    except OSError:
        return None
    if text == "max":
        return -1
    try:
        return int(text)
    except ValueError:
        return None


def cgroup_memory() -> dict[str, Any] | None:
    """The calling process's cgroup v2 memory files on Linux: ``path``, ``max`` (bytes, ``-1``
    for "max"), ``peak`` and ``current`` (bytes, ``None`` where the kernel has no such file),
    and the ``memory.events`` counters (``oom``, ``oom_kill``, ...). None elsewhere."""
    if not PLATFORM.startswith("linux"):
        return None
    folder = _cgroup_dir()
    if folder is None:
        return None
    events: dict[str, int] = {}
    try:
        for line in (folder / "memory.events").read_text(encoding="ascii").splitlines():
            name, _, value = line.partition(" ")
            if value.strip().isdigit():
                events[name] = int(value)
    except OSError:
        pass
    return {
        "path": str(folder),
        "max": _read_int(folder / "memory.max"),
        "peak": _read_int(folder / "memory.peak"),
        "current": _read_int(folder / "memory.current"),
        "swap_max": _read_int(folder / "memory.swap.max"),
        "events": events,
    }


if __name__ == "__main__":  # a quick look at a process: python -m tests.system.peakmem PID
    sys.stdout.write(f"{sample(int(sys.argv[1]) if len(sys.argv) > 1 else os.getpid())}\n")
