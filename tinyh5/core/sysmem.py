"""Physical RAM detection without third-party dependencies."""

from __future__ import annotations

import ctypes
import os
import sys
from typing import Final

from tinyh5.core.util import GiB

#: Used when the platform refuses to report physical memory; the default budget then clamps
#: to its 2 GB ceiling.
FALLBACK_RAM: Final = 8 * GiB


def _windows_ram() -> int | None:
    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = (
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        )

    status = MEMORYSTATUSEX()
    status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    windll = getattr(ctypes, "windll", None)
    if windll is None:
        return None
    if windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return int(status.ullTotalPhys)
    return None


def _sysconf_ram() -> int | None:
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
    except (ValueError, OSError, AttributeError):
        return None
    if pages > 0 and page_size > 0:
        return int(pages) * int(page_size)
    return None


def _darwin_ram() -> int | None:
    try:
        libc = ctypes.CDLL(None)
        value = ctypes.c_uint64(0)
        size = ctypes.c_size_t(ctypes.sizeof(value))
        rc = libc.sysctlbyname(b"hw.memsize", ctypes.byref(value), ctypes.byref(size), None, 0)
    except (OSError, AttributeError):
        return None
    return int(value.value) if rc == 0 and value.value > 0 else None


def physical_ram_bytes() -> int:
    """Total physical memory in bytes, or :data:`FALLBACK_RAM` if it cannot be determined."""
    if sys.platform == "win32":
        ram = _windows_ram()
    else:
        ram = _sysconf_ram()
        if ram is None and sys.platform == "darwin":
            ram = _darwin_ram()
    return ram if ram is not None else FALLBACK_RAM


def _read_limit(path: str) -> int | None:
    """A cgroup memory limit file: bytes, or None for "max"/absent/unreadable/absurd values."""
    try:
        with open(path, encoding="ascii") as fh:
            text = fh.read().strip()
    except (OSError, UnicodeDecodeError):
        return None
    if not text.isdigit():  # cgroup v2 writes "max" when there is no limit
        return None
    value = int(text)
    # cgroup v1 reports "no limit" as a huge page-aligned number (about 2**63).
    return value if 0 < value < 1 << 60 else None


def cgroup_memory_limit(
    *, proc_cgroup: str = "/proc/self/cgroup", root: str = "/sys/fs/cgroup"
) -> int | None:
    """The tightest memory limit imposed on this process by Linux cgroups, or None.

    Containers and ``systemd-run -p MemoryMax=...`` cap memory below physical RAM; the budget
    must respect that cap or the kernel's OOM killer ends the process. cgroup v2 limits are
    read from ``memory.max`` of this process's cgroup and every ancestor; cgroup v1 from
    ``memory/memory.limit_in_bytes``.
    """
    limits: list[int] = []
    try:
        with open(proc_cgroup, encoding="utf-8") as fh:
            lines = fh.read().splitlines()
    except OSError:
        lines = []
    for line in lines:
        parts = line.split(":", 2)
        if len(parts) != 3:
            continue
        hierarchy, controllers, rel = parts
        if hierarchy == "0" and controllers == "":  # cgroup v2 unified hierarchy
            current = rel.strip("/")
            while True:
                base = os.path.join(root, current) if current else root
                limit = _read_limit(os.path.join(base, "memory.max"))
                if limit is not None:
                    limits.append(limit)
                if not current:
                    break
                current = os.path.dirname(current)
        elif "memory" in controllers.split(","):  # cgroup v1 memory controller
            for base in (
                os.path.join(root, "memory", rel.strip("/")),
                os.path.join(root, "memory"),
            ):
                limit = _read_limit(os.path.join(base, "memory.limit_in_bytes"))
                if limit is not None:
                    limits.append(limit)
                    break
    return min(limits) if limits else None


def memory_ceiling_bytes() -> int:
    """Memory this process may use: physical RAM, lowered to any cgroup limit (Linux)."""
    ram = physical_ram_bytes()
    if sys.platform.startswith("linux"):
        limit = cgroup_memory_limit()
        if limit is not None:
            return min(ram, limit)
    return ram
