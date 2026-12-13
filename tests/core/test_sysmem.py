"""Tests for ``tinyh5.core.sysmem.physical_ram_bytes`` and its per-platform probes."""

from __future__ import annotations

import ctypes
import os
import sys
import types
from pathlib import Path
from typing import Any

import psutil
import pytest

from tinyh5.core import sysmem
from tinyh5.core.budget import MAX_DEFAULT_TOTAL, MIN_DEFAULT_TOTAL, default_total
from tinyh5.core.sysmem import FALLBACK_RAM, physical_ram_bytes
from tinyh5.core.util import GiB, MiB, clamp

HAS_SYSCONF = hasattr(os, "sysconf") and sys.platform != "win32"
LINUX = sys.platform.startswith("linux")


def _sysconf_product() -> int:
    return int(os.sysconf("SC_PHYS_PAGES")) * int(os.sysconf("SC_PAGE_SIZE"))


def _fake_platform(monkeypatch: pytest.MonkeyPatch, platform: str) -> None:
    # Patch only the module's view of sys, not the interpreter-wide sys.platform.
    monkeypatch.setattr(sysmem, "sys", types.SimpleNamespace(platform=platform))


def _raising_sysconf(name: str) -> int:
    raise ValueError(f"unrecognized configuration name {name!r}")


def test_physical_ram_is_a_positive_int() -> None:
    ram = physical_ram_bytes()
    assert type(ram) is int
    assert ram > 0


@pytest.mark.skipif(not HAS_SYSCONF, reason="needs os.sysconf")
def test_physical_ram_equals_sysconf_product() -> None:
    assert physical_ram_bytes() == _sysconf_product()


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS sysctl")
def test_darwin_sysctl_agrees_with_sysconf() -> None:
    assert sysmem._darwin_ram() == _sysconf_product()


@pytest.mark.skipif(sys.platform != "win32", reason="the real Windows probe")
def test_windows_probe_agrees_with_psutil() -> None:
    # A broken MEMORYSTATUSEX layout makes GlobalMemoryStatusEx fail, and every machine would
    # then count as FALLBACK_RAM (8 GiB): a 4 GB laptop would get a 2 GB budget, not 1 GB.
    ram = sysmem._windows_ram()
    assert ram is not None
    assert ram == psutil.virtual_memory().total  # psutil reads ullTotalPhys as well
    assert physical_ram_bytes() == ram


def test_physical_ram_agrees_with_psutil() -> None:
    assert physical_ram_bytes() == psutil.virtual_memory().total


def test_fallback_constant() -> None:
    # an unknown machine is treated as 8 GiB, so the default budget gets its 2 GB ceiling
    assert (FALLBACK_RAM, default_total(FALLBACK_RAM)) == (8 * GiB, 2 * GiB)


@pytest.mark.parametrize("error", [ValueError, OSError, AttributeError])
def test_sysconf_errors_fall_back(monkeypatch: pytest.MonkeyPatch, error: type[Exception]) -> None:
    def raising(name: str) -> int:
        raise error(name)

    monkeypatch.setattr(os, "sysconf", raising, raising=False)
    _fake_platform(monkeypatch, "linux")
    assert sysmem._sysconf_ram() is None
    assert physical_ram_bytes() == FALLBACK_RAM


def test_missing_sysconf_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delattr(os, "sysconf", raising=False)  # Windows has no os.sysconf
    _fake_platform(monkeypatch, "linux")
    assert physical_ram_bytes() == FALLBACK_RAM


@pytest.mark.parametrize("pages", [-1, 0])
def test_unknown_page_count_falls_back(monkeypatch: pytest.MonkeyPatch, pages: int) -> None:
    values = {"SC_PHYS_PAGES": pages, "SC_PAGE_SIZE": 4096}
    monkeypatch.setattr(os, "sysconf", values.__getitem__, raising=False)
    _fake_platform(monkeypatch, "linux")
    assert sysmem._sysconf_ram() is None
    assert physical_ram_bytes() == FALLBACK_RAM


def test_sysconf_product_is_used(monkeypatch: pytest.MonkeyPatch) -> None:
    values = {"SC_PHYS_PAGES": 3 * 2**20, "SC_PAGE_SIZE": 16384}
    monkeypatch.setattr(os, "sysconf", values.__getitem__, raising=False)
    _fake_platform(monkeypatch, "linux")
    assert physical_ram_bytes() == 3 * 2**20 * 16384 == 48 * GiB


def test_darwin_falls_back_to_sysctl_then_constant(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(os, "sysconf", _raising_sysconf, raising=False)
    _fake_platform(monkeypatch, "darwin")
    monkeypatch.setattr(sysmem, "_darwin_ram", lambda: 16 * GiB)
    assert physical_ram_bytes() == 16 * GiB
    monkeypatch.setattr(sysmem, "_darwin_ram", lambda: None)
    assert physical_ram_bytes() == FALLBACK_RAM


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS sysctl")
def test_darwin_real_sysctl_when_sysconf_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    expected = _sysconf_product()
    monkeypatch.setattr(os, "sysconf", _raising_sysconf)
    assert physical_ram_bytes() == expected  # hw.memsize via sysctlbyname


def test_windows_ram_without_windll_is_none(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delattr(ctypes, "windll", raising=False)
    assert sysmem._windows_ram() is None


class _FakeKernel32:
    def __init__(self, total: int, ok: bool) -> None:
        self.total = total
        self.ok = ok
        self.lengths: list[int] = []

    def GlobalMemoryStatusEx(self, pointer: Any) -> int:  # noqa: N802 (Win32 API name)
        status = pointer._obj  # the structure passed with ctypes.byref
        self.lengths.append(int(status.dwLength))
        assert int(status.dwLength) == ctypes.sizeof(status)
        if not self.ok:
            return 0
        status.ullTotalPhys = self.total
        return 1


def _fake_windll(monkeypatch: pytest.MonkeyPatch, kernel32: _FakeKernel32) -> None:
    monkeypatch.setattr(ctypes, "windll", types.SimpleNamespace(kernel32=kernel32), raising=False)


def test_windows_ram_reads_global_memory_status(monkeypatch: pytest.MonkeyPatch) -> None:
    kernel32 = _FakeKernel32(32 * GiB, ok=True)
    _fake_windll(monkeypatch, kernel32)
    assert sysmem._windows_ram() == 32 * GiB
    assert len(kernel32.lengths) == 1


def test_windows_ram_failure_is_none(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_windll(monkeypatch, _FakeKernel32(32 * GiB, ok=False))
    assert sysmem._windows_ram() is None


def test_win32_platform_uses_windows_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_platform(monkeypatch, "win32")
    kernel32 = _FakeKernel32(12 * GiB, ok=True)
    _fake_windll(monkeypatch, kernel32)
    assert physical_ram_bytes() == 12 * GiB
    kernel32.ok = False
    assert physical_ram_bytes() == FALLBACK_RAM
    monkeypatch.delattr(ctypes, "windll")
    assert physical_ram_bytes() == FALLBACK_RAM


# ---------------------------------------------------------------- cgroup memory limits


def _cgroup_tree(tmp_path: Path, proc_lines: str, files: dict[str, str]) -> tuple[str, str]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    proc = tmp_path / "cgroup"
    proc.write_text(proc_lines, encoding="utf-8")
    root = tmp_path / "sys"
    for rel, content in files.items():
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="ascii")
    return str(proc), str(root)


def test_cgroup_v2_limit_of_own_group(tmp_path: Path) -> None:
    proc, root = _cgroup_tree(
        tmp_path,
        "0::/system.slice/run-1.scope\n",
        {"system.slice/run-1.scope/memory.max": "1610612736\n", "system.slice/memory.max": "max"},
    )
    assert sysmem.cgroup_memory_limit(proc_cgroup=proc, root=root) == 1536 * MiB


def test_cgroup_v2_ancestor_limit_is_tightest(tmp_path: Path) -> None:
    proc, root = _cgroup_tree(
        tmp_path,
        "0::/a/b\n",
        {"a/b/memory.max": "max", "a/memory.max": str(512 * MiB), "memory.max": str(GiB)},
    )
    assert sysmem.cgroup_memory_limit(proc_cgroup=proc, root=root) == 512 * MiB


def test_cgroup_v2_unlimited_is_none(tmp_path: Path) -> None:
    proc, root = _cgroup_tree(tmp_path, "0::/\n", {"memory.max": "max\n"})
    assert sysmem.cgroup_memory_limit(proc_cgroup=proc, root=root) is None


def test_cgroup_v1_limit_and_unlimited_sentinel(tmp_path: Path) -> None:
    proc, root = _cgroup_tree(
        tmp_path,
        "12:memory:/docker/abc\n3:cpu,cpuacct:/docker/abc\n",
        {"memory/docker/abc/memory.limit_in_bytes": str(768 * MiB)},
    )
    assert sysmem.cgroup_memory_limit(proc_cgroup=proc, root=root) == 768 * MiB
    proc2, root2 = _cgroup_tree(
        tmp_path / "unlimited",
        "12:memory:/\n",
        {"memory/memory.limit_in_bytes": "9223372036854771712"},
    )
    assert sysmem.cgroup_memory_limit(proc_cgroup=proc2, root=root2) is None


def test_cgroup_missing_files_are_none(tmp_path: Path) -> None:
    assert (
        sysmem.cgroup_memory_limit(proc_cgroup=str(tmp_path / "nope"), root=str(tmp_path)) is None
    )
    proc, root = _cgroup_tree(tmp_path, "garbage line\n0::/x\n", {"x/memory.max": "not-a-number"})
    assert sysmem.cgroup_memory_limit(proc_cgroup=proc, root=root) is None


def _memory_cgroups() -> tuple[list[str], list[str]]:
    """This process's cgroup v2 path and cgroup v1 memory-controller paths, from the real
    ``/proc/self/cgroup`` (read independently of :mod:`sysmem`)."""
    v2: list[str] = []
    v1: list[str] = []
    for line in Path("/proc/self/cgroup").read_text(encoding="utf-8").splitlines():
        fields = line.split(":", 2)
        if len(fields) != 3:
            continue
        if fields[0] == "0" and not fields[1]:
            v2.append(fields[2])
        elif "memory" in fields[1].split(","):
            v1.append(fields[2])
    return v2, v1


def _limit_file(path: Path) -> int | None:
    try:
        text = path.read_text(encoding="ascii").strip()
    except OSError:
        return None
    return int(text) if text.isdigit() and 0 < int(text) < 1 << 60 else None


@pytest.mark.skipif(not LINUX, reason="reads this process's real /proc/self/cgroup")
def test_cgroup_reader_parses_this_process_cgroup(tmp_path: Path) -> None:
    # The real /proc/self/cgroup (v1, v2 or hybrid) with a known limit at this cgroup's path.
    v2, v1 = _memory_cgroups()
    if v2:
        target = tmp_path.joinpath(v2[0].strip("/"), "memory.max")
    elif v1:
        target = tmp_path.joinpath("memory", v1[0].strip("/"), "memory.limit_in_bytes")
    else:
        pytest.skip("this process has no memory cgroup")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(f"{123 * MiB}\n", encoding="ascii")
    assert sysmem.cgroup_memory_limit(root=str(tmp_path)) == 123 * MiB


@pytest.mark.skipif(not LINUX, reason="the real Linux cgroup reader")
def test_cgroup_reader_agrees_with_the_running_system() -> None:
    root = Path("/sys/fs/cgroup")
    v2, v1 = _memory_cgroups()
    limits: list[int] = []
    for rel in v2:  # this cgroup and every ancestor
        folder = root.joinpath(rel.strip("/"))
        for candidate in (folder, *folder.parents):
            if candidate == root.parent:
                break
            limit = _limit_file(candidate / "memory.max")
            if limit is not None:
                limits.append(limit)
    for rel in v1:
        for candidate in (root / "memory" / rel.strip("/"), root / "memory"):
            limit = _limit_file(candidate / "memory.limit_in_bytes")
            if limit is not None:
                limits.append(limit)
                break
    expected = min(limits) if limits else None
    assert sysmem.cgroup_memory_limit() == expected
    ceiling = physical_ram_bytes() if expected is None else min(physical_ram_bytes(), expected)
    assert sysmem.memory_ceiling_bytes() == ceiling
    assert default_total() == clamp(ceiling // 4, MIN_DEFAULT_TOTAL, MAX_DEFAULT_TOTAL)


def test_memory_ceiling_uses_cgroup_limit_on_linux(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sysmem, "physical_ram_bytes", lambda: 8 * GiB)
    monkeypatch.setattr(sysmem, "cgroup_memory_limit", lambda: 1536 * MiB)
    monkeypatch.setattr(sys, "platform", "linux")
    assert sysmem.memory_ceiling_bytes() == 1536 * MiB
    monkeypatch.setattr(sysmem, "cgroup_memory_limit", lambda: 64 * GiB)
    assert sysmem.memory_ceiling_bytes() == 8 * GiB
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(sysmem, "cgroup_memory_limit", lambda: 1536 * MiB)
    assert sysmem.memory_ceiling_bytes() == 8 * GiB
