"""Allocator policy helpers of ``services.runtime`` (M3 contract 3.7, 4.2.12, 8.1.2):
``malloc_env`` per platform, ``apply_malloc_policy`` on a fake glibc, the re-exec decision and
its command line."""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
from collections.abc import Callable
from typing import Any

import pytest

from tinyh5.services import runtime
from tinyh5.services.runtime import (
    MALLOC_LARGE_CACHE_ENV,
    REEXEC_GUARD_ENV,
    apply_malloc_policy,
    malloc_env,
    needs_reexec,
    reexec_argv,
)

DARWIN_POLICY = {"MallocLargeCache": "0"}
LINUX_POLICY = {"MALLOC_MMAP_THRESHOLD_": "1048576", "MALLOC_TRIM_THRESHOLD_": "4194304"}


# ------------------------------------------------------------------------------- malloc_env
@pytest.mark.parametrize(
    ("platform", "expected"),
    [
        ("darwin", DARWIN_POLICY),
        ("linux", LINUX_POLICY),
        ("win32", {}),
        ("cygwin", {}),
        ("freebsd14", {}),
    ],
)
def test_malloc_env_per_platform(platform: str, expected: dict[str, str]) -> None:
    assert malloc_env(platform) == expected
    env = malloc_env(platform)
    env["changed"] = "by the caller"
    assert malloc_env(platform) == expected  # a new dict on every call


def test_malloc_env_defaults_to_this_platform() -> None:
    expected = {"darwin": DARWIN_POLICY, "linux": LINUX_POLICY}.get(sys.platform, {})
    assert malloc_env() == expected
    assert REEXEC_GUARD_ENV == "TINYH5_NO_REEXEC"
    assert MALLOC_LARGE_CACHE_ENV == "MallocLargeCache"


# ---------------------------------------------------------------------- apply_malloc_policy
class FakeMallopt:
    """Stands for ``libc.mallopt``: records its calls and the ctypes signature set on it."""

    def __init__(self, result: int = 1) -> None:
        self.calls: list[tuple[int, int]] = []
        self.result = result
        self.argtypes: Any = None
        self.restype: Any = None

    def __call__(self, param: int, value: int) -> int:
        self.calls.append((param, value))
        return self.result


class FakeGlibc:
    def __init__(self, result: int = 1) -> None:
        self.mallopt = FakeMallopt(result)

    def gnu_get_libc_version(self) -> bytes:
        return b"2.39"


def _use_libc(monkeypatch: pytest.MonkeyPatch, libc: object) -> list[int]:
    """Install ``libc`` as the C library ``apply_malloc_policy`` finds; returns a call log."""
    loads: list[int] = []

    def load() -> object:
        loads.append(1)
        return libc

    monkeypatch.setattr(runtime, "_glibc", load)
    return loads


def test_apply_malloc_policy_calls_mallopt_on_glibc(monkeypatch: pytest.MonkeyPatch) -> None:
    import ctypes

    libc = FakeGlibc()
    _use_libc(monkeypatch, libc)
    assert apply_malloc_policy("linux") is True
    # M_MMAP_THRESHOLD (-3) = 1 MiB, then M_TRIM_THRESHOLD (-1) = 4 MiB (mallopt(3)).
    assert libc.mallopt.calls == [(-3, 1_048_576), (-1, 4_194_304)]
    assert tuple(libc.mallopt.argtypes) == (ctypes.c_int, ctypes.c_int)
    assert libc.mallopt.restype is ctypes.c_int
    # The environment form for child processes names the same values.
    assert malloc_env("linux") == {
        "MALLOC_MMAP_THRESHOLD_": str(libc.mallopt.calls[0][1]),
        "MALLOC_TRIM_THRESHOLD_": str(libc.mallopt.calls[1][1]),
    }


@pytest.mark.parametrize("platform", ["darwin", "win32", "cygwin"])
def test_apply_malloc_policy_does_nothing_elsewhere(
    monkeypatch: pytest.MonkeyPatch, platform: str
) -> None:
    libc = FakeGlibc()
    loads = _use_libc(monkeypatch, libc)
    assert apply_malloc_policy(platform) is False
    assert loads == []  # the C library is not even looked up
    assert libc.mallopt.calls == []


def test_apply_malloc_policy_without_glibc(monkeypatch: pytest.MonkeyPatch) -> None:
    loads = _use_libc(monkeypatch, None)  # musl, or no usable C library
    assert apply_malloc_policy("linux") is False
    assert loads == [1]


def test_refused_mallopt_returns_false_and_logs(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    libc = FakeGlibc(result=0)
    _use_libc(monkeypatch, libc)
    with caplog.at_level(logging.WARNING, logger="tinyh5.services.runtime"):
        assert apply_malloc_policy("linux") is False
    assert len(libc.mallopt.calls) == 2  # both are tried
    assert sum("was refused" in r.getMessage() for r in caplog.records) == 2


def test_broken_libc_handle_returns_false(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    class NoMallopt:
        def gnu_get_libc_version(self) -> bytes:
            return b"2.39"

    _use_libc(monkeypatch, NoMallopt())
    with caplog.at_level(logging.WARNING, logger="tinyh5.services.runtime"):
        assert apply_malloc_policy("linux") is False
    assert any("not applied" in r.getMessage() for r in caplog.records)


def test_apply_malloc_policy_on_this_machine() -> None:
    """The real lookup: glibc on Linux (the CI runners) applies the policy; macOS and Windows
    have no glibc and ``apply_malloc_policy`` leaves them alone."""
    here: str = sys.platform  # a plain str: every branch is checked on every platform
    if not here.startswith("linux"):
        if here == "darwin":
            assert runtime._glibc() is None  # libSystem has no gnu_get_libc_version
        assert apply_malloc_policy() is False
        return
    assert apply_malloc_policy() is (runtime._glibc() is not None)


# ------------------------------------------------------------------------------ needs_reexec
@pytest.fixture
def command_line(monkeypatch: pytest.MonkeyPatch) -> Callable[[str, list[str]], None]:
    """Sets ``sys.executable`` and ``sys.orig_argv`` for one test."""

    def set_(executable: str, orig_argv: list[str]) -> None:
        monkeypatch.setattr(sys, "executable", executable)
        monkeypatch.setattr(sys, "orig_argv", orig_argv)

    return set_


LAUNCH = ["/usr/bin/python3.12", "-m", "tinyh5", "/data/x.h5"]


def test_needs_reexec_on_macos_without_the_policy(
    command_line: Callable[[str, list[str]], None],
) -> None:
    command_line("/venv/bin/python", LAUNCH)
    assert needs_reexec({}, "darwin", False) is True
    assert needs_reexec({"HOME": "/Users/a", "TINYH5_APP_DIR": "/tmp/x"}, "darwin", False)
    # Another value is not the policy: libmalloc needs exactly "0".
    assert needs_reexec({MALLOC_LARGE_CACHE_ENV: "1"}, "darwin", False) is True
    assert needs_reexec({MALLOC_LARGE_CACHE_ENV: ""}, "darwin", False) is True


@pytest.mark.parametrize(
    ("environ", "platform", "frozen"),
    [
        ({MALLOC_LARGE_CACHE_ENV: "0"}, "darwin", False),  # already set
        ({}, "darwin", True),  # frozen bundle (LSEnvironment, M6)
        ({}, "linux", False),  # Linux uses mallopt in-process
        ({}, "win32", False),
        ({REEXEC_GUARD_ENV: "1"}, "darwin", False),  # the test sessions' guard
        ({REEXEC_GUARD_ENV: ""}, "darwin", False),  # set, even if empty
        ({REEXEC_GUARD_ENV: "0"}, "darwin", False),
    ],
    ids=["set", "frozen", "linux", "win32", "guard", "guard-empty", "guard-0"],
)
def test_needs_reexec_false(
    command_line: Callable[[str, list[str]], None],
    environ: dict[str, str],
    platform: str,
    frozen: bool,
) -> None:
    command_line("/venv/bin/python", LAUNCH)
    assert needs_reexec(environ, platform, frozen) is False


def test_needs_reexec_false_without_an_executable(
    command_line: Callable[[str, list[str]], None],
) -> None:
    command_line("", LAUNCH)  # embedded interpreters may report no executable
    assert needs_reexec({}, "darwin", False) is False


@pytest.mark.parametrize("orig_argv", [[], ["/usr/bin/python3"]], ids=["empty", "bare"])
def test_needs_reexec_false_without_a_command_line(
    command_line: Callable[[str, list[str]], None], orig_argv: list[str]
) -> None:
    # Re-executing a bare interpreter would start a REPL (or lose a script read from stdin).
    command_line("/venv/bin/python", orig_argv)
    assert needs_reexec({}, "darwin", False) is False


def test_this_test_session_never_reexecutes() -> None:
    # tests/conftest.py sets the guard, and on macOS the session runs with the policy.
    assert os.environ.get(REEXEC_GUARD_ENV) == "1"
    assert needs_reexec() is False
    if sys.platform == "darwin":
        assert os.environ.get(MALLOC_LARGE_CACHE_ENV) == "0"


# ------------------------------------------------------------------------------- reexec_argv
@pytest.mark.parametrize(
    "orig_argv",
    [
        ["/usr/bin/python3.12", "-m", "tinyh5", "/data/données é 数据.h5", "/dtypes"],
        ["python", "-X", "dev", "-W", "error", "-m", "tinyh5", "C:\\Users\\Ünï\\x y.h5"],
        ["/venv/bin/python", "/venv/bin/tinyh5", "--budget", "512M", "-psn_0_12345"],
        ["python", "-c", "import tinyh5.app; tinyh5.app.main()", "a b", ""],
    ],
    ids=["module", "options", "console-script", "dash-c"],
)
def test_reexec_argv_keeps_every_argument(
    command_line: Callable[[str, list[str]], None], orig_argv: list[str]
) -> None:
    command_line("/venv/bin/python3.12", orig_argv)
    assert reexec_argv() == ["/venv/bin/python3.12", *orig_argv[1:]]
    assert reexec_argv() is not reexec_argv()


def test_reexec_argv_in_a_fresh_interpreter() -> None:
    """``sys.orig_argv`` of a real launch: the interpreter options, ``-c`` and every plain
    argument come back after ``sys.executable``, so a re-exec repeats the same command."""
    code = (
        "import json; from tinyh5.services.runtime import reexec_argv; "
        "print(json.dumps(reexec_argv()))"
    )
    args = ["/data/données é.h5", "/dtypes", "two words", "-psn_0_42"]
    proc = subprocess.run(
        [sys.executable, "-X", "utf8", "-c", code, *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    argv = json.loads(proc.stdout)
    assert argv[1:] == ["-X", "utf8", "-c", code, *args]
    assert os.path.realpath(argv[0]) == os.path.realpath(sys.executable)


def test_importing_runtime_stays_light() -> None:
    """``app`` imports this module before Qt, NumPy and h5py (and before the re-exec)."""
    code = (
        "import sys, json; import tinyh5.services.runtime; "
        "print(json.dumps(sorted(m for m in ('ctypes', 'numpy', 'h5py', 'PySide6', "
        "'tinyh5.core') if m in sys.modules)))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout) == []
