"""Allocator policy helpers of ``services.runtime`` (M3 contract 3.7, 4.2.12, 8.1.2):
``malloc_env`` per platform, ``apply_malloc_policy`` on a fake glibc, the re-exec decision and
its command line.

Milestone 6 (contract 3.4, 3.12, 4.5.1, 8.2): the re-exec truth table (platform x frozen x the
variable x the guard x the command line x ``XPC_SERVICE_NAME``: a LaunchServices launch of
TinyH5.app is never re-executed, a frozen app re-executes without a command line), the frozen
facts (``is_frozen``, ``bundle_root``, ``licenses_dir``) with a monkeypatched ``sys.frozen`` /
``sys._MEIPASS``, the environment of outside programs (``external_environ``) from source and
frozen on Linux, Windows and macOS, ``forget_bundle_qt_environ`` and ``dll_directory_reset``."""

from __future__ import annotations

import itertools
import json
import logging
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from tinyh5.services import runtime
from tinyh5.services.runtime import (
    BUNDLE_QT_ENV,
    LAUNCHSERVICES_PREFIX,
    MALLOC_LARGE_CACHE_ENV,
    PYI_RESET_ENV,
    REEXEC_GUARD_ENV,
    REEXEC_MARK_ENV,
    XPC_SERVICE_ENV,
    apply_malloc_policy,
    bundle_root,
    dll_directory_reset,
    external_environ,
    forget_bundle_qt_environ,
    is_frozen,
    licenses_dir,
    malloc_env,
    needs_reexec,
    reexec_argv,
    started_by_launchservices,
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
        ({MALLOC_LARGE_CACHE_ENV: "0"}, "darwin", True),  # a frozen app with LSEnvironment (M6)
        ({}, "linux", False),  # Linux uses mallopt in-process
        ({}, "win32", False),
        ({REEXEC_GUARD_ENV: "1"}, "darwin", False),  # the test sessions' guard
        ({REEXEC_GUARD_ENV: ""}, "darwin", False),  # set, even if empty
        ({REEXEC_GUARD_ENV: "0"}, "darwin", False),
    ],
    ids=["set", "frozen-set", "linux", "win32", "guard", "guard-empty", "guard-0"],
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


# --------------------------------------------------------- Milestone 6: the re-exec truth table
OUR_LAUNCH = f"{LAUNCHSERVICES_PREFIX}123.456"
XPC_VALUES: dict[str, str | None] = {
    "unset": None,
    "zero": "0",  # a terminal launch
    "terminal": "application.com.apple.Terminal.123.456",  # another app's job
    "similar": "application.org.tinyh5.TinyH5Other.1.2",  # not this bundle's
    "ours": OUR_LAUNCH,  # LaunchServices started TinyH5.app (without LSEnvironment)
}


def test_the_launchservices_prefix_names_this_bundle() -> None:
    assert LAUNCHSERVICES_PREFIX == "application.org.tinyh5.TinyH5."
    assert XPC_SERVICE_ENV == "XPC_SERVICE_NAME"
    assert REEXEC_MARK_ENV == "TINYH5_REEXECED"
    assert PYI_RESET_ENV == "PYINSTALLER_RESET_ENVIRONMENT"
    assert started_by_launchservices({XPC_SERVICE_ENV: OUR_LAUNCH}) is True
    assert started_by_launchservices({XPC_SERVICE_ENV: "application.org.tinyh5.TinyH5.1"})
    for name in ("unset", "zero", "terminal", "similar"):
        value = XPC_VALUES[name]
        environ = {} if value is None else {XPC_SERVICE_ENV: value}
        assert started_by_launchservices(environ) is False, name


def test_needs_reexec_truth_table(command_line: Callable[[str, list[str]], None]) -> None:
    """Every combination of platform, frozen, ``MallocLargeCache``, the guard, the command line
    and ``XPC_SERVICE_NAME`` (M6 3.4): a re-exec only on macOS, without the policy, unguarded,
    not started by LaunchServices as TinyH5.app, and frozen or with a known command line."""
    checked = 0
    for platform, frozen, variable, guard, argv, xpc in itertools.product(
        ("darwin", "linux", "win32"),
        (False, True),
        (None, "0", "1", ""),
        (None, "1"),
        (["/bundle/TinyH5"], ["/bundle/TinyH5", "zoo.h5"]),
        tuple(XPC_VALUES),
    ):
        command_line("/bundle/TinyH5", argv)
        environ: dict[str, str] = {}
        if variable is not None:
            environ[MALLOC_LARGE_CACHE_ENV] = variable
        if guard is not None:
            environ[REEXEC_GUARD_ENV] = guard
        if XPC_VALUES[xpc] is not None:
            environ[XPC_SERVICE_ENV] = str(XPC_VALUES[xpc])
        expected = (
            platform == "darwin"
            and variable != "0"
            and guard is None
            and xpc != "ours"
            and (frozen or len(argv) >= 2)
        )
        assert needs_reexec(environ, platform, frozen) is expected, (
            platform, frozen, variable, guard, argv, xpc
        )  # fmt: skip
        checked += 1
    assert checked == 3 * 2 * 4 * 2 * 2 * 5


@pytest.mark.parametrize(
    ("environ", "argv", "frozen", "expected"),
    [
        ({}, ["/A/TinyH5.app/Contents/MacOS/TinyH5"], True, True),  # Terminal, no arguments
        ({}, ["/A/TinyH5.app/Contents/MacOS/TinyH5", "/d/x y.h5"], True, True),
        ({}, ["/usr/bin/python3"], False, False),  # a bare interpreter: no re-exec
        ({XPC_SERVICE_ENV: OUR_LAUNCH}, ["/A/TinyH5", "/d/zoo.h5"], True, False),  # Finder
        ({XPC_SERVICE_ENV: OUR_LAUNCH}, LAUNCH, False, False),
        ({XPC_SERVICE_ENV: "0"}, ["/A/TinyH5"], True, True),
        ({XPC_SERVICE_ENV: "application.com.apple.Terminal.9.9"}, LAUNCH, False, True),
        ({MALLOC_LARGE_CACHE_ENV: "0", XPC_SERVICE_ENV: OUR_LAUNCH}, ["/A/TinyH5"], True, False),
    ],
    ids=[
        "frozen-bare",
        "frozen-file",
        "source-bare",
        "launchservices-frozen",
        "launchservices-source",
        "xpc-zero",
        "xpc-terminal",
        "lsenvironment",
    ],
)
def test_needs_reexec_cases(
    command_line: Callable[[str, list[str]], None],
    environ: dict[str, str],
    argv: list[str],
    frozen: bool,
    expected: bool,
) -> None:
    command_line(argv[0], argv)
    assert needs_reexec(environ, "darwin", frozen) is expected


def _frozen(monkeypatch: pytest.MonkeyPatch, meipass: str | None, *, frozen: object = True) -> None:
    """A PyInstaller-like process: ``sys.frozen`` and, unless ``None``, ``sys._MEIPASS``."""
    monkeypatch.setattr(sys, "frozen", frozen, raising=False)
    if meipass is None:
        monkeypatch.delattr(sys, "_MEIPASS", raising=False)
    else:
        monkeypatch.setattr(sys, "_MEIPASS", meipass, raising=False)


def test_needs_reexec_reads_the_frozen_state_by_default(
    monkeypatch: pytest.MonkeyPatch, command_line: Callable[[str, list[str]], None]
) -> None:
    command_line("/A/TinyH5.app/Contents/MacOS/TinyH5", ["/A/TinyH5.app/Contents/MacOS/TinyH5"])
    assert needs_reexec({}, "darwin") is False  # from source a bare command line stays
    _frozen(monkeypatch, "/A/TinyH5.app/Contents/Frameworks")
    assert needs_reexec({}, "darwin") is True  # frozen: the executable restarts itself
    assert needs_reexec({XPC_SERVICE_ENV: OUR_LAUNCH}, "darwin") is False


# ------------------------------------------------------------- Milestone 6: the frozen facts
def test_source_runs_are_not_frozen() -> None:
    assert not hasattr(sys, "frozen")
    assert is_frozen() is False
    assert bundle_root() is None
    assert licenses_dir() is None


def test_bundle_root_and_licenses_dir_when_frozen(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    root = tmp_path / "Apps Ü" / "TinyH5.app" / "Contents" / "Frameworks"
    root.mkdir(parents=True)
    _frozen(monkeypatch, str(root))
    assert is_frozen() is True
    assert bundle_root() == root
    assert licenses_dir() is None  # no licence folder in this bundle
    (root / "licenses").write_text("not a folder", encoding="utf-8")
    assert licenses_dir() is None
    (root / "licenses").unlink()
    (root / "licenses").mkdir()
    assert licenses_dir() == root / "licenses"


@pytest.mark.parametrize(
    ("frozen", "meipass"),
    [(False, "/bundle"), (0, "/bundle"), (True, None), (True, ""), ("macosx_app", None)],
    ids=["not-frozen", "zero", "no-meipass", "empty-meipass", "other-freezer"],
)
def test_bundle_root_needs_pyinstallers_meipass(
    monkeypatch: pytest.MonkeyPatch, frozen: object, meipass: str | None
) -> None:
    _frozen(monkeypatch, meipass, frozen=frozen)
    assert is_frozen() is bool(frozen)
    assert bundle_root() is None
    assert licenses_dir() is None


# ------------------------------------------------- Milestone 6: programs outside the bundle
LINUX_ROOT = Path("/tmp/.mount_TinyH5x/usr/lib/tinyh5/_internal")
WINDOWS_ROOT = Path(r"C:\Program Files\TinyH5 Prüfung\_internal")


def _bundle_env(root: str, sep: str = ":") -> dict[str, str]:
    return {
        "HOME": "/home/u",
        "PATH": "/usr/local/bin:/usr/bin",
        "LANG": "de_DE.UTF-8",
        "QT_PLUGIN_PATH": f"{root}/PySide6/Qt/plugins",
        "QML2_IMPORT_PATH": f"{root}/PySide6/Qt/qml",
        "_PYI_APPLICATION_HOME_DIR": root,
        "_PYI_ARCHIVE_FILE": f"{root}/TinyH5",
        "_PYI_PARENT_PROCESS_LEVEL": "0",
        PYI_RESET_ENV: "1",
        MALLOC_LARGE_CACHE_ENV: "0",
        REEXEC_MARK_ENV: "1",
        "LD_LIBRARY_PATH": f"{root}{sep}/opt/lib",
    }


def test_external_environ_from_source_is_an_unchanged_copy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    environ = _bundle_env(str(LINUX_ROOT))
    environ["LD_LIBRARY_PATH_ORIG"] = "/opt/lib"
    for platform in ("linux", "win32", "darwin"):
        copy = external_environ(environ, platform=platform, frozen=False, root=LINUX_ROOT)
        assert copy == environ
        assert copy is not environ
        copy["X"] = "1"
        assert "X" not in environ
    monkeypatch.setenv("TINYH5_EXTERNAL_PROBE", "été")
    default = external_environ()  # os.environ, this (source) process
    assert default == dict(os.environ)
    assert default["TINYH5_EXTERNAL_PROBE"] == "été"


@pytest.mark.parametrize("orig", ["/opt/lib", "/opt/lib:/usr/lib/x86_64-linux-gnu", None, ""])
def test_external_environ_frozen_linux(orig: str | None) -> None:
    """3.12: the bootloader's ``LD_LIBRARY_PATH`` (bundle first) goes back to the saved
    original, or goes when there was none; the bundle's Qt folders, ``_PYI_*`` and the reset
    variable go; everything else stays (the allocator policy and the re-exec mark included)."""
    root = str(LINUX_ROOT)
    environ = _bundle_env(root)
    if orig is not None:
        environ["LD_LIBRARY_PATH_ORIG"] = orig
    out = external_environ(environ, platform="linux", frozen=True, root=LINUX_ROOT)
    expected = {
        "HOME": "/home/u",
        "PATH": "/usr/local/bin:/usr/bin",
        "LANG": "de_DE.UTF-8",
        MALLOC_LARGE_CACHE_ENV: "0",
        REEXEC_MARK_ENV: "1",
    }
    if orig:
        expected["LD_LIBRARY_PATH"] = orig
    assert out == expected
    assert ("LD_LIBRARY_PATH_ORIG" in environ) is (orig is not None)  # the input is unchanged
    assert environ["QT_PLUGIN_PATH"] == f"{root}/PySide6/Qt/plugins"


@pytest.mark.parametrize(
    ("value", "kept"),
    [
        ("/usr/lib/qt6/plugins", "/usr/lib/qt6/plugins"),  # a user's own folder
        (f"{LINUX_ROOT}/PySide6/Qt/plugins:/home/u/qtplugins", "/home/u/qtplugins"),
        (f"/home/u/qtplugins::{LINUX_ROOT}/PySide6/Qt/plugins", "/home/u/qtplugins"),
        (f"{LINUX_ROOT}", None),  # the root itself
        (f"{LINUX_ROOT}/", None),
        (f"{LINUX_ROOT}/a/../PySide6/Qt/plugins", None),
        (f"{LINUX_ROOT}2/plugins", f"{LINUX_ROOT}2/plugins"),  # a sibling, not inside
        ("relative/plugins", "relative/plugins"),
    ],
)
def test_external_environ_keeps_qt_folders_outside_the_bundle(value: str, kept: str | None) -> None:
    environ = {"QT_PLUGIN_PATH": value, "QML2_IMPORT_PATH": value}
    out = external_environ(environ, platform="linux", frozen=True, root=LINUX_ROOT)
    for name in BUNDLE_QT_ENV:
        assert out.get(name) == kept, name


def test_external_environ_frozen_windows() -> None:
    """Windows: the same, with ``;`` lists, names and paths compared without case; no
    ``LD_LIBRARY_PATH`` handling (the DLL directory is ``dll_directory_reset``'s)."""
    root = str(WINDOWS_ROOT)
    environ = {
        "PATH": r"C:\Windows\system32;C:\Windows",
        "QT_PLUGIN_PATH": rf"{root.lower()}\PySide6\plugins;D:\qt\plugins",
        "QML2_IMPORT_PATH": rf"{root}\PySide6\qml",
        "_PYI_APPLICATION_HOME_DIR": root,
        "_pyi_parent_process_level": "0",
        "PyInstaller_Reset_Environment": "1",
        "LD_LIBRARY_PATH": "/msys/lib",
        "USERPROFILE": r"C:\Users\Jörg",
    }
    out = external_environ(environ, platform="win32", frozen=True, root=WINDOWS_ROOT)
    assert out == {
        "PATH": r"C:\Windows\system32;C:\Windows",
        "QT_PLUGIN_PATH": r"D:\qt\plugins",
        "LD_LIBRARY_PATH": "/msys/lib",
        "USERPROFILE": r"C:\Users\Jörg",
    }


def test_external_environ_frozen_macos_uses_the_bundle_root_by_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    meipass = "/Volumes/TinyH5/TinyH5.app/Contents/Frameworks"
    _frozen(monkeypatch, meipass)
    # the variables name the root as bundle_root() spells it on this host (a Windows host's
    # pathlib writes this POSIX path with backslashes; on macOS it is _MEIPASS unchanged)
    environ = _bundle_env(str(Path(meipass)))
    out = external_environ(environ, platform="darwin")
    assert set(out) == {
        "HOME", "PATH", "LANG", MALLOC_LARGE_CACHE_ENV, REEXEC_MARK_ENV, "LD_LIBRARY_PATH"
    }  # fmt: skip
    assert out["LD_LIBRARY_PATH"] == environ["LD_LIBRARY_PATH"]  # only Linux restores it
    # frozen by a tool without _MEIPASS: no root, so no Qt folder is known to be the bundle's
    monkeypatch.delattr(sys, "_MEIPASS")
    out = external_environ(environ, platform="darwin")
    assert out["QT_PLUGIN_PATH"] == environ["QT_PLUGIN_PATH"]
    assert not any(name.startswith("_PYI_") for name in out)


def test_forget_bundle_qt_environ_from_source_changes_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    environ = {"QT_PLUGIN_PATH": "/x/plugins", "QML2_IMPORT_PATH": "/x/qml"}
    assert forget_bundle_qt_environ(environ) == []
    assert environ == {"QT_PLUGIN_PATH": "/x/plugins", "QML2_IMPORT_PATH": "/x/qml"}
    _frozen(monkeypatch, None)  # frozen, but no PyInstaller root
    assert forget_bundle_qt_environ(environ) == []
    assert environ == {"QT_PLUGIN_PATH": "/x/plugins", "QML2_IMPORT_PATH": "/x/qml"}


def test_forget_bundle_qt_environ_when_frozen(monkeypatch: pytest.MonkeyPatch) -> None:
    root = "/Applications/TinyH5.app/Contents/Frameworks"
    _frozen(monkeypatch, root)
    environ = {
        "QT_PLUGIN_PATH": f"{root}/PySide6/Qt/plugins",
        "QML2_IMPORT_PATH": "/Users/u/qml",
        "HOME": "/Users/u",
    }
    assert forget_bundle_qt_environ(environ) == ["QT_PLUGIN_PATH"]
    assert environ == {"QML2_IMPORT_PATH": "/Users/u/qml", "HOME": "/Users/u"}
    assert forget_bundle_qt_environ(environ) == []  # idempotent
    environ["QML2_IMPORT_PATH"] = os.pathsep.join(["/Users/u/qml", f"{root}/PySide6/Qt/qml"])
    assert forget_bundle_qt_environ(environ) == ["QML2_IMPORT_PATH"]
    assert environ["QML2_IMPORT_PATH"] == "/Users/u/qml"
    # the default is this process's own environment (what children inherit)
    monkeypatch.setenv("QT_PLUGIN_PATH", f"{root}/PySide6/Qt/plugins")
    assert forget_bundle_qt_environ() == ["QT_PLUGIN_PATH"]
    assert "QT_PLUGIN_PATH" not in os.environ


def test_dll_directory_reset_does_nothing_off_windows_or_from_source(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str | None] = []

    def record(path: str | None) -> bool:
        calls.append(path)
        return True

    monkeypatch.setattr(runtime, "_set_dll_directory", record)
    with dll_directory_reset():
        pass
    _frozen(monkeypatch, r"C:\TinyH5\_internal")
    monkeypatch.setattr(sys, "platform", "linux")  # also on a Windows host
    with dll_directory_reset():  # frozen, but not Windows
        pass
    monkeypatch.setattr(sys, "platform", "win32")
    _frozen(monkeypatch, r"C:\TinyH5\_internal", frozen=False)
    with dll_directory_reset():  # Windows, but from source
        pass
    monkeypatch.undo()
    assert calls == []
    if sys.platform != "win32":  # the real call does nothing off Windows
        assert runtime._set_dll_directory(None) is False


def test_dll_directory_reset_on_frozen_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    """3.12: ``SetDllDirectoryW(None)`` on entry, the bundle again on exit, also when the block
    raises; what happens inside sees the reset."""
    root = r"C:\Program Files\TinyH5 Prüfung\_internal"
    calls: list[str | None] = []

    def record(path: str | None) -> bool:
        calls.append(path)
        return True

    monkeypatch.setattr(runtime, "_set_dll_directory", record)
    _frozen(monkeypatch, root)
    monkeypatch.setattr(sys, "platform", "win32")
    inside: list[list[str | None]] = []
    with dll_directory_reset():
        inside.append(list(calls))

    def failing_block() -> None:
        with dll_directory_reset():
            inside.append(list(calls))
            raise RuntimeError("the opener failed")

    with pytest.raises(RuntimeError, match="the opener failed"):
        failing_block()
    monkeypatch.undo()
    assert inside == [[None], [None, str(Path(root)), None]]
    assert calls == [None, str(Path(root)), None, str(Path(root))]
