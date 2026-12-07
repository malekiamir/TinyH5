"""The self-test from source (Milestone 6 contract 4.4, 5.2, 8.2 "tests/test_selftest.py").

As subprocesses, the way CI runs the bundles: ``python -m tinyh5 --self-test <ci zoo.h5>
/filters/zstd --self-test-report R --self-test-shot S`` and ``python -m tinyh5 --self-test
--self-test-report R2`` (the bundled sample) exit 0 with every phase passed, ``frozen`` false,
``external_env_ok`` true, a Qt-free worker, the worker's element-0 text equal to the I/O
thread's (the ``worker_read`` phase), a 1280 x 800 PNG, each run within ``limit(60 s, 180 s)``,
the temporary app folder removed, and on Linux ``libqoffscreen.so`` among the loaded plugins.

In process, with a fake window, services and application (``app.build_app`` replaced) and the
real ``runtime``, ``resources`` and ``filters`` phases: a file that fails to open fails ``open``
and skips what needs it (exit 1, the report written with ``log_tail``, the console lines of
5.2); a phase that runs over its limit fails; the whole self-test's limit fails the running
phase and skips the rest while the shutdown still runs; the report is written before the
shutdown starts and ``shutdown_app`` gets ``exit_code=1``; a window that cannot be built fails
``runtime`` and skips the rest. Plus the ``/proc/self/maps`` reader and the frozen check of the
outside programs' environment.
"""

from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from PySide6.QtCore import QEventLoop, QObject, QTimer, Signal

import tinyh5.app as app_module
from tests.conftest import CHILD_HOOK_ENV, REEXEC_GUARD_ENV, FixtureStore
from tests.timing import limit
from tinyh5 import __version__, selftest
from tinyh5.app import AppParts
from tinyh5.services import runtime
from tinyh5.services.cli import parse_cli
from tinyh5.services.errorinfo import ErrorInfo
from tinyh5.services.paths import APP_DIR_ENV, AppPaths
from tinyh5.services.sample import SampleFile
from tinyh5.services.types import FileOpenFailed

pytestmark = pytest.mark.gui

REPO = Path(__file__).resolve().parents[1]
RUN_TIMEOUT_S = 240
PHASE_NAMES = [
    "runtime",
    "resources",
    "filters",
    "open",
    "read",
    "worker",
    "worker_read",
    "plot",
    "imports",
    "shutdown",
]


# =============================================================================================
# from source, as a subprocess
# =============================================================================================
def _env(temp: Path) -> dict[str, str]:
    """A user's environment: no app folder, platform or test hooks set (the self-test picks
    offscreen and a temporary app folder itself), its temporary folder in ``temp``."""
    env = dict(os.environ)
    for name in (
        APP_DIR_ENV,
        app_module.SELFTEST_TMP_ENV,
        "QT_QPA_PLATFORM",
        "TINYH5_WATCHDOG",
        CHILD_HOOK_ENV,
        REEXEC_GUARD_ENV,
        app_module.QUIT_AFTER_ENV,
        app_module.EXPECT_FILES_ENV,
    ):
        env.pop(name, None)
    temp.mkdir(parents=True, exist_ok=True)
    for name in ("TMPDIR", "TEMP", "TMP"):
        env[name] = str(temp)
    return env


def _png_size(path: Path) -> tuple[int, int]:
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    width, height = struct.unpack(">II", data[16:24])
    return int(width), int(height)


def _self_test(
    tmp_path: Path, args: list[str], record_property: Callable[[str, object], None], tag: str
) -> tuple[subprocess.CompletedProcess[str], dict[str, Any], float]:
    temp = tmp_path / "temp"
    t0 = time.perf_counter()
    done = subprocess.run(
        [sys.executable, "-m", "tinyh5", "--self-test", *args],
        env=_env(temp),
        cwd=REPO,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=RUN_TIMEOUT_S,
        check=False,
    )
    wall_ms = (time.perf_counter() - t0) * 1000.0
    record_property(f"selftest_{tag}_ms", round(wall_ms, 1))
    report_arg = args[args.index("--self-test-report") + 1]
    report: dict[str, Any] = json.loads(Path(report_arg).read_text(encoding="utf-8"))
    # the temporary app folder is gone, and no report temp file is left
    assert [p.name for p in temp.iterdir() if p.name.startswith("tinyh5-selftest-")] == []
    assert not Path(report_arg + ".tmp").exists()
    return done, report, wall_ms


def _check_passed(
    done: subprocess.CompletedProcess[str], report: dict[str, Any], wall_ms: float
) -> None:
    assert done.returncode == 0, done.stdout + done.stderr
    assert "Traceback" not in done.stderr, done.stderr
    assert report["schema"] == selftest.REPORT_SCHEMA == 1
    phases = report["phases"]
    assert [p["name"] for p in phases] == PHASE_NAMES == list(selftest.PHASES)
    assert [p["name"] for p in phases if not p["ok"]] == [], phases
    assert report["ok"] is True
    assert report["version"] == __version__
    assert report["frozen"] is False
    assert report["external_env_ok"] is True
    assert report["worker"]["qt_modules"] == []
    assert isinstance(report["worker"]["pid"], int)
    assert report["qt_platform"] == "offscreen"
    assert report["platform"] == sys.platform
    assert report["log_tail"] == []
    assert set(report["versions"]) == {
        "python",
        "numpy",
        "h5py",
        "hdf5",
        "hdf5plugin",
        "qt",
        "pyside6",
        "pyqtgraph",
    }
    assert all(report["versions"].values())
    if sys.platform == "darwin":
        assert report["malloc_large_cache"] == "0"
    if sys.platform.startswith("linux"):
        assert "libqoffscreen.so" in report["qt_plugins_loaded"]
    else:
        assert report["qt_plugins_loaded"] == []
    lines = done.stdout.splitlines()
    header = (
        f"TinyH5 self-test {__version__} (from source) on {sys.platform} "
        f"{report['machine']}, Qt platform offscreen"
    )
    assert header in lines, done.stdout
    for name in PHASE_NAMES:
        assert any(line.startswith(f"PASS {name} ") and line.endswith(" ms") for line in lines)
    assert lines[-1].startswith("Self-test passed in ")
    assert lines[-1].endswith(" s.")
    assert wall_ms <= limit(60_000, 180_000), f"{wall_ms:.0f} ms"
    assert report["elapsed_ms"] <= wall_ms


def test_the_self_test_passes_on_a_filtered_dataset(
    tmp_path: Path, fixtures: FixtureStore, record_property: Callable[[str, object], None]
) -> None:
    zoo = fixtures.path("zoo", "zoo.h5")
    report_path = tmp_path / "out Ü" / "selftest.json"
    shot = tmp_path / "out Ü" / "selftest.png"
    done, report, wall_ms = _self_test(
        tmp_path,
        [
            str(zoo),
            "/filters/zstd",
            "--self-test-report",
            str(report_path),
            "--self-test-shot",
            str(shot),
        ],
        record_property,
        "zoo",
    )
    _check_passed(done, report, wall_ms)
    assert report["file"] == str(zoo)
    assert report["object"] == "/filters/zstd"
    by_name = {p["name"]: p for p in report["phases"]}
    # 250 x 400 float32 with zstd: element (0, 0) read in the worker equals the I/O thread's
    assert by_name["worker_read"]["detail"].startswith("element (0, 0) = ")
    assert by_name["plot"]["detail"].endswith(f"screenshot {shot}")
    assert _png_size(shot) == (1280, 800)
    assert not shot.with_name(shot.name + ".tmp.png").exists()


def test_the_self_test_passes_on_the_bundled_sample(
    tmp_path: Path, record_property: Callable[[str, object], None]
) -> None:
    report_path = tmp_path / "selftest-sample.json"
    done, report, wall_ms = _self_test(
        tmp_path, ["--self-test-report", str(report_path)], record_property, "sample"
    )
    _check_passed(done, report, wall_ms)
    sample = SampleFile()
    try:
        assert report["file"] == sample.path()
    finally:
        sample.close()
    assert report["object"] == selftest.SAMPLE_OBJECT == "/signals/temperature"
    by_name = {p["name"]: p for p in report["phases"]}
    assert by_name["worker_read"]["detail"].startswith("element (0,) = ")
    assert by_name["read"]["detail"] == "20,000 rows x 1 columns"


# =============================================================================================
# in process, with fakes
# =============================================================================================
class FakeApp(QObject):
    """``exec()`` runs a local event loop; ``quit()``/``exit()`` end it; ``aboutToQuit`` follows,
    as ``QCoreApplication.exec`` emits it after its loop."""

    aboutToQuit = Signal()  # noqa: N815

    def __init__(self) -> None:
        super().__init__()
        self._loop: QEventLoop | None = None
        self.quits = 0

    def exec(self) -> int:
        loop = self._loop = QEventLoop()
        code = loop.exec()
        self._loop = None
        self.aboutToQuit.emit()
        return int(code)

    def quit(self) -> None:
        self.quits += 1
        self.exit(0)

    def exit(self, code: int) -> None:
        if self._loop is not None:
            self._loop.exit(code)


class FakeBrowse(QObject):
    fileOpened = Signal(object)  # noqa: N815
    fileOpenFailed = Signal(object)  # noqa: N815


class FakeWorker:
    def __init__(self) -> None:
        self.state = "ready"
        self.worker_info: dict[str, object] = {"pid": 4242, "qt_modules": []}
        self.pid = 4242


class FakeServices:
    def __init__(self) -> None:
        self.browse = FakeBrowse()
        self.worker = FakeWorker()
        self.shutdowns: list[float] = []

    def shutdown(self, timeout: float) -> bool:
        self.shutdowns.append(timeout)
        self.worker.state = "stopped"
        return True


class FakeWindow:
    """Records what the self-test asks of the window; ``answer`` emits the open's outcome."""

    def __init__(self, services: FakeServices, *, answer: bool) -> None:
        self.services = services
        self.answer = answer
        self.calls: list[str] = []
        self.requests: list[Any] = []

    def show(self) -> None:
        self.calls.append("show")

    def resize(self, width: int, height: int) -> None:
        self.calls.append(f"resize {width}x{height}")

    def process_cli(self, args: Any) -> None:
        self.calls.append("process_cli")
        self.requests.extend(args.requests)
        if not self.answer:
            return
        path = args.requests[0].path
        error = ErrorInfo(
            kind="FileNotFoundError",
            user_message="The file does not exist.",
            hint=None,
            detail=f"No such file: '{path}'",
            technical="",
            internal=False,
        )
        browse = self.services.browse
        QTimer.singleShot(0, lambda: browse.fileOpenFailed.emit(FileOpenFailed(1, path, error)))

    def save_layout(self) -> None:
        self.calls.append("save_layout")

    def release(self) -> None:
        self.calls.append("release")


class Recorded:
    def __init__(self, name: str, calls: list[str]) -> None:
        self.name = name
        self.calls = calls

    def sync(self) -> None:
        self.calls.append(f"{self.name}.sync")

    def uninstall(self) -> None:
        self.calls.append(f"{self.name}.uninstall")


def _fake_parts(*, answer: bool = True) -> tuple[AppParts, FakeWindow, FakeServices, FakeApp]:
    services = FakeServices()
    window = FakeWindow(services, answer=answer)
    app = FakeApp()
    calls = window.calls
    fake: Any = (app, window, services, Recorded("settings", calls), Recorded("crash", calls))
    parts = AppParts(fake[0], fake[1], fake[2], fake[3], fake[4], fake[0], None)
    return parts, window, services, app


@pytest.fixture
def fake_run(
    qapp: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> Callable[..., tuple[int, dict[str, Any], FakeWindow]]:
    """``selftest.run`` on fake parts; returns the exit code, the report and the window."""

    def go(argv: list[str], *, answer: bool = True) -> tuple[int, dict[str, Any], FakeWindow]:
        parts, window, _services, _app = _fake_parts(answer=answer)
        monkeypatch.setattr(app_module, "build_app", lambda _args, _paths: parts)
        report = tmp_path / "report.json"
        args = parse_cli(["--self-test", *argv, "--self-test-report", str(report)])
        paths = AppPaths(tmp_path / "config", tmp_path / "log", tmp_path / "cache")
        code = selftest.run(args, paths)
        return code, json.loads(report.read_text(encoding="utf-8")), window

    return go


def _phases(report: dict[str, Any]) -> list[tuple[str, bool, str]]:
    return [(p["name"], p["ok"], p["detail"]) for p in report["phases"]]


def test_a_file_that_fails_to_open_fails_open_and_skips_what_needs_it(
    fake_run: Callable[..., tuple[int, dict[str, Any], FakeWindow]],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    log_dir = tmp_path / "log"
    log_dir.mkdir()
    lines = [f"line {i}" for i in range(50)]
    (log_dir / "tinyh5.log").write_text("\n".join(lines) + "\n", encoding="utf-8")
    missing = tmp_path / "missing dir" / "nothing.h5"
    code, report, window = fake_run([str(missing), "/data"])
    assert code == 1
    assert report["ok"] is False
    detail = f"The file does not exist. (No such file: '{missing}')"
    assert _phases(report) == [
        ("runtime", True, "Qt platform offscreen"),
        ("resources", True, "30 icons, 8 application icon sizes"),
        ("filters", True, "12 filters"),
        ("open", False, detail),
        ("read", False, "skipped: open failed"),
        ("worker", True, "pid 4242"),
        ("worker_read", False, "skipped: open failed"),
        ("plot", False, "skipped: open failed"),
        ("imports", False, "skipped: open failed"),
        ("shutdown", True, ""),
    ]
    assert report["file"] == str(missing)
    assert report["object"] == "/data"
    assert report["log_tail"] == lines[-40:]
    assert report["worker"] == {"pid": 4242, "qt_modules": []}
    assert report["external_env_ok"] is True
    assert [r.path for r in window.requests] == [str(missing)]
    assert [r.object_path for r in window.requests] == ["/data"]
    assert window.calls == [
        "show",
        "resize 1280x800",
        "process_cli",
        "save_layout",
        "release",
        "crash.uninstall",
        "settings.sync",
    ]
    out = capsys.readouterr().out.splitlines()
    assert out[0] == (
        f"TinyH5 self-test {__version__} (from source) on {sys.platform} {report['machine']}, "
        "Qt platform offscreen"
    )
    assert out[4].startswith("FAIL open ")
    assert out[4].endswith(f" ms: {detail}")
    assert out[5] == "SKIP read: open failed"
    assert out[6].startswith("PASS worker ")
    assert out[7:10] == [f"SKIP {n}: open failed" for n in ("worker_read", "plot", "imports")]
    assert out[10].startswith("PASS shutdown ")
    assert out[-1] == f"Self-test failed: open ({detail})."
    assert not (tmp_path / "report.json.tmp").exists()


def test_a_phase_over_its_limit_fails(
    fake_run: Callable[..., tuple[int, dict[str, Any], FakeWindow]],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setitem(selftest.PHASE_LIMITS_S, "open", 0.3)
    target = tmp_path / "never.h5"
    code, report, _window = fake_run([str(target)], answer=False)
    assert code == 1
    by_name = {p["name"]: p for p in report["phases"]}
    assert by_name["open"]["detail"] == f"timed out after 0.3 s waiting for {target} to open"
    assert 300.0 <= by_name["open"]["ms"] < 5000.0
    assert by_name["read"]["detail"] == "skipped: open failed"
    assert by_name["shutdown"]["ok"] is True
    assert report["object"] == selftest.SAMPLE_OBJECT  # none named: the sample's object


def test_the_whole_limit_fails_the_running_phase_and_skips_the_rest(
    fake_run: Callable[..., tuple[int, dict[str, Any], FakeWindow]],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    for name in ("runtime", "resources", "filters"):
        monkeypatch.setattr(selftest._SelfTest, f"_phase_{name}", lambda _self: "stub")
    monkeypatch.setattr(selftest, "SELFTEST_TIMEOUT_S", 0.4)
    target = tmp_path / "never.h5"
    code, report, window = fake_run([str(target)], answer=False)
    assert code == 1
    assert _phases(report) == [
        ("runtime", True, "stub"),
        ("resources", True, "stub"),
        ("filters", True, "stub"),
        (
            "open",
            False,
            f"the self-test did not finish within 0.4 s (waiting for {target} to open)",
        ),
        *((name, False, "skipped: open failed") for name in PHASE_NAMES[4:-1]),
        ("shutdown", True, ""),
    ]
    assert "release" in window.calls  # the shutdown still ran


def test_the_report_is_written_before_the_shutdown_and_the_exit_code_is_1(
    fake_run: Callable[..., tuple[int, dict[str, Any], FakeWindow]],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Should ``shutdown_app`` end the process (a hung I/O thread), the report on disk already
    says that the shutdown did not finish, and the process exits 1."""
    seen: dict[str, Any] = {}
    real = app_module.shutdown_app

    def spy(window: Any, services: Any, settings: Any, **kwargs: Any) -> bool:
        seen["kwargs"] = kwargs
        seen["report"] = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
        return real(window, services, settings, **kwargs)

    monkeypatch.setattr(app_module, "shutdown_app", spy)
    code, report, _window = fake_run([str(tmp_path / "missing.h5")])
    assert code == 1
    assert seen["kwargs"] == {"exit_code": 1}
    early = seen["report"]
    assert early["ok"] is False
    assert early["phases"][-1] == {
        "name": "shutdown",
        "ok": False,
        "ms": 0.0,
        "detail": "the shutdown did not finish",
    }
    assert [p["name"] for p in early["phases"]] == PHASE_NAMES
    assert report["phases"][-1]["ok"] is True


def test_a_shutdown_that_leaves_the_worker_running_fails(
    fake_run: Callable[..., tuple[int, dict[str, Any], FakeWindow]],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(app_module, "shutdown_app", lambda *_a, **_k: False)
    _code, report, _window = fake_run([str(tmp_path / "missing.h5")])
    assert report["phases"][-1]["detail"] == (
        "the I/O thread did not stop; the background worker is ready, not stopped"
    )


@pytest.mark.allow_logged_errors  # the failed build is logged with its traceback
def test_a_window_that_cannot_be_built_fails_runtime(
    qapp: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def broken(_args: Any, _paths: Any) -> Any:
        raise RuntimeError("no display")

    monkeypatch.setattr(app_module, "build_app", broken)
    report_path = tmp_path / "r.json"
    args = parse_cli(["--self-test", "--self-test-report", str(report_path)])
    paths = AppPaths(tmp_path / "config", tmp_path / "log", tmp_path / "cache")
    assert selftest.run(args, paths) == 1
    report = json.loads(report_path.read_text(encoding="utf-8"))
    detail = "the window could not be built: RuntimeError: no display"
    assert _phases(report) == [
        ("runtime", False, detail),
        *((name, False, "skipped: runtime failed") for name in PHASE_NAMES[1:]),
    ]
    assert report["ok"] is False
    assert capsys.readouterr().out.splitlines()[-1] == f"Self-test failed: runtime ({detail})."


def test_plugins_are_read_from_the_process_maps() -> None:
    folder = "/tmp/.mount_TinyH5 x/usr/lib/tinyh5/_internal/PySide6/Qt/plugins"
    maps = "\n".join(
        [
            f"7f00-7f10 r-xp 00000000 08:01 11 {folder}/platforms/libqoffscreen.so",
            f"7f10-7f20 r--p 00010000 08:01 11 {folder}/platforms/libqoffscreen.so",
            f"7f20-7f30 r-xp 00000000 08:01 12 {folder}/imageformats/libqsvg.so (deleted)",
            "7f30-7f40 r-xp 00000000 08:01 13 /usr/lib/libc.so.6",
            "7f40-7f50 rw-p 00000000 00:00 0 ",
            "7f50-7f60 r-xp 00000000 08:01 14 /other/plugins/platforms/libqxcb.so",
        ]
    )
    assert selftest.plugins_in_maps(maps, [folder]) == ["libqoffscreen.so", "libqsvg.so"]
    assert selftest.plugins_in_maps(maps, []) == []


def test_the_frozen_check_of_the_outside_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Frozen: ``runtime.external_environ()`` cleans the bundle's variables, so the check finds
    nothing; an environment that kept them is reported by name."""
    root = Path("/opt/TinyH5 bundle/_internal")
    monkeypatch.setattr(runtime, "is_frozen", lambda: True)
    monkeypatch.setattr(runtime, "bundle_root", lambda: root)
    monkeypatch.setenv("QT_PLUGIN_PATH", f"{root}/PySide6/Qt/plugins")
    monkeypatch.setenv("_PYI_APPLICATION_HOME_DIR", str(root))
    assert selftest._external_env_problems() == []
    dirty = {
        "_PYI_PARENT_PROCESS_LEVEL": "1",
        "QT_PLUGIN_PATH": "/elsewhere",
        "QML2_IMPORT_PATH": f"{root}/qml",
        "LD_LIBRARY_PATH": f"/usr/lib:{root}",
    }
    monkeypatch.setattr(runtime, "external_environ", lambda *_a, **_k: dict(dirty))
    problems = selftest._external_env_problems()
    assert problems[:3] == [
        "programs TinyH5 starts would get _PYI_PARENT_PROCESS_LEVEL",
        "programs TinyH5 starts would get QT_PLUGIN_PATH",
        "programs TinyH5 starts would get QML2_IMPORT_PATH inside the bundle",
    ]
    linux = ["programs TinyH5 starts would get LD_LIBRARY_PATH inside the bundle"]
    assert problems[3:] == (linux if sys.platform.startswith("linux") else [])


def test_the_constants_of_4_4() -> None:
    assert selftest.SELFTEST_TIMEOUT_S == 180.0
    assert selftest.PHASE_LIMITS_S == {
        "open": 15.0,
        "read": 15.0,
        "worker": 30.0,
        "worker_read": 15.0,
        "plot": 30.0,
        "imports": 30.0,
        "shutdown": 10.0,
    }
    assert set(selftest.PHASE_NEEDS) <= set(selftest.PHASES)
    for name, needs in selftest.PHASE_NEEDS.items():
        assert all(selftest.PHASES.index(n) < selftest.PHASES.index(name) for n in needs)
