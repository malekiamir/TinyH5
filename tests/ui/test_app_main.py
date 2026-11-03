"""The application entry point (contract 4.18, 8.2 "test_app_main.py"): ``--version`` and
``--help`` return before Qt is imported; ``python -m tinyh5 FILE /OBJECT`` and the ``tinyh5``
console script start, open the file, start a worker that loads no Qt, and exit 0 with no
traceback (``TINYH5_TEST_QUIT_AFTER_MS``) with the object selected; the same on macOS's own
window system when ``TINYH5_NATIVE_GUI=1`` (a window appears for about 2 s; the macOS CI job sets
it); and the in-process pieces: ``qt_argv``, logging, thread-start logging, ``build_services``
and ``AppServices.shutdown``."""

from __future__ import annotations

import logging
import logging.handlers
import os
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import pytest
from PySide6.QtCore import QTimer
from pytestqt.qtbot import QtBot

from tests.timing import limit
from tinyh5 import __version__
from tinyh5.app import (
    LOG_BACKUPS,
    LOG_MAX_BYTES,
    QUIT_AFTER_ENV,
    _ThreadLogger,
    build_services,
    main,
    qt_argv,
    setup_logging,
    shutdown_app,
)
from tinyh5.core.budget import MemoryBudget
from tinyh5.core.util import KiB, MiB
from tinyh5.services.browse import BrowseService
from tinyh5.services.budget_bridge import BudgetBridge
from tinyh5.services.io_context import IoContext
from tinyh5.services.io_service import IoService
from tinyh5.services.page_cost import PageRouter
from tinyh5.services.paths import APP_DIR_ENV, AppPaths
from tinyh5.services.recent import RecentFiles
from tinyh5.services.sample import SampleFile
from tinyh5.services.settings import Settings
from tinyh5.services.statprobe import StatProbe
from tinyh5.services.tasks import TaskRegistry
from tinyh5.services.worker_client import WorkerClient

pytestmark = pytest.mark.gui

REPO = Path(__file__).resolve().parents[2]
RUN_TIMEOUT_S = 120
QUIT_AFTER_MS = 1500
#: ``1`` runs the application on the platform's own window system too (a window appears).
NATIVE_GUI_ENV = "TINYH5_NATIVE_GUI"


def app_env(tmp_path: Path, **extra: str) -> dict[str, str]:
    env = dict(os.environ)
    env["QT_QPA_PLATFORM"] = "offscreen"
    env[APP_DIR_ENV] = str(tmp_path / "app")
    env.pop("TINYH5_WATCHDOG", None)
    env.update(extra)
    return env


def run(args: list[str], env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        args,
        env=env,
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=RUN_TIMEOUT_S,
        check=False,
    )


# ---------------------------------------------------------------------------------------------
# before Qt
# ---------------------------------------------------------------------------------------------
def test_version_returns_fast_without_qt(tmp_path: Path) -> None:
    env = app_env(tmp_path)
    start = time.perf_counter()
    done = run([sys.executable, "-m", "tinyh5", "--version"], env)
    elapsed_ms = (time.perf_counter() - start) * 1000
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == f"TinyH5 {__version__}"
    assert elapsed_ms < limit(2000, 10_000)
    probe = (
        "import runpy, sys\n"
        "sys.argv = ['tinyh5', '--version']\n"
        "try:\n"
        "    runpy.run_module('tinyh5', run_name='__main__', alter_sys=True)\n"
        "except SystemExit as exc:\n"
        "    code = exc.code\n"
        "names = ('PySide6', 'h5py', 'numpy', 'hdf5plugin')\n"
        "heavy = sorted(m for m in names if m in sys.modules)\n"
        "print('RESULT', code, ','.join(heavy) or '-')\n"
    )
    done = run([sys.executable, "-c", probe], env)
    assert done.returncode == 0, done.stderr
    result = next(line for line in done.stdout.splitlines() if line.startswith("RESULT"))
    assert result == "RESULT 0 -"


def test_help_returns_zero(tmp_path: Path) -> None:
    done = run([sys.executable, "-m", "tinyh5", "--help"], app_env(tmp_path))
    assert done.returncode == 0, done.stderr
    assert "usage: tinyh5" in done.stdout
    assert not (tmp_path / "app").exists()  # nothing was written before Qt


def test_importing_the_main_module_runs_nothing(tmp_path: Path) -> None:
    """The worker child re-imports ``__main__`` as ``__mp_main__``: importing it must neither
    start the app nor load Qt."""
    probe = (
        "import sys, tinyh5.__main__\n"
        "print('RESULT', 'PySide6' in sys.modules, 'tinyh5.app' in sys.modules)\n"
    )
    done = run([sys.executable, "-c", probe], app_env(tmp_path))
    assert done.returncode == 0, done.stderr
    assert "RESULT False False" in done.stdout


@pytest.mark.parametrize(
    ("argv", "orig_argv", "expected"),
    [
        # python -m tinyh5 zoo.h5 /dtypes: "tinyh5" is the value of -m, Cocoa skips it too
        (
            ["/r/tinyh5/__main__.py", "zoo.h5", "/dtypes"],
            ["/v/bin/python3", "-m", "tinyh5", "zoo.h5", "/dtypes"],
            ["/r/tinyh5/__main__.py", "tinyh5", "zoo.h5", "/dtypes"],
        ),
        # the console script runs as "python3 /v/bin/tinyh5 ..."
        (
            ["/v/bin/tinyh5", "a.h5::/g"],
            ["/v/bin/python3", "/v/bin/tinyh5", "a.h5::/g"],
            ["/v/bin/tinyh5", "/v/bin/tinyh5", "a.h5::/g"],
        ),
        # options never reach Qt, so it parses none of them; empty arguments are dropped
        (
            ["/r/tinyh5/__main__.py", "-platform", "offscreen", "", "--", "-x.h5", "b.h5"],
            ["/v/bin/python3", "-X", "dev", "-m", "tinyh5", "-platform", "offscreen", "", "--",
             "-x.h5", "b.h5"],
            ["/r/tinyh5/__main__.py", "dev", "tinyh5", "offscreen", "b.h5"],
        ),
        ([], [], []),
    ],
)  # fmt: skip
def test_qt_argv_is_the_program_and_the_plain_arguments(
    argv: list[str], orig_argv: list[str], expected: list[str]
) -> None:
    assert qt_argv(argv, orig_argv) == expected


def test_qt_argv_reads_the_real_command_line(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["/r/tinyh5/__main__.py", "zoo.h5", "/dtypes"])
    monkeypatch.setattr(sys, "orig_argv", ["python", "-m", "tinyh5", "zoo.h5", "/dtypes"])
    assert qt_argv() == ["/r/tinyh5/__main__.py", "tinyh5", "zoo.h5", "/dtypes"]


def test_main_version_in_process(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--version"]) == 0
    assert capsys.readouterr().out.strip() == f"TinyH5 {__version__}"


# ---------------------------------------------------------------------------------------------
# the whole application, in a subprocess
# ---------------------------------------------------------------------------------------------
def _check_session(
    done: subprocess.CompletedProcess[str], tmp_path: Path, opened: Path, selected: str
) -> None:
    assert done.returncode == 0, done.stderr
    assert "Traceback" not in done.stderr, done.stderr
    root = tmp_path / "app"
    paths = AppPaths(root / "config", root / "log", root / "cache")
    log_text = paths.log_file.read_text(encoding="utf-8")
    assert "Traceback" not in log_text, log_text
    assert " ERROR " not in log_text, log_text
    assert "background worker ready" in log_text, log_text
    assert "Qt modules loaded: none" in log_text, log_text
    assert "thread tinyh5-io -> ident" in log_text
    assert "TinyH5 exited with code 0" in log_text
    # The command line opened one file and selected its object; nothing opened it again.
    assert f"quitting with {selected} (file " in log_text, log_text
    assert "the system asked to open" not in log_text, log_text
    settings = Settings(paths.settings_file)
    assert settings.recent() == [str(opened)]
    assert settings.geometry() is not None
    assert paths.fault_log.exists()
    assert paths.fault_log.stat().st_size == 0  # a clean run leaves nothing to report


def test_python_m_tinyh5_opens_a_file_and_exits_cleanly(
    tmp_path: Path, ci_fixture_path: Callable[[str], Path]
) -> None:
    zoo = ci_fixture_path("zoo.h5")
    env = app_env(tmp_path, **{QUIT_AFTER_ENV: str(QUIT_AFTER_MS)})
    done = run([sys.executable, "-m", "tinyh5", str(zoo), "/dtypes"], env)
    _check_session(done, tmp_path, zoo, "/dtypes")


@pytest.mark.skipif(
    sys.platform != "darwin" or os.environ.get(NATIVE_GUI_ENV) != "1",
    reason=f"starts the app on macOS's own window system; set {NATIVE_GUI_ENV}=1",
)
def test_macos_launch_does_not_open_the_command_line_again(
    tmp_path: Path, ci_fixture_path: Callable[[str], Path]
) -> None:
    """Cocoa sends every plain command-line argument back as a file-open event while the app
    launches. With only the program name in ``QApplication.arguments()`` (Qt drops the echoes it
    finds there), ``zoo.h5 /dtypes`` also opened a file "/dtypes" whose error took the
    selection, and the echo of zoo.h5 replaced the request selecting /dtypes."""
    zoo = ci_fixture_path("zoo.h5")
    env = app_env(tmp_path, **{QUIT_AFTER_ENV: str(QUIT_AFTER_MS), "QT_QPA_PLATFORM": "cocoa"})
    done = run([sys.executable, "-m", "tinyh5", str(zoo), "/dtypes"], env)
    _check_session(done, tmp_path, zoo, "/dtypes")


#: The installed ``tinyh5`` console script next to the interpreter (``shutil.which`` applies
#: PATHEXT, so on Windows it finds ``Scripts\tinyh5.exe``), or None.
CONSOLE_SCRIPT: str | None = shutil.which("tinyh5", path=str(Path(sys.executable).parent))


@pytest.mark.skipif(CONSOLE_SCRIPT is None, reason="console script not installed")
def test_console_script_opens_a_file_and_exits_cleanly(
    tmp_path: Path, ci_fixture_path: Callable[[str], Path]
) -> None:
    """The ``tinyh5`` script imports ``tinyh5.app`` at its top, and the spawn child re-imports
    the script: the worker must still load no Qt."""
    zoo = ci_fixture_path("zoo.h5")
    env = app_env(tmp_path, **{QUIT_AFTER_ENV: str(QUIT_AFTER_MS)})
    assert CONSOLE_SCRIPT is not None
    done = run([CONSOLE_SCRIPT, f"{zoo}::/dtypes/int8"], env)
    _check_session(done, tmp_path, zoo, "/dtypes/int8")


def test_a_file_that_fails_to_open_does_not_stop_the_app(tmp_path: Path) -> None:
    missing = tmp_path / "missing.h5"
    env = app_env(tmp_path, **{QUIT_AFTER_ENV: "200"})
    done = run([sys.executable, "-m", "tinyh5", str(missing), "--no-such-option"], env)
    assert done.returncode == 0, done.stderr
    assert "Traceback" not in done.stderr, done.stderr


def test_previous_crash_log_is_rotated(tmp_path: Path) -> None:
    log_dir = tmp_path / "app" / "log"
    log_dir.mkdir(parents=True)
    (log_dir / "faulthandler.log").write_text("Fatal Python error: Segmentation fault\n")
    env = app_env(tmp_path, **{QUIT_AFTER_ENV: "0"})
    done = run([sys.executable, "-m", "tinyh5"], env)
    assert done.returncode == 0, done.stderr
    assert (log_dir / "last-crash.log").read_text().startswith("Fatal Python error")
    assert (log_dir / "faulthandler.log").stat().st_size == 0
    assert "ended abnormally" in (log_dir / "tinyh5.log").read_text(encoding="utf-8")


# ---------------------------------------------------------------------------------------------
# in-process pieces
# ---------------------------------------------------------------------------------------------
def test_setup_logging_replaces_its_own_handlers(app_paths: AppPaths) -> None:
    logger = logging.getLogger("tinyh5")
    before = list(logger.handlers)
    try:
        setup_logging(app_paths)
        setup_logging(app_paths)
        ours = [h for h in logger.handlers if h not in before]
        kinds = sorted(type(h).__name__ for h in ours)
        assert kinds == ["RotatingFileHandler", "StreamHandler"]
        rotating = next(h for h in ours if isinstance(h, logging.handlers.RotatingFileHandler))
        assert rotating.maxBytes == LOG_MAX_BYTES == 1_000_000
        assert rotating.backupCount == LOG_BACKUPS == 3
        stream = next(h for h in ours if type(h) is logging.StreamHandler)
        assert stream.level == logging.WARNING
        logging.getLogger("tinyh5.test").info("hello from the test")
        rotating.flush()
        assert "hello from the test" in app_paths.log_file.read_text(encoding="utf-8")
    finally:
        for handler in list(logger.handlers):
            if handler not in before:
                logger.removeHandler(handler)
                handler.close()
        logger.setLevel(logging.NOTSET)


def test_thread_logger_names_every_new_thread(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="tinyh5.app")
    threads = _ThreadLogger()
    threads.install()
    try:
        worker = threading.Thread(target=lambda: None, name="tinyh5-test-thread")
        worker.start()
        worker.join(5)
    finally:
        threads.uninstall()
    messages = [r.getMessage() for r in caplog.records]
    assert any(m.startswith("thread MainThread -> ident 0x") for m in messages)
    assert any(m.startswith("thread tinyh5-test-thread -> ident 0x") for m in messages)
    assert sys.getprofile() is None


def test_build_services_without_the_worker(qtbot: QtBot, app_paths: AppPaths) -> None:
    budget = MemoryBudget(256 * MiB)
    services = build_services(
        budget, app_paths, start_worker=False, recent=["/data/a.h5", "/data/a.h5"]
    )
    try:
        assert isinstance(services.io, IoService)
        assert isinstance(services.worker, WorkerClient)
        assert isinstance(services.browse, BrowseService)
        assert isinstance(services.tasks, TaskRegistry)
        assert isinstance(services.bridge, BudgetBridge)
        assert isinstance(services.recent, RecentFiles)
        assert isinstance(services.stat, StatProbe)
        assert isinstance(services.sample, SampleFile)
        assert services.paths == app_paths
        assert services.budget is budget
        assert services.recent.paths() == ["/data/a.h5"]
        assert Path(services.sample.path()).is_file()
        tick = QTimer()
        tick.setSingleShot(True)
        with qtbot.waitSignal(tick.timeout, timeout=10_000):  # one event-loop pass
            tick.start(0)
        assert services.worker.state == "starting"
        assert services.worker.pid is None
    finally:
        assert services.shutdown(2.0) is True
    assert services.shutdown(2.0) is True  # idempotent
    assert str(services.worker.state) == "stopped"  # (str: mypy narrowed the property)
    assert services.stat.closed


def test_build_services_starts_the_worker_on_the_next_pass(qtbot: QtBot, services: Any) -> None:
    worker = services.worker
    qtbot.waitUntil(lambda: worker.state == "ready", timeout=20_000)
    info = worker.worker_info
    assert info is not None
    assert info["qt_modules"] == []
    assert worker.pid is not None
    assert worker.pid != os.getpid()


def test_build_services_takes_an_io_context_factory_and_a_router(
    qtbot: QtBot, app_paths: AppPaths, ci_fixture_path: Callable[[str], Path]
) -> None:
    """The test and measurement hooks of ``build_services`` (lead, wave 3: W4-A's scenarios
    need a small ``mdc_ceiling`` and ``PageRouter(max_hold_ms=0)`` in a whole window)."""
    budget = MemoryBudget(256 * MiB)
    made: list[tuple[str, MemoryBudget, StatProbe]] = []
    placed: list[tuple[str, int, str]] = []

    def context(b: MemoryBudget, stat: StatProbe) -> IoContext:
        made.append((threading.current_thread().name, b, stat))
        return IoContext(b, stat_probe=stat, mdc_ceiling=64 * KiB, handle_mdc_max=64 * KiB)

    class Spy(PageRouter):
        def place(
            self, file_id: int, group: str, start: int, index_type: str | None
        ) -> Literal["io", "worker"]:
            where = super().place(file_id, group, start, index_type)
            placed.append((group, start, where))
            return where

    services = build_services(
        budget,
        app_paths,
        start_worker=False,
        check_payloads=True,
        io_context=context,
        router=Spy(max_hold_ms=0),
    )
    try:
        browse = services.browse
        file_id = browse.open_file(str(ci_fixture_path("zoo.h5")))
        qtbot.waitUntil(lambda: browse.file_info(file_id) is not None, timeout=20_000)
        assert [(name, b, s) for name, b, s in made] == [("tinyh5-io", budget, services.stat)]
        with qtbot.waitSignal(browse.pageReady, timeout=20_000):
            browse.request_page(file_id, 1, 0, "/", 0)
        browse.request_page(file_id, 2, 0, "/groups", 3)  # queued for the (stopped) worker
        assert placed == [("/", 0, "io"), ("/groups", 3, "worker")]
    finally:
        assert services.shutdown(2.0) is True


def test_shutdown_app_saves_releases_and_stops_in_order(
    qtbot: QtBot, make_main_window: Callable[..., Any], services: Any, settings: Settings
) -> None:
    window = make_main_window()
    window.resize(700, 500)
    qtbot.waitUntil(lambda: window.width() == 700, timeout=10_000)
    assert shutdown_app(window, services, settings) is True
    assert Settings(settings.path).geometry() is not None  # the layout was saved
    assert services.stat.closed
    assert str(services.worker.state) == "stopped"
    assert shutdown_app(window, services, settings) is True  # idempotent


@pytest.mark.allow_logged_errors  # the broken save_layout is logged on purpose
def test_shutdown_app_exits_at_once_when_the_io_thread_hangs(
    monkeypatch: pytest.MonkeyPatch, settings: Settings, caplog: pytest.LogCaptureFixture
) -> None:
    """Scenario R8's path without a hung thread: ``services.shutdown`` reports False, so the
    settings are written, logging is flushed and ``os._exit(0)`` ends the process [Q10b]."""
    calls: list[object] = []

    class Window:
        def save_layout(self) -> None:
            calls.append("save_layout")
            raise RuntimeError("a broken save does not stop the shutdown")

        def release(self) -> None:
            calls.append("release")

    class Services:
        def shutdown(self, timeout: float) -> bool:
            calls.append(("shutdown", timeout))
            return False

    sync = settings.sync

    def record_sync() -> None:
        calls.append("sync")
        sync()

    monkeypatch.setattr(settings, "sync", record_sync)
    monkeypatch.setattr(logging, "shutdown", lambda: calls.append("logging.shutdown"))
    monkeypatch.setattr(os, "_exit", lambda code: calls.append(("_exit", code)))
    window: Any = Window()
    stopped: Any = Services()
    with caplog.at_level(logging.WARNING, logger="tinyh5.app"):
        assert shutdown_app(window, stopped, settings, timeout=0.5) is False
    assert [r.getMessage() for r in caplog.records if r.name == "tinyh5.app"] == [
        "saving the window state failed",
        "the I/O thread did not stop within 0.5 s; exiting at once",
    ]
    assert calls == [
        "save_layout",
        "release",
        ("shutdown", 0.5),
        "sync",
        "logging.shutdown",
        ("_exit", 0),
    ]
