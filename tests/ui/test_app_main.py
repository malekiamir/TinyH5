"""The application entry point (contract 4.18, 8.2 "test_app_main.py"): ``--version`` and
``--help`` return before Qt is imported; ``python -m tinyh5 FILE /OBJECT`` and the ``tinyh5``
console script start, open the file, start a worker that loads no Qt, and exit 0 with no
traceback (``TINYH5_TEST_QUIT_AFTER_MS``) with the object selected; the same on macOS's own
window system when ``TINYH5_NATIVE_GUI=1`` (a window appears for about 2 s; the macOS CI job sets
it); and the in-process pieces: ``qt_argv``, logging, thread-start logging, ``build_services``
and ``AppServices.shutdown``.

Milestone 3 (3.7, 4.7, 8.2): the macOS re-exec for ``MallocLargeCache=0`` in a real subprocess
(started without the variable and without ``TINYH5_NO_REEXEC``: the log shows the re-exec, the
new process has the policy, the command line still selects its object and nothing is opened
twice), ``apply_allocator_policy`` in-process (``execv`` arguments, an ``OSError`` logged once
with the environment restored, the guard, Linux and Windows), the ``GridService`` in
``build_services`` and its shutdown before the browse service, and the number format and pinned
index handed to the window's menus.

Milestone 4 (4.5.5, 3.9, 3.11): ``build_services(..., settings=None)`` builds the
``PlotService`` as ``AppServices.plot``; the default I/O context owns the disk cache in
``paths.cache_dir / "pyramids"`` with the cap of ``Settings.cache_cap_bytes()`` (the settings
given, else ``Settings(paths.settings_file)``), and its first use removes temporary cache files
older than an hour; a custom factory has no disk cache; ``app.main`` hands its own settings to
``build_services``; ``AppServices.shutdown`` stops the plot service first (a failing stop is
logged and the others still stop), also while a cache request is in flight."""

from __future__ import annotations

import dataclasses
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
from PySide6.QtCore import QObject, QTimer
from pytestqt.qtbot import QtBot

import tinyh5.app as app_module
from tests.conftest import (
    CHILD_HOOK,
    CHILD_HOOK_ENV,
    MALLOC_USAGE,
    REEXEC_GUARD_ENV,
    FixtureStore,
    _restore_environ,
    _set_environ,
)
from tests.timing import limit
from tinyh5 import __version__
from tinyh5.app import (
    LOG_BACKUPS,
    LOG_MAX_BYTES,
    QUIT_AFTER_ENV,
    _ThreadLogger,
    apply_allocator_policy,
    build_services,
    hand_grid_settings,
    main,
    qt_argv,
    setup_logging,
    shutdown_app,
)
from tinyh5.core.budget import MemoryBudget
from tinyh5.core.decimate import PixelGrid, Selector
from tinyh5.core.util import KiB, MiB
from tinyh5.services import runtime
from tinyh5.services.browse import BrowseService
from tinyh5.services.budget_bridge import BudgetBridge
from tinyh5.services.cells import NumberFormat
from tinyh5.services.cli import parse_cli
from tinyh5.services.grid_service import GridService
from tinyh5.services.io_context import IoContext
from tinyh5.services.io_service import IoService
from tinyh5.services.page_cost import PageRouter
from tinyh5.services.paths import APP_DIR_ENV, AppPaths
from tinyh5.services.plot_cache import CACHE_SUBDIR, TEMP_MAX_AGE_S
from tinyh5.services.plot_service import PlotService
from tinyh5.services.plot_types import CacheInfo
from tinyh5.services.recent import RecentFiles
from tinyh5.services.requests import CancelToken, Outcome, Priority
from tinyh5.services.sample import SampleFile
from tinyh5.services.search_service import SearchService
from tinyh5.services.settings import Settings
from tinyh5.services.statprobe import StatProbe
from tinyh5.services.tasks import TaskRegistry
from tinyh5.services.worker_client import WorkerClient
from tinyh5.ui.main_window import AppServices

pytestmark = pytest.mark.gui

REPO = Path(__file__).resolve().parents[2]
RUN_TIMEOUT_S = 120
QUIT_AFTER_MS = 1500
#: ``1`` runs the application on the platform's own window system too (a window appears).
NATIVE_GUI_ENV = "TINYH5_NATIVE_GUI"


def app_env(tmp_path: Path, **extra: str) -> dict[str, str]:
    """The environment of an application subprocess: offscreen, its own app folder, and none of
    the variables this test session sets for its own processes (the worker's read-path guard
    hook, the re-exec guard) unless the test passes them in ``extra``."""
    env = dict(os.environ)
    env["QT_QPA_PLATFORM"] = "offscreen"
    env[APP_DIR_ENV] = str(tmp_path / "app")
    for name in ("TINYH5_WATCHDOG", CHILD_HOOK_ENV, REEXEC_GUARD_ENV):
        env.pop(name, None)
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
# the test session's own environment
# ---------------------------------------------------------------------------------------------
def test_app_env_drops_the_session_variables_unless_passed(tmp_path: Path) -> None:
    """tests/conftest.py sets the re-exec guard for the whole session and the worker's guard
    hook while the read-path guard is installed; an application subprocess gets neither unless
    the test asks for it."""
    assert os.environ[REEXEC_GUARD_ENV] == "1"
    if os.environ.get("TINYH5_READ_GUARD", "1") != "0":
        assert os.environ[CHILD_HOOK_ENV] == CHILD_HOOK == "tests.guard:install"
    env = app_env(tmp_path)
    assert REEXEC_GUARD_ENV not in env
    assert CHILD_HOOK_ENV not in env
    assert env["QT_QPA_PLATFORM"] == "offscreen"
    kept = app_env(tmp_path, **{REEXEC_GUARD_ENV: "1", CHILD_HOOK_ENV: CHILD_HOOK})
    assert kept[REEXEC_GUARD_ENV] == "1"
    assert kept[CHILD_HOOK_ENV] == CHILD_HOOK


def test_session_variables_are_restored_afterwards(monkeypatch: pytest.MonkeyPatch) -> None:
    """What tests/conftest.py replaces in ``os.environ`` (the re-exec guard in
    ``pytest_configure``, the worker hook in ``_read_path_guard``) is put back afterwards: an
    unset variable is removed again, a set one gets its earlier value back, and setting a
    variable twice keeps the first saved value."""
    unset, preset = "TINYH5_TEST_SESSION_UNSET", "TINYH5_TEST_SESSION_SET"
    monkeypatch.delenv(unset, raising=False)
    monkeypatch.setenv(preset, "before")
    saved: dict[str, str | None] = {}
    _set_environ(unset, "1", saved)
    _set_environ(preset, "during", saved)
    _set_environ(preset, "again", saved)
    assert (os.environ[unset], os.environ[preset]) == ("1", "again")
    assert saved == {unset: None, preset: "before"}
    _restore_environ(saved)
    assert unset not in os.environ
    assert os.environ[preset] == "before"
    assert saved == {}


def test_macos_test_runs_need_the_allocator_policy() -> None:
    """Rule 0.24: on macOS a pytest session without ``MallocLargeCache=0`` stops with a usage
    error naming the command; elsewhere (and with the variable) it runs."""
    command = [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-q", "--co"]
    target = str(REPO / "tests" / "test_guard.py")
    without = {k: v for k, v in os.environ.items() if k != "MallocLargeCache"}
    done = run([*command, target], without)
    if sys.platform == "darwin":
        assert done.returncode == pytest.ExitCode.USAGE_ERROR, done.stdout + done.stderr
        assert MALLOC_USAGE in done.stderr, done.stderr
        assert MALLOC_USAGE == "On macOS run the tests as: MallocLargeCache=0 uv run pytest …"
    else:
        assert done.returncode == pytest.ExitCode.OK, done.stdout + done.stderr
    done = run([*command, target], {**without, "MallocLargeCache": "0"})
    assert done.returncode == pytest.ExitCode.OK, done.stdout + done.stderr
    assert "test_guard.py" in done.stdout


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
        assert isinstance(services.grid, GridService)
        assert isinstance(services.search, SearchService)  # Milestone 5b (4.5 #6)
        assert services.cache_check is None  # no stored cache folder: the default one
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


# ---------------------------------------------------------------------------------------------
# Milestone 3: the allocator policy (3.7), the grid service, the grid settings (4.7)
# ---------------------------------------------------------------------------------------------
REEXEC_LINE = "re-executing the app with MallocLargeCache=0 for the macOS allocator policy"


def test_macos_reexec_gives_the_ui_process_the_allocator_policy(
    tmp_path: Path, ci_fixture_path: Callable[[str], Path]
) -> None:
    """Started without ``MallocLargeCache`` and without the re-exec guard, the app re-executes
    itself once on macOS with the variable set, before Qt; the new process logs the policy, the
    command line still opens zoo.h5 and selects /dtypes, and nothing opens it again (13 L-2).
    Elsewhere nothing is re-executed."""
    zoo = ci_fixture_path("zoo.h5")
    env = app_env(tmp_path, **{QUIT_AFTER_ENV: str(QUIT_AFTER_MS)})
    env.pop(runtime.MALLOC_LARGE_CACHE_ENV, None)
    assert REEXEC_GUARD_ENV not in env
    done = run([sys.executable, "-m", "tinyh5", str(zoo), "/dtypes"], env)
    _check_session(done, tmp_path, zoo, "/dtypes")
    log_text = (tmp_path / "app" / "log" / "tinyh5.log").read_text(encoding="utf-8")
    lines = log_text.splitlines()
    starts = [i for i, line in enumerate(lines) if f"TinyH5 {__version__} starting" in line]
    assert len(starts) == 1, log_text  # the first process re-executes before it starts
    if sys.platform == "darwin":
        reexecs = [i for i, line in enumerate(lines) if REEXEC_LINE in line]
        assert len(reexecs) == 1, log_text
        assert reexecs[0] < starts[0]
        assert "allocator policy: MallocLargeCache=0" in log_text, log_text
        assert "could not re-execute" not in log_text
    else:
        assert REEXEC_LINE not in log_text


class _Execd(Exception):
    """Stands for a successful ``os.execv`` (which never returns)."""


@pytest.mark.parametrize("before", [None, "1"])
def test_reexec_runs_this_interpreter_with_its_own_command_line(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, before: str | None
) -> None:
    name = runtime.MALLOC_LARGE_CACHE_ENV
    monkeypatch.delenv(REEXEC_GUARD_ENV, raising=False)
    if before is None:
        monkeypatch.delenv(name, raising=False)
    else:
        monkeypatch.setenv(name, before)
    orig = ["/v/bin/python3", "-X", "dev", "-m", "tinyh5", "zoo.h5", "/dtypes"]
    monkeypatch.setattr(sys, "orig_argv", orig)
    calls: list[tuple[str, list[str], str | None]] = []

    def fake_execv(path: str, argv: list[str]) -> None:
        calls.append((path, list(argv), os.environ.get(name)))
        raise _Execd

    monkeypatch.setattr(os, "execv", fake_execv)
    with caplog.at_level(logging.INFO, logger="tinyh5.app"), pytest.raises(_Execd):
        apply_allocator_policy("darwin")
    # every argument kept, so qt_argv still drops Cocoa's launch echoes after the re-exec
    assert calls == [(sys.executable, [sys.executable, *orig[1:]], "0")]
    assert [r.getMessage() for r in caplog.records] == [REEXEC_LINE]


@pytest.mark.parametrize("before", [None, "1"])
def test_a_failing_execv_is_logged_once_and_the_app_continues(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, before: str | None
) -> None:
    """3.7: an ``OSError`` from ``execv`` is logged once (a warning, not an error) and the app
    runs on without the policy; the environment is what it was."""
    name = runtime.MALLOC_LARGE_CACHE_ENV
    monkeypatch.delenv(REEXEC_GUARD_ENV, raising=False)
    if before is None:
        monkeypatch.delenv(name, raising=False)
    else:
        monkeypatch.setenv(name, before)
    monkeypatch.setattr(sys, "orig_argv", ["/v/bin/python3", "-m", "tinyh5"])

    def failing_execv(path: str, argv: list[str]) -> None:
        raise OSError(8, "Exec format error", path)

    monkeypatch.setattr(os, "execv", failing_execv)
    with caplog.at_level(logging.INFO, logger="tinyh5.app"):
        assert apply_allocator_policy("darwin") is False
    assert os.environ.get(name) == before
    warnings = [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert [r.getMessage() for r in warnings] == [
        "could not re-execute the app with MallocLargeCache=0; running without the allocator policy"
    ]
    assert warnings[0].levelno == logging.WARNING
    assert warnings[0].exc_info is not None


def test_no_reexec_when_guarded_set_frozen_or_not_macos(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    name = runtime.MALLOC_LARGE_CACHE_ENV
    execs: list[object] = []
    monkeypatch.setattr(os, "execv", lambda *a: execs.append(a))
    monkeypatch.setattr(sys, "orig_argv", ["/v/bin/python3", "-m", "tinyh5"])
    # the test session's guard (tests/conftest.py) with the variable set: nothing to do
    assert os.environ[REEXEC_GUARD_ENV] == "1"
    assert apply_allocator_policy("darwin") is (os.environ.get(name) == "0")
    # the guard alone stops it, without the policy
    monkeypatch.delenv(name, raising=False)
    with caplog.at_level(logging.INFO, logger="tinyh5.app"):
        assert apply_allocator_policy("darwin") is False
    assert "allocator policy: MallocLargeCache=unset" in caplog.messages
    # the variable alone stops it, with the policy
    monkeypatch.delenv(REEXEC_GUARD_ENV)
    monkeypatch.setenv(name, "0")
    assert apply_allocator_policy("darwin") is True
    # Windows: nothing at all; a frozen bundle: LSEnvironment's job (M6)
    monkeypatch.delenv(name)
    assert apply_allocator_policy("win32") is False
    monkeypatch.setattr(runtime, "needs_reexec", lambda **_k: False)
    assert apply_allocator_policy("darwin") is False
    assert execs == []
    # Linux: glibc's mallopt in-process, no re-exec
    applied: list[str] = []

    def fake_policy(platform: str = sys.platform) -> bool:
        applied.append(platform)
        return True

    monkeypatch.setattr(runtime, "apply_malloc_policy", fake_policy)
    with caplog.at_level(logging.INFO, logger="tinyh5.app"):
        assert apply_allocator_policy("linux") is True
    assert applied == ["linux"]
    assert "allocator policy: glibc mallopt applied" in caplog.messages
    assert execs == []


def test_main_applies_the_allocator_policy_before_the_fault_log(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """``main`` sets up logging, then the policy (which may re-execute), then the fault log, so
    a re-executed process never leaves the first one's fault log open."""
    order: list[str] = []

    def step(name: str, result: object = None) -> Callable[..., Any]:
        def run_step(*_args: object) -> object:
            order.append(name)
            return result

        return run_step

    monkeypatch.setenv(APP_DIR_ENV, str(tmp_path / "app"))
    monkeypatch.setattr(app_module, "setup_logging", step("logging"))
    monkeypatch.setattr(app_module, "apply_allocator_policy", step("policy", True))
    monkeypatch.setattr(app_module, "rotate_fault_log", step("rotate"))
    monkeypatch.setattr(app_module, "enable_fault_log", step("fault log"))
    monkeypatch.setattr(app_module, "_run", step("qt", 0))
    monkeypatch.setattr(app_module._ThreadLogger, "install", lambda _self: None)
    monkeypatch.setattr(logging, "shutdown", step("logging.shutdown"))
    assert main([]) == 0
    assert order == ["logging", "policy", "rotate", "fault log", "qt", "logging.shutdown"]


def test_appservices_stop_the_grid_service_before_the_browse_service(
    qtbot: QtBot, app_paths: AppPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    services = build_services(MemoryBudget(256 * MiB), app_paths, start_worker=False)
    order: list[str] = []
    grid = services.grid
    assert isinstance(grid, GridService)
    for name, service in (("grid", grid), ("browse", services.browse)):
        real = service.shutdown

        def record(*args: Any, _name: str = name, _real: Any = real) -> Any:
            order.append(_name)
            return _real(*args)

        monkeypatch.setattr(service, "shutdown", record)
    assert services.shutdown(2.0) is True
    assert order == ["grid", "browse"]
    assert services.shutdown(2.0) is True  # idempotent: nothing stopped twice
    assert order == ["grid", "browse"]


def test_the_grid_settings_are_handed_to_the_window(
    make_main_window: Callable[..., Any], settings: Settings
) -> None:
    fmt = NumberFormat("scientific", 3, "grouped", "_")
    settings.set_number_format(fmt)
    settings.set_pin_index(False)
    window = make_main_window(show=False)
    hand_grid_settings(window, settings)
    registry = window.registry
    checked = [
        action_id
        for action_id in ("data.float_scientific", "data.decimals_3", "data.int_grouped")
        if registry.action(action_id).isChecked()
    ]
    assert checked == ["data.float_scientific", "data.decimals_3", "data.int_grouped"]
    assert registry.action("data.sep_underscore").isChecked()
    assert not registry.action("data.float_auto").isChecked()
    assert not registry.action("data.pin_index").isChecked()


# ---------------------------------------------------------------------------------------------
# Milestone 4: the plot service, the disk cache's folder and cap, the shutdown order (4.5.5)
# ---------------------------------------------------------------------------------------------
#: A temporary cache file name of a worker (``<16 hex>-<24 hex>.pyr.tmp.<pid>.<8 hex>``, 3.9).
OLD_TEMP = "0123456789abcdef-0123456789abcdef01234567.pyr.tmp.4242.deadbeef"
FRESH_TEMP = "fedcba9876543210-0123456789abcdef01234567.pyr.tmp.4243.cafef00d"


def _context_facts(qtbot: QtBot, services: Any) -> dict[str, Any]:
    """What the I/O thread's context says about the disk cache (a job on the I/O thread: the
    context and its cache live there)."""

    def probe(ctx: IoContext, _token: CancelToken) -> dict[str, Any]:
        cache = ctx.plot_cache  # the first cache use of the session
        return {
            "root": ctx.cache_root,
            "cache_root": None if cache is None else cache.root,
            "cap": None if cache is None else cache.cap,
        }

    got: list[Outcome] = []
    services.io.submit(Priority.VISIBLE, ("app-test", 0), probe, got.append, label="probe")
    qtbot.waitUntil(lambda: bool(got), timeout=20_000)
    assert got[0].ok, got[0].error
    value = got[0].value
    assert isinstance(value, dict)
    return value


def _plant_temps(root: Path) -> tuple[Path, Path]:
    root.mkdir(parents=True)
    old = root / OLD_TEMP
    fresh = root / FRESH_TEMP
    for path in (old, fresh):
        path.write_bytes(b"\0" * 1000)
    past = time.time() - TEMP_MAX_AGE_S - 600
    os.utime(old, (past, past))
    return old, fresh


def test_build_services_builds_the_plot_service_with_the_disk_cache(
    qtbot: QtBot, app_paths: AppPaths
) -> None:
    """Without ``settings`` the INI at ``paths.settings_file`` gives the cap; the cache folder is
    ``paths.cache_dir / "pyramids"``; its first use removes the temporaries older than an hour
    and keeps a live writer's; the plot service answers cache requests from it."""
    app_paths.config_dir.mkdir(parents=True)
    stored = Settings(app_paths.settings_file)
    stored.set_cache_cap_bytes(5 * MiB)
    stored.sync()
    root = app_paths.cache_dir / CACHE_SUBDIR
    old, fresh = _plant_temps(root)
    services = build_services(MemoryBudget(256 * MiB), app_paths, start_worker=False)
    try:
        plot = services.plot
        assert isinstance(plot, PlotService)
        assert plot.parent() is None  # held by AppServices, like the grid service
        facts = _context_facts(qtbot, services)
        assert facts == {"root": root, "cache_root": root, "cap": 5 * MiB}
        assert not old.exists()  # older than TEMP_MAX_AGE_S: removed at the first use
        assert fresh.exists()  # a live writer's (modified now): kept
        with qtbot.waitSignal(plot.cacheInfo, timeout=20_000) as info:
            plot.cache_info()
        assert info.args == [CacheInfo(1000, 1, 0)]  # the live writer's temporary is left
    finally:
        assert services.shutdown(2.0) is True
    assert fresh.exists()  # shutting down deletes no cache file


def test_build_services_takes_the_settings_it_is_given(
    qtbot: QtBot, app_paths: AppPaths, settings: Settings
) -> None:
    """``app.main`` passes its own instance: its cap wins over the INI at
    ``paths.settings_file`` (here absent, so its default would be 1 GiB)."""
    assert settings.path != app_paths.settings_file
    settings.set_cache_cap_bytes(0)  # 0: nothing is written to the disk cache
    services = build_services(
        MemoryBudget(256 * MiB), app_paths, start_worker=False, settings=settings
    )
    try:
        root = app_paths.cache_dir / CACHE_SUBDIR
        assert _context_facts(qtbot, services) == {"root": root, "cache_root": root, "cap": 0}
        assert not app_paths.settings_file.exists()  # the default INI was never created
    finally:
        assert services.shutdown(2.0) is True


def test_a_custom_io_context_factory_has_no_disk_cache(qtbot: QtBot, app_paths: AppPaths) -> None:
    """13 L-4: tests and measurements that build their own context write no cache file."""
    services = build_services(
        MemoryBudget(256 * MiB),
        app_paths,
        start_worker=False,
        io_context=lambda b, s: IoContext(b, stat_probe=s),
    )
    try:
        plot = services.plot
        assert isinstance(plot, PlotService)
        facts = _context_facts(qtbot, services)
        assert facts == {"root": None, "cache_root": None, "cap": None}
        with qtbot.waitSignal(plot.cacheInfo, timeout=20_000) as info:
            plot.clear_cache()
        assert info.args == [CacheInfo(0, 0, 0)]
        assert not (app_paths.cache_dir / CACHE_SUBDIR).exists()
        plot.set_cache_root(app_paths.cache_dir / "elsewhere" / CACHE_SUBDIR)
        assert plot.former_roots() == ()  # a move from no root clears nothing
    finally:
        assert services.shutdown(2.0) is True


def test_the_first_cache_move_leaves_and_clears_the_default_root(
    qtbot: QtBot, app_paths: AppPaths
) -> None:
    """Milestone 5b 3.5.3 (gate 1 review): the plot and statistics services are built with the
    root the default context starts with, so the first move clears that folder's committed
    files and makes it a former root of both (else a scan committing there after the move
    would be kept, rule 72)."""
    root = app_paths.cache_dir / CACHE_SUBDIR
    root.mkdir(parents=True)
    committed = root / f"{'0' * 16}-{'0' * 24}.pyr"
    committed.write_bytes(b"\0" * 1000)
    services = build_services(MemoryBudget(256 * MiB), app_paths, start_worker=False)
    try:
        plot, stats = services.plot, services.stats
        assert isinstance(plot, PlotService)
        new = app_paths.cache_dir / "moved" / CACHE_SUBDIR
        with qtbot.waitSignal(
            plot.cacheInfo, timeout=20_000, check_params_cb=lambda i: i.op == "clear_root"
        ):
            plot.set_cache_root(new)
            stats.set_cache_root(new)
        assert plot.former_roots() == (root,)
        assert stats.former_roots() == (root,)
        assert not committed.exists()
        assert _context_facts(qtbot, services)["root"] == new
    finally:
        assert services.shutdown(2.0) is True


def record_menu_translators(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """Wrap ``actions.install_mac_menu_translator`` (``_run`` installs it on macOS) so that a
    test running ``_run`` in this process can remove what it installed
    (:func:`remove_menu_translators`)."""
    import tinyh5.ui.actions as actions_module

    installed: list[Any] = []
    real = actions_module.install_mac_menu_translator

    def install(app: Any, platform: str = sys.platform) -> Any:
        translator = real(app, platform)
        installed.append(translator)
        return translator

    monkeypatch.setattr(actions_module, "install_mac_menu_translator", install)
    return installed


def remove_menu_translators(installed: list[Any]) -> None:
    """Uninstall the translators :func:`record_menu_translators` saw installed."""
    from PySide6.QtCore import QCoreApplication

    for translator in installed:
        if translator is not None:
            QCoreApplication.removeTranslator(translator)
            translator.setParent(None)


def test_main_hands_its_settings_to_build_services(
    qapp: Any, app_paths: AppPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``_run`` reads ``Settings(paths.settings_file)`` once and passes that instance (4.5.5).
    Everything before ``build_services`` that would change this test process (crash hooks, the
    application event filter, the theme, the runtime switches) is replaced; the run stops at
    ``build_services``."""
    from PySide6.QtCore import QCoreApplication

    import tinyh5.services.runtime as runtime_module
    import tinyh5.ui.crash as crash_module
    import tinyh5.ui.open_flows as open_flows_module
    import tinyh5.ui.theme.manager as manager_module

    class Stop(Exception):
        pass

    class Inert:
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            pass

        def install(self, *_args: Any) -> None:
            pass

    seen: dict[str, Any] = {}

    def spy(budget: MemoryBudget, paths: AppPaths, **kwargs: Any) -> Any:
        seen.update(kwargs, paths=paths)
        raise Stop

    monkeypatch.setattr(crash_module, "CrashHandler", Inert)
    monkeypatch.setattr(open_flows_module, "AppEventFilter", Inert)
    monkeypatch.setattr(manager_module, "ThemeManager", Inert)
    monkeypatch.setattr(runtime_module, "configure_runtime", lambda: None)
    monkeypatch.setattr(app_module, "build_services", spy)
    translators = record_menu_translators(monkeypatch)
    names = (QCoreApplication.organizationName(), QCoreApplication.applicationName())
    try:
        with pytest.raises(Stop):
            app_module._run(parse_cli([]), app_paths)
    finally:
        QCoreApplication.setOrganizationName(names[0])
        QCoreApplication.setApplicationName(names[1])
        remove_menu_translators(translators)
    given = seen["settings"]
    assert isinstance(given, Settings)
    assert given.path == app_paths.settings_file
    assert seen["paths"] == app_paths
    assert seen["recent"] == given.recent()


@pytest.mark.parametrize("platform", ["darwin", "linux", "win32"])
def test_the_settings_menu_text_is_translated_on_macos_only(qapp: Any, platform: str) -> None:
    """5b 11.3 #5: on macOS the cocoa title of the ``PreferencesRole`` item (Qt's string
    ``"Preferences..."`` in context ``MAC_APPLICATION_MENU``) becomes "Settings…" and every
    other text stays untranslated (also "Preferences..." in another context, and the other
    application-menu strings); elsewhere no translator is installed."""
    from PySide6.QtCore import QCoreApplication

    from tinyh5.ui.actions import MAC_SETTINGS_TEXT, install_mac_menu_translator

    def tr(context: str, text: str) -> str:
        return QCoreApplication.translate(context, text)

    others = [
        ("MAC_APPLICATION_MENU", "Quit %1"),
        ("MAC_APPLICATION_MENU", "About %1"),
        ("QMenuBar", "Preferences..."),
        ("QLineEdit", "&Undo"),
    ]
    assert tr("MAC_APPLICATION_MENU", "Preferences...") == "Preferences..."
    translator = install_mac_menu_translator(qapp, platform)
    try:
        if platform != "darwin":
            assert translator is None
            assert tr("MAC_APPLICATION_MENU", "Preferences...") == "Preferences..."
            return
        assert translator is not None
        assert MAC_SETTINGS_TEXT == "Settings…"
        assert tr("MAC_APPLICATION_MENU", "Preferences...") == MAC_SETTINGS_TEXT
        for context, text in others:
            assert tr(context, text) == text, (context, text)
    finally:
        if translator is not None:
            QCoreApplication.removeTranslator(translator)
            translator.setParent(None)
    assert tr("MAC_APPLICATION_MENU", "Preferences...") == "Preferences..."


def test_run_installs_the_settings_menu_text_before_the_services(
    qapp: Any, app_paths: AppPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``_run`` installs the macOS Settings… translator right after the ``QApplication``
    exists, so the text is in place before the window builds its menus (checked when
    ``build_services`` is reached; the run stops there, as in the test above)."""
    from PySide6.QtCore import QCoreApplication

    import tinyh5.services.runtime as runtime_module
    import tinyh5.ui.crash as crash_module
    import tinyh5.ui.open_flows as open_flows_module
    import tinyh5.ui.theme.manager as manager_module

    class Stop(Exception):
        pass

    class Inert:
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            pass

        def install(self, *_args: Any) -> None:
            pass

    seen: list[str] = []

    def spy(_budget: MemoryBudget, _paths: AppPaths, **_kwargs: Any) -> Any:
        seen.append(QCoreApplication.translate("MAC_APPLICATION_MENU", "Preferences..."))
        raise Stop

    installed = record_menu_translators(monkeypatch)
    monkeypatch.setattr(crash_module, "CrashHandler", Inert)
    monkeypatch.setattr(open_flows_module, "AppEventFilter", Inert)
    monkeypatch.setattr(manager_module, "ThemeManager", Inert)
    monkeypatch.setattr(runtime_module, "configure_runtime", lambda: None)
    monkeypatch.setattr(app_module, "build_services", spy)
    names = (QCoreApplication.organizationName(), QCoreApplication.applicationName())
    try:
        with pytest.raises(Stop):
            app_module._run(parse_cli([]), app_paths)
    finally:
        QCoreApplication.setOrganizationName(names[0])
        QCoreApplication.setApplicationName(names[1])
        remove_menu_translators(installed)
    assert len(installed) == 1
    expected = "Settings…" if sys.platform == "darwin" else "Preferences..."
    assert seen == [expected]
    assert (installed[0] is not None) == (sys.platform == "darwin")


@pytest.mark.allow_logged_errors  # the failing plot service stop is logged on purpose
def test_appservices_stop_the_plot_service_first(
    qtbot: QtBot,
    app_paths: AppPaths,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """3.11: the plot service stops before the grid and browse services (it cancels its I/O
    jobs and worker scans while the I/O thread and the worker still run); a stop that raises is
    logged and the others still stop; a second shutdown stops nothing again."""
    services = build_services(MemoryBudget(256 * MiB), app_paths, start_worker=False)
    order: list[str] = []
    plot = services.plot
    assert isinstance(plot, PlotService)
    real_plot = plot.shutdown

    def plot_stop() -> None:
        order.append("plot")
        real_plot()
        raise RuntimeError("a broken plot service stop")

    monkeypatch.setattr(plot, "shutdown", plot_stop)
    for name, service in (("grid", services.grid), ("browse", services.browse)):
        real = service.shutdown

        def record(*args: Any, _name: str = name, _real: Any = real) -> Any:
            order.append(_name)
            return _real(*args)

        monkeypatch.setattr(service, "shutdown", record)
    with caplog.at_level(logging.ERROR, logger="tinyh5.ui.main_window"):
        assert services.shutdown(2.0) is True
    assert order == ["plot", "grid", "browse"]
    assert [r.getMessage() for r in caplog.records if r.name == "tinyh5.ui.main_window"] == [
        "stopping the plot service failed"
    ]
    assert services.shutdown(2.0) is True
    assert order == ["plot", "grid", "browse"]
    assert services.stat.closed


def test_shutdown_while_a_plot_cache_request_is_in_flight(
    qtbot: QtBot, app_paths: AppPaths
) -> None:
    """Shutdown while busy: requests of the plot service still queued or running on the I/O
    thread are cancelled; nothing is emitted afterwards and the I/O thread stops in time."""
    services = build_services(MemoryBudget(256 * MiB), app_paths, start_worker=False)
    plot = services.plot
    assert isinstance(plot, PlotService)
    emitted: list[object] = []
    plot.cacheInfo.connect(emitted.append)
    plot.failed.connect(emitted.append)
    for _ in range(3):
        plot.cache_info()
        plot.clear_cache()
    assert services.shutdown(2.0) is True
    tick = QTimer()
    tick.setSingleShot(True)
    with qtbot.waitSignal(tick.timeout, timeout=10_000):  # queued deliveries get their pass
        tick.start(50)
    assert emitted == []


def test_appservices_requires_a_plot_service(qtbot: QtBot, app_paths: AppPaths) -> None:
    """Wave 3b: ``AppServices.plot`` is required (the window plots); ``shutdown`` stops it
    once, first."""
    services = build_services(MemoryBudget(256 * MiB), app_paths, start_worker=False)
    fields = {f.name: getattr(services, f.name) for f in dataclasses.fields(services) if f.init}
    assert isinstance(fields.pop("plot"), PlotService)
    with pytest.raises(TypeError, match="plot"):
        AppServices(**fields)
    assert services.shutdown(2.0) is True


def test_build_services_plots_and_shuts_down_while_a_worker_scan_runs(
    qtbot: QtBot,
    app_paths: AppPaths,
    settings: Settings,
    app_runtime: None,
    fixtures: FixtureStore,
) -> None:
    """Wave-3a cross test (13 L-3): the ``AppServices.plot`` of ``build_services`` with the
    default I/O context (its disk cache under ``paths.cache_dir / "pyramids"``) and the real
    worker at 512 MiB plots ``/series_1e9`` through a ``PlotController`` (flow D: the coarse
    preview, then the worker's scan); ``AppServices.shutdown`` while that scan is outstanding
    (a step job of the client: the scan takes well under a second and may end before its first
    100 ms partial, so the test waits for the submitted job, not for a partial) stops in time,
    emits nothing afterwards, ends the worker process and leaves no lease held."""
    from tinyh5.core.budget import PLOT_BUFFERS, READ_SCRATCH
    from tinyh5.services.plot_types import ColumnRef, PlotUpdate
    from tinyh5.ui.plot.controller import PlotController, PlotSpec

    huge = fixtures.path("huge_sparse", "huge_sparse.h5")
    budget = MemoryBudget(512 * MiB)
    services = build_services(
        budget, app_paths, start_worker=True, check_payloads=True, settings=settings
    )
    plot = services.plot
    holder = QObject()  # the controller's parent (rule 25)
    controller = PlotController(plot, services.browse, budget, settings, parent=holder)
    updates: list[PlotUpdate] = []
    after: list[object] = []
    stopped = False

    def on_update(update: PlotUpdate) -> None:
        (after if stopped else updates).append(update)

    plot.updated.connect(on_update)
    plot.failed.connect(lambda f: after.append(f) if stopped else None)
    try:
        controller.set_plot_size(1200, 800)
        controller.set_grid(PixelGrid(58.0, 1141.0))
        file_id = services.browse.open_file(str(huge))
        qtbot.waitUntil(lambda: services.browse.file_info(file_id) is not None, timeout=30_000)
        # the worker answered its readiness PING (before it, an open is flow E: no scan)
        worker = services.worker
        assert isinstance(worker, WorkerClient)
        qtbot.waitUntil(lambda: bool(worker.available) and worker.pid is not None, timeout=30_000)
        root = app_paths.cache_dir / CACHE_SUBDIR
        assert _context_facts(qtbot, services)["cache_root"] == root  # the default context
        opens: list[Any] = []
        plot.opened.connect(opens.append)
        controller.open(
            file_id,
            "/series_1e9",
            PlotSpec((ColumnRef("/series_1e9"),), None, "line", True, Selector.VALUE),
        )
        # the worker's scan is submitted (an outstanding step job of the client): it runs
        qtbot.waitUntil(lambda: bool(worker._steps), timeout=30_000)
        assert [o.flow for o in opens] == ["worker_scan"]
        assert controller.phase in ("coarse", "scanning")
        assert not any(u.result is not None for u in updates), "the scan ended before shutdown"
        pid = worker.pid
        assert pid is not None
        assert all(u.partial.pid == pid for u in updates if u.partial is not None)
        assert budget.used(PLOT_BUFFERS) > 0
        assert worker._steps, "the scan ended before shutdown"
        stopped = True
        assert services.shutdown(5.0) is True
    finally:
        stopped = True
        services.shutdown(5.0)
    tick = QTimer()
    tick.setSingleShot(True)
    with qtbot.waitSignal(tick.timeout, timeout=10_000):  # queued deliveries get their pass
        tick.start(100)
    assert after == []  # nothing emitted after the shutdown
    qtbot.waitUntil(lambda: not _alive(pid), timeout=10_000)
    controller.close()
    assert budget.used(PLOT_BUFFERS) == 0, budget.snapshot()
    assert budget.used(READ_SCRATCH) == 0, budget.snapshot()
    holder.deleteLater()


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:  # a zombie child of this process: reap it
        done, _status = os.waitpid(pid, os.WNOHANG)
    except ChildProcessError:
        return False
    return done == 0


# ---------------------------------------------------------------------------------------------
# Milestone 5a: the image, statistics and export services (4.5 #6, 3.9)
# ---------------------------------------------------------------------------------------------
def test_build_services_builds_the_m5a_services_and_stops_them_first(
    qtbot: QtBot, app_paths: AppPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    """4.5 #6, 3.9: ``AppServices`` holds ``ImageService``, ``StatsService`` and
    ``ExportService`` built on the same I/O service, worker, browse service, task registry,
    budget and settings; ``shutdown`` stops them first, in that order, then M4's order."""
    from tinyh5.services.export_service import ExportService
    from tinyh5.services.image_service import ImageService
    from tinyh5.services.stats_service import StatsService

    services = build_services(MemoryBudget(256 * MiB), app_paths, start_worker=False)
    assert isinstance(services.image, ImageService)
    assert isinstance(services.stats, StatsService)
    assert isinstance(services.export, ExportService)
    assert services.export.worker_available() == bool(services.worker.available)
    order: list[str] = []
    for name in ("image", "stats", "export", "plot", "grid", "browse"):
        service = getattr(services, name)
        real = service.shutdown

        def record(*args: Any, _name: str = name, _real: Any = real) -> Any:
            order.append(_name)
            return _real(*args)

        monkeypatch.setattr(service, "shutdown", record)
    assert services.shutdown(2.0) is True
    assert order == ["image", "stats", "export", "plot", "grid", "browse"]
    assert services.shutdown(2.0) is True  # idempotent
    assert order == ["image", "stats", "export", "plot", "grid", "browse"]


@pytest.mark.allow_logged_errors  # the failing image service stop is logged on purpose
def test_a_failing_m5a_service_stop_is_logged_and_the_others_stop(
    qtbot: QtBot,
    app_paths: AppPaths,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    services = build_services(MemoryBudget(256 * MiB), app_paths, start_worker=False)
    real = services.image.shutdown

    def broken() -> None:
        real()
        raise RuntimeError("a broken image service stop")

    monkeypatch.setattr(services.image, "shutdown", broken)
    with caplog.at_level(logging.ERROR, logger="tinyh5.ui.main_window"):
        assert services.shutdown(2.0) is True
    assert [r.getMessage() for r in caplog.records if r.name == "tinyh5.ui.main_window"] == [
        "stopping the image service failed"
    ]
    assert services.stat.closed


def test_shutdown_while_an_export_and_an_overview_run(  # noqa: PLR0917  (fixtures)
    qtbot: QtBot,
    app_paths: AppPaths,
    settings: Settings,
    app_runtime: None,
    fixtures: FixtureStore,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    record_property: Callable[[str, object], None],
) -> None:
    """3.9: quitting while a CSV export of big_table and the ``/sparse`` overview build run in
    the worker (both slowed by the child hook so they are mid-way): ``AppServices.shutdown``
    cancels them without asking, ends their tasks, emits nothing afterwards, ends the worker
    process and leaves no part file and no target; every lease is back."""
    from tests.fakes.export import export_spec
    from tests.services import child_slow
    from tests.services.test_image_service import shape_of
    from tinyh5.core.budget import PLOT_BUFFERS, READ_SCRATCH
    from tinyh5.services.image_types import IMAGE_VIEW, ImageRequest

    monkeypatch.setenv("TINYH5_CHILD_HOOK", child_slow.HOOK)
    monkeypatch.setenv(child_slow.STEP_MS_ENV, "150")
    monkeypatch.setenv(child_slow.EXPORT_STEP_MS_ENV, "40")
    big = fixtures.path("big_table", "big_table.h5")
    huge = fixtures.path("huge_sparse", "huge_sparse.h5")
    budget = MemoryBudget(512 * MiB)
    services = build_services(
        budget,
        app_paths,
        start_worker=True,
        check_payloads=True,
        settings=settings,
        io_context=lambda b, stat: IoContext(b, stat_probe=stat),
    )
    after: list[object] = []
    stopped = False

    def late(value: object) -> None:
        if stopped:
            after.append(value)

    for signal in (
        services.export.finished,
        services.export.failed,
        services.export.progress,
        services.image.updated,
        services.image.failed,
        services.image.opened,
    ):
        signal.connect(late)
    out = tmp_path / "out"
    out.mkdir()
    target = out / "table.csv"
    pid: int | None = None
    try:
        worker = services.worker
        assert isinstance(worker, WorkerClient)
        qtbot.waitUntil(lambda: bool(worker.available) and worker.pid is not None, timeout=30_000)
        pid = worker.pid
        assert pid is not None
        big_id = services.browse.open_file(str(big))
        huge_id = services.browse.open_file(str(huge))
        qtbot.waitUntil(
            lambda: all(services.browse.file_info(f) is not None for f in (big_id, huge_id)),
            timeout=30_000,
        )
        spec = export_spec(big, "/table", target, open_paths=(str(big), str(huge)))
        services.export.start(big_id, spec, label="Exporting 'table' to CSV")
        shape, zero = shape_of(huge, "/sparse")
        gen = services.image.bump(IMAGE_VIEW)
        opened: list[Any] = []
        services.image.opened.connect(opened.append)
        services.image.open(
            ImageRequest(IMAGE_VIEW, gen, huge_id, "/sparse", shape, zero, Selector.ABS, 1 << 21)
        )
        qtbot.waitUntil(lambda: bool(opened), timeout=30_000)
        assert opened[0].flow == "worker_build"
        qtbot.waitUntil(lambda: os.path.exists(spec.part_path), timeout=30_000)
        qtbot.waitUntil(lambda: len(worker._steps) >= 2, timeout=30_000)  # both step jobs run
        assert len(services.tasks) == 2
        assert services.export.running() == (spec.export_id,)
        stopped = True
        t0 = time.perf_counter()
        assert services.shutdown(5.0) is True
        shutdown_ms = (time.perf_counter() - t0) * 1e3
    finally:
        stopped = True
        services.shutdown(5.0)
    tick = QTimer()
    tick.setSingleShot(True)
    with qtbot.waitSignal(tick.timeout, timeout=10_000):  # queued deliveries get their pass
        tick.start(100)
    assert after == []
    assert len(services.tasks) == 0
    qtbot.waitUntil(lambda: not _alive(pid), timeout=10_000)
    qtbot.waitUntil(lambda: not os.path.exists(spec.part_path), timeout=10_000)
    assert sorted(p.name for p in out.iterdir()) == []
    assert budget.used(PLOT_BUFFERS) == 0, budget.snapshot()
    assert budget.used(READ_SCRATCH) == 0, budget.snapshot()
    record_property("m5a_shutdown_ms", round(shutdown_ms, 1))


# ---------------------------------------------------------------------------------------------
# Milestone 5b (8.2 "additions to test_app_main.py", W3-A)
# ---------------------------------------------------------------------------------------------
def test_a_stored_cache_folder_starts_the_context_without_one(
    qtbot: QtBot, app_paths: AppPaths, tmp_path: Path
) -> None:
    """3.5.3: with a stored ``cache/dir`` the default I/O context opens no cache folder until
    the window's start-time check answers (``AppServices.cache_check`` names the folder), the
    plot and statistics services start without a root (a later move from it clears nothing);
    a custom context factory never checks one."""
    settings = Settings(app_paths.settings_file)
    folder = tmp_path / "stored"
    settings.set_cache_dir(str(folder))
    services = build_services(
        MemoryBudget(256 * MiB), app_paths, start_worker=False, settings=settings
    )
    try:
        assert services.cache_check == str(folder)
        facts = _context_facts(qtbot, services)
        assert facts["root"] is None
        assert facts["cache_root"] is None
        assert not folder.exists()  # nothing is created before the check
        services.plot.set_cache_root(app_paths.cache_dir / CACHE_SUBDIR)
        services.stats.set_cache_root(app_paths.cache_dir / CACHE_SUBDIR)
        assert services.plot.former_roots() == ()
        assert services.stats.former_roots() == ()
        assert _context_facts(qtbot, services)["root"] == app_paths.cache_dir / CACHE_SUBDIR
    finally:
        assert services.shutdown(2.0) is True
    custom = build_services(
        MemoryBudget(256 * MiB),
        app_paths,
        start_worker=False,
        settings=settings,
        io_context=lambda budget, stat: IoContext(budget, stat_probe=stat),
    )
    try:
        assert custom.cache_check is None
    finally:
        assert custom.shutdown(2.0) is True


def test_shutdown_stops_the_search_service_first(
    qtbot: QtBot, app_paths: AppPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    """3.9: ``AppServices.shutdown`` stops the search service before every other service; a
    search service that fails to stop is logged and the others still stop."""
    services = build_services(MemoryBudget(256 * MiB), app_paths, start_worker=False)
    order: list[str] = []
    for name, service in (
        ("search", services.search),
        ("image", services.image),
        ("plot", services.plot),
        ("grid", services.grid),
    ):
        real = service.shutdown

        def record(*args: Any, _name: str = name, _real: Any = real) -> Any:
            order.append(_name)
            return _real(*args)

        monkeypatch.setattr(service, "shutdown", record)
    assert services.shutdown(2.0) is True
    assert order == ["search", "image", "plot", "grid"]
    assert services.search.current() is None


def test_the_stored_budget_and_cache_folder_are_used_at_start(
    tmp_path: Path, ci_fixture_path: Callable[[str], Path]
) -> None:
    """3.5.2, 3.5.3 (``app._run``): the stored memory budget is the ``MemoryBudget``'s total and
    a stored cache folder that passes its start-time check holds the cache; the session ends
    cleanly."""
    root = tmp_path / "app"
    paths = AppPaths(root / "config", root / "log", root / "cache")
    paths.config_dir.mkdir(parents=True)
    folder = tmp_path / "my cache"
    folder.mkdir()
    stored = Settings(paths.settings_file)
    stored.set_budget_bytes(384 * MiB)
    stored.set_cache_dir(str(folder))
    stored.sync()
    zoo = ci_fixture_path("zoo.h5")
    env = app_env(tmp_path, **{QUIT_AFTER_ENV: str(QUIT_AFTER_MS)})
    done = run([sys.executable, "-m", "tinyh5", str(zoo), "/dtypes"], env)
    _check_session(done, tmp_path, zoo, "/dtypes")
    log_text = paths.log_file.read_text(encoding="utf-8")
    assert f"memory budget: {384 * MiB:,} bytes (stored in Settings)" in log_text, log_text
    used = os.path.realpath(folder)
    assert f"plot cache: the stored folder {used} is used" in log_text, log_text
    assert Settings(paths.settings_file).cache_dir() == str(folder)
