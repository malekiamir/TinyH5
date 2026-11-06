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
index handed to the window's menus."""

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

import tinyh5.app as app_module
from tests.conftest import (
    CHILD_HOOK,
    CHILD_HOOK_ENV,
    MALLOC_USAGE,
    REEXEC_GUARD_ENV,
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
from tinyh5.core.util import KiB, MiB
from tinyh5.services import runtime
from tinyh5.services.browse import BrowseService
from tinyh5.services.budget_bridge import BudgetBridge
from tinyh5.services.cells import NumberFormat
from tinyh5.services.grid_service import GridService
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
