"""Application entry point and composition root (contract 4.18).

``main()`` parses the command line before Qt is imported (``--version`` and ``--help`` return in
about 28 ms [S16b]), sets up logging, applies the allocator policy, sets up the fault log, then
starts Qt, the crash hooks, the theme, the services and the main window, runs the event loop and
shuts down in order.

Allocator policy (Milestone 3 contract 3.7, :func:`apply_allocator_policy`). On macOS every
decode of a gzip chunk otherwise leaves about its decoded size in the process footprint, and
libmalloc reads ``MallocLargeCache`` only when a process starts [RD8]: so the UI process, when
the variable is not ``"0"`` (and not under ``TINYH5_NO_REEXEC``, not started by LaunchServices
without the bundle's ``LSEnvironment``, frozen or with a known command line:
``runtime.needs_reexec``, Milestone 6 3.4), logs it, sets the variable and re-executes itself
with ``os.execv(sys.executable, runtime.reexec_argv())`` before Qt, NumPy or h5py is imported
(launch to ``main`` 39.6 ms instead of 20.0 ms [L1]); every plain argument stays on the new
command line, so ``qt_argv`` still lets Qt drop Cocoa's launch echoes. The new image also gets
``TINYH5_REEXECED=1`` and, in a frozen app, ``PYINSTALLER_RESET_ENVIRONMENT=1`` (PyInstaller's
way for an app that restarts itself to start as a new top-level instance [PY5]), which ``main``
removes again at once so the worker and the resource tracker start as ordinary sub-processes. A
failing ``execv`` is logged once, the environment is restored and the app runs without the
policy. A LaunchServices launch without ``LSEnvironment`` is not re-executed (an ``execv`` could
lose its pending open-document event); the log says so. On Linux
``runtime.apply_malloc_policy()`` sets the glibc equivalent in this process (no re-exec).

Frozen apps (Milestone 6 3.2, 3.12): right after the ``QApplication`` exists, and so after Qt
has computed its library paths, ``runtime.forget_bundle_qt_environ()`` removes the bundle's
``QT_PLUGIN_PATH`` from the process environment, so no program started later inherits it.

Nothing here imports Qt at module level: the background worker is started with ``spawn``, and
the child re-imports the main module (``__mp_main__``). The ``tinyh5`` console script imports
this module at its top, so a module-level Qt import would load PySide6 into every worker child.

Shutdown (``aboutToQuit``): the window saves its layout and releases what it holds, then
:meth:`~tinyh5.ui.main_window.AppServices.shutdown` stops the search service (Milestone 5b: a
running whole-file search is cancelled), the image, statistics and export services (Milestone
5a: running exports are cancelled without asking, their part files deleted by the worker), the
plot service, the grid service, the browse service (its I/O thread closes every HDF5 handle),
the worker process and the stat probe.

Settings at start (Milestone 5b 3.5.2, 3.5.3): the memory budget's total is
``Settings.budget_bytes()`` (0: automatic, ``budget.default_total()``); a stored cache folder
(``Settings.cache_dir()``) is used only once the window's start-time check on the I/O thread
accepts it (until then the I/O context opens no cache folder), the default folder
``AppPaths.cache_dir`` otherwise. If the I/O thread does not end
within 1 s (a long HDF5 call holds h5py's lock), interpreter finalization would hang on that
lock [Q10b], so the settings are written, logging is flushed and the process ends with
``os._exit``.

Milestone 6 (contract 4.3, 4.4, 3.8): ``main`` hands ``--install-desktop-integration`` and
``--remove-desktop-integration`` to ``services.desktop_integration.run_cli`` before logging and
Qt start (Linux AppImage, 6.4). ``--self-test`` runs offscreen unless ``QT_QPA_PLATFORM`` names
a platform, in a fresh temporary app folder unless ``TINYH5_APP_DIR`` is set (named in
``TINYH5_SELFTEST_TMP`` too, so both survive the macOS re-exec; the image that finishes removes
the folder after logging has shut down), and calls ``tinyh5.selftest.run`` instead of the event
loop of ``_run``. :func:`build_app` builds the application, the services, the theme, the
settings and the window for both, so the self-test cannot drift from the real start-up; it gives
the application TinyH5's icon (``ui.theme.app_icon``) and the desktop file name
``org.tinyh5.TinyH5`` (Wayland and X11 desktops match windows to the desktop entry by it) before
the window exists.

``TINYH5_TEST_QUIT_AFTER_MS`` (tests only): quit that many milliseconds after the first file
opened or failed to open (after start-up when the command line names no file).
``TINYH5_TEST_EXPECT_FILES=1`` (tests only, with it): wait for the first file even when the
command line names none: macOS delivers a LaunchServices document as a ``QFileOpenEvent`` some
time after start-up (contract 3.8).
"""

from __future__ import annotations

import faulthandler
import functools
import logging
import logging.handlers
import os
import shutil
import sys
import tempfile
import threading
import time
from collections.abc import Callable, MutableMapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import FrameType
from typing import IO, TYPE_CHECKING, Any, Final

import tinyh5
from tinyh5.services import runtime
from tinyh5.services.cli import CliArgs, parse_cli
from tinyh5.services.paths import APP_DIR_ENV, AppPaths
from tinyh5.services.runtime import enable_fault_log, rotate_fault_log

if TYPE_CHECKING:
    from PySide6.QtCore import QTranslator
    from PySide6.QtWidgets import QApplication

    from tinyh5.core.budget import MemoryBudget
    from tinyh5.services.io_context import IoContext
    from tinyh5.services.page_cost import PageRouter
    from tinyh5.services.settings import Settings
    from tinyh5.services.statprobe import StatProbe
    from tinyh5.ui.crash import CrashHandler
    from tinyh5.ui.main_window import AppServices, MainWindow
    from tinyh5.ui.open_flows import AppEventFilter

__all__ = [
    "EXPECT_FILES_ENV",
    "LOG_BACKUPS",
    "LOG_MAX_BYTES",
    "QUIT_AFTER_ENV",
    "SELFTEST_TMP_ENV",
    "SELFTEST_TMP_PREFIX",
    "AppParts",
    "apply_allocator_policy",
    "build_app",
    "build_services",
    "hand_grid_settings",
    "main",
    "qt_argv",
    "setup_logging",
    "shutdown_app",
]

log = logging.getLogger("tinyh5.app")

#: The rotating log: 1 MB per file, three old files kept (contract 4.18).
LOG_MAX_BYTES: Final = 1_000_000
LOG_BACKUPS: Final = 3
#: Test hook: quit this many ms after the first file opened (or failed to open).
QUIT_AFTER_ENV: Final = "TINYH5_TEST_QUIT_AFTER_MS"
#: Test hook (with :data:`QUIT_AFTER_ENV`): ``"1"`` waits for the first file from any source
#: even when the command line names none (a LaunchServices document, contract 3.8).
EXPECT_FILES_ENV: Final = "TINYH5_TEST_EXPECT_FILES"
#: The self-test's temporary app folder (contract 4.3): named here as well as in
#: ``TINYH5_APP_DIR``, so the image that finishes (after a macOS re-exec too) removes it.
SELFTEST_TMP_ENV: Final = "TINYH5_SELFTEST_TMP"
#: The name prefix of that folder (``tempfile.mkdtemp``'s ``prefix``).
SELFTEST_TMP_PREFIX: Final = "tinyh5-selftest-"
#: A removal of that folder that fails is tried once more after this many seconds (an open
#: file blocks it on Windows for a moment after its handle closed).
_SELFTEST_TMP_RETRY_S: Final = 0.5
#: ``QT_QPA_PLATFORM`` of a self-test that names no platform.
_SELFTEST_PLATFORM: Final = "offscreen"
#: The quit hook never waits longer than this for the first file (ms).
_QUIT_HOOK_CAP_MS: Final = 60_000
_HANDLER_MARK: Final = "_tinyh5_app_handler"
_LOG_FORMAT: Final = "%(asctime)s %(levelname)s %(name)s [%(threadName)s]: %(message)s"


# ---------------------------------------------------------------------------------------------
# logging and diagnostics (no Qt)
# ---------------------------------------------------------------------------------------------
def setup_logging(paths: AppPaths) -> None:
    """``tinyh5`` loggers: INFO and above to ``tinyh5.log`` (1 MB x 3, rotating), WARNING and
    above to stderr when there is one. Calling it again replaces the handlers it added."""
    logger = logging.getLogger("tinyh5")
    for handler in list(logger.handlers):
        if getattr(handler, _HANDLER_MARK, False):
            logger.removeHandler(handler)
            handler.close()
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter(_LOG_FORMAT)
    try:
        paths.log_dir.mkdir(parents=True, exist_ok=True)
        file_handler = logging.handlers.RotatingFileHandler(
            paths.log_file, maxBytes=LOG_MAX_BYTES, backupCount=LOG_BACKUPS, encoding="utf-8"
        )
    except OSError as exc:
        file_handler = None
        if sys.stderr is not None:
            sys.stderr.write(f"TinyH5: cannot write the log file {paths.log_file}: {exc}\n")
    if file_handler is not None:
        file_handler.setLevel(logging.INFO)
        file_handler.setFormatter(formatter)
        setattr(file_handler, _HANDLER_MARK, True)
        logger.addHandler(file_handler)
    if sys.stderr is not None:
        stream = logging.StreamHandler(sys.stderr)
        stream.setLevel(logging.WARNING)
        stream.setFormatter(formatter)
        setattr(stream, _HANDLER_MARK, True)
        logger.addHandler(stream)


class _ThreadLogger:
    """Logs "thread name -> ident" once for every thread started through ``threading``, so a
    faulthandler dump (which names threads by ident only) can be read [S9].

    ``threading.setprofile`` installs a profile function in each new thread before its
    ``run()``; the function logs on the thread's first event and removes itself, so the
    thread runs without profiling afterwards."""

    def __init__(self) -> None:
        self._installed = False

    def install(self) -> None:
        for thread in threading.enumerate():
            self._log(thread)
        threading.setprofile(self._hook)
        self._installed = True

    def uninstall(self) -> None:
        if self._installed:
            threading.setprofile(None)  # None removes the hook
            self._installed = False

    def _hook(self, _frame: FrameType, _event: str, _arg: Any) -> None:
        sys.setprofile(None)
        try:
            self._log(threading.current_thread())
        except Exception:  # never let diagnostics break a thread
            return

    @staticmethod
    def _log(thread: threading.Thread) -> None:
        log.info(
            "thread %s -> ident %#x native %s", thread.name, thread.ident or 0, thread.native_id
        )


# ---------------------------------------------------------------------------------------------
# allocator policy (no Qt; M3 contract 3.7)
# ---------------------------------------------------------------------------------------------
def _flush_output() -> None:
    """Flush the log handlers and the standard streams (``execv`` keeps no Python buffer)."""
    for handler in logging.getLogger("tinyh5").handlers:
        try:
            handler.flush()
        except (OSError, ValueError):  # a closed stream: nothing left to keep
            continue
    for stream in (sys.stdout, sys.stderr):
        if stream is not None:
            try:
                stream.flush()
            except (OSError, ValueError):
                continue


def apply_allocator_policy(platform: str = sys.platform) -> bool:
    """Give this process the allocator policy of contract 3.7 before Qt, NumPy or h5py is
    imported; True when it holds afterwards.

    macOS: when ``runtime.needs_reexec()`` the process logs it, sets ``MallocLargeCache=0``,
    ``TINYH5_REEXECED=1`` and, frozen, ``PYINSTALLER_RESET_ENVIRONMENT=1``, and re-executes itself
    (``os.execv`` does not return); an ``OSError`` from ``execv`` restores the environment, is
    logged once and the app continues without the policy (False). Otherwise True when the
    variable is ``"0"`` (a LaunchServices launch without ``LSEnvironment`` logs why it runs
    without it). Linux: ``runtime.apply_malloc_policy()`` (glibc ``mallopt``, in-process).
    Elsewhere False, doing nothing. Main thread, once, after logging is set up."""
    if platform.startswith("linux"):
        applied = runtime.apply_malloc_policy(platform)
        log.info("allocator policy: glibc mallopt %s", "applied" if applied else "not applied")
        return applied
    if platform != "darwin":
        return False
    name = runtime.MALLOC_LARGE_CACHE_ENV
    if not runtime.needs_reexec(platform=platform):
        value = os.environ.get(name)
        shown = "unset" if value is None else value
        if (
            value != "0"
            and runtime.REEXEC_GUARD_ENV not in os.environ
            and runtime.started_by_launchservices()
        ):
            log.info(
                "allocator policy: %s=%s; started by LaunchServices without LSEnvironment, "
                "not re-executing",
                name,
                shown,
            )
        else:
            log.info("allocator policy: %s=%s", name, shown)
        return value == "0"
    env = runtime.malloc_env(platform)
    env[runtime.REEXEC_MARK_ENV] = "1"  # the new image knows it is one (M6 3.4)
    if runtime.is_frozen():  # start the bundle again as a new top-level instance [PY5]
        env[runtime.PYI_RESET_ENV] = "1"
    saved = {key: os.environ.get(key) for key in env}
    argv = runtime.reexec_argv()
    log.info("re-executing the app with %s=0 for the macOS allocator policy", name)
    _flush_output()
    os.environ.update(env)
    try:
        os.execv(sys.executable, argv)  # noqa: S606  (this interpreter, its own command line)
    except OSError:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        log.warning(
            "could not re-execute the app with %s=0; running without the allocator policy",
            name,
            exc_info=True,
        )
        return False


# ---------------------------------------------------------------------------------------------
# services (Qt)
# ---------------------------------------------------------------------------------------------
def build_services(
    budget: MemoryBudget,
    paths: AppPaths,
    *,
    start_worker: bool = True,
    recent: Sequence[str] = (),
    check_payloads: bool = False,
    io_context: Callable[[MemoryBudget, StatProbe], IoContext] | None = None,
    router: PageRouter | None = None,
    settings: Settings | None = None,
) -> AppServices:
    """Every service of the window, built on the UI thread: the stat probe, the I/O service
    (thread mode; its ``IoContext`` is created on the I/O thread), the worker client, the
    task registry, the browse service, the data grid's service (M3 4.3), the plot service
    (M4 4.3), the image, statistics and export services (M5a 4.3, 4.5 #6), the whole-file
    search service (Milestone 5b 4.3.1, 4.5 #6), the budget bridge, the recent list and the
    sample file.

    ``settings``: the plot, image and statistics services' settings (``app.main`` passes its
    own instance); ``None`` reads ``Settings(paths.settings_file)``. The default I/O context
    owns the plot's disk cache in ``paths.cache_dir / "pyramids"`` with the cap
    ``Settings.cache_cap_bytes()`` (M4 3.9, 4.5.5); its first use in the session removes
    temporary cache files older than an hour (``IoContext.plot_cache``). A custom
    ``io_context`` factory passes no cache folder: no disk cache (13 L-4: tests never write
    under the user's cache folder). The plot and statistics services are told the root the
    context starts with (Milestone 5b 3.5.3: the root a cache move leaves and clears).

    Milestone 5b (3.5.3): with the default context and a stored cache folder
    (``Settings.cache_dir()`` not ``""``), the context starts with no cache folder and
    ``AppServices.cache_check`` names the stored folder: the window checks it on the I/O
    thread before it opens any file and moves the caches there (or to the default folder,
    with a notice, when the check fails).

    ``start_worker``: start the worker process on the next event-loop pass
    (``QTimer.singleShot(0, ...)``), i.e. once the window is shown; the spawn itself runs on the
    worker's writer thread [G14]. Without it, requests to the worker queue until
    ``services.worker.start()``.

    Tests and measurements only: ``io_context(budget, stat_probe)`` builds the I/O thread's
    context (e.g. a small ``mdc_ceiling``), ``router`` is the browse service's ``PageRouter``
    (e.g. ``max_hold_ms=0``)."""
    from PySide6.QtCore import QTimer  # noqa: PLC0415  (no Qt at module level, see module doc)

    from tinyh5.services.browse import BrowseService  # noqa: PLC0415
    from tinyh5.services.budget_bridge import BudgetBridge  # noqa: PLC0415
    from tinyh5.services.export_service import ExportService  # noqa: PLC0415
    from tinyh5.services.grid_service import GridService  # noqa: PLC0415
    from tinyh5.services.image_service import ImageService  # noqa: PLC0415
    from tinyh5.services.io_service import IoService  # noqa: PLC0415
    from tinyh5.services.plot_cache import CACHE_SUBDIR  # noqa: PLC0415
    from tinyh5.services.plot_service import PlotService  # noqa: PLC0415
    from tinyh5.services.recent import RecentFiles  # noqa: PLC0415
    from tinyh5.services.sample import SampleFile  # noqa: PLC0415
    from tinyh5.services.search_service import SearchService  # noqa: PLC0415
    from tinyh5.services.settings import Settings  # noqa: PLC0415
    from tinyh5.services.statprobe import StatProbe  # noqa: PLC0415
    from tinyh5.services.stats_service import StatsService  # noqa: PLC0415
    from tinyh5.services.tasks import TaskRegistry  # noqa: PLC0415
    from tinyh5.services.worker_client import WorkerClient  # noqa: PLC0415
    from tinyh5.ui.main_window import AppServices  # noqa: PLC0415

    if settings is None:
        settings = Settings(paths.settings_file)
    stat = StatProbe()
    make_context = io_context
    start_root: Path | None = None  # the context's cache root (a custom factory has none)
    #: a stored cache folder the window checks before it is used (5b 3.5.3)
    cache_check: str | None = None
    if make_context is None:
        cache_cap = settings.cache_cap_bytes()
        stored = settings.cache_dir()
        if stored:
            cache_check = stored
            log.info(
                "plot cache: the stored folder %s is checked first, cap %s bytes",
                stored,
                f"{cache_cap:,}",
            )
        else:
            start_root = paths.cache_dir / CACHE_SUBDIR
            log.info("plot cache: %s, cap %s bytes", start_root, f"{cache_cap:,}")
        make_context = functools.partial(_default_io_context, cache_root=start_root, cap=cache_cap)
    io = IoService(lambda: make_context(budget, stat), mode="thread", check_payloads=check_payloads)
    worker = WorkerClient(budget)
    tasks = TaskRegistry()
    browse = BrowseService(io, worker, tasks, budget, stat, router)
    grid = GridService(io, worker, browse, tasks, budget)
    plot = PlotService(io, worker, browse, tasks, budget, settings, cache_root=start_root)
    # Milestone 5a (4.5 #6): stopped before the plot service, in this order (3.9)
    image = ImageService(io, worker, browse, tasks, budget, settings)
    stats = StatsService(io, worker, browse, tasks, budget, settings, cache_root=start_root)
    export = ExportService(worker, io, browse, tasks)
    # Milestone 5b (4.5 #6): stopped first of all by AppServices.shutdown (3.9)
    search = SearchService(worker, browse, tasks)
    bridge = BudgetBridge(budget)
    sample = SampleFile()
    services = AppServices(
        budget=budget,
        io=io,
        worker=worker,
        browse=browse,
        tasks=tasks,
        bridge=bridge,
        recent=RecentFiles(recent),
        stat=stat,
        sample=sample,
        paths=paths,
        grid=grid,
        plot=plot,
        image=image,
        stats=stats,
        export=export,
        search=search,
        cache_check=cache_check,
    )
    if start_worker:
        QTimer.singleShot(0, worker.start)
    return services


def _default_io_context(
    budget: MemoryBudget, stat: StatProbe, *, cache_root: Path | None, cap: int
) -> IoContext:
    """The app's I/O context with the plot's disk cache in ``cache_root`` and its cap (M4 3.9;
    ``None``: no cache folder until the window's start-time check moves it, 5b 3.5.3). Runs on
    the I/O thread (``IoService``'s factory), which owns the context's cache."""
    from tinyh5.services.io_context import IoContext  # noqa: PLC0415

    ctx = IoContext(budget, stat_probe=stat, cache_root=cache_root)
    ctx.set_plot_cache_cap(cap)
    return ctx


# ---------------------------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------------------------
def main(argv: Sequence[str] | None = None) -> int:
    """Run TinyH5; returns the process exit code. ``argv`` excludes the program name
    (default ``sys.argv[1:]``).

    Order (contract 4.3): parse; ``--help``/``--version`` return; the desktop integration
    returns its exit code before logging and Qt; ``--self-test`` prepares its environment
    (:func:`_prepare_self_test`); then logging, the allocator policy (the macOS re-exec happens
    there), the fault log, and :func:`tinyh5.selftest.run` or :func:`_run`. A self-test's
    temporary app folder is removed last, after logging has shut down and the fault log is
    closed (:func:`_remove_selftest_tmp`)."""
    # M6 3.4: after a frozen re-exec the bootloader may leave this variable; the worker and the
    # resource tracker must start as ordinary PyInstaller sub-processes of this image.
    os.environ.pop(runtime.PYI_RESET_ENV, None)
    args = parse_cli(sys.argv[1:] if argv is None else list(argv))
    if args.exit_code is not None:
        return args.exit_code
    if args.desktop_integration is not None:
        from tinyh5.services import desktop_integration  # noqa: PLC0415  (Qt-free, Linux only)

        return desktop_integration.run_cli(args.desktop_integration)
    if args.self_test:
        _prepare_self_test()
    try:
        return _main(args)
    finally:
        if args.self_test:
            _remove_selftest_tmp()


def _main(args: CliArgs) -> int:
    """Logging, the allocator policy, the fault log, then the self-test or the app."""
    paths = AppPaths.default()
    setup_logging(paths)
    apply_allocator_policy()  # on macOS this may re-execute the process (it then never returns)
    rotated = rotate_fault_log(paths)
    fault_file = enable_fault_log(paths)
    threads = _ThreadLogger()
    threads.install()
    log.info(
        "TinyH5 %s starting; command line opens %s",
        tinyh5.__version__,
        "; ".join(f"{r.path} {r.object_path or ''}".rstrip() for r in args.requests) or "nothing",
    )
    if rotated is not None:
        log.warning("the previous session ended abnormally; its fault log is %s", rotated)
    try:
        if args.self_test:
            from tinyh5.selftest import run as run_self_test  # noqa: PLC0415  (--self-test)

            return run_self_test(args, paths)
        return _run(args, paths)
    finally:
        threads.uninstall()
        _close_fault_log(fault_file)
        logging.shutdown()


def _prepare_self_test(environ: MutableMapping[str, str] = os.environ) -> None:
    """``--self-test`` (contract 4.3): offscreen unless ``QT_QPA_PLATFORM`` names a platform
    (CI's native runs set ``cocoa``, ``windows`` or ``xcb``), and, when ``TINYH5_APP_DIR`` is
    unset, a fresh ``tinyh5-selftest-*`` folder in the temporary folder as the app folder, named
    in ``TINYH5_SELFTEST_TMP`` too: the self-test never touches the user's settings, recent
    files or caches, and the macOS re-exec keeps both variables."""
    if not environ.get("QT_QPA_PLATFORM"):
        environ["QT_QPA_PLATFORM"] = _SELFTEST_PLATFORM
    if environ.get(APP_DIR_ENV, "").strip():
        return
    folder = tempfile.mkdtemp(prefix=SELFTEST_TMP_PREFIX)
    environ[APP_DIR_ENV] = folder
    environ[SELFTEST_TMP_ENV] = folder


def _same_path(a: Path, b: Path) -> bool:
    try:
        return a.resolve() == b.resolve()
    except (OSError, RuntimeError):
        return False


def _remove_selftest_tmp(
    environ: MutableMapping[str, str] = os.environ,
    *,
    rmtree: Callable[[Path], object] = shutil.rmtree,
    sleep: Callable[[float], object] = time.sleep,
) -> bool:
    """Remove the self-test's temporary app folder (``TINYH5_SELFTEST_TMP``) when its name
    starts with ``tinyh5-selftest-``, it lies directly in ``tempfile.gettempdir()`` and it is
    ``TINYH5_APP_DIR``; otherwise, or when it is gone, nothing. A failed removal is tried once
    more after 0.5 s and then left to the system's cleanup of its temporary folder. Runs after
    ``logging.shutdown()`` and logs nothing; TinyH5's own log handlers are detached first, so
    none reopens a file in the folder. True when the folder was removed. ``rmtree`` and
    ``sleep`` are for tests."""
    named = environ.get(SELFTEST_TMP_ENV, "")
    if not named:
        return False
    folder = Path(named)
    app_dir = environ.get(APP_DIR_ENV, "").strip()
    if (
        not folder.name.startswith(SELFTEST_TMP_PREFIX)
        or not app_dir
        or not _same_path(folder.parent, Path(tempfile.gettempdir()))
        or not _same_path(folder, Path(app_dir).expanduser().absolute())
        or not folder.is_dir()
    ):
        return False
    _detach_log_handlers()
    for attempt in range(2):
        try:
            rmtree(folder)
        except FileNotFoundError:
            return True
        except OSError:
            if attempt == 0:
                sleep(_SELFTEST_TMP_RETRY_S)
            continue
        return True
    return False


def _detach_log_handlers() -> None:
    """Remove (and close) the handlers :func:`setup_logging` added to the ``tinyh5`` logger."""
    logger = logging.getLogger("tinyh5")
    for handler in list(logger.handlers):
        if getattr(handler, _HANDLER_MARK, False):
            logger.removeHandler(handler)
            handler.close()


def _close_fault_log(handle: IO[str] | None) -> None:
    if handle is None:
        return
    try:
        faulthandler.disable()
    finally:
        handle.close()


def qt_argv(argv: Sequence[str] | None = None, orig_argv: Sequence[str] | None = None) -> list[str]:
    """The arguments for ``QApplication``: the program name (``argv[0]``), then every plain
    argument of the process's real command line (``orig_argv``, default ``sys.orig_argv``: it
    also holds the interpreter's own arguments, such as ``-m tinyh5``).

    Qt parses none of them: its options start with ``-`` and are left out, so
    ``tinyh5 -platform offscreen a.h5`` stays TinyH5's to parse [S17]. They are there for macOS:
    while the app launches, Cocoa sends every plain argument of the real command line back as a
    file-open event, and Qt drops such an event only when ``QApplication.arguments()`` holds
    the same string. With the program name alone, ``tinyh5 zoo.h5 /dtypes`` also opened a file
    named ``/dtypes``, and the echo of ``zoo.h5`` replaced the request that selects ``/dtypes``
    (native check, 2026-11-03)."""
    program = list((sys.argv if argv is None else argv)[:1])
    real = sys.orig_argv if orig_argv is None else orig_argv
    return [*program, *(arg for arg in real[1:] if arg and not arg.startswith("-"))]


@dataclass(eq=False, slots=True)
class AppParts:
    """What :func:`build_app` built (UI thread): the application, the window and its services,
    the settings, the crash hooks, the application event filter and the macOS menu translator
    (kept referenced while the event loop runs). :meth:`finish` runs after the event loop."""

    app: QApplication
    window: MainWindow
    services: AppServices
    settings: Settings
    crash: CrashHandler
    events: AppEventFilter
    menu_translator: QTranslator | None

    def finish(self) -> None:
        """After the event loop: the crash hooks go, the settings are written, the translator
        is no longer needed."""
        self.menu_translator = None
        self.crash.uninstall()
        self.settings.sync()


def build_app(args: CliArgs, paths: AppPaths) -> AppParts:
    """Everything the app needs before its window is shown (UI thread), for :func:`_run` and
    ``tinyh5.selftest.run`` alike: the ``QApplication`` (Qt gets no option, only the plain
    arguments, :func:`qt_argv`), the bundle's Qt folders forgotten (M6 3.2, 3.12), the
    application icon and desktop file name, the macOS Settings… translator, the application
    event filter (before ``exec()``: macOS file-open events are buffered [S20]), the crash
    hooks, the runtime switches, the settings, icons, theme and data font, the memory budget
    (5b 3.5.2), the services (the worker starts on the next event-loop pass), the window with
    the grid settings and its saved layout, and the frozen garbage collector. ``args`` only
    says whether a self-test is starting (logged)."""
    from PySide6.QtCore import QCoreApplication  # noqa: PLC0415  (no Qt at module level)
    from PySide6.QtGui import QGuiApplication  # noqa: PLC0415
    from PySide6.QtWidgets import QApplication  # noqa: PLC0415

    from tinyh5.core.budget import MemoryBudget  # noqa: PLC0415
    from tinyh5.services.associations import APP_ID  # noqa: PLC0415
    from tinyh5.services.runtime import configure_runtime, freeze_gc  # noqa: PLC0415
    from tinyh5.services.settings import Settings  # noqa: PLC0415
    from tinyh5.ui.actions import install_mac_menu_translator  # noqa: PLC0415
    from tinyh5.ui.crash import CrashHandler  # noqa: PLC0415
    from tinyh5.ui.main_window import MainWindow  # noqa: PLC0415
    from tinyh5.ui.open_flows import AppEventFilter, Application  # noqa: PLC0415
    from tinyh5.ui.theme.app_icon import app_icon  # noqa: PLC0415
    from tinyh5.ui.theme.fonts import data_font  # noqa: PLC0415
    from tinyh5.ui.theme.icons import IconSet  # noqa: PLC0415
    from tinyh5.ui.theme.manager import ThemeManager  # noqa: PLC0415
    from tinyh5.ui.watchdog import env_enabled  # noqa: PLC0415

    if args.self_test:
        log.info("building the window for the self-test")
    QCoreApplication.setOrganizationName("TinyH5")
    QCoreApplication.setApplicationName("TinyH5")
    existing = QApplication.instance()
    # Qt gets no option: "-platform offscreen a.h5" style arguments are TinyH5's, and parse_cli
    # already consumed them [S17]; the plain arguments stop macOS from opening them again.
    app = existing if isinstance(existing, QApplication) else Application(qt_argv())
    # M6 3.2, 3.12: Qt has its library paths now; programs started later (the desktop's opener,
    # anything Qt starts itself) must not inherit the bundle's plugin folder
    forgotten = runtime.forget_bundle_qt_environ()
    if forgotten:
        log.debug("removed %s from the environment (the bundle's Qt folders)", ", ".join(forgotten))
    # M6 (contract 2.1): title bars, the taskbar and the Dock while TinyH5 runs show its icon, and
    # Wayland/X11 desktops match its windows to the desktop entry org.tinyh5.TinyH5.desktop
    app.setWindowIcon(app_icon())
    QGuiApplication.setDesktopFileName(APP_ID)
    # 5b 11.3 #5: the TinyH5 menu's PreferencesRole item reads "Settings…" (macOS only; before
    # the window builds its menus; kept referenced while the event loop runs)
    menu_translator = install_mac_menu_translator(app)
    events = AppEventFilter(app)
    events.install(app)  # before exec(): macOS FileOpen events are buffered [S20]
    crash = CrashHandler(paths)
    crash.install()
    configure_runtime()
    try:
        paths.config_dir.mkdir(parents=True, exist_ok=True)
    except OSError:  # read-only home: defaults are used and nothing is saved
        log.warning("cannot create the settings folder %s", paths.config_dir, exc_info=True)
    settings = Settings(paths.settings_file)
    icons = IconSet()
    theme = ThemeManager(
        app, icons, preference=settings.theme(), preference_changed=settings.set_theme
    )
    font = data_font()
    # 5b 3.5.2: the stored total (0 = automatic: 25 % of the memory ceiling, 256 MiB..2 GiB);
    # Settings.budget_bytes() re-checks it against this computer's memory
    stored_total = settings.budget_bytes()
    budget = MemoryBudget(stored_total or None)
    log.info(
        "memory budget: %s bytes (%s)",
        f"{budget.total:,}",
        "stored in Settings" if stored_total else "automatic",
    )
    services = build_services(
        budget, paths, start_worker=True, recent=settings.recent(), settings=settings
    )
    window = MainWindow(
        services,
        theme,
        icons,
        settings,
        font,
        watchdog_enabled=env_enabled(),
        crash=crash,
        event_filter=events,
    )
    hand_grid_settings(window, settings)
    worker_state = getattr(services.worker, "stateChanged", None)
    if worker_state is not None:
        worker_state.connect(lambda state: _log_worker_state(services, state))
    window.restore_layout()
    freeze_gc()
    return AppParts(app, window, services, settings, crash, events, menu_translator)


def _run(args: CliArgs, paths: AppPaths) -> int:
    """The app (UI thread): :func:`build_app`, the window shown, the command line opened, the
    event loop; ``aboutToQuit`` shuts down in order (:func:`shutdown_app`)."""
    from PySide6.QtCore import QTimer  # noqa: PLC0415  (no Qt at module level, see module doc)

    parts = build_app(args, paths)
    app, window, services, settings = parts.app, parts.window, parts.services, parts.settings
    window.show()
    window.process_cli(args)
    _install_quit_hook(app, window, args)
    app.aboutToQuit.connect(lambda: shutdown_app(window, services, settings))
    QTimer.singleShot(0, lambda: log.info("event loop running"))
    code = int(app.exec())
    parts.finish()
    log.info("TinyH5 exited with code %d", code)
    return code


def hand_grid_settings(window: MainWindow, settings: Settings) -> None:
    """Read the persisted number format and pinned-index setting once at start and hand them
    to the window (M3 4.7): the Data menu's Number Format radios and Pin Index Column show
    them. The grid itself reads them from ``settings`` when it is built."""
    registry = window.registry
    registry.set_number_format(settings.number_format())
    registry.set_index_pinned(settings.pin_index())


def shutdown_app(
    window: MainWindow,
    services: AppServices,
    settings: Settings,
    *,
    timeout: float = 1.0,
    exit_code: int = 0,
) -> bool:
    """The ``aboutToQuit`` path (contract 4.18): save the window state, release what the window
    holds, stop the services in order. True when the I/O thread ended within ``timeout``.

    Otherwise the I/O thread is still inside an HDF5 call and interpreter finalization would
    hang on h5py's lock [Q10b]: the settings are written, logging is flushed and the process
    ends at once with ``os._exit(exit_code)`` (scenario R8 monkeypatches ``os._exit`` and
    ``logging.shutdown`` to record this path; the self-test passes 1, so a run that ends this
    way never exits 0)."""
    try:
        window.save_layout()
    except Exception:
        log.exception("saving the window state failed")
    window.release()  # logs its own failures
    if services.shutdown(timeout):
        return True
    log.warning("the I/O thread did not stop within %.1f s; exiting at once", timeout)
    try:
        settings.sync()
    except Exception:
        log.exception("writing the settings failed")
    logging.shutdown()
    exit_now: Callable[[int], object] = os._exit  # looked up now: tests replace os._exit
    exit_now(exit_code)
    return False  # reached only when os._exit was replaced


def _log_worker_state(services: AppServices, state: object) -> None:
    """Log the worker's state changes; when it is ready, which Qt modules its process loaded
    (none: the spawn child re-imports the main module, which must not import Qt)."""
    try:
        if state != "ready":
            log.info("background worker %s", state)
            return
        info = getattr(services.worker, "worker_info", None) or {}
        modules = info.get("qt_modules") if isinstance(info, dict) else None
        loaded = ", ".join(str(m) for m in modules) if modules else "none"
        log.info("background worker ready (pid %s; Qt modules loaded: %s)", info.get("pid"), loaded)
    except Exception:
        log.exception("logging the worker state failed")


def _install_quit_hook(app: Any, window: Any, args: CliArgs) -> None:
    """``TINYH5_TEST_QUIT_AFTER_MS`` (tests): quit that many ms after the first file opened or
    failed (at once when the command line names none, unless ``TINYH5_TEST_EXPECT_FILES=1``
    asks to wait for a file from any source: a LaunchServices document arrives as a
    ``QFileOpenEvent`` after start-up, contract 3.8), once the background worker answered;
    never later than one minute after start. The log says what was selected at that moment."""
    raw = os.environ.get(QUIT_AFTER_ENV, "").strip()
    if not raw:
        return
    try:
        delay = max(0, int(raw))
    except ValueError:
        log.warning("%s=%r is not a number of milliseconds; ignored", QUIT_AFTER_ENV, raw)
        return
    from PySide6.QtCore import QTimer  # noqa: PLC0415

    services = window.services
    browse = services.browse
    worker = services.worker
    expect_files = os.environ.get(EXPECT_FILES_ENV, "").strip() == "1"
    state = {"file": not args.requests and not expect_files, "done": False}

    def worker_settled() -> bool:
        return getattr(worker, "state", "ready") in ("ready", "unavailable", "stopped")

    def quit_now() -> None:
        entry = window.navigation().location()
        where = "nothing" if entry is None else f"{entry.path} (file {entry.file_id})"
        log.info("%s: quitting with %s selected", QUIT_AFTER_ENV, where)
        app.quit()

    def check(*_args: object) -> None:
        if state["done"] or not state["file"] or not worker_settled():
            return
        state["done"] = True
        QTimer.singleShot(delay, quit_now)

    def file_done(*_args: object) -> None:
        state["file"] = True
        check()

    def give_up() -> None:
        if not state["done"]:
            state["done"] = True
            log.warning("%s: quitting without the first file or the worker", QUIT_AFTER_ENV)
            app.quit()

    browse.fileOpened.connect(file_done)
    browse.fileOpenFailed.connect(file_done)
    worker_signal = getattr(worker, "stateChanged", None)
    if worker_signal is not None:
        worker_signal.connect(check)
    QTimer.singleShot(_QUIT_HOOK_CAP_MS, give_up)
    QTimer.singleShot(0, check)
