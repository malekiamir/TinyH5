"""The self-test (Milestone 6 contract 4.4, 5.2, rule 88)::

    TinyH5 --self-test [FILE [/OBJECT]] [--self-test-report PATH] [--self-test-shot PATH]

It is the product's own entry point, not a test helper: ``app.main`` calls :func:`run` instead of
the event loop of ``app._run``, with the window, services, theme and settings built by
``app.build_app`` exactly as the app builds them, so the self-test cannot drift from the real
start-up. It drives the real ``MainWindow`` on the real services through the window's public
APIs (``process_cli``, ``navigation().go``, ``registry.action(...)``, ``grid_panel()``,
``plot_panel()``, ``services.worker``, ``services.grid``) and imports nothing from ``tests/``.
CI runs it from every installed, mounted or extracted artifact, offscreen and once on the
platform's own Qt plugin; the normal suite runs it from source (``tests/test_selftest.py``).

Ten phases (:data:`PHASES`) run one after the other on the UI thread, polled every
:data:`POLL_MS` from a timer (no nested event loop, no ``processEvents``):

* ``runtime``: the ``QApplication`` and its platform; the library versions; on macOS
  ``MallocLargeCache=0`` (the allocator policy, also after the re-exec of a terminal launch);
  frozen, the bundle's ``QT_PLUGIN_PATH`` is gone from this process and the environment of
  programs TinyH5 starts (``runtime.external_environ()``) holds no ``_PYI_*`` variable, no
  ``QT_PLUGIN_PATH`` and no library or QML path inside the bundle (rule 93);
* ``resources``: the 30 interface SVGs through ``IconSet``, the application icon's 8 sizes, the
  sample file sniffed as HDF5 (before the window existed), Qt's ``svg`` image reader and its SVG
  icon engine (both plugins load after ``forget_bundle_qt_environ`` removed the plugin path);
  frozen, the licence folder and the bundled dist-info's version;
* ``filters``: every hdf5plugin filter available to HDF5 (``core.filters``);
* ``open``: FILE (default: the bundled sample) opened through ``window.process_cli``;
* ``read``: OBJECT (default :data:`SAMPLE_OBJECT`) selected on the Data tab and its first
  viewport filled through the grid service (the Slicer on the I/O thread), without tile errors;
* ``worker``: the spawned worker ready and Qt-free;
* ``worker_read``: element 0 of OBJECT read by the worker (``WOp.READ_CELL``) gives the same text
  as the I/O thread's popover read of it (``GridService.read_cell``);
* ``plot``: Plot (``plot.plot``) of the grid's column 0 settles exact and paints a frame; on
  Linux the loaded Qt plugins are read from ``/proc/self/maps``; ``--self-test-shot`` saves the
  window's ``grab()`` as PNG;
* ``imports``: every ``tinyh5`` module and every module of ``ui.plot.runtime.WARM_MODULES``
  imports (a frozen bundle proves that its spec collected what the app imports);
* ``shutdown``: ``app.quit()`` runs ``app.shutdown_app`` (True: the I/O thread ended) and the
  worker reports ``stopped``.

A phase that fails skips the phases that need it (:data:`PHASE_NEEDS`); one that runs longer
than its limit (:data:`PHASE_LIMITS_S`) fails, and so does the running phase when the whole
self-test passes :data:`SELFTEST_TIMEOUT_S` (the later phases are then skipped; the shutdown
still runs). The JSON report (``--self-test-report``) is written atomically (``<path>.tmp``,
then ``os.replace``), also on failure, and once before the shutdown starts: should the shutdown
end the process at once (``shutdown_app`` exits with 1 when the I/O thread hangs), the report
already says that the shutdown did not finish. The exit code is 0 when every phase passed, else
1. The console lines of contract 5.2 go to stdout when there is one.
"""

from __future__ import annotations

import contextlib
import importlib
import importlib.metadata
import json
import logging
import os
import pkgutil
import platform
import posixpath
import sys
import time
from collections.abc import Callable, Generator, Mapping, Sequence
from dataclasses import dataclass
from importlib.resources import as_file
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final, TextIO

import tinyh5
from tinyh5 import app as app_module
from tinyh5.services import runtime
from tinyh5.services.cli import CliArgs, OpenRequest
from tinyh5.services.paths import AppPaths
from tinyh5.services.sample import SAMPLE_NAME, SampleFile
from tinyh5.ui.errors import guarded

if TYPE_CHECKING:
    from PySide6.QtCore import QObject, QTimer

    from tinyh5.app import AppParts
    from tinyh5.core.sniff import Detected

__all__ = [
    "LOG_TAIL_LINES",
    "PHASES",
    "PHASE_LIMITS_S",
    "PHASE_NEEDS",
    "POLL_MS",
    "REPORT_SCHEMA",
    "SAMPLE_OBJECT",
    "SELFTEST_TIMEOUT_S",
    "UI_ICON_COUNT",
    "WINDOW_SIZE",
    "PhaseResult",
    "plugins_in_maps",
    "run",
]

log = logging.getLogger("tinyh5.selftest")

#: The whole self-test's limit; the running phase fails when it passes.
SELFTEST_TIMEOUT_S: Final = 180.0
#: The object read and plotted when the command line names none (sample.h5: 20,000 float32,
#: gzip).
SAMPLE_OBJECT: Final = "/signals/temperature"
PHASES: Final = (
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
)
#: Each phase's own limit in seconds (the others have only the whole self-test's).
PHASE_LIMITS_S: Final[dict[str, float]] = {
    "open": 15.0,
    "read": 15.0,
    "worker": 30.0,
    "worker_read": 15.0,
    "plot": 30.0,
    "imports": 30.0,
    "shutdown": 10.0,
}
REPORT_SCHEMA: Final = 1
#: The phases each phase needs: a failed (or skipped) one skips it.
PHASE_NEEDS: Final[Mapping[str, tuple[str, ...]]] = MappingProxyType(
    {
        "read": ("open",),
        "worker_read": ("read", "worker"),
        "plot": ("read",),
        "imports": ("plot",),
    }
)
#: How often the running phase is polled (ms).
POLL_MS: Final = 10
#: The window's size (logical pixels).
WINDOW_SIZE: Final = (1280, 800)
#: The interface SVGs under ``tinyh5/resources/icons`` (``ship.rules.REQUIRED`` counts them too).
UI_ICON_COUNT: Final = 30
#: The application icon's PNG sizes (``ui.theme.app_icon.APP_ICON_SIZES``).
APP_ICON_COUNT: Final = 8
#: Lines of ``tinyh5.log`` in a failed report.
LOG_TAIL_LINES: Final = 40
#: Files the licence folder of a frozen app must hold (contract 3.5).
LICENSE_FILES: Final = ("THIRD_PARTY_NOTICES.txt", "LGPL-RELINKING.txt")
#: The view key of the self-test's popover read (its own generation in the I/O service).
CELL_VIEW: Final = ("selftest", 0)
#: Modules the walk over ``tinyh5`` must find (a walk that finds nothing proves nothing).
_WALK_EXPECTED: Final = (
    "tinyh5.app",
    "tinyh5.selftest",
    "tinyh5.services.runtime",
    "tinyh5.ui.main_window",
    "tinyh5.core.slicer",
)
#: A shutdown that ``app.quit()`` does not finish is ended with ``exit(1)`` this much after its
#: limit (a window that refused to close would otherwise keep the event loop running).
_QUIT_GRACE_S: Final = 2.0
_PLOT_SETTLED: Final = ("ready", "empty", "error")
#: How long the exact plot may wait for its first paint event before the window is rendered.
_FRAME_WAIT_S: Final = 5.0
_PNG_FORMAT: Final[Any] = "PNG"  # PySide6's stub says bytes; the binding takes a str
_UNKNOWN: Final = "unknown"
_REPORT_FAILED: Final = "Could not write the self-test report {path}: {error}"


# =============================================================================================
# records
# =============================================================================================
@dataclass(slots=True)
class PhaseResult:
    """One phase's outcome (a skipped phase is ``ok`` False with ``skipped``)."""

    name: str
    ok: bool
    ms: float
    detail: str
    skipped: bool = False

    def to_json(self) -> dict[str, object]:
        return {"name": self.name, "ok": self.ok, "ms": round(self.ms, 1), "detail": self.detail}


@dataclass(frozen=True, slots=True)
class _Until:
    """A phase waits until ``ready()`` is true; ``what`` names it in a timeout's detail."""

    ready: Callable[[], bool]
    what: str


class _Failed(Exception):
    """A phase failed; ``detail`` says why (the report's and the console's text)."""

    def __init__(self, detail: str) -> None:
        super().__init__(detail)
        self.detail = detail


type _Steps = Generator[_Until, None, str]


def _describe(exc: BaseException) -> str:
    text = str(exc).strip()
    return f"{type(exc).__name__}: {text}" if text else type(exc).__name__


def _say(text: str, stream: TextIO | None) -> None:
    """Print a line when there is a stream (a Windows GUI program has no stdout)."""
    if stream is None:
        return
    try:
        stream.write(text + "\n")
        stream.flush()
    except (OSError, ValueError):  # closed, a broken pipe, or a character it cannot encode
        pass


def _ms_text(ms: float) -> str:
    return f"{round(ms):,} ms"


def _error_text(error: object) -> str:
    """An ``ErrorInfo``'s message (with its detail when that adds something)."""
    message = str(getattr(error, "user_message", "") or "")
    detail = str(getattr(error, "detail", "") or "")
    if detail and detail not in message:
        return f"{message} ({detail})" if message else detail
    return message or repr(error)


# =============================================================================================
# helpers without Qt state
# =============================================================================================
def _dist_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _loaded_version(module_name: str) -> str | None:
    """``__version__`` of a module this process has already imported (never imports it)."""
    version = getattr(sys.modules.get(module_name), "__version__", None)
    return version if isinstance(version, str) else None


def _versions() -> dict[str, str]:
    """Python, NumPy, h5py, HDF5, hdf5plugin (``core.util.library_versions``), Qt, PySide6 and
    pyqtgraph (from the installed metadata, else the module already imported)."""
    from PySide6.QtCore import qVersion  # noqa: PLC0415  (Qt exists: the window was built)

    from tinyh5.core.util import library_versions  # noqa: PLC0415

    libraries = library_versions()
    out = {key: libraries[key] for key in ("python", "numpy", "h5py", "hdf5", "hdf5plugin")}
    out["qt"] = str(qVersion())
    out["pyside6"] = (
        _dist_version("PySide6-Essentials")
        or _dist_version("PySide6")
        or _loaded_version("PySide6")
        or _UNKNOWN
    )
    out["pyqtgraph"] = _dist_version("pyqtgraph") or _loaded_version("pyqtgraph") or _UNKNOWN
    return out


def _inside(entry: str, root: Path) -> bool:
    """Whether the search-path entry ``entry`` lies inside ``root`` (string work only)."""
    if not entry:
        return False
    base = os.path.normcase(os.path.normpath(os.path.abspath(str(root))))
    path = os.path.normcase(os.path.normpath(os.path.abspath(entry)))
    return path == base or path.startswith(base.rstrip(os.sep) + os.sep)


def _external_env_problems() -> list[str]:
    """Frozen: what the environment of programs TinyH5 starts still takes from the bundle
    (``runtime.external_environ()``, rule 93); ``[]`` when it is clean."""
    env = runtime.external_environ()
    root = runtime.bundle_root()
    problems: list[str] = []
    pyi = sorted(
        name
        for name in env
        if name.upper().startswith("_PYI_") or name.upper() == runtime.PYI_RESET_ENV
    )
    if pyi:
        problems.append(f"programs TinyH5 starts would get {', '.join(pyi)}")
    if "QT_PLUGIN_PATH" in env:
        problems.append("programs TinyH5 starts would get QT_PLUGIN_PATH")
    names = ["QML2_IMPORT_PATH"]
    if sys.platform.startswith("linux"):
        names.append("LD_LIBRARY_PATH")
    for name in names:
        value = env.get(name, "")
        if root is not None and any(_inside(e, root) for e in value.split(os.pathsep)):
            problems.append(f"programs TinyH5 starts would get {name} inside the bundle")
    return problems


def plugins_in_maps(maps_text: str, folders: Sequence[str]) -> list[str]:
    """The sorted, distinct file names of the mappings in ``maps_text`` (``/proc/self/maps``)
    that lie inside one of ``folders`` (Qt's plugin folder, as Qt names it and resolved). Linux
    paths, so POSIX rules on every host."""
    prefixes = tuple(posixpath.join(folder, "") for folder in folders if folder)
    names: set[str] = set()
    for line in maps_text.splitlines():
        fields = line.split(maxsplit=5)  # address perms offset dev inode pathname
        if len(fields) < 6:
            continue
        path = fields[5].removesuffix(" (deleted)")
        if prefixes and path.startswith(prefixes):
            names.add(posixpath.basename(path))
    return sorted(names)


def _loaded_qt_plugins(platform_name: str) -> list[str]:
    """Linux (``platform_name``, ``sys.platform``): the Qt plugins this process has mapped
    (``/proc/self/maps``); ``[]`` elsewhere."""
    if not platform_name.startswith("linux"):
        return []
    from PySide6.QtCore import QLibraryInfo  # noqa: PLC0415

    folder = str(QLibraryInfo.path(QLibraryInfo.LibraryPath.PluginsPath))
    try:
        text = Path("/proc/self/maps").read_text(encoding="utf-8", errors="replace")
    except OSError:
        log.warning("could not read /proc/self/maps", exc_info=True)
        return []
    return plugins_in_maps(text, [folder, os.path.realpath(folder)] if folder else [])


def _log_tail(log_file: Path) -> list[str]:
    """The last :data:`LOG_TAIL_LINES` lines of ``tinyh5.log`` (flushed first)."""
    for handler in logging.getLogger("tinyh5").handlers:
        with contextlib.suppress(OSError, ValueError):
            handler.flush()
    try:
        text = log_file.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    return text.splitlines()[-LOG_TAIL_LINES:]


def _write_json(path: Path, data: Mapping[str, object]) -> None:
    """Write ``data`` to ``path`` through ``<path>.tmp`` and ``os.replace``; a failed write
    removes ``<path>.tmp`` again (contract 4.4: written atomically, nothing left behind)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp.unlink()
        raise


def _sniff(path: str) -> Detected | str:
    """The sample file's detected format, or why it could not be read."""
    from tinyh5.core.sniff import sniff_format  # noqa: PLC0415

    try:
        return sniff_format(path)
    except OSError as exc:
        return _describe(exc)


# =============================================================================================
# the run
# =============================================================================================
class _SelfTest:
    """One self-test of the window ``parts`` (UI thread)."""

    def __init__(
        self,
        args: CliArgs,
        paths: AppPaths,
        parts: AppParts,
        *,
        sample_path: str,
        sniffed: Detected | str,
        started: float,
    ) -> None:
        self.args = args
        self.paths = paths
        self.parts = parts
        self.window: Any = parts.window
        self.services: Any = parts.services
        self.sniffed = sniffed
        self.started = started
        request = args.requests[0] if args.requests else None
        path = request.path if request is not None else sample_path
        self.file_path = os.path.abspath(path)
        self.object_path = (request.object_path if request is not None else None) or SAMPLE_OBJECT
        self.results: list[PhaseResult] = []
        self.qt_platform = ""
        self.external_env_ok = True
        self.qt_plugins: list[str] = []
        self.file_id: int | None = None
        self.shown: tuple[int, str] | None = None  # the dataset the Data tab shows
        self.worker_pid: int | None = None
        self.worker_qt: list[str] = []
        self.out: TextIO | None = sys.stdout
        # the running phase
        self._queue = [name for name in PHASES if name != "shutdown"]
        self._phase: str | None = None
        self._steps: _Steps | None = None
        self._wait: _Until | None = None
        self._t0 = 0.0
        self._stopping = False
        # the shutdown
        self._quit_t0: float | None = None
        self._quit_ms: float | None = None
        self._shutdown_ok: bool | None = None
        self._shutdown_error: str | None = None
        self._quit_forced = False
        self._host: QObject | None = None
        self._timer: QTimer | None = None
        self._quit_guard: QTimer | None = None

    # ------------------------------------------------------------------ the event loop
    def execute(self) -> int:
        """Show the window, run the phases inside the application's event loop, then finish
        the shutdown phase, the report and the summary. The exit code."""
        import shiboken6  # noqa: PLC0415
        from PySide6.QtCore import QObject, Qt, QTimer  # noqa: PLC0415
        from PySide6.QtGui import QGuiApplication  # noqa: PLC0415

        app: Any = self.parts.app
        host = self._host = QObject()
        timer = self._timer = QTimer(host)
        timer.setInterval(POLL_MS)
        timer.setTimerType(Qt.TimerType.PreciseTimer)
        timer.timeout.connect(self._tick)
        deadline = QTimer(host)
        deadline.setSingleShot(True)
        # the whole self-test's limit counts from run(): building the window is part of it
        remaining = SELFTEST_TIMEOUT_S - (time.perf_counter() - self.started)
        deadline.setInterval(max(0, round(remaining * 1000)))
        deadline.timeout.connect(self._on_deadline)
        guard = self._quit_guard = QTimer(host)
        guard.setSingleShot(True)
        guard.setInterval(round((PHASE_LIMITS_S["shutdown"] + _QUIT_GRACE_S) * 1000))
        guard.timeout.connect(self._force_quit)
        self.qt_platform = str(QGuiApplication.platformName())
        _say(
            f"TinyH5 self-test {tinyh5.__version__} "
            f"({'frozen' if runtime.is_frozen() else 'from source'}) on {sys.platform} "
            f"{platform.machine()}, Qt platform {self.qt_platform}",
            self.out,
        )
        app.aboutToQuit.connect(self._on_about_to_quit)
        try:
            self.window.show()
            # after the first show, which fits a first-start window to the screen (the
            # offscreen screen is 800 px wide); a native screen may hold less than this
            self.window.resize(*WINDOW_SIZE)
            timer.start()
            deadline.start()
            app.exec()
        finally:
            for each in (timer, deadline, guard):
                each.stop()
            with contextlib.suppress(RuntimeError, TypeError):
                app.aboutToQuit.disconnect(self._on_about_to_quit)
            self._timer = self._quit_guard = None
            self._host = None
            shiboken6.delete(host)  # the timers go with it, on this thread
        if self._phase is not None:  # the application quit by itself (a window was closed)
            self._fail_running("the application quit before the phase finished")
        for name in self._queue:
            self._record(PhaseResult(name, False, 0.0, "skipped: the application quit", True))
        self._queue.clear()
        self._record(self._shutdown_result())
        try:
            self.parts.finish()
        except Exception:
            log.exception("finishing after the self-test's event loop failed")
        return self._conclude()

    @guarded
    def _tick(self) -> None:
        """The poll timer (UI thread): start the next phase or advance the running one."""
        try:
            if self._stopping:
                return
            if self._phase is None:
                self._start_next()
            else:
                self._advance()
        except Exception as exc:  # a bug of the driver itself: fail what runs, go on
            log.exception("the self-test driver failed")
            if self._phase is not None:
                self._end(ok=False, detail=_describe(exc))

    def _start_next(self) -> None:
        while self._queue:
            name = self._queue.pop(0)
            blocker = self._blocker(name)
            if blocker is None:
                self._begin(name)
                return
            self._record(PhaseResult(name, False, 0.0, f"skipped: {blocker} failed", True))
        self._begin_shutdown()

    def _blocker(self, name: str) -> str | None:
        """The failed phase behind a needed phase that is not ok (``None``: ``name`` may
        run)."""
        by_name = {r.name: r for r in self.results}
        for needed in PHASE_NEEDS.get(name, ()):
            result = by_name.get(needed)
            if result is None or result.ok:
                continue
            if result.skipped:  # skipped itself: name the failure behind it
                return result.detail.removeprefix("skipped: ").removesuffix(" failed")
            return needed
        return None

    def _begin(self, name: str) -> None:
        self._phase = name
        self._t0 = time.perf_counter()
        self._wait = None
        log.info("self-test: phase %s", name)
        method: Callable[[], _Steps | str] = getattr(self, f"_phase_{name}")
        try:
            out = method()
        except _Failed as exc:
            self._end(ok=False, detail=exc.detail)
            return
        except Exception as exc:
            log.warning("self-test phase %s raised", name, exc_info=True)
            self._end(ok=False, detail=_describe(exc))
            return
        if isinstance(out, str):
            self._end(ok=True, detail=out)
            return
        self._steps = out
        self._advance()

    def _advance(self) -> None:
        steps = self._steps
        if steps is None:
            return
        while True:
            wait = self._wait
            if wait is not None:
                limit = PHASE_LIMITS_S.get(self._phase or "")
                elapsed = time.perf_counter() - self._t0
                if limit is not None and elapsed > limit:
                    self._end(
                        ok=False, detail=f"timed out after {limit:g} s waiting for {wait.what}"
                    )
                    return
                if not wait.ready():
                    return
            try:
                self._wait = next(steps)
            except StopIteration as stop:
                self._end(ok=True, detail=str(stop.value or ""))
                return
            except _Failed as exc:
                self._end(ok=False, detail=exc.detail)
                return
            except Exception as exc:
                log.warning("self-test phase %s raised", self._phase, exc_info=True)
                self._end(ok=False, detail=_describe(exc))
                return

    def _end(self, *, ok: bool, detail: str) -> None:
        """Record the running phase and close its steps (their ``finally`` blocks run)."""
        name = self._phase
        steps = self._steps
        self._phase, self._steps, self._wait = None, None, None
        if steps is not None:
            try:
                steps.close()
            except Exception:
                log.warning("closing the self-test phase %s failed", name, exc_info=True)
        if name is not None:
            ms = (time.perf_counter() - self._t0) * 1000.0
            self._record(PhaseResult(name, ok, ms, detail))

    def _fail_running(self, detail: str) -> None:
        if self._phase is not None:
            wait = self._wait
            self._end(ok=False, detail=f"{detail} (waiting for {wait.what})" if wait else detail)

    def _record(self, result: PhaseResult) -> None:
        self.results.append(result)
        if result.skipped:
            line = f"SKIP {result.name}: {result.detail.removeprefix('skipped: ')}"
        elif result.ok:
            line = f"PASS {result.name} {_ms_text(result.ms)}"
        else:
            line = f"FAIL {result.name} {_ms_text(result.ms)}: {result.detail}"
        log.info("self-test: %s", line)
        _say(line, self.out)

    @guarded
    def _on_deadline(self) -> None:
        """The whole self-test's limit passed: fail the running phase (or the next one), skip
        the rest, shut down."""
        try:
            if self._stopping:
                return
            detail = f"the self-test did not finish within {SELFTEST_TIMEOUT_S:g} s"
            if self._phase is None and self._queue:
                name = self._queue.pop(0)
                self._record(PhaseResult(name, False, 0.0, detail))
                failed = name
            else:
                failed = self._phase or "?"
                self._fail_running(detail)
            for name in self._queue:
                self._record(PhaseResult(name, False, 0.0, f"skipped: {failed} failed", True))
            self._queue.clear()
            self._begin_shutdown()
        except Exception:
            log.exception("the self-test's deadline failed")

    # ------------------------------------------------------------------ the shutdown phase
    def _begin_shutdown(self) -> None:
        """Write the report as it stands (the shutdown not finished), then ``app.quit()``; the
        guard ends the event loop when the quit does not."""
        self._stopping = True
        if self._timer is not None:
            self._timer.stop()
        log.info("self-test: phase shutdown")
        self._write_report(final=False)
        self._quit_t0 = time.perf_counter()
        if self._quit_guard is not None:
            self._quit_guard.start()
        self.parts.app.quit()

    @guarded
    def _force_quit(self) -> None:
        self._quit_forced = True
        log.warning("self-test: the application did not quit; ending its event loop")
        app: Any = self.parts.app
        app.exit(1)

    @guarded
    def _on_about_to_quit(self) -> None:
        """``aboutToQuit``: the app's own shutdown path (``app.shutdown_app``), timed."""
        t0 = self._quit_t0 if self._quit_t0 is not None else time.perf_counter()
        try:
            self._shutdown_ok = bool(
                app_module.shutdown_app(
                    self.window, self.services, self.parts.settings, exit_code=1
                )
            )
        except Exception as exc:
            log.warning("self-test: shutdown_app raised", exc_info=True)
            self._shutdown_ok = False
            self._shutdown_error = _describe(exc)
        self._quit_ms = (time.perf_counter() - t0) * 1000.0

    def _shutdown_result(self) -> PhaseResult:
        ms = self._quit_ms or 0.0
        limit = PHASE_LIMITS_S["shutdown"]
        problems: list[str] = []
        if self._shutdown_ok is None:
            problems.append("the application quit without its shutdown")
        elif self._shutdown_error is not None:
            problems.append(f"the shutdown raised {self._shutdown_error}")
        elif not self._shutdown_ok:
            problems.append("the I/O thread did not stop")
        if self._quit_forced:
            problems.append(f"the application did not quit within {limit:g} s")
        elif ms > limit * 1000.0:
            problems.append(f"timed out after {limit:g} s")
        state = getattr(self.services.worker, "state", None)
        if state != "stopped":
            problems.append(f"the background worker is {state}, not stopped")
        return PhaseResult("shutdown", not problems, ms, "; ".join(problems))

    # ------------------------------------------------------------------ report and summary
    def _report(self, *, final: bool) -> dict[str, object]:
        results = list(self.results)
        if not final:
            results.append(PhaseResult("shutdown", False, 0.0, "the shutdown did not finish"))
        ok = len(results) == len(PHASES) and all(r.ok for r in results)
        worker_qt = sorted(self.worker_qt)
        return {
            "schema": REPORT_SCHEMA,
            "ok": ok,
            "version": tinyh5.__version__,
            "frozen": runtime.is_frozen(),
            "executable": sys.executable,
            "platform": sys.platform,
            "machine": platform.machine(),
            "qt_platform": self.qt_platform,
            "malloc_large_cache": os.environ.get(runtime.MALLOC_LARGE_CACHE_ENV),
            "reexec": os.environ.get(runtime.REEXEC_MARK_ENV) == "1",
            "file": self.file_path,
            "object": self.object_path,
            "versions": _versions(),
            "phases": [r.to_json() for r in results],
            "worker": {"pid": self.worker_pid, "qt_modules": worker_qt},
            "external_env_ok": self.external_env_ok,
            "qt_plugins_loaded": list(self.qt_plugins),
            "elapsed_ms": round((time.perf_counter() - self.started) * 1000.0, 1),
            "log_tail": [] if ok else _log_tail(self.paths.log_file),
        }

    def _write_report(self, *, final: bool) -> bool:
        target = self.args.self_test_report
        if not target:
            return True
        try:
            _write_json(Path(target), self._report(final=final))
        except (OSError, ValueError) as exc:
            log.warning("could not write the self-test report %s", target, exc_info=True)
            if final:
                _say(_REPORT_FAILED.format(path=target, error=exc), sys.stderr)
            return False
        return True

    def _conclude(self) -> int:
        ok = len(self.results) == len(PHASES) and all(r.ok for r in self.results)
        written = self._write_report(final=True)
        elapsed = time.perf_counter() - self.started
        if ok and written:
            line = f"Self-test passed in {elapsed:.1f} s."
        elif ok:  # every phase passed, but the smoke tool reads a report that is not there
            line = f"Self-test failed: report (could not write {self.args.self_test_report})."
        else:
            failed = [r for r in self.results if not r.ok and not r.skipped]
            failed = failed or [r for r in self.results if not r.ok]
            line = "Self-test failed: " + "; ".join(f"{r.name} ({r.detail})" for r in failed) + "."
        log.info("self-test: %s", line)
        _say(line, self.out)
        return 0 if ok and written else 1

    # ------------------------------------------------------------------ phases
    def _phase_runtime(self) -> str:
        from PySide6.QtWidgets import QApplication  # noqa: PLC0415

        if not isinstance(QApplication.instance(), QApplication):
            raise _Failed("no QApplication exists")
        if not self.qt_platform:
            raise _Failed("Qt names no platform plugin")
        problems: list[str] = []
        # pyqtgraph is imported by the plot (its version is read again for the report)
        versions = _versions()
        unknown = sorted(
            name
            for name, value in versions.items()
            if value in ("", _UNKNOWN) and name != "pyqtgraph"
        )
        if unknown:
            problems.append(f"no version for {', '.join(unknown)}")
        value = os.environ.get(runtime.MALLOC_LARGE_CACHE_ENV)
        if sys.platform == "darwin" and value != "0":
            shown = "unset" if value is None else repr(value)
            problems.append(f"MallocLargeCache is {shown}, not '0' (no allocator policy)")
        if runtime.is_frozen():
            if "QT_PLUGIN_PATH" in os.environ:
                problems.append("QT_PLUGIN_PATH is still set after the application started")
            env_problems = _external_env_problems()
            self.external_env_ok = not env_problems
            problems.extend(env_problems)
        else:
            self.external_env_ok = True
        if problems:
            raise _Failed("; ".join(problems))
        return f"Qt platform {self.qt_platform}"

    def _phase_resources(self) -> str:
        from PySide6.QtCore import QByteArray, QSize  # noqa: PLC0415
        from PySide6.QtGui import QIcon, QImageReader  # noqa: PLC0415
        from PySide6.QtSvg import QSvgRenderer  # noqa: PLC0415

        from tinyh5.ui.theme.app_icon import app_icon  # noqa: PLC0415
        from tinyh5.ui.theme.icons import ICON_DIR, IconSet  # noqa: PLC0415

        problems: list[str] = []
        icons = IconSet()
        names = icons.names()
        if len(names) != UI_ICON_COUNT:
            problems.append(f"{len(names)} interface icons, expected {UI_ICON_COUNT}")
        broken = [
            name
            for name in names
            if not QSvgRenderer(QByteArray(icons.tinted_svg(name, "#000000"))).isValid()
        ]
        if broken:
            problems.append(f"interface icons that do not render: {', '.join(broken[:5])}")
        sizes = app_icon().availableSizes()
        if len(sizes) != APP_ICON_COUNT:
            problems.append(f"the application icon has {len(sizes)} sizes, expected 8")
        sniffed = self.sniffed
        if isinstance(sniffed, str):
            problems.append(f"the sample file could not be read: {sniffed}")
        elif sniffed.kind != "hdf5":
            problems.append(f"the sample file reads as {sniffed.label}, not HDF5")
        formats = {
            bytes(f.data()).decode("ascii", "replace").lower()
            for f in QImageReader.supportedImageFormats()
        }
        if "svg" not in formats:
            problems.append("Qt reads no SVG images (the qsvg image format plugin is missing)")
        if names:
            with as_file(ICON_DIR / f"{names[0]}.svg") as svg:
                big = QIcon(os.fspath(svg)).actualSize(QSize(256, 256))
            if (big.width(), big.height()) != (256, 256):
                problems.append("SVG icons do not scale (the qsvgicon icon engine is missing)")
        if runtime.is_frozen():
            folder = runtime.licenses_dir()
            if folder is None:
                problems.append("the bundle has no licence folder")
            else:
                missing = [n for n in LICENSE_FILES if not (folder / n).is_file()]
                if missing:
                    problems.append(f"the licence folder lacks {', '.join(missing)}")
            bundled = _dist_version("tinyh5")
            if bundled != tinyh5.__version__:
                problems.append(
                    f"tinyh5.__version__ is {tinyh5.__version__} but the bundled metadata says "
                    f"{bundled or 'nothing'}"
                )
        if problems:
            raise _Failed("; ".join(problems))
        return f"{len(names)} icons, {len(sizes)} application icon sizes"

    def _phase_filters(self) -> str:
        from tinyh5.core import filters  # noqa: PLC0415

        ids = sorted(filters.HDF5PLUGIN_IDS)
        missing = [i for i in ids if not filters.filter_available(i)]
        if missing:
            listed = ", ".join(f"{i} ({filters.filter_name(i)})" for i in missing)
            raise _Failed(f"filters HDF5 cannot use: {listed}")
        return f"{len(ids)} filters"

    def _phase_open(self) -> _Steps:
        from tinyh5.services.types import FileOpened, FileOpenFailed  # noqa: PLC0415

        browse = self.services.browse
        seen: list[object] = []

        def opened(event: object) -> None:
            seen.append(event)

        browse.fileOpened.connect(opened)
        browse.fileOpenFailed.connect(opened)
        try:
            request = OpenRequest(self.file_path, self.object_path)
            self.window.process_cli(CliArgs((request,), (), None))
            yield _Until(lambda: bool(seen), f"{self.file_path} to open")
        finally:
            for signal in (browse.fileOpened, browse.fileOpenFailed):
                with contextlib.suppress(RuntimeError, TypeError):
                    signal.disconnect(opened)
        event = seen[0]
        if isinstance(event, FileOpenFailed):
            raise _Failed(_error_text(event.error))
        if not isinstance(event, FileOpened):
            raise _Failed(f"unexpected open event {event!r}")
        self.file_id = event.file_id
        if not event.root_page.names:
            raise _Failed(f"the root group of {self.file_path} lists no objects")
        model = self.window.model()
        fid = event.file_id
        yield _Until(lambda: any(f == fid for f, _name in model.files()), "the file's tree row")
        return f"{len(event.root_page.names)} root objects"

    def _phase_read(self) -> _Steps:
        from tinyh5.core.nodeinfo import normalize_path  # noqa: PLC0415

        window = self.window
        fid = self.file_id
        if fid is None:
            raise _Failed("no file is open")
        target = normalize_path(self.object_path)
        nav = window.navigation()
        failures: list[object] = []
        fatal: list[object] = []
        panel = window.grid_panel()
        grid = panel.controller

        def failed(error: object) -> None:
            failures.append(error)

        def fatal_error(error: object) -> None:
            fatal.append(error)

        nav.navigationFailed.connect(failed)
        grid.fatalError.connect(fatal_error)
        try:
            # the command line's open already selects the object; let that finish first
            yield _Until(lambda: bool(failures) or not nav.busy, f"the window to select {target}")
            if not failures and not _located(nav.location(), fid, target):
                nav.go(fid, target)
                yield _Until(
                    lambda: bool(failures) or not nav.busy, f"the window to select {target}"
                )
            if failures:
                raise _Failed(_error_text(failures[0]))
            entry = nav.location()
            if entry is None or entry.file_id != fid:
                raise _Failed(f"the window did not select {target}")
            path = str(entry.path)  # a soft link's target is selected under its own path
            center = window.center()
            data_tab = window.registry.action("view.center_data")
            yield _Until(_next_pass(), "the window to show the object")
            if center.page() != "data":
                if not data_tab.isEnabled():
                    raise _Failed(f"{path} is not a dataset (it has no Data tab)")
                data_tab.trigger()
            yield _Until(
                lambda: (
                    center.page() == "data"
                    and panel.current() == (fid, path)
                    and grid.phase not in ("idle", "opening")
                ),
                f"the Data tab to show {path}",
            )
            yield _Until(lambda: _viewport_filled(grid, panel.grid), "the first viewport")
            if fatal:
                raise _Failed(_error_text(fatal[0]))
            if grid.phase != "ready":
                raise _Failed(f"the Data tab is {grid.phase}, not ready")
            errors = grid.tile_errors
            if errors:
                raise _Failed(f"a tile could not be read: {_error_text(errors[0].error)}")
        finally:
            for signal, slot in ((nav.navigationFailed, failed), (grid.fatalError, fatal_error)):
                with contextlib.suppress(RuntimeError, TypeError):
                    signal.disconnect(slot)
        self.shown = (fid, path)
        return f"{int(grid.rows.count):,} rows x {int(grid.layout.count):,} columns"

    def _phase_worker(self) -> _Steps:
        worker = self.services.worker
        yield _Until(
            lambda: (
                worker.state in ("ready", "unavailable", "stopped")
                and (worker.state != "ready" or worker.worker_info is not None)
            ),
            "the background worker to start",
        )
        if worker.state != "ready":
            raise _Failed(f"the background worker is {worker.state}")
        info = worker.worker_info or {}
        pid = info.get("pid") if isinstance(info, dict) else None
        self.worker_pid = pid if isinstance(pid, int) else worker.pid
        modules = info.get("qt_modules") if isinstance(info, dict) else None
        self.worker_qt = [str(m) for m in modules] if isinstance(modules, (list, tuple)) else []
        if self.worker_qt:
            raise _Failed(f"the worker loaded Qt modules: {', '.join(self.worker_qt[:8])}")
        return f"pid {self.worker_pid}"

    def _phase_worker_read(self) -> _Steps:
        from tinyh5.services.grid_jobs import CELL_TEXT_IO_MAX  # noqa: PLC0415
        from tinyh5.services.grid_types import CellRequest  # noqa: PLC0415
        from tinyh5.services.requests import Priority  # noqa: PLC0415
        from tinyh5.services.worker_protocol import WOp  # noqa: PLC0415

        shown = self.shown
        if shown is None:
            raise _Failed("no dataset is shown")
        fid, path = shown
        grid_controller = self.window.grid_panel().controller
        info = grid_controller.info
        shape = tuple(getattr(info, "shape", None) or ())
        if getattr(info, "is_empty", False) or any(int(n) == 0 for n in shape):
            raise _Failed(f"{path} holds no elements")
        index = (0,) * len(shape)
        columns = grid_controller.columns
        spec = columns[0] if columns else None
        member = spec.member if spec is not None else None
        leaf = tuple(spec.member_path) if spec is not None else ()
        # the popover read on the I/O thread: GridService routes stored sizes up to
        # CELL_TEXT_IO_MAX there (a variable-length element counts as 0 here, so it goes too)
        dtype = spec.dtype if spec is not None else getattr(info, "dtype_info", None)
        size = int(getattr(dtype, "size", 0) or 0)
        fixed = not bool(getattr(dtype, "has_vlen", False)) and 0 < size <= CELL_TEXT_IO_MAX
        opened = self.services.browse.file_info(fid)
        if opened is None:
            raise _Failed("the file is no longer open")
        grid = self.services.grid
        io = self.services.io
        answers: dict[str, object] = {}

        def on_cell(value: object) -> None:
            if getattr(value, "view", None) != CELL_VIEW:
                return
            answers["io"] = str(getattr(value, "text", ""))
            release = getattr(value, "release", None)
            if callable(release):
                release()

        def on_failed(failure: object) -> None:
            if getattr(failure, "view", None) == CELL_VIEW and getattr(failure, "op", "") == "cell":
                answers["io_error"] = _error_text(getattr(failure, "error", failure))

        def on_reply(reply: Any) -> None:
            if not reply.ok:
                answers["worker_error"] = _error_text(reply.error)
                return
            value = reply.value
            text = value[0] if isinstance(value, (tuple, list)) and value else value
            answers["worker"] = str(text)

        grid.cellReady.connect(on_cell)
        grid.failed.connect(on_failed)
        try:
            request = CellRequest(
                view=CELL_VIEW,
                gen=io.generation(CELL_VIEW),
                file_id=fid,
                path=path,
                index=index,
                member=member,
                leaf=leaf,
                title="self-test",
                stored_bytes=size if fixed else 0,
            )
            grid.read_cell(request)
            self.services.worker.submit(
                WOp.READ_CELL,
                file_path=opened.path,
                file_key=opened.file_key,
                swmr=opened.is_swmr,
                group=path,
                index=index,
                fields=(member,) if member else (),
                name=".".join(leaf) if member else "",
                priority=Priority.VISIBLE,
                on_reply=on_reply,
            )
            yield _Until(
                lambda: (
                    ("io" in answers or "io_error" in answers)
                    and ("worker" in answers or "worker_error" in answers)
                ),
                "the I/O thread's and the worker's reads of element 0",
            )
        finally:
            for signal, slot in ((grid.cellReady, on_cell), (grid.failed, on_failed)):
                with contextlib.suppress(RuntimeError, TypeError):
                    signal.disconnect(slot)
        problems = [
            f"the {where} read failed: {answers[key]}"
            for where, key in (("I/O thread's", "io_error"), ("worker's", "worker_error"))
            if key in answers
        ]
        if problems:
            raise _Failed("; ".join(problems))
        io_text, worker_text = str(answers["io"]), str(answers["worker"])
        if io_text != worker_text:
            raise _Failed(
                f"element {index} reads {worker_text!r} in the worker but {io_text!r} on the "
                "I/O thread"
            )
        return f"element {index} = {io_text}"

    def _phase_plot(self) -> _Steps:
        window = self.window
        shown = self.shown
        if shown is None:
            raise _Failed("no dataset is shown")
        fid, path = shown
        panel = window.grid_panel()
        grid = panel.controller
        if int(grid.rows.count) > 0 and int(grid.layout.visual_count) > 0:
            visual = grid.layout.visual(0)
            grid.selection.click(0, int(visual) if visual is not None else 0)
        window.activateWindow()
        panel.grid.setFocus()
        action = window.registry.action("plot.plot")
        yield _Until(action.isEnabled, "Plot to be enabled")
        since = time.perf_counter_ns()
        action.trigger()
        plot = window.plot_panel()
        controller = plot.controller
        center = window.center()
        yield _Until(
            lambda: center.page() == "plot" and plot.current() == (fid, path),
            f"the Plot tab to show {path}",
        )
        yield _Until(
            lambda: controller.phase in _PLOT_SETTLED and not plot.sync_pending(),
            "the plot to settle",
        )

        def check_ready() -> None:
            phase = controller.phase
            if phase == "error":
                raise _Failed(f"the plot failed: {_error_text(controller.error)}")
            if phase != "ready":
                reason = getattr(controller, "empty_reason", None)
                raise _Failed(f"the plot is {phase}" + (f": {reason}" if reason else ""))

        check_ready()
        yield _Until(
            lambda: (
                controller.phase != "ready"
                or (not controller.approximate and plot.view is not None)
            ),
            "the exact plot",
        )
        check_ready()

        def painted() -> bool:
            return any(
                part == "plot" and start >= since for part, start, _ms in plot.paint_trace.entries()
            )

        exact_at = time.perf_counter()
        rendered = [False]

        def frame() -> bool:
            if controller.phase != "ready" or painted():
                return True
            if not rendered[0] and time.perf_counter() - exact_at > _FRAME_WAIT_S:
                # a native window that no screen shows (a hidden CI desktop) gets no paint
                # event: render it once, through the same paint code
                rendered[0] = True
                window.grab()
            return painted()

        yield _Until(frame, "a painted plot frame")
        check_ready()
        self.qt_plugins = _loaded_qt_plugins(sys.platform)
        shot = self.args.self_test_shot
        if shot:
            _save_shot(window, Path(shot))
        frames = [ms for part, start, ms in plot.paint_trace.entries() if part == "plot"]
        detail = f"frame {frames[-1]:.1f} ms" if frames else ""
        if rendered[0]:
            detail += " (rendered: no paint event came)"
        return detail + (f", screenshot {shot}" if shot else "")

    def _phase_imports(self) -> str:
        from tinyh5.ui.plot.runtime import WARM_MODULES  # noqa: PLC0415

        walk_errors: list[str] = []
        names = sorted(
            {
                info.name
                for info in pkgutil.walk_packages(
                    tinyh5.__path__, "tinyh5.", onerror=walk_errors.append
                )
            }
        )
        problems: list[str] = []
        absent = [name for name in _WALK_EXPECTED if name not in names]
        if absent:
            problems.append(f"the module walk did not find {', '.join(absent)}")
        if walk_errors:
            problems.append(f"packages that do not import: {', '.join(walk_errors[:5])}")
        failed: list[str] = []
        for name in (*names, *WARM_MODULES):
            try:
                importlib.import_module(name)
            except Exception as exc:
                failed.append(f"{name} ({_describe(exc)})")
        if failed:
            problems.append(f"{len(failed)} modules do not import: {'; '.join(failed[:5])}")
        if problems:
            raise _Failed("; ".join(problems))
        return f"{len(names)} TinyH5 modules, {len(WARM_MODULES)} Qt modules"


def _located(entry: object, file_id: int, path: str) -> bool:
    return (
        entry is not None
        and getattr(entry, "file_id", None) == file_id
        and getattr(entry, "path", None) == path
    )


def _next_pass() -> Callable[[], bool]:
    """A wait that ends at the next poll (the window applies a selection within a pass)."""
    polled = [False]

    def ready() -> bool:
        done = polled[0]
        polled[0] = True
        return done

    return ready


def _viewport_filled(controller: Any, grid: Any) -> bool:
    """The grid's first viewport is filled: every tile it needs is stored or failed (a designed
    state, a value card, no rows or no columns count as filled; a viewport with no size yet
    does not)."""
    if not controller.filled:
        return False
    if (
        controller.phase != "ready"
        or grid.isHidden()
        or controller.rows.count == 0
        or controller.layout.visual_count == 0
    ):
        return True
    return controller.rows.view_px > 0 and controller.cols.view_px > 0 and bool(controller.needed)


def _save_shot(window: Any, path: Path) -> None:
    """The window's ``grab()`` as PNG at ``path`` (through ``<path>.tmp.png``)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.png")
    if not window.grab().save(os.fspath(tmp), _PNG_FORMAT):
        tmp.unlink(missing_ok=True)
        raise _Failed(f"could not save the screenshot {path}")
    os.replace(tmp, path)


def _failed_start(
    args: CliArgs, detail: str, *, started: float, file_path: str, object_path: str, log_file: Path
) -> int:
    """The window could not be built: every phase is reported failed or skipped."""
    results = [PhaseResult("runtime", False, 0.0, detail)]
    results += [PhaseResult(n, False, 0.0, "skipped: runtime failed", True) for n in PHASES[1:]]
    out = sys.stdout
    for result in results:
        if result.skipped:
            _say(f"SKIP {result.name}: runtime failed", out)
        else:
            _say(f"FAIL {result.name} 0 ms: {result.detail}", out)
    if args.self_test_report:
        report: dict[str, object] = {
            "schema": REPORT_SCHEMA,
            "ok": False,
            "version": tinyh5.__version__,
            "frozen": runtime.is_frozen(),
            "executable": sys.executable,
            "platform": sys.platform,
            "machine": platform.machine(),
            "qt_platform": "",
            "malloc_large_cache": os.environ.get(runtime.MALLOC_LARGE_CACHE_ENV),
            "reexec": os.environ.get(runtime.REEXEC_MARK_ENV) == "1",
            "file": file_path,
            "object": object_path,
            "versions": {},
            "phases": [r.to_json() for r in results],
            "worker": {"pid": None, "qt_modules": []},
            "external_env_ok": False,
            "qt_plugins_loaded": [],
            "elapsed_ms": round((time.perf_counter() - started) * 1000.0, 1),
            "log_tail": _log_tail(log_file),
        }
        try:
            _write_json(Path(args.self_test_report), report)
        except (OSError, ValueError) as exc:
            _say(_REPORT_FAILED.format(path=args.self_test_report, error=exc), sys.stderr)
    _say(f"Self-test failed: runtime ({detail}).", out)
    return 1


def run(args: CliArgs, paths: AppPaths) -> int:
    """Run the self-test (``app.main`` with ``--self-test``; logging, the allocator policy and
    the fault log are set up). 0 when every phase passed, 1 when one failed or timed out."""
    started = time.perf_counter()
    sample: SampleFile | None = None
    try:
        try:
            sample = SampleFile()
            sample_path = sample.path()
            sniffed = _sniff(sample_path)  # before the window exists (contract 4.4)
        except Exception as exc:  # a damaged installation: the resources phase says so
            log.warning("the bundled sample file is not available", exc_info=True)
            sample_path = SAMPLE_NAME
            sniffed = _describe(exc)
        request = args.requests[0] if args.requests else None
        file_path = os.path.abspath(request.path if request is not None else sample_path)
        object_path = (request.object_path if request is not None else None) or SAMPLE_OBJECT
        log.info("self-test of %s %s", file_path, object_path)
        for notice in args.notices:  # e.g. "The self-test opens one file; ..."
            log.info("self-test: %s", notice)
        build: Callable[[CliArgs, AppPaths], AppParts] = app_module.build_app
        try:
            parts = build(args, paths)
        except Exception as exc:
            log.exception("the self-test could not build the window")
            detail = f"the window could not be built: {_describe(exc)}"
            return _failed_start(
                args,
                detail,
                started=started,
                file_path=file_path,
                object_path=object_path,
                log_file=paths.log_file,
            )
        test = _SelfTest(
            args, paths, parts, sample_path=sample_path, sniffed=sniffed, started=started
        )
        return test.execute()
    finally:
        if sample is not None:
            sample.close()
