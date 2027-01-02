"""``PlotRuntime``: pyqtgraph imported off the UI thread after the window shows (contract 4.4.1).

Importing pyqtgraph takes 80-140 ms [L1][UX9][TS7]; on the UI thread that is a visible stall,
and at start-up it would delay the first window by about 84 ms [PL3]. So the window starts the
import on the short-lived helper thread ``tinyh5-pgimport`` from a 0 ms timer after its first
show (``MainWindow.showEvent``), and the Plot tab shows its loading state until :attr:`ready`.
Measured with this design: the main thread's largest gap 7.6-8.8 ms, no Qt message from the
import, no QObject created on the helper thread [L1]; quitting while the import runs exits with
code 0 (60 of 60 runs, daemon and non-daemon thread) [CR8].

How the helper thread reports back (rule 25):

* the thread target :func:`_import_pyqtgraph` is a module-level function; it creates no QObject
  and holds only a **weak reference** to the runtime's ``_Bridge`` (a ``QObject`` created on the
  UI thread, parented to the runtime);
* it emits ``_Bridge.imported`` (queued to the UI thread) **under** ``_LOCK``, and only while the
  bridge's key is still in ``_LIVE``: ``_LIVE`` holds a strong reference that the UI thread drops
  under the same lock (when the answer arrives, or when the runtime is destroyed), so the helper
  thread never holds the last reference to the bridge and never emits through a deleted one;
* after pyqtgraph the thread runs what :meth:`PlotRuntime.import_too` was given: the plot panel's
  import of its view's modules. Left to the first plot, that import froze the window for its
  length (with the compiling, on a fresh checkout, 18 ms of a 35 ms build);
* on the UI thread the bridge's slot applies ``pg.setConfigOptions(**PG_CONFIG)`` and emits
  :attr:`PlotRuntime.ready` (or :attr:`PlotRuntime.failed` with the import error).

**PySide types are created on the UI thread first.** PySide 6.9 creates its Python types lazily,
on first use (``PYSIDE6_OPTION_LAZY``), and that creation is not safe against another thread
using the same type: the helper thread's import of pyqtgraph incarnated ``QGradient`` (through
``QConicalGradient``) while the UI thread's ``QPainter.fillRect`` resolved its overloads (one takes
``QGradient.Preset``), and the app crashed with SIGSEGV (2 of 40 launches under load). So
:meth:`PlotRuntime.start` first imports every PySide module pyqtgraph loads and touches every
name in them (:data:`WARM_MODULES`, about 820 names, about 50 ms in all) on the UI thread, in
slices of at most :data:`WARM_SLICE_S` from a 0 ms timer, and only then starts the helper
thread. The ``tinyh5-export`` thread runs only after the runtime is ready, so it finds every
type created too.

This module imports pyqtgraph **inside functions only** (architecture rule R13): at module level
an import here would put the 80-140 ms on whatever thread imports the plot package first.

Thread: UI, except :func:`_import_pyqtgraph` (``tinyh5-pgimport``).
"""

from __future__ import annotations

import functools
import importlib
import itertools
import logging
import threading
import time
import traceback
import weakref
from collections.abc import Callable, Iterator, Mapping
from types import MappingProxyType
from typing import Final

import shiboken6
from PySide6.QtCore import QObject, Qt, QTimer, Signal

from tinyh5.ui.errors import guarded

__all__ = [
    "PG_CONFIG",
    "PG_IMPORT_THREAD",
    "WARM_MODULES",
    "WARM_SLICE_S",
    "PlotRuntime",
    "warm_names",
]

log = logging.getLogger(__name__)

#: pyqtgraph's global options, applied once per runtime on the UI thread when it becomes ready
#: (rule 27): no OpenGL [PL1], no antialiasing by default [PL6], NumPy row-major images for the
#: density grid [PL22], and at most 60 mouse moves per second (one per frame: every crosshair
#: move repaints the curves, up to 18.8 ms [UX11]; pyqtgraph's default is 100).
PG_CONFIG: Final[Mapping[str, object]] = MappingProxyType(
    {"useOpenGL": False, "antialias": False, "imageAxisOrder": "row-major", "mouseRateLimit": 60}
)
#: Name of the helper thread that imports pyqtgraph.
PG_IMPORT_THREAD: Final = "tinyh5-pgimport"
#: Every PySide module importing pyqtgraph (and its exporters) loads; all their types are created
#: on the UI thread before the helper thread starts (see the module docstring).
WARM_MODULES: Final = (
    "PySide6.QtCore",
    "PySide6.QtGui",
    "PySide6.QtWidgets",
    "PySide6.QtSvg",
    "PySide6.QtOpenGL",
    "PySide6.QtOpenGLWidgets",
    "PySide6.QtTest",
)
#: The longest one warm-up slice may run on the UI thread, in seconds.
WARM_SLICE_S: Final = 0.004


def warm_names() -> Iterator[None]:
    """UI thread: import each of :data:`WARM_MODULES` and touch every name in it, one name per
    step, so that PySide creates each lazy type (with its enums) on this thread."""
    for module_name in WARM_MODULES:
        try:
            module = importlib.import_module(module_name)
        except ImportError:  # the helper thread's import reports a broken installation
            log.warning("cannot import %s before pyqtgraph", module_name, exc_info=True)
            continue
        yield
        for name in dir(module):
            try:
                getattr(module, name, None)
            except Exception:  # one odd attribute must not keep the import from starting
                log.debug("touching %s.%s failed", module_name, name, exc_info=True)
            yield


#: Guards every emission from the helper thread and every change of ``_LIVE``.
_LOCK: Final = threading.Lock()
#: Bridges a running import may still report through, by key: a strong reference held for the
#: helper thread, dropped only on the UI thread under ``_LOCK``.
_LIVE: dict[int, _Bridge] = {}
_KEYS: Final = itertools.count(1)


class _Bridge(QObject):
    """Carries the helper thread's answer to the UI thread (child of its ``PlotRuntime``)."""

    imported = Signal(object)  # None, or the text of the import error


def _import_pyqtgraph(
    key: int, bridge_ref: weakref.ref[_Bridge], *more: Callable[[], object]
) -> None:
    """``tinyh5-pgimport``: import pyqtgraph, call ``more`` (further imports that need it), then
    report through the bridge.

    Creates no QObject and touches no widget. The bridge is dereferenced only under ``_LOCK``
    while ``_LIVE`` still holds it (so this thread never drops the last reference) and the local
    reference is released before the lock is."""
    error: str | None = None
    try:
        import pyqtgraph  # noqa: F401, PLC0415  (R13: inside a function, on this thread)

        for load in more:
            load()
    except BaseException as exc:  # always answered: the Plot tab must not wait forever (4.6)
        error = "".join(traceback.format_exception(exc)).rstrip()
    with _LOCK:
        if key not in _LIVE:  # the runtime is gone
            return
        bridge = bridge_ref()
        try:
            if bridge is not None and shiboken6.isValid(bridge):
                bridge.imported.emit(error)
        finally:
            del bridge


def _forget(key: int, *_args: object) -> None:
    """UI thread: the runtime was destroyed; drop its bridge's ``_LIVE`` entry."""
    with _LOCK:
        _LIVE.pop(key, None)


class PlotRuntime(QObject):
    """pyqtgraph for one window: :meth:`start` imports it on ``tinyh5-pgimport`` once; when it
    is imported and configured, :attr:`ready` is emitted (once). :meth:`ensure_ready` does the
    same synchronously on the calling thread (tests and scripts).

    The parent is the ``MainWindow`` (rule 25). Thread: UI."""

    ready = Signal()
    #: The import failed: the Plot tab shows "Cannot show plots" (4.6) with this detail.
    failed = Signal(str)

    def __init__(self, parent: QObject) -> None:
        super().__init__(parent)
        self._key = next(_KEYS)
        self._bridge = _Bridge(self)
        self._bridge.imported.connect(self._on_imported, Qt.ConnectionType.QueuedConnection)
        self._ready = False
        self._started = False
        self._error: str | None = None
        self._thread: threading.Thread | None = None
        self._warm: Iterator[None] | None = None
        self._warm_timer: QTimer | None = None
        self._more: list[Callable[[], object]] = []
        self.destroyed.connect(functools.partial(_forget, self._key))

    # -- public ------------------------------------------------------------------------------
    def import_too(self, load: Callable[[], object]) -> None:
        """``load`` imports modules that need pyqtgraph: it runs right after pyqtgraph's own
        import, on the same thread, and :attr:`ready` waits for it; its error is reported as the
        import's is. A module-level function: the helper thread must hold no widget. Call it
        before :meth:`start`; a runtime that is ready already never calls it."""
        self._more.append(load)

    def start(self) -> None:
        """Start importing pyqtgraph on ``tinyh5-pgimport``; idempotent (a second call, or a
        call after :meth:`ensure_ready`, does nothing). The answer arrives as :attr:`ready`
        or :attr:`failed` on the UI thread."""
        if self._started or self._ready:
            return
        self._started = True
        self._warm = warm_names()
        timer = QTimer(self)
        timer.setInterval(0)
        timer.timeout.connect(self._warm_step)
        self._warm_timer = timer
        timer.start()

    @guarded
    def _warm_step(self) -> None:
        """UI thread: one warm-up slice; after the last one, start the helper thread."""
        warm = self._warm
        if warm is not None:
            deadline = time.perf_counter() + WARM_SLICE_S
            for _ in warm:
                if time.perf_counter() >= deadline:
                    return
        self._warm = None
        timer = self._warm_timer
        self._warm_timer = None
        if timer is not None:
            timer.stop()
            timer.deleteLater()
        if self._ready:  # ensure_ready() ran meanwhile
            return
        self._start_thread()

    def _start_thread(self) -> None:
        with _LOCK:
            _LIVE[self._key] = self._bridge
        thread = threading.Thread(
            target=_import_pyqtgraph,
            args=(self._key, weakref.ref(self._bridge), *self._more),
            name=PG_IMPORT_THREAD,
            daemon=True,  # quitting during the import exits cleanly [CR8]
        )
        self._thread = thread
        thread.start()

    @property
    def is_ready(self) -> bool:
        """pyqtgraph is imported and configured (:attr:`ready` was emitted)."""
        return self._ready

    @property
    def error(self) -> str | None:
        """The text of the last import failure (what :attr:`failed` carried), else None."""
        return self._error

    def ensure_ready(self) -> None:
        """Tests and scripts: import pyqtgraph on the calling thread, configure it and emit
        :attr:`ready` (once per runtime). A failed import emits :attr:`failed` and raises.

        On the UI thread of a running application this would stall it for the import (94-101
        ms [UX9]); the window uses :meth:`start`."""
        if self._ready:
            return
        try:
            import pyqtgraph  # noqa: F401, PLC0415  (R13: inside a function)

            for load in self._more:
                load()
            self._configure()
        except Exception as exc:
            self._fail("".join(traceback.format_exception(exc)).rstrip())
            raise

    # -- internals ---------------------------------------------------------------------------
    @guarded
    def _on_imported(self, error: object) -> None:
        """UI thread: the helper thread's answer."""
        with _LOCK:
            _LIVE.pop(self._key, None)
        self._thread = None
        if self._ready:  # ensure_ready() ran meanwhile
            return
        if error is not None:
            self._fail(str(error))
            return
        try:
            self._configure()
        except Exception as exc:
            self._fail("".join(traceback.format_exception(exc)).rstrip())

    def _configure(self) -> None:
        import pyqtgraph as pg  # noqa: PLC0415  (R13: inside a function; already imported)

        pg.setConfigOptions(**PG_CONFIG)
        self._ready = True
        self._error = None
        self.ready.emit()

    def _fail(self, text: str) -> None:
        self._error = text
        # start() may try again, once no import thread of this runtime is still running (its
        # answer would otherwise find the bridge unregistered and be lost)
        self._started = self._thread is not None and self._thread.is_alive()
        # WARNING, not ERROR: a broken installation is not a bug of TinyH5, and the Plot tab
        # shows it in its designed state "Cannot show plots" with this text as the details.
        log.warning("pyqtgraph could not be loaded, so plots cannot be shown:\n%s", text)
        self.failed.emit(text)
