"""``PlotRuntime``: pyqtgraph imported on ``tinyh5-pgimport`` (contract 4.4.1, 8.2) [L1][CR8].

Every case runs in a fresh child process (``python -m tests.ui.test_plot_runtime --child CASE``,
offscreen): the other plot test modules import pyqtgraph when pytest collects them, and a test
of the import tests nothing once it is imported [R2-72].

* ``start``: after a window has painted, ``start()`` (twice) imports pyqtgraph on one
  ``tinyh5-pgimport`` thread and emits ``ready`` once, on the UI thread; no QObject lives on
  another thread afterwards (gc walk as in [L1]); ``pg.getConfigOption`` equals ``PG_CONFIG``.
  The import time and the UI thread's largest gap during it are reported.
* ``ensure``: ``ensure_ready()`` imports synchronously and emits ``ready`` before it returns,
  once; ``start()`` afterwards does nothing; a second runtime still becomes ready.
* ``ensure_while_importing``: ``ensure_ready()`` right after ``start()`` waits for the helper
  thread's import and emits ``ready`` once; the helper's later answer emits nothing more.
* ``fail``: an import that fails (a patched finder) emits ``failed`` with the error text, and
  ``ensure_ready()`` raises; once the import works, ``start()`` succeeds. ``fail_exit``: even a
  ``SystemExit`` from the import is answered with ``failed``.
* ``config_fail``: pyqtgraph imports but refuses ``PG_CONFIG``: ``failed`` from both
  ``start()`` and ``ensure_ready()`` (which raises), never ``ready``.
* ``import_too``: what the plot panel gives ``import_too`` runs on the helper thread after
  pyqtgraph and before ``ready``: the view's modules are loaded then, and no QObject lives on
  another thread. ``import_too_fail``: its error is reported as the import's.
* ``destroyed``: the runtime's parent deleted while the import runs: nothing is emitted, no
  bridge is left registered, the process exits cleanly.
* ``quit``: the application quits while the import runs: exit code 0 [CR8].
* ``imports``: the plot modules without pyqtgraph (``runtime``, ``model``, ``theme``) and the
  test driver import no pyqtgraph module (rule 26).
"""

from __future__ import annotations

import argparse
import gc
import importlib.abc
import json
import os
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from typing import Any

import pytest

pytestmark = pytest.mark.gui

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CHILD_TIMEOUT_S = 120
#: Waits inside a child (the import took 80-140 ms [L1]; far more under load).
WAIT_MS = 30_000
SIMULATED = "simulated: pyqtgraph cannot be loaded"


def run_child(case: str) -> tuple[int, dict[str, Any], str]:
    env = dict(os.environ)
    env["QT_QPA_PLATFORM"] = "offscreen"
    env.pop("QT_SCALE_FACTOR", None)
    done = subprocess.run(
        [sys.executable, "-m", "tests.ui.test_plot_runtime", "--child", case],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        timeout=CHILD_TIMEOUT_S,
        check=False,
    )
    lines = [line for line in done.stdout.splitlines() if line.startswith("{")]
    result: dict[str, Any] = json.loads(lines[-1]) if lines else {}
    return done.returncode, result, done.stderr


def child_result(case: str) -> dict[str, Any]:
    code, result, err = run_child(case)
    assert code == 0, err[-4000:]
    assert result, err[-4000:]
    return result


# ============================================================================== tests
def test_start_imports_on_the_helper_thread_and_emits_ready_once(
    record_property: Any,
) -> None:
    r = child_result("start")
    assert r["imported_before_start"] is False
    assert r["import_threads"] == ["tinyh5-pgimport"]
    assert r["ready"] == 1
    assert r["ready_on_ui_thread"] is True
    assert r["failed"] == []
    assert r["is_ready"] is True
    assert r["foreign_qobjects"] == []
    assert r["config_matches"] is True
    assert r["live_bridges"] == 0
    assert r["pgimport_threads_left"] == 0
    record_property("pg_import_ms", r["import_ms"])
    record_property("ui_max_gap_ms", r["max_gap_ms"])


def test_ensure_ready_imports_synchronously() -> None:
    r = child_result("ensure")
    assert r["imported_before"] is False
    assert r["ready_after_call"] == 1
    assert r["is_ready"] is True
    assert r["config_matches"] is True
    assert r["ready_after_start_and_second_call"] == 1
    assert r["helper_started_after_ready"] is False
    assert r["second_runtime_ready"] == 1


def test_ensure_ready_while_the_helper_imports() -> None:
    r = child_result("ensure_while_importing")
    assert r["helper_running"] is True
    assert r["ready_after_call"] == 1
    assert r["ready_after_answer"] == 1
    assert r["failed"] == []
    assert r["live_bridges"] == 0
    assert r["pgimport_threads_left"] == 0


def test_an_import_failure_emits_failed_with_the_error_text() -> None:
    r = child_result("fail")
    assert r["ready"] == 0
    assert len(r["failed"]) == 1
    assert "ImportError" in r["failed"][0]
    assert SIMULATED in r["failed"][0]
    assert r["error"] == r["failed"][0]
    assert r["is_ready"] is False
    assert r["ensure_raised"] == "ImportError"
    assert len(r["failed_after_ensure"]) == 2
    assert r["retry_ready"] == 1
    assert r["retry_error"] is None
    assert r["live_bridges"] == 0


def test_any_exception_of_the_import_is_answered() -> None:
    """Even a ``SystemExit`` from the import reaches the UI as ``failed``: the Plot tab never
    waits forever."""
    r = child_result("fail_exit")
    assert r["ready"] == 0
    assert len(r["failed"]) == 1
    assert "SystemExit" in r["failed"][0]
    assert r["live_bridges"] == 0


def test_a_configuration_failure_emits_failed() -> None:
    r = child_result("config_fail")
    assert r["ready"] == 0
    assert r["is_ready"] is False
    assert len(r["failed"]) == 2
    assert all("refused" in text for text in r["failed"])
    assert r["ensure_raised"] == "RuntimeError"
    assert r["live_bridges"] == 0


def test_the_view_modules_are_imported_on_the_helper_thread() -> None:
    r = child_result("import_too")
    assert r["loaded_before"] == []
    assert r["threads"] == ["tinyh5-pgimport"]
    assert r["pyqtgraph_was_imported"] is True
    assert r["ready"] == 1
    assert r["failed"] == []
    assert r["loaded_at_ready"] == [
        "tinyh5.ui.plot.axes",
        "tinyh5.ui.plot.items",
        "tinyh5.ui.plot.view",
        "tinyh5.ui.plot.viewbox",
    ]
    assert r["foreign_qobjects"] == []
    assert r["view_built"] is True


def test_an_error_of_a_further_import_emits_failed() -> None:
    r = child_result("import_too_fail")
    assert r["ready"] == 0
    assert len(r["failed"]) == 2  # start(), then ensure_ready()
    assert all("simulated: no view" in text for text in r["failed"])
    assert r["ensure_raised"] == "ImportError"
    assert r["is_ready"] is False
    assert r["live_bridges"] == 0


def test_deleting_the_runtime_during_the_import_is_safe() -> None:
    r = child_result("destroyed")
    assert r["thread_was_running"] is True
    assert r["thread_finished"] is True
    assert r["ready"] == 0
    assert r["failed"] == 0
    assert r["live_bridges"] == 0


def test_the_pyqtgraph_free_plot_modules_never_import_it() -> None:
    """Rule 26: importing ``runtime``, ``model`` and ``theme`` (and the test driver) leaves
    pyqtgraph unimported, so building a window costs no import and takes no import lock."""
    r = child_result("imports")
    assert r["pyqtgraph_imported"] is False
    assert r["modules"] == [
        "tests.ui.plotdriver",
        "tinyh5.ui.plot.model",
        "tinyh5.ui.plot.runtime",
        "tinyh5.ui.plot.theme",
    ]


def test_pyside_types_are_created_on_the_ui_thread_before_the_import() -> None:
    """Regression: the helper thread's import created PySide's lazy ``QGradient`` while the UI
    thread painted with ``QPainter.fillRect`` and the app crashed (SIGSEGV, 2 of 40 launches
    under load). ``start()`` now warms every PySide module pyqtgraph loads on the UI thread, in
    short slices, before the helper thread starts."""
    r = child_result("warm")
    assert r["started_synchronously"] is False
    assert r["thread_started"] is True
    assert r["warm_modules_loaded"] is True
    assert r["unlisted"] == []
    assert r["ready"] is True
    assert r["max_slice_ms"] < 50  # slices of about 4 ms; generous for a loaded CI machine


def test_quitting_during_the_import_exits_cleanly() -> None:
    code, result, err = run_child("quit")
    assert code == 0, err[-4000:]
    assert result["quit_while_importing"] is True


# ============================================================================== the child
def _app() -> Any:
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication(sys.argv[:1])


def _loop_until(condition: Callable[[], bool], timeout_ms: int = WAIT_MS) -> bool:
    """Run the event loop until ``condition()`` holds or ``timeout_ms`` passes."""
    from PySide6.QtCore import QEventLoop, QTimer

    if condition():
        return True
    loop = QEventLoop()
    poll = QTimer()
    poll.setInterval(2)
    poll.timeout.connect(lambda: loop.quit() if condition() else None)
    QTimer.singleShot(timeout_ms, loop.quit)
    poll.start()
    loop.exec()
    poll.stop()
    return condition()


def _pump(ms: int) -> None:
    from PySide6.QtCore import QEventLoop, QTimer

    loop = QEventLoop()
    QTimer.singleShot(ms, loop.quit)
    loop.exec()


def _painted_window() -> Any:
    """A window with text that has painted (fonts initialised), as after the first show."""
    from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget

    win = QWidget()
    layout = QVBoxLayout(win)
    for i in range(5):
        layout.addWidget(QLabel(f"warm-up label {i} 0123456789"))
    win.resize(640, 480)
    win.show()
    win.grab()
    return win


def _qobjects() -> list[Any]:
    import shiboken6
    from PySide6.QtCore import QObject

    return [o for o in gc.get_objects() if isinstance(o, QObject) and shiboken6.isValid(o)]


def _config_matches() -> bool:
    import pyqtgraph as pg

    from tinyh5.ui.plot.runtime import PG_CONFIG

    return all(pg.getConfigOption(k) == v for k, v in PG_CONFIG.items())


def _pgimport_threads() -> int:
    return sum(1 for t in threading.enumerate() if t.name == "tinyh5-pgimport")


def case_start() -> dict[str, Any]:
    from PySide6.QtCore import QThread, QTimer

    from tinyh5.services.runtime import configure_runtime
    from tinyh5.ui.plot import runtime as rt

    configure_runtime()  # the application's 1 ms switch interval
    app = _app()
    imported_before = "pyqtgraph" in sys.modules
    win = _painted_window()
    main = QThread.currentThread()
    threads: list[str] = []
    original = rt._import_pyqtgraph

    def spy(key: int, bridge_ref: Any, *more: Callable[[], object]) -> None:
        threads.append(threading.current_thread().name)
        original(key, bridge_ref, *more)

    rt._import_pyqtgraph = spy  # start() looks the target up when it runs
    runtime = rt.PlotRuntime(win)
    ready: list[bool] = []
    failed: list[str] = []
    runtime.ready.connect(
        lambda: ready.append(threading.current_thread() is threading.main_thread())
    )
    runtime.failed.connect(failed.append)
    gaps: list[float] = []
    last = [time.perf_counter()]

    def tick() -> None:
        now = time.perf_counter()
        gaps.append((now - last[0]) * 1e3)
        last[0] = now

    ticker = QTimer()
    ticker.setInterval(1)
    ticker.timeout.connect(tick)
    ticker.start()
    t0 = time.perf_counter()
    QTimer.singleShot(0, runtime.start)
    QTimer.singleShot(0, runtime.start)  # idempotent
    _loop_until(lambda: bool(ready or failed))
    import_ms = (time.perf_counter() - t0) * 1e3
    ticker.stop()
    _pump(100)  # a second ready would arrive here
    _loop_until(lambda: _pgimport_threads() == 0, 5_000)
    foreign = [type(o).__name__ for o in _qobjects() if o.thread() is not main]
    result = {
        "imported_before_start": imported_before,
        "import_threads": threads,
        "ready": len(ready),
        "ready_on_ui_thread": all(ready),
        "failed": failed,
        "is_ready": runtime.is_ready,
        "foreign_qobjects": foreign,
        "config_matches": _config_matches() if ready else False,
        "live_bridges": len(rt._LIVE),
        "pgimport_threads_left": _pgimport_threads(),
        "import_ms": round(import_ms, 1),
        "max_gap_ms": round(max(gaps[1:]) if len(gaps) > 1 else 0.0, 2),
    }
    win.deleteLater()
    _pump(10)
    del app
    return result


def case_ensure() -> dict[str, Any]:
    from PySide6.QtCore import QObject

    from tinyh5.ui.plot.runtime import PlotRuntime

    app = _app()
    holder = QObject()
    imported_before = "pyqtgraph" in sys.modules
    runtime = PlotRuntime(holder)
    ready: list[int] = []
    runtime.ready.connect(lambda: ready.append(1))
    runtime.ensure_ready()
    ready_after_call = len(ready)
    is_ready = runtime.is_ready
    config = _config_matches()
    runtime.start()
    helper_started = _pgimport_threads() > 0
    runtime.ensure_ready()
    _pump(100)
    second = PlotRuntime(holder)
    second_ready: list[int] = []
    second.ready.connect(lambda: second_ready.append(1))
    second.start()
    _loop_until(lambda: bool(second_ready))
    _pump(50)
    result = {
        "imported_before": imported_before,
        "ready_after_call": ready_after_call,
        "is_ready": is_ready,
        "config_matches": config,
        "ready_after_start_and_second_call": len(ready),
        "helper_started_after_ready": helper_started,
        "second_runtime_ready": len(second_ready),
    }
    holder.deleteLater()
    _pump(10)
    del app
    return result


def case_ensure_while_importing() -> dict[str, Any]:
    from PySide6.QtCore import QObject

    from tinyh5.ui.plot import runtime as rt

    app = _app()
    holder = QObject()
    runtime = rt.PlotRuntime(holder)
    ready: list[int] = []
    failed: list[str] = []
    runtime.ready.connect(lambda: ready.append(1))
    runtime.failed.connect(failed.append)
    runtime.start()
    _loop_until(lambda: runtime._thread is not None, 5_000)  # after the UI-thread warm-up
    running = _pgimport_threads() > 0
    runtime.ensure_ready()  # waits on the import the helper thread is running
    ready_after_call = len(ready)
    _loop_until(lambda: _pgimport_threads() == 0 and not rt._LIVE, 10_000)
    _pump(100)  # the helper's queued answer is handled here
    result = {
        "helper_running": running,
        "ready_after_call": ready_after_call,
        "ready_after_answer": len(ready),
        "failed": failed,
        "live_bridges": len(rt._LIVE),
        "pgimport_threads_left": _pgimport_threads(),
    }
    holder.deleteLater()
    _pump(10)
    del app
    return result


def _view_modules() -> list[str]:
    names = ("axes", "items", "view", "viewbox")
    return [m for m in (f"tinyh5.ui.plot.{n}" for n in names) if m in sys.modules]


def case_import_too() -> dict[str, Any]:
    from PySide6.QtCore import QThread

    from tinyh5.ui.plot import panel
    from tinyh5.ui.plot import runtime as rt
    from tinyh5.ui.plot.theme import PlotTheme
    from tinyh5.ui.theme.tokens import LIGHT

    app = _app()
    win = _painted_window()
    main = QThread.currentThread()
    threads: list[str] = []
    with_pyqtgraph: list[bool] = []
    runtime = rt.PlotRuntime(win)

    def load() -> None:
        threads.append(threading.current_thread().name)
        with_pyqtgraph.append("pyqtgraph" in sys.modules)
        panel._import_view()

    runtime.import_too(load)
    at_ready: list[list[str]] = []
    failed: list[str] = []
    runtime.ready.connect(lambda: at_ready.append(_view_modules()))
    runtime.failed.connect(failed.append)
    before = _view_modules()
    runtime.start()
    _loop_until(lambda: bool(at_ready or failed))
    _loop_until(lambda: _pgimport_threads() == 0, 5_000)
    foreign = [type(o).__name__ for o in _qobjects() if o.thread() is not main]
    from tinyh5.ui.grid.controller import PaintTrace
    from tinyh5.ui.plot.view import PlotView

    view = PlotView(PlotTheme.from_tokens(LIGHT, dark=False), PaintTrace(), win)
    view.resize(300, 200)
    view.show()
    view.grab()
    result = {
        "loaded_before": before,
        "threads": threads,
        "pyqtgraph_was_imported": all(with_pyqtgraph),
        "ready": len(at_ready),
        "failed": failed,
        "loaded_at_ready": at_ready[0] if at_ready else [],
        "foreign_qobjects": foreign,
        "view_built": view.isVisible(),
    }
    win.deleteLater()
    _pump(10)
    del app
    return result


def case_import_too_fail() -> dict[str, Any]:
    from PySide6.QtCore import QObject

    from tinyh5.ui.plot import runtime as rt

    app = _app()
    holder = QObject()
    runtime = rt.PlotRuntime(holder)

    def load() -> None:
        raise ImportError("simulated: no view")

    runtime.import_too(load)
    ready: list[int] = []
    failed: list[str] = []
    runtime.ready.connect(lambda: ready.append(1))
    runtime.failed.connect(failed.append)
    runtime.start()
    _loop_until(lambda: bool(ready or failed))
    raised = None
    try:
        runtime.ensure_ready()
    except ImportError as exc:
        raised = type(exc).__name__
    result = {
        "ready": len(ready),
        "failed": failed,
        "ensure_raised": raised,
        "is_ready": runtime.is_ready,
        "live_bridges": len(rt._LIVE),
    }
    holder.deleteLater()
    _pump(10)
    del app
    return result


class _RefusePyqtgraph(importlib.abc.MetaPathFinder):
    """An import of pyqtgraph fails, as in a broken installation."""

    def find_spec(self, name: str, path: Any = None, target: Any = None) -> None:
        del path, target
        if name == "pyqtgraph" or name.startswith("pyqtgraph."):
            raise ImportError(SIMULATED)


def case_fail() -> dict[str, Any]:
    from PySide6.QtCore import QObject

    from tinyh5.ui.plot import runtime as rt

    app = _app()
    refuse = _RefusePyqtgraph()
    sys.meta_path.insert(0, refuse)
    holder = QObject()
    runtime = rt.PlotRuntime(holder)
    ready: list[int] = []
    failed: list[str] = []
    runtime.ready.connect(lambda: ready.append(1))
    runtime.failed.connect(failed.append)
    runtime.start()
    _loop_until(lambda: bool(ready or failed))
    _loop_until(lambda: _pgimport_threads() == 0, 5_000)
    first_failed = list(failed)
    error = runtime.error
    is_ready = runtime.is_ready
    raised = None
    try:
        runtime.ensure_ready()
    except ImportError as exc:
        raised = type(exc).__name__
    failed_after_ensure = list(failed)
    sys.meta_path.remove(refuse)
    runtime.start()  # the import works now
    _loop_until(lambda: bool(ready))
    result = {
        "ready": 0 if first_failed else len(ready),
        "failed": first_failed,
        "error": error,
        "is_ready": is_ready,
        "ensure_raised": raised,
        "failed_after_ensure": failed_after_ensure,
        "retry_ready": len(ready),
        "retry_error": runtime.error,
        "live_bridges": len(rt._LIVE),
    }
    holder.deleteLater()
    _pump(10)
    del app
    return result


class _ExitOnPyqtgraph(importlib.abc.MetaPathFinder):
    """An import of pyqtgraph raises ``SystemExit`` (not an ``Exception``)."""

    def find_spec(self, name: str, path: Any = None, target: Any = None) -> None:
        del path, target
        if name == "pyqtgraph":
            raise SystemExit(SIMULATED)


def case_fail_exit() -> dict[str, Any]:
    from PySide6.QtCore import QObject

    from tinyh5.ui.plot import runtime as rt

    app = _app()
    sys.meta_path.insert(0, _ExitOnPyqtgraph())
    holder = QObject()
    runtime = rt.PlotRuntime(holder)
    ready: list[int] = []
    failed: list[str] = []
    runtime.ready.connect(lambda: ready.append(1))
    runtime.failed.connect(failed.append)
    runtime.start()
    _loop_until(lambda: bool(ready or failed))
    _loop_until(lambda: _pgimport_threads() == 0, 5_000)
    result = {"ready": len(ready), "failed": failed, "live_bridges": len(rt._LIVE)}
    holder.deleteLater()
    _pump(10)
    del app
    return result


def case_config_fail() -> dict[str, Any]:
    import pyqtgraph as pg
    from PySide6.QtCore import QObject

    from tinyh5.ui.plot import runtime as rt

    def refuse(**_opts: object) -> None:
        raise RuntimeError("configuration refused")

    pg.setConfigOptions = refuse
    app = _app()
    holder = QObject()
    runtime = rt.PlotRuntime(holder)
    ready: list[int] = []
    failed: list[str] = []
    runtime.ready.connect(lambda: ready.append(1))
    runtime.failed.connect(failed.append)
    runtime.start()
    _loop_until(lambda: bool(ready or failed))
    _loop_until(lambda: _pgimport_threads() == 0, 5_000)
    raised = None
    try:
        runtime.ensure_ready()
    except RuntimeError as exc:
        raised = type(exc).__name__
    result = {
        "ready": len(ready),
        "is_ready": runtime.is_ready,
        "failed": failed,
        "ensure_raised": raised,
        "live_bridges": len(rt._LIVE),
    }
    holder.deleteLater()
    _pump(10)
    del app
    return result


def case_destroyed() -> dict[str, Any]:
    import shiboken6
    from PySide6.QtCore import QObject

    from tinyh5.ui.plot import runtime as rt

    app = _app()
    holder = QObject()
    runtime = rt.PlotRuntime(holder)
    counts = {"ready": 0, "failed": 0}
    runtime.ready.connect(lambda: counts.__setitem__("ready", counts["ready"] + 1))
    runtime.failed.connect(lambda _t: counts.__setitem__("failed", counts["failed"] + 1))
    runtime.start()
    for _ in range(5_000):  # the helper thread starts after the UI-thread warm-up
        if runtime._thread is not None:
            break
        _pump(1)
    thread = runtime._thread
    running = thread is not None and thread.is_alive()
    shiboken6.delete(holder)  # deletes the runtime and its bridge on this (UI) thread
    del runtime
    finished = _loop_until(lambda: thread is None or not thread.is_alive())
    _pump(100)  # a queued answer to the deleted bridge would arrive here
    result = {
        "thread_was_running": running,
        "thread_finished": finished,
        "ready": counts["ready"],
        "failed": counts["failed"],
        "live_bridges": len(rt._LIVE),
    }
    del app
    return result


def case_quit() -> dict[str, Any]:
    from PySide6.QtCore import QObject, QTimer

    from tinyh5.ui.plot.runtime import PlotRuntime

    app = _app()
    holder = QObject()
    runtime = PlotRuntime(holder)
    state = {"importing": False}

    def quit_once_importing() -> None:
        # the helper thread starts after the UI-thread warm-up; quit as soon as it runs
        if runtime._thread is None:
            return
        state["importing"] = _pgimport_threads() > 0
        app.quit()

    poll = QTimer(holder)
    poll.setInterval(0)
    poll.timeout.connect(quit_once_importing)
    QTimer.singleShot(0, runtime.start)
    poll.start()
    app.exec()
    return {"quit_while_importing": state["importing"]}


def case_warm() -> dict[str, Any]:
    """Every PySide module pyqtgraph (and its exporters) loads is warmed on the UI thread first,
    and the helper thread starts only after the warm-up (the lazy-type race, runtime docstring)."""
    from PySide6.QtCore import QObject

    from tinyh5.ui.plot import runtime as rt

    app = _app()
    holder = QObject()
    runtime = rt.PlotRuntime(holder)
    runtime.start()
    started_synchronously = runtime._thread is not None
    gaps: list[float] = []
    last = time.perf_counter()
    deadline = last + 10.0
    while runtime._thread is None and time.perf_counter() < deadline:
        app.processEvents()
        now = time.perf_counter()
        gaps.append(now - last)
        last = now
    warmed = {m for m in sys.modules if m.startswith("PySide6.")}
    _loop_until(lambda: runtime.is_ready, 10_000)
    import pyqtgraph.exporters  # noqa: F401  (the export path loads these too)

    loaded = {m for m in sys.modules if m.startswith("PySide6.")}
    result = {
        "started_synchronously": started_synchronously,
        "thread_started": runtime._thread is not None or runtime.is_ready,
        "unlisted": sorted(m for m in loaded - warmed if m not in rt.WARM_MODULES),
        "warm_modules_loaded": all(m in warmed for m in rt.WARM_MODULES),
        "max_slice_ms": round(1000 * max(gaps, default=0.0), 2),
        "ready": runtime.is_ready,
    }
    holder.deleteLater()
    _pump(10)
    del app
    return result


def case_imports() -> dict[str, Any]:
    import importlib

    names = (
        "tests.ui.plotdriver",
        "tinyh5.ui.plot.model",
        "tinyh5.ui.plot.runtime",
        "tinyh5.ui.plot.theme",
    )
    for name in names:
        importlib.import_module(name)
    loaded = [m for m in sys.modules if m == "pyqtgraph" or m.startswith("pyqtgraph.")]
    return {
        "pyqtgraph_imported": bool(loaded),
        "modules": sorted(n for n in names if n in sys.modules),
    }


CASES: dict[str, Callable[[], dict[str, Any]]] = {
    "start": case_start,
    "ensure": case_ensure,
    "ensure_while_importing": case_ensure_while_importing,
    "fail": case_fail,
    "fail_exit": case_fail_exit,
    "config_fail": case_config_fail,
    "import_too": case_import_too,
    "import_too_fail": case_import_too_fail,
    "destroyed": case_destroyed,
    "quit": case_quit,
    "imports": case_imports,
    "warm": case_warm,
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--child", required=True, choices=sorted(CASES))
    args = parser.parse_args(argv)
    if "pyqtgraph" in sys.modules:  # the point of a fresh process
        raise SystemExit("pyqtgraph was imported before the case started")
    result = CASES[args.child]()
    sys.stdout.write(json.dumps(result) + "\n")
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
