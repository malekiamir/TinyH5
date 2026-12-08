"""Measure TinyH5's Milestone 2 (Browse) targets in the real application and write them, with
the machine description and the method, to the Milestone 2 section of ``docs/PERFORMANCE.md``.

    uv run python scripts/measure_m2.py                          # ci fixtures, offscreen
    uv run python scripts/measure_m2.py --wide-2m DIR/wide_group.h5 --native

Every part runs in a process of its own (``--part NAME``, internal) on the real services and
window: ``app.build_services`` (thread-mode I/O service, real worker process, stat probe) and
``MainWindow`` on the offscreen Qt platform unless ``--native``'s part, which uses the platform's
own plugin (cocoa on macOS) and shows a window for under a minute. Timestamps come from
the application's own signals and from the tree view's paint (``FlatTreeView.paintEvent`` calls
``FlatTreeModel.rows_painted`` after the base paint; the script wraps that call), so "painted"
means the rows were drawn, not only inserted.

Parts (8.4 and 8.3 of the Milestone 2 contract):

* ``open``: request to root rows painted, per fixture (and the 2,000,004-link file).
* ``wide2m``: expand ``/wide`` of the 2,000,004-link file to first page painted, then the badges
  of one screen, at the default metadata-cache ceiling (the cap is raised for the 44 MiB local
  heap, badges on the I/O thread) and at a 32 MiB ceiling (the heap cannot fit: badges in the
  worker).
* ``worker``: worker count, deep page and locate in the 2,000,004-link group; storage size of a
  400,000-chunk dataset; a 1,000,000-element variable-length attribute (round trip and the
  child's own time).
* ``ui``: theme switch, filter slices over 300,000 loaded names, page inserts at growing loaded
  sizes, type-ahead keystrokes, tree paint cost.
* ``scenarios``: the responsiveness scenarios R1-R7 and R9 under a 5 ms watchdog.
* ``l1``: the L1 sequence on the 2,000,004-link file, at the default ceiling and at 32 MiB.
* ``startup``: ``python -m tinyh5 FILE`` to "event loop running", ``--version``.
* ``native`` (``--native``): paint cost, theme switch and timer lateness (visible, then
  minimized: App Nap) with the platform plugin.

Each number is the median of ``--runs`` runs (7) unless the table says otherwise. Generated test
files (300,000 links, 400,000 chunks, a 1,000,000-element attribute) are written by child
processes into the work folder and deleted at the end. The report section between the two
``measure_m2.py`` marker comments is rewritten; everything before it (Milestone 1, written by
``measure_m1.py``) and the hand-written notes after it are kept.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import functools
import json
import logging
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Sequence, Sized
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, cast

if TYPE_CHECKING:
    from PySide6.QtWidgets import QApplication

    from tinyh5.core.budget import MemoryBudget
    from tinyh5.services.io_context import IoContext
    from tinyh5.services.page_cost import PageRouter
    from tinyh5.services.requests import CancelToken, Outcome
    from tinyh5.services.settings import Settings
    from tinyh5.services.statprobe import StatProbe
    from tinyh5.services.types import BadgeBatch
    from tinyh5.services.worker_protocol import WReply
    from tinyh5.ui.main_window import AppServices, MainWindow
    from tinyh5.ui.theme.icons import IconSet
    from tinyh5.ui.theme.manager import ThemeManager
    from tinyh5.ui.tree.model import FlatTreeModel
    from tinyh5.ui.tree.view import FlatTreeView
    from tinyh5.ui.watchdog import EventLoopWatchdog

REPO_ROOT: Final = Path(__file__).resolve().parents[1]
DEFAULT_DOC: Final = REPO_ROOT / "docs" / "PERFORMANCE.md"
BEGIN_MARK: Final = (
    "<!-- measure_m2.py: begin (generated; edits between the markers are overwritten) -->"
)
END_MARK: Final = "<!-- measure_m2.py: end -->"
NOTES_HEADING: Final = "## Milestone 2 notes"
PARTS: Final = ("open", "wide2m", "worker", "ui", "scenarios", "l1", "startup", "native")
#: Parts run once per ``--repeats``, each repeat in a process of its own.
REPEATED_PARTS: Final = frozenset({"scenarios", "l1"})
#: Parts that need the 2,000,004-link file (skipped without ``--wide-2m``).
NEEDS_2M: Final = frozenset({"wide2m", "l1"})
#: Longest any part may run before the parent gives up on it.
PART_TIMEOUT_S: Final = 1_800
#: Longest a single wait inside a part may take.
WAIT_S: Final = 60.0
#: Watchdog of the responsiveness scenarios (contract 8.3): 5 ms ticks, stalls from 50 ms.
WATCHDOG_INTERVAL_MS: Final = 5
STALL_MS: Final = 50.0
SCENARIO_MIN_S: Final = 5.0
#: Pass criteria of 8.3 (strict, local).
MAX_GAP_LIMIT_MS: Final = 100.0
P99C_LIMIT_MS: Final = 50.0
#: Targets of PROMPT.md section 7 / contract 8.4 (ms).
OPEN_TARGET_MS: Final = 1_000.0
FIRST_PAGE_TARGET_MS: Final = 300.0
BADGE_SCREEN_LIMIT_MS: Final = 150.0
THEME_TARGET_MS: Final = 16.0
FILTER_SLICE_TARGET_MS: Final = 20.0
INSERT_TARGET_MS: Final = 5.0
TYPEAHEAD_TARGET_MS: Final = 16.0
#: Fixture files whose open is measured (the M1 set plus the bundled sample).
OPEN_FILES: Final = (
    "zoo.h5",
    "wide_group.h5",
    "huge_sparse.h5",
    "huge_contig.h5",
    "big_table.h5",
    "pandas_store.h5",
    "bad_truncated.h5",
    "bad_not_hdf5.bin",
)
#: Generated files (written by child processes: building them in-process peaked at 1.96 GB [C1]).
BIG_CHUNKS: Final = 400_000
VLEN_ELEMENTS: Final = 1_000_000
FILTER_GROUPS: Final = 3
FILTER_LINKS: Final = 100_000
MAKE_CHUNKS: Final = """
import sys
import h5py
import numpy as np

big = int(sys.argv[2])
with h5py.File(sys.argv[1], "w", libver="earliest") as f:  # v1 B-tree chunk index
    d = f.create_dataset("big", shape=(big,), chunks=(1,), dtype="u1")
    ones = np.ones(10_000, "u1")
    for i in range(0, big, 10_000):
        d[i : i + 10_000] = ones[: min(10_000, big - i)]
    for i in range(50):
        f.create_dataset(f"small{i:02d}", data=np.arange(10))
"""
MAKE_VLEN: Final = """
import sys
import h5py
import numpy as np

n = int(sys.argv[2])
with h5py.File(sys.argv[1], "w", libver="latest") as f:
    g = f.create_group("g")
    values = np.array([f"s{i}" for i in range(n)], dtype=object)
    g.attrs.create("vlen_1m", values, dtype=h5py.string_dtype())
    g.attrs["small"] = 7
"""
MAKE_NAMES: Final = """
import sys
import h5py
import numpy as np

groups, links = int(sys.argv[2]), int(sys.argv[3])
with h5py.File(sys.argv[1], "w", libver="earliest") as f:  # old-style groups, like wide_group
    target = f.create_dataset("target", data=np.int8(1))
    for g in range(groups):
        grp = f.create_group(f"g{g}")
        for i in range(links):
            grp[f"c{i:07d}"] = target  # hard links to one scalar dataset
"""


# ============================================================================== records
@dataclass
class Timing:
    """One measured action: ``values`` in ms (one per run); ``extra`` free-form columns."""

    name: str
    fixture: str
    values: list[float] = field(default_factory=list)
    target_ms: float | None = None
    target: str = ""
    note: str = ""
    extra: dict[str, str] = field(default_factory=dict)
    key: str = ""  #: what the targets table looks the row up by

    @property
    def median(self) -> float | None:
        return statistics.median(self.values) if self.values else None

    def verdict(self) -> str:
        med = self.median
        if self.target_ms is None or med is None:
            return "n/a"
        ok = med <= self.target_ms if self.target.startswith("≤") else med < self.target_ms
        if ok:
            return "meets"
        if fmt_ms(med) == fmt_ms(self.target_ms):
            return f"**misses** ({med:.2f} ms)"
        return "**misses**"


@dataclass
class ScenarioResult:
    """A responsiveness scenario under the 5 ms watchdog."""

    name: str
    fixture: str
    seconds: float = 0.0
    ticks: int = 0
    p50_ms: float = 0.0
    p99_ms: float = 0.0
    p99c_ms: float = 0.0
    max_gap_ms: float = 0.0
    stalls: list[tuple[float, list[str]]] = field(default_factory=list)
    stall_count: int = 0
    note: str = ""
    checks: dict[str, str] = field(default_factory=dict)

    def verdict(self) -> str:
        ok = self.max_gap_ms <= MAX_GAP_LIMIT_MS and self.p99c_ms <= P99C_LIMIT_MS
        return "passes" if ok else "**fails**"


@dataclass
class PartResult:
    part: str
    timings: list[Timing] = field(default_factory=list)
    scenarios: list[ScenarioResult] = field(default_factory=list)
    facts: dict[str, str] = field(default_factory=dict)
    rss_peak: int = 0
    worker_rss: int | None = None
    errors: list[str] = field(default_factory=list)
    skipped: str | None = None
    seconds: float = 0.0

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> PartResult:
        timings = [Timing(**t) for t in data.pop("timings", [])]
        scenarios = []
        for s in data.pop("scenarios", []):
            s["stalls"] = [(float(d), list(tasks)) for d, tasks in s.get("stalls", [])]
            scenarios.append(ScenarioResult(**s))
        return cls(timings=timings, scenarios=scenarios, **data)


# ============================================================================== small helpers
def need[T](value: T | None, what: str) -> T:
    """``value``, or ``RuntimeError`` naming ``what`` when it is missing."""
    if value is None:
        raise RuntimeError(f"{what} is missing")
    return value


def longer(seq: Sized, n: int) -> bool:
    """``len(seq) > n`` (a wait condition that binds its values now)."""
    return len(seq) > n


def ms_since(t0: float, t1: float | None = None) -> float:
    return ((time.perf_counter() if t1 is None else t1) - t0) * 1e3


def fmt_ms(value: float | None) -> str:
    if value is None:
        return "—"
    if value < 0.1:
        return f"{value * 1e3:.1f} µs"
    if value < 10:
        return f"{value:.2f} ms"
    if value < 100:
        return f"{value:.1f} ms"
    return f"{value:,.0f} ms"


def fmt_range(values: Sequence[float]) -> str:
    if not values:
        return "—"
    med = statistics.median(values)
    if len(values) == 1:
        return fmt_ms(med)
    return f"{fmt_ms(med)} ({fmt_ms(min(values))}–{fmt_ms(max(values))})"


def fmt_mb(nbytes: int | None) -> str:
    if not nbytes:
        return "—"
    return f"{nbytes / 1e6:,.0f} MB"


def run_text(command: Sequence[str], timeout: float = 30.0) -> str:
    try:
        return subprocess.run(
            list(command), capture_output=True, text=True, timeout=timeout, check=False
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def swap_used_mb() -> str:
    """Swap in use as "1,592 MB used of 3,072 MB" (``sysctl vm.swapusage`` on macOS,
    ``/proc/meminfo`` on Linux), else "not available"."""
    if platform.system() == "Linux":
        try:
            info = Path("/proc/meminfo").read_text("ascii")
        except OSError:
            return "not available"
        kib = {k: int(v.split()[0]) for k, v in re.findall(r"^(Swap\w+):\s+(.+)$", info, re.M)}
        if "SwapTotal" not in kib or "SwapFree" not in kib:
            return "not available"
        used = (kib["SwapTotal"] - kib["SwapFree"]) / 1024
        return f"{used:,.0f} MB used of {kib['SwapTotal'] / 1024:,.0f} MB"
    text = run_text(["sysctl", "vm.swapusage"]) if platform.system() == "Darwin" else ""
    total = re.search(r"total = ([\d.]+)M", text)
    used_m = re.search(r"used = ([\d.]+)M", text)
    if not total or not used_m:
        return "not available"
    return f"{float(used_m.group(1)):,.0f} MB used of {float(total.group(1)):,.0f} MB"


def rss_peak() -> int:
    """Peak resident set size of this process in bytes (``ru_maxrss``: bytes on macOS, KiB on
    Linux; the peak working set from psutil on Windows, 0 without it)."""
    try:
        import resource
    except ImportError:  # Windows
        try:
            import psutil
        except ImportError:
            return 0
        return int(getattr(psutil.Process().memory_info(), "peak_wset", 0))
    peak = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return peak if platform.system() == "Darwin" else peak * 1024


def rss_of(pid: int | None) -> int | None:
    """Current RSS of another process (``ps``), in bytes."""
    if not pid:
        return None
    text = run_text(["ps", "-o", "rss=", "-p", str(pid)]).strip()
    return int(text) * 1024 if text.isdigit() else None


def generate(script: str, path: Path, *args: object) -> float:
    """Write a generated test file in a child process; returns its wall time (s)."""
    started = time.perf_counter()
    subprocess.run(
        [sys.executable, "-c", script, str(path), *(str(a) for a in args)],
        check=True,
        timeout=600,
    )
    return time.perf_counter() - started


# ============================================================================== Qt harness
class ErrorLog(logging.Handler):
    """Collects ERROR records of ``tinyh5.*`` loggers (a measured run must log none)."""

    def __init__(self) -> None:
        super().__init__(logging.ERROR)
        self.records: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(f"{record.name}: {record.getMessage()}"[:300])


class Ui:
    """The Qt objects one part process shares between its sessions (UI thread)."""

    def __init__(self) -> None:
        from PySide6.QtCore import QCoreApplication
        from PySide6.QtWidgets import QApplication, QLabel

        from tinyh5.services.runtime import configure_runtime
        from tinyh5.ui.theme.fonts import data_font
        from tinyh5.ui.theme.icons import IconSet
        from tinyh5.ui.theme.manager import ThemeManager

        QCoreApplication.setOrganizationName("TinyH5")
        QCoreApplication.setApplicationName("TinyH5")
        existing = QApplication.instance()
        self.app: QApplication = (
            existing if isinstance(existing, QApplication) else QApplication(sys.argv[:1])
        )
        configure_runtime()  # 1 ms switch interval, as app.main [G13]
        self.icons: IconSet = IconSet()
        self.theme: ThemeManager = ThemeManager(self.app, self.icons, preference="light")
        started = time.perf_counter()
        self.font = data_font()
        self.data_font_ms = ms_since(started)
        self.platform = str(self.app.platformName())
        from PySide6.QtCore import qVersion

        self.qt_version = str(qVersion())
        # Warm-up (contract 8.3): a label in the UI font and one in the data font, 300 ms;
        # offscreen font-alias population otherwise counts as a 100-160 ms stall [S16b].
        labels = [QLabel("TinyH5 warm-up 0123456789"), QLabel("float32 · 4096×4096")]
        labels[1].setFont(self.font)
        for label in labels:
            label.show()
        self.idle(300)
        for label in labels:
            label.close()
            label.deleteLater()
        self.idle(50)
        # As app.main: everything alive after start-up moves to the permanent generation, so
        # full collections later walk only what browsing created [S7b].
        from tinyh5.services.runtime import freeze_gc

        freeze_gc()

    def wait(
        self,
        predicate: Callable[[], bool],
        timeout_s: float = WAIT_S,
        *,
        what: str = "condition",
        poll_ms: int = 1,
    ) -> None:
        """Run the event loop until ``predicate()`` is true (polled every ``poll_ms``)."""
        from PySide6.QtCore import QEventLoop, Qt, QTimer

        if predicate():
            return
        loop = QEventLoop()
        timer = QTimer()
        timer.setTimerType(Qt.TimerType.PreciseTimer)
        timer.setInterval(poll_ms)
        deadline = time.monotonic() + timeout_s
        state: dict[str, BaseException | bool] = {"ok": False}

        def check() -> None:
            try:
                if predicate():
                    state["ok"] = True
                    loop.quit()
                elif time.monotonic() > deadline:
                    loop.quit()
            except Exception as exc:
                state["error"] = exc
                loop.quit()

        timer.timeout.connect(check)
        timer.start()
        loop.exec()
        timer.stop()
        error = state.get("error")
        if isinstance(error, BaseException):
            raise RuntimeError(f"checking {what} failed: {error!r}") from error
        if not state["ok"]:
            raise TimeoutError(f"timed out after {timeout_s:.0f} s waiting for {what}")

    def idle(self, ms: float) -> None:
        """Run the event loop for ``ms`` milliseconds."""
        from PySide6.QtCore import QEventLoop, Qt, QTimer

        loop = QEventLoop()
        timer = QTimer()
        timer.setSingleShot(True)
        timer.setTimerType(Qt.TimerType.PreciseTimer)
        timer.timeout.connect(loop.quit)
        timer.start(max(0, round(ms)))
        loop.exec()

    def watchdog(self, session: Session | None = None) -> EventLoopWatchdog:
        from tinyh5.ui.watchdog import EventLoopWatchdog

        io = session.services.io if session is not None else None
        return EventLoopWatchdog(interval_ms=WATCHDOG_INTERVAL_MS, stall_ms=STALL_MS, io=io)


class PaintLog:
    """Times of the tree view's paints: ``FlatTreeView.paintEvent`` calls
    ``model.rows_painted(first, last)`` after the base paint; the wrapper records when."""

    def __init__(self, model: FlatTreeModel) -> None:
        self.times: list[float] = []
        self.ranges: list[tuple[int, int]] = []
        self.listeners: list[Callable[[float, int, int], None]] = []
        original = model.rows_painted

        def rows_painted(first: int, last: int) -> None:
            now = time.perf_counter()
            self.times.append(now)
            self.ranges.append((first, last))
            if len(self.times) > 20_000:
                del self.times[:10_000], self.ranges[:10_000]
            for listener in list(self.listeners):
                listener(now, first, last)
            original(first, last)

        model.rows_painted = rows_painted  # type: ignore[method-assign]

    def first_after(self, t: float) -> float | None:
        """End time of the earliest paint at or after ``t``, or None."""
        found = None
        for when in reversed(self.times):
            if when < t:
                break
            found = when
        return found

    @property
    def last_range(self) -> tuple[int, int] | None:
        return self.ranges[-1] if self.ranges else None


@dataclass
class Opened:
    file_id: int
    ok: bool
    t0: float
    t_ready: float
    t_painted: float
    io_ms: float | None


class Session:
    """The real services and main window, built like ``app.main`` (UI thread)."""

    counter = 0

    def __init__(
        self,
        ui: Ui,
        work: Path,
        *,
        io_context: Callable[[MemoryBudget, StatProbe], IoContext] | None = None,
        router: PageRouter | None = None,
        start_worker: bool = True,
        budget: MemoryBudget | None = None,
    ) -> None:
        from tinyh5.app import build_services
        from tinyh5.core.budget import MemoryBudget
        from tinyh5.services.paths import AppPaths
        from tinyh5.services.settings import Settings
        from tinyh5.ui.main_window import MainWindow

        Session.counter += 1
        folder = work / f"session{Session.counter}"
        folder.mkdir(parents=True, exist_ok=True)
        self.ui = ui
        self.paths = AppPaths(folder / "config", folder / "log", folder / "cache")
        self.settings: Settings = Settings(folder / "settings.ini")
        self.budget: MemoryBudget = budget if budget is not None else MemoryBudget()
        self.services: AppServices = build_services(
            self.budget, self.paths, start_worker=start_worker, io_context=io_context, router=router
        )
        self.window: MainWindow = MainWindow(
            self.services, ui.theme, ui.icons, self.settings, ui.font
        )
        self.window.restore_layout()
        self.window.show()
        ui.wait(self._exposed, what="window exposed")
        self.model: FlatTreeModel = self.window.model()
        self.view: FlatTreeView = self.window.tree_view()
        self.paint = PaintLog(self.model)
        self.ready: dict[int, float] = {}
        self.failed: dict[int, float] = {}
        self.applied: list[tuple[float, int, str, int, int]] = []  # (t, file, path, start, n)
        self.badges_at: list[float] = []
        self.model.fileReady.connect(self._on_ready)
        self.model.fileFailed.connect(self._on_failed)
        self.model.pageApplied.connect(self._on_applied)
        self.services.browse.badgesReady.connect(self._on_badges)
        self.worker_ops: list[str] = []
        self.page_requests = 0
        self.badge_requests = 0
        self._wrap_requests()
        if start_worker:
            ui.wait(lambda: self.services.worker.state == "ready", what="worker ready")

    # ----------------------------------------------------------------- wiring helpers
    def _exposed(self) -> bool:
        handle = cast(Any, self.window.windowHandle())  # None until the window is created
        return handle is not None and bool(handle.isExposed())

    def _wrap_requests(self) -> None:
        """Count the worker jobs and the tree's page / badge requests (instance wrappers)."""
        worker = self.services.worker
        submit = worker.submit

        def counting_submit(op: Any, **kwargs: Any) -> int:
            self.worker_ops.append(str(getattr(op, "value", op)))
            return submit(op, **kwargs)

        worker.submit = counting_submit  # type: ignore[method-assign]
        browse = self.services.browse
        request_page = browse.request_page
        request_badges = browse.request_badges

        def counting_page(*args: Any, **kwargs: Any) -> int:
            self.page_requests += 1
            return request_page(*args, **kwargs)

        def counting_badges(*args: Any, **kwargs: Any) -> None:
            self.badge_requests += 1
            request_badges(*args, **kwargs)

        browse.request_page = counting_page  # type: ignore[method-assign]
        browse.request_badges = counting_badges  # type: ignore[method-assign]

    def _on_ready(self, file_id: object) -> None:
        self.ready[int(cast(int, file_id))] = time.perf_counter()

    def _on_failed(self, file_id: object) -> None:
        self.failed[int(cast(int, file_id))] = time.perf_counter()

    def _on_applied(self, event: object) -> None:
        ref, start, count = cast(tuple[Any, int, int], event)
        self.applied.append((time.perf_counter(), ref.file_id, ref.path, int(start), int(count)))

    def _on_badges(self, _batch: BadgeBatch) -> None:
        self.badges_at.append(time.perf_counter())

    # ----------------------------------------------------------------- operations
    def io_idle(self) -> bool:
        io = self.services.io
        return io.pending_count() == 0 and io.busy() is None

    def files(self) -> set[int]:
        return {fid for fid, _ in self.model.files()}

    def open(self, path: str | Path) -> Opened:
        """Open through the open controller (as a drop or the dialog does) and wait until the
        root rows are painted (or the error row, for a file that fails)."""
        before = self.files()
        t0 = time.perf_counter()
        self.window.opener().open_paths([str(path)])
        new = self.files() - before
        if len(new) != 1:
            raise RuntimeError(f"opening {path} added rows {sorted(new)}")
        fid = new.pop()

        def done() -> bool:
            t = self.ready.get(fid, self.failed.get(fid))
            return t is not None and t >= t0 and self.paint.first_after(t) is not None

        self.ui.wait(done, what=f"root of {Path(path).name} painted")
        t_ready = self.ready.get(fid, self.failed.get(fid, t0))
        painted = need(self.paint.first_after(t_ready), "root paint")
        return Opened(fid, fid in self.ready, t0, t_ready, painted, self.io_ms("open ", t0))

    def io_ms(self, label: str, since: float) -> float | None:
        """Wall time of the newest I/O job whose label starts with ``label`` after ``since``."""
        since_ns = int(since * 1e9)
        for trace in reversed(self.services.io.trace()):
            if trace.label.startswith(label) and trace.t_start_ns >= since_ns and trace.t_end_ns:
                return (trace.t_end_ns - trace.t_start_ns) / 1e6
        return None

    def io_traces(self, since: float) -> list[tuple[str, float]]:
        since_ns = int(since * 1e9)
        return [
            (t.label, (t.t_end_ns - t.t_start_ns) / 1e6)
            for t in self.services.io.trace()
            if t.t_start_ns >= since_ns and t.t_end_ns
        ]

    def close_file(self, file_id: int) -> None:
        self.services.browse.close_file(file_id)
        self.ui.wait(lambda: file_id not in self.files() and self.io_idle(), what="file closed")

    def flat(self, file_id: int, path: str) -> int:
        flat = self.model.flat_row_of(file_id, path)
        if flat is None:
            raise RuntimeError(f"{path} is not a visible row")
        return int(flat)

    def expand(self, file_id: int, path: str) -> tuple[float, float, float]:
        """Expand ``path`` (as the Right key does); (t0, first page applied, painted)."""
        flat = self.flat(file_id, path)
        t0 = time.perf_counter()
        self.model.expand_row(flat)
        found: list[float] = []

        def done() -> bool:
            if not found:
                for t, fid, p, start, _n in reversed(self.applied):
                    if t < t0:
                        break
                    if fid == file_id and p == path and start == 0:
                        found.append(t)
                        break
            return bool(found) and self.paint.first_after(found[0]) is not None

        self.ui.wait(done, what=f"first page of {path} painted")
        painted = need(self.paint.first_after(found[0]), "first page paint")
        return t0, found[0], painted

    def visible_rows_of(self, file_id: int, path: str) -> list[int]:
        """Flat rows of ``path``'s children inside the last painted range (no MORE rows)."""
        from tinyh5.services.types import Kind

        rng = self.paint.last_range
        if rng is None:
            return []
        node = self.model.node_for(file_id, path)
        if node is None:
            return []
        rows = []
        for flat in range(rng[0], rng[1] + 1):
            ref = self.model.ref_at(flat)
            if (
                ref is not None
                and ref.node_id == node.id
                and ref.kind
                not in (
                    Kind.MORE_BEFORE,
                    Kind.MORE_AFTER,
                )
            ):
                rows.append(flat)
        return rows

    def badges_known(self, flats: Sequence[int]) -> bool:
        from tinyh5.ui.tree.model import BADGE_ROLE

        model = self.model
        return all(model.data(model.index(f, 1), BADGE_ROLE) is not None for f in flats)

    def wait_badges(
        self, file_id: int, path: str, since: float, *, settle_ms: float = 300.0
    ) -> tuple[float, int]:
        """Wait for the first paint at or after ``since`` after which every painted child row
        of ``path`` shows its badge; returns (that paint's time, rows). When nothing is painted
        after ``since`` for ``settle_ms`` and the rows already show their badges, the screen
        was complete at ``since``."""
        hits: list[tuple[float, int]] = []

        def on_paint(t: float, _first: int, _last: int) -> None:
            if hits or t < since:
                return
            rows = self.visible_rows_of(file_id, path)
            if rows and self.badges_known(rows):
                hits.append((t, len(rows)))

        def done() -> bool:
            if hits:
                return True
            if self.paint.first_after(since) is None and ms_since(since) > settle_ms:
                rows = self.visible_rows_of(file_id, path)
                if rows and self.badges_known(rows):
                    hits.append((since, len(rows)))
            return bool(hits)

        self.paint.listeners.append(on_paint)
        try:
            self.ui.wait(done, what=f"badges of {path} painted", poll_ms=2)
        finally:
            self.paint.listeners.remove(on_paint)
        return hits[0]

    def load_all(self, file_id: int, path: str, *, rows: int, timeout_s: float = 300.0) -> None:
        """Page ``path`` until ``rows`` names are loaded or it is exhausted (navigation's
        ``request_more``: one page in flight)."""
        from tinyh5.services.requests import Priority

        def done() -> bool:
            node = self.model.node_for(file_id, path)
            if node is None:
                return False
            if len(node.names) >= rows or node.exhausted:
                return True
            if node.inflight is None:
                self.model.request_more(node, Priority.VISIBLE)
            return False

        self.ui.wait(done, timeout_s, what=f"{rows:,} rows of {path}", poll_ms=2)

    def mdc_status(self, file_id: int) -> tuple[int, int, int, bool]:
        """(configured cap, cached bytes, adaptive max, huge_heap) of a file's UI-process
        metadata cache, read by a job on the I/O thread (the UI thread never touches HDF5)."""
        from tinyh5.services.requests import Priority

        out: list[Outcome] = []
        self.services.io.submit(
            Priority.VISIBLE,
            ("files", 0),
            functools.partial(_mdc_job, file_id=file_id),
            out.append,
            label="measure: metadata cache status",
        )
        self.ui.wait(lambda: bool(out), what="metadata cache status")
        if not out[0].ok:
            raise RuntimeError(f"metadata cache status failed: {out[0].error}")
        return cast(tuple[int, int, int, bool], out[0].value)

    def worker_pid(self) -> int | None:
        return cast(int | None, getattr(self.services.worker, "pid", None))

    def close(self) -> bool:
        """Release the window and stop the services (as ``app.shutdown_app`` does)."""
        self.window.release()
        clean = bool(self.services.shutdown(2.0))
        self.window.close()
        self.window.deleteLater()
        self.ui.idle(50)
        return clean


def _mdc_job(ctx: IoContext, _token: CancelToken, *, file_id: int) -> tuple[int, int, int, bool]:
    """I/O-thread job: the file's metadata-cache status."""
    status = ctx.handle(file_id).metadata_cache_status()
    return (status.configured_max, status.cur_size, status.max_size, ctx.huge_heap(file_id))


# ============================================================================== parts
@dataclass
class Context:
    fixtures: Path
    wide_2m: Path | None
    runs: int
    work: Path
    generated: dict[str, str]
    result: PartResult
    scenarios: frozenset[str] = frozenset()
    repeats: int = 1

    def wants(self, scenario: str) -> bool:
        """``--scenarios R1,R6`` runs only those (default: all)."""
        return not self.scenarios or scenario in self.scenarios


def fixture_label(fixtures: Path, filename: str) -> str:
    """``"zoo (ci)"``: the fixture name and profile from the manifest next to the file."""
    try:
        manifest = json.loads((fixtures / "manifest.json").read_text("utf-8"))
        for name, entry in manifest["fixtures"].items():
            if filename in entry.get("files", []):
                return f"{name} ({entry.get('profile', '?')})"
    except (OSError, ValueError, KeyError):
        pass
    return filename


def part_open(ctx: Context, ui: Ui) -> None:
    """Request to root rows painted, per file: the file is opened through the open controller
    (as a drop or the dialog does), closed after each run, so every run opens a fresh handle
    (HDF5's caches empty; the OS page cache warm)."""
    s = Session(ui, ctx.work)
    try:
        warm = s.open(ctx.fixtures / "zoo.h5")  # first open in the process: imports, glyphs
        s.close_file(warm.file_id)
        files: list[tuple[Path, str]] = [
            (ctx.fixtures / name, fixture_label(ctx.fixtures, name)) for name in OPEN_FILES
        ]
        files.append((Path(s.services.sample.path()), "bundled sample"))
        if ctx.wide_2m is not None:
            files.append((ctx.wide_2m, "wide_group (full, 2,000,004 links)"))
        for path, label in files:
            row = Timing(
                f"Open `{path.name}`: request → root rows painted",
                label,
                target_ms=OPEN_TARGET_MS,
                target="< 1 s",
                key="open",
            )
            io_ms: list[float] = []
            applied: list[float] = []
            outcome = ""
            for _ in range(ctx.runs):
                o = s.open(path)
                row.values.append(ms_since(o.t0, o.t_painted))
                applied.append(ms_since(o.t0, o.t_ready))
                if o.io_ms is not None:
                    io_ms.append(o.io_ms)
                outcome = "root rows" if o.ok else "error row (FILE_ERROR)"
                s.close_file(o.file_id)
            row.extra = {
                "I/O job (open + root + page 0)": fmt_range(io_ms),
                "request → rows in the model": fmt_range(applied),
                "shown": outcome,
            }
            ctx.result.timings.append(row)
            print(f"  open {path.name}: {fmt_range(row.values)}", flush=True)
    finally:
        ctx.result.worker_rss = rss_of(s.worker_pid())
        s.close()


def _wide_runs(ctx: Context, ui: Ui, *, ceiling: int | None, label: str) -> None:
    """Expand ``/wide`` of the 2,000,004-link file (fresh open each run), then wait for the
    badges of the painted rows; ``ceiling`` caps the I/O thread's metadata cache."""
    from tinyh5.services.io_context import IoContext

    wide_2m = need(ctx.wide_2m, "--wide-2m")
    factory = None
    if ceiling is not None:
        cap = ceiling

        def factory(budget: MemoryBudget, stat: StatProbe) -> IoContext:
            return IoContext(budget, stat_probe=stat, mdc_ceiling=cap)

    s = Session(ui, ctx.work, io_context=factory)
    first = Timing(
        f"Expand `/wide` → first page painted ({label})",
        "wide_group (full, 2,000,004 links)",
        target_ms=FIRST_PAGE_TARGET_MS,
        target="< 300 ms",
        key="first_page" if ceiling is None else "first_page_32",
    )
    badges = Timing(
        f"Badges of one screen painted after the first page ({label})",
        "wide_group (full, 2,000,004 links)",
        target_ms=BADGE_SCREEN_LIMIT_MS if ceiling is None else None,
        target="L1 assertion < 150 ms" if ceiling is None else "report",
        key="badges" if ceiling is None else "badges_32",
    )
    page_io: list[float] = []
    applied: list[float] = []
    gaps: list[float] = []
    badge_gaps: list[float] = []
    rows = 0
    status: tuple[int, int, int, bool] | None = None
    ops_before = 0
    try:
        for _ in range(ctx.runs):
            o = s.open(wide_2m)
            dog = ui.watchdog(s)
            dog.start()
            t0, t_applied, t_painted = s.expand(o.file_id, "/wide")
            first.values.append(ms_since(t0, t_painted))
            applied.append(ms_since(t0, t_applied))
            io = s.io_ms("page /wide", t0)
            if io is not None:
                page_io.append(io)
            gaps.append(dog.report().max_gap_ms)
            dog.reset()
            ops_before = len(s.worker_ops)
            t_badges, rows = s.wait_badges(o.file_id, "/wide", t_painted)
            badges.values.append(ms_since(t_painted, t_badges))
            badge_gaps.append(dog.report().max_gap_ms)
            dog.stop()
            status = s.mdc_status(o.file_id)
            s.close_file(o.file_id)
        worker_badges = s.worker_ops[ops_before:].count("badges")
        first.extra = {
            "I/O page job": fmt_range(page_io),
            "expand → rows in the model": fmt_range(applied),
            "UI max gap": fmt_range(gaps),
        }
        where = "worker (`WOp.BADGES`)" if worker_badges else "I/O thread"
        badges.extra = {
            "rows": f"{rows}",
            "computed in": where,
            "UI max gap": fmt_range(badge_gaps),
        }
        if status is not None:
            cap, cur, _adaptive, huge = status
            ctx.result.facts[f"mdc {label}"] = (
                f"metadata cache after the first page and the badges: cap {cap / 2**20:.0f} MiB, "
                f"{cur / 2**20:.1f} MiB cached, huge_heap {huge}"
            )
            badges.note = f"cap {cap / 2**20:.0f} MiB, cached {cur / 2**20:.1f} MiB"
        ctx.result.timings += [first, badges]
        print(f"  {label}: first page {fmt_range(first.values)}, badges {fmt_range(badges.values)}")
    finally:
        ctx.result.worker_rss = max(ctx.result.worker_rss or 0, rss_of(s.worker_pid()) or 0)
        s.close()


def part_wide2m(ctx: Context, ui: Ui) -> None:
    _wide_runs(ctx, ui, ceiling=None, label="default ceiling: cap raised for the heap")
    _wide_runs(ctx, ui, ceiling=32 * 2**20, label="32 MiB ceiling: heap does not fit")


def _file_key(path: Path) -> tuple[int, int, int, int]:
    from tinyh5.core.filehandle import FileKey

    key = FileKey.from_path(path)
    return (key.size, key.mtime_ns, key.inode, key.dev)


def part_worker(ctx: Context, ui: Ui) -> None:
    """Worker round trips (UI-thread submit to UI-thread reply) and the child's own time
    (``WReply.elapsed_ms``). *Cold*: the worker's handle of the file is closed before each run
    (``close_file``), so the child opens it again and its metadata cache starts empty; *warm*:
    the same request again on the open handle. The UI's largest event-loop gap during the cold
    runs shows what the work costs the window (the worker holds no lock the UI process needs)."""
    from tinyh5.services.requests import Priority
    from tinyh5.services.worker_protocol import WOp

    s = Session(ui, ctx.work)
    worker = s.services.worker
    try:
        jobs: list[tuple[str, str, Path, dict[str, Any], Priority]] = []
        if ctx.wide_2m is not None:
            full = "wide_group (full, 2,000,004 links)"
            jobs += [
                (
                    "Count `/wide` (`WOp.COUNT`)",
                    full,
                    ctx.wide_2m,
                    {"group": "/wide"},
                    Priority.METADATA,
                ),
                (
                    "Page of 10,000 links at 1,500,000 (`WOp.PAGE`)",
                    full,
                    ctx.wide_2m,
                    {"group": "/wide", "start": 1_500_000, "count": 10_000},
                    Priority.VISIBLE,
                ),
                (
                    "Locate `c1500000` in `/wide` (`WOp.LOCATE`)",
                    full,
                    ctx.wide_2m,
                    {"group": "/wide", "name": "c1500000"},
                    Priority.VISIBLE,
                ),
            ]
        wide = ctx.fixtures / "wide_group.h5"
        jobs.append(
            (
                "Count `/wide` (`WOp.COUNT`)",
                "wide_group (ci, 20,004 links)",
                wide,
                {"group": "/wide"},
                Priority.METADATA,
            )
        )
        chunks = ctx.generated.get("chunks")
        if chunks:
            jobs.append(
                (
                    f"Storage size of a {BIG_CHUNKS:,}-chunk dataset (`WOp.STORAGE_SIZE`)",
                    "generated (v1 B-tree, 1-element chunks)",
                    Path(chunks),
                    {"group": "/big"},
                    Priority.VISIBLE,
                )
            )
        vlen = ctx.generated.get("vlen")
        if vlen:
            jobs.append(
                (
                    (
                        f"Read a {VLEN_ELEMENTS:,}-element vlen string attribute "
                        "(`WOp.READ_ATTR`, formatted, clipped at 1,000,000 characters)"
                    ),
                    "generated",
                    Path(vlen),
                    {"group": "/g", "name": "vlen_1m"},
                    Priority.VISIBLE,
                )
            )
        ops = {
            "Count": WOp.COUNT,
            "Page": WOp.PAGE,
            "Locate": WOp.LOCATE,
            "Storage": WOp.STORAGE_SIZE,
            "Read": WOp.READ_ATTR,
        }
        for name, fixture, path, fields, priority in jobs:
            op = ops[name.split()[0]]
            key = _file_key(path)
            cold = Timing(name, fixture)
            warm: list[float] = []
            child_cold: list[float] = []
            gaps: list[float] = []
            answer = ""

            for _ in range(ctx.runs):
                worker.close_file(str(path))
                ui.idle(20)
                dog = ui.watchdog(s)
                dog.start()
                elapsed, reply = _worker_call(
                    ui, worker, op, path=path, key=key, priority=priority, fields=fields, what=name
                )
                gaps.append(dog.report().max_gap_ms)
                dog.stop()
                cold.values.append(elapsed)
                child_cold.append(reply.elapsed_ms)
                warm.append(
                    _worker_call(
                        ui,
                        worker,
                        op,
                        path=path,
                        key=key,
                        priority=priority,
                        fields=fields,
                        what=name,
                    )[0]
                )
                answer = _answer(op, reply.value)
            cold.extra = {
                "in the child (cold)": fmt_range(child_cold),
                "warm round trip": fmt_range(warm),
                "UI max gap (cold)": fmt_range(gaps),
                "answer": answer,
            }
            ctx.result.timings.append(cold)
            print(f"  {name}: {fmt_range(cold.values)}", flush=True)
            worker.close_file(str(path))
        info = getattr(worker, "worker_info", None) or {}
        modules = info.get("qt_modules")
        ctx.result.facts["worker Qt modules"] = (
            "Qt modules loaded by the worker process (its PING reply): "
            + (
                ", ".join(str(m) for m in modules)
                if isinstance(modules, list) and modules
                else "none"
            )
        )
    finally:
        ctx.result.worker_rss = rss_of(s.worker_pid())
        s.close()


def _worker_call(
    ui: Ui,
    worker: Any,
    op: object,
    *,
    path: Path,
    key: tuple[int, int, int, int],
    priority: object,
    fields: dict[str, Any],
    what: str,
) -> tuple[float, WReply]:
    """One worker request: (round trip in ms, reply); raises when the reply is an error."""
    out: list[tuple[float, WReply]] = []
    t0 = time.perf_counter()
    worker.submit(
        op,
        file_path=str(path),
        file_key=key,
        priority=priority,
        on_reply=lambda r: out.append((time.perf_counter(), r)),
        **fields,
    )
    ui.wait(lambda: bool(out), 120.0, what=what)
    t1, reply = out[0]
    if not reply.ok:
        raise RuntimeError(f"{what} failed: {reply.error}")
    return ms_since(t0, t1), reply


def _answer(op: object, value: object) -> str:
    from tinyh5.services.worker_protocol import WOp

    if op is WOp.PAGE and isinstance(value, tuple):
        names = cast(list[str], value[0])
        return f"{len(names):,} names from {names[0]}" if names else "0 names"
    if op is WOp.READ_ATTR and isinstance(value, tuple):
        text, clipped = cast(tuple[str, bool], value)
        return f"{len(text):,} characters{' (clipped)' if clipped else ''}"
    if isinstance(value, int) and not isinstance(value, bool):
        return f"{value:,}"
    return repr(value)[:60]


def select(s: Session, file_id: int, path: str) -> float:
    """Select ``path`` in the tree and wait until the inspector shows it; returns the time."""
    t0 = time.perf_counter()
    s.view.select_flat(s.flat(file_id, path))
    inspector = s.window.inspector()
    s.ui.wait(
        lambda: inspector.current() == (file_id, path) and inspector.info() is not None,
        what=f"inspector of {path}",
    )
    return ms_since(t0)


def paint_durations(ui: Ui, s: Session, repeats: int) -> list[float]:
    """Durations of the tree viewport's paint events (``update()``; Paint event delivered to
    the viewport until ``paintEvent`` returns), in ms."""
    from PySide6.QtCore import QEvent, QObject

    starts: list[float] = []
    durations: list[float] = []

    class PaintStart(QObject):
        def eventFilter(self, _obj: QObject, event: QEvent) -> bool:  # noqa: N802
            if event.type() == QEvent.Type.Paint:
                starts.append(time.perf_counter())
            return False

    def on_paint(t: float, _first: int, _last: int) -> None:
        if starts:
            durations.append(ms_since(starts[-1], t))
            starts.clear()

    viewport = s.view.viewport()
    start = PaintStart()
    viewport.installEventFilter(start)
    s.paint.listeners.append(on_paint)
    try:
        for _ in range(repeats):
            before = len(durations)
            viewport.update()
            ui.wait(functools.partial(longer, durations, before), what="tree paint")
            ui.idle(5)
    finally:
        s.paint.listeners.remove(on_paint)
        viewport.removeEventFilter(start)
    return durations


def theme_switches(ui: Ui, s: Session, runs: int) -> tuple[list[float], list[float]]:
    """(apply, apply + full window repaint) per switch, alternating dark and light. Existing
    widgets take the new palette from posted events, so the repaint (``window.grab()``) runs in
    a zero-time timer queued behind them."""
    from PySide6.QtCore import QTimer

    apply: list[float] = []
    total: list[float] = []
    for i in range(2 * runs):
        done: list[float] = []

        def finish(out: list[float] = done) -> None:
            s.window.grab()
            out.append(time.perf_counter())

        t0 = time.perf_counter()
        ui.theme.set_preference("dark" if i % 2 == 0 else "light")
        apply.append(ms_since(t0))
        QTimer.singleShot(0, finish)
        ui.wait(functools.partial(bool, done), what="theme repaint")
        total.append(ms_since(t0, done[0]))
        ui.idle(30)
    ui.theme.set_preference("light")
    ui.idle(50)
    return apply, total


class InsertTimer:
    """Times every row insert of the tree model (``beginInsertRows`` until ``endInsertRows``
    returns: the model's change and the view's synchronous handling), with the loaded rows."""

    def __init__(self, model: FlatTreeModel) -> None:
        self.samples: list[tuple[int, float]] = []  # (loaded rows before, ms)
        self._t0 = 0.0
        self._loaded = 0
        begin, end = model.beginInsertRows, model.endInsertRows

        def begin_insert(*args: Any) -> None:
            self._loaded = model.loaded_rows
            self._t0 = time.perf_counter()
            begin(*args)

        def end_insert() -> None:
            end()
            self.samples.append((self._loaded, ms_since(self._t0)))

        model.beginInsertRows = begin_insert  # type: ignore[method-assign]
        model.endInsertRows = end_insert  # type: ignore[method-assign]

    def near(self, loaded: int, width: int) -> list[float]:
        return [ms for rows, ms in self.samples if loaded <= rows < loaded + width]


def part_ui(ctx: Context, ui: Ui) -> None:
    """Theme switch, tree paint, filter slices over 300,000 loaded names, page inserts at
    growing loaded sizes and type-ahead keystrokes, in the real window."""
    from PySide6.QtWidgets import QWidget

    s = Session(ui, ctx.work)
    try:
        # --- theme switch and paint cost: zoo open, /dtypes expanded, a dataset selected
        zoo = s.open(ctx.fixtures / "zoo.h5")
        s.expand(zoo.file_id, "/dtypes")
        select(s, zoo.file_id, "/dtypes/int32")
        ui.idle(300)
        widgets = len(s.window.findChildren(QWidget))
        apply, total = theme_switches(ui, s, ctx.runs)
        size = s.window.size()
        ctx.result.timings += [
            Timing(
                "Theme switch: apply (palette, style sheets, icons)",
                f"main window {size.width()}×{size.height()}, {widgets} widgets, zoo.h5 open",
                apply,
            ),
            Timing(
                "Theme switch: apply + full window repaint (`grab()`)",
                f"main window {size.width()}×{size.height()}, {widgets} widgets, zoo.h5 open",
                total,
                target_ms=THEME_TARGET_MS,
                target="≤ 16 ms (test: ≤ 50 ms offscreen)",
                key="theme",
            ),
        ]
        s.close_file(zoo.file_id)
        wide = s.open(ctx.fixtures / "wide_group.h5")
        _t0, _applied, shown = s.expand(wide.file_id, "/wide")
        s.wait_badges(wide.file_id, "/wide", shown)
        rows = len(s.visible_rows_of(wide.file_id, "/wide"))
        painted = paint_durations(ui, s, 4 * ctx.runs)
        ctx.result.timings.append(
            Timing(
                "Tree viewport paint (`update()` → `paintEvent` returns)",
                f"wide_group (ci), {rows} rows with badges, tree pane {s.view.viewport().width()}"
                f"×{s.view.viewport().height()} px",
                painted,
                note=f"{4 * ctx.runs} paints",
            )
        )
        # --- type-ahead over 20,004 loaded siblings
        s.load_all(wide.file_id, "/wide", rows=20_004)
        first_child = s.flat(wide.file_id, "/wide/c0000000")
        s.view.select_flat(first_child)
        s.view.setFocus()
        ui.idle(100)
        pages, badges = s.page_requests, s.badge_requests
        keys: list[float] = []
        for _ in range(ctx.runs):
            for letter in "qxzjkvwybg":
                t0 = time.perf_counter()
                s.view.keyboardSearch(letter)
                keys.append(ms_since(t0))
            ui.idle(1_000)  # past keyboardInputInterval: the next run starts a new search
        requested = (s.page_requests - pages) + (s.badge_requests - badges)
        hit: list[float] = []
        for _ in range(ctx.runs):
            ui.idle(1_000)
            t0 = time.perf_counter()
            s.view.keyboardSearch("n")  # "name with spaces": the one name starting with n
            hit.append(ms_since(t0))
        ctx.result.timings += [
            Timing(
                "Type-ahead keystroke, no match (10 letters per run)",
                "wide_group (ci), 20,004 loaded siblings",
                keys,
                target_ms=TYPEAHEAD_TARGET_MS,
                target="≤ 16 ms",
                note=f"page or badge requests while typing: {requested}",
                key="typeahead",
            ),
            Timing("Type-ahead keystroke, match", "wide_group (ci), 20,004 loaded siblings", hit),
        ]
        s.close_file(wide.file_id)
        # --- 300,000 loaded names: page inserts while loading, then the filter
        names = ctx.generated.get("names")
        if names:
            _filter_and_inserts(ctx, ui, s, Path(names))
    finally:
        ctx.result.worker_rss = rss_of(s.worker_pid())
        s.close()


def _filter_and_inserts(ctx: Context, ui: Ui, s: Session, path: Path) -> None:
    inserts = InsertTimer(s.model)
    o = s.open(path)
    started = time.perf_counter()
    for g in range(FILTER_GROUPS):
        s.expand(o.file_id, f"/g{g}")
        s.load_all(o.file_id, f"/g{g}", rows=FILTER_LINKS)
    load_s = time.perf_counter() - started
    loaded = s.model.loaded_rows
    label = (
        f"generated: {FILTER_GROUPS} old-style groups × {FILTER_LINKS:,} links "
        f"({loaded:,} rows loaded)"
    )
    for at in (0, 100_000, 200_000):
        sample = inserts.near(at, 20_000)
        ctx.result.timings.append(
            Timing(
                f"Page insert into the tree (model + view), {at:,}-{at + 20_000:,} rows loaded",
                label,
                sample,
                target_ms=INSERT_TARGET_MS,
                target="≤ 5 ms",
                note=f"{len(sample)} inserts (1,000-row I/O pages, 10,000-row worker pages)",
                key="insert",
            )
        )
    ctx.result.facts["300k load"] = (
        f"loading {loaded:,} rows took {load_s:.1f} s ({len(inserts.samples)} inserts)"
    )
    panel = s.window.tree_panel()
    edit = panel.filter_edit
    controller = panel.filter_controller
    results: list[float] = []
    controller.resultReady.connect(lambda _r: results.append(time.perf_counter()))
    applies: list[float] = []
    apply = s.model.apply_filter

    def timed_apply(result: Any) -> None:
        t0 = time.perf_counter()
        apply(result)
        applies.append(ms_since(t0))

    s.model.apply_filter = timed_apply  # type: ignore[method-assign]
    slices: list[float] = []
    narrow: list[float] = []
    scans: list[float] = []
    keystroke: list[float] = []
    counts: list[int] = []
    for run in range(ctx.runs):
        query = f"c00{run % 10}99"
        edit.clear()
        ui.wait(lambda: not s.model.filtering, what="filter cleared")
        ui.idle(50)
        before = len(results)
        t0 = time.perf_counter()
        edit.setText(query)
        ui.wait(functools.partial(longer, results, before), 30.0, what="filter result")
        painted = s.paint.first_after(results[-1])
        if painted is None:
            ui.wait(lambda: s.paint.first_after(results[-1]) is not None, what="filter paint")
            painted = s.paint.first_after(results[-1])
        painted = need(painted, "filter paint")
        keystroke.append(ms_since(t0, painted))
        slices += controller.slice_ms
        counts.append(len(controller.slice_ms))
        scans.append(sum(controller.slice_ms))
        before = len(results)
        edit.setText(query + "9")  # extends the query: only the previous matches are tested
        ui.wait(functools.partial(longer, results, before), 30.0, what="narrowed result")
        narrow += controller.slice_ms
    edit.clear()
    ctx.result.timings += [
        Timing(
            "Filter scan slice (50,000 names per slice)",
            label,
            slices,
            target_ms=FILTER_SLICE_TARGET_MS,
            target="≤ 20 ms",
            note=f"{len(slices)} slices, {statistics.median(counts):.0f} per query",
            key="slice",
        ),
        Timing("Filter scan of every loaded name (sum of slices)", label, scans),
        Timing("Filter narrowing (query extended by one character)", label, narrow),
        Timing("Filter result applied to the model (one reset)", label, applies),
        Timing(
            "Filter keystroke → filtered rows painted (includes the 150 ms debounce)",
            label,
            keystroke,
        ),
    ]
    s.close_file(o.file_id)


# ------------------------------------------------------------------------------ scenarios
def run_scenario(
    ui: Ui, s: Session, name: str, fixture: str, body: Callable[[ScenarioResult], None]
) -> ScenarioResult:
    """Run ``body`` under a fresh 5 ms watchdog for at least ``SCENARIO_MIN_S`` seconds (so p99
    has more than 1,000 ticks), attributing stalls to overlapping I/O jobs."""
    result = ScenarioResult(name, fixture)
    dog = ui.watchdog(s)
    collections = GcTimes()
    started = time.perf_counter()
    dog.start()
    collections.start()
    try:
        body(result)
        rest = SCENARIO_MIN_S - (time.perf_counter() - started)
        if rest > 0:
            ui.idle(rest * 1e3)
    finally:
        dog.stop()
        collections.stop()
    result.checks["full garbage collections"] = collections.text()
    report = dog.report()
    result.seconds = time.perf_counter() - started
    result.ticks = report.ticks
    result.p50_ms = report.p50_ms
    result.p99_ms = report.p99_ms
    result.p99c_ms = report.p99_corrected_ms
    result.max_gap_ms = report.max_gap_ms
    result.stall_count = dog.stall_count
    worst = sorted(report.stalls, key=lambda st: st.duration_ms, reverse=True)[:5]
    result.stalls = [(st.duration_ms, list(st.tasks)) for st in worst]
    print(
        f"  {name}: {result.seconds:.1f} s, max gap {result.max_gap_ms:.1f} ms, "
        f"p99* {result.p99c_ms:.1f} ms, stalls {result.stall_count}",
        flush=True,
    )
    return result


class GcTimes:
    """Durations of Python's garbage collections (``gc.callbacks``; any thread) while running:
    a full collection holds the GIL, so it pauses the UI thread whichever thread triggers it."""

    def __init__(self) -> None:
        self.full: list[float] = []
        self.young_max = 0.0
        self._t0 = 0.0

    def _callback(self, phase: str, info: dict[str, int]) -> None:
        if phase == "start":
            self._t0 = time.perf_counter()
            return
        took = ms_since(self._t0)
        if info.get("generation") == 2:
            self.full.append(took)
        else:
            self.young_max = max(self.young_max, took)

    def start(self) -> None:
        import gc

        gc.callbacks.append(self._callback)

    def stop(self) -> None:
        import gc

        with contextlib.suppress(ValueError):
            gc.callbacks.remove(self._callback)

    def text(self) -> str:
        import gc

        tracked = len(gc.get_objects())
        if not self.full:
            return f"none ({tracked:,} tracked objects)"
        return f"{len(self.full)}, longest {fmt_ms(max(self.full))} ({tracked:,} tracked objects)"


def ci_files(fixtures: Path) -> list[Path]:
    """Every ci fixture file (``bad_*`` included), as scenario R1 and the robustness walk."""
    skip = {"manifest.json", ".generate.lock", "zoo_external.raw"}
    return sorted(p for p in fixtures.iterdir() if p.is_file() and p.name not in skip)


def deep_leaf(path: Path) -> str:
    """Path of the deepest object of ``/deep`` in wide_group.h5 (read with h5py before the
    session starts; the UI process's own code never does this)."""
    import h5py

    with h5py.File(path, "r") as f:
        node: Any = f["/deep"]
        name = "/deep"
        while True:
            groups = [k for k in node if isinstance(node[k], h5py.Group)]
            if not groups:
                leaves = sorted(node)
                return f"{name}/{leaves[0]}" if leaves else name
            name = f"{name}/{groups[0]}"
            node = node[groups[0]]


def wheel(widget: Any, delta: int) -> None:
    """Deliver one mouse-wheel notch to ``widget`` (as the platform would)."""
    from PySide6.QtCore import QPoint, QPointF, Qt
    from PySide6.QtGui import QWheelEvent
    from PySide6.QtWidgets import QApplication

    centre = QPointF(widget.width() / 2, widget.height() / 2)
    event = QWheelEvent(
        centre,
        widget.mapToGlobal(centre),
        QPoint(0, 0),
        QPoint(0, delta),
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
        Qt.ScrollPhase.NoScrollPhase,
        False,
    )
    QApplication.sendEvent(widget, event)


def type_text(ui: Ui, widget: Any, text: str, interval_ms: int) -> None:
    """Key presses into ``widget``, ``interval_ms`` apart (QTest synthesises the events)."""
    from PySide6.QtTest import QTest

    for ch in text:
        QTest.keyClicks(widget, ch)
        ui.idle(interval_ms)


def scroll_to_end(ui: Ui, s: Session, file_id: int, path: str, *, pages: int | None = None) -> int:
    """Tail-paint paging: scroll the tree to the bottom until ``path`` is exhausted (or
    ``pages`` more pages arrived); the view's paint asks for the next page. Returns the rows."""
    node = need(s.model.node_for(file_id, path), "tree node")
    goal = None if pages is None else len(node.names) + pages * 1_000
    while True:
        node = need(s.model.node_for(file_id, path), "tree node")
        have = len(node.names)
        if node.exhausted or (goal is not None and have >= goal):
            return have
        s.view.scrollToBottom()
        ui.wait(functools.partial(_grew, node, have), what=f"next page of {path}", poll_ms=2)


def _grew(node: Any, have: int) -> bool:
    return len(node.names) > have or bool(node.exhausted)


def part_scenarios(ctx: Context, ui: Ui) -> None:
    """Scenarios R1-R7 and R9 of contract 8.3 (watchdog at 5 ms, each at least 5 s); each
    group of scenarios runs on a fresh window and services."""
    for _ in range(ctx.repeats):
        for ids, run in (
            (("R1",), _scenario_r1),
            (("R2", "R3", "R9"), _scenarios_wide),
            (("R4",), _scenario_r4),
            (("R5",), _scenario_r5),
            (("R6",), _scenario_r6),
            (("R7",), _scenario_r7),
        ):
            if any(ctx.wants(i) for i in ids):
                run(ctx, ui)


def _scenario_r1(ctx: Context, ui: Ui) -> None:
    """R1: every ci fixture, bad ones included, opened at once in one window."""
    from tinyh5.services.types import Kind

    s = Session(ui, ctx.work)
    try:
        files = ci_files(ctx.fixtures)

        def r1(res: ScenarioResult) -> None:
            t0 = time.perf_counter()
            before = s.files()
            s.window.opener().open_paths([str(p) for p in files])
            new = s.files() - before

            def settled() -> bool:
                return all(s.model.file_kind(f) in (Kind.FILE, Kind.FILE_ERROR) for f in new)

            ui.wait(settled, what="every fixture opened or failed", poll_ms=5)
            opened = sum(1 for f in new if s.model.file_kind(f) == Kind.FILE)
            res.checks["files"] = f"{len(files)}: {opened} opened, {len(files) - opened} error rows"
            res.checks["all settled after"] = fmt_ms(ms_since(t0))

        ctx.result.scenarios.append(
            run_scenario(ui, s, "R1 open everything", f"{len(files)} ci fixtures", r1)
        )
    finally:
        s.close()


def _scenarios_wide(ctx: Context, ui: Ui) -> None:
    """R2 (browse), R3 (scroll storm) and R9 (type-ahead) on ci /wide, one window."""
    from PySide6.QtCore import Qt, QTimer

    s = Session(ui, ctx.work)
    try:
        o = s.open(ctx.fixtures / "wide_group.h5")

        def r2(res: ScenarioResult) -> None:
            t0 = time.perf_counter()
            s.expand(o.file_id, "/wide")
            rows = scroll_to_end(ui, s, o.file_id, "/wide")
            res.checks["rows loaded by tail-paint paging"] = f"{rows:,} in {ms_since(t0):,.0f} ms"
            node = need(s.model.node_for(o.file_id, "/wide"), "tree node")
            step = max(1, len(node.names) // 50)
            t1 = time.perf_counter()
            for name in node.names[::step][:50]:
                select(s, o.file_id, f"/wide/{name}")
            res.checks["50 selections (inspector + attributes)"] = fmt_ms(ms_since(t1))

        def r3(res: ScenarioResult) -> None:
            s.view.scrollToBottom()
            ui.idle(200)
            viewport = s.view.viewport()
            sent = [0]

            def notch() -> None:
                wheel(viewport, 120 if sent[0] % 4 < 2 else -120)
                sent[0] += 1

            timer = QTimer()
            timer.setTimerType(Qt.TimerType.PreciseTimer)
            timer.setInterval(1)
            timer.timeout.connect(notch)
            timer.start()
            ui.idle(2_000)
            timer.stop()
            end = time.perf_counter()
            complete, _rows = s.wait_badges(o.file_id, "/wide", end)
            res.checks["wheel events in 2 s"] = f"{sent[0]:,}"
            res.checks["viewport complete after the storm"] = fmt_ms(ms_since(end, complete))

        def r9(res: ScenarioResult) -> None:
            s.view.select_flat(s.flat(o.file_id, "/wide/c0000000"))
            s.view.setFocus()
            ui.idle(100)
            pages, badges = s.page_requests, s.badge_requests
            type_text(ui, s.view, "qxzjkvwybg", 50)
            res.checks["page or badge requests while typing"] = str(
                (s.page_requests - pages) + (s.badge_requests - badges)
            )

        fixture = "wide_group (ci, 20,004 links)"
        for scenario, label, body in (
            ("R2", "R2 browse wide", r2),
            ("R3", "R3 scroll storm", r3),
            ("R9", "R9 type-ahead", r9),
        ):
            if scenario == "R2" or ctx.wants(scenario):
                if scenario != "R2" and not ctx.wants("R2") and s.model.loaded_rows < 20_000:
                    s.expand(o.file_id, "/wide")
                    s.load_all(o.file_id, "/wide", rows=20_004)
                if scenario == "R2" and not ctx.wants("R2"):
                    continue
                ctx.result.scenarios.append(run_scenario(ui, s, label, fixture, body))
    finally:
        s.close()


def _scenario_r4(ctx: Context, ui: Ui) -> None:
    """R4: the ci group's local heap does not fit a 64 KiB metadata cache (``huge_heap``):
    badges go to the worker; then, with the worker stopped (degraded mode), 60 one-row badge
    jobs on the I/O thread and a VISIBLE inspect behind them."""
    from tinyh5.core.util import KiB
    from tinyh5.services.io_context import IoContext
    from tinyh5.services.types import Inspected

    def tiny_cache(budget: MemoryBudget, stat: StatProbe) -> IoContext:
        return IoContext(budget, stat_probe=stat, mdc_ceiling=64 * KiB, handle_mdc_max=64 * KiB)

    s = Session(ui, ctx.work, io_context=tiny_cache)
    try:
        o = s.open(ctx.fixtures / "wide_group.h5")

        def r4(res: ScenarioResult) -> None:
            t0, _applied, painted = s.expand(o.file_id, "/wide")
            cap, _cur, _adaptive, huge = s.mdc_status(o.file_id)
            res.checks["metadata cache"] = f"cap {cap / KiB:.0f} KiB, huge_heap {huge}"
            s.wait_badges(o.file_id, "/wide", painted)
            io_badges = [lbl for lbl, _ms in s.io_traces(t0) if lbl.startswith("badges /wide")]
            res.checks["`/wide` badges"] = (
                f"{len(io_badges)} I/O-thread jobs, {s.worker_ops.count('badges')} worker requests"
            )
            # Degraded mode: huge-heap badges one row per I/O job.
            cast(Any, s.services.worker).close()
            ui.wait(lambda: not s.model.worker_available, what="worker stopped")
            node = need(s.model.node_for(o.file_id, "/wide"), "tree node")
            rows = [(r, node.names[r], int(node.kinds[r])) for r in range(200, 260)]
            got: list[float] = []
            token = [0]

            def on_inspected(ev: Inspected) -> None:
                if ev.token == token[0]:
                    got.append(time.perf_counter())

            s.services.browse.inspected.connect(on_inspected)
            since = time.perf_counter()
            s.services.browse.request_badges(o.file_id, node.id, node.gen, "/wide", rows)
            t1 = time.perf_counter()
            token[0] = s.services.browse.inspect(("summary", 0), o.file_id, "/wide/c0000007")
            ui.wait(lambda: bool(got), what="VISIBLE inspect")
            res.checks["VISIBLE inspect behind 60 one-row badge jobs"] = fmt_ms(
                ms_since(t1, got[0])
            )
            ui.wait(s.io_idle, what="badge jobs done", poll_ms=5)
            one_row = [ms for lbl, ms in s.io_traces(since) if lbl.startswith("badges /wide")]
            if one_row:
                res.checks["one-row badge jobs"] = (
                    f"{len(one_row)}, median {fmt_ms(statistics.median(one_row))}, "
                    f"longest {fmt_ms(max(one_row))}"
                )

        ctx.result.scenarios.append(
            run_scenario(ui, s, "R4 metadata burst", "wide_group (ci), 64 KiB cache ceiling", r4)
        )
    finally:
        s.close()


def _scenario_r5(ctx: Context, ui: Ui) -> None:
    """R5: 3,000 cheap I/O jobs (inspects of cached zoo objects) through the I/O service; the
    2,340-field compound is measured on its own (its inspect is Python-heavy, 56-65 ms [R2])."""
    from PySide6.QtCore import QTimer

    from tinyh5.services.io_context import job_inspect
    from tinyh5.services.requests import Priority

    s = Session(ui, ctx.work)
    try:
        o = s.open(ctx.fixtures / "zoo.h5")
        paths: list[str] = []
        for group in ("/dtypes", "/shapes"):
            s.expand(o.file_id, group)
            node = need(s.model.node_for(o.file_id, group), "tree node")
            paths += [f"{group}/{name}" for name in node.names]
        heavy = "/dtypes/compound_wide"
        cheap = [p for p in paths if p != heavy]
        if not cheap or heavy not in paths:
            raise RuntimeError("zoo.h5 lacks the /dtypes and /shapes objects R5 inspects")

        def burst(targets: Sequence[str], total: int, per_tick: int) -> list[Outcome]:
            done: list[Outcome] = []
            queued = [0]

            def tick() -> None:
                for _ in range(per_tick):
                    if queued[0] >= total:
                        timer.stop()
                        return
                    path = targets[queued[0] % len(targets)]
                    s.services.io.submit(
                        Priority.VISIBLE,
                        ("summary", 0),
                        functools.partial(
                            job_inspect,
                            token_id=queued[0],
                            view=("summary", 0),
                            file_id=o.file_id,
                            path=path,
                        ),
                        done.append,
                        label=f"inspect {path}",
                    )
                    queued[0] += 1

            timer = QTimer()
            timer.setInterval(10)
            timer.timeout.connect(tick)
            timer.start()
            ui.wait(lambda: len(done) >= total, 120.0, what=f"{total:,} inspects", poll_ms=5)
            return done

        def r5(res: ScenarioResult) -> None:
            burst(cheap, len(cheap), 100)  # every object once: cached from here on
            t0 = time.perf_counter()
            done = burst(cheap, 3_000, 100)
            res.checks["3,000 inspects (100 submitted per 10 ms)"] = (
                f"{fmt_ms(ms_since(t0))}, {sum(1 for d in done if not d.ok)} failed, "
                f"{len(cheap)} objects"
            )

        def r5b(res: ScenarioResult) -> None:
            t0 = time.perf_counter()
            burst([heavy], 20, 1)
            jobs = [ms for lbl, ms in s.io_traces(t0) if lbl == f"inspect {heavy}"]
            res.checks["inspect job"] = (
                f"median {fmt_ms(statistics.median(jobs))}, longest {fmt_ms(max(jobs))}"
                if jobs
                else "?"
            )

        ctx.result.scenarios.append(
            run_scenario(ui, s, "R5 cached burst", "zoo (ci), every /dtypes and /shapes child", r5)
        )
        ctx.result.scenarios.append(
            run_scenario(
                ui, s, "R5b 2,340-field compound", "zoo (ci) `/dtypes/compound_wide` × 20", r5b
            )
        )
    finally:
        s.close()


def _scenario_r6(ctx: Context, ui: Ui) -> None:
    """R6: the filter over 300,000 loaded names, six keystrokes 50 ms apart, then cleared."""
    names = ctx.generated.get("names")
    if not names:
        return
    s = Session(ui, ctx.work)
    try:
        o = s.open(names)
        for g in range(FILTER_GROUPS):
            s.expand(o.file_id, f"/g{g}")
            s.load_all(o.file_id, f"/g{g}", rows=FILTER_LINKS)

        def r6(res: ScenarioResult) -> None:
            panel = s.window.tree_panel()
            controller = panel.filter_controller
            panel.filter_edit.setFocus()
            t0 = time.perf_counter()
            type_text(ui, panel.filter_edit, "c00999", 50)
            ui.wait(lambda: s.model.filtering and not controller.running, what="filter done")
            last = controller.result
            res.checks["typing + scan"] = fmt_ms(ms_since(t0))
            res.checks["matches"] = f"{last.matched:,} of {last.scanned_rows:,}" if last else "?"
            ui.idle(500)
            t1 = time.perf_counter()
            panel.filter_edit.clear()
            ui.wait(lambda: not s.model.filtering, what="filter cleared")
            res.checks["clear (back to the whole tree)"] = fmt_ms(ms_since(t1))

        ctx.result.scenarios.append(
            run_scenario(ui, s, "R6 filter", f"generated, {s.model.loaded_rows:,} rows", r6)
        )
    finally:
        s.close()


def _scenario_r7(ctx: Context, ui: Ui) -> None:
    """R7: Go to Path to the 1,024-deep leaf of ci wide_group, then Back."""
    wide_path = ctx.fixtures / "wide_group.h5"
    leaf = deep_leaf(wide_path)
    s = Session(ui, ctx.work)
    try:
        o = s.open(wide_path)
        nav = s.window.navigation()

        def at(path: str) -> bool:
            ref = s.view.current_ref()
            return ref is not None and ref.path == path and not nav.busy

        nav.go(o.file_id, "/deep")  # pushes: Back returns here
        ui.wait(lambda: at("/deep"), what="/deep selected", poll_ms=5)

        def r7(res: ScenarioResult) -> None:
            t0 = time.perf_counter()
            nav.go(o.file_id, leaf)
            ui.wait(lambda: at(leaf), 120.0, what="deep leaf selected", poll_ms=5)
            res.checks[f"go to the leaf ({leaf.count('/'):,} path components)"] = fmt_ms(
                ms_since(t0)
            )
            t1 = time.perf_counter()
            nav.back()
            ui.wait(lambda: at("/deep"), what="back at /deep", poll_ms=5)
            res.checks["back"] = fmt_ms(ms_since(t1))

        ctx.result.scenarios.append(
            run_scenario(ui, s, "R7 deep chain", "wide_group (ci), 1,024 levels", r7)
        )
    finally:
        ctx.result.worker_rss = rss_of(s.worker_pid())
        s.close()


def part_l1(ctx: Context, ui: Ui) -> None:
    """L1 (contract 8.3) on the 2,000,004-link file: open, expand ``/wide``, first page,
    badges of one screen, scroll 20 pages, the worker count, Go to Path ``c1500000`` (worker
    locate + rebase), filter "c19"; once at the default ceiling and once at a 32 MiB ceiling
    (the 44 MiB heap cannot be kept: ``huge_heap``, badges in the worker), ``--repeats``
    times."""
    for _ in range(ctx.repeats):
        _l1_run(ctx, ui, ceiling=None, label="default ceiling")
        _l1_run(ctx, ui, ceiling=32 * 2**20, label="32 MiB ceiling")


def _l1_run(ctx: Context, ui: Ui, *, ceiling: int | None, label: str) -> None:
    from tinyh5.services.io_context import IoContext

    path = need(ctx.wide_2m, "--wide-2m")
    factory = None
    if ceiling is not None:
        cap = ceiling

        def factory(budget: MemoryBudget, stat: StatProbe) -> IoContext:
            return IoContext(budget, stat_probe=stat, mdc_ceiling=cap)

    s = Session(ui, ctx.work, io_context=factory)
    try:

        def l1(res: ScenarioResult) -> None:
            t0 = time.perf_counter()
            o = s.open(path)
            res.checks["open → root painted"] = fmt_ms(ms_since(o.t0, o.t_painted))
            t_expand, _applied, painted = s.expand(o.file_id, "/wide")
            res.checks["expand → first page painted"] = fmt_ms(ms_since(t_expand, painted))
            complete, rows = s.wait_badges(o.file_id, "/wide", painted)
            res.checks["badges of one screen"] = (
                f"{fmt_ms(ms_since(painted, complete))} ({rows} rows)"
            )
            t1 = time.perf_counter()
            loaded = scroll_to_end(ui, s, o.file_id, "/wide", pages=20)
            res.checks["scroll 20 pages (tail-paint paging)"] = (
                f"{fmt_ms(ms_since(t1))} ({loaded:,} rows)"
            )
            node = need(s.model.node_for(o.file_id, "/wide"), "tree node")
            ui.wait(lambda: node.total is not None, 60.0, what="worker count of /wide")
            res.checks["worker count arrived after the expand"] = (
                f"{fmt_ms(ms_since(t_expand))} ({node.total:,} links)"
            )
            nav = s.window.navigation()
            target = "/wide/c1500000"
            t2 = time.perf_counter()
            nav.go(o.file_id, target)

            def at_target() -> bool:
                ref = s.view.current_ref()
                return ref is not None and ref.path == target and not nav.busy

            ui.wait(at_target, 60.0, what=f"{target} selected", poll_ms=5)
            res.checks["Go to Path c1500000 (locate + rebase)"] = fmt_ms(ms_since(t2))
            panel = s.window.tree_panel()
            controller = panel.filter_controller
            t3 = time.perf_counter()
            type_text(ui, panel.filter_edit, "c19", 50)
            ui.wait(lambda: not controller.running, what="filter c19")
            result = controller.result
            res.checks['filter "c19"'] = (
                f"{fmt_ms(ms_since(t3))} ({result.matched:,} matches in "
                f"{result.scanned_rows:,} loaded names)"
                if result
                else fmt_ms(ms_since(t3))
            )
            panel.filter_edit.clear()
            ui.wait(lambda: not s.model.filtering, what="filter cleared")
            io_badges = [lbl for lbl, _ms in s.io_traces(t0) if lbl.startswith("badges /wide")]
            res.checks["`/wide` badges"] = (
                f"{len(io_badges)} I/O-thread jobs, {s.worker_ops.count('badges')} worker requests"
            )
            cap_now, cur, _adaptive, huge = s.mdc_status(o.file_id)
            res.checks["metadata cache"] = (
                f"cap {cap_now / 2**20:.0f} MiB, {cur / 2**20:.1f} MiB cached, huge_heap {huge}"
            )

        ctx.result.scenarios.append(
            run_scenario(ui, s, f"L1 ({label})", "wide_group (full, 2,000,004 links)", l1)
        )
    finally:
        ctx.result.worker_rss = max(ctx.result.worker_rss or 0, rss_of(s.worker_pid()) or 0)
        s.close()


# ------------------------------------------------------------------------------ start-up
_LOG_TIME: Final = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d{3}) ")


def _log_times(log_file: Path, messages: Sequence[str]) -> dict[str, float]:
    """Epoch time of the first log line containing each of ``messages``."""
    found: dict[str, float] = {}
    if not log_file.exists():
        return found
    for line in log_file.read_text("utf-8", errors="replace").splitlines():
        match = _LOG_TIME.match(line)
        if match is None:
            continue
        for message in messages:
            if message not in found and message in line:
                when = dt.datetime.strptime(match.group(1), "%Y-%m-%d %H:%M:%S,%f")
                found[message] = when.timestamp()
    return found


def part_startup(ctx: Context, _ui: Ui | None) -> None:
    """``python -m tinyh5 zoo.h5 /dtypes`` from launch to "event loop running" (logged right
    after the window is shown) and to "background worker ready", in fresh processes with
    their own settings and log folders; ``--version`` (no Qt import). Peak RSS of the app
    process from ``/usr/bin/time -l`` (macOS) when it exists."""
    zoo = ctx.fixtures / "zoo.h5"
    timer = Path("/usr/bin/time")
    shown = Timing(
        'Cold start: launch → window shown ("event loop running")',
        "zoo.h5 /dtypes",
        key="startup",
    )
    python = Timing("Launch → `main()` started (interpreter, imports before Qt)", "zoo.h5 /dtypes")
    worker = Timing("Launch → background worker ready", "zoo.h5 /dtypes")
    version = Timing("`python -m tinyh5 --version` (no Qt import)", "—")
    peaks: list[int] = []
    for run in range(ctx.runs):
        folder = ctx.work / f"startup{run}"
        env = dict(
            os.environ,
            TINYH5_APP_DIR=str(folder),
            TINYH5_TEST_QUIT_AFTER_MS="300",
            QT_QPA_PLATFORM="offscreen",
        )
        command = [sys.executable, "-m", "tinyh5", str(zoo), "/dtypes"]
        if platform.system() == "Darwin" and timer.exists():
            command = [str(timer), "-l", *command]
        launched = time.time()
        proc = subprocess.run(
            command, env=env, capture_output=True, text=True, timeout=120, check=False
        )
        if proc.returncode != 0:
            raise RuntimeError(f"tinyh5 exited with {proc.returncode}: {proc.stderr[-2000:]}")
        match = re.search(r"(\d+)\s+maximum resident set size", proc.stderr)
        if match:
            peaks.append(int(match.group(1)))
        times = _log_times(
            folder / "log" / "tinyh5.log",
            ("starting; command line", "event loop running", "background worker ready"),
        )
        for row, key in (
            (python, "starting; command line"),
            (shown, "event loop running"),
            (worker, "background worker ready"),
        ):
            if key in times:
                row.values.append((times[key] - launched) * 1e3)
        started = time.perf_counter()
        subprocess.run(
            [sys.executable, "-m", "tinyh5", "--version"],
            capture_output=True,
            timeout=60,
            check=True,
        )
        version.values.append(ms_since(started))
    note = "log timestamps have 1 ms resolution; offscreen platform (font aliases ~95 ms)"
    shown.note = note
    ctx.result.timings += [python, shown, worker, version]
    if peaks:
        ctx.result.facts["app peak RSS"] = (
            f"{fmt_mb(int(statistics.median(peaks)))} median of {len(peaks)} sessions "
            f"(zoo.h5 open, /dtypes selected; worker process not included)"
        )


# ------------------------------------------------------------------------------ native
def part_native(ctx: Context, ui: Ui) -> None:
    """The platform's own Qt plugin (cocoa on macOS), a visible window for under a minute:
    open and first page painted, tree paint cost at the screen's device pixel ratio, theme
    switch, and timer lateness with the window visible (6 s), just minimized (2 s, the
    minimize animation) and minimized (36 s, App Nap)."""
    s = Session(ui, ctx.work)
    try:
        screen = s.window.screen()
        ctx.result.facts["screen"] = (
            f"{screen.name()} {screen.size().width()}×{screen.size().height()} pt, "
            f"device pixel ratio {s.window.devicePixelRatioF():g}"
        )
        opens = Timing("Open `zoo.h5` → root rows painted (native)", "zoo (ci)")
        for _ in range(ctx.runs):
            o = s.open(ctx.fixtures / "zoo.h5")
            opens.values.append(ms_since(o.t0, o.t_painted))
            s.close_file(o.file_id)
        wide = s.open(ctx.fixtures / "wide_group.h5")
        t0, _applied, shown = s.expand(wide.file_id, "/wide")
        s.wait_badges(wide.file_id, "/wide", shown)
        rows = len(s.visible_rows_of(wide.file_id, "/wide"))
        first = Timing("Expand `/wide` → first page painted (native)", "wide_group (ci)")
        first.values.append(ms_since(t0, shown))
        painted = paint_durations(ui, s, 4 * ctx.runs)
        viewport = s.view.viewport()
        paint = Timing(
            "Tree viewport paint (native)",
            f"wide_group (ci), {rows} rows with badges, tree pane {viewport.width()}"
            f"×{viewport.height()} pt",
            painted,
        )
        select(s, wide.file_id, "/wide/c0000010")
        ui.idle(300)
        apply, total = theme_switches(ui, s, ctx.runs)
        size = s.window.size()
        themes = Timing(
            "Theme switch: apply + full window repaint (native)",
            f"main window {size.width()}×{size.height()} pt",
            total,
            target_ms=THEME_TARGET_MS,
            target="≤ 16 ms",
            key="theme_native",
        )
        themes.extra = {"apply alone": fmt_range(apply)}
        ctx.result.timings += [opens, first, paint, themes]
        for phase, seconds, minimize in (
            ("visible", 6.0, False),
            ("just minimized (includes the minimize animation)", 2.0, True),
            ("minimized, the next 36 s (App Nap)", 36.0, False),
        ):
            if minimize:
                s.window.showMinimized()
            dog = ui.watchdog(s)
            began = time.perf_counter_ns()
            dog.start()
            ui.idle(seconds * 1e3)
            dog.stop()
            report = dog.report()
            worst = sorted(report.stalls, key=lambda st: st.duration_ms, reverse=True)[:5]
            ctx.result.scenarios.append(
                ScenarioResult(
                    f"Idle 5 ms timer, window {phase}",
                    "native",
                    seconds=seconds,
                    ticks=report.ticks,
                    p50_ms=report.p50_ms,
                    p99_ms=report.p99_ms,
                    p99c_ms=report.p99_corrected_ms,
                    max_gap_ms=report.max_gap_ms,
                    stall_count=dog.stall_count,
                    stalls=[
                        (st.duration_ms, [f"{(st.at_ns - began) / 1e9:.2f} s into the phase"])
                        for st in worst
                    ],
                    note=f"expected {seconds * 1e3 / WATCHDOG_INTERVAL_MS:,.0f} ticks",
                )
            )
        s.window.showNormal()
        ui.idle(200)
    finally:
        s.close()


# ============================================================================== child process
PART_FUNCS: Final[dict[str, Callable[[Context, Any], None]]] = {
    "open": part_open,
    "wide2m": part_wide2m,
    "worker": part_worker,
    "ui": part_ui,
    "scenarios": part_scenarios,
    "l1": part_l1,
    "startup": part_startup,
    "native": part_native,
}
#: Parts that start no Qt in their own process.
NO_QT_PARTS: Final = frozenset({"startup"})


def child_main(args: argparse.Namespace) -> int:
    """Run one part in this process and write its ``PartResult`` as JSON."""
    import traceback

    logging.basicConfig(
        level=logging.WARNING, stream=sys.stderr, format="%(levelname)s %(name)s: %(message)s"
    )
    errors = ErrorLog()
    logging.getLogger("tinyh5").addHandler(errors)
    result = PartResult(args.part)
    started = time.perf_counter()
    ctx = Context(
        fixtures=args.fixtures,
        wide_2m=args.wide_2m,
        runs=args.runs,
        work=args.work,
        generated=json.loads(args.generated or "{}"),
        result=result,
        scenarios=frozenset(x.strip() for x in (args.scenarios or "").split(",") if x.strip()),
        repeats=args.repeats,
    )
    code = 0
    try:
        ui = None
        if args.part not in NO_QT_PARTS:
            ui = Ui()
            result.facts["qt platform"] = ui.platform
            result.facts["qt version"] = ui.qt_version
            result.facts["data_font() first call"] = fmt_ms(ui.data_font_ms)
        PART_FUNCS[args.part](ctx, ui)
    except Exception:
        result.errors.append(traceback.format_exc()[-4000:])
        code = 1
    result.errors += errors.records
    result.rss_peak = rss_peak()
    result.seconds = time.perf_counter() - started
    args.part_out.write_text(json.dumps(result.to_json()), encoding="utf-8")
    sys.stdout.flush()
    sys.stderr.flush()
    # The services are shut down; skip interpreter finalization of Qt and h5py objects.
    os._exit(code)


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0] if __doc__ else None)
    parser.add_argument("--fixtures", type=Path, default=REPO_ROOT / "fixtures")
    parser.add_argument(
        "--wide-2m",
        type=Path,
        default=Path(os.environ["TINYH5_WIDE_2M"]) if os.environ.get("TINYH5_WIDE_2M") else None,
        help="the full-profile wide_group.h5 (2,000,004 links); default $TINYH5_WIDE_2M",
    )
    parser.add_argument("--runs", type=int, default=7, help="runs per measurement (median)")
    parser.add_argument("--doc", type=Path, default=DEFAULT_DOC)
    parser.add_argument("--no-write", action="store_true", help="print the section only")
    parser.add_argument(
        "--native", action="store_true", help="also run the native-platform part (shows a window)"
    )
    parser.add_argument("--only", help="comma-separated parts to run (default: all)")
    parser.add_argument("--work", type=Path, help="folder for generated files (default: temp)")
    parser.add_argument(
        "--results", type=Path, help="keep each part's JSON here (and reuse with --reuse)"
    )
    parser.add_argument(
        "--reuse", action="store_true", help="reuse JSON in --results for parts not run now"
    )
    parser.add_argument(
        "--render-only",
        action="store_true",
        help="measure nothing: rewrite the section from the JSON in --results",
    )
    parser.add_argument(
        "--scenarios", help="comma-separated scenario ids for the scenarios part (e.g. R1,R6)"
    )
    parser.add_argument(
        "--repeats", type=int, default=3, help="runs of each scenario and of L1 (default 3)"
    )
    parser.add_argument("--part", choices=PARTS, help=argparse.SUPPRESS)
    parser.add_argument("--part-out", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--generated", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.runs < 1:
        parser.error("--runs must be at least 1")
    if args.wide_2m is not None and not args.wide_2m.is_file():
        parser.error(f"--wide-2m {args.wide_2m} is not a file")
    return args


# ============================================================================== parent process
@dataclass
class Machine:
    lines: list[str] = field(default_factory=list)
    swap: list[tuple[str, str]] = field(default_factory=list)  # (moment, reading)
    generated: list[str] = field(default_factory=list)
    date: str = field(default_factory=lambda: dt.date.today().isoformat())
    seconds: float = 0.0

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self)), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> Machine:
        data = json.loads(path.read_text("utf-8"))
        data["swap"] = [(str(a), str(b)) for a, b in data.get("swap", [])]
        return cls(**data)


def cpu_name() -> str:
    if platform.system() == "Darwin":
        name = run_text(["sysctl", "-n", "machdep.cpu.brand_string"]).strip()
        if name:
            return name
    return platform.processor() or platform.machine()


def os_name() -> str:
    if platform.system() == "Darwin":
        return f"macOS {platform.mac_ver()[0]} (Darwin {platform.release()})"
    return platform.platform()


def ram_text() -> str:
    from tinyh5.core.sysmem import physical_ram_bytes

    ram = physical_ram_bytes()
    return f"{ram / 2**30:.1f} GB" if ram else "unknown"


def storage_kind(path: Path) -> str:
    """ "SSD" / "rotational" where the OS says so (macOS), else "not detected"."""
    if platform.system() != "Darwin":
        return "not detected"
    lines = run_text(["df", "-P", str(path)]).splitlines()
    if len(lines) < 2:
        return "not detected"
    for line in run_text(["diskutil", "info", lines[1].split()[0]]).splitlines():
        if "Solid State:" in line:
            return "SSD" if line.split(":", 1)[1].strip() == "Yes" else "rotational"
    return "not detected"


def network_mounts() -> list[str]:
    """Mounted SMB / NFS / AFP / WebDAV file systems (``mount``), for open question 11.3 #7."""
    kinds = ("smbfs", "nfs", "afpfs", "webdav", "cifs")
    return [
        line.strip()
        for line in run_text(["mount"]).splitlines()
        if any(f"({k}" in line or f" {k} " in line for k in kinds)
    ]


def load_text() -> str:
    try:
        one, five, fifteen = os.getloadavg()
    except (AttributeError, OSError):
        return "not available"
    return f"{one:.2f} / {five:.2f} / {fifteen:.2f} (1 / 5 / 15 min)"


def machine_lines(args: argparse.Namespace) -> list[str]:
    from tinyh5.core.util import library_versions

    v = library_versions()
    import importlib.metadata as md

    try:
        pyside = md.version("PySide6-Essentials")
    except md.PackageNotFoundError:
        pyside = "not installed"
    return [
        (
            f"* {os_name()}, {platform.machine()}; CPU: {cpu_name()} ({os.cpu_count()} cores); "
            f"RAM: {ram_text()}."
        ),
        f"* Fixture storage: {storage_kind(args.fixtures)}.",
        (
            f"* Python {v.get('python', '?')}, h5py {v.get('h5py', '?')}, "
            f"HDF5 {v.get('hdf5', '?')}, hdf5plugin {v.get('hdf5plugin', '?')}, "
            f"numpy {v.get('numpy', '?')}, "
            f"PySide6-Essentials {pyside}."
        ),
        f"* Fixtures: ci profile from `scripts/make_fixtures.py` in `{args.fixtures.name}/`"
        + (
            f"; the full-profile `wide_group.h5` (2,000,004 links, "
            f"{args.wide_2m.stat().st_size / 1e6:,.0f} MB) from `--wide-2m`."
            if args.wide_2m is not None
            else "; no full-profile file (`--wide-2m` not given): its rows are skipped."
        ),
        "* A desktop in normal use: other programs (and other test runs) were not stopped.",
    ]


def generate_files(work: Path, parts: Sequence[str], machine: Machine) -> dict[str, str]:
    """Write the generated test files the selected parts need (child processes)."""
    out: dict[str, str] = {}
    wanted = [
        (
            "chunks",
            "worker",
            MAKE_CHUNKS,
            "many_chunks.h5",
            (BIG_CHUNKS,),
            (
                f"`many_chunks.h5`: `/big`, {BIG_CHUNKS:,} one-element chunks (v1 B-tree index), "
                "beside 50 small datasets"
            ),
        ),
        (
            "vlen",
            "worker",
            MAKE_VLEN,
            "vlen_attr.h5",
            (VLEN_ELEMENTS,),
            (
                f"`vlen_attr.h5`: `/g` with a {VLEN_ELEMENTS:,}-element variable-length string "
                "attribute"
            ),
        ),
        (
            "names",
            "ui",
            MAKE_NAMES,
            "names_300k.h5",
            (FILTER_GROUPS, FILTER_LINKS),
            (
                f"`names_300k.h5`: {FILTER_GROUPS} old-style groups of {FILTER_LINKS:,} hard links "
                "each (8-character names)"
            ),
        ),
    ]
    for key, part, script, name, params, text in wanted:
        if part in parts or (key == "names" and "scenarios" in parts):
            path = work / name
            seconds = generate(script, path, *params)
            out[key] = str(path)
            machine.generated.append(
                f"* {text}; {path.stat().st_size / 1e6:,.1f} MB, written in {seconds:.1f} s."
            )
    return out


def run_part(
    part: str,
    args: argparse.Namespace,
    work: Path,
    results: Path,
    generated: dict[str, str],
    *,
    repeats: int | None = None,
    tag: str = "",
) -> PartResult:
    out = results / f"{part}{tag}.json"
    out.unlink(missing_ok=True)
    # Strict timing as rule 0.10 says for this script (no part asserts a limit; anything that
    # reads tests/timing.py sees the local values).
    env = dict(os.environ, TINYH5_APP_DIR=str(work / "app"), TINYH5_STRICT_TIMING="1")
    if part == "native":
        env.pop("QT_QPA_PLATFORM", None)
    else:
        env["QT_QPA_PLATFORM"] = "offscreen"
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--part", part,
        "--part-out", str(out),
        "--fixtures", str(args.fixtures),
        "--runs", str(args.runs),
        "--repeats", str(args.repeats if repeats is None else repeats),
        "--work", str(work / part),
        "--generated", json.dumps(generated),
    ]  # fmt: skip
    if args.wide_2m is not None:
        command += ["--wide-2m", str(args.wide_2m)]
    if args.scenarios:
        command += ["--scenarios", args.scenarios]
    (work / part).mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    try:
        subprocess.run(command, env=env, timeout=PART_TIMEOUT_S, check=False)
    except subprocess.TimeoutExpired:
        return PartResult(part, errors=[f"timed out after {PART_TIMEOUT_S} s"])
    if not out.exists():
        return PartResult(part, errors=["the part's process wrote no result"])
    result = PartResult.from_json(json.loads(out.read_text("utf-8")))
    print(f"part {part}: {time.perf_counter() - started:.0f} s", flush=True)
    return result


def render_only(args: argparse.Namespace) -> int:
    """``--render-only``: rewrite the section from the JSON of an earlier run (``--results``)."""
    folder = need(args.results, "--results")
    machine_file = folder / "machine.json"
    if not machine_file.exists():
        raise SystemExit(f"{machine_file} does not exist: run the measurement with --results first")
    return finish(load_results(folder), Machine.load(machine_file), args)


def parent_main(args: argparse.Namespace) -> int:
    selected = [p.strip() for p in (args.only or "").split(",") if p.strip()] or [
        p for p in PARTS if p != "native" or args.native
    ]
    unknown = sorted(set(selected) - set(PARTS))
    if unknown:
        raise SystemExit(f"unknown parts {unknown}; expected some of {PARTS}")
    temporary = args.work is None
    work = Path(tempfile.mkdtemp(prefix="tinyh5-m2-")) if temporary else args.work
    work.mkdir(parents=True, exist_ok=True)
    results_dir = args.results if args.results is not None else work / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    machine = Machine(machine_lines(args))
    machine.swap.append(("before the run", swap_used_mb()))
    machine.lines.append(f"* Load average when the run started: {load_text()}.")
    started = time.perf_counter()
    results: dict[str, PartResult] = {}
    try:
        to_run = []
        for part in selected:
            if part in NEEDS_2M and args.wide_2m is None:
                results[part] = PartResult(part, skipped="no `--wide-2m` file")
            else:
                to_run.append(part)
        generated = generate_files(work, to_run, machine)
        for part in to_run:
            if part in REPEATED_PARTS:
                for old in results_dir.glob(f"{part}-*.json"):
                    old.unlink()
                # One process per repeat: a long-lived process that built several windows
                # accumulates objects, and its full garbage collections grew from 8 to 128 ms
                # over three in-process repeats (the app builds one window per process).
                runs = [
                    run_part(part, args, work, results_dir, generated, repeats=1, tag=f"-{i}")
                    for i in range(args.repeats)
                ]
                results[part] = merge_parts(part, runs)
            else:
                results[part] = run_part(part, args, work, results_dir, generated)
            machine.swap.append((f"after part `{part}`", swap_used_mb()))
    finally:
        for key in ("many_chunks.h5", "vlen_attr.h5", "names_300k.h5"):
            (work / key).unlink(missing_ok=True)
        if temporary and args.results is None:
            shutil.rmtree(work, ignore_errors=True)
    if args.reuse and args.results is not None:
        for part, saved in load_results(args.results).items():
            results.setdefault(part, saved)
    machine.lines.append(f"* Load average when the run ended: {load_text()}.")
    machine.seconds = time.perf_counter() - started
    if results_dir.is_dir():  # kept (--results or --work): --render-only can reuse it
        machine.save(results_dir / "machine.json")
    return finish(results, machine, args)


def load_results(folder: Path) -> dict[str, PartResult]:
    """Every part's saved JSON in ``folder`` (per-repeat files merged)."""
    out: dict[str, PartResult] = {}
    for part in PARTS:
        paths = sorted(folder.glob(f"{part}-*.json")) or [folder / f"{part}.json"]
        found = [
            PartResult.from_json(json.loads(p.read_text("utf-8"))) for p in paths if p.exists()
        ]
        if found:
            out[part] = merge_parts(part, found)
    return out


def finish(results: dict[str, PartResult], machine: Machine, args: argparse.Namespace) -> int:
    """Render the section, write it into the report and report part errors."""
    text = render(results, machine, args)
    print(text)
    if not args.no_write:
        write_section(args.doc, text)
        print(f"wrote {args.doc}")
    failed = [p for p, r in results.items() if r.errors]
    for part in failed:
        print(f"part {part} reported errors:\n" + "\n".join(results[part].errors), file=sys.stderr)
    return 1 if failed else 0


# ------------------------------------------------------------------------------ report
METHOD: Final = """\
* Every part runs in a process of its own on the application's real services and window:
  `app.build_services` (the I/O thread in thread mode, the spawned worker process, the stat
  probe) and `MainWindow` at its default layout, on the default memory budget (25 % of RAM,
  clamped to 256 MB-2 GB). Qt runs offscreen (device pixel ratio 1; the offscreen screen is
  800 × 800, so the window is smaller than its 1200 × 800 default) except in the native part.
  The switch interval is 1 ms, as in `app.main`.
* Timestamps are `time.perf_counter` on the UI thread. "Painted" is the end of the tree view's
  first `paintEvent` after the event (the script wraps `FlatTreeModel.rows_painted`, which the
  view calls after its base paint); "in the model" is the model's `fileReady` / `pageApplied`
  signal; I/O job times come from the I/O service's task trace.
* Each timing row is the median of {runs} runs, the range in brackets (rows that pool several
  samples per run say so in their notes). Files are opened through the open controller (as a
  drop or the Open dialog does) and closed after each run, so every run starts on a fresh HDF5
  handle with empty HDF5 caches. The operating system's page cache is warm (dropping it needs
  root), so no number includes disk latency.
* Responsiveness: an `EventLoopWatchdog` at {interval} ms on the UI thread (stalls from
  {stall:.0f} ms, attributed to the I/O jobs that overlap them); each scenario lasts at least
  {minimum:.0f} s and runs {repeats}, each run in a fresh process (window and services), with
  `gc.freeze()` after start-up as in `app.main`. Pass
  (contract 8.3, local limits): largest raw tick gap ≤ {gap:.0f} ms and
  coordinated-omission-corrected p99 (p99\\*) ≤ {p99c:.0f} ms. The driver's own work (the
  scripted events and a 1-5 ms polling timer) is inside the numbers."""


def _cell(text: str) -> str:
    return text.replace("|", "\\\\|").replace("\n", " ")


def timing_table(rows: Sequence[Timing], *, show_fixture: bool = True) -> str:
    head = "| Action |" + (" Fixture |" if show_fixture else "")
    head += " Median (range) | Target | Result | Details |\n|---|"
    head += "---|" if show_fixture else ""
    head += "---|---|---|---|"
    lines = [head]
    for row in rows:
        details = [f"{k}: {v}" for k, v in row.extra.items()]
        if row.note:
            details.append(row.note)
        fixture = f" {_cell(row.fixture)} |" if show_fixture else ""
        lines.append(
            f"| {_cell(row.name)} |{fixture} {fmt_range(row.values)} | {row.target or '—'} | "
            f"{row.verdict() if row.values else 'not measured'} | "
            f"{_cell('; '.join(details)) or '—'} |"
        )
    return "\n".join(lines)


def _by_key(results: dict[str, PartResult], key: str) -> list[Timing]:
    return [t for r in results.values() for t in r.timings if t.key == key and t.values]


def _target_rows(results: dict[str, PartResult]) -> list[str]:
    rows: list[str] = []

    def add(target: str, threshold: str, measured: str, verdict: str) -> None:
        rows.append(f"| {target} | {threshold} | {measured} | {verdict} |")

    opens = _by_key(results, "open")
    if opens:
        worst = max(opens, key=lambda t: t.median or 0.0)
        ok = all((t.median or 0) < OPEN_TARGET_MS for t in opens)
        add(
            "Open any file and show the root (request → root rows painted)",
            "< 1 s",
            f"{len(opens)} files, every median ≤ {fmt_ms(worst.median)} (slowest: "
            f"{worst.name.split('`')[1]})",
            "meets" if ok else "**misses**",
        )
    for key, label in (("first_page", "default ceiling"), ("first_page_32", "32 MiB ceiling")):
        for t in _by_key(results, key):
            add(
                f"Expand the 2M-child group: first page painted ({label})",
                "< 300 ms",
                fmt_range(t.values),
                t.verdict(),
            )
    for t in _by_key(results, "badges"):
        add(
            "Badges of one screen in the 2M group after the cap raise",
            "measure, report (L1: < 150 ms)",
            f"{fmt_range(t.values)} ({t.extra.get('rows', '?')} rows)",
            t.verdict(),
        )
    for t in _by_key(results, "badges_32"):
        add(
            "Badges of one screen in the 2M group at a 32 MiB ceiling (worker)",
            "measure, report",
            f"{fmt_range(t.values)} ({t.extra.get('rows', '?')} rows, 300 ms debounce included)",
            "n/a",
        )
    inserts = _by_key(results, "insert")
    if inserts:
        worst = max(inserts, key=lambda t: t.median or 0.0)
        add(
            "Page insert at any loaded size (model + view)",
            "≤ 5 ms",
            f"medians {', '.join(fmt_ms(t.median) for t in inserts)}; slowest single insert "
            f"{fmt_ms(max(max(t.values) for t in inserts))}",
            worst.verdict(),
        )
    for key, label in (("theme", "offscreen"), ("theme_native", "native")):
        for t in _by_key(results, key):
            add(
                f"Theme switch apply + repaint ({label})",
                "≤ 16 ms",
                fmt_range(t.values),
                t.verdict(),
            )
    for t in _by_key(results, "slice"):
        verdict = "meets" if max(t.values) <= FILTER_SLICE_TARGET_MS else "**misses**"
        add(
            "Filter keystroke UI cost: each slice",
            "≤ 20 ms",
            f"median {fmt_ms(t.median)}, largest {fmt_ms(max(t.values))} ({len(t.values)} slices)",
            verdict,
        )
    for t in _by_key(results, "typeahead"):
        verdict = "meets" if max(t.values) <= TYPEAHEAD_TARGET_MS else "**misses**"
        add(
            "Type-ahead keystroke (no match, 20,004 siblings)",
            "≤ 16 ms",
            f"median {fmt_ms(t.median)}, largest {fmt_ms(max(t.values))}",
            verdict,
        )
    for t in _by_key(results, "startup"):
        add("Cold start to window shown", "report", fmt_range(t.values), "n/a")
    scenarios = [sc for r in results.values() for sc in r.scenarios if sc.fixture != "native"]
    if scenarios:
        passed = sum(1 for sc in scenarios if sc.verdict() == "passes")
        worst_sc = max(scenarios, key=lambda sc: sc.max_gap_ms)
        add(
            "Responsiveness: no stall over 100 ms, p99\\* ≤ 50 ms (scenarios R1-R7, R9, L1)",
            "max gap ≤ 100 ms, p99\\* ≤ 50 ms",
            f"{passed} of {len(scenarios)} runs pass; largest gap {fmt_ms(worst_sc.max_gap_ms)} "
            f"({worst_sc.name})",
            "meets" if passed == len(scenarios) else "**misses**",
        )
    return rows


def scenario_table(scenarios: Sequence[ScenarioResult]) -> str:
    groups: dict[str, list[ScenarioResult]] = {}
    for sc in scenarios:
        groups.setdefault(sc.name, []).append(sc)
    lines = [
        (
            "| Scenario | Fixture | Runs | Max gap per run | p99\\* per run | p99 (median) "
            "| Stalls ≥ 50 ms (all runs) | Result |"
        ),
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, runs in groups.items():
        gaps = " / ".join(f"{sc.max_gap_ms:.1f}" for sc in runs)
        p99c = " / ".join(f"{sc.p99c_ms:.1f}" for sc in runs)
        p99 = statistics.median(sc.p99_ms for sc in runs)
        stalls = sum(sc.stall_count for sc in runs)
        ok = all(sc.verdict() == "passes" for sc in runs)
        result = (
            "passes"
            if ok
            else f"**fails** ({sum(sc.verdict() != 'passes' for sc in runs)} of {len(runs)})"
        )
        lines.append(
            f"| {name} | {_cell(runs[0].fixture)} | {len(runs)} | {gaps} ms | {p99c} ms | "
            f"{p99:.2f} ms | {stalls} | {result} |"
        )
    return "\n".join(lines)


def scenario_details(scenarios: Sequence[ScenarioResult]) -> str:
    groups: dict[str, list[ScenarioResult]] = {}
    for sc in scenarios:
        groups.setdefault(sc.name, []).append(sc)
    out: list[str] = []
    for name, runs in groups.items():
        keys: list[str] = []
        for sc in runs:
            keys += [k for k in sc.checks if k not in keys]
        facts = [f"{k}: {' / '.join(sc.checks.get(k, '—') for sc in runs)}" for k in keys]
        stalls = sorted(((d, tasks) for sc in runs for d, tasks in sc.stalls), key=lambda x: -x[0])[
            :3
        ]
        if stalls:
            facts.append(
                "largest stalls: "
                + "; ".join(
                    f"{d:.0f} ms"
                    + (f" during {', '.join(tasks[:4])}" if tasks else " (no I/O job overlapping)")
                    for d, tasks in stalls
                )
            )
        ticks = " / ".join(f"{sc.ticks:,} in {sc.seconds:.1f} s" for sc in runs)
        facts.append(f"ticks: {ticks}")
        out.append(f"* **{name}**: " + "; ".join(_cell(f) for f in facts) + ".")
    return "\n".join(out)


def swap_lines(readings: Sequence[tuple[str, str]]) -> list[str]:
    """``sysctl vm.swapusage`` readings; one line when they never changed."""
    values = {reading for _moment, reading in readings}
    if len(values) == 1:
        return [f"* Swap: {values.pop()}, before the run and after every part."]
    return [f"* Swap {moment}: {reading}." for moment, reading in readings]


def render(results: dict[str, PartResult], machine: Machine, args: argparse.Namespace) -> str:
    def rows(part: str) -> list[Timing]:
        return results[part].timings if part in results else []

    qt = next((r.facts["qt version"] for r in results.values() if "qt version" in r.facts), "?")
    out = [
        "# TinyH5 performance (Milestone 2: browse)",
        (
            f"Generated by `scripts/measure_m2.py` on {machine.date} in "
            f"{machine.seconds / 60:.0f} min; regenerate with `uv run python scripts/measure_m2.py "
            "--wide-2m PATH/wide_group.h5 --native` (without `--wide-2m` the 2,000,004-link rows "
            "are skipped; `--native` shows a window for under a minute). The script rewrites "
            "only this generated part, between its two marker comments; Milestone 1's sections "
            "above "
            "come from `scripts/measure_m1.py`, and the hand-written *Milestone 2 notes* after the "
            "end marker are kept. Every number in this generated part was measured by that "
            "script."
        ),
        "## Milestone 2 machine",
        "\n".join(
            [
                line.replace("PySide6-Essentials", f"Qt {qt}, PySide6-Essentials")
                for line in machine.lines
            ]
            + swap_lines(machine.swap)
        ),
        "Generated test files (child processes, deleted afterwards):\n\n"
        + ("\n".join(machine.generated) or "* none"),
        "## Milestone 2 method",
        METHOD.format(
            runs=args.runs,
            interval=WATCHDOG_INTERVAL_MS,
            stall=STALL_MS,
            minimum=SCENARIO_MIN_S,
            repeats="once" if args.repeats == 1 else f"{args.repeats} times",
            gap=MAX_GAP_LIMIT_MS,
            p99c=P99C_LIMIT_MS,
        ),
        "## Milestone 2 targets",
        "| Target (PROMPT.md 7, contract 8.4) | Threshold | Measured (median of runs) | Result |\n"
        "|---|---|---|---|\n" + "\n".join(_target_rows(results)),
    ]
    sections: list[tuple[str, str, str]] = [
        ("open", "## Opening files", "Request (the open controller) to the root rows painted."),
        (
            "wide2m",
            "## The 2,000,004-link group",
            (
                "The file is opened fresh for each run; `/wide` is expanded as the Right key does. "
                "At the default ceiling the I/O thread raises the file's metadata-cache cap for "
                "the "
                "44 MiB local heap, and badges are computed on the I/O thread; at a 32 MiB ceiling "
                "the heap cannot fit (`huge_heap`), badges go to the worker after a 300 ms paint "
                "debounce."
            ),
        ),
        (
            "worker",
            "## Background worker",
            "Requests sent straight to `WorkerClient` (UI-thread submit to UI-thread reply).",
        ),
        ("ui", "## Tree, filter and theme", "UI-thread costs in the real window (offscreen)."),
    ]
    for part, heading, intro in sections:
        out.append(heading)
        res = results.get(part)
        if res is None:
            out.append("Not run.")
            continue
        if res.skipped:
            out.append(f"Skipped: {res.skipped}.")
            continue
        out.append(intro)
        if res.timings:
            out.append(timing_table(res.timings))
        facts = {k: v for k, v in res.facts.items() if not k.startswith(("qt ", "data_font"))}
        if facts:
            out.append("\n".join(f"* {_cell(v)}." for v in facts.values()))
    out.append("## Responsiveness scenarios")
    scen = [sc for part in ("scenarios", "l1") if part in results for sc in results[part].scenarios]
    if scen:
        out += [
            (
                "Watchdog at 5 ms; contract 8.3 scenarios (R8, quit during a long call, is a "
                "shutdown test, not a latency scenario). L1 is the 2,000,004-link sequence."
            ),
            scenario_table(scen),
            scenario_details(scen),
        ]
    else:
        out.append("Not run.")
    out.append("## Native platform")
    native = results.get("native")
    if native is None or not (native.timings or native.scenarios):
        out.append(
            "Not measured in this run (`--native` not given); the offscreen numbers above stand "
            "in for every platform (contract 11.3 #1 stays open)."
        )
    else:
        out.append(
            f"Qt platform `{native.facts.get('qt platform', '?')}`, "
            f"{native.facts.get('screen', '?')}; `data_font()` first call "
            f"{native.facts.get('data_font() first call', '?')}."
        )
        out.append(timing_table(native.timings))
        out.append(
            "| Idle timer | Ticks | p50 lateness | p99 lateness | Max gap | Largest gaps |\n"
            "|---|---|---|---|---|---|\n"
            + "\n".join(
                f"| {sc.name} | {sc.ticks:,} ({sc.note}) | {sc.p50_ms:.2f} ms | "
                f"{sc.p99_ms:.2f} ms | "
                f"{sc.max_gap_ms:.1f} ms | "
                + (
                    "; ".join(f"{d:.0f} ms at {', '.join(t)}" for d, t in sc.stalls[:3])
                    or "none ≥ 50 ms"
                )
                + " |"
                for sc in native.scenarios
            )
        )
    out.append("## Start-up")
    start = results.get("startup")
    if start is None:
        out.append("Not run.")
    else:
        out.append(
            "Fresh `python -m tinyh5 fixtures/zoo.h5 /dtypes` processes (offscreen, own settings "
            "and log folders, `TINYH5_TEST_QUIT_AFTER_MS=300`); times from launch to the app's "
            "own log lines."
        )
        out.append(timing_table(start.timings))
        if "app peak RSS" in start.facts:
            out.append(f"* Peak RSS of the app process: {start.facts['app peak RSS']}.")
    out.append("## Slow and network storage")
    mounts = network_mounts()
    checked = platform.system() in ("Darwin", "Linux")
    out.append(
        "Not measured, and network mounts were not checked on this OS."
        if not checked
        else (
            "Network file systems mounted during the run: "
            + "; ".join(f"`{m}`" for m in mounts)
            + ". This script does not measure them yet."
        )
        if mounts
        else "Not measured (contract 11.3 #7): no SMB, NFS, AFP or WebDAV file system was "
        "mounted on this machine during the run, and cold-cache timings would need "
        "`sudo purge` (administrator rights), which this run did not use. Every number above "
        "is from a warm local disk."
    )
    out.append("## Milestone 2 memory")
    mem = [
        f"| `{part}` | {fmt_mb(r.rss_peak)} | {fmt_mb(r.worker_rss)} | {r.seconds:.0f} s |"
        for part, r in results.items()
        if not r.skipped and r.rss_peak and part not in NO_QT_PARTS
    ]
    out.append(
        "Peak RSS of each part's process (its UI process: window, services, I/O thread) and the "
        "worker process's RSS when the part ended.\n\n"
        "| Part | UI process peak RSS | Worker RSS at the end | Part wall time |\n"
        "|---|---|---|---|\n" + "\n".join(mem)
    )
    errors = [(part, e) for part, r in results.items() for e in r.errors]
    if errors:
        out.append("## Errors in this run")
        out.append("\n".join(f"* `{part}`: {_cell(e[-600:])}" for part, e in errors))
    else:
        out.append("No part logged an ERROR record from a `tinyh5` logger.")
    return "\n\n".join(out) + "\n"


def merge_parts(part: str, runs: Sequence[PartResult]) -> PartResult:
    """One result from the per-repeat processes of a part."""
    merged = PartResult(part)
    for run in runs:
        merged.timings += run.timings
        merged.scenarios += run.scenarios
        merged.facts.update(run.facts)
        merged.errors += run.errors
        merged.rss_peak = max(merged.rss_peak, run.rss_peak)
        merged.worker_rss = max(merged.worker_rss or 0, run.worker_rss or 0) or None
        merged.seconds += run.seconds
    return merged


def write_section(doc: Path, section: str) -> None:
    """Replace the generated Milestone 2 section of ``doc`` (between the markers), keeping
    everything before it (Milestone 1) and after it (the hand-written notes)."""
    text = doc.read_text("utf-8") if doc.exists() else ""
    block = f"{BEGIN_MARK}\n\n{section.strip()}\n\n{END_MARK}"
    if BEGIN_MARK in text and END_MARK in text:
        head, rest = text.split(BEGIN_MARK, 1)
        _old, tail = rest.split(END_MARK, 1)
        text = head + block + tail
    else:
        text = text.rstrip("\n") + "\n\n" + block + "\n"
    doc.parent.mkdir(parents=True, exist_ok=True)
    doc.write_text(text, encoding="utf-8", newline="\n")  # LF on every platform


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.part is not None:
        return child_main(args)
    if args.render_only:
        return render_only(args)
    return parent_main(args)


if __name__ == "__main__":
    raise SystemExit(main())
