"""Measure TinyH5's Milestone 3 (Data grid) targets in the real application and write them, with
the machine description and the method, to the Milestone 3 section of ``docs/PERFORMANCE.md``.

    MallocLargeCache=0 uv run python scripts/measure_m3.py                  # offscreen parts
    MallocLargeCache=0 uv run python scripts/measure_m3.py --native --cold  # + cocoa, cold disk
    MallocLargeCache=0 uv run python scripts/measure_m3.py --wide-2m DIR/wide_group.h5

Every part runs in a process of its own (``--part NAME``, internal) on the real services and
window: ``app.build_services`` (thread-mode I/O service, real worker process, stat probe) and
``MainWindow`` (1200 x 800, the Data tab) at a 512 MiB budget, as the system tests' rig, on the
offscreen Qt platform; ``native`` uses the platform's own plugin (cocoa on macOS) and shows a
window for under a minute. Every part process gets ``runtime.malloc_env()`` and
``TINYH5_STRICT_TIMING=1`` (contract 8.9). Times come from the grid's own ``PaintTrace`` and
the wave-4 harness of ``tests/ui/test_responsiveness.py`` (``GridDriver``, ``FillClock``,
``TileLog``, ``FramePacer``): "filled" is from the action to the end of the first grid paint
after every tile the viewport needs is stored (or the designed state is shown).

Parts (contract 8.9; targets of 8.5):

* ``jump``: cold (file reopened, ``clear_caches`` and ``drop_tiles``) and warm (``drop_tiles``
  only) jumps to the last row of ``/grid_1e10x1e6``, ``/contig_200g``, ``/sparse`` and
  ``/table``, and seeded random jumps (row and column); ``--cold`` adds jumps on ``F_NOCACHE``
  copies (cold disk, macOS).
* ``scrollstop``: wheel storms (G1) and thumb storms with the caches dropped before the last
  move (G2): filled after the last event; the last read's ``cache_hits``.
* ``frames``: G7's frame pacing (a 60 Hz timer, 3 rows per frame, 5 s) at DPR 1 and, in a child
  with ``QT_SCALE_FACTOR=2``, at DPR 2; the 8.5 paint and wheel cases on FakeGrid's synthetic
  int32 / int8 matrices; full-repaint jumps of the real pipeline at 2560 x 1440 DPR 2.
* ``slices``: slider steps over chunks of 256 KiB, 4 MiB and 16 MiB per slice (a generated
  file), first visits and revisits.
* ``copy``: 100,000 cells to the clipboard (``/sparse``, ``/table``, one row of 100,000 columns)
  under a 5 ms watchdog.
* ``costs`` (an addition to 8.9's list): the costs earlier waves reported under rule 0.19,
  measured again here: ``job_grid_open`` of the 2,340-field compound, the first tile job of a
  400,000-chunk dataset, ``resolve_refs`` per reference, ``locate_addresses`` over the
  2,000,004-link file (``--wide-2m``), the first cells paint of a fresh process, tooltips.
* ``memory``: the scripted memory session of 8.6 (``tests.system.session_main``), 5 sessions.
* ``scenarios``: G1-G7 of ``tests/ui/test_responsiveness.py``, each in 3 fresh pytest
  processes (strict limits), from their JSON-lines reports.
* ``walk``: the robustness walk (``tests/ui/test_robustness_gui.py``) once.
* ``native`` (``--native``): cocoa paint cost, frame pacing and jumps in a visible window.

Each number is the median of ``--runs`` runs (7), the range in brackets. The load average and
the swap in use are read before and after every part; a part is flagged noisy when swap moved
by more than 100 MB or the 1-minute load exceeded 4. The report section between the two
``measure_m3.py`` marker comments is rewritten (inserted after Milestone 2's notes when the
markers are missing); everything else in the file, including the hand-written *Milestone 3
notes* after the end marker, is kept. This script imports only marker-free helpers from
``measure_m2.py`` and writes with its own markers.
"""

from __future__ import annotations

import argparse
import functools
import itertools
import json
import logging
import os
import platform
import random
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

from measure_m2 import (
    BIG_CHUNKS,
    MAKE_CHUNKS,
    ErrorLog,
    Machine,
    Session,
    Timing,
    Ui,
    fmt_mb,
    fmt_ms,
    fmt_range,
    generate,
    load_text,
    machine_lines,
    need,
    rss_peak,
    swap_used_mb,
)

if TYPE_CHECKING:
    from tests.ui.test_responsiveness import GridDriver

REPO_ROOT: Final = Path(__file__).resolve().parents[1]
DEFAULT_DOC: Final = REPO_ROOT / "docs" / "PERFORMANCE.md"
BEGIN_MARK: Final = (
    "<!-- measure_m3.py: begin (generated; edits between the markers are overwritten) -->"
)
END_MARK: Final = "<!-- measure_m3.py: end -->"
#: Where the block goes when its markers are missing: after Milestone 2's end marker and notes.
M2_END_MARK: Final = "<!-- measure_m2.py: end -->"
M2_NOTES_HEADING: Final = "## Milestone 2 notes"
NOTES_HEADING: Final = "## Milestone 3 notes"
PARTS: Final = (
    "jump",
    "scrollstop",
    "frames",
    "slices",
    "copy",
    "costs",
    "memory",
    "scenarios",
    "walk",
    "native",
)
#: Parts that run only when asked for (``--native`` shows a window).
OPTIONAL_PARTS: Final = frozenset({"native"})
#: Parts whose own process starts no Qt (they run pytest or session children).
NO_QT_PARTS: Final = frozenset({"memory", "scenarios", "walk"})
PART_TIMEOUT_S: Final = 3_600
WAIT_MS: Final = 60_000
#: The system tests' rig budget (8.4) and window (the product's default size).
BUDGET_MIB: Final = 512
WINDOW: Final = (1200, 800)
BIG_WINDOW: Final = (2560, 1440)
#: 8.9's noisy flag.
NOISY_SWAP_MB: Final = 100.0
NOISY_LOAD: Final = 4.0
#: Watchdog of the measuring windows (8.4): 5 ms ticks, stalls from 40 ms.
WATCHDOG_MS: Final = 5
STALL_MS: Final = 40.0
#: Strict local limits of 8.5 (ms).
JUMP_LIMIT_MS: Final = 300.0
FILLED_LIMIT_MS: Final = 150.0
SLICE_LIMIT_MS: Final = 150.0
COPY_LIMIT_MS: Final = 2_000.0
GAP_LIMIT_MS: Final = 100.0
P99C_LIMIT_MS: Final = 50.0
FRAME_P95_MS: Final = 16.7
FRAME_MAX_MS: Final = 33.0
TOOLTIP_LIMIT_MS: Final = 2.0
NATIVE_REPAINT_MS: Final = 10.0
SESSION_LIMIT_FACTOR: Final = 1.15
#: Datasets of the parts.
JUMP_DATASETS: Final = (
    ("huge_sparse.h5", "/grid_1e10x1e6"),
    ("huge_contig.h5", "/contig_200g"),
    ("huge_sparse.h5", "/sparse"),
    ("big_table.h5", "/table"),
)
RANDOM_JUMPS: Final = 10
#: G1's cases: (file, dataset, first row; negative counts from the end).
WHEEL_CASES: Final = (
    ("huge_sparse.h5", "/grid_1e10x1e6", -5_000),
    ("huge_sparse.h5", "/sparse", 0),
    ("huge_sparse.h5", "/bigchunk_128m", 4_096 - 300),
)
#: G2's cases: (file, dataset, share of the thumb's travel whose rows hold stored data).
THUMB_CASES: Final = (
    ("big_table.h5", "/table", 1.0),
    ("huge_sparse.h5", "/bigchunk_128m", 0.4),
)
STORM_S: Final = 2.0
G7_DATASETS: Final = (
    ("big_table.h5", "/table"),
    ("huge_sparse.h5", "/grid_1e10x1e6"),
    ("zoo.h5", "/dtypes/compound_wide"),
)
#: The 8.5 paint and wheel cases (gate 2's method): name, kind, size, dtype[:columns], DPR.
PAINT_CASES: Final = (
    ("Full repaint 1200×800, int32 96 px", "repaint", (1200, 800), "int32", 1),
    ("Wheel → painted 1200×800, int32 96 px", "wheel", (1200, 800), "int32", 1),
    ("Full repaint 1200×800, int32 96 px", "repaint", (1200, 800), "int32", 2),
    ("Full repaint 1200×800, int8 45 px", "repaint", (1200, 800), "int8:1000", 2),
    ("Full repaint 1200×800, int8 67 px (10^6 columns)", "repaint", (1200, 800), "int8", 2),
    ("Full repaint 2560×1440, int32 96 px", "repaint", (2560, 1440), "int32", 2),
    ("Full repaint 2560×1440, int8 45 px", "repaint", (2560, 1440), "int8:1000", 2),
    ("Full repaint 2560×1440, int8 67 px (10^6 columns)", "repaint", (2560, 1440), "int8", 2),
    ("Wheel → painted 2560×1440, int32 96 px", "wheel", (2560, 1440), "int32", 2),
    ("Wheel → painted 2560×1440, int8 45 px", "wheel", (2560, 1440), "int8:1000", 2),
)
#: Strict limits of 8.5 per paint case: (median limit, max limit).
PAINT_LIMITS: Final[dict[tuple[str, int], tuple[float | None, float | None]]] = {
    ("Full repaint 1200×800, int32 96 px", 1): (None, 12.0),
    ("Wheel → painted 1200×800, int32 96 px", 1): (3.0, None),
    ("Full repaint 1200×800, int32 96 px", 2): (8.0, 12.0),
    ("Full repaint 1200×800, int8 45 px", 2): (9.0, 14.0),
    ("Full repaint 2560×1440, int32 96 px", 2): (None, 25.0),
    ("Full repaint 2560×1440, int8 45 px", 2): (None, 35.0),
    ("Wheel → painted 2560×1440, int32 96 px", 2): (6.0, 16.7),
    ("Wheel → painted 2560×1440, int8 45 px", 2): (7.0, 16.7),
}
PAINT_JUMPS: Final = 25
PAINT_WHEEL_EVENTS: Final = 125
GRID_PARTS: Final = ("cells", "index", "labels", "header", "corner")
#: The slices file: (dataset, shape, chunk) with one chunk per slice.
SLICE_SETS: Final = (
    ("/s256k", (9, 256, 128), (1, 256, 128)),
    ("/s4m", (9, 1024, 512), (1, 1024, 512)),
    ("/s16m", (9, 2048, 1024), (1, 2048, 1024)),
)
MAKE_SLICES: Final = """
import sys
import h5py
import numpy as np

sets = [
    ("s256k", (9, 256, 128), (1, 256, 128)),
    ("s4m", (9, 1024, 512), (1, 1024, 512)),
    ("s16m", (9, 2048, 1024), (1, 2048, 1024)),
]
rng = np.random.default_rng(31)
with h5py.File(sys.argv[1], "w") as f:
    for name, shape, chunks in sets:
        d = f.create_dataset(
            name, shape, dtype="<f8", chunks=chunks, compression="gzip", compression_opts=4,
            shuffle=True,
        )
        for k in range(shape[0]):
            d[k] = np.round(rng.normal(size=shape[1:]) * 1000.0, 3)
"""
COPY_CASES: Final = (
    ("huge_sparse.h5", "/sparse", 10_000, 10),
    ("big_table.h5", "/table", 0, 0),  # 100,000 // columns rows of every column
    ("huge_sparse.h5", "/grid_1e10x1e6", 1, 100_000),
)
COPY_CELLS: Final = 100_000
G_TESTS: Final = (
    "test_g1_wheel_storm",
    "test_g2_thumb_storm",
    "test_g3_jumps_and_ends",
    "test_g4_nd_play",
    "test_g5_wide_compound",
    "test_g6_copy",
    "test_g7_frame_pacing",
)
SCENARIO_TIMEOUT_S: Final = 1_800
SESSION_TIMEOUT_S: Final = 600
SEED_BASE: Final = 101
TOOLTIPS: Final = 50
#: F_NOCACHE (``fcntl.h``): the copy's pages are not kept in the page cache (macOS) [TS9].
F_NOCACHE: Final = 48


# ============================================================================== records
@dataclass
class PartData:
    """One part's result: timing rows, free facts and structured data (JSON)."""

    part: str
    timings: list[Timing] = field(default_factory=list)
    facts: dict[str, str] = field(default_factory=dict)
    data: dict[str, Any] = field(default_factory=dict)
    rss_peak: int = 0
    worker_rss: int | None = None
    errors: list[str] = field(default_factory=list)
    skipped: str | None = None
    seconds: float = 0.0
    #: swap (MB) and 1-minute load before and after the part (the parent reads them)
    machine: dict[str, float | None] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> PartData:
        timings = [Timing(**t) for t in data.pop("timings", [])]
        return cls(timings=timings, **data)

    def noisy(self) -> str | None:
        """8.9's noisy flag: swap moved by more than 100 MB or the load exceeded 4."""
        m = self.machine
        reasons = []
        before, after = m.get("swap_before"), m.get("swap_after")
        if before is not None and after is not None and abs(after - before) > NOISY_SWAP_MB:
            reasons.append(f"swap {before:,.0f} → {after:,.0f} MB")
        loads = [x for x in (m.get("load_before"), m.get("load_after")) if x is not None]
        if loads and max(loads) > NOISY_LOAD:
            reasons.append(f"load {max(loads):.2f}")
        return "; ".join(reasons) or None


@dataclass
class Context:
    fixtures: Path
    wide_2m: Path | None
    runs: int
    work: Path
    result: PartData
    repeats: int = 3
    sessions: int = 5
    cold: bool = False
    dpr: int = 1


# ============================================================================== small helpers
def swap_mb() -> float | None:
    """Swap in use in MiB (the unit of ``sysctl vm.swapusage``, which the machine lines quote as
    "MB"), or None."""
    try:
        import psutil

        return float(psutil.swap_memory().used / 2**20)
    except Exception:
        return None


def load1() -> float | None:
    """The 1-minute load average, or None."""
    try:
        return float(os.getloadavg()[0])
    except (AttributeError, OSError):
        return None


def stats(values: Sequence[float]) -> dict[str, float]:
    """n, median, p95, min and max of ``values`` (empty: n only)."""
    if not values:
        return {"n": 0.0}
    ordered = sorted(values)
    k = max(0, -(-95 * len(ordered) // 100) - 1)
    return {
        "n": float(len(ordered)),
        "median": round(statistics.median(ordered), 3),
        "p95": round(ordered[k], 3),
        "min": round(ordered[0], 3),
        "max": round(ordered[-1], 3),
    }


def cell(text: object) -> str:
    """A Markdown table cell."""
    return str(text).replace("|", "\\|").replace("\n", " ")


def fmt_stats(s: dict[str, Any] | None) -> str:
    """``"median 3.1 ms, p95 4.0 ms, max 5.2 ms (n 40)"``."""
    if not s or not s.get("n"):
        return "—"
    return (
        f"median {fmt_ms(s['median'])}, p95 {fmt_ms(s['p95'])}, max {fmt_ms(s['max'])} "
        f"(n {int(s['n'])})"
    )


def run_child(
    command: Sequence[str], env: dict[str, str], timeout: float
) -> tuple[int, str, float, dict[str, float | None]]:
    """Run a child process in the repository; returns (exit code, output tail, wall s, machine
    readings before and after)."""
    machine: dict[str, float | None] = {"swap_before": swap_mb(), "load_before": load1()}
    started = time.perf_counter()
    try:
        proc = subprocess.run(
            list(command),
            cwd=REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        code, out = proc.returncode, (proc.stdout[-3000:] + "\n" + proc.stderr[-3000:])
    except subprocess.TimeoutExpired as exc:
        code, out = -1, f"timed out after {exc.timeout:.0f} s"
    machine.update(swap_after=swap_mb(), load_after=load1())
    return code, out, time.perf_counter() - started, machine


def parse_junit(path: Path) -> list[dict[str, Any]]:
    """Test cases of a JUnit XML file written by pytest: name, time, outcome, message and the
    ``record_property`` values."""
    import xml.etree.ElementTree as ET

    if not path.exists():
        return []
    cases = []
    # The file is the report our own pytest child just wrote, never untrusted input.
    for case in ET.parse(path).getroot().iter("testcase"):  # noqa: S314
        outcome, message = "passed", ""
        for kind in ("failure", "error", "skipped"):
            node = case.find(kind)
            if node is not None:
                outcome = "failed" if kind == "failure" else kind
                message = (node.get("message") or node.text or "")[:600]
                break
        props = {p.get("name", ""): p.get("value", "") for p in case.iter("property")}
        cases.append(
            {
                "name": case.get("name", ""),
                "time": float(case.get("time") or 0.0),
                "outcome": outcome,
                "message": message,
                "properties": props,
            }
        )
    return cases


# ============================================================================== Qt helpers
def grid_wait(ui: Ui) -> Callable[[Callable[[], bool], int], None]:
    """``GridDriver``'s wait on the part's event loop (no ``processEvents``)."""

    def wait(pred: Callable[[], bool], timeout_ms: int) -> None:
        ui.wait(pred, timeout_ms / 1000, what="the grid")

    return wait


def grid_session(
    ui: Ui, ctx: Context, *, size: tuple[int, int] | None = WINDOW
) -> tuple[Session, GridDriver]:
    """The real services and window at the rig's budget, ``size`` (None: the window's own
    first-start size), and a driver of its Data tab."""
    from tests.ui.test_responsiveness import GridDriver
    from tinyh5.core.budget import MemoryBudget
    from tinyh5.core.util import MiB

    s = Session(ui, ctx.work, budget=MemoryBudget(BUDGET_MIB * MiB))
    if size is not None:
        s.window.resize(*size)
        ui.wait(lambda: s.window.width() == size[0], what="window resized")
    ui.idle(100)
    return s, GridDriver(s.window, s.services, grid_wait(ui))


def open_ok(s: Session, path: Path) -> int:
    opened = s.open(path)
    if not opened.ok:
        raise RuntimeError(f"{path.name} did not open")
    return opened.file_id


def timed_fill(g: GridDriver, action: Callable[[], None]) -> float:
    """Milliseconds from just before ``action()`` to the end of the first grid paint after the
    viewport is filled (or the designed state is shown): the wave-4 ``FillClock``."""
    clock = g.clock()
    try:
        t0 = time.perf_counter_ns()
        action()
        clock.start(t0)
        g.wait(clock.ready, WAIT_MS)
        return float(clock.ms)
    finally:
        clock.close()
        clock.deleteLater()


def timed_open(g: GridDriver, fid: int, path: str) -> float:
    """Milliseconds from selecting dataset ``path`` (navigation, as a click in the tree) to its
    viewport filled and painted. The clock starts once the grid is opening this dataset, so a
    grid still showing the previous one cannot stop it early."""
    panel, c = g.panel, g.controller
    clock = g.clock()
    try:
        t0 = time.perf_counter_ns()
        g.window.navigation().go(fid, path)
        g.wait(lambda: panel.current() == (fid, path) and c.phase != "idle", WAIT_MS)
        clock.start(t0)
        g.wait(clock.ready, WAIT_MS)
        return float(clock.ms)
    finally:
        clock.close()
        clock.deleteLater()


def jump_target(c: Any, rng: random.Random) -> int | None:
    """A random first row at least two pages away from the shown one (a jump that repaints
    everything), or None when the dataset has fewer than five pages of rows."""
    rows = c.rows
    page = max(1, rows.page_items)
    if rows.count < 5 * page:
        return None
    while True:
        target = rng.randrange(rows.count - page)
        if abs(target - rows.first_item) > 2 * page:
            return int(target)


def paints_since(g: GridDriver, since_ns: int, until_ns: int | None = None) -> list[float]:
    """Durations (ms) of the grid's part paints that started in [since, until]."""
    return [
        ms
        for part, start, ms in g.controller.paint_trace.entries()
        if part in GRID_PARTS and start >= since_ns and (until_ns is None or start <= until_ns)
    ]


def full_repaint(g: GridDriver, *, cold_text: bool) -> float:
    """Repaint every part of a filled viewport (with ``cold_text`` the text cache is cleared
    first, so the paint formats every visible chunk); returns the summed paint time (ms)."""
    if cold_text:
        g.controller.text_cache.clear()
    grid = g.grid
    t = time.perf_counter_ns()
    grid.cells.viewport().update()
    for part in (grid.header, grid.index, grid.labels, grid.corner):
        if part.isVisible():
            part.update()
    trace = g.controller.paint_trace
    g.wait(lambda: any(p == "cells" and s >= t for p, s, _ms in trace.entries()), WAIT_MS)
    return sum(paints_since(g, t))


def watchdog(s: Session) -> Any:
    """A 5 ms watchdog on the UI thread with the grid's paint trace (8.4)."""
    from tinyh5.ui.watchdog import EventLoopWatchdog

    dog = EventLoopWatchdog(WATCHDOG_MS, stall_ms=STALL_MS, io=s.services.io)
    dog.add_ui_trace(s.window.grid_panel().controller.paint_trace.entries)
    return dog


def run_storm(
    ui: Ui, seconds: float, event: Callable[[int], None], last: Callable[[int], None]
) -> int:
    """Call ``event(i)`` from a 1 ms ``PreciseTimer`` for ``seconds``; the event that ends the
    storm is followed by ``last(t_ns)`` in the same callback (the time taken before it).
    Returns the number of events."""
    from PySide6.QtCore import Qt, QTimer

    timer = QTimer()
    timer.setTimerType(Qt.TimerType.PreciseTimer)
    timer.setInterval(1)
    state: dict[str, Any] = {"i": 0, "done": False}
    end = time.perf_counter() + seconds

    def tick() -> None:
        try:
            t = time.perf_counter_ns()
            event(state["i"])
            state["i"] += 1
            if time.perf_counter() >= end:
                timer.stop()
                state["done"] = True
                last(t)
        except Exception as exc:  # reported by the part, never into Qt
            state["error"] = exc
            state["done"] = True
            timer.stop()

    timer.timeout.connect(tick)
    timer.start()
    ui.wait(lambda: bool(state["done"]), seconds + 30, what="the storm")
    if isinstance(state.get("error"), BaseException):
        raise RuntimeError(f"storm event failed: {state['error']!r}")
    return int(state["i"])


def nocache_copy(src: Path, dst: Path) -> None:
    """Copy ``src`` to ``dst`` with ``F_NOCACHE`` on the destination: its pages are not kept in
    the page cache, so the first reads of the copy come from the disk (macOS) [TS9]."""
    import fcntl

    with src.open("rb") as fin, dst.open("wb") as fout:
        fcntl.fcntl(fout.fileno(), F_NOCACHE, 1)
        while chunk := fin.read(8 << 20):
            fout.write(chunk)
        fout.flush()
        os.fsync(fout.fileno())


# ============================================================================== part: jump
def part_jump(ctx: Context, ui: Ui) -> None:
    """Cold and warm jumps to the last row, and random jumps, per dataset."""
    from tinyh5.services.goto import GotoTarget

    s, g = grid_session(ui, ctx)
    res = ctx.result
    rng = random.Random(3)
    try:
        for name, path in JUMP_DATASETS:
            cold = Timing(
                f"Cold jump to the last row of `{path}`",
                name,
                target_ms=JUMP_LIMIT_MS,
                target="≤ 300 ms",
                key=f"cold:{path}",
            )
            warm = Timing(
                f"Warm jump to the last row of `{path}`",
                name,
                target_ms=JUMP_LIMIT_MS,
                target="≤ 300 ms",
                key=f"warm:{path}",
            )
            rand = Timing(
                f"Random jumps (row and column) in `{path}`",
                name,
                target_ms=JUMP_LIMIT_MS,
                target="≤ 300 ms each",
                key=f"random:{path}",
            )
            io_ms: list[float] = []
            first_tiles: list[str] = []
            last_row = 0
            for _ in range(ctx.runs):
                fid = open_ok(s, ctx.fixtures / name)
                g.show(fid, path)
                c = g.controller
                last_row = c.rows.count - 1
                g.cold(fid)
                log = g.tile_log()
                since = len(log.tiles)
                t_io = time.perf_counter()
                cold.values.append(
                    timed_fill(g, functools.partial(c.goto, GotoTarget(last_row, None)))
                )
                tiles = [t for t in log.tiles[since:] if t.key.source == 0]
                if tiles:
                    t = tiles[0]
                    first_tiles.append(f"{t.cache_hits}/{t.fill_blocks}/{t.plan_blocks}")
                jobs = [ms for label, ms in s.io_traces(t_io) if label.startswith("grid tiles ")]
                io_ms.append(sum(jobs))
                if c.selection.current[0] != last_row:
                    raise RuntimeError(f"{path}: the jump ended on row {c.selection.current[0]}")
                g.settle()
                timed_fill(g, functools.partial(c.goto, GotoTarget(0, None)))
                g.settle()
                c.drop_tiles()  # the view's tiles and texts; the file's caches stay warm
                warm.values.append(
                    timed_fill(g, functools.partial(c.goto, GotoTarget(last_row, None)))
                )
                g.settle()
                for _k in range(RANDOM_JUMPS):
                    target = GotoTarget(rng.randrange(c.rows.count), rng.randrange(c.layout.count))
                    rand.values.append(timed_fill(g, functools.partial(c.goto, target)))
                g.settle()
                log.close()
                log.deleteLater()
                s.close_file(fid)
            cold.extra = {
                "last row": f"{last_row:,}",
                "tile I/O jobs per cold jump": fmt_range(io_ms),
                "first tile (hits/fill/blocks)": ", ".join(sorted(set(first_tiles))),
            }
            warm.note = "tiles and texts dropped, BlockCache and chunk caches kept"
            rand.note = f"{len(rand.values)} jumps pooled ({RANDOM_JUMPS} per run); " + fmt_stats(
                stats(rand.values)
            )
            res.timings += [cold, warm, rand]
        if ctx.cold:
            _cold_disk_jumps(ctx, ui, s, g)
    finally:
        s.close()


def _cold_disk_jumps(ctx: Context, ui: Ui, s: Session, g: GridDriver) -> None:
    """``--cold``: the cold jump on an ``F_NOCACHE`` copy of the file (no page in the page
    cache), one fresh copy per run (macOS only)."""
    from tinyh5.services.goto import GotoTarget

    res = ctx.result
    if platform.system() != "Darwin":
        res.facts["cold disk"] = "Cold-disk jumps need F_NOCACHE (macOS); not run on this OS."
        return
    folder = ctx.work / "nocache"
    folder.mkdir(parents=True, exist_ok=True)
    for name, path in JUMP_DATASETS:
        row = Timing(
            f"Cold-disk jump to the last row of `{path}` (F_NOCACHE copy)",
            name,
            target_ms=JUMP_LIMIT_MS,
            target="≤ 300 ms",
            key=f"disk:{path}",
        )
        opened: list[float] = []
        for k in range(ctx.runs):
            copy = folder / f"{k}_{name}"
            nocache_copy(ctx.fixtures / name, copy)
            t0 = time.perf_counter()
            fid = open_ok(s, copy)
            g.show(fid, path)
            opened.append((time.perf_counter() - t0) * 1e3)
            c = g.controller
            last = c.rows.count - 1
            row.values.append(timed_fill(g, functools.partial(c.goto, GotoTarget(last, None))))
            g.settle()
            s.close_file(fid)
            ui.idle(50)
            copy.unlink(missing_ok=True)
        row.extra = {"open + dataset shown (cold disk)": fmt_range(opened)}
        res.timings.append(row)
    shutil.rmtree(folder, ignore_errors=True)


# ============================================================================== part: scrollstop
def part_scrollstop(ctx: Context, ui: Ui) -> None:
    """G1's wheel storms and G2's thumb storms, ``runs`` times each, every run cold."""
    s, g = grid_session(ui, ctx)
    try:
        for name, path, first in WHEEL_CASES:
            _wheel_storms(ctx, ui, s, g, name=name, path=path, first=first)
        for name, path, written in THUMB_CASES:
            _thumb_storms(ctx, ui, s, g, name=name, path=path, written=written)
    finally:
        s.close()


def _wheel_storms(
    ctx: Context, ui: Ui, s: Session, g: GridDriver, *, name: str, path: str, first: int
) -> None:
    row = Timing(
        f"Wheel storm on `{path}`: filled after the last event",
        name,
        target_ms=FILLED_LIMIT_MS,
        target="≤ 150 ms",
        key=f"wheel:{path}",
    )
    events: list[int] = []
    gaps: list[float] = []
    fid = open_ok(s, ctx.fixtures / name)
    g.show(fid, path)
    c = g.controller
    heavy = bool(c.geometry is not None and c.geometry.heavy)
    for _ in range(ctx.runs):
        start = first if first >= 0 else c.rows.count + first
        g.grid.scroll_to_row(start, where="top", select=False)
        g.cold(fid)
        clock = g.clock()
        dog = watchdog(s)
        try:
            dog.start()
            n = run_storm(
                ui,
                STORM_S,
                lambda i: g.wheel(angle=(0, 120 if i % 4 == 3 else -120)),
                clock.start,
            )
            g.wait(clock.ready, WAIT_MS)
            row.values.append(float(clock.ms))
            dog.stop()
            events.append(n)
            gaps.append(dog.report().max_gap_ms)
        finally:
            dog.stop()
            clock.close()
            clock.deleteLater()
        g.settle()
    s.close_file(fid)
    row.extra = {
        "wheel events per storm": fmt_range([float(e) for e in events]).replace(" ms", ""),
        "largest UI gap during the storm": fmt_range(gaps),
        "heavy (40 ms quiet wait)": "yes" if heavy else "no",
    }
    ctx.result.timings.append(row)


def _thumb_storms(
    ctx: Context, ui: Ui, s: Session, g: GridDriver, *, name: str, path: str, written: float
) -> None:
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtGui import QCursor
    from PySide6.QtTest import QTest

    from tinyh5.core.scrollmap import thumb_travel

    row = Timing(
        f"Thumb storm on `{path}`: filled after the last move (uncached)",
        name,
        target_ms=FILLED_LIMIT_MS,
        target="≤ 150 ms",
        key=f"thumb:{path}",
    )
    reads: list[str] = []
    moves: list[float] = []
    rng = random.Random(2)
    fid = open_ok(s, ctx.fixtures / name)
    g.show(fid, path)
    c = g.controller
    heavy = bool(c.geometry is not None and c.geometry.heavy)
    bar = g.grid.vbar
    for _ in range(ctx.runs):
        g.grid.scroll_to_row(0, where="top", select=False)
        g.settle()
        x = bar.width() // 2
        grab = bar.thumb_rect().height() / 2
        travel = thumb_travel(bar.groove_px(), c.rows)

        def at(pos: int, grab: float = grab, x: int = x) -> QPoint:
            return QPoint(x, round(pos + grab))

        last_pos = [0]

        def move(_i: int, travel: int = travel, last_pos: list[int] = last_pos) -> None:
            last_pos[0] = rng.randint(0, travel)
            QTest.mouseMove(bar, at(last_pos[0]))

        saved = QCursor.pos()
        QTest.mousePress(bar, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, at(0))
        log = g.tile_log()
        clock = g.clock()
        try:
            n = run_storm(ui, STORM_S, move, lambda _t: None)
            g.cold(fid)  # after the second-to-last move: the last read is uncached
            final = last_pos[0]
            while final == last_pos[0]:
                final = rng.randint(0, int(travel * written))
            since = len(log.tiles)
            t0 = time.perf_counter_ns()
            QTest.mouseMove(bar, at(final))
            clock.start(t0)
            g.wait(clock.ready, WAIT_MS)
            row.values.append(float(clock.ms))
            moves.append(float(n + 1))
            tiles = [t for t in log.tiles[since:] if t.key.source == 0]
            if tiles:
                reads.append(f"{tiles[0].cache_hits}/{tiles[0].fill_blocks}/{tiles[0].plan_blocks}")
        finally:
            QTest.mouseRelease(bar, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
            QCursor.setPos(saved)
            clock.close()
            clock.deleteLater()
            log.close()
            log.deleteLater()
        g.settle()
    s.close_file(fid)
    row.extra = {
        "thumb moves per storm": fmt_range(moves).replace(" ms", ""),
        "last read's first tile (hits/fill/blocks)": ", ".join(sorted(set(reads))),
        "heavy (40 ms quiet wait)": "yes" if heavy else "no",
    }
    ctx.result.timings.append(row)


# ============================================================================== part: frames
def pace(g: GridDriver, s: Session) -> dict[str, float]:
    """G7 on the dataset the grid shows: the text cache cleared, a 60 Hz timer scrolls 3 rows
    per frame for 5 s; frame statistics, paint flushes per second and the watchdog's largest
    gap."""
    from tests.ui.test_responsiveness import G7_SECONDS, FramePacer, frame_stats

    c = g.controller
    c.text_cache.clear()
    dog = watchdog(s)
    pacer = FramePacer(g)
    dog.start()
    pacer.start()
    try:
        g.wait(pacer.finished, WAIT_MS)
    finally:
        dog.stop()
    out = frame_stats(pacer.latencies())
    cells = sorted(start for part, start in pacer.paints if part == "cells")
    gaps = [(b - a) / 1e6 for a, b in itertools.pairwise(cells)]
    pacer.deleteLater()
    out["paints_per_s"] = round(len(cells) / G7_SECONDS, 1)
    out["paint_interval_p50"] = round(statistics.median(gaps), 2) if gaps else 0.0
    rep = dog.report()
    out["max_gap"] = round(rep.max_gap_ms, 2)
    out["p99c"] = round(rep.p99_corrected_ms, 2)
    out["rows_px"] = float(c.rows.view_px)
    out["cols_px"] = float(c.cols.view_px)
    return out


def part_frames(ctx: Context, ui: Ui) -> None:
    """G7 at this process's DPR, the 8.5 paint cases, and (DPR 2) the real pipeline's
    full-repaint jumps at 2560 × 1440; the DPR-1 process then runs the DPR-2 child."""
    res = ctx.result
    dpr_key = f"dpr{ctx.dpr}"
    s, g = grid_session(ui, ctx)
    try:
        res.data.setdefault("dpr", {})[dpr_key] = s.window.devicePixelRatioF()
        files = sorted({f for f, _p in G7_DATASETS})
        fids = {f: open_ok(s, ctx.fixtures / f) for f in files}
        pacing: dict[str, list[dict[str, float]]] = {}
        for name, path in G7_DATASETS:
            g.show(fids[name], path)
            pacing[path] = [pace(g, s) for _ in range(ctx.runs)]
        res.data.setdefault("pacing", {})[dpr_key] = pacing
        if ctx.dpr == 2:
            s.window.resize(*BIG_WINDOW)
            ui.wait(lambda: s.window.width() == BIG_WINDOW[0], what="window at 2560 × 1440")
            ui.idle(200)
            res.data["big_repaint"] = {
                path: _big_repaints(ctx, g, fids[name], path) for name, path in G7_DATASETS
            }
    finally:
        s.close()
    res.data.setdefault("paint", {})[dpr_key] = paint_cases(ui, ctx.dpr, ctx.runs)
    if ctx.dpr == 1:
        _frames_dpr2_child(ctx)


def _big_repaints(ctx: Context, g: GridDriver, fid: int, path: str) -> dict[str, Any]:
    """Random jumps (``scroll_to_row``) on the real pipeline in the 2560 × 1440 window: the time
    to filled and the paint time a jump costs (skeleton paint plus the tiles' rectangles), then
    forced full repaints of the filled viewport with and without formatting."""
    g.show(fid, path)
    c = g.controller
    rng = random.Random(7)
    jump_ms: list[float] = []
    jump_paint: list[float] = []
    cold: list[float] = []
    warm: list[float] = []
    for _ in range(max(10, ctx.runs * 2)):
        target = jump_target(c, rng)
        if target is not None:  # a dataset of a few pages has no jump worth timing
            t = time.perf_counter_ns()
            jump = functools.partial(g.grid.scroll_to_row, target, where="top")
            jump_ms.append(timed_fill(g, jump))
            jump_paint.append(sum(paints_since(g, t)))
            g.settle()
        cold.append(full_repaint(g, cold_text=True))
        warm.append(full_repaint(g, cold_text=False))
    vp = g.grid.cells.viewport()
    return {
        "viewport": [vp.width(), vp.height()],
        "columns": len(c.layout.visible(c.cols.offset, c.cols.view_px)),
        "rows": c.rows.page_items,
        "jump_filled": stats(jump_ms),
        "jump_paint": stats(jump_paint),
        "repaint_format": stats(cold),
        "repaint_cached": stats(warm),
    }


def _frames_dpr2_child(ctx: Context) -> None:
    """The DPR-2 half of ``frames`` in a fresh process (``QT_SCALE_FACTOR=2``, rule 0.18)."""
    from tests.ui.test_grid_paint import offscreen_dpr2_env

    out = ctx.work / "frames-dpr2.json"
    out.unlink(missing_ok=True)
    env = offscreen_dpr2_env(ctx.work)
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--part", "frames",
        "--dpr", "2",
        "--part-out", str(out),
        "--fixtures", str(ctx.fixtures),
        "--runs", str(ctx.runs),
        "--work", str(ctx.work / "dpr2"),
    ]  # fmt: skip
    (ctx.work / "dpr2").mkdir(parents=True, exist_ok=True)
    code, text, wall, machine = run_child(command, env, PART_TIMEOUT_S)
    res = ctx.result
    res.data["dpr2_child"] = {"exit": code, "wall_s": round(wall, 1), "machine": machine}
    if not out.exists():
        res.errors.append(f"the DPR-2 child wrote no result (exit {code}): {text[-1500:]}")
        return
    child = PartData.from_json(json.loads(out.read_text("utf-8")))
    res.errors += [f"DPR 2: {e}" for e in child.errors]
    for key in ("pacing", "paint", "dpr"):
        res.data.setdefault(key, {}).update(child.data.get(key, {}))
    if "big_repaint" in child.data:
        res.data["big_repaint"] = child.data["big_repaint"]
    res.data["dpr2_child"]["rss_peak"] = child.rss_peak


class _NoBrowse:
    """The browse port a stand-alone controller needs (FakeGrid follows no file)."""

    def check_files(self) -> None:
        return None


def paint_cases(ui: Ui, dpr: int, runs: int) -> dict[str, Any]:
    """The 8.5 paint and wheel cases of this DPR on FakeGrid's synthetic 10^10-row matrices
    (synchronous delivery, so no read overlaps a measured paint): a stand-alone ``DataGrid``
    and ``GridController`` with the real painter, scroll bars and a11y model (gate 2's method),
    ``runs // 2`` repeats of each case, each on a new grid."""
    out: dict[str, Any] = {}
    for name, kind, size, dtype, case_dpr in PAINT_CASES:
        if case_dpr != dpr:
            continue
        medians: list[float] = []
        maxima: list[float] = []
        info: dict[str, Any] = {}
        for _ in range(max(1, runs // 2)):
            values, info = _paint_case(ui, kind, size, dtype)
            if values:
                medians.append(statistics.median(values))
                maxima.append(max(values))
        limit = PAINT_LIMITS.get((name, dpr), (None, None))
        out[name] = {**info, "medians": medians, "maxima": maxima, "limit": list(limit)}
    return out


def _paint_case(
    ui: Ui, kind: str, size: tuple[int, int], dtype: str
) -> tuple[list[float], dict[str, Any]]:
    """One repeat of a paint case. Full repaint: the parts' paint time after ``scroll_to_row``
    to a random row (first-paint formatting included), 25 jumps, the first 3 dropped. Wheel: a
    125 Hz stream of -120 notches, from just before each event to the end of the last paint
    that started before the next."""
    import gc

    import shiboken6

    from tests.fakes.grid import FakeGrid
    from tinyh5.core.budget import MemoryBudget
    from tinyh5.core.util import MiB
    from tinyh5.ui.grid.controller import GridController
    from tinyh5.ui.grid.painter import GridMetrics
    from tinyh5.ui.grid.view import DataGrid

    budget = MemoryBudget(BUDGET_MIB * MiB)
    fake = FakeGrid(budget, delay_ms=None)
    dt, _sep, ncols = dtype.partition(":")
    fake.add_synthetic(2, "/m", dt, (10**10, int(ncols or 10**6)), chunks=(1024, 1024))
    metrics = GridMetrics.build(ui.font)
    ctl = GridController(fake, _NoBrowse(), budget, metrics=metrics.cell)  # type: ignore[arg-type]
    grid = DataGrid(ctl, ui.theme, ui.font)
    try:
        grid.resize(*size)
        grid.show()
        ctl.open(2, "/m")
        trace = ctl.paint_trace
        ui.wait(lambda: ctl.phase == "ready" and any(e[0] == "cells" for e in trace.entries()))
        vp = grid.cells.viewport()
        gc.collect()
        if kind == "repaint":
            values = _jump_repaints(ui, grid, trace)
        else:
            values = _wheel_latencies(ui, grid, trace)
        info = {
            "viewport": [vp.width(), vp.height()],
            "col_px": ctl.layout.width(0),
            "cells": (vp.height() // ctl.rows.item_px + 1)
            * len(ctl.layout.visible(ctl.cols.offset, ctl.cols.view_px)),
        }
        return values, info
    finally:
        ctl.close()
        fake.close()
        grid.close()
        if shiboken6.isValid(grid):
            shiboken6.delete(grid)
        ui.idle(20)


def _jump_repaints(ui: Ui, grid: Any, trace: Any) -> list[float]:
    rnd = random.Random(7)
    values: list[float] = []
    for _k in range(PAINT_JUMPS):
        t = time.perf_counter_ns()
        grid.scroll_to_row(rnd.randrange(0, 10**10 - 200), where="top")

        def painted(t: int = t) -> bool:
            return {"cells", "index"} <= {p for p, st, _d in trace.entries() if st >= t}

        ui.wait(painted, what="repaint")
        values.append(sum(d for p, st, d in trace.entries() if st >= t and p in GRID_PARTS))
    return values[3:]


def _wheel_latencies(ui: Ui, grid: Any, trace: Any) -> list[float]:
    from PySide6.QtCore import QPoint, QPointF, Qt, QTimer
    from PySide6.QtGui import QWheelEvent
    from PySide6.QtWidgets import QApplication

    grid.scroll_to_row(10**10 // 2, where="top")
    ui.idle(50)
    vp = grid.cells.viewport()
    sent: list[int] = []
    timer = QTimer()
    timer.setTimerType(Qt.TimerType.PreciseTimer)
    timer.setInterval(8)

    def send() -> None:
        if len(sent) >= PAINT_WHEEL_EVENTS:
            timer.stop()
            return
        ev = QWheelEvent(
            QPointF(200, 200),
            QPointF(vp.mapToGlobal(QPoint(200, 200))),
            QPoint(0, 0),
            QPoint(0, -120),
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
            Qt.ScrollPhase.NoScrollPhase,
            False,
        )
        sent.append(time.perf_counter_ns())
        QApplication.sendEvent(vp, ev)

    timer.timeout.connect(send)
    t_first = time.perf_counter_ns()
    timer.start()
    ui.wait(lambda: len(sent) >= PAINT_WHEEL_EVENTS and not timer.isActive(), what="wheel")
    ui.idle(50)
    spans = sorted(
        (st, st + int(d * 1e6)) for p, st, d in trace.entries() if st >= t_first and p in GRID_PARTS
    )
    values: list[float] = []
    for k, te in enumerate(sent):
        tn = sent[k + 1] if k + 1 < len(sent) else 1 << 62
        ends = [e for st, e in spans if te <= st < tn]
        if ends:
            values.append((max(ends) - te) / 1e6)
    return values


# ============================================================================== part: slices
def part_slices(ctx: Context, ui: Ui) -> None:
    """Slider steps of a generated file: each first visit decodes one chunk of the slice size;
    revisits come from the tile store."""
    res = ctx.result
    path = ctx.work / "slices.h5"
    seconds = generate(MAKE_SLICES, path)
    res.facts["generated"] = (
        f"`slices.h5` (generated by a child process, deleted afterwards): `/s256k` (9, 256, 128),"
        f" `/s4m` (9, 1024, 512) and `/s16m` (9, 2048, 1024) float64, one chunk per slice (256 "
        f"KiB, 4 MiB, 16 MiB decoded), shuffle + gzip 4, values rounded to 3 decimals; "
        f"{path.stat().st_size / 1e6:,.0f} MB, written in {seconds:.1f} s"
    )
    s, g = grid_session(ui, ctx)
    try:
        fid = open_ok(s, path)
        for name, shape, _chunks in SLICE_SETS:
            first, again = _slice_steps(ui, g, fid, name, shape[0] - 1)
            size = {"/s256k": "256 KiB", "/s4m": "4 MiB", "/s16m": "16 MiB"}[name]
            res.timings.append(
                Timing(
                    f"Slice step, first visit (`{name}`: {size} chunk per slice)",
                    "slices.h5",
                    first,
                    target_ms=SLICE_LIMIT_MS if name == "/s4m" else None,
                    target="≤ 150 ms" if name == "/s4m" else "",
                    note=f"{len(first)} steps forward, each a new slice",
                    key=f"slice:{name}",
                )
            )
            res.timings.append(
                Timing(
                    f"Slice step, revisit (`{name}`)",
                    "slices.h5",
                    again,
                    note=f"{len(again)} steps back over slices shown before",
                )
            )
        s.close_file(fid)
    finally:
        s.close()
        path.unlink(missing_ok=True)


def _at_index(c: Any, dim: int, index: int) -> bool:
    return bool(c.spec.index[dim] == index)


def _slice_steps(
    ui: Ui, g: GridDriver, fid: int, path: str, steps: int
) -> tuple[list[float], list[float]]:
    g.show(fid, path)
    panel, c = g.panel, g.controller
    bar = panel.slicebar
    if bar is None or not bar.rows:
        raise RuntimeError(f"{path} shows no slice bar")
    dim = next(iter(bar.rows))
    out: tuple[list[float], list[float]] = ([], [])
    for delta, values in ((1, out[0]), (-1, out[1])):
        for _ in range(steps):
            ui.wait(lambda: not bar.throttle.busy() and g.filled() and not c.in_flight)
            ui.idle(60)  # past SLICE_MIN_SPACING_MS: the step fires at once
            target = c.spec.index[dim] + delta
            clock = g.clock()
            try:
                t0 = time.perf_counter_ns()
                bar.step(delta)
                ui.wait(functools.partial(_at_index, c, dim, target), what="slice set")
                clock.start(t0)
                g.wait(clock.ready, WAIT_MS)
                values.append(float(clock.ms))
            finally:
                clock.close()
                clock.deleteLater()
    return out


# ============================================================================== part: copy
def part_copy(ctx: Context, ui: Ui) -> None:
    """100,000 cells to the clipboard, under a 5 ms watchdog."""
    from PySide6.QtGui import QGuiApplication

    res = ctx.result
    s, g = grid_session(ui, ctx)
    clipboard = QGuiApplication.clipboard()
    try:
        for name, path, nrows, ncols in COPY_CASES:
            fid = open_ok(s, ctx.fixtures / name)
            g.show(fid, path)
            c, panel = g.controller, g.panel
            cols = ncols or c.layout.visual_count
            rows = nrows or COPY_CELLS // cols
            row = Timing(
                f"Copy {rows:,} × {cols:,} cells of `{path}`: clipboard set",
                name,
                target_ms=COPY_LIMIT_MS,
                target="≤ 2,000 ms",
                key=f"copy:{path}",
            )
            gaps: list[float] = []
            jobs: list[float] = []
            chars = 0
            finished: list[object] = []
            c.copyFinished.connect(finished.append)
            try:
                for _ in range(ctx.runs):
                    clipboard.clear()
                    finished.clear()
                    c.selection.click(0, 0)
                    c.selection.shift_click(rows - 1, cols - 1)
                    dog = watchdog(s)
                    dog.start()
                    t0 = time.perf_counter()
                    panel.copy(headers=False)
                    ui.wait(functools.partial(bool, finished), what="copy finished")
                    row.values.append((time.perf_counter() - t0) * 1e3)
                    dog.stop()
                    gaps.append(dog.report().max_gap_ms)
                    chars = len(clipboard.text())
                    jobs.append(
                        sum(ms for lb, ms in s.io_traces(t0) if lb.startswith("grid copy "))
                    )
                    ui.idle(100)
            finally:
                c.copyFinished.disconnect(finished.append)
            row.extra = {
                "UI max gap": fmt_range(gaps),
                "I/O copy job (all slices)": fmt_range(jobs),
                "characters": f"{chars:,}",
            }
            row.key = f"copy:{path}"
            res.data.setdefault("copy_gaps", {})[path] = gaps
            res.timings.append(row)
            s.close_file(fid)
    finally:
        s.close()


# ============================================================================== part: costs
def part_costs(ctx: Context, ui: Ui) -> None:
    """The rule-0.19 items of earlier waves, the first paint of a fresh process, tooltips."""
    res = ctx.result
    _core_costs(ctx)
    many = ctx.work / "many_chunks.h5"
    seconds = generate(MAKE_CHUNKS, many, BIG_CHUNKS)
    res.facts["generated"] = (
        f"`many_chunks.h5` (child process, deleted afterwards): `/big`, {BIG_CHUNKS:,} "
        f"one-element chunks (v1 B-tree index); {many.stat().st_size / 1e6:,.1f} MB, written in "
        f"{seconds:.1f} s"
    )
    s, g = grid_session(ui, ctx)
    try:
        _first_paint(ctx, s, g)
        _tooltips(ctx, s, g)
        _wide_open(ctx, s, g)
        _many_chunks(ctx, s, g, many)
    finally:
        s.close()
        many.unlink(missing_ok=True)


def _core_costs(ctx: Context) -> None:
    """``resolve_refs`` per reference and ``locate_addresses`` over the 2,000,004-link file,
    in this process before any window exists (no other thread runs)."""
    import numpy as np

    from tinyh5.core.budget import MemoryBudget
    from tinyh5.core.filehandle import open_file
    from tinyh5.core.refs import LOCATE_CANCEL_EVERY, locate_addresses, resolve_refs
    from tinyh5.core.slicer import ReadRequest, Slicer
    from tinyh5.core.util import MiB

    res = ctx.result
    budget = MemoryBudget(256 * MiB)
    handle = open_file(ctx.fixtures / "zoo.h5", budget)
    slicer = Slicer(budget)
    try:
        with slicer.read(handle, ReadRequest("/dtypes/obj_refs")) as result:
            refs = [r for r in result.array.flat if r]
            values = np.empty(600, dtype=object)
            for i in range(600):
                values[i] = refs[i % len(refs)]
            per: list[float] = []
            for _ in range(ctx.runs):
                t0 = time.perf_counter()
                cells = resolve_refs(handle, values)
                per.append((time.perf_counter() - t0) * 1e6 / len(values))
            if any(cell.kind != "object" for cell in cells):
                raise RuntimeError("a zoo reference did not resolve")
            del values, refs
    finally:
        slicer.close()
        handle.close()
    res.timings.append(
        Timing(
            "`resolve_refs`: one object reference (600 per call)",
            "zoo /dtypes/obj_refs",
            [p / 1e3 for p in per],
            note="contract 5.0-5.8 µs [RN14]; I/O thread",
            key="resolve_refs",
        )
    )
    if ctx.wide_2m is None:
        res.facts["locate"] = "`locate_addresses` over 2,000,004 links: not run (no `--wide-2m`)"
        return
    handle = open_file(ctx.wide_2m, budget)
    try:
        times: list[float] = []
        checks = [0]

        def cancelled() -> bool:
            checks[0] += 1
            return False

        for _ in range(3):
            checks[0] = 0
            t0 = time.perf_counter()
            found = locate_addresses(handle, [1], cancelled=cancelled)  # no object: a full walk
            times.append((time.perf_counter() - t0) * 1e3)
            if found:
                raise RuntimeError("address 1 was found")
        links = checks[0] * LOCATE_CANCEL_EVERY
    finally:
        handle.close()
    res.timings.append(
        Timing(
            "`locate_addresses`: a full walk of the 2,000,004-link file",
            "wide_group (full)",
            times,
            note=f"about {links:,} links ({statistics.median(times) * 1e3 / links:.2f} µs per "
            "link); contract 2.36-2.38 s [RN15]; worker process",
            key="locate",
        )
    )


def _first_paint(ctx: Context, s: Session, g: GridDriver) -> None:
    """The first grid paints of this fresh process (``/table``, as the memory session's first
    stall), against later full repaints that format every chunk again."""
    fid = open_ok(s, ctx.fixtures / "big_table.h5")
    t0 = time.perf_counter_ns()
    shown = timed_open(g, fid, "/table")
    g.settle()
    cells = [ms for p, st, ms in g.controller.paint_trace.entries() if p == "cells" and st >= t0]
    later = [full_repaint(g, cold_text=True) for _ in range(ctx.runs)]
    ctx.result.data["first_paint"] = {
        "shown_ms": round(shown, 2),
        "first_cells_paints": [round(x, 2) for x in cells[:6]],
        "later_repaints": stats(later),
    }
    s.close_file(fid)


def _tooltips(ctx: Context, s: Session, g: GridDriver) -> None:
    """Tooltip events on loaded cells of ``/table`` (``CellView``'s hit test, ``cells.tooltip``
    and ``QToolTip.showText``): the first of the process, then 50 more."""
    from PySide6.QtCore import QEvent, QPoint
    from PySide6.QtGui import QHelpEvent
    from PySide6.QtWidgets import QApplication, QToolTip

    fid = open_ok(s, ctx.fixtures / "big_table.h5")
    g.show(fid, "/table")
    vp = g.grid.cells.viewport()
    rng = random.Random(5)
    times: list[float] = []
    for _ in range(TOOLTIPS + 1):
        pos = QPoint(rng.randrange(8, max(9, vp.width() - 8)), rng.randrange(4, vp.height() - 4))
        event = QHelpEvent(QEvent.Type.ToolTip, pos, vp.mapToGlobal(pos))
        t0 = time.perf_counter()
        QApplication.sendEvent(vp, event)
        times.append((time.perf_counter() - t0) * 1e3)
    QToolTip.hideText()
    ctx.result.timings.append(
        Timing(
            "Tooltip event on a loaded cell (after the first)",
            "big_table /table",
            times[1:],
            target_ms=TOOLTIP_LIMIT_MS,
            target="≤ 2 ms",
            note=f"the process's first: {fmt_ms(times[0])}; {TOOLTIPS} random cells",
            key="tooltip",
        )
    )
    s.close_file(fid)


def _wide_open(ctx: Context, s: Session, g: GridDriver) -> None:
    """``job_grid_open`` of the 2,340-field compound after the Inspector's inspect (NodeInfo
    shared), each run on a freshly opened file."""
    path = "/dtypes/compound_wide"
    jobs: list[float] = []
    inspects: list[float] = []
    for _ in range(ctx.runs):
        fid = open_ok(s, ctx.fixtures / "zoo.h5")
        t0 = time.perf_counter()
        g.show(fid, path)
        traces = s.io_traces(t0)
        jobs += [ms for label, ms in traces if label == f"grid open {path}"]
        inspects += [ms for label, ms in traces if label.startswith("inspect") and path in label]
        s.close_file(fid)
    ctx.result.timings.append(
        Timing(
            "`job_grid_open` of `compound_wide` (2,340 fields, NodeInfo shared)",
            "zoo (ci)",
            jobs,
            target_ms=30.0,
            target="about 30 ms per task (PROMPT 3)",
            note=f"the Inspector's inspect of it: {fmt_range(inspects)}",
            key="wide_open",
        )
    )


def _many_chunks(ctx: Context, s: Session, g: GridDriver, many: Path) -> None:
    """The first tile job of a dataset with more than 25,000 chunks walks its chunk index once
    (4.1.3 #3; scenario R10), later tile jobs do not."""
    first: list[float] = []
    later: list[float] = []
    shown: list[float] = []
    for _ in range(ctx.runs):
        fid = open_ok(s, many)
        t0 = time.perf_counter()
        shown.append(timed_open(g, fid, "/big"))
        g.settle()
        jobs = [ms for label, ms in s.io_traces(t0) if label == "grid tiles /big"]
        if jobs:
            first.append(jobs[0])
        t1 = time.perf_counter()
        timed_fill(g, lambda: g.grid.scroll_to_row(200_000, where="top"))
        g.settle()
        later += [ms for label, ms in s.io_traces(t1) if label == "grid tiles /big"]
        s.close_file(fid)
    res = ctx.result
    res.timings.append(
        Timing(
            "First tile job of `/big` (400,000 chunks: the chunk-index walk)",
            "many_chunks.h5",
            first,
            note=f"selection → filled {fmt_range(shown)}; wave-3b gate 77-108 ms",
            key="r10_first",
        )
    )
    res.timings.append(
        Timing(
            "A later tile job of `/big` (row 200,000)",
            "many_chunks.h5",
            later,
            target_ms=15.0,
            target="≤ 15 ms (R10)",
            key="r10_later",
        )
    )


# ============================================================================== part: native
def part_native(ctx: Context, ui: Ui) -> None:
    """The platform's own plugin (cocoa on macOS), a visible window for under a minute: full
    repaints, jumps, Ctrl/⌘+End and 5 s of 60 Hz scrolling on ``/grid_1e10x1e6``."""
    from PySide6.QtCore import Qt

    res = ctx.result
    s, g = grid_session(ui, ctx, size=None)
    try:
        window = s.window
        window.raise_()
        window.activateWindow()
        screen = window.screen()
        fid = open_ok(s, ctx.fixtures / "huge_sparse.h5")
        g.show(fid, "/grid_1e10x1e6")
        c = g.controller
        vp = g.grid.cells.viewport()
        res.facts["screen"] = (
            f"{screen.name()} {screen.size().width()}×{screen.size().height()} pt, device pixel "
            f"ratio {window.devicePixelRatioF():g}; window {window.width()}×{window.height()} pt, "
            f"cells {vp.width()}×{vp.height()} pt"
        )
        n = max(10, ctx.runs * 2)
        cold = [full_repaint(g, cold_text=True) for _ in range(n)]
        warm = [full_repaint(g, cold_text=False) for _ in range(n)]
        rng = random.Random(11)
        jumps: list[float] = []
        jump_paint: list[float] = []
        for _ in range(n):
            target = need(jump_target(c, rng), "a jump target")
            t = time.perf_counter_ns()
            jumps.append(
                timed_fill(g, functools.partial(g.grid.scroll_to_row, target, where="top"))
            )
            jump_paint.append(sum(paints_since(g, t)))
            g.settle()
        ends: list[float] = []
        ctrl = Qt.KeyboardModifier.ControlModifier
        for _ in range(ctx.runs):
            ends.append(timed_fill(g, lambda: g.key(Qt.Key.Key_End, ctrl)))
            g.settle()
            timed_fill(g, lambda: g.key(Qt.Key.Key_Home, ctrl))
            g.settle()
        res.timings += [
            Timing(
                "Full repaint of the grid, every chunk formatted (native)",
                "/grid_1e10x1e6",
                cold,
                target_ms=NATIVE_REPAINT_MS,
                target="≤ 10 ms (reported)",
                key="native_repaint",
            ),
            Timing("Full repaint of the grid, texts cached (native)", "/grid_1e10x1e6", warm),
            Timing(
                "Jump (`scroll_to_row`) → filled and painted (native)",
                "/grid_1e10x1e6",
                jumps,
                note=f"paint time per jump {fmt_range(jump_paint)}",
            ),
            Timing("Ctrl/⌘+End → last cell filled and painted (native)", "/grid_1e10x1e6", ends),
        ]
        res.data["pacing"] = [pace(g, s) for _ in range(3)]
        s.close_file(fid)
    finally:
        s.close()


# ============================================================================== no-Qt parts
def _pytest_env(**extra: str) -> dict[str, str]:
    from tinyh5.services.runtime import malloc_env

    env = dict(os.environ)
    env.update(malloc_env())
    env["TINYH5_STRICT_TIMING"] = "1"
    env["QT_QPA_PLATFORM"] = "offscreen"
    env.pop("QT_SCALE_FACTOR", None)
    env.update(extra)
    return env


def part_scenarios(ctx: Context, _ui: Ui | None) -> None:
    """G1-G7 in ``--repeats`` fresh pytest processes each, strict limits, JSON-lines reports."""
    runs = []
    for rep in range(ctx.repeats):
        for test in G_TESTS:
            report = ctx.work / f"{test}-{rep}.jsonl"
            junit = ctx.work / f"{test}-{rep}.xml"
            report.unlink(missing_ok=True)
            command = [
                sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-q",
                "--timeout=900", f"--junitxml={junit}",
                "tests/ui/test_responsiveness.py", "-k", test,
            ]  # fmt: skip
            env = _pytest_env(TINYH5_SCENARIO_REPORT=str(report))
            code, text, wall, machine = run_child(command, env, SCENARIO_TIMEOUT_S)
            windows = []
            if report.exists():
                windows = [
                    json.loads(line)
                    for line in report.read_text("utf-8").splitlines()
                    if line.strip()
                ]
            runs.append(
                {
                    "rep": rep,
                    "test": test,
                    "exit": code,
                    "wall_s": round(wall, 1),
                    "machine": machine,
                    "cases": parse_junit(junit),
                    "windows": windows,
                    "tail": text[-1200:] if code not in (0, 1) else "",
                }
            )
            print(f"scenarios: {test} run {rep + 1}: exit {code}, {wall:.0f} s", flush=True)
    ctx.result.data["runs"] = runs


def part_walk(ctx: Context, _ui: Ui | None) -> None:
    """The robustness walk of 8.7 (every ci fixture in the window), once."""
    junit = ctx.work / "walk.xml"
    command = [
        sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-q", "--timeout=900",
        f"--junitxml={junit}", "tests/ui/test_robustness_gui.py",
    ]  # fmt: skip
    code, text, wall, machine = run_child(command, _pytest_env(), PART_TIMEOUT_S)
    ctx.result.data.update(
        exit=code,
        wall_s=round(wall, 1),
        machine=machine,
        cases=parse_junit(junit),
        tail=text[-1500:] if code else "",
    )


def part_memory(ctx: Context, _ui: Ui | None) -> None:
    """The scripted memory session (8.6) ``--sessions`` times, seeds 101, 102, …"""
    from tests.system.session_main import JUMPS, session_argv, session_env
    from tests.system.test_memory_session import check_session, sums

    sessions = []
    for k in range(ctx.sessions):
        seed = SEED_BASE + k
        out = ctx.work / f"session-{seed}.json"
        out.unlink(missing_ok=True)
        argv = session_argv(out, ctx.fixtures, ctx.work / f"session-{seed}", seed=seed)
        code, text, wall, machine = run_child(argv, session_env(malloc=True), SESSION_TIMEOUT_S)
        if not out.exists():
            ctx.result.errors.append(f"session {seed} wrote no JSON (exit {code}): {text[-800:]}")
            continue
        result = json.loads(out.read_text("utf-8"))
        result["runner"] = {"malloc_env": True, "machine": machine}
        verdict = "passes"
        try:
            check_session(result, jumps=JUMPS)
        except (AssertionError, KeyError) as exc:
            verdict = f"fails: {str(exc)[:400]}"
        entry: dict[str, Any] = {
            "seed": seed,
            "exit": code,
            "wall_s": round(wall, 1),
            "machine": machine,
            "verdict": verdict,
        }
        if "end" in result and "baseline" in result:
            baselines, peaks, limit = sums(result)
            base, end = result["baseline"], result["end"]
            entry.update(
                baselines=baselines,
                peaks=peaks,
                limit=limit,
                budget=result["budget_bytes"],
                ui=[base["ui"]["current"], end["ui"]["peak"]],
                worker=[base["worker"]["current"], end["worker"]["peak"]],
                watchdog=result.get("watchdog", {}),
                latency=result.get("latency_ms", {}),
                open_latency=result.get("open_latency_ms", {}),
                budget_peaks=result.get("budget", {}).get("peaks", {}),
                budget_max_used=result.get("budget", {}).get("max_used"),
                ui_maxrss=result.get("ui_ru_maxrss"),
                fatal=result.get("fatal", {}),
                steps_wall_s=result.get("steps_wall_s"),
            )
        sessions.append(entry)
        print(f"memory: session {seed}: {verdict[:60]}", flush=True)
    ctx.result.data["sessions"] = sessions


# ============================================================================== child process
PART_FUNCS: Final[dict[str, Callable[[Context, Any], None]]] = {
    "jump": part_jump,
    "scrollstop": part_scrollstop,
    "frames": part_frames,
    "slices": part_slices,
    "copy": part_copy,
    "costs": part_costs,
    "memory": part_memory,
    "scenarios": part_scenarios,
    "walk": part_walk,
    "native": part_native,
}


def child_main(args: argparse.Namespace) -> int:
    """Run one part in this process and write its ``PartData`` as JSON."""
    import traceback

    sys.path.insert(0, str(REPO_ROOT))  # the wave-4 harness lives in tests/
    logging.basicConfig(
        level=logging.WARNING, stream=sys.stderr, format="%(levelname)s %(name)s: %(message)s"
    )
    errors = ErrorLog()
    logging.getLogger("tinyh5").addHandler(errors)
    result = PartData(args.part)
    started = time.perf_counter()
    ctx = Context(
        fixtures=args.fixtures,
        wide_2m=args.wide_2m,
        runs=args.runs,
        work=args.work,
        result=result,
        repeats=args.repeats,
        sessions=args.sessions,
        cold=args.cold,
        dpr=args.dpr,
    )
    ctx.work.mkdir(parents=True, exist_ok=True)
    code = 0
    try:
        ui = None
        if args.part not in NO_QT_PARTS:
            ui = Ui()
            result.facts["qt platform"] = ui.platform
            result.facts["qt version"] = ui.qt_version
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
    parser.add_argument("--repeats", type=int, default=3, help="processes per G-scenario")
    parser.add_argument("--sessions", type=int, default=5, help="memory sessions")
    parser.add_argument("--doc", type=Path, default=DEFAULT_DOC)
    parser.add_argument("--no-write", action="store_true", help="print the section only")
    parser.add_argument(
        "--native", action="store_true", help="also run the native-platform part (shows a window)"
    )
    parser.add_argument(
        "--cold", action="store_true", help="jump part: also cold-disk jumps (F_NOCACHE, macOS)"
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
    parser.add_argument("--part", choices=PARTS, help=argparse.SUPPRESS)
    parser.add_argument("--part-out", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--dpr", type=int, default=1, choices=(1, 2), help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.runs < 1 or args.repeats < 1 or args.sessions < 1:
        parser.error("--runs, --repeats and --sessions must be at least 1")
    if args.wide_2m is not None and not args.wide_2m.is_file():
        parser.error(f"--wide-2m {args.wide_2m} is not a file")
    return args


# ============================================================================== parent process
def run_part(part: str, args: argparse.Namespace, work: Path, results: Path) -> PartData:
    """One part in a fresh process (contract 8.9): ``malloc_env()``, strict timing, its own
    application folder; the swap and load before and after."""
    from tinyh5.services.runtime import malloc_env

    out = results / f"{part}.json"
    out.unlink(missing_ok=True)
    env = dict(os.environ, TINYH5_APP_DIR=str(work / "app"), TINYH5_STRICT_TIMING="1")
    env.update(malloc_env())
    env["TINYH5_NO_REEXEC"] = "1"
    env.pop("QT_SCALE_FACTOR", None)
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
        "--repeats", str(args.repeats),
        "--sessions", str(args.sessions),
        "--work", str(work / part),
    ]  # fmt: skip
    if args.wide_2m is not None:
        command += ["--wide-2m", str(args.wide_2m)]
    if args.cold:
        command.append("--cold")
    (work / part).mkdir(parents=True, exist_ok=True)
    print(f"part {part}: started (swap {swap_used_mb()}, load {load_text()})", flush=True)
    code, text, wall, machine = run_child(command, env, PART_TIMEOUT_S)
    if not out.exists():
        result = PartData(part, errors=[f"the part's process wrote no result (exit {code})", text])
    else:
        result = PartData.from_json(json.loads(out.read_text("utf-8")))
    result.machine = machine
    out.write_text(json.dumps(result.to_json()), encoding="utf-8")
    print(f"part {part}: {wall:.0f} s, exit {code}", flush=True)
    return result


def render_only(args: argparse.Namespace) -> int:
    """``--render-only``: rewrite the section from the JSON of an earlier run (``--results``)."""
    if args.results is None:
        raise SystemExit("--render-only needs --results")
    machine_file = args.results / "machine.json"
    if not machine_file.exists():
        raise SystemExit(f"{machine_file} does not exist: run the measurement with --results first")
    return finish(load_results(args.results), Machine.load(machine_file), args)


def parent_main(args: argparse.Namespace) -> int:
    selected = [p.strip() for p in (args.only or "").split(",") if p.strip()] or [
        p for p in PARTS if p not in OPTIONAL_PARTS or (p == "native" and args.native)
    ]
    unknown = sorted(set(selected) - set(PARTS))
    if unknown:
        raise SystemExit(f"unknown parts {unknown}; expected some of {PARTS}")
    temporary = args.work is None
    work = Path(tempfile.mkdtemp(prefix="tinyh5-m3-")) if temporary else args.work
    work.mkdir(parents=True, exist_ok=True)
    results_dir = args.results if args.results is not None else work / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    machine = Machine(machine_lines(args))
    if args.reuse and (results_dir / "machine.json").exists():
        machine = Machine.load(results_dir / "machine.json")
        machine.lines = [ln for ln in machine.lines if not ln.startswith("* Load average")]
    machine.swap.append(("before the run" if not args.reuse else "before this run", swap_used_mb()))
    machine.lines.append(f"* Load average when the run started: {load_text()}.")
    started = time.perf_counter()
    results: dict[str, PartData] = {}
    try:
        for part in selected:
            results[part] = run_part(part, args, work, results_dir)
            machine.swap.append((f"after part `{part}`", swap_used_mb()))
    finally:
        if temporary and args.results is None:
            shutil.rmtree(work, ignore_errors=True)
    if args.reuse and args.results is not None:
        for part, saved in load_results(args.results).items():
            results.setdefault(part, saved)
    machine.lines.append(f"* Load average when the run ended: {load_text()}.")
    machine.seconds += time.perf_counter() - started
    machine.date = time.strftime("%Y-%m-%d")
    if results_dir.is_dir():
        machine.save(results_dir / "machine.json")
    return finish(results, machine, args)


def load_results(folder: Path) -> dict[str, PartData]:
    out: dict[str, PartData] = {}
    for part in PARTS:
        path = folder / f"{part}.json"
        if path.exists():
            out[part] = PartData.from_json(json.loads(path.read_text("utf-8")))
    return out


def finish(results: dict[str, PartData], machine: Machine, args: argparse.Namespace) -> int:
    text = render(results, machine, args)
    print(text)
    if not args.no_write:
        write_section(args.doc, text)
        print(f"wrote {args.doc}")
    failed = [p for p, r in results.items() if r.errors]
    for part in failed:
        print(f"part {part} reported errors:\n" + "\n".join(results[part].errors), file=sys.stderr)
    return 1 if failed else 0


# ============================================================================== report
METHOD: Final = """\
* Every part runs in a process of its own (`--part NAME`) with `runtime.malloc_env()`
  (`MallocLargeCache=0` on macOS) and `TINYH5_STRICT_TIMING=1`: the application's real
  services (`app.build_services`: the I/O thread, the spawned worker process, the stat probe)
  and `MainWindow` resized to 1200 × 800, its Data tab showing the dataset, at a 512 MiB budget
  (the system tests' rig). Qt runs offscreen (device pixel ratio 1; DPR 2 in a child with
  `QT_SCALE_FACTOR=2` and a 2600 × 1500 screen, rule 0.18) except in the native part.
* "Filled" (8.4/8.5) is the wave-4 `FillClock`: from just before the action (the jump, the last
  wheel event or thumb move, the slider step) to the end of the first grid paint flush after
  every tile the viewport needs is stored, or after the designed state is shown. Paint times
  are the grid's `PaintTrace` (the parts' `paintEvent` bodies: cells, index, row labels,
  header, corner).
* Each timing row is the median of {runs} runs, the range in brackets (rows that pool several
  samples per run say so). "Cold" = the file closed and opened again, then
  `GridService.clear_caches` (its BlockCache entries and chunk caches) and
  `GridController.drop_tiles` (the view's tiles and texts) before the action; the operating
  system's page cache stays warm (no administrator rights) unless a row says "cold disk"
  (`--cold`: a fresh `F_NOCACHE` copy of the file per run [TS9]).
* Responsiveness: `EventLoopWatchdog` at 5 ms (stalls from 40 ms); the G-scenarios are the
  pytest tests of `tests/ui/test_responsiveness.py`, {repeats} fresh processes each, with the
  strict limits (largest gap ≤ 100 ms, coordinated-omission-corrected p99\\* ≤ 50 ms).
* The swap in use and the 1-minute load are read before and after every part; a part is
  flagged **noisy** when swap moved by more than 100 MB or the load exceeded 4 (8.9)."""


def _verdict(ok: bool | None) -> str:
    if ok is None:
        return "not run"
    return "meets" if ok else "**misses**"


def _over(values: Sequence[float], limit: float) -> str:
    """``"; 1 of 7 runs above the limit"`` (empty when none is)."""
    n = sum(1 for v in values if v > limit)
    return f"; {n} of {len(values)} runs above the limit" if n else ""


def _timings(results: dict[str, PartData], key_prefix: str) -> list[Timing]:
    return [
        t for r in results.values() for t in r.timings if t.key.startswith(key_prefix) and t.values
    ]


def _timing_table(rows: Sequence[Timing]) -> str:
    lines = [
        "| Action | Fixture | Median (range) | Target | Result | Details |",
        "|---|---|---|---|---|---|",
    ]
    for row in rows:
        details = [f"{k}: {v}" for k, v in row.extra.items()]
        if row.note:
            details.append(row.note)
        lines.append(
            f"| {cell(row.name)} | {cell(row.fixture)} | {fmt_range(row.values)} | "
            f"{row.target or '—'} | {row.verdict() if row.values else 'not measured'} | "
            f"{cell('; '.join(details)) or '—'} |"
        )
    return "\n".join(lines)


def _paint_rows(results: dict[str, PartData]) -> list[tuple[str, int, dict[str, Any]]]:
    frames = results.get("frames")
    if frames is None:
        return []
    out = []
    for dpr_key, cases in frames.data.get("paint", {}).items():
        for name, case in cases.items():
            out.append((name, int(dpr_key[-1]), case))
    return out


def _paint_ok(case: dict[str, Any]) -> bool | None:
    med_limit, max_limit = case.get("limit") or [None, None]
    if med_limit is None and max_limit is None:
        return None
    meds, maxs = case.get("medians") or [], case.get("maxima") or []
    if not meds:
        return None
    ok = True
    if med_limit is not None:
        ok &= max(meds) <= med_limit
    if max_limit is not None:
        ok &= max(maxs) <= max_limit
    return ok


def _pacing_worst(pacing: dict[str, list[dict[str, float]]]) -> tuple[float, float]:
    p95 = max((r.get("p95", 0.0) for runs in pacing.values() for r in runs), default=0.0)
    mx = max((r.get("max", 0.0) for runs in pacing.values() for r in runs), default=0.0)
    return p95, mx


def _scenario_windows(results: dict[str, PartData]) -> list[dict[str, Any]]:
    scen = results.get("scenarios")
    if scen is None:
        return []
    return [w for run in scen.data.get("runs", []) for w in run.get("windows", [])]


def _target_rows(results: dict[str, PartData]) -> list[str]:
    rows: list[str] = []

    def add(target: str, threshold: str, measured: str, ok: bool | None) -> None:
        rows.append(f"| {cell(target)} | {cell(threshold)} | {cell(measured)} | {_verdict(ok)} |")

    for t in _timings(results, "cold:/grid_1e10x1e6"):
        add(
            "Jump to row 10^10 − 1 of `/grid_1e10x1e6`, cold (request → filled and painted)",
            "≤ 300 ms every run",
            fmt_range(t.values),
            max(t.values) <= JUMP_LIMIT_MS,
        )
    jumps = _timings(results, "cold:") + _timings(results, "warm:") + _timings(results, "random:")
    if jumps:
        worst = max(max(t.values) for t in jumps)
        add(
            "Every jump of the jump part (cold, warm and random; 4 datasets)",
            "≤ 300 ms each",
            f"{sum(len(t.values) for t in jumps)} jumps, slowest {fmt_ms(worst)}",
            worst <= JUMP_LIMIT_MS,
        )
    for kind, label in (("wheel:", "wheel storm"), ("thumb:", "thumb storm, uncached")):
        for t in _timings(results, kind):
            add(
                f"Cells filled after scrolling stops ({label}, `{t.key.split(':', 1)[1]}`)",
                "≤ 150 ms every run",
                fmt_range(t.values) + _over(t.values, FILLED_LIMIT_MS),
                max(t.values) <= FILLED_LIMIT_MS,
            )
    frames = results.get("frames")
    if frames is not None:
        for dpr_key, pacing in sorted(frames.data.get("pacing", {}).items()):
            p95, mx = _pacing_worst(pacing)
            runs = sum(len(v) for v in pacing.values())
            add(
                f"Frame pacing G7, DPR {dpr_key[-1]} (`/table`, `/grid_1e10x1e6`, `compound_wide`)",
                "p95 ≤ 16.7 ms, max ≤ 33 ms",
                f"{runs} runs of 5 s: worst p95 {fmt_ms(p95)}, worst max {fmt_ms(mx)}",
                p95 <= FRAME_P95_MS and mx <= FRAME_MAX_MS,
            )
    for name, dpr, case in _paint_rows(results):
        med_limit, max_limit = case.get("limit") or [None, None]
        if med_limit is None and max_limit is None:
            continue
        limits = " / ".join(
            x
            for x in (
                f"≤ {med_limit:g} ms median" if med_limit is not None else "",
                f"≤ {max_limit:g} ms max" if max_limit is not None else "",
            )
            if x
        )
        meds, maxs = case.get("medians") or [0.0], case.get("maxima") or [0.0]
        add(
            f"{name}, DPR {dpr} (FakeGrid synthetic)",
            limits,
            f"medians {min(meds):.2f}-{max(meds):.2f} ms, max {max(maxs):.2f} ms",
            _paint_ok(case),
        )
    for t in _timings(results, "slice:/s4m"):
        add(
            "Slice step shown (4 MiB chunks, first visits)",
            "≤ 150 ms every step",
            fmt_range(t.values),
            max(t.values) <= SLICE_LIMIT_MS,
        )
    copies = _timings(results, "copy:")
    if copies:
        worst = max(t.median or 0.0 for t in copies)
        gaps = [
            g for r in results.values() for v in r.data.get("copy_gaps", {}).values() for g in v
        ]
        add(
            "Copy of 100,000 cells: clipboard set, UI max gap",
            "≤ 2,000 ms, gap ≤ 100 ms",
            f"slowest median {fmt_ms(worst)} ({len(copies)} cases); largest gap "
            f"{fmt_ms(max(gaps) if gaps else None)}",
            worst <= COPY_LIMIT_MS and (max(gaps) if gaps else 0.0) <= GAP_LIMIT_MS,
        )
    for t in _timings(results, "tooltip"):
        add("Tooltip (after the first)", "≤ 2 ms", fmt_range(t.values), max(t.values) <= 2.0)
    for t in _timings(results, "native_repaint"):
        add(
            "Native cocoa full repaint (reported)",
            "≤ 10 ms",
            fmt_range(t.values),
            (t.median or 0.0) <= NATIVE_REPAINT_MS,
        )
    memory = results.get("memory")
    if memory is not None and memory.data.get("sessions"):
        sessions = [x for x in memory.data["sessions"] if "peaks" in x]
        ok_mem = all(x["peaks"] <= x["limit"] for x in sessions)
        margins = [(x["peaks"] - x["baselines"]) / x["budget"] for x in sessions]
        add(
            "Memory session: Σ peaks ≤ Σ baselines + 1.15 × 256 MiB",
            "≤ 1.15 × budget above the baselines",
            f"{len(sessions)} sessions: {min(margins):.3f}-{max(margins):.3f} × budget",
            ok_mem and len(sessions) == len(memory.data["sessions"]),
        )
        gaps = [x["watchdog"].get("max_gap_ms", 0.0) for x in sessions]
        p99c = [x["watchdog"].get("p99_corrected_ms", 0.0) for x in sessions]
        add(
            "Memory session responsiveness (strict)",
            "max gap ≤ 100 ms, p99\\* ≤ 50 ms",
            f"max gap {min(gaps):.1f}-{max(gaps):.1f} ms, "
            f"p99\\* {min(p99c):.1f}-{max(p99c):.1f} ms",
            max(gaps) <= GAP_LIMIT_MS and max(p99c) <= P99C_LIMIT_MS,
        )
    scen = results.get("scenarios")
    cases = [c for r in (scen.data.get("runs", []) if scen else []) for c in r.get("cases", [])]
    if cases:
        failed = sorted({c["name"] for c in cases if c["outcome"] != "passed"})
        add(
            "Scenario tests G1-G7 with every strict assertion (filled, frames, copy, reads)",
            "every test passes with `TINYH5_STRICT_TIMING=1`",
            f"{sum(c['outcome'] == 'passed' for c in cases)} of {len(cases)} pass"
            + (f"; failing: {', '.join(failed)}" if failed else ""),
            not failed,
        )
    windows = _scenario_windows(results)
    if windows:
        bad = [
            w
            for w in windows
            if w["max_gap_ms"] > GAP_LIMIT_MS or w["p99_corrected_ms"] > P99C_LIMIT_MS
        ]
        worst_w = max(windows, key=lambda w: w["max_gap_ms"])
        add(
            "Responsiveness scenarios G1-G7 (strict)",
            "max gap ≤ 100 ms, p99\\* ≤ 50 ms per window",
            f"{len(windows) - len(bad)} of {len(windows)} windows pass; largest gap "
            f"{worst_w['max_gap_ms']:.1f} ms ({worst_w['scenario']})",
            not bad,
        )
    walk = results.get("walk")
    if walk is not None and walk.data.get("cases"):
        cases = walk.data["cases"]
        failed = [c for c in cases if c["outcome"] not in ("passed", "skipped")]
        add(
            "Robustness walk: every ci fixture, every dataset to its end, no internal error",
            "0 failures",
            f"{len(cases) - len(failed)} of {len(cases)} files pass in {walk.data['wall_s']:.0f} s",
            not failed,
        )
    return rows


def _section_jump(results: dict[str, PartData]) -> list[str]:
    part = results.get("jump")
    if part is None:
        return ["Not run."]
    out = [
        (
            "Go to Row's `GridController.goto` to the last row (cold, then warm) and to random "
            "cells (row and column); each run on the file opened again. The details give the tile "
            "jobs' "
            "time on the I/O thread and the first tile's read (BlockCache hits / fill blocks / "
            "planned blocks)."
        )
    ]
    out.append(_timing_table(part.timings))
    out += [f"* {cell(v)}." for k, v in part.facts.items() if not k.startswith("qt ")]
    return out


def _section_frames(results: dict[str, PartData]) -> list[str]:
    part = results.get("frames")
    if part is None:
        return ["Not run."]
    out = [
        (
            "G7: a 60 Hz `PreciseTimer` scrolls 3 rows per frame (pixel deltas, the wheel path and "
            "its blit) for 5 s, the text cache cleared first; a frame's latency runs from its "
            "scroll event to the end of the last grid paint that started before the next frame "
            "(no paint, or more than 16.7 ms: dropped). Paint flushes per second count the "
            "cells' paints."
        )
    ]
    lines = [
        (
            "| DPR | Dataset | Runs | p50 | p95 (median / worst) | Max (median / worst) | Dropped "
            "frames (median) | Paints per s | UI max gap (worst) |"
        ),
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for dpr_key, pacing in sorted(part.data.get("pacing", {}).items()):
        for path, runs in pacing.items():
            if not runs:
                continue

            def col(key: str, runs: list[dict[str, float]] = runs) -> list[float]:
                return [float(r.get(key, 0.0)) for r in runs]

            lines.append(
                f"| {dpr_key[-1]} | `{path}` | {len(runs)} | {statistics.median(col('p50')):.2f} "
                f"ms | {statistics.median(col('p95')):.2f} / {max(col('p95')):.2f} ms | "
                f"{statistics.median(col('max')):.2f} / {max(col('max')):.2f} ms | "
                f"{statistics.median(col('dropped')):.0f} of "
                f"{statistics.median(col('frames')):.0f} | "
                f"{statistics.median(col('paints_per_s')):.1f} | {max(col('max_gap')):.1f} ms |"
            )
    out.append("\n".join(lines))
    paint = _paint_rows(results)
    if paint:
        out.append(
            "The 8.5 paint and wheel cases (gate 2's method, strict limits): a stand-alone "
            "`DataGrid` and `GridController` with the real painter, scroll bars and a11y model on "
            "FakeGrid's synthetic 10^10-row int32 / int8 matrices, delivered synchronously. A full "
            "repaint is the parts' paint time after `scroll_to_row` to a random row (first-paint "
            "formatting included; 25 jumps, the first 3 dropped); a wheel latency runs from just "
            "before a -120 notch (125 Hz) to the end of the last paint that started before the "
            "next. One process per DPR; medians and maxima per repeat."
        )
        lines = [
            "| Case | DPR | Viewport | Column | Cells | Medians | Maxima | Strict limit | Result |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for name, dpr, case in paint:
            med_limit, max_limit = case.get("limit") or [None, None]
            limit = " / ".join(
                x
                for x in (
                    f"median ≤ {med_limit:g}" if med_limit is not None else "",
                    f"max ≤ {max_limit:g}" if max_limit is not None else "",
                )
                if x
            )
            vp = case.get("viewport") or [0, 0]
            lines.append(
                f"| {cell(name)} | {dpr} | {vp[0]}×{vp[1]} | {case.get('col_px', '?')} px | "
                f"{case.get('cells', '?'):,} | "
                f"{', '.join(f'{x:.2f}' for x in case.get('medians', []))} ms | "
                f"{', '.join(f'{x:.2f}' for x in case.get('maxima', []))} ms | {limit or '—'} | "
                f"{_verdict(_paint_ok(case)) if limit else 'n/a'} |"
            )
        out.append("\n".join(lines))
    big = part.data.get("big_repaint")
    if big:
        out.append(
            "Full-repaint jumps of the real pipeline at 2560 × 1440, DPR 2 (the window resized "
            "to 2560 × 1440; its grid gets what the tree and the Inspector leave): random "
            "`scroll_to_row` jumps to filled and painted, the paint time such a jump costs "
            "(skeleton paint plus the arriving tiles' rectangles), and forced repaints of the "
            "filled viewport with every chunk formatted again and with the texts cached."
        )
        lines = [
            (
                "| Dataset | Cells viewport | Visible | Jump → filled | Paint per jump | Repaint, "
                "formatting | Repaint, cached |"
            ),
            "|---|---|---|---|---|---|---|",
        ]
        for path, b in big.items():
            vp = b.get("viewport", [0, 0])
            lines.append(
                f"| `{path}` | {vp[0]}×{vp[1]} | {b.get('rows')} rows × {b.get('columns')} "
                f"columns | {fmt_stats(b.get('jump_filled'))} | {fmt_stats(b.get('jump_paint'))}"
                f" | {fmt_stats(b.get('repaint_format'))} | {fmt_stats(b.get('repaint_cached'))} |"
            )
        out.append("\n".join(lines))
    child = part.data.get("dpr2_child")
    if child:
        out.append(
            f"* The DPR-2 child (device pixel ratio {part.data.get('dpr', {}).get('dpr2', '?')}) "
            f"ran {child.get('wall_s', '?')} s and peaked at {fmt_mb(child.get('rss_peak'))}."
        )
    return out


def _section_scenarios(results: dict[str, PartData]) -> list[str]:
    part = results.get("scenarios")
    if part is None:
        return ["Not run."]
    runs = part.data.get("runs", [])
    out = [
        (
            "Each G-test of `tests/ui/test_responsiveness.py` run in its own pytest process "
            f"({len({r['rep'] for r in runs})} times), `TINYH5_STRICT_TIMING=1`; the numbers come "
            "from the tests' JSON-lines report (`TINYH5_SCENARIO_REPORT`) and their JUnit "
            "properties. A test that misses a strict limit fails; its measuring window is still "
            "reported."
        )
    ]
    groups: dict[str, list[dict[str, Any]]] = {}
    for w in _scenario_windows(results):
        groups.setdefault(w["scenario"], []).append(w)
    lines = [
        (
            "| Measuring window | Runs | Max gap per run | p99\\* per run | Stalls | Swap / load "
            "(first run) | Result (strict) |"
        ),
        "|---|---|---|---|---|---|---|",
    ]
    for name, ws in groups.items():
        ok = all(
            w["max_gap_ms"] <= GAP_LIMIT_MS and w["p99_corrected_ms"] <= P99C_LIMIT_MS for w in ws
        )
        fails = sum(
            1 for w in ws if w["max_gap_ms"] > GAP_LIMIT_MS or w["p99_corrected_ms"] > P99C_LIMIT_MS
        )
        w0 = ws[0]
        lines.append(
            f"| {cell(name)} | {len(ws)} | {' / '.join(f'{w["max_gap_ms"]:.1f}' for w in ws)} ms"
            f" | {' / '.join(f'{w["p99_corrected_ms"]:.1f}' for w in ws)} ms | "
            f"{sum(len(w['stalls']) for w in ws)} | {w0.get('swap_before_mb') or 0:,.0f} MB / "
            f"{w0.get('load_before')} | {'passes' if ok else f'**fails** ({fails} of {len(ws)})'}"
            " |"
        )
    out.append("\n".join(lines))
    facts = []
    for name, ws in groups.items():
        notes: dict[str, list[str]] = {}
        for w in ws:
            for k, v in w.get("notes", {}).items():
                notes.setdefault(k, []).append(str(v))
        keep = {
            k: v
            for k, v in notes.items()
            if any(
                word in k
                for word in ("filled", "jumps", "ends", "pages", "copied", "p95", "max", "last")
            )
        }
        if keep:
            text = "; ".join(f"{k}: {' / '.join(v)}" for k, v in keep.items())
            facts.append(f"* **{cell(name)}**: {cell(text[:900])}.")
    out.append("\n".join(facts))
    tests: list[tuple[int, dict[str, Any]]] = []
    tests.extend((r["rep"], c) for r in runs for c in r.get("cases", []))
    failed = [(rep, c) for rep, c in tests if c["outcome"] == "failed"]
    out.append(
        f"* Test cases: {len(tests) - len(failed)} of {len(tests)} pass the strict limits"
        + (
            "; failed: "
            + "; ".join(f"{c['name']} (run {rep + 1}): {c['message'][:200]}" for rep, c in failed)
            if failed
            else ""
        )
        + "."
    )
    dpr2 = [
        (rep, k, v)
        for rep, c in tests
        for k, v in c["properties"].items()
        if k.startswith("g7_dpr2_")
    ]
    if dpr2:
        parts = []
        for rep, k, v in dpr2:
            try:
                st = json.loads(v)
                parts.append(f"{k[8:]} run {rep + 1}: p95 {st['p95']} ms, max {st['max']} ms")
            except (ValueError, KeyError):
                continue
        out.append("* G7's DPR-2 child: " + cell("; ".join(parts)) + ".")
    return out


def _section_memory(results: dict[str, PartData]) -> list[str]:
    part = results.get("memory")
    if part is None:
        return ["Not run."]
    sessions = part.data.get("sessions", [])
    out = [
        (
            "`python -m tests.system.session_main` (8.6): a fresh interpreter, the real window and "
            "services offscreen, `MemoryBudget(256 MiB)`, `runtime.malloc_env()`; 500 seeded jumps "
            "round-robin over G3's six datasets (a dataset switch before each), then the end of "
            "each. Peaks are the OS's per-process peak footprint "
            "(`ri_lifetime_max_phys_footprint`) of the UI process and the worker, read at the end "
            "while both live; baselines after the warm-up. MB = 10^6 bytes."
        )
    ]
    lines = [
        (
            "| Seed | Σ baselines (UI + worker) | Σ peaks (UI + worker) | Peaks − baselines "
            "| Limit | Max gap / p99\\* / stalls | Swap before → after | Load before → after "
            "| Wall | Result |"
        ),
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for x in sessions:
        if "peaks" not in x:
            lines.append(f"| {x['seed']} | — | — | — | — | — | — | — | — | {cell(x['verdict'])} |")
            continue
        m = x["machine"]
        w = x["watchdog"]
        lines.append(
            f"| {x['seed']} | {x['baselines'] / 1e6:.1f} ({x['ui'][0] / 1e6:.1f} + "
            f"{x['worker'][0] / 1e6:.1f}) | {x['peaks'] / 1e6:.1f} ({x['ui'][1] / 1e6:.1f} + "
            f"{x['worker'][1] / 1e6:.1f}) | {(x['peaks'] - x['baselines']) / 1e6:.1f} "
            f"({(x['peaks'] - x['baselines']) / x['budget']:.3f} × budget) | "
            f"{x['limit'] / 1e6:.1f} | {w.get('max_gap_ms')} / {w.get('p99_corrected_ms')} / "
            f"{w.get('stall_count')} | {m.get('swap_before') or 0:,.0f} → "
            f"{m.get('swap_after') or 0:,.0f} MB | {m.get('load_before') or 0:.2f} → "
            f"{m.get('load_after') or 0:.2f} | {x['wall_s']:.1f} s | "
            f"{'passes' if x['verdict'] == 'passes' else '**' + cell(x['verdict'][:160]) + '**'} |"
        )
    out.append("\n".join(lines))
    facts = []
    full = [x for x in sessions if "latency" in x]
    if full:
        names = sorted({k for x in full for k in x["latency"]})
        parts = []
        for name in names:
            meds = [x["latency"][name]["median"] for x in full if name in x["latency"]]
            maxs = [x["latency"][name]["max"] for x in full if name in x["latency"]]
            label = ("end of " if name.startswith("END ") else "") + name.split(":", 1)[1]
            parts.append(f"{label} {min(meds):.1f}-{max(meds):.1f} / {max(maxs):.1f} ms")
        facts.append("* Jump → filled, median / max over the sessions: " + "; ".join(parts) + ".")
        stalls = sorted(
            ((s[0], s[1], x["seed"]) for x in full for s in x["watchdog"].get("stalls", [])),
            key=lambda t: -t[0],
        )[:5]
        if stalls:
            facts.append(
                "* Largest stalls: "
                + "; ".join(
                    f"{d:.0f} ms (seed {seed}){': ' + ', '.join(tasks[:3]) if tasks else ''}"
                    for d, tasks, seed in stalls
                )
                + "."
            )
        peaks = full[0].get("budget_peaks", {})
        if peaks:
            facts.append(
                "* Budget peaks per account (seed "
                f"{full[0]['seed']}): "
                + ", ".join(f"{k} {v / 1e6:.1f} MB" for k, v in peaks.items() if v)
                + f"; UI `ru_maxrss` {fmt_mb(full[0].get('ui_maxrss'))}."
            )
    out.append("\n".join(facts))
    return out


def _section_walk(results: dict[str, PartData]) -> list[str]:
    part = results.get("walk")
    if part is None:
        return ["Not run."]
    cases = part.data.get("cases", [])
    out = [
        (
            "`tests/ui/test_robustness_gui.py` (8.7) in one pytest process at the rig's 512 MiB: "
            "every ci file opened and walked in the window; each DATASET row selected gets its "
            f"Data tab, its first viewport, Ctrl/⌘+End and every slider at its end. Whole run "
            f"{part.data.get('wall_s', 0):.0f} s."
        )
    ]
    slow = sorted(cases, key=lambda c: -c["time"])[:4]
    out.append(
        "* Slowest files: "
        + "; ".join(f"{c['name'].split('[')[-1].rstrip(']')} {c['time']:.1f} s" for c in slow)
        + f"; {len(cases)} files, "
        + f"{sum(c['outcome'] == 'passed' for c in cases)} passed."
    )
    for c in cases:
        summary = c["properties"].get("robustness_walk")
        if summary and c["time"] > 5:
            out.append(f"* {cell(summary[:600])}")
    return out


def _section_costs(results: dict[str, PartData]) -> list[str]:
    part = results.get("costs")
    if part is None:
        return ["Not run."]
    out = [
        (
            "Costs earlier waves reported as misses under rule 0.19 or as open questions, measured "
            "again here: core calls in the part's process before its window exists, the others on "
            "the real I/O thread (their duration from its task trace)."
        )
    ]
    out.append(_timing_table(part.timings))
    first = part.data.get("first_paint")
    if first:
        out.append(
            f"* First grid paints of a fresh process (`/table`, right after start-up): selection → "
            f"filled and painted {fmt_ms(first['shown_ms'])}; its first cells paints "
            f"{', '.join(fmt_ms(x) for x in first['first_cells_paints'])}; later full repaints "
            f"that format every visible chunk again: {fmt_stats(first['later_repaints'])}."
        )
    out += [
        f"* {cell(v)}."
        for k, v in part.facts.items()
        if not k.startswith("qt ") and k != "generated"
    ]
    return out


def _section_native(results: dict[str, PartData]) -> list[str]:
    part = results.get("native")
    if part is None or not part.timings:
        return [
            (
                "Not measured in this run (`--native` not given); the offscreen numbers above "
                "stand in for every platform."
            )
        ]
    out = [
        (
            f"Qt platform `{part.facts.get('qt platform', '?')}`, {part.facts.get('screen', '?')}; "
            "the app's own window at its first-start size, `/grid_1e10x1e6` on the Data tab."
        )
    ]
    out.append(_timing_table(part.timings))
    pacing = part.data.get("pacing") or []
    if pacing:
        out.append(
            "* Frame pacing (G7's 60 Hz scroll, 3 runs of 5 s): "
            + "; ".join(
                f"p50 {r.get('p50')} ms, p95 {r.get('p95')} ms, max {r.get('max')} ms, "
                f"{r.get('dropped', 0):.0f} of {r.get('frames', 0):.0f} frames dropped, "
                f"{r.get('paints_per_s')} paints/s (paint-to-paint median "
                f"{r.get('paint_interval_p50')} ms)"
                for r in pacing
            )
            + "."
        )
    return out


def _section_parts(results: dict[str, PartData]) -> list[str]:
    lines = [
        (
            "| Part | UI process peak RSS | Wall time | Swap before → after | Load before → after "
            "| Noisy |"
        ),
        "|---|---|---|---|---|---|",
    ]
    for name, r in results.items():
        m = r.machine
        swap = (
            f"{m.get('swap_before') or 0:,.0f} → {m.get('swap_after') or 0:,.0f} MB"
            if m.get("swap_before") is not None
            else "—"
        )
        load = (
            f"{m.get('load_before') or 0:.2f} → {m.get('load_after') or 0:.2f}"
            if m.get("load_before") is not None
            else "—"
        )
        lines.append(
            f"| `{name}` | {fmt_mb(r.rss_peak) if name not in NO_QT_PARTS else '—'} | "
            f"{r.seconds:.0f} s | {swap} | {load} | {r.noisy() or 'no'} |"
        )
    return ["\n".join(lines)]


def render(results: dict[str, PartData], machine: Machine, args: argparse.Namespace) -> str:
    qt = next((r.facts["qt version"] for r in results.values() if "qt version" in r.facts), "?")
    swaps = {reading for _moment, reading in machine.swap}
    out = [
        "# TinyH5 performance (Milestone 3: data grid)",
        (
            f"Generated by `scripts/measure_m3.py` on {machine.date} in "
            f"{machine.seconds / 60:.0f} min; regenerate with `MallocLargeCache=0 uv run python "
            "scripts/measure_m3.py --native --cold --wide-2m PATH/wide_group.h5` (`--native` "
            "shows a window for under a minute; without `--wide-2m` the 2,000,004-link row is "
            "skipped). The script rewrites only this generated part, between its two marker "
            "comments; the Milestone 1 and 2 sections above and the hand-written *Milestone 3 "
            "notes* after the end marker are kept. Every number in this generated part was "
            "measured by that script."
        ),
        "## Milestone 3 machine",
        "\n".join(
            [
                ln.replace("PySide6-Essentials", f"Qt {qt}, PySide6-Essentials")
                for ln in machine.lines
            ]
            + (
                [f"* Swap: {swaps.pop()}, before the run and after every part."]
                if len(swaps) == 1
                else [f"* Swap {moment}: {reading}." for moment, reading in machine.swap]
            )
        ),
        "## Milestone 3 method",
        METHOD.format(runs=args.runs, repeats=args.repeats),
        "## Milestone 3 targets",
        "| Target (contract 8.4/8.5, PROMPT 7) | Threshold (strict, local) | Measured | Result |\n"
        "|---|---|---|---|\n" + "\n".join(_target_rows(results)),
        "## Jumps",
        *_section_jump(results),
        "## Scroll stop",
    ]
    stop = results.get("scrollstop")
    if stop is None:
        out.append("Not run.")
    else:
        out.append(
            "G1: one wheel event per millisecond for 2 s (three notches down for every one up), "
            "after `clear_caches` and `drop_tiles`; G2: the vertical thumb dragged to random "
            "positions for 2 s, then the reads in flight finish, `clear_caches` and `drop_tiles`, "
            "and one last move (its read uncached). Filled is measured from the last event."
        )
        out.append(_timing_table(stop.timings))
    out += ["## Frame pacing and paint", *_section_frames(results), "## Slices"]
    slices = results.get("slices")
    if slices is None:
        out.append("Not run.")
    else:
        out.append(
            "The first slider of a 3-D dataset stepped with `SliceBar.step` (as `.` does), each "
            "step after the previous slice was shown and 60 ms had passed (the throttle's 50 ms "
            "spacing): first visits decode one chunk each; the steps back revisit them."
        )
        out.append(_timing_table(slices.timings))
        if "generated" in slices.facts:
            out.append(f"* {slices.facts['generated']}.")
    out.append("## Copy")
    copy = results.get("copy")
    if copy is None:
        out.append("Not run.")
    else:
        out.append(
            "A selection of about 100,000 cells copied with `GridPanel.copy` (Copy): the TSV is "
            "built on the I/O thread in 20 ms slices; timed from the call to `copyFinished` "
            "(the text on the clipboard), under the 5 ms watchdog."
        )
        out.append(_timing_table(copy.timings))
    out += [
        "## Memory session",
        *_section_memory(results),
        "## Responsiveness scenarios G1-G7",
        *_section_scenarios(results),
        "## Robustness walk",
        *_section_walk(results),
        "## Read costs and first paints",
        *_section_costs(results),
        "## Native platform (Milestone 3)",
        *_section_native(results),
        "## Milestone 3 parts",
        (
            "Each part's process (wall time, its own peak RSS; the pytest and session children of "
            "`memory`, `scenarios` and `walk` are separate processes), and the machine around it."
        ),
        *_section_parts(results),
    ]
    errors = [(part, e) for part, r in results.items() for e in r.errors]
    if errors:
        out.append("## Errors in this run")
        out.append("\n".join(f"* `{part}`: {cell(e[-600:])}" for part, e in errors))
    else:
        out.append("No part logged an ERROR record from a `tinyh5` logger.")
    return "\n\n".join(x for x in out if x) + "\n"


def write_section(doc: Path, section: str) -> None:
    """Replace the generated Milestone 3 section of ``doc`` (between this script's markers),
    keeping everything else; without the markers the block goes after Milestone 2's end marker
    and Milestone 2's notes (before the next level-1/2 heading that is not part of them)."""
    text = doc.read_text("utf-8") if doc.exists() else ""
    block = f"{BEGIN_MARK}\n\n{section.strip()}\n\n{END_MARK}"
    if BEGIN_MARK in text and END_MARK in text:
        head, rest = text.split(BEGIN_MARK, 1)
        _old, tail = rest.split(END_MARK, 1)
        text = head + block + tail
    else:
        at = len(text)
        if M2_END_MARK in text:
            start = text.index(M2_END_MARK) + len(M2_END_MARK)
            notes = text.find(M2_NOTES_HEADING, start)
            scan = notes + len(M2_NOTES_HEADING) if notes >= 0 else start
            at = len(text)
            for marker in ("\n# ", "\n## ", "\n<!-- "):
                found = text.find(marker, scan)
                if found >= 0:
                    at = min(at, found + 1)
        head, tail = text[:at].rstrip("\n"), text[at:]
        text = head + "\n\n" + block + "\n" + ("\n" + tail if tail else "")
    doc.parent.mkdir(parents=True, exist_ok=True)
    doc.write_text(text, encoding="utf-8", newline="\n")  # LF on every platform


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.part is not None:
        return child_main(args)
    sys.path.insert(0, str(REPO_ROOT))
    if args.render_only:
        return render_only(args)
    return parent_main(args)


if __name__ == "__main__":
    raise SystemExit(main())
