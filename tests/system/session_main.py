"""The scripted memory session (contract 8.6), run in a fresh interpreter.

``python -m tests.system.session_main --out FILE --fixtures DIR --work DIR [--jumps 500]
[--seed 101] [--budget-mib 256]`` with the repository as the working directory (so ``tests``
imports, also in the spawned worker for its ``TINYH5_CHILD_HOOK``). The parent
(``tests/system/test_memory_session.py``, and ``test_session_command.py`` with 3 jumps) builds
that command and its environment with :func:`session_argv` and :func:`session_env` and asserts
on the JSON written to ``--out``.

The child runs the real ``MainWindow`` on the real services (``app.build_services``: thread-mode
I/O, the spawned worker) offscreen with ``MemoryBudget(256 MiB)``, the read-path guard in this
process and, through ``TINYH5_CHILD_HOOK``, in the worker. Every step goes through the window:
tree navigation, ``CenterStack``, ``GridPanel``, ``GridController``, ``GridService``, the I/O
thread.

* **Baseline**, per process (UI, worker): the window shown, the worker ready, a 300 ms warm-up
  with both fonts painted, ``gc.collect()`` + ``gc.freeze()``, before any file opens; on Linux
  the peak counters start again there (``clear_refs``, :mod:`tests.system.peakmem`).
* **Steps** (:data:`STEPS`, an extensible list: Milestones 4 and 5 append theirs): show the six
  datasets of G3 once; :data:`JUMPS` random jumps (seeded, random row **and** column) round-robin
  over them, each after a switch to its dataset through the tree, each waiting for "viewport
  filled" or the designed error state; then the last row and last column of each dataset.
* **Peaks**, read from the OS per process at the end while both live: macOS
  ``ri_lifetime_max_phys_footprint``, Linux ``VmHWM``, Windows ``peak_wset`` [TS3]. No sampling
  thread (a third GIL-active thread raised UI stalls [G13]).
* An ``EventLoopWatchdog`` at 5 ms measures the steps (PROMPT 7 measures responsiveness during
  the scripted session); its max gap and p99* go into the JSON, as do the cgroup v2 memory files
  on Linux (``memory.max``, ``memory.peak``, ``memory.events``), the worker's pid and states,
  the budget's peaks and every ``ERROR`` record of a ``tinyh5`` logger.

Spawn re-imports this module in the worker as ``__mp_main__``: everything that imports Qt,
NumPy or h5py stays inside :func:`main` (the worker must load no Qt).
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import math
import os
import random
import statistics
import sys
import time
import traceback
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

__all__ = [
    "BUDGET_MIB",
    "DATASETS",
    "JUMPS",
    "LIMIT_FACTOR",
    "SEED",
    "STEPS",
    "main",
    "session_argv",
    "session_env",
]

REPO: Final = Path(__file__).resolve().parents[2]
MODULE: Final = "tests.system.session_main"
#: The session's budget and the pass factor (8.6: Σ peaks ≤ Σ baselines + 1.15 × budget).
BUDGET_MIB: Final = 256
LIMIT_FACTOR: Final = 1.15
JUMPS: Final = 500
SEED: Final = 101
#: G3's six datasets (8.4), as (fixture file, dataset path). At 256 MiB ``/bigchunk_128m`` is
#: the designed error state ("Chunk too large for memory budget (128 MB chunk, 256 MB budget)").
DATASETS: Final[tuple[tuple[str, str], ...]] = (
    ("huge_sparse.h5", "/sparse"),
    ("huge_contig.h5", "/contig_2d_400g"),
    ("huge_contig.h5", "/contig_200g"),
    ("big_table.h5", "/table"),
    ("huge_sparse.h5", "/grid_1e10x1e6"),
    ("huge_sparse.h5", "/bigchunk_128m"),
)
#: Longest wait for one step (a dataset shown, a jump filled).
STEP_TIMEOUT_S: Final = 60.0
WATCHDOG_MS: Final = 5
STALL_MS: Final = 40.0
WARMUP_S: Final = 0.3
#: Memory samples during the jumps: every this many jumps.
SAMPLE_EVERY: Final = 25
#: The environment the parent gives the child: the read-path guard in the worker, no re-exec.
CHILD_HOOK_ENV: Final = "TINYH5_CHILD_HOOK"
CHILD_HOOK: Final = "tests.guard:install"
REEXEC_GUARD_ENV: Final = "TINYH5_NO_REEXEC"
#: Every variable ``runtime.malloc_env`` sets on some platform (removed for the run without it).
MALLOC_KEYS: Final = ("MallocLargeCache", "MALLOC_MMAP_THRESHOLD_", "MALLOC_TRIM_THRESHOLD_")

type Wait = Callable[[], bool]


def viewport_filled(controller: Any, grid: Any) -> bool:
    """``GridController.filled`` for a viewport that has its size (``filled`` is also true
    while the cells have no size yet, before the first viewport is asked for)."""
    c = controller
    if not c.filled:
        return False
    if c.phase != "ready" or grid.isHidden() or c.rows.count == 0 or c.layout.visual_count == 0:
        return True  # a designed state, a value card, no rows or no columns
    return c.rows.view_px > 0 and c.cols.view_px > 0 and bool(c.needed)


# =============================================================================================
# the command (parent side; stdlib only, so the parent imports no Qt from here)
# =============================================================================================
def session_argv(
    out: Path,
    fixtures: Path,
    work: Path,
    *,
    jumps: int = JUMPS,
    seed: int = SEED,
    budget_mib: int = BUDGET_MIB,
) -> list[str]:
    """The child's command line (run it with the repository as the working directory)."""
    return [
        sys.executable,
        "-m",
        MODULE,
        "--out",
        str(out),
        "--fixtures",
        str(fixtures),
        "--work",
        str(work),
        "--jumps",
        str(int(jumps)),
        "--seed",
        str(int(seed)),
        "--budget-mib",
        str(int(budget_mib)),
    ]


def session_env(base: Mapping[str, str] | None = None, *, malloc: bool = True) -> dict[str, str]:
    """The child's environment: ``base`` (default ``os.environ``) offscreen, with the worker's
    read-path guard hook, no macOS re-exec, and ``runtime.malloc_env()`` (3.7) unless
    ``malloc`` is False (the CI ``memory-cap`` job runs the session both ways)."""
    from tinyh5.services.runtime import malloc_env

    env = dict(os.environ if base is None else base)
    for key in MALLOC_KEYS:
        env.pop(key, None)
    if malloc:
        env.update(malloc_env())
    env["QT_QPA_PLATFORM"] = "offscreen"
    env[CHILD_HOOK_ENV] = CHILD_HOOK
    env[REEXEC_GUARD_ENV] = "1"
    env.setdefault("PYTHONFAULTHANDLER", "1")
    return env


# =============================================================================================
# the child
# =============================================================================================
@dataclass
class Session:
    """What the steps act on and what they record (child, UI thread)."""

    window: Any
    services: Any
    panel: Any
    controller: Any
    datasets: tuple[tuple[str, str], ...]
    file_ids: dict[str, int]
    rng: random.Random
    jumps: int
    mem: Callable[[str], dict[str, Any]]
    latency: dict[str, list[float]] = field(default_factory=dict)
    open_latency: dict[str, list[float]] = field(default_factory=dict)
    outcomes: dict[str, dict[str, int]] = field(default_factory=dict)
    dims: dict[str, list[int]] = field(default_factory=dict)
    samples: list[dict[str, Any]] = field(default_factory=list)
    shown: tuple[str, str] | None = None

    def count(self, name: str, what: str) -> None:
        bucket = self.outcomes.setdefault(name, {})
        bucket[what] = bucket.get(what, 0) + 1

    def show(self, key: tuple[str, str]) -> Iterator[Wait]:
        """Select a dataset in the tree (Data tab) and wait for its viewport or its state."""
        file_name, path = key
        fid = self.file_ids[file_name]
        window, panel, c = self.window, self.panel, self.controller
        t0 = time.perf_counter()
        window.navigation().go(fid, path)
        yield (
            lambda: (
                window.center().page() == "data"
                and panel.current() == (fid, path)
                and c.phase not in ("idle", "opening")
            )
        )
        yield lambda: viewport_filled(c, panel.grid)
        name = f"{file_name}:{path}"
        self.open_latency.setdefault(name, []).append((time.perf_counter() - t0) * 1e3)
        self.count(name, f"open:{c.phase}")
        if c.phase == "ready":
            self.dims[name] = [int(c.rows.count), int(c.layout.count)]
        self.shown = key

    def jump(self, key: tuple[str, str], *, end: bool) -> Iterator[Wait]:
        """A jump to a random cell (or to the last cell) of ``key``'s dataset, shown first."""
        if self.shown != key:
            yield from self.show(key)
        from tinyh5.services.goto import GotoTarget

        c = self.controller
        name = f"{key[0]}:{key[1]}"
        if c.phase != "ready":  # the designed state of this dataset (e.g. a chunk too large)
            self.count(name, f"{'end' if end else 'jump'}:{c.phase}")
            return
        rows, cols = int(c.rows.count), int(c.layout.count)
        if end:
            row, col = rows - 1, cols - 1
        else:
            row, col = self.rng.randrange(rows), self.rng.randrange(cols)
        t0 = time.perf_counter()
        c.goto(GotoTarget(row, col))
        yield lambda: viewport_filled(c, self.panel.grid)
        self.latency.setdefault(("END " if end else "") + name, []).append(
            (time.perf_counter() - t0) * 1e3
        )
        self.count(name, f"{'end' if end else 'jump'}:{c.phase}")


def step_show_datasets(s: Session) -> Iterator[Wait]:
    """Show each of the six datasets once."""
    for key in s.datasets:
        yield from s.show(key)
    s.samples.append(s.mem("datasets_shown"))


def step_jumps(s: Session) -> Iterator[Wait]:
    """``s.jumps`` random jumps, round-robin over the datasets (a switch before each)."""
    for i in range(s.jumps):
        yield from s.jump(s.datasets[i % len(s.datasets)], end=False)
        if i % SAMPLE_EVERY == 0:
            s.samples.append(s.mem(f"jump{i}"))


def step_jump_ends(s: Session) -> Iterator[Wait]:
    """The last row and last column of each dataset."""
    for key in s.datasets:
        yield from s.jump(key, end=True)
    s.samples.append(s.mem("ends"))


#: The session's steps in order (8.6). Milestones 4 and 5 append theirs ("plot 3 columns
#: full-range", "zoom 20x", "build a histogram", "export 1 GB to CSV").
STEPS: list[tuple[str, Callable[[Session], Iterator[Wait]]]] = [
    ("show the six datasets", step_show_datasets),
    ("jumps", step_jumps),
    ("jump to the end of each dataset", step_jump_ends),
]


class _ErrorRecords(logging.Handler):
    """``ERROR`` and worse records of ``tinyh5`` loggers (rule 0.11, in the child)."""

    def __init__(self) -> None:
        super().__init__(level=logging.ERROR)
        self.records: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        try:
            text = f"{record.levelname} {record.name} [{record.threadName}]: {record.getMessage()}"
        except Exception as exc:
            text = f"{record.levelname} {record.name}: unformattable {exc!r}"
        if record.exc_info and record.exc_info[1] is not None:
            text += "\n" + logging.Formatter().formatException(record.exc_info)[-2000:]
        self.records.append(text)


def _stats(values: list[float]) -> dict[str, float]:
    ordered = sorted(values)
    return {
        "n": len(values),
        "median": round(statistics.median(values), 2),
        "p95": round(ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)], 2),
        "max": round(ordered[-1], 2),
    }


def _ru_maxrss() -> int | None:
    """This process's ``ru_maxrss`` (bytes on macOS, KiB on Linux; None on Windows)."""
    try:
        import resource
    except ImportError:  # Windows
        return None
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def _swap_used_mb() -> float | None:
    try:
        import psutil

        return round(psutil.swap_memory().used / 1e6, 1)
    except Exception:
        return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True)
    parser.add_argument("--fixtures", required=True)
    parser.add_argument("--work", required=True)
    parser.add_argument("--jumps", type=int, default=JUMPS)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--budget-mib", type=int, default=BUDGET_MIB)
    args = parser.parse_args(argv)
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    out = Path(args.out)
    fixtures = Path(args.fixtures)
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    errors = _ErrorRecords()
    logging.getLogger("tinyh5").addHandler(errors)

    from PySide6.QtCore import Qt, QTimer
    from PySide6.QtWidgets import QApplication, QLabel

    from tests import guard
    from tests.system.peakmem import cgroup_memory, reset_peak, sample
    from tinyh5.app import build_services, hand_grid_settings
    from tinyh5.core.budget import MemoryBudget
    from tinyh5.core.util import MiB
    from tinyh5.services.paths import AppPaths
    from tinyh5.services.runtime import configure_runtime
    from tinyh5.services.settings import Settings
    from tinyh5.services.types import Kind
    from tinyh5.ui.main_window import MainWindow
    from tinyh5.ui.theme.fonts import data_font, ui_font
    from tinyh5.ui.theme.icons import IconSet
    from tinyh5.ui.theme.manager import ThemeManager
    from tinyh5.ui.watchdog import EventLoopWatchdog

    guard.install()  # the read-path guard in this process (the worker gets it from the hook)
    t_start = time.perf_counter()
    app = QApplication(sys.argv[:1])
    configure_runtime()
    budget = MemoryBudget(args.budget_mib * MiB)
    over_seen: set[str] = set()
    max_used = [0]

    def on_budget(snap: Any) -> None:
        over_seen.update(getattr(snap, "over_limit", ()))
        max_used[0] = max(max_used[0], int(getattr(snap, "used", 0)))

    budget.add_listener(on_budget)
    services = build_services(budget, AppPaths(work / "config", work / "log", work / "cache"))
    icons = IconSet()
    theme = ThemeManager(app, icons, preference="light")
    settings = Settings(work / "settings.ini")
    window = MainWindow(services, theme, icons, settings, data_font())
    hand_grid_settings(window, settings)
    window.restore_layout()
    window.show()
    window.activateWindow()
    panel = window.grid_panel()
    controller = panel.controller
    dog = EventLoopWatchdog(WATCHDOG_MS, stall_ms=STALL_MS, io=services.io)
    dog.add_ui_trace(controller.paint_trace.entries)
    worker_states: list[str] = []
    services.browse.workerStateChanged.connect(lambda state: worker_states.append(str(state)))
    fatal: dict[str, int] = {}

    def on_fatal(error: Any) -> None:
        key = f"{getattr(error, 'kind', '?')}: {getattr(error, 'user_message', '')}"
        fatal[key] = fatal.get(key, 0) + 1

    controller.fatalError.connect(on_fatal)
    datasets = tuple(DATASETS)
    result: dict[str, Any] = {
        "schema": 1,
        "platform": sys.platform,
        "python": sys.version.split()[0],
        "argv": sys.argv,
        "budget_mib": args.budget_mib,
        "budget_bytes": args.budget_mib * MiB,
        "limit_factor": LIMIT_FACTOR,
        "jumps": args.jumps,
        "seed": args.seed,
        "datasets": [f"{f}:{p}" for f, p in datasets],
        "steps": [name for name, _ in STEPS],
        "env": {k: os.environ.get(k) for k in (*MALLOC_KEYS, CHILD_HOOK_ENV)},
        "errors": [],
    }

    def mem(tag: str) -> dict[str, Any]:
        pid = getattr(services.worker, "pid", None)
        return {
            "tag": tag,
            "t_s": round(time.perf_counter() - t_start, 2),
            "ui": sample(os.getpid()),
            "worker": sample(pid) if pid else None,
            "budget_used": budget.used(),
        }

    def elapsed_since(t0: float) -> Callable[[], bool]:
        return lambda: time.perf_counter() - t0 >= WARMUP_S

    def script() -> Iterator[Wait]:
        # 1. the worker ready, a warm-up with both fonts painted, then the baseline
        yield lambda: services.worker.state == "ready"
        labels = []
        for font in (ui_font(), data_font()):
            label = QLabel("TinyH5 warm-up 0123456789 · × → ⚠ –", window)
            label.setFont(font)
            label.show()
            labels.append(label)
        yield elapsed_since(time.perf_counter())
        for label in labels:
            label.hide()
            label.deleteLater()
        t0 = time.perf_counter()
        yield lambda: time.perf_counter() - t0 >= 0.05
        gc.collect()
        gc.freeze()
        pid = getattr(services.worker, "pid", None)
        result["worker_pid_start"] = pid
        result["peak_reset"] = reset_peak(os.getpid()) and bool(pid and reset_peak(pid))
        result["baseline"] = mem("baseline")
        # 2. open the three files through the open controller (as a drop does)
        names = sorted({f for f, _ in datasets})
        model = window.model()
        window.opener().open_paths([str(fixtures / f) for f in names])
        yield (
            lambda: (
                len(model.files()) >= len(names)
                and all(
                    model.file_kind(fid) in (Kind.FILE, Kind.FILE_ERROR) for fid, _ in model.files()
                )
            )
        )
        file_ids = {
            os.path.basename(services.browse.file_path(fid) or ""): fid for fid, _ in model.files()
        }
        result["files_open"] = mem("files_open")
        session = Session(
            window,
            services,
            panel,
            controller,
            datasets,
            file_ids,
            random.Random(args.seed),
            args.jumps,
            mem,
        )
        # 3. the steps, under the watchdog
        dog.start()
        t_steps = time.perf_counter()
        for _name, step in STEPS:
            yield from step(session)
        result["steps_wall_s"] = round(time.perf_counter() - t_steps, 2)
        dog.stop()
        rep = dog.report()
        result["watchdog"] = {
            "interval_ms": rep.interval_ms,
            "ticks": rep.ticks,
            "p50_ms": round(rep.p50_ms, 2),
            "p99_ms": round(rep.p99_ms, 2),
            "p99_corrected_ms": round(rep.p99_corrected_ms, 2),
            "max_ms": round(rep.max_ms, 2),
            "max_gap_ms": round(rep.max_gap_ms, 2),
            "stall_count": dog.stall_count,
            "stalls": [[round(s.duration_ms, 1), list(s.tasks)[:8]] for s in rep.stalls[:20]],
        }
        result["latency_ms"] = {k: _stats(v) for k, v in session.latency.items()}
        result["open_latency_ms"] = {k: _stats(v) for k, v in session.open_latency.items()}
        result["outcomes"] = session.outcomes
        result["dims"] = session.dims
        result["samples"] = session.samples
        result["fatal"] = fatal
        # 4. the peaks, while both processes live
        result["end"] = mem("end")
        result["worker_pid_end"] = getattr(services.worker, "pid", None)
        result["budget"] = {
            "max_used": max_used[0],
            "over_limit_seen": sorted(over_seen),
            "peaks": {account: budget.peak(account) for account in budget.accounts},
        }
        result["ui_ru_maxrss"] = _ru_maxrss()
        result["cgroup"] = cgroup_memory()

    gen = script()
    waiting: list[Wait] = [lambda: True]
    deadline = [time.perf_counter() + STEP_TIMEOUT_S]

    def finish() -> None:
        timer.stop()
        try:
            result["worker_states"] = list(worker_states)  # before shutdown stops the worker
            window.release()
            window.close()
            result["clean_shutdown"] = bool(services.shutdown(2.0))
        except Exception:
            result["errors"].append(traceback.format_exc()[-3000:])
        try:
            result["logged_errors"] = errors.records[:20]
            result["logged_error_count"] = len(errors.records)
            result["wall_s"] = round(time.perf_counter() - t_start, 2)
            result["swap_used_mb_end"] = _swap_used_mb()
            out.write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")
        finally:
            app.quit()  # the parent reads the JSON; a missing one fails its test

    def step() -> None:
        try:
            if waiting[0]():
                waiting[0] = next(gen)
                deadline[0] = time.perf_counter() + STEP_TIMEOUT_S
            elif time.perf_counter() > deadline[0]:
                result["errors"].append(
                    f"a step waited more than {STEP_TIMEOUT_S:.0f} s: phase {controller.phase}, "
                    f"shown {panel.current()}, page {window.center().page()}, in flight "
                    f"{len(controller.in_flight)}, last I/O jobs "
                    f"{[t.label for t in services.io.trace()[-8:]]}"
                )
                finish()
        except StopIteration:
            finish()
        except Exception:
            result["errors"].append(traceback.format_exc()[-3000:])
            finish()

    timer = QTimer()
    timer.setTimerType(Qt.TimerType.PreciseTimer)
    timer.setInterval(1)
    timer.timeout.connect(step)
    timer.start()
    app.exec()
    guard.uninstall()
    return 1 if result["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
