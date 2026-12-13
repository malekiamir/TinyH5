"""Measure TinyH5's Milestone 5b targets (whole-file search, the command palette, the Settings
dialog and the pandas adapters) on the real services and widgets and write them, with the
machine and the method, to the Milestone 5b section of ``docs/PERFORMANCE.md``.

    MallocLargeCache=0 uv run python scripts/measure_m5b.py                    # default parts
    MallocLargeCache=0 uv run python scripts/measure_m5b.py --only search,tables --runs 5
    MallocLargeCache=0 uv run python scripts/measure_m5b.py --only soak         # 10 minutes
    MallocLargeCache=0 uv run python scripts/measure_m5b.py --render-only --results DIR

Every part runs in a process of its own (``--part NAME``, internal) with
``runtime.malloc_env()``, ``TINYH5_STRICT_TIMING=1``, ``TINYH5_NO_REEXEC=1`` and
``TINYH5_APP_DIR`` in the work folder (contract 8.8, as ``measure_m5a.py``). The parts drive the
real services and widgets in this script's own harness, never ``MainWindow`` or ``tinyh5.app``:
a thread-mode ``IoService`` (its ``IoContext`` with the plot cache in the part's work folder), a
spawned ``WorkerClient``, ``TaskRegistry``, ``BrowseService``, and on top of them
``SearchService``, a ``FlatTreeModel`` with ``CommandPalette`` over a ``QMainWindow`` carrying
the real ``ActionRegistry``, ``SettingsDialog`` + ``SettingsApplier`` on ``PlotService`` and
``StatsService``, or ``GridService`` + ``GridPanel``, on the offscreen Qt platform.

Parts (contract 8.8, the targets of 8.4):

* ``generate``: writes SR1's two files of 400,000 links (``links_old.h5``, old-style, about
  49 MB; ``links_dense.h5``, dense, about 13 MB) in child processes, records their size and time
  and deletes them; only with at least 2 GiB free besides their size (13 L-4). The ``search``
  part writes them again and deletes them when it ends.
* ``search``: whole-file searches through ``SearchService`` and the real worker: the walk
  throughput of both 400,000-link files and of the ci fixtures (a query matching nothing), the
  B1 query (``*999``: 1 name in 1,000, a ``SearchPart`` after every step) with the sum of the
  restart skips against the walk time, ``c00`` on wide_group.h5 (the 10,000 cap), attribute
  matching (names, names and values) on the ci fixtures, the first part of ``zoo.h5`` "a", a
  cancel at 10 points answered by the worker (the plan, then after parts 1 to 9; for a search
  too short to send nine parts, 9 % to 81 % of its fastest walk after it was sent), and a tree
  ``PAGE`` sent during a search at the same points. The worker's steps are timed by a start hook
  (``TINYH5_CHILD_HOOK`` = :data:`STEP_PROBE`) that wraps ``search_scan.search_step`` in the
  child and logs each step's wall time, the restart skip the walk measured and the links walked.
* ``palette``: masks of 4,096 of PL1's names, one arena prefilter over 200,000 masks (50,000
  nodes, by name and by path), then the real ``CommandPalette`` over a ``FlatTreeModel`` that the
  real browse service and worker load with 202,004 names (two old-style groups of 100,000 and
  2,000 names of 1,000 characters): masks complete after the first open, the first results and
  the complete ranking after keystrokes with the masks built and not built, 1,000-character
  names and path queries, every turn of palette work.
* ``settings``: ``SettingsDialog`` + ``SettingsApplier`` on a live 2 GiB ``MemoryBudget``: the
  I/O thread's block cache filled to its limit with touched 1 MiB blocks, then Return on 256 MB
  (``MemoryBudget.set_total`` and the whole commit, the worker's PING and the gauge following);
  cache-folder moves between empty folders (Return to "Moved."); Clear Cache… with three
  committed files (the confirmation's button to "Cleared …").
* ``tables``: the plan of every pandas key of pandas_store.h5 on a fresh ``Slicer`` and file
  handle (``Slicer.table_plan``), the first tiles of ``/fixed`` and ``/table`` in a ``GridPanel``
  on the real ``GridService``, and the read throughput of three tables against their raw source
  datasets (``Slicer.read`` without the block cache).
* ``soak`` (not a default part; ``--soak-minutes``, 10): whole-file searches of the ci
  fixtures ("a", attribute matching every other cycle) and a ``READ_CELL`` of row 0 of every
  pandas key (a table plan in the worker's own Slicer) through one real worker, the files closed
  in the worker after every cycle, its RSS sampled every 10 s from the end of one warm-up cycle;
  the least-squares slope in MB per minute (contract 3.10: above 1 MB per minute reopens
  11.3 #1).

Each number is the median of ``--runs`` runs (7), the range in brackets, unless a row says
otherwise; the cancel and page rows take at least 5 samples (8.4's "median of 5"). The swap in
use and the load average are read before and after every part; a part is flagged noisy when
swap moved by more than 100 MB or the 1-minute load exceeded 4. The report section between this
script's two marker comments is rewritten; without the markers it goes after Milestone 5a's end
marker and *Milestone 5a notes*; everything else in the file, including the hand-written
*Milestone 5b notes* after the end marker, is kept. This script imports only marker-free
helpers from ``measure_m2.py``, ``measure_m3.py`` and ``measure_m4.py``, the name generator of
``tests/services/palette_names.py``, and nothing of ``tinyh5.app`` or ``tinyh5.ui.main_window``.
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import gc
import json
import logging
import math
import os
import shutil
import statistics
import sys
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, cast

from measure_m2 import (
    ErrorLog,
    Machine,
    Ui,
    fmt_mb,
    fmt_ms,
    fmt_range,
    generate,
    load_text,
    machine_lines,
    rss_peak,
    swap_used_mb,
)
from measure_m3 import PartData, cell, run_child
from measure_m4 import dog_summary, finite, frozen_gc, ms_ns

REPO_ROOT: Final = Path(__file__).resolve().parents[1]
DEFAULT_DOC: Final = REPO_ROOT / "docs" / "PERFORMANCE.md"
BEGIN_MARK: Final = (
    "<!-- measure_m5b.py: begin (generated; edits between the markers are overwritten) -->"
)
END_MARK: Final = "<!-- measure_m5b.py: end -->"
#: Where the block goes when its markers are missing: after Milestone 5a's end marker and notes.
M5A_END_MARK: Final = "<!-- measure_m5a.py: end -->"
M5A_NOTES_HEADING: Final = "## Milestone 5a notes"
NOTES_HEADING: Final = "## Milestone 5b notes"
TITLE: Final = "# TinyH5 performance (Milestone 5b: search, palette, settings, adapters)"
PARTS: Final = ("generate", "search", "palette", "settings", "tables", "soak")
#: Parts that run only when named in ``--only`` (8.8: the soak is not a default part).
OPTIONAL_PARTS: Final = frozenset({"soak"})
#: Parts whose own process starts no Qt.
NO_QT_PARTS: Final = frozenset({"generate"})
PART_TIMEOUT_S: Final = 3_600
WAIT_S: Final = 60.0
SEARCH_WAIT_S: Final = 300.0
MiB: Final = 2**20
GiB: Final = 2**30
#: The scenarios' rig budget (8.3, 8.4).
BUDGET_MIB: Final = 512
#: The palette's budget: gate 2 (e)'s 1 GiB, so the tree's names (about 20 MB) stay inside
#: ``decoded_strings``' share and no node stops for memory.
PALETTE_BUDGET_MIB: Final = 1_024
#: 8.4's budget change: 2 GiB → 256 MiB with a full block cache.
SETTINGS_TOTAL_HI: Final = 2 * GiB
SETTINGS_TOTAL_LO: Final = 256 * MiB
WINDOW: Final = (1200, 800)
SHOW_SIZE: Final = (800, 760)
#: Watchdog of the measuring windows: 5 ms ticks, stalls from 40 ms (as Milestones 4 and 5a).
WATCHDOG_MS: Final = 5
STALL_MS: Final = 40.0
#: 8.4's "median of 5": the cancel and page rows take at least this many samples.
MIN_TIMED: Final = 5

# ---------------------------------------------------------------------------------- search
LINKS: Final = 400_000
#: Every link of SR1's file: ``/_pool`` (64), ``/wide`` (400,000), ``/deep`` (200 + ``back``),
#: and the root's three.
LINK_FILE_LINKS: Final = 400_268
#: 13 L-4: the 400,000-link files are written only with this much free besides their size.
FREE_MIN: Final = 2 * GiB
#: A query no link name of any file here contains (the walk's own cost).
QUERY_NONE: Final = "qqzzxxjj"
#: B1 (8.4, rule 67): a glob matching ``c{i:07d}`` for i ≡ 999 (mod 1,000): 400 names.
QUERY_B1: Final = "*999"
B1_HITS: Final = LINKS // 1000
#: F1's query on wide_group.h5: stops at 10,000 results.
QUERY_CAP: Final = "c00"
#: 8.4's zoo.h5 query (and the robustness walk's, 8.5).
QUERY_A: Final = "a"
#: The ci fixtures searched: (key, file name).
CI_SEARCH: Final = (
    ("zoo", "zoo.h5"),
    ("wide_group", "wide_group.h5"),
    ("pandas_store", "pandas_store.h5"),
)
#: Attribute matching: (key, attribute names, attribute values).
ATTR_MODES: Final = (
    ("names", False, False),
    ("attr_names", True, False),
    ("attr_values", True, True),
)
ATTR_LABELS: Final = {
    "names": "names",
    "attr_names": "names and attribute names",
    "attr_values": "names, attribute names and text values",
}
#: Cancel points: the plan, then after the first to ninth part (8.8: 10 points).
CANCEL_POINTS: Final = 10
#: The worker start hook of the search part and the file its steps go to.
STEP_PROBE: Final = "measure_m5b:install_step_probe"
STEP_LOG_ENV: Final = "TINYH5_M5B_STEP_LOG"
#: Search ids of the searches submitted to the worker directly (``SearchService`` counts from 1).
DIRECT_ID_BASE: Final = 1_000_000
#: When a cancel or a page is sent: ("plan", 0), ("part", k) or ("delay", ms).
type Trigger = tuple[str, float]
#: Characters of a part's ``current`` kept in the report.
CURRENT_CHARS: Final = 60

# ---------------------------------------------------------------------------------- palette
PALETTE_GROUP: Final = 100_000
PALETTE_LONG: Final = 2_000
#: Loaded rows once the palette's file is loaded: the root's 4 links and the three groups'.
PALETTE_LOADED: Final = 4 + 2 * PALETTE_GROUP + PALETTE_LONG
MASK_BATCH: Final = 4_096
MASK_BATCHES: Final = 12
#: PL2's 50,000-node arena: 200,000 names in nodes of 4.
ARENA_NAMES: Final = 200_000
ARENA_PER_NODE: Final = 4
PREFILTER_REPEATS: Final = 7
#: Keystrokes with the masks built (gate 2 (e)'s), then 1,000-character names and path queries.
KEYS_BUILT: Final = ("temp", "c00012")
LONG_QUERIES: Final = ("long", "/long/long", "/g")

# ---------------------------------------------------------------------------------- settings
#: One cached block: 1 MiB of float64, touched (``np.ones``), as [ST1] filled the cache.
FILL_BLOCK_BYTES: Final = MiB
CLEAR_FILES: Final = 3

# ---------------------------------------------------------------------------------- tables
#: pandas_store.h5's pandas groups (the fixture manifest's ``pandas_groups``; read from it when
#: present).
PANDAS_KEYS: Final = (
    "/fixed",
    "/multi",
    "/series",
    "/table",
    "/variants/blocks_table",
    "/variants/cat_table",
    "/variants/cat_table/meta/cat/meta",
    "/variants/empty_fixed",
    "/variants/multicol_fixed",
    "/variants/multirow_fixed",
    "/variants/series_table",
    "/variants/strindex_fixed",
    "/variants/tz_fixed",
)
TILE_KEYS: Final = ("/fixed", "/table")
READ_KEYS: Final = ("/fixed", "/table", "/variants/blocks_table")
READ_REPEATS: Final = 20

# ---------------------------------------------------------------------------------- soak
SOAK_MINUTES: Final = 10.0
SOAK_SAMPLE_S: Final = 10

# ---------------------------------------------------------------------------------- limits
#: Strict local limits of 8.4 (ms, links/s, fractions, MB/min).
WIDE_COMPLETE_MS: Final = 1_000.0
ZOO_COMPLETE_MS: Final = 500.0
ZOO_ATTRS_COMPLETE_MS: Final = 1_000.0
FIRST_PART_MS: Final = 300.0
CANCEL_MS: Final = 200.0
OLD_WALK_LINKS_S: Final = 200_000.0
B1_LINKS_S: Final = 150_000.0
B1_SKIP_FRACTION: Final = 0.5
DENSE_WALK_LINKS_S: Final = 30_000.0
PAGE_MS: Final = 50.0
MASKS_MS: Final = 8.0
PREFILTER_MS: Final = 2.0
PREFILTER_PATH_MS: Final = 3.0
TURN_MAX_MS: Final = 16.0
TURN_MEDIAN_MS: Final = 10.0
FIRST_RESULTS_MS: Final = 50.0
T_COMPLETE_MS: Final = 250.0
MASKS_COMPLETE_MS: Final = 500.0
UNBUILT_COMPLETE_MS: Final = 750.0
SET_TOTAL_MS: Final = 50.0
MOVE_MS: Final = 500.0
WORKER_FOLLOW_MS: Final = 1_000.0
GAUGE_FOLLOW_MS: Final = 1_200.0
PLAN_MS: Final = 20.0
FIRST_TILES_MS: Final = 300.0
SOAK_SLOPE_MB_MIN: Final = 1.0
GAP_LIMIT_MS: Final = 100.0
P99C_LIMIT_MS: Final = 50.0

# ============================================================================== generated files
#: SR1's builder ([SR1], ``$P5B/sr1_walk.py``; gate 1 (a)'s copy): 64 pooled int32 scalars,
#: ``/wide`` with ``n`` hard links to them in creation order, ``/deep`` a 200-level chain whose
#: last group links back to ``/deep`` (a cycle).
MAKE_LINKS: Final = """
import sys
import h5py
import numpy as np

out, libver, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
with h5py.File(out, "w", rdcc_nbytes=0, libver=libver) as f:
    fid = f.id
    mdc = fid.get_mdc_config()
    mdc.set_initial_size = True
    mdc.initial_size = 64 * 2**20
    mdc.max_size = 128 * 2**20
    mdc.min_size = 32 * 2**20
    fid.set_mdc_config(mdc)
    pool = f.create_group("_pool")
    for k in range(64):
        pool.create_dataset(f"d{k:02d}", data=np.int32(k))
    if libver == "earliest":
        wide = f.create_group("wide")
    else:
        wide = f.create_group("wide", track_order=False)
    gid = wide.id
    for i in range(n):
        gid.links.create_hard(f"c{i:07d}".encode(), f.id, f"/_pool/d{i % 64:02d}".encode())
    cur = f.create_group("deep")
    for d in range(200):
        cur = cur.create_group(f"l{d}")
    cur["back"] = f["/deep"]
"""

#: The palette's file (gate 2 (e)'s, F2's of 8.3): PL1's names in two old-style groups of
#: ``per_group`` hard links to ``/d``, and ``long_count`` names of 1,000 characters.
MAKE_NAMES: Final = """
import sys
import h5py
import numpy as np

out, repo, per_group, long_count = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
sys.path.insert(0, repo)
from tests.services.palette_names import realistic_names

seen = set()
unique = []
for i, name in enumerate(realistic_names(2 * per_group)):
    n = name if name not in seen else f"{name}_{i}"
    seen.add(n)
    unique.append(n)
unit = "long-name-" * 100
long = [unit[:996] + f"{i:04d}" for i in range(long_count)]
with h5py.File(out, "w") as f:
    f.create_dataset("d", data=np.zeros(1, np.int8))
    for gname, chunk in (("g1", unique[:per_group]), ("g2", unique[per_group:]), ("long", long)):
        gid = f.create_group(gname).id
        for name in chunk:
            gid.links.create_hard(name.encode("utf-8"), f.id, b"/d")
"""


@dataclass(frozen=True)
class FileSpec:
    """One measurement file: its generator and arguments and its expected size (for the
    free-space check)."""

    filename: str
    script: str
    args: tuple[object, ...]
    expect_bytes: int
    description: str
    contract: str


FILES: Final[dict[str, FileSpec]] = {
    "old_style": FileSpec(
        "links_old.h5",
        MAKE_LINKS,
        ("earliest", LINKS),
        52_000_000,
        "SR1's old-style file: `/wide` holds 400,000 hard links `c0000000`… to 64 pooled "
        "scalars (a symbol-table group, `libver` earliest), plus `/_pool` and `/deep` (a "
        "200-level chain whose last group links back to `/deep`): 400,268 links, 204 groups",
        "≈ 48.7 MB [SR1]",
    ),
    "dense": FileSpec(
        "links_dense.h5",
        MAKE_LINKS,
        ("latest", LINKS),
        16_000_000,
        "the same links with `libver` latest (`/wide` a dense new-style group)",
        "≈ 13.1 MB [SR1]",
    ),
    "names": FileSpec(
        "names_200k.h5",
        MAKE_NAMES,
        (str(REPO_ROOT), PALETTE_GROUP, PALETTE_LONG),
        40_000_000,
        "the palette's loaded names: `/g1` and `/g2` with 100,000 hard links each, named by "
        "PL1's generator (old-style groups), `/long` with 2,000 names of 1,000 characters, `/d`",
        "F2's file of 8.3 (W4-A: ≤ 32 MB)",
    ),
}
#: The files the ``generate`` part writes (8.8).
GENERATED: Final = ("old_style", "dense")


# ============================================================================== records
@dataclass
class Context:
    fixtures: Path
    runs: int
    work: Path
    result: PartData
    soak_minutes: float = SOAK_MINUTES


def _wait_io(ui: Ui, io: Any) -> None:
    ui.wait(lambda: io.pending_count() == 0 and io.busy() is None, WAIT_S, what="the I/O idle")


class Services:
    """The services a harness needs, built as ``app.build_services`` builds them (the stat
    probe, a thread-mode ``IoService`` whose context owns the plot cache in this session's
    folder, the worker client, the task registry and the browse service), without importing
    ``tinyh5.app``. Services built on them go to :attr:`extra` and are shut down first, the
    newest first. UI thread."""

    counter = 0

    def __init__(self, work: Path, budget_bytes: int, *, router_hold_ms: float | None = None):
        from tinyh5.core.budget import MemoryBudget
        from tinyh5.services.browse import BrowseService
        from tinyh5.services.io_context import IoContext
        from tinyh5.services.io_service import IoService
        from tinyh5.services.page_cost import PageRouter
        from tinyh5.services.plot_cache import CACHE_SUBDIR
        from tinyh5.services.settings import Settings
        from tinyh5.services.statprobe import StatProbe
        from tinyh5.services.tasks import TaskRegistry
        from tinyh5.services.worker_client import WorkerClient

        Services.counter += 1
        self.folder = work / f"session{Services.counter}"
        self.folder.mkdir(parents=True, exist_ok=True)
        self.settings: Any = Settings(self.folder / "settings.ini")
        self.budget: Any = MemoryBudget(int(budget_bytes))
        self.cache_dir = self.folder / "cache"
        self.cache_root = self.cache_dir / CACHE_SUBDIR
        stat = StatProbe()
        budget, root, cap = self.budget, self.cache_root, int(self.settings.cache_cap_bytes())

        def context() -> Any:
            ctx = IoContext(budget, stat_probe=stat, cache_root=root)
            ctx.set_plot_cache_cap(cap)
            return ctx

        self.stat: Any = stat
        self.io: Any = IoService(context, mode="thread")
        self.worker: Any = WorkerClient(self.budget)
        self.tasks: Any = TaskRegistry()
        self.router: Any = (
            None if router_hold_ms is None else PageRouter(max_hold_ms=router_hold_ms)
        )
        self.browse: Any = BrowseService(
            self.io, self.worker, self.tasks, self.budget, stat, self.router
        )
        self.files: dict[str, int] = {}
        self.extra: list[Any] = []
        self._closed = False

    def start(self, ui: Ui) -> None:
        self.worker.start()
        worker = self.worker
        ui.wait(lambda: worker.state == "ready" and worker.pid is not None, what="worker ready")

    def open(self, ui: Ui, path: Path) -> int:
        key = str(path)
        if key not in self.files:
            browse = self.browse
            fid = int(browse.open_file(key))
            ui.wait(lambda: browse.file_info(fid) is not None, what=f"{path.name} open")
            self.files[key] = fid
        return self.files[key]

    def opened(self, fid: int) -> Any:
        info = self.browse.file_info(fid)
        if info is None:
            raise RuntimeError(f"file {fid} is not open")
        return info

    def worker_rss(self) -> int | None:
        pid = self.worker.pid
        if not pid:
            return None
        try:
            import psutil

            return int(psutil.Process(int(pid)).memory_info().rss)
        except Exception:
            return None

    def ping(self, ui: Ui) -> dict[str, Any]:
        """The worker's PING answer (its pid, Qt modules, start hook, budget total)."""
        from tinyh5.services.worker_protocol import WOp

        got: list[Any] = []
        self.worker.submit(WOp.PING, file_path="", file_key=(0, 0, 0, 0), on_reply=got.append)
        ui.wait(lambda: bool(got), what="the worker's PING")
        reply = got[-1]
        if not reply.ok or not isinstance(reply.value, dict):
            raise RuntimeError(f"PING failed: {reply.error!r}")
        return dict(reply.value)

    def close(self, timeout: float = 2.0) -> bool:
        """Shut down the extra services (newest first), the browse service (and the I/O
        thread), the worker and the stat probe."""
        if self._closed:
            return True
        self._closed = True
        for service in reversed(self.extra):
            with contextlib.suppress(Exception):
                service.shutdown()
        clean = bool(self.browse.shutdown(timeout))
        self.worker.close(timeout)
        self.stat.close()
        for qobject in (*self.extra, self.browse, self.worker, self.tasks):
            qobject.deleteLater()  # no Qt parent: deleted here
        return clean


def _host(ui: Ui, size: tuple[int, int]) -> Any:
    """A top-level widget with a vertical layout, shown and resized to ``size``."""
    from PySide6.QtWidgets import QVBoxLayout, QWidget

    host = QWidget()
    layout = QVBoxLayout(host)
    layout.setContentsMargins(0, 0, 0, 0)
    host.resize(*SHOW_SIZE)
    host.show()

    def exposed() -> bool:
        handle: Any = cast("Any", host.windowHandle())
        return handle is not None and bool(handle.isExposed())

    ui.wait(exposed, what="harness window exposed")
    host.resize(*size)
    ui.wait(lambda: host.width() == size[0], what="harness window resized")
    return host


def watchdog(io: Any) -> Any:
    from tinyh5.ui.watchdog import EventLoopWatchdog

    return EventLoopWatchdog(interval_ms=WATCHDOG_MS, stall_ms=STALL_MS, io=io)


def _clip(text: str, n: int = CURRENT_CHARS) -> str:
    return text if len(text) <= n else "…" + text[-(n - 1) :]


def in_flight(worker: Any, rid: int) -> bool:
    """The client sent request ``rid`` to the child (its writer thread took it): a cancel then
    reaches the child instead of being answered by the client."""
    shared = getattr(worker, "_shared", None)
    if shared is None:
        return True
    with shared.lock:
        return rid in shared.sent


# ============================================================================== the step probe
def install_step_probe() -> None:
    """The search part's worker start hook (``TINYH5_CHILD_HOOK`` = :data:`STEP_PROBE`, run in
    the spawned worker by ``worker_main.run_child_hook``): every ``search_step`` of the worker's
    ``SEARCH`` jobs is timed with the restart skip its walk measured
    (``WalkState.last_skip_ms``) and the links walked so far, and each search's steps go as one
    JSON line to the file named by ``TINYH5_M5B_STEP_LOG`` when the search closes. The job calls
    the same functions (``worker_main`` calls them through the ``search_scan`` module); the
    probe adds two clock reads and a list append per step."""
    path = os.environ.get(STEP_LOG_ENV)
    if path:
        _install_step_probe(Path(path))


def _install_step_probe(log_path: Path) -> Callable[[], None]:
    """Wrap ``search_scan.search_step`` and ``search_scan.close_search`` (above); returns the
    undo."""
    from tinyh5.services import search_scan

    real_step = search_scan.search_step
    real_close = search_scan.close_search
    steps: dict[int, tuple[int, list[list[float]]]] = {}

    def search_step(state: Any, handle: Any, **kwargs: Any) -> bool:
        t0 = time.perf_counter()
        try:
            return real_step(state, handle, **kwargs)
        finally:
            ms = (time.perf_counter() - t0) * 1e3
            walk = state.walk
            entry = steps.setdefault(id(state), (int(state.spec.search_id), []))
            entry[1].append([round(ms, 3), round(float(walk.last_skip_ms), 3), int(walk.links)])

    def close_search(state: Any) -> None:
        try:
            real_close(state)
        finally:
            entry = steps.pop(id(state), None)
            if entry is not None:
                line = json.dumps({"search_id": entry[0], "steps": entry[1]})
                with contextlib.suppress(OSError), log_path.open("a", encoding="utf-8") as out:
                    out.write(line + "\n")

    search_scan.search_step = search_step
    search_scan.close_search = close_search

    def undo() -> None:
        search_scan.search_step = real_step
        search_scan.close_search = real_close

    return undo


def read_step_log(path: Path | None) -> dict[int, list[list[float]]]:
    """Every search's steps ``[[ms, skip ms, links], ...]`` the probe logged, by search id."""
    if path is None or not path.exists():
        return {}
    out: dict[int, list[list[float]]] = {}
    for line in path.read_text("utf-8").splitlines():
        with contextlib.suppress(ValueError, KeyError, TypeError):
            record = json.loads(line)
            out[int(record["search_id"])] = [[float(x) for x in s] for s in record["steps"]]
    return out


def step_summary(steps: Sequence[Sequence[float]]) -> dict[str, float]:
    """The worker's steps of one search: their count, the walk time (every step's wall time,
    restart skips included), the skips' sum and the largest step and skip."""
    if not steps:
        return {}
    times = [float(s[0]) for s in steps]
    skips = [float(s[1]) for s in steps]
    return {
        "steps": len(steps),
        "walk_ms": round(sum(times), 3),
        "skip_ms": round(sum(skips), 3),
        "max_skip_ms": round(max(skips), 3),
        "max_step_ms": round(max(times), 3),
        "median_step_ms": round(statistics.median(times), 3),
    }


def skip_fractions(run: dict[str, Any]) -> tuple[float, float] | None:
    """(Σ skips / walk time, Σ skips / walked time without the skips) of a search run: the
    first is 8.4's B1 bound (the wave-1 lead decision: skips included in the denominator), the
    second the stricter reading, reported beside it."""
    walk, skip = run.get("walk_ms"), run.get("skip_ms")
    if not walk or skip is None:
        return None
    walked = float(walk) - float(skip)
    return float(skip) / float(walk), (float(skip) / walked if walked > 0 else math.inf)


def rss_slope_mb_min(samples: Sequence[Sequence[float]]) -> float | None:
    """The least-squares slope of the RSS samples ``[[t s, rss bytes], ...]`` in MB (10^6 B)
    per minute; ``None`` with fewer than two samples at distinct times."""
    if len(samples) < 2:
        return None
    xs = [float(t) / 60.0 for t, _ in samples]
    ys = [float(rss) / 1e6 for _, rss in samples]
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 0.0:
        return None
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True)) / sxx


# ============================================================================== search harness
@dataclass
class SearchRecord:
    """One search through ``SearchService``: its signals with their times (ns)."""

    t0: int
    search_id: int = 0
    parts: list[tuple[int, Any]] = field(default_factory=list)
    done: tuple[int, Any] | None = None
    failed: tuple[int, Any] | None = None


class SearchSession:
    """``SearchService`` on the real services and worker; with ``step_log`` the worker runs
    :func:`install_step_probe` (its start hook) and logs every search step there."""

    def __init__(
        self, ui: Ui, work: Path, *, budget_mib: int = BUDGET_MIB, step_log: Path | None = None
    ) -> None:
        from tinyh5.services.search_service import SearchService
        from tinyh5.services.worker_main import CHILD_HOOK_ENV

        self.ui = ui
        self.step_log = step_log
        if step_log is not None:  # the child inherits the environment when it is spawned
            step_log.unlink(missing_ok=True)
            os.environ[STEP_LOG_ENV] = str(step_log)
            os.environ[CHILD_HOOK_ENV] = STEP_PROBE
        self.base = Services(work, budget_mib * MiB)
        b = self.base
        self.search: Any = SearchService(b.worker, b.browse, b.tasks)
        b.extra.append(self.search)
        self.record: SearchRecord | None = None
        self.search.partReady.connect(self._on_part)
        self.search.finished.connect(self._on_done)
        self.search.failed.connect(self._on_failed)
        self._direct = DIRECT_ID_BASE
        self._timers: list[Any] = []
        b.start(ui)

    # ------------------------------------------------------------------------ recorders
    def _mine(self, value: Any) -> SearchRecord | None:
        rec = self.record
        if rec is None or int(getattr(value, "search_id", -1)) != rec.search_id:
            return None
        return rec

    def _on_part(self, part: Any) -> None:
        rec = self._mine(part)
        if rec is not None:
            rec.parts.append((time.perf_counter_ns(), part))

    def _on_done(self, done: Any) -> None:
        rec = self._mine(done)
        if rec is not None:
            rec.done = (time.perf_counter_ns(), done)

    def _on_failed(self, failed: Any) -> None:
        rec = self._mine(failed)
        if rec is not None:
            rec.failed = (time.perf_counter_ns(), failed)

    # ------------------------------------------------------------------------ searches
    def run(
        self,
        fid: int,
        text: str,
        *,
        attr_names: bool = False,
        attr_values: bool = False,
        timeout_s: float = SEARCH_WAIT_S,
    ) -> dict[str, Any]:
        """One whole-file search through ``SearchService``, from ``start`` to ``finished``
        (or ``failed``), with the worker's steps when the probe logs them."""
        from tinyh5.services.search_types import SearchQuery

        query = SearchQuery.parse(text, attr_names=attr_names, attr_values=attr_values)
        rec = SearchRecord(time.perf_counter_ns())
        self.record = rec
        rec.search_id = -1  # until start() returns: a signal inside it is not this search's
        search_id = int(self.search.start(fid, query))
        rec.search_id = search_id
        self.ui.wait(
            lambda: rec.done is not None or rec.failed is not None,
            timeout_s,
            what=f"the search for {text!r}",
        )
        out: dict[str, Any] = {
            "query": text,
            "attr_names": attr_names,
            "attr_values": attr_values,
            "parts": len(rec.parts),
        }
        ends = [pair[0] for pair in (rec.done, rec.failed) if pair is not None]
        firsts = [t for t, _ in rec.parts[:1]] + ends
        out["first_ms"] = round(ms_ns(min(firsts), rec.t0), 3) if firsts else None
        if rec.failed is not None or rec.done is None:
            t, failed = rec.failed if rec.failed is not None else (rec.t0, None)
            kind = str(failed.error.kind) if failed is not None else "?"
            out.update(outcome="failed", error=kind, ui_ms=round(ms_ns(t, rec.t0), 3))
            return out
        t, done = rec.done
        ui_ms = ms_ns(t, rec.t0)
        hits = sum(len(p.hits) for _, p in rec.parts) + len(done.hits)
        out.update(
            outcome="done",
            links=int(done.links),
            groups=int(done.groups),
            objects=int(done.objects),
            errors=int(done.errors),
            hits=hits,
            stopped=done.stopped,
            ui_ms=round(ui_ms, 3),
            worker_ms=round(float(done.elapsed_ms), 3),
            links_s=round(done.links / (ui_ms / 1e3), 1) if ui_ms > 0 else None,
        )
        steps = read_step_log(self.step_log).get(search_id)
        if steps:
            out.update(step_summary(steps))
        return out

    def submit_direct(
        self,
        fid: int,
        text: str,
        on_progress: Callable[[Any], None],
        on_reply: Callable[[Any], None],
    ) -> int:
        """``WOp.SEARCH`` (METADATA) sent to the worker client as ``SearchService`` sends it,
        but with this harness' callbacks (so a cancel can keep the worker's reply)."""
        from tinyh5.services.requests import Priority
        from tinyh5.services.search_types import SearchSpec
        from tinyh5.services.worker_protocol import WOp

        opened = self.base.opened(fid)
        self._direct += 1
        spec = SearchSpec(self._direct, text, False, False)
        rid = self.base.worker.submit(
            WOp.SEARCH,
            file_path=opened.path,
            file_key=opened.file_key,
            swmr=bool(opened.is_swmr),
            spec=spec,
            priority=Priority.METADATA,
            on_reply=on_reply,
            on_progress=on_progress,
        )
        return int(rid)

    def _arm(
        self, rid: int, trigger: Trigger, fire: Callable[[], None], state: dict[str, Any]
    ) -> None:
        """Arm ``fire`` for a ``("plan", 0)`` or ``("delay", ms)`` trigger once the client sent
        request ``rid`` (a ``("part", k)`` trigger fires from the part callback); it fires only
        while the search has not answered."""
        from PySide6.QtCore import Qt, QTimer

        kind, value = trigger
        if kind == "part":
            return
        worker = self.base.worker
        self.ui.wait(
            lambda: in_flight(worker, rid) or state["reply"] is not None,
            WAIT_S,
            what="the search sent",
        )

        def maybe() -> None:
            if state["reply"] is None and not state["fired"]:
                fire()

        if kind == "plan":
            maybe()
            return
        timer = QTimer()
        timer.setSingleShot(True)
        timer.setTimerType(Qt.TimerType.PreciseTimer)
        timer.timeout.connect(maybe)
        timer.start(max(0, round(value)))
        self._timers.append(timer)

    def _drop_timers(self) -> None:
        for timer in self._timers:
            timer.stop()
            timer.deleteLater()
        self._timers.clear()

    def cancel_run(self, fid: int, trigger: Trigger) -> dict[str, Any]:
        """A search of ``fid`` for :data:`QUERY_NONE` cancelled (``keep_reply``) at
        ``trigger``: ``("plan", 0)`` as soon as the client sent it, ``("part", k)`` when its
        k-th part reaches the UI thread (the worker is then resuming its next step, so the
        cancel lands in the restart skip), ``("delay", ms)`` that long after it was sent
        (inside a step of a search too short to send parts). The ms from the cancel to the
        worker's ``Cancelled`` reply on the UI thread."""
        worker = self.base.worker
        state: dict[str, Any] = {"parts": 0, "t_cancel": None, "reply": None, "t_reply": None}
        state.update(current="", fired=False)
        box: list[int] = []

        def cancel_now() -> None:
            state["fired"] = True
            state["t_cancel"] = time.perf_counter_ns()
            worker.cancel(box[0], keep_reply=True)

        def on_progress(progress: Any) -> None:
            state["parts"] += 1
            state["current"] = str(getattr(progress.value, "current", ""))
            kind, value = trigger
            if kind == "part" and not state["fired"] and box and state["parts"] >= value:
                cancel_now()

        def on_reply(reply: Any) -> None:
            state["reply"] = reply
            state["t_reply"] = time.perf_counter_ns()

        box.append(self.submit_direct(fid, QUERY_NONE, on_progress, on_reply))
        try:
            self._arm(box[0], trigger, cancel_now, state)
            self.ui.wait(
                lambda: state["reply"] is not None, SEARCH_WAIT_S, what="the search's reply"
            )
        finally:
            self._drop_timers()
        reply = state["reply"]
        if state["t_cancel"] is None or reply.ok:
            return {"outcome": "finished first", "parts": state["parts"]}
        kind = str(reply.error.kind) if reply.error is not None else "?"
        return {
            "outcome": "cancelled" if kind == "Cancelled" else kind,
            "ms": round(ms_ns(state["t_reply"], state["t_cancel"]), 3),
            "parts": state["parts"],
            "current": _clip(state["current"]),
        }

    def page_run(self, fid: int, trigger: Trigger, group: str) -> dict[str, Any]:
        """A search of ``fid`` for :data:`QUERY_NONE`; at ``trigger`` (see :meth:`cancel_run`)
        a tree ``PAGE`` (VISIBLE, the worker's page size) of ``group`` is sent: the ms from that
        send to its reply. No page is sent once the search has answered."""
        from tinyh5.services.requests import Priority
        from tinyh5.services.worker_protocol import WOp

        worker = self.base.worker
        opened = self.base.opened(fid)
        state: dict[str, Any] = {"parts": 0, "t0": None, "t1": None, "page": None}
        state.update(reply=None, t_search=None, current="", fired=False)

        def on_page(reply: Any) -> None:
            state["page"] = reply
            state["t1"] = time.perf_counter_ns()

        def send_page() -> None:
            state["fired"] = True
            state["t0"] = time.perf_counter_ns()
            worker.submit(
                WOp.PAGE,
                file_path=opened.path,
                file_key=opened.file_key,
                swmr=bool(opened.is_swmr),
                group=group,
                start=0,
                count=0,
                priority=Priority.VISIBLE,
                on_reply=on_page,
            )

        def on_progress(progress: Any) -> None:
            state["parts"] += 1
            state["current"] = str(getattr(progress.value, "current", ""))
            kind, value = trigger
            if kind == "part" and not state["fired"] and state["parts"] >= value:
                send_page()

        def on_reply(reply: Any) -> None:
            state["reply"] = reply
            state["t_search"] = time.perf_counter_ns()

        rid = self.submit_direct(fid, QUERY_NONE, on_progress, on_reply)
        try:
            self._arm(rid, trigger, send_page, state)
            self.ui.wait(
                lambda: state["reply"] is not None and (state["t0"] is None or state["page"]),
                SEARCH_WAIT_S,
                what="the search and the page",
            )
        finally:
            self._drop_timers()
        label = _trigger_label(trigger)
        if state["t0"] is None:
            return {"outcome": "search ended first", "at": label, "parts": state["parts"]}
        page = state["page"]
        names = len(page.value[0]) if page.ok and page.value else 0
        return {
            "outcome": "answered" if page.ok else f"failed: {page.error.kind}",
            "ms": round(ms_ns(state["t1"], state["t0"]), 3),
            "at": label,
            "current": _clip(state["current"]),
            "names": names,
            "search_after_page": bool(state["t_search"] > state["t1"]),
        }

    def close(self) -> bool:
        clean = self.base.close()
        self.ui.idle(50)
        return clean


def inprocess_walk(path: Path) -> dict[str, Any]:
    """``core.linkwalk`` over the whole file in one ``walk_step`` (no yield, links counted
    only), in this process: SR1's "in one call" figure."""
    from tinyh5.core import linkwalk
    from tinyh5.core.budget import MemoryBudget
    from tinyh5.core.filehandle import LocalH5File

    budget = MemoryBudget(BUDGET_MIB * MiB)
    handle = LocalH5File(path, budget)
    handle.open()
    with handle:
        state = linkwalk.start_walk(handle, "/")
        count = [0]

        def on_link(_event: Any) -> None:
            count[0] += 1

        with frozen_gc():
            t0 = time.perf_counter_ns()
            while linkwalk.walk_step(
                handle,
                state,
                on_link=on_link,
                on_attr=None,
                check=lambda: None,
                should_yield=lambda _walked, _skip: False,
            ):
                pass
            ms = ms_ns(time.perf_counter_ns(), t0)
    return {"links": int(state.links), "groups": int(state.groups), "events": count[0], "ms": ms}


def inprocess_b1(path: Path, mdc_max: int) -> dict[str, Any]:
    """B1 in this process: ``search_scan`` of :data:`QUERY_B1` on the old-style file, a
    ``search_partial`` after every step (the real worker's steps without other jobs), on a
    handle whose metadata cache is capped at ``mdc_max`` (the worker's
    ``WORKER_MDC_MAX`` or HDF5's default ``MDC_MAX_SIZE``)."""
    from tinyh5.core.budget import MemoryBudget
    from tinyh5.core.filehandle import WORKER_MDC_SLACK, LocalH5File
    from tinyh5.services import search_scan
    from tinyh5.services.search_types import SearchSpec

    budget = MemoryBudget(BUDGET_MIB * MiB)
    handle = LocalH5File(path, budget, metadata_cache_max=mdc_max, metadata_slack=WORKER_MDC_SLACK)
    handle.open()
    steps: list[list[float]] = []
    with handle:
        t0 = time.perf_counter_ns()
        state = search_scan.plan_search(handle, SearchSpec(1, QUERY_B1, False, False), budget)
        try:
            while True:
                ts = time.perf_counter_ns()
                more = search_scan.search_step(
                    state,
                    handle,
                    check=lambda: None,
                    better_waiting=lambda: False,
                    others_waiting=lambda: False,
                )
                walk = state.walk
                steps.append([ms_ns(time.perf_counter_ns(), ts), walk.last_skip_ms, walk.links])
                if not more:
                    break
                search_scan.search_partial(state)
            done = search_scan.search_result(state)
        finally:
            search_scan.close_search(state)
        ms = ms_ns(time.perf_counter_ns(), t0)
    out: dict[str, Any] = {"mdc_max": mdc_max, "links": int(done.links), "ms": round(ms, 3)}
    out["links_s"] = round(done.links / (ms / 1e3), 1)
    out.update(step_summary(steps))
    return out


def _triggers(parts: int, walk_ms: float) -> list[Trigger]:
    """The 10 cancel points of a file (8.8): the plan, then after parts 1-9 when a search of it
    sends at least 9 parts, else 9 %, 18 %, … 81 % of its fastest walk after it was sent (so
    every point lies inside the walk)."""
    if parts >= CANCEL_POINTS - 1:
        return [("plan", 0.0)] + [("part", float(k)) for k in range(1, CANCEL_POINTS)]
    return [("plan", 0.0)] + [
        ("delay", 0.9 * walk_ms * k / CANCEL_POINTS) for k in range(1, CANCEL_POINTS)
    ]


def _trigger_label(trigger: Trigger) -> str:
    kind, value = trigger
    if kind == "plan":
        return "plan"
    if kind == "part":
        return f"after part {value:.0f}"
    return f"{value:.0f} ms after sending"


def _search_cancels(
    ctx: Context, s: SearchSession, fid: int, parts: int, walk_ms: float
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    n = max(MIN_TIMED, ctx.runs)
    for trigger in _triggers(parts, walk_ms):
        runs: list[dict[str, Any]] = []
        attempts = 0
        while sum(1 for r in runs if r.get("ms") is not None) < n and attempts < 3 * n:
            attempts += 1
            runs.append(s.cancel_run(fid, trigger))
        out[_trigger_label(trigger)] = runs
    return out


def _search_pages(
    ctx: Context, s: SearchSession, fid: int, parts: int, walk_ms: float
) -> list[dict[str, Any]]:
    """Pages sent at each of the file's cancel points but the plan, in turn."""
    n = max(MIN_TIMED, ctx.runs)
    points = _triggers(parts, walk_ms)[1:]
    runs: list[dict[str, Any]] = []
    attempts = 0
    while sum(1 for r in runs if r.get("ms") is not None) < n and attempts < 3 * n:
        runs.append(s.page_run(fid, points[attempts % len(points)], "/wide"))
        attempts += 1
    return runs


def part_search(ctx: Context, ui: Ui) -> None:
    data = ctx.result.data
    made = {name: need_file(ctx, name) for name in GENERATED}
    step_log = ctx.work / "steps.jsonl"
    s = SearchSession(ui, ctx.work, step_log=step_log)
    try:
        b = s.base
        ping = b.ping(ui)
        pid = b.worker.pid
        ctx.result.facts["worker start hook"] = str(ping.get("child_hook"))
        paths: dict[str, Path] = {key: ctx.fixtures / name for key, name in CI_SEARCH}
        paths.update({key: path for key, path in made.items() if path is not None})
        fids = {key: b.open(ui, path) for key, path in paths.items()}
        # SR1's in-process figure: one walk_step over the whole file
        data["walk_inprocess"] = {
            key: [inprocess_walk(paths[key]) for _ in range(ctx.runs)]
            for key in GENERATED
            if key in paths
        }
        if "old_style" in paths:  # B1 in process at the worker's metadata cap and HDF5's
            from tinyh5.core.filehandle import MDC_MAX_SIZE, WORKER_MDC_MAX

            data["b1_inprocess"] = {
                label: [inprocess_b1(paths["old_style"], cap) for _ in range(ctx.runs)]
                for label, cap in (("worker", WORKER_MDC_MAX), ("default", MDC_MAX_SIZE))
            }
        for fid in fids.values():  # warm-up (not counted): the worker opens each file once
            s.run(fid, QUERY_NONE)
        dogs: list[list[Any]] = []
        throughput: dict[str, list[dict[str, Any]]] = {}
        for key, fid in fids.items():
            dog = watchdog(b.io)
            with frozen_gc():
                dog.start()
                throughput[key] = [s.run(fid, QUERY_NONE) for _ in range(ctx.runs)]
                dog.stop()
            dogs.append([f"search {key}", dog_summary(dog)])
        data["throughput"] = throughput
        if "old_style" in fids:
            dog = watchdog(b.io)
            dog.start()
            data["b1"] = [s.run(fids["old_style"], QUERY_B1) for _ in range(ctx.runs)]
            dog.stop()
            dogs.append(["search B1", dog_summary(dog)])
        data["cap"] = [s.run(fids["wide_group"], QUERY_CAP) for _ in range(ctx.runs)]
        attrs: dict[str, dict[str, list[dict[str, Any]]]] = {}
        for key, _name in CI_SEARCH:
            attrs[key] = {
                mode: [
                    s.run(fids[key], QUERY_A, attr_names=names, attr_values=values)
                    for _ in range(ctx.runs)
                ]
                for mode, names, values in ATTR_MODES
            }
        data["attrs"] = attrs
        data["watchdog"] = dogs

        def runs_of(key: str, field_: str) -> list[float]:
            return [float(r[field_]) for r in _done(throughput.get(key, [])) if field_ in r]

        cancels: dict[str, Any] = {}
        pages: dict[str, Any] = {}
        for key in ("old_style", "wide_group"):
            if key in fids:
                parts = int(statistics.median(runs_of(key, "parts") or [0.0]))
                walk = min(runs_of(key, "worker_ms") or [0.0])
                cancels[key] = _search_cancels(ctx, s, fids[key], parts, walk)
                pages[key] = _search_pages(ctx, s, fids[key], parts, walk)
        data["cancel"] = cancels
        data["page"] = pages
        after = b.ping(ui)
        ctx.result.facts["worker Qt modules"] = ", ".join(after.get("qt_modules", [])) or "none"
        ctx.result.facts["worker pid unchanged"] = "yes" if b.worker.pid == pid else "no"
        ctx.result.worker_rss = b.worker_rss()
    finally:
        s.close()
        for name in GENERATED:
            drop_file(ctx, name)


# ============================================================================== palette
def _palette_bench(ctx: Context) -> None:
    """Masks of 4,096 of PL1's names (``fuzzy.masks_of``) and one arena prefilter over
    200,000 masks in 50,000 nodes of 4 (PL2's arena), by name and by path, for PL1's queries;
    the garbage collector frozen around each timed call (M4 rule 44)."""
    from tests.services.palette_names import PL1_QUERIES, realistic_names, split_nodes
    from tinyh5.services.fuzzy import MaskArena, TurnClock, char_mask, masks_of

    data = ctx.result.data
    names = realistic_names(ARENA_NAMES)
    step = (len(names) - MASK_BATCH) // MASK_BATCHES
    masks: list[float] = []
    with frozen_gc():
        for _run in range(ctx.runs):
            for k in range(MASK_BATCHES):
                start = k * step
                t0 = time.perf_counter_ns()
                masks_of(names, start, start + MASK_BATCH)
                masks.append(round(ms_ns(time.perf_counter_ns(), t0), 4))
    data["masks_4096_ms"] = masks
    arena = MaskArena(lambda _total: True)
    never = TurnClock(3_600_000.0)
    nodes = split_nodes(names, ARENA_PER_NODE)  # kept alive: the keys hold their ids
    for i, chunk in enumerate(nodes):
        sid = arena.segment((i + 1, 0, id(chunk)), 1, f"/g{i % 50}/n{i}")
        arena.extend(sid, chunk, never)
    prefilter: dict[str, dict[str, list[float]]] = {"name": {}, "path": {}}
    with frozen_gc():
        for q in PL1_QUERIES:
            for mode, mask, by_path in (
                ("name", char_mask(q), False),
                ("path", char_mask("/" + q), True),
            ):
                times = prefilter[mode].setdefault(q, [])
                for _ in range(PREFILTER_REPEATS * ctx.runs):
                    t0 = time.perf_counter_ns()
                    arena.candidates(mask, by_path)
                    times.append(round(ms_ns(time.perf_counter_ns(), t0), 4))
    data["prefilter_ms"] = prefilter
    data["arena"] = {"names": int(arena.masked_names), "nodes": len(nodes)}
    arena.release()


class PaletteSession:
    """The real ``CommandPalette`` over a ``QMainWindow`` with the real ``ActionRegistry`` (its
    menu bar and window actions), a ``FlatTreeModel`` connected to the real browse service and
    worker (pages from the worker: ``PageRouter(max_hold_ms=0)``), and a fresh
    ``ObjectSource`` per measured palette (the window keeps one for its lifetime; a fresh one is
    a first open)."""

    def __init__(self, ui: Ui, work: Path) -> None:
        from PySide6.QtCore import Qt
        from PySide6.QtWidgets import QLineEdit, QMainWindow, QToolBar, QVBoxLayout, QWidget

        from tinyh5.ui.actions import ActionRegistry
        from tinyh5.ui.palette.sources import CommandSource
        from tinyh5.ui.tree.model import FlatTreeModel, connect_browse

        self.ui = ui
        self.base = Services(work, PALETTE_BUDGET_MIB * MiB, router_hold_ms=0.0)
        b = self.base
        self.tree: Any = FlatTreeModel(b.browse, b.budget, router=b.router)
        connect_browse(self.tree, b.browse)
        window = QMainWindow()
        self.window: Any = window
        toolbar = QToolBar("Main toolbar", window)
        toolbar.setObjectName("mainToolbar")
        window.addToolBar(Qt.ToolBarArea.TopToolBarArea, toolbar)
        central = QWidget(window)
        layout = QVBoxLayout(central)
        self.other: Any = QLineEdit(central)
        layout.addWidget(self.other)
        layout.addStretch(1)
        window.setCentralWidget(central)
        self.registry: Any = ActionRegistry(ui.icons, window)
        self.registry.build_menu_bar(window)
        window.addActions(self.registry.window_actions())
        self.commands: Any = CommandSource(self.registry, list)
        self.objects: Any = None
        self.palette: Any = None
        window.resize(*WINDOW)
        window.show()

        def exposed() -> bool:
            handle: Any = cast("Any", window.windowHandle())
            return handle is not None and bool(handle.isExposed())

        ui.wait(exposed, what="the palette's window exposed")
        window.activateWindow()
        # CJK and accented text drawn once before anything is timed (the known first-draw
        # font-fallback stall, 13 L-6; gate 2 (e) does the same)
        self.other.setText("日本語 Grüße ü")
        self.other.grab()
        self.other.clear()
        self.other.setFocus(Qt.FocusReason.OtherFocusReason)
        b.start(ui)
        self.resets: list[tuple[int, bool]] = []
        self.complete_ns: int | None = None
        self.fid = -1

    # -------------------------------------------------------------------------------- tree
    def load_all(self, path: Path) -> dict[str, Any]:
        """Open ``path`` and page every group in (real pages: the first from the I/O thread,
        the others from the worker)."""
        from tinyh5.services.types import Kind

        t0 = time.perf_counter_ns()
        fid = int(self.base.browse.open_file(str(path)))
        self.ui.wait(lambda: self.tree.file_kind(fid) == Kind.FILE, WAIT_S, what="the file")
        self.fid = fid
        self._load(self._expand("/"))
        for group in ("/g1", "/g2", "/long"):
            self._load(self._expand(group))
        return {
            "loaded": int(self.tree.loaded_rows),
            "load_ms": round(ms_ns(time.perf_counter_ns(), t0), 1),
        }

    def _expand(self, path: str) -> Any:
        flat = self.tree.flat_row_of(self.fid, path)
        if flat is None:
            raise RuntimeError(f"{path} is not in the tree")
        self.tree.expand_row(flat)
        node = self.tree.node_for(self.fid, path)
        if node is None:
            raise RuntimeError(f"{path} has no node")
        return node

    def _load(self, node: Any) -> None:
        from tinyh5.ui.tree.model import NODE_ROW_CAP

        while True:
            if node.error is not None or node.budget_stopped:
                raise RuntimeError(f"the tree stopped: {node.error!r}")
            if node.exhausted or len(node.names) >= NODE_ROW_CAP:
                return
            if not node.pending and not self.tree.request_more(node):
                raise RuntimeError("the tree asked for no more names")
            self.ui.wait(lambda: not node.pending, WAIT_S, what="a page of names")

    # -------------------------------------------------------------------------------- palette
    def new_palette(self) -> None:
        """A fresh ``ObjectSource`` and ``CommandPalette`` (nothing masked yet)."""
        from tinyh5.ui.palette.popup import CommandPalette
        from tinyh5.ui.palette.sources import ObjectSource

        self.drop_palette()
        self.objects = ObjectSource(self.tree, self.base.budget)
        self.palette = CommandPalette(self.commands, self.objects, self.ui.icons, self.window)
        self.palette.results_view().model().modelReset.connect(self._on_reset)
        self.palette._timer.timeout.connect(self._after_turn)
        self.resets.clear()
        self.complete_ns = None

    def drop_palette(self) -> None:
        if self.palette is not None:
            self.palette.release()
            self.palette.hide()
            self.palette.deleteLater()
            self.palette = None
        if self.objects is not None:
            self.objects.release()
            self.objects = None
        self.ui.idle(20)

    def _on_reset(self) -> None:
        self.resets.append((time.perf_counter_ns(), not self.palette.scanning()))

    def _after_turn(self) -> None:
        if self.complete_ns is None and self.objects is not None and self.objects.complete:
            self.complete_ns = time.perf_counter_ns()

    def open_palette(self) -> int:
        self.complete_ns = None
        t0 = time.perf_counter_ns()
        self.palette.open_palette()
        return t0

    def wait_masks(self, t0: int) -> float:
        """ms from ``t0`` to the end of the turn that completed the masks."""
        self.ui.wait(lambda: self.complete_ns is not None, WAIT_S, what="the masks")
        return ms_ns(self.complete_ns, t0)

    def key(self, text: str) -> tuple[float, float]:
        """Type ``text`` (one key per character); ``(ms to the first results shown, ms to the
        ranking's end)``."""
        from PySide6.QtTest import QTest

        start = len(self.resets)
        t0 = time.perf_counter_ns()
        QTest.keyClicks(self.palette.field(), text)
        self.ui.wait(
            lambda: any(done for _t, done in self.resets[start:]), WAIT_S, what="a ranking"
        )
        stamps = self.resets[start:]
        end = next(t for t, done in stamps if done)
        return ms_ns(stamps[0][0], t0), ms_ns(end, t0)

    def retype(self, text: str) -> tuple[float, float]:
        """Clear the field (its empty listing is shown at once), then type ``text``."""
        self.palette.field().clear()
        self.ui.idle(5)
        return self.key(text)

    def turns(self) -> list[float]:
        return [round(float(x), 3) for x in self.palette.turn_trace()]

    def close(self) -> bool:
        import shiboken6

        self.drop_palette()
        bar = self.registry.menu_bar()
        if bar is not None and bar.parent() is None and shiboken6.isValid(bar):
            shiboken6.delete(bar)
        self.tree.close()
        clean = self.base.close()
        self.window.close()
        self.window.deleteLater()
        self.tree.deleteLater()
        self.ui.idle(50)
        return clean


def _palette_built(s: PaletteSession) -> dict[str, Any]:
    """A first open: masks complete; then keystrokes ("temp", "c00012" key by key, "t" fully
    ranked), then 1,000-character names and path queries retyped, every turn kept."""
    s.new_palette()
    t0 = s.open_palette()
    masks_ms = s.wait_masks(t0)
    firsts: list[float] = []
    completes: dict[str, float] = {}
    for word in KEYS_BUILT:
        s.palette.field().clear()
        s.ui.idle(5)
        typed = ""
        for ch in word:
            typed += ch
            first, complete = s.key(ch)
            firsts.append(round(first, 3))
            completes[typed] = round(complete, 3)
    long: dict[str, list[float]] = {}
    for query in LONG_QUERIES:
        first, complete = s.retype(query)
        long[query] = [round(first, 3), round(complete, 3)]
    turns = s.turns()
    s.palette.close_palette(restore_focus=False)
    return {
        "masks_ms": round(masks_ms, 3),
        "firsts": firsts,
        "completes": completes,
        "t_complete_ms": completes.get("t"),
        "long": long,
        "turns": turns,
        "masked": int(s.objects.arena.masked_names),
        "lease_bytes": int(s.objects.lease_bytes),
    }


def _palette_unbuilt(s: PaletteSession) -> dict[str, Any]:
    """A first open with "t" typed at once (the masks are built inside the ranking)."""
    s.new_palette()
    s.open_palette()
    first, complete = s.key("t")
    turns = s.turns()
    complete_masks = bool(s.objects.complete)
    s.palette.close_palette(restore_focus=False)
    return {
        "first_ms": round(first, 3),
        "complete_ms": round(complete, 3),
        "turns": turns,
        "masks_complete": complete_masks,
    }


def part_palette(ctx: Context, ui: Ui) -> None:
    data = ctx.result.data
    _palette_bench(ctx)
    path = need_file(ctx, "names")
    if path is None:
        return
    s = PaletteSession(ui, ctx.work)
    try:
        data["tree"] = s.load_all(path)
        built: list[dict[str, Any]] = []
        unbuilt: list[dict[str, Any]] = []
        dog = watchdog(s.base.io)
        dog.start()
        for _run in range(ctx.runs):
            built.append(_palette_built(s))
            unbuilt.append(_palette_unbuilt(s))
        dog.stop()
        data["built"] = built
        data["unbuilt"] = unbuilt
        data["watchdog"] = [["palette typing", dog_summary(dog)]]
    finally:
        s.close()
        drop_file(ctx, "names")


# ============================================================================== settings
class LiveTargets:
    """``SettingsTargets`` as the window implements it (4.4.3, 3.5; gate 2 (d)'s): the budget
    through ``MemoryBudget.set_total`` on the UI thread (timed alone), the cache folder through
    ``PlotService.check_cache_dir`` / ``set_cache_root`` and ``StatsService.set_cache_root``."""

    def __init__(self, session: SettingsSession) -> None:
        self.s = session
        self.set_total_ms: list[float] = []

    def set_budget_total(self, nbytes: int | None) -> None:
        from tinyh5.core.budget import default_total

        total = nbytes if nbytes else default_total()
        t0 = time.perf_counter_ns()
        self.s.base.budget.set_total(total)
        self.set_total_ms.append(ms_ns(time.perf_counter_ns(), t0))

    def budget_snapshot(self) -> Any:
        return self.s.base.budget.snapshot()

    def memory_ceiling(self) -> int:
        from tinyh5.core.sysmem import memory_ceiling_bytes

        return int(memory_ceiling_bytes())

    def set_theme(self, pref: Any) -> None:
        del pref

    def set_number_format(self, fmt: Any) -> None:
        del fmt

    def set_prefetch_screens(self, n: int) -> None:
        del n

    def set_cache_cap(self, nbytes: int) -> None:
        self.s.plot.set_cache_cap(nbytes)

    def check_cache_dir(self, path: str) -> None:
        self.s.plot.check_cache_dir(path)

    def set_cache_dir(self, path: str | None) -> None:
        from tinyh5.services.plot_cache import CACHE_SUBDIR

        folder = Path(path) if path is not None else Path(self.default_cache_dir())
        root = folder / CACHE_SUBDIR
        self.s.plot.set_cache_root(root)
        self.s.stats.set_cache_root(root)

    def clear_cache(self) -> None:
        self.s.plot.clear_cache()

    def request_cache_size(self) -> None:
        self.s.plot.cache_info()

    def default_cache_dir(self) -> str:
        return str(self.s.base.cache_dir)


def _fill_block_cache(ctx: Any, token: Any, *, base: int) -> int:
    """Fill the I/O context's block cache to its limit with touched 1 MiB blocks (I/O thread,
    [ST1]); the bytes it then holds."""
    import numpy as np

    from tinyh5.core.blockcache import ENTRY_OVERHEAD, BlockKey
    from tinyh5.core.budget import BLOCK_CACHE

    del token
    cache = ctx.slicer.cache
    limit = ctx.budget.limit(BLOCK_CACHE)
    cost = FILL_BLOCK_BYTES + ENTRY_OVERHEAD
    i = 0
    while cache.bytes_used + cost <= limit:
        block = np.ones(FILL_BLOCK_BYTES // 8, dtype=np.float64)
        key = BlockKey(("m5b-fill", base), "/fill", (i,), (i + 1,), None, repr(block.dtype), 0)
        if not cache.put(key, block):
            break
        i += 1
    return int(cache.bytes_used)


def _context_root(ctx: Any, token: Any) -> str:
    del token
    root = ctx.cache_root
    return "" if root is None else str(root)


class SettingsSession:
    """``SettingsDialog`` + ``SettingsApplier`` (non-modal, over a shown ``QMainWindow``) on the
    real services at a 2 GiB budget with ``PlotService`` and ``StatsService``; their
    ``cacheDirChecked`` and ``cacheInfo`` go to the applier, as the window wires them."""

    def __init__(self, ui: Ui, work: Path) -> None:
        from PySide6.QtWidgets import QLabel, QMainWindow

        from tinyh5.services.budget_bridge import BudgetBridge
        from tinyh5.services.plot_service import PlotService
        from tinyh5.services.plot_types import CacheInfo
        from tinyh5.services.stats_service import StatsService
        from tinyh5.ui.settings.apply import SettingsApplier
        from tinyh5.ui.settings.dialog import SettingsDialog

        self.ui = ui
        self.base = Services(work, SETTINGS_TOTAL_HI)
        b = self.base
        self.plot: Any = PlotService(
            b.io, b.worker, b.browse, b.tasks, b.budget, b.settings, cache_root=b.cache_root
        )
        self.stats: Any = StatsService(
            b.io, b.worker, b.browse, b.tasks, b.budget, b.settings, cache_root=b.cache_root
        )
        b.extra += [self.plot, self.stats]  # stopped in reverse: statistics, then plot
        self.bridge: Any = BudgetBridge(b.budget)
        self.targets = LiveTargets(self)
        window = QMainWindow()
        self.window: Any = window
        window.resize(900, 700)
        window.show()
        self.applier: Any = SettingsApplier(b.settings, self.targets, window)
        self.plot.cacheDirChecked.connect(self.applier.cache_dir_checked)
        self.plot.cacheInfo.connect(self.applier.cache_info_received)
        self.dialog: Any = SettingsDialog(self.applier, b.settings, ui.icons, window)
        message = self.dialog.findChild(QLabel, "cacheFolderMessage")
        if message is None:
            raise RuntimeError("the dialog has no cacheFolderMessage")
        self.infos: list[tuple[int, Any, str]] = []
        self.last_return = 0

        def on_info(info: object) -> None:  # after the dialog's own slot: sees its text
            if isinstance(info, CacheInfo):
                self.infos.append((time.perf_counter_ns(), info, str(message.text())))

        self.applier.cacheInfo.connect(on_info)
        self.dialog.show()
        dialog = self.dialog

        def exposed() -> bool:
            handle: Any = cast("Any", dialog.windowHandle())
            return handle is not None and bool(handle.isExposed())

        ui.wait(exposed, what="the Settings dialog exposed")
        dialog.activateWindow()
        ui.wait(lambda: bool(dialog.isActiveWindow()), what="the Settings dialog active")
        b.start(ui)

    def w(self, kind: Any, name: str) -> Any:
        found = self.dialog.findChild(kind, name)
        if found is None:
            raise RuntimeError(f"the dialog has no {name}")
        return found

    def type_into(self, widget: Any, text: str, *, frozen: bool = False) -> float:
        """Select all, type ``text``, then Return (timed, ms; with ``frozen`` the collector is
        collected and frozen around it, M4 rule 44); then the focus moves to the page list."""
        from PySide6.QtCore import Qt
        from PySide6.QtTest import QTest
        from PySide6.QtWidgets import QLineEdit, QListWidget, QSpinBox

        widget.setFocus(Qt.FocusReason.OtherFocusReason)
        self.ui.wait(lambda: bool(widget.hasFocus()), what="the field focused")
        edit = widget.lineEdit() if isinstance(widget, QSpinBox) else widget
        if not isinstance(edit, QLineEdit):
            raise RuntimeError("not a text field")
        edit.selectAll()
        QTest.keyClicks(widget, text)
        if frozen:
            gc.collect()
            gc.freeze()
        try:
            t0 = self.last_return = time.perf_counter_ns()
            QTest.keyClick(widget, Qt.Key.Key_Return)
            ms = ms_ns(time.perf_counter_ns(), t0)
        finally:
            if frozen:
                gc.unfreeze()
        self.w(QListWidget, "settingsPages").setFocus(Qt.FocusReason.OtherFocusReason)
        return ms

    def run_io(self, job: Callable[[Any, Any], object], label: str) -> object:
        """Run ``job`` on the I/O thread (VISIBLE) and wait for its value."""
        from tinyh5.services.requests import Priority

        box: list[Any] = []
        self.base.io.submit(Priority.VISIBLE, ("m5b-settings", 0), job, box.append, label=label)
        self.ui.wait(lambda: bool(box), what=label)
        out = box[-1]
        if not out.ok:
            raise RuntimeError(f"{label} failed: {out.error!r}")
        return out.value

    def settle(self) -> None:
        for _ in range(3):
            _wait_io(self.ui, self.base.io)
            self.ui.idle(20)

    def ops_since(self, start: int) -> list[str]:
        return [str(info.op) for _, info, _ in self.infos[start:]]

    def close(self) -> bool:
        self.dialog.release()
        self.dialog.close()
        with contextlib.suppress(RuntimeError, TypeError):
            self.plot.cacheDirChecked.disconnect(self.applier.cache_dir_checked)
            self.plot.cacheInfo.disconnect(self.applier.cache_info_received)
        self.dialog.deleteLater()
        self.bridge.close()
        clean = self.base.close()
        self.window.close()
        self.window.deleteLater()
        self.bridge.deleteLater()
        self.ui.idle(50)
        return clean


def _settings_budget(ctx: Context, s: SettingsSession) -> dict[str, Any]:
    """2 GiB, the block cache filled to its limit, then Return on 256 MB: ``set_total`` alone
    and the whole commit (8.4: ≤ 50 ms); then the worker's PING and the gauge."""
    from PySide6.QtWidgets import QSpinBox

    from tinyh5.core.budget import BLOCK_CACHE, WORKER
    from tinyh5.services.worker_protocol import WOp

    budget = s.base.budget
    s.dialog.show_page("memory")
    spin = s.w(QSpinBox, "budgetSpin")
    out: dict[str, Any] = {"set_total_ms": [], "commit_ms": [], "filled": [], "freed": []}
    for rep in range(ctx.runs):
        s.type_into(spin, str(SETTINGS_TOTAL_HI // MiB))
        if budget.total != SETTINGS_TOTAL_HI:
            raise RuntimeError(f"the budget is {budget.total:,}, not 2 GiB")
        out["block_limit_hi"] = int(budget.limit(BLOCK_CACHE))
        job = cast(
            "Callable[[Any, Any], object]", lambda c, t, r=rep: _fill_block_cache(c, t, base=r)
        )
        filled = int(cast("int", s.run_io(job, "m5b fill")))
        ms = s.type_into(spin, str(SETTINGS_TOTAL_LO // MiB), frozen=True)
        if budget.total != SETTINGS_TOTAL_LO:
            raise RuntimeError(f"the budget is {budget.total:,}, not 256 MiB")
        out["commit_ms"].append(round(ms, 3))
        out["set_total_ms"].append(round(s.targets.set_total_ms[-1], 3))
        out["filled"].append(filled)
        out["freed"].append(filled - int(budget.used(BLOCK_CACHE)))
        out["block_limit_lo"] = int(budget.limit(BLOCK_CACHE))
    t_change = s.last_return
    got: list[Any] = []
    s.base.worker.submit(WOp.PING, file_path="", file_key=(0, 0, 0, 0), on_reply=got.append)
    s.ui.wait(lambda: bool(got), what="the worker's PING")
    out["worker_follow_ms"] = round(ms_ns(time.perf_counter_ns(), t_change), 3)
    value = got[-1].value if got[-1].ok else {}
    out["worker_budget_ok"] = bool(
        isinstance(value, dict) and int(value.get("budget_total", -1)) == budget.limit(WORKER)
    )
    bridge = s.bridge
    s.ui.wait(lambda: bridge.latest().total == SETTINGS_TOTAL_LO, 10.0, what="the gauge")
    out["gauge_follow_ms"] = round(ms_ns(time.perf_counter_ns(), t_change), 3)
    return out


def _cache_file(folder: Path, n: int, size: int) -> Path:
    """A committed cache file of the plot cache's name pattern."""
    path = folder / f"{n:016x}-{n:024x}.pyr"
    path.write_bytes(os.urandom(size))
    return path


def _moved_after(s: SettingsSession, start: int) -> bool:
    return any(text.startswith("Moved.") for _, _, text in s.infos[start:])


def _ops_seen(s: SettingsSession, start: int, ops: tuple[str, ...]) -> bool:
    """The cache answers since ``start`` hold ``ops`` in this order (others may come between)."""
    seen = iter(s.ops_since(start))
    return all(op in seen for op in ops)


def _shown_box(s: SettingsSession) -> Any:
    """The Clear Cache confirmation that is shown now (an earlier one may linger hidden)."""
    from PySide6.QtWidgets import QMessageBox

    boxes = s.dialog.findChildren(QMessageBox, "clearCacheConfirmation")
    return next((b for b in boxes if b.isVisible()), None)


def _has(items: Sequence[object], n: int) -> bool:
    return len(items) >= n


def _settings_cache(ctx: Context, s: SettingsSession) -> dict[str, Any]:
    """Moves between empty folders (Return to "Moved.", 8.4: ≤ 500 ms), then Clear Cache…
    with three committed 1 MiB files (the confirmation's button to "Cleared …")."""
    from PySide6.QtWidgets import QAbstractButton, QLabel, QLineEdit, QPushButton

    from tinyh5.services.plot_cache import CACHE_SUBDIR

    s.dialog.show_page("cache")
    edit = s.w(QLineEdit, "cacheFolder")
    folders = ctx.work / "folders"
    moves: list[float] = []
    for k in range(ctx.runs):
        folder = folders / f"empty {k}"
        start = len(s.infos)
        s.type_into(edit, str(folder))
        s.ui.wait(functools.partial(_moved_after, s, start), WAIT_S, what="Moved.")
        first = next(t for t, _, text in s.infos[start:] if text.startswith("Moved."))
        moves.append(round(ms_ns(first, s.last_return), 3))
        s.ui.wait(
            functools.partial(_ops_seen, s, start, ("set_root", "clear_root")),
            WAIT_S,
            what="the old folder cleared",
        )
        s.settle()
    clears: list[dict[str, Any]] = []
    for k in range(ctx.runs):
        root = Path(str(s.run_io(_context_root, "m5b cache root")))
        if root.name != CACHE_SUBDIR:
            raise RuntimeError(f"unexpected cache root {root}")
        root.mkdir(parents=True, exist_ok=True)
        files = [_cache_file(root, 1 + k * CLEAR_FILES + i, MiB) for i in range(CLEAR_FILES)]
        s.w(QPushButton, "cacheClear").click()
        s.ui.wait(functools.partial(_shown_box, s), what="the Clear Cache confirmation")
        box = _shown_box(s)
        clear = next(b for b in box.findChildren(QAbstractButton) if b.text() == "Clear Cache")
        start = len(s.infos)
        t0 = time.perf_counter_ns()
        clear.click()
        s.ui.wait(functools.partial(_ops_seen, s, start, ("clear",)), WAIT_S, what="cleared")
        t1 = next(t for t, info, _ in s.infos[start:] if info.op == "clear")
        s.settle()
        clears.append(
            {
                "ms": round(ms_ns(t1, t0), 3),
                "files_left": sum(1 for f in files if f.exists()),
                "text": str(s.w(QLabel, "cacheClearMessage").text()),
            }
        )
    shutil.rmtree(folders, ignore_errors=True)
    return {"move_ms": moves, "clear": clears}


def part_settings(ctx: Context, ui: Ui) -> None:
    from tinyh5.core.sysmem import memory_ceiling_bytes
    from tinyh5.services.preferences import budget_bounds

    data = ctx.result.data
    _lo, hi = budget_bounds(memory_ceiling_bytes())
    if hi < SETTINGS_TOTAL_HI:
        ctx.result.facts["skipped budget"] = (
            f"2 GiB is outside this computer's budget bounds (up to {hi / GiB:.1f} GiB)"
        )
    s = SettingsSession(ui, ctx.work)
    try:
        if hi >= SETTINGS_TOTAL_HI:
            data["budget"] = _settings_budget(ctx, s)
        data.update(_settings_cache(ctx, s))
    finally:
        s.close()


# ============================================================================== tables
def pandas_keys(fixtures: Path) -> tuple[str, ...]:
    """pandas_store.h5's pandas groups from the fixture manifest (:data:`PANDAS_KEYS` when it
    has none)."""
    with contextlib.suppress(OSError, ValueError, KeyError, TypeError):
        manifest = json.loads((fixtures / "manifest.json").read_text("utf-8"))
        groups = manifest["fixtures"]["pandas_store"]["info"]["pandas_groups"]
        if isinstance(groups, dict) and groups:
            return tuple(sorted(str(k) for k in groups))
    return PANDAS_KEYS


def _table_plans(ctx: Context, path: Path, keys: Sequence[str]) -> None:
    """``Slicer.table_plan`` of every key on a fresh ``Slicer`` and file handle per run (the
    plan's label reads included; the collector frozen)."""
    from tinyh5.core.budget import MemoryBudget
    from tinyh5.core.errors import TableRefusedError
    from tinyh5.core.filehandle import LocalH5File
    from tinyh5.core.slicer import Slicer

    data = ctx.result.data
    times: dict[str, list[float]] = {key: [] for key in keys}
    facts: dict[str, dict[str, Any]] = {}
    for _run in range(ctx.runs):
        budget = MemoryBudget(BUDGET_MIB * MiB)
        handle = LocalH5File(path, budget)
        handle.open()
        with handle:
            slicer = Slicer(budget)
            try:
                with frozen_gc():
                    for key in keys:
                        t0 = time.perf_counter_ns()
                        try:
                            plan = slicer.table_plan(handle, key)
                        except TableRefusedError as exc:
                            facts[key] = {"refused": str(exc.reason)}
                        else:
                            facts[key] = {
                                "kind": str(plan.kind),
                                "rows": int(plan.rows),
                                "columns": len(plan.columns),
                                "sources": len(plan.sources),
                            }
                        times[key].append(round(ms_ns(time.perf_counter_ns(), t0), 4))
            finally:
                slicer.close()
    data["plan_ms"] = times
    data["plans"] = facts


def _table_reads(ctx: Context, path: Path) -> None:
    """``Slicer.read`` of a whole table (every column, without the block cache) against its
    raw source datasets read whole, :data:`READ_REPEATS` times each per run."""
    from tinyh5.core.adapters import table_target
    from tinyh5.core.budget import MemoryBudget
    from tinyh5.core.filehandle import LocalH5File
    from tinyh5.core.slicer import ReadRequest, Slicer

    out: dict[str, list[dict[str, Any]]] = {}
    budget = MemoryBudget(BUDGET_MIB * MiB)
    handle = LocalH5File(path, budget)
    handle.open()
    with handle:
        slicer = Slicer(budget)
        try:
            for key in READ_KEYS:
                plan = slicer.table_plan(handle, key)
                sources = list(dict.fromkeys(c.source for c in plan.columns if c.refused is None))
                runs: list[dict[str, Any]] = []
                for _run in range(ctx.runs):
                    with frozen_gc():
                        table_bytes = 0
                        t0 = time.perf_counter_ns()
                        for _ in range(READ_REPEATS):
                            with slicer.read(
                                handle, ReadRequest(table_target(key), use_cache=False)
                            ) as result:
                                table_bytes += int(result.array.nbytes)
                        table_ms = ms_ns(time.perf_counter_ns(), t0)
                        raw_bytes = 0
                        t0 = time.perf_counter_ns()
                        for _ in range(READ_REPEATS):
                            for source in sources:
                                with slicer.read(
                                    handle, ReadRequest(source, use_cache=False)
                                ) as result:
                                    raw_bytes += int(result.array.nbytes)
                        raw_ms = ms_ns(time.perf_counter_ns(), t0)
                    runs.append(
                        {
                            "table_ms": round(table_ms, 3),
                            "table_bytes": table_bytes,
                            "raw_ms": round(raw_ms, 3),
                            "raw_bytes": raw_bytes,
                            "rows": int(plan.rows),
                            "sources": len(sources),
                        }
                    )
                out[key] = runs
        finally:
            slicer.close()
    ctx.result.data["read"] = out


def _viewport_filled(controller: Any, grid: Any) -> bool:
    """``GridController.filled`` for a viewport that has its size (the scenarios' rule)."""
    c = controller
    if not c.filled:
        return False
    if c.phase != "ready" or grid.isHidden() or c.rows.count == 0 or c.layout.visual_count == 0:
        return True
    return c.rows.view_px > 0 and c.cols.view_px > 0 and bool(c.needed)


class GridSession:
    """``GridPanel`` on the real ``GridService`` in a 1200 × 800 harness window; every
    ``tilesReady`` delivery is stamped."""

    def __init__(self, ui: Ui, work: Path) -> None:
        from tinyh5.services.grid_service import GridService
        from tinyh5.ui.grid.panel import GridPanel

        self.ui = ui
        self.base = Services(work, BUDGET_MIB * MiB)
        b = self.base
        self.grid: Any = GridService(b.io, b.worker, b.browse, b.tasks, b.budget)
        b.extra.append(self.grid)
        self.host = _host(ui, WINDOW)
        self.panel: Any = GridPanel(
            self.grid, b.browse, b.budget, b.settings, ui.theme, ui.font, self.host
        )
        self.host.layout().addWidget(self.panel)
        self.deliveries: list[tuple[int, str]] = []
        self.grid.tilesReady.connect(
            lambda d: self.deliveries.append((time.perf_counter_ns(), str(d.path)))
        )
        b.start(ui)

    def show(self, fid: int, path: str) -> dict[str, Any]:
        """From ``show_dataset`` to the first tiles of ``path`` and to the viewport filled;
        the file's block caches dropped before (``GridService.clear_caches``)."""
        self.panel.clear()
        _wait_io(self.ui, self.base.io)
        self.grid.clear_caches(fid)
        _wait_io(self.ui, self.base.io)
        self.ui.idle(20)
        self.deliveries.clear()
        c = self.panel.controller
        t0 = time.perf_counter_ns()
        self.panel.show_dataset(fid, path)

        def first() -> int | None:
            return next((t for t, p in self.deliveries if p == path), None)

        self.ui.wait(
            lambda: first() is not None or c.phase in ("empty", "error"), WAIT_S, what="tiles"
        )
        t_first = first()
        self.ui.wait(
            lambda: (
                c.phase not in ("idle", "opening")
                and _viewport_filled(c, self.panel.grid)
                and not c.in_flight
            ),
            WAIT_S,
            what="the viewport filled",
        )
        t_filled = time.perf_counter_ns()
        return {
            "first_ms": None if t_first is None else round(ms_ns(t_first, t0), 3),
            "filled_ms": round(ms_ns(t_filled, t0), 3),
            "phase": str(c.phase),
            "rows": int(c.rows.count),
            "columns": int(c.layout.visual_count),
        }

    def close(self) -> bool:
        self.panel.release()
        clean = self.base.close()
        self.host.close()
        self.host.deleteLater()
        self.ui.idle(50)
        return clean


def part_tables(ctx: Context, ui: Ui) -> None:
    from tinyh5.core.adapters import table_target

    data = ctx.result.data
    path = ctx.fixtures / "pandas_store.h5"
    keys = pandas_keys(ctx.fixtures)
    data["keys"] = list(keys)
    _table_plans(ctx, path, keys)
    _table_reads(ctx, path)
    s = GridSession(ui, ctx.work)
    try:
        fid = s.base.open(ui, path)
        s.show(fid, table_target(TILE_KEYS[0]))  # warm-up (not counted): plans cached after it
        data["first_tiles"] = {
            key: [s.show(fid, table_target(key)) for _ in range(ctx.runs)] for key in TILE_KEYS
        }
    finally:
        s.close()


# ============================================================================== soak
@dataclass
class SoakCounts:
    cycles: int = 0
    searches: int = 0
    search_failures: int = 0
    plans: int = 0
    plan_errors: int = 0


def _soak_cycle(ctx: Context, s: SearchSession, fids: dict[str, int], counts: SoakCounts) -> None:
    """One soak cycle: a search of every ci fixture for "a" (attribute names every other
    cycle, values too every fourth), a ``READ_CELL`` of row 0 of every pandas key (the worker's
    Slicer plans it), then every file closed in the worker (the next cycle reopens and plans
    again)."""
    from tinyh5.core.adapters import table_target
    from tinyh5.services.requests import Priority
    from tinyh5.services.worker_protocol import WOp

    b = s.base
    names, values = counts.cycles % 2 == 1, counts.cycles % 4 == 3
    for fid in fids.values():
        run = s.run(fid, QUERY_A, attr_names=names, attr_values=values)
        counts.searches += 1
        counts.search_failures += run["outcome"] != "done"
    store = b.opened(fids["pandas_store"])
    keys = pandas_keys(ctx.fixtures)
    replies: list[Any] = []
    for key in keys:
        b.worker.submit(
            WOp.READ_CELL,
            file_path=store.path,
            file_key=store.file_key,
            swmr=bool(store.is_swmr),
            group=table_target(key),
            index=(0,),
            priority=Priority.VISIBLE,
            on_reply=replies.append,
        )
    s.ui.wait(functools.partial(_has, replies, len(keys)), WAIT_S, what="the cells")
    counts.plans += len(replies)
    counts.plan_errors += sum(1 for r in replies if not r.ok)
    for fid in fids.values():
        b.worker.close_file(str(b.opened(fid).path))
    counts.cycles += 1


def part_soak(ctx: Context, ui: Ui) -> None:
    """``--soak-minutes`` of cycles (:func:`_soak_cycle`) through one worker after one
    warm-up cycle (not counted: the worker's first open of each file, its Slicer, its first
    plans); the worker's RSS every 10 s from the end of the warm-up and its least-squares
    slope."""
    from PySide6.QtCore import QTimer

    data = ctx.result.data
    minutes = float(ctx.soak_minutes)
    s = SearchSession(ui, ctx.work)
    b = s.base
    timer: Any = None
    try:
        fids = {key: b.open(ui, ctx.fixtures / name) for key, name in CI_SEARCH}
        pid = b.worker.pid
        rss_start = b.worker_rss()
        _soak_cycle(ctx, s, fids, SoakCounts())  # warm-up
        samples: list[list[float]] = []
        t_start = time.perf_counter()

        def sample() -> None:
            rss = b.worker_rss()
            if rss:
                samples.append([round(time.perf_counter() - t_start, 2), rss])

        timer = QTimer()
        timer.setInterval(SOAK_SAMPLE_S * 1000)
        timer.timeout.connect(sample)
        sample()
        timer.start()
        counts = SoakCounts()
        deadline = t_start + minutes * 60.0
        while time.perf_counter() < deadline:
            _soak_cycle(ctx, s, fids, counts)
        timer.stop()
        sample()
        data.update(
            minutes=minutes,
            seconds=round(time.perf_counter() - t_start, 1),
            rss_before_warmup=rss_start,
            samples=samples,
            slope_mb_min=rss_slope_mb_min(samples),
            cycles=counts.cycles,
            searches=counts.searches,
            search_failures=counts.search_failures,
            plans=counts.plans,
            plan_errors=counts.plan_errors,
            pid_unchanged=b.worker.pid == pid,
        )
        ctx.result.worker_rss = b.worker_rss()
    finally:
        if timer is not None:
            timer.stop()
            timer.deleteLater()
        s.close()


# ============================================================================== generate
def need_file(ctx: Context, name: str) -> Path | None:
    """Generate measurement file ``name`` into the part's work folder (once per part) after the
    free-space check (its size plus 2 GiB, 13 L-4); None (and the reason in the facts) when it
    does not fit."""
    spec = FILES[name]
    path = ctx.work / spec.filename
    if path.exists():
        return path
    free = shutil.disk_usage(ctx.work).free
    if free < spec.expect_bytes + FREE_MIN:
        ctx.result.facts[f"skipped {name}"] = (
            f"`{spec.filename}` not generated: {free / GiB:.1f} GiB free, it needs "
            f"{spec.expect_bytes / 1e6:.0f} MB with 2 GiB kept free (13 L-4)"
        )
        return None
    seconds = generate(spec.script, path, *spec.args)
    ctx.result.data.setdefault("files", {})[name] = {
        "bytes": path.stat().st_size,
        "seconds": round(seconds, 1),
        "free_before": free,
    }
    return path


def drop_file(ctx: Context, name: str) -> None:
    (ctx.work / FILES[name].filename).unlink(missing_ok=True)


def part_generate(ctx: Context, _ui: Ui | None) -> None:
    """Each 400,000-link file generated in a child process, then deleted."""
    for name in GENERATED:
        path = need_file(ctx, name)
        if path is None:
            continue
        drop_file(ctx, name)
        print(f"generate: {name} {ctx.result.data['files'][name]}", flush=True)


# ============================================================================== child process
PART_FUNCS: Final[dict[str, Callable[[Context, Any], None]]] = {
    "generate": part_generate,
    "search": part_search,
    "palette": part_palette,
    "settings": part_settings,
    "tables": part_tables,
    "soak": part_soak,
}


def child_main(args: argparse.Namespace) -> int:
    """Run one part in this process and write its ``PartData`` as JSON."""
    import traceback

    sys.path.insert(0, str(REPO_ROOT))  # the name generator lives in tests/
    logging.basicConfig(
        level=logging.WARNING, stream=sys.stderr, format="%(levelname)s %(name)s: %(message)s"
    )
    errors = ErrorLog()
    logging.getLogger("tinyh5").addHandler(errors)
    result = PartData(args.part)
    started = time.perf_counter()
    ctx = Context(
        fixtures=args.fixtures,
        runs=args.runs,
        work=args.work,
        result=result,
        soak_minutes=args.soak_minutes,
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
    parser.add_argument("--runs", type=int, default=7, help="runs per measurement (median)")
    parser.add_argument("--doc", type=Path, default=DEFAULT_DOC)
    parser.add_argument("--no-write", action="store_true", help="print the section only")
    parser.add_argument("--only", help="comma-separated parts to run (default: all but soak)")
    parser.add_argument(
        "--soak-minutes",
        type=float,
        default=SOAK_MINUTES,
        help="length of the soak part (default 10)",
    )
    parser.add_argument("--work", type=Path, help="folder for generated files (default: temp)")
    parser.add_argument(
        "--clean",
        action="store_true",
        help="remove measurement files and part folders left in --work, before and after",
    )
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
    args = parser.parse_args(argv)
    if args.runs < 1:
        parser.error("--runs must be at least 1")
    if not args.soak_minutes > 0:
        parser.error("--soak-minutes must be positive")
    args.wide_2m = None  # machine_lines() of measure_m2 names the full-profile file
    return args


# ============================================================================== parent process
def clean_work(work: Path) -> None:
    """``--clean``: the measurement files, part folders and part files a run may have left."""
    if not work.is_dir():
        return
    for spec in FILES.values():
        for found in work.rglob(spec.filename):
            found.unlink(missing_ok=True)
    for pattern in ("*.tinyh5-part", ".tinyh5-write-test-*"):
        for found in work.rglob(pattern):
            found.unlink(missing_ok=True)
    for part in PARTS:
        shutil.rmtree(work / part, ignore_errors=True)
    shutil.rmtree(work / "app", ignore_errors=True)


def run_part(part: str, args: argparse.Namespace, work: Path, results: Path) -> PartData:
    """One part in a fresh process (contract 8.8): ``malloc_env()``, strict timing, no re-exec,
    its own application folder; the swap and load before and after. The part's work folder
    (measurement files, settings, cache folders, the step log) is deleted when it ends."""
    from tinyh5.services.runtime import malloc_env

    out = results / f"{part}.json"
    out.unlink(missing_ok=True)
    env = dict(os.environ, TINYH5_APP_DIR=str(work / "app"), TINYH5_STRICT_TIMING="1")
    env.update(malloc_env())
    env["TINYH5_NO_REEXEC"] = "1"
    env["QT_QPA_PLATFORM"] = "offscreen"
    env.pop("QT_SCALE_FACTOR", None)
    for name in ("TINYH5_CHILD_HOOK", STEP_LOG_ENV):  # only the search part sets them
        env.pop(name, None)
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--part", part,
        "--part-out", str(out),
        "--fixtures", str(args.fixtures),
        "--runs", str(args.runs),
        "--soak-minutes", str(args.soak_minutes),
        "--work", str(work / part),
    ]  # fmt: skip
    (work / part).mkdir(parents=True, exist_ok=True)
    print(f"part {part}: started (swap {swap_used_mb()}, load {load_text()})", flush=True)
    code, text, wall, machine = run_child(command, env, PART_TIMEOUT_S)
    if not out.exists():
        result = PartData(part, errors=[f"the part's process wrote no result (exit {code})", text])
    else:
        result = PartData.from_json(json.loads(out.read_text("utf-8")))
    result.machine = machine
    out.write_text(json.dumps(result.to_json()), encoding="utf-8")
    # a part's measurement files and folders never outlive it (8.8, 13 L-4)
    shutil.rmtree(work / part, ignore_errors=True)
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
        p for p in PARTS if p not in OPTIONAL_PARTS
    ]
    unknown = sorted(set(selected) - set(PARTS))
    if unknown:
        raise SystemExit(f"unknown parts {unknown}; expected some of {PARTS}")
    temporary = args.work is None
    work = Path(tempfile.mkdtemp(prefix="tinyh5-m5b-")) if temporary else args.work
    work.mkdir(parents=True, exist_ok=True)
    if args.clean:
        clean_work(work)
    results_dir = args.results if args.results is not None else work / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    machine = Machine(machine_lines(args))
    if args.reuse and (results_dir / "machine.json").exists():
        machine = Machine.load(results_dir / "machine.json")
        machine.lines = [
            ln for ln in machine.lines if not ln.startswith(("* Load average", "* Free disk"))
        ]
    machine.swap.append(("before the run" if not args.reuse else "before this run", swap_used_mb()))
    machine.lines.append(f"* Load average when the run started: {load_text()}.")
    free = shutil.disk_usage(work).free
    machine.lines.append(
        f"* Free disk in the work folder when the run started: {free / 1e9:.1f} GB."
    )
    started = time.perf_counter()
    results: dict[str, PartData] = {}
    try:
        for part in selected:
            results[part] = run_part(part, args, work, results_dir)
            machine.swap.append((f"after part `{part}`", swap_used_mb()))
    finally:
        if args.clean:
            clean_work(work)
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
  (`MallocLargeCache=0` on macOS), `TINYH5_STRICT_TIMING=1` and `TINYH5_NO_REEXEC=1`, on the
  real services built as the application builds them (a thread-mode I/O service whose context
  owns the plot cache in the part's work folder, the spawned worker process, the task registry,
  the browse service) and the real widgets in this script's own harness, never the main window:
  `SearchService`; `CommandPalette` over a `QMainWindow` with the real `ActionRegistry` and a
  `FlatTreeModel` loaded by the real browse service and worker; `SettingsDialog` +
  `SettingsApplier` on `PlotService` and `StatsService`; `GridPanel` on `GridService`. Qt runs
  offscreen (device pixel ratio 1). The budget is 512 MiB unless a row says otherwise (the
  palette 1 GiB, as gate 2 (e); the Settings part starts at 2 GiB).
* Searches are timed on the UI thread from `SearchService.start` to its `finished` signal
  ("search"), and in the worker from its plan to its reply (`SearchDone.elapsed_ms`); links per
  second divide the links walked by the first. A warm-up search of each file runs first (the
  worker opens the file). The search part's worker runs a start hook
  (`TINYH5_CHILD_HOOK=measure_m5b:install_step_probe`) that times every `search_step` in the
  child with the restart skip its walk measured: "walk time" is the steps' wall time (skips
  included), and B1's bound divides the skips' sum by it (the wave-1 lead decision); the
  stricter ratio (skips over the walked time without them) is reported beside it.
* Cancels and pages go to the worker client directly (`SearchService.cancel` drops the
  callbacks, so its "stopped" never waits for the worker): a cancel with `keep_reply` at the
  plan (as soon as the client sent the request), when the k-th part reaches the UI thread
  (the worker is then resuming its next step, so a cancel lands in the restart skip) or, for a
  search too short to send nine parts, 9 % to 81 % of its fastest walk after it was sent,
  timed to the worker's `Cancelled` reply on the UI thread; a tree `PAGE` (VISIBLE, the
  worker's page size) of `/wide` sent at the same points, timed to its reply.
* The palette's names are paged in by the real tree (the first page on the I/O thread, the
  others from the worker); every measured palette is a fresh `ObjectSource` (a first open).
  "First results" is the first reset of the results list after a key, "complete" the reset
  that ends the ranking; turns are the palette's own trace (`CommandPalette.turn_trace`).
* Single-call timings collect and freeze the garbage collector around the measured calls (rule
  0.44 of Milestone 4). `EventLoopWatchdog` at 5 ms (stalls from 40 ms) runs during the search
  throughput runs and the palette's typing.
* Each timing row is the median of {runs} runs, the range in brackets (the cancel and page rows
  take at least 5 samples per point; rows that pool samples say so). The swap in use and the
  1-minute load are read before and after every part; a part is flagged **noisy** when swap
  moved by more than 100 MB or the load exceeded 4."""


def _verdict(ok: bool | str | None) -> str:
    if isinstance(ok, str):
        return ok
    if ok is None:
        return "not run"
    return "meets" if ok else "**misses**"


def _range_text(values: Sequence[float]) -> str:
    vals = finite(values)
    if not vals:
        return "—"
    return fmt_range(vals)


def _med_max(values: Sequence[float]) -> str:
    vals = finite(values)
    if not vals:
        return "—"
    return f"median {fmt_ms(statistics.median(vals))}, max {fmt_ms(max(vals))} (n {len(vals)})"


def _rate(values: Sequence[float], unit: str = "links/s") -> str:
    vals = finite(values)
    if not vals:
        return "—"
    med = statistics.median(vals)
    if len(vals) == 1 or min(vals) == max(vals):
        return f"{med:,.0f} {unit}"
    return f"{med:,.0f} {unit} ({min(vals):,.0f}–{max(vals):,.0f})"


def _int(value: object) -> str:
    return f"{value:,}" if isinstance(value, int) else "—"


def _pct(x: float) -> str:
    return "∞" if math.isinf(x) else f"{100.0 * x:.1f} %"


def _values(runs: Sequence[dict[str, Any]], key: str) -> list[float]:
    return [float(r[key]) for r in runs if r.get(key) is not None]


def _data(results: dict[str, PartData], part: str) -> dict[str, Any]:
    r = results.get(part)
    return r.data if r is not None else {}


def _done(runs: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    return [r for r in runs if r.get("outcome") == "done"]


def _failures(runs: Sequence[dict[str, Any]]) -> str:
    bad = len(runs) - len(_done(runs))
    return f"; {bad} of {len(runs)} runs failed" if bad else ""


def _median_ok(runs: Sequence[dict[str, Any]], key: str, limit: float) -> bool:
    done = _done(runs)
    vals = _values(done, key)
    return bool(vals) and len(done) == len(runs) and statistics.median(vals) <= limit


def _cancelled(runs: Sequence[dict[str, Any]]) -> list[float]:
    return [float(r["ms"]) for r in runs if r.get("outcome") == "cancelled" and "ms" in r]


def _answered(runs: Sequence[dict[str, Any]]) -> list[float]:
    return [float(r["ms"]) for r in runs if r.get("outcome") == "answered" and "ms" in r]


def _turns(palette: dict[str, Any]) -> list[float]:
    return [
        float(t) for key in ("built", "unbuilt") for r in palette.get(key, []) for t in r["turns"]
    ]


def _search_targets(results: dict[str, PartData], add: Callable[..., None]) -> None:
    search = _data(results, "search")
    if not search:
        return
    tp = search.get("throughput", {})
    wide = tp.get("wide_group")
    if wide:
        links = _values(_done(wide), "links")
        add(
            "Search complete, real worker: ci `wide_group.h5` (21,096 links, the 1,024-level "
            "chain), a query matching nothing",
            "≤ 1.0 s (median)",
            f"{_range_text(_values(_done(wide), 'ui_ms'))}; "
            f"{(max(links) if links else 0):,.0f} links{_failures(wide)}",
            _median_ok(wide, "ui_ms", WIDE_COMPLETE_MS),
        )
    zoo = search.get("attrs", {}).get("zoo", {})
    for mode, limit, label in (
        ("names", ZOO_COMPLETE_MS, "names"),
        ("attr_values", ZOO_ATTRS_COMPLETE_MS, "with attribute names and values"),
    ):
        runs = zoo.get(mode)
        if runs:
            hits = _values(_done(runs), "hits")
            add(
                f"Search complete: `zoo.h5` “a”, {label}",
                f"≤ {limit / 1e3:.1f} s (median)",
                f"{_range_text(_values(_done(runs), 'ui_ms'))}; "
                f"{(max(hits) if hits else 0):,.0f} matches{_failures(runs)}",
                _median_ok(runs, "ui_ms", limit),
            )
    names = zoo.get("names")
    if names:
        add(
            "First search part after submit: `zoo.h5` “a” (the first `partReady`, or "
            "`finished` when one step walks the file)",
            "≤ 300 ms (median)",
            _range_text(_values(names, "first_ms")),
            _median_ok(names, "first_ms", FIRST_PART_MS),
        )
    for key, label in (
        ("old_style", "old-style 400,000-link file"),
        ("wide_group", "ci `wide_group.h5`"),
    ):
        points = search.get("cancel", {}).get(key)
        if not points:
            continue
        medians = {
            p: statistics.median(v) for p, v in ((p, _cancelled(r)) for p, r in points.items()) if v
        }
        every = [ms for runs in points.values() for ms in _cancelled(runs)]
        short = [p for p, runs in points.items() if len(_cancelled(runs)) < MIN_TIMED]
        worst = max(medians.items(), key=lambda kv: kv[1]) if medians else None
        measured = (
            f"{len(points)} points, worst median {fmt_ms(worst[1])} ({worst[0]}), max "
            f"{fmt_ms(max(every))} of {len(every)} cancels"
            if worst
            else "—"
        )
        if short:
            measured += f"; fewer than {MIN_TIMED} samples at {', '.join(short)}"
        labels = list(points)
        span = labels[0] if len(labels) == 1 else f"{labels[0]}, {labels[1]} … {labels[-1]}"
        add(
            f"Search cancel → reply, real child, {label}: {len(points)} points ({span})",
            "≤ 200 ms median at every point; max reported",
            measured,
            bool(medians) and not short and max(medians.values()) <= CANCEL_MS,
        )
    for key, limit, label in (
        ("old_style", OLD_WALK_LINKS_S, "Walk throughput, old-style 400,000 links"),
        ("dense", DENSE_WALK_LINKS_S, "Walk throughput, dense 400,000 links"),
    ):
        runs = tp.get(key)
        if runs:
            rates = _values(_done(runs), "links_s")
            add(
                f"{label} (real worker, a query matching nothing)",
                f"≥ {limit:,.0f} links/s (median)",
                f"{_rate(rates)}; {_range_text(_values(_done(runs), 'ui_ms'))}{_failures(runs)}",
                bool(rates) and len(rates) == len(runs) and statistics.median(rates) >= limit,
            )
        else:
            skipped = (results["search"].facts if "search" in results else {}).get(f"skipped {key}")
            if skipped:
                add(label, f"≥ {limit:,.0f} links/s", skipped, "not run")
    b1 = search.get("b1")
    skipped_old = (results["search"].facts if "search" in results else {}).get("skipped old_style")
    if not b1 and skipped_old:
        add(
            "Search throughput B1 (old-style 400,000 links)",
            "≥ 150,000 links/s",
            skipped_old,
            "not run",
        )
    if b1:
        done = _done(b1)
        rates = _values(done, "links_s")
        fractions = [f for f in (skip_fractions(r) for r in done) if f is not None]
        hits_ok = all(int(r.get("hits", -1)) == B1_HITS for r in done)
        skip = max(f[0] for f in fractions) if fractions else math.inf
        strict_skip = max(f[1] for f in fractions) if fractions else math.inf
        add(
            "Search throughput B1: old-style 400,000 links, “*999” (1 name in 1,000), a part "
            "after every step, real worker",
            "≥ 150,000 links/s (median); Σ restart skips ≤ 50 % of the walk time (every run)",
            f"{_rate(rates)}; Σ skips ≤ {_pct(skip)} of the walk time "
            f"(≤ {_pct(strict_skip)} of the walked time without them); "
            + (f"{B1_HITS} matches" if hits_ok else "**wrong match count**")
            + _failures(b1),
            bool(rates)
            and len(done) == len(b1)
            and statistics.median(rates) >= B1_LINKS_S
            and len(fractions) == len(done)
            and skip <= B1_SKIP_FRACTION
            and hits_ok,
        )
    pages = search.get("page", {})
    wide_pages = pages.get("wide_group")
    if wide_pages:
        ms = _answered(wide_pages)
        add(
            "Better-priority job during a search: a tree `PAGE` of `/wide` while ci "
            "`wide_group.h5` is searched",
            "≤ 50 ms from send to reply (median of ≥ 5)",
            _med_max(ms),
            len(ms) >= MIN_TIMED and statistics.median(ms) <= PAGE_MS,
        )
    old_pages = pages.get("old_style")
    if old_pages:
        add(
            "A tree `PAGE` of `/wide` during a search of the old-style 400,000-link file (it "
            "waits for the resume skip plus at most 50 ms of walking, 11.2)",
            "reported (11.2)",
            _med_max(_answered(old_pages)),
            "reported",
        )
    for key, runs in search.get("b1_inprocess", {}).items():
        fractions = [f for f in (skip_fractions(r) for r in runs) if f is not None]
        cap = f"{int(runs[0]['mdc_max']) // MiB} MiB" if runs else "?"
        whose = "the worker's cap" if key == "worker" else "HDF5's default"
        add(
            f"B1 in process (`search_scan`, a part after every step), {cap} metadata cache "
            f"({whose})",
            "reported (the cause of a B1 or old-style walk miss through the worker)",
            f"{_rate(_values(runs, 'links_s'))}; Σ skips "
            f"{_pct(max(f[0] for f in fractions)) if fractions else '—'} of the walk time",
            "reported",
        )
    for key, runs in search.get("walk_inprocess", {}).items():
        rates = [r["links"] / (r["ms"] / 1e3) for r in runs if r.get("ms")]
        add(
            "Walk in one call, in process (`linkwalk.walk_step`, no yield), "
            f"{_FILE_LABELS.get(key, key)}",
            "reported ([SR1]: 456,000 old-style, 47,000 dense)",
            _rate(rates),
            "reported",
        )


def _palette_targets(results: dict[str, PartData], add: Callable[..., None]) -> None:
    palette = _data(results, "palette")
    if not palette:
        return
    masks = palette.get("masks_4096_ms")
    if masks:
        add(
            "Palette masks: 4,096 of PL1's names",
            "median ≤ 8 ms",
            _med_max(masks),
            statistics.median(masks) <= MASKS_MS,
        )
    pre = palette.get("prefilter_ms", {})
    if pre.get("name"):
        by_name = max(statistics.median(v) for v in pre["name"].values())
        by_path = max(statistics.median(v) for v in pre.get("path", {}).values() or [[math.inf]])
        add(
            "Palette arena prefilter: 200,000 masks in 50,000 nodes, PL1's queries (one NumPy "
            "call)",
            "≤ 2 ms by name, ≤ 3 ms by path (worst query's median; 8.1.2)",
            f"worst median {fmt_ms(by_name)} by name, {fmt_ms(by_path)} by path",
            by_name <= PREFILTER_MS and by_path <= PREFILTER_PATH_MS,
        )
    built = palette.get("built", [])
    unbuilt = palette.get("unbuilt", [])
    turns = _turns(palette)
    if turns:
        add(
            "Palette turn: every turn of palette work at 202,004 loaded names (keystrokes, "
            "1,000-character names, path queries, masks built and not built)",
            "max ≤ 16 ms, median ≤ 10 ms",
            f"max {fmt_ms(max(turns))}, median {fmt_ms(statistics.median(turns))} "
            f"(n {len(turns):,})",
            max(turns) <= TURN_MAX_MS and statistics.median(turns) <= TURN_MEDIAN_MS,
        )
    if built:
        firsts = [float(x) for r in built for x in r["firsts"]]
        add(
            "Palette first results after a keystroke: 202,004 loaded names, masks built "
            "(“temp”, “c00012” key by key)",
            "≤ 50 ms every keystroke",
            _med_max(firsts),
            bool(firsts) and max(firsts) <= FIRST_RESULTS_MS,
        )
        t_done = _values(built, "t_complete_ms")
        add(
            "Palette complete ranking of “t”, masks built",
            "≤ 250 ms (median)",
            _range_text(t_done),
            bool(t_done) and statistics.median(t_done) <= T_COMPLETE_MS,
        )
        masks_ms = _values(built, "masks_ms")
        add(
            "Palette masks complete after the first open (202,004 names, in turns)",
            "≤ 500 ms (median)",
            _range_text(masks_ms),
            bool(masks_ms) and statistics.median(masks_ms) <= MASKS_COMPLETE_MS,
        )
    if unbuilt:
        firsts = _values(unbuilt, "first_ms")
        completes = _values(unbuilt, "complete_ms")
        add(
            "Palette “t” typed at once after the first open (masks not built): first results; "
            "complete (8.2)",
            "≤ 50 ms every run; ≤ 750 ms (median)",
            f"{_range_text(firsts)}; {_range_text(completes)}",
            bool(firsts)
            and max(firsts) <= FIRST_RESULTS_MS
            and statistics.median(completes) <= UNBUILT_COMPLETE_MS,
        )


def _settings_targets(results: dict[str, PartData], add: Callable[..., None]) -> None:
    settings = _data(results, "settings")
    if not settings:
        return
    budget = settings.get("budget")
    if budget:
        set_ms = budget.get("set_total_ms", [])
        commit = budget.get("commit_ms", [])
        freed = budget.get("freed", [])
        add(
            "Budget change (`MemoryBudget.set_total`, UI thread): 2 GiB → 256 MiB with a full "
            "block cache",
            "≤ 50 ms (median; max reported)",
            f"{_med_max(set_ms)}; {statistics.median(freed) / MiB:,.1f} MiB trimmed"
            if freed
            else _med_max(set_ms),
            bool(set_ms) and statistics.median(set_ms) <= SET_TOTAL_MS,
        )
        add(
            "Budget commit in the dialog: Return on 256 MB to applied (same runs)",
            "≤ 50 ms (median)",
            _med_max(commit),
            bool(commit) and statistics.median(commit) <= SET_TOTAL_MS,
        )
        worker, gauge = budget.get("worker_follow_ms"), budget.get("gauge_follow_ms")
        share = "equal" if budget.get("worker_budget_ok") else "**differs**"
        add(
            "The worker's budget (PING) and the gauge follow the last change (F3)",
            "≤ 1 s; ≤ 1.2 s",
            f"{fmt_ms(worker)} (worker share {share}); {fmt_ms(gauge)}",
            worker is not None
            and gauge is not None
            and worker <= WORKER_FOLLOW_MS
            and gauge <= GAUGE_FOLLOW_MS
            and bool(budget.get("worker_budget_ok")),
        )
    moves = settings.get("move_ms")
    if moves:
        add(
            "Cache folder move: an empty cache, Return to “Moved.”",
            "≤ 500 ms (median)",
            _med_max(moves),
            statistics.median(moves) <= MOVE_MS,
        )
    clears = settings.get("clear")
    if clears:
        left = sum(int(c.get("files_left", 0)) for c in clears)
        add(
            "Clear Cache…: three committed 1 MiB files, the confirmation's button to “Cleared …”",
            "reported",
            _med_max(_values(clears, "ms")) + (f"; **{left} files left**" if left else ""),
            "reported" if not left else False,
        )


def _tables_targets(results: dict[str, PartData], add: Callable[..., None]) -> None:
    tables = _data(results, "tables")
    if not tables:
        return
    plans = tables.get("plan_ms", {})
    if plans:
        medians = {k: statistics.median(v) for k, v in plans.items() if v}
        worst = max(medians.items(), key=lambda kv: kv[1])
        add(
            f"Table plan: every pandas key of pandas_store.h5 ({len(medians)} keys), a fresh "
            "Slicer and file handle",
            "median ≤ 20 ms each",
            f"worst median {fmt_ms(worst[1])} (`{worst[0]}`); all keys "
            f"{fmt_ms(min(medians.values()))}–{fmt_ms(worst[1])}",
            worst[1] <= PLAN_MS,
        )
    for key, runs in tables.get("first_tiles", {}).items():
        firsts = _values(runs, "first_ms")
        add(
            f"Table first tiles: `{key}` (`show_dataset` of its target to the first tiles)",
            "≤ 300 ms (median)",
            f"{_range_text(firsts)}; viewport filled {_range_text(_values(runs, 'filled_ms'))}",
            bool(firsts)
            and len(firsts) == len(runs)
            and statistics.median(firsts) <= FIRST_TILES_MS,
        )


def _soak_targets(results: dict[str, PartData], add: Callable[..., None]) -> None:
    soak = _data(results, "soak")
    if not soak:
        return
    slope = soak.get("slope_mb_min")
    minutes = float(soak.get("minutes", 0.0))
    full = minutes >= SOAK_MINUTES
    measured = (
        f"{slope:+.2f} MB/min over {soak.get('seconds', 0) / 60:.1f} min "
        f"({len(soak.get('samples', []))} samples, {soak.get('cycles', 0)} cycles)"
        if slope is not None
        else "—"
    )
    ok: bool | str = (
        slope is not None and slope <= SOAK_SLOPE_MB_MIN and bool(soak.get("pid_unchanged"))
    )
    add(
        "Idle-worker question (3.10): the worker's RSS slope over the soak's searches and table "
        "plans",
        "≤ 1 MB per minute over 10 minutes (above: 11.3 #1 reopens)",
        measured if full else f"{measured}; a {minutes:g}-minute run",
        ok if full else "reported",
    )


def _heartbeats(results: dict[str, PartData]) -> list[tuple[str, dict[str, Any]]]:
    return [
        (str(label), dog)
        for part in ("search", "palette")
        for label, dog in _data(results, part).get("watchdog", [])
    ]


def _target_rows(results: dict[str, PartData]) -> list[str]:
    rows: list[str] = []

    def add(target: str, threshold: str, measured: str, ok: bool | str | None) -> None:
        rows.append(f"| {cell(target)} | {cell(threshold)} | {cell(measured)} | {_verdict(ok)} |")

    _search_targets(results, add)
    _palette_targets(results, add)
    _settings_targets(results, add)
    _tables_targets(results, add)
    _soak_targets(results, add)
    dogs = _heartbeats(results)
    if dogs:
        gaps = [d["max_gap_ms"] for _w, d in dogs]
        p99 = [d["p99_corrected_ms"] for _w, d in dogs]
        add(
            "UI heartbeat during this script's searches and palette typing (F1 and F2 assert it "
            "in their scenarios)",
            "max gap ≤ 100 ms, p99* ≤ 50 ms",
            f"{len(dogs)} windows: max gap {fmt_ms(max(gaps))}, worst p99* {fmt_ms(max(p99))}",
            max(gaps) <= GAP_LIMIT_MS and max(p99) <= P99C_LIMIT_MS,
        )
    return rows


# ------------------------------------------------------------------------------- sections
def _section_files(results: dict[str, PartData]) -> list[str]:
    files: dict[str, dict[str, Any]] = {}
    for r in results.values():
        for name, info in r.data.get("files", {}).items():
            files.setdefault(name, info)
    out: list[str] = []
    if files:
        lines = ["| File | Content | Size | Written in | Contract |", "|---|---|---|---|---|"]
        for name, info in files.items():
            spec = FILES[name]
            lines.append(
                f"| `{spec.filename}` | {cell(spec.description)} | {info['bytes']:,} B | "
                f"{info['seconds']:.1f} s | {cell(spec.contract)} |"
            )
        out += [
            (
                "Written by a child process (`h5py`) into the part's work folder and deleted "
                "when the part ends (13 L-4: only with 2 GiB free besides the file); the first "
                "generation in the run is shown."
            ),
            "\n".join(lines),
        ]
    for r in results.values():
        out += [f"* {cell(v)}." for k, v in r.facts.items() if k.startswith("skipped ")]
    return out or ["Not run."]


_FILE_LABELS: Final = {
    "old_style": "old-style 400,000 links",
    "dense": "dense 400,000 links",
    "zoo": "zoo.h5",
    "wide_group": "wide_group.h5",
    "pandas_store": "pandas_store.h5",
}


def _search_row(label: str, query: str, runs: Sequence[dict[str, Any]]) -> str:
    done = _done(runs)
    r0 = done[0] if done else {}
    fractions = [f for f in (skip_fractions(r) for r in done) if f is not None]
    stopped = f" ({r0['stopped']})" if r0.get("stopped") else ""
    skip = (
        f"{_pct(statistics.median(f[0] for f in fractions))} "
        f"({_pct(statistics.median(f[1] for f in fractions))})"
        if fractions
        else "—"
    )
    return (
        f"| {cell(label)} | {cell(query)} | {int(r0.get('links', 0)):,} | "
        f"{int(r0.get('groups', 0)):,} | {_range_text(_values(done, 'ui_ms'))} | "
        f"{_range_text(_values(done, 'worker_ms'))} | {_rate(_values(done, 'links_s'), '')} | "
        f"{int(statistics.median(_values(done, 'parts'))) if done else 0:,} | "
        f"{int(statistics.median(_values(done, 'steps'))) if _values(done, 'steps') else '—'} | "
        f"{skip} | {_range_text(_values(done, 'max_skip_ms'))} | "
        f"{int(r0.get('hits', 0)):,}{stopped} |"
    )


def _section_search(results: dict[str, PartData]) -> list[str]:
    search = _data(results, "search")
    if not search:
        return ["Not run."]
    out: list[str] = []
    rows = [
        (
            "| File | Query | Links | Groups | Search (UI) | In the worker | Links/s | Parts | "
            "Worker steps | Σ skips / walk time (/ walked time) | Largest skip | Matches |"
        ),
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for key, runs in search.get("throughput", {}).items():
        rows.append(_search_row(_FILE_LABELS.get(key, key), "(matches nothing)", runs))
    if search.get("b1"):
        rows.append(_search_row("old-style 400,000 links (B1)", QUERY_B1, search["b1"]))
    if search.get("cap"):
        rows.append(_search_row("wide_group.h5 (the cap)", QUERY_CAP, search["cap"]))
    out.append("\n".join(rows))
    walks = search.get("walk_inprocess", {})
    if walks:
        out.append(
            "\n".join(
                f"* In process, one `walk_step` without yields, {_FILE_LABELS.get(k, k)}: "
                f"{_rate([r['links'] / (r['ms'] / 1e3) for r in runs if r.get('ms')])} "
                f"({_range_text([r['ms'] for r in runs])} for {runs[0]['links']:,} links)."
                for k, runs in walks.items()
                if runs
            )
        )
    attrs = search.get("attrs", {})
    if attrs:
        rows = [
            (
                "| File | “a” matched against | Groups and objects | Matches | Search (UI) | "
                "Per group or object |"
            ),
            "|---|---|---|---|---|---|",
        ]
        for key, modes in attrs.items():
            for mode, runs in modes.items():
                done = _done(runs)
                r0 = done[0] if done else {}
                objects = int(r0.get("objects", 0)) + int(r0.get("groups", 0))
                ui_ms = _values(done, "ui_ms")
                per = (
                    f"{statistics.median(ui_ms) * 1e3 / objects:.1f} µs"
                    if ui_ms and objects
                    else "—"
                )
                rows.append(
                    f"| {_FILE_LABELS.get(key, key)} | {ATTR_LABELS.get(mode, mode)} | "
                    f"{objects:,} | {int(r0.get('hits', 0)):,} | {_range_text(ui_ms)} | {per} |"
                )
        out += [
            (
                "Attribute matching (opt-in, 5-10 times slower [SR2]): the same query against "
                "names only, also attribute names, and also fixed-length text values of at most "
                "4,096 bytes; per object is the search's median over its objects."
            ),
            "\n".join(rows),
        ]
    facts = results["search"].facts if "search" in results else {}
    lines = [
        f"* {label}: {facts[key]}."
        for key, label in (
            ("worker start hook", "The worker's start hook (PING)"),
            ("worker Qt modules", "Qt modules in the worker after the part (PING)"),
            ("worker pid unchanged", "Worker pid unchanged through the part"),
        )
        if key in facts
    ]
    if lines:
        out.append("\n".join(lines))
    return out


def _section_cancel(results: dict[str, PartData]) -> list[str]:
    search = _data(results, "search")
    cancel, pages = search.get("cancel", {}), search.get("page", {})
    if not cancel and not pages:
        return ["Not run."]
    out: list[str] = []
    if cancel:
        rows = [
            "| File | Cancel at | Cancel → `Cancelled` (median) | Max | n | Ended first | Where |",
            "|---|---|---|---|---|---|---|",
        ]
        for key, points in cancel.items():
            for point, runs in points.items():
                ms = _cancelled(runs)
                first = sum(1 for r in runs if r.get("outcome") == "finished first")
                other = sorted({str(r["outcome"]) for r in runs} - {"cancelled", "finished first"})
                where = next((r.get("current") for r in reversed(runs) if r.get("current")), "")
                rows.append(
                    f"| {_FILE_LABELS.get(key, key)} | {point} | "
                    f"{fmt_ms(statistics.median(ms)) if ms else '—'} | "
                    f"{fmt_ms(max(ms)) if ms else '—'} | {len(ms)} | {first} | "
                    f"{cell(where) or '—'}{' (' + ', '.join(other) + ')' if other else ''} |"
                )
        out.append("\n".join(rows))
    if pages:
        rows = [
            (
                "| File searched | `PAGE` of `/wide` sent → answered | Pages | Names per page | "
                "Search still running at the answer | Where |"
            ),
            "|---|---|---|---|---|---|",
        ]
        for key, runs in pages.items():
            answered = [r for r in runs if r.get("outcome") == "answered"]
            where = ", ".join(sorted({str(r.get("current")) for r in answered}))
            rows.append(
                f"| {_FILE_LABELS.get(key, key)} | {_med_max(_answered(runs))} | "
                f"{len(answered)} of {len(runs)} | "
                f"{', '.join(sorted({_int(r.get('names')) for r in answered})) or '—'} | "
                f"{sum(1 for r in answered if r.get('search_after_page'))} of {len(answered)} | "
                f"{cell(where[:200]) or '—'} |"
            )
        out.append("\n".join(rows))
    return out


def _section_palette(results: dict[str, PartData]) -> list[str]:
    palette = _data(results, "palette")
    if not palette:
        return ["Not run."]
    out: list[str] = []
    lines = []
    if palette.get("masks_4096_ms"):
        lines.append(
            f"* Masks of 4,096 of PL1's names (`fuzzy.masks_of`, {MASK_BATCHES} batches per "
            f"run): {_med_max(palette['masks_4096_ms'])}."
        )
    arena = palette.get("arena")
    if arena:
        lines.append(
            f"* Arena: {arena['names']:,} masks in {arena['nodes']:,} nodes; prefilter "
            "(`MaskArena.candidates`) per query, median of "
            f"{PREFILTER_REPEATS} × runs calls:"
        )
    out.append("\n".join(lines))
    pre = palette.get("prefilter_ms", {})
    if pre.get("name"):
        rows = ["| Query | By name | By path (“/” + query) |", "|---|---|---|"]
        for q, times in pre["name"].items():
            path = pre.get("path", {}).get(q, [])
            rows.append(f"| “{cell(q)}” | {_med_max(times)} | {_med_max(path)} |")
        out.append("\n".join(rows))
    tree = palette.get("tree")
    if tree:
        out.append(
            f"* The tree loaded {tree['loaded']:,} names (expected {PALETTE_LOADED:,}) in "
            f"{fmt_ms(tree['load_ms'])} (real pages from the I/O thread and the worker)."
        )
    built = palette.get("built", [])
    if built:
        rows = [
            (
                "| Run | Masks complete | First results per key (max) | “t” complete | “temp” | "
                "“c00012” | “long” (first, complete) | “/long/long” | “/g” | Turns (max, median) |"
            ),
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        for i, r in enumerate(built, 1):
            long = r.get("long", {})

            def pair(q: str, long: dict[str, Any] = long) -> str:
                v = long.get(q)
                return f"{fmt_ms(v[0])}, {fmt_ms(v[1])}" if v else "—"

            turns = r.get("turns") or [math.nan]
            rows.append(
                f"| {i} | {fmt_ms(r['masks_ms'])} | {fmt_ms(max(r['firsts']))} | "
                f"{fmt_ms(r.get('t_complete_ms'))} | {fmt_ms(r['completes'].get('temp'))} | "
                f"{fmt_ms(r['completes'].get('c00012'))} | {pair('long')} | "
                f"{pair('/long/long')} | {pair('/g')} | "
                f"{fmt_ms(max(turns))}, {fmt_ms(statistics.median(turns))} |"
            )
        out += [
            (
                "A first open, masks built in turns; then keystrokes, each key timed to the first "
                "results and to the end of its ranking; then 1,000-character names and path "
                "queries retyped at once."
            ),
            "\n".join(rows),
        ]
    unbuilt = palette.get("unbuilt", [])
    if unbuilt:
        turns = [float(t) for r in unbuilt for t in r["turns"]]
        out.append(
            f"* “t” typed at once after a first open (masks built inside the ranking): first "
            f"results {_range_text(_values(unbuilt, 'first_ms'))}, complete "
            f"{_range_text(_values(unbuilt, 'complete_ms'))}, turns {_med_max(turns)}; masks "
            f"complete at the end in {sum(1 for r in unbuilt if r.get('masks_complete'))} of "
            f"{len(unbuilt)} runs."
        )
    return out


def _section_settings(results: dict[str, PartData]) -> list[str]:
    settings = _data(results, "settings")
    if not settings:
        return ["Not run."]
    out: list[str] = []
    budget = settings.get("budget")
    if budget:
        equal = "equals" if budget.get("worker_budget_ok") else "differs from"
        filled = budget.get("filled", [])
        freed = budget.get("freed", [])
        out.append(
            "\n".join(
                [
                    "* The I/O thread's block cache filled to its limit at 2 GiB "
                    f"({budget.get('block_limit_hi', 0) / MiB:,.1f} MiB) with touched 1 MiB "
                    f"blocks: {statistics.median(filled) / MiB:,.1f} MiB per run."
                    if filled
                    else "* The block cache was not filled.",
                    f"* Return on 256 MB: `set_total` {_med_max(budget.get('set_total_ms', []))}"
                    f", the whole commit {_med_max(budget.get('commit_ms', []))}; the cache "
                    f"trimmed by {statistics.median(freed) / MiB:,.1f} MiB to its "
                    f"{budget.get('block_limit_lo', 0) / MiB:,.1f} MiB limit."
                    if freed
                    else "* No trim measured.",
                    (
                        "* After the last change: the worker's PING "
                        f"{fmt_ms(budget.get('worker_follow_ms'))} (its budget {equal} the worker "
                        f"share), the gauge's bridge {fmt_ms(budget.get('gauge_follow_ms'))}."
                    ),
                ]
            )
        )
    if settings.get("move_ms"):
        out.append(
            f"* Cache folder moves between empty folders, Return to “Moved.”: "
            f"{_med_max(settings['move_ms'])}."
        )
    clears = settings.get("clear", [])
    if clears:
        texts = sorted({str(c.get("text")).rstrip(".") for c in clears})
        out.append(
            f"* Clear Cache… with three committed 1 MiB files, the button to “Cleared …”: "
            f"{_med_max(_values(clears, 'ms'))}; files left "
            f"{sum(int(c.get('files_left', 0)) for c in clears)}; shown: "
            f"{cell('; '.join(texts))}."
        )
    facts = results["settings"].facts if "settings" in results else {}
    out += [f"* {cell(v)}." for k, v in facts.items() if k.startswith("skipped ")]
    return out or ["No data."]


def _section_tables(results: dict[str, PartData]) -> list[str]:
    tables = _data(results, "tables")
    if not tables:
        return ["Not run."]
    out: list[str] = []
    plans, facts = tables.get("plan_ms", {}), tables.get("plans", {})
    if plans:
        rows = [
            "| Key | Plan | Rows | Columns | Sources | Plan time |",
            "|---|---|---|---|---|---|",
        ]
        for key, times in plans.items():
            f = facts.get(key, {})
            kind = f.get("kind") or f"refused: {f.get('refused', '?')}"
            rows.append(
                f"| `{key}` | {cell(kind)} | {_int(f.get('rows'))} | {_int(f.get('columns'))} | "
                f"{_int(f.get('sources'))} | {_range_text(times)} |"
            )
        out += [
            (
                "`Slicer.table_plan` of every pandas key on a fresh `Slicer` and file handle per "
                "run (attributes, children, label datasets through `Slicer.read`, the sources' "
                "NodeInfos and the synthetic NodeInfos)."
            ),
            "\n".join(rows),
        ]
    tiles = tables.get("first_tiles", {})
    if tiles:
        rows = [
            "| Table | First tiles | Viewport filled | Rows × columns | Phase |",
            "|---|---|---|---|---|",
        ]
        for key, runs in tiles.items():
            r0 = runs[0] if runs else {}
            phases = ", ".join(sorted({str(r.get("phase")) for r in runs}))
            rows.append(
                f"| `{key}` | {_range_text(_values(runs, 'first_ms'))} | "
                f"{_range_text(_values(runs, 'filled_ms'))} | {r0.get('rows', 0):,} × "
                f"{r0.get('columns', 0):,} | {phases} |"
            )
        out += [
            (
                "`GridPanel.show_dataset` of the table target to the first `tilesReady` of it and "
                "to the viewport filled, the file's block caches dropped first; the plan is cached "
                "by a warm-up show before the runs."
            ),
            "\n".join(rows),
        ]
    reads = tables.get("read", {})
    if reads:
        rows = [
            "| Table | Rows | Sources | Table read | Raw sources | Table / raw |",
            "|---|---|---|---|---|---|",
        ]
        for key, runs in reads.items():
            t_rate = [r["table_bytes"] / 1e6 / (r["table_ms"] / 1e3) for r in runs if r["table_ms"]]
            r_rate = [r["raw_bytes"] / 1e6 / (r["raw_ms"] / 1e3) for r in runs if r["raw_ms"]]
            ratio = [r["table_ms"] / r["raw_ms"] for r in runs if r["raw_ms"]]
            r0 = runs[0] if runs else {}
            rows.append(
                f"| `{key}` | {r0.get('rows', 0):,} | {r0.get('sources', 0)} | "
                f"{_rate(t_rate, 'MB/s')} | {_rate(r_rate, 'MB/s')} | "
                f"{statistics.median(ratio):.2f} × the time |"
                if ratio
                else f"| `{key}` | — | — | — | — | — |"
            )
        out += [
            (
                f"`Slicer.read` of the whole table (every column, `use_cache=False`) against each "
                f"source dataset read whole, {READ_REPEATS} times per run; MB of output per second."
            ),
            "\n".join(rows),
        ]
    return out


def _section_soak(results: dict[str, PartData]) -> list[str]:
    soak = _data(results, "soak")
    if not soak:
        return ["Not run (`--only soak`; the final gate runs it once for 10 minutes, 3.10)."]
    samples = soak.get("samples", [])
    rss = [s[1] for s in samples]
    slope = soak.get("slope_mb_min")
    return [
        "\n".join(
            [
                (
                    f"* {soak.get('seconds', 0) / 60:.1f} minutes ({soak.get('minutes', 0):g} "
                    f"asked): {soak.get('cycles', 0):,} cycles, {soak.get('searches', 0):,} "
                    f"searches ({soak.get('search_failures', 0)} failed), "
                    f"{soak.get('plans', 0):,} table cells read ({soak.get('plan_errors', 0)} "
                    "answered with an error, as `/variants/empty_fixed`'s row 0 must be)."
                ),
                f"* Worker RSS: {fmt_mb(soak.get('rss_before_warmup'))} before the warm-up "
                f"cycle, then first {fmt_mb(rss[0]) if rss else '—'}, last "
                f"{fmt_mb(rss[-1]) if rss else '—'}, max {fmt_mb(max(rss)) if rss else '—'} "
                f"({len(samples)} samples every {SOAK_SAMPLE_S} s); least-squares slope "
                + (f"{slope:+.3f} MB per minute." if slope is not None else "—.")
                + f" Worker pid unchanged: {'yes' if soak.get('pid_unchanged') else 'no'}.",
            ]
        )
    ]


def _section_parts(results: dict[str, PartData]) -> list[str]:
    lines = [
        (
            "| Part | Process peak RSS | Wall time | Swap before → after | Load before → after "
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
        TITLE,
        (
            f"Generated by `scripts/measure_m5b.py` on {machine.date} in "
            f"{machine.seconds / 60:.0f} min; regenerate with `MallocLargeCache=0 uv run python "
            "scripts/measure_m5b.py` (`--only soak` adds the 10-minute soak). The script rewrites "
            "only this generated part, between its two marker comments; the Milestone 1-5a "
            "sections above and the hand-written *Milestone 5b notes* after the end marker are "
            "kept. Every number in this generated part was measured by that script."
        ),
        "## Milestone 5b machine",
        "\n".join(
            [
                ln.replace("PySide6-Essentials", f"Qt {qt}, PySide6-Essentials")
                for ln in machine.lines
            ]
            + (
                [f"* Swap: {next(iter(swaps))}, before the run and after every part."]
                if len(swaps) == 1
                else [f"* Swap {moment}: {reading}." for moment, reading in machine.swap]
            )
        ),
        "## Milestone 5b method",
        METHOD.format(runs=args.runs),
        "## Milestone 5b targets",
        "| Target (contract 8.4) | Threshold (strict, local) | Measured | Result |\n"
        "|---|---|---|---|\n" + "\n".join(_target_rows(results)),
        "## Milestone 5b measurement files",
        *_section_files(results),
        "## Whole-file search",
        *_section_search(results),
        "## Search cancel and a tree page during a search",
        *_section_cancel(results),
        "## Command palette",
        *_section_palette(results),
        "## Settings",
        *_section_settings(results),
        "## pandas tables",
        *_section_tables(results),
        "## Idle-worker soak",
        *_section_soak(results),
        "## Milestone 5b parts",
        (
            "Each part's process (wall time, its own peak RSS; the generators are separate "
            "processes, and so is the worker), and the machine around it."
        ),
        *_section_parts(results),
    ]
    errors = [(part, e) for part, r in results.items() for e in r.errors]
    if errors:
        out.append("## Errors in this Milestone 5b run")
        out.append("\n".join(f"* `{part}`: {cell(e[-600:])}" for part, e in errors))
    else:
        out.append("No part logged an ERROR record from a `tinyh5` logger.")
    return "\n\n".join(x for x in out if x) + "\n"


def write_section(doc: Path, section: str) -> None:
    """Replace the generated Milestone 5b section of ``doc`` (between this script's markers),
    keeping everything else; without the markers the block goes after Milestone 5a's end
    marker and Milestone 5a's notes (before the next level-1 heading or marker after them), or
    at the end of the file."""
    text = doc.read_text("utf-8") if doc.exists() else ""
    block = f"{BEGIN_MARK}\n\n{section.strip()}\n\n{END_MARK}"
    if BEGIN_MARK in text and END_MARK in text:
        head, rest = text.split(BEGIN_MARK, 1)
        _old, tail = rest.split(END_MARK, 1)
        text = head + block + tail
    else:
        at = len(text)
        if M5A_END_MARK in text:
            start = text.index(M5A_END_MARK) + len(M5A_END_MARK)
            notes = text.find(M5A_NOTES_HEADING, start)
            scan = notes + len(M5A_NOTES_HEADING) if notes >= 0 else start
            for marker in ("\n# ", "\n<!-- "):
                found = text.find(marker, scan)
                if found >= 0:
                    at = min(at, found + 1)
        head, tail = text[:at].rstrip("\n"), text[at:]
        text = (head + "\n\n" if head else "") + block + "\n" + ("\n" + tail if tail else "")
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
