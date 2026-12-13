"""Measure TinyH5's Milestone 1 core latencies on the generated fixtures and write them, with
the machine description and the method, to ``docs/PERFORMANCE.md``.

    uv run python scripts/measure_m1.py                      # fixtures/, ci profile
    uv run python scripts/measure_m1.py --generate-full-wide /tmp/full_wide

Every number is the median of ``--runs`` runs timed with :func:`time.perf_counter`. *Cold*
means a fresh :class:`~tinyh5.core.filehandle.LocalH5File` with a new memory budget, a new
:class:`~tinyh5.core.slicer.Slicer` and a new block cache, so HDF5's metadata and chunk caches
and TinyH5's caches start empty (the operating system's page cache is not dropped: that needs
root). *Warm* repeats the same operation right after it on the same handle and caches.

``--generate-full-wide DIR`` additionally generates the full-profile ``wide_group.h5``
(2,000,000 links) into ``DIR`` with ``scripts/make_fixtures.py`` if the volume has at least
``--min-free-gb`` free, measures it and deletes ``DIR`` again (``DIR`` must not exist
beforehand); without enough space the report records the skip and the free space measured.
``--full-wide DIR`` measures an existing full-profile directory and leaves it alone; the report
says whether its manifest entry was written by the current generator code.

Unless --skip-sweeps is given, three sweeps follow (PROMPT.md section 9: benchmarks live with
the project): the block-size target over big_table and huge_sparse viewports and scans; a
300-source virtual dataset read in groups of 1 to 300 source files (HDF5 alone and through the
Slicer), one-row reads and the description of 1,024 mappings; and the chunk-cache cap divisor,
the pool size and the filehandle chunk-cache constants. Their files are written to a
temporary folder and deleted.

No fixture stores data near row 10**10 (``huge_contig``'s datasets are unallocated, so reads
there return fill values without data I/O), so the script also writes ``/tail``, a 10**10-row
chunked dataset with only its last chunk stored, to a temporary file, reads its last rows and
deletes it.

The report is rewritten on every run except for a hand-written ``## Notes`` section at its end
and everything above the report's title (``measure_m6.py``'s generated summary block and the
hand-written *Milestones 1-5 in brief* at the top of ``docs/PERFORMANCE.md``), which are kept
byte for byte. ``--no-write`` prints the kept head before the report it would write.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

import h5py
import hdf5plugin
import numpy as np
from fixturegen.common import generator_hash

from tinyh5.core import filehandle as filehandle_module
from tinyh5.core import slicer as slicer_module
from tinyh5.core.blockcache import ENTRY_OVERHEAD, BlockCache, BlockKey
from tinyh5.core.budget import HDF5_CACHES, READ_SCRATCH, MemoryBudget
from tinyh5.core.filehandle import MAX_OPEN_DATASETS, DatasetPool, LocalH5File, open_file
from tinyh5.core.nodeinfo import child_links, count_children, inspect_node
from tinyh5.core.selection import BLOCK_TARGET_BYTES, Selection
from tinyh5.core.slicer import ReadRequest, Slicer
from tinyh5.core.sysmem import physical_ram_bytes
from tinyh5.core.util import GiB, KiB, MiB, fmt_bytes, open_file_count

REPO_ROOT: Final = Path(__file__).resolve().parents[1]
MAKE_FIXTURES: Final = REPO_ROOT / "scripts" / "make_fixtures.py"
DEFAULT_DOC: Final = REPO_ROOT / "docs" / "PERFORMANCE.md"
#: Links per tree page (PROMPT.md 4.2: pages of about 1,000).
PAGE: Final = 1000
#: A grid viewport: rows x columns visible at once.
VIEW_ROWS: Final = 100
VIEW_COLS: Final = 20
#: Tree rows visible at once (NodeInfo is fetched for these).
SCREEN_ROWS: Final = 50
#: big_table reads: rows and fields.
TABLE_ROWS: Final = 1000
TABLE_FIELDS: Final = ("id", "value", "note")
#: ``/tail``: stored data at row 10**10 - 1, written by this script (rows, chunk rows, fill).
TAIL_ROWS: Final = 10**10
TAIL_CHUNK: Final = 125_000  # 1 MB of float64; divides TAIL_ROWS, so the last chunk is whole
TAIL_FILL: Final = -1.0
#: Longest the full-profile wide_group generation may take.
GENERATE_TIMEOUT_S: Final = 3 * 3600
#: The report's first line; everything above its first occurrence is kept (contract M6 4.11).
TITLE: Final = "# TinyH5 performance (Milestone 1: core layer)"
#: A hand-written section of the report that regeneration keeps (everything from this heading).
NOTES_HEADING: Final = "## Notes"
#: BlockCache.get calls per timed batch.
CACHE_GETS: Final = 100_000
#: The file of each fixture whose open and root listing is measured.
ROOT_FILES: Final = {
    "zoo": "zoo.h5",
    "wide_group": "wide_group.h5",
    "huge_sparse": "huge_sparse.h5",
    "huge_contig": "huge_contig.h5",
    "big_table": "big_table.h5",
    "pandas_store": "pandas_store.h5",
    "bad": "bad_truncated.h5",
}

#: PROMPT.md section 7 targets, in milliseconds.
OPEN_TARGET_MS: Final = 1000.0
PAGE_TARGET_MS: Final = 300.0
GRID_TARGET_MS: Final = 150.0
JUMP_TARGET_MS: Final = 300.0


# ------------------------------------------------------------------------------ records
@dataclass
class Row:
    """One measured action."""

    action: str
    fixture: str
    target_ms: float | None
    target_text: str
    cold: list[float] = field(default_factory=list)  # seconds
    warm: list[float] = field(default_factory=list)
    scratch_peak: int | None = None  # bytes in read_scratch (max over runs)
    skipped: str | None = None

    @property
    def cold_ms(self) -> float | None:
        return statistics.median(self.cold) * 1e3 if self.cold else None

    @property
    def warm_ms(self) -> float | None:
        return statistics.median(self.warm) * 1e3 if self.warm else None

    def verdict(self) -> str:
        if self.skipped is not None:
            return "skipped"
        cold = self.cold_ms
        if self.target_ms is None or cold is None:
            return "n/a"
        return "meets" if cold < self.target_ms else "**misses**"


@dataclass
class Report:
    rows: list[Row] = field(default_factory=list)
    full_rows: list[Row] = field(default_factory=list)
    full_note: str = "Not measured in this run (pass --generate-full-wide DIR)."
    scratch_peak: int = 0
    budget_total: int = 0
    cache_get_ns: float | None = None
    rss_baseline: int | None = None
    rss_peak: int | None = None
    load_average: float | None = None  # 1-minute load average when the run started
    sections: list[Section] = field(default_factory=list)  # block size, VDS, pool sweeps
    sweep_rss: dict[str, int] = field(default_factory=dict)  # peak RSS of each sweep's process


@dataclass
class Session:
    budget: MemoryBudget
    slicer: Slicer
    handle: LocalH5File


class Measurer:
    """Runs cold/warm measurements and tracks the read_scratch peak."""

    def __init__(self, runs: int, report: Report) -> None:
        self.runs = runs
        self.report = report

    @contextmanager
    def session(self, path: Path) -> Iterator[Session]:
        budget = MemoryBudget()
        slicer = Slicer(budget)
        handle = open_file(path, budget)
        try:
            yield Session(budget, slicer, handle)
        finally:
            handle.close()
            slicer.cache.close()
            self.report.budget_total = budget.total
            self.report.scratch_peak = max(self.report.scratch_peak, budget.peak(READ_SCRATCH))

    def cold_warm(self, row: Row, path: Path, op: Callable[[Session], object]) -> Row:
        """Per run: a fresh session, ``op`` timed cold, then timed again warm."""
        peak = 0
        for _ in range(self.runs):
            with self.session(path) as s:
                s.budget.reset_peaks()
                started = time.perf_counter()
                op(s)
                row.cold.append(time.perf_counter() - started)
                peak = max(peak, s.budget.peak(READ_SCRATCH))
                started = time.perf_counter()
                op(s)
                row.warm.append(time.perf_counter() - started)
        row.scratch_peak = peak
        return self._done(row)

    def cold_with_open(self, row: Row, path: Path, op: Callable[[Session], object]) -> Row:
        """Per run: open + ``op`` timed together (cold), then ``op`` alone again (warm)."""
        for _ in range(self.runs):
            budget = MemoryBudget()
            slicer = Slicer(budget)
            started = time.perf_counter()
            handle = open_file(path, budget)
            s = Session(budget, slicer, handle)
            try:
                op(s)
                row.cold.append(time.perf_counter() - started)
                started = time.perf_counter()
                op(s)
                row.warm.append(time.perf_counter() - started)
            finally:
                handle.close()
                slicer.cache.close()
        return self._done(row)

    @staticmethod
    def _done(row: Row) -> Row:
        print(f"  {row.action}: cold {fmt_ms(row.cold_ms)}, warm {fmt_ms(row.warm_ms)}", flush=True)
        return row


# ------------------------------------------------------------------------------ operations
def root_rows(s: Session) -> int:
    """What the tree needs to show the root: its child count, the first page of links and a
    NodeInfo (icon, badge, size) per listed row."""
    total = count_children(s.handle, "/")
    links = child_links(s.handle, "/", 0, PAGE)
    for link in links:
        inspect_node(s.handle, "/" + link.name)
    return total


def page_op(group: str, start: int) -> Callable[[Session], object]:
    def op(s: Session) -> object:
        links = child_links(s.handle, group, start, PAGE)
        if not links:
            raise RuntimeError(f"no links at {start} in {group}")
        return links

    return op


def page_rows_op(group: str, rows: int) -> Callable[[Session], object]:
    """The first page of links, then a NodeInfo for each of its first ``rows`` links."""

    def op(s: Session) -> object:
        links = child_links(s.handle, group, 0, PAGE)
        prefix = group.rstrip("/") + "/"
        return [inspect_node(s.handle, prefix + link.name) for link in links[:rows]]

    return op


def count_op(group: str) -> Callable[[Session], object]:
    return lambda s: count_children(s.handle, group)


def inspect_op(path: str) -> Callable[[Session], object]:
    return lambda s: inspect_node(s.handle, path)


def read_op(
    path: str, selection: Selection, fields: tuple[str, ...] | None = None
) -> Callable[[Session], object]:
    def op(s: Session) -> object:
        with s.slicer.read(s.handle, ReadRequest(path, selection, fields=fields)) as result:
            if result.array.size == 0:
                raise RuntimeError(f"empty read of {path}")
            return result.array.shape

    return op


def cache_get_ns(runs: int) -> float:
    """Median nanoseconds of one BlockCache.get hit (a 2 MiB block resident in the cache)."""
    budget = MemoryBudget()
    cache = BlockCache(budget, entry_overhead=ENTRY_OVERHEAD)
    try:
        key = BlockKey("file", "/x", (0, 0), (512, 512), None, repr(np.dtype("<f8")), 0)
        if not cache.put(key, np.zeros((512, 512), dtype="<f8")):
            raise RuntimeError("the block cache rejected a 2 MiB block")
        samples = []
        for _ in range(runs):
            started = time.perf_counter()
            for _ in range(CACHE_GETS):
                cache.get(key)
            samples.append((time.perf_counter() - started) / CACHE_GETS)
        return statistics.median(samples) * 1e9
    finally:
        cache.close()


# ------------------------------------------------------------------------------ fixtures
class Fixtures:
    def __init__(self, root: Path) -> None:
        self.root = root
        manifest = root / "manifest.json"
        data: dict[str, Any] = json.loads(manifest.read_text("utf-8")) if manifest.exists() else {}
        self.entries: dict[str, dict[str, Any]] = data.get("fixtures", {})

    def available(self, name: str, filename: str) -> bool:
        entry = self.entries.get(name)
        return (
            entry is not None
            and filename in entry.get("files", [])
            and (self.root / filename).exists()
        )

    def info(self, name: str) -> dict[str, Any]:
        info: dict[str, Any] = self.entries[name]["info"]
        return info

    def profile(self, name: str) -> str:
        return str(self.entries[name].get("profile", "?"))

    def label(self, name: str, extra: str = "") -> str:
        text = f"{name} ({self.profile(name)}"
        return f"{text}, {extra})" if extra else f"{text})"


def skipped(action: str, fixture: str, target_ms: float | None, target: str, why: str) -> Row:
    return Row(action, fixture, target_ms, target, skipped=why)


def measure_roots(m: Measurer, fx: Fixtures) -> list[Row]:
    rows = []
    for name, filename in ROOT_FILES.items():
        action = f"Open `{filename}` + root rows"
        target = "< 1 s (§7 open + show root)"
        if not fx.available(name, filename):
            rows.append(skipped(action, name, OPEN_TARGET_MS, target, "fixture not generated"))
            continue
        row = Row(action, fx.label(name), OPEN_TARGET_MS, target)
        rows.append(m.cold_with_open(row, fx.root / filename, root_rows))
    return rows


def measure_wide(m: Measurer, fx: Fixtures, *, full: bool = False) -> list[Row]:
    """Paging, counting and row metadata of the wide group; the deep leaf (ci profile only).
    NodeInfo of a whole page (1,000 lookups by name) is measured on the ci profile only: in
    the 2,000,004-link group one lookup costs about 29 ms (docs/PERFORMANCE.md, full profile:
    inspect_node of one child, 29.6 ms cold, 27.9 ms warm), so a screenful of
    :data:`SCREEN_ROWS` rows is measured on both."""
    name = "wide_group"
    if not fx.available(name, "wide_group.h5"):
        why = "fixture not generated"
        return [skipped("wide_group pages", name, PAGE_TARGET_MS, "< 300 ms", why)]
    info = fx.info(name)
    path = fx.root / "wide_group.h5"
    group, total = str(info["group"]), int(info["children"])
    label = fx.label(name, f"{total:,} links")
    page_target = "< 300 ms (§7 expand 2M-child group)"
    child = f"{group}/{info['first_name']}"
    plan: list[tuple[Row, Callable[[Session], object]]] = [
        (
            Row(f"`{group}` first page ({PAGE:,} links)", label, PAGE_TARGET_MS, page_target),
            page_op(group, 0),
        ),
        (Row(f"`{group}` last page", label, None, "none"), page_op(group, max(0, total - PAGE))),
        (
            Row(f"`{group}` count_children", label, None, "none (runs apart from the first page)"),
            count_op(group),
        ),
        (Row(f"inspect_node of `{group}` (its tree row)", label, None, "none"), inspect_op(group)),
        (
            Row(f"inspect_node of one child (`{child}`)", label, None, "none"),
            inspect_op(child),
        ),
        (
            Row(
                f"`{group}` first page + NodeInfo of {SCREEN_ROWS} rows (one screen)",
                label,
                None,
                "none (M2 design input: badges of visible rows)",
            ),
            page_rows_op(group, SCREEN_ROWS),
        ),
    ]
    if not full:
        leaf, depth = str(info["leaf"]), int(info["depth"])
        plan += [
            (
                Row(
                    f"`{group}` first page + NodeInfo of all {PAGE:,} rows",
                    label,
                    None,
                    "none (the M2 tree fetches badges for visible rows)",
                ),
                page_rows_op(group, PAGE),
            ),
            (
                Row(f"inspect_node of the {depth:,}-deep leaf", label, None, "none (§6)"),
                inspect_op(leaf),
            ),
            (Row(f"Read the {depth:,}-deep leaf (scalar)", label, None, "none"), read_op(leaf, ())),
        ]
    rows = []
    if full:
        open_row = Row("Open `wide_group.h5` + root rows", label, OPEN_TARGET_MS, "< 1 s (§7)")
        rows.append(m.cold_with_open(open_row, path, root_rows))
    rows += [m.cold_warm(row, path, op) for row, op in plan]
    return rows


def measure_sparse(m: Measurer, fx: Fixtures) -> list[Row]:
    name = "huge_sparse"
    if not fx.available(name, "huge_sparse.h5"):
        return [
            skipped("huge_sparse reads", name, GRID_TARGET_MS, "< 150 ms", "fixture not generated")
        ]
    info = fx.info(name)["sparse"]
    path = fx.root / "huge_sparse.h5"
    rows_n, cols_n = (int(n) for n in info["shape"])
    crow, ccol = (int(n) for n in info["chunks"])
    written = {(int(i), int(j)) for i, j in info["written_chunks"]}
    middle = (rows_n // crow // 2, cols_n // ccol // 2)
    chunk = middle if middle in written else sorted(written)[-1]
    unwritten = (middle[0] - 212, middle[1] - 34)
    while unwritten in written:
        unwritten = (unwritten[0] + 1, unwritten[1])

    def view(ci: int, cj: int) -> Selection:
        r, c = ci * crow, cj * ccol
        return (slice(r, r + VIEW_ROWS), slice(c, c + VIEW_COLS))

    label = fx.label(name, f"{rows_n:,}×{cols_n:,} f8, {int(info['logical_bytes']) / 1e12:.2f} TB")
    grid = "< 150 ms (§7 grid cells, M3; core read only)"
    v = f"{VIEW_ROWS}×{VIEW_COLS} viewport"
    return [
        m.cold_warm(
            Row(f"`/sparse` {v} in written chunk {chunk}", label, GRID_TARGET_MS, grid),
            path,
            read_op(info["path"], view(*chunk)),
        ),
        m.cold_warm(
            Row(
                f"`/sparse` {v} in unwritten chunk {unwritten} (fill)", label, GRID_TARGET_MS, grid
            ),
            path,
            read_op(info["path"], view(*unwritten)),
        ),
        m.cold_warm(
            Row(
                f"`/sparse` {v} ending at the last row ({rows_n - 1:,})",
                label,
                JUMP_TARGET_MS,
                "< 300 ms (§7 jump to last row)",
            ),
            path,
            read_op(info["path"], (slice(max(0, rows_n - VIEW_ROWS), rows_n), slice(0, VIEW_COLS))),
        ),
    ]


def measure_contig(m: Measurer, fx: Fixtures) -> list[Row]:
    name = "huge_contig"
    if not fx.available(name, "huge_contig.h5"):
        return [
            skipped("huge_contig reads", name, JUMP_TARGET_MS, "< 300 ms", "fixture not generated")
        ]
    info = fx.info(name)
    path = fx.root / "huge_contig.h5"
    one = info["contig_200g"]
    (n,) = (int(x) for x in one["shape"])
    two = info["contig_2d_400g"]
    rows_n, _ = (int(x) for x in two["shape"])
    jump = "< 300 ms (§7 jump to row 10¹⁰ − 1)"
    return [
        m.cold_warm(
            Row(
                f"`{one['path']}` last {VIEW_ROWS} elements (index {n - 1:,}){no_io(one)}",
                fx.label(name, f"{n:,} f8, 215 GB logical, {stored_text(one)}"),
                JUMP_TARGET_MS,
                jump,
            ),
            path,
            read_op(one["path"], (slice(max(0, n - VIEW_ROWS), n),)),
        ),
        m.cold_warm(
            Row(
                f"`{two['path']}` {VIEW_ROWS}×{VIEW_COLS} viewport ending at the last row"
                f"{no_io(two)}",
                fx.label(name, f"1e6×5e4 f8, 400 GB logical, {stored_text(two)}"),
                JUMP_TARGET_MS,
                jump,
            ),
            path,
            read_op(two["path"], (slice(max(0, rows_n - VIEW_ROWS), rows_n), slice(0, VIEW_COLS))),
        ),
    ]


def stored_text(record: dict[str, Any]) -> str:
    """How much of a dataset the generator recorded as stored on disk."""
    stored = int(record.get("storage_bytes", -1))
    return "storage not recorded" if stored < 0 else f"{fmt_bytes(stored)} stored"


def no_io(record: dict[str, Any]) -> str:
    """An action suffix for a dataset with no stored bytes: HDF5 returns its fill value."""
    return ", unallocated: fill values, no data I/O" if record.get("storage_bytes") == 0 else ""


def write_stored_tail(path: Path) -> int:
    """Write ``/tail`` to a new file at ``path``: :data:`TAIL_ROWS` float64 rows in gzip chunks of
    :data:`TAIL_CHUNK` rows, only the last chunk written (values 0 to TAIL_CHUNK - 1). Returns
    the bytes stored."""
    with h5py.File(path, "w") as f:
        dset = f.create_dataset(
            "tail",
            shape=(TAIL_ROWS,),
            dtype="<f8",
            chunks=(TAIL_CHUNK,),
            compression="gzip",
            compression_opts=1,
            shuffle=True,
            fillvalue=TAIL_FILL,
        )
        dset[TAIL_ROWS - TAIL_CHUNK :] = np.arange(TAIL_CHUNK, dtype="<f8")
        return int(dset.id.get_storage_size())


def read_tail(s: Session) -> object:
    """The last :data:`VIEW_ROWS` rows of ``/tail``, checked against the values written."""
    request = ReadRequest("/tail", (slice(TAIL_ROWS - VIEW_ROWS, TAIL_ROWS),))
    with s.slicer.read(s.handle, request) as result:
        expected = np.arange(TAIL_CHUNK - VIEW_ROWS, TAIL_CHUNK, dtype="<f8")
        if not np.array_equal(result.array, expected):
            raise RuntimeError("the read of /tail did not return the values written")
        return result.array.shape


def measure_stored_tail(m: Measurer, _fx: Fixtures) -> list[Row]:
    """Stored data at row 10**10 - 1. No fixture has any, so ``/tail`` is written to a temporary
    file, measured and deleted."""
    with tempfile.TemporaryDirectory(prefix="tinyh5-measure-") as tmp:
        path = Path(tmp) / "stored_tail.h5"
        stored = write_stored_tail(path)
        row = Row(
            f"`/tail` last {VIEW_ROWS} elements (index {TAIL_ROWS - 1:,}), stored data",
            (
                f"written by this script ({TAIL_ROWS:,} f8, {TAIL_ROWS * 8 / 1e9:.0f} GB logical, "
                f"gzip chunks of {TAIL_CHUNK:,}; only the last chunk stored: {fmt_bytes(stored)})"
            ),
            JUMP_TARGET_MS,
            "< 300 ms (§7 jump to row 10¹⁰ − 1)",
        )
        return [m.cold_warm(row, path, read_tail)]


def measure_table(m: Measurer, fx: Fixtures) -> list[Row]:
    name = "big_table"
    if not fx.available(name, "big_table.h5"):
        return [
            skipped("big_table reads", name, GRID_TARGET_MS, "< 150 ms", "fixture not generated")
        ]
    info = fx.info(name)
    path = fx.root / "big_table.h5"
    rows_n = int(info["rows"])
    label = fx.label(name, f"{rows_n:,} rows, chunks of {int(info['chunk_rows']):,}")
    grid = "< 150 ms (§7 grid cells, M3; core read only)"
    fields = ", ".join(TABLE_FIELDS)
    out = []
    for where, start in (
        ("start", 0),
        ("middle", rows_n // 2),
        ("end", max(0, rows_n - TABLE_ROWS)),
    ):
        row = Row(
            f"`{info['path']}` {TABLE_ROWS:,} rows × ({fields}) at the {where}",
            label,
            GRID_TARGET_MS,
            grid,
        )
        out.append(
            m.cold_warm(
                row, path, read_op(info["path"], (slice(start, start + TABLE_ROWS),), TABLE_FIELDS)
            )
        )
    return out


# ------------------------------------------------------------------------------ sweeps
@dataclass
class Table:
    caption: str
    headers: list[str]
    rows: list[list[str]] = field(default_factory=list)

    def markdown(self) -> str:
        head = "| " + " | ".join(self.headers) + " |"
        rule = "|" + "---|" * len(self.headers)
        body = ["| " + " | ".join(row) + " |" for row in self.rows]
        return "\n".join([self.caption, "", head, rule, *body])


@dataclass
class Section:
    """A measured section of the report: a method paragraph and its tables."""

    title: str
    text: str
    tables: list[Table] = field(default_factory=list)

    def markdown(self) -> str:
        return "\n\n".join([f"## {self.title}", self.text, *(t.markdown() for t in self.tables)])

    def to_json(self) -> dict[str, Any]:
        return {
            "title": self.title,
            "text": self.text,
            "tables": [
                {"caption": t.caption, "headers": t.headers, "rows": t.rows} for t in self.tables
            ],
        }

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> Section:
        tables = [
            Table(str(t["caption"]), [str(h) for h in t["headers"]], [list(r) for r in t["rows"]])
            for t in data["tables"]
        ]
        return cls(str(data["title"]), str(data["text"]), tables)


#: Block targets and budgets of the block-size sweep.
BLOCK_TARGETS: Final = (64 * KiB, 256 * KiB, 1 * MiB, 2 * MiB, 4 * MiB)
SWEEP_BUDGETS: Final = (256 * MiB, 1 * GiB)
#: Rows of a viewport in the block-size sweep, viewports per measurement, scroll step (rows).
SWEEP_ROWS: Final = 50
FIRST_VISITS: Final = 12
SCROLL_VIEWS: Final = 20
SCROLL_STEP: Final = 25
#: huge_sparse viewports in the sweep span this many columns (one chunk wide).
SPARSE_COLS: Final = 1024
#: Rows and columns of huge_sparse a scan covers (2 × 2 chunks).
SCAN_SPARSE: Final = 2048


def _ms(seconds: float) -> str:
    return fmt_ms(seconds * 1e3)


def _read_once(slicer: Slicer, handle: LocalH5File, request: ReadRequest) -> float:
    started = time.perf_counter()
    with slicer.read(handle, request):
        pass
    return time.perf_counter() - started


def _first_visits(
    path: Path, dataset: str, sels: Sequence[Selection], budget: int, target: int
) -> tuple[float, int, int]:
    """Median seconds of a read of each selection on a fresh handle, Slicer and block cache
    (nothing cached), with the largest planned peak and block buffer."""
    times: list[float] = []
    peak = block = 0
    for sel in sels:
        b = MemoryBudget(budget)
        slicer = Slicer(b)
        with open_file(path, b) as handle:
            request = ReadRequest(dataset, sel, target_block_bytes=target)
            plan = slicer.plan(handle, request)
            times.append(_read_once(slicer, handle, request))
            peak = max(peak, plan.cost.peak)
            block = max(block, plan.cost.block_bytes)
        slicer.close()
    return statistics.median(times), peak, block


def _scrolling(
    path: Path, dataset: str, sels: Sequence[Selection], budget: int, target: int
) -> tuple[float, float]:
    """Median seconds of each read after the first (each overlapping the one before) on one
    handle and Slicer, and the slowest read (the first)."""
    b = MemoryBudget(budget)
    slicer = Slicer(b)
    with open_file(path, b) as handle:
        times = [
            _read_once(slicer, handle, ReadRequest(dataset, sel, target_block_bytes=target))
            for sel in sels
        ]
    slicer.close()
    return statistics.median(times[1:]), max(times)


def _scan(
    path: Path, dataset: str, sel: Selection | None, target: int, runs: int
) -> tuple[float, int]:
    """Median seconds of an ``iter_blocks`` pass (no block cache) and the blocks it yielded."""
    times: list[float] = []
    blocks = 0
    for _ in range(runs):
        b = MemoryBudget(SWEEP_BUDGETS[-1])
        slicer = Slicer(b)
        with open_file(path, b) as handle:
            request = ReadRequest(dataset, sel, target_block_bytes=target, use_cache=False)
            started = time.perf_counter()
            blocks = sum(1 for _ in slicer.iter_blocks(handle, request))
            times.append(time.perf_counter() - started)
        slicer.close()
    return statistics.median(times), blocks


def _written_views(info: dict[str, Any], count: int) -> list[tuple[int, int]]:
    """``count`` written chunks of huge_sparse, evenly spaced in their sorted order."""
    written = sorted((int(i), int(j)) for i, j in info["written_chunks"])
    stride = max(1, len(written) // count)
    return written[::stride][:count]


def measure_block_sizes(m: Measurer, fx: Fixtures) -> Section:
    section = Section(
        "Block size",
        " ".join(
            [
                "`ReadRequest.target_block_bytes` swept over",
                ", ".join(fmt_bytes(t) for t in BLOCK_TARGETS),
                f"(the default is {fmt_bytes(BLOCK_TARGET_BYTES)}) at budgets of",
                " and ".join(fmt_bytes(b) for b in SWEEP_BUDGETS) + ".",
                f"*First visit*: the median over {FIRST_VISITS} big_table viewports of",
                f"{SWEEP_ROWS} rows × every field (random starts, seed 7) and over 6",
                f"huge_sparse viewports of {SWEEP_ROWS} rows × {SPARSE_COLS:,} columns inside",
                "written chunks, each read on a fresh handle, Slicer and block cache.",
                f"*Scrolling*: {SCROLL_VIEWS} viewports {SCROLL_STEP} rows apart (each",
                "overlapping the last) on one handle, the median of all but the first.",
                "*Scans*: `iter_blocks` without the block cache over all of big_table's",
                f"`/table` and over `/sparse[0:{SCAN_SPARSE}, 0:{SCAN_SPARSE}]` (budget",
                f"{fmt_bytes(SWEEP_BUDGETS[-1])}, median of {m.runs} runs, a fresh handle each).",
                "Peak and block are the planned `ReadCost` values.",
            ]
        ),
    )
    if not (
        fx.available("big_table", "big_table.h5") and fx.available("huge_sparse", "huge_sparse.h5")
    ):
        section.text = "Skipped: big_table or huge_sparse is not generated."
        return section
    table_info = fx.info("big_table")
    table_path, table = fx.root / "big_table.h5", str(table_info["path"])
    rows_n = int(table_info["rows"])
    sparse_info = fx.info("huge_sparse")["sparse"]
    sparse_path, sparse = fx.root / "huge_sparse.h5", str(sparse_info["path"])
    crow, ccol = (int(n) for n in sparse_info["chunks"])
    rng = np.random.default_rng(7)
    starts = [int(x) for x in rng.integers(0, rows_n - SWEEP_ROWS, FIRST_VISITS)]
    table_first: list[Selection] = [(slice(a, a + SWEEP_ROWS),) for a in starts]
    scroll_at = rows_n * 3 // 8
    table_scroll: list[Selection] = [
        (slice(scroll_at + SCROLL_STEP * i, scroll_at + SCROLL_STEP * i + SWEEP_ROWS),)
        for i in range(SCROLL_VIEWS)
    ]
    views = _written_views(sparse_info, 6)
    sparse_first: list[Selection] = [
        (
            slice(ci * crow + 300, ci * crow + 300 + SWEEP_ROWS),
            slice(cj * ccol, cj * ccol + SPARSE_COLS),
        )
        for ci, cj in views
    ]
    ci, cj = views[len(views) // 2]
    sparse_scroll: list[Selection] = [
        (
            slice(ci * crow + SCROLL_STEP * i, ci * crow + SCROLL_STEP * i + SWEEP_ROWS),
            slice(cj * ccol, cj * ccol + SPARSE_COLS),
        )
        for i in range(SCROLL_VIEWS)
    ]
    viewports = Table(
        "Viewport reads (medians; block and peak as planned):",
        [
            "Budget",
            "Target",
            "big_table first visit",
            "big_table scrolling",
            "big_table block / peak",
            "huge_sparse first visit",
            "huge_sparse scrolling",
            "huge_sparse block / peak",
        ],
    )
    for budget in SWEEP_BUDGETS:
        for target in BLOCK_TARGETS:
            t_first, t_peak, t_block = _first_visits(table_path, table, table_first, budget, target)
            t_scroll, _ = _scrolling(table_path, table, table_scroll, budget, target)
            s_first, s_peak, s_block = _first_visits(
                sparse_path, sparse, sparse_first, budget, target
            )
            s_scroll, _ = _scrolling(sparse_path, sparse, sparse_scroll, budget, target)
            viewports.rows.append(
                [
                    fmt_bytes(budget),
                    fmt_bytes(target),
                    _ms(t_first),
                    _ms(t_scroll),
                    f"{fmt_bytes(t_block)} / {fmt_bytes(t_peak)}",
                    _ms(s_first),
                    _ms(s_scroll),
                    f"{fmt_bytes(s_block)} / {fmt_bytes(s_peak)}",
                ]
            )
            print(
                f"  block sweep {fmt_bytes(budget)} {fmt_bytes(target)}: {viewports.rows[-1][2:]}",
                flush=True,
            )
    section.tables.append(viewports)
    scans = Table(
        "Scans (`iter_blocks`, no block cache):",
        ["Target", "`/table` (all rows)", "blocks", f"`/sparse` {SCAN_SPARSE:,}²", "blocks"],
    )
    square: Selection = (slice(0, SCAN_SPARSE), slice(0, SCAN_SPARSE))
    for target in BLOCK_TARGETS:
        t_scan, t_blocks = _scan(table_path, table, None, target, m.runs)
        s_scan, s_blocks = _scan(sparse_path, sparse, square, target, m.runs)
        scans.rows.append(
            [fmt_bytes(target), _ms(t_scan), f"{t_blocks:,}", _ms(s_scan), f"{s_blocks:,}"]
        )
        print(f"  scan {fmt_bytes(target)}: {scans.rows[-1][1:]}", flush=True)
    section.tables.append(scans)
    return section


#: The virtual dataset of the group-size sweep: this many sources of VDS_ROWS × 4 float32.
VDS_SOURCES: Final = 300
VDS_ROWS: Final = 16
VDS_GROUPS: Final = (1, 4, 8, 16, 32, 64, 128, 300)
#: Mappings of the virtual datasets whose description (inspect_node) is timed.
VDS_MAPPINGS: Final = 1024


def write_source_series(folder: Path, n: int, rows: int) -> Path:
    """``folder/vds.h5:/v``: float32 ``(rows × n, 4)``; rows ``rows·i`` to ``rows·i + rows - 1``
    hold ``i`` and come from their own file ``s{i:04d}.h5`` (fill value -1)."""
    for i in range(n):
        with h5py.File(folder / f"s{i:04d}.h5", "w") as f:
            f.create_dataset("d", data=np.full((rows, 4), i, dtype="f4"))
    with h5py.File(folder / "vds.h5", "w") as f:
        layout = h5py.VirtualLayout(shape=(rows * n, 4), dtype="f4")
        for i in range(n):
            layout[rows * i : rows * (i + 1)] = h5py.VirtualSource(
                f"s{i:04d}.h5", "d", shape=(rows, 4)
            )
        f.create_virtual_dataset("v", layout, fillvalue=-1.0)
    return folder / "vds.h5"


def _vds_dapl() -> Any:
    """What the Slicer opens virtual datasets with: a 0-byte chunk cache and ``${ORIGIN}``."""
    dapl = h5py.h5p.create(h5py.h5p.DATASET_ACCESS)
    dapl.set_chunk_cache(521, 0, 0.5)
    dapl.set_virtual_prefix(b"${ORIGIN}")
    return dapl


def _hdf5_groups(path: Path, group: int, expected: np.ndarray[Any, Any], runs: int) -> float:
    """Median seconds of a full read with HDF5 alone, in groups of ``group`` sources, the virtual
    dataset closed (and so its sources) after each group."""
    times: list[float] = []
    with h5py.File(path, "r") as f:
        for _ in range(runs):
            out = np.empty((VDS_ROWS * VDS_SOURCES, 4), "f4")
            started = time.perf_counter()
            for a in range(0, VDS_SOURCES, group):
                b = min(VDS_SOURCES, a + group)
                dsid = h5py.h5d.open(f.id, b"v", _vds_dapl())
                try:
                    region = np.s_[VDS_ROWS * a : VDS_ROWS * b]
                    h5py.Dataset(dsid).read_direct(out, region, region)
                finally:
                    dsid.close()
            times.append(time.perf_counter() - started)
            if not np.array_equal(out[:, 0], expected):
                raise RuntimeError("the grouped VDS read returned wrong values")
    return statistics.median(times)


def _slicer_groups(
    path: Path, group: int, expected: np.ndarray[Any, Any], runs: int
) -> tuple[float, int | None]:
    """Median seconds of ``Slicer.read`` of the whole virtual dataset (no block cache) with
    ``MAX_OPEN_SOURCES`` set to ``group``, and the descriptors open afterwards."""
    saved = slicer_module.MAX_OPEN_SOURCES
    setattr(slicer_module, "MAX_OPEN_SOURCES", group)  # noqa: B010 (a Final constant, swept)
    try:
        times: list[float] = []
        budget = MemoryBudget()
        slicer = Slicer(budget)
        with open_file(path, budget) as handle:
            for _ in range(runs):
                request = ReadRequest("/v", (slice(None), 0), use_cache=False)
                started = time.perf_counter()
                with slicer.read(handle, request) as result:
                    times.append(time.perf_counter() - started)
                    if not np.array_equal(result.array, expected):
                        raise RuntimeError("the Slicer's VDS read returned wrong values")
            fds = open_file_count()
        slicer.close()
    finally:
        setattr(slicer_module, "MAX_OPEN_SOURCES", saved)  # noqa: B010
    return statistics.median(times), fds


def _one_row_reads(path: Path) -> tuple[float, int | None, int | None]:
    """Median seconds of 20 one-row reads spread over the virtual dataset (planned once
    before), and the descriptors open before and after them."""
    budget = MemoryBudget()
    slicer = Slicer(budget)
    with open_file(path, budget) as handle:
        slicer.plan(handle, ReadRequest("/v", 0))  # mapping table and read method cached
        before = open_file_count()
        times = []
        for row in range(VDS_ROWS * 250, VDS_ROWS * 300, 40):
            started = time.perf_counter()
            with slicer.read(handle, ReadRequest("/v", row)) as result:
                times.append(time.perf_counter() - started)
                if int(result.array[0]) != row // VDS_ROWS:
                    raise RuntimeError("a one-row VDS read returned a wrong value")
        after = open_file_count()
    slicer.close()
    return statistics.median(times), before, after


def write_mapping_vds(folder: Path, n: int, *, with_files: bool) -> Path:
    """``folder/many.h5:/v``: ``n`` one-row mappings, each to its own source file (written next
    to it when ``with_files``)."""
    folder.mkdir(parents=True, exist_ok=True)
    if with_files:
        for i in range(n):
            with h5py.File(folder / f"src_{i}.h5", "w") as f:
                f.create_dataset("d", data=np.zeros(8, "f4"))
    with h5py.File(folder / "many.h5", "w") as f:
        layout = h5py.VirtualLayout(shape=(n, 8), dtype="f4")
        for i in range(n):
            layout[i] = h5py.VirtualSource(f"src_{i}.h5", "d", shape=(8,))
        f.create_virtual_dataset("v", layout, fillvalue=-1)
    return folder / "many.h5"


def _describe(path: Path, runs: int) -> float:
    """Median seconds of ``inspect_node`` of ``/v`` on a fresh handle."""
    times: list[float] = []
    for _ in range(runs):
        budget = MemoryBudget()
        with open_file(path, budget) as handle:
            started = time.perf_counter()
            info = inspect_node(handle, "/v")
            times.append(time.perf_counter() - started)
            if info.virtual_mappings != VDS_MAPPINGS:
                raise RuntimeError("inspect_node counted the wrong number of mappings")
    return statistics.median(times)


def measure_virtual(m: Measurer, work: Path) -> Section:
    section = Section(
        "Virtual datasets",
        " ".join(
            [
                f"A virtual dataset of {VDS_SOURCES} source files ({VDS_ROWS} × 4 float32",
                "each), written to a temporary folder by the script. *Groups*: a full read in",
                "groups of g source files, the virtual dataset closed after each group (HDF5",
                "then closes the sources it opened), with HDF5 alone (`H5Dread` per group)",
                "and through `Slicer.read` with `MAX_OPEN_SOURCES = g` (no block cache;",
                f"planning, pieces and checks included); median of {m.runs} runs, values",
                "checked. *Description*: `inspect_node` of a virtual dataset of",
                f"{VDS_MAPPINGS:,} one-row mappings, each to its own source file, on a fresh",
                f"handle (median of {m.runs}).",
            ]
        ),
    )
    folder = work / "vds_series"
    folder.mkdir()
    path = write_source_series(folder, VDS_SOURCES, VDS_ROWS)
    expected = np.repeat(np.arange(VDS_SOURCES, dtype="f4"), VDS_ROWS)
    groups = Table(
        f"Full read of the {VDS_SOURCES}-source virtual dataset:",
        ["Sources per group", "HDF5 alone", "`Slicer.read`", "descriptors open after"],
    )
    for group in VDS_GROUPS:
        raw = _hdf5_groups(path, group, expected, m.runs)
        through, fds = _slicer_groups(path, group, expected, m.runs)
        groups.rows.append([f"{group}", _ms(raw), _ms(through), "—" if fds is None else str(fds)])
        print(f"  VDS groups of {group}: {groups.rows[-1][1:]}", flush=True)
    section.tables.append(groups)
    median, before, after = _one_row_reads(path)
    described = Table(
        "Other virtual-dataset costs:",
        ["Action", "Median", "Note"],
        [
            [
                "One-row `Slicer.read` (20 rows spread over sources 250-299; planned once before)",
                _ms(median),
                f"descriptors open {before} before, {after} after",
            ]
        ],
    )
    for with_files in (True, False):
        many = write_mapping_vds(work / f"many_{with_files}", VDS_MAPPINGS, with_files=with_files)
        what = "all present" if with_files else "all missing"
        described.rows.append(
            [
                f"`inspect_node` of {VDS_MAPPINGS:,} mappings to as many source files ({what})",
                _ms(_describe(many, m.runs)),
                "each file looked for (and, when found, checked: readable, HDF5 signature)",
            ]
        )
        print(f"  {described.rows[-1][0]}: {described.rows[-1][1]}", flush=True)
    section.tables.append(described)
    return section


#: Divisors of the hdf5_caches limit giving one pooled dataset's chunk-cache cap (the pool uses
#: its size, MAX_OPEN_DATASETS), and pool sizes, of the pool sweep.
POOL_DIVISORS: Final = (4, 8, 16)
POOL_SIZES: Final = (4, 8, 16)
#: Passes over the zoo filter datasets; the first (opening every dataset) is not timed.
ROTATION_PASSES: Final = 3
#: The small-chunk dataset of the chunk-cache sweep: side, chunk side (float32: 1 KiB chunks).
SMALL_SIDE: Final = 2048
SMALL_CHUNK: Final = 16
#: A budget whose hdf5_caches share (15 %) is smaller than one huge_sparse chunk (8 MiB).
BYPASS_BUDGET: Final = 32 * MiB


@contextmanager
def _patched(target: object, name: str, value: object) -> Iterator[None]:
    saved = getattr(target, name)
    setattr(target, name, value)
    try:
        yield
    finally:
        setattr(target, name, saved)


def _cap_property(divisor: int) -> property:
    """``DatasetPool.cap`` with ``divisor`` in place of the pool size."""
    return property(lambda pool: pool._budget.limit(HDF5_CACHES) // divisor)


def _rotation(zoo: Path, paths: Sequence[str], budget: int, max_open: int) -> tuple[float, int]:
    """Median seconds per 100×20 viewport read (no block cache) in passes 2 and later over
    ``paths`` in turn, and the hdf5_caches peak of the run."""
    b = MemoryBudget(budget)
    slicer = Slicer(b)
    sel: Selection = (slice(75, 75 + VIEW_ROWS), slice(190, 190 + VIEW_COLS))
    times: list[float] = []
    with open_file(zoo, b, max_open_datasets=max_open) as handle:
        for n in range(ROTATION_PASSES):
            for path in paths:
                seconds = _read_once(slicer, handle, ReadRequest(path, sel, use_cache=False))
                if n:
                    times.append(seconds)
    slicer.close()
    return statistics.median(times), b.peak(HDF5_CACHES)


def _whole_chunk(
    path: Path, dataset: str, sel: Selection, *, budget: int, max_open: int, runs: int
) -> tuple[float, float, str]:
    """Median seconds of reading ``sel`` (no block cache) on a fresh handle, then again on the
    same handle (HDF5's chunk cache warm), and the chunk cache it had."""
    cold: list[float] = []
    warm: list[float] = []
    cache = "—"
    for _ in range(runs):
        b = MemoryBudget(budget)
        slicer = Slicer(b)
        with open_file(path, b, max_open_datasets=max_open) as handle:
            request = ReadRequest(dataset, sel, use_cache=False)
            cold.append(_read_once(slicer, handle, request))
            warm.append(_read_once(slicer, handle, request))
            rdcc = handle.rdcc_for(dataset)
            if rdcc is not None:
                cache = f"{fmt_bytes(rdcc.nbytes)}{', bypass' if rdcc.bypass else ''}"
        slicer.close()
    return statistics.median(cold), statistics.median(warm), cache


def write_small_chunks(path: Path) -> None:
    """``/small``: float32 ``SMALL_SIDE²`` in gzip chunks of ``SMALL_CHUNK²`` (1 KiB)."""
    with h5py.File(path, "w") as f:
        dset = f.create_dataset(
            "small",
            shape=(SMALL_SIDE, SMALL_SIDE),
            dtype="<f4",
            chunks=(SMALL_CHUNK, SMALL_CHUNK),
            compression="gzip",
            compression_opts=1,
        )
        slab = 256
        for row in range(0, SMALL_SIDE, slab):
            flat = np.arange(row * SMALL_SIDE, (row + slab) * SMALL_SIDE, dtype=np.int64) % 1000
            dset[row : row + slab] = flat.astype("<f4").reshape(slab, SMALL_SIDE)


def _small_scroll(path: Path, budget: int) -> tuple[float, int]:
    """Median seconds of 20 overlapping 100×512 viewport reads of ``/small`` (no block cache:
    only HDF5's chunk cache keeps chunks between them) after the first, and the bytes the pool
    reserved for its chunk cache."""
    b = MemoryBudget(budget)
    slicer = Slicer(b)
    times: list[float] = []
    with open_file(path, b) as handle:
        for i in range(SCROLL_VIEWS):
            sel: Selection = (
                slice(1000 + SCROLL_STEP * i, 1100 + SCROLL_STEP * i),
                slice(768, 1280),
            )
            times.append(_read_once(slicer, handle, ReadRequest("/small", sel, use_cache=False)))
        reserved = handle.pool.reserved_bytes("/small")
    slicer.close()
    return statistics.median(times[1:]), reserved


def measure_pool(m: Measurer, fx: Fixtures, work: Path) -> Section:
    section = Section(
        "Chunk caches and the dataset pool",
        " ".join(
            [
                "*Rotation*: 100×20 viewports (no block cache) of the 15 zoo `/filters/*`",
                f"datasets (250×400, chunks of 64×128) in turn, {ROTATION_PASSES} passes; the",
                "median per read of the passes after the first (a pool smaller than 15 closes",
                "and reopens datasets, losing their chunk caches). *Whole chunk*: one written",
                "1024×1024 float64 gzip chunk of `/sparse` (8 MiB) read whole without the",
                f"block cache on a fresh handle, then again (median of {m.runs}). *Cap divisor*:",
                "one pooled dataset's chunk cache is at most the `hdf5_caches` limit divided",
                "by it (the code divides by the pool size, `max_open`); a larger chunk gets a",
                "one-chunk cache up to the whole limit. The constants table varies one",
                "`filehandle` constant at a time from its default (budget",
                f"{fmt_bytes(SWEEP_BUDGETS[0])}), on the rotation, on 20 overlapping 100×512",
                f"viewports of a {SMALL_SIDE:,}² float32 dataset in gzip chunks of",
                f"{SMALL_CHUNK}² (1 KiB; its cache holds thousands) and on the whole-chunk read",
                f"under a {fmt_bytes(BYPASS_BUDGET)} budget, where the chunk is larger than all",
                "of `hdf5_caches` and bypasses the cache.",
            ]
        ),
    )
    if not (fx.available("zoo", "zoo.h5") and fx.available("huge_sparse", "huge_sparse.h5")):
        section.text = "Skipped: zoo or huge_sparse is not generated."
        return section
    zoo = fx.root / "zoo.h5"
    filtered = sorted(fx.info("zoo")["filters"])
    sparse_info = fx.info("huge_sparse")["sparse"]
    sparse_path, sparse = fx.root / "huge_sparse.h5", str(sparse_info["path"])
    crow, ccol = (int(n) for n in sparse_info["chunks"])
    ci, cj = _written_views(sparse_info, 6)[2]
    whole: Selection = (slice(ci * crow, (ci + 1) * crow), slice(cj * ccol, (cj + 1) * ccol))
    grid = Table(
        "Cap divisor × pool size:",
        [
            "Budget",
            "Cap divisor",
            "`max_open`",
            "Cap",
            "Rotation, per read",
            "`hdf5_caches` peak",
            "Whole chunk (fresh / again)",
            "`/sparse` chunk cache",
        ],
    )
    for budget in SWEEP_BUDGETS:
        for divisor in POOL_DIVISORS:
            with _patched(DatasetPool, "cap", _cap_property(divisor)):
                for max_open in POOL_SIZES:
                    per_read, peak = _rotation(zoo, filtered, budget, max_open)
                    cold, warm, cache = _whole_chunk(
                        sparse_path, sparse, whole, budget=budget, max_open=max_open, runs=m.runs
                    )
                    cap = MemoryBudget(budget).limit(HDF5_CACHES) // divisor
                    grid.rows.append(
                        [
                            fmt_bytes(budget),
                            str(divisor),
                            str(max_open),
                            fmt_bytes(cap),
                            _ms(per_read),
                            fmt_bytes(peak),
                            f"{_ms(cold)} / {_ms(warm)}",
                            cache,
                        ]
                    )
                    print(f"  pool {grid.rows[-1]}", flush=True)
    section.tables.append(grid)
    small = work / "small_chunks.h5"
    write_small_chunks(small)
    constants = Table(
        "`filehandle` constants, one at a time (defaults in bold):",
        [
            "Constant",
            "Value",
            "Rotation, per read",
            "Small chunks, per viewport",
            "`/small` cache reserved",
            f"Whole chunk at {fmt_bytes(BYPASS_BUDGET)} (fresh / again)",
        ],
    )
    variants: tuple[tuple[str, tuple[float | int, ...]], ...] = (
        ("RDCC_W0", (0.0, 0.5, 1.0)),
        ("RDCC_SLOTS_PER_CHUNK", (1, 10, 100)),
        ("RDCC_MIN_SLOTS", (31, 521)),
        ("RDCC_BYPASS_NBYTES", (0, 64 * KiB, 1 * MiB)),
    )
    for name, values in variants:
        default = getattr(filehandle_module, name)
        for value in values:
            with _patched(filehandle_module, name, value):
                per_read, _ = _rotation(zoo, filtered, SWEEP_BUDGETS[0], MAX_OPEN_DATASETS)
                scroll, reserved = _small_scroll(small, SWEEP_BUDGETS[0])
                cold, warm, cache = _whole_chunk(
                    sparse_path,
                    sparse,
                    whole,
                    budget=BYPASS_BUDGET,
                    max_open=MAX_OPEN_DATASETS,
                    runs=m.runs,
                )
            shown = fmt_bytes(int(value)) if name == "RDCC_BYPASS_NBYTES" else f"{value:g}"
            constants.rows.append(
                [
                    f"`{name}`",
                    f"**{shown}**" if value == default else shown,
                    _ms(per_read),
                    _ms(scroll),
                    fmt_bytes(reserved),
                    f"{_ms(cold)} / {_ms(warm)} ({cache})",
                ]
            )
            print(f"  constant {constants.rows[-1]}", flush=True)
    section.tables.append(constants)
    return section


# ------------------------------------------------------------------------------ full profile
def free_bytes(path: Path) -> int:
    probe = path
    while not probe.exists():
        probe = probe.parent
    return int(shutil.disk_usage(probe).free)


def generate_full_wide(m: Measurer, out: Path, min_free: int) -> None:
    """Generate, measure and delete the full-profile wide_group in ``out``."""
    report = m.report
    if out.exists():
        raise SystemExit(
            f"{out} exists: --generate-full-wide needs a directory it can create and delete"
        )
    free = free_bytes(out.parent)
    if free < min_free:
        report.full_note = (
            f"Skipped for disk space: {fmt_bytes(free)} ({free:,} bytes) free on the volume of "
            f"{out.parent}, {fmt_bytes(min_free)} required (the file is about 300 MB)."
        )
        print(report.full_note)
        return
    command = [
        sys.executable,
        str(MAKE_FIXTURES),
        "--profile",
        "full",
        "--only",
        "wide_group",
        "--out",
        str(out),
    ]
    print("generating the full wide_group:", " ".join(command), flush=True)
    started = time.perf_counter()
    try:
        try:
            subprocess.run(command, check=True, timeout=GENERATE_TIMEOUT_S)
        except (OSError, subprocess.SubprocessError) as exc:
            report.full_note = f"Generation failed, nothing measured: {exc}"
            print(report.full_note, file=sys.stderr)
            return
        seconds = time.perf_counter() - started
        size = (out / "wide_group.h5").stat().st_size
        measure_full_wide(m, out)
        report.full_note = (
            f"Generated with `scripts/make_fixtures.py --profile full --only wide_group` in "
            f"{seconds:.0f} s ({fmt_bytes(size)}, {size:,} bytes; {fmt_bytes(free)} were free "
            "before), measured, then deleted."
        )
    finally:
        shutil.rmtree(out, ignore_errors=True)


def measure_full_wide(m: Measurer, root: Path) -> None:
    fx = Fixtures(root)
    if not fx.available("wide_group", "wide_group.h5"):
        raise SystemExit(f"{root} holds no generated wide_group fixture")
    if fx.profile("wide_group") != "full":
        print(f"warning: {root} holds a {fx.profile('wide_group')} wide_group, not full")
    entry = fx.entries["wide_group"]
    m.report.full_rows = measure_wide(m, fx, full=True)
    size = int(entry.get("bytes", 0))
    code = (
        "the current generator code"
        if entry.get("generator_hash") == generator_hash()
        else "generator code or library versions other than the current ones"
    )
    m.report.full_note = (
        f"Profile {fx.profile('wide_group')}, measured with `--full-wide` on a file this run did "
        f"not generate: its manifest entry records {float(entry.get('seconds', 0)):.0f} s of "
        f"generation ({fmt_bytes(size)}, {size:,} bytes) by {code}."
    )


# ------------------------------------------------------------------------------ machine
def _run(command: Sequence[str]) -> str:
    try:
        return subprocess.run(
            command, capture_output=True, text=True, timeout=30, check=False
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def cpu_name() -> str:
    if platform.system() == "Darwin":
        name = _run(["sysctl", "-n", "machdep.cpu.brand_string"]).strip()
        if name:
            return name
    if platform.system() == "Linux":
        try:
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
        except OSError:
            pass
    return platform.processor() or platform.machine()


def storage_kind(path: Path) -> str:
    """ "SSD" / "rotational" where the OS says so (macOS only), else "not detected"."""
    if platform.system() != "Darwin":
        return "not detected"
    lines = _run(["df", "-P", str(path)]).splitlines()
    if len(lines) < 2:
        return "not detected"
    device = lines[1].split()[0]
    for line in _run(["diskutil", "info", device]).splitlines():
        if "Solid State:" in line:
            return "SSD" if line.split(":", 1)[1].strip() == "Yes" else "rotational"
    return "not detected"


def os_name() -> str:
    if platform.system() == "Darwin":
        return f"macOS {platform.mac_ver()[0]} (Darwin {platform.release()})"
    return platform.platform()


def rss_now() -> int | None:
    try:
        import psutil
    except ImportError:
        return None
    return int(psutil.Process().memory_info().rss)


if sys.platform == "win32":

    def rss_peak() -> int | None:
        """Peak working set of this process (psutil), or None without psutil."""
        try:
            import psutil
        except ImportError:
            return None
        return int(getattr(psutil.Process().memory_info(), "peak_wset", 0)) or None

else:

    def rss_peak() -> int | None:
        """Peak resident set size of this process (ru_maxrss: bytes on macOS, KiB on Linux)."""
        import resource

        peak = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        return peak if platform.system() == "Darwin" else peak * 1024


# ------------------------------------------------------------------------------ output
def fmt_ms(value: float | None) -> str:
    if value is None:
        return "—"
    if value < 0.1:
        return f"{value * 1e3:.1f} µs"
    if value < 10:
        return f"{value:.2f} ms"
    if value < 100:
        return f"{value:.1f} ms"
    return f"{value:.0f} ms"


TABLE_HEAD: Final = (
    "| Action | Fixture | Target | Cold (median) | Warm (median) | read_scratch reserved "
    "| Result |\n|---|---|---|---|---|---|---|"
)

#: (PROMPT.md section 7 target, milestone, what this report measures of it).
LATER_TARGETS: Final = (
    ("Open any file and show the root < 1 s", "M1 core, M2 window", "open + root rows"),
    (
        "Expand a 2M-child group (first page) < 300 ms",
        "M1 core, M2 tree",
        "first page (ci and full profile)",
    ),
    (
        "Grid scrolling 60 fps; cells filled < 150 ms after scrolling stops (uncached)",
        "M3 (data grid)",
        "only the core read under it: cold viewport reads",
    ),
    (
        "Jump to row 10¹⁰ − 1 < 300 ms",
        "M1 core, M3 64-bit scrollbar",
        (
            "cold reads ending at the last row: stored data of a 1.05e6- and a 10¹⁰-row dataset, "
            "fill values of unallocated 2.7e10- and 1e6-row ones"
        ),
    ),
    ("First plot of a 10⁹-point column: coarse preview < 1 s", "M4 (plotting)", "not measured"),
    ("Zoom or pan on a cached plot < 100 ms", "M4 (plotting)", "not measured"),
    (
        "Memory test: peak RSS ≤ baseline + budget + 15 % over a scripted session",
        "M3-M5 (needs grid, plots, export)",
        "this script's own peak RSS only",
    ),
    ("Responsiveness: no stall > 100 ms, p99 < 50 ms", "M2+ (event loop)", "not measured"),
)


def table(rows: list[Row]) -> str:
    lines = [TABLE_HEAD]
    for row in rows:
        head = f"| {row.action} | {row.fixture} | {row.target_text} |"
        if row.skipped is not None:
            lines.append(f"{head} — | — | — | skipped: {row.skipped} |")
            continue
        cold = fmt_ms(row.cold_ms)
        if row.cold:
            cold += f" ({fmt_ms(min(row.cold) * 1e3)}–{fmt_ms(max(row.cold) * 1e3)})"
        scratch = fmt_bytes(row.scratch_peak) if row.scratch_peak else "—"
        lines.append(f"{head} {cold} | {fmt_ms(row.warm_ms)} | {scratch} | {row.verdict()} |")
    return "\n".join(lines)


def load_average() -> float | None:
    try:
        return float(os.getloadavg()[0])
    except (AttributeError, OSError):  # Windows has no load average
        return None


def machine_lines(fx: Fixtures, report: Report) -> list[str]:
    profiles = ", ".join(sorted({fx.profile(name) for name in fx.entries}))
    sizes = ", ".join(
        f"`{name}` {fmt_bytes((fx.root / name).stat().st_size)}"
        for name in sorted(set(ROOT_FILES.values()))
        if (fx.root / name).exists()
    )
    versions = (
        f"Python {platform.python_version()}, h5py {h5py.version.version}, "
        f"HDF5 {h5py.version.hdf5_version}, hdf5plugin {hdf5plugin.version}, "
        f"numpy {np.__version__}"
    )
    return [
        (
            f"* {os_name()}, {platform.machine()}; CPU: {cpu_name()} ({os.cpu_count()} cores); "
            f"RAM: {fmt_bytes(physical_ram_bytes())}."
        ),
        f"* Fixture storage: {storage_kind(fx.root)}.",
        (
            f"* 1-minute load average when the run started: {report.load_average:.2f} (a desktop "
            "in normal use; nothing was stopped for the run)."
            if report.load_average is not None
            else "* Load average: not available on this OS."
        ),
        f"* {versions}.",
        f"* Fixtures: profile {profiles} from `scripts/make_fixtures.py`; {sizes}.",
    ]


def memory_lines(report: Report, runs: int) -> list[str]:
    lines = [
        (
            f"* Memory budget: {fmt_bytes(report.budget_total)} (the default: 25 % of RAM, "
            "clamped to 256 MB-2 GB)."
        ),
        f"* Largest `read_scratch` reservation of any read: {fmt_bytes(report.scratch_peak)}.",
    ]
    if report.cache_get_ns is not None:
        lines.append(
            f"* Block-cache hit (`BlockCache.get` of a resident 2 MiB block, median of {runs} "
            f"batches of {CACHE_GETS:,}): {report.cache_get_ns:,.0f} ns. A whole cached "
            "viewport read through the Slicer is the *warm* column of the read rows."
        )
    baseline, peak = report.rss_baseline, report.rss_peak
    if baseline is not None and peak is not None:
        limit = int(baseline + report.budget_total * 1.15)
        verdict = "within" if peak <= limit else "**above**"
        lines.append(
            f"* Process RSS: {fmt_bytes(baseline)} after imports, peak {fmt_bytes(peak)} over "
            f"the whole run; {verdict} baseline + budget + 15 % ({fmt_bytes(limit)})."
        )
    if report.sweep_rss:
        peaks = ", ".join(f"{name} {fmt_bytes(rss)}" for name, rss in report.sweep_rss.items())
        lines.append(
            f"* The sweeps ran in processes of their own (budgets up to {fmt_bytes(GiB)}); "
            f"peak RSS: {peaks}."
        )
    return lines


METHOD: Final = """\
* Each row is the median of {runs} runs (the cold range in brackets), timed with
  `time.perf_counter` around the TinyH5 core calls only (no UI exists yet).
* **Cold**: a fresh `LocalH5File` with a new `MemoryBudget` (default size), a new `Slicer` and a
  new block cache: HDF5's metadata and chunk caches and TinyH5's caches start empty. The OS page
  cache is warm (the fixtures were read before; dropping it needs root), so cold numbers exclude
  disk latency. For "Open + root rows" the open itself is inside the timing; elsewhere the file
  is opened (untimed) and the first call is timed.
* **Warm**: the same call repeated right away on the same handle, budget and caches (for reads:
  served from the block cache).
* "Root rows" = `count_children("/")`, the first page of {page:,} links (`child_links`) and an
  `inspect_node` per listed link: what a tree row needs (icon, badge, size).
* Viewport reads go through `Slicer.read` (planning, cost check, budget reservation, block
  reads, copy into a fresh array): {view_rows} rows × {view_cols} columns, a visible grid page.
  "read_scratch reserved" is the largest reservation those reads made in the memory budget's
  `read_scratch` account (cold runs): the Slicer reserves its cost estimate before reading,
  e.g. a whole decompressed chunk even when the chunk turns out to be unwritten.
* `huge_contig`'s datasets are unallocated (0 bytes stored): HDF5 returns their fill value
  without data I/O, so those rows time planning, the cost check and filling only. Stored data at
  row 10¹⁰ − 1 is read from `/tail`, {tail_rows:,} float64 rows in gzip chunks of {tail_chunk:,}
  rows, which the script writes to a temporary file with only its last chunk stored (and
  deletes after measuring); the read checks the values it returns.
* "Result" compares the cold median with the PROMPT.md section 7 target."""


def document(report: Report, fx: Fixtures, runs: int) -> str:
    method = METHOD.format(
        runs=runs,
        page=PAGE,
        view_rows=VIEW_ROWS,
        view_cols=VIEW_COLS,
        tail_rows=TAIL_ROWS,
        tail_chunk=TAIL_CHUNK,
    )
    later = "\n".join(f"| {target} | {when} | {what} |" for target, when, what in LATER_TARGETS)
    parts = [
        TITLE,
        (
            f"Generated by `scripts/measure_m1.py` on {dt.date.today().isoformat()}; regenerate "
            "with `uv run python scripts/measure_m1.py` (`--generate-full-wide DIR` or "
            "`--full-wide DIR` add the 2,000,000-link group; its section says how its file was "
            "made). Every number in the sections before *Notes* was measured by "
            "that script; the hand-written *Notes* (kept when the script rewrites this file) name "
            "the probes behind their numbers. Nothing is estimated."
        ),
        "## Machine",
        "\n".join(machine_lines(fx, report)),
        "## Method",
        method,
        "## Results",
        table(report.rows),
        "## Full profile: `wide_group.h5` with 2,000,004 links",
        report.full_note,
    ]
    if report.full_rows:
        parts.append(table(report.full_rows))
    parts += [section.markdown() for section in report.sections]
    parts += [
        "## Memory",
        "\n".join(memory_lines(report, runs)),
        "## Targets that belong to later milestones",
        "| PROMPT.md section 7 target | Milestone | What this report measures |\n|---|---|---|\n"
        + later,
    ]
    return "\n\n".join(parts) + "\n"


def title_offset(text: str) -> int:
    """The offset of the first line of ``text`` equal to :data:`TITLE`, or -1."""
    offset = 0
    for line in text.splitlines(keepends=True):
        if line.rstrip("\r\n") == TITLE:
            return offset
        offset += len(line)
    return -1


def kept_head(doc: Path) -> str:
    """Everything before the first line equal to :data:`TITLE` in an existing report (the
    ``measure_m6.py`` block and the hand-written section after it), or ``""`` when the file or
    the title is missing."""
    if not doc.exists():
        return ""
    text = doc.read_text("utf-8")
    at = title_offset(text)
    return "" if at <= 0 else text[:at]


def kept_notes(doc: Path) -> str:
    """The hand-written ``## Notes`` section (to the end) of an existing report, or ``""``;
    searched from the report's title on, so a heading in the kept head never counts."""
    if not doc.exists():
        return ""
    text = doc.read_text("utf-8")
    at = text.find("\n" + NOTES_HEADING + "\n", max(title_offset(text), 0))
    return "" if at < 0 else text[at:]


# ------------------------------------------------------------------------------ main
def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0] if __doc__ else None)
    parser.add_argument("--fixtures", type=Path, default=REPO_ROOT / "fixtures")
    parser.add_argument("--runs", type=int, default=7, help="runs per measurement (median)")
    parser.add_argument("--doc", type=Path, default=DEFAULT_DOC)
    parser.add_argument("--no-write", action="store_true", help="print only")
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--full-wide", type=Path, help="measure an existing full-profile wide_group dir"
    )
    group.add_argument("--generate-full-wide", type=Path, help="generate, measure and delete it")
    parser.add_argument("--min-free-gb", type=float, default=1.5)
    parser.add_argument(
        "--skip-sweeps", action="store_true", help="skip the block-size, VDS and pool sweeps"
    )
    parser.add_argument("--sweep", choices=SWEEPS, help=argparse.SUPPRESS)
    parser.add_argument("--sweep-out", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.runs < 1:
        parser.error("--runs must be at least 1")
    return args


#: The sweeps, each run in a process of its own (``--sweep NAME``): HDF5 and the allocator keep
#: memory of closed files and freed chunk buffers, so one process running them all after the
#: latency rows held up to 714 MiB, against 210-430 MiB for each alone.
SWEEPS: Final = ("block size", "virtual datasets", "pool")


def sweep_main(name: str, fixtures: Path, runs: int, out: Path) -> int:
    """Child process: run one sweep and write its section and peak RSS to ``out`` (JSON)."""
    m = Measurer(runs, Report())
    fx = Fixtures(fixtures)
    with tempfile.TemporaryDirectory(prefix="tinyh5-sweep-") as work:
        if name == "block size":
            section = measure_block_sizes(m, fx)
        elif name == "virtual datasets":
            section = measure_virtual(m, Path(work))
        elif name == "pool":
            section = measure_pool(m, fx, Path(work))
        else:
            raise SystemExit(f"unknown sweep {name!r}; expected one of {SWEEPS}")
    data = {"section": section.to_json(), "rss_peak": rss_peak()}
    out.write_text(json.dumps(data), encoding="utf-8")
    return 0


def run_sweep(name: str, fixtures: Path, runs: int) -> tuple[Section, int]:
    """Run one sweep in a child process; its section and the child's peak RSS."""
    with tempfile.TemporaryDirectory(prefix="tinyh5-sweep-out-") as folder:
        out = Path(folder) / "section.json"
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--sweep",
            name,
            "--sweep-out",
            str(out),
            "--fixtures",
            str(fixtures),
            "--runs",
            str(runs),
        ]
        subprocess.run(command, check=True, timeout=GENERATE_TIMEOUT_S)
        data = json.loads(out.read_text("utf-8"))
    return Section.from_json(data["section"]), int(data["rss_peak"] or 0)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.sweep is not None:
        return sweep_main(args.sweep, args.fixtures, args.runs, args.sweep_out)
    report = Report(rss_baseline=rss_now(), load_average=load_average())
    fx = Fixtures(args.fixtures)
    if not fx.entries:
        print(f"no manifest.json in {args.fixtures}: generate fixtures first", file=sys.stderr)
        return 1
    m = Measurer(args.runs, report)
    for measure in (
        measure_roots,
        measure_wide,
        measure_sparse,
        measure_contig,
        measure_stored_tail,
        measure_table,
    ):
        report.rows.extend(measure(m, fx))
        print(f"measured {measure.__name__}", flush=True)
    report.cache_get_ns = cache_get_ns(args.runs)
    if not args.skip_sweeps:
        for name in SWEEPS:
            section, peak = run_sweep(name, args.fixtures, args.runs)
            report.sections.append(section)
            report.sweep_rss[name] = peak
            print(f"measured {name} (own process, peak RSS {fmt_bytes(peak)})", flush=True)
    if args.generate_full_wide is not None:
        generate_full_wide(m, args.generate_full_wide.resolve(), int(args.min_free_gb * GiB))
    elif args.full_wide is not None:
        measure_full_wide(m, args.full_wide)
    report.rss_peak = rss_peak()
    text = document(report, fx, args.runs)
    head, notes = kept_head(args.doc), kept_notes(args.doc)
    if args.no_write:
        print(head + text)
        print(
            f"not written (--no-write): a write keeps the {len(head.splitlines())} lines above "
            f"the title (printed first) and the {len(notes.lstrip(chr(10)).splitlines())} lines "
            f"from {NOTES_HEADING!r} on"
        )
        return 0
    print(text)
    args.doc.parent.mkdir(parents=True, exist_ok=True)
    args.doc.write_text(head + text + notes, encoding="utf-8")
    print(f"wrote {args.doc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
