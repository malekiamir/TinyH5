"""Gate 1 (d) of the Milestone 5b contract (section 9, 3.5.3, rule 72): a real-worker ``SCAN``
that is **writing** its cache file while ``set_cache_root`` moves the root. Its commit is deleted
and the old root removed.

A thread-mode ``IoService``, a spawned worker child and the real ``PlotService`` /
``StatsService`` (W1-D). Unlike W1-D's own test, each move here happens on a scan partial,
after the test has seen the worker's temporary ``*.pyr.tmp.<pid>.*`` in the old root. The scan
is provably still writing when the move happens. The cases:

* the plot's scan, with an earlier committed file in the old root: the commit is deleted, the
  earlier file is cleared, the old root is gone (its parent stays), both services list it as a
  former root, the new root holds nothing, and a new plot afterwards writes into the new root
  and is kept;
* the statistics' scan (``StatsService`` receives the ``ScanResult``): the same;
* two moves A -> B -> C during one scan: A's commit deleted, A and the (created, empty) B
  removed, both former roots cleared;
* a move away and back (A -> B -> A) during one scan, after A's ``clear_root`` ran: A is the
  current root again, so the commit is kept, delivered, and a new plot opens it from the cache.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from PySide6.QtCore import QTimer
from pytestqt.qtbot import QtBot

from tests.conftest import FixtureStore
from tinyh5.core import decimate as dm
from tinyh5.core.budget import MemoryBudget
from tinyh5.core.util import MiB
from tinyh5.services.browse import BrowseService
from tinyh5.services.io_context import IoContext
from tinyh5.services.io_service import IoService
from tinyh5.services.plot_service import PlotService
from tinyh5.services.plot_types import (
    CacheInfo,
    ColumnRef,
    PlotOpened,
    PlotRequest,
    PlotUpdate,
    ScanResult,
)
from tinyh5.services.requests import ViewKey
from tinyh5.services.settings import Settings
from tinyh5.services.statprobe import StatProbe
from tinyh5.services.stats_service import StatsService
from tinyh5.services.stats_types import STATS_VIEW, StatsRequest, StatsUpdate
from tinyh5.services.tasks import TaskRegistry
from tinyh5.services.worker_client import WorkerClient

pytestmark = pytest.mark.gui

WAIT_MS = 120_000
VIEW: ViewKey = ("plot", 0)
GRID = dm.PixelGrid(58.0, 1141.0)
SERIES = ColumnRef("/series_1e9")  # 10^9 rows, 16 written chunks: a scan of about a second
EARLIER = ColumnRef("/fixed/axis1")  # a quick scan that commits a file before the long one
#: Partials come at least this often, so a move lands well inside the long scan.
PARTIAL_MS = 20.0


def _always() -> bool:
    return True


@dataclass
class Live:
    qtbot: QtBot
    io: IoService
    worker: WorkerClient
    browse: BrowseService
    plots: PlotService
    stats: StatsService
    root: Path
    updates: list[PlotUpdate] = field(default_factory=list)
    opened: list[PlotOpened] = field(default_factory=list)
    stats_updates: list[StatsUpdate] = field(default_factory=list)
    infos: list[CacheInfo] = field(default_factory=list)

    def open(self, path: Path) -> int:
        with self.qtbot.waitSignal(self.browse.fileOpened, timeout=WAIT_MS) as blocker:
            file_id = self.browse.open_file(str(path))
        assert blocker.args[0].file_id == file_id
        return file_id

    def plot(self, file_id: int, ref: ColumnRef) -> PlotRequest:
        gen = self.plots.bump(VIEW)
        req = PlotRequest(
            VIEW, gen, file_id, (ref,), None, "line", 1200, 800, GRID, 200_000, 8 * MiB
        )
        self.plots.open(req)
        return req

    def result(self, gen: int) -> ScanResult:
        def done() -> bool:
            return any(u.gen == gen and u.result is not None for u in self.updates)

        self.qtbot.waitUntil(done, timeout=WAIT_MS)
        found = [u.result for u in self.updates if u.gen == gen and u.result is not None]
        assert found[-1] is not None
        return found[-1]

    def opened_of(self, gen: int) -> PlotOpened:
        self.qtbot.waitUntil(lambda: any(o.gen == gen for o in self.opened), timeout=WAIT_MS)
        return next(o for o in self.opened if o.gen == gen)

    def move(self, root: Path) -> None:
        """What the Settings applier does once the folder check answered ``ok`` (3.5.3)."""
        self.plots.set_cache_root(root)
        self.stats.set_cache_root(root)

    def temps(self, folder: Path) -> list[Path]:
        """The worker's live temporaries in ``folder``: the scan is still writing."""
        pid = self.worker.pid
        if pid is None or not folder.is_dir():
            return []
        return sorted(folder.glob(f"*.pyr.tmp.{pid}.*"))

    def labels(self) -> list[str]:
        return [t.label for t in self.io.trace() if not t.partial]

    def settle(self) -> None:
        """Wait until the I/O thread ran everything submitted so far."""
        self.qtbot.waitUntil(
            lambda: self.io.pending_count() == 0 and self.io.busy() is None, timeout=WAIT_MS
        )


@dataclass
class Mover:
    """Performs ``plan``'s moves one per scan partial, each only while the worker's temporary
    still exists in ``folder`` (the scan is writing) and its condition holds."""

    live: Live
    folder: Path
    plan: list[tuple[Path, Callable[[], bool]]]
    done: list[tuple[Path, str, float]] = field(default_factory=list)
    busy: bool = False
    first_partial: float | None = None

    def partial(self) -> None:
        if self.first_partial is None:
            self.first_partial = time.monotonic()
        if self.busy or len(self.done) == len(self.plan):
            return
        self.busy = True
        QTimer.singleShot(0, self._step)

    def _step(self) -> None:
        self.busy = False
        if len(self.done) == len(self.plan):
            return
        root, ready = self.plan[len(self.done)]
        temps = self.live.temps(self.folder)
        if not temps or not ready():
            return
        self.live.move(root)
        self.done.append((root, temps[0].name, time.monotonic()))

    def check(self) -> None:
        assert len(self.done) == len(self.plan), (
            f"the scan ended before every move happened while it wrote "
            f"({len(self.done)} of {len(self.plan)}); first partial at "
            f"{self.first_partial}, moves {self.done}"
        )


@pytest.fixture
def make_live(qtbot: QtBot, tmp_path: Path) -> Iterator[Callable[..., Live]]:
    made: list[tuple[Live, StatProbe, TaskRegistry]] = []

    def make() -> Live:
        budget = MemoryBudget(512 * MiB)
        probe = StatProbe(timeout_s=2.0)
        root = tmp_path / f"cache{len(made)}" / "pyramids"

        def context() -> IoContext:
            ctx = IoContext(budget, stat_probe=probe, cache_root=root)
            cache = ctx.plot_cache
            assert cache is not None
            cache.min_free = 0  # decisions must not depend on this Mac's free disk
            return ctx

        io = IoService(context, mode="thread", check_payloads=True)
        worker = WorkerClient(budget)
        worker.start()
        tasks = TaskRegistry()
        browse = BrowseService(io, worker, tasks, budget, probe)
        settings = Settings(tmp_path / f"settings{len(made)}.ini")
        common: dict[str, Any] = {
            "io_scan_max_bytes": 0,  # every scan goes to the worker
            "min_cache_s": 0.0,  # every finished scan commits its file
            "partial_ms": PARTIAL_MS,
            "cache_root": root,
        }
        plots = PlotService(io, worker, browse, tasks, budget, settings, **common)
        stats = StatsService(io, worker, browse, tasks, budget, settings, **common)
        live = Live(qtbot, io, worker, browse, plots, stats, root)
        plots.updated.connect(live.updates.append)
        plots.opened.connect(live.opened.append)
        plots.cacheInfo.connect(live.infos.append)
        stats.updated.connect(live.stats_updates.append)
        made.append((live, probe, tasks))
        qtbot.waitUntil(lambda: worker.state == "ready", timeout=WAIT_MS)
        return live

    try:
        yield make
    finally:
        for live, probe, tasks in made:
            live.stats.shutdown()
            live.plots.shutdown()
            assert live.browse.shutdown(2.0) is True
            live.worker.close()
            probe.close()
            assert len(tasks) == 0
            live.plots.deleteLater()
            live.stats.deleteLater()


def _committed_name(temp_name: str) -> str:
    """``<16 hex>-<24 hex>.pyr.tmp.<pid>.<8 hex>`` -> ``<16 hex>-<24 hex>.pyr``."""
    return temp_name.split(".tmp.", 1)[0]


def _cache_files(folder: Path) -> list[Path]:
    return sorted(folder.glob("*.pyr*")) if folder.is_dir() else []


def _earlier_commit(live: Live, fixtures: FixtureStore) -> Path:
    """A committed file in the current root from a finished scan of another dataset."""
    fid = live.open(fixtures.path("pandas_store", "pandas_store.h5"))
    req = live.plot(fid, EARLIER)
    result = live.result(req.gen)
    assert result.cache_path is not None
    path = Path(result.cache_path)
    assert path.parent == live.root
    assert path.is_file()
    return path


def test_the_plot_scan_writing_while_the_root_moves_is_deleted_and_the_old_root_removed(
    make_live: Callable[..., Live], fixtures: FixtureStore, tmp_path: Path
) -> None:
    live = make_live()
    old = live.root
    earlier = _earlier_commit(live, fixtures)
    new = tmp_path / "moved" / "pyramids"
    fid = live.open(fixtures.path("huge_sparse", "huge_sparse.h5"))
    gen = live.plots.bump(VIEW)
    mover = Mover(live, old, [(new, _always)])
    live.plots.updated.connect(
        lambda u: mover.partial() if u.gen == gen and u.partial is not None else None
    )
    req = PlotRequest(VIEW, gen, fid, (SERIES,), None, "line", 1200, 800, GRID, 200_000, 8 * MiB)
    live.plots.open(req)
    opened = live.opened_of(gen)
    assert opened.flow == "worker_scan"
    assert opened.cache_dir == str(old)
    result = live.result(gen)
    mover.check()
    (_, temp_name, _) = mover.done[0]
    committed = old / _committed_name(temp_name)

    assert result.cache_path is None  # delivered without the dropped file
    assert result.stats[0].exact
    live.qtbot.waitUntil(lambda: not old.exists(), timeout=WAIT_MS)
    assert not committed.exists()
    assert not earlier.exists()  # cleared by clear_root of the former root
    assert old.parent.is_dir()  # only the pyramids folder goes
    drops = [label for label in live.labels() if label.startswith("plot cache drop ")]
    assert len(drops) == 1
    assert drops[0].endswith(committed.name)
    assert live.plots.former_roots() == (old,)
    assert live.stats.former_roots() == (old,)
    assert _cache_files(new) == []

    # Later scans use the new root, and nothing deletes their commits.
    req2 = live.plot(fid, SERIES)
    opened2 = live.opened_of(req2.gen)
    assert (opened2.flow, opened2.cache_dir) == ("worker_scan", str(new))
    result2 = live.result(req2.gen)
    assert result2.cache_path is not None
    kept = Path(result2.cache_path)
    assert kept.parent == new
    assert kept.name == committed.name  # the same key: the same column of the same file
    live.settle()
    assert kept.is_file()
    assert not old.exists()
    assert not list(tmp_path.rglob("*.tmp.*"))


def test_the_statistics_scan_writing_while_the_root_moves_is_deleted_and_the_old_root_removed(
    make_live: Callable[..., Live], fixtures: FixtureStore, tmp_path: Path
) -> None:
    live = make_live()
    old = live.root
    earlier = _earlier_commit(live, fixtures)
    new = tmp_path / "moved" / "pyramids"
    fid = live.open(fixtures.path("huge_sparse", "huge_sparse.h5"))
    gen = live.stats.bump(STATS_VIEW)
    mover = Mover(live, old, [(new, _always)])

    def on_stats(update: StatsUpdate) -> None:
        if update.gen == gen and update.columns[0].phase == "scanning":
            mover.partial()

    live.stats.updated.connect(on_stats)
    live.stats.request(StatsRequest(STATS_VIEW, gen, fid, (SERIES,), ("series_1e9",), 0))

    def exact() -> bool:
        return any(u.gen == gen and u.columns[0].phase == "exact" for u in live.stats_updates)

    live.qtbot.waitUntil(exact, timeout=WAIT_MS)
    mover.check()
    (_, temp_name, _) = mover.done[0]
    committed = old / _committed_name(temp_name)
    final = next(u for u in live.stats_updates if u.gen == gen and u.columns[0].phase == "exact")
    got = final.columns[0].stats
    assert got is not None
    assert got.exact
    assert got.rows == 1_000_000_000

    live.qtbot.waitUntil(lambda: not old.exists(), timeout=WAIT_MS)
    assert not committed.exists()
    assert not earlier.exists()
    assert old.parent.is_dir()
    drops = [label for label in live.labels() if label.startswith("stats cache drop ")]
    assert len(drops) == 1
    assert drops[0].endswith(committed.name)
    assert live.plots.former_roots() == (old,)
    assert live.stats.former_roots() == (old,)
    assert _cache_files(new) == []
    assert not list(tmp_path.rglob("*.tmp.*"))


def test_two_moves_during_one_scan_clear_both_former_roots(
    make_live: Callable[..., Live], fixtures: FixtureStore, tmp_path: Path
) -> None:
    """A -> B -> C while the scan writes in A. B was created (as ``check_cache_dir`` creates a
    chosen folder) and never written: its ``clear_root`` removes it; A's commit is deleted and A
    removed once that commit is gone (coalescing keys per root: both clears run)."""
    live = make_live()
    a = live.root
    _earlier_commit(live, fixtures)
    b = tmp_path / "b" / "pyramids"
    c = tmp_path / "c" / "pyramids"
    b.mkdir(parents=True)
    fid = live.open(fixtures.path("huge_sparse", "huge_sparse.h5"))
    gen = live.plots.bump(VIEW)
    mover = Mover(live, a, [(b, _always), (c, _always)])
    live.plots.updated.connect(
        lambda u: mover.partial() if u.gen == gen and u.partial is not None else None
    )
    live.plots.open(
        PlotRequest(VIEW, gen, fid, (SERIES,), None, "line", 1200, 800, GRID, 200_000, 8 * MiB)
    )
    result = live.result(gen)
    mover.check()
    (_, temp_name, _) = mover.done[0]
    committed = a / _committed_name(temp_name)

    assert result.cache_path is None
    live.qtbot.waitUntil(lambda: not a.exists() and not b.exists(), timeout=WAIT_MS)
    assert not committed.exists()
    assert live.plots.former_roots() == (a, b)
    assert live.stats.former_roots() == (a, b)
    live.settle()
    assert sum(1 for info in live.infos if info.op == "clear_root") == 2
    assert _cache_files(c) == []
    assert not list(tmp_path.rglob("*.tmp.*"))


def test_moving_back_to_the_root_a_scan_writes_in_keeps_its_commit(
    make_live: Callable[..., Live], fixtures: FixtureStore, tmp_path: Path
) -> None:
    """A -> B while the scan writes in A; ``clear_root(A)`` runs (the live temporary is kept);
    then B -> A while the scan still writes. A is the current root again: its commit is not
    dropped, the result carries it, and a new plot of the column opens it from the cache."""
    live = make_live()
    a = live.root
    b = tmp_path / "b" / "pyramids"
    b.mkdir(parents=True)
    fid = live.open(fixtures.path("huge_sparse", "huge_sparse.h5"))
    gen = live.plots.bump(VIEW)

    def a_cleared() -> bool:
        return any(info.op == "clear_root" for info in live.infos)

    mover = Mover(live, a, [(b, _always), (a, a_cleared)])
    live.plots.updated.connect(
        lambda u: mover.partial() if u.gen == gen and u.partial is not None else None
    )
    live.plots.open(
        PlotRequest(VIEW, gen, fid, (SERIES,), None, "line", 1200, 800, GRID, 200_000, 8 * MiB)
    )
    result = live.result(gen)
    mover.check()
    live.settle()

    assert result.cache_path is not None
    kept = Path(result.cache_path)
    assert kept.parent == a
    assert kept.is_file()
    assert not any("cache drop " in label for label in live.labels())
    assert live.plots.former_roots() == (b,)
    assert live.stats.former_roots() == (b,)
    live.qtbot.waitUntil(lambda: not b.exists(), timeout=WAIT_MS)  # B's clear_root removed it

    req2 = live.plot(fid, SERIES)
    opened2 = live.opened_of(req2.gen)
    assert opened2.flow == "cached"
    assert opened2.ys[0].cache_path == str(kept)
    assert opened2.cache_dir == str(a)
    assert not list(tmp_path.rglob("*.tmp.*"))


def test_a_scan_stopped_after_the_move_leaves_no_old_root(
    make_live: Callable[..., Live], fixtures: FixtureStore, tmp_path: Path
) -> None:
    """The scan writes in A; the root moves to B; ``clear_root(A)`` runs while the live
    temporary keeps A non-empty; then the plot is cancelled (another dataset chosen), so the
    worker aborts its writer and no commit ever reaches a service. Nothing of the old cache may
    remain: no temporary, no committed file and no folder (3.5.3 "the folder removed when
    empty", 11.1 #6 "Moving the cache folder deletes the old folder's cache files")."""
    live = make_live()
    a = live.root
    _earlier_commit(live, fixtures)
    b = tmp_path / "b" / "pyramids"
    fid = live.open(fixtures.path("huge_sparse", "huge_sparse.h5"))
    gen = live.plots.bump(VIEW)

    def cleared() -> bool:
        return any(info.op == "clear_root" for info in live.infos)

    stopped: list[float] = []

    def stop() -> None:  # once the former root was cleared around the live temporary
        if stopped or not cleared() or not live.temps(a):
            return
        live.plots.cancel(VIEW)
        stopped.append(time.monotonic())

    mover = Mover(live, a, [(b, _always)])

    def on_update(update: PlotUpdate) -> None:
        if update.gen == gen and update.partial is not None:
            mover.partial()
            QTimer.singleShot(0, stop)

    live.plots.updated.connect(on_update)
    live.plots.open(
        PlotRequest(VIEW, gen, fid, (SERIES,), None, "line", 1200, 800, GRID, 200_000, 8 * MiB)
    )
    live.qtbot.waitUntil(lambda: bool(stopped), timeout=WAIT_MS)
    mover.check()
    live.qtbot.waitUntil(lambda: not live.temps(a), timeout=WAIT_MS)  # the writer aborted
    live.settle()
    assert not any(u.gen == gen and u.result is not None for u in live.updates)
    assert _cache_files(a) == []
    assert live.plots.former_roots() == (a,)
    live.qtbot.wait(300)  # anything submitted on the cancel's reply runs now
    live.settle()
    assert not a.exists(), (
        f"the former root {a} is left behind (contents: {sorted(p.name for p in a.iterdir())})"
    )


def test_a_former_root_holding_a_users_file_keeps_it_while_the_commit_is_deleted(
    make_live: Callable[..., Live], fixtures: FixtureStore, tmp_path: Path
) -> None:
    """Only the two cache name patterns are ever deleted (4.2.5): a file of the user's in the
    old root survives the clear and the drop, so that folder stays; the commit is gone."""
    live = make_live()
    a = live.root
    a.mkdir(parents=True, exist_ok=True)
    mine = a / "notes.txt"
    mine.write_text("mine\n", encoding="utf-8")
    look_alike = a / "0123456789abcdef-0123456789abcdef01234567.pyr.bak"
    look_alike.write_bytes(b"x")
    b = tmp_path / "b" / "pyramids"
    fid = live.open(fixtures.path("huge_sparse", "huge_sparse.h5"))
    gen = live.plots.bump(VIEW)
    mover = Mover(live, a, [(b, _always)])
    live.plots.updated.connect(
        lambda u: mover.partial() if u.gen == gen and u.partial is not None else None
    )
    live.plots.open(
        PlotRequest(VIEW, gen, fid, (SERIES,), None, "line", 1200, 800, GRID, 200_000, 8 * MiB)
    )
    result = live.result(gen)
    mover.check()
    committed = a / _committed_name(mover.done[0][1])
    assert result.cache_path is None
    live.qtbot.waitUntil(lambda: not committed.exists(), timeout=WAIT_MS)
    live.settle()
    assert mine.read_text(encoding="utf-8") == "mine\n"
    assert look_alike.read_bytes() == b"x"
    assert sorted(p.name for p in a.iterdir()) == sorted([mine.name, look_alike.name])


def _wait_for_commit(folder: Path, name: str, timeout_s: float = 60.0) -> bool:
    """Block this (UI) thread until the worker renamed its temporary to ``name`` in ``folder``:
    the worker's ``ScanResult`` is then on its way, but no reply can be delivered meanwhile."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if (folder / name).is_file():
            return True
        time.sleep(0.002)
    return False


@pytest.mark.parametrize("service", ["plot", "stats"])
def test_a_commit_into_a_former_root_answered_after_its_view_moved_on_is_deleted(
    make_live: Callable[..., Live], fixtures: FixtureStore, tmp_path: Path, service: str
) -> None:
    """Rule 72 on the stale path. The scan writes in A; the root moves to B and A's
    ``clear_root`` runs (the live temporary keeps A). The scan then commits into A at the moment
    the user moves the view on (here: the UI thread waits for the commit, then bumps the view),
    so the receiving service gets a ``ScanResult`` for a stale generation. The file it reports
    still lies in a former root nobody clears again: the service must delete it anyway."""
    live = make_live()
    a = live.root
    b = tmp_path / "b" / "pyramids"
    fid = live.open(fixtures.path("huge_sparse", "huge_sparse.h5"))
    view: ViewKey = VIEW if service == "plot" else STATS_VIEW

    def cleared() -> bool:
        return any(info.op == "clear_root" for info in live.infos)

    raced: list[str] = []
    mover = Mover(live, a, [(b, _always)])

    def race() -> None:  # after A's clear_root, while the scan still writes in A
        if raced or not mover.done or not cleared():
            return
        temps = live.temps(a)
        if not temps:
            return
        name = _committed_name(temps[0].name)
        raced.append(name)
        assert _wait_for_commit(a, name), "the scan never committed"
        if service == "plot":
            live.plots.bump(view)  # another dataset chosen: this scan's reply is stale
        else:
            live.stats.bump(view)

    def partial() -> None:
        mover.partial()
        QTimer.singleShot(0, race)

    if service == "plot":
        gen = live.plots.bump(view)
        live.plots.updated.connect(
            lambda u: partial() if u.gen == gen and u.partial is not None else None
        )
        live.plots.open(
            PlotRequest(view, gen, fid, (SERIES,), None, "line", 1200, 800, GRID, 200_000, 8 * MiB)
        )
    else:
        gen = live.stats.bump(view)
        live.stats.updated.connect(
            lambda u: partial() if u.gen == gen and u.columns[0].phase == "scanning" else None
        )
        live.stats.request(StatsRequest(view, gen, fid, (SERIES,), ("series_1e9",), 0))
    live.qtbot.waitUntil(lambda: bool(raced), timeout=WAIT_MS)
    mover.check()
    committed = a / raced[0]
    live.qtbot.wait(300)  # the stale reply and anything it submits
    live.settle()
    assert not committed.exists(), (
        f"the scan's commit into the former root stays: {committed} "
        f"(folder contents: {sorted(p.name for p in a.iterdir())})"
    )
    assert not a.exists()
