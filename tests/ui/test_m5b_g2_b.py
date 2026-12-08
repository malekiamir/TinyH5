"""Milestone 5b gate 2 (b): ``SearchPane`` + ``SearchController`` (W2-C) on the real
``SearchService`` (W2-A) and the real worker (contract 3.3, 3.7, 3.9, 5.1, 8.2-8.4).

Everything below the pane is the product's: ``app.build_services`` (thread-mode I/O, the real
``WorkerClient`` and its spawned child, ``BrowseService``, ``TaskRegistry``), a real
``FlatTreeModel`` connected to that browse service first (``connect_browse``), and
``SearchService(worker, browse, tasks)`` as W3-A will build it. The browse service's
``PageRouter`` has ``max_hold_ms=0`` (as ``build_services`` documents for tests), so every tree
page past a group's first goes to the worker, where it competes with the search.

Files: the ci ``zoo.h5`` and ``wide_group.h5``, and a tmp store with one old-style group of
150,000 links (PL1's realistic names, all hard links to one dataset), whose whole-file search
takes long enough (about 0.6 s in the child) to stop it, and to page the tree, in the middle of
its walk. Every finished search is compared hit for hit with the in-process oracle
(``tests.fakes.search.run_search``: ``search_scan`` run to its end without a worker).

The duty: streaming (appends through ``rowsInserted`` only, at most one per
``SEARCH_UI_APPEND_MS``, the pane's 5.1 texts), the 10,000 cap (wide_group "c00"), Stop
≤ 200 ms (the click to the child's ``Cancelled`` reply reaching the UI thread, median of 5 per
point, 8.4; nothing appended after the click), a tree page answered during the search (request
to ``pageApplied`` ≤ ``ui_limit(150)`` ms, F1's limit, while the search still runs; the
search's hits unchanged by the interleaving). Then the integration seams the agents' local
stubs could not see: Return while a search runs, the file closed, refreshed or restarted under
a search, the task's Cancel, another file closed, activation and the leases.

Timing limits use ``tests.timing.ui_limit`` (strict with ``TINYH5_STRICT_TIMING=1``); the
measured numbers are printed and attached to the JUnit report.
"""

from __future__ import annotations

import itertools
import shutil
import statistics
import sys
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, cast

import h5py
import numpy as np
import pytest
import shiboken6
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QWidget
from pytestqt.qtbot import QtBot

from tests.conftest import make_gone, vanishing_folder
from tests.fakes.search import run_search
from tests.services.palette_names import realistic_names
from tests.timing import ui_limit
from tests.ui.conftest import kill_now
from tinyh5.core.budget import (
    DECODED_STRINGS,
    HDF5_CACHES,
    PLOT_BUFFERS,
    READ_SCRATCH,
    MemoryBudget,
)
from tinyh5.core.util import MiB
from tinyh5.services.page_cost import PageRouter
from tinyh5.services.paths import AppPaths
from tinyh5.services.search_service import SearchService
from tinyh5.services.search_types import (
    SEARCH_MAX_RESULTS,
    SEARCH_RESULT_MAX_BYTES,
    SEARCH_UI_APPEND_MS,
    SearchHit,
    SearchSpec,
)
from tinyh5.services.settings import Settings
from tinyh5.services.types import Kind
from tinyh5.services.worker_protocol import WReply
from tinyh5.ui.errors import ErrorPresenter
from tinyh5.ui.search.controller import SearchController, SearchViewState
from tinyh5.ui.search.model import SearchResultsModel
from tinyh5.ui.search.pane import (
    RESTARTED_TEXT,
    SearchPane,
    cap_text,
    changed_text,
    closed_text,
    counts_text,
    done_title,
    no_match_title,
    running_title,
    stopped_title,
)
from tinyh5.ui.tree.model import FlatTreeModel, FNode, connect_browse

pytestmark = pytest.mark.gui

WAIT_MS = 30_000
#: Links of the store's old-style group ``/g``.
STORE_LINKS = 150_000
#: Stop and page measurements per point (8.4: median of 5).
RUNS = 5
#: Tries per measurement when the search ended before the stop or the page reached the child.
TRIES = 20
#: Slack on the append interval: the controller's timer is a precise single shot on
#: ``time.monotonic``; the rows are stamped with ``time.perf_counter`` here.
APPEND_SLACK_MS = 3.0


# ---------------------------------------------------------------------------------- files
def _unique(names: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for i, name in enumerate(names):
        n = name if name not in seen else f"{name}_{i}"
        seen.add(n)
        out.append(n)
    return out


def write_store(path: Path, links: int = STORE_LINKS) -> list[str]:
    """``/d`` (int8, one element) and the old-style group ``/g`` holding ``links`` hard links
    to it, named by PL1's generator; returns the names in creation order."""
    names = _unique(realistic_names(links))
    with h5py.File(path, "w") as f:  # libver earliest: a symbol-table (old-style) group
        f.create_dataset("d", data=np.zeros(1, np.int8))
        gid = f.create_group("g").id
        for name in names:
            gid.links.create_hard(name.encode("utf-8"), f.id, b"/d")
    return names


@pytest.fixture(scope="module")
def store(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    folder = tmp_path_factory.mktemp("g2b-store")
    path = folder / "store.h5"
    write_store(path)
    yield path
    path.unlink(missing_ok=True)


_ORACLE: dict[tuple[str, str, bool, bool], list[SearchHit]] = {}


def oracle(
    path: Path, text: str, *, attr_names: bool = False, attr_values: bool = False
) -> list[SearchHit]:
    """The in-process search's hits (``run_search``), cached per file and query."""
    key = (str(path), text, attr_names, attr_values)
    hits = _ORACLE.get(key)
    if hits is None:
        hits = run_search(path, SearchSpec(1, text, attr_names, attr_values)).hits()
        _ORACLE[key] = hits
    return hits


def report(record: Callable[[str, object], None], label: str, **numbers: float) -> None:
    for key, value in numbers.items():
        record(f"{label}:{key}", round(value, 3))
    text = ", ".join(f"{k} {v:.2f}" for k, v in numbers.items())
    sys.stderr.write(f"\n[g2b timing] {label}: {text}\n")


# ---------------------------------------------------------------------------------- rig
class Rig:
    """The real services, a tree model, the search service and the pane (module notes)."""

    def __init__(
        self,
        qtbot: QtBot,
        icons_theme: Any,
        settings: Settings,
        app_paths: AppPaths,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from tinyh5.app import build_services

        self.qtbot = qtbot
        self.settings = settings
        self.budget = MemoryBudget(512 * MiB)
        self.router = PageRouter(max_hold_ms=0)
        services: Any = build_services(
            self.budget, app_paths, start_worker=True, check_payloads=True, router=self.router
        )
        client: Any = services.worker
        self.services = services
        self.browse: Any = services.browse
        self.client = client
        self.tasks: Any = services.tasks
        # the tree first: "Call it before connecting anything else to the service"
        self.tree = FlatTreeModel(self.browse, self.budget, router=self.router)
        connect_browse(self.tree, self.browse)
        self.search = SearchService(self.client, self.browse, self.tasks)
        self.host = QWidget()
        self.model = SearchResultsModel(self.budget, icons_theme.icons, self.host)
        self.file: tuple[int, str] | None = None
        self.controller = SearchController(
            self.search, self.model, lambda: self.file, settings, self.host
        )
        self.pane = SearchPane(
            self.controller, icons_theme.theme, icons_theme.icons, ErrorPresenter(), self.host
        )
        self.pane.resize(360, 600)
        self.host.resize(360, 600)
        self.host.show()
        qtbot.waitExposed(self.host)
        # what reaches the pane and the UI thread, stamped
        self.appends: list[tuple[float, int]] = []
        self.resets = 0
        self.model.rowsInserted.connect(self._on_rows)
        self.model.modelReset.connect(self._on_reset)
        self.states: list[SearchViewState] = []
        self.controller.stateChanged.connect(self.states.append)
        self.activated: list[object] = []
        self.controller.activated.connect(self.activated.append)
        self.pages: list[tuple[float, str, int, str]] = []  # (t, group path, start, phase)
        self.tree.pageApplied.connect(self._on_page)
        # every reply of the child, stamped on the UI thread (the Cancelled of a stop included,
        # which the client drops: the service cancelled without keep_reply)
        self.replies: dict[int, tuple[float, WReply]] = {}
        original = client._on_reply

        def spy(epoch: int, reply: WReply) -> None:
            self.replies.setdefault(reply.rid, (time.perf_counter(), reply))
            original(epoch, reply)

        monkeypatch.setattr(client, "_on_reply", spy)
        qtbot.waitUntil(lambda: self.client.state == "ready", timeout=WAIT_MS)
        self.pid = self.client.pid

    # -- recorders ------------------------------------------------------------------------------
    def _on_rows(self, *_args: object) -> None:
        self.appends.append((time.perf_counter(), self.model.rowCount()))

    def _on_reset(self) -> None:
        self.resets += 1

    def _on_page(self, event: object) -> None:
        ref, start, _count = cast("Any", event)
        self.pages.append((time.perf_counter(), str(ref.path), int(start), self.state().phase))

    # -- files and the tree ---------------------------------------------------------------------
    def open(self, path: Path) -> int:
        fid: int = self.browse.open_file(str(path))
        self.qtbot.waitUntil(
            lambda: (
                self.browse.file_info(fid) is not None and self.tree.file_kind(fid) == Kind.FILE
            ),
            timeout=WAIT_MS,
        )
        info = self.browse.file_info(fid)
        assert info is not None
        self.file = (fid, info.display_name)
        self.controller.refresh_availability()
        return fid

    def expand(self, fid: int, path: str) -> FNode:
        for step in ("/", path):
            flat = self.tree.flat_row_of(fid, step)
            assert flat is not None, step
            self.tree.expand_row(flat)
        node = self.tree.node_for(fid, path)
        assert node is not None, path
        self.qtbot.waitUntil(lambda: bool(node.names) or node.exhausted, timeout=WAIT_MS)
        return node

    # -- searching -------------------------------------------------------------------------------
    def state(self) -> SearchViewState:
        return self.controller.state()

    def running_rid(self) -> int:
        running = self.search._search
        assert running is not None
        assert running.rid > 0
        return running.rid

    def wait_end(self) -> SearchViewState:
        self.qtbot.waitUntil(
            lambda: self.state().phase != "running" and self.controller.pending() == 0,
            timeout=WAIT_MS,
        )
        QApplication.processEvents()
        return self.state()

    def wait_page(self, path: str, start: int, since: int) -> tuple[float, str]:
        """``(time, search phase)`` of the first ``pageApplied`` of ``path`` at ``start`` among
        the pages recorded from index ``since`` on."""

        def found() -> bool:
            return any(p[1] == path and p[2] == start for p in self.pages[since:])

        self.qtbot.waitUntil(found, timeout=WAIT_MS)
        t, _path, _start, phase = next(
            p for p in self.pages[since:] if p[1] == path and p[2] == start
        )
        return t, phase

    def in_flight(self, rid: int) -> bool:
        """The client sent request ``rid`` to the child (a cancel of a request not sent yet
        sends nothing: the writer skips it)."""
        shared = self.client._shared
        with shared.lock:
            return rid in shared.sent

    def wait_reply(self, rid: int) -> tuple[float, WReply]:
        self.qtbot.waitUntil(lambda: rid in self.replies, timeout=WAIT_MS)
        return self.replies[rid]

    def close(self) -> None:
        self.pane.release()
        assert self.model.nbytes == 0, "the results lease outlived the pane"
        self.search.shutdown()
        self.tree.close()
        clean = self.services.shutdown(2.0)
        assert clean, "the I/O thread did not stop within 2 s"
        for account in (HDF5_CACHES, READ_SCRATCH, PLOT_BUFFERS, DECODED_STRINGS):
            assert self.budget.used(account) == 0, (account, self.budget.snapshot())
        self.host.close()
        for obj in (self.host, self.tree, self.search):
            if shiboken6.isValid(obj):
                shiboken6.delete(obj)


@pytest.fixture
def rig(
    qtbot: QtBot,
    icons_theme: Any,
    settings: Settings,
    app_paths: AppPaths,
    monkeypatch: pytest.MonkeyPatch,
    *,
    app_runtime: None,
) -> Iterator[Rig]:
    del app_runtime
    r = Rig(qtbot, icons_theme, settings, app_paths, monkeypatch)
    try:
        yield r
    finally:
        r.close()


@pytest.fixture
def zoo(ci_fixture_path: Callable[[str], Path]) -> Path:
    return ci_fixture_path("zoo.h5")


@pytest.fixture
def wide(ci_fixture_path: Callable[[str], Path]) -> Path:
    return ci_fixture_path("wide_group.h5")


def _intervals(appends: list[tuple[float, int]]) -> list[float]:
    return [(b[0] - a[0]) * 1000.0 for a, b in itertools.pairwise(appends)]


# ---------------------------------------------------------------------------------- streaming
@pytest.mark.parametrize(
    ("text", "attrs"),
    [("a", False), ("a", True), ("temp", False), ("/netcdf_dsg/t", False), ("*TEMP*", True)],
    ids=["names", "attributes", "temp", "path-scope", "glob-attributes"],
)
def test_zoo_searches_equal_the_oracle(rig: Rig, zoo: Path, text: str, attrs: bool) -> None:
    """zoo.h5 through the pane: the rows equal the in-process search hit for hit; the done
    header is 5.1's; rows arrive only through ``rowsInserted`` after the start's reset."""
    rig.settings.set_search_attr_names(attrs)
    rig.settings.set_search_attr_values(attrs)
    rig.open(zoo)
    rig.pane.start(text)
    assert rig.state().phase == "running"
    assert rig.pane.title.text() == running_title("zoo.h5", text)
    resets = rig.resets
    state = rig.wait_end()
    assert state.phase == "done", state
    assert rig.resets == resets, "a model reset during the search"
    expected = oracle(zoo, text, attr_names=attrs, attr_values=attrs)
    assert list(rig.model.hits()) == expected
    assert state.matches == len(expected)
    assert state.stopped is None
    assert rig.pane.title.text() == done_title(len(expected), text, "zoo.h5")
    assert len(rig.tasks) == 0


def test_streaming_a_long_search_appends_at_most_every_100_ms(
    rig: Rig, store: Path, record_property: Callable[[str, object], None]
) -> None:
    """The 150,000-link store, glob ``*77`` (hits spread over the whole walk): several parts
    stream into several appends, each at least ``SEARCH_UI_APPEND_MS`` after the previous one,
    no reset during the search, the running header counts what was received, and the final
    rows equal the oracle."""
    rig.open(store)
    rig.pane.start("*77")
    resets = rig.resets
    seen_running: list[SearchViewState] = []

    def running_counts() -> bool:
        s = rig.state()
        if s.phase == "running" and s.links > 0:
            seen_running.append(s)
        return s.phase != "running"

    rig.qtbot.waitUntil(running_counts, timeout=WAIT_MS)
    state = rig.wait_end()
    assert state.phase == "done", state
    expected = oracle(store, "*77")
    assert len(expected) > 100
    assert list(rig.model.hits()) == expected
    assert rig.resets == resets
    gaps = _intervals(rig.appends)
    report(
        record_property,
        "streaming store *77",
        appends=len(rig.appends),
        min_gap_ms=min(gaps) if gaps else float("nan"),
        links=state.links,
        elapsed_ms=state.elapsed_ms,
    )
    assert len(rig.appends) >= 3, "the search did not stream (one append at the end)"
    assert min(gaps) >= SEARCH_UI_APPEND_MS - APPEND_SLACK_MS, gaps
    assert seen_running, "no running state with counters was shown"
    assert all(s.links <= state.links and s.matches <= state.matches for s in seen_running)


# ---------------------------------------------------------------------------------- the cap
def test_wide_group_c00_stops_at_the_cap(
    rig: Rig, wide: Path, record_property: Callable[[str, object], None]
) -> None:
    """wide_group.h5 "c00": the child stops at 10,000 (``"results"``); the pane shows 10,000
    rows equal to the oracle's, the done header and the cap banner of 5.1; the lease stays
    within 8 MiB and is given back by Clear. A second run holds the same lease (no growth)."""
    rig.open(wide)
    leases: list[int] = []
    for _ in range(2):
        rig.pane.start("c00")
        state = rig.wait_end()
        assert state.phase == "done", state
        assert state.stopped == "results"
        assert rig.model.rowCount() == SEARCH_MAX_RESULTS
        expected = oracle(wide, "c00")
        assert len(expected) == SEARCH_MAX_RESULTS
        assert list(rig.model.hits()) == expected
        assert state.links == 11_261
        assert state.groups == 1_028
        assert rig.pane.title.text() == done_title(SEARCH_MAX_RESULTS, "c00", "wide_group.h5")
        assert rig.pane.cap_banner.isVisible()
        assert cap_text("results", SEARCH_MAX_RESULTS) == (
            "Showing the first 10,000 matches. Refine the search to see the rest."
        )
        assert rig.model.nbytes <= SEARCH_RESULT_MAX_BYTES
        leases.append(rig.model.nbytes)
    report(record_property, "wide c00 lease", lease_bytes=leases[0])
    assert leases[0] == leases[1]
    rig.controller.clear()
    assert rig.model.nbytes == 0
    assert rig.state().phase == "idle"


# ---------------------------------------------------------------------------------- Stop
def _stop_once(rig: Rig, text: str, *, mid: bool) -> tuple[float, float, int] | None:
    """Start ``text``; stop it at once (``mid`` False) or after a part with counters arrived;
    ``(ms click -> pane stopped, ms click -> child's Cancelled on the UI thread, rows at the
    click)`` or None when the search ended before the stop."""
    rig.pane.start(text)
    rid = rig.running_rid()
    rig.qtbot.waitUntil(lambda: rig.in_flight(rid) or rid in rig.replies, timeout=WAIT_MS)
    if mid:
        rig.qtbot.waitUntil(
            lambda: rig.state().phase != "running" or rig.state().links > 0, timeout=WAIT_MS
        )
    if rig.state().phase != "running":
        rig.wait_end()
        return None
    rows = rig.model.rowCount()
    assert rig.pane.stop_button.isVisible()
    t0 = time.perf_counter()
    rig.pane.stop_button.click()
    t_ui = time.perf_counter()
    assert rig.state().phase == "stopped"
    t_reply, reply = rig.wait_reply(rid)
    if reply.ok:  # the search ended in the child before the CANCEL arrived
        return None
    assert reply.error is not None
    assert reply.error.kind == "Cancelled", reply.error
    return (t_ui - t0) * 1000.0, (t_reply - t0) * 1000.0, rows


def _measure_stops(rig: Rig, text: str, *, mid: bool) -> list[float]:
    latencies: list[float] = []
    tries = 0
    while len(latencies) < RUNS:
        tries += 1
        assert tries <= TRIES, f"the search kept ending before the stop ({text!r}, mid={mid})"
        got = _stop_once(rig, text, mid=mid)
        if got is None:
            continue
        ui_ms, reply_ms, rows = got
        assert ui_ms <= ui_limit(50.0), ui_ms
        latencies.append(reply_ms)
        # nothing is appended after the click, the stopped header stays
        rig.qtbot.wait(int(SEARCH_UI_APPEND_MS * 2.5))
        state = rig.state()
        assert state.phase == "stopped", state
        assert rig.model.rowCount() == rows
        assert rig.pane.title.text() == stopped_title(rows)
        assert rig.pane.detail.text() == counts_text(rows, state.links, state.groups)
        assert not rig.pane.progress.isVisible()
        assert len(rig.tasks) == 0
    return latencies


def test_stop_within_200_ms(
    rig: Rig, wide: Path, store: Path, record_property: Callable[[str, object], None]
) -> None:
    """Stop (the pane's button) → the pane says "Search stopped" at once, and the child's
    ``Cancelled`` reaches the UI thread ≤ 200 ms later (median of 5, 8.4): at the plan of a
    wide_group.h5 search, and in the middle of the store's 150,000-link old-style group (a
    part with counters seen first). The worker is never killed (pid unchanged)."""
    rig.open(wide)
    plan_wide = _measure_stops(rig, "zzz", mid=False)
    rig.open(store)
    plan_store = _measure_stops(rig, "zzz", mid=False)
    mid_store = _measure_stops(rig, "zzz", mid=True)
    numbers: dict[str, float] = {}
    for label, values in (
        ("plan_wide", plan_wide),
        ("plan_store", plan_store),
        ("mid_store", mid_store),
    ):
        numbers[f"{label}_median_ms"] = statistics.median(values)
        numbers[f"{label}_max_ms"] = max(values)
    report(record_property, "stop to Cancelled", **numbers)
    for values in (plan_wide, plan_store, mid_store):
        assert statistics.median(values) <= ui_limit(200.0), values
    assert rig.client.pid == rig.pid, "the worker was killed (3 s backstop) by a stop"


# ---------------------------------------------------------------------------------- tree pages
def _page_during(rig: Rig, node: FNode, base: int, text: str) -> tuple[float, str] | None:
    """Start ``text``, wait for its first part, then move ``node``'s window to ``base`` (a
    worker PAGE at VISIBLE); ``(ms request -> pageApplied, search phase then)`` or None when
    the search ended before the page was requested."""
    rig.pane.start(text)
    rig.qtbot.waitUntil(
        lambda: rig.state().phase != "running" or rig.state().links > 0, timeout=WAIT_MS
    )
    if rig.state().phase != "running":
        rig.wait_end()
        return None
    since = len(rig.pages)
    t0 = time.perf_counter()
    rig.tree.rebase(node, base)
    t1, phase = rig.wait_page(node.path(), base, since)
    assert node.base == base, "the page was not applied"
    assert node.names
    return (t1 - t0) * 1000.0, phase


def test_tree_pages_are_answered_during_a_search(
    rig: Rig, store: Path, record_property: Callable[[str, object], None]
) -> None:
    """While the store is searched, five tree pages of ``/g`` (worker PAGEs of 10,000 links at
    indexes 1,000-81,000) are each answered ≤ ``ui_limit(150)`` ms after the request (F1) while
    the search still runs; a search with pages interleaved still equals the oracle."""
    fid = rig.open(store)
    node = rig.expand(fid, "/g")
    assert node.base == 0
    assert len(node.names) > 0
    waits: list[float] = []
    tries = 0
    base = 1_000
    while len(waits) < RUNS:
        tries += 1
        assert tries <= TRIES
        got = _page_during(rig, node, base, "zzz")
        if got is None:
            continue
        ms, phase = got
        assert phase == "running", "the page waited for the search to end"
        waits.append(ms)
        base += 20_000
        rig.pane.stop_button.click()
    report(
        record_property,
        "page during store search",
        median_ms=statistics.median(waits),
        max_ms=max(waits),
    )
    assert max(waits) <= ui_limit(150.0), waits
    # interleaved pages do not change what the search finds
    rig.pane.start("*77")
    for k in range(3):
        rig.qtbot.waitUntil(
            lambda: rig.state().phase != "running" or rig.state().links > 0, timeout=WAIT_MS
        )
        if rig.state().phase != "running":
            break
        rig.tree.rebase(node, 3_000 + 10_000 * k)
        rig.qtbot.waitUntil(lambda: bool(node.names), timeout=WAIT_MS)
    state = rig.wait_end()
    assert state.phase == "done"
    assert list(rig.model.hits()) == oracle(store, "*77")
    assert rig.client.pid == rig.pid


def test_a_wide_group_page_sent_with_the_search_is_answered_first(
    rig: Rig, wide: Path, record_property: Callable[[str, object], None]
) -> None:
    """wide_group.h5: a page of ``/wide`` requested right after the search's start (the child
    gets the SEARCH first) is applied while the search still runs, ≤ ``ui_limit(150)`` ms; the
    search then completes with the oracle's hits."""
    fid = rig.open(wide)
    node = rig.expand(fid, "/wide")
    waits: list[float] = []
    for k in range(RUNS):
        rig.pane.start("c0012")
        since = len(rig.pages)
        t0 = time.perf_counter()
        base = 1_000 + 2_000 * k
        rig.tree.rebase(node, base)
        t1, phase = rig.wait_page(node.path(), base, since)
        waits.append((t1 - t0) * 1000.0)
        assert phase == "running", f"run {k}: the page was applied after the search ended"
        state = rig.wait_end()
        assert state.phase == "done"
        assert list(rig.model.hits()) == oracle(wide, "c0012")
    report(
        record_property,
        "page with wide search",
        median_ms=statistics.median(waits),
        max_ms=max(waits),
    )
    assert max(waits) <= ui_limit(150.0), waits


# ---------------------------------------------------------------------------------- seams
def test_return_while_running_replaces_the_search(rig: Rig, store: Path) -> None:
    """A second Return while the store is searched: one search at a time, only the second
    query's rows (no part of the first leaks in), one task."""
    rig.open(store)
    rig.pane.start("c0")
    rig.qtbot.waitUntil(lambda: rig.state().links > 0 or rig.state().phase != "running")
    rig.pane.start("*77")
    assert len(rig.tasks) == 1
    state = rig.wait_end()
    assert state.phase == "done"
    assert state.query == "*77"
    assert list(rig.model.hits()) == oracle(store, "*77")
    assert len(rig.tasks) == 0


def test_the_task_cancel_stops_the_search(rig: Rig, store: Path) -> None:
    """The task's Cancel (the task indicator) stops the search: ``Cancelled`` on the next pass
    turns the pane to "Search stopped"; nothing is appended after it."""
    rig.open(store)
    rig.pane.start("*7")
    rig.qtbot.waitUntil(lambda: rig.state().links > 0 or rig.state().phase != "running")
    if rig.state().phase != "running":
        pytest.fail("the search ended before its first part")
    running = rig.search._search
    assert running is not None
    assert running.task is not None
    rid = running.rid
    rig.tasks.cancel(running.task)
    rig.qtbot.waitUntil(lambda: rig.state().phase == "stopped", timeout=WAIT_MS)
    rows = rig.model.rowCount()
    assert rig.pane.title.text() == stopped_title(rig.state().matches)
    _t, reply = rig.wait_reply(rid)
    assert reply.error is not None
    assert reply.error.kind == "Cancelled"
    rig.qtbot.wait(250)
    assert rig.model.rowCount() == rows
    assert rig.state().phase == "stopped"


def test_closing_the_file_during_a_search(rig: Rig, store: Path, zoo: Path) -> None:
    """Closing another file leaves the search alone; closing the searched file ends it with
    5.1's "was closed" state, its rows cleared, its task gone, nothing appended later."""
    zoo_id = rig.open(zoo)
    fid = rig.open(store)
    rig.pane.start("*77")
    rig.qtbot.waitUntil(lambda: rig.state().links > 0 or rig.state().phase != "running")
    rig.browse.close_file(zoo_id)
    state = rig.wait_end()
    assert state.phase == "done", state
    assert list(rig.model.hits()) == oracle(store, "*77")
    rig.pane.start("*7")
    rig.qtbot.waitUntil(lambda: rig.state().links > 0 or rig.state().phase != "running")
    assert rig.state().phase == "running"
    rig.browse.close_file(fid)
    rig.file = None
    rig.qtbot.waitUntil(lambda: rig.state().phase != "running", timeout=WAIT_MS)
    state = rig.state()
    assert (state.phase, state.notice) == ("stopped", "closed"), state
    assert rig.model.rowCount() == 0
    assert rig.pane.empty_state.title() == closed_text("store.h5")
    rig.qtbot.wait(250)
    assert rig.model.rowCount() == 0
    assert len(rig.tasks) == 0


def test_refreshing_the_file_during_a_search(rig: Rig, store: Path) -> None:
    """Refresh under a running search: the results so far stay, the "changed on disk" banner
    of 5.1 shows; Search Again (after the refresh) gives the oracle's hits."""
    fid = rig.open(store)
    rig.pane.start("*77")
    rig.qtbot.waitUntil(lambda: rig.state().links > 0 or rig.state().phase != "running")
    assert rig.state().phase == "running"
    refreshed: list[object] = []
    rig.browse.fileRefreshed.connect(refreshed.append)
    rig.browse.refresh_file(fid)
    rig.qtbot.waitUntil(lambda: rig.state().phase != "running", timeout=WAIT_MS)
    state = rig.state()
    assert (state.phase, state.notice) == ("stopped", "changed"), state
    rows = rig.model.rowCount()
    assert rig.pane.notice_banner.isVisible()
    assert rig.pane.notice_banner.message() == changed_text("store.h5")
    rig.qtbot.waitUntil(lambda: bool(refreshed), timeout=WAIT_MS)
    assert rig.model.rowCount() == rows
    rig.controller.search_again()
    state = rig.wait_end()
    assert state.phase == "done", state
    assert list(rig.model.hits()) == oracle(store, "*77")


def test_a_worker_restart_during_a_search(rig: Rig, store: Path) -> None:
    """Restart Background Worker under a running search: the restart banner, results kept,
    never re-sent; once the new worker is ready, Search Again completes with the oracle's
    hits."""
    rig.open(store)
    rig.pane.start("*77")
    rig.qtbot.waitUntil(lambda: rig.state().links > 0 or rig.state().phase != "running")
    assert rig.state().phase == "running"
    rows = rig.model.rowCount()
    rig.browse.restart_worker()
    state = rig.state()
    assert (state.phase, state.notice) == ("stopped", "restarted"), state
    assert rig.pane.notice_banner.message() == RESTARTED_TEXT
    rig.qtbot.waitUntil(
        lambda: rig.client.state == "ready" and rig.client.pid != rig.pid, timeout=WAIT_MS
    )
    rig.qtbot.wait(200)
    assert rig.model.rowCount() >= rows
    assert rig.state().phase == "stopped"
    rig.controller.refresh_availability()
    rig.controller.search_again()
    state = rig.wait_end()
    assert state.phase == "done", state
    assert list(rig.model.hits()) == oracle(store, "*77")


def test_activation_names_the_hit(rig: Rig, wide: Path) -> None:
    """Activating a result emits ``(file_id, path)`` of that row's hit (3.3 #8)."""
    fid = rig.open(wide)
    rig.pane.start("日本")
    state = rig.wait_end()
    assert state.phase == "done"
    assert state.matches >= 1
    rig.controller.activate(0)
    assert rig.activated == [(fid, rig.model.hit(0).path)]
    assert rig.model.hit(0).path == oracle(wide, "日本")[0].path


def test_a_worker_crash_during_a_search(rig: Rig, store: Path) -> None:
    """The child killed under a running search: ``WorkerCrashed`` gives the failure state
    (ErrorPresenter, context "search"); after the client respawned the worker, Search Again
    completes with the oracle's hits."""
    rig.open(store)
    rig.pane.start("*77")
    rig.qtbot.waitUntil(lambda: rig.state().links > 0 or rig.state().phase != "running")
    assert rig.state().phase == "running"
    assert rig.pid is not None
    kill_now(rig.pid)
    rig.qtbot.waitUntil(lambda: rig.state().phase != "running", timeout=WAIT_MS)
    state = rig.state()
    assert state.phase == "failed", state
    assert state.error is not None
    assert state.error.kind == "WorkerCrashed"
    assert len(rig.tasks) == 0
    rig.qtbot.waitUntil(
        lambda: rig.client.state == "ready" and rig.client.pid != rig.pid, timeout=WAIT_MS
    )
    rig.controller.refresh_availability()
    rig.controller.search_again()
    state = rig.wait_end()
    assert state.phase == "done", state
    assert list(rig.model.hits()) == oracle(store, "*77")


def test_the_file_deleted_during_a_search(rig: Rig, store: Path, tmp_path: Path) -> None:
    """The searched file deleted on disk (the liveness check reports it gone; on Windows, which
    refuses to delete an open file, the folder link on its path removed): the search stops with
    5.1's "changed on disk" banner and its results so far stay (3.3 #7)."""
    copy = vanishing_folder(tmp_path) / "gone.h5"
    shutil.copyfile(store, copy)
    rig.open(copy)
    rig.pane.start("*77")
    rig.qtbot.waitUntil(lambda: rig.state().links > 0 or rig.state().phase != "running")
    assert rig.state().phase == "running"
    make_gone(copy)
    rig.browse.check_files()
    rig.qtbot.waitUntil(lambda: rig.state().phase != "running", timeout=WAIT_MS)
    state = rig.state()
    assert (state.phase, state.notice) == ("stopped", "changed"), state
    assert rig.pane.notice_banner.isVisible()
    assert rig.pane.notice_banner.message() == changed_text("gone.h5")
    assert len(rig.tasks) == 0


def test_escape_in_the_field_stops_the_search(rig: Rig, store: Path) -> None:
    """Escape in the query field stops a running search (6.4): stopped, the child's search
    ``Cancelled``."""
    rig.open(store)
    rig.pane.start("*7")
    rid = rig.running_rid()
    rig.qtbot.waitUntil(lambda: rig.state().links > 0 or rig.state().phase != "running")
    assert rig.state().phase == "running"
    rig.host.activateWindow()
    rig.pane.focus_field()
    rig.qtbot.waitUntil(rig.pane.field.hasFocus, timeout=WAIT_MS)
    QTest.keyClick(rig.pane.field, Qt.Key.Key_Escape)
    assert rig.state().phase == "stopped"
    _t, reply = rig.wait_reply(rid)
    assert reply.error is not None
    assert reply.error.kind == "Cancelled"


def test_shutdown_during_a_search(rig: Rig, store: Path) -> None:
    """``SearchService.shutdown`` (first in ``AppServices.shutdown``, 3.9) under a running
    search: the child's search is cancelled, its task ends, nothing is emitted afterwards, and
    the pane's release after it is quiet."""
    rig.open(store)
    ends: list[object] = []
    rig.search.finished.connect(ends.append)
    rig.search.failed.connect(ends.append)
    rig.pane.start("*7")
    rid = rig.running_rid()
    rig.qtbot.waitUntil(lambda: rig.state().links > 0 or rig.state().phase != "running")
    assert rig.state().phase == "running"
    rig.search.shutdown()
    assert len(rig.tasks) == 0
    _t, reply = rig.wait_reply(rid)
    assert reply.error is not None
    assert reply.error.kind == "Cancelled"
    rig.qtbot.wait(250)
    assert ends == []
    rig.pane.release()
    assert rig.model.nbytes == 0


def _filled(rig: Rig, free: int) -> Any:
    """A forced lease that leaves about ``free`` bytes of the budget's total."""
    return rig.budget.reserve(PLOT_BUFFERS, max(0, rig.budget.available() - free), force=True)


def test_a_refused_results_lease_stops_with_the_memory_banner(rig: Rig, store: Path) -> None:
    """Memory runs out in the middle of the store's "*7" search (about 9,400 hits over the
    whole walk): right after the first append another holder takes the rest of the budget's
    total (a forced lease, as a plot or an image would). The next batch's lease grow is
    refused, so the search stops with ``"memory"`` and 5.1's banner, keeps the rows it could
    hold (a prefix of the oracle's), and the child's search is cancelled.

    (The squeeze follows the first append rather than being set up front because the parent's
    ``worker`` account mirrors the child's own use, which grows by about 15 MB during the first
    search of a file: a fixed free room before the start would be eaten by it.)"""
    rig.open(store)
    expected = oracle(store, "*7")
    fillers: list[Any] = []

    def squeeze(*_args: object) -> None:
        if not fillers:
            fillers.append(_filled(rig, 0))

    rig.model.rowsInserted.connect(squeeze)
    try:
        rig.pane.start("*7")
        rid = rig.running_rid()
        state = rig.wait_end()
        assert fillers, "nothing was appended"
        assert state.phase == "done", state
        assert state.stopped == "memory", state
        rows = rig.model.rowCount()
        assert 0 < rows < len(expected)
        assert list(rig.model.hits()) == expected[:rows]
        assert state.matches == rows
        assert rig.pane.cap_banner.isVisible()
        assert rig.pane.cap_banner.message() == cap_text("memory", rows)
        assert cap_text("memory", rows) == "Search stopped: not enough memory for more results."
        assert rig.pane.title.text() == done_title(rows, "*7", "store.h5")
        _t, reply = rig.wait_reply(rid)
        assert reply.error is not None
        assert reply.error.kind == "Cancelled"
        assert len(rig.tasks) == 0
        assert rig.model.nbytes > 0  # the rows kept stay reserved
    finally:
        rig.model.rowsInserted.disconnect(squeeze)
        for filler in fillers:
            filler.release()


def test_a_first_batch_refused_never_claims_no_match(rig: Rig, wide: Path) -> None:
    """wide_group.h5 "c00" arrives as one batch of 10,000 hits (the search is shorter than a
    part); when the lease cannot take it, nothing is appended and the search ends with
    ``"memory"``. The pane must then not say "No names contain “c00”" (5.1's no-match state):
    10,000 names matched; only memory kept them from the list. The memory banner shows."""
    rig.open(wide)
    filler = _filled(rig, 400_000)
    try:
        rig.pane.start("c00")
        state = rig.wait_end()
        assert state.phase == "done", state
        assert state.stopped == "memory", state
        assert rig.model.rowCount() == 0
        assert rig.pane.cap_banner.isVisible()
        assert rig.pane.cap_banner.message() == cap_text("memory", 0)
        shown_empty = rig.pane.state_page.state() == "empty"
        title = rig.pane.empty_state.title() if shown_empty else ""
        assert title != no_match_title("c00", False), (
            "the pane says no name contains the query although 10,000 matched and were "
            "dropped for memory"
        )
    finally:
        filler.release()
