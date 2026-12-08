# The tests change node state through Qt calls between assertions, which mypy's narrowing of
# attributes cannot see.
# mypy: disable-error-code="unreachable, redundant-expr"
"""FlatTreeModel (contract 4.6, 8.2 "test_tree_model.py").

Driven by ``FakeBrowse`` (synthetic specs and real ci fixtures through core calls on the UI
thread). ``QAbstractItemModelTester`` in Fatal mode is attached on bounded fixtures only (it
costs about 100 ms per first page [T16]) and never in the timing test.
"""

from __future__ import annotations

import array
import dataclasses
import gc
import os
import subprocess
import sys
import time
import tracemalloc
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, Literal

import pytest
import shiboken6
from PySide6.QtCore import QModelIndex, Qt
from PySide6.QtTest import QAbstractItemModelTester
from pytestqt.qtbot import QtBot

from tests.fakes.browse import FakeBrowse, SDataset, SGroup, SHard, SLink, SWide
from tests.timing import limit
from tinyh5.core.budget import DECODED_STRINGS, MIN_TOTAL, MemoryBudget
from tinyh5.core.errors import NotHDF5Error
from tinyh5.core.util import MiB, measure_graph_bytes
from tinyh5.services.errorinfo import ErrorInfo, plain_error
from tinyh5.services.page_cost import PageRouter
from tinyh5.services.requests import Priority
from tinyh5.services.types import (
    BadgeBatch,
    FileClosed,
    FileOpening,
    GroupCount,
    Kind,
    PageData,
    StorageSize,
)
from tinyh5.ui.theme.fonts import ui_font
from tinyh5.ui.tree import model as model_mod
from tinyh5.ui.tree.delegate import TreeDelegate
from tinyh5.ui.tree.model import (
    BADGE_ROLE,
    ERROR_ROLE,
    FILE_ROLE,
    KIND_ROLE,
    LEVEL_ROLE,
    MATCH_ROLE,
    PATH_ROLE,
    REF_ROLE,
    ROW_OVERHEAD_BYTES,
    SIZE_NONE,
    SIZE_PENDING,
    SIZE_ROLE,
    STATE_ROLE,
    FlatTreeModel,
    RowRef,
    RowState,
    connect_browse,
)
from tinyh5.ui.tree.view import FlatTreeView

pytestmark = pytest.mark.gui

REPO_ROOT = Path(__file__).resolve().parents[2]

WAIT_MS = 10_000
ALL_ROLES = (
    int(Qt.ItemDataRole.DisplayRole),
    int(Qt.ItemDataRole.ToolTipRole),
    int(Qt.ItemDataRole.AccessibleTextRole),
    int(Qt.ItemDataRole.AccessibleDescriptionRole),
    int(Qt.ItemDataRole.DecorationRole),
    int(Qt.ItemDataRole.SizeHintRole),
    KIND_ROLE,
    STATE_ROLE,
    LEVEL_ROLE,
    BADGE_ROLE,
    SIZE_ROLE,
    PATH_ROLE,
    FILE_ROLE,
    MATCH_ROLE,
    ERROR_ROLE,
    REF_ROLE,
)


# ---------------------------------------------------------------------------- helpers
class Rig:
    """FakeBrowse + FlatTreeModel (+ a shown FlatTreeView), wired with connect_browse."""

    def __init__(
        self,
        qtbot: QtBot,
        *,
        theme: Any = None,
        budget: MemoryBudget | None = None,
        delay_ms: int | None = 0,
        page_size: int = 1_000,
        view: bool = True,
        height: int = 480,
        router: PageRouter | None = None,
        model_cls: type[FlatTreeModel] = FlatTreeModel,
    ) -> None:
        self.qtbot = qtbot
        self.budget = budget if budget is not None else MemoryBudget(512 * MiB)
        self.fake = FakeBrowse(self.budget, delay_ms=delay_ms, page_size=page_size)
        self.model = model_cls(self.fake, self.budget, router=router)
        connect_browse(self.model, self.fake)
        self.view: FlatTreeView | None = None
        if view:
            v = FlatTreeView()
            v.setModel(self.model)
            if theme is not None:
                v.setItemDelegate(TreeDelegate(theme.icons, theme.theme, ui_font(), v))
            v.resize(640, height)
            v.show()
            qtbot.waitExposed(v)
            self.view = v

    @property
    def m(self) -> FlatTreeModel:
        return self.model

    def open(self, path: str | Path, *, wait: bool = True) -> int:
        fid = self.fake.open_file(str(path))
        if wait:
            self.wait_file(fid)
        return fid

    def wait_file(self, fid: int) -> None:
        self.qtbot.waitUntil(
            lambda: self.model.file_kind(fid) in (Kind.FILE, Kind.FILE_ERROR), timeout=WAIT_MS
        )

    def flat(self, fid: int, path: str) -> int:
        f = self.model.flat_row_of(fid, path)
        assert f is not None, path
        return f

    def node(self, fid: int, path: str) -> model_mod.FNode:
        n = self.model.node_for(fid, path)
        assert n is not None, path
        return n

    def expand(self, fid: int, path: str, *, wait: bool = True) -> model_mod.FNode:
        self.model.expand_row(self.flat(fid, path))
        n = self.node(fid, path)
        if wait:
            self.wait_loaded(n)
        return n

    def wait_loaded(self, n: model_mod.FNode, rows: int = 1) -> None:
        self.qtbot.waitUntil(
            lambda: len(n.names) >= rows or n.exhausted or n.error is not None or n.budget_stopped,
            timeout=WAIT_MS,
        )

    def page_all(self, n: model_mod.FNode) -> None:
        """Request pages until ``n`` is exhausted, reaches the window cap or stops."""
        while not n.exhausted and n.error is None and not n.budget_stopped:
            loaded = len(n.names)
            if not n.pending and not self.model.request_more(n, Priority.PREFETCH):
                return

            def moved(loaded: int = loaded) -> bool:
                return bool(
                    len(n.names) > loaded
                    or n.exhausted
                    or n.error is not None
                    or n.budget_stopped
                    or not n.pending
                )

            self.qtbot.waitUntil(
                moved,
                timeout=WAIT_MS,
            )

    def texts(self, col: int = 0) -> list[str]:
        return [self.model.index(i, col).data() for i in range(self.model.rowCount())]

    def calls(self, op: str, **match: Any) -> list[Any]:
        return [r for r in self.fake.calls(op) if all(r.args.get(k) == v for k, v in match.items())]

    def paint(self) -> None:
        """Repaint the view and let the paint-driven requests run."""
        assert self.view is not None
        self.view.viewport().update()

    def close(self) -> None:
        """Delete the Qt objects now, in a fixed order, outside event delivery. FakeBrowse's
        timer callbacks used to capture the fake, so a dropped fake could be freed while Qt
        deleted one of its fired timers (observed: SIGSEGV in ~QObject of a QTimer); the fake
        now holds itself weakly there, and this explicit order stays as a second guard."""
        self.fake.close()
        self.model.close()
        if self.view is not None and shiboken6.isValid(self.view):
            self.view.close()
            shiboken6.delete(self.view)
        for obj in (self.model, self.fake):
            if shiboken6.isValid(obj):
                shiboken6.delete(obj)


def demo_spec() -> SGroup:
    return SGroup(
        {
            "data": SDataset("float32", (100, 3)),
            "pending": SDataset("int64", (1_000_000,), chunks=(1,), storage_pending=True),
            "wide": SWide(2_500),
            "empty": SGroup({}),
            "nested": SGroup({"inner": SGroup({"leaf": SDataset("int8", (2,))})}),
            "cycle": {"self": SHard("/cycle"), "up": SHard("/")},
            "link": SLink("/data"),
            "broken": SLink("/nowhere", kind="broken"),
            "ext": SLink("/x", kind="external", filename="other.h5"),
        }
    )


@pytest.fixture
def rig(qtbot: QtBot, icons_theme: Any) -> Iterator[Rig]:
    r = Rig(qtbot, theme=icons_theme)
    yield r
    r.close()


@pytest.fixture
def mrig(qtbot: QtBot) -> Iterator[Rig]:
    """Model only (no view: nothing is painted)."""
    r = Rig(qtbot, view=False)
    yield r
    r.close()


def attach_tester(model: FlatTreeModel) -> QAbstractItemModelTester:
    return QAbstractItemModelTester(model, QAbstractItemModelTester.FailureReportingMode.Fatal)


# ---------------------------------------------------------------------------- tester
def test_tester_zoo_breadth_first(qtbot: QtBot, ci_fixture_path: Callable[[str], Path]) -> None:
    """zoo.h5 expanded breadth-first, at most 20 subgroups per group, tester attached."""
    r = Rig(qtbot, view=False, delay_ms=None)
    tester = attach_tester(r.model)
    try:
        fid = r.open(ci_fixture_path("zoo.h5"))
        queue = ["/"]
        expanded = 0
        while queue:
            path = queue.pop(0)
            n = r.node(fid, path) if path == "/" else r.expand(fid, path)
            expanded += 1
            groups = [
                name for name, kind in zip(n.names, n.kinds, strict=True) if kind == Kind.GROUP
            ][:20]
            queue.extend(f"{path.rstrip('/')}/{g}" for g in groups)
        assert expanded >= 40
        assert r.model.rowCount() == r.model._root.vis
        r.model.collapse_all(fid)
        r.fake.close_file(fid)
        assert r.model.rowCount() == 0
    finally:
        shiboken6.delete(tester)
        r.close()


def test_tester_deep_chain(qtbot: QtBot, ci_fixture_path: Callable[[str], Path]) -> None:
    """The 1,024-deep chain of wide_group.h5 (ci), expanded level by level."""
    r = Rig(qtbot, view=False, delay_ms=None)
    tester: QAbstractItemModelTester | None = None
    try:
        fid = r.open(ci_fixture_path("wide_group.h5"))
        path = "/deep"
        depth = 0
        while True:
            if depth == 1_000:
                # The tester walks every row on every change (O(rows) per signal), so it is
                # attached here: it checks all 1,000+ deep rows now and every change after.
                tester = attach_tester(r.model)
            n = r.expand(fid, path)
            groups = [nm for nm, k in zip(n.names, n.kinds, strict=True) if k == Kind.GROUP]
            if not groups:
                break
            path = f"{path}/{groups[0]}"
            depth += 1
        assert depth == 1024
        assert tester is not None
        leaf = r.flat(fid, path + "/leaf")
        assert r.model.index(leaf, 0).data(LEVEL_ROLE) == 1026
        assert r.model.index(leaf, 0).data(PATH_ROLE) == path + "/leaf"
        assert r.model.parent_flat(leaf) == r.flat(fid, path)
        r.model.collapse_row(r.flat(fid, "/deep"))
        assert r.model.flat_row_of(fid, path) is None
        r.model.expand_row(r.flat(fid, "/deep"))  # the expanded chain comes back in one insert
        assert r.model.flat_row_of(fid, path + "/leaf") == leaf
    finally:
        if tester is not None:
            shiboken6.delete(tester)
        r.close()


@pytest.mark.parametrize("delay_ms", [0, 150])
def test_tester_async_synthetic(qtbot: QtBot, delay_ms: int) -> None:
    """Asynchronous loader: expands, collapses while pending, MORE rows and rebase, badges,
    close while loading; the tester (Fatal) watches every change."""
    r = Rig(qtbot, view=True, delay_ms=delay_ms, height=360)
    tester = attach_tester(r.model)
    try:
        r.fake.add_synthetic("/virtual/demo.h5", demo_spec())
        fid = r.open("/virtual/demo.h5")
        r.qtbot.waitUntil(lambda: len(r.node(fid, "/").names) == 9, timeout=WAIT_MS)
        nested = r.expand(fid, "/nested")
        r.expand(fid, "/nested/inner")
        assert r.flat(fid, "/nested/inner/leaf") > r.flat(fid, "/nested")
        wide_flat = r.flat(fid, "/wide")
        r.model.expand_row(wide_flat)
        r.model.collapse_row(wide_flat)  # before the reply when delayed
        r.model.expand_row(r.flat(fid, "/wide"))
        wide = r.node(fid, "/wide")
        r.wait_loaded(wide)
        r.model.collapse_row(r.flat(fid, "/nested"))
        assert not nested.expanded
        r.expand(fid, "/empty")
        r.expand(fid, "/cycle")
        assert r.view is not None
        r.view.scrollToBottom()
        r.qtbot.waitUntil(lambda: len(wide.names) >= 2_000, timeout=WAIT_MS)
        r.model.rebase(wide, 2_000)
        r.wait_loaded(wide)
        assert r.model.index(r.flat(fid, "/wide") + 1, 0).data(KIND_ROLE) == Kind.MORE_BEFORE
        r.fake.open_file("/virtual/demo.h5")  # duplicate: same id, nothing new
        r.fake.add_synthetic("/virtual/other.h5", SGroup({"g": SWide(50)}))
        fid2 = r.open("/virtual/other.h5", wait=False)
        r.fake.close_file(fid)
        r.wait_file(fid2)
        r.fake.close_file(fid2)
        assert r.model.rowCount() == 0
    finally:
        shiboken6.delete(tester)
        r.close()


_BROKEN_MODEL_SCRIPT = """
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtWidgets import QApplication
from PySide6.QtTest import QAbstractItemModelTester
app = QApplication([])
from tests.fakes.browse import FakeBrowse, SGroup, SWide
from tinyh5.core.budget import MemoryBudget
from tinyh5.ui.tree.model import FlatTreeModel, connect_browse

class Broken(FlatTreeModel):
    def beginInsertRows(self, parent, first, last):  # announces one row too many
        super().beginInsertRows(parent, first, last + 1)

fake = FakeBrowse(MemoryBudget(), delay_ms=None)
fake.add_synthetic("/virtual/a.h5", SGroup({"g": SWide(10)}))
model = (Broken if os.environ["TREE_BROKEN"] == "1" else FlatTreeModel)(fake, fake.budget)
connect_browse(model, fake)
tester = QAbstractItemModelTester(model, QAbstractItemModelTester.FailureReportingMode.Fatal)
fake.open_file("/virtual/a.h5")
print("survived", model.rowCount(), flush=True)
"""


@pytest.mark.parametrize("broken", [False, True])
def test_tester_is_live(broken: bool) -> None:
    """The Fatal-mode tester attached in these tests really checks the model: a deliberately
    broken insert (one row more announced than inserted) aborts the process, the real model
    survives the same steps."""
    env = {
        **os.environ,
        "QT_QPA_PLATFORM": "offscreen",
        "TREE_BROKEN": "1" if broken else "0",
        # Qt's messages (the tester's qFatal) to stderr even without a console: on Windows Qt
        # otherwise sends them to OutputDebugString when stderr is a pipe and no console is
        # attached (the CI's case), and the process dies with nothing on stderr
        "QT_FORCE_STDERR_LOGGING": "1",
    }
    proc = subprocess.run(
        [sys.executable, "-c", _BROKEN_MODEL_SCRIPT],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    if broken:
        assert proc.returncode != 0
        assert "FAIL!" in proc.stderr
        assert "rowCount" in proc.stderr
        assert "survived" not in proc.stdout
    else:
        assert proc.returncode == 0, proc.stderr[-2000:]
        assert "survived 2" in proc.stdout


# ---------------------------------------------------------------------------- paging
def test_no_load_while_idle(rig: Rig, ci_fixture_path: Callable[[str], Path]) -> None:
    fid = rig.open(ci_fixture_path("wide_group.h5"))
    wide = rig.expand(fid, "/wide")
    assert len(wide.names) == 1_000
    rig.qtbot.wait(400)  # idle: nothing more may be requested (negative check)
    assert len(rig.calls("request_page", group="/wide")) == 1
    assert rig.calls("request_page", group="/wide")[0].args["priority"] == Priority.VISIBLE
    assert rig.model.canFetchMore(QModelIndex()) is False


def test_data_match_and_accessibility_start_nothing(
    mrig: Rig, ci_fixture_path: Callable[[str], Path]
) -> None:
    """data() on every row and role, match() and accessibility queries are pure [C6]."""
    fid = mrig.open(ci_fixture_path("wide_group.h5"))
    mrig.expand(fid, "/wide")
    before = len(mrig.fake.requests)
    m = mrig.model
    for row in range(m.rowCount()):
        for col in range(3):
            index = m.index(row, col)
            for role in ALL_ROLES:
                index.data(role)
    hits = m.match(
        m.index(0, 0), Qt.ItemDataRole.DisplayRole, "zzz", -1, Qt.MatchFlag.MatchContains
    )
    assert hits == []
    m.match(m.index(0, 0), Qt.ItemDataRole.DisplayRole, "c00", 5, Qt.MatchFlag.MatchStartsWith)
    mrig.qtbot.wait(200)
    assert mrig.fake.requests[before:] == []


def test_tail_paint_pages_one_in_flight(qtbot: QtBot, icons_theme: Any) -> None:
    """Scrolling to the tail requests the next page (PREFETCH); never two at once per node."""
    r = Rig(qtbot, theme=icons_theme, delay_ms=150)
    try:
        r.fake.add_synthetic("/virtual/w.h5", SGroup({"wide": SWide(5_000)}))
        fid = r.open("/virtual/w.h5")
        wide = r.expand(fid, "/wide")
        assert r.view is not None
        for _ in range(6):
            r.view.scrollToBottom()
            r.qtbot.wait(40)
            starts = [c.args["start"] for c in r.calls("request_page", group="/wide")]
            assert len(starts) == len(set(starts))  # no duplicates
            assert len(starts) - (len(wide.names) // 1_000) <= 1  # at most one in flight
        r.qtbot.waitUntil(lambda: len(wide.names) >= 3_000, timeout=WAIT_MS)
        tail = r.calls("request_page", group="/wide")[1:]
        assert tail
        assert all(c.args["priority"] == Priority.PREFETCH for c in tail)
    finally:
        r.close()


def test_stale_reply_after_collapse_is_dropped(qtbot: QtBot) -> None:
    r = Rig(qtbot, view=False, delay_ms=150)
    try:
        r.fake.add_synthetic("/virtual/w.h5", SGroup({"wide": SWide(50)}))
        fid = r.open("/virtual/w.h5")
        r.model.expand_row(r.flat(fid, "/wide"))
        wide = r.node(fid, "/wide")
        assert wide.pending
        r.model.collapse_row(r.flat(fid, "/wide"))
        assert not wide.pending
        assert r.calls("cancel_page", node_id=wide.id)
        rows = r.model.rowCount()
        r.qtbot.wait(300)  # the reply would have arrived by now
        assert wide.names == []
        assert r.model.rowCount() == rows
        r.model.expand_row(r.flat(fid, "/wide"))
        r.wait_loaded(wide)
        assert len(wide.names) == 50
    finally:
        r.close()


def test_stale_reply_after_rebase_is_dropped(qtbot: QtBot, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(model_mod, "NODE_ROW_CAP", 2_000)
    r = Rig(qtbot, view=False, delay_ms=None)
    try:
        r.fake.add_synthetic("/virtual/w.h5", SGroup({"wide": SWide(10_000)}))
        fid = r.open("/virtual/w.h5")
        wide = r.expand(fid, "/wide")
        r.fake.delay_ms = 150
        r.model.request_more(wide)
        old = (wide.gen, wide.inflight)
        r.model.rebase(wide, 4_000)
        assert wide.gen == old[0] + 1
        r.qtbot.waitUntil(lambda: bool(wide.names), timeout=WAIT_MS)
        r.qtbot.wait(200)
        assert wide.base == 4_000
        assert wide.names[0] == "c0004000"
        assert len(wide.names) == 1_000  # the stale page (start 1,000) was not applied
    finally:
        r.close()


def test_empty_group_arrow_disappears(qtbot: QtBot) -> None:
    r = Rig(qtbot, view=False, delay_ms=0)
    try:
        r.fake.add_synthetic("/virtual/e.h5", SGroup({"empty": SGroup({})}))
        fid = r.open("/virtual/e.h5")
        flat = r.flat(fid, "/empty")
        assert r.model.index(flat, 0).data(STATE_ROLE) == RowState.COLLAPSED
        changed: list[int] = []
        r.model.dataChanged.connect(lambda a, b, *_: changed.extend(range(a.row(), b.row() + 1)))
        r.model.expand_row(flat)
        r.qtbot.waitUntil(lambda: r.node(fid, "/empty").exhausted, timeout=WAIT_MS)
        assert r.model.index(flat, 0).data(STATE_ROLE) == RowState.EMPTY
        assert flat in changed  # the group's own row repainted [T11c]
        assert r.model.index(flat, 1).data(BADGE_ROLE) == "0 items"
    finally:
        r.close()


def test_cycle_rows(mrig: Rig, ci_fixture_path: Callable[[str], Path]) -> None:
    """/cycle/self and /cycle/root repeat ancestors: CYCLE rows, not expandable, no I/O."""
    fid = mrig.open(ci_fixture_path("zoo.h5"))
    mrig.expand(fid, "/cycle")
    m = mrig.model
    for name, target in (("self", "/cycle"), ("root", "/")):
        flat = mrig.flat(fid, f"/cycle/{name}")
        index = m.index(flat, 0)
        assert index.data(KIND_ROLE) == Kind.CYCLE
        assert index.data(STATE_ROLE) == RowState.CYCLE
        assert m.flags(index) & Qt.ItemFlag.ItemNeverHasChildren
        assert f"Same group as {target} (hard-link cycle)" in index.data(
            Qt.ItemDataRole.ToolTipRole
        )
        assert m.index(flat, 1).data(BADGE_ROLE) == f"cycle → {target}"
        rows = m.rowCount()
        m.expand_row(flat)
        m.toggle_row(flat)
        assert m.rowCount() == rows


def test_more_rows_at_cap_and_rebase(
    mrig: Rig, ci_fixture_path: Callable[[str], Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(model_mod, "NODE_ROW_CAP", 2_000)
    fid = mrig.open(ci_fixture_path("wide_group.h5"))
    wide = mrig.expand(fid, "/wide")
    mrig.qtbot.waitUntil(lambda: wide.total == 20_004, timeout=WAIT_MS)  # worker-style count
    mrig.page_all(wide)
    assert len(wide.names) == 2_000
    assert not wide.exhausted
    m = mrig.model
    wide_flat = mrig.flat(fid, "/wide")
    more = wide_flat + 2_001
    assert m.index(more, 0).data(KIND_ROLE) == Kind.MORE_AFTER
    assert m.index(more, 0).data() == "Show links 2,001–4,000 of 20,004"
    assert m.index(more, 0).data(STATE_ROLE) == RowState.ACTION
    assert len(mrig.calls("request_page", group="/wide")) == 2  # no paging past the cap
    m.activate_row(more)
    mrig.wait_loaded(wide)
    assert wide.base == 2_000
    assert wide.names[0] == "c0002000"
    before = m.index(wide_flat + 1, 0)
    assert before.data(KIND_ROLE) == Kind.MORE_BEFORE
    assert before.data() == "Show links 1–2,000"
    assert mrig.calls("request_page", group="/wide")[-1].args["start"] == 2_000
    assert mrig.calls("request_page", group="/wide")[-1].args["priority"] == Priority.VISIBLE
    m.activate_row(wide_flat + 1)
    mrig.wait_loaded(wide)
    assert wide.base == 0
    assert wide.names[0] == "c0000000"
    assert wide.pre == 0
    assert m.index(wide_flat + 1, 0).data() == "c0000000"
    stats = m.group_stats(fid, "/wide")
    assert stats is not None
    assert stats.total == 20_004
    assert stats.base == 0


def test_budget_refusal_shows_memory_row(qtbot: QtBot) -> None:
    budget = MemoryBudget(MIN_TOTAL)  # decoded_strings: 52,428 bytes
    r = Rig(qtbot, view=False, delay_ms=None, budget=budget)
    try:
        r.fake.add_synthetic("/virtual/w.h5", SGroup({"wide": SWide(5_000)}))
        fid = r.open("/virtual/w.h5")
        wide = r.expand(fid, "/wide")
        assert wide.budget_stopped
        assert wide.names == []
        m = r.model
        more = r.flat(fid, "/wide") + 1
        assert m.index(more, 0).data(KIND_ROLE) == Kind.MORE_AFTER
        assert m.index(more, 0).data() == "Memory budget reached: 0 links shown"
        assert DECODED_STRINGS not in budget.snapshot().over_limit
        budget.set_total(256 * MiB)
        m.activate_row(more)  # retries
        assert not wide.budget_stopped
        assert len(wide.names) == 1_000
        assert m.index(r.flat(fid, "/wide") + 1, 0).data() == "c0000000"
    finally:
        r.close()


def test_budget_256_mib_paging_never_over_limit(
    qtbot: QtBot, ci_fixture_path: Callable[[str], Path]
) -> None:
    """At the 256 MiB minimum budget, paging ci /wide completely keeps decoded_strings within
    its limit (no borrow) [C4]; the lease equals the pages' nbytes plus the row overhead."""
    budget = MemoryBudget(256 * MiB)
    r = Rig(qtbot, view=False, delay_ms=None, budget=budget)
    try:
        fid = r.open(ci_fixture_path("wide_group.h5"))
        wide = r.expand(fid, "/wide")
        seen: list[tuple[str, ...]] = []
        r.model.pageApplied.connect(lambda *_: seen.append(budget.snapshot().over_limit))
        r.page_all(wide)
        assert wide.exhausted
        assert len(wide.names) == 20_004
        assert seen
        assert all(DECODED_STRINGS not in over for over in seen)
        assert wide.lease is not None
        assert wide.lease.nbytes >= ROW_OVERHEAD_BYTES * 20_004 + sum(
            sys.getsizeof(n) for n in wide.names
        )
        r.fake.close_file(fid)
        assert budget.used(DECODED_STRINGS) == 0
    finally:
        r.close()


def test_page_failure_error_row_and_retry(mrig: Rig) -> None:
    mrig.fake.add_synthetic("/virtual/w.h5", SGroup({"wide": SWide(30)}))
    fid = mrig.open("/virtual/w.h5")
    mrig.fake.fail("request_page", path="/wide")
    wide = mrig.expand(fid, "/wide")
    m = mrig.model
    flat = mrig.flat(fid, "/wide")
    index = m.index(flat, 0)
    assert index.data(STATE_ROLE) == RowState.ERROR
    error = index.data(ERROR_ROLE)
    assert error is not None
    assert error.kind == "CorruptFileError"
    assert m.index(flat, 1).data(BADGE_ROLE) == "can't list links"
    assert "Part of this file is damaged" in index.data(Qt.ItemDataRole.ToolTipRole)
    states: list[RowRef] = []
    m.rowStateChanged.connect(states.append)
    m.activate_row(flat)  # Enter on an ERROR row retries
    mrig.wait_loaded(wide)
    assert len(wide.names) == 30
    assert wide.error is None
    assert m.index(flat, 0).data(STATE_ROLE) == RowState.EXPANDED
    assert m.index(flat, 0).data(ERROR_ROLE) is None
    assert states
    assert states[-1].path == "/wide"


def test_badge_error_row(rig: Rig) -> None:
    rig.fake.add_synthetic("/virtual/d.h5", demo_spec())
    rig.fake.fail("badge_row", path="/data")
    fid = rig.open("/virtual/d.h5")
    m = rig.model
    flat = rig.flat(fid, "/data")
    rig.qtbot.waitUntil(lambda: m.index(flat, 1).data(BADGE_ROLE) is not None, timeout=WAIT_MS)
    assert m.index(flat, 1).data(BADGE_ROLE) == "can't read"
    error = m.index(flat, 0).data(ERROR_ROLE)
    assert error is not None
    assert error.kind == "CorruptFileError"
    info = m.paint_info(flat)
    assert info is not None
    assert info.warning
    m.retry(flat)  # clears the error: the next paint asks again
    rig.paint()
    rig.qtbot.waitUntil(
        lambda: m.index(flat, 1).data(BADGE_ROLE) == "float32 · 100×3", timeout=WAIT_MS
    )
    assert m.index(flat, 0).data(ERROR_ROLE) is None


def test_badges_only_for_painted_rows(rig: Rig, ci_fixture_path: Callable[[str], Path]) -> None:
    fid = rig.open(ci_fixture_path("wide_group.h5"))
    rig.expand(fid, "/wide")
    assert rig.view is not None
    visible = rig.view.viewport().height() // 24 + 1
    rig.qtbot.waitUntil(lambda: bool(rig.calls("request_badges", group="/wide")), timeout=WAIT_MS)
    calls = rig.calls("request_badges", group="/wide")
    rows = {row for c in calls for row, _, _ in c.args["rows"]}
    assert 0 < len(rows) <= 2 * visible + 2
    assert max(rows) < 2 * visible + 2
    first = rig.flat(fid, "/wide/c0000000")
    rig.qtbot.waitUntil(lambda: rig.model.index(first, 1).data(BADGE_ROLE) is not None)
    assert rig.model.index(first, 1).data(BADGE_ROLE) == "int8 · scalar"
    assert rig.model.index(first, 2).data(SIZE_ROLE) >= 0


def test_lru_eviction_re_requests(
    rig: Rig, ci_fixture_path: Callable[[str], Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(model_mod, "BADGE_LRU", 40)
    fid = rig.open(ci_fixture_path("wide_group.h5"))
    rig.expand(fid, "/wide")
    first = rig.flat(fid, "/wide/c0000000")
    m = rig.model
    rig.qtbot.waitUntil(lambda: m.index(first, 1).data(BADGE_ROLE) is not None, timeout=WAIT_MS)
    assert rig.view is not None
    for target in (200, 400, 600):
        rig.view.scrollTo(m.index(first + target, 0))

        def arrived(t: int = target) -> bool:
            return m.index(first + t, 1).data(BADGE_ROLE) is not None

        rig.qtbot.waitUntil(arrived, timeout=WAIT_MS)
    assert m.index(first, 1).data(BADGE_ROLE) is None  # evicted
    before = len(rig.calls("request_badges", group="/wide"))
    rig.view.scrollToTop()
    rig.qtbot.waitUntil(lambda: m.index(first, 1).data(BADGE_ROLE) is not None, timeout=WAIT_MS)
    later = rig.calls("request_badges", group="/wide")[before:]
    assert any(row == 0 for c in later for row, _, _ in c.args["rows"])
    assert len(m._badges) <= 40


def test_refined_kinds(rig: Rig) -> None:
    rig.fake.add_synthetic("/virtual/d.h5", demo_spec())
    rig.fake.op_delays["request_badges"] = 300
    fid = rig.open("/virtual/d.h5")
    m = rig.model
    flat = rig.flat(fid, "/broken")
    assert m.index(flat, 0).data(KIND_ROLE) == Kind.SOFT  # as listed
    rig.qtbot.waitUntil(lambda: m.index(flat, 0).data(KIND_ROLE) == Kind.BROKEN, timeout=WAIT_MS)
    assert m.index(flat, 1).data(BADGE_ROLE) == "broken → /nowhere"
    assert m.index(flat, 0).data(STATE_ROLE) == RowState.LEAF
    ext = rig.flat(fid, "/ext")
    rig.qtbot.waitUntil(lambda: m.index(ext, 1).data(BADGE_ROLE) is not None, timeout=WAIT_MS)
    assert m.index(ext, 0).data(KIND_ROLE) == Kind.EXTERNAL
    assert m.index(ext, 1).data(BADGE_ROLE) == "→ other.h5:/x"
    req = rig.calls("request_badges")[0].args["rows"]
    assert all(kind != Kind.CYCLE for _, _, kind in req)


def test_page_applied_and_file_ready_after_inserts(mrig: Rig) -> None:
    mrig.fake.add_synthetic("/virtual/w.h5", SGroup({"wide": SWide(1_500)}))
    m = mrig.model
    ready: list[bool] = []
    applied: list[tuple[str, int, int, bool]] = []
    fid_box: list[int] = []

    def on_ready(fid: int) -> None:
        ready.append(m.flat_row_of(fid, "/wide") is not None)

    def on_page(ev: tuple[RowRef, int, int]) -> None:
        ref, start, count = ev
        if ref.path == "/wide":
            name = f"c{start + count - 1:07d}"
            applied.append(
                (ref.path, start, count, m.flat_row_of(fid_box[0], f"/wide/{name}") is not None)
            )

    m.fileReady.connect(on_ready)
    m.pageApplied.connect(on_page)
    fid = mrig.open("/virtual/w.h5")
    fid_box.append(fid)
    wide = mrig.expand(fid, "/wide")
    mrig.page_all(wide)
    assert ready == [True]
    assert applied == [("/wide", 0, 1_000, True), ("/wide", 1_000, 500, True)]


def test_size_pending_rows_request_storage(rig: Rig) -> None:
    rig.fake.add_synthetic("/virtual/d.h5", demo_spec())
    rig.fake.op_delays["request_storage_size"] = 300
    fid = rig.open("/virtual/d.h5")
    m = rig.model
    flat = rig.flat(fid, "/pending")
    rig.qtbot.waitUntil(lambda: m.index(flat, 1).data(BADGE_ROLE) is not None, timeout=WAIT_MS)
    assert m.index(flat, 2).data(SIZE_ROLE) == SIZE_PENDING  # still a skeleton
    rig.qtbot.waitUntil(lambda: bool(rig.calls("request_storage_size")), timeout=WAIT_MS)
    call = rig.calls("request_storage_size")[0]
    root = rig.node(fid, "/")
    assert call.args["path"] == "/pending"
    assert call.args["node_id"] == root.id
    assert call.args["row"] == root.names.index("pending")
    assert call.args["view"] is None
    rig.qtbot.waitUntil(lambda: m.index(flat, 2).data(SIZE_ROLE) == 8_000_000, timeout=WAIT_MS)
    assert m.index(flat, 2).data() == "7.6 MB"
    # a dataset sized in the badge job directly
    data = rig.flat(fid, "/data")
    assert m.index(data, 2).data(SIZE_ROLE) == 1_200


def test_storage_size_failure_while_worker_unavailable(rig: Rig) -> None:
    rig.fake.add_synthetic("/virtual/d.h5", demo_spec())
    rig.fake.set_worker_state("unavailable")
    fid = rig.open("/virtual/d.h5")
    m = rig.model
    flat = rig.flat(fid, "/pending")
    rig.qtbot.waitUntil(lambda: m.index(flat, 2).data(SIZE_ROLE) == SIZE_NONE, timeout=WAIT_MS)
    tip = m.index(flat, 2).data(Qt.ItemDataRole.ToolTipRole)
    assert "Not computed (background worker stopped)" in tip
    rig.fake.set_worker_state("ready")  # sizes are asked again once the worker is back
    rig.paint()
    rig.qtbot.waitUntil(lambda: m.index(flat, 2).data(SIZE_ROLE) == 8_000_000, timeout=WAIT_MS)


def test_collapsed_group_counts_and_cancel(
    qtbot: QtBot, icons_theme: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Collapsed old-style group rows painted for COUNT_PAINT_MS get a worker count; a count
    whose row leaves the painted range is cancelled."""
    monkeypatch.setattr(model_mod, "COUNT_PAINT_MS", 30)
    r = Rig(qtbot, theme=icons_theme, delay_ms=0)
    try:
        groups = {f"g{i:03d}": SGroup({"x": SDataset()}) for i in range(300)}
        r.fake.add_synthetic("/virtual/g.h5", SGroup(groups))
        r.fake.op_delays["request_count"] = 60_000  # never answers within the test
        r.open("/virtual/g.h5")
        r.qtbot.waitUntil(lambda: bool(r.calls("request_count")), timeout=WAIT_MS)
        counted = {c.args["group"] for c in r.calls("request_count")}
        assert counted
        assert all(c.args["hint"] is None for c in r.calls("request_count"))
        assert len(counted) <= model_mod.MAX_COUNTS_OUTSTANDING
        assert "/g000" in counted
        assert r.view is not None
        r.view.scrollToBottom()
        r.qtbot.waitUntil(
            lambda: any(c.args["group"] == "/g000" for c in r.calls("cancel_count")),
            timeout=WAIT_MS,
        )
    finally:
        r.close()


def test_collapsed_group_count_arrives(
    qtbot: QtBot, icons_theme: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(model_mod, "COUNT_PAINT_MS", 30)
    r = Rig(qtbot, theme=icons_theme, delay_ms=0)
    try:
        r.fake.add_synthetic(
            "/virtual/g.h5", SGroup({"a": SWide(1_234), "b": SWide(7, index_type="creation_order")})
        )
        fid = r.open("/virtual/g.h5")
        m = r.model
        a, b = r.flat(fid, "/a"), r.flat(fid, "/b")
        r.qtbot.waitUntil(lambda: m.index(a, 1).data(BADGE_ROLE) == "1,234 items", timeout=WAIT_MS)
        assert m.index(b, 1).data(BADGE_ROLE) == "7 items"  # new-style: from the badge job
        assert [c.args["group"] for c in r.calls("request_count")] == ["/a"]
        stats = m.group_stats(fid, "/a")
        assert stats is not None
        assert stats.total == 1_234
        assert stats.loaded == 0
    finally:
        r.close()


def test_pandas_badges_keep_their_word_before_a_count(
    qtbot: QtBot,
    icons_theme: Any,
    ci_fixture_path: Callable[[str], Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Milestone 5b 5.4: a pandas key's badge is "pandas DataFrame" / "pandas Series" /
    "pandas table" then " · " and the group's count text, also once the model learns the count
    of a collapsed group (a painted row) or of an expanded one; other groups keep the count."""
    monkeypatch.setattr(model_mod, "COUNT_PAINT_MS", 30)
    r = Rig(qtbot, theme=icons_theme, delay_ms=0)
    try:
        fid = r.open(ci_fixture_path("pandas_store.h5"))
        m = r.model

        def badge(path: str) -> object:
            return m.index(r.flat(fid, path), 1).data(BADGE_ROLE)

        expected = {
            "/fixed": "pandas DataFrame · 14 items",
            "/series": "pandas Series · 2 items",
            "/table": "pandas table · 2 items",
            "/native": "6 items",
        }
        r.qtbot.waitUntil(
            lambda: all(badge(p) == text for p, text in expected.items()), timeout=WAIT_MS
        )
        r.expand(fid, "/table")
        assert r.node(fid, "/table").total == 2
        assert badge("/table") == "pandas table · 2 items"
        assert badge("/native") == "6 items"
    finally:
        r.close()


def test_expanded_group_count(mrig: Rig, ci_fixture_path: Callable[[str], Path]) -> None:
    fid = mrig.open(ci_fixture_path("wide_group.h5"))
    mrig.fake.op_delays["request_count"] = 100
    wide = mrig.expand(fid, "/wide")
    m = mrig.model
    flat = mrig.flat(fid, "/wide")
    assert m.index(flat, 1).data(BADGE_ROLE) == "1,000+ items"
    count = mrig.calls("request_count", group="/wide")
    assert len(count) == 1
    assert count[0].args["hint"].index_type == "name"
    mrig.qtbot.waitUntil(lambda: wide.total == 20_004, timeout=WAIT_MS)
    assert m.index(flat, 1).data(BADGE_ROLE) == "20,004 items"
    assert m.partial_text() == "1,000 of 20,004 links loaded in /wide"


def test_degraded_texts_while_worker_unavailable(qtbot: QtBot) -> None:
    router = PageRouter(max_hold_ms=0.19)  # I/O-thread limit: offset 1,000
    r = Rig(qtbot, view=False, delay_ms=None, router=router)
    try:
        r.fake.add_synthetic("/virtual/w.h5", SGroup({"wide": SWide(5_000), "other": SWide(10)}))
        fid = r.open("/virtual/w.h5")
        r.fake.set_worker_state("unavailable")
        assert not r.model.worker_available
        wide = r.expand(fid, "/wide")
        m = r.model
        flat = r.flat(fid, "/wide")
        assert m.index(flat, 1).data(BADGE_ROLE) == "1,000+ items (count unavailable)"
        assert not r.calls("request_count", group="/wide")
        r.model.request_more(wide)  # start 1,000: still on the I/O thread
        assert len(wide.names) == 2_000
        assert r.model.request_more(wide) is False  # start 2,000 needs the worker
        more = flat + 2_001
        assert m.index(more, 0).data(KIND_ROLE) == Kind.MORE_AFTER
        assert m.index(more, 0).data() == "Listing beyond link 1,000 needs the background worker"
        m.activate_row(more)  # offers the restart: FakeBrowse restarts at once
        assert r.calls("restart_worker")
        assert r.model.worker_available
        assert m.index(more, 0).data(KIND_ROLE) != Kind.MORE_AFTER  # the row went away
        r.qtbot.waitUntil(lambda: wide.total == 5_000, timeout=WAIT_MS)  # count asked again
        assert r.model.request_more(wide)
        assert len(wide.names) == 3_000
    finally:
        r.close()


def test_still_opening_after_slow_ms(mrig: Rig, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(model_mod, "OPEN_SLOW_MS", 50)
    mrig.fake.add_synthetic("/virtual/s.h5", SGroup({"a": SDataset()}))
    mrig.fake.op_delays["open_file"] = 60_000
    fid = mrig.fake.open_file("/virtual/s.h5")
    m = mrig.model
    assert m.rowCount() == 1
    index = m.index(0, 0)
    assert index.data(KIND_ROLE) == Kind.FILE_OPENING
    assert index.data(STATE_ROLE) == RowState.LOADING
    assert m.index(0, 1).data(BADGE_ROLE) is None  # skeleton
    assert m.index(0, 2).data(SIZE_ROLE) == SIZE_PENDING
    mrig.qtbot.waitUntil(
        lambda: m.index(0, 1).data(BADGE_ROLE) == "Still opening (slow storage)…", timeout=WAIT_MS
    )
    mrig.fake.cancel_open(fid)
    assert m.rowCount() == 0
    assert m.files() == []


# ---------------------------------------------------------------------------- files
def test_open_failure_row_and_retry(mrig: Rig) -> None:
    mrig.fake.add_synthetic("/virtual/f.h5", SGroup({"a": SDataset()}))
    mrig.fake.fail("open_file", path="/virtual/f.h5")
    failed: list[int] = []
    mrig.model.fileFailed.connect(failed.append)
    fid = mrig.open("/virtual/f.h5")
    m = mrig.model
    assert failed == [fid]
    assert m.index(0, 0).data(KIND_ROLE) == Kind.FILE_ERROR
    assert m.index(0, 0).data(STATE_ROLE) == RowState.ERROR
    assert m.index(0, 1).data(BADGE_ROLE) == "can't open"
    assert m.index(0, 0).data(ERROR_ROLE).kind == "CorruptFileError"
    assert m.index(0, 0).data(REF_ROLE) == RowRef(
        fid, "/", Kind.FILE_ERROR, mrig.node(fid, "/").id, -1
    )
    m.activate_row(0)  # Retry -> refresh_file -> opened again under the same id
    mrig.qtbot.waitUntil(lambda: m.file_kind(fid) == Kind.FILE, timeout=WAIT_MS)
    assert mrig.calls("refresh_file", file_id=fid)
    assert mrig.texts() == ["f.h5", "a"]


def test_real_bad_file_fails(mrig: Rig, ci_fixture_path: Callable[[str], Path]) -> None:
    fid = mrig.open(ci_fixture_path("bad_not_hdf5.bin"))
    assert mrig.model.file_kind(fid) == Kind.FILE_ERROR
    error = mrig.model.index(0, 0).data(ERROR_ROLE)
    assert error is not None
    assert not error.internal


def test_close_releases_everything(rig: Rig, ci_fixture_path: Callable[[str], Path]) -> None:
    budget = rig.budget
    fid = rig.open(ci_fixture_path("wide_group.h5"))
    zoo = rig.open(ci_fixture_path("zoo.h5"))
    rig.expand(fid, "/wide")
    rig.expand(zoo, "/dtypes")
    rig.qtbot.waitUntil(lambda: bool(rig.model._badges), timeout=WAIT_MS)
    assert budget.used(DECODED_STRINGS) > 0
    zoo_rows = 1 + rig.node(zoo, "/").vis
    rig.fake.close_file(fid)
    assert rig.model.rowCount() == zoo_rows
    assert [name for _, name in rig.model.files()] == ["zoo.h5"]
    assert rig.model.index(0, 0).data() == "zoo.h5"
    rig.fake.close_file(zoo)
    assert rig.model.rowCount() == 0
    assert budget.used(DECODED_STRINGS) == 0
    assert rig.model.loaded_rows == 0


def test_refresh_reloads_and_re_expands(mrig: Rig) -> None:
    mrig.fake.add_synthetic(
        "/virtual/r.h5", SGroup({"a": SGroup({"b": SGroup({"c": SDataset()})}), "z": SDataset()})
    )
    fid = mrig.open("/virtual/r.h5")
    mrig.expand(fid, "/a")
    mrig.expand(fid, "/a/b")
    old_root = mrig.node(fid, "/").gen
    m = mrig.model
    with mrig.qtbot.waitSignal(m.fileReady, timeout=WAIT_MS):
        mrig.fake.refresh_file(fid)
    mrig.qtbot.waitUntil(lambda: m.flat_row_of(fid, "/a/b/c") is not None, timeout=WAIT_MS)
    assert mrig.node(fid, "/").gen == old_root + 1
    assert m.expanded_paths(fid) == ["/", "/a", "/a/b"]
    assert mrig.texts() == ["r.h5", "a", "b", "c", "z"]


def test_two_files_same_name_and_file_state(mrig: Rig) -> None:
    mrig.fake.add_synthetic("/virtual/run1/data.h5", SGroup({}))
    mrig.fake.add_synthetic("/virtual/run2/data.h5", SGroup({}))
    a = mrig.open("/virtual/run1/data.h5")
    b = mrig.open("/virtual/run2/data.h5")
    names = dict(mrig.model.files())
    assert names[a] == "data.h5 — run1"
    assert names[b] == "data.h5 — run2"
    assert mrig.texts() == ["data.h5 — run1", "data.h5 — run2"]
    mrig.fake.set_file_state(a, "changed", plain_error("FileChangedError", "The file changed."))
    assert mrig.model.index(0, 1).data(BADGE_ROLE) == "changed on disk"
    assert mrig.model.index(0, 0).data(ERROR_ROLE).kind == "FileChangedError"
    mrig.fake.set_file_state(a, "ok")
    assert mrig.model.index(0, 1).data(BADGE_ROLE) == "0 items"


def test_lookup_api(mrig: Rig) -> None:
    mrig.fake.add_synthetic("/virtual/d.h5", demo_spec())
    fid = mrig.open("/virtual/d.h5")
    m = mrig.model
    nested = mrig.expand(fid, "/nested")
    assert m.node_for(fid, "/nested") is nested
    assert m.node_for(fid, "/nested/inner") is None  # never expanded
    assert m.local_row(nested, "inner") == 0
    assert m.local_row(nested, "nope") is None
    assert nested.index is not None  # built on first use (charged)
    flat = m.flat_row_of(fid, "/nested/inner")
    assert flat == m.flat_row_of(fid, "/nested") + 1  # type: ignore[operator]
    ref = m.ref_at(flat)
    assert ref == RowRef(fid, "/nested/inner", Kind.GROUP, nested.id, 0)
    assert m.flat_row_of(fid, "/nested/inner/leaf") is None  # not visible
    assert m.flat_row_of(999, "/") is None
    assert m.flat_row_of(fid, "/") == 0
    assert m.ref_at(0) == RowRef(fid, "/", Kind.FILE, mrig.node(fid, "/").id, -1)
    assert m.ref_at(10_000) is None
    siblings = m.sibling_names(flat)
    assert siblings is not None
    names, local, first = siblings
    assert names == nested.names
    assert local == 0
    assert first == flat
    assert m.flat_of_sibling(flat, 0) == flat
    stats = m.group_stats(fid, "/")
    assert stats is not None
    assert (stats.loaded, stats.groups, stats.datasets, stats.links) == (9, 4, 2, 3)
    assert m.group_stats(fid, "/missing") is None
    assert m.expanded_paths(fid) == ["/", "/nested"]
    index = m.index(flat, 0)
    assert index.data(Qt.ItemDataRole.AccessibleTextRole) == "inner, group"
    assert "level 2" in index.data(Qt.ItemDataRole.AccessibleDescriptionRole)
    assert index.data(FILE_ROLE) == fid
    assert m.headerData(1, Qt.Orientation.Horizontal) == "Type"
    assert m.columnCount() == 3
    assert m.rowCount(index) == 0


def test_collapse_all(mrig: Rig) -> None:
    mrig.fake.add_synthetic("/virtual/d.h5", demo_spec())
    fid = mrig.open("/virtual/d.h5")
    mrig.expand(fid, "/nested")
    mrig.expand(fid, "/nested/inner")
    mrig.expand(fid, "/wide")
    mrig.model.collapse_all(fid)
    assert mrig.model.rowCount() == 10  # the file row and the root's links
    assert mrig.model.expanded_paths(fid) == ["/"]
    mrig.model.expand_row(mrig.flat(fid, "/nested"))
    assert mrig.model.flat_row_of(fid, "/nested/inner/leaf") is None  # descendants collapsed


def test_unicode_and_control_names(mrig: Rig) -> None:
    weird = "bad\udcffname\x01"
    mrig.fake.add_synthetic("/virtual/u.h5", SGroup({"日本語": SDataset(), weird: SDataset()}))
    fid = mrig.open("/virtual/u.h5")
    texts = mrig.texts()
    assert "日本語" in texts
    assert "bad\\xffname\\x01" in texts  # escaped for display
    flat = mrig.flat(fid, "/" + weird)
    # Navigation uses the raw name (REF_ROLE / ref_at pass Python objects through Qt; a QString
    # cannot hold the lone surrogate of an undecodable byte).
    ref = mrig.model.ref_at(flat)
    assert ref is not None
    assert ref.path == "/" + weird
    assert mrig.model.index(flat, 0).data(REF_ROLE).path == "/" + weird


# ---------------------------------------------------------------------------- timing
def test_page_insert_at_one_million_rows(qtbot: QtBot) -> None:
    """A 1,000-row page insert with 1,000,000 rows loaded costs model + view <= 10 ms
    (strict; 50 ms relaxed) [T4]."""
    shares = {DECODED_STRINGS: 0.9}
    budget = MemoryBudget(1024 * MiB, shares=shares)
    r = Rig(qtbot, view=True, delay_ms=None, page_size=100_000, budget=budget, height=300)
    try:
        spec = {f"g{i}": SWide(100_000) for i in range(10)}
        spec["tail"] = SWide(5_000)
        r.fake.add_synthetic("/virtual/big.h5", SGroup(spec))
        fid = r.open("/virtual/big.h5")
        for i in range(10):
            r.expand(fid, f"/g{i}")
        assert r.model.rowCount() >= 1_000_000
        r.fake.op_delays["request_page"] = 600_000  # leave the tail's page in flight
        r.fake.delay_ms = 600_000
        r.model.expand_row(r.flat(fid, "/tail"))
        tail = r.node(fid, "/tail")
        assert tail.pending
        assert tail.inflight is not None
        names = [f"t{i:07d}" for i in range(1_000)]
        kinds = bytes([Kind.DATASET]) * 1_000
        addrs = array.array("q", range(1_000))
        timings = []
        for page in range(3):
            start = page * 1_000
            data = PageData(
                fid,
                tail.id,
                tail.gen,
                start,
                names,
                kinds,
                addrs,
                False,
                "name",
                "io",
                0.0,
                1_000 * 120,
            )
            tail.pending, tail.inflight = True, (tail.gen, start)  # as request_more would
            t0 = time.perf_counter()
            r.model.on_page(data)
            timings.append((time.perf_counter() - t0) * 1000.0)
            names = [f"t{start + 1_000 + i:07d}" for i in range(1_000)]
        assert len(tail.names) == 3_000
        assert min(timings) <= limit(10, 50), timings
    finally:
        r.close()


# ---------------------------------------------------------------------------- edge cases
def test_close_while_busy_ignores_late_results(qtbot: QtBot) -> None:
    """model.close() with pages, badges and counts in flight: later deliveries are ignored
    and every lease is released (shutdown while busy)."""
    budget = MemoryBudget(256 * MiB)
    r = Rig(qtbot, view=False, delay_ms=200, budget=budget)
    try:
        r.fake.add_synthetic("/virtual/w.h5", SGroup({"wide": SWide(5_000), "g": SWide(10)}))
        fid = r.open("/virtual/w.h5")
        r.model.expand_row(r.flat(fid, "/wide"))
        r.model.rows_painted(0, 2)
        assert r.node(fid, "/wide").pending
        r.model.close()
        assert budget.used(DECODED_STRINGS) == 0
        qtbot.wait(400)  # the page, badge and count replies arrive now and are ignored
        assert r.model.loaded_rows == 2
        r.model.rows_painted(0, 2)  # no timer, no request after close
        before = len(r.fake.requests)
        qtbot.wait(50)
        assert len(r.fake.requests) == before
    finally:
        r.close()


def test_windows_path_and_huge_count(mrig: Rig) -> None:
    m = mrig.model
    m.add_opening(FileOpening(77, "C:\\Data\\run 1\\données.h5"))
    assert m.index(0, 0).data() == "données.h5"
    assert m.index(0, 0).data(KIND_ROLE) == Kind.FILE_OPENING
    assert m.file_path(77) == "C:\\Data\\run 1\\données.h5"
    m.on_file_closed(FileClosed(77))
    assert m.rowCount() == 0
    mrig.fake.add_synthetic("/virtual/h.h5", SGroup({"huge": SWide(3_000)}))
    fid = mrig.open("/virtual/h.h5")
    huge = mrig.expand(fid, "/huge")
    m.on_count(GroupCount(fid, "/huge", 10**12, "worker"))
    assert huge.total == 10**12
    flat = mrig.flat(fid, "/huge")
    assert m.index(flat, 1).data(BADGE_ROLE) == "1,000,000,000,000 items"
    assert m.partial_text() == "1,000 of 1,000,000,000,000 links loaded in /huge"
    m.on_count(GroupCount(fid, "/nope", 5, "worker"))  # unknown group: ignored
    m.on_storage_size(StorageSize(fid, "/huge/c0000001", 9, node_id=huge.id, row=1, gen=99))
    assert m.index(flat + 2, 2).data(SIZE_ROLE) == SIZE_PENDING  # stale generation: dropped


def test_badge_debounce_for_huge_heap_files(qtbot: QtBot, icons_theme: Any) -> None:
    """Files whose local heap does not fit the metadata cache (``slow_badges``) ask for
    badges 300 ms after a paint, not at once (7.1)."""
    r = Rig(qtbot, theme=icons_theme, delay_ms=None)
    try:
        r.fake.add_synthetic(
            "/virtual/h.h5", SGroup({"a": SDataset(), "b": SDataset()}), slow_badges=True
        )
        t0 = time.perf_counter()
        r.open("/virtual/h.h5")
        qtbot.waitUntil(lambda: bool(r.calls("request_badges")), timeout=WAIT_MS)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert elapsed_ms >= 0.9 * model_mod.BADGE_DEBOUNCE_SLOW_MS
    finally:
        r.close()


def test_badge_requests_debounced_while_scrolling(qtbot: QtBot, icons_theme: Any) -> None:
    """While the scroll position keeps changing, badge requests wait for an 80 ms pause
    (40 wheel notches gave 40 requests without debounce [T13])."""
    r = Rig(qtbot, theme=icons_theme, delay_ms=None, height=300)
    try:
        r.fake.add_synthetic("/virtual/s.h5", SGroup({"wide": SWide(3_000)}))
        fid = r.open("/virtual/s.h5")
        r.expand(fid, "/wide")
        r.page_all(r.node(fid, "/wide"))
        qtbot.waitUntil(lambda: bool(r.calls("request_badges", group="/wide")), timeout=WAIT_MS)
        before = len(r.calls("request_badges", group="/wide"))
        assert r.view is not None
        bar = r.view.verticalScrollBar()
        for step in range(40):
            bar.setValue(bar.value() + 6 * 24)
            qtbot.wait(15)  # a scroll storm: one notch every 15 ms
            assert step < 3 or len(r.calls("request_badges", group="/wide")) - before <= 2
        qtbot.waitUntil(
            lambda: len(r.calls("request_badges", group="/wide")) > before, timeout=WAIT_MS
        )
        assert len(r.calls("request_badges", group="/wide")) - before <= 3
    finally:
        r.close()


# ---------------------------------------------------------------------------- badge accounting
def _badge_batch(
    fid: int,
    node: model_mod.FNode,
    rows: list[int],
    badges: list[str],
    errors: dict[int, ErrorInfo] | None = None,
) -> BadgeBatch:
    return BadgeBatch(
        fid,
        node.id,
        node.gen,
        rows,
        badges,
        [8] * len(rows),
        bytes(node.kinds[r] for r in rows),
        [-1] * len(rows),
        errors or {},
        [],
        True,
    )


def _row_error(row: int) -> ErrorInfo:
    """A badge error as the badge job sends it: the formatted traceback is about 2 KB."""
    error = plain_error("CorruptFileError", "Part of this file is damaged.", detail=f"row {row}")
    return dataclasses.replace(error, technical=f"Traceback (most recent call last):\n{row:>2000}")


def test_badge_lru_charge_covers_what_it_holds(mrig: Rig, monkeypatch: pytest.MonkeyPatch) -> None:
    """The badge lease covers what a churned LRU really holds: the strings, the (node, row) keys
    with their row ints and the ordered dict's slots. tracemalloc (CPython 3.12): 278-284 B per
    entry for 72 B Latin-1 badges ('·' and '×' are Latin-1, so badges are 1-byte strings),
    against 193 B charged with the old 120 B overhead (review mem-7)."""
    monkeypatch.setattr(model_mod, "BADGE_LRU", 5_000)
    mrig.fake.add_synthetic("/virtual/w.h5", SGroup({"wide": SWide(20_500)}))
    fid = mrig.open("/virtual/w.h5")
    wide = mrig.expand(fid, "/wide")
    mrig.page_all(wide)
    m = mrig.model
    shapes = ("int64 · 2×3", "float32 · 100×3", "bool · scalar", "uint8 · 1,000×1,000")
    gc.collect()
    start_lease = m._badge_lease.nbytes
    tracemalloc.start()
    try:
        before = tracemalloc.get_traced_memory()[0]
        for start in range(300, 20_300, 500):  # rows above 256: their ints are not cached
            rows = list(range(start, start + 500))
            m.on_badges(_badge_batch(fid, wide, rows, [f"{shapes[r % 4]}{r % 7}" for r in rows]))
        gc.collect()
        real = tracemalloc.get_traced_memory()[0] - before
    finally:
        tracemalloc.stop()
    assert len(m._badges) == 5_000
    charged = m._badge_lease.nbytes - start_lease
    assert charged >= 0.95 * real, (charged / 5_000, real / 5_000)


def test_badge_errors_are_charged_and_evicted_with_their_badges(
    mrig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A row's badge error (an ErrorInfo with its traceback text) lives in the row's badge LRU
    entry: charged with it and evicted with it. Kept per row outside the LRU, a damaged group
    piled up 3 KB per painted row that nothing charged or evicted (review mem-1: 40,000 rows
    held 113 MB while the gauge showed 3.4 MB)."""
    monkeypatch.setattr(model_mod, "BADGE_LRU", 2_000)
    mrig.fake.add_synthetic("/virtual/d.h5", SGroup({"bad": SWide(3_000), "good": SWide(2_000)}))
    fid = mrig.open("/virtual/d.h5")
    bad = mrig.expand(fid, "/bad")
    mrig.page_all(bad)
    m = mrig.model
    rows = list(range(3_000))
    for start in range(0, 3_000, 500):
        chunk = rows[start : start + 500]
        errors = {r: _row_error(r) for r in chunk}
        m.on_badges(_badge_batch(fid, bad, chunk, ["can't read"] * len(chunk), errors))
    first = mrig.flat(fid, "/bad") + 1

    def kept() -> list[ErrorInfo]:
        found = (m.index(first + r, 0).data(ERROR_ROLE) for r in rows)
        return [e for e in found if e is not None]

    errors_kept = kept()
    assert 0 < len(errors_kept) <= 2_000
    assert m._badge_lease.nbytes >= sum(measure_graph_bytes(e) for e in errors_kept)
    assert budget_ok(mrig.budget)
    # an evicted row is a skeleton again (asked for when painted), not a stale error
    assert m.index(first, 1).data(BADGE_ROLE) is None
    oldest_info = m.paint_info(first)
    assert oldest_info is not None
    assert not oldest_info.warning
    newest = first + rows[-1]
    assert m.index(newest, 1).data(BADGE_ROLE) == "can't read"
    newest_info = m.paint_info(newest)
    assert newest_info is not None
    assert newest_info.warning
    # collapsed, then pushed out of the LRU by another group's badges: nothing of /bad stays
    m.collapse_row(mrig.flat(fid, "/bad"))
    good = mrig.expand(fid, "/good")
    mrig.page_all(good)
    m.on_badges(_badge_batch(fid, good, list(range(2_000)), ["int8 · scalar"] * 2_000))
    m.collapse_row(mrig.flat(fid, "/good"))
    m.expand_row(mrig.flat(fid, "/bad"))
    first = mrig.flat(fid, "/bad") + 1
    assert kept() == []
    assert m._badge_lease.nbytes < 2_000 * 400  # badges only: the errors were released


def budget_ok(budget: MemoryBudget) -> bool:
    return budget.used(DECODED_STRINGS) <= budget.limit(DECODED_STRINGS)


# ---------------------------------------------------------------------------- file rows (7.5)
@pytest.mark.parametrize(
    ("fixture", "badge"),
    [
        ("bad_hdf4.hdf", "HDF4 file"),
        ("bad_matv5.mat", "MATLAB v5 file"),
        ("bad_netcdf3.nc", "NetCDF-3 file"),
        ("bad_not_hdf5.bin", "not an HDF5 file"),
        ("bad_empty.h5", "empty file"),
        ("bad_truncated_noopen.h5", "can't open"),
    ],
)
def test_failed_open_badge_names_the_detected_format(
    mrig: Rig, ci_fixture_path: Callable[[str], Path], fixture: str, badge: str
) -> None:
    """Contract 7.5: a file that is not HDF5 reads "not an HDF5 file" or its detected format,
    so several failed rows can be told apart (review spec-08: all read "can't open")."""
    fid = mrig.open(ci_fixture_path(fixture))
    m = mrig.model
    assert m.file_kind(fid) == Kind.FILE_ERROR
    assert m.index(0, 1).data(BADGE_ROLE) == badge


def test_failed_open_badge_for_an_injected_not_hdf5_error(mrig: Rig) -> None:
    mrig.fake.add_synthetic("/virtual/f.h5", SGroup({}))
    mrig.fake.fail("open_file", path="/virtual/f.h5", error=NotHDF5Error("/virtual/f.h5", "folder"))
    mrig.open("/virtual/f.h5")
    assert mrig.model.index(0, 1).data(BADGE_ROLE) == "folder"


def test_file_state_badges_and_icons(mrig: Rig) -> None:
    """Contract 7.5: "changed on disk" and "not responding" carry the warning icon, a file that
    is gone reads "deleted or moved" with the error icon (review spec-08)."""
    mrig.fake.add_synthetic("/virtual/s.h5", SGroup({"a": SDataset()}))
    fid = mrig.open("/virtual/s.h5")
    m = mrig.model
    cases: tuple[tuple[Literal["changed", "unreachable", "gone"], ErrorInfo | None, str], ...] = (
        ("changed", plain_error("FileChangedError", "The file changed."), "changed on disk"),
        ("unreachable", None, "not responding"),
        ("gone", plain_error("FileGoneError", "The file is gone."), "deleted or moved"),
    )
    for state, error, badge in cases:
        mrig.fake.set_file_state(fid, state, error)
        assert m.index(0, 1).data(BADGE_ROLE) == badge
        info = m.paint_info(0)
        assert info is not None
        assert (info.warning, info.error_icon) == (state != "gone", state == "gone"), state
        assert info.kind == Kind.FILE
    mrig.fake.set_file_state(fid, "ok")
    info = m.paint_info(0)
    assert info is not None
    assert (info.badge, info.warning, info.error_icon) == ("1 item", False, False)
