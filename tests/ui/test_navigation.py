"""NavigationController (contract 4.9, 8.2 "test_navigation.py"): go() to visible and hidden
rows, sequential paging below the row cap, locate + rebase beyond it, missing paths reported
inline, cycles and soft links on the way, cancellation, the filter, history rules (transient
keyboard entry, dwell, mouse pushes), and the connection-order regression.

Logic is driven by ``FakeBrowse`` (synthetic specs, deterministic); the integration rows run a
small harness instead of ``MainWindow``: the real ``BrowseService`` (thread-mode ``IoService``)
with the model, the view in a ``TreePanel``, the controllers and the app event filter, wired
with ``connect_browse`` first (contract 9, W3-B). The 1,024-level chain of ci
``wide_group.h5`` and ``/wide/c0015000`` with the row cap patched to 2,000 (locate on the real
worker) run there.
"""

from __future__ import annotations

import contextlib
import os
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, cast

import pytest
import shiboken6
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFileDialog, QVBoxLayout, QWidget
from pytestqt.qtbot import QtBot

from tests.fakes.browse import FakeBrowse, SDataset, SGroup, SHard, SLink, SWide
from tests.fakes.worker import FakeWorker
from tinyh5.core.budget import HDF5_CACHES, MemoryBudget
from tinyh5.core.nodeinfo import NodeKind
from tinyh5.core.util import MiB
from tinyh5.services.browse import BrowseService
from tinyh5.services.errorinfo import ErrorInfo
from tinyh5.services.io_context import IoContext
from tinyh5.services.io_service import IoService
from tinyh5.services.navigation import NavEntry
from tinyh5.services.page_cost import PageRouter
from tinyh5.services.ports import WorkerPort
from tinyh5.services.recent import RecentFiles
from tinyh5.services.sample import SampleFile
from tinyh5.services.settings import Settings
from tinyh5.services.statprobe import StatProbe
from tinyh5.services.tasks import TaskRegistry
from tinyh5.services.types import Kind
from tinyh5.services.worker_protocol import WOp
from tinyh5.ui import navigation as nav_mod
from tinyh5.ui.errors import GOTO_PARENT, RESTART_WORKER, ErrorPresenter
from tinyh5.ui.navigation import NAV_VIEW, NavigationController, not_found_error, window_start
from tinyh5.ui.open_flows import AppEventFilter, OpenController
from tinyh5.ui.tree import model as model_mod
from tinyh5.ui.tree.model import BADGE_ROLE, FlatTreeModel, RowRef, connect_browse
from tinyh5.ui.tree.panel import TreePanel
from tinyh5.ui.tree.view import FlatTreeView

pytestmark = pytest.mark.gui

WAIT_MS = 20_000
WIDE_DEPTH = 1024  # ci profile of wide_group.h5 (scripts/fixturegen/common.py)


def deep_leaf(depth: int = WIDE_DEPTH) -> str:
    return "/deep" + "".join(f"/l{i}" for i in range(depth)) + "/leaf"


# ================================================================== real-service harness
@dataclass
class Harness:
    """Real BrowseService + model + view (in a TreePanel) + controllers + app event filter."""

    qtbot: QtBot
    budget: MemoryBudget
    browse: BrowseService
    worker: Any
    model: FlatTreeModel
    view: FlatTreeView
    panel: TreePanel
    window: QWidget
    nav: NavigationController
    opener: OpenController
    app_filter: AppEventFilter
    recent: RecentFiles
    settings: Settings
    sample: SampleFile
    io: IoService
    failures: list[ErrorInfo] = field(default_factory=list)

    def open(self, path: str | Path) -> int:
        """Open through the open controller; wait until its row is ready and selected."""
        self.opener.open_paths([str(path)])
        fid = self.file_id(path)
        self.qtbot.waitUntil(
            lambda: (
                self.model.file_kind(fid) in (Kind.FILE, Kind.FILE_ERROR)
                and (ref := self.view.current_ref()) is not None
                and ref.file_id == fid
                and not self.nav.busy
            ),
            timeout=WAIT_MS,
        )
        return fid

    def file_id(self, path: str | Path) -> int:
        """Id of the file row opened from ``path`` (the service keeps ``abspath``)."""
        target = os.path.normcase(os.path.abspath(path))
        for fid, _ in self.model.files():
            known = self.model.file_path(fid)
            if known is not None and os.path.normcase(known) == target:
                return fid
        raise AssertionError(f"{path} is not open")

    def selected(self) -> RowRef | None:
        return self.view.current_ref()

    def selected_path(self) -> str | None:
        ref = self.view.current_ref()
        return ref.path if ref is not None else None

    def wait_selected(self, path: str, *, timeout: int = WAIT_MS) -> None:
        self.qtbot.waitUntil(lambda: self.selected_path() == path, timeout=timeout)
        self.qtbot.waitUntil(lambda: not self.nav.busy, timeout=timeout)


@contextlib.contextmanager
def build_harness(
    qtbot: QtBot,
    theme: Any,
    tmp_path: Path,
    *,
    worker: Literal["fake", "real"] = "fake",
    router: PageRouter | None = None,
    nav_first: bool = False,
    dialog_factory: Callable[[QWidget], QFileDialog] | None = None,
) -> Iterator[Harness]:
    """The W3-B harness. ``nav_first`` builds the controllers before ``connect_browse`` (the
    connection-order regression of contract 8.2)."""
    budget = MemoryBudget(512 * MiB)
    probe = StatProbe(timeout_s=2.0)
    io = IoService(lambda: IoContext(budget, stat_probe=probe), mode="thread", check_payloads=True)
    real_worker: Any
    if worker == "real":
        from tinyh5.services.worker_client import WorkerClient

        real_worker = WorkerClient(budget)
        real_worker.start()
        qtbot.waitUntil(lambda: real_worker.state == "ready", timeout=30_000)
    else:
        real_worker = FakeWorker(MemoryBudget(256 * MiB), mode="deferred")
    tasks = TaskRegistry()
    browse = BrowseService(io, cast(WorkerPort, real_worker), tasks, budget, probe, router=router)
    model = FlatTreeModel(browse, budget)
    view = FlatTreeView()
    window = QWidget()
    window.setObjectName("harnessWindow")
    settings = Settings(tmp_path / "settings.ini")
    recent = RecentFiles(settings.recent())
    sample = SampleFile()

    def controllers() -> tuple[NavigationController, OpenController]:
        nav = NavigationController(model, view, browse)
        opener = OpenController(browse, recent, settings, sample, nav, window, dialog_factory)
        return nav, opener

    if nav_first:
        nav, opener = controllers()
        connect_browse(model, browse)
    else:
        connect_browse(model, browse)  # before anything else is connected (4.6)
        nav, opener = controllers()
    view.currentRefChanged.connect(lambda ev: nav.on_selection(*ev))
    panel = TreePanel(model, view, theme.theme)
    layout = QVBoxLayout(window)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.addWidget(panel)
    window.resize(640, 600)
    window.show()
    qtbot.waitExposed(window)
    app_filter = AppEventFilter()
    app_filter.install()
    app_filter.set_target_window(window)
    opener.attach(app_filter)
    h = Harness(
        qtbot,
        budget,
        browse,
        real_worker,
        model,
        view,
        panel,
        window,
        nav,
        opener,
        app_filter,
        recent,
        settings,
        sample,
        io,
    )
    nav.navigationFailed.connect(h.failures.append)
    try:
        yield h
    finally:
        app_filter.uninstall()
        opener.close()
        nav.close()
        model.close()
        assert browse.shutdown(2.0) is True
        probe.close()
        real_worker.close()
        sample.close()
        for obj in (window, model, browse, tasks, app_filter):
            if shiboken6.isValid(obj):
                shiboken6.delete(obj)
        if worker == "fake" and shiboken6.isValid(real_worker):
            shiboken6.delete(real_worker)
    assert budget.used(HDF5_CACHES) == 0


@pytest.fixture
def harness(qtbot: QtBot, icons_theme: Any, tmp_path: Path) -> Iterator[Harness]:
    with build_harness(qtbot, icons_theme, tmp_path) as h:
        yield h


# ================================================================== FakeBrowse rig
@dataclass
class Rig:
    qtbot: QtBot
    fake: FakeBrowse
    model: FlatTreeModel
    view: FlatTreeView
    nav: NavigationController
    failures: list[ErrorInfo] = field(default_factory=list)
    locations: list[NavEntry | None] = field(default_factory=list)
    history_events: list[tuple[bool, bool]] = field(default_factory=list)

    def open(self, path: str) -> int:
        fid = self.fake.open_file(path)
        self.qtbot.waitUntil(lambda: self.model.file_kind(fid) == Kind.FILE, timeout=WAIT_MS)
        return fid

    def selected_path(self) -> str | None:
        ref = self.view.current_ref()
        return ref.path if ref is not None else None

    def go_and_wait(self, fid: int, path: str, expect: str | None = None) -> None:
        self.nav.go(fid, path)
        self.wait_idle()
        assert self.selected_path() == (expect or path)

    def wait_idle(self) -> None:
        self.qtbot.waitUntil(lambda: not self.nav.busy, timeout=WAIT_MS)

    def flat(self, fid: int, path: str) -> int:
        flat = self.model.flat_row_of(fid, path)
        assert flat is not None, path
        return flat

    def calls(self, op: str) -> list[dict[str, Any]]:
        return [r.args for r in self.fake.calls(op)]


def make_rig(qtbot: QtBot, *, delay_ms: int | None = 0, nav_first: bool = False) -> Rig:
    budget = MemoryBudget(512 * MiB)
    fake = FakeBrowse(budget, delay_ms=delay_ms)
    model = FlatTreeModel(fake, budget)
    view = FlatTreeView()
    view.setModel(model)
    if nav_first:
        nav = NavigationController(model, view, fake)
        connect_browse(model, fake)
    else:
        connect_browse(model, fake)
        nav = NavigationController(model, view, fake)
    view.currentRefChanged.connect(lambda ev: nav.on_selection(*ev))
    view.resize(640, 480)
    view.show()
    qtbot.waitExposed(view)
    rig = Rig(qtbot, fake, model, view, nav)
    nav.navigationFailed.connect(rig.failures.append)
    nav.locationChanged.connect(rig.locations.append)
    nav.historyChanged.connect(lambda b, f: rig.history_events.append((b, f)))
    return rig


def close_rig(rig: Rig) -> None:
    rig.nav.close()
    rig.model.close()
    rig.fake.close()
    for obj in (rig.view, rig.model, rig.nav, rig.fake):
        if shiboken6.isValid(obj):
            shiboken6.delete(obj)


@pytest.fixture
def rig(qtbot: QtBot) -> Iterator[Rig]:
    r = make_rig(qtbot)
    try:
        yield r
    finally:
        close_rig(r)


@pytest.fixture
def cap_2000(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(model_mod, "NODE_ROW_CAP", 2_000)


SPEC = SGroup(
    {
        "a": {"b": {"c": SDataset("float32", (4,)), "d": SDataset("int8", (1,))}},
        "x": SDataset("int8", (2,)),
        "wide": SWide(20_004),
        "small": SWide(5_000),
        "g": {"self": SHard("/g"), "inner": SDataset("int8", (1,))},
        "t": {"leaf": SDataset("int16", (3,))},
        "lnk": SLink("/t"),
        "ext": SLink("/data", kind="external", filename="other.h5"),
        "broken": SLink("/nowhere", kind="broken"),
    }
)
DEMO = "/virtual/nav/demo.h5"


@pytest.fixture
def demo(rig: Rig) -> int:
    rig.fake.add_synthetic(DEMO, SPEC)
    return rig.open(DEMO)


# ================================================================== pure helpers
def test_window_start_keeps_one_page_of_context_above() -> None:
    assert window_start(0) == 0
    assert window_start(999) == 0
    assert window_start(1_000) == 0
    assert window_start(1_999) == 0
    assert window_start(15_000) == 14_000
    assert window_start(15_999) == 14_000
    assert window_start(1_500_000) == 1_499_000


def test_not_found_error_is_presented_with_go_to_enclosing_group() -> None:
    error = not_found_error("/a/b", file_path="/tmp/x.h5", missing="/a")
    assert error.kind == "ObjectNotFoundError"
    assert error.user_message == "Nothing exists at '/a/b' in this file."
    assert error.object_path == "/a"
    p = ErrorPresenter.present(error, context="object")
    assert p.title == "Nothing at this path"
    assert p.message == "Nothing exists at '/a/b' in this file."
    assert p.actions == ((GOTO_PARENT, "Go to Enclosing Group"),)
    undecodable = not_found_error("/a/\udcff")
    assert "\\xff" in undecodable.user_message  # display_text escapes lone surrogates


# ================================================================== go(): visible and hidden
def test_go_to_a_visible_row_selects_it_and_pushes(rig: Rig, demo: int) -> None:
    assert rig.model.flat_row_of(demo, "/x") is not None  # the root is expanded on open
    rig.nav.go(demo, "/x")
    assert rig.selected_path() == "/x"  # synchronous: no waiting for a visible row
    assert not rig.nav.busy
    assert rig.nav.location() == NavEntry(demo, "/x")
    assert rig.nav.history.entries() == [NavEntry(demo, "/x")]
    rig.nav.go(demo, "x/")  # normalised: the same entry, no second push
    assert rig.nav.history.entries() == [NavEntry(demo, "/x")]


def test_go_expands_every_collapsed_ancestor(rig: Rig, demo: int) -> None:
    assert rig.model.node_for(demo, "/a") is None
    rig.go_and_wait(demo, "/a/b/c")
    a = rig.model.node_for(demo, "/a")
    b = rig.model.node_for(demo, "/a/b")
    assert a is not None
    assert a.expanded
    assert b is not None
    assert b.expanded
    assert rig.nav.location() == NavEntry(demo, "/a/b/c")
    assert rig.nav.history.entries() == [NavEntry(demo, "/a/b/c")]
    assert rig.failures == []
    # the selected row is centred in the viewport
    rect = rig.view.visualRect(rig.view.currentIndex())
    assert rig.view.viewport().rect().contains(rect.center())


def test_go_to_the_file_row_and_waits_for_an_opening_file(qtbot: QtBot) -> None:
    rig = make_rig(qtbot, delay_ms=150)
    try:
        rig.fake.add_synthetic(DEMO, SPEC)
        fid = rig.fake.open_file(DEMO)
        rig.nav.go(fid, "/a/b/d")  # before the file is open
        assert rig.nav.busy
        rig.wait_idle()
        assert rig.selected_path() == "/a/b/d"
        rig.nav.go(fid, "/")
        ref = rig.view.current_ref()
        assert ref is not None
        assert ref == rig.model.ref_at(rig.flat(fid, "/"))
        assert ref.kind == Kind.FILE
    finally:
        close_rig(rig)


def test_go_pages_sequentially_below_the_cap(rig: Rig, demo: int) -> None:
    rig.go_and_wait(demo, "/small/c0003500")
    starts = [c["start"] for c in rig.calls("request_page") if c["group"] == "/small"]
    assert starts == [0, 1_000, 2_000, 3_000]
    assert rig.calls("locate_child") == []
    node = rig.model.node_for(demo, "/small")
    assert node is not None
    assert node.base == 0


def test_go_beyond_the_cap_locates_and_rebases(rig: Rig, demo: int, cap_2000: None) -> None:
    rig.go_and_wait(demo, "/wide/c0015000")
    assert rig.calls("locate_child") == [{"file_id": demo, "group": "/wide", "name": "c0015000"}]
    node = rig.model.node_for(demo, "/wide")
    assert node is not None
    assert node.base == 14_000  # max(0, p - p % PAGE_SIZE - PAGE_SIZE)
    assert node.names[15_000 - node.base] == "c0015000"
    starts = [c["start"] for c in rig.calls("request_page") if c["group"] == "/wide"]
    assert starts == [0, 1_000, 14_000, 15_000]
    before = rig.model.ref_at(rig.flat(demo, "/wide") + 1)
    assert before is not None
    assert before.kind == Kind.MORE_BEFORE
    assert rig.nav.history.entries() == [NavEntry(demo, "/wide/c0015000")]


def test_go_into_a_rebased_window_locates_names_before_it(
    rig: Rig, demo: int, cap_2000: None
) -> None:
    rig.go_and_wait(demo, "/wide/c0015000")
    rig.go_and_wait(demo, "/wide/c0000007")  # before the window: located, rebased to 0
    node = rig.model.node_for(demo, "/wide")
    assert node is not None
    assert node.base == 0
    assert len(rig.calls("locate_child")) == 2


# ================================================================== failures
def test_a_missing_component_fails_inline_and_keeps_the_deepest_group(rig: Rig, demo: int) -> None:
    rig.nav.go(demo, "/a/nope/c")
    rig.wait_idle()
    assert rig.selected_path() == "/a"
    assert len(rig.failures) == 1
    error = rig.failures[0]
    assert error.kind == "ObjectNotFoundError"
    assert error.user_message == "Nothing exists at '/a/nope/c' in this file."
    assert error.object_path == "/a/nope"
    assert error.file_path == rig.fake.file_path(demo)
    # the deepest group found is pushed, so Back returns to where the user was
    assert rig.nav.history.entries() == [NavEntry(demo, "/a")]


def test_go_to_a_name_typed_as_it_is_shown(rig: Rig) -> None:
    """Names with control characters or bytes that are not UTF-8 are shown with backslash
    escapes; Go to Path with the shown text finds them (review ui-9), and a name that really
    contains the typed backslash is found first."""
    rig.fake.add_synthetic(
        "/virtual/nav/esc.h5",
        SGroup(
            {
                "tab\tname": SDataset(),
                "raw\udcffbyte": {"in": SDataset()},
                "c1\x85": SDataset(),
                "back\\tslash": SDataset(),
                "back\tslash": SDataset(),
            }
        ),
    )
    fid = rig.open("/virtual/nav/esc.h5")
    rig.go_and_wait(fid, "/tab\\tname", expect="/tab\tname")
    rig.go_and_wait(fid, "/raw\\xffbyte/in", expect="/raw\udcffbyte/in")
    rig.go_and_wait(fid, "/c1\\x85", expect="/c1\x85")
    rig.go_and_wait(fid, "/back\\tslash")  # the literal name exists: it wins
    rig.go_and_wait(fid, "/back\tslash")
    assert rig.failures == []
    rig.nav.go(fid, "/tab\\tnope")
    rig.wait_idle()
    assert [e.user_message for e in rig.failures] == [
        "Nothing exists at '/tab\\tnope' in this file."
    ]


def test_a_missing_child_of_a_complete_group_is_not_located(rig: Rig, demo: int) -> None:
    rig.nav.go(demo, "/small/zzz")
    rig.wait_idle()
    assert rig.selected_path() == "/small"
    assert [e.kind for e in rig.failures] == ["ObjectNotFoundError"]
    assert rig.calls("locate_child") == []  # paged to the end: 5,000 links, all loaded


def test_a_missing_child_beyond_the_cap_is_located_as_absent(
    rig: Rig, demo: int, cap_2000: None
) -> None:
    rig.nav.go(demo, "/wide/zzz")
    rig.wait_idle()
    assert len(rig.calls("locate_child")) == 1
    assert rig.selected_path() == "/wide"
    assert rig.failures[0].user_message == "Nothing exists at '/wide/zzz' in this file."


@pytest.mark.parametrize(
    ("path", "hint"),
    [
        ("/x/more", "'/x' is a dataset, not a group."),
        ("/ext/data", "'/ext' is an external link to another file"),
    ],
)
def test_a_non_group_in_the_middle_ends_the_walk(rig: Rig, demo: int, path: str, hint: str) -> None:
    rig.nav.go(demo, path)
    rig.wait_idle()
    assert rig.selected_path() == "/"  # the file row: the deepest group found
    error = rig.failures[0]
    assert error.kind == "ObjectNotFoundError"
    assert error.hint is not None
    assert error.hint.startswith(hint)


def test_worker_unavailable_fails_with_its_presentation(
    rig: Rig, demo: int, cap_2000: None
) -> None:
    rig.fake.set_worker_state("unavailable")
    rig.nav.go(demo, "/wide/c0015000")
    rig.wait_idle()
    assert rig.selected_path() == "/wide"
    assert [e.kind for e in rig.failures] == ["WorkerUnavailable"]
    p = ErrorPresenter.present(rig.failures[0], context="object")
    assert (RESTART_WORKER, "Restart Background Worker") in p.actions


def test_a_page_error_on_the_way_ends_with_that_error(rig: Rig, demo: int) -> None:
    rig.fake.fail("request_page", path="/a")
    rig.nav.go(demo, "/a/b/c")
    rig.wait_idle()
    assert rig.selected_path() == "/a"
    assert [e.kind for e in rig.failures] == ["CorruptFileError"]


# ================================================================== cycles and links
def test_a_hard_link_cycle_continues_at_its_ancestor(rig: Rig, demo: int) -> None:
    rig.go_and_wait(demo, "/g/self/self/inner", expect="/g/inner")
    cycle = rig.model.ref_at(rig.flat(demo, "/g/self"))
    assert cycle is not None
    assert cycle.kind == Kind.CYCLE
    assert rig.nav.history.entries() == [NavEntry(demo, "/g/inner")]


def test_a_soft_link_in_the_middle_is_followed(rig: Rig, demo: int) -> None:
    rig.go_and_wait(demo, "/lnk/leaf", expect="/t/leaf")
    inspects = [c for c in rig.calls("inspect") if c["view"] == NAV_VIEW]
    assert [c["path"] for c in inspects] == ["/lnk"]


def test_a_synthetic_soft_link_loop_ends_the_walk(rig: Rig) -> None:
    """FakeBrowse follows a soft link at most 16 times, as HDF5 does (lead fix, wave 3: it
    recursed without bound and logged a RecursionError for the loop rows' badges)."""
    spec = SGroup({"loop_a": SLink("/loop_b"), "loop_b": SLink("/loop_a"), "x": SDataset()})
    rig.fake.add_synthetic("/virtual/nav/loop.h5", spec)
    fid = rig.open("/virtual/nav/loop.h5")
    rows = [rig.model.index(rig.flat(fid, path), 1) for path in ("/loop_a", "/loop_b")]
    rig.qtbot.waitUntil(
        lambda: all(index.data(BADGE_ROLE) is not None for index in rows), timeout=WAIT_MS
    )
    with rig.qtbot.waitSignal(rig.fake.inspected, timeout=WAIT_MS) as blocker:
        rig.fake.inspect(("test", 0), fid, "/loop_a")
    info = blocker.args[0].info
    assert info.kind == NodeKind.BROKEN_LINK
    assert info.broken_reason is not None
    assert "loop" in info.broken_reason
    rig.nav.go(fid, "/loop_a/x")
    rig.wait_idle()
    assert [e.kind for e in rig.failures] == [nav_mod.NOT_FOUND_KIND]
    ref = rig.view.current_ref()
    assert ref is not None
    assert (ref.file_id, ref.kind) == (fid, Kind.FILE)  # the deepest group: the root


def test_go_target_follows_soft_links_and_asks_for_external_files(rig: Rig, demo: int) -> None:
    requests: list[object] = []
    rig.nav.openTargetRequested.connect(requests.append)
    rig.nav.go_target(demo, "/lnk")
    rig.qtbot.waitUntil(lambda: rig.selected_path() == "/t", timeout=WAIT_MS)
    rig.nav.go_target(demo, "/ext")
    rig.qtbot.waitUntil(lambda: len(requests) == 1, timeout=WAIT_MS)
    req = requests[0]
    assert getattr(req, "object_path", None) == "/data"
    assert str(getattr(req, "path", "")).endswith("other.h5")
    rig.nav.go_target(demo, "/broken")
    rig.qtbot.waitUntil(lambda: len(rig.failures) == 1, timeout=WAIT_MS)
    assert rig.selected_path() == "/broken"
    assert rig.failures[0].hint == "'/broken' is a broken soft link."


# ================================================================== cancellation
def test_a_newer_go_cancels_an_unfinished_one(qtbot: QtBot) -> None:
    rig = make_rig(qtbot, delay_ms=150)
    try:
        rig.fake.add_synthetic(DEMO, SPEC)
        fid = rig.open(DEMO)
        rig.nav.go(fid, "/a/b/c")  # needs two pages: unfinished when the next go comes
        assert rig.nav.busy
        rig.nav.go(fid, "/t/leaf")
        rig.wait_idle()
        assert rig.selected_path() == "/t/leaf"
        # the first walk's pages still arrive and must change nothing
        qtbot.waitUntil(lambda: rig.fake.pending == 0, timeout=WAIT_MS)
        assert rig.selected_path() == "/t/leaf"
        assert rig.nav.history.entries() == [NavEntry(fid, "/t/leaf")]
    finally:
        close_rig(rig)


def test_a_user_selection_cancels_the_walk(qtbot: QtBot) -> None:
    rig = make_rig(qtbot, delay_ms=150)
    try:
        rig.fake.add_synthetic(DEMO, SPEC)
        fid = rig.open(DEMO)
        rig.nav.go(fid, "/a/b/c")
        rect = rig.view.visualRect(rig.model.index(rig.flat(fid, "/x"), 0))
        qtbot.mouseClick(rig.view.viewport(), Qt.MouseButton.LeftButton, pos=rect.center())
        assert not rig.nav.busy
        assert rig.selected_path() == "/x"
        qtbot.waitUntil(lambda: rig.fake.pending == 0, timeout=WAIT_MS)
        assert rig.selected_path() == "/x"
        assert rig.nav.history.entries() == [NavEntry(fid, "/x")]
    finally:
        close_rig(rig)


def test_closing_the_file_ends_the_walk_and_drops_its_history(qtbot: QtBot) -> None:
    rig = make_rig(qtbot, delay_ms=100)
    try:
        rig.fake.add_synthetic(DEMO, SPEC)
        rig.fake.add_synthetic("/virtual/nav/other.h5", SPEC)
        fid = rig.open(DEMO)
        other = rig.open("/virtual/nav/other.h5")
        rig.go_and_wait(other, "/x")
        rig.go_and_wait(fid, "/x")
        rig.nav.go(fid, "/a/b/c")
        rig.fake.close_file(fid)
        assert not rig.nav.busy
        assert rig.nav.history.entries() == [NavEntry(other, "/x")]
        assert not rig.nav.can_back()
    finally:
        close_rig(rig)


def test_go_clears_a_filter_that_hides_the_target(qtbot: QtBot, icons_theme: Any) -> None:
    rig = make_rig(qtbot)
    panel = TreePanel(rig.model, rig.view, icons_theme.theme)
    panel.show()
    try:
        rig.fake.add_synthetic(DEMO, SPEC)
        fid = rig.open(DEMO)
        panel.filter_edit.setText("small")
        qtbot.waitUntil(lambda: rig.model.filtering, timeout=WAIT_MS)
        rig.go_and_wait(fid, "/a/b/c")
        assert not rig.model.filtering
        assert panel.filter_edit.text() == ""
        # a target that the filter shows is selected without clearing it
        panel.filter_edit.setText("small")
        qtbot.waitUntil(lambda: rig.model.filtering, timeout=WAIT_MS)
        rig.go_and_wait(fid, "/small")
        assert rig.model.filtering
    finally:
        panel.filter_controller.clear()
        close_rig(rig)
        if shiboken6.isValid(panel):
            shiboken6.delete(panel)


# ================================================================== history
def _press(qtbot: QtBot, view: FlatTreeView, key: Qt.Key, times: int = 1) -> None:
    for _ in range(times):
        qtbot.keyClick(view, key)


def test_keyboard_moves_share_one_transient_entry(
    rig: Rig, demo: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    rig.go_and_wait(demo, "/wide/c0000003")
    start = NavEntry(demo, "/wide/c0000003")
    rig.view.setFocus()
    _press(rig.qtbot, rig.view, Qt.Key.Key_Down, 100)
    assert rig.selected_path() == "/wide/c0000103"
    assert rig.nav.history.entries() == [start, NavEntry(demo, "/wide/c0000103")]
    rig.nav.back()
    assert rig.selected_path() == "/wide/c0000003"
    assert rig.nav.history.current() == start
    assert rig.nav.can_forward()
    rig.nav.forward()
    assert rig.selected_path() == "/wide/c0000103"

    # a mouse click pushes
    rect = rig.view.visualRect(rig.model.index(rig.flat(demo, "/wide/c0000105"), 0))
    rig.qtbot.mouseClick(rig.view.viewport(), Qt.MouseButton.LeftButton, pos=rect.center())
    assert rig.nav.history.current() == NavEntry(demo, "/wide/c0000105")
    assert len(rig.nav.history) == 3

    # after the dwell the transient entry is permanent: the next move pushes again
    monkeypatch.setattr(nav_mod, "HISTORY_DWELL_MS", 50)
    _press(rig.qtbot, rig.view, Qt.Key.Key_Down)  # pushes a transient entry (c0000106)
    assert len(rig.nav.history) == 4
    _press(rig.qtbot, rig.view, Qt.Key.Key_Down)  # replaces it (c0000107)
    assert len(rig.nav.history) == 4
    rig.qtbot.waitUntil(lambda: not rig.nav._dwell.isActive(), timeout=WAIT_MS)
    _press(rig.qtbot, rig.view, Qt.Key.Key_Down)  # dwell passed: a new entry (c0000108)
    assert [e.path for e in rig.nav.history.entries()] == [
        "/wide/c0000003",
        "/wide/c0000103",
        "/wide/c0000105",
        "/wide/c0000107",
        "/wide/c0000108",
    ]
    rig.nav.back()
    assert rig.selected_path() == "/wide/c0000107"


def test_arrowing_back_onto_the_start_merges_the_transient_entry(rig: Rig, demo: int) -> None:
    rig.go_and_wait(demo, "/wide/c0000010")
    rig.view.setFocus()
    _press(rig.qtbot, rig.view, Qt.Key.Key_Down, 3)
    _press(rig.qtbot, rig.view, Qt.Key.Key_Up, 3)
    assert rig.nav.history.entries() == [NavEntry(demo, "/wide/c0000010")]
    _press(rig.qtbot, rig.view, Qt.Key.Key_Down)  # a new transient entry after the merge
    assert len(rig.nav.history) == 2


def test_programmatic_selection_never_pushes(rig: Rig, demo: int) -> None:
    rig.view.select_flat(rig.flat(demo, "/x"))
    assert rig.nav.location() == NavEntry(demo, "/x")
    assert len(rig.nav.history) == 0


def test_back_forward_up_and_history_signal(rig: Rig, demo: int) -> None:
    rig.go_and_wait(demo, "/x")
    rig.go_and_wait(demo, "/a/b/c")
    assert rig.history_events[-1] == (True, False)
    rig.nav.back()
    rig.wait_idle()
    assert rig.selected_path() == "/x"
    assert rig.history_events[-1] == (False, True)
    rig.nav.forward()
    rig.wait_idle()
    assert rig.selected_path() == "/a/b/c"
    rig.nav.up()
    rig.wait_idle()
    assert rig.selected_path() == "/a/b"
    assert [e.path for e in rig.nav.history.entries()] == ["/x", "/a/b/c", "/a/b"]
    rig.nav.up()
    rig.nav.up()
    assert rig.selected_path() == "/"
    rig.nav.up()  # at the file row: nothing
    assert rig.selected_path() == "/"
    rig.nav.back()
    assert rig.selected_path() == "/a"


def test_selecting_a_more_row_moves_the_location_but_records_nothing(
    rig: Rig, demo: int, cap_2000: None
) -> None:
    rig.go_and_wait(demo, "/wide/c0015000")
    entries = rig.nav.history.entries()
    more = rig.model.index(rig.flat(demo, "/wide") + 1, 0)
    rig.view.scrollTo(more)
    rect = rig.view.visualRect(more)
    rig.qtbot.mouseClick(rig.view.viewport(), Qt.MouseButton.LeftButton, pos=rect.center())
    ref = rig.view.current_ref()
    assert ref is not None
    assert ref.kind == Kind.MORE_BEFORE
    assert rig.nav.location() == NavEntry(demo, "/wide")
    assert rig.nav.history.entries() == entries


# ================================================================== connection order
def test_navigation_works_when_connected_before_the_model(qtbot: QtBot, cap_2000: None) -> None:
    """The controller's slots on the service come first; it still waits on the model's own
    pageApplied, so the rows exist when it looks (contract 4.6, R-12)."""
    rig = make_rig(qtbot, nav_first=True)
    try:
        rig.fake.add_synthetic(DEMO, SPEC)
        fid = rig.open(DEMO)
        rig.go_and_wait(fid, "/a/b/c")
        rig.go_and_wait(fid, "/wide/c0015000")
        rig.go_and_wait(fid, "/lnk/leaf", expect="/t/leaf")
        assert rig.failures == []
    finally:
        close_rig(rig)


def test_synchronous_results_do_not_confuse_the_walk(qtbot: QtBot, cap_2000: None) -> None:
    """FakeBrowse with delay None answers inside each request (re-entrant deliveries)."""
    rig = make_rig(qtbot, delay_ms=None)
    try:
        rig.fake.add_synthetic(DEMO, SPEC)
        fid = rig.fake.open_file(DEMO)
        assert rig.model.file_kind(fid) == Kind.FILE
        rig.nav.go(fid, "/a/b/c")
        assert rig.selected_path() == "/a/b/c"
        rig.nav.go(fid, "/wide/c0015000")
        assert rig.selected_path() == "/wide/c0015000"
        rig.nav.go(fid, "/g/self/inner")
        assert rig.selected_path() == "/g/inner"
        assert not rig.nav.busy
        assert rig.failures == []
    finally:
        close_rig(rig)


# ================================================================== real service
def test_go_into_the_1024_deep_chain_and_back(
    harness: Harness,
    ci_fixture_path: Callable[[str], Path],
    record_property: Callable[[str, object], None],
) -> None:
    h = harness
    fid = h.open(ci_fixture_path("wide_group.h5"))
    h.wait_selected("/")
    leaf = deep_leaf()
    t0 = time.perf_counter()
    h.nav.go(fid, leaf)
    h.wait_selected(leaf, timeout=120_000)
    elapsed = time.perf_counter() - t0
    record_property("deep_chain_go_s", round(elapsed, 3))
    ref = h.selected()
    assert ref is not None
    assert ref.kind == Kind.DATASET
    assert h.failures == []
    assert h.nav.history.entries() == [NavEntry(fid, "/"), NavEntry(fid, leaf)]
    h.nav.back()
    h.wait_selected("/")
    h.nav.forward()
    h.wait_selected(leaf)
    # the leaf's ancestors are expanded once; going there again is immediate
    h.nav.go(fid, "/deep/l0")
    assert h.selected_path() == "/deep/l0"


def test_go_to_a_deep_child_rebases_via_locate_on_the_real_worker(
    qtbot: QtBot,
    icons_theme: Any,
    tmp_path: Path,
    ci_fixture_path: Callable[[str], Path],
    cap_2000: None,
) -> None:
    with build_harness(qtbot, icons_theme, tmp_path, worker="real") as h:
        fid = h.open(ci_fixture_path("wide_group.h5"))
        ops: list[WOp] = []
        submit = h.worker.submit

        def spy(op: WOp, **kwargs: Any) -> int:
            ops.append(op)
            return int(submit(op, **kwargs))

        h.worker.submit = spy
        h.nav.go(fid, "/wide/c0015000")
        h.wait_selected("/wide/c0015000", timeout=60_000)
        node = h.model.node_for(fid, "/wide")
        assert node is not None
        assert node.base == 14_000
        assert node.names[15_000 - node.base] == "c0015000"
        assert h.failures == []
        assert WOp.LOCATE in ops  # the real worker located it
        # a name that does not exist is located as absent by the worker
        h.nav.go(fid, "/wide/c9999999")
        h.qtbot.waitUntil(lambda: len(h.failures) == 1, timeout=60_000)
        assert h.failures[0].kind == "ObjectNotFoundError"
        assert h.selected_path() == "/wide"


def test_real_service_navigation_when_connected_before_the_model(
    qtbot: QtBot, icons_theme: Any, tmp_path: Path, ci_fixture_path: Callable[[str], Path]
) -> None:
    """The connection-order regression on the real service: the controllers are built (and
    connect to BrowseService) before ``connect_browse``."""
    with build_harness(qtbot, icons_theme, tmp_path, nav_first=True) as h:
        zoo = h.open(ci_fixture_path("zoo.h5"))
        h.nav.go(zoo, "/dtypes/int8")
        h.wait_selected("/dtypes/int8")
        wide = h.open(ci_fixture_path("wide_group.h5"))
        h.nav.go(wide, "/deep/l0/l1/l2")
        h.wait_selected("/deep/l0/l1/l2")
        h.nav.back()
        h.wait_selected("/")
        assert h.selected() is not None
        assert h.failures == []


def test_real_service_cycles_soft_links_and_missing_paths(
    harness: Harness, ci_fixture_path: Callable[[str], Path]
) -> None:
    h = harness
    fid = h.open(ci_fixture_path("zoo.h5"))
    h.nav.go(fid, "/cycle/root/dtypes/int8")
    h.wait_selected("/dtypes/int8")
    h.nav.go(fid, "/links/soft_to_group/beta")
    h.wait_selected("/groups/compact_3/beta")
    assert h.failures == []
    h.nav.go(fid, "/dtypes/no_such_dataset")
    h.qtbot.waitUntil(lambda: len(h.failures) == 1, timeout=WAIT_MS)
    assert h.selected_path() == "/dtypes"
    assert h.failures[0].user_message == (
        "Nothing exists at '/dtypes/no_such_dataset' in this file."
    )
    assert [e.path for e in h.nav.history.entries()] == [
        "/",
        "/dtypes/int8",
        "/groups/compact_3/beta",
        "/dtypes",
    ]
    # /links/soft_loop_a and soft_loop_b point at each other: the walk gives up
    h.nav.go(fid, "/links/soft_loop_a/x")
    h.qtbot.waitUntil(lambda: len(h.failures) == 2, timeout=WAIT_MS)
    assert h.failures[1].kind == "ObjectNotFoundError"
    assert h.selected_path() == "/links"
    # an external link in the middle of a path is not followed
    h.nav.go(fid, "/links/external/x")
    h.qtbot.waitUntil(lambda: len(h.failures) == 3, timeout=WAIT_MS)
    assert h.failures[2].hint is not None
    assert "external link" in h.failures[2].hint
