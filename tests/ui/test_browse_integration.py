"""Wave-2 integration: the real ``BrowseService`` (thread-mode ``IoService``, real ``StatProbe``,
``FakeWorker`` in deferred mode) driving the tree, the inspector and the object summary, wired
as contract 4.6 says (``connect_browse`` first, the panels after). The component tests use
``FakeBrowse``; these check that the real service's payloads, ordering and file-id rules suit
the components (duplicate open under another path, Try Again on a failed open, counts from the
worker, Show more on the I/O thread, close releasing every reservation)."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import pytest
import shiboken6
from pytestqt.qtbot import QtBot

from tests.fakes.worker import FakeWorker
from tinyh5.core.budget import DECODED_STRINGS, HDF5_CACHES, MemoryBudget
from tinyh5.core.util import MiB
from tinyh5.services.browse import BrowseService
from tinyh5.services.describe import CARD_DIMENSIONS, CARD_GROUP
from tinyh5.services.io_context import IoContext
from tinyh5.services.io_service import IoService
from tinyh5.services.ports import WorkerPort
from tinyh5.services.statprobe import StatProbe
from tinyh5.services.tasks import TaskRegistry
from tinyh5.services.types import Kind
from tinyh5.services.worker_protocol import WOp
from tinyh5.ui.center.summary import ObjectSummaryPage
from tinyh5.ui.inspector.panel import InspectorPanel
from tinyh5.ui.theme.fonts import fallback_data_font
from tinyh5.ui.tree.model import BADGE_ROLE, FlatTreeModel, RowRef, connect_browse
from tinyh5.ui.tree.panel import TreePanel
from tinyh5.ui.tree.view import FlatTreeView

pytestmark = pytest.mark.gui

WAIT_MS = 20_000


@dataclass
class Harness:
    qtbot: QtBot
    budget: MemoryBudget
    probe: StatProbe
    worker: FakeWorker
    tasks: TaskRegistry
    browse: BrowseService
    model: FlatTreeModel
    view: FlatTreeView
    panel: TreePanel
    inspector: InspectorPanel
    summary: ObjectSummaryPage

    def open(self, path: str | Path) -> int:
        file_id = self.browse.open_file(str(path))
        self.wait_file(file_id)
        return file_id

    def wait_file(self, file_id: int) -> None:
        self.qtbot.waitUntil(
            lambda: self.model.file_kind(file_id) in (Kind.FILE, Kind.FILE_ERROR), timeout=WAIT_MS
        )

    def flat(self, file_id: int, path: str) -> int:
        flat = self.model.flat_row_of(file_id, path)
        assert flat is not None, path
        return flat

    def inspect(self, file_id: int, path: str) -> None:
        self.inspector.show_object(file_id, path)
        inspector = self.inspector

        def loaded() -> bool:
            info = inspector.info()
            return (
                info is not None
                and info.path == path
                and not inspector._inspect.active
                and not inspector._attrs.active
            )

        self.qtbot.waitUntil(loaded, timeout=WAIT_MS)


@pytest.fixture
def h(qtbot: QtBot, icons_theme: Any) -> Iterator[Harness]:
    budget = MemoryBudget(512 * MiB)
    probe = StatProbe(timeout_s=2.0)
    io = IoService(lambda: IoContext(budget, stat_probe=probe), mode="thread", check_payloads=True)
    worker = FakeWorker(MemoryBudget(256 * MiB), mode="deferred")
    tasks = TaskRegistry()
    browse = BrowseService(io, cast(WorkerPort, worker), tasks, budget, probe)
    model = FlatTreeModel(browse, budget)
    connect_browse(model, browse)  # before anything else is connected to the service (4.6)
    view = FlatTreeView()
    panel = TreePanel(model, view, icons_theme.theme)
    qtbot.addWidget(panel)
    panel.resize(640, 600)
    panel.show()
    qtbot.waitExposed(panel)
    data_font = fallback_data_font()
    inspector = InspectorPanel(browse, icons_theme.theme, data_font, budget)
    qtbot.addWidget(inspector)
    inspector.resize(420, 900)
    inspector.show()
    summary = ObjectSummaryPage(
        browse, model, icons_theme.theme, icons_theme.icons, data_font, budget=budget
    )
    qtbot.addWidget(summary)
    summary.resize(820, 900)
    summary.show()
    harness = Harness(
        qtbot, budget, probe, worker, tasks, browse, model, view, panel, inspector, summary
    )
    try:
        yield harness
    finally:
        inspector.popup.close()
        inspector.release_memory()
        model.close()
        assert browse.shutdown(2.0) is True
        probe.close()
        worker.close()
        for obj in (summary, inspector, panel, model, browse, tasks, worker):
            if shiboken6.isValid(obj):
                shiboken6.delete(obj)
    assert budget.used(HDF5_CACHES) == 0


def test_tree_inspector_and_summary_on_the_real_service(
    h: Harness, ci_fixture_path: Callable[[str], Path]
) -> None:
    zoo = h.open(ci_fixture_path("zoo.h5"))
    wide = h.open(ci_fixture_path("wide_group.h5"))
    bad = h.open(ci_fixture_path("bad_not_hdf5.bin"))
    assert [h.model.file_kind(i) for i in (zoo, wide, bad)] == [
        Kind.FILE,
        Kind.FILE,
        Kind.FILE_ERROR,
    ]
    assert h.panel.state_page.state() == "content"

    # Badges of painted rows come from job_badges on the I/O thread.
    dtypes = h.flat(zoo, "/dtypes")
    h.view.select_flat(dtypes)
    h.qtbot.waitUntil(
        lambda: h.model.index(dtypes, 1).data(BADGE_ROLE) is not None, timeout=WAIT_MS
    )

    # /wide (old-style, 20,004 links): the first page from the I/O thread, the count from the
    # worker; the summary reads the tree's GroupStats and the count.
    h.model.expand_row(h.flat(wide, "/wide"))
    node = h.model.node_for(wide, "/wide")
    assert node is not None
    h.qtbot.waitUntil(lambda: len(node.names) >= 1_000, timeout=WAIT_MS)
    h.qtbot.waitUntil(lambda: node.total == 20_004, timeout=WAIT_MS)
    stats = h.model.group_stats(wide, "/wide")
    assert stats is not None
    assert stats.total == 20_004
    assert stats.loaded >= 1_000
    h.summary.show_object(wide, "/wide")

    def links_text() -> str | None:
        card = h.summary.card(CARD_GROUP)
        if card is None or card.rows is None:
            return None
        return card.rows.value_text("Links")

    h.qtbot.waitUntil(lambda: links_text() == "20,004 links", timeout=WAIT_MS)

    # Selection in the tree feeds the inspector and the summary (W3-A wires this the same way:
    # currentRefChanged carries one (RowRef | None, reason) tuple).
    def follow(event: tuple[RowRef | None, str]) -> None:
        ref, _reason = event
        if ref is not None and ref.path:
            h.inspector.show_object(ref.file_id, ref.path)
            h.summary.show_object(ref.file_id, ref.path)

    h.view.currentRefChanged.connect(follow)
    h.model.expand_row(h.flat(zoo, "/dtypes"))
    h.qtbot.waitUntil(lambda: h.model.flat_row_of(zoo, "/dtypes/int8") is not None, timeout=WAIT_MS)
    h.view.select_flat(h.flat(zoo, "/dtypes/int8"))
    h.qtbot.waitUntil(
        lambda: (info := h.inspector.info()) is not None and info.path == "/dtypes/int8",
        timeout=WAIT_MS,
    )
    h.qtbot.waitUntil(
        lambda: CARD_DIMENSIONS in [c.card.key for c in h.summary.cards()], timeout=WAIT_MS
    )
    h.view.currentRefChanged.disconnect(follow)

    # Show more: an 800,000-byte fixed-size attribute is read on the I/O thread and holds a
    # decoded_strings lease until the popup closes.
    h.inspect(zoo, "/attrs/on_dataset")
    before = h.budget.used(DECODED_STRINGS)
    h.inspector.attributes_view.showMoreRequested.emit("big_f8")
    popup = h.inspector.popup
    h.qtbot.waitUntil(lambda: popup.value() is not None, timeout=WAIT_MS)
    value = popup.value()
    assert value is not None
    assert len(value.text) > 100_000
    assert not [r for r in h.worker.requests if r.op == WOp.READ_ATTR]
    assert h.budget.used(DECODED_STRINGS) >= before + 4 * len(value.text)
    held = value.lease.nbytes
    assert held >= 4 * len(value.text)
    popup.close()
    # Closing returns the popup's reservation at once. Other holders of decoded_strings keep
    # changing meanwhile (the tree's badge LRU grows as badges of painted rows arrive, the
    # worker's attribute previews replace the attribute list), so the account is compared with
    # the popup's own share, not with the level before it opened (M3 wave 2-0 gate: alone, this
    # file failed 6 of 6 runs on `<= before`: 121,275 B before, about 128,000 B after).
    assert value.lease.released
    h.qtbot.waitUntil(lambda: h.budget.used(DECODED_STRINGS) < before + held // 2, timeout=WAIT_MS)

    # Closing every file empties the tree and releases what the tree held.
    for file_id in (zoo, wide, bad):
        h.browse.close_file(file_id)
    h.qtbot.waitUntil(lambda: h.model.files() == [], timeout=WAIT_MS)
    assert h.panel.state_page.state() == "empty"
    h.inspector.clear()
    h.inspector.release_memory()
    h.summary.clear()
    h.qtbot.waitUntil(lambda: h.budget.used(DECODED_STRINGS) == 0, timeout=WAIT_MS)


@pytest.mark.skipif(not hasattr(os, "symlink"), reason="needs symlinks")
def test_duplicate_open_under_another_path_keeps_one_row(
    h: Harness, ci_fixture_path: Callable[[str], Path], tmp_path: Path
) -> None:
    """BrowseService closes the second id (fileClosed) and reports the first file's FileOpened
    again; the tree keeps one file row and still emits fileReady for it."""
    original = ci_fixture_path("zoo.h5")
    alias = tmp_path / "alias.h5"
    try:
        alias.symlink_to(original)
    except OSError as exc:  # Windows without the symlink privilege
        pytest.skip(f"cannot create a symlink: {exc}")
    first = h.open(original)
    ready: list[int] = []
    h.model.fileReady.connect(ready.append)
    second = h.browse.open_file(str(alias))
    assert second != first
    h.qtbot.waitUntil(lambda: ready == [first], timeout=WAIT_MS)
    h.qtbot.waitUntil(lambda: [fid for fid, _ in h.model.files()] == [first], timeout=WAIT_MS)
    assert h.browse.file_path(second) is None
    assert h.model.file_kind(first) == Kind.FILE


def test_try_again_on_a_failed_open_reuses_the_row(
    h: Harness, ci_fixture_path: Callable[[str], Path]
) -> None:
    """The inspector's and summary's Try Again call refresh_file(file_id); on a failed open the
    real service opens the file again under the same id, as FakeBrowse does."""
    bad = h.open(ci_fixture_path("bad_not_hdf5.bin"))
    assert h.model.file_kind(bad) == Kind.FILE_ERROR
    opening: list[object] = []
    failed: list[object] = []
    h.browse.fileOpening.connect(opening.append)
    h.browse.fileOpenFailed.connect(failed.append)
    h.browse.refresh_file(bad)
    h.qtbot.waitUntil(lambda: len(failed) == 1, timeout=WAIT_MS)
    assert len(opening) == 1
    assert [fid for fid, _ in h.model.files()] == [bad]
    assert h.model.file_kind(bad) == Kind.FILE_ERROR
    assert h.model.rowCount() == 1
