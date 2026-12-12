"""Attributes table and "Show more" popup with FakeBrowse (contract 4.7, 3.6, 8.2): previews,
the popup's full text, the budget refusal and its temporary raise [C10], lease release,
the 10,000-attribute partial note, unreadable rows, display lines and exact copies."""

from __future__ import annotations

import contextlib
import dataclasses
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QGuiApplication, QTextCursor
from PySide6.QtTest import QAbstractItemModelTester
from PySide6.QtWidgets import QPushButton
from pytestqt.exceptions import TimeoutError as QtTimeoutError
from pytestqt.qtbot import QtBot

from tests.fakes.browse import FakeBrowse, SAttr, SDataset, SGroup
from tests.timing import limit
from tinyh5.core.budget import DECODED_STRINGS, MemoryBudget
from tinyh5.core.errors import BudgetExceededError
from tinyh5.core.util import MiB
from tinyh5.services.errorinfo import error_info, plain_error
from tinyh5.services.io_context import attr_text_nbytes
from tinyh5.services.types import AttrList, AttrRow, AttrValue
from tinyh5.ui.errors import raise_label
from tinyh5.ui.inspector.attributes import (
    ATTR_TEXT_MAX,
    DISPLAY_BLOCKS_MAX,
    DISPLAY_LINE_CHARS,
    ROW_ROLE,
    AttributesModel,
    AttrValuePopup,
    display_lines,
)
from tinyh5.ui.inspector.overview import DISPLAY_TEXT_MAX, elide_middle
from tinyh5.ui.inspector.panel import (
    NO_ATTRIBUTES,
    NO_LINK_ATTRIBUTES,
    VALUE_VIEW,
    VIEW,
    InspectorPanel,
    partial_text,
)
from tinyh5.ui.theme.fonts import fallback_data_font
from tinyh5.ui.theme.tokens import LIGHT

pytestmark = [
    pytest.mark.gui,
    # Offscreen, showing a Qt.Popup warns that keyboard grabs and raise() are not supported:
    # platform noise like the ini's "propagateSizeHints" entry.
    pytest.mark.qt_log_ignore(
        "This plugin does not support grabbing the keyboard",
        "This plugin does not support raise",
    ),
]

WAIT_MS = 10_000


@dataclass
class Env:
    fake: FakeBrowse
    panel: InspectorPanel
    budget: MemoryBudget
    qtbot: QtBot

    def open(self, path: str | Path) -> int:
        file_id = self.fake.open_file(str(path))
        self.qtbot.waitUntil(lambda: self.fake.file_info(file_id) is not None, timeout=WAIT_MS)
        return file_id

    def show(self, file_id: int, path: str) -> None:
        panel = self.panel
        panel.show_object(file_id, path)

        def done() -> bool:
            info = panel.info()
            return info is not None and info.path == path and not panel._attrs.active

        self.qtbot.waitUntil(done, timeout=WAIT_MS)

    def show_more(self, name: str) -> AttrValuePopup:
        self.panel.attributes_view.showMoreRequested.emit(name)
        popup = self.panel.popup
        self.qtbot.waitUntil(
            lambda: popup.isVisible() and (popup.value() is not None or popup.error() is not None),
            timeout=WAIT_MS,
        )
        return popup


def make_env(qtbot: QtBot, icons_theme, budget: MemoryBudget, *, width: int = 480) -> Iterator[Env]:
    fake = FakeBrowse(budget)
    panel = InspectorPanel(fake, icons_theme.theme, fallback_data_font(), budget)
    qtbot.addWidget(panel)
    panel.resize(width, 900)
    panel.show()
    try:
        yield Env(fake, panel, budget, qtbot)
    finally:
        panel.release_memory()
        fake.close()


@pytest.fixture
def env(qtbot: QtBot, icons_theme, request: pytest.FixtureRequest) -> Iterator[Env]:
    """``@pytest.mark.parametrize("env", [total], indirect=True)`` picks the budget total."""
    total = getattr(request, "param", 256 * MiB)
    yield from make_env(qtbot, icons_theme, MemoryBudget(total))


@pytest.fixture
def zoo(ci_fixture_path) -> Path:
    return ci_fixture_path("zoo.h5")


@pytest.fixture(scope="session")
def many_attrs(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A group with 12,345 attributes (core lists the first 10,000)."""
    path = tmp_path_factory.mktemp("attrs") / "many_attrs.h5"
    with h5py.File(path, "w", libver="latest") as f:
        group = f.create_group("g")
        for i in range(12_345):
            group.attrs[f"a{i:05d}"] = i
    return path


def _synthetic(fake: FakeBrowse) -> str:
    path = "/virtual/attrs.h5"
    fake.add_synthetic(
        path,
        SGroup(
            {
                "d": SDataset(
                    "float32",
                    (4,),
                    attrs={
                        "units": "m/s",
                        "scale": 2.5,
                        "broken": SAttr(None, error="cannot convert this attribute's type"),
                        "huge": SAttr(np.arange(500_000, dtype=np.float64), truncated=True),
                        "names": SAttr(
                            np.array(["a", "b"], dtype=object), truncated=True, vlen=True
                        ),
                    },
                ),
                "plain": SDataset("int8", (1,)),
            }
        ),
    )
    return path


# ------------------------------------------------------------------ table
def test_previews_and_accessible_roles(env: Env, zoo: Path) -> None:
    file_id = env.open(zoo)
    env.show(file_id, "/attrs/on_dataset")
    model = env.panel.attributes_model
    assert model.rowCount() == 27
    assert [model.headerData(c, Qt.Orientation.Horizontal) for c in range(3)] == [
        "Name",
        "Type",
        "Value",
    ]
    row = model.find("int32")
    assert row is not None
    attr = model.row(row)
    assert model.data(model.index(row, 0)) == "int32"
    assert model.data(model.index(row, 1)) == attr.dtype
    assert model.data(model.index(row, 2)) == attr.preview
    assert model.data(model.index(row, 0), Qt.ItemDataRole.AccessibleTextRole) == (
        f"int32, {attr.dtype}"
    )
    assert model.data(model.index(row, 2), ROW_ROLE) is attr
    unicode_row = model.find("ünïcödé 名前 🚀")
    assert unicode_row is not None
    big = model.row(model.find("big_f8") or 0)
    assert big.truncated
    big_index = model.index(model.find("big_f8") or 0, 2)
    assert "Show more" in str(model.data(big_index, Qt.ItemDataRole.AccessibleDescriptionRole))
    view = env.panel.attributes_view
    assert view.accessibleName() == "Attributes"
    assert view.alternatingRowColors()


def test_unread_vlen_values_show_only_show_more() -> None:
    """A variable-length row the I/O thread did not read: its ``storage_bytes`` counts 16-byte
    heap ids, not the value, so no size is shown ("16 B value" for a 60 MiB string)."""
    model = AttributesModel()
    rows = (
        AttrRow("text", "str", "scalar", "", 16, True, None, True),
        AttrRow("big", "float64", "100000", "", 800_000, True, None, False),
        AttrRow("clipped", "str", "scalar", "x" * 200 + "…", 16, True, None, True),
    )
    model.set_list(AttrList(1, VIEW, 1, "/", rows, 3, 1000))
    desc = Qt.ItemDataRole.AccessibleDescriptionRole
    assert model.data(model.index(0, 2)) == ""
    assert (
        model.data(model.index(0, 2), desc) == "variable-length value. Press Return for Show more."
    )
    assert model.data(model.index(1, 2)) == "781 KB value"
    assert model.data(model.index(1, 2), desc) == "781 KB value. Press Return for Show more."
    assert model.data(model.index(2, 2)) == rows[2].preview


def test_worker_previews_fill_the_shown_rows_in_place(env: Env, zoo: Path) -> None:
    """The listing shows at once with the vlen rows unread; the worker's previews update the
    same rows (same token) without resetting the table, so the current row is kept."""
    env.fake.op_delays["attr_previews"] = 150
    file_id = env.open(zoo)
    env.show(file_id, "/attrs/on_dataset")
    model = env.panel.attributes_model
    vlen = model.find("vlen_utf8")
    assert vlen is not None
    assert model.row(vlen).preview == ""
    assert model.row(vlen).truncated
    shown = model.attr_list()
    assert shown is not None
    used = env.budget.used(DECODED_STRINGS)
    view = env.panel.attributes_view
    view.setCurrentIndex(model.index(vlen, 0))
    resets: list[int] = []
    model.modelReset.connect(lambda: resets.append(1))
    env.qtbot.waitUntil(lambda: "héllo wörld" in model.row(vlen).preview, timeout=WAIT_MS)
    updated = model.attr_list()
    assert updated is not None
    assert updated.token == shown.token
    assert resets == []
    assert view.currentIndex().row() == vlen
    assert not model.row(vlen).truncated
    held = env.budget.used(DECODED_STRINGS)
    assert held - used == updated.nbytes - shown.nbytes  # the old lease went back


def test_previews_of_another_listing_are_ignored(env: Env, zoo: Path) -> None:
    file_id = env.open(zoo)
    env.show(file_id, "/attrs/on_dataset")
    model = env.panel.attributes_model
    shown = model.attr_list()
    assert shown is not None
    rows = tuple(dataclasses.replace(r, preview="stale") for r in shown.rows)
    for other in (
        dataclasses.replace(shown, token=shown.token + 1000, rows=rows),
        dataclasses.replace(shown, view=VALUE_VIEW, rows=rows),
        dataclasses.replace(shown, path="/attrs/on_group", rows=rows),
    ):
        env.fake.attrPreviewsReady.emit(other)
        assert all(r.preview != "stale" for r in (model.row(i) for i in range(model.rowCount())))


def test_huge_names_are_shown_shortened(env: Env) -> None:
    """A name can be of any length; Qt lays a cell's or a label's whole text out at each paint
    (a 100,000-character name cost 650 ms per selection in the summary header, review). The
    table and the popup title show it shortened in the middle; accessibility keeps it whole."""
    name = "n" + "a" * 100_000
    env.fake.add_synthetic(
        "/virtual/huge_name.h5",
        SGroup({"d": SDataset("int8", (1,), attrs={name: SAttr("x" * 300, truncated=True)})}),
    )
    env.show(env.open("/virtual/huge_name.h5"), "/d")
    model = env.panel.attributes_model
    shown = model.data(model.index(0, 0))
    assert shown == elide_middle(name)
    assert len(shown) <= DISPLAY_TEXT_MAX
    accessible = model.data(model.index(0, 0), Qt.ItemDataRole.AccessibleTextRole)
    assert str(accessible).startswith(name)
    popup = env.show_more(name)
    assert popup.title() == elide_middle(name)
    popup.close()


def test_model_passes_the_item_model_tester(qtbot: QtBot) -> None:
    model = AttributesModel()
    tester = QAbstractItemModelTester(model, QAbstractItemModelTester.FailureReportingMode.Fatal)
    rows = tuple(
        AttrRow(f"a{i}", "int32", "scalar", str(i), 4, False, None, False) for i in range(50)
    )
    model.set_list(AttrList(1, VIEW, 1, "/", rows, 50, 1000))
    assert model.rowCount() == 50
    model.set_list(None)
    assert model.rowCount() == 0
    del tester


def test_show_more_link_is_painted_underlined_in_accent(env: Env, zoo: Path) -> None:
    file_id = env.open(zoo)
    env.show(file_id, "/attrs/on_dataset")
    view = env.panel.attributes_view
    row = env.panel.attributes_model.find("big_f8")
    assert row is not None
    view.scrollTo(env.panel.attributes_model.index(row, 2))
    rect = view.link_rect(row)
    assert rect is not None
    image = view.viewport().grab().toImage()
    accent = QColor(LIGHT.accent_fg)
    hits = 0
    for y in range(rect.top(), rect.bottom() + 1):
        for x in range(rect.left(), rect.right() + 1):
            c = image.pixelColor(x, y)
            if abs(c.red() - accent.red()) + abs(c.green() - accent.green()) < 40 and (
                abs(c.blue() - accent.blue()) < 40
            ):
                hits += 1
    assert hits >= 20


#: The Inspector's width in the default window layout (280 | 598 | 320 px).
DEFAULT_WIDTH = 320


@pytest.fixture
def narrow(qtbot: QtBot, icons_theme) -> Iterator[Env]:
    """The panel at its width in the default window layout."""
    yield from make_env(qtbot, icons_theme, MemoryBudget(256 * MiB), width=DEFAULT_WIDTH)


def test_values_get_room_at_the_default_width(narrow: Env, zoo: Path) -> None:
    """Name and Type took 120 px each of a 250 px table, leaving 10 px for the values and their
    "Show more" links (review). Name and Type are sized to their text with caps; Value takes
    the rest."""
    env = narrow
    file_id = env.open(zoo)
    env.show(file_id, "/attrs/on_dataset")
    view = env.panel.attributes_view
    header = view.horizontalHeader()
    row = env.panel.attributes_model.find("big_f8")
    assert row is not None

    def cramped() -> list[str]:
        width = view.viewport().width()
        value = width - header.sectionSize(0) - header.sectionSize(1)
        problems = []
        if value < 0.4 * width:
            problems.append(f"Value has {value} of {width} px")
        if view.horizontalScrollBar().maximum() > 0:
            problems.append("the table scrolls sideways")
        link = view.link_rect(row)
        if link is None or not view.viewport().rect().contains(link):
            problems.append(f"Show more at {link}")
        return problems

    with contextlib.suppress(QtTimeoutError):
        env.qtbot.waitUntil(lambda: not cramped(), timeout=2_000)
    assert not cramped()
    assert min(header.sectionSize(0), header.sectionSize(1)) >= header.minimumSectionSize()
    header.resizeSection(0, 150)  # a width the user chose is kept for the next object
    env.show(file_id, "/attrs/on_group")
    assert header.sectionSize(0) == 150


# ------------------------------------------------------------------ show more
def test_show_more_opens_the_popup_with_the_full_text(env: Env, zoo: Path) -> None:
    file_id = env.open(zoo)
    env.show(file_id, "/attrs/on_dataset")
    view = env.panel.attributes_view
    model = env.panel.attributes_model
    row = model.find("big_f8")
    assert row is not None
    view.setFocus()
    view.setCurrentIndex(model.index(row, 0))
    env.qtbot.keyClick(view, Qt.Key.Key_Return)  # Return on a truncated row = Show more
    popup = env.panel.popup
    env.qtbot.waitUntil(lambda: popup.value() is not None, timeout=WAIT_MS)
    call = env.fake.calls("read_attr")[-1]
    assert call.args["view"] == VALUE_VIEW
    assert call.args["vlen"] is False
    assert call.args["storage_bytes"] == 800_000
    value = popup.value()
    assert value is not None
    assert popup.title() == "big_f8"
    assert popup.text() == value.text
    assert len(value.text) > 100_000
    assert not popup.note()  # not clipped
    assert popup.editor.blockCount() > 1  # long line split into display lines
    for block in popup.editor.toPlainText().split("\n"):
        assert len(block) <= DISPLAY_LINE_CHARS
    popup.copy_button.click()
    assert QGuiApplication.clipboard().text() == value.text  # exact value, no display breaks
    popup.close()


def test_clicking_the_link_and_clipped_values(env: Env) -> None:
    file_id = env.open(_synthetic(env.fake))
    env.show(file_id, "/d")
    view = env.panel.attributes_view
    row = env.panel.attributes_model.find("huge")
    assert row is not None
    rect = view.link_rect(row)
    assert rect is not None
    env.qtbot.mouseClick(view.viewport(), Qt.MouseButton.LeftButton, pos=rect.center())
    popup = env.panel.popup
    env.qtbot.waitUntil(lambda: popup.value() is not None, timeout=WAIT_MS)
    value = popup.value()
    assert value is not None
    assert value.clipped
    assert popup.note() == f"Value clipped at {ATTR_TEXT_MAX:,} characters."
    assert popup.note() == "Value clipped at 1,000,000 characters."
    popup.close()


def test_vlen_values_are_read_with_the_vlen_flag(env: Env) -> None:
    file_id = env.open(_synthetic(env.fake))
    env.show(file_id, "/d")
    popup = env.show_more("names")
    call = env.fake.calls("read_attr")[-1]
    assert call.args["vlen"] is True
    assert call.args["name"] == "names"
    assert popup.value() is not None
    popup.close()


def test_lease_released_when_the_popup_closes(env: Env, zoo: Path) -> None:
    file_id = env.open(zoo)
    previews: list[object] = []
    env.fake.attrPreviewsReady.connect(previews.append)
    env.show(file_id, "/attrs/on_dataset")
    listing = env.panel.attributes_model.attr_list()
    assert listing is not None
    if any(r.vlen and r.truncated and r.error is None for r in listing.rows):
        # the worker's previews of the variable-length rows replace the listing's lease (a few
        # hundred bytes more) on a timer: read the account after them (wave-4 gate: the suite
        # once took ``before`` first and saw 300 B extra)
        env.qtbot.waitUntil(lambda: bool(previews), timeout=WAIT_MS)
    before = env.budget.used(DECODED_STRINGS)
    popup = env.show_more("big_f8")
    value = popup.value()
    assert value is not None
    assert value.lease.nbytes == attr_text_nbytes(value.text)
    assert env.budget.used(DECODED_STRINGS) == before + value.lease.nbytes
    env.qtbot.keyClick(popup.editor, Qt.Key.Key_Escape)  # Escape closes
    env.qtbot.waitUntil(lambda: not popup.isVisible(), timeout=WAIT_MS)
    assert value.lease.released
    assert env.budget.used(DECODED_STRINGS) == before
    assert popup.text() == ""


def test_a_new_value_replaces_and_releases_the_old_one(env: Env, zoo: Path) -> None:
    file_id = env.open(zoo)
    env.show(file_id, "/attrs/on_dataset")
    first = env.show_more("big_f8").value()
    assert first is not None
    env.panel.attributes_view.showMoreRequested.emit("big_f8")
    env.qtbot.waitUntil(lambda: env.panel.popup.value() not in (None, first), timeout=WAIT_MS)
    assert first.lease.released
    env.panel.popup.close()


def test_late_values_are_released(env: Env, zoo: Path) -> None:
    file_id = env.open(zoo)
    env.show(file_id, "/attrs/on_dataset")
    lease = env.budget.reserve(DECODED_STRINGS, 1000)
    late = AttrValue(999, VALUE_VIEW, file_id, "/attrs/on_dataset", "x", "x", False, 1000, lease)
    env.fake.attrValueReady.emit(late)  # nobody asked for it
    assert lease.released
    env.fake.op_delays["read_attr"] = 200
    env.panel.attributes_view.showMoreRequested.emit("big_f8")
    env.panel.popup.close()  # closed before the value arrives: the request is dropped
    env.qtbot.wait(300)
    assert env.fake.pending == 0
    assert env.panel.popup.value() is None


@pytest.mark.parametrize("env", [3 * MiB], indirect=True)
def test_budget_refusal_offers_a_temporary_raise_that_succeeds(env: Env, zoo: Path) -> None:
    """[C10]: a refusal in the popup offers "Read with a temporary … raise"; the re-issued
    read with ``allow_temporary_budget`` succeeds. No presented text mentions Settings."""
    file_id = env.open(zoo)
    env.show(file_id, "/attrs/on_dataset")
    popup = env.show_more("big_f8")
    error = popup.error()
    assert error is not None
    assert error.kind == "BudgetExceededError"
    state = popup.state.error_state
    assert popup.state.state() == "error"
    buttons = state.action_buttons()
    raise_button = next(b for b in buttons if b.objectName() == "action:raise_budget")
    assert raise_button.text().startswith("Read with a temporary ")
    assert raise_button.text().endswith(" raise")
    texts = [state.title(), state.message(), state.hint(), state.details_widget().toPlainText()]
    texts += [b.text() for b in popup.findChildren(QPushButton)]
    assert not any("Settings" in t for t in texts)
    assert state.hint().endswith("or read it once with a temporary budget raise.")
    raise_button.click()
    env.qtbot.waitUntil(lambda: env.panel.popup.value() is not None, timeout=WAIT_MS)
    call = env.fake.calls("read_attr")[-1]
    assert call.args["allow_temporary_budget"] > 0
    assert call.args["allow_temporary_budget"] % MiB == 0
    value = popup.value()
    assert value is not None
    assert len(value.text) > 100_000
    popup.close()
    assert value.lease.released


def test_a_second_raise_adds_to_the_first(env: Env) -> None:
    """Core counts the allowance a read was sent with as free memory, so a variable-length
    value (checked against its estimate, then against its decoded size) is refused a second
    time with only the gap above that allowance: sending that gap alone replaced the first
    allowance, and the offers alternated 4 MB <-> 7 MB with every read refused (review)."""
    file_id = env.open(_synthetic(env.fake))
    env.show(file_id, "/d")
    estimate, decoded = 4_100_000, 10_566_670  # with nothing free
    env.fake.fail("read_attr", error=BudgetExceededError(estimate, 0, account=DECODED_STRINGS))
    popup = env.show_more("names")
    state = popup.state.error_state

    def raise_button() -> QPushButton:
        return next(b for b in state.action_buttons() if b.objectName() == "action:raise_budget")

    assert raise_button().text() == raise_label(4 * MiB)
    first = 4 * MiB
    refused = BudgetExceededError(decoded, first, account=DECODED_STRINGS)  # 0 free + allowance
    env.fake.fail("read_attr", error=refused)
    raise_button().click()
    env.qtbot.waitUntil(lambda: len(env.fake.calls("read_attr")) == 2, timeout=WAIT_MS)
    assert env.fake.calls("read_attr")[-1].args["allow_temporary_budget"] == first
    env.qtbot.waitUntil(lambda: popup.error() is not None, timeout=WAIT_MS)
    total = first + 7 * MiB  # the first allowance plus the gap above it, in whole MiB
    assert total >= decoded
    assert raise_button().text() == raise_label(total)
    raise_button().click()
    env.qtbot.waitUntil(lambda: popup.value() is not None, timeout=WAIT_MS)
    assert env.fake.calls("read_attr")[-1].args["allow_temporary_budget"] == total
    popup.close()
    plain = error_info(BudgetExceededError(decoded, 0, account=DECODED_STRINGS))
    assert plain.get("required_raise") is None  # what core sends: no raise of its own


def test_worker_unavailable_value_offers_restart(env: Env) -> None:
    file_id = env.open(_synthetic(env.fake))
    env.show(file_id, "/d")
    error = plain_error(
        "WorkerUnavailable",
        "Background work stopped: very large groups cannot be counted, searched or listed "
        "past their first links.",
        hint="Restart it, or reopen the file.",
    )
    env.fake.fail("read_attr", path="/d", error=error)
    popup = env.show_more("names")
    buttons = popup.state.error_state.action_buttons()
    assert [b.text() for b in buttons] == ["Restart Background Worker"]
    buttons[0].click()
    assert env.fake.calls("restart_worker")
    popup.close()


# ------------------------------------------------------------------ states
def test_partial_listing_note(env: Env, many_attrs: Path) -> None:
    file_id = env.open(many_attrs)
    env.show(file_id, "/g")
    panel = env.panel
    assert panel.attributes_model.rowCount() == 10_000
    assert panel.attributes_page.state() == "content"
    assert panel.attributes_note.isVisibleTo(panel)
    assert panel.attributes_note.text() == partial_text(10_000, 12_345)
    assert panel.attributes_note.text() == "Showing the first 10,000 of 12,345 attributes."
    assert env.budget.used(DECODED_STRINGS) > 0


def test_no_attributes_state(env: Env, zoo: Path) -> None:
    file_id = env.open(zoo)
    env.show(file_id, "/groups/empty")
    assert env.panel.attributes_page.state() == "empty"
    assert env.panel.attributes_page.empty_state.title() == NO_ATTRIBUTES == "No attributes"
    env.show(file_id, "/links/soft_broken")
    assert env.panel.attributes_page.state() == "empty"
    assert env.panel.attributes_page.empty_state.title() == NO_LINK_ATTRIBUTES


@pytest.mark.parametrize("env", [8 * MiB], indirect=True)
def test_attribute_list_refusal_is_a_designed_error(env: Env, zoo: Path) -> None:
    budget = env.budget
    file_id = env.open(zoo)
    hog = budget.reserve(DECODED_STRINGS, budget.available(DECODED_STRINGS))
    env.panel.show_object(file_id, "/attrs/on_dataset")
    page = env.panel.attributes_page
    env.qtbot.waitUntil(lambda: page.state() == "error", timeout=WAIT_MS)
    state = page.error_state
    assert state.title() == "Not enough memory budget"
    assert "Settings" not in state.hint()
    assert DECODED_STRINGS not in budget.snapshot().over_limit
    hog.release()
    state.action_buttons()[0].click()  # Retry
    env.qtbot.waitUntil(lambda: page.state() == "content", timeout=WAIT_MS)


def test_attribute_error_row_details_and_copy(env: Env) -> None:
    file_id = env.open(_synthetic(env.fake))
    env.show(file_id, "/d")
    view = env.panel.attributes_view
    model = env.panel.attributes_model
    row = model.find("broken")
    assert row is not None
    assert model.data(model.index(row, 2)) == "cannot convert this attribute's type"
    view.setFocus()
    view.setCurrentIndex(model.index(row, 1))
    env.qtbot.keyClick(view, Qt.Key.Key_Enter)  # Enter on an error row = Details
    popup = env.panel.popup
    env.qtbot.waitUntil(popup.isVisible, timeout=WAIT_MS)
    assert popup.state.state() == "error"
    state = popup.state.error_state
    assert state.title() == "Cannot read this attribute"
    assert popup.title() == "broken"
    expected = plain_error(
        "UnreadableAttribute",
        "cannot convert this attribute's type",
        detail="cannot convert this attribute's type",
    )
    state.details_button().click()
    assert state.details_visible()
    state.copy_button().click()
    assert QGuiApplication.clipboard().text() == expected.full_text()
    popup.close()


def test_error_row_is_painted_in_the_error_colour(env: Env) -> None:
    file_id = env.open(_synthetic(env.fake))
    env.show(file_id, "/d")
    view = env.panel.attributes_view
    model = env.panel.attributes_model
    row = model.find("broken")
    assert row is not None
    view.clearSelection()
    rect = view.visualRect(model.index(row, 2))
    image = view.viewport().grab().toImage()
    error = QColor(LIGHT.error)
    hits = sum(
        1
        for y in range(rect.top(), rect.bottom() + 1)
        for x in range(rect.left(), rect.right() + 1)
        if abs(image.pixelColor(x, y).red() - error.red()) < 30
        and abs(image.pixelColor(x, y).green() - error.green()) < 30
        and abs(image.pixelColor(x, y).blue() - error.blue()) < 30
    )
    assert hits >= 20  # icon and message, never colour alone: the "Details" link is there too
    assert view.link_rect(row) is not None


# ------------------------------------------------------------------ display lines
def test_display_lines_split_long_lines_only() -> None:
    assert display_lines("short") == ("short", [])
    text = ", ".join(str(i) for i in range(1000))
    shown, breaks = display_lines(text)
    assert shown.replace("\n", "") == text
    assert all(len(line) <= DISPLAY_LINE_CHARS for line in shown.split("\n"))
    assert len(breaks) == shown.count("\n")
    original_lines = "a\n" + "x" * 450 + "\nb"
    shown, breaks = display_lines(original_lines)
    assert shown.count("\n") == 2 + len(breaks)
    assert shown.split("\n")[0] == "a"


def test_display_break_positions_count_utf16_units() -> None:
    text = "🚀" * 300  # non-BMP: two UTF-16 units each
    shown, breaks = display_lines(text)
    first = shown.split("\n")[0]
    assert breaks[0] == 2 * len(first)


def test_copying_a_selection_drops_only_display_breaks(qtbot: QtBot, icons_theme) -> None:
    popup = AttrValuePopup(icons_theme.theme, fallback_data_font())
    qtbot.addWidget(popup)
    text = "head\n" + "🚀, " * 120 + "tail\nlast"
    popup.set_text("value", text)
    assert popup.editor.blockCount() > text.count("\n") + 1
    cursor = popup.editor.textCursor()
    cursor.movePosition(QTextCursor.MoveOperation.Start)
    cursor.movePosition(QTextCursor.MoveOperation.End, QTextCursor.MoveMode.KeepAnchor)
    popup.editor.setTextCursor(cursor)
    popup.copy_selection()
    assert QGuiApplication.clipboard().text() == text
    cursor.setPosition(2)
    cursor.setPosition(cursor.document().characterCount() - 3, QTextCursor.MoveMode.KeepAnchor)
    popup.editor.setTextCursor(cursor)
    qtbot.keyClick(popup.editor, Qt.Key.Key_C, Qt.KeyboardModifier.ControlModifier)
    assert QGuiApplication.clipboard().text() == text[2:-2]


def test_many_short_lines_are_shown_capped_and_copied_whole(qtbot: QtBot, icons_theme) -> None:
    """``QPlainTextEdit`` lays every block out at once: a 1,000,000-character value of 500,000
    short lines froze the window 1.5-1.6 s (review). The view shows the first
    ``DISPLAY_BLOCKS_MAX`` lines and says so; Copy value copies everything."""
    popup = AttrValuePopup(icons_theme.theme, fallback_data_font())
    qtbot.addWidget(popup)
    popup.show()
    text = "a\n" * 500_000
    t0 = time.perf_counter()
    popup.set_text("t", text)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms <= limit(50, 250)
    assert DISPLAY_BLOCKS_MAX == 10_000
    assert popup.editor.blockCount() <= DISPLAY_BLOCKS_MAX + 1
    assert popup.note() == "Showing the first 10,000 lines. Copy value copies all of it."
    assert popup.text() == text
    popup.copy_value()
    assert QGuiApplication.clipboard().text() == text
    cursor = popup.editor.textCursor()  # a selection of the shown part copies exactly
    cursor.movePosition(QTextCursor.MoveOperation.Start)
    cursor.movePosition(QTextCursor.MoveOperation.Down, QTextCursor.MoveMode.KeepAnchor, 3)
    popup.editor.setTextCursor(cursor)
    popup.copy_selection()
    assert QGuiApplication.clipboard().text() == "a\na\na\n"
    popup.set_text("t", "a\n" * 100)  # short: no note
    assert popup.note() == ""
    assert popup.editor.blockCount() == 101


def test_popup_without_selection_copies_the_whole_value(qtbot: QtBot, icons_theme) -> None:
    popup = AttrValuePopup(icons_theme.theme, fallback_data_font())
    qtbot.addWidget(popup)
    popup.set_text("t", "x" * 500)
    qtbot.keyClick(popup.editor, Qt.Key.Key_C, Qt.KeyboardModifier.ControlModifier)
    assert QGuiApplication.clipboard().text() == "x" * 500


def test_reselecting_a_cached_broken_link_settles_on_the_empty_state(env: Env, zoo: Path):
    file_id = env.open(zoo)
    env.show(file_id, "/links/soft_broken")
    env.show(file_id, "/dtypes/int8")
    env.panel.show_object(file_id, "/links/soft_broken")  # answered from the NodeInfo cache
    page = env.panel.attributes_page
    assert page.state() == "empty"
    assert not page.loading_pending()
    assert page.empty_state.title() == NO_LINK_ATTRIBUTES
