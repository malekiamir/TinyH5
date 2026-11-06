"""The full-value popup shared by the Inspector and the data grid (M3 contract 4.5.3, 8.2):
``ValuePopup.set_value(v, title=...)`` keeps every M2 ``AttrValuePopup`` behaviour (the M2
tests of ``test_attributes.py`` run unchanged against the subclass) and the grid's names, its
``"data"`` error context and the raise bands; the popup owns and releases the value's lease."""

from __future__ import annotations

from collections.abc import Callable, Iterator

import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QGuiApplication, QTextCursor
from PySide6.QtWidgets import QPushButton, QWidget
from pytestqt.qtbot import QtBot

from tests.ui.conftest import IconsTheme
from tinyh5.core.budget import DECODED_STRINGS, MemoryBudget
from tinyh5.core.errors import ChunkTooLargeError
from tinyh5.core.util import GiB, MiB
from tinyh5.services.errorinfo import ErrorInfo, error_info
from tinyh5.services.grid_types import CellValue
from tinyh5.services.io_context import attr_text_nbytes
from tinyh5.services.types import AttrValue
from tinyh5.ui import errors as errors_module
from tinyh5.ui.errors import RAISE_BUDGET
from tinyh5.ui.inspector.attributes import AttrValuePopup
from tinyh5.ui.widgets.valuepopup import (
    ATTR_TEXT_MAX,
    DISPLAY_BLOCKS_MAX,
    DISPLAY_LINE_CHARS,
    ValuePopup,
    display_lines,
)

pytestmark = [
    pytest.mark.gui,
    # Offscreen, showing a Qt.Popup warns that keyboard grabs and raise() are not supported.
    pytest.mark.qt_log_ignore(
        "This plugin does not support grabbing the keyboard",
        "This plugin does not support raise",
    ),
]

VIEW = ("grid", 0)


@pytest.fixture
def budget() -> MemoryBudget:
    return MemoryBudget(256 * MiB)


@pytest.fixture
def anchor(qtbot: QtBot) -> Iterator[QWidget]:
    widget = QWidget()
    qtbot.addWidget(widget)
    widget.resize(600, 300)
    widget.show()
    qtbot.waitExposed(widget)
    yield widget
    widget.close()


@pytest.fixture
def make_popup(
    qtbot: QtBot, icons_theme: IconsTheme, anchor: QWidget
) -> Iterator[Callable[..., ValuePopup]]:
    from tinyh5.ui.theme.fonts import fallback_data_font

    made: list[ValuePopup] = []

    def make(**names: str) -> ValuePopup:
        popup = ValuePopup(icons_theme.theme, fallback_data_font(), anchor, **names)
        made.append(popup)
        return popup

    yield make
    for popup in made:
        popup.close()


def _cell(budget: MemoryBudget, text: str, *, clipped: bool = False) -> CellValue:
    nbytes = attr_text_nbytes(text)
    lease = budget.reserve(DECODED_STRINGS, nbytes)
    return CellValue(
        VIEW, 1, 1, "/dtypes/long_text", "row 0 · long_text", text, clipped, nbytes, lease
    )


def _released(value: CellValue) -> bool:
    """Whether ``value``'s lease went back to the budget (read afresh at each call)."""
    return value.lease is None or value.lease.released


def _chunk_error() -> ErrorInfo:
    exc = ChunkTooLargeError(2 * GiB, 512 * MiB)
    exc.required_raise = 3_761_839_493
    try:
        raise exc
    except ChunkTooLargeError as caught:
        return error_info(caught)


def test_the_grids_names_and_the_defaults(make_popup: Callable[..., ValuePopup]) -> None:
    grid = make_popup(object_name="cellValuePopup", accessible_name="Cell value")
    assert grid.objectName() == "cellValuePopup"
    assert grid.accessibleName() == "Cell value"
    assert grid.windowFlags() & Qt.WindowType.Popup
    plain = make_popup()
    assert (plain.objectName(), plain.accessibleName()) == ("valuePopup", "Value")
    assert plain.editor.accessibleName() == "Value"
    assert plain.editor.isReadOnly()


def test_the_inspectors_popup_is_a_thin_subclass(
    icons_theme: IconsTheme, anchor: QWidget, budget: MemoryBudget
) -> None:
    from tinyh5.ui.theme.fonts import fallback_data_font

    popup = AttrValuePopup(icons_theme.theme, fallback_data_font(), anchor)
    try:
        assert isinstance(popup, ValuePopup)
        assert popup.objectName() == "attrValuePopup"
        assert popup.accessibleName() == "Attribute value"
        lease = budget.reserve(DECODED_STRINGS, 100)
        value = AttrValue(1, ("attr-value", 0), 1, "/d", "units\x01", "m/s", False, 100, lease)
        popup.set_value(value)  # M2's one-argument call: titled with the escaped name
        assert popup.title() == "units\\x01"
        assert popup.value() is value
        assert popup.text() == "m/s"
        popup.close()
        assert lease.released
    finally:
        popup.deleteLater()


def test_set_value_shows_the_text_and_owns_the_lease(
    qtbot: QtBot, make_popup: Callable[..., ValuePopup], anchor: QWidget, budget: MemoryBudget
) -> None:
    popup = make_popup(object_name="cellValuePopup", accessible_name="Cell value")
    text = ", ".join(f"{i * 0.37:.2f}" for i in range(2_000))  # one long line
    value = _cell(budget, text)
    held = budget.used(DECODED_STRINGS)
    assert held == value.nbytes
    popup.set_value(value, title="row 0 · long_text")
    popup.show_near(anchor)
    qtbot.waitUntil(popup.isVisible, timeout=10_000)
    assert popup.title() == "row 0 · long_text"
    assert popup.value() is value
    assert popup.text() == text
    assert popup.note() == ""
    assert popup.state.state() == "content"
    assert popup.copy_button.isEnabled()
    assert popup.editor.blockCount() > 1  # the long line is split into display lines
    assert all(len(b) <= DISPLAY_LINE_CHARS for b in popup.editor.toPlainText().split("\n"))
    popup.copy_button.click()
    assert QGuiApplication.clipboard().text() == text  # exact: no display breaks
    closed: list[int] = []
    popup.closed.connect(lambda: closed.append(1))
    qtbot.keyClick(popup.editor, Qt.Key.Key_Escape)
    qtbot.waitUntil(lambda: not popup.isVisible(), timeout=10_000)
    assert closed == [1]
    assert value.lease is not None
    assert value.lease.released
    assert budget.used(DECODED_STRINGS) == 0
    assert popup.text() == ""


def test_a_selection_copies_exactly_and_ctrl_c_copies_everything(
    qtbot: QtBot, make_popup: Callable[..., ValuePopup], anchor: QWidget, budget: MemoryBudget
) -> None:
    popup = make_popup()
    text = "x" * 450 + "\nsecond line"
    popup.set_value(_cell(budget, text), title="t")
    popup.show_near(anchor)
    qtbot.waitUntil(popup.isVisible, timeout=10_000)
    cursor = popup.editor.textCursor()
    cursor.movePosition(QTextCursor.MoveOperation.Start)
    cursor.movePosition(QTextCursor.MoveOperation.End, QTextCursor.MoveMode.KeepAnchor)
    popup.editor.setTextCursor(cursor)
    popup.copy_selection()
    assert QGuiApplication.clipboard().text() == text  # inserted breaks removed
    cursor.clearSelection()
    popup.editor.setTextCursor(cursor)
    QGuiApplication.clipboard().setText("other")
    qtbot.keyClick(popup.editor, Qt.Key.Key_C, Qt.KeyboardModifier.ControlModifier)
    assert QGuiApplication.clipboard().text() == text
    shown, breaks = display_lines(text)
    assert shown.replace("\n", "") == text.replace("\n", "")
    assert len(breaks) == 2


def test_a_clipped_value_and_many_lines_say_so(
    make_popup: Callable[..., ValuePopup], budget: MemoryBudget
) -> None:
    popup = make_popup()
    popup.set_value(_cell(budget, "v" * 1_000, clipped=True), title="t")
    assert popup.note() == f"Value clipped at {ATTR_TEXT_MAX:,} characters."
    text = "\n".join("0.37" for _ in range(DISPLAY_BLOCKS_MAX + 50))
    popup.set_value(_cell(budget, text), title="t")
    assert popup.note() == "Showing the first 10,000 lines. Copy value copies all of it."
    assert popup.editor.blockCount() <= DISPLAY_BLOCKS_MAX + 1
    assert popup.text() == text


def test_a_new_value_replaces_and_releases_the_old(
    make_popup: Callable[..., ValuePopup], budget: MemoryBudget
) -> None:
    popup = make_popup()
    first = _cell(budget, "first")
    second = _cell(budget, "second")
    popup.set_value(first, title="a")
    popup.set_value(first, title="a")  # the same value again keeps its lease
    assert not _released(first)
    popup.set_value(second, title="b")
    assert _released(first)
    assert popup.value() is second
    popup.set_text("Tooltip of row 3", "RED = 0")  # a text with no lease
    assert _released(second)
    assert popup.value() is None
    assert popup.text() == "RED = 0"
    assert popup.title() == "Tooltip of row 3"
    assert budget.used(DECODED_STRINGS) == 0


def test_loading_then_error_in_the_data_context(
    qtbot: QtBot, make_popup: Callable[..., ValuePopup], budget: MemoryBudget
) -> None:
    popup = make_popup(object_name="cellValuePopup", accessible_name="Cell value")
    value = _cell(budget, "old")
    popup.set_value(value, title="t")
    popup.set_loading("row 7 · note")
    assert value.lease is not None
    assert value.lease.released
    assert popup.title() == "row 7 · note"
    assert not popup.copy_button.isEnabled()
    qtbot.waitUntil(lambda: popup.state.state() == "loading", timeout=10_000)
    error = _chunk_error()
    popup.set_error(error, context="data")
    assert popup.error() is error
    assert popup.state.state() == "error"
    state = popup.state.error_state
    assert state.title() == "Chunk too large for memory budget"
    buttons = state.action_buttons()
    assert buttons[0].text() == "Read with a temporary 3.5 GB raise"
    actions: list[str] = []
    popup.actionTriggered.connect(actions.append)
    buttons[0].click()
    assert actions == [RAISE_BUDGET]
    assert popup.title() == "row 7 · note"  # kept without a new title


def test_set_error_passes_the_raise_bands(
    make_popup: Callable[..., ValuePopup], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(errors_module, "memory_ceiling_bytes", lambda: 4 * GiB)
    popup = make_popup()
    popup.set_error(_chunk_error(), context="data", title="cell", raise_room=0, raise_warn_room=0)
    state = popup.state.error_state
    assert state.hint() == "Reading one chunk needs 2.0 GB; this computer has 4.0 GB."
    texts = [b.text() for b in popup.findChildren(QPushButton)]
    assert not any(t.startswith("Read with a temporary") for t in texts)
    assert popup.title() == "cell"


def test_hiding_releases_the_value(
    qtbot: QtBot, make_popup: Callable[..., ValuePopup], anchor: QWidget, budget: MemoryBudget
) -> None:
    """A popup also hides without a closeEvent (a click outside it)."""
    popup = make_popup()
    value = _cell(budget, "held")
    popup.set_value(value, title="t")
    popup.show_near(anchor)
    qtbot.waitUntil(popup.isVisible, timeout=10_000)
    assert popup.editor.hasFocus()
    popup.hide()
    assert value.lease is not None
    assert value.lease.released
    assert popup.value() is None
    assert budget.used(DECODED_STRINGS) == 0


def test_titles_are_shown_safely(
    make_popup: Callable[..., ValuePopup], budget: MemoryBudget
) -> None:
    popup = make_popup()
    popup.set_value(_cell(budget, "v"), title="name\x00with\tcontrols")
    assert popup.title() == "name\\x00with\\tcontrols"
    popup.set_value(_cell(budget, "v"), title="n" * 100_000)
    assert len(popup.title()) < 1_000  # shortened in the middle (a label lays it all out)
