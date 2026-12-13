"""The Go to Row bar (M3 contract 4.5.2, 8.2): the live preview and the field's accessible
description per keystroke, Return emitting ``goRequested``, the focus going to the grid's
cells **before** the bar hides (after Return, Escape, the close button and a hide by the
panel), errors in the error colour, and locales passed explicitly [UX10][UX11]."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field

import pytest
from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QPlainTextEdit,
    QTableView,
    QVBoxLayout,
    QWidget,
)
from pytestqt.qtbot import QtBot

from tests.ui.conftest import IconsTheme
from tinyh5.services.goto import GotoTarget
from tinyh5.ui.grid.gobar import GOTO_PLACEHOLDER, GoBar

pytestmark = pytest.mark.gui

ROWS = 10**10
COLS = 50_000


class _HideSpy(QObject):
    """Records which widget had the focus when the bar received its Hide event."""

    def __init__(self) -> None:
        super().__init__()
        self.focus_at_hide: list[str | None] = []

    def eventFilter(self, _watched: QObject, event: QEvent) -> bool:  # noqa: N802
        if event.type() == QEvent.Type.Hide:
            focus = QApplication.focusWidget()
            self.focus_at_hide.append(focus.objectName() if focus is not None else None)
        return False


@dataclass
class Rig:
    bar: GoBar
    cells: QTableView
    inspector: QPlainTextEdit
    spy: _HideSpy
    targets: list[GotoTarget] = field(default_factory=list)
    closes: list[int] = field(default_factory=list)


@pytest.fixture
def rig(qtbot: QtBot, icons_theme: IconsTheme) -> Iterator[Rig]:
    """The probe's layout [critic-spec hide_focus.out]: the cells with the bar below them in
    the center, the Inspector next in the tab chain."""
    window = QWidget()
    qtbot.addWidget(window)
    row = QHBoxLayout(window)
    center = QWidget(window)
    column = QVBoxLayout(center)
    cells = QTableView(center)
    cells.setObjectName("gridCells")
    bar = GoBar(icons_theme.theme, center)
    column.addWidget(cells)
    column.addWidget(bar)
    inspector = QPlainTextEdit(window)
    inspector.setObjectName("inspector")
    row.addWidget(center)
    row.addWidget(inspector)
    bar.set_return_focus(cells)
    spy = _HideSpy()
    bar.installEventFilter(spy)
    window.resize(900, 400)
    window.show()
    qtbot.waitExposed(window)
    out = Rig(bar, cells, inspector, spy)
    bar.goRequested.connect(out.targets.append)
    bar.closed.connect(lambda: out.closes.append(1))
    yield out
    bar.removeEventFilter(spy)
    window.close()


def _open(qtbot: QtBot, rig: Rig, prefill: str = "", **kwargs: object) -> None:
    options: dict[str, object] = {"ncols": COLS, "columns": ()}
    options.update(kwargs)
    nrows = options.pop("nrows", ROWS)
    rig.bar.open(nrows, prefill=prefill, **options)  # type: ignore[arg-type]
    qtbot.waitUntil(rig.bar.field.hasFocus, timeout=10_000)


def test_hidden_until_opened_with_its_names(qtbot: QtBot, rig: Rig) -> None:
    bar = rig.bar
    assert bar.objectName() == "goBar"
    assert bar.isHidden()
    assert bar.field.accessibleName() == "Go to row"
    assert bar.field.placeholderText() == GOTO_PLACEHOLDER
    assert GOTO_PLACEHOLDER == "Row number, 1e9, 50%, or -1 for the last row"
    _open(qtbot, rig)
    assert bar.isVisible()
    assert bar.is_open()
    # an empty field asks for a row; that is not an error
    assert bar.preview_text() == "Type a row number, 1e9, 50%, or -1 for the last row."
    assert bar.preview_role() == "secondary_text"
    assert bar.target() is None


def test_preview_and_description_follow_every_keystroke(qtbot: QtBot, rig: Rig) -> None:
    _open(qtbot, rig)
    bar = rig.bar
    expected = [
        ("1", "Row 1", "secondary_text"),
        ("e", "'1e' is not a row number.", "error"),
        ("9", "Row 1,000,000,000", "secondary_text"),
        (",", "Type a column after the separator, or remove it.", "error"),
        (" ", "Type a column after the separator, or remove it.", "error"),
        ("4", "Row 1,000,000,000 · Column 4", "secondary_text"),
        ("9", "Row 1,000,000,000 · Column 49", "secondary_text"),
        ("9", "Row 1,000,000,000 · Column 499", "secondary_text"),
        ("9", "Row 1,000,000,000 · Column 4,999", "secondary_text"),
        ("9", "Row 1,000,000,000 · Column 49,999", "secondary_text"),
    ]
    for char, text, role in expected:
        qtbot.keyClicks(bar.field, char)
        assert bar.preview_text() == text, char
        assert bar.field.accessibleDescription() == text
        assert bar.preview_role() == role
    assert bar.target() == GotoTarget(1_000_000_000, 49_999)
    assert rig.targets == []  # nothing goes before Return


def test_return_goes_and_gives_the_cells_the_focus_before_hiding(qtbot: QtBot, rig: Rig) -> None:
    _open(qtbot, rig)
    qtbot.keyClicks(rig.bar.field, "-1")
    qtbot.keyClick(rig.bar.field, Qt.Key.Key_Return)
    assert rig.targets == [GotoTarget(ROWS - 1, None)]
    assert rig.spy.focus_at_hide == ["gridCells"]  # focused before the Hide event
    assert rig.bar.isHidden()
    assert rig.cells.hasFocus()
    assert not rig.inspector.hasFocus()
    assert rig.closes == [1]
    # Enter works as Return, and the go bar opens again empty
    _open(qtbot, rig)
    assert rig.bar.field.text() == ""
    qtbot.keyClicks(rig.bar.field, "50%")
    qtbot.keyClick(rig.bar.field, Qt.Key.Key_Enter)
    assert rig.targets[-1] == GotoTarget(ROWS // 2, None)
    assert rig.cells.hasFocus()


def test_escape_closes_without_going(qtbot: QtBot, rig: Rig) -> None:
    _open(qtbot, rig)
    qtbot.keyClicks(rig.bar.field, "123")
    qtbot.keyClick(rig.bar.field, Qt.Key.Key_Escape)
    assert rig.targets == []
    assert rig.spy.focus_at_hide == ["gridCells"]
    assert rig.bar.isHidden()
    assert rig.cells.hasFocus()
    assert rig.closes == [1]


def test_a_hide_by_the_panel_and_the_close_button_return_the_focus(qtbot: QtBot, rig: Rig) -> None:
    """A bar whose dataset goes away while it is open is hidden by the panel: without the
    bar's own handling Qt would focus the next widget of the chain, the Inspector."""
    _open(qtbot, rig)
    rig.bar.hide()
    assert rig.spy.focus_at_hide == ["gridCells"]
    assert rig.cells.hasFocus()
    assert rig.closes == [1]
    _open(qtbot, rig)
    qtbot.mouseClick(rig.bar.close_button, Qt.MouseButton.LeftButton)
    assert rig.bar.isHidden()
    assert rig.cells.hasFocus()
    assert rig.closes == [1, 1]
    assert rig.targets == []


def test_errors_are_shown_and_return_does_nothing(qtbot: QtBot, rig: Rig) -> None:
    _open(qtbot, rig)
    bar = rig.bar
    qtbot.keyClicks(bar.field, "1.5")
    assert bar.preview_text() == "Row numbers are whole numbers; '1.5' is not."
    assert bar.error() == "Row numbers are whole numbers; '1.5' is not."
    assert bar.preview_role() == "error"
    qtbot.keyClick(bar.field, Qt.Key.Key_Return)
    assert rig.targets == []
    assert bar.isVisible()  # stays open for a correction
    assert bar.field.hasFocus()
    bar.close_bar()
    _open(qtbot, rig, nrows=0, ncols=5)
    qtbot.keyClicks(bar.field, "5")
    assert bar.preview_text() == "This dataset has no rows."
    assert bar.preview_role() == "error"


def test_clamping_notes_and_prefill(qtbot: QtBot, rig: Rig) -> None:
    _open(qtbot, rig, nrows=26_843_545_600)
    qtbot.keyClicks(rig.bar.field, "1e11")
    assert rig.bar.preview_text() == (
        "Row 26,843,545,599 — Past the end: goes to the last row, 26,843,545,599."
    )
    assert rig.bar.preview_role() == "secondary_text"
    rig.bar.close_bar()
    # a digit typed in the grid opens the bar with it, the cursor after it
    _open(qtbot, rig, prefill="7")
    assert rig.bar.field.text() == "7"
    assert not rig.bar.field.hasSelectedText()
    assert rig.bar.field.cursorPosition() == 1
    qtbot.keyClicks(rig.bar.field, "5")
    assert rig.bar.preview_text() == "Row 75"
    # Go to Row again while open: the text stays, selected
    rig.bar.open(ROWS, ncols=COLS, columns=())
    assert rig.bar.field.selectedText() == "75"


def test_compound_columns_by_name(qtbot: QtBot, rig: Rig) -> None:
    _open(qtbot, rig, nrows=100, ncols=None, columns=("id", "pos.x"))
    qtbot.keyClicks(rig.bar.field, "5; POS.X")
    assert rig.bar.preview_text() == "Row 5 · Column pos.x"
    qtbot.keyClick(rig.bar.field, Qt.Key.Key_Return)
    assert rig.targets == [GotoTarget(5, "pos.x")]


LOCALES = [
    pytest.param((".", ",", "1.000.000", "Row 1,000,000"), id="de_DE"),
    pytest.param(("’", ".", "1’000’000", "Row 1,000,000"), id="de_CH"),
    pytest.param(("\u202f", ",", "1\u202f000\u202f000", "Row 1,000,000"), id="fr_FR"),
    pytest.param((",", ".", "12,34,56,789", "Row 123,456,789"), id="hi_IN"),  # lakh groups
    pytest.param(("٬", "٫", "١٢٣٬٤٥٦", "Row 123,456"), id="ar_EG"),
    pytest.param((".", ",", "12,5%", "Row 1,250,000,000"), id="decimal-comma-percent"),
]


@pytest.mark.parametrize("case", LOCALES)
def test_locale_is_passed_explicitly(qtbot: QtBot, rig: Rig, case: tuple[str, ...]) -> None:
    """Offscreen ``QLocale.system()`` is C [UX11], so the locale is set by the test."""
    group, decimal, text, preview = case
    rig.bar.set_locale(group, decimal)
    _open(qtbot, rig)
    rig.bar.field.setText(text)
    assert rig.bar.preview_text() == preview


def test_set_locale_reparses_the_shown_text(qtbot: QtBot, rig: Rig) -> None:
    rig.bar.set_locale(",", ".")
    _open(qtbot, rig)
    rig.bar.field.setText("1.000.000")
    assert rig.bar.preview_text() == "'1.000.000' is not a row number."
    rig.bar.set_locale(".", ",")
    assert rig.bar.preview_text() == "Row 1,000,000"


def test_preview_colour_follows_the_theme(qtbot: QtBot, rig: Rig, icons_theme: IconsTheme) -> None:
    from PySide6.QtGui import QPalette

    theme = icons_theme.theme
    _open(qtbot, rig)
    qtbot.keyClicks(rig.bar.field, "x")
    color = rig.bar.preview_label.palette().color(QPalette.ColorRole.WindowText).name()
    assert color == theme.tokens.error
    theme.set_preference("dark")
    color = rig.bar.preview_label.palette().color(QPalette.ColorRole.WindowText).name()
    assert color == theme.tokens.error
    assert rig.bar.preview_role() == "error"
