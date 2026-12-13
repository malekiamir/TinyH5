# The tests change palette and tree state through Qt calls between assertions, which mypy's
# narrowing of attributes cannot see.
# mypy: disable-error-code="unreachable, redundant-expr"
"""The command palette overlay, its keys, its shortcut filter and its timings (Milestone 5b
contract 4.4.2, 3.4, 5.2, 6.4, rule 69, 8.2 "test_palette_popup.py", 8.4).

A shown ``QMainWindow`` (toolbar, menu bar, a line edit and a spin box) holds the registry's
window actions; ``view.command_palette`` toggles the overlay as the main window does (W3-A).
The tree is a real ``FlatTreeModel`` fed by ``FakeBrowse`` (``tests/ui/test_palette_sources.py``'s
:class:`TreeRig`). The 200,000-name timings use PL1's realistic names (``palette_names``) in
two groups of 100,000 links plus 2,000 names of 1,000 characters ([PL1][PL2]); limits are
``ui_limit`` (strict with ``TINYH5_STRICT_TIMING=1``), the measured numbers are printed.
"""

from __future__ import annotations

import statistics
import sys
import time
from collections.abc import Callable, Iterator
from typing import Any

import pytest
import shiboken6
from PySide6.QtCore import QEvent, QKeyCombination, QPoint, Qt
from PySide6.QtGui import QKeyEvent, QKeySequence
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QApplication,
    QLineEdit,
    QMainWindow,
    QSpinBox,
    QToolBar,
    QVBoxLayout,
    QWidget,
)
from pytestqt.qtbot import QtBot

from tests.fakes.browse import SDataset, SGroup
from tests.services.palette_names import realistic_names
from tests.timing import ui_limit
from tests.ui.test_palette_sources import FILE, TreeRig, demo_spec
from tinyh5.core.budget import DECODED_STRINGS
from tinyh5.services.fuzzy import PALETTE_MAX_RESULTS
from tinyh5.services.palette_types import CommandEntry
from tinyh5.ui.actions import ActionRegistry
from tinyh5.ui.palette.button import BUTTON_TEXT, PaletteButton
from tinyh5.ui.palette.popup import (
    HINT_TEXT,
    PALETTE_RECENT,
    PALETTE_VISIBLE_ROWS,
    PALETTE_WIDTH,
    PLACEHOLDER_TEXT,
    CommandPalette,
    PaletteShortcutFilter,
    query_display,
)
from tinyh5.ui.palette.sources import CommandSource, ObjectHit, ObjectSource
from tinyh5.ui.tree.model import FlatTreeModel

pytestmark = pytest.mark.gui

WAIT_MS = 10_000
CTRL = Qt.KeyboardModifier.ControlModifier


class PaletteRig:
    """A shown window with a toolbar, the registry's actions and the overlay."""

    def __init__(
        self, qtbot: QtBot, icons: Any, tree: TreeRig, *, model: FlatTreeModel | None = None
    ) -> None:
        self.qtbot = qtbot
        self.tree = tree
        window = QMainWindow()
        qtbot.addWidget(window)
        self.window = window
        self.toolbar = QToolBar("Main toolbar", window)
        self.toolbar.setObjectName("mainToolbar")
        window.addToolBar(Qt.ToolBarArea.TopToolBarArea, self.toolbar)
        central = QWidget(window)
        layout = QVBoxLayout(central)
        self.other = QLineEdit(central)
        self.other.setObjectName("other")
        self.spin = QSpinBox(central)
        self.below = QLineEdit(central)
        layout.addWidget(self.other)
        layout.addWidget(self.spin)
        layout.addWidget(self.below)
        layout.addStretch(1)
        window.setCentralWidget(central)
        self.registry = ActionRegistry(icons, window)
        self.registry.build_menu_bar(window)
        window.addActions(self.registry.window_actions())
        self.recent: list[str] = []
        self.commands = CommandSource(self.registry, lambda: self.recent)
        self.objects = ObjectSource(model if model is not None else tree.model, tree.budget)
        self.palette = CommandPalette(self.commands, self.objects, icons, window)
        self.button = PaletteButton(
            self.registry.action("view.command_palette"), parent=self.toolbar
        )
        self.toolbar.addWidget(self.button)
        self.registry.action("view.command_palette").triggered.connect(self.toggle)
        self.triggered: list[tuple[str, bool, QWidget | None]] = []
        self.navigated: list[tuple[int, str]] = []
        self.palette.navigateRequested.connect(self.navigated.append)
        window.resize(1200, 800)
        window.show()
        qtbot.waitExposed(window)
        window.activateWindow()
        qtbot.waitUntil(window.isActiveWindow, timeout=WAIT_MS)
        self.other.setFocus(Qt.FocusReason.OtherFocusReason)
        qtbot.waitUntil(self.other.hasFocus, timeout=WAIT_MS)

    def toggle(self) -> None:
        if self.palette.is_open():
            self.palette.close_palette()
        else:
            self.palette.open_palette()

    def record(self, *action_ids: str) -> None:
        for action_id in action_ids:
            self.registry.action(action_id).triggered.connect(
                lambda _c=False, a=action_id: self.triggered.append(
                    (a, self.palette.is_open(), QApplication.focusWidget())
                )
            )

    def type(self, text: str) -> None:
        QTest.keyClicks(self.palette.field(), text)

    def wait_done(self) -> None:
        self.qtbot.waitUntil(lambda: not self.palette.scanning(), timeout=WAIT_MS)

    def close(self) -> None:
        self.palette.release()
        self.objects.release()
        bar = self.registry.menu_bar()
        if bar is not None and bar.parent() is None and shiboken6.isValid(bar):
            shiboken6.delete(bar)


@pytest.fixture
def tree(qtbot: QtBot) -> Iterator[TreeRig]:
    rig = TreeRig(qtbot)
    yield rig
    rig.close()


@pytest.fixture
def rig(qtbot: QtBot, icons_theme: Any, tree: TreeRig) -> Iterator[PaletteRig]:
    r = PaletteRig(qtbot, icons_theme.icons, tree)
    yield r
    r.close()


@pytest.fixture
def shortcut_filter(qapp: QApplication) -> Iterator[PaletteShortcutFilter]:
    f = PaletteShortcutFilter(QKeySequence("Ctrl+K"), qapp)
    qapp.installEventFilter(f)
    yield f
    qapp.removeEventFilter(f)
    shiboken6.delete(f)


def loaded(tree: TreeRig) -> int:
    fid = tree.open(FILE, demo_spec())
    for path in ("/", "/alpha", "/beta"):
        tree.expand(fid, path)
    return fid


# ---------------------------------------------------------------------------- the overlay
def test_the_overlay_is_a_child_of_the_window(rig: PaletteRig) -> None:
    p = rig.palette
    assert p.parentWidget() is rig.window
    assert not p.isWindow()
    assert p.windowFlags() & Qt.WindowType.Popup != Qt.WindowType.Popup
    assert p.objectName() == "commandPalette"
    assert p.accessibleName() == "Command palette"
    assert p.field().accessibleName() == "Command palette query"
    assert p.field().placeholderText() == PLACEHOLDER_TEXT == "Type a command or an object name"
    assert p.results_view().accessibleName() == "Command palette results"
    assert not p.is_open()
    assert not p.isVisible()
    rig.palette.open_palette()
    assert p.isVisible()
    assert p.field().hasFocus()
    hint = p.findChild(QWidget, "paletteHint")
    assert hint is not None
    assert hint.text() == HINT_TEXT == "> commands only · / objects by path"  # type: ignore[attr-defined]
    rig.type("x")
    assert hint.text() == ""  # type: ignore[attr-defined]


def test_placement_under_the_toolbar(rig: PaletteRig) -> None:
    rig.palette.open_palette()
    geo = rig.palette.geometry()
    top = rig.toolbar.geometry().bottom() + 1
    assert geo.top() == top + 8
    assert geo.width() == min(PALETTE_WIDTH, round(rig.window.width() * 0.6)) == 640
    assert abs(geo.center().x() - rig.window.width() // 2) <= 1
    assert rig.palette.results_view().height() >= PALETTE_VISIBLE_ROWS * 24
    rig.window.resize(800, 700)
    rig.qtbot.waitUntil(lambda: rig.palette.width() == 480, timeout=WAIT_MS)  # 60 % of 800
    assert abs(rig.palette.geometry().center().x() - 400) <= 1


def test_ctrl_k_opens_and_escape_closes_restoring_focus(rig: PaletteRig) -> None:
    QTest.keyClick(rig.other, Qt.Key.Key_K, CTRL)
    assert rig.palette.is_open()
    assert rig.palette.field().hasFocus()
    QTest.keyClick(rig.palette.field(), Qt.Key.Key_Escape)
    assert not rig.palette.is_open()
    assert rig.other.hasFocus()


def test_ctrl_k_closes_from_its_own_field(rig: PaletteRig, shortcut_filter: Any) -> None:
    QTest.keyClick(rig.other, Qt.Key.Key_K, CTRL)
    assert rig.palette.is_open()
    QTest.keyClick(rig.palette.field(), Qt.Key.Key_K, CTRL)
    assert not rig.palette.is_open()
    assert rig.other.hasFocus()


def test_a_click_outside_closes(rig: PaletteRig) -> None:
    rig.palette.open_palette()
    QTest.mouseClick(
        rig.below, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(5, 5)
    )
    assert not rig.palette.is_open()
    # a click inside keeps it open
    rig.palette.open_palette()
    QTest.mouseClick(rig.palette.field(), Qt.MouseButton.LeftButton)
    assert rig.palette.is_open()


def test_focus_leaving_closes(rig: PaletteRig) -> None:
    rig.palette.open_palette()
    rig.spin.setFocus(Qt.FocusReason.OtherFocusReason)
    assert not rig.palette.is_open()
    assert rig.spin.hasFocus()  # not taken back: the user moved it


def test_tab_cycles_between_field_and_list(rig: PaletteRig) -> None:
    rig.palette.open_palette()
    field, view = rig.palette.field(), rig.palette.results_view()
    QTest.keyClick(field, Qt.Key.Key_Tab)
    assert view.hasFocus()
    QTest.keyClick(view, Qt.Key.Key_Tab)
    assert field.hasFocus()
    QTest.keyClick(field, Qt.Key.Key_Backtab, Qt.KeyboardModifier.ShiftModifier)
    assert view.hasFocus()
    QTest.keyClick(view, Qt.Key.Key_Backtab, Qt.KeyboardModifier.ShiftModifier)
    assert field.hasFocus()
    assert rig.palette.is_open()
    # typed text in the list goes back to the field; Escape in the list closes
    QTest.keyClick(field, Qt.Key.Key_Tab)
    QTest.keyClicks(view, "the")
    assert field.hasFocus()
    assert field.text() == "the"
    QTest.keyClick(field, Qt.Key.Key_Tab)
    QTest.keyClick(view, Qt.Key.Key_Escape)
    assert not rig.palette.is_open()


def test_keyboard_only_flow_runs_the_fourth_result_after_closing(rig: PaletteRig) -> None:
    """⌘K, type, Down x3, Return: the 4th result's action fires after the overlay closed,
    with the focus back where it was (8.2)."""
    QTest.keyClick(rig.other, Qt.Key.Key_K, CTRL)
    rig.record(*rig.registry.all())
    rig.type("show")
    rig.wait_done()
    results = rig.palette.results()
    assert len(results) >= 4
    fourth = results[3]
    assert isinstance(fourth, CommandEntry)
    for _ in range(3):
        QTest.keyClick(rig.palette.field(), Qt.Key.Key_Down)
    assert rig.palette.results_view().currentIndex().row() == 3
    QTest.keyClick(rig.palette.field(), Qt.Key.Key_Return)
    assert not rig.palette.is_open()
    assert rig.triggered == []  # on the next turn
    rig.qtbot.waitUntil(lambda: bool(rig.triggered), timeout=WAIT_MS)
    action_id, palette_open, focus = rig.triggered[0]
    assert action_id == fourth.action_id
    assert not palette_open
    assert focus is rig.other
    # the pick is listed first for the empty query when the palette opens again
    QTest.keyClick(rig.other, Qt.Key.Key_K, CTRL)
    first = rig.palette.results()[0]
    assert isinstance(first, CommandEntry)
    assert first.action_id == fourth.action_id  # as it is now (its check state may differ)


def test_selection_keys(rig: PaletteRig) -> None:
    rig.palette.open_palette()  # the empty query: every enabled command
    view = rig.palette.results_view()
    n = view.model().rowCount()
    assert n > 2 * PALETTE_VISIBLE_ROWS
    field = rig.palette.field()
    assert view.currentIndex().row() == 0
    QTest.keyClick(field, Qt.Key.Key_PageDown)
    assert view.currentIndex().row() == PALETTE_VISIBLE_ROWS - 1
    QTest.keyClick(field, Qt.Key.Key_End)
    assert view.currentIndex().row() == n - 1
    QTest.keyClick(field, Qt.Key.Key_Down)
    assert view.currentIndex().row() == n - 1
    QTest.keyClick(field, Qt.Key.Key_PageUp)
    assert view.currentIndex().row() == n - PALETTE_VISIBLE_ROWS
    QTest.keyClick(field, Qt.Key.Key_Home)
    assert view.currentIndex().row() == 0
    QTest.keyClick(field, Qt.Key.Key_Up)
    assert view.currentIndex().row() == 0
    assert field.hasFocus()


def test_an_object_navigates(rig: PaletteRig) -> None:
    fid = loaded(rig.tree)
    QTest.keyClick(rig.other, Qt.Key.Key_K, CTRL)
    rig.type("pressure")
    rig.wait_done()
    first = rig.palette.results()[0]
    assert isinstance(first, ObjectHit)
    QTest.keyClick(rig.palette.field(), Qt.Key.Key_Return)
    assert not rig.palette.is_open()
    assert rig.navigated == [(fid, "/beta/pressure")]
    assert rig.palette.recent_picks()[0] == first
    rig.palette.open_palette()
    assert rig.palette.results()[0] == first  # the empty query lists the pick first
    rig.palette.close_palette()
    rig.tree.fake.close_file(fid)
    rig.qtbot.waitUntil(lambda: rig.tree.model.file_kind(fid) is None, timeout=WAIT_MS)
    rig.palette.open_palette()
    assert first not in rig.palette.results()  # its file closed: not offered again
    assert first not in rig.palette.recent_picks()


def test_a_click_runs_a_row(rig: PaletteRig) -> None:
    loaded(rig.tree)
    rig.palette.open_palette()
    rig.type("temperature")
    rig.wait_done()
    view = rig.palette.results_view()
    rect = view.visualRect(view.model().index(0, 0))
    QTest.mouseClick(
        view.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, rect.center()
    )
    assert rig.navigated
    assert rig.navigated[0][1] == "/beta/temperature"


def test_recent_picks_are_kept_for_the_session(rig: PaletteRig) -> None:
    rig.record("view.memory")
    for _ in range(PALETTE_RECENT + 3):
        rig.palette.open_palette()
        rig.type("memory details")
        rig.wait_done()
        QTest.keyClick(rig.palette.field(), Qt.Key.Key_Return)
    assert len(rig.palette.recent_picks()) == 1  # one pick, not repeated
    rig.qtbot.waitUntil(lambda: len(rig.triggered) == PALETTE_RECENT + 3, timeout=WAIT_MS)


def test_footer_and_no_match_texts(rig: PaletteRig) -> None:
    rig.palette.open_palette()
    assert rig.palette.footer_text() == ""
    rig.type(">zoom in")
    rig.wait_done()
    assert rig.palette.footer_text() in ("1 match", f"{len(rig.palette.results()):,} matches")
    # an object query with no file open
    rig.palette.field().setText("/abc")
    rig.wait_done()
    assert rig.palette.footer_text() == "No files are open."
    # no match
    rig.palette.field().setText("zzqxw")
    rig.wait_done()
    empty = rig.palette.empty_state()
    assert empty is not None
    assert empty.title() == "No commands or loaded names match “zzqxw”"
    shortcut = "⇧⌘F" if sys.platform == "darwin" else "Ctrl+Shift+F"
    assert empty.message() == (
        f"Only loaded groups are searched. Search Whole File ({shortcut}) looks everywhere."
    )
    assert rig.palette.footer_text() == "0 matches"
    long_query = "q" * 100
    assert query_display(long_query) == "q" * 60 + "…"
    rig.palette.field().setText(long_query)
    rig.wait_done()
    assert rig.palette.empty_state() is not None
    assert rig.palette.empty_state().title() == f"No commands or loaded names match “{'q' * 60}…”"  # type: ignore[union-attr]


def test_footer_while_scanning_and_best_of(rig: PaletteRig) -> None:
    loaded(rig.tree)
    rig.palette.open_palette()
    rig.palette.field().setText("c")
    assert rig.palette.footer_text() == f"Searching {rig.objects.total_names():,} loaded names…"
    rig.wait_done()
    k = rig.palette._scan.matches  # type: ignore[union-attr]
    assert k > PALETTE_MAX_RESULTS
    assert rig.palette.footer_text() == f"Showing the best 50 of {k:,} matches"
    assert len(rig.palette.results()) == PALETTE_MAX_RESULTS


def test_rows_of_commands_and_objects(rig: PaletteRig, tree: TreeRig) -> None:
    fid = loaded(tree)
    rig.palette.open_palette()
    rig.type(">toggle side")
    rig.wait_done()
    rows = rig.palette._model.rows()
    sidebar = next(
        r for r in rows if isinstance(r.item, CommandEntry) and r.item.action_id == "view.sidebar"
    )
    assert sidebar.secondary == "View"
    assert sidebar.shortcut == ("⌘B" if sys.platform == "darwin" else "Ctrl+B")
    assert sidebar.checked == bool(rig.registry.action("view.sidebar").isChecked())
    assert sidebar.bold  # matched characters drawn bold
    assert "".join(sidebar.title[i] for i in sidebar.bold).casefold() == "toggle side"
    rig.palette.field().setText("Straße")
    rig.wait_done()
    row = rig.palette._model.rows()[0]
    assert row.title == "Straße"
    assert row.secondary == "/beta"  # one file open: no file name
    assert row.icon == "dataset"
    # two files: "· {file}" after the parent path
    other = tree.open("/virtual/second.h5", SGroup({"Straße2": SDataset("int8", (1,))}))
    tree.expand(other, "/")
    rig.palette.field().clear()
    rig.palette.field().setText("Straße")
    rig.wait_done()
    secondaries = {r.secondary for r in rig.palette._model.rows()}
    assert "/beta  · palette.h5" in secondaries
    assert "/  · second.h5" in secondaries
    del fid
    # the rows paint without error (delegate) in both themes' tokens
    rig.palette.results_view().viewport().grab()


def test_a_newer_keystroke_abandons_the_scan(rig: PaletteRig) -> None:
    loaded(rig.tree)
    rig.palette.open_palette()
    rig.palette.field().setText("c0")
    first = rig.palette._scan
    assert first is not None
    assert not first.done
    rig.palette.field().setText("c00029")
    assert first.done  # abandoned
    rig.wait_done()
    assert [r.entry.name for r in rig.palette.results() if isinstance(r, ObjectHit)][:2] == [
        "c0002900",
        "c0002901",
    ]


def test_release_stops_everything(rig: PaletteRig) -> None:
    loaded(rig.tree)
    rig.palette.open_palette()
    rig.type("c")
    rig.palette.release()
    assert not rig.palette.is_open()
    assert not rig.palette.busy()
    rig.objects.release()
    assert rig.objects.lease_bytes == 0


# ---------------------------------------------------------------------------- the shortcut filter
class ClaimingEdit(QLineEdit):
    """A line edit that claims Ctrl+K as Qt's X11 bindings do (``DeleteEndOfLine``)."""

    def event(self, e: QEvent) -> bool:
        if (
            e.type() == QEvent.Type.ShortcutOverride
            and isinstance(e, QKeyEvent)
            and e.key() == Qt.Key.Key_K
        ):
            e.accept()
            return True
        return super().event(e)


class ClaimingSpin(QSpinBox):
    def event(self, e: QEvent) -> bool:
        if (
            e.type() == QEvent.Type.ShortcutOverride
            and isinstance(e, QKeyEvent)
            and e.key() == Qt.Key.Key_K
        ):
            e.accept()
            return True
        return super().event(e)


@pytest.mark.parametrize("kind", [ClaimingEdit, ClaimingSpin])
def test_the_filter_lets_ctrl_k_reach_the_window_from_text_fields(
    rig: PaletteRig, qapp: QApplication, kind: type[QWidget]
) -> None:
    field = kind(rig.window.centralWidget())
    rig.window.centralWidget().layout().addWidget(field)  # type: ignore[union-attr]
    field.show()
    field.setFocus(Qt.FocusReason.OtherFocusReason)
    rig.qtbot.waitUntil(field.hasFocus, timeout=WAIT_MS)
    QTest.keyClick(field, Qt.Key.Key_K, CTRL)
    assert not rig.palette.is_open()  # the field claimed the key: the shortcut did not fire
    f = PaletteShortcutFilter(QKeySequence("Ctrl+K"), rig.window)
    qapp.installEventFilter(f)
    try:
        QTest.keyClick(field, Qt.Key.Key_K, CTRL)
        assert rig.palette.is_open()
        rig.palette.close_palette()
        # other keys are left to the field
        override = QKeyEvent(QEvent.Type.ShortcutOverride, Qt.Key.Key_J, CTRL)
        override.ignore()
        QApplication.sendEvent(field, override)
        assert not override.isAccepted()  # the plain field claims only K
        override = QKeyEvent(QEvent.Type.ShortcutOverride, Qt.Key.Key_K, CTRL)
        override.ignore()
        QApplication.sendEvent(field, override)
        assert not override.isAccepted()  # swallowed by the filter, left unaccepted
    finally:
        qapp.removeEventFilter(f)


def test_the_filter_only_touches_its_sequence_in_text_fields(
    qapp: QApplication, qtbot: QtBot
) -> None:
    f = PaletteShortcutFilter(QKeySequence("Ctrl+K"))
    edit = ClaimingEdit()
    qtbot.addWidget(edit)
    plain = QWidget()
    qtbot.addWidget(plain)

    def filtered(target: QWidget, key: Qt.Key, mods: Qt.KeyboardModifier) -> bool:
        event = QKeyEvent(QEvent.Type.ShortcutOverride, key, mods)
        return f.eventFilter(target, event)

    assert filtered(edit, Qt.Key.Key_K, CTRL)
    assert not filtered(edit, Qt.Key.Key_K, Qt.KeyboardModifier.NoModifier)
    assert not filtered(edit, Qt.Key.Key_K, CTRL | Qt.KeyboardModifier.ShiftModifier)
    assert not filtered(plain, Qt.Key.Key_K, CTRL)
    press = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_K, CTRL)
    assert not f.eventFilter(edit, press)
    multi = PaletteShortcutFilter(QKeySequence("Ctrl+K, Ctrl+J"))
    assert not multi.eventFilter(edit, QKeyEvent(QEvent.Type.ShortcutOverride, Qt.Key.Key_K, CTRL))
    assert QKeyCombination(CTRL, Qt.Key.Key_K) == QKeySequence("Ctrl+K")[0]  # type: ignore[index]


# ---------------------------------------------------------------------------- the button
@pytest.mark.parametrize(
    ("platform", "shortcut"), [("darwin", "⌘K"), ("win32", "Ctrl+K"), ("linux", "Ctrl+K")]
)
def test_the_palette_button(rig: PaletteRig, platform: str, shortcut: str) -> None:
    action = rig.registry.action("view.command_palette")
    button = PaletteButton(action, platform, rig.toolbar)
    assert button.objectName() == "paletteButton"
    assert button.accessibleName() == "Command palette"
    assert button.text() == BUTTON_TEXT == "Search commands and objects"
    assert button.shortcut_text() == shortcut
    assert button.toolTip() == f"Command Palette ({shortcut})"
    assert button.sizeHint().width() >= 120
    button.grab()  # paints
    button.click()
    assert rig.palette.is_open()
    # a click on the button while the palette is open closes it (the press is not "outside")
    QTest.mouseClick(button, Qt.MouseButton.LeftButton)
    assert not rig.palette.is_open()
    QTest.mouseClick(button, Qt.MouseButton.LeftButton)
    assert rig.palette.is_open()
    action.setShortcut(QKeySequence("Ctrl+J"))
    assert button.toolTip().startswith("Command Palette (")
    assert "J" in button.shortcut_text()


# ---------------------------------------------------------------------------- 200,000 names
def unique(names: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for i, name in enumerate(names):
        n = name if name not in seen else f"{name}_{i}"
        seen.add(n)
        out.append(n)
    return out


LONG_UNIT = "long-name-" * 100


@pytest.fixture(scope="module")
def big_tree(qapp: QApplication) -> Iterator[TreeRig]:
    """200,000 realistic names in two groups of 100,000, 2,000 names of 1,000 characters."""
    names = unique(realistic_names(200_000))
    ds = SDataset("int8", (1,))
    spec = SGroup(
        {
            "g1": SGroup(dict.fromkeys(names[:100_000], ds)),
            "g2": SGroup(dict.fromkeys(names[100_000:], ds)),
            "long": SGroup({LONG_UNIT[:996] + f"{i:04d}": ds for i in range(2_000)}),
        }
    )
    rig = TreeRig.__new__(TreeRig)
    from tests.fakes.browse import FakeBrowse
    from tinyh5.core.budget import MemoryBudget
    from tinyh5.core.util import GiB
    from tinyh5.ui.tree.model import connect_browse

    rig.qtbot = None  # type: ignore[assignment]
    rig.budget = MemoryBudget(GiB)
    rig.fake = FakeBrowse(rig.budget, delay_ms=None, page_size=25_000)
    rig.model = FlatTreeModel(rig.fake, rig.budget)
    connect_browse(rig.model, rig.fake)
    rig.fake.add_synthetic("/virtual/big.h5", spec)
    fid = rig.fake.open_file("/virtual/big.h5")
    for path in ("/", "/g1", "/g2", "/long"):
        flat = rig.model.flat_row_of(fid, path)
        assert flat is not None, path
        rig.model.expand_row(flat)
        node = rig.model.node_for(fid, path)
        assert node is not None
        while not node.exhausted and node.error is None and not node.budget_stopped:
            before = len(node.names)
            if not rig.model.request_more(node):
                break
            assert len(node.names) > before
    assert rig.model.loaded_rows == 3 + 200_000 + 2_000
    yield rig
    rig.close()


@pytest.fixture
def big(qtbot: QtBot, icons_theme: Any, big_tree: TreeRig) -> Iterator[PaletteRig]:
    tree = TreeRig.__new__(TreeRig)
    tree.qtbot = qtbot
    tree.budget = big_tree.budget
    tree.fake = big_tree.fake
    tree.model = big_tree.model
    r = PaletteRig(qtbot, icons_theme.icons, tree)
    yield r
    r.close()


class KeyTimer:
    """When the list first shows results after a keystroke, and when the scan ends."""

    def __init__(self, palette: CommandPalette) -> None:
        self.palette = palette
        self.shown: list[float] = []
        self.done: float | None = None
        original = palette._show_results

        def wrapped() -> None:
            original()
            now = time.perf_counter()
            self.shown.append(now)
            scan = palette._scan
            if scan is not None and scan.done and self.done is None:
                self.done = now

        palette._show_results = wrapped  # type: ignore[method-assign]

    def key(self, qtbot: QtBot, text: str) -> tuple[float, float]:
        """Type ``text`` (one key); ``(ms to the first results, ms to the end of the scan)``."""
        self.shown.clear()
        self.done = None
        t0 = time.perf_counter()
        QTest.keyClicks(self.palette.field(), text)
        qtbot.waitUntil(lambda: self.done is not None, timeout=30_000)
        first = (self.shown[0] - t0) * 1000.0
        assert self.done is not None
        return first, (self.done - t0) * 1000.0


def turn_stats(trace: list[float]) -> tuple[float, float, int]:
    return max(trace), statistics.median(trace), len(trace)


def report(record: Callable[[str, object], None], label: str, **numbers: float) -> None:
    """Attach the numbers to the JUnit report and show them with ``-s``."""
    for key, value in numbers.items():
        record(f"{label}:{key}", round(value, 2))
    text = ", ".join(f"{k} {v:.1f}" for k, v in numbers.items())
    sys.stderr.write(f"\n[palette timing] {label}: {text}\n")


def test_200k_masks_built_then_keystrokes(
    big: PaletteRig, qtbot: QtBot, record_property: Callable[[str, object], None]
) -> None:
    """8.2/8.4: masks complete ≤ 500 ms after the first open (in turns); then first results
    ≤ 50 ms after each keystroke and "t" complete ≤ 250 ms; no turn over 16 ms."""
    palette = big.palette
    t0 = time.perf_counter()
    palette.open_palette()
    qtbot.waitUntil(lambda: big.objects.complete, timeout=30_000)
    masks_ms = (time.perf_counter() - t0) * 1000.0
    assert big.objects.arena.masked_names == big.tree.model.loaded_rows
    timer = KeyTimer(palette)
    firsts: list[float] = []
    t_complete = 0.0
    for text in ("t", "e", "m", "p"):
        first, complete = timer.key(qtbot, text)
        firsts.append(first)
        if text == "t":
            t_complete = complete
    palette.field().clear()
    for text in "c00012":
        first, _ = timer.key(qtbot, text)
        firsts.append(first)
    worst, median, turns = turn_stats(palette.turn_trace())
    report(
        record_property,
        "200k masks built",
        masks_ms=masks_ms,
        first_max_ms=max(firsts),
        t_complete_ms=t_complete,
        turn_max_ms=worst,
        turn_median_ms=median,
        turns=turns,
    )
    assert masks_ms <= ui_limit(500.0)
    assert max(firsts) <= ui_limit(50.0)
    assert t_complete <= ui_limit(250.0)
    assert worst <= ui_limit(16.0)
    assert median <= ui_limit(10.0)
    assert palette._scan is not None
    assert palette._scan.matches > 0


def test_200k_typed_before_the_masks_are_built(
    big: PaletteRig, qtbot: QtBot, record_property: Callable[[str, object], None]
) -> None:
    """8.2/8.4: "t" typed at once after the first open: first results ≤ 50 ms and complete
    ≤ 750 ms; no turn over 16 ms."""
    palette = big.palette
    timer = KeyTimer(palette)
    palette.open_palette()
    assert not big.objects.complete
    first, complete = timer.key(qtbot, "t")
    assert big.objects.complete  # the scan built the rest of the masks in its turns
    worst, median, turns = turn_stats(palette.turn_trace())
    report(
        record_property,
        "200k masks not built",
        first_ms=first,
        complete_ms=complete,
        turn_max_ms=worst,
        turn_median_ms=median,
        turns=turns,
    )
    assert first <= ui_limit(50.0)
    assert complete <= ui_limit(750.0)
    assert worst <= ui_limit(16.0)
    # nothing missed: the same matches as a scan over built masks
    assert palette._scan is not None
    matches = palette._scan.matches
    palette.field().clear()
    timer.key(qtbot, "t")
    assert palette._scan.matches == matches


def test_200k_long_names_and_path_queries(
    big: PaletteRig, qtbot: QtBot, record_property: Callable[[str, object], None]
) -> None:
    """8.2: no turn over 16 ms with 1,000-character names ("long") or a "/" query."""
    palette = big.palette
    timer = KeyTimer(palette)
    palette.open_palette()
    qtbot.waitUntil(lambda: big.objects.complete, timeout=30_000)
    start = len(palette.turn_trace())
    measured: dict[str, float] = {}
    for query in ("/g", "long", "/long/long-name", "aaaaaa"):
        palette.field().clear()
        _first, complete = timer.key(qtbot, query)
        measured[query] = complete
    trace = palette.turn_trace()[start:]
    worst, median, turns = turn_stats(trace)
    report(
        record_property,
        "200k long names and paths",
        turn_max_ms=worst,
        turn_median_ms=median,
        turns=turns,
        **{f"{q}_complete_ms": v for q, v in measured.items()},
    )
    assert worst <= ui_limit(16.0)
    results = [r for r in palette.results() if isinstance(r, ObjectHit)]
    assert results  # "aaaaaa": the "a" of every "name" in the long names' first 256 characters
    palette.field().setText("long")
    big.wait_done()
    assert palette._scan is not None
    assert palette._scan.matches >= 2_000  # every 1,000-character name, and a few others


def test_200k_arena_lease_is_given_back(big: PaletteRig, qtbot: QtBot) -> None:
    palette = big.palette
    palette.open_palette()
    qtbot.waitUntil(lambda: big.objects.complete, timeout=30_000)
    held = big.objects.lease_bytes
    assert held >= 200_000 * 12
    assert big.tree.budget.used(DECODED_STRINGS) >= held
    palette.close_palette()
    assert big.objects.lease_bytes == held  # kept across opens (3.4 #2)
    palette.open_palette()
    assert big.objects.complete  # nothing to build again
    big.objects.release()
    assert big.objects.lease_bytes == 0


@pytest.mark.parametrize("dpr", [1.0, 2.0])
def test_rows_and_button_paint_at_dpr_1_and_2_in_both_themes(
    rig: PaletteRig, icons_theme: Any, dpr: float
) -> None:
    from PySide6.QtGui import QPixmap

    loaded(rig.tree)
    rig.registry.action("view.sidebar").setChecked(True)
    rig.palette.open_palette()
    rig.type("s")
    rig.wait_done()
    for theme in ("light", "dark"):
        icons_theme.theme.set_preference(theme)
        for widget in (rig.palette, rig.palette.results_view().viewport(), rig.button):
            size = widget.size()
            pm = QPixmap(round(size.width() * dpr), round(size.height() * dpr))
            pm.setDevicePixelRatio(dpr)
            pm.fill(Qt.GlobalColor.transparent)
            widget.render(pm)
            assert not pm.toImage().isNull()
    assert any(r.icon is not None for r in rig.palette._model.rows())
