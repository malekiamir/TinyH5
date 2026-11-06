"""ActionRegistry (contract 4.16, section 6, 8.2 "test_actions.py"; Milestone 3 contract 4.7,
6.1, 8.2): the shortcut table per platform argument (independent of the Qt platform plugin
[C7]) with M3's 21 new actions, the renamed Focus Center and the Number Format radios, unique
sequences, every menu and context-menu entry is a registry action with a shortcut unless exempt
(M2's five and ``DATA_FORMAT_IDS``), menu roles, shortcut contexts, the File/Edit/Go/View/Data/
Help menu bar and the Data menu's order, the enablement table over a matrix of contexts (M2's
rules and M3's grid fields, ``text_focus``, ``grid_focus``), the context menu entries per row
kind (moved here from test_tree_view, wave-2 notes) and per grid area, the recent-file items,
the Number Format radios and cycles, the shortcut check of ``$PROBES/revise/shortcuts_rev.py``
(OS-reserved keys, AltGr, shifted digits) with the grid's ShortcutOverride list [V7], rule 0.20
on a real grid (no plain or navigation key is a menu shortcut; a focused grid takes the M2
window sequences among its keys and leaves the Data menu's), and the filter field keeping
Ctrl+Shift+Left (word selection) on Windows/Linux instead of Collapse All."""

from __future__ import annotations

import dataclasses
import itertools
import random
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, cast

import pytest
import shiboken6
from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QAction, QKeyEvent, QKeySequence
from PySide6.QtWidgets import QApplication, QMainWindow, QMenu, QMenuBar, QVBoxLayout, QWidget
from pytestqt.qtbot import QtBot

from tests.fakes.grid import FakeGrid
from tinyh5.core.budget import MemoryBudget
from tinyh5.core.util import MiB
from tinyh5.services.cells import SEPARATORS, NumberFormat
from tinyh5.services.settings import FLOAT_DECIMALS_MAX
from tinyh5.services.types import Kind
from tinyh5.ui.actions import (
    ACTION_IDS,
    DATA_FORMAT_IDS,
    GRID_COLUMN_ACTION_IDS,
    RECENT_ACTION_NAME,
    SHORTCUT_EXEMPT,
    ActionContext,
    ActionRegistry,
    cycled_number_format,
    number_format_for,
    number_format_radio_ids,
    shortcut_table,
)
from tinyh5.ui.grid.controller import GridController
from tinyh5.ui.grid.painter import GridMetrics
from tinyh5.ui.grid.view import DataGrid
from tinyh5.ui.theme.fonts import data_font
from tinyh5.ui.tree.model import RowRef, RowState

pytestmark = pytest.mark.gui

WAIT_MS = 20_000
PLATFORMS = ("darwin", "win32", "linux")

# Section 6, written out again here (the test is the arbiter of the implementation's table).
MAC: dict[str, tuple[str, ...]] = {
    "file.open": ("Ctrl+O",),
    "file.open_sample": ("Ctrl+Shift+O",),
    "file.reopen_closed": ("Ctrl+Shift+T",),
    "file.close": ("Ctrl+W",),
    "file.close_all": ("Ctrl+Alt+W",),
    "file.refresh": ("Ctrl+R",),
    "file.open_target": ("Ctrl+Shift+Down",),
    "file.reveal": ("Ctrl+Alt+R",),
    "file.quit": ("Ctrl+Q",),
    "edit.copy": ("Ctrl+C",),
    "edit.copy_name": ("Ctrl+Alt+C",),
    "edit.copy_path": ("Ctrl+Shift+C",),
    "edit.copy_code": ("Ctrl+Shift+P",),
    "edit.filter": ("Ctrl+F",),
    "edit.goto_path": ("Ctrl+L",),
    "go.back": ("Ctrl+[",),
    "go.forward": ("Ctrl+]",),
    "go.up": ("Ctrl+Up",),
    "go.target": ("Ctrl+Down",),
    "view.sidebar": ("Ctrl+B",),
    "view.inspector": ("Ctrl+I",),
    "view.focus_tree": ("Ctrl+1",),
    "view.focus_center": ("Ctrl+2",),
    "view.focus_inspector": ("Ctrl+3",),
    "view.next_pane": ("F6",),
    "view.prev_pane": ("Shift+F6",),
    "view.collapse_all": ("Ctrl+Alt+Left",),
    "view.theme_cycle": ("Ctrl+Shift+L",),
    "view.theme_system": (),
    "view.theme_light": (),
    "view.theme_dark": (),
    "view.fullscreen": ("Meta+Ctrl+F",),
    "view.debug_overlay": ("Ctrl+Shift+D",),
    "view.tasks": ("Ctrl+Shift+J",),
    "view.memory": ("Ctrl+Shift+M",),
    "view.restart_worker": (),
    "tree.toggle": ("Space",),
    "tree.activate": ("Return", "Enter"),
    "help.about": (),
    # Milestone 3, 6.1
    "data.copy_headers": ("Ctrl+Alt+Shift+C",),
    "data.select_all": ("Ctrl+A",),
    "data.goto_row": ("Ctrl+G",),
    "view.center_data": ("Ctrl+Alt+1",),
    "view.center_summary": ("Ctrl+Alt+0",),
    "data.show_value": ("Ctrl+Alt+V",),
    "data.prev_slice": ("Ctrl+Alt+Up",),
    "data.next_slice": ("Ctrl+Alt+Down",),
    "data.play": ("Ctrl+Alt+P",),
    "data.swap_dims": ("Ctrl+Alt+T",),
    "data.hide_column": ("Ctrl+Shift+H",),
    "data.show_columns": ("Ctrl+Alt+Shift+H",),
    "data.move_column_left": ("Ctrl+Alt+Shift+Left",),
    "data.move_column_right": ("Ctrl+Alt+Shift+Right",),
    "data.widen_column": ("Ctrl+Alt+]",),
    "data.narrow_column": ("Ctrl+Alt+[",),
    "data.fit_column": ("Ctrl+Alt+F",),
    "data.pin_index": ("Ctrl+Alt+I",),
    "data.time_as_number": ("Ctrl+Alt+N",),
    "data.cycle_float": ("Ctrl+Alt+E",),
    "data.cycle_int": ("Ctrl+Alt+X",),
    # the Number Format radios (exempt): Data > Number Format > Float, Decimals, Integers,
    # Thousands Separator
    "data.float_auto": (),
    "data.float_fixed": (),
    "data.float_scientific": (),
    **{f"data.decimals_{n}": () for n in range(18)},
    "data.int_plain": (),
    "data.int_grouped": (),
    "data.int_hex": (),
    "data.sep_comma": (),
    "data.sep_underscore": (),
    "data.sep_space": (),
    "data.sep_apostrophe": (),
    "data.sep_thin_space": (),
}
OTHER: dict[str, tuple[str, ...]] = {
    **MAC,
    "file.close_all": ("Ctrl+Shift+W",),
    "file.refresh": ("F5", "Ctrl+R"),
    "file.reveal": ("Alt+Shift+R",),
    "edit.copy_name": ("Alt+Shift+C",),
    "go.back": ("Alt+Left",),
    "go.forward": ("Alt+Right",),
    "go.up": ("Alt+Up",),
    "view.collapse_all": ("Ctrl+Shift+Left",),
    "view.fullscreen": ("F11",),
    # Milestone 3, 6.1
    "data.copy_headers": ("Alt+Shift+H",),
    "view.center_data": ("Alt+1",),
    "view.center_summary": ("Alt+0",),
    "data.show_value": ("Alt+Shift+V",),
    "data.prev_slice": ("Alt+Shift+Up",),
    "data.next_slice": ("Alt+Shift+Down",),
    "data.play": ("Alt+Shift+P",),
    "data.swap_dims": ("Alt+Shift+T",),
    "data.show_columns": ("Alt+Shift+A",),
    "data.move_column_left": ("Alt+Shift+Left",),
    "data.move_column_right": ("Alt+Shift+Right",),
    "data.widen_column": ("Ctrl+]",),
    "data.narrow_column": ("Ctrl+[",),
    "data.fit_column": ("Alt+Shift+F",),
    "data.pin_index": ("Alt+Shift+I",),
    "data.time_as_number": ("Alt+Shift+N",),
    "data.cycle_float": ("Alt+Shift+E",),
    "data.cycle_int": ("Alt+Shift+X",),
}
#: The 21 actions M3 adds with a shortcut (6.1, without the changed edit.copy/edit.copy_code,
#: the renamed view.focus_center and the exempt radios): what shortcuts_rev.py checked [V7].
M3_SHORTCUT_IDS = (
    "data.goto_row",
    "data.select_all",
    "data.copy_headers",
    "view.center_data",
    "view.center_summary",
    "data.show_value",
    "data.prev_slice",
    "data.next_slice",
    "data.play",
    "data.swap_dims",
    "data.hide_column",
    "data.show_columns",
    "data.fit_column",
    "data.pin_index",
    "data.time_as_number",
    "data.cycle_float",
    "data.cycle_int",
    "data.move_column_left",
    "data.move_column_right",
    "data.widen_column",
    "data.narrow_column",
)
#: The Number Format radio ids of 6.1, in menu order.
FORMAT_IDS = (
    "data.float_auto",
    "data.float_fixed",
    "data.float_scientific",
    *(f"data.decimals_{n}" for n in range(18)),
    "data.int_plain",
    "data.int_grouped",
    "data.int_hex",
    "data.sep_comma",
    "data.sep_underscore",
    "data.sep_space",
    "data.sep_apostrophe",
    "data.sep_thin_space",
)
M2_EXEMPT = {
    "help.about",
    "view.theme_system",
    "view.theme_light",
    "view.theme_dark",
    "view.restart_worker",
}
EXPECTED = {"darwin": MAC, "win32": OTHER, "linux": OTHER}
REVEAL_TEXT = {
    "darwin": "Show in Finder",
    "win32": "Show in Explorer",
    "linux": "Show in File Manager",
}

ROW_KINDS = (
    Kind.FILE,
    Kind.FILE_OPENING,
    Kind.FILE_ERROR,
    Kind.GROUP,
    Kind.DATASET,
    Kind.DATATYPE,
    Kind.SOFT,
    Kind.EXTERNAL,
    Kind.BROKEN,
    Kind.USER_LINK,
    Kind.CYCLE,
    Kind.UNKNOWN,
    Kind.MORE_BEFORE,
    Kind.MORE_AFTER,
)


def portable(seq: str) -> str:
    return QKeySequence(seq).toString(QKeySequence.SequenceFormat.PortableText)


def shortcuts(action: QAction) -> list[str]:
    return [s.toString(QKeySequence.SequenceFormat.PortableText) for s in action.shortcuts()]


def ref_of(kind: Kind, path: str = "/g/x") -> RowRef:
    if kind in (Kind.FILE, Kind.FILE_OPENING, Kind.FILE_ERROR):
        return RowRef(1, "/", kind, 1, -1)
    return RowRef(1, path, kind, 2, 0)


def context(**fields: Any) -> ActionContext:
    base: dict[str, Any] = {
        "selected": None,
        "file_open": False,
        "file_state": None,
        "files": 0,
        "closed_files": 0,
        "tasks": 0,
        "can_back": False,
        "can_forward": False,
        "filtering": False,
        "worker_unavailable": False,
        "text_focus": False,
    }
    base.update(fields)
    return ActionContext(**base)


@pytest.fixture
def host(qtbot: QtBot) -> QMainWindow:
    window = QMainWindow()
    qtbot.addWidget(window)
    return window


@pytest.fixture
def registry_for(host: QMainWindow, icons_theme: Any) -> Iterator[Callable[[str], ActionRegistry]]:
    made: list[ActionRegistry] = []

    def make(platform: str) -> ActionRegistry:
        registry = ActionRegistry(icons_theme.icons, host, platform=platform)
        made.append(registry)
        return registry

    yield make
    for registry in made:
        bar = registry.menu_bar()
        if bar is not None and bar.parent() is None and shiboken6.isValid(bar):
            shiboken6.delete(bar)


def walk_menu(menu: QMenu | QMenuBar) -> Iterator[QAction]:
    """Every action reachable from ``menu`` (submenus entered, separators skipped)."""
    for action in menu.actions():
        if action.isSeparator():
            continue
        sub = action.menu()
        if isinstance(sub, QMenu):
            yield from walk_menu(sub)
        else:
            yield action


# ---------------------------------------------------------------------------------------------
# shortcuts
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("platform", PLATFORMS)
def test_shortcuts_match_section_6(
    registry_for: Callable[[str], ActionRegistry], platform: str
) -> None:
    registry = registry_for(platform)
    expected = EXPECTED[platform]
    assert set(registry.all()) == set(expected) == set(ACTION_IDS)
    for action_id, want in expected.items():
        got = shortcuts(registry.action(action_id))
        assert got == [portable(s) for s in want], action_id
    assert shortcut_table(platform) == expected


@pytest.mark.parametrize("platform", PLATFORMS)
def test_sequences_are_unique_per_platform(
    registry_for: Callable[[str], ActionRegistry], platform: str
) -> None:
    registry = registry_for(platform)
    seen: dict[str, str] = {}
    for action_id, action in registry.all().items():
        for seq in shortcuts(action):
            assert seq not in seen, f"{seq} is used by {seen.get(seq)} and {action_id}"
            seen[seq] = action_id


@pytest.mark.parametrize("platform", PLATFORMS)
def test_every_action_has_a_shortcut_unless_exempt(
    registry_for: Callable[[str], ActionRegistry], platform: str
) -> None:
    registry = registry_for(platform)
    for action_id, action in registry.all().items():
        if action_id in SHORTCUT_EXEMPT:
            assert action.shortcuts() == [], action_id
        else:
            assert action.shortcuts(), action_id
    # M2's five, plus the Number Format radios (M3 6.1, 11.1 #11)
    assert M2_EXEMPT | set(DATA_FORMAT_IDS) == SHORTCUT_EXEMPT
    assert DATA_FORMAT_IDS == FORMAT_IDS
    assert len(DATA_FORMAT_IDS) == 3 + (FLOAT_DECIMALS_MAX + 1) + 3 + len(SEPARATORS) == 29


@pytest.mark.parametrize("platform", PLATFORMS)
def test_reserved_keys_stay_unbound(
    registry_for: Callable[[str], ActionRegistry], platform: str
) -> None:
    """Ctrl/Cmd+K (palette, M5), Cmd+, (Settings, M5); Backspace is deliberately not Back;
    Ctrl+F4, Ctrl+Ins, Alt+Enter and Shift+Backspace are not used. Ctrl/Cmd+G, reserved in M2,
    is Go to Row now (M3 6.1)."""
    registry = registry_for(platform)
    bound = {s for a in registry.all().values() for s in shortcuts(a)}
    for seq in ("Ctrl+K", "Ctrl+,", "Backspace", "Ctrl+F4", "Ctrl+Ins", "Alt+Return"):
        assert portable(seq) not in bound, seq
    assert portable("Shift+Backspace") not in bound
    assert shortcuts(registry.action("data.goto_row")) == [portable("Ctrl+G")]


@pytest.mark.parametrize("platform", PLATFORMS)
def test_contexts_roles_tooltips_and_texts(
    registry_for: Callable[[str], ActionRegistry], platform: str
) -> None:
    registry = registry_for(platform)
    for action_id, action in registry.all().items():
        want_context = (
            Qt.ShortcutContext.WidgetWithChildrenShortcut
            if action_id.startswith("tree.")
            else Qt.ShortcutContext.WindowShortcut
        )
        assert action.shortcutContext() == want_context, action_id
        role = {
            "file.quit": QAction.MenuRole.QuitRole,
            "help.about": QAction.MenuRole.AboutRole,
        }.get(action_id, QAction.MenuRole.NoRole)
        assert action.menuRole() == role, action_id
        assert action.objectName() == action_id
        text = action.text().replace("&", "")
        assert text, action_id
        tip = action.toolTip()
        assert tip.startswith(text), (action_id, tip)
        if action.shortcuts():
            assert tip.endswith(")"), (action_id, tip)
            assert "(" in tip, (action_id, tip)
    assert registry.action("file.reveal").text() == REVEAL_TEXT[platform]
    assert registry.platform == platform


@pytest.mark.skipif(sys.platform != "darwin", reason="native key symbols are a macOS rendering")
def test_mac_menus_show_command_symbols(registry_for: Callable[[str], ActionRegistry]) -> None:
    """The cocoa check of section 9 asks for ⌘[ and ⌘R; the text is the same offscreen."""
    registry = registry_for("darwin")
    native = QKeySequence.SequenceFormat.NativeText
    assert registry.action("go.back").shortcut().toString(native) == "⌘["
    assert registry.action("file.refresh").shortcut().toString(native) == "⌘R"
    assert "⌘[" in registry.action("go.back").toolTip()
    # the Data menu shows ⌥⌘ shortcuts (W3-A2's cocoa check)
    assert registry.action("data.show_value").shortcut().toString(native) == "⌥⌘V"
    assert registry.action("data.widen_column").shortcut().toString(native) == "⌥⌘]"
    assert registry.action("data.copy_headers").shortcut().toString(native) == "⌥⇧⌘C"
    assert registry.action("data.goto_row").toolTip() == "Go to Row… (⌘G)"


# ---------------------------------------------------------------------------------------------
# menus
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("platform", PLATFORMS)
def test_menu_bar_entries_are_registry_actions(
    registry_for: Callable[[str], ActionRegistry], host: QMainWindow, platform: str
) -> None:
    registry = registry_for(platform)
    registry.set_recent(["/data/a.h5", "/data/b & c.h5"])
    bar = registry.build_menu_bar(host)
    if platform == "darwin":
        assert bar.parent() is None  # one parentless, native menu bar [H13]
    else:
        assert bar is host.menuBar()
    assert registry.build_menu_bar(host) is bar
    titles = [a.text().replace("&", "") for a in bar.actions()]
    assert titles == ["File", "Edit", "Go", "View", "Data", "Help"]
    seen: set[str] = set()
    recent = 0
    for action in walk_menu(bar):
        name = action.objectName()
        if name == RECENT_ACTION_NAME:
            recent += 1
            assert action.shortcuts() == []
            continue
        assert name in ACTION_IDS, name
        assert registry.action(name) is action
        if name not in SHORTCUT_EXEMPT:
            assert action.shortcuts(), name
        seen.add(name)
    assert recent == 2
    # Every action except the tree's own is in a menu.
    assert seen == set(ACTION_IDS) - {"tree.toggle", "tree.activate"}


def test_theme_items_are_an_exclusive_radio_group(
    registry_for: Callable[[str], ActionRegistry],
) -> None:
    registry = registry_for(sys.platform)
    ids = ("view.theme_system", "view.theme_light", "view.theme_dark")
    assert [registry.action(i).isChecked() for i in ids] == [True, False, False]
    registry.set_theme_preference("dark")
    assert [registry.action(i).isChecked() for i in ids] == [False, False, True]
    registry.action("view.theme_light").trigger()
    assert [registry.action(i).isChecked() for i in ids] == [False, True, False]
    for action_id in (
        "view.sidebar",
        "view.inspector",
        "view.fullscreen",
        "view.debug_overlay",
        "data.play",
        "data.pin_index",
        "data.time_as_number",
        *DATA_FORMAT_IDS,
    ):
        assert registry.action(action_id).isCheckable(), action_id


def test_recent_items(registry_for: Callable[[str], ActionRegistry], host: QMainWindow) -> None:
    registry = registry_for("linux")
    bar = registry.build_menu_bar(host)
    menu = registry.recent_menu()
    assert menu is not None
    assert not menu.isEnabled()  # empty list: the submenu is disabled, no placeholder entry
    assert menu.actions() == []
    paths = [f"/data/run{i}/file{i}.h5" for i in range(12)]
    registry.set_recent(paths[:10])
    actions = registry.recent_actions()
    assert [a.data() for a in actions] == paths[:10]
    assert menu.isEnabled()
    assert actions[0].text().startswith("&1 file0.h5")
    assert "/data/run0" in actions[0].text()
    opened: list[str] = []
    registry.recentTriggered.connect(opened.append)
    actions[3].trigger()
    assert opened == [paths[3]]
    registry.set_recent([])
    assert not menu.isEnabled()
    assert [a for a in walk_menu(bar) if a.objectName() == RECENT_ACTION_NAME] == []


def test_an_unchanged_recent_list_is_not_rebuilt(
    registry_for: Callable[[str], ActionRegistry], host: QMainWindow
) -> None:
    """The window sets the list twice per opened file; the second call keeps the entries."""
    registry = registry_for("linux")
    registry.build_menu_bar(host)
    paths = [f"/data/f{i}.h5" for i in range(5)]
    registry.set_recent(paths)
    first = registry.recent_actions()
    registry.set_recent(list(paths))
    assert registry.recent_actions() == first
    registry.set_recent(paths[1:])
    assert [a.data() for a in registry.recent_actions()] == paths[1:]
    assert registry.recent_actions()[0] is not first[1]


def test_recent_item_text_escapes_ampersands(
    registry_for: Callable[[str], ActionRegistry], host: QMainWindow
) -> None:
    registry = registry_for("win32")
    registry.build_menu_bar(host)
    registry.set_recent(["/data/R&D/a&b.h5"])
    (action,) = registry.recent_actions()
    assert "a&&b.h5" in action.text()
    assert action.data() == "/data/R&D/a&b.h5"


# ---------------------------------------------------------------------------------------------
# context menu
# ---------------------------------------------------------------------------------------------
CONTEXT_ENTRIES: dict[Kind, list[str]] = {
    Kind.FILE: [
        "tree.toggle",
        "edit.copy_name",
        "edit.copy_path",
        "edit.copy_code",
        "file.refresh",
        "file.reveal",
        "file.close",
        "view.collapse_all",
    ],
    Kind.FILE_OPENING: ["file.close"],
    Kind.FILE_ERROR: ["tree.activate"],
    Kind.GROUP: [
        "tree.toggle",
        "edit.copy_name",
        "edit.copy_path",
        "edit.copy_code",
        "view.collapse_all",
    ],
    Kind.DATASET: ["edit.copy_name", "edit.copy_path", "edit.copy_code", "view.collapse_all"],
    Kind.DATATYPE: ["edit.copy_name", "edit.copy_path", "edit.copy_code", "view.collapse_all"],
    Kind.SOFT: [
        "go.target",
        "edit.copy_name",
        "edit.copy_path",
        "edit.copy_code",
        "view.collapse_all",
    ],
    Kind.EXTERNAL: [
        "go.target",
        "file.open_target",
        "edit.copy_name",
        "edit.copy_path",
        "edit.copy_code",
        "view.collapse_all",
    ],
    Kind.BROKEN: ["edit.copy_name", "edit.copy_path", "edit.copy_code", "view.collapse_all"],
    Kind.USER_LINK: ["edit.copy_name", "edit.copy_path", "edit.copy_code", "view.collapse_all"],
    Kind.CYCLE: ["edit.copy_name", "edit.copy_path", "edit.copy_code", "view.collapse_all"],
    Kind.UNKNOWN: ["edit.copy_name", "edit.copy_path", "edit.copy_code", "view.collapse_all"],
    Kind.MORE_BEFORE: ["tree.activate"],
    Kind.MORE_AFTER: ["tree.activate"],
}


@pytest.mark.parametrize("platform", PLATFORMS)
@pytest.mark.parametrize("kind", ROW_KINDS, ids=lambda k: k.name)
def test_context_menu_entries_per_kind(
    registry_for: Callable[[str], ActionRegistry], host: QMainWindow, platform: str, kind: Kind
) -> None:
    registry = registry_for(platform)
    ref = ref_of(kind)
    registry.update_state(context(selected=ref, file_open=kind != Kind.FILE_OPENING, files=1))
    menu = registry.context_menu(ref, host)
    try:
        actions = list(walk_menu(menu))
        assert [a.objectName() for a in actions] == CONTEXT_ENTRIES[kind]
        for action in actions:
            assert registry.action(action.objectName()) is action
            assert action.shortcuts(), action.objectName()
        assert menu.testAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
    finally:
        shiboken6.delete(menu)


@pytest.mark.parametrize(
    "case",
    [
        (Kind.GROUP, RowState.COLLAPSED, "Expand", "Open", "Close File"),
        (Kind.GROUP, RowState.EXPANDED, "Collapse", "Open", "Close File"),
        (Kind.GROUP, RowState.ERROR, "Expand", "Retry", "Close File"),
        (Kind.FILE, RowState.EXPANDED, "Collapse", "Open", "Close File"),
        (Kind.FILE_ERROR, RowState.ERROR, "Expand", "Retry", "Close File"),
        (Kind.FILE_OPENING, RowState.LOADING, "Collapse", "Open", "Cancel Opening"),
        (Kind.MORE_AFTER, RowState.ACTION, "Expand", "Show Links…", "Close File"),
        (Kind.SOFT, RowState.LEAF, "Expand", "Go to Target", "Close File"),
    ],
)
def test_row_dependent_texts(
    registry_for: Callable[[str], ActionRegistry],
    host: QMainWindow,
    case: tuple[Kind, RowState, str, str, str],
) -> None:
    kind, state, toggle, activate, close = case
    registry = registry_for("linux")
    ref = ref_of(kind)
    registry.update_state(
        context(
            selected=ref,
            file_open=True,
            files=1,
            row_state=state,
            expanded=state in (RowState.EXPANDED, RowState.LOADING),
        )
    )
    assert registry.action("tree.toggle").text() == toggle
    assert registry.action("tree.activate").text() == activate
    assert registry.action("file.close").text() == close
    assert registry.action("tree.activate").toolTip().startswith(activate)
    menu = registry.context_menu(ref, host)
    shiboken6.delete(menu)
    registry.update_state(context())
    assert registry.action("file.close").text() == "Close File"


# ---------------------------------------------------------------------------------------------
# enablement (4.16)
# ---------------------------------------------------------------------------------------------
def expected_enabled(action_id: str, ctx: ActionContext) -> bool:
    """The enablement table of M2 4.16 and M3 4.7, written out again (the test is the arbiter
    of the implementation's table)."""
    sel = ctx.selected
    kind = sel.kind if sel is not None else None
    more = kind in (Kind.MORE_BEFORE, Kind.MORE_AFTER)
    row_of_open = sel is not None and ctx.file_open and not more
    # Milestone 3 (4.7)
    if action_id in (
        "data.goto_row",
        "data.fit_column",
        "data.pin_index",
        "data.move_column_left",
        "data.move_column_right",
        "data.widen_column",
        "data.narrow_column",
    ):
        return ctx.grid_shown
    if action_id == "data.select_all":
        return ctx.grid_focus or ctx.text_focus
    if action_id == "data.copy_headers":
        return ctx.grid_focus and ctx.grid_cells >= 1
    if action_id in ("view.center_data", "view.center_summary"):
        return ctx.dataset_selected
    if action_id == "data.show_value":
        return ctx.grid_value
    if action_id in ("data.prev_slice", "data.next_slice", "data.play"):
        return ctx.grid_sliders
    if action_id == "data.swap_dims":
        return ctx.grid_swappable
    if action_id == "data.hide_column":
        return ctx.grid_columns_visible >= 2
    if action_id == "data.show_columns":
        return ctx.grid_columns_hidden >= 1
    if action_id == "data.time_as_number":
        return ctx.grid_time_column
    if action_id == "edit.copy":  # M2 rule or the grid has focus
        return ctx.text_focus or sel is not None or ctx.grid_focus
    if action_id == "edit.copy_code":  # M2 rule or the Data tab shows a grid
        return row_of_open or ctx.grid_shown
    # Milestone 2 (4.16)
    if action_id == "file.close":
        return sel is not None and (ctx.file_open or kind == Kind.FILE_OPENING)
    if action_id == "file.refresh":
        return sel is not None and ctx.file_open
    if action_id in ("edit.copy_name", "edit.copy_path", "file.reveal"):
        return row_of_open
    if action_id in ("file.close_all", "edit.filter", "edit.goto_path"):
        return ctx.files >= 1
    if action_id == "view.collapse_all":  # the filtered tree ignores it, as tree.toggle
        return ctx.files >= 1 and not ctx.filtering
    if action_id == "file.reopen_closed":
        return ctx.closed_files >= 1
    if action_id == "go.back":
        return ctx.can_back
    if action_id == "go.forward":
        return ctx.can_forward
    if action_id == "go.up":
        return sel is not None and sel.path not in ("", "/")
    if action_id == "go.target":
        return kind in (Kind.SOFT, Kind.EXTERNAL)
    if action_id == "file.open_target":
        return kind == Kind.EXTERNAL
    if action_id == "tree.toggle":
        return kind in (Kind.GROUP, Kind.FILE) and not ctx.filtering
    if action_id == "tree.activate":
        return kind in (
            Kind.FILE_ERROR,
            Kind.MORE_BEFORE,
            Kind.MORE_AFTER,
            Kind.GROUP,
            Kind.FILE,
            Kind.SOFT,
            Kind.EXTERNAL,
            Kind.BROKEN,
        )
    if action_id == "view.tasks":
        return ctx.tasks >= 1
    if action_id == "view.restart_worker":
        return ctx.worker_unavailable
    return True


def context_matrix() -> Iterator[ActionContext]:
    selections: list[RowRef | None] = [
        None,
        *(ref_of(k) for k in ROW_KINDS),
        ref_of(Kind.GROUP, "/"),
    ]
    for sel, file_open, counts, flags in itertools.product(
        selections,
        (False, True),
        ((0, 0, 0), (1, 1, 1), (3, 0, 2)),
        (
            (False, False, False, False, False),
            (True, True, True, True, True),
            (True, False, True, False, False),
        ),
    ):
        files, closed, tasks = counts
        back, forward, filtering, unavailable, text = flags
        yield context(
            selected=sel,
            file_open=file_open and sel is not None,
            file_state="ok" if file_open else None,
            files=files,
            closed_files=closed,
            tasks=tasks,
            can_back=back,
            can_forward=forward,
            filtering=filtering,
            worker_unavailable=unavailable,
            text_focus=text,
        )


def test_enablement_table(registry_for: Callable[[str], ActionRegistry]) -> None:
    registry = registry_for("linux")
    checked = 0
    for ctx in context_matrix():
        registry.update_state(ctx)
        assert registry.context() == ctx
        for action_id, action in registry.all().items():
            assert action.isEnabled() == expected_enabled(action_id, ctx), (action_id, ctx)
            checked += 1
    assert checked > 10_000


GRID_FLAGS = (
    "text_focus",
    "dataset_selected",
    "grid_shown",
    "grid_focus",
    "grid_sliders",
    "grid_playing",
    "grid_swappable",
    "grid_time_column",
    "grid_value",
)


def grid_matrix() -> Iterator[ActionContext]:
    """M3's fields (4.7) over a few tree selections: every field alone, all of them, none of
    them, and 600 seeded random mixes (the full product is 2^9 x 3 x 4 x 3 x 6 contexts)."""
    selections: list[RowRef | None] = [None, ref_of(Kind.DATASET), ref_of(Kind.GROUP)]
    counts = {
        "grid_cells": (0, 1, 100_001, 10**16),
        "grid_columns_visible": (0, 1, 2, 10**6),
        "grid_columns_hidden": (0, 1, 10**6 - 1),
    }
    rng = random.Random(20261105)
    bases: list[dict[str, Any]] = [{}]
    bases += [{flag: True} for flag in GRID_FLAGS]
    bases += [{name: value} for name, values in counts.items() for value in values]
    bases.append({**dict.fromkeys(GRID_FLAGS, True), **{k: v[-1] for k, v in counts.items()}})
    for _ in range(600):
        mix: dict[str, Any] = {flag: rng.random() < 0.5 for flag in GRID_FLAGS}
        mix.update({name: rng.choice(values) for name, values in counts.items()})
        bases.append(mix)
    for i, fields in enumerate(bases):
        sel = selections[i % len(selections)]
        yield context(selected=sel, file_open=sel is not None, files=1, **fields)


def test_enablement_table_of_the_grid_fields(
    registry_for: Callable[[str], ActionRegistry],
) -> None:
    """M3 4.7's additions: grid_shown, grid_focus with grid_cells, text_focus, dataset_selected,
    sliders, swappable, column counts, time column, loaded value; edit.copy and edit.copy_code
    widened; the radios and the cycles always enabled."""
    registry = registry_for("darwin")
    checked = 0
    for ctx in grid_matrix():
        registry.update_state(ctx)
        for action_id, action in registry.all().items():
            assert action.isEnabled() == expected_enabled(action_id, ctx), (action_id, ctx)
            checked += 1
        for action_id in ("data.cycle_float", "data.cycle_int", *DATA_FORMAT_IDS):
            assert registry.action(action_id).isEnabled(), action_id
    assert checked > 50_000
    # the corners, spelled out
    registry.update_state(context())
    assert not registry.action("data.select_all").isEnabled()
    assert not registry.action("edit.copy").isEnabled()
    registry.update_state(context(text_focus=True))  # a read-only text view: ⌘A selects its text
    assert registry.action("data.select_all").isEnabled()
    assert not registry.action("data.copy_headers").isEnabled()
    registry.update_state(context(grid_focus=True, grid_cells=0))
    assert registry.action("edit.copy").isEnabled()
    assert not registry.action("data.copy_headers").isEnabled()
    registry.update_state(context(grid_focus=True, grid_cells=10**16))
    assert registry.action("data.copy_headers").isEnabled()
    registry.update_state(context(grid_shown=True))
    assert registry.action("edit.copy_code").isEnabled()  # no tree row needed on the Data tab
    assert registry.action("data.goto_row").isEnabled()
    assert not registry.action("data.hide_column").isEnabled()  # the last visible column stays
    registry.update_state(context(grid_shown=True, grid_columns_visible=2))
    assert registry.action("data.hide_column").isEnabled()


def test_play_slices_follows_the_context(registry_for: Callable[[str], ActionRegistry]) -> None:
    """``grid_playing`` drives Play Slices' check mark (Play unchecks itself at the last index,
    4.5.1); the others keep what the window set."""
    registry = registry_for("win32")
    play = registry.action("data.play")
    toggled: list[bool] = []
    triggered: list[bool] = []
    play.toggled.connect(toggled.append)
    play.triggered.connect(triggered.append)
    registry.update_state(context(grid_sliders=True, grid_playing=True))
    assert play.isChecked()
    assert play.isEnabled()
    registry.update_state(context(grid_sliders=True, grid_playing=True))
    registry.update_state(context(grid_sliders=True, grid_playing=False))
    assert not play.isChecked()
    assert toggled == [True, False]
    assert triggered == []  # update_state never runs a handler
    times = registry.action("data.time_as_number")
    times.setChecked(True)
    registry.update_state(context(grid_time_column=True))
    assert times.isChecked()
    assert registry.action("data.pin_index").isChecked()  # the default, grid/pin_index = True
    registry.set_index_pinned(False)
    registry.update_state(context(grid_shown=True))
    assert not registry.action("data.pin_index").isChecked()


def test_error_group_row_enables_activate(registry_for: Callable[[str], ActionRegistry]) -> None:
    registry = registry_for("darwin")
    registry.update_state(
        context(selected=ref_of(Kind.CYCLE), file_open=True, files=1, row_state=RowState.ERROR)
    )
    assert registry.action("tree.activate").isEnabled()
    registry.update_state(context(selected=ref_of(Kind.CYCLE), file_open=True, files=1))
    assert not registry.action("tree.activate").isEnabled()


# ---------------------------------------------------------------------------------------------
# Milestone 3: the Data menu, the grid's context menu, the Number Format radios
# ---------------------------------------------------------------------------------------------
def menu_ids(menu: QMenu) -> list[str]:
    """Object names of ``menu``'s entries, ``"-"`` for separators, ``"menu:<name>"`` for
    submenus (not entered)."""
    out: list[str] = []
    for action in menu.actions():
        if action.isSeparator():
            out.append("-")
        elif isinstance(action.menu(), QMenu):
            out.append(f"menu:{cast(QMenu, action.menu()).objectName()}")
        else:
            out.append(action.objectName())
    return out


def submenu(bar: QMenuBar | QMenu, name: str) -> QMenu:
    found = bar.findChild(QMenu, name)
    if found is None:  # macOS: the parentless bar's menus are its own children too
        for action in bar.actions():
            sub = action.menu()
            if isinstance(sub, QMenu) and sub.objectName() == name:
                return sub
    assert isinstance(found, QMenu), name
    return found


@pytest.mark.parametrize("platform", PLATFORMS)
def test_data_menu_follows_section_6_1(
    registry_for: Callable[[str], ActionRegistry], host: QMainWindow, platform: str
) -> None:
    """Data after View: 6.1's entries in the table's order, the Number Format submenu last with
    Float, Decimals, Integers and Thousands Separator; Edit gains Copy with Headers and Select
    All, Go gains Go to Row…, View gains Show Data / Show Summary; Focus Center is renamed."""
    registry = registry_for(platform)
    bar = registry.build_menu_bar(host)
    data = submenu(bar, "menuData")
    assert menu_ids(data) == [
        "data.show_value",
        "-",
        "data.prev_slice",
        "data.next_slice",
        "data.play",
        "data.swap_dims",
        "-",
        "data.hide_column",
        "data.show_columns",
        "data.move_column_left",
        "data.move_column_right",
        "data.widen_column",
        "data.narrow_column",
        "data.fit_column",
        "-",
        "data.pin_index",
        "data.time_as_number",
        "-",
        "data.cycle_float",
        "data.cycle_int",
        "menu:menuNumberFormat",
    ]
    number = submenu(data, "menuNumberFormat")
    assert [a.text() for a in number.actions()] == [
        "&Float",
        "&Decimals",
        "&Integers",
        "Thousands &Separator",
    ]
    radios = [a.objectName() for a in walk_menu(number)]
    assert radios == list(FORMAT_IDS)
    assert menu_ids(submenu(bar, "menuEdit")) == [
        "edit.copy",
        "data.copy_headers",
        "edit.copy_name",
        "edit.copy_path",
        "edit.copy_code",
        "-",
        "data.select_all",
        "-",
        "edit.filter",
        "edit.goto_path",
    ]
    assert menu_ids(submenu(bar, "menuGo"))[-2:] == ["-", "data.goto_row"]
    view = menu_ids(submenu(bar, "menuView"))
    assert view[:7] == [
        "view.sidebar",
        "view.inspector",
        "-",
        "view.center_data",
        "view.center_summary",
        "-",
        "view.focus_tree",
    ]
    texts = {i: registry.action(i).text() for i in ACTION_IDS}
    assert texts["view.focus_center"] == "Focus Center"
    assert texts["data.goto_row"] == "Go to Row…"
    assert texts["data.int_grouped"].replace("&", "") == "Thousands Separators"
    assert texts["data.swap_dims"] == "Swap Row and Column Dimensions"


@pytest.mark.parametrize("platform", PLATFORMS)
def test_grid_context_menu_entries_are_registry_actions(
    registry_for: Callable[[str], ActionRegistry], host: QMainWindow, platform: str
) -> None:
    registry = registry_for(platform)
    expected = {
        "cells": [
            "edit.copy",
            "data.copy_headers",
            "edit.copy_code",
            "data.show_value",
            "-",
            "data.hide_column",
            "data.show_columns",
            "data.move_column_left",
            "data.move_column_right",
            "data.widen_column",
            "data.narrow_column",
            "data.fit_column",
            "data.time_as_number",
            "data.pin_index",
        ],
        "header": list(GRID_COLUMN_ACTION_IDS),
        "index": ["data.select_all", "data.pin_index"],
        "corner": ["data.select_all", "data.pin_index"],
    }
    assert list(GRID_COLUMN_ACTION_IDS) == [
        "data.hide_column",
        "data.show_columns",
        "data.move_column_left",
        "data.move_column_right",
        "data.widen_column",
        "data.narrow_column",
        "data.fit_column",
        "data.time_as_number",
    ]
    for area, want in expected.items():
        menu = registry.grid_context_menu(area, host)  # type: ignore[arg-type]
        try:
            assert menu_ids(menu) == want, area
            assert menu.objectName() == "gridContextMenu"
            assert menu.accessibleName() == "Data grid actions"
            assert menu.testAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
            for action in walk_menu(menu):
                assert registry.action(action.objectName()) is action
                assert action.shortcuts(), action.objectName()  # every entry has a key
        finally:
            shiboken6.delete(menu)
    with pytest.raises(ValueError, match="grid area"):
        registry.grid_context_menu("rows", host)  # type: ignore[arg-type]
    # go.target is not how a reference cell is followed (Return or a click is, 4.4.7)
    assert all("go.target" not in want for want in expected.values())


def test_number_format_radios_and_cycles(
    registry_for: Callable[[str], ActionRegistry],
) -> None:
    registry = registry_for("linux")
    fmt = NumberFormat()
    checked = [i for i in DATA_FORMAT_IDS if registry.action(i).isChecked()]
    assert checked == ["data.float_auto", "data.decimals_6", "data.int_plain", "data.sep_comma"]
    assert list(number_format_radio_ids(fmt)) == checked
    # each radio changes its one part; the four groups are exclusive
    for radio_id in DATA_FORMAT_IDS:
        changed = number_format_for(radio_id, fmt)
        assert sum(getattr(changed, f) != getattr(fmt, f) for f in fmt.__slots__) <= 1, radio_id
        registry.set_number_format(changed)
        assert registry.action(radio_id).isChecked(), radio_id
        assert len([i for i in DATA_FORMAT_IDS if registry.action(i).isChecked()]) == 4
        registry.action(radio_id).trigger()  # a click keeps it checked (radio, not toggle)
        assert registry.action(radio_id).isChecked()
    assert number_format_for("data.decimals_17", fmt).float_decimals == 17
    assert number_format_for("data.decimals_0", fmt).float_decimals == 0
    assert number_format_for("data.int_grouped", fmt).int_mode == "grouped"
    assert number_format_for("data.float_scientific", fmt).float_mode == "scientific"
    for name, char in SEPARATORS.items():
        assert number_format_for(f"data.sep_{name}", fmt).separator == char
        assert f"(1{char}000)" in registry.action(f"data.sep_{name}").text()
    with pytest.raises(KeyError):
        number_format_for("data.cycle_float", fmt)
    # cycles (6.1): auto -> fixed -> scientific -> auto; plain -> grouped -> hex -> plain
    floats: list[str] = [fmt.float_mode]
    current = fmt
    for _ in range(3):
        current = cycled_number_format(current, "float")
        floats.append(current.float_mode)
    assert floats == ["auto", "fixed", "scientific", "auto"]
    assert dataclasses.replace(current, float_mode="auto") == fmt  # nothing else changed
    ints: list[str] = [fmt.int_mode]
    for _ in range(3):
        current = cycled_number_format(current, "int")
        ints.append(current.int_mode)
    assert ints == ["plain", "grouped", "hex", "plain"]
    with pytest.raises(ValueError, match="number kind"):
        cycled_number_format(fmt, "complex")  # type: ignore[arg-type]
    custom = NumberFormat("fixed", 17, "hex", "\u2009")
    registry.set_number_format(custom)
    assert [i for i in DATA_FORMAT_IDS if registry.action(i).isChecked()] == [
        "data.float_fixed",
        "data.decimals_17",
        "data.int_hex",
        "data.sep_thin_space",
    ]
    # a separator no radio has checks nothing new in that group
    assert number_format_radio_ids(dataclasses.replace(custom, separator="|")) == (
        "data.float_fixed",
        "data.decimals_17",
        "data.int_hex",
    )


# ---------------------------------------------------------------------------------------------
# Milestone 3: the shortcut check of shortcuts_rev.py and rule 0.20 [V7][L4]
# ---------------------------------------------------------------------------------------------
# Reserved by the OS (portable notation; macOS Ctrl = ⌘, Meta = ⌃), from shortcuts_rev.py:
# macOS https://support.apple.com/en-us/102650 (with the Zoom keys ⌥⌘8, ⌥⌘=, ⌥⌘-, ⌥⌘\
# enabled on this Mac [V7]), Windows' keyboard shortcuts page, GNOME's shell shortcuts.
MAC_RESERVED = (
    "Ctrl+H", "Ctrl+Alt+H", "Ctrl+M", "Ctrl+Alt+M", "Ctrl+Q", "Ctrl+Tab", "Ctrl+`", "Ctrl+Space",
    "Meta+Space", "Meta+Ctrl+Space", "Ctrl+Alt+D", "Meta+Ctrl+F", "Meta+Ctrl+Q", "Ctrl+Shift+3",
    "Ctrl+Shift+4", "Ctrl+Shift+5", "Ctrl+Alt+Esc", "Ctrl+Shift+/", "Ctrl+,", "Meta+Up",
    "Meta+Down", "Meta+Left", "Meta+Right", "Ctrl+Alt+Space", "Ctrl+Shift+Q", "Meta+Ctrl+D",
    "Meta+F2", "Meta+F3", "Ctrl+Alt+W", "Ctrl+Alt+8", "Ctrl+Alt+=", "Ctrl+Alt+-", "Ctrl+Alt+\\",
)  # fmt: skip
WIN_RESERVED = (
    "Alt+Tab", "Alt+F4", "Ctrl+Esc", "Ctrl+Shift+Esc", "Alt+Space", "Ctrl+Alt+Del", "Alt+Esc",
    "F10", "Shift+F10", "Ctrl+Shift+0",
)  # fmt: skip
LINUX_RESERVED = (
    "Alt+Tab", "Alt+F1", "Alt+F2", "Alt+F4", "Alt+F7", "Alt+F8", "Alt+F10", "Alt+Space",
    "Ctrl+Alt+Left", "Ctrl+Alt+Right", "Ctrl+Alt+Up", "Ctrl+Alt+Down", "Ctrl+Alt+Del",
    "Ctrl+Alt+T", "F10",
)  # fmt: skip
RESERVED = {"darwin": MAC_RESERVED, "win32": WIN_RESERVED, "linux": LINUX_RESERVED}
#: The grid's keys of 6.2 (Shift extends: every one also with Shift), which no menu shortcut
#: may take while the grid has focus (rule 0.20).
_NAV = ("Up", "Down", "Left", "Right", "PgUp", "PgDown", "Home", "End")
GRID_KEYS = (
    *_NAV,
    *(f"Ctrl+{k}" for k in ("Up", "Down", "Left", "Right", "Home", "End")),
    "Space", "Return", "Enter", "Escape", "Tab", ".", ",", "-", "Menu", "F10",
    *(str(d) for d in range(10)),
)  # fmt: skip
#: M2 window sequences among the grid keys, which a focused grid takes over through
#: ShortcutOverride (6.1, [V7]); everything else in the menus is not a grid key.
GRID_OVERRIDES = {
    "darwin": {
        "Ctrl+Up": "go.up",
        "Ctrl+Down": "go.target",
        "Ctrl+Shift+Down": "file.open_target",
    },
    "win32": {
        "Ctrl+Shift+Left": "view.collapse_all",
        "Ctrl+Down": "go.target",
        "Ctrl+Shift+Down": "file.open_target",
    },
}
GRID_OVERRIDES["linux"] = GRID_OVERRIDES["win32"]


def grid_keys() -> set[str]:
    keys = set()
    for key in GRID_KEYS:
        keys.add(portable(key))
        keys.add(
            portable(key.replace("Ctrl+", "Ctrl+Shift+") if "Ctrl+" in key else f"Shift+{key}")
        )
    return keys


def menu_sequences(registry: ActionRegistry) -> dict[str, str]:
    """Portable sequence -> action id of every menu action (``tree.*`` are the tree view's own
    widget shortcuts, not menu entries)."""
    out: dict[str, str] = {}
    for action_id, action in registry.all().items():
        if not action_id.startswith("tree."):
            for seq in shortcuts(action):
                out[seq] = action_id
    return out


@pytest.mark.parametrize("platform", PLATFORMS)
def test_m3_shortcuts_pass_the_os_and_layout_checks(
    registry_for: Callable[[str], ActionRegistry], platform: str
) -> None:
    """shortcuts_rev.py folded in: M3's 21 actions collide with nothing, use no OS-reserved
    sequence, no Ctrl+Alt on Windows (AltGr) and no shifted digit (layout-dependent); the only
    M2 window sequences among the grid's keys are 6.1's override list. 0 problems [V7]."""
    registry = registry_for(platform)
    reserved = {portable(r) for r in RESERVED[platform]}
    problems: list[str] = []
    owners: dict[str, list[str]] = {}
    for action_id, action in registry.all().items():
        for seq in shortcuts(action):
            owners.setdefault(seq, []).append(action_id)
    for action_id in M3_SHORTCUT_IDS:
        seqs = shortcuts(registry.action(action_id))
        assert seqs, action_id
        for seq in seqs:
            if len(owners[seq]) > 1:
                problems.append(f"{action_id} {seq} collides with {owners[seq]}")
            if seq in reserved:
                problems.append(f"{action_id} {seq} is reserved by the OS")
            if platform == "win32" and "Ctrl+Alt" in seq:
                problems.append(f"{action_id} {seq} uses Ctrl+Alt (AltGr on Windows)")
            last = seq.split("+")[-1]
            if "Shift+" in seq and len(last) == 1 and last.isdigit():
                problems.append(f"{action_id} {seq} is a shifted digit")
            if last in ("=", "-") and "Alt" in seq and platform == "darwin":
                problems.append(f"{action_id} {seq} is a Zoom key")
    assert problems == []
    takeovers = {
        seq: action_id for seq, action_id in menu_sequences(registry).items() if seq in grid_keys()
    }
    assert takeovers == {portable(k): v for k, v in GRID_OVERRIDES[platform].items()}
    assert all(i not in M3_SHORTCUT_IDS for i in takeovers.values())  # M3 adds no grid key


class _NoBrowse:
    """The BrowsePort part GridController uses (``check_files`` after a file error)."""

    def check_files(self) -> None:
        return None


@pytest.fixture
def real_grid(qtbot: QtBot, icons_theme: Any) -> Iterator[tuple[QWidget, DataGrid]]:
    """A ``DataGrid`` on the real ``GridController`` over FakeGrid's synthetic 10^10 x 10^6
    int32 matrix, in a host window."""
    budget = MemoryBudget(256 * MiB)
    fake = FakeGrid(budget, delay_ms=None)
    font = data_font()
    metrics = GridMetrics.build(font).cell
    controller = GridController(fake, cast(Any, _NoBrowse()), budget, metrics=metrics)
    host = QWidget()
    layout = QVBoxLayout(host)
    layout.setContentsMargins(0, 0, 0, 0)
    grid = DataGrid(controller, icons_theme.theme, font)
    layout.addWidget(grid)
    host.resize(700, 400)
    host.show()
    qtbot.waitExposed(host)
    fake.add_synthetic(2, "/m", "int32", (10**10, 10**6), chunks=(1024, 1024))
    controller.open(2, "/m")
    assert controller.phase == "ready"
    try:
        yield host, grid
    finally:
        host.close()
        host.deleteLater()
        controller.close()
        fake.close()
        assert budget.used() == 0


def _override_taken(grid: DataGrid, seq: str) -> bool:
    """Whether the focused grid's cells accept the ShortcutOverride of ``seq``."""
    combo = cast(Any, QKeySequence(seq))[0]
    event = QKeyEvent(QEvent.Type.ShortcutOverride, combo.key(), combo.keyboardModifiers())
    event.ignore()
    QApplication.sendEvent(grid.cells, event)
    return event.isAccepted()


@pytest.mark.parametrize("platform", PLATFORMS)
def test_no_plain_or_navigation_key_is_a_menu_shortcut(
    qtbot: QtBot,
    registry_for: Callable[[str], ActionRegistry],
    real_grid: tuple[QWidget, DataGrid],
    platform: str,
) -> None:
    """Rule 0.20 on the real grid: no menu sequence is a plain key; the menu sequences that are
    grid keys are exactly the override list, and the focused grid accepts ShortcutOverride for
    each of them; it accepts it for no other menu sequence, so every Data menu key reaches its
    action while the grid has focus."""
    _host, grid = real_grid
    registry = registry_for(platform)
    sequences = menu_sequences(registry)
    for seq, action_id in sequences.items():
        combo = cast(Any, QKeySequence(seq))[0]
        mods = combo.keyboardModifiers() & ~Qt.KeyboardModifier.KeypadModifier
        plain = mods in (Qt.KeyboardModifier.NoModifier, Qt.KeyboardModifier.ShiftModifier)
        function_key = Qt.Key.Key_F1 <= combo.key() <= Qt.Key.Key_F35
        assert function_key or not plain, f"{action_id} uses the plain key {seq}"
    grid.focus_cells()
    qtbot.waitUntil(grid.cells.hasFocus, timeout=WAIT_MS)
    taken = {seq for seq in sequences if _override_taken(grid, seq)}
    assert taken == {portable(k) for k in GRID_OVERRIDES[platform]}
    for action_id in M3_SHORTCUT_IDS:
        for seq in shortcuts(registry.action(action_id)):
            assert seq not in taken, (action_id, seq)


def test_data_keys_reach_their_actions_while_the_grid_has_focus(
    qtbot: QtBot,
    registry_for: Callable[[str], ActionRegistry],
    real_grid: tuple[QWidget, DataGrid],
) -> None:
    """With the grid focused, ⌥⌘↓ (Next Slice) and ⌥⇧⌘← (Move Column Left) fire their window
    actions, while ⌘↓ stays a grid key (the last row) and go.target does not fire."""
    host, grid = real_grid
    registry = registry_for("darwin")
    fired: dict[str, int] = {}
    for action_id in ("data.next_slice", "data.move_column_left", "go.target"):
        action = registry.action(action_id)
        action.setEnabled(True)
        host.addAction(action)
        action.triggered.connect(lambda *_a, i=action_id: fired.__setitem__(i, fired.get(i, 0) + 1))
    host.activateWindow()
    qtbot.waitUntil(host.isActiveWindow, timeout=WAIT_MS)
    grid.focus_cells()
    qtbot.waitUntil(grid.cells.hasFocus, timeout=WAIT_MS)
    ctrl, alt, shift = (
        Qt.KeyboardModifier.ControlModifier,
        Qt.KeyboardModifier.AltModifier,
        Qt.KeyboardModifier.ShiftModifier,
    )
    qtbot.keyClick(grid.cells, Qt.Key.Key_Down, ctrl | alt)
    qtbot.keyClick(grid.cells, Qt.Key.Key_Left, ctrl | alt | shift)
    assert fired == {"data.next_slice": 1, "data.move_column_left": 1}
    qtbot.keyClick(grid.cells, Qt.Key.Key_Down, ctrl)
    assert "go.target" not in fired
    assert grid.controller.selection.current[0] == 10**10 - 1


# ---------------------------------------------------------------------------------------------
# in the real window
# ---------------------------------------------------------------------------------------------
def activate(qtbot: QtBot, window: QWidget) -> None:
    window.activateWindow()
    qtbot.waitUntil(window.isActiveWindow, timeout=10_000)


def open_zoo(qtbot: QtBot, window: Any, path: Path) -> int:
    window.opener().open_paths([str(path)])
    model = window.model()
    qtbot.waitUntil(
        lambda: bool(model.files()) and model.file_kind(model.files()[0][0]) == Kind.FILE,
        timeout=WAIT_MS,
    )
    file_id: int = model.files()[0][0]
    qtbot.waitUntil(lambda: window.tree_view().current_ref() is not None, timeout=WAIT_MS)
    return file_id


@pytest.mark.parametrize("platform", ["win32", "linux"])
def test_filter_field_keeps_ctrl_shift_left(
    qtbot: QtBot,
    make_main_window: Callable[..., Any],
    ci_fixture_path: Callable[[str], Path],
    platform: str,
) -> None:
    """On Windows/Linux Collapse All is Ctrl+Shift+Left, which is also "select the previous
    word" in a line edit: with the filter field focused the field wins (QLineEdit accepts the
    ShortcutOverride), with the tree focused the action runs."""
    window = make_main_window(platform=platform)
    activate(qtbot, window)
    open_zoo(qtbot, window, ci_fixture_path("zoo.h5"))
    collapse = window.registry.action("view.collapse_all")
    assert collapse.isEnabled()
    fired: list[bool] = []
    collapse.triggered.connect(lambda *_a: fired.append(True))
    field = window.tree_panel().filter_edit
    field.setFocus(Qt.FocusReason.OtherFocusReason)
    qtbot.waitUntil(field.hasFocus, timeout=10_000)
    field.setText("alpha beta")
    field.end(False)
    modifiers = Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier
    qtbot.keyClick(field, Qt.Key.Key_Left, modifiers)
    assert fired == []
    assert field.selectedText() == "beta"
    field.clear()
    view = window.tree_view()
    view.setFocus(Qt.FocusReason.OtherFocusReason)
    qtbot.waitUntil(view.hasFocus, timeout=10_000)
    qtbot.keyClick(view, Qt.Key.Key_Left, modifiers)
    assert fired == [True]


def test_window_shortcuts_reach_their_actions(
    qtbot: QtBot, main_window: Any, ci_fixture_path: Callable[[str], Path]
) -> None:
    """Window-wide shortcuts work whatever menu bar the platform has (the window holds every
    non-tree action); tree shortcuts only while the tree has focus."""
    window = main_window
    activate(qtbot, window)
    open_zoo(qtbot, window, ci_fixture_path("zoo.h5"))
    registry = window.registry
    hits: dict[str, int] = {}
    for action_id in ("view.memory", "tree.toggle"):
        registry.action(action_id).triggered.connect(
            lambda *_a, i=action_id: hits.__setitem__(i, hits.get(i, 0) + 1)
        )
    view = window.tree_view()
    view.setFocus(Qt.FocusReason.OtherFocusReason)
    qtbot.waitUntil(view.hasFocus, timeout=10_000)
    qtbot.keyClick(
        view, Qt.Key.Key_M, Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier
    )
    assert hits.get("view.memory") == 1
    popup = window.status().gauge().details_popup()
    assert popup is not None
    popup.close()
    qtbot.keyClick(view, Qt.Key.Key_Space)
    assert hits.get("tree.toggle") == 1
    field = window.tree_panel().filter_edit
    field.setFocus(Qt.FocusReason.OtherFocusReason)
    qtbot.waitUntil(field.hasFocus, timeout=10_000)
    qtbot.keyClick(field, Qt.Key.Key_Space)
    assert hits.get("tree.toggle") == 1  # Space types a space in the field
    assert field.text() == " "
    for action in registry.window_actions():
        assert action in window.actions()
    for action in registry.tree_actions():
        assert action in view.actions()
        assert action not in window.actions()


@pytest.mark.parametrize("key", ["menu", "shift_f10"])
def test_menu_key_and_shift_f10_open_the_context_menu(
    qtbot: QtBot, main_window: Any, ci_fixture_path: Callable[[str], Path], key: str
) -> None:
    """At the bottom-left of the current row (4.6), with the row's registry actions."""
    window = main_window
    activate(qtbot, window)
    open_zoo(qtbot, window, ci_fixture_path("zoo.h5"))
    view = window.tree_view()
    view.setFocus(Qt.FocusReason.OtherFocusReason)
    qtbot.waitUntil(view.hasFocus, timeout=10_000)
    if key == "menu":
        qtbot.keyClick(view, Qt.Key.Key_Menu)
    else:
        qtbot.keyClick(view, Qt.Key.Key_F10, Qt.KeyboardModifier.ShiftModifier)
    qtbot.waitUntil(lambda: isinstance(QApplication.activePopupWidget(), QMenu), timeout=10_000)
    menu = QApplication.activePopupWidget()
    assert isinstance(menu, QMenu)
    ids = [a.objectName() for a in menu.actions() if not a.isSeparator()]
    assert ids == CONTEXT_ENTRIES[Kind.FILE]
    row = view.visualRect(view.currentIndex())
    anchor = view.viewport().mapToGlobal(row.bottomLeft())
    left = window.screen().availableGeometry().left()  # a popup stays on the screen
    assert abs(menu.pos().x() - max(anchor.x(), left)) <= 2
    assert abs(menu.pos().y() - anchor.y()) <= 2
    menu.close()
