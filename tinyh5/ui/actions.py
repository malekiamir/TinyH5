"""Every command of the main window as one ``QAction`` (contract 4.16, section 6; Milestone 3
contract 4.7 and 6.1). UI thread.

:class:`ActionRegistry` creates the actions, gives each its explicit shortcuts for the platform
it is built for, builds the menu bar, the tree's context menu and the data grid's context menu
from them, and sets which actions are enabled (:meth:`ActionRegistry.update_state`). It holds no
handlers: the main window connects each action's ``triggered`` signal.

* **Shortcuts are explicit per platform** (the ``platform`` argument, ``sys.platform`` by
  default), never ``QKeySequence.StandardKey``: Qt resolves standard keys from the running
  platform plugin, not the OS, so offscreen on macOS Back became Alt+Left and Backspace while
  cocoa gave ⌘[ [C7]. Sequences are Qt portable strings, where ``Ctrl`` is ⌘ on macOS and
  ``Meta`` is the Control key there.
* **Shortcut context**: ``WindowShortcut``, except ``tree.toggle`` and ``tree.activate``
  (``WidgetWithChildrenShortcut``, added to the tree view by the window), so Space and Return
  keep their meaning in text fields, lists and buttons.
* **No plain or navigation key is a menu shortcut** (M3 rule 0.20): Cocoa fires an enabled menu
  item's key equivalent whatever Qt's shortcut context says unless the focus widget accepts
  ``ShortcutOverride`` [L4]. The grid's keys (arrows, Home/End, Page keys, Space, Return, ``.``,
  ``,``, digits, Ctrl/⌘+arrows/Home/End) are handled by the grid itself; the four M2 window
  sequences among them (``go.up``, ``go.target``, ``file.open_target``, ``view.collapse_all``)
  are taken over by a focused grid through ``ShortcutOverride`` [V7].
* **Menu roles**: ``NoRole`` everywhere except Quit (``QuitRole``) and About (``AboutRole``):
  the default ``TextHeuristicRole`` moves items whose text looks like "Settings…", "Quit" or
  "About" on macOS [H13].
* **Menu bar**: File, Edit, Go, View, Data, Help. On macOS one parentless ``QMenuBar(None)``,
  which cocoa makes the native menu bar and which survives while no window is open [H13];
  elsewhere ``window.menuBar()``.
* Every entry of every menu and of both context menus is a registry action (the "Open Recent"
  items are the one generated family, exempt from shortcuts like the :data:`SHORTCUT_EXEMPT`
  ids: M2's five and the Number Format radios, :data:`DATA_FORMAT_IDS`, reached like the theme
  radios through the menu bar, ⌃F2 on macOS and Alt mnemonics elsewhere).
* **Checked states**: the theme radios follow :meth:`ActionRegistry.set_theme_preference`, the
  Number Format radios :meth:`ActionRegistry.set_number_format`, Pin Index Column
  :meth:`ActionRegistry.set_index_pinned`, Play Slices ``ActionContext.grid_playing``; the window
  sets Show Times as Numbers for the current column (``action(...).setChecked``), as it sets the
  panel toggles.
"""

from __future__ import annotations

import dataclasses
import logging
import os
import sys
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Final, Literal

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtGui import QAction, QActionGroup, QKeySequence
from PySide6.QtWidgets import QMainWindow, QMenu, QMenuBar, QWidget

from tinyh5.services.cells import SEPARATORS, FloatMode, IntMode, NumberFormat
from tinyh5.services.describe import display_text
from tinyh5.services.settings import DEFAULT_PIN_INDEX, FLOAT_DECIMALS_MAX
from tinyh5.services.types import Kind
from tinyh5.ui.theme.icons import IconSet
from tinyh5.ui.tree.model import RowRef, RowState

__all__ = [
    "ACTION_IDS",
    "DATA_FORMAT_IDS",
    "GRID_COLUMN_ACTION_IDS",
    "RECENT_ACTION_NAME",
    "SHORTCUT_EXEMPT",
    "ActionContext",
    "ActionRegistry",
    "GridArea",
    "Preference",
    "cycled_number_format",
    "number_format_for",
    "number_format_radio_ids",
    "shortcut_table",
]

log = logging.getLogger(__name__)

type Preference = Literal["system", "light", "dark"]
#: Where a data grid context menu was asked for (``DataGrid.contextMenuRequested``).
type GridArea = Literal["cells", "header", "index", "corner"]
_GRID_AREAS: Final = ("cells", "header", "index", "corner")

# --------------------------------------------------------------------------- Number Format
#: (action id, float mode, menu text) of the Data > Number Format > Float radios.
_FLOAT_RADIOS: Final[tuple[tuple[str, FloatMode, str], ...]] = (
    ("data.float_auto", "auto", "&Automatic"),
    ("data.float_fixed", "fixed", "&Fixed"),
    ("data.float_scientific", "scientific", "&Scientific"),
)
#: (action id, decimals, menu text) of the Decimals radios: 0..17.
_DECIMAL_RADIOS: Final[tuple[tuple[str, int, str], ...]] = tuple(
    (f"data.decimals_{n}", n, f"&{n}" if n < 10 else str(n)) for n in range(FLOAT_DECIMALS_MAX + 1)
)
#: (action id, integer mode, menu text) of the Integers radios.
_INT_RADIOS: Final[tuple[tuple[str, IntMode, str], ...]] = (
    ("data.int_plain", "plain", "&Plain"),
    ("data.int_grouped", "grouped", "&Thousands Separators"),
    ("data.int_hex", "hex", "&Hexadecimal"),
)
_SEPARATOR_TEXTS: Final[dict[str, str]] = {
    "comma": "&Comma",
    "underscore": "&Underscore",
    "space": "&Space",
    "apostrophe": "&Apostrophe",
    "thin_space": "T&hin Space",
}
#: (action id, separator character, menu text) of the Thousands Separator radios; the text
#: shows the separator in "1,000".
_SEPARATOR_RADIOS: Final[tuple[tuple[str, str, str], ...]] = tuple(
    (f"data.sep_{name}", char, f"{_SEPARATOR_TEXTS[name]} (1{char}000)")
    for name, char in SEPARATORS.items()
)
#: The Number Format radio ids (Milestone 3 contract 6.1), all exempt from shortcuts.
DATA_FORMAT_IDS: Final[tuple[str, ...]] = (
    *(r[0] for r in _FLOAT_RADIOS),
    *(r[0] for r in _DECIMAL_RADIOS),
    *(r[0] for r in _INT_RADIOS),
    *(r[0] for r in _SEPARATOR_RADIOS),
)
#: The cycles of ``data.cycle_float`` and ``data.cycle_int`` (6.1).
_FLOAT_CYCLE: Final[tuple[FloatMode, ...]] = ("auto", "fixed", "scientific")
_INT_CYCLE: Final[tuple[IntMode, ...]] = ("plain", "grouped", "hex")


def number_format_for(action_id: str, current: NumberFormat) -> NumberFormat:
    """The format a Number Format radio sets: ``current`` with the radio's one part replaced.
    ``KeyError`` for an id that is not in :data:`DATA_FORMAT_IDS`."""
    for radio_id, mode, _text in _FLOAT_RADIOS:
        if radio_id == action_id:
            return dataclasses.replace(current, float_mode=mode)
    for radio_id, decimals, _text in _DECIMAL_RADIOS:
        if radio_id == action_id:
            return dataclasses.replace(current, float_decimals=decimals)
    for radio_id, int_mode, _text in _INT_RADIOS:
        if radio_id == action_id:
            return dataclasses.replace(current, int_mode=int_mode)
    for radio_id, char, _text in _SEPARATOR_RADIOS:
        if radio_id == action_id:
            return dataclasses.replace(current, separator=char)
    raise KeyError(action_id)


def cycled_number_format(current: NumberFormat, which: Literal["float", "int"]) -> NumberFormat:
    """``data.cycle_float`` (auto → fixed → scientific → auto) or ``data.cycle_int`` (plain →
    grouped → hex → plain) applied to ``current`` (contract 6.1). A mode outside the cycle
    starts it again."""
    if which == "float":
        f = current.float_mode
        i = (_FLOAT_CYCLE.index(f) + 1) % len(_FLOAT_CYCLE) if f in _FLOAT_CYCLE else 0
        return dataclasses.replace(current, float_mode=_FLOAT_CYCLE[i])
    if which == "int":
        m = current.int_mode
        i = (_INT_CYCLE.index(m) + 1) % len(_INT_CYCLE) if m in _INT_CYCLE else 0
        return dataclasses.replace(current, int_mode=_INT_CYCLE[i])
    raise ValueError(f"unknown number kind {which!r}")


def number_format_radio_ids(fmt: NumberFormat) -> tuple[str, ...]:
    """The radio ids that show ``fmt`` (float, decimals, integers, separator); a part with a
    value no radio has (an unknown separator character) is left out."""
    ids: list[str] = []
    for group, value in (
        (_FLOAT_RADIOS, fmt.float_mode),
        (_DECIMAL_RADIOS, fmt.float_decimals),
        (_INT_RADIOS, fmt.int_mode),
        (_SEPARATOR_RADIOS, fmt.separator),
    ):
        for radio_id, radio_value, _text in group:
            if radio_value == value:
                ids.append(radio_id)
                break
    return tuple(ids)


# --------------------------------------------------------------------------- shortcuts
#: Actions without a shortcut (contract 4.16; M3 6.1): reached through the menu (⌃F2 menu-bar
#: access on macOS, Alt mnemonics elsewhere), the status-bar button or the platform convention.
SHORTCUT_EXEMPT: Final = frozenset(
    {
        "help.about",
        "view.theme_system",
        "view.theme_light",
        "view.theme_dark",
        "view.restart_worker",
    }
) | frozenset(DATA_FORMAT_IDS)
#: ``objectName`` of the generated "Open Recent" items (their ``data()`` is the path).
RECENT_ACTION_NAME: Final = "file.recent"
#: The column entries of the grid's context menu (cells and header), in menu order.
GRID_COLUMN_ACTION_IDS: Final = (
    "data.hide_column",
    "data.show_columns",
    "data.move_column_left",
    "data.move_column_right",
    "data.widen_column",
    "data.narrow_column",
    "data.fit_column",
    "data.time_as_number",
)

_MORE: Final = frozenset({Kind.MORE_BEFORE, Kind.MORE_AFTER})
_LINKS: Final = frozenset({Kind.SOFT, Kind.EXTERNAL, Kind.BROKEN})
_TARGETS: Final = frozenset({Kind.SOFT, Kind.EXTERNAL})
_TOGGLES: Final = frozenset({Kind.GROUP, Kind.FILE})
_FILE_ROWS: Final = frozenset({Kind.FILE, Kind.FILE_OPENING, Kind.FILE_ERROR})


@dataclass(frozen=True, slots=True)
class ActionContext:
    """What the enablement rules look at (contract 4.16; M3 4.7). M2's fields keep their
    order; ``row_state`` and ``expanded`` and every Milestone 3 field are additive, with
    defaults."""

    selected: RowRef | None  #: current tree row (None: nothing selected)
    file_open: bool  #: the selected row's file is open (not opening, not failed)
    file_state: Literal["ok", "changed", "gone", "unreachable"] | None
    files: int  #: open or opening files
    closed_files: int  #: entries in the reopen list
    tasks: int  #: visible background tasks
    can_back: bool
    can_forward: bool
    filtering: bool
    worker_unavailable: bool
    #: a QLineEdit, QPlainTextEdit, QTextEdit or selectable QLabel has focus (M3 4.7)
    text_focus: bool = False
    row_state: RowState | None = None
    expanded: bool = False
    dataset_selected: bool = False  #: the selected row is a dataset (Data | Summary shown)
    grid_shown: bool = False  #: the Data tab shows an opened grid
    grid_focus: bool = False  #: focus is on a part of the grid (cells, header, index, ...)
    grid_cells: int = 0  #: cells Copy would copy (Selection64.copy_cells; 0: none)
    grid_sliders: bool = False  #: the shown dataset has a slice slider
    grid_playing: bool = False  #: Play Slices is running
    grid_swappable: bool = False  #: non-compound with ndim >= 2
    grid_columns_visible: int = 0
    grid_columns_hidden: int = 0
    grid_time_column: bool = False  #: the current column is a time column (or shown as numbers)
    grid_value: bool = False  #: the current cell is loaded (Show Full Value works on it)


EMPTY_CONTEXT: Final = ActionContext(
    None, False, None, 0, 0, 0, False, False, False, False, False, None, False
)


@dataclass(frozen=True, slots=True)
class _Spec:
    action_id: str
    text: str
    mac: tuple[str, ...]
    other: tuple[str, ...]
    icon: str | None = None
    checkable: bool = False
    tree: bool = False
    role: QAction.MenuRole = QAction.MenuRole.NoRole


_R = QAction.MenuRole

# Section 6 (M2) and 6.1 (M3), row by row, in menu order. ``mac`` is used for darwin, ``other``
# for win32 and Linux.
_SPECS: Final[tuple[_Spec, ...]] = (
    _Spec("file.open", "Open...", ("Ctrl+O",), ("Ctrl+O",), "open"),
    _Spec("file.open_sample", "Open Sample File", ("Ctrl+Shift+O",), ("Ctrl+Shift+O",), "file"),
    _Spec("file.reopen_closed", "Reopen Closed File", ("Ctrl+Shift+T",), ("Ctrl+Shift+T",)),
    _Spec("file.close", "Close File", ("Ctrl+W",), ("Ctrl+W",), "close"),
    _Spec("file.close_all", "Close All Files", ("Ctrl+Alt+W",), ("Ctrl+Shift+W",)),
    _Spec("file.refresh", "Refresh File", ("Ctrl+R",), ("F5", "Ctrl+R"), "refresh"),
    _Spec(
        "file.open_target",
        "Open Target File",
        ("Ctrl+Shift+Down",),
        ("Ctrl+Shift+Down",),
        "external_link",
    ),
    _Spec("file.reveal", "Show in File Manager", ("Ctrl+Alt+R",), ("Alt+Shift+R",)),
    _Spec("file.quit", "Quit TinyH5", ("Ctrl+Q",), ("Ctrl+Q",), role=_R.QuitRole),
    _Spec("edit.copy", "Copy", ("Ctrl+C",), ("Ctrl+C",), "copy"),
    _Spec("data.copy_headers", "Copy with Headers", ("Ctrl+Alt+Shift+C",), ("Alt+Shift+H",)),
    _Spec("edit.copy_name", "Copy Name", ("Ctrl+Alt+C",), ("Alt+Shift+C",)),
    _Spec("edit.copy_path", "Copy Path", ("Ctrl+Shift+C",), ("Ctrl+Shift+C",)),
    _Spec("edit.copy_code", "Copy as Code", ("Ctrl+Shift+P",), ("Ctrl+Shift+P",), "code"),
    _Spec("data.select_all", "Select All", ("Ctrl+A",), ("Ctrl+A",)),
    _Spec("edit.filter", "Filter Tree", ("Ctrl+F",), ("Ctrl+F",), "filter"),
    _Spec("edit.goto_path", "Go to Path...", ("Ctrl+L",), ("Ctrl+L",), "search"),
    _Spec("go.back", "Back", ("Ctrl+[",), ("Alt+Left",), "back"),
    _Spec("go.forward", "Forward", ("Ctrl+]",), ("Alt+Right",), "forward"),
    _Spec("go.up", "Enclosing Group", ("Ctrl+Up",), ("Alt+Up",), "up"),
    _Spec("go.target", "Go to Target", ("Ctrl+Down",), ("Ctrl+Down",), "soft_link"),
    _Spec("data.goto_row", "Go to Row…", ("Ctrl+G",), ("Ctrl+G",)),
    _Spec(
        "view.sidebar", "Toggle Sidebar", ("Ctrl+B",), ("Ctrl+B",), "sidebar_left", checkable=True
    ),
    _Spec(
        "view.inspector",
        "Toggle Inspector",
        ("Ctrl+I",),
        ("Ctrl+I",),
        "sidebar_right",
        checkable=True,
    ),
    _Spec("view.center_data", "Show Data", ("Ctrl+Alt+1",), ("Alt+1",)),
    _Spec("view.center_summary", "Show Summary", ("Ctrl+Alt+0",), ("Alt+0",)),
    _Spec("view.focus_tree", "Focus Tree", ("Ctrl+1",), ("Ctrl+1",)),
    _Spec("view.focus_center", "Focus Center", ("Ctrl+2",), ("Ctrl+2",)),
    _Spec("view.focus_inspector", "Focus Inspector", ("Ctrl+3",), ("Ctrl+3",)),
    _Spec("view.next_pane", "Next Pane", ("F6",), ("F6",)),
    _Spec("view.prev_pane", "Previous Pane", ("Shift+F6",), ("Shift+F6",)),
    _Spec("view.collapse_all", "Collapse All", ("Ctrl+Alt+Left",), ("Ctrl+Shift+Left",)),
    _Spec("view.theme_cycle", "Cycle Theme", ("Ctrl+Shift+L",), ("Ctrl+Shift+L",), "theme"),
    _Spec("view.theme_system", "System", (), (), checkable=True),
    _Spec("view.theme_light", "Light", (), (), checkable=True),
    _Spec("view.theme_dark", "Dark", (), (), checkable=True),
    _Spec("view.fullscreen", "Full Screen", ("Meta+Ctrl+F",), ("F11",), checkable=True),
    _Spec("view.debug_overlay", "Debug Overlay", ("Ctrl+Shift+D",), ("Ctrl+Shift+D",), None, True),
    _Spec(
        "view.tasks",
        "Show Background Tasks",
        ("Ctrl+Shift+J",),
        ("Ctrl+Shift+J",),
        "activity",
    ),
    _Spec("view.memory", "Show Memory Details", ("Ctrl+Shift+M",), ("Ctrl+Shift+M",)),
    _Spec("view.restart_worker", "Restart Background Worker", (), (), "refresh"),
    _Spec("data.show_value", "Show Full Value", ("Ctrl+Alt+V",), ("Alt+Shift+V",)),
    _Spec("data.prev_slice", "Previous Slice", ("Ctrl+Alt+Up",), ("Alt+Shift+Up",)),
    _Spec("data.next_slice", "Next Slice", ("Ctrl+Alt+Down",), ("Alt+Shift+Down",)),
    _Spec("data.play", "Play Slices", ("Ctrl+Alt+P",), ("Alt+Shift+P",), checkable=True),
    _Spec("data.swap_dims", "Swap Row and Column Dimensions", ("Ctrl+Alt+T",), ("Alt+Shift+T",)),
    _Spec("data.hide_column", "Hide Column", ("Ctrl+Shift+H",), ("Ctrl+Shift+H",)),
    _Spec("data.show_columns", "Show All Columns", ("Ctrl+Alt+Shift+H",), ("Alt+Shift+A",)),
    _Spec(
        "data.move_column_left",
        "Move Column Left",
        ("Ctrl+Alt+Shift+Left",),
        ("Alt+Shift+Left",),
    ),
    _Spec(
        "data.move_column_right",
        "Move Column Right",
        ("Ctrl+Alt+Shift+Right",),
        ("Alt+Shift+Right",),
    ),
    _Spec("data.widen_column", "Widen Column", ("Ctrl+Alt+]",), ("Ctrl+]",)),
    _Spec("data.narrow_column", "Narrow Column", ("Ctrl+Alt+[",), ("Ctrl+[",)),
    _Spec("data.fit_column", "Fit Column Width", ("Ctrl+Alt+F",), ("Alt+Shift+F",)),
    _Spec("data.pin_index", "Pin Index Column", ("Ctrl+Alt+I",), ("Alt+Shift+I",), checkable=True),
    _Spec(
        "data.time_as_number",
        "Show Times as Numbers",
        ("Ctrl+Alt+N",),
        ("Alt+Shift+N",),
        checkable=True,
    ),
    _Spec("data.cycle_float", "Cycle Float Format", ("Ctrl+Alt+E",), ("Alt+Shift+E",)),
    _Spec("data.cycle_int", "Cycle Integer Format", ("Ctrl+Alt+X",), ("Alt+Shift+X",)),
    *(
        _Spec(radio_id, text, (), (), checkable=True)
        for group in (_FLOAT_RADIOS, _DECIMAL_RADIOS, _INT_RADIOS, _SEPARATOR_RADIOS)
        for radio_id, _value, text in group
    ),
    _Spec("tree.toggle", "Expand", ("Space",), ("Space",), tree=True),
    _Spec("tree.activate", "Open", ("Return", "Enter"), ("Return", "Enter"), tree=True),
    _Spec("help.about", "About TinyH5", (), (), role=_R.AboutRole),
)

#: Every action id, in menu order (contract 4.16).
ACTION_IDS: Final = tuple(s.action_id for s in _SPECS)

_REVEAL_TEXT: Final = {"darwin": "Show in Finder", "win32": "Show in Explorer"}

_THEME_IDS: Final[dict[Preference, str]] = {
    "system": "view.theme_system",
    "light": "view.theme_light",
    "dark": "view.theme_dark",
}

# Enablement table (4.16; M3 4.7): ids not listed here are always enabled.
_ROW_OF_OPEN_FILE: Final = ("edit.copy_name", "edit.copy_path", "file.reveal")
_NEEDS_FILES: Final = ("file.close_all", "edit.filter", "edit.goto_path")
_NEEDS_GRID: Final = (
    "data.goto_row",
    "data.fit_column",
    "data.pin_index",
    "data.move_column_left",
    "data.move_column_right",
    "data.widen_column",
    "data.narrow_column",
)
_NEEDS_SLIDERS: Final = ("data.prev_slice", "data.next_slice", "data.play")


def _is_mac(platform: str) -> bool:
    return platform == "darwin"


def shortcut_table(platform: str) -> dict[str, tuple[str, ...]]:
    """Section 6 (and M3 6.1) for ``platform``: action id -> portable sequences (empty for
    exempt ids)."""
    mac = _is_mac(platform)
    return {s.action_id: (s.mac if mac else s.other) for s in _SPECS}


def _escape(text: str) -> str:
    """Menu text with ``&`` shown literally (no mnemonic)."""
    return text.replace("&", "&&")


def _recent_text(index: int, path: str) -> str:
    name = os.path.basename(path) or path
    folder = os.path.dirname(path)
    shown = display_text(f"{name} — {folder}" if folder else name, keep_lines=False)
    prefix = f"&{index + 1} " if index < 9 else ""
    return prefix + _escape(shown)


class ActionRegistry(QObject):
    """The actions, menus and enablement of the main window (UI thread).

    ``recentTriggered(path)`` is emitted when an "Open Recent" item is chosen."""

    recentTriggered = Signal(str)  # noqa: N815

    def __init__(self, icons: IconSet, parent: QObject, *, platform: str = sys.platform) -> None:
        super().__init__(parent)
        self._icons = icons
        self._platform = platform
        self._actions: dict[str, QAction] = {}
        self._menubar: QMenuBar | None = None
        self._recent_menu: QMenu | None = None
        self._recent: list[str] = []
        self._recent_actions: list[QAction] = []
        self._recent_built = False  #: the submenu shows ``_recent``
        self._context: ActionContext = EMPTY_CONTEXT
        table = shortcut_table(platform)
        for spec in _SPECS:
            action = QAction(spec.text, parent)
            action.setObjectName(spec.action_id)
            action.setData(spec.action_id)
            if spec.action_id == "file.reveal":
                action.setText(_REVEAL_TEXT.get(platform, spec.text))
            if spec.icon is not None:
                action.setIcon(icons.icon(spec.icon))
            action.setCheckable(spec.checkable)
            action.setShortcuts([QKeySequence(s) for s in table[spec.action_id]])
            action.setShortcutContext(
                Qt.ShortcutContext.WidgetWithChildrenShortcut
                if spec.tree
                else Qt.ShortcutContext.WindowShortcut
            )
            action.setMenuRole(spec.role)
            action.setIconVisibleInMenu(False)
            self._actions[spec.action_id] = action
            self._sync_tip(action)
        self._theme_group = self._radio_group(_THEME_IDS.values())
        self._actions["view.theme_system"].setChecked(True)
        self._format_groups = [
            self._radio_group(r[0] for r in group)
            for group in (_FLOAT_RADIOS, _DECIMAL_RADIOS, _INT_RADIOS, _SEPARATOR_RADIOS)
        ]
        self.set_number_format(NumberFormat())
        self.set_index_pinned(DEFAULT_PIN_INDEX)
        self.update_state(EMPTY_CONTEXT)

    def _radio_group(self, action_ids: Iterable[str]) -> QActionGroup:
        group = QActionGroup(self)
        group.setExclusive(True)
        for action_id in action_ids:
            group.addAction(self._actions[action_id])
        return group

    # ------------------------------------------------------------------ access
    @property
    def platform(self) -> str:
        return self._platform

    def action(self, action_id: str) -> QAction:
        """The action ``action_id`` (``KeyError`` for an unknown id)."""
        return self._actions[action_id]

    def all(self) -> dict[str, QAction]:
        """Every registry action by id (a copy of the mapping; the actions are shared)."""
        return dict(self._actions)

    def window_actions(self) -> list[QAction]:
        """The actions the window adds to itself (every action except ``tree.*``), so their
        ``WindowShortcut`` works whatever menu bar the platform has."""
        return [a for i, a in self._actions.items() if not i.startswith("tree.")]

    def tree_actions(self) -> list[QAction]:
        """``tree.toggle`` and ``tree.activate`` (added to the tree view)."""
        return [self._actions["tree.toggle"], self._actions["tree.activate"]]

    def recent_actions(self) -> list[QAction]:
        return list(self._recent_actions)

    def recent_menu(self) -> QMenu | None:
        return self._recent_menu

    def menu_bar(self) -> QMenuBar | None:
        """The menu bar :meth:`build_menu_bar` made (``None`` before)."""
        return self._menubar

    # ------------------------------------------------------------------ menus
    def build_menu_bar(self, window: QMainWindow) -> QMenuBar:
        """File, Edit, Go, View (Theme submenu), Data (Number Format submenu) and Help. macOS: a
        parentless ``QMenuBar`` (native, survives without a window) [H13]; elsewhere
        ``window.menuBar()``."""
        if self._menubar is not None:
            return self._menubar
        bar = QMenuBar(None) if _is_mac(self._platform) else window.menuBar()
        bar.setObjectName("menuBar")
        bar.setAccessibleName("Menu bar")
        a = self._actions

        file_menu = bar.addMenu("&File")
        file_menu.setObjectName("menuFile")
        file_menu.addAction(a["file.open"])
        recent = file_menu.addMenu("Open &Recent")
        recent.setObjectName("menuRecent")
        self._recent_menu = recent
        file_menu.addAction(a["file.open_sample"])
        file_menu.addAction(a["file.reopen_closed"])
        file_menu.addSeparator()
        for action_id in ("file.close", "file.close_all", "file.refresh"):
            file_menu.addAction(a[action_id])
        file_menu.addSeparator()
        file_menu.addAction(a["file.open_target"])
        file_menu.addAction(a["file.reveal"])
        file_menu.addSeparator()
        file_menu.addAction(a["file.quit"])

        edit_menu = bar.addMenu("&Edit")
        edit_menu.setObjectName("menuEdit")
        for action_id in (
            "edit.copy",
            "data.copy_headers",
            "edit.copy_name",
            "edit.copy_path",
            "edit.copy_code",
        ):
            edit_menu.addAction(a[action_id])
        edit_menu.addSeparator()
        edit_menu.addAction(a["data.select_all"])
        edit_menu.addSeparator()
        edit_menu.addAction(a["edit.filter"])
        edit_menu.addAction(a["edit.goto_path"])

        go_menu = bar.addMenu("&Go")
        go_menu.setObjectName("menuGo")
        for action_id in ("go.back", "go.forward", "go.up", "go.target"):
            go_menu.addAction(a[action_id])
        go_menu.addSeparator()
        go_menu.addAction(a["data.goto_row"])

        view_menu = bar.addMenu("&View")
        view_menu.setObjectName("menuView")
        view_menu.addAction(a["view.sidebar"])
        view_menu.addAction(a["view.inspector"])
        view_menu.addSeparator()
        view_menu.addAction(a["view.center_data"])
        view_menu.addAction(a["view.center_summary"])
        view_menu.addSeparator()
        for action_id in (
            "view.focus_tree",
            "view.focus_center",
            "view.focus_inspector",
            "view.next_pane",
            "view.prev_pane",
        ):
            view_menu.addAction(a[action_id])
        view_menu.addSeparator()
        view_menu.addAction(a["view.collapse_all"])
        view_menu.addSeparator()
        theme_menu = view_menu.addMenu("&Theme")
        theme_menu.setObjectName("menuTheme")
        theme_menu.addAction(a["view.theme_cycle"])
        theme_menu.addSeparator()
        for action_id in _THEME_IDS.values():
            theme_menu.addAction(a[action_id])
        view_menu.addAction(a["view.fullscreen"])
        view_menu.addSeparator()
        for action_id in ("view.tasks", "view.memory", "view.debug_overlay"):
            view_menu.addAction(a[action_id])
        view_menu.addAction(a["view.restart_worker"])

        self._build_data_menu(bar.addMenu("&Data"))

        help_menu = bar.addMenu("&Help")
        help_menu.setObjectName("menuHelp")
        help_menu.addAction(a["help.about"])

        self._menubar = bar
        self._rebuild_recent()
        return bar

    def _build_data_menu(self, data_menu: QMenu) -> None:
        """M3 6.1's Data entries in the table's order, the Number Format submenu last."""
        a = self._actions
        data_menu.setObjectName("menuData")
        data_menu.addAction(a["data.show_value"])
        data_menu.addSeparator()
        for action_id in ("data.prev_slice", "data.next_slice", "data.play", "data.swap_dims"):
            data_menu.addAction(a[action_id])
        data_menu.addSeparator()
        for action_id in GRID_COLUMN_ACTION_IDS[:-1]:  # Show Times as Numbers follows the pin
            data_menu.addAction(a[action_id])
        data_menu.addSeparator()
        data_menu.addAction(a["data.pin_index"])
        data_menu.addAction(a["data.time_as_number"])
        data_menu.addSeparator()
        data_menu.addAction(a["data.cycle_float"])
        data_menu.addAction(a["data.cycle_int"])
        number_menu = data_menu.addMenu("&Number Format")
        number_menu.setObjectName("menuNumberFormat")
        for title, name, group in (
            ("&Float", "menuFloatFormat", _FLOAT_RADIOS),
            ("&Decimals", "menuDecimals", _DECIMAL_RADIOS),
            ("&Integers", "menuIntFormat", _INT_RADIOS),
            ("Thousands &Separator", "menuThousandsSeparator", _SEPARATOR_RADIOS),
        ):
            sub = number_menu.addMenu(title)
            sub.setObjectName(name)
            for radio_id, _value, _text in group:
                sub.addAction(a[radio_id])

    def context_menu(self, ref: RowRef, parent: QWidget) -> QMenu:
        """The tree's context menu for ``ref`` (contract 4.6), registry actions only. The
        caller shows it with ``popup()`` (never ``exec()``); it deletes itself when closed.
        Texts that depend on the row (Expand/Collapse, Retry, Show Links…, Cancel Opening)
        follow the last :meth:`update_state` when it described this row."""
        menu = QMenu(parent)
        menu.setObjectName("treeContextMenu")
        menu.setAccessibleName("Tree actions")
        menu.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        ctx = self._context if self._context.selected == ref else None
        row_state = ctx.row_state if ctx is not None else None
        expanded = ctx.expanded if ctx is not None else False
        self._apply_row_texts(ref, row_state, expanded)
        a = self._actions
        kind = ref.kind
        copies = (a["edit.copy_name"], a["edit.copy_path"], a["edit.copy_code"])
        if kind in _MORE:
            menu.addAction(a["tree.activate"])
            return menu
        if kind == Kind.FILE_OPENING:
            menu.addAction(a["file.close"])
            return menu
        if kind == Kind.FILE_ERROR:  # the file is not open: only Retry acts on it
            menu.addAction(a["tree.activate"])
            return menu
        if kind == Kind.GROUP and row_state == RowState.ERROR:
            menu.addAction(a["tree.activate"])
            menu.addSeparator()
        if kind in _TOGGLES:
            menu.addAction(a["tree.toggle"])
            menu.addSeparator()
        if kind in (Kind.SOFT, Kind.EXTERNAL):
            menu.addAction(a["go.target"])
            if kind == Kind.EXTERNAL:
                menu.addAction(a["file.open_target"])
            menu.addSeparator()
        for action in copies:
            menu.addAction(action)
        if kind == Kind.FILE:
            menu.addSeparator()
            menu.addAction(a["file.refresh"])
            menu.addAction(a["file.reveal"])
            menu.addAction(a["file.close"])
        menu.addSeparator()
        menu.addAction(a["view.collapse_all"])
        return menu

    def grid_context_menu(self, area: GridArea, parent: QWidget) -> QMenu:
        """The data grid's context menu for a right-click (or Menu / Shift+F10) on ``area``
        (M3 4.7), registry actions only: cells: Copy, Copy with Headers, Copy as Code, Show Full
        Value, then the column entries and Pin Index Column; header: the column entries (Hide
        Column … Show Times as Numbers); index or corner: Select All and Pin Index Column. The
        grid has made the clicked cell current first (4.4.7), so the entries act on it; their
        enabled states follow the last :meth:`update_state`. The caller shows the menu with
        ``popup()`` (never ``exec()``); it deletes itself when closed. ``ValueError`` for an
        unknown area."""
        if area not in _GRID_AREAS:
            raise ValueError(f"unknown grid area {area!r}")
        menu = QMenu(parent)
        menu.setObjectName("gridContextMenu")
        menu.setAccessibleName("Data grid actions")
        menu.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        a = self._actions
        if area == "cells":
            for action_id in ("edit.copy", "data.copy_headers", "edit.copy_code"):
                menu.addAction(a[action_id])
            menu.addAction(a["data.show_value"])
            menu.addSeparator()
            for action_id in GRID_COLUMN_ACTION_IDS:
                menu.addAction(a[action_id])
            menu.addAction(a["data.pin_index"])
        elif area == "header":
            for action_id in GRID_COLUMN_ACTION_IDS:
                menu.addAction(a[action_id])
        else:  # index, corner
            menu.addAction(a["data.select_all"])
            menu.addAction(a["data.pin_index"])
        return menu

    def set_recent(self, paths: Sequence[str]) -> None:
        """The "Open Recent" submenu entries (most recent first); the submenu is disabled
        while the list is empty. An unchanged list is not rebuilt (the window sets it twice per
        opened file: 0.5 ms per rebuild of ten entries)."""
        recent = [str(p) for p in paths]
        if self._recent_built and recent == self._recent:
            return
        self._recent = recent
        self._rebuild_recent()

    def set_theme_preference(self, pref: Preference) -> None:
        """Check the theme radio item of ``pref``."""
        action_id = _THEME_IDS.get(pref)
        if action_id is not None:
            self._actions[action_id].setChecked(True)

    def set_number_format(self, fmt: NumberFormat) -> None:
        """Check the Number Format radios that show ``fmt`` (the window calls it at start with
        the persisted format, and after a radio or a Cycle action changed it). Emits no
        ``triggered``."""
        for action_id in number_format_radio_ids(fmt):
            self._actions[action_id].setChecked(True)

    def set_index_pinned(self, pinned: bool) -> None:
        """Check or uncheck Pin Index Column (the persisted ``grid/pin_index``)."""
        self._actions["data.pin_index"].setChecked(bool(pinned))

    # ------------------------------------------------------------------ enablement
    def update_state(self, ctx: ActionContext) -> None:
        """Enable each action by the table of contract 4.16 and M3 4.7 (Collapse All also only
        while not filtering), set the row-dependent texts and Play Slices' checked state."""
        self._context = ctx
        sel = ctx.selected
        kind = sel.kind if sel is not None else None
        a = self._actions
        row_of_open = sel is not None and ctx.file_open and kind not in _MORE
        enabled: dict[str, bool] = {
            "file.close": sel is not None and (ctx.file_open or kind == Kind.FILE_OPENING),
            "file.refresh": sel is not None and ctx.file_open,
            "edit.copy": ctx.text_focus or sel is not None or ctx.grid_focus,
            "edit.copy_code": row_of_open or ctx.grid_shown,
            "file.reopen_closed": ctx.closed_files >= 1,
            "go.back": ctx.can_back,
            "go.forward": ctx.can_forward,
            "go.up": sel is not None and sel.path not in ("", "/"),
            "go.target": kind in _TARGETS,
            "file.open_target": kind == Kind.EXTERNAL,
            "tree.toggle": kind in _TOGGLES and not ctx.filtering,
            "tree.activate": kind is not None
            and (
                kind in _MORE
                or kind == Kind.FILE_ERROR
                or kind in _TOGGLES
                or kind in _LINKS
                or ctx.row_state == RowState.ERROR
            ),
            "view.tasks": ctx.tasks >= 1,
            "view.restart_worker": ctx.worker_unavailable,
            # Milestone 3 (4.7)
            "data.select_all": ctx.grid_focus or ctx.text_focus,
            "data.copy_headers": ctx.grid_focus and ctx.grid_cells >= 1,
            "view.center_data": ctx.dataset_selected,
            "view.center_summary": ctx.dataset_selected,
            "data.show_value": ctx.grid_value,
            "data.swap_dims": ctx.grid_swappable,
            "data.hide_column": ctx.grid_columns_visible >= 2,
            "data.show_columns": ctx.grid_columns_hidden >= 1,
            "data.time_as_number": ctx.grid_time_column,
        }
        for action_id in _ROW_OF_OPEN_FILE:
            enabled[action_id] = row_of_open
        for action_id in _NEEDS_FILES:
            enabled[action_id] = ctx.files >= 1
        for action_id in _NEEDS_GRID:
            enabled[action_id] = ctx.grid_shown
        for action_id in _NEEDS_SLIDERS:
            enabled[action_id] = ctx.grid_sliders
        # The filtered tree shows matches only and ignores Collapse All, as it ignores Expand /
        # Collapse: enabled only when it can act (product decision; 4.16 says files >= 1).
        enabled["view.collapse_all"] = ctx.files >= 1 and not ctx.filtering
        for action_id, action in a.items():
            action.setEnabled(enabled.get(action_id, True))
        play = a["data.play"]
        if play.isChecked() != ctx.grid_playing:
            play.setChecked(ctx.grid_playing)
        if sel is not None:
            self._apply_row_texts(sel, ctx.row_state, ctx.expanded)
        else:
            self._set_text("file.close", "Close File")
            self._set_text("tree.toggle", "Expand")
            self._set_text("tree.activate", "Open")

    def context(self) -> ActionContext:
        """The context of the last :meth:`update_state`."""
        return self._context

    # ------------------------------------------------------------------ internals
    def _apply_row_texts(self, ref: RowRef, row_state: RowState | None, expanded: bool) -> None:
        kind = ref.kind
        self._set_text(
            "file.close", "Cancel Opening" if kind == Kind.FILE_OPENING else "Close File"
        )
        self._set_text(
            "tree.toggle",
            "Collapse"
            if expanded or row_state in (RowState.EXPANDED, RowState.LOADING)
            else "Expand",
        )
        if kind == Kind.FILE_ERROR or row_state == RowState.ERROR:
            activate = "Retry"
        elif kind in _MORE:
            activate = "Show Links…"
        elif kind in _LINKS:
            activate = "Go to Target"
        else:
            activate = "Open"
        self._set_text("tree.activate", activate)

    def _set_text(self, action_id: str, text: str) -> None:
        action = self._actions[action_id]
        if action.text() != text:
            action.setText(text)
            self._sync_tip(action)

    def _sync_tip(self, action: QAction) -> None:
        """Tooltip and status tip "Text (Shortcut)" (contract 4.16)."""
        text = action.text().replace("&&", "\0").replace("&", "").replace("\0", "&")
        shortcut = action.shortcut()
        if shortcut.isEmpty():
            tip = text
        else:
            native = self._platform == sys.platform
            fmt = (
                QKeySequence.SequenceFormat.NativeText
                if native
                else QKeySequence.SequenceFormat.PortableText
            )
            tip = f"{text} ({shortcut.toString(fmt)})"
        action.setToolTip(tip)
        action.setStatusTip(tip)

    def _rebuild_recent(self) -> None:
        menu = self._recent_menu
        for action in self._recent_actions:
            if menu is not None:
                menu.removeAction(action)
            action.deleteLater()
        self._recent_actions = []
        if menu is None:
            return
        for i, path in enumerate(self._recent):
            action = QAction(_recent_text(i, path), menu)
            action.setObjectName(RECENT_ACTION_NAME)
            action.setData(path)
            action.setMenuRole(QAction.MenuRole.NoRole)
            action.setToolTip(display_text(path, keep_lines=False))
            action.setStatusTip(display_text(path, keep_lines=False))
            action.triggered.connect(self._on_recent)
            menu.addAction(action)
            self._recent_actions.append(action)
        menu.setEnabled(bool(self._recent))
        menu.menuAction().setEnabled(bool(self._recent))
        self._recent_built = True

    def _on_recent(self) -> None:
        try:
            action = self.sender()
            if isinstance(action, QAction):
                path = action.data()
                if isinstance(path, str) and path:
                    self.recentTriggered.emit(path)
        except Exception:
            log.exception("opening a recent file from the menu failed")
