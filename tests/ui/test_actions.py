"""ActionRegistry (contract 4.16, section 6, 8.2 "test_actions.py"): the shortcut table per
platform argument (independent of the Qt platform plugin [C7]), unique sequences, every menu and
context-menu entry is a registry action with a shortcut unless exempt, menu roles, shortcut
contexts, the enablement table over a matrix of contexts, the context menu entries per row kind
(moved here from test_tree_view, wave-2 notes), the recent-file items, and the filter field
keeping Ctrl+Shift+Left (word selection) on Windows/Linux instead of Collapse All."""

from __future__ import annotations

import itertools
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
import shiboken6
from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import QApplication, QMainWindow, QMenu, QMenuBar, QWidget
from pytestqt.qtbot import QtBot

from tinyh5.services.types import Kind
from tinyh5.ui.actions import (
    ACTION_IDS,
    RECENT_ACTION_NAME,
    SHORTCUT_EXEMPT,
    ActionContext,
    ActionRegistry,
    shortcut_table,
)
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
    assert {
        "help.about",
        "view.theme_system",
        "view.theme_light",
        "view.theme_dark",
        "view.restart_worker",
    } == SHORTCUT_EXEMPT


@pytest.mark.parametrize("platform", PLATFORMS)
def test_reserved_keys_stay_unbound(
    registry_for: Callable[[str], ActionRegistry], platform: str
) -> None:
    """Ctrl/Cmd+K (palette, M5), Ctrl/Cmd+G (go to row, M3), Cmd+, (Settings, M5); Backspace is
    deliberately not Back; Ctrl+F4, Ctrl+Ins, Alt+Enter and Shift+Backspace are not used."""
    registry = registry_for(platform)
    bound = {s for a in registry.all().values() for s in shortcuts(a)}
    for seq in ("Ctrl+K", "Ctrl+G", "Ctrl+,", "Backspace", "Ctrl+F4", "Ctrl+Ins", "Alt+Return"):
        assert portable(seq) not in bound, seq
    assert portable("Shift+Backspace") not in bound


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
    assert titles == ["File", "Edit", "Go", "View", "Help"]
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
    for action_id in ("view.sidebar", "view.inspector", "view.fullscreen", "view.debug_overlay"):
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
    sel = ctx.selected
    kind = sel.kind if sel is not None else None
    more = kind in (Kind.MORE_BEFORE, Kind.MORE_AFTER)
    if action_id == "file.close":
        return sel is not None and (ctx.file_open or kind == Kind.FILE_OPENING)
    if action_id == "file.refresh":
        return sel is not None and ctx.file_open
    if action_id in ("edit.copy_name", "edit.copy_path", "edit.copy_code", "file.reveal"):
        return sel is not None and ctx.file_open and not more
    if action_id == "edit.copy":
        return ctx.text_focus or sel is not None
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


def test_error_group_row_enables_activate(registry_for: Callable[[str], ActionRegistry]) -> None:
    registry = registry_for("darwin")
    registry.update_state(
        context(selected=ref_of(Kind.CYCLE), file_open=True, files=1, row_state=RowState.ERROR)
    )
    assert registry.action("tree.activate").isEnabled()
    registry.update_state(context(selected=ref_of(Kind.CYCLE), file_open=True, files=1))
    assert not registry.action("tree.activate").isEnabled()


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
