"""Milestone 5b gate 3 (a): window cross tests (contract 4.5 #6, 3.3-3.5, 3.9, 6.3, rules 64-65).

The real ``MainWindow`` on the real services (``search_window``: thread-mode I/O, the spawned
worker, every 5b service) is driven the way a user drives it, and each test tries to break a seam
between W3-A's window, W3-B's table views and the wave-2 widgets:

* **Group routing.** Every pandas key of ``pandas_store.h5`` (found with h5py, the nested
  ``meta`` key included) routes to its table target, and no text the window shows names a target
  with its NUL; a quick run of selections ends on the last one whatever inspects arrive late; an
  image after a table offers its Image tab again (W3-B's open issue); a refresh and a close keep
  the routing right; search results and palette picks of a key open its table; Copy, Copy Path
  and Copy as Code name the group.
* **The palette from focused text fields** other than the tree filter (W3-A's test): the search
  field, Go to Row, a slice field, the breadcrumb's path editor; Escape gives the focus back to
  the field with its text, and a command run from the palette acts on the field that had it.
* **The search pane** in the window: a search of the selection's file among two, closing the
  other file and then the searched one; ⇧⌘F with the sidebar hidden.
* **Settings** through the dialog's own widgets on the live window (prefetch, number formats,
  theme, budget), a new window reading the stored prefetch, and settings changed elsewhere while
  the dialog is open (rule 71 / 3.5.1: the dialog follows them).
* **Shutdown during a search** of a 100,000-link old-style group: the services stopped under a
  live window, and the window closed mid-walk; both in time, silent afterwards.
* **6.3 on the real window**: the always-on actions in every state, Search Whole File and the
  Copy row with ``search_focus`` / ``search_selection``.
* **Plot, Plot Selected, Use as X on table targets**: every key with rows, an X chosen on one
  table never leaks into another, the 0-row table offers nothing, Show Row in Data of a table's
  point; no NUL in any ``ScanSpec``, ``PlotRequest``, ``StatsRequest`` or scan-type worker
  request (rule 65).
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QGuiApplication
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QAbstractButton,
    QAbstractSpinBox,
    QApplication,
    QCheckBox,
    QComboBox,
    QLabel,
    QLineEdit,
    QRadioButton,
    QSpinBox,
    QTabBar,
    QWidget,
)
from pytestqt.qtbot import QtBot

from tinyh5.core.adapters import TABLE_SEP, table_target

pytestmark = pytest.mark.gui

WAIT_MS = 30_000
FIXED = "/fixed"
TABLE = "/table"
BLOCKS = "/variants/blocks_table"
TZ = "/variants/tz_fixed"
EMPTY = "/variants/empty_fixed"
#: Links of the old-style group of the shutdown store (about 0.4 s of walk in the child).
STORE_LINKS = 100_000


# ---------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------
def trigger(window: Any, action_id: str) -> None:
    action = window.registry.action(action_id)
    assert action.isEnabled(), action_id
    action.trigger()


def wait_enabled(qtbot: QtBot, window: Any, action_id: str, enabled: bool = True) -> None:
    action = window.registry.action(action_id)
    qtbot.waitUntil(lambda: action.isEnabled() == enabled, timeout=WAIT_MS)


def focus_on(qtbot: QtBot, widget: QWidget) -> None:
    widget.setFocus(Qt.FocusReason.OtherFocusReason)
    qtbot.waitUntil(widget.hasFocus, timeout=10_000)


def wait_current(qtbot: QtBot, window: Any, file_id: int, path: str) -> None:
    def there() -> bool:
        ref = window.tree_view().current_ref()
        return ref is not None and (ref.file_id, ref.path) == (file_id, path)

    qtbot.waitUntil(there, timeout=WAIT_MS)


def clipboard_text() -> str:
    clipboard = QGuiApplication.clipboard()
    assert clipboard is not None
    return clipboard.text()


def pandas_keys(path: Path) -> list[str]:
    """Every group of ``path`` with a ``pandas_type`` attribute (h5py, attributes only)."""
    keys: list[str] = []

    def visit(name: str, obj: object) -> None:
        if isinstance(obj, h5py.Group) and "pandas_type" in obj.attrs:
            keys.append("/" + name)

    with h5py.File(path, "r") as f:
        f.visititems(visit)
    return sorted(keys)


def nul_strings(value: object, where: str = "", depth: int = 0) -> list[str]:
    """Every str or bytes holding a NUL inside ``value`` (dataclasses, containers, partials)."""
    import dataclasses as dc
    import functools as ft

    if depth > 12:
        return []
    if isinstance(value, str):
        return [f"{where}={value!r}"] if "\x00" in value else []
    if isinstance(value, bytes):
        return [f"{where}={value!r}"] if b"\x00" in value else []
    if isinstance(value, np.ndarray):
        return []
    found: list[str] = []
    if isinstance(value, ft.partial):
        found += nul_strings(value.args, f"{where}.args", depth + 1)
        found += nul_strings(value.keywords, f"{where}.keywords", depth + 1)
    elif dc.is_dataclass(value) and not isinstance(value, type):
        for f in dc.fields(value):
            found += nul_strings(getattr(value, f.name, None), f"{where}.{f.name}", depth + 1)
    elif isinstance(value, dict):
        for k, v in value.items():
            found += nul_strings(k, f"{where}[key]", depth + 1)
            found += nul_strings(v, f"{where}[{k!r}]", depth + 1)
    elif isinstance(value, tuple | list | frozenset | set):
        for i, v in enumerate(value):
            found += nul_strings(v, f"{where}[{i}]", depth + 1)
    return found


def shown_texts(window: QWidget) -> list[tuple[str, str]]:
    """``(widget, text)`` of every text the window shows or announces: titles, labels, buttons,
    line edits, tab bars, tooltips and accessible names of every visible widget."""
    out: list[tuple[str, str]] = [("window title", window.windowTitle())]
    for widget in window.findChildren(QWidget):
        if not widget.isVisible():
            continue
        name = f"{type(widget).__name__}#{widget.objectName()}"
        texts = [widget.toolTip(), widget.accessibleName(), widget.accessibleDescription()]
        if isinstance(widget, (QLabel, QAbstractButton)):
            texts.append(widget.text())
        elif isinstance(widget, QLineEdit):
            texts += [widget.text(), widget.placeholderText()]
        elif isinstance(widget, QTabBar):
            texts += [widget.tabText(i) for i in range(widget.count())]
            texts += [widget.tabToolTip(i) for i in range(widget.count())]
        out += [(name, t) for t in texts if t]
    return out


def nul_texts(window: QWidget) -> list[tuple[str, str]]:
    return [(where, text) for where, text in shown_texts(window) if TABLE_SEP in text]


def logical_of(controller: Any, name: str) -> int:
    names = [spec.name for spec in controller.columns]
    assert name in names, names
    return names.index(name)


def current_column(qtbot: QtBot, panel: Any, logical: int) -> None:
    """Make ``logical`` the current column of row 0 and focus the cells."""
    from tinyh5.services.goto import GotoTarget

    c = panel.controller
    c.goto(GotoTarget(0, logical))
    qtbot.waitUntil(lambda: c.selection.current == (0, logical), timeout=WAIT_MS)
    focus_on(qtbot, panel.grid.cells)


def wait_plot_settled(sw: Any, file_id: int, path: str) -> None:
    """The Plot tab shows ``path`` settled: a plot phase of ``PLOT_SETTLED``, or the panel's
    "Nothing to plot" state (a table whose columns hold nothing to plot stays ``idle``)."""
    from tests.ui.conftest import PLOT_SETTLED

    w, panel = sw.window, sw.plot_panel
    c = panel.controller
    sw.qtbot.waitUntil(
        lambda: w.center().page() == "plot" and panel.current() == (file_id, path),
        timeout=WAIT_MS,
    )
    sw.qtbot.waitUntil(
        lambda: (
            (c.phase in PLOT_SETTLED or panel.state.state() == "empty") and not panel.sync_pending()
        ),
        timeout=WAIT_MS,
    )


class Spies:
    """Everything a table must never reach (rule 65): ``ScanSpec``s built in this process,
    ``PlotService.open`` and ``StatsService.request`` requests, scan-type worker requests."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, services: Any) -> None:
        from tinyh5.services.plot_types import ScanSpec
        from tinyh5.services.worker_protocol import WOp

        self.scans: list[object] = []
        self.requests: list[object] = []
        self.worker: list[tuple[str, object]] = []
        real_post_init = ScanSpec.__post_init__

        def recording_post_init(spec: ScanSpec) -> None:
            real_post_init(spec)
            self.scans.append(spec)

        monkeypatch.setattr(ScanSpec, "__post_init__", recording_post_init)
        for service, name in ((services.plot, "open"), (services.stats, "request")):
            real = getattr(service, name)

            def record(request: object, *a: Any, _real: Any = real, **k: Any) -> Any:
                self.requests.append(request)
                return _real(request, *a, **k)

            monkeypatch.setattr(service, name, record)
        watched = {WOp.SCAN, WOp.M4_RANGE, WOp.IMAGE_OVERVIEW, WOp.IMAGE_REGION}
        worker = services.worker
        real_submit = worker.submit

        def submit(op: Any, *a: Any, **k: Any) -> Any:
            if op in watched:
                self.worker.append((str(op), (a, k)))
            return real_submit(op, *a, **k)

        monkeypatch.setattr(worker, "submit", submit)

    def bad(self) -> list[str]:
        return (
            nul_strings(self.scans, "ScanSpec")
            + nul_strings(self.requests, "request")
            + nul_strings([args for _, args in self.worker], "worker")
        )


def write_store(path: Path, links: int = STORE_LINKS) -> None:
    """``/d`` and the old-style (symbol table) group ``/g`` holding ``links`` hard links to it."""
    with h5py.File(path, "w") as f:  # libver earliest: an old-style group
        f.create_dataset("d", data=np.zeros(1, np.int8))
        gid = f.create_group("g").id
        target = b"/d"
        for i in range(links):
            gid.links.create_hard(b"n%07d" % i, f.id, target)


@pytest.fixture(scope="module")
def store(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    path = tmp_path_factory.mktemp("g3a-store") / "store.h5"
    write_store(path)
    yield path
    path.unlink(missing_ok=True)


# ---------------------------------------------------------------------------------------------
# group routing
# ---------------------------------------------------------------------------------------------
def test_every_pandas_key_routes_to_its_table_and_no_text_shows_a_nul(
    search_window: Any, ci_fixture_path: Any
) -> None:
    """4.5 #6, rule 64: every group with ``pandas_type`` (the nested categorical ``meta`` key
    too) whose inspected NodeInfo has ``table_kind`` shows its table target on Data | Plot |
    Summary (never Image); one without shows its summary. The tree, breadcrumb and history keep
    the group's path, and no visible text, tooltip or accessible name of the window carries the
    NUL of a target, on Data and on Summary."""
    sw = search_window
    w, qtbot = sw.window, sw.qtbot
    path = ci_fixture_path("pandas_store.h5")
    keys = pandas_keys(path)
    assert len(keys) == 13, keys  # the categorical's nested meta key included
    fid = sw.open(path)
    tables = 0
    for key in keys:
        sw.go(fid, key)
        qtbot.waitUntil(
            lambda key=key: (
                w.inspector().current() == (fid, key) and w.inspector().info() is not None
            ),
            timeout=WAIT_MS,
        )
        info = w.inspector().info()
        if info.table_kind is None:
            qtbot.waitUntil(lambda: w.center().page() == "summary", timeout=WAIT_MS)
            assert w.table_shown() is None, key
            continue
        tables += 1
        sw.wait_shown(fid, table_target(key), settle=False)
        assert w.table_shown() == (fid, key)
        assert w.center_tabs().tabs() == ("data", "plot", "summary"), key
        ref = w.tree_view().current_ref()
        assert ref is not None, key
        assert ref.path == key, (key, ref)
        assert w.breadcrumb().location() == (fid, key)
        location = w.navigation().location()
        assert location is not None
        assert location.path == key
        assert not w.registry.action("view.center_image").isEnabled(), key
        bad = nul_texts(w)
        assert bad == [], (key, bad)
    assert tables >= 12, tables
    # the Summary tab of a table (its group's summary) names no target either
    sw.go(fid, BLOCKS)
    qtbot.waitUntil(lambda: w.table_shown() == (fid, BLOCKS), timeout=WAIT_MS)
    trigger(w, "view.center_summary")
    qtbot.waitUntil(lambda: w.center().page() == "summary", timeout=WAIT_MS)
    qtbot.wait(300)  # the summary's cards (one more inspect of the target)
    assert nul_texts(w) == []
    trigger(w, "view.center_data")


def test_the_latest_selection_wins_over_late_inspects(search_window: Any) -> None:
    """4.5 #6: selections made faster than the groups' inspects return (keys never inspected
    before) end on the last one: a raw dataset after three keys shows its own grid, never a
    table that arrives late; a non-key group after keys shows its summary."""
    sw = search_window
    w, qtbot = sw.window, sw.qtbot
    fid = sw.open("pandas_store.h5")
    nav = w.navigation()
    for path in (FIXED, TABLE, "/series", TZ, f"{FIXED}/axis1"):
        nav.go(fid, path)
    wait_current(qtbot, w, fid, f"{FIXED}/axis1")
    sw.wait_shown(fid, f"{FIXED}/axis1")
    qtbot.wait(600)  # every late inspect of the keys has arrived
    assert w.table_shown() is None
    assert w.grid_panel().current() == (fid, f"{FIXED}/axis1")
    assert w.center().page() == "data"
    # keys, then a group that is not one: its summary stays
    for path in ("/multi", BLOCKS, "/variants/series_table", "/variants"):
        nav.go(fid, path)
    wait_current(qtbot, w, fid, "/variants")
    qtbot.waitUntil(lambda: w.inspector().current() == (fid, "/variants"), timeout=WAIT_MS)
    qtbot.wait(600)
    assert w.table_shown() is None
    assert w.center().page() == "summary"
    assert not w.center_tabs().isVisible()
    # and a key selected last shows its table
    for path in ("/variants", "/multi"):
        nav.go(fid, path)
    qtbot.waitUntil(lambda: w.table_shown() == (fid, "/multi"), timeout=WAIT_MS)
    sw.wait_shown(fid, table_target("/multi"))


def test_an_image_after_a_table_offers_its_image_tab_again(
    search_window: Any, settings: Any
) -> None:
    """4.5 #5-#6 (W3-B's open issue: a table's tabs keep Image hidden until the window asks for
    a dataset's tabs): with the Image tab remembered, a table shows Data, and the next image
    dataset (inspected before or not) shows its Image tab again; back and forth."""
    sw = search_window
    w, qtbot = sw.window, sw.qtbot
    settings.set_dataset_tab("image")
    store = sw.open("pandas_store.h5")
    zoo = sw.open("zoo.h5")
    sw.table(store, FIXED)
    assert w.center_tabs().tabs() == ("data", "plot", "summary")
    sw.go(zoo, "/images/gray")
    sw.wait_image(zoo, "/images/gray")
    assert "image" in w.center_tabs().tabs()
    assert w.center_tabs().tab() == "image"
    sw.go(store, TABLE)
    qtbot.waitUntil(lambda: w.table_shown() == (store, TABLE), timeout=WAIT_MS)
    sw.wait_shown(store, table_target(TABLE), settle=False)
    assert "image" not in w.center_tabs().tabs()
    assert settings.dataset_tab() == "image"
    sw.go(zoo, "/images/rgb")  # never inspected: Data until its NodeInfo says image
    sw.wait_image(zoo, "/images/rgb")
    assert "image" in w.center_tabs().tabs()
    sw.go(zoo, "/images/gray")  # inspected before: Image at once
    sw.wait_image(zoo, "/images/gray")


def test_a_table_survives_a_refresh_and_goes_with_its_file(search_window: Any) -> None:
    """3.6.4, 4.5 #6: File > Refresh while a table is shown brings the same table back (the
    history's entry is the group); closing the file leaves no table, tab bar or target behind,
    and nothing names the NUL."""
    sw = search_window
    w, qtbot = sw.window, sw.qtbot
    fid = sw.open("pandas_store.h5")
    sw.table(fid, TABLE)
    focus_on(qtbot, w.tree_view())
    trigger(w, "file.refresh")
    qtbot.waitUntil(
        lambda: (
            w.table_shown() == (fid, TABLE)
            and w.grid_panel().current() == (fid, table_target(TABLE))
            and w.grid_panel().controller.phase == "ready"
        ),
        timeout=WAIT_MS,
    )
    ref = w.tree_view().current_ref()
    assert ref is not None
    assert ref.path == TABLE
    assert nul_texts(w) == []
    trigger(w, "file.close")
    qtbot.waitUntil(lambda: not w.model().files(), timeout=WAIT_MS)
    qtbot.waitUntil(lambda: w.center().page() == "welcome", timeout=WAIT_MS)
    assert w.table_shown() is None
    assert not w.center_tabs().isVisible()
    assert nul_texts(w) == []


def test_search_results_and_palette_picks_of_a_key_open_its_table(search_window: Any) -> None:
    """3.3 #8, 3.4 #5, 4.5 #6: Return on a search result that is a pandas key selects it in
    the tree and shows its table while the focus stays in the results list; a palette pick of
    another key does the same and gives the tree the focus."""
    from tinyh5.ui.palette.sources import ObjectHit

    sw = search_window
    w, qtbot = sw.window, sw.qtbot
    fid = sw.open("pandas_store.h5")
    sw.start_search("tz_fixed")
    state = sw.wait_search()
    assert state.phase == "done", state
    paths = [hit.path for hit in sw.results.hits()]
    assert TZ in paths, paths
    view = sw.search_pane.list
    focus_on(qtbot, view)
    view.setCurrentIndex(sw.results.index(paths.index(TZ)))
    QTest.keyClick(view, Qt.Key.Key_Return)
    qtbot.waitUntil(lambda: w.table_shown() == (fid, TZ), timeout=WAIT_MS)
    sw.wait_shown(fid, table_target(TZ), settle=False)
    assert view.hasFocus()
    # the palette: /variants is loaded now, so its keys are names the palette knows
    palette = w.command_palette()
    focus_on(qtbot, w.tree_view())
    QTest.keySequence(w.tree_view(), w.registry.action("view.command_palette").shortcut())
    qtbot.waitUntil(palette.is_open, timeout=WAIT_MS)
    QTest.keyClicks(palette.field(), "blocks_table")

    def row_of() -> int | None:
        if palette.scanning():
            return None
        for i, item in enumerate(palette.results()):
            if isinstance(item, ObjectHit) and item.entry.path == BLOCKS:
                return i
        return None

    qtbot.waitUntil(lambda: row_of() is not None, timeout=WAIT_MS)
    row = row_of()
    assert row is not None
    palette.run_row(row)
    qtbot.waitUntil(lambda: w.table_shown() == (fid, BLOCKS), timeout=WAIT_MS)
    sw.wait_shown(fid, table_target(BLOCKS), settle=False)
    qtbot.waitUntil(w.tree_view().hasFocus, timeout=WAIT_MS)
    assert not palette.is_open()


def test_copy_commands_on_a_table_name_its_group(search_window: Any) -> None:
    """Rule 64, 5.4: with a table shown, Copy (tree focused), Copy Path and Copy Name give the
    group's path and name; Copy as Code gives pandas' snippet for the key; Copy with the grid
    focused gives cells; no clipboard text holds the NUL."""
    sw = search_window
    w, qtbot = sw.window, sw.qtbot
    fid = sw.open("pandas_store.h5")
    panel = sw.table(fid, TZ)
    focus_on(qtbot, w.tree_view())
    wait_enabled(qtbot, w, "edit.copy")
    trigger(w, "edit.copy")
    assert clipboard_text() == TZ
    trigger(w, "edit.copy_path")
    assert clipboard_text() == TZ
    trigger(w, "edit.copy_name")
    assert clipboard_text() == "tz_fixed"
    QGuiApplication.clipboard().setText("")
    trigger(w, "edit.copy_code")
    qtbot.waitUntil(lambda: "read_hdf" in clipboard_text(), timeout=WAIT_MS)
    code = clipboard_text()
    assert TABLE_SEP not in code
    assert repr(TZ) in code, code
    # the grid focused: Copy gives its selected cells
    current_column(qtbot, panel, 0)
    QGuiApplication.clipboard().setText("")
    wait_enabled(qtbot, w, "edit.copy")
    trigger(w, "edit.copy")
    qtbot.waitUntil(lambda: clipboard_text() != "", timeout=WAIT_MS)
    assert TABLE_SEP not in clipboard_text()


# ---------------------------------------------------------------------------------------------
# the palette from focused text fields
# ---------------------------------------------------------------------------------------------
def _palette_round_trip(qtbot: QtBot, w: Any, field: QWidget, label: str) -> None:
    """⌘K / Ctrl+K in ``field`` opens the palette with its own field focused; Escape closes it
    and gives the focus back to ``field`` (3.4 #1, #5), whose text is unchanged."""
    palette = w.command_palette()
    sequence = w.registry.action("view.command_palette").shortcut()
    before = field.text() if isinstance(field, QLineEdit) else None
    focus_on(qtbot, field)
    QTest.keySequence(field, sequence)
    qtbot.waitUntil(palette.is_open, timeout=WAIT_MS)
    qtbot.waitUntil(palette.field().hasFocus, timeout=WAIT_MS)
    QTest.keyClick(palette.field(), Qt.Key.Key_Escape)
    qtbot.waitUntil(lambda: not palette.is_open(), timeout=WAIT_MS)
    focus = QApplication.focusWidget()
    assert focus is field, (label, focus)
    if before is not None:
        assert isinstance(field, QLineEdit)
        assert field.text() == before, label


def test_the_palette_opens_from_text_fields_and_gives_the_focus_back(search_window: Any) -> None:
    """3.4 #1, #5, 6.4, ``PaletteShortcutFilter``: the palette's sequence in the search pane's
    field, the Go to Row field, a slice field and a QSpinBox opens the palette (no field eats it)
    and Escape returns to the same field with its text."""
    sw = search_window
    w, qtbot = sw.window, sw.qtbot
    zoo = sw.open("zoo.h5")
    # the search pane's field
    trigger(w, "view.search_results")
    pane = sw.search_pane
    qtbot.waitUntil(pane.isVisible, timeout=WAIT_MS)
    pane.field.setText("needle")
    _palette_round_trip(qtbot, w, pane.field, "search field")
    # Go to Row on a grid
    panel = sw.show(zoo, "/dtypes/int32")
    focus_on(qtbot, panel.grid.cells)
    trigger(w, "data.goto_row")
    qtbot.waitUntil(panel.gobar.is_open, timeout=WAIT_MS)
    panel.gobar.field.setText("12")
    _palette_round_trip(qtbot, w, panel.gobar.field, "go to row")
    assert panel.gobar.is_open()
    QTest.keyClick(panel.gobar.field, Qt.Key.Key_Escape)
    # a slice field of an N-D dataset (a spin box, or a line edit for a long dimension)
    panel = sw.show(zoo, "/images/stack")
    qtbot.waitUntil(lambda: panel.slicebar is not None, timeout=WAIT_MS)

    def visible() -> list[QWidget]:
        bar = panel.slicebar
        fields = bar.findChildren(QAbstractSpinBox) + bar.findChildren(QLineEdit)
        return [f for f in fields if f.isVisible()]

    # the layout shows an inserted bar on a later turn of the event loop (CI run 29)
    qtbot.waitUntil(lambda: bool(visible()), timeout=WAIT_MS)
    _palette_round_trip(qtbot, w, visible()[0], "slice field")


def test_escape_from_the_palette_returns_to_the_breadcrumb_editor(search_window: Any) -> None:
    """3.4 #5: "Escape closes and restores the remembered focus". The breadcrumb's path editor
    (Go to Path…, ⌘L) is a focused text field like the others: the palette opened from it and
    closed with Escape gives the editor back with the path being typed."""
    sw = search_window
    w, qtbot = sw.window, sw.qtbot
    fid = sw.open("pandas_store.h5")
    sw.go(fid, "/variants")
    trigger(w, "edit.goto_path")
    bar = w.breadcrumb()
    qtbot.waitUntil(bar.is_editing, timeout=WAIT_MS)
    edit = bar.line_edit()
    qtbot.waitUntil(edit.hasFocus, timeout=WAIT_MS)
    edit.setText("/variants/tz_f")
    palette = w.command_palette()
    QTest.keySequence(edit, w.registry.action("view.command_palette").shortcut())
    qtbot.waitUntil(palette.is_open, timeout=WAIT_MS)
    QTest.keyClick(palette.field(), Qt.Key.Key_Escape)
    qtbot.waitUntil(lambda: not palette.is_open(), timeout=WAIT_MS)
    assert bar.is_editing(), "⌘K cancelled the path being typed"
    assert edit.text() == "/variants/tz_f"
    assert QApplication.focusWidget() is edit


def test_a_command_run_from_the_palette_acts_on_the_field_that_had_the_focus(
    search_window: Any,
) -> None:
    """3.4 #5: a command runs on the next turn after the palette closed and gave the focus
    back, so Copy run from the palette opened in the tree filter copies the filter's selected
    text, not the tree row's path."""
    from tinyh5.services.palette_types import CommandEntry

    sw = search_window
    w, qtbot = sw.window, sw.qtbot
    fid = sw.open("zoo.h5")
    sw.go(fid, "/dtypes/int32")
    edit = w.tree_panel().filter_edit
    focus_on(qtbot, edit)
    QTest.keyClicks(edit, "uint16")
    edit.selectAll()
    QGuiApplication.clipboard().setText("")
    palette = w.command_palette()
    QTest.keySequence(edit, w.registry.action("view.command_palette").shortcut())
    qtbot.waitUntil(palette.is_open, timeout=WAIT_MS)
    QTest.keyClicks(palette.field(), ">copy")

    def copy_row() -> int | None:
        if palette.scanning():
            return None
        for i, item in enumerate(palette.results()):
            if isinstance(item, CommandEntry) and item.action_id == "edit.copy":
                return i
        return None

    qtbot.waitUntil(lambda: copy_row() is not None, timeout=WAIT_MS)
    row = copy_row()
    assert row is not None
    palette.run_row(row)
    qtbot.waitUntil(lambda: clipboard_text() != "", timeout=WAIT_MS)
    assert clipboard_text() == "uint16"
    assert edit.hasFocus()


# ---------------------------------------------------------------------------------------------
# the search pane in the window
# ---------------------------------------------------------------------------------------------
def test_search_follows_the_selected_file_and_its_closing(search_window: Any, store: Path) -> None:
    """3.3 #1, #7, 5.1: with three files open the search walks the selected row's file; closing
    another file keeps its results; closing the file of a finished search drops them; closing
    the file of a running search (another file still open) shows 5.1's "was closed" state with
    its lease back to 0; ⇧⌘F with the sidebar hidden shows the sidebar and the pane and focuses
    its field."""
    from tinyh5.ui.search.pane import closed_text

    sw = search_window
    w, qtbot = sw.window, sw.qtbot
    zoo = sw.open("zoo.h5")
    wide = sw.open("wide_group.h5")
    big = sw.open(store)
    sw.go(zoo, "/dtypes")
    sw.start_search("temp")
    state = sw.wait_search()
    assert state.phase == "done", state
    hits = [h.path for h in sw.results.hits()]
    assert hits, state
    assert all("temp" in p.rsplit("/", 1)[-1].casefold() for p in hits), hits
    assert sw.search.results_file() == zoo
    w.services.browse.close_file(wide)
    qtbot.waitUntil(lambda: len(w.model().files()) == 2, timeout=WAIT_MS)
    qtbot.wait(200)
    assert [h.path for h in sw.results.hits()] == hits
    # the file of the finished search: its results go
    sw.go(big, "/g")
    w.services.browse.close_file(zoo)
    qtbot.waitUntil(lambda: len(w.model().files()) == 1, timeout=WAIT_MS)
    qtbot.waitUntil(lambda: sw.results.rowCount() == 0, timeout=WAIT_MS)
    assert sw.results.nbytes == 0
    # the file of a running search, another file open
    zoo = sw.open("zoo.h5")
    sw.go(big, "/g")
    parts: list[object] = []
    w.services.search.partReady.connect(parts.append)
    sw.start_search("no such name anywhere")
    qtbot.waitUntil(lambda: bool(parts), timeout=WAIT_MS)  # the walk is under way
    assert sw.search.state().phase == "running"
    assert sw.search.results_file() == big
    w.services.browse.close_file(big)
    qtbot.waitUntil(lambda: len(w.model().files()) == 1, timeout=WAIT_MS)
    qtbot.waitUntil(lambda: sw.results.rowCount() == 0, timeout=WAIT_MS)
    assert sw.results.nbytes == 0
    qtbot.wait(100)
    rendered = " ".join(t for _, t in shown_texts(sw.search_pane))
    assert closed_text("store.h5") in rendered, rendered
    assert w.services.search.current() is None
    # ⇧⌘F with the sidebar hidden
    trigger(w, "view.search_results")  # hide the pane
    qtbot.waitUntil(sw.search_pane.isHidden, timeout=WAIT_MS)
    trigger(w, "view.sidebar")
    qtbot.waitUntil(lambda: not w.pane_visible("sidebar"), timeout=WAIT_MS)
    trigger(w, "edit.search_file")
    qtbot.waitUntil(lambda: w.pane_visible("sidebar"), timeout=WAIT_MS)
    qtbot.waitUntil(sw.search_pane.isVisible, timeout=WAIT_MS)
    qtbot.waitUntil(sw.search_pane.field.hasFocus, timeout=WAIT_MS)
    assert w.registry.action("view.search_results").isChecked()


# ---------------------------------------------------------------------------------------------
# Settings through the dialog's widgets
# ---------------------------------------------------------------------------------------------
def _dialog(qtbot: QtBot, w: Any) -> Any:
    trigger(w, "edit.settings")
    dialog = w.settings_dialog()
    assert dialog is not None
    qtbot.waitUntil(dialog.isVisible, timeout=WAIT_MS)
    return dialog


def _pick(combo: QComboBox, data: object) -> None:
    """A user's pick in a combo box (``activated`` follows ``setCurrentIndex``)."""
    i = combo.findData(data)
    assert i >= 0, (combo.objectName(), data)
    combo.setCurrentIndex(i)
    combo.activated.emit(i)


def test_the_dialogs_own_widgets_drive_the_live_window(
    search_window: Any, settings: Any, make_main_window: Any
) -> None:
    """3.5.1-3.5.4 through the dialog's widgets (not ``applier.apply``): Prefetch reaches the
    live grid's controller; Float format reaches the grid and the Data menu's radios; a theme
    radio switches the window's theme; a Custom budget typed with Return is
    ``MemoryBudget.set_total`` and Automatic goes back to ``default_total()``; a window made
    afterwards starts its grid from the stored prefetch."""
    from tinyh5.core.budget import default_total
    from tinyh5.core.util import MiB

    sw = search_window
    w, qtbot = sw.window, sw.qtbot
    zoo = sw.open("zoo.h5")
    panel = sw.show(zoo, "/dtypes/float64")
    dialog = _dialog(qtbot, w)
    dialog.show_page("data")
    prefetch = dialog.findChild(QComboBox, "prefetch")
    _pick(prefetch, 4)
    assert settings.prefetch_screens() == 4
    assert panel.controller.prefetch_screens == 4
    _pick(prefetch, 0)
    assert panel.controller.prefetch_screens == 0
    floats = dialog.findChild(QComboBox, "floatFormat")
    scientific = "scientific"
    _pick(floats, scientific)
    assert settings.number_format().float_mode == scientific
    qtbot.waitUntil(
        lambda: panel.controller.number_format.float_mode == scientific, timeout=WAIT_MS
    )
    # the theme
    dialog.show_page("general")
    dark = dialog.findChild(QRadioButton, "theme:dark")
    dark.click()
    assert w._theme.preference() == "dark"
    assert w.registry.action("view.theme_dark").isChecked()
    # the memory budget typed in MB, Return
    dialog.show_page("memory")
    spin = dialog.findChild(QSpinBox, "budgetSpin")
    budget = w.services.budget
    focus_on(qtbot, spin)
    spin.lineEdit().selectAll()
    QTest.keyClicks(spin, "300")
    QTest.keyClick(spin, Qt.Key.Key_Return)
    qtbot.waitUntil(lambda: budget.total == 300 * MiB, timeout=WAIT_MS)
    assert settings.budget_bytes() == 300 * MiB
    dialog.findChild(QRadioButton, "budgetAutomatic").click()
    qtbot.waitUntil(lambda: budget.total == default_total(), timeout=WAIT_MS)
    assert settings.budget_bytes() == 0
    # a window made now starts its grid from the stored prefetch
    _pick(prefetch, 2)
    again = make_main_window(settings=settings)
    assert again.grid_panel().prefetch_screens() == 2


def test_settings_changed_elsewhere_reach_an_open_dialog(
    search_window: Any, settings: Any, tmp_path: Path
) -> None:
    """3.5.1: "the dialog … follows Settings changes made elsewhere". With the dialog open, the
    three writers outside it that store a setting the dialog shows: the search pane's Options
    menu (Match Attribute Names), the plot's Bins box / More Bins (histogram bins) and the
    Export dialog (its format). After each, the dialog's field shows the stored value, and
    picking the value the field showed before applies it (a stale value is never taken for the
    stored one by the dialog's commit cache)."""
    from tinyh5.services.settings import HIST_BIN_CHOICES

    sw = search_window
    w, qtbot = sw.window, sw.qtbot
    zoo = sw.open("zoo.h5")
    dialog = _dialog(qtbot, w)
    problems: list[str] = []
    # the search pane's Options > Match Attribute Names
    dialog.show_page("search")
    names_box = dialog.findChild(QCheckBox, "searchAttrNames")
    assert not names_box.isChecked()
    trigger(w, "view.search_results")
    pane = sw.search_pane
    qtbot.waitUntil(pane.isVisible, timeout=WAIT_MS)
    pane.attr_names_action.trigger()
    assert settings.search_attr_names()
    qtbot.wait(50)
    if not names_box.isChecked():
        problems.append("Search page: 'Match attribute names' unchecked while the setting is on")
    # the plot's Bins box (and More / Fewer Bins, which emit the same signal)
    dialog.show_page("plot")
    bins = dialog.findChild(QComboBox, "histBins")
    shown = bins.currentData()
    other = next(n for n in HIST_BIN_CHOICES if n != shown)
    w.plot_panel().series_panel.binsEdited.emit(other)
    assert settings.hist_bins() == other
    qtbot.wait(50)
    if bins.currentData() != other:
        problems.append(f"Plot page: bins show {bins.currentData()} while {other} is stored")
    _pick(bins, shown)  # the user picks the value the page shows
    if settings.hist_bins() != shown:
        problems.append(
            f"Plot page: picking {shown} left {settings.hist_bins()} stored (a stale commit)"
        )
    # the Export dialog remembers its format
    dialog.show_page("export")
    formats = dialog.findChild(QComboBox, "exportFormat")
    assert formats.currentData() == "csv"
    sw.show(zoo, "/dtypes/int32")
    w.activateWindow()
    qtbot.waitUntil(w.isActiveWindow, timeout=WAIT_MS)
    wait_enabled(qtbot, w, "data.export")
    trigger(w, "data.export")
    qtbot.waitUntil(lambda: (d := w.export_dialog()) is not None and d.isVisible(), timeout=WAIT_MS)
    export = w.export_dialog()
    export.format_buttons["npy"].click()
    assert export.export_to(str(tmp_path / "int32.npy"))
    qtbot.waitUntil(
        lambda: (w.status().notice_text() or "").startswith("Exported "), timeout=WAIT_MS
    )
    assert settings.export_format() == "npy"
    qtbot.wait(50)
    if formats.currentData() != "npy":
        problems.append(f"Export page: format shows {formats.currentData()} while npy is stored")
    _pick(formats, "csv")
    if settings.export_format() != "csv":
        problems.append(
            f"Export page: picking csv left {settings.export_format()} stored (a stale commit)"
        )
    assert problems == [], problems


def test_an_export_of_a_table_through_the_window_names_its_group(
    search_window: Any, tmp_path: Path
) -> None:
    """Rule 64, 3.6.4 (Export follows the grid; the worker's Slicer reads the target): Data >
    Export Data… on ``/variants/tz_fixed`` opens the dialog naming the table by its group, the
    CSV is written through the worker with the table's column names, and the task, the notice and
    every text of the dialog and the window are free of the NUL."""
    sw = search_window
    w, qtbot = sw.window, sw.qtbot
    fid = sw.open("pandas_store.h5")
    panel = sw.table(fid, TZ)
    names = [spec.name for spec in panel.controller.columns]
    wait_enabled(qtbot, w, "data.export")
    trigger(w, "data.export")
    qtbot.waitUntil(lambda: (d := w.export_dialog()) is not None and d.isVisible(), timeout=WAIT_MS)
    export = w.export_dialog()
    assert nul_texts(export) == []
    assert "tz_fixed" in " ".join(t for _, t in shown_texts(export))
    export.format_buttons["csv"].click()
    export.column_names_box.setChecked(True)
    out = tmp_path / "tz.csv"
    labels: list[str] = []
    w.services.tasks.changed.connect(
        lambda *_a: labels.extend(t.label for t in w.services.tasks.tasks())
    )
    assert export.export_to(str(out))
    qtbot.waitUntil(
        lambda: (w.status().notice_text() or "").startswith("Exported "), timeout=WAIT_MS
    )
    notice = w.status().notice_text() or ""
    assert TABLE_SEP not in notice
    assert all(TABLE_SEP not in label for label in labels), labels
    header = out.read_text("utf-8").splitlines()[0].split(",")
    assert [h for h in header if h in names] == [n for n in names if n in header], header
    assert set(names) <= set(header), (names, header)
    assert nul_texts(w) == []


# ---------------------------------------------------------------------------------------------
# shutdown during a search
# ---------------------------------------------------------------------------------------------
def _start_long_search(sw: Any, store: Path) -> None:
    sw.open(store)
    sw.start_search("no such name anywhere")
    got: list[object] = []
    sw.window.services.search.partReady.connect(got.append)
    sw.qtbot.waitUntil(lambda: bool(got), timeout=WAIT_MS)  # the walk is under way
    assert sw.search.state().phase == "running"


def test_the_services_stop_under_a_live_window_mid_search(
    search_window: Any, store: Path, record_property: Any
) -> None:
    """3.9: ``AppServices.shutdown`` while the window still lives and a 100,000-link walk runs
    (the order of a crash path, not ``app._run``'s): it returns clean in time, the task is
    finished, no search signal comes afterwards, and the window keeps running its event loop
    without an error until its own release (the fixture's)."""
    sw = search_window
    w, qtbot = sw.window, sw.qtbot
    services = w.services
    _start_long_search(sw, store)
    emitted: list[object] = []
    for signal in (services.search.partReady, services.search.finished, services.search.failed):
        signal.connect(emitted.append)
    t0 = time.perf_counter()
    clean = services.shutdown(2.0)
    took = (time.perf_counter() - t0) * 1000
    record_property("shutdown_live_window_ms", round(took, 1))
    assert clean
    assert took < 2_000
    assert services.tasks.tasks() == []
    emitted.clear()
    qtbot.wait(400)  # the pane's timers and the window's passes
    assert emitted == []
    # the user still clicks around before quitting: nothing may raise
    trigger(w, "view.search_results")
    w.search_pane().start("again")
    qtbot.wait(100)


def test_closing_the_window_mid_search_then_shutting_down(
    search_window: Any, store: Path, record_property: Any
) -> None:
    """3.9 and ``app._run``'s order after a close: the window closed (``closeEvent``) during a
    100,000-link walk, released, then the services shut down: in time and clean, the results'
    lease back to 0, the task gone, the worker's search cancelled (its pid unchanged)."""
    sw = search_window
    w = sw.window
    services = w.services
    _start_long_search(sw, store)
    pid = services.worker.pid if hasattr(services.worker, "pid") else None
    w.close()
    w.release()
    assert sw.results.nbytes == 0
    assert services.search.current() is None
    if pid is not None:
        assert services.worker.pid == pid
    t0 = time.perf_counter()
    assert services.shutdown(2.0)
    took = (time.perf_counter() - t0) * 1000
    record_property("shutdown_after_close_ms", round(took, 1))
    assert took < 2_000
    assert services.tasks.tasks() == []


# ---------------------------------------------------------------------------------------------
# 6.3 on the real window
# ---------------------------------------------------------------------------------------------
ALWAYS = ("view.command_palette", "view.search_results", "edit.settings")


def _always_on(w: Any, state: str) -> None:
    for action_id in ALWAYS:
        assert w.registry.action(action_id).isEnabled(), (state, action_id)


def test_the_6_3_enablement_table_on_the_real_window(search_window: Any) -> None:
    """6.3: Command Palette…, Show Search Results and Settings… are enabled in every state (no
    file, a failed open, a file, a table, the palette open, the dialog open, the pane focused);
    Search Whole File… follows ``_NEEDS_FILES`` and, from a failed open alone, starts no search;
    Copy is enabled by ``search_focus and search_selection`` alone (no tree row, no text field):
    on with a result selected in the focused list, off with none, and ``search_focus`` is the
    list's focus, not the field's."""
    from PySide6.QtCore import QModelIndex

    sw = search_window
    w, qtbot = sw.window, sw.qtbot
    _always_on(w, "no file")
    assert not w.registry.action("edit.search_file").isEnabled()
    # a failed open alone
    failed = sw.open("bad_not_hdf5.bin")
    _always_on(w, "failed open")
    action = w.registry.action("edit.search_file")
    if action.isEnabled():
        action.trigger()
        qtbot.waitUntil(sw.search_pane.isVisible, timeout=WAIT_MS)
        qtbot.wait(200)
        assert w.services.search.current() is None
        assert sw.search.state().phase != "running"
    assert failed is not None
    trigger(w, "file.close_all")
    qtbot.waitUntil(lambda: not w.model().files(), timeout=WAIT_MS)
    # a file and a table
    fid = sw.open("pandas_store.h5")
    wait_enabled(qtbot, w, "edit.search_file")
    sw.table(fid, FIXED, settle=False)
    _always_on(w, "table")
    assert w.registry.action("edit.search_file").isEnabled()
    # the palette open
    palette = w.command_palette()
    trigger(w, "view.command_palette")
    qtbot.waitUntil(palette.is_open, timeout=WAIT_MS)
    w._update_actions()
    _always_on(w, "palette open")
    QTest.keyClick(palette.field(), Qt.Key.Key_Escape)
    qtbot.waitUntil(lambda: not palette.is_open(), timeout=WAIT_MS)
    # the Settings dialog open
    dialog = _dialog(qtbot, w)
    w._update_actions()
    _always_on(w, "settings open")
    dialog.close()
    w.activateWindow()
    qtbot.waitUntil(w.isActiveWindow, timeout=WAIT_MS)
    # search results; then no tree row and no text field: only the list decides Copy
    sw.start_search("fixed")
    assert sw.wait_search().phase == "done"
    assert sw.results.rowCount() >= 1
    pane = sw.search_pane
    view = pane.list
    w.tree_view().setCurrentIndex(QModelIndex())
    qtbot.waitUntil(lambda: w.tree_view().current_ref() is None, timeout=WAIT_MS)
    focus_on(qtbot, pane.field)
    w._update_actions()
    ctx = w._action_context()
    assert not ctx.search_focus, "the field's focus is not search_focus (6.3)"
    focus_on(qtbot, view)
    view.selectionModel().clearSelection()
    view.setCurrentIndex(QModelIndex())
    w._update_actions()
    ctx = w._action_context()
    assert ctx.search_focus, ctx
    assert not ctx.search_selection, ctx
    assert not w.registry.action("edit.copy").isEnabled(), "Copy on with nothing to copy"
    view.setCurrentIndex(sw.results.index(0))
    w._update_actions()
    assert w._action_context().search_selection
    assert w.registry.action("edit.copy").isEnabled()
    _always_on(w, "results focused")
    QGuiApplication.clipboard().setText("")
    trigger(w, "edit.copy")
    assert clipboard_text() == sw.results.hit(0).path


# ---------------------------------------------------------------------------------------------
# Plot, Plot Selected and Use as X on table targets (rule 65)
# ---------------------------------------------------------------------------------------------
def test_plot_commands_on_every_table_send_no_target(
    search_window: Any, monkeypatch: pytest.MonkeyPatch, ci_fixture_path: Any
) -> None:
    """Rule 65 on every key with rows: the default Plot, Plot Selected after Select All, and
    Use Column as X Axis on the first column that can be an X; every series and X names a
    source dataset (never the target) and carries the table's column name; no NUL reaches a
    ``ScanSpec``, a plot or statistics request, or a scan-type worker request."""
    sw = search_window
    w, qtbot = sw.window, sw.qtbot
    spies = Spies(monkeypatch, w.services)
    path = ci_fixture_path("pandas_store.h5")
    fid = sw.open(path)
    plotted = 0
    for key in pandas_keys(path):
        sw.go(fid, key)
        qtbot.waitUntil(
            lambda key=key: (
                w.inspector().current() == (fid, key) and w.inspector().info() is not None
            ),
            timeout=WAIT_MS,
        )
        if w.inspector().info().table_kind is None:
            continue
        target = table_target(key)
        panel = sw.wait_shown(fid, target)
        gc = panel.controller
        if gc.rows.count == 0:
            continue
        names = [spec.name for spec in gc.columns]
        # the default Plot (grid not focused)
        focus_on(qtbot, w.tree_view())
        wait_enabled(qtbot, w, "plot.plot")
        trigger(w, "plot.plot")
        wait_plot_settled(sw, fid, target)
        spec = sw.plot.spec
        if spec is not None and sw.plot.phase in ("ready", "empty"):
            for ref in (*spec.ys, *((spec.x,) if spec.x is not None else ())):
                assert TABLE_SEP not in ref.path, (key, ref)
            for ref in spec.ys:
                assert ref.name in names, (key, ref.name, names)
            plotted += 1
        # Plot Selected of every column
        trigger(w, "view.center_data")
        panel = sw.wait_shown(fid, target)
        gc.select_all()
        w._update_actions()
        if w.registry.action("plot.plot_selected").isEnabled():
            trigger(w, "plot.plot_selected")
            wait_plot_settled(sw, fid, target)
            for ref in sw.plot.spec.ys:
                assert TABLE_SEP not in ref.path, (key, ref)
                assert ref.name in names, (key, ref.name)
            trigger(w, "view.center_data")
            panel = sw.wait_shown(fid, target)
        # Use Column as X Axis on the first column that can be one
        for logical in range(len(names)):
            current_column(qtbot, panel, logical)
            w._update_actions()
            if w.registry.action("plot.use_as_x").isEnabled():
                trigger(w, "plot.use_as_x")
                x = w._x_choice.get((fid, target))
                assert x is not None, key
                assert TABLE_SEP not in x.path, (key, x)
                assert x.name == names[logical], (key, x)
                break
        assert spies.bad() == [], (key, spies.bad())
        trigger(w, "view.center_data")  # the next key opens on Data
    assert plotted >= 10, plotted
    assert spies.scans, "no ScanSpec was built"
    assert spies.bad() == []


def test_an_x_chosen_on_one_table_stays_with_it(search_window: Any) -> None:
    """``_x_choice`` is per target: Use as X of ``id`` on ``/fixed`` re-plots /fixed against
    ``id``; another table (``/variants/tz_fixed``) plotted afterwards uses its own index, and
    /fixed keeps ``id`` when it comes back."""
    sw = search_window
    w, qtbot = sw.window, sw.qtbot
    fid = sw.open("pandas_store.h5")
    panel = sw.table(fid, FIXED)
    gc = panel.controller
    current_column(qtbot, panel, logical_of(gc, "id"))
    wait_enabled(qtbot, w, "plot.use_as_x")
    trigger(w, "plot.use_as_x")
    current_column(qtbot, panel, logical_of(gc, "value"))
    trigger(w, "plot.plot")
    sw.wait_plotted(fid, table_target(FIXED))
    x = sw.plot.spec.x
    assert x is not None
    assert x.name == "id", x
    trigger(w, "view.center_data")
    panel = sw.table(fid, TZ)
    current_column(qtbot, panel, logical_of(panel.controller, "b"))
    trigger(w, "plot.plot")
    sw.wait_plotted(fid, table_target(TZ))
    x = sw.plot.spec.x
    assert x is not None, sw.plot.spec
    assert x.name != "id", x
    assert x.path.startswith(TZ + "/"), x
    trigger(w, "view.center_data")
    panel = sw.table(fid, FIXED)
    current_column(qtbot, panel, logical_of(panel.controller, "value"))
    trigger(w, "plot.plot")
    sw.wait_plotted(fid, table_target(FIXED))
    assert sw.plot.spec.x is not None
    assert sw.plot.spec.x.name == "id"


def test_a_table_without_rows_offers_nothing_to_plot(
    search_window: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Wave-2 notes 3.2, D-1: on ``/variants/empty_fixed`` (0 rows) Plot Selected, Use as X and
    Plot Row are disabled, no column has a series, calling the window's handlers directly plots
    nothing, and Plot (the grid focused) shows 5.4's "This table has no rows." without a plot
    request or a scan."""
    from tinyh5.ui.plot.panel import TABLE_NO_ROWS_TEXT

    sw = search_window
    w, qtbot = sw.window, sw.qtbot
    spies = Spies(monkeypatch, w.services)
    fid = sw.open("pandas_store.h5")
    panel = sw.table(fid, EMPTY)
    gc = panel.controller
    assert gc.rows.count == 0
    focus_on(qtbot, panel.grid.cells)
    w._update_actions()
    for action_id in ("plot.plot_selected", "plot.use_as_x", "plot.plot_row"):
        assert not w.registry.action(action_id).isEnabled(), action_id
    for logical in range(len(gc.columns)):
        assert w._grid_ref(logical) is None, logical
    w._use_as_x()
    w._plot_selected()
    assert w._x_choice == {}
    wait_enabled(qtbot, w, "plot.plot")
    trigger(w, "plot.plot")
    plot_panel = w.plot_panel()
    qtbot.waitUntil(
        lambda: w.center().page() == "plot" and plot_panel.state.state() == "empty",
        timeout=WAIT_MS,
    )
    assert plot_panel.status_text() == TABLE_NO_ROWS_TEXT
    assert spies.requests == [], spies.requests
    assert spies.worker == [], spies.worker


def test_show_row_in_data_of_a_tables_point_selects_its_row(search_window: Any) -> None:
    """4.5.5 on a table: a point of ``/fixed``'s ``value`` series (a source dataset's ref)
    picked on the plot and shown in Data selects that row of the table's grid, on the table
    target and in the column of ``value`` (the grid never moves to the raw block)."""
    from tinyh5.ui.plot.model import PlotPoint

    sw = search_window
    w, qtbot = sw.window, sw.qtbot
    fid = sw.open("pandas_store.h5")
    target = table_target(FIXED)
    panel = sw.table(fid, FIXED)
    gc = panel.controller
    value = logical_of(gc, "value")
    current_column(qtbot, panel, value)
    trigger(w, "plot.plot")
    sw.wait_plotted(fid, target)
    c = sw.plot
    drawn = c.drawn(0)
    assert drawn is not None
    assert len(drawn.rows) > 5
    k = 5
    point = PlotPoint(0, int(drawn.rows[k]), float(drawn.x[k]), float(drawn.y[k]), None, None)
    c.select(point)
    wait_enabled(qtbot, w, "plot.show_in_data")
    trigger(w, "plot.show_in_data")
    qtbot.waitUntil(lambda: w.center().page() == "data", timeout=WAIT_MS)
    assert w.grid_panel().current() == (fid, target)
    qtbot.waitUntil(lambda: gc.selection.current[0] == int(drawn.rows[k]), timeout=WAIT_MS)
    row, visual = gc.selection.current
    assert gc.layout.logical(visual) == value, (row, visual)
    assert w.table_shown() == (fid, FIXED)


@pytest.fixture(autouse=True)
def _empty_clipboard(qapp: QApplication) -> None:
    """Each test starts with the clipboard empty (Copy tests compare whole texts)."""
    clipboard = qapp.clipboard()
    if clipboard is not None:
        clipboard.setText("")


def test_the_palette_lists_only_what_6_3_enables(search_window: Any) -> None:
    """Cut 1.3 #15, 3.4 #2, 6.3: the palette's commands are the enabled ones at its opening:
    Search Whole File… is missing with no file open and offered once one is; Command Palette…,
    Show Search Results and Settings… are always offered; no ``tree.*`` entry."""
    from tinyh5.services.palette_types import CommandEntry

    sw = search_window
    w, qtbot = sw.window, sw.qtbot
    palette = w.command_palette()

    def offered() -> set[str]:
        trigger(w, "view.command_palette")
        qtbot.waitUntil(palette.is_open, timeout=WAIT_MS)
        qtbot.waitUntil(lambda: not palette.scanning(), timeout=WAIT_MS)
        ids = {e.action_id for e in palette.results() if isinstance(e, CommandEntry)}
        QTest.keyClick(palette.field(), Qt.Key.Key_Escape)
        qtbot.waitUntil(lambda: not palette.is_open(), timeout=WAIT_MS)
        return ids

    none = offered()
    assert "edit.search_file" not in none
    assert set(ALWAYS) - {"view.command_palette"} <= none, none
    assert not any(i.startswith("tree.") for i in none), none
    sw.open("zoo.h5")
    wait_enabled(qtbot, w, "edit.search_file")
    some = offered()
    assert "edit.search_file" in some
    assert not any(i.startswith("tree.") for i in some), some
    actions = w.registry.all()
    for action_id in some:
        if action_id in actions:  # an Open Recent entry has its own id
            assert actions[action_id].isEnabled(), action_id


def test_a_second_windows_key_filter_outlives_the_first(
    qtbot: QtBot, make_main_window: Any
) -> None:
    """3.4 #1, 4.4.2: each window's ``PaletteShortcutFilter`` follows the focus until its
    ``release()``; releasing one window leaves the other's in place, so a focused text field that
    takes every ``ShortcutOverride`` still lets the palette's sequence through to it."""
    from PySide6.QtCore import QEvent
    from PySide6.QtGui import QKeyEvent

    class Greedy(QLineEdit):
        def event(self, e: QEvent) -> bool:
            if e.type() == QEvent.Type.ShortcutOverride:
                e.accept()
                return True
            return super().event(e)

    first = make_main_window()
    second = make_main_window()
    combo = second.registry.action("view.command_palette").shortcut()[0]
    greedy = Greedy(second)
    greedy.show()
    second.activateWindow()
    focus_on(qtbot, greedy)
    first.release()

    def override_taken() -> bool:
        event = QKeyEvent(QEvent.Type.ShortcutOverride, combo.key(), combo.keyboardModifiers())
        event.ignore()
        QApplication.sendEvent(greedy, event)
        return event.isAccepted()

    assert not override_taken(), "the second window's filter went with the first window"
    second.release()
    assert override_taken()
