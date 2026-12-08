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
Ctrl+Shift+Left (word selection) on Windows/Linux instead of Collapse All.

Milestone 4 (4.5.4, 6.1, 8.2 "test_actions.py"): the table gains 6.1's 23 actions with
shortcuts and 9 exempt ones (``PLOT_RADIO_IDS`` and ``plot.clear_cache``); the menu bar reads
File, Edit, Go, View, Data, Plot, Help, with Show Plot and Show Data Below Plot in View and the
Plot menu's order and radio submenus; the grid's context menus gain the plot entries (Plot Row
on a matrix's index only) and the plot's own context menu holds registry actions only; the
enablement table of 4.5.4 over a matrix of plot contexts; the radios' values, the cycles and
the bins steps; the shortcut check of ``$M4/revise/rv03_shortcuts.py`` folded in (0 problems:
no collision, no OS-reserved or later-reserved sequence, no Ctrl+Alt on Windows/Linux, no
shifted digit, no plain key, no plot or series-list key bound to a window action) [RV3].

Milestone 5a (section 6, 8.2 "test_actions.py"): the EXPECTED table gains 6.1's 11 actions with
shortcuts and 9 exempt ones (the Colormap and Contrast radios, ``IMAGE_RADIO_IDS``, and Square
Pixels): 141 actions; the menu bar reads File, Edit, Go, View, Data, Plot, Image, Help, with Show
Column Statistics and Show Image in View, Export Data… first in Data and in the grid's context
menus, the Image menu's order and radio submenus, and the image's own context menu holding
registry actions only; the 6.3 enablement table over a matrix of image contexts; the radios'
values and checked states; the shortcut check of ``$M5/probes/sh1_shortcuts.py`` folded in (0
problems on darwin, win32 and linux for the 11 new shortcuts, and no image key of 6.4 is a window
sequence) [SH1], also on a real ``ImageCanvas``: a focused canvas takes the ``ShortcutOverride``
of no window sequence, so every menu key reaches its action while it has focus.

Milestone 5b (section 6, 8.2 "test_actions.py"): ``EXPECTED`` gains 6.1's four actions with
shortcuts (Command Palette…, Search Whole File…, Show Search Results, Settings…): 145 actions;
``RESERVED_LATER`` is empty, ``MAC_RESERVED`` keeps ⌘, with Settings… as its one permitted owner;
Settings… has ``PreferencesRole`` on darwin only; the menus of 6.2 (View: Command Palette…
first, Show Search Results after Toggle Inspector; Edit: Search Whole File… after Filter Tree,
Settings… last after a separator; the tree's context menu: Search Whole File… after Copy Path);
the 6.3 enablement (``search_focus``, ``search_selection``); the shortcut check of
``$P5B/sh2_shortcuts.py`` folded in (0 problems on darwin, win32 and linux) [SH2]."""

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
from PySide6.QtWidgets import (
    QApplication,
    QLineEdit,
    QMainWindow,
    QMenu,
    QMenuBar,
    QVBoxLayout,
    QWidget,
)
from pytestqt.qtbot import QtBot

from tests.fakes.grid import FakeGrid
from tinyh5.core.budget import MemoryBudget
from tinyh5.core.decimate import Selector
from tinyh5.core.stats import BIN_CHOICES
from tinyh5.core.util import MiB
from tinyh5.services.cells import SEPARATORS, NumberFormat
from tinyh5.services.settings import (
    DEFAULT_IMAGE_COLORBAR,
    DEFAULT_IMAGE_COLORMAP,
    DEFAULT_IMAGE_CONTRAST,
    DEFAULT_SEARCH_SHOWN,
    DEFAULT_STATS_PANE,
    FLOAT_DECIMALS_MAX,
)
from tinyh5.services.types import Kind
from tinyh5.ui.actions import (
    ACTION_IDS,
    DATA_FORMAT_IDS,
    GRID_COLUMN_ACTION_IDS,
    IMAGE_COLORMAP_IDS,
    IMAGE_CONTRAST_IDS,
    IMAGE_RADIO_IDS,
    LOG_X_HISTOGRAM_TIP,
    PLOT_COMPLEX_IDS,
    PLOT_RADIO_IDS,
    PLOT_TYPE_IDS,
    RECENT_ACTION_NAME,
    SHORTCUT_EXEMPT,
    ActionContext,
    ActionRegistry,
    chart_for_radio,
    colormap_for_radio,
    contrast_for_radio,
    cycled_chart,
    cycled_number_format,
    cycled_part,
    number_format_for,
    number_format_radio_ids,
    part_for_radio,
    shortcut_table,
    stepped_bins,
)
from tinyh5.ui.grid.controller import GridController
from tinyh5.ui.grid.painter import GridMetrics
from tinyh5.ui.grid.view import DataGrid
from tinyh5.ui.image.model import COLORMAP_NAMES, CONTRAST_MODES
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
    # Milestone 4, 6.1
    "view.center_plot": ("Ctrl+Alt+2",),
    "view.data_below": ("Ctrl+Alt+U",),
    "plot.plot": ("Ctrl+Alt+L",),
    "plot.plot_selected": ("Ctrl+Alt+Shift+L",),
    "plot.plot_row": ("Ctrl+Alt+Shift+O",),
    "plot.use_as_x": ("Ctrl+Alt+J",),
    "plot.show_in_data": ("Ctrl+Alt+Return",),
    "plot.reset_zoom": ("Ctrl+0",),
    "plot.zoom_in": ("Ctrl+=",),
    "plot.zoom_out": ("Ctrl+-",),
    "plot.log_x": ("Ctrl+Alt+Shift+X",),
    "plot.log_y": ("Ctrl+Alt+Shift+Y",),
    "plot.grid_lines": ("Ctrl+Alt+G",),
    "plot.legend": ("Ctrl+Alt+K",),
    "plot.right_axis": ("Ctrl+Alt+Shift+R",),
    "plot.cycle_type": ("Ctrl+Alt+Y",),
    "plot.cycle_complex": ("Ctrl+Alt+Shift+M",),
    "plot.more_bins": ("Ctrl+Alt+B",),
    "plot.fewer_bins": ("Ctrl+Alt+Shift+B",),
    "plot.export_png": ("Ctrl+Shift+E",),
    "plot.export_svg": ("Ctrl+Alt+Shift+E",),
    "plot.export_csv": ("Ctrl+Alt+Shift+D",),
    "plot.add_dataset": ("Ctrl+Alt+A",),
    # the exempt ones: the Chart Type and Complex Part radios, Clear Plot Cache…
    "plot.type_line": (),
    "plot.type_scatter": (),
    "plot.type_density": (),
    "plot.type_histogram": (),
    "plot.complex_magnitude": (),
    "plot.complex_phase": (),
    "plot.complex_real": (),
    "plot.complex_imag": (),
    "plot.clear_cache": (),
    # Milestone 5a, 6.1
    "view.center_image": ("Ctrl+Alt+3",),
    "view.column_stats": ("Ctrl+Alt+S",),
    "data.export": ("Ctrl+E",),
    "image.actual_pixels": ("Ctrl+Alt+Z",),
    "image.cycle_colormap": ("Ctrl+Alt+Shift+K",),
    "image.cycle_contrast": ("Ctrl+Alt+Shift+N",),
    "image.auto_contrast_visible": ("Ctrl+Alt+Shift+V",),
    "image.colorbar": ("Ctrl+Alt+Shift+G",),
    "image.show_in_data": ("Ctrl+Alt+Shift+Return",),
    "image.export_png": ("Ctrl+Alt+Shift+I",),
    "image.cycle_complex": ("Ctrl+Alt+Shift+U",),
    # the exempt ones: the Colormap and Contrast radios, Square Pixels
    "image.cmap_viridis": (),
    "image.cmap_magma": (),
    "image.cmap_gray": (),
    "image.cmap_diverging": (),
    "image.contrast_auto": (),
    "image.contrast_minmax": (),
    "image.contrast_visible": (),
    "image.contrast_custom": (),
    "image.square_pixels": (),
    # Milestone 5b, 6.1
    "view.command_palette": ("Ctrl+K",),
    "edit.search_file": ("Ctrl+Shift+F",),
    "view.search_results": ("Ctrl+Alt+4",),
    "edit.settings": ("Ctrl+,",),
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
    # Milestone 4, 6.1
    "view.center_plot": ("Alt+2",),
    "view.data_below": ("Alt+Shift+U",),
    "plot.plot": ("Alt+Shift+L",),
    "plot.plot_selected": ("Alt+Shift+S",),
    "plot.plot_row": ("Alt+Shift+O",),
    "plot.use_as_x": ("Alt+Shift+J",),
    "plot.show_in_data": ("Alt+Shift+Return",),
    "plot.log_x": ("Ctrl+Shift+X",),
    "plot.log_y": ("Ctrl+Shift+Y",),
    "plot.grid_lines": ("Alt+Shift+G",),
    "plot.legend": ("Alt+Shift+K",),
    "plot.right_axis": ("Ctrl+Shift+R",),
    "plot.cycle_type": ("Alt+Shift+Y",),
    "plot.cycle_complex": ("Alt+Shift+M",),
    "plot.more_bins": ("Alt+Shift+B",),
    "plot.fewer_bins": ("Ctrl+Shift+B",),
    "plot.export_svg": ("Alt+Shift+W",),
    "plot.export_csv": ("Alt+Shift+D",),
    "plot.add_dataset": ("Ctrl+Shift+A",),
    # Milestone 5a, 6.1
    "view.center_image": ("Alt+3",),
    "view.column_stats": ("Ctrl+Shift+S",),
    "image.actual_pixels": ("Alt+Shift+Z",),
    "image.cycle_colormap": ("Ctrl+Shift+K",),
    "image.cycle_contrast": ("Ctrl+Shift+N",),
    "image.auto_contrast_visible": ("Ctrl+Shift+V",),
    "image.colorbar": ("Ctrl+Shift+G",),
    "image.show_in_data": ("Ctrl+Shift+Return",),
    "image.export_png": ("Ctrl+Shift+I",),
    "image.cycle_complex": ("Alt+Shift+Q",),
    # Milestone 5b, 6.1
    "view.search_results": ("Alt+4",),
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
#: The 23 actions M4 adds with a shortcut (6.1): what rv03_shortcuts.py checked [RV3].
M4_SHORTCUT_IDS = (
    "view.center_plot",
    "view.data_below",
    "plot.plot",
    "plot.plot_selected",
    "plot.plot_row",
    "plot.use_as_x",
    "plot.show_in_data",
    "plot.reset_zoom",
    "plot.zoom_in",
    "plot.zoom_out",
    "plot.log_x",
    "plot.log_y",
    "plot.grid_lines",
    "plot.legend",
    "plot.right_axis",
    "plot.cycle_type",
    "plot.cycle_complex",
    "plot.more_bins",
    "plot.fewer_bins",
    "plot.export_png",
    "plot.export_svg",
    "plot.export_csv",
    "plot.add_dataset",
)
#: M4's 9 exempt ids (6.1): the radios and Clear Plot Cache….
M4_EXEMPT = (
    "plot.type_line",
    "plot.type_scatter",
    "plot.type_density",
    "plot.type_histogram",
    "plot.complex_magnitude",
    "plot.complex_phase",
    "plot.complex_real",
    "plot.complex_imag",
    "plot.clear_cache",
)
#: 6.1's menu texts of the M4 actions.
M4_TEXTS = {
    "view.center_plot": "Show Plot",
    "view.data_below": "Show Data Below Plot",
    "plot.plot": "Plot",
    "plot.plot_selected": "Plot Selected",
    "plot.plot_row": "Plot Row",
    "plot.use_as_x": "Use Column as X Axis",
    "plot.show_in_data": "Show Row in Data",
    "plot.reset_zoom": "Reset Zoom",
    "plot.zoom_in": "Zoom In",
    "plot.zoom_out": "Zoom Out",
    "plot.log_x": "Logarithmic X Axis",
    "plot.log_y": "Logarithmic Y Axis",
    "plot.grid_lines": "Show Grid Lines",
    "plot.legend": "Show Legend",
    "plot.right_axis": "Show Series on Right Axis",
    "plot.cycle_type": "Cycle Chart Type",
    "plot.cycle_complex": "Cycle Complex Part",
    "plot.more_bins": "More Bins",
    "plot.fewer_bins": "Fewer Bins",
    "plot.export_png": "Export Plot as PNG…",
    "plot.export_svg": "Export Plot as SVG…",
    "plot.export_csv": "Export Plotted Data as CSV…",
    "plot.add_dataset": "Add Dataset…",
    "plot.type_line": "Line",
    "plot.type_scatter": "Scatter",
    "plot.type_density": "Density",
    "plot.type_histogram": "Histogram",
    "plot.complex_magnitude": "Magnitude",
    "plot.complex_phase": "Phase",
    "plot.complex_real": "Real Part",
    "plot.complex_imag": "Imaginary Part",
    "plot.clear_cache": "Clear Plot Cache…",
}
#: The checkable M4 actions (6.1), radios included.
M4_CHECKABLE = (
    "view.data_below",
    "plot.log_x",
    "plot.log_y",
    "plot.grid_lines",
    "plot.legend",
    "plot.right_axis",
    *M4_EXEMPT[:-1],
)
#: The 11 actions M5a adds with a shortcut (6.1): what sh1_shortcuts.py checked [SH1].
M5A_SHORTCUT_IDS = (
    "view.center_image",
    "view.column_stats",
    "data.export",
    "image.actual_pixels",
    "image.cycle_colormap",
    "image.cycle_contrast",
    "image.auto_contrast_visible",
    "image.colorbar",
    "image.show_in_data",
    "image.export_png",
    "image.cycle_complex",
)
#: M5a's 9 exempt ids (6.1): the Colormap and Contrast radios, in menu order, and Square Pixels.
M5A_EXEMPT = (
    "image.cmap_viridis",
    "image.cmap_magma",
    "image.cmap_gray",
    "image.cmap_diverging",
    "image.contrast_auto",
    "image.contrast_minmax",
    "image.contrast_visible",
    "image.contrast_custom",
    "image.square_pixels",
)
#: 6.1's menu texts of the M5a actions.
M5A_TEXTS = {
    "view.center_image": "Show Image",
    "view.column_stats": "Show Column Statistics",
    "data.export": "Export Data…",
    "image.actual_pixels": "Actual Pixels",
    "image.cycle_colormap": "Cycle Colormap",
    "image.cycle_contrast": "Cycle Contrast",
    "image.auto_contrast_visible": "Fit Contrast to Visible Area",
    "image.colorbar": "Show Color Bar",
    "image.show_in_data": "Show Pixel in Data",
    "image.export_png": "Export Image as PNG…",
    "image.cycle_complex": "Cycle Complex Part",
    "image.cmap_viridis": "Viridis",
    "image.cmap_magma": "Magma",
    "image.cmap_gray": "Gray",
    "image.cmap_diverging": "Blue–White–Red",
    "image.contrast_auto": "Auto (1–99 %)",
    "image.contrast_minmax": "Min to Max",
    "image.contrast_visible": "Visible Area",
    "image.contrast_custom": "Custom",
    "image.square_pixels": "Square Pixels",
}
#: The checkable M5a actions (6.1), radios and Square Pixels included.
M5A_CHECKABLE = ("view.column_stats", "image.colorbar", *M5A_EXEMPT)
#: The four actions 5b adds, all with a shortcut (6.1): what sh2_shortcuts.py checked [SH2].
M5B_SHORTCUT_IDS = (
    "view.command_palette",
    "edit.search_file",
    "view.search_results",
    "edit.settings",
)
#: 6.1's menu texts of the 5b actions.
M5B_TEXTS = {
    "view.command_palette": "Command Palette…",
    "edit.search_file": "Search Whole File…",
    "view.search_results": "Show Search Results",
    "edit.settings": "Settings…",
}
#: The checkable 5b action (6.1; the window persists it as ``sidebar/search_shown``).
M5B_CHECKABLE = ("view.search_results",)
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
    # M2's five, plus the Number Format radios (M3 6.1, 11.1 #11), plus M4's radios and Clear
    # Plot Cache… (M4 6.1, 11.1 #19), plus M5a's radios and Square Pixels (M5a 6.1, 11.1 #11)
    assert M2_EXEMPT | set(DATA_FORMAT_IDS) | set(M4_EXEMPT) | set(M5A_EXEMPT) == SHORTCUT_EXEMPT
    assert set(PLOT_RADIO_IDS) | {"plot.clear_cache"} == set(M4_EXEMPT)
    assert PLOT_RADIO_IDS == PLOT_TYPE_IDS + PLOT_COMPLEX_IDS == M4_EXEMPT[:-1]
    assert IMAGE_RADIO_IDS == IMAGE_COLORMAP_IDS + IMAGE_CONTRAST_IDS == M5A_EXEMPT[:-1]
    assert DATA_FORMAT_IDS == FORMAT_IDS
    assert len(DATA_FORMAT_IDS) == 3 + (FLOAT_DECIMALS_MAX + 1) + 3 + len(SEPARATORS) == 29


@pytest.mark.parametrize("platform", PLATFORMS)
def test_reserved_keys_stay_unbound(
    registry_for: Callable[[str], ActionRegistry], platform: str
) -> None:
    """Backspace is deliberately not Back; Ctrl+F4, Ctrl+Ins, Alt+Enter and Shift+Backspace are
    not used. Ctrl/Cmd+G, reserved in M2, is Go to Row now (M3 6.1); Ctrl/Cmd+K and Cmd+,,
    reserved since M2 for the palette and Settings, are theirs now (5b 6.1)."""
    registry = registry_for(platform)
    bound = {s for a in registry.all().values() for s in shortcuts(a)}
    for seq in ("Backspace", "Ctrl+F4", "Ctrl+Ins", "Alt+Return"):
        assert portable(seq) not in bound, seq
    assert shortcuts(registry.action("view.command_palette")) == [portable("Ctrl+K")]
    assert shortcuts(registry.action("edit.settings")) == [portable("Ctrl+,")]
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
            # 5b 6.1: the TinyH5 menu's Settings… on macOS only
            "edit.settings": (
                QAction.MenuRole.PreferencesRole
                if platform == "darwin"
                else QAction.MenuRole.NoRole
            ),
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
    # the Plot menu (M4 6.1)
    assert registry.action("plot.plot").shortcut().toString(native) == "⌥⌘L"
    assert registry.action("plot.reset_zoom").shortcut().toString(native) == "⌘0"
    assert registry.action("plot.export_png").shortcut().toString(native) == "⇧⌘E"
    assert registry.action("plot.plot_selected").shortcut().toString(native) == "⌥⇧⌘L"
    assert registry.action("view.center_plot").toolTip() == "Show Plot (⌥⌘2)"
    # the Image menu and M5a's View and Data entries (6.1)
    assert registry.action("view.center_image").toolTip() == "Show Image (⌥⌘3)"
    assert registry.action("view.column_stats").shortcut().toString(native) == "⌥⌘S"
    assert registry.action("data.export").toolTip() == "Export Data… (⌘E)"
    assert registry.action("image.actual_pixels").shortcut().toString(native) == "⌥⌘Z"
    assert registry.action("image.cycle_colormap").shortcut().toString(native) == "⌥⇧⌘K"
    assert registry.action("image.export_png").shortcut().toString(native) == "⌥⇧⌘I"
    assert registry.action("image.square_pixels").toolTip() == "Square Pixels"  # exempt
    # 5b 6.1 (8.2: native shortcut text, "⇧⌘F" on darwin)
    assert registry.action("edit.search_file").shortcut().toString(native) == "⇧⌘F"
    assert registry.action("view.command_palette").shortcut().toString(native) == "⌘K"
    assert registry.action("view.search_results").shortcut().toString(native) == "⌥⌘4"
    assert registry.action("edit.settings").shortcut().toString(native) == "⌘,"
    assert registry.action("view.command_palette").toolTip() == "Command Palette… (⌘K)"
    assert registry.action("edit.settings").toolTip() == "Settings… (⌘,)"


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
    assert titles == ["File", "Edit", "Go", "View", "Data", "Plot", "Image", "Help"]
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
        *M4_CHECKABLE,
        *M5A_CHECKABLE,
        *M5B_CHECKABLE,
    ):
        assert registry.action(action_id).isCheckable(), action_id
    unchecked = (
        (set(M4_SHORTCUT_IDS) - set(M4_CHECKABLE))
        | (set(M5A_SHORTCUT_IDS) - set(M5A_CHECKABLE))
        | (set(M5B_SHORTCUT_IDS) - set(M5B_CHECKABLE))
    )
    assert not any(registry.action(i).isCheckable() for i in unchecked)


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


@pytest.mark.parametrize("platform", ["linux", "win32"])
def test_the_recent_menu_survives_a_focus_chain_walk_past_a_deleted_widget(
    registry_for: Callable[[str], ActionRegistry], host: QMainWindow, qtbot: QtBot, platform: str
) -> None:
    """CI run 1 on Linux: the window's Tab-order walk (``nextInFocusChain``) made shiboken's
    return-value heuristic put the window's menu bar under a banner in shiboken's parent
    tracking; when the banner was deleted, the wrappers of the Qt-made menu bar and menus were
    invalidated, and the next opened file's ``set_recent`` raised "Internal C++ object (QMenu)
    already deleted" while the menu was still shown. macOS has no menu bar in the window."""
    registry = registry_for(platform)
    central = QWidget(host)
    layout = QVBoxLayout(central)
    host.setCentralWidget(central)
    registry.build_menu_bar(host)
    registry.set_recent(["/data/a.h5"])
    host.show()
    qtbot.waitExposed(host)
    banner = QLineEdit(central)  # made after the window, deleted later (as a banner is)
    layout.addWidget(banner)
    chain: list[QWidget] = []
    widget = banner.nextInFocusChain()
    while widget is not None and widget is not banner and len(chain) < 100:
        chain.append(widget)
        widget = widget.nextInFocusChain()
    assert any(isinstance(w, QMenuBar) for w in chain)  # the menu bar is in the window's chain
    banner.deleteLater()
    qtbot.waitUntil(lambda: not shiboken6.isValid(banner), timeout=5_000)
    registry.set_recent(["/data/b.h5", "/data/a.h5"])
    menu = registry.recent_menu()
    assert menu is not None
    assert shiboken6.isValid(menu)
    assert host.findChild(QMenu, "menuRecent") is menu
    assert [a.data() for a in menu.actions()] == ["/data/b.h5", "/data/a.h5"]
    bar = registry.menu_bar()
    assert bar is not None
    assert shiboken6.isValid(bar)
    assert host.menuBar() is bar
    assert [a.text().replace("&", "") for a in bar.actions()] == [
        "File",
        "Edit",
        "Go",
        "View",
        "Data",
        "Plot",
        "Image",
        "Help",
    ]


def test_set_recent_after_the_window_and_its_menu_bar_are_deleted(icons_theme: Any) -> None:
    """Windows/Linux: the window owns the menu bar, so the "Open Recent" menu and its entries
    go with the window; a later ``set_recent`` (the registry's Python object outlives them)
    shows nothing and raises nothing."""
    window = QMainWindow()
    registry = ActionRegistry(icons_theme.icons, window, platform="linux")
    registry.build_menu_bar(window)
    registry.set_recent(["/data/a.h5"])
    assert len(registry.recent_actions()) == 1
    shiboken6.delete(window)
    registry.set_recent(["/data/b.h5", "/data/a.h5"])
    assert registry.recent_menu() is None
    assert registry.recent_actions() == []


# ---------------------------------------------------------------------------------------------
# context menu
# ---------------------------------------------------------------------------------------------
CONTEXT_ENTRIES: dict[Kind, list[str]] = {
    Kind.FILE: [
        "tree.toggle",
        "edit.copy_name",
        "edit.copy_path",
        "edit.search_file",  # 5b 6.2: after Copy Path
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
        "edit.search_file",  # 5b 6.2: after Copy Path
        "edit.copy_code",
        "view.collapse_all",
    ],
    Kind.DATASET: [
        "edit.copy_name",
        "edit.copy_path",
        "edit.search_file",
        "edit.copy_code",
        "view.collapse_all",
    ],
    Kind.DATATYPE: [
        "edit.copy_name",
        "edit.copy_path",
        "edit.search_file",
        "edit.copy_code",
        "view.collapse_all",
    ],
    Kind.SOFT: [
        "go.target",
        "edit.copy_name",
        "edit.copy_path",
        "edit.search_file",  # 5b 6.2: after Copy Path
        "edit.copy_code",
        "view.collapse_all",
    ],
    Kind.EXTERNAL: [
        "go.target",
        "file.open_target",
        "edit.copy_name",
        "edit.copy_path",
        "edit.search_file",  # 5b 6.2: after Copy Path
        "edit.copy_code",
        "view.collapse_all",
    ],
    Kind.BROKEN: [
        "edit.copy_name",
        "edit.copy_path",
        "edit.search_file",
        "edit.copy_code",
        "view.collapse_all",
    ],
    Kind.USER_LINK: [
        "edit.copy_name",
        "edit.copy_path",
        "edit.search_file",
        "edit.copy_code",
        "view.collapse_all",
    ],
    Kind.CYCLE: [
        "edit.copy_name",
        "edit.copy_path",
        "edit.search_file",
        "edit.copy_code",
        "view.collapse_all",
    ],
    Kind.UNKNOWN: [
        "edit.copy_name",
        "edit.copy_path",
        "edit.search_file",
        "edit.copy_code",
        "view.collapse_all",
    ],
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
def expected_plot_enabled(action_id: str, ctx: ActionContext) -> bool | None:
    """M4 4.5.4's enablement table, written out again; ``None`` for an action it does not
    name."""
    ready = ctx.plot_ready
    rules: dict[str, bool] = {
        "plot.plot": ctx.dataset_selected and (not ctx.grid_focus or ctx.grid_column_plottable),
        "plot.plot_selected": ctx.grid_shown and ctx.grid_plot_columns >= 1,
        "plot.plot_row": ctx.grid_matrix,
        "plot.use_as_x": ctx.grid_column_x,
        "plot.add_dataset": ctx.plot_shown and ready and ctx.plot_series < 8,
        "view.center_plot": ctx.dataset_selected,
        "view.data_below": True,
        "plot.log_x": ready and ctx.plot_kind != "histogram",
        "plot.type_line": ready and ctx.plot_line_ok,
        "plot.type_scatter": ready and ctx.plot_scatter_ok,
        "plot.type_density": ready,
        "plot.type_histogram": ready,
        "plot.more_bins": ctx.plot_kind == "histogram",
        "plot.fewer_bins": ctx.plot_kind == "histogram",
        "plot.cycle_complex": ctx.plot_complex,
        "plot.show_in_data": ctx.plot_point,
        "plot.right_axis": ctx.plot_series >= 2 and ctx.plot_kind == "line",
        "plot.clear_cache": ctx.plot_cache_known,
    }
    for action_id_ready in (
        "plot.reset_zoom",
        "plot.zoom_in",
        "plot.zoom_out",
        "plot.log_y",
        "plot.grid_lines",
        "plot.legend",
        "plot.cycle_type",
    ):
        rules[action_id_ready] = ready
    for zoom in ("plot.reset_zoom", "plot.zoom_in", "plot.zoom_out"):
        rules[zoom] = ready or ctx.image_ready  # M5a 6.3: they act on a ready image too
    for export in ("plot.export_png", "plot.export_svg", "plot.export_csv"):
        rules[export] = ready and ctx.plot_exportable
    for radio in PLOT_COMPLEX_IDS:
        rules[radio] = ctx.plot_complex
    return rules.get(action_id)


def expected_image_enabled(action_id: str, ctx: ActionContext) -> bool | None:
    """M5a 6.3's enablement table for the actions M5a adds, written out again; ``None`` for an
    action it does not name (the shared zoom, slice and Copy rules are in the M4 and M3 parts
    of :func:`expected_enabled`)."""
    ready = ctx.image_ready
    mapped = ready and not ctx.image_rgb
    rules: dict[str, bool] = {
        "view.center_image": ctx.image_available,
        "view.column_stats": True,
        "data.export": ctx.export_ready,
        "image.actual_pixels": ready,
        "image.square_pixels": ready,
        "image.export_png": ready,
        "image.cycle_colormap": mapped,
        "image.colorbar": mapped,
        "image.cycle_contrast": mapped,
        "image.auto_contrast_visible": mapped,
        "image.cycle_complex": ready and ctx.image_complex,
        "image.show_in_data": ctx.image_pixel,
    }
    for radio in IMAGE_RADIO_IDS:
        rules[radio] = mapped
    return rules.get(action_id)


def expected_search_enabled(action_id: str, ctx: ActionContext) -> bool | None:
    """5b 6.3's enablement table for the actions 5b adds, written out again; ``None`` for an
    action it does not name (Copy's widening is in :func:`expected_enabled`)."""
    rules: dict[str, bool] = {
        "view.command_palette": True,
        "view.search_results": True,
        "edit.settings": True,
        "edit.search_file": ctx.files >= 1,  # _NEEDS_FILES
    }
    return rules.get(action_id)


def expected_enabled(action_id: str, ctx: ActionContext) -> bool:
    """The enablement table of M2 4.16, M3 4.7, M4 4.5.4, M5a 6.3 and 5b 6.3, written out again
    (the test is the arbiter of the implementation's table)."""
    sel = ctx.selected
    kind = sel.kind if sel is not None else None
    more = kind in (Kind.MORE_BEFORE, Kind.MORE_AFTER)
    row_of_open = sel is not None and ctx.file_open and not more
    search = expected_search_enabled(action_id, ctx)
    if search is not None:
        return search
    image = expected_image_enabled(action_id, ctx)
    if image is not None:
        return image
    plot = expected_plot_enabled(action_id, ctx)
    if plot is not None:
        return plot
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
    if action_id in ("data.prev_slice", "data.next_slice", "data.play"):  # or an image stack
        return ctx.grid_sliders or (ctx.image_shown and ctx.image_stack)
    if action_id == "data.swap_dims":
        return ctx.grid_swappable
    if action_id == "data.hide_column":
        return ctx.grid_columns_visible >= 2
    if action_id == "data.show_columns":
        return ctx.grid_columns_hidden >= 1
    if action_id == "data.time_as_number":
        return ctx.grid_time_column
    if action_id == "edit.copy":  # M2 rule, or the grid has focus, or the plot's selection (M4),
        # or the focused image's selected pixel, or the focused statistics pane (M5a 6.3), or the
        # selected results of the focused search results list (5b 6.3)
        return (
            ctx.text_focus
            or sel is not None
            or ctx.grid_focus
            or (ctx.plot_focus and (ctx.plot_point or ctx.plot_bin))
            or (ctx.image_focus and ctx.image_pixel)
            or ctx.stats_focus
            or (ctx.search_focus and ctx.search_selection)
        )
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


PLOT_FLAGS = (
    "plot_shown",
    "plot_focus",
    "plot_ready",
    "plot_complex",
    "plot_point",
    "plot_bin",
    "plot_line_ok",
    "plot_scatter_ok",
    "plot_exportable",
    "plot_cache_known",
    "grid_column_plottable",
    "grid_column_x",
    "grid_matrix",
    "dataset_selected",
    "grid_shown",
    "grid_focus",
    "text_focus",
)
PLOT_KINDS = ("", "line", "scatter", "density", "histogram")


def plot_matrix() -> Iterator[ActionContext]:
    """M4's fields (4.5.4) over the tree selections: every flag flipped alone from the
    defaults, every chart kind, the series counts around the limit of 8, the plottable column
    counts, and 800 seeded random mixes (the full product is 2^17 x 5 x 5 x 4 x 3)."""
    selections: list[RowRef | None] = [None, ref_of(Kind.DATASET)]
    counts = {"plot_series": (0, 1, 2, 7, 8), "grid_plot_columns": (0, 1, 8, 10**6)}
    defaults = ActionContext(None, False, None, 0, 0, 0, False, False, False, False)
    bases: list[dict[str, Any]] = [{}]
    bases += [{flag: not getattr(defaults, flag)} for flag in PLOT_FLAGS]
    bases += [{"plot_kind": kind, "plot_ready": True} for kind in PLOT_KINDS]
    bases += [{name: value} for name, values in counts.items() for value in values]
    bases += [
        {"plot_shown": True, "plot_ready": True, "plot_series": n} for n in counts["plot_series"]
    ]
    rng = random.Random(20261112)
    for _ in range(800):
        mix: dict[str, Any] = {flag: rng.random() < 0.5 for flag in PLOT_FLAGS}
        mix["plot_kind"] = rng.choice(PLOT_KINDS)
        mix.update({name: rng.choice(values) for name, values in counts.items()})
        bases.append(mix)
    for i, fields in enumerate(bases):
        sel = selections[i % len(selections)]
        yield context(selected=sel, file_open=sel is not None, files=1, **fields)


@pytest.mark.parametrize("platform", PLATFORMS)
def test_enablement_table_of_the_plot_fields(
    registry_for: Callable[[str], ActionRegistry], platform: str
) -> None:
    """M4 4.5.4's table over the plot matrix, every action checked against the full table
    (M2, M3 and M4 rules together), and the corners spelled out."""
    registry = registry_for(platform)
    checked = 0
    for ctx in plot_matrix():
        registry.update_state(ctx)
        for action_id, action in registry.all().items():
            assert action.isEnabled() == expected_enabled(action_id, ctx), (action_id, ctx)
            checked += 1
    assert checked > 100_000
    a = registry.action
    # defaults: nothing shown, nothing selected
    registry.update_state(context())
    assert a("view.data_below").isEnabled()  # always (checkable, persisted)
    assert a("plot.clear_cache").isEnabled()  # plot_cache_known defaults to True
    for action_id in (*M4_SHORTCUT_IDS, *PLOT_RADIO_IDS):
        if action_id != "view.data_below":
            assert not a(action_id).isEnabled(), action_id
    # Plot on the grid's column: only when that column can be plotted
    registry.update_state(context(dataset_selected=True))
    assert a("plot.plot").isEnabled()
    assert a("view.center_plot").isEnabled()
    registry.update_state(context(dataset_selected=True, grid_focus=True))
    assert not a("plot.plot").isEnabled()
    registry.update_state(
        context(dataset_selected=True, grid_focus=True, grid_column_plottable=True)
    )
    assert a("plot.plot").isEnabled()
    # Add Dataset… up to the 8-series limit
    base = {"plot_shown": True, "plot_ready": True}
    registry.update_state(context(**base, plot_series=7))
    assert a("plot.add_dataset").isEnabled()
    registry.update_state(context(**base, plot_series=8))
    assert not a("plot.add_dataset").isEnabled()
    # a histogram: Log X off with its reason, the bins on, Show Series on Right Axis off
    registry.update_state(context(**base, plot_kind="histogram", plot_series=3))
    assert not a("plot.log_x").isEnabled()
    assert a("plot.log_x").toolTip() == LOG_X_HISTOGRAM_TIP
    assert a("plot.log_x").statusTip() == LOG_X_HISTOGRAM_TIP
    assert a("plot.more_bins").isEnabled()
    assert a("plot.fewer_bins").isEnabled()
    assert not a("plot.right_axis").isEnabled()
    registry.update_state(context(**base, plot_kind="line", plot_series=2))
    assert a("plot.log_x").isEnabled()
    assert a("plot.log_x").toolTip().startswith("Logarithmic X Axis (")
    assert a("plot.right_axis").isEnabled()
    assert not a("plot.more_bins").isEnabled()
    # X not sorted, too many points for a scatter
    registry.update_state(context(**base, plot_line_ok=False, plot_scatter_ok=False))
    assert not a("plot.type_line").isEnabled()
    assert not a("plot.type_scatter").isEnabled()
    assert a("plot.type_density").isEnabled()
    assert a("plot.type_histogram").isEnabled()
    # Copy of the readout: the focused plot's selected point, bar or bin
    for flag in ("plot_point", "plot_bin"):
        registry.update_state(context(plot_focus=True, **{flag: True}))
        assert a("edit.copy").isEnabled(), flag
    registry.update_state(context(plot_focus=True))
    assert not a("edit.copy").isEnabled()
    registry.update_state(context(plot_point=True))
    assert not a("edit.copy").isEnabled()
    assert a("plot.show_in_data").isEnabled()
    # Plot Selected on the grid (also below the plot: grid_shown, 4.5.5)
    registry.update_state(context(grid_shown=True, grid_plot_columns=1))
    assert a("plot.plot_selected").isEnabled()
    registry.update_state(context(grid_shown=False, grid_plot_columns=10**6))
    assert not a("plot.plot_selected").isEnabled()
    registry.update_state(context(plot_cache_known=False))
    assert not a("plot.clear_cache").isEnabled()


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
    All, Go gains Go to Row…, View gains Show Data / Show Summary; Focus Center is renamed.
    M5a 6.2: Export Data… first in Data, then a separator; Show Column Statistics after Show
    Data Below Plot and Show Image after Show Summary in View."""
    registry = registry_for(platform)
    bar = registry.build_menu_bar(host)
    data = submenu(bar, "menuData")
    assert menu_ids(data) == [
        "data.export",
        "-",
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
        "edit.search_file",  # 5b 6.2: after Filter Tree
        "edit.goto_path",
        "-",
        "edit.settings",  # 5b 6.2: last, after a separator
    ]
    assert menu_ids(submenu(bar, "menuGo"))[-2:] == ["-", "data.goto_row"]
    view = menu_ids(submenu(bar, "menuView"))
    assert view[:14] == [  # M4 4.5.4: Show Plot after Show Data, Show Data Below Plot after it
        "view.command_palette",  # 5b 6.2: first, then a separator
        "-",
        "view.sidebar",
        "view.inspector",
        "view.search_results",  # 5b 6.2: after Show Inspector
        "-",
        "view.center_data",
        "view.center_plot",
        "view.data_below",
        "view.column_stats",  # M5a 6.2: after Show Data Below Plot
        "view.center_summary",
        "view.center_image",  # M5a 6.2: after Show Summary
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
            "plot.plot",  # M4 4.5.4
            "plot.plot_selected",
            "data.export",  # M5a 6.2: after Plot Selected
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
        "header": [
            "plot.plot",  # M4 4.5.4
            "plot.plot_selected",
            "data.export",  # M5a 6.2: after Plot Selected
            "plot.use_as_x",
            "-",
            *GRID_COLUMN_ACTION_IDS,
        ],
        # not a matrix: no Plot Row; M5a 6.2: Export Data… before Select All
        "index": ["data.export", "data.select_all", "data.pin_index"],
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
    # a matrix's index menu starts with Plot Row (M4 4.5.4); the corner's is unchanged
    registry.update_state(context(grid_matrix=True))
    for area, want in (
        ("index", ["plot.plot_row", "-", "data.export", "data.select_all", "data.pin_index"]),
        ("corner", ["data.select_all", "data.pin_index"]),
    ):
        menu = registry.grid_context_menu(area, host)  # type: ignore[arg-type]
        try:
            assert menu_ids(menu) == want, area
            for action in walk_menu(menu):
                assert registry.action(action.objectName()) is action
                assert action.shortcuts(), action.objectName()
        finally:
            shiboken6.delete(menu)
    assert registry.action("plot.plot_row").isEnabled()
    with pytest.raises(ValueError, match="grid area"):
        registry.grid_context_menu("rows", host)  # type: ignore[arg-type]
    # go.target is not how a reference cell is followed (Return or a click is, 4.4.7)
    assert all("go.target" not in want for want in expected.values())


@pytest.mark.parametrize("platform", PLATFORMS)
def test_plot_menu_follows_section_6_1(
    registry_for: Callable[[str], ActionRegistry], host: QMainWindow, platform: str
) -> None:
    """Plot between Data and Help (4.5.4): 6.1's entries in the table's order in groups, each
    Cycle action followed by its radio submenu, Clear Plot Cache… last; 6.1's texts; the radios
    are exclusive groups with Line and Magnitude checked at start."""
    registry = registry_for(platform)
    bar = registry.build_menu_bar(host)
    plot = submenu(bar, "menuPlot")
    assert menu_ids(plot) == [
        "plot.plot",
        "plot.plot_selected",
        "plot.plot_row",
        "plot.use_as_x",
        "-",
        "plot.show_in_data",
        "-",
        "plot.reset_zoom",
        "plot.zoom_in",
        "plot.zoom_out",
        "-",
        "plot.log_x",
        "plot.log_y",
        "plot.grid_lines",
        "plot.legend",
        "plot.right_axis",
        "-",
        "plot.cycle_type",
        "menu:menuChartType",
        "plot.cycle_complex",
        "menu:menuComplexPart",
        "plot.more_bins",
        "plot.fewer_bins",
        "-",
        "plot.export_png",
        "plot.export_svg",
        "plot.export_csv",
        "-",
        "plot.add_dataset",
        "-",
        "plot.clear_cache",
    ]
    assert menu_ids(submenu(plot, "menuChartType")) == list(PLOT_TYPE_IDS)
    assert menu_ids(submenu(plot, "menuComplexPart")) == list(PLOT_COMPLEX_IDS)
    assert [a.text().replace("&", "") for a in plot.actions() if a.menu() is not None] == [
        "Chart Type",
        "Complex Part",
    ]
    order = [a.objectName() for a in walk_menu(plot)]
    assert set(order) == set(M4_SHORTCUT_IDS + M4_EXEMPT) - {"view.center_plot", "view.data_below"}
    assert [i for i in ACTION_IDS if i.startswith("plot.")] == order  # ACTION_IDS: menu order
    for action_id, text in M4_TEXTS.items():
        assert registry.action(action_id).text() == text, action_id
    registry.update_state(context(plot_ready=True, plot_complex=True))  # (a disabled one stays)
    for group in (PLOT_TYPE_IDS, PLOT_COMPLEX_IDS):
        assert [registry.action(i).isChecked() for i in group] == [True, False, False, False]
        registry.action(group[2]).trigger()
        assert [registry.action(i).isChecked() for i in group] == [False, False, True, False]
        registry.action(group[2]).trigger()  # a radio stays checked when chosen again
        assert registry.action(group[2]).isChecked()


@pytest.mark.parametrize("platform", PLATFORMS)
def test_plot_context_menu_holds_registry_actions_only(
    registry_for: Callable[[str], ActionRegistry], host: QMainWindow, platform: str
) -> None:
    registry = registry_for(platform)
    menu = registry.plot_context_menu(host)
    try:
        assert menu_ids(menu) == [
            "plot.reset_zoom",
            "plot.zoom_in",
            "plot.zoom_out",
            "-",
            "plot.show_in_data",
            "edit.copy",
            "-",
            "plot.log_x",
            "plot.log_y",
            "plot.grid_lines",
            "plot.legend",
            "-",
            "plot.add_dataset",
            "-",
            "plot.export_png",
            "plot.export_svg",
            "plot.export_csv",
        ]
        assert menu.objectName() == "plotContextMenu"
        assert menu.accessibleName() == "Plot actions"
        assert menu.testAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        for action in walk_menu(menu):
            assert registry.action(action.objectName()) is action
            assert action.shortcuts(), action.objectName()  # every entry has a key
    finally:
        shiboken6.delete(menu)


def test_plot_radios_cycles_and_bins(registry_for: Callable[[str], ActionRegistry]) -> None:
    """The radios' values, Cycle Chart Type skipping disabled radios, Cycle Complex Part, the
    bins steps through ``BIN_CHOICES``, and the checked radios following the plot."""
    assert [chart_for_radio(i) for i in PLOT_TYPE_IDS] == [
        "line",
        "scatter",
        "density",
        "histogram",
    ]
    assert [part_for_radio(i) for i in PLOT_COMPLEX_IDS] == [
        Selector.ABS,
        Selector.PHASE,
        Selector.REAL,
        Selector.IMAG,
    ]
    for bad in ("plot.cycle_type", "plot.type_line ", "data.float_auto"):
        with pytest.raises(KeyError):
            chart_for_radio(bad)
        with pytest.raises(KeyError):
            part_for_radio(bad)
    # line -> scatter -> density -> histogram -> line, skipping disabled radios (6.1)
    seen = ["line"]
    for _ in range(4):
        seen.append(cycled_chart(seen[-1]))
    assert seen == ["line", "scatter", "density", "histogram", "line"]
    assert cycled_chart("line", scatter_ok=False) == "density"
    assert cycled_chart("histogram", line_ok=False) == "scatter"
    assert cycled_chart("histogram", line_ok=False, scatter_ok=False) == "density"
    assert cycled_chart("density", line_ok=False, scatter_ok=False) == "histogram"
    assert cycled_chart("scatter", line_ok=False, scatter_ok=False) == "density"
    assert cycled_chart("") == "line"
    assert cycled_chart("", line_ok=False) == "scatter"
    parts: list[Selector] = [Selector.ABS]
    for _ in range(4):
        parts.append(cycled_part(parts[-1]))
    assert parts == [Selector.ABS, Selector.PHASE, Selector.REAL, Selector.IMAG, Selector.ABS]
    assert cycled_part(Selector.VALUE) == Selector.ABS
    assert cycled_part("imag") == Selector.ABS
    # bins: the next and previous BIN_CHOICES entry, held at both ends
    assert BIN_CHOICES[0] == 10
    assert BIN_CHOICES[-1] == 2_400
    for i, bins in enumerate(BIN_CHOICES):
        assert stepped_bins(bins, 1) == BIN_CHOICES[min(i + 1, len(BIN_CHOICES) - 1)]
        assert stepped_bins(bins, -1) == BIN_CHOICES[max(i - 1, 0)]
    assert stepped_bins(101, 1) == BIN_CHOICES[BIN_CHOICES.index(100) + 1]  # snapped first
    assert stepped_bins(10**9, 1) == 2_400
    assert stepped_bins(-5, -1) == 10
    # checked radios: the chart drawn (plot_kind) and the part the window sets
    registry = registry_for("linux")
    a = registry.action
    for chart, radio in zip(
        ("scatter", "density", "histogram", "line"),
        PLOT_TYPE_IDS[1:] + PLOT_TYPE_IDS[:1],
        strict=True,
    ):
        registry.update_state(context(plot_ready=True, plot_kind=chart))
        assert [i for i in PLOT_TYPE_IDS if a(i).isChecked()] == [radio]
    registry.update_state(context())  # no plot: the last chart stays checked
    assert [i for i in PLOT_TYPE_IDS if a(i).isChecked()] == ["plot.type_line"]
    triggered: list[bool] = []
    for radio_id in PLOT_RADIO_IDS:
        a(radio_id).triggered.connect(triggered.append)
    for part, radio in zip(
        (Selector.IMAG, "phase", Selector.REAL, Selector.ABS),
        ("plot.complex_imag", "plot.complex_phase", "plot.complex_real", "plot.complex_magnitude"),
        strict=True,
    ):
        registry.set_plot_part(part)
        assert [i for i in PLOT_COMPLEX_IDS if a(i).isChecked()] == [radio]
    registry.set_plot_part(Selector.VALUE)  # a real series: unchanged
    assert [i for i in PLOT_COMPLEX_IDS if a(i).isChecked()] == ["plot.complex_magnitude"]
    registry.update_state(context(plot_ready=True, plot_kind="histogram"))
    assert triggered == []  # neither runs a handler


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


#: Reserved for later milestones: none since 5b, whose command palette (⌘K / Ctrl+K) and Settings
#: (⌘, / Ctrl+,) took the two sequences M2-M5a kept free [RV3][SH2].
RESERVED_LATER: tuple[str, ...] = ()
#: OS-reserved sequences an action may own because the OS reserves them for exactly it: macOS
#: keeps ⌘, for an app's Settings… (5b 6.1) [SH2].
RESERVED_OWNERS: dict[str, dict[str, str]] = {"darwin": {"Ctrl+,": "edit.settings"}}
#: Keys the plot view handles itself while it has focus (6.2), and the series list's Delete and
#: Backspace (rule 0.20, rv03_shortcuts.py's PLOT_KEYS).
PLOT_KEYS = (
    "R", "+", "=", "-", "Left", "Right", "Up", "Down", "Shift+Left", "Shift+Right", "Shift+Up",
    "Shift+Down", "Home", "End", "Return", "Enter", "Escape", "Menu", "Shift+F10", "Tab",
    "Shift+Tab", "Ctrl+Left", "Ctrl+Right", "Space", "PgUp", "PgDown", "Delete", "Backspace",
)  # fmt: skip
_NAV_KEYS = {
    "Home", "End", "Up", "Down", "Left", "Right", "PgUp", "PgDown", "Tab", "Space", "Return",
    "Enter", "Esc", "Escape",
}  # fmt: skip


def _shortcut_problems(
    registry: ActionRegistry, platform: str, ids: tuple[str, ...] = M4_SHORTCUT_IDS
) -> list[str]:
    """rv03_shortcuts.py's checks of the 23 M4 actions with shortcuts (and sh1_shortcuts.py's
    of M5a's 11, ``ids``), on the live table: a sequence of ``ids`` that is a grid key is a
    problem too (the grid takes over M2's override list only)."""
    reserved = {portable(r) for r in RESERVED[platform]}
    later = {portable(r) for r in RESERVED_LATER}
    permitted = {portable(k): v for k, v in RESERVED_OWNERS.get(platform, {}).items()}
    grid = grid_keys()
    owners: dict[str, list[str]] = {}
    for action_id, action in registry.all().items():
        for seq in shortcuts(action):
            owners.setdefault(seq, []).append(action_id)
    problems: list[str] = []
    for action_id in ids:
        seqs = shortcuts(registry.action(action_id))
        if not seqs:
            problems.append(f"{action_id} has no shortcut")
        for seq in seqs:
            if not seq:
                problems.append(f"{action_id} does not parse")
            if len(owners[seq]) > 1:
                problems.append(f"{action_id} {seq} collides with {owners[seq]}")
            if seq in reserved and permitted.get(seq) != action_id:
                problems.append(f"{action_id} {seq} is reserved by the OS")
            if seq in later:
                problems.append(f"{action_id} {seq} is reserved for a later milestone")
            if platform != "darwin" and "Ctrl+Alt" in seq:
                problems.append(f"{action_id} {seq} uses Ctrl+Alt (AltGr on Windows/Linux)")
            key = "+" if seq.endswith("++") else seq.split("+")[-1]
            mods = seq[: -len(key)].rstrip("+")
            if "Shift" in mods and key.isdigit():
                problems.append(f"{action_id} {seq} is a shifted digit (layout dependent)")
            if not mods and (key in _NAV_KEYS or len(key) == 1):
                problems.append(f"{action_id} {seq} is a plain key (rule 0.20)")
            if platform == "darwin" and key in ("=", "-", "8", "\\") and mods == "Ctrl+Alt":
                problems.append(f"{action_id} {seq} is a macOS Zoom key")
            if seq in grid:
                problems.append(f"{action_id} {seq} is a grid key")
    problems.extend(
        f"the plot key {portable(key)} is bound to {owner}"
        for key in PLOT_KEYS
        for owner in owners.get(portable(key), [])
        if not owner.startswith("tree.")  # the tree view's own widget shortcuts
    )
    return problems


@pytest.mark.parametrize("platform", PLATFORMS)
def test_m4_shortcuts_pass_the_os_and_layout_checks(
    registry_for: Callable[[str], ActionRegistry], platform: str
) -> None:
    """rv03_shortcuts.py folded in [RV3]: the 23 M4 actions with shortcuts and the 9 exempt
    ones against the live table (121 actions then, 141 with M5a's): 0 problems on darwin, win32
    and linux; only Zoom In and Zoom Out use layout-dependent punctuation (11.2); no menu
    sequence is a grid key beyond M3's override list."""
    registry = registry_for(platform)
    assert len(ACTION_IDS) == 89 + len(M4_SHORTCUT_IDS) + len(M4_EXEMPT) + 20 + 4 == 145
    assert _shortcut_problems(registry, platform) == []
    punctuation = sorted(
        action_id
        for action_id in M4_SHORTCUT_IDS
        for seq in shortcuts(registry.action(action_id))
        if seq.split("+")[-1] in ("=", "-", "[", "]", ".", "\\") or seq.endswith("++")
    )
    assert punctuation == ["plot.zoom_in", "plot.zoom_out"]
    takeovers = {
        seq: action_id for seq, action_id in menu_sequences(registry).items() if seq in grid_keys()
    }
    assert takeovers == {portable(k): v for k, v in GRID_OVERRIDES[platform].items()}


@pytest.mark.parametrize("platform", PLATFORMS)
def test_the_shortcut_check_finds_planted_problems(
    registry_for: Callable[[str], ActionRegistry], platform: str
) -> None:
    """The folded check is not vacuous: a collision, an OS-reserved and a later-reserved
    sequence, AltGr, a shifted digit, a plain key and a bound plot key are each reported."""
    registry = registry_for(platform)
    planted = {
        "plot.plot": "Ctrl+O",  # collides with file.open
        "plot.plot_row": RESERVED[platform][0],
        "plot.use_as_x": "Ctrl+K",
        "plot.legend": "Ctrl+Alt+K" if platform != "darwin" else "Ctrl+Alt+=",
        "plot.more_bins": "Ctrl+Shift+5" if platform != "darwin" else "Alt+Shift+5",
        "plot.fewer_bins": "R",
    }
    for action_id, seq in planted.items():
        registry.action(action_id).setShortcuts([QKeySequence(seq)])
    registry.action("view.memory").setShortcuts([QKeySequence("Delete")])
    problems = _shortcut_problems(registry, platform)
    for action_id in planted:
        assert any(p.startswith(action_id) for p in problems), (action_id, problems)
    assert any("bound to view.memory" in p for p in problems), problems


# ---------------------------------------------------------------------------------------------
# Milestone 5a: the Image menu, the image's context menu, the radios, the enablement of 6.3 and
# the shortcut check of sh1_shortcuts.py [SH1]
# ---------------------------------------------------------------------------------------------
#: The image canvas's own keys (6.4): none may be a window sequence on any platform [SH1].
IMAGE_KEYS = (
    "R", "Home", "1", "+", "=", "-", "Left", "Right", "Up", "Down", "Shift+Left", "Shift+Right",
    "Shift+Up", "Shift+Down", "Return", "Enter", "Escape", "Menu", "Shift+F10", "Tab",
    "Shift+Tab", "PgUp", "PgDown",
)  # fmt: skip


def _image_key_problems(registry: ActionRegistry) -> list[str]:
    """sh1_shortcuts.py's last check: an image key of 6.4 bound to a window action (``tree.*``
    are the tree view's own widget shortcuts, not window sequences)."""
    sequences = menu_sequences(registry)
    return [
        f"image key {key} is bound to {sequences[portable(key)]}"
        for key in IMAGE_KEYS
        if portable(key) in sequences
    ]


@pytest.mark.parametrize("platform", PLATFORMS)
def test_m5a_shortcuts_pass_the_os_and_layout_checks(
    registry_for: Callable[[str], ActionRegistry], platform: str
) -> None:
    """sh1_shortcuts.py folded in [SH1]: the 11 M5a actions with shortcuts against the live
    table (141 actions): no collision, no OS-reserved or 5b-reserved sequence (⌘K, ⌘,), no
    Ctrl+Alt on Windows/Linux, no shifted digit, no plain key, no macOS Zoom key, no grid or
    plot key; no image key of 6.4 is a window sequence; 0 problems on each platform. The M5a
    actions add no layout-dependent punctuation and nothing to the grid's override list."""
    registry = registry_for(platform)
    assert len(ACTION_IDS) == 121 + len(M5A_SHORTCUT_IDS) + len(M5A_EXEMPT) + 4 == 145
    assert len([i for i in ACTION_IDS if i in SHORTCUT_EXEMPT]) == 9 + 29 + 9 + 5 == 52
    assert _shortcut_problems(registry, platform, M5A_SHORTCUT_IDS) == []
    assert _image_key_problems(registry) == []
    for action_id in M5A_SHORTCUT_IDS:
        seqs = shortcuts(registry.action(action_id))
        assert len(seqs) == 1, (action_id, seqs)
        last = seqs[0].split("+")[-1]
        assert last not in ("=", "-", "[", "]", ".", "\\", ","), (action_id, seqs)
    takeovers = {
        seq: action_id for seq, action_id in menu_sequences(registry).items() if seq in grid_keys()
    }
    assert takeovers == {portable(k): v for k, v in GRID_OVERRIDES[platform].items()}


@pytest.mark.parametrize("platform", PLATFORMS)
def test_the_m5a_shortcut_check_finds_planted_problems(
    registry_for: Callable[[str], ActionRegistry], platform: str
) -> None:
    """The folded SH1 check is not vacuous: a collision, an OS-reserved and a 5b-reserved
    sequence, AltGr (a macOS Zoom key there), a shifted digit, a plain key, a grid key and an
    image key bound to a window action are each reported."""
    registry = registry_for(platform)
    planted = {
        "view.center_image": "Ctrl+O",  # collides with file.open
        "view.column_stats": RESERVED[platform][0],
        "data.export": "Ctrl+,",
        "image.actual_pixels": "Ctrl+Alt+K" if platform != "darwin" else "Ctrl+Alt+-",
        "image.cycle_colormap": "Ctrl+Shift+5" if platform != "darwin" else "Alt+Shift+5",
        "image.cycle_contrast": "X",
        "image.colorbar": "Shift+PgDown",  # the grid extends its selection with it
    }
    for action_id, seq in planted.items():
        registry.action(action_id).setShortcuts([QKeySequence(seq)])
    registry.action("view.memory").setShortcuts([QKeySequence("1")])
    problems = _shortcut_problems(registry, platform, M5A_SHORTCUT_IDS)
    for action_id in planted:
        assert any(p.startswith(action_id) for p in problems), (action_id, problems)
    assert any(p.endswith("is a grid key") for p in problems), problems
    assert _image_key_problems(registry) == ["image key 1 is bound to view.memory"]


@pytest.mark.parametrize("platform", PLATFORMS)
def test_image_menu_follows_section_6_2(
    registry_for: Callable[[str], ActionRegistry], host: QMainWindow, platform: str
) -> None:
    """Image between Plot and Help (6.2): Zoom In, Zoom Out, Reset Zoom (the plot's actions),
    Actual Pixels, Square Pixels; the Colormap submenu and Cycle Colormap, the Contrast submenu
    and Cycle Contrast, Fit Contrast to Visible Area, Show Color Bar, Cycle Complex Part; the
    slice actions (Data's); Show Pixel in Data, Export Image as PNG…. 6.1's texts; ACTION_IDS
    lists the image ids in menu order; the radios are exclusive groups."""
    registry = registry_for(platform)
    bar = registry.build_menu_bar(host)
    image = submenu(bar, "menuImage")
    assert menu_ids(image) == [
        "plot.zoom_in",
        "plot.zoom_out",
        "plot.reset_zoom",
        "image.actual_pixels",
        "image.square_pixels",
        "-",
        "menu:menuColormap",
        "image.cycle_colormap",
        "menu:menuContrast",
        "image.cycle_contrast",
        "image.auto_contrast_visible",
        "image.colorbar",
        "image.cycle_complex",
        "-",
        "data.prev_slice",
        "data.next_slice",
        "data.play",
        "-",
        "image.show_in_data",
        "image.export_png",
    ]
    assert menu_ids(submenu(image, "menuColormap")) == list(IMAGE_COLORMAP_IDS)
    assert menu_ids(submenu(image, "menuContrast")) == list(IMAGE_CONTRAST_IDS)
    assert [a.text().replace("&", "") for a in image.actions() if a.menu() is not None] == [
        "Colormap",
        "Contrast",
    ]
    order = [a.objectName() for a in walk_menu(image)]
    assert [i for i in ACTION_IDS if i.startswith("image.")] == [
        i for i in order if i.startswith("image.")
    ]
    assert set(order) - {"plot.zoom_in", "plot.zoom_out", "plot.reset_zoom"} - {
        "data.prev_slice",
        "data.next_slice",
        "data.play",
    } == set(M5A_SHORTCUT_IDS + M5A_EXEMPT) - {
        "view.center_image",
        "view.column_stats",
        "data.export",
    }
    for action_id, text in M5A_TEXTS.items():
        assert registry.action(action_id).text() == text, action_id
    # Cycle Complex Part keeps the plot's text in the Image menu (6.1), with its own key
    assert (
        registry.action("image.cycle_complex").text()
        == registry.action("plot.cycle_complex").text()
    )
    registry.update_state(context(image_ready=True))  # (a disabled radio stays checkable)
    for group in (IMAGE_COLORMAP_IDS, IMAGE_CONTRAST_IDS):
        assert [registry.action(i).isChecked() for i in group] == [True, False, False, False]
        registry.action(group[3]).trigger()
        assert [registry.action(i).isChecked() for i in group] == [False, False, False, True]
        registry.action(group[3]).trigger()  # a radio stays checked when chosen again
        assert registry.action(group[3]).isChecked()


@pytest.mark.parametrize("platform", PLATFORMS)
def test_image_context_menu_holds_registry_actions_only(
    registry_for: Callable[[str], ActionRegistry], host: QMainWindow, platform: str
) -> None:
    """6.2's image menu (objectName ``imageContextMenu``): registry actions only, shared with
    the menu bar (the radios in submenus of its own); every entry has a key unless exempt; it
    deletes itself, its submenus with it (their ``destroyed`` is emitted). A submenu wrapper is
    looked up when used and never held across ``QAction.menu()`` calls: in PySide6 6.9 a fresh
    wrapper that ``menu()`` returns invalidates other submenu wrappers when it is collected (the
    menus themselves stay alive)."""
    registry = registry_for(platform)
    bar = registry.build_menu_bar(host)
    menu = registry.image_context_menu(host)
    destroyed: list[str] = []
    try:
        assert menu_ids(menu) == [
            "plot.reset_zoom",
            "plot.zoom_in",
            "plot.zoom_out",
            "image.actual_pixels",
            "image.square_pixels",
            "-",
            "menu:imageColormapMenu",
            "menu:imageContrastMenu",
            "image.auto_contrast_visible",
            "image.colorbar",
            "-",
            "image.show_in_data",
            "edit.copy",
            "-",
            "image.export_png",
        ]
        assert menu_ids(submenu(menu, "imageColormapMenu")) == list(IMAGE_COLORMAP_IDS)
        assert menu_ids(submenu(menu, "imageContrastMenu")) == list(IMAGE_CONTRAST_IDS)
        assert menu.objectName() == "imageContextMenu"
        assert menu.accessibleName() == "Image actions"
        assert menu.testAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        assert [a.text().replace("&", "") for a in menu.actions() if a.menu() is not None] == [
            "Colormap",
            "Contrast",
        ]
        for action in walk_menu(menu):
            name = action.objectName()
            assert registry.action(name) is action
            if name not in SHORTCUT_EXEMPT:
                assert action.shortcuts(), name
        # a radio chosen in the context menu is the one checked in the menu bar
        registry.update_state(context(image_ready=True))
        registry.action("image.cmap_magma").trigger()
        bar_colormaps = submenu(submenu(bar, "menuImage"), "menuColormap")
        assert [a.isChecked() for a in bar_colormaps.actions()] == [False, True, False, False]
        for name in ("imageColormapMenu", "imageContrastMenu"):
            sub = submenu(menu, name)
            assert sub.parent() is menu  # a child: deleted with the menu
            sub.destroyed.connect(lambda *_a, n=name: destroyed.append(n))
    finally:
        shiboken6.delete(menu)
    assert sorted(destroyed) == ["imageColormapMenu", "imageContrastMenu"]
    assert registry.action("image.cmap_magma").isChecked()  # the actions outlive the menu
    assert registry.action("image.cmap_magma").isEnabled()


def test_image_radios_and_their_checked_states(
    registry_for: Callable[[str], ActionRegistry],
) -> None:
    """The radios' values (the image model's names), their start states (the settings'
    defaults, as Show Color Bar and Show Column Statistics) and the setters, which check without
    running a handler and ignore unknown names; ``update_state`` leaves them alone."""
    assert [colormap_for_radio(i) for i in IMAGE_COLORMAP_IDS] == list(COLORMAP_NAMES)
    assert [contrast_for_radio(i) for i in IMAGE_CONTRAST_IDS] == list(CONTRAST_MODES)
    assert list(COLORMAP_NAMES) == ["viridis", "magma", "gray", "diverging"]
    assert list(CONTRAST_MODES) == ["auto", "minmax", "visible", "custom"]
    for bad in ("image.cycle_colormap", "image.cmap_viridis ", "plot.type_line", ""):
        with pytest.raises(KeyError):
            colormap_for_radio(bad)
        with pytest.raises(KeyError):
            contrast_for_radio(bad)
    with pytest.raises(KeyError):
        colormap_for_radio("image.contrast_auto")
    with pytest.raises(KeyError):
        contrast_for_radio("image.cmap_gray")
    registry = registry_for("linux")
    a = registry.action

    def checked(ids: tuple[str, ...]) -> list[str]:
        return [i for i in ids if a(i).isChecked()]

    assert checked(IMAGE_COLORMAP_IDS) == [f"image.cmap_{DEFAULT_IMAGE_COLORMAP}"]
    assert checked(IMAGE_CONTRAST_IDS) == [f"image.contrast_{DEFAULT_IMAGE_CONTRAST}"]
    assert a("image.colorbar").isChecked() is DEFAULT_IMAGE_COLORBAR is True
    assert a("view.column_stats").isChecked() is DEFAULT_STATS_PANE is False
    assert not a("image.square_pixels").isChecked()  # the window sets it per dataset
    triggered: list[bool] = []
    for radio_id in IMAGE_RADIO_IDS:
        a(radio_id).triggered.connect(triggered.append)
    for name in reversed(COLORMAP_NAMES):
        registry.set_image_colormap(name)
        assert checked(IMAGE_COLORMAP_IDS) == [f"image.cmap_{name}"]
    for mode in reversed(CONTRAST_MODES):
        registry.set_image_contrast(mode)
        assert checked(IMAGE_CONTRAST_IDS) == [f"image.contrast_{mode}"]
    registry.set_image_colormap("jet")  # no radio: unchanged
    registry.set_image_contrast("histogram")
    assert checked(IMAGE_COLORMAP_IDS) == ["image.cmap_viridis"]
    assert checked(IMAGE_CONTRAST_IDS) == ["image.contrast_auto"]
    registry.update_state(context(image_ready=True, image_rgb=True))  # disabled, still checked
    registry.update_state(context())
    assert checked(IMAGE_COLORMAP_IDS) == ["image.cmap_viridis"]
    assert checked(IMAGE_CONTRAST_IDS) == ["image.contrast_auto"]
    assert triggered == []  # neither the setters nor update_state run a handler


IMAGE_FLAGS = (
    "image_available",
    "image_shown",
    "image_ready",
    "image_focus",
    "image_rgb",
    "image_complex",
    "image_stack",
    "image_pixel",
    "stats_focus",
    "export_ready",
    # the shared rules' other inputs (zoom, slices, Copy)
    "plot_ready",
    "plot_focus",
    "plot_point",
    "grid_sliders",
    "grid_focus",
    "text_focus",
    "dataset_selected",
)


def image_matrix() -> Iterator[ActionContext]:
    """M5a's fields (6.3) over the tree selections: none, every flag alone, all of them, every
    pair of the ten image fields, and 800 seeded random mixes (the full product is 2^17 x 2)."""
    selections: list[RowRef | None] = [None, ref_of(Kind.DATASET)]
    bases: list[dict[str, Any]] = [{}, dict.fromkeys(IMAGE_FLAGS, True)]
    bases += [{flag: True} for flag in IMAGE_FLAGS]
    bases += [
        {first: True, second: True} for first, second in itertools.combinations(IMAGE_FLAGS[:10], 2)
    ]
    rng = random.Random(20261114)
    for _ in range(800):
        bases.append({flag: rng.random() < 0.5 for flag in IMAGE_FLAGS})
    for i, fields in enumerate(bases):
        sel = selections[i % len(selections)]
        yield context(selected=sel, file_open=sel is not None, files=1, **fields)


@pytest.mark.parametrize("platform", PLATFORMS)
def test_enablement_table_of_the_image_fields(
    registry_for: Callable[[str], ActionRegistry], platform: str
) -> None:
    """M5a 6.3's table over the image matrix, every action checked against the full table
    (M2, M3, M4 and M5a rules together), and the corners spelled out."""
    registry = registry_for(platform)
    checked = 0
    for ctx in image_matrix():
        registry.update_state(ctx)
        for action_id, action in registry.all().items():
            assert action.isEnabled() == expected_enabled(action_id, ctx), (action_id, ctx)
            checked += 1
    assert checked > 100_000
    a = registry.action
    defaults = ActionContext(None, False, None, 0, 0, 0, False, False, False, False)
    assert all(getattr(defaults, flag) is False for flag in IMAGE_FLAGS[:10])
    # nothing shown: every image action off, Show Column Statistics on (checkable, persisted)
    registry.update_state(context())
    assert a("view.column_stats").isEnabled()
    for action_id in (*M5A_SHORTCUT_IDS, *M5A_EXEMPT):
        if action_id != "view.column_stats":
            assert not a(action_id).isEnabled(), action_id
    registry.update_state(context(image_available=True))
    assert a("view.center_image").isEnabled()
    registry.update_state(context(export_ready=True))
    assert a("data.export").isEnabled()
    # a ready gray image: zoom, colormap, contrast, color bar; no complex part, no pixel
    registry.update_state(context(image_shown=True, image_ready=True))
    for action_id in (
        "plot.zoom_in",
        "plot.zoom_out",
        "plot.reset_zoom",
        "image.actual_pixels",
        "image.square_pixels",
        "image.export_png",
        "image.cycle_colormap",
        "image.cycle_contrast",
        "image.auto_contrast_visible",
        "image.colorbar",
        *IMAGE_RADIO_IDS,
    ):
        assert a(action_id).isEnabled(), action_id
    for action_id in ("image.cycle_complex", "image.show_in_data", "edit.copy", "data.next_slice"):
        assert not a(action_id).isEnabled(), action_id
    assert not a("plot.log_y").isEnabled()  # the plot's other ready actions stay the plot's
    # an RGB image is shown as stored: no colormap, contrast or color bar (5.1)
    registry.update_state(context(image_shown=True, image_ready=True, image_rgb=True))
    for action_id in ("image.actual_pixels", "image.square_pixels", "image.export_png"):
        assert a(action_id).isEnabled(), action_id
    for action_id in (
        "image.cycle_colormap",
        "image.cycle_contrast",
        "image.auto_contrast_visible",
        "image.colorbar",
        *IMAGE_RADIO_IDS,
    ):
        assert not a(action_id).isEnabled(), action_id
    registry.update_state(context(image_ready=True, image_complex=True))
    assert a("image.cycle_complex").isEnabled()
    registry.update_state(context(image_complex=True))  # not ready: nothing to cycle yet
    assert not a("image.cycle_complex").isEnabled()
    # the slice actions act on a shown stack; a stack not shown leaves them to the grid
    registry.update_state(context(image_shown=True, image_stack=True))
    assert all(a(i).isEnabled() for i in ("data.prev_slice", "data.next_slice", "data.play"))
    registry.update_state(context(image_stack=True))
    assert not a("data.next_slice").isEnabled()
    # Copy: the focused image's selected pixel, or the focused statistics pane
    registry.update_state(context(image_focus=True, image_pixel=True))
    assert a("edit.copy").isEnabled()
    assert a("image.show_in_data").isEnabled()
    registry.update_state(context(image_focus=True))
    assert not a("edit.copy").isEnabled()
    registry.update_state(context(image_pixel=True))
    assert not a("edit.copy").isEnabled()
    assert a("image.show_in_data").isEnabled()
    registry.update_state(context(stats_focus=True))
    assert a("edit.copy").isEnabled()


# ---------------------------------------------------------------------------------------------
# Milestone 5a: the window keys on a real image canvas (rule 0.20, 6.4) [SH1]
# ---------------------------------------------------------------------------------------------
@pytest.fixture
def real_canvas(qtbot: QtBot) -> tuple[QWidget, Any]:
    """A real ``ImageCanvas`` (pyqtgraph imported and warmed by a ready ``PlotRuntime``) of a
    10^10 x 10^6 image in a host window, with a selected pixel (so Return, Enter and Escape are
    the canvas's too, 6.4)."""
    from tests.ui import plotdriver

    host = QWidget()
    qtbot.addWidget(host)  # the host, never the PlotWidget [PL27]
    plotdriver.ensure_ready(host)
    from tinyh5.ui.image.canvas import ImageCanvas
    from tinyh5.ui.plot.theme import PlotTheme
    from tinyh5.ui.theme.tokens import LIGHT

    canvas = ImageCanvas(PlotTheme.from_tokens(LIGHT, dark=False), host)
    layout = QVBoxLayout(host)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.addWidget(canvas)
    host.resize(700, 500)
    host.show()
    qtbot.waitExposed(host)
    canvas.set_image_size(10**10, 10**6)
    canvas.set_selected((9_999_999_999, 999_999))
    return host, canvas


@pytest.mark.parametrize("platform", PLATFORMS)
def test_no_window_sequence_is_an_image_key_on_a_real_canvas(
    registry_for: Callable[[str], ActionRegistry],
    real_canvas: tuple[QWidget, Any],
    platform: str,
) -> None:
    """Rule 0.20 on the real canvas: it accepts the ``ShortcutOverride`` of no menu sequence of
    the 141-action table (so every window key reaches its action while it has focus), and it
    accepts it for its own keys of 6.4 (the check is not vacuous)."""
    from tests.ui.imagedriver import override_taken

    _host, canvas = real_canvas
    registry = registry_for(platform)
    sequences = menu_sequences(registry)
    assert set(M5A_SHORTCUT_IDS) <= set(sequences.values())
    taken = {seq: action_id for seq, action_id in sequences.items() if override_taken(canvas, seq)}
    assert taken == {}
    for key in IMAGE_KEYS:
        if key not in ("Tab", "Shift+Tab"):  # Tab and Shift+Tab leave the canvas (focus chain)
            assert override_taken(canvas, key), key


@pytest.mark.parametrize("platform", PLATFORMS)
def test_image_keys_of_the_menus_reach_their_actions_while_the_canvas_has_focus(
    qtbot: QtBot,
    registry_for: Callable[[str], ActionRegistry],
    real_canvas: tuple[QWidget, Any],
    platform: str,
) -> None:
    """With the canvas focused, each M5a shortcut fires its window action exactly once (the
    keys pressed as key events on the canvas), and the canvas's own R and 1 fire none."""
    host, canvas = real_canvas
    registry = registry_for(platform)
    fired: dict[str, int] = {}
    for action_id in M5A_SHORTCUT_IDS:
        action = registry.action(action_id)
        action.setEnabled(True)
        host.addAction(action)
        action.triggered.connect(lambda *_a, i=action_id: fired.__setitem__(i, fired.get(i, 0) + 1))
    host.activateWindow()
    qtbot.waitUntil(host.isActiveWindow, timeout=WAIT_MS)
    canvas.setFocus(Qt.FocusReason.OtherFocusReason)
    qtbot.waitUntil(canvas.hasFocus, timeout=WAIT_MS)
    for action_id in M5A_SHORTCUT_IDS:
        combo = cast(Any, registry.action(action_id).shortcut())[0]
        qtbot.keyClick(canvas, combo.key(), combo.keyboardModifiers())
    assert fired == dict.fromkeys(M5A_SHORTCUT_IDS, 1)
    qtbot.keyClick(canvas, Qt.Key.Key_R)
    qtbot.keyClick(canvas, Qt.Key.Key_1)
    assert fired == dict.fromkeys(M5A_SHORTCUT_IDS, 1)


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


# ---------------------------------------------------------------------------------------------
# Milestone 5b: the four actions of 6.1, the menus of 6.2, the enablement of 6.3 and the shortcut
# check of sh2_shortcuts.py [SH2]
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("platform", PLATFORMS)
def test_m5b_shortcuts_pass_the_os_and_layout_checks(
    registry_for: Callable[[str], ActionRegistry], platform: str
) -> None:
    """sh2_shortcuts.py folded in [SH2]: the four 5b actions against the live table (145
    actions): no collision, no OS-reserved sequence (⌘, is macOS's own Settings… key, owned by
    ``edit.settings`` only), no later-reserved one left, no Ctrl+Alt on Windows/Linux, no
    shifted digit, no plain key, no macOS Zoom key, no grid or plot key; no image key is a
    window sequence; 0 problems on each platform. The grid's override list is unchanged."""
    registry = registry_for(platform)
    assert len(ACTION_IDS) == 141 + len(M5B_SHORTCUT_IDS) == 145
    assert len([i for i in ACTION_IDS if i in SHORTCUT_EXEMPT]) == 52  # 5b adds no exempt id
    assert RESERVED_LATER == ()
    assert _shortcut_problems(registry, platform, M5B_SHORTCUT_IDS) == []
    assert _image_key_problems(registry) == []
    for action_id in M5B_SHORTCUT_IDS:
        seqs = shortcuts(registry.action(action_id))
        assert len(seqs) == 1, (action_id, seqs)
        assert seqs == [portable(s) for s in EXPECTED[platform][action_id]]
        assert registry.action(action_id).text() == M5B_TEXTS[action_id]
    # ⌘, stays in macOS's reserved list, with Settings… its one permitted owner (6.1)
    assert ("Ctrl+," in MAC_RESERVED) is True
    assert RESERVED_OWNERS == {"darwin": {"Ctrl+,": "edit.settings"}}
    takeovers = {
        seq: action_id for seq, action_id in menu_sequences(registry).items() if seq in grid_keys()
    }
    assert takeovers == {portable(k): v for k, v in GRID_OVERRIDES[platform].items()}


@pytest.mark.parametrize("platform", PLATFORMS)
def test_the_m5b_shortcut_check_finds_planted_problems(
    registry_for: Callable[[str], ActionRegistry], platform: str
) -> None:
    """The folded SH2 check is not vacuous: a collision, an OS-reserved sequence, AltGr (a
    macOS Zoom key there) and a grid key on the 5b actions are each reported, and ⌘, owned by
    anything but Settings… is reserved on macOS."""
    registry = registry_for(platform)
    planted = {
        "view.command_palette": "Ctrl+O",  # collides with file.open
        "view.search_results": RESERVED[platform][0],
        "edit.search_file": "Shift+PgDown",  # the grid extends its selection with it
        "edit.settings": "Ctrl+Alt+K" if platform != "darwin" else "Ctrl+Alt+=",
    }
    for action_id, seq in planted.items():
        registry.action(action_id).setShortcuts([QKeySequence(seq)])
    problems = _shortcut_problems(registry, platform, M5B_SHORTCUT_IDS)
    for action_id in planted:
        assert any(p.startswith(action_id) for p in problems), (action_id, problems)
    registry.action("view.command_palette").setShortcuts([QKeySequence("Ctrl+,")])
    problems = _shortcut_problems(registry, platform, M5B_SHORTCUT_IDS)
    reserved = f"view.command_palette {portable('Ctrl+,')} is reserved by the OS"
    assert (reserved in problems) == (platform == "darwin"), problems


@pytest.mark.parametrize("platform", PLATFORMS)
def test_m5b_menus_follow_section_6_2(
    registry_for: Callable[[str], ActionRegistry], host: QMainWindow, platform: str
) -> None:
    """View: Command Palette… first and a separator, Show Search Results after Toggle
    Inspector; Edit: Search Whole File… after Filter Tree, Settings… last after a separator
    (``PreferencesRole`` on darwin only: cocoa moves it to the TinyH5 menu); the tree's context
    menu: Search Whole File… after Copy Path for every row of an open file. Show Search Results
    is checkable and starts unchecked (``DEFAULT_SEARCH_SHOWN``); the others are not."""
    registry = registry_for(platform)
    bar = registry.build_menu_bar(host)
    view = menu_ids(submenu(bar, "menuView"))
    assert view[:6] == [
        "view.command_palette",
        "-",
        "view.sidebar",
        "view.inspector",
        "view.search_results",
        "-",
    ]
    edit = menu_ids(submenu(bar, "menuEdit"))
    assert edit[edit.index("edit.filter") :] == [
        "edit.filter",
        "edit.search_file",
        "edit.goto_path",
        "-",
        "edit.settings",
    ]
    settings = registry.action("edit.settings")
    want = QAction.MenuRole.PreferencesRole if platform == "darwin" else QAction.MenuRole.NoRole
    assert settings.menuRole() == want
    roles = {
        action_id: action.menuRole()
        for action_id, action in registry.all().items()
        if action.menuRole() != QAction.MenuRole.NoRole
    }
    expected_roles = {
        "file.quit": QAction.MenuRole.QuitRole,
        "help.about": QAction.MenuRole.AboutRole,
    }
    if platform == "darwin":
        expected_roles["edit.settings"] = QAction.MenuRole.PreferencesRole
    assert roles == expected_roles
    results = registry.action("view.search_results")
    assert results.isCheckable()
    assert results.isChecked() is DEFAULT_SEARCH_SHOWN is False
    for action_id in ("view.command_palette", "edit.search_file", "edit.settings"):
        assert not registry.action(action_id).isCheckable(), action_id
    for kind in (Kind.FILE, Kind.GROUP, Kind.DATASET, Kind.SOFT, Kind.EXTERNAL, Kind.CYCLE):
        ref = ref_of(kind)
        registry.update_state(context(selected=ref, file_open=True, files=1))
        menu = registry.context_menu(ref, host)
        try:
            ids = [a.objectName() for a in walk_menu(menu)]
            at = ids.index("edit.copy_path")
            assert ids[at + 1] == "edit.search_file", (kind, ids)
            assert registry.action("edit.search_file").isEnabled()
        finally:
            shiboken6.delete(menu)
    for kind in (Kind.FILE_OPENING, Kind.FILE_ERROR, Kind.MORE_AFTER):
        menu = registry.context_menu(ref_of(kind), host)
        try:
            assert "edit.search_file" not in [a.objectName() for a in walk_menu(menu)], kind
        finally:
            shiboken6.delete(menu)


SEARCH_FLAGS = (
    "search_focus",
    "search_selection",
    "text_focus",
    "grid_focus",
    "plot_focus",
    "plot_point",
    "image_focus",
    "image_pixel",
    "stats_focus",
)


def search_matrix() -> Iterator[ActionContext]:
    """5b's two fields with every Copy flag of M3-M5a, over the file counts 0, 1 and 3 and a
    few tree selections: the full product of the nine flags (512 contexts) per selection and
    count."""
    selections: list[RowRef | None] = [None, ref_of(Kind.DATASET)]
    for sel, files in itertools.product(selections, (0, 1, 3)):
        for bits in itertools.product((False, True), repeat=len(SEARCH_FLAGS)):
            fields = dict(zip(SEARCH_FLAGS, bits, strict=True))
            yield context(selected=sel, file_open=sel is not None, files=files, **fields)


@pytest.mark.parametrize("platform", PLATFORMS)
def test_enablement_table_of_the_search_fields(
    registry_for: Callable[[str], ActionRegistry], platform: str
) -> None:
    """5b 6.3 over the search matrix, every action checked against the full table (M2-M5b);
    the corners spelled out: the palette, Show Search Results and Settings… are always enabled,
    Search Whole File… needs an open file, and Copy is enabled by the focused results list only
    while a result is selected."""
    registry = registry_for(platform)
    checked = 0
    for ctx in search_matrix():
        registry.update_state(ctx)
        for action_id, action in registry.all().items():
            assert action.isEnabled() == expected_enabled(action_id, ctx), (action_id, ctx)
            checked += 1
    assert checked > 400_000
    a = registry.action
    registry.update_state(context())
    for action_id in ("view.command_palette", "view.search_results", "edit.settings"):
        assert a(action_id).isEnabled(), action_id
    assert not a("edit.search_file").isEnabled()
    registry.update_state(context(files=1))
    assert a("edit.search_file").isEnabled()
    registry.update_state(context(search_focus=True))
    assert not a("edit.copy").isEnabled()
    registry.update_state(context(search_selection=True))
    assert not a("edit.copy").isEnabled()
    registry.update_state(context(search_focus=True, search_selection=True))
    assert a("edit.copy").isEnabled()
    defaults = ActionContext(None, False, None, 0, 0, 0, False, False, False, False)
    assert (defaults.search_focus, defaults.search_selection) == (False, False)
