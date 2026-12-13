"""Every command of the main window as one ``QAction`` (contract 4.16, section 6; Milestone 3
contract 4.7 and 6.1; Milestone 4 contract 4.5.4 and 6.1; Milestone 5a and 5b contract section
6). UI thread.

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
* **Menu roles**: ``NoRole`` everywhere except Quit (``QuitRole``), About (``AboutRole``) and,
  on macOS only, Settings… (``PreferencesRole``: cocoa moves it to the TinyH5 menu, where macOS
  reserves ⌘, for it; 5b 6.1): the default ``TextHeuristicRole`` moves items whose text looks
  like "Settings…", "Quit" or "About" on macOS [H13]. Cocoa titles that item with Qt's own
  string ``"Preferences..."`` (context ``MAC_APPLICATION_MENU``), whatever the action's text;
  :func:`install_mac_menu_translator` (``app._run``, macOS only) maps that one string to
  "Settings…", the action's text (5b 11.3 #5).
* **Menu bar**: File, Edit, Go, View, Data, Plot, Image, Help. On macOS one parentless
  ``QMenuBar(None)``, which cocoa makes the native menu bar and which survives while no window is
  open [H13]; elsewhere a ``QMenuBar(window)`` set with ``window.setMenuBar``. The bar and every
  menu are made here, never by Qt (``window.menuBar()``, ``addMenu(title)``): shiboken's
  return-value heuristic makes the wrapper a getter returns (``nextInFocusChain()`` and the
  like) a child of the getter's object, and invalidates the wrappers of Qt-made objects under
  one that is deleted. On Windows and Linux the menu bar is in the window's focus chain, so the
  window's Tab-order walk tied it to banners deleted later and the "Open Recent" menu the
  registry keeps became "already deleted" while it was still shown; a wrapper of an object
  made from Python stays valid until that object is destroyed.
* Every entry of every menu and of the context menus (tree, data grid, plot, image) is a
  registry action (the "Open Recent" items are the one generated family, exempt from shortcuts
  like the :data:`SHORTCUT_EXEMPT` ids: M2's five, the Number Format radios,
  :data:`DATA_FORMAT_IDS`, the plot's Chart Type and Complex Part radios, :data:`PLOT_RADIO_IDS`,
  Clear Plot Cache…, the image's Colormap and Contrast radios, :data:`IMAGE_RADIO_IDS`, and
  Square Pixels, reached like the theme radios through the menu bar, ⌃F2 on macOS and Alt
  mnemonics elsewhere; the radios also through Cycle Chart Type, Cycle Complex Part, Cycle
  Colormap and Cycle Contrast, Square Pixels also through the image's context menu).
* **Checked states**: the theme radios follow :meth:`ActionRegistry.set_theme_preference`, the
  Number Format radios :meth:`ActionRegistry.set_number_format`, Pin Index Column
  :meth:`ActionRegistry.set_index_pinned`, Play Slices ``ActionContext.grid_playing``, the Chart
  Type radios ``ActionContext.plot_kind`` (the chart drawn) and the Complex Part radios
  :meth:`ActionRegistry.set_plot_part`; the window sets Show Times as Numbers for the current
  column and the plot's toggles (Show Data Below Plot, the log axes, Show Grid Lines, Show
  Legend, Show Series on Right Axis) with ``action(...).setChecked``, as it sets the panel
  toggles.
* **Milestone 4** (4.5.4, 6.1): the Plot menu between Data and Help, Show Plot and Show Data
  Below Plot in View, the plot entries of the grid's context menus, the plot's own context menu
  (:meth:`ActionRegistry.plot_context_menu`), the plot fields of :class:`ActionContext` and
  their enablement (Logarithmic X Axis on a histogram also carries
  :data:`LOG_X_HISTOGRAM_TIP`, 4.6); the pure helpers :func:`chart_for_radio`,
  :func:`part_for_radio`, :func:`cycled_chart`, :func:`cycled_part` and :func:`stepped_bins` give
  the radios' values and the next values of the Cycle and Bins actions.
* **Milestone 5a** (section 6): Show Image (enabled for datasets with an Image tab) and Show
  Column Statistics (checkable, persisted by the window) in View, Export Data… first in Data and
  in the grid's context menus, the Image menu between Plot and Help (Plot's Zoom In, Zoom Out
  and Reset Zoom and Data's slice actions act on the Image tab when it is shown, 6.1), the
  image's own context menu (:meth:`ActionRegistry.image_context_menu`), the image fields of
  :class:`ActionContext` and their enablement (6.3). The Colormap and Contrast radios follow
  :meth:`ActionRegistry.set_image_colormap` and :meth:`ActionRegistry.set_image_contrast`;
  :func:`colormap_for_radio` and :func:`contrast_for_radio` give their values; the window sets
  Show Color Bar, Square Pixels (per dataset, default ``ImageOpened.square``) and Show Column
  Statistics with ``action(...).setChecked``. None of the image keys of 6.4 (R, Home, 1, +, =,
  -, arrows, Shift+arrows, Page Up/Down, Return, Enter, Escape, Menu, Shift+F10) is a window
  sequence: the canvas handles them itself (rule 0.20).
* **Milestone 5b** (section 6): Command Palette… (⌘K / Ctrl+K) first in View and on the
  toolbar's palette button, Search Whole File… (⇧⌘F / Ctrl+Shift+F) in Edit after Filter Tree
  and in the tree's context menu after Copy Path, Show Search Results (checkable, persisted by
  the window as ``sidebar/search_shown``) in View after Toggle Inspector, and Settings… (⌘, /
  Ctrl+,) last in Edit after a separator. The palette, the results toggle and Settings are
  always enabled; Search Whole File needs an open file; Copy also copies the selected search
  results while the results list has focus (``ActionContext.search_focus`` and
  ``search_selection``, 6.3). The palette's and the results pane's own keys (6.4) are handled by
  their widgets; none is a window sequence.
"""

from __future__ import annotations

import dataclasses
import logging
import os
import sys
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Final, Literal

import shiboken6
from PySide6.QtCore import QCoreApplication, QObject, Qt, QTranslator, Signal
from PySide6.QtGui import QAction, QActionGroup, QKeySequence
from PySide6.QtWidgets import QMainWindow, QMenu, QMenuBar, QWidget

from tinyh5.core.decimate import Selector
from tinyh5.core.stats import BIN_CHOICES, snap_bins
from tinyh5.services.cells import SEPARATORS, FloatMode, IntMode, NumberFormat
from tinyh5.services.describe import display_text
from tinyh5.services.plot_types import MAX_SERIES, ChartType
from tinyh5.services.settings import (
    DEFAULT_IMAGE_COLORBAR,
    DEFAULT_IMAGE_COLORMAP,
    DEFAULT_IMAGE_CONTRAST,
    DEFAULT_PIN_INDEX,
    DEFAULT_SEARCH_SHOWN,
    DEFAULT_STATS_PANE,
    FLOAT_DECIMALS_MAX,
)
from tinyh5.services.types import Kind
from tinyh5.ui.image.model import COLORMAP_TEXTS, CONTRAST_TEXTS, ColormapName, ContrastMode
from tinyh5.ui.theme.icons import IconSet
from tinyh5.ui.tree.model import RowRef, RowState

__all__ = [
    "ACTION_IDS",
    "DATA_FORMAT_IDS",
    "GRID_COLUMN_ACTION_IDS",
    "IMAGE_COLORMAP_IDS",
    "IMAGE_CONTRAST_IDS",
    "IMAGE_RADIO_IDS",
    "LOG_X_HISTOGRAM_TIP",
    "MAC_SETTINGS_TEXT",
    "PLOT_COMPLEX_IDS",
    "PLOT_RADIO_IDS",
    "PLOT_TYPE_IDS",
    "RECENT_ACTION_NAME",
    "SHORTCUT_EXEMPT",
    "ActionContext",
    "ActionRegistry",
    "GridArea",
    "MacMenuTranslator",
    "Preference",
    "chart_for_radio",
    "colormap_for_radio",
    "contrast_for_radio",
    "cycled_chart",
    "cycled_number_format",
    "cycled_part",
    "install_mac_menu_translator",
    "number_format_for",
    "number_format_radio_ids",
    "part_for_radio",
    "shortcut_table",
    "stepped_bins",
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


# --------------------------------------------------------------------------- Plot radios
#: (action id, chart type, menu text) of Plot > Chart Type, in the order of Cycle Chart Type.
_TYPE_RADIOS: Final[tuple[tuple[str, ChartType, str], ...]] = (
    ("plot.type_line", "line", "Line"),
    ("plot.type_scatter", "scatter", "Scatter"),
    ("plot.type_density", "density", "Density"),
    ("plot.type_histogram", "histogram", "Histogram"),
)
#: (action id, complex part, menu text) of Plot > Complex Part, in the order of Cycle Complex
#: Part (Magnitude is the default part of a complex series, 4.4.10).
_COMPLEX_RADIOS: Final[tuple[tuple[str, Selector, str], ...]] = (
    ("plot.complex_magnitude", Selector.ABS, "Magnitude"),
    ("plot.complex_phase", Selector.PHASE, "Phase"),
    ("plot.complex_real", Selector.REAL, "Real Part"),
    ("plot.complex_imag", Selector.IMAG, "Imaginary Part"),
)
#: The Chart Type radio ids (6.1), in menu order.
PLOT_TYPE_IDS: Final[tuple[str, ...]] = tuple(r[0] for r in _TYPE_RADIOS)
#: The Complex Part radio ids (6.1), in menu order.
PLOT_COMPLEX_IDS: Final[tuple[str, ...]] = tuple(r[0] for r in _COMPLEX_RADIOS)
#: Every plot radio id (6.1), all exempt from shortcuts like M3's Number Format radios.
PLOT_RADIO_IDS: Final[tuple[str, ...]] = PLOT_TYPE_IDS + PLOT_COMPLEX_IDS
#: The tooltip of Logarithmic X Axis while a histogram is drawn (4.6, 1.3 #11).
LOG_X_HISTOGRAM_TIP: Final = "Histogram bins are evenly spaced, so this axis stays linear."


# --------------------------------------------------------------------------- Image radios
#: (action id, colormap) of Image > Colormap, in menu order (M5a 6.1); the texts are the image
#: model's ``COLORMAP_TEXTS`` ("Viridis", "Magma", "Gray", "Blue–White–Red").
_COLORMAP_RADIOS: Final[tuple[tuple[str, ColormapName], ...]] = (
    ("image.cmap_viridis", "viridis"),
    ("image.cmap_magma", "magma"),
    ("image.cmap_gray", "gray"),
    ("image.cmap_diverging", "diverging"),
)
#: (action id, contrast mode) of Image > Contrast, in menu order (M5a 6.1); the texts are the
#: image model's ``CONTRAST_TEXTS`` ("Auto (1–99 %)", "Min to Max", "Visible Area", "Custom").
_CONTRAST_RADIOS: Final[tuple[tuple[str, ContrastMode], ...]] = (
    ("image.contrast_auto", "auto"),
    ("image.contrast_minmax", "minmax"),
    ("image.contrast_visible", "visible"),
    ("image.contrast_custom", "custom"),
)
#: The Colormap radio ids (M5a 6.1), in menu order.
IMAGE_COLORMAP_IDS: Final[tuple[str, ...]] = tuple(r[0] for r in _COLORMAP_RADIOS)
#: The Contrast radio ids (M5a 6.1), in menu order.
IMAGE_CONTRAST_IDS: Final[tuple[str, ...]] = tuple(r[0] for r in _CONTRAST_RADIOS)
#: Every image radio id (M5a 6.1), all exempt from shortcuts like the plot's radios (11.1 #11).
IMAGE_RADIO_IDS: Final[tuple[str, ...]] = IMAGE_COLORMAP_IDS + IMAGE_CONTRAST_IDS


def chart_for_radio(action_id: str) -> ChartType:
    """The chart type a Chart Type radio chooses. ``KeyError`` for another id."""
    for radio_id, chart, _text in _TYPE_RADIOS:
        if radio_id == action_id:
            return chart
    raise KeyError(action_id)


def part_for_radio(action_id: str) -> Selector:
    """The complex part a Complex Part radio chooses. ``KeyError`` for another id."""
    for radio_id, part, _text in _COMPLEX_RADIOS:
        if radio_id == action_id:
            return part
    raise KeyError(action_id)


def colormap_for_radio(action_id: str) -> ColormapName:
    """The colormap an Image > Colormap radio chooses. ``KeyError`` for another id."""
    for radio_id, name in _COLORMAP_RADIOS:
        if radio_id == action_id:
            return name
    raise KeyError(action_id)


def contrast_for_radio(action_id: str) -> ContrastMode:
    """The contrast mode an Image > Contrast radio chooses. ``KeyError`` for another id."""
    for radio_id, mode in _CONTRAST_RADIOS:
        if radio_id == action_id:
            return mode
    raise KeyError(action_id)


def cycled_chart(current: str, *, line_ok: bool = True, scatter_ok: bool = True) -> ChartType:
    """``plot.cycle_type`` (6.1): the chart after ``current`` in line → scatter → density →
    histogram → line, skipping Line when ``line_ok`` is false (X not sorted) and Scatter when
    ``scatter_ok`` is false (more drawn points than the scatter limit), the radios the window
    disables. A ``current`` outside the cycle starts it again; Density and Histogram are always
    allowed, so there always is a next chart."""
    order = [chart for _id, chart, _text in _TYPE_RADIOS]
    allowed = {"line": line_ok, "scatter": scatter_ok, "density": True, "histogram": True}
    start = order.index(current) + 1 if current in order else 0
    for i in range(len(order)):
        chart = order[(start + i) % len(order)]
        if allowed[chart]:
            return chart
    raise AssertionError("density and histogram are always allowed")  # pragma: no cover


def cycled_part(current: Selector | str) -> Selector:
    """``plot.cycle_complex`` (6.1): Magnitude → Phase → Real Part → Imaginary Part →
    Magnitude. A part outside the cycle (``Selector.VALUE``, a real series) starts it at
    Magnitude."""
    order = [part for _id, part, _text in _COMPLEX_RADIOS]
    value = str(current)
    for i, part in enumerate(order):
        if part.value == value:
            return order[(i + 1) % len(order)]
    return order[0]


def stepped_bins(bins: int, step: int) -> int:
    """``plot.more_bins`` (``step`` 1) and ``plot.fewer_bins`` (``step`` -1): the entry
    ``step`` places away in ``stats.BIN_CHOICES`` from ``bins`` snapped to it, held at the
    first and last entries (10 and 2,400)."""
    index = BIN_CHOICES.index(snap_bins(bins)) + int(step)
    return BIN_CHOICES[min(max(index, 0), len(BIN_CHOICES) - 1)]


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
#: Actions without a shortcut (contract 4.16; M3 6.1; M4 6.1; M5a 6.1): reached through the menu
#: (⌃F2 menu-bar access on macOS, Alt mnemonics elsewhere), the status-bar button, the platform
#: convention or, for the plot radios, Cycle Chart Type and Cycle Complex Part, for the image
#: radios Cycle Colormap and Cycle Contrast. Clear Plot Cache… is rare and destructive, like
#: Restart Background Worker (11.1 #19); Square Pixels is a menu toggle like the radios (M5a
#: 11.1 #11).
SHORTCUT_EXEMPT: Final = (
    frozenset(
        {
            "help.about",
            "view.theme_system",
            "view.theme_light",
            "view.theme_dark",
            "view.restart_worker",
        }
    )
    | frozenset(DATA_FORMAT_IDS)
    | frozenset(PLOT_RADIO_IDS)
    | {"plot.clear_cache"}
    | frozenset(IMAGE_RADIO_IDS)
    | {"image.square_pixels"}
)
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
    """What the enablement rules look at (contract 4.16; M3 4.7; M4 4.5.4; M5a 6.3). M2's fields
    keep their order; ``row_state`` and ``expanded`` and every Milestone 3, 4 and 5a field are
    additive, with defaults."""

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
    # Milestone 4 (4.5.4) [UX18]
    plot_shown: bool = False  #: the Plot tab shows a plot of the selected dataset
    plot_focus: bool = False  #: focus is on a part of the plot (view, series panel, banners)
    plot_ready: bool = False  #: the plot's phase is coarse, scanning or ready
    plot_kind: str = ""  #: the chart drawn: "line" | "scatter" | "density" | "histogram"
    plot_series: int = 0  #: series in the plot
    plot_complex: bool = False  #: the plot has a complex series (Complex Part applies)
    plot_point: bool = False  #: a point (with a row) is selected
    plot_bin: bool = False  #: a histogram bar or density bin is selected
    plot_line_ok: bool = True  #: Line can be chosen (X sorted)
    plot_scatter_ok: bool = True  #: Scatter can be chosen (drawn points <= the threshold)
    plot_exportable: bool = False  #: the plot draws something an export can write
    plot_cache_known: bool = True  #: the cache may hold files (False after a clear until a scan)
    grid_column_plottable: bool = False  #: the grid's current column can be plotted
    grid_column_x: bool = False  #: the current column is X-capable
    grid_plot_columns: int = 0  #: PlotSelection.count (plottable columns only)
    grid_matrix: bool = False  #: 2-D or N-D non-compound (Plot Row)
    # Milestone 5a (6.3)
    image_available: bool = False  #: the selected dataset has an Image tab
    image_shown: bool = False  #: the Image tab shows the selected dataset
    image_ready: bool = False  #: the canvas exists and the phase is building, ready or stopped
    image_focus: bool = False  #: focus is on a part of the image (canvas, controls, banners)
    image_rgb: bool = False  #: the image is RGB or RGBA (shown as stored: no colormap, contrast)
    image_complex: bool = False  #: the image's values are complex (Cycle Complex Part applies)
    image_stack: bool = False  #: the image is a stack (a slice slider)
    image_pixel: bool = False  #: a pixel of the image is selected
    stats_focus: bool = False  #: focus is on the Column Statistics pane
    export_ready: bool = False  #: the selected dataset's grid is open and ready (Export Data…)
    # Milestone 5b (6.3)
    search_focus: bool = False  #: focus is in the Search Results pane's list
    search_selection: bool = False  #: a search result is selected (Copy copies its path)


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
    #: ``role`` on macOS only; ``NoRole`` elsewhere (Settings… keeps its place in Edit, 5b 6.1)
    mac_role_only: bool = False


_R = QAction.MenuRole

# Section 6 (M2) and 6.1 (M3, M4), row by row, in menu order. ``mac`` is used for darwin, ``other``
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
    _Spec(  # Milestone 5b, 6.1
        "edit.search_file", "Search Whole File…", ("Ctrl+Shift+F",), ("Ctrl+Shift+F",)
    ),
    _Spec("edit.goto_path", "Go to Path...", ("Ctrl+L",), ("Ctrl+L",), "search"),
    _Spec(  # Milestone 5b, 6.1: in the TinyH5 menu on macOS (the role), last in Edit elsewhere
        "edit.settings",
        "Settings…",
        ("Ctrl+,",),
        ("Ctrl+,",),
        role=_R.PreferencesRole,
        mac_role_only=True,
    ),
    _Spec("go.back", "Back", ("Ctrl+[",), ("Alt+Left",), "back"),
    _Spec("go.forward", "Forward", ("Ctrl+]",), ("Alt+Right",), "forward"),
    _Spec("go.up", "Enclosing Group", ("Ctrl+Up",), ("Alt+Up",), "up"),
    _Spec("go.target", "Go to Target", ("Ctrl+Down",), ("Ctrl+Down",), "soft_link"),
    _Spec("data.goto_row", "Go to Row…", ("Ctrl+G",), ("Ctrl+G",)),
    _Spec("view.command_palette", "Command Palette…", ("Ctrl+K",), ("Ctrl+K",)),  # 5b, 6.1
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
    _Spec(  # Milestone 5b, 6.1 (persisted by the window as sidebar/search_shown)
        "view.search_results",
        "Show Search Results",
        ("Ctrl+Alt+4",),
        ("Alt+4",),
        checkable=True,
    ),
    _Spec("view.center_data", "Show Data", ("Ctrl+Alt+1",), ("Alt+1",)),
    _Spec("view.center_plot", "Show Plot", ("Ctrl+Alt+2",), ("Alt+2",)),
    _Spec(
        "view.data_below",
        "Show Data Below Plot",
        ("Ctrl+Alt+U",),
        ("Alt+Shift+U",),
        checkable=True,
    ),
    _Spec(  # Milestone 5a, 6.1
        "view.column_stats",
        "Show Column Statistics",
        ("Ctrl+Alt+S",),
        ("Ctrl+Shift+S",),
        checkable=True,
    ),
    _Spec("view.center_summary", "Show Summary", ("Ctrl+Alt+0",), ("Alt+0",)),
    _Spec("view.center_image", "Show Image", ("Ctrl+Alt+3",), ("Alt+3",)),  # Milestone 5a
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
    _Spec("data.export", "Export Data…", ("Ctrl+E",), ("Ctrl+E",)),  # Milestone 5a, 6.1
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
    # Milestone 4, 6.1: the Plot menu
    _Spec("plot.plot", "Plot", ("Ctrl+Alt+L",), ("Alt+Shift+L",)),
    _Spec("plot.plot_selected", "Plot Selected", ("Ctrl+Alt+Shift+L",), ("Alt+Shift+S",)),
    _Spec("plot.plot_row", "Plot Row", ("Ctrl+Alt+Shift+O",), ("Alt+Shift+O",)),
    _Spec("plot.use_as_x", "Use Column as X Axis", ("Ctrl+Alt+J",), ("Alt+Shift+J",)),
    _Spec("plot.show_in_data", "Show Row in Data", ("Ctrl+Alt+Return",), ("Alt+Shift+Return",)),
    _Spec("plot.reset_zoom", "Reset Zoom", ("Ctrl+0",), ("Ctrl+0",)),
    _Spec("plot.zoom_in", "Zoom In", ("Ctrl+=",), ("Ctrl+=",)),
    _Spec("plot.zoom_out", "Zoom Out", ("Ctrl+-",), ("Ctrl+-",)),
    _Spec(
        "plot.log_x",
        "Logarithmic X Axis",
        ("Ctrl+Alt+Shift+X",),
        ("Ctrl+Shift+X",),
        checkable=True,
    ),
    _Spec(
        "plot.log_y",
        "Logarithmic Y Axis",
        ("Ctrl+Alt+Shift+Y",),
        ("Ctrl+Shift+Y",),
        checkable=True,
    ),
    _Spec("plot.grid_lines", "Show Grid Lines", ("Ctrl+Alt+G",), ("Alt+Shift+G",), checkable=True),
    _Spec("plot.legend", "Show Legend", ("Ctrl+Alt+K",), ("Alt+Shift+K",), checkable=True),
    _Spec(
        "plot.right_axis",
        "Show Series on Right Axis",
        ("Ctrl+Alt+Shift+R",),
        ("Ctrl+Shift+R",),
        checkable=True,
    ),
    _Spec("plot.cycle_type", "Cycle Chart Type", ("Ctrl+Alt+Y",), ("Alt+Shift+Y",)),
    *(_Spec(radio_id, text, (), (), checkable=True) for radio_id, _chart, text in _TYPE_RADIOS),
    _Spec("plot.cycle_complex", "Cycle Complex Part", ("Ctrl+Alt+Shift+M",), ("Alt+Shift+M",)),
    *(_Spec(radio_id, text, (), (), checkable=True) for radio_id, _part, text in _COMPLEX_RADIOS),
    _Spec("plot.more_bins", "More Bins", ("Ctrl+Alt+B",), ("Alt+Shift+B",)),
    _Spec("plot.fewer_bins", "Fewer Bins", ("Ctrl+Alt+Shift+B",), ("Ctrl+Shift+B",)),
    _Spec("plot.export_png", "Export Plot as PNG…", ("Ctrl+Shift+E",), ("Ctrl+Shift+E",)),
    _Spec("plot.export_svg", "Export Plot as SVG…", ("Ctrl+Alt+Shift+E",), ("Alt+Shift+W",)),
    _Spec(
        "plot.export_csv",
        "Export Plotted Data as CSV…",
        ("Ctrl+Alt+Shift+D",),
        ("Alt+Shift+D",),
    ),
    _Spec("plot.add_dataset", "Add Dataset…", ("Ctrl+Alt+A",), ("Ctrl+Shift+A",)),
    _Spec("plot.clear_cache", "Clear Plot Cache…", (), ()),
    # Milestone 5a, 6.1: the Image menu (its zoom and slice entries are Plot's and Data's)
    _Spec("image.actual_pixels", "Actual Pixels", ("Ctrl+Alt+Z",), ("Alt+Shift+Z",)),
    _Spec("image.square_pixels", "Square Pixels", (), (), checkable=True),
    *(
        _Spec(radio_id, COLORMAP_TEXTS[name], (), (), checkable=True)
        for radio_id, name in _COLORMAP_RADIOS
    ),
    _Spec("image.cycle_colormap", "Cycle Colormap", ("Ctrl+Alt+Shift+K",), ("Ctrl+Shift+K",)),
    *(
        _Spec(radio_id, CONTRAST_TEXTS[mode], (), (), checkable=True)
        for radio_id, mode in _CONTRAST_RADIOS
    ),
    _Spec("image.cycle_contrast", "Cycle Contrast", ("Ctrl+Alt+Shift+N",), ("Ctrl+Shift+N",)),
    _Spec(
        "image.auto_contrast_visible",
        "Fit Contrast to Visible Area",
        ("Ctrl+Alt+Shift+V",),
        ("Ctrl+Shift+V",),
    ),
    _Spec(
        "image.colorbar",
        "Show Color Bar",
        ("Ctrl+Alt+Shift+G",),
        ("Ctrl+Shift+G",),
        checkable=True,
    ),
    _Spec("image.cycle_complex", "Cycle Complex Part", ("Ctrl+Alt+Shift+U",), ("Alt+Shift+Q",)),
    _Spec(
        "image.show_in_data",
        "Show Pixel in Data",
        ("Ctrl+Alt+Shift+Return",),
        ("Ctrl+Shift+Return",),
    ),
    _Spec("image.export_png", "Export Image as PNG…", ("Ctrl+Alt+Shift+I",), ("Ctrl+Shift+I",)),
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

# Enablement table (4.16; M3 4.7; 5b 6.3): ids not listed here are always enabled (the palette,
# Show Search Results and Settings… among them, 5b 6.3).
_ROW_OF_OPEN_FILE: Final = ("edit.copy_name", "edit.copy_path", "file.reveal")
_NEEDS_FILES: Final = ("file.close_all", "edit.filter", "edit.goto_path", "edit.search_file")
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
# Milestone 4 (4.5.4)
_NEEDS_PLOT_READY: Final = (
    "plot.reset_zoom",
    "plot.zoom_in",
    "plot.zoom_out",
    "plot.log_y",
    "plot.grid_lines",
    "plot.legend",
    "plot.cycle_type",
    "plot.type_density",
    "plot.type_histogram",
)
_PLOT_EXPORTS: Final = ("plot.export_png", "plot.export_svg", "plot.export_csv")
_BINS: Final = ("plot.more_bins", "plot.fewer_bins")
# Milestone 5a (6.3)
#: Plot's zoom actions also act on a ready image (M4 rule, or ``image_ready``).
_ZOOMS: Final = ("plot.reset_zoom", "plot.zoom_in", "plot.zoom_out")
_NEEDS_IMAGE_READY: Final = ("image.actual_pixels", "image.square_pixels", "image.export_png")
#: Colormap, contrast and color bar: a ready image that is not RGB (colour images are shown as
#: stored, 5.1).
_NEEDS_IMAGE_MAPPED: Final = (
    "image.cycle_colormap",
    *IMAGE_COLORMAP_IDS,
    "image.colorbar",
    "image.cycle_contrast",
    *IMAGE_CONTRAST_IDS,
    "image.auto_contrast_visible",
)


def _is_mac(platform: str) -> bool:
    return platform == "darwin"


def _menu_role(spec: _Spec, platform: str) -> QAction.MenuRole:
    """The menu role of ``spec`` on ``platform``: Settings…' ``PreferencesRole`` on macOS only
    (5b 6.1: ``NoRole`` elsewhere, so it stays in Edit)."""
    if spec.mac_role_only and not _is_mac(platform):
        return QAction.MenuRole.NoRole
    return spec.role


#: The macOS application menu's title of the ``PreferencesRole`` item (the ``edit.settings``
#: action's text, 5b 6.1 and 11.3 #5).
MAC_SETTINGS_TEXT: Final = "Settings…"


class MacMenuTranslator(QTranslator):
    """Translates exactly one string: Qt's cocoa title of the application menu's
    ``PreferencesRole`` item (context ``MAC_APPLICATION_MENU``, ``"Preferences..."``) to
    :data:`MAC_SETTINGS_TEXT`. Every other text is left untranslated: ``None`` (a null
    ``QString``), never ``""``, which ``QCoreApplication.translate`` would take as the
    translation of every text. UI thread."""

    def translate(  # type: ignore[override]
        self,
        context: str,
        source_text: str,
        disambiguation: str | None = None,
        n: int = -1,
    ) -> str | None:
        del disambiguation, n
        if context == "MAC_APPLICATION_MENU" and source_text == "Preferences...":
            return MAC_SETTINGS_TEXT
        return None


def install_mac_menu_translator(
    app: QCoreApplication, platform: str = sys.platform
) -> MacMenuTranslator | None:
    """On macOS, install a :class:`MacMenuTranslator` (parented to ``app``) before the menus
    are built, so the TinyH5 menu shows "Settings…" rather than Qt's "Preferences..."; on other
    platforms nothing (``None``). The caller keeps the returned translator referenced."""
    if not _is_mac(platform):
        return None
    translator = MacMenuTranslator(app)
    app.installTranslator(translator)
    return translator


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


def _add_menu(parent: QMenu | QMenuBar, title: str) -> QMenu:
    """``parent.addMenu(title)`` with the submenu made from Python (see the module notes on
    the menu bar: the wrapper of a Qt-made menu can be invalidated while the menu lives)."""
    menu = QMenu(title, parent)
    parent.addMenu(menu)
    return menu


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
            action.setMenuRole(_menu_role(spec, platform))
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
        self._plot_groups = [self._radio_group(PLOT_TYPE_IDS), self._radio_group(PLOT_COMPLEX_IDS)]
        self._actions["plot.type_line"].setChecked(True)
        self.set_plot_part(Selector.ABS)
        # Milestone 5a: the image radios show the settings' defaults until the window sets the
        # shown image's; Show Color Bar and Show Column Statistics likewise (the window sets
        # their persisted values, as for Pin Index Column)
        self._image_groups = [
            self._radio_group(IMAGE_COLORMAP_IDS),
            self._radio_group(IMAGE_CONTRAST_IDS),
        ]
        self.set_image_colormap(DEFAULT_IMAGE_COLORMAP)
        self.set_image_contrast(DEFAULT_IMAGE_CONTRAST)
        self._actions["image.colorbar"].setChecked(DEFAULT_IMAGE_COLORBAR)
        self._actions["view.column_stats"].setChecked(DEFAULT_STATS_PANE)
        # Milestone 5b: Show Search Results shows the default until the window sets the
        # persisted sidebar/search_shown
        self._actions["view.search_results"].setChecked(DEFAULT_SEARCH_SHOWN)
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
        """File, Edit, Go, View (Theme submenu), Data (Number Format submenu), Plot (Chart Type
        and Complex Part submenus), Image (Colormap and Contrast submenus) and Help. macOS: a
        parentless ``QMenuBar`` (native, survives without a window) [H13]; elsewhere the
        window's menu bar (``window.menuBar()`` returns it after this call). The bar and its
        menus are made from Python (module notes)."""
        if self._menubar is not None:
            return self._menubar
        if _is_mac(self._platform):
            bar = QMenuBar(None)
        else:
            bar = QMenuBar(window)
            window.setMenuBar(bar)
        bar.setObjectName("menuBar")
        bar.setAccessibleName("Menu bar")
        a = self._actions

        file_menu = _add_menu(bar, "&File")
        file_menu.setObjectName("menuFile")
        file_menu.addAction(a["file.open"])
        recent = _add_menu(file_menu, "Open &Recent")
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

        edit_menu = _add_menu(bar, "&Edit")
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
        edit_menu.addAction(a["edit.search_file"])  # 5b 6.2: after Filter Tree
        edit_menu.addAction(a["edit.goto_path"])
        edit_menu.addSeparator()
        edit_menu.addAction(a["edit.settings"])  # 5b 6.2: last (macOS: the TinyH5 menu)

        go_menu = _add_menu(bar, "&Go")
        go_menu.setObjectName("menuGo")
        for action_id in ("go.back", "go.forward", "go.up", "go.target"):
            go_menu.addAction(a[action_id])
        go_menu.addSeparator()
        go_menu.addAction(a["data.goto_row"])

        view_menu = _add_menu(bar, "&View")
        view_menu.setObjectName("menuView")
        view_menu.addAction(a["view.command_palette"])  # 5b 6.2: first
        view_menu.addSeparator()
        view_menu.addAction(a["view.sidebar"])
        view_menu.addAction(a["view.inspector"])
        view_menu.addAction(a["view.search_results"])  # 5b 6.2: after Toggle Inspector
        view_menu.addSeparator()
        for action_id in (
            "view.center_data",
            "view.center_plot",
            "view.data_below",
            "view.column_stats",  # M5a 6.2: after Show Data Below Plot
            "view.center_summary",
            "view.center_image",  # M5a 6.2: after Show Summary
        ):
            view_menu.addAction(a[action_id])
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
        theme_menu = _add_menu(view_menu, "&Theme")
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

        self._build_data_menu(_add_menu(bar, "&Data"))
        self._build_plot_menu(_add_menu(bar, "&Plot"))
        self._build_image_menu(_add_menu(bar, "&Image"))

        help_menu = _add_menu(bar, "&Help")
        help_menu.setObjectName("menuHelp")
        help_menu.addAction(a["help.about"])

        self._menubar = bar
        self._rebuild_recent()
        return bar

    def _build_data_menu(self, data_menu: QMenu) -> None:
        """Export Data… first (M5a 6.2), then M3 6.1's Data entries in the table's order, the
        Number Format submenu last."""
        a = self._actions
        data_menu.setObjectName("menuData")
        data_menu.addAction(a["data.export"])
        data_menu.addSeparator()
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
        number_menu = _add_menu(data_menu, "&Number Format")
        number_menu.setObjectName("menuNumberFormat")
        for title, name, group in (
            ("&Float", "menuFloatFormat", _FLOAT_RADIOS),
            ("&Decimals", "menuDecimals", _DECIMAL_RADIOS),
            ("&Integers", "menuIntFormat", _INT_RADIOS),
            ("Thousands &Separator", "menuThousandsSeparator", _SEPARATOR_RADIOS),
        ):
            sub = _add_menu(number_menu, title)
            sub.setObjectName(name)
            for radio_id, _value, _text in group:
                sub.addAction(a[radio_id])

    def _build_plot_menu(self, plot_menu: QMenu) -> None:
        """M4 6.1's Plot entries in the table's order, in groups: what to plot; Show Row in
        Data; zoom; axes and toggles; chart type (Cycle Chart Type, then the Chart Type radios),
        complex part (likewise) and bins; exports; Add Dataset…; Clear Plot Cache… last."""
        a = self._actions
        plot_menu.setObjectName("menuPlot")
        groups: tuple[tuple[str, ...], ...] = (
            ("plot.plot", "plot.plot_selected", "plot.plot_row", "plot.use_as_x"),
            ("plot.show_in_data",),
            ("plot.reset_zoom", "plot.zoom_in", "plot.zoom_out"),
            ("plot.log_x", "plot.log_y", "plot.grid_lines", "plot.legend", "plot.right_axis"),
        )
        for group in groups:
            for action_id in group:
                plot_menu.addAction(a[action_id])
            plot_menu.addSeparator()
        plot_menu.addAction(a["plot.cycle_type"])
        chart_menu = _add_menu(plot_menu, "Chart &Type")
        chart_menu.setObjectName("menuChartType")
        for action_id in PLOT_TYPE_IDS:
            chart_menu.addAction(a[action_id])
        plot_menu.addAction(a["plot.cycle_complex"])
        part_menu = _add_menu(plot_menu, "&Complex Part")
        part_menu.setObjectName("menuComplexPart")
        for action_id in PLOT_COMPLEX_IDS:
            part_menu.addAction(a[action_id])
        plot_menu.addAction(a["plot.more_bins"])
        plot_menu.addAction(a["plot.fewer_bins"])
        plot_menu.addSeparator()
        for action_id in _PLOT_EXPORTS:
            plot_menu.addAction(a[action_id])
        plot_menu.addSeparator()
        plot_menu.addAction(a["plot.add_dataset"])
        plot_menu.addSeparator()
        plot_menu.addAction(a["plot.clear_cache"])

    def _build_image_menu(self, image_menu: QMenu) -> None:
        """M5a 6.2's Image menu: Zoom In, Zoom Out, Reset Zoom (the plot's actions, acting on
        the shown image), Actual Pixels, Square Pixels; the Colormap submenu and Cycle Colormap,
        the Contrast submenu and Cycle Contrast, Fit Contrast to Visible Area, Show Color Bar,
        Cycle Complex Part; Data's Previous Slice, Next Slice and Play Slices; Show Pixel in
        Data and Export Image as PNG…."""
        a = self._actions
        image_menu.setObjectName("menuImage")
        for action_id in (
            "plot.zoom_in",
            "plot.zoom_out",
            "plot.reset_zoom",
            "image.actual_pixels",
            "image.square_pixels",
        ):
            image_menu.addAction(a[action_id])
        image_menu.addSeparator()
        self._radio_menu(image_menu, "&Colormap", "menuColormap", IMAGE_COLORMAP_IDS)
        image_menu.addAction(a["image.cycle_colormap"])
        self._radio_menu(image_menu, "Co&ntrast", "menuContrast", IMAGE_CONTRAST_IDS)
        for action_id in (
            "image.cycle_contrast",
            "image.auto_contrast_visible",
            "image.colorbar",
            "image.cycle_complex",
        ):
            image_menu.addAction(a[action_id])
        image_menu.addSeparator()
        for action_id in _NEEDS_SLIDERS:
            image_menu.addAction(a[action_id])
        image_menu.addSeparator()
        image_menu.addAction(a["image.show_in_data"])
        image_menu.addAction(a["image.export_png"])

    def _radio_menu(self, menu: QMenu, title: str, name: str, action_ids: Iterable[str]) -> QMenu:
        """A submenu of ``menu`` holding the radio actions ``action_ids`` (shared with every
        other menu that holds them; their group stays exclusive)."""
        sub = _add_menu(menu, title)
        sub.setObjectName(name)
        for action_id in action_ids:
            sub.addAction(self._actions[action_id])
        return sub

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
        # 5b 6.2: Search Whole File… after Copy Path (it searches the row's file)
        copies = (
            a["edit.copy_name"],
            a["edit.copy_path"],
            a["edit.search_file"],
            a["edit.copy_code"],
        )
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
        (M3 4.7, M4 4.5.4, M5a 6.2), registry actions only: cells: Copy, Copy with Headers, Copy
        as Code, Show Full Value, then Plot, Plot Selected and Export Data…, then the column
        entries and Pin Index Column; header: Plot, Plot Selected, Export Data… and Use Column
        as X Axis, then the column entries (Hide Column … Show Times as Numbers); index: Plot
        Row (on a matrix, the last :meth:`update_state`'s ``grid_matrix``), then Export Data…,
        Select All and Pin Index Column; corner: Select All and Pin Index Column. The grid has
        made the clicked cell current first
        (4.4.7), so the entries act on it; their enabled states follow the last
        :meth:`update_state`. The caller shows the menu with ``popup()`` (never ``exec()``); it
        deletes itself when closed. ``ValueError`` for an unknown area."""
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
            for action_id in ("plot.plot", "plot.plot_selected", "data.export"):
                menu.addAction(a[action_id])
            menu.addSeparator()
            for action_id in GRID_COLUMN_ACTION_IDS:
                menu.addAction(a[action_id])
            menu.addAction(a["data.pin_index"])
        elif area == "header":
            for action_id in ("plot.plot", "plot.plot_selected", "data.export", "plot.use_as_x"):
                menu.addAction(a[action_id])
            menu.addSeparator()
            for action_id in GRID_COLUMN_ACTION_IDS:
                menu.addAction(a[action_id])
        else:  # index, corner
            if area == "index" and self._context.grid_matrix:
                menu.addAction(a["plot.plot_row"])
                menu.addSeparator()
            if area == "index":
                menu.addAction(a["data.export"])
            menu.addAction(a["data.select_all"])
            menu.addAction(a["data.pin_index"])
        return menu

    def plot_context_menu(self, parent: QWidget) -> QMenu:
        """The plot's context menu (right-click, Menu or Shift+F10 on the plot; 4.5.4), registry
        actions only: Reset Zoom, Zoom In, Zoom Out; Show Row in Data, Copy; the two log axes,
        Show Grid Lines, Show Legend; Add Dataset…; the three exports. Enabled and checked states
        follow the last :meth:`update_state` and the window. The caller shows the menu with
        ``popup()`` (never ``exec()``); it deletes itself when closed."""
        menu = QMenu(parent)
        menu.setObjectName("plotContextMenu")
        menu.setAccessibleName("Plot actions")
        menu.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        a = self._actions
        groups: tuple[tuple[str, ...], ...] = (
            ("plot.reset_zoom", "plot.zoom_in", "plot.zoom_out"),
            ("plot.show_in_data", "edit.copy"),
            ("plot.log_x", "plot.log_y", "plot.grid_lines", "plot.legend"),
            ("plot.add_dataset",),
            _PLOT_EXPORTS,
        )
        for i, group in enumerate(groups):
            if i:
                menu.addSeparator()
            for action_id in group:
                menu.addAction(a[action_id])
        return menu

    def image_context_menu(self, parent: QWidget) -> QMenu:
        """The image's context menu (right-click, Menu or Shift+F10 on the canvas; M5a 6.2,
        objectName ``imageContextMenu``), registry actions only: Reset Zoom, Zoom In, Zoom Out,
        Actual Pixels, Square Pixels; the Colormap and Contrast submenus, Fit Contrast to
        Visible Area, Show Color Bar; Show Pixel in Data, Copy; Export Image as PNG…. Enabled
        and checked states follow the last :meth:`update_state` and the window. The caller
        shows the menu with ``popup()`` (never ``exec()``); it deletes itself (and its
        submenus, its children) when closed."""
        menu = QMenu(parent)
        menu.setObjectName("imageContextMenu")
        menu.setAccessibleName("Image actions")
        menu.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        a = self._actions
        for action_id in (*_ZOOMS, "image.actual_pixels", "image.square_pixels"):
            menu.addAction(a[action_id])
        menu.addSeparator()
        self._radio_menu(menu, "&Colormap", "imageColormapMenu", IMAGE_COLORMAP_IDS)
        self._radio_menu(menu, "Co&ntrast", "imageContrastMenu", IMAGE_CONTRAST_IDS)
        menu.addAction(a["image.auto_contrast_visible"])
        menu.addAction(a["image.colorbar"])
        menu.addSeparator()
        menu.addAction(a["image.show_in_data"])
        menu.addAction(a["edit.copy"])
        menu.addSeparator()
        menu.addAction(a["image.export_png"])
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

    def set_plot_part(self, part: Selector | str) -> None:
        """Check the Complex Part radio of ``part`` (the shown plot's part, after a radio, a
        Cycle Complex Part or a new plot). ``Selector.VALUE`` (a real series) changes nothing;
        the radios are disabled then. Emits no ``triggered``."""
        value = str(part)
        for radio_id, radio_part, _text in _COMPLEX_RADIOS:
            if radio_part.value == value:
                self._actions[radio_id].setChecked(True)
                return

    def set_image_colormap(self, name: ColormapName | str) -> None:
        """Check the Colormap radio of ``name`` (the shown image's colormap, after a radio, a
        Cycle Colormap or a new image). A name no radio has changes nothing. Emits no
        ``triggered``."""
        for radio_id, radio_name in _COLORMAP_RADIOS:
            if radio_name == name:
                self._actions[radio_id].setChecked(True)
                return

    def set_image_contrast(self, mode: ContrastMode | str) -> None:
        """Check the Contrast radio of ``mode`` (the shown image's contrast mode, after a
        radio, a Cycle Contrast, typed Low/High values or a new image). A mode no radio has
        changes nothing. Emits no ``triggered``."""
        for radio_id, radio_mode in _CONTRAST_RADIOS:
            if radio_mode == mode:
                self._actions[radio_id].setChecked(True)
                return

    # ------------------------------------------------------------------ enablement
    def update_state(self, ctx: ActionContext) -> None:
        """Enable each action by the tables of contract 4.16, M3 4.7, M4 4.5.4, M5a 6.3 and 5b 6.3
        (Collapse All also only while not filtering), set the row-dependent texts, Play Slices'
        checked state (``grid_playing``: the window sets it for the shown grid or image stack),
        the Chart Type radio of the chart drawn (``plot_kind``) and Logarithmic X Axis's
        tooltip (4.6: on a histogram it says why it is disabled)."""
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
            # Milestone 4 (4.5.4)
            "plot.plot": ctx.dataset_selected and (not ctx.grid_focus or ctx.grid_column_plottable),
            "plot.plot_selected": ctx.grid_shown and ctx.grid_plot_columns >= 1,
            "plot.plot_row": ctx.grid_matrix,
            "plot.use_as_x": ctx.grid_column_x,
            "plot.add_dataset": ctx.plot_shown and ctx.plot_ready and ctx.plot_series < MAX_SERIES,
            "view.center_plot": ctx.dataset_selected,
            "plot.log_x": ctx.plot_ready and ctx.plot_kind != "histogram",
            "plot.type_line": ctx.plot_ready and ctx.plot_line_ok,
            "plot.type_scatter": ctx.plot_ready and ctx.plot_scatter_ok,
            "plot.cycle_complex": ctx.plot_complex,
            "plot.show_in_data": ctx.plot_point,
            "plot.right_axis": ctx.plot_series >= 2 and ctx.plot_kind == "line",
            "plot.clear_cache": ctx.plot_cache_known,
            # Milestone 5a (6.3); view.column_stats is always enabled
            "view.center_image": ctx.image_available,
            "data.export": ctx.export_ready,
            "image.cycle_complex": ctx.image_ready and ctx.image_complex,
            "image.show_in_data": ctx.image_pixel,
        }
        # Copy: M3's rule, or a selected point, bar or bin of the focused plot (its readout), or
        # the focused image's selected pixel, or the focused statistics pane (its table), or the
        # selected results of the focused search results list (their paths, 5b 6.3)
        enabled["edit.copy"] = (
            enabled["edit.copy"]
            or (ctx.plot_focus and (ctx.plot_point or ctx.plot_bin))
            or (ctx.image_focus and ctx.image_pixel)
            or ctx.stats_focus
            or (ctx.search_focus and ctx.search_selection)
        )
        for action_id in _ROW_OF_OPEN_FILE:
            enabled[action_id] = row_of_open
        for action_id in _NEEDS_FILES:
            enabled[action_id] = ctx.files >= 1
        for action_id in _NEEDS_GRID:
            enabled[action_id] = ctx.grid_shown
        for action_id in _NEEDS_SLIDERS:  # the grid's slider, or a shown image stack's (6.3)
            enabled[action_id] = ctx.grid_sliders or (ctx.image_shown and ctx.image_stack)
        for action_id in _NEEDS_PLOT_READY:
            enabled[action_id] = ctx.plot_ready
        for action_id in _ZOOMS:  # M4's rule, or a ready image (6.3)
            enabled[action_id] = ctx.plot_ready or ctx.image_ready
        for action_id in _NEEDS_IMAGE_READY:
            enabled[action_id] = ctx.image_ready
        for action_id in _NEEDS_IMAGE_MAPPED:
            enabled[action_id] = ctx.image_ready and not ctx.image_rgb
        for action_id in _PLOT_EXPORTS:
            enabled[action_id] = ctx.plot_ready and ctx.plot_exportable
        for action_id in _BINS:
            enabled[action_id] = ctx.plot_kind == "histogram"
        for action_id in PLOT_COMPLEX_IDS:
            enabled[action_id] = ctx.plot_complex
        # The filtered tree shows matches only and ignores Collapse All, as it ignores Expand /
        # Collapse: enabled only when it can act (product decision; 4.16 says files >= 1).
        enabled["view.collapse_all"] = ctx.files >= 1 and not ctx.filtering
        for action_id, action in a.items():
            action.setEnabled(enabled.get(action_id, True))
        play = a["data.play"]
        if play.isChecked() != ctx.grid_playing:
            play.setChecked(ctx.grid_playing)
        for radio_id, chart, _text in _TYPE_RADIOS:  # the chart drawn (5.2 may switch it)
            if chart == ctx.plot_kind and not a[radio_id].isChecked():
                a[radio_id].setChecked(True)
        log_x = a["plot.log_x"]
        if ctx.plot_kind == "histogram":  # 4.6: the reason it is disabled
            self._set_tip(log_x, LOG_X_HISTOGRAM_TIP)
        else:
            self._sync_tip(log_x)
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

    @staticmethod
    def _set_tip(action: QAction, tip: str) -> None:
        if action.toolTip() != tip:
            action.setToolTip(tip)
        if action.statusTip() != tip:
            action.setStatusTip(tip)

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
        self._set_tip(action, tip)

    def _rebuild_recent(self) -> None:
        menu = self._recent_menu
        if menu is not None and not shiboken6.isValid(menu):
            # Destroyed with its window (Windows/Linux: the window owns the menu bar), its
            # entries with it: nothing is left to show the list in.
            menu = self._recent_menu = None
        for action in self._recent_actions:
            if not shiboken6.isValid(action):
                continue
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
