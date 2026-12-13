"""Typed settings over one INI file (UI thread).

TinyH5 never uses ``QSettings()`` (the native store cannot be redirected on macOS [S13]): the
one ``QSettings(path, IniFormat)`` lives at ``AppPaths.settings_file``. INI loses types across
processes (``7`` comes back as ``'7'``, ``True`` as ``'true'``, a one-item list as a string and
an empty list as ``None``) [S14], so every read passes ``type=`` and is validated; a value of
the wrong type or out of range reads as the default, never raises.

A corrupt file (``QSettings.Status.FormatError``) makes :meth:`Settings.status_ok` False and
every value its default (Qt parses what it can, and keys of a broken section may land under
another name); a copy of the damaged file is kept as ``settings.ini.corrupt`` and the next
:meth:`Settings.sync` writes a clean file.

Keys: ``window/geometry``, ``window/state``, ``window/state_version``, ``splitter/<name>``
(``splitter/main``), ``splitter/last_widths``, ``panels/sidebar``, ``panels/inspector``,
``recent/files``, ``ui/theme``, ``tree/column_widths``; Milestone 3 (contract 4.2.12):
``grid/float_format``, ``grid/float_decimals``, ``grid/int_format``,
``grid/thousands_separator``, ``grid/pin_index`` and ``center/dataset_tab``, stored as plain
names, numbers and booleans. :meth:`Settings.number_format` reads the four number keys as one
``cells.NumberFormat`` and :meth:`Settings.set_number_format` writes one back (the separator is
stored by its name in ``cells.SEPARATORS``).

Milestone 4 (contract 4.2.8): ``center/dataset_tab`` gains ``plot``, and the plot keys are
``plot/density_threshold``, ``plot/hist_bins``, ``plot/hist_log_y``, ``plot/grid_lines``,
``plot/legend``, ``plot/data_below``, ``plot/export_dir``, ``plot/cache_cap_bytes``,
``plot/series_panel_width``, ``plot/series_panel_collapsed`` and ``plot/below_sizes``, also
stored as plain numbers, booleans and text (``below_sizes`` as a two-item list). Every getter
validates and falls back to its default; the setters of the value keys refuse values outside
their range with ``ValueError``, and the layout setters (series panel, the splitter under the
plot) clamp widget sizes into range, since a splitter reports 0 for a collapsed pane.

Milestone 5a (contract 4.6): ``center/dataset_tab`` gains ``image``, and the keys are
``image/colormap``, ``image/contrast``, ``image/colorbar``, ``image/controls_width``,
``image/controls_collapsed``, ``grid/stats_pane``, ``grid/stats_sizes`` (a two-item list, as
``plot/below_sizes``), ``export/dir``, ``export/format``, ``export/row_numbers`` and
``export/header``, validated in the same way (value setters refuse, layout setters clamp).
``export/dir``, the data export's folder, is read by :meth:`Settings.data_export_dir`:
:meth:`Settings.export_dir` stays Milestone 4's ``plot/export_dir``, the folder of the PNG
exports of plots and images.

Milestone 5b (contract 4.6): ``memory/budget_bytes`` (0 = automatic, else a total within
``preferences.budget_bounds`` of this computer's memory ceiling, looked up at each call),
``cache/dir`` (``""`` = the default folder, else an absolute path; whether it can be used is
checked on the I/O thread, never here), ``grid/prefetch_screens`` (0, 1, 2 or 4 screens,
``preferences.PREFETCH_CHOICES``), ``search/attr_names``, ``search/attr_values``,
``sidebar/search_sizes`` (a two-item list, as ``plot/below_sizes``), ``sidebar/search_shown``
and ``settings/page`` (the Settings dialog's page). Every bound comes from the Qt-free
:mod:`tinyh5.services.preferences`, which also holds ``DENSITY_THRESHOLD_MIN``/``MAX`` and
``CACHE_CAP_MAX_BYTES`` (this module re-exports them): one copy of each, shared with the
Settings dialog. ``SETTINGS_VERSION`` stays 1 (new keys only).
"""

from __future__ import annotations

import logging
import operator
import os
import re
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Final, Literal, SupportsIndex, get_args

from PySide6.QtCore import QByteArray, QSettings

from tinyh5.core import sysmem
from tinyh5.core.stats import BIN_CHOICES, snap_bins
from tinyh5.services.cells import SEPARATORS, NumberFormat
from tinyh5.services.preferences import (
    CACHE_CAP_MAX_BYTES,
    DENSITY_THRESHOLD_MAX,
    DENSITY_THRESHOLD_MIN,
    PREFETCH_CHOICES,
    budget_bounds,
    cache_dir_problem,
    is_absolute_path,
    validate_budget,
    validate_prefetch_screens,
)
from tinyh5.services.recent import MAX_RECENT

__all__ = [
    "BELOW_SIZE_MAX",
    "CACHE_CAP_MAX_BYTES",
    "DEFAULT_BELOW_SIZES",
    "DEFAULT_BUDGET_BYTES",
    "DEFAULT_CACHE_CAP_BYTES",
    "DEFAULT_CACHE_DIR",
    "DEFAULT_DATASET_TAB",
    "DEFAULT_DATA_BELOW",
    "DEFAULT_DENSITY_THRESHOLD",
    "DEFAULT_EXPORT_FORMAT",
    "DEFAULT_EXPORT_HEADER",
    "DEFAULT_EXPORT_ROW_NUMBERS",
    "DEFAULT_FLOAT_DECIMALS",
    "DEFAULT_FLOAT_FORMAT",
    "DEFAULT_HIST_BINS",
    "DEFAULT_HIST_LOG_Y",
    "DEFAULT_IMAGE_COLORBAR",
    "DEFAULT_IMAGE_COLORMAP",
    "DEFAULT_IMAGE_CONTRAST",
    "DEFAULT_IMAGE_CONTROLS",
    "DEFAULT_INT_FORMAT",
    "DEFAULT_LAST_WIDTHS",
    "DEFAULT_PIN_INDEX",
    "DEFAULT_PLOT_GRID_LINES",
    "DEFAULT_PLOT_LEGEND",
    "DEFAULT_PREFETCH_SCREENS",
    "DEFAULT_SEARCH_ATTR_NAMES",
    "DEFAULT_SEARCH_ATTR_VALUES",
    "DEFAULT_SEARCH_SHOWN",
    "DEFAULT_SEARCH_SIZES",
    "DEFAULT_SERIES_PANEL",
    "DEFAULT_SETTINGS_PAGE",
    "DEFAULT_STATS_PANE",
    "DEFAULT_STATS_SIZES",
    "DEFAULT_THOUSANDS_SEPARATOR",
    "DENSITY_THRESHOLD_MAX",
    "DENSITY_THRESHOLD_MIN",
    "FLOAT_DECIMALS_MAX",
    "HIST_BIN_CHOICES",
    "IMAGE_CONTROLS_WIDTH_MAX",
    "IMAGE_CONTROLS_WIDTH_MIN",
    "SERIES_PANEL_WIDTH_MAX",
    "SERIES_PANEL_WIDTH_MIN",
    "SETTINGS_VERSION",
    "DatasetTab",
    "ExportFileFormat",
    "FloatFormat",
    "ImageColormap",
    "ImageContrast",
    "IntFormat",
    "Preference",
    "Settings",
    "SettingsPage",
    "ThousandsSeparator",
    "snap_hist_bins",
]

log = logging.getLogger(__name__)

SETTINGS_VERSION: Final = 1
#: Same values as ``tinyh5.ui.theme.manager.Preference`` (services cannot import the UI layer).
Preference = Literal["system", "light", "dark"]
_PREFERENCES: Final[tuple[str, ...]] = get_args(Preference)
DEFAULT_LAST_WIDTHS: Final = (280, 320)
#: Plausible pixel widths (pane and tree column): no wider than one of the widest screens,
#: 7,680 px (8K at 100 % scaling); anything else in the file is treated as damage (99,999 px
#: columns scrolled the tree 199,748 px sideways).
_MAX_WIDTH: Final = 8_000
_MAX_COLUMNS: Final = 64
_SPLITTER_NAME = re.compile(r"[A-Za-z0-9_]+")

#: Grid number formats, as stored: the names ``cells.NumberFormat`` uses for its
#: ``float_mode`` and ``int_mode``.
FloatFormat = Literal["auto", "fixed", "scientific"]
IntFormat = Literal["plain", "grouped", "hex"]
#: Names of the thousands separators (``cells.SEPARATORS`` maps them to the characters).
ThousandsSeparator = Literal["comma", "underscore", "space", "apostrophe", "thin_space"]
#: The center tab shown for a dataset row (Milestone 4 adds the Plot tab between the two,
#: Milestone 5a the Image tab after Summary, M5a contract 4.6).
DatasetTab = Literal["data", "plot", "summary", "image"]
#: The Image tab's colormaps, as stored (the names of ``ui.image.model.ColormapName``; services
#: cannot import the UI layer).
ImageColormap = Literal["viridis", "magma", "gray", "diverging"]
#: The contrast modes that persist: Visible Area and Custom belong to one view (M5a 4.6).
ImageContrast = Literal["auto", "minmax"]
#: The data export's file formats (the values of ``export_types.ExportFormat``).
ExportFileFormat = Literal["csv", "npy"]
#: The Settings dialog's pages, in the order of its page list (5b contract 4.4.3, 5.3).
SettingsPage = Literal["general", "memory", "cache", "data", "plot", "image", "export", "search"]
_FLOAT_FORMATS: Final[tuple[str, ...]] = get_args(FloatFormat)
_INT_FORMATS: Final[tuple[str, ...]] = get_args(IntFormat)
_SEPARATORS: Final[tuple[str, ...]] = get_args(ThousandsSeparator)
_DATASET_TABS: Final[tuple[str, ...]] = get_args(DatasetTab)
_IMAGE_COLORMAPS: Final[tuple[str, ...]] = get_args(ImageColormap)
_IMAGE_CONTRASTS: Final[tuple[str, ...]] = get_args(ImageContrast)
_EXPORT_FORMATS: Final[tuple[str, ...]] = get_args(ExportFileFormat)
_SETTINGS_PAGES: Final[tuple[str, ...]] = get_args(SettingsPage)
#: Stored page name -> the typed name (the stored text is checked exactly, case-sensitively).
_PAGE_BY_NAME: Final[dict[str, SettingsPage]] = {name: name for name in get_args(SettingsPage)}
#: Separator character -> its stored name (``cells.SEPARATORS`` inverted).
_SEPARATOR_NAMES: Final[dict[str, str]] = {char: name for name, char in SEPARATORS.items()}
DEFAULT_FLOAT_FORMAT: Final[FloatFormat] = "auto"
DEFAULT_FLOAT_DECIMALS: Final = 6
#: Decimals of the fixed and scientific float formats: 0..17 (17 significant digits identify
#: every float64).
FLOAT_DECIMALS_MAX: Final = 17
DEFAULT_INT_FORMAT: Final[IntFormat] = "plain"
DEFAULT_THOUSANDS_SEPARATOR: Final[ThousandsSeparator] = "comma"
DEFAULT_PIN_INDEX: Final = True
DEFAULT_DATASET_TAB: Final[DatasetTab] = "data"

# -- plot (Milestone 4, contract 4.2.8) ----------------------------------------------------------
#: Drawn points (rows x visible series) above which a scatter becomes a density plot; the
#: accepted range is a product decision, the default PROMPT's (contract 7 #10).
#: ``DENSITY_THRESHOLD_MIN`` / ``MAX`` live in ``preferences`` (re-exported here).
DEFAULT_DENSITY_THRESHOLD: Final = 200_000
#: Histogram display bins: ``core.stats.BIN_CHOICES``, the divisors of 72,000 in 10..2,400, so
#: changing the bins re-bins the 72,000 fine counts exactly [DC16].
HIST_BIN_CHOICES: Final[tuple[int, ...]] = BIN_CHOICES
DEFAULT_HIST_BINS: Final = 100
DEFAULT_HIST_LOG_Y: Final = False
DEFAULT_PLOT_GRID_LINES: Final = True
DEFAULT_PLOT_LEGEND: Final = True
DEFAULT_DATA_BELOW: Final = False
#: The disk cache's cap; 0 turns the disk cache off (contract 3.9, 11.3 #1); its largest value,
#: ``CACHE_CAP_MAX_BYTES`` (64 GiB), lives in ``preferences`` (re-exported here).
DEFAULT_CACHE_CAP_BYTES: Final = 1 << 30
#: The series panel beside the plot: (width in pixels, collapsed).
DEFAULT_SERIES_PANEL: Final[tuple[int, bool]] = (240, False)
SERIES_PANEL_WIDTH_MIN: Final = 160
SERIES_PANEL_WIDTH_MAX: Final = 640
#: The splitter of Show Data Below Plot: (plot height, grid height) in pixels.
DEFAULT_BELOW_SIZES: Final[tuple[int, int]] = (600, 300)
#: Plausible pane heights: as for widths, one of the largest screens; a larger stored value is
#: damage (and ``QSplitter.setSizes`` takes C ints). The statistics pane's splitter (5a) uses the
#: same limit.
BELOW_SIZE_MAX: Final = _MAX_WIDTH

# -- image, statistics and export (Milestone 5a, contract 4.6) ------------------------------------
#: The colormap of data images: Viridis (PROMPT's first); ``CLASS="IMAGE"`` and uint8/uint16 data
#: show in Gray whatever this says (M5a 7 #4).
DEFAULT_IMAGE_COLORMAP: Final[ImageColormap] = "viridis"
DEFAULT_IMAGE_CONTRAST: Final[ImageContrast] = "auto"
DEFAULT_IMAGE_COLORBAR: Final = True
#: The Image tab's side panel: (width in pixels, collapsed).
DEFAULT_IMAGE_CONTROLS: Final[tuple[int, bool]] = (220, False)
IMAGE_CONTROLS_WIDTH_MIN: Final = 160
IMAGE_CONTROLS_WIDTH_MAX: Final = 640
#: View > Show Column Statistics.
DEFAULT_STATS_PANE: Final = False
#: The splitter of the statistics pane under the grid: (grid height, pane height) in pixels.
DEFAULT_STATS_SIZES: Final[tuple[int, int]] = (600, 160)
DEFAULT_EXPORT_FORMAT: Final[ExportFileFormat] = "csv"
DEFAULT_EXPORT_ROW_NUMBERS: Final = True
DEFAULT_EXPORT_HEADER: Final = True

# -- memory, cache folder, prefetch, search and the dialog (Milestone 5b, contract 4.6) ---------
#: ``memory/budget_bytes``: 0 is "automatic" (``budget.default_total()``, PROMPT 1.2's rule).
DEFAULT_BUDGET_BYTES: Final = 0
#: ``cache/dir``: ``""`` is the default folder (``AppPaths.cache_dir``).
DEFAULT_CACHE_DIR: Final = ""
#: ``grid/prefetch_screens``: M3's margin of one screen.
DEFAULT_PREFETCH_SCREENS: Final = 1
#: The Search Results pane's options (off: matching attributes costs 5-10x, 5b 7 #1).
DEFAULT_SEARCH_ATTR_NAMES: Final = False
DEFAULT_SEARCH_ATTR_VALUES: Final = False
#: The sidebar's splitter between the tree and the Search Results pane: (tree, results) heights.
DEFAULT_SEARCH_SIZES: Final[tuple[int, int]] = (420, 240)
#: View > Show Search Results (the pane is hidden until first used).
DEFAULT_SEARCH_SHOWN: Final = False
#: The Settings dialog's page shown first.
DEFAULT_SETTINGS_PAGE: Final[SettingsPage] = "general"

_K_GEOMETRY: Final = "window/geometry"
_K_STATE: Final = "window/state"
_K_STATE_VERSION: Final = "window/state_version"
_K_LAST_WIDTHS: Final = "splitter/last_widths"
_K_RECENT: Final = "recent/files"
_K_THEME: Final = "ui/theme"
_K_COLUMNS: Final = "tree/column_widths"
_K_FLOAT_FORMAT: Final = "grid/float_format"
_K_FLOAT_DECIMALS: Final = "grid/float_decimals"
_K_INT_FORMAT: Final = "grid/int_format"
_K_SEPARATOR: Final = "grid/thousands_separator"
_K_PIN_INDEX: Final = "grid/pin_index"
_K_DATASET_TAB: Final = "center/dataset_tab"
_K_DENSITY_THRESHOLD: Final = "plot/density_threshold"
_K_HIST_BINS: Final = "plot/hist_bins"
_K_HIST_LOG_Y: Final = "plot/hist_log_y"
_K_GRID_LINES: Final = "plot/grid_lines"
_K_LEGEND: Final = "plot/legend"
_K_DATA_BELOW: Final = "plot/data_below"
_K_EXPORT_DIR: Final = "plot/export_dir"
_K_CACHE_CAP: Final = "plot/cache_cap_bytes"
_K_PANEL_WIDTH: Final = "plot/series_panel_width"
_K_PANEL_COLLAPSED: Final = "plot/series_panel_collapsed"
_K_BELOW_SIZES: Final = "plot/below_sizes"
_K_IMAGE_COLORMAP: Final = "image/colormap"
_K_IMAGE_CONTRAST: Final = "image/contrast"
_K_IMAGE_COLORBAR: Final = "image/colorbar"
_K_IMAGE_CONTROLS_WIDTH: Final = "image/controls_width"
_K_IMAGE_CONTROLS_COLLAPSED: Final = "image/controls_collapsed"
_K_STATS_PANE: Final = "grid/stats_pane"
_K_STATS_SIZES: Final = "grid/stats_sizes"
_K_DATA_EXPORT_DIR: Final = "export/dir"
_K_EXPORT_FORMAT: Final = "export/format"
_K_EXPORT_ROW_NUMBERS: Final = "export/row_numbers"
_K_EXPORT_HEADER: Final = "export/header"
_K_BUDGET: Final = "memory/budget_bytes"
_K_CACHE_DIR: Final = "cache/dir"
_K_PREFETCH: Final = "grid/prefetch_screens"
_K_SEARCH_ATTR_NAMES: Final = "search/attr_names"
_K_SEARCH_ATTR_VALUES: Final = "search/attr_values"
_K_SEARCH_SIZES: Final = "sidebar/search_sizes"
_K_SEARCH_SHOWN: Final = "sidebar/search_shown"
_K_SETTINGS_PAGE: Final = "settings/page"


def _panel_key(name: str) -> str:
    if name not in ("sidebar", "inspector"):
        raise ValueError(f"unknown panel {name!r}")
    return f"panels/{name}"


def _splitter_key(name: str) -> str:
    if not _SPLITTER_NAME.fullmatch(name) or name == "last_widths":
        raise ValueError(f"invalid splitter name {name!r}")
    return f"splitter/{name}"


def _as_int(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        try:
            return int(value.strip())
        except ValueError:
            return None
    return None


def _decimals(value: object) -> int:
    """``value`` as a decimals count 0..FLOAT_DECIMALS_MAX; ``ValueError`` otherwise (bools and
    non-integers included)."""
    if isinstance(value, bool) or not isinstance(value, SupportsIndex):
        raise ValueError(f"invalid float decimals {value!r}")
    n = operator.index(value)
    if not 0 <= n <= FLOAT_DECIMALS_MAX:
        raise ValueError(f"float decimals {n} outside 0..{FLOAT_DECIMALS_MAX}")
    return n


def _integer(value: object, what: str) -> int:
    """``value`` as a Python int (NumPy integers included); ``ValueError`` for bools, floats,
    strings and everything else that is not an integer."""
    if isinstance(value, bool) or not isinstance(value, SupportsIndex):
        raise ValueError(f"invalid {what} {value!r}")
    return operator.index(value)


def _in_range(value: object, lo: int, hi: int, what: str) -> int:
    """``value`` as an int in ``lo..hi``; ``ValueError`` otherwise."""
    n = _integer(value, what)
    if not lo <= n <= hi:
        raise ValueError(f"{what} {n:,} outside {lo:,}..{hi:,}")
    return n


def snap_hist_bins(n: int) -> int:
    """The :data:`HIST_BIN_CHOICES` entry nearest to ``n`` (ties: the smaller):
    ``core.stats.snap_bins``."""
    return snap_bins(n)


def _clamp(n: int, lo: int, hi: int) -> int:
    return lo if n < lo else hi if n > hi else n


def _export_dir_text(value: object) -> str:
    """``value`` as the stored text of ``plot/export_dir`` or ``export/dir``: ``""`` (no folder)
    or an absolute path without NUL characters; ``ValueError`` otherwise."""
    if not isinstance(value, str):
        raise ValueError(f"invalid export folder {value!r}")
    text = str(value)  # a plain str, also for str subclasses such as numpy.str_
    if text and ("\0" in text or not is_absolute_path(text)):
        raise ValueError(f"invalid export folder {text!r}: not an absolute path")
    return text


def _choice(value: object, choices: tuple[str, ...], what: str) -> str:
    if not isinstance(value, str) or value not in choices:
        raise ValueError(f"unknown {what} {value!r}")
    return str(value)  # a plain str, also for str subclasses such as numpy.str_


def _widths(values: object, count: int | None) -> list[int] | None:
    """Positive plausible ints from a list read with ``type=list``; None if any is not."""
    if not isinstance(values, list) or (count is not None and len(values) != count):
        return None
    out: list[int] = []
    for value in values:
        n = _as_int(value)
        if n is None or not 0 < n <= _MAX_WIDTH:
            return None
        out.append(n)
    return out


class Settings:
    """Typed, validating accessors over ``QSettings(str(path), IniFormat)`` (UI thread)."""

    def __init__(self, path: Path) -> None:
        self._path = Path(path)
        self._qs = QSettings(str(self._path), QSettings.Format.IniFormat)
        self._initial_status = self._qs.status()
        if self._initial_status == QSettings.Status.FormatError:
            # Qt parses what it can of a damaged file, and keys from a broken section can land
            # under another name; start from defaults instead (a copy of the file is kept).
            log.warning("settings file %s is damaged; using defaults", self._path)
            backup = self._path.with_name(self._path.name + ".corrupt")
            try:
                shutil.copyfile(self._path, backup)
            except OSError as exc:
                log.warning("could not keep a copy of the damaged settings file: %s", exc)
            self._qs.clear()

    @property
    def path(self) -> Path:
        """The INI file."""
        return self._path

    def status_ok(self) -> bool:
        """False when the file was damaged when read (defaults used) or cannot be written."""
        return (
            self._initial_status == QSettings.Status.NoError
            and self._qs.status() != QSettings.Status.AccessError
        )

    # -- reading helpers -------------------------------------------------------------------

    def _read(self, key: str, kind: type) -> object:
        """``value(key, type=kind)``; None when the key is missing or Qt cannot convert it."""
        if not self._qs.contains(key):
            return None
        try:
            return self._qs.value(key, None, type=kind)
        except Exception:
            # Qt raises TypeError/ValueError when a stored value cannot become ``kind``.
            log.warning("settings key %s holds a value of the wrong type", key, exc_info=True)
            return None

    def _bytes(self, key: str) -> QByteArray | None:
        value = self._read(key, QByteArray)
        if isinstance(value, QByteArray) and not value.isEmpty():
            return value
        return None

    def _bool(self, key: str, default: bool) -> bool:
        value = self._read(key, str)
        if isinstance(value, str):
            text = value.strip().lower()
            if text in ("true", "1"):
                return True
            if text in ("false", "0"):
                return False
        return default

    def _list(self, key: str) -> list[object] | None:
        value = self._read(key, list)
        return value if isinstance(value, list) else None

    def _name(self, key: str, choices: tuple[str, ...]) -> str | None:
        """The stored name when it is one of ``choices`` (exact, case-sensitive), else None."""
        value = self._read(key, str)
        return value if isinstance(value, str) and value in choices else None

    # -- window ----------------------------------------------------------------------------

    def geometry(self) -> QByteArray | None:
        """``QWidget.saveGeometry()`` bytes, or None. Restoring may still return False (garbage
        or another Qt version): the caller then lays the window out by default."""
        return self._bytes(_K_GEOMETRY)

    def set_geometry(self, v: QByteArray) -> None:
        self._qs.setValue(_K_GEOMETRY, QByteArray(v))

    def window_state(self) -> QByteArray | None:
        """``QMainWindow.saveState()`` bytes, ignored unless written with this
        :data:`SETTINGS_VERSION`."""
        if _as_int(self._read(_K_STATE_VERSION, str)) != SETTINGS_VERSION:
            return None
        return self._bytes(_K_STATE)

    def set_window_state(self, v: QByteArray) -> None:
        self._qs.setValue(_K_STATE, QByteArray(v))
        self._qs.setValue(_K_STATE_VERSION, SETTINGS_VERSION)

    def splitter(self, name: str) -> QByteArray | None:
        """``QSplitter.saveState()`` bytes of the splitter ``name`` (letters, digits, ``_``)."""
        return self._bytes(_splitter_key(name))

    def set_splitter(self, name: str, v: QByteArray) -> None:
        self._qs.setValue(_splitter_key(name), QByteArray(v))

    def panel_visible(self, name: Literal["sidebar", "inspector"]) -> bool:
        """Whether the tree (``sidebar``) or inspector pane is shown; True by default."""
        return self._bool(_panel_key(name), True)

    def set_panel_visible(self, name: Literal["sidebar", "inspector"], v: bool) -> None:
        self._qs.setValue(_panel_key(name), bool(v))

    def last_widths(self) -> tuple[int, int]:
        """Last non-zero widths of the tree and inspector panes; (280, 320) by default."""
        widths = _widths(self._list(_K_LAST_WIDTHS), 2)
        if widths is None:
            return DEFAULT_LAST_WIDTHS
        return widths[0], widths[1]

    def set_last_widths(self, v: tuple[int, int]) -> None:
        tree, inspector = v
        self._qs.setValue(_K_LAST_WIDTHS, [int(tree), int(inspector)])

    # -- content ---------------------------------------------------------------------------

    def recent(self) -> list[str]:
        """Recent file paths as stored (most recent first, at most ten, no empty strings)."""
        values = self._list(_K_RECENT)
        if values is None:
            return []
        return [v for v in values if isinstance(v, str) and v and "\0" not in v][:MAX_RECENT]

    def set_recent(self, paths: Sequence[str]) -> None:
        self._qs.setValue(_K_RECENT, [str(p) for p in paths][:MAX_RECENT])

    def theme(self) -> Preference:
        """The theme preference; ``"system"`` by default or when the stored value is unknown."""
        value = self._read(_K_THEME, str)
        if value == "light":
            return "light"
        if value == "dark":
            return "dark"
        return "system"

    def set_theme(self, v: Preference) -> None:
        if v not in _PREFERENCES:
            raise ValueError(f"unknown theme preference {v!r}")
        self._qs.setValue(_K_THEME, v)

    def tree_column_widths(self) -> list[int]:
        """Tree column widths in pixels; empty (the view's defaults) when unset or damaged."""
        values = self._list(_K_COLUMNS)
        if values is None or len(values) > _MAX_COLUMNS:
            return []
        return _widths(values, None) or []

    def set_tree_column_widths(self, v: Sequence[int]) -> None:
        self._qs.setValue(_K_COLUMNS, [int(w) for w in v][:_MAX_COLUMNS])

    # -- grid and center (Milestone 3) -----------------------------------------------------

    def float_format(self) -> FloatFormat:
        """How the grid shows floats: ``auto`` (default), ``fixed`` or ``scientific``."""
        value = self._name(_K_FLOAT_FORMAT, _FLOAT_FORMATS)
        if value == "fixed":
            return "fixed"
        if value == "scientific":
            return "scientific"
        return DEFAULT_FLOAT_FORMAT

    def set_float_format(self, v: FloatFormat) -> None:
        self._qs.setValue(_K_FLOAT_FORMAT, _choice(v, _FLOAT_FORMATS, "float format"))

    def float_decimals(self) -> int:
        """Decimals of the fixed and scientific float formats, 0..17; 6 by default."""
        n = _as_int(self._read(_K_FLOAT_DECIMALS, str))
        if n is None or not 0 <= n <= FLOAT_DECIMALS_MAX:
            return DEFAULT_FLOAT_DECIMALS
        return n

    def set_float_decimals(self, v: int) -> None:
        self._qs.setValue(_K_FLOAT_DECIMALS, _decimals(v))

    def int_format(self) -> IntFormat:
        """How the grid shows integers: ``plain`` (default), ``grouped`` or ``hex``."""
        value = self._name(_K_INT_FORMAT, _INT_FORMATS)
        if value == "grouped":
            return "grouped"
        if value == "hex":
            return "hex"
        return DEFAULT_INT_FORMAT

    def set_int_format(self, v: IntFormat) -> None:
        self._qs.setValue(_K_INT_FORMAT, _choice(v, _INT_FORMATS, "integer format"))

    def thousands_separator(self) -> ThousandsSeparator:
        """The name of the separator of grouped integers; ``comma`` by default."""
        value = self._name(_K_SEPARATOR, _SEPARATORS)
        if value == "underscore":
            return "underscore"
        if value == "space":
            return "space"
        if value == "apostrophe":
            return "apostrophe"
        if value == "thin_space":
            return "thin_space"
        return DEFAULT_THOUSANDS_SEPARATOR

    def set_thousands_separator(self, v: ThousandsSeparator) -> None:
        self._qs.setValue(_K_SEPARATOR, _choice(v, _SEPARATORS, "thousands separator"))

    def number_format(self) -> NumberFormat:
        """The grid's number formats as one ``cells.NumberFormat`` (each key validated on its
        own: a damaged key reads as its default, the others keep their values)."""
        return NumberFormat(
            float_mode=self.float_format(),
            float_decimals=self.float_decimals(),
            int_mode=self.int_format(),
            separator=SEPARATORS[self.thousands_separator()],
        )

    def set_number_format(self, v: NumberFormat) -> None:
        """Store the four number keys of ``v``. Everything is checked before anything is
        written: an unknown mode, decimals outside 0..17 or a separator that is not a value of
        ``cells.SEPARATORS`` raises ``ValueError`` and leaves the file as it was."""
        if not isinstance(v, NumberFormat):
            raise TypeError(f"expected a NumberFormat, got {type(v).__name__}")
        float_mode = _choice(v.float_mode, _FLOAT_FORMATS, "float format")
        decimals = _decimals(v.float_decimals)
        int_mode = _choice(v.int_mode, _INT_FORMATS, "integer format")
        separator = _SEPARATOR_NAMES.get(str(v.separator))
        if separator is None:
            raise ValueError(f"unknown thousands separator {v.separator!r}")
        self._qs.setValue(_K_FLOAT_FORMAT, float_mode)
        self._qs.setValue(_K_FLOAT_DECIMALS, decimals)
        self._qs.setValue(_K_INT_FORMAT, int_mode)
        self._qs.setValue(_K_SEPARATOR, separator)

    def pin_index(self) -> bool:
        """Whether the grid's index column stays pinned at the left; True by default."""
        return self._bool(_K_PIN_INDEX, DEFAULT_PIN_INDEX)

    def set_pin_index(self, v: bool) -> None:
        self._qs.setValue(_K_PIN_INDEX, bool(v))

    def dataset_tab(self) -> DatasetTab:
        """The center tab shown when a dataset is selected: ``data`` (default), ``plot``,
        ``summary`` or ``image`` (the last one chosen; the window shows Data for a dataset
        without an Image tab and keeps this value, M5a 4.5 #6)."""
        value = self._name(_K_DATASET_TAB, _DATASET_TABS)
        if value == "plot":
            return "plot"
        if value == "summary":
            return "summary"
        if value == "image":
            return "image"
        return DEFAULT_DATASET_TAB

    def set_dataset_tab(self, v: DatasetTab) -> None:
        self._qs.setValue(_K_DATASET_TAB, _choice(v, _DATASET_TABS, "dataset tab"))

    # -- plot (Milestone 4) ----------------------------------------------------------------

    def _int(self, key: str, lo: int, hi: int, default: int) -> int:
        """The stored int when it lies in ``lo..hi``, else ``default``."""
        n = _as_int(self._read(key, str))
        if n is None or not lo <= n <= hi:
            return default
        return n

    def density_threshold(self) -> int:
        """Drawn points (rows x visible series) above which a scatter is drawn as a density
        plot: 1,000..10,000,000, 200,000 by default."""
        return self._int(
            _K_DENSITY_THRESHOLD,
            DENSITY_THRESHOLD_MIN,
            DENSITY_THRESHOLD_MAX,
            DEFAULT_DENSITY_THRESHOLD,
        )

    def set_density_threshold(self, v: int) -> None:
        n = _in_range(v, DENSITY_THRESHOLD_MIN, DENSITY_THRESHOLD_MAX, "density threshold")
        self._qs.setValue(_K_DENSITY_THRESHOLD, n)

    def hist_bins(self) -> int:
        """Histogram bins: a stored positive count snapped to the nearest
        :data:`HIST_BIN_CHOICES` entry (ties: the smaller); 100 by default or when the stored
        value is not a positive integer."""
        n = _as_int(self._read(_K_HIST_BINS, str))
        if n is None or n < 1:
            return DEFAULT_HIST_BINS
        return snap_hist_bins(n)

    def set_hist_bins(self, v: int) -> None:
        """Store ``v`` snapped to :data:`HIST_BIN_CHOICES`; ``ValueError`` unless ``v`` is a
        positive integer."""
        n = _integer(v, "histogram bins")
        if n < 1:
            raise ValueError(f"invalid histogram bins {n:,}: not positive")
        self._qs.setValue(_K_HIST_BINS, snap_hist_bins(n))

    def hist_log_y(self) -> bool:
        """A histogram's Log Y (its count axis); False by default."""
        return self._bool(_K_HIST_LOG_Y, DEFAULT_HIST_LOG_Y)

    def set_hist_log_y(self, v: bool) -> None:
        self._qs.setValue(_K_HIST_LOG_Y, bool(v))

    def plot_grid_lines(self) -> bool:
        """Whether plots draw grid lines; True by default."""
        return self._bool(_K_GRID_LINES, DEFAULT_PLOT_GRID_LINES)

    def set_plot_grid_lines(self, v: bool) -> None:
        self._qs.setValue(_K_GRID_LINES, bool(v))

    def plot_legend(self) -> bool:
        """Whether plots show their legend; True by default."""
        return self._bool(_K_LEGEND, DEFAULT_PLOT_LEGEND)

    def set_plot_legend(self, v: bool) -> None:
        self._qs.setValue(_K_LEGEND, bool(v))

    def data_below(self) -> bool:
        """View > Show Data Below Plot; False by default."""
        return self._bool(_K_DATA_BELOW, DEFAULT_DATA_BELOW)

    def set_data_below(self, v: bool) -> None:
        self._qs.setValue(_K_DATA_BELOW, bool(v))

    def _existing_dir(self, key: str) -> str:
        """The folder stored under ``key`` when it is an absolute path of an existing folder,
        else ``""`` (one ``stat``)."""
        value = self._read(key, str)
        try:
            text = _export_dir_text(value)
        except ValueError:
            return ""
        if not text:
            return ""
        try:
            return text if os.path.isdir(text) else ""
        except (OSError, ValueError):  # an unusable path on this platform
            return ""

    def export_dir(self) -> str:
        """The folder of the last plot (or image) PNG export when it still is an existing
        folder (an absolute path); ``""`` otherwise (the export dialog then starts in
        Documents). One ``stat`` of that folder, when an export dialog opens."""
        return self._existing_dir(_K_EXPORT_DIR)

    def set_export_dir(self, v: str) -> None:
        """Store the export folder: an absolute path, or ``""`` to forget it; ``ValueError``
        for anything else. Whether it exists is checked when it is read."""
        self._qs.setValue(_K_EXPORT_DIR, _export_dir_text(v))

    def cache_cap_bytes(self) -> int:
        """The plot disk cache's cap in bytes: 0 (no disk cache) .. 64 GiB, 1 GiB by
        default."""
        return self._int(_K_CACHE_CAP, 0, CACHE_CAP_MAX_BYTES, DEFAULT_CACHE_CAP_BYTES)

    def set_cache_cap_bytes(self, v: int) -> None:
        n = _in_range(v, 0, CACHE_CAP_MAX_BYTES, "plot cache cap")
        self._qs.setValue(_K_CACHE_CAP, n)

    def series_panel(self) -> tuple[int, bool]:
        """The plot's series panel: (width in pixels, 160..640, default 240; collapsed,
        default False), each validated on its own."""
        width = self._int(
            _K_PANEL_WIDTH,
            SERIES_PANEL_WIDTH_MIN,
            SERIES_PANEL_WIDTH_MAX,
            DEFAULT_SERIES_PANEL[0],
        )
        return width, self._bool(_K_PANEL_COLLAPSED, DEFAULT_SERIES_PANEL[1])

    def set_series_panel(self, width: int, collapsed: bool) -> None:
        """Store the series panel's width (clamped to 160..640) and collapsed state;
        ``ValueError`` when ``width`` is not an integer."""
        n = _clamp(
            _integer(width, "series panel width"), SERIES_PANEL_WIDTH_MIN, SERIES_PANEL_WIDTH_MAX
        )
        self._qs.setValue(_K_PANEL_WIDTH, n)
        self._qs.setValue(_K_PANEL_COLLAPSED, bool(collapsed))

    def below_sizes(self) -> tuple[int, int]:
        """Heights of the plot and of the data grid under it (Show Data Below Plot): two
        plausible positive ints, (600, 300) by default."""
        sizes = _widths(self._list(_K_BELOW_SIZES), 2)
        if sizes is None:
            return DEFAULT_BELOW_SIZES
        return sizes[0], sizes[1]

    def set_below_sizes(self, plot: int, grid: int) -> None:
        """Store the two heights, each clamped to 1..:data:`BELOW_SIZE_MAX` (a collapsed pane
        is kept as 1 px); ``ValueError`` when either is not an integer."""
        heights = [
            _clamp(_integer(plot, "plot height"), 1, BELOW_SIZE_MAX),
            _clamp(_integer(grid, "grid height"), 1, BELOW_SIZE_MAX),
        ]
        self._qs.setValue(_K_BELOW_SIZES, heights)

    # -- image, statistics and export (Milestone 5a) ---------------------------------------

    def image_colormap(self) -> ImageColormap:
        """The colormap of data images: ``viridis`` (default), ``magma``, ``gray`` or
        ``diverging`` (Blue-White-Red); the last one chosen."""
        value = self._name(_K_IMAGE_COLORMAP, _IMAGE_COLORMAPS)
        if value == "magma":
            return "magma"
        if value == "gray":
            return "gray"
        if value == "diverging":
            return "diverging"
        return DEFAULT_IMAGE_COLORMAP

    def set_image_colormap(self, v: ImageColormap) -> None:
        self._qs.setValue(_K_IMAGE_COLORMAP, _choice(v, _IMAGE_COLORMAPS, "image colormap"))

    def image_contrast(self) -> ImageContrast:
        """The contrast an image opens with: ``auto`` (1st-99th percentile, default) or
        ``minmax``."""
        value = self._name(_K_IMAGE_CONTRAST, _IMAGE_CONTRASTS)
        if value == "minmax":
            return "minmax"
        return DEFAULT_IMAGE_CONTRAST

    def set_image_contrast(self, v: ImageContrast) -> None:
        """Store ``auto`` or ``minmax``; ``ValueError`` for anything else (Visible Area and
        Custom are not remembered)."""
        self._qs.setValue(_K_IMAGE_CONTRAST, _choice(v, _IMAGE_CONTRASTS, "image contrast"))

    def image_colorbar(self) -> bool:
        """Whether the Image tab shows its color bar; True by default."""
        return self._bool(_K_IMAGE_COLORBAR, DEFAULT_IMAGE_COLORBAR)

    def set_image_colorbar(self, v: bool) -> None:
        self._qs.setValue(_K_IMAGE_COLORBAR, bool(v))

    def image_controls(self) -> tuple[int, bool]:
        """The Image tab's side panel: (width in pixels, 160..640, default 220; collapsed,
        default False), each validated on its own."""
        width = self._int(
            _K_IMAGE_CONTROLS_WIDTH,
            IMAGE_CONTROLS_WIDTH_MIN,
            IMAGE_CONTROLS_WIDTH_MAX,
            DEFAULT_IMAGE_CONTROLS[0],
        )
        return width, self._bool(_K_IMAGE_CONTROLS_COLLAPSED, DEFAULT_IMAGE_CONTROLS[1])

    def set_image_controls(self, width: int, collapsed: bool) -> None:
        """Store the side panel's width (clamped to 160..640) and collapsed state;
        ``ValueError`` when ``width`` is not an integer."""
        n = _clamp(
            _integer(width, "image controls width"),
            IMAGE_CONTROLS_WIDTH_MIN,
            IMAGE_CONTROLS_WIDTH_MAX,
        )
        self._qs.setValue(_K_IMAGE_CONTROLS_WIDTH, n)
        self._qs.setValue(_K_IMAGE_CONTROLS_COLLAPSED, bool(collapsed))

    def stats_pane(self) -> bool:
        """View > Show Column Statistics; False by default."""
        return self._bool(_K_STATS_PANE, DEFAULT_STATS_PANE)

    def set_stats_pane(self, v: bool) -> None:
        self._qs.setValue(_K_STATS_PANE, bool(v))

    def stats_sizes(self) -> tuple[int, int]:
        """Heights of the data grid and of the statistics pane under it: two plausible
        positive ints, (600, 160) by default."""
        sizes = _widths(self._list(_K_STATS_SIZES), 2)
        if sizes is None:
            return DEFAULT_STATS_SIZES
        return sizes[0], sizes[1]

    def set_stats_sizes(self, grid: int, pane: int) -> None:
        """Store the two heights, each clamped to 1..:data:`BELOW_SIZE_MAX` (a collapsed pane
        is kept as 1 px); ``ValueError`` when either is not an integer."""
        heights = [
            _clamp(_integer(grid, "grid height"), 1, BELOW_SIZE_MAX),
            _clamp(_integer(pane, "statistics pane height"), 1, BELOW_SIZE_MAX),
        ]
        self._qs.setValue(_K_STATS_SIZES, heights)

    def data_export_dir(self) -> str:
        """The folder of the last data export (``export/dir``) when it still is an existing
        folder (an absolute path); ``""`` otherwise (the save dialog then starts in
        Documents). One ``stat``, when the save dialog opens."""
        return self._existing_dir(_K_DATA_EXPORT_DIR)

    def set_data_export_dir(self, v: str) -> None:
        """Store the data export folder: an absolute path, or ``""`` to forget it;
        ``ValueError`` for anything else. Whether it exists is checked when it is read."""
        self._qs.setValue(_K_DATA_EXPORT_DIR, _export_dir_text(v))

    def export_format(self) -> ExportFileFormat:
        """The data export's format: ``csv`` (default) or ``npy``; the last one chosen."""
        value = self._name(_K_EXPORT_FORMAT, _EXPORT_FORMATS)
        if value == "npy":
            return "npy"
        return DEFAULT_EXPORT_FORMAT

    def set_export_format(self, v: ExportFileFormat) -> None:
        self._qs.setValue(_K_EXPORT_FORMAT, _choice(v, _EXPORT_FORMATS, "export format"))

    def export_row_numbers(self) -> bool:
        """Whether a CSV export writes the row-number column; True by default."""
        return self._bool(_K_EXPORT_ROW_NUMBERS, DEFAULT_EXPORT_ROW_NUMBERS)

    def set_export_row_numbers(self, v: bool) -> None:
        self._qs.setValue(_K_EXPORT_ROW_NUMBERS, bool(v))

    def export_header(self) -> bool:
        """Whether a CSV export writes the column names as its first line; True by default."""
        return self._bool(_K_EXPORT_HEADER, DEFAULT_EXPORT_HEADER)

    def set_export_header(self, v: bool) -> None:
        self._qs.setValue(_K_EXPORT_HEADER, bool(v))

    # -- memory, cache folder, prefetch, search and the dialog (Milestone 5b) ---------------

    def budget_bytes(self) -> int:
        """The memory budget chosen on the Memory page, in bytes: 0 (automatic, the default)
        or a custom total within ``preferences.budget_bounds`` of this computer's memory
        ceiling (``core.sysmem.memory_ceiling_bytes()``, looked up at each call). A stored total
        outside them (written on a computer with more memory, or under a lower cgroup limit
        now) reads as 0, so ``MemoryBudget(settings.budget_bytes() or None)`` is always safe."""
        n = _as_int(self._read(_K_BUDGET, str))
        if n is None or n == 0:
            return DEFAULT_BUDGET_BYTES
        lo, hi = budget_bounds(sysmem.memory_ceiling_bytes())
        return n if lo <= n <= hi else DEFAULT_BUDGET_BYTES

    def set_budget_bytes(self, v: int) -> None:
        """Store 0 (automatic) or a custom total; ``ValueError`` for anything else: a value that
        is not an integer, or one outside ``preferences.budget_bounds`` of this computer's
        memory ceiling (the message is 5.3's "Enter a budget between {lo} and {hi}.")."""
        n = _integer(v, "memory budget")
        if n != 0:
            n = validate_budget(n, sysmem.memory_ceiling_bytes())
        self._qs.setValue(_K_BUDGET, n)

    def cache_dir(self) -> str:
        """The plot cache's folder chosen on the Cache page: ``""`` (the default folder,
        ``AppPaths.cache_dir``) or an absolute path as stored. A stored value that is not an
        absolute path (``preferences.cache_dir_problem``) reads as ``""``. No file-system call:
        whether the folder can be used is checked on the I/O thread at start (3.5.3)."""
        value = self._read(_K_CACHE_DIR, str)
        if not isinstance(value, str) or not value:
            return DEFAULT_CACHE_DIR
        text = str(value)  # a plain str, also for str subclasses
        return text if cache_dir_problem(text) is None else DEFAULT_CACHE_DIR

    def set_cache_dir(self, v: str) -> None:
        """Store the cache folder: an absolute path, or ``""`` for the default folder;
        ``ValueError`` for anything else (a relative path or one holding NUL: 5.3's "Enter an
        absolute folder path.")."""
        if not isinstance(v, str):
            raise ValueError(f"invalid cache folder {v!r}")
        text = str(v)  # a plain str, also for str subclasses such as numpy.str_
        if text:
            problem = cache_dir_problem(text)
            if problem is not None:
                raise ValueError(problem)
        self._qs.setValue(_K_CACHE_DIR, text)

    def prefetch_screens(self) -> int:
        """Screens of rows the grid reads ahead in the scroll direction: 0 (off), 1, 2 or 4
        (``preferences.PREFETCH_CHOICES``); 1 by default."""
        n = _as_int(self._read(_K_PREFETCH, str))
        if n is None or n not in PREFETCH_CHOICES:
            return DEFAULT_PREFETCH_SCREENS
        return n

    def set_prefetch_screens(self, v: int) -> None:
        """Store 0, 1, 2 or 4; ``ValueError`` for anything else."""
        n = _integer(v, "prefetch screens")
        self._qs.setValue(_K_PREFETCH, validate_prefetch_screens(n))

    def search_attr_names(self) -> bool:
        """The Search Results pane's "Match Attribute Names"; False by default."""
        return self._bool(_K_SEARCH_ATTR_NAMES, DEFAULT_SEARCH_ATTR_NAMES)

    def set_search_attr_names(self, v: bool) -> None:
        self._qs.setValue(_K_SEARCH_ATTR_NAMES, bool(v))

    def search_attr_values(self) -> bool:
        """The Search Results pane's "Match Attribute Text Values"; False by default."""
        return self._bool(_K_SEARCH_ATTR_VALUES, DEFAULT_SEARCH_ATTR_VALUES)

    def set_search_attr_values(self, v: bool) -> None:
        self._qs.setValue(_K_SEARCH_ATTR_VALUES, bool(v))

    def search_sizes(self) -> tuple[int, int]:
        """Heights of the tree and of the Search Results pane under it in the sidebar: two
        plausible positive ints, (420, 240) by default."""
        sizes = _widths(self._list(_K_SEARCH_SIZES), 2)
        if sizes is None:
            return DEFAULT_SEARCH_SIZES
        return sizes[0], sizes[1]

    def set_search_sizes(self, tree: int, results: int) -> None:
        """Store the two heights, each clamped to 1..:data:`BELOW_SIZE_MAX` (a collapsed pane
        is kept as 1 px); ``ValueError`` when either is not an integer."""
        heights = [
            _clamp(_integer(tree, "tree height"), 1, BELOW_SIZE_MAX),
            _clamp(_integer(results, "search results height"), 1, BELOW_SIZE_MAX),
        ]
        self._qs.setValue(_K_SEARCH_SIZES, heights)

    def search_shown(self) -> bool:
        """View > Show Search Results; False by default (the pane is hidden until first
        used)."""
        return self._bool(_K_SEARCH_SHOWN, DEFAULT_SEARCH_SHOWN)

    def set_search_shown(self, v: bool) -> None:
        self._qs.setValue(_K_SEARCH_SHOWN, bool(v))

    def settings_page(self) -> SettingsPage:
        """The Settings dialog's page shown last: ``general`` (default), ``memory``, ``cache``,
        ``data``, ``plot``, ``image``, ``export`` or ``search`` (exact names)."""
        value = self._name(_K_SETTINGS_PAGE, _SETTINGS_PAGES)
        if value is None:
            return DEFAULT_SETTINGS_PAGE
        return _PAGE_BY_NAME[value]

    def set_settings_page(self, v: SettingsPage) -> None:
        self._qs.setValue(_K_SETTINGS_PAGE, _choice(v, _SETTINGS_PAGES, "settings page"))

    def sync(self) -> None:
        """Write pending changes to disk now (also done by Qt on its own schedule)."""
        self._qs.sync()
        if self._qs.status() == QSettings.Status.AccessError:
            log.warning("settings could not be written to %s", self._path)
