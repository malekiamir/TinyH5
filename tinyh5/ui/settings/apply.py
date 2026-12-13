"""The Settings dialog's applier: every value validated, stored and applied live (Milestone 5b
contract 4.4.3, 3.5.1-3.5.4, 5.3, rule 71). UI thread only.

:class:`SettingsApplier` is the one place a value of the Settings dialog goes through.
:meth:`SettingsApplier.apply` takes a settings key (the INI key, :data:`SETTING_KEYS`) and a
value, validates it with :mod:`tinyh5.services.preferences` (whose ``ValueError`` texts are
5.3's messages), stores it (``Settings.set_*``) and applies it through the injected
:class:`SettingsTargets` (the main window implements it with the services it owns), then
emits ``changed(key)``; an invalid value changes nothing and :meth:`apply` returns its
message. :meth:`SettingsApplier.restore_defaults` applies every field of a page to its default
the same way (the Data page's four number keys as one format, so the grid repaints once);
:meth:`SettingsApplier.notify` reports a change made elsewhere (the menus' theme and number
format radios, the image controls), so an open dialog follows it.

* **Memory budget** (3.5.2, rule 73): 0 is automatic; a custom total must lie in
  ``preferences.budget_bounds(memory_ceiling())``. ``SettingsTargets.set_budget_total`` calls
  ``MemoryBudget.set_total`` on the UI thread; the holders trim through their existing
  listeners.
* **Cache folder** (3.5.3, rule 71): the text is checked first (``cache_dir_problem``: an
  absolute path; ``""`` is the default folder), then on the I/O thread
  (``SettingsTargets.check_cache_dir``, answered through :meth:`SettingsApplier.cache_dir_checked`).
  One check is outstanding at a time: a folder chosen while one is checked waits for its
  answer (so every answer belongs to exactly one request, whatever the I/O thread coalesces),
  and the older answer is then dropped. An accepted folder is stored and the cache moves
  (``SettingsTargets.set_cache_dir``: ``None`` for the default folder); the folder that is
  the cache already is stored and moves nothing. ``cacheDirChecked`` forwards the answer,
  ``cacheInfo`` every ``CacheInfo`` the window hands to :meth:`cache_info_received` (the
  dialog reads ``CacheInfo.op``: a move can answer ``set_root`` and several ``clear_root``).
* **Cache size limit**: 0 ..= 64 GiB; the plot service evicts at once (``evict``).
* **Number formats and prefetch** go to the live grid (``set_number_format``,
  ``set_prefetch_screens``); the density threshold, histogram bins, image, export and search
  defaults are read where they are used, so storing them applies them.
"""

from __future__ import annotations

import dataclasses
import operator
from collections.abc import Mapping
from typing import Final, Protocol, SupportsIndex, get_args

from PySide6.QtCore import QObject, Signal

from tinyh5.core.budget import BudgetSnapshot
from tinyh5.services.cells import SEPARATORS, NumberFormat
from tinyh5.services.plot_cache import CacheDirCheck
from tinyh5.services.plot_types import CacheInfo
from tinyh5.services.preferences import (
    ABSOLUTE_FOLDER_TEXT,
    PREFETCH_TEXT,
    cache_dir_problem,
    validate_budget,
    validate_cache_cap,
    validate_density_threshold,
    validate_prefetch_screens,
)
from tinyh5.services.settings import (
    DEFAULT_BUDGET_BYTES,
    DEFAULT_CACHE_CAP_BYTES,
    DEFAULT_CACHE_DIR,
    DEFAULT_DENSITY_THRESHOLD,
    DEFAULT_EXPORT_FORMAT,
    DEFAULT_EXPORT_HEADER,
    DEFAULT_EXPORT_ROW_NUMBERS,
    DEFAULT_FLOAT_DECIMALS,
    DEFAULT_FLOAT_FORMAT,
    DEFAULT_HIST_BINS,
    DEFAULT_IMAGE_COLORBAR,
    DEFAULT_IMAGE_COLORMAP,
    DEFAULT_IMAGE_CONTRAST,
    DEFAULT_INT_FORMAT,
    DEFAULT_PREFETCH_SCREENS,
    DEFAULT_SEARCH_ATTR_NAMES,
    DEFAULT_SEARCH_ATTR_VALUES,
    DEFAULT_THOUSANDS_SEPARATOR,
    FLOAT_DECIMALS_MAX,
    ExportFileFormat,
    FloatFormat,
    ImageColormap,
    ImageContrast,
    IntFormat,
    Preference,
    Settings,
    SettingsPage,
    ThousandsSeparator,
)

__all__ = [
    "DEFAULTS",
    "KEY_BUDGET",
    "KEY_CACHE_CAP",
    "KEY_CACHE_DIR",
    "KEY_DENSITY",
    "KEY_EXPORT_DIR",
    "KEY_EXPORT_FORMAT",
    "KEY_EXPORT_HEADER",
    "KEY_EXPORT_ROW_NUMBERS",
    "KEY_FLOAT_DECIMALS",
    "KEY_FLOAT_FORMAT",
    "KEY_HIST_BINS",
    "KEY_IMAGE_COLORBAR",
    "KEY_IMAGE_COLORMAP",
    "KEY_IMAGE_CONTRAST",
    "KEY_INT_FORMAT",
    "KEY_PREFETCH",
    "KEY_SEARCH_ATTR_NAMES",
    "KEY_SEARCH_ATTR_VALUES",
    "KEY_SEPARATOR",
    "KEY_THEME",
    "NUMBER_FORMAT_KEYS",
    "PAGES",
    "PAGE_KEYS",
    "SETTING_KEYS",
    "SettingsApplier",
    "SettingsPage",
    "SettingsTargets",
]

# -- the settings keys the dialog shows (INI keys, contract 4.6 and earlier milestones) ----------
KEY_THEME: Final = "ui/theme"
KEY_BUDGET: Final = "memory/budget_bytes"
KEY_CACHE_DIR: Final = "cache/dir"
KEY_CACHE_CAP: Final = "plot/cache_cap_bytes"
KEY_FLOAT_FORMAT: Final = "grid/float_format"
KEY_FLOAT_DECIMALS: Final = "grid/float_decimals"
KEY_INT_FORMAT: Final = "grid/int_format"
KEY_SEPARATOR: Final = "grid/thousands_separator"
KEY_PREFETCH: Final = "grid/prefetch_screens"
KEY_DENSITY: Final = "plot/density_threshold"
KEY_HIST_BINS: Final = "plot/hist_bins"
KEY_IMAGE_COLORMAP: Final = "image/colormap"
KEY_IMAGE_CONTRAST: Final = "image/contrast"
KEY_IMAGE_COLORBAR: Final = "image/colorbar"
KEY_EXPORT_FORMAT: Final = "export/format"
KEY_EXPORT_ROW_NUMBERS: Final = "export/row_numbers"
KEY_EXPORT_HEADER: Final = "export/header"
KEY_EXPORT_DIR: Final = "export/dir"
KEY_SEARCH_ATTR_NAMES: Final = "search/attr_names"
KEY_SEARCH_ATTR_VALUES: Final = "search/attr_values"

#: The Data page's number keys (one ``cells.NumberFormat``).
NUMBER_FORMAT_KEYS: Final = (KEY_FLOAT_FORMAT, KEY_FLOAT_DECIMALS, KEY_INT_FORMAT, KEY_SEPARATOR)
#: The pages in the dialog's order (5.3).
PAGES: Final[tuple[SettingsPage, ...]] = get_args(SettingsPage)
#: The keys of each page, in its order (Restore Defaults applies them).
PAGE_KEYS: Final[Mapping[SettingsPage, tuple[str, ...]]] = {
    "general": (KEY_THEME,),
    "memory": (KEY_BUDGET,),
    "cache": (KEY_CACHE_DIR, KEY_CACHE_CAP),
    "data": (*NUMBER_FORMAT_KEYS, KEY_PREFETCH),
    "plot": (KEY_DENSITY, KEY_HIST_BINS),
    "image": (KEY_IMAGE_COLORMAP, KEY_IMAGE_CONTRAST, KEY_IMAGE_COLORBAR),
    "export": (KEY_EXPORT_FORMAT, KEY_EXPORT_ROW_NUMBERS, KEY_EXPORT_HEADER, KEY_EXPORT_DIR),
    "search": (KEY_SEARCH_ATTR_NAMES, KEY_SEARCH_ATTR_VALUES),
}
#: Every key :meth:`SettingsApplier.apply` accepts.
SETTING_KEYS: Final = tuple(key for page in PAGES for key in PAGE_KEYS[page])
#: Each key's default (what Restore Defaults applies).
DEFAULTS: Final[Mapping[str, object]] = {
    KEY_THEME: "system",
    KEY_BUDGET: DEFAULT_BUDGET_BYTES,
    KEY_CACHE_DIR: DEFAULT_CACHE_DIR,
    KEY_CACHE_CAP: DEFAULT_CACHE_CAP_BYTES,
    KEY_FLOAT_FORMAT: DEFAULT_FLOAT_FORMAT,
    KEY_FLOAT_DECIMALS: DEFAULT_FLOAT_DECIMALS,
    KEY_INT_FORMAT: DEFAULT_INT_FORMAT,
    KEY_SEPARATOR: DEFAULT_THOUSANDS_SEPARATOR,
    KEY_PREFETCH: DEFAULT_PREFETCH_SCREENS,
    KEY_DENSITY: DEFAULT_DENSITY_THRESHOLD,
    KEY_HIST_BINS: DEFAULT_HIST_BINS,
    KEY_IMAGE_COLORMAP: DEFAULT_IMAGE_COLORMAP,
    KEY_IMAGE_CONTRAST: DEFAULT_IMAGE_CONTRAST,
    KEY_IMAGE_COLORBAR: DEFAULT_IMAGE_COLORBAR,
    KEY_EXPORT_FORMAT: DEFAULT_EXPORT_FORMAT,
    KEY_EXPORT_ROW_NUMBERS: DEFAULT_EXPORT_ROW_NUMBERS,
    KEY_EXPORT_HEADER: DEFAULT_EXPORT_HEADER,
    KEY_EXPORT_DIR: "",
    KEY_SEARCH_ATTR_NAMES: DEFAULT_SEARCH_ATTR_NAMES,
    KEY_SEARCH_ATTR_VALUES: DEFAULT_SEARCH_ATTR_VALUES,
}

_PREFERENCES: Final[tuple[str, ...]] = get_args(Preference)
_FLOATS: Final[tuple[str, ...]] = get_args(FloatFormat)
_INTS: Final[tuple[str, ...]] = get_args(IntFormat)
_SEPARATOR_NAMES: Final[tuple[str, ...]] = get_args(ThousandsSeparator)
_COLORMAPS: Final[tuple[str, ...]] = get_args(ImageColormap)
_CONTRASTS: Final[tuple[str, ...]] = get_args(ImageContrast)
_EXPORT_FORMATS: Final[tuple[str, ...]] = get_args(ExportFileFormat)

#: Messages of values the dialog never offers (a programming error or a hand-made call).
_CHOICE_TEXT: Final = "Choose one of: {choices}."
_INTEGER_TEXT: Final = "Enter a whole number."
_DECIMALS_TEXT: Final = f"Enter a number of decimals between 0 and {FLOAT_DECIMALS_MAX}."
_BINS_TEXT: Final = "Enter a positive number of bins."
_BOOL_TEXT: Final = "Choose on or off."


class SettingsTargets(Protocol):
    """What the Settings dialog changes live (implemented by the main window, W3-A)."""

    def set_budget_total(self, nbytes: int | None) -> None: ...  # None: automatic
    def budget_snapshot(self) -> BudgetSnapshot: ...
    def memory_ceiling(self) -> int: ...
    def set_theme(self, pref: Preference) -> None: ...
    def set_number_format(self, fmt: NumberFormat) -> None: ...
    def set_prefetch_screens(self, n: int) -> None: ...
    def set_cache_cap(self, nbytes: int) -> None: ...
    def check_cache_dir(self, path: str) -> None: ...  # answer through cache_dir_checked
    def set_cache_dir(self, path: str | None) -> None: ...  # None: the default folder
    def clear_cache(self) -> None: ...
    def request_cache_size(self) -> None: ...
    def default_cache_dir(self) -> str: ...


def _whole(value: object) -> int | None:
    """``value`` as a Python int (NumPy integers included); None for bools, floats, text."""
    if isinstance(value, bool) or not isinstance(value, SupportsIndex):
        return None
    try:
        return operator.index(value)
    except TypeError:
        return None


class SettingsApplier(QObject):
    """Validates, stores and applies every value of the Settings dialog (module notes).

    ``changed(key)`` after every stored value (also for :meth:`notify`); ``cacheDirChecked``
    forwards the answer of a folder check this applier asked for; ``cacheInfo`` forwards every
    ``CacheInfo``. UI thread."""

    changed = Signal(str)  # settings key
    cacheDirChecked = Signal(object)  # noqa: N815  CacheDirCheck, forwarded
    cacheInfo = Signal(object)  # noqa: N815  CacheInfo, forwarded

    def __init__(
        self, settings: Settings, targets: SettingsTargets, parent: QObject | None = None
    ) -> None:
        super().__init__(parent)
        self._settings = settings
        self._targets = targets
        #: (stored text, checked path) of the folder check outstanding, and of one waiting
        self._checking: tuple[str, str] | None = None
        self._queued: tuple[str, str] | None = None

    @property
    def settings(self) -> Settings:
        return self._settings

    # -- pass-throughs the dialog reads ------------------------------------------------------------
    def budget_snapshot(self) -> BudgetSnapshot:
        return self._targets.budget_snapshot()

    def memory_ceiling(self) -> int:
        return int(self._targets.memory_ceiling())

    def default_cache_dir(self) -> str:
        return str(self._targets.default_cache_dir())

    def request_cache_size(self) -> None:
        """Ask for the cache folder's size (answered through ``cacheInfo``, op ``size``)."""
        self._targets.request_cache_size()

    def clear_cache(self) -> None:
        """Delete the cache files now (answered through ``cacheInfo``, op ``clear``)."""
        self._targets.clear_cache()

    def checking_cache_dir(self) -> bool:
        """A cache folder check this applier asked for is outstanding."""
        return self._checking is not None

    # -- values ------------------------------------------------------------------------------------
    def apply(self, key: str, value: object) -> str | None:
        """Validate ``value`` for settings ``key``, store it and apply it live; ``None`` on
        success (a cache folder: once checked, see :meth:`cache_dir_checked`), else the 5.3
        message and nothing changes. ``KeyError`` for a key the dialog does not show."""
        if key not in DEFAULTS:
            raise KeyError(f"no Settings field stores {key!r}")
        try:
            message = self._apply(key, value)
        except ValueError as exc:
            return str(exc)
        if message is None and key != KEY_CACHE_DIR:
            self.changed.emit(key)
        return message

    def _apply(self, key: str, value: object) -> str | None:
        s = self._settings
        t = self._targets
        if key == KEY_THEME:
            if value not in _PREFERENCES:
                return _CHOICE_TEXT.format(choices=", ".join(_PREFERENCES))
            pref: Preference = "system"
            if value == "light":
                pref = "light"
            elif value == "dark":
                pref = "dark"
            s.set_theme(pref)
            t.set_theme(pref)
        elif key == KEY_BUDGET:
            n = 0 if value is None or _whole(value) == 0 else None
            if n is None:  # a custom total; anything else raises 5.3's range text
                n = validate_budget(value, int(t.memory_ceiling()))  # type: ignore[arg-type]
            s.set_budget_bytes(n)
            t.set_budget_total(n or None)
        elif key == KEY_CACHE_CAP:
            n = validate_cache_cap(value)  # type: ignore[arg-type]  # validated
            s.set_cache_cap_bytes(n)
            t.set_cache_cap(n)
        elif key == KEY_CACHE_DIR:
            return self._apply_cache_dir(value)
        elif key in NUMBER_FORMAT_KEYS:
            fmt = self._number_format(key, value, s.number_format())
            s.set_number_format(fmt)
            t.set_number_format(fmt)
        elif key == KEY_PREFETCH:
            n = _whole(value)
            if n is None:
                return PREFETCH_TEXT
            n = validate_prefetch_screens(n)
            s.set_prefetch_screens(n)
            t.set_prefetch_screens(n)
        elif key == KEY_DENSITY:
            s.set_density_threshold(validate_density_threshold(value))  # type: ignore[arg-type]
        elif key == KEY_HIST_BINS:
            n = _whole(value)
            if n is None or n < 1:
                return _BINS_TEXT
            s.set_hist_bins(n)
        elif key == KEY_IMAGE_COLORMAP:
            if value not in _COLORMAPS:
                return _CHOICE_TEXT.format(choices=", ".join(_COLORMAPS))
            s.set_image_colormap(value)  # type: ignore[arg-type]  # one of the choices
        elif key == KEY_IMAGE_CONTRAST:
            if value not in _CONTRASTS:
                return _CHOICE_TEXT.format(choices=", ".join(_CONTRASTS))
            s.set_image_contrast(value)  # type: ignore[arg-type]  # one of the choices
        elif key == KEY_EXPORT_FORMAT:
            if value not in _EXPORT_FORMATS:
                return _CHOICE_TEXT.format(choices=", ".join(_EXPORT_FORMATS))
            s.set_export_format(value)  # type: ignore[arg-type]  # one of the choices
        elif key == KEY_EXPORT_DIR:
            if not isinstance(value, str):
                return ABSOLUTE_FOLDER_TEXT
            if value:
                problem = cache_dir_problem(value)
                if problem is not None:
                    return problem
            s.set_data_export_dir(value)
        else:  # the booleans
            if not isinstance(value, bool):
                return _BOOL_TEXT
            setter = {
                KEY_IMAGE_COLORBAR: s.set_image_colorbar,
                KEY_EXPORT_ROW_NUMBERS: s.set_export_row_numbers,
                KEY_EXPORT_HEADER: s.set_export_header,
                KEY_SEARCH_ATTR_NAMES: s.set_search_attr_names,
                KEY_SEARCH_ATTR_VALUES: s.set_search_attr_values,
            }[key]
            setter(value)
        return None

    @staticmethod
    def _number_format(key: str, value: object, current: NumberFormat) -> NumberFormat:
        if key == KEY_FLOAT_FORMAT:
            if value not in _FLOATS:
                raise ValueError(_CHOICE_TEXT.format(choices=", ".join(_FLOATS)))
            return dataclasses.replace(current, float_mode=value)  # type: ignore[arg-type]
        if key == KEY_FLOAT_DECIMALS:
            n = _whole(value)
            if n is None or not 0 <= n <= FLOAT_DECIMALS_MAX:
                raise ValueError(_DECIMALS_TEXT)
            return dataclasses.replace(current, float_decimals=n)
        if key == KEY_INT_FORMAT:
            if value not in _INTS:
                raise ValueError(_CHOICE_TEXT.format(choices=", ".join(_INTS)))
            return dataclasses.replace(current, int_mode=value)  # type: ignore[arg-type]
        if not isinstance(value, str) or value not in _SEPARATOR_NAMES:
            raise ValueError(_CHOICE_TEXT.format(choices=", ".join(_SEPARATOR_NAMES)))
        return dataclasses.replace(current, separator=SEPARATORS[value])

    # -- the cache folder --------------------------------------------------------------------------
    def _apply_cache_dir(self, value: object) -> str | None:
        if not isinstance(value, str):
            return ABSOLUTE_FOLDER_TEXT
        if value:
            problem = cache_dir_problem(value)
            if problem is not None:
                return problem
            path = value
        else:
            path = self.default_cache_dir()
        request = (value, path)
        if self._checking is not None:
            self._queued = request  # sent when the outstanding check answers
            return None
        self._checking = request
        self._targets.check_cache_dir(path)
        return None

    def cache_dir_checked(self, check: object) -> None:
        """The answer of a cache folder check (the window connects
        ``PlotService.cacheDirChecked`` here). An answer this applier did not ask for (none
        outstanding, ``CacheDirCheck.requested`` another folder's text, or the window's
        start-time check: ``create_parents`` false) is ignored; one that a newer choice
        superseded is dropped and the newer folder is checked."""
        if not isinstance(check, CacheDirCheck) or self._checking is None:
            return
        stored, path = self._checking
        if check.requested and check.requested != path:
            return  # another caller's answer (gate 2, review finding 4)
        if not check.create_parents:
            return  # the window's start-time check of the same text (gate 3, review finding 4)
        self._checking = None
        queued = self._queued
        if queued is not None:
            self._queued = None
            self._checking = queued
            self._targets.check_cache_dir(queued[1])
            return
        if check.ok:
            self._settings.set_cache_dir(stored)
            if not check.same:
                self._targets.set_cache_dir(check.path if stored else None)
            self.cacheDirChecked.emit(check)
            self.changed.emit(KEY_CACHE_DIR)
            return
        self.cacheDirChecked.emit(check)

    def cache_info_received(self, info: object) -> None:
        """A ``CacheInfo`` of the plot service (the window connects ``PlotService.cacheInfo``
        here): forwarded as ``cacheInfo``."""
        if isinstance(info, CacheInfo):
            self.cacheInfo.emit(info)

    # -- pages -------------------------------------------------------------------------------------
    def restore_defaults(self, page: SettingsPage) -> None:
        """Apply the defaults of every field of ``page`` (5.3's Restore Defaults); the Data
        page's number formats as one format."""
        keys = PAGE_KEYS[page]
        if page == "data":
            fmt = NumberFormat(
                float_mode=DEFAULT_FLOAT_FORMAT,
                float_decimals=DEFAULT_FLOAT_DECIMALS,
                int_mode=DEFAULT_INT_FORMAT,
                separator=SEPARATORS[DEFAULT_THOUSANDS_SEPARATOR],
            )
            self._settings.set_number_format(fmt)
            self._targets.set_number_format(fmt)
            for key in NUMBER_FORMAT_KEYS:
                self.changed.emit(key)
            keys = tuple(k for k in keys if k not in NUMBER_FORMAT_KEYS)
        for key in keys:
            self.apply(key, DEFAULTS[key])

    def notify(self, key: str) -> None:
        """A change of ``key`` made elsewhere (menus, image controls): ``changed(key)``."""
        self.changed.emit(key)
