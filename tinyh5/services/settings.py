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
``recent/files``, ``ui/theme``, ``tree/column_widths``.
"""

from __future__ import annotations

import logging
import re
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Final, Literal, get_args

from PySide6.QtCore import QByteArray, QSettings

from tinyh5.services.recent import MAX_RECENT

__all__ = ["DEFAULT_LAST_WIDTHS", "SETTINGS_VERSION", "Preference", "Settings"]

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

_K_GEOMETRY: Final = "window/geometry"
_K_STATE: Final = "window/state"
_K_STATE_VERSION: Final = "window/state_version"
_K_LAST_WIDTHS: Final = "splitter/last_widths"
_K_RECENT: Final = "recent/files"
_K_THEME: Final = "ui/theme"
_K_COLUMNS: Final = "tree/column_widths"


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

    def sync(self) -> None:
        """Write pending changes to disk now (also done by Qt on its own schedule)."""
        self._qs.sync()
        if self._qs.status() == QSettings.Status.AccessError:
            log.warning("settings could not be written to %s", self._path)
