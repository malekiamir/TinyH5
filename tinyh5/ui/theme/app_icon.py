"""The application icon (window title bars, the taskbar, the Dock while TinyH5 runs).

``scripts/make_app_icon.py`` renders ``tinyh5/resources/app/tinyh5-<n>.png`` from
``packaging/icons/tinyh5.svg`` (M6 contract 4.5.4). They are read through
``importlib.resources``, so they load from a wheel or a frozen app too, and Qt picks the
nearest size for each device pixel ratio. The icon is the same in the light and dark themes:
its white motif sits on its own blue tile. A size that is missing or not a readable PNG is
logged as a warning and left out, so a damaged install shows Qt's default icon instead of
failing to start.

UI thread only (``QPixmap``).
"""

from __future__ import annotations

import logging
from importlib.resources import files
from importlib.resources.abc import Traversable
from typing import Any, Final

from PySide6.QtGui import QIcon, QPixmap

_log = logging.getLogger("tinyh5.ui")

#: The committed PNG sizes, in pixels (square).
APP_ICON_SIZES: Final = (16, 24, 32, 48, 64, 128, 256, 512)
#: Qt's image format name: PySide6's stub says bytes, but the binding accepts only a str.
_PNG_FORMAT: Final[Any] = "PNG"
#: Where the PNGs live (looked up at each call, so a test may point it elsewhere).
APP_ICON_DIR: Final[Traversable] = files("tinyh5.resources") / "app"


def app_icon_file_name(size: int) -> str:
    """The file name of the PNG of ``size`` px, ``tinyh5-<size>.png``."""
    return f"tinyh5-{size}.png"


def app_icon() -> QIcon:
    """A ``QIcon`` holding every readable size of :data:`APP_ICON_SIZES`. UI thread."""
    icon = QIcon()
    directory = APP_ICON_DIR
    for size in APP_ICON_SIZES:
        name = app_icon_file_name(size)
        try:
            data = (directory / name).read_bytes()
        except OSError as exc:
            _log.warning("the application icon %s could not be read: %s", name, exc)
            continue
        pixmap = QPixmap()
        if not pixmap.loadFromData(data, _PNG_FORMAT):
            _log.warning("the application icon %s is not a readable PNG", name)
            continue
        icon.addPixmap(pixmap)
    return icon
