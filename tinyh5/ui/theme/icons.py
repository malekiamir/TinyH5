"""Tinted SVG icons rendered at the target device pixel ratio, cached per (name, colour, size, dpr).

Icons are monochrome ``currentColor`` SVGs in ``tinyh5/resources/icons`` (read through
``importlib.resources``, so they load from a wheel or a frozen app too). QtSvg resolves
``currentColor`` from a ``color`` attribute on an ancestor (qsvghandler.cpp:796), so tinting
is one attribute on the root. ``ThemedIconEngine`` looks the colour up at paint time, so a
theme switch needs only a repaint. Measured (fact H10): cache miss 23-33 us, hit 0.62 us,
418 entries 1.07 MB.

Everything here runs on the UI thread.
"""

from __future__ import annotations

from importlib.resources import files
from importlib.resources.abc import Traversable
from typing import Final

from PySide6.QtCore import QByteArray, QRect, QRectF, QSize, Qt
from PySide6.QtGui import QIcon, QIconEngine, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer

from . import log_override_error
from .tokens import LIGHT, TOKEN_NAMES, Palette

ICON_DIR: Final[Traversable] = files("tinyh5.resources") / "icons"


class IconSet:
    """The icon sources plus a pixmap cache. ``tokens`` is kept current by ``ThemeManager``."""

    def __init__(self, directory: Traversable = ICON_DIR) -> None:
        entries = sorted(
            (p for p in directory.iterdir() if p.is_file() and p.name.endswith(".svg")),
            key=lambda p: p.name,
        )
        self._src: dict[str, str] = {
            p.name.removesuffix(".svg"): p.read_text(encoding="utf-8") for p in entries
        }
        self._cache: dict[tuple[str, str, int, int, int], QPixmap] = {}
        self.tokens: Palette = LIGHT
        self.misses = 0

    def names(self) -> list[str]:
        return list(self._src)

    def has(self, name: str) -> bool:
        return name in self._src

    def tinted_svg(self, name: str, color: str) -> bytes:
        """The SVG source of ``name`` with ``color`` as its ``currentColor``; KeyError if absent."""
        return self._src[name].replace("<svg ", f'<svg color="{color}" ', 1).encode()

    def pixmap(self, name: str, color: str, size: QSize, dpr: float) -> QPixmap:
        """``name`` tinted ``color``, rendered natively at ``size`` x ``dpr`` (cached).

        A non-positive ``dpr`` counts as 1; an empty size gives a null pixmap.
        """
        if not dpr > 0:
            dpr = 1.0
        key = (name, color, size.width(), size.height(), round(dpr * 100))
        pm = self._cache.get(key)
        if pm is None:
            self.misses += 1
            w, h = max(0, round(size.width() * dpr)), max(0, round(size.height() * dpr))
            pm = QPixmap(w, h)
            if w and h:
                pm.fill(Qt.GlobalColor.transparent)
                p = QPainter(pm)
                try:
                    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
                    renderer = QSvgRenderer(QByteArray(self.tinted_svg(name, color)))
                    renderer.render(p, QRectF(0, 0, w, h))
                finally:
                    p.end()
            pm.setDevicePixelRatio(dpr)
            self._cache[key] = pm
        return pm

    def clear(self) -> None:
        self._cache.clear()

    def cache_bytes(self) -> int:
        return sum(pm.width() * pm.height() * 4 for pm in self._cache.values())

    def icon(self, name: str, role: str = "icon") -> QIcon:
        """A QIcon tinted with token ``role`` at paint time; KeyError/ValueError if unknown."""
        if name not in self._src:
            raise KeyError(f"unknown icon {name!r}")
        if role not in TOKEN_NAMES:
            raise ValueError(f"unknown colour token {role!r}")
        return QIcon(ThemedIconEngine(self, name, role))


class ThemedIconEngine(QIconEngine):
    """Normal/Active: ``role`` token; Disabled: ``disabled_text``; Selected: ``selection_text``."""

    def __init__(self, icons: IconSet, name: str, role: str) -> None:
        super().__init__()
        self._icons, self._name, self._role = icons, name, role

    def _color(self, mode: QIcon.Mode) -> str:
        t = self._icons.tokens
        if mode == QIcon.Mode.Disabled:
            return t.disabled_text
        if mode == QIcon.Mode.Selected:
            return t.selection_text
        color: str = getattr(t, self._role)
        return color

    # Qt calls these positionally; the icon has one state, so _state is unused.
    def paint(self, painter: QPainter, rect: QRect, mode: QIcon.Mode, _state: QIcon.State) -> None:
        try:
            dpr = painter.device().devicePixelRatioF()  # an active painter has a device
            painter.drawPixmap(
                rect, self._icons.pixmap(self._name, self._color(mode), rect.size(), dpr)
            )
        except Exception:
            log_override_error(self, "paint")

    def pixmap(self, size: QSize, mode: QIcon.Mode, _state: QIcon.State) -> QPixmap:
        try:
            return self._icons.pixmap(self._name, self._color(mode), size, 1.0)
        except Exception:
            log_override_error(self, "pixmap")
            return QPixmap()

    def scaledPixmap(  # noqa: N802
        self, size: QSize, mode: QIcon.Mode, _state: QIcon.State, scale: float
    ) -> QPixmap:
        try:
            return self._icons.pixmap(self._name, self._color(mode), size, scale)
        except Exception:
            log_override_error(self, "scaledPixmap")
            return QPixmap()

    def actualSize(self, size: QSize, _mode: QIcon.Mode, _state: QIcon.State) -> QSize:  # noqa: N802
        return size

    def clone(self) -> QIconEngine:
        return ThemedIconEngine(self._icons, self._name, self._role)

    def key(self) -> str:
        return "tinyh5-themed"
