"""Follow the OS light/dark scheme, with a manual override that also re-themes native chrome.

UI thread only. ``ThemeManager`` owns the application style (Fusion + ``TinyStyle``), the
application palette (every role in every group set from the tokens, so an OS flip cannot leave
it half light, half dark [H3]), the tooltip palette [H12], the tint of every ``IconSet`` icon
and the widget-level style sheets registered with ``register_qss``.
"""

from __future__ import annotations

import logging
import weakref
from collections.abc import Callable
from dataclasses import asdict
from string import Template
from typing import Final, Literal, get_args

import shiboken6
from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QApplication, QToolTip, QWidget

from .icons import IconSet
from .qpalette import build_qpalette
from .style import TinyStyle
from .tokens import PALETTES, Palette, ThemeName

log = logging.getLogger(__name__)

Preference = Literal["system", "light", "dark"]
PREFERENCES: Final[tuple[Preference, ...]] = get_args(Preference)
#: ``cycle_preference`` order: System -> Light -> Dark -> System.
_NEXT: Final[dict[Preference, Preference]] = {"system": "light", "light": "dark", "dark": "system"}


class ThemeManager(QObject):
    """Applies the effective theme; ``changed`` carries the new ``Palette`` (UI thread)."""

    changed = Signal(object)  # Palette

    def __init__(
        self,
        app: QApplication,
        icons: IconSet,
        preference: Preference = "system",
        preference_changed: Callable[[Preference], None] | None = None,
    ) -> None:
        super().__init__()
        self._app, self.icons = app, icons
        self._preference_changed = preference_changed
        if preference not in PREFERENCES:
            log.warning("unknown theme preference %r; using 'system'", preference)
            preference = "system"
        self._pref: Preference = preference
        # Widget-level style sheets only: an application style sheet wraps every widget in
        # QStyleSheetStyle (+0.6 ms per tree frame, +2.0 ms per table frame, measured [H6]).
        self._qss: list[tuple[weakref.ref[QWidget], str]] = []
        self.style = TinyStyle()
        app.setStyle(self.style)
        self.current: ThemeName | None = None
        hints = QGuiApplication.styleHints()
        # The OS scheme as last reported. Offscreen, minimal and generic X11 report Unknown and
        # never emit colorSchemeChanged (measured [H2]), so tests call on_os_scheme() directly.
        self._os_scheme: Qt.ColorScheme = hints.colorScheme()
        hints.colorSchemeChanged.connect(self.on_os_scheme)
        self._set(preference, notify=False)

    # -- preference -----------------------------------------------------------------------------
    def on_os_scheme(self, scheme: Qt.ColorScheme) -> None:
        """Slot for QStyleHints.colorSchemeChanged (emitted before Qt swaps its palette)."""
        try:
            self._os_scheme = scheme
            self._apply()
        except Exception:
            log.exception("applying the OS colour scheme %r failed", scheme)

    def effective(self) -> ThemeName:
        if self._pref != "system":
            return self._pref
        if self._os_scheme == Qt.ColorScheme.Dark:
            return "dark"
        # Light, or Unknown: offscreen/minimal platforms, generic X11 without a portal or GTK,
        # and Windows high contrast (qwindowstheme.cpp:588-600).
        return "light"

    def preference(self) -> Preference:
        return self._pref

    def set_preference(self, pref: Preference) -> None:
        """Apply ``pref``; calls ``preference_changed`` when it differs from the current one."""
        if pref not in PREFERENCES:
            raise ValueError(f"theme preference must be one of {PREFERENCES}, not {pref!r}")
        self._set(pref, notify=True)

    def cycle_preference(self) -> Preference:
        """System -> Light -> Dark -> System; returns the new preference."""
        nxt = _NEXT[self._pref]
        self.set_preference(nxt)
        return nxt

    def _set(self, pref: Preference, *, notify: bool) -> None:
        old, self._pref = self._pref, pref
        hints = QGuiApplication.styleHints()
        if pref == "system":
            hints.unsetColorScheme()
            self._os_scheme = hints.colorScheme()  # the system's value once the override is gone
        else:  # macOS: NSApp.appearance; Windows: dark frames; GTK3: requested scheme
            hints.setColorScheme(Qt.ColorScheme.Dark if pref == "dark" else Qt.ColorScheme.Light)
        self._apply(force=True)
        if notify and pref != old and self._preference_changed is not None:
            try:
                self._preference_changed(pref)
            except Exception:
                log.exception("saving the theme preference %r failed", pref)

    # -- applying -------------------------------------------------------------------------------
    @property
    def tokens(self) -> Palette:
        """The palette in effect."""
        return PALETTES[self.current or self.effective()]

    def _apply(self, force: bool = False) -> None:
        name = self.effective()
        if name == self.current and not force:
            return
        tokens: Palette = PALETTES[name]
        self.current = name
        self.style.tokens = tokens
        self.icons.tokens = tokens
        palette = build_qpalette(tokens)
        self._app.setPalette(palette)
        # QToolTip keeps the palette it was first given (QToolTip::palette() is a static copy);
        # painted tooltips followed the theme anyway [H12], set it so both agree.
        QToolTip.setPalette(palette)
        values = asdict(tokens)
        alive: list[tuple[weakref.ref[QWidget], str]] = []
        for ref, template in self._qss:
            widget = ref()
            if widget is None or not shiboken6.isValid(widget):
                continue
            widget.setStyleSheet(Template(template).substitute(values))
            alive.append((ref, template))
        self._qss = alive
        self.changed.emit(tokens)

    def register_qss(self, widget: QWidget, template: str) -> None:
        """Apply a ``$token`` style-sheet template to one widget now and on every theme change.

        The widget is held weakly: a deleted widget is dropped at the next theme change.
        ``KeyError`` (at once) for a ``$name`` that is not a token.
        """
        text = Template(template).substitute(asdict(self.tokens))
        self._qss.append((weakref.ref(widget), template))
        widget.setStyleSheet(text)
