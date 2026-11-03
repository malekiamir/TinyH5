"""Tab order for widgets made after their window was built (UI thread).

Qt appends a widget created inside a shown window to the end of the window's focus chain, so
panes that rebuild their content per selection (summary cards, Inspector overview rows) would
be reached after the status bar. :func:`tab_stops` lists such widgets in their order on screen
and :func:`chain_after` moves them behind the widget they follow on screen.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Final

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QWidget

__all__ = ["chain_after", "tab_stops"]

_TAB: Final = Qt.FocusPolicy.TabFocus.value


def tab_stops(containers: Sequence[QWidget]) -> list[QWidget]:
    """The widgets inside ``containers`` (not the containers themselves) that take Tab focus:
    each container's descendants in creation order (depth first), which is their order on
    screen for widgets built top to bottom, containers in the order given. Only the
    containers' own descendants are visited, not the window's whole focus chain (measured on
    the main window: 0.25 ms per call walking its 366 widgets, 0.035 ms this way)."""
    out: list[QWidget] = []
    for container in containers:
        out.extend(w for w in container.findChildren(QWidget) if w.focusPolicy().value & _TAB)
    return out


def chain_after(prev: QWidget, widgets: Iterable[QWidget], then: QWidget | None = None) -> QWidget:
    """Make Tab go from ``prev`` through ``widgets`` in order (and on to ``then``); returns
    the last widget of the chain."""
    for w in widgets:
        QWidget.setTabOrder(prev, w)
        prev = w
    if then is not None:
        QWidget.setTabOrder(prev, then)
    return prev
