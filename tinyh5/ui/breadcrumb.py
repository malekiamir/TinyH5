"""Breadcrumb path bar: file name, then each path component, with overflow, copy and edit mode.

Segments are flat, focusable tool buttons separated by ``chevron_right`` icons; each has the
accessible name "Go to {path}" and paints its own 2 px focus ring (auto-raise tool buttons draw
no panel, so the style's ring never shows). When the segments do not fit, the bar shows the
first segment (the file), an overflow button (``more`` icon; its menu lists the hidden
segments) and as many trailing segments as fit; the last one is elided when even it does not
fit. Work is O(visible): widths are measured from the end only until the bar is full, and
buttons come from a pool the size of what is shown, so a 1,024-level path costs the same as a
ten-level one [T12]. A copy button ("Copy path") sits at the right. Edit mode
(``begin_edit``, Ctrl/Cmd+L) swaps the segments for a line edit in the data font with the path
selected; Enter emits ``pathEntered`` and Escape restores the segments.

Names that are not valid UTF-8 (lone surrogates from ``surrogateescape``) are shown and copied
with backslash escapes (``describe.display_text``); Qt would silently drop them. An ``&`` in a
name is doubled for buttons and menu entries, which would otherwise take it as a mnemonic
marker. The signals carry the real path: Enter on the pre-filled edit field goes back to the
exact object even when its name is shown escaped. Tab walks the segments left to right (the
pooled buttons are chained into the bar's place in the window's focus chain). UI thread only.
"""

from __future__ import annotations

import itertools
import logging
from functools import partial
from typing import Final

import shiboken6
from PySide6.QtCore import QEvent, QPoint, QSize, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QFocusEvent,
    QFont,
    QFontMetrics,
    QGuiApplication,
    QKeyEvent,
    QPainter,
    QPaintEvent,
    QResizeEvent,
)
from PySide6.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QLineEdit,
    QMenu,
    QSizePolicy,
    QToolButton,
    QWidget,
)

from tinyh5.services.describe import display_text
from tinyh5.ui.inspector.overview import elide_middle
from tinyh5.ui.theme import log_override_error
from tinyh5.ui.theme.fonts import fallback_data_font
from tinyh5.ui.theme.icons import IconSet
from tinyh5.ui.theme.tokens import Space
from tinyh5.ui.widgets.states import IconLabel

__all__ = [
    "MAX_OVERFLOW_ITEMS",
    "MAX_SEGMENT_TEXT_PX",
    "MIN_SEGMENT_TEXT_PX",
    "BreadcrumbBar",
    "normalize_path",
]

log = logging.getLogger(__name__)

#: A segment's text is elided in the middle beyond this width (its tooltip has all of it).
MAX_SEGMENT_TEXT_PX: Final = 200
#: The last segment is elided down to this width before it is clipped.
MIN_SEGMENT_TEXT_PX: Final = 24
#: The overflow menu lists at most this many hidden segments (the shallowest and deepest
#: halves, with a note for the levels between; Go to Path reaches any of them).
MAX_OVERFLOW_ITEMS: Final = 100


def normalize_path(path: str) -> str:
    """``"/"`` + the non-empty components of ``path`` joined by ``"/"`` (``""`` gives ``"/"``)."""
    return "/" + "/".join(part for part in path.split("/") if part)


def _literal(text: str) -> str:
    """``text`` for a button or menu entry: ``&`` is shown, not taken as a mnemonic marker."""
    return text.replace("&", "&&")


def _paint_focus_ring(widget: QWidget, color: str) -> None:
    painter = QPainter(widget)
    try:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        pen = painter.pen()
        pen.setColor(QColor(color))
        pen.setWidthF(Space.FOCUS_WIDTH)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        half = Space.FOCUS_WIDTH / 2
        rect = widget.rect().toRectF().adjusted(half, half, -half, -half)
        painter.drawRoundedRect(rect, Space.RADIUS, Space.RADIUS)
    finally:
        painter.end()


class _CrumbButton(QToolButton):
    """Flat focusable tool button that paints the 2 px focus ring itself."""

    def __init__(self, icons: IconSet, parent: QWidget) -> None:
        super().__init__(parent)
        self._icons = icons
        #: segment index shown by this button (-1: not a segment)
        self.segment = -1
        self.setAutoRaise(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        self.setFixedHeight(Space.CONTROL)
        self.setIconSize(QSize(Space.ICON, Space.ICON))

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802
        try:
            super().paintEvent(event)
            if self.hasFocus():
                _paint_focus_ring(self, self._icons.tokens.focus_ring)
        except Exception:
            log_override_error(self, "paintEvent")


class _CrumbArea(QWidget):
    """Holds the segment buttons; positions them by hand on every resize."""

    def __init__(self, bar: BreadcrumbBar) -> None:
        super().__init__(bar)
        self._bar = bar
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setMinimumWidth(0)
        self.setFixedHeight(Space.CONTROL)

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(Space.S6 * 8, Space.CONTROL)

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        return QSize(0, Space.CONTROL)

    def resizeEvent(self, event: QResizeEvent) -> None:  # noqa: N802
        try:
            super().resizeEvent(event)
            self._bar._relayout()
        except Exception:
            log_override_error(self, "resizeEvent")


class _PathEdit(QLineEdit):
    """The edit-mode field: Escape cancels; losing focus to the user (Tab, click) cancels."""

    _CANCEL_REASONS: Final = (
        Qt.FocusReason.TabFocusReason,
        Qt.FocusReason.BacktabFocusReason,
        Qt.FocusReason.MouseFocusReason,
        Qt.FocusReason.ShortcutFocusReason,
    )

    def __init__(self, bar: BreadcrumbBar) -> None:
        super().__init__(bar)
        self._bar = bar

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802
        try:
            if event.key() == Qt.Key.Key_Escape:
                event.accept()
                self._bar._cancel_edit()
                return
        except Exception:
            log_override_error(self, "keyPressEvent")
        super().keyPressEvent(event)

    def focusOutEvent(self, event: QFocusEvent) -> None:  # noqa: N802
        super().focusOutEvent(event)
        try:
            if event.reason() in self._CANCEL_REASONS:
                self._bar._cancel_edit()
        except Exception:
            log_override_error(self, "focusOutEvent")


class BreadcrumbBar(QWidget):
    """The toolbar path bar. Thread: UI.

    ``segmentActivated((file_id, path))`` when a segment (or an overflow menu entry) is
    activated; ``pathEntered((file_id, path))`` when edit mode is confirmed with Enter."""

    segmentActivated = Signal(object)  # noqa: N815  (file_id, path)
    pathEntered = Signal(object)  # noqa: N815  (file_id, path) from edit mode

    def __init__(
        self,
        icons: IconSet,
        *,
        data_font: QFont | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._icons = icons
        self.setObjectName("breadcrumb")
        self.setAccessibleName("Path")
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._ready = False  # resize/font events before the children exist are ignored
        self._file_id: int | None = None
        self._edit_file: int | None = None
        self._display_name = ""
        self._path = "/"
        self._parts: list[str] = []
        self._ends: list[int] | None = None
        self._visible: list[int] = []
        self._hidden: tuple[int, int] | None = None
        self._editing = False
        self._focus_before_edit: QWidget | None = None
        self._edit_origin = "/"  # the path edit mode was filled with ...
        self._edit_prefill = "/"  # ... and the text it showed for it
        self._pad: int | None = None
        self._menu: QMenu | None = None

        self._area = _CrumbArea(self)
        self._edit = _PathEdit(self)
        self._edit.setFont(data_font if data_font is not None else fallback_data_font())
        self._edit.setAccessibleName("Go to path")
        self._edit.setAccessibleDescription("Type an object path and press Enter.")
        self._edit.setPlaceholderText("/path/to/object")
        self._edit.setFixedHeight(Space.CONTROL)
        self._edit.returnPressed.connect(self._commit_edit)
        self._edit.hide()
        self._copy = _CrumbButton(icons, self)
        self._copy.setIcon(icons.icon("copy"))
        self._copy.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        self._copy.setFixedWidth(Space.CONTROL)
        self._copy.setAccessibleName("Copy path")
        self._copy.setToolTip("Copy path")
        self._copy.setEnabled(False)
        self._copy.clicked.connect(self.copy_path)

        self._buttons: list[_CrumbButton] = []
        self._separators: list[IconLabel] = []
        self._overflow = _CrumbButton(icons, self._area)
        self._overflow.setIcon(icons.icon("more"))
        self._overflow.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        self._overflow.setFixedWidth(Space.CONTROL)
        self._overflow.setAccessibleName("Hidden path segments")
        self._overflow.setToolTip("Hidden path segments")
        self._overflow.clicked.connect(self._show_overflow_menu)
        self._overflow.hide()

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(Space.HALF)
        layout.addWidget(self._area, 1)
        layout.addWidget(self._edit, 1)
        layout.addWidget(self._copy, 0)
        self._ready = True

    # ------------------------------------------------------------------ API
    def set_location(self, file_id: int, display_name: str, path: str) -> None:
        """Show ``path`` of the file shown as ``display_name``. Also makes this file the
        target of edit mode. While editing, the field keeps the user's text."""
        normalized = normalize_path(path)
        self._file_id = file_id
        self._edit_file = file_id
        self._display_name = display_name
        self._path = normalized
        self._parts = normalized.split("/")[1:] if normalized != "/" else []
        self._ends = None
        self._copy.setEnabled(True)
        self.setAccessibleDescription(f"{display_text(display_name)} {display_text(normalized)}")
        self._relayout()

    def clear(self) -> None:
        """No selection: the segments are hidden and the copy button is disabled (edit mode
        still targets the last file, see :meth:`set_edit_file`)."""
        if self._editing:
            self._end_edit()
        self._file_id = None
        self._display_name = ""
        self._path = "/"
        self._parts = []
        self._ends = None
        self._copy.setEnabled(False)
        self.setAccessibleDescription("")
        self._relayout()

    def set_edit_file(self, file_id: int | None) -> None:
        """The file that edit mode navigates in while nothing is selected (``None``: edit mode
        does nothing then). :meth:`set_location` sets it too."""
        self._edit_file = file_id

    def begin_edit(self) -> None:
        """Ctrl/Cmd+L: replace the segments by a line edit holding the current path, selected.
        Does nothing when there is no file to navigate in."""
        if self._edit_file is None:
            return
        if not self._editing:
            focus = QApplication.focusWidget()
            self._focus_before_edit = focus if focus is not self._edit else None
        self._editing = True
        self._edit_origin = self._path if self._file_id is not None else "/"
        self._edit_prefill = display_text(self._edit_origin)
        self._edit.setText(self._edit_prefill)
        self._area.hide()
        self._edit.show()
        self._edit.setFocus(Qt.FocusReason.OtherFocusReason)
        self._edit.selectAll()

    def copy_path(self) -> None:
        """Copy the current path (escaped where it is not valid UTF-8) to the clipboard."""
        if self._file_id is None:
            return
        QGuiApplication.clipboard().setText(display_text(self._path))

    # accessors (wiring and tests)
    def location(self) -> tuple[int, str] | None:
        return None if self._file_id is None else (self._file_id, self._path)

    def is_editing(self) -> bool:
        return self._editing

    def line_edit(self) -> QLineEdit:
        return self._edit

    def copy_button(self) -> QToolButton:
        return self._copy

    def overflow_button(self) -> QToolButton | None:
        """The overflow button while segments are hidden, else ``None``."""
        return self._overflow if self._hidden is not None else None

    def overflow_menu(self) -> QMenu | None:
        """The overflow menu while it is open."""
        if self._menu is not None and not shiboken6.isValid(self._menu):
            self._menu = None
        return self._menu

    def segment_buttons(self) -> list[QToolButton]:
        """The segment buttons shown now, left to right (the overflow button excluded)."""
        return list(self._buttons[: len(self._visible)])

    def visible_segments(self) -> list[int]:
        """Indices of the segments shown (0 = the file; ``i`` = component ``i``)."""
        return list(self._visible)

    def hidden_segments(self) -> range:
        """Indices of the segments behind the overflow button."""
        return range(*self._hidden) if self._hidden is not None else range(0)

    def segment_count(self) -> int:
        """Segments of the current location (file + components; 0 when cleared)."""
        return 0 if self._file_id is None else len(self._parts) + 1

    def segment_path(self, index: int) -> str:
        """Object path of segment ``index`` (``"/"`` for the file segment)."""
        if index <= 0:
            return "/"
        ends = self._segment_ends()
        return self._path[: ends[index - 1]]

    def pooled_buttons(self) -> int:
        """Segment buttons created so far (the pool grows only to what has been shown)."""
        return len(self._buttons)

    # ------------------------------------------------------------------ Qt overrides
    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(Space.S6 * 8 + Space.CONTROL, Space.CONTROL)

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        return QSize(Space.S6 * 2 + Space.CONTROL, Space.CONTROL)

    def changeEvent(self, event: QEvent) -> None:  # noqa: N802
        try:
            if event.type() in (QEvent.Type.FontChange, QEvent.Type.StyleChange):
                self._pad = None
                self._relayout()
        except Exception:
            log_override_error(self, "changeEvent")
        super().changeEvent(event)

    # ------------------------------------------------------------------ segments
    def _segment_ends(self) -> list[int]:
        """End offset in ``self._path`` of each component (computed once per location)."""
        if self._ends is None:
            ends: list[int] = []
            offset = 0
            for part in self._parts:
                offset += 1 + len(part)
                ends.append(offset)
            self._ends = ends
        return self._ends

    def _segment_label(self, index: int) -> str:
        """The segment's text as drawn and measured: shortened in the middle to
        ``DISPLAY_TEXT_MAX`` characters (far more than ``MAX_SEGMENT_TEXT_PX`` shows), so
        ``horizontalAdvance``/``elidedText`` never run over a huge name (a 100,000-character
        link name cost 87 ms per location change, review)."""
        return elide_middle(self._full_label(index))

    def _full_label(self, index: int) -> str:
        """The segment's whole text (tooltips and accessible names)."""
        if index == 0:
            return display_text(self._display_name) or "file"
        return display_text(self._parts[index - 1])

    def _text_pad(self) -> int:
        """Width a tool button adds around its text (measured once per font/style)."""
        if self._pad is None:
            probe = QToolButton()
            try:
                probe.setFont(self.font())
                probe.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
                probe.setText("M")
                width = probe.sizeHint().width()
                self._pad = max(Space.S1, width - QFontMetrics(self.font()).horizontalAdvance("M"))
            finally:
                probe.deleteLater()
        return self._pad

    def _bold(self) -> QFont:
        font = QFont(self.font())
        font.setWeight(QFont.Weight.DemiBold)
        return font

    def _measure(
        self, index: int, last: int, limit_px: int = MAX_SEGMENT_TEXT_PX
    ) -> tuple[str, int]:
        """(elided text, button width) of segment ``index``."""
        font = self._bold() if index == last else self.font()
        fm = QFontMetrics(font)
        label = self._segment_label(index)
        text = label
        if fm.horizontalAdvance(label) > limit_px:
            text = fm.elidedText(label, Qt.TextElideMode.ElideMiddle, max(1, limit_px))
        return text, fm.horizontalAdvance(text) + self._text_pad()

    def _button(self, slot: int) -> _CrumbButton:
        while len(self._buttons) <= slot:
            button = _CrumbButton(self._icons, self._area)
            button.clicked.connect(partial(self._on_segment_clicked, button))
            button.hide()
            self._buttons.append(button)
        return self._buttons[slot]

    def _separator(self, slot: int) -> IconLabel:
        while len(self._separators) <= slot:
            sep = IconLabel(self._icons, "chevron_right", "icon", Space.ICON, self._area)
            sep.hide()
            self._separators.append(sep)
        return self._separators[slot]

    def _relayout(self) -> None:
        """Choose and place the visible segments for the current width (O(visible))."""
        if not getattr(self, "_ready", False):
            return
        shown_buttons = len(self._visible)
        self._visible = []
        self._hidden = None
        if self._file_id is None:
            for button in self._buttons[:shown_buttons]:
                button.hide()
            for sep in self._separators:
                sep.hide()
            self._overflow.hide()
            return
        avail = max(0, self._area.width())
        last = len(self._parts)  # index of the last segment
        sep_w = Space.ICON
        measured: dict[int, tuple[str, int]] = {}

        def measure(i: int) -> tuple[str, int]:
            if i not in measured:
                measured[i] = self._measure(i, last)
            return measured[i]

        first_w = measure(0)[1]
        tail: list[int] = []  # trailing segments, deepest first
        used = first_w
        fits_all = True
        for i in range(last, 0, -1):
            width = measure(i)[1]
            if used + sep_w + width > avail:
                fits_all = False
                break
            used += sep_w + width
            tail.append(i)
        if not fits_all:
            overflow_w = sep_w + self._overflow.width()
            budget = avail - first_w - overflow_w
            tail = []
            used = 0
            for i in range(last, 0, -1):
                width = measure(i)[1]
                if tail and used + sep_w + width > budget:
                    break
                tail.append(i)
                used += sep_w + width
            if tail[-1] == 1:  # nothing left to hide: no overflow, more room for the last one
                budget += overflow_w
            else:
                self._hidden = (1, tail[-1])
            if used > budget:  # only the last segment is shown and it does not fit: elide it
                index = tail[0]
                room = budget - sep_w - self._text_pad()
                measured[index] = self._measure(index, last, max(MIN_SEGMENT_TEXT_PX, room))
        visible = [0, *reversed(tail)]
        self._visible = visible
        self._place(visible, measured, last, shown_buttons)

    def _place(
        self,
        visible: list[int],
        measured: dict[int, tuple[str, int]],
        last: int,
        previously_shown: int,
    ) -> None:
        height = self._area.height()
        top = max(0, (height - Space.CONTROL) // 2)
        sep_top = max(0, (height - Space.ICON) // 2)
        regular, bold = self.font(), self._bold()
        x = 0
        sep_slot = 0

        def separator() -> None:
            nonlocal x, sep_slot
            sep = self._separator(sep_slot)
            sep.move(x, sep_top)
            sep.show()
            sep_slot += 1
            x += Space.ICON

        for slot, index in enumerate(visible):
            if slot == 1 and self._hidden is not None:
                separator()
                self._overflow.move(x, top)
                self._overflow.show()
                x += self._overflow.width()
            if slot:
                separator()
            text, width = measured[index]
            button = self._button(slot)
            button.segment = index
            button.setFont(bold if index == last else regular)
            button.setText(_literal(text))  # measured unescaped: what is drawn
            seg_path = display_text(self.segment_path(index))
            name = self._full_label(index)
            if index == 0:
                button.setAccessibleName(f"Go to / in {name}")
                button.setToolTip(f"{name}\n/")
            else:
                button.setAccessibleName(f"Go to {seg_path}")
                button.setToolTip(seg_path)
            button.setFixedWidth(width)
            button.move(x, top)
            button.show()
            x += width
        if self._hidden is None:
            self._overflow.hide()
        for button in self._buttons[len(visible) : max(previously_shown, len(visible))]:
            button.hide()
        for sep in self._separators[sep_slot:]:
            sep.hide()
        self._chain_focus(len(visible))

    def _chain_focus(self, shown: int) -> None:
        """Tab order in visual order: file segment, overflow button, segments, Copy path.
        Buttons made after the bar joined a window start at the end of that window's focus
        chain (after every other pane); chained behind the edit field, the bar's widgets stay
        one block where the bar is."""
        order: list[QWidget] = [self._edit]
        buttons = self._buttons[:shown]
        if buttons:
            order.append(buttons[0])
            if self._hidden is not None:
                order.append(self._overflow)
            order.extend(buttons[1:])
        order.append(self._copy)
        for first, second in itertools.pairwise(order):
            if first.nextInFocusChain() is not second:
                QWidget.setTabOrder(first, second)

    def _on_segment_clicked(self, button: _CrumbButton) -> None:
        try:
            if self._file_id is not None and button.segment >= 0:
                self.segmentActivated.emit((self._file_id, self.segment_path(button.segment)))
        except Exception:
            log.exception("activating a breadcrumb segment failed")

    def _emit_location(self, file_id: int, path: str) -> None:
        try:
            self.segmentActivated.emit((file_id, path))
        except Exception:
            log.exception("activating a hidden breadcrumb segment failed")

    def _show_overflow_menu(self) -> None:
        """Pop up the hidden segments (``popup()``, never a nested ``exec()`` loop)."""
        try:
            if self._hidden is None or self._file_id is None:
                return
            file_id = self._file_id
            old = self.overflow_menu()
            if old is not None:
                old.close()
            lo, hi = self._hidden
            indices = list(range(lo, hi))
            note: int | None = None
            if len(indices) > MAX_OVERFLOW_ITEMS:
                half = MAX_OVERFLOW_ITEMS // 2
                note = len(indices) - 2 * half
                head, tail = indices[:half], indices[-half:]
            else:
                head, tail = indices, []
            menu = QMenu(self)
            menu.setObjectName("breadcrumbOverflow")
            menu.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
            menu.setToolTipsVisible(True)

            def add(index: int) -> None:
                # the target is fixed now: the location may change while the menu is open
                path = self.segment_path(index)
                action = menu.addAction(_literal(self._segment_label(index)))
                action.setToolTip(display_text(path))
                action.triggered.connect(partial(self._emit_location, file_id, path))

            for index in head:
                add(index)
            if note is not None:
                skipped = menu.addAction(f"… {note:,} more levels (use Go to Path)")
                skipped.setEnabled(False)
                for index in tail:
                    add(index)
            self._menu = menu
            anchor = self._overflow
            menu.popup(anchor.mapToGlobal(QPoint(0, anchor.height())))
        except Exception:
            log.exception("opening the breadcrumb overflow menu failed")

    # ------------------------------------------------------------------ edit mode
    def _commit_edit(self) -> None:
        try:
            if not self._editing:
                return
            file_id = self._edit_file
            path = self._entered_path(self._edit.text())
            self._end_edit()
            if file_id is not None:
                self.pathEntered.emit((file_id, path))
        except Exception:
            log.exception("confirming the path edit failed")

    def _entered_path(self, text: str) -> str:
        """The object path the edit field's ``text`` names. The pre-filled text unchanged is
        the path it was filled with, exactly (its names may be shown escaped or end in
        spaces). Otherwise line breaks and the spaces around the whole text are dropped, and
        leading components that still read as the pre-filled path's names are those names;
        the rest is taken as typed."""
        raw = text.replace("\r", "").replace("\n", "")
        if raw == self._edit_prefill:
            return self._edit_origin
        raw = raw.strip()
        if not raw.startswith("/"):
            return raw or "/"
        typed = raw[1:].split("/")
        origin = self._edit_origin  # normalized: self._path or "/"
        real = origin.split("/")[1:] if origin != "/" else []
        kept: list[str] = []
        for part, name in zip(typed, real, strict=False):
            if part != display_text(name):
                break
            kept.append(name)
        return "/" + "/".join([*kept, *typed[len(kept) :]])

    def _cancel_edit(self) -> None:
        if self._editing:
            self._end_edit()

    def _end_edit(self) -> None:
        self._editing = False
        had_focus = self._edit.hasFocus()
        self._edit.hide()
        self._area.show()
        self._relayout()
        previous = self._focus_before_edit
        self._focus_before_edit = None
        if (
            had_focus
            and previous is not None
            and shiboken6.isValid(previous)
            and previous.isVisible()
        ):
            previous.setFocus(Qt.FocusReason.OtherFocusReason)
