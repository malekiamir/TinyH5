"""The command palette overlay and its shortcut filter (Milestone 5b contract 4.4.2, 3.4, 5.2, 6.4,
rule 69). UI thread only.

:class:`CommandPalette` is a raised ``QFrame`` child of the main window, not a ``Qt.Popup``
top-level: it needs no input grab (Wayland's ``xdg_popup`` serial) and an input method's
candidate window cannot close it. ⌘K / Ctrl+K (or the toolbar's palette button) calls
:meth:`CommandPalette.open_palette`, which remembers the focus widget, places the overlay
(:data:`PALETTE_WIDTH` px or 60 % of the window when smaller, 8 px under the toolbar, centred)
and focuses its query field. It closes on Escape (the remembered focus comes back), on ⌘K, on
a mouse press elsewhere in the window and when the focus moves to a widget outside it; Tab
and Shift+Tab cycle between its field and its list.

Every text change parses a :class:`~tinyh5.services.palette_types.PaletteQuery` and starts a
:class:`~tinyh5.ui.palette.sources.PaletteScan` at once (the previous one is abandoned). The
work runs in turns of at most :data:`~tinyh5.services.fuzzy.PALETTE_TURN_MS` from a parented
0 ms ``QTimer``: the scan while one runs, else the mask build of the tree's loaded names (from
the first open on; kept across opens). The list shows the best results after the first turn
and at most every :data:`PALETTE_UPDATE_MS` after that, and once when the scan ends; the footer
says "Searching {n:,} loaded names…" until then. :meth:`CommandPalette.turn_trace` keeps the
last :data:`TURN_TRACE` turn durations (the responsiveness tests read them).

Return (or a click) on a command closes the palette, gives the focus back and triggers the
action on the next turn; on an object it closes and emits ``navigateRequested((file_id,
path))`` (the window navigates and focuses the tree). The last :data:`PALETTE_RECENT` picks
are listed first for an empty query (session only).

:class:`PaletteShortcutFilter`, installed on the application by the window, ignores (and
swallows) the ``ShortcutOverride`` of the palette's key sequence in a ``QLineEdit`` or a
``QAbstractSpinBox``: Qt's X11 bindings give Ctrl+K to ``DeleteEndOfLine``, which would keep
the window's shortcut from firing in text fields on Linux.

Colours come from the theme's tokens (``IconSet.tokens``, kept current by the theme manager)
at paint time, so a theme switch needs only a repaint.
"""

from __future__ import annotations

import contextlib
import logging
import time
from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Final

import shiboken6
from PySide6.QtCore import (
    QAbstractListModel,
    QEvent,
    QKeyCombination,
    QModelIndex,
    QObject,
    QPersistentModelIndex,
    QPointF,
    QRect,
    QRectF,
    QSize,
    Qt,
    QTimer,
    Signal,
)
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontMetrics,
    QKeyEvent,
    QKeySequence,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPaintEvent,
    QPalette,
    QPen,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QAbstractSpinBox,
    QApplication,
    QFrame,
    QLabel,
    QLineEdit,
    QListView,
    QMainWindow,
    QStackedWidget,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from tinyh5.services.describe import display_text
from tinyh5.services.fuzzy import PALETTE_MAX_RESULTS, path_tail
from tinyh5.services.palette_types import CommandEntry, ObjectEntry, PaletteQuery
from tinyh5.services.types import Kind
from tinyh5.ui.errors import guarded
from tinyh5.ui.palette.sources import (
    CommandSource,
    ObjectHit,
    ObjectSource,
    PaletteScan,
    highlight_spans,
    key_at,
    match_positions,
    shortcut_text,
)
from tinyh5.ui.theme import log_override_error
from tinyh5.ui.theme.icons import IconSet
from tinyh5.ui.theme.tokens import Palette, Space, Type
from tinyh5.ui.widgets.states import EmptyState, scaled_font

__all__ = [
    "BEST_OF_TEXT",
    "HINT_TEXT",
    "MATCHES_TEXT",
    "NO_FILES_TEXT",
    "NO_MATCH_MESSAGE",
    "NO_MATCH_TITLE",
    "PALETTE_RECENT",
    "PALETTE_UPDATE_MS",
    "PALETTE_VISIBLE_ROWS",
    "PALETTE_WIDTH",
    "PLACEHOLDER_TEXT",
    "SEARCHING_TEXT",
    "TURN_TRACE",
    "CommandPalette",
    "PaletteShortcutFilter",
    "query_display",
]

log = logging.getLogger(__name__)

#: The overlay's width (px), or 60 % of the window when that is smaller (3.4 #1).
PALETTE_WIDTH: Final = 640
#: Rows the results list shows without scrolling (5.2).
PALETTE_VISIBLE_ROWS: Final = 12
#: Least time between two list refreshes while a scan runs (3.4 #4).
PALETTE_UPDATE_MS: Final = 50
#: Recent picks kept for the session (3.4 #5).
PALETTE_RECENT: Final = 8
#: Turn durations :meth:`CommandPalette.turn_trace` keeps.
TURN_TRACE: Final = 4_096
#: The overlay's share of the window's width when :data:`PALETTE_WIDTH` does not fit.
_WIDTH_FRACTION: Final = 0.6
#: Gap between the toolbar and the overlay (px).
_TOP_GAP: Final = Space.S1
_ROW_HEIGHT: Final = Space.ROW
#: Longest query text a message quotes (5's ``{q}``: 60 characters, then "…").
_QUOTE_CHARS: Final = 60

# -- the strings of contract 5.2 (rule 39) ---------------------------------------------------------
PLACEHOLDER_TEXT: Final = "Type a command or an object name"
HINT_TEXT: Final = "> commands only · / objects by path"
SEARCHING_TEXT: Final = "Searching {n:,} loaded names…"
MATCHES_TEXT: Final = "{k:,} matches"
BEST_OF_TEXT: Final = "Showing the best {top} of {k:,} matches"
NO_FILES_TEXT: Final = "No files are open."
NO_MATCH_TITLE: Final = "No commands or loaded names match “{q}”"
NO_MATCH_MESSAGE: Final = (
    "Only loaded groups are searched. Search Whole File ({shortcut}) looks everywhere."
)

_KIND_ICONS: Final[dict[int, str]] = {
    int(Kind.UNKNOWN): "warning",
    int(Kind.GROUP): "group",
    int(Kind.DATASET): "dataset",
    int(Kind.DATATYPE): "datatype",
    int(Kind.SOFT): "soft_link",
    int(Kind.EXTERNAL): "external_link",
    int(Kind.BROKEN): "broken_link",
    int(Kind.USER_LINK): "soft_link",
    int(Kind.CYCLE): "cycle",
}
_MODIFIERS: Final = (
    Qt.KeyboardModifier.ShiftModifier
    | Qt.KeyboardModifier.ControlModifier
    | Qt.KeyboardModifier.AltModifier
    | Qt.KeyboardModifier.MetaModifier
)


def query_display(text: str) -> str:
    """A query as messages quote it: ``display_text``, at most 60 characters then "…"."""
    shown = display_text(text.strip())
    return shown if len(shown) <= _QUOTE_CHARS else shown[:_QUOTE_CHARS] + "…"


def _matches_text(k: int) -> str:
    return "1 match" if k == 1 else MATCHES_TEXT.format(k=k)


def _combo(event: QKeyEvent) -> QKeyCombination:
    return QKeyCombination(event.modifiers() & _MODIFIERS, Qt.Key(event.key()))


def _first_combo(sequence: QKeySequence) -> QKeyCombination | None:
    if sequence.count() != 1:
        return None
    combo = key_at(sequence, 0)
    return QKeyCombination(combo.keyboardModifiers() & _MODIFIERS, combo.key())


# -- the shortcut filter ---------------------------------------------------------------------------
class PaletteShortcutFilter(QObject):
    """Lets the palette's sequence reach the window's shortcut from text fields (3.4 #1, 6.4):
    a ``ShortcutOverride`` matching ``sequence`` sent to a ``QLineEdit`` or a
    ``QAbstractSpinBox`` is left unaccepted and not delivered. The window lets it follow the
    focus while it lives (:meth:`follow_focus`): keys go to the focused widget, and a filter on
    the application would see every event of every object. UI thread."""

    def __init__(self, sequence: QKeySequence, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._combo = _first_combo(sequence)
        self._app: QApplication | None = None
        self._field: QWidget | None = None  #: the focused text field, which it filters

    def follow_focus(self, app: QApplication) -> None:
        """Filter the focused text field of ``app``, now and whenever the focus moves."""
        if self._app is None:
            self._app = app
            app.focusChanged.connect(self._on_focus_changed)
            self._on_focus_changed(None, app.focusWidget())

    def release(self) -> None:
        """Stop following the focus and leave the field."""
        app, self._app = self._app, None
        if app is not None and shiboken6.isValid(app):
            app.focusChanged.disconnect(self._on_focus_changed)
        self._on_focus_changed(None, None)

    @guarded
    def _on_focus_changed(self, _old: QWidget | None, now: QWidget | None) -> None:
        field = now if isinstance(now, QLineEdit | QAbstractSpinBox) else None
        old, self._field = self._field, field
        if old is field:
            return
        if old is not None and shiboken6.isValid(old):
            old.removeEventFilter(self)
        if field is not None:
            field.installEventFilter(self)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802
        try:
            if (
                self._combo is not None
                and event.type() == QEvent.Type.ShortcutOverride
                and isinstance(watched, QLineEdit | QAbstractSpinBox)
                and isinstance(event, QKeyEvent)
                and _combo(event) == self._combo
            ):
                event.ignore()
                return True
        except Exception:
            log_override_error(self, "eventFilter")
        return False


# -- the results list ------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class _Row:
    """One shown result: what it runs and what is drawn."""

    item: CommandEntry | ObjectHit
    title: str
    secondary: str
    shortcut: str
    bold: tuple[int, ...]
    icon: str | None
    checked: bool


_ITEM_ROLE: Final = int(Qt.ItemDataRole.UserRole) + 1


class _ResultsModel(QAbstractListModel):
    """At most a few hundred rows (50 ranked, or the empty query's listing): reset per
    refresh."""

    def __init__(self, parent: QObject) -> None:
        super().__init__(parent)
        self._rows: list[_Row] = []

    def set_rows(self, rows: list[_Row]) -> None:
        self.beginResetModel()
        self._rows = rows
        self.endResetModel()

    def row_at(self, row: int) -> _Row | None:
        return self._rows[row] if 0 <= row < len(self._rows) else None

    def rows(self) -> list[_Row]:
        return list(self._rows)

    def rowCount(self, parent: QModelIndex | QPersistentModelIndex = QModelIndex()) -> int:  # noqa: B008, N802
        return 0 if parent.isValid() else len(self._rows)

    def data(self, index: QModelIndex | QPersistentModelIndex, role: int = 0) -> object:
        row = self.row_at(index.row()) if index.isValid() else None
        if row is None:
            return None
        if role == int(Qt.ItemDataRole.DisplayRole):
            return row.title
        if role in (int(Qt.ItemDataRole.ToolTipRole), int(Qt.ItemDataRole.AccessibleTextRole)):
            parts = [row.title]
            if row.secondary:
                parts.append(row.secondary)
            if row.shortcut:
                parts.append(row.shortcut)
            return ", ".join(parts)
        if role == _ITEM_ROLE:
            return row
        return None


class _RowDelegate(QStyledItemDelegate):
    """Paints a result row: icon (kind, or a check mark for a checked command), the title with
    its matched characters bold, the menu or parent path in secondary text, the shortcut
    right-aligned (5.2)."""

    def __init__(self, icons: IconSet, parent: QObject) -> None:
        super().__init__(parent)
        self._icons = icons

    def sizeHint(  # noqa: N802
        self,
        option: QStyleOptionViewItem,
        _index: QModelIndex | QPersistentModelIndex,
    ) -> QSize:
        try:
            width = option.rect.width()  # type: ignore[attr-defined]  # PySide6 stub gap
            return QSize(max(width, 1), _ROW_HEIGHT)
        except Exception:
            log_override_error(self, "sizeHint")
            return QSize(1, _ROW_HEIGHT)

    def paint(
        self,
        painter: QPainter,
        option: QStyleOptionViewItem,
        index: QModelIndex | QPersistentModelIndex,
    ) -> None:
        try:
            self._paint(painter, option, index)
        except Exception:
            log_override_error(self, "paint")

    def _paint(
        self,
        painter: QPainter,
        option: QStyleOptionViewItem,
        index: QModelIndex | QPersistentModelIndex,
    ) -> None:
        row = index.data(_ITEM_ROLE)
        if not isinstance(row, _Row):
            return
        tokens: Palette = self._icons.tokens
        rect = QRect(option.rect)  # type: ignore[attr-defined]  # PySide6 stub gap
        state = option.state  # type: ignore[attr-defined]  # PySide6 stub gap
        selected = bool(state & QStyle.StateFlag.State_Selected)
        painter.save()
        try:
            if selected:
                painter.fillRect(rect, QColor(tokens.selection))
            text_color = QColor(tokens.selection_text if selected else tokens.text)
            muted = QColor(tokens.selection_secondary_text if selected else tokens.secondary_text)
            x = rect.left() + Space.S1
            top = rect.top() + (rect.height() - Space.ICON) // 2
            icon_rect = QRect(x, top, Space.ICON, Space.ICON)
            if row.icon is not None:
                pm = self._icons.pixmap(
                    row.icon,
                    tokens.selection_text if selected else tokens.icon,
                    QSize(Space.ICON, Space.ICON),
                    painter.device().devicePixelRatioF() if painter.device() is not None else 1.0,
                )
                painter.drawPixmap(icon_rect.topLeft(), pm)
            elif row.checked:
                _paint_check(painter, icon_rect, text_color)
            x = icon_rect.right() + 1 + Space.S1
            font = QFont(option.font)  # type: ignore[attr-defined]  # PySide6 stub gap
            bold = QFont(font)
            bold.setBold(True)
            fm = QFontMetrics(font)
            fmb = QFontMetrics(bold)
            right = rect.right() - Space.S1
            if row.shortcut:
                sw = fm.horizontalAdvance(row.shortcut)
                painter.setFont(font)
                painter.setPen(muted)
                baseline = rect.top() + (rect.height() + fm.ascent() - fm.descent()) // 2
                painter.drawText(QPointF(right - sw, baseline), row.shortcut)
                right -= sw + Space.S2
            baseline = rect.top() + (rect.height() + fm.ascent() - fm.descent()) // 2
            x = _draw_runs(
                painter, row.title, row.bold, x, baseline, right, font, bold, fm, fmb, text_color
            )
            if row.secondary and x < right:
                gap = fm.horizontalAdvance("  ")
                painter.setFont(font)
                painter.setPen(muted)
                room = right - x - gap
                if room > fm.horizontalAdvance("…"):
                    shown = fm.elidedText(row.secondary, Qt.TextElideMode.ElideLeft, room)
                    painter.drawText(QPointF(x + gap, baseline), shown)
        finally:
            painter.restore()


def _paint_check(painter: QPainter, rect: QRect, color: QColor) -> None:
    path = QPainterPath()
    r = QRectF(rect).adjusted(3, 4, -3, -4)
    path.moveTo(r.left(), r.center().y())
    path.lineTo(r.left() + r.width() * 0.38, r.bottom())
    path.lineTo(r.right(), r.top())
    pen = QPen(color, 1.6)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setPen(pen)
    painter.drawPath(path)


def _draw_runs(  # noqa: PLR0917  (a paint helper: every argument is used)
    painter: QPainter,
    text: str,
    bold: tuple[int, ...],
    x: int,
    baseline: int,
    right: int,
    font: QFont,
    bold_font: QFont,
    fm: QFontMetrics,
    fmb: QFontMetrics,
    color: QColor,
) -> int:
    """Draw ``text`` from ``x`` with the characters at ``bold`` in ``bold_font``, eliding at
    ``right``; returns the x after the text."""
    painter.setPen(color)
    marks = set(bold)
    runs: list[tuple[str, bool]] = []
    start = 0
    for i in range(1, len(text) + 1):
        if i == len(text) or ((i in marks) != (start in marks)):
            runs.append((text[start:i], start in marks))
            start = i
    ellipsis = fm.horizontalAdvance("…")
    for chunk, strong in runs:
        metrics = fmb if strong else fm
        width = metrics.horizontalAdvance(chunk)
        painter.setFont(bold_font if strong else font)
        if x + width > right:
            room = max(0, right - x - ellipsis)
            shown = metrics.elidedText(chunk + "…", Qt.TextElideMode.ElideRight, room + ellipsis)
            painter.drawText(QPointF(x, baseline), shown)
            return right
        painter.drawText(QPointF(x, baseline), chunk)
        x += width
    return x


class _ResultsList(QListView):
    """The results list: Return runs, Escape closes, typed text goes back to the field."""

    def __init__(self, palette: CommandPalette) -> None:
        super().__init__(palette)
        self._palette = palette

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802
        try:
            if self._palette.handle_list_key(event):
                event.accept()
                return
        except Exception:
            log_override_error(self, "keyPressEvent")
        super().keyPressEvent(event)


# -- the overlay -----------------------------------------------------------------------------------
class CommandPalette(QFrame):
    """The command palette overlay (3.4, 5.2); objectName ``commandPalette``. UI thread.

    ``navigateRequested((file_id, path))`` asks the window to show an object. ``sequence``
    (an addition) is the palette's own key sequence (⌘K / Ctrl+K), which closes it from its
    field or list; ``search_shortcut`` the native text of Search Whole File for the no-match
    message."""

    navigateRequested = Signal(object)  # noqa: N815  (file_id, path)

    def __init__(
        self,
        commands: CommandSource,
        objects: ObjectSource,
        icons: IconSet,
        parent: QWidget,
        *,
        sequence: QKeySequence | None = None,
    ) -> None:
        super().__init__(parent)
        self._commands = commands
        self._objects = objects
        self._icons = icons
        registry = commands.registry
        if sequence is None:
            sequence = registry.action("view.command_palette").shortcut()
        self._combo = _first_combo(sequence)
        search = registry.all().get("edit.search_file")
        self._search_shortcut = (
            shortcut_text(search.shortcut(), registry.platform) if search is not None else ""
        )
        self.setObjectName("commandPalette")
        self.setAccessibleName("Command palette")
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setAutoFillBackground(False)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        self._field = QLineEdit(self)
        self._field.setObjectName("paletteField")
        self._field.setPlaceholderText(PLACEHOLDER_TEXT)
        self._field.setAccessibleName("Command palette query")
        self._field.setClearButtonEnabled(False)
        self._field.installEventFilter(self)
        self._field.textChanged.connect(self._on_text)

        self._hint = QLabel(HINT_TEXT, self)
        self._hint.setObjectName("paletteHint")
        self._hint.setForegroundRole(QPalette.ColorRole.PlaceholderText)  # secondary text
        self._hint.setFont(scaled_font(self.font(), Type.SMALL_DELTA))
        self._hint.setTextFormat(Qt.TextFormat.PlainText)

        self._model = _ResultsModel(self)
        self._list = _ResultsList(self)
        self._list.setObjectName("paletteList")
        self._list.setAccessibleName("Command palette results")
        self._list.setModel(self._model)
        self._list.setItemDelegate(_RowDelegate(icons, self._list))
        self._list.setUniformItemSizes(True)
        self._list.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self._list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._list.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._list.setFixedHeight(PALETTE_VISIBLE_ROWS * _ROW_HEIGHT + 2)
        self._list.clicked.connect(self._on_clicked)

        self._empty = EmptyState("search", "", "", icons=icons)
        self._stack = QStackedWidget(self)
        self._stack.addWidget(self._list)
        self._stack.addWidget(self._empty)
        self._stack.setFixedHeight(self._list.height())

        self._footer = QLabel("", self)
        self._footer.setObjectName("paletteFooter")
        self._footer.setFont(scaled_font(self.font(), Type.SMALL_DELTA))
        self._footer.setForegroundRole(QPalette.ColorRole.PlaceholderText)
        self._footer.setTextFormat(Qt.TextFormat.PlainText)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(Space.S1, Space.S1, Space.S1, Space.S1)
        layout.setSpacing(Space.HALF)
        layout.addWidget(self._field)
        layout.addWidget(self._hint)
        layout.addWidget(self._stack)
        layout.addWidget(self._footer)

        self._timer = QTimer(self)
        self._timer.setInterval(0)
        self._timer.timeout.connect(self._turn)

        self._open = False
        self._focus_before: QWidget | None = None
        self._entries: list[CommandEntry] = []
        self._scan: PaletteScan | None = None
        self._build: Iterator[None] | None = None
        self._moved = False  #: the user moved the selection since the query changed
        self._recent: list[CommandEntry | ObjectHit] = []
        self._shown_at = 0.0
        self._shown_once = False
        self._trace: deque[float] = deque(maxlen=TURN_TRACE)
        self._app_filter = False
        parent.installEventFilter(self)
        self.hide()

    # -- public ------------------------------------------------------------------------------------
    def open_palette(self) -> None:
        """Show the overlay with an empty query, its field focused (3.4 #1); the mask build
        starts or continues."""
        if self._open:
            self._field.setFocus(Qt.FocusReason.PopupFocusReason)
            return
        app = QApplication.instance()
        focus = QApplication.focusWidget()
        window = self.parentWidget()
        inside = focus is not None and window is not None and window.isAncestorOf(focus)
        self._focus_before = focus if inside else None
        self._open = True
        self._entries = self._commands.entries()
        open_files = {fid for fid, _name in self._objects.model.files()}
        self._recent = [  # an object pick of a file closed since is not offered again
            r for r in self._recent if not isinstance(r, ObjectHit) or r.entry.file_id in open_files
        ]
        self._place()
        self.show()
        self.raise_()
        if isinstance(app, QApplication) and not self._app_filter:
            app.installEventFilter(self)
            app.focusChanged.connect(self._on_focus_changed)
            self._app_filter = True
        self._field.blockSignals(True)
        self._field.clear()
        self._field.blockSignals(False)
        # an overlay's focus (3.4 #5): a line edit losing the focus for any reason but Popup or
        # ActiveWindow drops its selection, and the breadcrumb's path editor cancels its edit
        self._field.setFocus(Qt.FocusReason.PopupFocusReason)
        if not self._objects.complete:
            self._build = self._objects.build()
        self._start_scan("")

    def close_palette(self, *, restore_focus: bool = True) -> None:
        """Hide the overlay; ``restore_focus`` gives the focus back to the widget that had it
        when the palette opened (Escape, a command)."""
        if not self._open:
            return
        self._open = False
        self._timer.stop()
        if self._scan is not None:
            self._scan.abandon()
            self._scan = None
        self._build = None
        self._drop_app_filter()
        focus = QApplication.focusWidget()
        had_focus = focus is not None and (focus is self or self.isAncestorOf(focus))
        self.hide()
        before = self._focus_before
        self._focus_before = None
        if (
            restore_focus
            and before is not None
            and shiboken6.isValid(before)
            and before.isVisible()
            and before.isEnabled()
        ):
            before.setFocus(Qt.FocusReason.PopupFocusReason)
        elif had_focus:
            window = self.parentWidget()
            if window is not None:
                window.setFocus(Qt.FocusReason.PopupFocusReason)

    def is_open(self) -> bool:
        return self._open

    def field(self) -> QLineEdit:
        return self._field

    def results_view(self) -> QListView:
        return self._list

    def results(self) -> list[CommandEntry | ObjectHit]:
        """What the list shows now, in order."""
        return [row.item for row in self._model.rows()]

    def footer_text(self) -> str:
        return self._footer.text()

    def empty_state(self) -> EmptyState | None:
        """The no-match state when it is shown, else None."""
        return self._empty if self._stack.currentWidget() is self._empty else None

    def scanning(self) -> bool:
        """A query's ranking is still running."""
        return self._scan is not None and not self._scan.done

    def busy(self) -> bool:
        """Palette work is scheduled (a scan or the mask build)."""
        return self._timer.isActive()

    def turn_trace(self) -> list[float]:
        """Durations (ms) of the last :data:`TURN_TRACE` turns of palette work."""
        return list(self._trace)

    def recent_picks(self) -> list[CommandEntry | ObjectHit]:
        return list(self._recent)

    def release(self) -> None:
        """Stop every timer and filter (the window closes); the object source is the
        window's to release."""
        self.close_palette(restore_focus=False)
        self._timer.stop()
        parent = self.parentWidget()
        if parent is not None:
            parent.removeEventFilter(self)

    # -- work --------------------------------------------------------------------------------------
    def _start_scan(self, text: str) -> None:
        if self._scan is not None:
            self._scan.abandon()
        query = PaletteQuery.parse(text)
        self._hint.setText("" if text else HINT_TEXT)
        self._moved = False
        self._objects.set_recent([r.entry for r in self._recent if isinstance(r, ObjectHit)])
        self._scan = PaletteScan(query, self._entries, self._objects, recent=self._recent)
        self._shown_once = False
        if query.empty:
            self._scan.step()
            self._show_results()
        elif self._scan.searches_objects:
            self._footer.setText(SEARCHING_TEXT.format(n=self._scan.searched))
        self._timer.start()

    def _on_text(self, text: str) -> None:
        try:
            if self._open:
                self._start_scan(text)
        except Exception:
            log.exception("starting a palette query failed")

    def _turn(self) -> None:
        """One turn of palette work (rule 69): the scan when one runs, else the mask build."""
        t0 = time.perf_counter()
        try:
            scan = self._scan
            if scan is not None and not scan.done:
                done = scan.step()
                now = time.monotonic()
                if (
                    done
                    or not self._shown_once
                    or (now - self._shown_at) * 1000.0 >= PALETTE_UPDATE_MS
                ):
                    self._show_results()
                if done and not self._objects.complete and self._open:
                    self._build = self._objects.build()
            elif self._build is not None:
                try:
                    next(self._build)
                except StopIteration:
                    self._build = None
            else:
                self._timer.stop()
        except Exception:
            self._timer.stop()
            log.exception("a turn of palette work failed")
        finally:
            self._trace.append((time.perf_counter() - t0) * 1000.0)

    def _show_results(self) -> None:
        scan = self._scan
        if scan is None:
            return
        self._shown_once = True
        self._shown_at = time.monotonic()
        query = scan.query
        files = self._objects.file_count()
        rows = [self._row(item, query, files) for item in scan.results()]
        current = self._list.currentIndex().row()
        self._model.set_rows(rows)
        if rows:
            # the best row is current until the user moves the selection himself
            keep = min(current, len(rows) - 1) if self._moved and current >= 0 else 0
            self._list.setCurrentIndex(self._model.index(keep, 0))
        no_files = query.scope == "objects" and files == 0
        if scan.done:
            if query.empty:
                footer = ""
            elif no_files:
                footer = NO_FILES_TEXT
            else:
                k = scan.matches
                footer = (
                    BEST_OF_TEXT.format(top=PALETTE_MAX_RESULTS, k=k)
                    if k > PALETTE_MAX_RESULTS
                    else _matches_text(k)
                )
        else:
            footer = SEARCHING_TEXT.format(n=scan.searched) if scan.searches_objects else ""
        self._footer.setText(footer)
        if scan.done and not rows and not query.empty:
            self._empty.set_text(
                NO_MATCH_TITLE.format(q=query_display(self._field.text())),
                NO_MATCH_MESSAGE.format(shortcut=self._search_shortcut),
            )
            self._stack.setCurrentWidget(self._empty)
        else:
            self._stack.setCurrentWidget(self._list)

    def _row(self, item: CommandEntry | ObjectHit, query: PaletteQuery, files: int) -> _Row:
        q = query.folded if not query.empty else ""
        if isinstance(item, CommandEntry):
            return _Row(
                item=item,
                title=item.text,
                secondary=item.menu,
                shortcut=item.shortcut,
                bold=highlight_spans(item.text, q) if q else (),
                icon=None,
                checked=bool(item.checked),
            )
        name, parent, file_name = self._objects.entry_text(item.entry)
        secondary = parent
        if files >= 2 and file_name:
            secondary = f"{parent}  · {file_name}"
        if q and query.by_path:
            bold = _path_spans(name, item.entry.parent_path, q)
        else:
            bold = highlight_spans(name, q) if q else ()
        return _Row(
            item=item,
            title=name,
            secondary=secondary,
            shortcut="",
            bold=bold,
            icon=_KIND_ICONS.get(item.kind, "dataset"),
            checked=False,
        )

    # -- running -----------------------------------------------------------------------------------
    def run_row(self, row: int) -> None:
        """Run result ``row``: a command closes the palette and triggers on the next turn; an
        object closes it and asks the window to navigate (3.4 #5)."""
        shown = self._model.row_at(row)
        if shown is None:
            return
        item = shown.item
        self._remember(item)
        if isinstance(item, CommandEntry):
            self.close_palette(restore_focus=True)
            self._commands.run(item)
            return
        entry: ObjectEntry = item.entry
        self.close_palette(restore_focus=False)
        self.navigateRequested.emit((entry.file_id, entry.path))

    def run_current(self) -> None:
        index = self._list.currentIndex()
        if index.isValid():
            self.run_row(index.row())

    def _remember(self, item: CommandEntry | ObjectHit) -> None:
        def same(other: CommandEntry | ObjectHit) -> bool:
            if isinstance(item, CommandEntry) and isinstance(other, CommandEntry):
                return other.action_id == item.action_id
            if isinstance(item, ObjectHit) and isinstance(other, ObjectHit):
                a, b = other.entry, item.entry
                return (a.file_id, a.path) == (b.file_id, b.path)
            return False

        self._recent = [item, *(r for r in self._recent if not same(r))][:PALETTE_RECENT]

    def _on_clicked(self, index: QModelIndex) -> None:
        try:
            if index.isValid():
                self.run_row(index.row())
        except Exception:
            log.exception("running a palette entry failed")

    # -- keys --------------------------------------------------------------------------------------
    def _move(self, delta: int | None, *, to_end: bool = False) -> None:
        n = self._model.rowCount()
        if n == 0:
            return
        current = self._list.currentIndex().row()
        if delta is None:
            row = n - 1 if to_end else 0
        else:
            row = min(n - 1, max(0, (current if current >= 0 else 0) + delta))
        index = self._model.index(row, 0)
        self._moved = True
        self._list.setCurrentIndex(index)
        self._list.scrollTo(index)

    def _common_key(self, event: QKeyEvent) -> bool:
        key = event.key()
        if self._combo is not None and _combo(event) == self._combo:
            self.close_palette(restore_focus=True)
            return True
        if key == Qt.Key.Key_Escape:
            self.close_palette(restore_focus=True)
            return True
        if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.run_current()
            return True
        return False

    def handle_field_key(self, event: QKeyEvent) -> bool:
        """The field's keys (6.4): arrows, Page Up/Down and Home/End move the selection, Return
        runs, Escape and ⌘K close. True when handled."""
        if self._common_key(event):
            return True
        key = event.key()
        page = PALETTE_VISIBLE_ROWS - 1
        if key == Qt.Key.Key_Up:
            self._move(-1)
        elif key == Qt.Key.Key_Down:
            self._move(1)
        elif key == Qt.Key.Key_PageUp:
            self._move(-page)
        elif key == Qt.Key.Key_PageDown:
            self._move(page)
        elif key == Qt.Key.Key_Home and not event.modifiers() & _MODIFIERS:
            self._move(None)
        elif key == Qt.Key.Key_End and not event.modifiers() & _MODIFIERS:
            self._move(None, to_end=True)
        else:
            return False
        return True

    def handle_list_key(self, event: QKeyEvent) -> bool:
        """The list's own keys: Return runs, Escape and ⌘K close, typed text goes to the
        field. True when handled."""
        if self._common_key(event):
            return True
        text = event.text()
        if (
            text
            and text.isprintable()
            and not event.modifiers()
            & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.MetaModifier)
        ):
            self._field.setFocus(Qt.FocusReason.OtherFocusReason)
            self._field.insert(text)
            return True
        return False

    def focusNextPrevChild(self, next: bool) -> bool:  # noqa: N802
        """Tab and Shift+Tab stay in the overlay: field <-> list."""
        try:
            if self._open:
                if self._field.hasFocus():
                    self._list.setFocus(Qt.FocusReason.TabFocusReason)
                else:
                    self._field.setFocus(
                        Qt.FocusReason.TabFocusReason if next else Qt.FocusReason.BacktabFocusReason
                    )
                return True
        except Exception:
            log_override_error(self, "focusNextPrevChild")
        return super().focusNextPrevChild(next)

    # -- events ------------------------------------------------------------------------------------
    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802
        try:
            etype = event.type()
            if watched is self._field and etype == QEvent.Type.KeyPress:
                if isinstance(event, QKeyEvent) and self.handle_field_key(event):
                    event.accept()
                    return True
                return False
            if watched is self.parentWidget() and etype == QEvent.Type.Resize and self._open:
                self._place()
                return False
            if (
                self._open
                and etype == QEvent.Type.MouseButtonPress
                and isinstance(event, QMouseEvent)
                and isinstance(watched, QWidget)
            ):
                self._outside_press(watched)
        except Exception:
            log_override_error(self, "eventFilter")
        return False

    def _outside_press(self, widget: QWidget) -> None:
        """A press in the window but outside the overlay closes it (the press goes on)."""
        if widget is self or self.isAncestorOf(widget):
            return
        if widget.objectName() == "paletteButton":
            return  # the toolbar button toggles the palette through its action
        window = self.parentWidget()
        if window is None:
            return
        if widget is window or window.isAncestorOf(widget):
            self.close_palette(restore_focus=False)

    def _on_focus_changed(self, _old: QWidget | None, new: QWidget | None) -> None:
        try:
            if not self._open or new is None:
                return
            if new is self or self.isAncestorOf(new):
                return
            self.close_palette(restore_focus=False)
        except Exception:
            log.exception("following the focus failed")

    def _drop_app_filter(self) -> None:
        if not self._app_filter:
            return
        self._app_filter = False
        app = QApplication.instance()
        if isinstance(app, QApplication):
            app.removeEventFilter(self)
            with contextlib.suppress(RuntimeError, TypeError):
                app.focusChanged.disconnect(self._on_focus_changed)

    # -- geometry and paint ------------------------------------------------------------------------
    def _place(self) -> None:
        """640 px wide (or 60 % of the window), 8 px under the toolbar, centred (3.4 #1)."""
        parent = self.parentWidget()
        if parent is None:
            return
        width = min(PALETTE_WIDTH, round(parent.width() * _WIDTH_FRACTION))
        width = max(1, width)
        top = _top_edge(parent) + _TOP_GAP
        self.setFixedWidth(width)
        layout = self.layout()
        height = layout.sizeHint().height() if layout is not None else self.sizeHint().height()
        room = max(1, parent.height() - top - _TOP_GAP)
        self.setFixedHeight(min(height, room))
        self.move(max(0, (parent.width() - width) // 2), top)

    def paintEvent(self, _event: QPaintEvent) -> None:  # noqa: N802
        try:
            tokens: Palette = self._icons.tokens
            p = QPainter(self)
            try:
                p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
                rect = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
                p.setPen(QPen(QColor(tokens.control_border), 1))
                p.setBrush(QColor(tokens.window))
                p.drawRoundedRect(rect, Space.RADIUS, Space.RADIUS)
            finally:
                p.end()
        except Exception:
            log_override_error(self, "paintEvent")


def _top_edge(window: QWidget) -> int:
    """The bottom of the window's top toolbars (and of an in-window menu bar), in its
    coordinates; 0 without them."""
    edge = 0
    if isinstance(window, QMainWindow):
        menu: QWidget | None = window.menuWidget()
        if menu is not None and menu.isVisible() and menu.parentWidget() is window:
            edge = max(edge, menu.geometry().bottom() + 1)
        for bar in window.findChildren(QToolBar, options=Qt.FindChildOption.FindDirectChildrenOnly):
            if bar.isVisible() and window.toolBarArea(bar) == Qt.ToolBarArea.TopToolBarArea:
                edge = max(edge, bar.geometry().bottom() + 1)
    return edge


def _path_spans(name: str, parent_path: str, query_folded: str) -> tuple[int, ...]:
    """Bold positions of ``name`` for a ``/`` query matched against its path (3.4 #3): the
    query located on the folded path tail + name, positions inside the name kept."""
    tail = path_tail(parent_path)
    folded = name.casefold()
    if len(folded) != len(name):
        return ()
    text = tail + folded
    found = match_positions(text, query_folded, None, limit=len(text))
    if not found:
        return ()
    offset = len(tail)
    return tuple(p - offset for p in found if p >= offset)
