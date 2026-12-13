"""N-D slice controls above the data grid (M3 contract 4.5.1, 3.3 #7 [UX13]-[UX16]).

:class:`SliceBar` shows a :class:`DimPicker` ("Rows" and "Columns" combo boxes; a compound has
no column combo, its fields are the columns) and one :class:`SliceRow` per dimension that is
neither the row nor the column dimension::

    [label (size)] [Previous] [slider] [Next] [index field] "of 0–{size - 1:,}" [Play] [readout]

Indices are 0-based like the rows ("999 of 1000" read as off by one). The index field is a
``QSpinBox`` with ``keyboardTracking`` off for dimensions up to 2**31 - 1 long, so typing "987"
asks for 987 once, not for 9, 98 and 987 [UX16]; a longer dimension gets a ``QLineEdit`` parsed
with :func:`tinyh5.services.goto.parse_index` ("1e9", "50%", "-1") and a slider of
:data:`SLIDER_STEPS_MAX` steps that maps exactly to indices through
``div_round(v × (size - 1), SLIDER_STEPS_MAX)`` (rule 0.12: no Qt int holds the index; the arrow
keys on such a slider still step one index). Previous and Next auto-repeat.

Every change reaches the grid through :class:`SliceThrottle` (single flight,
:data:`SLICE_MIN_SPACING_MS`): a change made while idle is emitted at once; while a slice read
is in flight (until :meth:`SliceBar.slice_shown`) or less than 50 ms after the last emission,
later positions only replace the pending one, and the latest is emitted when the grid reports
the slice shown. No read is wasted, intermediate slices show while scrubbing, the final
position is always read (worst final latency 80 ms for reads up to 47 ms [UX15]). Play steps
the slider one index each time the previous slice was shown and at least :data:`PLAY_MIN_MS`
passed, and stops (unchecks) at the last index.

Labels are the panel's: the dimension's label, else its scale's name, else ``"dim {d}"``.
Accessible names: "Previous {label}", "{label}" (the slider; its accessible description is the
readout), "{label} index", "Next {label}", "Play {label}"; the bar is "Slice controls". Focus
order: Rows, Columns, then per slider Previous, slider, Next, field, Play [UX16]. UI thread only.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Final, cast

from PySide6.QtCore import QEvent, QLocale, QObject, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QKeyEvent, QPalette
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from tinyh5.core.scrollmap import div_round
from tinyh5.services.describe import display_text
from tinyh5.services.goto import GotoError, parse_index
from tinyh5.services.gridgeom import SliceSpec
from tinyh5.ui.errors import guarded
from tinyh5.ui.inspector.overview import elide_middle
from tinyh5.ui.theme import log_override_error
from tinyh5.ui.theme.fonts import ui_numeric_font
from tinyh5.ui.theme.manager import ThemeManager
from tinyh5.ui.theme.tokens import Space
from tinyh5.ui.widgets.focus import chain_after

__all__ = [
    "PLAY_MIN_MS",
    "SLICE_MIN_SPACING_MS",
    "SLIDER_STEPS_MAX",
    "DimPicker",
    "SliceBar",
    "SliceRow",
    "SliceThrottle",
]

#: Shortest time between two slices the throttle emits (3.3 #7 [UX15]).
SLICE_MIN_SPACING_MS: Final = 50
#: Shortest time between two Play steps: at most 10 slices per second [UX16].
PLAY_MIN_MS: Final = 100
#: ``QSlider`` range of a dimension longer than 2**31 - 1 (rule 0.12).
SLIDER_STEPS_MAX: Final = 2**30
#: The longest dimension whose indices a ``QSpinBox`` and a ``QSlider`` can hold.
_QT_INT_MAX: Final = 2**31 - 1
#: Labels longer than this are shortened in the middle (a dimension label is a scale's name).
_LABEL_CHARS: Final = 60


def _shown_label(label: str) -> str:
    """A dimension label safe to show: control characters and undecodable bytes escaped,
    shortened in the middle when long."""
    return elide_middle(display_text(label), _LABEL_CHARS)


class SliceThrottle(QObject):
    """Single-flight debouncer of a stream of slice positions (3.3 #7). Thread: UI.

    :meth:`push` keeps the latest position; it is emitted (``fire``) at once when nothing is in
    flight and the last emission is :data:`SLICE_MIN_SPACING_MS` old, else when :meth:`done`
    reports the last fired slice shown (or failed) and the spacing has passed."""

    fire = Signal(object)  # SliceSpec to read (Signal(object): 64-bit safe)

    def __init__(
        self, interval_ms: int = SLICE_MIN_SPACING_MS, parent: QObject | None = None
    ) -> None:
        super().__init__(parent)
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._timer.setInterval(interval_ms)
        self._timer.timeout.connect(self._maybe_fire)
        self._pending: SliceSpec | None = None
        self._in_flight = False

    def push(self, spec: SliceSpec) -> None:
        """A new position; it replaces any pending one."""
        self._pending = spec
        self._maybe_fire()

    def done(self) -> None:
        """The grid showed (or failed) the slice of the last fired position."""
        self._in_flight = False
        self._maybe_fire()

    def clear(self) -> None:
        """Forget the pending position (the bar was set to another spec)."""
        self._pending = None

    def pending(self) -> SliceSpec | None:
        return self._pending

    def in_flight(self) -> bool:
        return self._in_flight

    def busy(self) -> bool:
        """A pushed position would wait now (a slice in flight, or the spacing not over)."""
        return self._in_flight or self._timer.isActive()

    @guarded
    def _maybe_fire(self) -> None:
        if self._pending is None or self._in_flight or self._timer.isActive():
            return
        spec, self._pending = self._pending, None
        self._in_flight = True
        self._timer.start()
        self.fire.emit(spec)


class SliceRow(QWidget):
    """The controls of one slider dimension (layout in the module notes). Thread: UI."""

    changed = Signal(object)  # (dim, index) Python ints, on user changes only

    def __init__(
        self,
        dim: int,
        label: str,
        size: int,
        theme: ThemeManager,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        if size < 1:
            raise ValueError(f"a slider needs a dimension of at least 1, got {size}")
        self.dim = int(dim)
        self.label = label = _shown_label(label)
        self.extent = int(size)
        self.large = self.extent > _QT_INT_MAX
        self._theme = theme
        self._index = 0
        self._syncing = False
        self.setObjectName(f"sliceRow{self.dim}")

        self.name = QLabel(f"{label} ({self.extent:,})", self)
        self.name.setTextFormat(Qt.TextFormat.PlainText)
        self.prev = self._button("back", f"Previous {label}")
        self.slider = QSlider(Qt.Orientation.Horizontal, self)
        self.slider.setAccessibleName(label)
        self.slider.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.slider.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.slider.setMinimumWidth(120)
        self.slider.setTracking(True)
        self.next = self._button("forward", f"Next {label}")
        for button in (self.prev, self.next):
            button.setAutoRepeat(True)
        self.field: QSpinBox | QLineEdit
        if self.large:
            self.slider.setRange(0, SLIDER_STEPS_MAX)
            self.slider.setPageStep(SLIDER_STEPS_MAX // 10)
            self.slider.installEventFilter(self)
            line = QLineEdit(self)
            line.setText("0")
            line.returnPressed.connect(self._on_return)
            line.textEdited.connect(self._on_text_edited)
            line.installEventFilter(self)  # focus-out commits or restores the text
            theme.changed.connect(self._on_theme)
            self.field = line
        else:
            self.slider.setRange(0, self.extent - 1)
            self.slider.setSingleStep(1)
            self.slider.setPageStep(max(1, self.extent // 10))
            spin = QSpinBox(self)
            spin.setRange(0, self.extent - 1)
            spin.setKeyboardTracking(False)  # typing "987" asks for 987 once [UX16]
            spin.setAccelerated(True)
            spin.valueChanged.connect(self._from_spin)
            self.field = spin
        self.field.setAccessibleName(f"{label} index")
        self.field.setFont(ui_numeric_font())
        self.field.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        digits = len(f"{self.extent - 1:,}")
        self.field.setMinimumWidth(self.field.fontMetrics().horizontalAdvance("0" * digits) + 40)
        self.of = QLabel(f"of 0–{self.extent - 1:,}", self)
        self.of.setTextFormat(Qt.TextFormat.PlainText)
        self.play = QToolButton(self)
        self.play.setText("Play")
        self.play.setCheckable(True)
        self.play.setAccessibleName(f"Play {label}")
        self.play.setToolTip(f"Play through {label} (click again to stop)")
        self.play.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.readout = QLabel(self)
        self.readout.setTextFormat(Qt.TextFormat.PlainText)
        self.readout.setForegroundRole(QPalette.ColorRole.PlaceholderText)  # secondary_text
        self.readout.hide()

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(Space.HALF)
        for widget in (self.name, self.prev, self.slider, self.next, self.field, self.of):
            layout.addWidget(widget)
        layout.addWidget(self.play)
        layout.addWidget(self.readout, 1)
        self.slider.valueChanged.connect(self._from_slider)
        self.prev.clicked.connect(lambda _checked=False: self.step(-1))
        self.next.clicked.connect(lambda _checked=False: self.step(1))
        chain_after(self.prev, (self.slider, self.next, self.field, self.play))
        self._sync()

    def _button(self, icon: str, name: str) -> QToolButton:
        button = QToolButton(self)
        button.setIcon(self._theme.icons.icon(icon))
        button.setAccessibleName(name)
        button.setToolTip(name)
        button.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        return button

    # ------------------------------------------------------------------ API
    @property
    def index(self) -> int:
        """The index shown (a Python int)."""
        return self._index

    def set_index(self, index: int) -> None:
        """Show ``index`` (clamped) without emitting ``changed``."""
        self._index = min(max(int(index), 0), self.extent - 1)
        self._sync()

    def set_readout(self, text: str) -> None:
        """The scale value of the index ("time = 2000-01-01 01:00:00"), shown after the row and
        given to the slider as its accessible description; ``""`` hides it."""
        self.readout.setText(text)
        self.readout.setVisible(bool(text))
        self.slider.setAccessibleDescription(text)
        self.slider.setToolTip(text)

    def step(self, delta: int) -> None:
        """Move ``delta`` indices (clamped), as Previous / Next do."""
        self._apply(self._index + int(delta))

    def move_to(self, index: int) -> None:
        """Move to ``index`` (clamped) as a user change: ``changed`` when it differs."""
        self._apply(index)

    def slider_value(self, index: int) -> int:
        """The slider position of ``index`` (its nearest step for a long dimension)."""
        if not self.large:
            return index
        return div_round(index * SLIDER_STEPS_MAX, self.extent - 1)

    def index_of(self, value: int) -> int:
        """The index of slider position ``value`` (exact: ``div_round``)."""
        if not self.large:
            return int(value)
        return div_round(int(value) * (self.extent - 1), SLIDER_STEPS_MAX)

    # ------------------------------------------------------------------ internals
    def _apply(self, index: int) -> None:
        index = min(max(int(index), 0), self.extent - 1)
        if index == self._index:
            return
        self._index = index
        self._sync()
        self.changed.emit((self.dim, index))

    def _sync(self, *, slider: bool = True) -> None:
        self._syncing = True
        try:
            if slider:
                self.slider.setValue(self.slider_value(self._index))
            if isinstance(self.field, QSpinBox):
                self.field.setValue(self._index)
            else:
                self.field.setText(f"{self._index:,}")
                self._show_field_error(None)
        finally:
            self._syncing = False

    @guarded
    def _from_slider(self, value: int) -> None:
        if self._syncing:
            return
        index = self.index_of(value)
        if index == self._index:
            return
        self._index = index
        # a long dimension's slider stays where the user put it (no snap to the step)
        self._sync(slider=False)
        self.changed.emit((self.dim, index))

    @guarded
    def _from_spin(self, value: int) -> None:
        if not self._syncing:
            self._apply(value)

    def _parse(self) -> int | None:
        text = self.field.text() if isinstance(self.field, QLineEdit) else ""
        locale = QLocale.system()
        try:
            index, _note = parse_index(
                text,
                self.extent,
                what="index",
                locale_group=locale.groupSeparator() or ",",
                locale_decimal=locale.decimalPoint() or ".",
            )
        except GotoError as exc:
            self._show_field_error(str(exc))
            return None
        self._show_field_error(None)
        return index

    @guarded
    def _on_return(self) -> None:
        index = self._parse()
        if index is not None:
            self._apply(index)
            self._sync()

    def _on_focus_out(self) -> None:
        if not isinstance(self.field, QLineEdit) or self.field.text() == f"{self._index:,}":
            return
        index = self._parse()
        if index is not None:
            self._apply(index)
        self._sync()  # focus left with a text that names no index: show the index again

    @guarded
    def _on_text_edited(self, _text: str) -> None:
        self._show_field_error(None)

    def _show_field_error(self, message: str | None) -> None:
        field = self.field
        if not isinstance(field, QLineEdit):
            return
        if message:  # the error colour; without an error the field follows the app palette
            pal = QPalette(field.palette())
            color = QColor(self._theme.tokens.error)
            for group in (QPalette.ColorGroup.Active, QPalette.ColorGroup.Inactive):
                pal.setColor(group, QPalette.ColorRole.Text, color)
            field.setPalette(pal)
        elif field.toolTip():
            field.setPalette(QPalette())  # nothing set: inherit again
        field.setToolTip(message or "")
        field.setAccessibleDescription(message or "")

    @guarded
    def _on_theme(self, _tokens: object) -> None:
        self._show_field_error(self.field_error())

    def field_error(self) -> str | None:
        """The parse error the long-dimension field shows (``None``: none)."""
        if isinstance(self.field, QLineEdit):
            return self.field.toolTip() or None
        return None

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802
        try:
            if watched is self.field and event.type() == QEvent.Type.FocusOut:
                self._on_focus_out()
            # A long dimension's slider moves 2**30 steps; its arrow keys still step one index.
            if (
                watched is self.slider
                and event.type() == QEvent.Type.KeyPress
                and isinstance(event, QKeyEvent)
                and not event.modifiers() & ~Qt.KeyboardModifier.KeypadModifier
            ):
                key = event.key()
                if key in (Qt.Key.Key_Left, Qt.Key.Key_Down):
                    self.step(-1)
                    return True
                if key in (Qt.Key.Key_Right, Qt.Key.Key_Up):
                    self.step(1)
                    return True
        except Exception:
            log_override_error(self, "eventFilter")
        return super().eventFilter(watched, event)


class DimPicker(QWidget):
    """The "Rows" combo and the "Columns" combo (none for compounds); picking the other
    combo's dimension swaps the two. Thread: UI."""

    changed = Signal(object)  # (row_dim, col_dim | None), on user changes only

    def __init__(
        self,
        shape: tuple[int, ...],
        labels: Sequence[str],
        row_dim: int,
        col_dim: int | None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("dimPicker")
        self._row, self._col = int(row_dim), None if col_dim is None else int(col_dim)
        self._setting = False
        items = [f"{_shown_label(labels[d])} ({shape[d]:,})" for d in range(len(shape))]
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(Space.HALF)
        self.rows = self._combo("Rows", items, layout)
        self.columns: QComboBox | None = None
        if self._col is not None:
            layout.addSpacing(Space.S1)
            self.columns = self._combo("Columns", items, layout)
        layout.addStretch(1)
        self.rows.currentIndexChanged.connect(self._on_rows)
        if self.columns is not None:
            self.columns.currentIndexChanged.connect(self._on_columns)
        self.set_dims(self._row, self._col)

    def _combo(self, name: str, items: list[str], layout: QHBoxLayout) -> QComboBox:
        label = QLabel(name, self)
        label.setTextFormat(Qt.TextFormat.PlainText)
        combo = QComboBox(self)
        combo.setAccessibleName(name)
        combo.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        combo.addItems(items)
        label.setBuddy(combo)
        layout.addWidget(label)
        layout.addWidget(combo)
        return combo

    def dims(self) -> tuple[int, int | None]:
        return self._row, self._col

    def set_dims(self, row_dim: int, col_dim: int | None) -> None:
        """Show these dimensions without emitting ``changed``."""
        self._row, self._col = int(row_dim), None if col_dim is None else int(col_dim)
        self._setting = True
        try:
            self.rows.setCurrentIndex(self._row)
            if self.columns is not None and self._col is not None:
                self.columns.setCurrentIndex(self._col)
        finally:
            self._setting = False

    @guarded
    def _on_rows(self, index: int) -> None:
        if self._setting or index < 0 or index == self._row:
            return
        col = self._col
        if col is not None and index == col:
            col = self._row  # rows took the columns' dimension: swap
        self.set_dims(index, col)
        self.changed.emit((self._row, self._col))

    @guarded
    def _on_columns(self, index: int) -> None:
        if self._setting or index < 0 or self._col is None or index == self._col:
            return
        row = self._row
        if index == row:
            row = self._col  # columns took the rows' dimension: swap
        self.set_dims(row, index)
        self.changed.emit((self._row, self._col))


class SliceBar(QWidget):
    """Dimension pickers and slice rows of an N-D dataset (accessible name "Slice controls").
    ``specChanged`` carries each new :class:`SliceSpec` through the throttle. Thread: UI."""

    specChanged = Signal(object)  # noqa: N815  SliceSpec, through the throttle

    def __init__(
        self,
        spec: SliceSpec,
        labels: Sequence[str],
        theme: ThemeManager,
        *,
        compound: bool,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        if len(labels) != len(spec.shape):
            raise ValueError(f"{len(labels)} labels for the {len(spec.shape)} dimensions")
        self.setObjectName("sliceBar")
        self.setAccessibleName("Slice controls")
        self._theme = theme
        self._labels = tuple(labels)
        self._compound = compound
        self._spec = spec
        #: dimension -> its row, in dimension order
        self.rows: dict[int, SliceRow] = {}
        self.throttle = SliceThrottle(parent=self)
        self.throttle.fire.connect(self.specChanged)
        self._player: SliceRow | None = None
        self._waiting = False  # a played step is not shown yet
        self._min_elapsed = True  # PLAY_MIN_MS passed since the last played step
        self._play_timer = QTimer(self)
        self._play_timer.setSingleShot(True)
        self._play_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._play_timer.setInterval(PLAY_MIN_MS)
        self._play_timer.timeout.connect(self._play_due)

        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(Space.S1, Space.HALF, Space.S1, Space.HALF)
        self._layout.setSpacing(Space.HALF)
        self.picker: DimPicker | None = None
        if len(spec.shape) >= 2:
            self.picker = DimPicker(
                spec.shape, self._labels, spec.row_dim, None if compound else spec.col_dim, self
            )
            self.picker.changed.connect(self._on_dims)
            self._layout.addWidget(self.picker)
        self._build_rows()

    # ------------------------------------------------------------------ API
    @property
    def spec(self) -> SliceSpec:
        """The slice the controls show (what the throttle emitted last or holds pending)."""
        return self._spec

    @property
    def playing(self) -> bool:
        return self._player is not None

    def set_spec(self, spec: SliceSpec) -> None:
        """Show ``spec`` (Back/Forward, a swap from the menu) without emitting it; a pending
        position of the throttle is dropped."""
        if spec.shape != self._spec.shape:
            raise ValueError(f"spec of shape {spec.shape} for a bar of shape {self._spec.shape}")
        self.throttle.clear()
        dims_changed = (spec.row_dim, spec.col_dim) != (self._spec.row_dim, self._spec.col_dim)
        self._spec = spec
        if self.picker is not None:
            self.picker.set_dims(spec.row_dim, spec.col_dim)
        if dims_changed or tuple(self.rows) != spec.sliders:
            self._build_rows()
            return
        for dim, row in self.rows.items():
            row.set_index(spec.index[dim])

    def slice_shown(self) -> None:
        """The grid showed (or failed) the last emitted slice (``GridController.sliceShown``)."""
        self.throttle.done()
        # A position pushed meanwhile is in flight now (or waits for the spacing): Play's last
        # step is shown only when nothing is left in the throttle.
        self._waiting = self.throttle.in_flight() or self.throttle.pending() is not None
        if self._player is not None and self._min_elapsed and not self._waiting:
            self._play_step()

    def step(self, delta: int) -> None:
        """Move the first slider ``delta`` indices ("." / ",", Next / Previous Slice)."""
        row = self._first_row()
        if row is not None:
            row.step(delta)

    def play(self, on: bool) -> None:
        """Start or stop Play on the first slider (Play Slices)."""
        row = self._first_row()
        if row is not None:
            row.play.setChecked(on)

    def tab_order(self) -> list[QWidget]:
        """The bar's focusable controls in focus order (Rows, Columns, then per slider
        Previous, slider, Next, field, Play)."""
        out: list[QWidget] = []
        if self.picker is not None:
            out.append(self.picker.rows)
            if self.picker.columns is not None:
                out.append(self.picker.columns)
        for row in self.rows.values():
            out += [row.prev, row.slider, row.next, row.field, row.play]
        return out

    # ------------------------------------------------------------------ internals
    def _first_row(self) -> SliceRow | None:
        return next(iter(self.rows.values()), None)

    def _build_rows(self) -> None:
        self._stop_play()
        for row in self.rows.values():
            self._layout.removeWidget(row)
            row.hide()
            row.deleteLater()
        self.rows = {}
        for dim in self._spec.sliders:
            row = SliceRow(dim, self._labels[dim], self._spec.shape[dim], self._theme, self)
            row.set_index(self._spec.index[dim])
            row.changed.connect(self._on_row)
            row.play.toggled.connect(lambda on, r=row: self._on_play(r, on))
            self.rows[dim] = row
            self._layout.addWidget(row)
        order = self.tab_order()
        if len(order) > 1:  # rows made after the window was built go to its chain's end
            chain_after(order[0], order[1:])

    @guarded
    def _on_row(self, change: object) -> None:
        dim, index = cast("tuple[int, int]", change)
        self._spec = self._spec.with_index(dim, index)
        self.throttle.push(self._spec)

    @guarded
    def _on_dims(self, dims: object) -> None:
        row_dim, col_dim = cast("tuple[int, int | None]", dims)
        spec = self._spec.with_dims(row_dim, col_dim)
        if self.picker is not None:
            self.picker.set_dims(spec.row_dim, spec.col_dim)
        if spec == self._spec:
            return
        self._spec = spec
        self._build_rows()
        self.throttle.push(spec)

    # -- Play ------------------------------------------------------------------------------------
    @guarded
    def _on_play(self, row: SliceRow, on: bool) -> None:
        if not on:
            if self._player is row:
                self._stop_play()
            return
        if self._player is not None and self._player is not row:
            self._player.play.setChecked(False)  # one player at a time
        self._player = row
        self._waiting = False
        self._min_elapsed = True
        if row.index >= row.extent - 1:
            self._step_player(lambda r: r.move_to(0))  # played to the end before: start over
        else:
            self._play_step()

    def _stop_play(self) -> None:
        player, self._player = self._player, None
        self._play_timer.stop()
        self._waiting = False
        if player is not None and player.play.isChecked():
            player.play.blockSignals(True)
            player.play.setChecked(False)
            player.play.blockSignals(False)

    def _play_step(self) -> None:
        row = self._player
        if row is None:
            return
        if row.index >= row.extent - 1:
            self._stop_play()  # the last index was shown
            return
        self._step_player(lambda r: r.step(1))

    def _step_player(self, move: Callable[[SliceRow], None]) -> None:
        row = self._player
        if row is None:
            return
        before = row.index
        self._waiting = True
        self._min_elapsed = False
        self._play_timer.start()
        move(row)
        if row.index == before:  # nothing moved (a one-index dimension): nothing to wait for
            self._stop_play()

    @guarded
    def _play_due(self) -> None:
        self._min_elapsed = True
        if self._player is not None and not self._waiting:
            self._play_step()
