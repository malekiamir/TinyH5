"""The N-D slice controls (M3 contract 4.5.1, 3.3 #7, 8.2) under QTest, offscreen: the UX16
scenarios (one emission per key at idle, a held key giving the leading edge and the final
value only after ``done()``, typing "987" asking once, Play from 990 stopping at 999), the
dimension pickers' swap, the exact mapping of a 2**31-long dimension through
``SLIDER_STEPS_MAX``, the "of 0–999" text, the focus order and the accessible names."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field

import pytest
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QApplication, QLineEdit, QSlider, QSpinBox, QVBoxLayout, QWidget
from pytestqt.qtbot import QtBot

from tests.ui.conftest import IconsTheme
from tinyh5.core.scrollmap import div_round
from tinyh5.services.gridgeom import SliceSpec
from tinyh5.ui.grid.slicebar import (
    PLAY_MIN_MS,
    SLICE_MIN_SPACING_MS,
    SLIDER_STEPS_MAX,
    SliceBar,
    SliceRow,
    SliceThrottle,
)

pytestmark = pytest.mark.gui

WAIT_MS = 10_000
#: The probe's 5-D bar: rows "y", columns "x", sliders time (1,000), a and b [UX16].
SHAPE = (1000, 4, 5, 6, 7)
LABELS = ("time", "a", "y", "b", "x")
SPEC = SliceSpec(SHAPE, 2, 4, (0,) * 5)


@dataclass
class Emits:
    specs: list[SliceSpec] = field(default_factory=list)
    times: list[float] = field(default_factory=list)

    def record(self, spec: object) -> None:
        assert isinstance(spec, SliceSpec)
        self.specs.append(spec)
        self.times.append(time.perf_counter())

    def index(self, dim: int) -> list[int]:
        return [s.index[dim] for s in self.specs]


@pytest.fixture
def make_bar(qtbot: QtBot, icons_theme: IconsTheme) -> Iterator[Callable[..., SliceBar]]:
    hosts: list[QWidget] = []

    def make(
        spec: SliceSpec = SPEC, labels: tuple[str, ...] = LABELS, *, compound: bool = False
    ) -> SliceBar:
        host = QWidget()
        qtbot.addWidget(host)
        layout = QVBoxLayout(host)
        bar = SliceBar(spec, labels, icons_theme.theme, compound=compound, parent=host)
        layout.addWidget(bar)
        host.resize(900, 220)
        host.show()
        qtbot.waitExposed(host)
        hosts.append(host)
        return bar

    yield make
    for host in hosts:
        host.close()


def _record(bar: SliceBar, *, shown_after_ms: int | None = None) -> Emits:
    """Emissions of ``bar``; with ``shown_after_ms`` a fake grid shows each slice that late."""
    emits = Emits()
    bar.specChanged.connect(emits.record)
    if shown_after_ms is not None:
        bar.specChanged.connect(lambda _spec: QTimer.singleShot(shown_after_ms, bar.slice_shown))
    return emits


def _wait_for(qtbot: QtBot, emits: Emits, n: int) -> None:
    qtbot.waitUntil(lambda: len(emits.specs) >= n, timeout=WAIT_MS)
    assert len(emits.specs) == n


def _playing(bar: SliceBar) -> bool:
    """``bar.playing`` read afresh (a property mypy would narrow across calls)."""
    return bar.playing


def _idle(qtbot: QtBot, bar: SliceBar) -> None:
    qtbot.waitUntil(lambda: not bar.throttle.busy(), timeout=WAIT_MS)


def _focus(qtbot: QtBot, widget: QWidget) -> None:
    widget.setFocus(Qt.FocusReason.OtherFocusReason)
    qtbot.waitUntil(widget.hasFocus, timeout=WAIT_MS)


# ============================================================================ the throttle
def test_throttle_is_single_flight_with_spacing(qtbot: QtBot) -> None:
    throttle = SliceThrottle()
    fired: list[SliceSpec] = []
    throttle.fire.connect(fired.append)
    specs = [SPEC.with_index(0, i) for i in range(5)]
    throttle.push(specs[1])
    assert fired == [specs[1]]  # leading edge: at once when idle
    assert throttle.in_flight()
    throttle.push(specs[2])
    throttle.push(specs[3])  # replaces the pending one
    assert fired == [specs[1]]
    assert throttle.pending() == specs[3]
    throttle.done()  # shown: the latest goes once the 50 ms spacing is over
    qtbot.waitUntil(lambda: len(fired) == 2, timeout=WAIT_MS)
    assert fired == [specs[1], specs[3]]  # specs[2] was never read
    throttle.push(specs[4])
    throttle.clear()
    throttle.done()
    _wait_idle_throttle(qtbot, throttle)
    assert fired == [specs[1], specs[3]]  # a cleared position is not emitted


def _wait_idle_throttle(qtbot: QtBot, throttle: SliceThrottle) -> None:
    qtbot.waitUntil(lambda: not throttle.busy(), timeout=WAIT_MS)


# ============================================================================ UX16 scenarios
def test_one_emission_per_key_at_idle(qtbot: QtBot, make_bar: Callable[..., SliceBar]) -> None:
    bar = make_bar()
    emits = _record(bar, shown_after_ms=12)
    row = bar.rows[0]
    _focus(qtbot, row.slider)
    for n in range(1, 4):
        qtbot.keyClick(row.slider, Qt.Key.Key_Right)
        _wait_for(qtbot, emits, n)
        _idle(qtbot, bar)
    assert emits.index(0) == [1, 2, 3]
    assert [s.index for s in emits.specs] == [(i, 0, 0, 0, 0) for i in (1, 2, 3)]
    assert bar.spec == emits.specs[-1]


def test_a_held_key_gives_the_leading_edge_then_the_final_value_after_done(
    qtbot: QtBot, make_bar: Callable[..., SliceBar]
) -> None:
    """30 key repeats at 33 ms while the first slice is still being read: one read starts at
    once, the others only replace the pending position, and the final position is read when
    the grid reports the first slice shown [UX15][UX16]."""
    bar = make_bar()
    emits = _record(bar)  # the grid never reports a slice shown by itself here
    row = bar.rows[0]
    _focus(qtbot, row.slider)
    for _ in range(30):
        qtbot.keyClick(row.slider, Qt.Key.Key_Right)
        qtbot.wait(33)  # the key repeat interval of the scenario, not a synchronisation
    assert emits.index(0) == [1]
    assert row.index == 30
    bar.slice_shown()
    qtbot.waitUntil(lambda: len(emits.specs) == 2, timeout=WAIT_MS)
    assert emits.index(0) == [1, 30]
    bar.slice_shown()
    _idle(qtbot, bar)
    assert len(emits.specs) == 2


def test_typing_987_in_the_field_asks_once(qtbot: QtBot, make_bar: Callable[..., SliceBar]) -> None:
    bar = make_bar()
    emits = _record(bar, shown_after_ms=12)
    spin = bar.rows[0].field
    assert isinstance(spin, QSpinBox)
    assert not spin.keyboardTracking()
    _focus(qtbot, spin)
    spin.selectAll()
    qtbot.keyClicks(spin, "987")
    assert emits.specs == []  # nothing while typing (not 9, then 98)
    qtbot.keyClick(spin, Qt.Key.Key_Return)
    qtbot.waitUntil(lambda: len(emits.specs) == 1, timeout=WAIT_MS)
    assert emits.index(0) == [987]
    assert bar.rows[0].slider.value() == 987
    _idle(qtbot, bar)
    assert len(emits.specs) == 1


def test_play_from_990_stops_at_999_and_unchecks(
    qtbot: QtBot, make_bar: Callable[..., SliceBar]
) -> None:
    bar = make_bar(SPEC.with_index(0, 990))
    emits = _record(bar, shown_after_ms=30)  # the grid shows each slice 30 ms later
    row = bar.rows[0]
    assert row.index == 990
    bar.play(True)
    assert _playing(bar)
    assert row.play.isChecked()
    qtbot.waitUntil(lambda: not _playing(bar), timeout=WAIT_MS)
    assert not row.play.isChecked()
    assert emits.index(0) == list(range(991, 1000))  # every step read, none twice
    gaps = [b - a for a, b in zip(emits.times, emits.times[1:], strict=False)]
    assert min(gaps) * 1000 >= PLAY_MIN_MS - 2  # at most one step per PLAY_MIN_MS
    _idle(qtbot, bar)
    assert len(emits.specs) == 9
    # Play again at the last index starts over from 0
    bar.play(True)
    qtbot.waitUntil(lambda: len(emits.specs) >= 11, timeout=WAIT_MS)
    assert emits.index(0)[9:11] == [0, 1]
    bar.play(False)
    assert not _playing(bar)
    assert not row.play.isChecked()


def test_play_waits_for_each_slice_to_be_shown(
    qtbot: QtBot, make_bar: Callable[..., SliceBar]
) -> None:
    bar = make_bar()
    emits = _record(bar)
    bar.play(True)
    assert emits.index(0) == [1]
    qtbot.wait(3 * PLAY_MIN_MS)  # negative check: no step while the slice is not shown
    assert emits.index(0) == [1]
    bar.slice_shown()
    qtbot.waitUntil(lambda: len(emits.specs) == 2, timeout=WAIT_MS)
    assert emits.index(0) == [1, 2]
    bar.play(False)


def test_only_one_slider_plays(qtbot: QtBot, make_bar: Callable[..., SliceBar]) -> None:
    bar = make_bar()
    _record(bar, shown_after_ms=5)
    bar.rows[0].play.setChecked(True)
    bar.rows[1].play.setChecked(True)
    assert not bar.rows[0].play.isChecked()
    assert bar.rows[1].play.isChecked()
    assert _playing(bar)
    bar.rows[1].play.setChecked(False)
    assert not _playing(bar)


# ============================================================================ pickers
def test_dimension_pickers_swap(qtbot: QtBot, make_bar: Callable[..., SliceBar]) -> None:
    bar = make_bar(SPEC.with_index(0, 5))
    emits = _record(bar, shown_after_ms=5)
    picker = bar.picker
    assert picker is not None
    assert picker.columns is not None
    assert [picker.rows.itemText(i) for i in range(5)] == [
        "time (1,000)",
        "a (4)",
        "y (5)",
        "b (6)",
        "x (7)",
    ]
    assert (picker.rows.currentIndex(), picker.columns.currentIndex()) == (2, 4)
    picker.rows.setCurrentIndex(4)  # rows take the columns' dimension: the two swap
    assert (picker.rows.currentIndex(), picker.columns.currentIndex()) == (4, 2)
    assert emits.specs[-1] == SliceSpec(SHAPE, 4, 2, (5, 0, 0, 0, 0))  # sliders keep indices
    assert tuple(bar.rows) == (0, 1, 3)
    _idle(qtbot, bar)
    picker.columns.setCurrentIndex(0)  # columns take time: time loses its slider
    qtbot.waitUntil(lambda: len(emits.specs) == 2, timeout=WAIT_MS)
    assert emits.specs[-1] == SliceSpec(SHAPE, 4, 0, (0, 0, 0, 0, 0))
    assert tuple(bar.rows) == (1, 2, 3)
    assert [r.label for r in bar.rows.values()] == ["a", "y", "b"]
    _idle(qtbot, bar)
    picker.columns.setCurrentIndex(4)  # columns take the rows' dimension: swap back
    qtbot.waitUntil(lambda: len(emits.specs) == 3, timeout=WAIT_MS)
    assert (emits.specs[-1].row_dim, emits.specs[-1].col_dim) == (0, 4)


def test_a_compound_has_no_columns_picker(qtbot: QtBot, make_bar: Callable[..., SliceBar]) -> None:
    spec = SliceSpec.default((1000, 4), compound=True)  # /shapes/compound_2d
    bar = make_bar(spec, ("row", "dim 1"), compound=True)
    emits = _record(bar, shown_after_ms=5)
    assert bar.picker is not None
    assert bar.picker.columns is None
    assert tuple(bar.rows) == (1,)
    assert bar.rows[1].of.text() == "of 0–3"
    bar.picker.rows.setCurrentIndex(1)
    assert emits.specs[-1] == SliceSpec((1000, 4), 1, None, (0, 0))
    assert tuple(bar.rows) == (0,)


# ============================================================================ texts and names
def test_texts_and_accessible_names(qtbot: QtBot, make_bar: Callable[..., SliceBar]) -> None:
    bar = make_bar()
    assert bar.accessibleName() == "Slice controls"
    row = bar.rows[0]
    assert row.name.text() == "time (1,000)"
    assert row.of.text() == "of 0–999"  # 0-based like the rows
    assert row.prev.accessibleName() == "Previous time"
    assert row.slider.accessibleName() == "time"
    assert row.field.accessibleName() == "time index"
    assert row.next.accessibleName() == "Next time"
    assert row.play.accessibleName() == "Play time"
    assert row.prev.autoRepeat()
    assert row.next.autoRepeat()
    assert bar.picker is not None
    assert bar.picker.rows.accessibleName() == "Rows"
    assert bar.picker.columns is not None
    assert bar.picker.columns.accessibleName() == "Columns"
    assert row.slider.accessibleDescription() == ""
    assert row.readout.isHidden()
    row.set_readout("time = 2000-01-01 01:00:00")
    assert row.slider.accessibleDescription() == "time = 2000-01-01 01:00:00"
    assert row.readout.text() == "time = 2000-01-01 01:00:00"
    assert row.readout.isVisible()
    row.set_readout("")
    assert row.readout.isHidden()


def _name_of(widget: QWidget | None) -> str:
    while widget is not None and not widget.accessibleName():
        widget = widget.parentWidget()
    return widget.accessibleName() if widget is not None else ""


def test_tab_order(qtbot: QtBot, make_bar: Callable[..., SliceBar]) -> None:
    bar = make_bar()
    assert bar.picker is not None
    _focus(qtbot, bar.picker.rows)
    expected = ["Rows", "Columns"]
    for label in ("time", "a", "b"):
        expected += [f"Previous {label}", label, f"Next {label}", f"{label} index"]
        expected += [f"Play {label}"]
    seen = []
    for _ in expected:
        widget = QApplication.focusWidget()
        seen.append(_name_of(widget))
        assert widget is not None
        qtbot.keyClick(widget, Qt.Key.Key_Tab)
    assert seen == expected
    assert [_name_of(w) for w in bar.tab_order()] == expected


def test_tab_order_after_the_rows_are_rebuilt(
    qtbot: QtBot, make_bar: Callable[..., SliceBar]
) -> None:
    bar = make_bar()
    assert bar.picker is not None
    bar.picker.rows.setCurrentIndex(0)  # rows take time: a, y and b get sliders
    names = [_name_of(w) for w in bar.tab_order()]
    _focus(qtbot, bar.picker.rows)
    seen = []
    for _ in names:
        widget = QApplication.focusWidget()
        seen.append(_name_of(widget))
        assert widget is not None
        qtbot.keyClick(widget, Qt.Key.Key_Tab)
    assert seen == names
    assert names[2:7] == ["Previous a", "a", "Next a", "a index", "Play a"]


# ============================================================================ set_spec, step
def test_set_spec_shows_without_emitting(qtbot: QtBot, make_bar: Callable[..., SliceBar]) -> None:
    bar = make_bar()
    emits = _record(bar)
    bar.set_spec(SPEC.with_index(0, 500).with_index(3, 2))
    assert bar.rows[0].index == 500
    assert bar.rows[0].slider.value() == 500
    assert bar.rows[3].index == 2
    assert emits.specs == []
    # a pending position is dropped by set_spec
    bar.step(1)
    bar.step(1)  # in flight: pending
    assert emits.index(0) == [501]
    bar.set_spec(SPEC.swapped())
    assert bar.picker is not None
    assert bar.picker.columns is not None
    assert (bar.picker.rows.currentIndex(), bar.picker.columns.currentIndex()) == (4, 2)
    bar.slice_shown()
    _idle(qtbot, bar)
    assert emits.index(0) == [501]
    with pytest.raises(ValueError, match="shape"):
        bar.set_spec(SliceSpec((3, 4, 5), 1, 2, (0, 0, 0)))


def test_step_moves_the_first_slider_and_clamps(
    qtbot: QtBot, make_bar: Callable[..., SliceBar]
) -> None:
    bar = make_bar()
    emits = _record(bar, shown_after_ms=1)
    bar.step(-1)  # at 0 already: nothing
    assert emits.specs == []
    bar.step(5)
    assert emits.index(0) == [5]
    _idle(qtbot, bar)
    qtbot.mouseClick(bar.rows[0].next, Qt.MouseButton.LeftButton)
    qtbot.waitUntil(lambda: len(emits.specs) == 2, timeout=WAIT_MS)
    assert emits.index(0) == [5, 6]
    _idle(qtbot, bar)
    bar.step(10_000)
    qtbot.waitUntil(lambda: len(emits.specs) == 3, timeout=WAIT_MS)
    assert emits.index(0)[-1] == 999


def test_a_bar_without_sliders(qtbot: QtBot, make_bar: Callable[..., SliceBar]) -> None:
    bar = make_bar(SliceSpec((5, 0, 3), 0, 1, (0, 0, 0)), ("a", "b", "c"))  # zero_3d-like
    assert bar.rows == {}
    bar.step(1)
    bar.play(True)
    assert not _playing(bar)
    with pytest.raises(ValueError, match="labels"):
        SliceBar(SPEC, ("a",), bar._theme, compound=False)


# ============================================================================ long dimensions
@pytest.mark.parametrize("size", [2**31, 10**10, 2**63 - 1])
def test_a_long_dimension_maps_exactly_through_the_slider_steps(
    qtbot: QtBot, make_bar: Callable[..., SliceBar], size: int
) -> None:
    spec = SliceSpec((size, 10, 20), 1, 2, (0, 0, 0))
    bar = make_bar(spec, ("t", "lat", "lon"))
    emits = _record(bar, shown_after_ms=1)
    row = bar.rows[0]
    assert row.large
    assert row.slider.maximum() == SLIDER_STEPS_MAX  # no Qt int holds an index (rule 0.12)
    assert isinstance(row.field, QLineEdit)
    assert row.of.text() == f"of 0–{size - 1:,}"
    row.slider.setValue(SLIDER_STEPS_MAX)  # the end of the track is the last index exactly
    assert emits.specs[-1].index[0] == size - 1
    assert row.field.text() == f"{size - 1:,}"
    _idle(qtbot, bar)
    row.slider.setValue(SLIDER_STEPS_MAX // 2)
    qtbot.waitUntil(lambda: len(emits.specs) == 2, timeout=WAIT_MS)
    middle = div_round((SLIDER_STEPS_MAX // 2) * (size - 1), SLIDER_STEPS_MAX)
    assert emits.specs[-1].index[0] == middle
    assert row.slider.value() == SLIDER_STEPS_MAX // 2  # no snap back
    _idle(qtbot, bar)
    row.slider.setValue(0)
    qtbot.waitUntil(lambda: len(emits.specs) == 3, timeout=WAIT_MS)
    assert emits.specs[-1].index[0] == 0
    assert all(isinstance(s.index[0], int) for s in emits.specs)


def test_a_long_dimension_field_and_keys(qtbot: QtBot, make_bar: Callable[..., SliceBar]) -> None:
    size = 2**31
    bar = make_bar(SliceSpec((size, 10, 20), 1, 2, (0, 0, 0)), ("t", "lat", "lon"))
    emits = _record(bar, shown_after_ms=1)
    row = bar.rows[0]
    line = row.field
    assert isinstance(line, QLineEdit)
    _focus(qtbot, line)
    line.selectAll()
    qtbot.keyClicks(line, "1e9")
    assert emits.specs == []
    qtbot.keyClick(line, Qt.Key.Key_Return)
    assert emits.index(0) == [10**9]
    assert line.text() == "1,000,000,000"
    assert row.slider.value() == div_round(10**9 * SLIDER_STEPS_MAX, size - 1)
    _idle(qtbot, bar)
    # the slider's arrow keys step one index, not one of its 2**30 steps
    _focus(qtbot, row.slider)
    qtbot.keyClick(row.slider, Qt.Key.Key_Right)
    qtbot.waitUntil(lambda: len(emits.specs) == 2, timeout=WAIT_MS)
    assert emits.index(0) == [10**9, 10**9 + 1]
    _idle(qtbot, bar)
    qtbot.keyClick(row.slider, Qt.Key.Key_Left)
    qtbot.waitUntil(lambda: len(emits.specs) == 3, timeout=WAIT_MS)
    assert emits.index(0)[-1] == 10**9
    _idle(qtbot, bar)
    # text that names no index: the error is shown and nothing is asked
    _focus(qtbot, line)
    line.selectAll()
    qtbot.keyClicks(line, "1.5")
    qtbot.keyClick(line, Qt.Key.Key_Return)
    assert row.field_error() == "Index numbers are whole numbers; '1.5' is not."
    assert line.accessibleDescription() == row.field_error()
    assert len(emits.specs) == 3
    # ... and leaving the field shows the index again
    _focus(qtbot, row.slider)
    assert line.text() == "1,000,000,000"
    assert row.field_error() is None
    # "-1" is the last index, "50%" the middle
    _focus(qtbot, line)
    line.selectAll()
    qtbot.keyClicks(line, "-1")
    qtbot.keyClick(line, Qt.Key.Key_Return)
    assert emits.index(0)[-1] == size - 1


def test_slice_row_refuses_an_empty_dimension(icons_theme: IconsTheme) -> None:
    with pytest.raises(ValueError, match="at least 1"):
        SliceRow(0, "t", 0, icons_theme.theme)


def test_slider_keeps_qt_ints_for_short_dimensions(
    qtbot: QtBot, make_bar: Callable[..., SliceBar]
) -> None:
    size = 2**31 - 1  # the longest dimension a QSpinBox and a QSlider hold
    bar = make_bar(SliceSpec((size, 10, 20), 1, 2, (0, 0, 0)), ("t", "lat", "lon"))
    row = bar.rows[0]
    assert not row.large
    assert isinstance(row.field, QSpinBox)
    assert row.field.maximum() == size - 1
    assert isinstance(row.slider, QSlider)
    assert row.slider.maximum() == size - 1
    assert SLICE_MIN_SPACING_MS == 50


def test_play_on_a_one_index_dimension_stops_at_once(
    qtbot: QtBot, make_bar: Callable[..., SliceBar]
) -> None:
    bar = make_bar(SliceSpec((1, 5, 6), 1, 2, (0, 0, 0)), ("t", "y", "x"))
    emits = _record(bar, shown_after_ms=1)
    row = bar.rows[0]
    assert row.of.text() == "of 0–0"
    bar.play(True)
    assert not _playing(bar)
    assert not row.play.isChecked()
    assert emits.specs == []


def test_labels_are_shown_safely(qtbot: QtBot, make_bar: Callable[..., SliceBar]) -> None:
    labels = ("t\x00ime\udcff", "y", "z" * 500)
    bar = make_bar(SliceSpec((3, 4, 5), 1, 2, (0, 0, 0)), labels)
    row = bar.rows[0]
    assert row.slider.accessibleName() == "t\\x00ime\\xff"  # escaped, as names elsewhere
    assert row.play.accessibleName() == "Play t\\x00ime\\xff"
    assert bar.picker is not None
    assert bar.picker.rows.itemText(0) == "t\\x00ime\\xff (3)"
    assert len(bar.picker.rows.itemText(2)) < 80  # a long label is shortened in the middle
