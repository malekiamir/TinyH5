"""Memory gauge: label, colours per state, tooltip per account, focus ring, popup (4.12, 8.2)."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence

import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QImage
from PySide6.QtWidgets import QHBoxLayout, QTableWidget, QTableWidgetItem, QWidget
from pytestqt.qtbot import QtBot

from tests.ui.conftest import IconsTheme
from tinyh5.core.budget import ACCOUNTS, AccountSnapshot, BudgetSnapshot, MemoryBudget
from tinyh5.core.util import GiB, MiB
from tinyh5.ui.theme.tokens import Space
from tinyh5.ui.widgets.gauge import (
    BAR_HEIGHT,
    BAR_WIDTH,
    MemoryGauge,
    account_label,
    gauge_label,
    gauge_level,
    gauge_tooltip,
)

pytestmark = pytest.mark.gui

#: Benign warnings of the offscreen platform plugin whenever a ``Qt.Popup`` window opens (the
#: popups here and the breadcrumb's QMenu); cocoa, Windows and xcb support these calls.
OFFSCREEN_POPUP_WARNINGS = (
    r"This plugin does not support raise\(\)",
    r"This plugin does not support grabbing the (keyboard|mouse)",
)
popup_warnings = pytest.mark.qt_log_ignore(*OFFSCREEN_POPUP_WARNINGS)


# ---------------------------------------------------------------------------------------------
# helpers shared with the other chrome tests
# ---------------------------------------------------------------------------------------------
def _luminance(color: QColor) -> float:
    def channel(v: float) -> float:
        return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4

    return (
        0.2126 * channel(color.redF())
        + 0.7152 * channel(color.greenF())
        + 0.0722 * channel(color.blueF())
    )


def contrast(a: QColor, b: QColor) -> float:
    la, lb = sorted((_luminance(a), _luminance(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


def ring_pixels(without: QImage, with_focus: QImage, background: str) -> int:
    """Pixels that differ between the two grabs and reach 3:1 against ``background`` (the
    focus-ring check of 8.2 / H5)."""
    assert without.size() == with_focus.size()
    bg = QColor(background)
    count = 0
    for y in range(with_focus.height()):
        for x in range(with_focus.width()):
            a, b = without.pixelColor(x, y), with_focus.pixelColor(x, y)
            if a != b and contrast(b, bg) >= 3.0:
                count += 1
    return count


def focus_in_window(qtbot: QtBot, widget: QWidget) -> None:
    """Activate ``widget``'s window and give ``widget`` keyboard focus (Tab reason)."""
    window = widget.window()
    window.show()
    window.activateWindow()
    qtbot.waitUntil(window.isActiveWindow, timeout=10_000)
    widget.setFocus(Qt.FocusReason.TabFocusReason)
    qtbot.waitUntil(widget.hasFocus, timeout=10_000)


def grabs_without_and_with_focus(qtbot: QtBot, widget: QWidget) -> tuple[QImage, QImage]:
    """Grabs of ``widget`` unfocused, then focused (its window active in both)."""
    focus_in_window(qtbot, widget)  # activation may give it focus by itself: take it away
    widget.clearFocus()
    qtbot.waitUntil(lambda: not widget.hasFocus(), timeout=10_000)
    without = widget.grab().toImage()
    widget.setFocus(Qt.FocusReason.TabFocusReason)
    qtbot.waitUntil(widget.hasFocus, timeout=10_000)
    return without, widget.grab().toImage()


def snapshot(
    used: Mapping[str, int], *, total: int = 2 * GiB, over: Sequence[str] = ()
) -> BudgetSnapshot:
    """A snapshot with the default account shares of ``total`` (all limits 0 when 0)."""
    limits = (
        {a.name: a.limit for a in MemoryBudget(total).snapshot().accounts}
        if total
        else dict.fromkeys(ACCOUNTS, 0)
    )
    accounts = tuple(
        AccountSnapshot(name, limits[name], used.get(name, 0), used.get(name, 0))
        for name in ACCOUNTS
    )
    return BudgetSnapshot(total, sum(used.values()), accounts, tuple(over))


def cell(table: QTableWidget, row: int, column: int) -> QTableWidgetItem:
    item = table.item(row, column)
    assert item is not None, (row, column)
    return item


def _host(qtbot: QtBot, widget: QWidget) -> QWidget:
    host = QWidget()
    qtbot.addWidget(host)
    layout = QHBoxLayout(host)
    layout.setContentsMargins(Space.S1, Space.S1, Space.S1, Space.S1)
    layout.addWidget(widget)
    layout.addStretch(1)
    host.resize(400, 60)
    host.show()
    return host


@pytest.fixture
def gauge(qtbot: QtBot, icons_theme: IconsTheme) -> Iterator[MemoryGauge]:
    g = MemoryGauge(icons_theme.theme, icons_theme.icons)
    host = _host(qtbot, g)  # kept alive for the test: it owns the gauge
    yield g
    host.close()


# ---------------------------------------------------------------------------------------------
# pure formatting
# ---------------------------------------------------------------------------------------------
def test_label_level_and_tooltip_text() -> None:
    snap = snapshot({"block_cache": 12 * MiB, "decoded_strings": 300 * MiB})
    assert gauge_label(snap) == "312 MB / 2.0 GB"
    assert gauge_level(snap) == "normal"
    tooltip = gauge_tooltip(snap).splitlines()
    assert tooltip[0] == "Memory used: 312 MB / 2.0 GB"
    assert "block cache 12.0 MB of 819 MB" in tooltip  # fmt_bytes: one decimal below 100
    assert len(tooltip) == 1 + len(ACCOUNTS)
    assert {account_label(a) for a in ACCOUNTS} == {
        "block cache",
        "HDF5 caches",
        "read scratch",
        "plot buffers",
        "decoded strings",
        "worker",
    }
    assert account_label("new_account") == "new account"
    over = snapshot({"decoded_strings": 200 * MiB}, over=("decoded_strings",))
    assert gauge_level(over) == "error"
    assert "decoded strings 200 MB of 102 MB (over limit)" in gauge_tooltip(over)
    full = snapshot({"block_cache": int(1.9 * GiB)})
    assert gauge_level(full) == "warning"
    at_90 = snapshot({"block_cache": int(0.9 * 2 * GiB)})
    assert gauge_level(at_90) == "normal"  # "above 90 %"
    total_over = snapshot({"block_cache": 3 * GiB}, over=("block_cache", "total"))
    assert "The total budget is exceeded." in gauge_tooltip(total_over)
    zero = snapshot({}, total=0)
    assert gauge_level(zero) == "normal"
    assert gauge_label(zero) == "0 B / 0 B"


# ---------------------------------------------------------------------------------------------
# widget
# ---------------------------------------------------------------------------------------------
def _pixel(gauge: MemoryGauge, x: int) -> str:
    image = gauge.grab().toImage()
    bar = gauge.bar_rect()
    return image.pixelColor(x, bar.top() + BAR_HEIGHT // 2).name()


def test_gauge_colours_per_state(gauge: MemoryGauge, icons_theme: IconsTheme) -> None:
    tokens = icons_theme.theme.tokens
    gauge.set_snapshot(snapshot({"block_cache": 312 * MiB}))  # 15 %: 15 px of fill
    bar = gauge.bar_rect()
    assert bar.width() == BAR_WIDTH
    assert bar.height() == BAR_HEIGHT
    assert gauge.label_text() == "312 MB / 2.0 GB"
    assert gauge.level() == "normal"
    assert _pixel(gauge, bar.left() + 8) == tokens.accent
    assert _pixel(gauge, bar.right() - 8) == tokens.border  # the track

    gauge.set_snapshot(snapshot({"block_cache": int(1.9 * GiB)}))  # above 90 %
    assert gauge.level() == "warning"
    assert _pixel(gauge, bar.left() + BAR_WIDTH // 2) == tokens.warning
    assert gauge.accessibleDescription() == "1.9 GB / 2.0 GB, almost full"

    gauge.set_snapshot(snapshot({"decoded_strings": 200 * MiB}, over=("decoded_strings",)))
    assert gauge.level() == "error"
    assert _pixel(gauge, bar.left() + 4) == tokens.error
    assert gauge.accessibleDescription() == "200 MB / 2.0 GB, over limit"
    # colour is not the only cue: the error icon is painted before the bar
    image = gauge.grab().toImage()
    icon_colors = {
        image.pixelColor(x, y).name()
        for x in range(Space.HALF, Space.HALF + Space.ICON)
        for y in range(image.height())
    }
    assert tokens.error in icon_colors

    gauge.set_snapshot(snapshot({"block_cache": 4 * GiB}, over=("total",)))  # clamped at 100 %
    assert _pixel(gauge, bar.right() - 6) == tokens.error


def test_label_width_is_stable_while_numbers_change(gauge: MemoryGauge) -> None:
    gauge.set_snapshot(snapshot({"block_cache": 1 * MiB}))
    width = gauge.sizeHint().width()
    for used in (12 * MiB, 312 * MiB, 1000 * MiB, int(1.5 * GiB)):
        gauge.set_snapshot(snapshot({"block_cache": used}))
        assert gauge.sizeHint().width() == width


def test_accessible_name_description_and_tooltip(gauge: MemoryGauge) -> None:
    assert gauge.accessibleName() == "Memory used"
    assert gauge.focusPolicy() == Qt.FocusPolicy.StrongFocus
    snap = snapshot({"block_cache": 12 * MiB, "decoded_strings": 300 * MiB})
    gauge.set_snapshot(snap)
    assert gauge.accessibleDescription() == "312 MB / 2.0 GB"
    assert gauge.toolTip() == gauge_tooltip(snap)
    assert gauge.snapshot() is snap


def test_gauge_paints_a_focus_ring(
    qtbot: QtBot, gauge: MemoryGauge, icons_theme: IconsTheme
) -> None:
    gauge.set_snapshot(snapshot({"block_cache": 312 * MiB}))
    without, with_focus = grabs_without_and_with_focus(qtbot, gauge)
    assert ring_pixels(without, with_focus, icons_theme.theme.tokens.window) >= 20
    corner = with_focus.pixelColor(gauge.width() // 2, 0)
    assert corner.name() == icons_theme.theme.tokens.focus_ring


@popup_warnings
def test_popup_opens_on_enter_and_click_and_updates_live(
    qtbot: QtBot, gauge: MemoryGauge, icons_theme: IconsTheme
) -> None:
    gauge.set_snapshot(snapshot({"block_cache": 12 * MiB}))
    focus_in_window(qtbot, gauge)
    qtbot.keyClick(gauge, Qt.Key.Key_Return)
    popup = gauge.details_popup()
    assert popup is not None
    qtbot.waitUntil(popup.isVisible, timeout=5_000)
    table = popup.table()
    headers = []
    for c in range(table.columnCount()):
        header = table.horizontalHeaderItem(c)
        assert header is not None
        headers.append(header.text())
    assert headers == ["Account", "Used", "Limit", "Peak"]
    assert table.rowCount() == len(ACCOUNTS) + 1
    assert cell(table, 0, 0).text() == "block cache"
    assert cell(table, 0, 1).text() == "12.0 MB"
    assert cell(table, 0, 2).text() == "819 MB"
    assert cell(table, 0, 3).text() == "12.0 MB"
    assert cell(table, len(ACCOUNTS), 0).text() == "Total"
    assert cell(table, len(ACCOUNTS), 2).text() == "2.0 GB"
    assert table.alternatingRowColors()
    assert table.accessibleName() == "Memory accounts"

    over = snapshot({"decoded_strings": 200 * MiB}, over=("decoded_strings",))
    gauge.set_snapshot(over)  # live while open
    row = list(ACCOUNTS).index("decoded_strings")
    assert cell(table, row, 0).text() == "decoded strings (over limit)"
    assert cell(table, row, 1).foreground().color().name() == icons_theme.theme.tokens.error

    qtbot.keyClick(table, Qt.Key.Key_Escape)
    qtbot.waitUntil(lambda: not popup.isVisible(), timeout=5_000)

    qtbot.mouseClick(gauge, Qt.MouseButton.LeftButton)
    qtbot.waitUntil(popup.isVisible, timeout=5_000)
    popup.close()
    qtbot.keyClick(gauge, Qt.Key.Key_Space)
    qtbot.waitUntil(popup.isVisible, timeout=5_000)
    popup.close()


@popup_warnings
def test_empty_and_zero_snapshots_paint(gauge: MemoryGauge) -> None:
    image = gauge.grab().toImage()  # no snapshot yet
    assert not image.isNull()
    assert gauge.label_text() == "–"
    gauge.show_details()  # a popup without a snapshot is empty, not an error
    popup = gauge.details_popup()
    assert popup is not None
    popup.close()
    gauge.set_snapshot(snapshot({}, total=0))
    assert not gauge.grab().toImage().isNull()
