"""Designed states: the delayed loading page, error presentation (Details, Copy, actions),
empty state, skeletons and banners (contract 4.11, 8.2)."""

from __future__ import annotations

import time
from collections.abc import Iterator
from dataclasses import dataclass, replace

import pytest
import shiboken6
from PySide6.QtCore import QEvent, QPoint, QRect, Qt
from PySide6.QtGui import (
    QAction,
    QColor,
    QGuiApplication,
    QImage,
    QKeyEvent,
    QPainter,
    QPalette,
    QRegion,
)
from PySide6.QtWidgets import QApplication, QLabel, QToolTip, QVBoxLayout, QWidget
from pytestqt.qtbot import QtBot

from tinyh5.services.errorinfo import plain_error
from tinyh5.ui.theme.icons import IconSet
from tinyh5.ui.theme.manager import ThemeManager
from tinyh5.ui.theme.tokens import DARK, LIGHT, Space
from tinyh5.ui.widgets import states
from tinyh5.ui.widgets.banner import Banner, banner_colors
from tinyh5.ui.widgets.skeleton import BAR_HEIGHT, SkeletonRows, bar_rect, paint_skeleton_bar
from tinyh5.ui.widgets.states import (
    LOADING_DELAY_MS,
    EmptyState,
    ErrorState,
    IconLabel,
    LoadingState,
    PresentationLike,
    StatePage,
    StatePane,
)

pytestmark = pytest.mark.gui


@dataclass(frozen=True, slots=True)
class FakePresentation:
    """The attributes of ``tinyh5.ui.errors.Presentation`` (W2-D) that ErrorState reads."""

    title: str
    message: str
    hint: str | None
    severity: str
    icon: str
    actions: tuple[tuple[str, str], ...]
    details: str
    copy_text: str


def _presentation(**changes: object) -> FakePresentation:
    info = plain_error(
        "FileChangedError",
        "The file changed on disk while it was open.",
        hint="Use Refresh to read the file again.",
        detail="mtime 1 -> 2",
    )
    base = FakePresentation(
        title="Cannot read '/dtypes'",
        message=info.user_message,
        hint=info.hint,
        severity="warning",
        icon="warning",
        actions=(("refresh", "Refresh File"), ("close", "Close File")),
        details=info.technical or info.detail,
        copy_text=info.full_text(),
    )
    return replace(base, **changes)  # type: ignore[arg-type]


@pytest.fixture
def theme(qapp: QApplication) -> Iterator[ThemeManager]:
    old_style, old_palette = qapp.style().name(), QPalette(qapp.palette())
    old_tooltip = QPalette(QToolTip.palette())
    mgr = ThemeManager(qapp, IconSet(), preference="light")
    yield mgr
    QApplication.styleHints().colorSchemeChanged.disconnect(mgr.on_os_scheme)
    QGuiApplication.styleHints().unsetColorScheme()
    qapp.setStyle(old_style)
    qapp.setPalette(old_palette)
    QToolTip.setPalette(old_tooltip)


@pytest.fixture
def page(qtbot: QtBot, theme: ThemeManager) -> StatePage:
    content = QLabel("content")
    empty = EmptyState("file", "No files open", "Open a file to browse it.", icons=theme.icons)
    p = StatePage(content, icons=theme.icons, theme=theme, empty=empty)
    qtbot.addWidget(p)
    p.resize(400, 300)
    p.show()
    return p


def _render_transparent(widget: QWidget) -> QImage:
    """``widget`` painted on a transparent 2x image, without any background."""
    img = QImage(widget.size() * 2, QImage.Format.Format_ARGB32_Premultiplied)
    img.setDevicePixelRatio(2.0)
    img.fill(Qt.GlobalColor.transparent)
    widget.render(img, QPoint(), QRegion(), QWidget.RenderFlag(0))
    return img


# -- StatePage ----------------------------------------------------------------------------------
def test_presentation_protocol_is_satisfied() -> None:
    p: PresentationLike = _presentation()
    assert p.title


def test_starts_on_content(page: StatePage) -> None:
    assert page.state() == "content"
    assert page.currentWidget() is page.content
    assert not page.loading_pending()


def test_loading_appears_only_after_delay(qtbot: QtBot, page: StatePage) -> None:
    seen: list[str] = []
    page.stateChanged.connect(seen.append)
    t0 = time.perf_counter()
    page.show_loading()
    assert page.state() == "content"
    assert page.currentWidget() is page.content
    assert page.loading_pending()
    qtbot.waitUntil(lambda: page.state() == "loading", timeout=10_000)
    elapsed_ms = (time.perf_counter() - t0) * 1000
    assert elapsed_ms >= LOADING_DELAY_MS - 1  # a precise timer: never early
    assert page.currentWidget() is page.loading_state
    assert seen == ["loading"]
    page.show_loading()  # already loading: nothing restarts
    assert not page.loading_pending()
    assert page.state() == "loading"


def test_fast_answer_never_shows_loading(qtbot: QtBot, page: StatePage) -> None:
    page.show_empty()
    page.show_loading()
    assert page.loading_pending()
    page.show_content()  # the answer arrived within the delay
    assert not page.loading_pending()  # the timer is stopped: loading can no longer appear
    assert page.state() == "content"


def test_pending_loading_keeps_previous_page(page: StatePage) -> None:
    page.show_error(_presentation())
    page.show_loading()
    assert page.state() == "error"
    assert page.currentWidget() is page.error_state
    page.show_error(_presentation(title="Other"))
    assert not page.loading_pending()
    assert page.error_state.title() == "Other"


def test_loading_delay_is_read_at_call_time(
    qtbot: QtBot, page: StatePage, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(states, "LOADING_DELAY_MS", 1)
    page.show_loading()
    qtbot.waitUntil(lambda: page.state() == "loading", timeout=10_000)


def test_empty_page(page: StatePage) -> None:
    page.show_empty()
    assert page.state() == "empty"
    assert page.empty_state.title() == "No files open"
    assert page.empty_state.message() == "Open a file to browse it."
    assert page.empty_state.accessibleName() == "No files open"


def test_default_pages(qtbot: QtBot, theme: ThemeManager) -> None:
    p = StatePage(QLabel("x"), icons=theme.icons, theme=theme)
    qtbot.addWidget(p)
    assert isinstance(p.empty_state, EmptyState)
    assert isinstance(p.loading_state, LoadingState)
    assert p.count() == 4


def test_error_page_actions_reach_the_page(qtbot: QtBot, page: StatePage) -> None:
    page.show_error(_presentation())
    assert page.state() == "error"
    buttons = page.error_state.action_buttons()
    assert [b.text() for b in buttons] == ["Refresh File", "Close File"]
    with qtbot.waitSignal(page.actionTriggered, timeout=10_000) as blocker:
        qtbot.mouseClick(buttons[1], Qt.MouseButton.LeftButton)
    assert blocker.args == ["close"]


# -- ErrorState ---------------------------------------------------------------------------------
@pytest.fixture
def error_state(qtbot: QtBot, theme: ThemeManager) -> ErrorState:
    e = ErrorState(icons=theme.icons, theme=theme)
    qtbot.addWidget(e)
    e.resize(420, 360)
    e.show()
    return e


def test_error_state_texts(error_state: ErrorState) -> None:
    p = _presentation()
    error_state.set_presentation(p)
    assert error_state.presentation() is p
    assert error_state.title() == p.title
    assert error_state.message() == p.message
    assert error_state.hint() == p.hint
    assert error_state.accessibleName() == p.title
    error_state.set_presentation(_presentation(hint=None, message=""))
    assert error_state.hint() == ""


def test_details_toggle(qtbot: QtBot, error_state: ErrorState) -> None:
    p = _presentation(details="Traceback (most recent call last):\n  ...\nFileChangedError")
    error_state.set_presentation(p)
    details = error_state.details_widget()
    assert details.accessibleName() == "Error details"
    assert details.isReadOnly()
    assert not error_state.details_visible()  # collapsed
    assert details.toPlainText() == p.details
    qtbot.mouseClick(error_state.details_button(), Qt.MouseButton.LeftButton)
    assert error_state.details_visible()
    assert details.isVisible()
    qtbot.mouseClick(error_state.details_button(), Qt.MouseButton.LeftButton)
    assert not error_state.details_visible()
    error_state.set_details_visible(True)
    error_state.set_presentation(_presentation())  # a new error starts collapsed again
    assert not error_state.details_visible()


def test_copy_puts_full_text_on_the_clipboard(qtbot: QtBot, error_state: ErrorState) -> None:
    info = plain_error("WorkerCrashed", "The background worker stopped unexpectedly.")
    p = _presentation(copy_text=info.full_text())
    error_state.set_presentation(p)
    clipboard = QGuiApplication.clipboard()
    clipboard.clear()
    qtbot.mouseClick(error_state.copy_button(), Qt.MouseButton.LeftButton)
    assert clipboard.text() == info.full_text()
    assert "The background worker stopped unexpectedly." in clipboard.text()


def test_copy_details_action_is_the_copy_button(qtbot: QtBot, error_state: ErrorState) -> None:
    p = _presentation(actions=(("copy_details", "Copy Details"),), copy_text="all the text")
    error_state.set_presentation(p)
    assert error_state.action_buttons() == []
    assert error_state.copy_button().text() == "Copy Details"
    with qtbot.waitSignal(error_state.actionTriggered, timeout=10_000) as blocker:
        qtbot.mouseClick(error_state.copy_button(), Qt.MouseButton.LeftButton)
    assert blocker.args == ["copy_details"]
    assert QGuiApplication.clipboard().text() == "all the text"
    error_state.set_presentation(_presentation())
    assert error_state.copy_button().text() == "Copy"


def test_new_presentation_replaces_buttons(qtbot: QtBot, error_state: ErrorState) -> None:
    error_state.set_presentation(_presentation())
    old = error_state.action_buttons()
    error_state.set_presentation(_presentation(actions=(("retry", "Retry"),)))
    assert [b.text() for b in error_state.action_buttons()] == ["Retry"]
    assert all(b.isHidden() for b in old)
    fired: list[str] = []
    error_state.actionTriggered.connect(fired.append)
    qtbot.mouseClick(error_state.action_buttons()[0], Qt.MouseButton.LeftButton)
    assert fired == ["retry"]


def test_error_icon_follows_severity_and_theme(
    qtbot: QtBot, theme: ThemeManager, error_state: ErrorState
) -> None:
    error_state.set_presentation(_presentation(severity="error", icon="error"))
    icon = error_state.findChild(IconLabel)
    assert icon is not None
    assert (icon.icon_name(), icon.color()) == ("error", LIGHT.error)
    error_state.set_presentation(_presentation(severity="warning", icon="no_such_icon"))
    assert (icon.icon_name(), icon.color()) == ("warning", LIGHT.warning)
    theme.set_preference("dark")
    assert icon.color() == DARK.warning
    img = _render_transparent(icon)
    solid = {
        img.pixelColor(x, y).name()
        for x in range(img.width())
        for y in range(img.height())
        if img.pixelColor(x, y).alpha() == 255
    }
    assert solid == {DARK.warning}


def test_long_unicode_and_empty_texts(error_state: ErrorState) -> None:
    long = "données 数据 " * 400
    error_state.set_presentation(
        _presentation(title="", message=long, hint="", details="", copy_text="")
    )
    assert error_state.message() == long
    assert error_state.details_button().isHidden()  # nothing to show
    error_state.copy()
    assert QGuiApplication.clipboard().text() == ""


def test_buttons_wrap_in_a_narrow_pane(qtbot: QtBot, theme: ThemeManager) -> None:
    """A failed open has four buttons (Close, Try Again, Details, Copy): in one row they need
    about 400 px, wider than the 320 px Inspector, which then scrolled sideways with Copy out of
    view. They wrap onto more rows instead, inside the state's width."""
    e = ErrorState(icons=theme.icons, theme=theme)
    qtbot.addWidget(e)
    e.set_presentation(_presentation(actions=(("remove", "Close"), ("retry", "Try Again"))))
    assert e.minimumSizeHint().width() <= 260  # the main window's INSPECTOR_MIN_WIDTH
    e.resize(260, 400)
    e.show()
    qtbot.waitExposed(e)
    buttons = [*e.action_buttons(), e.details_button(), e.copy_button()]
    qtbot.waitUntil(lambda: all(e.rect().contains(b.geometry()) for b in buttons), timeout=2000)
    for button in buttons:  # each one whole and inside: none is squeezed below its text
        assert button.width() >= button.sizeHint().width()
    assert len({b.y() for b in buttons}) > 1  # wrapped
    e.resize(900, 400)  # wide: one row again, in order
    qtbot.waitUntil(lambda: len({b.y() for b in buttons}) == 1, timeout=2000)
    assert [b.x() for b in buttons] == sorted(b.x() for b in buttons)


def test_long_names_wrap_inside_a_narrow_pane(qtbot: QtBot, theme: ThemeManager) -> None:
    """A quoted file name of 25 characters in a failed open's title and message made the error
    291 px wide, so the default 320 px Inspector (16 px margins) scrolled sideways (M5b wave 3
    gate). Long runs and paths get break opportunities in the labels; the texts the state gives
    back, its accessible texts and Copy keep them as given."""
    name = "'bad_truncated_noopen.h5'"
    title, message = f"Cannot open {name}", f"{name} is damaged or truncated."
    hint = "/a_rather_long_group_name/another_long_dataset_name"
    e = ErrorState(icons=theme.icons, theme=theme)
    qtbot.addWidget(e)
    e.set_presentation(
        _presentation(
            title=title,
            message=message,
            hint=hint,
            actions=(("remove", "Close"), ("retry", "Try Again")),
            copy_text=f"{title}\n{message}",
        )
    )
    assert (e.title(), e.message(), e.hint()) == (title, message, hint)
    assert e.accessibleName() == title
    assert e.accessibleDescription() == f"{message} {hint}"
    shown = [lab.text() for lab in e.findChildren(QLabel) if lab.text()]
    assert all(t.replace("\u200b", "") in (title, message, hint) for t in shown), shown
    assert all("\u200b" in t for t in shown), shown  # every one has a break opportunity
    assert e.minimumSizeHint().width() <= 320 - 2 * Space.S2  # the Inspector's content width
    e.copy()
    assert QGuiApplication.clipboard().text() == f"{title}\n{message}"
    # a selection copied with Ctrl+C (Cmd+C) has no break opportunity either
    label = next(lab for lab in e.findChildren(QLabel) if lab.text().startswith("Cannot open"))
    label.setSelection(0, len(label.text()))
    assert "\u200b" in label.selectedText()
    QApplication.sendEvent(
        label,
        QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_C, Qt.KeyboardModifier.ControlModifier, "c"),
    )
    assert QGuiApplication.clipboard().text() == title
    assert states.wrappable("short") == "short"
    assert states.wrappable("a/b") == "a/\u200bb"
    assert states.wrappable("x" * 25) == "x" * 12 + "\u200b" + "x" * 12 + "\u200b" + "x"


def test_a_hidden_page_does_not_set_the_height_of_the_next(
    qtbot: QtBot, theme: ThemeManager
) -> None:
    """``QStackedLayout.heightForWidth`` takes the largest page, hidden or not: once a tall
    error had been shown, every later short content kept the error's height (the Inspector's
    Overview rows then started far down). Hidden ``StatePane``s report no height-for-width."""
    from tinyh5.ui.inspector.overview import fit_to_current

    holder = QWidget()
    qtbot.addWidget(holder)
    label = QLabel("one short line")
    label.setWordWrap(True)
    content = StatePane()  # a page with a layout, as the Inspector's sections have
    QVBoxLayout(content).addWidget(label)
    page = StatePage(content, icons=theme.icons, theme=theme)
    fit_to_current(page)
    layout = QVBoxLayout(holder)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.addWidget(page)
    layout.addStretch(1)
    holder.resize(300, 900)
    holder.show()
    qtbot.waitExposed(holder)
    short = content.heightForWidth(300)
    qtbot.waitUntil(lambda: page.height() == short, timeout=2000)
    page.show_error(_presentation(message="a long message " * 40))
    qtbot.waitUntil(lambda: page.height() > 4 * short, timeout=2000)
    page.error_state.set_details_visible(True)
    page.show_content()
    qtbot.waitUntil(lambda: page.height() == short, timeout=2000)
    page.show_empty()
    page.show_content()
    qtbot.waitUntil(lambda: page.height() == short, timeout=2000)
    label.setText("a long content line " * 60)  # and the other way: tall content, short error
    qtbot.waitUntil(lambda: page.height() > 4 * short, timeout=2000)
    page.show_error(_presentation(message="short", hint=None, details=""))
    error_height = page.error_state.heightForWidth(300)
    qtbot.waitUntil(lambda: page.height() == error_height, timeout=2000)


# -- EmptyState, LoadingState, skeletons --------------------------------------------------------
def test_empty_state_action(qtbot: QtBot, theme: ThemeManager) -> None:
    action = QAction("Open File...")
    fired: list[bool] = []
    action.triggered.connect(lambda: fired.append(True))
    e = EmptyState("inbox", "Files you open appear here.", icons=theme.icons, action=action)
    qtbot.addWidget(e)
    e.show()
    button = e.button()
    assert button is not None
    assert button.text() == "Open File..."
    qtbot.mouseClick(button, Qt.MouseButton.LeftButton)
    assert fired == [True]
    action.setEnabled(False)
    assert not button.isEnabled()
    action.setText("Open...")
    assert button.text() == "Open..."
    e.set_text("Other", "")
    assert e.title() == "Other"
    assert e.message() == ""
    e.set_icon("file")
    with pytest.raises(KeyError):
        e.set_icon("no_such_icon")


def test_empty_state_survives_deleted_action(qtbot: QtBot, theme: ThemeManager) -> None:
    owner = QWidget()
    action = QAction("Open File...", owner)
    e = EmptyState("inbox", "Nothing here", icons=theme.icons, action=action)
    qtbot.addWidget(e)
    e.show()
    button = e.button()
    assert button is not None
    owner.deleteLater()
    qtbot.waitUntil(lambda: not shiboken6.isValid(action), timeout=10_000)
    qtbot.mouseClick(button, Qt.MouseButton.LeftButton)  # no RuntimeError, nothing happens


def test_loading_state_paints_skeletons(qtbot: QtBot, theme: ThemeManager) -> None:
    loading = LoadingState(rows=4, theme=theme)
    qtbot.addWidget(loading)
    loading.resize(300, 200)
    loading.show()
    assert loading.accessibleName() == "Loading"
    sk = loading.skeleton
    assert sk.rows() == 4
    assert sk.height() == 4 * Space.ROW
    img = sk.grab().toImage()
    main, detail = sk.row_bars(0)
    dpr = img.devicePixelRatio()
    centre = main.center()
    assert img.pixelColor(int(centre.x() * dpr), int(centre.y() * dpr)).name() == LIGHT.skeleton
    centre = detail.center()
    assert img.pixelColor(int(centre.x() * dpr), int(centre.y() * dpr)).name() == LIGHT.skeleton
    theme.set_preference("dark")
    img = sk.grab().toImage()
    centre = main.center()
    assert img.pixelColor(int(centre.x() * dpr), int(centre.y() * dpr)).name() == DARK.skeleton


def test_skeleton_geometry_is_fixed(qtbot: QtBot, theme: ThemeManager) -> None:
    sk = SkeletonRows(6, theme=theme)
    qtbot.addWidget(sk)
    sk.resize(320, sk.height())
    first = [sk.row_bars(r) for r in range(6)]
    assert [sk.row_bars(r) for r in range(6)] == first  # deterministic
    for main, detail in first:
        assert main.height() == detail.height() == BAR_HEIGHT
        assert detail.width() == 40
        assert main.right() < detail.left()
    empty = SkeletonRows(0, theme=theme)
    qtbot.addWidget(empty)
    assert empty.height() == 0
    empty.grab()  # paints nothing, raises nothing


def test_paint_skeleton_bar() -> None:
    img = QImage(40, 20, QImage.Format.Format_ARGB32)
    img.fill(QColor("#ffffff"))
    painter = QPainter(img)
    painter.setPen(QColor("#ff0000"))
    paint_skeleton_bar(painter, QRect(4, 6, 30, 8), QColor("#123456"))
    paint_skeleton_bar(painter, QRect(4, 6, 0, 8), QColor("#00ff00"))  # empty: nothing
    paint_skeleton_bar(painter, QRect(4, 6, -5, 8), QColor("#00ff00"))  # invalid: nothing
    assert painter.pen().color().name() == "#ff0000"  # state restored
    painter.end()
    assert img.pixelColor(18, 10).name() == "#123456"
    assert img.pixelColor(18, 3).name() == "#ffffff"
    assert img.pixelColor(36, 10).name() == "#ffffff"
    colours = {img.pixelColor(x, y).name() for x in range(40) for y in range(20)}
    assert "#00ff00" not in colours


def test_bar_rect_clamps_to_cell() -> None:
    cell = QRect(100, 48, 170, 24)
    assert bar_rect(cell, 90) == QRect(104, 56, 90, 8)
    right = bar_rect(cell, 40, right=True)
    assert (right.right(), right.width()) == (cell.right() - 4, 40)
    assert bar_rect(QRect(0, 0, 20, 24), 90).width() == 12
    assert bar_rect(QRect(0, 0, 4, 24), 90).width() == 0
    assert bar_rect(QRect(0, 0, 50, 4), 10).height() == 4


# -- Banner -------------------------------------------------------------------------------------
def _banner(qtbot: QtBot, theme: ThemeManager, **kwargs: object) -> Banner:
    args: dict[str, object] = {
        "severity": "warning",
        "message": "'zoo.h5' changed on disk.",
        "actions": (("refresh", "Refresh"), ("close", "Close File")),
    }
    args.update(kwargs)
    b = Banner(icons=theme.icons, **args)  # type: ignore[arg-type]
    qtbot.addWidget(b)
    b.resize(500, b.sizeHint().height())
    b.show()
    return b


def test_banner_actions_emit_ids(qtbot: QtBot, theme: ThemeManager) -> None:
    b = _banner(qtbot, theme)
    assert [x.text() for x in b.buttons()] == ["Refresh", "Close File"]
    fired: list[str] = []
    b.actionTriggered.connect(fired.append)
    for button in b.buttons():
        qtbot.mouseClick(button, Qt.MouseButton.LeftButton)
    assert fired == ["refresh", "close"]
    assert b.message() == "'zoo.h5' changed on disk."
    assert b.accessibleName() == "Warning: 'zoo.h5' changed on disk."


def test_banner_close_button(qtbot: QtBot, theme: ThemeManager) -> None:
    b = _banner(qtbot, theme)
    close = b.close_button()
    assert close is not None
    assert close.accessibleName() == "Dismiss"
    assert close.focusPolicy() & Qt.FocusPolicy.TabFocus
    with qtbot.waitSignal(b.closed, timeout=10_000):
        qtbot.mouseClick(close, Qt.MouseButton.LeftButton)
    assert b.isHidden()
    closed: list[bool] = []
    b.closed.connect(lambda: closed.append(True))
    b.dismiss()  # already hidden: no second signal
    assert closed == []


def test_banner_escape_dismisses_when_focused(qtbot: QtBot, theme: ThemeManager) -> None:
    b = _banner(qtbot, theme)
    b.activateWindow()
    button = b.buttons()[0]
    assert button.focusPolicy() & Qt.FocusPolicy.TabFocus  # in the Tab chain
    button.setFocus(Qt.FocusReason.TabFocusReason)
    with qtbot.waitSignal(b.closed, timeout=10_000):
        qtbot.keyClick(button, Qt.Key.Key_Escape)
    assert b.isHidden()


def test_banner_not_closable(qtbot: QtBot, theme: ThemeManager) -> None:
    b = _banner(qtbot, theme, closable=False, actions=())
    assert b.close_button() is None
    assert b.buttons() == []
    closed: list[bool] = []
    b.closed.connect(lambda: closed.append(True))
    qtbot.keyClick(b, Qt.Key.Key_Escape)
    b.dismiss()
    assert closed == []
    assert not b.isHidden()


def test_banner_rejects_bad_arguments(theme: ThemeManager) -> None:
    with pytest.raises(ValueError, match="at most 3"):
        Banner("info", "x", [("a", "A"), ("b", "B"), ("c", "C"), ("d", "D")], icons=theme.icons)
    with pytest.raises(ValueError, match="severity"):
        Banner("fatal", "x", icons=theme.icons)  # type: ignore[arg-type]


@pytest.mark.parametrize("severity", ["info", "warning", "error"])
def test_banner_colours_follow_theme(qtbot: QtBot, theme: ThemeManager, severity: str) -> None:
    b = _banner(qtbot, theme, severity=severity, actions=())
    label = b.findChild(QLabel)
    assert label is not None
    for tokens, pref in ((LIGHT, "light"), (DARK, "dark"), (LIGHT, "light")):
        theme.set_preference(pref)  # type: ignore[arg-type]
        fill, fg = banner_colors(severity, tokens)  # type: ignore[arg-type]
        assert b.colors() == (fill, fg)
        img = b.grab().toImage()
        # A pixel of the fill, away from the icon, the text and the bottom border line.
        x = int((b.width() - 40) * img.devicePixelRatio())
        assert img.pixelColor(x, int(2 * img.devicePixelRatio())).name() == fill
        assert label.palette().color(QPalette.ColorRole.WindowText).name() == fg
    icon = b.findChild(IconLabel)
    assert icon is not None
    assert icon.icon_name() == severity


def test_banner_close_button_paints_focus_ring(qtbot: QtBot, theme: ThemeManager) -> None:
    b = _banner(qtbot, theme, actions=())
    close = b.close_button()
    assert close is not None
    before = close.grab().toImage()
    close.setFocus(Qt.FocusReason.TabFocusReason)
    qtbot.waitUntil(close.hasFocus, timeout=10_000)
    after = close.grab().toImage()
    ring = QColor(LIGHT.focus_ring)
    changed = sum(
        1
        for x in range(after.width())
        for y in range(after.height())
        if after.pixelColor(x, y) != before.pixelColor(x, y)
        and after.pixelColor(x, y).name() == ring.name()
    )
    assert changed >= 20


def test_icon_label_rejects_unknown(theme: ThemeManager, qtbot: QtBot) -> None:
    label = IconLabel(theme.icons, "group")
    qtbot.addWidget(label)
    with pytest.raises(KeyError):
        label.set_icon("nope")
    with pytest.raises(ValueError, match="token"):
        label.set_icon("group", "nope")
    label.setEnabled(False)
    assert label.color() == LIGHT.disabled_text
    assert label.mapToParent(QPoint(0, 0)) == QPoint(0, 0)
