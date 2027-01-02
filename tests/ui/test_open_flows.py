"""Open flows (contract 4.15, 8.2 "test_open_flows.py"): the dialog through an injected factory,
drops on the tree viewport and on the filter field (the field stays empty), drops that are not
files, buffered ``QFileOpenEvent``s, CLI requests with object paths, opening a file that is
already open (same path, and the same file under another path), the sample file, a Unicode
file name in a folder with spaces through every entry point, recent files, Reopen Closed File,
failed opens and Go to Target on external links.

Runs on the W3-B harness of test_navigation.py: the real ``BrowseService`` (thread-mode
``IoService``) with the model, the view in a ``TreePanel``, the controllers and an installed
``AppEventFilter``.
"""

from __future__ import annotations

import logging
import os
import shutil
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import h5py
import pytest
import shiboken6
from PySide6.QtCore import QMimeData, QPoint, QPointF, Qt, QUrl
from PySide6.QtGui import (
    QDragEnterEvent,
    QDragLeaveEvent,
    QDragMoveEvent,
    QDropEvent,
    QFileOpenEvent,
)
from PySide6.QtWidgets import QApplication, QFileDialog, QLineEdit, QWidget
from pytestqt.qtbot import QtBot

from tests.ui.test_navigation import WAIT_MS, Harness, build_harness
from tinyh5.services.cli import OpenRequest, parse_cli
from tinyh5.services.navigation import NavEntry
from tinyh5.services.settings import Settings
from tinyh5.services.types import FileOpened, Kind
from tinyh5.ui.open_flows import (
    DIALOG_TITLE,
    NAME_FILTERS,
    AppEventFilter,
    local_paths,
)

pytestmark = pytest.mark.gui

UNICODE_NAME = "données é 数据.h5"


@pytest.fixture
def dialogs() -> list[QFileDialog]:
    """Dialogs made by the injected factory (non-native, so they work offscreen)."""
    return []


@pytest.fixture
def harness(
    qtbot: QtBot, icons_theme: Any, tmp_path: Path, dialogs: list[QFileDialog]
) -> Iterator[Harness]:
    def factory(parent: QWidget) -> QFileDialog:
        dialog = QFileDialog(parent, "Injected open dialog")
        dialog.setOption(QFileDialog.Option.DontUseNativeDialog, True)
        dialog.setDirectory(str(tmp_path))
        dialogs.append(dialog)
        return dialog

    with build_harness(qtbot, icons_theme, tmp_path, dialog_factory=factory) as h:
        yield h
        for dialog in dialogs:
            if shiboken6.isValid(dialog):
                dialog.close()


def opened_events(h: Harness) -> list[FileOpened]:
    events: list[FileOpened] = []
    h.browse.fileOpened.connect(events.append)
    return events


def wait_ready(h: Harness, path: str | Path) -> int:
    """Wait until ``path``'s row is ready and the open controller finished with it."""
    h.qtbot.waitUntil(lambda: _has_row(h, path), timeout=WAIT_MS)
    fid = h.file_id(path)
    h.qtbot.waitUntil(
        lambda: h.model.file_kind(fid) in (Kind.FILE, Kind.FILE_ERROR) and not h.nav.busy,
        timeout=WAIT_MS,
    )
    return fid


def _has_row(h: Harness, path: str | Path) -> bool:
    try:
        h.file_id(path)
    except AssertionError:
        return False
    return True


def close_and_wait(h: Harness, fid: int) -> None:
    h.browse.close_file(fid)
    h.qtbot.waitUntil(lambda: h.model.file_kind(fid) is None, timeout=WAIT_MS)


# ------------------------------------------------------------------ synthesized drag and drop
def _mime(paths: list[str] | None = None, text: str | None = None) -> QMimeData:
    mime = QMimeData()
    if paths is not None:
        mime.setUrls([QUrl.fromLocalFile(p) for p in paths])
    if text is not None:
        mime.setText(text)
    return mime


def drag_and_drop(widget: QWidget, mime: QMimeData) -> tuple[bool, bool]:
    """DragEnter, DragMove and Drop over the middle of ``widget``, sent to its window's
    ``QWindow`` as Qt sends the platform's; returns whether the enter and the drop were
    accepted."""
    handle = widget.window().windowHandle()
    assert handle is not None
    pos = widget.mapTo(widget.window(), widget.rect().center())
    action = Qt.DropAction.CopyAction
    button = Qt.MouseButton.LeftButton
    mods = Qt.KeyboardModifier.NoModifier
    enter = QDragEnterEvent(pos, action, mime, button, mods)
    enter.ignore()
    QApplication.sendEvent(handle, enter)
    move = QDragMoveEvent(pos, action, mime, button, mods)
    move.ignore()
    QApplication.sendEvent(handle, move)
    drop = QDropEvent(QPointF(pos), action, mime, button, mods)
    drop.ignore()
    QApplication.sendEvent(handle, drop)
    return enter.isAccepted(), drop.isAccepted()


# ================================================================== the dialog
def test_dialog_via_injected_factory(
    harness: Harness, dialogs: list[QFileDialog], ci_fixture_path: Callable[[str], Path]
) -> None:
    h = harness
    zoo, wide = ci_fixture_path("zoo.h5"), ci_fixture_path("wide_group.h5")
    h.opener.open_dialog()
    assert len(dialogs) == 1
    dialog = dialogs[0]
    assert dialog.fileMode() == QFileDialog.FileMode.ExistingFiles
    assert dialog.nameFilters() == list(NAME_FILTERS)
    assert NAME_FILTERS[0] == "HDF5 files (*.h5 *.hdf5 *.he5 *.nc *.nc4 *.mat *.hdf)"
    h.qtbot.waitUntil(dialog.isVisible, timeout=WAIT_MS)  # open(): no nested event loop
    assert h.opener.dialog() is dialog
    h.opener.open_dialog()  # while shown, the same dialog is raised instead of a second one
    assert len(dialogs) == 1
    dialog.filesSelected.emit([str(zoo), str(wide)])
    wide_id = wait_ready(h, wide)
    zoo_id = wait_ready(h, zoo)
    h.qtbot.waitUntil(lambda: h.selected() is not None, timeout=WAIT_MS)
    ref = h.selected()
    assert ref is not None
    assert (ref.file_id, ref.path) == (wide_id, "/")  # the last selected file
    assert h.model.file_kind(zoo_id) == Kind.FILE
    dialog.reject()
    h.qtbot.waitUntil(lambda: h.opener.dialog() is None, timeout=WAIT_MS)


def test_default_dialog_is_opened_with_open_never_exec(
    qtbot: QtBot, icons_theme: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without a factory the controller builds a QFileDialog and calls open() (never exec,
    which the autouse guard would turn into an error)."""
    opened: list[QFileDialog] = []

    def fake_open(self: QFileDialog) -> None:
        opened.append(self)

    monkeypatch.setattr(QFileDialog, "open", fake_open)
    with build_harness(qtbot, icons_theme, tmp_path) as h:
        h.opener.open_dialog()
        assert len(opened) == 1
        dialog = opened[0]
        assert dialog.windowTitle() == DIALOG_TITLE
        assert dialog.parent() is h.window
        assert dialog.fileMode() == QFileDialog.FileMode.ExistingFiles
        dialog.done(0)  # finished -> the controller forgets and deletes it
        qtbot.waitUntil(lambda: h.opener.dialog() is None, timeout=WAIT_MS)


# ================================================================== drops
def test_drop_on_tree_viewport_and_on_filter_field_opens_files(
    harness: Harness, ci_fixture_path: Callable[[str], Path]
) -> None:
    h = harness
    zoo, wide = str(ci_fixture_path("zoo.h5")), str(ci_fixture_path("wide_group.h5"))
    active: list[bool] = []
    dropped: list[list[str]] = []
    h.app_filter.dragActive.connect(active.append)
    h.app_filter.filesDropped.connect(dropped.append)
    assert h.window.acceptDrops()  # set_target_window makes the window a drop target

    accepted = drag_and_drop(h.view.viewport(), _mime([zoo]))
    assert accepted == (True, True)
    assert active == [True, False]
    # emitted on the next pass, as the drop's URL gives it (QUrl.toLocalFile: on Windows with
    # forward slashes; the service makes every path absolute and native)
    as_dropped = QUrl.fromLocalFile(zoo).toLocalFile()

    def dropped_once() -> None:
        assert dropped == [[as_dropped]], dropped  # the last value shows on a timeout

    h.qtbot.waitUntil(dropped_once, timeout=WAIT_MS)
    wait_ready(h, zoo)

    field = h.panel.filter_edit
    accepted = drag_and_drop(field, _mime([wide, zoo]))
    assert accepted == (True, True)
    h.qtbot.waitUntil(lambda: len(dropped) == 2, timeout=WAIT_MS)
    wide_id = wait_ready(h, wide)
    assert field.text() == ""  # the drop was consumed: no path inserted as text
    assert not h.model.filtering
    assert len(h.model.files()) == 2  # zoo was already open: selected, not opened twice
    ref = h.selected()
    assert ref is not None
    assert ref.file_id == h.file_id(zoo)  # the last dropped path is selected
    assert h.model.file_kind(wide_id) == Kind.FILE


def test_drops_without_local_files_or_outside_the_window_pass_through(
    harness: Harness, qtbot: QtBot, ci_fixture_path: Callable[[str], Path]
) -> None:
    h = harness
    dropped: list[list[str]] = []
    h.app_filter.filesDropped.connect(dropped.append)
    # text only: the line edit handles it itself
    field = h.panel.filter_edit
    drag_and_drop(field, _mime(text="hello"))
    assert field.text() == "hello"
    field.clear()
    # a remote URL is not a local file
    remote = QMimeData()
    remote.setUrls([QUrl("https://example.invalid/data.h5")])
    assert drag_and_drop(h.view.viewport(), remote) == (False, False)
    # another window: not ours to take
    other = QLineEdit()
    qtbot.addWidget(other)
    other.show()
    assert drag_and_drop(other, _mime([str(ci_fixture_path("zoo.h5"))])) == (False, False)
    assert other.text() == ""
    assert dropped == []  # nothing was taken, so nothing is scheduled either
    assert not h.app_filter.drag_active
    assert h.model.files() == []


def test_drag_leave_clears_the_highlight_on_the_next_pass(
    harness: Harness, ci_fixture_path: Callable[[str], Path]
) -> None:
    h = harness
    active: list[bool] = []
    h.app_filter.dragActive.connect(active.append)
    handle = h.window.windowHandle()
    assert handle is not None
    mime = _mime([str(ci_fixture_path("zoo.h5"))])
    enter = QDragEnterEvent(
        h.view.viewport().rect().center(),
        Qt.DropAction.CopyAction,
        mime,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    QApplication.sendEvent(handle, enter)
    assert h.app_filter.drag_active
    # leave and enter again at once: no flash
    QApplication.sendEvent(handle, QDragLeaveEvent())
    QApplication.sendEvent(handle, enter)  # stops the pending "inactive" edge
    assert active == [True]
    QApplication.sendEvent(handle, QDragLeaveEvent())
    h.qtbot.waitUntil(lambda: active == [True, False], timeout=WAIT_MS)


def test_drops_reach_a_window_that_was_the_target_before_its_first_show(
    qtbot: QtBot, ci_fixture_path: Callable[[str], Path]
) -> None:
    """``MainWindow`` becomes the target while it has no ``QWindow`` yet. New window flags, which
    make the native window again, keep it one."""
    window = QWidget()
    qtbot.addWidget(window)
    window.resize(300, 200)
    app_filter = AppEventFilter()
    dropped: list[list[str]] = []
    app_filter.filesDropped.connect(dropped.append)
    app_filter.set_target_window(window)
    assert window.windowHandle() is None
    mime = _mime([str(ci_fixture_path("zoo.h5"))])
    try:
        window.show()
        assert drag_and_drop(window, mime) == (True, True)
        window.setWindowFlags(Qt.WindowType.Tool)
        window.show()
        assert drag_and_drop(window, mime) == (True, True)
        qtbot.waitUntil(lambda: len(dropped) == 2, timeout=WAIT_MS)
        app_filter.uninstall()
        assert drag_and_drop(window, mime) == (False, False)
    finally:
        app_filter.uninstall()
        shiboken6.delete(app_filter)


def test_local_paths_keeps_only_local_files() -> None:
    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile("/tmp/a b.h5"), QUrl("https://x.invalid/c.h5")])
    event = QDropEvent(
        QPointF(QPoint(1, 1)),
        Qt.DropAction.CopyAction,
        mime,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    assert local_paths(event) == ["/tmp/a b.h5"]


# ================================================================== file-open events
def test_file_open_events_are_buffered_until_the_window_exists(
    harness: Harness,
    qapp: QApplication,
    ci_fixture_path: Callable[[str], Path],
    caplog: pytest.LogCaptureFixture,
) -> None:
    h = harness
    zoo = str(ci_fixture_path("zoo.h5"))
    early = AppEventFilter()
    early.install(qapp)
    try:
        with caplog.at_level(logging.INFO, logger="tinyh5.ui.open_flows"):
            assert QApplication.sendEvent(qapp, QFileOpenEvent(zoo)) is True
        assert f"the system asked to open {zoo}" in caplog.messages
        assert early.buffered() == [zoo]
        events: list[str] = []
        early.fileOpenEvent.connect(events.append)
        h.opener.attach(early)
        early.set_target_window(h.window)
        assert events == []  # flushed on the next pass, after the caller connected
        h.qtbot.waitUntil(lambda: events == [zoo], timeout=WAIT_MS)
        assert early.buffered() == []
        wait_ready(h, zoo)
        # with the window known, later events are delivered at once
        wide = str(ci_fixture_path("wide_group.h5"))
        QApplication.sendEvent(qapp, QFileOpenEvent(wide))
        assert events == [zoo, wide]
        wait_ready(h, wide)
    finally:
        early.uninstall()
        shiboken6.delete(early)


# ================================================================== CLI and requests
def test_cli_requests_with_object_paths(
    harness: Harness, ci_fixture_path: Callable[[str], Path]
) -> None:
    h = harness
    zoo, wide = str(ci_fixture_path("zoo.h5")), str(ci_fixture_path("wide_group.h5"))
    args = parse_cli([zoo, "/dtypes/int8"])
    assert args.requests == (OpenRequest(zoo, "/dtypes/int8"),)
    for request in args.requests:
        h.opener.open_request(request)
    zoo_id = wait_ready(h, zoo)
    h.wait_selected("/dtypes/int8")
    assert h.nav.history.entries() == [NavEntry(zoo_id, "/dtypes/int8")]
    # two files with objects: both open, the last request owns the selection
    args = parse_cli([wide, "/deep/l0", f"{zoo}::/attrs"])
    assert [r.object_path for r in args.requests] == ["/deep/l0", "/attrs"]
    for request in args.requests:
        h.opener.open_request(request)
    wide_id = wait_ready(h, wide)
    h.wait_selected("/attrs")
    ref = h.selected()
    assert ref is not None
    assert ref.file_id == zoo_id
    assert h.model.file_kind(wide_id) == Kind.FILE
    assert NavEntry(wide_id, "/deep/l0") not in h.nav.history.entries()


def test_opening_an_open_file_selects_it(
    harness: Harness, ci_fixture_path: Callable[[str], Path]
) -> None:
    h = harness
    zoo = str(ci_fixture_path("zoo.h5"))
    events = opened_events(h)
    fid = h.open(zoo)
    h.nav.go(fid, "/dtypes")
    h.wait_selected("/dtypes")
    h.opener.open_paths([zoo])
    ref = h.selected()  # selected at once: the service answered with the existing id
    assert ref is not None
    assert (ref.file_id, ref.path, ref.kind) == (fid, "/", Kind.FILE)
    h.opener.open_request(OpenRequest(zoo, "/dtypes/int8"))
    h.wait_selected("/dtypes/int8")
    assert len(h.model.files()) == 1
    assert len(events) == 1


@pytest.mark.skipif(not hasattr(os, "symlink"), reason="needs symlinks")
def test_the_same_file_under_another_path_selects_the_open_one(
    harness: Harness, ci_fixture_path: Callable[[str], Path], tmp_path: Path
) -> None:
    """The service closes the new id and reports the existing file again: the request moves
    to the existing id (wave-2 note 5, W3-B)."""
    h = harness
    original = ci_fixture_path("zoo.h5")
    alias = tmp_path / "alias.h5"
    try:
        alias.symlink_to(original)
    except OSError as exc:  # Windows without the symlink privilege
        pytest.skip(f"cannot create a symlink: {exc}")
    fid = h.open(original)
    h.nav.go(fid, "/dtypes")
    h.wait_selected("/dtypes")
    h.opener.open_request(OpenRequest(str(alias), "/links"))
    h.qtbot.waitUntil(lambda: h.selected_path() == "/links", timeout=WAIT_MS)
    ref = h.selected()
    assert ref is not None
    assert ref.file_id == fid
    assert [f for f, _ in h.model.files()] == [fid]
    h.opener.open_paths([str(alias)])
    h.qtbot.waitUntil(lambda: h.selected_path() == "/", timeout=WAIT_MS)
    assert [f for f, _ in h.model.files()] == [fid]
    assert h.opener.closed_files() == 0  # the alias id never opened: nothing to reopen


def test_the_newest_request_owns_the_selection(
    harness: Harness, ci_fixture_path: Callable[[str], Path]
) -> None:
    h = harness
    zoo, sample = str(ci_fixture_path("zoo.h5")), h.sample.path()
    h.opener.open_paths([zoo])
    h.opener.open_sample()  # requested last, so it is selected; zoo (finished first) is not
    sample_id = wait_ready(h, sample)
    wait_ready(h, zoo)
    h.qtbot.waitUntil(lambda: h.selected() is not None, timeout=WAIT_MS)
    assert h.nav.history.entries() == [NavEntry(sample_id, "/")]


def test_sample_opens_and_is_not_a_recent_file(harness: Harness) -> None:
    h = harness
    recent: list[object] = []
    h.opener.recentChanged.connect(recent.append)
    h.opener.open_sample()
    fid = wait_ready(h, h.sample.path())
    assert h.model.file_kind(fid) == Kind.FILE
    assert Path(h.sample.path()).name == "sample.h5"
    assert h.recent.paths() == []
    assert recent == []
    ref = h.selected()
    assert ref is not None
    assert (ref.file_id, ref.path) == (fid, "/")


def test_a_failed_open_selects_its_error_row(
    harness: Harness, ci_fixture_path: Callable[[str], Path], tmp_path: Path
) -> None:
    h = harness
    bad = str(ci_fixture_path("bad_not_hdf5.bin"))
    h.opener.open_paths([bad])
    fid = wait_ready(h, bad)
    assert h.model.file_kind(fid) == Kind.FILE_ERROR
    h.qtbot.waitUntil(lambda: h.selected() is not None, timeout=WAIT_MS)
    ref = h.selected()
    assert ref is not None
    assert (ref.file_id, ref.kind) == (fid, Kind.FILE_ERROR)
    assert len(h.nav.history) == 0  # a failed open is not a place to go back to
    assert h.recent.paths() == []
    missing = str(tmp_path / "missing.h5")  # paths are kept even if missing: fails inline
    h.opener.open_paths([missing])
    missing_id = wait_ready(h, missing)
    assert h.model.file_kind(missing_id) == Kind.FILE_ERROR


# ================================================================== Unicode paths
def test_unicode_file_in_a_folder_with_spaces_through_every_entry_point(
    harness: Harness, dialogs: list[QFileDialog], tmp_path: Path
) -> None:
    h = harness
    folder = tmp_path / "my data folder"
    folder.mkdir()
    target = folder / UNICODE_NAME
    shutil.copyfile(h.sample.path(), target)
    expected = os.path.abspath(target)
    events = opened_events(h)

    # 1. a synthesized drop on the tree viewport (QUrl.toLocalFile)
    assert drag_and_drop(h.view.viewport(), _mime([str(target)])) == (True, True)
    fid = wait_ready(h, target)
    close_and_wait(h, fid)
    # 2. CLI argv as given
    for request in parse_cli([str(target)]).requests:
        h.opener.open_request(request)
    fid = wait_ready(h, target)
    close_and_wait(h, fid)
    # 3. the injected dialog's filesSelected
    h.opener.open_dialog()
    dialogs[-1].filesSelected.emit([str(target)])
    fid = wait_ready(h, target)

    assert [e.path for e in events] == [expected, expected, expected]
    assert {os.path.normcase(e.path) for e in events} == {os.path.normcase(expected)}
    assert events[-1].display_name == UNICODE_NAME
    assert h.recent.paths() == [expected]
    h.settings.sync()  # the file, not this process's values, is read below
    assert Settings(h.settings.path).recent() == [expected]  # saved at once, round-trips


# ================================================================== recent and reopen
def test_recent_files_are_saved_opened_and_removed(
    harness: Harness, ci_fixture_path: Callable[[str], Path]
) -> None:
    h = harness
    zoo, wide = str(ci_fixture_path("zoo.h5")), str(ci_fixture_path("wide_group.h5"))
    changes: list[object] = []
    h.opener.recentChanged.connect(changes.append)
    zoo_id = h.open(zoo)
    h.open(wide)
    assert h.recent.paths() == [wide, zoo]
    assert changes[-1] == [wide, zoo]
    h.settings.sync()  # the file, not this process's values, is read below
    assert Settings(h.settings.path).recent() == [wide, zoo]
    close_and_wait(h, zoo_id)
    h.opener.open_recent(zoo)
    wait_ready(h, zoo)
    assert h.recent.paths() == [zoo, wide]
    h.opener.remove_recent(wide)
    assert h.recent.paths() == [zoo]
    assert changes[-1] == [zoo]
    h.settings.sync()  # the file, not this process's values, is read below
    assert Settings(h.settings.path).recent() == [zoo]


def test_the_recent_list_is_written_once_per_burst_of_opens(
    harness: Harness, tmp_path: Path
) -> None:
    """``settings.sync()`` on every open cost 0.48 s over 400 opens on the UI thread (review
    conc-4), and one 250 ms after a change held every Python thread while the disk was busy: the
    open controller never syncs while the window lives. The settings write the list off the UI
    thread; ``flush()`` (also run by ``close()``) waits for it."""
    h = harness
    syncs: list[int] = []
    real_sync = h.settings.sync

    def counting_sync() -> None:
        syncs.append(1)
        real_sync()

    h.settings.sync = counting_sync  # type: ignore[method-assign]
    ini = Path(h.settings.path)
    paths: list[str] = []
    for i in range(5):
        path = tmp_path / f"burst_{i}.h5"
        with h5py.File(path, "w") as f:
            f.create_group("g")
        paths.append(str(path))
    h.opener.open_paths(paths)
    for opened in paths:
        wait_ready(h, opened)
    assert len(h.recent.paths()) == 5
    # written without a sync
    h.qtbot.waitUntil(
        lambda: (
            ini.is_file()
            and all(os.path.basename(p) in ini.read_text(encoding="utf-8") for p in paths)
        ),
        timeout=WAIT_MS,
    )
    assert syncs == []
    h.opener.flush()
    assert syncs == [1]
    assert all(os.path.basename(p) in ini.read_text(encoding="utf-8") for p in paths)
    h.opener.flush()  # nothing pending: no second write
    assert syncs == [1]
    # close() writes what is pending.
    extra = tmp_path / "burst_extra.h5"
    with h5py.File(extra, "w") as f:
        f.create_group("g")
    h.opener.open_paths([str(extra)])
    wait_ready(h, extra)
    h.opener.close()
    assert syncs == [1, 1]
    assert "burst_extra.h5" in ini.read_text(encoding="utf-8")


def test_reopen_last_closed_restores_the_last_object(
    harness: Harness, ci_fixture_path: Callable[[str], Path]
) -> None:
    h = harness
    zoo = str(ci_fixture_path("zoo.h5"))
    counts: list[object] = []
    h.opener.closedChanged.connect(counts.append)
    h.opener.reopen_last_closed()  # nothing closed yet: nothing happens
    assert h.model.files() == []
    fid = h.open(zoo)
    h.nav.go(fid, "/dtypes/int8")
    h.wait_selected("/dtypes/int8")
    close_and_wait(h, fid)
    assert h.opener.closed_files() == 1
    assert counts == [1]
    h.opener.reopen_last_closed()
    new_id = wait_ready(h, zoo)
    h.wait_selected("/dtypes/int8")
    assert h.selected() is not None
    assert new_id != fid
    assert h.opener.closed_files() == 0
    assert counts == [1, 0]
    # one entry per file: closing it twice keeps the latest location only
    h.nav.go(new_id, "/attrs")
    h.wait_selected("/attrs")
    close_and_wait(h, new_id)
    again = h.open(zoo)
    close_and_wait(h, again)
    assert h.opener.closed_files() == 1
    h.opener.reopen_last_closed()
    wait_ready(h, zoo)
    h.wait_selected("/")
    assert h.opener.closed_files() == 0
    # a cancelled opening is not remembered
    other = h.browse.open_file(str(ci_fixture_path("wide_group.h5")))
    h.browse.cancel_open(other)
    h.qtbot.waitUntil(lambda: h.model.file_kind(other) is None, timeout=WAIT_MS)
    assert h.opener.closed_files() == 0


def test_go_target_on_an_external_link_opens_the_target_file(
    harness: Harness, ci_fixture_path: Callable[[str], Path]
) -> None:
    h = harness
    zoo = ci_fixture_path("zoo.h5")
    external = ci_fixture_path("zoo_external.h5")
    fid = h.open(zoo)
    h.nav.go(fid, "/links/external")
    h.wait_selected("/links/external")
    h.nav.go_target(fid, "/links/external")
    target_id = wait_ready(h, external)
    h.wait_selected("/data")
    ref = h.selected()
    assert ref is not None
    assert ref.file_id == target_id
    # a soft link goes to its target in the same file
    h.nav.go_target(fid, "/links/soft")
    h.wait_selected("/dtypes/int32")
    ref = h.selected()
    assert ref is not None
    assert ref.file_id == fid
