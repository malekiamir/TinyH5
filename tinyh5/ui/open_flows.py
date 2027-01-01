"""Opening files: dialog, drops, macOS file-open events, CLI, recent files, the sample file,
Reopen Closed File (contract 4.15). UI thread only.

:class:`AppEventFilter` takes what the system sends TinyH5, where it arrives: an event filter on
the ``QApplication`` would see every event of every object, each a call into Python (up to 3,000
in one freeze of the window while a plot was built: docs/PERFORMANCE.md).

* Drags carrying local-file URLs are accepted **anywhere** on the target window and the drop is
  consumed, so a ``QLineEdit`` under the cursor (the tree filter) never inserts the path as text;
  other drags (text, remote URLs) and other windows pass through. The filter is on the window's
  ``QWindow``: Qt sends each drag event there first, and only then to the widget under the cursor.
  ``filesDropped`` is emitted on the next event-loop pass, after the platform's drag-and-drop
  exchange ended; ``dragActive`` follows the drag over the window (for the welcome page's drop
  highlight);
* ``QFileOpenEvent`` (macOS Finder "Open With", dock drops) goes to the application object, an
  :class:`Application`, which hands it on. It is logged, buffered until the target window exists,
  then emitted as ``fileOpenEvent`` on the next pass [S20]. Cocoa also sends one for each plain
  command-line argument while the app launches; Qt drops those because ``tinyh5.app.qt_argv``
  gives them to ``QApplication``.

:class:`OpenController` turns every entry point into ``BrowseService.open_file`` calls:

* a request remembers its file id and optional object path; once the model reports the file
  ready (``fileReady``: never before, the row must exist) the newest request navigates to its
  object path, or to the file row (the root is expanded by the model when it opens);
  ``fileFailed`` selects the failed row so its error shows;
* opening a file that is already open selects it at once (same normalized path: the service
  returns the existing id). A duplicate under another path (same inode and device) is reported
  by the service as ``fileClosed(new id)`` followed by ``fileOpened`` of the existing id; the
  request moves to that id and completes there;
* after ``fileOpened`` the path goes first in the recent files, which are saved at once
  (``recentChanged``); the bundled sample file is not recorded (in a frozen app its path is a
  temporary copy);
* files that close after opening are remembered with their last selected object for
  ``reopen_last_closed`` (``closedChanged``).

Paths are passed as given (drop URLs through ``QUrl.toLocalFile``, CLI argv, ``filesSelected``
strings, ``QFileOpenEvent.file``); identity is always ``os.path.abspath`` + ``os.path.normcase``
(done by the service). No path is stat'ed here: a hung mount must not block the UI thread.

The controller connects itself to the service (``fileOpened``, ``fileClosed``) and to the
model (``fileReady``, ``fileFailed``); :meth:`OpenController.on_file_opened` and
:meth:`OpenController.on_file_ready` are idempotent, so a window that also connects them does
no harm.
"""

from __future__ import annotations

import contextlib
import functools
import logging
import os
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Final

import shiboken6
from PySide6.QtCore import QEvent, QObject, QTimer, Signal
from PySide6.QtGui import (
    QDragEnterEvent,
    QDragMoveEvent,
    QDropEvent,
    QFileOpenEvent,
    QWindow,
)
from PySide6.QtWidgets import QApplication, QFileDialog, QWidget

from tinyh5.services.cli import OpenRequest
from tinyh5.services.navigation import NavEntry
from tinyh5.services.ports import BrowsePort
from tinyh5.services.recent import RecentFiles
from tinyh5.services.sample import SampleFile
from tinyh5.services.settings import Settings
from tinyh5.services.types import FileClosed, FileOpened, Kind
from tinyh5.ui.navigation import NavigationController
from tinyh5.ui.theme import log_override_error

__all__ = [
    "DIALOG_TITLE",
    "NAME_FILTERS",
    "REOPEN_MAX",
    "AppEventFilter",
    "Application",
    "OpenController",
    "local_paths",
]

log = logging.getLogger(__name__)

DIALOG_TITLE: Final = "Open HDF5 File"
#: The open dialog's name filters (contract 4.15).
NAME_FILTERS: Final = (
    "HDF5 files (*.h5 *.hdf5 *.he5 *.nc *.nc4 *.mat *.hdf)",
    "All files (*)",
)
#: Closed files remembered for Reopen Closed File (product decision).
REOPEN_MAX: Final = 20

#: The drag events that are accepted when they bring local files.
_DRAG_TYPES: Final = frozenset({QEvent.Type.DragEnter, QEvent.Type.DragMove})


def local_paths(event: QDropEvent) -> list[str]:
    """Local file paths of a drag or drop (``QUrl.toLocalFile``; other URLs are skipped)."""
    mime = event.mimeData()
    if not mime.hasUrls():
        return []
    return [url.toLocalFile() for url in mime.urls() if url.isLocalFile() and url.toLocalFile()]


class Application(QApplication):
    """TinyH5's ``QApplication``: gives the file-open events the system sends to it to the newest
    :class:`AppEventFilter` installed on it."""

    def __init__(self, argv: Sequence[str]) -> None:
        super().__init__(list(argv))
        self._takers: list[Callable[[QFileOpenEvent], bool]] = []

    def add_file_open(self, take: Callable[[QFileOpenEvent], bool]) -> None:
        self._takers.append(take)

    def remove_file_open(self, take: Callable[[QFileOpenEvent], bool]) -> None:
        if take in self._takers:
            self._takers.remove(take)

    def event(self, event: QEvent) -> bool:
        try:
            if (
                event.type() == QEvent.Type.FileOpen
                and isinstance(event, QFileOpenEvent)
                and self._takers
                and self._takers[-1](event)
            ):
                return True
        except Exception:
            log_override_error(self, "event")
        return super().event(event)


class AppEventFilter(QObject):
    """The target window's drops and the application's file-open events."""

    filesDropped = Signal(list)  # noqa: N815  list[str] local paths
    fileOpenEvent = Signal(str)  # noqa: N815  macOS QFileOpenEvent
    dragActive = Signal(bool)  # noqa: N815

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._window: QWidget | None = None
        self._handle: QWindow | None = None
        self._buffered: list[str] = []
        self._drag_active = False
        self._installed_on: Application | None = None
        # A leave followed at once by an enter must not flash the drop highlight off: the
        # "inactive" edge waits for the next event-loop pass.
        self._leave = QTimer(self)
        self._leave.setSingleShot(True)
        self._leave.setInterval(0)
        self._leave.timeout.connect(self._on_leave_timer)

    # ------------------------------------------------------------------ API
    def install(self, app: QApplication | None = None) -> None:
        """Take ``app``'s file-open events (default: the running application's). Only an
        :class:`Application` hands them on."""
        target = app if app is not None else QApplication.instance()
        if isinstance(target, Application) and self._installed_on is None:
            target.add_file_open(self._file_open)
            self._installed_on = target

    def uninstall(self) -> None:
        """Take no more events, neither the application's nor the window's."""
        app = self._installed_on
        self._installed_on = None
        if app is not None and shiboken6.isValid(app):
            app.remove_file_open(self._file_open)
        window = self.target_window()
        if window is not None:
            window.removeEventFilter(self)
        self._watch(None)

    def set_target_window(self, window: QWidget) -> None:
        """Accept drops on ``window`` and its widgets; buffered file-open events are emitted on
        the next event-loop pass (after the caller connected its slots)."""
        self._window = window
        window.setAcceptDrops(True)
        window.installEventFilter(self)  # its QWindow comes with the first show (WinIdChange)
        self._watch(window.windowHandle())
        if self._buffered:
            QTimer.singleShot(0, self, self._flush)

    def _watch(self, handle: QWindow | None) -> None:
        """Filter the events of ``handle``, the target window's ``QWindow`` now."""
        old, self._handle = self._handle, handle
        if old is handle:
            return
        if old is not None and shiboken6.isValid(old):
            old.removeEventFilter(self)
        if handle is not None:
            handle.installEventFilter(self)

    def target_window(self) -> QWidget | None:
        window = self._window
        return window if window is not None and shiboken6.isValid(window) else None

    def buffered(self) -> list[str]:
        """File-open events waiting for the target window."""
        return list(self._buffered)

    @property
    def drag_active(self) -> bool:
        return self._drag_active

    # ------------------------------------------------------------------ filtering
    def eventFilter(self, obj: QObject, event: QEvent) -> bool:  # noqa: N802
        try:
            etype = event.type()
            window = self.target_window()
            if obj is window:
                if etype == QEvent.Type.WinIdChange:
                    self._watch(window.windowHandle())
                return False
            if etype in _DRAG_TYPES and isinstance(event, QDragEnterEvent | QDragMoveEvent):
                return self._drag(event, enter=etype == QEvent.Type.DragEnter)
            if etype == QEvent.Type.Drop and isinstance(event, QDropEvent):
                return self._drop(event)
            if etype == QEvent.Type.DragLeave and self._drag_active:
                self._leave.start()
            return False
        except Exception:
            log_override_error(self, "eventFilter")
            return False

    def _file_open(self, event: QFileOpenEvent) -> bool:
        path = event.file() or event.url().toLocalFile()
        if not path:
            return False
        log.info("the system asked to open %s", path)
        if self.target_window() is None:
            self._buffered.append(path)
        else:
            self.fileOpenEvent.emit(path)
        return True

    def _drag(self, event: QDragMoveEvent, *, enter: bool) -> bool:
        if not local_paths(event):
            return False
        event.acceptProposedAction()
        if enter:
            self._leave.stop()
            self._set_active(True)
        return True

    def _drop(self, event: QDropEvent) -> bool:
        paths = local_paths(event)
        if not paths:
            return False
        event.acceptProposedAction()
        self._leave.stop()
        self._set_active(False)
        # After the platform's drag-and-drop exchange: opening emits signals and inserts rows.
        QTimer.singleShot(0, self, lambda: self.filesDropped.emit(paths))
        return True

    def _set_active(self, active: bool) -> None:
        if active != self._drag_active:
            self._drag_active = active
            self.dragActive.emit(active)

    def _on_leave_timer(self) -> None:
        try:
            self._set_active(False)
        except Exception:
            log_override_error(self, "_on_leave_timer")

    def _flush(self) -> None:
        try:
            if self.target_window() is None:
                return
            pending, self._buffered = self._buffered, []
            for path in pending:
                self.fileOpenEvent.emit(path)
        except Exception:
            log_override_error(self, "_flush")


@dataclass(slots=True, eq=False)
class _Request:
    seq: int  #: the newest request (highest seq) owns the selection
    file_id: int
    object_path: str | None


class OpenController(QObject):
    """Every way of opening a file (UI thread)."""

    #: The recent files changed (``list[str]``, most recent first); they are already saved.
    recentChanged = Signal(object)  # noqa: N815
    #: Entries of the Reopen Closed File list changed (``int`` count).
    closedChanged = Signal(object)  # noqa: N815

    def __init__(  # noqa: PLR0917  (the signature is contract 4.15's)
        self,
        browse: BrowsePort,
        recent: RecentFiles,
        settings: Settings,
        sample: SampleFile,
        nav: NavigationController,
        window: QWidget,
        dialog_factory: Callable[[QWidget], QFileDialog] | None = None,
    ) -> None:
        super().__init__(window)
        self._browse = browse
        self._recent = recent
        self._settings = settings
        self._sample = sample
        self._nav = nav
        self._model = nav.model
        self._window = window
        self._dialog_factory = dialog_factory
        self._dialog: QFileDialog | None = None
        self._last_dir: str | None = None
        self._seq = 0
        self._latest = 0
        self._pending: dict[int, _Request] = {}
        #: Requests whose file id the service closed before it opened (a duplicate open under
        #: another path is reported right after as fileOpened of the existing id).
        self._orphans: list[_Request] = []
        self._orphan_timer = QTimer(self)
        self._orphan_timer.setSingleShot(True)
        self._orphan_timer.setInterval(0)
        self._orphan_timer.timeout.connect(self._forget_orphans)
        #: The recent list changed since the last :meth:`flush`.
        self._recent_changed = False
        #: Ids that opened, with their path (fileClosed carries only the id).
        self._opened: dict[int, str] = {}
        self._locations: dict[int, str] = {}
        self._closed: deque[tuple[str, str]] = deque(maxlen=REOPEN_MAX)
        self._connected: list[tuple[Any, Any]] = []
        for owner, name, slot in (
            (browse, "fileOpened", self.on_file_opened),
            (browse, "fileClosed", self._on_file_closed),
            (self._model, "fileReady", self.on_file_ready),
            (self._model, "fileFailed", self._on_file_failed),
            (nav, "locationChanged", self._on_location),
            (nav, "openTargetRequested", self.open_request),
        ):
            signal = getattr(owner, name, None)
            if signal is not None:
                signal.connect(slot)
                self._connected.append((signal, slot))

    # ================================================================== entry points
    def open_dialog(self) -> None:
        """The non-modal open dialog (``QFileDialog.open()``); its ``filesSelected`` opens."""
        try:
            dialog = self._dialog
            if dialog is not None and shiboken6.isValid(dialog) and dialog.isVisible():
                dialog.raise_()
                dialog.activateWindow()
                return
            if self._dialog_factory is not None:
                dialog = self._dialog_factory(self._window)
            else:
                dialog = QFileDialog(self._window, DIALOG_TITLE)
                if self._last_dir:
                    dialog.setDirectory(self._last_dir)
            dialog.setFileMode(QFileDialog.FileMode.ExistingFiles)
            dialog.setNameFilters(list(NAME_FILTERS))
            dialog.filesSelected.connect(self.open_paths)
            dialog.finished.connect(functools.partial(self._on_dialog_finished, dialog))
            self._dialog = dialog
            dialog.open()
        except Exception:
            log_override_error(self, "open_dialog")

    def dialog(self) -> QFileDialog | None:
        """The open dialog while it is shown (tests)."""
        dialog = self._dialog
        return dialog if dialog is not None and shiboken6.isValid(dialog) else None

    def open_paths(self, paths: Sequence[str]) -> None:
        """Open every path (drops, the dialog, file-open events); the last one is selected."""
        try:
            for path in paths:
                if path:
                    self._open(str(path), None)
        except Exception:
            log_override_error(self, "open_paths")

    def open_path(self, path: str) -> None:
        """One path (``AppEventFilter.fileOpenEvent``)."""
        self.open_paths([path])

    def open_request(self, req: OpenRequest) -> None:
        """Open ``req.path`` and, once it is open, navigate to ``req.object_path``."""
        try:
            if req.path:
                self._open(req.path, req.object_path or None)
        except Exception:
            log_override_error(self, "open_request")

    def open_recent(self, path: str) -> None:
        self.open_paths([path])

    def open_sample(self) -> None:
        """Open the bundled sample file (not added to the recent files)."""
        try:
            self._open(self._sample.path(), None)
        except Exception:
            log_override_error(self, "open_sample")

    def reopen_last_closed(self) -> None:
        """Open the most recently closed file again, at the object last selected in it."""
        try:
            if not self._closed:
                return
            path, location = self._closed.pop()
            self.closedChanged.emit(len(self._closed))
            self._open(path, location if location not in ("", "/") else None)
        except Exception:
            log_override_error(self, "reopen_last_closed")

    def remove_recent(self, path: str) -> None:
        """Drop ``path`` from the recent files (welcome page Remove) and save."""
        try:
            self._save_recent(self._recent.remove(path))
        except Exception:
            log_override_error(self, "remove_recent")

    def closed_files(self) -> int:
        """Entries of the Reopen Closed File list (``ActionContext.closed_files``)."""
        return len(self._closed)

    def attach(self, app_filter: AppEventFilter) -> None:
        """Open what is dropped on the window and what the OS asks to open (once per
        filter)."""
        if any(signal is app_filter.filesDropped for signal, _ in self._connected):
            return
        app_filter.filesDropped.connect(self.open_paths)
        app_filter.fileOpenEvent.connect(self.open_path)
        self._connected.append((app_filter.filesDropped, self.open_paths))
        self._connected.append((app_filter.fileOpenEvent, self.open_path))

    def close(self) -> None:
        """Disconnect and forget pending requests (window shutdown); a recent list not yet
        written goes to disk now."""
        self.flush()
        self._pending.clear()
        self._orphans.clear()
        self._orphan_timer.stop()
        for signal, slot in self._connected:
            with contextlib.suppress(RuntimeError, TypeError):
                signal.disconnect(slot)
        self._connected.clear()
        dialog = self.dialog()
        if dialog is not None:
            dialog.close()

    # ================================================================== results
    def on_file_opened(self, ev: FileOpened) -> None:
        """``BrowseService.fileOpened``: record the path in the recent files (saved)."""
        try:
            self._opened[ev.file_id] = ev.path
            self._last_dir = os.path.dirname(ev.path) or self._last_dir
            if ev.file_id not in self._pending and self._orphans:
                self._adopt(ev.file_id)
            if not self._is_sample(ev.path):
                self._save_recent(self._recent.add(ev.path))
        except Exception:
            log_override_error(self, "on_file_opened")

    def on_file_ready(self, file_id: int) -> None:
        """``FlatTreeModel.fileReady``: the row exists; complete the pending request."""
        try:
            req = self._pending.pop(file_id, None)
            if req is not None:
                self._complete(req)
        except Exception:
            log_override_error(self, "on_file_ready")

    # ================================================================== internals
    def _open(self, path: str, object_path: str | None) -> None:
        self._seq += 1
        seq = self._latest = self._seq
        file_id = self._browse.open_file(path)
        kind = self._model.file_kind(file_id)
        req = _Request(seq, file_id, object_path)
        if kind == Kind.FILE:
            self._pending.pop(file_id, None)
            self._complete(req)  # already open (same path): select it now
        elif kind is not None:
            self._pending[file_id] = req  # opening: fileReady / fileFailed complete it
        else:
            log.debug("open_file(%r) gave id %s with no tree row", path, file_id)

    def _complete(self, req: _Request) -> None:
        if req.seq != self._latest:
            return  # a newer request owns the selection
        model = self._model
        kind = model.file_kind(req.file_id)
        if kind == Kind.FILE_ERROR:
            self._nav.go(req.file_id, "/", push=False)
            return
        if kind != Kind.FILE:
            return
        if req.object_path:
            self._nav.go(req.file_id, req.object_path)
            return
        root = model.node_for(req.file_id, "/")
        flat = model.flat_row_of(req.file_id, "/")
        if root is not None and not root.expanded and flat is not None:
            model.expand_row(flat)
        self._nav.go(req.file_id, "/")

    def _adopt(self, file_id: int) -> None:
        """A request whose id the service just closed continues on ``file_id`` (duplicate open
        under another path)."""
        req = self._orphans.pop()
        self._orphans.clear()
        req.file_id = file_id
        if self._model.file_kind(file_id) == Kind.FILE:
            self._complete(req)  # the row exists (the model saw fileOpened before us)
        else:
            self._pending[file_id] = req

    def _on_file_failed(self, file_id: object) -> None:
        try:
            if not isinstance(file_id, int):
                return
            req = self._pending.pop(file_id, None)
            if req is not None:
                self._complete(req)
        except Exception:
            log_override_error(self, "_on_file_failed")

    def _on_file_closed(self, ev: object) -> None:
        try:
            if not isinstance(ev, FileClosed):
                return
            req = self._pending.pop(ev.file_id, None)
            if req is not None:
                self._orphans.append(req)
                self._orphan_timer.start()
            path = self._opened.pop(ev.file_id, None)
            location = self._locations.pop(ev.file_id, "/")
            if path is not None:
                key = os.path.normcase(path)
                for entry in [e for e in self._closed if os.path.normcase(e[0]) == key]:
                    self._closed.remove(entry)  # one entry per file: the latest close wins
                self._closed.append((path, location))
                self.closedChanged.emit(len(self._closed))
        except Exception:
            log_override_error(self, "_on_file_closed")

    def _on_location(self, entry: object) -> None:
        try:
            if isinstance(entry, NavEntry) and entry.file_id in self._opened:
                self._locations[entry.file_id] = entry.path
        except Exception:
            log_override_error(self, "_on_location")

    def _forget_orphans(self) -> None:
        self._orphans.clear()

    def _on_dialog_finished(self, dialog: QFileDialog, _result: int) -> None:
        try:
            if self._dialog is dialog:
                self._dialog = None
            if shiboken6.isValid(dialog):
                dialog.deleteLater()
        except Exception:
            log_override_error(self, "_on_dialog_finished")

    def _save_recent(self, paths: list[str]) -> None:
        self._settings.set_recent(paths)  # written soon, off the UI thread
        self._recent_changed = True
        self.recentChanged.emit(paths)

    def flush(self) -> None:
        """Wait until a changed recent list is on the disk (at the end of the window's life:
        ``Settings.sync`` keeps the UI thread waiting)."""
        if not self._recent_changed:
            return
        self._recent_changed = False
        try:
            self._settings.sync()
        except Exception:
            log.exception("writing the settings failed")

    def _is_sample(self, path: str) -> bool:
        try:
            sample = self._sample.path()
        except RuntimeError:  # closed at shutdown
            return False
        return os.path.normcase(os.path.abspath(path)) == os.path.normcase(sample)
