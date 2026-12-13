"""Crash containment: global exception hooks, the Qt message handler, the fault log and one
deduplicating, non-modal error dialog [S7][S8][S9][Q13].

``CrashHandler.install()`` (``app.main`` only; tests install it themselves and uninstall it
after) replaces ``sys.excepthook``, ``threading.excepthook``, ``sys.unraisablehook`` and the Qt
message handler. Hooks may run on any thread: they log at once (at most one line per error key
per second; a raising ``paintEvent`` produced 104 reports and 695 log lines in 0.5 s [S8b]) and
hand the report to the UI thread through a queued signal; they never touch a widget. On the UI
thread one :class:`ErrorDialog` shows the reports; a repeat of the same error (same exception
type and innermost ``file:line``) increases its count ("104 more times") instead of appending,
and Details keeps at most 20 distinct tracebacks. ``KeyboardInterrupt`` quits the application.
The Qt handler maps message types to logging levels on the ``tinyh5.qt`` logger and never
raises (a raising handler is swallowed by Qt [S10]).

The fault log (``faulthandler`` writing to ``faulthandler.log``, captured SIGSEGV, qFatal and
aborts in other threads [S9]) is set up by ``app.main`` before Qt starts:
:func:`rotate_fault_log` moves a non-empty log of the previous run to ``last-crash.log``
(shown by the welcome page as "TinyH5 closed unexpectedly last time.") and
:func:`enable_fault_log` opens the new one. Both live in the Qt-free
``tinyh5.services.runtime`` (re-exported here), so ``app.main`` calls them before importing
PySide6. :meth:`CrashHandler.install` never touches ``faulthandler`` (pytest enables its own).

Rule [C3]: no QObject may be freed on a foreign thread. The hooks only hold a plain
:class:`_HookState` whose relay QObject is created on the UI thread and parked in
``_RELAYS`` for the life of the process, so a hook still running on another thread after
``uninstall()`` never drops the last reference to a QObject.
"""

from __future__ import annotations

import contextlib
import logging
import os
import sys
import threading
import time
import traceback
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Any, Final

import PySide6
import shiboken6
from PySide6.QtCore import (
    QCoreApplication,
    QMessageLogContext,
    QObject,
    Qt,
    QtMsgType,
    Signal,
    qInstallMessageHandler,
    qVersion,
)
from PySide6.QtGui import QFont, QGuiApplication
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from tinyh5.core.util import library_versions
from tinyh5.services.errorinfo import ErrorInfo
from tinyh5.services.paths import AppPaths
from tinyh5.services.runtime import enable_fault_log, rotate_fault_log
from tinyh5.ui.theme.fonts import fallback_data_font
from tinyh5.ui.theme.tokens import Space, Type
from tinyh5.ui.widgets.states import scaled_font

__all__ = [
    "DIALOG_MESSAGE",
    "DIALOG_TITLE",
    "LOG_INTERVAL_S",
    "MAX_DETAILS_TRACEBACKS",
    "CrashHandler",
    "CrashReport",
    "ErrorDialog",
    "enable_fault_log",
    "rotate_fault_log",
    "version_block",
]

log = logging.getLogger(__name__)
qt_log = logging.getLogger("tinyh5.qt")

#: Distinct tracebacks kept in the dialog's Details (later distinct errors are only counted).
MAX_DETAILS_TRACEBACKS: Final = 20
#: At most one log line per error key (or Qt message) per this many seconds [S8b].
LOG_INTERVAL_S: Final = 1.0
#: Longest one-line summary (characters).
MAX_SUMMARY_CHARS: Final = 300
#: Longest traceback text kept per report (the innermost frames, at the end, are kept).
MAX_TEXT_CHARS: Final = 20_000
#: Error keys the handler remembers (oldest forgotten first; bounds memory in a long session).
MAX_KEYS: Final = 500
#: Visible summary lines in the dialog before "and N other errors".
_SUMMARY_LINES: Final = 5
DIALOG_TITLE: Final = "TinyH5 hit an internal error"
DIALOG_MESSAGE: Final = "TinyH5 hit an internal error. The rest of the app keeps working."
_DIALOG_HINT: Final = (
    "Copy the details if you report this problem. The log folder keeps the full record."
)
_DISMISSED_NAME: Final = "last-crash.dismissed.log"

_QT_LEVELS: Final[dict[QtMsgType, int]] = {
    QtMsgType.QtDebugMsg: logging.DEBUG,
    QtMsgType.QtInfoMsg: logging.INFO,
    QtMsgType.QtWarningMsg: logging.WARNING,
    QtMsgType.QtCriticalMsg: logging.ERROR,
    QtMsgType.QtFatalMsg: logging.CRITICAL,
}

type CrashKey = tuple[str, str]


def version_block() -> str:
    """Library versions as ``name: version`` lines (Copy Details, About). UI thread."""
    versions = dict(library_versions())
    versions["qt"] = qVersion()
    versions["pyside6"] = str(PySide6.__version__)
    return "\n".join(f"{name}: {value}" for name, value in versions.items())


# ---------------------------------------------------------------------------------------------
# reports
# ---------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class CrashReport:
    """One distinct error: ``key`` = (exception type, innermost ``file:line``); ``count`` = how
    many times it happened since the handler was created; ``summary`` and ``text`` are from its
    first occurrence."""

    key: tuple[str, str]
    summary: str
    text: str
    count: int


@dataclass(frozen=True, slots=True)
class _Incoming:
    key: CrashKey
    summary: str
    text: str


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _clip_tail(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    cut = len(text) - limit
    return f"… ({cut:,} characters cut)\n" + text[-limit:]


def _crash_key(exc_type: type[BaseException] | None, tb: TracebackType | None) -> CrashKey:
    name = exc_type.__name__ if exc_type is not None else "Exception"
    where = "?"
    if tb is not None:
        while tb.tb_next is not None:
            tb = tb.tb_next
        where = f"{tb.tb_frame.f_code.co_filename}:{tb.tb_lineno}"
    return (name, where)


def _exc_text(exc: BaseException | None) -> str:
    if exc is None:
        return ""
    try:
        text = str(exc)
    except Exception:
        text = f"<unprintable {type(exc).__name__}>"
    return text.strip().splitlines()[0] if text.strip() else ""


def _summary(exc_type: type[BaseException] | None, exc: BaseException | None, origin: str) -> str:
    name = exc_type.__name__ if exc_type is not None else "Exception"
    message = _exc_text(exc)
    text = f"{name}: {message}" if message else name
    if origin:
        text = f"{text} ({origin})"
    return _clip(text, MAX_SUMMARY_CHARS)


def _format(
    exc_type: type[BaseException] | None,
    exc: BaseException | None,
    tb: TracebackType | None,
    origin: str,
) -> str:
    try:
        if exc_type is None:
            body = "(no exception information)\n"
        else:
            body = "".join(traceback.format_exception(exc_type, exc, tb))
    except Exception:
        body = f"{_summary(exc_type, exc, '')}\n(the traceback could not be formatted)\n"
    if origin:
        body = f"{origin}\n{body}"
    return _clip_tail(body, MAX_TEXT_CHARS)


class _Relay(QObject):
    """Queued hand-off from the hooks (any thread) to the UI thread."""

    report = Signal(object)  # _Incoming
    quitRequested = Signal()  # noqa: N815


#: Relays are created on the UI thread and never freed (rule [C3], module docstring).
_RELAYS: list[_Relay] = []


class _HookState:
    """Plain state the hooks share (any thread)."""

    def __init__(self, relay: _Relay) -> None:
        self.relay = relay
        self.active = False
        self.lock = threading.Lock()
        self.local = threading.local()
        #: key -> occurrences not yet delivered to the UI thread
        self.pending: dict[CrashKey, int] = {}
        #: rate limit: key -> monotonic time of the last log line
        self.logged: dict[object, float] = {}

    def should_log(self, key: object) -> bool:
        now = time.monotonic()
        with self.lock:
            last = self.logged.get(key)
            if last is not None and now - last < LOG_INTERVAL_S:
                return False
            if len(self.logged) >= MAX_KEYS:
                self.logged.clear()
            self.logged[key] = now
            return True

    def take_pending(self, key: CrashKey) -> int:
        with self.lock:
            return self.pending.pop(key, 1)


class _Hooks:
    """The installed hook functions (any thread). Never raise, never touch a widget."""

    def __init__(self, state: _HookState) -> None:
        self._state = state

    # -- Python hooks ------------------------------------------------------------------------
    def excepthook(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if exc_type is not None and issubclass(exc_type, KeyboardInterrupt):
            self._safe_emit_quit()
            return
        self._submit(exc_type, exc, tb, origin="")

    def threading_hook(self, args: threading.ExceptHookArgs) -> None:
        if args.exc_type is SystemExit:  # as the default hook: a thread asked to end
            return
        name = args.thread.name if args.thread is not None else "unknown thread"
        self._submit(args.exc_type, args.exc_value, args.exc_traceback, origin=f"in thread {name}")

    def unraisable_hook(self, args: Any) -> None:  # sys.UnraisableHookArgs
        try:
            prefix = args.err_msg or "Exception ignored in"
            try:
                target = repr(args.object) if args.object is not None else ""
            except Exception:
                target = f"<unprintable {type(args.object).__name__}>"
            origin = _clip(f"{prefix}: {target}" if target else prefix, MAX_SUMMARY_CHARS)
        except Exception:
            origin = "Exception ignored"
        self._submit(args.exc_type, args.exc_value, args.exc_traceback, origin=origin)

    # -- Qt message handler ------------------------------------------------------------------
    def qt_message(self, mode: QtMsgType, context: QMessageLogContext | None, message: str) -> None:
        try:
            level = _QT_LEVELS.get(mode, logging.WARNING)
            text = str(message)
            if level < logging.CRITICAL and not self._state.should_log(("qt", text)):
                return
            where = ""
            category = ""
            try:  # the stubs lack the attributes; release builds leave file/line empty
                file = getattr(context, "file", None)
                if file:
                    where = f" ({file}:{getattr(context, 'line', 0)})"
                cat = getattr(context, "category", None)
                if cat and cat != "default":
                    category = f"[{cat}] "
            except Exception:
                where = category = ""
            qt_log.log(level, "Qt: %s%s%s", category, text, where)
            if level >= logging.CRITICAL:  # Qt aborts after a fatal message: flush first
                for handler in logging.getLogger().handlers + qt_log.handlers:
                    with contextlib.suppress(Exception):
                        handler.flush()
        except Exception:  # must never raise into Qt
            return

    # -- internals ---------------------------------------------------------------------------
    def _safe_emit_quit(self) -> None:
        with contextlib.suppress(Exception):
            if self._state.active:
                self._state.relay.quitRequested.emit()

    def _submit(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
        *,
        origin: str,
    ) -> None:
        state = self._state
        if not state.active or getattr(state.local, "busy", False):
            return  # uninstalled, or an error inside the reporting itself: never recurse
        state.local.busy = True
        try:
            key = _crash_key(exc_type, tb)
            log_now = state.should_log(key)
            with state.lock:
                already_pending = key in state.pending
                state.pending[key] = state.pending.get(key, 0) + 1
            if already_pending and not log_now:
                return  # the UI thread will count it with the report already queued
            summary = _summary(exc_type, exc, origin)
            text = _format(exc_type, exc, tb, origin)
            if log_now:
                log.error("%s\n%s", summary, text)
            if not already_pending:
                state.relay.report.emit(_Incoming(key, summary, text))
        except Exception:
            with contextlib.suppress(Exception):
                sys.__stderr__.write("TinyH5: the crash handler failed\n")  # type: ignore[union-attr]
        finally:
            state.local.busy = False


# ---------------------------------------------------------------------------------------------
# the handler (UI thread)
# ---------------------------------------------------------------------------------------------
class CrashHandler(QObject):
    """Installs the hooks and shows reports. Thread: UI (construction, every method, the
    ``reported`` signal). The hooks themselves run on whichever thread raised."""

    reported = Signal(object)  # CrashReport (UI thread)

    def __init__(
        self,
        paths: AppPaths,
        *,
        show_dialogs: bool = True,
        data_font: QFont | None = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._paths = paths
        self._show_dialogs = show_dialogs
        self._data_font = data_font
        relay = _Relay()
        _RELAYS.append(relay)
        relay.report.connect(self._on_report, Qt.ConnectionType.QueuedConnection)
        relay.quitRequested.connect(self._on_quit, Qt.ConnectionType.QueuedConnection)
        self._state = _HookState(relay)
        self._hooks = _Hooks(self._state)
        self._installed = False
        self._previous: tuple[Any, Any, Any] | None = None
        self._previous_qt: Any = None
        self._reports: OrderedDict[CrashKey, CrashReport] = OrderedDict()
        self._dialog: ErrorDialog | None = None

    # ------------------------------------------------------------------ installation
    def install(self) -> None:
        """Replace the global hooks (``app.main``; tests restore with :meth:`uninstall`)."""
        if self._installed:
            return
        self._previous = (sys.excepthook, threading.excepthook, sys.unraisablehook)
        sys.excepthook = self._hooks.excepthook
        threading.excepthook = self._hooks.threading_hook
        sys.unraisablehook = self._hooks.unraisable_hook
        self._previous_qt = qInstallMessageHandler(self._hooks.qt_message)
        self._state.active = True
        self._installed = True

    def uninstall(self) -> None:
        """Restore the hooks that were installed before :meth:`install`. Idempotent."""
        if not self._installed:
            return
        self._installed = False
        self._state.active = False
        if self._previous is not None:
            sys.excepthook, threading.excepthook, sys.unraisablehook = self._previous
            self._previous = None
        qInstallMessageHandler(self._previous_qt)  # None restores Qt's default handler
        self._previous_qt = None

    @property
    def installed(self) -> bool:
        return self._installed

    # ------------------------------------------------------------------ last crash
    def last_crash_log(self) -> Path | None:
        """``last-crash.log`` when it exists and is not empty (the previous run crashed)."""
        path = self._paths.last_crash_log
        try:
            if path.is_file() and path.stat().st_size > 0:
                return path
        except OSError:
            return None
        return None

    def dismiss_last_crash(self) -> None:
        """The user dismissed the notice: keep the log as ``last-crash.dismissed.log`` so the
        notice is not shown again (a later crash writes a new ``last-crash.log``)."""
        path = self._paths.last_crash_log
        try:
            if path.exists():
                os.replace(path, self._paths.log_dir / _DISMISSED_NAME)
        except OSError:
            log.warning("could not dismiss the last-crash log %s", path, exc_info=True)

    # ------------------------------------------------------------------ reports
    def reports(self) -> list[CrashReport]:
        """Distinct errors seen so far, oldest first."""
        return list(self._reports.values())

    def dialog(self) -> ErrorDialog | None:
        """The error dialog while it exists (it deletes itself when closed)."""
        if self._dialog is not None and not shiboken6.isValid(self._dialog):
            self._dialog = None
        return self._dialog

    def report_error(self, info: ErrorInfo) -> None:
        """An internal error a service caught and sent to a panel (``ErrorInfo.internal``,
        contract 7.5): reported like an uncaught exception, through the same deduplicating
        dialog (key ``(kind, detail)``; the details are its technical text). UI thread."""
        try:
            item = _Incoming(
                (info.kind, info.detail), f"{info.kind}: {info.detail}", info.technical
            )
            self._add_report(item, 1)
        except Exception:
            log.exception("presenting an error report failed")

    def _on_report(self, item: _Incoming) -> None:
        try:
            self._add_report(item, self._state.take_pending(item.key))
        except Exception:
            log.exception("presenting an error report failed")

    def _add_report(self, item: _Incoming, occurrences: int) -> None:
        """Record ``occurrences`` of ``item`` (a known key counts up) and show it."""
        known = self._reports.get(item.key)
        if known is None:
            report = CrashReport(item.key, item.summary, item.text, occurrences)
            if len(self._reports) >= MAX_KEYS:
                self._reports.popitem(last=False)
        else:
            report = CrashReport(known.key, known.summary, known.text, known.count + occurrences)
        self._reports[item.key] = report
        self.reported.emit(report)
        if self._show_dialogs:
            self._present(report)

    def _present(self, report: CrashReport) -> None:
        dialog = self.dialog()
        if dialog is None:
            dialog = ErrorDialog(_dialog_parent(), data_font=self._data_font)
            dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
            self._dialog = dialog
        dialog.add_report(report)
        if not dialog.isVisible():
            dialog.show()

    def _on_quit(self) -> None:
        try:
            QCoreApplication.quit()
        except Exception:
            log.exception("quitting after KeyboardInterrupt failed")


def _dialog_parent() -> QWidget | None:
    """The visible main window to centre the dialog over (never a popup or another dialog,
    which may be deleted while the dialog is open)."""
    active = QApplication.activeWindow()
    if isinstance(active, QMainWindow) and active.isVisible():
        return active
    for widget in QApplication.topLevelWidgets():
        if isinstance(widget, QMainWindow) and widget.isVisible():
            return widget
    return None


# ---------------------------------------------------------------------------------------------
# the dialog (UI thread)
# ---------------------------------------------------------------------------------------------
class ErrorDialog(QDialog):
    """Non-modal: message, the distinct errors with their counts, collapsed Details (at most 20
    tracebacks), Copy and Close. Opened with ``show()``; ``add_report`` updates it in place."""

    def __init__(self, parent: QWidget | None = None, *, data_font: QFont | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("errorDialog")
        self.setWindowTitle(DIALOG_TITLE)
        self.setModal(False)
        self.setWindowModality(Qt.WindowModality.NonModal)
        self._reports: OrderedDict[CrashKey, CrashReport] = OrderedDict()
        self._shown_tracebacks: list[CrashKey] = []
        self._overflow_keys = 0

        heading = QLabel(DIALOG_MESSAGE, self)
        heading.setWordWrap(True)
        heading.setFont(scaled_font(heading.font(), Type.TITLE_DELTA))
        heading.setTextFormat(Qt.TextFormat.PlainText)
        self._heading = heading
        self._summary = QLabel(self)
        self._summary.setWordWrap(True)
        self._summary.setTextFormat(Qt.TextFormat.PlainText)
        self._summary.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
            | Qt.TextInteractionFlag.TextSelectableByKeyboard
        )
        self._summary.setAccessibleName("Errors")
        hint = QLabel(_DIALOG_HINT, self)
        hint.setWordWrap(True)
        hint.setTextFormat(Qt.TextFormat.PlainText)
        self._hint = hint

        self._details = QPlainTextEdit(self)
        self._details.setReadOnly(True)
        self._details.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self._details.setFont(data_font if data_font is not None else fallback_data_font())
        self._details.setAccessibleName("Error details")
        self._details.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._details.setMinimumHeight(12 * self._details.fontMetrics().lineSpacing())
        self._details.hide()

        self._details_button = QPushButton("Details", self)
        self._details_button.setCheckable(True)
        self._details_button.setAccessibleName("Show error details")
        self._details_button.toggled.connect(self._toggle_details)
        self._copy_button = QPushButton("Copy", self)
        self._copy_button.setAccessibleName("Copy error details")
        self._copy_button.clicked.connect(self.copy)
        self._close_button = QPushButton("Close", self)
        self._close_button.setDefault(True)
        self._close_button.clicked.connect(self.close)

        buttons = QHBoxLayout()
        buttons.setSpacing(Space.S1)
        buttons.addWidget(self._details_button)
        buttons.addWidget(self._copy_button)
        buttons.addStretch(1)
        buttons.addWidget(self._close_button)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(Space.S3, Space.S3, Space.S3, Space.S3)
        layout.setSpacing(Space.S1)
        layout.addWidget(heading)
        layout.addWidget(self._summary)
        layout.addWidget(hint)
        layout.addWidget(self._details, 1)
        layout.addLayout(buttons)
        self.resize(560, 220)

    # ------------------------------------------------------------------ API
    def add_report(self, report: CrashReport) -> None:
        """Show ``report``: a known key updates its count, a new key adds its traceback to
        Details while fewer than 20 are shown (later ones are only counted)."""
        new = report.key not in self._reports
        self._reports[report.key] = report
        if new:
            if len(self._shown_tracebacks) < MAX_DETAILS_TRACEBACKS:
                self._shown_tracebacks.append(report.key)
                separator = "" if len(self._shown_tracebacks) == 1 else "\n"
                self._details.appendPlainText(f"{separator}── {report.summary}\n{report.text}")
            else:
                self._overflow_keys += 1
        self._summary.setText(self.summary_text())

    def reports(self) -> list[CrashReport]:
        return list(self._reports.values())

    def traceback_count(self) -> int:
        """Distinct tracebacks in Details (at most ``MAX_DETAILS_TRACEBACKS``)."""
        return len(self._shown_tracebacks)

    def summary_text(self) -> str:
        lines: list[str] = []
        reports = list(self._reports.values())
        for report in reports[:_SUMMARY_LINES]:
            more = report.count - 1
            if more > 0:
                word = "time" if more == 1 else "times"
                lines.append(f"{report.summary} — {more:,} more {word}")
            else:
                lines.append(report.summary)
        rest = len(reports) - _SUMMARY_LINES
        if rest > 0:
            lines.append(f"and {rest:,} other {'error' if rest == 1 else 'errors'}")
        return "\n".join(lines)

    def details_text(self) -> str:
        text = self._details.toPlainText()
        if self._overflow_keys:
            text += (
                f"\n\n{self._overflow_keys:,} more distinct "
                f"{'error is' if self._overflow_keys == 1 else 'errors are'} only in the log."
            )
        return text

    def copy_text(self) -> str:
        return (
            f"{DIALOG_MESSAGE}\n\n{self.summary_text()}\n\n{version_block()}\n\n"
            f"{self.details_text()}"
        )

    def copy(self) -> None:
        QGuiApplication.clipboard().setText(self.copy_text())

    def details_visible(self) -> bool:
        return not self._details.isHidden()

    def details_widget(self) -> QPlainTextEdit:
        return self._details

    def details_button(self) -> QPushButton:
        return self._details_button

    def copy_button(self) -> QPushButton:
        return self._copy_button

    def close_button(self) -> QPushButton:
        return self._close_button

    # ------------------------------------------------------------------ internals
    def _toggle_details(self, visible: bool) -> None:
        try:
            self._details.setVisible(visible)
            if visible:
                self.resize(max(self.width(), 720), max(self.height(), 480))
        except Exception:
            log.exception("toggling the error details failed")
