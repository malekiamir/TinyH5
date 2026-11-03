"""Crash containment (contract 4.19, 8.2) [S8][S9].

Every test that installs the hooks restores them (``CrashHandler.uninstall``) before pytest and
pytest-qt look at their own hooks again. Reports log at ERROR on purpose, so those tests are
marked ``allow_logged_errors``.
"""

from __future__ import annotations

import dataclasses
import faulthandler
import gc
import logging
import os
import subprocess
import sys
import textwrap
import threading
import weakref
from collections.abc import Iterator
from pathlib import Path
from types import TracebackType

import pytest
from PySide6.QtCore import QCoreApplication, QTimer, QtMsgType, qInstallMessageHandler, qWarning
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QApplication, QMainWindow
from pytestqt.qtbot import QtBot

from tinyh5.services.errorinfo import error_info
from tinyh5.services.paths import AppPaths
from tinyh5.ui import crash as crash_module
from tinyh5.ui.crash import (
    DIALOG_MESSAGE,
    MAX_DETAILS_TRACEBACKS,
    CrashHandler,
    CrashReport,
    ErrorDialog,
    enable_fault_log,
    rotate_fault_log,
    version_block,
)

pytestmark = pytest.mark.gui

REPO_ROOT = Path(__file__).resolve().parents[2]


def _paths(root: Path) -> AppPaths:
    return AppPaths(root / "config", root / "log", root / "cache")


@pytest.fixture
def crash(tmp_path: Path, qapp: QApplication) -> Iterator[CrashHandler]:
    """A CrashHandler installed for the test and uninstalled after it."""
    handler = CrashHandler(_paths(tmp_path))
    handler.install()
    try:
        yield handler
    finally:
        handler.uninstall()
        dialog = handler.dialog()
        if dialog is not None:
            dialog.close()


def _raise_zero_division() -> None:
    _ = 1 / 0


def _same_site_exc_info() -> tuple[type[BaseException], BaseException, TracebackType | None]:
    try:
        raise ValueError("raised from one place")
    except ValueError:
        exc_type, exc, tb = sys.exc_info()
    assert exc_type is not None
    assert exc is not None
    return exc_type, exc, tb


def _dialog_shown(handler: CrashHandler) -> bool:
    dialog = handler.dialog()
    return dialog is not None and dialog.isVisible()


def _installed(handler: CrashHandler) -> bool:
    return handler.installed


def _visible_error_dialogs() -> list[ErrorDialog]:
    return [
        w for w in QApplication.topLevelWidgets() if isinstance(w, ErrorDialog) and w.isVisible()
    ]


# ---------------------------------------------------------------------------------------------
# hooks
# ---------------------------------------------------------------------------------------------
@pytest.mark.allow_logged_errors
def test_a_raising_slot_produces_one_dialog(qtbot: QtBot, crash: CrashHandler) -> None:
    reports: list[CrashReport] = []
    crash.reported.connect(reports.append)
    QTimer.singleShot(0, _raise_zero_division)
    qtbot.waitUntil(lambda: _dialog_shown(crash), timeout=10_000)
    dialog = crash.dialog()
    assert dialog is not None
    assert not dialog.isModal()
    assert dialog.objectName() == "errorDialog"
    assert reports[-1].key[0] == "ZeroDivisionError"
    assert (
        reports[-1]
        .key[1]
        .endswith(f"test_crash.py:{_raise_zero_division.__code__.co_firstlineno + 1}")
    )
    assert "ZeroDivisionError: division by zero" in reports[-1].summary
    assert "Traceback" in reports[-1].text

    QTimer.singleShot(0, _raise_zero_division)  # a second error updates the same dialog
    qtbot.waitUntil(lambda: bool(reports) and reports[-1].count == 2, timeout=10_000)
    assert crash.dialog() is dialog
    assert _visible_error_dialogs() == [dialog]
    assert "1 more time" in dialog.summary_text()
    assert DIALOG_MESSAGE in dialog.copy_text()


@pytest.mark.allow_logged_errors
def test_the_dialog_is_centred_over_the_main_window(qtbot: QtBot, crash: CrashHandler) -> None:
    window = QMainWindow()
    qtbot.addWidget(window)
    window.show()
    window.activateWindow()
    qtbot.waitUntil(window.isActiveWindow, timeout=10_000)
    QTimer.singleShot(0, _raise_zero_division)
    qtbot.waitUntil(lambda: _dialog_shown(crash), timeout=10_000)
    dialog = crash.dialog()
    assert dialog is not None
    assert dialog.parentWidget() is window
    assert dialog.isWindow()


@pytest.mark.allow_logged_errors
def test_repeats_increment_the_count_and_details_keep_at_most_20_tracebacks(
    qtbot: QtBot, crash: CrashHandler, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.ERROR, logger="tinyh5.ui.crash")
    for _ in range(100):
        sys.excepthook(*_same_site_exc_info())
    qtbot.waitUntil(
        lambda: bool(crash.reports()) and crash.reports()[0].count == 100, timeout=10_000
    )
    assert len(crash.reports()) == 1
    dialog = crash.dialog()
    assert dialog is not None
    assert "ValueError: raised from one place — 99 more times" in dialog.summary_text()
    assert dialog.traceback_count() == 1
    assert dialog.details_text().count("── ValueError") == 1
    logged = [r for r in caplog.records if r.name == "tinyh5.ui.crash"]
    assert len(logged) == 1, "log lines are rate-limited to one per key per second"

    for i in range(25):  # 25 distinct keys: distinct innermost file:line
        code = compile(f"raise RuntimeError('distinct {i}')", f"<distinct-{i}>", "exec")
        try:
            exec(code)  # noqa: S102
        except RuntimeError:
            sys.excepthook(*sys.exc_info())
    qtbot.waitUntil(lambda: len(crash.reports()) == 26, timeout=10_000)
    assert crash.dialog() is dialog
    assert dialog.traceback_count() == MAX_DETAILS_TRACEBACKS == 20
    details = dialog.details_text()
    assert details.count("── ") == 20
    assert "6 more distinct errors are only in the log." in details
    assert "and 21 other errors" in dialog.summary_text()
    assert _visible_error_dialogs() == [dialog]


@pytest.mark.allow_logged_errors
def test_threading_hook_marshals_the_report_to_the_ui_thread(
    qtbot: QtBot, crash: CrashHandler
) -> None:
    seen: list[tuple[CrashReport, bool]] = []
    crash.reported.connect(
        lambda r: seen.append((r, threading.current_thread() is threading.main_thread()))
    )

    def target() -> None:
        raise LookupError("raised in a helper thread")

    thread = threading.Thread(target=target, name="tinyh5-test-thread")
    thread.start()
    thread.join(10.0)
    qtbot.waitUntil(lambda: bool(seen), timeout=10_000)
    report, on_ui_thread = seen[0]
    assert on_ui_thread
    assert report.key[0] == "LookupError"
    assert "in thread tinyh5-test-thread" in report.summary
    assert "in thread tinyh5-test-thread" in report.text


@pytest.mark.allow_logged_errors
def test_threading_hook_ignores_system_exit(qtbot: QtBot, crash: CrashHandler) -> None:
    def exits() -> None:
        raise SystemExit(0)

    def marker() -> None:
        raise LookupError("marker after the SystemExit")

    for target, name in ((exits, "tinyh5-exit-thread"), (marker, "tinyh5-marker-thread")):
        thread = threading.Thread(target=target, name=name)
        thread.start()
        thread.join(10.0)
    # reports arrive in order through one queued connection: once the marker is here, a
    # report for the SystemExit would have arrived before it
    qtbot.waitUntil(lambda: bool(crash.reports()), timeout=10_000)
    assert [r.key[0] for r in crash.reports()] == ["LookupError"]


@pytest.mark.allow_logged_errors
def test_unraisable_exceptions_are_reported(qtbot: QtBot, crash: CrashHandler) -> None:
    class RaisesInDel:
        def __del__(self) -> None:
            raise OSError("raised from __del__")

    obj = RaisesInDel()
    del obj
    gc.collect()
    qtbot.waitUntil(lambda: bool(crash.reports()), timeout=10_000)
    report = crash.reports()[0]
    assert report.key[0] == "OSError"
    assert "Exception ignored" in report.summary
    assert "RaisesInDel" in report.summary


@pytest.mark.allow_logged_errors
def test_reports_keep_no_reference_to_the_exception(qtbot: QtBot, crash: CrashHandler) -> None:
    """A core error holds h5py ids in its frames [G4]: the handler keeps strings only."""

    class Holder:
        pass

    def fail() -> None:
        holder = Holder()
        ref.append(weakref.ref(holder))
        raise RuntimeError("holds a frame")

    ref: list[weakref.ref[Holder]] = []
    try:
        fail()
    except RuntimeError:
        sys.excepthook(*sys.exc_info())
    qtbot.waitUntil(lambda: bool(crash.reports()), timeout=10_000)
    gc.collect()
    assert ref[0]() is None


@pytest.mark.allow_logged_errors
def test_unprintable_exceptions_are_reported(qtbot: QtBot, crash: CrashHandler) -> None:
    class Unprintable(Exception):
        def __str__(self) -> str:
            raise RuntimeError("no str")

    try:
        raise Unprintable
    except Unprintable:
        sys.excepthook(*sys.exc_info())
    qtbot.waitUntil(lambda: bool(crash.reports()), timeout=10_000)
    assert crash.reports()[0].summary.startswith("Unprintable: <unprintable Unprintable>")


def test_keyboard_interrupt_quits(
    qtbot: QtBot, crash: CrashHandler, monkeypatch: pytest.MonkeyPatch
) -> None:
    quits: list[int] = []
    monkeypatch.setattr(QCoreApplication, "quit", staticmethod(lambda: quits.append(1)))
    try:
        raise KeyboardInterrupt
    except KeyboardInterrupt:
        sys.excepthook(*sys.exc_info())
    qtbot.waitUntil(lambda: bool(quits), timeout=10_000)
    assert crash.reports() == []
    assert crash.dialog() is None


def test_show_dialogs_false_reports_without_a_dialog(qtbot: QtBot, tmp_path: Path) -> None:
    handler = CrashHandler(_paths(tmp_path), show_dialogs=False)
    reports: list[CrashReport] = []
    handler.reported.connect(reports.append)
    handler.install()
    try:
        try:
            raise ValueError("no dialog")
        except ValueError:
            with pytest.MonkeyPatch.context() as mp:  # this test does not allow ERROR records
                mp.setattr(crash_module.log, "error", lambda *_a, **_k: None)
                sys.excepthook(*sys.exc_info())
        qtbot.waitUntil(lambda: bool(reports), timeout=10_000)
    finally:
        handler.uninstall()
    assert handler.dialog() is None
    assert reports[0].count == 1


def test_report_error_goes_through_the_deduplicating_dialog(qtbot: QtBot, tmp_path: Path) -> None:
    """An internal ErrorInfo a service caught (contract 7.5): one report per (kind, detail),
    counted up on repeats, shown in the same dialog as uncaught exceptions."""
    handler = CrashHandler(_paths(tmp_path))
    reports: list[CrashReport] = []
    handler.reported.connect(reports.append)
    info = error_info(TypeError("bad operand"))
    assert info.internal
    handler.report_error(info)
    handler.report_error(info)
    other = dataclasses.replace(info, detail="another detail")
    handler.report_error(other)
    assert [r.count for r in handler.reports()] == [2, 1]
    first = handler.reports()[0]
    assert first.key == (info.kind, info.detail)
    assert first.summary == f"{info.kind}: {info.detail}"
    assert first.text == info.technical
    assert len(reports) == 3
    dialog = handler.dialog()
    assert dialog is not None
    assert dialog.isVisible()
    dialog.close()
    quiet = CrashHandler(_paths(tmp_path / "quiet"), show_dialogs=False)
    quiet.report_error(info)
    assert quiet.dialog() is None
    assert [r.count for r in quiet.reports()] == [1]


def test_install_and_uninstall_restore_the_previous_hooks(
    qapp: QApplication, tmp_path: Path
) -> None:
    before = (sys.excepthook, threading.excepthook, sys.unraisablehook)
    handler = CrashHandler(_paths(tmp_path))
    handler.install()
    handler.install()  # idempotent
    try:
        assert _installed(handler)
        assert sys.excepthook == handler._hooks.excepthook
        assert threading.excepthook == handler._hooks.threading_hook
        assert sys.unraisablehook == handler._hooks.unraisable_hook
        assert not faulthandler.is_enabled() or sys.stderr is not None  # never touched
    finally:
        handler.uninstall()
    handler.uninstall()  # idempotent
    assert not _installed(handler)
    assert (sys.excepthook, threading.excepthook, sys.unraisablehook) == before

    def probe(*_args: object) -> None:
        return None

    previous = qInstallMessageHandler(probe)  # the handler in place now: not the crash handler's
    qInstallMessageHandler(previous)
    assert getattr(previous, "__self__", None) is not handler._hooks


# ---------------------------------------------------------------------------------------------
# Qt messages
# ---------------------------------------------------------------------------------------------
def test_qt_warning_goes_to_logging(crash: CrashHandler, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG, logger="tinyh5.qt")
    qWarning("tinyh5 test: a Qt warning through the handler")
    records = [r for r in caplog.records if r.name == "tinyh5.qt"]
    assert records, "the Qt message handler logged nothing"
    assert records[-1].levelno == logging.WARNING
    assert "a Qt warning through the handler" in records[-1].getMessage()
    # rate limit: the same message within a second is logged once
    qWarning("tinyh5 test: a Qt warning through the handler")
    assert len([r for r in caplog.records if r.name == "tinyh5.qt"]) == len(records)


@pytest.mark.allow_logged_errors
def test_qt_message_types_map_to_logging_levels_and_never_raise(
    crash: CrashHandler, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG, logger="tinyh5.qt")
    hooks = crash._hooks
    expected = {
        QtMsgType.QtDebugMsg: logging.DEBUG,
        QtMsgType.QtInfoMsg: logging.INFO,
        QtMsgType.QtWarningMsg: logging.WARNING,
        QtMsgType.QtCriticalMsg: logging.ERROR,
        QtMsgType.QtFatalMsg: logging.CRITICAL,
    }
    for mode, level in expected.items():
        hooks.qt_message(mode, None, f"mapped {mode.name}")
        record = [r for r in caplog.records if r.name == "tinyh5.qt"][-1]
        assert record.levelno == level, mode
        assert f"mapped {mode.name}" in record.getMessage()

    class BadContext:
        @property
        def file(self) -> str:
            raise RuntimeError("broken context")

    hooks.qt_message(QtMsgType.QtWarningMsg, BadContext(), "broken context")  # type: ignore[arg-type]
    hooks.qt_message(QtMsgType.QtWarningMsg, None, None)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------------------------
# dialog
# ---------------------------------------------------------------------------------------------
def test_dialog_details_toggle_and_copy(qtbot: QtBot) -> None:
    dialog = ErrorDialog()
    qtbot.addWidget(dialog)
    report = CrashReport(
        ("ValueError", "x.py:1"), "ValueError: boom", "Traceback (most recent call last):\n", 3
    )
    dialog.add_report(report)
    dialog.show()
    assert not dialog.isModal()
    assert not dialog.details_visible()
    dialog.details_button().click()
    assert dialog.details_visible()
    assert dialog.details_widget().accessibleName() == "Error details"
    dialog.details_button().click()
    assert not dialog.details_visible()
    assert dialog.summary_text() == "ValueError: boom — 2 more times"
    dialog.copy_button().click()
    copied = QGuiApplication.clipboard().text()
    assert "ValueError: boom — 2 more times" in copied
    assert "Traceback (most recent call last)" in copied
    assert "h5py:" in copied
    assert "pyside6:" in copied
    assert version_block() in copied
    dialog.add_report(CrashReport(report.key, report.summary, report.text, 7))  # same key
    assert dialog.traceback_count() == 1
    assert dialog.summary_text() == "ValueError: boom — 6 more times"
    dialog.close_button().click()
    assert not dialog.isVisible()


# ---------------------------------------------------------------------------------------------
# fault log and last-crash rotation
# ---------------------------------------------------------------------------------------------
def test_last_crash_rotation(qapp: QApplication, tmp_path: Path) -> None:
    paths = _paths(tmp_path)
    handler = CrashHandler(paths, show_dialogs=False)
    assert rotate_fault_log(paths) is None  # no log folder yet
    assert handler.last_crash_log() is None
    paths.log_dir.mkdir(parents=True)
    paths.fault_log.write_text("", encoding="utf-8")
    assert rotate_fault_log(paths) is None  # empty: a clean previous run
    assert paths.fault_log.exists()
    assert handler.last_crash_log() is None

    text = "Fatal Python error: Segmentation fault\n\nThread 0x1 (most recent call first):\n"
    paths.fault_log.write_text(text, encoding="utf-8")
    assert rotate_fault_log(paths) == paths.last_crash_log
    assert not paths.fault_log.exists()
    assert paths.last_crash_log.read_text(encoding="utf-8") == text
    assert handler.last_crash_log() == paths.last_crash_log

    handler.dismiss_last_crash()
    assert handler.last_crash_log() is None
    assert (paths.log_dir / "last-crash.dismissed.log").read_text(encoding="utf-8") == text
    handler.dismiss_last_crash()  # nothing left: no error


_CHILD = textwrap.dedent(
    """
    import faulthandler, sys
    from pathlib import Path
    from tinyh5.services.paths import AppPaths
    from tinyh5.services.runtime import enable_fault_log, rotate_fault_log
    root = Path(sys.argv[1])
    paths = AppPaths(root / "config", root / "log", root / "cache")
    rotated = rotate_fault_log(paths)
    print("rotated" if rotated else "fresh", flush=True)
    handle = enable_fault_log(paths)
    print("enabled" if handle is not None and faulthandler.is_enabled() else "disabled", flush=True)
    print("qt" if "PySide6" in sys.modules else "no-qt", flush=True)  # app.main runs it first
    if sys.argv[2] == "crash":
        faulthandler._sigsegv()
    """
)


@pytest.mark.skipif(not hasattr(faulthandler, "_sigsegv"), reason="needs faulthandler._sigsegv")
def test_fault_log_captures_a_real_crash_and_the_next_start_rotates_it(tmp_path: Path) -> None:
    env = {**os.environ, "QT_QPA_PLATFORM": "offscreen"}
    root = tmp_path / "app"
    paths = _paths(root)

    def run(mode: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-c", _CHILD, str(root), mode],
            cwd=REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )

    first = run("crash")
    assert first.returncode != 0, first
    assert first.stdout.split() == ["fresh", "enabled", "no-qt"], first
    crash_text = paths.fault_log.read_text(encoding="utf-8", errors="replace")
    assert "Segmentation fault" in crash_text or "Fatal Python error" in crash_text, crash_text

    second = run("ok")
    assert second.returncode == 0, second
    assert second.stdout.split() == ["rotated", "enabled", "no-qt"], second
    assert paths.last_crash_log.read_text(encoding="utf-8", errors="replace") == crash_text
    assert paths.fault_log.read_text(encoding="utf-8") == ""  # the new run's log, empty


def test_enable_fault_log_falls_back_when_the_file_cannot_be_opened(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    blocker = tmp_path / "log"
    blocker.write_text("a file where the log folder should be", encoding="utf-8")
    paths = AppPaths(tmp_path / "config", blocker, tmp_path / "cache")
    calls: list[dict[str, object]] = []
    monkeypatch.setattr(faulthandler, "enable", lambda **kw: calls.append(kw))
    assert enable_fault_log(paths) is None
    assert calls == [{"all_threads": True}]  # stderr fallback
    monkeypatch.setattr(sys, "stderr", None)
    calls.clear()
    assert enable_fault_log(paths) is None
    assert calls == []  # no stderr: skipped with a log line
