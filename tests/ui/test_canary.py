"""Canaries for each CI runner, plus the base test infrastructure (contract 8.2, 9).

* GUI canary: show a main window with a table view, a line edit and a plain-text edit in the
  data font, then close it. Any Qt warning fails it (``qt_log_level_fail = WARNING``), so the
  first CI run lists each OS's offscreen warnings for ``qt_log_ignore``.
* Timing canary: an idle 5 ms ``QTimer`` for 1 s; prints p99 lateness and the maximum gap and
  records them as junit properties (the per-OS noise floors of fact S22). Asserts completion
  only.
* The fixtures of ``tests/ui/conftest.py`` and ``tests/conftest.py`` (modal-dialog guard,
  settings isolation, runtime, theme, fixture paths, logged-error failure) and
  ``tests/timing.py``.
"""

from __future__ import annotations

import gc
import math
import os
import subprocess
import sys
import textwrap
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from PySide6.QtCore import (
    QAbstractTableModel,
    QModelIndex,
    QPersistentModelIndex,
    QSettings,
    Qt,
    QTimer,
)
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QFileDialog,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QSplitter,
    QTableView,
)

from tests import timing
from tests.ui.conftest import IconsTheme, UnpatchedModalDialog
from tinyh5.services import runtime
from tinyh5.services.paths import APP_DIR_ENV, AppPaths
from tinyh5.services.settings import Settings

REPO_ROOT = Path(__file__).resolve().parents[2]
CANARY_INTERVAL_MS = 5
CANARY_RUN_MS = 1_000


class _Model(QAbstractTableModel):
    def rowCount(self, parent: QModelIndex | QPersistentModelIndex = QModelIndex()) -> int:  # noqa: B008, N802
        return 0 if parent.isValid() else 200

    def columnCount(self, parent: QModelIndex | QPersistentModelIndex = QModelIndex()) -> int:  # noqa: B008, N802
        return 0 if parent.isValid() else 3

    def data(self, index: QModelIndex | QPersistentModelIndex, role: int = 0) -> Any:
        if role == Qt.ItemDataRole.DisplayRole and index.isValid():
            return f"r{index.row()} c{index.column()} · 1.5e+09 × données 数据"
        return None


@pytest.mark.gui
def test_gui_canary(qtbot: Any, app_runtime: None) -> None:
    from tinyh5.ui.theme.fonts import data_font

    window = QMainWindow()
    qtbot.addWidget(window)
    splitter = QSplitter()
    table = QTableView()
    table.setModel(_Model(table))
    line = QLineEdit()
    line.setPlaceholderText("Filter loaded names")
    text = QPlainTextEdit()
    text.setFont(data_font())
    text.setPlainText("float32 · 4096×4096×300\n" + "0123456789 " * 20)
    for widget in (table, line, text):
        splitter.addWidget(widget)
    window.setCentralWidget(splitter)
    window.resize(900, 600)
    window.show()
    qtbot.waitExposed(window, timeout=10_000)
    table.scrollToBottom()
    line.setFocus()
    qtbot.keyClicks(line, "c19")
    assert line.text() == "c19"
    assert window.grab().width() > 0
    window.close()
    qtbot.waitUntil(lambda: not window.isVisible(), timeout=10_000)


def _percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    rank = max(0, min(len(ordered) - 1, math.ceil(q / 100 * len(ordered)) - 1))
    return ordered[rank]


@pytest.mark.gui
def test_timing_canary(
    qtbot: Any,
    app_runtime: None,
    record_property: Callable[[str, object], None],
    request: pytest.FixtureRequest,
) -> None:
    ticks: list[float] = []
    timer = QTimer()
    timer.setTimerType(Qt.TimerType.PreciseTimer)
    timer.setInterval(CANARY_INTERVAL_MS)
    timer.timeout.connect(lambda: ticks.append(time.perf_counter()))
    start = time.perf_counter()
    timer.start()
    end = start + CANARY_RUN_MS / 1000
    qtbot.waitUntil(lambda: bool(ticks) and ticks[-1] >= end, timeout=10_000)
    timer.stop()
    gaps_ms = [(b - a) * 1000 for a, b in zip([start, *ticks], ticks, strict=False)]
    lateness_ms = [max(0.0, g - CANARY_INTERVAL_MS) for g in gaps_ms]
    report = {
        "canary_ticks": len(ticks),
        "canary_p50_lateness_ms": round(_percentile(lateness_ms, 50), 3),
        "canary_p99_lateness_ms": round(_percentile(lateness_ms, 99), 3),
        "canary_max_gap_ms": round(max(gaps_ms), 3),
        "canary_platform": f"{sys.platform} {os.environ.get('QT_QPA_PLATFORM', '')}",
    }
    for key, value in report.items():
        record_property(key, value)
    reporter = request.config.pluginmanager.get_plugin("terminalreporter")
    if reporter is not None:  # shown even when the test passes (CI log)
        reporter.write_line(f"timing canary: {report}")
    assert len(ticks) >= 10


# -- conftest fixtures -------------------------------------------------------------------------


@pytest.mark.gui
def test_modal_dialogs_raise_unless_patched(qapp: QApplication) -> None:
    with pytest.raises(UnpatchedModalDialog, match=r"QFileDialog\.getOpenFileName"):
        QFileDialog.getOpenFileName(None, "Open")
    with pytest.raises(UnpatchedModalDialog, match=r"QMessageBox\.warning"):
        QMessageBox.warning(None, "t", "x")
    dialog = QDialog()
    with pytest.raises(UnpatchedModalDialog, match=r"QDialog\.exec"):
        dialog.exec()
    box = QMessageBox()
    with pytest.raises(UnpatchedModalDialog, match=r"QMessageBox\.exec"):
        box.exec()
    file_dialog = QFileDialog()
    with pytest.raises(UnpatchedModalDialog, match=r"QFileDialog\.exec"):
        file_dialog.exec()
    # A test that expects a dialog patches it.
    for widget in (dialog, box, file_dialog):
        widget.deleteLater()


@pytest.mark.gui
def test_a_test_can_patch_a_dialog(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(QFileDialog, "getOpenFileName", staticmethod(lambda *_a, **_k: ("x", "")))
    assert QFileDialog.getOpenFileName(None, "Open") == ("x", "")


def test_settings_are_isolated(qsettings_isolation: Path, tmp_path: Path) -> None:
    assert QSettings.defaultFormat() == QSettings.Format.IniFormat
    qs = QSettings(QSettings.Format.IniFormat, QSettings.Scope.UserScope, "TinyH5", "isolation")
    qs.setValue("probe/value", 1)
    qs.sync()
    assert Path(qs.fileName()).is_relative_to(qsettings_isolation)
    assert os.environ[APP_DIR_ENV] == str(qsettings_isolation / "app")
    assert AppPaths.default().settings_file.is_relative_to(qsettings_isolation)


def test_settings_fixture(settings: Settings, tmp_path: Path) -> None:
    assert settings.path == tmp_path / "settings.ini"
    assert settings.status_ok()
    assert settings.theme() == "system"


def test_app_runtime_sets_and_restores_the_switch_interval() -> None:
    before = sys.getswitchinterval()
    runtime.configure_runtime()
    try:
        assert sys.getswitchinterval() == pytest.approx(runtime.SWITCH_INTERVAL_S)
    finally:
        sys.setswitchinterval(before)


def test_app_runtime_fixture(app_runtime: None) -> None:
    assert sys.getswitchinterval() == pytest.approx(0.001)


def test_freeze_gc_freezes_once(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []
    monkeypatch.setattr(gc, "freeze", lambda: calls.append(1))
    monkeypatch.setattr(runtime, "_frozen", False)
    assert runtime.freeze_gc() is True
    assert runtime.freeze_gc() is False
    assert calls == [1]
    assert gc.isenabled()


@pytest.mark.gui
def test_icons_theme_fixture(icons_theme: IconsTheme, qapp: QApplication) -> None:
    assert icons_theme.theme.effective() == "light"
    assert icons_theme.theme.preference() == "light"
    assert icons_theme.icons.names()


def test_ci_fixture_path(ci_fixture_path: Callable[[str], Path]) -> None:
    zoo = ci_fixture_path("zoo.h5")
    assert zoo.is_file()
    assert ci_fixture_path("wide_group.h5").is_file()


def test_timing_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(timing.STRICT_ENV, "1")
    assert timing.strict()
    assert timing.limit(10, 50) == 10
    assert timing.limit(118, 110) == 118  # lower bounds work too
    assert timing.ui_limit(20) == 20
    assert timing.scenario_max_gap_ms() == 100
    assert timing.scenario_p99_ms() == 50
    monkeypatch.setenv(timing.STRICT_ENV, "0")
    assert not timing.strict()
    assert timing.limit(10, 50) == 50
    assert timing.ui_limit(20) == 100
    assert timing.scenario_max_gap_ms() == 250
    assert timing.scenario_p99_ms() == 100
    monkeypatch.delenv(timing.STRICT_ENV)
    assert timing.limit(10, 50) == 50


_LOGGING_TESTS = """
import logging

import pytest

log = logging.getLogger("tinyh5.canary")


def test_logs_an_error():
    try:
        raise ValueError("boom")
    except ValueError:
        log.exception("a slot failed")


@pytest.mark.allow_logged_errors
def test_logs_an_error_on_purpose():
    log.error("expected")


def test_warning_is_fine():
    log.warning("only a warning")
    logging.getLogger("other.library").error("not ours")
"""


def test_logged_errors_fail_the_test(tmp_path: Path) -> None:
    """The autouse fixture in tests/conftest.py fails a test whose tinyh5 logger logged ERROR."""
    test_file = tmp_path / "test_logging_canary.py"
    test_file.write_text(textwrap.dedent(_LOGGING_TESTS), encoding="utf-8")
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-p",
            "no:cacheprovider",
            "-p",
            "tests.conftest",
            "-c",
            str(REPO_ROOT / "pyproject.toml"),
            "--rootdir",
            str(REPO_ROOT),
            "-q",
            "-rA",
            str(test_file),
        ],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
        cwd=REPO_ROOT,
        env={**os.environ, "TINYH5_READ_GUARD": "0", "PYTHONUTF8": "1"},
    )
    out = proc.stdout
    assert proc.returncode == 1, out + proc.stderr
    # The call passes; the fixture's teardown reports the error, which fails the run.
    assert "3 passed, 1 error" in out, out
    assert "ERROR ::test_logs_an_error - Failed: 1 ERROR record(s)" in out, out
    assert "ERROR ::test_logs_an_error_on_purpose" not in out
    assert "ERROR ::test_warning_is_fine" not in out
    assert "a slot failed" in out
    assert "ValueError: boom" in out
