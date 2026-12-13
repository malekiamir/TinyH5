"""The desktop opener ``ui/external.open_url`` (Milestone 6 contract 3.12, 4.5.6, 8.2).

From source (and on macOS) it calls ``QDesktopServices.openUrl``; a frozen Linux app with
``xdg-open`` on the external ``PATH`` starts it detached through a ``QProcess`` with the
environment of ``runtime.external_environ()`` (no bundle ``LD_LIBRARY_PATH``, no
``QT_PLUGIN_PATH``, no ``_PYI_*``) and the local path of a file URL or the encoded URL; without
``xdg-open`` it falls back to ``QDesktopServices``; a frozen Windows app opens inside
``runtime.dll_directory_reset()``; ``main_window._open_url`` delegates to it. The tests replace
``runtime.is_frozen``/``bundle_root``, ``sys.platform``, ``shutil.which``, ``QDesktopServices``
and the ``QProcess`` factory: no program is started.
"""

from __future__ import annotations

import contextlib
import shutil
import sys
from collections.abc import Iterator
from pathlib import PurePosixPath
from typing import Any, ClassVar

import pytest
from PySide6.QtCore import QProcessEnvironment, QUrl

import tinyh5.ui.main_window as main_window_module
from tinyh5.services import runtime
from tinyh5.ui import external

pytestmark = pytest.mark.gui

BUNDLE = "/tmp/.mount_TinyH5ab/usr/lib/tinyh5/_internal"
XDG_OPEN_PATH = "/usr/bin/xdg-open"


class FakeDesktop:
    """Stands for ``QDesktopServices``: records the URLs and whether the DLL directory was
    reset at that moment."""

    opened: ClassVar[list[tuple[str, bool]]] = []
    result: ClassVar[bool] = True
    in_reset: ClassVar[bool] = False

    @classmethod
    def openUrl(cls, url: QUrl) -> bool:  # noqa: N802  (Qt's name)
        cls.opened.append((url.toString(), cls.in_reset))
        return cls.result


class FakeProcess:
    """Stands for the ``QProcess`` that starts ``xdg-open``."""

    made: ClassVar[list[FakeProcess]] = []
    started_result: ClassVar[Any] = True

    def __init__(self) -> None:
        self.program: str | None = None
        self.arguments: list[str] | None = None
        self.environment: QProcessEnvironment | None = None
        self.detached = 0
        self.made.append(self)

    def setProgram(self, program: str) -> None:  # noqa: N802
        self.program = program

    def setArguments(self, arguments: list[str]) -> None:  # noqa: N802
        self.arguments = list(arguments)

    def setProcessEnvironment(self, environment: QProcessEnvironment) -> None:  # noqa: N802
        self.environment = environment

    def startDetached(self) -> Any:  # noqa: N802
        self.detached += 1
        return self.started_result


@pytest.fixture
def fakes(monkeypatch: pytest.MonkeyPatch) -> None:
    FakeDesktop.opened = []
    FakeDesktop.result = True
    FakeDesktop.in_reset = False
    FakeProcess.made = []
    FakeProcess.started_result = True
    monkeypatch.setattr(external, "QDesktopServices", FakeDesktop)
    monkeypatch.setattr(external, "_process_factory", FakeProcess)


def frozen_linux(monkeypatch: pytest.MonkeyPatch, *, which: str | None = XDG_OPEN_PATH) -> None:
    """A frozen AppImage's process: the bootloader's library path, the runtime hook's plugin
    path and the bootloader's own variables."""
    monkeypatch.setattr(runtime, "is_frozen", lambda: True)
    # A frozen Linux process's bundle root is a POSIX path; a PurePosixPath keeps it one on a
    # Windows host too (a pathlib.Path there would turn BUNDLE into a backslash path).
    monkeypatch.setattr(runtime, "bundle_root", lambda: PurePosixPath(BUNDLE))
    monkeypatch.setenv("LD_LIBRARY_PATH", f"{BUNDLE}:/opt/site/lib")
    monkeypatch.setenv("LD_LIBRARY_PATH_ORIG", "/opt/site/lib")
    monkeypatch.setenv("QT_PLUGIN_PATH", f"{BUNDLE}/PySide6/Qt/plugins")
    monkeypatch.setenv("_PYI_APPLICATION_HOME_DIR", BUNDLE)
    monkeypatch.setenv("_PYI_PARENT_PROCESS_LEVEL", "0")
    monkeypatch.setenv("TINYH5_EXTERNAL_KEEP", "é")
    searched: list[str | None] = []

    def fake_which(cmd: str, mode: int = 0, path: str | None = None) -> str | None:
        assert cmd == "xdg-open"
        searched.append(path)
        return which

    monkeypatch.setattr(shutil, "which", fake_which)
    monkeypatch.setattr(sys, "platform", "linux")


def test_from_source_the_desktop_opens_it(fakes: None) -> None:
    url = QUrl("https://www.qt.io/licensing/open-source-lgpl-obligations")
    assert runtime.is_frozen() is False
    assert external.open_url(url) is True
    assert FakeDesktop.opened == [(url.toString(), False)]
    assert FakeProcess.made == []
    FakeDesktop.result = False
    assert external.open_url(QUrl.fromLocalFile("/tmp/x")) is False


def test_frozen_macos_asks_launchservices(fakes: None, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runtime, "is_frozen", lambda: True)
    monkeypatch.setattr(sys, "platform", "darwin")
    url = QUrl.fromLocalFile("/Applications/TinyH5.app/Contents/Resources/licenses")
    assert external.open_url(url) is True
    monkeypatch.undo()
    assert FakeDesktop.opened == [(url.toString(), False)]
    assert FakeProcess.made == []


def test_frozen_linux_starts_xdg_open_with_the_external_environment(
    fakes: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    frozen_linux(monkeypatch)
    folder = "/home/jörg/.local/state/TinyH5/log dir"
    ok = external.open_url(QUrl.fromLocalFile(folder))
    monkeypatch.undo()
    assert ok is True
    assert FakeDesktop.opened == []
    (process,) = FakeProcess.made
    assert process.program == "xdg-open"
    assert process.arguments == [folder]  # the local path, not a file:// URL
    assert process.detached == 1
    env = process.environment
    assert env is not None
    assert env.value("LD_LIBRARY_PATH") == "/opt/site/lib"  # the bootloader's original
    for name in ("LD_LIBRARY_PATH_ORIG", "QT_PLUGIN_PATH", "_PYI_APPLICATION_HOME_DIR"):
        assert not env.contains(name), name
    assert not any(entry.startswith("_PYI_") for entry in env.keys())  # noqa: SIM118  (Qt's)
    assert BUNDLE not in "\n".join(env.toStringList())
    assert env.value("TINYH5_EXTERNAL_KEEP") == "é"
    assert env.contains("PATH")


def test_frozen_linux_passes_a_web_url_encoded(
    fakes: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    frozen_linux(monkeypatch)
    ok = external.open_url(QUrl("https://doc.qt.io/qt-6/licenses used ü.html?a=1 2"))
    monkeypatch.undo()
    assert ok is True
    (process,) = FakeProcess.made
    assert process.arguments == ["https://doc.qt.io/qt-6/licenses%20used%20%C3%BC.html?a=1%202"]


@pytest.mark.parametrize("result", [False, (False, 0), (True, 4242)])
def test_frozen_linux_reports_whether_xdg_open_started(
    fakes: None, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, result: Any
) -> None:
    frozen_linux(monkeypatch)
    FakeProcess.started_result = result
    ok = external.open_url(QUrl.fromLocalFile("/tmp/x"))
    monkeypatch.undo()
    expected = bool(result[0]) if isinstance(result, tuple) else bool(result)
    assert ok is expected
    assert FakeDesktop.opened == []
    assert ("could not start xdg-open" in caplog.text) is not expected


def test_frozen_linux_without_xdg_open_falls_back(
    fakes: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    frozen_linux(monkeypatch, which=None)
    url = QUrl.fromLocalFile("/tmp/licenses")
    ok = external.open_url(url)
    monkeypatch.undo()
    assert ok is True
    assert FakeProcess.made == []
    assert FakeDesktop.opened == [(url.toString(), False)]


def test_frozen_windows_opens_inside_the_dll_directory_reset(
    fakes: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    resets: list[str] = []

    @contextlib.contextmanager
    def fake_reset() -> Iterator[None]:
        resets.append("enter")
        FakeDesktop.in_reset = True
        try:
            yield
        finally:
            FakeDesktop.in_reset = False
            resets.append("exit")

    monkeypatch.setattr(runtime, "is_frozen", lambda: True)
    monkeypatch.setattr(runtime, "dll_directory_reset", fake_reset)
    monkeypatch.setattr(sys, "platform", "win32")
    url = QUrl.fromLocalFile(r"C:\Program Files\TinyH5 Prüfung\_internal\licenses")
    ok = external.open_url(url)
    monkeypatch.undo()
    assert ok is True
    assert FakeDesktop.opened == [(url.toString(), True)]  # opened while the reset held
    assert resets == ["enter", "exit"]
    assert FakeProcess.made == []


def test_source_windows_needs_no_reset(fakes: None, monkeypatch: pytest.MonkeyPatch) -> None:
    def no_reset() -> Any:
        raise AssertionError("dll_directory_reset is for frozen apps only")

    monkeypatch.setattr(runtime, "dll_directory_reset", no_reset)
    monkeypatch.setattr(sys, "platform", "win32")
    ok = external.open_url(QUrl("https://code.qt.io/"))
    monkeypatch.undo()
    assert ok is True
    assert FakeDesktop.opened == [("https://code.qt.io/", False)]


def test_main_window_open_url_delegates(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[QUrl] = []

    def fake_open(url: QUrl) -> bool:
        seen.append(url)
        return False

    monkeypatch.setattr(external, "open_url", fake_open)
    url = QUrl.fromLocalFile("/tmp/Apps Ü")
    assert main_window_module._open_url(url) is False
    assert seen == [url]


def test_the_default_factory_is_qprocess() -> None:
    from PySide6.QtCore import QProcess

    assert external._process_factory is QProcess
    assert external.XDG_OPEN == "xdg-open"
