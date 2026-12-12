"""Gate 1 (g) of the Milestone 6 contract (section 9): the frozen-app wiring of wave 1.

* **About** (4.5.5, 5.1): the dialog the main window's About action opens shows "Show Licence
  Files" (with its exact accessible name, tooltip and label) when ``runtime.licenses_dir`` is
  replaced by an existing folder, and the button opens that folder through the window's real
  opener chain (``main_window._open_url`` -> ``external.open_url`` -> the desktop). The same
  through the *real* ``runtime.licenses_dir()`` with a fake frozen bundle (``sys.frozen`` and
  ``sys._MEIPASS``), with and without a ``licenses`` folder in it. On a fake frozen Linux the
  click ends in a detached ``xdg-open`` of that folder (a path with a space and a non-ASCII
  letter) whose environment has the user's original ``LD_LIBRARY_PATH`` and no bundle variable.
* **external_environ** (3.12, rule 93): for a fake frozen Linux environment (the bootloader's
  ``LD_LIBRARY_PATH`` with ``LD_LIBRARY_PATH_ORIG``, the runtime hook's ``QT_PLUGIN_PATH``,
  ``_PYI_*`` names) it returns the original ``LD_LIBRARY_PATH`` and none of the others, through
  the real ``is_frozen``/``bundle_root`` and with explicit arguments; plus the edges a string
  test can get wrong (a sibling folder whose name starts like the bundle's, ``..`` and ``//``
  in a path, a user's own plugin folder, names that only contain ``_PYI_``).
* **needs_reexec** (3.4): False for a frozen darwin process with
  ``XPC_SERVICE_NAME=application.org.tinyh5.TinyH5.1.2`` (positional, keyword and through the
  real ``is_frozen``), True for the same process without it or with a label that merely starts
  like TinyH5's; and ``app.apply_allocator_policy`` then neither ``execv``s nor sets the
  re-exec marks, and logs the LaunchServices line of 3.4 exactly.

No program is started: ``os.execv``, ``shutil.which``, ``QDesktopServices`` and the
``QProcess`` factory are replaced, and every fake frozen state is undone before the test ends.
"""

from __future__ import annotations

import contextlib
import logging
import os
import shutil
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any, ClassVar

import pytest
import shiboken6
from PySide6.QtCore import QProcessEnvironment, QUrl
from PySide6.QtWidgets import QLabel, QPushButton
from pytestqt.qtbot import QtBot

import tinyh5.ui.main_window as main_window_module
from tinyh5 import app as app_module
from tinyh5.services import runtime
from tinyh5.ui import external
from tinyh5.ui.about import LICENSES_BUTTON_NAME, AboutDialog

pytestmark = pytest.mark.gui

LAUNCHSERVICES_LABEL = "application.org.tinyh5.TinyH5.1.2"
WAIT_MS = 10_000
#: The fake Linux and macOS bundle paths below are POSIX paths; on a Windows host ``pathlib``
#: turns them into backslash paths, which no frozen Linux or macOS process ever sees.
posix_paths = pytest.mark.skipif(
    sys.platform == "win32", reason="a POSIX bundle path cannot be a pathlib.Path on Windows"
)


# ---------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------
class FakeDesktop:
    """Stands for ``QDesktopServices`` inside ``ui/external``: records the URLs."""

    opened: ClassVar[list[QUrl]] = []

    @classmethod
    def openUrl(cls, url: QUrl) -> bool:  # noqa: N802  (Qt's name)
        cls.opened.append(QUrl(url))
        return True


class FakeProcess:
    """Stands for the ``QProcess`` that starts ``xdg-open``."""

    made: ClassVar[list[FakeProcess]] = []

    def __init__(self) -> None:
        self.program = ""
        self.arguments: list[str] = []
        self.environment: dict[str, str] = {}
        self.detached = 0
        FakeProcess.made.append(self)

    def setProgram(self, program: str) -> None:  # noqa: N802
        self.program = program

    def setArguments(self, arguments: list[str]) -> None:  # noqa: N802
        self.arguments = list(arguments)

    def setProcessEnvironment(self, environment: QProcessEnvironment) -> None:  # noqa: N802
        names: list[str] = environment.keys()  # QProcessEnvironment is not iterable
        self.environment = {name: environment.value(name) for name in names}

    def startDetached(self) -> bool:  # noqa: N802
        self.detached += 1
        return True


@pytest.fixture
def fakes(monkeypatch: pytest.MonkeyPatch) -> None:
    FakeDesktop.opened = []
    FakeProcess.made = []
    monkeypatch.setattr(external, "QDesktopServices", FakeDesktop)
    monkeypatch.setattr(external, "_process_factory", FakeProcess)


@contextlib.contextmanager
def fake_frozen(bundle: Path) -> Iterator[pytest.MonkeyPatch]:
    """``sys.frozen`` and ``sys._MEIPASS`` as PyInstaller's bootloader sets them, undone on
    exit (kept short: nothing else in the test process may see a frozen interpreter)."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(sys, "frozen", True, raising=False)
        patch.setattr(sys, "_MEIPASS", str(bundle), raising=False)
        yield patch


def open_about(qtbot: QtBot, window: Any) -> AboutDialog:
    window.registry.action("help.about").trigger()
    dialog = window.findChild(AboutDialog, "aboutDialog")
    assert isinstance(dialog, AboutDialog)
    qtbot.waitUntil(dialog.isVisible, timeout=WAIT_MS)
    return dialog


def close_about(qtbot: QtBot, dialog: AboutDialog) -> None:
    dialog.close()  # deleted on close: the next About action builds a new dialog
    qtbot.waitUntil(lambda: not shiboken6.isValid(dialog), timeout=WAIT_MS)


def licence_button(dialog: AboutDialog) -> QPushButton:
    button = dialog.findChild(QPushButton, LICENSES_BUTTON_NAME)
    assert isinstance(button, QPushButton)
    return button


def licence_label(dialog: AboutDialog) -> QLabel:
    label = dialog.findChild(QLabel, "aboutLicencesNote")
    assert isinstance(label, QLabel)
    return label


def assert_button_shown(dialog: AboutDialog) -> None:
    """5.1's exact texts, visible."""
    button = licence_button(dialog)
    assert button.isVisible()
    assert button.text() == "Show Licence Files"
    assert button.accessibleName() == "Show licence files"
    assert button.toolTip() == "Open the folder with the full licence texts"
    label = licence_label(dialog)
    assert label.isVisible()
    assert label.text() == (
        "The installers include the full licence texts and how to replace the Qt libraries."
    )


def make_bundle(tmp_path: Path, *, licences: bool) -> Path:
    """A fake ``_MEIPASS`` (macOS layout, in a folder with a space and a non-ASCII letter)."""
    bundle = tmp_path / "Apps Ü" / "TinyH5.app" / "Contents" / "Frameworks"
    bundle.mkdir(parents=True)
    if licences:
        (bundle / "licenses").mkdir()
        (bundle / "licenses" / "THIRD_PARTY_NOTICES.txt").write_text("notices\n", "utf-8")
    return bundle


# ---------------------------------------------------------------------------------------------
# the About dialog through the main window's action
# ---------------------------------------------------------------------------------------------
def test_about_through_the_window_shows_the_licence_button(
    qtbot: QtBot,
    main_window: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fakes: None,
) -> None:
    """``runtime.licenses_dir`` replaced by an existing folder: the window's About shows the
    button, and its click goes through the real opener chain to the desktop with the folder."""
    folder = tmp_path / "Apps Ü" / "TinyH5.app" / "Contents" / "Resources" / "licenses"
    folder.mkdir(parents=True)
    monkeypatch.setattr(runtime, "licenses_dir", lambda: folder)
    dialog = open_about(qtbot, main_window)
    assert dialog.licenses_dir() == folder
    assert_button_shown(dialog)
    licence_button(dialog).click()
    assert [Path(url.toLocalFile()) for url in FakeDesktop.opened] == [folder]
    assert FakeProcess.made == []  # from source: no xdg-open, whatever the platform
    close_about(qtbot, dialog)

    monkeypatch.setattr(runtime, "licenses_dir", lambda: None)
    dialog = open_about(qtbot, main_window)
    assert licence_button(dialog).isHidden()
    assert licence_label(dialog).isHidden()
    close_about(qtbot, dialog)


def test_about_through_the_real_licenses_dir_of_a_fake_bundle(
    qtbot: QtBot, main_window: Any, tmp_path: Path, fakes: None
) -> None:
    """Not a replaced ``licenses_dir``: the real one, on a fake frozen bundle. The frozen state
    lasts only while the About action builds the dialog (``trigger`` is synchronous)."""
    bundle = make_bundle(tmp_path, licences=True)
    action = main_window.registry.action("help.about")
    with fake_frozen(bundle):
        assert runtime.is_frozen()
        assert runtime.bundle_root() == bundle
        assert runtime.licenses_dir() == bundle / "licenses"
        action.trigger()
    assert not runtime.is_frozen()
    dialog = main_window.findChild(AboutDialog, "aboutDialog")
    assert isinstance(dialog, AboutDialog)
    qtbot.waitUntil(dialog.isVisible, timeout=WAIT_MS)
    assert dialog.licenses_dir() == bundle / "licenses"
    assert_button_shown(dialog)
    licence_button(dialog).click()
    assert [Path(url.toLocalFile()) for url in FakeDesktop.opened] == [bundle / "licenses"]
    close_about(qtbot, dialog)

    empty = make_bundle(tmp_path / "second", licences=False)
    with fake_frozen(empty):
        assert runtime.licenses_dir() is None  # a frozen bundle without the folder
        action.trigger()
    dialog = main_window.findChild(AboutDialog, "aboutDialog")
    assert isinstance(dialog, AboutDialog)
    qtbot.waitUntil(dialog.isVisible, timeout=WAIT_MS)
    assert dialog.licenses_dir() is None
    assert licence_button(dialog).isHidden()
    close_about(qtbot, dialog)


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="no frozen Linux app runs on Windows: the fake bundle must be a real folder (the About "
    "dialog finds its licences on disk), and a Windows folder's drive colon splits the "
    "':'-separated Linux search paths this test cleans (test_external covers the cleaning there)",
)
def test_licence_button_on_frozen_linux_starts_xdg_open_with_a_clean_environment(
    qtbot: QtBot,
    main_window: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fakes: None,
) -> None:
    """The two halves of (g) joined: the About button of a frozen AppImage opens the licence
    folder with ``xdg-open`` (detached, the exact local path) in the environment of
    ``runtime.external_environ()``: the user's own ``LD_LIBRARY_PATH``, no bundle variable."""
    bundle = tmp_path / ".mount_TinyH5 Ü" / "usr" / "lib" / "tinyh5" / "_internal"
    (bundle / "licenses").mkdir(parents=True)
    action = main_window.registry.action("help.about")
    with fake_frozen(bundle):
        action.trigger()
    dialog = main_window.findChild(AboutDialog, "aboutDialog")
    assert isinstance(dialog, AboutDialog)
    qtbot.waitUntil(dialog.isVisible, timeout=WAIT_MS)
    assert_button_shown(dialog)

    searched: list[str | None] = []

    def fake_which(cmd: str, mode: int = os.F_OK | os.X_OK, path: str | None = None) -> str:
        assert cmd == "xdg-open"
        searched.append(path)
        return "/usr/bin/xdg-open"

    with fake_frozen(bundle) as patch:
        patch.setenv("LD_LIBRARY_PATH", f"{bundle}:/opt/site lib/x86_64")
        patch.setenv("LD_LIBRARY_PATH_ORIG", "/opt/site lib/x86_64")
        patch.setenv("QT_PLUGIN_PATH", f"{bundle}/PySide6/Qt/plugins")
        patch.setenv("_PYI_APPLICATION_HOME_DIR", str(bundle))
        patch.setenv("_PYI_PARENT_PROCESS_LEVEL", "0")
        patch.setenv("_PYI_ARCHIVE_FILE", str(bundle.parent / "TinyH5"))
        patch.setenv("PYINSTALLER_RESET_ENVIRONMENT", "1")
        patch.setenv("PATH", "/usr/local/bin:/usr/bin:/bin")
        patch.setattr(shutil, "which", fake_which)
        patch.setattr(sys, "platform", "linux")
        licence_button(dialog).click()

    assert FakeDesktop.opened == []
    assert len(FakeProcess.made) == 1
    process = FakeProcess.made[0]
    assert process.program == "xdg-open"
    assert process.arguments == [str(bundle / "licenses")]
    assert process.detached == 1
    env = process.environment
    assert env["LD_LIBRARY_PATH"] == "/opt/site lib/x86_64"
    assert env["PATH"] == "/usr/local/bin:/usr/bin:/bin"
    leaked = sorted(
        name
        for name in env
        if name.startswith("_PYI_")
        or name in ("LD_LIBRARY_PATH_ORIG", "QT_PLUGIN_PATH", "PYINSTALLER_RESET_ENVIRONMENT")
    )
    assert leaked == []
    assert all(str(bundle) not in value for value in env.values())
    assert searched == ["/usr/local/bin:/usr/bin:/bin"]  # xdg-open looked up on the clean PATH
    close_about(qtbot, dialog)


# ---------------------------------------------------------------------------------------------
# runtime.external_environ for a fake frozen Linux
# ---------------------------------------------------------------------------------------------
LINUX_BUNDLE = "/tmp/.mount_TinyH5Xa1b2c/usr/lib/tinyh5/_internal"


def frozen_linux_environ() -> dict[str, str]:
    return {
        "LD_LIBRARY_PATH": f"{LINUX_BUNDLE}:/home/u/lib:/opt/cuda/lib64",
        "LD_LIBRARY_PATH_ORIG": "/home/u/lib:/opt/cuda/lib64",
        "QT_PLUGIN_PATH": f"{LINUX_BUNDLE}/PySide6/Qt/plugins",
        "QML2_IMPORT_PATH": f"{LINUX_BUNDLE}/PySide6/Qt/qml",
        "_PYI_APPLICATION_HOME_DIR": LINUX_BUNDLE,
        "_PYI_ARCHIVE_FILE": "/tmp/.mount_TinyH5Xa1b2c/usr/lib/tinyh5/TinyH5",
        "_PYI_PARENT_PROCESS_LEVEL": "1",
        "_PYI_LINUX_PROCESS_NAME": "TinyH5",
        "PYINSTALLER_RESET_ENVIRONMENT": "1",
        "APPIMAGE": "/home/u/Apps Ü/TinyH5-0.1.0-linux-x86_64.AppImage",
        "APPDIR": "/tmp/.mount_TinyH5Xa1b2c",
        "HOME": "/home/u",
        "PATH": "/home/u/bin:/usr/bin:/bin",
        "LANG": "de_DE.UTF-8",
        "MY_PYI_SETTING": "keep",
        "TINYH5_NOTE": "é",
    }


EXPECTED_LINUX = {
    "LD_LIBRARY_PATH": "/home/u/lib:/opt/cuda/lib64",
    "APPIMAGE": "/home/u/Apps Ü/TinyH5-0.1.0-linux-x86_64.AppImage",
    "APPDIR": "/tmp/.mount_TinyH5Xa1b2c",
    "HOME": "/home/u",
    "PATH": "/home/u/bin:/usr/bin:/bin",
    "LANG": "de_DE.UTF-8",
    "MY_PYI_SETTING": "keep",
    "TINYH5_NOTE": "é",
}


@posix_paths
def test_external_environ_frozen_linux_through_the_real_bundle_root() -> None:
    environ = frozen_linux_environ()
    before = dict(environ)
    with fake_frozen(Path(LINUX_BUNDLE)):
        got = runtime.external_environ(environ, platform="linux")
    assert got == EXPECTED_LINUX
    assert environ == before  # the caller's mapping is not changed
    assert got is not environ


@posix_paths
def test_external_environ_frozen_linux_with_explicit_arguments() -> None:
    got = runtime.external_environ(
        frozen_linux_environ(), platform="linux", frozen=True, root=Path(LINUX_BUNDLE)
    )
    assert got == EXPECTED_LINUX


@posix_paths
def test_external_environ_reads_os_environ_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    for name, value in frozen_linux_environ().items():
        monkeypatch.setenv(name, value)
    with fake_frozen(Path(LINUX_BUNDLE)):
        got = runtime.external_environ(platform="linux")
    assert got["LD_LIBRARY_PATH"] == "/home/u/lib:/opt/cuda/lib64"
    for name in (
        "LD_LIBRARY_PATH_ORIG",
        "QT_PLUGIN_PATH",
        "QML2_IMPORT_PATH",
        "PYINSTALLER_RESET_ENVIRONMENT",
    ):
        assert name not in got, name
    assert not [name for name in got if name.startswith("_PYI_")]
    assert got["MY_PYI_SETTING"] == "keep"


@posix_paths
def test_external_environ_without_an_original_library_path() -> None:
    environ = frozen_linux_environ()
    del environ["LD_LIBRARY_PATH_ORIG"]
    environ["LD_LIBRARY_PATH"] = LINUX_BUNDLE
    got = runtime.external_environ(environ, platform="linux", frozen=True, root=Path(LINUX_BUNDLE))
    assert "LD_LIBRARY_PATH" not in got
    assert "LD_LIBRARY_PATH_ORIG" not in got


@posix_paths
@pytest.mark.parametrize(
    ("plugin_path", "expected"),
    [
        # the bundle's folder written with "//", "." and ".." still lies inside it
        (f"{LINUX_BUNDLE}//PySide6/./Qt/plugins", None),
        (f"{LINUX_BUNDLE}/PySide6/Qt/plugins/", None),
        (f"{LINUX_BUNDLE}/PySide6/../PySide6/Qt/plugins", None),
        (LINUX_BUNDLE, None),
        # a sibling whose name starts like the bundle's is the user's, not the bundle's
        (f"{LINUX_BUNDLE}_extra/plugins", f"{LINUX_BUNDLE}_extra/plugins"),
        (f"{LINUX_BUNDLE}2/plugins", f"{LINUX_BUNDLE}2/plugins"),
        # ".." leaving the bundle is outside it
        (f"{LINUX_BUNDLE}/../../share/qt/plugins", f"{LINUX_BUNDLE}/../../share/qt/plugins"),
        # the user's own folder survives, the bundle's entry goes
        (f"/home/u/qtplugins:{LINUX_BUNDLE}/PySide6/Qt/plugins", "/home/u/qtplugins"),
        (f"{LINUX_BUNDLE}/PySide6/Qt/plugins:/home/u/qtplugins", "/home/u/qtplugins"),
    ],
)
def test_external_environ_plugin_path_edges(plugin_path: str, expected: str | None) -> None:
    environ = {"QT_PLUGIN_PATH": plugin_path, "PATH": "/usr/bin"}
    got = runtime.external_environ(environ, platform="linux", frozen=True, root=Path(LINUX_BUNDLE))
    assert got.get("QT_PLUGIN_PATH") == expected
    assert got["PATH"] == "/usr/bin"


def test_external_environ_from_source_is_an_unchanged_copy() -> None:
    environ = frozen_linux_environ()
    assert not runtime.is_frozen()
    got = runtime.external_environ(environ, platform="linux")
    assert got == environ
    assert got is not environ


@posix_paths
def test_external_environ_frozen_macos_keeps_ld_library_path() -> None:
    """Only Linux restores ``LD_LIBRARY_PATH`` (the bootloader sets it only there); macOS still
    loses the bundle's plugin path and the bootloader's names."""
    environ = frozen_linux_environ()
    bundle = "/Applications/TinyH5.app/Contents/Frameworks"
    environ["QT_PLUGIN_PATH"] = f"{bundle}/PySide6/Qt/plugins"
    got = runtime.external_environ(environ, platform="darwin", frozen=True, root=Path(bundle))
    assert got["LD_LIBRARY_PATH"] == environ["LD_LIBRARY_PATH"]
    assert got["LD_LIBRARY_PATH_ORIG"] == environ["LD_LIBRARY_PATH_ORIG"]
    assert "QT_PLUGIN_PATH" not in got
    assert not [name for name in got if name.startswith("_PYI_")]
    assert "PYINSTALLER_RESET_ENVIRONMENT" not in got


# ---------------------------------------------------------------------------------------------
# needs_reexec and the LaunchServices skip
# ---------------------------------------------------------------------------------------------
def test_needs_reexec_false_for_a_launchservices_launch_of_the_frozen_app() -> None:
    environ = {runtime.XPC_SERVICE_ENV: LAUNCHSERVICES_LABEL, "HOME": "/Users/u"}
    assert sys.executable
    assert runtime.needs_reexec(environ, "darwin", True) is False
    assert runtime.needs_reexec(environ=environ, platform="darwin", frozen=True) is False
    with fake_frozen(Path("/Applications/TinyH5.app/Contents/Frameworks")):
        assert runtime.needs_reexec(environ, "darwin") is False
        assert runtime.needs_reexec(environ, "darwin", None) is False
    # not vacuous: the same frozen process re-execs without the label, or with another's
    assert runtime.needs_reexec({"HOME": "/Users/u"}, "darwin", True) is True
    for label in (
        "application.org.tinyh5.TinyH5Viewer.1.2",
        "application.org.tinyh5.TinyH5",
        "application.com.example.Other.1.2",
        "0",
    ):
        assert runtime.needs_reexec({runtime.XPC_SERVICE_ENV: label}, "darwin", True), label
    # and the label never turns a re-exec on where none is due
    assert runtime.needs_reexec({**environ, "MallocLargeCache": "0"}, "darwin", True) is False
    assert runtime.needs_reexec(environ, "linux", True) is False


def test_apply_allocator_policy_skips_the_reexec_of_a_launchservices_launch(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    calls: list[tuple[str, list[str], dict[str, str]]] = []
    marks = (runtime.MALLOC_LARGE_CACHE_ENV, runtime.REEXEC_MARK_ENV, runtime.PYI_RESET_ENV)

    def fake_execv(path: str, argv: list[str]) -> None:
        # os.environ, not a dict copy of it: on Windows its names ignore case and a copy has
        # them upper-cased ("MALLOCLARGECACHE")
        env = {name: os.environ[name] for name in marks if name in os.environ}
        calls.append((path, list(argv), env))
        raise OSError("execv replaced by the test")

    monkeypatch.setattr(os, "execv", fake_execv)
    monkeypatch.delenv(runtime.MALLOC_LARGE_CACHE_ENV, raising=False)
    monkeypatch.delenv(runtime.REEXEC_GUARD_ENV, raising=False)
    monkeypatch.delenv(runtime.REEXEC_MARK_ENV, raising=False)
    monkeypatch.delenv(runtime.PYI_RESET_ENV, raising=False)
    monkeypatch.setenv(runtime.XPC_SERVICE_ENV, LAUNCHSERVICES_LABEL)
    caplog.set_level(logging.INFO, logger="tinyh5.app")
    with fake_frozen(Path("/Applications/TinyH5.app/Contents/Frameworks")):
        applied = app_module.apply_allocator_policy("darwin")
    assert applied is False
    assert calls == []
    assert runtime.REEXEC_MARK_ENV not in os.environ
    assert runtime.PYI_RESET_ENV not in os.environ
    assert runtime.MALLOC_LARGE_CACHE_ENV not in os.environ
    messages = [r.getMessage() for r in caplog.records if r.name == "tinyh5.app"]
    assert (
        "allocator policy: MallocLargeCache=unset; started by LaunchServices without "
        "LSEnvironment, not re-executing"
    ) in messages
    assert not [m for m in messages if "re-executing the app" in m]

    # control: a terminal launch of the same frozen app does re-exec, with both marks set
    caplog.clear()
    monkeypatch.delenv(runtime.XPC_SERVICE_ENV)
    with fake_frozen(Path("/Applications/TinyH5.app/Contents/Frameworks")):
        applied = app_module.apply_allocator_policy("darwin")
    assert applied is False  # the replaced execv failed
    assert len(calls) == 1
    path, argv, env = calls[0]
    assert path == sys.executable
    assert argv[0] == sys.executable
    assert env[runtime.MALLOC_LARGE_CACHE_ENV] == "0"
    assert env[runtime.REEXEC_MARK_ENV] == "1"
    assert env[runtime.PYI_RESET_ENV] == "1"
    for name in marks:
        assert name not in os.environ, f"{name} not restored after the failed execv"


def test_launchservices_prefix_is_tinyh5_bundle_id() -> None:
    """3.4: the prefix is ``f"application.{APP_ID}."`` (the app id read from the file-type
    table, not retyped), and the window asks this very module for ``licenses_dir``."""
    from tinyh5.services.associations import APP_ID

    expected_prefix = f"application.{APP_ID}."
    assert expected_prefix == runtime.LAUNCHSERVICES_PREFIX
    assert LAUNCHSERVICES_LABEL.startswith(runtime.LAUNCHSERVICES_PREFIX)
    assert vars(main_window_module)["runtime"] is runtime  # the window's licenses_dir source
