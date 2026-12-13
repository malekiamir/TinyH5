"""The About dialog's Milestone 6 parts (contract 4.5.5, 5.1, 8.2 "test_about.py").

Every text of 5.1 as gate 1 extended it (the new notice rows, colorama's and the AppImage
runtime's among them, the extended NumPy, HDF5, Qt and hdf5plugin notes, the Qt third-party link
and ICU sentence, the "Show Licence Files" button and its label); the button hidden without a
licence folder and shown, opening the folder through the dialog's opener, with one; the dialog
opened through the main window's About action with ``runtime.licenses_dir`` replaced by an
existing folder shows the button (the wiring of 4.5.5); the notices cover a literal list equal
to ``ship.licenses.RUNTIME_DISTS`` (not imported: another wave-1 agent's module, rule 91; gate 1
(e) compares the two) plus Python and the PyInstaller bootloader; ``app_version()`` is
``tinyh5.__version__``; the default opener is ``external.open_url``.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
from PySide6.QtCore import QUrl
from PySide6.QtWidgets import QPushButton, QWidget
from pytestqt.qtbot import QtBot

import tinyh5
from tinyh5.services import runtime
from tinyh5.services.paths import AppPaths
from tinyh5.ui import about, external
from tinyh5.ui.about import (
    LICENSES_BUTTON_NAME,
    LICENSES_NOTE_TEXT,
    QT_ICU_TEXT,
    QT_THIRD_PARTY_URL,
    AboutDialog,
    app_version,
    notices_html,
)

pytestmark = pytest.mark.gui

#: ``ship.licenses.RUNTIME_DISTS`` of contract 4.6.5 with colorama (gate 1 (e): pyqtgraph
#: imports it), written out (rule 91).
RUNTIME_DISTS = (
    "tinyh5",
    "h5py",
    "hdf5plugin",
    "numpy",
    "PySide6-Essentials",
    "shiboken6",
    "pyqtgraph",
    "platformdirs",
    "colorama",
)
#: The notice row (``<b>`` component) that covers each distribution and installer part.
COVERED_BY = {
    "tinyh5": None,  # the dialog's own first line: "TinyH5 is free software under the MIT License"
    "h5py": "h5py",
    "hdf5plugin": "hdf5plugin",
    "numpy": "NumPy",
    "PySide6-Essentials": "Qt for Python (PySide6) and Qt",
    "shiboken6": "Qt for Python (PySide6) and Qt",
    "pyqtgraph": "pyqtgraph",
    "platformdirs": "platformdirs",
    "colorama": "colorama",
    "Python": "Python",
    "PyInstaller bootloader": "PyInstaller bootloader",
}

NEW_ROWS = [
    "pyqtgraph: MIT License.",
    "colorama: BSD 3-Clause License. Used by pyqtgraph.",
    (
        "Python: Python Software Foundation License Version 2. The Python interpreter and "
        "standard library are part of the installers, with the libraries built into them "
        "(OpenSSL under the Apache License 2.0, libffi, expat, SQLite and others), whose "
        "licences are among the installers' licence files."
    ),
    (
        "PyInstaller bootloader: GPL 2.0 or later with the PyInstaller bootloader exception. "
        "The small program that starts TinyH5 in the installers; the exception allows "
        "distributing it with any program."
    ),
    (
        "AppImage runtime (Linux): MIT License. The small program that starts the Linux "
        "AppImage; it includes libfuse (LGPL 2.1), squashfuse, zstd, zlib, mimalloc and musl. "
        "The AppImage also carries libraries of the system it was built on (X11 and Wayland "
        "helpers, xkbcommon, D-Bus, zstd); all their licences are among the installers' licence "
        "files."
    ),
]
NOTES = [
    (
        "NumPy bundles OpenBLAS (BSD 3-Clause) and, on some platforms, the GNU Fortran runtime "
        "(GPL 3.0 with the GCC Runtime Library Exception)."
    ),
    (
        "h5py also bundles zlib (zlib License) on macOS and Windows, and libaec (BSD 2-Clause "
        "License) for SZIP on Linux."
    ),
    (
        "Qt's own third-party components are listed at "
        "https://doc.qt.io/qt-6/licenses-used-in-qt.html; the installers include their licence "
        "texts. On Linux the installers also include ICU, which Qt uses there (Unicode License)."
    ),
    (
        "Each compression filter's licence, and those of the libraries it embeds, are among the "
        "installers' licence files."
    ),
]


def plain(html: str) -> str:
    """The text of the notices HTML with tags dropped and entities decoded, on one line."""
    import html as html_module

    text = re.sub(r"<[^>]+>", "", html)
    return " ".join(html_module.unescape(text).split())


@pytest.fixture
def dialog_parent(qtbot: QtBot) -> QWidget:
    parent = QWidget()
    qtbot.addWidget(parent)
    return parent


def make_dialog(
    parent: QWidget, tmp_path: Path, *, licenses_dir: Path | None, opened: list[QUrl] | None = None
) -> AboutDialog:
    paths = AppPaths(tmp_path / "config", tmp_path / "log", tmp_path / "cache")

    def record(url: QUrl) -> bool:
        assert opened is not None
        opened.append(url)
        return True

    kwargs: dict[str, Any] = {"licenses_dir": licenses_dir}
    if opened is not None:
        kwargs["open_url"] = record
    return AboutDialog(paths, {"python": "3.12.11"}, parent, **kwargs)


def test_notices_hold_every_text_of_5_1() -> None:
    text = plain(notices_html())
    for row in NEW_ROWS:
        assert row in text
    for note in NOTES:
        assert note in text
    # the new rows come after the existing ones, in the order of 5.1
    names = ("platformdirs: ", "pyqtgraph: ", "colorama: ", "Python: ", "PyInstaller bootloader: ")
    order = [text.index(name) for name in names]
    order.append(text.index("AppImage runtime (Linux): "))
    assert order == sorted(order)
    assert QT_ICU_TEXT in text
    # the Qt row: its note, the third-party sentence, then the LGPL links (unchanged)
    qt = text.index("Qt for Python (PySide6) and Qt: ")
    third = text.index("Qt's own third-party components")
    rights = text.index("Your rights under the LGPLv3: ")
    assert qt < third < rights


def test_the_qt_third_party_url_is_an_underlined_link() -> None:
    html = notices_html()
    assert QT_THIRD_PARTY_URL == "https://doc.qt.io/qt-6/licenses-used-in-qt.html"
    link = (
        f'<a href="{QT_THIRD_PARTY_URL}" style="text-decoration: underline">'
        f"{QT_THIRD_PARTY_URL}</a>"
    )
    assert link in html
    assert html.count('style="text-decoration: underline"') == 3  # with the two LGPL links


def test_notices_cover_the_runtime_distributions() -> None:
    """Every distribution the installers carry (4.6.5's ``RUNTIME_DISTS``, as a literal) and
    the Python runtime and the bootloader have a notice; PySide6-Essentials and shiboken6 are
    the Qt for Python row."""
    assert tuple(name for name in COVERED_BY if name in RUNTIME_DISTS) == RUNTIME_DISTS
    assert set(COVERED_BY) == {*RUNTIME_DISTS, "Python", "PyInstaller bootloader"}
    html = notices_html()
    components = re.findall(r"<li><b>([^<]+)</b>:", html)
    for name, component in COVERED_BY.items():
        if component is None:
            assert "TinyH5 is free software under the MIT License" in html, name
        else:
            assert component.replace("'", "&#x27;") in components, name


def test_the_button_is_hidden_without_a_licence_folder(
    qtbot: QtBot, dialog_parent: QWidget, tmp_path: Path
) -> None:
    opened: list[QUrl] = []
    dialog = make_dialog(dialog_parent, tmp_path, licenses_dir=None, opened=opened)
    dialog.show()
    qtbot.waitExposed(dialog)
    button = dialog.findChild(QPushButton, LICENSES_BUTTON_NAME)
    assert button is dialog.licenses_button
    assert button.isHidden()
    assert dialog.licenses_label.isHidden()
    assert dialog.licenses_dir() is None
    dialog.show_licence_files()  # nothing to open
    assert opened == []
    dialog.close()


def test_the_button_opens_the_licence_folder(
    qtbot: QtBot, dialog_parent: QWidget, tmp_path: Path
) -> None:
    folder = tmp_path / "Apps Ü" / "TinyH5.app" / "Contents" / "Resources" / "licenses"
    folder.mkdir(parents=True)
    opened: list[QUrl] = []
    dialog = make_dialog(dialog_parent, tmp_path, licenses_dir=folder, opened=opened)
    dialog.show()
    qtbot.waitExposed(dialog)
    button = dialog.findChild(QPushButton, LICENSES_BUTTON_NAME)
    assert isinstance(button, QPushButton)
    assert button.isVisible()
    assert button.text() == "Show Licence Files"
    assert button.accessibleName() == "Show licence files"
    assert button.toolTip() == "Open the folder with the full licence texts"
    assert dialog.licenses_label.isVisible()
    assert dialog.licenses_label.text() == LICENSES_NOTE_TEXT
    assert LICENSES_NOTE_TEXT == (
        "The installers include the full licence texts and how to replace the Qt libraries."
    )
    assert LICENSES_BUTTON_NAME == "aboutLicencesButton"
    button.click()
    assert [Path(url.toLocalFile()) for url in opened] == [folder]
    dialog.close()


@pytest.mark.allow_logged_errors  # the failing opener is logged on purpose
def test_a_failing_opener_is_logged(
    qtbot: QtBot, dialog_parent: QWidget, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    paths = AppPaths(tmp_path / "config", tmp_path / "log", tmp_path / "cache")

    def broken(_url: QUrl) -> bool:
        raise OSError("no desktop")

    dialog = AboutDialog(paths, {}, dialog_parent, open_url=broken, licenses_dir=tmp_path)
    qtbot.addWidget(dialog)
    dialog.show_licence_files()
    assert "opening the licence folder failed" in caplog.text


def test_the_default_opener_is_external_open_url(
    dialog_parent: QWidget, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    opened: list[QUrl] = []

    def fake_open(url: QUrl) -> bool:
        opened.append(url)
        return True

    monkeypatch.setattr(external, "open_url", fake_open)
    dialog = make_dialog(dialog_parent, tmp_path, licenses_dir=tmp_path)
    dialog.show_licence_files()
    dialog.show_log_folder()
    assert [Path(url.toLocalFile()) for url in opened] == [tmp_path, tmp_path / "log"]
    dialog.deleteLater()


def test_app_version_is_the_package_version(dialog_parent: QWidget, tmp_path: Path) -> None:
    assert app_version() == tinyh5.__version__
    dialog = make_dialog(dialog_parent, tmp_path, licenses_dir=None)
    assert dialog.title.text() == f"TinyH5 {tinyh5.__version__}"
    assert dialog.version_text().startswith(f"TinyH5 {tinyh5.__version__}\n")
    assert not hasattr(about, "importlib")  # the metadata is read once, by tinyh5 itself
    dialog.deleteLater()


def test_the_window_passes_the_licence_folder(
    qtbot: QtBot, main_window: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """4.5.5: the dialog the main window's About action opens gets ``runtime.licenses_dir()``:
    from source no "Show Licence Files"; with it replaced by an existing folder the button is
    visible and opens the folder through the window's opener (``main_window._open_url``)."""
    import shiboken6

    import tinyh5.ui.main_window as main_window_module

    opened: list[QUrl] = []

    def record(url: QUrl) -> bool:
        opened.append(url)
        return True

    monkeypatch.setattr(main_window_module, "_open_url", record)
    action = main_window.registry.action("help.about")
    assert action.isEnabled()
    assert runtime.licenses_dir() is None
    action.trigger()
    source_dialog = main_window.findChild(AboutDialog, "aboutDialog")
    assert isinstance(source_dialog, AboutDialog)
    qtbot.waitUntil(source_dialog.isVisible, timeout=10_000)
    assert source_dialog.licenses_dir() is None
    assert source_dialog.licenses_button.isHidden()
    source_dialog.close()  # deleted on close: the next About builds a new dialog
    qtbot.waitUntil(lambda: not shiboken6.isValid(source_dialog), timeout=10_000)

    folder = tmp_path / "bundle" / "licenses"
    folder.mkdir(parents=True)
    monkeypatch.setattr(runtime, "licenses_dir", lambda: folder)
    action.trigger()
    dialog = main_window.findChild(AboutDialog, "aboutDialog")
    assert isinstance(dialog, AboutDialog)
    qtbot.waitUntil(dialog.isVisible, timeout=10_000)
    assert dialog.licenses_dir() == folder
    button = dialog.findChild(QPushButton, LICENSES_BUTTON_NAME)
    assert isinstance(button, QPushButton)
    assert button.isVisible()
    button.click()
    assert [Path(url.toLocalFile()) for url in opened] == [folder]
    dialog.close()
