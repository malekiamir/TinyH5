"""The About dialog: versions, the log folder and third-party licence notices (contract 4.17).

Non-modal: the window shows it with ``show()`` (never ``exec()`` [S8]; ``open()`` would make
it window-modal). The version block (TinyH5, Python,
NumPy, h5py, HDF5, hdf5plugin, Qt, PySide6 and the platform) is the same text that "Copy
Details" of the error dialog copies (:func:`tinyh5.ui.crash.version_block`); library versions
come from ``tinyh5.core.util.library_versions()`` because only core may import h5py and
hdf5plugin. PySide6 is LGPLv3: the notice names the licence, links the obligations page and the
Qt source, and says that the Qt libraries ship as separate, replaceable files. UI thread.

Milestone 6 (contract 4.5.5, 5.1, as gate 1 extended it): the notices also name pyqtgraph and
colorama (which pyqtgraph imports), the Python runtime, the PyInstaller bootloader and the Linux
AppImage runtime that the installers carry, NumPy's and h5py's bundled libraries, Qt's own
third-party components and ICU (Linux); a frozen app's dialog has "Show Licence Files", which
opens the bundle's licence folder (``licenses_dir``, from ``runtime.licenses_dir()``). Links and
folders open through ``external.open_url`` (rule 93), unless the window passes its own opener.
"""

from __future__ import annotations

import html
import logging
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Final

import PySide6
from PySide6.QtCore import Qt, QUrl, qVersion
from PySide6.QtGui import QFont, QGuiApplication, QPalette
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

import tinyh5
from tinyh5.services.paths import AppPaths
from tinyh5.ui import external
from tinyh5.ui.theme.tokens import Space, Type
from tinyh5.ui.widgets.states import scaled_font

__all__ = [
    "LGPL_OBLIGATIONS_URL",
    "LICENSES_BUTTON_NAME",
    "LICENSES_NOTE_TEXT",
    "QT_ICU_TEXT",
    "QT_SOURCE_URL",
    "QT_THIRD_PARTY_URL",
    "AboutDialog",
    "app_version",
    "notices_html",
]

log = logging.getLogger(__name__)

LGPL_OBLIGATIONS_URL: Final = "https://www.qt.io/licensing/open-source-lgpl-obligations"
QT_SOURCE_URL: Final = "https://code.qt.io/"
#: Where Qt lists its own third-party components (Milestone 6, 5.1).
QT_THIRD_PARTY_URL: Final = "https://doc.qt.io/qt-6/licenses-used-in-qt.html"
#: The Qt row's sentence about ICU, which only the Linux Qt libraries carry (gate 1 (e)).
QT_ICU_TEXT: Final = (
    "On Linux the installers also include ICU, which Qt uses there (Unicode License)."
)
#: Object name of "Show Licence Files" (shown in a frozen app only; 4.5.5).
LICENSES_BUTTON_NAME: Final = "aboutLicencesButton"
#: The label beside it (5.1).
LICENSES_NOTE_TEXT: Final = (
    "The installers include the full licence texts and how to replace the Qt libraries."
)
_LINK_STYLE: Final = "text-decoration: underline"

#: Display names of the version keys, in the order shown.
_LABELS: Final = (
    ("python", "Python"),
    ("numpy", "NumPy"),
    ("h5py", "h5py"),
    ("hdf5", "HDF5"),
    ("hdf5plugin", "hdf5plugin"),
    ("qt", "Qt"),
    ("pyside6", "PySide6"),
    ("platform", "Platform"),
)

#: (component, licence, note). The bundled hdf5plugin filters keep their own licences; the
#: last rows name what the installers add (Milestone 6, 5.1, extended by gate 1: colorama and
#: the AppImage runtime).
_NOTICES: Final = (
    (
        "Qt for Python (PySide6) and Qt",
        "GNU Lesser General Public License v3 (LGPLv3)",
        (
            "TinyH5 uses the Qt libraries unmodified and ships them as separate shared "
            "libraries that can be replaced with another compatible build."
        ),
    ),
    ("h5py", "BSD 3-Clause License", ""),
    (
        "HDF5 (bundled with h5py)",
        "BSD-style HDF5 licence (The HDF Group)",
        (
            "h5py also bundles zlib (zlib License) on macOS and Windows, and libaec "
            "(BSD 2-Clause License) for SZIP on Linux."
        ),
    ),
    (
        "hdf5plugin",
        "MIT License",
        (
            "Its bundled compression filters keep their own licences: Blosc, Blosc2, LZ4, "
            "Zstd, Snappy and Bitshuffle (BSD/MIT), BZip2 (bzip2 licence), ZFP and SZ/SZ3 "
            "(BSD-style), FCIDECOMP and SPERR (BSD-style), HTJ2K/OpenJPH (BSD 2-Clause). "
            "Each compression filter's licence, and those of the libraries it embeds, are "
            "among the installers' licence files."
        ),
    ),
    (
        "NumPy",
        "BSD 3-Clause License",
        (
            "NumPy bundles OpenBLAS (BSD 3-Clause) and, on some platforms, the GNU Fortran "
            "runtime (GPL 3.0 with the GCC Runtime Library Exception)."
        ),
    ),
    ("platformdirs", "MIT License", ""),
    ("pyqtgraph", "MIT License", ""),
    ("colorama", "BSD 3-Clause License", "Used by pyqtgraph."),
    (
        "Python",
        "Python Software Foundation License Version 2",
        (
            "The Python interpreter and standard library are part of the installers, with the "
            "libraries built into them (OpenSSL under the Apache License 2.0, libffi, expat, "
            "SQLite and others), whose licences are among the installers' licence files."
        ),
    ),
    (
        "PyInstaller bootloader",
        "GPL 2.0 or later with the PyInstaller bootloader exception",
        (
            "The small program that starts TinyH5 in the installers; the exception allows "
            "distributing it with any program."
        ),
    ),
    (
        "AppImage runtime (Linux)",
        "MIT License",
        (
            "The small program that starts the Linux AppImage; it includes libfuse "
            "(LGPL 2.1), squashfuse, zstd, zlib, mimalloc and musl. The AppImage also carries "
            "libraries of the system it was built on (X11 and Wayland helpers, xkbcommon, "
            "D-Bus, zstd); all their licences are among the installers' licence files."
        ),
    ),
)


def app_version() -> str:
    """The TinyH5 version (``tinyh5.__version__``: the installed metadata, M6 4.1)."""
    return tinyh5.__version__


def _all_versions(versions: Mapping[str, str]) -> dict[str, str]:
    out = dict(versions)
    out.setdefault("qt", qVersion())
    out.setdefault("pyside6", str(PySide6.__version__))
    return out


def version_text(versions: Mapping[str, str]) -> str:
    """The copyable version block: ``TinyH5 x.y.z`` then one ``Name: version`` line each."""
    values = _all_versions(versions)
    lines = [f"TinyH5 {app_version()}"]
    for key, label in _LABELS:
        if key in values:
            lines.append(f"{label}: {values[key]}")
    lines.extend(
        f"{key}: {value}" for key, value in values.items() if key not in {k for k, _ in _LABELS}
    )
    return "\n".join(lines)


def _link(url: str) -> str:
    """An underlined link that shows its own URL."""
    return f'<a href="{url}" style="{_LINK_STYLE}">{url}</a>'


def notices_html() -> str:
    """Third-party notices as simple HTML (links underlined, reachable with Tab)."""
    parts = ["<p>TinyH5 is free software under the MIT License. It is built on:</p><ul>"]
    for component, licence, note in _NOTICES:
        item = f"<li><b>{html.escape(component)}</b>: {html.escape(licence)}."
        if note:
            item += f" {html.escape(note)}"
        if component.startswith("Qt for Python"):
            item += (
                " Qt's own third-party components are listed at "
                f"{_link(QT_THIRD_PARTY_URL)}; the installers include their licence texts. "
                f"{html.escape(QT_ICU_TEXT)}"
                f" Your rights under the LGPLv3: {_link(LGPL_OBLIGATIONS_URL)}. Qt source code: "
                f"{_link(QT_SOURCE_URL)}."
            )
        parts.append(item + "</li>")
    parts.append("</ul>")
    return "".join(parts)


class AboutDialog(QDialog):
    """About TinyH5 (objectName "aboutDialog"); non-modal, shown with ``show()``."""

    def __init__(
        self,
        paths: AppPaths,
        versions: Mapping[str, str],
        parent: QWidget,
        *,
        open_url: Callable[[QUrl], bool] | None = None,
        licenses_dir: Path | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("aboutDialog")
        self.setWindowTitle("About TinyH5")
        self.setModal(False)
        self.setWindowModality(Qt.WindowModality.NonModal)
        self._paths = paths
        self._versions = _all_versions(versions)
        self._open_url = open_url if open_url is not None else external.open_url
        self._licenses_dir = licenses_dir

        self.title = QLabel(f"TinyH5 {app_version()}")
        self.title.setObjectName("aboutTitle")
        self.title.setFont(scaled_font(self.font(), Type.TITLE_DELTA))
        self.subtitle = QLabel("A read-only HDF5 viewer that never loads more than it can afford.")
        self.subtitle.setWordWrap(True)
        self.subtitle.setForegroundRole(QPalette.ColorRole.PlaceholderText)  # secondary_text

        self.versions_view = QPlainTextEdit()
        self.versions_view.setObjectName("aboutVersions")
        self.versions_view.setAccessibleName("Versions")
        self.versions_view.setReadOnly(True)
        self.versions_view.setPlainText(self.version_text())
        lines = self.version_text().count("\n") + 1
        self.versions_view.setFixedHeight(
            lines * self.versions_view.fontMetrics().lineSpacing() + 2 * Space.S2
        )
        self.versions_view.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
            | Qt.TextInteractionFlag.TextSelectableByKeyboard
        )
        self.copy_button = QPushButton("Copy")
        self.copy_button.setAccessibleName("Copy versions")
        self.copy_button.setToolTip("Copy the versions to the clipboard")
        self.copy_button.clicked.connect(self.copy_versions)

        self.log_label = QLabel(f"Log folder: {paths.log_dir}")
        self.log_label.setObjectName("aboutLogFolder")
        self.log_label.setWordWrap(True)
        self.log_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
            | Qt.TextInteractionFlag.TextSelectableByKeyboard
        )
        self.log_button = QPushButton("Show Log Folder")
        self.log_button.setAccessibleName("Show log folder")
        self.log_button.clicked.connect(self.show_log_folder)

        self.notices = QTextBrowser()
        self.notices.setObjectName("aboutNotices")
        self.notices.setAccessibleName("Third-party licences")
        self.notices.setOpenExternalLinks(False)
        self.notices.setOpenLinks(False)
        self.notices.anchorClicked.connect(self._on_anchor)
        self.notices.setHtml(notices_html())
        self.notices.setMinimumHeight(10 * self.notices.fontMetrics().lineSpacing())

        # Milestone 6 (4.5.5, 5.1): a frozen app's licence folder; hidden from source
        self.licenses_label = QLabel(LICENSES_NOTE_TEXT)
        self.licenses_label.setObjectName("aboutLicencesNote")
        self.licenses_label.setWordWrap(True)
        self.licenses_button = QPushButton("Show Licence Files")
        self.licenses_button.setObjectName(LICENSES_BUTTON_NAME)
        self.licenses_button.setAccessibleName("Show licence files")
        self.licenses_button.setToolTip("Open the folder with the full licence texts")
        self.licenses_button.clicked.connect(self.show_licence_files)
        has_licenses = licenses_dir is not None
        self.licenses_label.setVisible(has_licenses)
        self.licenses_button.setVisible(has_licenses)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.close)
        close = buttons.button(QDialogButtonBox.StandardButton.Close)
        if close is not None:
            close.setAccessibleName("Close")

        copy_row = QHBoxLayout()
        copy_row.setContentsMargins(0, 0, 0, 0)
        copy_row.setSpacing(Space.S1)
        copy_row.addStretch(1)
        copy_row.addWidget(self.copy_button)
        log_row = QHBoxLayout()
        log_row.setContentsMargins(0, 0, 0, 0)
        log_row.setSpacing(Space.S1)
        log_row.addWidget(self.log_label, 1)
        log_row.addWidget(self.log_button)
        licenses_row = QHBoxLayout()
        licenses_row.setContentsMargins(0, 0, 0, 0)
        licenses_row.setSpacing(Space.S1)
        licenses_row.addWidget(self.licenses_label, 1)
        licenses_row.addWidget(self.licenses_button)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(Space.S3, Space.S3, Space.S3, Space.S3)
        layout.setSpacing(Space.S1)
        layout.addWidget(self.title)
        layout.addWidget(self.subtitle)
        layout.addSpacing(Space.S1)
        layout.addWidget(self.versions_view)
        layout.addLayout(copy_row)
        layout.addSpacing(Space.S1)
        layout.addLayout(log_row)
        layout.addSpacing(Space.S1)
        heading = QLabel("Third-party software")
        bold = QFont(self.font())
        bold.setBold(True)
        heading.setFont(bold)
        layout.addWidget(heading)
        layout.addWidget(self.notices, 1)
        layout.addLayout(licenses_row)
        layout.addWidget(buttons)
        self.resize(560, 620)

    # ------------------------------------------------------------------ API
    def version_text(self) -> str:
        return version_text(self._versions)

    def versions(self) -> dict[str, str]:
        return dict(self._versions)

    def copy_versions(self) -> None:
        clipboard = QGuiApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(self.version_text())

    def show_log_folder(self) -> None:
        try:
            self._paths.log_dir.mkdir(parents=True, exist_ok=True)
        except OSError:
            log.warning("could not create the log folder %s", self._paths.log_dir, exc_info=True)
        try:
            self._open_url(QUrl.fromLocalFile(str(self._paths.log_dir)))
        except Exception:
            log.exception("opening the log folder failed")

    def licenses_dir(self) -> Path | None:
        """The licence folder "Show Licence Files" opens (``None``: the button is hidden)."""
        return self._licenses_dir

    def show_licence_files(self) -> None:
        folder = self._licenses_dir
        if folder is None:
            return
        try:
            self._open_url(QUrl.fromLocalFile(str(folder)))
        except Exception:
            log.exception("opening the licence folder failed")

    def _on_anchor(self, url: QUrl) -> None:
        try:
            self._open_url(url)
        except Exception:
            log.exception("opening %s failed", url.toString())
