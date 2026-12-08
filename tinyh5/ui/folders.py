"""The folder a save dialog starts in when no folder is remembered: the plot and image exports'
``plot/export_dir`` and the data export's ``export/dir`` empty or gone (UI thread)."""

from __future__ import annotations

import os

from PySide6.QtCore import QDir, QStandardPaths

__all__ = ["default_save_folder"]


def _documents_location() -> str:
    return QStandardPaths.writableLocation(QStandardPaths.StandardLocation.DocumentsLocation)


def default_save_folder() -> str:
    """The Documents folder, or the home folder when there is none. ``QStandardPaths`` names
    ``~/Documents`` on Linux whether or not it exists (a minimal desktop, a CI runner), and a
    ``QFileDialog`` asked to open a missing folder stays in the last folder any file dialog
    showed. One ``stat``, when a save dialog opens with no folder remembered."""
    documents = _documents_location()
    if documents and os.path.isdir(documents):
        return documents
    return QDir.homePath()
