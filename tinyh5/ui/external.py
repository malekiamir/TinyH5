"""The desktop opener: URLs and folders (About links, Show Log Folder, Show Licence Files, Show in
Finder/Explorer) open through :func:`open_url` and nothing else (Milestone 6 contract 3.12,
4.5.6, rule 93).

A frozen app must not hand the bundle's library and plugin paths to the programs the desktop
starts for it [PY5]:

* frozen Linux, with ``xdg-open`` on the external ``PATH``: a detached ``QProcess`` runs
  ``xdg-open`` with the local path (a file URL) or the encoded URL, in the environment of
  ``runtime.external_environ()`` (``LD_LIBRARY_PATH`` back to the bootloader's saved value, no
  ``QT_PLUGIN_PATH``, no ``_PYI_*``). ``startDetached`` leaves no child to reap;
* frozen Windows: ``QDesktopServices.openUrl`` inside ``runtime.dll_directory_reset()``, so the
  started program does not search the bundle's folder for its DLLs;
* everywhere else (source runs, macOS, where LaunchServices starts the program and passes no
  environment; Linux without ``xdg-open``): ``QDesktopServices.openUrl``.

UI thread.
"""

from __future__ import annotations

import logging
import os
import shutil
import sys
from collections.abc import Callable
from typing import Final

from PySide6.QtCore import QProcess, QProcessEnvironment, QUrl
from PySide6.QtGui import QDesktopServices

from tinyh5.services import runtime

__all__ = ["XDG_OPEN", "open_url"]

log = logging.getLogger(__name__)

#: The freedesktop.org opener a frozen Linux app starts itself.
XDG_OPEN: Final = "xdg-open"

#: Builds the ``QProcess`` that starts ``xdg-open`` (tests replace it with a fake). The process
#: is a local of :func:`open_url` and is freed there, on the UI thread, once it has started
#: ``xdg-open`` detached (a detached program is not its child).
_process_factory: Callable[[], QProcess] = QProcess


def _argument(url: QUrl) -> str:
    """What ``xdg-open`` gets: the local path of a file URL, else the fully encoded URL."""
    if url.isLocalFile():
        return url.toLocalFile()
    return bytes(url.toEncoded().data()).decode("ascii")


def _start_xdg_open(url: QUrl, environ: dict[str, str]) -> bool:
    """Start ``xdg-open <url>`` detached with ``environ``; True when it started."""
    env = QProcessEnvironment()
    for name, value in environ.items():
        env.insert(name, value)
    process = _process_factory()
    process.setProgram(XDG_OPEN)
    process.setArguments([_argument(url)])
    process.setProcessEnvironment(env)
    started: object = process.startDetached()
    # PySide6 returns a bool here (its stubs say (bool, pid)); accept both
    ok = bool(started[0]) if isinstance(started, tuple) else bool(started)
    if not ok:
        log.warning("could not start %s for %s", XDG_OPEN, url.toDisplayString())
    return ok


def _desktop_open(url: QUrl) -> bool:
    return bool(QDesktopServices.openUrl(url))


def open_url(url: QUrl) -> bool:
    """Open ``url`` (a web page or a local file or folder) with the desktop; True when the
    desktop (or ``xdg-open``) accepted it. See the module notes for the frozen cases."""
    if runtime.is_frozen():
        platform = sys.platform
        if platform.startswith("linux"):
            environ = runtime.external_environ(platform=platform)
            if shutil.which(XDG_OPEN, path=environ.get("PATH", os.defpath)) is not None:
                return _start_xdg_open(url, environ)
        elif platform == "win32":
            with runtime.dll_directory_reset():
                return _desktop_open(url)
    return _desktop_open(url)
