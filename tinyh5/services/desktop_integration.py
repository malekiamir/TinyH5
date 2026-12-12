"""Linux per-user desktop integration of the TinyH5 AppImage (Milestone 6 contract 4.5.3, 6.4;
Qt-free).

An AppImage registers nothing when it runs: no menu entry, icon, MIME type or default. On
request, ``TinyH5-<v>-linux-x86_64.AppImage --install-desktop-integration`` adds, for the current
user only:

* ``<data_home>/applications/org.tinyh5.TinyH5.desktop``: the desktop entry of
  ``packaging/linux/org.tinyh5.TinyH5.desktop`` (:func:`desktop_entry`) with ``Exec`` and
  ``TryExec`` naming the AppImage's current path;
* ``<data_home>/icons/hicolor/<n>x<n>/apps/org.tinyh5.TinyH5.png`` for the eight sizes of
  ``tinyh5/resources/app/``;
* ``<data_home>/mime/packages/org.tinyh5.TinyH5.xml``: the shared-mime-info package of
  ``packaging/linux/org.tinyh5.TinyH5.xml`` (:func:`mime_package`);

then refreshes the desktop's databases with ``update-mime-database`` and
``update-desktop-database`` (best effort: only the tools found on ``PATH``, 30 s each). TinyH5
then appears under "Open With" for HDF5, HDF and NetCDF files; the desktop, not TinyH5, decides
the default: nothing here writes ``mimeapps.list`` (rule 86). Moving the AppImage breaks the
entry until the option runs again; ``--remove-desktop-integration`` deletes exactly those files
and refreshes the databases again.

The icon cache (gate 2 review, amending contract 4.5.3): GTK trusts
``<data_home>/icons/hicolor/icon-theme.cache`` while the cache is not older than the hicolor
folder itself, and does not look at the size folders. A cache that TinyH5 created would therefore
hide icons that other programs later put into existing size folders, and it would outlive
``--remove-desktop-integration``. So TinyH5 never creates one (the policy of xdg-utils'
``xdg-icon-resource``): when icon files were written or removed, the hicolor folder's time is
renewed (running programs rescan it, and an existing cache counts as outdated), and
``gtk-update-icon-cache -f -t <data_home>/icons/hicolor`` runs only when that folder already
holds a cache.

``<data_home>`` is ``$XDG_DATA_HOME`` when it names an absolute folder, else
``~/.local/share`` (XDG Base Directory specification). The updaters are programs outside the
bundle, so they run with ``runtime.external_environ()``: without the bundle's
``LD_LIBRARY_PATH``, ``QT_PLUGIN_PATH`` or ``_PYI_*`` variables (rule 93).

``app.main`` calls :func:`run_cli` before logging and Qt start; it prints the texts of contract
5.3 (stdout; errors on stderr) and returns the process's exit code.

The module imports only the standard library and Qt-free TinyH5 modules (architecture rule R6).
"""

from __future__ import annotations

import contextlib
import os
import shutil
import string
import subprocess
import sys
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from importlib.resources import files
from pathlib import Path
from typing import Any, Final, Literal, TextIO

from tinyh5.services import runtime
from tinyh5.services.associations import APP_ID, LINUX_MIME_TYPES

__all__ = [
    "APPIMAGE_ENV",
    "DESKTOP_FILE",
    "ICON_CACHE",
    "ICON_SIZES",
    "MIME_FILE",
    "UPDATER_TIMEOUT_S",
    "XDG_DATA_HOME_ENV",
    "data_home",
    "desktop_entry",
    "icon_files",
    "install",
    "mime_package",
    "remove",
    "run_cli",
]

#: The desktop entry's file name (the desktop id ``org.tinyh5.TinyH5`` plus ``.desktop``).
DESKTOP_FILE: Final = f"{APP_ID}.desktop"
#: The shared-mime-info package's file name.
MIME_FILE: Final = f"{APP_ID}.xml"
#: The icon sizes installed into the hicolor theme (the committed ``tinyh5-<n>.png`` files).
ICON_SIZES: Final = (16, 24, 32, 48, 64, 128, 256, 512)
#: How long each desktop-database updater may run.
UPDATER_TIMEOUT_S: Final = 30.0
#: The AppImage runtime sets this to the AppImage's absolute path.
APPIMAGE_ENV: Final = "APPIMAGE"
#: The XDG base directory of user data.
XDG_DATA_HOME_ENV: Final = "XDG_DATA_HOME"
#: GTK's icon cache in the hicolor folder; TinyH5 refreshes one that exists, never creates one.
ICON_CACHE: Final = "icon-theme.cache"

#: The desktop entry's fixed keys (contract 5.4, 6.4), in the committed file's order; ``Exec`` and
#: ``TryExec`` follow ``Comment``.
_NAME: Final = "TinyH5"
_GENERIC_NAME: Final = "HDF5 Viewer"
_COMMENT: Final = "Browse, inspect and plot HDF5 files of any size"
_CATEGORIES: Final = "Science;DataVisualization;Qt;"
_KEYWORDS: Final = "HDF5;h5;NetCDF;viewer;data;"
#: Characters a bare ``Exec`` program name may hold without quoting (the AppDir's ``tinyh5``).
_PLAIN_EXEC: Final = frozenset(string.ascii_letters + string.digits + "._+-")
#: Inside a quoted ``Exec`` argument these characters take a backslash (Desktop Entry spec).
_EXEC_QUOTED: Final = frozenset('"`$\\')
#: The shared-mime-info namespace.
_MIME_NS: Final = "http://www.freedesktop.org/standards/shared-mime-info"
#: The committed icon PNGs (``tinyh5/resources/app/tinyh5-<n>.png``).
_ICON_DIR: Final = files("tinyh5.resources") / "app"

#: The texts of contract 5.3.
_INSTALLED: Final = (
    "Added TinyH5 to your applications and file types ({n} files under {home}). It will open "
    '.h5, .hdf5 and .he5 files when you choose it in "Open With"; your desktop decides the '
    "default."
)
_REMOVED: Final = "Removed TinyH5's desktop integration ({n} files)."
_NOT_INSTALLED: Final = "TinyH5's desktop integration was not installed."
_NOT_APPIMAGE: Final = (
    "Desktop integration is for the TinyH5 AppImage: run this option from the AppImage itself."
)
_NOT_LINUX: Final = (
    "Desktop integration is for Linux; on {platform} the installer registers TinyH5."
)
_TOOL_MISSING: Final = "Note: {tool} was not found; the file types appear after your next log-in."
_TOOL_FAILED: Final = "Note: {tool} failed; the file types appear after your next log-in."
_WRITE_FAILED: Final = "Desktop integration failed: {error}"
_NOT_UTF8: Final = (
    "the AppImage's path is not UTF-8 text, which a desktop entry needs; move the AppImage to "
    "a folder whose name is UTF-8 and run this option again"
)
#: Platform names for the "not Linux" text.
_PLATFORM_NAMES: Final[Mapping[str, str]] = {"darwin": "macOS", "win32": "Windows"}

type Runner = Callable[..., Any]


#: The hicolor icon theme folder, relative to ``<data_home>``.
_HICOLOR: Final = ("icons", "hicolor")


@dataclass(frozen=True, slots=True)
class _Updater:
    """One desktop-database updater: the program and its arguments below ``<data_home>``."""

    tool: str
    args: tuple[str, ...]
    folder: tuple[str, ...]  #: the folder it refreshes, relative to ``<data_home>``
    #: Run only when the folder already holds this file (the icon cache, module notes).
    only_with: str | None = None


#: Run in this order after an install or a removal (contract 4.5.3 as amended by gate 2).
_UPDATERS: Final = (
    _Updater("update-mime-database", (), ("mime",)),
    _Updater("update-desktop-database", (), ("applications",)),
    _Updater("gtk-update-icon-cache", ("-f", "-t"), _HICOLOR, only_with=ICON_CACHE),
)


@dataclass(slots=True)
class _Outcome:
    """What an install or a removal did: the integration's files and the updater notes."""

    files: list[Path]
    notes: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------------------------
# the texts
# ---------------------------------------------------------------------------------------------
def _escape_string(value: str) -> str:
    """A Desktop Entry *string* value: backslash, newline, tab and carriage return escaped."""
    return (
        value.replace("\\", "\\\\").replace("\n", "\\n").replace("\t", "\\t").replace("\r", "\\r")
    )


def _exec_program(path: str) -> str:
    """``path`` as the first ``Exec`` argument: a bare program name as it is; anything else in
    double quotes with ``"``, `````, ``$`` and ``\\`` escaped, ``%`` doubled (a literal percent),
    then escaped as a string value (so a backslash becomes four, as the spec requires)."""
    if path and set(path) <= _PLAIN_EXEC:
        return path
    quoted = "".join("\\" + ch if ch in _EXEC_QUOTED else ch for ch in path)
    return _escape_string('"' + quoted.replace("%", "%%") + '"')


def desktop_entry(exec_path: str) -> str:
    """The desktop entry of contract 6.4 for the program ``exec_path``.

    ``desktop_entry("tinyh5")`` is ``packaging/linux/org.tinyh5.TinyH5.desktop`` (the AppDir's
    entry); for an AppImage path ``Exec="<path>" %F`` (quoted and escaped per the Desktop Entry
    specification, so spaces, quotes, ``$`` and backslashes survive) and ``TryExec=<path>``."""
    lines = (
        "[Desktop Entry]",
        "Type=Application",
        f"Name={_NAME}",
        f"GenericName={_GENERIC_NAME}",
        f"Comment={_COMMENT}",
        f"Exec={_exec_program(exec_path)} %F",
        f"TryExec={_escape_string(exec_path)}",
        f"Icon={APP_ID}",
        "Terminal=false",
        f"Categories={_CATEGORIES}",
        f"MimeType={''.join(f'{mime};' for mime in LINUX_MIME_TYPES)}",
        f"Keywords={_KEYWORDS}",
        f"StartupWMClass={_NAME}",
    )
    return "\n".join(lines) + "\n"


def mime_package() -> str:
    """The shared-mime-info package of contract 6.4 (``packaging/linux/org.tinyh5.TinyH5.xml``):
    ``application/x-hdf5`` for ``*.he5`` as a sub-class of ``application/x-hdf`` (no magic: other
    applications' files are detected as before), and a ``*.nc4`` glob for
    ``application/x-netcdf``."""
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<mime-info xmlns="{_MIME_NS}">\n'
        '  <mime-type type="application/x-hdf5">\n'
        "    <comment>HDF5 file</comment>\n"
        '    <sub-class-of type="application/x-hdf"/>\n'
        '    <glob pattern="*.he5"/>\n'
        "  </mime-type>\n"
        '  <mime-type type="application/x-netcdf">\n'
        '    <glob pattern="*.nc4"/>\n'
        "  </mime-type>\n"
        "</mime-info>\n"
    )


# ---------------------------------------------------------------------------------------------
# the files
# ---------------------------------------------------------------------------------------------
def data_home(environ: Mapping[str, str] | None = None) -> Path:
    """``$XDG_DATA_HOME`` when it is an absolute path, else ``~/.local/share`` (a relative value
    is invalid and ignored, as the XDG Base Directory specification says)."""
    source = os.environ if environ is None else environ
    value = source.get(XDG_DATA_HOME_ENV, "")
    if value and os.path.isabs(value):
        return Path(value)
    return Path.home() / ".local" / "share"


def icon_files(home: Path) -> list[Path]:
    """The hicolor icon paths below ``home`` (a data home), one per :data:`ICON_SIZES`."""
    hicolor = home.joinpath(*_HICOLOR)
    return [hicolor / f"{n}x{n}" / "apps" / f"{APP_ID}.png" for n in ICON_SIZES]


def _targets(home: Path) -> list[tuple[Path, Callable[[], bytes]]]:
    """Every file of the integration below ``home`` with a function giving its bytes."""
    targets: list[tuple[Path, Callable[[], bytes]]] = []
    for size, path in zip(ICON_SIZES, icon_files(home), strict=True):
        source = _ICON_DIR / f"tinyh5-{size}.png"
        targets.append((path, source.read_bytes))
    targets.append((home / "mime" / "packages" / MIME_FILE, lambda: mime_package().encode()))
    return targets


def _write_if_changed(path: Path, data: bytes) -> bool:
    """Write ``data`` to ``path`` (mode 644) through a temporary file in the same folder and
    ``os.replace``; a file that already holds ``data`` is left alone (a second install changes
    nothing). True when the file was written."""
    try:
        if path.read_bytes() == data:
            return False
    except OSError:
        pass
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return True


def _run_updaters(home: Path, run: Runner, *, icons_changed: bool) -> list[str]:
    """Run each updater found on ``PATH`` (the outside programs' environment, rule 93) for its
    folder below ``home``, the icon cache's only where one exists, after renewing the hicolor
    folder's time when ``icons_changed`` (module notes); returns a note for each one that is
    missing or failed."""
    if icons_changed:
        with contextlib.suppress(OSError):  # best effort, like the updaters
            os.utime(home.joinpath(*_HICOLOR))
    env = runtime.external_environ(platform=sys.platform)
    notes: list[str] = []
    for updater in _UPDATERS:
        folder = home.joinpath(*updater.folder)
        if updater.only_with is not None and not (folder / updater.only_with).is_file():
            continue  # no cache: GTK reads the folders themselves, and none is created
        program = shutil.which(updater.tool, path=env.get("PATH", os.defpath))
        if program is None:
            notes.append(_TOOL_MISSING.format(tool=updater.tool))
            continue
        argv = [program, *updater.args, str(folder)]
        try:
            done = run(
                argv,
                env=env,
                timeout=UPDATER_TIMEOUT_S,
                check=False,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except (OSError, subprocess.SubprocessError):
            notes.append(_TOOL_FAILED.format(tool=updater.tool))
            continue
        if getattr(done, "returncode", 0) != 0:
            notes.append(_TOOL_FAILED.format(tool=updater.tool))
    return notes


def _install(appimage: Path, home: Path, run: Runner) -> _Outcome:
    try:
        entry = desktop_entry(str(appimage)).encode("utf-8")
    except UnicodeEncodeError as exc:  # a folder name in another encoding (Linux allows any)
        raise UnicodeError(_NOT_UTF8) from exc
    desktop = home / "applications" / DESKTOP_FILE
    _write_if_changed(desktop, entry)
    written = [desktop]
    icons = set(icon_files(home))
    icons_changed = False
    for path, data in _targets(home):
        if _write_if_changed(path, data()) and path in icons:
            icons_changed = True
        written.append(path)
    return _Outcome(written, _run_updaters(home, run, icons_changed=icons_changed))


def _remove(home: Path, run: Runner) -> _Outcome:
    removed: list[Path] = []
    for path in [home / "applications" / DESKTOP_FILE, *(p for p, _ in _targets(home))]:
        try:
            path.unlink()
        except FileNotFoundError:
            continue
        removed.append(path)
    if not removed:
        return _Outcome(removed)
    icons_changed = bool(set(removed) & set(icon_files(home)))
    return _Outcome(removed, _run_updaters(home, run, icons_changed=icons_changed))


def install(
    appimage: Path, *, home: Path | None = None, run: Runner = subprocess.run
) -> list[Path]:
    """Add TinyH5 to the user's applications and file types (module notes): the desktop entry
    for ``appimage``, the eight icons and the MIME package below ``home`` (default
    :func:`data_home`), then the updaters through ``run`` (``subprocess.run``'s signature).
    Returns the integration's files (all of them, also those a repeated install left as they
    were). Raises ``OSError`` when a file cannot be written and ``UnicodeError`` (before
    writing anything) when ``appimage`` is not UTF-8 text, which a desktop entry must be."""
    return _install(appimage, data_home() if home is None else home, run).files


def remove(*, home: Path | None = None, run: Runner = subprocess.run) -> list[Path]:
    """Delete exactly the files :func:`install` writes below ``home`` (default
    :func:`data_home`) and, when one was there, run the updaters again. Returns the deleted
    files (none: the integration was not installed). Raises ``OSError`` when a file cannot be
    deleted."""
    return _remove(data_home() if home is None else home, run).files


# ---------------------------------------------------------------------------------------------
# the command line
# ---------------------------------------------------------------------------------------------
def _say(text: str, stream: TextIO | None) -> None:
    """Print one line to ``stream`` when there is one (a GUI launcher may give none)."""
    if stream is None:
        return
    try:
        stream.write(text + "\n")
        stream.flush()
    except (OSError, ValueError):  # closed, a broken pipe, or a character it cannot encode
        pass


def run_cli(action: Literal["install", "remove"], *, run: Runner = subprocess.run) -> int:
    """``--install-desktop-integration`` / ``--remove-desktop-integration`` (contract 5.3):
    Linux only (else exit 2), and installing needs the ``APPIMAGE`` variable of the AppImage
    runtime naming an existing AppImage file (else exit 2). Prints what was done and a note per
    updater that was missing or failed (exit 0); a file that cannot be written or deleted, a
    missing home folder or an AppImage path that is not UTF-8 is an error (exit 1). ``run`` runs
    the updaters (tests replace it)."""
    platform = sys.platform
    if not platform.startswith("linux"):
        name = _PLATFORM_NAMES.get(platform, platform)
        _say(_NOT_LINUX.format(platform=name), sys.stderr)
        return 2
    appimage = os.environ.get(APPIMAGE_ENV, "")
    if action == "install" and not (os.path.isabs(appimage) and os.path.isfile(appimage)):
        _say(_NOT_APPIMAGE, sys.stderr)
        return 2
    try:
        home = data_home()
        if action == "install":
            outcome = _install(Path(appimage), home, run)
            _say(_INSTALLED.format(n=len(outcome.files), home=home), sys.stdout)
        else:
            outcome = _remove(home, run)
            if outcome.files:
                _say(_REMOVED.format(n=len(outcome.files)), sys.stdout)
            else:
                _say(_NOT_INSTALLED, sys.stdout)
    # RuntimeError: no home folder to be found; UnicodeError: an AppImage path that is not
    # UTF-8 (a desktop entry is UTF-8 only)
    except (OSError, RuntimeError, UnicodeError) as exc:
        _say(_WRITE_FAILED.format(error=exc), sys.stderr)
        return 1
    for note in outcome.notes:
        _say(note, sys.stdout)
    return 0
