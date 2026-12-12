"""Process-wide runtime configuration (Qt-free; contract 3.2).

``configure_runtime()`` is called by ``app.main`` and by the test fixture ``app_runtime``;
``freeze_gc()`` only by ``app.main``, after imports and before the window is shown.
``rotate_fault_log()`` and ``enable_fault_log()`` (contract 4.18 and 4.19) run in ``app.main``
before PySide6 is imported, so a crash while Qt starts is captured too; ``tinyh5.ui.crash``
re-exports them.

Allocator policy (M3 contract 3.7). On macOS every decode of a gzip chunk leaves about the
chunk's decoded size in the process footprint (libmalloc's large-allocation cache; +212 MB after
24 decodes of 8 MiB chunks, +0.0 MB with ``MallocLargeCache=0`` at the same speed) [RD8], and
libmalloc reads the variable only when a process starts. So:

* :func:`malloc_env` gives the variables a child process needs; ``WorkerClient`` applies them to
  ``os.environ`` only around each ``Process.start()`` and the memory-session child gets them in
  its environment;
* :func:`needs_reexec` and :func:`reexec_argv` let ``app.main`` re-execute the UI process once on
  macOS with the variable set (launch to ``main`` 39.6 ms instead of 20.0 ms [L1]);
* :func:`apply_malloc_policy` sets the glibc equivalent in-process on Linux (``mallopt``), so
  Linux needs no re-exec.

Frozen (PyInstaller) apps (Milestone 6 contract 3.4, 3.5, 3.12, rule 77). This is the only
module that reads ``sys.frozen`` or ``sys._MEIPASS``; everything else asks :func:`is_frozen`,
:func:`bundle_root`, :func:`licenses_dir`, :func:`external_environ` or
:func:`dll_directory_reset`. A frozen macOS app re-executes its own executable like a source run
(:func:`needs_reexec`), except when LaunchServices started it without the bundle's
``LSEnvironment``; programs outside the bundle (the desktop's URL opener, the Linux desktop
database updaters) get :func:`external_environ`, without the library and plugin paths the
bootloader and the runtime hook set for the bundle itself [PY5].

This module imports nothing heavy (``ctypes`` only inside :func:`apply_malloc_policy` and
:func:`_set_dll_directory`): ``app`` imports it before Qt, NumPy and h5py.
"""

from __future__ import annotations

import contextlib
import faulthandler
import gc
import logging
import ntpath
import os
import posixpath
import sys
import threading
from collections.abc import Iterator, Mapping, MutableMapping
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any, Final

if TYPE_CHECKING:
    # annotations only: ``paths`` imports platformdirs, which imports ctypes on Windows
    from tinyh5.services.paths import AppPaths

__all__ = [
    "BUNDLE_QT_ENV",
    "LAUNCHSERVICES_PREFIX",
    "MALLOC_LARGE_CACHE_ENV",
    "PYI_RESET_ENV",
    "REEXEC_GUARD_ENV",
    "REEXEC_MARK_ENV",
    "SWITCH_INTERVAL_S",
    "XPC_SERVICE_ENV",
    "apply_malloc_policy",
    "bundle_root",
    "configure_runtime",
    "dll_directory_reset",
    "enable_fault_log",
    "external_environ",
    "forget_bundle_qt_environ",
    "freeze_gc",
    "is_frozen",
    "licenses_dir",
    "malloc_env",
    "needs_reexec",
    "reexec_argv",
    "rotate_fault_log",
    "started_by_launchservices",
]

log = logging.getLogger(__name__)

#: The interpreter's thread switch interval. At the default 5 ms a Python-level stall behind the
#: I/O thread measured 7.6-8.8 ms; at 1 ms about 2.8 ms (p50 7.5 -> 1.5 ms), for about 1 % of
#: throughput [G13][Q19].
SWITCH_INTERVAL_S: Final = 0.001

#: Set (to any value) in the environment, it stops ``app.main`` re-executing the UI process
#: (``tests/conftest.py`` sets it for every test session, so an in-process ``app.main`` never
#: ``execv``s the pytest runner).
REEXEC_GUARD_ENV: Final = "TINYH5_NO_REEXEC"
#: The libmalloc variable of the macOS policy; read only when a process starts [RD8].
MALLOC_LARGE_CACHE_ENV: Final = "MallocLargeCache"
#: Set to ``"1"`` by ``app.apply_allocator_policy`` just before the re-exec, so the second image
#: (and the self-test's report, ``reexec``) knows it is one (M6 3.4).
REEXEC_MARK_ENV: Final = "TINYH5_REEXECED"
#: PyInstaller >= 6.9: set before a frozen app restarts its own executable, the bootloader of the
#: new image starts as a new top-level instance, not as a sub-process of the first [PY5]. The
#: second image removes it at once (``app.main``), so its worker and resource tracker start as
#: ordinary sub-processes.
PYI_RESET_ENV: Final = "PYINSTALLER_RESET_ENVIRONMENT"
#: launchd's job label of a process LaunchServices started; for TinyH5.app it starts with
#: :data:`LAUNCHSERVICES_PREFIX` (``f"application.{APP_ID}."``, APP_ID ``org.tinyh5.TinyH5``).
XPC_SERVICE_ENV: Final = "XPC_SERVICE_NAME"
LAUNCHSERVICES_PREFIX: Final = "application.org.tinyh5.TinyH5."
#: The variables that point Qt at the bundle's plugin and QML folders (the runtime hook sets
#: ``QT_PLUGIN_PATH``, M6 3.2); a program outside the bundle must not inherit them (3.12).
BUNDLE_QT_ENV: Final = ("QT_PLUGIN_PATH", "QML2_IMPORT_PATH")
#: The bootloader's own variables (``_PYI_APPLICATION_HOME_DIR``, ``_PYI_PARENT_PROCESS_LEVEL``,
#: ...), and the library path it prepends the bundle to on Linux, keeping the original [PY5].
_PYI_PREFIX: Final = "_PYI_"
_LD_LIBRARY_PATH: Final = "LD_LIBRARY_PATH"
_LD_LIBRARY_PATH_ORIG: Final = "LD_LIBRARY_PATH_ORIG"
#: The licence folder inside a bundle (M6 3.5).
_LICENSES_FOLDER: Final = "licenses"

#: glibc ``mallopt`` parameters (``<malloc.h>``): ``M_TRIM_THRESHOLD`` and ``M_MMAP_THRESHOLD``.
_M_TRIM_THRESHOLD: Final = -1
_M_MMAP_THRESHOLD: Final = -3
#: Blocks of 1 MiB or more are mapped, and so returned to the system when freed; the heap top is
#: trimmed above 4 MiB. Setting either value also stops glibc's dynamic threshold, which would
#: otherwise rise to the size of each freed decode buffer (up to 32 MiB) [mallopt(3)].
_MMAP_THRESHOLD_BYTES: Final = 1 << 20
_TRIM_THRESHOLD_BYTES: Final = 4 << 20

_freeze_lock = threading.Lock()
_frozen = False


def configure_runtime() -> None:
    """Apply the runtime settings of contract 3.2 (idempotent; any thread).

    Only the switch interval changes; the default GC thresholds stay (gen0 collections measured
    6-83 µs [Q19]).
    """
    sys.setswitchinterval(SWITCH_INTERVAL_S)


def freeze_gc() -> bool:
    """Move every object alive now to the permanent generation, once per process.

    A full collection over 1,000,000 objects took 84.9 ms, 0 ms once frozen [S7b]. Returns True
    when this call froze, False when an earlier call already had.
    """
    global _frozen  # noqa: PLW0603  (one flag per process, guarded by the lock)
    with _freeze_lock:
        if _frozen:
            return False
        gc.freeze()
        _frozen = True
        return True


def rotate_fault_log(paths: AppPaths) -> Path | None:
    """Move a non-empty ``faulthandler.log`` of the previous run to ``last-crash.log``.

    Returns the ``last-crash.log`` path when a rotation happened, else ``None``. An empty or
    missing log is left alone; an ``OSError`` is logged and gives ``None``. Any thread."""
    source = paths.fault_log
    try:
        if not source.is_file() or source.stat().st_size == 0:
            return None
        os.replace(source, paths.last_crash_log)
    except OSError:
        log.warning("could not rotate the fault log %s", source, exc_info=True)
        return None
    return paths.last_crash_log


def enable_fault_log(paths: AppPaths) -> IO[str] | None:
    """Enable ``faulthandler`` (all threads) writing to ``paths.fault_log``.

    Returns the open file, which the caller keeps open for the life of the process. When the
    file cannot be opened it falls back to ``sys.stderr``; when there is no stderr either
    (``pythonw``, frozen GUI apps: ``faulthandler.enable()`` would raise [S9]) it logs a line
    and returns ``None``."""
    try:
        paths.log_dir.mkdir(parents=True, exist_ok=True)
        handle = paths.fault_log.open("w", encoding="utf-8")
    except OSError:
        log.warning("could not open the fault log %s", paths.fault_log, exc_info=True)
        if sys.stderr is None:
            log.warning("faulthandler not enabled: no fault log and no stderr")
            return None
        with contextlib.suppress(RuntimeError, ValueError, OSError):
            faulthandler.enable(all_threads=True)
        return None
    try:
        faulthandler.enable(file=handle, all_threads=True)
    except (RuntimeError, ValueError, OSError):
        log.warning("faulthandler could not be enabled", exc_info=True)
        handle.close()
        return None
    return handle


def malloc_env(platform: str = sys.platform) -> dict[str, str]:
    """Environment variables that give a new process the allocator policy of contract 3.7.

    ``darwin``: ``{"MallocLargeCache": "0"}`` [RD8]; Linux (glibc): ``MALLOC_MMAP_THRESHOLD_``
    1 MiB and ``MALLOC_TRIM_THRESHOLD_`` 4 MiB, the environment form of the ``mallopt`` calls
    of :func:`apply_malloc_policy` (other C libraries ignore them); elsewhere (Windows) an empty
    dict. A new dict on every call. Any thread."""
    if platform == "darwin":
        return {MALLOC_LARGE_CACHE_ENV: "0"}
    if platform.startswith("linux"):
        return {
            "MALLOC_MMAP_THRESHOLD_": str(_MMAP_THRESHOLD_BYTES),
            "MALLOC_TRIM_THRESHOLD_": str(_TRIM_THRESHOLD_BYTES),
        }
    return {}


def _glibc() -> Any:
    """The running process's C library when it is glibc (it has ``gnu_get_libc_version`` and
    ``mallopt``), else ``None``. Tests replace this function with a fake handle."""
    import ctypes  # noqa: PLC0415  (only Linux needs it; app imports this module early)

    try:
        libc = ctypes.CDLL(None)
    except (OSError, TypeError):  # TypeError: Windows has no "this process" handle
        return None
    if not hasattr(libc, "gnu_get_libc_version") or not hasattr(libc, "mallopt"):
        return None
    return libc


def apply_malloc_policy(platform: str = sys.platform) -> bool:
    """Linux with glibc: set the allocator policy in this process (``mallopt``
    ``M_MMAP_THRESHOLD`` = 1 MiB and ``M_TRIM_THRESHOLD`` = 4 MiB), so the UI process needs no
    re-exec. Returns True when both calls succeeded; False, doing nothing, on every other
    platform or C library, and False (logged) when glibc refuses a value. Call once at start,
    on the main thread, before any large allocation."""
    if not platform.startswith("linux"):
        return False
    import ctypes  # noqa: PLC0415

    try:
        libc = _glibc()
        if libc is None:
            log.info("allocator policy not applied: the C library is not glibc")
            return False
        mallopt = libc.mallopt
        mallopt.argtypes = (ctypes.c_int, ctypes.c_int)
        mallopt.restype = ctypes.c_int
        ok = True
        for param, value in (
            (_M_MMAP_THRESHOLD, _MMAP_THRESHOLD_BYTES),
            (_M_TRIM_THRESHOLD, _TRIM_THRESHOLD_BYTES),
        ):
            if mallopt(param, value) != 1:  # mallopt returns 1 on success, 0 on error
                log.warning("mallopt(%d, %d) was refused", param, value)
                ok = False
    except (OSError, AttributeError, TypeError, ValueError):
        log.warning("allocator policy not applied", exc_info=True)
        return False
    return ok


def is_frozen() -> bool:
    """Whether this process runs from a frozen (PyInstaller) bundle (``sys.frozen``; rule 77:
    the only reader). Any thread."""
    return bool(getattr(sys, "frozen", False))


def bundle_root() -> Path | None:
    """The bundle's top folder (``sys._MEIPASS``: ``TinyH5.app/Contents/Frameworks`` on macOS,
    ``<app>/_internal`` on Windows and Linux) when frozen by PyInstaller; else ``None``. Any
    thread."""
    if not is_frozen():
        return None
    root = getattr(sys, "_MEIPASS", None)
    if not isinstance(root, str) or not root:  # frozen by another tool
        return None
    return Path(root)


def licenses_dir() -> Path | None:
    """The bundle's licence folder (``bundle_root() / "licenses"``, M6 3.5) when frozen and that
    folder exists; else ``None`` (source runs: the About dialog shows no "Show Licence Files").
    Touches the file system; UI thread is fine (one ``stat`` inside the bundle)."""
    root = bundle_root()
    if root is None:
        return None
    folder = root / _LICENSES_FOLDER
    return folder if folder.is_dir() else None


def started_by_launchservices(environ: Mapping[str, str] = os.environ) -> bool:
    """Whether LaunchServices (Finder, the Dock, ``open``, a file association) started this
    process as TinyH5.app: launchd's ``XPC_SERVICE_NAME`` starts with
    :data:`LAUNCHSERVICES_PREFIX` (M6 3.4). Any thread."""
    return environ.get(XPC_SERVICE_ENV, "").startswith(LAUNCHSERVICES_PREFIX)


def needs_reexec(
    environ: Mapping[str, str] = os.environ,
    platform: str = sys.platform,
    frozen: bool | None = None,
) -> bool:
    """Whether ``app.main`` must re-execute the UI process to give it the macOS allocator
    policy (M3 contract 3.7, M6 3.4). True only on ``darwin`` when ``MallocLargeCache`` is not
    ``"0"``, :data:`REEXEC_GUARD_ENV` is unset, ``sys.executable`` is not empty, LaunchServices
    did not start the process as TinyH5.app (:func:`started_by_launchservices`: such a launch
    missed the bundle's ``LSEnvironment``, and an ``execv`` could lose its pending open-document
    event), and the process is frozen (``frozen``; ``None`` asks :func:`is_frozen`: a bundle's
    executable re-executes itself with its own arguments) or the original command line is known
    (``sys.orig_argv`` holds more than the interpreter: re-executing a bare interpreter would
    start a REPL, or lose a script read from stdin). Any thread."""
    if platform != "darwin":
        return False
    if environ.get(MALLOC_LARGE_CACHE_ENV) == "0" or REEXEC_GUARD_ENV in environ:
        return False
    if not sys.executable or started_by_launchservices(environ):
        return False
    if frozen is None:
        frozen = is_frozen()
    return frozen or len(sys.orig_argv) >= 2


def reexec_argv() -> list[str]:
    """The command line that re-executes this process: ``sys.executable`` followed by every
    original argument (``sys.orig_argv[1:]``: interpreter options, ``-m tinyh5`` or the script,
    and the plain arguments, so Qt's ``qt_argv`` still sees them after the re-exec). Any
    thread."""
    return [sys.executable, *sys.orig_argv[1:]]


# ---------------------------------------------------------------------------------------------
# programs started by a frozen app (M6 3.12, rule 93)
# ---------------------------------------------------------------------------------------------
def _without_bundle_entries(value: str, root: Path | None, platform: str) -> str | None:
    """``value`` (a search path: ``;``-separated on Windows, ``:`` elsewhere) without its
    entries that lie inside ``root``; ``None`` when no entry is left. Unchanged when ``root`` is
    ``None`` or no entry lies inside it. Pure string work (no file-system access)."""
    if root is None:
        return value
    windows = platform == "win32"
    paths = ntpath if windows else posixpath
    separator = ";" if windows else ":"
    base = paths.normcase(paths.normpath(str(root)))
    inside = base.rstrip(paths.sep) + paths.sep
    kept: list[str] = []
    removed = False
    for entry in value.split(separator):
        normal = paths.normcase(paths.normpath(entry)) if entry else ""
        if entry and (normal == base or normal.startswith(inside)):
            removed = True
        else:
            kept.append(entry)
    if not removed:
        return value
    kept = [entry for entry in kept if entry]
    return separator.join(kept) if kept else None


def external_environ(
    environ: Mapping[str, str] | None = None,
    *,
    platform: str = sys.platform,
    frozen: bool | None = None,
    root: Path | None = None,
) -> dict[str, str]:
    """A copy of the environment (``environ``, default ``os.environ``) for a program outside the
    bundle (M6 3.12, rule 93). From source (``frozen`` false; ``None`` asks :func:`is_frozen`):
    an unchanged copy. Frozen: the entries of ``QT_PLUGIN_PATH`` and ``QML2_IMPORT_PATH`` that
    lie inside ``root`` (default :func:`bundle_root`) removed (the variable goes when none is
    left; a user's own folders outside the bundle stay), every ``_PYI_*`` variable and
    :data:`PYI_RESET_ENV` removed, and on Linux ``LD_LIBRARY_PATH`` set back to the
    bootloader's saved ``LD_LIBRARY_PATH_ORIG`` (which goes too), or removed when there was
    none [PY5]. A new dict on every call. Any thread."""
    source = os.environ if environ is None else environ
    out = dict(source)
    if frozen is None:
        frozen = is_frozen()
    if not frozen:
        return out
    if root is None:
        root = bundle_root()
    for name in BUNDLE_QT_ENV:
        value = out.get(name)
        if value is None:
            continue
        kept = _without_bundle_entries(value, root, platform)
        if kept is None:
            del out[name]
        else:
            out[name] = kept
    windows = platform == "win32"  # Windows variable names ignore case
    for name in list(out):
        key = name.upper() if windows else name
        if key.startswith(_PYI_PREFIX) or key == PYI_RESET_ENV:
            del out[name]
    if platform.startswith("linux"):
        original = out.pop(_LD_LIBRARY_PATH_ORIG, None)
        if original:
            out[_LD_LIBRARY_PATH] = original
        else:
            out.pop(_LD_LIBRARY_PATH, None)
    return out


def forget_bundle_qt_environ(environ: MutableMapping[str, str] = os.environ) -> list[str]:
    """Frozen only: remove the bundle's entries of ``QT_PLUGIN_PATH`` and ``QML2_IMPORT_PATH``
    from ``environ`` (default: this process's environment), so no program started later (by
    TinyH5 or by Qt itself) inherits them (M6 3.2, 3.12). ``app`` calls it once, right after
    the ``QApplication`` exists: Qt has computed its library paths by then and keeps them.
    Returns the names it changed (``[]`` from source). Main thread."""
    if not is_frozen():
        return []
    root = bundle_root()
    if root is None:
        return []
    changed: list[str] = []
    for name in BUNDLE_QT_ENV:
        value = environ.get(name)
        if value is None:
            continue
        kept = _without_bundle_entries(value, root, sys.platform)
        if kept == value:
            continue
        if kept is None:
            del environ[name]
        else:
            environ[name] = kept
        changed.append(name)
    return changed


def _set_dll_directory(path: str | None) -> bool:
    """``SetDllDirectoryW(path)`` (Windows; ``None`` restores the default DLL search order).
    True on success; a failure is logged. Tests replace this function."""
    if sys.platform == "win32":
        import ctypes  # noqa: PLC0415  (Windows only; app imports this module early)

        try:
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            set_dll_directory = kernel32.SetDllDirectoryW
            set_dll_directory.argtypes = (ctypes.c_wchar_p,)
            set_dll_directory.restype = ctypes.c_int
            if set_dll_directory(path):
                return True
            log.warning("SetDllDirectoryW(%r) failed (error %d)", path, ctypes.get_last_error())
        except (OSError, AttributeError):
            log.warning("SetDllDirectoryW(%r) is not available", path, exc_info=True)
        return False
    return False


@contextlib.contextmanager
def dll_directory_reset() -> Iterator[None]:
    """Frozen Windows: ``SetDllDirectoryW(None)`` on entry and ``SetDllDirectoryW(<bundle>)`` on
    exit (also when the block raises), so a program started inside the block does not search
    the bundle's folder for its DLLs (the bootloader set it, and children inherit it [PY5]).
    Elsewhere, and from source, it does nothing. UI thread (the setting is process-wide)."""
    root = bundle_root() if sys.platform == "win32" else None
    if root is None:
        yield
        return
    _set_dll_directory(None)
    try:
        yield
    finally:
        _set_dll_directory(str(root))
