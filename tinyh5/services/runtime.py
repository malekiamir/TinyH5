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

This module imports nothing heavy (``ctypes`` only inside :func:`apply_malloc_policy`): ``app``
imports it before Qt, NumPy and h5py.
"""

from __future__ import annotations

import contextlib
import faulthandler
import gc
import logging
import os
import sys
import threading
from collections.abc import Mapping
from pathlib import Path
from typing import IO, Any, Final

from tinyh5.services.paths import AppPaths

__all__ = [
    "MALLOC_LARGE_CACHE_ENV",
    "REEXEC_GUARD_ENV",
    "SWITCH_INTERVAL_S",
    "apply_malloc_policy",
    "configure_runtime",
    "enable_fault_log",
    "freeze_gc",
    "malloc_env",
    "needs_reexec",
    "reexec_argv",
    "rotate_fault_log",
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


def needs_reexec(
    environ: Mapping[str, str] = os.environ,
    platform: str = sys.platform,
    frozen: bool = getattr(sys, "frozen", False),
) -> bool:
    """Whether ``app.main`` must re-execute the UI process to give it the macOS allocator
    policy (contract 3.7): True only on ``darwin`` when ``MallocLargeCache`` is not ``"0"``,
    the process is not frozen (a bundle sets it through ``LSEnvironment``),
    :data:`REEXEC_GUARD_ENV` is unset, ``sys.executable`` is not empty and the original command
    line is known (``sys.orig_argv`` holds more than the interpreter: re-executing a bare
    interpreter would start a REPL, or lose a script read from stdin). Any thread."""
    if platform != "darwin" or frozen:
        return False
    if environ.get(MALLOC_LARGE_CACHE_ENV) == "0" or REEXEC_GUARD_ENV in environ:
        return False
    return bool(sys.executable) and len(sys.orig_argv) >= 2


def reexec_argv() -> list[str]:
    """The command line that re-executes this process: ``sys.executable`` followed by every
    original argument (``sys.orig_argv[1:]``: interpreter options, ``-m tinyh5`` or the script,
    and the plain arguments, so Qt's ``qt_argv`` still sees them after the re-exec). Any
    thread."""
    return [sys.executable, *sys.orig_argv[1:]]
