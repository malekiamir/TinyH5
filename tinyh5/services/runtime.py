"""Process-wide runtime configuration (Qt-free; contract 3.2).

``configure_runtime()`` is called by ``app.main`` and by the test fixture ``app_runtime``;
``freeze_gc()`` only by ``app.main``, after imports and before the window is shown.
``rotate_fault_log()`` and ``enable_fault_log()`` (contract 4.18 and 4.19) run in ``app.main``
before PySide6 is imported, so a crash while Qt starts is captured too; ``tinyh5.ui.crash``
re-exports them.
"""

from __future__ import annotations

import contextlib
import faulthandler
import gc
import logging
import os
import sys
import threading
from pathlib import Path
from typing import IO, Final

from tinyh5.services.paths import AppPaths

__all__ = [
    "SWITCH_INTERVAL_S",
    "configure_runtime",
    "enable_fault_log",
    "freeze_gc",
    "rotate_fault_log",
]

log = logging.getLogger(__name__)

#: The interpreter's thread switch interval. At the default 5 ms a Python-level stall behind the
#: I/O thread measured 7.6-8.8 ms; at 1 ms about 2.8 ms (p50 7.5 -> 1.5 ms), for about 1 % of
#: throughput [G13][Q19].
SWITCH_INTERVAL_S: Final = 0.001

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
