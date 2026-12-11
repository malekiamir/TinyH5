"""Wall-clock limits for timing assertions (contract rule 0.10).

Developers set ``TINYH5_STRICT_TIMING=1`` locally (``scripts/measure_m2.py`` sets it too) and get
the limits measured on the development machine. Everywhere else, CI included, the relaxed limit
applies: no threshold has been measured on a CI runner yet, so CI limits stay loose (5x for
UI-cost assertions, 250 ms max gap / 100 ms corrected p99 for scenarios) until the per-OS noise
floors recorded from ``tests/ui/test_canary.py`` replace them.

Usage::

    from tests.timing import limit

    assert elapsed_ms <= limit(10, 50)

R7b (selections deep in the 1,024-level chain) failed its relaxed limits on cores 3x slower
than the development machine's although nothing had regressed, so it multiplies them by
:func:`cpu_slowdown`, measured on the runner; that factor is never below 1, so no limit is
tightened.

macOS clamps the QoS of a process that launchd starts as a background job (``ProcessType``
``Background``), and of every process it starts in turn, to ``background``: its timers then
fire up to about 100 ms late (a 10 ms wait on this machine came 61-103 ms late while another
thread was busy, against 2.5 ms unclamped), which no limit of a user's app is meant for, as an
app the user opens is never clamped. Nothing inside a clamped process lifts the clamp, but a
process it starts with launchd's ``Interactive`` process type runs unclamped, so
``tests/conftest.py`` re-executes a clamped pytest process that way (:func:`exec_unclamped`)
and names the QoS in the report header (:func:`qos_note`).
"""

from __future__ import annotations

import ctypes
import gc
import os
import platform
import statistics
import time
from collections.abc import Mapping, Sequence

STRICT_ENV = "TINYH5_STRICT_TIMING"
#: Factor applied by :func:`ui_limit` for UI-cost assertions outside strict mode.
CI_FACTOR = 5.0
#: Scenario limits (contract 8.3): strict / relaxed.
SCENARIO_MAX_GAP_MS = (100.0, 250.0)
SCENARIO_P99_MS = (50.0, 100.0)
#: Median wall time of :func:`reference_work` on the development machine (Apple M1 performance
#: core, Python 3.12.11, garbage collector off): 7.1-7.4 ms in three processes, 22.8-27.4 ms on
#: its efficiency cores (``taskpolicy -c background``), where R7b's UI thread used 3.2x the CPU.
REFERENCE_WORK_MS = 7.2
#: macOS QoS classes (``qos_class_t`` in ``sys/qos.h``) by value.
QOS_CLASSES = {
    0x21: "user-interactive",
    0x19: "user-initiated",
    0x15: "default",
    0x11: "utility",
    0x09: "background",
    0x05: "maintenance",
    0x00: "unspecified",
}
#: The QoS a clamped process's threads report (``taskpolicy -c utility`` or ``background``, a
#: background launchd job).
CLAMPED_QOS = frozenset({0x11, 0x09, 0x05})
#: Set by :func:`exec_unclamped` to the QoS the process had, so that the new process does not
#: try again and its report header says what it started as.
UNCLAMPED_FROM_ENV = "TINYH5_TEST_UNCLAMPED_FROM"
#: launchd's process types (``POSIX_SPAWN_PROC_TYPE_DAEMON_*`` in ``spawn_private.h``):
#: ``Interactive`` runs "with the same resource limitations as apps, that is to say, none"
#: (``launchd.plist(5)``); ``Background`` is clamped.
PROC_TYPE_INTERACTIVE = 0x400
PROC_TYPE_BACKGROUND = 0x500
#: ``posix_spawn`` replaces the calling process instead of starting a new one (``spawn.h``).
_POSIX_SPAWN_SETEXEC = 0x40


def strict() -> bool:
    """True when ``TINYH5_STRICT_TIMING=1``: assert the locally measured limits."""
    return os.environ.get(STRICT_ENV, "").strip() == "1"


def limit(local_ms: float, ci_ms: float) -> float:
    """``local_ms`` in strict mode, ``ci_ms`` otherwise.

    Works for upper and lower bounds alike: a window such as the watchdog self-test's
    ``[118, 135]`` ms locally and ``[110, 250]`` ms in CI is ``limit(118, 110)`` to
    ``limit(135, 250)``.
    """
    return local_ms if strict() else ci_ms


def ui_limit(local_ms: float) -> float:
    """A UI-cost limit: ``local_ms`` in strict mode, ``CI_FACTOR`` times it otherwise."""
    return limit(local_ms, local_ms * CI_FACTOR)


def scenario_max_gap_ms() -> float:
    """Maximum raw event-loop gap allowed in a responsiveness scenario (8.3)."""
    return limit(*SCENARIO_MAX_GAP_MS)


def scenario_p99_ms() -> float:
    """Maximum coordinated-omission-corrected p99 lateness in a scenario (8.3)."""
    return limit(*SCENARIO_P99_MS)


def reference_work() -> int:
    """A fixed pure-Python workload of the kind the UI thread runs (string formatting, ``dict``
    stores, ``split``): :data:`REFERENCE_WORK_MS` on the development machine."""
    total = 0
    table: dict[str, int] = {}
    for i in range(20_000):
        key = f"/deep/l{i % 1_024}/row {i:,}"
        table[key] = len(key)
        total += table[key] + len(key.split("/"))
    return total


def cpu_slowdown(reps: int = 7) -> float:
    """How many times longer :func:`reference_work` takes on the calling thread now than on the
    development machine: the median of ``reps`` runs (after one warm-up run, with the garbage
    collector off so that the process's heap does not count) divided by
    :data:`REFERENCE_WORK_MS`, at least 1 (a faster runner never tightens a limit)."""
    if reps < 1:
        raise ValueError(f"reps must be at least 1, got {reps}")
    collecting = gc.isenabled()
    gc.disable()
    try:
        reference_work()
        runs = []
        for _ in range(reps):
            t0 = time.perf_counter()
            reference_work()
            runs.append((time.perf_counter() - t0) * 1000.0)
    finally:
        if collecting:
            gc.enable()
    return max(1.0, statistics.median(runs) / REFERENCE_WORK_MS)


def qos_class() -> int | None:
    """The calling thread's QoS class on macOS (``qos_class_self``, which a clamp lowers), else
    None."""
    if platform.system() != "Darwin":
        return None
    libc = ctypes.CDLL(None)
    libc.qos_class_self.restype = ctypes.c_uint
    return int(libc.qos_class_self())


def qos_note() -> str:
    """The report header's QoS: the class, and whether the process was clamped or re-executed
    unclamped (:func:`exec_unclamped`)."""
    qos = qos_class()
    if qos is None:
        return "not macOS"
    name = QOS_CLASSES.get(qos, hex(qos))
    started = os.environ.get(UNCLAMPED_FROM_ENV)
    if started:
        return f"{name} (re-executed as an interactive process; it started clamped to {started})"
    return f"{name} (clamped)" if qos in CLAMPED_QOS else name


def _check(rc: int) -> None:
    if rc != 0:
        raise OSError(rc, os.strerror(rc))


def spawn_as(
    process_type: int, argv: Sequence[str], env: Mapping[str, str], *, replace: bool = False
) -> int:
    """Start ``argv`` (its first item a path) as a process of launchd's ``process_type`` with
    ``env``, inheriting the working directory and the standard streams, and return its id. With
    ``replace`` the calling process becomes it and this returns only by raising
    :class:`OSError`. macOS only (``posix_spawnattr_setprocesstype_np``)."""
    libc = ctypes.CDLL(None, use_errno=True)
    attr = ctypes.c_void_p()
    _check(libc.posix_spawnattr_init(ctypes.byref(attr)))
    try:
        _check(libc.posix_spawnattr_setprocesstype_np(ctypes.byref(attr), process_type))
        if replace:
            _check(
                libc.posix_spawnattr_setflags(
                    ctypes.byref(attr), ctypes.c_short(_POSIX_SPAWN_SETEXEC)
                )
            )
        args = [os.fsencode(a) for a in argv]
        c_argv = (ctypes.c_char_p * (len(args) + 1))(*args, None)
        pairs = [os.fsencode(f"{k}={v}") for k, v in env.items()]
        c_env = (ctypes.c_char_p * (len(pairs) + 1))(*pairs, None)
        pid = ctypes.c_int()
        _check(
            libc.posix_spawn(ctypes.byref(pid), args[0], None, ctypes.byref(attr), c_argv, c_env)
        )
        return pid.value
    finally:
        libc.posix_spawnattr_destroy(ctypes.byref(attr))


def exec_unclamped(argv: Sequence[str]) -> None:
    """Replace this process with ``argv`` run as an interactive process (:func:`spawn_as`), its
    environment naming this one's QoS in :data:`UNCLAMPED_FROM_ENV`. Returns only by raising
    :class:`OSError`."""
    qos = qos_class()
    env = dict(os.environ)
    env[UNCLAMPED_FROM_ENV] = QOS_CLASSES.get(qos, hex(qos)) if qos is not None else "unknown"
    spawn_as(PROC_TYPE_INTERACTIVE, argv, env, replace=True)
