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

CI's macOS runner runs its jobs with their QoS clamped to ``utility`` (CI run 14's report
header, :func:`qos_note`), which no process of the job can lift. macOS gives the timers of such
a process tens of milliseconds of leeway: on the development machine under ``taskpolicy -c
utility`` a thread waiting 10 ms at a time came 24-40 ms late while another thread was busy,
and 2.5 ms late unclamped. A real-time thread's timers have no leeway there (at most 0.1 ms late
under that clamp, though not under a ``background`` one), so the stall sampler
(:class:`StallSampler`, used by ``tests/ui/test_responsiveness.py`` and the memory session's
child) makes its thread real-time (:func:`realtime_thread`).
"""

from __future__ import annotations

import contextlib
import ctypes
import gc
import importlib
import json
import os
import platform
import statistics
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Protocol

if TYPE_CHECKING:
    from tinyh5.ui.watchdog import EventLoopWatchdog, Stall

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
#: The QoS a clamped process's threads report (``taskpolicy -c utility`` or ``background``).
CLAMPED_QOS = frozenset({0x11, 0x09, 0x05})
#: ``THREAD_TIME_CONSTRAINT_POLICY`` and its field count (``mach/thread_policy.h``).
_TIME_CONSTRAINT_POLICY = 2
_TIME_CONSTRAINT_POLICY_COUNT = 4


class _Timebase(ctypes.Structure):
    _fields_ = [("numer", ctypes.c_uint32), ("denom", ctypes.c_uint32)]


class _TimeConstraint(ctypes.Structure):
    _fields_ = [
        ("period", ctypes.c_uint32),
        ("computation", ctypes.c_uint32),
        ("constraint", ctypes.c_uint32),
        ("preemptible", ctypes.c_int),
    ]


#: An ordinary process that waits this long for the CPU during a miss: the runner did not give it
#: to the tests (at most 3.5 ms with the CPU free, 19-75 ms and more beside busy processes; see
#: :class:`Heartbeat`).
STARVED_MS: Final = 15.0


class TimingMiss(AssertionError):
    """A window that ran beside a :class:`Heartbeat` missed a limit. ``waited_ms``: how long its
    ordinary process waited for the CPU during the miss (``None``: not known). A test marked
    ``measured`` is measured once more when that was :data:`STARVED_MS` or more
    (``tests/measure_again.py``)."""

    def __init__(self, text: str, waited_ms: float | None) -> None:
        super().__init__(text)
        self.waited_ms = waited_ms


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


def cpu_name() -> str:
    """The processor's model name (``/proc/cpuinfo`` on Linux, ``sysctl`` on macOS, else what
    ``platform.processor()`` says)."""
    system = platform.system()
    if system == "Linux":
        try:
            with open("/proc/cpuinfo", encoding="utf-8") as cpuinfo:
                for line in cpuinfo:
                    if line.startswith("model name"):
                        return line.split(":", 1)[1].strip()
        except OSError:
            pass
    elif system == "Darwin":
        out = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if out.returncode == 0 and out.stdout.strip():
            return out.stdout.strip()
    return platform.processor() or platform.machine() or "unknown"


#: The SIMD extensions NumPy's sorts and selections dispatch on, as NumPy names them.
SORT_SIMD = ("AVX2", "AVX512F", "AVX512_SKX", "AVX512_ICL", "AVX512_SPR", "ASIMD", "SVE")


def partition_note(samples: int = 1 << 18) -> str:
    """The report header's NumPy line: the CPU, which of :data:`SORT_SIMD` NumPy found, and
    the median of three ``np.partition`` runs at the 1 % rank of ``samples`` float32 values
    all equal, all but one in 1,000 equal, and random.

    CI run 22: the image levels spent 88-160 ms in ``np.partition`` on a Linux runner, on
    overview samples of one value that take 0.1-0.8 ms on the development machine; CI run 21's
    Linux runner had no such stall. The line tells the runners apart."""
    import numpy as np  # here: the module's other helpers need no NumPy

    umath = importlib.import_module("numpy._core._multiarray_umath")
    features = getattr(umath, "__cpu_features__", {})
    simd = " ".join(name for name in SORT_SIMD if features.get(name)) or "none of " + "/".join(
        SORT_SIMD
    )
    rng = np.random.default_rng(0)
    mostly = np.zeros(samples, dtype=np.float32)
    mostly[::1000] = rng.random(len(mostly[::1000]), dtype=np.float32)
    cases = {
        "equal": np.zeros(samples, dtype=np.float32),
        "99.9 % equal": mostly,
        "random": rng.random(samples, dtype=np.float32),
    }
    timings = []
    for name, values in cases.items():
        runs = []
        for _ in range(3):
            work = values.copy()
            t0 = time.perf_counter()
            work.partition(samples // 100)
            runs.append((time.perf_counter() - t0) * 1000.0)
        timings.append(f"{name} {statistics.median(runs):.2f} ms")
    return (
        f"CPU {cpu_name()}; NumPy {np.__version__} SIMD {simd}; np.partition of {samples:,} "
        f"float32: {', '.join(timings)}"
    )


def qos_note() -> str:
    """The report header's QoS on macOS: the main thread's class, and whether it is clamped."""
    qos = qos_class()
    if qos is None:
        return "not macOS"
    name = QOS_CLASSES.get(qos, hex(qos))
    return f"{name} (clamped)" if qos in CLAMPED_QOS else name


def realtime_thread(period_ms: float, computation_ms: float, constraint_ms: float) -> bool:
    """Make the calling thread real-time on macOS (``thread_policy_set`` with
    ``THREAD_TIME_CONSTRAINT_POLICY``, preemptible): every ``period_ms`` it needs
    ``computation_ms`` of CPU within ``constraint_ms``; the kernel demotes a thread that takes
    more. True when the policy was set; False elsewhere or when the kernel refused it."""
    if platform.system() != "Darwin":
        return False
    libc = ctypes.CDLL(None)
    timebase = _Timebase()
    if libc.mach_timebase_info(ctypes.byref(timebase)) != 0 or not timebase.numer:
        return False

    def ticks(ms: float) -> int:
        return int(ms * 1e6 * timebase.denom / timebase.numer)

    policy = _TimeConstraint(ticks(period_ms), ticks(computation_ms), ticks(constraint_ms), 1)
    libc.mach_thread_self.restype = ctypes.c_uint
    thread = libc.mach_thread_self()
    try:
        return bool(
            libc.thread_policy_set(
                thread,
                _TIME_CONSTRAINT_POLICY,
                ctypes.byref(policy),
                _TIME_CONSTRAINT_POLICY_COUNT,
            )
            == 0
        )
    finally:
        libc.mach_port_deallocate(ctypes.c_uint.in_dll(libc, "mach_task_self_").value, thread)


#: ``THREAD_BASIC_INFO`` and its size in ints (``mach/thread_info.h``): user and system time
#: (seconds, microseconds each) come first.
_THREAD_BASIC_INFO = 3
_THREAD_BASIC_INFO_COUNT = 10
#: ``THREAD_QUERY_LIMITED_INFORMATION`` (``OpenThread``'s access right for ``GetThreadTimes``).
_THREAD_QUERY_LIMITED_INFORMATION = 0x0800


def thread_cpu_clock() -> Callable[[], int | None]:
    """A reader of the calling thread's CPU time (user + system, ns) that any thread may call:
    ``thread_info`` on macOS (1 us steps), the thread's CPU clock on Linux, ``GetThreadTimes``
    on Windows (steps of the 15.6 ms clock tick). The reader returns None where there is no
    such clock or a read fails.

    The stall sampler reads the UI thread's over each stall: CI's macOS runner had stalls of
    140-360 ms with the UI thread's Python stack in the event loop (CI runs 17 and 21), which
    is both a UI thread busy in C++ and a UI thread that got no CPU; its CPU time tells them
    apart."""
    system = platform.system()
    if system == "Darwin":
        libc = ctypes.CDLL(None)
        libc.pthread_self.restype = ctypes.c_void_p
        libc.pthread_mach_thread_np.restype = ctypes.c_uint
        libc.pthread_mach_thread_np.argtypes = [ctypes.c_void_p]
        libc.thread_info.argtypes = [
            ctypes.c_uint,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_uint),
        ]
        port = libc.pthread_mach_thread_np(libc.pthread_self())

        def read_mach() -> int | None:
            info = (ctypes.c_int * _THREAD_BASIC_INFO_COUNT)()
            count = ctypes.c_uint(_THREAD_BASIC_INFO_COUNT)
            if libc.thread_info(port, _THREAD_BASIC_INFO, info, ctypes.byref(count)) != 0:
                return None
            return ((info[0] + info[2]) * 1_000_000 + info[1] + info[3]) * 1_000

        return read_mach
    if system == "Linux" and hasattr(time, "pthread_getcpuclockid"):
        clock = time.pthread_getcpuclockid(threading.get_ident())

        def read_clock() -> int | None:
            try:
                return time.clock_gettime_ns(clock)
            except OSError:  # the thread has ended
                return None

        return read_clock
    if system == "Windows":
        kernel32 = getattr(ctypes, "windll").kernel32  # noqa: B009  (absent from Linux stubs)
        kernel32.OpenThread.restype = ctypes.c_void_p
        kernel32.GetThreadTimes.argtypes = [ctypes.c_void_p] + [ctypes.c_void_p] * 4
        handle = kernel32.OpenThread(
            _THREAD_QUERY_LIMITED_INFORMATION, False, threading.get_native_id()
        )
        if not handle:
            return lambda: None

        def read_times() -> int | None:
            times = [ctypes.c_ulonglong() for _ in range(4)]  # creation, exit, kernel, user
            if not kernel32.GetThreadTimes(handle, *(ctypes.byref(x) for x in times)):
                return None
            return (times[2].value + times[3].value) * 100

        return read_times
    return lambda: None


# ------------------------------------------------------------------------- the stall sampler
#: The stall sampler's period, how long the UI must not have ticked before it reads the UI
#: thread's stack, and how many of the innermost frames a stall line quotes.
SAMPLE_MS: Final = 10
SAMPLE_STACK_MS: Final = 50
SAMPLE_FRAMES: Final = 6
#: The sampler thread's real-time budget on macOS (:func:`realtime_thread`): this much CPU per
#: :data:`SAMPLE_MS` period, within this much of its start.
SAMPLE_COMPUTATION_MS: Final = 1.0
SAMPLE_CONSTRAINT_MS: Final = 5.0


class SamplerRecord(Protocol):
    """What a :class:`StallSampler` recorded over a window (the sampler itself, or a copy such
    as ``test_responsiveness.Measurement``): its wake-ups (``perf_counter_ns``, ms late), the
    UI stacks it read (``perf_counter_ns``, the UI's last tick, the innermost frames) and the
    UI thread's CPU time (ns) at each wake-up that could read it (``perf_counter_ns``)."""

    wakes: list[tuple[int, float]]
    stacks: list[tuple[int, int, str]]
    cpu: list[tuple[int, int]]


def sampled(record: SamplerRecord, stall: Stall) -> str:
    """What the :class:`StallSampler` saw of ``stall``: its latest wake-up from the stall's
    start to one period after its end (late by about the stall: the whole process, or the
    interpreter, stood still; on time: only the UI thread was held) and the UI stacks it read
    during the stall."""
    end = stall.at_ns
    start = end - int(stall.duration_ms * 1e6)
    late = _latest(record.wakes, stall)
    if late is None:
        return "; sampler: no wake-up"
    out = f"; sampler late max {late:.1f} ms"
    out += ui_cpu(record, start, end)
    for t, last, stack in record.stacks:
        if start <= t <= end:
            out += f"; UI at +{(t - last) / 1e6:.0f} ms: {stack}"
    return out


def _latest(wakes: Sequence[tuple[int, float]], stall: Stall) -> float | None:
    """How late (ms) the latest of ``wakes`` came from the start of ``stall`` to one period
    after its end; ``None`` without a wake-up there."""
    start = stall.at_ns - int(stall.duration_ms * 1e6)
    end = stall.at_ns + SAMPLE_MS * 1_000_000
    return max((ms for t, ms in wakes if start <= t <= end), default=None)


def ui_cpu(record: SamplerRecord, start: int, end: int) -> str:
    """The UI thread's CPU time from the sampler's last read at or before ``start`` to its first
    at or after ``end``: about the window when the UI thread worked through the stall (in C++
    too, where its Python stack shows only the event loop), near 0 when it got no CPU or waited
    (CI runs 17 and 21: such stacks on macOS)."""
    before = [(t, ns) for t, ns in record.cpu if t <= start]
    after = [(t, ns) for t, ns in record.cpu if t >= end]
    if not before or not after:
        return ""
    (t0, c0), (t1, c1) = before[-1], after[0]
    return f"; UI thread CPU {(c1 - c0) / 1e6:.0f} ms of {(t1 - t0) / 1e6:.0f}"


class StallSampler:
    """A thread that wakes every :data:`SAMPLE_MS` while a measuring window runs. Each wake-up
    records how late it is; when the watchdog has not ticked for :data:`SAMPLE_STACK_MS`, it
    reads the UI thread's Python stack once per stall (``sys._current_frames``: the innermost
    :data:`SAMPLE_FRAMES` frames, innermost first). A sampler late by about the stall means the
    process or the interpreter stood still (the runner paused it, or a thread held the GIL:
    a :class:`Heartbeat` tells which); a sampler on time names what the UI thread was running.
    Test-side only: it reads the watchdog's last tick (``_last_ns``, one int the UI thread
    writes). On macOS its thread is real-time (``realtime`` true once set), as CI's runner
    clamps its jobs to ``utility`` QoS, whose timers macOS lets fire tens of milliseconds late
    (module docstring).

    ``stacks=False`` reads no stack, only the wake-ups and the UI thread's CPU time. The memory
    session's child runs it so (``tests/system/session_main.py``): reading another thread's
    frames is the one thing the sampler does that can reach a paint's objects (CI run 10), and
    that child, its sampler reading stacks, crashed once in a plot paint (CI run 27)."""

    def __init__(self, dog: EventLoopWatchdog, *, stacks: bool = True) -> None:
        self._dog = dog
        self.read_stacks = stacks
        self._ui = threading.get_ident()
        self._ui_cpu = thread_cpu_clock()  # built on the UI thread: it reads that one
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.wakes: list[tuple[int, float]] = []
        self.stacks: list[tuple[int, int, str]] = []
        self.cpu: list[tuple[int, int]] = []
        self.realtime = False

    def start(self) -> None:
        self.wakes = []
        self.stacks = []
        self.cpu = []
        self.realtime = False
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="test-stall-sampler", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None

    def _run(self) -> None:
        self.realtime = realtime_thread(SAMPLE_MS, SAMPLE_COMPUTATION_MS, SAMPLE_CONSTRAINT_MS)
        period = SAMPLE_MS * 1_000_000
        due = time.perf_counter_ns() + period
        read_for = 0  # the last tick whose stall has a stack already
        while not self._stop.wait(max(0, due - time.perf_counter_ns()) / 1e9):
            now = time.perf_counter_ns()
            self.wakes.append((now, (now - due) / 1e6))
            used = self._ui_cpu()
            if used is not None:
                self.cpu.append((now, used))
            last = self._dog._last_ns
            stalled = now - last >= SAMPLE_STACK_MS * 1_000_000
            if self.read_stacks and stalled and last != read_for:
                read_for = last
                self.stacks.append((now, last, _ui_stack(self._ui)))
            # the next wake-up is due one period after this one's work: its own lateness only
            due = time.perf_counter_ns() + period


#: How long :class:`Heartbeat` waits for its process to end once told to.
BEAT_STOP_S: Final = 10.0


class Heartbeat:
    """A second process that wakes every :data:`SAMPLE_MS` while a measuring window runs and
    records how late, as the :class:`StallSampler`'s thread does in this one.

    The sampler needs this process's GIL to wake. So when it is late and the UI thread used
    little CPU, either the runner ran nothing, or the UI thread waited inside a call that holds
    the GIL (PySide holds it while it draws text); R7's stalls in CI runs 27 and 29 and R3's in
    run 30 read so. This process shares no GIL with it: late too, the runner stood still; on
    time, only the process under test did. Its wake-ups compare with this process's because
    ``perf_counter_ns`` reads one system-wide clock on each OS. On macOS its thread is
    real-time too (:func:`realtime_thread`): the runner's QoS clamp covers it as well.

    On time was the reading of R3's 387.5 ms in CI run 33: a thread had held the GIL for most of
    it with little CPU, blocked in a call or kept off the CPU, which a real-time thread is not.
    So at each wake-up the heartbeat also asks an ordinary process, a third one (:data:`_ANSWER`),
    which has the priority the test process has, and ``answers`` holds how long after each question
    it ran (``perf_counter_ns``, ms). With the CPU free it runs within a few milliseconds, clamped
    too (at most 3.5 in 2,400 answers here). Tens of milliseconds say that threads of its priority
    competed for the CPU, and they explain a far longer stall: it needs the CPU once a question,
    the UI thread over and over (a memory session clamped beside eight busy processes stalled for
    290-579 ms with answers 19-75 ms late). Answers within a few ms: the CPU was free, and the
    stalled thread was blocked or waiting. It is asked rather than woken by a timer of its own,
    which macOS fires tens of milliseconds late under the clamp with the CPU free, and it is a
    process of its own so that a wait for the CPU cannot hold the heartbeat's GIL."""

    def __init__(self) -> None:
        self._process: subprocess.Popen[str] | None = None
        self.wakes: list[tuple[int, float]] = []
        self.answers: list[tuple[int, float]] = []
        self.realtime = False
        self.ordinary_pid = 0

    def start(self) -> None:
        """Start the processes and return once one beats and the other answers: their start-up
        is not in the window."""
        self.wakes = []
        self.answers = []
        self._process = subprocess.Popen(
            [sys.executable, "-c", "from tests.timing import _beat; _beat()"],
            cwd=Path(__file__).resolve().parents[1],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )
        assert self._process.stdout is not None
        ready = self._process.stdout.readline().split()
        if ready[:1] != ["ready"]:
            self._process.kill()
            self._process.communicate()
            raise RuntimeError(f"the heartbeat process did not start: {ready}")
        self.realtime = ready[1] == "True"
        self.ordinary_pid = int(ready[2])

    def stop(self) -> None:
        """End the processes (standard input closes) and take the wake-ups and the answers."""
        process, self._process = self._process, None
        if process is None:
            return
        try:
            out, _ = process.communicate(timeout=BEAT_STOP_S)
        except subprocess.TimeoutExpired:
            process.kill()
            process.communicate()
            raise
        beats = json.loads(out)
        self.wakes = [(int(t), float(ms)) for t, ms in beats["wakes"]]
        self.answers = [(int(t), float(ms)) for t, ms in beats["answers"]]


#: The ordinary process a :class:`Heartbeat` asks: it notes when it ran for each byte it is sent,
#: until its standard input closes, then prints those times as JSON. One byte a question: some
#: thousands fit in a pipe, so a process that gets no CPU does not make the heartbeat wait.
_ANSWER: Final = """
import gc, json, os, sys, time
gc.disable()
ran = []
sys.stdout.write(f"{os.getpid()}\\n")
sys.stdout.flush()
while asked := os.read(0, 4096):
    ran += [time.perf_counter_ns()] * len(asked)
sys.stdout.write(json.dumps(ran))
"""


def _beat() -> None:
    """The :class:`Heartbeat`'s process: beat on a thread, asking the ordinary process at each
    wake-up, until standard input closes (also when the parent dies), then print the wake-ups
    and the answers as JSON."""
    gc.disable()
    ordinary = subprocess.Popen(
        [sys.executable, "-I", "-S", "-c", _ANSWER],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        bufsize=0,
    )
    assert ordinary.stdin is not None
    assert ordinary.stdout is not None
    questions = ordinary.stdin.fileno()
    pid = int(ordinary.stdout.readline())
    asked: list[int] = []
    stop = threading.Event()
    beating = threading.Event()
    realtime = False
    wakes: list[tuple[int, float]] = []

    def run() -> None:
        nonlocal realtime
        realtime = realtime_thread(SAMPLE_MS, SAMPLE_COMPUTATION_MS, SAMPLE_CONSTRAINT_MS)
        beating.set()
        period = SAMPLE_MS * 1_000_000
        due = time.perf_counter_ns() + period
        while not stop.wait(max(0, due - time.perf_counter_ns()) / 1e9):
            now = time.perf_counter_ns()
            wakes.append((now, round((now - due) / 1e6, 3)))
            asked.append(time.perf_counter_ns())
            with contextlib.suppress(OSError):  # it has died: no answers from here on
                os.write(questions, b".")
            due = time.perf_counter_ns() + period

    thread = threading.Thread(target=run, name="test-heartbeat", daemon=True)
    thread.start()
    beating.wait()
    sys.stdout.write(f"ready {realtime} {pid}\n")
    sys.stdout.flush()
    sys.stdin.read()
    stop.set()
    thread.join()
    try:
        out, _ = ordinary.communicate(timeout=BEAT_STOP_S / 2)
    except subprocess.TimeoutExpired:
        ordinary.kill()
        ordinary.communicate()
        raise
    ran = json.loads(out or b"[]")
    answers = [(t, round((r - t) / 1e6, 3)) for t, r in zip(asked, ran, strict=False)]
    sys.stdout.write(json.dumps({"wakes": wakes, "answers": answers}))
    sys.stdout.flush()


def beaten(wakes: Sequence[tuple[int, float]], stall: Stall) -> str:
    """How late the :class:`Heartbeat`'s process woke during ``stall``, for its line."""
    late = _latest(wakes, stall)
    if late is None:
        return "; heartbeat process: no wake-up"
    return f"; heartbeat process late max {late:.1f} ms"


def waited(answers: Sequence[tuple[int, float]], start_ns: int, end_ns: int) -> float | None:
    """How long (ms) the :class:`Heartbeat`'s ordinary process took at most to answer a question
    that was open at some time from ``start_ns`` to ``end_ns``; ``None`` without one."""
    return max((ms for t, ms in answers if t <= end_ns and t + ms * 1e6 >= start_ns), default=None)


def waited_in(answers: Sequence[tuple[int, float]], stall: Stall) -> float | None:
    """:func:`waited` during ``stall``."""
    return waited(answers, stall.at_ns - int(stall.duration_ms * 1e6), stall.at_ns)


def answered(answers: Sequence[tuple[int, float]], stall: Stall) -> str:
    """:func:`waited_in` for the stall's line."""
    late = waited_in(answers, stall)
    if late is None:
        return "; ordinary process: no answer"
    return f"; ordinary process late max {late:.1f} ms"


def _ui_stack(ident: int) -> str:
    """The innermost frames of thread ``ident`` (:func:`_innermost`), holding no frame after
    it returns. A frame object kept past its function's return keeps that function's locals,
    and a PySide wrapper of a stack object Qt passed in then outlives the object: CI run 10's
    sampler kept the UI thread's frame in ``style.py``'s ``drawComplexControl`` until its next
    read, and a key event Qt made on the stack at the same address got that ``QStyleOption``
    wrapper (``event.type()`` read its int field ``type``, in two event filters)."""
    return _innermost(sys._current_frames().get(ident))


def _innermost(frame: Any) -> str:
    """The innermost :data:`SAMPLE_FRAMES` frames from ``frame`` outwards, innermost first.
    Only these frames are walked and no source line is read: ``traceback.extract_stack``
    reads every frame's source file, and on CI's macOS runner (run 9) the sampler's wake-up
    after it came 85.6 ms late, in the middle of the stall it described."""
    if frame is None:
        return "no Python frame"
    names: list[str] = []
    while frame is not None and len(names) < SAMPLE_FRAMES:
        code = frame.f_code
        names.append(f"{os.path.basename(code.co_filename)}:{frame.f_lineno} {code.co_name}")
        frame = frame.f_back
    return " < ".join(names)
