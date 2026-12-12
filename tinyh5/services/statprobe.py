"""Answers "does this path exist" and "what is this file's key now" off the UI and I/O threads
(Qt-free).

``os.stat`` releases the GIL, but on a hung network mount it may never return. The probe
therefore keeps two daemon threads that only block in GIL-releasing waits:

* ``tinyh5-statprobe`` takes requests in order, hands one path at a time to the stat thread,
  waits for the answer until the request's deadline (submit time + timeout) and runs the
  request's ``done`` callback with the results;
* ``tinyh5-statprobe-stat`` runs the ``os.stat`` calls, one at a time.

A stat that has not returned by the deadline reports ``None`` (:meth:`StatProbe.check`) or
``"timeout"`` (:meth:`StatProbe.keys`, :meth:`StatProbe.key_now`). A stat that never returns
keeps the stat thread busy, so later requests time out as well: the intended degraded behaviour
for a hung mount; the probe thread still answers every request by its deadline, and neither the
UI thread nor the I/O thread ever waits longer than the timeout.

``done`` runs on the probe thread. UI callers marshal it with a queued signal (MainWindow owns a
``_StatBridge(QObject)`` with ``Signal(object)``) and must keep that object alive until
:meth:`StatProbe.close` has returned: :meth:`close` drops the callbacks of unanswered requests on
the calling thread, so the probe thread never holds the last reference to a QObject [C3].
"""

from __future__ import annotations

import errno
import logging
import os
import queue
import threading
import time
import weakref
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Final, Literal

from tinyh5.core.filehandle import hdf5_path

__all__ = ["DEFAULT_TIMEOUT_S", "KeyResult", "StatProbe"]

log = logging.getLogger(__name__)

DEFAULT_TIMEOUT_S: Final = 2.0
#: How long :meth:`StatProbe.close` waits for the probe thread (never for a hung stat).
_CLOSE_JOIN_S: Final = 1.0

type KeyResult = tuple[int, int, int, int] | Literal["missing", "timeout"]
"""``(size, mtime_ns, inode, dev)`` as in ``FileKey``, or why there is none."""

type _Kind = Literal["check", "keys"]
type _Value = bool | KeyResult | None

#: Callbacks still referenced by a probe thread that did not stop within ``close``'s join;
#: kept forever so they are never freed on that thread [C3].
_ORPHANED_CALLBACKS: list[object] = []

_MISSING_ERRNOS: Final = frozenset(
    {errno.ENOENT, errno.ENOTDIR, errno.ENAMETOOLONG, errno.ELOOP, errno.EINVAL}
)


def _native(path: str) -> str:
    """The path string to hand to the OS (extended-length form for long Windows paths)."""
    return hdf5_path(os.path.abspath(path))


def _exists(path: str) -> bool | None:
    """True / False, or None when the answer is unknown (e.g. permission denied)."""
    if not path:  # abspath("") would be the working directory
        return False
    try:
        os.stat(_native(path))
    except ValueError:  # embedded NUL: no such file can exist
        return False
    except OSError as exc:
        if isinstance(exc, FileNotFoundError | NotADirectoryError):
            return False
        return False if exc.errno in _MISSING_ERRNOS else None
    return True


def _key(path: str) -> KeyResult:
    """``FileKey.from_path(path)`` as a tuple, or ``"missing"`` if it cannot be stat'ed."""
    if not path:
        return "missing"
    try:
        real = os.path.realpath(_native(path))
        st = os.stat(real)
    except (OSError, ValueError):
        return "missing"
    return (int(st.st_size), int(st.st_mtime_ns), int(st.st_ino), int(st.st_dev))


def _timeout_value(kind: _Kind) -> _Value:
    return None if kind == "check" else "timeout"


@dataclass(eq=False)
class _Waiter:
    """The blocking side of :meth:`StatProbe.key_now`."""

    event: threading.Event = field(default_factory=threading.Event)
    result: KeyResult = "timeout"


@dataclass(eq=False)
class _Request:
    kind: _Kind
    paths: tuple[str, ...]
    deadline: float
    done: Callable[[dict[str, _Value]], None] | None = None
    waiter: _Waiter | None = None


@dataclass(eq=False)
class _State:
    """Everything the threads share (they never hold the ``StatProbe`` itself)."""

    cond: threading.Condition = field(default_factory=threading.Condition)
    requests: deque[_Request] = field(default_factory=deque)
    current: _Request | None = None
    closed: bool = False
    stat_jobs: queue.SimpleQueue[tuple[int, _Kind, str] | None] = field(
        default_factory=queue.SimpleQueue
    )
    stat_busy: bool = False
    stat_seq: int = 0
    stat_result: tuple[int, _Value] | None = None
    #: The callback the probe thread is running now (parked by ``_shutdown`` if it lingers).
    running: object = None


def _stat_loop(state: _State) -> None:
    """Thread ``tinyh5-statprobe-stat``: one ``os.stat`` at a time."""
    while True:
        job = state.stat_jobs.get()
        if job is None:
            return
        seq, kind, path = job
        value: _Value
        try:
            value = _exists(path) if kind == "check" else _key(path)
        except Exception:  # never let one odd path stop the thread
            log.warning("stat of %r failed unexpectedly", path, exc_info=True)
            value = _timeout_value(kind)
        with state.cond:
            state.stat_result = (seq, value)
            state.stat_busy = False
            state.cond.notify_all()


def _stat_one(state: _State, kind: _Kind, path: str, deadline: float) -> _Value:
    """Stat ``path`` on the stat thread, waiting at most until ``deadline``."""
    with state.cond:
        while state.stat_busy and not state.closed:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return _timeout_value(kind)
            state.cond.wait(remaining)
        if state.closed or time.monotonic() >= deadline:
            return _timeout_value(kind)
        state.stat_seq += 1
        seq = state.stat_seq
        state.stat_busy = True
        state.stat_jobs.put((seq, kind, path))
        while not state.closed:
            result = state.stat_result
            if result is not None and result[0] == seq:
                return result[1]
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            state.cond.wait(remaining)
        return _timeout_value(kind)


def _probe_loop(state: _State) -> None:
    """Thread ``tinyh5-statprobe``: answer requests in order, each by its deadline."""
    while True:
        with state.cond:
            while not state.requests and not state.closed:
                state.cond.wait()
            if state.closed:
                return
            request = state.requests.popleft()
            state.current = request
        results: dict[str, _Value] = {}
        for path in request.paths:
            if path not in results:
                results[path] = _stat_one(state, request.kind, path, request.deadline)
        with state.cond:
            state.current = None
            done, request.done = request.done, None
            state.running = done
            waiter = request.waiter
        if waiter is not None:
            value = results.get(request.paths[0], "timeout") if request.paths else "timeout"
            waiter.result = value if isinstance(value, tuple | str) else "timeout"
            waiter.event.set()
        if done is not None:
            try:
                done(results)
            except Exception:
                log.exception("stat probe callback failed")
            with state.cond:
                state.running = None
            del done


def _shutdown(state: _State, probe: threading.Thread) -> None:
    """Stop both threads; drop unanswered callbacks on the calling thread."""
    dropped: list[object] = []
    with state.cond:
        if state.closed:
            return
        state.closed = True
        pending = list(state.requests)
        state.requests.clear()
        if state.current is not None:
            pending.append(state.current)
        for request in pending:
            if request.done is not None:
                dropped.append(request.done)
                request.done = None
            if request.waiter is not None:
                request.waiter.event.set()  # result stays "timeout"
        state.cond.notify_all()
    state.stat_jobs.put(None)
    if probe is not threading.current_thread():
        probe.join(_CLOSE_JOIN_S)
        if probe.is_alive():
            log.warning("stat probe thread did not stop within %.1f s", _CLOSE_JOIN_S)
            with state.cond:
                if state.running is not None:
                    dropped.append(state.running)
            _ORPHANED_CALLBACKS.extend(dropped)
    dropped.clear()


class StatProbe:
    """Stat paths off the UI and I/O threads with a timeout (any thread may call it)."""

    def __init__(self, timeout_s: float = DEFAULT_TIMEOUT_S) -> None:
        if not timeout_s > 0:
            raise ValueError(f"timeout_s must be positive, got {timeout_s!r}")
        self._timeout_s = float(timeout_s)
        self._state = _State()
        self._probe = threading.Thread(
            target=_probe_loop, args=(self._state,), name="tinyh5-statprobe", daemon=True
        )
        self._stat = threading.Thread(
            target=_stat_loop, args=(self._state,), name="tinyh5-statprobe-stat", daemon=True
        )
        self._probe.start()
        self._stat.start()
        self._finalizer = weakref.finalize(self, _shutdown, self._state, self._probe)

    @property
    def timeout_s(self) -> float:
        """The default per-request timeout."""
        return self._timeout_s

    @property
    def closed(self) -> bool:
        return self._state.closed

    def _submit(self, request: _Request, *, urgent: bool = False) -> bool:
        with self._state.cond:
            if self._state.closed:
                return False
            if urgent:
                self._state.requests.appendleft(request)
            else:
                self._state.requests.append(request)
            self._state.cond.notify_all()
        return True

    def check(self, paths: Sequence[str], done: Callable[[dict[str, bool | None]], None]) -> None:
        """Existence of each path: True, False, or None (no answer within the timeout, or
        unknown such as permission denied). ``done`` runs once on the probe thread; after
        :meth:`close` it is never called."""
        self._submit(
            _Request(
                "check",
                tuple(paths),
                time.monotonic() + self._timeout_s,
                done=done,  # type: ignore[arg-type]  # values are bool | None for "check"
            )
        )

    def keys(
        self,
        paths: Sequence[str],
        done: Callable[[dict[str, KeyResult]], None],
        *,
        timeout_s: float | None = None,
    ) -> None:
        """Liveness keys: ``(size, mtime_ns, inode, dev)`` of ``os.stat(realpath(path))`` (the
        fields of ``FileKey.from_path``), ``"missing"`` or ``"timeout"``. ``done`` runs once on
        the probe thread; after :meth:`close` it is never called."""
        timeout = self._timeout_s if timeout_s is None else float(timeout_s)
        self._submit(
            _Request(
                "keys",
                tuple(paths),
                time.monotonic() + timeout,
                done=done,  # type: ignore[arg-type]  # values are KeyResult for "keys"
            )
        )

    def key_now(self, path: str, timeout_s: float) -> KeyResult:
        """The key of ``path``, waiting at most ``timeout_s`` (for the I/O thread's external-link
        check). Goes ahead of queued requests; ``"timeout"`` when no answer came in time,
        including while an earlier stat hangs. Never call it from a ``done`` callback."""
        waiter = _Waiter()
        timeout = max(0.0, float(timeout_s))
        request = _Request("keys", (path,), time.monotonic() + timeout, waiter=waiter)
        if not self._submit(request, urgent=True):
            return "timeout"
        if not waiter.event.wait(timeout):
            return "timeout"
        return waiter.result

    def close(self) -> None:
        """Stop the probe (idempotent; call it on the thread that owns the callbacks' targets).
        A hung stat is abandoned, never waited for."""
        self._finalizer()
