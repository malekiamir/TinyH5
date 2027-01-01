"""IoService (contract 3.3, 4.2): manual mode for the queue rules, thread mode for delivery,
shutdown, tracing, idle GC and the orphaned-bridge rule [C3]."""

from __future__ import annotations

import functools
import gc
import itertools
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pytest
from PySide6.QtCore import QEventLoop, QObject, QTimer
from pytestqt.qtbot import QtBot

from tests.conftest import FixtureStore
from tests.services.plain import assert_plain
from tinyh5.core import gilpace
from tinyh5.core.budget import MemoryBudget
from tinyh5.core.filehandle import LocalH5File
from tinyh5.core.gilpace import GilPacer
from tinyh5.core.nodeinfo import inspect_node
from tinyh5.core.slicer import ReadRequest, Slicer
from tinyh5.services import io_service as io_mod
from tinyh5.services.io_service import IoService, check_plain
from tinyh5.services.requests import (
    Cancelled,
    CancelToken,
    Continue,
    Generations,
    Outcome,
    Priority,
    TaskTrace,
)

if TYPE_CHECKING:
    from tinyh5.services.io_context import IoContext

MiB = 1 << 20
VIEW = ("tree", 1)


# ---------------------------------------------------------------------------------- helpers
@dataclass
class Ctx:
    """A stand-in IoContext: records where it was made and closed."""

    made_on: str = field(default_factory=lambda: threading.current_thread().name)
    closed_on: list[str] = field(default_factory=list)
    handles: list[LocalH5File] = field(default_factory=list)
    log: list[str] = field(default_factory=list)

    def close_all(self) -> None:
        self.closed_on.append(threading.current_thread().name)
        for handle in self.handles:
            handle.close()


def stand_in(factory: Callable[[], Ctx]) -> Callable[[], IoContext]:
    """IoService is typed for the real IoContext; these tests give it the ``Ctx`` stand-in."""
    return cast("Callable[[], IoContext]", factory)


class Collector:
    def __init__(self) -> None:
        self.outcomes: list[Outcome] = []
        self.threads: list[str] = []

    def __call__(self, out: Outcome) -> None:
        self.outcomes.append(out)
        self.threads.append(threading.current_thread().name)

    @property
    def values(self) -> list[Any]:
        return [o.value for o in self.outcomes]


class Lease:
    """A value with release() (as AttrValue)."""

    def __init__(self) -> None:
        self.released = 0

    def release(self) -> None:
        self.released += 1


def job_value(ctx: Ctx, token: CancelToken, *, value: Any, name: str = "") -> Any:
    ctx.log.append(name or repr(value))
    return value


def job_raise(ctx: Ctx, token: CancelToken, *, exc: BaseException) -> Any:
    ctx.log.append("raise")
    raise exc


def job_call(ctx: Ctx, token: CancelToken, *, fn: Callable[[Ctx, CancelToken], Any]) -> Any:
    return fn(ctx, token)


def job_slices(ctx: Ctx, token: CancelToken, *, name: str, part: int, parts: int) -> Any:
    ctx.log.append(f"{name}{part}")
    if part + 1 < parts:
        return Continue(
            f"{name}{part}", functools.partial(job_slices, name=name, part=part + 1, parts=parts)
        )
    return f"{name}{part}"


def manual(*, check_payloads: bool = True) -> tuple[IoService, Ctx]:
    ctx = Ctx()
    return IoService(stand_in(lambda: ctx), mode="manual", check_payloads=check_payloads), ctx


def submit_value(svc: IoService, value: Any, cb: Callable[[Outcome], None], **kw: Any) -> Any:
    priority = kw.pop("priority", Priority.VISIBLE)
    view = kw.pop("view", VIEW)
    name = kw.pop("name", "")
    return svc.submit(
        priority, view, functools.partial(job_value, value=value, name=name), cb, **kw
    )


# ---------------------------------------------------------------------------------- manual
def test_manual_runs_in_priority_then_fifo_order() -> None:
    svc, ctx = manual()
    col = Collector()
    submit_value(svc, "m1", col, priority=Priority.METADATA)
    submit_value(svc, "p1", col, priority=Priority.PREFETCH)
    submit_value(svc, "v1", col, priority=Priority.VISIBLE)
    submit_value(svc, "p2", col, priority=Priority.PREFETCH)
    submit_value(svc, "v2", col, priority=Priority.VISIBLE)
    assert svc.pending_count() == 5
    assert svc.run_pending(max_jobs=2) == 2
    assert col.values == ["v1", "v2"]
    assert svc.run_pending() == 3
    assert col.values == ["v1", "v2", "p1", "p2", "m1"]
    assert all(o.ok and not o.partial for o in col.outcomes)
    assert ctx.made_on == threading.current_thread().name
    assert svc.stats.submitted == 5
    assert svc.stats.ran == 5
    assert svc.stats.delivered == 5
    assert svc.close()
    assert ctx.closed_on == [threading.current_thread().name]


def test_coalescing_by_key_runs_only_the_newest() -> None:
    svc, ctx = manual()
    old_cb, new_cb, other_cb = Collector(), Collector(), Collector()
    submit_value(svc, "old", old_cb, key=("inspect", ("inspector", 0)), name="old")
    submit_value(svc, "other", other_cb, key=("attrs", ("inspector", 0)), name="other")
    submit_value(svc, "new", new_cb, key=("inspect", ("inspector", 0)), name="new")
    assert svc.pending_count() == 2
    svc.run_pending()
    assert ctx.log == ["other", "new"]
    assert old_cb.outcomes == []
    assert new_cb.values == ["new"]
    assert other_cb.values == ["other"]
    assert svc.stats.coalesced == 1
    assert svc.stats.dropped_cancelled == 1


def test_coalescing_cancels_a_running_job_at_check() -> None:
    svc, ctx = manual()
    first, second = Collector(), Collector()

    def long_job(c: Ctx, token: CancelToken) -> Any:
        c.log.append("long")
        # the UI submits a newer request with the same key while this one runs
        submit_value(svc, "newer", second, key="k", name="newer")
        token.check()
        return "never"

    svc.submit(Priority.VISIBLE, VIEW, functools.partial(job_call, fn=long_job), first, key="k")
    svc.run_pending()
    assert ctx.log == ["long", "newer"]
    assert first.outcomes == []
    assert second.values == ["newer"]


def test_stale_drop_before_run() -> None:
    svc, ctx = manual()
    col = Collector()
    for i in range(5):
        submit_value(svc, i, col, priority=Priority.PREFETCH)
    svc.bump(VIEW)
    fresh = Collector()
    submit_value(svc, "fresh", fresh)
    submit_value(svc, "other view", fresh, view=("tree", 2))
    assert svc.pending_count() == 2
    assert svc.run_pending() == 2
    assert col.outcomes == []
    assert ctx.log == ["'fresh'", "'other view'"]
    assert fresh.values == ["fresh", "other view"]
    assert svc.stats.dropped_stale == 5


def test_stale_drop_at_check_inside_job() -> None:
    svc, ctx = manual()
    col = Collector()
    after = Collector()

    def job(c: Ctx, token: CancelToken) -> Any:
        c.log.append("start")
        svc.bump(VIEW)  # the view moved on while the job ran
        token.check()
        c.log.append("not reached")
        return 1

    svc.submit(Priority.VISIBLE, VIEW, functools.partial(job_call, fn=job), col)
    submit_value(svc, "next", after, view=("inspector", 0))
    svc.run_pending()
    assert ctx.log == ["start", "'next'"]
    assert col.outcomes == []
    assert after.values == ["next"]


def test_stale_result_is_released_before_delivery() -> None:
    svc, _ = manual()
    col = Collector()
    lease = Lease()

    def job(c: Ctx, token: CancelToken) -> Any:
        svc.bump(VIEW)  # stale after the work was done
        return lease

    svc.submit(Priority.VISIBLE, VIEW, functools.partial(job_call, fn=job), col)
    svc.run_pending()
    assert col.outcomes == []
    assert lease.released == 1


def test_stale_drop_at_delivery_releases_the_value() -> None:
    svc, _ = manual()
    col = Collector()
    handle = svc.submit(Priority.VISIBLE, VIEW, functools.partial(job_value, value=1), col)
    lease = Lease()
    # an Outcome that was emitted before the view was bumped, arriving afterwards
    stale = Outcome(handle.rid, VIEW, handle.generation, True, lease)
    svc.bump(VIEW)
    svc._deliver(stale)
    assert lease.released == 1
    assert col.outcomes == []
    assert svc.stats.dropped_on_delivery == 1
    # an Outcome for an unknown rid is dropped the same way
    other = Lease()
    svc._deliver(Outcome(999, VIEW, svc.generation(VIEW), True, other))
    assert other.released == 1


def test_cancel_handle() -> None:
    svc, ctx = manual()
    col = Collector()
    handle = submit_value(svc, "x", col)
    svc.cancel(handle)
    svc.cancel(handle)  # twice is fine
    assert svc.pending_count() == 0
    svc.run_pending()
    assert ctx.log == []
    assert col.outcomes == []


def test_continue_delivers_partials_then_final_and_interleaves() -> None:
    svc, ctx = manual()
    a, b = Collector(), Collector()
    svc.submit(
        Priority.PREFETCH,
        VIEW,
        functools.partial(job_slices, name="a", part=0, parts=3),
        a,
        key=("badges", 1, 7),
    )
    svc.submit(Priority.PREFETCH, VIEW, functools.partial(job_slices, name="b", part=0, parts=2), b)
    assert svc.run_pending() == 5
    # equal priority: each continuation is queued behind the other request's slice
    assert ctx.log == ["a0", "b0", "a1", "b1", "a2"]
    assert a.values == ["a0", "a1", "a2"]
    assert [o.partial for o in a.outcomes] == [True, True, False]
    assert b.values == ["b0", "b1"]
    assert [o.partial for o in b.outcomes] == [True, False]
    assert len({o.rid for o in a.outcomes}) == 1


def test_continue_with_none_value_delivers_nothing_partial() -> None:
    svc, _ = manual()
    col = Collector()

    def job(c: Ctx, token: CancelToken) -> Any:
        return Continue(None, functools.partial(job_value, value="done"))

    svc.submit(Priority.VISIBLE, VIEW, functools.partial(job_call, fn=job), col)
    svc.run_pending()
    assert col.values == ["done"]
    assert not col.outcomes[0].partial


def test_continuation_is_cancelled_by_newer_key_and_bump() -> None:
    svc, ctx = manual()
    col, newer = Collector(), Collector()
    svc.submit(
        Priority.PREFETCH,
        VIEW,
        functools.partial(job_slices, name="a", part=0, parts=5),
        col,
        key="badges",
    )
    assert svc.run_pending(max_jobs=1) == 1
    assert col.values == ["a0"]
    submit_value(svc, "z", newer, key="badges", priority=Priority.PREFETCH, name="z")
    svc.run_pending()
    assert ctx.log == ["a0", "z"]
    assert col.values == ["a0"]
    assert newer.values == ["z"]

    svc.submit(
        Priority.PREFETCH, VIEW, functools.partial(job_slices, name="c", part=0, parts=5), col
    )
    svc.run_pending(max_jobs=1)
    svc.bump(VIEW)
    svc.run_pending()
    assert ctx.log == ["a0", "z", "c0"]


def test_exception_becomes_error_and_next_job_runs() -> None:
    svc, ctx = manual()
    failed, after = Collector(), Collector()
    from tinyh5.core.errors import ObjectNotFoundError

    try:
        raise ObjectNotFoundError("/missing")
    except ObjectNotFoundError as exc:
        error = exc
    svc.submit(Priority.VISIBLE, VIEW, functools.partial(job_raise, exc=error), failed)
    svc.submit(Priority.VISIBLE, VIEW, functools.partial(job_raise, exc=ValueError("bug")), failed)
    submit_value(svc, "after", after)
    svc.run_pending()
    assert ctx.log == ["raise", "raise", "'after'"]
    first, second = failed.outcomes
    assert not first.ok
    assert first.error is not None
    assert first.error.kind == "ObjectNotFoundError"
    assert not first.error.internal
    assert second.error is not None
    assert second.error.internal
    assert second.error.kind == "ValueError"
    assert after.values == ["after"]
    assert svc.stats.failed == 2
    assert error.__traceback__ is None  # stripped where it was raised [G4]


def test_cancelled_raised_by_job_on_its_own_drops_callback() -> None:
    svc, _ = manual()
    col = Collector()
    from tinyh5.services.requests import Cancelled

    svc.submit(Priority.VISIBLE, VIEW, functools.partial(job_raise, exc=Cancelled()), col)
    svc.run_pending()
    assert col.outcomes == []
    assert svc._callbacks == {}


def test_error_of_a_cancelled_job_is_dropped() -> None:
    svc, _ = manual()
    col = Collector()

    def job(c: Ctx, token: CancelToken) -> Any:
        svc.bump(VIEW)
        raise InterruptedError("walk cancelled")

    svc.submit(Priority.VISIBLE, VIEW, functools.partial(job_call, fn=job), col)
    svc.run_pending()
    assert col.outcomes == []


@pytest.mark.allow_logged_errors
def test_callback_exception_is_logged_and_delivery_continues() -> None:
    svc, _ = manual()
    after = Collector()

    def bad(out: Outcome) -> None:
        raise RuntimeError("UI bug")

    submit_value(svc, 1, bad)
    submit_value(svc, 2, after)
    svc.run_pending()
    assert after.values == [2]


@pytest.mark.allow_logged_errors
def test_context_factory_failure_fails_each_request() -> None:
    def factory() -> Ctx:
        raise OSError("no context")

    svc = IoService(stand_in(factory), mode="manual", check_payloads=True)
    col = Collector()
    submit_value(svc, 1, col)
    submit_value(svc, 2, col)
    svc.run_pending()
    assert [o.ok for o in col.outcomes] == [False, False]
    assert col.outcomes[0].error is not None
    assert col.outcomes[0].error.kind == "OSError"


@pytest.mark.gui
def test_run_pending_only_in_manual_mode(qtbot: QtBot) -> None:
    svc = IoService(stand_in(Ctx), check_payloads=True)
    with pytest.raises(RuntimeError):
        svc.run_pending()
    assert svc.close()


def test_closed_service_ignores_submissions() -> None:
    svc, ctx = manual()
    col = Collector()
    submit_value(svc, 1, col)
    assert svc.close()
    assert svc.close()  # idempotent
    submit_value(svc, 2, col)
    assert svc.run_pending() == 0
    assert col.outcomes == []
    assert ctx.log == []


def test_signal_sized_values_survive_manual() -> None:
    svc, _ = manual()
    col = Collector()
    big = [2**31, 2**40, 10**10 - 1, 2**63 - 1, -(2**63)]
    submit_value(svc, big, col)
    svc.run_pending()
    assert col.values == [big]


# ---------------------------------------------------------------------------------- payloads
@pytest.fixture
def zoo_handle(fixtures: FixtureStore) -> Iterator[LocalH5File]:
    with LocalH5File(fixtures.path("zoo", "zoo.h5"), MemoryBudget(256 * MiB)) as handle:
        handle.open()
        yield handle


def test_payload_checker_rejects_forbidden_objects(zoo_handle: LocalH5File) -> None:
    h5file = zoo_handle.h5()
    bad: list[tuple[str, object]] = [
        ("h5py object", h5file),
        ("h5py id", h5file.id),
        ("file handle", zoo_handle),
        ("exception", ValueError("x")),
        ("QObject", QObject()),
        ("function", job_value),
        ("method", Collector().__call__),
        ("lambda", lambda: None),
        ("partial", functools.partial(job_value, value=1)),
    ]
    for label, obj in bad:
        for wrapped in (obj, [1, obj], {"k": (obj,)}, {obj: 1} if label != "QObject" else [obj]):
            with pytest.raises(TypeError):
                check_plain(wrapped)
            with pytest.raises(AssertionError):
                assert_plain(wrapped)


def test_payload_checker_accepts_plain_values(zoo_handle: LocalH5File) -> None:
    import array

    info = inspect_node(zoo_handle, "/")
    plain = {
        "none": None,
        "numbers": (1, 2.5, True, 2**70),
        "text": ["a", b"b", bytearray(b"c")],
        "arr": array.array("q", [1, 2, 3]),
        "np": np.arange(5),
        "scalar": np.float32(1.5),
        "info": info,
        "nested": [[[[[["deep"]]]]]],
    }
    check_plain(plain)
    assert_plain(plain)


def test_payload_checker_walks_dataclasses_and_object_arrays() -> None:
    @dataclass
    class Holder:
        value: object

    arr = np.empty(3, dtype=object)
    arr[:] = [1, "x", ValueError("hidden")]
    with pytest.raises(TypeError, match="exception"):
        check_plain(Holder(arr))
    # depth limit: deeper than 6 levels is not inspected
    deep: object = ValueError("too deep")
    for _ in range(7):
        deep = [deep]
    check_plain(deep)


def _zoo_references(handle: LocalH5File) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """``/dtypes/compound_refs`` (object and region reference fields) and ``/dtypes/obj_refs``
    as the Slicer reads them: still holding h5py references."""
    slicer = Slicer(MemoryBudget(64 * MiB))
    try:
        with slicer.read(handle, ReadRequest("/dtypes/compound_refs")) as result:
            compound = result.array.copy()
        with slicer.read(handle, ReadRequest("/dtypes/obj_refs")) as result:
            refs = result.array.copy()
    finally:
        slicer.close()
    return compound, refs


def test_payload_checker_sees_reference_fields_of_structured_arrays(
    zoo_handle: LocalH5File,
) -> None:
    """M3 contract 4.2.6 [V6]: M2's walk passed a structured array with reference fields."""
    compound, refs = _zoo_references(zoo_handle)
    for limit in (io_mod.PAYLOAD_MAX_ITEMS, None):
        with pytest.raises(
            TypeError, match=r"h5py object (Region)?Reference at value\['(obj|reg)'\]"
        ):
            check_plain(compound, max_items=limit)
        with pytest.raises(TypeError, match=r"Reference at value\['(obj|reg)'\]"):
            check_plain(compound[0], max_items=limit)  # one record (np.void)
        with pytest.raises(AssertionError, match="Reference"):
            assert_plain({"tile": compound}, max_items=limit)
    # A reference inside a nested compound, the array itself four containers deep: fields are
    # views of one array, not levels of nesting, so the depth limit does not hide it.
    nested = np.zeros(2, dtype=[("n", "<i4"), ("outer", [("inner", [("ref", object)])])])
    nested["outer"]["inner"]["ref"][1] = refs[0]
    with pytest.raises(TypeError, match=r"value\[0\]\[0\]\[0\]\[0\]\['outer'\]\['inner'\]"):
        check_plain([[[[nested]]]])
    # Resolved and replaced by None, as the I/O thread delivers grid tiles, they are plain.
    compound["obj"] = None
    compound["reg"] = None
    nested["outer"]["inner"]["ref"] = None
    for value in (compound, compound[0], [[[[nested]]]]):
        check_plain(value, max_items=None)
        assert_plain(value, max_items=None)


def test_payload_checker_walks_every_object_with_max_items_none(zoo_handle: LocalH5File) -> None:
    """[V6]: a reference array placed before 12,000 plain objects in a tuple is walked last;
    the default bound (M2's 10,000 objects, kept for production) stops before it, ``None``
    walks everything."""
    _, refs = _zoo_references(zoo_handle)
    payload = (refs, *range(12_000))
    check_plain(payload)
    assert_plain(payload)
    with pytest.raises(TypeError, match=r"Reference at value\[0\]\.flat\[\d\]"):
        check_plain(payload, max_items=None)
    with pytest.raises(AssertionError, match="Reference"):
        assert_plain(payload, max_items=None)
    # Plain cells are counted toward the bound without being queued: the last cell of a
    # 65,536-object array is inspected only without a bound.
    cells = np.empty(65_536, dtype=object)
    cells[:] = b"text"
    cells[-1] = ValueError("in the last cell")
    check_plain(cells)
    with pytest.raises(TypeError, match=r"exception ValueError at value\.flat\[65535\]"):
        check_plain(cells, max_items=None)


def test_check_payloads_turns_bad_result_into_internal_error() -> None:
    svc, _ = manual(check_payloads=True)
    col = Collector()
    lease = Lease()
    submit_value(svc, [lease, ValueError("not plain")], col)
    svc.run_pending()
    (out,) = col.outcomes
    assert not out.ok
    assert out.error is not None
    assert out.error.internal
    assert out.error.kind == "TypeError"
    unchecked, _ = manual(check_payloads=False)
    col2 = Collector()
    submit_value(unchecked, [ValueError("unchecked")], col2)
    unchecked.run_pending()
    assert col2.outcomes[0].ok


# ---------------------------------------------------------------------------------- thread
gui = pytest.mark.gui


@pytest.fixture
def ui_thread_name() -> str:
    return threading.current_thread().name


@gui
def test_thread_results_arrive_on_ui_thread(qtbot: QtBot, ui_thread_name: str) -> None:
    ctx_holder: list[Ctx] = []

    def factory() -> Ctx:
        ctx = Ctx()
        ctx_holder.append(ctx)
        return ctx

    svc = IoService(stand_in(factory), check_payloads=True)
    col = Collector()
    ran_on: list[str] = []

    def job(c: Ctx, token: CancelToken) -> Any:
        ran_on.append(threading.current_thread().name)
        return 2**40

    for _ in range(10):
        svc.submit(Priority.VISIBLE, VIEW, functools.partial(job_call, fn=job), col)
    qtbot.waitUntil(lambda: len(col.outcomes) == 10, timeout=10_000)
    assert set(col.threads) == {ui_thread_name}
    assert set(ran_on) == {"tinyh5-io"}
    assert ctx_holder[0].made_on == "tinyh5-io"
    assert col.values == [2**40] * 10
    assert svc.close()
    assert ctx_holder[0].closed_on == ["tinyh5-io"]


@gui
def test_signal_values_above_2_31_arrive_intact(qtbot: QtBot) -> None:
    svc = IoService(stand_in(Ctx), check_payloads=True)
    col = Collector()
    for value in (2**31, 10**10 - 1, 2**63 - 1, 2**64 + 5, -(2**63)):
        submit_value(svc, value, col)
    qtbot.waitUntil(lambda: len(col.outcomes) == 5, timeout=10_000)
    assert col.values == [2**31, 10**10 - 1, 2**63 - 1, 2**64 + 5, -(2**63)]
    assert svc.close()


def _results_waiting(svc: IoService, n: int) -> None:
    """Block the UI thread (no events) until ``n`` results wait in the outbox."""
    deadline = time.monotonic() + 10
    while len(svc._shared.outbox) < n:
        assert time.monotonic() < deadline, len(svc._shared.outbox)
        time.sleep(0.001)


@gui
def test_waiting_results_arrive_in_order_in_batches_with_timers_between(qtbot: QtBot) -> None:
    """Results that wait together reach the UI thread in order, in batches of at most
    ``DRAIN_BUDGET_NS``: a timer fires between batches. One posted event per result was
    delivered in a single pass of the event loop, which held the UI thread for half a second
    in a burst of 3,000 cached jobs on CI's Linux runner (R5)."""
    svc = IoService(stand_in(Ctx), check_payloads=True)
    col = Collector()

    def slow(out: Outcome) -> None:  # 1 ms per delivery: about 8 per batch
        col(out)
        until = time.perf_counter() + 0.001
        while time.perf_counter() < until:
            pass

    for i in range(100):
        submit_value(svc, i, slow)
    _results_waiting(svc, 100)
    seen: list[int] = []
    timer = QTimer()
    timer.setInterval(0)
    timer.timeout.connect(lambda: seen.append(len(col.outcomes)))
    timer.start()
    qtbot.waitUntil(lambda: len(col.outcomes) == 100, timeout=10_000)
    timer.stop()
    assert col.values == list(range(100))
    between = sorted({k for k in seen if 0 < k < 100})
    assert len(between) >= 5, seen
    budget = io_mod.DRAIN_BUDGET_NS / 1e6
    assert all(b - a <= budget + 2 for a, b in itertools.pairwise([0, *between, 100])), between
    assert svc.close()


@gui
def test_the_delivery_trace_spans_each_delivery_on_the_ui_thread(qtbot: QtBot) -> None:
    """``delivery_trace`` (the event-loop watchdog's UI trace source: stalls read "UI I/O
    results … ms") lists one ``(DELIVERY_PART, started_ns, ms)`` entry per delivery, oldest
    first, covering the callbacks it ran, and keeps the last ``DELIVERY_TRACE_CAPACITY``; a
    manual service delivers synchronously and lists none."""
    svc = IoService(stand_in(Ctx), check_payloads=True)
    col = Collector()

    def slow(out: Outcome) -> None:  # 1 ms per delivery: about 8 per batch
        col(out)
        until = time.perf_counter() + 0.001
        while time.perf_counter() < until:
            pass

    assert svc.delivery_trace() == []
    started = time.perf_counter_ns()
    for i in range(30):
        submit_value(svc, i, slow)
    _results_waiting(svc, 30)
    qtbot.waitUntil(lambda: len(col.outcomes) == 30, timeout=10_000)
    entries = svc.delivery_trace()
    assert len(entries) >= 3, entries  # 30 ms of callbacks in batches of DRAIN_BUDGET_NS
    assert {part for part, _, _ in entries} == {io_mod.DELIVERY_PART}
    starts = [at for _, at, _ in entries]
    assert starts == sorted(starts)
    assert starts[0] >= started
    assert all(ms >= 0.0 for _, _, ms in entries)
    assert sum(ms for _, _, ms in entries) >= 30 * 1.0  # every callback ran inside one
    assert svc._shared.deliveries.maxlen == io_mod.DELIVERY_TRACE_CAPACITY == 256
    assert svc.close()

    manual = IoService(stand_in(Ctx), mode="manual")
    submit_value(manual, 1, col)
    assert manual.run_pending() == 1
    assert manual.delivery_trace() == []
    assert manual.close()


@gui
def test_a_callback_running_an_event_loop_still_gets_later_results(qtbot: QtBot) -> None:
    """A wakeup for the rest is queued before a result is delivered, so a callback that runs
    a nested event loop (a modal dialog) goes on receiving the results behind it."""
    svc = IoService(stand_in(Ctx), check_payloads=True)
    col = Collector()
    inside: list[int] = []

    def first(out: Outcome) -> None:
        col(out)
        loop = QEventLoop()
        poll = QTimer()

        def check() -> None:
            if len(col.outcomes) == 3:
                loop.quit()

        poll.timeout.connect(check)
        poll.start(1)
        QTimer.singleShot(5_000, loop.quit)
        loop.exec()
        poll.stop()
        inside.append(len(col.outcomes))

    submit_value(svc, 0, first)
    submit_value(svc, 1, col)
    submit_value(svc, 2, col)
    _results_waiting(svc, 3)
    qtbot.waitUntil(lambda: bool(inside), timeout=10_000)
    assert inside == [3]
    assert col.values == [0, 1, 2]
    assert svc.close()


@gui
def test_close_releases_the_results_still_waiting(qtbot: QtBot) -> None:
    svc = IoService(stand_in(Ctx), check_payloads=False)
    col = Collector()
    leases = [Lease() for _ in range(5)]
    for lease in leases:
        submit_value(svc, lease, col)
    _results_waiting(svc, 5)
    assert svc.close()
    assert [lease.released for lease in leases] == [1] * 5
    qtbot.wait(50)  # the posted wakeup finds nothing to deliver
    assert col.outcomes == []


@gui
def test_close_with_50_queued_jobs_closes_handles_on_io_thread(
    qtbot: QtBot, fixtures: FixtureStore
) -> None:
    zoo = fixtures.path("zoo", "zoo.h5")
    ctxs: list[Ctx] = []
    gate = threading.Event()

    def factory() -> Ctx:
        ctx = Ctx()
        handle = LocalH5File(zoo, MemoryBudget(256 * MiB))
        handle.open()
        ctx.handles.append(handle)
        ctxs.append(ctx)
        return ctx

    svc = IoService(stand_in(factory), check_payloads=True)
    col = Collector()

    def blocker(c: Ctx, token: CancelToken) -> Any:
        gate.wait(10)
        return inspect_node(c.handles[0], "/").path

    svc.submit(Priority.VISIBLE, VIEW, functools.partial(job_call, fn=blocker), col)
    for i in range(50):
        submit_value(svc, i, col, priority=Priority.PREFETCH)
    qtbot.waitUntil(lambda: svc.busy() is not None, timeout=10_000)
    assert svc.pending_count() == 50
    gate.set()
    t0 = time.perf_counter()
    assert svc.close(timeout=5.0)
    assert time.perf_counter() - t0 < 5.0
    assert ctxs[0].closed_on == ["tinyh5-io"]
    assert not ctxs[0].handles[0].is_open
    assert svc._thread is not None
    assert not svc._thread.is_alive()
    assert svc.pending_count() == 0
    # nothing is delivered after close, even if events were already queued
    _spin(qtbot)
    assert len(col.outcomes) == 0


def _spin(qtbot: QtBot) -> None:
    """Let the event loop run for about 20 ms: queued deliveries that were going to arrive
    have arrived (the window of a "nothing more is delivered" check)."""
    timer = QTimer()
    timer.setSingleShot(True)
    with qtbot.waitSignal(timer.timeout, timeout=10_000):
        timer.start(20)


@gui
def test_job_ignoring_stop_makes_close_return_false(qtbot: QtBot) -> None:
    gate = threading.Event()
    finished = threading.Event()
    ctxs: list[Ctx] = []

    def factory() -> Ctx:
        ctx = Ctx()
        ctxs.append(ctx)
        return ctx

    svc = IoService(stand_in(factory), check_payloads=True)
    col = Collector()

    def stubborn(c: Ctx, token: CancelToken) -> Any:
        gate.wait(10)  # a long HDF5 call: does not look at the token
        finished.set()
        return "late"

    svc.submit(Priority.VISIBLE, VIEW, functools.partial(job_call, fn=stubborn), col)
    qtbot.waitUntil(lambda: svc.busy() is not None, timeout=10_000)
    t0 = time.perf_counter()
    assert svc.close(timeout=0.2) is False
    assert time.perf_counter() - t0 < 2.0
    assert svc._bridge in io_mod._ORPHANED_BRIDGES
    gate.set()
    assert finished.wait(10)
    assert svc._thread is not None
    svc._thread.join(10)
    assert not svc._thread.is_alive()
    assert ctxs[0].closed_on == ["tinyh5-io"]
    _spin(qtbot)
    assert col.outcomes == []


@gui
def test_trace_ring_records_start_and_end(qtbot: QtBot) -> None:
    svc = IoService(stand_in(Ctx), check_payloads=True, trace_capacity=8)
    col = Collector()
    gate = threading.Event()

    def slow(c: Ctx, token: CancelToken) -> Any:
        gate.wait(10)
        return 1

    svc.submit(Priority.VISIBLE, VIEW, functools.partial(job_call, fn=slow), col, label="slow")
    qtbot.waitUntil(lambda: svc.busy() is not None, timeout=10_000)
    busy = svc.busy()
    assert busy is not None
    assert busy.label == "slow"
    assert busy.t_end_ns == 0
    assert busy.t_start_ns > 0
    gate.set()
    for i in range(10):
        svc.submit(
            Priority.PREFETCH,
            ("badges", 1),
            functools.partial(job_value, value=i),
            col,
            label=f"job {i}",
        )
    qtbot.waitUntil(lambda: len(col.outcomes) == 11, timeout=10_000)
    qtbot.waitUntil(lambda: svc.busy() is None, timeout=10_000)
    trace = svc.trace()
    assert len(trace) == 8  # ring capacity
    assert [t.label for t in trace] == [f"job {i}" for i in range(2, 10)]
    for t in trace:
        assert isinstance(t, TaskTrace)
        assert t.view == ("badges", 1)
        assert t.priority is Priority.PREFETCH
        assert 0 < t.t_start_ns <= t.t_end_ns
    assert all(a.t_end_ns <= b.t_start_ns for a, b in itertools.pairwise(trace))
    assert svc.close()


@gui
def test_idle_gc_runs_on_io_thread(qtbot: QtBot, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    real_collect = gc.collect

    def spy(*args: Any) -> int:
        calls.append(threading.current_thread().name)
        return real_collect(*args)

    monkeypatch.setattr(io_mod, "IO_IDLE_GC_S", 0.05)
    monkeypatch.setattr(io_mod, "IO_GC_MIN_INTERVAL_S", 0.0)
    monkeypatch.setattr(gc, "collect", spy)
    svc = IoService(stand_in(Ctx), check_payloads=True)
    col = Collector()
    submit_value(svc, 1, col)
    qtbot.waitUntil(lambda: "tinyh5-io" in calls, timeout=10_000)
    assert svc.close()
    monkeypatch.undo()


@gui
def test_idle_gc_waits_for_idle_and_interval(qtbot: QtBot, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[float] = []

    def spy(*args: Any) -> int:
        if threading.current_thread().name == "tinyh5-io":
            calls.append(time.monotonic())
        return 0

    monkeypatch.setattr(io_mod, "IO_IDLE_GC_S", 0.05)
    monkeypatch.setattr(io_mod, "IO_GC_MIN_INTERVAL_S", 30.0)
    monkeypatch.setattr(gc, "collect", spy)
    svc = IoService(stand_in(Ctx), check_payloads=True)
    col = Collector()
    t0 = time.monotonic()
    submit_value(svc, 1, col)
    qtbot.waitUntil(lambda: len(calls) == 1, timeout=10_000)
    assert calls[0] - t0 >= 0.05
    submit_value(svc, 2, col)  # more work: the next collection waits for the 30 s interval
    qtbot.waitUntil(lambda: len(col.outcomes) == 2, timeout=10_000)
    _spin(qtbot)
    assert len(calls) == 1
    assert svc.close()


@gui
def test_cancel_in_thread_mode(qtbot: QtBot) -> None:
    svc = IoService(stand_in(Ctx), check_payloads=True)
    gate = threading.Event()
    col = Collector()
    seen_cancel: list[bool] = []

    def job(c: Ctx, token: CancelToken) -> Any:
        gate.wait(10)
        seen_cancel.append(token.cancelled)
        token.check()
        return "x"

    handle = svc.submit(Priority.VISIBLE, VIEW, functools.partial(job_call, fn=job), col)
    qtbot.waitUntil(lambda: svc.busy() is not None, timeout=10_000)
    svc.cancel(handle)
    gate.set()
    after = Collector()
    submit_value(svc, "after", after)
    qtbot.waitUntil(lambda: after.values == ["after"], timeout=10_000)
    assert seen_cancel == [True]
    assert col.outcomes == []
    assert svc.close()


def _busy(svc: IoService) -> bool:
    return svc.busy() is not None


@gui
def test_orphaned_bridge_20_times(qtbot: QtBot) -> None:
    """[C3]: a job outlives close(0.05), finishes and returns; the service is dropped and
    gc.collect() runs: nothing is emitted after close, no crash, the bridge is parked."""
    delivered: list[Outcome] = []
    before = len(io_mod._ORPHANED_BRIDGES)
    threads: list[threading.Thread] = []
    for _ in range(20):
        gate = threading.Event()
        svc = IoService(stand_in(Ctx), check_payloads=True)

        def job(c: Ctx, token: CancelToken, gate: threading.Event = gate) -> Any:
            gate.wait(10)
            return "late"

        svc.submit(Priority.VISIBLE, VIEW, functools.partial(job_call, fn=job), delivered.append)
        qtbot.waitUntil(functools.partial(_busy, svc), timeout=10_000)
        assert svc.close(0.05) is False
        bridge = svc._bridge
        assert bridge is not None
        assert any(b is bridge for b in io_mod._ORPHANED_BRIDGES)
        assert svc._thread is not None
        threads.append(svc._thread)
        del bridge, svc
        gc.collect()
        gate.set()
    for t in threads:
        t.join(10)
        assert not t.is_alive()
    gc.collect()
    _spin(qtbot)
    assert delivered == []
    assert len(io_mod._ORPHANED_BRIDGES) == before + 20


@gui
def test_dropping_service_without_close_stops_the_thread(qtbot: QtBot) -> None:
    svc = IoService(stand_in(Ctx), check_payloads=True)
    col = Collector()
    submit_value(svc, 1, col)
    qtbot.waitUntil(lambda: len(col.outcomes) == 1, timeout=10_000)
    thread = svc._thread
    assert thread is not None
    del svc
    gc.collect()
    thread.join(10)
    assert not thread.is_alive()


# ------------------------------------------------------------------ GIL pacing and holds
MS = 1_000_000


class PaceLog:
    """The I/O thread's pacer on a clock that only jobs move: ``events`` lists the jobs that
    ran and the pauses taken, in order (each pause lasts its 0.25 ms on that clock). With
    ``turn`` each sleep really waits (at most 10 s) until it returns True: the UI thread's event
    loop then answers within the first sleep."""

    def __init__(self, turn: Callable[[], bool] | None = None) -> None:
        self.now = 0
        self.turn = turn
        self.events: list[str] = []
        self.pacer = GilPacer(5 * MS, 0.00025, clock=self.clock, sleep=self.sleep)

    def clock(self) -> int:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.events.append("pause")
        self.now += round(seconds * 1e9)
        end = time.monotonic() + 10
        while self.turn is not None and not self.turn() and time.monotonic() < end:
            time.sleep(0.001)

    def job(self, name: str, ms: int) -> Any:
        """A job of ``ms`` milliseconds on this clock (a partial of :func:`job_call`)."""

        def run(c: Ctx, token: CancelToken) -> Any:
            self.events.append(name)
            self.now += ms * MS
            return name

        return functools.partial(job_call, fn=run)


def test_token_check_pauses_first_then_sees_a_cancel_made_during_the_pause() -> None:
    """``check()`` is a safe point of the calling thread's pacer: once the slice is used up it
    pauses (the UI thread runs), and a cancel made meanwhile raises at once."""
    gens = Generations()
    token = CancelToken(gens, VIEW, gens.current(VIEW))
    log = PaceLog()

    def sleep(seconds: float) -> None:  # the UI thread runs during the pause and cancels
        log.events.append("pause")
        token.cancel()

    pacer = GilPacer(5 * MS, 0.00025, clock=log.clock, sleep=sleep)
    gilpace.install(pacer)
    try:
        token.check()  # inside the slice: no pause
        assert log.events == []
        log.now = 5 * MS
        with pytest.raises(Cancelled):
            token.check()
        assert log.events == ["pause"]
    finally:
        gilpace.install(None)


def test_manual_mode_installs_no_pacer() -> None:
    """Jobs run synchronously on the caller's thread, which has nobody to give the GIL to."""
    svc, _ctx = manual()
    seen: list[object] = []
    svc.submit(
        Priority.VISIBLE,
        VIEW,
        functools.partial(job_call, fn=lambda _c, _t: seen.append(gilpace.current())),
        Collector(),
    )
    svc.run_pending()
    assert seen == [None]


@gui
def test_io_thread_pauses_between_jobs_once_it_worked_a_slice(qtbot: QtBot) -> None:
    """Four queued 3 ms jobs: the thread pauses after the second (6 ms of work), before the
    third, and not after the fourth, when nothing is queued (it waits for work, which gives
    the GIL away); its own pacer is installed on it (token.check pauses there)."""
    log = PaceLog()
    svc = IoService(stand_in(Ctx), check_payloads=True, pacer=log.pacer)
    log.turn = lambda: not svc._shared.wake_posted
    assert svc.pacer is log.pacer
    col = Collector()
    installed: list[object] = []
    with svc.hold():  # queued together: no idle wait between them
        svc.submit(
            Priority.VISIBLE,
            VIEW,
            functools.partial(job_call, fn=lambda _c, _t: installed.append(gilpace.current())),
            col,
        )
        for name in ("a", "b", "c", "d"):
            svc.submit(Priority.VISIBLE, VIEW, log.job(name, 3), col)
    qtbot.waitUntil(lambda: len(col.outcomes) == 5, timeout=10_000)
    # set under the condition once the thread waits for work: it polled (or not) before that
    qtbot.waitUntil(lambda: svc._shared.idle_since is not None, timeout=10_000)
    assert installed == [log.pacer]
    assert log.events == ["a", "b", "pause", "c", "d"]
    assert log.pacer.polls == 1
    assert svc.close()


@gui
def test_an_idle_wait_gives_the_io_thread_a_fresh_slice(qtbot: QtBot) -> None:
    """4 ms of work, idle, 4 ms more: no pause (8 ms in all, but the thread held no GIL while
    it waited)."""
    log = PaceLog()
    svc = IoService(stand_in(Ctx), check_payloads=True, pacer=log.pacer)
    col = Collector()
    svc.submit(Priority.VISIBLE, VIEW, log.job("a", 4), col)
    qtbot.waitUntil(lambda: len(col.outcomes) == 1, timeout=10_000)
    # set under the condition just before the thread waits for work: from here on it will
    # have waited when it pops the next job
    qtbot.waitUntil(lambda: svc._shared.idle_since is not None, timeout=10_000)
    svc.submit(Priority.VISIBLE, VIEW, log.job("b", 4), col)
    qtbot.waitUntil(lambda: len(col.outcomes) == 2, timeout=10_000)
    _spin(qtbot)
    assert log.events == ["a", "b"]
    assert log.pacer.polls == 0
    assert svc.close()


@gui
def test_token_check_pauses_inside_a_long_job_on_the_io_thread(qtbot: QtBot) -> None:
    log = PaceLog()
    svc = IoService(stand_in(Ctx), check_payloads=True, pacer=log.pacer)
    log.turn = lambda: not svc._shared.wake_posted
    col = Collector()

    def long_job(c: Ctx, token: CancelToken) -> Any:
        for part in range(3):
            log.events.append(f"part {part}")
            log.now += 3 * MS
            token.check()
        return "done"

    svc.submit(Priority.VISIBLE, VIEW, functools.partial(job_call, fn=long_job), col)
    qtbot.waitUntil(lambda: len(col.outcomes) == 1, timeout=10_000)
    _spin(qtbot)
    assert log.events == ["part 0", "part 1", "pause", "part 2"]
    assert svc.close()


@gui
def test_a_pause_waits_for_the_event_loop_while_results_wait(qtbot: QtBot) -> None:
    """R5 on CI runs 26 and 44: beside a burst of cheap jobs the window did not respond for up to
    217 ms although the thread paused 34 times. With a result waiting for the UI thread a pause
    lasts until the event loop came round to it or, beside a busy UI thread, for
    ``GIL_TURN_NS``; with none waiting it is a single sleep."""
    log = PaceLog()
    svc = IoService(stand_in(Ctx), check_payloads=True, pacer=log.pacer)
    col = Collector()
    checked = threading.Event()

    def long_job(c: Ctx, token: CancelToken) -> Any:
        log.now += 5 * MS
        token.check()
        log.events.append("go on")
        checked.set()
        return "done"

    job = functools.partial(job_call, fn=long_job)
    svc.submit(Priority.VISIBLE, VIEW, job, col)
    assert checked.wait(10)  # no event loop runs in this test so far: the UI thread is "busy"
    assert log.events == ["pause", "go on"]  # no result waited
    log.events.clear()
    checked.clear()
    svc.submit(Priority.VISIBLE, VIEW, job, col)
    assert checked.wait(10)  # the first job's result waits
    sleeps = io_mod.GIL_TURN_NS // 250_000
    assert log.events == ["pause"] * sleeps + ["go on"]
    log.events.clear()
    log.turn = lambda: not svc._shared.wake_posted
    svc.submit(Priority.VISIBLE, VIEW, job, col)
    qtbot.waitUntil(lambda: len(col.outcomes) == 3, timeout=10_000)
    assert log.events == ["pause", "go on"]  # the event loop ran within the first sleep
    assert svc.close()


@gui
def test_closing_ends_the_waiting_and_leaves_nothing_behind(qtbot: QtBot) -> None:
    """A thread that pauses while the service closes does not wait for an event loop that will not
    come round any more, and the pacer does not keep the service's state alive."""
    log = PaceLog()
    svc = IoService(stand_in(Ctx), check_payloads=True, pacer=log.pacer)
    shared = svc._shared
    started = threading.Event()

    def until_closed(c: Ctx, token: CancelToken) -> Any:
        started.set()
        while not shared.closed:
            time.sleep(0.001)
        log.now += 5 * MS
        token.check()
        return "done"

    submit_value(svc, "waits", Collector())  # its result waits: no event loop runs here
    svc.submit(Priority.VISIBLE, VIEW, functools.partial(job_call, fn=until_closed), Collector())
    assert started.wait(10)
    assert shared.wake_posted
    assert svc.close(10)
    assert log.events == ["pause"]
    assert log.pacer._had_turn is None


@gui
def test_hold_starts_no_job_until_it_ends(qtbot: QtBot) -> None:
    """Jobs submitted inside a hold (nested holds count) start when the last one ends; the
    holds do not keep close from stopping the thread."""
    svc = IoService(stand_in(Ctx), check_payloads=True)
    ran = threading.Event()
    col = Collector()

    def job(c: Ctx, token: CancelToken) -> Any:
        ran.set()
        return "ran"

    held: list[bool] = [svc.held]
    with svc.hold():
        with svc.hold():
            svc.submit(Priority.VISIBLE, VIEW, functools.partial(job_call, fn=job), col)
            held.append(svc.held)
            assert not ran.wait(0.05)
        held.append(svc.held)
        assert not ran.wait(0.05)
        assert svc.pending_count() == 1
    held.append(svc.held)
    assert held == [False, True, True, False]
    qtbot.waitUntil(lambda: col.values == ["ran"], timeout=10_000)
    with svc.hold():
        submit_value(svc, 1, col)
        assert svc.close()  # stops the held thread; nothing more is delivered
    _spin(qtbot)
    assert col.values == ["ran"]


def test_manual_mode_runs_pending_jobs_inside_a_hold() -> None:
    svc, _ctx = manual()
    col = Collector()
    with svc.hold():
        submit_value(svc, 7, col)
        assert svc.run_pending() == 1
    assert col.values == [7]
