"""Priorities, generations and cancel tokens (contract 3.3, 4.2)."""

from __future__ import annotations

import heapq
import itertools
import pickle

import pytest

from tinyh5.services.requests import (
    Cancelled,
    CancelToken,
    Continue,
    Generations,
    Outcome,
    Priority,
    RequestHandle,
    TaskTrace,
)


def test_priority_values_and_order() -> None:
    assert [int(p) for p in Priority] == [0, 1, 2]
    assert Priority.VISIBLE < Priority.PREFETCH < Priority.METADATA


def test_heap_order_is_priority_then_fifo() -> None:
    seq = itertools.count()
    heap: list[tuple[int, int, str]] = []
    submitted = [
        (Priority.METADATA, "m1"),
        (Priority.PREFETCH, "p1"),
        (Priority.VISIBLE, "v1"),
        (Priority.PREFETCH, "p2"),
        (Priority.VISIBLE, "v2"),
        (Priority.METADATA, "m2"),
    ]
    for priority, name in submitted:
        heapq.heappush(heap, (int(priority), next(seq), name))
    order = [heapq.heappop(heap)[2] for _ in range(len(heap))]
    assert order == ["v1", "v2", "p1", "p2", "m1", "m2"]


def test_generations_start_at_zero_and_bump_per_view() -> None:
    gens = Generations()
    assert gens.current(("tree", 1)) == 0
    assert gens.bump(("tree", 1)) == 1
    assert gens.bump(("tree", 1)) == 2
    assert gens.current(("tree", 1)) == 2
    assert gens.current(("tree", 2)) == 0
    assert gens.current(("inspector", 0)) == 0


def _cancelled(token: CancelToken) -> bool:
    return token.cancelled  # a call, so the type checker does not narrow the property


def _roundtrip(value: object) -> object:
    return pickle.loads(pickle.dumps(value))  # noqa: S301  (our own bytes)


def test_bump_makes_token_stale() -> None:
    gens = Generations()
    view = ("inspector", 0)
    token = CancelToken(gens, view, gens.current(view))
    assert not _cancelled(token)
    token.check()
    gens.bump(view)
    assert _cancelled(token)
    assert not token.explicitly_cancelled
    with pytest.raises(Cancelled):
        token.check()
    fresh = CancelToken(gens, view, gens.current(view))
    assert not fresh.cancelled


def test_bump_of_other_view_does_not_cancel() -> None:
    gens = Generations()
    token = CancelToken(gens, ("tree", 1), 0)
    gens.bump(("tree", 2))
    gens.bump(("summary", 0))
    assert not token.cancelled


def test_explicit_cancel_raises() -> None:
    gens = Generations()
    token = CancelToken(gens, ("nav", 0), 0)
    token.cancel()
    assert token.cancelled
    assert token.explicitly_cancelled
    with pytest.raises(Cancelled):
        token.check()
    assert token.view == ("nav", 0)
    assert token.generation == 0


def test_cancelled_is_an_exception_not_a_tinyh5_error() -> None:
    from tinyh5.core.errors import TinyH5Error

    assert issubclass(Cancelled, Exception)
    assert not issubclass(Cancelled, TinyH5Error)


def _job(ctx: object, token: CancelToken) -> object:
    return None


def test_records_are_frozen_and_picklable() -> None:
    out = Outcome(7, ("tree", 3), 2, True, value=2**40, partial=True, t_submit_ns=1)
    assert _roundtrip(out) == out
    trace = TaskTrace("page /wide", ("tree", 1), Priority.PREFETCH, 10, 20, partial=True)
    assert _roundtrip(trace) == trace
    handle = RequestHandle(1, ("tree", 1), 0)
    assert _roundtrip(handle) == handle
    cont = Continue(None, _job)
    with pytest.raises(AttributeError):
        cont.value = 1  # type: ignore[misc]
    with pytest.raises(AttributeError):
        out.ok = False  # type: ignore[misc]
