"""``services.navigation.History``: visit, back and forward, the 100-entry limit, the transient
entry's ``replace`` and ``drop_file`` when a file closes."""

from __future__ import annotations

import pytest

from tinyh5.services.navigation import DEFAULT_LIMIT, History, NavEntry


def e(path: str, file_id: int = 1) -> NavEntry:
    return NavEntry(file_id, path)


def test_empty_history() -> None:
    h = History()
    assert h.current() is None
    assert h.back() is None
    assert h.forward() is None
    assert not h.can_back()
    assert not h.can_forward()
    assert len(h) == 0
    h.drop_file(1)
    assert h.current() is None


def test_visit_back_forward() -> None:
    h = History()
    for path in ("/a", "/b", "/c"):
        h.visit(e(path))
    assert h.current() == e("/c")
    assert h.can_back()
    assert not h.can_forward()
    assert h.back() == e("/b")
    assert h.back() == e("/a")
    assert h.back() is None
    assert h.current() == e("/a")
    assert not h.can_back()
    assert h.can_forward()
    assert h.forward() == e("/b")
    assert h.forward() == e("/c")
    assert h.forward() is None
    assert h.current() == e("/c")


def test_visit_equal_to_current_is_a_no_op() -> None:
    h = History()
    h.visit(e("/a"))
    h.visit(e("/a"))
    assert h.entries() == [e("/a")]
    h.visit(e("/a", file_id=2))  # same path in another file is another place
    assert h.entries() == [e("/a"), e("/a", 2)]


def test_visit_drops_the_forward_entries() -> None:
    h = History()
    for path in ("/a", "/b", "/c"):
        h.visit(e(path))
    h.back()
    h.back()
    h.visit(e("/x"))
    assert h.entries() == [e("/a"), e("/x")]
    assert not h.can_forward()
    # Visiting the entry that is current after moving back changes nothing.
    h.back()
    h.visit(e("/a"))
    assert h.entries() == [e("/a"), e("/x")]
    assert h.can_forward()


def test_limit_keeps_the_newest_100() -> None:
    h = History()
    assert h.limit == DEFAULT_LIMIT == 100
    for i in range(150):
        h.visit(e(f"/n{i}"))
    entries = h.entries()
    assert len(entries) == 100
    assert entries[0] == e("/n50")
    assert h.current() == e("/n149")
    steps = 0
    while h.back() is not None:
        steps += 1
    assert steps == 99
    assert h.current() == e("/n50")


def test_custom_limit_and_invalid_limit() -> None:
    h = History(limit=2)
    for path in ("/a", "/b", "/c"):
        h.visit(e(path))
    assert h.entries() == [e("/b"), e("/c")]
    with pytest.raises(ValueError, match="limit"):
        History(limit=0)


def test_replace_updates_the_transient_entry() -> None:
    h = History()
    h.replace(e("/a"))  # nothing current: acts as visit
    assert h.entries() == [e("/a")]
    h.visit(e("/b"))
    for path in ("/c", "/d", "/e"):  # arrowing through rows updates one entry
        h.replace(e(path))
    assert h.entries() == [e("/a"), e("/e")]
    assert h.back() == e("/a")


def test_replace_drops_forward_entries_and_merges_with_the_previous() -> None:
    h = History()
    for path in ("/a", "/b", "/c"):
        h.visit(e(path))
    h.back()
    h.replace(e("/x"))
    assert h.entries() == [e("/a"), e("/x")]
    h.replace(e("/a"))  # moved back onto the previous entry: one entry, not two
    assert h.entries() == [e("/a")]
    assert h.current() == e("/a")
    assert not h.can_back()


def test_drop_file_removes_entries_and_collapses_duplicates() -> None:
    h = History()
    for entry in (e("/a"), e("/x", 2), e("/a"), e("/y", 2), e("/b"), e("/z", 2)):
        h.visit(entry)
    h.back()  # current: /b
    h.drop_file(2)
    assert h.entries() == [e("/a"), e("/b")]
    assert h.current() == e("/b")
    assert h.can_back()
    assert not h.can_forward()


def test_drop_file_moves_a_dropped_cursor_to_the_entry_before() -> None:
    h = History()
    for entry in (e("/a"), e("/b"), e("/x", 2), e("/c")):
        h.visit(entry)
    h.back()  # current: /x in file 2
    h.drop_file(2)
    assert h.current() == e("/b")
    assert h.forward() == e("/c")


def test_drop_file_with_nothing_before_moves_to_the_first_survivor() -> None:
    h = History()
    for entry in (e("/x", 2), e("/a"), e("/b")):
        h.visit(entry)
    h.back()
    h.back()  # current: /x
    h.drop_file(2)
    assert h.current() == e("/a")
    assert not h.can_back()
    assert h.can_forward()


def test_drop_every_entry() -> None:
    h = History()
    h.visit(e("/a"))
    h.visit(e("/b"))
    h.drop_file(1)
    assert h.current() is None
    assert len(h) == 0
    assert h.back() is None
    h.visit(e("/c", 3))
    assert h.current() == e("/c", 3)


def test_clear() -> None:
    h = History()
    h.visit(e("/a"))
    h.clear()
    assert h.current() is None
    assert h.entries() == []


def test_unicode_and_odd_paths() -> None:
    h = History()
    odd = "/" + b"\xff".decode("utf-8", "surrogateescape")
    for path in ("/données é 数据", odd, "/a\\b"):
        h.visit(e(path))
    assert h.back() == e(odd)
    assert h.back() == e("/données é 数据")


def test_nav_entry_is_frozen_and_hashable() -> None:
    entry = e("/a")
    assert {entry, e("/a")} == {entry}
    with pytest.raises(AttributeError):
        entry.path = "/b"  # type: ignore[misc]
