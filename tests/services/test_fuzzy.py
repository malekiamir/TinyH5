"""services/fuzzy.py (Milestone 5b contract 4.2.3, 3.4, 3.8, rule 69, 8.1.2 and 8.4 W1-C).

* Masks: the bit layout, folding, the 256-character cap; a query that is a subsequence of the
  scored text (a name's first 256 characters; in path mode the text of 3.4 #3) is never dropped
  by the arena's prefilter (property, both modes).
* The score: orderings (prefix > boundary > middle, consecutive > scattered), None unless a
  subsequence, the 256-character and 8-start caps, the case bonus only with an aligned original;
  equal to an independent reference scorer (property).
* ``TopK`` equals a brute-force sort (property); ``TurnClock`` with a fake clock.
* ``MaskArena``: stale keys (a changed gen or names list) are never used, also for a rebased
  100,000-name node; compaction keeps every live mask; the prefilter equals a brute-force
  filter after random operations (property); reservations and their refusal; ``drop_missing``
  in turns; ``drop_file``; ``release``.
* Timings (8.4, strict with ``TINYH5_STRICT_TIMING=1``): masks of 4,096 names median ≤ 8 ms; the
  arena prefilter over PL1's 200,000 names ≤ 2 ms (path mode ≤ 3 ms); **no turn of palette work
  over 16 ms (median ≤ 10 ms)** for PL1's names, 1,000-character names ("a" × 1,000 against
  "aaaaaa", "long-name-" × 100 against "long"), 1,000-character CJK names (masks), a 50,000-node
  arena and a "/" query. Turns are run by :class:`_Driver`, a local stand-in for the palette's
  time-bounded scan (``ui/palette``, wave 2): it builds masks node by node and scores candidates
  with a :class:`TurnClock`, as rule 69 asks, and records each turn's wall time.
"""

from __future__ import annotations

import functools
import gc
import random
import statistics
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field

import numpy as np
import pytest

from tests.conftest import property_trials
from tests.services.palette_names import (
    ADVERSARIAL_QUERIES,
    PL1_QUERIES,
    AdversarialKind,
    adversarial_names,
    realistic_names,
    split_nodes,
)
from tests.services.plain import assert_plain
from tests.timing import ui_limit
from tinyh5.services import fuzzy
from tinyh5.services.fuzzy import (
    COMMAND_BONUS,
    FUZZY_NAME_MAX,
    FUZZY_STARTS,
    PALETTE_CHECK_EVERY,
    PALETTE_MAX_RESULTS,
    PALETTE_TURN_MS,
    PATH_TEXT_MAX,
    SEGMENT_BYTES,
    MaskArena,
    Ranked,
    Segment,
    TopK,
    TurnClock,
    char_mask,
    fuzzy_score,
    masks_of,
    name_text,
    path_score,
    path_tail,
)
from tinyh5.services.palette_types import PaletteQuery

#: Characters random names are drawn from: ASCII letters of both cases, digits, the five
#: separators, Latin-1 and other letters whose fold changes length ("ß", "İ", "ﬁ"), Greek
#: ("Σ"), CJK and an emoji.
_ALPHABET = (
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-. /"
    "äöüÄÖÜßİﬁΣσς日本語温度センサ😀#:()[]"
)


def _random_name(rng: random.Random, max_len: int = 40) -> str:
    n = rng.randint(0, max_len)
    if rng.random() < 0.05:
        n = rng.randint(FUZZY_NAME_MAX - 5, FUZZY_NAME_MAX + 300)
    return "".join(rng.choice(_ALPHABET) for _ in range(n))


def _subsequence(rng: random.Random, text: str, max_len: int = 6) -> str:
    """A random subsequence of ``text`` (empty when ``text`` is)."""
    if not text:
        return ""
    k = rng.randint(1, min(max_len, len(text)))
    picks = sorted(rng.sample(range(len(text)), k))
    return "".join(text[i] for i in picks)


def _is_subsequence(query: str, text: str) -> bool:
    it = iter(text)
    return all(ch in it for ch in query)


# ============================================================================== masks
def test_constants_match_the_contract() -> None:
    assert PALETTE_TURN_MS == 8.0
    assert PALETTE_CHECK_EVERY == 64
    assert FUZZY_NAME_MAX == 256
    assert FUZZY_STARTS == 8
    assert PALETTE_MAX_RESULTS == 50
    assert COMMAND_BONUS == 24
    assert PATH_TEXT_MAX == 2 * FUZZY_NAME_MAX + 1
    assert SEGMENT_BYTES == 96
    assert set(fuzzy.__all__) >= {
        "char_mask",
        "masks_of",
        "fuzzy_score",
        "Ranked",
        "TopK",
        "MaskArena",
        "TurnClock",
        "Segment",
    }


def test_char_mask_bit_layout() -> None:
    for i, ch in enumerate("abcdefghijklmnopqrstuvwxyz"):
        assert char_mask(ch) == 1 << i
        assert char_mask(ch.upper()) == 1 << i  # folded
    for i, ch in enumerate("0123456789"):
        assert char_mask(ch) == 1 << (26 + i)
    for i, ch in enumerate("_-. /"):
        assert char_mask(ch) == 1 << (36 + i)
    for ch in "#:é日😀\udcff":  # other characters (a lone surrogate too) hash into 41-63
        bit = char_mask(ch)
        assert bit.bit_count() == 1
        assert 41 <= bit.bit_length() - 1 <= 63
        assert bit == 1 << (41 + ord(ch.casefold()) % 23)
    assert char_mask("") == 0
    assert char_mask("aAbB") == 0b11
    assert char_mask("ß") == char_mask("ss") == 1 << 18  # casefold "ß" -> "ss"
    assert char_mask("İ") == char_mask("İ".casefold())  # "i̇": i + combining dot


def test_char_mask_of_folded_text_is_the_same() -> None:
    rng = random.Random(3)
    for _ in range(500):
        s = _random_name(rng)
        assert char_mask(s) == char_mask(s.casefold())


def test_masks_of_slices_and_caps_at_256_characters() -> None:
    rng = random.Random(4)
    names = [_random_name(rng) for _ in range(300)]
    names.append("a" * FUZZY_NAME_MAX + "z")  # the "z" is beyond the cap
    out = masks_of(names, 0, len(names))
    assert out.dtype == np.uint64
    assert out.shape == (len(names),)
    expected = [char_mask(n[:FUZZY_NAME_MAX]) for n in names]
    assert out.tolist() == expected
    assert int(out[-1]) == char_mask("a")
    assert masks_of(names, 10, 20).tolist() == expected[10:20]
    assert masks_of(names, 20, 10).tolist() == []
    assert masks_of(names, 295, 400).tolist() == expected[295:]
    assert masks_of([], 0, 0).shape == (0,)
    # a hashed character in bit 63 survives as an unsigned value
    high = next(chr(c) for c in range(0x4E00, 0x9FFF) if (41 + c % 23) == 63)
    assert int(masks_of([high], 0, 1)[0]) == 1 << 63


# ============================================================================== score
def _reference_score(
    text: str, query: str, original: str | None, limit: int, starts: int | None
) -> int | None:
    """An independent statement of 4.2.3's score: every start (``starts=None``) or the first
    ``starts`` occurrences of the query's first character, greedy from each, the best kept."""
    aligned = original is not None and len(original) == len(text)
    text = text[:limit]
    orig = original[:limit] if (original is not None and aligned) else None
    if not query:
        return 0
    occurrences = [i for i, ch in enumerate(text) if ch == query[0]]
    if starts is not None:
        occurrences = occurrences[:starts]
    best: int | None = None

    def boundary(j: int) -> bool:
        if j == 0 or text[j - 1] in "_-. /":
            return True
        return orig is not None and orig[j].isupper() and orig[j - 1].islower()

    for p in occurrences:
        positions = [p]
        i = p + 1
        ok = True
        for ch in query[1:]:
            j = text.find(ch, i)
            if j < 0:
                ok = False
                break
            positions.append(j)
            i = j + 1
        if not ok:
            break
        total = 0
        prev = None
        for j in positions:
            total += 16
            if prev is None:
                total -= min(j, 8)
            elif j == prev + 1:
                total += 8
            else:
                total -= min(j - prev - 1, 8)
            if boundary(j):
                total += 10
            prev = j
        best = total if best is None or total > best else best
    return best


def test_score_is_none_unless_a_subsequence() -> None:
    assert fuzzy_score("temperature", "tmp") is not None
    assert fuzzy_score("temperature", "tmpz") is None
    assert fuzzy_score("temperature", "pmt") is None
    assert fuzzy_score("", "a") is None
    assert fuzzy_score("ab", "abc") is None
    assert fuzzy_score("anything", "") == 0
    assert fuzzy_score("", "") == 0


def _s(text: str, query: str, original: str | None = None) -> int:
    """``fuzzy_score`` of a text the query is a subsequence of (never None)."""
    score = fuzzy_score(text, query, original)
    assert score is not None, (text, query)
    return score


def test_prefix_beats_boundary_beats_middle() -> None:
    prefix = _s("temperature", "temp")
    boundary = _s("air_temp", "temp")
    far_boundary = _s("a_very_long_prefix_temp", "temp")
    camel = _s("airtemp", "temp", "AirTemp")
    middle = _s("airtemp", "temp")
    far_middle = _s("averylongprefixtemp", "temp")
    assert prefix > boundary > middle
    assert boundary >= far_boundary > middle >= far_middle
    assert camel == middle + 10  # a lower->upper change is a boundary
    # every separator is a boundary
    scores = {_s(f"ab{sep}temp", "temp") for sep in "_-. /"}
    assert len(scores) == 1
    assert scores.pop() > _s("abxtemp", "temp")


def test_consecutive_beats_scattered() -> None:
    consecutive = _s("abcxxxxx", "abc")
    scattered = _s("axbxcxxx", "abc")
    far = _s("axxxxxxxxxxbxxxxxxxxxxc", "abc")
    assert consecutive > scattered > far
    # each gap costs at most 8
    assert _s("a" + "x" * 8 + "b", "ab") == _s("a" + "x" * 50 + "b", "ab")


def test_exact_score_values() -> None:
    # 16 per character, +8 consecutive, +10 boundary, minus gaps capped at 8
    assert fuzzy_score("temp", "temp") == 26 + 24 * 3
    assert fuzzy_score("xtemp", "temp") == 15 + 24 * 3
    assert fuzzy_score("x_temp", "temp") == 26 - 2 + 24 * 3
    assert fuzzy_score("axb", "ab") == 26 + 15
    assert fuzzy_score("a" + "x" * 30 + "b", "ab") == 26 + 8


def test_case_bonus_needs_an_aligned_original() -> None:
    folded, original = name_text("TemperatureSensor")
    assert original == "TemperatureSensor"
    assert _s(folded, "ts", original) == _s(folded, "ts") + 10
    # "Straße" folds to a longer text: no case bonus, positions would not line up
    folded, original = name_text("StraßeSensor")
    assert original is None
    assert folded == "strassesensor"
    assert fuzzy_score(folded, "ss", "StraßeSensor") == fuzzy_score(folded, "ss")
    # a misaligned original passed by hand is ignored too
    assert fuzzy_score("strassesensor", "s", "StraßeSensor") == fuzzy_score("strassesensor", "s")


def test_score_looks_at_the_first_256_characters_only() -> None:
    text = "x" * FUZZY_NAME_MAX + "abc"
    assert fuzzy_score(text, "abc") is None
    assert fuzzy_score("x" * (FUZZY_NAME_MAX - 3) + "abc", "abc") is not None
    folded, original = name_text("y" * 300 + "Z")
    assert len(folded) == FUZZY_NAME_MAX
    assert original == "y" * FUZZY_NAME_MAX
    # a fold that grows past 256 characters is cut to 256
    folded, original = name_text("ß" * 200)
    assert folded == "s" * FUZZY_NAME_MAX
    assert original is None


def test_score_tries_at_most_eight_starts() -> None:
    # the best start of "abc" is the ninth "a" (after "_", then consecutive)
    text = ("a" + "z" * 9) * 8 + "_abc"
    capped = _s(text, "abc")
    uncapped = _reference_score(text, "abc", None, FUZZY_NAME_MAX, None)
    assert capped == _reference_score(text, "abc", None, FUZZY_NAME_MAX, FUZZY_STARTS)
    assert uncapped is not None
    assert uncapped > capped
    assert capped == 26 + 8 + 24
    assert uncapped == 16 - 8 + 10 + 24 + 24


def test_score_equals_the_reference_scorer() -> None:
    rng = random.Random(11)
    for _ in range(max(2_000, 20 * property_trials())):
        text = "".join(rng.choice("abcab_-. /xyzXYZ") for _ in range(rng.randint(0, 40)))
        if rng.random() < 0.1:
            text = "".join(rng.choice("ab_") for _ in range(rng.randint(250, 300)))
        original = None
        if rng.random() < 0.5:
            original = "".join(c.upper() if rng.random() < 0.3 else c for c in text)
            text = original.casefold()
        query = _subsequence(rng, text) if rng.random() < 0.7 else _random_name(rng, 4).lower()
        got = fuzzy_score(text, query, original)
        want = _reference_score(text, query, original, FUZZY_NAME_MAX, FUZZY_STARTS)
        assert got == want, (text, query, original)
        if got is not None:
            assert _is_subsequence(query, text[:FUZZY_NAME_MAX])
        elif query:
            assert not _is_subsequence(query, text[:FUZZY_NAME_MAX])


def test_path_tail_and_path_score() -> None:
    assert path_tail("/") == "/"
    assert path_tail("/Group/Sub") == "/group/sub/"
    long_path = "/" + "D" * 1_000
    tail = path_tail(long_path)
    assert tail == "d" * FUZZY_NAME_MAX + "/"
    assert path_tail("/" + "ß" * 300) == "s" * FUZZY_NAME_MAX + "/"
    # the text scored in path mode: the tail, then the name's first 256 characters
    assert path_score("/", "temp", "/temp") == fuzzy_score("/temp", "/temp")
    assert path_score("/g/", "x", "/gx") is not None
    assert path_score("/g/", "x", "/xg") is None
    name = "n" * 300 + "q"
    assert path_score(tail, name, "d/n") is not None
    assert path_score(tail, name, "q") is None  # beyond the name's first 256 characters
    assert len(tail) + FUZZY_NAME_MAX == PATH_TEXT_MAX
    # the path part is scored even when the name is long: unlike fuzzy_score's 256 cap
    assert path_score(tail, name, "dddn") is not None
    assert path_score(tail, "N" * 300, "/n") is not None


# ============================================================================== ranking
def test_ranked_orders_by_key_only() -> None:
    a = Ranked((10, -3, 0), object())
    b = Ranked((10, -3, 0), "other")
    c = Ranked((10, -2, 0), None)
    assert a == b
    assert a < c
    assert max(a, c) is c


def test_topk_equals_a_brute_force_sort() -> None:
    rng = random.Random(5)
    for _ in range(property_trials()):
        k = rng.randint(1, 60)
        top = TopK(k)
        pushed: list[tuple[tuple[int, int, int], int]] = []
        for seq in range(rng.randint(0, 300)):
            key = (rng.randint(-5, 5), -rng.randint(0, 3), rng.randint(0, 2))
            would = top.would_enter(key)
            entered = top.push(Ranked(key, seq))
            assert entered == would
            pushed.append((key, seq))
        expected = sorted(pushed, key=lambda e: (e[0], -e[1]), reverse=True)[:k]
        best = top.best()
        assert [(r.key, r.item) for r in best] == expected
        assert len(top) == len(expected)


def test_topk_push_reports_entry() -> None:
    top = TopK(2)
    assert top.k == 2
    assert top.push(Ranked((1, 0, 0), "a"))
    assert top.push(Ranked((3, 0, 0), "b"))
    assert not top.push(Ranked((1, 0, 0), "c"))  # equal to the weakest: does not enter
    assert top.push(Ranked((2, 0, 0), "d"))
    assert [r.item for r in top.best()] == ["b", "d"]
    top.clear()
    assert len(top) == 0
    assert top.best() == []
    with pytest.raises(ValueError, match="k >= 1"):
        TopK(0)
    assert TopK().k == PALETTE_MAX_RESULTS


# ============================================================================== turn clock
def _over(clock: TurnClock) -> bool:
    return clock.over


def _refused(arena: MaskArena) -> bool:
    return arena.refused


@dataclass
class _FakeClock:
    now: float = 0.0
    reads: int = 0

    def __call__(self) -> float:
        self.reads += 1
        return self.now


def test_turn_clock_reads_every_64_items_with_a_fake_clock() -> None:
    fake = _FakeClock()
    clock = TurnClock(8.0, fake)
    assert fake.reads == 1  # start() in the constructor
    for _ in range(PALETTE_CHECK_EVERY - 1):
        assert not clock.tick()
    assert fake.reads == 1  # no read before 64 items
    assert not clock.tick()  # the 64th item reads the clock: 0 ms passed
    assert fake.reads == 2
    fake.now = 0.0079
    assert not any(clock.tick() for _ in range(PALETTE_CHECK_EVERY))
    assert fake.reads == 3
    fake.now = 0.008
    results = [clock.tick() for _ in range(PALETTE_CHECK_EVERY)]
    assert results[-1] is True
    assert not any(results[:-1])
    assert clock.over
    assert fake.reads == 4
    # sticky until start(), without reading the clock
    assert clock.tick()
    assert clock.tick(1_000)
    assert fake.reads == 4
    assert clock.reads == 4
    clock.start()
    assert not _over(clock)  # a function call: mypy would keep the narrowing of .over
    assert fake.reads == 5
    assert clock.elapsed_ms() == 0.0
    fake.now = 0.0125
    assert clock.elapsed_ms() == pytest.approx(4.5)


def test_turn_clock_counts_bulk_ticks() -> None:
    fake = _FakeClock()
    clock = TurnClock(8.0, fake)
    fake.now = 1.0
    assert not clock.tick(10)
    assert fake.reads == 1
    assert clock.tick(PALETTE_CHECK_EVERY)  # 74 items: a read, and the time is up
    assert fake.reads == 2


@pytest.mark.parametrize("budget", [0, -1, float("nan"), float("inf")])
def test_turn_clock_refuses_a_bad_budget(budget: float) -> None:
    with pytest.raises(ValueError, match="positive number of milliseconds"):
        TurnClock(budget)


def test_turn_clock_default_budget_is_the_palette_turn() -> None:
    fake = _FakeClock()
    clock = TurnClock(clock=fake)
    fake.now = PALETTE_TURN_MS / 1000.0 - 1e-6
    assert not clock.tick(PALETTE_CHECK_EVERY)
    fake.now = PALETTE_TURN_MS / 1000.0
    assert clock.tick(PALETTE_CHECK_EVERY)


# ============================================================================== mask arena
@dataclass
class _Reserve:
    """The ``reserve(total)`` callable of a test: records totals, may refuse growth."""

    totals: list[int] = field(default_factory=list)
    refuse_above: int | None = None
    held: int = 0

    def __call__(self, total: int) -> bool:
        self.totals.append(total)
        if self.refuse_above is not None and total > max(self.refuse_above, self.held):
            return False
        self.held = total
        return True


def _never() -> TurnClock:
    """A clock whose turn never ends (a budget of one hour)."""
    return TurnClock(3_600_000.0)


def _fill(arena: MaskArena, key: tuple[int, int, int], names: list[str], path: str = "/g") -> int:
    sid = arena.segment(key, 1, path)
    assert arena.extend(sid, names, _never())
    return sid


def _found(arena: MaskArena, query: str, *, by_path: bool = False) -> set[tuple[int, int]]:
    sids, rows = arena.candidates(char_mask(query), by_path)
    assert sids.dtype == np.intp
    assert rows.dtype == np.intp
    return set(zip(sids.tolist(), rows.tolist(), strict=True))


def test_segment_ids_are_stable_and_stale_keys_are_dropped() -> None:
    reserve = _Reserve()
    arena = MaskArena(reserve)
    names = ["alpha", "beta", "gamma"]
    key = (7, 0, id(names))
    sid = arena.segment(key, 3, "/grp")
    assert arena.segment(key, 3, "/grp") == sid
    assert arena.segment([7, 0, id(names)], 3, "/grp") == sid  # type: ignore[arg-type]
    info = arena.info(sid)
    assert info == Segment(key=key, file_id=3, start=0, count=0, path_mask=char_mask("/grp/"))
    assert arena.extend(sid, names, _never())
    seg = arena.info(sid)
    assert seg is not None
    assert seg.count == 3
    assert arena.masked_names == 3
    assert _found(arena, "mm") == {(sid, 2)}
    # the node is rebased: a new names list and gen; the old segment must never be used again
    new_names = ["delta", "epsilon"]
    sid2 = arena.segment((7, 1, id(new_names)), 3, "/grp")
    assert sid2 != sid
    assert arena.info(sid) is None
    assert arena.live_segments == 1
    assert arena.masked_names == 0
    assert _found(arena, "mm") == set()  # the old range is zeroed
    with pytest.raises(KeyError, match="dropped"):
        arena.extend(sid, names, _never())
    assert arena.extend(sid2, new_names, _never())
    assert _found(arena, "eps") == {(sid2, 1)}
    # same gen but another names list (the tree replaced it): stale too
    other = ["zeta"]
    sid3 = arena.segment((7, 1, id(other)), 3, "/grp")
    assert sid3 not in (sid, sid2)
    assert arena.info(sid2) is None
    with pytest.raises(ValueError, match="segment key"):
        arena.segment((1, 2), 1, "/")  # type: ignore[arg-type]


def test_ids_are_never_given_to_another_segment() -> None:
    arena = MaskArena(_Reserve())
    seen: set[int] = set()
    lists = [[f"n{i}"] for i in range(50)]
    for rnd in range(5):
        for i, names in enumerate(lists):
            sid = arena.segment((i, rnd, id(names)), 1, "/")
            assert sid not in seen
            seen.add(sid)
            arena.extend(sid, names, _never())
    arena.release()
    sid = arena.segment((0, 0, id(lists[0])), 1, "/")
    assert sid not in seen


def test_extend_masks_in_turns_and_resumes() -> None:
    fake = _FakeClock()
    arena = MaskArena(_Reserve())
    names = [f"name{i}" for i in range(1_000)]
    sid = arena.segment((1, 0, id(names)), 1, "/")
    # the clock reads at every 64 names; the turn ends at the third read
    stamps = iter([0.0, 0.001, 0.009])

    def tick_clock() -> float:
        fake.reads += 1
        return next(stamps, 1.0)

    clock = TurnClock(8.0, tick_clock)
    assert not arena.extend(sid, names, clock)
    seg = arena.info(sid)
    assert seg is not None
    assert seg.count == 2 * PALETTE_CHECK_EVERY
    assert not arena.extend(sid, names, clock)  # the turn is over: no work
    seg = arena.info(sid)
    assert seg is not None
    assert seg.count == 2 * PALETTE_CHECK_EVERY
    assert arena.extend(sid, names, _never())
    assert arena.masked_names == 1_000
    sids, rows = arena.candidates(char_mask("name999"), False)
    assert (sid, 999) in set(zip(sids.tolist(), rows.tolist(), strict=True))
    # more names appended to the same list: only the new ones are masked
    names.extend(["appended_x"])
    assert arena.extend(sid, names, _never())
    assert _found(arena, "appended") == {(sid, 1_000)}
    # a list shorter than what was masked is masked again from its start
    del names[10:]
    assert arena.extend(sid, names, _never())
    assert arena.masked_names == 10
    assert _found(arena, "appended") == set()
    assert _found(arena, "name9") == {(sid, 9)}


def test_rebasing_a_100000_name_node_finds_the_new_window() -> None:
    """M11: a 100,000-name node rebased to another window (new names list, gen + 1): a query
    for a name only in the new window finds it, and no row of the old window is returned."""
    arena = MaskArena(_Reserve())
    old = [f"wa{i:06d}" for i in range(100_000)]
    new = [f"wb{i:06d}" for i in range(100_000, 200_000)]
    other = [f"other{i}" for i in range(100)]
    sid_other = _fill(arena, (2, 0, id(other)), other)
    sid_old = _fill(arena, (1, 0, id(old)), old)
    assert _found(arena, "wa012345") >= {(sid_old, 12_345)}
    sid_new = arena.segment((1, 1, id(new)), 1, "/g")
    assert arena.info(sid_old) is None
    assert arena.extend(sid_new, new, _never())
    hits = _found(arena, "wb112345")
    assert (sid_new, 12_345) in hits
    assert all(s == sid_new for s, _ in hits)
    assert _found(arena, "wa012345") == set()
    assert {s for s, _ in _found(arena, "other")} == {sid_other}
    # every returned row names a name that really passes the prefilter
    qm = char_mask("wb112345")
    for s, r in hits:
        assert s == sid_new
        assert char_mask(new[r]) & qm == qm


def test_prefilter_never_drops_a_true_match() -> None:
    """Property (8.1.2): a query that is a subsequence of the scored text, a name's first 256
    characters (name mode) or path_tail(parent) + its first 256 (path mode), always passes."""
    rng = random.Random(21)
    for _ in range(property_trials()):
        arena = MaskArena(_Reserve())
        nodes: list[tuple[int, list[str], str]] = []
        for nid in range(rng.randint(1, 6)):
            names = [_random_name(rng) for _ in range(rng.randint(1, 30))]
            depth = rng.randint(0, 3)
            parent = "/" + "/".join(
                _random_name(rng, 12).replace("/", "_") or "g" for _ in range(depth)
            )
            if rng.random() < 0.1:
                parent = "/" + "p" * 300 + "/" + _random_name(rng, 300).replace("/", "")
            sid = _fill(arena, (nid, 0, id(names)), names, parent)
            nodes.append((sid, names, parent))
        for _ in range(10):
            sid, names, parent = rng.choice(nodes)
            row = rng.randrange(len(names))
            name = names[row]
            folded, _ = name_text(name)
            q = _subsequence(rng, folded)
            if q:
                assert fuzzy_score(folded, q) is not None
                assert (sid, row) in _found(arena, q), (name, q)
            text = path_tail(parent) + folded
            pq = _subsequence(rng, text, 8)
            assert path_score(path_tail(parent), name, pq) is not None
            assert (sid, row) in _found(arena, pq, by_path=True), (parent, name, pq)


def test_candidates_equal_a_brute_force_filter_after_random_operations() -> None:
    """Property: segments added, extended in partial turns, rebased, appended to, shrunk,
    dropped by drop_missing and drop_file, with compaction along the way; after every step
    the candidates of random queries in both modes equal a brute-force filter over the live
    masked names, and every live segment's masks equal masks_of of its names."""
    rng = random.Random(33)
    masks: dict[str, int] = {}  # the brute force's own masks, by name
    trials = max(20, property_trials() // 2)
    for _ in range(trials):
        reserve = _Reserve()
        arena = MaskArena(reserve)
        live: dict[int, tuple[tuple[int, int, int], list[str], str, int, int]] = {}
        gens: dict[int, int] = {}
        for _step in range(60):
            op = rng.random()
            if op < 0.45 or not live:
                nid = rng.randint(0, 25)
                gen = gens.get(nid, 0)
                if rng.random() < 0.3:
                    gen += 1
                gens[nid] = gen
                names = [_random_name(rng, 12) for _ in range(rng.randint(0, 200))]
                existing = next((v for v in live.values() if v[0][0] == nid), None)
                if existing is not None and existing[0][1] == gen:
                    names = existing[1]
                    names.extend(_random_name(rng, 12) for _ in range(rng.randint(0, 50)))
                key = (nid, gen, id(names))
                path = f"/f{nid % 3}/node{nid}"
                file_id = nid % 3
                sid = arena.segment(key, file_id, path)
                for s in [s for s, v in live.items() if v[0][0] == nid and s != sid]:
                    del live[s]
                budget = rng.choice([1e-9, 3_600_000.0])
                done = arena.extend(sid, names, TurnClock(budget))
                if rng.random() < 0.5 and not done:
                    done = arena.extend(sid, names, _never())
                seg = arena.info(sid)
                assert seg is not None
                live[sid] = (key, names, path, file_id, seg.count)
            elif op < 0.6:
                sid = rng.choice(list(live))
                names = live[sid][1]
                if names and rng.random() < 0.5:
                    del names[rng.randrange(len(names)) :]
                arena.extend(sid, names, _never())
                seg = arena.info(sid)
                assert seg is not None
                live[sid] = (*live[sid][:4], seg.count)
            elif op < 0.85:
                doomed = {s for s in live if rng.random() < 0.3}
                keys = {live[s][0] for s in live if s not in doomed}
                if rng.random() < 0.5:
                    arena.drop_missing(keys.__contains__)
                else:
                    while not arena.drop_missing(keys.__contains__, TurnClock(1e-9)):
                        pass
                for s in doomed:
                    del live[s]
            else:
                fid = rng.randint(0, 2)
                arena.drop_file(fid)
                for s in [s for s, v in live.items() if v[3] == fid]:
                    del live[s]
            # the arena's own view
            assert arena.live_segments == len(live)
            assert arena.masked_names == sum(v[4] for v in live.values())
            # never three quarters dead (calls with a late clock may defer a compaction)
            assert arena.dead_slots == 0 or 4 * arena.dead_slots < 3 * arena.used_slots
            assert arena.nbytes <= arena.reserved == reserve.held
            for sid, (key, _names, _path, file_id, count) in live.items():
                seg = arena.info(sid)
                assert seg is not None
                assert seg.key == key
                assert seg.file_id == file_id
                assert seg.count == count
            for _q in range(3):
                q = _random_name(rng, 3)
                for by_path in (False, True):
                    want: set[tuple[int, int]] = set()
                    qm = char_mask(q)
                    for sid, (_key, names, path, _f, count) in live.items():
                        pm = char_mask(path_tail(path)) if by_path else 0
                        need = qm & ~pm
                        for r in range(count):
                            name = names[r]
                            m = masks.get(name)
                            if m is None:
                                m = masks[name] = char_mask(name[:FUZZY_NAME_MAX])
                            if m & need == need:
                                want.add((sid, r))
                    assert _found(arena, q, by_path=by_path) == want


def test_compaction_keeps_every_live_mask() -> None:
    reserve = _Reserve()
    arena = MaskArena(reserve)
    lists = {nid: [f"n{nid}_{i}" for i in range(300)] for nid in range(40)}
    sids = {nid: _fill(arena, (nid, 0, id(names)), names) for nid, names in lists.items()}
    capacity = arena.capacity
    # grow every other node (relocations leave dead ranges), then drop a third of them
    for nid in range(0, 40, 2):
        lists[nid].extend(f"grown{nid}_{i}" for i in range(500))
        assert arena.extend(sids[nid], lists[nid], _never())
    doomed = set(range(0, 40, 3))
    keys = {(nid, 0, id(lists[nid])) for nid in lists if nid not in doomed}
    arena.drop_missing(keys.__contains__)
    assert arena.dead_slots == 0 or 2 * arena.dead_slots < arena.used_slots
    for nid, names in lists.items():
        seg = arena.info(sids[nid])
        if nid in doomed:
            assert seg is None
            continue
        assert seg is not None
        assert seg.count == len(names)
        for row in (0, len(names) // 2, len(names) - 1):
            assert (sids[nid], row) in _found(arena, names[row])
    total_live = sum(len(lists[n]) for n in lists if n not in doomed)
    assert arena.masked_names == total_live
    assert arena.capacity >= capacity
    _assert_masks_intact(arena, {sids[n]: lists[n] for n in lists if n not in doomed})


def _assert_masks_intact(arena: MaskArena, segments: dict[int, list[str]]) -> None:
    """White box: each live segment's slots hold masks_of(its names) and name it as owner, and
    no other slot has an owner."""
    owned = 0
    for sid, names in segments.items():
        seg = arena.info(sid)
        assert seg is not None
        a, b = seg.start, seg.start + seg.count
        assert arena._masks[a:b].tolist() == masks_of(names, 0, seg.count).tolist()
        assert set(arena._owner[a:b].tolist()) <= {sid & 0xFFFF_FFFF}
        owned += seg.count
    assert int(np.count_nonzero(arena._owner[: arena.used_slots])) == owned
    assert not arena._owner[arena.used_slots :].any()


def test_compaction_moves_big_segments_and_batches_small_ones() -> None:
    """A compaction over a 70,000-name segment (a slice copy), 2,000 small segments (moved in
    batches of at most 65,536 masks) and an 80,000-name one: every live mask survives."""
    arena = MaskArena(_Reserve())
    rng = random.Random(8)
    segments: dict[int, list[str]] = {}
    big1 = [f"big1_{i}" for i in range(70_000)]
    segments[_fill(arena, (1, 0, id(big1)), big1)] = big1
    small: list[tuple[int, list[str]]] = []
    for k in range(2_000):
        names = [_random_name(rng, 10) for _ in range(50)]
        sid = _fill(arena, (10 + k, 0, id(names)), names)
        segments[sid] = names
        small.append((sid, names))
    big2 = [f"big2_{i}" for i in range(80_000)]
    sid_big2 = _fill(arena, (2, 0, id(big2)), big2)
    segments[sid_big2] = big2
    tail = ["tail"]
    segments[_fill(arena, (3, 0, id(tail)), tail)] = tail
    _assert_masks_intact(arena, segments)
    doomed = {sid for sid, _ in rng.sample(small, 1_500)} | {sid_big2}
    keys = set()
    for sid in segments:
        seg = arena.info(sid)
        assert seg is not None
        if sid not in doomed:
            keys.add(seg.key)
    arena.drop_missing(keys.__contains__)
    assert arena.info(sid_big2) is None
    for sid in doomed:
        assert arena.info(sid) is None
        del segments[sid]
    assert arena.dead_slots == 0  # 155,000 of 250,051 slots went dead: compacted
    assert arena.used_slots == sum(len(v) for v in segments.values())
    _assert_masks_intact(arena, segments)
    everything = _found(arena, "")
    assert everything == {(sid, r) for sid, names in segments.items() for r in range(len(names))}
    assert (next(iter(segments)), 69_999) in _found(arena, "big1_69999")


def test_compaction_happens_when_half_is_dead() -> None:
    arena = MaskArena(_Reserve())
    lists = [[f"x{i}_{j}" for j in range(100)] for i in range(10)]
    sids = [_fill(arena, (i, 0, id(names)), names) for i, names in enumerate(lists)]
    keys = {(i, 0, id(lists[i])) for i in range(10)}
    # drop the first four (not the last range): 400 dead slots of 1,000
    for i in range(4):
        keys.discard((i, 0, id(lists[i])))
    arena.drop_missing(keys.__contains__)
    assert arena.dead_slots == 400
    keys.discard((4, 0, id(lists[4])))
    arena.drop_missing(keys.__contains__)  # 500 of 1,000 dead: compacted
    assert arena.dead_slots == 0
    for i in range(5, 10):
        seg = arena.info(sids[i])
        assert seg is not None
        assert seg.start == (i - 5) * 100
        assert _found(arena, f"x{i}_57") >= {(sids[i], 57)}


def test_compaction_waits_for_the_first_half_of_a_turn() -> None:
    """Rule 69: a compaction (3-8 ms at 200,000 masks) runs only where a turn has time left:
    segment() leaves it to the next clocked call, a call late in its turn too; three quarters
    dead compacts at once."""
    arena = MaskArena(_Reserve())
    lists = [[f"k{i}_{j}" for j in range(100)] for i in range(10)]
    sids = [_fill(arena, (i, 0, id(names)), names) for i, names in enumerate(lists)]
    for i in range(6):  # six rebases through segment(): 600 of 1,000 slots dead
        fresh: list[str] = []
        arena.segment((i, 1, id(fresh)), 1, "/g")
    assert arena.dead_slots == 600
    fake = _FakeClock()
    clock = TurnClock(8.0, fake)
    fake.now = 0.005  # 5 ms into an 8 ms turn: too late
    assert arena.extend(sids[9], lists[9], clock)
    assert arena.dead_slots == 600
    clock.start()
    fake.now = 0.0052  # 0.2 ms into a fresh turn
    assert arena.extend(sids[9], lists[9], clock)
    assert arena.dead_slots == 0
    assert arena.used_slots == 400
    for i in range(6, 10):
        seg = arena.info(sids[i])
        assert seg is not None
        assert seg.start == (i - 6) * 100
    # three quarters dead compacts at once, even inside segment()
    for i in (6, 7):
        fresh = []
        arena.segment((i, 2, id(fresh)), 1, "/g")
    assert arena.dead_slots == 200
    fresh = []
    arena.segment((8, 2, id(fresh)), 1, "/g")
    assert arena.dead_slots == 0
    assert arena.used_slots == 100
    assert (sids[9], 42) in _found(arena, "k9_42")


def test_dropping_the_last_range_hands_it_back() -> None:
    arena = MaskArena(_Reserve())
    a = [f"a{i}" for i in range(10)]
    b = [f"b{i}" for i in range(10)]
    _fill(arena, (1, 0, id(a)), a)
    _fill(arena, (2, 0, id(b)), b)
    arena.drop_missing(lambda key: key[0] == 1)
    assert arena.dead_slots == 0
    c = [f"c{i}" for i in range(5)]
    sid_c = _fill(arena, (3, 0, id(c)), c)
    seg = arena.info(sid_c)
    assert seg is not None
    assert seg.start == 10


def test_drop_missing_in_turns_resumes() -> None:
    arena = MaskArena(_Reserve())
    lists = [[f"m{i}"] for i in range(1_000)]
    for i, names in enumerate(lists):
        _fill(arena, (i, 0, id(names)), names)
    calls = 0

    def live(key: tuple[int, int, int]) -> bool:
        nonlocal calls
        calls += 1
        return key[0] % 2 == 0

    rounds = 0
    while not arena.drop_missing(live, TurnClock(1e-9)):
        rounds += 1
    assert rounds >= 1_000 // PALETTE_CHECK_EVERY - 1
    assert calls == 1_000
    assert arena.live_segments == 500
    # a clock already over does nothing
    clock = TurnClock(1e-9)
    clock.tick(PALETTE_CHECK_EVERY)
    assert clock.over
    calls = 0
    assert not arena.drop_missing(live, clock) or arena.live_segments == 500
    assert calls == 0


def test_drop_file_drops_only_that_file() -> None:
    arena = MaskArena(_Reserve())
    keep = ["keep_me"]
    gone = ["gone_now"]
    sid_keep = arena.segment((1, 0, id(keep)), 1, "/")
    arena.extend(sid_keep, keep, _never())
    sid_gone = arena.segment((2, 0, id(gone)), 2, "/")
    arena.extend(sid_gone, gone, _never())
    arena.drop_file(2)
    assert arena.info(sid_gone) is None
    assert arena.info(sid_keep) is not None
    assert _found(arena, "gone") == set()
    assert _found(arena, "keep") == {(sid_keep, 0)}


def test_empty_and_zero_queries() -> None:
    arena = MaskArena(_Reserve())
    sids, rows = arena.candidates(char_mask("a"), False)
    assert sids.shape == rows.shape == (0,)
    names = ["a", "b", ""]
    sid = _fill(arena, (1, 0, id(names)), names)
    other = ["c"]
    pending = arena.segment((2, 0, id(other)), 1, "/")  # never masked: never a candidate
    assert _found(arena, "") == {(sid, 0), (sid, 1), (sid, 2)}
    assert _found(arena, "", by_path=True) == {(sid, 0), (sid, 1), (sid, 2)}
    assert all(s != pending for s, _ in _found(arena, ""))
    # in path mode the path's characters need not be in the name
    assert _found(arena, "/g") == set()
    assert _found(arena, "/g", by_path=True) == {(sid, 0), (sid, 1), (sid, 2)}
    assert _found(arena, "/gb", by_path=True) == {(sid, 1)}


def test_reservations_cover_the_arena_and_are_released() -> None:
    reserve = _Reserve()
    arena = MaskArena(reserve)
    assert reserve.totals == []
    names = [f"r{i}" for i in range(50_000)]
    _fill(arena, (1, 0, id(names)), names)
    assert reserve.totals
    assert all(t % (64 * 1_024) == 0 for t in reserve.totals)
    assert arena.nbytes <= arena.reserved == reserve.held
    assert arena.nbytes >= 50_000 * 12 + SEGMENT_BYTES
    calls = len(reserve.totals)
    # small segments within the reservation do not call reserve
    for i in range(20):
        few = [f"s{i}"]
        _fill(arena, (100 + i, 0, id(few)), few)
    assert len(reserve.totals) <= calls + 1
    arena.release()
    assert reserve.held == 0
    assert reserve.totals[-1] == 0
    assert arena.reserved == 0
    assert arena.live_segments == 0
    assert arena.masked_names == 0
    assert _found(arena, "r1") == set()
    arena.release()  # idempotent: no second reserve(0)
    assert reserve.totals.count(0) == 1


def test_refused_growth_leaves_names_unmasked_until_granted() -> None:
    reserve = _Reserve(refuse_above=128 * 1_024)
    arena = MaskArena(reserve)
    small = [f"s{i}" for i in range(100)]
    sid_small = _fill(arena, (1, 0, id(small)), small)
    big = [f"b{i}" for i in range(200_000)]
    sid_big = arena.segment((2, 0, id(big)), 1, "/")
    assert arena.extend(sid_big, big, _never())  # nothing more it can do now
    assert arena.refused
    seg = arena.info(sid_big)
    assert seg is not None
    assert seg.count == 0
    assert arena.nbytes <= arena.reserved == reserve.held <= 128 * 1_024
    small_hits = _found(arena, "s99")
    assert (sid_small, 99) in small_hits
    assert {sid for sid, _ in small_hits} == {sid_small}
    reserve.refuse_above = None
    assert arena.extend(sid_big, big, _never())
    assert not _refused(arena)
    seg = arena.info(sid_big)
    assert seg is not None
    assert seg.count == 200_000


def test_arena_and_entries_hold_plain_values() -> None:
    arena = MaskArena(_Reserve())
    names = ["x"]
    sid = _fill(arena, (1, 0, id(names)), names)
    seg = arena.info(sid)
    assert seg is not None
    assert_plain(seg)
    assert_plain(Ranked((1, 2, 3), "item"))


# ============================================================================== timings
@dataclass
class _Node:
    nid: int
    names: list[str]
    path: str
    file_id: int = 1
    tail: str = ""

    def __post_init__(self) -> None:
        self.tail = path_tail(self.path)


@dataclass
class _Driver:
    """A local stand-in for the palette's time-bounded work (rule 69; the real one is
    ``ui/palette``, wave 2): mask building node by node and scans, each ``next()`` of their
    generators one turn under :class:`TurnClock`; :meth:`run` records each turn's wall time."""

    nodes: list[_Node]
    arena: MaskArena = field(default_factory=lambda: MaskArena(lambda _n: True))
    clock: TurnClock = field(default_factory=TurnClock)
    by_sid: dict[int, _Node] = field(default_factory=dict)

    def build(self) -> Iterator[None]:
        i = 0
        clock = self.clock
        while i < len(self.nodes):
            node = self.nodes[i]
            sid = self.arena.segment((node.nid, 0, id(node.names)), node.file_id, node.path)
            self.by_sid[sid] = node
            if self.arena.extend(sid, node.names, clock):
                i += 1
            if clock.tick() or clock.over:
                yield

    def scan(self, query: PaletteQuery, top: TopK) -> Iterator[None]:
        clock = self.clock
        q = query.folded
        sids, rows = self.arena.candidates(char_mask(q), query.by_path)
        n = len(sids)
        i = 0
        by_sid = self.by_sid
        while i < n:
            stop = min(n, i + PALETTE_CHECK_EVERY)
            for sid, row in zip(sids[i:stop].tolist(), rows[i:stop].tolist(), strict=True):
                node = by_sid[sid]
                name = node.names[row]
                if query.by_path:
                    score = path_score(node.tail, name, q)
                else:
                    folded, original = name_text(name)
                    score = fuzzy_score(folded, q, original)
                if score is not None:
                    key = (score, -len(name), 0)
                    if top.would_enter(key):
                        top.push(Ranked(key, (node.nid, row)))
            done = stop - i
            i = stop
            if clock.tick(done):
                yield

    def drop(self, live: Callable[[tuple[int, int, int]], bool]) -> Iterator[None]:
        while not self.arena.drop_missing(live, self.clock):
            yield

    def run(self, work: Iterator[None], turns: list[float]) -> None:
        """Run ``work`` to its end, one turn per ``next()``, appending each turn's ms."""
        clock = self.clock
        while True:
            t0 = time.perf_counter()
            clock.start()
            try:
                next(work)
            except StopIteration:
                turns.append((time.perf_counter() - t0) * 1000.0)
                return
            turns.append((time.perf_counter() - t0) * 1000.0)


def _frozen[T](fn: Callable[[], T]) -> T:
    """Run ``fn`` with the collector frozen (M4 rule 44)."""
    gc.collect()
    gc.freeze()
    try:
        return fn()
    finally:
        gc.unfreeze()


def _check_turns(label: str, turns: list[float]) -> None:
    worst = max(turns)
    median = statistics.median(turns)
    print(f"{label}: {len(turns)} turns, median {median:.2f} ms, max {worst:.2f} ms")  # noqa: T201
    assert worst <= ui_limit(16.0), f"{label}: a turn of {worst:.2f} ms (median {median:.2f})"
    assert median <= ui_limit(10.0), f"{label}: median turn {median:.2f} ms (max {worst:.2f})"


@pytest.fixture(scope="module")
def pl1_names() -> list[str]:
    return realistic_names(200_000)


def _timed_median(fn: Callable[[], object], repeats: int = 7) -> tuple[float, float]:
    def run() -> tuple[float, float]:
        fn()  # warm-up
        times = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            fn()
            times.append((time.perf_counter() - t0) * 1000.0)
        return statistics.median(times), max(times)

    return _frozen(run)


def test_masks_of_4096_names_timing(pl1_names: list[str]) -> None:
    """8.4: masks of 4,096 names, median ≤ 8 ms (1.26 ms per 1,000 [PL1])."""
    median, worst = _timed_median(lambda: masks_of(pl1_names, 100_000, 104_096))
    print(f"masks of 4,096 names: median {median:.2f} ms, max {worst:.2f} ms")  # noqa: T201
    assert median <= ui_limit(8.0)
    long_names = adversarial_names("cjk1000", 4_096)
    median, worst = _timed_median(lambda: masks_of(long_names, 0, 4_096), repeats=5)
    print(f"masks of 4,096 CJK names of 1,000 chars: {median:.2f} ms, max {worst:.2f}")  # noqa: T201


@pytest.mark.parametrize("per_node", [500, 4], ids=["400-nodes", "50000-nodes"])
def test_arena_prefilter_timing(pl1_names: list[str], per_node: int) -> None:
    """8.4: one prefilter over PL1's 200,000 names (400 nodes as PL1, and the 50,000-node
    arena of PL2): ≤ 2 ms by name, ≤ 3 ms by path (0.33 / 0.73 ms [PL2])."""
    driver = _Driver(
        [
            _Node(i + 1, ns, f"/g{i % 50}/n{i}")
            for i, ns in enumerate(split_nodes(pl1_names, per_node))
        ]
    )
    driver.clock = _never()
    for _ in driver.build():
        pass
    assert driver.arena.masked_names == 200_000
    worst_name = 0.0
    worst_path = 0.0
    for q in PL1_QUERIES:
        by_name = functools.partial(driver.arena.candidates, char_mask(q), False)
        median, _ = _timed_median(by_name)
        worst_name = max(worst_name, median)
        by_path = functools.partial(driver.arena.candidates, char_mask("/" + q), True)
        median, _ = _timed_median(by_path)
        worst_path = max(worst_path, median)
    print(f"prefilter ({per_node} per node): name {worst_name:.2f} ms, path {worst_path:.2f} ms")  # noqa: T201
    assert worst_name <= ui_limit(2.0)
    assert worst_path <= ui_limit(3.0)


def test_turns_on_pl1_names(pl1_names: list[str]) -> None:
    """Rule 69, 8.4: building PL1's 200,000 masks and scanning every PL1 query (path mode
    too) never takes a turn over 16 ms (median ≤ 10 ms)."""
    driver = _Driver(
        [_Node(i + 1, ns, f"/g{i}") for i, ns in enumerate(split_nodes(pl1_names, 500))]
    )
    build: list[float] = []
    scans: list[float] = []

    def run() -> None:
        driver.run(driver.build(), build)
        for q in (*PL1_QUERIES, "/g1", "/temp"):
            top = TopK()
            driver.run(driver.scan(PaletteQuery.parse(q), top), scans)

    _frozen(run)
    assert driver.arena.masked_names == 200_000
    _check_turns("PL1 build", build)
    _check_turns("PL1 scans", scans)


@pytest.mark.parametrize("kind", ["a1000", "long_name", "x255", "cjk1000"])
def test_turns_on_adversarial_names(kind: AdversarialKind) -> None:
    """Rule 69, 8.4 with PL2's adversarial names (8,192 of them, as PL2 measured): masks of
    1,000-character names and their worst queries, by name and by path."""
    names = adversarial_names(kind, 8_192)
    nodes = [
        _Node(i + 1, ns, "/adv/" + ns[0][:300] * 2) for i, ns in enumerate(split_nodes(names, 512))
    ]
    driver = _Driver(nodes)
    build: list[float] = []
    scans: list[float] = []
    query = ADVERSARIAL_QUERIES[kind]

    def run() -> None:
        driver.run(driver.build(), build)
        for q in (query, "/" + query):
            top = TopK()
            driver.run(driver.scan(PaletteQuery.parse(q), top), scans)
            assert len(top) == PALETTE_MAX_RESULTS

    _frozen(run)
    _check_turns(f"{kind} build", build)
    _check_turns(f"{kind} scans", scans)


def test_turns_on_a_50000_node_arena_with_a_path_query(pl1_names: list[str]) -> None:
    """Rule 69, 8.4: 200,000 names in 50,000 nodes: the build, a "/" query matching every name
    by path, "/g1" and "t", then half the nodes unloaded and swept by drop_missing in turns
    (with the compaction it triggers)."""
    nodes = [
        _Node(i + 1, ns, f"/g{i % 97}/node{i}") for i, ns in enumerate(split_nodes(pl1_names, 4))
    ]
    driver = _Driver(nodes)
    build: list[float] = []
    scans: list[float] = []
    drops: list[float] = []

    def run() -> None:
        driver.run(driver.build(), build)
        for q in ("/", "/g1", "t"):
            top = TopK()
            driver.run(driver.scan(PaletteQuery.parse(q), top), scans)
            assert len(top) == PALETTE_MAX_RESULTS
        keep = {(n.nid, 0, id(n.names)) for n in nodes if n.nid % 3 == 0}
        driver.run(driver.drop(keep.__contains__), drops)
        # the palette's next build pass: its turns compact what is left dead
        driver.nodes = [n for n in nodes if n.nid % 3 == 0]
        driver.run(driver.build(), rebuild)

    rebuild: list[float] = []
    _frozen(run)
    arena = driver.arena
    assert arena.live_segments == 16_666
    assert arena.masked_names == 4 * 16_666
    # two thirds went dead: compacted (in a turn's first half) once half was; what died after
    # that stays below half of the used slots, so no compaction is due
    assert arena.used_slots < 100_000
    assert arena.dead_slots == 0 or 2 * arena.dead_slots < arena.used_slots
    _check_turns("50,000-node build", build)
    _check_turns("50,000-node scans", scans)
    _check_turns("50,000-node drop sweep", drops)
    _check_turns("50,000-node rebuild pass", rebuild)
