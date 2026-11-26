"""SearchResultsModel (Milestone 5b contract 4.4.1, 3.8, 5.1, 8.2): append-only rows with
``rowsInserted``, the ``decoded_strings`` lease (``hit_bytes`` + 16 B per row), the roles, the
5.1 row suffixes, and the MATCH_ROLE spans with the tree's ``lower()`` rule when casefold
changes the length ("Straße", "İstanbul")."""

from __future__ import annotations

import random
from collections.abc import Iterator

import pytest
import shiboken6
from PySide6.QtCore import QModelIndex, QObject, Qt
from PySide6.QtGui import QIcon
from PySide6.QtTest import QAbstractItemModelTester
from PySide6.QtWidgets import QApplication

from tests.conftest import property_trials
from tinyh5.core.budget import DECODED_STRINGS, MIN_TOTAL, READ_SCRATCH, MemoryBudget
from tinyh5.core.util import MiB
from tinyh5.services import search_service
from tinyh5.services.search_types import SearchHit, SearchQuery, hit_bytes
from tinyh5.services.types import Kind
from tinyh5.ui.search.model import (
    CYCLE_SUFFIX,
    EXTERNAL_SUFFIX,
    HIT_ROLE,
    KIND_ROLE,
    MATCH_ROLE,
    NAME_SHOWN_MAX,
    PARENT_SHOWN_MAX,
    PATH_ROLE,
    REPEAT_SUFFIX,
    ROW_SLOT_BYTES,
    SOFT_SUFFIX,
    SUFFIX_ROLE,
    TOOLTIP_PATH_MAX,
    USER_SUFFIX,
    SearchResultsModel,
    display_query,
    hit_icon,
    literal_runs,
    locate,
    match_span,
    split_path,
)
from tinyh5.ui.theme.icons import IconSet

pytestmark = pytest.mark.gui

DS = int(Kind.DATASET)
GR = int(Kind.GROUP)


class ModelRig:
    def __init__(self, budget: MemoryBudget | None = None) -> None:
        self.owner = QObject()
        self.budget = budget if budget is not None else MemoryBudget(512 * MiB)
        self.model = SearchResultsModel(self.budget, IconSet(), self.owner)
        self.inserted: list[tuple[int, int]] = []
        self.resets = 0
        self.model.rowsInserted.connect(lambda _p, a, b: self.inserted.append((a, b)))
        self.model.modelReset.connect(self._reset)

    def _reset(self) -> None:
        self.resets += 1

    def role(self, row: int, role: int) -> object:
        return self.model.data(self.model.index(row), role)

    def close(self) -> None:
        self.model.reset()
        shiboken6.delete(self.owner)


@pytest.fixture
def mrig(qapp: QApplication) -> Iterator[ModelRig]:
    r = ModelRig()
    yield r
    r.close()


def q(text: str) -> SearchQuery:
    return SearchQuery.parse(text)


# ---------------------------------------------------------------------------------- appends
def test_append_inserts_rows_and_reserves_their_bytes(mrig: ModelRig) -> None:
    tester = QAbstractItemModelTester(
        mrig.model, QAbstractItemModelTester.FailureReportingMode.Fatal
    )
    batch1 = [SearchHit(f"/g/d{i}", DS, "name") for i in range(5)]
    batch2 = [SearchHit("/g/x", GR, "name", "repeat"), SearchHit("/a", DS, "attr_name", "units")]
    assert mrig.model.append(batch1)
    assert mrig.model.append(batch2)
    assert mrig.model.append([])  # nothing to do
    assert mrig.inserted == [(0, 4), (5, 6)]
    expected = sum(hit_bytes(h) + ROW_SLOT_BYTES for h in batch1 + batch2)
    assert mrig.model.nbytes == expected
    assert mrig.budget.used(DECODED_STRINGS) == expected
    assert mrig.model.rowCount() == 7
    assert mrig.model.rowCount(mrig.model.index(0)) == 0
    assert mrig.model.hits() == tuple(batch1 + batch2)
    assert mrig.model.hit(6) == batch2[1]
    with pytest.raises(IndexError):
        mrig.model.hit(7)
    with pytest.raises(IndexError):
        mrig.model.hit(-1)
    mrig.model.reset()
    assert mrig.resets == 1
    assert mrig.model.rowCount() == 0
    assert mrig.model.nbytes == 0
    assert mrig.budget.used(DECODED_STRINGS) == 0
    assert mrig.model.append(batch1[:1])  # a new lease after a reset
    assert mrig.model.nbytes == hit_bytes(batch1[0]) + ROW_SLOT_BYTES
    del tester


def test_a_batch_that_does_not_fit_is_not_appended(qapp: QApplication) -> None:
    budget = MemoryBudget(MIN_TOTAL)
    r = ModelRig(budget)
    try:
        assert r.model.append([SearchHit("/a", DS, "name")])
        before = r.model.nbytes
        hog = budget.reserve(READ_SCRATCH, budget.available(READ_SCRATCH, borrow=True), borrow=True)
        try:
            assert not r.model.append([SearchHit("/b", DS, "name")])
            assert r.model.rowCount() == 1
            assert r.model.nbytes == before
            assert r.inserted == [(0, 0)]
        finally:
            hog.release()
        assert r.model.append([SearchHit("/b", DS, "name")])
    finally:
        r.close()
    assert budget.used(DECODED_STRINGS) == 0


def test_flags(mrig: ModelRig) -> None:
    mrig.model.append([SearchHit("/a", DS, "name")])
    flags = mrig.model.flags(mrig.model.index(0))
    assert flags & Qt.ItemFlag.ItemIsSelectable
    assert flags & Qt.ItemFlag.ItemIsEnabled
    assert not flags & Qt.ItemFlag.ItemIsEditable
    assert mrig.model.flags(QModelIndex()) == Qt.ItemFlag.NoItemFlags
    assert mrig.model.data(QModelIndex()) is None
    assert mrig.model.data(mrig.model.index(5)) is None


# ---------------------------------------------------------------------------------- roles
@pytest.mark.parametrize(
    ("hit", "suffix", "icon"),
    [
        (SearchHit("/g/temp", DS, "name"), "", "dataset"),
        (SearchHit("/g/sub", GR, "name"), "", "group"),
        (SearchHit("/g/type", int(Kind.DATATYPE), "name"), "", "datatype"),
        (SearchHit("/g/soft", int(Kind.SOFT), "name"), SOFT_SUFFIX, "soft_link"),
        (SearchHit("/g/ext", int(Kind.EXTERNAL), "name"), EXTERNAL_SUFFIX, "external_link"),
        (SearchHit("/g/user", int(Kind.USER_LINK), "name"), USER_SUFFIX, "soft_link"),
        (SearchHit("/g/up", GR, "name", "cycle"), CYCLE_SUFFIX, "cycle"),
        (SearchHit("/g/again", GR, "name", "repeat"), REPEAT_SUFFIX, "group"),
        (SearchHit("/g/bad", int(Kind.UNKNOWN), "name"), "", "warning"),
        (SearchHit("/g/temp", DS, "attr_name", "units"), " · attribute “units”", "dataset"),
        (
            SearchHit("/g/temp", DS, "attr_value", "units=kelvin"),
            " · attribute “units” = kelvin",
            "dataset",
        ),
        (SearchHit("/g/t", DS, "attr_value", "eq=a=b"), " · attribute “eq” = a=b", "dataset"),
        (
            SearchHit("/g/t", DS, "attr_value", "n" * 79 + "…"),
            f" · attribute “{'n' * 79}…” = …",
            "dataset",
        ),
        (SearchHit("/g/t", DS, "attr_value", "x=\x07"), " · attribute “x” = \\x07", "dataset"),
        (SearchHit("/g/cyc", GR, "path", "cycle"), CYCLE_SUFFIX, "cycle"),
    ],
)
def test_suffix_and_icon_matrix(mrig: ModelRig, hit: SearchHit, suffix: str, icon: str) -> None:
    mrig.model.append([hit])
    assert mrig.role(0, SUFFIX_ROLE) == suffix
    assert hit_icon(hit) == icon
    assert isinstance(mrig.role(0, Qt.ItemDataRole.DecorationRole), QIcon)
    assert mrig.role(0, HIT_ROLE) == hit
    assert mrig.role(0, KIND_ROLE) == hit.kind


def test_exact_suffix_strings() -> None:
    assert SOFT_SUFFIX == " → soft link"
    assert EXTERNAL_SUFFIX == " → external link"
    assert CYCLE_SUFFIX == " (cycle)"
    assert REPEAT_SUFFIX == " (already searched)"


def test_value_suffix_is_clipped_at_80_characters(mrig: ModelRig) -> None:
    # the worker clips the whole detail to 80; the row clips the value again (5.1)
    mrig.model.append([SearchHit("/a", DS, "attr_value", "u=" + "v" * 200)])
    suffix = mrig.role(0, SUFFIX_ROLE)
    assert isinstance(suffix, str)
    value = suffix.split(" = ", 1)[1]
    assert len(value) == 80
    assert value.endswith("…")


def test_display_path_and_tooltip(mrig: ModelRig) -> None:
    mrig.model.append(
        [
            SearchHit("/grp/sub/temp", DS, "name"),
            SearchHit("/top", GR, "path"),
            SearchHit("/", GR, "attr_name", "title"),
            SearchHit("/g/s", int(Kind.SOFT), "name"),
            SearchHit("/g/up", GR, "name", "cycle"),
            SearchHit("/g/v", DS, "attr_value", "units=K"),
        ]
    )
    assert [mrig.role(r, Qt.ItemDataRole.DisplayRole) for r in range(6)] == [
        "temp", "top", "/", "s", "up", "v",
    ]  # fmt: skip
    assert [mrig.role(r, PATH_ROLE) for r in range(6)] == ["/grp/sub", "/", "", "/g", "/g", "/g"]
    assert mrig.role(0, Qt.ItemDataRole.ToolTipRole) == "/grp/sub/temp\nMatched: the name"
    assert mrig.role(1, Qt.ItemDataRole.ToolTipRole) == "/top\nMatched: the path"
    assert mrig.role(2, Qt.ItemDataRole.ToolTipRole) == "/\nMatched: attribute “title”"
    assert mrig.role(3, Qt.ItemDataRole.ToolTipRole) == (
        "/g/s\nMatched: the name\nA soft link: the search does not follow it."
    )
    assert mrig.role(4, Qt.ItemDataRole.ToolTipRole) == (
        "/g/up\nMatched: the name\nA link back to an enclosing group: it is not searched again."
    )
    assert mrig.role(5, Qt.ItemDataRole.ToolTipRole) == "/g/v\nMatched: attribute “units” = K"
    assert mrig.role(0, Qt.ItemDataRole.EditRole) is None


def test_names_that_are_not_utf8_are_escaped(mrig: ModelRig) -> None:
    mrig.model.append([SearchHit("/g\udcff/n\udcfeame\x01", DS, "name")])
    assert mrig.role(0, Qt.ItemDataRole.DisplayRole) == "n\\xfeame\\x01"
    assert mrig.role(0, PATH_ROLE) == "/g\\xff"


def test_long_names_and_paths_are_bounded(mrig: ModelRig) -> None:
    deep = "/" + "/".join(f"level{i:05d}" for i in range(20_000))  # ~240,000 characters
    name = "n" * 200_000
    mrig.model.append([SearchHit(f"{deep}/{name}", DS, "name")])
    shown = mrig.role(0, Qt.ItemDataRole.DisplayRole)
    parent = mrig.role(0, PATH_ROLE)
    tip = mrig.role(0, Qt.ItemDataRole.ToolTipRole)
    assert isinstance(shown, str)
    assert isinstance(parent, str)
    assert isinstance(tip, str)
    assert len(shown) == NAME_SHOWN_MAX
    assert parent.startswith("…")
    assert len(parent) == PARENT_SHOWN_MAX + 1
    assert parent.endswith("level19999")
    first = tip.split("\n", 1)[0]
    assert len(first) == TOOLTIP_PATH_MAX + 1
    assert first.endswith(name[-10:])


def test_split_path_and_display_query() -> None:
    assert split_path("/") == ("", "/")
    assert split_path("") == ("", "/")
    assert split_path("/a") == ("/", "a")
    assert split_path("/a/b/c") == ("/a/b", "c")
    assert display_query("temp") == "temp"
    assert display_query("x" * 60) == "x" * 60
    assert display_query("x" * 61) == "x" * 60 + "…"
    assert display_query("a\x01b") == "a\\x01b"
    assert display_query("\x01" * 30) == ("\\x01" * 15) + "…"
    # one rule for the pane and the search task's label (review finding 5)
    for text in ("x" * 59, "x" * 60, "x" * 61, "x" * 256, "\x01" * 30, "a\nb"):
        assert display_query(text) == search_service.query_text(text)


# ---------------------------------------------------------------------------------- spans
def test_match_role_strasse_and_istanbul(mrig: ModelRig) -> None:
    """Contract 4.4.1 and 14 Minor 14: located on casefold, or on lower() when casefold
    changes the length (the tree's rule)."""
    mrig.model.append([SearchHit("/Straße", DS, "name"), SearchHit("/İstanbul", DS, "name")])
    cases = [
        ("ss", (None, None)),  # "ß" folds to "ss": lower() keeps "ß", so no span (tree rule)
        ("stra", ((0, 4), None)),
        ("e", ((5, 6), None)),
        ("i", (None, (0, 1))),  # "İ" folds and lowers to "i" + U+0307: the span is "İ"
        ("st", ((0, 2), (1, 3))),  # mapped back: "st" of "İstanbul", not "ta"
        ("bul", (None, (5, 8))),
        ("İst", (None, (0, 3))),
    ]
    for text, expected in cases:
        mrig.model.set_query(q(text))
        assert (mrig.role(0, MATCH_ROLE), mrig.role(1, MATCH_ROLE)) == expected, text


def _tree_rule(text: str, query_folded: str) -> tuple[int, int] | None:
    """``ui/tree/model.py`` ``_match`` (start, length) as (start, end)."""
    folded = text.casefold()
    at = folded.find(query_folded)
    if at < 0:
        return None
    if len(folded) == len(text):
        return at, at + len(query_folded)
    lowered = text.lower()
    at = lowered.find(query_folded)
    return (at, at + len(query_folded)) if at >= 0 else None


def test_spans_equal_the_trees_wherever_lower_keeps_the_length() -> None:
    rng = random.Random(5_101)
    alphabet = "abcsSßtTİiıIΣσςKKǅǆ_-. 01é日本"
    for _ in range(property_trials() * 20):
        name = "".join(rng.choice(alphabet) for _ in range(rng.randint(1, 12)))
        start = rng.randint(0, len(name) - 1)
        piece = name[start : start + rng.randint(1, 4)]
        needle = piece.casefold()
        if not needle or "/" in needle:
            continue
        ours = locate(name, needle)
        theirs = _tree_rule(name, needle)
        if len(name.lower()) == len(name):
            assert ours == theirs, (name, needle)
        if ours is not None:  # always a span of the displayed name
            assert 0 <= ours[0] < ours[1] <= len(name), (name, needle, ours)


def test_name_scope_spans() -> None:
    assert match_span("temperature", q("PER"), "name") == (3, 6)
    assert match_span("temperature", q("xyz"), "name") is None
    assert match_span("temperature", None, "name") is None
    assert match_span("temperature", q("temp"), "attr_name") is None
    assert match_span("temperature", q("temp"), "attr_value") is None
    # globs: their longest literal run
    assert match_span("temperature", q("*per*"), "name") == (3, 6)
    assert match_span("temperature", q("t?mp*ure"), "name") == (8, 11)  # "ure" is longest
    assert match_span("c00012", q("c00*"), "name") == (0, 3)
    assert match_span("anything", q("*"), "name") is None


def test_path_scope_spans() -> None:
    query = q("grp/tem")
    assert match_span("temp", query, "path", "/x/grp") == (0, 3)
    assert match_span("temp", query, "path", "/x/agrp") == (0, 3)  # "agrp/tem" contains it
    assert match_span("temp", query, "path", "/x/other") is None  # matched elsewhere
    assert match_span("atemp", query, "path", "/x/grp") is None  # not at the name's start
    assert match_span("b", q("/a/"), "path", "/a") is None  # ends at the separator
    assert match_span("bx", q("a/b"), "path", "/a/b") is None  # "a/b" is in the parent
    assert match_span("bx", q("a/b"), "path", "/x/a") == (0, 1)
    assert match_span("top", q("/top"), "path", "/") == (0, 3)
    assert match_span("temp", q("*/te*"), "path", "/g") == (0, 2)
    assert match_span("Straße", q("x/stra"), "path", "/x") == (0, 4)


def test_literal_runs() -> None:
    assert literal_runs("abc") == ["abc"]
    assert literal_runs("*abc*") == ["abc"]
    assert literal_runs("a?bc*def") == ["a", "bc", "def"]
    assert literal_runs("x[abc]yz") == ["x", "yz"]
    assert literal_runs("x[!a]y") == ["x", "y"]
    assert literal_runs("x[]a]y") == ["x", "y"]
    assert literal_runs("x[ab") == ["x[ab"]  # an unclosed class is literal
    assert literal_runs("***") == []


def test_set_query_refreshes_the_spans(mrig: ModelRig) -> None:
    mrig.model.append([SearchHit("/temperature", DS, "name")])
    changed: list[list[int]] = []
    mrig.model.dataChanged.connect(lambda _a, _b, roles: changed.append(list(roles)))
    mrig.model.set_query(q("temp"))
    assert mrig.role(0, MATCH_ROLE) == (0, 4)
    mrig.model.set_query(q("rat"))
    assert mrig.role(0, MATCH_ROLE) == (5, 8)
    mrig.model.set_query(q("rat"))  # the same: nothing
    assert changed == [[MATCH_ROLE], [MATCH_ROLE]]
    mrig.model.set_query(None)
    assert mrig.role(0, MATCH_ROLE) is None
    assert mrig.model.query() is None


def test_paint_info_cache_is_bounded(mrig: ModelRig) -> None:
    mrig.model.append([SearchHit(f"/d{i}", DS, "name") for i in range(2_000)])
    for row in range(2_000):
        info = mrig.model.paint_info(row)
        assert info is not None
        assert info.name == f"d{row}"
    assert len(mrig.model._paint) <= 512
    assert mrig.model.paint_info(2_000) is None
    assert mrig.model.paint_info(-1) is None
