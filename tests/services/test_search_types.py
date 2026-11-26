"""``services.search_types`` (Milestone 5b contract 4.2.1, 3.3 #4, 8.1.2): query parsing and
matching (substring, glob, path scope, ``casefold``), the 256-character cap, ``hit_bytes``,
``clip_detail`` and the plain, picklable records (rule 74)."""

from __future__ import annotations

import dataclasses
import pickle
import sys

import pytest

from tinyh5.core import linkwalk
from tinyh5.core.errors import FileChangedError
from tinyh5.core.nodeinfo import ENTRY_DATASET, ENTRY_GROUP, ENTRY_SOFT
from tinyh5.core.util import MiB
from tinyh5.services import search_types as st
from tinyh5.services.errorinfo import error_info
from tinyh5.services.io_service import check_plain
from tinyh5.services.search_types import (
    SearchDone,
    SearchFailed,
    SearchHit,
    SearchPart,
    SearchQuery,
    SearchSpec,
    clip_detail,
    hit_bytes,
)


# ---------------------------------------------------------------------------------------------
# constants
# ---------------------------------------------------------------------------------------------
def test_constants_follow_the_contract_and_the_walk() -> None:
    assert st.SEARCH_MAX_RESULTS == 10_000
    assert st.SEARCH_RESULT_MAX_BYTES == 8_388_608 == 8 * MiB
    assert st.SEARCH_PROGRESS_MS == 100
    assert st.SEARCH_UI_APPEND_MS == 100
    assert st.SEARCH_STEP_MS == 50.0
    assert st.SEARCH_QUERY_MAX_CHARS == 256
    assert st.SEARCH_DETAIL_CHARS == 80
    # one copy of each walk bound: the walk's own constants
    assert st.SEARCH_CHECK_UNITS == linkwalk.WALK_CHECK_UNITS == 256
    assert st.SEARCH_PENDING_GROUPS == linkwalk.PENDING_GROUPS == 4_096
    assert st.SEARCH_SKIP_GROW_MS == linkwalk.SKIP_GROW_MS == 10.0
    assert st.SEARCH_STACK_MAX_BYTES == linkwalk.STACK_MAX_BYTES == 16 * MiB
    assert st.SEARCH_MAX_DEPTH == linkwalk.MAX_DEPTH == 4_096
    assert st.SEARCH_VISITED_MAX == linkwalk.VISITED_MAX == 100_000
    assert st.SEARCH_ERROR_SAMPLES == linkwalk.ERROR_SAMPLES == 100
    assert st.SEARCH_SAMPLE_PATH_CHARS == linkwalk.SAMPLE_PATH_CHARS == 1_024
    assert st.SEARCH_ATTRS_PER_OBJECT == linkwalk.ATTRS_PER_OBJECT == 1_000
    assert st.SEARCH_ATTR_VALUE_MAX == linkwalk.ATTR_VALUE_MAX == 4_096
    for name in st.__all__:
        assert hasattr(st, name), name


# ---------------------------------------------------------------------------------------------
# parse
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("text", "mode", "scope"),
    [
        ("temp", "substring", "name"),
        ("  temp  ", "substring", "name"),
        ("temp*", "glob", "name"),
        ("t?mp", "glob", "name"),
        ("[ab]x", "glob", "name"),
        ("a[", "glob", "name"),
        ("/data/temp", "substring", "path"),
        ("data/", "substring", "path"),
        ("/data/*/x", "glob", "path"),
        ("a.b(c)+", "substring", "name"),
        ("ß", "substring", "name"),
    ],
)
def test_parse_modes_and_scopes(text: str, mode: str, scope: str) -> None:
    query = SearchQuery.parse(text)
    assert query.text == text.strip()
    assert query.folded == text.strip().casefold()
    assert query.mode == mode
    assert query.scope == scope
    assert query.attr_names is False
    assert query.attr_values is False


def test_parse_keeps_the_attribute_options() -> None:
    query = SearchQuery.parse("x", attr_names=True, attr_values=True)
    assert (query.attr_names, query.attr_values) == (True, True)
    assert SearchQuery.parse("x", attr_values=True).attr_names is False


@pytest.mark.parametrize("text", ["", " ", "\t\n  "])
def test_an_empty_query_is_refused(text: str) -> None:
    with pytest.raises(ValueError, match="something to look for"):
        SearchQuery.parse(text)


def test_the_256_character_cap() -> None:
    assert SearchQuery.parse("q" * 256).text == "q" * 256
    assert SearchQuery.parse("  " + "q" * 256 + "  ").text == "q" * 256  # counted after strip
    with pytest.raises(ValueError, match="at most 256") as info:
        SearchQuery.parse("q" * 257)
    assert str(info.value) == "A search can be at most 256 characters long."


@pytest.mark.parametrize(
    ("query", "folded"),
    [("Straße", "strasse"), ("İ", "i̇"), ("Σ", "σ"), ("ς", "σ"), ("ÅNGSTRÖM", "ångström")],
)
def test_parse_casefolds(query: str, folded: str) -> None:
    assert SearchQuery.parse(query).folded == folded


# ---------------------------------------------------------------------------------------------
# matching
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("query", "name", "path", "expected"),
    [
        # substring, name scope: the path is ignored
        ("temp", "temperature", "/x/temperature", "name"),
        ("temp", "AirTemp", "/AirTemp", "name"),
        ("temp", "pressure", "/temp/pressure", None),
        ("TEMP", "temperature", "/temperature", "name"),
        ("a.b", "a.b.c", "/a.b.c", "name"),
        ("a.b", "axb", "/axb", None),  # never a regular expression
        ("(x)+", "f(x)+1", "/f(x)+1", "name"),
        # casefold: ß, İ (dotted capital I), final sigma
        ("ß", "STRASSE", "/STRASSE", "name"),
        ("ss", "Straße", "/Straße", "name"),
        ("straße", "STRASSE_1", "/STRASSE_1", "name"),
        ("i", "İstanbul", "/İstanbul", "name"),
        ("İ", "i̇stanbul", "/i̇stanbul", "name"),
        ("İ", "istanbul", "/istanbul", None),
        ("Σ", "οδος", "/οδος", "name"),
        ("ΟΔΟΣ", "οδος", "/οδος", "name"),
        # globs match the whole name
        ("temp*", "temperature", "/temperature", "name"),
        ("temp*", "airtemp", "/airtemp", None),
        ("*temp", "airtemp", "/airtemp", "name"),
        ("t?mp", "TAMP", "/TAMP", "name"),
        ("t?mp", "tamp2", "/tamp2", None),
        ("[ab]x", "BX", "/BX", "name"),
        ("[ab]x", "cx", "/cx", None),
        ("a[", "a[", "/a[", "name"),  # an unbalanced bracket is literal
        ("a[", "ab", "/ab", None),
        ("*", "anything", "/anything", "name"),
        ("c00*", "c0000123", "/wide/c0000123", "name"),
        # path scope: the whole path, substring
        ("/data/temp", "temperature", "/data/temperature", "path"),
        ("/data/temp", "temperature", "/other/temperature", None),
        ("a/b", "b", "/a/b", "path"),
        ("a/b", "bc", "/xa/bc", "path"),
        ("a/b", "c", "/a/b/c", "path"),
        ("/", "x", "/x", "path"),
        ("DATA/Temp", "temperature", "/data/temperature", "path"),
        # path scope: a glob with an implied star at both ends
        ("data/*/x", "x", "/root/data/g/x", "path"),
        ("data/*/x", "xy", "/data/g/xy", "path"),
        ("data/*/x", "y", "/data/g/y", None),
        ("/a?/b", "b", "/a1/b", "path"),
        ("/a?/b", "b", "/a12/b", None),
    ],
)
def test_matches_name_matrix(query: str, name: str, path: str, expected: str | None) -> None:
    assert SearchQuery.parse(query).matches_name(name, path) == expected


@pytest.mark.parametrize(
    ("query", "text", "expected"),
    [
        ("units", "units", True),
        ("UNIT", "units", True),
        ("units", "unit", False),
        ("kel*", "kelvin", True),
        ("kel*", "degK", False),
        ("ß", "MASSE", True),
        ("a/b", "x a/b y", True),  # path scope: the implied stars apply to text too
        ("a/*", "xa/b", True),
    ],
)
def test_matches_text(query: str, text: str, expected: bool) -> None:
    assert SearchQuery.parse(query).matches_text(text) is expected


def test_the_glob_is_compiled_once_per_query() -> None:
    a = SearchQuery.parse("t*p")
    b = SearchQuery.parse("T*P")
    assert a.pattern() is b.pattern()  # same folded text and scope
    assert SearchQuery.parse("x/t*p").pattern() is not a.pattern()


def test_a_query_is_frozen_and_slotted() -> None:
    query = SearchQuery.parse("x")
    with pytest.raises(dataclasses.FrozenInstanceError):
        query.text = "y"  # type: ignore[misc]
    assert not hasattr(query, "__dict__")


# ---------------------------------------------------------------------------------------------
# hits
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "hit",
    [
        SearchHit("/a", ENTRY_DATASET, "name"),
        SearchHit("/" + "x" * 1_000, ENTRY_GROUP, "path"),
        SearchHit("/grüße/名前", ENTRY_SOFT, "attr_name", "units"),
        SearchHit("/d", ENTRY_DATASET, "attr_value", "units=kelvin"),
    ],
)
def test_hit_bytes(hit: SearchHit) -> None:
    assert hit_bytes(hit) == sys.getsizeof(hit.path) + sys.getsizeof(hit.detail) + 56
    assert hit_bytes(hit) > len(hit.path) + len(hit.detail)


def test_clip_detail() -> None:
    assert clip_detail("") == ""
    assert clip_detail("u" * 80) == "u" * 80
    clipped = clip_detail("u" * 81)
    assert len(clipped) == 80
    assert clipped == "u" * 79 + "…"
    assert clip_detail("名" * 200) == "名" * 79 + "…"


# ---------------------------------------------------------------------------------------------
# records: plain and picklable (rule 74)
# ---------------------------------------------------------------------------------------------
def _failed() -> SearchFailed:
    try:
        raise FileChangedError("/tmp/a.h5", where="/g", detail="changed")
    except FileChangedError as exc:
        return SearchFailed(7, error_info(exc))


def _records() -> list[object]:
    hits = (
        SearchHit("/a/temperature", ENTRY_DATASET, "name"),
        SearchHit("/a/b", ENTRY_GROUP, "name", "cycle"),
        SearchHit("/sur\udcff", ENTRY_SOFT, "path"),  # an undecodable name survives
    )
    return [
        SearchSpec(1, "temp", attr_names=True, attr_values=False),
        SearchSpec(2, "x", False, True, max_results=10, max_bytes=65_536),
        *hits,
        SearchPart(1, hits, links=10, groups=2, objects=5, errors=0, current="/a"),
        SearchPart(1, (), links=0, groups=1, objects=0, errors=0, current=""),
        SearchDone(
            1,
            hits,
            links=10,
            groups=2,
            objects=5,
            errors=1,
            error_samples=(("/bad", "bad object header"),),
            stopped="results",
            elapsed_ms=12.5,
        ),
        SearchDone(1, (), 0, 1, 0, 0, (), None, 0.0),
        _failed(),
    ]


@pytest.mark.parametrize("record", _records(), ids=lambda r: type(r).__name__)
def test_records_are_plain_and_pickle(record: object) -> None:
    check_plain(record, max_items=None)
    again = pickle.loads(pickle.dumps(record))  # noqa: S301 (TinyH5's own record, a test)
    assert again == record
    assert type(again) is type(record)
    assert not hasattr(record, "__dict__")
    assert dataclasses.is_dataclass(record)
    first = dataclasses.fields(record)[0].name
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(record, first, getattr(record, first))


def test_records_hold_only_plain_values() -> None:
    plain = (str, int, float, bool, type(None), tuple)
    stack: list[object] = [r for r in _records() if not isinstance(r, SearchFailed)]
    while stack:
        value = stack.pop()
        if dataclasses.is_dataclass(value) and not isinstance(value, type):
            stack.extend(getattr(value, f.name) for f in dataclasses.fields(value))
        elif isinstance(value, tuple):
            stack.extend(value)
        else:
            assert isinstance(value, plain), type(value)


def test_spec_defaults() -> None:
    spec = SearchSpec(3, "q", attr_names=False, attr_values=False)
    assert spec.max_results == st.SEARCH_MAX_RESULTS
    assert spec.max_bytes == st.SEARCH_RESULT_MAX_BYTES
