"""``services.describe``: Overview rows and summary cards for every kind of object in zoo.h5
(through core ``inspect_node``, no Qt), the warning rows (unavailable filter, missing VDS
sources, chunk larger than the budget) and ``format_value``'s bounds and escapes."""

from __future__ import annotations

import math
import sys
from collections import deque
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tests.conftest import FixtureStore
from tinyh5.core.budget import MemoryBudget
from tinyh5.core.dtypes import describe_dtype
from tinyh5.core.filehandle import LocalH5File
from tinyh5.core.filters import FilterInfo
from tinyh5.core.nodeinfo import (
    ExternalFile,
    FillInfo,
    Layout,
    LinkTarget,
    NodeInfo,
    NodeKind,
    VirtualSource,
    child_links,
    inspect_node,
)
from tinyh5.core.util import GiB, MiB
from tinyh5.services.describe import (
    ACTION_EXPAND,
    ACTION_GOTO_TARGET,
    ACTION_OPEN_TARGET_FILE,
    CARD_DIMENSIONS,
    CARD_EXTERNAL_FILES,
    CARD_GROUP,
    CARD_LINK,
    CARD_STORAGE,
    CARD_TYPE,
    CARD_VIRTUAL_SOURCES,
    FIELDS_MAX_LINES,
    LONG_FORM_MIN_CHARS,
    Card,
    OverviewRow,
    chunk_warning,
    display_text,
    format_value,
    group_count_text,
    kind_word,
    link_target_path,
    overview_rows,
    summary_cards,
)
from tinyh5.services.types import GroupStats, Kind

BUDGET = 512 * MiB

#: The documented order of the Overview rows (4.14); every object's rows follow it.
ROW_ORDER = [
    "Path",
    "Kind",
    "Link to",
    "Broken link",
    "Link",
    "Shape",
    "Max shape",
    "Type",
    "Fields",
    "Elements",
    "Logical size",
    "Storage size",
    "Compression ratio",
    "Layout",
    "Chunk shape",
    "Chunk size",
    "Filter",
    "Fill value",
    "Dimension scale",
    "Dimension labels",
    "Virtual sources",
    "External files",
    "Attributes",
    "Children",
    "Index",
    "Memory",
]


def _order_key(label: str) -> int:
    if label.startswith("Dimension ") and label.endswith(" scale"):
        label = "Dimension scale"
    return ROW_ORDER.index(label)


def _walk(handle: LocalH5File) -> Iterator[NodeInfo]:
    """Every object of the file once (hard-link cycles followed once), and every link."""
    seen: set[int] = set()
    queue = deque(["/"])
    while queue:
        path = queue.popleft()
        info = inspect_node(handle, path, count_children=True)
        yield info
        if info.kind is not NodeKind.GROUP:
            continue
        start = 0
        while True:
            links = child_links(handle, path, start, 1000)
            for link in links:
                child = f"{path.rstrip('/')}/{link.name}"
                if link.link_type != "hard":
                    yield inspect_node(handle, child)
                elif link.address is not None and link.address not in seen:
                    seen.add(link.address)
                    queue.append(child)
            if len(links) < 1000:
                break
            start += len(links)


@pytest.fixture(scope="module")
def zoo_infos(fixtures: FixtureStore) -> list[NodeInfo]:
    path = fixtures.path("zoo", "zoo.h5")
    with LocalH5File(path, MemoryBudget(BUDGET)) as handle:
        return list(_walk(handle))


@pytest.fixture(scope="module")
def zoo_by_path(zoo_infos: list[NodeInfo]) -> dict[str, NodeInfo]:
    return {info.path: info for info in zoo_infos}


@pytest.fixture(scope="module")
def zoo_handle(fixtures: FixtureStore) -> Iterator[LocalH5File]:
    with LocalH5File(fixtures.path("zoo", "zoo.h5"), MemoryBudget(BUDGET)) as handle:
        yield handle


def _labels(rows: list[OverviewRow]) -> list[str]:
    return [row.label for row in rows]


def _row(rows: list[OverviewRow], label: str) -> OverviewRow:
    found = [row for row in rows if row.label == label]
    assert len(found) == 1, (label, _labels(rows))
    return found[0]


def _texts(rows: list[OverviewRow]) -> Iterator[str]:
    for row in rows:
        yield row.label
        yield row.value
        for extra in (row.hint, row.full, row.link):
            if extra is not None:
                yield extra


def _card_texts(card: Card) -> Iterator[str]:
    yield card.title
    yield from _texts(list(card.rows))
    if card.text is not None:
        yield card.text
    for banner in card.banners:
        yield banner.message
    for _, label in card.actions:
        yield label
    for table in card.tables:
        yield from table.columns
        for row in table.rows:
            yield from row
        for extra in (table.note, table.empty_text):
            if extra is not None:
                yield extra


# ---------------------------------------------------------------------------- every zoo object
def test_zoo_walk_covers_every_kind(zoo_infos: list[NodeInfo]) -> None:
    kinds = {info.kind for info in zoo_infos}
    assert kinds == set(NodeKind) - {NodeKind.UNKNOWN_LINK}
    assert len(zoo_infos) > 5000


def test_overview_rows_for_every_zoo_object(zoo_infos: list[NodeInfo]) -> None:
    for info in zoo_infos:
        rows = overview_rows(info, budget_total=BUDGET)
        labels = _labels(rows)
        assert labels[:2] == ["Path", "Kind"], (info.path, labels)
        keys = [_order_key(label) for label in labels]
        assert keys == sorted(keys), (info.path, labels)
        for row in rows:
            assert row.value, (info.path, row)
            if row.label != "Fields":
                assert "\n" not in row.value, (info.path, row)
            assert row.severity in ("normal", "warning", "error")
        for text in _texts(rows):
            assert "Settings" not in text, (info.path, text)
            assert not any(0xD800 <= ord(ch) <= 0xDFFF for ch in text), (info.path, text)
        if info.is_dataset:
            assert {"Shape", "Type", "Elements", "Logical size", "Storage size"} <= set(labels)
        if info.object_kind is NodeKind.GROUP:
            assert "Index" in labels
            assert "Children" in labels or info.child_count is None
        if info.kind is NodeKind.BROKEN_LINK:
            assert _row(rows, "Broken link").severity == "error"
            assert "Shape" not in labels


def test_summary_cards_for_every_zoo_object(zoo_infos: list[NodeInfo]) -> None:
    for info in zoo_infos:
        cards = summary_cards(info, None, budget_total=BUDGET)
        keys = [card.key for card in cards]
        if info.link is not None or info.kind is NodeKind.BROKEN_LINK:
            assert keys[0] == CARD_LINK, info.path
        if info.kind is NodeKind.BROKEN_LINK:
            assert keys == [CARD_LINK]
        elif info.is_dataset:
            expected = [CARD_DIMENSIONS, CARD_TYPE, CARD_STORAGE]
            if info.is_virtual:
                expected.append(CARD_VIRTUAL_SOURCES)
            if info.external_files:
                expected.append(CARD_EXTERNAL_FILES)
            assert keys[-len(expected) :] == expected, info.path
        elif info.is_group:
            assert keys[-1] == CARD_GROUP
        elif info.object_kind is NodeKind.DATATYPE:
            assert keys[-1] == CARD_TYPE
        for card in cards:
            for text in _card_texts(card):
                assert "Settings" not in text, (info.path, text)
            for table in card.tables:
                for row in table.rows:
                    assert len(row) == len(table.columns)
                if table.links:
                    assert len(table.links) == len(table.rows)
                if table.severities:
                    assert len(table.severities) == len(table.rows)


# ---------------------------------------------------------------------------- per kind
def test_dataset_rows(zoo_by_path: dict[str, NodeInfo]) -> None:
    rows = overview_rows(zoo_by_path["/layouts/chunked_all_builtin"], budget_total=BUDGET)
    assert _row(rows, "Path").value == "/layouts/chunked_all_builtin"
    assert _row(rows, "Path").mono
    assert _row(rows, "Kind").value == "dataset"
    assert _row(rows, "Shape").value == "200 × 300"
    assert _row(rows, "Type").value == "int32"
    assert _row(rows, "Elements").value == "60,000"
    assert _row(rows, "Logical size").value == "234 KB"
    assert _row(rows, "Layout").value == "chunked"
    assert _row(rows, "Compression ratio").value.endswith("×")
    filters = [row for row in rows if row.label == "Filter"]
    assert [row.value.split(" (")[0] for row in filters] == [
        "scaleoffset",
        "shuffle",
        "deflate",
        "fletcher32",
    ]
    assert all(row.severity == "normal" for row in filters)
    assert "Memory" not in _labels(rows)


def test_shape_words(zoo_by_path: dict[str, NodeInfo]) -> None:
    def shape(path: str) -> str:
        return _row(overview_rows(zoo_by_path[path], budget_total=BUDGET), "Shape").value

    assert shape("/shapes/scalar_f8") == "scalar"
    assert shape("/shapes/null_f4") == "empty (null dataspace)"
    assert shape("/shapes/zero_2d") == "0 × 5"
    assert shape("/shapes/zero_cols") == "5 × 0"
    assert shape("/shapes/zero_3d") == "2 × 0 × 3"
    assert shape("/shapes/zero_compound") == "0"
    assert shape("/shapes/compound_2d") == "1,000 × 4"
    assert shape("/shapes/six_d") == "2 × 3 × 4 × 2 × 3 × 4"
    resizable = overview_rows(zoo_by_path["/layouts/resizable"], budget_total=BUDGET)
    assert "unlimited" in _row(resizable, "Max shape").value


def test_group_rows_and_card(zoo_by_path: dict[str, NodeInfo]) -> None:
    info = zoo_by_path["/groups/dense_5000"]
    rows = overview_rows(info, budget_total=BUDGET)
    assert _row(rows, "Kind").value == "group"
    assert _row(rows, "Children").value == "5,000"
    assert _row(rows, "Index").value == "creation order"
    (card,) = summary_cards(info, None)
    assert card.key == CARD_GROUP
    assert {r.label: r.value for r in card.rows}["Links"] == "5,000 links"
    assert card.actions == ((ACTION_EXPAND, "Expand in Tree"),)


def test_expand_in_tree_only_where_the_tree_can_expand(
    zoo_by_path: dict[str, NodeInfo], zoo_handle: LocalH5File
) -> None:
    """ "Expand in Tree" is offered only for a group row the tree can expand and has not:
    never for a link to a group (links are not expandable in the tree, contract 7.6: its Link
    card goes there), a row the tree does not expand (a hard-link cycle), or an expanded row."""
    group = zoo_by_path["/groups/dense_5000"]
    collapsed = GroupStats(0, 0, 5_000, False, 0, 0, 0, 0)
    expand = ((ACTION_EXPAND, "Expand in Tree"),)
    assert summary_cards(group, collapsed)[0].actions == expand
    assert summary_cards(group, None)[0].actions == expand  # the tree knows nothing yet
    expanded = replace(collapsed, loaded=1_000, expanded=True)
    assert summary_cards(group, expanded)[0].actions == ()
    cycle = replace(collapsed, expandable=False)
    assert summary_cards(group, cycle)[0].actions == ()
    soft = inspect_node(zoo_handle, "/links/soft_to_group", resolve_links=True)
    assert soft.is_group
    link_card, group_card = summary_cards(soft, collapsed)
    assert (link_card.key, group_card.key) == (CARD_LINK, CARD_GROUP)
    assert link_card.actions == ((ACTION_GOTO_TARGET, "Go to Target"),)
    assert group_card.actions == ()
    external = inspect_node(zoo_handle, "/links/external_self", resolve_links=True)
    assert external.is_group
    link_card, group_card = summary_cards(external, None)
    assert link_card.actions == ((ACTION_OPEN_TARGET_FILE, "Open Target File"),)
    assert group_card.actions == ()


def test_soft_link_rows_and_cards(zoo_by_path: dict[str, NodeInfo]) -> None:
    info = zoo_by_path["/links/soft_relative"]
    rows = overview_rows(info, budget_total=BUDGET)
    assert _row(rows, "Kind").value == "soft link → dataset"
    link = _row(rows, "Link to")
    assert (link.value, link.link) == ("hard", "/links/hard")
    cards = summary_cards(info, None)
    assert [c.key for c in cards] == [CARD_LINK, CARD_DIMENSIONS, CARD_TYPE, CARD_STORAGE]
    assert cards[0].actions == ((ACTION_GOTO_TARGET, "Go to Target"),)
    resolution = next(r for r in cards[0].rows if r.label == "Resolution")
    assert resolution.value == "Resolves to a dataset"


def test_external_link_cards(zoo_by_path: dict[str, NodeInfo]) -> None:
    info = zoo_by_path["/links/external"]
    cards = summary_cards(info, None)
    assert cards[0].key == CARD_LINK
    assert cards[0].actions == ((ACTION_OPEN_TARGET_FILE, "Open Target File"),)
    target = next(r for r in cards[0].rows if r.label == "Target")
    assert (target.value, target.link) == ("zoo_external.h5:/data", None)


def test_broken_link_rows(zoo_by_path: dict[str, NodeInfo]) -> None:
    for path in ("/links/soft_broken", "/links/external_missing", "/links/soft_loop_a"):
        info = zoo_by_path[path]
        rows = overview_rows(info, budget_total=BUDGET)
        assert _row(rows, "Kind").value == "broken link"
        broken = _row(rows, "Broken link")
        assert broken.severity == "error"
        assert broken.value
        (card,) = summary_cards(info, None)
        resolution = next(r for r in card.rows if r.label == "Resolution")
        assert resolution.severity == "error"
        assert card.actions == ()


def test_named_datatype(zoo_by_path: dict[str, NodeInfo]) -> None:
    info = zoo_by_path["/types/compound_t"]
    rows = overview_rows(info, budget_total=BUDGET)
    assert _row(rows, "Kind").value == "named datatype"
    assert "Fields" in _labels(rows)
    assert "Shape" not in _labels(rows)
    (card,) = summary_cards(info, None)
    assert card.key == CARD_TYPE
    assert card.text == info.dtype_info.long if info.dtype_info else False


def test_dimension_scales_are_links(zoo_by_path: dict[str, NodeInfo]) -> None:
    info = zoo_by_path["/netcdf/temperature"]
    rows = overview_rows(info, budget_total=BUDGET)
    scales = [row for row in rows if row.label.startswith("Dimension ")]
    assert [(r.label, r.value, r.link) for r in scales] == [
        ("Dimension 0 scale", "time", "/netcdf/time"),
        ("Dimension 1 scale", "lat", "/netcdf/lat"),
        ("Dimension 2 scale", "lon", "/netcdf/lon"),
    ]
    dims = summary_cards(info, None)[0]
    assert dims.key == CARD_DIMENSIONS
    (table,) = dims.tables
    assert [row[-1] for row in table.rows] == ["time", "lat", "lon"]
    assert [links[-1] for links in table.links] == ["/netcdf/time", "/netcdf/lat", "/netcdf/lon"]
    scale = overview_rows(zoo_by_path["/netcdf/time"], budget_total=BUDGET)
    assert _row(scale, "Kind").value == "dataset (dimension scale)"


def test_compound_fields_are_clipped_at_200_lines(zoo_by_path: dict[str, NodeInfo]) -> None:
    info = zoo_by_path["/dtypes/compound_wide"]
    assert info.dtype_info is not None
    fields = _row(overview_rows(info, budget_total=BUDGET), "Fields")
    lines = fields.value.splitlines()
    total = len(info.dtype_info.long.splitlines())
    assert len(lines) == FIELDS_MAX_LINES + 1
    assert lines[-1] == f"… {total - FIELDS_MAX_LINES:,} more fields"
    assert fields.full == info.dtype_info.long
    assert fields.mono
    small = _row(
        overview_rows(zoo_by_path["/dtypes/compound_nested"], budget_total=BUDGET), "Fields"
    )
    assert small.full is None
    assert "  pos: compound (3 fields) @4" in small.value.splitlines()


def test_fill_value_row(zoo_by_path: dict[str, NodeInfo]) -> None:
    rows = overview_rows(zoo_by_path["/vds/missing"], budget_total=BUDGET)
    assert _row(rows, "Fill value").value == "-9999.0"
    rows = overview_rows(zoo_by_path["/dtypes/enum_i1"], budget_total=BUDGET)
    assert _row(rows, "Fill value").value == "RED (default)"
    rows = overview_rows(zoo_by_path["/dtypes/compound_simple"], budget_total=BUDGET)
    assert _row(rows, "Fill value").value.startswith("(id=0, x=0.0, y=0.0, ok=False, label=")


# ---------------------------------------------------------------------------- warnings
def test_unavailable_filter_is_a_warning_with_hint(fixtures: FixtureStore) -> None:
    path = fixtures.path("bad", "bad_filter.h5")
    with LocalH5File(path, MemoryBudget(BUDGET)) as handle:
        info = inspect_node(handle, "/gz")
    rows = overview_rows(info, budget_total=BUDGET)
    bad = [row for row in rows if row.label == "Filter" and row.severity == "warning"]
    assert len(bad) == 1
    assert "not available" in bad[0].value
    assert bad[0].hint
    assert "Settings" not in bad[0].hint


def test_vds_missing_source_warning(zoo_by_path: dict[str, NodeInfo]) -> None:
    info = zoo_by_path["/vds/missing"]
    row = _row(overview_rows(info, budget_total=BUDGET), "Virtual sources")
    assert row.severity == "warning"
    assert row.value == "4 mappings · 1 missing"
    assert row.hint == (
        "1 source file of this virtual dataset is missing or cannot be read; its part shows "
        "the fill value."
    )
    card = summary_cards(info, None)[-1]
    assert card.key == CARD_VIRTUAL_SOURCES
    assert [b.message for b in card.banners] == [
        "1 of 4 source files is missing: its part reads as the fill value"
    ]
    (table,) = card.tables
    assert [row[2] for row in table.rows].count("Missing") == 1
    assert table.severities.count("warning") == 1
    good = _row(overview_rows(zoo_by_path["/vds/good"], budget_total=BUDGET), "Virtual sources")
    assert (good.severity, good.hint) == ("normal", None)


def test_external_raw_files(zoo_by_path: dict[str, NodeInfo]) -> None:
    info = zoo_by_path["/layouts/external_raw"]
    row = _row(overview_rows(info, budget_total=BUDGET), "External files")
    count = len(info.external_files)
    assert (row.value, row.severity) == (f"{count} file{'s' if count > 1 else ''}", "normal")
    card = summary_cards(info, None)[-1]
    assert card.key == CARD_EXTERNAL_FILES
    assert [row[-1] for row in card.tables[0].rows] == ["OK"] * count
    gone = replace(info, external_files=(ExternalFile("lost.raw", 0, 480, exists=False),))
    row = _row(overview_rows(gone, budget_total=BUDGET), "External files")
    assert row.severity == "warning"
    assert row.hint == "External raw data file missing: lost.raw."
    card = summary_cards(gone, None)[-1]
    assert [(b.severity, b.message) for b in card.banners] == [
        ("error", "External raw data file missing: lost.raw.")
    ]


def test_chunk_warning_when_a_chunk_exceeds_the_budget(zoo_by_path: dict[str, NodeInfo]) -> None:
    info = zoo_by_path["/images/large"]  # uint8, 512×512 chunks, deflate
    assert info.chunk_bytes == 512 * 512
    # Filtered: decoding needs the chunk twice.
    assert chunk_warning(info, 2 * 512 * 512) is None
    message = chunk_warning(info, 2 * 512 * 512 - 1)
    assert message == (
        "Chunk too large for memory budget (256 KB chunk, 512 KB budget). Reading values will "
        "need a temporary budget raise."
    )
    plain = replace(info, filters=())
    assert chunk_warning(plain, 512 * 512) is None
    assert chunk_warning(plain, 512 * 512 - 1) is not None
    rows = overview_rows(info, budget_total=100 * 1024)
    memory = _row(rows, "Memory")
    assert memory.severity == "error"
    assert memory.value.startswith("Chunk too large for memory budget")
    storage = [c for c in summary_cards(info, None, budget_total=100 * 1024) if c.key == "storage"]
    assert [b.severity for b in storage[0].banners] == ["error"]
    assert summary_cards(info, None)[2].banners == ()
    contiguous = zoo_by_path["/layouts/contiguous"]
    assert chunk_warning(contiguous, 1) is None


def test_storage_pending_shows_computing(zoo_by_path: dict[str, NodeInfo]) -> None:
    info = replace(
        zoo_by_path["/images/large"], storage_pending=True, storage_bytes=0, chunk_grid=16
    )
    rows = overview_rows(info, budget_total=BUDGET)
    assert _row(rows, "Storage size").value == "Computing…"
    assert "Compression ratio" not in _labels(rows)
    storage = summary_cards(info, None)[2]
    assert {r.label: r.value for r in storage.rows}["Stored size"] == "Computing…"
    assert storage.bar is None


def test_storage_card(zoo_by_path: dict[str, NodeInfo]) -> None:
    info = zoo_by_path["/images/large"]
    storage = summary_cards(info, None)[2]
    values = {r.label: r.value for r in storage.rows}
    assert values["Logical size"] == "4.0 MB (4,194,304 bytes)"
    assert values["Chunk shape"] == "512 × 512"
    assert values["Chunks per dimension"] == "4 × 4"
    assert values["Chunks"] == "16"
    assert storage.bar is not None
    assert 0 < storage.bar <= 1
    vds = summary_cards(zoo_by_path["/vds/good"], None)[2]
    assert vds.bar is None


# ---------------------------------------------------------------------------- group counts
@pytest.mark.parametrize(
    ("child_count", "stats", "expected"),
    [
        (2_000_004, None, "2,000,004 links"),
        (1, None, "1 link"),
        (0, None, "Empty group"),
        (None, None, "Counting links..."),
        (None, GroupStats(1000, 0, None, False, 3, 997, 0, 0), "1,000+ links (counting...)"),
        (None, GroupStats(1000, 0, 2_000_004, False, 3, 997, 0, 0), "2,000,004 links"),
        (None, GroupStats(12, 0, None, True, 1, 11, 0, 0), "12 links"),
        (None, GroupStats(0, 0, None, True, 0, 0, 0, 0), "Empty group"),
        (None, GroupStats(0, 0, None, False, 0, 0, 0, 0), "Counting links..."),
        (
            None,
            GroupStats(1000, 1_500_000, None, False, 0, 1000, 0, 0),
            "1,501,000+ links (counting...)",
        ),
    ],
)  # fmt: skip
def test_group_count_text(
    zoo_by_path: dict[str, NodeInfo],
    child_count: int | None,
    stats: GroupStats | None,
    expected: str,
) -> None:
    info = replace(zoo_by_path["/groups"], child_count=child_count)
    assert group_count_text(info, stats) == expected


def test_group_card_with_stats(zoo_by_path: dict[str, NodeInfo]) -> None:
    info = replace(zoo_by_path["/groups"], child_count=None)
    stats = GroupStats(1000, 1_500_000, None, False, 2, 990, 5, 3)
    (card,) = summary_cards(info, stats)
    values = {r.label: r.value for r in card.rows}
    assert values["Loaded"] == "1,000 loaded (links 1,500,001-1,501,000)"
    assert values["Among loaded"] == "2 groups, 990 datasets, 5 links, 3 others"
    empty = replace(info, child_count=0)
    (card,) = summary_cards(empty, None)
    assert card.actions == ()


# ---------------------------------------------------------------------------- small helpers
def test_kind_word() -> None:
    assert kind_word(NodeKind.DATATYPE) == "named datatype"
    assert kind_word(NodeKind.UNKNOWN_LINK) == "user-defined link"
    assert [kind_word(k) for k in NodeKind] == [
        "group",
        "dataset",
        "named datatype",
        "soft link",
        "external link",
        "broken link",
        "user-defined link",
    ]
    for kind in Kind:
        assert kind_word(int(kind))
    assert kind_word(Kind.CYCLE) == "hard-link cycle"
    assert kind_word(2) == "dataset"
    assert kind_word(99) == "object"


@pytest.mark.parametrize(
    ("path", "target", "expected"),
    [
        ("/a/link", "/x//y/", "/x/y"),
        ("/a/link", "sibling", "/a/sibling"),
        ("/link", "sibling/child", "/sibling/child"),
        ("/a/b/link", "./c", "/a/b/c"),
    ],
)
def test_link_target_path(path: str, target: str, expected: str) -> None:
    info = NodeInfo(path, path.rsplit("/", 1)[1], NodeKind.SOFT_LINK, LinkTarget("soft", target))
    assert link_target_path(info) == expected


def test_link_target_path_of_other_nodes() -> None:
    external = NodeInfo("/e", "e", NodeKind.EXTERNAL_LINK, LinkTarget("external", "/d", "f.h5"))
    assert link_target_path(external) is None
    assert link_target_path(NodeInfo("/g", "g", NodeKind.GROUP)) is None


def test_unresolved_external_link_shows_only_the_link() -> None:
    link = LinkTarget("external", "/data", "other.h5")
    info = NodeInfo("/e", "e", NodeKind.EXTERNAL_LINK, link=link)
    rows = overview_rows(info, budget_total=BUDGET)
    assert [(r.label, r.value) for r in rows] == [
        ("Path", "/e"),
        ("Kind", "external link"),
        ("Link to", "other.h5:/data"),
    ]
    (card,) = summary_cards(info, None)
    assert {r.label: r.value for r in card.rows}["Resolution"] == "Not resolved yet"
    assert card.actions == ((ACTION_OPEN_TARGET_FILE, "Open Target File"),)


def test_user_defined_link() -> None:
    info = NodeInfo("/u", "u", NodeKind.UNKNOWN_LINK)
    rows = overview_rows(info, budget_total=BUDGET)
    assert _labels(rows) == ["Path", "Kind", "Link"]
    assert _row(rows, "Link").severity == "warning"
    (card,) = summary_cards(info, None)
    assert card.key == CARD_LINK


def test_display_text_escapes_controls_and_undecodable_bytes() -> None:
    name = b"bad\xff\xfe name\n\t".decode("utf-8", "surrogateescape")
    assert display_text(name) == "bad\\xff\\xfe name\\n\\t"
    assert display_text("a\nb\tc", keep_lines=True) == "a\nb\tc"
    assert display_text("données é 数据") == "données é 数据"
    assert display_text("\x00\x7f\u0085") == "\\x00\\x7f\\x85"


def test_undecodable_path_is_escaped_in_rows() -> None:
    path = "/" + b"caf\xe9".decode("utf-8", "surrogateescape")
    info = NodeInfo(path, path[1:], NodeKind.GROUP, index_type="name")
    assert _row(overview_rows(info, budget_total=BUDGET), "Path").value == "/caf\\xe9"


def test_virtual_card_statuses_and_truncation() -> None:
    sources = (
        VirtualSource("a.h5", "/d", exists=True, is_pattern=False),
        VirtualSource("b.h5", "/d", exists=False, is_pattern=False),
        VirtualSource("c.h5", "/d", exists=True, is_pattern=False, problem="not readable"),
        VirtualSource("d.h5", "/d", exists=True, is_pattern=False, problem="not an HDF5 file"),
        VirtualSource("e.h5", "/d", exists=False, is_pattern=False, cwd_path="/tmp/e.h5"),
        VirtualSource("f%b.h5", "/d", exists=None, is_pattern=True),
    )
    info = NodeInfo(
        "/v",
        "v",
        NodeKind.DATASET,
        shape=(10,),
        dtype_info=describe_dtype(np.dtype("<f4")),
        layout=Layout.VIRTUAL,
        virtual_sources=sources,
        virtual_sources_truncated=True,
        virtual_mappings=5000,
        missing_source_count=2,
        foreign_source_count=1,
        cwd_source_count=1,
        unchecked_source_count=1,
    )
    card = summary_cards(info, None)[-1]
    (table,) = card.tables
    assert [row[2] for row in table.rows] == [
        "OK",
        "Missing",
        "Not readable",
        "Not HDF5",
        "Working directory",
        "Pattern (not checked)",
    ]
    assert table.severities == ("normal", "warning", "warning", "warning", "warning", "normal")
    assert table.note == "Showing the first 6 of 5,000 mappings."
    assert [b.severity for b in card.banners] == ["warning", "warning", "warning", "info"]
    row = _row(overview_rows(info, budget_total=BUDGET), "Virtual sources")
    assert row.value == (
        "5,000 mappings · 2 missing · 1 not HDF5 · 1 from the working directory · 1 not checked"
    )
    assert row.severity == "warning"


def test_dimensions_card_for_scalar_and_null() -> None:
    f8 = describe_dtype(np.dtype("<f8"))
    scalar = NodeInfo("/s", "s", NodeKind.DATASET, shape=(), dtype_info=f8)
    (table,) = summary_cards(scalar, None)[0].tables
    assert (table.rows, table.empty_text) == ((), "Scalar: one element.")
    null = NodeInfo("/n", "n", NodeKind.DATASET, shape=None, is_empty=True, dtype_info=f8)
    (table,) = summary_cards(null, None)[0].tables
    assert table.empty_text == "Empty dataspace: no elements."


def test_huge_shapes_do_not_overflow() -> None:
    shape = (2**62, 2**62, 2**62)
    info = NodeInfo(
        "/h",
        "h",
        NodeKind.DATASET,
        shape=shape,
        maxshape=(None, None, None),
        dtype_info=describe_dtype(np.dtype("<f8")),
        layout=Layout.CHUNKED,
        chunks=(1, 1, 1),
        storage_bytes=1,
        filters=(FilterInfo(1, "deflate (gzip)", 0, False, (4,), "level 4", True, None),),
        fill=FillInfo("default", 0.0, "ifset", "incr"),
    )
    rows = overview_rows(info, budget_total=GiB)
    assert _row(rows, "Elements").value == f"{2**186:,}"
    storage = summary_cards(info, None)[2]
    assert storage.bar is not None
    assert math.isfinite(storage.bar)


# ---------------------------------------------------------------------------- format_value
VALUES: list[tuple[Any, Any]] = [
    (None, None),
    (True, None),
    (np.bool_(False), None),
    (12345678901234567890, None),
    (np.int64(-5), None),
    (0.1, None),
    (float("nan"), None),
    (complex(1, -2), None),
    (np.complex64(1 + 2j), None),
    ("plain text", None),
    ("multi\nline\ttext\x00", None),
    ("é" * 5000, None),
    (b"ascii bytes", None),
    (b"\xff\xfe\xfdundecodable", None),
    (b"\xe4\xb8\xad" * 3000, None),
    (np.bytes_(b"np bytes"), None),
    (np.str_("np str"), None),
    (np.datetime64("2026-11-01T12:00"), None),
    (np.timedelta64(5, "s"), None),
    (np.void(b"\x01\x02\x03"), None),
    (np.arange(10**6), None),
    (np.arange(10**6, dtype="<f4"), None),
    (np.linspace(0, 1, 10**6), None),
    (np.arange(24).reshape(2, 3, 4), None),
    (np.zeros((0,)), None),
    (np.zeros((3, 0)), None),
    (np.zeros((10**5, 10**3), dtype="u1")[:, :0], None),
    (np.array(["a", 'b"c', "d\\e"] * 1000, dtype=object), None),
    (np.array([b"x\xff", b"y"], dtype="S2"), None),
    (np.zeros(5, dtype=[("a", "<i4"), ("b", "<f8", (2,))]), None),
    (np.zeros((), dtype=[("a", "<i4")]), None),
    (np.array([np.arange(3), np.arange(10**5)], dtype=object), None),
    ((1, 2, 3), None),
    ([], None),
    (list(range(10**5)), None),
    (np.float64(2.5), None),
]


@pytest.mark.parametrize("max_chars", [0, 1, 2, 5, 10, 50, 200, 999, 1000, 5000])
def test_format_value_never_exceeds_max_chars(max_chars: int) -> None:
    for value, dtype in VALUES:
        text = format_value(value, dtype, max_chars=max_chars)
        assert len(text) <= max_chars + 1, value if not hasattr(value, "shape") else value.shape
        if len(text) == max_chars + 1:
            assert text.endswith("…")
        assert not any(0xD800 <= ord(ch) <= 0xDFFF for ch in text)
        if max_chars < LONG_FORM_MIN_CHARS:
            assert "\n" not in text


def test_format_value_rejects_negative_limits() -> None:
    with pytest.raises(ValueError, match="max_chars"):
        format_value(1, None, max_chars=-1)


def test_format_value_scalars() -> None:
    assert format_value(None, None, max_chars=50) == "None"
    assert format_value(True, None, max_chars=50) == "True"
    assert format_value(np.int16(-3), None, max_chars=50) == "-3"
    assert format_value(1.5, None, max_chars=50) == "1.5"
    assert format_value(complex(1, -2), None, max_chars=50) == "(1-2j)"
    assert format_value(np.datetime64("2026-11-01"), None, max_chars=50) == "2026-11-01"
    assert format_value(np.void(b"\x01\xab"), None, max_chars=50) == "0x01ab"
    assert format_value("", None, max_chars=50) == ""
    assert format_value("abc", None, max_chars=0) == "…"
    assert format_value("abc", None, max_chars=3) == "abc"
    assert format_value("abcd", None, max_chars=3) == "abc…"


def test_format_value_float32_keeps_its_short_form() -> None:
    f4 = describe_dtype(np.dtype("<f4"))
    # core hands out Python floats for float32 attributes (numpy .item()).
    assert format_value(float(np.float32(0.1)), f4, max_chars=50) == "0.1"
    assert format_value(float(np.float32(0.1)), None, max_chars=50) == "0.10000000149011612"
    assert format_value(np.array([0.1, 0.2], dtype="<f4"), f4, max_chars=50) == "[0.1, 0.2]"


def test_format_value_bytes_are_decoded_with_escapes() -> None:
    assert format_value(b"caf\xc3\xa9", None, max_chars=50) == "café"
    assert format_value(b"bad\xff\xfe", None, max_chars=50) == "bad\\xff\\xfe"
    assert format_value(np.array([b"a\xff", b"b"]), None, max_chars=50) == '["a\\xff", "b"]'


def test_format_value_strings() -> None:
    assert format_value("a\nb", None, max_chars=50) == "a\\nb"
    assert format_value("a\nb", None, max_chars=LONG_FORM_MIN_CHARS) == "a\nb"
    assert format_value(["x", 'y"z', "w\\"], None, max_chars=50) == '["x", "y\\"z", "w\\\\"]'


def test_format_value_enums_show_labels() -> None:
    enum = describe_dtype(np.dtype("i1", metadata={"enum": {"RED": 0, "GREEN": 1, "BLUE": 2}}))
    assert enum.is_enum
    assert format_value(1, enum, max_chars=50) == "GREEN"
    assert format_value(7, enum, max_chars=50) == "7"
    assert format_value(np.array([0, 2, 1], dtype="i1"), enum, max_chars=50) == "[RED, BLUE, GREEN]"


def test_format_value_records_and_arrays() -> None:
    rec = np.zeros((), dtype=[("a", "<i4"), ("b", "S3")])[()]
    assert format_value(rec, None, max_chars=50) == '(a=0, b="")'
    assert format_value(np.arange(5), None, max_chars=50) == "[0, 1, 2, 3, 4]"
    assert format_value(np.arange(6).reshape(2, 3), None, max_chars=50) == "[[0, 1, 2], [3, 4, 5]]"
    assert format_value(np.arange(6).reshape(2, 3), None, max_chars=2000) == (
        "[[0, 1, 2],\n [3, 4, 5]]"
    )
    assert format_value(np.arange(10**6), None, max_chars=20) == "[0, 1, 2, 3, 4, 5, 6…"
    assert format_value(np.array(7), None, max_chars=9) == "7"
    assert format_value((), None, max_chars=9) == "[]"


def test_format_value_h5py_empty() -> None:
    h5py = pytest.importorskip("h5py")
    assert format_value(h5py.Empty("f4"), None, max_chars=50) == "empty"


@pytest.mark.parametrize("max_chars", [200, 1_000_000])
def test_format_value_work_is_bounded(max_chars: int) -> None:
    """A value of millions of elements costs about max_chars of work, not its size."""
    import time

    big = np.array(["x" * 10] * 2_000_000, dtype=object)
    start = time.perf_counter()
    text = format_value(big, None, max_chars=max_chars)
    elapsed = time.perf_counter() - start
    assert len(text) == max_chars + 1
    # Measured 0.09 s for 1,000,000 characters (M1); generous for slow CI runners.
    assert elapsed < (0.05 if max_chars == 200 else 2.0)
    huge = "y" * 50_000_000
    start = time.perf_counter()
    assert len(format_value(huge, None, max_chars=200)) == 201
    assert time.perf_counter() - start < 0.05


def test_format_value_of_zoo_attribute_values(zoo_handle: LocalH5File) -> None:
    from tinyh5.core.nodeinfo import list_attrs

    count = 0
    paths = ["/", "/netcdf/temperature", "/attrs"]
    paths += [f"/attrs/{link.name}" for link in child_links(zoo_handle, "/attrs", 0, 1000)]
    for path in paths:
        for attr in list_attrs(zoo_handle, path):
            if attr.value is None:
                continue
            count += 1
            for limit in (0, 10, 200, 1000):
                text = format_value(attr.value, attr.dtype, max_chars=limit)
                assert len(text) <= limit + 1, (path, attr.name)
    assert count > 0


def test_module_imports_no_qt() -> None:
    assert "tinyh5.services.describe" in sys.modules
    source = Path(sys.modules["tinyh5.services.describe"].__file__ or "").read_text("utf-8")
    assert "PySide6" not in source
