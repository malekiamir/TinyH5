"""services/palette_types.py (Milestone 5b contract 4.2.3, 3.4, 5.2, 8.1.2 W1-C): the query's
prefixes (``>`` commands only, a leading ``/`` objects by path, else both) as a matrix, folding,
blanks; the entries are frozen plain records; an object entry's path joins its captured parent
path as the tree does (navigable after its node is unloaded)."""

from __future__ import annotations

import copy
import dataclasses
import pickle
import random

import pytest

from tests.services.plain import assert_plain
from tinyh5.services import palette_types
from tinyh5.services.fuzzy import char_mask, fuzzy_score, name_text
from tinyh5.services.palette_types import (
    COMMANDS_PREFIX,
    OBJECTS_PATH_PREFIX,
    CommandEntry,
    ObjectEntry,
    PaletteQuery,
    join_path,
)

#: (typed text, text, folded, scope, by_path)
QUERY_CASES: list[tuple[str, str, str, str, bool]] = [
    ("", "", "", "all", False),
    ("   ", "", "", "all", False),
    ("temp", "temp", "temp", "all", False),
    ("  Temp  ", "Temp", "temp", "all", False),
    ("Straße", "Straße", "strasse", "all", False),
    ("İstanbul", "İstanbul", "i̇stanbul", "all", False),
    ("ΣΊΣΥΦΟΣ", "ΣΊΣΥΦΟΣ", "σίσυφοσ", "all", False),
    ("open recent", "open recent", "open recent", "all", False),
    ("a>b", "a>b", "a>b", "all", False),
    ("a/b", "a/b", "a/b", "all", False),
    (">", "", "", "commands", False),
    (">   ", "", "", "commands", False),
    (">theme", "theme", "theme", "commands", False),
    ("> Dark Theme ", "Dark Theme", "dark theme", "commands", False),
    ("  >copy", "copy", "copy", "commands", False),
    (">/path", "/path", "/path", "commands", False),
    (">>", ">", ">", "commands", False),
    ("/", "/", "/", "objects", True),
    ("/g", "/g", "/g", "objects", True),
    ("/Wide/C001", "/Wide/C001", "/wide/c001", "objects", True),
    ("  /deep ", "/deep", "/deep", "objects", True),
    ("/>x", "/>x", "/>x", "objects", True),
    ("//", "//", "//", "objects", True),
]


@pytest.mark.parametrize(("typed", "text", "folded", "scope", "by_path"), QUERY_CASES)
def test_query_prefixes(typed: str, text: str, folded: str, scope: str, by_path: bool) -> None:
    q = PaletteQuery.parse(typed)
    assert q == PaletteQuery(text=text, folded=folded, scope=scope, by_path=by_path)  # type: ignore[arg-type]
    assert q.folded == q.text.casefold()
    assert q.empty == (text == "")


def test_prefix_constants() -> None:
    assert COMMANDS_PREFIX == ">"
    assert OBJECTS_PATH_PREFIX == "/"
    assert set(palette_types.__all__) >= {"CommandEntry", "ObjectEntry", "PaletteQuery"}


def test_parse_never_raises_and_is_stable() -> None:
    rng = random.Random(9)
    alphabet = " >/abcXYZß日\t\n\udcff😀"
    for _ in range(2_000):
        typed = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 12)))
        q = PaletteQuery.parse(typed)
        assert q.scope in ("all", "commands", "objects")
        assert q.by_path == (q.scope == "objects")
        assert q.folded == q.text.casefold()
        assert q.text == q.text.strip()
        # parsing the parsed text of an object or all query gives the same query
        if q.scope != "commands":
            assert PaletteQuery.parse(q.text) == q


def test_path_query_mask_covers_its_prefix() -> None:
    q = PaletteQuery.parse("/wide")
    assert char_mask(q.folded) & char_mask("/") == char_mask("/")


def test_entries_are_frozen_plain_records() -> None:
    cmd = CommandEntry(
        action_id="view.theme_dark", text="Dark", menu="View › Theme", shortcut="", checked=True
    )
    obj = ObjectEntry(file_id=1, node_id=7, row=3, name="temp", parent_path="/group")
    query = PaletteQuery.parse("> dark")
    for record in (cmd, obj, query):
        assert_plain(record, max_items=None)
        assert pickle.dumps(record)  # crosses a pipe if it ever has to; never unpickled here
        assert copy.deepcopy(record) == record
        field = dataclasses.fields(record)[0].name
        with pytest.raises(dataclasses.FrozenInstanceError):
            setattr(record, field, None)
        assert not hasattr(record, "__dict__")  # slotted
    assert [f.name for f in dataclasses.fields(CommandEntry)] == [
        "action_id",
        "text",
        "menu",
        "shortcut",
        "checked",
    ]
    assert [f.name for f in dataclasses.fields(ObjectEntry)] == [
        "file_id",
        "node_id",
        "row",
        "name",
        "parent_path",
    ]
    assert [f.name for f in dataclasses.fields(PaletteQuery)] == [
        "text",
        "folded",
        "scope",
        "by_path",
    ]


@pytest.mark.parametrize(
    ("parent", "name", "path"),
    [
        ("/", "temp", "/temp"),
        ("/group", "temp", "/group/temp"),
        ("/a/b", "c d", "/a/b/c d"),
        ("/deep/" + "x" * 1_000, "y", "/deep/" + "x" * 1_000 + "/y"),
        ("/g", "Grüße", "/g/Grüße"),
    ],
)
def test_object_entry_path_joins_like_the_tree(parent: str, name: str, path: str) -> None:
    entry = ObjectEntry(file_id=2, node_id=5, row=0, name=name, parent_path=parent)
    assert entry.path == path
    assert join_path(parent, name) == path


def test_query_folding_matches_name_folding() -> None:
    """The palette folds queries and names the same way, so a typed "STRASSE" finds "Straße"
    and "ss" finds it as a subsequence."""
    folded, _ = name_text("Straße")
    for typed in ("STRASSE", "strasse", "ss", "Straße"):
        q = PaletteQuery.parse(typed)
        assert fuzzy_score(folded, q.folded) is not None
