"""``core.adapters`` (Milestone 5b contract 4.1.2, 3.6.2, 8.1.2).

* The protocol-0 literal decoder: every pickled attribute of ``pandas_store.h5`` (42 of the 43
  that start with ``(`` decode, the ``info`` dict holding a GLOBAL and the 2 GLOBAL-first ones
  are refused, as the manifest's opcode sets say); each refused opcode; the caps (depth 33,
  100,001 items, 65,537 bytes, a 65-digit number); the hostile memo GET samples (a
  self-containing list and a doubling DAG) refused within 1 s while a repeated string decodes;
  every result is a finite, acyclic tree; a fuzz property over random and mutated attributes
  never raises anything else, never hangs and imports no pickle module.
* Plans: the golden table of every pandas key of the fixture (columns, sources, elements,
  hints, zones, notes, index, the refused object blocks), MultiIndex columns mapped by level
  tuples (block order differs from ``axis0`` order), ``empty_fixed`` with 0 rows; hand-written
  metadata (1-D blocks, ``transposed = 0``, a pickled index, variable-length labels, attributes
  over ``CHILD_ATTR_MAX`` / ``PLAN_ATTR_MAX_BYTES``, row mismatches, missing items, too many
  columns, links or sources, labels over 4 MiB, names by position, categories, zones).
* ``adapters.py`` names no h5py module (R14); table targets; CF coordinates.
"""

from __future__ import annotations

import ast
import contextlib
import random
import sys
import time
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest

from tests import guard
from tests.conftest import FixtureStore, property_trials
from tests.core.table_oracle import fixed_text, labels_array, write_fixed_frame
from tinyh5.core import adapters
from tinyh5.core.adapters import (
    CATEGORY_LABELS_MAX,
    CHILD_ATTR_MAX,
    MULTI_SEP,
    P0_MAX_BYTES,
    P0_MAX_DEPTH,
    P0_MAX_ITEMS,
    REFUSED_COLUMN_REASON,
    TABLE_SEP,
    ChildMeta,
    ChildType,
    LiteralRefused,
    TableKind,
    TablePlan,
    TableRefused,
    choose_row_coordinate,
    coordinate_names,
    decode_p0_literal,
    is_table_target,
    label_paths,
    p0_names,
    plan_table,
    split_target,
    table_kind,
    table_target,
)
from tinyh5.core.budget import MemoryBudget
from tinyh5.core.errors import TableRefusedError
from tinyh5.core.filehandle import LocalH5File, open_file
from tinyh5.core.slicer import Slicer
from tinyh5.core.tables import inspect_table
from tinyh5.core.util import MiB

ZONE_NOTE = "Times are shown in UTC: pandas stored the time zone as a Python object."
MULTI_ROWS_NOTE = "Rows are numbered: the index has several levels (pandas MultiIndex)."
PICKLED_INDEX_NOTE = "Rows are numbered: pandas stored the index as Python objects."
ADAPTERS_PY = Path(__file__).resolve().parents[2] / "tinyh5" / "core" / "adapters.py"


# --------------------------------------------------------------------------- helpers
@pytest.fixture
def budget() -> MemoryBudget:
    return MemoryBudget(512 * MiB)


@pytest.fixture
def store(fixtures: FixtureStore, budget: MemoryBudget) -> Iterator[LocalH5File]:
    handle = open_file(fixtures.path("pandas_store", "pandas_store.h5"), budget)
    try:
        yield handle
    finally:
        handle.close()


def _walk(value: object, seen: set[int], depth: int = 0) -> int:
    """Items of a decoded tree; fails on a container met twice (shared or cyclic)."""
    if isinstance(value, (list, tuple, dict)):
        assert id(value) not in seen, "a container appears twice: not a tree"
        seen.add(id(value))
        assert depth < P0_MAX_DEPTH + 1
        items = value.items() if isinstance(value, dict) else enumerate(value)
        return len(value) + sum(_walk(v, seen, depth + 1) for _, v in items)
    assert value is None or isinstance(value, (str, int, float, bool))
    return 0


def _is_tree(value: object) -> bool:
    """Iterative check: acyclic, no shared container, at most P0_MAX_ITEMS items."""
    seen: set[int] = set()
    count = 0
    stack = [value]
    while stack:
        node = stack.pop()
        if isinstance(node, (list, tuple, dict)):
            if id(node) in seen:
                return False
            seen.add(id(node))
            children = list(node.values()) + list(node) if isinstance(node, dict) else list(node)
            count += len(node)
            stack.extend(children)
    return count <= P0_MAX_ITEMS


def _pickled_attributes(fixtures: FixtureStore) -> dict[str, tuple[bytes, dict[str, Any]]]:
    listed: dict[str, dict[str, Any]] = fixtures.info("pandas_store")["protocol0_attributes"]
    path = fixtures.path("pandas_store", "pandas_store.h5")
    found: dict[str, tuple[bytes, dict[str, Any]]] = {}
    with h5py.File(path, "r") as f, guard.allow_direct_reads():
        for key, entry in listed.items():
            obj, _, name = key.rpartition("@")
            found[key] = (bytes(f[obj].attrs[name]), entry)
    return found


def _ctype(numpy: np.dtype[Any], hdf5_class: str = "integer", *, vlen: bool = False) -> ChildType:
    return ChildType(hdf5_class, numpy, vlen, numpy.kind == "S")


def _meta(name: str, shape: tuple[int, ...], ctype: ChildType, **attrs: object) -> ChildMeta:
    return ChildMeta(name, True, shape, ctype, attrs)


# ------------------------------------------------------------------- protocol-0 literals
def test_every_pickled_attribute_of_the_fixture(fixtures: FixtureStore) -> None:
    attrs = _pickled_attributes(fixtures)
    assert len(attrs) == 45
    decoded = refused = paren = paren_decoded = 0
    for key, (raw, entry) in attrs.items():
        try:
            value = decode_p0_literal(raw)
        except LiteralRefused:
            refused += 1
            assert not entry["literal"], key
            continue
        decoded += 1
        assert entry["literal"], key
        assert _is_tree(value)
        if raw.startswith(b"("):
            paren_decoded += 1
    paren = sum(1 for raw, _ in attrs.values() if raw.startswith(b"("))
    assert (paren, paren_decoded) == (43, 42)
    assert (decoded, refused) == (42, 3)
    refused_keys = {k for k, (raw, _) in attrs.items() if not attrs[k][1]["literal"]}
    assert refused_keys == {
        "/variants/blocks_table@info",
        "/variants/tz_fixed/axis1@freq",
        "/variants/tz_fixed/block3_values@tz",
    }


def test_decoded_values_of_known_attributes(fixtures: FixtureStore) -> None:
    attrs = _pickled_attributes(fixtures)
    assert decode_p0_literal(attrs["/table@index_cols"][0]) == [(0, "index")]
    assert decode_p0_literal(attrs["/variants/blocks_table/table@values_block_1_kind"][0]) == [
        "b",
        "b2",
    ]
    info = decode_p0_literal(attrs["/table@info"][0])
    assert isinstance(info, dict)
    assert info[1] == {"names": [None], "type": "Index"}
    assert p0_names(attrs["/table@values_cols"][0]) == ("id", "value", "flag", "when", "label")
    assert p0_names(attrs["/table@index_cols"][0]) is None  # a list of tuples, not of names


@pytest.mark.parametrize(
    ("raw", "value"),
    [
        (b"N.", None),
        (b"I00\n.", False),
        (b"I01\n.", True),
        (b"I-17\n.", -17),
        (b"L123456789012345678901234567890L\n.", 123456789012345678901234567890),
        (b"F2.5\n.", 2.5),
        (b"Vx\\u000a\xfc\\u20ac\n.", "x\nü€"),
        (b"S'a\\nb'\n.", "a\nb"),
        (b"(lp0\nI1\naF2.5\naNaI01\na.", [1, 2.5, None, True]),
        (b"(I1\nI0\ntp0\n.", (1, 0)),
        (b"(dp0\nVa\np1\n(I1\nI2\ntp2\ns.", {"a": (1, 2)}),
        (b"(lp0\nVabc\np1\nag1\na.", ["abc", "abc"]),
        (b"(t.", ()),
        (b"(lp0\n.\x00\x00", []),
    ],
)
def test_literals_decode(raw: bytes, value: object) -> None:
    assert decode_p0_literal(raw) == value


@pytest.mark.parametrize(
    "raw",
    [
        b"cos\nsystem\n(Vls\ntR.",  # GLOBAL + REDUCE
        b"(I1\ntR.",  # REDUCE
        b"N(db.",  # BUILD
        b"(ios\nsystem\n.",  # INST
        b"(o.",  # OBJ
        b"Pid\n.",  # PERSID
        b"\x80\x02N.",  # protocol 2 header
        b"}.",  # EMPTY_DICT (binary)
        b"].",  # EMPTY_LIST (binary)
        b"K\x01.",  # BININT1
        b"J\x01\x00\x00\x00.",  # BININT
        b"X\x01\x00\x00\x00a.",  # BINUNICODE
        b"(lp0\nN(le.",  # APPENDS (protocol 1)
        b"(dp0\n(VaNu.",  # SETITEMS (protocol 1)
        b"N0N.",  # POP
        b"(lq\x00.",  # BINPUT
        b"I1\nI2\n.",  # two results
        b"(l",  # no STOP
        b"Vabc",  # no newline
        b"I12x\n.",  # not an integer
        b"F1_0\n.",  # not a float
        b"(lp0\ng9\na.",  # GET of a missing entry
        b"(dp0\n(lp1\nNs.",  # unhashable key
        b"(lNNa.",  # APPEND below a non-list? (stack: [], N, N): list is not the target
        b"N.extra",  # bytes after STOP
        b"S'unterminated\n.",
        b"V\\u12\n.",  # bad escape
        b"",
        b"a.",  # APPEND on an empty stack
    ],
)
def test_refused_opcodes_and_malformed_literals(raw: bytes) -> None:
    with pytest.raises(LiteralRefused):
        decode_p0_literal(raw)


def test_non_bytes_are_refused() -> None:
    with pytest.raises(LiteralRefused):
        decode_p0_literal("N.")  # type: ignore[arg-type]
    assert decode_p0_literal(bytearray(b"N.")) is None  # type: ignore[arg-type]


def test_depth_cap() -> None:
    def nested(depth: int) -> bytes:
        return b"(lp0\n" * depth + b"a" * (depth - 1) + b"."

    value = decode_p0_literal(nested(P0_MAX_DEPTH))
    assert _walk(value, set()) == P0_MAX_DEPTH - 1
    with pytest.raises(LiteralRefused, match="nested"):
        decode_p0_literal(nested(P0_MAX_DEPTH + 1))
    marks = b"(" * (P0_MAX_DEPTH + 1) + b"t" * (P0_MAX_DEPTH + 1) + b"."
    with pytest.raises(LiteralRefused):
        decode_p0_literal(marks)


def test_item_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(adapters, "P0_MAX_BYTES", 1 << 20)
    ok = b"(" + b"N" * P0_MAX_ITEMS + b"l."
    assert len(decode_p0_literal(ok)) == P0_MAX_ITEMS  # type: ignore[arg-type]
    with pytest.raises(LiteralRefused, match="items"):
        decode_p0_literal(b"(" + b"N" * (P0_MAX_ITEMS + 1) + b"l.")
    memo = b"N" + b"".join(b"p%d\n" % i for i in range(P0_MAX_ITEMS + 1)) + b"."
    with pytest.raises(LiteralRefused, match="items"):
        decode_p0_literal(memo)


def test_byte_and_digit_caps() -> None:
    size = P0_MAX_BYTES + 1
    long_string = b"V" + b"a" * (size - 3) + b"\n."
    assert len(long_string) == size
    with pytest.raises(LiteralRefused, match="bytes"):
        decode_p0_literal(long_string)
    fits = b"V" + b"a" * (P0_MAX_BYTES - 3) + b"\n."
    assert decode_p0_literal(fits) == "a" * (P0_MAX_BYTES - 3)
    assert decode_p0_literal(b"I" + b"9" * 64 + b"\n.") == int("9" * 64)
    with pytest.raises(LiteralRefused, match="64"):
        decode_p0_literal(b"I" + b"9" * 65 + b"\n.")
    with pytest.raises(LiteralRefused, match="64"):
        decode_p0_literal(b"F" + b"1" * 65 + b"\n.")
    with pytest.raises(LiteralRefused, match="64"):
        decode_p0_literal(b"(lp" + b"1" * 65 + b"\n.")


@pytest.mark.parametrize(
    "raw",
    [
        b"(lp0\ng0\na.",  # a self-containing list
        b"(lp0\n(lp1\n(lp2\n(lp3\nVq\np4\naag3\naag2\naag1\na.",  # a doubling DAG
        b"(dp0\nVa\np1\n(lp2\nsVb\np3\ng2\ns.",  # a shared list
    ],
)
def test_hostile_get_samples_are_refused_quickly(raw: bytes) -> None:
    start = time.perf_counter()
    with pytest.raises(LiteralRefused, match="GET"):
        decode_p0_literal(raw)
    assert time.perf_counter() - start < 1.0


_ALPHABET = b"(ltdpgVSILFNas.0123456789\n'-\\ucRbioP}]KJX\x80"


def _mutated(rng: random.Random, raw: bytes) -> bytes:
    data = bytearray(raw)
    for _ in range(rng.randint(1, 4)):
        what = rng.randrange(3)
        pos = rng.randrange(len(data) + 1)
        if what == 0 and data:
            del data[min(pos, len(data) - 1)]
        elif what == 1:
            data.insert(pos, rng.choice(_ALPHABET))
        elif data:
            data[min(pos, len(data) - 1)] = rng.choice(_ALPHABET)
    return bytes(data)


def test_fuzz_never_raises_anything_else(fixtures: FixtureStore) -> None:
    rng = random.Random(5_0_2)
    real = [raw for raw, _ in _pickled_attributes(fixtures).values()]
    real += [b"(lp0\nVabc\np1\nag1\na.", b"(lp0\n(lp1\n(lp2\n(lp3\nVq\np4\naag3\naag2\naag1\na."]
    before = {name for name in sys.modules if "pickle" in name}
    samples = property_trials() * 20
    worst = 0.0
    decoded = 0
    for i in range(samples):
        if i % 2:
            raw = bytes(rng.choice(_ALPHABET) for _ in range(rng.randint(0, 120)))
        else:
            raw = _mutated(rng, rng.choice(real))
        start = time.perf_counter()
        try:
            value = decode_p0_literal(raw)
        except LiteralRefused:
            pass
        else:
            decoded += 1
            assert _is_tree(value), raw
        worst = max(worst, time.perf_counter() - start)
    assert worst < 1.0
    assert decoded > 0
    assert {name for name in sys.modules if "pickle" in name} == before


def test_adapters_names_no_h5py_module() -> None:
    """R14 (rule 63): no h5py module and not ``core.dtypes``, not even for type checking."""
    tree = ast.parse(ADAPTERS_PY.read_text("utf-8"))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
    assert not {n for n in names if n.startswith("h5py") or n == "tinyh5.core.dtypes"}
    assert not {n for n in names if n.split(".")[0] in ("pickle", "pandas", "tables")}
    assert names <= {
        "__future__",
        "codecs",
        "math",
        "re",
        "collections.abc",
        "dataclasses",
        "typing",
        "numpy",
        "tinyh5.core.util",
    }


# ------------------------------------------------------------------------ table targets
def test_targets_round_trip() -> None:
    assert table_target("/a/b") == f"/a/b{TABLE_SEP}table"
    assert table_target("a//b/", "index") == f"/a/b{TABLE_SEP}index"
    assert split_target(table_target("/a/b")) == ("/a/b", "table")
    assert split_target(table_target("/", "index")) == ("/", "index")
    assert split_target("/a/b") is None
    assert split_target("/a\x00other") is None
    assert split_target("/a\x00table\x00table") is None
    assert is_table_target(table_target("/ü/" + "n" * 5000))
    assert not is_table_target("/plain")
    with pytest.raises(ValueError, match="NUL"):
        table_target("/a\x00b")
    with pytest.raises(ValueError, match="part"):
        table_target("/a", "rows")  # type: ignore[arg-type]
    assert table_kind("frame") == "pandas_frame"
    assert table_kind("series_table") == "pandas_series_table"
    assert table_kind("wide") is None
    assert table_kind(None) is None


# ----------------------------------------------------------------------- golden plans
type _Col = tuple[str, str, tuple[str, ...], int | None, str | None, str | None, bool, bool, int]


def _cols(plan: TablePlan) -> list[_Col]:
    base = plan.group.rstrip("/") + "/"
    return [
        (
            c.name,
            c.source.removeprefix(base),
            c.member,
            c.sub,
            c.hint,
            c.tz,
            c.tz_note,
            c.refused is not None,
            c.axis,
        )
        for c in plan.columns
    ]


def _block(name: str, k: int, sub: int | None = 0, hint: str | None = None, **kw: Any) -> _Col:
    return (name, f"block{k}_values", (), sub, hint, kw.get("tz"), kw.get("tz_note", False),
            kw.get("refused", False), kw.get("axis", 0))  # fmt: skip


def _field(name: str, field: str, sub: int | None = None, hint: str | None = None) -> _Col:
    return (name, "table", (field,), sub, hint, None, False, False, 0)


GOLDEN: dict[str, tuple[str, int, tuple[Any, ...] | None, tuple[str, ...], list[_Col]]] = {
    "/fixed": (
        "pandas_frame", 10_000, ("index", "axis1", (), None, None, False), (),
        [_block("id", 0), _block("value", 1), _block("flag", 2, hint="bool"),
         _block("when", 3, hint="datetime64[ns]"), _block("label", 4, None, refused=True),
         _block("obj", 5, None, refused=True)],
    ),
    "/multi": (
        "pandas_frame", 10_000, ("index", "axis1", (), None, None, False), (),
        [_block("a / x", 0, 0), _block("a / y", 0, 1), _block("b / x", 0, 2),
         _block("b / y", 0, 3)],
    ),
    "/series": (
        "pandas_series", 10_000, ("index", "index", (), None, None, False), (),
        [("half", "values", (), None, None, None, False, False, 0)],
    ),
    "/table": (
        "pandas_frame_table", 10_000, ("index", "table", ("index",), None, None, False), (),
        [_field("id", "id"), _field("value", "value"), _field("flag", "flag", hint="bool"),
         _field("when", "when", hint="datetime64[ns]"), _field("label", "label", hint="bytes8")],
    ),
    "/variants/blocks_table": (
        "pandas_frame_table", 1_000,
        ("index", "table", ("index",), "datetime64[us]", None, False), (),
        [_field("a", "values_block_0", 0), _field("b", "values_block_1", 0),
         _field("b2", "values_block_1", 1), _field("c", "values_block_2", 0),
         _field("t_naive", "values_block_3", 0, "datetime64[us]"),
         _field("d", "values_block_4", 0, "timedelta64[us]"),
         _field("s", "values_block_5", 0, "bytes4")],
    ),
    "/variants/cat_table": (
        "pandas_frame_table", 1_000, ("index", "table", ("index",), None, None, False), (),
        [_field("a", "a"), _field("cat", "cat", hint="category")],
    ),
    "/variants/cat_table/meta/cat/meta": (
        "pandas_series_table", 3, ("index", "table", ("index",), None, None, False), (),
        [_field("values", "values", hint="bytes4")],
    ),
    "/variants/empty_fixed": (
        "pandas_frame", 0, ("index", "axis1", (), None, None, False), (),
        [_block("i", 0, axis=1), _block("f", 1, axis=1)],
    ),
    "/variants/multicol_fixed": (
        "pandas_frame", 1_000, ("index", "axis1", (), None, None, False), (),
        [_block("a / x", 0, 0), _block("a / y", 1, 0), _block("b / x", 0, 1),
         _block("b / y", 1, 1)],
    ),
    "/variants/multirow_fixed": (
        "pandas_frame", 1_000, None, (MULTI_ROWS_NOTE,), [_block("v", 0), _block("w", 1)],
    ),
    "/variants/series_table": (
        "pandas_series_table", 1_000, ("index", "table", ("index",), None, None, False), (),
        [_field("x", "x")],
    ),
    "/variants/strindex_fixed": (
        "pandas_frame", 1_000, ("key", "axis1", (), "bytes7", None, False), (), [_block("v", 0)],
    ),
    "/variants/tz_fixed": (
        "pandas_frame", 1_000, ("index", "axis1", (), "datetime64[us]", "Europe/Berlin", False),
        (ZONE_NOTE,),
        [_block("a", 0), _block("b", 1, 0), _block("b2", 1, 1), _block("c", 2),
         _block("t_utc", 3, hint="datetime64[us]", tz_note=True),
         _block("t_naive", 4, hint="datetime64[us]"), _block("d", 5, hint="timedelta64[us]")],
    ),
}  # fmt: skip


def test_golden_covers_every_pandas_group(fixtures: FixtureStore) -> None:
    assert set(fixtures.info("pandas_store")["pandas_groups"]) == set(GOLDEN)


@pytest.mark.parametrize("group", sorted(GOLDEN))
def test_golden_plans(store: LocalH5File, budget: MemoryBudget, group: str) -> None:
    kind, rows, index, notes, columns = GOLDEN[group]
    plan = inspect_table(store, Slicer(budget), group, kind)  # type: ignore[arg-type]
    assert (plan.group, plan.kind, plan.rows) == (group, kind, rows)
    assert _cols(plan) == columns
    assert plan.notes == notes
    base = group + "/"
    if index is None:
        assert plan.index is None
        assert plan.index_name == "index"
    else:
        assert plan.index is not None
        got = (
            plan.index.name,
            plan.index.source.removeprefix(base),
            plan.index.member,
            plan.index.hint,
            plan.index.tz,
            plan.index.tz_note,
        )
        assert got == index
        assert plan.index_name == index[0]
    sources: list[str] = []
    for column in plan.columns:
        if column.source not in sources:
            sources.append(column.source)
    assert plan.sources == tuple(sources)
    refused = [c for c in plan.columns if c.refused is not None]
    assert all(c.refused == REFUSED_COLUMN_REASON for c in refused)
    if group == "/variants/cat_table":
        cat = plan.columns[1]
        assert cat.categories == "/variants/cat_table/meta/cat/meta/table"


def test_multiindex_columns_map_by_level_tuples(store: LocalH5File, budget: MemoryBudget) -> None:
    """``multicol_fixed`` interleaves its blocks: axis0 (a,x) (a,y) (b,x) (b,y); block0 holds
    (a,x) (b,x), block1 (a,y) (b,y). The values tell the columns apart (fixture formulas)."""
    slicer = Slicer(budget)
    plan = slicer.table_plan(store, "/variants/multicol_fixed")
    assert [c.name for c in plan.columns] == ["a / x", "a / y", "b / x", "b / y"]
    assert [(c.source.rsplit("/", 1)[1], c.sub) for c in plan.columns] == [
        ("block0_values", 0), ("block1_values", 0), ("block0_values", 1), ("block1_values", 1),
    ]  # fmt: skip
    with h5py.File(store.path, "r") as f, guard.allow_direct_reads():
        b0 = f["/variants/multicol_fixed/block0_values"][()]
        b1 = f["/variants/multicol_fixed/block1_values"][()]
    from tinyh5.core.slicer import ReadRequest

    with slicer.read(store, ReadRequest(table_target("/variants/multicol_fixed"))) as result:
        out = result.array
    np.testing.assert_array_equal(out["a / x"], b0[:, 0])
    np.testing.assert_array_equal(out["b / x"], b0[:, 1])
    np.testing.assert_array_equal(out["a / y"], b1[:, 0])
    np.testing.assert_array_equal(out["b / y"], b1[:, 1])


# ---------------------------------------------------------------- hand-written metadata
@pytest.fixture
def h5path(tmp_path: Path) -> Path:
    return tmp_path / "store.h5"


def _plan(path: Path, group: str, budget: MemoryBudget) -> TablePlan:
    handle = open_file(path, budget)
    try:
        return Slicer(budget).table_plan(handle, group)
    finally:
        handle.close()


def _refusal(path: Path, group: str, budget: MemoryBudget) -> str:
    with pytest.raises(TableRefusedError) as info:
        _plan(path, group, budget)
    assert info.value.path == group
    assert "\x00" not in str(info.value)
    return info.value.reason


def _frame(path: Path, **kw: Any) -> None:
    rows = kw.pop("rows", 10)
    with h5py.File(path, "w", libver="latest") as f:
        write_fixed_frame(
            f.create_group("k"),
            kw.pop(
                "blocks", [(["a", "b"], np.arange(rows * 2, dtype=np.float64).reshape(rows, 2))]
            ),
            **kw,
        )


def test_one_d_blocks_and_transposed_blocks(h5path: Path, budget: MemoryBudget) -> None:
    rows = 6
    with h5py.File(h5path, "w") as f:
        write_fixed_frame(
            f.create_group("one"),
            [(["x"], np.arange(rows, dtype=np.int64)), (["y"], np.ones(rows))],
        )
        write_fixed_frame(
            f.create_group("t0"),
            [(["p", "q", "r"], np.arange(rows * 3, dtype=np.float32).reshape(rows, 3))],
            transposed=0,
        )
    one = _plan(h5path, "/one", budget)
    assert [(c.name, c.sub, c.axis) for c in one.columns] == [("x", None, 0), ("y", None, 0)]
    t0 = _plan(h5path, "/t0", budget)
    assert t0.rows == rows
    assert [(c.name, c.sub, c.axis) for c in t0.columns] == [("p", 0, 1), ("q", 1, 1), ("r", 2, 1)]
    handle = open_file(h5path, budget)
    try:
        slicer = Slicer(budget)
        from tinyh5.core.slicer import ReadRequest

        with slicer.read(handle, ReadRequest(table_target("/t0"), selection=slice(1, 5))) as res:
            np.testing.assert_array_equal(
                res.array["q"], np.arange(18, dtype=np.float32).reshape(6, 3)[1:5, 1]
            )
        info = slicer.info(handle, table_target("/t0"))
        assert info.sources[1].axis == 1
        assert info.sources[1].index == (1, 0)
    finally:
        handle.close()


def test_pickled_index_gives_row_numbers(h5path: Path, budget: MemoryBudget) -> None:
    _frame(h5path)
    with h5py.File(h5path, "a") as f:
        del f["k/axis1"]
        dset = f["k"].create_dataset("axis1", (1,), dtype=h5py.vlen_dtype(np.uint8))
        dset.attrs["PSEUDOATOM"] = fixed_text("object")
    plan = _plan(h5path, "/k", budget)
    assert plan.index is None
    assert plan.notes == (PICKLED_INDEX_NOTE,)
    assert plan.rows == 10


def test_variable_length_labels_are_refused(h5path: Path, budget: MemoryBudget) -> None:
    _frame(h5path)
    with h5py.File(h5path, "a") as f:
        del f["k/axis0"]
        f["k"].create_dataset("axis0", data=["a", "b"], dtype=h5py.string_dtype())
    assert _refusal(h5path, "/k", budget) == "axis0 holds variable-length labels."


def test_large_attributes_are_refused(h5path: Path, budget: MemoryBudget) -> None:
    _frame(h5path)
    with h5py.File(h5path, "a") as f:
        f["k/block0_values"].attrs["value_type"] = np.bytes_(b"x" * (CHILD_ATTR_MAX + 1))
    reason = _refusal(h5path, "/k", budget)
    assert reason == "its metadata could not be read (attributes too large)."
    blocks = [([f"c{k}"], np.arange(4, dtype=np.int64).reshape(4, 1)) for k in range(20)]
    _frame(h5path, blocks=blocks)
    with h5py.File(h5path, "a") as f:
        for k in range(20):  # 20 x 60,000 bytes: within each cap, over 1 MiB together
            f[f"k/block{k}_values"].attrs["value_type"] = np.bytes_(b"y" * 60_000)
    assert _refusal(h5path, "/k", budget) == reason


def test_unread_attribute_kinds(h5path: Path, budget: MemoryBudget) -> None:
    """Variable-length, array and other attributes are never read: they count as absent."""
    _frame(h5path)
    with h5py.File(h5path, "a") as f:
        f["k/block0_values"].attrs["value_type"] = "datetime64[ns]"  # vlen str: not read
        f["k/block0_values"].attrs["transposed"] = np.array([1, 1], dtype=np.uint8)
    plan = _plan(h5path, "/k", budget)
    assert [c.hint for c in plan.columns] == [None, None]


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ("short_block", "block0_values has 9 rows, not 10."),
        ("no_items", "block0_items is missing."),
        ("no_values", "block0_values is missing."),
        ("odd_items", "block0_values has an unexpected shape or type."),
        ("missing_column", "the column 'zz' is missing."),
        ("no_nblocks", "nblocks is missing."),
        ("ndim3", "its metadata could not be read (ndim is 3, not 2)."),
        ("axis0_group", "axis0 has an unexpected shape or type."),
        ("axis0_2d", "axis0 has an unexpected shape or type."),
        ("sources", "the frame is stored in 257 datasets; at most 256 are shown as a table."),
    ],
)
def test_refusals(h5path: Path, budget: MemoryBudget, change: str, reason: str) -> None:
    _frame(h5path)
    with h5py.File(h5path, "a") as f:
        g = f["k"]
        if change == "short_block":
            del g["block0_values"]
            g["block0_values"] = np.zeros((9, 2))
        elif change == "no_items":
            del g["block0_items"]
        elif change == "no_values":
            del g["block0_values"]
        elif change == "odd_items":
            del g["block0_items"]
            g["block0_items"] = labels_array(["a", "b", "c"])
        elif change == "missing_column":
            del g["axis0"]
            g["axis0"] = labels_array(["a", "zz"])
        elif change == "no_nblocks":
            del g.attrs["nblocks"]
        elif change == "ndim3":
            g.attrs["ndim"] = np.int64(3)
        elif change == "axis0_group":
            del g["axis0"]
            g.create_group("axis0")
        elif change == "axis0_2d":
            del g["axis0"]
            g["axis0"] = np.zeros((2, 2), dtype="S1")
        elif change == "sources":
            g.attrs["nblocks"] = np.int64(257)
    assert _refusal(h5path, "/k", budget) == reason


def test_too_many_columns(
    h5path: Path, budget: MemoryBudget, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(adapters, "TABLE_MAX_COLUMNS", 3)
    blocks = [(["a", "b", "c", "d"], np.zeros((5, 4)))]
    _frame(h5path, blocks=blocks)
    assert _refusal(h5path, "/k", budget) == (
        "the frame has 4 columns; at most 3 are shown as a table."
    )


def test_label_datasets_longer_than_the_column_cap_are_never_read(
    h5path: Path, budget: MemoryBudget, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A names, levels or codes dataset of more entries than a table may have columns is
    refused from its shape, before its values are read and become Python objects."""
    monkeypatch.setattr(adapters, "TABLE_MAX_COLUMNS", 3)
    _frame(h5path, blocks=[(["a", "b", "c", "d"], np.zeros((5, 4)))], columns=["a", "b", "c"])
    read_paths: list[str] = []
    real = Slicer.read

    def read(self: Slicer, handle: Any, request: Any) -> Any:
        read_paths.append(request.path)
        return real(self, handle, request)

    monkeypatch.setattr(Slicer, "read", read)
    assert _refusal(h5path, "/k", budget) == (
        "the frame has 4 columns; at most 3 are shown as a table."
    )
    assert read_paths == []


def test_too_many_table_format_columns(
    h5path: Path, budget: MemoryBudget, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Counted before any column is made: the index field is not a column, each element of a
    ``values_block_K`` member is one."""
    _table_store(h5path, kind_attr=None, info=None)
    monkeypatch.setattr(adapters, "TABLE_MAX_COLUMNS", 4)
    assert len(_plan(h5path, "/k", budget).columns) == 4
    monkeypatch.setattr(adapters, "TABLE_MAX_COLUMNS", 3)
    assert _refusal(h5path, "/k", budget) == (
        "the frame has 4 columns; at most 3 are shown as a table."
    )


def test_too_many_links(h5path: Path, budget: MemoryBudget) -> None:
    _frame(h5path)
    with h5py.File(h5path, "a") as f:
        for i in range(1_025 - 4):
            f["k"].create_group(f"extra{i}")
        assert len(f["k"]) == 1_025
    assert _refusal(h5path, "/k", budget) == (
        "the group has 1,025 links; a pandas key has at most 1,024."
    )


def test_labels_over_four_megabytes(h5path: Path, budget: MemoryBudget) -> None:
    names = [f"{i:064d}" for i in range(66_000)]  # 66,000 x 64 bytes = 4.03 MiB
    with h5py.File(h5path, "w") as f:
        g = f.create_group("k")
        write_fixed_frame(g, [(["a"], np.zeros((2, 1)))])
        del g["axis0"]
        g["axis0"] = labels_array(names)
    assert _refusal(h5path, "/k", budget) == "its column labels take more than 4 MB."


def test_multiindex_codes_minus_one_and_duplicates(h5path: Path, budget: MemoryBudget) -> None:
    with h5py.File(h5path, "w") as f:
        g = f.create_group("k")
        write_fixed_frame(g, [(["u", "u", ""], np.arange(6.0).reshape(2, 3))])
    plan = _plan(h5path, "/k", budget)
    assert [c.name for c in plan.columns] == ["u", "u (2)", "column (3)"]
    assert [c.sub for c in plan.columns] == [0, 1, 2]
    with h5py.File(h5path, "w") as f:
        g = f.create_group("k")
        write_fixed_frame(g, [(["x"], np.zeros((2, 2)))], columns=["x"])
        del g["axis0"], g["block0_items"]
        g.attrs["axis0_variety"] = fixed_text("multi")
        g.attrs["axis0_nlevels"] = np.int64(2)
        g.attrs["block0_items_variety"] = fixed_text("multi")
        g.attrs["block0_items_nlevels"] = np.int64(2)
        # axis0: ("A", "") ("B", "z"); block0: ("B", "z") ("A", ""), a code -1 is empty
        for prefix, codes0, codes1 in (
            ("axis0", [0, 1], [-1, 0]),
            ("block0_items", [1, 0], [0, -1]),
        ):
            g[f"{prefix}_level0"] = labels_array(["A", "B"])
            g[f"{prefix}_label0"] = np.array(codes0, dtype=np.int8)
            g[f"{prefix}_level1"] = labels_array(["z"])
            g[f"{prefix}_label1"] = np.array(codes1, dtype=np.int8)
    plan = _plan(h5path, "/k", budget)
    assert [(c.name, c.sub) for c in plan.columns] == [(f"A{MULTI_SEP}", 1), (f"B{MULTI_SEP}z", 0)]


def _table_store(path: Path, *, kind_attr: bytes | None, info: bytes | None, cats: int = 3) -> None:
    dtype = np.dtype(
        [("index", "<i8"), ("values_block_0", "<f8", (2,)), ("t", "<i8"), ("cat", "i1")]
    )
    data = np.zeros(4, dtype)
    data["index"] = np.arange(4)
    with h5py.File(path, "w") as f:
        g = f.create_group("k")
        g.attrs["pandas_type"] = fixed_text("frame_table")
        g.attrs["index_cols"] = np.bytes_(b"(lp0\n(I0\nVindex\np1\ntp2\na.")
        if info is not None:
            g.attrs["info"] = np.bytes_(info)
        t = g.create_dataset("table", data=data)
        if kind_attr is not None:
            t.attrs["values_block_0_kind"] = np.bytes_(kind_attr)
        t.attrs["t_dtype"] = fixed_text("datetime64[ns]")
        t.attrs["cat_meta"] = fixed_text("category")
        meta = g.create_group("meta/cat/meta")
        meta.attrs["pandas_type"] = fixed_text("series_table")
        cdt = np.dtype([("index", "<i8"), ("values", "S6")])
        meta.create_dataset("table", data=np.zeros(cats, cdt))


def test_table_format_names_zones_and_categories(h5path: Path, budget: MemoryBudget) -> None:
    _table_store(
        h5path,
        kind_attr=b"(lp0\nVp\np1\naVq\np2\na.",
        info=b"(dp0\nVt\np1\n(dp2\nVtz\np3\nVEurope/Paris\np4\nss.",
    )
    plan = _plan(h5path, "/k", budget)
    assert [(c.name, c.member, c.sub, c.hint, c.tz) for c in plan.columns] == [
        ("p", ("values_block_0",), 0, None, None),
        ("q", ("values_block_0",), 1, None, None),
        ("t", ("t",), None, "datetime64[ns]", "Europe/Paris"),
        ("cat", ("cat",), None, "category", None),
    ]
    assert plan.columns[3].categories == "/k/meta/cat/meta/table"
    assert plan.notes == ()
    # names stored as objects, a pickled info dict naming a zone, too many categories
    _table_store(
        h5path,
        kind_attr=b"cbuiltins\nlist\n(tR.",
        info=b"(dp0\nVt\np1\n(dp2\nVtz\np3\ncdatetime\ntimezone\np4\nss.",
        cats=CATEGORY_LABELS_MAX + 1,
    )
    plan = _plan(h5path, "/k", budget)
    assert [c.name for c in plan.columns[:2]] == ["values_block_0[0]", "values_block_0[1]"]
    assert plan.columns[2].tz is None
    assert plan.columns[2].tz_note
    assert plan.columns[3].categories is None
    names_note = (
        "Columns of values_block_0 are named by position: pandas stored their names as Python "
        "objects."
    )
    categories_note = (
        f"Shown as category codes: {CATEGORY_LABELS_MAX + 1:,} categories (labels are shown for "
        "at most 4,096)."
    )
    assert plan.notes == (ZONE_NOTE, names_note, categories_note)


def test_label_paths_and_plan_table_directly() -> None:
    """The pure planner on hand-built metadata (no file)."""
    s1 = np.dtype("S1")
    children = {
        "axis0": _meta("axis0", (2,), _ctype(s1, "string")),
        "axis1": _meta("axis1", (3,), _ctype(np.dtype("<i8")), kind="integer"),
        "block0_items": _meta("block0_items", (2,), _ctype(s1, "string")),
        "block0_values": _meta("block0_values", (3, 2), _ctype(np.dtype("<f8"), "float")),
    }
    attrs: Mapping[str, object] = {"ndim": 2, "nblocks": 1}
    paths = label_paths("/g", "pandas_frame", attrs, children)
    assert paths == (("/g/axis0", ()), ("/g/block0_items", ()))
    labels = {"/g/axis0": ("b", "a"), "/g/block0_items": ("a", "b")}
    plan = plan_table("/g", "pandas_frame", attrs, children, labels)
    assert [(c.name, c.sub) for c in plan.columns] == [("b", 1), ("a", 0)]
    with pytest.raises(TableRefused, match="was not read"):
        plan_table("/g", "pandas_frame", attrs, children, {})
    hostile: Mapping[str, object] = {"ndim": 2, "nblocks": 1, "axis0_variety": "multi",
                                     "axis0_nlevels": 10**9}  # fmt: skip
    with pytest.raises(TableRefused, match="levels"):
        label_paths("/g", "pandas_frame", hostile, children)
    with pytest.raises(TableRefused, match="unknown table kind"):
        plan_table("/g", "nonsense", attrs, children, labels)  # type: ignore[arg-type]


# ------------------------------------------------------------------------- coordinates
def test_coordinate_names() -> None:
    assert coordinate_names(None) == ()
    assert coordinate_names("") == ()
    assert coordinate_names("time lat  lon\tlat") == ("time", "lat", "lon")
    many = " ".join(f"c{i}" for i in range(40))
    assert len(coordinate_names(many)) == adapters.COORDINATE_NAMES_MAX


@pytest.mark.parametrize(
    ("candidates", "chosen"),
    [
        ([], None),
        ([("lat", {}), ("lon", {})], 0),
        ([("lat", {}), ("t", {"axis": "T"})], 1),
        ([("lat", {}), ("t", {"axis": b"t"})], 1),
        ([("lat", {}), ("t", {"standard_name": "time"})], 1),
        ([("lat", {"units": "degrees_north"}), ("t", {"units": "seconds since 2020-01-01"})], 1),
        ([("x", {"units": "days since 1970-1-1 00:00"}), ("t", {"axis": "T"})], 0),
        ([("lat", {"units": 5}), ("lon", {"standard_name": None})], 0),
    ],
)
def test_choose_row_coordinate(candidates: list[Any], chosen: int | None) -> None:
    assert choose_row_coordinate(candidates) == chosen


def test_a_frame_without_columns_and_odd_names(h5path: Path, budget: MemoryBudget) -> None:
    with h5py.File(h5path, "w") as f:
        write_fixed_frame(f.create_group("none"), [], index=np.arange(3, dtype=np.int64))
        write_fixed_frame(f.create_group("odd"), [(["a\x00b", "é" * 300], np.zeros((2, 2)))])
    plan = _plan(h5path, "/none", budget)
    assert (plan.rows, plan.columns, plan.sources) == (3, (), ())
    plan = _plan(h5path, "/odd", budget)
    assert [c.name for c in plan.columns] == ["a\x00b", "é" * 300]
    handle = open_file(h5path, budget)
    try:
        from tinyh5.core.slicer import ReadRequest

        slicer = Slicer(budget)
        with slicer.read(handle, ReadRequest(table_target("/none"))) as result:
            assert (result.array.shape, result.array.dtype) == ((3,), np.dtype([]))
        with slicer.read(handle, ReadRequest(table_target("/odd"), fields=("a\x00b",))) as res:
            assert res.array["a\x00b"].tolist() == [0.0, 0.0]
    finally:
        handle.close()


def test_hostile_metadata_is_only_ever_refused() -> None:
    """Metadata of unforeseen types never raises anything but ``TableRefused``."""
    s1 = _ctype(np.dtype("S1"), "string")
    odd_children: dict[str, ChildMeta] = {
        "axis0": ChildMeta("axis0", True, (2,), s1, {"shape": "(I1\nI0\ntp0\n."}),
        "table": ChildMeta("table", True, None, _ctype(np.dtype("i8")), {}),
        "meta/x/meta/table": ChildMeta("meta/x/meta/table", True, (5,), None, {}),
    }
    for attrs in (
        {"nblocks": 1.5, "ndim": "2"},
        {"nblocks": True},
        {"nblocks": -1},
        {"nblocks": 1, "axis0_variety": "multi", "axis0_nlevels": "x"},
        {"nblocks": 0, "ndim": 2, "index_cols": "(lp0\n(I0\nI5\ntp1\na."},
    ):
        kinds: tuple[TableKind, ...] = ("pandas_frame", "pandas_series", "pandas_frame_table")
        for kind in kinds:
            with contextlib.suppress(TableRefused):
                label_paths("/g", kind, attrs, odd_children)
            with contextlib.suppress(TableRefused):
                plan_table("/g", kind, attrs, odd_children, {})


# ------------------------------------------------------- name and extent bounds (gate 1)
LABELS_TEXT = "its column labels take more than 4 MB."


def _multicol(m: int, long: str) -> tuple[dict[str, object], dict[str, ChildMeta], dict[str, Any]]:
    """A fixed frame of ``m`` two-level MultiIndex columns whose first level is one ``long``
    value named by every code (a few hundred stored bytes per level value and code)."""
    attrs: dict[str, object] = {"ndim": 2, "nblocks": 1}
    labels: dict[str, Any] = {}
    for prefix in ("axis0", "block0_items"):
        attrs[f"{prefix}_variety"] = "multi"
        attrs[f"{prefix}_nlevels"] = 2
        labels[f"/g/{prefix}_level0"] = (long,)
        labels[f"/g/{prefix}_label0"] = (0,) * m
        labels[f"/g/{prefix}_level1"] = tuple(str(i) for i in range(m))
        labels[f"/g/{prefix}_label1"] = tuple(range(m))
    children = {
        "axis1": _meta("axis1", (3,), _ctype(np.dtype("<i8")), kind="integer"),
        "block0_values": _meta("block0_values", (3, m), _ctype(np.dtype("<f8"), "float")),
    }
    return attrs, children, labels


def test_multiindex_names_are_bounded_before_they_are_joined() -> None:
    """Review finding (gate 1): codes naming one long level value many times would join one
    full copy per column. The joined names' characters are counted first: over
    ``TABLE_LABELS_MAX_BYTES`` the frame is refused, and no name was made."""
    import tracemalloc

    long = "x" * 4_096
    attrs, children, labels = _multicol(500, long)  # about 2.05 M characters: planned
    plan = plan_table("/g", "pandas_frame", attrs, children, labels)
    assert len(plan.columns) == 500
    assert plan.columns[7].name == f"{long}{MULTI_SEP}7"
    attrs, children, labels = _multicol(1_100, long)  # about 4.5 M characters: refused
    tracemalloc.start()
    try:
        with pytest.raises(TableRefused) as info:
            plan_table("/g", "pandas_frame", attrs, children, labels)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert info.value.reason == LABELS_TEXT
    assert peak < 1 * MiB, peak  # the 4.5 MB of joined names were never built


def _get_table(m: int, long: str) -> tuple[dict[str, ChildMeta], bytes]:
    """A table-format ``table`` whose ``values_block_0_kind`` literal names ``m`` columns with
    one ``long`` string and m - 1 memo GETs of it."""
    raw = b"(lp0\nV" + long.encode() + b"\np1\na" + b"g1\na" * (m - 1) + b"."
    dtype = np.dtype([("index", "<i8"), ("values_block_0", "<f8", (m,))])
    table = _meta("table", (4,), _ctype(dtype, "compound"), values_block_0_kind=raw.decode())
    return {"table": table}, raw


def test_names_a_memo_get_repeats_are_bounded() -> None:
    """Review finding (gate 1): a memo GET hands one long name to many columns, and making them
    unique (``u (2)``, ...) would copy it per column. Over ``TABLE_LABELS_MAX_BYTES`` characters
    the frame is refused before a copy is made."""
    import tracemalloc

    long = "A" * 32_000
    children, raw = _get_table(100, long)  # 3.2 M characters: planned, names made unique
    assert len(raw) <= CHILD_ATTR_MAX
    plan = plan_table("/g", "pandas_frame_table", {}, children, {})
    names = [c.name for c in plan.columns]
    assert names[:3] == [long, f"{long} (2)", f"{long} (3)"]
    assert len(set(names)) == 100
    children, raw = _get_table(200, long)  # 6.4 M characters from a 33 KB attribute: refused
    assert len(raw) <= CHILD_ATTR_MAX
    tracemalloc.start()
    try:
        with pytest.raises(TableRefused) as info:
            plan_table("/g", "pandas_frame_table", {}, children, {})
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert info.value.reason == LABELS_TEXT
    assert peak < 2 * MiB, peak  # no per-column copy of the 32,000-character name


def test_a_shape_attribute_cannot_hide_a_label_dataset() -> None:
    """Review finding (gate 1): PyTables' ``shape`` attribute of an empty array must not make a
    large label dataset look empty to the 4 MB and column limits (a read gets the dataspace's
    extent), nor a large categories table look small enough to be read."""
    empty = {"shape": "(I0\ntp0\n."}
    s64 = _ctype(np.dtype("S64"), "string")
    attrs: Mapping[str, object] = {"ndim": 2, "nblocks": 0}
    wide = {"axis0": ChildMeta("axis0", True, (10**7,), s64, empty)}
    with pytest.raises(TableRefused) as info:
        label_paths("/g", "pandas_frame", attrs, wide)
    assert info.value.reason.startswith("the frame has 10,000,000 columns;")
    big = {"axis0": ChildMeta("axis0", True, (90_000,), s64, empty)}  # 5.8 MB of names
    with pytest.raises(TableRefused) as info:
        label_paths("/g", "pandas_frame", attrs, big)
    assert info.value.reason == LABELS_TEXT
    small = {"axis0": ChildMeta("axis0", True, (1,), s64, empty)}  # a real empty placeholder
    assert label_paths("/g", "pandas_frame", attrs, small) == (("/g/axis0", ()),)
    dtype = np.dtype([("index", "<i8"), ("cat", "i1")])
    cats = np.dtype([("index", "<i8"), ("values", "S8")])
    for real, read in (((10**6,), False), ((3,), True)):
        children = {
            "table": _meta("table", (4,), _ctype(dtype, "compound"), cat_meta="category"),
            "meta/cat/meta/table": ChildMeta(
                "meta/cat/meta/table", True, real, _ctype(cats, "compound"), empty
            ),
        }
        paths = label_paths("/g", "pandas_frame_table", {}, children)
        assert paths == ((("/g/meta/cat/meta/table", ("values",)),) if read else ())
