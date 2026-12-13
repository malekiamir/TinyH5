"""Milestone 5b adapter services (contract 4.2.6-4.2.7, 3.6.1, 3.6.4-3.6.5, 5.4, 8.1.2 row
"test_tables_helpers.py, additions to colspec, grid jobs, grid service, describe, badges, codegen,
cells and export jobs").

* ``services.tables``: ``column_ref`` / ``scale_ref`` (sources, names, values-block elements,
  ``None`` only for refused columns, never a NUL path), ``table_label``, ``pandas_snippet``;
* ``colspec.table_column_specs`` / ``table_index_spec`` golden for every pandas key of the ci
  fixture (pandas times in ``us`` and ``ns``, zone text or note, durations, bools, bytes as text,
  categorical labels, ``refused``), ``pytables_notes``, the CF coordinates tooltip line;
* ``grid_jobs.describe_columns`` / ``job_grid_open`` on every table target, tiles, copies and a
  cell against the h5py oracle (``tests/core/table_oracle.py``); NetCDF auxiliary coordinates on
  ``/netcdf_dsg`` (fixed at open, variable-length through ``job_grid_row_labels`` and
  ``GridService.rowLabelsReady``); PyTables notes of ``/native/table``;
* ``io_context.job_inspect``: table targets through the Slicer, pandas groups marked with their
  table kind, a refusal or the uncached memory note; no NUL reaches h5py;
* ``describe`` (Table and Coordinates rows and cards, ``display_path``), ``badges`` (pandas group
  badges), ``codegen`` (the Copy-as-Code text of a target), ``cells`` (the ``"refused"``
  renderer), ``export_jobs`` (CSV of every target equals the oracle; refused columns empty in CSV,
  refused by NPY) and ``export_service.task_label``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest

from tests import guard
from tests.conftest import FixtureStore
from tests.core.table_oracle import OracleTable, oracle_table
from tests.services.plain import assert_plain
from tests.services.test_export_jobs import Rig as ExportRig
from tests.services.test_export_jobs import copy_rows, read_csv, spec_for
from tests.services.test_export_jobs import run as run_export
from tests.services.test_grid_jobs import release_all, tile_request, tiles_of
from tests.services.test_grid_service import Rig as ServiceRig
from tests.services.test_grid_service import make  # noqa: F401 (the GridService rig fixture)
from tinyh5.core import tables as core_tables
from tinyh5.core.adapters import (
    REFUSED_COLUMN_REASON,
    TableColumn,
    TablePlan,
    split_target,
    table_target,
)
from tinyh5.core.budget import MemoryBudget
from tinyh5.core.decimate import Selector
from tinyh5.core.dtypes import describe_dtype, synthetic_compound
from tinyh5.core.errors import (
    BudgetExceededError,
    FileChangedError,
    ObjectNotFoundError,
    TableRefusedError,
    TinyH5Error,
)
from tinyh5.core.nodeinfo import NodeInfo, NodeKind, SourceRef, child_entries, inspect_node
from tinyh5.core.slicer import ReadRequest, Slicer
from tinyh5.core.util import MiB
from tinyh5.services import cells, colspec, describe, tables
from tinyh5.services import grid_jobs as gj
from tinyh5.services import io_context as ioc
from tinyh5.services.badges import BadgeRows, compute_badges, pandas_badge
from tinyh5.services.codegen import snippet_for
from tinyh5.services.colspec import (
    PICKLED_ZONE_NOTE,
    ColumnSpec,
    column_specs,
    coordinates_line,
    element_spec,
    pytables_notes,
    table_column_specs,
    table_index_spec,
)
from tinyh5.services.export_jobs import npy_refusal
from tinyh5.services.export_service import task_label
from tinyh5.services.grid_types import (
    CellRequest,
    CellValue,
    GridOpened,
    RowLabels,
    ScaleSpec,
)
from tinyh5.services.gridgeom import GridSelection, SliceSpec
from tinyh5.services.io_context import IoContext, job_inspect, job_open
from tinyh5.services.plot_types import ColumnRef
from tinyh5.services.requests import Cancelled, CancelToken, Generations
from tinyh5.services.types import Inspected

VIEW = ("grid", 0)
PANDAS = ("pandas_store", "pandas_store.h5")
ZOO = ("zoo", "zoo.h5")

#: (name, kind, type text, time unit) of every column, and the index's, per pandas key (8.1.2).
GOLDEN: dict[
    str,
    tuple[tuple[tuple[str, str, str, str | None], ...], tuple[str, str, str, str | None] | None],
] = {
    "/fixed": (
        (
            ("id", "int", "int64", None),
            ("value", "float", "float64", None),
            ("flag", "bool", "bitfield8", None),
            ("when", "pandas_datetime", "datetime (UTC)", "ns"),
            ("label", "refused", "Python objects", None),
            ("obj", "refused", "Python objects", None),
        ),
        ("index", "int", "int64", None),
    ),
    "/multi": (
        (
            ("a / x", "float", "float64", None),
            ("a / y", "float", "float64", None),
            ("b / x", "float", "float64", None),
            ("b / y", "float", "float64", None),
        ),
        ("index", "int", "int64", None),
    ),
    "/series": ((("half", "float", "float64", None),), ("index", "int", "int64", None)),
    "/table": (
        (
            ("id", "int", "int64", None),
            ("value", "float", "float64", None),
            ("flag", "bool", "bitfield8", None),
            ("when", "pandas_datetime", "datetime (UTC)", "ns"),
            ("label", "text", "string[8] (ascii)", None),
        ),
        ("index", "int", "int64", None),
    ),
    "/variants/blocks_table": (
        (
            ("a", "int", "int64", None),
            ("b", "float", "float64", None),
            ("b2", "float", "float64", None),
            ("c", "float", "float32", None),
            ("t_naive", "pandas_datetime", "datetime (UTC)", "us"),
            ("d", "pandas_timedelta", "timedelta (us)", "us"),
            ("s", "text", "string[4] (ascii)", None),
        ),
        ("index", "pandas_datetime", "datetime (UTC)", "us"),
    ),
    "/variants/cat_table": (
        (("a", "int", "int64", None), ("cat", "enum", "category", None)),
        ("index", "int", "int64", None),
    ),
    "/variants/cat_table/meta/cat/meta": (
        (("values", "text", "string[4] (ascii)", None),),
        ("index", "int", "int64", None),
    ),
    "/variants/empty_fixed": (
        (("i", "float", "float64", None), ("f", "float", "float64", None)),
        None,
    ),
    "/variants/multicol_fixed": (
        (
            ("a / x", "float", "float64", None),
            ("a / y", "int", "int64", None),
            ("b / x", "float", "float64", None),
            ("b / y", "int", "int64", None),
        ),
        ("index", "int", "int64", None),
    ),
    "/variants/multirow_fixed": (
        (("v", "float", "float64", None), ("w", "int", "int64", None)),
        None,
    ),
    "/variants/series_table": ((("x", "float", "float64", None),), ("index", "int", "int64", None)),
    "/variants/strindex_fixed": (
        (("v", "float", "float64", None),),
        ("key", "text", "string[7] (ascii)", None),
    ),
    "/variants/tz_fixed": (
        (
            ("a", "int", "int64", None),
            ("b", "float", "float64", None),
            ("b2", "float", "float64", None),
            ("c", "float", "float32", None),
            ("t_utc", "pandas_datetime", "datetime (UTC)", "us"),
            ("t_naive", "pandas_datetime", "datetime (UTC)", "us"),
            ("d", "pandas_timedelta", "timedelta (us)", "us"),
        ),
        ("index", "pandas_datetime", "datetime (UTC)", "us"),
    ),
}
KEYS = tuple(GOLDEN)


# ---------------------------------------------------------------------------------- helpers
def token() -> CancelToken:
    return CancelToken(Generations(), VIEW, 0)


@pytest.fixture
def budget() -> MemoryBudget:
    return MemoryBudget(512 * MiB)


@pytest.fixture
def ctx(budget: MemoryBudget) -> Iterator[IoContext]:
    context = IoContext(budget)
    yield context
    context.close_all()
    assert budget.used() == 0, budget.snapshot()


@pytest.fixture
def pandas_path(fixtures: FixtureStore) -> Path:
    return fixtures.path(*PANDAS)


@pytest.fixture
def zoo_path(fixtures: FixtureStore) -> Path:
    return fixtures.path(*ZOO)


def opened_ctx(ctx: IoContext, path: Path, file_id: int = 1) -> IoContext:
    job_open(ctx, token(), file_id=file_id, path=str(path))
    return ctx


def grid_open(ctx: IoContext, path: str, file_id: int = 1) -> GridOpened:
    opened = gj.job_grid_open(ctx, token(), view=VIEW, gen=0, file_id=file_id, path=path)
    assert isinstance(opened, GridOpened)
    assert_plain(opened, max_items=None)
    return opened


def oracle(path: Path, group: str) -> OracleTable:
    with guard.allow_direct_reads(), h5py.File(path, "r") as f:
        return oracle_table(f, group)


def is_table_format(plan: TablePlan) -> bool:
    return plan.kind in ("pandas_frame_table", "pandas_series_table")


def spec(
    kind: str = "float",
    *,
    name: str = "x",
    member_path: tuple[str, ...] = (),
    source: SourceRef | None = None,
) -> ColumnSpec:
    dti = describe_dtype(np.dtype("f8"))
    return ColumnSpec(
        index=0,
        name=name,
        member=member_path[0] if member_path else None,
        member_path=member_path,
        kind=kind,  # type: ignore[arg-type]
        dtype=dti,
        type_text=dti.short,
        tooltip="",
        source=source,
    )


# ---------------------------------------------------------------------------- tables.column_ref
def test_column_ref_without_a_source_is_m4s_ref() -> None:
    ref = tables.column_ref("/d", spec(member_path=("a", "b")), 1, (3, 0, 2), Selector.ABS)
    assert ref == ColumnRef("/d", ("a", "b"), 1, (3, 0, 2), Selector.ABS)
    assert ref is not None
    assert ref.name is None
    assert ref.element is None


def test_column_ref_of_sources_names_and_elements() -> None:
    block = SourceRef("/f/block1_values", (), 0, (0, 3))
    ref = tables.column_ref("/f\x00table", spec(name="b2", source=block), 0, (0,))
    assert ref == ColumnRef("/f/block1_values", (), 0, (0, 3))
    assert ref is not None
    assert ref.name == "b2"
    assert ref.element is None
    assert ref.label() == "b2"
    transposed = SourceRef("/f/block0_values", (), 1, (2, 0))
    ref = tables.column_ref("/f\x00table", spec(name="i", source=transposed), 0, (0,))
    assert ref == ColumnRef("/f/block0_values", (), 1, (2, 0))
    assert ref.name == "i"
    element = SourceRef("/t/table", ("values_block_1",), 0, (0,), 1)
    ref = tables.column_ref("/t\x00table", spec(name="b2", source=element), 0, (0,))
    assert ref == ColumnRef("/t/table", ("values_block_1",), 0, (0,), element=1)
    assert ref is not None
    assert ref.name == "b2"
    assert ref.label() == "b2"
    field = SourceRef("/t/table", ("value",), 0, (0,))
    ref = tables.column_ref("/t\x00table", spec(name="value", source=field), 0, (0,))
    assert ref == ColumnRef("/t/table", ("value",))
    assert ref.element is None
    part = tables.column_ref("/t\x00table", spec(name="z", source=field), 0, (0,), Selector.IMAG)
    assert part is not None
    assert part.part is Selector.IMAG


def test_column_ref_is_none_for_refused_and_rowless_columns_and_never_names_a_target() -> None:
    refused = spec("refused", name="label", source=SourceRef("/f/block4_values"))
    assert tables.column_ref("/f\x00table", refused, 0, (0,)) is None
    assert tables.column_ref("/f", spec("refused"), 0, (0,)) is None
    for kind in ("int", "text", "pandas_datetime", "enum", "opaque", "pickled"):
        assert tables.column_ref("/d", spec(kind), 0, (0,)) is not None
    # a target spec without a source is a column of a table without rows (colspec gives it
    # none, gate 2): nothing to plot, and never a ref naming the target
    assert tables.column_ref("/f\x00table", spec(), 0, (0,)) is None
    with pytest.raises(ValueError, match="NUL"):
        ColumnRef("/f\x00table", ("x",))  # rule 65's loud refusal stays in ColumnRef


def test_scale_ref() -> None:
    column = spec()
    raw = ScaleSpec(0, "/netcdf/time", "time", 24, False, column)
    raw_ref = tables.scale_ref(raw)
    assert raw_ref == ColumnRef("/netcdf/time")
    assert raw_ref is not None
    assert raw_ref.name is None
    assert tables.scale_ref(ScaleSpec(1, "/netcdf/nv", "nv", 2, True, None)) is None
    index = ScaleSpec(
        0, "/t\x00index", "index", 9, False, column, source=SourceRef("/t/table", ("index",))
    )
    ref = tables.scale_ref(index)
    assert ref == ColumnRef("/t/table", ("index",))
    assert ref is not None
    assert ref.name == "index"
    assert tables.scale_ref(ScaleSpec(0, "/t\x00index", "index", 9, False, column)) is None
    aux = ScaleSpec(0, "/dsg/time", "time", 50, False, column, auxiliary=True)
    assert tables.scale_ref(aux) == ColumnRef("/dsg/time")


def test_table_label_and_table_texts() -> None:
    def info(kind: str | None, *, shape: tuple[int, ...] | None, cols: int) -> NodeInfo:
        dataset = shape is not None
        return NodeInfo(
            "/k\x00table" if dataset else "/k",
            "k",
            NodeKind.DATASET if dataset else NodeKind.GROUP,
            shape=shape,
            sources=tuple(SourceRef(f"/k/s{i}") for i in range(cols)),
            table_kind=kind,
        )

    assert tables.table_label(info("pandas_frame", shape=(10_000,), cols=6)) == (
        "pandas DataFrame (fixed format) · 10,000 rows × 6 columns"
    )
    assert tables.table_label(info("pandas_frame_table", shape=(1,), cols=1)) == (
        "pandas DataFrame (table format) · 1 row × 1 column"
    )
    assert tables.table_label(info("pandas_series", shape=(1_000,), cols=1)) == (
        "pandas Series (fixed format) · 1,000 rows"
    )
    assert tables.table_label(info("pandas_series_table", shape=(3,), cols=1)) == (
        "pandas Series (table format) · 3 rows"
    )
    assert tables.table_label(info("pandas_frame", shape=None, cols=0)) == (
        "pandas DataFrame (fixed format)"
    )
    assert tables.table_label(info(None, shape=(3,), cols=1)) is None
    assert describe.pytables_text(10_000, ("id",)) == "PyTables table · 10,000 rows · indexed: id"
    assert describe.pytables_text(10_000, ("a", "b")) == (
        "PyTables table · 10,000 rows · indexed: a, b"
    )
    assert describe.pytables_text(5, ()) == "PyTables table · 5 rows · no index"
    assert describe.coordinates_text(("time", "lat", "lon")) == "time, lat, lon"
    assert describe.coordinates_text(("time", "lat"), "time") == (
        "time, lat · rows labelled by time"
    )


def test_pandas_snippet_texts() -> None:
    fixed = tables.pandas_snippet("/d/s.h5", "/fixed", "pandas_frame", (10, 20), ["id", "value"])
    assert fixed == (
        "import pandas as pd\n"
        "df = pd.read_hdf('/d/s.h5', '/fixed')\n"
        "df.iloc[10:20][['id', 'value']]\n"
    )
    table = tables.pandas_snippet("/d/s.h5", "/table", "pandas_frame_table", (10, 20), ["id"])
    assert table == (
        "import pandas as pd\n"
        "df = pd.read_hdf('/d/s.h5', '/table', start=10, stop=20)\n"
        "df[['id']]\n"
    )
    assert tables.pandas_snippet("/d/s.h5", "/table", "pandas_frame_table", (0, 5), None) == (
        "import pandas as pd\ndf = pd.read_hdf('/d/s.h5', '/table', start=0, stop=5)\ndf\n"
    )
    assert tables.pandas_snippet("/d/s.h5", "/fixed", "pandas_frame", None, None) == (
        "import pandas as pd\ndf = pd.read_hdf('/d/s.h5', '/fixed')\ndf\n"
    )
    series = tables.pandas_snippet("/d/s.h5", "/series", "pandas_series", (1, 3), ["half"])
    assert series.endswith("df.iloc[1:3]\n")  # a Series has no columns to select
    quoted = tables.pandas_snippet("/d/it's.h5", "/k", "pandas_frame", None, ["a'b"])
    assert "'/d/it\\'s.h5'" not in quoted
    assert '"/d/it\'s.h5"' in quoted
    assert '["a\'b"]' in quoted


# ---------------------------------------------------------------------------- colspec
def test_coordinates_line_and_convention_name() -> None:
    assert "coordinates" in colspec.CONVENTION_NAMES
    assert coordinates_line(b"time  lat lon") == "CF coordinates: time, lat, lon"
    assert coordinates_line("x x y") == "CF coordinates: x, y"
    assert coordinates_line("") is None
    assert coordinates_line(None) is None
    assert coordinates_line(np.array([b"a\x01b"])) == "CF coordinates: a\\x01b"
    dti = describe_dtype(np.dtype("f4"))
    info = NodeInfo("/v", "v", NodeKind.DATASET, shape=(3,), dtype_info=dti)
    (column,) = column_specs(info, {"coordinates": b"lat lon"}, {})
    assert column.tooltip.split("\n")[-1] == "CF coordinates: lat, lon"
    assert not column.pending  # coordinates never make a column wait
    (waiting,) = column_specs(info, {}, {}, pending=frozenset({"coordinates"}))
    assert not waiting.pending
    assert "CF coordinates" not in waiting.tooltip


def test_pytables_notes_texts() -> None:
    notes = pytables_notes(
        {0: ("id", np.int64(0)), 2: ("name", np.bytes_(b"")), 1: ("energy", np.float32(0.5))},
        {"id": ("medium", 6)},
    )
    assert notes == {
        "id": "PyTables column 0 'id' · default 0\nIndexed (medium index, optimisation level 6)",
        "energy": "PyTables column 1 'energy' · default 0.5",
        "name": "PyTables column 2 'name' · default \"\"",
    }
    assert colspec.pytables_index_kind(4) == "medium"
    assert colspec.pytables_index_kind(1) == "ultralight"
    assert colspec.pytables_index_kind(8, b"full") == "full"
    assert colspec.pytables_index_kind(None) == "unknown"
    assert colspec.pytables_index_kind(3) == "unknown"


@pytest.mark.parametrize("group", KEYS)
def test_table_column_specs_golden(group: str, ctx: IoContext, pandas_path: Path) -> None:
    opened_ctx(ctx, pandas_path)
    handle = ctx.handle(1)
    plan = ctx.slicer.table_plan(handle, group)
    info = ctx.slicer.info(handle, table_target(group))
    labels = gj._category_labels(ctx.slicer, handle, plan, token())
    columns = table_column_specs(plan, info, labels)
    expected_columns, expected_index = GOLDEN[group]
    assert tuple((c.name, c.kind, c.type_text, c.time_unit) for c in columns) == expected_columns
    for i, (column, planned) in enumerate(zip(columns, plan.columns, strict=True)):
        assert column.index == i
        assert column.member == column.name == planned.name
        assert column.member_path == (planned.name,)
        # a table without rows has no source: its blocks are one-value placeholders (gate 2)
        assert column.source == (info.sources[i] if plan.rows else None)
        if not plan.rows:
            assert tables.column_ref(table_target(group), column, 0, (0,)) is None
        if column.kind == "refused":
            assert column.tooltip == REFUSED_COLUMN_REASON
            assert column.type_text == "Python objects"
            continue
        first = column.tooltip.split("\n")[0]
        if planned.member and planned.sub is not None:
            assert first == (
                f"{planned.name} · element {planned.sub} of field {planned.member[0]} of "
                f"{planned.source}"
            )
        elif planned.member:
            assert first == f"{planned.name} · field {planned.member[0]} of {planned.source}"
        elif planned.sub is not None:
            assert first == f"{planned.name} · column {planned.sub} of {planned.source}"
        else:
            assert first == f"{planned.name} · {planned.source}"
    index = plan.index
    if expected_index is None:
        assert index is None or gj._table_index(ctx.slicer, handle, plan) is None
        return
    found = gj._table_index(ctx.slicer, handle, plan)
    assert found is not None
    iinfo, ispec = found
    assert (plan.index_name, ispec.kind, ispec.type_text, ispec.time_unit) == expected_index
    assert ispec.member is None
    assert ispec.member_path == ()
    assert ispec.name == ""
    assert index is not None
    assert ispec.source == colspec._source_of(index)
    assert iinfo.shape == (plan.rows,)


def test_table_specs_zones_categories_and_numbers(ctx: IoContext, pandas_path: Path) -> None:
    opened_ctx(ctx, pandas_path)
    handle = ctx.handle(1)
    tz = grid_open(ctx, table_target("/variants/tz_fixed"))
    by_name = {c.name: c for c in tz.columns}
    assert PICKLED_ZONE_NOTE in by_name["t_utc"].tooltip.split("\n")
    assert "Times in" not in by_name["t_naive"].tooltip
    assert PICKLED_ZONE_NOTE not in by_name["t_naive"].tooltip
    index_column = tz.scales[0].column
    assert index_column is not None
    assert "Times in Europe/Berlin" in index_column.tooltip.split("\n")
    assert index_column.time_note == "pandas datetime64[us], tz Europe/Berlin"
    assert tz.table is not None
    assert PICKLED_ZONE_NOTE in tz.table.notes
    blocks = grid_open(ctx, table_target("/variants/blocks_table"))
    t_naive = {c.name: c for c in blocks.columns}["t_naive"]
    assert t_naive.time_note == "pandas datetime64[us]"  # the zone is not in a pickle here
    assert "pickle" not in t_naive.tooltip
    cat = grid_open(ctx, table_target("/variants/cat_table"))
    column = {c.name: c for c in cat.columns}["cat"]
    assert dict(column.labels or {}) == {0: "low", 1: "mid", 2: "high"}
    assert "pandas categorical with 3 categories" in column.tooltip.split("\n")
    assert dict(cat.table_labels) == {"/variants/cat_table/meta/cat/meta/table": column.labels}
    plan = ctx.slicer.table_plan(handle, "/variants/cat_table")
    info = ctx.slicer.info(handle, table_target("/variants/cat_table"))
    codes = {c.name: c for c in table_column_specs(plan, info, {})}["cat"]
    assert codes.kind == "int"
    assert codes.labels is None
    assert "pandas categorical shown as its codes" in codes.tooltip
    plan = ctx.slicer.table_plan(handle, "/variants/tz_fixed")
    info = ctx.slicer.info(handle, table_target("/variants/tz_fixed"))
    numbers = table_column_specs(plan, info, {}, numbers_for=frozenset({4, 6}))
    assert (numbers[4].kind, numbers[6].kind, numbers[5].kind) == ("int", "int", "pandas_datetime")
    assert numbers[4].time_unit == "us"


def test_values_block_elements_reuse_element_spec(ctx: IoContext, pandas_path: Path) -> None:
    """The kind and time unit of every values-block column are ``element_spec``'s of its array
    member with the hint as ``<member>_dtype`` (4.2.7)."""
    opened_ctx(ctx, pandas_path)
    handle = ctx.handle(1)
    plan = ctx.slicer.table_plan(handle, "/variants/blocks_table")
    info = ctx.slicer.info(handle, table_target("/variants/blocks_table"))
    raw = ctx.slicer.info(handle, "/variants/blocks_table/table")
    raw_specs = {c.member: c for c in column_specs(raw, {}, {})}
    attrs, _ = gj.convention_attrs(handle, raw.path, lambda name: name.endswith("_dtype"))
    for column, planned in zip(table_column_specs(plan, info, {}), plan.columns, strict=True):
        assert planned.member
        assert planned.sub is not None
        direct = element_spec(raw_specs[planned.member[0]], planned.sub, attrs)
        assert direct is not None
        assert (column.kind, column.time_unit) == (direct.kind, direct.time_unit)


def test_table_specs_refuse_what_is_not_the_plans_compound() -> None:
    plan = TablePlan(
        "/k",
        "pandas_frame",
        2,
        (TableColumn("a", "/k/block0_values", (), 0, None, None, False, None, None),),
        None,
        "index",
        (),
        ("/k/block0_values",),
    )
    plain = NodeInfo(
        "/k\x00table", "k", NodeKind.DATASET, shape=(2,), dtype_info=describe_dtype(np.dtype("f8"))
    )
    with pytest.raises(ValueError, match="compound"):
        table_column_specs(plan, plain, {})
    other = synthetic_compound(["b"], [describe_dtype(np.dtype("f8"))])
    mismatch = NodeInfo("/k\x00table", "k", NodeKind.DATASET, shape=(2,), dtype_info=other)
    with pytest.raises(ValueError, match="no member 'a'"):
        table_column_specs(plan, mismatch, {})
    assert table_index_spec(plan, plain) is None  # no index: row numbers


# ---------------------------------------------------------------------------- describe_columns
@pytest.mark.parametrize("group", KEYS)
def test_every_target_opens_from_its_plan(
    group: str, ctx: IoContext, pandas_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    opened_ctx(ctx, pandas_path)
    seen = spy_names(monkeypatch)
    handle = ctx.handle(1)
    target = table_target(group)
    opened = grid_open(ctx, target)
    plan = ctx.slicer.table_plan(handle, group)
    assert opened.table == plan
    assert opened.path == target
    assert opened.info.path == target
    assert opened.info.table_kind == plan.kind
    assert opened.attrs == ()
    assert opened.pending == ()
    assert opened.adapter is None
    assert opened.geometry.kind == "record"
    assert opened.spec.row_dim == 0
    assert [c.name for c in opened.columns] == [c.name for c in plan.columns]
    # every column has its source, except in a table without rows (gate 2, cross test f)
    assert all((c.source is not None) == (plan.rows > 0) for c in opened.columns)
    if GOLDEN[group][1] is None:
        assert opened.scales == ()
    else:
        (scale,) = opened.scales
        assert (scale.dim, scale.name, scale.length, scale.phantom) == (
            0,
            plan.index_name,
            plan.rows,
            False,
        )
        assert scale.source == opened.info.index_source
        assert not scale.auxiliary
        index = plan.index
        assert index is not None
        assert scale.path == (
            table_target(group, "index") if is_table_format(plan) else index.source
        )
    assert opened.nbytes > 0
    for column in opened.columns:  # rule 65: never a NUL path; None for refused columns and
        ref = tables.column_ref(target, column, 0, (0,))  # those of a table without rows
        if column.kind == "refused" or plan.rows == 0:
            assert ref is None
            continue
        assert ref is not None
        assert "\x00" not in ref.path
        assert ref.name == column.name
        assert column.source is not None
        assert ref.path == column.source.path
        if column.source.member and column.source.sub is not None:
            assert ref.element == column.source.sub
            assert ref.member == column.source.member
        else:
            assert ref.element is None
    assert_no_nul(seen)
    for scale in opened.scales:
        ref = tables.scale_ref(scale)
        assert ref is not None
        assert "\x00" not in ref.path
        assert ref.name == scale.name


def test_the_index_part_and_refused_targets(
    ctx: IoContext, pandas_path: Path, tmp_path: Path
) -> None:
    opened_ctx(ctx, pandas_path)
    index = grid_open(ctx, table_target("/variants/blocks_table", "index"))
    (column,) = index.columns
    assert column.kind == "pandas_datetime"
    assert column.member is None
    assert index.scales == ()
    with pytest.raises(TinyH5Error):
        grid_open(ctx, table_target("/fixed", "index"))  # a fixed frame has no index part
    path = tmp_path / "refused.h5"
    with h5py.File(path, "w") as f:
        f.create_group("frame").attrs["pandas_type"] = np.bytes_(b"frame")
        f.create_dataset("plain", data=np.arange(3))
    opened_ctx(ctx, path, file_id=2)
    with pytest.raises(TableRefusedError) as caught:
        grid_open(ctx, table_target("/frame"), file_id=2)
    assert caught.value.reason == "nblocks is missing."
    assert "\x00" not in str(caught.value)
    with pytest.raises(TableRefusedError):
        grid_open(ctx, table_target("/plain"), file_id=2)


# ---------------------------------------------------------------------------- tiles and cells
@pytest.mark.parametrize("group", KEYS)
def test_target_tiles_equal_the_oracle(
    group: str, ctx: IoContext, pandas_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    opened_ctx(ctx, pandas_path)
    seen = spy_names(monkeypatch)
    opened = grid_open(ctx, table_target(group))
    expected = oracle(pandas_path, group)
    rows = opened.spec.shape[0]
    assert rows == expected.rows
    ncols = len(opened.columns)
    tiles = tiles_of(ctx, tile_request(opened, (0, rows), (0, ncols)))
    got: dict[str, list[np.ndarray[Any, Any]]] = {}
    try:
        for tile in tiles:
            assert tile.kind == "record"
            c0, _ = tile.cols
            for i, leaf in enumerate(tile.leaves):
                column = opened.columns[c0 + i]
                assert leaf == (column.name,)
                got.setdefault(column.name, []).append(np.array(tile.column(i)))
        for column in opened.columns:
            values = expected.columns[column.name]
            parts = got.get(column.name, [])
            if column.kind == "refused":
                assert values is None  # never read: zero-byte placeholders
                assert all(p.dtype.itemsize == 0 for p in parts)
                continue
            assert values is not None
            joined = np.concatenate(parts) if parts else np.zeros(0, values.dtype)
            np.testing.assert_array_equal(joined, values, err_msg=f"{group} {column.name}")
    finally:
        release_all(tiles)
    for scale in opened.scales:  # the index read through its read path equals the oracle's
        with ctx.slicer.read(ctx.handle(1), ReadRequest(scale.path)) as result:
            assert expected.index is not None
            np.testing.assert_array_equal(result.array, expected.index)
    assert_no_nul(seen)


def test_a_cell_of_a_target(ctx: IoContext, pandas_path: Path) -> None:
    opened_ctx(ctx, pandas_path)
    target = table_target("/variants/blocks_table")
    grid_open(ctx, target)
    expected = oracle(pandas_path, "/variants/blocks_table")
    request = CellRequest(VIEW, 0, 1, target, (7,), "b2", ("b2",), "b2", 8)
    value = gj.job_grid_cell(ctx, token(), request=request)
    assert isinstance(value, CellValue)
    try:
        values = expected.columns["b2"]
        assert values is not None
        assert value.text == describe.format_value(values[7], None, max_chars=1_000)
    finally:
        value.release()


# ---------------------------------------------------------------------------- copy and export
@pytest.fixture
def export_rig(budget: MemoryBudget, tmp_path: Path) -> Iterator[ExportRig]:
    out = ExportRig(budget, tmp_path, IoContext(budget), Slicer(budget))
    try:
        yield out
    finally:
        out.ctx.close_all()
        out.slicer.close()
        for handle in out.handles.values():
            handle.close()
    assert budget.used() == 0


def expected_csv(path: Path, group: str, opened: GridOpened, row_label: str) -> list[list[str]]:
    """The CSV of a whole table from the h5py oracle's values, written with the grid's
    canonical texts (``cells.copy_texts``): refused columns empty, the index as row labels."""
    table = oracle(path, group)
    columns: list[list[str]] = []
    for column in opened.columns:
        values = table.columns[column.name]
        if values is None:
            columns.append([""] * table.rows)
        else:
            columns.append(cells.copy_texts(np.asarray(values), column, pace=False))
    if opened.scales and table.index is not None:
        scale_column = opened.scales[0].column
        assert scale_column is not None
        labels = cells.copy_texts(np.asarray(table.index), scale_column, pace=False)
    else:
        labels = [str(r) for r in range(table.rows)]
    header = [row_label, *[c.name for c in opened.columns]]
    return [header, *([labels[r], *(c[r] for c in columns)] for r in range(table.rows))]


@pytest.mark.parametrize("group", KEYS)
def test_csv_of_every_target_equals_the_oracle_and_copy(
    group: str,
    export_rig: ExportRig,
    pandas_path: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = spy_names(monkeypatch)
    target = table_target(group)
    opened = export_rig.grid(pandas_path, target)
    row_label = opened.scales[0].name if opened.scales else "row"
    out = tmp_path / "table.csv"
    spec = spec_for(opened, out, row_label=row_label)
    _, done = run_export(export_rig, pandas_path, spec)
    try:
        got = read_csv(out)
        assert got == expected_csv(pandas_path, group, opened, row_label)
        assert done.rows == opened.spec.shape[0]
        if opened.spec.shape[0]:
            rows = (0, min(40, opened.spec.shape[0]))
            short = spec_for(opened, tmp_path / "copy.csv", row_label=row_label, rows=rows)
            copied = copy_rows(export_rig, pandas_path, opened, short)
            assert copied == got[: len(copied)]
        assert_no_nul(seen)
    finally:
        out.unlink(missing_ok=True)


def test_npy_of_targets(export_rig: ExportRig, pandas_path: Path, tmp_path: Path) -> None:
    fixed = export_rig.grid(pandas_path, table_target("/fixed"))
    assert npy_refusal(fixed.columns) == (
        "NPY cannot hold pandas Python objects (pickles) ('label'); export as CSV or hide that "
        "column."
    )
    out = tmp_path / "fixed.npy"
    with pytest.raises(TinyH5Error, match="pickles"):
        run_export(export_rig, pandas_path, spec_for(fixed, out, fmt="npy"))
    assert not out.exists()
    tz = export_rig.grid(pandas_path, table_target("/variants/tz_fixed"))
    assert npy_refusal(tz.columns) is None
    out = tmp_path / "tz.npy"
    for all_dims in (False, True):  # all dimensions of a target are the grid's
        run_export(export_rig, pandas_path, spec_for(tz, out, fmt="npy", all_dims=all_dims))
        array = np.load(out, allow_pickle=False)
        expected = oracle(pandas_path, "/variants/tz_fixed")
        assert array.dtype.names == tuple(c.name for c in tz.columns)
        for name in array.dtype.names:
            values = expected.columns[name]
            assert values is not None
            np.testing.assert_array_equal(array[name], values)
        out.unlink()


def test_export_messages_name_the_group(export_rig: ExportRig, pandas_path: Path) -> None:
    opened = export_rig.grid(pandas_path, table_target("/fixed"))
    spec = spec_for(opened, export_rig.tmp / "x.csv")
    wrong = SliceSpec.default((5,), compound=True)
    with pytest.raises(FileChangedError) as caught:
        run_export(export_rig, pandas_path, replace(spec, slice_spec=wrong))
    error = caught.value
    assert "\x00" not in str(error)
    assert "\x00" not in error.detail
    assert "'/fixed' in 'pandas_store.h5'" in str(error)


def test_export_task_labels_name_the_group() -> None:
    assert task_label("/fixed\x00table", "csv") == "Exporting '/fixed' to CSV"
    assert task_label("/t\x00index", "npy") == "Exporting '/t' to NPY"
    assert task_label("fixed", "csv") == "Exporting 'fixed' to CSV"
    assert task_label("a\x01b", "csv") == "Exporting 'a\\x01b' to CSV"


# ---------------------------------------------------------------------------- row labels
def test_auxiliary_coordinates_label_the_rows(ctx: IoContext, zoo_path: Path) -> None:
    opened_ctx(ctx, zoo_path)
    temperature = grid_open(ctx, "/netcdf_dsg/temperature")
    (scale,) = temperature.scales
    assert (scale.dim, scale.path, scale.name, scale.auxiliary, scale.phantom) == (
        0,
        "/netcdf_dsg/time",
        "time",
        True,
        False,
    )
    assert scale.column is not None
    assert scale.column.kind == "cf_time"
    assert scale.column.tooltip.split("\n")[0] == ("Row labels from the auxiliary coordinate time")
    assert temperature.adapter == describe.AdapterFacts(
        coordinates=("time", "lat", "lon"), row_coordinate="time"
    )
    assert "CF coordinates: time, lat, lon" in temperature.columns[0].tooltip.split("\n")
    assert ("/netcdf_dsg/time", "units", np.bytes_(b"seconds since 2020-01-01")) in [
        (p, n, v) for p, n, v in temperature.attrs
    ]
    ref = tables.scale_ref(scale)
    assert ref == ColumnRef("/netcdf_dsg/time")
    pressure = grid_open(ctx, "/netcdf_dsg/pressure")  # variable-length: read by the worker
    assert [(s.name, s.phantom, s.auxiliary) for s in pressure.scales] == [("obs", True, False)]
    assert dict(pressure.pending)["/netcdf_dsg/pressure"] == ("coordinates",)
    assert pressure.adapter is None
    assert not pressure.columns[0].pending
    labels = gj.job_grid_row_labels(
        ctx,
        token(),
        view=VIEW,
        gen=3,
        file_id=1,
        path="/netcdf_dsg/pressure",
        coordinates="lat lon",
    )
    assert isinstance(labels, RowLabels)
    assert_plain(labels, max_items=None)
    assert (labels.view, labels.gen, labels.path, labels.coordinates) == (
        VIEW,
        3,
        "/netcdf_dsg/pressure",
        ("lat", "lon"),
    )
    assert labels.scale is not None
    assert (labels.scale.dim, labels.scale.path, labels.scale.name, labels.scale.auxiliary) == (
        0,
        "/netcdf_dsg/lat",
        "lat",
        True,
    )
    none = gj.job_grid_row_labels(
        ctx, token(), view=VIEW, gen=0, file_id=1, path="/netcdf/temperature", coordinates="a b"
    )
    assert none.scale is None
    assert none.coordinates == ("a", "b")
    missing = gj.job_grid_row_labels(
        ctx, token(), view=VIEW, gen=0, file_id=1, path="/netcdf_dsg/pressure", coordinates="zz"
    )
    assert missing.scale is None
    assert missing.coordinates == ("zz",)


def test_coordinates_resolve_in_ancestors_and_need_the_rows_length(
    ctx: IoContext, tmp_path: Path
) -> None:
    path = tmp_path / "coords.h5"
    with h5py.File(path, "w") as f:
        f["/top_time"] = np.arange(4.0)
        f["/top_time"].attrs["axis"] = np.bytes_(b"T")
        f["/g/short"] = np.arange(3.0)
        f["/g/h/plain"] = np.arange(4.0)
        f["/g/h/var"] = np.arange(4.0)
        f["/g/h/var"].attrs["coordinates"] = np.bytes_(b"short plain top_time /g/h/plain")
        f["/g/h/two"] = np.zeros((4, 2))
        f["/g/h/two"].attrs["coordinates"] = np.bytes_(b"plain")
        f["/g/h/three"] = np.zeros((4, 2, 2))
        f["/g/h/three"].attrs["coordinates"] = np.bytes_(b"plain")
    opened_ctx(ctx, path)
    var = grid_open(ctx, "/g/h/var")
    (scale,) = var.scales
    assert (scale.path, scale.name) == ("/top_time", "top_time")  # time-like (axis T) first
    assert var.adapter is not None
    assert var.adapter.coordinates == (
        "short",
        "plain",
        "top_time",
        "/g/h/plain",
    )
    two = grid_open(ctx, "/g/h/two")
    assert [(s.dim, s.path, s.auxiliary) for s in two.scales] == [(0, "/g/h/plain", True)]
    three = grid_open(ctx, "/g/h/three")
    assert three.scales == ()  # only 1-D and 2-D variables
    assert gj._coordinate_paths("/g/h/var", "x") == [
        ("/g/h/x", "/g/h"),
        ("/g/x", "/g"),
        ("/x", "/"),
    ]
    assert gj._coordinate_paths("/v", "/abs/x") == [("/abs/x", "/")]
    assert gj._coordinate_paths("/v", "a\x00b") == []
    deep = "/" + "/".join(f"g{i}" for i in range(200)) + "/v"
    assert len(gj._coordinate_paths(deep, "x")) == gj._COORDINATE_LEVELS


def test_coordinates_never_follow_external_or_soft_links(ctx: IoContext, tmp_path: Path) -> None:
    """A coordinate reached through an external link (as the name, or on the way to it) or a
    soft link is never followed, even when the other file holds a matching dataset."""
    other = tmp_path / "other.h5"
    with h5py.File(other, "w") as f:
        f["/lat"] = np.arange(4.0)
        f["/sub/lat"] = np.arange(4.0)
    path = tmp_path / "links.h5"
    with h5py.File(path, "w") as f:
        f["/v"] = np.arange(4.0)
        f["/v"].attrs["coordinates"] = np.bytes_(b"lat ext/lat soft /ext/lat")
        f["/lat"] = h5py.ExternalLink(str(other), "/lat")
        f["/ext"] = h5py.ExternalLink(str(other), "/sub")
        f["/hard"] = np.arange(4.0)
        f["/soft"] = h5py.SoftLink("/hard")
    opened_ctx(ctx, path)
    handle = ctx.handle(1)
    assert gj._local_node(ctx.slicer, handle, "/lat") is None
    assert gj._local_node(ctx.slicer, handle, "/ext/lat", trusted="/") is None
    assert gj._local_node(ctx.slicer, handle, "/soft") is None
    hard = gj._local_node(ctx.slicer, handle, "/hard")
    assert hard is not None
    assert hard.is_dataset
    assert gj._local_node(ctx.slicer, handle, "/") is None
    assert gj._local_node(ctx.slicer, handle, "/hard", trusted="/h") is None
    v = grid_open(ctx, "/v")
    assert v.scales == ()
    assert v.adapter is not None
    assert v.adapter.coordinates == ("lat", "ext/lat", "soft", "/ext/lat")


def _self_linked_chain(path: Path, names: int, *, depth: int = 64) -> str:
    """``depth`` nested groups, each holding a hard link ``a`` back to itself, and a variable at
    the bottom whose ``coordinates`` lists ``names`` names of 63 components (``a/`` × 62 and a
    last name that is not there): each resolves link after link and fails only at its end, in
    each of the 64 groups above the variable (review finding 2). Returns the variable's path."""
    with h5py.File(path, "w") as f:
        g: Any = f
        for i in range(depth):
            g = g.create_group(f"d{i}")
            g["a"] = g
        v = g.create_dataset("v", data=np.arange(4.0))
        words = " ".join(("a/" * 62) + "x" + chr(65 + k) for k in range(names))
        v.attrs["coordinates"] = np.bytes_(words.encode())
        f["/lat"] = np.arange(4.0)
        return str(v.name)


def test_a_crafted_coordinate_lookup_is_bounded(
    ctx: IoContext, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review finding 2 (gate 2): names that resolve link after link through hard links back to
    their own group made one grid open cost 32,256 ``inspect_node`` calls (2.2 s for 8 names)
    and the row labels of 31 names 124,992 (8.4 s) on the I/O thread. Every name, group and
    link of one lookup now shares :data:`grid_jobs._COORDINATE_CHECKS_MAX` checks; the names
    are still listed, and a real coordinate listed first still labels the rows."""
    var = _self_linked_chain(tmp_path / "chain.h5", 8)
    opened_ctx(ctx, tmp_path / "chain.h5")
    calls = [0]
    real = inspect_node

    def counting(*args: Any, **kwargs: Any) -> Any:
        calls[0] += 1
        return real(*args, **kwargs)

    monkeypatch.setattr(gj, "inspect_node", counting)  # grid_jobs' own import of it
    monkeypatch.setattr(gj, "_COORDINATE_LOOKUP_MS", 60_000.0)  # the count bound alone
    opened = grid_open(ctx, var)
    assert 0 < calls[0] <= gj._COORDINATE_CHECKS_MAX
    assert opened.adapter is not None
    assert len(opened.adapter.coordinates) == 8
    assert opened.scales == ()
    hostile = " ".join(("a/" * 62) + "x" + chr(65 + k) for k in range(31))
    for coordinates, scale in ((hostile, None), (f"/lat {hostile}", "/lat")):
        calls[0] = 0
        labels = gj.job_grid_row_labels(
            ctx, token(), view=VIEW, gen=0, file_id=1, path=var, coordinates=coordinates
        )
        assert 0 < calls[0] <= gj._COORDINATE_CHECKS_MAX + 1, coordinates[:8]
        assert (labels.scale and labels.scale.path) == scale
    cancelled = token()
    checks = gj._Checks(cancelled)
    cancelled.cancel()

    def spend_a_round() -> None:
        for _ in range(gj._COORDINATE_CHECKS_PER_TOKEN):
            checks.spend()

    with pytest.raises(Cancelled):  # the lookup sees a cancel within a few checks
        spend_a_round()


def test_a_coordinate_lookup_ends_after_its_time(
    ctx: IoContext, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Below a variable thousands of groups deep every check costs about a millisecond, so a
    lookup also ends after :data:`grid_jobs._COORDINATE_LOOKUP_MS`: with no time at all only
    the first group is tried (the root's ``/x`` is then not found from ``/g/h/var``)."""
    path = tmp_path / "coords.h5"
    with h5py.File(path, "w") as f:
        f["/x"] = np.arange(4.0)
        f["/g/h/var"] = np.arange(4.0)
        f["/g/h/var"].attrs["coordinates"] = np.bytes_(b"x")
    opened_ctx(ctx, path)
    assert [s.path for s in grid_open(ctx, "/g/h/var").scales] == ["/x"]
    monkeypatch.setattr(gj, "_COORDINATE_LOOKUP_MS", 0.0)
    assert grid_open(ctx, "/g/h/var").scales == ()


def test_row_labels_reach_the_service(request: pytest.FixtureRequest, zoo_path: Path) -> None:
    factory: Callable[..., ServiceRig] = request.getfixturevalue("make")
    rig = factory()
    got: list[RowLabels] = []
    rig.grid.rowLabelsReady.connect(got.append)
    file_id = rig.open(zoo_path)
    opened = rig.opened(file_id, "/netcdf_dsg/pressure")
    rig.grid.request_conventions(VIEW, opened.gen, file_id, opened.pending)
    rig.worker.run_pending()
    assert rig.of("conventionsReady")
    assert not got  # the row labels job is on the I/O thread
    rig.run()
    (labels,) = got
    assert labels.gen == opened.gen
    assert labels.path == "/netcdf_dsg/pressure"
    assert labels.scale is not None
    assert labels.scale.path == "/netcdf_dsg/lat"
    # a stale generation's job is dropped
    other = rig.opened(file_id, "/netcdf_dsg/pressure")
    rig.grid.request_conventions(VIEW, other.gen, file_id, other.pending)
    rig.worker.run_pending()
    rig.grid.bump(VIEW)
    rig.run()
    assert len(got) == 1
    # gate 3, review finding 5: the view's owner asks again for its new generation
    gen = rig.grid.bump(VIEW)
    rig.grid.request_row_labels(VIEW, gen - 1, file_id, "/netcdf_dsg/pressure", "lat lon")
    rig.grid.request_row_labels(VIEW, gen, file_id, "/netcdf_dsg/temperature", "lat lon")
    rig.grid.request_row_labels(VIEW, gen, file_id, "/netcdf_dsg/pressure", "")
    rig.run()
    assert len(got) == 1  # a stale generation, another dataset, no text: nothing asked
    rig.grid.request_row_labels(VIEW, gen, file_id, "/netcdf_dsg/pressure", "lat lon")
    rig.run()
    assert len(got) == 2
    assert (got[-1].gen, got[-1].path) == (gen, "/netcdf_dsg/pressure")
    assert got[-1].scale == labels.scale
    # conventions asked again after a bump (a dimension change) still lead to row labels: the
    # bump keeps the view's dataset under its new generation
    gen = rig.grid.bump(VIEW)
    rig.grid.request_conventions(VIEW, gen, file_id, other.pending)
    rig.worker.run_pending()
    rig.run()
    assert len(got) == 3
    assert (got[-1].gen, got[-1].path) == (gen, "/netcdf_dsg/pressure")


# ---------------------------------------------------------------------------- PyTables
def test_pytables_notes_of_native_table(ctx: IoContext, pandas_path: Path) -> None:
    opened_ctx(ctx, pandas_path)
    native = grid_open(ctx, "/native/table")
    adapter = native.adapter
    assert adapter is not None
    assert (adapter.pytables_rows, adapter.indexed, adapter.coordinates) == (10_000, ("id",), ())
    notes = dict(adapter.column_notes)
    assert notes["id"] == (
        "PyTables column 0 'id' · default 0\nIndexed (medium index, optimisation level 6)"
    )
    rebuilt = colspec.with_notes(column_specs(native.info, {"CLASS": b"TABLE"}, {}), notes)
    assert [c.tooltip for c in rebuilt] == [c.tooltip for c in native.columns]
    assert colspec.with_notes(rebuilt, notes) == rebuilt  # applied once
    by_member = {c.member: c for c in native.columns}
    tooltip = by_member["id"].tooltip.split("\n")
    assert "PyTables column 0 'id' · default 0" in tooltip
    assert "Indexed (medium index, optimisation level 6)" in tooltip
    assert "PyTables column 1 'energy' · default 0.0" in by_member["energy"].tooltip
    assert "Indexed" not in by_member["energy"].tooltip
    assert "PyTables column 2 'name' · default \"\"" in by_member["name"].tooltip
    rows = describe.overview_rows(native.info, budget_total=512 * MiB, adapter=native.adapter)
    table_row = next(r for r in rows if r.label == "Table")
    assert table_row.value == "PyTables table · 10,000 rows · indexed: id"
    raw = grid_open(ctx, "/table/table")  # pandas writes PyTables tables too
    assert raw.adapter is not None
    assert "id" in raw.adapter.indexed
    plain = grid_open(ctx, "/table/table")
    assert plain.columns[0].tooltip.count("PyTables column") == 1


# ---------------------------------------------------------------------------- inspect
def spy_names(monkeypatch: pytest.MonkeyPatch) -> list[bytes | str]:
    """Record every name the HDF5 openers h5py offers see (``h5o``, ``h5g``, ``h5d``, ``h5a``
    opens by name, ``h5l.exists``)."""
    seen: list[bytes | str] = []
    for module_name, fn in (
        ("h5o", "open"),
        ("h5g", "open"),
        ("h5d", "open"),
        ("h5a", "open"),
        ("h5l", "LinkProxy"),
    ):
        module = getattr(h5py, module_name)
        real = getattr(module, fn, None)
        if real is None or fn == "LinkProxy":
            continue

        def wrapper(*args: Any, _real: Any = real, **kwargs: Any) -> Any:
            seen.extend(a for a in args if isinstance(a, (bytes, str)))
            seen.extend(v for v in kwargs.values() if isinstance(v, (bytes, str)))
            return _real(*args, **kwargs)

        monkeypatch.setattr(module, fn, wrapper)
    return seen


def assert_no_nul(seen: list[bytes | str]) -> None:
    """No name holding a NUL reached h5py (rule 64)."""
    assert seen, "the spy saw no HDF5 open by name"
    for name in seen:
        assert (b"\x00" not in name) if isinstance(name, bytes) else ("\x00" not in name), name


def inspect(ctx: IoContext, path: str, file_id: int = 1) -> Inspected:
    out = job_inspect(ctx, token(), token_id=1, view=VIEW, file_id=file_id, path=path)
    assert isinstance(out, Inspected)
    assert_plain(out, max_items=None)
    return out


@pytest.mark.parametrize("group", KEYS)
def test_inspect_marks_pandas_groups(
    group: str, ctx: IoContext, pandas_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    opened_ctx(ctx, pandas_path)
    seen = spy_names(monkeypatch)
    info = inspect(ctx, group).info
    plan = ctx.slicer.table_plan(ctx.handle(1), group)
    assert info.is_group
    assert info.table_kind == plan.kind
    assert info.table_notes == plan.notes
    target = inspect(ctx, table_target(group)).info
    assert target.is_dataset
    assert target.path == table_target(group)
    assert target.sources
    assert target.table_kind == plan.kind
    assert_no_nul(seen)


def test_inspect_of_groups_that_are_not_tables(
    ctx: IoContext, pandas_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    opened_ctx(ctx, pandas_path)
    native = inspect(ctx, "/native").info
    assert native.table_kind is None
    assert native.table_notes == ()
    path = tmp_path / "keys.h5"
    with h5py.File(path, "w") as f:
        f.create_group("broken").attrs["pandas_type"] = np.bytes_(b"frame")
        f.create_group("other").attrs["pandas_type"] = np.bytes_(b"wide")  # another storer
    opened_ctx(ctx, path, file_id=2)
    broken = inspect(ctx, "/broken", 2).info
    assert broken.table_kind is None
    assert broken.table_notes == ("Shown as raw HDF5: nblocks is missing.",)
    other = inspect(ctx, "/other", 2).info
    assert other.table_kind is None
    assert other.table_notes == ()
    # labels that do not fit now: the memory note, never cached (planned again next time)
    real = ctx.slicer.info
    calls: list[str] = []

    def tight(handle: Any, p: str) -> NodeInfo:
        if split_target(p) is not None:
            calls.append(p)
            raise BudgetExceededError(10 * MiB, 1, account="read_scratch")
        return real(handle, p)

    monkeypatch.setattr(ctx.slicer, "info", tight)
    for _ in range(2):
        info = inspect(ctx, "/fixed").info
        assert info.table_kind is None
        assert info.table_notes == (
            "Shown as raw HDF5: its column labels do not fit in memory now.",
        )
    assert len(calls) == 2

    def odd(handle: Any, p: str) -> NodeInfo:
        if split_target(p) is not None:
            raise ObjectNotFoundError(p, detail="damaged")
        return real(handle, p)

    monkeypatch.setattr(ctx.slicer, "info", odd)
    info = inspect(ctx, "/fixed").info
    assert len(info.table_notes) == 1
    assert info.table_notes[0].startswith("Shown as raw HDF5: its metadata could not be read (")

    def changed(handle: Any, p: str) -> NodeInfo:
        if split_target(p) is not None:
            raise FileChangedError(str(pandas_path))
        return real(handle, p)

    monkeypatch.setattr(ctx.slicer, "info", changed)
    with pytest.raises(FileChangedError):
        inspect(ctx, "/fixed")
    monkeypatch.setattr(ctx.slicer, "info", real)
    assert inspect(ctx, "/fixed").info.table_kind == "pandas_frame"


def test_labels_that_do_not_fit_give_the_memory_note(
    ctx: IoContext, pandas_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The real plan's label reservation refused (``BudgetExceededError`` in
    ``core.tables``): the group gets the memory note, the Slicer caches nothing, and the next
    inspect plans again (3.6.1)."""
    opened_ctx(ctx, pandas_path)
    monkeypatch.setattr(core_tables, "_labels_python_bytes", lambda *_a, **_k: 1 << 40)
    info = inspect(ctx, "/fixed").info
    assert info.table_kind is None
    assert info.table_notes == (ioc.TABLE_MEMORY_NOTE,)
    with pytest.raises(BudgetExceededError):
        grid_open(ctx, table_target("/fixed"))  # the grid offers the raise
    monkeypatch.undo()
    assert inspect(ctx, "/fixed").info.table_kind == "pandas_frame"


# ---------------------------------------------------------------------------- describe
def plan_and_info(ctx: IoContext, group: str) -> tuple[TablePlan, NodeInfo, NodeInfo]:
    handle = ctx.handle(1)
    plan = ctx.slicer.table_plan(handle, group)
    target = ctx.slicer.info(handle, table_target(group))
    return plan, target, inspect(ctx, group).info


def test_display_path() -> None:
    assert describe.display_path("/a/b\x00table") == "/a/b"
    assert describe.display_path("/a\x00index") == "/a"
    assert describe.display_path("/a/b") == "/a/b"
    assert describe.display_path("/a\x00other") == "/a\x00other"  # not a target: unchanged


def test_overview_and_summary_of_tables(ctx: IoContext, pandas_path: Path) -> None:
    opened_ctx(ctx, pandas_path)
    plan, target, group = plan_and_info(ctx, "/variants/tz_fixed")
    rows = describe.overview_rows(group, budget_total=512 * MiB, table=plan)
    table_row = next(r for r in rows if r.label == "Table")
    assert table_row.value == "pandas DataFrame (fixed format) · 1,000 rows × 7 columns"
    assert table_row.hint == PICKLED_ZONE_NOTE
    rows = describe.overview_rows(target, budget_total=512 * MiB)
    assert rows[0].value == "/variants/tz_fixed"
    assert next(r for r in rows if r.label == "Table").value == table_row.value
    assert all("\x00" not in r.value and (r.link is None or "\x00" not in r.link) for r in rows)
    cards = describe.summary_cards(group, None, table=plan)
    card = cards[0]
    assert (card.title, card.key) == ("Table", describe.CARD_TABLE)
    assert [(r.label, r.value) for r in card.rows] == [
        ("Table", "pandas DataFrame (fixed format) · 1,000 rows × 7 columns"),
        ("Index", "index (time, Europe/Berlin)"),
        (
            "Stored in",
            (
                "7 datasets: /variants/tz_fixed/block0_values, "
                "/variants/tz_fixed/block1_values, /variants/tz_fixed/block2_values…"
            ),
        ),
    ]
    assert [b.message for b in card.banners] == [PICKLED_ZONE_NOTE]
    assert cards[1].key == describe.CARD_GROUP
    plan, _, group = plan_and_info(ctx, "/variants/strindex_fixed")
    card = describe.summary_cards(group, None, table=plan, index_type="string[7] (ascii)")[0]
    assert ("Index", "key (string[7] (ascii))") in [(r.label, r.value) for r in card.rows]
    assert (
        "Stored in",
        "2 datasets: /variants/strindex_fixed/block0_values, /variants/strindex_fixed/axis1",
    ) in [(r.label, r.value) for r in card.rows]
    card = describe.summary_cards(group, None, table=plan)[0]
    assert ("Index", "key (text)") in [(r.label, r.value) for r in card.rows]
    plan, _, group = plan_and_info(ctx, "/variants/multirow_fixed")
    card = describe.summary_cards(group, None, table=plan)[0]
    assert "Index" not in [r.label for r in card.rows]
    assert [b.message for b in card.banners] == list(plan.notes)
    plan, target, _ = plan_and_info(ctx, "/variants/series_table")
    cards = describe.summary_cards(target, None)  # a target alone: its NodeInfo's facts
    assert cards[0].rows[0].value == "pandas Series (table format) · 1,000 rows"
    dims = next(c for c in cards if c.key == describe.CARD_DIMENSIONS)
    assert (
        all(link is None for row in dims.tables[0].links for link in row)
        if dims.tables[0].links
        else True
    )


def test_refused_keys_and_coordinates_in_the_inspector(
    ctx: IoContext, tmp_path: Path, zoo_path: Path
) -> None:
    path = tmp_path / "broken.h5"
    with h5py.File(path, "w") as f:
        f.create_group("broken").attrs["pandas_type"] = np.bytes_(b"series_table")
    opened_ctx(ctx, path)
    broken = inspect(ctx, "/broken").info
    rows = describe.overview_rows(broken, budget_total=512 * MiB)
    row = next(r for r in rows if r.label == "Table")
    assert (row.value, row.severity) == ("pandas Series (table format)", "warning")
    assert row.hint is not None
    assert row.hint.startswith("Shown as raw HDF5: ")
    card = describe.summary_cards(broken, None)[0]
    assert card.title == "Table"
    assert card.banners[0].message == row.hint
    opened_ctx(ctx, zoo_path, file_id=2)
    temperature = grid_open(ctx, "/netcdf_dsg/temperature", file_id=2)
    rows = describe.overview_rows(
        temperature.info, budget_total=512 * MiB, adapter=temperature.adapter
    )
    coordinates = next(r for r in rows if r.label == "Coordinates")
    assert coordinates.value == "time, lat, lon · rows labelled by time"
    cards = describe.summary_cards(temperature.info, None, adapter=temperature.adapter)
    dims = next(c for c in cards if c.key == describe.CARD_DIMENSIONS)
    assert ("Coordinates", coordinates.value) in [(r.label, r.value) for r in dims.rows]
    assert all(c.key != describe.CARD_TABLE for c in cards)


# ---------------------------------------------------------------------------- badges, codegen
def test_pandas_group_badges(ctx: IoContext, pandas_path: Path) -> None:
    assert pandas_badge("frame") == "pandas DataFrame"
    assert pandas_badge("series", "9 items") == "pandas Series · 9 items"
    assert pandas_badge("frame_table", "3 items") == "pandas table · 3 items"
    assert pandas_badge("series_table") == "pandas table"
    assert pandas_badge("wide") is None
    assert pandas_badge(None) is None
    opened_ctx(ctx, pandas_path)
    handle = ctx.handle(1)
    entries = child_entries(handle, "/", 0, 100)
    rows = tuple(
        (i, name, int(code))
        for i, (name, code) in enumerate(zip(entries.names, entries.kinds, strict=True))
    )
    out = BadgeRows()
    compute_badges(handle, "/", rows, out, check=lambda: None)
    badges = dict(zip((r[1] for r in rows), out.badges, strict=True))
    assert badges["fixed"].startswith("pandas DataFrame")
    assert badges["multi"].startswith("pandas DataFrame")
    assert badges["series"].startswith("pandas Series")
    assert badges["table"].startswith("pandas table")
    assert not badges["native"].startswith("pandas")
    group = inspect(ctx, "/fixed").info
    if group.child_count is not None:
        assert badges["fixed"] == f"pandas DataFrame · {group.badge}"
    else:
        assert badges["fixed"] == "pandas DataFrame"


def test_copy_as_code_of_targets(ctx: IoContext, pandas_path: Path) -> None:
    opened_ctx(ctx, pandas_path)
    fixed = grid_open(ctx, table_target("/fixed"))
    selection = GridSelection(fixed.spec, (10, 20), None, ("id", "value"), (), False)
    text = snippet_for(str(pandas_path), fixed.info, selection=selection)
    assert text == (
        "import pandas as pd\n"
        f"df = pd.read_hdf({str(pandas_path)!r}, '/fixed')\n"
        "df.iloc[10:20][['id', 'value']]\n"
    )
    table = grid_open(ctx, table_target("/table"))
    whole = GridSelection(table.spec, (0, 5), None, None, (), False)
    assert snippet_for(str(pandas_path), table.info, selection=whole) == (
        "import pandas as pd\n"
        f"df = pd.read_hdf({str(pandas_path)!r}, '/table', start=0, stop=5)\n"
        "df\n"
    )
    assert snippet_for(str(pandas_path), table.info).endswith("'/table')\ndf\n")
    assert "import h5py" in snippet_for(str(pandas_path), table.info, attr="CLASS")


# ---------------------------------------------------------------------------- cells
def test_refused_cells() -> None:
    column = spec("refused", name="label")
    column = ColumnSpec(
        index=0,
        name="label",
        member="label",
        member_path=("label",),
        kind="refused",
        dtype=column.dtype,
        type_text="Python objects",
        tooltip=REFUSED_COLUMN_REASON,
    )
    values = np.zeros(3, dtype="V0")
    texts, styles = cells.format_column(values, column, cells.NumberFormat())
    assert texts == ["not loaded"] * 3
    assert list(styles) == [cells.MUTED] * 3
    assert cells.format_cell(values[0], column, cells.NumberFormat()) == ("not loaded", cells.MUTED)
    assert cells.copy_texts(values, column) == ["", "", ""]
    tip = cells.tooltip(values[0], column, cells.NumberFormat(), where="row 1 · label")
    assert tip.split("\n") == ["row 1 · label", "not loaded", REFUSED_COLUMN_REASON]
    assert cells.REFUSED_TEXT == "not loaded"
    assert colspec.column_width(column) == colspec.DEFAULT_WIDTH_CHARS
