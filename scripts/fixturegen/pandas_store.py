"""``pandas_store.h5``: what pandas' HDFStore and PyTables write, checked with h5py only.

A CHILD process writes the file and is the only process that imports pandas and tables:
PyTables bundles its own HDF5 (1.14), which must not share a process with h5py's HDF5 2.0.
The child runs the source of :func:`frame_values`, :func:`native_values`,
:func:`variant_values`, :func:`variant_objects` and :func:`write_store` (taken with
``inspect.getsource``) under ``python -I -``, so it imports NumPy, pandas and tables only,
never h5py or the rest of ``fixturegen``. The parent never imports pandas or tables and never
unpickles anything; it verifies the file with h5py (pandas' protocol-0 attributes are compared
byte for byte with ``pickle.dumps(expected, protocol=0)``) and records what it finds. With
``profile.pandas_rows`` = N:

HDFStore keys (pandas)
    ``/fixed``: DataFrame in the fixed format with columns ``id`` int64, ``value`` float64
    (seeded normal), ``flag`` bool, ``when`` datetime64[ns], ``label`` str and ``obj`` (object:
    ints, strings and None). pandas stores each dtype block separately; the str and object
    blocks become one-element VLARRAYs of pickled Python objects (vlen uint8 with attribute
    ``PSEUDOATOM = "object"``) that a viewer must never unpickle.
    ``/table``: the same frame without ``obj`` in the table format, ``data_columns=True``,
    ``complib="blosc2:zstd"`` level 5 (HDF5 filter 32026); pandas also indexes every data
    column under ``/table/_i_table`` and keeps protocol-0 pickles in string attributes.
    ``/series``: Series in the fixed format. ``/multi``: DataFrame with two-level MultiIndex
    columns in the fixed format.
PyTables objects (``/native``)
    ``table``: Table with Int64, Float32, String(16), Bool (an HDF5 bitfield), Time64 (the HDF5
    TIME class, which h5py cannot map to NumPy), Enum (uint8), shaped Float32 (3,) and nested
    columns, indexed on ``id``. ``earray``: EArray float64 (N, 3), extendable along axis 0.
    ``carray``: CArray int16 (256, 256), zlib 4 + shuffle. ``vlarray``: VLArray of int32 rows
    ``arange(k % 7) + k`` (row 0 is empty). ``vlunicode``: VLArray of strings stored as vlen
    uint32 code points (``PSEUDOATOM = "vlunicode"``).
pandas variants (``/variants``, Milestone 5b; :data:`VARIANT_ROWS` rows whatever the profile,
no PyTables indexes requested)
    ``tz_fixed``: fixed frame on a ``DatetimeIndex`` in Europe/Berlin (per minute, through the
    2024-03-31 change to summer time), columns ``a`` int64, ``b`` and ``b2`` float64 (one
    block of two columns), ``c`` float32, ``t_utc`` tz-aware UTC (its ``tz`` is a pickle),
    ``t_naive`` datetime64[us] and ``d`` timedelta64[us]. ``blocks_table``: the same columns
    without ``t_utc`` plus ``s`` str, in the table format without ``data_columns``, so the
    values sit in ``values_block_K`` array fields (``values_block_1`` holds ``b`` and ``b2``)
    named only by protocol-0 ``values_block_K_kind`` lists; its index is a naive
    ``DatetimeIndex``. ``cat_table``: table format, ``data_columns=True``, int ``a`` and a
    categorical ``cat`` of three labels (int8 codes; pandas writes the labels as a
    ``series_table`` of their own under ``meta/cat/meta``, PyTables-indexed).
    ``strindex_fixed``: a string index (UTF-8, one non-ASCII label). ``series_table``: a
    Series in the table format. ``multirow_fixed``: a two-level MultiIndex row index.
    ``multicol_fixed``: two-level MultiIndex columns over a float64 and an int64 block,
    interleaved, so the blocks' column order differs from ``axis0``'s. ``empty_fixed``: an
    empty frame with an int64 and a float64 column (pandas writes 1-element placeholders whose
    ``shape`` attribute, a protocol-0 tuple, holds the real shape; ``info`` records them).

``info`` lists every object with its HDF5 type and meaning, the HDF5 types PyTables produced
(bool, Time64, enum, strings, the pickled blocks), the formulas of every value, each variant's
layout as pandas wrote it (``variants``), every group carrying a ``pandas_type``
(``pandas_groups``) and the opcodes of every protocol-0 pickle attribute other than ``N.``
(``protocol0_attributes``; ``literal`` when it uses only the opcodes a literal-only reader
accepts). Content is deterministic for a seed, but the bytes differ between runs: pandas 3.1
passes ``track_times`` only to the node of a table-format key, and PyTables indexes always
record modification times.

Run stand-alone with ``PYTHONPATH=scripts python -m fixturegen.pandas_store --out DIR``.
"""

from __future__ import annotations

import inspect
import json
import pickle  # dumps only: the oracle of pandas' protocol-0 attributes; nothing is unpickled
import re
import subprocess
import sys
import textwrap
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final

import h5py
import hdf5plugin  # registering Blosc2 lets the parent read /table/table back
import numpy as np

from fixturegen.common import FixtureContext, FixtureResult, atomic_output, main_for

NAME: Final = "pandas_store"
FILENAME: Final = "pandas_store.h5"
#: pandas keys, in name order.
PANDAS_KEYS: Final = ("/fixed", "/multi", "/series", "/table")
FRAME_COLUMNS: Final = ("id", "value", "flag", "when", "label", "obj")
TABLE_COLUMNS: Final = ("id", "value", "flag", "when", "label")
MULTI_COLUMNS: Final = (("a", "x"), ("a", "y"), ("b", "x"), ("b", "y"))
MULTI_NAMES: Final = ("upper", "lower")
#: 2020-01-01T00:00:00Z in nanoseconds: ``when`` = T0_NS + row seconds.
T0_NS: Final = 1_577_836_800_000_000_000
#: Seconds since the epoch of row 0 of /native/table's Time64 column ``when``.
NATIVE_T0: Final = 1_500_000_000
COLORS: Final = ("red", "green", "blue")
COMPLIB: Final = "blosc2:zstd"
COMPLEVEL: Final = 5
BLOSC2_FILTER_ID: Final = int(hdf5plugin.Blosc2.filter_id)  # 32026
#: The largest chunk of ``/table/table``: PyTables without CPU facts writes 1 MiB up to 10**5
#: rows, 2 MiB at 10**6 and 4 MiB at 10**7 (``write_store``).
TABLE_CHUNK_MAX_BYTES: Final = 4 * 1024 * 1024
CARRAY_SHAPE: Final = (256, 256)
VLARRAY_ROWS: Final = 100
VLUNICODE: Final = ("alpha", "Grüße", "日本語", "", "emoji 🚀")
#: ``f"particle {row:06d}"`` fills the 16-byte ``name`` column at 10**7 rows. The child peaks
#: at 736 MB with 10**6 rows (the full profile, 7 s) and 95 MB with 10**4 (ci).
MAX_ROWS: Final = 10**7
#: Generous: the full profile (10**6 rows) takes well under a minute.
CHILD_TIMEOUT: Final = 1800.0

# --- /variants (Milestone 5b, contract 8.1.1) ---------------------------------------------------
#: Rows of every variant key at every profile: they exercise pandas' metadata, not size
#: (about 0.5 MB in all, most of it the PyTables index pandas builds for the categories).
VARIANT_ROWS: Final = 1_000
#: The keys pandas writes under /variants, in name order.
VARIANT_KEYS: Final = (
    "/variants/blocks_table",
    "/variants/cat_table",
    "/variants/empty_fixed",
    "/variants/multicol_fixed",
    "/variants/multirow_fixed",
    "/variants/series_table",
    "/variants/strindex_fixed",
    "/variants/tz_fixed",
)
#: pandas keeps a categorical column's labels as a series_table key of its own: a group with a
#: ``pandas_type`` nested inside the table-format key.
CATEGORY_META_KEY: Final = "/variants/cat_table/meta/cat/meta"
#: Every group of the file that carries a ``pandas_type`` attribute.
ALL_PANDAS_GROUPS: Final = (*PANDAS_KEYS, *VARIANT_KEYS, CATEGORY_META_KEY)
TZ_FIXED_COLUMNS: Final = ("a", "b", "b2", "c", "t_utc", "t_naive", "d")
BLOCKS_TABLE_COLUMNS: Final = ("a", "b", "b2", "c", "t_naive", "d", "s")
#: values_block_K of /variants/blocks_table/table -> the columns it holds (pandas makes one
#: block per dtype, in the frame's order).
BLOCKS_TABLE_BLOCKS: Final = (("a",), ("b", "b2"), ("c",), ("t_naive",), ("d",), ("s",))
CAT_TABLE_COLUMNS: Final = ("a", "cat")
CATEGORIES: Final = ("low", "mid", "high")
INDEX_ZONE: Final = "Europe/Berlin"
MINUTE_US: Final = 60_000_000
#: tz_fixed's index starts at 2024-03-31T00:00 Europe/Berlin (23:00 UTC the day before), in
#: microseconds since the epoch: row :data:`DST_ROW` is the first in summer time (03:00 CEST).
INDEX_T0_US: Final = 1_711_839_600_000_000
DST_ROW: Final = 120
#: blocks_table's naive index starts at the wall clock 2024-03-31T00:00 (no zone).
NAIVE_T0_US: Final = 1_711_843_200_000_000
#: ``t_utc`` and ``t_naive`` start at 2020-01-01T00:00 (UTC for ``t_utc``).
TIME_T0_US: Final = T0_NS // 1_000
#: strindex_fixed's labels are ``f"k{row:04d}"`` except row 1's.
STRINDEX_NAME: Final = "key"
STRINDEX_UNICODE: Final = "Grüße"
MULTIROW_KEYS: Final = ("p", "q")
MULTIROW_NAMES: Final = ("key", "n")
EMPTY_COLUMNS: Final = ("i", "f")
SERIES_TABLE_NAME: Final = "x"
#: Opcodes a literal-only protocol-0 reader accepts (contract 4.1.2).
P0_LITERAL_OPCODES: Final = frozenset("(ltdpgVSILFNas.")

VARIANT_FORMULAS: Final = {
    "tz_fixed.index": "index_t0_us + row minutes (UTC instants; the zone is Europe/Berlin)",
    "tz_fixed.a": "row",
    "tz_fixed.b": "row * 0.5",
    "tz_fixed.b2": "row * -0.25",
    "tz_fixed.c": "float32(row / 8)",
    "tz_fixed.t_utc": "time_t0_us + row minutes (UTC)",
    "tz_fixed.t_naive": "time_t0_us + row minutes (no zone)",
    "tz_fixed.d": "row seconds (timedelta64[us])",
    "blocks_table.index": "naive_t0_us + row minutes (no zone)",
    "blocks_table.s": "f's{row}'",
    "blocks_table.*": "the other columns as tz_fixed's",
    "cat_table.index": "row",
    "cat_table.a": "row",
    "cat_table.cat": "categories[row % 3] (codes row % 3, int8)",
    "strindex_fixed.index": "f'k{row:04d}', row 1 is strindex_unicode (UTF-8 bytes)",
    "strindex_fixed.v": "row * 1.5",
    "series_table.index": "row",
    "series_table.x": "row * 0.25",
    "multirow_fixed.index": "(multirow_keys[row % 2], row // 2)",
    "multirow_fixed.v": "row * 2.0",
    "multirow_fixed.w": "row * 3 (int64)",
    "multicol_fixed.(a, x)": "row * 1.0",
    "multicol_fixed.(a, y)": "row * 10 (int64)",
    "multicol_fixed.(b, x)": "row * 2.0",
    "multicol_fixed.(b, y)": "row * 20 (int64)",
    "empty_fixed": "no rows; i int64, f float64",
}

FORMULAS: Final = {
    "id": "row",
    "value": "standard normal from numpy.random.default_rng(seed) (seed in info)",
    "flag": "row % 3 == 0",
    "when": "t0_ns + row * 10**9 (datetime64[ns])",
    "label": "f'row {row}'",
    "obj": "row if row % 3 == 0 else f'item {row}' if row % 3 == 1 else None",
    "series": "row * 0.5",
    "multi": "row * 10.0 + column index (columns a/x, a/y, b/x, b/y)",
    "native.id": "row",
    "native.energy": "row / 4 (float32)",
    "native.name": "f'particle {row:06d}'",
    "native.flag": "row % 2 == 0",
    "native.when": "native_t0 + row + (row % 4) / 4 seconds",
    "native.color": "colors[row % 3]",
    "native.vec": "[row, row + 1, row + 2] (float32)",
    "native.pos": "x = row * 0.25, y = -row * 0.25",
    "earray": "arange(3 * rows).reshape(rows, 3) (float64)",
    "carray": "(256 * i + j) % 1000 (int16)",
    "vlarray": "row k = arange(k % 7) + k (int32)",
    "vlunicode": "the strings in info['vlunicode']",
}

_STRPAD: Final = {
    h5py.h5t.STR_NULLTERM: "nullterm",
    h5py.h5t.STR_NULLPAD: "nullpad",
    h5py.h5t.STR_SPACEPAD: "spacepad",
}


# --- shared by the child (which writes) and the parent (which checks) -------------------------
# These functions run in the child from their source text: they may use only their arguments,
# builtins and what they import themselves (never module globals). They return NumPy arrays
# only, so the parent can check a million rows without a million Python objects.


def frame_values(spec: Mapping[str, Any]) -> dict[str, Any]:
    """The values of the pandas keys (all but the ``obj`` column, which only the child makes)."""
    import numpy as np

    rows = int(spec["rows"])
    row = np.arange(rows, dtype=np.int64)
    digits = len(str(max(rows - 1, 0)))
    return {
        "id": row,
        "value": np.random.default_rng(int(spec["seed"])).standard_normal(rows),
        "flag": row % 3 == 0,
        "when_ns": int(spec["t0_ns"]) + row * 1_000_000_000,
        "label": np.strings.add("row ", row.astype(f"U{digits}")),
        "series": row * 0.5,
        "multi": row[:, None] * 10.0 + np.arange(4),
    }


def native_values(spec: Mapping[str, Any]) -> dict[str, Any]:
    """The values of the PyTables objects under ``/native``."""
    import numpy as np

    rows = int(spec["rows"])
    row = np.arange(rows, dtype=np.int64)
    digits = len(str(max(rows - 1, 0)))
    side = int(spec["carray_shape"][1])
    cells = int(spec["carray_shape"][0]) * side
    return {
        "id": row,
        "energy": (row / 4).astype(np.float32),
        "name": np.strings.add(b"particle ", np.strings.zfill(row.astype(f"S{digits}"), 6)),
        "flag": row % 2 == 0,
        "when_s": int(spec["native_t0"]) + row,
        "when_us": (row % 4) * 250_000,
        "color": (row % 3).astype(np.uint8),
        "vec": np.stack([row, row + 1, row + 2], axis=1).astype(np.float32),
        "pos_x": row * 0.25,
        "pos_y": -row * 0.25,
        "earray": np.arange(3 * rows, dtype=np.float64).reshape(rows, 3),
        "carray": (np.arange(cells) % 1000).astype(np.int16).reshape(-1, side),
        "vlarray": [np.arange(k % 7, dtype=np.int32) + k for k in range(int(spec["vlarray_rows"]))],
    }


def variant_values(spec: Mapping[str, Any]) -> dict[str, Any]:
    """The values of the keys under ``/variants`` (times as int64 microseconds)."""
    import numpy as np

    rows = int(spec["variant_rows"])
    row = np.arange(rows, dtype=np.int64)
    minute = int(spec["minute_us"])
    unicode_label = str(spec["strindex_unicode"])
    labels = np.strings.add("k", np.strings.zfill(row.astype("U"), 4))
    labels = labels.astype(f"U{max(labels.dtype.itemsize // 4, len(unicode_label), 1)}")
    if rows > 1:
        labels[1] = unicode_label
    return {
        "a": row,
        "b": row * 0.5,
        "b2": row * -0.25,
        "c": (row / 8).astype(np.float32),
        "t_us": int(spec["time_t0_us"]) + row * minute,
        "d_us": row * 1_000_000,
        "index_us": int(spec["index_t0_us"]) + row * minute,
        "naive_index_us": int(spec["naive_t0_us"]) + row * minute,
        "s": np.strings.add("s", row.astype("U")),
        "cat_codes": (row % 3).astype(np.int8),
        "strindex": labels,
        "v": row * 1.5,
        "x": row * 0.25,
        "multirow_codes": (row % 2).astype(np.int8),
        "multirow_n": row // 2,
        "multirow_v": row * 2.0,
        "multirow_w": row * 3,
        "multicol": (row * 1.0, row * 10, row * 2.0, row * 20),
    }


def variant_objects(spec: Mapping[str, Any]) -> dict[str, Any]:
    """CHILD PROCESS ONLY: key name -> (pandas object, ``HDFStore.put`` options) of every key
    under ``/variants``. ``index=False`` asks for no PyTables index (pandas still indexes the
    categories table it writes for ``cat_table``)."""
    import numpy as np
    import pandas as pd

    rows = int(spec["variant_rows"])
    values = variant_values(spec)
    zone = str(spec["index_zone"])

    def utc(us: Any) -> Any:
        return pd.Timestamp(int(us), unit="us", tz="UTC")

    index = pd.date_range(
        start=utc(spec["index_t0_us"]).tz_convert(zone), periods=rows, freq="min", unit="us"
    )
    if not np.array_equal(index.asi8, values["index_us"]):
        raise AssertionError("tz_fixed's index does not follow index_t0_us + row minutes")
    dst = int(spec["dst_row"])
    if rows > dst and (
        index[dst - 1].utcoffset().total_seconds() != 3600
        or index[dst].utcoffset().total_seconds() != 7200
    ):
        raise AssertionError(f"row {dst} of tz_fixed's index is not the first in summer time")
    naive_index = pd.date_range(
        start=pd.Timestamp(int(spec["naive_t0_us"]), unit="us"),
        periods=rows,
        freq="min",
        unit="us",
    )
    t_naive = pd.DatetimeIndex(values["t_us"].astype("datetime64[us]"))
    common = {
        "a": values["a"],
        "b": values["b"],
        "b2": values["b2"],
        "c": values["c"],
        "t_utc": t_naive.tz_localize("UTC"),
        "t_naive": t_naive,
        "d": values["d_us"].astype("timedelta64[us]"),
    }
    tz_fixed = pd.DataFrame(common, index=index)
    blocks = {name: common[name] for name in spec["blocks_table_columns"] if name in common}
    blocks["s"] = pd.array(values["s"], dtype="str")
    blocks_table = pd.DataFrame(blocks, index=naive_index)
    categories = list(spec["categories"])
    cat_table = pd.DataFrame(
        {
            "a": values["a"],
            "cat": pd.Categorical.from_codes(values["cat_codes"], categories=categories),
        }
    )
    strindex = pd.Index(values["strindex"], name=str(spec["strindex_name"]), dtype="str")
    strindex_fixed = pd.DataFrame({"v": values["v"]}, index=strindex)
    series_table = pd.Series(values["x"], name=str(spec["series_table_name"]))
    keys = np.array(list(spec["multirow_keys"]))
    multirow = pd.MultiIndex.from_arrays(
        [keys[values["multirow_codes"]], values["multirow_n"]], names=list(spec["multirow_names"])
    )
    multirow_fixed = pd.DataFrame(
        {"v": values["multirow_v"], "w": values["multirow_w"]}, index=multirow
    )
    columns = pd.MultiIndex.from_tuples(
        [tuple(c) for c in spec["multi_columns"]], names=list(spec["multi_names"])
    )
    multicol_fixed = pd.DataFrame(dict(zip(columns, values["multicol"], strict=True)))
    multicol_fixed.columns = columns
    empty_fixed = pd.DataFrame(
        {
            name: np.array([], dtype=dtype)
            for name, dtype in zip(spec["empty_columns"], ("int64", "float64"), strict=True)
        }
    )
    fixed = {"format": "fixed"}
    table = {"format": "table", "index": False}
    return {
        "tz_fixed": (tz_fixed, fixed),
        "blocks_table": (blocks_table, table),
        "cat_table": (cat_table, {**table, "data_columns": True}),
        "strindex_fixed": (strindex_fixed, fixed),
        "series_table": (series_table, table),
        "multirow_fixed": (multirow_fixed, fixed),
        "multicol_fixed": (multicol_fixed, fixed),
        "empty_fixed": (empty_fixed, fixed),
    }


def write_store(path: str, spec: Mapping[str, Any]) -> dict[str, Any]:
    """Write pandas_store.h5 to ``path`` with pandas and PyTables; returns a JSON-able report.

    CHILD PROCESS ONLY (see the module docstring): calling it in the parent would import
    pandas and tables there. The pandas part is written, read back and freed before the
    PyTables part is built, which keeps the peak memory down (measured at 10**6 rows).

    PyTables sizes a blosc2 table's chunks by the CPU's L3 cache when py-cpuinfo reports one
    (``tables.leaf.Leaf._calc_chunkshape``): a CI runner that reported about 480 MiB wrote
    ``/table/table`` as one 480 MiB chunk, bigger than the readers' whole budget, where other
    hosts wrote 1 MiB. Without CPU facts every host writes the same chunks (16 times
    ``calc_chunksize``: 1 to 4 MiB up to :data:`MAX_ROWS`; :func:`_verify_table` checks).
    """
    import sys
    import warnings

    import numpy as np
    import pandas as pd
    import tables
    import tables.leaf

    tables.leaf.get_cpu_info = dict  # no CPU facts: the same chunk shapes on every host

    rows = int(spec["rows"])
    values = frame_values(spec)
    obj = np.empty(rows, dtype=object)  # Python ints, strings and None: pandas must pickle it
    obj[0::3] = range(0, rows, 3)
    obj[1::3] = [f"item {i}" for i in range(1, rows, 3)]
    frame = pd.DataFrame(
        {
            "id": values["id"],
            "value": values["value"],
            "flag": values["flag"],
            "when": values["when_ns"].astype("datetime64[ns]"),
            "label": pd.array(values["label"], dtype="str"),
            "obj": pd.Series(obj, dtype=object),
        }
    )
    columns = pd.MultiIndex.from_tuples(
        [tuple(c) for c in spec["multi_columns"]], names=list(spec["multi_names"])
    )
    multi = pd.DataFrame(values["multi"], columns=columns)
    series = pd.Series(values["series"], name="half")
    variants = variant_objects(spec)
    del values, obj
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pd.HDFStore(path, mode="w") as store:
            store.put("fixed", frame, format="fixed", track_times=False)
            store.put(
                "table",
                frame.drop(columns=["obj"]),
                format="table",
                data_columns=True,
                complib=spec["complib"],
                complevel=int(spec["complevel"]),
                track_times=False,
            )
            store.put("series", series, format="fixed", track_times=False)
            store.put("multi", multi, format="fixed", track_times=False)
            for name, (variant, options) in variants.items():
                store.put(f"variants/{name}", variant, track_times=False, **options)
            keys = sorted(store.keys())
    # pandas reads its own keys back: all of /fixed (only pandas may unpickle its blocks), the
    # ends of /table (the parent compares every row of it with h5py; a full read here would
    # add about 200 MB at 10**6 rows).
    with pd.HDFStore(path, mode="r") as store:
        pd.testing.assert_frame_equal(store["fixed"], frame)
        pd.testing.assert_frame_equal(store["multi"], multi)
        pd.testing.assert_series_equal(store["series"], series)
        expected = frame.drop(columns=["obj"])
        ends = 1000
        head = store.select("table", stop=ends)
        tail = store.select("table", start=max(rows - ends, 0))
        pd.testing.assert_frame_equal(head, expected.iloc[:ends])
        pd.testing.assert_frame_equal(tail, expected.iloc[max(rows - ends, 0) :])
        table_dtypes = {str(name): str(dtype) for name, dtype in head.dtypes.items()}
        variant_report = {}
        for name, (variant, _) in variants.items():
            back = store[f"variants/{name}"]
            if isinstance(variant, pd.Series):
                pd.testing.assert_series_equal(back, variant)
                dtypes_of = {str(variant.name): str(variant.dtype)}
            else:
                pd.testing.assert_frame_equal(back, variant)
                dtypes_of = {str(c): str(d) for c, d in variant.dtypes.items()}
            variant_report[name] = {
                "type": type(variant).__name__,
                "shape": [int(n) for n in variant.shape],
                "dtypes": dtypes_of,
                "index": str(variant.index.dtype),
                "index_names": [None if n is None else str(n) for n in variant.index.names],
            }
    dtypes = {str(name): str(dtype) for name, dtype in frame.dtypes.items()}
    del frame, multi, series, expected, head, tail, variants

    native = native_values(spec)
    with tables.open_file(path, mode="a") as h5:
        group = h5.create_group("/", "native", "PyTables native objects")
        colors = list(spec["colors"])
        description = {
            "id": tables.Int64Col(pos=0),
            "energy": tables.Float32Col(pos=1),
            "name": tables.StringCol(16, pos=2),
            "flag": tables.BoolCol(pos=3),
            "when": tables.Time64Col(pos=4),
            "color": tables.EnumCol(tables.Enum(colors), colors[0], base="uint8", pos=5),
            "vec": tables.Float32Col(shape=(3,), pos=6),
            "pos": {"x": tables.Float64Col(pos=0), "y": tables.Float64Col(pos=1), "_v_pos": 7},
        }
        table = h5.create_table(
            group,
            "table",
            description,
            "PyTables table",
            expectedrows=max(rows, 1),
            track_times=False,
        )
        records = np.zeros(rows, dtype=table.description._v_dtype)
        for name in ("id", "energy", "name", "flag", "color", "vec"):
            records[name] = native[name]
        records["when"] = native["when_s"] + native["when_us"] / 1e6  # Time64 takes seconds
        records["pos"]["x"] = native["pos_x"]
        records["pos"]["y"] = native["pos_y"]
        table.append(records)
        table.flush()
        del records
        table.cols.id.create_index()
        earray = h5.create_earray(
            group,
            "earray",
            tables.Float64Atom(),
            shape=(0, 3),
            title="PyTables EArray",
            expectedrows=max(rows, 1),
            track_times=False,
        )
        earray.append(native["earray"])
        carray = h5.create_carray(
            group,
            "carray",
            tables.Int16Atom(),
            shape=tuple(spec["carray_shape"]),
            title="PyTables CArray",
            filters=tables.Filters(complevel=4, complib="zlib", shuffle=True),
            track_times=False,
        )
        carray[:] = native["carray"]
        vlarray = h5.create_vlarray(
            group, "vlarray", tables.Int32Atom(), "PyTables VLArray", track_times=False
        )
        for ragged in native["vlarray"]:
            vlarray.append(ragged)
        vlunicode = h5.create_vlarray(
            group, "vlunicode", tables.VLUnicodeAtom(), "unicode VLArray", track_times=False
        )
        for text in spec["vlunicode"]:
            vlunicode.append(text)
    return {
        "pandas": str(pd.__version__),
        "tables": str(tables.__version__),
        "hdf5": str(tables.hdf5_version),
        "python": sys.version.split()[0],
        "h5py_imported": "h5py" in sys.modules,
        "keys": keys,
        "dtypes": dtypes,
        "table_dtypes": table_dtypes,
        "variants": variant_report,
        "warnings": sorted(
            {f"{w.category.__name__}: {' '.join(str(w.message).split())}" for w in caught}
        ),
    }


# --- parent side ------------------------------------------------------------------------------

_CHILD_FUNCTIONS: Final = (
    frame_values,
    native_values,
    variant_values,
    variant_objects,
    write_store,
)
_CHILD_MAIN: Final = (
    "import json\nimport sys\n\n"
    "_report = write_store(sys.argv[1], json.loads(sys.argv[2]))\n"
    "sys.stdout.write('\\n' + json.dumps(_report) + '\\n')\n"
)


def child_program() -> str:
    """The program the child runs: the source of the shared functions plus a call."""
    sources = [textwrap.dedent(inspect.getsource(fn)) for fn in _CHILD_FUNCTIONS]
    return "\n\n".join(["from __future__ import annotations", *sources, _CHILD_MAIN])


def make_spec(rows: int, seed: int) -> dict[str, Any]:
    """Every parameter of the child, as JSON: shared constants travel here, not as globals."""
    return {
        "rows": rows,
        "seed": seed,
        "t0_ns": T0_NS,
        "native_t0": NATIVE_T0,
        "colors": list(COLORS),
        "complib": COMPLIB,
        "complevel": COMPLEVEL,
        "carray_shape": list(CARRAY_SHAPE),
        "vlarray_rows": VLARRAY_ROWS,
        "vlunicode": list(VLUNICODE),
        "multi_columns": [list(c) for c in MULTI_COLUMNS],
        "multi_names": list(MULTI_NAMES),
        "variant_rows": VARIANT_ROWS,
        "minute_us": MINUTE_US,
        "index_zone": INDEX_ZONE,
        "index_t0_us": INDEX_T0_US,
        "dst_row": DST_ROW,
        "naive_t0_us": NAIVE_T0_US,
        "time_t0_us": TIME_T0_US,
        "blocks_table_columns": list(BLOCKS_TABLE_COLUMNS),
        "categories": list(CATEGORIES),
        "strindex_name": STRINDEX_NAME,
        "strindex_unicode": STRINDEX_UNICODE,
        "series_table_name": SERIES_TABLE_NAME,
        "multirow_keys": list(MULTIROW_KEYS),
        "multirow_names": list(MULTIROW_NAMES),
        "empty_columns": list(EMPTY_COLUMNS),
    }


def run_child(path: Path, spec: Mapping[str, Any], *, timeout: float = CHILD_TIMEOUT) -> Any:
    """Write ``path`` in a child process (``python -I -``, the program on stdin); returns the
    child's report."""
    proc = subprocess.run(
        [sys.executable, "-I", "-", str(path), json.dumps(spec)],
        input=child_program(),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
    )
    if proc.returncode != 0:
        tail = proc.stderr.strip()[-4000:]
        hint = (
            " (pandas and tables come from the 'fixtures' dependency group)"
            if "ModuleNotFoundError" in tail
            else ""
        )
        raise RuntimeError(
            f"the pandas/PyTables child process failed with exit status {proc.returncode}"
            f"{hint}:\n{tail}"
        )
    lines = [line for line in proc.stdout.splitlines() if line.strip()]
    if not lines:
        raise RuntimeError("the pandas/PyTables child process printed no report")
    return json.loads(lines[-1])


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def describe_type(tid: Any) -> str:
    """A one-line description of an HDF5 datatype, built from h5py's low-level TypeID (works
    for classes h5py cannot map to NumPy, such as TIME)."""
    cls = tid.get_class()
    size = int(tid.get_size())
    if cls in (h5py.h5t.INTEGER, h5py.h5t.FLOAT, h5py.h5t.BITFIELD):
        if cls == h5py.h5t.INTEGER:
            name = f"{'int' if tid.get_sign() == h5py.h5t.SGN_2 else 'uint'}{8 * size}"
        else:
            name = f"{'float' if cls == h5py.h5t.FLOAT else 'bitfield'}{8 * size}"
        return name + (" (big-endian)" if tid.get_order() == h5py.h5t.ORDER_BE else "")
    if cls == h5py.h5t.TIME:
        return f"time ({size} bytes)"
    if cls == h5py.h5t.STRING:
        cset = "utf-8" if tid.get_cset() == h5py.h5t.CSET_UTF8 else "ascii"
        if tid.is_variable_str():
            return f"string (vlen, {cset})"
        return f"string[{size}] ({cset}, {_STRPAD.get(tid.get_strpad(), 'pad?')})"
    if cls == h5py.h5t.ENUM:
        labels = ", ".join(
            f"{tid.get_member_name(i).decode('utf-8')}={int(tid.get_member_value(i))}"
            for i in range(int(tid.get_nmembers()))
        )
        return f"enum {describe_type(tid.get_super())} {{{labels}}}"
    if cls == h5py.h5t.VLEN:
        return f"vlen {describe_type(tid.get_super())}[]"
    if cls == h5py.h5t.ARRAY:
        dims = "×".join(str(int(d)) for d in tid.get_array_dims())
        return f"{describe_type(tid.get_super())}[{dims}]"
    if cls == h5py.h5t.COMPOUND:
        members = ", ".join(
            f"{tid.get_member_name(i).decode('utf-8')}: {describe_type(tid.get_member_type(i))}"
            for i in range(int(tid.get_nmembers()))
        )
        return f"compound {{{members}}}"
    if cls == h5py.h5t.OPAQUE:
        return f"opaque[{size}]"
    if cls == h5py.h5t.REFERENCE:
        return "reference"
    return f"class {int(cls)} ({size} bytes)"


def raw_dtype(tid: Any) -> np.dtype[Any]:
    """The NumPy layout of the bytes of an HDF5 type with no conversion at all: TIME members
    become integers of their size, bitfields unsigned integers, enums their base type."""
    cls = tid.get_class()
    size = int(tid.get_size())
    if cls == h5py.h5t.TIME:
        little = tid.equal(h5py.h5t.UNIX_D64LE) or tid.equal(h5py.h5t.UNIX_D32LE)
        return np.dtype(f"{'<' if little else '>'}i{size}")
    if cls in (h5py.h5t.INTEGER, h5py.h5t.FLOAT, h5py.h5t.BITFIELD):
        order = ">" if tid.get_order() == h5py.h5t.ORDER_BE else "<"
        signed = cls == h5py.h5t.INTEGER and tid.get_sign() == h5py.h5t.SGN_2
        kind = "f" if cls == h5py.h5t.FLOAT else "i" if signed else "u"
        return np.dtype(f"{order}{kind}{size}")
    if cls == h5py.h5t.ENUM:
        return raw_dtype(tid.get_super())
    if cls == h5py.h5t.STRING and not tid.is_variable_str():
        return np.dtype(f"S{size}")
    if cls == h5py.h5t.ARRAY:
        return np.dtype((raw_dtype(tid.get_super()), tuple(int(d) for d in tid.get_array_dims())))
    if cls == h5py.h5t.COMPOUND:
        count = int(tid.get_nmembers())
        return np.dtype(
            {
                "names": [tid.get_member_name(i).decode("utf-8") for i in range(count)],
                "formats": [raw_dtype(tid.get_member_type(i)) for i in range(count)],
                "offsets": [int(tid.get_member_offset(i)) for i in range(count)],
                "itemsize": size,
            }
        )
    raise ValueError(f"no raw layout for {describe_type(tid)}")


def _text(value: Any) -> str:
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def _attr_text(obj: Any, name: str) -> str | None:
    if name not in obj.attrs:
        return None
    value = obj.attrs[name]
    return _text(value.item() if isinstance(value, np.ndarray) else value)


def _looks_pickled(value: Any) -> bool:
    """A string attribute holding a pickle (PyTables pickles lists and dicts, protocol 0)."""
    raw = value.item() if isinstance(value, np.ndarray) and value.shape == () else value
    if not isinstance(raw, bytes):
        return False
    return (raw.startswith(b"(") and raw.endswith(b".")) or raw.startswith(b"\x80")


_MEANINGS: Final = {
    "/fixed": "pandas DataFrame, fixed format",
    "/fixed/axis0": "column labels",
    "/fixed/axis1": "row index",
    "/table": "pandas DataFrame, table format (data_columns=True, blosc2:zstd level 5)",
    "/table/table": "the rows: the index plus one column per data column",
    "/table/_i_table": "PyTables indexes pandas created for the data columns",
    "/series": "pandas Series, fixed format",
    "/series/index": "row index",
    "/series/values": "values",
    "/multi": "pandas DataFrame with two-level MultiIndex columns, fixed format",
    "/multi/axis1": "row index",
    "/multi/block0_values": "values of the four columns",
    "/native": "PyTables native objects",
    "/native/table": "PyTables Table: Int64, Float32, String(16), Bool, Time64, Enum, "
    "Float32[3] and nested columns",
    "/native/_i_table": "PyTables indexes of /native/table",
    "/native/earray": "PyTables EArray float64 (N, 3), extendable along axis 0",
    "/native/carray": "PyTables CArray int16 (256, 256), zlib level 4 + shuffle",
    "/native/vlarray": "PyTables VLArray of int32 rows of length k % 7",
    "/native/vlunicode": "PyTables VLArray of strings stored as UCS-4 code points",
    "/variants": "pandas keys that exercise the table adapters (Milestone 5b)",
    "/variants/tz_fixed": "DataFrame, fixed format: Europe/Berlin index, two float64 columns "
    "in one block, tz-aware, naive and timedelta columns",
    "/variants/blocks_table": "DataFrame, table format without data_columns: values in "
    "values_block_K array fields",
    "/variants/blocks_table/table": "the rows: the index plus one array field per dtype block",
    "/variants/cat_table": "DataFrame, table format, data_columns=True, a categorical column",
    "/variants/cat_table/table": "the rows: the index, a and the categorical's int8 codes",
    "/variants/cat_table/meta": "pandas metadata of the categorical columns",
    "/variants/cat_table/meta/cat": "metadata of column cat",
    CATEGORY_META_KEY: "the categories of cat: a pandas Series in the table format",
    f"{CATEGORY_META_KEY}/table": "the category labels (field values)",
    f"{CATEGORY_META_KEY}/_i_table": "PyTables indexes pandas created for the categories",
    "/variants/strindex_fixed": "DataFrame, fixed format, a string index",
    "/variants/series_table": "Series, table format",
    "/variants/series_table/table": "the rows: the index and the values",
    "/variants/multirow_fixed": "DataFrame, fixed format, a two-level MultiIndex row index",
    "/variants/multicol_fixed": "DataFrame, fixed format, two-level MultiIndex columns over "
    "two blocks whose column order differs from axis0's",
    "/variants/empty_fixed": "empty DataFrame, fixed format: placeholders with a shape attribute",
}
_PATTERNS: Final = (
    (re.compile(r"^/fixed/block(\d+)_items$"), "column names of block {0}"),
    (re.compile(r"^/multi/axis0_level(\d+)$"), "column MultiIndex: labels of level {0}"),
    (re.compile(r"^/multi/axis0_label(\d+)$"), "column MultiIndex: codes of level {0}"),
    (re.compile(r"^/multi/block0_items_level(\d+)$"), "block 0 columns: labels of level {0}"),
    (re.compile(r"^/multi/block0_items_label(\d+)$"), "block 0 columns: codes of level {0}"),
    (
        re.compile(r"^/(?:table|native|variants/cat_table/meta/cat/meta)/_i_table/(\w+)$"),
        "PyTables index of column {0}",
    ),
    (
        re.compile(r"^/(?:table|native|variants/cat_table/meta/cat/meta)/_i_table/(\w+)/(\w+)$"),
        "index of column {0}: {1} array",
    ),
    (re.compile(r"^/variants/(\w+)/axis0$"), "column labels of {0}"),
    (re.compile(r"^/variants/(\w+)/axis1$"), "row index of {0}"),
    (re.compile(r"^/variants/(\w+)/block(\d+)_items$"), "column names of block {1} of {0}"),
    (
        re.compile(r"^/variants/(\w+)/(axis\d)_level(\d+)$"),
        "{1} MultiIndex of {0}: labels of level {2}",
    ),
    (
        re.compile(r"^/variants/(\w+)/(axis\d)_label(\d+)$"),
        "{1} MultiIndex of {0}: codes of level {2}",
    ),
    (
        re.compile(r"^/variants/(\w+)/block(\d+)_items_level(\d+)$"),
        "columns of block {1} of {0}: labels of level {2}",
    ),
    (
        re.compile(r"^/variants/(\w+)/block(\d+)_items_label(\d+)$"),
        "columns of block {1} of {0}: codes of level {2}",
    ),
)


def _meaning(path: str, blocks: Mapping[str, Mapping[str, Any]]) -> str:
    if path in blocks:
        block = blocks[path]
        noun = "column" if len(block["columns"]) == 1 else "columns"
        columns = f"{noun} {', '.join(block['columns'])}"
        if block["pickled"]:
            return f"pickled Python objects of {columns} (never unpickle)"
        if block.get("placeholder"):
            return f"placeholder of the empty {columns} (its shape attribute holds the shape)"
        return f"values of {columns}"
    if path in _MEANINGS:
        return _MEANINGS[path]
    for pattern, template in _PATTERNS:
        match = pattern.match(path)
        if match:
            return template.format(*match.groups())
    raise AssertionError(f"pandas_store.h5 has an unexpected object {path}")


def _filters(dset: h5py.Dataset) -> list[dict[str, Any]]:
    dcpl = dset.id.get_create_plist()
    if dcpl.get_layout() != h5py.h5d.CHUNKED:
        return []
    found = []
    for i in range(int(dcpl.get_nfilters())):
        code, flags, cd_values, name = dcpl.get_filter(i)
        found.append(
            {
                "id": int(code),
                "flags": int(flags),
                "cd_values": [int(v) for v in cd_values],
                "name": _text(name),
            }
        )
    return found


def _describe_object(obj: Any) -> dict[str, Any]:
    entry: dict[str, Any] = {"class": _attr_text(obj, "CLASS")}
    if isinstance(obj, h5py.Dataset):
        entry["kind"] = "dataset"
        entry["hdf5_type"] = describe_type(obj.id.get_type())
        entry["shape"] = [int(s) for s in obj.shape]
        entry["maxshape"] = [None if m is None else int(m) for m in obj.maxshape]
        entry["chunks"] = None if obj.chunks is None else [int(c) for c in obj.chunks]
        entry["filters"] = [f["id"] for f in _filters(obj)]
    else:
        entry["kind"] = "group"
    return entry


def _fixed_blocks(f: h5py.File, key: str) -> dict[str, dict[str, Any]]:
    """The dtype blocks of a fixed-format frame: values path -> columns, type, pickled."""
    group = f[key]
    blocks = {}
    for b in range(int(group.attrs["nblocks"])):
        values = group[f"block{b}_values"]
        pickled = _attr_text(values, "PSEUDOATOM") == "object"
        blocks[values.name] = {
            "columns": [_text(c) for c in group[f"block{b}_items"][...]],
            "hdf5_type": describe_type(values.id.get_type()),
            "shape": [int(s) for s in values.shape],
            "pickled": pickled,
            "attrs": {
                name: _attr_text(values, name)
                for name in ("CLASS", "PSEUDOATOM", "value_type")
                if name in values.attrs
            },
        }
    return blocks


def _member(tid: Any, name: str) -> Any:
    return tid.get_member_type(tid.get_member_index(name.encode("utf-8")))


def _verify_fixed(f: h5py.File, values: Mapping[str, Any], rows: int) -> dict[str, Any]:
    _check(_attr_text(f["/fixed"], "pandas_type") == "frame", "/fixed pandas_type")
    blocks = _fixed_blocks(f, "/fixed")
    by_column = {c: path for path, b in blocks.items() for c in b["columns"]}
    _check(sorted(by_column) == sorted(FRAME_COLUMNS), f"/fixed columns {sorted(by_column)}")
    expected = {
        "id": values["id"],
        "value": values["value"],
        "flag": values["flag"].astype(np.uint8),
        "when": values["when_ns"],
    }
    for column, want in expected.items():
        block = blocks[by_column[column]]
        _check(len(block["columns"]) == 1 and not block["pickled"], f"/fixed {column} block")
        got = f[by_column[column]][...]
        _check(got.shape == (rows, 1) and np.array_equal(got[:, 0], want), f"/fixed {column}")
    _check(blocks[by_column["flag"]]["hdf5_type"] == "bitfield8", "/fixed bool block type")
    _check(
        blocks[by_column["when"]]["attrs"].get("value_type") == "datetime64[ns]",
        "/fixed datetime block",
    )
    pickled = {path: b for path, b in blocks.items() if b["pickled"]}
    _check(
        sorted(c for b in pickled.values() for c in b["columns"]) == ["label", "obj"],
        f"/fixed pickled blocks {pickled}",
    )
    for path, block in pickled.items():
        _check(block["hdf5_type"] == "vlen uint8[]" and block["shape"] == [1], f"{path} type")
        raw = bytes(f[path][0])  # the pickle's bytes; never unpickled
        _check(raw[:1] == b"\x80" and raw[-1:] == b".", f"{path} does not hold a pickle")
        block["pickle_protocol"] = raw[1]
        block["pickle_bytes"] = len(raw)
    _check([_text(c) for c in f["/fixed/axis0"][...]] == list(FRAME_COLUMNS), "/fixed column order")
    _check(np.array_equal(f["/fixed/axis1"][...], np.arange(rows)), "/fixed row index")
    return blocks


def _verify_table(f: h5py.File, values: Mapping[str, Any], rows: int) -> dict[str, Any]:
    group = f["/table"]
    _check(_attr_text(group, "pandas_type") == "frame_table", "/table pandas_type")
    _check(_attr_text(group, "table_type") == "appendable_frame", "/table table_type")
    dset = group["table"]
    names = list(dset.dtype.names)
    _check(names == ["index", *TABLE_COLUMNS], f"/table/table columns {names}")
    filters = _filters(dset)
    _check(
        [flt["id"] for flt in filters] == [BLOSC2_FILTER_ID]
        and filters[0]["cd_values"][4:] == [COMPLEVEL, 1, 5],  # level, shuffle, zstd
        f"/table/table filters {filters}",
    )
    _check(int(dset.attrs["NROWS"]) == rows, "/table/table NROWS")
    # chunks of the size PyTables picks without CPU facts (write_store): never the CPU's L3
    chunk_bytes = (dset.chunks or (0,))[0] * dset.dtype.itemsize
    _check(0 < chunk_bytes <= TABLE_CHUNK_MAX_BYTES, f"/table/table chunks {dset.chunks}")
    data = dset[...]
    for column, want in (
        ("index", values["id"]),
        ("id", values["id"]),
        ("value", values["value"]),
        ("flag", values["flag"].astype(np.uint8)),
        ("when", values["when_ns"]),
        ("label", values["label"].astype("S")),
    ):
        _check(np.array_equal(data[column], want), f"/table/table {column}")
    ftype = dset.id.get_type()
    pickled_attrs = sorted(name for name in group.attrs if _looks_pickled(group.attrs[name]))
    _check({"non_index_axes", "values_cols"} <= set(pickled_attrs), f"/table {pickled_attrs}")
    return {
        "columns": names,
        "hdf5_type": describe_type(ftype),
        "flag": describe_type(_member(ftype, "flag")),
        "label": describe_type(_member(ftype, "label")),
        "filters": filters,
        "indexed_columns": sorted(group["_i_table"]),
        "pickled_attributes": pickled_attrs,
    }


def _verify_native_table(f: h5py.File, values: Mapping[str, Any], rows: int) -> dict[str, Any]:
    dset = f["/native/table"]
    _check(_attr_text(dset, "CLASS") == "TABLE", "/native/table CLASS")
    _check(int(dset.attrs["NROWS"]) == rows, "/native/table NROWS")
    ftype = dset.id.get_type()
    classes = {
        "id": h5py.h5t.INTEGER,
        "energy": h5py.h5t.FLOAT,
        "name": h5py.h5t.STRING,
        "flag": h5py.h5t.BITFIELD,
        "when": h5py.h5t.TIME,
        "color": h5py.h5t.ENUM,
        "vec": h5py.h5t.ARRAY,
        "pos": h5py.h5t.COMPOUND,
    }
    members = {
        ftype.get_member_name(i).decode("utf-8"): ftype.get_member_type(i)
        for i in range(int(ftype.get_nmembers()))
    }
    _check(list(members) == list(classes), f"/native/table members {list(members)}")
    for name, cls in classes.items():
        _check(members[name].get_class() == cls, f"/native/table {name}: {members[name]}")
    try:
        dtype_error = None
        _ = dset.dtype
    except Exception as exc:  # h5py has no NumPy equivalent for the TIME class
        dtype_error = f"{type(exc).__name__}: {exc}"
    _check(dtype_error is not None, "h5py mapped the Time64 member to NumPy")
    records = np.empty(rows, dtype=raw_dtype(ftype))
    dset.id.read(h5py.h5s.ALL, h5py.h5s.ALL, records, mtype=ftype)  # raw bytes, no conversion
    when = records["when"].astype(np.int64)
    for label, ok in (
        ("id", np.array_equal(records["id"], values["id"])),
        ("energy", np.array_equal(records["energy"], values["energy"])),
        ("name", np.array_equal(records["name"], values["name"])),
        ("flag", np.array_equal(records["flag"], values["flag"].astype(np.uint8))),
        ("when seconds", np.array_equal(when >> 32, values["when_s"])),
        ("when microseconds", np.array_equal(when & 0xFFFFFFFF, values["when_us"])),
        ("color", np.array_equal(records["color"], values["color"])),
        ("vec", np.array_equal(records["vec"], values["vec"])),
        ("pos.x", np.array_equal(records["pos"]["x"], values["pos_x"])),
        ("pos.y", np.array_equal(records["pos"]["y"], values["pos_y"])),
    ):
        _check(ok, f"/native/table {label} values")
    _check(_attr_text(f["/native/_i_table/id"], "CLASS") == "INDEX", "/native/table index")
    return {
        "hdf5_type": describe_type(ftype),
        "members": {name: describe_type(tid) for name, tid in members.items()},
        "h5py_dtype_error": dtype_error,
        "indexed_columns": sorted(f["/native/_i_table"]),
    }


def _verify_arrays(f: h5py.File, values: Mapping[str, Any], rows: int) -> None:
    earray = f["/native/earray"]
    _check(_attr_text(earray, "CLASS") == "EARRAY", "/native/earray CLASS")
    _check(earray.shape == (rows, 3) and earray.maxshape == (None, 3), "/native/earray shape")
    _check(np.array_equal(earray[...], values["earray"]), "/native/earray values")
    carray = f["/native/carray"]
    _check(_attr_text(carray, "CLASS") == "CARRAY", "/native/carray CLASS")
    _check([flt["id"] for flt in _filters(carray)] == [2, 1], "/native/carray filters")
    _check(np.array_equal(carray[...], values["carray"]), "/native/carray values")
    vlarray = f["/native/vlarray"]
    _check(describe_type(vlarray.id.get_type()) == "vlen int32[]", "/native/vlarray type")
    stored = vlarray[...]
    _check(
        len(stored) == len(values["vlarray"])
        and all(np.array_equal(a, b) for a, b in zip(stored, values["vlarray"], strict=True)),
        "/native/vlarray values",
    )
    vlunicode = f["/native/vlunicode"]
    _check(_attr_text(vlunicode, "PSEUDOATOM") == "vlunicode", "/native/vlunicode PSEUDOATOM")
    texts = ["".join(map(chr, codes)) for codes in vlunicode[...]]
    _check(texts == list(VLUNICODE), f"/native/vlunicode values {texts}")


# --- /variants: protocol-0 helpers and the checks of each key ------------------------------------

_P0_NO_ARG: Final = frozenset(b"(.NtldasRbo012eu}])")
_P0_ONE_LINE: Final = frozenset(b"ILFSVpgP")
_P0_TWO_LINES: Final = frozenset(b"ci")


def p0(value: Any) -> bytes:
    """``value`` as PyTables stores a Python object in an attribute: a protocol-0 pickle. It
    builds the expected bytes of pandas' metadata; nothing read from a file is ever unpickled."""
    return pickle.dumps(value, protocol=0)


def p0_opcodes(raw: bytes) -> str | None:
    """The sorted distinct opcodes of ``raw`` when it is a complete protocol-0 pickle (text
    opcodes only, ending at STOP), else ``None``. A tokenizer: it decodes nothing."""
    i = 0
    seen: set[str] = set()
    while i < len(raw):
        op = raw[i]
        i += 1
        seen.add(chr(op))
        if op == ord("."):
            return "".join(sorted(seen)) if i == len(raw) else None
        if op in _P0_NO_ARG:
            continue
        lines = 1 if op in _P0_ONE_LINE else 2 if op in _P0_TWO_LINES else 0
        if lines == 0:
            return None  # a binary or unknown opcode
        for _ in range(lines):
            end = raw.find(b"\n", i)
            if end < 0:
                return None
            i = end + 1
    return None


def _raw_attr(obj: Any, name: str) -> bytes | None:
    """The bytes of a fixed-length string attribute (``None``: missing or not a string)."""
    if name not in obj.attrs:
        return None
    value = obj.attrs[name]
    if isinstance(value, np.ndarray) and value.shape == ():
        value = value.item()
    return bytes(value) if isinstance(value, bytes) else None


#: Record keys of attributes whose names clash with the record's own keys.
_ATTR_KEYS: Final = {"shape": "shape_attr"}


def _attr_record(obj: Any, name: str) -> Any:
    """A string attribute for ``info``: its text, or ``{"pickle", "opcodes"}`` when it holds a
    protocol-0 pickle; ``None`` when it is missing or ``"N."`` (pickled ``None``)."""
    raw = _raw_attr(obj, name)
    if raw is None or raw == p0(None):
        return None
    opcodes = p0_opcodes(raw)
    if opcodes is not None and raw[:1] in (b"(", b"c", b"N"):
        return {"pickle": raw.decode("ascii"), "opcodes": opcodes}
    return raw.decode("utf-8")


def _is_global_pickle(obj: Any, name: str) -> bool:
    raw = _raw_attr(obj, name)
    opcodes = None if raw is None else p0_opcodes(raw)
    return opcodes is not None and "c" in opcodes


def _require(obj: Any, name: str, expected: bytes) -> None:
    raw = _raw_attr(obj, name)
    _check(raw == expected, f"{obj.name}@{name} is {raw!r}, not {expected!r}")


def _names(dset: h5py.Dataset) -> list[str]:
    return [_text(v) for v in dset[...]]


def _multi_labels(group: h5py.Group, prefix: str) -> list[list[str]]:
    """The labels of a MultiIndex pandas wrote as ``<prefix>_levelL``/``<prefix>_labelL``:
    one list of level labels per entry (a code of -1 is an empty level)."""
    count = int(group.attrs[f"{prefix}_nlevels"])
    levels = [_names(group[f"{prefix}_level{k}"]) for k in range(count)]
    codes = [group[f"{prefix}_label{k}"][...] for k in range(count)]
    return [
        ["" if int(c[i]) < 0 else levels[k][int(c[i])] for k, c in enumerate(codes)]
        for i in range(len(codes[0]))
    ]


def _labels(group: h5py.Group, prefix: str) -> list[Any]:
    if _attr_text(group, f"{prefix}_variety") == "multi":
        return list(_multi_labels(group, prefix))
    return list(_names(group[prefix]))


def _index_record(group: h5py.Group) -> dict[str, Any]:
    """axis1 of a fixed frame as pandas wrote it."""
    if _attr_text(group, "axis1_variety") == "multi":
        levels = []
        for k in range(int(group.attrs["axis1_nlevels"])):
            level = group[f"axis1_level{k}"]
            levels.append(
                {
                    "path": level.name,
                    "codes": group[f"axis1_label{k}"].name,
                    "name": _attr_record(level, "name"),
                    "kind": _attr_record(level, "kind"),
                    "hdf5_type": describe_type(level.id.get_type()),
                    "codes_hdf5_type": describe_type(group[f"axis1_label{k}"].id.get_type()),
                    "shape": [int(s) for s in level.shape],
                }
            )
        return {"variety": "multi", "levels": levels}
    axis1 = group["axis1"]
    return {
        "variety": "regular",
        "path": axis1.name,
        "hdf5_type": describe_type(axis1.id.get_type()),
        "shape": [int(s) for s in axis1.shape],
        **{
            _ATTR_KEYS.get(name, name): _attr_record(axis1, name)
            for name in ("kind", "name", "tz", "index_class", "freq", "value_type", "shape")
            if name in axis1.attrs
        },
    }


def _fixed_frame(f: h5py.File, key: str) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """A fixed-format frame as pandas wrote it, and its blocks for ``_meaning``."""
    group = f[key]
    _check(_attr_text(group, "pandas_type") == "frame", f"{key} pandas_type")
    _check(int(group.attrs["ndim"]) == 2, f"{key} ndim")
    blocks: list[dict[str, Any]] = []
    meanings: dict[str, dict[str, Any]] = {}
    for k in range(int(group.attrs["nblocks"])):
        values = group[f"block{k}_values"]
        items = _labels(group, f"block{k}_items")
        block = {
            "path": values.name,
            "items": items,
            "shape": [int(s) for s in values.shape],
            "hdf5_type": describe_type(values.id.get_type()),
            **{
                _ATTR_KEYS.get(name, name): _attr_record(values, name)
                for name in ("value_type", "tz", "shape")
                if name in values.attrs
            },
            "transposed": int(values.attrs["transposed"]),
        }
        blocks.append(block)
        meanings[values.name] = {
            "columns": [i if isinstance(i, str) else "/".join(i) for i in items],
            "pickled": False,
            "placeholder": "shape" in values.attrs,
        }
    record = {
        "pandas_type": "frame",
        "format": "fixed",
        "columns": _labels(group, "axis0"),
        "index": _index_record(group),
        "blocks": blocks,
    }
    return record, meanings


def _column_of(record: Mapping[str, Any]) -> dict[Any, tuple[str, int]]:
    """Column label (a tuple for MultiIndex columns) -> (block values path, position)."""
    found: dict[Any, tuple[str, int]] = {}
    for block in record["blocks"]:
        for j, item in enumerate(block["items"]):
            label = item if isinstance(item, str) else tuple(item)
            _check(label not in found, f"{block['path']}: column {item} stored twice")
            found[label] = (block["path"], j)
    return found


def _check_columns(
    f: h5py.File, record: Mapping[str, Any], expected: Mapping[Any, Any], rows: int
) -> None:
    columns = _column_of(record)
    _check(set(columns) == set(expected), f"columns {sorted(columns)}")
    for label, want in expected.items():
        path, j = columns[label]
        data = f[path][...]
        _check(data.shape[0] == rows and data.dtype == want.dtype, f"{path} {data.dtype}")
        _check(np.array_equal(data[:, j], want), f"{path} column {j} ({label}) values")


def _verify_tz_fixed(
    f: h5py.File, values: Mapping[str, Any], rows: int
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    key = "/variants/tz_fixed"
    record, meanings = _fixed_frame(f, key)
    _check(record["columns"] == list(TZ_FIXED_COLUMNS), f"{key} columns {record['columns']}")
    expected = {
        "a": values["a"],
        "b": values["b"],
        "b2": values["b2"],
        "c": values["c"],
        "t_utc": values["t_us"],
        "t_naive": values["t_us"],
        "d": values["d_us"],
    }
    _check_columns(f, record, expected, rows)
    columns = _column_of(record)
    _check(columns["b"][0] == columns["b2"][0], f"{key}: b and b2 are not one block")
    blocks = {b["path"]: b for b in record["blocks"]}
    shared = blocks[columns["b"][0]]
    _check(shared["items"] == ["b", "b2"] and shared["shape"] == [rows, 2], f"{key} b, b2")
    utc, naive, delta = (blocks[columns[c][0]] for c in ("t_utc", "t_naive", "d"))
    _check(utc["value_type"] == naive["value_type"] == "datetime64[us]", f"{key} time unit")
    _check(delta["value_type"] == "timedelta64[us]", f"{key} timedelta unit")
    _check(_is_global_pickle(f[utc["path"]], "tz"), f"{key}: t_utc's zone is not a pickle")
    _check("tz" not in naive, f"{key}: t_naive has a zone")
    axis1 = f[f"{key}/axis1"]
    _check(np.array_equal(axis1[...], values["index_us"]), f"{key} index values")
    _check(record["index"]["kind"] == "datetime64[us]", f"{key} index kind")
    _check(record["index"]["tz"] == INDEX_ZONE, f"{key}: the index zone is not plain text")
    _check(record["index"]["index_class"] == "datetime", f"{key} index_class")
    _check(_is_global_pickle(axis1, "freq"), f"{key}: the index frequency is not a pickle")
    record.update(
        {
            "rows": rows,
            "shared_block": shared["path"],
            "index_zone": INDEX_ZONE,
            "dst_row": DST_ROW,
            "zones": {
                "index": "plain text (axis1@tz)",
                "t_utc": "pickled datetime.timezone.utc (a GLOBAL): shown as UTC with a note",
            },
        }
    )
    return record, meanings


def _table_fields(dset: h5py.Dataset) -> dict[str, Any]:
    ftype = dset.id.get_type()
    return {name: describe_type(_member(ftype, name)) for name in dset.dtype.names or ()}


def _verify_blocks_table(f: h5py.File, values: Mapping[str, Any], rows: int) -> dict[str, Any]:
    key = "/variants/blocks_table"
    group = f[key]
    _check(_attr_text(group, "pandas_type") == "frame_table", f"{key} pandas_type")
    dset = group["table"]
    fields = [f"values_block_{k}" for k in range(len(BLOCKS_TABLE_BLOCKS))]
    _check(list(dset.dtype.names or ()) == ["index", *fields], f"{key}/table {dset.dtype}")
    _require(group, "non_index_axes", p0([(1, list(BLOCKS_TABLE_COLUMNS))]))
    _require(group, "values_cols", p0(fields))
    _require(group, "data_columns", p0([]))
    _require(group, "index_cols", p0([(0, "index")]))
    _check(_is_global_pickle(group, "info"), f"{key}@info holds no GLOBAL (the frequency)")
    _check(int(dset.attrs["NROWS"]) == rows, f"{key}/table NROWS")
    _check(_attr_text(dset, "index_kind") == "datetime64[us]", f"{key}/table index_kind")
    data = dset[...]
    _check(np.array_equal(data["index"], values["naive_index_us"]), f"{key} index values")
    expected = {
        "a": values["a"],
        "b": values["b"],
        "b2": values["b2"],
        "c": values["c"],
        "t_naive": values["t_us"],
        "d": values["d_us"],
        "s": values["s"].astype("S"),
    }
    blocks: dict[str, Any] = {}
    for field, columns in zip(fields, BLOCKS_TABLE_BLOCKS, strict=True):
        _require(dset, f"{field}_kind", p0(list(columns)))
        stored = data[field]
        _check(stored.shape == (rows, len(columns)), f"{key} {field} shape {stored.shape}")
        for j, column in enumerate(columns):
            _check(np.array_equal(stored[:, j], expected[column]), f"{key} {field}[{j}]")
        blocks[field] = {
            "columns": list(columns),
            "dtype": _attr_text(dset, f"{field}_dtype"),
            "meta": _attr_record(dset, f"{field}_meta"),
            "hdf5_type": describe_type(_member(dset.id.get_type(), field)),
        }
    _check(blocks["values_block_1"]["columns"] == ["b", "b2"], f"{key}: values_block_1")
    _check(blocks["values_block_3"]["dtype"] == "datetime64[us]", f"{key}: t_naive unit")
    _check(blocks["values_block_4"]["dtype"] == "timedelta64[us]", f"{key}: d unit")
    _check(blocks["values_block_5"]["meta"] == "str", f"{key}: s meta")
    return {
        "pandas_type": "frame_table",
        "format": "table",
        "rows": rows,
        "columns": list(BLOCKS_TABLE_COLUMNS),
        "table": dset.name,
        "fields": _table_fields(dset),
        "index": {"field": "index", "kind": "datetime64[us]", "zone": None},
        "values_blocks": blocks,
        "data_columns": [],
    }


def _verify_cat_table(f: h5py.File, values: Mapping[str, Any], rows: int) -> dict[str, Any]:
    key = "/variants/cat_table"
    group = f[key]
    _check(_attr_text(group, "pandas_type") == "frame_table", f"{key} pandas_type")
    _require(group, "data_columns", p0(list(CAT_TABLE_COLUMNS)))
    _require(group, "values_cols", p0(list(CAT_TABLE_COLUMNS)))
    dset = group["table"]
    _check(list(dset.dtype.names or ()) == ["index", *CAT_TABLE_COLUMNS], f"{key} {dset.dtype}")
    data = dset[...]
    _check(np.array_equal(data["index"], np.arange(rows)), f"{key} index")
    _check(np.array_equal(data["a"], values["a"]), f"{key} a")
    _check(data["cat"].dtype == np.dtype("i1"), f"{key} cat codes {data['cat'].dtype}")
    _check(np.array_equal(data["cat"], values["cat_codes"]), f"{key} cat codes")
    _check(_attr_text(dset, "cat_meta") == "category", f"{key} cat_meta")
    _check(_raw_attr(dset, "a_meta") == p0(None), f"{key} a_meta")
    _check(_attr_text(dset, "index_kind") == "integer", f"{key} index_kind")
    meta = f[CATEGORY_META_KEY]
    _check(_attr_text(meta, "pandas_type") == "series_table", f"{CATEGORY_META_KEY} pandas_type")
    labels = meta["table"][...]
    _check(list(labels.dtype.names or ()) == ["index", "values"], f"{CATEGORY_META_KEY} table")
    _check(
        [_text(v) for v in labels["values"]] == list(CATEGORIES),
        f"{CATEGORY_META_KEY} labels {labels['values']}",
    )
    return {
        "pandas_type": "frame_table",
        "format": "table",
        "rows": rows,
        "columns": list(CAT_TABLE_COLUMNS),
        "table": dset.name,
        "fields": _table_fields(dset),
        "index": {"field": "index", "kind": "integer"},
        "data_columns": list(CAT_TABLE_COLUMNS),
        "categorical": {
            "column": "cat",
            "codes": "int8",
            "categories": list(CATEGORIES),
            "labels": f"{CATEGORY_META_KEY}/table",
            "labels_field": "values",
            "labels_hdf5_type": describe_type(_member(meta["table"].id.get_type(), "values")),
        },
    }


def _verify_strindex_fixed(
    f: h5py.File, values: Mapping[str, Any], rows: int
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    key = "/variants/strindex_fixed"
    record, meanings = _fixed_frame(f, key)
    _check(record["columns"] == ["v"], f"{key} columns")
    _check_columns(f, record, {"v": values["v"]}, rows)
    axis1 = f[f"{key}/axis1"]
    raw = list(axis1[...])
    _check(raw == [str(s).encode("utf-8") for s in values["strindex"]], f"{key} index bytes")
    _check(record["index"]["kind"] == "string", f"{key} index kind")
    _check(record["index"]["name"] == STRINDEX_NAME, f"{key} index name")
    _check(_attr_text(f[key], "encoding") == "UTF-8", f"{key} encoding")
    record.update({"rows": rows, "unicode_label": {"row": 1, "text": STRINDEX_UNICODE}})
    return record, meanings


def _verify_series_table(f: h5py.File, values: Mapping[str, Any], rows: int) -> dict[str, Any]:
    key = "/variants/series_table"
    group = f[key]
    _check(_attr_text(group, "pandas_type") == "series_table", f"{key} pandas_type")
    dset = group["table"]
    _check(list(dset.dtype.names or ()) == ["index", SERIES_TABLE_NAME], f"{key} {dset.dtype}")
    _require(dset, f"{SERIES_TABLE_NAME}_kind", p0([SERIES_TABLE_NAME]))
    data = dset[...]
    _check(np.array_equal(data["index"], np.arange(rows)), f"{key} index")
    _check(np.array_equal(data[SERIES_TABLE_NAME], values["x"]), f"{key} values")
    return {
        "pandas_type": "series_table",
        "format": "table",
        "rows": rows,
        "columns": [SERIES_TABLE_NAME],
        "table": dset.name,
        "fields": _table_fields(dset),
        "index": {"field": "index", "kind": _attr_text(dset, "index_kind")},
    }


def _verify_multirow_fixed(
    f: h5py.File, values: Mapping[str, Any], rows: int
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    key = "/variants/multirow_fixed"
    record, meanings = _fixed_frame(f, key)
    _check(record["columns"] == ["v", "w"], f"{key} columns")
    _check_columns(f, record, {"v": values["multirow_v"], "w": values["multirow_w"]}, rows)
    group = f[key]
    _check(_attr_text(group, "axis1_variety") == "multi", f"{key} axis1_variety")
    _check(int(group.attrs["axis1_nlevels"]) == 2, f"{key} axis1_nlevels")
    _check(_names(group["axis1_level0"]) == list(MULTIROW_KEYS), f"{key} level 0")
    _check(np.array_equal(group["axis1_label0"][...], values["multirow_codes"]), f"{key} codes 0")
    _check(np.array_equal(group["axis1_level1"][...], np.arange((rows + 1) // 2)), f"{key} level 1")
    _check(np.array_equal(group["axis1_label1"][...], values["multirow_n"]), f"{key} codes 1")
    names = [level["name"] for level in record["index"]["levels"]]
    _check(names == list(MULTIROW_NAMES), f"{key} level names {names}")
    record["rows"] = rows
    return record, meanings


def _verify_multicol_fixed(
    f: h5py.File, values: Mapping[str, Any], rows: int
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    key = "/variants/multicol_fixed"
    record, meanings = _fixed_frame(f, key)
    group = f[key]
    _check(_attr_text(group, "axis0_variety") == "multi", f"{key} axis0_variety")
    axis0 = record["columns"]
    _check(axis0 == [list(c) for c in MULTI_COLUMNS], f"{key} axis0 {axis0}")
    block_order = [item for block in record["blocks"] for item in block["items"]]
    _check(sorted(block_order) == sorted(axis0), f"{key} block columns {block_order}")
    _check(block_order != axis0, f"{key}: the blocks keep axis0's column order")
    _check(len(record["blocks"]) == 2, f"{key} has {len(record['blocks'])} blocks")
    names = [_attr_text(group[f"axis0_level{k}"], "name") for k in range(2)]
    _check(names == list(MULTI_NAMES), f"{key} level names {names}")
    expected = dict(zip(MULTI_COLUMNS, values["multicol"], strict=True))
    _check_columns(f, record, expected, rows)
    record.update(
        {
            "rows": rows,
            "level_names": names,
            "axis0_order": axis0,
            "block_order": block_order,
            "block_order_differs": True,
        }
    )
    return record, meanings


def _verify_empty_fixed(f: h5py.File) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    key = "/variants/empty_fixed"
    record, meanings = _fixed_frame(f, key)
    _check(record["columns"] == list(EMPTY_COLUMNS), f"{key} columns")
    placeholders: dict[str, Any] = {}
    axis1 = f[f"{key}/axis1"]
    _check(axis1.shape == (1,), f"{key}/axis1 shape {axis1.shape}")
    _require(axis1, "shape", p0((0,)))
    _check(int(axis1.attrs["transposed"]) == 0, f"{key}/axis1 transposed")
    placeholders[axis1.name] = {
        "stored_shape": [1],
        "hdf5_type": describe_type(axis1.id.get_type()),
        "shape_attr": p0((0,)).decode("ascii"),
        "stands_for": [0],
        "value_type": _attr_text(axis1, "value_type"),
        "kind": _attr_text(axis1, "kind"),
        "transposed": 0,
    }
    value_types = dict(zip(EMPTY_COLUMNS, ("int64", "float64"), strict=True))
    for block in record["blocks"]:
        dset = f[block["path"]]
        _check(dset.shape == (1, 1) and len(block["items"]) == 1, f"{dset.name} {dset.shape}")
        _require(dset, "shape", p0((1, 0)))
        _check(block["transposed"] == 0, f"{dset.name} transposed")
        _check(block["value_type"] == value_types[block["items"][0]], f"{dset.name} value_type")
        placeholders[dset.name] = {
            "column": block["items"][0],
            "stored_shape": [1, 1],
            "hdf5_type": block["hdf5_type"],
            "shape_attr": p0((1, 0)).decode("ascii"),
            "stands_for": [1, 0],
            "value_type": block["value_type"],
            "transposed": 0,
        }
    _check(len(placeholders) == 3, f"{key} placeholders {sorted(placeholders)}")
    record.update(
        {
            "rows": 0,
            "placeholders": placeholders,
            "note": "every value dataset is a 1-element placeholder; its 'shape' attribute (a "
            "protocol-0 tuple) holds the real shape, (len(items), 0) with transposed = 0",
        }
    )
    return record, meanings


def _verify_variants(
    f: h5py.File, spec: Mapping[str, Any]
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Every key under /variants checked against :func:`variant_values` with h5py; returns
    the ``info["variants"]`` records and the fixed frames' blocks for ``_meaning``."""
    values = variant_values(spec)
    rows = int(spec["variant_rows"])
    _check(sorted(f["/variants"]) == [k.rsplit("/", 1)[1] for k in VARIANT_KEYS], "/variants")
    records: dict[str, Any] = {}
    meanings: dict[str, dict[str, Any]] = {}
    for key, result in (
        ("/variants/tz_fixed", _verify_tz_fixed(f, values, rows)),
        ("/variants/strindex_fixed", _verify_strindex_fixed(f, values, rows)),
        ("/variants/multirow_fixed", _verify_multirow_fixed(f, values, rows)),
        ("/variants/multicol_fixed", _verify_multicol_fixed(f, values, rows)),
        ("/variants/empty_fixed", _verify_empty_fixed(f)),
    ):
        records[key], blocks = result
        meanings.update(blocks)
    records["/variants/blocks_table"] = _verify_blocks_table(f, values, rows)
    records["/variants/cat_table"] = _verify_cat_table(f, values, rows)
    records["/variants/series_table"] = _verify_series_table(f, values, rows)
    for key, record in records.items():
        record["meaning"] = _MEANINGS[key]
    return dict(sorted(records.items())), meanings


def _protocol0_attributes(f: h5py.File) -> dict[str, dict[str, Any]]:
    """``"<path>@<name>"`` -> the opcodes of every string attribute holding a protocol-0
    pickle other than ``N.`` (pickled ``None``), and whether a literal-only reader accepts
    them by opcode (its GET rule is not checked here)."""
    found: dict[str, dict[str, Any]] = {}

    def scan(path: str, obj: Any) -> None:
        for name in sorted(obj.attrs):
            raw = _raw_attr(obj, name)
            if raw is None or raw == b"N.":
                continue
            opcodes = p0_opcodes(raw)
            if opcodes is None:
                continue
            found[f"{path}@{name}"] = {
                "opcodes": opcodes,
                "literal": set(opcodes) <= P0_LITERAL_OPCODES,
                "bytes": len(raw),
            }

    scan("/", f)
    f.visititems(lambda name, obj: scan("/" + name, obj))
    return dict(sorted(found.items()))


def _verify(path: Path, spec: Mapping[str, Any], report: Mapping[str, Any]) -> dict[str, Any]:
    _check(report["h5py_imported"] is False, "the child process imported h5py")
    # pandas 3.1's HDFStore.keys() also lists "/": it takes any group with a child named
    # "table" for a table-format key, and the root holds the key "/table".
    _check(set(ALL_PANDAS_GROUPS) <= set(report["keys"]), f"HDFStore keys {report['keys']}")
    _check(
        sorted(report["variants"]) == sorted(k.rsplit("/", 1)[1] for k in VARIANT_KEYS),
        f"the child wrote the variants {sorted(report['variants'])}",
    )
    rows = int(spec["rows"])
    with h5py.File(path, "r") as f:
        _check(
            list(f) == ["fixed", "multi", "native", "series", "table", "variants"],
            f"root {list(f)}",
        )
        pytables_format = _attr_text(f, "PYTABLES_FORMAT_VERSION")
        values = frame_values(spec)
        blocks = _verify_fixed(f, values, rows)
        table = _verify_table(f, values, rows)
        series = f["/series"]
        _check(_attr_text(series, "pandas_type") == "series", "/series pandas_type")
        _check(np.array_equal(series["values"][...], values["series"]), "/series values")
        _check(np.array_equal(series["index"][...], values["id"]), "/series index")
        multi = f["/multi"]
        _check(_attr_text(multi, "axis0_variety") == "multi", "/multi columns are a MultiIndex")
        _check(np.array_equal(multi["block0_values"][...], values["multi"]), "/multi values")
        levels = [[_text(v) for v in multi[f"axis0_level{k}"][...]] for k in range(2)]
        _check(levels == [["a", "b"], ["x", "y"]], f"/multi levels {levels}")
        values = native_values(spec)  # one half at a time
        native = _verify_native_table(f, values, rows)
        _verify_arrays(f, values, rows)
        del values
        variants, variant_blocks = _verify_variants(f, spec)
        objects: dict[str, dict[str, Any]] = {"/": _describe_object(f)}
        typed: dict[str, str] = {}

        def visit(name: str, obj: Any) -> None:
            objects["/" + name] = _describe_object(obj)
            if isinstance(obj, h5py.Group) and "pandas_type" in obj.attrs:
                typed["/" + name] = str(_attr_text(obj, "pandas_type"))

        f.visititems(visit)
        _check(sorted(typed) == sorted(ALL_PANDAS_GROUPS), f"groups with a pandas_type: {typed}")
        for obj_path, entry in objects.items():
            if obj_path != "/":
                entry["meaning"] = _meaning(obj_path, {**blocks, **variant_blocks})
        objects["/"]["meaning"] = "file root: an HDFStore that PyTables wrote"
        protocol0 = _protocol0_attributes(f)
    pickled_blocks = [
        {"path": p, **{k: v for k, v in b.items() if k != "pickled"}}
        for p, b in blocks.items()
        if b["pickled"]
    ]
    bool_block = next(p for p, b in blocks.items() if b["columns"] == ["flag"])
    when_block = next(p for p, b in blocks.items() if b["columns"] == ["when"])
    return {
        "pytables_format_version": pytables_format,
        "objects": objects,
        "fixed_blocks": blocks,
        "table": table,
        "native_table": native,
        "variants": variants,
        "pandas_groups": dict(sorted(typed.items())),
        "protocol0_attributes": protocol0,
        "hdf5_types": {
            "bool": {
                "/native/table:flag": native["members"]["flag"],
                "/table/table:flag": table["flag"],
                bool_block: blocks[bool_block]["hdf5_type"],
                "h5py_dtype": "uint8",
            },
            "time64": {
                "path": "/native/table",
                "member": "when",
                "hdf5": native["members"]["when"],
                "h5py_dtype_error": native["h5py_dtype_error"],
                "encoding": "little-endian int64: seconds << 32 | microseconds",
            },
            "enum": {
                "path": "/native/table",
                "member": "color",
                "hdf5": native["members"]["color"],
            },
            "datetime64": {
                "path": when_block,
                "hdf5": blocks[when_block]["hdf5_type"],
                "value_type": blocks[when_block]["attrs"]["value_type"],
            },
            "strings": {
                "/table/table:label": table["label"],
                "/native/table:name": native["members"]["name"],
                "/fixed/axis0": objects["/fixed/axis0"]["hdf5_type"],
            },
            "pickled_blocks": pickled_blocks,
            "pickled_attributes": {"/table": table["pickled_attributes"]},
            "vlunicode": {
                "path": "/native/vlunicode",
                "hdf5": objects["/native/vlunicode"]["hdf5_type"],
                "pseudoatom": "vlunicode",
            },
        },
    }


def generate(ctx: FixtureContext) -> FixtureResult:
    """pandas_store.h5: pandas HDFStore keys and PyTables objects, written by a child process."""
    rows = int(ctx.profile.pandas_rows)
    if not 1 <= rows <= MAX_ROWS:
        raise ValueError(f"pandas_store rows must be in [1, {MAX_ROWS}], not {rows}")
    seed = int(ctx.rng(NAME).integers(0, 2**63 - 1))
    spec = make_spec(rows, seed)
    final = ctx.path(FILENAME)
    with atomic_output(final) as partial:
        report = run_child(partial, spec)
        ctx.log(
            f"{FILENAME}: written by pandas {report['pandas']} / PyTables {report['tables']} "
            f"(HDF5 {report['hdf5']}) in a child process"
        )
        found = _verify(partial, spec, report)
    info: dict[str, Any] = {
        "file": FILENAME,
        "rows": rows,
        "seed": seed,
        "writer": dict(report),
        "keys": {
            "/fixed": {
                "format": "fixed",
                "pandas_type": "frame",
                "columns": list(FRAME_COLUMNS),
                "meaning": "DataFrame; its str and object columns are pickled blocks",
            },
            "/table": {
                "format": "table",
                "pandas_type": "frame_table",
                "columns": list(TABLE_COLUMNS),
                "data_columns": list(TABLE_COLUMNS),
                "complib": COMPLIB,
                "complevel": COMPLEVEL,
                "filter_id": BLOSC2_FILTER_ID,
                "meaning": "DataFrame as a PyTables table, every column queryable and indexed",
            },
            "/series": {
                "format": "fixed",
                "pandas_type": "series",
                "name": "half",
                "meaning": "Series of row * 0.5",
            },
            "/multi": {
                "format": "fixed",
                "pandas_type": "frame",
                "columns": [list(c) for c in MULTI_COLUMNS],
                "column_names": list(MULTI_NAMES),
                "meaning": "DataFrame with two-level MultiIndex columns",
            },
        },
        "native": {
            path: _MEANINGS[path]
            for path in (
                "/native/table",
                "/native/earray",
                "/native/carray",
                "/native/vlarray",
                "/native/vlunicode",
            )
        },
        "formulas": dict(FORMULAS),
        "variant_formulas": dict(VARIANT_FORMULAS),
        "constants": {
            "t0_ns": T0_NS,
            "native_t0": NATIVE_T0,
            "colors": list(COLORS),
            "carray_shape": list(CARRAY_SHAPE),
            "vlarray_rows": VLARRAY_ROWS,
            "variant_rows": VARIANT_ROWS,
            "minute_us": MINUTE_US,
            "index_zone": INDEX_ZONE,
            "index_t0_us": INDEX_T0_US,
            "dst_row": DST_ROW,
            "naive_t0_us": NAIVE_T0_US,
            "time_t0_us": TIME_T0_US,
            "categories": list(CATEGORIES),
            "strindex_unicode": STRINDEX_UNICODE,
        },
        "vlunicode": list(VLUNICODE),
        "byte_identical_across_runs": False,
        **found,
    }
    return FixtureResult(NAME, files=[FILENAME], info=info)


if __name__ == "__main__":
    raise SystemExit(main_for(generate))
