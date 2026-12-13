"""``services.plot_axes`` (contract 4.2.2, 5.1, 8.1.2): what every column of every ci fixture
becomes on a plot axis (a golden table of ``plottable`` and ``x_capable``, and the dataset
states it implies), ``numeric_block`` per kind against the manifest's stored values, plot
coordinates of nanosecond times exact relative to their origin, overflow-safe times from year
1 to 9999 on tmp files (each monotone, within 1 µs of Python ``datetime``, no warning), the
int64/float64 switch at 2**62, shared time axes and their offsets, tick texts (a 1 µs span,
years -2000 and 12000, 10**10 rows), and readouts and time texts equal to the grid's cell
texts for the same values."""

from __future__ import annotations

import datetime as dt
import itertools
import math
import pickle
import re
import warnings
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import FrozenInstanceError, replace
from fractions import Fraction
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest

from tests.conftest import ZOO_LONGDOUBLE, FixtureStore
from tinyh5.core.budget import MemoryBudget
from tinyh5.core.decimate import NAT, Selector
from tinyh5.core.dtypes import DtypeInfo
from tinyh5.core.filehandle import LocalH5File, open_file
from tinyh5.core.nodeinfo import NodeInfo, list_attrs
from tinyh5.core.slicer import ReadRequest, Slicer
from tinyh5.core.util import MiB
from tinyh5.services import plot_axes as pa
from tinyh5.services.cells import NumberFormat, format_cell, format_column
from tinyh5.services.colspec import (
    CONVENTION_NAMES,
    ColumnKind,
    ColumnSpec,
    column_specs,
    convention_names,
)
from tinyh5.services.timefmt import parse_cf_units

pytestmark = pytest.mark.filterwarnings("error")

# ---------------------------------------------------------------------------- golden table
#: Per column of every dataset of every readable ci fixture file, in leaf order (runs written
#: ``code*count``): ``xy`` can be the X axis and a Y series, ``y`` a Y series only (complex),
#: otherwise the code of the reason it cannot be plotted (:data:`REASONS`). Derived from the
#: ci fixtures of generator hash 39071d2598de6d03 (M4_WAVE_1-0), ``/series_1e9`` included.
GOLDEN: Mapping[str, Mapping[str, str]] = {
    "zoo.h5": {
        "/attrs/on_dataset": "xy",
        "/dtypes/array_3x4": "array",
        "/dtypes/be_bitfield16": "xy",
        "/dtypes/be_c16": "y",
        "/dtypes/be_f2": "xy",
        "/dtypes/be_f8": "xy",
        "/dtypes/be_i4": "xy",
        "/dtypes/be_vlen_i4": "vlen",
        "/dtypes/bitfield16": "xy",
        "/dtypes/bitfield8": "xy",
        "/dtypes/bool": "xy",
        "/dtypes/complex128": "y",
        "/dtypes/complex64": "y",
        "/dtypes/complex64_native": "y",
        "/dtypes/compound_nested": "xy*5,array,text",
        "/dtypes/compound_refs": "objref,regref,xy,text",
        "/dtypes/compound_simple": "xy*4,text",
        "/dtypes/compound_wide": "xy*2340",
        "/dtypes/datetime64_opaque": "xy",
        "/dtypes/enum_i1": "xy",
        "/dtypes/enum_i64": "xy",
        "/dtypes/enum_u16": "xy",
        "/dtypes/fixed_ascii": "text",
        "/dtypes/fixed_s4096": "text",
        "/dtypes/fixed_utf8": "text",
        "/dtypes/float16": "xy",
        "/dtypes/float32": "xy",
        "/dtypes/float64": "xy",
        "/dtypes/float80_raw": "xy",
        "/dtypes/int16": "xy",
        "/dtypes/int32": "xy",
        "/dtypes/int64": "xy",
        "/dtypes/int8": "xy",
        "/dtypes/long_text": "text",
        "/dtypes/obj_refs": "objref",
        "/dtypes/opaque16": "opaque",
        "/dtypes/opaque_1k": "opaque",
        "/dtypes/opaque_tagged": "opaque",
        "/dtypes/region_refs": "regref",
        "/dtypes/time_cf": "xy",
        "/dtypes/time_cf_bad_units": "xy",
        "/dtypes/time_cf_days_noleap": "xy",
        "/dtypes/time_cf_ms": "xy",
        "/dtypes/time_unix_d64": "xy",
        "/dtypes/timedelta64_opaque": "xy",
        "/dtypes/uint16": "xy",
        "/dtypes/uint32": "xy",
        "/dtypes/uint64": "xy",
        "/dtypes/uint8": "xy",
        "/dtypes/vlen_ascii": "text",
        "/dtypes/vlen_bytes_invalid_utf8": "text",
        "/dtypes/vlen_f8_big": "vlen",
        "/dtypes/vlen_int32": "vlen",
        "/dtypes/vlen_utf8": "text",
        "/filters/bitshuffle": "xy",
        "/filters/blosc": "xy",
        "/filters/blosc2": "xy",
        "/filters/bzip2": "xy",
        "/filters/fcidecomp": "xy",
        "/filters/htj2k": "xy",
        "/filters/lz4": "xy",
        "/filters/lzf": "xy",
        "/filters/sperr": "xy",
        "/filters/stacked_shuffle_zstd_gzip": "xy",
        "/filters/sz": "xy",
        "/filters/sz3": "xy",
        "/filters/zfp_accuracy": "xy",
        "/filters/zfp_rate": "xy",
        "/filters/zstd": "xy",
        "/groups/compact_3/beta": "xy",
        "/groups/unicode/ leading space": "xy",
        "/groups/unicode/café (NFD)": "xy",
        "/groups/unicode/café (NFC)": "xy",
        "/groups/unicode/emoji 🚀🌍": "xy",
        "/groups/unicode/name with  double  spaces": "xy",
        "/groups/unicode/trailing space ": "xy",
        "/groups/unicode/ünïcödé": "xy",
        "/groups/unicode/Ελληνικά": "xy",
        "/groups/unicode/עברית": "xy",
        "/groups/unicode/日本語のグループ": "xy",
        "/images/gray": "xy",
        "/images/large": "xy",
        "/images/rgb": "xy",
        "/images/stack": "xy",
        "/layouts/chunked_all_builtin": "xy",
        "/layouts/chunked_nbit": "xy",
        "/layouts/compact": "xy",
        "/layouts/contiguous": "xy",
        "/layouts/external_raw": "xy",
        "/layouts/resizable": "xy",
        "/netcdf/height": "xy",
        "/netcdf/lat": "xy",
        "/netcdf/lon": "xy",
        "/netcdf/nv": "xy",
        "/netcdf/station_obs": "xy",
        "/netcdf/temperature": "xy",
        "/netcdf/time": "xy",
        "/netcdf/time_bnds": "xy",
        "/netcdf_dsg/lat": "xy",
        "/netcdf_dsg/lon": "xy",
        "/netcdf_dsg/obs": "xy",
        "/netcdf_dsg/pressure": "xy",
        "/netcdf_dsg/temperature": "xy",
        "/netcdf_dsg/time": "xy",
        "/shapes/compound_2d": "xy*2,text",
        "/shapes/five_d": "xy",
        "/shapes/null_f4": "xy",
        "/shapes/scalar_compound": "xy*2,text",
        "/shapes/scalar_f8": "xy",
        "/shapes/scalar_str": "text",
        "/shapes/six_d": "xy",
        "/shapes/zero_1d": "xy",
        "/shapes/zero_2d": "xy",
        "/shapes/zero_3d": "xy",
        "/shapes/zero_cols": "xy",
        "/shapes/zero_compound": "xy*2,text",
        "/types/uses_compound_t": "xy*3,text",
        "/vds/good": "xy",
        "/vds/missing": "xy",
    },
    "big_table.h5": {
        "/table": "xy*4,text*2,xy",
    },
    "huge_sparse.h5": {
        "/bigchunk_128m": "xy",
        "/bigchunk_2g": "xy",
        "/grid_1e10x1e6": "xy",
        "/series_1e9": "xy",
        "/sparse": "xy",
    },
    "huge_contig.h5": {
        "/contig_200g": "xy",
        "/contig_2d_400g": "xy",
        "/contig_i2_100g": "xy",
    },
    "pandas_store.h5": {
        "/fixed/axis0": "text",
        "/fixed/axis1": "xy",
        "/fixed/block0_items": "text",
        "/fixed/block0_values": "xy",
        "/fixed/block1_items": "text",
        "/fixed/block1_values": "xy",
        "/fixed/block2_items": "text",
        "/fixed/block2_values": "xy",
        "/fixed/block3_items": "text",
        "/fixed/block3_values": "xy",
        "/fixed/block4_items": "text",
        "/fixed/block4_values": "pickle",
        "/fixed/block5_items": "text",
        "/fixed/block5_values": "pickle",
        "/multi/axis0_label0": "xy",
        "/multi/axis0_label1": "xy",
        "/multi/axis0_level0": "text",
        "/multi/axis0_level1": "text",
        "/multi/axis1": "xy",
        "/multi/block0_items_label0": "xy",
        "/multi/block0_items_label1": "xy",
        "/multi/block0_items_level0": "text",
        "/multi/block0_items_level1": "text",
        "/multi/block0_values": "xy",
        "/native/_i_table/id/abounds": "xy",
        "/native/_i_table/id/bounds": "xy",
        "/native/_i_table/id/indices": "xy",
        "/native/_i_table/id/indicesLR": "xy",
        "/native/_i_table/id/mbounds": "xy",
        "/native/_i_table/id/mranges": "xy",
        "/native/_i_table/id/ranges": "xy",
        "/native/_i_table/id/sorted": "xy",
        "/native/_i_table/id/sortedLR": "xy",
        "/native/_i_table/id/zbounds": "xy",
        "/native/carray": "xy",
        "/native/earray": "xy",
        "/native/table": "xy*2,text,xy*3,array,xy*2",
        "/native/vlarray": "vlen",
        "/native/vlunicode": "text",
        "/series/index": "xy",
        "/series/values": "xy",
        "/table/_i_table/flag/abounds": "xy",
        "/table/_i_table/flag/bounds": "xy",
        "/table/_i_table/flag/indices": "xy",
        "/table/_i_table/flag/indicesLR": "xy",
        "/table/_i_table/flag/mbounds": "xy",
        "/table/_i_table/flag/mranges": "xy",
        "/table/_i_table/flag/ranges": "xy",
        "/table/_i_table/flag/sorted": "xy",
        "/table/_i_table/flag/sortedLR": "xy",
        "/table/_i_table/flag/zbounds": "xy",
        "/table/_i_table/id/abounds": "xy",
        "/table/_i_table/id/bounds": "xy",
        "/table/_i_table/id/indices": "xy",
        "/table/_i_table/id/indicesLR": "xy",
        "/table/_i_table/id/mbounds": "xy",
        "/table/_i_table/id/mranges": "xy",
        "/table/_i_table/id/ranges": "xy",
        "/table/_i_table/id/sorted": "xy",
        "/table/_i_table/id/sortedLR": "xy",
        "/table/_i_table/id/zbounds": "xy",
        "/table/_i_table/index/abounds": "xy",
        "/table/_i_table/index/bounds": "xy",
        "/table/_i_table/index/indices": "xy",
        "/table/_i_table/index/indicesLR": "xy",
        "/table/_i_table/index/mbounds": "xy",
        "/table/_i_table/index/mranges": "xy",
        "/table/_i_table/index/ranges": "xy",
        "/table/_i_table/index/sorted": "xy",
        "/table/_i_table/index/sortedLR": "xy",
        "/table/_i_table/index/zbounds": "xy",
        "/table/_i_table/label/abounds": "text",
        "/table/_i_table/label/bounds": "text",
        "/table/_i_table/label/indices": "xy",
        "/table/_i_table/label/indicesLR": "xy",
        "/table/_i_table/label/mbounds": "text",
        "/table/_i_table/label/mranges": "text",
        "/table/_i_table/label/ranges": "text",
        "/table/_i_table/label/sorted": "text",
        "/table/_i_table/label/sortedLR": "text",
        "/table/_i_table/label/zbounds": "text",
        "/table/_i_table/value/abounds": "xy",
        "/table/_i_table/value/bounds": "xy",
        "/table/_i_table/value/indices": "xy",
        "/table/_i_table/value/indicesLR": "xy",
        "/table/_i_table/value/mbounds": "xy",
        "/table/_i_table/value/mranges": "xy",
        "/table/_i_table/value/ranges": "xy",
        "/table/_i_table/value/sorted": "xy",
        "/table/_i_table/value/sortedLR": "xy",
        "/table/_i_table/value/zbounds": "xy",
        "/table/_i_table/when/abounds": "xy",
        "/table/_i_table/when/bounds": "xy",
        "/table/_i_table/when/indices": "xy",
        "/table/_i_table/when/indicesLR": "xy",
        "/table/_i_table/when/mbounds": "xy",
        "/table/_i_table/when/mranges": "xy",
        "/table/_i_table/when/ranges": "xy",
        "/table/_i_table/when/sorted": "xy",
        "/table/_i_table/when/sortedLR": "xy",
        "/table/_i_table/when/zbounds": "xy",
        "/table/table": "xy*5,text",
        # Milestone 5b's /variants (before the table adapters)
        "/variants/blocks_table/table": "xy,array*6",
        "/variants/cat_table/meta/cat/meta/_i_table/index/abounds": "xy",
        "/variants/cat_table/meta/cat/meta/_i_table/index/bounds": "xy",
        "/variants/cat_table/meta/cat/meta/_i_table/index/indices": "xy",
        "/variants/cat_table/meta/cat/meta/_i_table/index/indicesLR": "xy",
        "/variants/cat_table/meta/cat/meta/_i_table/index/mbounds": "xy",
        "/variants/cat_table/meta/cat/meta/_i_table/index/mranges": "xy",
        "/variants/cat_table/meta/cat/meta/_i_table/index/ranges": "xy",
        "/variants/cat_table/meta/cat/meta/_i_table/index/sorted": "xy",
        "/variants/cat_table/meta/cat/meta/_i_table/index/sortedLR": "xy",
        "/variants/cat_table/meta/cat/meta/_i_table/index/zbounds": "xy",
        "/variants/cat_table/meta/cat/meta/_i_table/values/abounds": "text",
        "/variants/cat_table/meta/cat/meta/_i_table/values/bounds": "text",
        "/variants/cat_table/meta/cat/meta/_i_table/values/indices": "xy",
        "/variants/cat_table/meta/cat/meta/_i_table/values/indicesLR": "xy",
        "/variants/cat_table/meta/cat/meta/_i_table/values/mbounds": "text",
        "/variants/cat_table/meta/cat/meta/_i_table/values/mranges": "text",
        "/variants/cat_table/meta/cat/meta/_i_table/values/ranges": "text",
        "/variants/cat_table/meta/cat/meta/_i_table/values/sorted": "text",
        "/variants/cat_table/meta/cat/meta/_i_table/values/sortedLR": "text",
        "/variants/cat_table/meta/cat/meta/_i_table/values/zbounds": "text",
        "/variants/cat_table/meta/cat/meta/table": "xy,text",
        "/variants/cat_table/table": "xy*3",
        "/variants/empty_fixed/axis0": "text",
        "/variants/empty_fixed/axis1": "xy",
        "/variants/empty_fixed/block0_items": "text",
        "/variants/empty_fixed/block0_values": "xy",
        "/variants/empty_fixed/block1_items": "text",
        "/variants/empty_fixed/block1_values": "xy",
        "/variants/multicol_fixed/axis0_label0": "xy",
        "/variants/multicol_fixed/axis0_label1": "xy",
        "/variants/multicol_fixed/axis0_level0": "text",
        "/variants/multicol_fixed/axis0_level1": "text",
        "/variants/multicol_fixed/axis1": "xy",
        "/variants/multicol_fixed/block0_items_label0": "xy",
        "/variants/multicol_fixed/block0_items_label1": "xy",
        "/variants/multicol_fixed/block0_items_level0": "text",
        "/variants/multicol_fixed/block0_items_level1": "text",
        "/variants/multicol_fixed/block0_values": "xy",
        "/variants/multicol_fixed/block1_items_label0": "xy",
        "/variants/multicol_fixed/block1_items_label1": "xy",
        "/variants/multicol_fixed/block1_items_level0": "text",
        "/variants/multicol_fixed/block1_items_level1": "text",
        "/variants/multicol_fixed/block1_values": "xy",
        "/variants/multirow_fixed/axis0": "text",
        "/variants/multirow_fixed/axis1_label0": "xy",
        "/variants/multirow_fixed/axis1_label1": "xy",
        "/variants/multirow_fixed/axis1_level0": "text",
        "/variants/multirow_fixed/axis1_level1": "xy",
        "/variants/multirow_fixed/block0_items": "text",
        "/variants/multirow_fixed/block0_values": "xy",
        "/variants/multirow_fixed/block1_items": "text",
        "/variants/multirow_fixed/block1_values": "xy",
        "/variants/series_table/table": "xy*2",
        "/variants/strindex_fixed/axis0": "text",
        "/variants/strindex_fixed/axis1": "text",
        "/variants/strindex_fixed/block0_items": "text",
        "/variants/strindex_fixed/block0_values": "xy",
        "/variants/tz_fixed/axis0": "text",
        "/variants/tz_fixed/axis1": "xy",
        "/variants/tz_fixed/block0_items": "text",
        "/variants/tz_fixed/block0_values": "xy",
        "/variants/tz_fixed/block1_items": "text",
        "/variants/tz_fixed/block1_values": "xy",
        "/variants/tz_fixed/block2_items": "text",
        "/variants/tz_fixed/block2_values": "xy",
        "/variants/tz_fixed/block3_items": "text",
        "/variants/tz_fixed/block3_values": "xy",
        "/variants/tz_fixed/block4_items": "text",
        "/variants/tz_fixed/block4_values": "xy",
        "/variants/tz_fixed/block5_items": "text",
        "/variants/tz_fixed/block5_values": "xy",
    },
    "mat73.mat": {
        "/x": "xy",
    },
    "userblock.h5": {
        "/data": "xy",
    },
    "zoo_external.h5": {
        "/data": "xy",
    },
    "vds_src_0.h5": {
        "/data": "xy",
    },
    "vds_src_1.h5": {
        "/data": "xy",
    },
    "vds_src_2.h5": {
        "/data": "xy",
    },
    "vds_src_3.h5": {
        "/data": "xy",
    },
    "wide_group.h5": {
        "/_pool/d00": "xy",
        "/_pool/d01": "xy",
        "/_pool/d02": "xy",
        "/_pool/d03": "xy",
        "/_pool/d04": "xy",
        "/_pool/d05": "xy",
        "/_pool/d06": "xy",
        "/_pool/d07": "xy",
        "/_pool/d08": "xy",
        "/_pool/d09": "xy",
        "/_pool/d10": "xy",
        "/_pool/d11": "xy",
        "/_pool/d12": "xy",
        "/_pool/d13": "xy",
        "/_pool/d14": "text",
        "/_pool/d15": "text",
        "/_pool/d16": "xy",
        "/_pool/d17": "xy",
        "/_pool/d18": "xy",
        "/_pool/d19": "xy",
        "/_pool/d20": "xy",
        "/_pool/d21": "xy",
        "/_pool/d22": "xy",
        "/_pool/d23": "xy",
        "/_pool/d24": "xy",
        "/_pool/d25": "xy",
        "/_pool/d26": "xy",
        "/_pool/d27": "xy",
        "/_pool/d28": "xy",
        "/_pool/d29": "xy",
        "/_pool/d30": "text",
        "/_pool/d31": "text",
        "/_pool/d32": "xy",
        "/_pool/d33": "xy",
        "/_pool/d34": "xy",
        "/_pool/d35": "xy",
        "/_pool/d36": "xy",
        "/_pool/d37": "xy",
        "/_pool/d38": "xy",
        "/_pool/d39": "xy",
        "/_pool/d40": "xy",
        "/_pool/d41": "xy",
        "/_pool/d42": "xy",
        "/_pool/d43": "xy",
        "/_pool/d44": "xy",
        "/_pool/d45": "xy",
        "/_pool/d46": "text",
        "/_pool/d47": "text",
        "/_pool/d48": "xy",
        "/_pool/d49": "xy",
        "/_pool/d50": "xy",
        "/_pool/d51": "xy",
        "/_pool/d52": "xy",
        "/_pool/d53": "xy",
        "/_pool/d54": "xy",
        "/_pool/d55": "xy",
        "/_pool/d56": "xy",
        "/_pool/d57": "xy",
        "/_pool/d58": "xy",
        "/_pool/d59": "xy",
        "/_pool/d60": "xy",
        "/_pool/d61": "xy",
        "/_pool/d62": "text",
        "/_pool/d63": "text",
        "/deep/l0/l1/l2/l3/l4/l5/…1022/l1023/leaf (5,044 characters)": "xy",
    },
    "bad_base.h5": {
        "/corrupt/fl": "xy",
        "/corrupt/gz": "xy",
        "/g1/small_f8": "xy",
        "/g1/small_i4": "xy",
        "/g1/sub/scalar": "xy",
        "/g1/text": "text",
        "/headers/sibling": "xy",
        "/headers/victim": "xy",
        "/tail/late": "xy",
        "/tail/partial": "xy",
    },
    "bad_filter.h5": {
        "/gz": "xy",
        "/plain": "xy",
    },
}
if ZOO_LONGDOUBLE:  # x86_64 Linux's zoo.h5 also holds /dtypes/longdouble: a plain float column
    GOLDEN = {**GOLDEN, "zoo.h5": {**GOLDEN["zoo.h5"], "/dtypes/longdouble": "xy"}}


#: The reason of each code (contract 4.6's {kind}).
REASONS: Mapping[str, str] = {
    "text": "text",
    "opaque": "opaque bytes",
    "array": "fixed-size arrays",
    "vlen": "variable-length sequences",
    "objref": "object references",
    "regref": "region references",
    "pickle": "pandas Python objects (pickles)",
    "unknown": "values of a type TinyH5 cannot read as numbers",
}
#: Fixture name of each golden file.
FIXTURE_OF: Mapping[str, str] = {
    "zoo.h5": "zoo",
    "big_table.h5": "big_table",
    "huge_sparse.h5": "huge_sparse",
    "huge_contig.h5": "huge_contig",
    "pandas_store.h5": "pandas_store",
    "mat73.mat": "zoo",
    "userblock.h5": "zoo",
    "zoo_external.h5": "zoo",
    "vds_src_0.h5": "zoo",
    "vds_src_1.h5": "zoo",
    "vds_src_2.h5": "zoo",
    "vds_src_3.h5": "zoo",
    "wide_group.h5": "wide_group",
    "bad_base.h5": "bad",
    "bad_filter.h5": "bad",
}
#: The 228 datasets UX2 counted (227 then; ``/series_1e9`` is new; 306 since Milestone 5b's
#: fixture variants): every file but the duplicate VDS sources, wide_group and the bad files.
UX2_FILES = (
    "zoo.h5",
    "big_table.h5",
    "huge_sparse.h5",
    "huge_contig.h5",
    "pandas_store.h5",
    "mat73.mat",
    "userblock.h5",
    "zoo_external.h5",
    "vds_src_0.h5",
)
#: Contract 5.1: plottable kinds and whether they can be X.
KIND_TABLE: Mapping[str, tuple[str | None, bool]] = {
    "float": (None, True),
    "int": (None, True),
    "bool": (None, True),
    "enum": (None, True),
    "bitfield": (None, True),
    "complex": (None, False),
    "datetime64": (None, True),
    "timedelta64": (None, True),
    "pandas_datetime": (None, True),
    "pandas_timedelta": (None, True),
    "cf_time": (None, True),
    "time64": (None, True),
    "unix_time": (None, True),
    "text": ("text", False),
    "vlunicode": ("text", False),
    "opaque": ("opaque bytes", False),
    "array": ("fixed-size arrays", False),
    "vlen": ("variable-length sequences", False),
    "object_ref": ("object references", False),
    "region_ref": ("region references", False),
    "pickled": ("pandas Python objects (pickles)", False),
    "unsupported": ("values of a type TinyH5 cannot read as numbers", False),
}
FORMATS = (
    NumberFormat(),
    NumberFormat(float_mode="fixed", float_decimals=3, int_mode="grouped"),
    NumberFormat(float_mode="scientific", float_decimals=2, int_mode="hex", separator="space"),
)


def runs(items: Sequence[str]) -> str:
    out = []
    for item, group in itertools.groupby(items):
        n = len(list(group))
        out.append(item if n == 1 else f"{item}*{n}")
    return ",".join(out)


def dataset_paths(path: Path) -> list[str]:
    found: list[str] = []

    def visit(name: str, obj: object) -> None:
        if isinstance(obj, h5py.Dataset):
            found.append("/" + name)

    with h5py.File(path, "r") as f:
        f.visititems(visit)
    return found


def loose(value: object) -> Any:
    """``value`` typed as anything: tests pass NumPy scalars where Python ints are declared."""
    return value


def golden_key(path: str) -> str:
    """A dataset path as the golden table writes it (wide_group's 5,000-character path cut)."""
    if len(path) <= 80:
        return path
    return f"{path[:24]}…{path[-15:]} ({len(path):,} characters)"


def code_of(spec: ColumnSpec) -> str:
    reason = pa.plottable(spec)
    if reason is None:
        return "xy" if pa.x_capable(spec) else "y"
    codes = {text: code for code, text in REASONS.items()}
    return codes[reason]


@pytest.fixture(scope="module")
def budget() -> MemoryBudget:
    return MemoryBudget(256 * MiB)


@pytest.fixture(scope="module")
def slicer(budget: MemoryBudget) -> Slicer:
    return Slicer(budget)


def specs_of(
    handle: LocalH5File, slicer: Slicer, path: str
) -> tuple[NodeInfo, tuple[ColumnSpec, ...]]:
    """The column specs of a dataset as the grid builds them (every convention read)."""
    info = slicer.info(handle, path)
    attrs = list_attrs(handle, info.path, read_vlen=True)
    wanted = convention_names(info, (a.name for a in attrs))
    values = {a.name: a.value for a in attrs if a.name in wanted and not a.truncated}
    root = {
        a.name: a.value
        for a in list_attrs(handle, "/", read_vlen=False)
        if a.name in CONVENTION_NAMES and not a.truncated
    }
    return info, column_specs(info, values, root)


def leaf(values: np.ndarray[Any, Any], spec: ColumnSpec) -> np.ndarray[Any, Any]:
    for name in spec.member_path:
        values = values[name]
    return values


def read_series(
    handle: LocalH5File,
    slicer: Slicer,
    info: NodeInfo,
    specs: Sequence[ColumnSpec],
    rows: int,
) -> dict[int, np.ndarray[Any, Any]]:
    """The first ``rows`` values along dimension 0 (index 0 elsewhere) of every plottable
    column, read through the Slicer as the plot reads them: spec index -> 1-D values."""
    assert info.shape is not None
    selection: tuple[int | slice, ...] = (
        slice(0, min(info.shape[0], rows)),
        *([0] * (len(info.shape) - 1)),
    )
    wanted = [s for s in specs if pa.plottable(s) is None]
    fields = None
    if specs[0].member is not None:
        fields = tuple(dict.fromkeys(s.member for s in wanted if s.member is not None))
    result = slicer.read(handle, ReadRequest(info.path, selection, fields=fields))
    with result:
        values = result.array
        return {s.index: np.ascontiguousarray(leaf(values, s)) for s in wanted}


def plottable_datasets(
    handle: LocalH5File, slicer: Slicer, path: Path
) -> Iterator[tuple[NodeInfo, tuple[ColumnSpec, ...]]]:
    for dataset in dataset_paths(path):
        info, specs = specs_of(handle, slicer, dataset)
        if info.is_empty or not info.shape or 0 in info.shape:
            continue
        if any(pa.plottable(s) is None for s in specs):
            yield info, specs


def synthetic(
    kind: ColumnKind, dtype: str | None, *, name: str = "c", time_unit: str | None = None
) -> ColumnSpec:
    """A column spec of ``kind`` reading ``dtype`` (no file)."""
    rd = None if dtype is None else np.dtype(dtype)
    dti = DtypeInfo(
        hdf5_class="float",
        size=8 if rd is None else rd.itemsize,
        short=str(rd),
        long=str(rd),
        numpy=rd,
        read_dtype=rd,
        byte_order="little",
    )
    return ColumnSpec(
        index=0,
        name=name,
        member=None,
        member_path=(),
        kind=kind,
        dtype=dti,
        type_text="",
        tooltip="",
        time_unit=time_unit,
    )


# ---------------------------------------------------------------------------- golden table
@pytest.mark.parametrize("filename", sorted(GOLDEN))
def test_plottable_and_x_capable_golden(
    filename: str, fixtures: FixtureStore, slicer: Slicer, budget: MemoryBudget
) -> None:
    """``plottable`` and ``x_capable`` of every column of every dataset of each ci file; the
    reason strings are the 4.6 kind words; the aggregation dtype is the one numeric_block
    gives."""
    path = fixtures.path(FIXTURE_OF[filename], filename)
    got: dict[str, str] = {}
    with open_file(path, budget) as handle:
        for dataset in dataset_paths(path):
            _, specs = specs_of(handle, slicer, dataset)
            got[golden_key(dataset)] = runs([code_of(s) for s in specs])
            for spec in specs:
                reason = pa.plottable(spec)
                if reason is None:
                    pa.agg_dtype_for(spec)  # every plottable column has one
                else:
                    assert reason in REASONS.values()
                    with pytest.raises(ValueError, match="which cannot be plotted"):
                        pa.agg_dtype_for(spec)
    assert got == GOLDEN[filename]


def test_dataset_states_of_the_ci_fixtures(
    fixtures: FixtureStore, slicer: Slicer, budget: MemoryBudget
) -> None:
    """UX2's count again, with ``/series_1e9`` and Milestone 5b's fixture objects (zoo.h5's
    /netcdf_dsg, pandas_store.h5's /variants: 78 datasets, 38 plottable, 16 zero-size, 24
    without a plottable column): of 306 datasets 157 are plottable and 149 need an empty state
    (77 zero-size, 15 scalar, 1 null, 56 without a plottable column). (UX2's text says 62
    zero-size; its own breakdown sums to 61.) x86_64 Linux's zoo.h5 has one more plottable
    dataset, /dtypes/longdouble."""
    states: dict[str, list[str]] = {}
    for filename in UX2_FILES:
        path = fixtures.path(FIXTURE_OF[filename], filename)
        with open_file(path, budget) as handle:
            for dataset in dataset_paths(path):
                info, specs = specs_of(handle, slicer, dataset)
                if info.is_empty:
                    state = "null"
                elif info.shape == ():
                    state = "scalar"
                elif info.shape is not None and 0 in info.shape:
                    state = "zero-size"
                elif all(pa.plottable(s) is not None for s in specs):
                    state = "no numeric"
                else:
                    state = "plottable"
                states.setdefault(state, []).append(f"{filename}:{dataset}")
    counts = {state: len(paths) for state, paths in states.items()}
    assert counts == {
        "plottable": 157 + ZOO_LONGDOUBLE,
        "zero-size": 77,
        "scalar": 15,
        "null": 1,
        "no numeric": 56,
    }
    assert "huge_sparse.h5:/series_1e9" in states["plottable"]
    assert sum(counts.values()) == 306 + ZOO_LONGDOUBLE


def test_kind_table_of_5_1(fixtures: FixtureStore, slicer: Slicer, budget: MemoryBudget) -> None:
    """Every column kind: plottable or its reason word, and X-capable (bool, enum and
    bitfield yes, complex no), on real fixture columns where a fixture has the kind."""
    seen: dict[str, ColumnSpec] = {}
    for name, filename in (
        ("zoo", "zoo.h5"),
        ("pandas_store", "pandas_store.h5"),
        ("big_table", "big_table.h5"),
    ):
        path = fixtures.path(name, filename)
        with open_file(path, budget) as handle:
            for dataset in dataset_paths(path):
                for spec in specs_of(handle, slicer, dataset)[1]:
                    seen.setdefault(spec.kind, spec)
    # pandas_store.h5's /variants/tz_fixed has a timedelta block since Milestone 5b
    assert set(KIND_TABLE) - set(seen) == {"unsupported"}
    seen["unsupported"] = synthetic("unsupported", None)
    for kind, (reason, x) in KIND_TABLE.items():
        spec = seen[kind]
        assert pa.plottable(spec) == reason, kind
        assert pa.x_capable(spec) is x, kind
    # A plottable kind whose values cannot be read as numbers is refused, never read.
    unreadable: tuple[tuple[ColumnKind, str | None], ...] = (
        ("float", None),
        ("float", "S4"),
        ("time64", "<i8"),
        ("complex", "<f8"),
    )
    for kind, dtype in unreadable:
        assert pa.plottable(synthetic(kind, dtype)) == REASONS["unknown"], (kind, dtype)


# ---------------------------------------------------------------------------- numeric_block
def manifest_values(values: Sequence[Any]) -> list[Any]:
    """The manifest's JSON values: hex float texts, 'nan'/'inf' and [re, im] pairs."""

    def one(v: Any) -> Any:
        if isinstance(v, list):
            return complex(one(v[0]), one(v[1]))
        if isinstance(v, str):
            return float(v) if v in ("nan", "inf", "-inf") else float.fromhex(v)
        return v

    return [one(v) for v in values]


@pytest.fixture(scope="module")
def zoo(fixtures: FixtureStore, budget: MemoryBudget) -> Iterator[LocalH5File]:
    handle = open_file(fixtures.path("zoo", "zoo.h5"), budget)
    yield handle
    handle.close()


@pytest.fixture(scope="module")
def big(fixtures: FixtureStore, budget: MemoryBudget) -> Iterator[LocalH5File]:
    handle = open_file(fixtures.path("big_table", "big_table.h5"), budget)
    yield handle
    handle.close()


@pytest.fixture(scope="module")
def store(fixtures: FixtureStore, budget: MemoryBudget) -> Iterator[LocalH5File]:
    handle = open_file(fixtures.path("pandas_store", "pandas_store.h5"), budget)
    yield handle
    handle.close()


def zoo_column(zoo: LocalH5File, slicer: Slicer, path: str) -> tuple[ColumnSpec, Any]:
    info, specs = specs_of(zoo, slicer, path)
    (spec,) = specs
    return spec, read_series(zoo, slicer, info, specs, 1_000)[0]


@pytest.mark.parametrize(
    ("path", "dtype"),
    [
        ("/dtypes/be_f2", "float32"),
        ("/dtypes/float16", "float32"),
        ("/dtypes/be_f8", "float64"),
        ("/dtypes/float80_raw", "float64"),
        ("/dtypes/be_i4", "int32"),
        ("/dtypes/uint64", "uint64"),
        ("/dtypes/int64", "int64"),
        ("/dtypes/bitfield8", "uint8"),
        ("/dtypes/bitfield16", "uint16"),
        ("/dtypes/be_bitfield16", "uint16"),
        ("/dtypes/enum_i1", "int8"),
        ("/dtypes/enum_u16", "uint16"),
        ("/dtypes/enum_i64", "int64"),
        ("/dtypes/bool", "uint8"),
        ("/dtypes/time_cf", "int64"),
        ("/dtypes/time_cf_ms", "float64"),
        ("/dtypes/datetime64_opaque", "int64"),
        ("/dtypes/timedelta64_opaque", "int64"),
        ("/dtypes/time_unix_d64", "int64"),
    ],
)
def test_numeric_block_per_kind(
    path: str, dtype: str, zoo: LocalH5File, slicer: Slicer, fixtures: FixtureStore
) -> None:
    """Read values to aggregation values, compared with the values the generator wrote
    (the manifest): exact, in native byte order, with NaN/NaT (NAT) kept; datetime64 and
    timedelta64 as int64 counts of their unit, HDF5 TIME as int64 seconds, CF numbers
    unchanged, enums as their base integer without h5py's metadata."""
    spec, values = zoo_column(zoo, slicer, path)
    out = pa.numeric_block(values, spec, Selector.VALUE)
    assert out.dtype == np.dtype(dtype) == pa.agg_dtype_for(spec)
    assert out.dtype.isnative
    assert not out.dtype.metadata
    expected = manifest_values(fixtures.info("zoo")["values"][path])
    if spec.kind == "bool":
        expected = [int(v) for v in expected]
    want = np.array(expected, dtype=dtype)
    assert np.array_equal(out, want, equal_nan=out.dtype.kind == "f"), (out, want)
    if spec.kind == "datetime64":
        assert out[-1] == NAT  # the NaT row


@pytest.mark.parametrize("path", ["/dtypes/be_c16", "/dtypes/complex64", "/dtypes/complex128"])
@pytest.mark.parametrize("part", list(Selector))
def test_numeric_block_of_complex_parts(
    path: str, part: Selector, zoo: LocalH5File, slicer: Slicer, fixtures: FixtureStore
) -> None:
    """Complex values through each part (Magnitude for the default), in the part dtype."""
    spec, values = zoo_column(zoo, slicer, path)
    out = pa.numeric_block(values, spec, part)
    stored = np.array(manifest_values(fixtures.info("zoo")["values"][path]), dtype=values.dtype)
    if part in (Selector.VALUE, Selector.ABS):
        want = np.abs(stored)
    elif part is Selector.PHASE:
        want = np.angle(stored)
    elif part is Selector.REAL:
        want = stored.real
    else:
        want = stored.imag
    assert out.dtype == want.dtype == pa.agg_dtype_for(spec, part)
    assert np.array_equal(out, want, equal_nan=True)


def test_numeric_block_of_pandas_and_pytables_times(
    store: LocalH5File, big: LocalH5File, slicer: Slicer
) -> None:
    """pandas datetime numbers stay int64 counts of their unit; a PyTables Time64 field
    becomes int64 microseconds; a PyTables bool (8-bit bitfield) becomes 0/1; big_table's CF
    nanosecond column keeps its stored int64 numbers."""
    info, specs = specs_of(store, slicer, "/fixed/block3_values")
    raw = read_series(store, slicer, info, specs, 100)[0]
    out = pa.numeric_block(raw, specs[0], Selector.VALUE)
    assert out.dtype == np.int64
    assert np.array_equal(out, raw.astype(np.int64))
    info, specs = specs_of(store, slicer, "/native/table")
    columns = read_series(store, slicer, info, specs, 100)
    by_kind = {s.kind: s for s in specs}
    time64 = by_kind["time64"]
    raw = columns[time64.index]
    out = pa.numeric_block(raw, time64, Selector.VALUE)
    ints = raw.view("<i8").astype(np.int64)
    assert np.array_equal(out, (ints >> 32) * 1_000_000 + (ints & 0xFFFF_FFFF))
    flag = by_kind["bool"]
    assert flag.dtype.read_dtype is not None
    assert flag.dtype.read_dtype.kind == "u"
    out = pa.numeric_block(columns[flag.index], flag, Selector.VALUE)
    assert out.dtype == np.uint8
    assert set(np.unique(out).tolist()) <= {0, 1}
    info, specs = specs_of(big, slicer, "/table")
    ts = next(s for s in specs if s.kind == "cf_time")
    raw = read_series(big, slicer, info, specs, 1_000)[ts.index]
    assert np.array_equal(pa.numeric_block(raw, ts, Selector.VALUE), raw)


def test_numeric_block_refuses_columns_that_cannot_be_plotted() -> None:
    spec = synthetic("text", "S4", name="label")
    with pytest.raises(ValueError, match=re.escape("'label' holds text, which cannot be plotted.")):
        pa.numeric_block(np.array([b"ab"], dtype="S4"), spec, Selector.VALUE)
    with pytest.raises(ValueError, match="cannot be plotted"):
        pa.axis_for(spec, Selector.VALUE)


def test_numeric_block_shapes_views_and_long_doubles() -> None:
    """Any shape is kept; native values come back as views; a float wider than float64
    (long double on Linux) aggregates as float64."""
    spec = synthetic("float", "<f8")
    block = np.arange(12.0).reshape(3, 4)
    out = pa.numeric_block(block, spec, Selector.VALUE)
    assert out.shape == (3, 4)
    assert np.shares_memory(out, block)
    stamps = np.array([0, 1, NAT], dtype=np.int64).view("M8[s]").reshape(3, 1)
    out = pa.numeric_block(stamps, synthetic("datetime64", "M8[s]"), Selector.VALUE)
    assert out.shape == (3, 1)
    assert out.dtype == np.int64
    assert out[2, 0] == NAT
    raw = np.array([1, 2], dtype="<i8").view("V8")
    out = pa.numeric_block(raw, synthetic("unix_time", "V8"), Selector.VALUE)
    assert out.tolist() == [1, 2]
    # long double: float64 on macOS and Windows; wider (and aggregated as float64) on Linux.
    wide = np.array([1.5, -2.0], dtype=np.longdouble)
    out = pa.numeric_block(wide, synthetic("float", wide.dtype.str), Selector.VALUE)
    assert out.dtype == np.float64
    assert out.tolist() == [1.5, -2.0]
    assert pa.agg_dtype_for(synthetic("float", wide.dtype.str)) == np.float64
    # A non-zero byte of an 8-bit bool is True.
    eight = np.array([0, 1, 2, 255], dtype=np.uint8)
    out = pa.numeric_block(eight, synthetic("bool", "u1"), Selector.VALUE)
    assert out.tolist() == [0, 1, 1, 1]


@pytest.mark.parametrize(
    ("kind", "dtype"),
    [
        ("float", "<f8"),
        ("float", "<f2"),
        ("int", "<u8"),
        ("bool", "|b1"),
        ("enum", "<i2"),
        ("bitfield", ">u2"),
        ("complex", "<c8"),
        ("datetime64", "<M8[ns]"),
        ("timedelta64", "<m8[s]"),
        ("time64", "V8"),
        ("unix_time", "V4"),
        ("cf_time", "<f8"),
        ("pandas_datetime", "<i8"),
    ],
)
def test_empty_and_scalar_blocks_of_every_kind(kind: ColumnKind, dtype: str) -> None:
    """A zero-size block and a 0-d value (a scalar dataset) of every plottable kind give
    aggregation values, coordinates and texts of their own shape, without a warning."""
    spec = synthetic(kind, dtype, time_unit="ns" if kind.startswith("pandas") else None)
    axis = pa.axis_for(spec, Selector.VALUE)
    for block in (
        np.empty(0, dtype=dtype),
        np.zeros((), dtype=dtype),
        np.zeros((2, 0), dtype=dtype),
    ):
        agg = pa.numeric_block(block, spec, Selector.VALUE)
        assert agg.shape == block.shape
        assert agg.dtype == pa.agg_dtype_for(spec)
        assert pa.to_coords(agg, axis).shape == block.shape
        assert pa.to_coords(agg, axis, log=True).shape == block.shape
        if axis.kind in ("time", "duration"):
            assert len(pa.time_texts(block, axis)) == block.size
    assert pa.value_text(np.zeros((), dtype=dtype), axis, NumberFormat())


# ---------------------------------------------------------------------------- coordinates
def test_nanosecond_times_relative_to_their_origin_are_exact(
    big: LocalH5File, slicer: Slicer
) -> None:
    """big_table ts (CF nanoseconds since 1970, 2020 timestamps): seconds since the first value
    give back every nanosecond difference exactly; as seconds since 1970 they err by up to
    128 ns [PL11][UX13]."""
    info, specs = specs_of(big, slicer, "/table")
    ts = next(s for s in specs if s.kind == "cf_time")
    agg = pa.numeric_block(
        read_series(big, slicer, info, specs, 65_536)[ts.index], ts, Selector.VALUE
    )
    assert agg.size == 65_536
    origin = int(agg[0])
    axis = pa.axis_for(ts, Selector.VALUE, origin=origin)
    assert axis.kind == "time"
    assert axis.unit_s == (1, 10**9)
    assert axis.cf is not None
    coords = pa.to_coords(agg, axis)
    assert np.array_equal(np.round(coords * 1e9).astype(np.int64), agg - origin)
    assert bool(np.all(np.diff(coords) > 0))
    epoch = pa.to_coords(agg[:4_096], replace(axis, origin=0))
    errors = [
        abs(Fraction(float(c)) * 10**9 - int(v)) for c, v in zip(epoch, agg[:4_096], strict=True)
    ]
    assert 0 < max(errors) <= 128


def write_dataset(path: Path, data: np.ndarray[Any, Any], **attrs: str) -> None:
    with h5py.File(path, "w") as f:
        if data.dtype.kind in "mM":
            data = data.astype(h5py.opaque_dtype(data.dtype))
        dset = f.create_dataset("t", data=data, chunks=(min(len(data), 4_096),))
        for name, value in attrs.items():
            dset.attrs.create(name, value, dtype=h5py.string_dtype("utf-8"))


def _seconds(start: str, stop: str, count: int, unit: str) -> np.ndarray[Any, Any]:
    lo = np.array(start, dtype=f"M8[{unit}]").astype(np.int64)
    hi = np.array(stop, dtype=f"M8[{unit}]").astype(np.int64)
    inner = np.linspace(int(lo), int(hi), count, dtype=np.float64).astype(np.int64)
    return np.unique(np.concatenate([[lo], inner[1:-1], [hi]])).astype(np.int64)


#: (case, values, attributes, the Python datetime of each stored value)
TIME_CASES = {
    "M8[s] up to 9999-12-31": (
        _seconds("0001-01-01T00:00:00", "9999-12-31T23:59:59", 1_000, "s").view("M8[s]"),
        {},
    ),
    "M8[D] from 0001-01-01 to 9999-12-31": (
        _seconds("0001-01-01", "9999-12-31", 1_000, "D").view("M8[D]"),
        {},
    ),
    "CF int32 days since 0001-01-01": (
        np.unique(np.concatenate([np.arange(0, 3_652_059, 997), [3_652_058]])).astype(np.int32),
        {"units": "days since 0001-01-01", "calendar": "proleptic_gregorian"},
    ),
    "M8[us] at 1500-01-01": (
        (
            np.datetime64("1500-01-01T00:00:00", "us").astype(np.int64)
            + np.cumsum(np.arange(1, 2_001) ** 2)
        )
        .astype(np.int64)
        .view("M8[us]"),
        {},
    ),
}


def python_datetime(value: Any, spec: ColumnSpec) -> dt.datetime:
    if spec.kind == "cf_time":
        return dt.datetime(1, 1, 1) + dt.timedelta(days=int(value))
    result = np.datetime64(value).astype("M8[us]").astype(object)
    if isinstance(result, dt.datetime):
        return result
    assert isinstance(result, dt.date)
    return dt.datetime(result.year, result.month, result.day)


@pytest.mark.parametrize("case", list(TIME_CASES))
def test_overflow_safe_times_from_year_1_to_9999(case: str, tmp_path: Path) -> None:
    """Coordinates of times far from 1970 (no nanosecond conversion, rule 28): monotone,
    within 1 µs of Python ``datetime``, without a warning; their texts are exact UTC."""
    values, attrs = TIME_CASES[case]
    write_dataset(tmp_path / "t.h5", values, **attrs)
    budget = MemoryBudget(64 * MiB)
    slicer = Slicer(budget)
    with open_file(tmp_path / "t.h5", budget) as handle:
        info, specs = specs_of(handle, slicer, "/t")
        (spec,) = specs
        stored = read_series(handle, slicer, info, specs, 100_000)[0]
    assert spec.kind == ("cf_time" if attrs else "datetime64")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        agg = pa.numeric_block(stored, spec, Selector.VALUE)
        axis = pa.axis_for(spec, Selector.VALUE, origin=agg[0].item())
        coords = pa.to_coords(agg, axis)
        texts = pa.time_texts(stored, axis)
        ticks = pa.tick_texts([float(coords[0]), float(coords[-1])], axis, 1e-6)
    assert np.all(np.diff(coords) > 0)
    first = python_datetime(stored[0], spec)
    want = np.array([(python_datetime(v, spec) - first) / dt.timedelta(seconds=1) for v in stored])
    assert float(np.max(np.abs(coords - want))) <= 1e-6
    assert texts == format_column(stored, spec, NumberFormat())[0]
    last = python_datetime(stored[-1], spec)
    for tick, instant in zip(ticks, (first, last), strict=True):
        assert np.datetime64(tick.replace(" ", "T"), "us") == np.datetime64(instant, "us"), tick
    assert (
        pa.value_text(stored[-1], axis, NumberFormat())
        == format_cell(stored[-1], spec, NumberFormat())[0]
    )
    assert (
        pa.value_text(agg[-1], axis, NumberFormat())
        == format_cell(stored[-1], spec, NumberFormat())[0]
    )


def test_cf_days_before_1582_need_the_proleptic_calendar() -> None:
    """A standard-calendar reference before 1582-10-15 stays a number (M3's rule), so the CF
    test above uses the proleptic Gregorian calendar, whose origin is far outside int64
    nanoseconds (-6.2e19 ns) and is never converted to them."""
    assert isinstance(parse_cf_units("days since 0001-01-01", "standard"), str)
    axis = parse_cf_units("days since 0001-01-01", "proleptic_gregorian")
    assert not isinstance(axis, str)
    assert axis.epoch_us * 1_000 < -(2**63)


def test_the_int64_float64_switch_at_2_62() -> None:
    """Below 2**62 (values and origin) the difference is taken in int64, exact; at 2**62 and
    beyond in float64 (one rounding), never wrapping; NAT is NaN on both paths."""
    ns = pa.AxisSpec("time", "t", origin=2**62 - 2, unit_s=(1, 10**9), dt_unit="ns")
    exact = pa.to_coords(np.array([2**62 - 2, 2**62 - 1, NAT], dtype=np.int64), ns)
    assert exact[:2].tolist() == [0.0, 1e-9]
    assert math.isnan(exact[2])
    far = pa.AxisSpec("time", "t", origin=-(2**62) + 1, unit_s=(1, 1), dt_unit="s")
    wide = pa.to_coords(np.array([2**62 - 1], dtype=np.int64), far)
    assert wide[0] == float(2**63 - 2)  # an int64 difference just below 2**63, no overflow
    beyond = pa.AxisSpec("time", "t", origin=2**62, unit_s=(1, 10**9), dt_unit="ns")
    rounded = pa.to_coords(np.array([2**62, 2**62 + 1, 2**63 - 1, NAT], dtype=np.int64), beyond)
    assert rounded[0] == 0.0
    assert rounded[1] == 0.0
    assert rounded[2] == pytest.approx((2**63 - 1 - 2**62) / 1e9)
    assert math.isnan(rounded[3])
    low = pa.AxisSpec("duration", "d", origin=0, unit_s=(1, 1), dt_unit="s")
    mixed = pa.to_coords(np.array([-(2**62), 5], dtype=np.int64), low)
    assert mixed.tolist() == [float(-(2**62)), 5.0]
    cf = pa.AxisSpec("time", "t", origin=5, unit_s=(1, 1))
    big = pa.to_coords(np.array([5, 2**64 - 1], dtype=np.uint64), cf)
    assert big[0] == 0.0
    assert big[1] == pytest.approx(2.0**64)
    small = pa.to_coords(np.array([5, 2**62 - 1], dtype=np.uint64), cf)
    assert small.tolist() == [0.0, float(2**62 - 6)]


def test_to_coords_edge_values_never_warn() -> None:
    """Empty, all-NaN, ±Inf, ±1e308, NaT, bool, uint64 near 2**64 and int64 ±2**62 give
    coordinates without a warning; log axes map values <= 0 (and NaN) to NaN [PL17]."""
    number = pa.AxisSpec("number", "n")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert pa.to_coords(np.array([], dtype=np.float64), number).shape == (0,)
        assert np.isnan(pa.to_coords(np.full(4, np.nan), number, log=True)).all()
        edge = np.array([1e308, -1e308, np.inf, -np.inf, 0.0, -0.0, 1e-308])
        log = pa.to_coords(edge, number, log=True)
        assert log[0] == pytest.approx(308.0)
        assert math.isnan(log[1])
        assert log[2] == math.inf
        assert np.isnan(log[3:6]).all()
        assert log[6] == pytest.approx(-308.0)
        ints = pa.to_coords(
            np.array([NAT, -(2**62), 2**62], dtype=np.int64), pa.AxisSpec("integer", "i")
        )
        assert math.isnan(ints[0])
        assert ints[1:].tolist() == [-(2.0**62), 2.0**62]
        assert pa.to_coords(np.array([2**64 - 1], dtype=np.uint64), number)[0] == 2.0**64
        assert pa.to_coords(np.array([True, False]), pa.AxisSpec("bool", "b")).tolist() == [
            1.0,
            0.0,
        ]
        times = pa.AxisSpec("time", "t", origin=0, unit_s=(1, 1), dt_unit="s")
        assert np.isnan(pa.to_coords(np.full(3, NAT, dtype=np.int64), times)).all()
        assert pa.to_coords(np.array([], dtype=np.int64), times).shape == (0,)
        huge = pa.AxisSpec("time", "t", origin=0, unit_s=(3_600, 1))
        assert pa.to_coords(np.array([1e308]), huge)[0] == math.inf
    source = np.array([1.0, 2.0])
    out = pa.to_coords(source, number)
    assert out is not source
    assert not np.shares_memory(out, source)
    with pytest.raises(ValueError, match="no plot coordinates"):
        pa.to_coords(np.array([1 + 1j]), number)


def test_datetime_arrays_and_other_units_on_a_time_axis() -> None:
    """datetime64 arrays are taken as their counts; another unit than the axis' is placed in
    seconds relative to the axis origin; calendar units (months, years) are exact days and
    never wrap."""
    axis = pa.AxisSpec("time", "t", origin=10, unit_s=(1, 1), dt_unit="s")
    stamps = np.array([10, 70], dtype=np.int64).view("M8[s]")
    assert pa.to_coords(stamps, axis).tolist() == [0.0, 60.0]
    minutes = np.array([1, 2], dtype=np.int64).view("M8[m]")
    assert pa.to_coords(minutes, axis).tolist() == [50.0, 110.0]
    months = pa.AxisSpec("time", "t", origin=1, unit_s=(86_400, 1), dt_unit="M")
    coords = pa.to_coords(np.array([1, 2, 13, 2**62, NAT], dtype=np.int64), months)
    assert coords[:3].tolist() == [0.0, 28 * 86_400.0, 365 * 86_400.0]
    assert np.isnan(coords[3:]).all()
    assert pa.tick_texts([0.0, 28 * 86_400.0], months, 86_400.0) == ["1970-02-01", "1970-03-01"]
    years = pa.axis_for(synthetic("datetime64", "M8[Y]"), Selector.VALUE, origin=50)
    assert years.unit_s == (86_400, 1)
    assert years.dt_unit == "Y"
    # 2020 (1970 + 50) is a leap year: 366 days to 2021.
    assert pa.to_coords(np.array([50, 51], dtype=np.int64), years).tolist() == [0.0, 366 * 86_400.0]
    span = pa.axis_for(synthetic("timedelta64", "m8[M]"), Selector.VALUE)
    assert span.kind == "duration"
    assert span.unit_s == (2_629_746, 1)


# ---------------------------------------------------------------------------- axes
def test_axis_for_kinds_titles_and_units(
    zoo: LocalH5File, store: LocalH5File, slicer: Slicer
) -> None:
    """Contract 5.1's axis kinds and 5.3's titles: " (UTC)" on time axes, the complex part's
    suffix, exact seconds per unit, int64/uint64 readouts from stored values."""
    want: Mapping[str, tuple[str, str, tuple[int, int], str, bool]] = {
        "/dtypes/float32": ("number", "Value", (1, 1), "", False),
        "/dtypes/int32": ("integer", "Value", (1, 1), "", False),
        "/dtypes/uint64": ("integer", "Value", (1, 1), "", True),
        "/dtypes/be_bitfield16": ("integer", "Value", (1, 1), "", False),
        "/dtypes/bool": ("bool", "Value", (1, 1), "", False),
        "/dtypes/enum_i64": ("enum", "Value", (1, 1), "", True),
        "/dtypes/complex64": ("number", "Value · |z|", (1, 1), "", False),
        "/dtypes/datetime64_opaque": ("time", "Value (UTC)", (1, 10**9), "ns", False),
        "/dtypes/timedelta64_opaque": ("duration", "Value", (1, 1), "s", False),
        "/dtypes/time_unix_d64": ("time", "Value (UTC)", (1, 1), "s", False),
        "/dtypes/time_cf": ("time", "Value (UTC)", (1, 1), "", False),
        "/dtypes/time_cf_ms": ("time", "Value (UTC)", (1, 1_000), "", False),
        "/netcdf/time": ("time", "Value (UTC)", (3_600, 1), "", False),
    }
    for path, (kind, title, unit_s, dt_unit, exact) in want.items():
        spec = zoo_column(zoo, slicer, path)[0]
        axis = pa.axis_for(spec, Selector.VALUE)
        assert (axis.kind, axis.title, axis.unit_s, axis.dt_unit, axis.exact_ints) == (
            kind,
            title,
            unit_s,
            dt_unit,
            exact,
        ), path
        assert axis.column is spec
        assert (axis.cf is not None) == (spec.kind == "cf_time")
        assert pickle.loads(pickle.dumps(axis)) == axis  # noqa: S301  (our own bytes)
    enum = pa.axis_for(zoo_column(zoo, slicer, "/dtypes/enum_i1")[0], Selector.VALUE, name="colour")
    assert enum.title == "colour"
    assert enum.labels is not None
    assert dict(enum.labels)[0] == "RED"
    spec = zoo_column(zoo, slicer, "/dtypes/be_c16")[0]
    titles = [pa.axis_for(spec, part, name="z").title for part in Selector]
    assert titles == ["z · |z|", "z · |z|", "z · arg z (radians)", "z · Re z", "z · Im z"]
    _, specs = specs_of(store, slicer, "/native/table")
    by_kind = {s.kind: s for s in specs}
    assert pa.axis_for(by_kind["time64"], Selector.VALUE).unit_s == (1, 10**6)
    assert pa.axis_for(by_kind["float"], Selector.VALUE).title == by_kind["float"].name
    _, specs = specs_of(store, slicer, "/fixed/block3_values")
    pandas = pa.axis_for(specs[0], Selector.VALUE, origin=loose(np.int64(7)))
    assert (pandas.kind, pandas.dt_unit, pandas.origin, type(pandas.origin)) == (
        "time",
        "ns",
        7,
        int,
    )
    stamp = np.datetime64("2020-01-01T00:00:01", "s")
    assert (
        pa.axis_for(specs[0], Selector.VALUE, origin=loose(stamp)).origin == 1_577_836_801 * 10**9
    )
    with pytest.raises(ValueError, match="whole count"):
        pa.axis_for(specs[0], Selector.VALUE, origin=0.5)


def test_axis_spec_is_a_validated_frozen_record() -> None:
    axis = pa.AxisSpec(
        "time", "t", origin=loose(np.int64(5)), unit_s=(loose(np.int64(1)), 1000), dt_unit="ms"
    )
    assert type(axis.origin) is int
    assert axis.unit_s == (1, 1000)
    assert type(axis.unit_s[0]) is int
    with pytest.raises(FrozenInstanceError):
        axis.title = "x"  # type: ignore[misc]
    with pytest.raises(ValueError, match="axis kind"):
        pa.AxisSpec("seconds", "t")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="positive"):
        pa.AxisSpec("time", "t", unit_s=(0, 1))
    with pytest.raises(ValueError, match="finite"):
        pa.AxisSpec("time", "t", origin=math.nan)
    with pytest.raises(TypeError):
        pa.AxisSpec("time", "t", origin="0")  # type: ignore[arg-type]
    assert pa.ROW_AXIS.kind == "row"
    assert pa.ROW_AXIS.title == "Row"
    assert pa.AxisSpec("number", "n", part="phase").part is Selector.PHASE  # type: ignore[arg-type]


def ns_axis(stamp: str, title: str) -> pa.AxisSpec:
    origin = int(np.datetime64(stamp, "ns").astype(np.int64))
    return pa.AxisSpec("time", f"{title} (UTC)", origin=origin, unit_s=(1, 10**9), dt_unit="ns")


def test_shared_axis_and_offsets_of_time_series_with_different_origins_and_units() -> None:
    """Two time series of different units share the first one's origin; the second is placed
    by an exact offset (Fractions, one rounding); a CF series in hours joins them; a mix of
    kinds is a number axis where each series stays at its own origin."""
    a = ns_axis("2020-01-01T00:00:00.000000001", "a")
    b_origin = int(np.datetime64("2020-01-01T00:00:10", "s").astype(np.int64))
    b = pa.AxisSpec("time", "b (UTC)", origin=b_origin, unit_s=(1, 1), dt_unit="s")
    hours = parse_cf_units("hours since 2000-01-01 00:00:00")
    assert not isinstance(hours, str)
    c = pa.AxisSpec("time", "c (UTC)", origin=175_320, unit_s=(3_600, 1), cf=hours)
    shared = pa.shared_axis([a, b, c])
    assert (shared.kind, shared.origin, shared.unit_s, shared.dt_unit) == (
        "time",
        a.origin,
        (1, 10**9),
        "ns",
    )
    assert shared.title == "a, b, c (UTC)"
    assert shared.column is None
    assert pa.offset_s(a, shared) == 0.0
    assert pa.offset_s(b, shared) == float(Fraction(9_999_999_999, 10**9))
    assert pa.offset_s(c, shared) == -1e-9
    b_values = np.array([b_origin, b_origin + 5], dtype=np.int64)
    placed = pa.to_coords(b_values, b) + pa.offset_s(b, shared)
    assert placed.tolist() == [9.999999999, 14.999999999]
    ticks = pa.tick_texts([0.0, 9.999999999], shared, 1e-9)
    assert ticks == ["2020-01-01 00:00:00.000000001", "2020-01-01 00:00:10.000000000"]
    d1 = pa.AxisSpec("duration", "d1", origin=90, unit_s=(1, 1), dt_unit="s")
    d2 = pa.AxisSpec("duration", "d2", origin=1_500, unit_s=(1, 1_000), dt_unit="ms")
    durations = pa.shared_axis([d1, d2])
    assert durations.kind == "duration"
    assert pa.offset_s(d2, durations) == -88.5
    number = pa.AxisSpec("number", "n")
    mixed = pa.shared_axis([a, number])
    assert mixed.kind == "number"
    assert mixed.title == "a, n"
    assert pa.offset_s(a, mixed) == 0.0
    assert pa.offset_s(a, number) == 0.0
    assert pa.shared_axis([a]) is a
    assert pa.shared_axis([]) == pa.AxisSpec("number", "")


def test_shared_axis_labels_and_integers() -> None:
    colours = {0: "RED", 1: "GREEN"}
    e1 = pa.AxisSpec("enum", "e1", labels=colours)
    e2 = pa.AxisSpec("enum", "e2", labels=dict(colours), exact_ints=True)
    e3 = pa.AxisSpec("enum", "e3", labels={0: "OFF"})
    assert pa.shared_axis([e1, e2]) == pa.AxisSpec(
        "enum", "e1, e2", labels=colours, exact_ints=True
    )
    assert pa.shared_axis([e1, e3]) == pa.AxisSpec("integer", "e1, e3")
    i1 = pa.AxisSpec("integer", "i", exact_ints=True)
    assert pa.shared_axis([i1, pa.AxisSpec("integer", "i")]) == pa.AxisSpec(
        "integer", "i", exact_ints=True
    )
    assert pa.shared_axis([pa.AxisSpec("bool", "p"), pa.AxisSpec("bool", "q")]).kind == "bool"
    assert pa.shared_axis([pa.AxisSpec("bool", "p"), i1]).kind == "number"
    long = pa.shared_axis([pa.AxisSpec("number", "x" * 80), pa.AxisSpec("number", "y" * 80)])
    assert len(long.title) == 120
    assert long.title.endswith("…")


# ---------------------------------------------------------------------------- ticks
def test_tick_texts_of_a_one_microsecond_span() -> None:
    """A 1 µs span gets UTC ticks to the nanosecond (DateAxisItem gave none [PL16])."""
    axis = ns_axis("2020-01-01T00:00:00", "t")
    ticks = [k * 2e-7 for k in range(6)]
    texts = pa.tick_texts(ticks, axis, 2e-7)
    origin = np.datetime64("2020-01-01T00:00:00", "ns")
    want = [
        np.datetime_as_string(origin + np.timedelta64(200 * k, "ns"), unit="ns").replace("T", " ")
        for k in range(6)
    ]
    assert texts == want
    assert len(set(texts)) == 6
    assert texts[1] == "2020-01-01 00:00:00.000000200"


def test_tick_texts_of_years_minus_2000_and_12000() -> None:
    for year, text in ((-2000, "-2000-01-01"), (12000, "12000-01-01")):
        origin = int(np.datetime64(f"{year}-01-01", "s").astype(np.int64))
        axis = pa.AxisSpec("time", "t", origin=origin, unit_s=(1, 1), dt_unit="s")
        day = 86_400.0
        assert pa.tick_texts([0.0, 2 * day], axis, 2 * day) == [text, text[:-2] + "03"]
        assert pa.tick_texts([0.0, 0.5], axis, 0.5) == [
            f"{text} 00:00:00.000",
            f"{text} 00:00:00.500",
        ]


def test_row_and_integer_ticks_are_exact() -> None:
    """10**10 rows read "10,000,000,000", never "1e+10" [PL15]; fractional and negative rows
    are blank; integer axes write any integer exactly."""
    assert pa.tick_texts([0.0, 1e10, 9_999_999_999.0], pa.ROW_AXIS, 1e9) == [
        "0",
        "10,000,000,000",
        "9,999,999,999",
    ]
    assert pa.tick_texts([1.5, -1.0, 2.0, math.nan, math.inf], pa.ROW_AXIS, 0.5) == [
        "",
        "",
        "2",
        "",
        "",
    ]
    assert pa.tick_texts([26_843_545_599.0], pa.ROW_AXIS, 1.0) == ["26,843,545,599"]
    integer = pa.AxisSpec("integer", "i")
    assert pa.tick_texts([-5.0, 2.0**64, 0.25], integer, 0.25) == [
        "-5",
        "18,446,744,073,709,551,616",
        "",
    ]


def test_bool_enum_number_and_duration_ticks() -> None:
    assert pa.tick_texts([0.0, 1.0, 0.5, 2.0], pa.AxisSpec("bool", "b"), 0.5) == [
        "False",
        "True",
        "",
        "",
    ]
    enum = pa.AxisSpec("enum", "e", labels={0: "RED", 1: "GREEN", 7: "A\nB"})
    assert pa.tick_texts([0.0, 1.0, 2.0, 7.0, 0.5], enum, 1.0) == ["RED", "GREEN", "2", "A\\nB", ""]
    many = pa.AxisSpec("enum", "e", labels={i: f"L{i}" for i in range(pa.ENUM_TICKS_MAX + 1)})
    assert pa.tick_texts([0.0, 1.0], many, 1.0) == ["0", "1"]
    number = pa.AxisSpec("number", "n")
    assert pa.tick_texts([0.0, 0.25, -0.25, 0.5], number, 0.25) == ["0.00", "0.25", "-0.25", "0.50"]
    assert pa.tick_texts([-0.0, 10.0, 20.0], number, 10.0) == ["0", "10", "20"]
    assert pa.tick_texts([1e300, 2e300], number, 1e300) == ["1.0e+300", "2.0e+300"]
    assert pa.tick_texts([1e-7, 2e-7], number, 1e-7) == ["1.0e-07", "2.0e-07"]
    assert pa.tick_texts([math.nan, math.inf], number, 1.0) == ["", ""]
    duration = pa.AxisSpec("duration", "d", origin=0, unit_s=(1, 1), dt_unit="s")
    assert pa.tick_texts([0.0, 4.5, -30.0], duration, 0.5) == ["0.0 s", "4.5 s", "-30.0 s"]
    assert pa.tick_texts([7_384.0, 93_784.5], duration, 0.5) == ["02:03:04.0", "1 d 02:03:04.5"]
    assert pa.tick_texts([7_384.0, 1e300], duration, 3_600.0) == ["02:03:04", ""]


def test_tick_texts_never_raise() -> None:
    """Ticks that no datetime can show (beyond int64 seconds, NaN, ±Inf) are blank; a zero or
    NaN spacing still gives texts."""
    axis = ns_axis("2020-01-01T00:00:00", "t")
    assert pa.tick_texts([1e300, -1e300, math.nan, math.inf, 0.0], axis, 1.0) == [
        "",
        "",
        "",
        "",
        "2020-01-01",
    ]
    assert pa.tick_texts([0.0], axis, 0.0) == ["2020-01-01"]
    assert pa.tick_texts([0.0, 1e-9], axis, 0.0) == [
        "2020-01-01 00:00:00.000000000",
        "2020-01-01 00:00:00.000000001",
    ]
    assert pa.tick_texts([1.0], pa.AxisSpec("number", "n"), math.nan) == ["1"]
    assert pa.tick_texts([], axis, 1.0) == []
    cf = parse_cf_units("days since 0001-01-01", "proleptic_gregorian")
    assert not isinstance(cf, str)
    days = pa.AxisSpec("time", "t", origin=0, unit_s=(86_400, 1), cf=cf)
    assert pa.tick_texts([0.0, 3_652_058 * 86_400.0], days, 86_400.0) == [
        "0001-01-01",
        "9999-12-31",
    ]


# ---------------------------------------------------------------------------- readouts
def as_aggregated(value: Any) -> Any:
    """A stored value as its aggregation value holds it: unchanged, except a float wider than
    float64 (long double on x86_64 Linux), which aggregates as float64 (``agg_dtype_for``):
    its float64 rounding, in the stored type (the readout of an aggregation value is the
    grid's text of that value)."""
    if isinstance(value, np.floating) and value.dtype.itemsize > 8:
        return value.dtype.type(np.float64(value))
    return value


def expected_readout(value: Any, spec: ColumnSpec, axis: pa.AxisSpec, fmt: NumberFormat) -> str:
    """The grid's cell text, with contract 5.1's two additions (enum value, complex part)."""
    text = format_cell(value, spec, fmt)[0]
    if spec.kind == "enum" and spec.labels is not None and int(value) in spec.labels:
        return f"{text} ({int(value)})"
    if spec.kind == "complex":
        part = pa.numeric_block(np.array([value]), spec, axis.part)[0]
        return f"{SYMBOLS[axis.part]} {part_text(part, fmt)} ({text})"
    return text


SYMBOLS: Mapping[Selector, str] = {
    Selector.VALUE: "|z|",
    Selector.ABS: "|z|",
    Selector.PHASE: "arg z",
    Selector.REAL: "Re z",
    Selector.IMAG: "Im z",
}


def part_text(value: Any, fmt: NumberFormat) -> str:
    return format_cell(value, synthetic("float", value.dtype.str), fmt)[0]


@pytest.mark.parametrize(
    ("name", "filename"),
    [("zoo", "zoo.h5"), ("big_table", "big_table.h5"), ("pandas_store", "pandas_store.h5")],
)
def test_value_text_and_time_texts_equal_the_grid(
    name: str, filename: str, fixtures: FixtureStore, slicer: Slicer, budget: MemoryBudget
) -> None:
    """For every plottable column (at most 16 per dataset, 8 values each), in three number
    formats: the readout of a stored value and of its aggregation value is the grid's cell
    text (plus 5.1's enum value and complex part), and the time texts of a block are the
    grid's texts of that block, from stored or aggregation values."""
    path = fixtures.path(name, filename)
    checked = 0
    with open_file(path, budget) as handle:
        for info, specs in plottable_datasets(handle, slicer, path):
            wanted = [s for s in specs if pa.plottable(s) is None][:16]
            columns = read_series(handle, slicer, info, wanted, 8)
            for spec in wanted:
                stored = columns[spec.index]
                agg = pa.numeric_block(stored, spec, Selector.VALUE)
                axis = pa.axis_for(spec, Selector.VALUE)
                for fmt in FORMATS:
                    for i in range(len(stored)):
                        want = expected_readout(stored[i], spec, axis, fmt)
                        assert pa.value_text(stored[i], axis, fmt) == want, (info.path, spec.name)
                        if spec.kind == "complex":
                            assert want.startswith(pa.value_text(agg[i], axis, fmt))
                        else:
                            want = expected_readout(as_aggregated(stored[i]), spec, axis, fmt)
                            assert pa.value_text(agg[i], axis, fmt) == want, (info.path, spec.name)
                if axis.kind in ("time", "duration"):
                    grid = format_column(stored, spec, NumberFormat())[0]
                    assert pa.time_texts(stored, axis) == grid == pa.time_texts(agg, axis)
                checked += 1
    assert checked >= {"zoo": 60, "big_table": 5, "pandas_store": 20}[name]


def test_value_text_of_extreme_and_special_values(tmp_path: Path) -> None:
    """uint64 near 2**64 and int64 extremes are written exactly (grouped as the grid groups
    them), NaN and Inf as the grid writes them, None as "", and rows as "9,999,999,999"."""
    budget = MemoryBudget(64 * MiB)
    slicer = Slicer(budget)
    data = np.array([2**64 - 1, 2**64 - 2, 2**63 + 5], dtype=np.uint64)
    with h5py.File(tmp_path / "u.h5", "w") as f:
        f.create_dataset("t", data=data)
    with open_file(tmp_path / "u.h5", budget) as handle:
        info, specs = specs_of(handle, slicer, "/t")
        stored = read_series(handle, slicer, info, specs, 10)[0]
    axis = pa.axis_for(specs[0], Selector.VALUE)
    assert axis.exact_ints
    grouped = NumberFormat(int_mode="grouped")
    agg = pa.numeric_block(stored, specs[0], Selector.VALUE)
    assert pa.value_text(agg[0], axis, grouped) == "18,446,744,073,709,551,615"
    assert pa.value_text(agg[2], axis, NumberFormat()) == str(2**63 + 5)
    assert pa.value_text(None, axis, grouped) == ""
    number = pa.axis_for(synthetic("float", "<f8"), Selector.VALUE)
    assert [
        pa.value_text(np.float64(v), number, NumberFormat())
        for v in (math.nan, math.inf, -math.inf)
    ] == [
        "NaN",
        "Inf",
        "-Inf",
    ]
    assert pa.value_text(9_999_999_999, pa.ROW_AXIS, NumberFormat()) == "9,999,999,999"
    assert pa.value_text(np.int64(5), pa.ROW_AXIS, NumberFormat()) == "5"
    assert pa.value_text(12.0, pa.ROW_AXIS, NumberFormat()) == "12"
    assert pa.value_text(math.nan, pa.ROW_AXIS, NumberFormat()) == ""
    assert pa.row_text(loose(np.int64(26_843_545_599))) == "26,843,545,599"
    with pytest.raises(ValueError, match="one value"):
        pa.value_text(np.array([1, 2]), number, NumberFormat())


def test_value_text_without_a_column() -> None:
    """A shared axis carries no column: readouts fall back to the axis' own kind (times in
    its unit or CF axis, enum labels with their value, numbers as the grid writes a plain
    dataset of the value's dtype)."""
    fmt = NumberFormat()
    t = ns_axis("2020-01-01T00:00:00", "t")
    stamp = int(np.datetime64("2020-01-01T00:00:00.5", "ns").astype(np.int64))
    assert pa.value_text(stamp, t, fmt) == "2020-01-01 00:00:00.500"
    assert pa.value_text(np.datetime64(stamp, "ns"), t, fmt) == "2020-01-01 00:00:00.500"
    assert pa.value_text(NAT, t, fmt) == "NaT"
    hours = parse_cf_units("hours since 2000-01-01 00:00:00")
    assert not isinstance(hours, str)
    cf = pa.AxisSpec("time", "c", unit_s=(3_600, 1), cf=hours)
    assert pa.value_text(np.float64(6.0), cf, fmt) == "2000-01-01 06:00:00"
    assert pa.value_text(np.float64(1e30), cf, fmt) == "1e+30"
    duration = pa.AxisSpec("duration", "d", unit_s=(1, 1), dt_unit="s")
    assert pa.value_text(1_500, duration, fmt) == "1,500 s"
    assert pa.value_text(np.uint8(1), pa.AxisSpec("bool", "b"), fmt) == "True"
    enum = pa.AxisSpec("enum", "e", labels={0: "RED"})
    assert [pa.value_text(v, enum, fmt) for v in (0, 7, 0.0, 0.5)] == [
        "RED (0)",
        "7",
        "RED (0)",
        "0.5",
    ]
    number = pa.AxisSpec("number", "n")
    assert pa.value_text(np.float32(0.1), number, fmt) == "0.1"
    assert pa.value_text(0.1, number, fmt) == "0.1"
    assert (
        pa.value_text(2**70, pa.AxisSpec("integer", "i"), NumberFormat(int_mode="grouped"))
        == f"{2**70:,}"
    )
    assert (
        pa.value_text(np.int16(-3), pa.AxisSpec("integer", "i"), NumberFormat(int_mode="hex"))
        == "0xfffd"
    )


def test_complex_readouts_name_the_plotted_part(zoo: LocalH5File, slicer: Slicer) -> None:
    """A complex stored value reads "<part> <value> (<stored>)"; its aggregation value
    (a part) reads "<part> <value>" [5.1]."""
    spec, values = zoo_column(zoo, slicer, "/dtypes/complex128")
    fmt = NumberFormat()
    for part, symbol in (
        (Selector.VALUE, "|z|"),
        (Selector.PHASE, "arg z"),
        (Selector.REAL, "Re z"),
        (Selector.IMAG, "Im z"),
    ):
        axis = pa.axis_for(spec, part)
        agg = pa.numeric_block(values, spec, part)
        text = pa.value_text(values[0], axis, fmt)
        assert text == f"{symbol} {float(agg[0])!r} ({format_cell(values[0], spec, fmt)[0]})"
        assert pa.value_text(agg[0], axis, fmt) == f"{symbol} {float(agg[0])!r}"
    assert (
        pa.value_text(values[0], pa.axis_for(spec, Selector.ABS), fmt)
        == "|z| 2.23606797749979 (1.0+2.0j)"
    )


def test_time_texts_need_a_time_axis_and_follow_the_unit() -> None:
    with pytest.raises(ValueError, match="time or duration axis"):
        pa.time_texts(np.array([1.0]), pa.AxisSpec("number", "n"))
    t = pa.AxisSpec("time", "t", unit_s=(1, 1), dt_unit="s")
    assert pa.time_texts(np.array([0, 86_400], dtype=np.int64), t) == ["1970-01-01", "1970-01-02"]
    assert pa.time_texts(np.array([], dtype=np.int64), t) == []
    d = pa.AxisSpec("duration", "d", unit_s=(1, 1), dt_unit="s")
    assert pa.time_texts(np.array([1_500, NAT], dtype=np.int64), d) == ["1,500 s", "NaT"]
    hours = parse_cf_units("hours since 2000-01-01 00:00:00")
    assert not isinstance(hours, str)
    cf = pa.AxisSpec("time", "c", unit_s=(3_600, 1), cf=hours)
    assert pa.time_texts(np.array([0.0, 1.5, np.nan]), cf) == [
        "2000-01-01 00:00:00",
        "2000-01-01 01:30:00",
        "NaN",
    ]
    assert pa.time_texts(np.array([3, 4]), pa.AxisSpec("time", "t")) == ["3", "4"]


def test_part_suffixes() -> None:
    assert [pa.part_suffix(p) for p in Selector] == [
        " · |z|",
        " · |z|",
        " · arg z (radians)",
        " · Re z",
        " · Im z",
    ]
