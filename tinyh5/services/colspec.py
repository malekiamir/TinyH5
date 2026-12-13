"""Grid column specs from type metadata and convention attributes (Qt-free, I/O-free, pure;
thread: any).

:func:`column_specs` gives one :class:`ColumnSpec` per grid column of a dataset: one per leaf
of ``DtypeInfo.flat_fields`` for a compound that is not complex (dotted names, nested compounds
flattened), else one. A spec says which renderer of :mod:`tinyh5.services.cells` draws the
column (its :data:`ColumnKind`), the header's second line and tooltip, enum labels, the time
interpretation and the default width in data-font character cells (contract section 5.2).

Attributes are passed in (the I/O thread reads the fixed-size ones, the worker the
variable-length ones, contract 3.5), so this module never touches HDF5:

* ``attrs``: the dataset's convention attributes by name (:func:`convention_names` says which).
  A value of ``None`` means the attribute could not be read (the worker's ``CONVENTIONS`` reply
  failed): a column that depends on it stays numeric and its header tooltip says
  :data:`UNREAD_CONVENTION_NOTE`.
* ``root_attrs``: the file root's convention attributes (``PYTABLES_FORMAT_VERSION``).
* ``pending``: attribute names the worker is still reading. A column that depends on one is
  ``pending`` (placeholders, the 29-character width of 5.2) and is built as if it were absent.
* ``numbers_for``: logical columns the user switched to "Show Times as Numbers".

Time detection order (contract 4.2.4): NumPy datetime64/timedelta64 read dtypes; pandas fixed
``value_type`` (and index ``kind``) on int64; pandas table ``<col>_dtype`` (and, Milestone 5b,
``index_kind`` for the ``index`` member of a pandas ``table``); CF ``units`` / ``calendar``
(``<field>_units`` / ``<field>_calendar`` for top-level compound fields); HDF5 TIME of 8 bytes
in a PyTables file (root ``PYTABLES_FORMAT_VERSION`` or node ``CLASS`` in
TABLE/ARRAY/CARRAY/EARRAY) as Time64, any other TIME as unix seconds.

:func:`element_spec` (Milestone 5b contract 4.1.5) describes one element of a 1-D array member
(pandas' ``values_block_K`` fields) as a scalar column, with the kind and time hint
:func:`column_specs` would give a top-level member of the element's type: plots and statistics
read such an element through ``ColumnRef.element``.

Milestone 5b wave 2 (contract 4.2.7, 3.6.4-3.6.5, 5.4): :func:`table_column_specs` and
:func:`table_index_spec` describe the columns and the index of a pandas table target from its
plan (``core.adapters.TablePlan``): each spec carries its source (``ColumnSpec.source``, so
plots and statistics read the source dataset, rule 65), its kind from the plan's hints (pandas
times in the stored unit, bools, bytes as text, categorical labels as an enum, pickled columns
as ``"refused"``; values-block elements through :func:`element_spec`) and the tooltips of 5.4.
A CF ``coordinates`` attribute adds the line "CF coordinates: {names}" to every column's header
tooltip, and :func:`pytables_notes` gives the PyTables lines (column names, defaults, indexes)
that ``grid_jobs`` appends to the matching columns.
"""

from __future__ import annotations

import dataclasses
import operator
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any, Final, Literal, NamedTuple

import numpy as np

from tinyh5.core.adapters import REFUSED_COLUMN_REASON, TableColumn, TablePlan, coordinate_names
from tinyh5.core.dtypes import DtypeInfo, FieldInfo, describe_dtype
from tinyh5.core.nodeinfo import NodeInfo, SourceRef
from tinyh5.services.describe import display_text
from tinyh5.services.timefmt import TimeAxis, parse_cf_units

__all__ = [
    "CONVENTION_NAMES",
    "CONVENTION_SUFFIXES",
    "DEFAULT_WIDTH_CHARS",
    "HEADER_TOOLTIP_LINES",
    "PENDING_WIDTH_CHARS",
    "PICKLED_ZONE_NOTE",
    "REFUSED_TYPE_TEXT",
    "TIME_KINDS",
    "UNREAD_CONVENTION_NOTE",
    "ColumnKind",
    "ColumnSpec",
    "Labels",
    "column_specs",
    "column_width",
    "convention_names",
    "coordinates_line",
    "element_spec",
    "pytables_index_kind",
    "pytables_notes",
    "scale_spec",
    "table_column_specs",
    "table_index_spec",
    "with_notes",
]

type ColumnKind = Literal[
    "float",
    "int",
    "bool",
    "enum",
    "bitfield",
    "complex",
    "text",
    "opaque",
    "array",
    "vlen",
    "datetime64",
    "timedelta64",
    "pandas_datetime",
    "pandas_timedelta",
    "cf_time",
    "time64",
    "unix_time",
    "object_ref",
    "region_ref",
    "pickled",
    "vlunicode",
    "unsupported",
    "refused",
]

CONVENTION_NAMES: Final = frozenset(
    {
        "units",
        "calendar",
        "value_type",
        "tz",
        "kind",
        "CLASS",
        "flag_dtype",
        "PSEUDOATOM",
        "_FillValue",
        "missing_value",
        "NAME",
        "PYTABLES_FORMAT_VERSION",
        "TITLE",
        "pandas_type",
        "coordinates",
    }
)
CONVENTION_SUFFIXES: Final = ("_units", "_calendar", "_dtype", "_kind")

#: Kinds whose cells show instants or durations (switchable by "Show Times as Numbers").
TIME_KINDS: Final = frozenset(
    {
        "datetime64",
        "timedelta64",
        "pandas_datetime",
        "pandas_timedelta",
        "cf_time",
        "time64",
        "unix_time",
    }
)
#: Header tooltip of a column whose time attributes the worker could not read (contract 4.6).
UNREAD_CONVENTION_NOTE: Final = "Time units could not be read: the background worker stopped."
#: Width of a pending column: the widest timestamp, so the column never widens (5.2).
PENDING_WIDTH_CHARS: Final = 29
DEFAULT_WIDTH_CHARS: Final = 12
#: Lines of ``DtypeInfo.long`` in a header tooltip.
HEADER_TOOLTIP_LINES: Final = 20

_PYTABLES_CLASSES: Final = frozenset({"TABLE", "ARRAY", "CARRAY", "EARRAY"})
_DATETIME_TYPE_TEXT: Final = "datetime (UTC)"
_DT_UNIT_WIDTH: Final[Mapping[str, int]] = {
    "Y": 10,
    "M": 10,
    "W": 10,
    "D": 10,
    "h": 19,
    "m": 19,
    "s": 19,
    "ms": 23,
    "us": 26,
    "ns": 29,
    "ps": 29,
    "fs": 29,
    "as": 29,
}
_FLOAT_AUTO_WIDTH: Final[Mapping[int, int]] = {2: 10, 4: 19}
_FLOAT64_AUTO_WIDTH: Final = 24
_FILL_NAMES: Final = ("_FillValue", "missing_value")
_MAX_FILL_VALUES: Final = 16
_PICKLE_NOTE: Final = "pandas stores Python objects here as a pickle; TinyH5 does not run pickles."
#: Header line 2 of a pickled pandas column (5.4; its cells read "not loaded").
REFUSED_TYPE_TEXT: Final = "Python objects"
#: A table column's (and the plan's) note when pandas stored its zone as a pickle (rule 75).
PICKLED_ZONE_NOTE: Final = "Times are shown in UTC: pandas stored the time zone as a Python object."
#: Index size of a PyTables index's ``indices`` array → the index kind PyTables names it.
_PYTABLES_INDEX_KINDS: Final[Mapping[int, str]] = {
    1: "ultralight",
    2: "light",
    4: "medium",
    8: "full",
}


class Labels(Mapping[int, str]):
    """Enum value → display label (escaped). Hashable, so a :class:`ColumnSpec` stays
    hashable; picklable."""

    __slots__ = ("_labels",)

    def __init__(self, items: Iterable[tuple[int, str]]) -> None:
        self._labels: dict[int, str] = dict(items)

    def __getitem__(self, key: int) -> str:
        return self._labels[key]

    def get_label(self, key: int) -> str | None:
        """The label of ``key`` or ``None`` (``dict.get`` speed)."""
        return self._labels.get(key)

    def __iter__(self) -> Iterator[int]:
        return iter(self._labels)

    def __len__(self) -> int:
        return len(self._labels)

    def __hash__(self) -> int:
        return hash(frozenset(self._labels.items()))

    def __eq__(self, other: object) -> bool:
        if isinstance(other, Mapping):
            return self._labels == dict(other.items())
        return NotImplemented

    def __repr__(self) -> str:
        return f"Labels({self._labels!r})"


@dataclass(frozen=True, slots=True)
class ColumnSpec:
    """How one grid column is rendered (metadata only)."""

    index: int  #: logical column (leaf order of ``DtypeInfo.flat_fields``; 0 for plain)
    name: str  #: dotted leaf name as stored (``display_text`` it for headers); "" if plain
    member: str | None  #: top-level member holding it (compound) or None
    member_path: tuple[str, ...]  #: nested lookup, e.g. ("pos", "err", "sx")
    kind: ColumnKind
    dtype: DtypeInfo
    type_text: str  #: header line 2: ``DtypeInfo.short``; time columns "datetime (UTC)"
    #: Header tooltip: dotted name, ``DtypeInfo.long`` (first 20 lines), byte offset,
    #: conversion note, time interpretation or the reason it stays numeric.
    tooltip: str
    labels: Mapping[int, str] | None = None  #: enum value → display label
    time_axis: TimeAxis | None = None  #: CF time columns
    time_unit: str | None = None  #: NumPy/pandas unit of the stored values
    fill_values: tuple[object, ...] = ()  #: CF ``_FillValue`` / ``missing_value`` (MUTED)
    pending: bool = False  #: a convention it depends on is read by the worker
    width_chars: int = DEFAULT_WIDTH_CHARS  #: default width in data-font cells (5.2)
    #: Line the cell tooltips add for pandas time columns ("pandas datetime64[ns], tz …").
    time_note: str | None = None
    fill_names: tuple[str, ...] = field(default=())  #: attribute of each ``fill_values`` entry
    #: Milestone 5b: where a table target's column (or index) is stored (rule 65); ``None`` for
    #: a dataset's own columns.
    source: SourceRef | None = None


# ------------------------------------------------------------------------- attribute values
def _text(value: object) -> str | None:
    """A string attribute value as text (``None`` for anything else)."""
    if value is None:
        return None
    if isinstance(value, (bytes, np.bytes_)):
        return bytes(value).decode("utf-8", "replace").rstrip("\x00")
    if isinstance(value, (str, np.str_)):
        return str(value).rstrip("\x00")
    if isinstance(value, np.ndarray) and value.size == 1:
        return _text(value.reshape(-1)[0])
    if isinstance(value, (list, tuple)) and len(value) == 1:
        return _text(value[0])
    return None


def _fills(
    attrs: Mapping[str, object], read_dtype: np.dtype[Any]
) -> tuple[tuple[object, ...], tuple[str, ...]]:
    """CF fill values cast to the column's read dtype (values the cast changes are dropped)."""
    values: list[object] = []
    names: list[str] = []
    for name in _FILL_NAMES:
        raw = attrs.get(name)
        if raw is None or isinstance(raw, (str, bytes)):
            continue
        arr = np.asarray(raw).reshape(-1)[:_MAX_FILL_VALUES]
        if arr.dtype.kind not in "iufb":
            continue
        with np.errstate(all="ignore"):
            try:
                cast = arr.astype(read_dtype)
            except (TypeError, ValueError, OverflowError):
                continue
            same = cast.astype(np.float64) == arr.astype(np.float64)
        for value, keep in zip(cast.tolist(), same.tolist(), strict=True):
            if keep:
                values.append(value)
                names.append(name)
    return tuple(values), tuple(names)


# ------------------------------------------------------------------------- leaves
class _Leaf(NamedTuple):
    dotted: str
    member: str | None
    path: tuple[str, ...]
    offset: int | None  #: None: an element of an array member (no byte offset of its own)
    dtype: DtypeInfo


def _is_struct(dti: DtypeInfo) -> bool:
    return dti.hdf5_class == "compound" and not dti.is_complex


def _walk(
    fields: Iterable[FieldInfo],
    path: tuple[str, ...],
    dotted: str,
    *,
    base: int,
    top: str | None,
    out: list[_Leaf],
) -> None:
    for member in fields:
        here = (*path, member.name)
        name = f"{dotted}.{member.name}" if dotted else member.name
        owner = top if top is not None else member.name
        if _is_struct(member.type):
            _walk(member.type.fields, here, name, base=base + member.offset, top=owner, out=out)
        else:
            out.append(_Leaf(name, owner, here, base + member.offset, member.type))


def _leaves(dti: DtypeInfo) -> list[_Leaf]:
    """Leaves in ``DtypeInfo.flat_fields`` order, with their member paths."""
    if not _is_struct(dti) or not dti.fields:
        return [_Leaf("", None, (), 0, dti)]
    out: list[_Leaf] = []
    _walk(dti.fields, (), "", base=0, top=None, out=out)
    return out


# ------------------------------------------------------------------------- kinds
def _base_kind(dti: DtypeInfo) -> ColumnKind:
    """The renderer of a type with no attribute in play."""
    rd = dti.read_dtype
    if rd is None or dti.unsupported_reason is not None:
        return "unsupported"
    cls = dti.hdf5_class
    if rd.kind == "M":
        return "datetime64"
    if rd.kind == "m":
        return "timedelta64"
    if cls == "time":  # HDF5 TIME: signed seconds (other sizes are shown as bytes)
        return "unix_time" if dti.size in (1, 2, 4, 8) else "opaque"
    if cls == "reference":
        if dti.short == "object reference":
            return "object_ref"
        if dti.short == "region reference":
            return "region_ref"
        return "unsupported"
    if dti.is_complex:
        return "complex"
    if dti.is_bool:
        return "bool"
    if dti.is_enum:
        return "enum" if rd.kind in "iu" else "unsupported"
    if dti.is_bitfield:
        return "bitfield" if rd.kind in "iu" else "opaque"
    if dti.is_string:
        return "text"
    if cls == "array":
        return "array"
    if cls == "vlen":
        return "vlen"
    if cls in ("integer", "float"):
        if rd.kind == "f":
            return "float"
        if rd.kind in "iu":
            return "int"
        return "unsupported"
    if cls in ("opaque", "unknown") and rd.kind == "V":
        return "opaque"
    return "unsupported"


def _dt_unit(text: str, prefix: str) -> str | None:
    """``"datetime64[ns, UTC]"`` → ``"ns"``; ``"datetime64"`` → ``"ns"``; ``None`` if invalid."""
    rest = text[len(prefix) :].strip()
    if not rest:
        return "ns"
    if not (rest.startswith("[") and rest.endswith("]")):
        return None
    unit = rest[1:-1].split(",")[0].strip()
    return unit if unit in _DT_UNIT_WIDTH else None


@dataclass(slots=True)
class _Build:
    """A spec under construction."""

    kind: ColumnKind
    lines: list[str] = field(default_factory=list)
    time_axis: TimeAxis | None = None
    time_unit: str | None = None
    time_note: str | None = None


def _deps(leaf: _Leaf, top_level: bool) -> tuple[str, ...]:
    """Attributes that can change the kind of ``leaf``."""
    dti = leaf.dtype
    rd = dti.read_dtype
    names: list[str] = []
    numeric = (
        rd is not None
        and rd.kind in "iuf"
        and dti.hdf5_class in ("integer", "float")
        and not (dti.is_bool or dti.is_enum or dti.is_bitfield)
    )
    if leaf.member is None:
        if numeric:
            names += ["units", "calendar", "value_type", "kind"]
        if dti.hdf5_class == "vlen":
            names.append("PSEUDOATOM")
    elif top_level:
        if numeric:
            names += [f"{leaf.member}_units", f"{leaf.member}_calendar", f"{leaf.member}_dtype"]
            if leaf.member == "index":
                names.append("index_kind")  # a pandas ``table``'s index (5b)
        if dti.is_bitfield and dti.size == 1:
            names.append(f"{leaf.member}_dtype")
        if _numeric_array(dti):
            # an element of it is typed by ``<member>_dtype`` (``element_spec``, 5b)
            names.append(f"{leaf.member}_dtype")
    if dti.hdf5_class == "time" or (dti.is_bitfield and dti.size == 1):
        names.append("CLASS")
    return tuple(names)


def _time_kind(
    leaf: _Leaf, top_level: bool, attrs: Mapping[str, object], pytables: bool
) -> _Build | None:
    """The time interpretation attributes give ``leaf``, the reason it stays numeric, or
    ``None`` when no attribute is about time."""
    dti = leaf.dtype
    rd = dti.read_dtype
    if rd is None or dti.unsupported_reason is not None:
        return None
    if rd.kind == "M":
        unit = str(np.datetime_data(rd)[0])
        return _Build("datetime64", [f"NumPy datetime64[{unit}], shown in UTC"], time_unit=unit)
    if rd.kind == "m":
        unit = str(np.datetime_data(rd)[0])
        return _Build("timedelta64", [f"NumPy timedelta64[{unit}]"], time_unit=unit)
    if dti.hdf5_class == "time":
        if dti.size == 8 and pytables:
            return _Build(
                "time64",
                ["PyTables Time64: (seconds << 32) | microseconds, shown in UTC"],
                time_unit="us",
            )
        if dti.size in (1, 2, 4, 8):
            return _Build(
                "unix_time", ["HDF5 time: seconds since 1970-01-01, shown in UTC"], time_unit="s"
            )
        return None
    numeric = dti.hdf5_class in ("integer", "float") and rd.kind in "iuf"
    if not numeric or not top_level:
        return None
    is_int64 = rd.kind == "i" and rd.itemsize == 8
    if leaf.member is None:
        for marker, source in (("value_type", "value_type"), ("kind", "kind")):
            text = _text(attrs.get(marker))
            if text is None or not is_int64:
                continue
            tz = _text(attrs.get("tz"))
            built = _pandas(text, f"pandas {source}", tz=tz, table=False)
            if built is not None:
                return built
        units = _text(attrs.get("units"))
        calendar = _text(attrs.get("calendar"))
    else:
        markers = [f"{leaf.member}_dtype"]
        if leaf.member == "index":
            markers.append("index_kind")  # the index of a pandas ``table`` (5b, 4.1.5)
        for marker in markers:
            text = _text(attrs.get(marker))
            if text is None or not is_int64:
                continue
            built = _pandas(text, f"pandas {marker}", tz=None, table=True)
            if built is not None:
                return built
        units = _text(attrs.get(f"{leaf.member}_units"))
        calendar = _text(attrs.get(f"{leaf.member}_calendar"))
    if units is None or " since " not in f" {units.lower()} ":
        return None
    axis = parse_cf_units(units, calendar)
    if isinstance(axis, str):
        kind: ColumnKind = "float" if rd.kind == "f" else "int"
        return _Build(kind, [f"Shown as numbers: {axis}."])
    return _Build(
        "cf_time",
        [f"Times: {axis.units} ({axis.calendar} calendar), shown in UTC"],
        time_axis=axis,
        time_unit="ns" if axis.step_ns < 1_000 else "us",
    )


def _pandas(text: str, source: str, *, tz: str | None, table: bool) -> _Build | None:
    for prefix, kind in (("datetime64", "pandas_datetime"), ("timedelta64", "pandas_timedelta")):
        if not text.startswith(prefix):
            continue
        unit = _dt_unit(text, prefix)
        if unit is None:
            return None
        note = f"pandas {prefix}[{unit}]"
        if kind == "pandas_datetime":
            if tz:
                note += f", tz {display_text(tz)}"
            elif table:
                note += ", time zone not stored outside the pickle"
        line = f"{note} ({source})" + (", shown in UTC" if kind == "pandas_datetime" else "")
        built: ColumnKind = "pandas_datetime" if kind == "pandas_datetime" else "pandas_timedelta"
        return _Build(built, [line], time_unit=unit, time_note=note)
    return None


def _as_numbers(build: _Build, dti: DtypeInfo) -> _Build:
    rd = dti.read_dtype
    kind: ColumnKind = "float" if rd is not None and rd.kind == "f" else "int"
    return _Build(kind, ["Shown as numbers (Show Times as Numbers)."], time_unit=build.time_unit)


# ------------------------------------------------------------------------- widths
def _digits(rd: np.dtype[Any]) -> tuple[int, int]:
    """(plain width, digits of the largest magnitude) of an integer dtype."""
    info = np.iinfo(rd)
    if info.min < 0:
        digits = len(str(-int(info.min)))
        return digits + 1, digits
    digits = len(str(int(info.max)))
    return digits, digits


def _int_width(rd: np.dtype[Any], int_mode: str) -> int:
    if rd.kind in "mMV":  # time values shown as numbers: signed integers of their size
        size = rd.itemsize if rd.itemsize in (1, 2, 4, 8) else 8
        rd = np.dtype(f"i{size}")
    elif rd.kind == "b":
        rd = np.dtype("u1")
    if int_mode == "hex":
        return 2 + 2 * rd.itemsize
    plain, digits = _digits(rd)
    if int_mode == "grouped":
        return plain + (digits - 1) // 3
    return plain


def _float_width(itemsize: int, float_mode: str, decimals: int) -> int:
    if float_mode == "fixed":
        return 10 + decimals
    if float_mode == "scientific":
        return (8 if itemsize >= 8 else 7) + decimals
    return _FLOAT_AUTO_WIDTH.get(itemsize, _FLOAT64_AUTO_WIDTH)


def column_width(
    spec: ColumnSpec, *, float_mode: str = "auto", float_decimals: int = 6, int_mode: str = "plain"
) -> int:
    """Default width of ``spec``'s column in data-font character cells for a number format
    (contract 5.2); ``cells.width_chars`` passes a ``NumberFormat``."""
    width = _kind_width(
        spec.kind,
        spec.dtype.read_dtype,
        labels=spec.labels,
        time_unit=spec.time_unit,
        time_axis=spec.time_axis,
        mode=(float_mode, float_decimals, int_mode),
    )
    return max(width, PENDING_WIDTH_CHARS) if spec.pending else width


def _kind_width(
    kind: ColumnKind,
    rd: np.dtype[Any] | None,
    *,
    labels: Mapping[int, str] | None,
    time_unit: str | None,
    time_axis: TimeAxis | None,
    mode: tuple[str, int, str] = ("auto", 6, "plain"),
) -> int:
    float_mode, decimals, int_mode = mode
    if rd is None:
        return DEFAULT_WIDTH_CHARS
    if kind == "float":
        return _float_width(rd.itemsize, float_mode, decimals)
    if kind == "complex":
        return 2 * _float_width(rd.itemsize // 2, float_mode, decimals) + 2
    if kind == "int":
        return _int_width(rd, int_mode)
    if kind == "bitfield":
        return 2 + 2 * rd.itemsize
    if kind == "bool":
        return 5
    if kind == "enum":
        longest = max((len(label) for label in (labels or {}).values()), default=3)
        return min(max(longest, 3), 32)
    if kind == "text":
        return min(rd.itemsize, 32) if rd.kind == "S" else 24
    if kind == "vlunicode":
        return 24
    if kind == "opaque":
        return 36
    if kind in ("array", "vlen", "pickled", "object_ref", "region_ref"):
        return 32
    if kind in ("datetime64", "pandas_datetime"):
        return _DT_UNIT_WIDTH.get(time_unit or "ns", 29)
    if kind == "cf_time":
        sub_second = time_axis is not None and time_axis.step_ns < 10**9
        return 29 if rd.kind in "iu" and sub_second else 26
    if kind == "time64":
        return 26
    if kind == "unix_time":
        return 19
    if kind in ("timedelta64", "pandas_timedelta"):
        return 20
    return DEFAULT_WIDTH_CHARS


# ------------------------------------------------------------------------- specs
def convention_names(info: NodeInfo, attr_names: Iterable[str]) -> frozenset[str]:
    """The names among ``attr_names`` (a dataset's attributes) that :func:`column_specs` may
    use: :data:`CONVENTION_NAMES`, and ``<member><suffix>`` for each top-level member of a
    compound and each of :data:`CONVENTION_SUFFIXES`."""
    dti = info.dtype_info
    members: frozenset[str] = frozenset()
    if dti is not None and _is_struct(dti):
        members = frozenset(m.name for m in dti.fields)
    found: set[str] = set()
    for name in attr_names:
        if name in CONVENTION_NAMES:
            found.add(name)
            continue
        for suffix in CONVENTION_SUFFIXES:
            if name.endswith(suffix) and name[: -len(suffix)] in members:
                found.add(name)
                break
    return frozenset(found)


def _header_lines(leaf: _Leaf, dti: DtypeInfo) -> list[str]:
    lines: list[str] = []
    if leaf.dotted:
        dotted = leaf.dotted
        lines.append(dotted if dotted.isprintable() else display_text(dotted))
    if "\n" in dti.long:
        long_lines = dti.long.split("\n")
        lines += long_lines[:HEADER_TOOLTIP_LINES]
        if len(long_lines) > HEADER_TOOLTIP_LINES:
            lines.append(f"… {len(long_lines) - HEADER_TOOLTIP_LINES:,} more lines")
    else:
        lines.append(dti.long)
    if leaf.member is not None and leaf.offset is not None:
        lines.append(f"byte offset {leaf.offset:,}")
    if dti.conversion_note:
        lines.append(dti.conversion_note)
    return lines


def _type_text(kind: ColumnKind, dti: DtypeInfo, time_unit: str | None) -> str:
    if kind in ("datetime64", "pandas_datetime", "cf_time", "time64", "unix_time"):
        return _DATETIME_TYPE_TEXT
    if kind in ("timedelta64", "pandas_timedelta"):
        return f"timedelta ({time_unit})" if time_unit else "timedelta"
    return dti.short


def _labels(dti: DtypeInfo) -> Labels | None:
    if not dti.is_enum or dti.enum_labels is None:
        return None
    return Labels((int(k), display_text(v)) for k, v in dti.enum_labels.items())


@dataclass(frozen=True, slots=True)
class _Context:
    """What every column of one dataset shares."""

    attrs: Mapping[str, object]  #: readable attributes (``None`` values dropped)
    unread: frozenset[str]  #: attributes given as ``None``: could not be read
    pending: frozenset[str]
    pytables: bool  #: root PYTABLES_FORMAT_VERSION or a PyTables node CLASS
    coordinates: str | None = None  #: the "CF coordinates: …" tooltip line (5b, 5.4)


def coordinates_line(value: object) -> str | None:
    """5.4's header tooltip line "CF coordinates: {names}" of a CF ``coordinates`` attribute
    value (its names split by ``adapters.coordinate_names``, at most 32, joined with ", "),
    or ``None`` when it names none. Thread: any (pure)."""
    names = coordinate_names(_text(value))
    if not names:
        return None
    return "CF coordinates: " + ", ".join(display_text(n) for n in names)


def _context(
    attrs: Mapping[str, object], root_attrs: Mapping[str, object], pending: frozenset[str]
) -> _Context:
    known = {k: v for k, v in attrs.items() if v is not None and k not in pending}
    unread = frozenset(k for k, v in attrs.items() if v is None and k not in pending)
    pytables = (
        _text(root_attrs.get("PYTABLES_FORMAT_VERSION")) is not None
        or _text(known.get("CLASS")) in _PYTABLES_CLASSES
    )
    coordinates = coordinates_line(known.get("coordinates"))
    return _Context(known, unread, pending, pytables, coordinates)


def _spec(index: int, leaf: _Leaf, ctx: _Context, *, numbers: bool) -> ColumnSpec:
    dti = leaf.dtype
    top_level = leaf.member is None or leaf.path == (leaf.member,)
    waiting: frozenset[str] = frozenset()
    unread: frozenset[str] = frozenset()
    if ctx.pending or ctx.unread:
        deps = _deps(leaf, top_level)
        waiting = ctx.pending.intersection(deps)
        unread = ctx.unread.intersection(deps)
    known = ctx.attrs
    lines = _header_lines(leaf, dti)
    build = (
        _time_kind(leaf, top_level, known, ctx.pytables)
        if known
        or dti.hdf5_class
        in (
            "time",
            "opaque",
        )
        else None
    )
    if build is None:
        build = _Build(_base_kind(dti), [])
        if build.kind == "unsupported" and dti.unsupported_reason:
            build.lines.append(dti.unsupported_reason)
    elif numbers and build.kind in TIME_KINDS:
        build = _as_numbers(build, dti)
    kind = build.kind
    rd = dti.read_dtype
    if kind == "vlen" and leaf.member is None:
        pseudo = _text(known.get("PSEUDOATOM"))
        base = None if rd is None or rd.metadata is None else rd.metadata.get("vlen")
        base_dtype = base if isinstance(base, np.dtype) else None
        if pseudo == "object" and base_dtype is not None and base_dtype.kind == "u":
            kind = "pickled"
            build.lines.append(_PICKLE_NOTE)
        elif pseudo == "vlunicode" and base_dtype is not None and base_dtype.kind in "iu":
            kind = "vlunicode"
            build.lines.append("PyTables vlunicode: UTF-32 code points shown as text.")
    if kind == "bitfield" and dti.size == 1:
        dtype_attr = _text(known.get(f"{leaf.member}_dtype")) if leaf.member else None
        if dtype_attr == "bool" or (dtype_attr is None and ctx.pytables):
            kind = "bool"
            build.lines.append("Boolean stored as an 8-bit bitfield (PyTables, pandas).")
    lines += build.lines
    if ctx.coordinates is not None:
        lines.append(ctx.coordinates)
    if waiting:
        lines.append("The attributes that tell how to show this column are being read.")
    elif unread:
        lines.append(UNREAD_CONVENTION_NOTE)
    fill_values: tuple[object, ...] = ()
    fill_names: tuple[str, ...] = ()
    if leaf.member is None and rd is not None and kind in ("float", "int", "cf_time"):
        fill_values, fill_names = _fills(known, rd)
        for name, value in zip(fill_names, fill_values, strict=True):
            lines.append(f"Fill value ({name}): {value!r}")
    labels = _labels(dti) if kind == "enum" else None
    time_axis = build.time_axis if kind == "cf_time" else None
    width = _kind_width(kind, rd, labels=labels, time_unit=build.time_unit, time_axis=time_axis)
    return ColumnSpec(
        index=index,
        name=leaf.dotted,
        member=leaf.member,
        member_path=leaf.path,
        kind=kind,
        dtype=dti,
        type_text=_type_text(kind, dti, build.time_unit),
        tooltip="\n".join(lines),
        labels=labels,
        time_axis=time_axis,
        time_unit=build.time_unit,
        fill_values=fill_values,
        pending=bool(waiting),
        width_chars=max(width, PENDING_WIDTH_CHARS) if waiting else width,
        time_note=build.time_note if kind in ("pandas_datetime", "pandas_timedelta") else None,
        fill_names=fill_names,
    )


def column_specs(
    info: NodeInfo,
    attrs: Mapping[str, object],
    root_attrs: Mapping[str, object],
    *,
    pending: frozenset[str] = frozenset(),
    numbers_for: frozenset[int] = frozenset(),
) -> tuple[ColumnSpec, ...]:
    """One :class:`ColumnSpec` per grid column of the dataset ``info`` describes. Raises
    ``ValueError`` when ``info`` has no datatype (not a dataset)."""
    dti = info.dtype_info
    if dti is None:
        raise ValueError(f"{info.path} has no datatype: not a dataset")
    ctx = _context(attrs, root_attrs, pending)
    return tuple(
        _spec(i, leaf, ctx, numbers=i in numbers_for) for i, leaf in enumerate(_leaves(dti))
    )


def scale_spec(info: NodeInfo, attrs: Mapping[str, object]) -> ColumnSpec:
    """The spec of a dimension scale's values (its first column; the root's attributes are
    not consulted)."""
    return column_specs(info, attrs, {})[0]


# ------------------------------------------------------------------------- array elements
def _numeric_array(dti: DtypeInfo) -> bool:
    """A fixed-size array whose elements are plain integers or floats (pandas'
    ``values_block_K``)."""
    numpy = dti.numpy
    sub = None if dti.hdf5_class != "array" or numpy is None else numpy.subdtype
    return sub is not None and sub[0].kind in "iuf" and sub[0].fields is None


def element_spec(
    spec: ColumnSpec, element: int, attrs: Mapping[str, object], *, numbers: bool = False
) -> ColumnSpec | None:
    """Element ``element`` of the 1-D array member ``spec`` describes, as a scalar column
    (Milestone 5b contract 4.1.5): its type is ``dtypes.describe_dtype`` of the array's element
    type, its name ``"{member}[{element}]"`` (``spec.name`` is the member's dotted name), and
    its kind and time hint those :func:`column_specs` gives a top-level member of that type
    with ``attrs`` (the dataset's convention attributes, ``None`` values unread): pandas'
    ``<member>_dtype`` makes an int64 element ``pandas_datetime`` / ``pandas_timedelta`` in
    the stored unit, and ``"bool"`` makes a one-byte integer element ``bool``; a bytes element
    is ``text``. ``numbers`` shows a time element as numbers (the grid's "Show Times as
    Numbers").

    ``None`` when ``spec`` is not a readable 1-D array member, or the array's element type is
    not a scalar (a compound, a nested array). ``ValueError`` for an element outside the
    array.
    Thread: any (pure)."""
    i = operator.index(element)
    if isinstance(element, bool):
        raise TypeError("an array element is an int, not a bool")
    numpy = spec.dtype.numpy
    readable = spec.dtype.read_dtype is not None and spec.dtype.unsupported_reason is None
    sub = None if spec.dtype.hdf5_class != "array" or numpy is None else numpy.subdtype
    if sub is None or not readable:
        return None
    base, shape = sub
    if len(shape) != 1 or base.fields is not None or base.subdtype is not None:
        return None
    if not 0 <= i < int(shape[0]):
        name = display_text(spec.name) or "the array"
        raise ValueError(f"element {i:,} is outside the {int(shape[0]):,} elements of {name}")
    dti = describe_dtype(base)
    leaf = _Leaf(f"{spec.name}[{i}]", spec.member, spec.member_path, None, dti)
    ctx = _context(attrs, {}, frozenset())
    out = _spec(spec.index, leaf, ctx, numbers=numbers)
    lines = out.tooltip.split("\n")
    lines.insert(
        1, f"element {i:,} of {display_text(spec.name) or 'the array'} ({spec.dtype.short})"
    )
    rd = dti.read_dtype
    if (
        out.kind in ("int", "bitfield")
        and rd is not None
        and rd.itemsize == 1
        and spec.member is not None
        and _text(ctx.attrs.get(f"{spec.member}_dtype")) == "bool"
    ):
        lines.append("Boolean stored as 8-bit integers (pandas).")
        return dataclasses.replace(
            out,
            kind="bool",
            tooltip="\n".join(lines),
            width_chars=_kind_width("bool", rd, labels=None, time_unit=None, time_axis=None),
        )
    return dataclasses.replace(out, tooltip="\n".join(lines))


# ------------------------------------------------------------------------- pandas tables
_TABLE_KINDS_TABLE_FORMAT: Final = frozenset({"pandas_frame_table", "pandas_series_table"})


def _table_first_line(column: TableColumn) -> str:
    """5.4's first header tooltip line of a table column: where it is stored."""
    name = display_text(column.name)
    source = display_text(column.source)
    if column.member:
        member = display_text(".".join(column.member))
        if column.sub is not None:
            return f"{name} · element {column.sub:,} of field {member} of {source}"
        return f"{name} · field {member} of {source}"
    if column.sub is not None:
        return f"{name} · column {column.sub:,} of {source}"
    return f"{name} · {source}"


def _table_source(plan: TablePlan, source: SourceRef) -> SourceRef | None:
    """A column's source, or ``None`` for a table without rows: pandas keeps an empty fixed
    frame's blocks as ``(1, 1)`` placeholders whose ``shape`` attribute holds the 0, so a ref
    to the source would read one value the table does not have (``tables.column_ref`` then
    offers nothing to plot or count; gate 2, cross test f)."""
    return None if plan.rows == 0 else source


def _source_of(column: TableColumn) -> SourceRef:
    """``core.tables``' SourceRef of a column (as ``NodeInfo.sources`` holds it)."""
    if column.member:
        return SourceRef(column.source, column.member, 0, (0,), column.sub)
    if column.sub is None or column.refused is not None:
        return SourceRef(column.source, (), 0, (0,), None)
    index = (column.sub, 0) if column.axis == 1 else (0, column.sub)
    return SourceRef(column.source, (), column.axis, index, None)


def _time_origin(column: TableColumn, table_format: bool, *, index: bool) -> str:
    """The attribute a pandas time hint came from (the "(…)" of the time line)."""
    if table_format:
        if index:
            return "pandas index_kind"
        member = column.member[0] if column.member else column.name
        return f"pandas {display_text(member)}_dtype"
    return "pandas kind" if index else "pandas value_type"


def _type_lines(dti: DtypeInfo) -> list[str]:
    if "\n" in dti.long:
        long_lines = dti.long.split("\n")
        lines = long_lines[:HEADER_TOOLTIP_LINES]
        if len(long_lines) > HEADER_TOOLTIP_LINES:
            lines.append(f"… {len(long_lines) - HEADER_TOOLTIP_LINES:,} more lines")
        return lines
    return [dti.long]


def _is_int64(dti: DtypeInfo) -> bool:
    rd = dti.read_dtype
    return (
        rd is not None
        and rd.kind == "i"
        and rd.itemsize == 8
        and dti.hdf5_class == "integer"
        and dti.unsupported_reason is None
    )


def _table_build(
    column: TableColumn, dti: DtypeInfo, *, table_format: bool, index: bool, numbers: bool
) -> _Build:
    """Kind, time interpretation and tooltip lines of a scalar table column from its hint."""
    hint = column.hint
    rd = dti.read_dtype
    if hint is not None and hint.startswith(("datetime64", "timedelta64")) and _is_int64(dti):
        origin = _time_origin(column, table_format, index=index)
        built = _pandas(hint, origin, tz=column.tz, table=column.tz_note)
        if built is not None:
            return _as_numbers(built, dti) if numbers else built
    if (
        hint == "bool"
        and rd is not None
        and rd.itemsize == 1
        and rd.kind in "iub"
        and dti.unsupported_reason is None
    ):
        return _Build("bool", ["Boolean stored as 8 bits (pandas)."])
    build = _Build(_base_kind(dti), [])
    if build.kind == "unsupported" and dti.unsupported_reason:
        build.lines.append(dti.unsupported_reason)
    return build


def _zone_lines(column: TableColumn, kind: ColumnKind) -> list[str]:
    if kind not in ("pandas_datetime", "int") or not (
        column.hint is not None and column.hint.startswith("datetime64")
    ):
        return []
    if column.tz is not None:
        return [f"Times in {display_text(column.tz)}"]
    if column.tz_note:
        return [PICKLED_ZONE_NOTE]
    return []


def _refused_spec(
    index: int, column: TableColumn, dti: DtypeInfo, source: SourceRef | None
) -> ColumnSpec:
    name = column.name
    return ColumnSpec(
        index=index,
        name=name,
        member=name,
        member_path=(name,),
        kind="refused",
        dtype=dti,
        type_text=REFUSED_TYPE_TEXT,
        tooltip=REFUSED_COLUMN_REASON,
        width_chars=DEFAULT_WIDTH_CHARS,
        source=source,
    )


def _array_spec(column: TableColumn, element: DtypeInfo, width: int) -> ColumnSpec | None:
    """The spec of the values-block array member that holds ``column`` (``width`` elements of
    ``element``), for :func:`element_spec`."""
    base = element.numpy if element.numpy is not None else element.read_dtype
    if base is None or not column.member:
        return None
    try:
        array = describe_dtype(np.dtype((base, (max(1, width),))))
    except (TypeError, ValueError):
        return None
    member = column.member[-1]
    return ColumnSpec(
        index=0,
        name=member,
        member=member,
        member_path=(member,),
        kind="array",
        dtype=array,
        type_text=array.short,
        tooltip="",
    )


def _element_build(
    column: TableColumn, element: DtypeInfo, width: int, *, numbers: bool
) -> ColumnSpec | None:
    """W1-D's :func:`element_spec` of a values-block element with the plan's hint as the
    member's ``<member>_dtype`` (pandas' own attribute): its kind and time interpretation."""
    spec = _array_spec(column, element, width)
    if spec is None or column.sub is None:
        return None
    attrs: dict[str, object] = {}
    hint = column.hint
    if hint is not None and (hint.startswith(("datetime64", "timedelta64")) or hint == "bool"):
        attrs[f"{spec.member}_dtype"] = hint
    try:
        return element_spec(spec, column.sub, attrs, numbers=numbers)
    except (TypeError, ValueError):
        return None


def _category_labels(
    column: TableColumn, labels: Mapping[str, Mapping[int, str]]
) -> Mapping[int, str] | None:
    if column.hint != "category" or column.categories is None:
        return None
    return labels.get(column.categories)


def _table_spec(  # noqa: PLR0917 (one column's facts)
    index: int,
    column: TableColumn,
    dti: DtypeInfo,
    source: SourceRef | None,
    labels: Mapping[str, Mapping[int, str]],
    widths: Mapping[tuple[str, tuple[str, ...]], int],
    *,
    table_format: bool,
    numbers: bool,
    is_index: bool = False,
) -> ColumnSpec:
    if column.refused is not None:
        return _refused_spec(index, column, dti, source)
    lines = [_table_first_line(column), *_type_lines(dti)]
    if dti.conversion_note:
        lines.append(dti.conversion_note)
    kind: ColumnKind
    time_unit: str | None = None
    time_note: str | None = None
    type_text: str
    enum_labels: Labels | None = None
    built_element = None
    if column.member and column.sub is not None:
        built_element = _element_build(
            column, dti, widths.get((column.source, column.member), column.sub + 1), numbers=numbers
        )
    if built_element is not None:
        kind = built_element.kind
        time_unit = built_element.time_unit
        time_note = built_element.time_note
        type_text = built_element.type_text
        element_lines = _element_lines(built_element)
        if kind in ("pandas_datetime", "pandas_timedelta") and column.hint is not None:
            # element_spec's kind and unit; the zone wording follows the plan (a naive
            # column says nothing of a pickled zone)
            origin = _time_origin(column, table_format, index=is_index)
            worded = _pandas(column.hint, origin, tz=column.tz, table=column.tz_note)
            if worded is not None and worded.kind == kind:
                element_lines = [*worded.lines, *element_lines[1:]]
                time_note = worded.time_note
        lines += element_lines
    else:
        build = _table_build(
            column, dti, table_format=table_format, index=is_index, numbers=numbers
        )
        kind, time_unit, time_note = build.kind, build.time_unit, build.time_note
        lines += build.lines
        type_text = _type_text(kind, dti, time_unit)
    lines += _zone_lines(column, kind)
    if column.hint == "category":
        cats = _category_labels(column, labels)
        if cats is not None and kind == "int":
            kind = "enum"
            enum_labels = Labels(cats.items())
            type_text = "category"
            lines.append(f"pandas categorical with {len(cats):,} categories")
        else:
            lines.append("pandas categorical shown as its codes")
    rd = dti.read_dtype
    width = _kind_width(kind, rd, labels=enum_labels, time_unit=time_unit, time_axis=None)
    member: str | None = None if is_index else column.name
    path: tuple[str, ...] = () if is_index else (column.name,)
    return ColumnSpec(
        index=index,
        name="" if is_index else column.name,
        member=member,
        member_path=path,
        kind=kind,
        dtype=dti,
        type_text=type_text,
        tooltip="\n".join(lines),
        labels=enum_labels,
        time_unit=time_unit,
        width_chars=width,
        time_note=time_note if kind in ("pandas_datetime", "pandas_timedelta") else None,
        source=source,
    )


def _element_lines(spec: ColumnSpec) -> list[str]:
    """The interpretation lines :func:`element_spec` wrote: its tooltip without the header it
    starts with (the dotted name, its "element i of …" line, the type's lines and conversion
    note), which this module writes in 5.4's form itself."""
    dti = spec.dtype
    header = 2 + len(_type_lines(dti)) + (1 if dti.conversion_note else 0)
    return spec.tooltip.split("\n")[header:]


def _member_widths(plan: TablePlan) -> dict[tuple[str, tuple[str, ...]], int]:
    """Elements of each values-block member: one more than the largest element a column of
    the plan names (pandas lists every element of a block as a column)."""
    widths: dict[tuple[str, tuple[str, ...]], int] = {}
    for column in plan.columns:
        if column.member and column.sub is not None:
            key = (column.source, column.member)
            widths[key] = max(widths.get(key, 0), column.sub + 1)
    return widths


def table_column_specs(
    plan: TablePlan,
    info: NodeInfo,
    labels: Mapping[str, Mapping[int, str]],
    *,
    numbers_for: frozenset[int] = frozenset(),
) -> tuple[ColumnSpec, ...]:
    """One :class:`ColumnSpec` per column of the pandas table ``plan`` describes (contract
    4.2.7, 3.6.4), for the table target's synthetic NodeInfo ``info`` (``Slicer.info`` of
    ``adapters.table_target(group)``: a 1-D compound whose members are the columns, by name,
    with ``info.sources`` one per column).

    Each spec reads its member of the synthetic compound (``name``, ``member`` and
    ``member_path`` are the column's name) and carries its ``source`` (rule 65; none for a
    table without rows, whose blocks pandas stores as one-value placeholders). Its kind comes
    from the plan's hint: ``datetime64[unit]`` / ``timedelta64[unit]`` on int64 values give
    ``pandas_datetime`` / ``pandas_timedelta`` in the stored unit (a plain zone adds "Times in
    {zone}", a pickled one the UTC note of rule 75), ``bool`` on one byte gives ``bool``,
    fixed-length bytes are ``text``; a values-block element is :func:`element_spec` of its
    array member with the hint as ``<member>_dtype``; a categorical whose labels ``labels``
    holds (by ``TableColumn.categories``, code → label) is an ``enum`` with type text
    "category"; a pickled column is ``"refused"`` (5.4's tooltip, header line 2 "Python
    objects"). Header tooltips start with 5.4's "{name} · column {j} of {source}" line.
    ``numbers_for`` lists logical columns shown as numbers ("Show Times as Numbers").

    A column whose element type is itself a compound of fields (pandas writes none) is
    described as one spec. Raises ``ValueError`` when ``info`` is not the plan's compound.
    Thread: any (pure)."""
    dti = info.dtype_info
    if dti is None or dti.hdf5_class != "compound":
        raise ValueError(f"{info.path!r} is not the compound of a table target")
    members = {f.name: f.type for f in dti.fields}
    sources = info.sources if len(info.sources) == len(plan.columns) else ()
    widths = _member_widths(plan)
    table_format = plan.kind in _TABLE_KINDS_TABLE_FORMAT
    out: list[ColumnSpec] = []
    for i, column in enumerate(plan.columns):
        element = members.get(column.name)
        if element is None:
            raise ValueError(f"the table compound has no member {column.name!r}")
        source = _table_source(plan, sources[i] if sources else _source_of(column))
        out.append(
            _table_spec(
                i,
                column,
                element,
                source,
                labels,
                widths,
                table_format=table_format,
                numbers=i in numbers_for,
            )
        )
    return tuple(out)


def table_index_spec(
    plan: TablePlan, info: NodeInfo, *, numbers: bool = False
) -> ColumnSpec | None:
    """The spec of a table's row labels (its index, 3.6.4): ``info`` is the NodeInfo of the
    index's read path (a fixed frame's ``axis1`` dataset, or ``Slicer.info`` of the
    table-format target ``"<group>\\x00index"``); the kind follows the index's hint (a pandas
    time in its unit, bytes as text), its ``source`` is the index's SourceRef (none for a table
    without rows). ``None`` when
    the plan has no index (row numbers). Thread: any (pure)."""
    column = plan.index
    dti = info.dtype_info
    if column is None or dti is None:
        return None
    return _table_spec(
        0,
        column,
        dti,
        _table_source(plan, _source_of(column)),
        {},
        {},
        table_format=plan.kind in _TABLE_KINDS_TABLE_FORMAT,
        numbers=numbers,
        is_index=True,
    )


# ------------------------------------------------------------------------- PyTables
def _fill_text(value: object) -> str:
    if isinstance(value, (bytes, np.bytes_, str, np.str_)):
        text = _text(value) or ""
        return '"' + display_text(text) + '"'
    if isinstance(value, np.ndarray) and value.size == 1:
        return _fill_text(value.reshape(-1)[0])
    if isinstance(value, (np.generic, int, float, bool)):
        return display_text(str(value.item() if isinstance(value, np.generic) else value))
    return display_text(repr(value))[:80]


def pytables_index_kind(indices_itemsize: int | None, stored: object = None) -> str:
    """The kind of a PyTables index: its ``kind`` attribute when it has one, else the kind
    the size of its ``indices`` elements stands for (1 ultralight, 2 light, 4 medium, 8 full),
    else "unknown". Thread: any (pure)."""
    text = _text(stored)
    if text:
        return display_text(text)
    if indices_itemsize is not None:
        return _PYTABLES_INDEX_KINDS.get(int(indices_itemsize), "unknown")
    return "unknown"


def pytables_notes(
    fields: Mapping[int, tuple[str, object]], indexed: Mapping[str, tuple[str, int]]
) -> dict[str, str]:
    """5.4's PyTables header tooltip lines by column name (contract 4.2.7, 3.6.5): ``fields``
    maps ``n`` to ``(FIELD_n_NAME, FIELD_n_FILL)`` ("PyTables column {n} '{name}' · default
    {fill}"; a text default is quoted), ``indexed`` maps an indexed column to ``(kind,
    optlevel)`` of its ``_i_<table>`` index ("Indexed ({kind} index, optimisation level
    {optlevel})"; a negative ``optlevel``, not stored, is left out). The lines of one column
    are joined with a newline. Thread: any (pure)."""
    lines: dict[str, list[str]] = {}
    for n in sorted(fields):
        name, fill = fields[n]
        lines.setdefault(name, []).append(
            f"PyTables column {n} '{display_text(name)}' · default {_fill_text(fill)}"
        )
    for name in sorted(indexed):
        kind, optlevel = indexed[name]
        level = f", optimisation level {optlevel}" if optlevel >= 0 else ""
        lines.setdefault(name, []).append(f"Indexed ({display_text(kind)} index{level})")
    return {name: "\n".join(text) for name, text in lines.items()}


def with_notes(columns: tuple[ColumnSpec, ...], notes: Mapping[str, str]) -> tuple[ColumnSpec, ...]:
    """``columns`` with the lines ``notes`` holds for their top-level member appended to their
    header tooltips (:func:`pytables_notes`; ``AdapterFacts.column_notes`` keeps them for a
    view that rebuilds its specs). A spec that already ends with its note is left as it is.
    Thread: any (pure)."""
    if not notes:
        return columns
    out: list[ColumnSpec] = []
    for column in columns:
        note = notes.get(column.member) if column.member is not None else None
        if note is None or column.tooltip.endswith(note):
            out.append(column)
        else:
            out.append(dataclasses.replace(column, tooltip=f"{column.tooltip}\n{note}"))
    return tuple(out)
