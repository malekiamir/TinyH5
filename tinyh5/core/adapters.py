"""pandas HDFStore tables and CF coordinates from plain metadata (pure: no HDF5 access).

Thread: any. This module imports only the standard library, NumPy and the pure core modules
(R14): a child's datatype reaches it as the plain :class:`ChildType` record that
``core/tables.py`` builds from a ``DtypeInfo``, so no h5py module is named here, not even for
type checking.

* **Table targets.** A pandas key's group is shown as one table through the path
  ``"<group path>\\x00<part>"`` (:func:`table_target`, :func:`split_target`). HDF5 names cannot
  hold a NUL, so no object of a file has such a path; only the Slicer resolves one (5b rule 64).
* **Protocol-0 literals.** pandas keeps some metadata (``index_cols``, ``values_block_K_kind``
  name lists, ``info``) as protocol-0 pickles of plain values. :func:`decode_p0_literal` reads
  the literal opcodes only (``( l t d p g V S I L F N a s .``) and refuses everything that
  names or calls Python code (GLOBAL ``c``, REDUCE ``R``, BUILD ``b``, INST ``i``, OBJ ``o``,
  PERSID ``P`` and every binary opcode). Its memo GET fetches only a ``str``, ``int``,
  ``float``, ``bool`` or ``None``, so a result is always a finite tree: a self-containing list
  (``b'(lp0\\ng0\\na.'``) or a doubling graph of shared lists is refused, never built. Nothing is
  ever unpickled (5b rule 63).
* **Plans.** :func:`label_paths` names the small label datasets a plan reads first (column
  names, MultiIndex levels and codes, categorical labels), refusing early what cannot be
  bounded (too many sources, labels over :data:`TABLE_LABELS_MAX_BYTES`, variable-length
  labels). :func:`plan_table` maps every column of a fixed frame (``blockK_values``), a fixed
  series, or a table-format frame or series (the ``table`` compound and its ``values_block_K``
  array members) to the dataset, member and element that hold it, with its time hint, zone and
  categorical labels, or raises :class:`TableRefused` with the Summary's reason (5.4).
* **Coordinates.** :func:`coordinate_names` splits a CF ``coordinates`` attribute and
  :func:`choose_row_coordinate` picks the time-like one.

Facts the plans rely on (pandas 3.1 / PyTables 3.11, ``pandas_store.h5``, read with h5py):
fixed frames store each dtype block as ``blockK_values`` of shape ``(n, k)`` with
``transposed = 1`` (``(k, n)`` with ``transposed = 0``), their column names in ``blockK_items``
and ``axis0`` (or ``*_levelL`` / ``*_labelL`` for MultiIndex columns, whose block order differs
from ``axis0``'s), their index in ``axis1`` (``kind`` gives ``datetime64[us]``, ``tz`` a plain
zone name or a GLOBAL pickle); object blocks are 1-element VLARRAYs with
``PSEUDOATOM = "object"`` (pickles, never read); an empty frame keeps ``(1, 1)`` placeholder
blocks whose ``shape`` attribute (a protocol-0 tuple) holds a 0. Table-format frames keep one
compound ``table`` whose ``values_block_K`` members are ``(m,)`` arrays named by the
``values_block_K_kind`` literal list.
"""

from __future__ import annotations

import codecs
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Final, Literal

import numpy as np

from tinyh5.core.util import MiB

__all__ = [
    "CATEGORY_LABELS_MAX",
    "CHILD_ATTRS",
    "CHILD_ATTR_MAX",
    "COORDINATE_NAMES_MAX",
    "MULTI_SEP",
    "P0_MAX_BYTES",
    "P0_MAX_DEPTH",
    "P0_MAX_DIGITS",
    "P0_MAX_ITEMS",
    "PLAN_ATTR_MAX_BYTES",
    "REFUSED_COLUMN_REASON",
    "TABLE_LABELS_MAX_BYTES",
    "TABLE_MAX_CHILDREN",
    "TABLE_MAX_COLUMNS",
    "TABLE_MAX_SOURCES",
    "TABLE_SEP",
    "ChildMeta",
    "ChildType",
    "LiteralRefused",
    "TableColumn",
    "TableKind",
    "TablePart",
    "TablePlan",
    "TableRefused",
    "child_attr_names",
    "choose_row_coordinate",
    "coordinate_names",
    "decode_p0_literal",
    "group_attr_names",
    "is_table_target",
    "label_paths",
    "metadata_reason",
    "p0_names",
    "plan_table",
    "split_target",
    "table_kind",
    "table_target",
]

TABLE_SEP: Final = "\x00"
type TablePart = Literal["table", "index"]
type TableKind = Literal[
    "pandas_frame", "pandas_series", "pandas_frame_table", "pandas_series_table"
]
#: Columns of one table (cut 1.3 #10).
TABLE_MAX_COLUMNS: Final = 100_000
#: Datasets one table is stored in (pandas makes one block per dtype: real frames have a few).
TABLE_MAX_SOURCES: Final = 256
#: Links of a key's group; more is refused before any child is described (3.6.2), so one plan
#: stays a short I/O job (about 50 µs per child described).
TABLE_MAX_CHILDREN: Final = 1_024
#: Stored bytes of the label datasets one plan reads (column names, levels, codes, categories),
#: and characters of the column names one plan makes (joined MultiIndex levels, names a
#: protocol-0 memo GET repeats): over either, the frame is shown as raw HDF5.
TABLE_LABELS_MAX_BYTES: Final = 4 * MiB
#: Categories whose labels are read; a larger set shows its codes (cut 1.3 #9).
CATEGORY_LABELS_MAX: Final = 4_096
#: Names of one CF ``coordinates`` attribute that are used.
COORDINATE_NAMES_MAX: Final = 32
#: Bytes of one protocol-0 literal :func:`decode_p0_literal` reads.
P0_MAX_BYTES: Final = 65_536
#: Items of one literal: every list, tuple and dict item and every memo entry counts.
P0_MAX_ITEMS: Final = 100_000
#: Nesting of containers in one literal (a list of numbers is 1 deep).
P0_MAX_DEPTH: Final = 32
#: Characters of one ``I``, ``L`` or ``F`` number (and of one memo index).
P0_MAX_DIGITS: Final = 64
#: Bytes of one child attribute a plan reads.
CHILD_ATTR_MAX: Final = P0_MAX_BYTES
#: Bytes of all attributes one plan reads (group and children together).
PLAN_ATTR_MAX_BYTES: Final = 1 * MiB
#: MultiIndex column levels joined into one name.
MULTI_SEP: Final = " / "
#: Attribute names a plan reads on a key's children (3.6.2 #1). The three ``*_`` entries stand
#: for ``<member>_dtype``, ``<member>_kind`` and ``<member>_meta`` of each top-level member of a
#: table-format ``table`` compound (:func:`child_attr_names` expands them).
CHILD_ATTRS: Final[frozenset[str]] = frozenset(
    {
        "kind",
        "value_type",
        "tz",
        "CLASS",
        "PSEUDOATOM",
        "name",
        "index_class",
        "transposed",
        "shape",
        "index_kind",
        "NROWS",
        "*_dtype",
        "*_kind",
        "*_meta",
    }
)
#: The column's reason when pandas stored it as pickles (5.4, refused column tooltip).
REFUSED_COLUMN_REASON: Final = (
    "pandas stored this column as Python pickles. TinyH5 never loads pickles, so its values "
    "are not shown; read it with pandas."
)

_KINDS: Final[Mapping[str, TableKind]] = {
    "frame": "pandas_frame",
    "series": "pandas_series",
    "frame_table": "pandas_frame_table",
    "series_table": "pandas_series_table",
}
_TABLE_FORMATS: Final[frozenset[str]] = frozenset({"pandas_frame_table", "pandas_series_table"})
_PARTS: Final[frozenset[str]] = frozenset({"table", "index"})
#: Group attributes a plan reads besides the per-block ones of :func:`group_attr_names`.
_GROUP_ATTRS: Final = (
    "pandas_type",
    "ndim",
    "nblocks",
    "name",
    "axis0_variety",
    "axis0_nlevels",
    "axis1_variety",
    "axis1_nlevels",
    "index_variety",
    "index_nlevels",
    "index_cols",
    "non_index_axes",
    "info",
)
_SIMPLE_CHILD_ATTRS: Final = tuple(sorted(name for name in CHILD_ATTRS if not name.startswith("*")))
_MEMBER_SUFFIXES: Final = tuple(sorted(name[1:] for name in CHILD_ATTRS if name.startswith("*")))
_DATETIME_RE: Final = re.compile(r"(datetime64|timedelta64)(?:\[([A-Za-z]{1,2})\])?")
_TIME_UNITS: Final = frozenset({"Y", "M", "W", "D", "h", "m", "s", "ms", "us", "ns"})
_ZONE_RE: Final = re.compile(r"[A-Za-z0-9_+\-/:.]{1,64}")
_CF_TIME_RE: Final = re.compile(r"\s*[A-Za-z]+\s+since\s+\S", re.IGNORECASE)
_INT_RE: Final = re.compile(r"[+-]?\d+")
_FLOAT_RE: Final = re.compile(
    r"[+-]?(?:(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?|inf|infinity|nan)", re.IGNORECASE
)
_INDEX_PICKLED_NOTE: Final = "Rows are numbered: pandas stored the index as Python objects."
_MULTI_ROWS_NOTE: Final = "Rows are numbered: the index has several levels (pandas MultiIndex)."
_ZONE_NOTE: Final = "Times are shown in UTC: pandas stored the time zone as a Python object."
_TZ_KEY: Final = b"Vtz\n"


# --------------------------------------------------------------------------- table targets
def _normalize(path: str) -> str:
    """As ``nodeinfo.normalize_path`` (which this pure module cannot import)."""
    return "/" + "/".join(p for p in path.split("/") if p and p != ".")


def table_target(group: str, part: TablePart = "table") -> str:
    """``"<normalized group>\\x00<part>"``: the path the Slicer resolves to a table view of the
    pandas key at ``group``. ``ValueError`` for a group holding a NUL or an unknown part."""
    given: object = group
    if not isinstance(given, str) or TABLE_SEP in given:
        raise ValueError(f"a table target needs a group path without NUL, not {group!r}")
    if part not in _PARTS:
        raise ValueError(f"a table target's part is 'table' or 'index', not {part!r}")
    return _normalize(group) + TABLE_SEP + part


def split_target(path: str) -> tuple[str, TablePart] | None:
    """``(group, part)`` of a table target, or ``None`` for an ordinary path (or a path
    holding a NUL that is not a well-formed target: HDF5 then refuses it as a name)."""
    given: object = path
    if not isinstance(given, str) or TABLE_SEP not in given:
        return None
    group, _, part = path.partition(TABLE_SEP)
    if TABLE_SEP in part or part not in _PARTS:
        return None
    return _normalize(group), "table" if part == "table" else "index"


def is_table_target(path: str) -> bool:
    return split_target(path) is not None


def table_kind(pandas_type: str | None) -> TableKind | None:
    """The table kind of a ``pandas_type`` attribute (``frame``, ``series``, ``frame_table``,
    ``series_table``); ``None`` for anything else (other pandas storers, absent)."""
    if pandas_type is None:
        return None
    return _KINDS.get(pandas_type)


# ------------------------------------------------------------------- protocol-0 literals
class LiteralRefused(ValueError):
    """A protocol-0 attribute that is not a plain literal (or not well formed)."""


class _Mark:
    __slots__ = ()


_MARK: Final = _Mark()
type _Slot = tuple[object, int]  # (value, container depth: 0 for scalars)


def _line(raw: bytes, pos: int) -> tuple[bytes, int]:
    end = raw.find(b"\n", pos)
    if end < 0:
        raise LiteralRefused("an argument is not terminated by a newline")
    return raw[pos:end], end + 1


def _digits(text: bytes, what: str) -> int:
    if len(text) > P0_MAX_DIGITS:
        raise LiteralRefused(f"{what} has more than {P0_MAX_DIGITS} characters")
    word = text.decode("ascii")
    if not _INT_RE.fullmatch(word):
        raise LiteralRefused(f"{what} is not an integer")
    return int(word)


def _float(text: bytes) -> float:
    if len(text) > P0_MAX_DIGITS:
        raise LiteralRefused(f"a float has more than {P0_MAX_DIGITS} characters")
    word = text.decode("ascii")
    if not _FLOAT_RE.fullmatch(word):
        raise LiteralRefused("a float is not a number")
    return float(word)


def _quoted(text: bytes) -> str:
    if len(text) < 2 or text[:1] not in (b"'", b'"') or text[-1:] != text[:1]:
        raise LiteralRefused("a STRING argument is not quoted")
    raw, _ = codecs.escape_decode(text[1:-1])
    return bytes(raw).decode("utf-8", "surrogateescape")


def _is_scalar(value: object) -> bool:
    return value is None or isinstance(value, (str, int, float, bool))


def _pop_to_mark(stack: list[_Slot | _Mark]) -> list[_Slot]:
    items: list[_Slot] = []
    while stack:
        top = stack.pop()
        if isinstance(top, _Mark):
            items.reverse()
            return items
        items.append(top)
    raise LiteralRefused("no MARK on the stack")


def _top(stack: list[_Slot | _Mark]) -> _Slot:
    top = stack[-1] if stack else _MARK
    if isinstance(top, _Mark):
        raise LiteralRefused("the stack is empty")
    return top


def _pop(stack: list[_Slot | _Mark]) -> _Slot:
    top = _top(stack)
    stack.pop()
    return top


def _deeper(depth: int) -> int:
    if depth > P0_MAX_DEPTH:
        raise LiteralRefused(f"containers are nested more than {P0_MAX_DEPTH} deep")
    return depth


def _decode(raw: bytes) -> object:
    stack: list[_Slot | _Mark] = []
    memo: dict[int, _Slot] = {}
    items = 0
    pos = 0
    size = len(raw)

    def count(n: int) -> None:
        nonlocal items
        items += n
        if items > P0_MAX_ITEMS:
            raise LiteralRefused(f"more than {P0_MAX_ITEMS:,} items")

    while pos < size:
        op = raw[pos : pos + 1]
        pos += 1
        if op == b"(":
            stack.append(_MARK)
        elif op in (b"l", b"t"):
            slots = _pop_to_mark(stack)
            count(len(slots))
            depth = _deeper(1 + max((d for _, d in slots), default=0))
            values = [v for v, _ in slots]
            stack.append((values if op == b"l" else tuple(values), depth))
        elif op == b"d":
            slots = _pop_to_mark(stack)
            if len(slots) % 2:
                raise LiteralRefused("a DICT holds an odd number of items")
            count(len(slots) // 2)
            depth = _deeper(1 + max((d for _, d in slots), default=0))
            mapping: dict[Any, object] = {}
            for i in range(0, len(slots), 2):
                mapping[slots[i][0]] = slots[i + 1][0]  # unhashable keys raise TypeError
            stack.append((mapping, depth))
        elif op == b"a":
            value, vdepth = _pop(stack)
            target, tdepth = _top(stack)
            if not isinstance(target, list):
                raise LiteralRefused("APPEND to something that is not a list")
            count(1)
            target.append(value)
            stack[-1] = (target, _deeper(max(tdepth, vdepth + 1)))
        elif op == b"s":
            value, vdepth = _pop(stack)
            key, kdepth = _pop(stack)
            target, tdepth = _top(stack)
            if not isinstance(target, dict):
                raise LiteralRefused("SETITEM on something that is not a dict")
            count(1)
            target[key] = value
            stack[-1] = (target, _deeper(max(tdepth, vdepth + 1, kdepth + 1)))
        elif op == b"p":
            arg, pos = _line(raw, pos)
            index = _digits(arg, "a memo index")
            count(1)
            memo[index] = _top(stack)
        elif op == b"g":
            arg, pos = _line(raw, pos)
            index = _digits(arg, "a memo index")
            if index not in memo:
                raise LiteralRefused(f"memo entry {index} was never stored")
            slot = memo[index]
            if not _is_scalar(slot[0]):
                raise LiteralRefused("a GET fetches a container (shared or cyclic structure)")
            stack.append(slot)
        elif op == b"V":
            arg, pos = _line(raw, pos)
            stack.append((arg.decode("raw_unicode_escape"), 0))
        elif op == b"S":
            arg, pos = _line(raw, pos)
            stack.append((_quoted(arg), 0))
        elif op == b"I":
            arg, pos = _line(raw, pos)
            if arg == b"00":
                stack.append((False, 0))
            elif arg == b"01":
                stack.append((True, 0))
            else:
                stack.append((_digits(arg, "an INT"), 0))
        elif op == b"L":
            arg, pos = _line(raw, pos)
            stack.append((_digits(arg.removesuffix(b"L"), "a LONG"), 0))
        elif op == b"F":
            arg, pos = _line(raw, pos)
            stack.append((_float(arg), 0))
        elif op == b"N":
            stack.append((None, 0))
        elif op == b".":
            if raw[pos:].strip(b"\x00 \t\r\n"):
                raise LiteralRefused("bytes follow the STOP opcode")
            if len(stack) != 1 or isinstance(stack[0], _Mark):
                raise LiteralRefused("STOP with no single result on the stack")
            return stack[0][0]
        else:
            raise LiteralRefused(f"opcode {op!r} is not a plain literal")
    raise LiteralRefused("no STOP opcode")


def decode_p0_literal(raw: bytes) -> object:
    """The value of a protocol-0 pickle of plain literals: lists, tuples, dicts, ``str``,
    ``int``, ``float``, ``bool`` and ``None``, as a finite, acyclic tree of at most
    :data:`P0_MAX_ITEMS` items, nested at most :data:`P0_MAX_DEPTH` deep. Any other opcode, a
    memo GET of a container, a number longer than :data:`P0_MAX_DIGITS`, more than
    :data:`P0_MAX_BYTES` bytes, and every parse error raise :class:`LiteralRefused` (no other
    exception escapes). Never imports ``pickle`` (5b rule 63)."""
    data: object = raw
    if isinstance(data, (bytearray, memoryview)):
        data = bytes(data)
    if not isinstance(data, bytes):
        raise LiteralRefused(f"a literal is bytes, not {type(raw).__name__}")
    if len(data) > P0_MAX_BYTES:
        raise LiteralRefused(f"the literal has more than {P0_MAX_BYTES:,} bytes")
    try:
        return _decode(data)
    except LiteralRefused:
        raise
    except Exception as exc:  # malformed input: unhashable keys, bad escapes, bad numbers
        raise LiteralRefused(f"not a well-formed literal ({type(exc).__name__})") from None


def _raw(text: bytes | str) -> bytes:
    """Attribute text back to the bytes HDF5 holds (``surrogateescape`` round trip)."""
    if isinstance(text, bytes):
        return text
    return text.encode("utf-8", "surrogateescape")


def _literal(text: bytes | str | None) -> object:
    """The decoded literal of an attribute, or ``LiteralRefused`` itself when it is not one
    (absent: ``None``)."""
    if text is None:
        return None
    try:
        return decode_p0_literal(_raw(text))
    except (LiteralRefused, UnicodeError) as exc:
        return exc if isinstance(exc, LiteralRefused) else LiteralRefused(str(exc))


def p0_names(raw: bytes | str | None) -> tuple[str, ...] | None:
    """The names of a protocol-0 list or tuple of ``str`` (pandas' ``*_kind`` lists); ``None``
    when ``raw`` is absent, refused, or anything else."""
    value = _literal(raw)
    if isinstance(value, (list, tuple)) and all(isinstance(item, str) for item in value):
        return tuple(value)
    return None


# --------------------------------------------------------------------------------- records
@dataclass(frozen=True, slots=True)
class ChildType:
    """What a plan needs of a child's datatype (built by ``core/tables.child_type`` from a
    ``DtypeInfo``): plain values only (R14)."""

    hdf5_class: str
    numpy: np.dtype[Any] | None
    has_vlen: bool
    is_string: bool


@dataclass(frozen=True, slots=True)
class ChildMeta:
    """One link of a key's group (or a nested categories table) as ``tables.inspect_table``
    describes it: plain values only."""

    name: str
    is_dataset: bool
    shape: tuple[int, ...] | None
    dtype: ChildType | None
    attrs: Mapping[str, object]  #: :data:`CHILD_ATTRS` only: decoded text (str) or numbers


@dataclass(frozen=True, slots=True)
class TableColumn:
    """One column of a table (or its index) and where it is stored."""

    name: str  #: display name as stored (MultiIndex levels joined), unique within the plan
    source: str  #: dataset path holding it
    member: tuple[str, ...]  #: compound member path in the source, () for a block
    sub: int | None  #: block column j / array-member element i, None for a scalar
    hint: str | None  #: "datetime64[us]", "timedelta64[ns]", "bool", "bytes8", "category"
    tz: str | None  #: plain zone text, else None
    tz_note: bool  #: the zone was stored as a pickle (5b rule 75)
    categories: str | None  #: dataset path of the categories (table format), else None
    refused: str | None  #: reason text of 5.4 when not readable (pickles)
    axis: int = 0  #: the row dimension of the source (1 for a ``transposed = 0`` block)


@dataclass(frozen=True, slots=True)
class TablePlan:
    """How one pandas key is shown as a table (:func:`plan_table`)."""

    group: str
    kind: TableKind
    rows: int
    columns: tuple[TableColumn, ...]
    index: TableColumn | None  #: None: row numbers (MultiIndex rows, pickled or missing index)
    index_name: str  #: "index" or the stored name
    notes: tuple[str, ...]  #: 5.4 notes
    sources: tuple[str, ...]  #: distinct source datasets, in column order


class TableRefused(ValueError):
    """The key is shown as raw HDF5; ``reason`` is 5.4's text after "Shown as raw HDF5: "."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


# ----------------------------------------------------------------------- attribute names
def group_attr_names(nblocks: int) -> tuple[str, ...]:
    """The group attributes a plan reads (``nblocks`` from the group's own ``nblocks``, capped
    by the caller at :data:`TABLE_MAX_SOURCES`)."""
    blocks = tuple(
        f"block{k}_items_{what}" for k in range(max(0, nblocks)) for what in ("variety", "nlevels")
    )
    return _GROUP_ATTRS + blocks


def child_attr_names(members: Sequence[str] = ()) -> tuple[str, ...]:
    """The :data:`CHILD_ATTRS` names to read on a child whose top-level compound members are
    ``members`` (``()`` for anything but a table-format ``table``)."""
    expanded = tuple(f"{m}{suffix}" for m in members for suffix in _MEMBER_SUFFIXES)
    return _SIMPLE_CHILD_ATTRS + expanded


# ------------------------------------------------------------------------- small readers
def _text(attrs: Mapping[str, object], name: str) -> str | None:
    value = attrs.get(name)
    return value if isinstance(value, str) else None


def _int(attrs: Mapping[str, object], name: str) -> int | None:
    value = attrs.get(name)
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def metadata_reason(detail: str) -> str:
    """5.4's "its metadata could not be read ({detail})." reason (``detail`` without a final
    full stop)."""
    return f"its metadata could not be read ({detail.rstrip('. ')})."


def _missing(name: str) -> TableRefused:
    return TableRefused(f"{name} is missing.")


def _odd(name: str) -> TableRefused:
    return TableRefused(f"{name} has an unexpected shape or type.")


def _rows_differ(name: str, rows: int, n: int) -> TableRefused:
    return TableRefused(f"{name} has {rows:,} rows, not {n:,}.")


def _child(children: Mapping[str, ChildMeta], name: str) -> tuple[ChildMeta, ChildType]:
    meta = children.get(name)
    if meta is None:
        raise _missing(name)
    if not meta.is_dataset or meta.dtype is None:
        raise _odd(name)
    return meta, meta.dtype


def _shape(meta: ChildMeta) -> tuple[int, ...] | None:
    """The child's shape, or the empty shape its ``shape`` attribute records: PyTables keeps
    a placeholder element for an empty array and its true (empty) shape in that attribute."""
    stored = meta.attrs.get("shape")
    if isinstance(stored, str):
        value = _literal(stored)
        if (
            isinstance(value, tuple)
            and len(value) <= P0_MAX_DEPTH
            and all(isinstance(x, int) and not isinstance(x, bool) and x >= 0 for x in value)
            and math.prod(value) == 0
        ):
            return value
    return meta.shape


def _plain_zone(text: str | None) -> str | None:
    if text is None or not _ZONE_RE.fullmatch(text):
        return None
    return text


def _time_hint(text: str | None) -> str | None:
    """``datetime64[unit]`` / ``timedelta64[unit]`` of a pandas kind or dtype text (pandas
    before 2.0 wrote no unit: nanoseconds)."""
    if text is None:
        return None
    match = _DATETIME_RE.fullmatch(text.strip())
    if match is None:
        return None
    unit = match.group(2) or "ns"
    if unit not in _TIME_UNITS:
        return None
    return f"{match.group(1)}[{unit}]"


def _string_hint(ctype: ChildType | None, dtype: np.dtype[Any] | None = None) -> str | None:
    """``bytes<n>`` for a fixed-length string element."""
    dt = dtype if dtype is not None else (ctype.numpy if ctype is not None else None)
    if dt is not None and dt.kind == "S":
        return f"bytes{dt.itemsize}"
    return None


def _label_text(value: object) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, bytes):
        return value.decode("utf-8", "surrogateescape")
    if value is None:
        return ""
    return str(value)


def _name_attr(attrs: Mapping[str, object], key: str = "name") -> str | None:
    """A pandas ``name`` attribute: plain text, or a protocol-0 literal (``N.`` is None)."""
    text = _text(attrs, key)
    if text is None:
        return None
    value = _literal(text)
    if isinstance(value, LiteralRefused):
        return text if text.isprintable() and text else None
    if value is None or isinstance(value, (list, tuple, dict)):
        return None
    return _label_text(value)


# ------------------------------------------------------------------------ label datasets
def _level_names(prefix: str, attrs: Mapping[str, object]) -> tuple[str, ...] | None:
    """``axis0_level0, axis0_label0, ...`` for a MultiIndex axis, ``None`` for a regular one."""
    if _text(attrs, f"{prefix}_variety") != "multi":
        return None
    levels = _int(attrs, f"{prefix}_nlevels")
    if levels is None:
        raise _missing(f"{prefix}_nlevels")
    if not 1 <= levels <= P0_MAX_DEPTH:
        raise TableRefused(metadata_reason(f"{prefix} has {levels} levels"))
    return tuple(
        f"{prefix}_{what}{level}" for level in range(levels) for what in ("level", "label")
    )


def _too_many_columns(count: int) -> TableRefused:
    return TableRefused(
        f"the frame has {count:,} columns; at most {TABLE_MAX_COLUMNS:,} are shown as a table."
    )


def _labels_too_large() -> TableRefused:
    return TableRefused("its column labels take more than 4 MB.")


def _extent(meta: ChildMeta, shape: tuple[int, ...]) -> int:
    """The entries a read of the 1-D label dataset ``meta`` gets: its dataspace's, never less
    than its ``shape`` attribute says (:func:`_shape`), so a hostile attribute cannot make a
    large dataset look empty to the label limits."""
    stored = math.prod(meta.shape) if meta.shape is not None else 0
    return max(shape[0], stored)


def _label_bytes(children: Mapping[str, ChildMeta], name: str) -> int:
    """A label dataset's stored bytes; refuses vlen and odd ones, and one of more entries than
    a table has columns (names, levels and codes of a frame's columns: at most one per column),
    before its values become Python objects. Both limits use the extent a read gets
    (:func:`_extent`), not only the ``shape`` attribute."""
    meta, ctype = _child(children, name)
    if ctype.has_vlen:
        raise TableRefused(f"{name} holds variable-length labels.")
    shape = _shape(meta)
    if shape is None or len(shape) != 1 or ctype.numpy is None:
        raise _odd(name)
    if ctype.numpy.kind not in "SUiufb" or ctype.numpy.names is not None:
        raise _odd(name)
    entries = _extent(meta, shape)
    if entries > TABLE_MAX_COLUMNS:
        raise _too_many_columns(entries)
    return entries * ctype.numpy.itemsize


def _names_chars(names: Iterable[Sequence[str]]) -> int:
    """Characters of the column names joined from ``names`` (one level tuple per column),
    counted before any is made: MultiIndex codes may name one long level value many times, and
    a protocol-0 memo GET may repeat one long name, so the names can be far larger than the
    stored labels they come from."""
    sep = len(MULTI_SEP)
    return sum(sum(map(len, key)) + sep * (len(key) - 1) for key in names)


def _axis_label_names(prefix: str, attrs: Mapping[str, object]) -> tuple[str, ...]:
    return _level_names(prefix, attrs) or (prefix,)


def _category_path(group: str, field: str) -> str:
    return f"{group.rstrip('/')}/meta/{field}/meta/table"


def _category_key(field: str) -> str:
    return f"meta/{field}/meta/table"


def _categories(children: Mapping[str, ChildMeta], field: str) -> tuple[int | None, int, bool]:
    """``(count, stored bytes, labelled)`` of a categorical member's labels table: labelled
    when it holds at most :data:`CATEGORY_LABELS_MAX` fixed-size ``values``."""
    meta = children.get(_category_key(field))
    if meta is None or not meta.is_dataset or meta.dtype is None:
        return None, 0, False
    shape = _shape(meta)
    numpy = meta.dtype.numpy
    if shape is None or len(shape) != 1 or numpy is None or numpy.fields is None:
        return None, 0, False
    count = shape[0]
    entries = _extent(meta, shape)  # what a read of its values gets
    values = numpy.fields.get("values")
    if values is None:
        return count, 0, False
    vdt: np.dtype[Any] = values[0]
    labelled = (
        entries <= CATEGORY_LABELS_MAX
        and not meta.dtype.has_vlen
        and vdt.kind in "SUiufb"
        and vdt.subdtype is None
    )
    return count, entries * vdt.itemsize if labelled else 0, labelled


def label_paths(
    group: str,
    kind: TableKind,
    attrs: Mapping[str, object],
    children: Mapping[str, ChildMeta],
) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """``(dataset path, member)`` of every label dataset a plan reads first: ``axis0`` and
    every ``blockK_items`` (their MultiIndex levels and codes included) of a fixed frame, the
    categorical labels of a table-format frame. Raises :class:`TableRefused` early: too many
    blocks, labels over :data:`TABLE_LABELS_MAX_BYTES`, variable-length labels, missing or odd
    label datasets."""
    try:
        return _label_paths(group, kind, attrs, children)
    except TableRefused:
        raise
    except (TypeError, ValueError, KeyError, IndexError, AttributeError) as exc:
        raise TableRefused(metadata_reason(type(exc).__name__)) from None


def _label_paths(
    group: str,
    kind: TableKind,
    attrs: Mapping[str, object],
    children: Mapping[str, ChildMeta],
) -> tuple[tuple[str, tuple[str, ...]], ...]:
    base = group.rstrip("/")
    paths: list[tuple[str, tuple[str, ...]]] = []
    total = 0
    if kind == "pandas_frame":
        nblocks = _int(attrs, "nblocks")
        if nblocks is None:
            raise _missing("nblocks")
        if nblocks < 0:
            raise TableRefused(metadata_reason(f"nblocks is {nblocks}"))
        if nblocks > TABLE_MAX_SOURCES:
            raise TableRefused(
                f"the frame is stored in {nblocks:,} datasets; at most "
                f"{TABLE_MAX_SOURCES:,} are shown as a table."
            )
        prefixes = ["axis0", *(f"block{k}_items" for k in range(nblocks))]
        for prefix in prefixes:
            for name in _axis_label_names(prefix, attrs):
                total += _label_bytes(children, name)
                paths.append((f"{base}/{name}", ()))
    elif kind in _TABLE_FORMATS:
        table = children.get("table")
        numpy = table.dtype.numpy if table is not None and table.dtype is not None else None
        if table is not None and numpy is not None and numpy.names is not None:
            for field in numpy.names:
                if _text(table.attrs, f"{field}_meta") != "category":
                    continue
                _, nbytes, labelled = _categories(children, field)
                if labelled:
                    total += nbytes
                    paths.append((_category_path(group, field), ("values",)))
    if total > TABLE_LABELS_MAX_BYTES:
        raise _labels_too_large()
    return tuple(paths)


# ---------------------------------------------------------------------------------- plans
def _labels_of(labels: Mapping[str, tuple[object, ...]], path: str) -> tuple[object, ...]:
    values = labels.get(path)
    if values is None:
        raise TableRefused(metadata_reason(f"{path} was not read"))
    return values


def _axis_keys(
    group: str,
    prefix: str,
    attrs: Mapping[str, object],
    labels: Mapping[str, tuple[object, ...]],
) -> list[tuple[str, ...]]:
    """Each position's name tuple: one level for a regular axis, the levels by code for a
    MultiIndex one (code -1: an empty level)."""
    base = group.rstrip("/")
    levels = _level_names(prefix, attrs)
    if levels is None:
        return [(_label_text(v),) for v in _labels_of(labels, f"{base}/{prefix}")]
    columns: list[list[str]] = []
    for i in range(0, len(levels), 2):
        level_name, code_name = levels[i], levels[i + 1]
        values = [_label_text(v) for v in _labels_of(labels, f"{base}/{level_name}")]
        codes = _labels_of(labels, f"{base}/{code_name}")
        names: list[str] = []
        for code in codes:
            if isinstance(code, bool) or not isinstance(code, int) or not -1 <= code < len(values):
                raise _odd(code_name)
            names.append("" if code == -1 else values[code])
        columns.append(names)
    count = len(columns[0])
    if any(len(column) != count for column in columns):
        raise _odd(levels[1])
    return [tuple(column[i] for column in columns) for i in range(count)]


@dataclass(slots=True)
class _Index:
    column: TableColumn | None
    rows: int | None
    name: str
    notes: list[str]


def _fixed_index(
    group: str, prefix: str, attrs: Mapping[str, object], children: Mapping[str, ChildMeta]
) -> _Index:
    """The index dataset of a fixed frame (``axis1``) or series (``index``)."""
    base = group.rstrip("/")
    if _text(attrs, f"{prefix}_variety") == "multi":
        rows: int | None = None
        codes = children.get(f"{prefix}_label0")
        if codes is not None and codes.is_dataset:
            shape = _shape(codes)
            rows = shape[0] if shape is not None and len(shape) == 1 else None
        return _Index(None, rows, "index", [_MULTI_ROWS_NOTE])
    meta = children.get(prefix)
    if meta is None:
        raise _missing(prefix)
    if not meta.is_dataset or meta.dtype is None:
        raise _odd(prefix)
    name = _name_attr(meta.attrs) or "index"
    if meta.dtype.hdf5_class == "vlen" or _text(meta.attrs, "PSEUDOATOM") == "object":
        return _Index(None, None, name, [_INDEX_PICKLED_NOTE])
    shape = _shape(meta)
    if shape is None or len(shape) != 1:
        raise _odd(prefix)
    hint = (
        _time_hint(_text(meta.attrs, "kind"))
        or _time_hint(_text(meta.attrs, "value_type"))
        or _string_hint(meta.dtype)
    )
    tz, tz_note = _fixed_zone(meta, hint)
    notes = [_ZONE_NOTE] if tz_note else []
    column = TableColumn(name, f"{base}/{prefix}", (), None, hint, tz, tz_note, None, None)
    return _Index(column, shape[0], name, notes)


def _fixed_zone(meta: ChildMeta, hint: str | None) -> tuple[str | None, bool]:
    """The zone of a fixed-format time block or index: its plain ``tz`` text, or the note
    when ``tz`` is a pickle (5b rule 75)."""
    if hint is None or not hint.startswith("datetime64"):
        return None, False
    text = _text(meta.attrs, "tz")
    if text is None:
        return None, False
    zone = _plain_zone(text)
    return (zone, False) if zone is not None else (None, True)


@dataclass(slots=True)
class _Block:
    items: list[tuple[str, ...]]
    path: str
    refused: bool
    axis: int
    two_d: bool
    rows: int | None
    hint: str | None
    tz: str | None
    tz_note: bool


def _block(
    group: str,
    k: int,
    attrs: Mapping[str, object],
    children: Mapping[str, ChildMeta],
    labels: Mapping[str, tuple[object, ...]],
) -> _Block:
    name = f"block{k}_values"
    items = _axis_keys(group, f"block{k}_items", attrs, labels)
    meta, ctype = _child(children, name)
    path = f"{group.rstrip('/')}/{name}"
    if ctype.hdf5_class == "vlen":
        if _text(meta.attrs, "PSEUDOATOM") != "object":
            raise _odd(name)
        return _Block(items, path, True, 0, False, None, None, None, False)
    shape = _shape(meta)
    if shape is None or ctype.numpy is None or ctype.numpy.names is not None:
        raise _odd(name)
    transposed = meta.attrs.get("transposed", 1)
    if len(shape) == 2:
        axis = 1 if transposed in (0, False) else 0
        width = shape[1 - axis]
        if width != len(items):
            raise _odd(name)
        rows, two_d = shape[axis], True
    elif len(shape) == 1 and len(items) == 1:
        axis, rows, two_d = 0, shape[0], False
    else:
        raise _odd(name)
    hint = _time_hint(_text(meta.attrs, "value_type"))
    if hint is None and ctype.hdf5_class == "bitfield" and ctype.numpy.itemsize == 1:
        hint = "bool"
    if hint is None:
        hint = _string_hint(ctype)
    tz, tz_note = _fixed_zone(meta, hint)
    return _Block(items, path, False, axis, two_d, rows, hint, tz, tz_note)


def _plan_fixed_frame(
    group: str,
    attrs: Mapping[str, object],
    children: Mapping[str, ChildMeta],
    labels: Mapping[str, tuple[object, ...]],
) -> TablePlan:
    ndim = _int(attrs, "ndim")
    if ndim is None:
        raise _missing("ndim")
    if ndim != 2:
        raise TableRefused(metadata_reason(f"ndim is {ndim}, not 2"))
    nblocks = _int(attrs, "nblocks")
    if nblocks is None:
        raise _missing("nblocks")
    if not 0 <= nblocks <= TABLE_MAX_SOURCES:
        raise TableRefused(
            f"the frame is stored in {nblocks:,} datasets; at most {TABLE_MAX_SOURCES:,} are "
            "shown as a table."
        )
    keys = _axis_keys(group, "axis0", attrs, labels)
    if len(keys) > TABLE_MAX_COLUMNS:
        raise _too_many_columns(len(keys))
    if _names_chars(keys) > TABLE_LABELS_MAX_BYTES:  # before a joined name is made
        raise _labels_too_large()
    index = _fixed_index(group, "axis1", attrs, children)
    blocks = [_block(group, k, attrs, children, labels) for k in range(nblocks)]
    rows = index.rows
    if rows is None:
        rows = next((b.rows for b in blocks if b.rows is not None), 0)
    for k, block in enumerate(blocks):
        if block.rows is not None and block.rows != rows:
            raise _rows_differ(f"block{k}_values", block.rows, rows)
    slots: dict[tuple[str, ...], list[tuple[int, int]]] = {}
    for k, block in enumerate(blocks):
        for j, key in enumerate(block.items):
            slots.setdefault(key, []).append((k, j))
    taken: dict[tuple[str, ...], int] = {}
    columns: list[TableColumn] = []
    for key in keys:
        found = slots.get(key, [])
        used = taken.get(key, 0)
        if used >= len(found):
            raise _missing(f"the column '{MULTI_SEP.join(key)}'")
        taken[key] = used + 1
        k, j = found[used]
        block = blocks[k]
        name = MULTI_SEP.join(key)
        if block.refused:
            columns.append(
                TableColumn(name, block.path, (), None, None, None, False, None,
                            REFUSED_COLUMN_REASON)
            )  # fmt: skip
            continue
        sub = j if block.two_d else None
        columns.append(
            TableColumn(name, block.path, (), sub, block.hint, block.tz, block.tz_note, None,
                        None, block.axis)
        )  # fmt: skip
    notes = list(index.notes)
    if any(c.tz_note for c in columns):
        notes.append(_ZONE_NOTE)
    return _finish(group, "pandas_frame", rows, columns, index.column, index.name, notes)


def _plan_fixed_series(
    group: str, attrs: Mapping[str, object], children: Mapping[str, ChildMeta]
) -> TablePlan:
    index = _fixed_index(group, "index", attrs, children)
    meta, ctype = _child(children, "values")
    name = _name_attr(attrs) or group.rstrip("/").rpartition("/")[2] or "values"
    path = f"{group.rstrip('/')}/values"
    if ctype.hdf5_class == "vlen":
        if _text(meta.attrs, "PSEUDOATOM") != "object":
            raise _odd("values")
        column = TableColumn(name, path, (), None, None, None, False, None, REFUSED_COLUMN_REASON)
        rows = index.rows or 0
    else:
        shape = _shape(meta)
        if shape is None or len(shape) != 1 or ctype.numpy is None or ctype.numpy.names:
            raise _odd("values")
        rows = shape[0]
        if index.rows is not None and index.rows != rows:
            raise _rows_differ("index", index.rows, rows)
        hint = _time_hint(_text(meta.attrs, "value_type"))
        if hint is None and ctype.hdf5_class == "bitfield" and ctype.numpy.itemsize == 1:
            hint = "bool"
        hint = hint or _string_hint(ctype)
        tz, tz_note = _fixed_zone(meta, hint)
        column = TableColumn(name, path, (), None, hint, tz, tz_note, None, None)
    notes = list(index.notes)
    if column.tz_note:
        notes.append(_ZONE_NOTE)
    return _finish(group, "pandas_series", rows, [column], index.column, index.name, notes)


def _item_names(value: object, count: int) -> list[str] | None:
    """Column names of a ``*_kind`` literal list of ``count`` plain names."""
    if not isinstance(value, (list, tuple)) or len(value) != count:
        return None
    if not all(isinstance(v, (str, int, float)) for v in value):
        return None
    return [_label_text(v) for v in value]


def _field_width(fdt: np.dtype[Any]) -> int:
    """Columns one member of a table-format ``table`` gives: one for a scalar, ``m`` for an
    ``(m,)`` array (``values_block_K``); other shapes are refused by the planner."""
    if fdt.subdtype is None:
        return 1
    return math.prod(fdt.subdtype[1])


def _table_hint(
    attrs: Mapping[str, object], field: str, base: np.dtype[Any], ctype: ChildType
) -> str | None:
    if _text(attrs, f"{field}_meta") == "category":
        return "category"
    dtype_text = _text(attrs, f"{field}_dtype")
    hint = _time_hint(dtype_text)
    if hint is not None:
        return hint
    if dtype_text == "bool":
        return "bool"
    return _string_hint(ctype, base)


@dataclass(slots=True)
class _Info:
    """pandas' ``info`` attribute: decoded when it is a plain literal; otherwise only whether
    it names a zone at all (``Vtz`` key) is known."""

    value: Mapping[Any, object] | None
    zone_somewhere: bool

    def zone(self, key: str, hint: str | None) -> tuple[str | None, bool]:
        if hint is None or not hint.startswith("datetime64"):
            return None, False
        if self.value is None:
            return None, self.zone_somewhere
        entry = self.value.get(key)
        tz = entry.get("tz") if isinstance(entry, Mapping) else None
        if tz is None:
            return None, False
        zone = _plain_zone(tz) if isinstance(tz, str) else None
        return (zone, False) if zone is not None else (None, True)

    def index_name(self, key: str) -> str | None:
        entry = self.value.get(key) if self.value is not None else None
        name = entry.get("index_name") if isinstance(entry, Mapping) else None
        return _label_text(name) if isinstance(name, (str, int, float)) else None


def _plan_table_format(
    group: str,
    kind: TableKind,
    attrs: Mapping[str, object],
    children: Mapping[str, ChildMeta],
    labels: Mapping[str, tuple[object, ...]],
) -> TablePlan:
    meta, ctype = _child(children, "table")
    numpy = ctype.numpy
    shape = _shape(meta)
    if (
        ctype.hdf5_class != "compound"
        or numpy is None
        or numpy.names is None
        or numpy.fields is None
        or shape is None
        or len(shape) != 1
    ):
        raise _odd("table")
    rows = shape[0]
    path = f"{group.rstrip('/')}/table"
    info_text = _text(attrs, "info")
    info_value = _literal(info_text)
    info = _Info(
        info_value if isinstance(info_value, Mapping) else None,
        isinstance(info_value, LiteralRefused) and _TZ_KEY in _raw(info_text or ""),
    )
    index_cols = _literal(_text(attrs, "index_cols"))
    index_field: str | None = None
    if isinstance(index_cols, (list, tuple)) and index_cols:
        first = index_cols[0]
        if isinstance(first, (list, tuple)) and len(first) == 2 and isinstance(first[1], str):
            index_field = first[1]
    elif not isinstance(index_cols, (list, tuple)) and "index" in numpy.names:
        index_field = "index"
    if index_field is not None and index_field not in numpy.names:
        index_field = None
    total = sum(_field_width(numpy.fields[f][0]) for f in numpy.names if f != index_field)
    if total > TABLE_MAX_COLUMNS:  # before a name is made for each element
        raise _too_many_columns(total)
    notes: list[str] = []
    columns: list[TableColumn] = []
    index_column: TableColumn | None = None
    index_name = "index"
    for field in numpy.names:
        fdt: np.dtype[Any] = numpy.fields[field][0]
        base, dims = fdt.subdtype if fdt.subdtype is not None else (fdt, ())
        if base.names is not None or len(dims) > 1:
            raise _odd("table")
        hint = _table_hint(meta.attrs, field, base, ctype)
        tz, tz_note = info.zone(field, hint)
        if field == index_field:
            if dims:
                raise _odd("table")
            index_hint = _time_hint(_text(meta.attrs, "index_kind")) or _string_hint(ctype, base)
            tz, tz_note = info.zone(field, index_hint)
            index_name = info.index_name(field) or "index"
            index_column = TableColumn(
                index_name, path, (field,), None, index_hint, tz, tz_note, None, None
            )
            continue
        categories: str | None = None
        if hint == "category":
            count, _, labelled = _categories(children, field)
            cpath = _category_path(group, field)
            if labelled and cpath in labels:
                categories = cpath
            elif count is not None:
                notes.append(
                    f"Shown as category codes: {count:,} categories (labels are shown for at "
                    f"most {CATEGORY_LABELS_MAX:,})."
                )
        kind_value = _literal(_text(meta.attrs, f"{field}_kind"))
        if not dims:
            names = _item_names(kind_value, 1)
            name = names[0] if names is not None else field
            columns.append(TableColumn(name, path, (field,), None, hint, tz, tz_note, categories,
                                       None))  # fmt: skip
            continue
        width = dims[0]
        names = _item_names(kind_value, width)
        if names is None:
            names = [f"{field}[{i}]" for i in range(width)]
            notes.append(
                f"Columns of {field} are named by position: pandas stored their names as "
                "Python objects."
            )
        columns.extend(
            TableColumn(name, path, (field,), i, hint, tz, tz_note, categories, None)
            for i, name in enumerate(names)
        )
    columns = _frame_order(columns, attrs)
    if any(c.tz_note for c in (*columns, *([index_column] if index_column else []))):
        notes.insert(0, _ZONE_NOTE)
    return _finish(group, kind, rows, columns, index_column, index_name, notes)


def _frame_order(columns: list[TableColumn], attrs: Mapping[str, object]) -> list[TableColumn]:
    """The frame's own column order (``non_index_axes``) when it names exactly the columns
    found (each once); else the storage order."""
    axes = _literal(_text(attrs, "non_index_axes"))
    if not isinstance(axes, (list, tuple)) or len(axes) != 1:
        return columns
    entry = axes[0]
    if not isinstance(entry, (list, tuple)) or len(entry) != 2:
        return columns
    names = _item_names(entry[1], len(columns))
    by_name = {c.name: c for c in columns}
    if names is None or len(by_name) != len(columns) or set(names) != set(by_name):
        return columns
    return [by_name[name] for name in names]


def _unique(columns: list[TableColumn]) -> list[TableColumn]:
    """Columns with distinct, non-empty names (they are the synthetic compound's members): a
    repeated or empty name gains its 1-based position, `` (3)``."""
    seen: set[str] = set()
    result: list[TableColumn] = []
    for position, column in enumerate(columns, start=1):
        name = column.name
        if not name or name in seen:
            stem = name or "column"
            name = f"{stem} ({position})"
            suffix = 2
            while name in seen:
                name = f"{stem} ({position}.{suffix})"
                suffix += 1
            result.append(replace(column, name=name))
        else:
            result.append(column)
        seen.add(name)
    return result


def _finish(  # noqa: PLR0917 (the plan's fields, in order)
    group: str,
    kind: TableKind,
    rows: int,
    columns: list[TableColumn],
    index: TableColumn | None,
    index_name: str,
    notes: list[str],
) -> TablePlan:
    # names repeated through a memo GET share one object until _unique copies them
    if _names_chars((c.name,) for c in columns) > TABLE_LABELS_MAX_BYTES:
        raise _labels_too_large()
    columns = _unique(columns)
    sources: list[str] = []
    for column in columns:
        if column.source not in sources:
            sources.append(column.source)
    if len(sources) > TABLE_MAX_SOURCES:
        raise TableRefused(
            f"the frame is stored in {len(sources):,} datasets; at most {TABLE_MAX_SOURCES:,} "
            "are shown as a table."
        )
    unique_notes = tuple(dict.fromkeys(notes))
    return TablePlan(
        _normalize(group), kind, rows, tuple(columns), index, index_name, unique_notes,
        tuple(sources),
    )  # fmt: skip


def plan_table(
    group: str,
    kind: TableKind,
    attrs: Mapping[str, object],
    children: Mapping[str, ChildMeta],
    labels: Mapping[str, tuple[object, ...]],
) -> TablePlan:
    """The table view of the pandas key at ``group`` from its attributes, its children
    (``ChildMeta`` by link name; a categorical member's labels table under
    ``"meta/<member>/meta/table"``) and the label values :func:`label_paths` named (by dataset
    path). Raises :class:`TableRefused` with 5.4's reason when it cannot be shown as a table."""
    try:
        if kind == "pandas_frame":
            return _plan_fixed_frame(group, attrs, children, labels)
        if kind == "pandas_series":
            return _plan_fixed_series(group, attrs, children)
        if kind in _TABLE_FORMATS:
            return _plan_table_format(group, kind, attrs, children, labels)
    except TableRefused:
        raise
    except (TypeError, ValueError, KeyError, IndexError, AttributeError) as exc:
        # hostile metadata of an unforeseen shape: never more than a refusal
        raise TableRefused(metadata_reason(type(exc).__name__)) from None
    raise TableRefused(metadata_reason(f"unknown table kind {kind!r}"))


# ----------------------------------------------------------------------------- CF coordinates
def coordinate_names(text: str | None) -> tuple[str, ...]:
    """The names of a CF ``coordinates`` attribute (blank-separated), at most
    :data:`COORDINATE_NAMES_MAX`, each once, in order."""
    if not text:
        return ()
    names: list[str] = []
    for word in text.split():
        if word not in names:
            names.append(word)
            if len(names) == COORDINATE_NAMES_MAX:
                break
    return tuple(names)


def _attr_word(attrs: Mapping[str, object], name: str) -> str | None:
    value = attrs.get(name)
    if isinstance(value, bytes):
        value = value.decode("utf-8", "surrogateescape")
    return value.strip() if isinstance(value, str) else None


def choose_row_coordinate(candidates: Sequence[tuple[str, Mapping[str, object]]]) -> int | None:
    """Index of the first time-like candidate (``axis`` "T", ``standard_name`` "time", or CF
    time ``units`` "<unit> since <date>"), else 0; ``None`` when there is none."""
    if not candidates:
        return None
    for i, (_, attrs) in enumerate(candidates):
        axis = _attr_word(attrs, "axis")
        standard = _attr_word(attrs, "standard_name")
        units = _attr_word(attrs, "units")
        if (
            (axis is not None and axis.upper() == "T")
            or (standard is not None and standard.lower() == "time")
            or (units is not None and _CF_TIME_RE.match(units) is not None)
        ):
            return i
    return 0
