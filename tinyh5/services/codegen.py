"""Copy as code: a runnable h5py snippet that opens the selected object (pure; Qt-free).

:func:`snippet_for` writes a complete script, runnable as is from any working directory::

    import h5py

    with h5py.File("/abs/path/zoo.h5", "r") as f:
        dset = f["/dtypes/int32"]  # int32 · 5
        data = dset[0:5]

The read form follows the datatype, because h5py's plain slicing cannot read every type
HDF5 stores (measured on zoo.h5 with h5py 3.16 / HDF5 2.0: with ``import hdf5plugin`` four
datasets still fail ``dset[0:100]``: an x87 long double, a tagged OPAQUE, a TIME type and a
dataset with external raw storage resolved against the working directory):

* metadata only (``print(dset.shape)`` with the reason as a comment) for null dataspaces,
  types whose values cannot be read, compounds with TIME/OPAQUE members, filters that are not
  available, and low-level reads of more than :data:`LOW_LEVEL_MAX_BYTES`;
* raw bytes with the file's own type as the memory type for TIME and OPAQUE data;
* ``DatasetID.read`` with ``h5py.h5t.py_create(read_dtype)`` for types NumPy cannot hold
  (x87 and binary128 floats, 128-bit integers; HDF5 converts them), through HDF5's native
  complex types for widened complex numbers;
* ``dset[()]`` / ``dset[...]`` / ``dset[0:n]`` otherwise (first rows of axis 0, at most 100).

Datasets with external raw storage are opened through a dataset access property list whose
external-file prefix is ``${ORIGIN}``, so the raw files are found next to the HDF5 file.
``import hdf5plugin`` is added exactly when a filter is not built into HDF5/h5py.

With a grid ``selection`` (M3 contract 4.2.9) the read is that selection, in the dataset's axis
order: ``data = dset[r0:r1]`` (1-D), ``dset[r0:r1, c0:c1]``, ``dset[1, 2, 1:5, 3, 0:7]`` (N-D,
slider indices as ints), followed by ``.T`` and a comment naming the axes when the grid's rows
come after its columns in the file; a compound reads ``dset.fields([...])[a:b]`` unless every
member is selected (more than :data:`FIELDS_WRAP_AT` names go into a ``names = [...]`` list, 8
per line), and nested leaves are taken out of their parent member as a dict of member lookups
(``cols = {"pos.err.sx": data["pos"]["err"]["sx"]}``: ``dset.fields(["pos.x"])`` fails with
"Field pos.x does not appear in this type."). A selection larger than
:data:`SELECTION_SIZE_NOTE` in memory gets a comment with its size, and one whose columns the
grid shows reordered or hidden says that the code reads them in file order. Types slicing cannot
read use the low-level forms above restricted to the selection (``fspace.select_hyperslab``,
``mspace = h5py.h5s.create_simple(count)``, ``dset.id.read(mspace, fspace, buf, ...)``), sized
by the selection, not the dataset; the whole-dataset size limit applies without a selection
only.

h5py 3.16 hands back the elements of variable-length sequences of big-endian numbers without
swapping their bytes (``/dtypes/be_vlen_i4``: 1 reads as 16,777,216, labelled native); the
snippet swaps them back after the read, with a comment saying why.

A pandas table target (``"<group>\\x00table"``, Milestone 5b) gets the pandas snippet of 5.4
(``services.tables.pandas_snippet``: ``pd.read_hdf`` of the key, the grid's rows and selected
columns); TinyH5 never imports pandas itself, the snippet is text (rule 63).

String literals are double-quoted with escapes; a path or name that is not valid UTF-8
(surrogate-escaped bytes) becomes a bytes literal, which h5py accepts. Integers of 10,000 and
more are written with underscores. Thread: any (no state).
"""

from __future__ import annotations

import operator
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

import numpy as np

from tinyh5.core.adapters import split_target
from tinyh5.core.dtypes import DtypeInfo, swapped_vlen_paths
from tinyh5.core.nodeinfo import NodeInfo, NodeKind
from tinyh5.core.util import MiB, fmt_bytes, iprod
from tinyh5.services.tables import pandas_snippet

if TYPE_CHECKING:
    from tinyh5.services.gridgeom import GridSelection

__all__ = [
    "BUILTIN_FILTERS",
    "FIELDS_WRAP_AT",
    "LOW_LEVEL_MAX_BYTES",
    "PREVIEW_ROWS",
    "SELECTION_SIZE_NOTE",
    "snippet_for",
]

#: HDF5's built-in filters (deflate, shuffle, fletcher32, szip, nbit, scaleoffset) and h5py's
#: LZF: every other filter id needs ``import hdf5plugin``.
BUILTIN_FILTERS: Final = frozenset({1, 2, 3, 4, 5, 6, 32000})
#: Largest dataset (logical bytes) read whole by a low-level form.
LOW_LEVEL_MAX_BYTES: Final = 16 * MiB
#: Rows of axis 0 read by the slicing form.
PREVIEW_ROWS: Final = 100
#: Groups list this many member names.
GROUP_NAMES: Final = 20
#: A selection read whose values take more memory than this gets a comment with its size.
SELECTION_SIZE_NOTE: Final = 16 * MiB
#: More compound member names than this go into a ``names = [...]`` list, 8 per line.
FIELDS_WRAP_AT: Final = 200

_INDENT: Final = "    "
_RAW_CLASSES: Final = frozenset({"time", "opaque"})
_RAW_ARRAY_PREFIXES: Final = ("time (", "opaque[")
_WIDENED_CLASSES: Final = frozenset({"float", "complex"})
_MAX_COMMENT: Final = 160
_NAMES_PER_LINE: Final = 8
#: A dict of leaf columns stays on one line up to this many entries and characters.
_INLINE_LEAVES: Final = 8
_INLINE_WIDTH: Final = 96
_REORDERED_NOTE: Final = "columns are reordered or hidden in TinyH5; this reads them in file order"
_UNSWAPPED_NOTE: Final = "h5py 3.16 returns big-endian variable-length numbers unswapped"


# ---------------------------------------------------------------------------- literals
def _escape(ch: str) -> str:
    code = ord(ch)
    special = {"\n": "\\n", "\r": "\\r", "\t": "\\t", '"': '\\"', "\\": "\\\\"}.get(ch)
    if special is not None:
        return special
    if ch.isprintable():
        return ch
    if code < 0x100:
        return f"\\x{code:02x}"
    if code < 0x10000:
        return f"\\u{code:04x}"
    return f"\\U{code:08x}"


def _has_surrogates(text: str) -> bool:
    return any(0xD800 <= ord(ch) <= 0xDFFF for ch in text)


def _encoded(text: str) -> bytes:
    """The bytes a surrogate-escaped name stands for."""
    try:
        return text.encode("utf-8", "surrogateescape")
    except UnicodeEncodeError:  # a lone surrogate that no undecodable byte produced
        return text.encode("utf-8", "surrogatepass")


def _bytes_lit(data: bytes) -> str:
    parts = ['b"']
    for byte in data:
        ch = chr(byte)
        if ch in '"\\':
            parts.append("\\" + ch)
        elif 0x20 <= byte < 0x7F:
            parts.append(ch)
        else:
            parts.append({0x0A: "\\n", 0x0D: "\\r", 0x09: "\\t"}.get(byte, f"\\x{byte:02x}"))
    parts.append('"')
    return "".join(parts)


def _str_lit(text: str) -> str:
    """A double-quoted literal of ``text``; a bytes literal when it holds undecodable bytes."""
    if text.isprintable() and '"' not in text and "\\" not in text:
        # Nothing to escape (surrogates and control characters are not printable): one C
        # scan instead of a Python call per character (50 ms for a 100,000-character name).
        return f'"{text}"'
    if _has_surrogates(text):
        return _bytes_lit(_encoded(text))
    return '"' + "".join(_escape(ch) for ch in text) + '"'


def _name_bytes_lit(text: str) -> str:
    """A bytes literal of a name (for the low-level calls that take bytes only)."""
    return _bytes_lit(_encoded(text))


def _int_lit(n: int) -> str:
    return f"{n:_}" if abs(n) >= 10_000 else str(n)


def _value_lit(value: object) -> str:
    if value is None or isinstance(value, bool):
        return repr(value)
    if isinstance(value, int):
        return _int_lit(value)
    if isinstance(value, float):
        return repr(value)
    if isinstance(value, str):
        return _str_lit(value)
    if isinstance(value, bytes):
        return _bytes_lit(value)
    raise TypeError(f"cannot write a {type(value).__name__} as an open() argument")


def _comment(text: str) -> str:
    """``  # text`` on one line (control characters and undecodable bytes escaped)."""
    clean = "".join(ch if ch.isprintable() else _escape_comment(ch) for ch in text)
    if len(clean) > _MAX_COMMENT:
        clean = clean[: _MAX_COMMENT - 1] + "…"
    return f"  # {clean}"


def _escape_comment(ch: str) -> str:
    """A character that is not printable (control, lone surrogate) as an escape."""
    code = ord(ch)
    if 0xDC80 <= code <= 0xDCFF:  # an undecodable byte (surrogateescape)
        return f"\\x{code - 0xDC00:02x}"
    return _escape(ch)


def _dims_text(shape: tuple[int, ...]) -> str:
    if not shape:
        return "scalar"
    return "×".join(f"{int(s):,}" for s in shape)


def _dtype_expr(dt: np.dtype[Any]) -> str:
    """A Python expression that ``numpy.dtype(...)`` turns back into ``dt`` (no metadata)."""
    if dt.names is not None and dt.fields is not None:
        names = [_str_lit(name) for name in dt.names]
        formats = [_dtype_expr(dt.fields[name][0]) for name in dt.names]
        offsets = [_int_lit(int(dt.fields[name][1])) for name in dt.names]
        return (
            f'{{"names": [{", ".join(names)}], "formats": [{", ".join(formats)}], '
            f'"offsets": [{", ".join(offsets)}], "itemsize": {_int_lit(dt.itemsize)}}}'
        )
    if dt.subdtype is not None:
        base, shape = dt.subdtype
        dims = ", ".join(_int_lit(int(s)) for s in shape)
        if len(shape) == 1:
            dims += ","
        return f"({_dtype_expr(base)}, ({dims}))"
    return _str_lit(dt.str)


# ---------------------------------------------------------------------------- read forms
def _needs_plugin(info: NodeInfo) -> bool:
    return any(f.id not in BUILTIN_FILTERS for f in info.filters)


def _is_raw(dtype: DtypeInfo) -> bool:
    """TIME and OPAQUE data, and arrays of them: read as raw bytes with the file type."""
    if dtype.hdf5_class in _RAW_CLASSES:
        return True
    return dtype.hdf5_class == "array" and dtype.short.startswith(_RAW_ARRAY_PREFIXES)


def _has_raw_members(dtype: DtypeInfo) -> bool:
    for member in dtype.fields:
        if _is_raw(member.type):
            return True
        if member.type.hdf5_class == "compound" and _has_raw_members(member.type):
            return True
    return False


class _Snippet:
    """Body lines (inside the ``with`` block) and the imports they need."""

    def __init__(self) -> None:
        self.lines: list[str] = []
        self.numpy = False

    def add(self, line: str) -> None:
        self.lines.append(line)

    def extend(self, lines: Iterable[str]) -> None:
        self.lines.extend(lines)


def _metadata_only(out: _Snippet, reason: str) -> None:
    out.add("print(dset.shape)" + _comment(reason))


def _low_level_size_ok(out: _Snippet, info: NodeInfo) -> bool:
    if info.size == 0:
        _metadata_only(out, "no elements to read")
        return False
    if info.logical_bytes > LOW_LEVEL_MAX_BYTES:
        _metadata_only(
            out, f"needs a low-level read of the whole dataset ({fmt_bytes(info.logical_bytes)})"
        )
        return False
    out.numpy = True
    return True


def _is_record(dtype: DtypeInfo) -> bool:
    """A compound read as members (a complex number stored as a compound is one value)."""
    return dtype.hdf5_class == "compound" and not dtype.is_complex


def _member_type(dtype: DtypeInfo, names: Sequence[str]) -> DtypeInfo | None:
    """The type of the member ``names`` reaches (``dtype`` for ``()``), ``None`` if none."""
    out = dtype
    for name in names:
        for member in out.fields:
            if member.name == name:
                out = member.type
                break
        else:
            return None
    return out


def _leaf_paths(dtype: DtypeInfo, prefix: tuple[str, ...] = ()) -> list[tuple[str, ...]]:
    """The member path of every leaf of a compound (the grid's columns), in file order."""
    paths: list[tuple[str, ...]] = []
    for member in dtype.fields:
        here = (*prefix, member.name)
        if _is_record(member.type) and member.type.fields:
            paths += _leaf_paths(member.type, here)
        else:
            paths.append(here)
    return paths


def _tuple_lit(values: Sequence[int]) -> str:
    items = ", ".join(_int_lit(v) for v in values)
    return f"({items},)" if len(values) == 1 else f"({items})"


@dataclass(frozen=True, slots=True)
class _Box:
    """A grid selection resolved against the dataset: what to read, in dataset axis order."""

    start: tuple[int, ...]  #: first index per dimension
    count: tuple[int, ...]  #: elements per dimension (1 at a slider's dimension)
    items: tuple[str, ...]  #: the slicing text per dimension: ``"1:5"`` or a slider's ``"3"``
    kept: tuple[int, ...]  #: dimensions the result keeps (rows and columns), ascending
    rows: int  #: grid rows read
    cols: int | None  #: grid columns read (a matrix), else ``None``
    axes: str | None  #: ``"rows: axis 2, columns: axis 0"`` when the result needs ``.T``
    fields: tuple[str, ...] | None  #: compound members to read, file order; ``None``: all
    leaves: tuple[tuple[str, tuple[str, ...]], ...]  #: (dotted leaf, member path)
    reordered: bool

    @property
    def cells(self) -> int:
        return iprod(self.count)

    @property
    def result_shape(self) -> tuple[int, ...]:
        """Shape of the values read, in dataset axis order (slider dimensions dropped)."""
        return tuple(self.count[d] for d in self.kept)


def _clamp(lo: int, hi: int, n: int) -> tuple[int, int]:
    lo = min(max(operator.index(lo), 0), n)
    return lo, min(max(operator.index(hi), lo), n)


def _selected_fields(dtype: DtypeInfo, wanted: Sequence[str] | None) -> tuple[str, ...] | None:
    """The members a compound read names, in file order; ``None`` when every one is selected
    (``.fields`` is then left out) or the type is not a compound."""
    if wanted is None or not _is_record(dtype):
        return None
    chosen = set(wanted)
    names = tuple(m.name for m in dtype.fields if m.name in chosen)
    if not names or len(names) == len(dtype.fields):
        return None
    return names


def _selected_leaves(
    dtype: DtypeInfo, leaves: Sequence[str], fields: tuple[str, ...] | None
) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """``(dotted leaf, member path)`` of each selected leaf the type has (and the read
    includes), matched against the type, so a member name holding a dot is not split."""
    if not leaves or not _is_record(dtype):
        return ()
    by_dotted = {".".join(path): path for path in _leaf_paths(dtype)}
    out: list[tuple[str, tuple[str, ...]]] = []
    for dotted in dict.fromkeys(leaves):
        path = by_dotted.get(dotted)
        if path is not None and (fields is None or path[0] in fields):
            out.append((dotted, path))
    return tuple(out)


def _box(info: NodeInfo, selection: GridSelection) -> _Box | None:
    """``selection`` resolved against the dataset (indices clamped to its shape), or ``None``
    when the whole-dataset forms apply: a null dataspace, a scalar, a selection made for
    another shape, or a slider over an empty axis (no index exists there; the grid shows the
    zero-size state). Empty row or column spans stay: ``dset[0:0, 0:5]`` reads nothing."""
    shape = info.shape
    spec = selection.spec
    if shape is None or not shape or len(spec.shape) != len(shape):
        return None
    row, col = spec.row_dim, spec.col_dim
    if not 0 <= row < len(shape) or (col is not None and not 0 <= col < len(shape)):
        return None
    if any(n == 0 for d, n in enumerate(shape) if d not in (row, col)):
        return None
    start: list[int] = []
    count: list[int] = []
    items: list[str] = []
    for d, n in enumerate(shape):
        if d in (row, col):
            span = selection.rows if d == row else (selection.cols or (0, n))
            lo, hi = _clamp(span[0], span[1], n)
            start.append(lo)
            count.append(hi - lo)
            items.append(f"{_int_lit(lo)}:{_int_lit(hi)}")
        else:
            i = min(max(operator.index(spec.index[d]), 0), n - 1)
            start.append(i)
            count.append(1)
            items.append(_int_lit(i))
    kept = tuple(sorted(d for d in (row, col) if d is not None))
    axes = None
    if col is not None and row > col:
        axes = f"rows: axis {row}, columns: axis {col}"
    dtype = info.dtype_info
    fields = leaves = None
    if dtype is not None:
        fields = _selected_fields(dtype, selection.fields)
        leaves = _selected_leaves(dtype, selection.leaves, fields)
    return _Box(
        start=tuple(start),
        count=tuple(count),
        items=tuple(items),
        kept=kept,
        rows=count[row],
        cols=count[col] if col is not None else None,
        axes=axes,
        fields=fields,
        leaves=leaves or (),
        reordered=bool(selection.reordered),
    )


def _cell_bytes(dtype: DtypeInfo, fields: tuple[str, ...] | None) -> tuple[int, bool]:
    """Bytes one element of the read takes in memory (only ``fields`` of a compound) and
    whether it holds Python objects (their contents come on top)."""
    read = dtype.read_dtype if dtype.read_dtype is not None else dtype.numpy
    if read is None:
        return max(1, dtype.size), False
    if fields is not None and read.fields is not None:
        parts = [read.fields[name][0] for name in fields if name in read.fields]
        return sum(p.itemsize for p in parts), any(p.hasobject for p in parts)
    return read.itemsize, read.hasobject


def _selection_notes(out: _Snippet, dtype: DtypeInfo, box: _Box) -> None:
    """The comments above a selection's read: reordered columns, and its size above
    :data:`SELECTION_SIZE_NOTE`."""
    if box.reordered:
        out.add("# " + _REORDERED_NOTE)
    per_cell, objects = _cell_bytes(dtype, box.fields)
    nbytes = box.cells * per_cell
    if nbytes > SELECTION_SIZE_NOTE:
        what = f"{box.rows:,} rows"
        if box.cols is not None:
            what = f"{box.rows:,} × {box.cols:,} cells"
        size = ("at least " if objects else "") + fmt_bytes(nbytes)
        out.add(f"# {what}: {size} in memory")


def _names_arg(out: _Snippet, fields: tuple[str, ...]) -> str:
    """A list literal of ``fields``; more than :data:`FIELDS_WRAP_AT` names are listed in
    ``names`` first, 8 per line, and the argument is ``names``."""
    literals = [_str_lit(name) for name in fields]
    if len(literals) <= FIELDS_WRAP_AT:
        return f"[{', '.join(literals)}]"
    out.add("names = [")
    for i in range(0, len(literals), _NAMES_PER_LINE):
        out.add(_INDENT + ", ".join(literals[i : i + _NAMES_PER_LINE]) + ",")
    out.add("]")
    return "names"


def _fields_expr(out: _Snippet, fields: tuple[str, ...] | None) -> str:
    """``dset`` or ``dset.fields([...])`` (see :func:`_names_arg`)."""
    if fields is None:
        return "dset"
    return f"dset.fields({_names_arg(out, fields)})"


def _leaf_lines(out: _Snippet, leaves: tuple[tuple[str, tuple[str, ...]], ...]) -> None:
    """``cols = {...}``: each selected leaf looked up in the members read."""
    if not leaves:
        return
    entries = [
        f"{_str_lit(dotted)}: data" + "".join(f"[{_str_lit(n)}]" for n in path)
        for dotted, path in leaves
    ]
    inline = "cols = {" + ", ".join(entries) + "}"
    if len(entries) <= _INLINE_LEAVES and len(_INDENT + inline) <= _INLINE_WIDTH:
        out.add(inline)
        return
    out.add("cols = {")
    out.extend(_INDENT + entry + "," for entry in entries)
    out.add("}")


def _repair_lines(
    out: _Snippet, dtype: DtypeInfo, var: str, *, scalar: bool, fields: tuple[str, ...] | None
) -> None:
    """Swap back the big-endian variable-length numbers h5py 3.16 leaves unswapped (only
    elements h5py labels native: the ones it labels big-endian hold the right values)."""
    read = dtype.read_dtype if dtype.read_dtype is not None else dtype.numpy
    if read is None or not dtype.has_vlen:
        return
    for path in swapped_vlen_paths(dtype, read):
        if fields is not None and path and path[0] not in fields:
            continue
        target = var + "".join(f"[{_str_lit(n)}]" for n in path)
        member = _member_type(dtype, path)
        if scalar and member is not None and member.hdf5_class == "vlen":
            out.add(f"if {target}.dtype.isnative:" + _comment(_UNSWAPPED_NOTE))
            out.add(_INDENT + f"{target}.byteswap(inplace=True)")
            continue
        out.add(f"for v in {target}.flat:" + _comment(_UNSWAPPED_NOTE))
        out.add(_INDENT + "if v.dtype.isnative:")
        out.add(_INDENT * 2 + "v.byteswap(inplace=True)")


def _hyperslab_lines(
    out: _Snippet, dtype: DtypeInfo, box: _Box, buf_dtype: str, *, mtype: str, note: str | None
) -> None:
    """A low-level read of the selection only: the file selection is the box, the memory space
    the result's shape (slider dimensions dropped); then the selected members of a compound
    (HDF5 reads whole records into ``buf``) and ``.T`` for the grid's orientation."""
    out.numpy = True
    _selection_notes(out, dtype, box)
    shape = _tuple_lit(box.result_shape)
    out.add("fspace = dset.id.get_space()")
    out.add(f"fspace.select_hyperslab({_tuple_lit(box.start)}, {_tuple_lit(box.count)})")
    out.add(f"mspace = h5py.h5s.create_simple({shape})")
    out.add(f"buf = numpy.empty({shape}, {buf_dtype})")
    out.add(f"dset.id.read(mspace, fspace, buf, mtype={mtype})" + (_comment(note) if note else ""))
    expr = "buf"
    if box.fields is not None:
        expr += f"[{_names_arg(out, box.fields)}]"
    if box.axes is not None:
        expr += ".T"
    if expr != "buf" or box.leaves:
        out.add(f"data = {expr}" + (_comment(box.axes) if box.axes is not None else ""))
    _leaf_lines(out, box.leaves)


def _selection_read(out: _Snippet, dtype: DtypeInfo, box: _Box) -> None:
    """``data = dset[...]`` for a grid selection (see the module notes)."""
    _selection_notes(out, dtype, box)
    expr = _fields_expr(out, box.fields) + "[" + ", ".join(box.items) + "]"
    if box.axes is not None:
        out.add(f"data = {expr}.T" + _comment(box.axes))
    else:
        out.add(f"data = {expr}")
    _repair_lines(out, dtype, "data", scalar=False, fields=box.fields)
    _leaf_lines(out, box.leaves)


def _read_lines(out: _Snippet, info: NodeInfo, selection: GridSelection | None = None) -> None:
    """How the dataset bound to ``dset`` is read (see the module notes)."""
    dtype = info.dtype_info
    if info.shape is None or info.is_empty:
        _metadata_only(out, "None: empty dataspace")
        return
    if dtype is None:
        _metadata_only(out, "values cannot be read: the datatype is unknown")
        return
    if dtype.unsupported_reason:
        _metadata_only(out, f"values cannot be read: {dtype.unsupported_reason}")
        return
    missing = info.unavailable_filters
    if missing:
        names = ", ".join(f"{f.name} ({f.id})" for f in missing)
        _metadata_only(out, f"values cannot be read: filter {names} is not available")
        return
    if dtype.hdf5_class == "compound" and _has_raw_members(dtype):
        _metadata_only(out, "TIME/OPAQUE members need a raw member conversion")
        return
    box = _box(info, selection) if selection is not None else None
    if _is_raw(dtype):
        if box is not None:
            raw = f'"V{dtype.size}"'
            _hyperslab_lines(out, dtype, box, raw, mtype="dset.id.get_type()", note="raw bytes")
        elif _low_level_size_ok(out, info):
            out.add(f'buf = numpy.empty(dset.shape, "V{dtype.size}")')
            out.add(
                "dset.id.read(h5py.h5s.ALL, h5py.h5s.ALL, buf, mtype=dset.id.get_type())"
                + _comment("raw bytes")
            )
        return
    widened = dtype.conversion_note is not None and dtype.hdf5_class in _WIDENED_CLASSES
    if dtype.numpy is None or widened:
        read = dtype.read_dtype
        if read is None or read.hasobject:
            _metadata_only(out, "values need TinyH5's conversion of variable-length members")
            return
        if dtype.hdf5_class == "complex" and read.kind == "c":
            # HDF5 widens its native complex class only through native complex types.
            native = "NATIVE_FLOAT_COMPLEX" if read.itemsize == 8 else "NATIVE_DOUBLE_COMPLEX"
            mtype = f"h5py.h5t.{native}"
        else:
            mtype = "h5py.h5t.py_create(buf.dtype)"
        note = dtype.conversion_note
        if box is not None:
            buf_dtype = f"numpy.dtype({_dtype_expr(read)})"
            _hyperslab_lines(out, dtype, box, buf_dtype, mtype=mtype, note=note)
            return
        if not _low_level_size_ok(out, info):
            return
        out.add(f"buf = numpy.empty(dset.shape, numpy.dtype({_dtype_expr(read)}))")
        out.add(
            f"dset.id.read(h5py.h5s.ALL, h5py.h5s.ALL, buf, mtype={mtype})"
            + (_comment(note) if note else "")
        )
        return
    if box is not None:
        _selection_read(out, dtype, box)
    elif info.shape == ():
        fields = None
        if selection is not None:
            fields = _selected_fields(dtype, selection.fields)
        out.add(f"value = {_fields_expr(out, fields)}[()]")
        _repair_lines(out, dtype, "value", scalar=True, fields=fields)
    elif info.size == 0:
        out.add("data = dset[...]")
    else:
        rows = min(info.shape[0], PREVIEW_ROWS)
        out.add(f"data = dset[0:{_int_lit(rows)}]")
        _repair_lines(out, dtype, "data", scalar=False, fields=None)


def _dataset_lines(
    out: _Snippet, info: NodeInfo, path: str, selection: GridSelection | None = None
) -> None:
    dtype = info.dtype_info
    shape = "empty" if info.shape is None else _dims_text(info.shape)
    summary = f"{dtype.short if dtype is not None else 'dataset'} · {shape}"
    if info.external_files:
        out.add("dapl = h5py.h5p.create(h5py.h5p.DATASET_ACCESS)")
        out.add('dapl.set_efile_prefix(b"${ORIGIN}")' + _comment("raw files next to this file"))
        out.add(
            f"dset = h5py.Dataset(h5py.h5d.open(f.id, {_name_bytes_lit(path)}, dapl))"
            + _comment(summary)
        )
    else:
        out.add(f"dset = f[{_str_lit(path)}]" + _comment(summary))
    _read_lines(out, info, selection)


def _group_lines(out: _Snippet, info: NodeInfo, path: str) -> None:
    summary = "group"
    if info.child_count is not None:
        summary += f" · {info.child_count:,} link{'' if info.child_count == 1 else 's'}"
    out.add(f"grp = f[{_str_lit(path)}]" + _comment(summary))
    out.add(f"names = list(grp)[:{GROUP_NAMES}]")


def _datatype_lines(out: _Snippet, info: NodeInfo, path: str) -> None:
    dtype = info.dtype_info
    if dtype is not None and dtype.numpy is not None:
        out.add(f"dtype = f[{_str_lit(path)}].dtype" + _comment(dtype.short))
        return
    reason = dtype.short if dtype is not None else "named datatype"
    out.add(f"tid = h5py.h5t.open(f.id, {_name_bytes_lit(path)})" + _comment(reason))
    out.add("size = tid.get_size()" + _comment("NumPy has no equivalent of this type"))


def _object_lines(
    out: _Snippet, info: NodeInfo, path: str, selection: GridSelection | None = None
) -> None:
    kind = info.object_kind
    if kind is NodeKind.DATASET:
        _dataset_lines(out, info, path, selection)
    elif kind is NodeKind.GROUP:
        _group_lines(out, info, path)
    elif kind is NodeKind.DATATYPE:
        _datatype_lines(out, info, path)


def _link_lines(
    out: _Snippet, info: NodeInfo, path: str, selection: GridSelection | None = None
) -> None:
    get = f"link = f.get({_str_lit(path)}, getlink=True)"
    link = info.link
    if info.kind is NodeKind.BROKEN_LINK:
        reason = info.broken_reason or "the target cannot be reached"
        target = f" → {link.text}" if link is not None else ""
        out.add(get + _comment(f"broken{target}: {reason}"))
        return
    if info.kind is NodeKind.UNKNOWN_LINK or link is None:
        out.add(get + _comment("user-defined link: h5py does not follow it"))
        return
    word = "soft" if link.kind == "soft" else "external"
    out.add(get + _comment(f"{word} link → {link.text}"))
    if info.target_kind is None:
        out.add(f"# obj = f[{_str_lit(path)}] follows the link")
        return
    _object_lines(out, info, path, selection)


def _attr_lines(out: _Snippet, path: str, attr: str, unreadable: str | None) -> None:
    obj = f"f[{_str_lit(path)}]"
    if unreadable:
        out.add(
            f"shape = {obj}.attrs.get_id({_str_lit(attr)}).shape"
            + _comment(f"values cannot be read: {unreadable}")
        )
        return
    out.add(f"value = {obj}.attrs[{_str_lit(attr)}]")


def _open_args(file_path: str, open_kwargs: Mapping[str, object] | None) -> str:
    args = [_str_lit(file_path), '"r"']
    for key, value in (open_kwargs or {}).items():
        if not key.isidentifier():
            raise ValueError(f"{key!r} is not a keyword argument name")
        args.append(f"{key}={_value_lit(value)}")
    return ", ".join(args)


def snippet_for(
    file_path: str,
    info: NodeInfo,
    *,
    attr: str | None = None,
    open_kwargs: Mapping[str, object] | None = None,
    attr_unreadable: str | None = None,
    selection: GridSelection | None = None,
) -> str:
    """A runnable h5py script for the object ``info`` describes in ``file_path`` (or for its
    attribute ``attr``).

    ``open_kwargs`` are written into ``h5py.File(...)`` (``{"locking": False}`` for files that
    needed a lock retry, ``{"swmr": True}`` for SWMR files). ``attr_unreadable`` is the reason
    an attribute's values cannot be read (``AttrRow.error``): the snippet then reads its shape
    only. ``info`` should be inspected with links resolved, so a link's snippet can read what it
    reaches. ``selection`` (the data grid's, for a dataset) makes the snippet read exactly that
    selection in the grid's orientation (module notes); it is ignored for other objects and
    with ``attr``. A pandas table target's snippet is ``tables.pandas_snippet`` (5.4): the
    selection's rows and, unless every column is selected, its columns."""
    target = split_target(info.path)
    if target is not None and attr is None:
        return _table_snippet(file_path, info, target[0], selection)
    out = _Snippet()
    path = info.path
    if attr is not None:
        _attr_lines(out, path, attr, attr_unreadable)
    elif info.link is not None or info.kind in (NodeKind.BROKEN_LINK, NodeKind.UNKNOWN_LINK):
        _link_lines(out, info, path, selection)
    else:
        _object_lines(out, info, path, selection)
    if not out.lines:
        out.add(f"obj = f[{_str_lit(path)}]")
    imports = ["import h5py"]
    if attr is None and _needs_plugin(info):
        imports.append("import hdf5plugin")
    if out.numpy:
        imports.append("import numpy")
    lines = [
        *imports,
        "",
        f"with h5py.File({_open_args(file_path, open_kwargs)}) as f:",
        *(_INDENT + line for line in out.lines),
    ]
    return "\n".join(lines) + "\n"


def _table_snippet(
    file_path: str, info: NodeInfo, group: str, selection: GridSelection | None
) -> str:
    """The pandas snippet of a table target (5.4): the grid selection's rows and selected
    columns (``fields``: the synthetic compound's members are the table's column names)."""
    kind = info.table_kind or "pandas_frame"
    rows: tuple[int, int] | None = None
    columns: list[str] | None = None
    if selection is not None:
        rows = (int(selection.rows[0]), int(selection.rows[1]))
        if selection.fields is not None:
            columns = list(selection.fields)
    return pandas_snippet(file_path, group, kind, rows, columns)
