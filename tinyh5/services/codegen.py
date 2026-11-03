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

String literals are double-quoted with escapes; a path or name that is not valid UTF-8
(surrogate-escaped bytes) becomes a bytes literal, which h5py accepts. Integers of 10,000 and
more are written with underscores. Thread: any (no state).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Final

import numpy as np

from tinyh5.core.dtypes import DtypeInfo
from tinyh5.core.nodeinfo import NodeInfo, NodeKind
from tinyh5.core.util import MiB, fmt_bytes

__all__ = [
    "BUILTIN_FILTERS",
    "LOW_LEVEL_MAX_BYTES",
    "PREVIEW_ROWS",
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

_INDENT: Final = "    "
_RAW_CLASSES: Final = frozenset({"time", "opaque"})
_RAW_ARRAY_PREFIXES: Final = ("time (", "opaque[")
_WIDENED_CLASSES: Final = frozenset({"float", "complex"})
_MAX_COMMENT: Final = 160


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


def _read_lines(out: _Snippet, info: NodeInfo) -> None:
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
    if _is_raw(dtype):
        if _low_level_size_ok(out, info):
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
        if not _low_level_size_ok(out, info):
            return
        out.add(f"buf = numpy.empty(dset.shape, numpy.dtype({_dtype_expr(read)}))")
        if dtype.hdf5_class == "complex" and read.kind == "c":
            # HDF5 widens its native complex class only through native complex types.
            native = "NATIVE_FLOAT_COMPLEX" if read.itemsize == 8 else "NATIVE_DOUBLE_COMPLEX"
            mtype = f"h5py.h5t.{native}"
        else:
            mtype = "h5py.h5t.py_create(buf.dtype)"
        note = dtype.conversion_note
        out.add(
            f"dset.id.read(h5py.h5s.ALL, h5py.h5s.ALL, buf, mtype={mtype})"
            + (_comment(note) if note else "")
        )
        return
    if info.shape == ():
        out.add("value = dset[()]")
    elif info.size == 0:
        out.add("data = dset[...]")
    else:
        rows = min(info.shape[0], PREVIEW_ROWS)
        out.add(f"data = dset[0:{_int_lit(rows)}]")


def _dataset_lines(out: _Snippet, info: NodeInfo, path: str) -> None:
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
    _read_lines(out, info)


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


def _object_lines(out: _Snippet, info: NodeInfo, path: str) -> None:
    kind = info.object_kind
    if kind is NodeKind.DATASET:
        _dataset_lines(out, info, path)
    elif kind is NodeKind.GROUP:
        _group_lines(out, info, path)
    elif kind is NodeKind.DATATYPE:
        _datatype_lines(out, info, path)


def _link_lines(out: _Snippet, info: NodeInfo, path: str) -> None:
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
    _object_lines(out, info, path)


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
) -> str:
    """A runnable h5py script for the object ``info`` describes in ``file_path`` (or for its
    attribute ``attr``).

    ``open_kwargs`` are written into ``h5py.File(...)`` (``{"locking": False}`` for files that
    needed a lock retry, ``{"swmr": True}`` for SWMR files). ``attr_unreadable`` is the reason
    an attribute's values cannot be read (``AttrRow.error``): the snippet then reads its shape
    only. ``info`` should be inspected with links resolved, so a link's snippet can read what it
    reaches."""
    out = _Snippet()
    path = info.path
    if attr is not None:
        _attr_lines(out, path, attr, attr_unreadable)
    elif info.link is not None or info.kind in (NodeKind.BROKEN_LINK, NodeKind.UNKNOWN_LINK):
        _link_lines(out, info, path)
    else:
        _object_lines(out, info, path)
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
