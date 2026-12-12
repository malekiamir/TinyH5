"""Readable descriptions of HDF5 datatypes, and the memory dtypes used to read them.

:func:`describe_type` turns an h5py ``TypeID`` (a dataset's, an attribute's or a committed
datatype's) into a :class:`DtypeInfo`: a one-line ``short`` description for badges and grid
headers, a multi-line ``long`` one for the Inspector (compound members expanded with absolute
byte offsets), h5py's NumPy mapping, and the ``read_dtype`` the Slicer should request in memory.
Only type metadata is touched; no dataset values are read.

Facts measured with h5py 3.16 / HDF5 2.0 that shape ``read_dtype``:

* HDF5 converts float formats NumPy cannot hold. An x87 80-bit long double read through a
  float64 memory type gives exact float64 values, and so do IEEE binary128, bfloat16 and the
  half-precision complex type through float32/complex64. h5py's high-level reads
  (``dset[...]``, ``dset.astype(...)``) fail for types it cannot map, because computing
  ``Dataset.dtype`` raises, so such data must be read with ``DatasetID.read(...,
  mtype=h5py.h5t.py_create(read_dtype))``.
* HDF5 has no conversion path out of a TIME type, out of a tagged OPAQUE type, or from a
  big-endian bitfield to a native integer. Raw bytes of TIME/OPAQUE data are read with the
  file's own type as the memory type (inside a compound: the file's member type for those
  members), and bitfields keep the file's byte order in ``read_dtype``.
* HDF5 2.0 converts its native COMPLEX class to h5py's compound ``{r, i}`` memory type only
  when both have identical parts (same float, same byte order), so native complex data keeps
  the file's byte order in ``read_dtype``. Widening (complex32 → complex64) works only through
  a native complex memory type (``h5t.NATIVE_FLOAT_COMPLEX``), not ``py_create(complex64)``.
* h5py returns the elements of variable-length sequences of big-endian numbers without
  byte-swapping them (the arrays are labelled native but hold big-endian bytes), whatever
  memory dtype is requested; ``byteswap()`` repairs them.
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Final, Literal, TypeAlias, cast

import numpy as np
from h5py import h5t

from tinyh5.core.errors import describe_exception
from tinyh5.core.util import fmt_bytes

__all__ = [
    "ByteOrder",
    "DtypeInfo",
    "FieldInfo",
    "HDF5Class",
    "describe_dtype",
    "describe_type",
    "repair_vlen",
    "swapped_vlen_paths",
    "synthetic_compound",
    "to_native",
]

#: HDF5 datatype classes. ``"complex"`` is HDF5 2.0's native complex class (``H5T_COMPLEX``);
#: complex numbers stored the h5py way are a ``"compound"`` with ``is_complex`` set. Declared
#: with ``TypeAlias`` so that ``typing.get_args(HDF5Class)`` lists the classes at runtime.
HDF5Class: TypeAlias = Literal[  # noqa: UP040
    "integer",
    "float",
    "time",
    "string",
    "bitfield",
    "opaque",
    "compound",
    "reference",
    "enum",
    "vlen",
    "array",
    "complex",
    "unknown",
]
ByteOrder: TypeAlias = Literal["little", "big", "none"]  # noqa: UP040

_NATIVE_ORDER: Final[ByteOrder] = "little" if sys.byteorder == "little" else "big"
_ORDER_SUFFIXES: Final = (" (big-endian)", " (little-endian)", " (VAX order)")

#: Enum labels listed in ``DtypeInfo.long`` before the list is cut with "…".
_ENUM_LONG_LABELS: Final = 64
#: Member lines in a compound's ``long`` text. The widest real tables have a few thousand
#: columns (zoo.h5's compound_wide has 3000); the cap keeps a pathological type bounded.
_MAX_MEMBER_LINES: Final = 10_000
#: Characters of an opaque tag shown in ``short`` (``long`` shows the whole tag).
_MAX_TAG_CHARS: Final = 40
#: Member conversion notes quoted in a compound's ``conversion_note``.
_MAX_NOTES: Final = 3

#: HDF5 2.0 added the COMPLEX class (11); h5py 3.16 exposes it as ``h5t.COMPLEX``.
_COMPLEX_CLASS: Final = int(getattr(h5t, "COMPLEX", 11))
#: The predefined HDF5 time types (the only TIME types in practice; PyTables Time32/Time64).
_TIME_TYPES: Final = ("UNIX_D32LE", "UNIX_D32BE", "UNIX_D64LE", "UNIX_D64BE")

_NORM_IMPLIED: Final = int(h5t.NORM_IMPLIED)
_NORM_NONE: Final = int(h5t.NORM_NONE)

#: Float layouts by (size, (sign, exp pos, exp size, mantissa pos, mantissa size), bias, norm).
_FLOAT_NAMES: Final[Mapping[tuple[int, tuple[int, ...], int, int], str]] = {
    (2, (15, 10, 5, 0, 10), 15, _NORM_IMPLIED): "float16",
    (4, (31, 23, 8, 0, 23), 127, _NORM_IMPLIED): "float32",
    (8, (63, 52, 11, 0, 52), 1023, _NORM_IMPLIED): "float64",
    (2, (15, 7, 8, 0, 7), 127, _NORM_IMPLIED): "bfloat16",
    (1, (7, 3, 4, 0, 3), 7, _NORM_IMPLIED): "float8 e4m3",
    (1, (7, 2, 5, 0, 2), 15, _NORM_IMPLIED): "float8 e5m2",
}
_IEEE_NAMES: Final = frozenset({"float16", "float32", "float64"})
#: Well-known wide float layouts by (fields, bias, norm), whatever their padded size.
_FLOAT_LAYOUTS: Final[Mapping[tuple[tuple[int, ...], int, int], str]] = {
    ((79, 64, 15, 0, 64), 16383, _NORM_NONE): "80-bit x87 extended precision",
    ((127, 112, 15, 0, 112), 16383, _NORM_IMPLIED): "IEEE 754 binary128 (quadruple precision)",
}

_CHARSETS: Final[Mapping[int, str]] = {int(h5t.CSET_ASCII): "ascii", int(h5t.CSET_UTF8): "utf-8"}
_STRING_PADS: Final[Mapping[int, str]] = {
    int(h5t.STR_NULLTERM): "null-terminated",
    int(h5t.STR_NULLPAD): "null-padded",
    int(h5t.STR_SPACEPAD): "space-padded",
}
#: Classes whose element format HDF5 converts (used for vlen sequences h5py cannot map).
_CONVERTIBLE: Final = frozenset({"integer", "float", "complex", "enum"})


class _EnumLabels(Mapping[int, str]):
    """Immutable value → label mapping. Unlike ``MappingProxyType`` it is hashable and
    picklable, so :class:`DtypeInfo` stays hashable and can cross process boundaries."""

    __slots__ = ("_labels",)

    def __init__(self, items: Iterable[tuple[int, str]]) -> None:
        self._labels: dict[int, str] = dict(items)

    def __getitem__(self, key: int) -> str:
        return self._labels[key]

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
        return f"EnumLabels({self._labels!r})"


@dataclass(frozen=True, slots=True)
class FieldInfo:
    """One compound member."""

    name: str  #: member name (the leaf name for flattened members)
    dotted: str  #: ``"pos.x"`` for nested members, the plain name at the top level
    offset: int  #: absolute byte offset within the top-level element
    type: DtypeInfo


@dataclass(frozen=True, slots=True)
class DtypeInfo:
    """Everything the viewer needs to know about one HDF5 datatype (metadata only)."""

    hdf5_class: HDF5Class
    size: int  #: bytes per element as HDF5 reports it (``H5Tget_size``)
    short: str  #: one-line description, e.g. ``"int32 (big-endian)"``, ``"compound (7 fields)"``
    long: str = field(repr=False)  #: multi-line; compound members expanded recursively
    numpy: np.dtype[Any] | None  #: h5py's dtype; ``None`` if h5py cannot map the type
    #: Dtype the Slicer should request in memory: native byte order where HDF5 can convert
    #: (bitfields and HDF5 2.0 native complex keep the file's order, see the module notes),
    #: float64/complex64/complex128 for formats NumPy cannot hold, raw ``V<size>`` bytes for
    #: TIME and unknown classes; ``None`` only when the values cannot be read at all.
    read_dtype: np.dtype[Any] | None
    conversion_note: str | None = None  #: e.g. ``"80-bit long double shown as float64"``
    byte_order: ByteOrder = "none"
    is_object: bool = False  #: values are Python objects (vlen data, references, arrays of them)
    has_vlen: bool = False  #: variable-length strings or sequences anywhere in the type
    has_refs: bool = False  #: references anywhere in the type
    is_bitfield: bool = False
    is_enum: bool = False  #: an enum other than h5py's bool enum
    is_bool: bool = False
    is_complex: bool = False
    is_string: bool = False
    fields: tuple[FieldInfo, ...] = field(default=(), repr=False)  #: top-level members
    flat_fields: tuple[FieldInfo, ...] = field(default=(), repr=False)  #: leaves (grid columns)
    enum_labels: Mapping[int, str] | None = field(default=None, repr=False)
    unsupported_reason: str | None = None  #: set when values cannot be read at all


# --------------------------------------------------------------------------------------------
# Small helpers


def _decode(raw: Any) -> str:
    """Member names, enum labels and tags as text. Bytes that are not UTF-8 survive as lone
    surrogates (``surrogateescape``), so ``name.encode("utf-8", "surrogateescape")`` gives back
    the exact bytes HDF5 holds: the Slicer looks compound members up by that name. Display text
    escapes them (see :func:`_printable`)."""
    if isinstance(raw, str):
        return raw
    return bytes(raw).decode("utf-8", errors="surrogateescape")


def _escape(ch: str) -> str:
    """One non-printable character as an escape: ``\\xNN`` for a byte that was not UTF-8
    (a ``surrogateescape`` surrogate), ``\\n``, ``\\t``, ``\\x07``, ``\\u200b``... otherwise."""
    code = ord(ch)
    if 0xDC80 <= code <= 0xDCFF:
        return f"\\x{code - 0xDC00:02x}"
    return ch.encode("unicode_escape").decode("ascii")


def _printable(text: str) -> str:
    """Escape control characters and undecodable bytes so names and tags stay on one line."""
    if text.isprintable():
        return text
    return "".join(ch if ch.isprintable() else _escape(ch) for ch in text)


def _truncate(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _plural(count: int, word: str) -> str:
    return f"{count} {word}" if count == 1 else f"{count} {word}s"


def _suffix(order: ByteOrder) -> str:
    """`` (big-endian)`` for a numeric type whose byte order is not the machine's."""
    if order in ("none", _NATIVE_ORDER):
        return ""
    return f" ({order}-endian)"


def _split_suffix(short: str) -> tuple[str, str]:
    """Split ``"int32 (big-endian)"`` into ``("int32", " (big-endian)")``."""
    for suffix in _ORDER_SUFFIXES:
        if short.endswith(suffix):
            return short[: -len(suffix)], suffix
    return short, ""


def _byte_order(tid: Any, size: int) -> ByteOrder:
    if size <= 1:
        return "none"
    order = int(tid.get_order())
    if order == int(h5t.ORDER_LE):
        return "little"
    if order == int(h5t.ORDER_BE):
        return "big"
    return "none"


def _common_order(infos: Iterable[DtypeInfo]) -> ByteOrder:
    orders: set[ByteOrder] = {info.byte_order for info in infos}
    orders.discard("none")
    return orders.pop() if len(orders) == 1 else "none"


def _try_dtype(tid: Any) -> np.dtype[Any] | None:
    try:
        dtype = tid.dtype
    except Exception:  # h5py raises TypeError/ValueError when there is no NumPy equivalent
        return None
    return dtype if isinstance(dtype, np.dtype) else None


def _shown_as(name: str, numpy_dtype: np.dtype[Any], size: int) -> str | None:
    """A note when h5py maps the type to a NumPy type of another width (bfloat16 → float32)."""
    if numpy_dtype.itemsize == size:
        return None
    return f"{name} shown as {numpy_dtype.name}"


def _join_notes(notes: Sequence[str]) -> str | None:
    if not notes:
        return None
    text = "; ".join(notes[:_MAX_NOTES])
    if len(notes) > _MAX_NOTES:
        text += f"; and {len(notes) - _MAX_NOTES} more"
    return text


def _struct_dtype(
    spec: dict[str, Any], *, align: bool = False, metadata: Mapping[str, Any] | None = None
) -> np.dtype[Any]:
    """``np.dtype({"names": ..., "formats": ..., "offsets": ..., "itemsize": ...})``."""
    if metadata is None:
        dtype: np.dtype[Any] = np.dtype(cast(Any, spec), align=align)
    else:
        dtype = np.dtype(cast(Any, spec), align=align, metadata=dict(metadata))
    return dtype


def _is_struct(info: DtypeInfo) -> bool:
    """A compound shown as members (complex numbers stored as compounds are leaves)."""
    return info.hdf5_class == "compound" and not info.is_complex


# --------------------------------------------------------------------------------------------
# One describer per HDF5 class


def _describe_integer(tid: Any) -> DtypeInfo:
    size = int(tid.get_size())
    signed = int(tid.get_sign()) != int(h5t.SGN_NONE)
    order = _byte_order(tid, size)
    name = f"{'' if signed else 'u'}int{8 * size}"
    short = name + _suffix(order)
    numpy_dtype = _try_dtype(tid)
    if numpy_dtype is not None:
        read_dtype = to_native(numpy_dtype)
        note = _shown_as(name, numpy_dtype, size)
    else:
        # Sizes NumPy lacks (3, 5-7 or more than 8 bytes): HDF5 converts integers of any size.
        read_dtype = _integer_substitute(size, signed=signed)
        note = f"{name} shown as {read_dtype.name}"
        if read_dtype.kind == "f":
            note += " (rounded beyond 2**53)"
    return DtypeInfo(
        hdf5_class="integer",
        size=size,
        short=short,
        long=short + _bits_note(tid, size),
        numpy=numpy_dtype,
        read_dtype=read_dtype,
        conversion_note=note,
        byte_order=order,
    )


def _bits_note(tid: Any, size: int) -> str:
    precision = int(tid.get_precision())
    offset = int(tid.get_offset())
    if precision == 8 * size and offset == 0:
        return ""
    return f", {precision} significant bits at bit offset {offset}"


def _integer_substitute(size: int, *, signed: bool) -> np.dtype[Any]:
    if size > 8:
        return np.dtype(np.float64)
    width = next(w for w in (1, 2, 4, 8) if w >= size)
    return np.dtype(f"{'i' if signed else 'u'}{width}")


def _describe_float(tid: Any) -> DtypeInfo:
    size = int(tid.get_size())
    order = _byte_order(tid, size)
    suffix = " (VAX order)" if int(tid.get_order()) == int(h5t.ORDER_VAX) else _suffix(order)
    layout = tuple(int(v) for v in tid.get_fields())
    ebias = int(tid.get_ebias())
    norm = int(tid.get_norm())
    precision = int(tid.get_precision())
    known = _FLOAT_NAMES.get((size, layout, ebias, norm))
    if known is not None:
        name = known
    elif size > 8:
        name = f"long double ({size} bytes)"
    else:
        name = f"float{8 * size} (custom)"
    short = name + suffix
    described = _FLOAT_LAYOUTS.get((layout, ebias, norm))
    if known in _IEEE_NAMES:
        long = short
    elif described is not None:
        long = f"{short}: {described}"
    else:
        spos, epos, esize, mpos, msize = layout
        long = (
            f"{short}: {precision}-bit float, sign bit {spos}, {esize}-bit exponent at bit "
            f"{epos} (bias {ebias}), {msize}-bit mantissa at bit {mpos}"
        )
        if norm == _NORM_NONE:
            long += ", explicit leading bit"
    numpy_dtype = _try_dtype(tid)
    if numpy_dtype is not None:
        read_dtype = to_native(numpy_dtype)
        note = _shown_as(name, numpy_dtype, size)
    else:
        # HDF5 converts between float formats, so reading through float64 always works.
        read_dtype = np.dtype(np.float64)
        note = (
            f"{precision}-bit long double shown as float64"
            if size > 8
            else f"{name} shown as float64"
        )
    return DtypeInfo(
        hdf5_class="float",
        size=size,
        short=short,
        long=long,
        numpy=numpy_dtype,
        read_dtype=read_dtype,
        conversion_note=note,
        byte_order=order,
    )


def _predefined_time_name(tid: Any) -> str | None:
    for name in _TIME_TYPES:
        predefined = getattr(h5t, name, None)
        if predefined is not None and tid.equal(predefined):
            return name
    return None


def _describe_time(tid: Any) -> DtypeInfo:
    # h5py's TypeTimeID has no get_order(); the byte order comes from the predefined type.
    size = int(tid.get_size())
    predefined = _predefined_time_name(tid)
    order: ByteOrder = "none"
    if predefined is not None and size > 1:
        order = "little" if predefined.endswith("LE") else "big"
    short = f"time ({size} bytes)" + _suffix(order)
    return DtypeInfo(
        hdf5_class="time",
        size=size,
        short=short,
        long=short if predefined is None else f"{short}, H5T_{predefined}",
        numpy=_try_dtype(tid),
        read_dtype=np.dtype(f"V{size}"),
        conversion_note="time values shown as raw bytes",
        byte_order=order,
    )


def _describe_string(tid: Any) -> DtypeInfo:
    size = int(tid.get_size())
    variable = bool(tid.is_variable_str())
    cset = int(tid.get_cset())
    encoding = _CHARSETS.get(cset, f"charset {cset}")
    fallback: np.dtype[Any]
    if variable:
        short = f"string (vlen, {encoding})"
        long = short
        vlen_type = str if cset == int(h5t.CSET_UTF8) else bytes
        fallback = np.dtype("O", metadata={"vlen": vlen_type})
    else:
        short = f"string[{size}] ({encoding})"
        long = f"{short}, {_STRING_PADS.get(int(tid.get_strpad()), 'unknown padding')}"
        fallback = np.dtype(f"S{size}")
    numpy_dtype = _try_dtype(tid)
    return DtypeInfo(
        hdf5_class="string",
        size=size,
        short=short,
        long=long,
        numpy=numpy_dtype,
        read_dtype=numpy_dtype if numpy_dtype is not None else fallback,
        is_object=variable,
        has_vlen=variable,
        is_string=True,
    )


def _describe_bitfield(tid: Any) -> DtypeInfo:
    size = int(tid.get_size())
    order = _byte_order(tid, size)
    short = f"bitfield{8 * size}" + _suffix(order)
    numpy_dtype = _try_dtype(tid)
    # HDF5 cannot convert a big-endian bitfield to a native integer memory type ("no
    # appropriate function for conversion path"), so the file's byte order is kept.
    return DtypeInfo(
        hdf5_class="bitfield",
        size=size,
        short=short,
        long=short,
        numpy=numpy_dtype,
        read_dtype=numpy_dtype if numpy_dtype is not None else np.dtype(f"V{size}"),
        conversion_note=None if numpy_dtype is not None else "bitfield shown as raw bytes",
        byte_order=order,
        is_bitfield=True,
    )


def _describe_opaque(tid: Any) -> DtypeInfo:
    size = int(tid.get_size())
    tag = _printable(_decode(tid.get_tag()).rstrip("\x00").strip())
    base = f"opaque[{size}]"
    numpy_dtype = _try_dtype(tid)
    return DtypeInfo(
        hdf5_class="opaque",
        size=size,
        short=f"{base} '{_truncate(tag, _MAX_TAG_CHARS)}'" if tag else base,
        long=f"{base} '{tag}'" if tag else base,
        numpy=numpy_dtype,
        read_dtype=numpy_dtype if numpy_dtype is not None else np.dtype(f"V{size}"),
    )


def _member(tid: Any, index: int) -> FieldInfo:
    name = _decode(tid.get_member_name(index))
    offset = int(tid.get_member_offset(index))
    return FieldInfo(name, name, offset, describe_type(tid.get_member_type(index)))


def _flatten(fields: Sequence[FieldInfo]) -> tuple[FieldInfo, ...]:
    """Leaf members with dotted names and absolute offsets (nested compounds expanded)."""
    flat: list[FieldInfo] = []
    for member in fields:
        if _is_struct(member.type):
            flat.extend(
                FieldInfo(
                    leaf.name,
                    f"{member.name}.{leaf.dotted}",
                    member.offset + leaf.offset,
                    leaf.type,
                )
                for leaf in member.type.flat_fields
            )
        else:
            flat.append(member)
    return tuple(flat)


def _count_member_lines(fields: Sequence[FieldInfo]) -> int:
    return sum(
        1 + (_count_member_lines(m.type.fields) if _is_struct(m.type) else 0) for m in fields
    )


def _append_member_lines(
    lines: list[str], fields: Sequence[FieldInfo], depth: int, base: int
) -> None:
    for member in fields:
        if len(lines) > _MAX_MEMBER_LINES:
            return
        offset = base + member.offset
        lines.append(f"{'  ' * depth}{_printable(member.name)}: {member.type.short} @{offset}")
        if _is_struct(member.type):
            _append_member_lines(lines, member.type.fields, depth + 1, offset)


def _compound_long(header: str, fields: Sequence[FieldInfo]) -> str:
    lines = [header]
    _append_member_lines(lines, fields, 1, 0)
    total = _count_member_lines(fields)
    if total > _MAX_MEMBER_LINES:
        lines.append(f"  … {total - _MAX_MEMBER_LINES} more members")
    return "\n".join(lines)


def _restructure(numpy_dtype: np.dtype[Any], fields: Sequence[FieldInfo]) -> np.dtype[Any] | None:
    """h5py's structured dtype with each member replaced by its ``read_dtype``, keeping the
    file layout (offsets, itemsize); the same object when nothing changes; ``None`` when the
    members do not line up with h5py's mapping."""
    if numpy_dtype.names is None or numpy_dtype.fields is None:
        return None
    if tuple(numpy_dtype.names) != tuple(m.name for m in fields):
        return None
    formats: list[np.dtype[Any]] = []
    changed = False
    for member in fields:
        current: np.dtype[Any] = numpy_dtype.fields[member.name][0]
        wanted = member.type.read_dtype
        if wanted is None or wanted.itemsize != current.itemsize:
            return None
        changed = changed or wanted != current
        formats.append(wanted)
    if not changed:
        return numpy_dtype
    spec: dict[str, Any] = {
        "names": list(numpy_dtype.names),
        "formats": formats,
        "offsets": [int(numpy_dtype.fields[name][1]) for name in numpy_dtype.names],
        "itemsize": numpy_dtype.itemsize,
    }
    return _struct_dtype(spec)


def _compound_read(
    fields: Sequence[FieldInfo], flat: Sequence[FieldInfo], numpy_dtype: np.dtype[Any] | None
) -> tuple[np.dtype[Any] | None, str | None, str | None]:
    """``(read_dtype, conversion_note, unsupported_reason)`` of a compound."""
    notes = [f"{m.dotted}: {m.type.conversion_note}" for m in flat if m.type.conversion_note]
    notes += [f"{m.dotted} cannot be read" for m in flat if m.type.read_dtype is None]
    read_dtype = None if numpy_dtype is None else _restructure(numpy_dtype, fields)
    if read_dtype is None:
        # Packed layout by name: member read dtypes may be narrower or wider than the file's
        # (x87 → float64), and HDF5 matches compound members by name, not by offset.
        parts = [(m.name, m.type.read_dtype) for m in fields if m.type.read_dtype is not None]
        try:
            read_dtype = np.dtype(parts) if parts else None
        except (TypeError, ValueError):
            read_dtype = None
    reason = None
    if read_dtype is None and fields:
        reason = "None of the compound's members can be read."
    return read_dtype, _join_notes(notes), reason


def _describe_compound(tid: Any) -> DtypeInfo:
    size = int(tid.get_size())
    numpy_dtype = _try_dtype(tid)
    if numpy_dtype is not None and numpy_dtype.kind == "c":
        return _describe_complex_compound(tid, size, numpy_dtype)
    count = int(tid.get_nmembers())
    fields = tuple(_member(tid, i) for i in range(count))
    flat = _flatten(fields)
    read_dtype, note, reason = _compound_read(fields, flat, numpy_dtype)
    return DtypeInfo(
        hdf5_class="compound",
        size=size,
        short=f"compound ({_plural(count, 'field')})",
        long=_compound_long(f"compound ({_plural(count, 'field')}, {size} bytes)", fields),
        numpy=numpy_dtype,
        read_dtype=read_dtype,
        conversion_note=note,
        byte_order=_common_order(m.type for m in flat),
        has_vlen=any(m.type.has_vlen for m in fields),
        has_refs=any(m.type.has_refs for m in fields),
        fields=fields,
        flat_fields=flat,
        unsupported_reason=reason,
    )


def _describe_complex_compound(tid: Any, size: int, numpy_dtype: np.dtype[Any]) -> DtypeInfo:
    """h5py stores complex numbers as a compound ``{r, i}`` of two equal floats."""
    real = describe_type(tid.get_member_type(0))
    part, _ = _split_suffix(real.short)
    names = [_printable(_decode(tid.get_member_name(i))) for i in range(int(tid.get_nmembers()))]
    offsets = [int(tid.get_member_offset(i)) for i in range(len(names))]
    members = ", ".join(f"{n}: {part} @{o}" for n, o in zip(names, offsets, strict=True))
    short = f"complex{8 * numpy_dtype.itemsize}" + _suffix(real.byte_order)
    return DtypeInfo(
        hdf5_class="compound",
        size=size,
        short=short,
        long=f"{short}, stored as compound {{{members}}}",
        numpy=numpy_dtype,
        read_dtype=to_native(numpy_dtype),
        byte_order=real.byte_order,
        is_complex=True,
    )


def _describe_complex(tid: Any) -> DtypeInfo:
    """HDF5 2.0's native complex class (``H5T_COMPLEX``)."""
    size = int(tid.get_size())
    part = describe_type(tid.get_super())
    order = _byte_order(tid, size)
    core, _ = _split_suffix(part.short)
    if core in _IEEE_NAMES:
        name = f"complex{8 * size}"
    elif core.startswith("long double"):
        name = f"complex long double ({size} bytes)"
    else:
        name = f"complex {core}"
    short = name + _suffix(order)
    numpy_dtype = _try_dtype(tid)
    note = None
    if numpy_dtype is not None:
        # Kept in file order: HDF5 converts native COMPLEX to h5py's compound memory type
        # only when the parts are identical, so '>c16' cannot be read as '<c16'.
        read_dtype = numpy_dtype
    else:
        # complex32 (two float16) and long double pairs: HDF5 converts between native complex
        # formats (read through h5t.NATIVE_FLOAT_COMPLEX / NATIVE_DOUBLE_COMPLEX).
        read_dtype = np.dtype(np.complex64 if part.size <= 4 else np.complex128)
        note = f"{name} shown as {read_dtype.name}"
    return DtypeInfo(
        hdf5_class="complex",
        size=size,
        short=short,
        long=f"{short}, HDF5 complex type of two {core} parts",
        numpy=numpy_dtype,
        read_dtype=read_dtype,
        conversion_note=note,
        byte_order=order,
        is_complex=True,
    )


def _describe_reference(tid: Any) -> DtypeInfo:
    size = int(tid.get_size())
    if tid.equal(h5t.STD_REF_OBJ):
        short = "object reference"
    elif tid.equal(h5t.STD_REF_DSETREG):
        short = "region reference"
    else:
        short = f"reference ({size} bytes)"
    numpy_dtype = _try_dtype(tid)
    return DtypeInfo(
        hdf5_class="reference",
        size=size,
        short=short,
        long=short,
        numpy=numpy_dtype,
        read_dtype=numpy_dtype,
        is_object=True,
        has_refs=True,
        unsupported_reason=None if numpy_dtype is not None else "h5py cannot read this reference.",
    )


def _describe_enum(tid: Any) -> DtypeInfo:
    size = int(tid.get_size())
    base = describe_type(tid.get_super())
    count = int(tid.get_nmembers())
    members = sorted(
        (int(tid.get_member_value(i)), _decode(tid.get_member_name(i))) for i in range(count)
    )
    listed = ", ".join(f"{_printable(name)}={value}" for value, name in members[:_ENUM_LONG_LABELS])
    if count > _ENUM_LONG_LABELS:
        listed += ", …"
    numpy_dtype = _try_dtype(tid)
    read_dtype = to_native(numpy_dtype) if numpy_dtype is not None else base.read_dtype
    if numpy_dtype is not None and numpy_dtype.kind == "b":
        # h5py's bool: an enum {FALSE=0, TRUE=1}. Rendered as a boolean, not as labels.
        return DtypeInfo(
            hdf5_class="enum",
            size=size,
            short="bool",
            long=f"bool (HDF5 enum {base.short} {{{listed}}})",
            numpy=numpy_dtype,
            read_dtype=read_dtype,
            byte_order=base.byte_order,
            is_bool=True,
        )
    core, suffix = _split_suffix(base.short)
    return DtypeInfo(
        hdf5_class="enum",
        size=size,
        short=f"enum {core} ({_plural(count, 'label')}){suffix}",
        long=f"enum {base.short} {{{listed}}}",
        numpy=numpy_dtype,
        read_dtype=read_dtype,
        conversion_note=None if numpy_dtype is not None else base.conversion_note,
        byte_order=base.byte_order,
        is_enum=True,
        enum_labels=_EnumLabels(members),
    )


def _vlen_read_dtype(numpy_dtype: np.dtype[Any] | None, base: DtypeInfo) -> np.dtype[Any] | None:
    if base.read_dtype is None:
        return None
    if numpy_dtype is None:
        if base.hdf5_class not in _CONVERTIBLE:
            return None
        return np.dtype("O", metadata={"vlen": base.read_dtype})
    metadata = dict(numpy_dtype.metadata or {})
    if metadata.get("vlen") == base.read_dtype:
        return numpy_dtype
    metadata["vlen"] = base.read_dtype
    return np.dtype("O", metadata=metadata)


def _describe_vlen(tid: Any) -> DtypeInfo:
    """Variable-length sequences (vlen strings are TypeStringID, see _describe_string)."""
    size = int(tid.get_size())
    base = describe_type(tid.get_super())
    core, suffix = _split_suffix(base.short)
    short = f"vlen {core}[]{suffix}"
    numpy_dtype = _try_dtype(tid)
    read_dtype = _vlen_read_dtype(numpy_dtype, base)
    reason = None
    if read_dtype is None:
        reason = base.unsupported_reason or (
            f"Variable-length sequences of {base.short} cannot be read."
        )
    return DtypeInfo(
        hdf5_class="vlen",
        size=size,
        short=short,
        long=short if base.long == base.short else f"{short}, elements: {base.long}",
        numpy=numpy_dtype,
        read_dtype=read_dtype,
        conversion_note=base.conversion_note,
        byte_order=base.byte_order,
        is_object=True,
        has_vlen=True,
        has_refs=base.has_refs,
        unsupported_reason=reason,
    )


def _describe_array(tid: Any) -> DtypeInfo:
    size = int(tid.get_size())
    dims = tuple(int(d) for d in tid.get_array_dims())
    base = describe_type(tid.get_super())
    core, suffix = _split_suffix(base.short)
    short = f"{core}[{'×'.join(str(d) for d in dims)}]{suffix}"
    numpy_dtype = _try_dtype(tid)
    read_dtype: np.dtype[Any] | None = None
    reason = base.unsupported_reason
    if base.read_dtype is not None:
        current = None if numpy_dtype is None else numpy_dtype.subdtype
        if current is not None and current[0] == base.read_dtype:
            read_dtype = numpy_dtype
        else:
            try:
                read_dtype = np.dtype((base.read_dtype, dims))
            except (TypeError, ValueError):  # NumPy caps one element at 2**31 - 1 bytes
                reason = f"Array elements of {fmt_bytes(size)} are larger than NumPy supports."
    return DtypeInfo(
        hdf5_class="array",
        size=size,
        short=short,
        long=short if base.long == base.short else f"{short}, elements: {base.long}",
        numpy=numpy_dtype,
        read_dtype=read_dtype,
        conversion_note=base.conversion_note,
        byte_order=base.byte_order,
        is_object=base.is_object,  # an array of vlen strings or references reads as objects
        has_vlen=base.has_vlen,
        has_refs=base.has_refs,
        unsupported_reason=reason if read_dtype is None else None,
    )


def _describe_unknown(tid: Any) -> DtypeInfo:
    size = int(tid.get_size())
    short = f"unknown type ({size} bytes)"
    numpy_dtype = _try_dtype(tid)
    return DtypeInfo(
        hdf5_class="unknown",
        size=size,
        short=short,
        long=f"{short}, HDF5 type class {int(tid.get_class())}",
        numpy=numpy_dtype,
        read_dtype=numpy_dtype if numpy_dtype is not None else np.dtype(f"V{size}"),
        conversion_note=None if numpy_dtype is not None else "values shown as raw bytes",
    )


def _undescribable(tid: Any, exc: Exception) -> DtypeInfo:
    try:
        size = int(tid.get_size())
    except Exception:  # the type itself is unusable (closed or invalid id)
        size = 0
    short = f"unknown type ({size} bytes)"
    return DtypeInfo(
        hdf5_class="unknown",
        size=size,
        short=short,
        long=short,
        numpy=None,
        read_dtype=None,
        unsupported_reason=f"The datatype could not be described ({describe_exception(exc)}).",
    )


_DESCRIBERS: Final[Mapping[int, Callable[[Any], DtypeInfo]]] = {
    int(h5t.INTEGER): _describe_integer,
    int(h5t.FLOAT): _describe_float,
    int(h5t.TIME): _describe_time,
    int(h5t.STRING): _describe_string,
    int(h5t.BITFIELD): _describe_bitfield,
    int(h5t.OPAQUE): _describe_opaque,
    int(h5t.COMPOUND): _describe_compound,
    int(h5t.REFERENCE): _describe_reference,
    int(h5t.ENUM): _describe_enum,
    int(h5t.VLEN): _describe_vlen,
    int(h5t.ARRAY): _describe_array,
    _COMPLEX_CLASS: _describe_complex,
}


# --------------------------------------------------------------------------------------------
# Public API


def describe_type(tid: Any) -> DtypeInfo:
    """Describe an h5py ``TypeID`` (``dset.id.get_type()``, ``attr_id.get_type()``, a
    committed ``Datatype.id``). Reads type metadata only.

    Never raises: a type that cannot even be inspected becomes ``hdf5_class="unknown"`` with
    ``unsupported_reason`` set, so one odd member never hides the rest of a compound.
    """
    try:
        describer = _DESCRIBERS.get(int(tid.get_class()), _describe_unknown)
        return describer(tid)
    except Exception as exc:  # malformed, closed or exotic types must not take the caller down
        return _undescribable(tid, exc)


def describe_dtype(dtype: np.dtype[Any]) -> DtypeInfo:
    """Describe a NumPy dtype through the HDF5 type h5py would create for it
    (``h5py.h5t.py_create(dtype, logical=True)``). Dtypes without an HDF5 equivalent (plain
    ``object``, ``U``, ``datetime64`` without h5py's opaque marker) are described with
    ``unsupported_reason`` set."""
    dt = np.dtype(dtype)
    try:
        tid = h5t.py_create(dt, logical=True)
    except Exception as exc:  # h5py raises TypeError/ValueError for unmappable dtypes
        short = f"{dt} (no HDF5 equivalent)"
        return DtypeInfo(
            hdf5_class="unknown",
            size=int(dt.itemsize),
            short=short,
            long=short,
            numpy=dt,
            read_dtype=None,
            is_object=dt.kind == "O",
            unsupported_reason=f"NumPy type {dt} has no HDF5 equivalent "
            f"({describe_exception(exc)}).",
        )
    return describe_type(tid)


def _packed(parts: Sequence[tuple[str, np.dtype[Any]]]) -> np.dtype[Any] | None:
    """A packed structured dtype of ``parts`` in order (``None`` when there is none)."""
    if not parts:
        return None
    offsets: list[int] = []
    offset = 0
    for _, dt in parts:
        offsets.append(offset)
        offset += dt.itemsize
    spec: dict[str, Any] = {
        "names": [name for name, _ in parts],
        "formats": [dt for _, dt in parts],
        "offsets": offsets,
        "itemsize": offset,
    }
    return _struct_dtype(spec)


def synthetic_compound(names: Sequence[str], members: Sequence[DtypeInfo]) -> DtypeInfo:
    """A compound :class:`DtypeInfo` of ``members`` named ``names``, in order: the type of a
    view assembled from several datasets (a pandas table's columns, Milestone 5b). Members are
    packed by their ``read_dtype`` (``read_dtype`` and ``numpy`` are packed structured dtypes;
    a member that cannot be read is left out of them and named in ``conversion_note``), with
    ``fields``, ``flat_fields`` and the ``short`` / ``long`` texts of a compound of that many
    fields. No HDF5 call. ``ValueError`` when the counts differ, a name repeats or is empty."""
    names = list(names)
    infos = list(members)
    if len(names) != len(infos):
        raise ValueError(f"{len(names)} names for {len(infos)} members")
    if len(set(names)) != len(names) or not all(names):
        raise ValueError("member names must be distinct and non-empty")
    fields: list[FieldInfo] = []
    read_parts: list[tuple[str, np.dtype[Any]]] = []
    numpy_parts: list[tuple[str, np.dtype[Any]]] = []
    numpy_complete = True
    offset = 0
    for name, info in zip(names, infos, strict=True):
        fields.append(FieldInfo(name, name, offset, info))
        if info.read_dtype is not None:
            read_parts.append((name, info.read_dtype))
            offset += info.read_dtype.itemsize
        numpy_dtype = info.numpy if info.numpy is not None else info.read_dtype
        if numpy_dtype is None:
            numpy_complete = False
        else:
            numpy_parts.append((name, numpy_dtype))
    flat = _flatten(fields)
    notes = [f"{m.dotted}: {m.type.conversion_note}" for m in flat if m.type.conversion_note]
    notes += [f"{m.dotted} cannot be read" for m in fields if m.type.read_dtype is None]
    count = len(fields)
    # a frame without columns is a compound of no members (an empty structured dtype)
    read_dtype = _packed(read_parts) if count else np.dtype([])
    return DtypeInfo(
        hdf5_class="compound",
        size=offset,
        short=f"compound ({_plural(count, 'field')})",
        long=_compound_long(f"compound ({_plural(count, 'field')}, {offset} bytes)", fields),
        numpy=(_packed(numpy_parts) if count else np.dtype([])) if numpy_complete else None,
        read_dtype=read_dtype,
        conversion_note=_join_notes(notes),
        byte_order=_common_order(m.type for m in flat),
        has_vlen=any(info.has_vlen for info in infos),
        has_refs=any(info.has_refs for info in infos),
        fields=tuple(fields),
        flat_fields=flat,
        unsupported_reason=(
            "None of the compound's members can be read." if read_dtype is None and fields else None
        ),
    )


def to_native(dtype: np.dtype[Any]) -> np.dtype[Any]:
    """``dtype`` with every multi-byte numeric part in the machine's byte order.

    Returns the very same object when nothing needs to change. Recurses into compound members
    (offsets and itemsize are kept), sub-array bases and h5py's vlen base type, and keeps h5py's
    metadata (enum labels, vlen and reference markers). h5py's opaque-mapped dtypes
    (``datetime64`` stored as tagged OPAQUE) are left alone: HDF5 cannot convert between OPAQUE
    types with different tags, so they must be read in the file's byte order.

    This is a pure NumPy transformation. To choose a memory dtype for reading, use
    :attr:`DtypeInfo.read_dtype`, which also knows which HDF5 classes cannot be byte-swapped
    during a read (bitfields, HDF5 2.0 native complex).
    """
    converted = _native(dtype)
    return dtype if converted is None else converted


def _native(dt: np.dtype[Any]) -> np.dtype[Any] | None:
    """The native version of ``dt``, or ``None`` when ``dt`` is already native."""
    metadata = dt.metadata
    if metadata is not None and metadata.get("h5py_opaque"):
        return None
    if dt.names is not None:
        return _native_struct(dt)
    if dt.subdtype is not None:
        base, shape = dt.subdtype
        new_base = _native(base)
        if new_base is None:
            return None
        if metadata is not None:
            return np.dtype((new_base, shape), metadata=dict(metadata))
        return np.dtype((new_base, shape))
    if metadata is not None:
        vlen_base = metadata.get("vlen")
        if isinstance(vlen_base, np.dtype):
            new_base = _native(vlen_base)
            if new_base is None:
                return None
            return np.dtype("O", metadata={**metadata, "vlen": new_base})
    if dt.isnative:
        return None
    return dt.newbyteorder("=")


def _native_struct(dt: np.dtype[Any]) -> np.dtype[Any] | None:
    names = dt.names
    fields = dt.fields
    if names is None or fields is None:
        return None
    formats: list[np.dtype[Any]] = []
    changed = False
    for name in names:
        field_dtype: np.dtype[Any] = fields[name][0]
        new = _native(field_dtype)
        changed = changed or new is not None
        formats.append(field_dtype if new is None else new)
    if not changed:
        return None
    spec: dict[str, Any] = {
        "names": list(names),
        "formats": formats,
        "offsets": [int(fields[name][1]) for name in names],
        "itemsize": dt.itemsize,
    }
    entries = [cast(tuple[Any, ...], fields[name]) for name in names]
    titles = [entry[2] if len(entry) > 2 else None for entry in entries]
    if any(title is not None for title in titles):
        spec["titles"] = titles
    return _struct_dtype(spec, align=dt.isalignedstruct, metadata=dt.metadata)


def swapped_vlen_paths(
    info: DtypeInfo, dt: np.dtype[Any], prefix: tuple[str, ...] = ()
) -> list[tuple[str, ...]]:
    """Field paths (``()`` for the whole element) of the variable-length sequences of
    big-endian numbers in ``dt``, a dtype values of ``info``'s type are read with: the element
    arrays h5py hands back without byte-swapping (see the module notes). Compound members are
    matched by name, so ``dt`` may hold a subset of ``info``'s fields."""
    if dt.names is not None and dt.fields is not None:
        members = {m.name: m for m in info.fields}
        paths: list[tuple[str, ...]] = []
        for name in dt.names:
            member = members.get(name)
            if member is not None:
                paths += swapped_vlen_paths(member.type, dt.fields[name][0], (*prefix, name))
        return paths
    base = dt.subdtype[0] if dt.subdtype is not None else dt
    if (
        info.hdf5_class in ("vlen", "array")
        and info.has_vlen
        and info.byte_order == "big"
        and base.kind == "O"
    ):
        return [prefix]
    return []


def repair_vlen(arr: np.ndarray[Any, Any], paths: Sequence[tuple[str, ...]], native: bool) -> None:
    """Repair, in place, the big-endian vlen elements h5py left unswapped at ``paths`` (from
    :func:`swapped_vlen_paths`): swap their bytes (``native`` output) or relabel them
    big-endian (file-order output). Elements h5py labelled big-endian (sequences of compounds)
    hold the right values: ``native`` output converts them, file-order output keeps them
    (swapping them again gave -402456576 for 1000). Only for an h5py known to skip the swap: on
    a fixed one this would break correct values."""
    for path in paths:
        column = arr
        for name in path:
            column = column[name]
        flat = column.reshape(1) if column.ndim == 0 else column
        for index in np.ndindex(flat.shape):
            element: object = flat[index]
            if not isinstance(element, np.ndarray) or element.dtype.itemsize <= 1:
                continue
            if not element.dtype.isnative:
                if native:
                    flat[index] = element.astype(to_native(element.dtype))
            elif native:
                element.byteswap(inplace=True)
            else:
                flat[index] = element.view(element.dtype.newbyteorder(">"))
