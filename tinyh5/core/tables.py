"""pandas tables read from their source datasets (Milestone 5b, 3.6.2-3.6.3).

Thread: any thread that may make HDF5 calls (the I/O thread and the worker), through the
Slicer, which is the only caller: it resolves table targets (``"<group>\\x00<part>"``, 5b rule
64) with :func:`inspect_table`, :func:`table_node_info`, :func:`read_table`,
:func:`table_vlen_estimate` and :func:`table_fill_runs`, and caches the plans.

* :func:`inspect_table` reads the key group's attributes and, for the children a plan needs,
  their shapes, types (:func:`child_type` of their ``DtypeInfo``) and the attributes of
  ``adapters.CHILD_ATTRS``: fixed-size ones only, each at most ``CHILD_ATTR_MAX`` bytes and all
  together at most ``PLAN_ATTR_MAX_BYTES`` (variable-length attributes are never read: HDF5
  cannot size them before reading). Attributes are read by name from the group
  (``H5Aopen_by_name``), so no dataset is opened here with its own chunk cache; children are
  described through ``slicer.info`` (shared with every other view). Label datasets are read
  through ``slicer.read`` only (R4: this module reads no value itself), after the Python
  objects they become are reserved in ``read_scratch`` (held until the plan is made); a group
  of more than ``TABLE_MAX_CHILDREN`` links is refused before any child is described.
* :func:`read_table` reads the rows of a request with one ``slicer.read`` per source dataset
  (a block as rows × the needed columns ``[min j, max j + 1)``, a compound with ``fields=`` the
  needed members), copies each into the output's fields and releases it at once. The output is
  reserved in ``read_scratch`` (borrow) before the first source read; pickled columns are never
  read (a zero-byte field).
* Errors carry the key's group path, never a table target.
"""

from __future__ import annotations

import operator
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace
from typing import Any, Final, Protocol

import numpy as np
from h5py import h5a, h5g, h5t

from tinyh5.core.adapters import (
    CHILD_ATTR_MAX,
    PLAN_ATTR_MAX_BYTES,
    TABLE_MAX_CHILDREN,
    TABLE_MAX_COLUMNS,
    TABLE_MAX_SOURCES,
    ChildMeta,
    ChildType,
    TableColumn,
    TableKind,
    TablePart,
    TablePlan,
    TableRefused,
    child_attr_names,
    group_attr_names,
    label_paths,
    metadata_reason,
    plan_table,
    table_target,
)
from tinyh5.core.budget import READ_SCRATCH, MemoryBudget
from tinyh5.core.cost import ReadCost
from tinyh5.core.dtypes import DtypeInfo, describe_dtype, synthetic_compound
from tinyh5.core.errors import (
    BudgetExceededError,
    ChunkTooLargeError,
    FieldNotFoundError,
    FileChangedError,
    FileGoneError,
    ObjectNotFoundError,
    SelectionError,
    TableRefusedError,
    TinyH5Error,
    UnsupportedDtypeError,
    translate_hdf5_error,
)
from tinyh5.core.filehandle import FileHandle
from tinyh5.core.nodeinfo import (
    ENTRY_DATASET,
    Layout,
    NodeInfo,
    NodeKind,
    ScaleRef,
    SourceRef,
    child_entries,
    count_children,
    normalize_path,
)
from tinyh5.core.slicer import FillRuns, ReadRequest, ReadResult
from tinyh5.core.util import NDARRAY_OVERHEAD, iprod, measure_object_bytes

__all__ = [
    "REFUSED_TYPE",
    "SlicerLike",
    "child_type",
    "inspect_table",
    "read_table",
    "table_fill_runs",
    "table_node_info",
    "table_vlen_estimate",
]

#: The element type of a refused (pickled) column: a zero-byte field nothing is read into.
REFUSED_TYPE: Final = DtypeInfo(
    hdf5_class="opaque",
    size=0,
    short="Python objects",
    long="Python objects pickled by pandas (not loaded)",
    numpy=np.dtype("V0"),
    read_dtype=np.dtype("V0"),
)
#: Bytes assumed per Python object of an output field before it is read (as the Slicer's
#: ``DEFAULT_OBJECT_BYTES``).
_OBJECT_BYTES: Final = 128
_TABLE_FORMATS: Final[frozenset[str]] = frozenset({"pandas_frame_table", "pandas_series_table"})
#: File-level failures a child's description passes on (they are no property of the key).
_PASSED_ON: Final = (FileGoneError, FileChangedError, BudgetExceededError, ChunkTooLargeError)
#: Python bytes one label value holds while a plan is made, beyond its stored size counted
#: twice (CPython 3.12, measured with ``sys.getsizeof``): its slots in two lists and a tuple
#: (24), and a ``bytes`` (33 + size) and a ``str`` (at most 64 + size) of a text label; a number
#: takes at most 36 besides its slots. Reserved before any label is read (3.6.1).
_LABEL_TEXT_BYTES: Final = 128
_LABEL_NUMBER_BYTES: Final = 64


class SlicerLike(Protocol):
    """The Slicer methods this module calls (``tinyh5.core.slicer.Slicer`` implements them)."""

    @property
    def budget(self) -> MemoryBudget: ...

    def info(self, handle: FileHandle, path: str) -> NodeInfo: ...

    def read(self, handle: FileHandle, request: ReadRequest) -> ReadResult: ...

    def vlen_estimate(
        self, handle: FileHandle, path: str, fields: Iterable[str] | None = None
    ) -> float | None: ...


def child_type(info: DtypeInfo) -> ChildType:
    """The plain record of ``adapters.ChildType`` for a child's ``DtypeInfo``."""
    return ChildType(info.hdf5_class, info.numpy, info.has_vlen, info.is_string)


# ----------------------------------------------------------------------------- inspection
class _AttrBytes:
    """Bytes of the attributes one plan has read (``PLAN_ATTR_MAX_BYTES``)."""

    __slots__ = ("total",)

    def __init__(self) -> None:
        self.total = 0

    def add(self, nbytes: int) -> None:
        if nbytes > CHILD_ATTR_MAX:
            raise TableRefused(metadata_reason("attributes too large"))
        self.total += nbytes
        if self.total > PLAN_ATTR_MAX_BYTES:
            raise TableRefused(metadata_reason("attributes too large"))


def _attr_value(aid: Any, spent: _AttrBytes) -> object:
    """A scalar attribute as text (fixed-length strings, decoded with ``surrogateescape``) or
    a number; ``None`` for anything else (variable-length, arrays, other classes)."""
    shape = aid.shape  # None: a null dataspace
    if shape is None or iprod(shape) != 1:
        return None
    tid = aid.get_type()
    try:
        cls = int(tid.get_class())
        size = int(tid.get_size())
        if cls == h5t.STRING:
            if tid.is_variable_str():
                return None
            spent.add(size)
            text: np.ndarray[Any, Any] = np.zeros(shape, dtype=f"S{max(1, size)}")
            aid.read(text, mtype=tid)
            return bytes(text.reshape(-1)[0]).decode("utf-8", "surrogateescape")
        if cls == h5t.BITFIELD and size in (1, 2, 4, 8):  # PyTables' booleans (transposed)
            spent.add(size)
            order = "<" if int(tid.get_order()) == h5t.ORDER_LE else ">"
            bits: np.ndarray[Any, Any] = np.zeros(shape, dtype=f"{order}u{size}")
            aid.read(bits, mtype=tid)
            return int(bits.reshape(-1)[0])
        if cls in (h5t.INTEGER, h5t.FLOAT):
            spent.add(size)
            number: np.ndarray[Any, Any] = np.zeros(
                shape, dtype=np.int64 if cls == h5t.INTEGER else np.float64
            )
            aid.read(number)
            value = number.reshape(-1)[0]
            return int(value) if cls == h5t.INTEGER else float(value)
        return None
    finally:
        tid.close()


def _read_attrs(
    gid: Any, obj_name: bytes, names: Sequence[str], spent: _AttrBytes
) -> dict[str, object]:
    """The attributes ``names`` of the object ``obj_name`` relative to the group ``gid``
    (``b"."``: the group itself) that exist and are scalars of the kinds above."""
    found: dict[str, object] = {}
    for name in names:
        raw = name.encode("utf-8", "surrogateescape")
        if not h5a.exists(gid, raw, obj_name=obj_name):
            continue
        aid = h5a.open(gid, raw, obj_name=obj_name)
        try:
            value = _attr_value(aid, spent)
        finally:
            aid.close()
        if value is not None:
            found[name] = value
    return found


def _wanted(name: str, kind: TableKind) -> bool:
    """Children a plan of ``kind`` describes (others are listed, never opened)."""
    if kind in _TABLE_FORMATS:
        return name == "table"
    if kind == "pandas_series":
        return name in ("index", "values") or name.startswith(("index_level", "index_label"))
    return name.startswith(("axis", "block"))


def _describe(
    handle: FileHandle,
    slicer: SlicerLike,
    gid: Any,
    *,
    group: str,
    name: str,
    spent: _AttrBytes,
) -> ChildMeta:
    """``ChildMeta`` of the dataset ``group/name`` (``name`` may be a relative path)."""
    path = f"{group.rstrip('/')}/{name}"
    try:
        info = slicer.info(handle, path)
    except _PASSED_ON:
        raise
    except ObjectNotFoundError:
        return ChildMeta(name, False, None, None, {})
    except TinyH5Error as exc:
        raise TableRefused(metadata_reason(f"{name}: {exc.user_message}")) from None
    if not info.is_dataset or info.dtype_info is None:
        return ChildMeta(name, False, None, None, {})
    dti = info.dtype_info
    members: tuple[str, ...] = ()
    if dti.hdf5_class == "compound" and dti.numpy is not None and dti.numpy.names is not None:
        members = tuple(dti.numpy.names)
        if len(members) > TABLE_MAX_COLUMNS:  # before 3 attribute lookups per member
            raise TableRefused(
                f"the frame has {len(members):,} columns; at most {TABLE_MAX_COLUMNS:,} are "
                "shown as a table."
            )
    raw_name = name.encode("utf-8", "surrogateescape")
    attrs = _read_attrs(gid, raw_name, child_attr_names(members), spent)
    return ChildMeta(name, True, info.shape, child_type(dti), attrs)


def _plain(values: np.ndarray[Any, Any]) -> tuple[object, ...]:
    """Label values as Python objects: bytes decoded (UTF-8, ``surrogateescape``)."""
    items: list[object] = values.reshape(-1).tolist()
    return tuple(v.decode("utf-8", "surrogateescape") if isinstance(v, bytes) else v for v in items)


def _labels_python_bytes(
    group: str, children: Mapping[str, ChildMeta], paths: Sequence[tuple[str, tuple[str, ...]]]
) -> int:
    """The Python objects the label values of ``paths`` become (:func:`_plain`), at most. A
    plan turns them into tuples of ``str`` and numbers, many times their stored size (130 bytes
    for a one-byte label, 64 for a one-byte code), so they are reserved before they are read
    rather than left unaccounted on the I/O thread."""
    base = group.rstrip("/") + "/"
    total = 0
    for path, member in paths:
        meta = children.get(path.removeprefix(base))
        numpy = meta.dtype.numpy if meta is not None and meta.dtype is not None else None
        if meta is None or meta.shape is None or numpy is None:
            continue  # label_paths refuses such a label dataset before it is named
        for name in member:
            fields = numpy.fields
            if fields is None or name not in fields:
                break
            numpy = fields[name][0]
        per = _LABEL_TEXT_BYTES + 2 * numpy.itemsize if numpy.kind in "SU" else _LABEL_NUMBER_BYTES
        total += iprod(meta.shape) * per
    return total


def _read_labels(
    handle: FileHandle, slicer: SlicerLike, paths: Sequence[tuple[str, tuple[str, ...]]]
) -> dict[str, tuple[object, ...]]:
    labels: dict[str, tuple[object, ...]] = {}
    for path, member in paths:
        request = ReadRequest(path, fields=member[:1] if member else None)
        with slicer.read(handle, request) as result:
            values = result.array
            for name in member:
                values = values[name]
            labels[path] = _plain(values)
    return labels


def _open_group(handle: FileHandle, group: str) -> Any:
    fid = handle.h5().id
    try:
        return h5g.open(fid, group.encode("utf-8", "surrogateescape"))
    except Exception as exc:
        raise _translated(handle, exc, group) from exc


def _translated(handle: FileHandle, exc: BaseException, group: str) -> TinyH5Error:
    modified = None if handle.is_swmr else handle.modified
    return translate_hdf5_error(
        exc, path=group, file_path=handle.path, alive=handle.alive, modified=modified
    )


def _inspect(handle: FileHandle, slicer: SlicerLike, group: str, kind: TableKind) -> TablePlan:
    links = count_children(handle, group)
    if links > TABLE_MAX_CHILDREN:
        raise TableRefused(
            f"the group has {links:,} links; a pandas key has at most {TABLE_MAX_CHILDREN:,}."
        )
    entries = child_entries(handle, group, 0, links) if links else None
    spent = _AttrBytes()
    gid = _open_group(handle, group)
    try:
        try:
            attrs = _read_attrs(gid, b".", ("nblocks",), spent)
            nblocks = attrs.get("nblocks")
            fits = isinstance(nblocks, int) and 0 <= nblocks <= TABLE_MAX_SOURCES
            blocks = nblocks if fits and isinstance(nblocks, int) else 0
            attrs.update(_read_attrs(gid, b".", group_attr_names(blocks), spent))
            children: dict[str, ChildMeta] = {}
            if entries is not None:
                for name, code in zip(entries.names, entries.kinds, strict=True):
                    if code == ENTRY_DATASET and _wanted(name, kind):
                        children[name] = _describe(
                            handle, slicer, gid, group=group, name=name, spent=spent
                        )
                    else:
                        children[name] = ChildMeta(name, code == ENTRY_DATASET, None, None, {})
            table = children.get("table")
            if kind in _TABLE_FORMATS and table is not None and table.dtype is not None:
                names = table.dtype.numpy.names if table.dtype.numpy is not None else None
                for field in names or ():
                    if table.attrs.get(f"{field}_meta") == "category" and "meta" in children:
                        key = f"meta/{field}/meta/table"
                        children[key] = _describe(
                            handle, slicer, gid, group=group, name=key, spent=spent
                        )
        except (TinyH5Error, TableRefused):
            raise
        except Exception as exc:
            raise _translated(handle, exc, group) from exc
    finally:
        gid.close()
    paths = label_paths(group, kind, attrs, children)
    # BudgetExceededError when they do not fit now: never a refusal, so planned again later
    held = slicer.budget.reserve(
        READ_SCRATCH, _labels_python_bytes(group, children, paths), borrow=True
    )
    try:
        labels = _read_labels(handle, slicer, paths)
        return plan_table(group, kind, attrs, children, labels)
    finally:
        held.release()


def inspect_table(handle: FileHandle, slicer: SlicerLike, group: str, kind: TableKind) -> TablePlan:
    """The plan of the pandas key at ``group`` (3.6.2). Raises :class:`TableRefusedError`
    (the 5.4 reason, the group's path) when it is shown as raw HDF5, and a
    :class:`TinyH5Error` for file problems (:class:`BudgetExceededError` when its labels do not
    fit in memory now: never a refusal, so it is planned again)."""
    norm = normalize_path(group)
    try:
        return _inspect(handle, slicer, norm, kind)
    except TableRefused as exc:
        raise TableRefusedError(exc.reason, path=norm) from None


# ------------------------------------------------------------------------- node infos
def _base_type(info: DtypeInfo, cache: dict[np.dtype[Any], DtypeInfo]) -> DtypeInfo:
    """The element type of an array member (``values_block_K``)."""
    dt = info.numpy if info.numpy is not None else info.read_dtype
    if dt is None or dt.subdtype is None:
        raise UnsupportedDtypeError(info.short, "the member is not an array of elements")
    base = dt.subdtype[0]
    found = cache.get(base)
    if found is None:
        found = cache[base] = describe_dtype(base)
    return found


def _element_type(
    column: TableColumn, infos: Mapping[str, NodeInfo], cache: dict[np.dtype[Any], DtypeInfo]
) -> DtypeInfo:
    """The type of one value of ``column``."""
    if column.refused is not None:
        return REFUSED_TYPE
    info = infos[column.source]
    dti = info.dtype_info
    if dti is None:
        raise UnsupportedDtypeError("unknown type", f"the datatype of {column.source} is unknown")
    for name in column.member:
        member = next((f for f in dti.fields if f.name == name), None)
        if member is None:
            raise FieldNotFoundError(name, [f.name for f in dti.fields])
        dti = member.type
    if column.sub is not None and column.member:
        return _base_type(dti, cache)
    return dti


def _source_ref(column: TableColumn) -> SourceRef:
    if column.member:
        return SourceRef(column.source, column.member, 0, (0,), column.sub)
    if column.sub is None or column.refused is not None:
        return SourceRef(column.source, (), 0, (0,), None)
    index = (column.sub, 0) if column.axis == 1 else (0, column.sub)
    return SourceRef(column.source, (), column.axis, index, None)


def _storage(
    columns: Sequence[TableColumn], infos: Mapping[str, NodeInfo]
) -> tuple[Layout, tuple[int, ...] | None, int, bool]:
    """``(layout, chunks, storage bytes, storage pending)`` of a view over ``columns``."""
    readable = [c for c in columns if c.refused is None]
    rows_chunks: list[int] = []
    chunked = bool(readable)
    for column in readable:
        info = infos[column.source]
        chunks = info.chunks
        if info.layout is not Layout.CHUNKED or chunks is None or column.axis >= len(chunks):
            chunked = False
            break
        rows_chunks.append(chunks[column.axis])
    sources = {c.source for c in columns}
    storage = sum(infos[s].storage_bytes for s in sources if s in infos)
    pending = any(infos[s].storage_pending for s in sources if s in infos)
    if chunked and rows_chunks:
        return Layout.CHUNKED, (max(1, min(rows_chunks)),), storage, pending
    return Layout.CONTIGUOUS, None, storage, pending


def _index_path(plan: TablePlan) -> str | None:
    if plan.index is None:
        return None
    if plan.kind in _TABLE_FORMATS:
        return table_target(plan.group, "index")
    return plan.index.source


def table_node_info(plan: TablePlan, part: TablePart, infos: Mapping[str, NodeInfo]) -> NodeInfo:
    """The synthetic dataset ``NodeInfo`` of a table target (3.6.3). ``infos`` holds the
    sources' NodeInfos by path (every source of ``plan``, the index's included). ``"table"``:
    a 1-D compound of the plan's columns (named as they are, in order), its row labels as a
    dimension scale; ``"index"`` (table format only): the index member as a 1-D dataset."""
    name = plan.group.rstrip("/").rpartition("/")[2] or "/"
    n = plan.rows
    cache: dict[np.dtype[Any], DtypeInfo] = {}
    if part == "index":
        index = plan.index
        if index is None or plan.kind not in _TABLE_FORMATS:
            raise SelectionError(f"The table '{plan.group}' has no separate index part.")
        layout, chunks, storage, pending = _storage([index], infos)
        return NodeInfo(
            table_target(plan.group, "index"),
            plan.index_name,
            NodeKind.DATASET,
            shape=(n,),
            maxshape=(n,),
            dtype_info=_element_type(index, infos, cache),
            layout=layout,
            chunks=chunks,
            storage_bytes=storage,
            storage_pending=pending,
            chunk_grid=-(-n // chunks[0]) if chunks else None,
            sources=(_source_ref(index),),
            table_kind=plan.kind,
            table_notes=plan.notes,
        )
    members = [_element_type(c, infos, cache) for c in plan.columns]
    dtype_info = synthetic_compound([c.name for c in plan.columns], members)
    columns = list(plan.columns) + ([plan.index] if plan.index is not None else [])
    layout, chunks, storage, pending = _storage(list(plan.columns) or columns, infos)
    index_path = _index_path(plan)
    scales: tuple[tuple[ScaleRef, ...], ...] = ()
    if index_path is not None:
        scales = ((ScaleRef(plan.index_name, index_path),),)
    return NodeInfo(
        table_target(plan.group, "table"),
        name,
        NodeKind.DATASET,
        shape=(n,),
        maxshape=(n,),
        dtype_info=dtype_info,
        layout=layout,
        chunks=chunks,
        storage_bytes=storage,
        storage_pending=pending,
        chunk_grid=-(-n // chunks[0]) if chunks else None,
        dim_scales=scales,
        sources=tuple(_source_ref(c) for c in plan.columns),
        index_source=_source_ref(plan.index) if plan.index is not None else None,
        table_kind=plan.kind,
        table_notes=plan.notes,
    )


# ------------------------------------------------------------------------------- reads
type _Rows = tuple[int, int, int] | int


def _rows(selection: object, n: int, group: str) -> _Rows:
    """``(start, stop, step)`` or one row of a target's selection: a slice, an int, a 1-tuple
    of either, or ``None`` (all rows); anything else raises :class:`SelectionError` (a
    ``ValueError``)."""
    sel = selection
    if isinstance(sel, tuple):
        if len(sel) != 1:
            raise SelectionError(
                f"The table '{group}' has one dimension; {len(sel)} were selected."
            )
        sel = sel[0]
        if sel is None:
            raise SelectionError(f"Rows of the table '{group}' are selected by a slice or an int.")
    if sel is None:
        return 0, n, 1
    if isinstance(sel, slice):
        try:
            step = 1 if sel.step is None else operator.index(sel.step)
            start, stop, step = slice(sel.start, sel.stop, step).indices(n)
        except TypeError:
            raise SelectionError(f"Rows of '{group}' need integer slice bounds.") from None
        except ValueError:
            raise SelectionError(f"Rows of '{group}' need a positive step.") from None
        if step <= 0:
            raise SelectionError(f"Rows of '{group}' need a positive step.")
        return start, max(start, stop), step
    if isinstance(sel, (bool, np.bool_)):
        raise SelectionError(f"Rows of the table '{group}' are selected by a slice or an int.")
    try:
        row = operator.index(sel)  # type: ignore[arg-type]
    except TypeError:
        raise SelectionError(
            f"Rows of the table '{group}' are selected by a slice or an int."
        ) from None
    absolute = row + n if row < 0 else row
    if not 0 <= absolute < n:
        raise SelectionError(f"Row {row:,} is outside the {n:,} rows of '{group}'.")
    return absolute


def _selected(plan: TablePlan, fields: tuple[str, ...] | None) -> list[TableColumn]:
    if fields is None:
        return list(plan.columns)
    by_name = {c.name: c for c in plan.columns}
    chosen: list[TableColumn] = []
    for name in fields:
        column = by_name.get(name)
        if column is None:
            raise FieldNotFoundError(name, list(by_name))
        chosen.append(column)
    return chosen


def _combined(costs: Sequence[ReadCost], output_bytes: int) -> ReadCost:
    return ReadCost(
        output_bytes=output_bytes,
        block_bytes=max((c.block_bytes for c in costs), default=0),
        decompress_bytes=max((c.decompress_bytes for c in costs), default=0),
        conversion_bytes=max((c.conversion_bytes for c in costs), default=0),
        rdcc_bytes=max((c.rdcc_bytes for c in costs), default=0),
        chunk_bytes=max((c.chunk_bytes for c in costs), default=0),
        n_blocks=sum(c.n_blocks for c in costs),
        n_chunks=sum(c.n_chunks for c in costs),
        read_bytes=sum(c.read_bytes for c in costs),
        approximate=any(c.approximate for c in costs),
        source_bytes=max((c.source_bytes for c in costs), default=0),
    )


def _value(array: np.ndarray[Any, Any], column: TableColumn, lo: int) -> Any:
    """``column``'s values in a source result (see :func:`_source_request`)."""
    if column.member:
        values = array
        for name in column.member:
            values = values[name]
        if column.sub is not None:
            values = values[..., column.sub]
        return values
    if column.sub is None:
        return array
    j = column.sub - lo
    return array[j] if column.axis == 1 else array[..., j]


def _source_request(
    request: ReadRequest, source: str, columns: Sequence[TableColumn], rows: _Rows
) -> tuple[ReadRequest, int]:
    """The read of ``columns`` (all stored in ``source``) and the first block column read."""
    row_sel: slice | int = rows if isinstance(rows, int) else slice(*rows)
    first = columns[0]
    if first.member:
        tops = tuple(dict.fromkeys(c.member[0] for c in columns))
        return replace(request, path=source, selection=(row_sel,), fields=tops, block_axis=0), 0
    if first.sub is None:
        return replace(request, path=source, selection=(row_sel,), fields=None, block_axis=0), 0
    subs = [c.sub for c in columns if c.sub is not None]
    lo, hi = min(subs), max(subs) + 1
    sel = (slice(lo, hi), row_sel) if first.axis == 1 else (row_sel, slice(lo, hi))
    return replace(request, path=source, selection=sel, fields=None, block_axis=0), lo


def read_table(
    slicer: SlicerLike,
    handle: FileHandle,
    plan: TablePlan,
    part: TablePart,
    request: ReadRequest,
) -> ReadResult:
    """The rows of ``request.selection`` (a slice, an int, a 1-tuple of either, or ``None``)
    and the columns of ``request.fields`` (all when ``None``) of a table target, as a
    structured array of the synthetic compound's members in the requested order (``"index"``:
    the index's values as a plain 1-D array). One ``slicer.read`` per source dataset, each
    released as soon as it is copied; ``use_cache``, ``allow_temporary_budget``,
    ``max_total_work``, ``native``, ``target_block_bytes`` and ``allow_unavailable_filters``
    pass through. Pickled columns are never read (a zero-byte field), nor members of a type
    that cannot be read (left out of the output, as from any compound). A source's
    :class:`BudgetExceededError` is raised as it is."""
    rows = _rows(request.selection, plan.rows, plan.group)
    if part == "index":
        if plan.index is None or plan.kind not in _TABLE_FORMATS:
            raise SelectionError(f"The table '{plan.group}' has no separate index part.")
        if request.fields is not None:
            raise SelectionError(f"The index of '{plan.group}' has no fields.")
        columns = [plan.index]
    else:
        columns = _selected(plan, request.fields)
    infos = {c.source: slicer.info(handle, c.source) for c in columns if c.refused is None}
    cache: dict[np.dtype[Any], DtypeInfo] = {}
    elements = [_element_type(c, infos, cache) for c in columns]
    count = 1 if isinstance(rows, int) else len(range(*rows))
    shape: tuple[int, ...] = () if isinstance(rows, int) else (count,)
    if part == "index":
        out_dtype = elements[0].read_dtype
    else:
        out_dtype = synthetic_compound([c.name for c in columns], elements).read_dtype
    if out_dtype is None:
        what = elements[0].short if elements else "compound"
        raise UnsupportedDtypeError(what, "its values cannot be read")
    objects = sum(1 for e in elements if e.read_dtype is not None and e.read_dtype.hasobject)
    nbytes = out_dtype.itemsize * count + NDARRAY_OVERHEAD + objects * count * _OBJECT_BYTES
    force = request.allow_temporary_budget > 0
    lease = slicer.budget.reserve(READ_SCRATCH, nbytes, borrow=True, force=force)
    costs: list[ReadCost] = []
    used = hits = fills = 0
    warnings: list[str] = []
    try:
        out: np.ndarray[Any, Any] = np.zeros(shape, dtype=out_dtype)
        if count:
            by_source: dict[str, list[TableColumn]] = {}
            for column, element in zip(columns, elements, strict=True):
                # pickled columns and members of a type NumPy cannot hold (left out of the
                # synthetic compound's read dtype, as the Slicer leaves them out of a compound)
                if column.refused is None and element.read_dtype is not None:
                    by_source.setdefault(column.source, []).append(column)
            for source, here in by_source.items():
                source_request, lo = _source_request(request, source, here, rows)
                with slicer.read(handle, source_request) as result:
                    for column in here:
                        values = _value(result.array, column, lo)
                        if part == "index":
                            out[()] = values
                        else:
                            out[column.name] = values
                    costs.append(result.cost)
                    used += result.plan_blocks
                    hits += result.cache_hits
                    fills += result.fill_blocks
                    warnings.extend(w for w in result.warnings if w not in warnings)
        measured = measure_object_bytes(out) if out.dtype.hasobject else int(out.nbytes)
        lease.resize(measured, force=True)
    except BaseException:
        lease.release()
        raise
    return ReadResult(
        out, lease, _combined(costs, int(out.nbytes)), used, hits, fills, tuple(warnings)
    )


def table_vlen_estimate(
    slicer: SlicerLike, handle: FileHandle, plan: TablePlan, fields: Iterable[str] | None
) -> float | None:
    """The largest variable-length estimate (Python-object bytes per element) of the sources
    of the requested columns (all when ``fields`` is ``None``; unknown names are ignored), or
    ``None`` while none is measured (the Slicer's meaning)."""
    wanted = None if fields is None else set(fields)
    by_source: dict[str, list[str]] = {}
    for column in plan.columns:
        if column.refused is not None or (wanted is not None and column.name not in wanted):
            continue
        members = by_source.setdefault(column.source, [])
        if column.member and column.member[0] not in members:
            members.append(column.member[0])
    best: float | None = None
    for source, members in by_source.items():
        estimate = slicer.vlen_estimate(handle, source, tuple(members) if members else None)
        if estimate is not None and (best is None or estimate > best):
            best = estimate
    return best


def table_fill_runs(plan: TablePlan, part: TablePart) -> FillRuns:
    """Every row of a table target is written (no fill path: an export reads every band). The
    row size counts 8 bytes per column; the Slicer replaces it with the target's itemsize."""
    width = 1 if part == "index" else max(1, len(plan.columns))
    runs: np.ndarray[Any, np.dtype[np.int64]] = (
        np.array([[0, plan.rows]], dtype=np.int64) if plan.rows else np.zeros((0, 2), np.int64)
    )
    return FillRuns(plan.rows, runs, None, "contiguous", 0, 0, 8 * width, False)
