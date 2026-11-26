"""The data export, worker side (Qt-free; Milestone 5a contract 4.2.6, 3.6 #2-#5).

``WOp.EXPORT`` is a step job (rule 55): the worker calls :func:`plan_export` once (a step),
then :func:`export_step` until it returns ``False`` (reporting :func:`export_progress` between
steps), then :func:`finish_export`; its ``finally`` calls :func:`abort_export`, which deletes the
part file unless the export finished. :func:`job_export_cleanup` runs on the I/O thread and
deletes the part file of an export whose worker died (3.6 #5). This is the only module that
imports or references ``numpy.lib.format`` (R16); nothing here calls ``np.save``,
``np.savetxt``, ``np.load`` or ``ndarray.tofile`` (rule 54).

**The plan** (3.6 #2): a target that exists is compared with ``os.path.samefile`` against the
dataset's file and every open file (refused: "'{file}' is an open HDF5 file; choose another
name."); NPY refusals (:func:`npy_refusal`, a non-rectangular selection); the NPY dtype and shape
(:func:`npy_dtype`) and its exact size against the free disk (rule 53); the band plan and its
decode estimate (refused above :data:`EXPORT_MAX_DECODE_FACTOR` × the exported values' bytes
and 1 GiB); then the part file is opened and the NPY header (:func:`npy_header`) or the CSV
header line written (a header wider than :data:`EXPORT_STEP_CELLS` columns is written in steps).

**Steps on the chunk grid** (3.6 #3). The exported grid rows (merged row spans) are cut into
*bands* along the grid's row dimension: whole chunk rows, as many as keep the band's values
(``row_bytes`` per row; object columns count the Slicer's variable-length estimate per cell)
and its smallest read group's decode within ``cap = max(EXPORT_BAND_BYTES, chunk_bytes)``; a
band whose one chunk row of values is wider than ``cap`` is cut to ``cap // row_bytes`` rows
inside that chunk row, and re-decodes the chunk row's chunks once per band (counted in the
estimate). Unchunked data: windows of ``cap // row_bytes`` rows. Rows of a 1-D or compound
dataset outside every written run of its :class:`~tinyh5.core.slicer.FillRuns` form *fill
bands*: written from the fill value's canonical text (CSV) or bytes (NPY), never read [EX2].
Within a band a matrix's columns form *groups* in the order of ``col_runs``: whole chunk
columns of written tiles (read groups: at most ``cap`` decoded and :data:`EXPORT_STEP_CELLS`
columns), and runs of unwritten tiles (fill groups, from the plan's :class:`TileMap`, rule 51:
never read). With a :class:`TileMap` a matrix band stays within one chunk row, so a read never
covers an unwritten tile; without one (``tiles=None``) every tile counts as written.

One :func:`export_step` does one of: a **read step** (one group of one band through
``grid_jobs.copy_column_values(..., use_cache=False)``, ``check()`` first), a **format step**
(CSV: at most :data:`EXPORT_STEP_CELLS` cells, Copy's canonical texts by
``cells.copy_texts(..., pace=False)`` joined by :func:`csv_line_texts`; NPY: one write of at most
8 MiB of the band's C-order bytes), the **flush** and the **sync step** (``os.fsync``, 11.1 #10).

**Memory** (3.8). A band's values are the read results (``read_scratch``, the Slicer's leases);
NPY bands of several groups are assembled in one array reserved in ``read_scratch`` (borrowed).
Each CSV format step reserves ``cells × per_cell`` in ``read_scratch`` (borrowed; beyond the free
budget only within an approved temporary raise): ``per_cell`` starts at
:data:`EXPORT_TEXT_CELL_BYTES` plus twice the variable-length estimate per object cell, and
after each step becomes the measured ``sys.getsizeof`` of its texts, its joined block and its
encoded bytes per cell; the lease grows by any excess. A refused reservation or a refused grow
halves the step's cells (a row wider than the step is written in pieces), a
:class:`BudgetExceededError` of a read halves the band's rows; only a refused single cell or
single row fails the export (``required_raise`` set for the raise offer). The first band of data
with object columns reads at most :data:`EXPORT_VLEN_FIRST_ROWS` rows.

**Disk** (rule 53). NPY: the exact size plus :data:`EXPORT_FREE_MARGIN` is checked in the plan;
CSV: the margin in the plan, the size estimated after the first band (bytes per row × rows);
both again every :data:`EXPORT_SPACE_CHECK_BYTES` written. Write errors (``ENOSPC``, permission)
become "Could not write '{file}': {strerror}." with the hint "Choose another folder.".

**The CSV dialect** (7 #14): comma, LF line ends, UTF-8 without BOM; a field of a column whose
kind is in :data:`NEVER_QUOTED` is written as is, every other field (and the header line and
row labels) gets RFC 4180 quotes when it holds a comma, a double quote, CR or LF. A selection's
unselected cells inside the merged spans are empty fields (Copy's rule).

**Tables** (Milestone 5b, 3.6.4): ``ExportSpec.path`` may be a pandas table target; the
worker's Slicer reads it (one read per source dataset). A ``"refused"`` (pickled) column is an
empty CSV field in every row and refuses an NPY export (:func:`npy_refusal`); ``all_dims``
does not apply to a target (its one dimension is the grid's), and messages name the key's group
(``describe.display_path``).

Threads: the worker (every function but :func:`job_export_cleanup`, the I/O thread); one thread
per :class:`ExportState`.
"""

from __future__ import annotations

import io
import itertools
import logging
import math
import os
import re
import shutil
import struct
import sys
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, BinaryIO, Final, Literal, Protocol

import numpy as np
from numpy.lib import format as npformat
from numpy.typing import NDArray

from tinyh5.core.adapters import is_table_target
from tinyh5.core.budget import READ_SCRATCH, BudgetLease, MemoryBudget
from tinyh5.core.dtypes import DtypeInfo
from tinyh5.core.errors import (
    BudgetExceededError,
    FileChangedError,
    NotADatasetError,
    SelectionError,
    TinyH5Error,
    describe_exception,
)
from tinyh5.core.filehandle import FileHandle
from tinyh5.core.nodeinfo import Layout, NodeInfo
from tinyh5.core.refs import resolve_refs
from tinyh5.core.slicer import DEFAULT_OBJECT_BYTES, FillRuns, ReadRequest, Slicer
from tinyh5.core.util import GiB, MiB, fmt_bytes
from tinyh5.services import cells
from tinyh5.services.colspec import ColumnSpec, column_specs
from tinyh5.services.describe import display_path, display_text
from tinyh5.services.export_types import (
    EXPORT_BAND_BYTES,
    EXPORT_FREE_MARGIN,
    EXPORT_MAX_DECODE_FACTOR,
    EXPORT_PART_SUFFIX,
    EXPORT_PROGRESS_MS,
    EXPORT_SPACE_CHECK_BYTES,
    EXPORT_STEP_CELLS,
    EXPORT_TEXT_CELL_BYTES,
    EXPORT_VLEN_FIRST_ROWS,
    DataExportDone,
    DataExportProgress,
    ExportSpec,
)
from tinyh5.services.grid_jobs import column_header_texts, copy_column_values, row_label_texts
from tinyh5.services.io_context import IoContext
from tinyh5.services.requests import CancelToken

__all__ = [
    "EXPORT_HEADER_STEP_COLUMNS",
    "EXPORT_WRITE_BYTES",
    "NEVER_QUOTED",
    "ExportState",
    "TileMap",
    "abort_export",
    "csv_line_texts",
    "export_progress",
    "export_step",
    "finish_export",
    "job_export_cleanup",
    "npy_bands",
    "npy_dtype",
    "npy_header",
    "npy_refusal",
    "plan_export",
]

log = logging.getLogger(__name__)

#: ``ColumnSpec.kind`` values whose canonical texts never hold a comma, a double quote, CR or
#: LF: their fields are written without the quoting check (4.2.6).
NEVER_QUOTED: Final = frozenset(
    {
        "int",
        "float",
        "bool",
        "complex",
        "bitfield",
        "datetime64",
        "timedelta64",
        "pandas_datetime",
        "pandas_timedelta",
        "cf_time",
        "time64",
        "unix_time",
    }
)
#: One NPY write (and one fill piece) holds at most this many bytes (3.6 #3).
EXPORT_WRITE_BYTES: Final = 8 * MiB
#: Columns of a matrix's header line per step: its scale texts are formatted one value at a
#: time for time scales (Copy with Headers' texts), 26 µs per CF time, so 1,024 take ~27 ms.
EXPORT_HEADER_STEP_COLUMNS: Final = 1_024

#: What NPY cannot hold, by column kind (the {kind} of 5.3's refusal).
_NPY_KIND_WORDS: Final[Mapping[str, str]] = {
    "text": "variable-length strings",
    "vlunicode": "variable-length strings",
    "vlen": "variable-length sequences",
    "array": "variable-length sequences",
    "object_ref": "object references",
    "region_ref": "region references",
    "pickled": "pandas Python objects (pickles)",
    "refused": "pandas Python objects (pickles)",
}
_NPY_OBJECTS: Final = "Python objects"
_NPY_UNREADABLE: Final = "values of a type TinyH5 cannot read"
_NPY_RECTANGLE: Final = "NPY needs a rectangular selection; the selected cells do not form one."
_WRITE_HINT: Final = "Choose another folder."
_DISK_HINT: Final = "Choose another folder or export fewer rows."
_DECODE_HINT: Final = "Export fewer columns or a smaller range of rows."
_QUOTE_RE: Final = re.compile(r'[",\r\n]')
#: ``sys.getsizeof("")``: a compact ASCII string costs this plus its length.
_EMPTY_STR_BYTES: Final = sys.getsizeof("")
#: A virtual dataset's read notes that say its missing sources read as fill values (M3).
_VDS_NOTE: Final = "of this virtual dataset"
_FILL_NOTE: Final = "fill value."

type _Arr = NDArray[Any]
type _Kind = Literal["scalar", "vector", "record", "matrix"]
type _Phase = Literal["header", "data", "flush", "sync", "done"]
type _Slab = tuple[slice | int, ...]


# ---------------------------------------------------------------------------------- protocols
class TileMap(Protocol):
    """What the plan needs of ``core.slicer.PlaneTiles`` (the worker passes
    ``slicer.plane_tiles(...)`` of the grid's plane, dims ``(row_dim, col_dim)``): chunk extents
    along the grid's rows and columns (0 unchunked), decoded bytes of one chunk, the fill value
    (a NumPy scalar of the read dtype, or ``None``) and the written tiles ``(tile_row,
    tile_col)`` overlapping a box of grid rows and columns."""

    @property
    def tile_rows(self) -> int: ...

    @property
    def tile_cols(self) -> int: ...

    @property
    def chunk_bytes(self) -> int: ...

    @property
    def fill(self) -> object: ...

    def tiles_in(self, r0: int, r1: int, c0: int, c1: int) -> NDArray[np.int64]: ...


@dataclass(frozen=True, slots=True)
class _GroupRequest:
    """A ``grid_jobs.CopyLike`` for one column group (at most one group's columns are
    materialised here)."""

    path: str
    columns: tuple[ColumnSpec, ...]
    column_index: tuple[int, ...]


# ---------------------------------------------------------------------------------- errors
def _name(path: str) -> str:
    return os.path.basename(path.rstrip("/\\")) or path


def _write_error(spec: ExportSpec, exc: OSError) -> TinyH5Error:
    """5.3's OS error: "Could not write '{file}': {strerror}."."""
    reason = exc.strerror or str(exc) or type(exc).__name__
    return TinyH5Error(
        f"Could not write '{_name(spec.out_path)}': {reason}.",
        hint=_WRITE_HINT,
        detail=describe_exception(exc),
    )


def _disk_error(need: int, free: int) -> TinyH5Error:
    """5.3's disk refusal: "The export needs about {need} and the disk has {free} free."."""
    return TinyH5Error(
        f"The export needs about {fmt_bytes(need)} and the disk has {fmt_bytes(free)} free.",
        hint=_DISK_HINT,
        detail=f"needed {need} bytes (with a {EXPORT_FREE_MARGIN}-byte margin), free {free}",
    )


def _decode_error(decode: int, values: int) -> TinyH5Error:
    """5.3's decode limit."""
    return TinyH5Error(
        f"Exporting these rows would decode about {fmt_bytes(decode)} because the dataset's "
        "chunks are wider than one step can hold.",
        hint=_DECODE_HINT,
        detail=f"decode estimate {decode} bytes for {values} bytes of values",
    )


def _same_file_error(spec: ExportSpec) -> TinyH5Error:
    return TinyH5Error(f"'{_name(spec.out_path)}' is an open HDF5 file; choose another name.")


class _Broken(TinyH5Error):
    """An export state used out of order (a bug): reported as an internal error."""


def _budget_error(needed: int, available: int, what: str) -> BudgetExceededError:
    exc = BudgetExceededError(needed, available, account=READ_SCRATCH)
    exc.required_raise = max(1, needed - available)
    exc.detail = what
    return exc


# ---------------------------------------------------------------------------------- dtypes
def _is_record(dt: DtypeInfo | None) -> bool:
    """A compound shown as columns (complex numbers stored as compounds are one column)."""
    return dt is not None and dt.hdf5_class == "compound" and not dt.is_complex


def _native(dt: np.dtype[Any]) -> np.dtype[Any]:
    """``dt`` with every multi-byte leaf in native byte order (layout kept)."""
    if dt.names is not None and dt.fields is not None:
        formats = [_native(dt.fields[name][0]) for name in dt.names]
        spec: dict[str, Any] = {
            "names": list(dt.names),
            "formats": formats,
            "offsets": [int(dt.fields[name][1]) for name in dt.names],
            "itemsize": dt.itemsize,
        }
        out: np.dtype[Any] = np.dtype(spec)  # type: ignore[call-overload]
        return out
    if dt.subdtype is not None:
        base, shape = dt.subdtype
        return np.dtype((_native(base), shape))
    if dt.kind == "O" or dt.isnative:
        return dt
    return dt.newbyteorder("=")


def _clean(dt: np.dtype[Any]) -> np.dtype[Any]:
    """``dt`` without metadata (h5py's enum, string and vlen tags: ``UserWarning`` in NPY) and
    in native byte order."""
    return _native(npformat.drop_metadata(dt))


def _split_sub(dt: np.dtype[Any]) -> tuple[np.dtype[Any], tuple[int, ...]]:
    """``(base, sub-shape)`` of a sub-array dtype, ``(dt, ())`` otherwise."""
    if dt.subdtype is not None:
        base, sub = dt.subdtype
        return base, tuple(int(s) for s in sub)
    return dt, ()


def _unique_names(names: Sequence[str]) -> list[str]:
    """Field names made unique in order: a repeated name gets "~2", "~3", ... (a leaf "b" of
    member "a" and a top-level member literally named "a.b"); an empty name is ``f{k}``."""
    taken = set(names)
    seen: set[str] = set()
    out: list[str] = []
    for k, raw in enumerate(names):
        name = raw or f"f{k}"
        if name in seen:
            n = 2
            while f"{name}~{n}" in seen or f"{name}~{n}" in taken:
                n += 1
            name = f"{name}~{n}"
        seen.add(name)
        out.append(name)
    return out


def npy_refusal(columns: Sequence[ColumnSpec]) -> str | None:
    """5.3's text when a column cannot go into NPY ("NPY cannot hold {kind} ('{column}');
    export as CSV or hide that column."): variable-length strings and sequences, references,
    pandas objects and any other Python-object values (no pickled object arrays; a table's
    ``"refused"`` pickled columns, 5b), and types that cannot be read at all; ``None`` when
    every column fits. A column without a name (a plain dataset's) is called ``values``.
    Thread: any."""
    for column in columns:
        rd = column.dtype.read_dtype
        if rd is None or column.dtype.unsupported_reason is not None:
            words = _NPY_UNREADABLE
        elif rd.hasobject or column.dtype.is_object or column.kind in ("pickled", "refused"):
            words = _NPY_KIND_WORDS.get(column.kind, _NPY_OBJECTS)
        else:
            continue
        label = display_text(column.name) if column.name else "values"
        return f"NPY cannot hold {words} ('{label}'); export as CSV or hide that column."
    return None


def npy_dtype(spec: ExportSpec, info: NodeInfo) -> tuple[np.dtype[Any], tuple[int, ...]]:
    """The NPY array an export writes (contract 4.2.6): a 1-D export or one column ``(rows,)``;
    a matrix ``(rows, ncols)`` of the common dtype; a compound a structured dtype of the
    exported leaves in visible order, named by their dotted names (made unique with "~2",
    "~3"); ``all_dims`` the dataset's shape and dtype; a scalar shape ``()``. Element types
    with a sub-array shape add its dimensions after these. Always without dtype metadata and in
    native byte order. Raises :class:`TinyH5Error` when the values cannot be read. Thread: any."""
    dti = info.dtype_info
    if dti is None or dti.read_dtype is None:
        raise TinyH5Error(
            f"The values of '{display_text(display_path(info.path))}' cannot be read, so they "
            "cannot be exported."
        )
    scalar = spec.slice_spec.row_dim < 0
    if (spec.all_dims and not is_table_target(spec.path)) or info.shape is None:
        dims = (0,) if info.shape is None else tuple(int(s) for s in info.shape)
        base, sub = _split_sub(_clean(dti.read_dtype))
        return base, dims + sub
    lead: tuple[int, ...] = () if scalar else (spec.rows_total,)
    if _is_record(dti):
        names = _unique_names([c.name for c in spec.columns])
        fields: list[tuple[str, Any]] = []
        for name, column in zip(names, spec.columns, strict=True):
            rd = column.dtype.read_dtype
            if rd is None:
                raise TinyH5Error(f"The values of '{column.name}' cannot be read.")
            base, sub = _split_sub(_clean(rd))
            fields.append((name, (base, sub)) if sub else (name, base))
        return np.dtype(fields), lead
    rd = spec.columns[0].dtype.read_dtype if spec.columns else None
    base, sub = _split_sub(_clean(rd if rd is not None else dti.read_dtype))
    if not scalar and spec.slice_spec.col_dim is not None:
        lead = (spec.rows_total, spec.ncols)
    return base, lead + sub


def _header_3_0(d: Mapping[str, Any]) -> bytes:
    """A version 3.0 header (UTF-8): numpy's text, growth padding and 64-byte alignment."""
    text = "{" + "".join(f"'{key}': {d[key]!r}, " for key in sorted(d)) + "}"
    shape = d["shape"]
    if shape:
        text += " " * (npformat.GROWTH_AXIS_MAX_DIGITS - len(repr(shape[0])))
    raw = text.encode("utf-8")
    hlen = len(raw) + 1
    pad = npformat.ARRAY_ALIGN - ((npformat.MAGIC_LEN + 4 + hlen) % npformat.ARRAY_ALIGN)
    return npformat.magic(3, 0) + struct.pack("<I", hlen + pad) + raw + b" " * pad + b"\n"


def npy_header(dtype: np.dtype[Any], shape: tuple[int, ...]) -> bytes:
    """The NPY header of a C-order array of ``dtype`` and ``shape``: version 1.0; 2.0 when the
    header exceeds 65,535 bytes; 3.0 (UTF-8) when a field name is not Latin-1 (numpy's 1.0 and
    2.0 writers raise ``UnicodeEncodeError`` for ``"温度"``), written here as numpy writes it.
    Metadata is dropped first (no ``UserWarning``). Thread: any."""
    d = {
        "descr": npformat.dtype_to_descr(npformat.drop_metadata(dtype)),
        "fortran_order": False,
        "shape": tuple(int(s) for s in shape),
    }
    buf = io.BytesIO()
    try:
        npformat.write_array_header_1_0(buf, d)
    except UnicodeEncodeError:
        return _header_3_0(d)
    except ValueError:  # longer than 65,535 bytes
        buf = io.BytesIO()
        try:
            npformat.write_array_header_2_0(buf, d)
        except UnicodeEncodeError:
            return _header_3_0(d)
    return buf.getvalue()


def _slab_axis(shape: tuple[int, ...], itemsize: int, cap: int) -> tuple[int, list[int]]:
    """``(k, sub)``: the split axis of :func:`npy_bands` (the first axis one index of which,
    whole along every later axis, fits ``cap``; the last axis otherwise) and the bytes of one
    index along each axis."""
    sub = [0] * len(shape)
    acc = max(1, itemsize)
    for d in range(len(shape) - 1, -1, -1):
        sub[d] = acc
        acc *= shape[d]
    k = next((d for d in range(len(shape)) if sub[d] <= cap), len(shape) - 1)
    return k, sub


def _slab_step(n: int, c: int, sub: int, cap: int) -> int:
    """Indices per hyperslab along the split axis: whole multiples of the chunk extent ``c``
    while that stays within ``cap``, else the largest count within ``cap`` (at least 1)."""
    if c > 0 and c * sub <= cap:
        return max(c, (cap // (c * sub)) * c)
    return max(1, min(n, cap // max(1, sub)))


def npy_bands(
    shape: tuple[int, ...], chunks: tuple[int, ...] | None, itemsize: int, cap: int
) -> Iterator[tuple[slice | int, ...]]:
    """The hyperslabs of an ``all_dims`` NPY export, in C order: each is whole along every axis
    after its split axis, so their C-order bytes concatenate to the array's. The split axis is
    the first one whose single index fits ``cap`` (leading axes are fixed one index at a time,
    as ints); it is cut at multiples of its chunk extent while the hyperslab stays within
    ``cap``, else at the largest count within ``cap`` inside each chunk (those chunks are then
    decoded once per hyperslab, which the plan's estimate counts). A scalar gives ``()``; a
    shape holding 0 gives nothing. Lazy (10^10 hyperslabs cost nothing until taken). Thread:
    any."""
    dims = tuple(int(s) for s in shape)
    if not dims:
        yield ()
        return
    if any(s == 0 for s in dims):
        return
    cap = max(1, int(cap))
    k, sub = _slab_axis(dims, itemsize, cap)
    grid = None
    if chunks is not None and len(chunks) == len(dims):
        grid = tuple(int(c) for c in chunks)
    n = dims[k]
    c = grid[k] if grid is not None else 0
    step = _slab_step(n, c, sub[k], cap)
    tail = tuple(slice(0, dims[d]) for d in range(k + 1, len(dims)))
    aligned = c <= 0 or step % c == 0
    for prefix in itertools.product(*(range(dims[d]) for d in range(k))):
        if aligned:
            for i in range(0, n, step):
                yield (*prefix, slice(i, min(n, i + step)), *tail)
        else:
            for cs in range(0, n, c):
                ce = min(n, cs + c)
                for i in range(cs, ce, step):
                    yield (*prefix, slice(i, min(ce, i + step)), *tail)


def _slab_decodes(shape: tuple[int, ...], chunks: tuple[int, ...], itemsize: int, cap: int) -> int:
    """Chunk decodes of :func:`npy_bands` over a chunked dataset (every chunk counted)."""
    dims = tuple(int(s) for s in shape)
    if not dims or any(s == 0 for s in dims) or len(chunks) != len(dims):
        return 0
    k, sub = _slab_axis(dims, itemsize, max(1, cap))
    n, c = dims[k], max(1, int(chunks[k]))
    step = _slab_step(n, c, sub[k], max(1, cap))
    along = _band_decodes(0, n, c, step)
    out = math.prod(dims[:k]) * along
    for d in range(k + 1, len(dims)):
        out *= -(-dims[d] // max(1, int(chunks[d])))
    return out


# ---------------------------------------------------------------------------------- csv
def _quoted_field(text: str) -> str:
    """RFC 4180: quotes (and doubled quotes inside) when the text holds , " CR or LF."""
    if _QUOTE_RE.search(text) is None:
        return text
    return '"' + text.replace('"', '""') + '"'


def _quote_all(texts: Sequence[str]) -> Sequence[str]:
    """Every text quoted where it needs it; ``texts`` itself when none does (one scan of the
    joined texts instead of one per text: the common case of numbers and plain labels)."""
    if _QUOTE_RE.search("\x00".join(texts)) is None:
        return texts
    return [t if _QUOTE_RE.search(t) is None else '"' + t.replace('"', '""') + '"' for t in texts]


def csv_line_texts(fields: Sequence[Sequence[str]], quoted: Sequence[bool]) -> str:
    """CSV lines from columns of field texts: ``fields[j]`` holds column ``j``'s text on every
    line, ``quoted[j]`` whether column ``j`` gets RFC 4180 quoting where its text holds a comma,
    a double quote, CR or LF (False for the kinds of :data:`NEVER_QUOTED`). Fields are joined
    with "," and every line ends with "\\n" (LF), so blocks concatenate; ``""`` when there is no
    line. Thread: any."""
    if len(fields) != len(quoted):
        raise ValueError(f"{len(fields)} columns of fields but {len(quoted)} quoting flags")
    if not fields:
        return ""
    columns = [_quote_all(col) if q else col for col, q in zip(fields, quoted, strict=True)]
    nlines = len(columns[0])
    if any(len(col) != nlines for col in columns):
        raise ValueError("every column must hold one text per line")
    if nlines == 0:
        return ""
    if len(columns) == 1:
        return "\n".join(columns[0]) + "\n"
    return "\n".join(map(",".join, zip(*columns, strict=True))) + "\n"


# ---------------------------------------------------------------------------------- bands
def _band_end(a: int, stop: int, c: int, br: int) -> int:
    """The end of the band starting at grid row ``a`` (before ``stop``): unchunked ``a + br``;
    bands of whole chunk rows (``br`` a multiple of ``c``) end at the next multiple of ``br``;
    bands within a chunk row (``br < c``) at the next multiple of ``br`` from the chunk row's
    start, and never past the chunk row."""
    if c <= 0:
        return min(stop, a + br)
    if br % c == 0:
        return min(stop, (a // br + 1) * br)
    cs = (a // c) * c
    return min(stop, cs + c, cs + ((a - cs) // br + 1) * br)


def _bands_in_chunk(lo: int, hi: int, cs: int, br: int) -> int:
    """Bands of a sub-chunk rule (``br`` rows from the chunk start ``cs``) touching
    ``[lo, hi)`` (rows within one chunk row)."""
    if hi <= lo:
        return 0
    return (hi - 1 - cs) // br - (lo - cs) // br + 1


def _band_decodes(a: int, b: int, c: int, br: int) -> int:
    """``(band, chunk row)`` pairs of the bands covering grid rows ``[a, b)``: how many times
    the chunks of one chunk column are decoded (each chunk once per band that touches it)."""
    if b <= a or c <= 0:
        return 0
    first, last = a // c, (b - 1) // c
    if br % c == 0:  # whole chunk rows: every chunk row in exactly one band
        return last - first + 1
    if first == last:
        return _bands_in_chunk(a, b, first * c, br)
    head = _bands_in_chunk(a, (first + 1) * c, first * c, br)
    tail = _bands_in_chunk(last * c, b, last * c, br)
    middle = (last - first - 1) * (-(-c // br))
    return head + tail + middle


def _band_rows(row_bytes: int, c: int, chunk_bytes: int, cap: int, *, one_chunk_row: bool) -> int:
    """The nominal band rows (3.6 #3): unchunked ``cap // row_bytes``; chunked whole chunk rows
    while the band's values stay within ``cap`` and one chunk column of it decodes at most
    ``cap`` (one chunk row with a TileMap), else ``cap // row_bytes`` rows inside a chunk row."""
    row_bytes = max(1, row_bytes)
    if c <= 0:
        return max(1, cap // row_bytes)
    if c * row_bytes <= cap:
        k = min(cap // (c * row_bytes), max(1, cap // max(1, chunk_bytes)))
        if one_chunk_row:
            k = 1
        return max(1, k) * c
    return max(1, min(c - 1, cap // row_bytes)) if c > 1 else 1


def _span_band_shapes(a: int, b: int, c: int, br: int) -> list[tuple[int, int]]:
    """``(chunk rows touched, bands)`` of the bands covering ``[a, b)``: at most three kinds
    (first, middle, last) for whole-chunk-row bands; one kind (1 chunk row) within chunk rows;
    the band count for unchunked data (0 chunk rows)."""
    if b <= a:
        return []
    if c <= 0:
        return [(0, -(-(b - a) // max(1, br)))]
    if br % c != 0:
        return [(1, _band_decodes(a, b, c, br))]
    out: dict[int, int] = {}

    def add(lo: int, hi: int) -> None:
        if hi > lo:
            m = (hi - 1) // c - lo // c + 1
            out[m] = out.get(m, 0) + 1

    first_end = min(b, (a // br + 1) * br)
    add(a, first_end)
    if first_end < b:
        last_start = max(first_end, ((b - 1) // br) * br)
        full = (last_start - first_end) // br
        if full:
            out[br // c] = out.get(br // c, 0) + full
        add(last_start, b)
    return sorted(out.items())


# ---------------------------------------------------------------------------------- state
@dataclass(eq=False)
class _Group:
    """A run of a band's exported columns ``[j0, j1)``: read together (``"read"``: a matrix's
    whole chunk columns, or every column of a 1-D or compound band) or all fill (``"fill"``)."""

    kind: Literal["read", "fill"]
    j0: int
    j1: int
    logicals: tuple[int, ...] = ()  #: a matrix read group's logical columns
    decode: int = 0  #: decoded bytes its read costs (the plan's count)
    values: list[tuple[int, _Arr, bool]] | None = None
    leases: list[BudgetLease] = field(default_factory=list)

    def release(self) -> None:
        self.values = None
        for lease in self.leases:
            lease.release()
        self.leases.clear()


@dataclass(eq=False)
class _Band:
    """Grid rows ``[a, b)`` of one span and their groups, with the cursors of its steps."""

    a: int
    b: int
    groups: list[_Group]
    fill: bool = False  #: every cell is fill (no read)
    read_next: int = 0  #: next group to read
    i: int = 0  #: next band row to format or write
    j: int = 0  #: next column of row ``i`` (a row wider than one step is written in pieces)
    out: _Arr | None = None  #: NPY: the band's values in the NPY dtype, C order
    out_lease: BudgetLease | None = None
    out_pos: int = 0  #: NPY: bytes of ``out`` written

    @property
    def rows(self) -> int:
        return self.b - self.a

    def release(self) -> None:
        for group in self.groups:
            group.release()
        self.out = None
        if self.out_lease is not None:
            self.out_lease.release()
            self.out_lease = None


@dataclass(eq=False)
class ExportState:
    """One export between its steps (plain values, the open part file object, leases; no
    generator over h5py objects and no h5py object). Created by :func:`plan_export`; the
    counters at the end are for tests and ``measure_m5a``."""

    spec: ExportSpec
    budget: MemoryBudget
    fh: BinaryIO | None
    kind: _Kind
    record: bool
    null: bool  #: a null dataspace: no value at all (the header only)
    rows_total: int
    ncols: int
    started: float
    cap: int
    chunk_rows: int
    chunk_cols: int
    chunk_bytes: int
    row_bytes: int
    band_rows: int
    values_bytes: int
    decode_bytes: int
    fill_runs: FillRuns | None
    tiles: TileMap | None
    fill: object
    constant: bool
    runs: tuple[tuple[int, int], ...]
    col_lo: int
    col_hi: int
    span_written_rows: list[NDArray[np.int64] | None]
    quoted: tuple[bool, ...]
    members: tuple[str, ...] | None
    has_objects: bool
    npy_dtype: np.dtype[Any] | None = None
    npy_shape: tuple[int, ...] = ()
    npy_total: int = 0
    npy_fill: bytes | None = None
    slabs: Iterator[_Slab] | None = None
    slab_stack: list[_Slab] = field(default_factory=list)
    slab_bytes: int = 0
    warnings: list[str] = field(default_factory=list)
    phase: _Phase = "data"
    header_pos: int = 0
    span_i: int = 0
    row: int = 0
    band: _Band | None = None
    rows_done: int = 0
    data_bytes: int = 0
    text_lease: BudgetLease | None = None
    per_cell: float = float(EXPORT_TEXT_CELL_BYTES)
    step_cells: int = EXPORT_STEP_CELLS
    band_limit: int | None = None
    vlen_first: bool = False
    fill_texts: dict[int, str] = field(default_factory=dict)
    bytes_written: int = 0
    header_bytes: int = 0
    size_estimate: int = 0
    estimated: bool = False
    next_space_check: int = EXPORT_SPACE_CHECK_BYTES
    last_progress: float = 0.0
    finished: bool = False
    closed: bool = False
    read_steps: int = 0
    format_steps: int = 0
    write_steps: int = 0
    max_step_cells: int = 0
    max_read_decode: int = 0
    last_step: str = "plan"


def _allowance(state: ExportState) -> int:
    return state.spec.allow_temporary_budget


def _grow(state: ExportState, lease: BudgetLease, nbytes: int) -> bool:
    """Add ``nbytes`` to ``lease`` in ``read_scratch`` (borrowed; beyond the free budget only
    within the export's approved raise); ``False`` (nothing changed) when they do not fit."""
    if nbytes <= 0 or lease.grow(nbytes, borrow=True):
        return True
    allowance = _allowance(state)
    available = state.budget.available(READ_SCRATCH, borrow=True)
    return allowance > 0 and nbytes <= available + allowance and lease.grow(nbytes, force=True)


def _reserve(state: ExportState, nbytes: int, what: str) -> BudgetLease:
    """A new ``read_scratch`` lease of ``nbytes`` (as :func:`_grow`), or the
    :class:`BudgetExceededError` (with ``required_raise``) of its refusal."""
    lease = state.budget.reserve(READ_SCRATCH, 0)
    if not _grow(state, lease, nbytes):
        lease.release()
        available = state.budget.available(READ_SCRATCH, borrow=True)
        raise _budget_error(nbytes, available, f"{what}: {fmt_bytes(nbytes)}")
    return lease


# ---------------------------------------------------------------------------------- plan
def _check_targets(spec: ExportSpec, handle: FileHandle) -> None:
    """Rule 52: the target is no open HDF5 file (compared with ``os.path.samefile`` only when
    it exists; a path that cannot be compared is not the target)."""
    out = spec.out_path
    if not os.path.exists(out):
        return
    for other in (handle.path, *spec.open_paths):
        try:
            if os.path.samefile(out, other):
                raise _same_file_error(spec)
        except OSError:
            continue


def _free_bytes(spec: ExportSpec) -> int:
    folder = os.path.dirname(os.path.abspath(spec.part_path)) or "."
    try:
        return int(shutil.disk_usage(folder).free)
    except OSError as exc:
        raise _write_error(spec, exc) from None


def _space_check(state: ExportState, *, force: bool = False) -> None:
    """Refuse when what is left to write plus :data:`EXPORT_FREE_MARGIN` exceeds the free disk
    (rule 53); at most every :data:`EXPORT_SPACE_CHECK_BYTES` written unless ``force``."""
    if not force and state.bytes_written < state.next_space_check:
        return
    left = max(0, state.size_estimate - state.bytes_written)
    free = _free_bytes(state.spec)
    if left + EXPORT_FREE_MARGIN > free:
        raise _disk_error(left + EXPORT_FREE_MARGIN, free)
    state.next_space_check = state.bytes_written + EXPORT_SPACE_CHECK_BYTES


def _rectangular(ranges: Sequence[Any]) -> bool:
    """Whether the union of the ranges is the whole of their merged row spans × merged column
    spans (5.3: NPY needs a rectangular selection)."""
    if len(ranges) <= 1:
        return True
    xs = sorted({r.r0 for r in ranges} | {r.r1 for r in ranges})
    ys = sorted({r.c0 for r in ranges} | {r.c1 for r in ranges})
    cover = np.zeros((len(xs) - 1, len(ys) - 1), dtype=bool)
    xi = {x: i for i, x in enumerate(xs)}
    yi = {y: i for i, y in enumerate(ys)}
    rows = np.zeros(len(xs) - 1, dtype=bool)
    cols = np.zeros(len(ys) - 1, dtype=bool)
    for r in ranges:
        if r.r1 <= r.r0 or r.c1 <= r.c0:
            continue
        cover[xi[r.r0] : xi[r.r1], yi[r.c0] : yi[r.c1]] = True
        rows[xi[r.r0] : xi[r.r1]] = True
        cols[yi[r.c0] : yi[r.c1]] = True
    return bool(cover[np.ix_(rows, cols)].all())


def _merged_runs(runs: Sequence[tuple[int, int]]) -> tuple[tuple[int, int], ...]:
    """Column runs with adjacent ones joined (``(a, n), (a + n, m)`` read as one run, as
    ``copy_column_values`` reads consecutive logical columns) and empty ones dropped."""
    out: list[tuple[int, int]] = []
    for a, n in runs:
        if n <= 0:
            continue
        if out and out[-1][0] + out[-1][1] == a:
            out[-1] = (out[-1][0], out[-1][1] + n)
        else:
            out.append((a, n))
    return tuple(out)


def _item_bytes(column: ColumnSpec) -> int:
    rd = column.dtype.read_dtype
    return max(1, int(rd.itemsize)) if rd is not None else max(1, column.dtype.size)


def _holds_objects(column: ColumnSpec) -> bool:
    rd = column.dtype.read_dtype
    return rd is not None and bool(rd.hasobject)


def _row_bytes(state: ExportState, slicer: Slicer, handle: FileHandle) -> int:
    """Bytes of one exported row of values (3.6 #3): the columns' item bytes, object columns
    with the Slicer's variable-length estimate per cell (:data:`DEFAULT_OBJECT_BYTES` before
    one is measured)."""
    spec = state.spec
    if state.kind == "matrix":
        column = spec.columns[0]
        per = _item_bytes(column)
        if state.has_objects:
            est = slicer.vlen_estimate(handle, spec.path, None)
            per += math.ceil(est) if est is not None else DEFAULT_OBJECT_BYTES
        return max(1, per * state.ncols)
    columns = spec.columns if state.record else spec.columns[:1]
    total = sum(_item_bytes(c) for c in columns)
    if state.has_objects:
        est = slicer.vlen_estimate(handle, spec.path, state.members)
        if est is not None:
            total += math.ceil(est)
        else:
            total += DEFAULT_OBJECT_BYTES * sum(1 for c in columns if _holds_objects(c))
    return max(1, total)


def _initial_per_cell(state: ExportState, slicer: Slicer, handle: FileHandle) -> float:
    """The first text estimate per cell (3.6 #3): :data:`EXPORT_TEXT_CELL_BYTES` plus twice
    the variable-length estimate per object cell (:data:`DEFAULT_OBJECT_BYTES` before one is
    measured), spread over the row's cells for a compound."""
    per = float(EXPORT_TEXT_CELL_BYTES)
    if not state.has_objects:
        return per
    spec = state.spec
    if state.kind == "matrix" or not state.record:
        est = slicer.vlen_estimate(handle, spec.path, None)
        return per + 2 * (est if est is not None else DEFAULT_OBJECT_BYTES)
    est = slicer.vlen_estimate(handle, spec.path, state.members)
    if est is None:
        est = DEFAULT_OBJECT_BYTES * sum(1 for c in spec.columns if _holds_objects(c))
    return per + 2 * est / max(1, len(spec.columns))


def _vds_notes(slicer: Slicer, handle: FileHandle, spec: ExportSpec, info: NodeInfo) -> list[str]:
    """The M3 notes of a virtual dataset whose sources read as fill values (from the Slicer's
    plan of one element: no value is read)."""
    if not info.is_virtual or not info.shape or 0 in info.shape:
        return []
    selection = tuple(0 for _ in info.shape)
    try:
        plan = slicer.plan(handle, ReadRequest(spec.path, selection=selection))
    except TinyH5Error:
        return []
    return [w for w in plan.warnings if _VDS_NOTE in w and w.endswith(_FILL_NOTE)]


def _fill_pattern(state: ExportState, fill: object) -> bytes | None:
    """One NPY element of the fill value in the NPY dtype (a record of the exported leaves for
    compounds), as bytes; ``None`` when the fill cannot be converted."""
    dt = state.npy_dtype
    if dt is None or fill is None:
        return None
    try:
        one = np.zeros(1, dtype=dt)
        if state.record:
            src = np.array([fill])
            names = list(dt.names or ())
            for name, column in zip(names, state.spec.columns, strict=True):
                one[name] = _leaf(src, column.member_path)
        else:
            sub = state.npy_shape[2:] if state.kind == "matrix" else state.npy_shape[1:]
            one = np.zeros((1, *sub), dtype=dt)
            one[...] = np.asarray(fill)
        return np.ascontiguousarray(one).tobytes()
    except (TypeError, ValueError):
        return None


def _leaf(data: _Arr, names: Sequence[str]) -> _Arr:
    out = data
    for name in names:
        out = out[name]
    return out


def plan_export(
    slicer: Slicer, handle: FileHandle, spec: ExportSpec, *, tiles: TileMap | None
) -> ExportState:
    """The plan of one export (its first step; 3.6 #2, see the module docstring): checks,
    the band plan and its decode estimate, the part file opened with its header written, the
    reservations. ``tiles`` is the grid plane's written tiles of a chunked matrix (``None``:
    every tile counts as written, which reads more but exports the same bytes). Raises
    :class:`TinyH5Error` for every refusal of 5.3, :class:`BudgetExceededError` (with
    ``required_raise``) when a reservation is refused, and what the Slicer raises; nothing is
    left behind (no part file, no lease) when it raises. Thread: worker."""
    started = time.monotonic()
    info = slicer.info(handle, spec.path)
    dti = info.dtype_info
    if not info.is_dataset or dti is None:
        raise NotADatasetError(display_path(info.path), info.object_kind.value.replace("_", " "))
    shape = info.shape
    if shape is not None and tuple(shape) != spec.slice_spec.shape:
        raise FileChangedError(
            handle.path,
            where=display_path(info.path),
            detail=f"the grid's shape {spec.slice_spec.shape} is now {shape}",
        )
    _check_targets(spec, handle)
    state = _new_state(slicer, spec, info, tiles=tiles, started=started)
    try:
        _plan_body(state, slicer, handle, info)
    except BaseException:
        abort_export(state)
        raise
    return state


def _all_dims(spec: ExportSpec) -> bool:
    """``all_dims`` applies to NPY only (a CSV always follows the grid), and never to a table
    target (its one dimension is the grid's; its columns are the grid's specs, refused ones
    included)."""
    return spec.all_dims and spec.fmt == "npy" and not is_table_target(spec.path)


def _new_state(
    slicer: Slicer, spec: ExportSpec, info: NodeInfo, *, tiles: TileMap | None, started: float
) -> ExportState:
    """The state's storage facts (no file, no lease yet)."""
    ss = spec.slice_spec
    record = _is_record(info.dtype_info)
    kind: _Kind
    if ss.row_dim < 0:
        kind = "scalar"
    elif record:
        kind = "record"
    elif ss.col_dim is None:
        kind = "vector"
    else:
        kind = "matrix"
    chunks = info.chunks if info.layout is Layout.CHUNKED else None
    chunk_rows = chunks[ss.row_dim] if chunks is not None and ss.row_dim >= 0 else 0
    chunk_cols = chunks[ss.col_dim] if chunks is not None and ss.col_dim is not None else 0
    chunk_bytes = (info.chunk_bytes or 0) if chunks is not None else 0
    runs = _merged_runs(spec.col_runs)
    col_lo = min((a for a, _ in runs), default=0)
    col_hi = max((a + n for a, n in runs), default=0)
    columns = spec.columns if record else spec.columns[:1]
    members: tuple[str, ...] | None = None
    if record:
        members = tuple(dict.fromkeys(c.member for c in spec.columns if c.member)) or None
    quoted: tuple[bool, ...]
    if kind == "matrix":
        quoted = (spec.columns[0].kind not in NEVER_QUOTED,)
    else:
        quoted = tuple(c.kind not in NEVER_QUOTED for c in columns)
    rows_total = spec.rows_total
    null = info.shape is None
    if _all_dims(spec):
        rows_total = 1 if info.shape == () else int((info.shape or (0,))[0])
    if null:
        rows_total = 0
    state = ExportState(
        spec=spec,
        budget=slicer.budget,
        fh=None,
        kind=kind,
        record=record,
        null=null,
        rows_total=rows_total,
        ncols=spec.ncols,
        started=started,
        cap=max(EXPORT_BAND_BYTES, chunk_bytes),
        chunk_rows=chunk_rows,
        chunk_cols=chunk_cols,
        chunk_bytes=chunk_bytes,
        row_bytes=1,
        band_rows=1,
        values_bytes=0,
        decode_bytes=0,
        fill_runs=None,
        tiles=None,
        fill=None,
        constant=False,
        runs=runs,
        col_lo=col_lo,
        col_hi=col_hi,
        span_written_rows=[],
        quoted=quoted,
        members=members,
        has_objects=any(_holds_objects(c) for c in columns),
        last_progress=started,
    )
    state.span_written_rows = [None] * len(spec.row_spans)
    if kind == "matrix" and tiles is not None and chunks is not None:
        usable = (
            tiles.tile_rows == chunk_rows
            and tiles.tile_cols == chunk_cols
            and tiles.fill is not None
            and getattr(tiles, "written", True) is not None  # a PlaneTiles that is not listed
        )
        if usable:
            state.tiles = tiles
            state.fill = tiles.fill
    return state


def _plan_body(state: ExportState, slicer: Slicer, handle: FileHandle, info: NodeInfo) -> None:
    spec = state.spec
    state.warnings = _vds_notes(slicer, handle, spec, info)
    if spec.fmt == "npy":
        if not _rectangular(spec.ranges):
            raise TinyH5Error(_NPY_RECTANGLE)
        cols = spec.columns
        if _all_dims(spec):
            cols = column_specs(info, {}, {})
        refusal = npy_refusal(cols)
        if refusal is not None:
            raise TinyH5Error(refusal)
        dtype, shape = npy_dtype(spec, info)
        state.npy_dtype, state.npy_shape = dtype, shape
        header = npy_header(dtype, shape)
        state.npy_total = len(header) + math.prod(shape) * dtype.itemsize
        state.size_estimate = state.npy_total
        _space_check(state, force=True)
    else:
        header = b""
        _space_check(state, force=True)
    _plan_storage(state, slicer, handle, info)
    if (
        state.decode_bytes > EXPORT_MAX_DECODE_FACTOR * state.values_bytes
        and state.decode_bytes > GiB
    ):
        raise _decode_error(state.decode_bytes, state.values_bytes)
    try:
        state.fh = open(spec.part_path, "wb")  # noqa: SIM115  (closed by finish/abort)
    except OSError as exc:
        raise _write_error(spec, exc) from None
    state.text_lease = state.budget.reserve(READ_SCRATCH, 0)
    if spec.fmt == "npy":
        _write(state, header)
        state.header_bytes = len(header)
        if state.record or state.kind in ("vector", "matrix"):
            state.npy_fill = _fill_pattern(state, state.fill)
    elif spec.header and (spec.row_label is not None or state.ncols > 0):
        state.phase = "header"
        if state.ncols <= _header_step_columns(state):
            _header_step(state, slicer, handle)
    state.last_step = "plan"


def _plan_storage(state: ExportState, slicer: Slicer, handle: FileHandle, info: NodeInfo) -> None:
    """Fill runs, band rows, the values' bytes and the decode estimate (3.6 #3)."""
    spec = state.spec
    ss = spec.slice_spec
    if _all_dims(spec):
        _plan_slabs(state, info)
        return
    if state.has_objects:
        state.vlen_first = True
        state.band_limit = EXPORT_VLEN_FIRST_ROWS
    state.per_cell = _initial_per_cell(state, slicer, handle)
    state.row_bytes = _row_bytes(state, slicer, handle)
    state.values_bytes = state.rows_total * state.row_bytes
    if state.kind == "scalar":
        state.band_rows = 1
        state.decode_bytes = state.chunk_bytes
        return
    shape = info.shape
    empty = not shape or 0 in shape
    if state.kind in ("vector", "record") or (state.kind == "matrix" and not state.chunk_rows):
        fr: FillRuns | None = None
        if not empty:
            try:
                fr = slicer.fill_runs(handle, spec.path, axis=ss.row_dim, index=ss.index)
            except SelectionError:
                fr = None
        if fr is not None and fr.fill is not None:
            if state.kind == "matrix":
                if fr.constant:  # unallocated contiguous storage: every cell is fill
                    state.constant = True
                    state.fill = fr.fill
            else:
                state.fill_runs = fr
                state.fill = fr.fill
    listed = state.tiles is not None
    state.band_rows = _band_rows(
        state.row_bytes, state.chunk_rows, state.chunk_bytes, state.cap, one_chunk_row=listed
    )
    if state.constant:
        state.decode_bytes = 0
    elif state.kind == "matrix":
        state.decode_bytes = _matrix_decode(state)
    else:
        state.decode_bytes = _series_decode(state)


def _plan_slabs(state: ExportState, info: NodeInfo) -> None:
    """``all_dims``: the hyperslabs of :func:`npy_bands` and their decode estimate."""
    dims = tuple(int(s) for s in (info.shape or (0,))) if info.shape != () else ()
    dti = info.dtype_info
    if dti is None or dti.read_dtype is None:
        raise _Broken("the dataset's values cannot be read")
    itemsize = max(1, int(dti.read_dtype.itemsize))
    chunks = info.chunks if info.layout is Layout.CHUNKED else None
    state.slabs = npy_bands(dims, chunks, itemsize, state.cap)
    state.values_bytes = math.prod(dims) * itemsize
    state.row_bytes = max(1, state.values_bytes // max(1, dims[0])) if dims else itemsize
    if chunks is not None:
        state.decode_bytes = _slab_decodes(dims, chunks, itemsize, state.cap) * state.chunk_bytes
    else:
        state.decode_bytes = state.values_bytes


def _series_decode(state: ExportState) -> int:
    """The decode estimate of a 1-D or compound export: each written chunk once per band that
    touches it (fill bands decode nothing); unchunked data its values."""
    c = state.chunk_rows
    if c <= 0:
        return state.values_bytes
    total = 0
    for a, b in state.spec.row_spans:
        for lo, hi in _read_segments(state, a, b):
            total += _band_decodes(lo, hi, c, state.band_rows)
    return total * state.chunk_bytes


def _read_segments(state: ExportState, a: int, b: int) -> list[tuple[int, int]]:
    """The rows of ``[a, b)`` a 1-D or compound export reads (within a written run)."""
    fr = state.fill_runs
    if fr is None:
        return [(a, b)] if b > a else []
    out: list[tuple[int, int]] = []
    written = fr.written
    i = int(np.searchsorted(written[:, 1], a, side="right"))
    while i < len(written) and int(written[i, 0]) < b:
        lo, hi = max(a, int(written[i, 0])), min(b, int(written[i, 1]))
        if hi > lo:
            out.append((lo, hi))
        i += 1
    return out


def _matrix_decode(state: ExportState) -> int:
    """The decode estimate of a matrix export: the decode of every read group of every band
    (the groups :func:`_matrix_groups` builds, so the estimate counts exactly what the steps
    read); unchunked data its values."""
    if state.chunk_rows <= 0 or state.chunk_cols <= 0:
        return state.values_bytes
    total = 0
    c = state.chunk_rows
    if state.tiles is None:
        memo: dict[int, int] = {}
        for a, b in state.spec.row_spans:
            for m, count in _span_band_shapes(a, b, c, state.band_rows):
                if m not in memo:
                    memo[m] = sum(g.decode for g in _matrix_groups(state, m=m, written=None))
                total += count * memo[m]
        return total
    for k, (a, b) in enumerate(state.spec.row_spans):
        found = _written_tiles(state, a, b)
        found = found[np.lexsort((found[:, 1], found[:, 0]))]
        rows, first = np.unique(found[:, 0], return_index=True)
        state.span_written_rows[k] = rows
        bounds = [*first.tolist(), len(found)]
        for n, tr in enumerate(rows.tolist()):
            tcs = np.unique(found[bounds[n] : bounds[n + 1], 1])
            lo, hi = max(a, tr * c), min(b, (tr + 1) * c)
            bands = _band_decodes(lo, hi, c, state.band_rows)
            groups = _matrix_groups(state, m=1, written=tcs)
            total += bands * sum(g.decode for g in groups)
    return total


def _written_tiles(state: ExportState, r0: int, r1: int) -> NDArray[np.int64]:
    """Written tiles ``(tile_row, tile_col)`` of grid rows ``[r0, r1)`` in the chunk columns the
    export reads (tiles of columns between runs left out)."""
    tiles = state.tiles
    if tiles is None:
        raise _Broken("no tile map")
    found = np.asarray(tiles.tiles_in(r0, r1, state.col_lo, state.col_hi), dtype=np.int64)
    found = found.reshape(-1, 2)
    if not len(found):
        return found
    tc = state.chunk_cols
    starts = np.array(sorted(a for a, _ in state.runs), dtype=np.int64)
    ends = np.array([a + n for a, n in sorted(state.runs)], dtype=np.int64)
    lo = found[:, 1] * tc
    hi = lo + tc
    # a tile column is read when some run [s, e) meets [lo, hi); runs are disjoint, so sorted
    # by start they are sorted by end too: the last run starting before hi reaches furthest
    idx = np.searchsorted(starts, hi, side="left") - 1
    keep = (idx >= 0) & (ends[np.maximum(idx, 0)] > lo)
    return found[keep]


def _matrix_groups(
    state: ExportState, *, m: int, written: NDArray[np.int64] | None, rows: int = 0
) -> list[_Group]:
    """The column groups of a matrix band (``rows`` rows touching ``m`` chunk rows), in the
    order of the column runs: ``written`` holds the band's sorted written chunk columns (with a
    TileMap: each written piece decodes one chunk, the others are fill), ``None`` when every
    tile counts as written (each piece decodes ``m`` chunks). A piece is the part of one run
    within one chunk column; consecutive written pieces form read groups of at most ``cap``
    decoded and :data:`EXPORT_STEP_CELLS` columns (a chunk column a group boundary cuts is
    decoded by both groups, and pieces of different runs are separate reads: each counts);
    unwritten pieces form fill groups. Unchunked data: windows of at most
    :data:`EXPORT_STEP_CELLS` columns. Arithmetic per run when every tile counts as written, so
    a band costs O(groups + runs + written tiles), never O(columns)."""
    groups: list[_Group] = []
    cap = state.cap
    tc = state.chunk_cols
    chunked = tc > 0 and state.chunk_rows > 0
    piece_dec = max(1, (m if written is None else 1) * state.chunk_bytes)
    col_bytes = max(1, rows) * max(1, state.row_bytes // max(1, state.ncols))
    parts: list[tuple[int, int]] = []  # the open read group's logical ranges
    head = [0, 0, 0]  # the open read group: first column, columns, decode

    def close() -> None:
        if parts:
            logicals = tuple(itertools.chain.from_iterable(range(a, b) for a, b in parts))
            groups.append(_Group("read", head[0], head[0] + head[1], logicals, head[2]))
            parts.clear()

    def add_read(j0: int, l0: int, l1: int, decode: int) -> None:
        if not parts:
            head[0], head[1], head[2] = j0, 0, 0
        parts.append((l0, l1))
        head[1] += l1 - l0
        head[2] += decode

    j = 0
    for l0, n in state.runs:
        pos, end = l0, l0 + n
        while pos < end:
            cols_room = EXPORT_STEP_CELLS - (head[1] if parts else 0)
            if cols_room <= 0:
                close()
                continue
            if not chunked:  # unchunked: column windows (decode = their values)
                e = min(end, pos + cols_room)
                add_read(j, pos, e, (e - pos) * col_bytes)
                j += e - pos
                pos = e
                continue
            t = pos // tc
            if written is not None:
                i = int(np.searchsorted(written, t, side="left"))
                if i >= len(written) or int(written[i]) != t:  # unwritten up to the next
                    nxt = int(written[i]) * tc if i < len(written) else end
                    e = min(end, max(nxt, (t + 1) * tc))
                    close()
                    if groups and groups[-1].kind == "fill" and groups[-1].j1 == j:
                        groups[-1].j1 = j + (e - pos)
                    else:
                        groups.append(_Group("fill", j, j + (e - pos)))
                    j += e - pos
                    pos = e
                    continue
                pieces_room = 1
            else:
                pieces_room = (cap - head[2]) // piece_dec if parts else max(1, cap // piece_dec)
            if parts and (pieces_room <= 0 or head[2] + piece_dec > cap):
                close()
                continue
            e = min(end, (t + max(1, pieces_room)) * tc, pos + cols_room)
            touched = (e - 1) // tc - t + 1
            add_read(j, pos, e, touched * piece_dec)
            j += e - pos
            pos = e
    close()
    return groups


# ---------------------------------------------------------------------------------- steps
def export_step(
    state: ExportState, slicer: Slicer, handle: FileHandle, *, check: Callable[[], None]
) -> bool:
    """One bounded step (see the module docstring): a header piece, a read, a format or write,
    the flush, or the sync. ``check()`` runs first and before every read. Returns ``False``
    after the sync step (then :func:`finish_export`). A :class:`BudgetExceededError` it raises
    (a single row or cell that does not fit) leaves the state as it was, so the step may be
    retried. Thread: worker."""
    if state.closed:
        raise TinyH5Error("This export was closed.")
    if state.phase == "done":
        return False
    check()
    if state.phase == "header":
        _header_step(state, slicer, handle)
        return True
    if state.phase == "data":
        if _data_step(state, slicer, handle, check):
            return True
        state.phase = "flush"
    fh = state.fh
    if fh is None:
        raise _Broken("the part file is not open")
    if state.phase == "flush":
        try:
            fh.flush()
        except OSError as exc:
            raise _write_error(state.spec, exc) from None
        state.phase = "sync"
        state.last_step = "flush"
        return True
    try:
        os.fsync(fh.fileno())
    except OSError as exc:
        raise _write_error(state.spec, exc) from None
    state.phase = "done"
    state.last_step = "sync"
    return False


def _data_step(
    state: ExportState, slicer: Slicer, handle: FileHandle, check: Callable[[], None]
) -> bool:
    """One data step; ``False`` when every row is written."""
    if state.slabs is not None:
        return _slab_step_run(state, slicer, handle, check)
    band = state.band
    if band is None:
        band = _next_band(state)
        if band is None:
            return False
        state.band = band
    while band.read_next < len(band.groups) and band.groups[band.read_next].kind == "fill":
        band.read_next += 1
    if band.read_next < len(band.groups):
        _read_group(state, slicer, handle, band, band.groups[band.read_next], check=check)
        return True
    if state.spec.fmt == "npy":
        done = _npy_write_step(state, band)
    else:
        done = _csv_step(state, slicer, handle, band)
    if done:
        band.release()
        state.band = None
        if not state.estimated and state.spec.fmt == "csv":
            _estimate(state)
    return True


def _next_band(state: ExportState) -> _Band | None:
    """The next band of the export (no value read): rows, then its groups."""
    if state.null:
        return None
    spans = state.spec.row_spans
    while state.span_i < len(spans):
        a0, b0 = spans[state.span_i]
        r = max(state.row, a0)
        if r >= b0:
            state.span_i += 1
            if state.span_i < len(spans):
                state.row = spans[state.span_i][0]
            continue
        band = _band_at(state, r, b0)
        state.row = band.b
        return band
    return None


def _all_columns(state: ExportState, kind: Literal["read", "fill"]) -> list[_Group]:
    return [_Group(kind, 0, state.ncols, tuple(range(len(state.spec.columns))))]


def _band_at(state: ExportState, r: int, stop: int) -> _Band:
    """The band starting at grid row ``r`` of a span ending at ``stop``."""
    c = state.chunk_rows
    if state.kind == "scalar":
        return _Band(r, stop, _all_columns(state, "read"))
    if state.constant:
        return _Band(r, stop, [_Group("fill", 0, state.ncols)], fill=True)
    if state.kind in ("vector", "record"):
        fr = state.fill_runs
        end = stop
        if fr is not None:
            written = fr.written
            i = int(np.searchsorted(written[:, 1], r, side="right"))
            if i >= len(written) or int(written[i, 0]) > r:
                nxt = int(written[i, 0]) if i < len(written) else stop
                return _Band(r, min(stop, nxt), _all_columns(state, "fill"), fill=True)
            end = min(stop, int(written[i, 1]))
        end = _limited(state, r, _band_end(r, end, c, state.band_rows))
        return _Band(r, end, _all_columns(state, "read"))
    if state.tiles is not None:  # one chunk row per band; rows without a written tile are fill
        tr = r // c
        rows = state.span_written_rows[state.span_i]
        if rows is None:
            rows = np.unique(_written_tiles(state, _span_start(state), stop)[:, 0])
            state.span_written_rows[state.span_i] = rows
        i = int(np.searchsorted(rows, tr, side="left"))
        if i >= len(rows) or int(rows[i]) != tr:
            nxt = int(rows[i]) * c if i < len(rows) else stop
            end = min(stop, max(nxt, (tr + 1) * c))
            return _Band(r, end, [_Group("fill", 0, state.ncols)], fill=True)
        end = _limited(state, r, _band_end(r, min(stop, (tr + 1) * c), c, state.band_rows))
        found = _written_tiles(state, r, end)
        tcs = np.unique(found[:, 1])
        return _Band(r, end, _matrix_groups(state, m=1, written=tcs))
    end = _limited(state, r, _band_end(r, stop, c, state.band_rows))
    m = (end - 1) // c - r // c + 1 if c > 0 else 0
    return _Band(r, end, _matrix_groups(state, m=m, written=None, rows=end - r))


def _span_start(state: ExportState) -> int:
    """The first grid row of the current span."""
    return state.spec.row_spans[state.span_i][0]


def _limited(state: ExportState, r: int, end: int) -> int:
    """``end`` within the band-rows limit (a read refused for memory, or the first band of
    variable-length data)."""
    if state.band_limit is not None:
        return min(end, r + max(1, state.band_limit))
    return end


def _read_group(
    state: ExportState,
    slicer: Slicer,
    handle: FileHandle,
    band: _Band,
    group: _Group,
    *,
    check: Callable[[], None],
) -> None:
    """A read step: one group of one band (``use_cache=False``; NPY: copied into the band's
    array at once). A read, or the NPY band's reservation, refused for memory halves the band's
    rows (the band is planned again from its first row); a single row's refusal raises and
    leaves the state as it was (the worker may retry the step after making room)."""
    check()
    spec = state.spec
    if state.kind == "matrix":
        request = _GroupRequest(
            spec.path, (spec.columns[0],) * (group.j1 - group.j0), group.logicals
        )
    else:
        request = _GroupRequest(spec.path, spec.columns, tuple(range(len(spec.columns))))
    leases: list[BudgetLease] = []
    try:
        group.values = copy_column_values(
            slicer,
            handle,
            request,
            spec.slice_spec,
            start=band.a,
            stop=band.b,
            allowance=_allowance(state),
            leases=leases,
            use_cache=False,
        )
        group.leases = leases
        if spec.fmt == "npy":
            _assemble(state, band, group)
    except BudgetExceededError:
        group.release()
        for lease in leases:
            lease.release()
        if band.rows > 1:
            state.band_limit = max(1, band.rows // 2)
            band.release()
            state.band = None
            state.row = band.a
            state.last_step = "read refused"
            return
        raise
    except BaseException:
        group.release()
        for lease in leases:
            lease.release()
        raise
    band.read_next += 1
    state.read_steps += 1
    state.max_read_decode = max(state.max_read_decode, group.decode)
    state.last_step = "read"
    if state.vlen_first:  # the estimate exists now: size the next bands by it
        state.vlen_first = False
        state.band_limit = None
        state.row_bytes = _row_bytes(state, slicer, handle)
        state.band_rows = _band_rows(
            state.row_bytes,
            state.chunk_rows,
            state.chunk_bytes,
            state.cap,
            one_chunk_row=state.tiles is not None,
        )
        state.per_cell = _initial_per_cell(state, slicer, handle)


# ---------------------------------------------------------------------------------- npy
def _npy_band_shape(state: ExportState, band: _Band) -> tuple[int, ...]:
    if state.kind == "scalar":
        return state.npy_shape
    tail = state.npy_shape[1:]
    return (band.rows, *tail)


def _assemble(state: ExportState, band: _Band, group: _Group) -> None:
    """NPY: the group's values into the band's C-order array of the NPY dtype (a 1-D band whose
    read already has that layout is used as it is), then the read is released."""
    dt = state.npy_dtype
    if dt is None or group.values is None:
        raise _Broken("an NPY band without its dtype or values")
    if state.kind in ("vector", "scalar") and not state.record:
        values = group.values[0][1]
        if state.kind == "scalar":
            values = values[0]
        if values.dtype == dt and values.flags.c_contiguous:
            band.out = values
            band.out_lease = None  # the group's leases hold it until the band is released
            return
        lease = _reserve(state, values.size * dt.itemsize, "an export band")
        try:
            out = np.ascontiguousarray(values, dtype=dt)
        except BaseException:
            lease.release()
            raise
        group.release()
        band.out, band.out_lease = out, lease
        return
    if band.out is None:
        nbytes = math.prod(_npy_band_shape(state, band)) * dt.itemsize
        lease = _reserve(state, nbytes, "an export band")
        band.out = np.empty(_npy_band_shape(state, band), dtype=dt)
        band.out_lease = lease
        if state.kind == "matrix":
            for other in band.groups:
                if other.kind == "fill":
                    _fill_columns(state, band.out, other.j0, other.j1)
    out = band.out
    if state.record:
        names = list(dt.names or ())
        target = out[np.newaxis] if state.kind == "scalar" else out
        for name, (_, values, _) in zip(names, group.values, strict=True):
            target[name] = values
    else:
        j = group.j0
        for count, values, _ in group.values:
            out[:, j : j + count] = values
            j += count
    group.release()


def _fill_columns(state: ExportState, out: _Arr, j0: int, j1: int) -> None:
    pattern = state.npy_fill
    if pattern is None:
        raise TinyH5Error("The fill value of these columns cannot be written as NPY.")
    one = np.frombuffer(pattern, dtype=out.dtype).reshape(out.shape[2:])
    out[:, j0:j1] = one


def _npy_write_step(state: ExportState, band: _Band) -> bool:
    """One NPY write of at most :data:`EXPORT_WRITE_BYTES` (a fill band's piece made from the
    fill pattern); ``True`` when the band is written."""
    if band.fill:
        return _npy_fill_step(state, band)
    out = band.out
    if out is None:  # no column at all
        state.rows_done += band.rows
        return True
    flat = out.reshape(-1).view(np.uint8) if out.size else np.zeros(0, dtype=np.uint8)
    piece = flat[band.out_pos : band.out_pos + EXPORT_WRITE_BYTES]
    _write(state, piece)
    band.out_pos += len(piece)
    state.data_bytes += len(piece)
    state.write_steps += 1
    state.last_step = "write"
    if band.out_pos >= len(flat):
        state.rows_done += band.rows
        return True
    return False


def _npy_fill_step(state: ExportState, band: _Band) -> bool:
    pattern = state.npy_fill
    if pattern is None:
        raise TinyH5Error("The fill value of these values cannot be written as NPY.")
    per_row = len(pattern) * (state.ncols if state.kind == "matrix" else 1)
    total = band.rows * per_row
    count = max(1, EXPORT_WRITE_BYTES // max(1, len(pattern)))
    left = (total - band.out_pos) // max(1, len(pattern))
    count = min(count, left)
    lease = state.text_lease
    if lease is None:
        raise _Broken("no text lease")
    while count > 0 and not _grow(state, lease, count * len(pattern)):
        if count == 1:
            available = state.budget.available(READ_SCRATCH, borrow=True)
            raise _budget_error(len(pattern), available, "one NPY fill element")
        count //= 2
    try:
        if count > 0:
            piece = np.tile(np.frombuffer(pattern, dtype=np.uint8), count)
            _write(state, piece)
            band.out_pos += len(piece)
            state.data_bytes += len(piece)
            del piece
    finally:
        if not lease.released:
            lease.shrink(0)
    state.write_steps += 1
    state.last_step = "write"
    done_rows = band.out_pos // max(1, per_row) if per_row else band.rows
    state.rows_done += done_rows - band.i
    band.i = done_rows
    if band.out_pos >= total:
        state.rows_done += band.rows - band.i
        band.i = band.rows
        return True
    return False


def _slab_step_run(
    state: ExportState, slicer: Slicer, handle: FileHandle, check: Callable[[], None]
) -> bool:
    """``all_dims``: write the held hyperslab in pieces, else read the next one."""
    band = state.band
    if band is not None and band.out is not None:
        flat = band.out.reshape(-1).view(np.uint8) if band.out.size else np.zeros(0, np.uint8)
        piece = flat[band.out_pos : band.out_pos + EXPORT_WRITE_BYTES]
        _write(state, piece)
        band.out_pos += len(piece)
        state.data_bytes += len(piece)
        state.write_steps += 1
        state.last_step = "write"
        per_index = max(1, state.row_bytes)
        state.rows_done = min(state.rows_total, state.data_bytes // per_index)
        if band.out_pos >= len(flat):
            band.release()
            state.band = None
        return True
    slab = state.slab_stack.pop() if state.slab_stack else next(state.slabs or iter(()), None)
    if slab is None:
        state.rows_done = state.rows_total
        return False
    check()
    request = ReadRequest(
        state.spec.path,
        selection=slab if slab else None,
        use_cache=False,
        allow_temporary_budget=_allowance(state),
    )
    try:
        result = slicer.read(handle, request)
    except BudgetExceededError:
        halves = _split_slab(slab, state.npy_shape)
        if halves is None:
            raise
        state.slab_stack.extend(reversed(halves))
        state.last_step = "read refused"
        return True
    dt = state.npy_dtype
    if dt is None:
        result.release()
        raise _Broken("an NPY export without its dtype")
    try:
        values = result.array
        if values.dtype != dt or not values.flags.c_contiguous:
            if not _grow(state, result.lease, values.size * dt.itemsize):
                available = state.budget.available(READ_SCRATCH, borrow=True)
                raise _budget_error(values.size * dt.itemsize, available, "an NPY conversion")
            values = np.ascontiguousarray(values, dtype=dt)
    except BudgetExceededError:
        result.release()
        halves = _split_slab(slab, state.npy_shape)
        if halves is None:
            raise
        state.slab_stack.extend(reversed(halves))
        state.last_step = "read refused"
        return True
    except BaseException:
        result.release()
        raise
    state.band = _Band(0, 1, [], out=values, out_lease=result.lease)
    state.read_steps += 1
    state.last_step = "read"
    return True


def _split_slab(slab: _Slab, shape: tuple[int, ...]) -> list[_Slab] | None:
    """Two C-order halves of a hyperslab (its first slice longer than 1 halved; a slice of 1
    becomes an int and the next axis is halved), or ``None`` when it is one element."""
    items = list(slab)
    for d, item in enumerate(items):
        if isinstance(item, int):
            continue
        start, stop = int(item.start or 0), int(item.stop if item.stop is not None else shape[d])
        if stop - start > 1:
            mid = start + (stop - start) // 2
            return [
                (*items[:d], slice(start, mid), *items[d + 1 :]),
                (*items[:d], slice(mid, stop), *items[d + 1 :]),
            ]
        items[d] = start
    return None


# ---------------------------------------------------------------------------------- csv steps
def _header_texts(
    state: ExportState, slicer: Slicer, handle: FileHandle, j0: int, j1: int
) -> list[str]:
    """Header texts of exported columns ``[j0, j1)`` (without the row label)."""
    spec = state.spec
    if state.kind == "matrix":
        logicals = _logicals(state, j0, j1)
        return column_header_texts(slicer, handle, spec.path, spec.slice_spec, logicals, pace=False)
    texts = list(spec.header_texts[j0:j1])
    for j in range(j0 + len(texts), j1):
        name = spec.columns[j].name if j < len(spec.columns) else ""
        texts.append(display_text(name) if name else "")
    return texts


def _header_step_columns(state: ExportState) -> int:
    """Header columns one step writes: a matrix's are scale texts (see
    :data:`EXPORT_HEADER_STEP_COLUMNS`), the others the spec's names."""
    return EXPORT_HEADER_STEP_COLUMNS if state.kind == "matrix" else EXPORT_STEP_CELLS


def _header_step(state: ExportState, slicer: Slicer, handle: FileHandle) -> None:
    """One piece of the CSV header line (at most :func:`_header_step_columns` columns)."""
    spec = state.spec
    j0 = state.header_pos
    j1 = min(state.ncols, j0 + _header_step_columns(state))
    fields: list[str] = []
    if j0 == 0 and spec.row_label is not None:
        fields.append(_quoted_field(spec.row_label))
    fields.extend(_quote_all(_header_texts(state, slicer, handle, j0, j1)))
    text = ",".join(fields)
    if j0 > 0:
        text = "," + text
    if j1 >= state.ncols:
        text += "\n"
        state.phase = "data"
    state.header_pos = j1
    nbytes = _write(state, _encode(text))
    state.header_bytes += nbytes
    state.last_step = "header"


def _logicals(state: ExportState, j0: int, j1: int) -> list[int]:
    """Logical columns of exported columns ``[j0, j1)`` (from the runs)."""
    out: list[int] = []
    pos = 0
    for a, n in state.runs:
        if pos >= j1:
            break
        lo, hi = max(j0, pos), min(j1, pos + n)
        if hi > lo:
            out.extend(range(a + lo - pos, a + hi - pos))
        pos += n
    return out


def _visible(state: ExportState, j0: int, j1: int) -> _Arr:
    """Visible positions of exported columns ``[j0, j1)`` (from the column spans)."""
    out: list[int] = []
    pos = 0
    for a, b in state.spec.col_spans:
        n = b - a
        if pos >= j1:
            break
        lo, hi = max(j0, pos), min(j1, pos + n)
        if hi > lo:
            out.extend(range(a + lo - pos, a + hi - pos))
        pos += n
    return np.asarray(out, dtype=np.int64)


def _column_spec(state: ExportState, j: int) -> tuple[ColumnSpec, str | None, bool, int]:
    """``(spec, precision, quoted, key)`` of exported column ``j`` (``key`` indexes the fill
    texts: the leaf for records, 0 otherwise)."""
    spec = state.spec
    k = j if state.record else 0
    precision = spec.precisions[k] if k < len(spec.precisions) else None
    return spec.columns[k], precision, state.quoted[k], k


def _fill_text(state: ExportState, k: int) -> str:
    """The canonical text of the fill value in column spec ``k`` (cached)."""
    text = state.fill_texts.get(k)
    if text is not None:
        return text
    column = state.spec.columns[k]
    precision = state.spec.precisions[k] if k < len(state.spec.precisions) else None
    fill = state.fill
    if fill is None:
        text = ""
    else:
        try:
            src = np.array([fill]) if state.record else np.asarray(fill)[np.newaxis]
            if state.record:
                src = _leaf(src, column.member_path)
            texts = cells.copy_texts(src, column, precision=precision, pace=False)
            text = texts[0] if texts else ""
        except (TypeError, ValueError, IndexError):
            text = ""
    state.fill_texts[k] = text
    return text


def _cell_texts(
    state: ExportState, handle: FileHandle, band: _Band, box: tuple[int, int, int, int]
) -> list[list[str]]:
    """Canonical texts of band rows ``[i0, i1)`` × exported columns ``[j0, j1)`` (``box``), one
    list per column (Copy's texts; references without a path)."""
    i0, i1, j0, j1 = box
    out: list[list[str]] = []
    n = i1 - i0
    for group in band.groups:
        lo, hi = max(j0, group.j0), min(j1, group.j1)
        if hi <= lo:
            continue
        if group.kind == "fill":
            out.extend([_fill_text(state, _column_spec(state, j)[3])] * n for j in range(lo, hi))
            continue
        if group.values is None:
            raise _Broken("a group formatted before it was read")
        j = group.j0
        for count, values, block in group.values:
            a, b = max(lo, j), min(hi, j + count)
            if b > a:
                column, precision, _, _ = _column_spec(state, a)
                if block:
                    part = values[i0:i1, a - j : b - j]
                    flat = np.ascontiguousarray(part.swapaxes(0, 1)).reshape((-1, *part.shape[2:]))
                    texts = _texts(handle, flat, column, precision)
                    out.extend(texts[k * n : (k + 1) * n] for k in range(b - a))
                else:
                    out.append(_texts(handle, values[i0:i1], column, precision))
            j += count
    return out


def _texts(
    handle: FileHandle, values: _Arr, column: ColumnSpec, precision: str | None
) -> list[str]:
    refs = None
    if column.kind in ("object_ref", "region_ref"):
        refs = resolve_refs(handle, values)
    return cells.copy_texts(values, column, refs=refs, precision=precision, pace=False)


def _blank_unselected(
    state: ExportState, band: _Band, box: tuple[int, int, int, int], cols: list[list[str]]
) -> None:
    """Empty the fields of cells no selected range holds (Copy's rule)."""
    i0, i1, j0, j1 = box
    ranges = state.spec.ranges
    if len(ranges) <= 1 or not cols:
        return
    rows = np.arange(band.a + i0, band.a + i1, dtype=np.int64)
    vis = _visible(state, j0, j1)
    mask = np.zeros((len(rows), len(vis)), dtype=bool)
    for rng in ranges:
        rsel = (rows >= rng.r0) & (rows < rng.r1)
        csel = (vis >= rng.c0) & (vis < rng.c1)
        if rsel.any() and csel.any():
            mask |= np.outer(rsel, csel)
    if mask.all():
        return
    for k in np.flatnonzero(~mask.all(axis=0)).tolist():
        column = list(cols[k])  # fill columns share one list per step: copy before blanking
        for i in np.flatnonzero(~mask[:, k]).tolist():
            column[i] = ""
        cols[k] = column


def _labels(state: ExportState, slicer: Slicer, handle: FileHandle, r0: int, r1: int) -> list[str]:
    spec = state.spec
    return row_label_texts(
        slicer, handle, spec.path, spec.slice_spec, spec.row_label, r0, r1, pace=False
    )


def _measure_texts(cols: Sequence[Sequence[str]], labels: Sequence[str], text: str) -> int:
    """``Σ sys.getsizeof`` of a step's texts. When the joined block is ASCII every text is a
    compact ASCII string, whose size is ``getsizeof("") + len``: then the sum is computed from
    the block's length (an upper bound, as separators and quotes are counted too) instead of
    one call per text; otherwise it is summed text by text."""
    count = len(labels) + sum(len(col) for col in cols)
    if text.isascii():
        return count * _EMPTY_STR_BYTES + len(text)
    return sum(sum(map(sys.getsizeof, col)) for col in cols) + sum(map(sys.getsizeof, labels))


def _take_text_room(state: ExportState, cells_: int) -> bool:
    lease = state.text_lease
    if lease is None:
        raise _Broken("no text lease")
    need = math.ceil(cells_ * state.per_cell)
    return _grow(state, lease, need)


def _csv_step(state: ExportState, slicer: Slicer, handle: FileHandle, band: _Band) -> bool:
    """One CSV format step of at most ``step_cells`` cells (full rows, or a piece of one row);
    ``True`` when the band is written."""
    if band.i >= band.rows:
        return True
    ncols = state.ncols
    width = max(1, ncols)
    while True:
        limit = max(1, state.step_cells)
        if band.j == 0 and width <= limit:
            rows = min(band.rows - band.i, max(1, limit // width))
            piece = (band.i, band.i + rows, 0, ncols)
            cells_ = rows * width
        else:
            j1 = min(ncols, band.j + limit)
            piece = (band.i, band.i + 1, band.j, j1)
            cells_ = max(1, j1 - band.j)
        if _take_text_room(state, cells_):
            break
        if limit <= 1:
            available = state.budget.available(READ_SCRATCH, borrow=True)
            need = math.ceil(cells_ * state.per_cell)
            raise _budget_error(need, available, f"the text of one exported cell: {need} bytes")
        state.step_cells = max(1, limit // 2)
    i0, i1, j0, j1 = piece
    lease = state.text_lease
    if lease is None:
        raise _Broken("no text lease")
    try:
        reserved = lease.nbytes
        label = state.spec.row_label is not None
        labels: list[str] = []
        if label and j0 == 0:
            labels = _labels(state, slicer, handle, band.a + i0, band.a + i1)
        cols: list[list[str]] = []
        if band.fill and j0 == 0 and j1 == ncols and len(state.spec.ranges) <= 1:
            text = _fill_lines(state, labels, i1 - i0)  # every cell the fill: one suffix [EX2]
        elif j0 == 0 and j1 == ncols:
            cols = _cell_texts(state, handle, band, piece)
            _blank_unselected(state, band, piece, cols)
            fields: list[Sequence[str]] = []
            flags: list[bool] = []
            if label:
                fields.append(labels)
                flags.append(True)
            fields.extend(cols)
            flags.extend(_column_spec(state, j)[2] for j in range(j0, j1))
            if not fields:
                fields, flags = [[""] * (i1 - i0)], [False]
            text = csv_line_texts(fields, flags)
        else:
            cols = _cell_texts(state, handle, band, piece)
            _blank_unselected(state, band, piece, cols)
            parts = [_quoted_field(labels[0])] if labels else []
            for k, column in enumerate(cols):
                quoted = _column_spec(state, j0 + k)[2]
                parts.append(_quoted_field(column[0]) if quoted else column[0])
            text = ",".join(parts)
            if j0 > 0:
                text = "," + text
            if j1 >= ncols:
                text += "\n"
        data = _encode(text)
        measured = _measure_texts(cols, labels, text) + sys.getsizeof(text) + sys.getsizeof(data)
        del cols, labels, text
        if measured > reserved and not _grow(state, lease, measured - reserved):
            state.step_cells = max(1, state.step_cells // 2)
        state.per_cell = max(1.0, measured / max(1, cells_))
        _write(state, data)
        state.data_bytes += len(data)
    finally:
        if not lease.released:
            lease.shrink(0)
    state.format_steps += 1
    state.max_step_cells = max(state.max_step_cells, cells_ if ncols else 0)
    state.last_step = "format"
    if j0 == 0 and j1 == ncols:
        state.rows_done += i1 - i0
        band.i = i1
    else:
        band.j = j1
        if j1 >= ncols:
            band.j = 0
            band.i += 1
            state.rows_done += 1
    if band.fill and not state.estimated:
        _estimate(state)
    return band.i >= band.rows


def _fill_lines(state: ExportState, labels: Sequence[str], rows: int) -> str:
    """Whole lines of a fill band: the row labels (quoted where needed), each followed by the
    same suffix of fill texts, joined in one call (EX2's fill path)."""
    if state.kind == "matrix":
        one = _fill_text(state, 0)
        field = _quoted_field(one) if state.quoted[0] else one
        suffix = ",".join([field] * state.ncols)
    else:
        parts: list[str] = []
        for j in range(state.ncols):
            _, _, quoted, k = _column_spec(state, j)
            text = _fill_text(state, k)
            parts.append(_quoted_field(text) if quoted else text)
        suffix = ",".join(parts)
    if labels:
        tail = "," + suffix if state.ncols else ""
        return (tail + "\n").join(_quote_all(labels)) + tail + "\n"
    return (suffix + "\n") * rows


def _estimate(state: ExportState) -> None:
    """CSV: the size from the bytes per row written so far, then the disk check (rule 53)."""
    if state.rows_done <= 0:
        return
    per_row = state.data_bytes / state.rows_done
    state.size_estimate = state.header_bytes + math.ceil(per_row * state.rows_total)
    state.estimated = True
    _space_check(state, force=True)


# ---------------------------------------------------------------------------------- writing
def _encode(text: str) -> bytes:
    """UTF-8; a lone surrogate (a name or value that was not UTF-8) as a backslash escape."""
    try:
        return text.encode("utf-8")
    except UnicodeEncodeError:
        return text.encode("utf-8", "backslashreplace")


def _write(state: ExportState, data: bytes | _Arr) -> int:
    """Write to the part file (an OS error is 5.3's "Could not write"), then the periodic disk
    check. Returns the bytes written."""
    fh = state.fh
    if fh is None:
        raise TinyH5Error("This export's part file is not open.")
    nbytes = len(data) if isinstance(data, bytes) else int(data.nbytes)
    if not nbytes:
        return 0
    try:
        fh.write(data if isinstance(data, bytes) else memoryview(np.ascontiguousarray(data)))
    except OSError as exc:
        raise _write_error(state.spec, exc) from None
    state.bytes_written += nbytes
    _space_check(state)
    return nbytes


# ---------------------------------------------------------------------------------- results
def export_progress(state: ExportState, *, now: float) -> DataExportProgress | None:
    """A progress record when :data:`EXPORT_PROGRESS_MS` passed since the last one (or the
    plan), else ``None``; ``now`` is ``time.monotonic()``. Thread: worker."""
    if (now - state.last_progress) * 1e3 < EXPORT_PROGRESS_MS:
        return None
    state.last_progress = now
    return DataExportProgress(
        state.spec.export_id,
        min(state.rows_done, state.rows_total),
        state.rows_total,
        state.bytes_written,
    )


def finish_export(state: ExportState) -> DataExportDone:
    """After the sync step: close the part file and ``os.replace`` it onto the target (a
    target that existed is replaced only now). Raises 5.3's write error when that fails (the
    part file is then deleted by :func:`abort_export`). Thread: worker."""
    if state.phase != "done":
        raise TinyH5Error("This export has not finished writing.")
    fh = state.fh
    if fh is not None:
        try:
            fh.close()
        except OSError as exc:
            raise _write_error(state.spec, exc) from None
        state.fh = None
    try:
        os.replace(state.spec.part_path, state.spec.out_path)
    except OSError as exc:
        raise _write_error(state.spec, exc) from None
    state.finished = True
    _release(state)
    state.closed = True
    return DataExportDone(
        state.spec.export_id,
        state.spec.out_path,
        state.rows_total,
        state.bytes_written,
        (time.monotonic() - state.started) * 1e3,
        tuple(dict.fromkeys(state.warnings)),
    )


def _release(state: ExportState) -> None:
    if state.band is not None:
        state.band.release()
        state.band = None
    if state.text_lease is not None:
        state.text_lease.release()
    state.slabs = None
    state.slab_stack.clear()


def abort_export(state: ExportState) -> None:
    """Close the part file and delete it (unless the export finished), release every lease.
    Idempotent; never raises for a part file that is already gone. Thread: worker."""
    _release(state)
    fh = state.fh
    state.fh = None
    if fh is not None:
        try:
            fh.close()
        except OSError:
            log.debug("closing the part file %s failed", state.spec.part_path, exc_info=True)
    if not state.finished and not state.closed:
        try:
            os.unlink(state.spec.part_path)
        except FileNotFoundError:
            pass
        except OSError:
            log.warning("the part file %s could not be deleted", state.spec.part_path)
    state.closed = True


def job_export_cleanup(ctx: IoContext, token: CancelToken, *, part_path: str) -> bool:
    """I/O thread: delete the part file of an export whose worker died (3.6 #5): ``True`` when
    it existed and was deleted, ``False`` when it was not there. Only a path ending with
    :data:`EXPORT_PART_SUFFIX` is touched (``ValueError`` otherwise); another OS error is a
    :class:`TinyH5Error` with the OS text."""
    del ctx, token
    if not part_path.endswith(EXPORT_PART_SUFFIX):
        raise ValueError(f"{part_path!r} is not an export part file")
    try:
        os.unlink(part_path)
    except FileNotFoundError:
        return False
    except OSError as exc:
        reason = exc.strerror or str(exc)
        raise TinyH5Error(
            f"Could not delete '{_name(part_path)}': {reason}.", detail=describe_exception(exc)
        ) from None
    return True
