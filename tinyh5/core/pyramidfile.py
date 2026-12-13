"""The plot cache file: a column's pyramid levels and statistics on disk (contract 4.1.3).

Pure module (rule R14): it imports the standard library, NumPy and the other pure plot modules
(:mod:`tinyh5.core.decimate`, :mod:`tinyh5.core.stats`) besides ``tinyh5.core.errors`` and
``tinyh5.core.util``, and never memory-maps a file.

**Layout** (all integers little-endian) [SC18]:

* bytes 0-7 :data:`MAGIC`; 8-11 :data:`FORMAT_VERSION` (uint32); 12-15 the header region's
  size ``H`` (uint32, a multiple of :data:`ALIGN`, at least :data:`HEADER_BYTES`); 16-19 the
  length of the JSON header (uint32);
* the JSON header (ASCII, strict JSON: no NaN or Infinity) from byte 20, zero-padded to ``H``.
  It holds the :class:`PyramidHeader` fields: the cache key, ``n``, the aggregation dtype, every
  level's array table, the column's statistics, the X sortedness, ``complete`` and the creation
  time. ``H`` is :data:`HEADER_BYTES` unless the key is long (a 5,044-character dataset path);
  the writer sizes it once, with room for the statistics it writes at the end;
* the levels in increasing order, each as seven struct-of-arrays columns ``vmin``, ``vmax``,
  ``first``, ``last`` (the aggregation dtype) and ``imin_off``, ``imax_off``, ``nbad``
  (:func:`~tinyh5.core.decimate.offset_dtype` of the level), little-endian, every array starting
  at a multiple of :data:`ALIGN`; the file ends at the last array rounded up to :data:`ALIGN`
  (:func:`layout`).

**Positioned I/O only** (rule 31) [SC19]: ``os.pread``/``os.pwrite`` where they exist, else
``os.lseek`` + ``os.read``/``os.write`` on a descriptor that only one thread uses; never
``mmap`` (touching 208 MB of a mapped level raised RSS from 32 to 242 MB). Every ``os.open``
passes ``getattr(os, "O_BINARY", 0)``: without it Windows opens in text mode, which translates
CR/LF and stops reading at 0x1A. Reads go into freshly allocated arrays in pieces of at most
1 MiB, so a read costs the arrays it returns plus one piece.

**Writing** (3.9): :class:`PyramidWriter` creates the temporary file
(``PlotCache.temp_path``, created exclusively, sized at once) with a header that says
``complete: false``, writes the deltas of the levels it holds at their positions as a scan
emits them, and :meth:`PyramidWriter.finish` writes the final header, ``fsync``\\ s and closes
the descriptor; ``PlotCache.commit`` then renames the closed file (a file cannot be renamed
while open on Windows). Any ``OSError`` propagates: the caller aborts the writer and the scan
goes on without a cache file.

**Reading**: :class:`PyramidReader` checks the magic, the version, the header length, the
header's structure, ``complete``, that every array is exactly where :func:`layout` puts it and
that the file has exactly the layout's size (a truncated file, an array beyond the end);
anything else raises :class:`CacheFileError`, never shown to the user: the entry is deleted
and the column scanned again. A file that does not exist raises :class:`FileNotFoundError`.

Threads: a writer or reader is used by one thread at a time (the worker writes, the I/O thread
reads). Neither creates a QObject; a writer or reader that is dropped without
:meth:`PyramidWriter.abort` / :meth:`PyramidReader.close` closes its descriptor when it is
collected (and an unfinished writer removes its temporary file).
"""

from __future__ import annotations

import contextlib
import errno
import json
import math
import operator
import os
import stat
import struct
import time
import weakref
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import TracebackType
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from tinyh5.core import decimate
from tinyh5.core.errors import TinyH5Error
from tinyh5.core.stats import ColumnStats
from tinyh5.core.util import KiB, MiB

__all__ = [
    "ALIGN",
    "FORMAT_VERSION",
    "HEADER_BYTES",
    "MAGIC",
    "ArrayEntry",
    "CacheFileError",
    "LevelEntry",
    "PyramidHeader",
    "PyramidReader",
    "PyramidWriter",
    "layout",
]

MAGIC: Final = b"TH5PYR02"
FORMAT_VERSION: Final = 2
HEADER_BYTES: Final = 4096  # header padded to this
ALIGN: Final = 4096  # every array starts at a multiple of this

#: The binary prefix: magic, version, header region bytes, JSON length.
_PREFIX: Final = struct.Struct("<8sIII")
#: Largest header region either side accepts (a damaged length field never allocates more).
_HEADER_MAX: Final = 1 * MiB
#: Header room the writer keeps for what :meth:`PyramidWriter.finish` adds: the statistics
#: (11 numbers, about 450 bytes at most for 64-bit columns) and the sortedness (about 60).
_FINISH_RESERVE: Final = 2 * KiB
#: Bytes per positioned read call: a read's transient copy stays this small.
_READ_PIECE: Final = 1 * MiB
#: Bytes per positioned write call (macOS refuses writes above INT_MAX bytes).
_WRITE_PIECE: Final = 1 << 30
#: The seven arrays of a level, in file order; the first four hold values.
_ARRAYS: Final = ("vmin", "vmax", "first", "last", "imin_off", "imax_off", "nbad")
_VALUE_ARRAYS: Final = frozenset(_ARRAYS[:4])
_SORTEDNESS: Final = frozenset({"increasing", "decreasing", "constant", "no"})
_MONOTONIC_SORTED: Final = "sorted"
_MONOTONIC_BREAK: Final = "first_break_row"

# Positioned I/O where the platform has it (os.pread / os.pwrite are "Availability: Unix");
# tests turn these off to run the lseek + read / write fallback that Windows uses.
_HAS_PREAD = hasattr(os, "pread")
_HAS_PWRITE = hasattr(os, "pwrite")


class CacheFileError(TinyH5Error):
    """A plot cache file that cannot be used (bad magic or version, a damaged or truncated
    header or array table, ``complete`` false, a failed read). Never shown: the caller deletes
    the entry and the column is scanned again (3.9)."""

    def __init__(self, path: str, reason: str) -> None:
        name = os.path.basename(path) or path
        super().__init__(
            f"The plot cache file {name} cannot be used: {reason}.", detail=f"{path}: {reason}"
        )
        self.path = path
        self.reason = reason


@dataclass(frozen=True, slots=True)
class ArrayEntry:
    """One array of a level: where it starts, its little-endian dtype and its length."""

    name: str  # "vmin", "vmax", "first", "last", "imin_off", "imax_off", "nbad"
    offset: int
    dtype: str  # little-endian dtype string, e.g. "<f8", "<u2" ("|u1" for one byte)
    count: int


@dataclass(frozen=True, slots=True)
class LevelEntry:
    """One level of the file: ``count`` records in seven arrays (:data:`_ARRAYS` order)."""

    level: int
    count: int
    arrays: tuple[ArrayEntry, ...]


@dataclass(frozen=True, slots=True)
class PyramidHeader:
    """The parsed JSON header of a cache file (any thread; plain values only)."""

    key: Mapping[str, object]  # CacheKey fields (plot_cache) for verification
    n: int
    dtype: str  # agg dtype (little-endian dtype string)
    levels: tuple[LevelEntry, ...]
    stats: Mapping[str, object] | None  # ColumnStats.as_json()
    monotonic: Mapping[str, object] | None  # {"sorted": ..., "first_break_row": ...}
    complete: bool
    created_ns: int

    @property
    def finest(self) -> int:
        """The finest level the file holds."""
        return min(entry.level for entry in self.levels)


# ------------------------------------------------------------------------------ helpers
def _align(n: int) -> int:
    return -(-n // ALIGN) * ALIGN


def _le(dtype: np.dtype[Any]) -> np.dtype[Any]:
    """``dtype`` in little-endian byte order (one-byte types are unchanged: ``|u1``)."""
    return np.dtype(dtype).newbyteorder("<")


def _count(value: object, what: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{what} must be an integer, not {value!r:.40}")
    number = operator.index(value)
    if number < 0:
        raise ValueError(f"{what} must be at least 0, not {number}")
    return int(number)


def _agg(dtype: np.dtype[Any] | str) -> np.dtype[Any]:
    """The aggregation dtype of ``dtype`` (``ValueError`` when values of it cannot be plotted)."""
    return decimate.agg_dtype(np.dtype(dtype))


def _file_levels(n: int, levels: Sequence[int]) -> tuple[int, ...]:
    """``levels`` sorted, each a level of an ``n``-row column (1 .. top_level(n)), no repeats."""
    if isinstance(levels, (str, bytes)):
        raise TypeError("levels must be a sequence of level numbers")
    out = sorted(_count(level, "a level") for level in levels)
    if not out:
        raise ValueError("a cache file holds at least one level")
    top = decimate.top_level(n)
    if out[0] < 1 or out[-1] > top:
        raise ValueError(f"levels of a {n:,}-row column are 1..{top}, not {out}")
    if len(set(out)) != len(out):
        raise ValueError(f"levels repeat: {out}")
    return tuple(out)


def layout(
    n: int,
    dtype: np.dtype[Any],
    levels: Sequence[int],
    *,
    header_bytes: int = HEADER_BYTES,
) -> tuple[tuple[LevelEntry, ...], int]:
    """The array table of a file holding ``levels`` of an ``n``-row column of ``dtype`` (its
    aggregation dtype is stored), and the file size: the header region of ``header_bytes``
    (:data:`HEADER_BYTES`, or more for a long key), then every array at the next multiple of
    :data:`ALIGN`, the file ending at the last array rounded up to :data:`ALIGN`."""
    n = _count(n, "n")
    header_bytes = _count(header_bytes, "header_bytes")
    if header_bytes < HEADER_BYTES or header_bytes % ALIGN:
        raise ValueError(f"the header region is a multiple of {ALIGN} bytes, not {header_bytes}")
    value_dtype = _le(_agg(dtype))
    offset = header_bytes
    entries: list[LevelEntry] = []
    for level in _file_levels(n, levels):
        count = decimate.level_count(n, level)
        offset_dtype = _le(decimate.offset_dtype(level))
        arrays: list[ArrayEntry] = []
        for name in _ARRAYS:
            dt = value_dtype if name in _VALUE_ARRAYS else offset_dtype
            offset = _align(offset)
            arrays.append(ArrayEntry(name, offset, dt.str, count))
            offset += count * dt.itemsize
        entries.append(LevelEntry(level, count, tuple(arrays)))
    return tuple(entries), _align(offset)


def _json_bytes(doc: object) -> bytes:
    """Strict, compact, ASCII JSON (lone surrogates of a file name become ``\\udcXX``)."""
    return json.dumps(doc, ensure_ascii=True, allow_nan=False, separators=(",", ":")).encode(
        "ascii"
    )


def _header_doc(
    key: Mapping[str, object],
    n: int,
    dtype: str,
    entries: Sequence[LevelEntry],
    *,
    stats: Mapping[str, object] | None,
    monotonic: Mapping[str, object] | None,
    complete: bool,
    created_ns: int,
) -> bytes:
    levels = [
        [e.level, e.count, [[a.name, a.offset, a.dtype, a.count] for a in e.arrays]]
        for e in entries
    ]
    return _json_bytes(
        {
            "key": dict(key),
            "n": n,
            "dtype": dtype,
            "levels": levels,
            "stats": None if stats is None else dict(stats),
            "monotonic": None if monotonic is None else dict(monotonic),
            "complete": complete,
            "created_ns": created_ns,
        }
    )


def _region(header_bytes: int, doc: bytes) -> bytes:
    """The whole header region: prefix, JSON and zero padding."""
    prefix = _PREFIX.pack(MAGIC, FORMAT_VERSION, header_bytes, len(doc))
    return prefix + doc + bytes(header_bytes - _PREFIX.size - len(doc))


def _plain_key(key: Mapping[str, object]) -> dict[str, object]:
    if not isinstance(key, Mapping):
        raise TypeError(f"the cache key must be a mapping, not {type(key).__name__}")
    out: dict[str, object] = {}
    for name, value in key.items():
        if not isinstance(name, str):
            raise ValueError(f"cache key field names are strings, not {name!r}")
        out[name] = value
    try:
        _json_bytes(out)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"the cache key is not plain JSON: {exc}") from exc
    return out


def _stats_doc(stats: ColumnStats) -> dict[str, object]:
    """``stats.as_json()`` with any non-finite float replaced by ``None`` (strict JSON: a std
    rounded up past DBL_MAX is unknown rather than infinite), checked by ``from_json``."""
    if not isinstance(stats, ColumnStats):
        raise TypeError(f"stats must be ColumnStats, not {type(stats).__name__}")
    doc = stats.as_json()
    for name, value in doc.items():
        if isinstance(value, float) and not math.isfinite(value):
            doc[name] = None
    ColumnStats.from_json(doc)
    return doc


def _monotonic_doc(monotonic: Mapping[str, object]) -> dict[str, object]:
    """The X sortedness as plain JSON: ``"sorted"`` (None or a ``Sortedness``) and
    ``"first_break_row"`` (None or a row) checked, other fields kept if they are plain JSON."""
    if not isinstance(monotonic, Mapping):
        raise TypeError(f"monotonic must be a mapping, not {type(monotonic).__name__}")
    out: dict[str, object] = {}
    for name, value in monotonic.items():
        if not isinstance(name, str):
            raise ValueError(f"monotonic field names are strings, not {name!r}")
        out[name] = value
    _check_monotonic(out)
    brk = out.get(_MONOTONIC_BREAK)
    if brk is not None:
        out[_MONOTONIC_BREAK] = _count(brk, _MONOTONIC_BREAK)
    try:
        _json_bytes(out)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"the sortedness is not plain JSON: {exc}") from exc
    return out


def _check_monotonic(doc: Mapping[str, object]) -> None:
    sorted_ = doc.get(_MONOTONIC_SORTED)
    if sorted_ is not None and sorted_ not in _SORTEDNESS:
        raise ValueError(f"'sorted' is one of {sorted(_SORTEDNESS)} or null, not {sorted_!r}")
    brk = doc.get(_MONOTONIC_BREAK)
    if brk is not None and (
        isinstance(brk, (bool, np.bool_)) or not isinstance(brk, (int, np.integer)) or int(brk) < 0
    ):
        raise ValueError(f"'first_break_row' is a row or null, not {brk!r}")


def _pwrite_all(fd: int, data: memoryview, offset: int) -> None:
    """Writes all of ``data`` at ``offset`` (positioned; short writes continue)."""
    view = data.cast("B") if data.format != "B" else data
    done = 0
    total = len(view)
    while done < total:
        piece = view[done : done + _WRITE_PIECE]
        if _HAS_PWRITE:
            wrote = os.pwrite(fd, piece, offset + done)
        else:
            os.lseek(fd, offset + done, os.SEEK_SET)
            wrote = os.write(fd, piece)
        if wrote <= 0:
            raise OSError(errno.EIO, f"a positioned write at byte {offset + done} wrote nothing")
        done += wrote


def _pread_into(fd: int, out: memoryview, offset: int, path: str) -> None:
    """Fills ``out`` (a writable byte view) from ``offset``, in pieces of :data:`_READ_PIECE`;
    a failed or short read is a :class:`CacheFileError`."""
    done = 0
    total = len(out)
    while done < total:
        want = min(_READ_PIECE, total - done)
        try:
            if _HAS_PREAD:
                data = os.pread(fd, want, offset + done)
            else:
                os.lseek(fd, offset + done, os.SEEK_SET)
                data = os.read(fd, want)
        except OSError as exc:
            raise CacheFileError(path, f"a read at byte {offset + done:,} failed ({exc})") from exc
        if not data:
            raise CacheFileError(path, f"it ends at byte {offset + done:,} (truncated)")
        out[done : done + len(data)] = data
        done += len(data)


def _close_quietly(fd: int) -> None:
    with contextlib.suppress(OSError):
        os.close(fd)


def _abandon(fd: int, path: str) -> None:
    """Finalizer of a writer dropped before finish or abort: close and remove its file."""
    _close_quietly(fd)
    with contextlib.suppress(OSError):
        os.unlink(path)


# ------------------------------------------------------------------------------ writer
class PyramidWriter:
    """Implements plot_scan.LevelSink. Any OSError propagates; the caller aborts (3.9).

    One cache file being written: levels ``levels`` of an ``n``-row column whose values
    aggregate as ``dtype``, identified by ``key`` (``CacheKey.as_json()``). The worker's scan
    passes every level delta it takes to :meth:`write` (deltas of levels the file does not hold
    are ignored), calls :meth:`touch` at each partial, then :meth:`finish` once every level is
    complete; ``PlotCache.commit`` renames :attr:`path`. Used by one thread."""

    def __init__(
        self,
        tmp_path: str,
        n: int,
        dtype: np.dtype[Any],
        levels: Sequence[int],
        key: Mapping[str, object],
    ) -> None:
        """Creates the temporary file exclusively (binary mode), sizes it to the layout and
        writes a header with ``complete: false``. ``OSError`` (an existing name, a read-only
        folder, no space) propagates with nothing left behind; bad arguments raise
        ``ValueError`` or ``TypeError``."""
        self._path = os.fspath(tmp_path)
        self._n = _count(n, "n")
        self._dtype = _agg(dtype)
        self._dtype_text = _le(self._dtype).str
        self._key = _plain_key(key)
        self._created_ns = time.time_ns()
        levels_held = _file_levels(self._n, levels)
        header_bytes = HEADER_BYTES
        while True:  # the header region grows (in ALIGN steps) only for long keys
            entries, size = layout(self._n, self._dtype, levels_held, header_bytes=header_bytes)
            draft = self._doc(entries, None, None, complete=False)
            need = _align(_PREFIX.size + len(draft) + _FINISH_RESERVE)
            if need <= header_bytes:
                break
            header_bytes = need
        if header_bytes > _HEADER_MAX:
            raise ValueError(f"the cache key needs a {header_bytes:,}-byte header")
        self._header_bytes = header_bytes
        self._entries = entries
        self._by_level = {entry.level: entry for entry in entries}
        self._filled = dict.fromkeys(levels_held, 0)
        self._size = size
        fd = os.open(
            self._path,
            os.O_RDWR | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0),
            0o600,
        )
        try:
            os.ftruncate(fd, size)
            _pwrite_all(fd, memoryview(_region(header_bytes, draft)), 0)
        except BaseException:
            _abandon(fd, self._path)
            raise
        self._fd = fd
        self._finalizer = weakref.finalize(self, _abandon, fd, self._path)
        self._state = "open"  # "open" -> "finished" | "aborted"

    def _doc(
        self,
        entries: Sequence[LevelEntry],
        stats: Mapping[str, object] | None,
        monotonic: Mapping[str, object] | None,
        *,
        complete: bool,
    ) -> bytes:
        return _header_doc(
            self._key,
            self._n,
            self._dtype_text,
            entries,
            stats=stats,
            monotonic=monotonic,
            complete=complete,
            created_ns=self._created_ns,
        )

    @property
    def path(self) -> str:
        """The temporary file; PlotCache.commit renames it."""
        return self._path

    @property
    def nbytes(self) -> int:
        """The file's size (header region and every level)."""
        return self._size

    @property
    def levels(self) -> tuple[int, ...]:
        """The levels the file holds, finest first."""
        return tuple(self._by_level)

    def _require_open(self, what: str) -> None:
        if self._state != "open":
            raise ValueError(f"cannot {what}: the cache file writer is {self._state}")

    def write(self, delta: decimate.PyramidLevel) -> None:
        """Positioned writes of ``delta``'s records. Deltas of a level arrive in order
        (``delta.j0`` equals the records written so far, else ``ValueError``); deltas of levels
        the file does not hold are ignored."""
        self._require_open("write")
        if delta.n != self._n:
            raise ValueError(f"a delta of a {delta.n:,}-row column, not {self._n:,} rows")
        entry = self._by_level.get(delta.level)
        if entry is None:
            return
        filled = self._filled[delta.level]
        if delta.j0 != filled:
            raise ValueError(
                f"a level-{delta.level} delta from record {delta.j0} cannot follow {filled} records"
            )
        count = delta.count
        if count == 0:
            return
        arrays: list[NDArray[Any]] = []
        for spec in entry.arrays:
            arr = getattr(delta, spec.name)
            want = np.dtype(spec.dtype)
            if _le(arr.dtype) != want:
                raise ValueError(f"field {spec.name} is {arr.dtype}, the file holds {spec.dtype}")
            arrays.append(np.ascontiguousarray(arr, dtype=want))
        for spec, data in zip(entry.arrays, arrays, strict=True):
            start = spec.offset + delta.j0 * data.dtype.itemsize
            _pwrite_all(self._fd, memoryview(data.view(np.uint8)), start)
        self._filled[delta.level] = filled + count

    def touch(self) -> None:
        """Sets the file's mtime to now (liveness for other instances' ``clear``, 3.9); a
        vanished file raises ``FileNotFoundError``. Nothing once finished or aborted."""
        if self._state == "open":
            os.utime(self._path)

    def finish(self, stats: ColumnStats, monotonic: Mapping[str, object]) -> None:
        """Writes the final header (``complete: true``, ``stats``, ``monotonic``), ``fsync``\\ s
        and closes the descriptor. Every level must be complete (``ValueError`` otherwise).
        ``monotonic`` is ``{"sorted": Sortedness | None, "first_break_row": int | None}``."""
        self._require_open("finish")
        missing = [
            f"level {e.level}: {self._filled[e.level]} of {e.count} records"
            for e in self._entries
            if self._filled[e.level] != e.count
        ]
        if missing:
            raise ValueError(f"the cache file is not complete ({'; '.join(missing)})")
        doc = self._doc(self._entries, _stats_doc(stats), _monotonic_doc(monotonic), complete=True)
        if _PREFIX.size + len(doc) > self._header_bytes:
            raise ValueError(
                f"the final header ({len(doc):,} bytes) does not fit its "
                f"{self._header_bytes:,}-byte region"
            )
        _pwrite_all(self._fd, memoryview(_region(self._header_bytes, doc)), 0)
        os.fsync(self._fd)
        self._state = "finished"
        self._close()

    def _close(self) -> None:
        fd, self._fd = self._fd, -1
        if fd >= 0:
            self._finalizer.detach()
            os.close(fd)

    def abort(self) -> None:
        """Closes the descriptor and removes the temporary file; idempotent; never raises
        (after a commit the temporary name no longer exists and nothing is removed)."""
        if self._state == "aborted":
            return
        self._state = "aborted"
        with contextlib.suppress(OSError):
            self._close()
        with contextlib.suppress(OSError):
            os.unlink(self._path)


# ------------------------------------------------------------------------------ reader
def _need(cond: bool, path: str, reason: str) -> None:
    if not cond:
        raise CacheFileError(path, reason)


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _value_dtype(text: object, path: str) -> np.dtype[Any]:
    """The header's aggregation dtype: a little-endian (or one-byte) int, uint or float that
    is its own aggregation dtype; nothing else (never an object dtype) is read."""
    _need(isinstance(text, str), path, "the header's dtype is not a string")
    try:
        dt = np.dtype(str(text))
    except (TypeError, ValueError):
        raise CacheFileError(path, f"the header's dtype {text!r} is not a dtype") from None
    _need(
        dt.kind in "fiu" and dt.fields is None and dt.subdtype is None and dt.byteorder != ">",
        path,
        f"the header's dtype {text!r} is not a little-endian number",
    )
    native = dt.newbyteorder("=")
    try:
        ok = decimate.agg_dtype(native) == native
    except ValueError:
        ok = False
    _need(ok, path, f"the header's dtype {text!r} is not an aggregation dtype")
    return dt


def _level_entries(doc: object, path: str) -> tuple[LevelEntry, ...]:
    if not isinstance(doc, list) or not doc:
        raise CacheFileError(path, "the header lists no levels")
    entries: list[LevelEntry] = []
    for item in doc:
        _need(
            isinstance(item, list)
            and len(item) == 3
            and _is_int(item[0])
            and _is_int(item[1])
            and isinstance(item[2], list),
            path,
            f"a level entry of the header is malformed: {item!r:.120}",
        )
        arrays: list[ArrayEntry] = []
        for arr in item[2]:
            _need(
                isinstance(arr, list)
                and len(arr) == 4
                and isinstance(arr[0], str)
                and _is_int(arr[1])
                and isinstance(arr[2], str)
                and _is_int(arr[3]),
                path,
                f"an array entry of the header is malformed: {arr!r:.120}",
            )
            arrays.append(ArrayEntry(arr[0], arr[1], arr[2], arr[3]))
        entries.append(LevelEntry(item[0], item[1], tuple(arrays)))
    return tuple(entries)


def _parse_header(doc: object, path: str) -> PyramidHeader:
    """The :class:`PyramidHeader` of a decoded JSON document (structure checked)."""
    if not isinstance(doc, dict):
        raise CacheFileError(path, "the header is not a JSON object")
    names = ("key", "n", "dtype", "levels", "stats", "monotonic", "complete", "created_ns")
    missing = [name for name in names if name not in doc]
    _need(not missing, path, f"the header lacks {', '.join(missing)}")
    key = doc["key"]
    _need(
        isinstance(key, dict) and all(isinstance(k, str) for k in key),
        path,
        "the header's key is not an object",
    )
    n = doc["n"]
    _need(_is_int(n) and n >= 0, path, f"the header's row count {n!r:.40} is not a count")
    dtype = _value_dtype(doc["dtype"], path)
    levels = _level_entries(doc["levels"], path)
    stats = doc["stats"]
    if stats is not None:
        _need(isinstance(stats, dict), path, "the header's statistics are not an object")
        try:
            ColumnStats.from_json(stats)
        except (TypeError, ValueError) as exc:
            raise CacheFileError(path, f"the header's statistics are damaged ({exc})") from None
    monotonic = doc["monotonic"]
    if monotonic is not None:
        _need(isinstance(monotonic, dict), path, "the header's sortedness is not an object")
        try:
            _check_monotonic(monotonic)
        except ValueError as exc:
            raise CacheFileError(path, f"the header's sortedness is damaged ({exc})") from None
    complete = doc["complete"]
    _need(isinstance(complete, bool), path, "the header's 'complete' is not a bool")
    created = doc["created_ns"]
    _need(_is_int(created), path, "the header's creation time is not an integer")
    return PyramidHeader(
        key=key,
        n=n,
        dtype=dtype.str,
        levels=levels,
        stats=stats,
        monotonic=monotonic,
        complete=complete,
        created_ns=created,
    )


def _reject_constant(name: str) -> object:
    raise ValueError(f"the JSON header holds {name}")


def _read_header(fd: int, path: str) -> tuple[PyramidHeader, int]:
    """The checked header of an open cache file and the file's size."""
    try:
        st = os.fstat(fd)
    except OSError as exc:
        raise CacheFileError(path, f"it cannot be examined ({exc})") from exc
    _need(stat.S_ISREG(st.st_mode), path, "it is not a regular file")
    size = int(st.st_size)
    _need(size >= HEADER_BYTES, path, f"it has {size:,} bytes, less than a header (truncated)")
    head = bytearray(HEADER_BYTES)
    _pread_into(fd, memoryview(head), 0, path)
    magic, version, header_bytes, doc_len = _PREFIX.unpack_from(head)
    _need(magic == MAGIC, path, f"its magic is {bytes(magic)!r}, not {MAGIC!r}")
    _need(version == FORMAT_VERSION, path, f"it has format version {version}, not {FORMAT_VERSION}")
    _need(
        HEADER_BYTES <= header_bytes <= min(size, _HEADER_MAX) and header_bytes % ALIGN == 0,
        path,
        f"its header length {header_bytes:,} is not valid for a {size:,}-byte file",
    )
    _need(
        2 <= doc_len <= header_bytes - _PREFIX.size,
        path,
        f"its JSON length {doc_len:,} does not fit the {header_bytes:,}-byte header",
    )
    if header_bytes > HEADER_BYTES:
        rest = bytearray(header_bytes - HEADER_BYTES)
        _pread_into(fd, memoryview(rest), HEADER_BYTES, path)
        head += rest
    raw = bytes(head[_PREFIX.size : _PREFIX.size + doc_len])
    try:
        doc = json.loads(raw.decode("ascii"), parse_constant=_reject_constant)
    except (UnicodeDecodeError, ValueError, RecursionError) as exc:
        raise CacheFileError(path, f"its JSON header is damaged ({exc})") from None
    header = _parse_header(doc, path)
    _need(header.complete, path, "it is not complete (its writer never finished)")
    try:
        expected, expected_size = layout(
            header.n,
            np.dtype(header.dtype),
            [entry.level for entry in header.levels],
            header_bytes=header_bytes,
        )
    except (TypeError, ValueError) as exc:
        raise CacheFileError(path, f"its levels are not valid ({exc})") from None
    _need(
        expected == header.levels,
        path,
        "its array table does not match the layout of its levels",
    )
    _need(
        size >= expected_size,
        path,
        f"its arrays end at byte {expected_size:,} beyond the end of the {size:,}-byte file "
        "(truncated)",
    )
    _need(size == expected_size, path, f"it has {size:,} bytes, the layout {expected_size:,}")
    return header, size


class PyramidReader:
    """An open, checked cache file (the I/O thread; one thread at a time: the lseek fallback
    shares the descriptor's position)."""

    def __init__(self, path: str) -> None:
        """Opens and parses ``path``: ``FileNotFoundError`` when it does not exist,
        :class:`CacheFileError` for any other problem (see the module docstring)."""
        self._path = os.fspath(path)
        try:
            fd = os.open(self._path, os.O_RDONLY | getattr(os, "O_BINARY", 0))
        except FileNotFoundError:
            raise
        except OSError as exc:
            raise CacheFileError(self._path, f"it cannot be opened ({exc})") from exc
        try:
            self.header, self._size = _read_header(fd, self._path)
        except BaseException:
            _close_quietly(fd)
            raise
        self._fd = fd
        self._finalizer = weakref.finalize(self, _close_quietly, fd)
        self._by_level = {entry.level: entry for entry in self.header.levels}

    @property
    def path(self) -> str:
        return self._path

    @property
    def closed(self) -> bool:
        return self._fd < 0

    def read_level(self, level: int, j0: int, j1: int) -> decimate.PyramidLevel:
        """Records ``j0 .. j1 - 1`` of ``level`` in fresh, owned, writeable native arrays
        (:meth:`~tinyh5.core.decimate.LevelBuffer.fill_all` adopts them without a copy). A
        level the file does not hold or a range outside it is a ``ValueError``; a failed read a
        :class:`CacheFileError`."""
        if self._fd < 0:
            raise ValueError("the pyramid reader is closed")
        entry = self._by_level.get(level)
        if entry is None:
            held = ", ".join(str(lv) for lv in self._by_level)
            raise ValueError(f"the cache file holds levels {held}, not {level}")
        j0 = operator.index(j0)
        j1 = operator.index(j1)
        if not 0 <= j0 <= j1 <= entry.count:
            raise ValueError(
                f"records {j0}..{j1} are outside 0..{entry.count} of level {entry.level}"
            )
        count = j1 - j0
        arrays: list[NDArray[Any]] = []
        for spec in entry.arrays:
            dt = np.dtype(spec.dtype)
            out = np.empty(count, dtype=dt)
            if count:
                _pread_into(
                    self._fd,
                    memoryview(out.view(np.uint8)),
                    spec.offset + j0 * dt.itemsize,
                    self._path,
                )
            if not dt.isnative:
                out = out.astype(dt.newbyteorder("="))
            arrays.append(out)
        return decimate.PyramidLevel(level, self.header.n, j0, *arrays)

    def close(self) -> None:
        """Closes the descriptor; idempotent."""
        fd, self._fd = self._fd, -1
        if fd >= 0:
            self._finalizer.detach()
            _close_quietly(fd)

    def __enter__(self) -> PyramidReader:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()
