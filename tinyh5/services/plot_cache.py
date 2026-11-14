"""The plot's disk cache of pyramids and statistics (contract 3.9, 4.2.5). Qt-free.

One cache file (:mod:`tinyh5.core.pyramidfile`) per column version lives in
``AppPaths.cache_dir / "pyramids"`` under a content-addressed name
``"<16 hex>-<24 hex>.pyr"`` (:meth:`CacheKey.name`): the first part hashes (file path, dataset,
column), so every version of one column shares it, and the second part hashes the whole key
(format version, path, size, mtime, dataset, column, dtype, shape) [SC20].

* **LRU by mtime**: a hit touches the file's mtime (``os.utime``); atime is unreliable
  (``noatime``/``relatime``). Eviction deletes the oldest files until the committed files fit
  the cap.
* **Temporary files** are ``"<name>.tmp.<pid>.<8 hex>"`` next to the final name
  (:meth:`PlotCache.temp_path`). Their liveness is judged by mtime only, never by signalling a
  pid (``os.kill(pid, 0)`` terminates the process on Windows): the writer touches its file at
  each partial, :meth:`PlotCache.clear` keeps temporaries modified within :data:`TEMP_LIVE_S`,
  :meth:`PlotCache.cleanup_temps` removes those older than :data:`TEMP_MAX_AGE_S` or every
  temporary of a worker that crashed or was ended.
* **No index and no lock across processes**: every method works on the folder as it finds it,
  and files that another TinyH5 instance removes or replaces meanwhile are skipped (3 processes
  x 300 random operations: 0 errors, 0 invalid files [SC20]). ``PermissionError`` (Windows: a
  file open in another instance) skips that file.
* **Failures never fail a plot**: except :meth:`PlotCache.temp_path` (the caller aborts its
  writer), no method raises ``OSError``; failures are logged at WARNING and reported as
  ``None`` / ``False`` / ``0``.

Only files whose names match the two patterns above are ever counted, renamed or deleted.
Measured on 400 entries [SC20]: folder scan 0.96 ms, lookup with touch 0.013 ms, evicting 300
17.9 ms, clearing 100 5.7 ms.

Threads: any. A :class:`PlotCache` holds no state but its folder, cap and free-space floor; the
I/O thread looks up, decides and clears, the worker commits and evicts.
"""

from __future__ import annotations

import hashlib
import json
import logging
import operator
import os
import re
import secrets
import shutil
import stat
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np

from tinyh5.core.pyramidfile import FORMAT_VERSION
from tinyh5.core.util import GiB

__all__ = [
    "CACHE_CAP_DEFAULT",
    "CACHE_MIN_FREE_BYTES",
    "CACHE_MIN_SCAN_S",
    "CACHE_SUBDIR",
    "ENTRY_SUFFIX",
    "TEMP_LIVE_S",
    "TEMP_MAX_AGE_S",
    "CacheKey",
    "PlotCache",
]

log = logging.getLogger(__name__)

CACHE_SUBDIR: Final = "pyramids"
CACHE_CAP_DEFAULT: Final = 1 * GiB  # product decision (7 #11)
CACHE_MIN_FREE_BYTES: Final = 2 * GiB  # product decision (7 #11)
CACHE_MIN_SCAN_S: Final = 1.0  # [SC rec]
TEMP_MAX_AGE_S: Final = 3_600.0  # [SC rec]
TEMP_LIVE_S: Final = 60.0  # a temporary modified this recently belongs to a live writer (3.9)

#: The extension of a committed cache file.
ENTRY_SUFFIX: Final = ".pyr"
_PREFIX_HEX: Final = 16
_KEY_HEX: Final = 24
_ENTRY_RE: Final = re.compile(r"[0-9a-f]{16}-[0-9a-f]{24}\.pyr")
_TEMP_RE: Final = re.compile(r"[0-9a-f]{16}-[0-9a-f]{24}\.pyr\.tmp\.([0-9]+)\.[0-9a-f]{8}")
_KEY_FIELDS: Final = ("path", "size", "mtime_ns", "dataset", "column", "dtype", "shape")


def _digest(parts: list[object]) -> str:
    """SHA-256 of ``parts`` as compact ASCII JSON (stable across processes and platforms;
    lone surrogates of undecodable file names are escaped, never an encoding error)."""
    text = json.dumps(parts, ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("ascii")).hexdigest()


def _int(value: object, what: str, *, minimum: int | None = None) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{what} must be an integer, not {value!r}")
    number = operator.index(value)
    if minimum is not None and number < minimum:
        raise ValueError(f"{what} must be at least {minimum}, not {number}")
    return int(number)


def _text(value: object, what: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{what} must be a string, not {value!r}")
    return value


@dataclass(frozen=True, slots=True)
class CacheKey:
    """What a cache file is valid for: the HDF5 file (absolute normalised path, size and mtime
    from the handle the I/O thread holds), the dataset, the column (``ColumnRef.cache_column()``:
    member path, axis, fixed indices, complex part), the aggregation dtype and the dataset's
    shape. ``path`` is normalised (``os.path.normpath``, absolute only), ``dtype`` (an integer or
    float aggregation dtype, ``plot_axes.agg_dtype_for``) written as NumPy's dtype string
    (``"float64"`` becomes ``"<f8"``) and the numbers are Python ints; anything else is a
    ``ValueError``."""

    path: str
    size: int
    mtime_ns: int
    dataset: str
    column: str
    dtype: str
    shape: tuple[int, ...]

    def __post_init__(self) -> None:
        path = _text(self.path, "path")
        if not os.path.isabs(path):
            raise ValueError(f"a cache key names an absolute file path, not {path!r}")
        try:
            agg = np.dtype(_text(self.dtype, "dtype"))
        except TypeError as exc:
            raise ValueError(f"dtype {self.dtype!r} is not a NumPy dtype") from exc
        if agg.kind not in "iuf" or agg.fields is not None or agg.subdtype is not None:
            raise ValueError(f"dtype {self.dtype!r} is not an aggregation dtype (int, uint, float)")
        dtype = agg.str
        given: object = self.shape
        if isinstance(given, (str, bytes)) or not isinstance(given, (tuple, list)):
            raise ValueError(f"shape must be a tuple of lengths, not {given!r}")
        shape = tuple(_int(s, "a shape entry", minimum=0) for s in given)
        object.__setattr__(self, "path", os.path.normpath(path))
        object.__setattr__(self, "size", _int(self.size, "size", minimum=0))
        object.__setattr__(self, "mtime_ns", _int(self.mtime_ns, "mtime_ns"))
        object.__setattr__(self, "dataset", _text(self.dataset, "dataset"))
        object.__setattr__(self, "column", _text(self.column, "column"))
        object.__setattr__(self, "dtype", dtype)
        object.__setattr__(self, "shape", shape)

    def name(self) -> str:
        """``f"{sha256(path, dataset, column)[:16]}-{sha256(FORMAT_VERSION, path, size,
        mtime_ns, dataset, column, dtype, shape)[:24]}.pyr"`` (3.9)."""
        who = _digest([self.path, self.dataset, self.column])[:_PREFIX_HEX]
        full = _digest(
            [
                FORMAT_VERSION,
                self.path,
                self.size,
                self.mtime_ns,
                self.dataset,
                self.column,
                self.dtype,
                list(self.shape),
            ]
        )[:_KEY_HEX]
        return f"{who}-{full}{ENTRY_SUFFIX}"

    def prefix(self) -> str:
        """The first 16 hex characters: the same for every version of one column."""
        return self.name()[:_PREFIX_HEX]

    def as_json(self) -> dict[str, object]:
        """Plain JSON values (the ``shape`` as a list); the cache file's header stores them."""
        return {
            "path": self.path,
            "size": self.size,
            "mtime_ns": self.mtime_ns,
            "dataset": self.dataset,
            "column": self.column,
            "dtype": self.dtype,
            "shape": list(self.shape),
        }

    @staticmethod
    def from_json(d: Mapping[str, object]) -> CacheKey:
        """The inverse of :meth:`as_json` (``ScanSpec.cache_key``, a header's key);
        ``ValueError`` for a missing field or a value of the wrong type."""
        if not isinstance(d, Mapping):
            raise ValueError(f"a cache key must be a mapping, not {type(d).__name__}")
        missing = [name for name in _KEY_FIELDS if name not in d]
        if missing:
            raise ValueError(f"the cache key lacks {', '.join(missing)}")
        shape = d["shape"]
        if isinstance(shape, (str, bytes)) or not isinstance(shape, (list, tuple)):
            raise ValueError(f"shape must be a list of lengths, not {shape!r}")
        return CacheKey(
            path=_text(d["path"], "path"),
            size=_int(d["size"], "size", minimum=0),
            mtime_ns=_int(d["mtime_ns"], "mtime_ns"),
            dataset=_text(d["dataset"], "dataset"),
            column=_text(d["column"], "column"),
            dtype=_text(d["dtype"], "dtype"),
            shape=tuple(_int(s, "a shape entry", minimum=0) for s in shape),
        )


@dataclass(frozen=True, slots=True)
class _File:
    """A cache file found in the folder: a committed entry or a temporary (with its pid)."""

    name: str
    path: str
    size: int
    mtime: float
    pid: int | None  # temporaries only


def _is_file(path: Path) -> bool:
    try:
        return stat.S_ISREG(os.stat(path).st_mode)
    except OSError:
        return False


class PlotCache:
    """Any thread; every method tolerates files that vanish (another instance) and, except
    temp_path, never raises OSError: failures are logged at WARNING and reported as
    None / False / 0."""

    root: Path
    cap: int
    min_free: int

    def __init__(
        self, root: Path, cap: int = CACHE_CAP_DEFAULT, *, min_free: int = CACHE_MIN_FREE_BYTES
    ) -> None:
        """Touches nothing on disk (the folder is created by :meth:`temp_path`). ``cap`` 0
        means no disk cache (:meth:`can_store` is always false)."""
        self.root = Path(root)
        self.cap = _int(cap, "cap", minimum=0)
        self.min_free = _int(min_free, "min_free", minimum=0)

    def per_file_max(self) -> int:
        """The largest file a scan may write: a quarter of the cap."""
        return self.cap // 4

    def lookup(self, key: CacheKey) -> Path | None:
        """The committed file of ``key``, touched (LRU), or ``None``. On a volume where the
        touch fails (read-only), an existing file is still a hit."""
        path = self.root / key.name()
        try:
            os.utime(path)
        except (FileNotFoundError, NotADirectoryError):
            return None
        except OSError as exc:
            if not _is_file(path):
                return None
            log.warning("plot cache: cannot mark %s as used (%s)", path, exc)
            return path
        return path if _is_file(path) else None

    def temp_path(self, key: CacheKey, pid: int) -> Path:
        """A fresh temporary name for ``key``'s file written by process ``pid``
        (``<name>.tmp.<pid>.<8 hex>``); creates the folder. May raise ``OSError`` (the caller
        aborts its writer)."""
        pid = _int(pid, "pid", minimum=0)
        self.root.mkdir(parents=True, exist_ok=True)
        return self.root / f"{key.name()}.tmp.{pid}.{secrets.token_hex(4)}"

    def can_store(self, nbytes: int) -> bool:
        """Whether a file of ``nbytes`` may be written: the cap is above 0, the file is at most
        :meth:`per_file_max` and the volume keeps at least ``min_free`` bytes free after it."""
        nbytes = _int(nbytes, "nbytes")
        if self.cap <= 0 or nbytes < 0 or nbytes > self.per_file_max():
            return False
        try:
            free = self._free_bytes()
        except OSError as exc:
            log.warning("plot cache: cannot read the free space of %s (%s)", self.root, exc)
            return False
        return free - nbytes >= self.min_free

    def _free_bytes(self) -> int:
        """Free bytes of the volume of the folder, or of its nearest existing ancestor."""
        for candidate in (self.root, *self.root.parents):
            try:
                return int(shutil.disk_usage(candidate).free)
            except (FileNotFoundError, NotADirectoryError):
                continue
        raise FileNotFoundError(f"no folder of {self.root} exists")

    def commit(self, tmp: Path, key: CacheKey) -> Path | None:
        """Renames the finished, closed temporary file ``tmp`` to ``key``'s name
        (``os.replace``), deletes the other versions of the column (same prefix), then evicts
        the oldest files beyond the cap (never this one). ``None`` when the rename failed: the
        temporary vanished (another instance's ``clear``) or another ``OSError``, logged at
        WARNING, the temporary removed. A ``PermissionError`` (Windows: the target is open in
        another instance) keeps the existing file of the same key, which has the same
        content."""
        tmp_path = Path(tmp)
        final = self.root / key.name()
        try:
            os.replace(tmp_path, final)
        except FileNotFoundError as exc:
            log.warning("plot cache: %s vanished before its commit (%s)", tmp_path, exc)
            return None
        except PermissionError as exc:
            self._remove(str(tmp_path))
            if not _is_file(final):
                log.warning("plot cache: cannot commit %s (%s)", final, exc)
                return None
            log.warning("plot cache: kept the existing %s (%s)", final, exc)
        except OSError as exc:
            self._remove(str(tmp_path))
            log.warning("plot cache: cannot commit %s (%s)", final, exc)
            return None
        prefix = key.prefix() + "-"
        for entry in self._files():
            if entry.pid is None and entry.name.startswith(prefix) and entry.name != final.name:
                self._remove(entry.path)
        self._evict(keep=final.name)
        return final

    def evict(self) -> int:
        """Deletes the least recently used committed files until they fit the cap; the bytes
        freed (a cap of 0 removes them all)."""
        return self._evict(keep=None)

    def _evict(self, *, keep: str | None) -> int:
        entries = sorted(
            (e for e in self._files() if e.pid is None), key=lambda e: (e.mtime, e.name)
        )
        total = sum(e.size for e in entries)
        freed = 0
        for entry in entries:
            if total <= self.cap:
                break
            if entry.name == keep:
                continue
            outcome = self._remove(entry.path)
            if outcome != "failed":
                total -= entry.size
            if outcome == "removed":
                freed += entry.size
        return freed

    def size(self) -> tuple[int, int]:
        """(bytes, files) of the cache: committed files and temporaries."""
        files = self._files()
        return sum(e.size for e in files), len(files)

    def clear(self) -> int:
        """Deletes every committed file and every temporary not modified within
        :data:`TEMP_LIVE_S` (a live writer keeps its file); the bytes freed."""
        now = time.time()
        freed = 0
        for entry in self._files():
            if entry.pid is not None and now - entry.mtime < TEMP_LIVE_S:
                continue
            if self._remove(entry.path) == "removed":
                freed += entry.size
        return freed

    def cleanup_temps(self, *, pid: int | None = None, max_age_s: float = TEMP_MAX_AGE_S) -> int:
        """Deletes temporaries: with ``pid``, every temporary of that (crashed or ended)
        process; else those not modified for more than ``max_age_s``. The bytes freed."""
        if pid is not None:
            pid = _int(pid, "pid", minimum=0)
        now = time.time()
        freed = 0
        for entry in self._files():
            if entry.pid is None:
                continue
            if pid is not None:
                if entry.pid != pid:
                    continue
            elif now - entry.mtime <= max_age_s:
                continue
            if self._remove(entry.path) == "removed":
                freed += entry.size
        return freed

    def _files(self) -> list[_File]:
        """Committed files and temporaries in the folder now (others are never touched)."""
        out: list[_File] = []
        try:
            with os.scandir(self.root) as it:
                for item in it:
                    temp = _TEMP_RE.fullmatch(item.name)
                    if temp is None and _ENTRY_RE.fullmatch(item.name) is None:
                        continue
                    try:
                        st = item.stat(follow_symlinks=False)
                    except OSError:  # vanished (another instance) or unreadable
                        continue
                    if not stat.S_ISREG(st.st_mode):
                        continue
                    pid = None if temp is None else int(temp.group(1))
                    out.append(_File(item.name, item.path, int(st.st_size), st.st_mtime, pid))
        except (FileNotFoundError, NotADirectoryError):
            return []
        except OSError as exc:
            log.warning("plot cache: cannot list %s (%s)", self.root, exc)
            return []
        return out

    @staticmethod
    def _remove(path: str) -> str:
        """``"removed"``, ``"missing"`` (another instance removed it) or ``"failed"``
        (``PermissionError`` and other errors: logged, the file skipped)."""
        try:
            os.unlink(path)
        except FileNotFoundError:
            return "missing"
        except OSError as exc:
            log.warning("plot cache: cannot delete %s (%s)", path, exc)
            return "failed"
        return "removed"
