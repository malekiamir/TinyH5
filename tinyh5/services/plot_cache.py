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
  x 300 random operations: 0 errors, 0 invalid files [SC20]).
* **Windows: files in use** (:func:`_in_use`). A file another process holds cannot be deleted
  or replaced there: ``ERROR_SHARING_VIOLATION`` (32) while it is open (a reader, which opens
  without ``FILE_SHARE_DELETE``: the I/O thread keeps up to 8 open while the worker evicts),
  ``ERROR_ACCESS_DENIED`` (5) while another process deletes it ("delete pending") or when it is
  the open target of a rename. That is a race of a shared cache, not a fault: the delete or
  rename is retried after :data:`IN_USE_PAUSES_S` (a racing delete ends within microseconds, a
  racing read within milliseconds); a file still open after them is kept and logged at DEBUG,
  and eviction deletes the next file instead (a later pass evicts it). A read-only file and an
  access denial that outlasts the pauses (an ACL) stay WARNINGs. Readers are not opened with
  ``FILE_SHARE_DELETE``: deletes of racing processes would still meet "delete pending", and
  on volumes without POSIX delete semantics (FAT, network shares) a deleted file in use would
  linger under its name, failing every lookup, commit and open of it until the reader closes.
* **Failures never fail a plot**: except :meth:`PlotCache.temp_path` (the caller aborts its
  writer), no method raises ``OSError``; failures are logged at WARNING and reported as
  ``None`` / ``False`` / ``0``.

Only files whose names match the two patterns above are ever counted, renamed or deleted.
Measured on 400 entries [SC20]: folder scan 0.96 ms, lookup with touch 0.013 ms, evicting 300
17.9 ms, clearing 100 5.7 ms.

**Moving the cache** (Milestone 5b contract 3.5.3, 4.2.5). :func:`check_cache_dir` checks a
folder the user chose (I/O thread, rule 71): it normalises it (``os.path.realpath``), refuses
an empty, relative or NUL-holding path with ``preferences.cache_dir_problem``'s text, a file, a
folder inside the current cache folder (``os.path.normcase`` of the real paths and, where both
exist, ``os.path.samefile`` of the folder and each of its ancestors with the current one: case
changes on a case-insensitive volume are seen), creates it, writes and deletes
``.tinyh5-write-test-<pid>`` in it and warns below :data:`CACHE_MIN_FREE_BYTES` free.
:meth:`PlotCache.clear_root` empties a former root (committed files, temporaries not touched
within :data:`TEMP_LIVE_S`) and removes the folder when it is empty; :meth:`PlotCache.drop`
deletes one cache file a scan committed into a former root.

Threads: any. A :class:`PlotCache` holds no state but its folder, cap and free-space floor; the
I/O thread looks up, decides and clears, the worker commits and evicts.
"""

from __future__ import annotations

import errno
import functools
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
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

import numpy as np

from tinyh5.core.pyramidfile import FORMAT_VERSION
from tinyh5.core.util import GiB
from tinyh5.services.preferences import (
    CACHE_FILE_TEXT,
    CACHE_INSIDE_TEXT,
    CACHE_LOW_SPACE_TEXT,
    CACHE_WRITE_TEXT,
    cache_dir_problem,
    mb_text,
)

__all__ = [
    "CACHE_CAP_DEFAULT",
    "CACHE_MIN_FREE_BYTES",
    "CACHE_MIN_SCAN_S",
    "CACHE_SUBDIR",
    "ENTRY_SUFFIX",
    "IN_USE_PAUSES_S",
    "TEMP_LIVE_S",
    "TEMP_MAX_AGE_S",
    "WRITE_TEST_PREFIX",
    "CacheDirCheck",
    "CacheKey",
    "PlotCache",
    "check_cache_dir",
    "is_cache_file",
    "same_folder",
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
#: The probe file :func:`check_cache_dir` writes and deletes (``<prefix><pid>``).
WRITE_TEST_PREFIX: Final = ".tinyh5-write-test-"

#: Windows: the pauses before each retry of a delete or rename that found its file in use by
#: another process (:func:`_in_use`); 21 ms in all.
IN_USE_PAUSES_S: Final = (0.001, 0.004, 0.016)
#: Windows error codes (``OSError.winerror``) of a file another process holds.
_ERROR_ACCESS_DENIED: Final = 5
_ERROR_SHARING_VIOLATION: Final = 32
#: Whether the Windows rules of files in use apply (tests set it to run them on any system).
_WINDOWS: bool = os.name == "nt"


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


#: The pause between retries of a file in use (tests replace it).
_sleep: Callable[[float], None] = time.sleep


def _winerror(exc: BaseException) -> int | None:
    """``exc.winerror`` (Windows), else ``None``."""
    code = getattr(exc, "winerror", None)
    return code if isinstance(code, int) else None


def _in_use(exc: OSError, path: str | os.PathLike[str]) -> bool:
    """Whether ``exc`` may say that another process holds ``path`` (Windows only): a sharing
    violation, or an access denial of a file that is not read-only (a read-only file is a real
    permission problem; a file that vanished meanwhile was being deleted)."""
    if not _WINDOWS:
        return False
    code = _winerror(exc)
    if code == _ERROR_SHARING_VIOLATION:
        return True
    if code != _ERROR_ACCESS_DENIED:
        return False
    try:
        mode = os.stat(path).st_mode
    except OSError:
        return True
    return bool(mode & stat.S_IWRITE)


def _patiently(op: Callable[[], object], path: str | os.PathLike[str]) -> None:
    """Runs ``op``, a delete or rename of ``path``; while it fails because another process
    holds ``path`` (:func:`_in_use`), runs it again after each pause of
    :data:`IN_USE_PAUSES_S`. Raises the last error."""
    for pause in IN_USE_PAUSES_S:
        try:
            op()
        except OSError as exc:
            if not _in_use(exc, path):
                raise
        else:
            return
        _sleep(pause)
    op()


def _cannot_open(exc: OSError, path: Path) -> bool:
    """Windows: whether the access denial ``exc`` of touching ``path`` means the file cannot be
    used: another process is deleting it ("delete pending": every open fails then) or it
    cannot be read. A file that opens is a hit whose touch failed (no right to write its
    attributes)."""
    if not _WINDOWS or _winerror(exc) != _ERROR_ACCESS_DENIED:
        return False
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_BINARY", 0))
    except OSError:
        return True
    os.close(fd)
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
        touch fails (read-only), an existing file is still a hit; on Windows a file another
        process is deleting (the touch is denied and it cannot be opened) is a miss."""
        path = self.root / key.name()
        try:
            os.utime(path)
        except (FileNotFoundError, NotADirectoryError):
            return None
        except OSError as exc:
            if not _is_file(path) or _cannot_open(exc, path):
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
        WARNING, the temporary removed. A ``PermissionError`` keeps the existing file of the
        same key, which has the same content: on Windows the rename is retried while the target
        is in use (open in another process, or being deleted; :func:`_in_use`), and a target
        still in use after the pauses is kept at DEBUG (a race of a shared cache); any other
        ``PermissionError`` (POSIX, a read-only target) is logged at WARNING."""
        tmp_path = Path(tmp)
        final = self.root / key.name()
        try:
            _patiently(functools.partial(os.replace, tmp_path, final), final)
        except FileNotFoundError as exc:
            log.warning("plot cache: %s vanished before its commit (%s)", tmp_path, exc)
            return None
        except PermissionError as exc:
            self._remove(str(tmp_path))
            if not _is_file(final):
                log.warning("plot cache: cannot commit %s (%s)", final, exc)
                return None
            if _in_use(exc, final):
                log.debug("plot cache: kept the existing %s, in use (%s)", final, exc)
            else:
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
        freed (a cap of 0 removes them all). A file that cannot be deleted (Windows: in use by
        another process) is skipped and the next one deleted instead."""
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
            if outcome in ("removed", "missing"):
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

    def clear_root(self, root: Path) -> int:
        """Empty ``root``, a former cache folder (Milestone 5b, 3.5.3): its committed files and
        its temporaries not modified within :data:`TEMP_LIVE_S` (a scan still writing there
        keeps its file; its later commit is deleted with :meth:`drop`), then the folder itself
        when nothing else is left in it (``os.rmdir``; a folder holding other files stays).
        Only files of the two cache patterns are deleted. The bytes freed; never raises
        ``OSError``."""
        folder = Path(root)
        now = time.time()
        freed = 0
        for entry in _list(folder):
            if entry.pid is not None and now - entry.mtime < TEMP_LIVE_S:
                continue
            if self._remove(entry.path) == "removed":
                freed += entry.size
        try:
            os.rmdir(folder)
        except FileNotFoundError:
            pass
        except OSError as exc:  # not empty (a live temporary, the user's files) or not allowed
            log.debug("plot cache: %s is kept (%s)", folder, exc)
        return freed

    def drop(self, path: Path) -> bool:
        """Delete the one cache file ``path`` (a committed file or a temporary of the two cache
        patterns, a regular file: anything else is left alone), e.g. a scan's commit into a
        former cache folder (rule 72). ``True`` when it was deleted; never raises
        ``OSError``."""
        target = Path(path)
        if not is_cache_file(target.name):
            log.warning("plot cache: %s is not a cache file; it is not deleted", target)
            return False
        try:
            st = os.lstat(target)
        except OSError:
            return False
        if not stat.S_ISREG(st.st_mode):
            return False
        return self._remove(str(target)) == "removed"

    def _files(self) -> list[_File]:
        """Committed files and temporaries in the folder now (others are never touched)."""
        return _list(self.root)

    @staticmethod
    def _remove(path: str) -> str:
        """``"removed"``, ``"missing"`` (another instance removed it, also while this delete
        was retried), ``"in use"`` (Windows: still open in another process after the pauses
        of :data:`IN_USE_PAUSES_S`; logged at DEBUG, the file kept) or ``"failed"`` (any other
        error, such as a read-only file or an access denial that outlasts the pauses: logged
        at WARNING, the file skipped)."""
        try:
            _patiently(functools.partial(os.unlink, path), path)
        except FileNotFoundError:
            return "missing"
        except OSError as exc:
            if _WINDOWS and _winerror(exc) == _ERROR_SHARING_VIOLATION:
                log.debug("plot cache: %s is in use; it is kept (%s)", path, exc)
                return "in use"
            log.warning("plot cache: cannot delete %s (%s)", path, exc)
            return "failed"
        return "removed"


def is_cache_file(name: str) -> bool:
    """Whether ``name`` (a file name, no folder) is a committed cache file's or a temporary's
    (the only names :class:`PlotCache` ever deletes)."""
    return _ENTRY_RE.fullmatch(name) is not None or _TEMP_RE.fullmatch(name) is not None


def _list(root: Path) -> list[_File]:
    """Committed files and temporaries in ``root`` now (others are never touched)."""
    out: list[_File] = []
    try:
        with os.scandir(root) as it:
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
        log.warning("plot cache: cannot list %s (%s)", root, exc)
        return []
    return out


# ---------------------------------------------------------------------------------- folders
@dataclass(frozen=True, slots=True)
class CacheDirCheck:
    """The answer of :func:`check_cache_dir` (Milestone 5b contract 4.2.5): ``path`` the folder
    normalised (``os.path.realpath``; the text as given when it is not an absolute path),
    ``ok`` whether it can be the cache folder, ``problem`` the 5.3 text when not, ``warning``
    the low-space text of 5.3 (``ok`` stays true), ``free_bytes`` the volume's free bytes (0
    when not measured). ``same`` (an addition) says the folder is the current cache folder
    itself: nothing moves. ``requested`` (an addition, outside equality) is the text the check
    was asked for, as given, so a caller can tell its own answer from another caller's: the
    window's start-time check and the Settings dialog's both answer through
    ``PlotService.cacheDirChecked`` (gate 2, review finding 4); "" when unknown.
    ``create_parents`` (an addition, outside equality) is the check's own flag: false only for
    the window's start-time check of a stored folder, so that answer is never taken for a
    user's check of the same text (gate 3, review finding 4)."""

    path: str
    ok: bool
    problem: str | None
    warning: str | None
    free_bytes: int
    same: bool = False
    requested: str = field(default="", compare=False)
    create_parents: bool = field(default=True, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "free_bytes", _int(self.free_bytes, "free_bytes", minimum=0))
        if self.ok == (self.problem is not None):
            raise ValueError("a cache folder check has a problem exactly when it is not ok")


def _real(path: str | os.PathLike[str]) -> str:
    return os.path.normcase(os.path.realpath(path))


def same_folder(a: str | os.PathLike[str], b: str | os.PathLike[str]) -> bool:
    """Whether ``a`` and ``b`` name one folder: equal ``os.path.normcase`` of their real paths,
    or (both existing) the same file-system object (``os.path.samefile``: a case-changed
    spelling on a case-insensitive volume). Never raises."""
    try:
        if _real(a) == _real(b):
            return True
        return os.path.samefile(a, b)
    except (OSError, ValueError):
        return False


def _current_folder(current_root: str) -> str:
    """The cache folder the user chose for ``current_root`` (``<folder>/pyramids``: its
    parent; any other root is its own folder)."""
    root = os.path.normpath(current_root)
    return os.path.dirname(root) if os.path.basename(root) == CACHE_SUBDIR else root


def _relation(path: str, folder: str) -> str | None:
    """``"same"`` when ``path`` is ``folder``, ``"inside"`` when it lies within it, else
    ``None``: by the real paths' text (``normcase``), then by the file system's identity of
    ``path`` and each of its existing ancestors (``os.path.samestat``)."""
    real_path, real_folder = _real(path), _real(folder)
    if real_path == real_folder:
        return "same"
    base = real_folder if real_folder.endswith(os.sep) else real_folder + os.sep
    if real_path.startswith(base):
        return "inside"
    try:
        target = os.stat(folder)
    except (OSError, ValueError):
        return None
    current = os.path.realpath(path)
    first = True
    while True:
        try:
            if os.path.samestat(os.stat(current), target):
                return "same" if first else "inside"
        except (OSError, ValueError):
            pass  # not there yet (it is created later) or not readable
        parent = os.path.dirname(current)
        if parent == current:
            return None
        current = parent
        first = False


def _os_text(exc: BaseException) -> str:
    """The operating system's words for ``exc`` ("Permission denied")."""
    if isinstance(exc, OSError) and exc.strerror:
        return str(exc.strerror)
    return str(exc) or type(exc).__name__


def _write_problem(exc: BaseException) -> str:
    return CACHE_WRITE_TEXT.format(error=_os_text(exc))


def _probe(folder: str) -> None:
    """Write and delete ``.tinyh5-write-test-<pid>`` in ``folder``; raises ``OSError`` when the
    folder cannot be written. A probe left by an earlier check (or a link of that name) is
    removed first; the probe never follows a link and is never left behind."""
    probe = os.path.join(folder, f"{WRITE_TEST_PREFIX}{os.getpid()}")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
    try:
        fd = os.open(probe, flags, 0o600)
    except FileExistsError:
        if stat.S_ISDIR(os.lstat(probe).st_mode):
            raise
        os.unlink(probe)
        fd = os.open(probe, flags, 0o600)
    try:
        try:
            os.write(fd, b"\0")
        finally:
            os.close(fd)
    finally:
        try:
            os.unlink(probe)
        except FileNotFoundError:
            pass
        except OSError as exc:
            log.warning("plot cache: cannot delete the probe %s (%s)", probe, exc)


def check_cache_dir(
    path: str, current_root: str | None, *, create_parents: bool = True
) -> CacheDirCheck:
    """Whether the folder ``path`` can hold the plot cache (Milestone 5b contract 3.5.3), with
    ``current_root`` the cache root in use (``<folder>/pyramids``, ``None``: none). IO (the
    file system): runs on the I/O thread (rule 71), never raises.

    In order: an empty, relative or NUL-holding path is refused with
    ``preferences.cache_dir_problem``'s text ("Enter an absolute folder path."); the path is
    normalised (``os.path.realpath``); a folder inside the current cache folder (or the current
    root) is refused ("This folder is inside the current cache folder."), the current cache
    folder itself is accepted with ``same`` (nothing moves); a file is refused ("This is a
    file, not a folder."); the folder is created (``mkdir``, its missing parents too unless
    ``create_parents`` is false: the start-time check of a stored folder, so an unmounted
    volume is not recreated on the root file system), a probe file is written and deleted in
    it ("TinyH5 cannot write in this folder: {os error}."), and less than
    :data:`CACHE_MIN_FREE_BYTES` free on its volume is a warning ("Only {free} free on this
    volume; …")."""
    given: object = path  # a caller may hand anything (a stored value, a widget's text)
    text = given if isinstance(given, str) else ""
    answer = functools.partial(CacheDirCheck, requested=text, create_parents=create_parents)
    problem = cache_dir_problem(path)
    if problem is not None:
        return answer(text, False, problem, None, 0)
    try:
        real = os.path.realpath(path)
    except (OSError, ValueError) as exc:
        return answer(text, False, _write_problem(exc), None, 0)
    same = False
    if current_root:
        relation = _relation(real, _current_folder(current_root))
        if relation == "inside":
            return answer(real, False, CACHE_INSIDE_TEXT, None, 0)
        same = relation == "same"
    try:
        found = os.stat(real)
    except FileNotFoundError:
        found = None
    except OSError as exc:
        return answer(real, False, _write_problem(exc), None, 0)
    if found is not None and not stat.S_ISDIR(found.st_mode):
        return answer(real, False, CACHE_FILE_TEXT, None, 0)
    try:
        Path(real).mkdir(parents=create_parents, exist_ok=True)
    except FileExistsError:
        if os.path.lexists(real):  # a file appeared under that name meanwhile
            return answer(real, False, CACHE_FILE_TEXT, None, 0)
        # one of its parents is a file: POSIX's mkdir says ENOTDIR, Windows' fails to make that
        # parent (it exists), so both give POSIX's words
        not_a_folder = NotADirectoryError(errno.ENOTDIR, os.strerror(errno.ENOTDIR))
        return answer(real, False, _write_problem(not_a_folder), None, 0)
    except OSError as exc:
        return answer(real, False, _write_problem(exc), None, 0)
    try:
        _probe(real)
    except OSError as exc:
        return answer(real, False, _write_problem(exc), None, 0)
    try:
        free = int(shutil.disk_usage(real).free)
    except OSError as exc:
        log.warning("plot cache: cannot read the free space of %s (%s)", real, exc)
        return answer(real, True, None, None, 0, same=same)
    warning = (
        CACHE_LOW_SPACE_TEXT.format(free=mb_text(free)) if free < CACHE_MIN_FREE_BYTES else None
    )
    return answer(real, True, None, warning, free, same=same)
