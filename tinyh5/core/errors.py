"""Typed errors for everything that can go wrong while viewing a file.

Every error carries a human-readable ``user_message`` (shown inline in the affected panel), an
optional ``hint`` (what the user can do), and a technical ``detail`` (shown behind Details/Copy).
Errors are picklable so the worker process can send them to the UI process.
"""

from __future__ import annotations

import errno as errno_mod
import os
import re
from collections.abc import Callable, Sequence
from typing import Any

from tinyh5.core.util import fmt_bytes


def _rebuild(cls: type[TinyH5Error], user_message: str, state: dict[str, Any]) -> TinyH5Error:
    obj = cls.__new__(cls)
    Exception.__init__(obj, user_message)
    obj.__dict__.update(state)
    return obj


def describe_exception(exc: BaseException) -> str:
    """``"OSError: Can't read data (...)"``: the technical text behind Details/Copy."""
    return f"{type(exc).__name__}: {exc}"


def _name(path: str) -> str:
    return os.path.basename(path.rstrip("/\\")) or path


class TinyH5Error(Exception):
    """Base class: a failure the UI can show inline without taking anything else down."""

    def __init__(self, user_message: str, *, detail: str = "", hint: str | None = None) -> None:
        super().__init__(user_message)
        self.user_message = user_message
        self.detail = detail
        self.hint = hint

    def __str__(self) -> str:
        return self.user_message

    def __reduce__(self) -> tuple[Any, ...]:
        return (_rebuild, (type(self), self.user_message, self.__dict__.copy()))

    def full_text(self) -> str:
        """Message, hint and detail joined for the Copy button."""
        parts = [self.user_message]
        if self.hint:
            parts.append(self.hint)
        if self.detail:
            parts.append(self.detail)
        return "\n\n".join(parts)


class NotHDF5Error(TinyH5Error):
    """The file exists but is not HDF5 (HDF4, MAT v5, NetCDF-3, empty, a folder, ...)."""

    def __init__(
        self,
        path: str,
        detected_format: str,
        *,
        user_message: str | None = None,
        hint: str | None = None,
        detail: str = "",
    ) -> None:
        self.path = path
        self.detected_format = detected_format
        super().__init__(
            user_message or f"'{_name(path)}' is not an HDF5 file.", detail=detail, hint=hint
        )


class FileOpenError(TinyH5Error):
    """The file could not be opened (missing, permission denied, locked, unreadable)."""

    def __init__(
        self,
        path: str,
        user_message: str,
        *,
        errno: int | None = None,
        detail: str = "",
        hint: str | None = None,
    ) -> None:
        self.path = path
        self.errno = errno
        super().__init__(user_message, detail=detail, hint=hint)


class FileGoneError(TinyH5Error):
    """The open file was deleted, moved or replaced on disk."""

    def __init__(self, path: str, *, detail: str = "") -> None:
        self.path = path
        super().__init__(
            f"'{_name(path)}' was deleted, moved or replaced while it was open.",
            detail=detail,
            hint="Reopen the file to continue.",
        )


class CorruptFileError(TinyH5Error):
    """HDF5 found damaged or truncated structures; other objects may still be readable."""

    def __init__(self, path: str, *, where: str | None = None, detail: str = "") -> None:
        self.path = path
        self.where = where
        location = f" at '{where}'" if where else ""
        super().__init__(
            f"'{_name(path)}' is damaged or truncated{location}.",
            detail=detail,
            hint="Other objects in the file may still be readable.",
        )


class FileChangedError(TinyH5Error):
    """Another program changed the file on disk after it was opened, so the structure HDF5 read
    then no longer matches the bytes on disk. Refreshing the file reads it again."""

    def __init__(self, path: str, *, where: str | None = None, detail: str = "") -> None:
        self.path = path
        self.where = where
        location = f"'{where}' in " if where else ""
        super().__init__(
            f"{location}'{_name(path)}' cannot be read because the file changed on disk after "
            "it was opened.",
            detail=detail,
            hint="Use Refresh to read the file again.",
        )


class LinkedFileError(TinyH5Error):
    """A file that an object reads from (a source file of a virtual dataset, the target of an
    external link) cannot be used. The open file itself is not at fault."""

    def __init__(
        self,
        path: str,
        reason: str,
        *,
        files: Sequence[str] = (),
        detail: str = "",
        hint: str | None = None,
    ) -> None:
        self.path = path
        self.reason = reason
        self.files = tuple(files)
        message = f"A file that '{path}' reads from {reason}."
        if self.files:
            shown = ", ".join(_name(f) for f in self.files[:5])
            more = ", …" if len(self.files) > 5 else ""
            noun = "File" if len(self.files) == 1 else "Files"
            message += f" {noun} involved: {shown}{more}."
        super().__init__(
            message,
            detail=detail,
            hint=hint
            or "Check the files this object refers to. Other objects in the open file are not "
            "affected.",
        )


class ObjectNotFoundError(TinyH5Error, KeyError):
    """No object exists at the requested path."""

    def __init__(self, path: str, *, detail: str = "") -> None:
        self.path = path
        super().__init__(f"Nothing exists at '{path}' in this file.", detail=detail)


class BrokenLinkError(TinyH5Error):
    """A soft or external link whose target cannot be opened."""

    def __init__(self, link_path: str, target: str, reason: str) -> None:
        self.link_path = link_path
        self.target = target
        self.reason = reason
        super().__init__(
            f"Link '{link_path}' points to '{target}', which cannot be opened.", detail=reason
        )


class FilterUnavailableError(TinyH5Error):
    """A compression or transform filter needed to decode the data is not available."""

    def __init__(
        self, filter_id: int, filter_name: str, *, hint: str | None = None, detail: str = ""
    ) -> None:
        self.filter_id = filter_id
        self.filter_name = filter_name
        if filter_id >= 0:
            ident = f"Filter {filter_id} ({filter_name})"
        elif filter_name:
            ident = f"Filter '{filter_name}'"
        else:  # HDF5 2.0's missing-plugin messages name neither the filter nor its id
            ident = "A required filter"
        super().__init__(
            f"{ident} is not available, so this dataset's values cannot be decoded.",
            detail=detail,
            hint=hint,
        )


class ChunkTooLargeError(TinyH5Error):
    """A single chunk is bigger than the whole memory budget; reading it is never attempted."""

    #: Set by ``cost.check``: the smallest ``allow_temporary_budget`` with which the refused read
    #: fits; read it with :func:`tinyh5.core.cost.required_raise`.
    required_raise: int | None = None

    def __init__(self, chunk_bytes: int, budget_bytes: int) -> None:
        self.chunk_bytes = chunk_bytes
        self.budget_bytes = budget_bytes
        super().__init__(
            f"Chunk too large for memory budget ({fmt_bytes(chunk_bytes)} chunk, "
            f"{fmt_bytes(budget_bytes)} budget)",
            hint="Raise the memory budget temporarily to read this dataset.",
        )


#: Default hint of :class:`BudgetExceededError`. Memory is usually short because open files,
#: caches and other views hold it, and not every request is a selection of rows or columns
#: (attribute values, metadata caches), so the default does not ask for a smaller selection.
BUDGET_HINT = "Close files you are not using, or raise the memory budget in Settings."


class BudgetExceededError(TinyH5Error):
    """A reservation or read does not fit in the memory that is free right now."""

    #: Set by ``cost.check``: the smallest ``allow_temporary_budget`` with which the refused read
    #: fits; read it with :func:`tinyh5.core.cost.required_raise`.
    required_raise: int | None = None

    def __init__(
        self, needed: int, available: int, *, account: str, hint: str | None = None
    ) -> None:
        self.needed = needed
        self.available = available
        self.account = account
        super().__init__(
            f"This needs {fmt_bytes(needed)} of memory, but only {fmt_bytes(available)} of the "
            "memory budget is free.",
            hint=hint or BUDGET_HINT,
        )


class ReadTooExpensiveError(TinyH5Error):
    """A read is affordable in memory but would decompress too much for an interactive request."""

    def __init__(self, total_work: int, limit: int) -> None:
        self.total_work = total_work
        self.limit = limit
        super().__init__(
            f"This read would decompress {fmt_bytes(total_work)}, more than the "
            f"{fmt_bytes(limit)} allowed for an interactive read.",
            hint="Run it as a background job, or select a smaller range.",
        )


class UnsupportedDtypeError(TinyH5Error):
    """The element type has no NumPy equivalent on this platform."""

    def __init__(self, dtype_desc: str, reason: str) -> None:
        self.dtype_desc = dtype_desc
        self.reason = reason
        super().__init__(f"Values of type {dtype_desc} cannot be displayed: {reason}")


class NotADatasetError(TinyH5Error):
    """A value read was requested for a group, named datatype or link."""

    def __init__(self, path: str, kind: str) -> None:
        self.path = path
        self.kind = kind
        super().__init__(f"'{path}' is a {kind}, not a dataset.")


class FieldNotFoundError(TinyH5Error, KeyError):
    """A requested compound field does not exist."""

    def __init__(self, field: str, available: Sequence[str]) -> None:
        self.field = field
        self.available = tuple(available)
        shown = ", ".join(self.available[:20]) + (", …" if len(self.available) > 20 else "")
        super().__init__(f"The dataset has no field '{field}'.", detail=f"Fields: {shown}")


class TableRefusedError(TinyH5Error):
    """A pandas key that is shown as raw HDF5 rather than as a table (Milestone 5b, 5.4).
    ``reason`` (also the message) is the Summary's text after "Shown as raw HDF5: "; ``path``
    is the key's group path (never a table target: no NUL reaches a message)."""

    def __init__(self, reason: str, *, path: str) -> None:
        self.reason = reason
        self.path = path
        super().__init__(reason)


class SelectionError(TinyH5Error, ValueError):
    """An invalid selection (out of range, wrong rank, unsupported step)."""

    def __init__(self, message: str) -> None:
        super().__init__(message)


_FILTER_ID_RE = re.compile(r"filter(?:\s+id)?\s*[=:#]?\s*(\d{1,5})", re.IGNORECASE)
_FILTER_NAME_RE = re.compile(r"required filter '([^']*)'", re.IGNORECASE)
# Matched against the message with file and object names removed (see _matchable). The HDF5
# 2.0 texts below were observed by truncating and overwriting test files and reading every
# object (tests/core/test_errors.py records the exact messages).
_MISSING_FILTER_MARKERS = (
    "required filter",  # "required filter 'x' is not registered" / "required filter 7 ..."
    "filter plugins disabled",  # HDF5_PLUGIN_PRELOAD="::"
    # the plugin folder does not exist (h5py wheels: a CI build path); on Windows also a folder
    # that holds no .dll (HDF5 lists "<folder>\*.dll" there)
    "can't open directory",
    "can't find plugin",  # HDF5_PLUGIN_PATH was searched without finding the filter
    "requested filter is not available",
)
_CORRUPT_MARKERS = (
    "truncated",
    "signature",  # bad or wrong heap, B-tree, symbol-table node and SOHM signatures
    "checksum",  # "incorrect metadata checksum ...", "data error detected by Fletcher32 checksum"
    "fletcher32",
    "inflate() failed",
    "data error",
    "filter returned failure",  # a filter could not decode a chunk (damaged compressed data)
    "address overflow",
    "addr overflow",
    "exceeds eoa",
    "past end of allocation",
    "bad object header",
    "bad heap",
    "bad local heap",
    "bad global heap",
    "bad symbol table",
    "bad value from",
    "bad byte number",
    "bad coordinate offset",
    "bad flag combination",
    "version number",  # "bad version number for layout message", "wrong version number in ..."
    "heap object size does not match",
    "message not aligned",
    "message size exceeds buffer end",
    "ran off end of input buffer",
    "unknown symbol table entry",
    "unable to offset into local heap",
    "temporary file space",
    "number of children is greater than maximum",
    "ring type mismatch",
    "on disk image buffer",
    "unable to load",
    "can't decode",
    "corrupt",
    "invalid object header",
)
_NOT_FOUND_MARKERS = (
    "doesn't exist",
    "does not exist",
    "object not found",
    "no such object",
    "component not found",
    "not found",
)
# h5py objects used after their file (or the object itself) was closed, e.g. by a refresh or a
# pool eviction. h5py raises some of these as KeyError, which must not read as "not found":
# "Unable to synchronously open object (invalid identifier type to function)", "Invalid dataset
# identifier (identifier is not of specified type)", "Invalid group (or file) id (invalid group
# (or file) ID)", "Not a file or file object (not a file or file object)".
_CLOSED_ID_MARKERS = (
    "invalid identifier",
    "identifier is not of specified type",
    "invalid group (or file) id",
    "not a file or file object",
)
_QUOTED_NAME_RE = re.compile(r"(object|attribute:|name =|filter) '[^']*'", re.IGNORECASE)
_SIGNATURE_HINT = (
    "TinyH5 looks for the HDF5 signature at the start of the file and at offsets 512, 1024, "
    "2048 and so on."
)
_FILTER_HINT = (
    "Install the HDF5 plugin for this filter and point the HDF5_PLUGIN_PATH environment "
    "variable at its folder."
)


def _message(exc: BaseException) -> str:
    """The exception's text (``str(KeyError)`` is the repr of its message)."""
    if isinstance(exc, KeyError) and len(exc.args) == 1 and isinstance(exc.args[0], str):
        return exc.args[0]
    return str(exc)


def _matchable(raw: str, path: str, file_path: str | None) -> str:
    """``raw`` lower-cased with file and object names blanked, so that a missing file called
    ``bad_truncated.h5`` or an object called ``corrupt_runs`` cannot pick the error class."""
    text = raw
    for name in (file_path, path, path.lstrip("/"), *path.split("/")):
        if name:
            text = text.replace(f"'{name}'", "''")
    return _QUOTED_NAME_RE.sub(r"\1 ''", text).lower()


def _is_missing_filter(msg: str) -> bool:
    if any(marker in msg for marker in _MISSING_FILTER_MARKERS):
        return True
    return "filter" in msg and ("not registered" in msg or "not available" in msg)


def _changed(modified: Callable[[], bool] | None) -> bool:
    """``modified()``, or ``False`` when there is none or it fails: probing the file must never
    mask the original error."""
    if modified is None:
        return False
    try:
        return bool(modified())
    except Exception:
        return False


def translate_hdf5_error(
    exc: BaseException,
    *,
    path: str,
    file_path: str | None = None,
    alive: Callable[[], bool] | None = None,
    modified: Callable[[], bool] | None = None,
) -> TinyH5Error:
    """Turn an exception raised by h5py/HDF5 into the most specific :class:`TinyH5Error`.

    ``path`` is the object path inside the file; ``file_path`` the file on disk; ``alive`` a
    callable reporting whether the file is still the one that was opened (checked first, so a
    vanished file is reported as :class:`FileGoneError` rather than as corruption);
    ``modified`` one reporting whether the file changed on disk since it was opened. Damaged
    structures and unexplained failures in a modified file are reported as
    :class:`FileChangedError`: HDF5 then follows addresses it read before the change (measured:
    a dataset another program resized gives ``addr overflow ... eoa``, a dataset it added
    ``len not positive after adjustment for EOA``), so the file is out of date rather than
    damaged.
    """
    if isinstance(exc, TinyH5Error):
        return exc
    detail = describe_exception(exc)
    where = file_path or path
    if alive is not None:
        try:
            gone = not alive()
        except Exception:  # liveness probing must never mask the original error
            gone = False
        if gone:
            return FileGoneError(where, detail=detail)
    raw = _message(exc)
    msg = _matchable(raw, path, file_path)
    err_no = exc.errno if isinstance(exc, OSError) else None
    if "unable to lock file" in msg:
        return FileOpenError(
            where,
            "The file is locked by another program.",
            errno=err_no,
            detail=detail,
            hint="TinyH5 can open it without file locking; contents may change while viewing.",
        )
    if "file is already open for" in msg:  # status flags of a writer that is running or crashed
        return FileOpenError(
            where,
            "Another program has this file open for writing, or did not close it cleanly.",
            errno=err_no,
            detail=detail,
            hint="Close the other program. If none is writing the file, 'h5clear -s' clears the "
            "flag.",
        )
    # Typed OS errors come before any text matching: their messages embed the file name.
    if isinstance(exc, PermissionError) or "permission denied" in msg or err_no == errno_mod.EACCES:
        return FileOpenError(
            where,
            "Permission denied.",
            errno=err_no if err_no is not None else errno_mod.EACCES,
            detail=detail,
        )
    if isinstance(exc, FileNotFoundError):
        return FileOpenError(
            where, "The file does not exist.", errno=errno_mod.ENOENT, detail=detail
        )
    if isinstance(exc, IsADirectoryError):
        return NotHDF5Error(
            where,
            "folder",
            user_message=f"'{_name(where)}' is a folder, not a file.",
            detail=detail,
        )
    if err_no is not None and "unable to open file" in msg:
        # open(2) failed for another reason: ENOTDIR, ENAMETOOLONG, ELOOP, EMFILE, EIO, ...
        return FileOpenError(
            where,
            f"The file could not be opened: {os.strerror(err_no)}.",
            errno=err_no,
            detail=detail,
        )
    if "file signature not found" in msg:  # random bytes, an empty file, a cut-off header
        if "open file" not in msg:
            # Not raised by opening the file ("Unable to synchronously open file"): HDF5 opened
            # another file for this operation, a virtual dataset's source ("Can't synchronously
            # read data") or an external link's target ("... open object").
            return LinkedFileError(path, "is not an HDF5 file", detail=detail)
        return NotHDF5Error(where, "unknown", detail=detail, hint=_SIGNATURE_HINT)
    if _is_missing_filter(msg):
        name_match = _FILTER_NAME_RE.search(raw)
        id_match = _FILTER_ID_RE.search(msg)
        filter_id = int(id_match.group(1)) if id_match else -1
        filter_name = name_match.group(1) if name_match else ""
        return FilterUnavailableError(filter_id, filter_name, detail=detail, hint=_FILTER_HINT)
    if any(marker in msg for marker in _CORRUPT_MARKERS):
        if _changed(modified):
            return FileChangedError(where, where=path if file_path else None, detail=detail)
        return CorruptFileError(where, where=path if file_path else None, detail=detail)
    if any(marker in msg for marker in _CLOSED_ID_MARKERS):
        return TinyH5Error(
            f"'{path}' was closed before this operation could finish.",
            detail=detail,
            hint="Try again, or reopen the file if it was closed.",
        )
    if isinstance(exc, KeyError) or any(marker in msg for marker in _NOT_FOUND_MARKERS):
        return ObjectNotFoundError(path, detail=detail)
    if _changed(modified):
        return FileChangedError(where, where=path if file_path else None, detail=detail)
    return TinyH5Error(f"HDF5 could not complete this operation on '{path}'.", detail=detail)
