"""Error presentation: an :class:`~tinyh5.services.errorinfo.ErrorInfo` as the text, icon and
actions a panel shows (contract 4.11, 7.5).

:meth:`ErrorPresenter.present` maps an error and the context it happened in (``"file"``: a
failed open; ``"object"``: inspecting or summarising an object; ``"attr"``: reading an
attribute value; ``"page"``: listing a group's links) to a :class:`Presentation`. Panels show
it with ``ErrorState`` or a ``Banner`` and wire each action id to exactly one handler:

========================  ====================================================================
``retry``                 re-issue the request that failed (a page: the tree's retry)
``remove``                close the file whose open failed (drops its row)
``refresh``               refresh the file (``BrowsePort.refresh_file``)
``close``                 close the file
``reopen``                close the file and open its path again
``raise_budget``          re-issue the read with ``allow_temporary_budget`` = :func:`budget_raise`
``restart_worker``        ``BrowsePort.restart_worker()``
``goto_parent``           navigate to the enclosing group
``copy_details``          the Copy button itself (``ErrorState`` merges it)
========================  ====================================================================

A failed open of a damaged file gets :data:`CORRUPT_OPEN_HINT` instead of core's
``CorruptFileError`` hint, which is for one object of an open file ("Other objects in the file
may still be readable."); Copy carries the hint shown.

No presented text mentions Settings: the Settings dialog arrives in M5. Core hints that send
the user there (``BUDGET_HINT``, ``cost.OUTPUT_HINT``, the virtual-dataset hint) end in
", or raise the memory budget in Settings."; the presenter rewrites that ending to ", or read it
once with a temporary budget raise." when it offers ``raise_budget``, else to ".". M5 removes
the rewrite.

Also here: :func:`guarded`, the decorator that keeps a UI slot's exception from escaping into
Qt (logged once per class and method, contract 3.7). Thread: UI (the presenter itself is pure).
"""

from __future__ import annotations

import dataclasses
import functools
import ntpath
import posixpath
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Final, Literal, cast

from tinyh5.core.util import MiB, fmt_bytes
from tinyh5.services.errorinfo import ErrorInfo
from tinyh5.ui.theme import log_override_error

__all__ = [
    "CLOSE",
    "COPY_DETAILS",
    "CORRUPT_OPEN_HINT",
    "GOTO_PARENT",
    "INTERNAL_PRESENTED",
    "RAISE_BUDGET",
    "REFRESH",
    "REMOVE",
    "REOPEN",
    "RESTART_WORKER",
    "RETRY",
    "UNREACHABLE_KIND",
    "Context",
    "ErrorPresenter",
    "Presentation",
    "budget_raise",
    "guarded",
    "raise_label",
    "without_settings",
]

type Context = Literal["file", "object", "attr", "page"]

# Action ids (contract 4.11). Every id has exactly one handler, wired by whoever shows it.
RETRY: Final = "retry"
REMOVE: Final = "remove"
REFRESH: Final = "refresh"
CLOSE: Final = "close"
REOPEN: Final = "reopen"
RAISE_BUDGET: Final = "raise_budget"
RESTART_WORKER: Final = "restart_worker"
GOTO_PARENT: Final = "goto_parent"
COPY_DETAILS: Final = "copy_details"

#: ``ErrorInfo.kind`` of the "not responding" state the liveness check reports with no
#: exception (``FileStateEvent(state="unreachable")``); build it with ``plain_error``.
UNREACHABLE_KIND: Final = "FileUnreachable"
#: Message of an internal error (``ErrorInfo.internal``: a bug, not a file problem).
INTERNAL_PRESENTED: Final = "TinyH5 hit an internal error. The rest of the app keeps working."
#: Hint of a file that cannot be opened because it is damaged. Core's ``CorruptFileError`` hint
#: ("Other objects in the file may still be readable.") is for one object of an open file.
CORRUPT_OPEN_HINT: Final = (
    "Its header or root group cannot be read, so nothing in it can be shown. "
    "A fresh copy of the file may open."
)
_CORRUPT_OBJECT_HINT: Final = "Other objects in the file may still be readable."

_SETTINGS_ENDING: Final = re.compile(r",?\s+or\s+raise\s+the\s+memory\s+budget\s+in\s+Settings\.")
_SETTINGS_SENTENCE: Final = re.compile(r"[^.!?]*\bSettings\b[^.!?]*[.!?]?\s*")
_RAISE_ENDING: Final = ", or read it once with a temporary budget raise."


@dataclass(frozen=True, slots=True)
class Presentation:
    """What a panel shows for an error (the attributes ``ErrorState`` reads)."""

    title: str
    message: str
    hint: str | None
    severity: Literal["warning", "error"]
    icon: str
    actions: tuple[tuple[str, str], ...]  #: (action id, button label)
    details: str  #: the technical text behind the Details toggle
    copy_text: str  #: what the Copy button puts on the clipboard


def without_settings(text: str, *, offers_raise: bool) -> str:
    """``text`` with core's "raise the memory budget in Settings" ending rewritten (M2 has no
    Settings dialog): ", or read it once with a temporary budget raise." when the presentation
    offers [raise_budget], else ".". Any other sentence naming Settings is dropped."""
    text = _SETTINGS_ENDING.sub(_RAISE_ENDING if offers_raise else ".", text)
    if "Settings" in text:
        text = _SETTINGS_SENTENCE.sub("", text).strip()
    return text


def _round_up_mib(n: int) -> int:
    return -(-n // MiB) * MiB


def budget_raise(error: ErrorInfo) -> int | None:
    """The temporary budget raise that lets a refused read fit: ``extra.required_raise`` when
    core computed it, else ``needed - available``; rounded up to 1 MiB. ``None`` when neither
    is known (or the difference is not positive). An 80 MiB attribute refused with 74.7 MB free
    had ``required_raise`` None [C10]."""
    required = error.get("required_raise")
    if isinstance(required, int) and required > 0:
        return _round_up_mib(required)
    needed, available = error.get("needed"), error.get("available")
    if isinstance(needed, int) and isinstance(available, int) and needed > available:
        return _round_up_mib(needed - available)
    return None


def raise_label(nbytes: int) -> str:
    """Label of the [raise_budget] action: "Read with a temporary 80 MB raise"."""
    return f"Read with a temporary {fmt_bytes(nbytes)} raise"


def _file_name(error: ErrorInfo) -> str:
    path = error.file_path
    if not path:
        extra = error.get("path")
        path = extra if isinstance(extra, str) else None
    if not path:
        return "the file"
    stripped = path.rstrip("/\\")
    name = ntpath.basename(stripped) if "\\" in stripped else posixpath.basename(stripped)
    return name or path


@dataclass(frozen=True, slots=True)
class _Text:
    title: str
    message: str
    hint: str | None
    severity: Literal["warning", "error"]
    icon: str
    actions: tuple[tuple[str, str], ...]


_COPY: Final = ((COPY_DETAILS, "Copy Details"),)
_RETRY: Final = ((RETRY, "Retry"),)
_OPEN_FAILED: Final = ((REMOVE, "Close"), (RETRY, "Try Again"))
_GENERIC_TITLES: Final[dict[Context, str]] = {
    "file": "Cannot open the file",
    "object": "Cannot read this object",
    "attr": "Cannot read this attribute",
    "page": "Cannot list the links of this group",
}


def _text(error: ErrorInfo, context: Context) -> _Text:
    kind = error.kind
    name = _file_name(error)
    actions: tuple[tuple[str, str], ...]
    message = error.user_message
    hint = error.hint
    if error.internal:
        actions = (*_OPEN_FAILED, *_COPY) if context == "file" else _COPY
        return _Text("Internal error", INTERNAL_PRESENTED, None, "error", "error", actions)
    if context == "file" or kind in ("NotHDF5Error", "FileOpenError"):
        if kind == "CorruptFileError" and hint in (None, _CORRUPT_OBJECT_HINT):
            hint = CORRUPT_OPEN_HINT  # nothing of the file is open: no other objects to read
        return _Text(f"Cannot open '{name}'", message, hint, "error", "error", _OPEN_FAILED)
    if kind == "CorruptFileError":
        hint = hint or "Other objects in the file may still be readable."
        return _Text("Part of this file is damaged", message, hint, "error", "error", _RETRY)
    if kind == "FileChangedError":
        hint = hint or "Use Refresh to read the file again."
        actions = ((REFRESH, "Refresh File"), (CLOSE, "Close File"))
        return _Text(f"'{name}' changed on disk", message, hint, "warning", "warning", actions)
    if kind == "FileGoneError":
        # Reopen only where the path is known to exist again: the window's file banner offers
        # it after a stat probe (7.5); a panel cannot know.
        hint = "Close the file. The banner above offers Reopen once the file is back."
        actions = ((CLOSE, "Close File"),)
        return _Text(f"'{name}' is no longer there", message, hint, "error", "error", actions)
    if kind == UNREACHABLE_KIND:
        return _Text(
            f"'{name}' is not responding",
            message or f"'{name}' is not responding (slow or network storage).",
            hint or "TinyH5 checks again every 5 s.",
            "warning",
            "warning",
            ((CLOSE, "Close File"),),
        )
    if kind == "BrokenLinkError":
        return _Text("Broken link", message, hint, "warning", "broken_link", _COPY)
    if kind == "LinkedFileError":
        return _Text("A linked file cannot be used", message, hint, "error", "error", _RETRY)
    if kind == "ObjectNotFoundError":
        actions = ((GOTO_PARENT, "Go to Enclosing Group"),)
        return _Text("Nothing at this path", message, hint, "error", "error", actions)
    if kind == "FilterUnavailableError":
        return _Text("Filter not available", message, hint, "warning", "warning", _COPY)
    if kind == "ChunkTooLargeError":
        amount = budget_raise(error)
        actions = ((RAISE_BUDGET, raise_label(amount)),) if amount is not None else _COPY
        return _Text("Chunk too large for memory budget", message, hint, "error", "error", actions)
    if kind == "BudgetExceededError":
        amount = budget_raise(error) if context == "attr" else None
        actions = ((RAISE_BUDGET, raise_label(amount)),) if amount is not None else _RETRY
        return _Text("Not enough memory budget", message, hint, "error", "error", actions)
    if kind == "UnsupportedDtypeError":
        return _Text("Values cannot be displayed", message, hint, "warning", "warning", _COPY)
    if kind == "WorkerCrashed":
        hint = hint or "TinyH5 restarted it. Try again."
        return _Text("Background worker stopped", message, hint, "error", "error", _RETRY)
    if kind == "WorkerUnavailable":
        hint = hint or "Restart it, or reopen the file."
        actions = ((RESTART_WORKER, "Restart Background Worker"),)
        return _Text("Background work stopped", message, hint, "warning", "warning", actions)
    if kind == "UnreadableAttribute":
        return _Text("Cannot read this attribute", message, hint, "error", "error", _COPY)
    return _Text(_GENERIC_TITLES[context], message, hint, "error", "error", _RETRY)


def _details(error: ErrorInfo) -> str:
    """The technical one-liner, then the traceback (each only when present)."""
    parts = [error.detail.strip()] if error.detail.strip() else []
    technical = error.technical.rstrip("\n")
    if technical and technical not in parts:
        parts.append(technical)
    return "\n\n".join(parts)


class ErrorPresenter:
    """``ErrorInfo`` -> :class:`Presentation` (pure; any thread)."""

    @staticmethod
    def present(error: ErrorInfo, *, context: Context) -> Presentation:
        """The presentation of ``error`` raised in ``context`` (table of contract 7.5)."""
        if context not in _GENERIC_TITLES:
            raise ValueError(f"unknown error context {context!r}")
        text = _text(error, context)
        offers_raise = any(action == RAISE_BUDGET for action, _ in text.actions)

        def clean(value: str) -> str:
            return without_settings(value, offers_raise=offers_raise)

        hint = clean(text.hint) if text.hint else None
        ending = _RAISE_ENDING if offers_raise else "."
        if error.hint and text.hint != error.hint:  # a core hint replaced: copy the shown one
            error = dataclasses.replace(error, hint=text.hint)
        return Presentation(
            title=clean(text.title),
            message=clean(text.message),
            hint=hint or None,
            severity=text.severity,
            icon=text.icon,
            actions=text.actions,
            details=_SETTINGS_ENDING.sub(ending, _details(error)),
            # ErrorInfo.full_text() (message, hint, detail, traceback) with the hint rewritten
            copy_text=_SETTINGS_ENDING.sub(ending, error.full_text()),
        )


def guarded[F: Callable[..., Any]](fn: F) -> F:
    """Decorate a UI slot or override so an exception is logged (once per class and method,
    ``log_override_error``) instead of escaping into Qt; the call then returns ``None``."""

    @functools.wraps(fn)
    def wrapper(self: object, *args: Any, **kwargs: Any) -> Any:
        try:
            return fn(self, *args, **kwargs)
        except Exception:
            log_override_error(self, fn.__name__)
            return None

    return cast("F", wrapper)
