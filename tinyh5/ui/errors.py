"""Error presentation: an :class:`~tinyh5.services.errorinfo.ErrorInfo` as the text, icon and
actions a panel shows (contract 4.11, 7.5).

:meth:`ErrorPresenter.present` maps an error and the context it happened in (``"file"``: a
failed open; ``"object"``: inspecting or summarising an object; ``"attr"``: reading an
attribute value; ``"page"``: listing a group's links; ``"data"``: reading a dataset's values
for the data grid, M3; ``"plot"``: reading or scanning a dataset's values for its plot, M4;
``"image"``: reading a dataset's pixels for the Image tab, ``"export"``: exporting its values to
a file, ``"stats"``: scanning a column for its statistics, M5a; ``"search"``: searching a whole
file in the background worker, 5b) to a :class:`Presentation`.
Panels show it with ``ErrorState`` or a ``Banner`` and wire each action id to exactly one
handler:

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

No presented text mentions Settings. The Settings dialog exists since Milestone 5b (its Memory
page sets the budget), but core hints that send the user there (``BUDGET_HINT``,
``cost.OUTPUT_HINT``, the virtual-dataset hint) end in ", or raise the memory budget in
Settings."; the presenter still rewrites that ending to ", or read it once with a temporary
budget raise." when it offers ``raise_budget``, else to ".", until the user decides whether
memory messages should name the dialog (CHANGELOG, Milestone 5b, Known limitations).

The data context (M3 contract 4.5.5 and lead note 13 L-1): ``ChunkTooLargeError`` and
``BudgetExceededError`` offer [raise_budget] with :func:`budget_raise`'s amount in three bands
of this computer's memory ceiling, given as ``raise_room`` / ``raise_warn_room`` (the panel
computes them with :func:`raise_room` and :func:`raise_warn_room` from the budget's total and
:func:`memory_ceiling_bytes`; ``None`` leaves that limit out):

* raise ≤ ``raise_warn_room``: the offer;
* ``raise_warn_room`` < raise ≤ ``raise_room`` (budget plus raise between 75 % and 90 % of the
  ceiling): the offer, and the message gains :data:`RAISE_WARN_SENTENCE`;
* raise > ``raise_room``: no raise (only Copy Details) and the hint
  :data:`RAISE_REFUSED_HINT` ("Reading one chunk needs 4.0 GB; this computer has 4.0 GB.").

The M2 contexts ignore the two limits and keep their M2 offers.

The plot context (M4 contract 4.5.4 [UX17]) is the data context with its own words: the generic
title "Cannot plot these values", and the [raise_budget] label "Plot with a temporary {size}
raise" (:func:`raise_label` with ``verb="Plot"``); the three raise bands and
``BudgetExceededError``'s raise offer apply to it as they do to ``"data"``.

Milestone 5a (contract 4.5 #5) adds three more contexts that read a dataset's values, each with
its generic title and raise verb, and the same raise bands and ``BudgetExceededError`` offer:

==========  ===================================  ===========================================
context     generic title                        [raise_budget] label
==========  ===================================  ===========================================
``image``   "Cannot show this image"             "Show with a temporary {size} raise"
``export``  "Cannot export these values"         "Export with a temporary {size} raise"
``stats``   "Cannot compute these statistics"    "Compute with a temporary {size} raise"
==========  ===================================  ===========================================

Milestone 5b (contract 4.5 #2, 5.1) adds the ``"search"`` context: generic title "Cannot search
this file", and every [retry] it offers is labelled "Search Again" (the pane starts the search
again; a file the worker cannot open offers "Close" and "Search Again"). It is not a value
context: a search reads no values and is never refused for memory with a raise (5b 3.8), so no
[raise_budget] is offered in it, not even for a ``ChunkTooLargeError`` (which the other contexts
answer with a raise) or a ``BudgetExceededError`` (answered with "Search Again").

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

from tinyh5.core import sysmem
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
    "RAISE_REFUSED_HINT",
    "RAISE_SHARE",
    "RAISE_WARN_SENTENCE",
    "RAISE_WARN_SHARE",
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
    "memory_ceiling_bytes",
    "raise_label",
    "raise_room",
    "raise_warn_room",
    "without_settings",
]

type Context = Literal[
    "file", "object", "attr", "page", "data", "plot", "image", "export", "stats", "search"
]

#: Contexts that read a dataset's values: the raise bands of 13 L-1 and a raise offered for a
#: ``BudgetExceededError`` (M3 4.5.5, M4 4.5.4, M5a 4.5 #5).
_VALUE_CONTEXTS: Final[frozenset[str]] = frozenset({"data", "plot", "image", "export", "stats"})
#: The verb of the [raise_budget] label per context ("Read" for the others): "Plot with a
#: temporary 3.5 GB raise" (M4 4.5.4), "Show ..." (the Image tab, M5a 5.1), "Export ..." (5.3),
#: "Compute ..." (the statistics pane, 5.2).
_RAISE_VERBS: Final[dict[str, str]] = {
    "plot": "Plot",
    "image": "Show",
    "export": "Export",
    "stats": "Compute",
}
#: Contexts that never offer [raise_budget]: a search reads no dataset values and is never
#: refused for memory with a raise (5b contract 3.8, 4.5 #2).
_NO_RAISE_CONTEXTS: Final[frozenset[str]] = frozenset({"search"})
#: The [retry] label per context ("Retry" for the others): the search pane's "Search Again" (5.1).
_RETRY_LABELS: Final[dict[str, str]] = {"search": "Search Again"}

#: A temporary raise is offered while the budget plus the raise stays within this share of the
#: computer's memory ceiling (M3 lead note 13 L-1: "unless the read would need more than 90 %").
RAISE_SHARE: Final = 0.9
#: Above this share the offer carries :data:`RAISE_WARN_SENTENCE` (13 L-1).
RAISE_WARN_SHARE: Final = 0.75
#: Added to the message of an offer in the warning band; ``{ram}`` is the ceiling.
RAISE_WARN_SENTENCE: Final = (
    "This raise uses most of this computer's memory ({ram}); other apps may slow down until "
    "you stop it."
)
#: The hint of a refusal whose raise exceeds :func:`raise_room` (no raise is offered).
RAISE_REFUSED_HINT: Final = "Reading one chunk needs {peak}; this computer has {ram}."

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


def raise_label(nbytes: int, verb: str = "Read") -> str:
    """Label of the [raise_budget] action: "Read with a temporary 80 MB raise" (the plot
    context passes ``verb="Plot"``: "Plot with a temporary 3.5 GB raise"; the image, export
    and statistics contexts "Show", "Export" and "Compute")."""
    return f"{verb} with a temporary {fmt_bytes(nbytes)} raise"


def memory_ceiling_bytes() -> int:
    """This computer's memory for the raise bands: ``core.sysmem.memory_ceiling_bytes()``,
    looked up at each call (physical RAM, lowered to a cgroup limit on Linux). Tests may patch
    this name or the core one."""
    return sysmem.memory_ceiling_bytes()


def raise_room(budget_total: int, ceiling: int) -> int:
    """The largest temporary raise offered with a budget of ``budget_total`` bytes on a
    computer with ``ceiling`` bytes: ``max(0, int(RAISE_SHARE × ceiling) - budget_total)``."""
    return max(0, int(RAISE_SHARE * ceiling) - int(budget_total))


def raise_warn_room(budget_total: int, ceiling: int) -> int:
    """The largest raise offered without the memory warning:
    ``max(0, int(RAISE_WARN_SHARE × ceiling) - budget_total)``."""
    return max(0, int(RAISE_WARN_SHARE * ceiling) - int(budget_total))


#: The peak a refused read needed, from core's cost description ("needs about 4.0 GB: ...").
_NEEDS_RE: Final = re.compile(r"\bneeds (?:about )?(\d[\d.,]*\s?[KMGTPE]?B)\b")


def _peak_text(error: ErrorInfo) -> str | None:
    """What the refused read needed at its peak, as shown text: the cost description's figure,
    else ``needed``, else the one chunk's decoded size; ``None`` when nothing says."""
    match = _NEEDS_RE.search(error.detail or "")
    if match:
        return match.group(1)
    for key in ("needed", "chunk_bytes"):
        value = error.get(key)
        if isinstance(value, int) and value > 0:
            return fmt_bytes(value)
    return None


def _with_sentence(message: str, sentence: str) -> str:
    """``message`` followed by ``sentence`` (a full stop added when the message has none)."""
    message = message.rstrip()
    if not message:
        return sentence
    if message[-1] not in ".!?":
        message += "."
    return f"{message} {sentence}"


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
_OPEN_FAILED: Final = ((REMOVE, "Close"), (RETRY, "Try Again"))
_GENERIC_TITLES: Final[dict[Context, str]] = {
    "file": "Cannot open the file",
    "object": "Cannot read this object",
    "attr": "Cannot read this attribute",
    "page": "Cannot list the links of this group",
    "data": "Cannot read these values",
    "plot": "Cannot plot these values",
    "image": "Cannot show this image",
    "export": "Cannot export these values",
    "stats": "Cannot compute these statistics",
    "search": "Cannot search this file",
}


def _raise_bands(
    text: _Text, error: ErrorInfo, raise_room: int | None, raise_warn_room: int | None
) -> _Text:
    """The value contexts' raise offer within this computer's memory (13 L-1): kept, kept with
    the warning sentence, or replaced by the "this computer has" hint and Copy Details."""
    if not any(action == RAISE_BUDGET for action, _ in text.actions):
        return text
    amount = budget_raise(error)
    if amount is None:
        return text
    if raise_room is not None and amount > raise_room:
        ram = fmt_bytes(memory_ceiling_bytes())
        peak = _peak_text(error)
        if peak is None:
            hint = f"Reading one chunk needs more memory than is free; this computer has {ram}."
        else:
            hint = RAISE_REFUSED_HINT.format(peak=peak, ram=ram)
        return dataclasses.replace(text, hint=hint, actions=_COPY)
    if raise_warn_room is not None and amount > raise_warn_room:
        sentence = RAISE_WARN_SENTENCE.format(ram=fmt_bytes(memory_ceiling_bytes()))
        return dataclasses.replace(text, message=_with_sentence(text.message, sentence))
    return text


def _text(error: ErrorInfo, context: Context) -> _Text:
    kind = error.kind
    verb = _RAISE_VERBS.get(context, "Read")
    name = _file_name(error)
    actions: tuple[tuple[str, str], ...]
    message = error.user_message
    hint = error.hint
    # [retry] with the context's label: "Search Again" in the search pane (5b 5.1)
    retry: tuple[tuple[str, str], ...] = ((RETRY, _RETRY_LABELS.get(context, "Retry")),)
    may_raise = context not in _NO_RAISE_CONTEXTS
    if error.internal:
        actions = (*_OPEN_FAILED, *_COPY) if context == "file" else _COPY
        return _Text("Internal error", INTERNAL_PRESENTED, None, "error", "error", actions)
    if context == "file" or kind in ("NotHDF5Error", "FileOpenError"):
        if kind == "CorruptFileError" and hint in (None, _CORRUPT_OBJECT_HINT):
            hint = CORRUPT_OPEN_HINT  # nothing of the file is open: no other objects to read
        actions = _OPEN_FAILED
        if context in _RETRY_LABELS:  # the worker could not open it for a search: "Search Again"
            actions = (_OPEN_FAILED[0], *retry)
        return _Text(f"Cannot open '{name}'", message, hint, "error", "error", actions)
    if kind == "CorruptFileError":
        hint = hint or "Other objects in the file may still be readable."
        return _Text("Part of this file is damaged", message, hint, "error", "error", retry)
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
        return _Text("A linked file cannot be used", message, hint, "error", "error", retry)
    if kind == "ObjectNotFoundError":
        actions = ((GOTO_PARENT, "Go to Enclosing Group"),)
        return _Text("Nothing at this path", message, hint, "error", "error", actions)
    if kind == "FilterUnavailableError":
        return _Text("Filter not available", message, hint, "warning", "warning", _COPY)
    if kind == "ChunkTooLargeError":
        amount = budget_raise(error) if may_raise else None
        if amount is not None:
            actions = ((RAISE_BUDGET, raise_label(amount, verb)),)
        else:
            actions = _COPY if may_raise else retry
        return _Text("Chunk too large for memory budget", message, hint, "error", "error", actions)
    if kind == "BudgetExceededError":
        amount = budget_raise(error) if context in ("attr", *_VALUE_CONTEXTS) else None
        actions = ((RAISE_BUDGET, raise_label(amount, verb)),) if amount is not None else retry
        return _Text("Not enough memory budget", message, hint, "error", "error", actions)
    if kind == "UnsupportedDtypeError":
        return _Text("Values cannot be displayed", message, hint, "warning", "warning", _COPY)
    if kind == "WorkerCrashed":
        hint = hint or "TinyH5 restarted it. Try again."
        return _Text("Background worker stopped", message, hint, "error", "error", retry)
    if kind == "WorkerUnavailable":
        hint = hint or "Restart it, or reopen the file."
        actions = ((RESTART_WORKER, "Restart Background Worker"),)
        return _Text("Background work stopped", message, hint, "warning", "warning", actions)
    if kind == "UnreadableAttribute":
        return _Text("Cannot read this attribute", message, hint, "error", "error", _COPY)
    return _Text(_GENERIC_TITLES[context], message, hint, "error", "error", retry)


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
    def present(
        error: ErrorInfo,
        *,
        context: Context,
        raise_room: int | None = None,
        raise_warn_room: int | None = None,
    ) -> Presentation:
        """The presentation of ``error`` raised in ``context`` (table of contract 7.5; the
        data context of M3 4.5.5; the plot context of M4 4.5.4; the image, export and stats
        contexts of M5a 4.5 #5; the search context of 5b 4.5 #2). ``raise_room`` /
        ``raise_warn_room`` bound the temporary raise of the contexts that read values (module
        notes; ``None``: no such bound)."""
        if context not in _GENERIC_TITLES:
            raise ValueError(f"unknown error context {context!r}")
        text = _text(error, context)
        if context in _VALUE_CONTEXTS:
            banded = _raise_bands(text, error, raise_room, raise_warn_room)
            if banded.message != text.message:  # the raise warning: Copy carries it too
                error = dataclasses.replace(error, user_message=banded.message)
            text = banded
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
