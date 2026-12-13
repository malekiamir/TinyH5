"""Plain error records that cross threads and processes (Qt-free).

Core raises :class:`~tinyh5.core.errors.TinyH5Error` subclasses whose traceback frames and
``__cause__``/``__context__`` chains keep h5py ids alive (``_guard`` chains the original h5py
exception). Dropping such an exception on the UI thread while the I/O thread holds h5py's
process-wide lock blocked 78-87 ms [G3][G4], so every exception is converted where it was
raised (I/O thread or worker child) into an :class:`ErrorInfo` holding only strings and
numbers, and the exception is stripped of its frames and chain.
"""

from __future__ import annotations

import traceback
from dataclasses import dataclass
from typing import Final

from tinyh5.core.cost import required_raise
from tinyh5.core.errors import TinyH5Error, describe_exception

__all__ = ["INTERNAL_MESSAGE", "ErrorInfo", "ExtraValue", "error_info", "plain_error"]

type ExtraValue = str | int | float | None

#: ``user_message`` of an error that is not a :class:`TinyH5Error` (a bug).
INTERNAL_MESSAGE: Final = "TinyH5 hit an internal error."

#: Attributes copied from the exception into :attr:`ErrorInfo.extra` when present and plain.
#: ``required_raise`` is read through :func:`tinyh5.core.cost.required_raise`.
_EXTRA_ATTRS: Final = (
    "chunk_bytes",
    "budget_bytes",
    "needed",
    "available",
    "account",
    "filter_id",
    "filter_name",
    "detected_format",
    "target",
    "reason",
    "errno",
    "path",
    "where",
    "link_path",
)


@dataclass(frozen=True, slots=True)
class ErrorInfo:
    """What went wrong, as plain data: safe to keep, pickle, show and drop on any thread."""

    kind: str  #: exception class name, e.g. "FileChangedError", "WorkerCrashed"
    user_message: str  #: TinyH5Error.user_message, or INTERNAL_MESSAGE
    hint: str | None
    detail: str  #: technical one-liner (TinyH5Error.detail)
    technical: str  #: formatted traceback text, for Details/Copy
    internal: bool  #: not a TinyH5Error: a bug
    file_path: str | None = None
    object_path: str | None = None
    extra: tuple[tuple[str, ExtraValue], ...] = ()

    def get(self, key: str) -> ExtraValue:
        """The extra value named ``key`` (``None`` when absent)."""
        for name, value in self.extra:
            if name == key:
                return value
        return None

    def full_text(self) -> str:
        """Message, hint, detail and technical text joined for the Copy button."""
        parts = [self.user_message]
        if self.hint:
            parts.append(self.hint)
        if self.detail:
            parts.append(self.detail)
        if self.technical:
            parts.append(self.technical.rstrip("\n"))
        return "\n\n".join(parts)


def _plain(value: object) -> bool:
    return value is None or (type(value) in (str, int, float))


def _extras(exc: BaseException) -> tuple[tuple[str, ExtraValue], ...]:
    out: list[tuple[str, ExtraValue]] = []
    raise_bytes = required_raise(exc)
    if raise_bytes is not None:
        out.append(("required_raise", raise_bytes))
    for name in _EXTRA_ATTRS:
        try:
            value = getattr(exc, name)
        except Exception:  # noqa: S112  a property of a foreign exception may raise
            continue
        if isinstance(value, bool):  # bool is an int subclass; keep it as an int
            value = int(value)
        if _plain(value):
            out.append((name, value))
    return tuple(out)


def strip_exception(exc: BaseException) -> None:
    """Clear the frames and drop the traceback, cause and context of ``exc`` and of every
    exception chained to it (iteratively: chains can be long), so nothing it referenced
    (h5py ids in frame locals) stays alive through it [G4]."""
    seen: set[int] = set()
    stack: list[BaseException] = [exc]
    while stack:
        current = stack.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        stack.extend(c for c in (current.__cause__, current.__context__) if c is not None)
        if isinstance(current, BaseExceptionGroup):
            stack.extend(current.exceptions)
        tb = current.__traceback__
        if tb is not None:
            traceback.clear_frames(tb)  # frames still executing are skipped by clear_frames
        current.__traceback__ = None
        current.__cause__ = None
        current.__context__ = None


def error_info(
    exc: BaseException, *, file_path: str | None = None, object_path: str | None = None
) -> ErrorInfo:
    """Convert ``exc`` into an :class:`ErrorInfo` and strip it (:func:`strip_exception`).

    Thread: the thread that caught ``exc`` (the I/O thread or the worker child), never the UI
    thread for core errors. ``technical`` is the full formatted traceback including the chain,
    taken before the frames are cleared.
    """
    try:
        technical = "".join(traceback.format_exception(exc))
    except Exception as fmt_exc:  # a broken __str__ must not lose the error
        technical = f"{type(exc).__name__} (traceback unavailable: {type(fmt_exc).__name__})"
    if isinstance(exc, TinyH5Error):
        info = ErrorInfo(
            kind=type(exc).__name__,
            user_message=str(exc.user_message),
            hint=exc.hint,
            detail=str(exc.detail or ""),
            technical=technical,
            internal=False,
            file_path=file_path,
            object_path=object_path,
            extra=_extras(exc),
        )
    else:
        try:
            detail = describe_exception(exc)
        except Exception:
            detail = type(exc).__name__
        info = ErrorInfo(
            kind=type(exc).__name__,
            user_message=INTERNAL_MESSAGE,
            hint=None,
            detail=detail,
            technical=technical,
            internal=True,
            file_path=file_path,
            object_path=object_path,
            extra=_extras(exc),
        )
    strip_exception(exc)
    return info


def plain_error(
    kind: str, user_message: str, *, hint: str | None = None, detail: str = ""
) -> ErrorInfo:
    """An :class:`ErrorInfo` made by the services themselves (worker crash, worker
    unavailable, an attribute row's error text) rather than converted from an exception."""
    return ErrorInfo(
        kind=kind,
        user_message=user_message,
        hint=hint,
        detail=detail,
        technical="",
        internal=False,
    )
