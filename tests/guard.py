"""Runtime half of the read-path guard.

While installed, every Python-level way of reading dataset values through h5py raises
:class:`ReadPathViolation` unless ``tinyh5/core/slicer.py`` is on the call stack, with no frame
of a non-reader module (``core/tables.py``, ``core/linkwalk.py``) nearer than the Slicer's.
Tests that need reference values read them inside :func:`allow_direct_reads`. Every guarded
call is also counted, so a test can assert that an operation read no data at all.

h5py's Cython fast path (``_selector.Reader``) and ``DatasetID.read`` cannot be patched; the
static half of the guard (rule R4 of ``tests/architecture.py``, run by
``tests/test_architecture.py``) forbids reaching them outside the Slicer: under ``tinyh5/core/``
it refuses every ``.read`` whose receiver is not an attribute id, an open file, the Slicer or
``self``, since a DatasetID can come back from any h5py call under any name.
"""

from __future__ import annotations

import contextlib
import functools
import os
import sys
import threading
from collections import Counter
from collections.abc import Callable, Iterator
from types import FrameType
from typing import Any

import h5py
import h5py._hl.dataset as _hl_dataset

SLICER_SUFFIX = os.path.join("tinyh5", "core", "slicer.py")
#: Modules that read no values (Milestone 5b rule 64, R4's non-readers) although they run beneath
#: the Slicer (``Slicer.info``/``read`` call ``core.tables``): a read made by one of their
#: frames nearer than the Slicer's is theirs, not the Slicer's, and is refused.
NON_READER_SUFFIXES = (
    os.path.join("tinyh5", "core", "tables.py"),
    os.path.join("tinyh5", "core", "linkwalk.py"),
)


class ReadPathViolation(AssertionError):
    """Dataset values were read outside tinyh5/core/slicer.py."""


_state = threading.local()
_counts: Counter[str] = Counter()
_counts_lock = threading.Lock()
_originals: dict[tuple[type, str], Any] = {}

GUARDED: tuple[tuple[type, str], ...] = (
    (h5py.Dataset, "__getitem__"),
    (h5py.Dataset, "read_direct"),
    (h5py.Dataset, "__iter__"),
    (h5py.Dataset, "__array__"),
    (h5py.Dataset, "fields"),
    (h5py.Dataset, "astype"),
    (h5py.Dataset, "asstr"),
    (_hl_dataset.FieldsView, "__getitem__"),
    (_hl_dataset.AsTypeView, "__getitem__"),
    (_hl_dataset.AsStrView, "__getitem__"),
)


def _caller_is_slicer() -> bool:
    if getattr(_state, "depth", 0) > 0:
        return True
    frame: FrameType | None = sys._getframe(2)
    while frame is not None:
        name = frame.f_code.co_filename
        if name.endswith(NON_READER_SUFFIXES):
            return False
        if name.endswith(SLICER_SUFFIX):
            return True
        frame = frame.f_back
    return False


def _wrap(cls: type, name: str, original: Callable[..., Any]) -> Callable[..., Any]:
    qualname = f"{cls.__name__}.{name}"

    @functools.wraps(original)
    def guarded(*args: Any, **kwargs: Any) -> Any:
        with _counts_lock:
            _counts[qualname] += 1
        if not _caller_is_slicer():
            caller = sys._getframe(1).f_code
            raise ReadPathViolation(
                f"{qualname} called outside tinyh5/core/slicer.py "
                f"(from {caller.co_filename}:{caller.co_name})"
            )
        return original(*args, **kwargs)

    return guarded


def install() -> None:
    """Patch h5py's read methods. Idempotent."""
    for cls, name in GUARDED:
        if (cls, name) in _originals:
            continue
        original = cls.__dict__[name]
        _originals[(cls, name)] = original
        setattr(cls, name, _wrap(cls, name, original))


def uninstall() -> None:
    for (cls, name), original in list(_originals.items()):
        setattr(cls, name, original)
        del _originals[(cls, name)]


def is_installed() -> bool:
    return bool(_originals)


@contextlib.contextmanager
def allow_direct_reads() -> Iterator[None]:
    """Let the current thread read dataset values directly (for test reference values)."""
    _state.depth = getattr(_state, "depth", 0) + 1
    try:
        yield
    finally:
        _state.depth -= 1


def read_counts() -> dict[str, int]:
    """Guarded calls so far, by ``Class.method`` (allowed calls included)."""
    with _counts_lock:
        return dict(_counts)


def reset_read_counts() -> None:
    with _counts_lock:
        _counts.clear()
