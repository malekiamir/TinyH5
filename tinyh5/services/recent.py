"""Recent files: an ordered, deduplicated list of at most ten paths (Qt-free, UI thread).

Paths are made absolute when added; two paths that differ only in what ``os.path.normcase``
folds (case and slashes on Windows) are the same entry. The most recent entry comes first.
Existence is never checked here: the welcome page asks the stat probe and shows
:class:`RecentEntry` values with ``exists`` filled in when it answers.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

__all__ = ["MAX_RECENT", "RecentEntry", "RecentFiles"]

MAX_RECENT: Final = 10


def _identity(path: str) -> str:
    return os.path.normcase(path)


def _absolute(path: object) -> str | None:
    """``os.path.abspath(path)``, or None for a value that cannot be a path."""
    if not isinstance(path, str) or not path or "\0" in path:
        return None
    try:
        return os.path.abspath(path)
    except (OSError, ValueError):  # e.g. the working directory was deleted
        return None


@dataclass(frozen=True, slots=True)
class RecentEntry:
    """A recent file as the welcome page shows it; ``exists`` is None until the probe answers
    (or when it timed out)."""

    path: str
    exists: bool | None


class RecentFiles:
    """Most-recent-first list of absolute paths, deduplicated by ``normcase``, capped at
    :data:`MAX_RECENT` (UI thread)."""

    def __init__(self, paths: Sequence[str] = ()) -> None:
        self._paths: list[str] = []
        seen: set[str] = set()
        for raw in paths:
            path = _absolute(raw)
            if path is None or _identity(path) in seen:
                continue
            seen.add(_identity(path))
            self._paths.append(path)
            if len(self._paths) == MAX_RECENT:
                break

    def add(self, path: str) -> list[str]:
        """Put ``path`` (made absolute) first, dropping an older equal entry and anything past
        the tenth; returns the new list. An empty or invalid path changes nothing."""
        absolute = _absolute(path)
        if absolute is not None:
            key = _identity(absolute)
            rest = [p for p in self._paths if _identity(p) != key]
            self._paths = [absolute, *rest][:MAX_RECENT]
        return self.paths()

    def remove(self, path: str) -> list[str]:
        """Drop the entry equal to ``path`` (if any); returns the new list."""
        absolute = _absolute(path)
        if absolute is not None:
            key = _identity(absolute)
            self._paths = [p for p in self._paths if _identity(p) != key]
        return self.paths()

    def paths(self) -> list[str]:
        """A copy of the list, most recent first."""
        return list(self._paths)

    def __len__(self) -> int:
        return len(self._paths)
