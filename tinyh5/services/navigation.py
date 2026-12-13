"""Back/forward history of visited objects (pure; Qt-free).

:class:`History` is used on the UI thread only by ``ui.navigation.NavigationController``, which
decides what is pushed (``visit``) and what updates the transient keyboard entry
(``replace``); this module only keeps the list consistent:

* ``visit`` is a no-op when the entry equals the current one, otherwise it drops the forward
  entries and appends; the oldest entries go beyond ``limit``;
* ``back`` / ``forward`` move the cursor without changing the list;
* ``drop_file`` removes a closed file's entries, collapses the neighbours that became equal
  and keeps the cursor on the nearest surviving entry at or before it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

__all__ = ["DEFAULT_LIMIT", "History", "NavEntry"]

#: Entries kept by default (product decision).
DEFAULT_LIMIT: Final = 100


@dataclass(frozen=True, slots=True)
class NavEntry:
    """One visited location: an object path in an open file."""

    file_id: int
    path: str


class History:
    """Browser-style history with a cursor (UI thread only)."""

    __slots__ = ("_entries", "_index", "_limit")

    def __init__(self, limit: int = DEFAULT_LIMIT) -> None:
        if limit < 1:
            raise ValueError(f"a history keeps at least one entry, got limit={limit}")
        self._limit = limit
        self._entries: list[NavEntry] = []
        self._index = -1  # cursor into _entries; -1 when empty

    def __len__(self) -> int:
        return len(self._entries)

    @property
    def limit(self) -> int:
        return self._limit

    def entries(self) -> list[NavEntry]:
        """A copy of the entries, oldest first."""
        return list(self._entries)

    def visit(self, entry: NavEntry) -> None:
        """Push ``entry`` after the current one, dropping the forward entries (no-op when it
        equals the current entry)."""
        if self.current() == entry:
            return
        del self._entries[self._index + 1 :]
        self._entries.append(entry)
        overflow = len(self._entries) - self._limit
        if overflow > 0:
            del self._entries[:overflow]
        self._index = len(self._entries) - 1

    def replace(self, entry: NavEntry) -> None:
        """Replace the current entry (the transient keyboard entry); with no current entry this
        is :meth:`visit`. The forward entries are dropped, as for a visit. Replacing with the
        entry before the current one merges the two."""
        if self._index < 0:
            self.visit(entry)
            return
        del self._entries[self._index + 1 :]
        if self._index > 0 and self._entries[self._index - 1] == entry:
            del self._entries[self._index]
            self._index -= 1
            return
        self._entries[self._index] = entry

    def back(self) -> NavEntry | None:
        """Move one entry back and return it (``None``: nothing before the current entry)."""
        if self._index <= 0:
            return None
        self._index -= 1
        return self._entries[self._index]

    def forward(self) -> NavEntry | None:
        """Move one entry forward and return it (``None``: nothing after the current entry)."""
        if self._index + 1 >= len(self._entries):
            return None
        self._index += 1
        return self._entries[self._index]

    def can_back(self) -> bool:
        return self._index > 0

    def can_forward(self) -> bool:
        return self._index + 1 < len(self._entries)

    def current(self) -> NavEntry | None:
        return self._entries[self._index] if self._index >= 0 else None

    def clear(self) -> None:
        self._entries.clear()
        self._index = -1

    def drop_file(self, file_id: int) -> None:
        """Remove every entry of ``file_id`` and collapse adjacent duplicates. The cursor stays
        on the nearest surviving entry at or before it (the first entry if none is before)."""
        kept: list[NavEntry] = []
        index = -1
        for i, entry in enumerate(self._entries):
            if entry.file_id == file_id:
                continue
            if not kept or kept[-1] != entry:  # a duplicate of its new neighbour merges into it
                kept.append(entry)
            if i <= self._index:
                index = len(kept) - 1
        if kept and index < 0:
            index = 0
        self._entries = kept
        self._index = index
