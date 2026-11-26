"""Records of the command palette: its command and object entries and its parsed query
(Qt-free; the UI thread). Milestone 5b contract 4.2.3, 3.4 and 5.2.

* :class:`CommandEntry` is one enabled menu action or Open Recent entry as the palette lists
  it: the action's id, its text without mnemonics, its menu ("View", "Data › Number Format"),
  its shortcut in the platform's native text and its checked state.
* :class:`ObjectEntry` is one loaded tree name. Its ``parent_path`` is captured when the entry
  enters the palette's top results (3.4 #3), so the entry stays navigable after the tree
  unloads its node (a rebase, a refresh, a collapse that pages the node out).
* :class:`PaletteQuery` is the query field's text parsed by its prefixes (5.2): ``>`` limits
  the list to commands, a leading ``/`` to objects matched by their whole path; anything else
  searches both. The query is folded with ``str.casefold``, as names are (``services.fuzzy``).

Every record is a frozen, slotted dataclass of plain values (``str``, ``int``, ``bool``,
``None``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final, Literal

__all__ = [
    "COMMANDS_PREFIX",
    "OBJECTS_PATH_PREFIX",
    "CommandEntry",
    "ObjectEntry",
    "PaletteQuery",
    "PaletteScope",
    "join_path",
]

type PaletteScope = Literal["all", "commands", "objects"]

#: A query starting with this lists commands only (5.2).
COMMANDS_PREFIX: Final = ">"
#: A query starting with this lists objects only, matched against their whole path (5.2).
OBJECTS_PATH_PREFIX: Final = "/"


def join_path(parent_path: str, name: str) -> str:
    """The HDF5 path of link ``name`` in the group at ``parent_path`` (``"/"`` + name under the
    root), as the tree joins them."""
    return f"{parent_path.rstrip('/')}/{name}"


@dataclass(frozen=True, slots=True)
class CommandEntry:
    """One command of the palette (3.4 #2)."""

    action_id: str  #: ``ActionRegistry`` id, or the recent entry's id
    text: str  #: the action's text with mnemonics removed ("Open Recent: {name}" for recents)
    menu: str  #: the menu it lives in, e.g. "View" or "Data › Number Format"
    shortcut: str  #: native shortcut text ("⇧⌘F" on macOS), "" when none
    checked: bool | None  #: the check state of a checkable action, None otherwise


@dataclass(frozen=True, slots=True)
class ObjectEntry:
    """One loaded tree name in the palette's results (3.4 #3)."""

    file_id: int
    node_id: int  #: the tree node holding the name (it may be unloaded later)
    row: int  #: the name's index in that node's names list when it was ranked
    name: str
    parent_path: str  #: captured when it entered the top-k (navigable after unload)

    @property
    def path(self) -> str:
        """The object's path, for ``NavigationController.go(file_id, path)``."""
        return join_path(self.parent_path, self.name)


@dataclass(frozen=True, slots=True)
class PaletteQuery:
    """The palette's query field, parsed (3.4 #3).

    ``text`` is the query without its prefix and surrounding blanks (in path mode it keeps the
    leading ``/``, which is part of every path); ``folded`` is ``text.casefold()``; ``scope``
    says which entries are listed and ``by_path`` whether objects are matched by their path."""

    text: str
    folded: str
    scope: PaletteScope
    by_path: bool

    @staticmethod
    def parse(text: str) -> PaletteQuery:
        """``">"`` commands only (whatever follows, blanks after it ignored); a leading ``"/"``
        objects by path; else commands and objects by name. Blanks around the query never
        count. Never raises for a ``str``."""
        s = text.strip()
        if s.startswith(COMMANDS_PREFIX):
            q = s[len(COMMANDS_PREFIX) :].strip()
            return PaletteQuery(text=q, folded=q.casefold(), scope="commands", by_path=False)
        if s.startswith(OBJECTS_PATH_PREFIX):
            return PaletteQuery(text=s, folded=s.casefold(), scope="objects", by_path=True)
        return PaletteQuery(text=s, folded=s.casefold(), scope="all", by_path=False)

    @property
    def empty(self) -> bool:
        """True when nothing but a prefix (or nothing) was typed: the palette lists recent
        picks and every enabled command (5.2)."""
        return not self.text
