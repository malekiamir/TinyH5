"""``SearchResultsModel``: the whole-file search's results, append-only between resets
(Milestone 5b contract 4.4.1, 3.3 #5, 3.8, 5.1). UI thread.

Rows are :class:`~tinyh5.services.search_types.SearchHit` records in the order the walk found
them. Results stream in with ``beginInsertRows``/``endInsertRows`` only (rule 70: a model reset
happens for a new search or Clear, never while one streams). Every appended batch is reserved
first in ``decoded_strings`` (borrowing), ``hit_bytes`` per hit plus :data:`ROW_SLOT_BYTES` per
row slot, in one lease per model; a batch whose bytes do not fit is not appended
(:meth:`SearchResultsModel.append` returns ``False``, and the controller stops the search with
the memory banner). :meth:`SearchResultsModel.reset` releases the lease.

**Roles.** ``DisplayRole``: the link's name (``display_text``: control characters and the lone
surrogates of names that are not UTF-8 become escapes). ``ToolTipRole``: the full path, then the
match line (and, for a link the walk did not follow, why). ``DecorationRole``: the kind's icon.
:data:`PATH_ROLE`: the parent path. :data:`MATCH_ROLE`: ``(start, end)`` of the matched
characters in the displayed name, or ``None``. :data:`SUFFIX_ROLE`: what the row adds after the
name (" → soft link", " (cycle)", " · attribute “units” = K", 5.1). :data:`HIT_ROLE`: the hit.

**Match spans** (:func:`match_span`, :func:`locate`). The search compares ``casefold``ed text;
the span is located on the displayed name's ``casefold()``, or on its ``lower()`` when casefold
changes the length (the tree's rule, ``ui/tree/model.py`` ``_match``: "Straße" folds to
"strasse", so the query "ss" has no span there, while "stra" spans the first four characters).
When ``lower()`` changes the length too ("İ" lowers to "i" + U+0307) the span found on it is
mapped back to the displayed characters, so "İstanbul" with "st" spans "st", not "ta". A
path-scope substring query spans the part after its last "/" at the start of the name, when the
part before it ends the parent path; a glob spans its longest literal run (the walk matched the
whole name, so this only marks where the query's letters are). Attribute matches have no span
(the name did not match).

**Bounds.** Painting and roles look at most at the first :data:`NAME_SHOWN_MAX` characters of a
name and the last :data:`PARENT_SHOWN_MAX` of its parent path (a hit 4,000 levels deep can have
a path of megabytes; a row shows a few hundred characters), and the tooltip at most at the last
:data:`TOOLTIP_PATH_MAX` characters of the path. Copy uses the whole path.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Final, NamedTuple

from PySide6.QtCore import QAbstractListModel, QModelIndex, QObject, QPersistentModelIndex, Qt
from PySide6.QtGui import QIcon

from tinyh5.core.budget import DECODED_STRINGS, BudgetLease, MemoryBudget
from tinyh5.services.describe import display_text
from tinyh5.services.search_service import QUERY_CHARS, query_text
from tinyh5.services.search_types import SearchHit, SearchQuery, hit_bytes
from tinyh5.services.types import Kind
from tinyh5.ui.theme import log_override_error
from tinyh5.ui.theme.icons import IconSet

__all__ = [
    "CYCLE_SUFFIX",
    "EXTERNAL_SUFFIX",
    "HIT_ROLE",
    "KIND_ROLE",
    "MATCH_ROLE",
    "NAME_SHOWN_MAX",
    "PARENT_SHOWN_MAX",
    "PATH_ROLE",
    "QUERY_SHOWN_MAX",
    "REPEAT_SUFFIX",
    "ROW_SLOT_BYTES",
    "SOFT_SUFFIX",
    "SUFFIX_ROLE",
    "TOOLTIP_PATH_MAX",
    "USER_SUFFIX",
    "VALUE_SHOWN_MAX",
    "RowPaint",
    "SearchResultsModel",
    "attribute_parts",
    "display_query",
    "hit_icon",
    "hit_suffix",
    "literal_runs",
    "locate",
    "match_line",
    "match_span",
    "split_path",
]

_UR: Final = int(Qt.ItemDataRole.UserRole)
_DISPLAY: Final = int(Qt.ItemDataRole.DisplayRole)
#: The parent path of the row (``display_text``, its last :data:`PARENT_SHOWN_MAX` characters).
PATH_ROLE: Final = _UR + 1
#: ``(start, end)`` of the match in the displayed name, or ``None``.
MATCH_ROLE: Final = _UR + 2
#: The row's :class:`~tinyh5.services.search_types.SearchHit`.
HIT_ROLE: Final = _UR + 3
#: The text after the name (5.1: link kind, cycle, attribute).
SUFFIX_ROLE: Final = _UR + 4
#: ``SearchHit.kind`` (``nodeinfo.ENTRY_*``, the tree's ``Kind`` values 0-7).
KIND_ROLE: Final = _UR + 5

#: Bytes reserved per row slot besides ``hit_bytes`` (3.8: "+ 16 B per row slot").
ROW_SLOT_BYTES: Final = 16
#: Characters of a name the roles and the delegate look at (its first ones).
NAME_SHOWN_MAX: Final = 1_024
#: Characters of a parent path the roles and the delegate show (its last ones, after "…").
PARENT_SHOWN_MAX: Final = 1_024
#: Characters of a path a tooltip shows (its last ones, after "…").
TOOLTIP_PATH_MAX: Final = 2_048
#: Characters of a query echoed in texts (5.1 ``{q}``: at most 60, then "…").
QUERY_SHOWN_MAX: Final = QUERY_CHARS
#: Characters of an attribute value a row shows (5.1: clipped at 80 with "…").
VALUE_SHOWN_MAX: Final = 80
#: Cached paint records (the visible rows; cleared by resets).
_PAINT_CACHE_MAX: Final = 512

# Row suffixes (5.1).
SOFT_SUFFIX: Final = " → soft link"
EXTERNAL_SUFFIX: Final = " → external link"
USER_SUFFIX: Final = " → user-defined link"
CYCLE_SUFFIX: Final = " (cycle)"
REPEAT_SUFFIX: Final = " (already searched)"

_LINK_SUFFIX: Final[dict[int, str]] = {
    int(Kind.SOFT): SOFT_SUFFIX,
    int(Kind.EXTERNAL): EXTERNAL_SUFFIX,
    int(Kind.USER_LINK): USER_SUFFIX,
}
_LINK_NOTE: Final[dict[int, str]] = {
    int(Kind.SOFT): "A soft link: the search does not follow it.",
    int(Kind.EXTERNAL): "An external link: the search does not follow it.",
    int(Kind.USER_LINK): "A user-defined link: the search does not follow it.",
}
_CYCLE_NOTE: Final = "A link back to an enclosing group: it is not searched again."
_REPEAT_NOTE: Final = "A group already searched through another hard link."
_KIND_ICONS: Final[dict[int, str]] = {
    int(Kind.UNKNOWN): "warning",
    int(Kind.GROUP): "group",
    int(Kind.DATASET): "dataset",
    int(Kind.DATATYPE): "datatype",
    int(Kind.SOFT): "soft_link",
    int(Kind.EXTERNAL): "external_link",
    int(Kind.USER_LINK): "soft_link",
}


class RowPaint(NamedTuple):
    """What the delegate draws for one row (computed once per row while it is cached)."""

    name: str  #: displayed name (its first NAME_SHOWN_MAX characters)
    span: tuple[int, int] | None  #: matched characters of ``name``
    suffix: str  #: 5.1's text after the name
    parent: str  #: displayed parent path (its last PARENT_SHOWN_MAX characters)
    icon: str  #: icon name


def display_query(text: str) -> str:
    """``{q}`` of 5.1: the query as typed, made safe to show (``display_text``), at most
    :data:`QUERY_SHOWN_MAX` characters, then "…": ``search_service.query_text``, the one copy
    of the rule the search task's label uses too."""
    return query_text(text)


def split_path(path: str) -> tuple[str, str]:
    """``(parent path, name)`` of a hit's path: ``"/a/b"`` -> ``("/a", "b")``, ``"/a"`` ->
    ``("/", "a")``, the root ``"/"`` -> ``("", "/")``."""
    if path == "/" or not path:
        return "", "/"
    parent, _, name = path.rpartition("/")
    return (parent or "/"), name


def _head(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit]


def _tail(text: str, limit: int) -> str:
    return text if len(text) <= limit else "…" + text[-limit:]


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"


def attribute_parts(hit: SearchHit) -> tuple[str, str | None]:
    """``(attribute name, value)`` of an attribute hit's ``detail`` (``"name"`` or
    ``"name=value"``, clipped to 80 characters by the worker: a name that long has lost its
    ``"="`` and its value shows as "…")."""
    if hit.match == "attr_name":
        return hit.detail, None
    name, sep, value = hit.detail.partition("=")
    if not sep:
        return name, "…"
    return name, value


def hit_suffix(hit: SearchHit) -> str:
    """5.1's text after a row's name: " → soft link", " → external link", " (cycle)",
    " (already searched)", " · attribute “{attr}”" or " · attribute “{attr}” = {value}"."""
    if hit.match == "attr_name":
        attr, _value = attribute_parts(hit)
        return f" · attribute “{display_text(attr)}”"
    if hit.match == "attr_value":
        attr, value = attribute_parts(hit)
        shown = _clip(display_text(value or ""), VALUE_SHOWN_MAX)
        return f" · attribute “{display_text(attr)}” = {shown}"
    if hit.detail == "cycle":
        return CYCLE_SUFFIX
    if hit.detail == "repeat":
        return REPEAT_SUFFIX
    return _LINK_SUFFIX.get(hit.kind, "")


def match_line(hit: SearchHit) -> str:
    """The tooltip's line under the path: what matched (and why a link was not followed)."""
    if hit.match in ("attr_name", "attr_value"):
        line = "Matched: attribute" + hit_suffix(hit).removeprefix(" · attribute")
    else:
        line = "Matched: the path" if hit.match == "path" else "Matched: the name"
    if hit.match in ("name", "path"):
        if hit.detail == "cycle":
            return f"{line}\n{_CYCLE_NOTE}"
        if hit.detail == "repeat":
            return f"{line}\n{_REPEAT_NOTE}"
        note = _LINK_NOTE.get(hit.kind)
        if note is not None:
            return f"{line}\n{note}"
    return line


def hit_icon(hit: SearchHit) -> str:
    """Icon name of a row: ``cycle`` for a link back to an ancestor, else the kind's icon."""
    if hit.match in ("name", "path") and hit.detail == "cycle":
        return "cycle"
    return _KIND_ICONS.get(hit.kind, "dataset")


def _lowered_back(text: str, start: int, end: int) -> tuple[int, int] | None:
    """Map ``[start, end)`` of ``text.lower()`` back to ``text``'s characters (a character
    that lowers to several covers all of them)."""
    pos = 0
    first: int | None = None
    for i, ch in enumerate(text):
        width = len(ch.lower())
        if first is None and start < pos + width:
            first = i
        if end <= pos + width:
            return (first, i + 1) if first is not None else None
        pos += width
    return None


def locate(text: str, needle: str, *, anchored: bool = False) -> tuple[int, int] | None:
    """``(start, end)`` in ``text`` of ``needle`` (casefolded), on ``text.casefold()``, or on
    ``text.lower()`` when casefold changes the length (the tree's rule; module notes); at the
    start of ``text`` only when ``anchored``. ``None`` when not found."""
    if not needle:
        return None
    folded = text.casefold()
    if len(folded) == len(text):
        at = (0 if folded.startswith(needle) else -1) if anchored else folded.find(needle)
        return (at, at + len(needle)) if at >= 0 else None
    lowered = text.lower()  # casefold changed lengths (ß -> ss): locate on lower()
    at = (0 if lowered.startswith(needle) else -1) if anchored else lowered.find(needle)
    if at < 0:
        return None
    if len(lowered) == len(text):
        return at, at + len(needle)
    return _lowered_back(text, at, at + len(needle))  # lower() changed lengths too (İ)


def literal_runs(glob: str) -> list[str]:
    """The literal runs of an ``fnmatch`` pattern: the text between ``*``, ``?`` and
    ``[...]`` classes (an unclosed ``[`` is a literal, as fnmatch reads it)."""
    runs: list[str] = []
    current: list[str] = []
    i, n = 0, len(glob)
    while i < n:
        ch = glob[i]
        if ch in "*?":
            runs.append("".join(current))
            current = []
            i += 1
            continue
        if ch == "[":
            j = i + 1
            if j < n and glob[j] == "!":
                j += 1
            if j < n and glob[j] == "]":
                j += 1
            while j < n and glob[j] != "]":
                j += 1
            if j < n:  # a class: it separates runs
                runs.append("".join(current))
                current = []
                i = j + 1
                continue
        current.append(ch)
        i += 1
    runs.append("".join(current))
    return [r for r in runs if r]


def match_span(
    name: str, query: SearchQuery | None, match: str, parent: str = ""
) -> tuple[int, int] | None:
    """The span of ``query`` in the displayed ``name`` of a ``"name"`` or ``"path"`` hit
    (module notes); ``parent`` is the hit's parent path (path scope). ``None`` for attribute
    hits, without a query, or when the query's characters are not in the name."""
    if query is None or match not in ("name", "path"):
        return None
    folded = query.folded
    if query.scope == "name":
        if query.mode == "substring":
            return locate(name, folded)
        runs = literal_runs(folded)
        return locate(name, max(runs, key=len)) if runs else None
    head, _, tail = folded.rpartition("/")
    if query.mode == "glob":
        runs = literal_runs(tail)
        return locate(name, max(runs, key=len)) if runs else None
    if not tail:
        return None
    # the match ends inside the name only when the part before the last "/" ends the parent
    wanted = head + "/"
    before = (parent if parent != "/" else "") + "/"
    window = before[-(len(wanted) + 8) :].casefold()
    if not window.endswith(wanted):
        return None
    return locate(name, tail, anchored=True)


class SearchResultsModel(QAbstractListModel):
    """The results list (module notes). UI thread."""

    def __init__(self, budget: MemoryBudget, icons: IconSet, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._budget = budget
        self._icons = icons
        self._hits: list[SearchHit] = []
        self._lease: BudgetLease | None = None
        self._query: SearchQuery | None = None
        self._paint: dict[int, RowPaint] = {}
        self._qicons: dict[str, QIcon] = {}

    # ------------------------------------------------------------------ API (4.4.1)
    def append(self, hits: Sequence[SearchHit]) -> bool:
        """Append ``hits`` after reserving their bytes; ``False`` (nothing appended) when the
        lease could not grow."""
        if not hits:
            return True
        need = sum(hit_bytes(h) for h in hits) + ROW_SLOT_BYTES * len(hits)
        lease = self._lease
        if lease is None or lease.released:
            lease = self._budget.reserve(DECODED_STRINGS, 0, borrow=True)
            self._lease = lease
        if not lease.grow(need, borrow=True):
            return False
        first = len(self._hits)
        self.beginInsertRows(QModelIndex(), first, first + len(hits) - 1)
        self._hits.extend(hits)
        self.endInsertRows()
        return True

    def reset(self) -> None:
        """Drop every row (one model reset) and release the lease."""
        self.beginResetModel()
        self._hits = []
        self._paint.clear()
        self.endResetModel()
        lease, self._lease = self._lease, None
        if lease is not None:
            lease.release()

    def hit(self, row: int) -> SearchHit:
        """The hit of ``row`` (``IndexError`` outside the rows)."""
        if not 0 <= row < len(self._hits):
            raise IndexError(f"no search result at row {row}")
        return self._hits[row]

    # ------------------------------------------------------------------ additions
    def set_query(self, query: SearchQuery | None) -> None:
        """The query whose matches :data:`MATCH_ROLE` spans (set with each new search)."""
        if query == self._query:
            return
        self._query = query
        self._paint.clear()
        if self._hits:
            self.dataChanged.emit(self.index(0), self.index(len(self._hits) - 1), [MATCH_ROLE])

    def query(self) -> SearchQuery | None:
        return self._query

    def hits(self) -> tuple[SearchHit, ...]:
        return tuple(self._hits)

    @property
    def nbytes(self) -> int:
        """Bytes the lease holds now (0 after a reset)."""
        lease = self._lease
        return 0 if lease is None or lease.released else lease.nbytes

    def paint_info(self, row: int) -> RowPaint | None:
        """The row's paint record (cached for the visible rows), ``None`` outside the rows."""
        info = self._paint.get(row)
        if info is not None:
            return info
        if not 0 <= row < len(self._hits):
            return None
        hit = self._hits[row]
        parent, name = split_path(hit.path)
        shown = display_text(_head(name, NAME_SHOWN_MAX))
        info = RowPaint(
            name=shown,
            span=match_span(shown, self._query, hit.match, parent),
            suffix=hit_suffix(hit),
            parent=display_text(_tail(parent, PARENT_SHOWN_MAX)),
            icon=hit_icon(hit),
        )
        if len(self._paint) >= _PAINT_CACHE_MAX:
            self._paint.clear()
        self._paint[row] = info
        return info

    def find_prefix(self, prefix: str, start: int) -> int | None:
        """The first row from ``start`` (wrapping) whose displayed name starts with
        ``prefix``, compared casefolded (the list's type-ahead; one pass over the rows)."""
        n = len(self._hits)
        if not prefix or n == 0:
            return None
        folded = prefix.casefold()
        start = start % n
        for k in range(n):
            row = (start + k) % n
            name = self._hits[row].path.rpartition("/")[2] or "/"
            if display_text(name[: len(prefix) + 16]).casefold().startswith(folded):
                return row
        return None

    def tooltip(self, row: int) -> str:
        hit = self.hit(row)
        return f"{display_text(_tail(hit.path, TOOLTIP_PATH_MAX))}\n{match_line(hit)}"

    # ------------------------------------------------------------------ Qt model
    def rowCount(self, parent: QModelIndex | QPersistentModelIndex | None = None) -> int:  # noqa: N802
        if parent is not None and parent.isValid():
            return 0
        return len(self._hits)

    def flags(self, index: QModelIndex | QPersistentModelIndex) -> Qt.ItemFlag:
        if not index.isValid():
            return Qt.ItemFlag.NoItemFlags
        return (
            Qt.ItemFlag.ItemIsEnabled
            | Qt.ItemFlag.ItemIsSelectable
            | Qt.ItemFlag.ItemNeverHasChildren
        )

    def data(self, index: QModelIndex | QPersistentModelIndex, role: int = _DISPLAY) -> Any:
        try:
            row = index.row()
            if not index.isValid() or not 0 <= row < len(self._hits):
                return None
            role = int(role)
            if role == Qt.ItemDataRole.DisplayRole:
                info = self.paint_info(row)
                return None if info is None else info.name
            if role == Qt.ItemDataRole.ToolTipRole:
                return self.tooltip(row)
            if role == Qt.ItemDataRole.DecorationRole:
                info = self.paint_info(row)
                return None if info is None else self._qicon(info.icon)
            if role == PATH_ROLE:
                info = self.paint_info(row)
                return None if info is None else info.parent
            if role == MATCH_ROLE:
                info = self.paint_info(row)
                return None if info is None else info.span
            if role == SUFFIX_ROLE:
                info = self.paint_info(row)
                return None if info is None else info.suffix
            if role == HIT_ROLE:
                return self._hits[row]
            if role == KIND_ROLE:
                return self._hits[row].kind
            return None
        except Exception:
            log_override_error(self, "data")
            return None

    def _qicon(self, name: str) -> QIcon:
        icon = self._qicons.get(name)
        if icon is None:
            icon = self._icons.icon(name)
            self._qicons[name] = icon
        return icon
