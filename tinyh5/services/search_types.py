"""Records and constants of the whole-file search (Qt-free; Milestone 5b contract 4.2.1, 3.3).

:class:`SearchQuery` is what is matched: link names compared ``casefold``ed (so "ß" matches
"SS" and "Σ" matches "σ"), as a substring, or as a glob (``fnmatch``) when the query holds ``*``,
``?`` or ``[``; a query holding ``/`` is matched against the whole path instead (path scope, a
glob then with an implied ``*`` at both ends). Attribute names and fixed-length string values are
matched by :meth:`SearchQuery.matches_text` when asked (product decision 7 #1). Regular
expressions are never accepted (a pathological pattern could stall the walk); the glob's
translation is compiled once per query text.

:class:`SearchSpec` travels to the worker with ``WOp.SEARCH``; :class:`SearchPart` (progress) and
:class:`SearchDone` (the reply) come back, :class:`SearchFailed` is the service's failure update.
Every record holds only ``str``, ``int``, ``float``, ``bool``, tuples and ``None`` (rule 74) and
pickles.

Thread: any (records); the worker matches, the UI shows.
"""

from __future__ import annotations

import fnmatch
import functools
import re
import sys
from dataclasses import dataclass
from typing import Final, Literal

from tinyh5.core import linkwalk
from tinyh5.core.util import MiB
from tinyh5.services.errorinfo import ErrorInfo

__all__ = [
    "SEARCH_ATTRS_PER_OBJECT",
    "SEARCH_ATTR_VALUE_MAX",
    "SEARCH_CHECK_UNITS",
    "SEARCH_DETAIL_CHARS",
    "SEARCH_ERROR_SAMPLES",
    "SEARCH_MAX_DEPTH",
    "SEARCH_MAX_RESULTS",
    "SEARCH_PENDING_GROUPS",
    "SEARCH_PROGRESS_MS",
    "SEARCH_QUERY_MAX_CHARS",
    "SEARCH_RESULT_MAX_BYTES",
    "SEARCH_SAMPLE_PATH_CHARS",
    "SEARCH_SKIP_GROW_MS",
    "SEARCH_STACK_MAX_BYTES",
    "SEARCH_STEP_MS",
    "SEARCH_UI_APPEND_MS",
    "SEARCH_VISITED_MAX",
    "MatchKind",
    "SearchDone",
    "SearchFailed",
    "SearchHit",
    "SearchPart",
    "SearchQuery",
    "SearchSpec",
    "SearchUpdate",
    "StopReason",
    "clip_detail",
    "hit_bytes",
]

#: Results kept per search (product decision 7 #3).
SEARCH_MAX_RESULTS: Final = 10_000
#: ``hit_bytes`` of the results kept per search.
SEARCH_RESULT_MAX_BYTES: Final = 8 * MiB
#: Child: a part once a step walked ``max(this, 2 × skip)`` (rule 67).
SEARCH_PROGRESS_MS: Final = 100
#: UI: results are appended at most this often (M4 rule 38).
SEARCH_UI_APPEND_MS: Final = 100
#: Child: a step ends for an equal-priority job after walking ``max(this, 2 × skip)``.
SEARCH_STEP_MS: Final = 50.0
SEARCH_CHECK_UNITS: Final = linkwalk.WALK_CHECK_UNITS
SEARCH_PENDING_GROUPS: Final = linkwalk.PENDING_GROUPS
SEARCH_SKIP_GROW_MS: Final = linkwalk.SKIP_GROW_MS
SEARCH_STACK_MAX_BYTES: Final = linkwalk.STACK_MAX_BYTES
SEARCH_MAX_DEPTH: Final = linkwalk.MAX_DEPTH
SEARCH_VISITED_MAX: Final = linkwalk.VISITED_MAX
SEARCH_ERROR_SAMPLES: Final = linkwalk.ERROR_SAMPLES
SEARCH_SAMPLE_PATH_CHARS: Final = linkwalk.SAMPLE_PATH_CHARS
SEARCH_ATTRS_PER_OBJECT: Final = linkwalk.ATTRS_PER_OBJECT
SEARCH_ATTR_VALUE_MAX: Final = linkwalk.ATTR_VALUE_MAX
#: Characters of a query (5.1 "A search can be at most 256 characters long.").
SEARCH_QUERY_MAX_CHARS: Final = 256
#: Characters of a hit's ``detail`` (an attribute name, or ``"name=value"``).
SEARCH_DETAIL_CHARS: Final = 80

#: Characters that make a query a glob.
_GLOB_CHARS: Final = frozenset("*?[")
#: Bytes of a :class:`SearchHit` besides its two strings (the record and the list slot).
_HIT_OVERHEAD: Final = 56

type MatchKind = Literal["name", "path", "attr_name", "attr_value"]
type StopReason = Literal["results", "bytes", "visited", "memory"]


@functools.lru_cache(maxsize=64)
def _glob(folded: str, scope: str) -> re.Pattern[str]:
    """The compiled glob of a casefolded query; in path scope with an implied ``*`` at both
    ends. ``fnmatch.translate`` never backtracks catastrophically (its stars are atomic)."""
    pattern = f"*{folded}*" if scope == "path" else folded
    return re.compile(fnmatch.translate(pattern))


@dataclass(frozen=True, slots=True)
class SearchQuery:
    """A parsed query (thread: any)."""

    text: str  #: as typed (stripped)
    folded: str  #: casefold
    mode: Literal["substring", "glob"]
    scope: Literal["name", "path"]
    attr_names: bool
    attr_values: bool

    @staticmethod
    def parse(text: str, *, attr_names: bool = False, attr_values: bool = False) -> SearchQuery:
        """``ValueError`` for an empty (or whitespace) query or one of more than
        :data:`SEARCH_QUERY_MAX_CHARS` characters."""
        stripped = text.strip()
        if not stripped:
            raise ValueError("A search needs something to look for.")
        if len(stripped) > SEARCH_QUERY_MAX_CHARS:
            raise ValueError(f"A search can be at most {SEARCH_QUERY_MAX_CHARS} characters long.")
        mode: Literal["substring", "glob"] = (
            "glob" if any(c in _GLOB_CHARS for c in stripped) else "substring"
        )
        scope: Literal["name", "path"] = "path" if "/" in stripped else "name"
        return SearchQuery(
            stripped, stripped.casefold(), mode, scope, bool(attr_names), bool(attr_values)
        )

    def pattern(self) -> re.Pattern[str]:
        """The compiled glob (cached per query text and scope)."""
        return _glob(self.folded, self.scope)

    def matches_name(self, name: str, path: str) -> MatchKind | None:
        """``"name"`` when the link name matches (name scope), ``"path"`` when the whole path
        does (path scope), else ``None``."""
        if self.scope == "name":
            return "name" if self._match(name.casefold()) else None
        return "path" if self._match(path.casefold()) else None

    def matches_text(self, text: str) -> bool:
        """Attribute names and values: the same rule on the text (a path-scope glob with its
        implied stars)."""
        return self._match(text.casefold())

    def _match(self, folded_text: str) -> bool:
        if self.mode == "substring":
            return self.folded in folded_text
        return self.pattern().match(folded_text) is not None


@dataclass(frozen=True, slots=True)
class SearchSpec:
    """What the worker searches (``WOp.SEARCH``'s spec)."""

    search_id: int
    text: str
    attr_names: bool
    attr_values: bool
    max_results: int = SEARCH_MAX_RESULTS
    max_bytes: int = SEARCH_RESULT_MAX_BYTES


@dataclass(frozen=True, slots=True)
class SearchHit:
    """One result: the link's path, its kind (``nodeinfo.ENTRY_*``), what matched and the
    detail (the attribute name, ``"name=value"`` for a value, ``"cycle"`` / ``"repeat"`` for a
    group not walked again; clipped to :data:`SEARCH_DETAIL_CHARS`)."""

    path: str
    kind: int
    match: MatchKind
    detail: str = ""


def hit_bytes(hit: SearchHit) -> int:
    """Measured bytes of a hit: its two strings plus 56 B (3.8)."""
    return sys.getsizeof(hit.path) + sys.getsizeof(hit.detail) + _HIT_OVERHEAD


def clip_detail(text: str) -> str:
    """``text`` clipped to :data:`SEARCH_DETAIL_CHARS` characters ("…" last)."""
    limit = SEARCH_DETAIL_CHARS
    return text if len(text) <= limit else text[: limit - 1] + "…"


@dataclass(frozen=True, slots=True)
class SearchPart:
    """Progress of a running search: the hits found since the last part and the counters;
    ``current`` is the group being walked (its last 1,024 characters)."""

    search_id: int
    hits: tuple[SearchHit, ...]
    links: int
    groups: int
    objects: int
    errors: int
    current: str


@dataclass(frozen=True, slots=True)
class SearchDone:
    """The reply of a search: the hits not yet sent, the counters, the error samples, why it
    stopped early (``None``: the whole file was searched) and the time it took."""

    search_id: int
    hits: tuple[SearchHit, ...]
    links: int
    groups: int
    objects: int
    errors: int
    error_samples: tuple[tuple[str, str], ...]
    stopped: StopReason | None
    elapsed_ms: float


@dataclass(frozen=True, slots=True)
class SearchFailed:
    """A search that failed (the service's update; the error as plain data)."""

    search_id: int
    error: ErrorInfo


type SearchUpdate = SearchPart | SearchDone | SearchFailed
