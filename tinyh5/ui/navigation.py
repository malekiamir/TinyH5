"""Select or reveal any object path, back/forward history (contract 4.9). UI thread only.

:meth:`NavigationController.go` makes ``path`` of an open file the selected tree row:

* a visible row is selected at once (centred) and pushed to the history;
* otherwise the path is walked component by component, iteratively: every ancestor group is
  expanded and the walk waits for its first page through the model's ``pageApplied`` (never the
  service's ``pageReady``: Qt calls slots in connection order, so the rows must exist when the
  walk looks), then finds the child with ``model.local_row``;
* a name that is not among the loaded links of a group whose window starts at link 0 is paged
  for sequentially while the next page is still a cheap I/O-thread page (within the router's
  offset limit, 78,947 links for name-indexed groups) and the window is below the row cap;
  otherwise the worker locates it (``browse.locate_child``) and the window is rebased around its
  position (``max(0, p - p % PAGE_SIZE - PAGE_SIZE)``, contract 4.6);
* a hard-link cycle row continues at the ancestor it repeats (the selected path is the
  canonical one); a soft link in the middle of the path is resolved through an inspect of the
  link (view ``("nav", 0)``) and the walk continues at its target (at most
  :data:`MAX_LINK_HOPS` links); a dataset, named datatype, external, broken or user-defined link
  in the middle ends the walk;
* a component that is not a loaded name but reads as one the tree shows with backslash escapes
  (``describe.display_text``: control characters, bytes that are not UTF-8) is that name, so
  a path typed as it is shown is found; a name that really contains the backslash wins (the
  worker's locate looks for the literal name only);
* a missing component ends with ``navigationFailed`` carrying an ``ObjectNotFoundError`` record
  ("Nothing exists at '/x/y' in this file.") while the deepest group found stays selected; a
  group whose links cannot be listed ends with its page error, a locate the worker cannot do
  (degraded mode) with the ``WorkerUnavailable`` error of the service.

A newer ``go`` cancels an unfinished one, and so does a selection by mouse or keyboard (the user
took over) or closing the file. A filter that hides the target is cleared first: Go to Path is
an explicit request (product decision).

History (product decision, contract 4.9): ``go`` pushes (breadcrumb, Go to Path, Go to Target,
dimension-scale links, CLI and open requests); ``back``/``forward`` move without pushing; a
selection by mouse pushes; keyboard moves update one *transient* entry that the first keyboard
move after a push creates, later keyboard moves replace, and that becomes permanent once the
selection stayed :data:`HISTORY_DWELL_MS`; programmatic selections never push. Selecting a
"Show links" row changes the location to its group but is not recorded.

The controller connects itself to the model (``pageApplied``, ``rowStateChanged``,
``fileReady``, ``fileFailed``) and to the service's ``located``, ``inspected``,
``requestFailed`` and ``fileClosed``; the window connects ``FlatTreeView.currentRefChanged``
(one ``(RowRef | None, reason)`` tuple) to :meth:`NavigationController.on_selection`.
"""

from __future__ import annotations

import contextlib
import dataclasses
import logging
import ntpath
import os
import posixpath
from dataclasses import dataclass, field
from typing import Any, Final

import shiboken6
from PySide6.QtCore import QObject, QTimer, Signal
from PySide6.QtWidgets import QWidget

from tinyh5.core.nodeinfo import NodeKind, normalize_path
from tinyh5.services.cli import OpenRequest
from tinyh5.services.describe import display_text, link_target_path
from tinyh5.services.errorinfo import ErrorInfo, plain_error
from tinyh5.services.navigation import History, NavEntry
from tinyh5.services.page_cost import PageRouter
from tinyh5.services.ports import BrowsePort
from tinyh5.services.requests import Priority, ViewKey
from tinyh5.services.types import FileClosed, Inspected, Kind, Located, RequestFailed
from tinyh5.ui.theme import log_override_error
from tinyh5.ui.tree import model as tree_model
from tinyh5.ui.tree.model import FlatTreeModel, FNode, RowRef
from tinyh5.ui.tree.view import FlatTreeView

__all__ = [
    "HISTORY_DWELL_MS",
    "MAX_LINK_HOPS",
    "NAV_VIEW",
    "NOT_FOUND_KIND",
    "NavigationController",
    "not_found_error",
    "window_start",
]

log = logging.getLogger(__name__)

#: A keyboard-selected entry becomes permanent after the selection stayed this long (ms).
#: Read at call time (tests patch it).
HISTORY_DWELL_MS = 1000
#: Soft links followed in the middle of one path before the walk gives up (link loops).
MAX_LINK_HOPS: Final = 16
#: View of the navigation's own requests (link inspects, locates) [contract 3.3].
NAV_VIEW: Final[ViewKey] = ("nav", 0)
#: ``ErrorInfo.kind`` of a path with nothing behind it (presented by ``ErrorPresenter``).
NOT_FOUND_KIND: Final = "ObjectNotFoundError"
#: Rebases of one group within one walk before it gives up (the group changed under it).
_MAX_REBASES: Final = 3
#: Token placeholder while a request call runs: a service may answer inside the call, before
#: it returns the token, and that answer must still be taken.
_CALLING: Final = -1

_MORE: Final = frozenset({Kind.MORE_BEFORE, Kind.MORE_AFTER})
_USER_REASONS: Final = frozenset({"mouse", "keyboard"})


def window_start(position: int) -> int:
    """First link of the window shown around link ``position`` (contract 4.6): one page of
    context above the page that holds it."""
    page = tree_model.PAGE_SIZE
    return max(0, position - position % page - page)


def not_found_error(
    path: str, *, file_path: str | None = None, missing: str | None = None, hint: str | None = None
) -> ErrorInfo:
    """``"Nothing exists at '{path}' in this file."``; ``object_path`` is the first missing
    prefix (``missing``), so "Go to Enclosing Group" leads to the deepest existing group."""
    error = plain_error(
        NOT_FOUND_KIND,
        f"Nothing exists at '{display_text(path)}' in this file.",
        hint=hint,
        detail=f"no object at {path!r}",
    )
    return dataclasses.replace(error, file_path=file_path, object_path=missing or path)


def _join(group: str, name: str) -> str:
    return f"{group.rstrip('/')}/{name}"


_SIMPLE_ESCAPES: Final = {"n": "\n", "r": "\r", "t": "\t"}
_HEX: Final = frozenset("0123456789abcdefABCDEF")


def _unescaped(text: str) -> list[str]:
    """The names ``describe.display_text`` shows as ``text``, other than ``text`` itself: its
    ``\\n``, ``\\r``, ``\\t``, ``\\xNN`` and ``\\uNNNN`` escapes read back. ``\\xNN`` of
    0x80-0xff is a byte that was not UTF-8 (a lone surrogate from ``surrogateescape``); of
    0x80-0x9f it may also be a C1 control character, the second reading."""
    readings: list[list[str]] = [[], []]  # [bytes, C1 controls]
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if ch == "\\" and nxt in _SIMPLE_ESCAPES:
            for out in readings:
                out.append(_SIMPLE_ESCAPES[nxt])
            i += 2
            continue
        width = 2 if nxt == "x" else 4 if nxt == "u" else 0
        digits = text[i + 2 : i + 2 + width]
        if ch == "\\" and width and len(digits) == width and set(digits) <= _HEX:
            code = int(digits, 16)
            byte = 0xDC00 + code if nxt == "x" and code >= 0x80 else code
            readings[0].append(chr(byte))
            readings[1].append(chr(code if code < 0xA0 else byte))
            i += 2 + width
            continue
        for out in readings:
            out.append(ch)
        i += 1
    found: list[str] = []
    for out in readings:
        name = "".join(out)
        if name != text and name not in found:
            found.append(name)
    return found


def _token_matches(expected: int, got: int, *, here: bool) -> bool:
    """A result answers the request with token ``expected``; while the request call is still
    running (``_CALLING``) the result that matches it (``here``) is taken."""
    if expected == _CALLING:
        return here
    return got == expected


def _shown(node: FNode) -> bool:
    """``node``'s rows are in the flat table (it and every ancestor expanded)."""
    cur: FNode | None = node
    while cur is not None:
        if not cur.expanded:
            return False
        cur = cur.parent
    return True


@dataclass(slots=True, eq=False)
class _Go:
    """One unfinished :meth:`NavigationController.go`."""

    file_id: int
    target: str  #: the normalized requested path (messages)
    parts: list[str]  #: components walked (rewritten by a soft-link hop)
    push: bool
    index: int = 0  #: component looked for next
    node: FNode | None = None  #: group holding parts[index] (None: the file root)
    position: int | None = None  #: located position of parts[index] in node
    locate_token: int | None = None
    inspect_token: int | None = None
    #: Soft links followed: (file_id, link path) of each, against loops.
    hops: list[str] = field(default_factory=list)
    rebases: int = 0
    root_expanded: bool = False  #: the file row was expanded for this walk


@dataclass(slots=True, eq=False)
class _Target:
    """One unfinished :meth:`NavigationController.go_target` (an inspect of the link)."""

    file_id: int
    path: str
    token: int


class NavigationController(QObject):
    """Selects and reveals paths in the tree and keeps the back/forward history (UI thread)."""

    locationChanged = Signal(object)  # noqa: N815  NavEntry | None
    historyChanged = Signal(bool, bool)  # noqa: N815  can_back, can_forward
    navigationFailed = Signal(object)  # noqa: N815  ErrorInfo
    #: ``go_target`` on an external link: an ``OpenRequest`` for the target file and object
    #: (the open controller opens it and navigates there once it is open).
    openTargetRequested = Signal(object)  # noqa: N815

    def __init__(
        self,
        model: FlatTreeModel,
        view: FlatTreeView,
        browse: BrowsePort,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._model = model
        self._view = view
        self._browse = browse
        self._router = PageRouter()  # stateless here: only the I/O offset limits
        self._history = History()
        self._location: NavEntry | None = None
        self._job: _Go | None = None
        self._target: _Target | None = None
        self._advancing = False
        self._again = False
        self._transient = False
        self._history_state = (False, False)
        self._dwell = QTimer(self)
        self._dwell.setSingleShot(True)
        self._dwell.timeout.connect(self._on_dwell)
        model.pageApplied.connect(self._on_page_applied)
        model.rowStateChanged.connect(self._on_row_state)
        model.fileReady.connect(self._on_file_event)
        model.fileFailed.connect(self._on_file_event)
        self._connected: list[tuple[Any, Any]] = []
        for name, slot in (
            ("located", self._on_located),
            ("inspected", self._on_inspected),
            ("requestFailed", self._on_request_failed),
            ("fileClosed", self._on_file_closed),
        ):
            signal = getattr(browse, name, None)
            if signal is not None:
                signal.connect(slot)
                self._connected.append((signal, slot))

    # ================================================================== public API
    @property
    def model(self) -> FlatTreeModel:
        return self._model

    @property
    def view(self) -> FlatTreeView:
        return self._view

    @property
    def history(self) -> History:
        """The history (read it; change it only through this controller)."""
        return self._history

    def location(self) -> NavEntry | None:
        """The selected object (a "Show links" row: its group), or ``None``."""
        return self._location

    def can_back(self) -> bool:
        return self._history.can_back()

    def can_forward(self) -> bool:
        return self._history.can_forward()

    @property
    def busy(self) -> bool:
        """A ``go`` is waiting for pages, a locate, a link or the file to open."""
        return self._job is not None

    def go(self, file_id: int, path: str, *, push: bool = True) -> None:
        """Select ``path`` of file ``file_id``, expanding, paging, locating and rebasing as
        needed (module notes); ``push`` records it in the history."""
        try:
            self._cancel()
            norm = normalize_path(path)
            model = self._model
            if model.file_kind(file_id) is None:
                log.debug("go(%s, %r): the file is not in the tree", file_id, norm)
                return
            if model.filtering and model.flat_row_of(file_id, norm) is None:
                self._clear_filter()
            flat = model.flat_row_of(file_id, norm)
            if flat is not None:
                self._select(file_id, flat, norm, push=push)
                return
            parts = [] if norm == "/" else norm[1:].split("/")
            self._job = _Go(file_id, norm, parts, push)
            self._advance()
        except Exception:
            log_override_error(self, "go")

    def back(self) -> None:
        """Go to the previous history entry (nothing is pushed)."""
        try:
            entry = self._history.back()
            self._transient = False
            self._dwell.stop()
            self._emit_history()
            if entry is not None:
                self.go(entry.file_id, entry.path, push=False)
        except Exception:
            log_override_error(self, "back")

    def forward(self) -> None:
        """Go to the next history entry (nothing is pushed)."""
        try:
            entry = self._history.forward()
            self._transient = False
            self._dwell.stop()
            self._emit_history()
            if entry is not None:
                self.go(entry.file_id, entry.path, push=False)
        except Exception:
            log_override_error(self, "forward")

    def up(self) -> None:
        """Go to the group holding the current object (``go.up``)."""
        try:
            entry = self._location
            if entry is None:
                ref = self._view.current_ref()
                entry = NavEntry(ref.file_id, ref.path) if ref is not None else None
            if entry is None or entry.path in ("", "/"):
                return
            self.go(entry.file_id, posixpath.dirname(entry.path) or "/")
        except Exception:
            log_override_error(self, "up")

    def go_target(self, file_id: int, path: str) -> None:
        """Go to Target of the link at ``path``: a soft link goes to its target (pushed);
        an external link asks for its file (``openTargetRequested``); a broken link reports
        its missing target (``navigationFailed``). Anything else is just selected."""
        try:
            self._cancel()
            norm = normalize_path(path)
            if self._browse.file_info(file_id) is None:
                return
            target = self._target = _Target(file_id, norm, _CALLING)
            token = self._browse.inspect(NAV_VIEW, file_id, norm)
            if self._target is target:
                target.token = token
        except Exception:
            log_override_error(self, "go_target")

    def cancel(self) -> None:
        """Drop an unfinished ``go`` / ``go_target`` (its late results are ignored)."""
        self._cancel()

    def on_selection(self, ref: RowRef | None, reason: str) -> None:
        """The tree's current row changed (``FlatTreeView.currentRefChanged``)."""
        try:
            if reason in _USER_REASONS:
                self._cancel()  # the user took over
            if ref is None:
                self._set_location(None)
                return
            entry = NavEntry(ref.file_id, ref.path or "/")
            self._set_location(entry)
            if ref.kind in _MORE:
                return  # a "Show links" row is not a place to come back to
            if reason == "mouse":
                self._history.visit(entry)
                self._transient = False
                self._dwell.stop()
            elif reason == "keyboard":
                if not self._transient:
                    if self._history.current() != entry:
                        self._history.visit(entry)
                        self._transient = True
                else:
                    before = len(self._history)
                    self._history.replace(entry)
                    if len(self._history) < before:  # moved back onto the entry before it
                        self._transient = False
                self._dwell.start(max(0, int(HISTORY_DWELL_MS)))
            self._emit_history()
        except Exception:
            log_override_error(self, "on_selection")

    def close(self) -> None:
        """Disconnect from the service and stop timers (window shutdown)."""
        self._cancel()
        self._dwell.stop()
        for signal, slot in self._connected:
            with contextlib.suppress(RuntimeError, TypeError):
                signal.disconnect(slot)
        self._connected.clear()

    # ================================================================== the walk
    def _cancel(self) -> None:
        self._job = None
        self._target = None

    def _advance(self) -> None:
        """Run the walk as far as it can go without waiting (re-entrant calls, e.g. a page
        delivered synchronously inside a request, ask for one more pass)."""
        if self._advancing:
            self._again = True
            return
        self._advancing = True
        try:
            while True:
                self._again = False
                job = self._job
                if job is None:
                    return
                self._step(job)
                if not self._again:
                    return
        finally:
            self._advancing = False

    def _end(self, job: _Go) -> bool:
        """Forget ``job`` if it is the current walk; False when a newer ``go`` replaced it
        meanwhile (a stale walk must not select or report anything)."""
        if self._job is not job:
            return False
        self._job = None
        return True

    def _step(self, job: _Go) -> None:
        if job.inspect_token is not None:
            return  # a soft link on the way is being resolved: inspected continues
        model = self._model
        fid = job.file_id
        kind = model.file_kind(fid)
        if kind is None:
            self._end(job)  # the file went away
            return
        if kind == Kind.FILE_OPENING:
            return  # fileReady / fileFailed continue the walk
        root = model.node_for(fid, "/")
        if kind == Kind.FILE_ERROR or root is None:
            self._finish_at(job, "/", push=False)
            return
        if not root.expanded:
            if job.root_expanded or job.node is not None:
                self._end(job)  # the user collapsed the file row meanwhile
                return
            flat = model.flat_row_of(fid, "/")
            if flat is not None:
                model.expand_row(flat)
            job.root_expanded = True
            if self._job is not job:
                return
            if not root.expanded:
                self._end(job)
                return
        node = job.node
        if node is None or model.node_by_id(node.id) is not node:
            if node is not None:  # the tree was reloaded (refresh): walk again from the root
                job.index = 0
                job.position = None
                job.locate_token = None
            node = job.node = root
        while True:
            if self._job is not job:
                return  # a synchronous result inside a model call ended this walk
            if not _shown(node):
                self._end(job)  # the user collapsed a group on the way
                return
            if job.index >= len(job.parts):
                self._finish_at(job, node.path(), push=job.push)
                return
            name = job.parts[job.index]
            row = model.local_row(node, name)
            if row is None and "\\" in name:  # typed as the tree shows it (escaped)?
                for shown in _unescaped(name):
                    row = model.local_row(node, shown)
                    if row is not None:
                        name = job.parts[job.index] = shown
                        break
            if row is None:
                self._missing(job, node, name)
                return
            here = _join(node.path(), name)
            if job.index == len(job.parts) - 1:
                self._finish_at(job, here, push=job.push)
                return
            row_kind = node.kinds[row]
            if row_kind == Kind.GROUP:
                child = node.children.get(row)
                if child is None or not child.expanded:
                    flat = model.flat_row_of(fid, here)
                    if flat is not None:
                        model.expand_row(flat)
                    if self._job is not job:
                        return
                    child = node.children.get(row)
                    if child is None or not child.expanded:
                        self._end(job)  # cannot expand (e.g. filtering)
                        return
                node = job.node = child
                job.index += 1
                job.position = None
                job.locate_token = None
                continue
            if row_kind == Kind.CYCLE:
                ancestor_path = node.cycles.get(row)
                ancestor = model.node_for(fid, ancestor_path) if ancestor_path else None
                if ancestor is None:
                    self._fail_missing(job, node, here)
                    return
                node = job.node = ancestor
                job.index += 1
                job.position = None
                job.locate_token = None
                continue
            if row_kind == Kind.SOFT:
                self._follow_soft(job, node, here)
                return
            self._fail_missing(job, node, here, hint=self._blocked_hint(row_kind, here))
            return

    def _missing(self, job: _Go, node: FNode, name: str) -> None:
        """``name`` is not among ``node``'s loaded links: wait, page, locate, rebase or fail."""
        model = self._model
        if node.error is not None:
            self._fail(job, node, node.error)
            return
        cap = tree_model.NODE_ROW_CAP
        loaded_end = node.base + len(node.names)
        here = _join(node.path(), name)
        position = job.position
        if position is not None:
            if node.pending:
                return
            if position < node.base or position >= node.base + cap or node.budget_stopped:
                start = window_start(position)
                if position >= start + cap:  # a cap below two pages: no context page above
                    start = position - position % tree_model.PAGE_SIZE
                    if position >= start + cap:
                        start = position
                if node.budget_stopped and node.base == start:
                    self._fail_budget(job, node, name)
                    return
                if job.rebases >= _MAX_REBASES:
                    self._fail_missing(job, node, here)
                    return
                job.rebases += 1
                model.rebase(node, start)
                return
            if position < loaded_end or node.exhausted:
                self._fail_missing(job, node, here)  # the group changed since it was located
                return
            if not model.request_more(node, Priority.VISIBLE):
                self._fail_missing(job, node, here)
            return
        if node.pending:
            return  # a page is in flight: pageApplied continues
        if node.exhausted and node.base == 0 and not node.budget_stopped:
            self._fail_missing(job, node, here)
            return
        index_type = node.hint.index_type if node.hint is not None else None
        if (
            node.base == 0
            and not node.exhausted
            and not node.budget_stopped
            and loaded_end < cap
            and loaded_end <= self._router.io_offset_limit(index_type)
            and model.request_more(node, Priority.VISIBLE)
        ):
            return
        if job.locate_token is not None:
            return  # located / requestFailed continue
        if self._browse.file_info(job.file_id) is None:
            self._end(job)
            return
        job.locate_token = _CALLING
        token = self._browse.locate_child(job.file_id, node.path(), name)
        if job.locate_token == _CALLING:
            job.locate_token = token

    def _follow_soft(self, job: _Go, node: FNode, here: str) -> None:
        if here in job.hops or len(job.hops) >= MAX_LINK_HOPS:
            hint = "The path goes through soft links that point at each other."
            self._fail_missing(job, node, here, hint=hint)
            return
        job.hops.append(here)
        job.inspect_token = _CALLING
        token = self._browse.inspect(NAV_VIEW, job.file_id, here)
        if job.inspect_token == _CALLING:
            job.inspect_token = token

    @staticmethod
    def _blocked_hint(kind: int, here: str) -> str | None:
        shown = display_text(here)
        if kind == Kind.EXTERNAL:
            return (
                f"'{shown}' is an external link to another file; use Open Target File on it "
                "to browse that file."
            )
        if kind == Kind.BROKEN:
            return f"'{shown}' is a broken soft link."
        if kind == Kind.DATASET:
            return f"'{shown}' is a dataset, not a group."
        if kind == Kind.DATATYPE:
            return f"'{shown}' is a named datatype, not a group."
        if kind == Kind.USER_LINK:
            return f"'{shown}' is a user-defined link, which TinyH5 cannot follow."
        return None

    # ================================================================== endings
    def _finish_at(self, job: _Go, path: str, *, push: bool) -> None:
        if not self._end(job):
            return
        flat = self._model.flat_row_of(job.file_id, path)
        if flat is not None:
            self._select(job.file_id, flat, path, push=push)

    def _fail(self, job: _Go, node: FNode | None, error: ErrorInfo) -> None:
        """End the walk: the deepest group found (``None``: the file row) stays selected, then
        ``navigationFailed``."""
        if not self._end(job):
            return
        path = node.path() if node is not None else "/"
        flat = self._model.flat_row_of(job.file_id, path)
        if flat is not None:
            self._select(job.file_id, flat, path, push=job.push)
        self.navigationFailed.emit(error)

    def _fail_missing(
        self, job: _Go, node: FNode | None, missing: str, *, hint: str | None = None
    ) -> None:
        error = not_found_error(
            job.target,
            file_path=self._browse.file_path(job.file_id),
            missing=missing,
            hint=hint,
        )
        self._fail(job, node, error)

    def _fail_budget(self, job: _Go, node: FNode, name: str) -> None:
        error = plain_error(
            "BudgetExceededError",
            f"The memory budget is full, so '{display_text(name)}' cannot be listed in "
            f"'{display_text(node.path())}'.",
            hint="Collapse groups you do not need, or close files you are not using.",
            detail=f"tree window of {node.path()!r} stopped by the budget",
        )
        error = dataclasses.replace(
            error, file_path=self._browse.file_path(job.file_id), object_path=node.path()
        )
        self._fail(job, node, error)

    def _select(self, file_id: int, flat: int, path: str, *, push: bool) -> None:
        self._view.select_flat(flat, center=True)
        ref = self._model.ref_at(flat)
        entry = NavEntry(file_id, ref.path if ref is not None and ref.path else path)
        if push:
            self._history.visit(entry)
            self._transient = False
            self._dwell.stop()
        self._set_location(entry)
        self._emit_history()

    def _set_location(self, entry: NavEntry | None) -> None:
        if entry != self._location:
            self._location = entry
            self.locationChanged.emit(entry)

    def _emit_history(self) -> None:
        state = (self._history.can_back(), self._history.can_forward())
        if state != self._history_state:
            self._history_state = state
            self.historyChanged.emit(*state)

    def _clear_filter(self) -> None:
        """Clear the tree filter (through the tree panel's field when there is one)."""
        widget: QWidget | None = self._view
        while widget is not None:
            controller = getattr(widget, "filter_controller", None)
            if controller is not None and shiboken6.isValid(controller):
                controller.clear()
                break
            widget = widget.parentWidget()
        if self._model.filtering:
            self._model.apply_filter(None)

    # ================================================================== slots
    def _on_page_applied(self, payload: object) -> None:
        try:
            job = self._job
            if job is None or not isinstance(payload, tuple) or not payload:
                return
            ref = payload[0]
            if isinstance(ref, RowRef) and ref.file_id == job.file_id:
                self._advance()
        except Exception:
            log_override_error(self, "_on_page_applied")

    def _on_row_state(self, ref: object) -> None:
        try:
            job = self._job
            if job is not None and isinstance(ref, RowRef) and ref.file_id == job.file_id:
                node = job.node
                if node is None or ref.path == node.path():
                    self._advance()
        except Exception:
            log_override_error(self, "_on_row_state")

    def _on_file_event(self, file_id: object) -> None:
        try:
            job = self._job
            if job is not None and file_id == job.file_id:
                self._advance()
        except Exception:
            log_override_error(self, "_on_file_event")

    def _on_located(self, ev: object) -> None:
        try:
            job = self._job
            if not isinstance(ev, Located) or job is None or job.locate_token is None:
                return
            node = job.node
            current = job.parts[job.index] if job.index < len(job.parts) else None
            here = node is not None and ev.group == node.path() and ev.name == current
            if not _token_matches(job.locate_token, ev.token, here=here):
                return
            job.locate_token = None
            if node is None or not here:
                self._advance()  # the walk moved on (refresh): look again
                return
            if ev.position is None:
                self._fail_missing(job, node, _join(node.path(), ev.name))
                return
            job.position = ev.position
            self._advance()
        except Exception:
            log_override_error(self, "_on_located")

    def _on_inspected(self, ev: object) -> None:
        try:
            if not isinstance(ev, Inspected) or ev.view != NAV_VIEW:
                return
            target = self._target
            if target is not None and _token_matches(
                target.token, ev.token, here=(ev.file_id, ev.path) == (target.file_id, target.path)
            ):
                self._target = None
                self._link_target(target, ev)
                return
            job = self._job
            if job is None or job.inspect_token is None:
                return
            last_hop = job.hops[-1] if job.hops else None
            here = ev.file_id == job.file_id and normalize_path(ev.path) == last_hop
            if not _token_matches(job.inspect_token, ev.token, here=here):
                return
            job.inspect_token = None
            resolved = link_target_path(ev.info)
            if resolved is None:  # resolved to something that is not a soft link target
                self._fail_missing(job, job.node, normalize_path(ev.path))
                return
            rest = job.parts[job.index + 1 :]
            job.parts = [*([] if resolved == "/" else resolved[1:].split("/")), *rest]
            job.index = 0
            job.node = None
            job.position = None
            job.locate_token = None
            self._advance()
        except Exception:
            log_override_error(self, "_on_inspected")

    def _link_target(self, target: _Target, ev: Inspected) -> None:
        info = ev.info
        link = info.link
        if link is None:
            self.go(target.file_id, target.path)
            return
        if link.kind == "soft":
            resolved = link_target_path(info)
            if info.kind is NodeKind.BROKEN_LINK or resolved is None:
                self.go(target.file_id, target.path)
                self.navigationFailed.emit(
                    not_found_error(
                        resolved or link.path,
                        file_path=self._browse.file_path(target.file_id),
                        hint=f"'{display_text(target.path)}' is a broken soft link.",
                    )
                )
                return
            self.go(target.file_id, resolved)
            return
        source = self._browse.file_path(target.file_id)
        filename = link.filename or ""
        if not filename or source is None:
            return
        if not (os.path.isabs(filename) or ntpath.isabs(filename)):
            filename = os.path.normpath(os.path.join(os.path.dirname(source), filename))
        self.openTargetRequested.emit(OpenRequest(filename, normalize_path(link.path)))

    def _on_request_failed(self, ev: object) -> None:
        try:
            if not isinstance(ev, RequestFailed):
                return
            target = self._target
            if (
                target is not None
                and ev.op == "inspect"
                and ev.view == NAV_VIEW
                and _token_matches(target.token, ev.token, here=ev.file_id == target.file_id)
            ):
                self._target = None
                self.navigationFailed.emit(ev.error)
                return
            job = self._job
            if job is None or ev.file_id != job.file_id:
                return
            if ev.op == "locate" and job.locate_token is not None:
                if not _token_matches(job.locate_token, ev.token, here=True):
                    return
                job.locate_token = None
            elif ev.op == "inspect" and ev.view == NAV_VIEW and job.inspect_token is not None:
                if not _token_matches(job.inspect_token, ev.token, here=True):
                    return
                job.inspect_token = None
            else:
                return
            self._fail(job, job.node, ev.error)
        except Exception:
            log_override_error(self, "_on_request_failed")

    def _on_file_closed(self, ev: object) -> None:
        try:
            if not isinstance(ev, FileClosed):
                return
            if self._job is not None and self._job.file_id == ev.file_id:
                self._job = None
            if self._target is not None and self._target.file_id == ev.file_id:
                self._target = None
            self._history.drop_file(ev.file_id)
            if self._location is not None and self._location.file_id == ev.file_id:
                self._set_location(None)
            self._emit_history()
        except Exception:
            log_override_error(self, "_on_file_closed")

    def _on_dwell(self) -> None:
        self._transient = False
