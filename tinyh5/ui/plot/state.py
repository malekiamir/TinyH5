"""Per-dataset plot state for the session (contract 4.4.8) [UX20].

:class:`PlotViewState` is what a plot keeps when the user leaves its dataset: the
:class:`~tinyh5.ui.plot.controller.PlotSpec` (series, X, chart, complex part, the current
series), the series styles (:class:`~tinyh5.ui.plot.model.SeriesStyle`: label, palette slot,
visibility, axis side), the visible ranges, the log axes, the histogram bins and the selected
row. :class:`PlotState` keeps the last :data:`PLOT_STATE_ENTRIES` of them in an LRU keyed
``(file_id, file generation, path)``, as M3's ``GridState`` keeps the grid's [UX20]:

* each entry is charged ``measure_graph_bytes(state)`` in ``decoded_strings`` without
  borrowing; a refused charge evicts the oldest entries first, and an entry that still does not
  fit is not kept (the plot then opens with its defaults, never an error);
* an entry above :data:`PLOT_STATE_ENTRY_MAX` drops its styles' labels (labels are rebuilt
  from the column specs when the plot opens again), then its ranges and selection, and is not
  kept when even that is too large;
* a file closed, refreshed or changed forgets its entries (:meth:`PlotState.drop_file`).

Plot settings per dataset are session-only (1.3 #6): nothing here is written to the INI file,
and plot positions never enter navigation history [M3:UX25].

Thread: UI only.
"""

from __future__ import annotations

import collections
import dataclasses
import math
import operator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from tinyh5.core.budget import DECODED_STRINGS, BudgetLease, MemoryBudget
from tinyh5.core.errors import BudgetExceededError
from tinyh5.core.stats import BIN_CHOICES
from tinyh5.core.util import KiB, measure_graph_bytes
from tinyh5.ui.plot.model import SeriesStyle

if TYPE_CHECKING:
    from tinyh5.ui.plot.controller import PlotSpec

__all__ = [
    "PLOT_STATE_ENTRIES",
    "PLOT_STATE_ENTRY_MAX",
    "PlotState",
    "PlotViewState",
]

#: Datasets whose plot state the session keeps [UX20].
PLOT_STATE_ENTRIES: Final = 32
#: Bytes one entry may be charged (``measure_graph_bytes``) [UX20].
PLOT_STATE_ENTRY_MAX: Final = 64 * KiB

type _Key = tuple[int, int, str]


def _range(value: tuple[float, float] | None, name: str) -> tuple[float, float] | None:
    """A visible range as two finite Python floats, low first (``None`` stays ``None``)."""
    if value is None:
        return None
    lo, hi = (float(v) for v in value)
    if not (math.isfinite(lo) and math.isfinite(hi)):
        raise ValueError(f"{name} must be finite, not {value!r}")
    if hi < lo:
        lo, hi = hi, lo
    return (lo, hi)


@dataclass(frozen=True, slots=True)
class PlotViewState:
    """What :class:`PlotState` keeps per dataset: the spec, one style per series of
    ``spec.ys``, the visible X and left-Y ranges (plot coordinates: log10 on a log axis;
    ``None``: the full range), the log axes, the histogram's display bins (a ``BIN_CHOICES``
    entry) and the selected point's row (``None``: nothing selected)."""

    spec: PlotSpec
    styles: tuple[SeriesStyle, ...]  # model.SeriesStyle, one per spec.ys
    x_range: tuple[float, float] | None
    y_range: tuple[float, float] | None
    log_x: bool
    log_y: bool
    bins: int
    selected_row: int | None

    def __post_init__(self) -> None:
        styles = tuple(self.styles)
        if not all(isinstance(s, SeriesStyle) for s in styles):
            raise TypeError("PlotViewState.styles must hold SeriesStyles")
        if len(styles) != len(self.spec.ys):
            raise ValueError(
                f"PlotViewState needs one style per series ({len(self.spec.ys)}), not {len(styles)}"
            )
        object.__setattr__(self, "styles", styles)
        object.__setattr__(self, "x_range", _range(self.x_range, "x_range"))
        object.__setattr__(self, "y_range", _range(self.y_range, "y_range"))
        object.__setattr__(self, "log_x", bool(self.log_x))
        object.__setattr__(self, "log_y", bool(self.log_y))
        bins = operator.index(self.bins)
        if bins not in BIN_CHOICES:
            raise ValueError(f"{bins} bins is not one of the histogram's choices")
        object.__setattr__(self, "bins", bins)
        if self.selected_row is not None:
            row = operator.index(self.selected_row)
            if row < 0:
                raise ValueError(f"selected_row {row} is negative")
            object.__setattr__(self, "selected_row", row)


class PlotState:
    """The session's per-dataset plot states: an LRU of at most ``limit``
    :class:`PlotViewState`\\ s keyed ``(file_id, file generation, path)``, each charged in
    ``decoded_strings`` (no borrowing, contract 3.10). UI thread."""

    def __init__(self, budget: MemoryBudget, limit: int = PLOT_STATE_ENTRIES) -> None:
        self._budget = budget
        self._limit = max(1, operator.index(limit))
        self._entries: collections.OrderedDict[_Key, tuple[PlotViewState, BudgetLease]] = (
            collections.OrderedDict()
        )

    def get(self, file_id: int, gen: int, path: str) -> PlotViewState | None:
        """The state saved for the dataset (marked as recently used), or ``None``."""
        key = (operator.index(file_id), operator.index(gen), path)
        entry = self._entries.get(key)
        if entry is None:
            return None
        self._entries.move_to_end(key)
        return entry[0]

    def put(self, file_id: int, gen: int, path: str, state: PlotViewState) -> None:
        """Save ``state`` for the dataset, replacing what was saved for it. A state that does
        not fit (the entry cap, or the account even after evicting every older entry) is not
        kept."""
        key = (operator.index(file_id), operator.index(gen), path)
        self._drop(key)
        fitted = self._fit(state)
        if fitted is None:
            return
        state, nbytes = fitted
        while True:
            try:
                lease = self._budget.reserve(DECODED_STRINGS, nbytes)
            except BudgetExceededError:
                if not self._entries:
                    return  # the account is full of other holders: not kept
                self._pop_oldest()
                continue
            break
        self._entries[key] = (state, lease)
        while len(self._entries) > self._limit:
            self._pop_oldest()

    def drop_file(self, file_id: int) -> None:
        """Forget every state of a file (closed, refreshed or changed on disk)."""
        for key in [k for k in self._entries if k[0] == file_id]:
            self._drop(key)

    def release(self) -> None:
        """Forget everything and return the charge."""
        while self._entries:
            self._pop_oldest()

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, key: object) -> bool:
        return key in self._entries

    @property
    def nbytes(self) -> int:
        """Bytes charged for the saved states."""
        return sum(lease.nbytes for _, lease in self._entries.values())

    # ------------------------------------------------------------------ internals
    @staticmethod
    def _fit(state: PlotViewState) -> tuple[PlotViewState, int] | None:
        nbytes = measure_graph_bytes(state)
        if nbytes <= PLOT_STATE_ENTRY_MAX:
            return state, nbytes
        # Long labels (a 5,000-character field name) are rebuilt from the specs on open.
        styles = tuple(dataclasses.replace(s, label="") for s in state.styles)
        state = dataclasses.replace(state, styles=styles)
        nbytes = measure_graph_bytes(state)
        if nbytes <= PLOT_STATE_ENTRY_MAX:
            return state, nbytes
        state = dataclasses.replace(state, x_range=None, y_range=None, selected_row=None)
        nbytes = measure_graph_bytes(state)
        if nbytes <= PLOT_STATE_ENTRY_MAX:
            return state, nbytes
        return None

    def _drop(self, key: _Key) -> None:
        entry = self._entries.pop(key, None)
        if entry is not None:
            entry[1].release()

    def _pop_oldest(self) -> None:
        _key, (_state, lease) = self._entries.popitem(last=False)
        lease.release()
