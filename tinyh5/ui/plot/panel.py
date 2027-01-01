"""``PlotPanel``: the center's "plot" page, one dataset's plot (contract 4.4.11, 4.6, 3.11, 5.2).

The panel puts the plot's parts together and keeps them in step with the
:class:`~tinyh5.ui.plot.controller.PlotController` it owns. Top to bottom [UX R5]:

* the **open-time banner box**: what ``PlotOpened.warnings`` says when the plot opens (a virtual
  dataset with missing sources, with [Show Sources]; conversion notes), so these banners never
  move the plot later;
* a vertical splitter (sizes ``plot/below_sizes``) of
    - a horizontal splitter of the **plot area** (the :class:`~tinyh5.ui.plot.view.PlotView`, or
      the loading skeleton until :attr:`PlotRuntime.ready`, or one of the states of 4.6, with
      the "Approximate" chip at its top right) and the
      :class:`~tinyh5.ui.plot.picker.SeriesPanel` (width and collapsed state
      ``plot/series_panel_*``),
    - the **grid host**: the live data grid moves here with Show Data Below Plot
      (``CenterStack.set_data_below``), so the linked cursor stays visible [UX8];
* the **late banner strip** (a stopped overview, a crash, values that could not be read, chart
  notices, a held raise, exports): late banners sit below the plot, never over it, so they never
  move what is drawn (M3 7 #26);
* the readout ``plotReadout`` (no accessible name: its text is read [PL31]) and the status line
  ``plotStatus``.

**pyqtgraph** is imported only inside functions here, and only after the window's
:class:`~tinyh5.ui.plot.runtime.PlotRuntime` is ready (rule 26): the ``PlotView`` is built for
the first show after ``ready``; until then the plot area shows the loading skeleton, and when
the import failed it shows "Cannot show plots" with the import error as its details. The view is
built in an event-loop pass of its own, one pass after the show, and drawn into one pass later:
building it takes tens of milliseconds, and in one go with the tab switch, the layout and the
first drawing it froze the window for up to 180 ms on CI's macOS runner (CI runs 30 and 42).
From the show to the end of the build the I/O thread is held (``PlotPort.hold``): the plot's scan
would otherwise start first and compete with the build for the GIL (CI run 44). The view's modules
are imported by the runtime's helper thread, right after pyqtgraph (:func:`_import_view`).

**What a dataset shows** (``show_dataset``): a given ``PlotSpec`` (the window's Plot, Plot
Selected, Plot Row), else the session's saved state of the dataset (:class:`PlotState`), else
the defaults of 5.2 (:func:`default_spec`): the first float field of a compound (else its first
plottable leaf), the series along the default row dimension at the default slice (column 0 of a
matrix), against the row dimension's scale when it is a plottable 1-D dataset of the same length,
else the row index. The defaults need the dataset's description, which the panel asks for
through ``BrowsePort.inspect`` (the Slicer's shared ``NodeInfo``, rule 22; never
``inspect_node`` here) and, for the scale, one more ``inspect``. The same description gives the
series panel the dataset's columns.

**Wiring.** Controller → view: ``pointsChanged`` pushes the drawn arrays (line points and joins,
scatter points with their source rows and stored values, the histogram, the density grid);
``chartChanged``/``phaseChanged`` push axes, series, log flags and ranges, then hand the view's
plot size and pixel grid back (and again whenever the view box is resized or the device pixel
ratio changes); ``rangesChanged`` sets the view's ranges. View → controller: ``rangeChanged``
(``on_range``), clicks (``select``), resets, keys (zoom, pan, End, Ctrl/⌘+Left/Right) and legend
toggles. Every ``"plot"`` frame of the paint trace goes to ``note_frame`` (3.6 #11), after the
frame. The grid link: a picked point gives ``pointPicked((file_id, path, index, logical))`` of
the plotted dataset (``PlotController.grid_index``).

**Exports** (4.4.9, 4.6): PNG at 2× and SVG are rendered here on the UI thread and written by
``tinyh5-export``; the CSV of the plotted points goes through ``PlotPort.export_csv``. A
finished export sends the status notice "Exported '{file}' ({size})." (``noticeRequested``) and
``exportFinished(path)`` (for the window's Show in Finder); a failed one shows the late banner
"Could not export '{file}': {strerror}. Choose another folder." [Retry] [Details] [Copy].

**pandas tables** (Milestone 5b, 4.5 #4, 3.6.4): ``show_dataset`` also takes a table target
(``"<group>\x00table"``). Its description (the synthetic ``NodeInfo``) gives one column per
compound member with the column's ``source`` (:func:`table_columns`; a pickled column is
``"refused"``, a table without rows has no sources), and every series and X is built through
``services.tables.column_ref`` / ``scale_ref`` (rule 65): plots read the source datasets, a
values-block column as an element of its ``values_block_K`` field, and every series is named by
the table's column (``ColumnRef.name``). The default plot (:func:`table_default_spec`) is the
first plottable column against the frame's index (:func:`table_x`: the dataset at
``info.index_source``, a time axis for a datetime index; the row index when the index cannot
be an X); a table with nothing to plot shows "Nothing to plot" with the reason
(:func:`table_nothing_text`). No ref, ``ScanSpec`` or text ever holds the target's NUL: the
dataset is named by its group (``describe.display_path``).

Per-dataset plot state lives in :class:`~tinyh5.ui.plot.state.PlotState` (32 entries, session
only, 1.3 #6): leaving a dataset saves the controller's snapshot under ``(file_id, file
generation, path)``; a refreshed or changed file drops its states. Plot positions never enter
navigation history [M3:UX25].

Everything here runs on the UI thread; the panel never touches HDF5 or any file (rule 40).
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import logging
import math
import operator
import os
import posixpath
import re
import weakref
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, Final, Literal, cast

import shiboken6
from PySide6.QtCore import QEvent, QObject, Qt, QTimer, Signal
from PySide6.QtGui import QAction, QGuiApplication, QPalette
from PySide6.QtWidgets import (
    QApplication,
    QLabel,
    QSizePolicy,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from tinyh5.core.adapters import split_target
from tinyh5.core.budget import DECODED_STRINGS, BudgetLease, MemoryBudget
from tinyh5.core.decimate import Selector
from tinyh5.core.dtypes import synthetic_compound
from tinyh5.core.errors import BudgetExceededError
from tinyh5.core.nodeinfo import NodeInfo, normalize_path
from tinyh5.core.util import fmt_bytes, measure_graph_bytes
from tinyh5.services import plot_axes as pa
from tinyh5.services import tables
from tinyh5.services.colspec import ColumnSpec, column_specs
from tinyh5.services.describe import display_path, display_text
from tinyh5.services.errorinfo import ErrorInfo
from tinyh5.services.grid_types import ScaleSpec
from tinyh5.services.gridgeom import SliceSpec
from tinyh5.services.plot_types import MAX_SERIES, ColumnRef, ExportDone, PlotFailed, PlotOpened
from tinyh5.services.timefmt import PHANTOM_SCALE_PREFIX
from tinyh5.ui import errors
from tinyh5.ui.errors import ErrorPresenter, Presentation, budget_raise, guarded
from tinyh5.ui.grid.controller import PaintTrace
from tinyh5.ui.plot.controller import (
    ACTION_BUILD_AGAIN,
    ACTION_COPY,
    ACTION_DETAILS,
    ACTION_DISMISS,
    ACTION_RESTART_WORKER,
    ACTION_RETRY,
    ACTION_RIGHT_AXIS,
    ACTION_SHOW_SOURCES,
    ACTION_STOP_RAISE,
    NOTICE_CHART_FAILED,
    NOTICE_DENSITY_AUTO,
    NOTICE_DENSITY_ONE_SERIES,
    NOTICE_HIST_ONE_SERIES,
    NOTICE_RAISE_HELD,
    NOTICE_READ_FAILURE,
    NOTICE_RIGHT_AXIS,
    NOTICE_STOPPED,
    NOTICE_TOO_MANY_SERIES,
    NOTICE_VDS,
    NOTICE_WORKER_CRASHED,
    NOTICE_WORKER_UNAVAILABLE,
    NOTICE_X_NOT_SORTED,
    PlotController,
    PlotSpec,
)
from tinyh5.ui.plot.model import PlotBin, PlotPoint
from tinyh5.ui.plot.picker import AddDatasetDialog, SeriesPanel, refused_reason
from tinyh5.ui.plot.runtime import PlotRuntime
from tinyh5.ui.plot.state import PlotState
from tinyh5.ui.plot.theme import PlotTheme
from tinyh5.ui.theme import log_override_error
from tinyh5.ui.theme.fonts import fallback_data_font
from tinyh5.ui.theme.tokens import Space
from tinyh5.ui.widgets.banner import Banner, Severity
from tinyh5.ui.widgets.states import EmptyState, LoadingState, StatePage, StatePane
from tinyh5.ui.widgets.valuepopup import ValuePopup

if TYPE_CHECKING:
    from tinyh5.services.ports import BrowsePort, PlotPort
    from tinyh5.services.settings import Settings
    from tinyh5.ui.plot.view import PlotView
    from tinyh5.ui.theme.icons import IconSet
    from tinyh5.ui.theme.manager import ThemeManager
    from tinyh5.ui.theme.tokens import Palette

__all__ = [
    "APPROXIMATE_NAME",
    "APPROXIMATE_TEXT",
    "CANNOT_MESSAGE",
    "CANNOT_TITLE",
    "EXPORT_FAILED_HINT",
    "NOTHING_TITLE",
    "RESTART_WORKER_TEXT",
    "SHOW_DATA_TEXT",
    "TABLE_LIST_MAX",
    "TABLE_NO_ROWS_TEXT",
    "WORKER_STATE_MESSAGE",
    "WORKER_STATE_TITLE",
    "PlotPanel",
    "default_spec",
    "export_failed_text",
    "exported_density_text",
    "exported_preview_text",
    "exported_text",
    "row_scale_path",
    "scale_x",
    "svg_scatter_text",
    "table_columns",
    "table_default_spec",
    "table_index_scale",
    "table_nothing_text",
    "table_x",
]

log = logging.getLogger(__name__)

# Exact strings of contract 4.6.
NOTHING_TITLE: Final = "Nothing to plot"
SHOW_DATA_TEXT: Final = "Show Data"
CANNOT_TITLE: Final = "Cannot show plots"
CANNOT_MESSAGE: Final = "The plotting library could not be loaded."
WORKER_STATE_TITLE: Final = "Background work stopped"
WORKER_STATE_MESSAGE: Final = "Histograms and density plots are computed in the background."
RESTART_WORKER_TEXT: Final = "Restart Background Worker"
APPROXIMATE_TEXT: Final = "Approximate"
APPROXIMATE_NAME: Final = "Approximate plot"
EXPORT_FAILED_HINT: Final = "Choose another folder."
#: Milestone 5b: "Nothing to plot" of a pandas table without rows (4.6's wording).
TABLE_NO_ROWS_TEXT: Final = "This table has no rows."
#: Milestone 5b: columns of a table the plot describes on the UI thread (its series panel's
#: list; :func:`table_columns`). Measured with a 6,001-column frame (swap 3.2 GB used of 4.1,
#: load 5.5): describing 4,096 took 67.5 ms and filling the series panel with them 75.5 ms on
#: the UI thread, so a quarter of that is described (about 17 + 19 ms).
TABLE_LIST_MAX: Final = 1_024
_EXPORT_AS_PNG: Final = "Export as PNG…"
_CHART_NAMES: Final = {
    "line": "Line chart",
    "scatter": "Scatter plot",
    "density": "Density plot",
    "histogram": "Histogram",
}

#: The phases in which the plot draws (the view shows the controller's arrays).
_ACTIVE: Final = frozenset({"coarse", "scanning", "ready"})
#: Late banners, in their order in the strip (the controller's notice kinds, then the
#: panel's own: a failed export, a refused scatter SVG).
_LATE_ORDER: Final[tuple[str, ...]] = (
    NOTICE_RAISE_HELD,
    NOTICE_WORKER_CRASHED,
    NOTICE_WORKER_UNAVAILABLE,
    NOTICE_STOPPED,
    NOTICE_READ_FAILURE,
    NOTICE_CHART_FAILED,
    NOTICE_X_NOT_SORTED,
    NOTICE_DENSITY_AUTO,
    NOTICE_HIST_ONE_SERIES,
    NOTICE_DENSITY_ONE_SERIES,
    NOTICE_RIGHT_AXIS,
    "export",
    "svg",
)
_SEVERITY: Final[dict[str, Severity]] = {
    NOTICE_RAISE_HELD: "info",
    NOTICE_WORKER_CRASHED: "warning",
    NOTICE_WORKER_UNAVAILABLE: "warning",
    NOTICE_STOPPED: "info",
    NOTICE_READ_FAILURE: "warning",
    NOTICE_CHART_FAILED: "warning",
    NOTICE_X_NOT_SORTED: "info",
    NOTICE_DENSITY_AUTO: "info",
    NOTICE_HIST_ONE_SERIES: "info",
    NOTICE_DENSITY_ONE_SERIES: "info",
    NOTICE_RIGHT_AXIS: "info",
    "export": "warning",
    "svg": "info",
}
#: Banners whose own buttons end them (Stop Raise, Dismiss): no close button.
_NOT_CLOSABLE: Final = frozenset({NOTICE_RAISE_HELD, NOTICE_RIGHT_AXIS})
#: Late banners that outlive a re-open of the same plot (the panel's own).
_PANEL_KINDS: Final = frozenset({"export", "svg"})
_EXPORT_RETRY: Final = "export_retry"
_EXPORT_DETAILS: Final = "export_details"
_EXPORT_COPY: Final = "export_copy"
_EXPORT_PNG: Final = "export_png"
_PERCENT_RE: Final = re.compile(r"(\d+)% scanned")
#: Margin of the "Approximate" chip from the plot area's top right corner.
_CHIP_MARGIN: Final = Space.S1
_CHIP_QSS: Final = (
    "QLabel#plotApproximate { background: $window; color: $secondary_text; "
    "border: 1px solid $border; border-radius: 4px; padding: 1px 6px; }"
)

type ExportKind = Literal["png", "svg", "csv"]
type _Epoch = tuple[int, int, str]


# =================================================================================== texts
def exported_text(file: str, size: int | None) -> str:
    """4.6 "Export finished": "Exported '{file}' ({size})." (no size when it is unknown)."""
    if size is None:
        return f"Exported '{file}'."
    return f"Exported '{file}' ({fmt_bytes(size)})."


def exported_preview_text(file: str, percent: int) -> str:
    """4.6 "Export finished" from a preview: "Exported '{file}' from the approximate preview
    ({p}% scanned)."."""
    return f"Exported '{file}' from the approximate preview ({percent}% scanned)."


def exported_density_text(  # noqa: PLR0917  (the six numbers of the 4.6 text)
    file: str, size: int | None, nx: int, ny: int, px: int, py: int
) -> str:
    """4.6 "Export finished", a density SVG with merged bins: ``nx`` × ``ny`` written, ``px``
    × ``py`` shown."""
    shown = f" ({fmt_bytes(size)})" if size is not None else ""
    return (
        f"Exported '{file}'{shown} with {nx:,} × {ny:,} density bins (the plot shows "
        f"{px:,} × {py:,}); export as PNG for every bin."
    )


def export_failed_text(file: str, strerror: str) -> str:
    """4.6 "Export failed": "Could not export '{file}': {strerror}." and its hint."""
    reason = strerror.rstrip(".") or "unknown error"
    return f"Could not export '{file}': {reason}. {EXPORT_FAILED_HINT}"


def svg_scatter_text(points: int) -> str:
    """4.6 "Scatter SVG too large"."""
    return (
        f"SVG export of a scatter plot is limited to 10,000 points (this one has {points:,}). "
        "Export as PNG instead, or zoom in."
    )


# =================================================================================== defaults
def _specs_of(info: NodeInfo) -> tuple[ColumnSpec, ...]:
    """The dataset's column specs without its convention attributes (``()`` without a type):
    plottability depends on the datatype only (``plot_axes.plottable``); the attributes only
    turn numbers into times, which the opened plot's own specs carry."""
    if info.dtype_info is None:
        return ()
    try:
        return column_specs(info, {}, {})
    except (ValueError, TypeError):
        return ()


def _default_member(columns: Sequence[ColumnSpec]) -> tuple[str, ...]:
    """5.2's compound default: the first ``float`` field, else the first plottable leaf, else
    none (``job_plot_open`` then names the compound's reason)."""
    for spec in columns:
        if spec.kind == "float" and pa.plottable(spec) is None:
            return spec.member_path
    for spec in columns:
        if pa.plottable(spec) is None:
            return spec.member_path
    return ()


def _row_dim(info: NodeInfo, columns: Sequence[ColumnSpec]) -> int:
    shape = info.shape or ()
    if not shape:
        return 0
    compound = any(c.member_path for c in columns)
    return SliceSpec.default(shape, compound=compound).row_dim


def default_spec(
    path: str, info: NodeInfo, columns: Sequence[ColumnSpec], *, x: ColumnRef | None = None
) -> PlotSpec:
    """The plot a dataset shows by default (5.2): a Line of the first float field of a compound
    (else its first plottable leaf), of the values of a plain dataset along the default row
    dimension at the default slice (``SliceSpec.default``: column 0 of a matrix, index 0 of the
    other dimensions), against ``x`` (:func:`scale_x`) or the row index. A null, scalar,
    zero-size or unplottable dataset gets a series all the same: ``job_plot_open`` names why it
    cannot be plotted (4.6)."""
    shape = info.shape
    if info.is_empty or shape is None or shape == ():
        return PlotSpec((ColumnRef(path),), None, "line", True, Selector.VALUE)
    compound = any(c.member_path for c in columns)
    member = _default_member(columns) if compound else ()
    ref = ColumnRef(path, member, _row_dim(info, columns), (0,) * len(shape))
    plottable = math.prod(shape) > 0 and shape[ref.axis] > 1
    return PlotSpec((ref,), x if plottable else None, "line", True, Selector.VALUE)


def row_scale_path(path: str, info: NodeInfo, columns: Sequence[ColumnSpec]) -> str | None:
    """The path of the dimension scale attached to the default row dimension, when there is
    exactly one with a known path that is not a netCDF phantom dimension (the grid's rule,
    ``ScaleSpec``) and not the dataset itself; else None. For a table target (5b 4.5 #4) the
    dataset holding its index (``info.index_source``: a fixed frame's ``axis1``, a table
    format's ``table`` compound), when it has one and two rows or more."""
    shape = info.shape
    if split_target(path) is not None:
        source = info.index_source
        if source is None or info.is_empty or not shape or shape[0] < 2:
            return None
        return source.path
    if info.is_empty or not shape:
        return None
    dim = _row_dim(info, columns)
    if dim >= len(info.dim_scales):
        return None
    refs = info.dim_scales[dim]
    if len(refs) != 1:
        return None
    scale = refs[0]
    if scale.path is None or scale.name.startswith(PHANTOM_SCALE_PREFIX):
        return None
    if normalize_path(scale.path) == normalize_path(path):
        return None
    return scale.path


def scale_x(scale_path: str, scale: NodeInfo, length: int) -> ColumnRef | None:
    """The default X (5.2, 7 #7): the row dimension's scale when it is a 1-D dataset of
    ``length`` values that can be an X axis (``plot_axes.x_capable``); else None (the row
    index)."""
    if not scale.is_dataset or scale.is_empty or scale.shape != (int(length),):
        return None
    specs = _specs_of(scale)
    if len(specs) != 1 or not pa.x_capable(specs[0]):
        return None
    return ColumnRef(scale_path)


# =================================================================================== tables
def _refused_type(spec: ColumnSpec) -> bool:
    """A member of a table target's compound holding a pickled column: the zero-byte opaque
    type ``core.tables`` gives it (never read, rule 63)."""
    dtype = spec.dtype
    return dtype.hdf5_class == "opaque" and dtype.size == 0


def table_columns(info: NodeInfo) -> tuple[ColumnSpec, ...]:
    """The columns of a table target as the plot lists them (5b 3.6.4): one spec per member
    of its synthetic compound (named by the table's column), each with its ``source`` from
    ``info.sources`` (rule 65); a pickled column is ``"refused"``; a table without rows has no
    sources (pandas keeps one-value placeholders there, so nothing is plotted), nor has a
    member nested inside a column (pandas writes none). Kinds are the stored types' (a pandas
    time column is its int64 here; the opened plot's axis is a time axis).

    Only the first :data:`TABLE_LIST_MAX` (1,024) columns are described: describing a column
    and listing it in the series panel cost about 35 µs on the UI thread (a 100,000-column
    frame took 963 ms to describe, W3-B), so a wider table lists its first 1,024 columns in the
    series panel; the grid's Plot Selected and Plot Column plot any column (their refs come
    from the grid's I/O-thread specs)."""
    dti = info.dtype_info
    if dti is not None and len(dti.fields) > TABLE_LIST_MAX:
        shown = dti.fields[:TABLE_LIST_MAX]
        info = dataclasses.replace(
            info,
            dtype_info=synthetic_compound([f.name for f in shown], [f.type for f in shown]),
            sources=info.sources[:TABLE_LIST_MAX],
        )
        dti = info.dtype_info
    specs = _specs_of(info)
    if not specs or dti is None or not dti.fields:
        return specs
    order = {f.name: i for i, f in enumerate(dti.fields)}
    rows = info.shape[0] if info.shape else 0
    sources = info.sources if rows > 0 and len(info.sources) == len(dti.fields) else ()
    out: list[ColumnSpec] = []
    for spec in specs:
        i = order.get(spec.member) if spec.member is not None else None
        nested = len(spec.member_path) != 1
        source = sources[i] if sources and i is not None and not nested else None
        if _refused_type(spec):
            out.append(dataclasses.replace(spec, kind="refused", source=source))
        else:
            out.append(dataclasses.replace(spec, source=source))
    return tuple(out)


def _table_rows(info: NodeInfo) -> int:
    shape = info.shape
    return int(shape[0]) if shape else 0


def _index_name(info: NodeInfo) -> str:
    """The table's index name (its row scale's), "index" when it has none."""
    refs = info.dim_scales[0] if info.dim_scales else ()
    return refs[0].name if len(refs) == 1 and refs[0].name else "index"


def table_default_spec(
    path: str, info: NodeInfo, columns: Sequence[ColumnSpec], *, x: ColumnRef | None = None
) -> PlotSpec | None:
    """The plot a table target shows by default (5b 4.5 #4): a Line of its first plottable
    column against ``x`` (:func:`table_x`, the frame's index) or the row index; ``None`` when
    no column can be plotted (pickled columns, a table without rows: :func:`table_nothing_text`
    says why). Every ref is ``services.tables.column_ref``'s (rule 65)."""
    n = _table_rows(info)
    for spec in columns:
        if spec.kind == "refused" or pa.plottable(spec) is not None:
            continue
        ref = _table_ref(path, spec)
        if ref is None:
            continue
        return PlotSpec((ref,), x if n > 1 else None, "line", True, Selector.VALUE)
    return None


def _table_ref(path: str, spec: ColumnSpec) -> ColumnRef | None:
    """``services.tables.column_ref`` of a table's column; None for a pickled column, a
    table without rows or a malformed source (hostile metadata: no plot of it)."""
    try:
        return tables.column_ref(path, spec, 0, (0,))
    except ValueError:
        return None


def table_nothing_text(info: NodeInfo, columns: Sequence[ColumnSpec]) -> str:
    """Why a table target has nothing to plot (4.6's wording): "This table has no rows." for
    a table without rows; for one column "Its values are {kind}. Plots need numbers,
    booleans, enums or times."; else "None of its {n:,} columns holds numbers, booleans, enums
    or times."."""
    if _table_rows(info) == 0:
        return TABLE_NO_ROWS_TEXT
    if len(columns) == 1:
        kind = refused_reason(columns[0])
        return f"Its values are {kind}. Plots need numbers, booleans, enums or times."
    return f"None of its {len(columns):,} columns holds numbers, booleans, enums or times."


def table_index_scale(info: NodeInfo, scale: NodeInfo) -> ScaleSpec | None:
    """The index of a table target as a row scale (5b 3.6.4) when ``scale``, the dataset at
    ``info.index_source``, gives an X-capable column (``plot_axes.x_capable``) of the table's
    length: named by the index's name, its ``source`` set (rule 65); else None (a text index,
    MultiIndex rows, no index, fewer than two rows)."""
    source = info.index_source
    n = _table_rows(info)
    shape = scale.shape
    if source is None or n < 2 or not scale.is_dataset or scale.is_empty or not shape:
        return None
    if not 0 <= source.axis < len(shape) or shape[source.axis] != n:
        return None
    specs = _specs_of(scale)
    member = tuple(source.member)
    if member:
        spec = next((s for s in specs if s.member_path == member), None)
    else:
        spec = specs[0] if len(specs) == 1 else None
    if spec is None or source.sub is not None or not pa.x_capable(spec):
        return None
    column = dataclasses.replace(spec, source=source)
    return ScaleSpec(0, scale.path, _index_name(info), n, False, column, source=source)


def table_x(info: NodeInfo, scale: NodeInfo) -> ColumnRef | None:
    """The default X of a table target (5b 4.5 #4): ``services.tables.scale_ref`` of
    :func:`table_index_scale` (the frame's index, named by the index's name; a time axis for
    a datetime index once plotted), else None (the row index)."""
    index = table_index_scale(info, scale)
    if index is None:
        return None
    try:
        return tables.scale_ref(index)
    except ValueError:  # a malformed source: the row index instead
        return None


def _fallback_spec(path: str) -> PlotSpec:
    """The plot of an object that could not be described: ``job_plot_open`` names why."""
    return PlotSpec((ColumnRef(path),), None, "line", True, Selector.VALUE)


def _with_allowance(error: ErrorInfo, allowance: int) -> ErrorInfo:
    """``error`` of a read sent with a temporary raise of ``allowance`` bytes, with the raise
    that lets it through as ``required_raise``: core counts the allowance as free memory, so
    ``needed - available`` is only the gap above it (as the grid's panel does)."""
    if allowance <= 0 or error.kind != "BudgetExceededError":
        return error
    if error.get("required_raise") is not None:
        return error
    needed, available = error.get("needed"), error.get("available")
    if not isinstance(needed, int) or not isinstance(available, int) or needed <= available:
        return error
    extra = (*error.extra, ("required_raise", allowance + needed - available))
    return dataclasses.replace(error, extra=extra)


def _strerror(error: ErrorInfo) -> str:
    """The operating system's words for a failed write (``errno``), else the error's message."""
    number = error.get("errno")
    if isinstance(number, int) and number > 0:
        with contextlib.suppress(ValueError, OverflowError):
            return os.strerror(number)
    if not error.internal and error.user_message:
        return error.user_message
    return error.detail or error.user_message


def _call_alive(ref: weakref.ref[PlotPanel], method: str, *args: object) -> None:
    """Call ``method`` of the panel ``ref`` names while it is alive (an export's helper thread
    answers after the panel may have been deleted)."""
    panel = ref()
    if panel is None or not shiboken6.isValid(panel):
        return
    getattr(panel, method)(*args)


# =================================================================================== helpers
def _import_view() -> None:
    """The modules :meth:`PlotPanel._make_view` needs (``PlotRuntime.import_too``: on the helper
    thread, after pyqtgraph)."""
    import tinyh5.ui.plot.view  # noqa: F401, PLC0415  (R13: inside a function, after pyqtgraph)


class _PlotTrace(PaintTrace):
    """The panel's paint trace: every ``"plot"`` frame is also handed to ``on_frame`` (the
    controller's slow-frame rule, 3.6 #11). Holds the panel weakly (no reference cycle through a
    QObject, rule 25)."""

    __slots__ = ("_owner",)

    def __init__(self, owner: PlotPanel) -> None:
        super().__init__()
        self._owner = weakref.ref(owner)

    def record(self, part: str, started_ns: int, duration_ms: float) -> None:
        super().record(part, started_ns, duration_ms)
        if part != "plot":
            return
        owner = self._owner()
        if owner is not None and shiboken6.isValid(owner):
            owner._note_frame(float(duration_ms))


@dataclasses.dataclass(slots=True)
class _Csv:
    """A CSV export the I/O thread is writing."""

    path: str
    preview: int | None


@dataclasses.dataclass(frozen=True, slots=True)
class _Merged:
    """A density SVG's merged grid (the export notice)."""

    nx: int
    ny: int
    px: int
    py: int


# =================================================================================== PlotPanel
class PlotPanel(QWidget):
    """The Plot tab's page (objectName ``plotPanel``; contract 4.4.11). UI thread.

    Signals (4.4.11): ``pointPicked`` and ``showInDataRequested`` carry ``(file_id, path, index,
    logical)`` of the plotted dataset (``logical`` None keeps the grid's column);
    ``noticeRequested(str)`` (status-bar notices: exports, "too many series");
    ``showDataRequested()`` (the empty state's Show Data); ``restartWorkerRequested()`` (the
    worker banner's and state's button); ``contextMenuRequested(QPoint)`` (global position).
    Additions: ``showSummaryRequested()`` (Show Sources of the VDS banner),
    ``referenceActivated((file_id, path, None))`` (the error state's "Go to Enclosing Group"),
    ``exportFinished(path)`` (emitted with an export's notice, so the window can offer Show in
    Finder)."""

    pointPicked = Signal(object)  # noqa: N815
    showInDataRequested = Signal(object)  # noqa: N815
    noticeRequested = Signal(str)  # noqa: N815
    showDataRequested = Signal()  # noqa: N815
    restartWorkerRequested = Signal()  # noqa: N815
    contextMenuRequested = Signal(object)  # noqa: N815
    showSummaryRequested = Signal()  # noqa: N815
    referenceActivated = Signal(object)  # noqa: N815
    exportFinished = Signal(object)  # noqa: N815
    #: The ``PlotView`` exists from now on (:attr:`view`); nothing is drawn into it yet.
    viewBuilt = Signal()  # noqa: N815

    def __init__(  # noqa: PLR0917  (the signature is contract 4.4.11's)
        self,
        plots: PlotPort,
        browse: BrowsePort,
        budget: MemoryBudget,
        settings: Settings,
        theme: ThemeManager,
        icons: IconSet,
        runtime: PlotRuntime,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("plotPanel")
        self.setAccessibleName("Plot")
        self._plots = plots
        self._browse = browse
        self._budget = budget
        self._settings = settings
        self._theme = theme
        self._icons = icons
        self._runtime = runtime
        self._plot_theme = PlotTheme.from_tokens(theme.tokens, dark=self._dark())

        self._current: tuple[int, str] | None = None
        self._file_gens: dict[int, int] = {}
        self._x_choice: dict[tuple[int, str], ColumnRef | None] = {}
        self._awaiting = False  # the default spec waits for the dataset's description
        self._inspect_view = ("plot-describe", 0)
        self._info_token: int | None = None
        self._scale_token: int | None = None
        self._scale_path: str | None = None
        self._info: NodeInfo | None = None
        self._columns: tuple[ColumnSpec, ...] = ()
        self._columns_lease: BudgetLease | None = None
        self._inspect_error: ErrorInfo | None = None
        #: Milestone 5b: why a table target shown has nothing to plot (no ref to open)
        self._table_empty: str | None = None
        #: Milestone 5b: a table target's index as the X combo's row scale (when X-capable)
        self._index_scale: ScaleSpec | None = None
        self._runtime_error: str | None = runtime.error if not runtime.is_ready else None
        self._chart_blocked = False  # a histogram or density waits for the worker (4.6)
        self._worker_retry = False
        self._raised = 0
        self._hovered: PlotPoint | PlotBin | None = None
        self._grid_row: int | None = None
        self._data_below = False
        self._side_applied = False
        self._seen_opened: PlotOpened | None = None
        self._picker_key: tuple[object, ...] | None = None
        self._page_key: tuple[object, ...] | None = None
        self._dismissed: set[str] = set()
        self._adding: tuple[AddDatasetDialog, PlotSpec] | None = None
        self._add_dialog: AddDatasetDialog | None = None
        self._export_dialog: QWidget | None = None
        self._csv: _Csv | None = None
        self._sizes: dict[str, int] = {}
        self._export_error: tuple[str, str, ExportKind, str] | None = None
        self._frames: list[float] = []
        self._log_pushed: tuple[bool, bool] = (False, False)  # the view's log flags
        self._empty_mode: Literal["show_data", "restart"] = "show_data"

        #: One plot's state and requests.
        self.controller = PlotController(plots, browse, budget, settings, parent=self)
        #: Saved per-dataset plot states (session only, 1.3 #6).
        self.states = PlotState(budget)
        #: The plot's frames (the window registers it with the watchdog and the overlay).
        self.paint_trace: PaintTrace = _PlotTrace(self)
        #: The plot widget, built one pass after the first show after ``PlotRuntime.ready``.
        self.view: PlotView | None = None

        # -- open-time banners ------------------------------------------------------------
        self.open_box = QWidget(self)
        self.open_box.setObjectName("plotOpenBanners")
        self._open_layout = QVBoxLayout(self.open_box)
        self._open_layout.setContentsMargins(0, 0, 0, 0)
        self._open_layout.setSpacing(0)
        self.open_box.hide()

        # -- the plot area: states over the view host, the chip on top ----------------------
        self.plot_area = QWidget(self)
        self.plot_area.setObjectName("plotArea")
        self._view_host = StatePane()
        self._view_host.setObjectName("plotViewHost")
        self._view_layout = QVBoxLayout(self._view_host)
        self._view_layout.setContentsMargins(0, 0, 0, 0)
        self._view_layout.setSpacing(0)
        self._empty_action = QAction(SHOW_DATA_TEXT, self)
        self._empty_action.triggered.connect(self._on_empty_action)
        self.empty_state = EmptyState(
            "info", NOTHING_TITLE, "", icons=icons, action=self._empty_action
        )
        self.empty_state.setObjectName("plotEmptyState")
        self.state = StatePage(
            self._view_host,
            icons=icons,
            theme=theme,
            empty=self.empty_state,
            loading=LoadingState(theme=theme),
            parent=self.plot_area,
        )
        self.state.setObjectName("plotStates")
        area = QVBoxLayout(self.plot_area)
        area.setContentsMargins(0, 0, 0, 0)
        area.setSpacing(0)
        area.addWidget(self.state, 1)
        self.chip = QLabel(APPROXIMATE_TEXT, self.plot_area)
        self.chip.setObjectName("plotApproximate")
        self.chip.setAccessibleName(APPROXIMATE_NAME)
        self.chip.setTextFormat(Qt.TextFormat.PlainText)
        self.chip.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.chip.hide()
        theme.register_qss(self.chip, _CHIP_QSS)
        self.plot_area.installEventFilter(self)

        # -- the series panel and the splitters --------------------------------------------
        self.series_panel = SeriesPanel(dark=self._dark())
        self.side_splitter = QSplitter(Qt.Orientation.Horizontal)
        self.side_splitter.setObjectName("plotSideSplitter")
        self.side_splitter.setChildrenCollapsible(True)
        self.side_splitter.addWidget(self.plot_area)
        self.side_splitter.addWidget(self.series_panel)
        self.side_splitter.setCollapsible(0, False)
        self.side_splitter.setStretchFactor(0, 1)
        self.side_splitter.setStretchFactor(1, 0)
        self._grid_host = QWidget()
        self._grid_host.setObjectName("plotGridHost")
        self._grid_layout = QVBoxLayout(self._grid_host)
        self._grid_layout.setContentsMargins(0, 0, 0, 0)
        self._grid_layout.setSpacing(0)
        self.below_splitter = QSplitter(Qt.Orientation.Vertical, self)
        self.below_splitter.setObjectName("plotBelowSplitter")
        self.below_splitter.addWidget(self.side_splitter)
        self.below_splitter.addWidget(self._grid_host)
        self.below_splitter.setCollapsible(0, False)
        self.below_splitter.setStretchFactor(0, 1)
        self._grid_host.hide()

        # -- late banners, readout, status --------------------------------------------------
        self.late_strip = QWidget(self)
        self.late_strip.setObjectName("plotLateBanners")
        self._late_layout = QVBoxLayout(self.late_strip)
        self._late_layout.setContentsMargins(0, 0, 0, 0)
        self._late_layout.setSpacing(0)
        self.late_strip.hide()
        self._late: dict[str, Banner] = {}
        self.readout = QLabel(self)
        self.readout.setObjectName("plotReadout")  # no accessible name: its text is read [PL31]
        self.status = QLabel(self)
        self.status.setObjectName("plotStatus")
        self.status.setAccessibleName("Plot status")
        self.status.setForegroundRole(QPalette.ColorRole.PlaceholderText)  # secondary_text
        for label in (self.readout, self.status):
            label.setTextFormat(Qt.TextFormat.PlainText)
            label.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            label.setContentsMargins(Space.S1, 0, Space.S1, 0)
            # One fixed height: a line that changes or empties never moves the plot.
            label.setFixedHeight(label.fontMetrics().height() + Space.HALF * 2)
            label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)

        #: Details of a banner (an error's text).
        self.popup = ValuePopup(
            theme,
            fallback_data_font(),
            self,
            object_name="plotDetailsPopup",
            accessible_name="Details",
        )

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self.open_box)
        layout.addWidget(self.below_splitter, 1)
        layout.addWidget(self.late_strip)
        layout.addWidget(self.readout)
        layout.addWidget(self.status)

        # -- timers (rule 25: parented) -----------------------------------------------------
        self._geometry_timer = QTimer(self)
        self._geometry_timer.setSingleShot(True)
        self._geometry_timer.timeout.connect(self._sync_geometry)
        self._frame_timer = QTimer(self)
        self._frame_timer.setSingleShot(True)
        self._frame_timer.timeout.connect(self._flush_frames)
        self._refresh_timer = QTimer(self)
        self._refresh_timer.setSingleShot(True)
        self._refresh_timer.timeout.connect(self._refresh_now)
        #: The view and the series panel follow a phase or chart change one pass later, once
        #: the controller has finished the handler that announced it (it announces the phase
        #: before choosing the chart, and a pixel grid handed back then would redraw a stale
        #: chart).
        self._sync_timer = QTimer(self)
        self._sync_timer.setSingleShot(True)
        self._sync_timer.timeout.connect(self._sync_now)
        #: The view is built in a pass of its own (see the module docstring).
        self._build_timer = QTimer(self)
        self._build_timer.setSingleShot(True)
        self._build_timer.timeout.connect(self._build_view)
        #: The I/O thread's hold while that timer is active (empty otherwise).
        self._build_hold = contextlib.ExitStack()
        runtime.import_too(_import_view)

        # -- wiring ---------------------------------------------------------------------------
        c = self.controller
        c.phaseChanged.connect(self._on_phase)
        c.pointsChanged.connect(self._on_points)
        c.rangesChanged.connect(self._on_ranges)
        c.statusChanged.connect(self._on_status)
        c.noticeRaised.connect(self._on_notice)
        c.chartChanged.connect(self._on_chart)
        c.selectionChanged.connect(self._on_selection)
        c.fatalError.connect(self._on_fatal)
        sp = self.series_panel
        sp.specEdited.connect(self._on_spec_edited)
        sp.styleEdited.connect(self._on_style_edited)
        sp.currentSeriesChanged.connect(self._on_current_series)
        sp.seriesRemoved.connect(self._on_series_removed)
        sp.binsEdited.connect(self._on_bins)
        sp.togglesEdited.connect(self._on_toggles)
        sp.addDatasetRequested.connect(self._on_add_requested)
        sp.xDatasetRequested.connect(self._on_x_requested)
        sp.noticeRequested.connect(self.noticeRequested)
        self.state.actionTriggered.connect(self._on_error_action)
        self.below_splitter.splitterMoved.connect(self._on_below_moved)
        self.side_splitter.splitterMoved.connect(self._on_side_moved)
        runtime.ready.connect(self._on_runtime_ready)
        runtime.failed.connect(self._on_runtime_failed)
        theme.changed.connect(self._on_theme)
        for source, name, slot in (
            (browse, "fileClosed", self._on_file_closed),
            (browse, "fileRefreshed", self._on_file_refreshed),
            (browse, "fileStateChanged", self._on_file_state),
            (browse, "inspected", self._on_inspected),
            (browse, "requestFailed", self._on_request_failed),
            (browse, "workerStateChanged", self._on_worker_state),
            (plots, "exportDone", self._on_export_done),
            (plots, "failed", self._on_plot_failed),
        ):
            signal = getattr(source, name, None)
            if signal is not None:
                signal.connect(slot)
        self._sync_toggles()
        self._update_labels()

    # =============================================================================== API
    def show_dataset(self, file_id: int, path: str, *, spec: PlotSpec | None = None) -> None:
        """Plot the dataset ``path`` of ``file_id``: ``spec`` when given, else the session's
        saved plot of the dataset, else its defaults (5.2, :func:`default_spec`). Showing the
        dataset already shown keeps its plot (a new ``spec`` replaces what is plotted)."""
        if spec is not None and not isinstance(spec, PlotSpec):
            raise TypeError(f"spec must be a PlotSpec, not {type(spec).__name__}")
        file_id = operator.index(file_id)
        key = (file_id, normalize_path(path))
        c = self.controller
        if self._current == key and (c.phase != "idle" or self._awaiting):
            if spec is None and c.phase == "error" and self._inspect_error is None:
                c.retry()  # selected again: a new attempt, as a new selection would
                return
            if spec is not None and spec != c.spec:
                self._awaiting = False
                if c.spec is None:
                    c.open(file_id, key[1], spec)
                else:
                    c.set_spec(spec)
            return
        self._leave(save=True)
        self._current = key
        self._build_view_soon()
        if self.view is not None:
            self.view.set_dataset(self._dataset_name())
        self.state.show_loading()
        self._page_key = None
        state = self.states.get(file_id, self._file_gens.get(file_id, 0), key[1])
        if state is not None:
            if spec is None:
                spec = state.spec
            elif (state.spec.ys, state.spec.x) != (spec.ys, spec.x):
                state = None  # another series set: the saved view does not apply
        known = self._browse.file_info(file_id) is not None
        if known:
            self._inspect(file_id, key[1])
        if spec is not None:
            c.open(file_id, key[1], spec, state)
        elif known:
            self._awaiting = True
        elif split_target(key[1]) is None:  # not an open file: the open job names the error
            c.open(file_id, key[1], _fallback_spec(key[1]))
        # (a table target of a file that is not open has no ref to open: it stays loading
        # until the window leaves it, as an unknown file's plot does)
        self._update_page()
        self._update_labels()

    def clear(self) -> None:
        """Leave the dataset: its plot's state is saved in :attr:`states`, the controller
        closes (requests and scans cancelled, 7 #3; every lease released)."""
        self._leave(save=True)

    def current(self) -> tuple[int, str] | None:
        """``(file_id, path)`` of the dataset shown, or None."""
        return self._current

    def grid_host(self) -> QWidget:
        """The lower half of the vertical splitter: the data grid's place with Show Data Below
        Plot (``CenterStack`` moves the ``GridPanel`` in and out)."""
        return self._grid_host

    def set_data_below(self, on: bool) -> None:
        """Show or hide the grid host under the plot (sizes ``plot/below_sizes``)."""
        on = bool(on)
        if on == self._data_below:
            return
        self._data_below = on
        self._grid_host.setVisible(on)
        if on:
            plot, grid = self._settings.below_sizes()
            self.below_splitter.setSizes([plot, grid])

    def data_below_shown(self) -> bool:
        """Show Data Below Plot is on and the data grid sits under the plot now."""
        return self._data_below and self._grid_layout.count() > 0

    def has_focus_within(self) -> bool:
        """The keyboard focus is on a part of the plot (the view, the series panel, the
        banners), not on the data grid below it."""
        focus = QApplication.focusWidget()
        if focus is None or not (focus is self or self.isAncestorOf(focus)):
            return False
        return not (focus is self._grid_host or self._grid_host.isAncestorOf(focus))

    def copy_readout(self) -> str | None:
        """Copy the selected point's stored values ``row\\tx\\ty`` (a bar's or bin's bounds and
        count) to the clipboard and return them (7 #20); None when nothing is selected."""
        text = self.controller.copy_text()
        if text is None:
            return None
        clipboard = QGuiApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(text)
        return text

    def export(self, kind: ExportKind) -> None:
        """Export Plot as PNG / SVG, or the plotted data as CSV: opens the save dialog (4.6),
        then :meth:`export_to` with the chosen file."""
        if kind not in ("png", "svg", "csv"):
            raise ValueError(f"unknown export kind {kind!r}")
        view, c = self.view, self.controller
        if view is None or c.phase not in _ACTIVE or self._current is None:
            return
        from tinyh5.ui.plot import export as ex  # noqa: PLC0415  (R13: after PlotRuntime.ready)

        styles = c.styles
        first = styles[0].label if styles else ""
        name = ex.default_name(display_path(self._current[1]), first, kind)
        old = self._export_dialog
        if old is not None and shiboken6.isValid(old):
            old.close()
        # One stat of the remembered folder when the dialog opens (the dialog validates it).
        directory = self._settings.export_dir()
        self._export_dialog = ex.export_dialog(
            self, kind, directory, name, functools.partial(self.export_to, kind)
        )

    def export_to(self, kind: ExportKind, path: str) -> None:
        """Export to ``path`` (the dialog's choice): PNG and SVG are rendered now and written on
        ``tinyh5-export``, the CSV on the I/O thread. The folder becomes ``plot/export_dir``."""
        if kind not in ("png", "svg", "csv"):
            raise ValueError(f"unknown export kind {kind!r}")
        view, c = self.view, self.controller
        if view is None or c.phase not in _ACTIVE:
            return
        from tinyh5.ui.plot import export as ex  # noqa: PLC0415  (R13: after PlotRuntime.ready)

        path = str(path)
        with contextlib.suppress(ValueError, TypeError):
            self._settings.set_export_dir(os.path.dirname(path))
        self._set_late("export", None)
        self._set_late("svg", None)
        preview = self._scanned_percent() if c.approximate else None
        me = weakref.ref(self)
        sized = functools.partial(_call_alive, me, "_on_sized", path)
        if kind == "png":
            image = ex.render_png(view)
            done = functools.partial(_call_alive, me, "_on_written", kind, path, preview, None)
            ex.encode_png(image, path, done, sized=sized)
        elif kind == "svg":
            try:
                data, factor = ex.render_svg(view)
            except ex.SvgScatterTooLarge as exc:
                self._set_late(
                    "svg",
                    self._banner(
                        "svg",
                        svg_scatter_text(exc.points),
                        ((_EXPORT_PNG, _EXPORT_AS_PNG),),
                        closable=True,
                        on_action=self._on_export_action,
                    ),
                )
                return
            merged: _Merged | None = None
            snap = view.density_snapshot()
            if factor > 1 and snap is not None:
                py, px = (int(n) for n in snap.counts.shape)
                merged = _Merged(-(-px // factor), -(-py // factor), px, py)
            done = functools.partial(_call_alive, me, "_on_written", kind, path, preview, merged)
            ex.write_bytes(data, path, done, sized=sized)
        else:
            request = c.csv_request(path)
            if request is None:
                return
            self._csv = _Csv(path, preview)
            self._plots.export_csv(request, label=f"Exporting {os.path.basename(path)}")

    def set_grid_row(self, row: int | None) -> None:
        """The data grid's current row: a vertical marker on the plot while X is the row index
        (7 #5)."""
        self._grid_row = None if row is None else operator.index(row)
        self._apply_row_marker()

    def release(self) -> None:
        """Close the plot and give back what the panel holds: the controller's leases, the
        saved states, the column specs; an export the I/O thread is writing is cancelled
        (``MainWindow.release()``)."""
        self._leave(save=False)
        self.states.release()
        self._file_gens.clear()
        self._x_choice.clear()
        for timer in (
            self._geometry_timer,
            self._frame_timer,
            self._refresh_timer,
            self._sync_timer,
            self._build_timer,
        ):
            timer.stop()
        self._build_hold.close()
        if self._csv is not None:
            self._csv = None
            self._plots.cancel_export(self.controller.view_key)
        dialog = self._export_dialog
        self._export_dialog = None
        if dialog is not None and shiboken6.isValid(dialog):
            dialog.close()
        self._set_late("export", None)
        self._set_late("svg", None)
        if self.view is not None:
            self.view.set_scatter_cache_reserve(None)

    def readout_text(self) -> str:
        """The readout line's text."""
        return self.readout.text()

    def status_text(self) -> str:
        """The status line's text."""
        return self.status.text()

    def banner_texts(self) -> list[str]:
        """The messages of the banners shown: the open-time box, then the late strip, top to
        bottom."""
        out: list[str] = []
        for i in range(self._open_layout.count()):
            widget = self._open_layout.itemAt(i).widget()
            if isinstance(widget, Banner):
                out.append(widget.message())
        out.extend(self._late[k].message() for k in _LATE_ORDER if k in self._late)
        return out

    # -- additions the window uses -------------------------------------------------------
    def late_banner(self, kind: str) -> Banner | None:
        """The late strip's banner of ``kind`` (a controller notice kind, "export", "svg")."""
        return self._late.get(kind)

    def open_add_dataset(self, *, for_x: bool = False) -> AddDatasetDialog | None:
        """Add Dataset… (or the X combo's Other Dataset… with ``for_x``): the non-modal dialog
        of 4.6, shown with ``open()``; None when nothing is plotted."""
        c = self.controller
        opened, spec, current = c.opened, c.spec, self._current
        if opened is None or spec is None or current is None or c.phase not in _ACTIVE:
            return None
        old = self._add_dialog
        if old is not None and shiboken6.isValid(old):
            old.close()
        shown = display_path(current[1])  # a table target is named by its group (5b rule 64)
        group = posixpath.dirname(shown) or "/"
        dialog = AddDatasetDialog(
            self._plots,
            current[0],
            group,
            opened.n,
            shown,
            opened.scales,
            self,
            for_x=for_x,
            view=c.view_key,
            gen=c.generation,
        )
        dialog.chosen.connect(functools.partial(self._on_dataset_chosen, dialog, for_x))
        dialog.finished.connect(functools.partial(self._on_dialog_finished, dialog))
        self._add_dialog = dialog
        dialog.open()
        return dialog

    def use_as_x(self, file_id: int, path: str, x: ColumnRef | None) -> bool:
        """Use Column as X Axis (4.5.5): ``x`` becomes the X of the dataset's plots; the plot
        shown is re-plotted at once (True), otherwise the choice waits for the dataset's next
        show (False)."""
        key = (operator.index(file_id), normalize_path(path))
        self._x_choice[key] = x
        gen = self._file_gens.get(key[0], 0)
        saved = self.states.get(key[0], gen, key[1])
        if saved is not None:
            spec = dataclasses.replace(saved.spec, x=x)
            self.states.put(key[0], gen, key[1], dataclasses.replace(saved, spec=spec))
        c = self.controller
        if self._current != key or c.spec is None:
            return False
        if c.spec.x != x:
            c.set_spec(dataclasses.replace(c.spec, x=x, chart_auto=True))
        return True

    def show_selected_in_data(self) -> bool:
        """Show Row in Data for the selected point: ``showInDataRequested`` with its grid
        target; False when no point (with a row) is selected."""
        target = self._target(self.controller.selected)
        if target is None:
            return False
        self.showInDataRequested.emit(target)
        return True

    def column_specs(self) -> tuple[ColumnSpec, ...]:
        """The plotted dataset's columns as the series panel lists them."""
        return self._columns

    # =============================================================================== leaving
    def _leave(self, *, save: bool) -> None:
        """Close the dataset's plot and reset the page (saving its state with ``save``)."""
        if save:
            self._save_state()
        self._close_add_dialog()
        if self._info_token is not None or self._scale_token is not None:
            self._browse.bump(self._inspect_view)  # its answers are dropped
        self._current = None
        self._awaiting = False
        self._info_token = None
        self._scale_token = None
        self._scale_path = None
        self._info = None
        self._inspect_error = None
        self._table_empty = None
        self._index_scale = None
        self._chart_blocked = False
        self._worker_retry = False
        self._raised = 0
        self._hovered = None
        self._seen_opened = None
        self._picker_key = None
        self._dismissed.clear()
        self._frames.clear()
        self._sync_timer.stop()
        self._build_timer.stop()
        self._build_hold.close()
        self.controller.close()
        self._set_columns((), None)
        self._clear_open_banners()
        for kind in list(self._late):
            if kind not in _PANEL_KINDS:
                self._set_late(kind, None)
        self.popup.close()
        view = self.view
        if view is not None:
            view.set_selected(None)
            view.set_row_marker(None)
            view.set_series(())
            view.set_dataset("")
        self._page_key = None
        self.state.show_content()
        self._update_chip()
        self._update_labels()

    def _save_state(self) -> None:
        current = self._current
        snapshot = self.controller.snapshot()
        if current is None or snapshot is None:
            return
        file_id, path = current
        self.states.put(file_id, self._file_gens.get(file_id, 0), path, snapshot)

    def _close_add_dialog(self) -> None:
        pending, self._adding = self._adding, None
        dialog, self._add_dialog = self._add_dialog, None
        for d in (dialog, pending[0] if pending is not None else None):
            if d is not None and shiboken6.isValid(d) and d.isVisible():
                d.reject()

    # =============================================================================== the view
    def _dark(self) -> bool:
        return self._theme.current == "dark"

    def _build_view_soon(self) -> None:
        """Without a view yet, and with pyqtgraph ready: build it in the next pass of the event
        loop, so that the window answers between the show, the build and the first drawing. The
        I/O thread starts no job before the view is built."""
        if self.view is None and self._runtime.is_ready and not self._build_timer.isActive():
            self._build_timer.start(0)
            self._build_hold.enter_context(self._plots.hold())

    @guarded
    def _build_view(self) -> None:
        """The build timer's pass: the view and nothing else; what it draws follows in the next
        pass (:meth:`_sync_now`), after its page is shown and laid out."""
        with self._build_hold:  # ends the hold, whatever happens here
            if self._current is None or self.view is not None or not self._runtime.is_ready:
                return
            self.view = self._make_view()
            self._update_page()
        self._sync_timer.start(0)
        self.viewBuilt.emit()

    def _make_view(self) -> PlotView:
        """The ``PlotView`` in its place in the view host (rule 26: pyqtgraph is imported here,
        inside a function, only after ``PlotRuntime.ready``)."""
        from tinyh5.ui.plot.view import PlotView  # noqa: PLC0415  (R13: after ready)

        view = PlotView(self._plot_theme, self.paint_trace, self._view_host)
        self._view_layout.addWidget(view)
        view.rangeChanged.connect(self._on_user_range)
        view.pointHovered.connect(self._on_hover)
        view.pointSelected.connect(self._on_point_selected)
        view.pointPicked.connect(self._on_point_picked)
        view.resetRequested.connect(self._on_reset)
        view.showInDataRequested.connect(self._on_show_in_data)
        view.contextMenuRequested.connect(self.contextMenuRequested)
        view.stepRequested.connect(self._on_step)
        view.endRequested.connect(self._on_end)
        view.visibilityToggled.connect(self._on_visibility)
        view.getPlotItem().getViewBox().sigResized.connect(self._on_view_resized)
        view.installEventFilter(self)
        view.set_scatter_cache_reserve(self.controller.reserve_scatter_cache)
        view.set_grid_lines(self._settings.plot_grid_lines())
        view.set_legend(self._settings.plot_legend())
        view.set_dataset(self._dataset_name())
        return view

    def _dataset_name(self) -> str:
        """The shown dataset's name (a table target's is its group's, 5b rule 64)."""
        current = self._current
        if current is None:
            return ""
        return display_text(posixpath.basename(display_path(current[1]).rstrip("/")) or "/")

    def _is_table(self) -> bool:
        current = self._current
        return current is not None and split_target(current[1]) is not None

    def _full_sync(self) -> None:
        """Push everything the controller holds into the view: axes, series, log flags,
        ranges, the arrays; then hand the view's size and pixel grid back."""
        view, c = self.view, self.controller
        if view is None or c.phase not in _ACTIVE:
            return
        view.set_axes(*c.axes())
        styles = c.styles
        if styles != view.series_styles():
            view.set_series(styles)
        self._sync_log()
        x, y, right = c.ranges
        view.set_ranges(x, y, right)
        self._sync_geometry()
        self._push_points(tuple(range(len(c.styles))))
        view.set_selected(c.selected)
        self._apply_row_marker()

    def _sync_log(self) -> None:
        view, c = self.view, self.controller
        if view is None:
            return
        flags = (
            (False, self._settings.hist_log_y())
            if c.chart == "histogram"
            else (
                c.log_x,
                c.log_y,
            )
        )
        if flags != self._log_pushed:
            self._log_pushed = flags
            view.set_log(x=flags[0], y=flags[1])

    @guarded
    def _sync_geometry(self) -> None:
        view, c = self.view, self.controller
        if view is None or c.phase not in _ACTIVE:
            return
        c.set_plot_size(*view.plot_size_px())
        c.set_grid(view.pixel_grid())

    def _push_points(self, series: Sequence[int]) -> None:
        """The arrays of ``series`` (or the histogram or density grid) into the view."""
        view, c = self.view, self.controller
        if view is None or c.phase not in _ACTIVE:
            return
        chart = c.chart
        if chart == "histogram":
            hist = c.histogram()
            if hist is not None:
                view.set_histogram(
                    hist[0], hist[1], log_y=self._settings.hist_log_y(), slot=self._current_slot()
                )
            return
        if chart == "density":
            snap = c.density()
            if snap is not None:
                view.set_density(snap)
            return
        styles = c.styles
        if styles != view.series_styles():
            view.set_series(styles)
        for i in series:
            if not 0 <= i < len(styles):
                continue
            if chart == "scatter":
                pts = c.scatter(i)
                if pts is None or styles[i].kind != "scatter":
                    continue
                res = c.points_result(i)
                if res is not None and res.rows.shape[0] == pts[0].shape[0]:
                    view.set_scatter(i, pts[0], pts[1], rows=res.rows, values=(res.xv, res.yv))
                else:
                    view.set_scatter(i, pts[0], pts[1])
                continue
            drawn = c.drawn(i)
            if drawn is not None and styles[i].kind == "line":
                view.set_line_points(i, drawn, columns=c.columns())
                view.set_joins(i, *c.joins(i))

    def _current_slot(self) -> int | None:
        c = self.controller
        spec, styles = c.spec, c.styles
        if spec is None or not 0 <= spec.current < len(styles):
            return None
        return styles[spec.current].slot

    def _apply_row_marker(self) -> None:
        view, c = self.view, self.controller
        if view is None:
            return
        row, spec = self._grid_row, c.spec
        x: float | None = None
        if (
            row is not None
            and spec is not None
            and spec.x is None
            and c.chart in ("line", "scatter")
            and c.phase in _ACTIVE
        ):
            if not c.log_x:
                x = float(row)
            elif row > 0:
                x = math.log10(row)
        view.set_row_marker(x)

    def _target(self, point: object) -> tuple[int, str, tuple[int, ...], int | None] | None:
        """The grid target of a picked point: ``(file_id, path, index, logical)`` of the
        plotted dataset."""
        c = self.controller
        current = self._current
        if not isinstance(point, PlotPoint) or current is None or c.spec is None:
            return None
        index, logical = c.grid_index(point)
        if logical is None and self._is_table():
            logical = self._table_logical(point)
        return (current[0], c.path or current[1], index, logical)

    def _table_logical(self, point: PlotPoint) -> int | None:
        """The grid column of a table target holding the picked series (its ref is a source
        dataset's, 5b): the table column whose ``column_ref`` it is; None for another one."""
        spec, current = self.controller.spec, self._current
        if spec is None or current is None or not 0 <= point.series < len(spec.ys):
            return None
        ref = spec.ys[point.series]
        for column in self._columns:
            if _table_ref(current[1], column) == ref:
                return column.index
        return None

    # =============================================================================== pages
    def _update_page(self) -> None:
        """Show the plot, the loading skeleton or the state of 4.6 the plot is in."""
        c = self.controller
        phase = c.phase
        if self._current is None:
            key: tuple[object, ...] = ("content",)
        elif self._runtime_error is not None:
            key = ("cannot", self._runtime_error)
        elif self._inspect_error is not None:
            key = ("error", self._inspect_error)
        elif self._table_empty is not None and phase == "idle":
            key = ("empty", self._table_empty)
        elif phase == "error" and c.error is not None:
            key = ("error", c.error)
        elif phase == "empty":
            key = ("empty", c.empty_reason or "")
        elif phase in _ACTIVE and self._chart_blocked:
            key = ("worker",)
        elif phase in _ACTIVE and self.view is not None:
            key = ("content",)
        else:
            key = ("loading",)
        if key == self._page_key:
            self._update_chip()
            return
        self._page_key = key
        kind = key[0]
        if kind == "content":
            self.state.show_content()
        elif kind == "loading":
            self.state.show_loading()
        elif kind == "cannot":
            self.state.show_error(self._cannot_presentation(str(key[1])))
        elif kind == "error":
            self.state.show_error(self._presentation(cast("ErrorInfo", key[1])))
        elif kind == "empty":
            self._empty_mode = "show_data"
            self.empty_state.set_icon("info")
            self.empty_state.set_text(NOTHING_TITLE, str(key[1]))
            self._empty_action.setText(SHOW_DATA_TEXT)
            self.state.show_empty()
        else:
            self._empty_mode = "restart"
            self.empty_state.set_icon("warning")
            self.empty_state.set_text(WORKER_STATE_TITLE, WORKER_STATE_MESSAGE)
            self._empty_action.setText(RESTART_WORKER_TEXT)
            self.state.show_empty()
        self._update_chip()

    def _cannot_presentation(self, detail: str) -> Presentation:
        copy = f"{CANNOT_TITLE}\n{CANNOT_MESSAGE}\n\n{detail}".rstrip()
        return Presentation(
            title=CANNOT_TITLE,
            message=CANNOT_MESSAGE,
            hint=None,
            severity="error",
            icon="error",
            actions=(),
            details=detail,
            copy_text=copy,
        )

    def _presentation(self, error: ErrorInfo) -> Presentation:
        """``error`` in the plot context, with the temporary-raise bands of this computer's
        memory (M3 13 L-1, 4.5.4)."""
        ceiling = errors.memory_ceiling_bytes()
        total = self._budget.total
        return ErrorPresenter.present(
            _with_allowance(error, self._raised),
            context="plot",
            raise_room=errors.raise_room(total, ceiling),
            raise_warn_room=errors.raise_warn_room(total, ceiling),
        )

    def _update_chip(self) -> None:
        shown = (
            self._current is not None
            and self._page_key == ("content",)
            and self.controller.phase in _ACTIVE
            and self.controller.approximate
        )
        if shown:
            self._place_chip()
        self.chip.setVisible(shown)

    def _place_chip(self) -> None:
        chip, area = self.chip, self.plot_area
        chip.adjustSize()
        chip.move(max(0, area.width() - chip.width() - _CHIP_MARGIN), _CHIP_MARGIN)
        chip.raise_()

    def _update_labels(self) -> None:
        """The readout and status lines and the view's accessible description."""
        c = self.controller
        if self._current is None:
            readout = status = ""
        elif c.phase in _ACTIVE:
            hovered = self._hovered
            if hovered is not None:
                readout = c.readout(hovered)
            elif c.selected is not None:
                readout = c.readout(c.selected, selected=True)
            else:
                readout = c.readout(None)
            status = c.status_text()
        else:
            readout = ""
            status = c.status_text() if c.phase == "empty" else ""
            if self._table_empty is not None and c.phase == "idle":
                status = self._table_empty
        if readout != self.readout.text():
            self.readout.setText(readout)
        if status != self.status.text():
            self.status.setText(status)
            self.status.setAccessibleDescription(status)
        self._update_description()

    def _update_description(self) -> None:
        """ "{Chart} of {series} against {x}; {n:,} rows; {status}", and the selection's
        readout (4.6) [PL31]."""
        view, c = self.view, self.controller
        if view is None:
            return
        opened, spec = c.opened, c.spec
        if self._current is None or opened is None or spec is None or c.phase not in _ACTIVE:
            view.set_description(self.status.text())
            return
        styles = c.styles
        if c.chart in ("histogram", "density") and 0 <= spec.current < len(styles):
            names = [styles[spec.current].label]
        else:
            names = [s.label for s in styles if s.visible]
        against = "Row"
        if spec.x is not None:
            against = opened.x.axis.title if opened.x is not None else spec.x.label()
        text = (
            f"{_CHART_NAMES.get(c.chart, 'Plot')} of {', '.join(names) or 'no series'} "
            f"against {against}; {opened.n:,} rows; {c.status_text()}"
        )
        selected = c.selected
        if selected is not None:
            text = f"{text}; {c.readout(selected, selected=True)}"
        view.set_description(text)

    def _scanned_percent(self) -> int:
        match = _PERCENT_RE.search(self.controller.status_text())
        return int(match.group(1)) if match else 0

    # =============================================================================== picker
    def _set_columns(self, columns: tuple[ColumnSpec, ...], info: NodeInfo | None) -> None:
        """Keep the dataset's column specs (charged to ``decoded_strings`` while shown, as
        ``GridOpened`` is)."""
        if self._columns_lease is not None:
            self._columns_lease.release()
            self._columns_lease = None
        self._columns = columns
        self._info = info
        if columns:
            try:
                self._columns_lease = self._budget.reserve(
                    DECODED_STRINGS, measure_graph_bytes(columns), force=True
                )
            except BudgetExceededError:  # force never refuses; kept for type checkers
                self._columns_lease = None

    def _picker_columns(self, opened: PlotOpened) -> tuple[ColumnSpec, ...]:
        """The dataset's columns for the series panel: the described ones, with the opened
        plot's own specs (conventions applied) in place of the plotted ones."""
        current = self._current
        path = current[1] if current is not None else ""
        own = {
            info.column.member_path: info.column
            for info in opened.ys
            if normalize_path(info.ref.path) == path
        }
        if self._columns:
            return tuple(own.get(spec.member_path, spec) for spec in self._columns)
        return tuple(own.values())

    def _matrix_columns(self) -> int | None:
        info, columns = self._info, self._columns
        if info is None or info.shape is None or len(info.shape) != 2:
            return None
        if any(spec.member_path for spec in columns):
            return None
        return int(info.shape[1])

    def _fill_picker(self) -> None:
        """The series panel's X choices and Y list for the opened plot."""
        opened = self.controller.opened
        if opened is None or not opened.ys:
            return
        current = self._current
        scales: tuple[ScaleSpec, ...] = tuple(opened.scales)
        path: str | None = None
        if current is not None and split_target(current[1]) is not None:
            path = current[1]  # refs are built from the table's specs (rule 65)
            scales = (self._index_scale,) if self._index_scale is not None else ()
        self.series_panel.set_columns(
            opened,
            self._picker_columns(opened),
            scales,
            matrix_columns=self._matrix_columns(),
            path=path,
        )
        self._picker_key = None

    def _sync_picker(self) -> None:
        """Show the plotted spec, the drawn chart, the disabled radios' tooltips, the toggles
        and the bins in the series panel (only what changed is rebuilt)."""
        c = self.controller
        spec = c.spec
        sp = self.series_panel
        if spec is None or c.phase not in _ACTIVE:
            return
        shown = dataclasses.replace(spec, chart=c.chart) if c.chart != spec.chart else spec
        key = (shown, c.styles)
        if key != self._picker_key:
            self._picker_key = key
            sp.set_spec(shown, c.styles)
        opened = c.opened
        complex_part = opened is not None and any(
            info.reason is None and info.column.kind == "complex" for info in opened.ys
        )
        options = c.chart_options()
        sp.set_chart_options(
            line=options.get("line"),
            scatter=options.get("scatter"),
            log_x=options.get("log_x"),
            complex_part=complex_part,
        )
        sp.set_bins(c.bins)
        self._sync_toggles()

    def _sync_toggles(self) -> None:
        c = self.controller
        log_y = self._settings.hist_log_y() if c.chart == "histogram" else c.log_y
        self.series_panel.set_toggles(
            log_x=c.log_x,
            log_y=log_y,
            grid=self._settings.plot_grid_lines(),
            legend=self._settings.plot_legend(),
        )

    # =============================================================================== banners
    def _banner(
        self,
        kind: str,
        message: str,
        actions: Sequence[tuple[str, str]],
        *,
        closable: bool,
        on_action: Callable[[str], None] | None = None,
        severity: Severity | None = None,
    ) -> Banner:
        banner = Banner(
            severity or _SEVERITY.get(kind, "info"),
            message,
            actions,
            closable=closable,
            icons=self._icons,
        )
        if on_action is not None:
            banner.actionTriggered.connect(on_action)
        return banner

    def _set_late(self, kind: str, banner: Banner | None) -> None:
        """Put ``banner`` in the late strip as its ``kind`` (None removes that kind)."""
        old = self._late.pop(kind, None)
        if old is not None:
            self._late_layout.removeWidget(old)
            old.hide()
            old.deleteLater()
        if banner is not None:
            self._late[kind] = banner
            order = [k for k in _LATE_ORDER if k in self._late]
            self._late_layout.insertWidget(order.index(kind), banner)
            banner.closed.connect(functools.partial(self._on_late_closed, kind, banner))
        self.late_strip.setVisible(bool(self._late))

    @guarded
    def _on_late_closed(self, kind: str, banner: Banner) -> None:
        if self._late.get(kind) is banner:
            self._dismissed.add(banner.message())
            self._set_late(kind, None)

    def _add_open_banner(self, text: str) -> None:
        """An open-time banner: a virtual dataset with missing sources (with Show Sources), or
        a conversion note."""
        for i in range(self._open_layout.count()):
            widget = self._open_layout.itemAt(i).widget()
            if isinstance(widget, Banner) and widget.message() == text:
                return
        vds = "virtual dataset" in text
        banner = self._banner(
            NOTICE_VDS,
            display_text(text),
            ((ACTION_SHOW_SOURCES, "Show Sources"),) if vds else (),
            closable=True,
            on_action=functools.partial(self._on_notice_action, NOTICE_VDS),
            severity="warning" if vds else "info",
        )
        self._open_layout.addWidget(banner)
        self.open_box.setVisible(True)

    def _clear_open_banners(self) -> None:
        while self._open_layout.count():
            widget = self._open_layout.takeAt(0).widget()
            if widget is not None:
                widget.hide()
                widget.deleteLater()
        self.open_box.hide()

    def _error_text(self, error: ErrorInfo) -> str:
        return ErrorPresenter.present(error, context="plot").copy_text

    def _show_details(self, title: str, text: str, anchor: QWidget | None) -> None:
        self.popup.set_text(title, text)
        self.popup.show_near(anchor if anchor is not None else self)

    @staticmethod
    def _copy(text: str) -> None:
        clipboard = QGuiApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(text)

    # ===================================================================== slots: controller
    @guarded
    def _on_phase(self, phase: object) -> None:
        if phase == "opening":
            self._chart_blocked = False
            self._hovered = None
            self._clear_open_banners()
            for kind in list(self._late):
                if kind not in _PANEL_KINDS:
                    self._set_late(kind, None)
        self._update_page()
        self._update_labels()
        self._sync_timer.start(0)

    @guarded
    def _sync_now(self) -> None:
        """After a phase or chart change: the series panel's columns for a new plot, a
        pending Add Dataset, then everything the view draws."""
        c = self.controller
        opened = c.opened
        if opened is not None and opened is not self._seen_opened:
            self._seen_opened = opened
            self._fill_picker()
        self._check_adding(c.phase)
        if c.phase in _ACTIVE:
            self._build_view_soon()  # without a view: another sync follows the build
            self._full_sync()
            self._sync_picker()
        self._update_page()
        self._update_labels()

    def sync_pending(self) -> bool:
        """A phase or chart change is not shown yet (it is, one event-loop pass later), or the
        view is about to be built."""
        return self._sync_timer.isActive() or self._build_timer.isActive()

    @guarded
    def _on_points(self, series: object) -> None:
        indices = tuple(int(i) for i in cast("Sequence[int]", series))
        self._push_points(indices)
        self._sync_log()
        self._picker_key_check()
        self._update_labels()

    def _picker_key_check(self) -> None:
        c = self.controller
        key = self._picker_key
        if c.spec is not None and key is not None and key[1] != c.styles:
            self._sync_picker()

    @guarded
    def _on_ranges(self, ranges: object) -> None:
        view = self.view
        if view is None:
            return
        x, y, right = cast("tuple[Any, Any, Any]", ranges)
        self._sync_log()
        view.set_ranges(x, y, right)
        self._apply_row_marker()
        self._update_labels()

    @guarded
    def _on_status(self, _text: str) -> None:
        self._update_labels()
        self._update_chip()

    @guarded
    def _on_chart(self, chart: object) -> None:
        if chart in ("line", "scatter"):
            self._chart_blocked = False
        self._hovered = None
        self._update_page()
        self._sync_timer.start(0)

    @guarded
    def _on_selection(self, point: object) -> None:
        view = self.view
        if view is not None:
            view.set_selected(cast("PlotPoint | PlotBin | None", point))
        self._update_labels()

    @guarded
    def _on_fatal(self, _error: object) -> None:
        self._update_page()
        self._update_labels()

    @guarded
    def _on_notice(self, notice: object) -> None:
        kind, text, actions = cast("tuple[str, str, tuple[tuple[str, str], ...]]", notice)
        if kind == NOTICE_VDS:
            self._add_open_banner(text)
            return
        if kind == NOTICE_WORKER_UNAVAILABLE and text == WORKER_STATE_MESSAGE:
            self._chart_blocked = True  # 4.6: the histogram's or density's state
            self._update_page()
            return
        if kind == NOTICE_TOO_MANY_SERIES:
            self.noticeRequested.emit(text)
            return
        if text in self._dismissed:
            return
        self._set_late(
            kind,
            self._banner(
                kind,
                text,
                actions,
                closable=kind not in _NOT_CLOSABLE,
                on_action=functools.partial(self._on_notice_action, kind),
            ),
        )

    @guarded
    def _on_notice_action(self, kind: str, action_id: str) -> None:
        c = self.controller
        if action_id == ACTION_RETRY:
            self._set_late(kind, None)
            self._chart_blocked = False
            c.retry()
        elif action_id in (ACTION_DETAILS, ACTION_COPY):
            error = c.notice_error(kind)
            banner = self._late.get(kind)
            text = (
                self._error_text(error)
                if error is not None
                else (banner.message() if banner is not None else "")
            )
            if action_id == ACTION_COPY:
                self._copy(text)
            else:
                self._show_details("Details", text, banner)
        elif action_id == ACTION_BUILD_AGAIN:
            self._set_late(kind, None)
            c.rebuild()
        elif action_id == ACTION_RESTART_WORKER:
            self._restart_worker()
        elif action_id.startswith(f"{ACTION_RIGHT_AXIS}:"):
            self._set_late(kind, None)
            with contextlib.suppress(ValueError):
                c.set_right(int(action_id.split(":", 1)[1]), True)
        elif action_id == ACTION_DISMISS:
            banner = self._late.get(kind)
            if banner is not None:
                self._dismissed.add(banner.message())
            self._set_late(kind, None)
        elif action_id == ACTION_STOP_RAISE:
            self._set_late(kind, None)
            self._raised = 0
            c.stop_raise()
        elif action_id == ACTION_SHOW_SOURCES:
            self.showSummaryRequested.emit()

    def _restart_worker(self) -> None:
        """Restart Background Worker: the window restarts it; the plot asks again once the
        worker is ready (``workerStateChanged``)."""
        self._worker_retry = True
        self.restartWorkerRequested.emit()

    # ===================================================================== slots: view
    @guarded
    def _on_user_range(self, ranges: object) -> None:
        x, y = cast("tuple[tuple[float, float], tuple[float, float]]", ranges)
        self.controller.on_range(x, y)

    @guarded
    def _on_hover(self, point: object) -> None:
        self._hovered = cast("PlotPoint | PlotBin | None", point)
        self._update_labels()

    @guarded
    def _on_point_selected(self, point: object) -> None:
        self.controller.select(cast("PlotPoint | PlotBin | None", point))

    @guarded
    def _on_point_picked(self, point: object) -> None:
        target = self._target(point)
        if target is not None:
            self.pointPicked.emit(target)

    @guarded
    def _on_reset(self) -> None:
        self.controller.reset_ranges()

    @guarded
    def _on_show_in_data(self) -> None:
        self.show_selected_in_data()

    @guarded
    def _on_step(self, delta: object) -> None:
        self.controller.step_point(int(cast("int", delta)))

    @guarded
    def _on_end(self) -> None:
        self.controller.go_to_end("end")

    @guarded
    def _on_visibility(self, change: object) -> None:
        series, on = cast("tuple[int, bool]", change)
        self.controller.set_visible(int(series), bool(on))
        self._sync_picker()

    @guarded
    def _on_view_resized(self, *_args: object) -> None:
        # the layout settles first (axes size to their tick texts): one pass later
        self._geometry_timer.start(0)

    def _note_frame(self, ms: float) -> None:
        """A ``"plot"`` frame of the paint trace (called inside the view's paint event): handed
        to the controller after the frame, never during it."""
        if len(self._frames) < 8:
            self._frames.append(ms)
        if not self._frame_timer.isActive():
            self._frame_timer.start(0)

    @guarded
    def _flush_frames(self) -> None:
        frames, self._frames = self._frames, []
        c = self.controller
        if c.phase not in _ACTIVE:
            return
        for ms in frames:
            c.note_frame(ms)

    # ===================================================================== slots: series panel
    @guarded
    def _on_spec_edited(self, spec: object) -> None:
        c = self.controller
        current = c.spec
        if not isinstance(spec, PlotSpec) or current is None:
            return
        if spec.chart_auto and spec.chart == c.chart and current.chart != c.chart:
            # the series panel shows the chart drawn (an automatic switch, 5.2); an edit of
            # anything else keeps the rules of 5.2 free to choose again
            spec = dataclasses.replace(spec, chart=current.chart)
        c.set_spec(spec)

    @guarded
    def _on_style_edited(self, change: object) -> None:
        series, style = cast("tuple[int, Any]", change)
        c = self.controller
        styles = c.styles
        if not 0 <= series < len(styles):
            return
        old = styles[series]
        if style.slot != old.slot:
            c.set_slot(series, style.slot)
        if style.right != old.right:
            c.set_right(series, style.right)
        if style.visible != old.visible:
            c.set_visible(series, style.visible)
        self._sync_picker()

    @guarded
    def _on_current_series(self, series: object) -> None:
        self.controller.set_current_series(int(cast("int", series)))
        self._sync_picker()
        self._update_labels()

    @guarded
    def _on_series_removed(self, series: object) -> None:
        self.controller.remove_series(int(cast("int", series)))

    @guarded
    def _on_bins(self, bins: object) -> None:
        self.controller.set_bins(int(cast("int", bins)))
        self._sync_picker()

    @guarded
    def _on_toggles(self, toggles: object) -> None:
        values = cast("dict[str, bool]", toggles)
        c = self.controller
        grid = bool(values.get("grid", self._settings.plot_grid_lines()))
        legend = bool(values.get("legend", self._settings.plot_legend()))
        if grid != self._settings.plot_grid_lines():
            self._settings.set_plot_grid_lines(grid)
        if legend != self._settings.plot_legend():
            self._settings.set_plot_legend(legend)
        view = self.view
        if view is not None:
            view.set_grid_lines(grid)
            view.set_legend(legend)
        log_x = bool(values.get("log_x", c.log_x))
        log_y = bool(values.get("log_y", c.log_y))
        if c.chart == "histogram":
            c.set_log(y=log_y)
        else:
            c.set_log(x=log_x, y=log_y)
        self._sync_log()
        self._sync_toggles()
        self._apply_row_marker()

    @guarded
    def _on_add_requested(self) -> None:
        self.open_add_dataset(for_x=False)

    @guarded
    def _on_x_requested(self) -> None:
        self.open_add_dataset(for_x=True)

    @guarded
    def _on_dataset_chosen(self, dialog: AddDatasetDialog, for_x: bool, path: str) -> None:
        c = self.controller
        spec = c.spec
        if spec is None or not shiboken6.isValid(dialog):
            return
        try:
            ref = ColumnRef(normalize_path(path))
        except ValueError:  # a path holding a NUL names nothing HDF5 can hold (5b rule 65)
            dialog.show_mismatch(f"Nothing exists at '{display_text(path)}' in this file.")
            return
        if for_x:
            new = dataclasses.replace(spec, x=ref, chart_auto=True)
        else:
            if ref in spec.ys:
                dialog.finish()
                return
            if len(spec.ys) >= MAX_SERIES:
                dialog.show_mismatch(
                    f"Plot at most {MAX_SERIES} series at once "
                    f"({len(spec.ys) + 1:,} columns are selected)."
                )
                return
            new = dataclasses.replace(spec, ys=(*spec.ys, ref))
        self._adding = (dialog, spec)
        c.set_spec(new)

    def _check_adding(self, phase: object) -> None:
        """A dataset added through the dialog: close it once the plot opens with it; on an
        error (another length, not a dataset, nothing to plot) plot what was plotted before and
        show the reason under the dialog's Path field (4.2.4)."""
        pending = self._adding
        if pending is None or phase in ("opening", "idle"):
            return
        dialog, previous = pending
        c = self.controller
        if phase in _ACTIVE:
            self._adding = None
            if shiboken6.isValid(dialog):
                dialog.finish()
            return
        if phase not in ("error", "empty"):
            return
        self._adding = None
        error = c.error
        reason = error.user_message if error is not None else (c.empty_reason or "")
        c.set_spec(previous)
        if shiboken6.isValid(dialog):
            dialog.show_mismatch(reason)

    @guarded
    def _on_dialog_finished(self, dialog: AddDatasetDialog, _result: int = 0) -> None:
        if self._add_dialog is dialog:
            self._add_dialog = None
        if self._adding is not None and self._adding[0] is dialog:
            self._adding = None
        if shiboken6.isValid(dialog):
            dialog.deleteLater()

    # ===================================================================== slots: states
    @guarded
    def _on_empty_action(self, _checked: bool = False) -> None:
        if self._empty_mode == "restart":
            self._restart_worker()
        else:
            self.showDataRequested.emit()

    @guarded
    def _on_error_action(self, action_id: str) -> None:
        c = self.controller
        current = self._current
        if action_id == errors.RETRY:
            if self._inspect_error is not None and current is not None:
                self._inspect_error = None
                self._retry_show(current)
            else:
                c.retry()
        elif action_id == errors.RAISE_BUDGET:
            error = c.error
            amount = budget_raise(_with_allowance(error, self._raised)) if error else None
            if amount is None:
                c.retry()
            else:
                self._raised = amount
                c.raise_budget(amount)
        elif action_id == errors.REFRESH and current is not None:
            self._browse.refresh_file(current[0])
        elif action_id == errors.CLOSE and current is not None:
            self._browse.close_file(current[0])
        elif action_id == errors.RESTART_WORKER:
            self._restart_worker()
        elif action_id == errors.GOTO_PARENT and current is not None:
            parent = posixpath.dirname(current[1].rstrip("/")) or "/"
            self.referenceActivated.emit((current[0], parent, None))

    def _retry_show(self, current: tuple[int, str]) -> None:
        spec = self.controller.spec
        self._leave(save=False)
        self.show_dataset(current[0], current[1], spec=spec)

    # ===================================================================== slots: describe
    def _inspect(self, file_id: int, path: str) -> None:
        """Ask for the dataset's description (the Slicer's NodeInfo, shared with the grid and
        the Inspector, rule 22)."""
        browse = self._browse
        browse.bump(self._inspect_view)
        self._scale_token = None
        self._info_token = browse.inspect(self._inspect_view, file_id, path)

    @guarded
    def _on_inspected(self, result: object) -> None:
        token = getattr(result, "token", None)
        current = self._current
        if token is None or current is None:
            return
        info = getattr(result, "info", None)
        if not isinstance(info, NodeInfo):
            return
        if token == self._info_token:
            self._info_token = None
            table = split_target(current[1]) is not None
            if table:
                columns = table_columns(info) if info.is_dataset else ()
            else:
                columns = _specs_of(info) if info.is_dataset else ()
            self._set_columns(columns, info if info.is_dataset else None)
            if table:
                self._on_table_described(current, info, columns)
            elif self._awaiting:
                scale = row_scale_path(current[1], info, columns) if info.is_dataset else None
                if current in self._x_choice:
                    self._open_default(self._default(info, columns, self._chosen_x()))
                elif scale is not None:
                    self._scale_path = scale
                    self._scale_token = self._browse.inspect(self._inspect_view, current[0], scale)
                elif info.is_dataset:
                    self._open_default(self._default(info, columns, None))
                else:
                    self._open_default(None)
            elif self.controller.opened is not None:
                self._fill_picker()
                self._sync_picker()
        elif token == self._scale_token:
            self._scale_token = None
            base = self._info
            scale_path = self._scale_path
            self._scale_path = None
            if base is None or scale_path is None or base.shape is None:
                return
            if split_target(current[1]) is not None:
                self._index_scale = table_index_scale(base, info)
                if not self._awaiting:  # a given plot: its X combo gains the index
                    if self.controller.opened is not None:
                        self._fill_picker()
                        self._sync_picker()
                    return
                chosen = current in self._x_choice
                x = self._chosen_x() if chosen else table_x(base, info)
                self._open_default(self._default(base, self._columns, x))
                return
            if not self._awaiting:
                return
            length = base.shape[_row_dim(base, self._columns)]
            x = scale_x(scale_path, info, length)
            self._open_default(self._default(base, self._columns, x))

    def _on_table_described(
        self, current: tuple[int, str], info: NodeInfo, columns: tuple[ColumnSpec, ...]
    ) -> None:
        """A table target's description arrived (5b 4.5 #4): the dataset holding its index is
        described next (the default X, and the X combo's index entry), else the default plot
        opens against the row index; a plot already open refills its series panel."""
        scale = row_scale_path(current[1], info, columns) if info.is_dataset else None
        if scale is not None:
            self._scale_path = scale
            self._scale_token = self._browse.inspect(self._inspect_view, current[0], scale)
        elif self._awaiting:
            x = self._chosen_x() if current in self._x_choice else None
            self._open_default(self._default(info, columns, x) if info.is_dataset else None)
        if not self._awaiting and self.controller.opened is not None:
            self._fill_picker()
            self._sync_picker()

    def _default(
        self, info: NodeInfo, columns: Sequence[ColumnSpec], x: ColumnRef | None
    ) -> PlotSpec | None:
        """The default plot of the dataset shown (5.2), of a table target 5b 4.5 #4's; a
        table with nothing to plot gets None and its reason (no ref names a target)."""
        current = self._current
        if current is None:
            return None
        if split_target(current[1]) is None:
            return default_spec(current[1], info, columns, x=x)
        spec = table_default_spec(current[1], info, columns, x=x)
        if spec is None:
            self._table_empty = table_nothing_text(info, columns)
        return spec

    def _chosen_x(self) -> ColumnRef | None:
        current = self._current
        return self._x_choice.get(current) if current is not None else None

    @guarded
    def _on_request_failed(self, failed: object) -> None:
        token = getattr(failed, "token", None)
        if token is None or self._current is None:
            return
        if token == self._info_token:
            self._info_token = None
            if self._awaiting:
                error = getattr(failed, "error", None)
                if isinstance(error, ErrorInfo):
                    self._awaiting = False
                    self._inspect_error = error
                    self._update_page()
                else:
                    self._open_default(None)
        elif token == self._scale_token:
            self._scale_token = None
            base = self._info
            self._scale_path = None
            if self._awaiting and base is not None:
                chosen = self._chosen_x() if self._current in self._x_choice else None
                self._open_default(self._default(base, self._columns, chosen))

    def _open_default(self, spec: PlotSpec | None) -> None:
        current = self._current
        if current is None:
            return
        self._awaiting = False
        if spec is None and split_target(current[1]) is not None:
            # a table target with nothing to plot: no ref may name it (rule 65)
            if self._table_empty is None:
                self._table_empty = NOTHING_TITLE
            self.controller.close()
            self._update_page()
            self._update_labels()
            return
        if spec is None:  # not a dataset: the open job names the error
            spec = _fallback_spec(current[1])
        self._table_empty = None
        self.controller.open(current[0], current[1], spec)
        self._update_page()

    # ===================================================================== slots: files, worker
    @staticmethod
    def _file_of(event: object) -> int | None:
        file_id = getattr(event, "file_id", None)
        return int(file_id) if isinstance(file_id, int) else None

    @guarded
    def _on_file_closed(self, event: object) -> None:
        file_id = self._file_of(event)
        if file_id is None:
            return
        self.states.drop_file(file_id)
        self._file_gens.pop(file_id, None)
        for key in [k for k in self._x_choice if k[0] == file_id]:
            del self._x_choice[key]
        if self._current is not None and self._current[0] == file_id:
            self._leave(save=False)

    @guarded
    def _on_file_refreshed(self, event: object) -> None:
        file_id = self._file_of(event)
        if file_id is not None:
            self._reload_file(file_id)

    @guarded
    def _on_file_state(self, event: object) -> None:
        file_id = self._file_of(event)
        if file_id is not None and getattr(event, "state", None) in ("changed", "gone"):
            self._reload_file(file_id)

    def _reload_file(self, file_id: int) -> None:
        """The file was refreshed or changed on disk: its saved states are stale, and the plot
        of it opens again under the file's next generation (a gone file then shows the M2/M3
        error). The re-open waits one pass, after the plot service dropped the file's work."""
        self.states.drop_file(file_id)
        current = self._current
        if current is None or current[0] != file_id:
            return
        self._file_gens[file_id] = self._file_gens.get(file_id, 0) + 1
        self._refresh_timer.start(0)

    @guarded
    def _refresh_now(self) -> None:
        current = self._current
        if current is None:
            return
        self._hovered = None
        self.popup.close()
        if self._awaiting or self.controller.spec is None or self._inspect_error is not None:
            self._retry_show(current)
            return
        self._inspect(*current)
        self.controller.refresh()

    @guarded
    def _on_worker_state(self, state: object) -> None:
        if state != "ready" or not self._worker_retry:
            return
        self._worker_retry = False
        c = self.controller
        if self._current is not None and c.spec is not None and c.phase != "idle":
            self._chart_blocked = False
            c.retry()

    # ===================================================================== slots: exports
    def _on_sized(self, path: str, nbytes: int) -> None:
        self._sizes[path] = int(nbytes)

    def _on_written(
        self,
        kind: ExportKind,
        path: str,
        preview: int | None,
        merged: _Merged | None,
        error: str | None,
    ) -> None:
        size = self._sizes.pop(path, None)
        if error is not None:
            self._export_failed(kind, path, error, error)
            return
        self._export_finished(path, size, preview, merged)

    def _export_finished(
        self, path: str, size: int | None, preview: int | None, merged: _Merged | None
    ) -> None:
        file = os.path.basename(path)
        if merged is not None:
            text = exported_density_text(file, size, merged.nx, merged.ny, merged.px, merged.py)
        elif preview is not None:
            text = exported_preview_text(file, preview)
        else:
            text = exported_text(file, size)
        self._set_late("export", None)
        self.exportFinished.emit(path)
        self.noticeRequested.emit(text)

    def _export_failed(self, kind: ExportKind, path: str, strerror: str, details: str) -> None:
        file = os.path.basename(path)
        message = export_failed_text(file, strerror)
        self._export_error = (message, details, kind, path)
        self._set_late(
            "export",
            self._banner(
                "export",
                message,
                (
                    (_EXPORT_RETRY, "Retry"),
                    (_EXPORT_DETAILS, "Details"),
                    (_EXPORT_COPY, "Copy"),
                ),
                closable=True,
                on_action=self._on_export_action,
            ),
        )

    @guarded
    def _on_export_action(self, action_id: str) -> None:
        if action_id == _EXPORT_PNG:
            self._set_late("svg", None)
            self.export("png")
            return
        failure = self._export_error
        if failure is None:
            return
        message, details, kind, path = failure
        text = f"{message}\n\n{details}".rstrip() if details != message else message
        if action_id == _EXPORT_RETRY:
            self._set_late("export", None)
            self._export_error = None
            self.export_to(kind, path)
        elif action_id == _EXPORT_COPY:
            self._copy(text)
        elif action_id == _EXPORT_DETAILS:
            self._show_details("Export failed", text, self._late.get("export"))

    @guarded
    def _on_export_done(self, done: object) -> None:
        job = self._csv
        if not isinstance(done, ExportDone) or job is None:
            return
        if done.view != self.controller.view_key or done.path != job.path:
            return
        self._csv = None
        self._export_finished(done.path, int(done.nbytes), job.preview, None)

    @guarded
    def _on_plot_failed(self, failed: object) -> None:
        if not isinstance(failed, PlotFailed) or failed.op != "export":
            return
        job = self._csv
        if job is None or failed.view != self.controller.view_key:
            return
        self._csv = None
        if failed.error.kind == "Cancelled":
            return
        self._export_failed(
            "csv", job.path, _strerror(failed.error), self._error_text(failed.error)
        )

    # ===================================================================== slots: layout, theme
    @guarded
    def _on_below_moved(self, _pos: int, _index: int) -> None:
        if not self._data_below:
            return
        sizes = self.below_splitter.sizes()
        if len(sizes) == 2 and sizes[0] > 0 and sizes[1] > 0:
            self._settings.set_below_sizes(sizes[0], sizes[1])

    @guarded
    def _on_side_moved(self, _pos: int, _index: int) -> None:
        sizes = self.side_splitter.sizes()
        if len(sizes) != 2:
            return
        width = self._settings.series_panel()[0]
        if sizes[1] > 0:
            width = sizes[1]
        self._settings.set_series_panel(width, sizes[1] == 0)

    def _apply_side_sizes(self) -> None:
        total = self.side_splitter.width()
        if total <= 0:
            return
        self._side_applied = True
        width, collapsed = self._settings.series_panel()
        panel = 0 if collapsed else min(width, max(0, total // 2))
        self.side_splitter.setSizes([max(1, total - panel), panel])

    @guarded
    def _on_runtime_ready(self) -> None:
        self._runtime_error = None
        if self._current is not None:
            self._build_view_soon()
            self._sync_picker()
        self._update_page()
        self._update_labels()

    @guarded
    def _on_runtime_failed(self, text: str) -> None:
        self._runtime_error = text or CANNOT_MESSAGE
        self._update_page()

    @guarded
    def _on_theme(self, palette: object) -> None:
        dark = self._dark()
        self._plot_theme = PlotTheme.from_tokens(cast("Palette", palette), dark=dark)
        if self.view is not None:
            self.view.apply_theme(self._plot_theme)
        self.series_panel.set_dark(dark)
        self._picker_key = None
        self._sync_picker()

    # =============================================================================== Qt overrides
    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802
        try:
            kind = event.type()
            if watched is self.plot_area and kind == QEvent.Type.Resize:
                if self.chip.isVisible():
                    self._place_chip()
            elif watched is self.view and kind == QEvent.Type.DevicePixelRatioChange:
                self._geometry_timer.start(0)
        except Exception:
            log_override_error(self, "eventFilter")
        return False

    def resizeEvent(self, event: Any) -> None:  # noqa: N802
        try:
            super().resizeEvent(event)
            if not self._side_applied:
                self._apply_side_sizes()
        except Exception:
            log_override_error(self, "resizeEvent")

    def showEvent(self, event: Any) -> None:  # noqa: N802
        try:
            super().showEvent(event)
            if not self._side_applied:
                self._apply_side_sizes()
            if self._current is not None:
                self._build_view_soon()
        except Exception:
            log_override_error(self, "showEvent")
