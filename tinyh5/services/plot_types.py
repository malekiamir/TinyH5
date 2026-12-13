"""Payloads of the plot (Qt-free; contract 4.2.1 and 4.3).

The plain records that cross from the UI thread to the I/O thread (``plot_jobs``) and the
worker (``WRequest.spec``), and back. Every one is a frozen dataclass with slots
(``eq=False`` when it holds arrays), pickles, and passes ``check_plain(value,
max_items=None)``: it holds strings, Python ints and floats, NumPy arrays and scalars, the
core's records (:class:`~tinyh5.core.decimate.PixelGrid`, ``BucketRecords``,
``PyramidLevel``, ``LinePoints``, :class:`~tinyh5.core.stats.ColumnStats`,
:class:`~tinyh5.core.slicer.FillRuns`), the services' column and scale specs, an
:class:`~tinyh5.services.plot_axes.AxisSpec` or an :class:`ErrorInfo`; never an h5py object,
a lease, a function or a QObject (rule 21).

Positions are Python ints (rule 12): rows, row counts, sequence numbers, ids and sizes given
as NumPy integers are converted where they are stored, and a float raises ``TypeError``.
Arrays a record holds are C-contiguous and owned by it (a view or a strided array is copied
once, so a payload never keeps a larger buffer alive); an array of the wrong kind raises
``TypeError`` (only lossless dtype conversions are made).

Thread: built on any thread, read on any thread; immutable.
"""

from __future__ import annotations

import operator
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Final, Literal, get_args

import numpy as np
from numpy.typing import NDArray

from tinyh5.core.decimate import BucketRecords, LinePoints, PixelGrid, PyramidLevel, Selector
from tinyh5.core.stats import ColumnStats
from tinyh5.services.colspec import ColumnSpec
from tinyh5.services.describe import display_text
from tinyh5.services.errorinfo import ErrorInfo
from tinyh5.services.grid_types import ScaleSpec
from tinyh5.services.plot_axes import AxisSpec, part_suffix
from tinyh5.services.requests import ViewKey

if TYPE_CHECKING:
    from tinyh5.core.slicer import FillRuns

__all__ = [
    "DENSITY_SNAPSHOT_MS",
    "HIST_SNAPSHOT_MS",
    "MAX_SERIES",
    "SCAN_PARTIAL_MS",
    "CacheInfo",
    "ChartType",
    "CoarseDone",
    "CoarsePart",
    "CoarseRequest",
    "CoarseSpan",
    "ColumnRef",
    "CsvRequest",
    "DensitySnapshot",
    "DensitySpec",
    "ExportDone",
    "ExportProgress",
    "Flow",
    "HistSnapshot",
    "HistSpec",
    "PlotFailed",
    "PlotOp",
    "PlotOpened",
    "PlotRequest",
    "PlotUpdate",
    "PointsRequest",
    "PointsResult",
    "RangeSpec",
    "ScanPartial",
    "ScanResult",
    "ScanSpec",
    "SeriesInfo",
    "Siblings",
    "SiblingsRequest",
    "Sortedness",
    "ValueRequest",
    "ValueResult",
    "ViewRequest",
    "ViewResult",
]

#: At most this many series per plot [PL6][UX15] (deviation 11.1 #17).
MAX_SERIES: Final = 8
#: Cadence of scan partials, histogram and density snapshots, in ms [SC14].
SCAN_PARTIAL_MS: Final = 100.0
HIST_SNAPSHOT_MS: Final = 250.0
DENSITY_SNAPSHOT_MS: Final = 500.0

type ChartType = Literal["line", "scatter", "density", "histogram"]
type Flow = Literal["cached", "constant", "io_scan", "worker_scan", "coarse_only"]
type Sortedness = Literal["increasing", "decreasing", "constant", "no"]
#: What a :class:`PlotFailed` reports the failure of.
type PlotOp = Literal[
    "open",
    "coarse",
    "scan",
    "view",
    "range",
    "points",
    "value",
    "hist",
    "density",
    "export",
    "siblings",
    "cache",
]
type Phase = Literal["coarse", "scanning", "complete", "approximate"]

_CHARTS: Final = frozenset(get_args(ChartType.__value__))
_FLOWS: Final = frozenset(get_args(Flow.__value__))
_SORTEDNESS: Final = frozenset(get_args(Sortedness.__value__))
_OPS: Final = frozenset(get_args(PlotOp.__value__))
_PHASES: Final = frozenset(get_args(Phase.__value__))
_CSV_KINDS: Final = frozenset({"points", "histogram", "density"})
#: Characters of a member name escaped in :meth:`ColumnRef.cache_column` (the separators).
_ESCAPED: Final = frozenset("%.|,=")


# ------------------------------------------------------------------------------- helpers
def _set(obj: object, name: str, value: object) -> None:
    object.__setattr__(obj, name, value)


def _int(obj: object, name: str, *, minimum: int | None = 0) -> int:
    """The field ``name`` of ``obj`` as a Python int (NumPy integers converted), stored back."""
    raw = getattr(obj, name)
    if isinstance(raw, (bool, np.bool_)):
        raise TypeError(f"{type(obj).__name__}.{name} must be an int, not a bool")
    value = operator.index(raw)
    if minimum is not None and value < minimum:
        raise ValueError(f"{type(obj).__name__}.{name} must be at least {minimum}, not {value}")
    _set(obj, name, value)
    return value


def _ints(obj: object, *names: str) -> None:
    for name in names:
        _int(obj, name)


def _float(obj: object, name: str) -> float:
    """The field ``name`` as a Python float (ints and NumPy floats converted), stored back."""
    raw = getattr(obj, name)
    if isinstance(raw, (bool, np.bool_)) or not isinstance(
        raw, (int, float, np.integer, np.floating)
    ):
        raise TypeError(f"{type(obj).__name__}.{name} must be a number, not {type(raw).__name__}")
    value = float(raw)
    _set(obj, name, value)
    return value


def _choice(obj: object, name: str, allowed: frozenset[str]) -> None:
    value = getattr(obj, name)
    if value not in allowed:
        raise ValueError(
            f"{type(obj).__name__}.{name} must be one of {sorted(allowed)}, not {value!r}"
        )


def _optional_choice(obj: object, name: str, allowed: frozenset[str]) -> None:
    if getattr(obj, name) is not None:
        _choice(obj, name, allowed)


def _tuple(obj: object, name: str) -> tuple[Any, ...]:
    value = getattr(obj, name)
    if not isinstance(value, tuple):
        if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
            raise TypeError(f"{type(obj).__name__}.{name} must be a tuple")
        value = tuple(value)
        _set(obj, name, value)
    return value


def _owned(
    obj: object,
    name: str,
    dtype: np.dtype[Any] | type[Any] | None = None,
    *,
    ndim: int | None = None,
) -> NDArray[Any]:
    """The array field ``name`` as a C-contiguous array the record owns (copied once when it
    is a view or strided), converted to ``dtype`` when that is lossless (``TypeError``
    otherwise)."""
    raw = getattr(obj, name)
    if not isinstance(raw, np.ndarray):
        raise TypeError(
            f"{type(obj).__name__}.{name} must be a NumPy array, not {type(raw).__name__}"
        )
    a: NDArray[Any] = raw
    if dtype is not None:
        target = np.dtype(dtype)
        if a.dtype != target:
            if not np.can_cast(a.dtype, target, casting="safe"):
                raise TypeError(f"{type(obj).__name__}.{name} must hold {target}, not {a.dtype}")
            a = a.astype(target)
    if a.base is not None or not a.flags.c_contiguous:
        a = np.array(a, order="C", copy=True)
    if ndim is not None and a.ndim != ndim:
        raise ValueError(f"{type(obj).__name__}.{name} must have {ndim} dimension(s), not {a.ndim}")
    _set(obj, name, a)
    return a


def _escape(name: str) -> str:
    """A member name with the separators of :meth:`ColumnRef.cache_column` and lone surrogates
    (bytes that were not UTF-8) escaped, so the text is unambiguous and encodes as UTF-8."""
    out: list[str] = []
    for ch in name:
        code = ord(ch)
        if ch in _ESCAPED:
            out.append(f"%{code:02X}")
        elif 0xD800 <= code <= 0xDFFF:
            out.append(f"%u{code:04X}")
        else:
            out.append(ch)
    return "".join(out)


def _same_length(obj: object, *names: str) -> None:
    lengths = {name: len(getattr(obj, name)) for name in names}
    if len(set(lengths.values())) > 1:
        detail = ", ".join(f"{name} {length}" for name, length in lengths.items())
        raise ValueError(f"{type(obj).__name__} needs one entry per column ({detail})")


# ------------------------------------------------------------------------------- requests
@dataclass(frozen=True, slots=True)
class ColumnRef:
    """One plotted column: the values of `path` (`member` inside a compound) along dimension
    `axis`, with every other dimension at `index`; complex values through `part`.

    ``index`` holds one Python int per dimension; its ``axis`` entry is stored as 0, so two
    references to the same series are equal and share one :meth:`cache_column`.

    Milestone 5b (contract 4.1.5, rule 65): ``element`` names an element of the 1-D array
    member ``member`` (its values read as ``[..., element]`` after the member lookup; pandas'
    ``values_block_K`` columns), and ``name`` is a display name from an adapter (a pandas
    column name) that :meth:`label` shows instead of the member or dataset name; ``name`` is
    outside equality and hashing, so a ref built with or without it is the same series. A
    ``path`` holding a NUL character (a table target, ``core.adapters.table_target``) is refused
    with ``ValueError``: plots and statistics read a table's source datasets, never its
    target."""

    path: str
    member: tuple[str, ...] = ()  #: nested compound lookup, () for a plain dataset
    axis: int = 0
    index: tuple[int, ...] = (0,)  #: one per dimension; the axis entry is 0
    part: Selector = Selector.VALUE
    #: an element of the 1-D array member ``member`` (read as ``[..., element]``), else None
    element: int | None = None
    #: display name from an adapter (``label`` returns it); not part of equality
    name: str | None = field(default=None, compare=False)

    def __post_init__(self) -> None:
        path: object = self.path
        if not isinstance(path, str) or not path:
            raise TypeError("ColumnRef.path must be a non-empty str")
        if "\x00" in path:
            raise ValueError(
                f"ColumnRef.path must not hold a NUL character (a table target): {path!r}"
            )
        member = _tuple(self, "member")
        if not all(isinstance(name, str) for name in member):
            raise TypeError("ColumnRef.member must hold str names")
        index = [operator.index(i) for i in _tuple(self, "index")]
        axis = _int(self, "axis")
        if not index:
            raise ValueError("ColumnRef.index needs one entry per dimension (at least one)")
        if axis >= len(index):
            raise ValueError(f"ColumnRef.axis {axis} is beyond its {len(index)} dimension(s)")
        if any(i < 0 for i in index):
            raise ValueError(f"ColumnRef.index must not be negative: {tuple(index)}")
        index[axis] = 0
        _set(self, "index", tuple(index))
        _set(self, "part", Selector(self.part))
        if self.element is not None:
            _int(self, "element")
        label: object = self.name
        if label is not None and not isinstance(label, str):
            raise TypeError(f"ColumnRef.name must be a str or None, not {type(label).__name__}")

    def cache_column(self) -> str:
        """Stable text of the column for ``CacheKey``: ``"member.path|axis=a|index=i,j|part=abs"``
        (member names with ``%``, ``.``, ``|``, ``,``, ``=`` and lone surrogates escaped), with
        ``"|element=e"`` appended for an element of an array member (5b); ``name`` is not part
        of it."""
        members = ".".join(_escape(name) for name in self.member)
        index = ",".join(str(i) for i in self.index)
        text = f"{members}|axis={self.axis}|index={index}|part={self.part.value}"
        return text if self.element is None else f"{text}|element={self.element}"

    def label(self, columns: Sequence[ColumnSpec] | None = None) -> str:
        """The series' name in the legend and readout (contract 5.3): the dotted field name of a
        compound member, "column {c:,}" of a matrix column, "row {r:,}" of a Plot Row, the
        index ("[:, 3, 5]") of an N-D series, the dataset's base name for a 1-D dataset; an
        element of an array member adds "[e]" to the member's name; complex parts add
        " · |z|", " · arg z (radians)", " · Re z", " · Im z". ``columns`` are the dataset's
        column specs: they give the stored dotted name and tell complex columns (without them
        only an explicit part other than the default adds its suffix). A ref with a ``name``
        (an adapter's column name, 5b) is labelled with that name instead of the member or
        dataset name and its place, plus the complex part's suffix."""
        spec = _find_spec(self.member, columns)
        if spec is not None:
            complex_column = spec.kind == "complex" or (
                self.element is not None and _element_kind(spec) == "c"
            )
        else:
            complex_column = self.part is not Selector.VALUE
        if self.name is not None:
            named = display_text(self.name)
            return named + part_suffix(self.part) if complex_column else named
        if self.member:
            name = (
                display_text(spec.name)
                if spec is not None and spec.name
                else ".".join(display_text(m) for m in self.member)
            )
        else:
            name = display_text(self.path.rstrip("/").rsplit("/", 1)[-1] or "/")
        if self.element is not None:
            suffix = f"[{self.element}]"
            if not name.endswith(suffix):
                name += suffix
        rank = len(self.index)
        place = ""
        if rank == 2:
            other = self.index[1 - self.axis]
            place = f"column {other:,}" if self.axis == 0 else f"row {other:,}"
        elif rank > 2:
            place = (
                "["
                + ", ".join(":" if d == self.axis else str(i) for d, i in enumerate(self.index))
                + "]"
            )
        if place:
            name = f"{name} {place}" if self.member or self.element is not None else place
        return name + part_suffix(self.part) if complex_column else name


def _element_kind(spec: ColumnSpec) -> str | None:
    """The NumPy kind of one element of ``spec``'s array member (``None``: not an array)."""
    numpy = spec.dtype.numpy
    sub = None if numpy is None else numpy.subdtype
    return None if sub is None else str(sub[0].kind)


def _find_spec(member: tuple[str, ...], columns: Sequence[ColumnSpec] | None) -> ColumnSpec | None:
    if not columns:
        return None
    for spec in columns:
        if spec.member_path == member:
            return spec
    return None


@dataclass(frozen=True, slots=True)
class PlotRequest:
    """``PlotPort.open``: what to plot (``job_plot_open``)."""

    view: ViewKey
    gen: int
    file_id: int
    ys: tuple[ColumnRef, ...]  #: 1 .. MAX_SERIES, one length along their axes
    x: ColumnRef | None  #: None: the row index
    chart: ChartType
    width_px: int  #: the plot area in logical pixels (density grid size)
    height_px: int
    grid: PixelGrid  #: the view's pixel grid at request time (3.6 #2)
    density_threshold: int
    #: ``decimate.ui_level_cap(len(ys) + (x is not None), limit(plot_buffers))``
    ui_level_cap: int
    allow_temporary_budget: int = 0

    def __post_init__(self) -> None:
        _ints(self, "gen", "file_id", "width_px", "height_px", "density_threshold")
        _ints(self, "ui_level_cap", "allow_temporary_budget")
        ys = _tuple(self, "ys")
        if not 1 <= len(ys) <= MAX_SERIES:
            raise ValueError(f"a plot shows 1 to {MAX_SERIES} series, not {len(ys)}")
        if not all(isinstance(y, ColumnRef) for y in ys):
            raise TypeError("PlotRequest.ys must hold ColumnRefs")
        _choice(self, "chart", _CHARTS)


@dataclass(frozen=True, slots=True, eq=False)
class SeriesInfo:
    """One column of an opened plot (``PlotOpened.ys`` / ``x``)."""

    ref: ColumnRef
    column: ColumnSpec
    axis: AxisSpec
    n: int  #: series length along the axis
    dtype: str  #: aggregation dtype (``plot_axes.agg_dtype_for``)
    fill: FillRuns | None
    decode_bytes: int  #: written chunks only, whole series
    ui_from: int  #: Lui (3.5)
    cache_path: str | None  #: a complete cache file of the current key (a hit)
    cache_key: Mapping[str, object] | None  #: the key of a file a scan may write (a miss)
    cache_final: str | None  #: where that file would be committed
    file_levels: tuple[int, ...]  #: levels a scan writes; () = no file (3.9)
    reason: str | None  #: why it cannot be plotted (4.6), else None

    def __post_init__(self) -> None:
        _ints(self, "n", "decode_bytes", "ui_from")
        _set(
            self,
            "file_levels",
            tuple(operator.index(level) for level in _tuple(self, "file_levels")),
        )


@dataclass(frozen=True, slots=True, eq=False)
class PlotOpened:
    """``job_plot_open``'s result (3.3)."""

    view: ViewKey
    gen: int
    file_id: int
    ys: tuple[SeriesInfo, ...]
    x: SeriesInfo | None
    n: int
    flow: Flow
    levels: tuple[tuple[PyramidLevel, ...], ...]  #: per column (ys, then x): the UI levels (A, B)
    stats: tuple[ColumnStats | None, ...]  #: per column
    monotonic: Sortedness | None  #: of x (flows A, B)
    first_break_row: int | None
    scales: tuple[ScaleSpec, ...]  #: the datasets' dimension scales (X offers)
    pending: tuple[tuple[str, tuple[str, ...]], ...]  #: conventions left to WOp.CONVENTIONS
    warnings: tuple[str, ...]  #: VDS missing sources, conversion notes
    cache_dir: str | None  #: copied into ScanSpecs (3.9)
    cache_cap: int
    cache_min_free: int
    nbytes: int  #: everything but the level arrays (3.10)

    def __post_init__(self) -> None:
        _ints(self, "gen", "file_id", "n", "cache_cap", "cache_min_free", "nbytes")
        _choice(self, "flow", _FLOWS)
        _optional_choice(self, "monotonic", _SORTEDNESS)
        if self.first_break_row is not None:
            _int(self, "first_break_row")
        columns = len(_tuple(self, "ys")) + (self.x is not None)
        for name in ("levels", "stats"):
            entries = _tuple(self, name)
            if entries and len(entries) != columns:
                raise ValueError(
                    f"PlotOpened.{name} needs one entry per column ({columns}), not {len(entries)}"
                )


@dataclass(frozen=True, slots=True)
class CoarseRequest:
    """``job_plot_coarse``: the preview of flow D (3.4); no budget raise."""

    view: ViewKey
    gen: int
    file_id: int
    refs: tuple[ColumnRef, ...]  #: ys then x
    n: int
    box_ms: float

    def __post_init__(self) -> None:
        _ints(self, "gen", "file_id", "n")
        _float(self, "box_ms")
        _tuple(self, "refs")


@dataclass(frozen=True, slots=True, eq=False)
class CoarseSpan:
    """The preview of rows ``[r0, r1)`` of one read group of one dataset."""

    path: str
    refs: tuple[int, ...]  #: the read group: indices into CoarseRequest.refs
    r0: int
    r1: int
    records: tuple[BucketRecords, ...]  #: per ref of the group
    constant: bool  #: a fill run (no read)

    def __post_init__(self) -> None:
        r0 = _int(self, "r0")
        if _int(self, "r1") < r0:
            raise ValueError(f"CoarseSpan rows [{r0}, {self.r1}) are reversed")
        _set(self, "refs", tuple(operator.index(i) for i in _tuple(self, "refs")))
        if len(_tuple(self, "records")) != len(self.refs):
            raise ValueError("CoarseSpan needs one record set per ref of its group")


@dataclass(frozen=True, slots=True, eq=False)
class CoarsePart:
    """Spans of the preview read in one slice."""

    view: ViewKey
    gen: int
    spans: tuple[CoarseSpan, ...]
    rows_read: int

    def __post_init__(self) -> None:
        _ints(self, "gen", "rows_read")
        _tuple(self, "spans")


@dataclass(frozen=True, slots=True)
class CoarseDone:
    """The preview stopped: at the box (``complete=False``) or after every span."""

    view: ViewKey
    gen: int
    complete: bool
    spans_read: int
    spans_total: int
    rows_read: int
    skipped: int  #: spans whose chunk exceeds COARSE_CHUNK_MAX_BYTES

    def __post_init__(self) -> None:
        _ints(self, "gen", "spans_read", "spans_total", "rows_read", "skipped")


@dataclass(frozen=True, slots=True)
class HistSpec:
    """A histogram scan of one series."""

    lo: float | int | None  #: None: pass 1 finds them
    hi: float | int | None
    integer: bool  #: IntHistogram (ints, bool, enums, bitfields, times)


@dataclass(frozen=True, slots=True)
class DensitySpec:
    """A density scan of one series: ranges in log10 units on a log axis."""

    x_range: tuple[float, float] | None
    y_range: tuple[float, float] | None
    nx: int
    ny: int
    log_x: bool = False
    log_y: bool = False

    def __post_init__(self) -> None:
        if _int(self, "nx") < 1 or _int(self, "ny") < 1:
            raise ValueError(
                f"a density grid needs at least one bin each way, not {self.nx} × {self.ny}"
            )


@dataclass(frozen=True, slots=True)
class ScanSpec:
    """One dataset's scan (WOp.SCAN, or job_plot_scan on the I/O thread)."""

    view: ViewKey
    gen: int
    scan_id: int  #: PlotService's counter, copied into partials
    path: str
    refs: tuple[ColumnRef, ...]  #: columns of `path` (ys of this dataset, x if it is one)
    roles: tuple[Literal["y", "x"], ...]
    n: int
    pyramid: bool  #: line charts
    emit_from: int  #: min(Lui, Lfile)
    ui_from: int  #: Lui (3.5)
    file_levels: tuple[int, ...]  #: from SeriesInfo; () = no file
    cache_dir: str | None  #: PlotCache(cache_dir, cache_cap, min_free=cache_min_free)
    cache_cap: int
    cache_min_free: int
    cache_final: str | None
    cache_key: Mapping[str, object] | None
    min_cache_s: float  #: CACHE_MIN_SCAN_S (tests pass 0)
    hist: HistSpec | None
    density: DensitySpec | None  #: density: refs = (x, y) of one series
    known_stats: tuple[ColumnStats | None, ...]  #: skip pass 1 for hist/density when given
    partial_ms: float
    hist_ms: float
    density_ms: float
    allow_temporary_budget: int = 0

    def __post_init__(self) -> None:
        _ints(self, "gen", "scan_id", "n", "emit_from", "ui_from", "cache_cap", "cache_min_free")
        _int(self, "allow_temporary_budget")
        for name in ("min_cache_s", "partial_ms", "hist_ms", "density_ms"):
            _float(self, name)
        _same_length(self, "refs", "roles")
        if not set(_tuple(self, "roles")) <= {"x", "y"}:
            raise ValueError(f"ScanSpec.roles must be 'y' or 'x': {self.roles!r}")
        _set(
            self,
            "file_levels",
            tuple(operator.index(level) for level in _tuple(self, "file_levels")),
        )
        stats = _tuple(self, "known_stats")
        if stats and len(stats) != len(self.refs):
            raise ValueError("ScanSpec.known_stats needs one entry per ref")


# ------------------------------------------------------------------------------- results
@dataclass(frozen=True, slots=True, eq=False)
class HistSnapshot:
    """The counts of a histogram scan so far (or final)."""

    counts: NDArray[np.int64]  #: FINE_BINS fine counts, or the IntHistogram fine bins
    lo: float | int
    hi: float | int
    integer: bool
    width: int  #: IntHistogram w0
    n_finite: int
    n_nan: int
    n_inf: int
    below: int
    above: int
    exact: bool  #: pass 2 counts (False: adaptive pass-1 counts, already re-binned)

    def __post_init__(self) -> None:
        _owned(self, "counts", np.int64, ndim=1)
        _ints(self, "width", "n_finite", "n_nan", "n_inf", "below", "above")


@dataclass(frozen=True, slots=True, eq=False)
class DensitySnapshot:
    """The counts of a density scan so far (or final), saturating uint32."""

    counts: NDArray[np.uint32]  #: (ny, nx)
    x_range: tuple[float, float]
    y_range: tuple[float, float]
    log_x: bool
    log_y: bool
    n_in: int
    n_dropped: int
    n_nonpositive: int
    exact: bool

    def __post_init__(self) -> None:
        _owned(self, "counts", np.uint32, ndim=2)
        _ints(self, "n_in", "n_dropped", "n_nonpositive")


@dataclass(frozen=True, slots=True, eq=False)
class ScanPartial:
    """Progress of a scan (every SCAN_PARTIAL_MS in the worker, every slice on the I/O
    thread)."""

    view: ViewKey
    gen: int
    path: str
    scan_id: int
    rows_done: int
    rows_total: int
    pass_no: int
    passes: int
    deltas: tuple[tuple[PyramidLevel, ...], ...]  #: per ref: new records of levels >= ui_from
    stats: tuple[ColumnStats, ...]  #: so far (exact=False)
    monotonic: Sortedness | None
    first_break_row: int | None
    hist: HistSnapshot | None
    density: DensitySnapshot | None
    pid: int  #: the scanning process

    def __post_init__(self) -> None:
        _ints(self, "gen", "scan_id", "rows_done", "rows_total", "pass_no", "passes", "pid")
        _optional_choice(self, "monotonic", _SORTEDNESS)
        if self.first_break_row is not None:
            _int(self, "first_break_row")
        _tuple(self, "deltas")
        _tuple(self, "stats")


@dataclass(frozen=True, slots=True, eq=False)
class ScanResult:
    """The end of a scan: exact statistics, the last deltas and the cache file written."""

    view: ViewKey
    gen: int
    path: str
    scan_id: int
    deltas: tuple[tuple[PyramidLevel, ...], ...]
    stats: tuple[ColumnStats, ...]  #: exact
    monotonic: Sortedness | None
    first_break_row: int | None
    hist: HistSnapshot | None
    density: DensitySnapshot | None
    cache_path: str | None
    rows_done: int
    elapsed_ms: float

    def __post_init__(self) -> None:
        _ints(self, "gen", "scan_id", "rows_done")
        _float(self, "elapsed_ms")
        _optional_choice(self, "monotonic", _SORTEDNESS)
        if self.first_break_row is not None:
            _int(self, "first_break_row")
        _tuple(self, "deltas")
        _tuple(self, "stats")


@dataclass(frozen=True, slots=True)
class ViewRequest:
    """``PlotPort.request_view``: the visible range at screen resolution (3.6 #6)."""

    view: ViewKey
    gen: int
    seq: int
    file_id: int
    refs: tuple[ColumnRef, ...]
    x: ColumnRef | None
    x0: float  #: visible range in plot coordinates (log10 under Log X)
    x1: float
    i0: int  #: rows covering it
    i1: int
    grid: PixelGrid
    ui_levels: tuple[int, ...]  #: finest level held in memory per ref (serve only finer)
    cache_paths: tuple[str | None, ...]  #: per ref
    allow_temporary_budget: int = 0

    def __post_init__(self) -> None:
        _ints(self, "gen", "seq", "file_id", "allow_temporary_budget")
        _float(self, "x0")
        _float(self, "x1")
        if _int(self, "i1") < _int(self, "i0"):
            raise ValueError(f"ViewRequest rows [{self.i0}, {self.i1}) are reversed")
        _tuple(self, "refs")
        _tuple(self, "cache_paths")
        _set(self, "ui_levels", tuple(operator.index(level) for level in _tuple(self, "ui_levels")))


@dataclass(frozen=True, slots=True)
class RangeSpec:
    """WOp.M4_RANGE: the exact M4 of a settled view in the worker (3.6 #8)."""

    view: ViewKey
    gen: int
    seq: int
    path: str
    refs: tuple[ColumnRef, ...]
    x: ColumnRef | None
    x0: float
    x1: float
    i0: int
    i1: int
    grid: PixelGrid
    allow_temporary_budget: int = 0

    def __post_init__(self) -> None:
        _ints(self, "gen", "seq", "allow_temporary_budget")
        _float(self, "x0")
        _float(self, "x1")
        if _int(self, "i1") < _int(self, "i0"):
            raise ValueError(f"RangeSpec rows [{self.i0}, {self.i1}) are reversed")
        _tuple(self, "refs")


@dataclass(frozen=True, slots=True, eq=False)
class ViewResult:
    """The curves of one view request (revision 1 called this record PlotView)."""

    view: ViewKey
    gen: int
    seq: int
    x0: float
    x1: float
    i0: int
    i1: int
    grid: PixelGrid
    served: bool
    exact: bool
    level: int  #: 0: raw; L: the finest level served; -1: not served
    points: tuple[LinePoints, ...]  #: per y ref
    decode_bytes: int  #: of the range, all refs (for the worker refinement rule)
    dropped_paths: tuple[str, ...] = ()  #: cache files that vanished or were invalid (3.9)

    def __post_init__(self) -> None:
        _ints(self, "gen", "seq", "i0", "i1", "decode_bytes")
        _int(self, "level", minimum=-1)
        _float(self, "x0")
        _float(self, "x1")
        _tuple(self, "points")
        _tuple(self, "dropped_paths")


@dataclass(frozen=True, slots=True)
class PointsRequest:
    """``PlotPort.request_points``: the raw points of one scatter series."""

    view: ViewKey
    gen: int
    file_id: int
    y: ColumnRef
    x: ColumnRef | None
    n: int
    log_x: bool = False
    log_y: bool = False
    allow_temporary_budget: int = 0

    def __post_init__(self) -> None:
        _ints(self, "gen", "file_id", "n", "allow_temporary_budget")


@dataclass(frozen=True, slots=True, eq=False)
class PointsResult:
    """The points of one scatter series: coordinates, rows and stored values."""

    view: ViewKey
    gen: int
    y_ref: ColumnRef
    x: NDArray[np.float64]
    y: NDArray[np.float64]
    rows: NDArray[np.int64]
    xv: NDArray[Any]  #: stored values for the readout
    yv: NDArray[Any]
    n_dropped: int  #: pairs with a non-finite coordinate
    n_nonpositive: int  #: pairs left out by a log axis

    def __post_init__(self) -> None:
        _int(self, "gen")
        _owned(self, "x", np.float64, ndim=1)
        _owned(self, "y", np.float64, ndim=1)
        _owned(self, "rows", np.int64, ndim=1)
        _owned(self, "xv")
        _owned(self, "yv")
        _same_length(self, "x", "y", "rows", "xv", "yv")
        _ints(self, "n_dropped", "n_nonpositive")


@dataclass(frozen=True, slots=True)
class ValueRequest:
    """``PlotPort.request_value``: the selected point's stored values (3.6 #9)."""

    view: ViewKey
    gen: int
    file_id: int
    row: int
    y: ColumnRef
    x: ColumnRef | None

    def __post_init__(self) -> None:
        _ints(self, "gen", "file_id", "row")


@dataclass(frozen=True, slots=True)
class ValueResult:
    """The stored values of one row (NumPy scalars; ``x_value`` None for the row index)."""

    view: ViewKey
    gen: int
    row: int
    y: ColumnRef
    y_value: object
    x_value: object | None

    def __post_init__(self) -> None:
        _ints(self, "gen", "row")


@dataclass(frozen=True, slots=True, eq=False)
class CsvRequest:
    """``PlotPort.export_csv``: the plotted data as raw values, formatted by the I/O thread
    (5.4; rule 16)."""

    view: ViewKey
    path: str  #: the output file
    kind: Literal["points", "histogram", "density"]
    header: tuple[str, ...]
    columns: tuple[NDArray[Any], ...]  #: equal length: raw values (rows int64, x, y stored)
    #: per column: a time/duration AxisSpec is formatted through timefmt on the I/O thread;
    #: None: numbers (%.17g, integers exact)
    axes: tuple[AxisSpec | None, ...]
    names: tuple[str, ...]  #: series names (the only texts that cross)
    series: NDArray[np.int16]  #: per row: index into names ("points"); empty otherwise

    def __post_init__(self) -> None:
        _choice(self, "kind", _CSV_KINDS)
        _tuple(self, "header")
        _tuple(self, "names")
        columns = _tuple(self, "columns")
        owned = []
        for i, column in enumerate(columns):
            if not isinstance(column, np.ndarray) or column.ndim != 1:
                raise TypeError(f"CsvRequest.columns[{i}] must be a 1-D NumPy array")
            owned.append(
                column if column.base is None and column.flags.c_contiguous else column.copy()
            )
        _set(self, "columns", tuple(owned))
        _same_length(self, "columns", "axes")
        if len({len(c) for c in self.columns}) > 1:
            raise ValueError("CsvRequest.columns must have equal lengths")
        series = _owned(self, "series", np.int16, ndim=1)
        if self.kind == "points":
            rows = len(self.columns[0]) if self.columns else 0
            if len(series) != rows:
                raise ValueError("CsvRequest.series needs one series index per row")
            if len(series) and (int(series.min()) < 0 or int(series.max()) >= len(self.names)):
                raise ValueError("CsvRequest.series indexes beyond its names")


@dataclass(frozen=True, slots=True)
class ExportProgress:
    """Rows of a CSV export written so far."""

    view: ViewKey
    rows_done: int
    rows_total: int

    def __post_init__(self) -> None:
        _ints(self, "rows_done", "rows_total")


@dataclass(frozen=True, slots=True)
class ExportDone:
    """A CSV export written and renamed into place."""

    view: ViewKey
    path: str
    nbytes: int

    def __post_init__(self) -> None:
        _int(self, "nbytes")


@dataclass(frozen=True, slots=True)
class SiblingsRequest:
    """``PlotPort.siblings``: equal-length 1-D datasets among the first links of ``group``."""

    view: ViewKey
    gen: int
    file_id: int
    group: str
    length: int
    exclude: str

    def __post_init__(self) -> None:
        _ints(self, "gen", "file_id", "length")


@dataclass(frozen=True, slots=True)
class Siblings:
    """Datasets of the requested length among the first 1,000 links [UX4]."""

    view: ViewKey
    gen: int
    paths: tuple[str, ...]
    scanned: int
    truncated: bool

    def __post_init__(self) -> None:
        _ints(self, "gen", "scanned")
        _tuple(self, "paths")


@dataclass(frozen=True, slots=True)
class CacheInfo:
    """The disk cache's size, or what a clear freed. ``op`` (an addition of Milestone 5b)
    names the ``job_plot_cache`` operation that answered (``"size"``, ``"clear"``,
    ``"cleanup"``, ``"evict"``, ``"clear_root"``, ``"drop"``) or ``"set_root"``
    (``job_plot_set_root``), so a listener can tell a folder move's answer from a size; ``""``
    when unknown; it is not part of equality. ``nbytes`` and ``files`` are always the current
    cache folder's."""

    nbytes: int
    files: int
    freed: int
    op: str = field(default="", compare=False)

    def __post_init__(self) -> None:
        _ints(self, "nbytes", "files", "freed")
        if not isinstance(self.op, str):
            raise TypeError(f"CacheInfo.op must be a str, not {type(self.op).__name__}")


@dataclass(frozen=True, slots=True)
class PlotFailed:
    """A failed plot operation (``PlotService.failed``)."""

    view: ViewKey
    gen: int
    op: PlotOp
    error: ErrorInfo

    def __post_init__(self) -> None:
        _int(self, "gen")
        _choice(self, "op", _OPS)
        if not isinstance(self.error, ErrorInfo):
            raise TypeError("PlotFailed.error must be an ErrorInfo")


@dataclass(frozen=True, slots=True, eq=False)
class PlotUpdate:
    """The one progressive payload of ``PlotService.updated`` (4.3)."""

    view: ViewKey
    gen: int
    coarse: CoarsePart | CoarseDone | None
    partial: ScanPartial | None
    result: ScanResult | None
    conventions: tuple[ColumnSpec, ...] | None  #: rebuilt specs once pending conventions arrive
    phase: Literal["coarse", "scanning", "complete", "approximate"]
    restarted: bool = False  #: the scan was resubmitted after WORKER_RESTARTED (3.7)

    def __post_init__(self) -> None:
        _int(self, "gen")
        _choice(self, "phase", _PHASES)
        if self.conventions is not None:
            _tuple(self, "conventions")
