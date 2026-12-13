"""Image shapes and payloads (Qt-free; Milestone 5a contract 4.2.1).

:func:`image_shape` decides from a dataset's :class:`~tinyh5.core.nodeinfo.NodeInfo` alone
whether it gets the Image tab, and how its pixels are laid out (:class:`ImageShape`): HDF5
images marked ``CLASS="IMAGE"`` (with the designed empty-state text when they cannot be shown),
2-D numeric datasets of at least :data:`IMAGE_MIN_SIDE` pixels a side, 3-D ``uint8`` RGB/RGBA
data and, as a deliberate extension (11.1 #1), stacks: numeric datasets of three or more
dimensions whose last two are at least 64. It is pure, so the UI thread calls it to show or hide
the tab.

The other records are the plain payloads that cross from the UI thread to the I/O thread
(``image_jobs``) and the worker (``WRequest.spec`` of ``IMAGE_OVERVIEW`` / ``IMAGE_REGION``),
and back. Each is a frozen dataclass with slots (``eq=False`` when it holds arrays), pickles and
passes ``check_plain(value, max_items=None)`` (rule 47): strings, Python ints and floats, NumPy
arrays and scalars, :class:`~tinyh5.core.stats.ColumnStats`,
:class:`~tinyh5.core.slicer.PlaneTiles`, the services' column and axis specs, an
:class:`~tinyh5.services.errorinfo.ErrorInfo`; never an h5py object, a lease, a function or a
QObject. Positions are Python ints (NumPy integers are converted where they are stored; a float
raises ``TypeError``), rows up to 10**10 and beyond. Image arrays are owned and C-contiguous
(a view or strided array is copied once): ``float32`` *residuals* (block mean minus the
layer's ``offset``, :mod:`tinyh5.core.imaging`) of gray and stack images, ``uint8``
``(rows, cols, channels)`` of RGB/RGBA images; anything else raises ``TypeError``.

Thread: built on any thread, read on any thread; immutable.
"""

from __future__ import annotations

import math
import operator
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, Literal, get_args

import numpy as np
from numpy.typing import NDArray

from tinyh5.core.decimate import Selector
from tinyh5.core.dtypes import DtypeInfo
from tinyh5.core.nodeinfo import NodeInfo, NodeKind
from tinyh5.core.stats import ColumnStats
from tinyh5.services.colspec import ColumnSpec, column_specs
from tinyh5.services.errorinfo import ErrorInfo
from tinyh5.services.plot_axes import AxisSpec, plottable
from tinyh5.services.requests import ViewKey

if TYPE_CHECKING:
    from tinyh5.core.slicer import PlaneTiles

__all__ = [
    "IMAGE_MIN_SIDE",
    "IMAGE_VIEW",
    "MARKED_NULL_TEXT",
    "MARKED_SCALAR_TEXT",
    "OVERVIEW_PARTIAL_MS",
    "ImageFailed",
    "ImageFlow",
    "ImageKind",
    "ImageOpened",
    "ImagePhase",
    "ImageRequest",
    "ImageShape",
    "ImageUpdate",
    "OverviewDone",
    "OverviewPart",
    "OverviewSpec",
    "PixelRequest",
    "PixelValue",
    "RegionPart",
    "RegionRequest",
    "RegionResult",
    "image_shape",
    "marked_rank_text",
    "not_numeric_text",
    "zero_size_text",
]

#: Both sides of a 2-D image (and the last two of a stack) hold at least this many pixels.
IMAGE_MIN_SIDE: Final = 64
IMAGE_VIEW: Final[ViewKey] = ("image", 0)
#: Cadence of overview partials in the worker, in ms (3.3).
OVERVIEW_PARTIAL_MS: Final = 250.0

type ImageKind = Literal["gray", "rgb", "rgba", "stack"]
type ImageFlow = Literal["constant", "io_build", "worker_build", "detail_only"]
type ImagePhase = Literal["building", "complete", "stopped"]
type _ImageOp = Literal["open", "overview", "region", "pixel"]
type _Route = Literal["io", "worker", "overview"]

# The texts of contract 5.1 that image_shape gives.
MARKED_NULL_TEXT: Final = (
    "This dataset is marked as an image (CLASS=IMAGE) but has a null dataspace: no pixels."
)
MARKED_SCALAR_TEXT: Final = (
    "This dataset is marked as an image (CLASS=IMAGE) but holds a single value."
)

_KINDS: Final = frozenset(get_args(ImageKind.__value__))
_FLOWS: Final = frozenset(get_args(ImageFlow.__value__))
_PHASES: Final = frozenset(get_args(ImagePhase.__value__))
_OPS: Final = frozenset(get_args(_ImageOp.__value__))
_ROUTES: Final = frozenset(get_args(_Route.__value__))
_CLASS_IMAGE: Final = "IMAGE"
_RGB_CHANNELS: Final[dict[int, ImageKind]] = {3: "rgb", 4: "rgba"}
#: Column kinds whose values an image shows (contract 4.2.1: "numeric").
_NUMERIC_KINDS: Final = frozenset({"float", "int", "bool", "enum", "bitfield", "complex"})
_INSTANT_KINDS: Final = frozenset(
    {"datetime64", "pandas_datetime", "cf_time", "time64", "unix_time"}
)
_DURATION_KINDS: Final = frozenset({"timedelta64", "pandas_timedelta"})
_NOT_NUMERIC_CLASSES: Final = frozenset(
    {"time", "reference", "string", "array", "vlen", "opaque", "unknown"}
)
_UNREADABLE_WORD: Final = "values of a type TinyH5 cannot read as numbers"


# ------------------------------------------------------------------------------- texts
def marked_rank_text(ndim: int) -> str:
    """5.1 "Marked image, wrong rank"."""
    return (
        f"This dataset is marked as an image (CLASS=IMAGE) but has {ndim} dimensions; "
        "images need 2 or 3."
    )


def not_numeric_text(kind: str) -> str:
    """5.1 "Not numeric" (``kind``: M4 4.6's word, e.g. "text", "opaque bytes")."""
    return f"Its values are {kind}. Images need numbers, booleans or enums."


def zero_size_text(shape: Sequence[int]) -> str:
    """5.1 "Zero-size": the shape written ``0 × 64 × 64`` (as M3 and M4 write it)."""
    dims = " × ".join(f"{int(s):,}" for s in shape)
    return f"This image has no pixels (shape {dims})."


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


def _bool(obj: object, name: str) -> None:
    raw = getattr(obj, name)
    if not isinstance(raw, (bool, np.bool_)):
        raise TypeError(f"{type(obj).__name__}.{name} must be a bool, not {type(raw).__name__}")
    _set(obj, name, bool(raw))


def _choice(obj: object, name: str, allowed: frozenset[str]) -> None:
    value = getattr(obj, name)
    if value not in allowed:
        raise ValueError(
            f"{type(obj).__name__}.{name} must be one of {sorted(allowed)}, not {value!r}"
        )


def _tuple(obj: object, name: str) -> tuple[Any, ...]:
    value = getattr(obj, name)
    if not isinstance(value, tuple):
        if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
            raise TypeError(f"{type(obj).__name__}.{name} must be a tuple")
        value = tuple(value)
        _set(obj, name, value)
    return value


def _index(obj: object, name: str) -> tuple[int, ...]:
    """A tuple of Python ints (an N-D index), stored back."""
    items = _tuple(obj, name)
    out: list[int] = []
    for item in items:
        if isinstance(item, (bool, np.bool_)):
            raise TypeError(f"{type(obj).__name__}.{name} must hold ints, not bools")
        out.append(operator.index(item))
    value = tuple(out)
    _set(obj, name, value)
    return value


def _view(obj: object) -> None:
    view = _tuple(obj, "view")
    if len(view) != 2 or not isinstance(view[0], str):
        raise TypeError(f"{type(obj).__name__}.view must be a (str, int) pair, not {view!r}")
    _set(obj, "view", (view[0], operator.index(view[1])))


def _part(obj: object) -> None:
    raw: str = getattr(obj, "part")  # noqa: B009  (any record with a part)
    _set(obj, "part", Selector(raw))


def _offset_value(obj: object, name: str, *, optional: bool = False) -> None:
    """A layer offset: a Python int (integers, bools) or a finite Python float."""
    raw = getattr(obj, name)
    if raw is None and optional:
        return
    if isinstance(raw, (bool, np.bool_, int, np.integer)):
        _set(obj, name, int(raw))
        return
    if isinstance(raw, (float, np.floating)) and math.isfinite(float(raw)):
        _set(obj, name, float(raw))
        return
    raise TypeError(f"{type(obj).__name__}.{name} must be an int or a finite float, not {raw!r}")


def _image_array(obj: object, name: str, *, optional: bool = False) -> None:
    """An image array field: ``float32`` 2-D residuals or ``uint8`` ``(rows, cols, 3|4)``,
    owned and C-contiguous (copied once when it is a view or strided)."""
    raw = getattr(obj, name)
    if raw is None and optional:
        return
    if not isinstance(raw, np.ndarray):
        raise TypeError(
            f"{type(obj).__name__}.{name} must be a NumPy array, not {type(raw).__name__}"
        )
    a: NDArray[Any] = raw
    if a.dtype.kind == "f" and a.dtype.itemsize == 4 and not a.dtype.isnative:
        a = a.astype(np.float32)  # big-endian residuals: the same values, native order
    if a.dtype == np.float32:
        if a.ndim != 2:
            raise ValueError(f"{type(obj).__name__}.{name} residuals must be 2-D, not {a.shape}")
    elif a.dtype == np.uint8:
        if a.ndim != 3 or a.shape[2] not in _RGB_CHANNELS:
            raise ValueError(
                f"{type(obj).__name__}.{name} colour pixels must be (rows, cols, 3 or 4), "
                f"not {a.shape}"
            )
    else:
        raise TypeError(
            f"{type(obj).__name__}.{name} must hold float32 residuals or uint8 colours, "
            f"not {a.dtype}"
        )
    if a.base is not None or not a.flags.c_contiguous:
        a = np.array(a, order="C", copy=True)
    _set(obj, name, a)


def _factors(obj: object, name: str) -> None:
    raw = _tuple(obj, name)
    if len(raw) != 2:
        raise ValueError(f"{type(obj).__name__}.{name} must be a (rows, cols) pair")
    pair = (operator.index(raw[0]), operator.index(raw[1]))
    if min(pair) < 1:
        raise ValueError(f"{type(obj).__name__}.{name} must be at least 1, not {pair}")
    _set(obj, name, pair)


def _box(obj: object) -> None:
    """``r0 <= r1``, ``c0 <= c1`` (Python ints) and factors ``kr``, ``kc`` >= 1."""
    r0, c0 = _int(obj, "r0"), _int(obj, "c0")
    if _int(obj, "r1") < r0 or _int(obj, "c1") < c0:
        raise ValueError(f"{type(obj).__name__} box is reversed")
    _int(obj, "kr", minimum=1)
    _int(obj, "kc", minimum=1)


# ---------------------------------------------------------------------------- the shape
@dataclass(frozen=True, slots=True)
class ImageShape:
    """How a dataset's elements form an image: the plane's row and column dimensions, the colour
    dimension of RGB/RGBA data, and a slider for every other dimension (stacks)."""

    kind: ImageKind
    row_dim: int
    col_dim: int  #: the plane's dimensions (stack default: the last two)
    channel_dim: int | None  #: rgb/rgba: the last dimension
    slider_dims: tuple[int, ...]  #: every other dimension (stack), in order

    def __post_init__(self) -> None:
        _choice(self, "kind", _KINDS)
        rd = _int(self, "row_dim")
        cd = _int(self, "col_dim")
        if rd == cd:
            raise ValueError("ImageShape.row_dim and col_dim must differ")
        rgb = self.kind in ("rgb", "rgba")
        if rgb != (self.channel_dim is not None):
            raise ValueError("ImageShape.channel_dim is set exactly for rgb and rgba images")
        if self.channel_dim is not None:
            _int(self, "channel_dim")
        sliders = _index(self, "slider_dims")
        used = [rd, cd, *([] if self.channel_dim is None else [self.channel_dim]), *sliders]
        if len(set(used)) != len(used) or min(used) < 0:
            raise ValueError(f"ImageShape dimensions must be distinct and >= 0, not {used}")


def _uint8(dti: DtypeInfo) -> bool:
    """Plain unsigned 8-bit integers (not an enum, bool or bitfield)."""
    rd = dti.read_dtype
    return (
        dti.hdf5_class == "integer"
        and rd is not None
        and rd.kind == "u"
        and rd.itemsize == 1
        and dti.unsupported_reason is None
    )


def _numeric(dti: DtypeInfo | None) -> bool:
    """The type reads as bool, integer, float, enum, bitfield or complex values (no compound,
    object, string, opaque or time class): the kinds of ``colspec`` that an image shows."""
    if dti is None or dti.unsupported_reason is not None:
        return False
    rd = dti.read_dtype
    if rd is None or rd.kind in "mM" or dti.hdf5_class in _NOT_NUMERIC_CLASSES:
        return False
    if dti.is_complex:
        return rd.kind == "c"
    if dti.is_bool:
        return rd.kind in "biu"
    if dti.is_enum or dti.is_bitfield:
        return rd.kind in "iu"
    if dti.is_string or dti.is_object or dti.hdf5_class == "compound":
        return False
    return dti.hdf5_class in ("integer", "float") and rd.kind in "iuf" and rd.fields is None


def _value_word(info: NodeInfo) -> str:
    """M4 4.6's word for values an image cannot show ("text", "opaque bytes", ...), with
    "compound records", "times" and "durations" for the kinds a plot can draw but an image
    cannot."""
    dti = info.dtype_info
    if dti is None:
        return _UNREADABLE_WORD
    if dti.hdf5_class == "compound" and not dti.is_complex:
        return "compound records"
    spec: ColumnSpec = column_specs(info, {}, {})[0]
    if spec.kind in _INSTANT_KINDS:
        return "times"
    if spec.kind in _DURATION_KINDS:
        return "durations"
    word = plottable(spec)
    return word if word is not None else _UNREADABLE_WORD


def image_shape(info: NodeInfo) -> ImageShape | str | None:
    """None: no Image tab. A str: the tab is shown with this 5.1 empty-state text. Rules (in
    order): CLASS="IMAGE" (info.class_name) -> the reasons of 5.1 for null, scalar, rank not 2-3,
    non-numeric or zero-size, else rgb/rgba (3-D uint8 last dim 3/4), gray (2-D), stack with
    planes (0, 1) and a channel slider on dim 2 (3-D non-uint8, last dim 3/4), or stack (3-D
    other); no CLASS: numeric 2-D with both dims >= 64 -> gray; 3-D uint8 last dim 3/4 ->
    rgb/rgba; numeric >= 3-D with the last two dims >= 64 -> stack; else None (a shape that
    qualifies but holds no element gives the zero-size text). Numeric = the DtypeInfo reads as
    bool, integer, float, enum, bitfield or complex (no compound, object, string, opaque, time
    class). Pure (NodeInfo only): the UI calls it to show or hide the tab."""
    if info.kind is NodeKind.BROKEN_LINK or info.object_kind is not NodeKind.DATASET:
        return None
    dti = info.dtype_info
    shape = info.shape
    if info.class_name == _CLASS_IMAGE:
        if shape is None:
            return MARKED_NULL_TEXT
        if not shape:
            return MARKED_SCALAR_TEXT
        if len(shape) not in (2, 3):
            return marked_rank_text(len(shape))
        if not _numeric(dti):
            return not_numeric_text(_value_word(info))
        if 0 in shape:
            return zero_size_text(shape)
        if len(shape) == 2:
            return ImageShape("gray", 0, 1, None, ())
        if shape[2] in _RGB_CHANNELS:
            if dti is not None and _uint8(dti):
                return ImageShape(_RGB_CHANNELS[shape[2]], 0, 1, 2, ())
            return ImageShape("stack", 0, 1, None, (2,))
        return ImageShape("stack", 1, 2, None, (0,))
    if shape is None or len(shape) < 2 or not _numeric(dti):
        return None
    ndim = len(shape)
    found: ImageShape | None = None
    if ndim == 2:
        if min(shape) >= IMAGE_MIN_SIDE:
            found = ImageShape("gray", 0, 1, None, ())
    elif ndim == 3 and shape[2] in _RGB_CHANNELS and dti is not None and _uint8(dti):
        found = ImageShape(_RGB_CHANNELS[shape[2]], 0, 1, 2, ())
    elif shape[-2] >= IMAGE_MIN_SIDE and shape[-1] >= IMAGE_MIN_SIDE:
        found = ImageShape("stack", ndim - 2, ndim - 1, None, tuple(range(ndim - 2)))
    if found is not None and 0 in shape:
        return zero_size_text(shape)
    return found


# ------------------------------------------------------------------------------ requests
@dataclass(frozen=True, slots=True)
class ImageRequest:
    """``ImagePort.open``: one plane of an image, with the overview's pixel cap (3.8)."""

    view: ViewKey
    gen: int
    file_id: int
    path: str
    shape: ImageShape
    index: tuple[int, ...]  #: one int per dimension (plane dims 0)
    part: Selector  #: complex part (Selector.ABS by default for complex)
    overview_max_pixels: int  #: from plot_buffers (3.8)
    allow_temporary_budget: int = 0

    def __post_init__(self) -> None:
        _view(self)
        _ints(self, "gen", "file_id", "allow_temporary_budget")
        _int(self, "overview_max_pixels", minimum=1)
        _index(self, "index")
        _part(self)


@dataclass(frozen=True, slots=True, eq=False)
class ImageOpened:
    """``job_image_open``'s result (3.3): what the image is, how its overview is built, and
    for the ``"constant"`` flow the complete overview and exact statistics."""

    view: ViewKey
    gen: int
    file_id: int
    path: str
    info: NodeInfo
    shape: ImageShape
    index: tuple[int, ...]
    part: Selector
    column: ColumnSpec
    axis: AxisSpec  #: readouts (plot_axes.value_text)
    rows: int
    cols: int
    channels: int  #: 0 for gray/stack
    factors: tuple[int, int]  #: (fr, fc) of the overview
    square: bool  #: the default display (aspect <= SQUARE_MAX_ASPECT)
    flow: ImageFlow
    decode_bytes: int  #: the whole plane, written tiles only
    tiles: PlaneTiles | None
    overview: NDArray[Any] | None  #: "constant": the complete overview (residuals of offset)
    offset: int | float  #: "constant": the fill value (0 when exact_in_float32); else 0
    stats: ColumnStats | None  #: "constant": exact
    warnings: tuple[str, ...]  #: VDS missing sources, conversion notes
    nbytes: int  #: all but the overview array (3.8)

    def __post_init__(self) -> None:
        _view(self)
        _ints(self, "gen", "file_id", "rows", "cols", "channels", "decode_bytes", "nbytes")
        _index(self, "index")
        _part(self)
        _factors(self, "factors")
        _bool(self, "square")
        _choice(self, "flow", _FLOWS)
        _image_array(self, "overview", optional=True)
        _offset_value(self, "offset")
        _tuple(self, "warnings")


@dataclass(frozen=True, slots=True)
class OverviewSpec:
    """``WOp.IMAGE_OVERVIEW``'s spec and ``job_image_overview``'s: build the overview of one
    plane at the factors ``(fr, fc)``."""

    view: ViewKey
    gen: int
    build_id: int
    path: str
    shape: ImageShape
    index: tuple[int, ...]
    part: Selector
    rows: int
    cols: int
    channels: int
    factors: tuple[int, int]
    partial_ms: float  #: OVERVIEW_PARTIAL_MS (tests pass 0)
    allow_temporary_budget: int = 0

    def __post_init__(self) -> None:
        _view(self)
        _ints(self, "gen", "build_id", "rows", "cols", "channels", "allow_temporary_budget")
        _index(self, "index")
        _part(self)
        _factors(self, "factors")
        if _float(self, "partial_ms") < 0:
            raise ValueError("OverviewSpec.partial_ms must not be negative")


@dataclass(frozen=True, slots=True, eq=False)
class OverviewPart:
    """Overview rows a finished band covers (3.3), with the statistics so far."""

    view: ViewKey
    gen: int
    build_id: int
    row0: int  #: first overview row of `values`
    values: NDArray[Any]  #: (n, overview cols) float32 residuals, or (n, cols, channels) uint8
    offset: int | float  #: the build's offset (3.3), the same in every part
    rows_done: int
    rows_total: int  #: data rows
    stats: ColumnStats  #: so far (exact=False)
    pid: int

    def __post_init__(self) -> None:
        _view(self)
        _ints(self, "gen", "build_id", "row0", "rows_done", "rows_total", "pid")
        _image_array(self, "values")
        _offset_value(self, "offset")


@dataclass(frozen=True, slots=True, eq=False)
class OverviewDone:
    """The end of a build: the rows not yet delivered and the exact statistics."""

    view: ViewKey
    gen: int
    build_id: int
    parts: tuple[OverviewPart, ...]  #: rows not yet delivered as partials
    stats: ColumnStats  #: exact
    rows_total: int
    elapsed_ms: float

    def __post_init__(self) -> None:
        _view(self)
        _ints(self, "gen", "build_id", "rows_total")
        _tuple(self, "parts")
        _float(self, "elapsed_ms")


@dataclass(frozen=True, slots=True)
class RegionRequest:
    """``ImagePort.request_region`` and ``WOp.IMAGE_REGION``'s spec: the block means of the
    data rows ``[r0, r1)`` and columns ``[c0, c1)`` (snapped to ``kr`` / ``kc``)."""

    view: ViewKey
    gen: int
    seq: int
    file_id: int
    path: str
    shape: ImageShape
    index: tuple[int, ...]
    part: Selector
    r0: int
    r1: int
    c0: int
    c1: int  #: data rows/cols, snapped to kr / kc
    kr: int
    kc: int
    offset: int | float | None  #: the image's known offset, None: the region fixes its own
    allow_temporary_budget: int = 0

    def __post_init__(self) -> None:
        _view(self)
        _ints(self, "gen", "seq", "file_id", "allow_temporary_budget")
        _index(self, "index")
        _part(self)
        _box(self)
        _offset_value(self, "offset", optional=True)


@dataclass(frozen=True, slots=True, eq=False)
class RegionPart:
    """``WOp.IMAGE_REGION`` progress (worker route) and ``ImageService.regionPart``: the
    finished output rows of one band of a region."""

    view: ViewKey
    gen: int
    seq: int
    row0: int  #: first output row of `values` within the region
    values: NDArray[Any]  #: (n, out cols) float32 residuals, or uint8 RGB
    offset: int | float

    def __post_init__(self) -> None:
        _view(self)
        _ints(self, "gen", "seq", "row0")
        _image_array(self, "values")
        _offset_value(self, "offset")


@dataclass(frozen=True, slots=True, eq=False)
class RegionResult:
    """A region's answer: its values on the I/O route, ``None`` when routed elsewhere and for
    the worker route (its :class:`RegionPart`\\ s carried the rows)."""

    view: ViewKey
    gen: int
    seq: int
    r0: int
    r1: int
    c0: int
    c1: int
    kr: int
    kc: int
    #: reduced_shape(...) float32 residuals (or uint8 RGB); None when routed, and for "worker"
    values: NDArray[Any] | None
    offset: int | float
    route: Literal["io", "worker", "overview"]  #: who answered; "overview": too large to read
    decode_bytes: int

    def __post_init__(self) -> None:
        _view(self)
        _ints(self, "gen", "seq", "decode_bytes")
        _box(self)
        _image_array(self, "values", optional=True)
        _offset_value(self, "offset")
        _choice(self, "route", _ROUTES)


@dataclass(frozen=True, slots=True)
class PixelRequest:
    """``job_image_pixel``: the stored value of one pixel (all its channels)."""

    view: ViewKey
    gen: int
    file_id: int
    path: str
    index: tuple[int, ...]  #: the full N-D index of the pixel (channel dim 0)
    channels: int
    part: Selector

    def __post_init__(self) -> None:
        _view(self)
        _ints(self, "gen", "file_id", "channels")
        _index(self, "index")
        _part(self)


@dataclass(frozen=True, slots=True, eq=False)
class PixelValue:
    """A pixel's stored value: a plain scalar, or a tuple of channel values."""

    view: ViewKey
    gen: int
    index: tuple[int, ...]
    value: object  #: the stored scalar (plain), or a tuple of channel values

    def __post_init__(self) -> None:
        _view(self)
        _int(self, "gen")
        _index(self, "index")


@dataclass(frozen=True, slots=True)
class ImageFailed:
    """What failed (open, overview build, region or pixel) and why."""

    view: ViewKey
    gen: int
    op: Literal["open", "overview", "region", "pixel"]
    error: ErrorInfo

    def __post_init__(self) -> None:
        _view(self)
        _int(self, "gen")
        _choice(self, "op", _OPS)
        if not isinstance(self.error, ErrorInfo):
            raise TypeError(f"ImageFailed.error must be an ErrorInfo, not {self.error!r}")


@dataclass(frozen=True, slots=True, eq=False)
class ImageUpdate:
    """``ImageService.updated``: a partial or the end of a build, with its phase."""

    view: ViewKey
    gen: int
    build_id: int
    part: OverviewPart | None
    done: OverviewDone | None
    phase: ImagePhase
    restarted: bool = False

    def __post_init__(self) -> None:
        _view(self)
        _ints(self, "gen", "build_id")
        _choice(self, "phase", _PHASES)
        _bool(self, "restarted")
