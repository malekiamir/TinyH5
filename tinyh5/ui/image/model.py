"""The records the Image tab's widgets and its controller share (Milestone 5a contract 4.4.1).

No pyqtgraph and no Qt (rule 48): ``canvas.py`` (pyqtgraph), ``controller.py``, ``controls.py``
and ``panel.py`` all name these records.

* :class:`ViewRect`: the visible part of an image in data coordinates (floats; rows grow
  downwards, row 0 at the top).
* :class:`ImageLayer`: one drawn layer (the overview or a detail region): its values (``float32``
  *residuals* of the layer's ``offset``, or ``uint8`` RGB/RGBA), the ``uint8`` colormap indices
  the canvas draws, where its first pixel lies and how many data pixels one layer pixel covers.
  :meth:`ImageLayer.value_at` adds the offset back in Python arithmetic, so int64 nanosecond
  times and uint64 near 2**64 read back exactly where the residual is a whole number.
* :class:`ImageLevels`: contrast levels as residuals of a ``base`` (the offset of the first layer
  the image received), so no level is a float64 near 1.7e18 that cannot tell neighbouring
  values apart; :meth:`ImageLevels.for_layer` gives the levels of any layer's offset.
* :class:`ImageViewState` and :class:`ImageState`: what the Image tab remembers per dataset for
  the session (an LRU of :data:`IMAGE_STATE_ENTRIES`, charged in ``decoded_strings``).
* :func:`readout_text`, :func:`selected_readout_text` and :data:`READOUT_IDLE`: the readout
  strings of 5.1, every value written through ``plot_axes.value_text`` with the grid's
  ``NumberFormat`` (rule 59).
* :func:`default_colormap`: Gray for ``CLASS="IMAGE"`` and uint8/uint16 data, else the setting
  (7 #4).

Additions to contract 4.4.1 (used by the canvas, the controller or the tests):
:data:`COLORMAP_NAMES`, :data:`CONTRAST_MODES`, :data:`READOUT_IDLE`,
:data:`SELECTED_PREFIX`, :data:`IMAGE_STATE_ENTRIES`, :data:`IMAGE_STATE_ENTRY_MAX`,
:func:`selected_readout_text`, :func:`level_text`, :meth:`ImageLevels.absolute`,
:meth:`ImageState.drop_file`, ``ImageLayer.shape`` / ``data_rows`` / ``data_cols``.

Thread: any for the records and functions; :class:`ImageState` is used by the UI thread only.
"""

from __future__ import annotations

import collections
import dataclasses
import math
import operator
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Final, Literal, get_args

import numpy as np
from numpy.typing import NDArray

from tinyh5.core.budget import DECODED_STRINGS, BudgetLease, MemoryBudget
from tinyh5.core.decimate import Selector
from tinyh5.core.errors import BudgetExceededError
from tinyh5.core.nodeinfo import NodeInfo
from tinyh5.core.util import KiB, measure_graph_bytes
from tinyh5.services.cells import NumberFormat
from tinyh5.services.image_types import ImageShape
from tinyh5.services.plot_axes import AxisSpec, value_text

__all__ = [
    "COLORMAP_NAMES",
    "COLORMAP_TEXTS",
    "CONTRAST_MODES",
    "CONTRAST_TEXTS",
    "IMAGE_STATE_ENTRIES",
    "IMAGE_STATE_ENTRY_MAX",
    "READOUT_IDLE",
    "SELECTED_PREFIX",
    "ColormapName",
    "ContrastMode",
    "ImageLayer",
    "ImageLevels",
    "ImageState",
    "ImageViewState",
    "ViewRect",
    "default_colormap",
    "level_text",
    "readout_text",
    "selected_readout_text",
]

type ContrastMode = Literal["auto", "minmax", "visible", "custom"]
type ColormapName = Literal["viridis", "magma", "gray", "diverging"]
type StateKey = tuple[int, int, str]

#: The colormap names in menu order (``settings.ImageColormap`` stores the same names).
COLORMAP_NAMES: Final[tuple[ColormapName, ...]] = get_args(ColormapName.__value__)
#: The contrast modes in menu order.
CONTRAST_MODES: Final[tuple[ContrastMode, ...]] = get_args(ContrastMode.__value__)
COLORMAP_TEXTS: Final = {
    "viridis": "Viridis",
    "magma": "Magma",
    "gray": "Gray",
    "diverging": "Blue–White–Red",
}
CONTRAST_TEXTS: Final = {
    "auto": "Auto (1–99 %)",
    "minmax": "Min to Max",
    "visible": "Visible Area",
    "custom": "Custom",
}
#: The readout while no pixel is pointed at (5.1).
READOUT_IDLE: Final = "Point at a pixel to read its value; click to select it."
#: The selected pixel's readout starts with this (5.1).
SELECTED_PREFIX: Final = "Selected: "
#: Datasets whose Image tab state the session keeps (3.8).
IMAGE_STATE_ENTRIES: Final = 32
#: Bytes one entry may be charged (``measure_graph_bytes``, 3.8).
IMAGE_STATE_ENTRY_MAX: Final = 4 * KiB

_RGB_CHANNELS: Final = frozenset({3, 4})
_GRAY_CLASSES: Final = frozenset({"IMAGE"})
_INTEGER_AXES: Final = frozenset({"row", "integer", "bool", "enum"})
#: Value kinds whose block means are written as plain numbers (a mean is no label or flag).
_LABEL_AXES: Final = frozenset({"bool", "enum"})
_PLAIN_NUMBER: Final = AxisSpec("number", "")


# =============================================================================================
# small conversions
# =============================================================================================
def _python_number(value: object, name: str) -> int | float:
    """``value`` as a Python int (bool, integers, NumPy integers) or a finite Python float."""
    if isinstance(value, (bool, np.bool_)):
        return int(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if not math.isfinite(number):
            raise ValueError(f"{name} must be finite, not {number!r}")
        return number
    raise TypeError(f"{name} must be a number, not {type(value).__name__}")


def _finite_float(value: object, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise TypeError(f"{name} must be a number, not {type(value).__name__}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, not {number!r}")
    return number


def _exact_sum(a: int | float, b: int | float) -> int | float:
    """``a + b``: exact for two ints; the correctly rounded float otherwise (an int above
    2**53 plus a fraction keeps every digit float64 can hold)."""
    if isinstance(a, int) and isinstance(b, int):
        return a + b
    if isinstance(a, float) and isinstance(b, float):
        return a + b
    if not (math.isfinite(float(a)) and math.isfinite(float(b))):
        return float(a) + float(b)
    return float(Fraction(a) + Fraction(b))


def _exact_difference(a: int | float, b: int | float) -> float:
    """``float(a - b)`` correctly rounded (ints and floats mixed)."""
    if isinstance(a, int) and isinstance(b, int):
        return float(a - b)
    return float(Fraction(a) - Fraction(b))


# =============================================================================================
# ViewRect
# =============================================================================================
@dataclass(frozen=True, slots=True)
class ViewRect:
    """The visible part of an image in data coordinates: rows ``r0..r1`` (row 0 at the top)
    and columns ``c0..c1``, as finite floats, low end first (a reversed pair is swapped)."""

    r0: float
    r1: float
    c0: float
    c1: float

    def __post_init__(self) -> None:
        r0, r1 = (_finite_float(getattr(self, n), f"ViewRect.{n}") for n in ("r0", "r1"))
        c0, c1 = (_finite_float(getattr(self, n), f"ViewRect.{n}") for n in ("c0", "c1"))
        if r1 < r0:
            r0, r1 = r1, r0
        if c1 < c0:
            c0, c1 = c1, c0
        object.__setattr__(self, "r0", r0)
        object.__setattr__(self, "r1", r1)
        object.__setattr__(self, "c0", c0)
        object.__setattr__(self, "c1", c1)

    @property
    def height(self) -> float:
        """Rows spanned (``r1 - r0``)."""
        return self.r1 - self.r0

    @property
    def width(self) -> float:
        """Columns spanned (``c1 - c0``)."""
        return self.c1 - self.c0


# =============================================================================================
# ImageLayer
# =============================================================================================
@dataclass(eq=False)
class ImageLayer:
    """One drawn layer: ``values[i, j]`` is the mean of the data pixels
    ``[r0 + i*kr, r0 + (i+1)*kr) × [c0 + j*kc, c0 + (j+1)*kc)`` (clipped to the image), as a
    ``float32`` residual of ``offset`` (gray and stack images) or ``uint8`` channels (RGB/RGBA,
    ``rgb=True``, no offset). ``index`` holds the colormap indices the canvas draws for a gray
    layer (``uint8``, the shape of ``values``; ``None`` until mapped); RGB layers are drawn
    from ``values`` and have no index. The controller may fill ``index`` in place (sliced
    mapping) and hand the layer to the canvas again. Positions are Python ints."""

    values: NDArray[Any]
    index: NDArray[np.uint8] | None
    r0: int
    c0: int
    kr: int
    kc: int
    offset: int | float
    rgb: bool

    def __post_init__(self) -> None:
        for name in ("r0", "c0"):
            value = operator.index(getattr(self, name))
            if value < 0:
                raise ValueError(f"ImageLayer.{name} must not be negative, not {value}")
            setattr(self, name, value)
        for name in ("kr", "kc"):
            value = operator.index(getattr(self, name))
            if value < 1:
                raise ValueError(f"ImageLayer.{name} must be at least 1, not {value}")
            setattr(self, name, value)
        self.rgb = bool(self.rgb)
        values = self.values
        if not isinstance(values, np.ndarray):
            raise TypeError("ImageLayer.values must be a NumPy array")
        if self.rgb:
            if values.dtype != np.uint8 or values.ndim != 3 or values.shape[2] not in _RGB_CHANNELS:
                raise ValueError("an RGB layer holds uint8 values of shape (rows, cols, 3 or 4)")
            if self.index is not None:
                raise ValueError("an RGB layer has no colormap index")
            self.offset = 0
        else:
            if values.ndim != 2 or values.dtype.kind != "f":
                raise ValueError("a gray layer holds 2-D float residuals")
            self.offset = _python_number(self.offset, "ImageLayer.offset")
        index: object = self.index
        if index is not None and (
            not isinstance(index, np.ndarray)
            or index.dtype != np.uint8
            or index.shape != values.shape[:2]
        ):
            raise ValueError("ImageLayer.index must be uint8 of the shape of its values")

    @property
    def shape(self) -> tuple[int, int]:
        """``(layer rows, layer columns)``."""
        return int(self.values.shape[0]), int(self.values.shape[1])

    def data_rows(self) -> tuple[int, int]:
        """The data rows ``[start, stop)`` the layer covers (its last pixel row may reach past
        the image's last row: the canvas clips it there)."""
        return self.r0, self.r0 + self.shape[0] * self.kr

    def data_cols(self) -> tuple[int, int]:
        """The data columns ``[start, stop)`` the layer covers."""
        return self.c0, self.c0 + self.shape[1] * self.kc

    def covers(self, row: int, col: int) -> bool:
        """The layer holds a pixel for data pixel ``(row, col)``."""
        r0, r1 = self.data_rows()
        c0, c1 = self.data_cols()
        return r0 <= row < r1 and c0 <= col < c1

    def value_at(self, row: int, col: int) -> object:
        """The value drawn for data pixel ``(row, col)``: ``offset + residual`` in Python
        arithmetic (an int when the offset is an int and the residual a whole number, so
        int64 and uint64 values come back exactly; else a float, NaN where the block holds no
        finite value), or a tuple of channel ints for RGB/RGBA. ``IndexError`` when
        :meth:`covers` is False."""
        row, col = operator.index(row), operator.index(col)
        if not self.covers(row, col):
            raise IndexError(f"pixel ({row}, {col}) is outside this layer")
        i = (row - self.r0) // self.kr
        j = (col - self.c0) // self.kc
        if self.rgb:
            return tuple(int(v) for v in self.values[i, j])
        residual = float(self.values[i, j])
        if not math.isfinite(residual):
            return residual
        offset = self.offset
        if isinstance(offset, int) and residual.is_integer():
            return offset + int(residual)
        return _exact_sum(offset, residual)


# =============================================================================================
# ImageLevels
# =============================================================================================
@dataclass(frozen=True, slots=True)
class ImageLevels:
    """Contrast levels ``base + lo`` .. ``base + hi``: ``lo`` and ``hi`` are residuals of
    ``base`` (the offset of the first layer the image received), so levels near 1.7e18 keep
    the precision of the residuals. ``lo == hi`` is allowed (every finite value maps to the
    middle of the colormap)."""

    base: int | float
    lo: float
    hi: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "base", _python_number(self.base, "ImageLevels.base"))
        lo = _finite_float(self.lo, "ImageLevels.lo")
        hi = _finite_float(self.hi, "ImageLevels.hi")
        if hi < lo:
            raise ValueError(f"ImageLevels.lo ({lo!r}) must not be above hi ({hi!r})")
        object.__setattr__(self, "lo", lo)
        object.__setattr__(self, "hi", hi)

    @classmethod
    def absolute(cls, base: int | float, low: int | float, high: int | float) -> ImageLevels:
        """Levels for the absolute values ``low`` .. ``high`` (Custom, Min to Max): each minus
        ``base``, computed exactly and rounded once."""
        b = _python_number(base, "base")
        lo = _exact_difference(_python_number(low, "low"), b)
        hi = _exact_difference(_python_number(high, "high"), b)
        return cls(b, lo, hi)

    def for_layer(self, offset: int | float) -> tuple[float, float]:
        """The levels as residuals of a layer of ``offset``: ``lo`` and ``hi`` plus
        ``float(base - offset)`` (exact difference, rounded once)."""
        shift = _exact_difference(self.base, _python_number(offset, "offset"))
        return self.lo + shift, self.hi + shift

    def texts(self, axis: AxisSpec, fmt: NumberFormat) -> tuple[str, str]:
        """The low and high level as the colour bar writes them: ``base + lo`` and
        ``base + hi`` through ``plot_axes.value_text`` (integer kinds: ``base + round(lo)``)."""
        return level_text(self.base, self.lo, axis, fmt), level_text(self.base, self.hi, axis, fmt)


def _integer_axis(axis: AxisSpec) -> bool:
    """The axis' values are whole numbers (integer, bool, enum and bitfield columns and
    integer-coded times)."""
    spec = axis.column
    rd = None if spec is None else spec.dtype.read_dtype
    if spec is not None and rd is not None and spec.kind != "complex":
        return rd.kind in "iub"
    return axis.kind in _INTEGER_AXES


def level_text(base: int | float, delta: float, axis: AxisSpec, fmt: NumberFormat) -> str:
    """The text of the level ``base + delta`` in the axis' kind (integer kinds:
    ``base + round(delta)``)."""
    if _integer_axis(axis):
        whole = round(delta)
        value: object = base + whole if isinstance(base, int) else round(_exact_sum(base, delta))
        return _value_text(value, axis, fmt, exact=True)
    return _value_text(_exact_sum(base, delta), axis, fmt, exact=True)


# =============================================================================================
# readout texts (5.1)
# =============================================================================================
def _column_scalar(value: int, axis: AxisSpec) -> object:
    """An integer as a scalar of the column's integer read dtype when it fits (the grid's
    text, and 64-bit bitfields need it), else the Python int."""
    spec = axis.column
    rd = None if spec is None else spec.dtype.read_dtype
    if rd is not None and rd.kind in "iu" and spec is not None and spec.kind != "complex":
        info = np.iinfo(rd)
        if int(info.min) <= value <= int(info.max):
            return rd.type(value)
    return value


def _value_text(value: object, axis: AxisSpec, fmt: NumberFormat, *, exact: bool) -> str:
    """One value through ``plot_axes.value_text``, normalised to the column's kind: whole
    numbers of integer columns as the column's dtype, floats as float64 (``value_text``
    casts them back to float32 where that is exact), non-finite values as "NaN"/"Inf", and
    block means of bool and enum columns as plain numbers."""
    with np.errstate(all="ignore"):
        if isinstance(value, (bool, np.bool_)):
            value = int(value)
        if isinstance(value, (float, np.floating)) and not math.isfinite(float(value)):
            return value_text(np.float64(value), _PLAIN_NUMBER, fmt)
        integer = _integer_axis(axis)
        if not exact and axis.kind in _LABEL_AXES:
            return value_text(np.float64(float(value)), _PLAIN_NUMBER, fmt)  # type: ignore[arg-type]
        if isinstance(value, (int, np.integer)):
            whole = int(value)
            if integer:
                return value_text(_column_scalar(whole, axis), axis, fmt)
            return value_text(np.float64(whole), axis, fmt)
        if isinstance(value, (float, np.floating)):
            number = float(value)
            if integer and number.is_integer() and abs(number) < 2.0**63:
                return value_text(_column_scalar(int(number), axis), axis, fmt)
            return value_text(np.float64(number), axis, fmt)
        return value_text(value, axis, fmt)


def _rgb_text(value: object) -> str:
    if not isinstance(value, (tuple, list)) or len(value) not in _RGB_CHANNELS:
        raise ValueError(f"an RGB readout needs 3 or 4 channel values, not {value!r}")
    names = ("R", "G", "B", "A")
    return " · ".join(f"{names[k]} {int(v)}" for k, v in enumerate(value))


def readout_text(
    row: int,
    col: int,
    value: object,
    *,
    exact: bool,
    kr: int,
    kc: int,
    axis: AxisSpec,
    fmt: NumberFormat,
    rgb: bool,
) -> str:
    """The readout of 5.1 for data pixel ``(row, col)``: "Row {r:,} · Column {c:,} · {value}"
    when ``exact``, else "Row … · Column … · ≈ {value} (mean of {kr:,} × {kc:,} pixels)" (the
    suffix only when a layer pixel covers more than one data pixel); RGB values (a tuple) as
    "R {r} · G {g} · B {b}" (+ " · A {a}"). Values go through ``plot_axes.value_text`` in
    number format ``fmt`` (rule 59)."""
    row, col = operator.index(row), operator.index(col)
    kr, kc = operator.index(kr), operator.index(kc)
    head = f"Row {row:,} · Column {col:,} · "
    body = _rgb_text(value) if rgb else _value_text(value, axis, fmt, exact=exact)
    if exact:
        return head + body
    suffix = f" (mean of {kr:,} × {kc:,} pixels)" if kr * kc > 1 else ""
    return f"{head}≈ {body}{suffix}"


def selected_readout_text(
    row: int, col: int, value: object, *, axis: AxisSpec, fmt: NumberFormat, rgb: bool
) -> str:
    """The readout of a selected pixel (5.1): "Selected: Row {r:,} · Column {c:,} · {value}"
    with its stored value (``PixelValue.value``; a tuple of channels for RGB)."""
    return SELECTED_PREFIX + readout_text(
        row, col, value, exact=True, kr=1, kc=1, axis=axis, fmt=fmt, rgb=rgb
    )


# =============================================================================================
# per-dataset state
# =============================================================================================
@dataclass
class ImageViewState:
    """What the Image tab keeps per dataset for the session: colormap, contrast mode and
    levels, the visible rectangle, the plane index (stacks), the complex part, the colour bar
    and the square-pixels choice (``None``: the image's default, ``ImageOpened.square``)."""

    colormap: ColormapName
    contrast: ContrastMode
    levels: ImageLevels | None
    rect: ViewRect | None
    index: tuple[int, ...] | None
    part: Selector
    colorbar: bool
    square: bool | None

    def __post_init__(self) -> None:
        if self.colormap not in COLORMAP_NAMES:
            raise ValueError(f"unknown colormap {self.colormap!r}")
        if self.contrast not in CONTRAST_MODES:
            raise ValueError(f"unknown contrast mode {self.contrast!r}")
        if self.levels is not None and not isinstance(self.levels, ImageLevels):
            raise TypeError("ImageViewState.levels must be ImageLevels or None")
        if self.rect is not None and not isinstance(self.rect, ViewRect):
            raise TypeError("ImageViewState.rect must be a ViewRect or None")
        if self.index is not None:
            self.index = tuple(operator.index(i) for i in self.index)
        self.part = Selector(self.part)
        self.colorbar = bool(self.colorbar)
        if self.square is not None:
            self.square = bool(self.square)


class ImageState:
    """The session's per-dataset Image tab states: an LRU of at most ``limit``
    :class:`ImageViewState`\\ s keyed ``(file id, file generation, path)``, each charged
    ``measure_graph_bytes`` in ``decoded_strings`` without borrowing (3.8). A refused charge
    evicts the oldest entries first; a state still refused, or above
    :data:`IMAGE_STATE_ENTRY_MAX`, is not kept (the image then opens with its defaults). States
    are copied in and out, so a caller's later changes never reach the saved one. UI thread."""

    def __init__(self, budget: MemoryBudget, limit: int = IMAGE_STATE_ENTRIES) -> None:
        self._budget = budget
        self._limit = max(1, operator.index(limit))
        self._entries: collections.OrderedDict[StateKey, tuple[ImageViewState, BudgetLease]] = (
            collections.OrderedDict()
        )

    @staticmethod
    def _key(key: StateKey) -> StateKey:
        file_id, gen, path = key
        return operator.index(file_id), operator.index(gen), str(path)

    def get(self, key: StateKey) -> ImageViewState | None:
        """A copy of the state saved for ``key`` (marked as recently used), or ``None``."""
        k = self._key(key)
        entry = self._entries.get(k)
        if entry is None:
            return None
        self._entries.move_to_end(k)
        return dataclasses.replace(entry[0])

    def put(self, key: StateKey, state: ImageViewState) -> None:
        """Save a copy of ``state`` for ``key``, replacing what was saved for it."""
        k = self._key(key)
        self._drop(k)
        saved = dataclasses.replace(state)
        nbytes = measure_graph_bytes(saved)
        if nbytes > IMAGE_STATE_ENTRY_MAX:
            return
        while True:
            try:
                lease = self._budget.reserve(DECODED_STRINGS, nbytes)
            except BudgetExceededError:
                if not self._entries:
                    return  # the account is full of other holders: not kept
                self._pop_oldest()
                continue
            break
        self._entries[k] = (saved, lease)
        while len(self._entries) > self._limit:
            self._pop_oldest()

    def drop_file(self, file_id: int) -> None:
        """Forget every state of a file (closed, refreshed or changed on disk)."""
        fid = operator.index(file_id)
        for k in [k for k in self._entries if k[0] == fid]:
            self._drop(k)

    def release(self) -> None:
        """Forget everything and return the charge."""
        while self._entries:
            self._pop_oldest()

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, key: object) -> bool:
        return key in self._entries

    def keys(self) -> list[StateKey]:
        """The saved keys, least recently used first."""
        return list(self._entries)

    @property
    def nbytes(self) -> int:
        """Bytes charged for the saved states."""
        return sum(lease.nbytes for _, lease in self._entries.values())

    def _drop(self, key: StateKey) -> None:
        entry = self._entries.pop(key, None)
        if entry is not None:
            entry[1].release()

    def _pop_oldest(self) -> None:
        _key, (_state, lease) = self._entries.popitem(last=False)
        lease.release()


# =============================================================================================
# default colormap (7 #4)
# =============================================================================================
def _plain_unsigned(info: NodeInfo, sizes: tuple[int, ...]) -> bool:
    dti = info.dtype_info
    if dti is None or dti.unsupported_reason is not None:
        return False
    rd = dti.read_dtype
    return (
        dti.hdf5_class == "integer"
        and not (dti.is_enum or dti.is_bool or dti.is_bitfield)
        and rd is not None
        and rd.kind == "u"
        and rd.itemsize in sizes
    )


def default_colormap(info: NodeInfo, shape: ImageShape, preferred: ColormapName) -> ColormapName:
    """The colormap an image opens with when the session has no state for it: Gray for
    ``CLASS="IMAGE"`` and for uint8/uint16 data (photographs, detector frames), else
    ``preferred`` (the ``image/colormap`` setting). RGB/RGBA images draw their own colours and
    keep ``preferred``."""
    if preferred not in COLORMAP_NAMES:
        raise ValueError(f"unknown colormap {preferred!r}")
    if shape.kind in ("rgb", "rgba"):
        return preferred
    if info.class_name in _GRAY_CLASSES or _plain_unsigned(info, (1, 2)):
        return "gray"
    return preferred
