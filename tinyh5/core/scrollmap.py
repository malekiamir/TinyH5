"""64-bit logical scrolling with exact integer arithmetic (pure Python: no NumPy, no h5py, no Qt).

Positions are Python ints in *content pixels*: item ``i`` (a row; for columns, one content pixel
with ``item_px = 1``) starts at ``i * item_px``. A view of ``view_px`` pixels over ``count`` items
scrolls over ``0 .. max_offset`` with ``max_offset = max(0, count * item_px - view_px)``; at
``max_offset`` the last item is fully visible at the bottom. Nothing here is a float except
:func:`offset_to_thumb` (a paint coordinate), so 10**10 and 2**63 - 1 rows stay exact: a double
cannot hold ``offset + 24`` near 2**63 * 24 [GR2][TS1]. Every function is O(1).

Thumb and offset: the thumb's top edge moves over ``0 .. travel`` pixels (``travel`` = groove
length - thumb length). :func:`thumb_to_offset` rounds to the nearest content pixel and
:func:`snap_to_row` then to the nearest item start, never beyond ``max_offset``; ``travel``
itself maps to ``max_offset`` exactly (:func:`drag_to`). A scroll bar calls :func:`drag_to` only
on motion, so a press on the thumb moves nothing, and an offset never feeds back from the thumb
position (contract rule 0.12).

Wheel: pixel deltas (trackpads) scroll by exact pixels; angle deltas (1/8 degree, 120 per
notch) scroll ``lines`` items per notch with the fraction kept as an exact integer remainder,
reset when the direction changes and capped at one page per event, as
``QAbstractSlider::scrollByDelta`` does (``qabstractslider.cpp:686-700``) [GR3].

Thread: none of this touches Qt or I/O; the grid calls it on the UI thread.
"""

from __future__ import annotations

import math
import operator
from dataclasses import dataclass
from typing import Final, Literal

__all__ = [
    "ANGLE_PER_NOTCH",
    "MIN_THUMB_PX",
    "Axis",
    "NavKey",
    "Wheel",
    "device_step",
    "div_round",
    "div_trunc",
    "drag_to",
    "key_step",
    "offset_to_thumb",
    "offset_to_thumb_px",
    "snap_to_row",
    "thumb_length",
    "thumb_to_offset",
    "thumb_travel",
]

#: Smallest thumb length in pixels: proportional thumbs of 10**10 rows would be 0 px.
MIN_THUMB_PX: Final = 24
#: ``QWheelEvent.angleDelta()`` units of one mouse-wheel notch (15 degrees x 8).
ANGLE_PER_NOTCH: Final = 120
#: Largest fractional-DPR multiplier :func:`device_step` tries.
_MAX_DEVICE_STEP: Final = 8
#: Tolerance of :func:`device_step` for a product that is a whole device pixel.
_DPR_EPS: Final = 1e-9


def div_round(a: int, b: int) -> int:
    """``round(a / b)`` with halves away from zero, exact for ints of any size (``b > 0``)."""
    if b <= 0:
        raise ValueError(f"the divisor must be positive, got {b}")
    q, r = divmod(abs(a), b)
    if 2 * r >= b:
        q += 1
    return q if a >= 0 else -q


def div_trunc(a: int, b: int) -> int:
    """``a / b`` truncated toward zero (C semantics), exact for ints of any size (``b != 0``)."""
    if b == 0:
        raise ZeroDivisionError("division by zero")
    q = abs(a) // abs(b)
    return q if (a >= 0) == (b > 0) else -q


@dataclass(slots=True)
class Axis:
    """One scroll axis of uniform items: rows, or columns measured in content pixels
    (``item_px = 1``). Every value is a Python int (rule 0.12)."""

    count: int  #: items, 0 .. 2**63 - 1
    item_px: int  #: pixels per item, > 0
    view_px: int  #: visible pixels along the axis, >= 0
    offset: int = 0  #: first visible content pixel, 0 .. max_offset

    def __post_init__(self) -> None:
        self.count = operator.index(self.count)
        self.item_px = operator.index(self.item_px)
        self.view_px = operator.index(self.view_px)
        if self.count < 0:
            raise ValueError(f"count must be >= 0, got {self.count}")
        if self.item_px <= 0:
            raise ValueError(f"item_px must be > 0, got {self.item_px}")
        if self.view_px < 0:
            raise ValueError(f"view_px must be >= 0, got {self.view_px}")
        self.offset = self.clamp(operator.index(self.offset))

    @property
    def content_px(self) -> int:
        """``count * item_px``: the length of the content."""
        return self.count * self.item_px

    @property
    def max_offset(self) -> int:
        """Largest offset: the last item fully visible at the end of the view."""
        return max(0, self.content_px - self.view_px)

    @property
    def page_items(self) -> int:
        """Whole items per page (at least 1): the PageUp/PageDown and wheel-cap step."""
        return max(1, self.view_px // self.item_px)

    @property
    def first_item(self) -> int:
        """The item under the first visible pixel."""
        return self.offset // self.item_px

    @property
    def first_item_shift(self) -> int:
        """Pixels of the first item hidden before the view (``0 .. item_px - 1``)."""
        return self.offset % self.item_px

    def clamp(self, off: int) -> int:
        """``off`` limited to ``0 .. max_offset``."""
        return min(max(operator.index(off), 0), self.max_offset)

    def set_offset(self, off: int) -> int:
        """Scroll to ``off`` (clamped); returns the new offset."""
        self.offset = self.clamp(off)
        return self.offset

    def resize(self, *, count: int | None = None, view_px: int | None = None) -> int:
        """New item count and/or view length; the offset is re-clamped and returned."""
        if count is not None:
            count = operator.index(count)
            if count < 0:
                raise ValueError(f"count must be >= 0, got {count}")
            self.count = count
        if view_px is not None:
            view_px = operator.index(view_px)
            if view_px < 0:
                raise ValueError(f"view_px must be >= 0, got {view_px}")
            self.view_px = view_px
        return self.set_offset(self.offset)

    def visible_range(self) -> tuple[int, int]:
        """``[first, stop)`` of the items with at least one visible pixel."""
        if self.count == 0 or self.view_px <= 0:
            return (0, 0)
        first = self.offset // self.item_px
        stop = -(-(self.offset + self.view_px) // self.item_px)
        return (min(first, self.count), min(stop, self.count))

    def item_at(self, pos_px: int) -> int | None:
        """The item under view pixel ``pos_px`` (``0 .. view_px - 1``), ``None`` outside the
        view or past the last item."""
        if pos_px < 0 or pos_px >= self.view_px:
            return None
        i = (self.offset + pos_px) // self.item_px
        return i if 0 <= i < self.count else None

    def ensure_visible(self, item: int) -> int:
        """The smallest scroll that shows ``item`` fully (its start when the view is shorter
        than one item); returns the offset. ``item`` is clamped to the axis."""
        if self.count == 0:
            return self.offset
        item = min(max(operator.index(item), 0), self.count - 1)
        top = item * self.item_px
        bottom = top + self.item_px
        if top < self.offset:
            return self.set_offset(top)
        if bottom > self.offset + self.view_px:
            return self.set_offset(min(top, bottom - self.view_px))
        return self.offset

    def scroll_to_item(self, item: int, where: Literal["top", "center"] = "top") -> int:
        """Go to an item: put its start at the top (or the item in the centre) of the view,
        as far as the ends allow; returns the offset. ``item`` is clamped to the axis."""
        if self.count == 0:
            return self.set_offset(0)
        item = min(max(operator.index(item), 0), self.count - 1)
        top = item * self.item_px
        if where == "center":
            top -= max(0, self.view_px - self.item_px) // 2
        elif where != "top":
            raise ValueError(f"where must be 'top' or 'center', got {where!r}")
        return self.set_offset(top)


# ------------------------------------------------------------------------------ thumb geometry
def thumb_length(groove_px: int, axis: Axis, min_thumb: int = MIN_THUMB_PX) -> int:
    """Proportional thumb length: at least ``min_thumb``, at most the groove; the whole groove
    when everything is visible."""
    if groove_px <= 0:
        return max(0, groove_px)
    if axis.content_px <= axis.view_px:
        return groove_px
    proportional = groove_px * axis.view_px // axis.content_px
    return min(groove_px, max(min_thumb, proportional))


def thumb_travel(groove_px: int, axis: Axis, min_thumb: int = MIN_THUMB_PX) -> int:
    """Pixels the thumb's top edge can move: ``groove - thumb`` (0 when nothing scrolls)."""
    return max(0, groove_px - thumb_length(groove_px, axis, min_thumb))


def thumb_to_offset(pos: int, travel: int, axis: Axis) -> int:
    """Thumb top at ``pos`` (clamped to ``0 .. travel``): the nearest content pixel."""
    if travel <= 0:
        return 0
    pos = min(max(operator.index(pos), 0), travel)
    return div_round(pos * axis.max_offset, travel)


def snap_to_row(off: int, axis: Axis) -> int:
    """The nearest item start, clamped to ``max_offset`` (so the end stays bottom-aligned)."""
    return axis.clamp(div_round(operator.index(off), axis.item_px) * axis.item_px)


def drag_to(pos: int, travel: int, axis: Axis) -> int:
    """The thumb was dragged to ``pos``: jump to the nearest item (sets and returns the offset).

    ``pos >= travel`` is the end of the data exactly (the last item fully visible); ``pos <= 0``
    is offset 0. With no travel (the groove is no longer than the thumb) nothing moves.
    """
    if travel <= 0:
        return axis.offset
    if pos >= travel:
        return axis.set_offset(axis.max_offset)
    return axis.set_offset(snap_to_row(thumb_to_offset(pos, travel, axis), axis))


def offset_to_thumb(axis: Axis, travel: int) -> float:
    """Thumb top for painting (a float rounded once: ``int / int`` is correctly rounded)."""
    mo = axis.max_offset
    if mo == 0 or travel <= 0:
        return 0.0
    return axis.offset * travel / mo


def offset_to_thumb_px(axis: Axis, travel: int) -> int:
    """The nearest whole thumb pixel of the offset (the inverse of :func:`thumb_to_offset`)."""
    mo = axis.max_offset
    if mo == 0 or travel <= 0:
        return 0
    return div_round(axis.offset * travel, mo)


# ------------------------------------------------------------------------------ wheel
@dataclass(slots=True)
class Wheel:
    """Turns ``QWheelEvent`` deltas into exact offsets for one axis (one instance per axis).

    ``pixel`` is ``pixelDelta()`` along the axis (0 when the platform sends none) and ``angle``
    is ``angleDelta()``; Qt's sign: a positive delta moves the content down, so the offset
    decreases.
    """

    lines: int = 3  #: ``QApplication.wheelScrollLines()`` (3 on cocoa [GR3])
    acc: int = 0  #: angle units x items not yet turned into items (exact remainder)

    def apply(self, axis: Axis, pixel: int, angle: int, *, page: bool = False) -> int:
        """Scroll ``axis`` for one wheel event; returns the new offset.

        A non-zero ``pixel`` scrolls exactly that many pixels (a sub-item shift is kept) and
        clears the remainder. Otherwise ``angle * lines`` (``angle * page_items`` with
        ``page=True``, Ctrl+wheel) is added to the remainder, which is reset when the direction
        changes; whole items (``div_trunc(acc, 120)``) are scrolled, at most one page per event
        (the part the cap cuts off is dropped), and the remainder is cleared when an end of the
        axis stops the scroll. Item steps keep an existing sub-item shift, so mixing a trackpad
        and a mouse never moves by a fraction of an item.
        """
        pixel = operator.index(pixel)
        angle = operator.index(angle)
        if pixel != 0:
            self.acc = 0
            return axis.set_offset(axis.offset - pixel)
        if angle == 0:
            return axis.offset
        per_notch = axis.page_items if page else self.lines
        units = angle * per_notch
        if units == 0:
            return axis.offset
        if self.acc != 0 and (self.acc > 0) != (units > 0):
            self.acc = 0
        self.acc += units
        items = div_trunc(self.acc, ANGLE_PER_NOTCH)
        cap = axis.page_items
        items = max(-cap, min(cap, items))
        self.acc -= items * ANGLE_PER_NOTCH
        if abs(self.acc) >= ANGLE_PER_NOTCH:
            self.acc = 0
        if items == 0:
            return axis.offset
        wanted = axis.offset - items * axis.item_px
        after = axis.set_offset(wanted)
        if after != wanted:
            self.acc = 0
        return after

    def reset(self) -> None:
        """Forget the remainder (a jump, a new dataset)."""
        self.acc = 0


# ------------------------------------------------------------------------------ keyboard
type NavKey = Literal["up", "down", "pageup", "pagedown", "home", "end"]


def key_step(axis: Axis, current: int, key: NavKey) -> int:
    """The new current item for a navigation key; the axis follows (``ensure_visible``).

    Up/Down move one item, PageUp/PageDown move the current item and the offset by
    ``page_items``, Home/End go to the first/last item. The result is clamped to the axis
    (0 for an empty axis, which does not move).
    """
    if axis.count == 0:
        return 0
    last = axis.count - 1
    current = operator.index(current)
    page = axis.page_items
    if key == "down":
        new = current + 1
    elif key == "up":
        new = current - 1
    elif key == "pagedown":
        new = current + page
        axis.set_offset(axis.offset + page * axis.item_px)
    elif key == "pageup":
        new = current - page
        axis.set_offset(axis.offset - page * axis.item_px)
    elif key == "home":
        new = 0
    elif key == "end":
        new = last
    else:
        raise ValueError(f"unknown navigation key {key!r}")
    new = min(max(new, 0), last)
    axis.ensure_visible(new)
    return new


def device_step(dpr: float) -> int:
    """Smallest ``k`` in ``1 .. 8`` for which ``k * dpr`` is a whole number of device pixels
    (within 1e-9), else 1: pixel scrolling at a fractional device pixel ratio moves in multiples
    of ``k`` logical pixels so that Qt can blit (4 at 125 %, 2 at 150 %) [GR7]."""
    if not (math.isfinite(dpr) and dpr > 0):
        return 1
    for k in range(1, _MAX_DEVICE_STEP + 1):
        scaled = k * dpr
        if abs(scaled - round(scaled)) <= _DPR_EPS:
            return k
    return 1
