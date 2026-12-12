"""Cell renderers of the data grid (Qt-free, I/O-free; thread: any, see each function).

A grid column of a block of values (a 1-D NumPy array, or ``(rows, *sub)`` for array members)
becomes cell texts plus one style byte per cell. Two paths give identical texts and styles
(tested on every column of every ci fixture):

* :func:`format_column`, the vectorised block path the UI text cache calls per 128-row chunk
  (32 rows for arrays and sequences);
* :func:`format_cell`, the scalar path for one value (value card, tests).

:func:`tooltip` writes a cell's tooltip at hover (at most :data:`TOOLTIP_CHARS` characters),
:func:`copy_texts` the canonical full-precision texts Copy puts in a TSV (contract 5.1.1,
whatever the display format), :func:`fit_number` the text of a number wider than its column
(numbers are never cut at the end: scientific with fewer digits, else ``#`` fill).

Styles (low nibble, :data:`STYLE_MASK`): :data:`NORMAL`, :data:`SPECIAL` (NaN, Inf, NaT),
:data:`MUTED` (null, empty, fill values, references without a link), :data:`LINK`,
:data:`ERROR`, :data:`WARN` (unlabelled enum values, times that cannot be converted); flags
:data:`F_TRUNC` (the tooltip or popover has more), :data:`F_ESC` (escapes shown) and
:data:`F_NUM` (a number text: :func:`fit_number` instead of an ellipsis).

Milestone 5b (contract 4.2.7, 5.4): a ``"refused"`` column (a pandas column stored as pickles,
never read) renders :data:`REFUSED_TEXT` ("not loaded") in the MUTED style, its tooltip says
why, and Copy (and the CSV export) writes it as an empty field.

References arrive resolved: the I/O thread replaces reference values with ``None`` and passes
one record per cell (``core.refs.RefCell``; this module reads its fields duck-typed through
:class:`RefLike`). Their target paths come from the UI's address cache as a mapping
``address → path`` with two sentinels: :data:`NO_PATH` (no link leads to the object) and
:data:`UNLOCATABLE` (paths cannot be looked up: the background worker is unavailable). An
address absent from the mapping is still being located; ``paths=None`` in
:func:`format_column` means every address is :data:`UNLOCATABLE`.

Bounded work (contract rule 0.16): :func:`copy_texts` runs on the I/O thread; every NumPy call
in it covers at most :data:`FORMAT_SLICE` elements and ``time.sleep(FORMAT_PAUSE_S)`` runs
whenever the elements formatted since the last pause would exceed :data:`FORMAT_SLICE`. The
worker's data export (M5a contract 4.2.7) passes ``pace=False``: the slices stay bounded, the
pauses are skipped (the worker holds no UI thread's GIL share).
"""

from __future__ import annotations

import math
import re
import sys
import time
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Final, Literal, Protocol

import numpy as np

from tinyh5.services import timefmt
from tinyh5.services.colspec import ColumnSpec, column_width
from tinyh5.services.describe import decode_bytes, display_text, format_value

__all__ = [
    "CELL_CHARS",
    "COPY_CELL_CHARS",
    "ELEMENT_CHARS",
    "ERROR",
    "FIXED_SCI_ABOVE",
    "FORMAT_PAUSE_S",
    "FORMAT_SLICE",
    "F_ESC",
    "F_NUM",
    "F_TRUNC",
    "LINK",
    "MUTED",
    "NORMAL",
    "NO_PATH",
    "PREVIEW_ELEMS",
    "REFUSED_TEXT",
    "SEPARATORS",
    "SPECIAL",
    "STYLE_MASK",
    "TOOLTIP_CHARS",
    "UNLOCATABLE",
    "WARN",
    "FloatMode",
    "IntMode",
    "NumberFormat",
    "RefLike",
    "char_cells",
    "copy_texts",
    "decode_text",
    "fit_number",
    "format_cell",
    "format_column",
    "is_fill",
    "time_precision",
    "tooltip",
    "tsv_field",
    "width_chars",
]

NORMAL: Final = 0
SPECIAL: Final = 1
MUTED: Final = 2
LINK: Final = 3
ERROR: Final = 4
WARN: Final = 5
STYLE_MASK: Final = 0x0F
F_TRUNC: Final = 0x10
F_ESC: Final = 0x20
F_NUM: Final = 0x40  #: a number text: never cut with "…" (fit_number instead, 5.1)
CELL_CHARS: Final = 200
PREVIEW_ELEMS: Final = 16
TOOLTIP_CHARS: Final = 1_000
COPY_CELL_CHARS: Final = 1_000_000
FIXED_SCI_ABOVE: Final = 1e16
#: Characters of one string element inside an array or sequence preview.
ELEMENT_CHARS: Final = 40
#: Elements one NumPy formatting call covers at most on the I/O thread (rule 0.16).
FORMAT_SLICE: Final = 4_096
#: Pause between such calls (rule 0.16).
FORMAT_PAUSE_S: Final = 0.0002
SEPARATORS: Final[Mapping[str, str]] = MappingProxyType(
    {"comma": ",", "underscore": "_", "space": " ", "apostrophe": "'", "thin_space": "\u2009"}
)
#: Cells of a ``"refused"`` column: pandas pickles are never read (5.4).
REFUSED_TEXT: Final = "not loaded"
#: ``paths`` value of an address no link leads to (LOCATE found none).
NO_PATH: Final = ""
#: ``paths`` value of an address that cannot be located (background worker unavailable).
UNLOCATABLE: Final = "\x00"

type FloatMode = Literal["auto", "fixed", "scientific"]
type IntMode = Literal["plain", "grouped", "hex"]

_TIME_TEXT_KINDS: Final = frozenset(
    {"datetime64", "pandas_datetime", "cf_time", "time64", "unix_time"}
)
_NUMBER_KINDS: Final = frozenset({"float", "int", "bitfield", "complex", "timedelta64"})
#: Copy texts of strings stop here: the copy job refuses more than 16,000,000 characters.
_COPY_TEXT_CAP: Final = 16_000_001
_COPY_UNSAFE_RE: Final = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\ud800-\udfff]")
_ESCAPES: Final[Mapping[str, str]] = {"\n": "\\n", "\r": "\\r", "\t": "\\t"}
_ASCII_PLAIN_RE: Final = re.compile(rb"[\x00-\x1f\x7f-\xff]")
_FLOAT_TEXT_RE: Final = re.compile(r"^[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?$")
_ZERO_WIDTH_CATEGORIES: Final = frozenset({"Mn", "Me", "Cf"})
_PICKLE_TOOLTIP: Final = (
    "pandas stores Python objects here as a pickle; TinyH5 does not run pickles."
)
_INVALID_REF_TOOLTIP: Final = (
    "This reference points to an object that no longer exists or is damaged."
)
_NO_PATH_TOOLTIP: Final = "No link in this file leads to this object, so TinyH5 cannot show it."


@dataclass(frozen=True, slots=True)
class NumberFormat:
    """Display settings of numbers (global, persisted by the settings service)."""

    float_mode: FloatMode = "auto"
    float_decimals: int = 6  #: 0..17
    int_mode: IntMode = "plain"
    separator: str = ","  #: a value of SEPARATORS


class RefLike(Protocol):
    """The fields of ``core.refs.RefCell`` the renderers read (duck-typed)."""

    @property
    def kind(self) -> str: ...
    @property
    def addr(self) -> int: ...
    @property
    def obj_type(self) -> str: ...
    @property
    def region(self) -> str | None: ...
    @property
    def bbox(self) -> tuple[tuple[int, int], ...] | None: ...
    @property
    def error(self) -> str | None: ...


type _Arr = np.ndarray[Any, Any]
type _Block = tuple[list[str], bytearray]


@dataclass(slots=True)
class _Ctx:
    """Per-call inputs of a renderer."""

    fmt: NumberFormat
    lengths: _Arr | None = None
    refs: Sequence[RefLike] | None = None
    paths: Mapping[int, str] | None = None
    precision: str | None = None


class _Pacer:
    """Counts elements formatted by NumPy calls on the copy path and sleeps
    :data:`FORMAT_PAUSE_S` whenever the next call would bring the count since the last pause
    above :data:`FORMAT_SLICE` (rule 0.16). With ``pace`` False (the worker's export) it counts
    but never sleeps."""

    __slots__ = ("pace", "used")

    def __init__(self, pace: bool = True) -> None:
        self.pace = pace
        self.used = 0

    def take(self, count: int) -> None:
        if self.used and self.used + count > FORMAT_SLICE:
            if self.pace:
                time.sleep(FORMAT_PAUSE_S)
            self.used = 0
        self.used += count


# ------------------------------------------------------------------------- small helpers
def _decimals(fmt: NumberFormat) -> int:
    return min(max(int(fmt.float_decimals), 0), 17)


def _native(values: _Arr) -> _Arr:
    if values.dtype.kind in "iufcb" and not values.dtype.isnative:
        return values.astype(values.dtype.newbyteorder("="))
    return values


def _clip(text: str, limit: int) -> tuple[str, int]:
    if len(text) > limit:
        return text[: max(limit - 1, 0)] + "…", F_TRUNC
    return text, 0


def _order(spec: ColumnSpec) -> str:
    return spec.dtype.byte_order


def _int_dtype_for_raw(size: int, order: str) -> np.dtype[Any]:
    prefix = ">" if order == "big" else "<" if order == "little" else "="
    return np.dtype(f"{prefix}i{size if size in (1, 2, 4, 8) else 8}")


def _as_ints(values: _Arr, spec: ColumnSpec) -> _Arr:
    """Integers of a column: ints as they are, times shown as numbers as their raw counts."""
    kind = values.dtype.kind
    if kind in "iu":
        return _native(values)
    if kind in "mM":
        return values.view(np.int64)
    if kind == "b":
        return values.astype(np.uint8)
    if kind == "V":
        size = values.dtype.itemsize
        raw = np.ascontiguousarray(values)
        if size not in (1, 2, 4, 8):
            return np.zeros(values.shape[0], dtype=np.int64)
        return raw.view(_int_dtype_for_raw(size, _order(spec))).astype(f"i{size}")
    return values.astype(np.int64)


def _escape_char(match: re.Match[str]) -> str:
    ch = match.group()
    known = _ESCAPES.get(ch)
    if known is not None:
        return known
    code = ord(ch)
    if 0xDC80 <= code <= 0xDCFF:
        return f"\\x{code - 0xDC00:02x}"
    if code < 0x100:
        return f"\\x{code:02x}"
    return f"\\u{code:04x}"


def _copy_escape(text: str) -> str:
    """Control characters other than TAB, CR and LF as escapes (copy texts)."""
    return _COPY_UNSAFE_RE.sub(_escape_char, text)


def _incomplete_tail(raw: bytes) -> int:
    """Bytes at the end of ``raw`` that start a UTF-8 sequence the cut left unfinished."""
    end = len(raw)
    for back in range(1, min(4, end) + 1):
        byte = raw[end - back]
        if byte & 0xC0 != 0x80:  # a lead byte (or ASCII)
            need = 2 if byte >= 0xC0 else 1
            need = 3 if byte >= 0xE0 else need
            need = 4 if byte >= 0xF0 else need
            return back if byte >= 0xC0 and need > back else 0
    return 0


# ------------------------------------------------------------------------- public helpers
def decode_text(raw: bytes | str, limit: int = CELL_CHARS) -> tuple[str, int]:
    """``raw`` as one line of at most ``limit`` characters: UTF-8 decoded with
    ``describe.decode_bytes`` (undecodable bytes as ``\\xNN``, control characters escaped),
    cut with "…". Returns ``(text, flags)`` with :data:`F_TRUNC` and :data:`F_ESC`."""
    flags = 0
    if isinstance(raw, (bytes, bytearray)):
        data = bytes(raw)
        keep = 4 * limit + 8  # decoding never gives fewer than one character per 4 bytes
        if len(data) > keep:
            data = data[:keep]
            data = data[: len(data) - _incomplete_tail(data)]
            flags |= F_TRUNC
        text = decode_bytes(data)
        try:
            plain: str | None = data.decode("utf-8")
        except UnicodeDecodeError:
            plain = None
        if plain is None or text != plain:
            flags |= F_ESC
    else:
        part = raw[: limit + 2] if len(raw) > limit + 2 else raw
        if len(part) < len(raw):
            flags |= F_TRUNC
        text = display_text(part)
        if text != part:
            flags |= F_ESC
    if len(text) > limit:
        text = text[: max(limit - 1, 0)] + "…"
        flags |= F_TRUNC
    elif flags & F_TRUNC:
        text = text[: max(limit - 1, 0)] + "…"
    return text, flags


def char_cells(text: str) -> int:
    """Character cells ``text`` takes in a monospaced font: East Asian wide and fullwidth
    characters count 2, combining marks and format characters (ZWJ, variation selectors) 0."""
    if text.isascii():
        return len(text)
    cells = 0
    for ch in text:
        if unicodedata.category(ch) in _ZERO_WIDTH_CATEGORIES or 0x1F3FB <= ord(ch) <= 0x1F3FF:
            continue
        cells += 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1
    return cells


def tsv_field(text: str) -> str:
    """``text`` as one TSV field: quoted with ``"`` (doubled inside) when it holds a TAB, CR,
    LF or ``"``."""
    if "\t" in text or "\n" in text or "\r" in text or '"' in text:
        return '"' + text.replace('"', '""') + '"'
    return text


def fit_number(text: str, max_chars: int) -> str:
    """A number text that fits ``max_chars`` characters (UI thread): the text itself when it
    fits; a finite float text as ``format(float(text), ".{k}e")`` with the largest ``k`` that
    fits (the whole exponent kept); otherwise ``"#" * max_chars``."""
    if len(text) <= max_chars:
        return text
    if max_chars <= 0:
        return ""
    if _FLOAT_TEXT_RE.match(text) and ("." in text or "e" in text or "E" in text):
        value = float(text)
        if math.isfinite(value):
            base = len(format(value, ".0e"))
            if base <= max_chars:
                k = min(max(max_chars - base - 1, 0), 16)
                while k > 0 and len(format(value, f".{k}e")) > max_chars:
                    k -= 1
                candidate = format(value, f".{k}e")
                if len(candidate) <= max_chars:
                    return candidate
    return "#" * max_chars


def width_chars(spec: ColumnSpec, fmt: NumberFormat) -> int:
    """Default width of ``spec``'s column in data-font character cells for ``fmt`` (5.2)."""
    return column_width(
        spec, float_mode=fmt.float_mode, float_decimals=_decimals(fmt), int_mode=fmt.int_mode
    )


def _fill_array(spec: ColumnSpec) -> _Arr | None:
    rd = spec.dtype.read_dtype
    if not spec.fill_values or rd is None or rd.kind not in "iufb":
        return None
    return np.asarray(spec.fill_values, dtype=rd)


def _fill_mask(values: _Arr, spec: ColumnSpec) -> _Arr | None:
    fills = _fill_array(spec)
    if fills is None or values.dtype.kind not in "iufb":
        return None
    mask = np.isin(values, fills)
    return mask if mask.any() else None


def is_fill(value: object, spec: ColumnSpec) -> bool:
    """True when ``value`` equals one of the column's CF fill values (``_FillValue``,
    ``missing_value``), compared in the column's read dtype."""
    fills = _fill_array(spec)
    if fills is None:
        return False
    try:
        arr = np.asarray([value], dtype=fills.dtype)
    except (TypeError, ValueError, OverflowError):
        return False
    return bool(np.isin(arr, fills)[0])


def _fill_name(value: object, spec: ColumnSpec) -> str:
    fills = _fill_array(spec)
    if fills is not None and spec.fill_names:
        arr = np.asarray([value], dtype=fills.dtype)
        for i, name in enumerate(spec.fill_names):
            if bool(arr[0] == fills[i]):
                return name
    return "_FillValue"


# ------------------------------------------------------------------------- floats
def _short_scalar(v: Any) -> str:
    """Shortest round-trip text at the value's own width with Python's notation rule:
    positional for 1e-4 <= |v| < 1e16, scientific otherwise."""
    a = abs(float(v))
    if a == 0.0 or 1e-4 <= a < 1e16:
        return np.format_float_positional(v, unique=True, trim="0")
    return np.format_float_scientific(v, unique=True, trim="-", exp_digits=2)


def _float_auto(flat: _Arr) -> list[str]:
    """Shortest round-trip texts (``nan``, ``inf``, ``-inf`` for non-finite values)."""
    size = flat.dtype.itemsize
    if size == 8:
        return list(map(repr, flat.tolist()))
    if size > 8:
        return [_short_scalar(flat[i]) for i in range(flat.shape[0])]
    texts: list[str] = flat.astype(str).tolist()
    # NumPy's str switches to scientific at 1e3 (float16) and 1e6 (float32): redo those cells
    # positional so every width follows Python's rule (positional below 1e16).
    with np.errstate(invalid="ignore"):
        magnitude = np.abs(flat)
        if size == 2:  # float16 never reaches 1e16 (and 1e16 does not fit float16)
            redo = np.flatnonzero(magnitude >= 1e3)
        else:
            redo = np.flatnonzero((magnitude >= 1e6) & (magnitude < 1e16))
    for i in redo.tolist():
        texts[i] = np.format_float_positional(flat[i], unique=True, trim="0")
    return texts


def _special(value: float) -> str:
    return "NaN" if math.isnan(value) else ("Inf" if value > 0 else "-Inf")


def _long_text(v: Any, mode: str, d: int) -> str:
    """Fixed or scientific text of a long double (wider than float64: Linux x86-64) at its own
    precision, written as Python writes floats (``f"{v:.6f}"``, ``f"{v:.6e}"``)."""
    trim: Any = "k" if d else "-"
    if mode == "fixed" and abs(v) < FIXED_SCI_ABOVE:
        return np.format_float_positional(v, precision=d, unique=False, fractional=True, trim=trim)
    return np.format_float_scientific(v, precision=d, unique=False, trim=trim, exp_digits=2)


def _float_block(flat: _Arr, fmt: NumberFormat) -> tuple[list[str], _Arr]:
    """Display texts and the non-finite mask of a 1-D float array."""
    flat = _native(flat)
    if fmt.float_mode == "auto":
        texts = _float_auto(flat)
    elif flat.dtype.itemsize > 8:
        d = _decimals(fmt)
        texts = [_long_text(flat[i], fmt.float_mode, d) for i in range(flat.shape[0])]
    else:
        d = _decimals(fmt)
        values: list[float] = flat.astype(np.float64).tolist()
        if fmt.float_mode == "fixed":
            texts = [
                f"{v:.{d}f}" if -FIXED_SCI_ABOVE < v < FIXED_SCI_ABOVE else f"{v:.{d}e}"
                for v in values
            ]
        else:
            texts = [f"{v:.{d}e}" for v in values]
    bad = ~np.isfinite(flat)
    if bad.any():
        for i in np.flatnonzero(bad).tolist():
            texts[i] = _special(float(flat[i]))
    return texts, bad


def _float_one(v: Any, fmt: NumberFormat) -> tuple[str, bool]:
    f = float(v)
    if not math.isfinite(f):
        return _special(f), True
    if fmt.float_mode == "auto":
        if isinstance(v, np.floating) and v.dtype.itemsize != 8:
            return _short_scalar(v), False
        return repr(f), False
    d = _decimals(fmt)
    if isinstance(v, np.floating) and v.dtype.itemsize > 8:
        return _long_text(v, fmt.float_mode, d), False
    if fmt.float_mode == "fixed" and -FIXED_SCI_ABOVE < f < FIXED_SCI_ABOVE:
        return f"{f:.{d}f}", False
    return f"{f:.{d}e}", False


def _float_copy(v: Any) -> str:
    if isinstance(v, np.floating) and v.dtype.itemsize != 8:
        return _short_scalar(v)
    return repr(float(v))


# ------------------------------------------------------------------------- integers
def _group(text: str, sep: str) -> str:
    return text if sep == "," else text.replace(",", sep)


def _int_texts(ints: _Arr, fmt: NumberFormat) -> list[str]:
    if fmt.int_mode == "grouped":
        sep = fmt.separator
        return [_group(f"{v:,}", sep) for v in ints.tolist()]
    if fmt.int_mode == "hex":
        width = ints.dtype.itemsize
        unsigned = np.ascontiguousarray(ints).view(f"u{width}")
        return [f"0x{v:0{2 * width}x}" for v in unsigned.tolist()]
    return list(map(str, ints.tolist()))


def _int_one(i: int, width: int, fmt: NumberFormat) -> str:
    if fmt.int_mode == "grouped":
        return _group(f"{i:,}", fmt.separator)
    if fmt.int_mode == "hex":
        return f"0x{i & ((1 << (8 * width)) - 1):0{2 * width}x}"
    return str(i)


def _scalar_int(value: Any, spec: ColumnSpec) -> tuple[int, int, str]:
    """(value, byte width, dtype name) of one integer cell, raw times included."""
    if isinstance(value, (np.datetime64, np.timedelta64)):
        return int(value.astype(np.int64)), 8, "int64"
    if isinstance(value, np.void):
        size = value.dtype.itemsize
        stored = _order(spec)
        native_big = sys.byteorder == "big"
        big = stored == "big" or (stored not in ("little", "big") and native_big)
        order: Literal["little", "big"] = "big" if big else "little"
        return int.from_bytes(bytes(value)[:8], order, signed=True), min(size, 8), f"int{8 * size}"
    if isinstance(value, np.integer):
        return int(value), value.dtype.itemsize, value.dtype.name
    if isinstance(value, (bool, np.bool_)):
        return int(value), 1, "uint8"
    rd = spec.dtype.read_dtype
    width = rd.itemsize if rd is not None and rd.kind in "iu" else 8
    name = rd.name if rd is not None and rd.kind in "iu" else "int64"
    return int(value), width, name


# ------------------------------------------------------------------------- renderers
def _numbers_block(values: _Arr, spec: ColumnSpec, fmt: NumberFormat) -> tuple[list[str], _Arr]:
    """Number texts of a float or int column (time columns shown as numbers included) and the
    style of each cell (SPECIAL for non-finite floats)."""
    if values.dtype.kind == "f":
        texts, bad = _float_block(values, fmt)
        return texts, np.where(bad, SPECIAL, NORMAL).astype(np.uint8)
    ints = _as_ints(values, spec)
    return _int_texts(ints, fmt), np.zeros(values.shape[0], dtype=np.uint8)


def _number_one(value: object, spec: ColumnSpec, fmt: NumberFormat) -> tuple[str, int]:
    if isinstance(value, (float, np.floating)):
        text, bad = _float_one(value, fmt)
        return text, SPECIAL if bad else NORMAL
    i, width, _ = _scalar_int(value, spec)
    return _int_one(i, width, fmt), NORMAL


def _numbers_copy(values: _Arr, spec: ColumnSpec) -> list[str]:
    if values.dtype.kind == "f":
        return _float_auto(_native(values))
    return list(map(str, _as_ints(values, spec).tolist()))


def _number_copy_one(value: object, spec: ColumnSpec) -> str:
    if isinstance(value, (float, np.floating)):
        return _float_copy(value)
    return str(_scalar_int(value, spec)[0])


def _styles(base: _Arr, flags: int, fills: _Arr | None) -> bytearray:
    out = base.astype(np.uint8)
    if fills is not None:
        out = np.where(fills, MUTED, out).astype(np.uint8)
    if flags:
        out |= np.uint8(flags)
    return bytearray(out.tobytes())


def _block_float(values: _Arr, spec: ColumnSpec, ctx: _Ctx) -> _Block:
    texts, bad = _float_block(values, ctx.fmt)
    base = np.where(bad, SPECIAL, NORMAL)
    return texts, _styles(base, F_NUM, _fill_mask(values, spec))


def _block_int(values: _Arr, spec: ColumnSpec, ctx: _Ctx) -> _Block:
    texts = _int_texts(_as_ints(values, spec), ctx.fmt)
    base = np.zeros(values.shape[0], dtype=np.uint8)
    return texts, _styles(base, F_NUM, _fill_mask(values, spec))


def _block_bool(values: _Arr, spec: ColumnSpec, ctx: _Ctx) -> _Block:
    del spec, ctx
    return ["True" if b else "False" for b in values.tolist()], bytearray(values.shape[0])


def _enum_label(spec: ColumnSpec, value: int) -> str | None:
    labels = spec.labels
    if labels is None:
        return None
    return labels.get(value)


def _block_enum(values: _Arr, spec: ColumnSpec, ctx: _Ctx) -> _Block:
    del ctx
    texts: list[str] = []
    styles = bytearray(values.shape[0])
    for i, v in enumerate(_native(values).tolist()):
        label = _enum_label(spec, v)
        if label is None:
            texts.append(str(v))
            styles[i] = WARN
        else:
            texts.append(label)
    return texts, styles


def _bitfield_texts(values: _Arr) -> list[str]:
    values = _native(values)
    width = values.dtype.itemsize
    return [f"0x{v:0{2 * width}x}" for v in values.tolist()]


def _block_bitfield(values: _Arr, spec: ColumnSpec, ctx: _Ctx) -> _Block:
    del spec, ctx
    return _bitfield_texts(values), bytearray([F_NUM]) * values.shape[0]


def _join_complex(real: str, imag: str) -> str:
    return real + (imag if imag.startswith("-") else "+" + imag) + "j"


def _complex_block(values: _Arr, fmt: NumberFormat) -> tuple[list[str], _Arr]:
    values = _native(values)
    re_t, re_bad = _float_block(np.ascontiguousarray(values.real), fmt)
    im_t, im_bad = _float_block(np.ascontiguousarray(values.imag), fmt)
    texts = [_join_complex(r, i) for r, i in zip(re_t, im_t, strict=True)]
    return texts, re_bad | im_bad


def _block_complex(values: _Arr, spec: ColumnSpec, ctx: _Ctx) -> _Block:
    del spec
    texts, bad = _complex_block(values, ctx.fmt)
    return texts, _styles(np.where(bad, SPECIAL, NORMAL), F_NUM, None)


def _text_cell(raw: object, length: int | None) -> tuple[str, int]:
    if raw is None:
        return "", MUTED
    if isinstance(raw, np.ndarray):  # a 0-d string scalar
        raw = raw[()]
    if isinstance(raw, (bytes, str)):
        if (
            type(raw) is bytes
            and len(raw) <= CELL_CHARS
            and _ASCII_PLAIN_RE.search(raw) is None
            and (length is None or length < 0)
        ):
            return raw.decode("ascii"), NORMAL
        text, flags = decode_text(raw)
        if length is not None and length > len(raw) and not flags & F_TRUNC:
            flags |= F_TRUNC
        return text, NORMAL | flags
    text, flags = decode_text(str(raw))
    return text, NORMAL | flags


def _length_at(lengths: _Arr | None, i: int) -> int | None:
    if lengths is None:
        return None
    value = int(lengths[i])
    return value if value >= 0 else None


def _block_text(values: _Arr, spec: ColumnSpec, ctx: _Ctx) -> _Block:
    del spec
    n = values.shape[0]
    texts: list[str] = [""] * n
    styles = bytearray(n)
    lengths = ctx.lengths
    for i, raw in enumerate(values.tolist()):
        texts[i], styles[i] = _text_cell(raw, _length_at(lengths, i))
    return texts, styles


def _code_points(element: object, limit: int | None) -> tuple[str, int]:
    """A PyTables vlunicode element (UTF-32 code points) as text: (text, code points)."""
    arr = np.asarray(element).reshape(-1)
    count = int(arr.shape[0])
    if limit is not None and count > limit:
        arr = arr[:limit]
    points = arr.astype(np.int64).tolist()
    text = "".join(chr(c) if 0 <= c <= 0x10FFFF else "\ufffd" for c in points)
    return text, count


def _vlunicode_cell(element: object, length: int | None) -> tuple[str, int]:
    if element is None:
        return "", MUTED
    text, count = _code_points(element, CELL_CHARS + 2)
    shown, flags = decode_text(text)
    if length is not None and length > count and not flags & F_TRUNC:
        shown = (shown[: CELL_CHARS - 1] if len(shown) >= CELL_CHARS else shown) + "…"
        flags |= F_TRUNC
    return shown, NORMAL | flags


def _block_vlunicode(values: _Arr, spec: ColumnSpec, ctx: _Ctx) -> _Block:
    del spec
    n = values.shape[0]
    texts: list[str] = [""] * n
    styles = bytearray(n)
    for i, element in enumerate(values.tolist()):
        texts[i], styles[i] = _vlunicode_cell(element, _length_at(ctx.lengths, i))
    return texts, styles


def _pickled_bytes(element: object, length: int | None) -> int:
    if length is not None:
        return length
    if element is None:
        return 0
    return int(np.asarray(element).size)


def _block_pickled(values: _Arr, spec: ColumnSpec, ctx: _Ctx) -> _Block:
    del spec
    texts = [
        f"pickled object ({_pickled_bytes(element, _length_at(ctx.lengths, i)):,} bytes)"
        for i, element in enumerate(values.tolist())
    ]
    return texts, bytearray([MUTED]) * values.shape[0]


def _opaque_text(data: bytes) -> tuple[str, int]:
    head = data[:16].hex(" ", -4)
    if len(data) > 16:
        return head + "…", NORMAL | F_TRUNC
    return head, NORMAL


def _block_opaque(values: _Arr, spec: ColumnSpec, ctx: _Ctx) -> _Block:
    del spec, ctx
    n = values.shape[0]
    size = values.dtype.itemsize
    raw = np.ascontiguousarray(values).view(np.uint8).reshape(n, size)[:, :16]
    more = size > 16
    texts = [row.hex(" ", -4) + ("…" if more else "") for row in map(bytes, raw)]
    return texts, bytearray([F_TRUNC if more else NORMAL]) * n


# ------------------------------------------------------------------------- arrays and sequences
def _quoted(raw: object) -> str:
    if raw is None:
        return "null"
    if isinstance(raw, (bytes, str)):
        return '"' + decode_text(raw, ELEMENT_CHARS)[0] + '"'
    return format_value(raw, None, max_chars=ELEMENT_CHARS)


def _elem_texts(head: _Arr, fmt: NumberFormat) -> list[str]:
    """Display texts of the elements of a 1-D array (previews)."""
    kind = head.dtype.kind
    if kind == "f":
        return _float_block(head, fmt)[0]
    if kind in "iu":
        return _int_texts(_native(head), fmt)
    if kind == "b":
        return ["True" if b else "False" for b in head.tolist()]
    if kind == "c":
        return _complex_block(head, fmt)[0]
    if kind == "M":
        return timefmt.datetime_texts(head, _unit_precision(head))
    if kind == "m":
        return timefmt.timedelta_texts(head)
    if kind in "SUO":
        return [_quoted(x) for x in head.tolist()]
    if kind == "V" and head.dtype.names is None:
        return ["0x" + bytes(x).hex() for x in head.tolist()]
    return [format_value(head[i], None, max_chars=ELEMENT_CHARS) for i in range(head.shape[0])]


def _unit_precision(values: _Arr) -> str:
    """The precision of datetimes inside arrays and sequences: their unit's (so a cell's
    preview never depends on its neighbours)."""
    unit = str(np.datetime_data(values.dtype)[0])
    if unit in timefmt.DT_UNITS:
        return unit
    return "D" if unit in ("Y", "M", "W", "generic") else "s" if unit in ("h", "m") else "ns"


def _nested(parts: Sequence[str], shape: tuple[int, ...]) -> str:
    """Brackets around the first ``len(parts)`` elements (C order) of an array of ``shape``;
    "…" where elements are left out."""
    if not shape:
        return parts[0] if parts else "…"
    pos = 0

    def level(depth: int) -> str:
        nonlocal pos
        items: list[str] = []
        for _ in range(shape[depth]):
            if pos >= len(parts):
                items.append("…")
                break
            if depth == len(shape) - 1:
                items.append(parts[pos])
                pos += 1
            else:
                items.append(level(depth + 1))
        return "[" + ", ".join(items) + "]"

    return level(0)


def _preview(parts: Sequence[str], shape: tuple[int, ...], total: int) -> tuple[str, int]:
    if total == 0:
        return "[]", MUTED
    text = _nested(parts, shape)
    flags = F_TRUNC if len(parts) < total else 0
    text, cut = _clip(text, CELL_CHARS)
    return text, NORMAL | flags | cut


def _block_array(values: _Arr, spec: ColumnSpec, ctx: _Ctx) -> _Block:
    del spec
    n = values.shape[0]
    sub = tuple(int(d) for d in values.shape[1:])
    size = math.prod(sub)
    if size == 0:
        return ["[]"] * n, bytearray([MUTED]) * n
    k = min(size, PREVIEW_ELEMS)
    head = np.ascontiguousarray(values.reshape(n, size)[:, :k]).reshape(-1)
    parts = _elem_texts(head, ctx.fmt)
    texts: list[str] = [""] * n
    styles = bytearray(n)
    for i in range(n):
        texts[i], styles[i] = _preview(parts[i * k : (i + 1) * k], sub, size)
    return texts, styles


def _element_array(element: object) -> _Arr:
    if element is None:
        return np.zeros(0)
    arr = np.asarray(element)
    return arr.reshape(1) if arr.ndim == 0 else arr


def _block_vlen(values: _Arr, spec: ColumnSpec, ctx: _Ctx) -> _Block:
    del spec
    n = values.shape[0]
    elements = [_element_array(e) for e in values.tolist()]
    heads = [e.reshape(-1)[:PREVIEW_ELEMS] for e in elements]
    filled = [h for h in heads if h.size]
    dtypes = {h.dtype for h in filled}
    vectorised = len(dtypes) == 1 and next(iter(dtypes)).kind in "fiubcmM"
    parts_all = _elem_texts(np.concatenate(filled), ctx.fmt) if vectorised else []
    texts: list[str] = [""] * n
    styles = bytearray(n)
    pos = 0
    for i, element in enumerate(elements):
        head = heads[i]
        k = int(head.size)
        if vectorised:
            parts = parts_all[pos : pos + k]
            pos += k
        else:
            parts = _elem_texts(head, ctx.fmt) if k else []
        inner = tuple(int(d) for d in element.shape[1:])
        length = _length_at(ctx.lengths, i)
        items = length if length is not None else int(element.shape[0])
        texts[i], styles[i] = _preview(parts, (items, *inner), items * math.prod(inner))
    return texts, styles


# ------------------------------------------------------------------------- times
def _nat_like(dt: _Arr) -> _Arr:
    """NaT in the unit of ``dt`` (a unitless NaT would make NumPy warn)."""
    return np.array("NaT", dtype=dt.dtype)


def _unit(precision: str | None, values: _Arr) -> str:
    own = timefmt.dt_precision(values)
    return timefmt.finer(precision, own) if precision is not None else own


def _datetimes_with_numbers(
    values: _Arr, dt: _Arr, ok: _Arr, spec: ColumnSpec, ctx: _Ctx, *, fills: _Arr | None
) -> _Block:
    """Datetime texts where ``ok``; elsewhere the stored number (WARN; fills MUTED)."""
    good = ok if fills is None else ok & ~fills
    shown = np.where(good, dt, _nat_like(dt))
    unit = _unit(ctx.precision, shown)
    texts = timefmt.datetime_texts(shown, unit)
    styles = bytearray(values.shape[0])
    bad = np.flatnonzero(~good)
    if bad.size:
        numbers, number_styles = _numbers_block(values[bad], spec, ctx.fmt)
        for j, i in enumerate(bad.tolist()):
            texts[i] = numbers[j]
            if fills is not None and fills[i]:
                styles[i] = MUTED | F_NUM
            else:
                styles[i] = (SPECIAL if number_styles[j] == SPECIAL else WARN) | F_NUM
    return texts, styles


def _block_datetime64(values: _Arr, spec: ColumnSpec, ctx: _Ctx) -> _Block:
    del spec
    texts = timefmt.datetime_texts(values, _unit(ctx.precision, values))
    return texts, _styles(np.where(np.isnat(values), SPECIAL, NORMAL), 0, None)


def _timedelta_block(values: _Arr, fmt: NumberFormat) -> _Block:
    texts = timefmt.timedelta_texts(values)
    if fmt.separator != ",":
        texts = [_group(t, fmt.separator) for t in texts]
    return texts, _styles(np.where(np.isnat(values), SPECIAL, NORMAL), F_NUM, None)


def _block_timedelta64(values: _Arr, spec: ColumnSpec, ctx: _Ctx) -> _Block:
    del spec
    return _timedelta_block(values, ctx.fmt)


def _pandas_values(values: _Arr, spec: ColumnSpec, letter: str) -> _Arr:
    unit = spec.time_unit or "ns"
    return _native(values).astype(np.int64).view(f"{letter}8[{unit}]")


def _block_pandas_datetime(values: _Arr, spec: ColumnSpec, ctx: _Ctx) -> _Block:
    return _block_datetime64(_pandas_values(values, spec, "M"), spec, ctx)


def _block_pandas_timedelta(values: _Arr, spec: ColumnSpec, ctx: _Ctx) -> _Block:
    return _timedelta_block(_pandas_values(values, spec, "m"), ctx.fmt)


def _cf(values: _Arr, spec: ColumnSpec) -> tuple[_Arr, _Arr]:
    axis = spec.time_axis
    if axis is None:
        return np.full(values.shape[0], np.datetime64("NaT", "us")), np.zeros(
            values.shape[0], dtype=bool
        )
    return timefmt.cf_to_datetime(_native(values), axis)


def _block_cf_time(values: _Arr, spec: ColumnSpec, ctx: _Ctx) -> _Block:
    dt, ok = _cf(values, spec)
    return _datetimes_with_numbers(values, dt, ok, spec, ctx, fills=_fill_mask(values, spec))


def _block_time64(values: _Arr, spec: ColumnSpec, ctx: _Ctx) -> _Block:
    dt, _ = timefmt.pytables_time64(values, _order(spec))
    return _datetimes_with_numbers(values, dt, ~np.isnat(dt), spec, ctx, fills=None)


def _unix(values: _Arr, spec: ColumnSpec) -> _Arr:
    if values.dtype.itemsize not in (1, 2, 4, 8):
        return np.full(values.shape[0], np.datetime64("NaT", "s"))
    return timefmt.unix_time(values, _order(spec))


def _block_unix_time(values: _Arr, spec: ColumnSpec, ctx: _Ctx) -> _Block:
    dt = _unix(values, spec)
    return _datetimes_with_numbers(values, dt, ~np.isnat(dt), spec, ctx, fills=None)


# ------------------------------------------------------------------------- references
def _ref_parts(ref: RefLike) -> tuple[str, str]:
    return (ref.obj_type or "object"), (ref.region or "")


def _ref_cell(ref: RefLike | None, path: str | None, *, located: bool) -> tuple[str, int]:
    """``located`` False: the address cannot be looked up (degraded mode)."""
    if ref is None:
        return "→ …", MUTED
    if ref.kind == "null":
        return "null", MUTED
    if ref.kind == "invalid":
        return "invalid reference", ERROR
    obj_type, region = _ref_parts(ref)
    if not located or path == UNLOCATABLE:
        text, style = f"→ {obj_type} at address {ref.addr}{region}", MUTED
    elif path is None:
        text, style = f"→ {obj_type}{region} (locating…)", MUTED
    elif path == NO_PATH:
        text, style = f"→ {obj_type} at address {ref.addr}{region} (no path)", MUTED
    else:
        text, style = f"→ {display_text(path)}{region}", LINK
    shown, cut = _clip(text, CELL_CHARS)
    return shown, style | cut


def _block_ref(values: _Arr, spec: ColumnSpec, ctx: _Ctx) -> _Block:
    del spec
    n = values.shape[0]
    texts: list[str] = [""] * n
    styles = bytearray(n)
    refs = ctx.refs
    paths = ctx.paths
    for i in range(n):
        if refs is None:
            raw = values[i]
            texts[i], styles[i] = ("null", MUTED) if raw is None else ("→ …", MUTED)
            continue
        ref = refs[i]
        path = None if paths is None else paths.get(ref.addr)
        texts[i], styles[i] = _ref_cell(ref, path, located=paths is not None)
    return texts, styles


def _block_unsupported(values: _Arr, spec: ColumnSpec, ctx: _Ctx) -> _Block:
    del spec, ctx
    return ["(not readable)"] * values.shape[0], bytearray([MUTED]) * values.shape[0]


def _block_refused(values: _Arr, spec: ColumnSpec, ctx: _Ctx) -> _Block:
    del spec, ctx
    return [REFUSED_TEXT] * values.shape[0], bytearray([MUTED]) * values.shape[0]


_BLOCKS: Final[Mapping[str, Callable[[_Arr, ColumnSpec, _Ctx], _Block]]] = {
    "float": _block_float,
    "int": _block_int,
    "bool": _block_bool,
    "enum": _block_enum,
    "bitfield": _block_bitfield,
    "complex": _block_complex,
    "text": _block_text,
    "opaque": _block_opaque,
    "array": _block_array,
    "vlen": _block_vlen,
    "datetime64": _block_datetime64,
    "timedelta64": _block_timedelta64,
    "pandas_datetime": _block_pandas_datetime,
    "pandas_timedelta": _block_pandas_timedelta,
    "cf_time": _block_cf_time,
    "time64": _block_time64,
    "unix_time": _block_unix_time,
    "object_ref": _block_ref,
    "region_ref": _block_ref,
    "pickled": _block_pickled,
    "vlunicode": _block_vlunicode,
    "unsupported": _block_unsupported,
    "refused": _block_refused,
}


# ------------------------------------------------------------------------- entry points
def _column(values: _Arr, spec: ColumnSpec) -> _Arr:
    """``values`` as rows: 0-d scalars and single sub-arrays get a leading axis."""
    arr = np.asarray(values)
    if spec.kind == "array":
        rd = spec.dtype.read_dtype
        sub = rd.subdtype[1] if rd is not None and rd.subdtype is not None else ()
        if arr.ndim == len(sub):
            return arr[np.newaxis]
        return arr
    if arr.ndim == 0:
        return arr.reshape(1)
    if arr.ndim > 1:
        return arr.reshape(-1)
    return arr


def format_column(
    values: np.ndarray[Any, Any],
    spec: ColumnSpec,
    fmt: NumberFormat,
    *,
    lengths: np.ndarray[Any, Any] | None = None,
    refs: Sequence[RefLike] | None = None,
    paths: Mapping[int, str] | None = None,
    precision: str | None = None,
) -> tuple[list[str], bytearray]:
    """Texts and style bytes of a column block (UI thread; the vectorised path).

    ``lengths``: per row, the full length of a value the I/O thread clipped (bytes of a string,
    elements of a sequence), -1 where it was not clipped. ``refs``: one record per row of a
    reference column. ``paths``: see the module notes. ``precision``: the column's datetime
    precision so far (the texts use it, or a finer one when these values need it)."""
    rows = _column(values, spec)
    if rows.shape[0] == 0:
        return [], bytearray()
    ctx = _Ctx(fmt, lengths, refs, paths, precision)
    return _BLOCKS[spec.kind](rows, spec, ctx)


def _one_array(value: object, spec: ColumnSpec) -> _Arr:
    """``value`` as a one-row block of the column."""
    if spec.kind == "array" and isinstance(value, np.ndarray):
        return value[np.newaxis]
    if isinstance(value, np.generic) and not isinstance(value, np.object_):
        return np.array([value])
    if isinstance(value, np.ndarray) and value.ndim == 0 and value.dtype.kind != "O":
        return value.reshape(1)
    rd = spec.dtype.read_dtype
    if isinstance(value, (bool, int, float, complex)) and rd is not None and rd.kind in "biufc":
        return np.array([value], dtype=rd)
    out = np.empty(1, dtype=object)
    out[0] = value
    return out


def format_cell(
    value: object,
    spec: ColumnSpec,
    fmt: NumberFormat,
    *,
    length: int | None = None,
    ref: RefLike | None = None,
    path: str | None = None,
    precision: str | None = None,
) -> tuple[str, int]:
    """Text and style of one cell (any thread; the scalar path): the same as
    :func:`format_column` gives that value in a column. ``path``: the reference target's path,
    :data:`NO_PATH`, :data:`UNLOCATABLE`, or ``None`` while it is located."""
    kind = spec.kind
    rd = spec.dtype.read_dtype
    if kind == "float":
        if type(value) is float and rd is not None and rd.kind == "f":
            value = rd.type(value)
        if isinstance(value, np.floating):
            text, bad = _float_one(value, fmt)
            style = (SPECIAL if bad else NORMAL) | F_NUM
            return text, (MUTED | F_NUM) if is_fill(value, spec) else style
    elif kind == "int" and isinstance(value, (np.integer, int)) and not isinstance(value, bool):
        i, width, _ = _scalar_int(value, spec)
        return _int_one(i, width, fmt), (MUTED if is_fill(value, spec) else NORMAL) | F_NUM
    elif kind == "bool":
        return ("True" if value else "False"), NORMAL
    elif kind == "enum" and isinstance(value, (np.integer, int)):
        label = _enum_label(spec, int(value))
        return (str(int(value)), WARN) if label is None else (label, NORMAL)
    elif kind == "bitfield" and isinstance(value, np.integer):
        width = value.dtype.itemsize
        return f"0x{int(value):0{2 * width}x}", F_NUM
    elif kind == "text":
        return _text_cell(value, length if length is not None and length >= 0 else None)
    elif kind == "opaque" and isinstance(value, np.void):
        return _opaque_text(bytes(value))
    elif kind == "pickled":
        return f"pickled object ({_pickled_bytes(value, length):,} bytes)", MUTED
    elif kind in ("object_ref", "region_ref"):
        if ref is None:
            return ("null", MUTED) if value is None else ("→ …", MUTED)
        return _ref_cell(ref, path, located=True)
    elif kind == "unsupported":
        return "(not readable)", MUTED
    elif kind == "refused":
        return REFUSED_TEXT, MUTED
    lengths = None if length is None else np.array([length], dtype=np.int64)
    texts, styles = format_column(
        _one_array(value, spec),
        spec,
        fmt,
        lengths=lengths,
        refs=None if ref is None else (ref,),
        paths=None if ref is None or path is None else {ref.addr: path},
        precision=precision,
    )
    return texts[0], styles[0]


def time_precision(values: np.ndarray[Any, Any], spec: ColumnSpec) -> str | None:
    """The datetime precision ``values`` of a time column need (one of
    ``timefmt.DT_UNITS``), ``None`` for other kinds. The UI keeps the finer of these per
    column (``timefmt.finer``) and passes it as ``precision``."""
    rows = _column(values, spec)
    kind = spec.kind
    if kind not in _TIME_TEXT_KINDS or rows.shape[0] == 0:
        return None
    if kind == "datetime64":
        return timefmt.dt_precision(rows)
    if kind == "pandas_datetime":
        return timefmt.dt_precision(_pandas_values(rows, spec, "M"))
    if kind == "cf_time":
        dt, ok = _cf(rows, spec)
        fills = _fill_mask(rows, spec)
        good = ok if fills is None else ok & ~fills
        return timefmt.dt_precision(np.where(good, dt, _nat_like(dt)))
    if kind == "time64":
        return timefmt.dt_precision(timefmt.pytables_time64(rows, _order(spec))[0])
    return timefmt.dt_precision(_unix(rows, spec))


# ------------------------------------------------------------------------- tooltips
def _bounded(lines: list[str], value_line: int) -> str:
    """Join ``lines``, cutting line ``value_line`` so the text stays within TOOLTIP_CHARS."""
    others = sum(len(line) for i, line in enumerate(lines) if i != value_line)
    room = TOOLTIP_CHARS - others - (len(lines) - 1)
    text = lines[value_line]
    if len(text) > room:
        lines[value_line] = text[: max(room - 1, 0)] + "…"
    joined = "\n".join(lines)
    return joined if len(joined) <= TOOLTIP_CHARS else joined[: TOOLTIP_CHARS - 1] + "…"


def _value_text(value: object, spec: ColumnSpec) -> str:
    return format_value(value, spec.dtype, max_chars=TOOLTIP_CHARS)


def _text_meta(raw: object, length: int | None) -> str:
    data = raw if isinstance(raw, bytes) else str(raw).encode("utf-8", "surrogatepass")
    if length is not None and length > len(data):
        return f"{length:,} bytes"
    try:
        chars = len(data.decode("utf-8"))
    except UnicodeDecodeError:
        bad = sum(1 for ch in data.decode("utf-8", "surrogateescape") if "\udc80" <= ch <= "\udcff")
        return f"{bad:,} byte(s) not valid UTF-8 shown as \\xNN; {len(data):,} bytes"
    return f"{chars:,} characters, {len(data):,} bytes"


def _datetime_tip(text: str, raw: int, unit: str) -> str:
    return f"{text} UTC\n{raw} {unit} since 1970-01-01"


def _float_tip(value: Any, spec: ColumnSpec) -> str:
    f = float(value)
    if not math.isfinite(f):
        line = _special(f)
    else:
        auto = _float_copy(value)
        exact = repr(f)
        line = auto if auto == exact else f"{auto} (exact {exact})"
    note = spec.dtype.conversion_note
    return f"{line}\n{note}" if note else line


def _bitfield_tip(value: int, width: int) -> str:
    bits = f"{value:0{8 * width}b}"
    grouped = "_".join(bits[i : i + 4] for i in range(0, len(bits), 4))
    on = [str(i) for i in range(8 * width) if value >> i & 1]
    return f"0b{grouped}\nbits set: {', '.join(on) if on else 'none'} ({value})"


def _ref_tip(ref: RefLike | None, path: str | None) -> str:
    if ref is None:
        return "reference"
    if ref.kind == "null":
        return "null reference: it points to nothing"
    if ref.kind == "invalid":
        return _INVALID_REF_TOOLTIP + (f"\n{ref.error}" if ref.error else "")
    obj_type, region = _ref_parts(ref)
    lines: list[str]
    if path is None:
        lines = [f"→ {obj_type} at address {ref.addr}{region}", "Looking for a path to it…"]
    elif path == UNLOCATABLE:
        lines = [
            f"→ {obj_type} at address {ref.addr}{region}",
            "Paths cannot be looked up: the background worker stopped.",
        ]
    elif path == NO_PATH:
        lines = [f"→ {obj_type} at address {ref.addr}{region}", _NO_PATH_TOOLTIP]
    else:
        lines = [f"→ {display_text(path)}{region} ({obj_type}, address {ref.addr})"]
    if ref.kind == "region" and ref.bbox and "point" not in region and "element" not in region:
        count = math.prod(max(0, stop - start) for start, stop in ref.bbox)
        lines.append(f"{count:,} elements")
    return "\n".join(lines)


def tooltip(
    value: object,
    spec: ColumnSpec,
    fmt: NumberFormat,
    *,
    where: str,
    length: int | None = None,
    ref: RefLike | None = None,
    path: str | None = None,
) -> str:
    """A cell's tooltip (UI thread, built at hover, at most :data:`TOOLTIP_CHARS` characters):
    ``where`` ("row 13,812,164 · c4") then the value as exactly as the type allows; a long
    value is cut, the lines about it (sizes, notes) are kept."""
    lines = [where] if where else []
    value_text, meta = _tooltip_body(value, spec, fmt, length=length, ref=ref, path=path)
    lines.append(value_text)
    value_line = len(lines) - 1
    lines += meta
    if spec.kind in ("float", "int", "cf_time") and is_fill(value, spec):
        lines.append(f"fill value ({_fill_name(value, spec)})")
    if spec.pending:
        lines.append("The attributes that tell how to show this column are being read.")
    return _bounded(lines, value_line)


def _plural(count: int, word: str) -> str:
    return f"{count:,} {word}" if count == 1 else f"{count:,} {word}s"


def _tooltip_body(
    value: Any,
    spec: ColumnSpec,
    fmt: NumberFormat,
    *,
    length: int | None,
    ref: RefLike | None,
    path: str | None,
) -> tuple[str, list[str]]:
    """(the value's text, which may be cut; lines about it, which are kept)."""
    kind = spec.kind
    if kind == "float":
        text = _float_tip(value, spec)
        first, _, note = text.partition("\n")
        return first, [note] if note else []
    if kind == "int":
        i, width, name = _scalar_int(value, spec)
        return str(i), [f"0x{i & ((1 << (8 * width)) - 1):0{2 * width}x} ({name})"]
    if kind == "bool":
        return f"{'True' if value else 'False'} ({int(value)})", []
    if kind == "enum":
        i = int(value)
        label = _enum_label(spec, i)
        return (f"{label} = {i}" if label is not None else f"{i} (no label in this enum)"), []
    if kind == "bitfield":
        i, width, _ = _scalar_int(value, spec)
        binary, _, bits = _bitfield_tip(i & ((1 << (8 * width)) - 1), width).partition("\n")
        return binary, [bits]
    if kind == "complex":
        number = complex(value)
        text, _ = format_cell(value, spec, NumberFormat())
        return text, [f"real {number.real!r}", f"imaginary {number.imag!r}"]
    if kind == "text":
        if value is None:
            return "null string", []
        raw = value[()] if isinstance(value, np.ndarray) else value
        return _value_text(raw, spec), [_text_meta(raw, length)]
    if kind == "vlunicode":
        if value is None:
            return "null string", []
        text, count = _code_points(value, TOOLTIP_CHARS + 2)
        total = length if length is not None else count
        return format_value(text, None, max_chars=TOOLTIP_CHARS), [_plural(total, "character")]
    if kind == "pickled":
        return _PICKLE_TOOLTIP, [f"{_pickled_bytes(value, length):,} bytes"]
    if kind == "refused":
        return REFUSED_TEXT, [spec.tooltip]
    if kind == "opaque":
        data = bytes(value) if isinstance(value, np.void) else bytes(np.asarray(value).tobytes())
        return data[: TOOLTIP_CHARS // 2].hex(" ", -4), [f"{len(data):,} bytes"]
    if kind in ("array", "vlen"):
        arr = _element_array(value)
        count = length if length is not None else int(arr.shape[0]) if arr.ndim else 1
        meta = spec.dtype.short if kind == "array" else _plural(count, "element")
        return format_value(arr, spec.dtype, max_chars=TOOLTIP_CHARS), [meta]
    if kind in ("object_ref", "region_ref"):
        first, *rest = _ref_tip(ref, path).split("\n")
        return first, rest
    if kind in _TIME_TEXT_KINDS or kind in ("timedelta64", "pandas_timedelta"):
        first, *rest = _time_tip(value, spec, fmt).split("\n")
        return first, rest
    return spec.tooltip, []


def _time_tip(value: Any, spec: ColumnSpec, fmt: NumberFormat) -> str:
    kind = spec.kind
    text, style = format_cell(value, spec, fmt, precision="s")
    if kind in ("timedelta64", "pandas_timedelta"):
        raw = _scalar_int(value, spec)[0]
        lines = ["NaT" if text == "NaT" else f"{raw} {spec.time_unit or 's'}"]
        if spec.time_note:
            lines.append(spec.time_note)
        return "\n".join(lines)
    if style & F_NUM:  # the stored number: a fill value, or not convertible
        if style & STYLE_MASK == MUTED:
            return text
        return f"{text}\nThis value cannot be shown as a date and time."
    if text == "NaT":
        return "NaT (not a time)"
    if kind == "datetime64":
        return _datetime_tip(text, _scalar_int(value, spec)[0], spec.time_unit or "")
    if kind == "pandas_datetime":
        tip = _datetime_tip(text, _scalar_int(value, spec)[0], spec.time_unit or "ns")
        return f"{tip}\n{spec.time_note}" if spec.time_note else tip
    if kind == "cf_time" and spec.time_axis is not None:
        axis = spec.time_axis
        return f"{text} UTC\n{_number_copy_one(value, spec)} {axis.units} ({axis.calendar})"
    raw = _scalar_int(value, spec)[0]
    if kind == "time64":
        seconds, micro = raw >> 32, raw & 0xFFFF_FFFF
        if micro < 1_000_000:
            return (
                f"{text} UTC\n{seconds} s and {micro} µs since 1970-01-01 "
                "(PyTables Time64: (seconds << 32) | microseconds)"
            )
        return (
            f"{text} UTC\n{raw} seconds since 1970-01-01 (not a PyTables Time64 value: "
            f"its microsecond part is {micro:,})"
        )
    return f"{text} UTC\n{raw} seconds since 1970-01-01"


# ------------------------------------------------------------------------- copy texts
def _canon_elems(head: _Arr, pacer: _Pacer) -> list[str]:
    """Canonical texts of the elements of a 1-D array of at most FORMAT_SLICE elements."""
    pacer.take(int(head.shape[0]))
    kind = head.dtype.kind
    if kind == "f":
        return _float_auto(_native(head))
    if kind in "iu":
        return list(map(str, _native(head).tolist()))
    if kind == "b":
        return ["True" if b else "False" for b in head.tolist()]
    if kind == "c":
        native = _native(head)
        real = _float_auto(np.ascontiguousarray(native.real))
        imag = _float_auto(np.ascontiguousarray(native.imag))
        return [_join_complex(r, i) for r, i in zip(real, imag, strict=True)]
    if kind == "M":
        return timefmt.datetime_texts(head, _unit_precision(head))
    if kind == "m":
        return [t.replace(",", "") for t in timefmt.timedelta_texts(head)]
    if kind in "SUO":
        out: list[str] = []
        for x in head.tolist():
            if x is None:
                out.append("null")
            elif isinstance(x, (bytes, str)):
                out.append('"' + _copy_string(x).replace('"', '\\"') + '"')
            else:
                out.append(format_value(x, None, max_chars=ELEMENT_CHARS))
        return out
    if kind == "V" and head.dtype.names is None:
        return ["0x" + bytes(x).hex() for x in head.tolist()]
    return [format_value(head[i], None, max_chars=COPY_CELL_CHARS) for i in range(head.shape[0])]


class _Writer:
    """A text built from parts, with at most FORMAT_SLICE parts per ``str.join``, that stops
    after COPY_CELL_CHARS characters."""

    __slots__ = ("chars", "full", "parts")

    def __init__(self) -> None:
        self.parts: list[str] = []
        self.chars = 0
        self.full = False

    def add(self, text: str) -> None:
        if self.full:
            return
        room = COPY_CELL_CHARS - self.chars
        if len(text) > room:
            text = text[:room]
            self.full = True
        self.parts.append(text)
        self.chars += len(text)
        if len(self.parts) >= FORMAT_SLICE:
            self.parts = ["".join(self.parts)]

    def text(self) -> str:
        joined = "".join(self.parts)
        return joined + "…" if self.full else joined


def _canon_nested(arr: _Arr, pacer: _Pacer) -> str:
    """``[a, b, c]`` (nested for N-D) in full up to COPY_CELL_CHARS characters, then "…"."""
    if arr.ndim == 0:
        return _canon_elems(arr.reshape(1), pacer)[0]
    out = _Writer()

    def level(sub: _Arr) -> None:
        out.add("[")
        if sub.ndim == 1:
            n = int(sub.shape[0])
            for start in range(0, n, FORMAT_SLICE):
                if out.full:
                    return
                texts = _canon_elems(sub[start : start + FORMAT_SLICE], pacer)
                out.add((", " if start else "") + ", ".join(texts))
        else:
            for i in range(int(sub.shape[0])):
                if out.full:
                    return
                if i:
                    out.add(", ")
                level(sub[i])
        out.add("]")

    level(arr)
    return out.text()


def _copy_string(raw: object) -> str:
    if isinstance(raw, (bytes, bytearray)):
        data = bytes(raw)
        if len(data) > 4 * _COPY_TEXT_CAP:
            data = data[: 4 * _COPY_TEXT_CAP]
        text = data.decode("utf-8", "backslashreplace")
    else:
        text = str(raw)
    if len(text) > _COPY_TEXT_CAP:
        text = text[:_COPY_TEXT_CAP] + "…"
    return _copy_escape(text)


def _ref_copy(ref: RefLike | None, path: str | None) -> str:
    if ref is None or ref.kind == "null":
        return ""
    if ref.kind == "invalid":
        return "<invalid reference>"
    obj_type, region = _ref_parts(ref)
    if path is None or path in (NO_PATH, UNLOCATABLE):
        return f"<{obj_type} at address {ref.addr}>{region}"
    return _copy_escape(path) + region


def _copy_slice(
    values: _Arr,
    spec: ColumnSpec,
    *,
    refs: Sequence[RefLike] | None,
    paths: Mapping[int, str] | None,
    precision: str | None,
    pacer: _Pacer,
) -> list[str]:
    kind = spec.kind
    n = int(values.shape[0])
    if kind == "float":
        pacer.take(n)
        return _float_auto(_native(values))
    if kind == "int":
        pacer.take(n)
        return list(map(str, _as_ints(values, spec).tolist()))
    if kind == "bool":
        pacer.take(n)
        return ["True" if b else "False" for b in values.tolist()]
    if kind == "enum":
        pacer.take(n)
        out = []
        for v in _native(values).tolist():
            label = _enum_label(spec, v)
            out.append(str(v) if label is None else label)
        return out
    if kind == "bitfield":
        pacer.take(n)
        return _bitfield_texts(values)
    if kind == "complex":
        return _canon_elems(values, pacer)
    if kind == "text":
        return ["" if raw is None else _copy_string(raw) for raw in values.tolist()]
    if kind == "vlunicode":
        return [
            "" if e is None else _copy_escape(_code_points(e, None)[0]) for e in values.tolist()
        ]
    if kind == "pickled":
        return [f"<pickled object, {_pickled_bytes(e, None)} bytes>" for e in values.tolist()]
    if kind == "refused":
        return [""] * n
    if kind == "opaque":
        pacer.take(n)
        size = values.dtype.itemsize
        raw = np.ascontiguousarray(values).view(np.uint8).reshape(n, size)
        return ["0x" + bytes(row).hex() for row in raw]
    if kind == "array":
        return [_canon_nested(values[i], pacer) for i in range(n)]
    if kind == "vlen":
        return [_canon_nested(_element_array(e), pacer) for e in values.tolist()]
    if kind == "timedelta64":
        pacer.take(n)
        return [t.replace(",", "") for t in timefmt.timedelta_texts(values)]
    if kind == "pandas_timedelta":
        pacer.take(n)
        return [
            t.replace(",", "") for t in timefmt.timedelta_texts(_pandas_values(values, spec, "m"))
        ]
    if kind in _TIME_TEXT_KINDS:
        pacer.take(n)
        texts, styles = _time_block_for_copy(values, spec, precision)
        numeric = [i for i, style in enumerate(styles) if style & F_NUM]
        if numeric:
            numbers = _numbers_copy(values[np.asarray(numeric)], spec)
            for j, i in enumerate(numeric):
                texts[i] = numbers[j]
        return texts
    if kind in ("object_ref", "region_ref"):
        out = []
        for i in range(n):
            ref = refs[i] if refs is not None else None
            path = None if ref is None or paths is None else paths.get(ref.addr)
            out.append(_ref_copy(ref, path))
        return out
    return [""] * n


def _time_block_for_copy(values: _Arr, spec: ColumnSpec, precision: str | None) -> _Block:
    ctx = _Ctx(NumberFormat(), precision=precision)
    return _BLOCKS[spec.kind](values, spec, ctx)


def copy_texts(
    values: np.ndarray[Any, Any],
    spec: ColumnSpec,
    *,
    refs: Sequence[RefLike] | None = None,
    paths: Mapping[int, str] | None = None,
    precision: str | None = None,
    pace: bool = True,
) -> list[str]:
    """Canonical full-precision texts of a column block for Copy (any thread; the I/O thread's
    copy job), whatever the display format (contract 5.1.1); not yet TSV-quoted
    (:func:`tsv_field`). ``paths`` is the address → path snapshot the copy request carries: a
    reference whose address it lacks copies as ``<dataset at address N>``. ``pace`` False skips
    the :data:`FORMAT_PAUSE_S` pauses between slices (the worker's export, M5a 4.2.7); the
    slices themselves stay at most :data:`FORMAT_SLICE` elements, and the texts are the same."""
    rows = _column(values, spec)
    n = int(rows.shape[0])
    if n == 0:
        return []
    per_row = 1
    if spec.kind == "array":
        per_row = max(1, math.prod(int(d) for d in rows.shape[1:]))
    step = max(1, FORMAT_SLICE // per_row)
    pacer = _Pacer(pace)
    out: list[str] = []
    for start in range(0, n, step):
        part = rows[start : start + step]
        part_refs = None if refs is None else refs[start : start + step]
        out.extend(
            _copy_slice(part, spec, refs=part_refs, paths=paths, precision=precision, pacer=pacer)
        )
    return out
