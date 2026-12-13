"""Go to Row: the grammar of the go bar's field and of large slider index fields (Qt-free).

Port of the UX probe's prototype (49 of 49 cases; 4.4 µs median per parse [UX10]). Every
function is pure and runs on the UI thread on each keystroke.

Grammar (case-insensitive, surrounding spaces ignored)::

    target  := row [ (";" | "," SPACE+ | ",") column ]
    row     := number | percent | end
    number  := ["-" | "−"] ( digits-with-groups | decimal-exponent | "0x" hex )
    percent := decimal "%"                      (0-100, clamped)
    end     := ("end" | "last") [ "-" digits ]  (end-5 = 5 rows before the last)
    column  := number | percent | end | field-name   (field names only for compound grids)

* Rows and columns are 0-based, as in h5py/NumPy and the index column; a leading minus counts
  from the end (-1 is the last row), as NumPy does.
* Group separators: "_", "'", "’", U+00A0, U+202F, U+2009, U+066C and a plain space between
  digit groups; "," when the digits after it are exactly three ("1,000,000", Indian
  "12,34,56,789"); "." only when the locale's group separator is "." ("1.000.000" in de_DE).
  Unicode decimal digits (Arabic-Indic, full-width...) are accepted.
* A comma that does not start a three-digit group separates the row from the column
  ("1000,5", "1000, 5"); ";" always does.
* Decimal/exponent forms must name a whole row ("1e9", "1.5e9", "2.5E+3" ok; "1.5" is not).
  The locale's decimal comma is accepted in percentages ("12,5%").
* Percent p of n rows -> floor(p * n / 100), clamped to n - 1 (exact rational arithmetic).
* Out of range values clamp to the first/last row and say so (``note``), they never fail.

No float is on any path: numbers are exact ``int``/``Fraction`` values built from the digits
(rule 0.12 [TS1]); a number far beyond any extent (an exponent of 10**9, more than 40 digits)
is folded to a bound instead of being built, so no keystroke can make the parser slow.
"""

from __future__ import annotations

import operator
import re
import unicodedata
from dataclasses import dataclass
from fractions import Fraction
from typing import Final

from tinyh5.services.describe import display_text

__all__ = ["GotoError", "GotoTarget", "parse_goto", "parse_index", "preview"]

#: Spaces that group digits: no-break, narrow no-break (fr_FR), thin and plain spaces.
_SPACES: Final = "    "
#: Group separators accepted in every locale (de_CH U+2019, ar_EG U+066C [UX11]).
_ALWAYS_GROUP: Final = "_'’٬" + _SPACES
_MINUS: Final = "-−"
_ASCII_DIGITS: Final = frozenset("0123456789")
_END_RE: Final = re.compile(r"^(end|last)\s*(?:[-−]\s*(\S+))?$", re.IGNORECASE)
_HEX_RE: Final = re.compile(r"^0x[0-9a-f_]+$", re.IGNORECASE)
_DEC_RE: Final = re.compile(
    r"^(?P<int>[0-9]*)(?:\.(?P<frac>[0-9]*))?(?:e(?P<exp>[+\-]?[0-9]+))?$", re.IGNORECASE
)
_DECIMAL_COMMA_RE: Final = re.compile(r"[0-9]+,[0-9]+")
#: Longest text parsed: far more than any row number needs, and short enough that building the
#: number is instant (Python refuses ``int()`` of more than 4,300 decimal digits).
_MAX_TEXT: Final = 200
#: Numbers of more than this many digits are beyond every extent (2**63 - 1 has 19 digits).
_HUGE_DIGITS: Final = 40
_HUGE: Final = Fraction(10**_HUGE_DIGITS)
_HUGE_FRACTIONAL: Final = Fraction(2 * 10**_HUGE_DIGITS + 1, 2)
_TINY: Final = Fraction(1, 10 ** (_HUGE_DIGITS + 1))


class GotoError(ValueError):
    """The text names no row; ``str(error)`` is the user-facing sentence."""


@dataclass(frozen=True, slots=True)
class GotoTarget:
    """Where Go to Row goes."""

    row: int
    column: int | str | None  #: index, dotted field name, or None (keep the current column)
    note: str | None = None  #: "Past the end: goes to the last row, 26,843,545,599."


def _a(word: str) -> str:
    return f"an {word}" if word[:1] in "aeiou" else f"a {word}"


def _shown(text: str) -> str:
    """User text quoted in a message, safe to show (control characters escaped)."""
    return display_text(text.strip())


def _digits_ascii(text: str) -> str:
    """Unicode decimal digits -> ASCII (Arabic-Indic, full-width...)."""
    if text.isascii():
        return text
    out = []
    for ch in text:
        if ch.isdecimal():
            out.append(str(unicodedata.decimal(ch)))
        else:
            out.append(ch)
    return "".join(out)


def _strip_groups(text: str, locale_group: str) -> str | None:
    """Digits with group separators -> plain digits, or None when the grouping is invalid."""
    seps = set(_ALWAYS_GROUP)
    if locale_group == ".":
        seps.add(".")
    groups: list[str] = []
    current = ""
    for ch in text:
        if ch in _ASCII_DIGITS:
            current += ch
        elif ch == "," or ch in seps:
            if not current:
                return None
            groups.append(current)
            current = ""
        else:
            return None
    if not current:
        return None
    groups.append(current)
    if len(groups) == 1:
        return groups[0]
    if "," in text:  # comma groups: last group 3 digits, earlier ones 2 or 3 (Indian lakh/crore)
        if (
            len(groups[-1]) != 3
            or not all(len(g) in (2, 3) for g in groups[1:-1])
            or len(groups[0]) > 3
        ):
            return None
    elif any(len(g) != 3 for g in groups[1:]) or len(groups[0]) > 3:
        return None
    return "".join(groups)


def _scaled(digits: str, exponent: int) -> Fraction:
    """``int(digits) * 10**exponent`` exactly, with magnitudes far outside every extent folded
    to a bound that keeps the answer (past the end, not whole, or below one row of a
    percentage)."""
    digits = digits.lstrip("0")
    if not digits:
        return Fraction(0)
    stripped = digits.rstrip("0")
    exponent += len(digits) - len(stripped)
    digits = stripped  # ends in a non-zero digit: whole exactly when exponent >= 0
    magnitude = len(digits) + exponent  # the value lies in [10**(magnitude - 1), 10**magnitude)
    if magnitude > _HUGE_DIGITS:
        return _HUGE if exponent >= 0 else _HUGE_FRACTIONAL
    if magnitude < -_HUGE_DIGITS:
        return _TINY
    if exponent >= 0:
        return Fraction(int(digits) * 10**exponent)
    return Fraction(int(digits), 10**-exponent)


def _number(text: str, what: str, *, locale_group: str, locale_decimal: str) -> Fraction:
    """A signed exact number from one token (no %), or GotoError."""
    t = _digits_ascii(text.strip())
    neg = False
    if t and t[0] in _MINUS:
        neg, t = True, t[1:].strip()
    if not t:
        raise GotoError(f"Type {_a(what)} number.")
    if _HEX_RE.match(t):
        hex_digits = t[2:].replace("_", "")
        if not hex_digits:
            raise GotoError(f"'{_shown(text)}' is not {_a(what)} number.")
        value = Fraction(int(hex_digits, 16))
    else:
        plain = _strip_groups(t, locale_group)
        if plain is not None:
            value = _scaled(plain, 0)
        else:
            dec = t.replace(locale_decimal, ".") if locale_decimal not in (".", ",") else t
            m = _DEC_RE.match(dec)
            if m is None or not (m["int"] or m["frac"]):
                raise GotoError(f"'{_shown(text)}' is not {_a(what)} number.")
            frac = m["frac"] or ""
            exponent = int(m["exp"]) if m["exp"] else 0
            value = _scaled(m["int"] + frac, exponent - len(frac))
    return -value if neg else value


def _clamp(value: Fraction, n: int, what: str) -> tuple[int, str | None]:
    v = int(value)
    if v < 0:
        return 0, f"Before the first {what}: goes to {what} 0."
    if v > n - 1:
        return n - 1, f"Past the end: goes to the last {what}, {n - 1:,}."
    return v, None


def _index(
    text: str, n: int, what: str, *, locale_group: str, locale_decimal: str
) -> tuple[int, str | None]:
    """Resolve one row/column token against an extent ``n >= 1``; returns (index, note)."""
    t = text.strip()
    m = _END_RE.match(t)
    if m:
        back = Fraction(0)
        if m.group(2):
            back = _number(
                m.group(2), what, locale_group=locale_group, locale_decimal=locale_decimal
            )
            if back.denominator != 1 or back < 0:
                raise GotoError(f"'{_shown(t)}' is not {_a(what)} number.")
        return _clamp(Fraction(n - 1) - back, n, what)
    if t.endswith("%"):
        body = t[:-1].strip()
        if (
            locale_decimal == ","
            and body.count(",") == 1
            and _DECIMAL_COMMA_RE.fullmatch(_digits_ascii(body))
        ):
            body = body.replace(",", ".")
        p = _number(body, what, locale_group="", locale_decimal=locale_decimal)
        if p < 0:
            raise GotoError("A percentage is between 0% and 100%.")
        note = None
        if p > 100:
            p, note = Fraction(100), f"More than 100%: goes to the last {what}."
        return min(int(p * n / 100), n - 1), note  # floor of an exact rational
    value = _number(t, what, locale_group=locale_group, locale_decimal=locale_decimal)
    if value.denominator != 1:
        raise GotoError(f"{what.capitalize()} numbers are whole numbers; '{_shown(t)}' is not.")
    if value < 0:
        value = n + value  # -1 -> the last one
    return _clamp(value, n, what)


def _split(text: str) -> tuple[str, str | None]:
    if ";" in text:
        row, col = text.split(";", 1)
        return row, col
    m = re.search(r",\s+", text)
    if m:
        return text[: m.start()], text[m.end() :]
    return text, None


def parse_index(
    text: str,
    n: int,
    *,
    what: str = "index",
    locale_group: str = ",",
    locale_decimal: str = ".",
) -> tuple[int, str | None]:
    """One index of an extent of ``n`` (a slider's field for dimensions longer than 2**31 - 1):
    the row grammar without a column; returns ``(index, note)``. Out-of-range values clamp with
    a note; text that names no index raises :class:`GotoError`."""
    n = operator.index(n)
    if n < 1:
        raise GotoError(f"There is no {what} to go to.")
    t = text.strip()
    if not t:
        raise GotoError(f"Type {_a(what)} number.")
    if len(t) > _MAX_TEXT:
        raise GotoError(f"That is too long for {_a(what)} number.")
    return _index(t, n, what, locale_group=locale_group, locale_decimal=locale_decimal)


def parse_goto(
    text: str,
    nrows: int,
    *,
    ncols: int | None = None,
    columns: tuple[str, ...] = (),
    locale_group: str = ",",
    locale_decimal: str = ".",
) -> GotoTarget:
    """Parse ``text`` for a grid of ``nrows`` rows and ``ncols`` columns (a matrix) or the
    dotted leaf names ``columns`` (a compound). Raises :class:`GotoError` with the sentence to
    show when the text names no row."""
    nrows = operator.index(nrows)
    if ncols is not None:
        ncols = operator.index(ncols)
    if nrows < 1:
        raise GotoError("This dataset has no rows.")
    t = text.strip()
    if not t:
        raise GotoError("Type a row number, 1e9, 50%, or -1 for the last row.")
    if len(t) > _MAX_TEXT:
        raise GotoError("That is too long for a row number.")
    kw = {"locale_group": locale_group, "locale_decimal": locale_decimal}
    row_text, col_text = _split(t)
    try:
        row, note = _index(row_text, nrows, "row", **kw)
    except GotoError:
        # A comma that is not a group separator separates row and column ("1000,5").
        if col_text is None and "," in t:
            row_text, col_text = t.split(",", 1)
            row, note = _index(row_text, nrows, "row", **kw)
        else:
            raise
    column: int | str | None = None
    if col_text is not None:
        c = col_text.strip()
        if not c:
            raise GotoError("Type a column after the separator, or remove it.")
        if columns:
            if c in columns:
                column = c
            else:
                folded = c.casefold()
                matches = [name for name in columns if name.casefold() == folded]
                if len(matches) == 1:
                    column = matches[0]
                else:
                    try:
                        ci, cnote = _index(c, len(columns), "column", **kw)
                    except GotoError:
                        raise GotoError(f"No column named '{_shown(c)}'.") from None
                    column, note = columns[ci], note or cnote
        elif ncols is not None and ncols >= 1:
            ci, cnote = _index(c, ncols, "column", **kw)
            column, note = ci, note or cnote
        elif ncols is not None and ncols < 1:
            raise GotoError("This dataset has no columns.")
        else:
            raise GotoError("This dataset has one column: type a row only.")
    return GotoTarget(row, column, note)


def preview(target: GotoTarget, *, columns_label: str = "Column") -> str:
    """The live line under the field: what Return will do, e.g. ``"Row 1,000,000,000 ·
    Column 49,999"``, followed by `` — {note}`` when the target was clamped."""
    text = f"Row {target.row:,}"
    if target.column is not None:
        if isinstance(target.column, str):
            col = display_text(target.column)
        else:
            col = f"{target.column:,}"
        text += f" · {columns_label} {col}"
    return text + (f" — {target.note}" if target.note else "")
