"""Go to Row grammar (contract 4.2.2, 8.1.2): the 49 cases of the UX probe's
``ux07_goto_test.py`` [UX10], the test probe's 10**10 cases [TS1], locale separators [UX11], exact
arithmetic without floats, and inputs that must neither crash nor stall the parser."""

from __future__ import annotations

import contextlib
import random
import statistics
import time
from fractions import Fraction

import pytest

from tests.timing import ui_limit
from tinyh5.services import goto
from tinyh5.services.goto import GotoError, GotoTarget, parse_goto, parse_index, preview

N = 26_843_545_600  # /contig_200g's rows
TEN = 10**10
ERR = "ERR"

#: The UX probe's 49 cases: (text, keywords, row or ERR or None for "any", column or None).
UX_CASES: list[tuple[str, dict[str, object], int | str | None, int | str | None]] = [
    ("0", {}, 0, None),
    ("1e9", {}, 1_000_000_000, None),
    ("1E9", {}, 1_000_000_000, None),
    ("1.5e9", {}, 1_500_000_000, None),
    ("2.5E+3", {}, 2500, None),
    ("50%", {}, N // 2, None),
    ("0%", {}, 0, None),
    ("100%", {}, N - 1, None),
    ("33.3333%", {}, None, None),
    ("150%", {}, N - 1, None),
    ("1,000,000", {}, 1_000_000, None),
    ("1_000_000", {}, 1_000_000, None),
    ("1 000 000", {}, 1_000_000, None),
    ("1 000 000", {}, 1_000_000, None),
    ("1 000", {}, 1000, None),
    ("26’843’545’599", {}, N - 1, None),
    ("12,34,56,789", {}, 123_456_789, None),
    ("1.000.000", {"locale_group": "."}, 1_000_000, None),
    ("1.000.000", {}, ERR, None),
    ("٢٦٬٨٤٣", {}, 26_843, None),
    ("-1", {}, N - 1, None),
    ("−1", {}, N - 1, None),
    ("-0", {}, 0, None),
    ("end", {}, N - 1, None),
    ("last", {}, N - 1, None),
    ("end-5", {}, N - 6, None),
    ("END - 5", {}, N - 6, None),
    ("1e11", {}, N - 1, None),
    ("-1e11", {}, 0, None),
    ("0x10", {}, 16, None),
    ("1.5", {}, ERR, None),
    ("abc", {}, ERR, None),
    ("", {}, ERR, None),
    ("1,5", {"ncols": 50_000}, 1, 5),
    ("1000,5", {"ncols": 50_000}, 1000, 5),
    ("1000, 5", {"ncols": 50_000}, 1000, 5),
    ("1,000, 5", {"ncols": 50_000}, 1000, 5),
    ("1000; 5", {"ncols": 50_000}, 1000, 5),
    ("1,500", {}, 1500, None),
    ("12,5%", {"locale_decimal": ","}, N * 125 // 1000, None),
    ("1e9; -1", {"ncols": 50_000}, 1_000_000_000, 49_999),
    ("5; value", {"columns": ("id", "value", "flag")}, 5, "value"),
    ("5; VALUE", {"columns": ("id", "value", "flag")}, 5, "value"),
    ("5; pos.x", {"columns": ("id", "pos.x", "pos.y")}, 5, "pos.x"),
    ("5; nope", {"columns": ("id",)}, ERR, None),
    ("5; 1", {"columns": ("id", "value")}, 5, "value"),
    ("5; 7", {}, ERR, None),
    ("1,500", {"ncols": 50_000}, 1500, None),
    ("1e9; 60000", {"ncols": 50_000}, 1_000_000_000, 49_999),
]


def test_the_ux_probe_has_49_cases() -> None:
    assert len(UX_CASES) == 49


@pytest.mark.parametrize(("text", "kw", "row", "col"), UX_CASES)
def test_ux_probe_cases(
    text: str, kw: dict[str, object], row: int | str | None, col: int | str | None
) -> None:
    if row == ERR:
        with pytest.raises(GotoError):
            parse_goto(text, N, **kw)  # type: ignore[arg-type]
        return
    target = parse_goto(text, N, **kw)  # type: ignore[arg-type]
    assert isinstance(target, GotoTarget)
    assert type(target.row) is int
    if row is not None:
        assert target.row == row
    if col is not None:
        assert target.column == col


def test_ux_probe_messages_and_notes() -> None:
    """The prototype's strings, verbatim (4.2.2)."""
    assert parse_goto("150%", N).note == "More than 100%: goes to the last row."
    assert parse_goto("1e11", N).note == "Past the end: goes to the last row, 26,843,545,599."
    assert parse_goto("-1e11", N).note == "Before the first row: goes to row 0."
    target = parse_goto("1e9; 60000", N, ncols=50_000)
    assert target.note == "Past the end: goes to the last column, 49,999."
    assert parse_goto("1e9", N).note is None
    cases = {
        "1.5": "Row numbers are whole numbers; '1.5' is not.",
        "abc": "'abc' is not a row number.",
        "": "Type a row number, 1e9, 50%, or -1 for the last row.",
        "   ": "Type a row number, 1e9, 50%, or -1 for the last row.",
        "1.000.000": "'1.000.000' is not a row number.",
        "5; 7": "This dataset has one column: type a row only.",
        "-5%": "A percentage is between 0% and 100%.",
        "5;": "Type a column after the separator, or remove it.",
        "-": "Type a row number.",
    }
    for text, message in cases.items():
        with pytest.raises(GotoError) as info:
            parse_goto(text, N)
        assert str(info.value) == message, text
    with pytest.raises(GotoError, match=r"^No column named 'nope'\.$"):
        parse_goto("5; nope", N, columns=("id",))
    with pytest.raises(GotoError, match=r"^This dataset has no rows\.$"):
        parse_goto("0", 0)
    with pytest.raises(GotoError, match=r"^This dataset has no columns\.$"):
        parse_goto("0; 0", 5, ncols=0)
    assert issubclass(GotoError, ValueError)


def test_33_percent_rounds_down_exactly() -> None:
    """``33.3333%`` of 26,843,545,600 rows is the floor of the exact rational."""
    expected = Fraction(333_333, 10_000) * N // 100
    assert parse_goto("33.3333%", N).row == int(expected)


# -- TS1: 10**10 rows -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "row"),
    [
        ("0", 0),
        ("1e9", 10**9),
        ("1E9", 10**9),
        ("9999999999", TEN - 1),
        ("1e10", TEN - 1),
        ("-1", TEN - 1),
        ("100%", TEN - 1),
        ("0%", 0),
        ("1,000", 1000),
        ("1_000", 1000),
        ("0x10", 16),
        ("9.999999999e9", TEN - 1),
        # floor(p × n / 100), the binding grammar of 4.2.2 (the prototype's docstring and the
        # UX probe's "50%" case); TS1's own prototype used n - 1 and expected 4,999,999,999
        # and 3,329,999,999 here (reported to the lead).
        ("50%", TEN // 2),
        ("33.3%", 3_330_000_000),
    ],
)
def test_ts1_cases_at_ten_billion_rows(text: str, row: int) -> None:
    assert parse_goto(text, TEN).row == row


def test_ts1_past_the_end_clamps_with_a_note_and_halves_are_refused() -> None:
    target = parse_goto("1e10", TEN)
    assert target.row == TEN - 1
    assert target.note == "Past the end: goes to the last row, 9,999,999,999."
    with pytest.raises(GotoError, match=r"whole numbers; '9999999998\.5' is not"):
        parse_goto("9999999998.5", TEN)


def test_rows_beyond_doubles_are_exact() -> None:
    """2**53 + 1 and 2**63 - 2 survive every notation (a double would lose the last digit)."""
    n = 2**63 - 1
    for row in (2**53 + 1, 2**63 - 2, 9_007_199_254_740_993):
        assert parse_goto(str(row), n).row == row
        assert parse_goto(f"{row:,}", n).row == row
        assert parse_goto(f"{row:_}", n).row == row
        assert parse_goto(hex(row), n).row == row
        assert parse_goto(f"-{n - row}", n).row == row
    assert parse_goto("9.223372036854775806e18", n).row == 2**63 - 2
    assert parse_goto("end", n).row == 2**63 - 2
    assert parse_goto("end-1", n).row == 2**63 - 3
    assert parse_goto("100%", n).row == n - 1


def test_random_rows_round_trip_through_every_notation() -> None:
    rnd = random.Random(11)
    for _ in range(2_000):
        row = rnd.randrange(TEN)
        assert parse_goto(f"{row:,}", TEN).row == row
        assert parse_goto(str(row), TEN).row == row
        assert parse_goto(f"{row:_}", TEN).row == row
        assert parse_goto(f"-{TEN - row}", TEN).row == row
        assert parse_goto(f"end-{TEN - 1 - row}", TEN).row == row


# -- locales [UX11] -------------------------------------------------------------------------------

LOCALES = {
    # name: (group, decimal, digits of 26,843,545,599 as QLocale formats them)
    "de_DE": (".", ",", "26.843.545.599"),
    "de_CH": ("’", ".", "26’843’545’599"),
    "fr_FR": (" ", ",", "26 843 545 599"),
    "hi_IN": (",", ".", "26,84,35,45,599"),
    "ar_EG": (
        "٬",
        "٫",
        "٢٦٬٨٤٣٬٥٤٥٬٥٩٩",
    ),
}


@pytest.mark.parametrize("name", sorted(LOCALES))
def test_locale_grouped_numbers(name: str) -> None:
    group, decimal, text = LOCALES[name]
    target = parse_goto(text, N, locale_group=group, locale_decimal=decimal)
    assert target.row == N - 1
    assert target.note is None


@pytest.mark.parametrize(
    ("name", "text", "row"),
    [
        ("de_DE", "12,5%", N * 125 // 1000),
        ("de_DE", "1.000", 1000),
        ("de_DE", "1.000.000; 3", 1_000_000),
        ("fr_FR", "12,5 %", N * 125 // 1000),
        ("fr_FR", "1 000", 1000),
        ("de_CH", "1’000", 1000),
        ("de_CH", "12.5%", N * 125 // 1000),
        ("hi_IN", "1,00,000", 100_000),
        ("ar_EG", "١٢٫٥%", N * 125 // 1000),
        ("ar_EG", "٥٠%", N // 2),
    ],
)
def test_locale_decimals_and_groups(name: str, text: str, row: int) -> None:
    group, decimal, _ = LOCALES[name]
    assert parse_goto(text, N, ncols=10, locale_group=group, locale_decimal=decimal).row == row


def test_dot_groups_only_in_dot_locales() -> None:
    with pytest.raises(GotoError):
        parse_goto("1.000.000", N)
    with pytest.raises(GotoError):  # en_US: 1.000 is one and a decimal fraction of zero ...
        parse_goto("1.001", N)
    assert parse_goto("1.000", N).row == 1  # ... and a whole 1.000 is row 1
    assert parse_goto("1.000", N, locale_group=".").row == 1000


# -- no float on the path --------------------------------------------------------------------------


def test_no_float_on_the_path(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_float(*args: object) -> float:
        raise AssertionError(f"float{args} called in tinyh5.services.goto")

    monkeypatch.setattr(goto, "float", no_float, raising=False)
    texts = [
        "0", "1e9", "1.5e9", "2.5E+3", "50%", "33.3333%", "12,34,56,789", "-1", "end-5",
        "0x10", "1,000, 5", "1e9; -1", "150%", "9.999999999e9", str(2**63 - 2), "1e400",
    ]  # fmt: skip
    for text in texts:
        parse_goto(text, N, ncols=50_000)
    assert parse_index("987", 2**31) == (987, None)
    assert preview(parse_goto("1e9; 7", N, ncols=10)) == "Row 1,000,000,000 · Column 7"


# -- robustness: no crash, no stall ---------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "1e999999999",
        "1E+999999999999999999999999",
        "9" * 150,
        "0x" + "f" * 150,
        "1" + "0" * 180 + "%",
        "end-1e999999999",
        "-1e999999999",
    ],
)
def test_huge_numbers_clamp_at_once(text: str) -> None:
    """Folded, never built: 10**999999999 would take seconds and gigabytes."""
    samples = []
    for _ in range(5):
        t0 = time.perf_counter()
        target = parse_goto(text, N)
        samples.append((time.perf_counter() - t0) * 1000.0)
    assert target.row in (0, N - 1)
    assert target.note is not None
    assert statistics.median(samples) <= ui_limit(1.0)


@pytest.mark.parametrize(
    ("text", "row"),
    [("0e999999999", 0), ("0.0e-999999999", 0), ("1e-999999999%", 0), ("1e999999999%", N - 1)],
)
def test_tiny_and_zero_magnitudes(text: str, row: int) -> None:
    assert parse_goto(text, N).row == row


@pytest.mark.parametrize(
    "text",
    [
        "1e-999999999",
        "1.5e-400",
        "1" + "0" * 50 + ".5",
        "1²",
        "²",
        "0x_",
        "0x",
        "0xg",
        "1e",
        ".",
        "e5",
        "--1",
        "1,,000",
        "1__000",
        ",000",
        "1,0000",
        "1234,567",
        "end-1.5",
        "end-x",
        "end+5",
        "%",
        "x%",
        "1\x00",
        "\ud800",
        "1" * 201,
        "nan",
        "inf",
        "1e9.5",
    ],
)
def test_text_that_names_no_row_raises_goto_error(text: str) -> None:
    with pytest.raises(GotoError) as info:
        parse_goto(text, N)
    message = str(info.value)
    assert message
    assert "\x00" not in message
    assert "\ud800" not in message
    assert len(message) < 120


def test_messages_escape_what_the_user_pasted() -> None:
    with pytest.raises(GotoError) as info:
        parse_goto("12\x07", N)
    assert str(info.value) == "'12\\x07' is not a row number."


def test_column_names_are_matched_exactly_then_without_case() -> None:
    columns = ("Value", "value", "pos.x", "naïve")
    assert parse_goto("1; value", 10, columns=columns).column == "value"
    assert parse_goto("1; Value", 10, columns=columns).column == "Value"
    with pytest.raises(GotoError, match="No column named 'VALUE'"):  # two case-folded matches
        parse_goto("1; VALUE", 10, columns=columns)
    assert parse_goto("1; NAÏVE", 10, columns=columns).column == "naïve"
    assert parse_goto("1; -1", 10, columns=columns).column == "naïve"
    assert parse_goto("1; 50%", 10, columns=columns).column == "pos.x"
    target = parse_goto("1; 9", 10, columns=columns)
    assert target.column == "naïve"
    assert target.note == "Past the end: goes to the last column, 3."


# -- parse_index (slider fields of dimensions longer than 2**31 - 1) -------------------------------


def test_parse_index() -> None:
    n = 2**31
    assert parse_index("987", n) == (987, None)
    assert parse_index("-1", n) == (n - 1, None)
    assert parse_index("50%", n) == (n // 2, None)
    assert parse_index("end", n) == (n - 1, None)
    assert parse_index("1e12", n) == (n - 1, "Past the end: goes to the last index, 2,147,483,647.")
    assert parse_index("-1e12", n) == (0, "Before the first index: goes to index 0.")
    assert parse_index("2.147.483.647", n, locale_group=".") == (n - 1, None)
    assert parse_index("7", 10, what="time") == (7, None)
    with pytest.raises(GotoError, match=r"^Type an index number\.$"):
        parse_index("  ", n)
    with pytest.raises(GotoError, match=r"^'abc' is not an index number\.$"):
        parse_index("abc", n)
    with pytest.raises(GotoError, match=r"^Index numbers are whole numbers; '1.5' is not\.$"):
        parse_index("1.5", n)
    with pytest.raises(GotoError, match=r"^There is no index to go to\.$"):
        parse_index("0", 0)
    with pytest.raises(GotoError, match="too long"):
        parse_index("1" * 201, n)
    assert type(parse_index("12", n)[0]) is int


# -- preview --------------------------------------------------------------------------------------


def test_preview() -> None:
    assert preview(GotoTarget(1_000_000_000, 49_999)) == "Row 1,000,000,000 · Column 49,999"
    assert preview(GotoTarget(5, None)) == "Row 5"
    assert preview(GotoTarget(5, "pos.x"), columns_label="Field") == "Row 5 · Field pos.x"
    clamped = parse_goto("1e11", N)
    assert preview(clamped) == (
        "Row 26,843,545,599 — Past the end: goes to the last row, 26,843,545,599."
    )
    assert preview(GotoTarget(1, "tab\there")) == "Row 1 · Column tab\\there"


# -- cost -----------------------------------------------------------------------------------------


def test_parsing_every_keystroke_is_cheap() -> None:
    """Typing ``26,843,545,599; value`` one key at a time: 4.4 µs median per parse [UX10]."""
    text = "26,843,545,599; value"
    columns = ("id", "value")
    samples = []
    for _ in range(200):
        for k in range(1, len(text) + 1):
            t0 = time.perf_counter_ns()
            with contextlib.suppress(GotoError):
                parse_goto(text[:k], N, columns=columns)
            samples.append(time.perf_counter_ns() - t0)
    median_ms = statistics.median(samples) / 1e6
    assert median_ms <= ui_limit(0.05), f"median {median_ms * 1000:.1f} µs"


def test_numpy_extents_give_python_ints() -> None:
    import numpy as np

    target = parse_goto("-1; -1", np.int64(TEN), ncols=np.int64(10**6))  # type: ignore[arg-type]
    assert (target.row, target.column) == (TEN - 1, 10**6 - 1)
    assert type(target.row) is int
    assert type(target.column) is int
    assert type(parse_index("end", np.int64(5))[0]) is int  # type: ignore[arg-type]
