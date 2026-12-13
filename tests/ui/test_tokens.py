"""Design tokens: every text/background pair meets WCAG 2.2 AA; spacing stays on the 8 px grid.

Pure Python: no QApplication. Any new colour pair used by M2 code is added to ``PAIRS``
(contract 5.1); the banner and error-state pairs are at the end.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

from tinyh5.ui.theme.tokens import (
    DARK,
    LIGHT,
    PALETTES,
    TOKEN_NAMES,
    Palette,
    Space,
    ThemeName,
    Type,
)

TEXT, UI = 4.5, 3.0  # WCAG 1.4.3 (body text) and 1.4.11 (icons, boundaries, focus)
REPO = Path(__file__).resolve().parents[2]
UI_DIR = REPO / "tinyh5" / "ui"


def _lin(c8: int) -> float:
    c = c8 / 255
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def luminance(hex_: str) -> float:
    r, g, b = (int(hex_[i : i + 2], 16) for i in (1, 3, 5))
    return 0.2126 * _lin(r) + 0.7152 * _lin(g) + 0.0722 * _lin(b)


def contrast(a: str, b: str) -> float:
    hi, lo = sorted((luminance(a), luminance(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


PAIRS = [
    ("text", "window", TEXT),
    ("text", "base", TEXT),
    ("text", "alternate_base", TEXT),
    ("secondary_text", "window", TEXT),
    ("secondary_text", "base", TEXT),
    ("secondary_text", "alternate_base", TEXT),
    ("secondary_text", "selection_inactive", TEXT),
    ("accent_fg", "window", TEXT),
    ("accent_fg", "base", TEXT),
    ("accent_fg", "alternate_base", TEXT),
    ("accent_text", "accent", TEXT),
    ("selection_text", "selection", TEXT),
    ("selection_secondary_text", "selection", TEXT),
    ("selection_inactive_text", "selection_inactive", TEXT),
    ("error", "base", TEXT),
    ("error", "window", TEXT),
    ("error", "error_bg", TEXT),
    ("text", "error_bg", TEXT),
    ("warning", "base", TEXT),
    ("warning", "window", TEXT),
    ("warning", "warning_bg", TEXT),
    ("text", "warning_bg", TEXT),
    ("success", "base", TEXT),
    ("success", "window", TEXT),
    ("success", "success_bg", TEXT),
    ("tooltip_text", "tooltip_bg", TEXT),
    ("icon", "window", UI),
    ("icon", "base", UI),
    ("icon", "alternate_base", UI),
    ("icon", "selection_inactive", UI),
    ("control_border", "base", UI),
    ("control_border", "window", UI),
    ("focus_ring", "window", UI),
    ("focus_ring", "base", UI),
    ("focus_ring", "alternate_base", UI),
    ("focus_ring", "selection_inactive", UI),
    ("accent", "base", UI),
    ("accent", "window", UI),
    # M2 widgets (ui/widgets/banner.py, states.py): the banner's close icon on its fills, the
    # banner focus ring on its fills, the error-state hint on the panel backgrounds.
    ("icon", "error_bg", UI),
    ("icon", "warning_bg", UI),
    ("focus_ring", "error_bg", UI),
    ("focus_ring", "warning_bg", UI),
    ("error", "alternate_base", TEXT),
    ("warning", "alternate_base", TEXT),
]

#: Values from contract 5.1 (light, dark): the table and the tokens must not drift apart.
DOCUMENTED = {
    "window": ("#f5f6f8", "#1e2024"),
    "base": ("#ffffff", "#16171a"),
    "alternate_base": ("#f6f7f9", "#1b1d20"),
    "text": ("#1a1d21", "#e6e8eb"),
    "secondary_text": ("#5c6470", "#9aa2ad"),
    "disabled_text": ("#a0a6af", "#5e656e"),
    "accent": ("#2f6bdb", "#2f6bdb"),
    "accent_text": ("#ffffff", "#ffffff"),
    "accent_fg": ("#2f6bdb", "#7daaff"),
    "border": ("#dcdfe4", "#2d3036"),
    "control_border": ("#838b97", "#6c7480"),
    "focus_ring": ("#2f6bdb", "#7daaff"),
    "selection": ("#2f6bdb", "#2f6bdb"),
    "selection_text": ("#ffffff", "#ffffff"),
    "selection_secondary_text": ("#ffffff", "#ffffff"),
    "selection_inactive": ("#e2e6ec", "#2b2f36"),
    "selection_inactive_text": ("#1a1d21", "#e6e8eb"),
    "icon": ("#4d5562", "#aeb5bf"),
    "error": ("#c42b2b", "#ff7b7b"),
    "error_bg": ("#fdeeee", "#3b1f21"),
    "warning": ("#8c5a00", "#e5a83b"),
    "warning_bg": ("#fff5df", "#3a2f18"),
    "success": ("#1e7a3f", "#4fc27f"),
    "success_bg": ("#eaf6ee", "#173222"),
    "skeleton": ("#e8ebef", "#26292e"),
    "tooltip_bg": ("#2a2e34", "#30343b"),
    "tooltip_text": ("#f5f6f8", "#e6e8eb"),
}


def test_contrast_reference_values() -> None:
    assert round(contrast("#000000", "#ffffff"), 2) == 21.0
    assert round(contrast("#767676", "#ffffff"), 2) == 4.54


@pytest.mark.parametrize("theme", sorted(PALETTES))
@pytest.mark.parametrize(("fg", "bg", "need"), PAIRS)
def test_pair_meets_wcag_aa(theme: ThemeName, fg: str, bg: str, need: float) -> None:
    pal = PALETTES[theme]
    ratio = contrast(getattr(pal, fg), getattr(pal, bg))
    assert ratio >= need, f"{theme}: {fg} on {bg} is {ratio:.2f}:1, needs {need}:1"


#: The colour pairs the data grid adds to the table (M3 contract 4.4.2): ERROR, WARN, LINK and
#: SPECIAL/MUTED cell texts on the zebra stripe, and the current cell's ring on a selected cell;
#: the measured ratios (light, dark) [critic-spec contrast.out].
GRID_PAIRS: dict[tuple[str, str], tuple[float, float]] = {
    ("error", "alternate_base"): (5.26, 6.73),
    ("warning", "alternate_base"): (5.48, 8.04),
    ("accent_fg", "alternate_base"): (4.61, 7.29),
    ("secondary_text", "alternate_base"): (5.58, 6.55),
    ("selection_text", "selection"): (4.94, 4.94),
}


@pytest.mark.parametrize("theme", sorted(PALETTES))
@pytest.mark.parametrize(("fg", "bg"), sorted(GRID_PAIRS))
def test_grid_pairs_meet_text_contrast(theme: ThemeName, fg: str, bg: str) -> None:
    pal = PALETTES[theme]
    ratio = contrast(getattr(pal, fg), getattr(pal, bg))
    assert ratio >= TEXT, f"{theme}: {fg} on {bg} is {ratio:.2f}:1, needs {TEXT}:1"
    light, dark = GRID_PAIRS[(fg, bg)]
    assert round(ratio, 2) == (light if theme == "light" else dark)
    assert (fg, bg, TEXT) in PAIRS  # part of the table every theme change is checked against


def test_grid_ring_on_a_selected_cell_needs_selection_text() -> None:
    """``focus_ring`` on ``selection`` is 1.00:1 (light) and 2.13:1 (dark): a ring in that colour
    vanishes on the selected current cell, so the grid draws it in ``selection_text`` there
    (4.94:1); unselected cells keep ``focus_ring`` (3:1 on base and the zebra stripe), and an
    unfocused grid a 1 px ``secondary_text`` ring (4.5:1 on base, zebra and inactive selection)."""
    for pal in PALETTES.values():
        assert contrast(pal.focus_ring, pal.selection) < UI
        assert contrast(pal.selection_text, pal.selection) >= UI
        for bg in ("base", "alternate_base"):
            assert contrast(pal.focus_ring, getattr(pal, bg)) >= UI
        for bg in ("base", "alternate_base", "selection_inactive"):
            assert contrast(pal.secondary_text, getattr(pal, bg)) >= TEXT
    assert round(contrast(LIGHT.focus_ring, LIGHT.selection), 2) == 1.0
    assert round(contrast(DARK.focus_ring, DARK.selection), 2) == 2.13


def test_documented_ratios_reproduce() -> None:
    """Spot values of the contract's 5.1 table (measured report, fact H7)."""
    assert round(contrast(LIGHT.text, LIGHT.base), 2) == 16.91
    assert round(contrast(LIGHT.accent_fg, LIGHT.window), 2) == 4.57
    assert round(contrast(DARK.text, DARK.window), 2) == 13.29
    assert round(contrast(LIGHT.error, LIGHT.error_bg), 2) == 5.00
    assert round(contrast(DARK.focus_ring, DARK.base), 2) == 7.74


@pytest.mark.parametrize("theme", sorted(PALETTES))
def test_tokens_are_opaque_hex(theme: ThemeName) -> None:
    pal: Palette = PALETTES[theme]
    for name in TOKEN_NAMES:
        assert re.fullmatch(r"#[0-9a-f]{6}", getattr(pal, name)), name


def test_tokens_match_contract_table() -> None:
    assert set(DOCUMENTED) == set(TOKEN_NAMES)
    for name, (light, dark) in DOCUMENTED.items():
        assert (getattr(LIGHT, name), getattr(DARK, name)) == (light, dark), name


def test_one_accent_fill_for_both_themes() -> None:
    assert len({p.accent for p in PALETTES.values()}) == 1


def test_spacing_on_8px_grid() -> None:
    steps = [
        Space.S1,
        Space.S2,
        Space.S3,
        Space.S4,
        Space.S6,
        Space.ROW,
        Space.CONTROL,
        Space.TOOLBAR_BUTTON,
        Space.TOOLBAR,
        Space.ICON,
        Space.ICON_LARGE,
    ]
    assert all(v % 8 == 0 for v in steps)
    assert Space.HALF == 4
    assert (Space.RADIUS, Space.FOCUS_WIDTH, Space.SPLITTER) == (4, 2, 1)


def test_type_roles() -> None:
    assert (Type.BODY_DELTA, Type.SMALL_DELTA, Type.TITLE_DELTA) == (0.0, -1.0, 3.0)
    assert Type.DATA_FAMILIES[:2] == ("SF Mono", "Menlo")
    assert Type.DATA_FAMILIES[-1] == "Courier New"


SPACING_CALLS = {"setContentsMargins", "setSpacing", "setHorizontalSpacing", "setVerticalSpacing"}
ALLOWED_SPACING = {0} | {
    v for k, v in vars(Space).items() if not k.startswith("_") and isinstance(v, int)
}


def spacing_literal_violations(source: str, filename: str) -> list[str]:
    """Calls of SPACING_CALLS with an integer literal argument outside ``ALLOWED_SPACING``."""
    found: list[str] = []
    for node in ast.walk(ast.parse(source, filename)):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
            continue
        if node.func.attr not in SPACING_CALLS:
            continue
        for arg in node.args:
            value = arg
            if isinstance(value, ast.UnaryOp) and isinstance(value.op, ast.USub):
                value = value.operand
            if (
                isinstance(value, ast.Constant)
                and isinstance(value.value, int)
                and not isinstance(value.value, bool)
                and value.value not in ALLOWED_SPACING
            ):
                found.append(f"{filename}:{node.lineno}: {node.func.attr}(... {value.value} ...)")
    return found


def test_spacing_scan_detects_literals() -> None:
    bad = "layout.setContentsMargins(5, 0, 0, 0)\nlayout.setSpacing(12)\n"
    good = "layout.setContentsMargins(0, Space.S1, 8, 4)\nlayout.setSpacing(Space.HALF)\n"
    assert len(spacing_literal_violations(bad, "bad.py")) == 2
    assert spacing_literal_violations(good, "good.py") == []


def test_ui_layouts_use_spacing_constants() -> None:
    """Contract 5.2: layout code under tinyh5/ui uses the Space values only."""
    violations: list[str] = []
    for path in sorted(UI_DIR.rglob("*.py")):
        rel = path.relative_to(REPO).as_posix()
        violations += spacing_literal_violations(path.read_text("utf-8"), rel)
    assert violations == []
