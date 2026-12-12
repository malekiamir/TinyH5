"""SVG icons: valid, monochrome currentColor, 16 px grid, tinted exactly, rendered at the dpr.

Also: the committed files are exactly ``scripts/make_icons.py``'s output, they load through
``importlib.resources``, and every icon name the UI code references exists.
"""

from __future__ import annotations

import ast
import importlib.util
import re
import sys
from pathlib import Path
from types import ModuleType

import pytest
from PySide6.QtCore import QByteArray, QRect, QSize, Qt
from PySide6.QtGui import QIcon, QImage, QPainter
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import QApplication

from tinyh5.ui.theme.icons import ICON_DIR, IconSet, ThemedIconEngine
from tinyh5.ui.theme.tokens import DARK, LIGHT

pytestmark = pytest.mark.gui

REPO = Path(__file__).resolve().parents[2]
ICON_FILES = REPO / "tinyh5" / "resources" / "icons"
UI_DIR = REPO / "tinyh5" / "ui"

#: Contract 5.4: the 19 icons of the theme probe plus the 11 added in M2.
EXISTING = {
    "group",
    "dataset",
    "datatype",
    "soft_link",
    "external_link",
    "broken_link",
    "warning",
    "error",
    "info",
    "refresh",
    "open",
    "back",
    "forward",
    "copy",
    "filter",
    "search",
    "close",
    "chevron_right",
    "chevron_down",
}
NEW = {
    "file",
    "cycle",
    "code",
    "sidebar_left",
    "sidebar_right",
    "more",
    "activity",
    "theme",
    "tag",
    "inbox",
    "up",
}
DPRS = [1.0, 1.25, 1.5, 2.0, 3.0]


def _load_make_icons() -> ModuleType:
    path = REPO / "scripts" / "make_icons.py"
    spec = importlib.util.spec_from_file_location("_tinyh5_make_icons", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _opaque_colours(img: QImage) -> dict[str, int]:
    counts: dict[str, int] = {}
    for x in range(img.width()):
        for y in range(img.height()):
            c = img.pixelColor(x, y)
            if c.alpha() == 255:
                counts[c.name()] = counts.get(c.name(), 0) + 1
    return counts


def test_icon_set_is_complete() -> None:
    assert len(EXISTING) == 19
    assert len(NEW) == 11
    assert {p.stem for p in ICON_FILES.glob("*.svg")} == EXISTING | NEW


def test_committed_icons_equal_generator_output() -> None:
    rendered: dict[str, str] = _load_make_icons().render()
    assert set(rendered) == {p.name for p in ICON_FILES.glob("*.svg")}
    for filename, text in rendered.items():
        assert (ICON_FILES / filename).read_text("utf-8") == text, filename


def test_generator_writes_to_a_folder(tmp_path: Path) -> None:
    module = _load_make_icons()
    assert module.main(["make_icons.py", str(tmp_path / "out")]) == 0
    assert len(list((tmp_path / "out").glob("*.svg"))) == len(EXISTING | NEW)


def test_generator_help_prints_usage_and_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """``--help`` is an option, not an output folder named ``--help`` (the docs' checks run every
    script with ``--help`` from the checkout)."""
    monkeypatch.chdir(tmp_path)
    module = _load_make_icons()
    with pytest.raises(SystemExit) as exit_info:
        module.main(["make_icons.py", "--help"])
    assert exit_info.value.code == 0
    assert "usage: make_icons.py [-h] [outdir]" in capsys.readouterr().out
    assert list(tmp_path.iterdir()) == []


def test_icons_load_through_importlib_resources(qapp: QApplication) -> None:
    assert ICON_DIR.is_dir()
    icons = IconSet()
    assert set(icons.names()) == EXISTING | NEW
    assert icons.names() == sorted(icons.names())
    assert icons.has("group")
    assert not icons.has("no_such_icon")


@pytest.mark.parametrize("path", sorted(ICON_FILES.glob("*.svg")), ids=lambda p: p.stem)
def test_icon_source_rules(qapp: QApplication, path: Path) -> None:
    src = path.read_text("utf-8")
    assert 'viewBox="0 0 16 16"' in src
    assert 'width="16" height="16"' in src
    colours = set(re.findall(r'(?:fill|stroke|color)="([^"]+)"', src)) - {"none", "currentColor"}
    assert not colours, f"hard-coded colours: {colours}"
    assert set(re.findall(r'stroke-width="([^"]+)"', src)) <= {"1"}
    assert "<image" not in src
    assert "<text" not in src
    assert QSvgRenderer(QByteArray(src.encode())).isValid()


@pytest.mark.parametrize("dpr", DPRS)
@pytest.mark.parametrize("name", ["dataset", "group", "warning", "file", "sidebar_left"])
def test_exact_tint_and_device_pixel_ratio(qapp: QApplication, dpr: float, name: str) -> None:
    icons = IconSet()
    pm = icons.pixmap(name, "#2f6bdb", QSize(16, 16), dpr)
    assert (pm.width(), pm.height()) == (round(16 * dpr), round(16 * dpr))
    assert pm.devicePixelRatio() == dpr
    assert set(_opaque_colours(pm.toImage())) == {"#2f6bdb"}


@pytest.mark.parametrize("dpr", DPRS)
def test_every_icon_tints_without_other_colours(qapp: QApplication, dpr: float) -> None:
    """Fully opaque pixels carry the tint (within 1 unit of antialiasing rounding)."""
    icons = IconSet()
    target = (0x2F, 0x6B, 0xDB)
    for name in icons.names():
        img = icons.pixmap(name, "#2f6bdb", QSize(16, 16), dpr).toImage()
        opaque = _opaque_colours(img)
        if dpr >= 1.5:
            assert opaque, f"{name} at {dpr}x has no solid pixel"
        for colour in opaque:
            rgb = (int(colour[1:3], 16), int(colour[3:5], 16), int(colour[5:7], 16))
            assert all(abs(a - b) <= 1 for a, b in zip(rgb, target, strict=True)), (name, colour)


def test_cache_hit_returns_same_pixmap(qapp: QApplication) -> None:
    icons = IconSet()
    a = icons.pixmap("group", "#000000", QSize(16, 16), 2.0)
    b = icons.pixmap("group", "#000000", QSize(16, 16), 2.0)
    assert a.cacheKey() == b.cacheKey()
    assert icons.misses == 1
    assert icons.cache_bytes() == 32 * 32 * 4
    icons.clear()
    assert icons.cache_bytes() == 0


def test_zero_size_pixmap_is_empty_not_an_error(qapp: QApplication) -> None:
    pm = IconSet().pixmap("group", "#000000", QSize(0, 0), 2.0)
    assert pm.isNull()
    odd = IconSet().pixmap("group", "#000000", QSize(16, 16), 0.0)  # bogus dpr counts as 1
    assert (odd.width(), odd.devicePixelRatio()) == (16, 1.0)


def test_unknown_icon_or_role_fails_at_once(qapp: QApplication) -> None:
    icons = IconSet()
    with pytest.raises(KeyError):
        icons.icon("no_such_icon")
    with pytest.raises(ValueError, match="colour token"):
        icons.icon("group", role="no_such_token")
    with pytest.raises(KeyError):
        icons.tinted_svg("no_such_icon", "#000000")


def test_icon_modes_pick_tokens(qapp: QApplication) -> None:
    icons = IconSet()
    icons.tokens = DARK
    icon = icons.icon("dataset", role="accent_fg")
    size = QSize(16, 16)
    normal = _opaque_colours(icon.pixmap(size, 2.0, QIcon.Mode.Normal).toImage())
    disabled = _opaque_colours(icon.pixmap(size, 2.0, QIcon.Mode.Disabled).toImage())
    selected = _opaque_colours(icon.pixmap(size, 2.0, QIcon.Mode.Selected).toImage())
    assert set(normal) == {DARK.accent_fg}
    assert set(disabled) == {DARK.disabled_text}
    assert set(selected) == {DARK.selection_text}


def test_engine_paints_at_painter_dpr(qapp: QApplication) -> None:
    icons = IconSet()
    icons.tokens = LIGHT
    engine = ThemedIconEngine(icons, "dataset", "icon")
    img = QImage(32, 32, QImage.Format.Format_ARGB32_Premultiplied)
    img.setDevicePixelRatio(2.0)
    img.fill(Qt.GlobalColor.transparent)
    painter = QPainter(img)
    engine.paint(painter, QRect(0, 0, 16, 16), QIcon.Mode.Normal, QIcon.State.Off)
    painter.end()
    assert set(_opaque_colours(img)) == {LIGHT.icon}
    assert engine.key() == "tinyh5-themed"
    assert engine.actualSize(QSize(20, 20), QIcon.Mode.Normal, QIcon.State.Off) == QSize(20, 20)
    clone = engine.clone()
    assert isinstance(clone, ThemedIconEngine)


# -- every icon name referenced in tinyh5/ui exists -------------------------------------------
#: Calls whose first positional string argument is an icon name.
ICON_CALLS = {"icon", "pixmap", "set_icon", "IconLabel", "EmptyState", "tinted_svg"}
#: Keyword arguments whose string value is an icon name.
ICON_KEYWORDS = {"icon", "icon_name"}
#: Icon names are snake_case identifiers (a colour such as ``Palette(icon="#4d5562")`` is not).
ICON_NAME = re.compile(r"[a-z][a-z0-9_]*")


def referenced_icon_names(source: str, filename: str) -> set[tuple[str, int]]:
    names: set[tuple[str, int]] = set()
    for node in ast.walk(ast.parse(source, filename)):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        fname = (
            func.attr
            if isinstance(func, ast.Attribute)
            else func.id
            if isinstance(func, ast.Name)
            else ""
        )
        # IconLabel(icons, name, ...): the name is the second argument.
        pos = 1 if fname == "IconLabel" else 0
        if fname in ICON_CALLS and len(node.args) > pos:
            arg = node.args[pos]
            if (
                isinstance(arg, ast.Constant)
                and isinstance(arg.value, str)
                and ICON_NAME.fullmatch(arg.value)
            ):
                names.add((arg.value, node.lineno))
        for kw in node.keywords:
            if (
                kw.arg in ICON_KEYWORDS
                and isinstance(kw.value, ast.Constant)
                and isinstance(kw.value.value, str)
                and ICON_NAME.fullmatch(kw.value.value)
            ):
                names.add((kw.value.value, node.lineno))
    return names


def test_icon_reference_scan_finds_names() -> None:
    src = (
        'icons.icon("group")\nIconLabel(icons, "file", "icon")\n'
        'EmptyState("inbox", "t", icons=i)\nPresentation(icon="error")\n'
        'Palette(icon="#4d5562")\n'
        "pm.pixmap(QSize(1, 1))\n"
    )
    assert {n for n, _ in referenced_icon_names(src, "x.py")} == {
        "group",
        "file",
        "inbox",
        "error",
    }


def test_every_referenced_icon_exists() -> None:
    available = {p.stem for p in ICON_FILES.glob("*.svg")}
    missing: list[str] = []
    for path in sorted(UI_DIR.rglob("*.py")):
        rel = path.relative_to(REPO).as_posix()
        for name, line in referenced_icon_names(path.read_text("utf-8"), rel):
            if name not in available:
                missing.append(f"{rel}:{line}: {name!r}")
    assert missing == []
