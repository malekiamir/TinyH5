"""``scripts/make_screenshots.py`` and the committed README screenshots (M6 contract 2.6, 4.7,
8.1 "tests/test_make_screenshots.py", section 9 W3-A).

Slow (contract 8.1): one shot (``--only browse-light``) rendered into ``tmp_path`` as a
subprocess, the way a user runs it: exit 0, 1280 x 800, at most 300 KB, not blank (at least 5 %
of the sampled pixels differ from the background, counted here with Qt independently of the
script's own check), within ``limit(60 s, 180 s)``, nothing left in the temporary folder; and a
shot whose file does not open fails with the reason and writes nothing.

Fast: the script's helpers without a window (``--only`` parsing, the fixture manifest check,
the child's environment, the PNG header, the per-shot and theme checks, the median cut, the
legibility test, the sampled statistics, the user-name guard for the displayed file paths, the
fixture links, the image shot's ``Steady`` quiet condition and the layout line), its encoder
on synthetic images (palette kept when legible, full colour when not, no text or time chunk),
its usage errors, and the committed PNGs: exactly the four files, each 1280 x 800, at most
300,000 bytes, only the chunks the encoder writes, not blank, and the dark shots darker on
average than the light ones.
"""

from __future__ import annotations

import importlib.util
import json
import os
import random
import re
import struct
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from PySide6.QtCore import QRect
from PySide6.QtGui import QColor, QFont, QFontDatabase, QImage, QLinearGradient, QPainter
from PySide6.QtWidgets import QApplication

from tests.conftest import CHILD_HOOK_ENV, REEXEC_GUARD_ENV, FixtureStore
from tests.timing import limit

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "make_screenshots.py"
SHOTS_DIR = REPO / "docs" / "screenshots"
#: Contract 2.6: the committed files, their size and their limit (300 KB).
COMMITTED = ("browse-light.png", "image-light.png", "plot-dark.png", "search-dark.png")
THEMES = {
    "browse-light.png": "light",
    "image-light.png": "light",
    "plot-dark.png": "dark",
    "search-dark.png": "dark",
}
SIZE = (1280, 800)
MAX_BYTES = 300_000
#: Contract 8.1: not blank when at least this share of the sampled pixels differ from the
#: background (the most common sample colour).
BLANK_MIN_SHARE = 0.05
#: The chunks the script's encoder writes (Qt, no text, time or colour-profile chunk).
PNG_CHUNKS = {"IHDR", "PLTE", "pHYs", "IDAT", "IEND"}
RUN_TIMEOUT_S = 240
#: ``QImage.save``'s format: PySide6's stub says bytes, but the binding accepts only a str.
PNG_FORMAT: Any = "PNG"


def _load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("_tinyh5_make_screenshots", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # Registered before it runs: its slotted dataclasses look their module up while being built.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


ms = _load_script()


def _chunks(data: bytes) -> list[str]:
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    names: list[str] = []
    at = 8
    while at < len(data):
        (length,) = struct.unpack(">I", data[at : at + 4])
        names.append(data[at + 4 : at + 8].decode("ascii"))
        at += 12 + length
    return names


def _rgb32(path_or_image: Path | QImage) -> QImage:
    image = QImage(str(path_or_image)) if isinstance(path_or_image, Path) else path_or_image
    assert not image.isNull()
    return image.convertToFormat(QImage.Format.Format_RGB32)


def _distinct_share(image: QImage, step: int = 8) -> float:
    """This test's own blank check: the share of sample pixels (every ``step``-th pixel of every
    ``step``-th row) that differ from the most common one."""
    samples = [
        image.pixel(x, y) & 0xFFFFFF
        for y in range(step // 2, image.height(), step)
        for x in range(step // 2, image.width(), step)
    ]
    _colour, most = Counter(samples).most_common(1)[0]
    return 1.0 - most / len(samples)


def _mean_luma(image: QImage, step: int = 8) -> float:
    """Mean Rec. 601 brightness of the same samples."""
    total = 0.0
    count = 0
    for y in range(step // 2, image.height(), step):
        for x in range(step // 2, image.width(), step):
            rgb = image.pixel(x, y)
            total += (
                0.299 * ((rgb >> 16) & 0xFF) + 0.587 * ((rgb >> 8) & 0xFF) + 0.114 * (rgb & 0xFF)
            )
            count += 1
    return total / count


def _manifest(folder: Path, entries: dict[str, dict[str, Any]]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "manifest.json").write_text(json.dumps({"fixtures": entries}), "utf-8")


# =============================================================================================
# helpers without Qt
# =============================================================================================
def test_the_four_shots_and_their_themes() -> None:
    assert ms.SHOT_NAMES == ("browse-light", "plot-dark", "image-light", "search-dark")
    assert {shot.file_name: shot.theme for shot in ms.SHOTS} == THEMES
    assert {shot.name: shot.fixtures for shot in ms.SHOTS} == {
        "browse-light": ("zoo", "big_table"),
        "plot-dark": ("huge_sparse",),
        "image-light": ("zoo",),
        "search-dark": ("wide_group",),
    }
    assert ms.SHOT_SIZE == SIZE
    assert ms.MAX_BYTES == MAX_BYTES
    assert ms.BLANK_MIN_SHARE == BLANK_MIN_SHARE


def test_only_selects_shots_in_their_own_order() -> None:
    assert ms.parse_only(None) == ms.SHOTS
    picked = ms.parse_only(" search-dark , browse-light,search-dark")
    assert [shot.name for shot in picked] == ["browse-light", "search-dark"]
    with pytest.raises(ValueError, match="unknown screenshot bogus, zz"):
        ms.parse_only("zz,browse-light,bogus")
    for empty in ("", " , "):
        with pytest.raises(ValueError, match="one or more of"):
            ms.parse_only(empty)


def test_fixture_problems_reads_the_manifest(tmp_path: Path) -> None:
    shots = ms.parse_only("browse-light,search-dark")  # zoo, big_table, wide_group
    # no manifest: everything is generated first
    assert ms.fixture_problems(tmp_path / "none", shots) == (
        ["big_table", "wide_group", "zoo"],
        [],
    )
    folder = tmp_path / "fx"
    _manifest(
        folder,
        {
            "zoo": {"profile": "ci", "files": ["zoo.h5", "zoo_external.h5"]},
            "big_table": {"profile": "ci", "files": ["big_table.h5"]},
            "wide_group": {"profile": "full", "files": ["wide_group.h5"]},
        },
    )
    for name in ("zoo.h5", "zoo_external.h5", "wide_group.h5"):
        (folder / name).write_bytes(b"x")
    missing, problems = ms.fixture_problems(folder, shots)
    assert missing == ["big_table"]  # its file is missing
    assert len(problems) == 1
    assert "wide_group" in problems[0]
    assert "full profile" in problems[0]
    (folder / "manifest.json").write_text("[1, 2]", "utf-8")
    missing, problems = ms.fixture_problems(folder, shots)
    assert missing == []
    assert "is not a fixture manifest" in problems[0]


def test_fixture_files_and_links(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = tmp_path / "fixtures with space ü"
    _manifest(
        source,
        {"zoo": {"files": ["zoo.h5", "vds_src_0.h5"]}, "big_table": {"files": ["big_table.h5"]}},
    )
    for index, name in enumerate(("zoo.h5", "vds_src_0.h5", "big_table.h5")):
        (source / name).write_bytes(bytes([index]) * 10)
    files = ms.fixture_files(source, ["zoo", "big_table"])
    assert files == ["big_table.h5", "vds_src_0.h5", "zoo.h5"]

    linked = tmp_path / "links"
    how = ms.link_files(source, files, linked)
    assert how in ("symlink", "hardlink", "copy")
    for name in files:
        assert (linked / name).read_bytes() == (source / name).read_bytes()

    def refuse(*_args: object, **_kwargs: object) -> None:
        raise OSError("not allowed here")

    monkeypatch.setattr(os, "symlink", refuse)
    assert ms.link_files(source, files, tmp_path / "hard") in ("hardlink", "copy")
    monkeypatch.setattr(os, "link", refuse)
    assert ms.link_files(source, files, tmp_path / "copied") == "copy"
    assert (tmp_path / "copied" / "zoo.h5").read_bytes() == bytes([0]) * 10
    assert not (tmp_path / "copied" / "zoo.h5").is_symlink()


def test_child_environment() -> None:
    base = {
        "PATH": "/bin",
        "QT_QPA_PLATFORM": "cocoa",
        "QT_SCREEN_SCALE_FACTORS": "2",
        "QT_SCALE_FACTOR": "1.5",
        "QT_QPA_PLATFORMTHEME": "gtk3",
        "QT_FONT_DPI": "120",
        CHILD_HOOK_ENV: "tests.guard:install",
        "TINYH5_TEST_QUIT_AFTER_MS": "0",
        "TINYH5_SELFTEST_TMP": "/x",
        "MallocLargeCache": "1",
    }
    app_dir = Path("/work/app")
    env = ms.child_environ(base, app_dir=app_dir, native=False, platform="darwin")
    assert env["QT_QPA_PLATFORM"] == "offscreen"
    assert env["QT_SCALE_FACTOR"] == "1"
    assert env["TINYH5_APP_DIR"] == os.fspath(app_dir)
    assert env[REEXEC_GUARD_ENV] == "1"
    assert env["MallocLargeCache"] == "0"
    assert env["PATH"] == "/bin"
    for gone in (
        "QT_SCREEN_SCALE_FACTORS",
        "QT_QPA_PLATFORMTHEME",
        "QT_FONT_DPI",
        CHILD_HOOK_ENV,
        "TINYH5_TEST_QUIT_AFTER_MS",
        "TINYH5_SELFTEST_TMP",
    ):
        assert gone not in env
    linux = ms.child_environ(base, app_dir=app_dir, native=False, platform="linux")
    assert linux["MallocLargeCache"] == "1"  # the caller's own value; the policy is macOS's
    native = ms.child_environ(base, app_dir=app_dir, native=True, platform="win32")
    assert "QT_QPA_PLATFORM" not in native
    assert native["QT_SCALE_FACTOR"] == "1"


def test_png_size_and_shot_checks() -> None:
    header = b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + b"IHDR" + struct.pack(">II", 1280, 800)
    data = header + b"\x08\x02\x00\x00\x00" + b"\x00" * 100
    assert ms.png_size(data) == SIZE
    for bad in (b"", b"GIF89a" + b"\x00" * 30, data[:20]):
        with pytest.raises(ValueError, match="not a PNG"):
            ms.png_size(bad)
    shot = ms.SHOTS[0]
    good = {"distinct_share": 0.4}
    assert ms.shot_problems(shot, data, good, native=False) == []
    small = data.replace(struct.pack(">II", 1280, 800), struct.pack(">II", 640, 400))
    (problem,) = ms.shot_problems(shot, small, good, native=False)
    assert "640 × 400 pixels, not 1280 × 800" in problem
    assert ms.shot_problems(shot, small, good, native=True) == []  # native: any size
    big = data + b"\x00" * MAX_BYTES
    (problem,) = ms.shot_problems(shot, big, good, native=False)
    assert "over the 300,000 B limit" in problem
    (problem,) = ms.shot_problems(shot, data, {"distinct_share": 0.049}, native=False)
    assert "blank" in problem


def test_dark_shots_must_be_darker_than_light_ones() -> None:
    results = {
        "browse-light": {"theme": "light", "mean_luma": 240.0},
        "image-light": {"theme": "light", "mean_luma": 200.0},
        "plot-dark": {"theme": "dark", "mean_luma": 30.0},
        "search-dark": {"theme": "dark", "mean_luma": 210.0},
    }
    problems = ms.theme_problems(results)
    assert problems == ["search-dark: mean brightness 210.0 is not darker than image-light's 200.0"]
    assert ms.theme_problems({k: v for k, v in results.items() if "light" in k}) == []


def test_median_cut() -> None:
    assert ms.median_cut({}) == []
    few = {0xFF102030: 5, 0x00102030: 1, 0xFFFFFFFF: 7}  # alpha is ignored
    assert ms.median_cut(few) == [0xFF102030, 0xFFFFFFFF]
    rng = random.Random(7)
    histogram = {0xFF000000 | rng.randrange(1 << 24): rng.randrange(1, 50) for _ in range(5000)}
    histogram[0xFF336699] = 10**6  # a dominant colour keeps its exact value
    palette = ms.median_cut(histogram)
    assert len(palette) == 256
    assert palette == sorted(set(palette))
    assert all(colour >> 24 == 0xFF for colour in palette)
    assert 0xFF336699 in palette
    assert ms.median_cut(dict(reversed(list(histogram.items())))) == palette  # deterministic
    assert len(ms.median_cut(histogram, colours=16)) == 16


def _blue_shift(pixel: int, by: int) -> int:
    blue = pixel & 0xFF
    return (pixel & ~0xFF) | (blue + by if blue + by <= 0xFF else blue - by)


def test_legibility() -> None:
    original = [0xFF000000 | (i * 2654435761 & 0xFFFFFF) for i in range(20_000)]
    same = ms.legibility(original, original)
    assert same.ok
    assert (same.within, same.outliers, same.worst) == (20_000, 0, 0)
    # one pixel far off (0.005 %): an outlier, still legible
    one = [*original[:-1], _blue_shift(original[-1], 100)]
    check = ms.legibility(original, one)
    assert check.ok
    assert (check.within, check.outliers, check.worst) == (19_999, 1, 100)
    # 0.05 % far off: within 8 still holds (99.95 %), too many outliers (over 0.01 %)
    noisy = [_blue_shift(p, 128) if i % 2000 == 0 else p for i, p in enumerate(original)]
    check = ms.legibility(original, noisy)
    assert check.within_share >= ms.LEGIBLE_MIN_SHARE
    assert check.outliers == 10
    assert not check.ok
    # every pixel 9 off: none within 8, no outlier
    shifted = [_blue_shift(p, 9) for p in original]
    check = ms.legibility(original, shifted)
    assert (check.within, check.outliers, check.worst) == (0, 0, 9)
    assert not check.ok
    # 8 off is within
    assert ms.legibility(original, [_blue_shift(p, 8) for p in original]).ok
    with pytest.raises(ValueError, match="differ in size"):
        ms.legibility(original, original[:-1])


def test_sample_statistics() -> None:
    white = [0xFFFFFFFF] * (64 * 32)
    assert ms.sample_stats(white, 64, 32) == (0.0, pytest.approx(255.0))
    half = [0xFF000000 if x < 32 else 0xFFFFFFFF for _y in range(32) for x in range(64)]
    distinct, mean = ms.sample_stats(half, 64, 32)
    assert distinct == pytest.approx(0.5)
    assert mean == pytest.approx(127.5)
    tiny = [0xFF000000, 0xFFFFFFFF, 0xFFFFFFFF]  # smaller than the sampling grid
    assert ms.sample_stats(tiny, 3, 1)[0] == pytest.approx(1 / 3)
    with pytest.raises(ValueError, match="does not match"):
        ms.sample_stats(white, 64, 31)


def test_steady_holds_until_its_signature_changes() -> None:
    """``Steady`` (the image shot's quiet period starts again when the layout changes): False
    once per change of its signature, True while it stays."""
    values = iter([1, 1, 1, 2, 2, 3, 3, 3])
    steady = ms.Steady(lambda: next(values))
    assert [steady() for _ in range(7)] == [True, True, False, True, False, True, True]


def test_layout_text_is_one_line_of_json() -> None:
    layout = {"splitters": [[280, 678, 320]], "image": {"view": [-1.5, 2.0, 0.0, 512.0]}}
    text = ms.layout_text({"layout": layout})
    assert "\n" not in text
    assert json.loads(text) == layout
    assert ms.layout_text({}) == "null"
    line = f"image-light {ms.LAYOUT_LABEL} {text}"
    assert re.fullmatch(r"(?P<name>[\w-]+) layout: (?P<json>.*)", line) is not None


def test_the_displayed_paths_never_name_the_user(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(Path, "home", classmethod(lambda _cls: tmp_path / "Users" / "Somebody"))
    monkeypatch.setattr(ms.getpass, "getuser", lambda: "somebody")
    markers = ms.user_markers()
    assert markers == tuple(
        sorted({os.path.abspath(tmp_path / "Users" / "Somebody").lower(), "somebody"})
    )
    assert ms.names_user(tmp_path / "x" / "SOMEBODY-files", markers)
    assert not ms.names_user(tmp_path / "x" / "some-body", markers)
    monkeypatch.setattr(ms.getpass, "getuser", lambda: "ab")  # too short to count
    assert "ab" not in ms.user_markers()

    personal = tmp_path / "Somebody" / "T"
    neutral = tmp_path / "shared"
    personal.mkdir(parents=True)
    neutral.mkdir()
    marks = ("somebody",)
    monkeypatch.setattr(ms.tempfile, "gettempdir", lambda: os.fspath(personal))
    monkeypatch.setattr(ms, "POSIX_TMP", neutral)
    assert ms.link_base(committed=False, markers=marks) == personal  # not committed: no check
    expected = neutral if os.name == "posix" else None
    assert ms.link_base(committed=True, markers=marks) == expected
    monkeypatch.setattr(ms, "POSIX_TMP", tmp_path / "missing")
    assert ms.link_base(committed=True, markers=marks) is None
    monkeypatch.setattr(ms.tempfile, "gettempdir", lambda: os.fspath(neutral))
    assert ms.link_base(committed=True, markers=marks) == neutral


def test_inside(tmp_path: Path) -> None:
    assert ms.inside(tmp_path / "a" / "b", tmp_path)
    assert ms.inside(tmp_path, tmp_path)
    assert not ms.inside(tmp_path.parent, tmp_path)
    assert ms.inside(ms.DEFAULT_OUT, REPO)


def test_usage_errors_and_a_fixture_at_another_profile(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    for argv in (["--only", "bogus"], ["--only", ""], ["--native"], ["--child", "nope"]):
        with pytest.raises(SystemExit) as exit_info:
            ms.main(argv)
        assert exit_info.value.code == 2
    assert "--native shots are for comparison only" in capsys.readouterr().err
    folder = tmp_path / "fx"
    _manifest(folder, {"huge_sparse": {"profile": "medium", "files": ["huge_sparse.h5"]}})
    (folder / "huge_sparse.h5").write_bytes(b"x")
    out = tmp_path / "out"
    assert ms.main(["--fixtures", str(folder), "--out", str(out), "--only", "plot-dark"]) == 1
    assert "medium profile" in capsys.readouterr().err
    assert not out.exists()


def test_help_offers_exactly_the_contract_flags(capsys: pytest.CaptureFixture[str]) -> None:
    """Contract 4.7: ``[--fixtures DIR] [--out docs/screenshots] [--only NAMES] [--native]``;
    the per-shot options of the child processes stay hidden."""
    with pytest.raises(SystemExit) as exit_info:
        ms.main(["--help"])
    assert exit_info.value.code == 0
    text = capsys.readouterr().out
    offered = set(re.findall(r"(?<![\w-])--[a-z][a-z0-9-]*", text))
    assert offered == {"--help", "--fixtures", "--out", "--only", "--native"}
    usage = " ".join(text.split("\n\n", 1)[0].split())
    for shown in ("[--fixtures DIR]", "[--out DIR]", "[--only NAMES]", "[--native]"):
        assert shown in usage, usage
    assert "default: docs/screenshots" in " ".join(text.split())


# =============================================================================================
# the encoder (Qt, no window)
# =============================================================================================
def _ui_like(width: int, height: int) -> QImage:
    """A light panel with text in a few sizes and a colour gradient bar. Offscreen Qt on Windows
    has fonts only through ``QT_QPA_FONTDIR`` (``tests/conftest.py`` sets it)."""
    assert QFontDatabase.families(), "Qt has no fonts to draw the text with"
    image = QImage(width, height, QImage.Format.Format_RGB32)
    image.fill(QColor("#f6f6f6"))
    painter = QPainter(image)
    try:
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
        painter.setPen(QColor("#1e1e1e"))
        for row, size in enumerate((9, 11, 13, 16)):
            font = QFont()
            font.setPixelSize(size)
            # grey anti-aliasing on every OS, as the committed macOS shots have (a platform's
            # subpixel text would add coloured fringes this synthetic image is not about)
            font.setStyleStrategy(QFont.StyleStrategy.NoSubpixelAntialias)
            painter.setFont(font)
            painter.drawText(QRect(8, 8 + row * 24, width - 16, 22), 0, "TinyH5 0.1234 /table")
        gradient = QLinearGradient(0, 0, width, 0)
        gradient.setColorAt(0.0, QColor("#440154"))
        gradient.setColorAt(0.5, QColor("#21918c"))
        gradient.setColorAt(1.0, QColor("#fde725"))
        painter.fillRect(QRect(0, height - 40, width, 40), gradient)
    finally:
        painter.end()
    return image


def test_a_legible_palette_is_kept(qapp: QApplication) -> None:
    image = _ui_like(400, 160)
    data, info = ms.save_shot(image)
    assert info["palette_legible"] is True
    assert info["encoding"] == "palette"
    assert len(data) == info["palette_bytes"] < info["full_colour_bytes"]
    assert set(_chunks(data)) == PNG_CHUNKS
    decoded = QImage.fromData(data, PNG_FORMAT)
    assert decoded.format() == QImage.Format.Format_Indexed8
    assert decoded.colorCount() <= 256
    assert (decoded.dotsPerMeterX(), decoded.dotsPerMeterY()) == (2835, 2835)
    back = ms.image_pixels(_rgb32(decoded))
    assert ms.legibility(ms.image_pixels(image), back).ok


def test_noise_keeps_full_colour(qapp: QApplication) -> None:
    rng = random.Random(11)
    image = QImage(64, 64, QImage.Format.Format_RGB32)
    for y in range(64):
        for x in range(64):
            image.setPixel(x, y, 0xFF000000 | rng.randrange(1 << 24))
    data, info = ms.save_shot(image)
    assert info["palette_legible"] is False
    assert info["encoding"] == "rgb"
    assert set(_chunks(data)) <= PNG_CHUNKS - {"PLTE"}
    assert ms.image_pixels(_rgb32(QImage.fromData(data, PNG_FORMAT))) == ms.image_pixels(image)


# =============================================================================================
# the committed screenshots
# =============================================================================================
def test_the_committed_screenshots(qapp: QApplication) -> None:
    files = sorted(p.name for p in SHOTS_DIR.iterdir() if not p.name.startswith("."))
    assert files == sorted(COMMITTED)  # no stale, native or temporary file beside them
    luma: dict[str, float] = {}
    for name in COMMITTED:
        data = (SHOTS_DIR / name).read_bytes()
        assert ms.png_size(data) == SIZE, name
        assert len(data) <= MAX_BYTES, f"{name}: {len(data):,} B"
        assert set(_chunks(data)) <= PNG_CHUNKS, name
        image = _rgb32(SHOTS_DIR / name)
        assert (image.width(), image.height()) == SIZE
        assert _distinct_share(image) >= BLANK_MIN_SHARE, name
        luma[name] = _mean_luma(image)
    darks = [luma[n] for n, theme in THEMES.items() if theme == "dark"]
    lights = [luma[n] for n, theme in THEMES.items() if theme == "light"]
    assert max(darks) < min(lights), luma


# =============================================================================================
# the script as a user runs it (slow)
# =============================================================================================
def _env(temp: Path) -> dict[str, str]:
    """A user's environment: no app folder or test hooks, the temporary folder in ``temp``."""
    env = dict(os.environ)
    for name in ("TINYH5_APP_DIR", CHILD_HOOK_ENV, REEXEC_GUARD_ENV, "TINYH5_TEST_QUIT_AFTER_MS"):
        env.pop(name, None)
    temp.mkdir(parents=True, exist_ok=True)
    for name in ("TMPDIR", "TEMP", "TMP"):
        env[name] = str(temp)
    env["PYTHONUTF8"] = "1"  # its "1280 × 800" lines are read back as UTF-8
    return env


def _run(argv: list[str], temp: Path) -> tuple[subprocess.CompletedProcess[str], float]:
    t0 = time.perf_counter()
    done = subprocess.run(
        [sys.executable, str(SCRIPT), *argv],
        env=_env(temp),
        cwd=REPO,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=RUN_TIMEOUT_S,
        check=False,
    )
    return done, (time.perf_counter() - t0) * 1000.0


@pytest.mark.slow
def test_one_shot_into_a_folder(
    tmp_path: Path,
    fixtures: FixtureStore,
    qapp: QApplication,
    record_property: Callable[[str, object], None],
) -> None:
    for name, file in (("zoo", "zoo.h5"), ("big_table", "big_table.h5")):
        fixtures.path(name, file)
        if fixtures.entry(name).get("profile", "ci") != "ci":
            pytest.skip(f"the screenshots show the ci fixtures; {name} is at another profile")
    out = tmp_path / "out"
    temp = tmp_path / "temp"
    done, wall_ms = _run(
        ["--only", "browse-light", "--fixtures", str(fixtures.root), "--out", str(out)], temp
    )
    record_property("screenshot_browse_light_ms", round(wall_ms, 1))
    assert done.returncode == 0, done.stdout + done.stderr
    assert sorted(p.name for p in out.iterdir()) == ["browse-light.png"]
    data = (out / "browse-light.png").read_bytes()
    record_property("screenshot_browse_light_bytes", len(data))
    assert len(data) <= MAX_BYTES
    image = _rgb32(out / "browse-light.png")
    assert (image.width(), image.height()) == SIZE
    share = _distinct_share(image)
    record_property("screenshot_browse_light_distinct", round(share, 4))
    assert share >= BLANK_MIN_SHARE
    assert _mean_luma(image) > 128.0  # the light theme
    assert "wrote" in done.stdout
    assert "1280 × 800 px (device pixel ratio 1)" in done.stdout
    assert wall_ms <= limit(60_000, 180_000)
    # the link and work folders are gone; uv or the platform may leave their own files
    assert [p.name for p in temp.iterdir() if p.name.startswith(ms.LINK_PREFIX)] == []


@pytest.mark.slow
def test_a_shot_whose_file_does_not_open_fails(tmp_path: Path) -> None:
    folder = tmp_path / "fx"
    _manifest(folder, {"huge_sparse": {"profile": "ci", "files": ["huge_sparse.h5"]}})
    (folder / "huge_sparse.h5").write_bytes(b"not an HDF5 file " * 64)
    out = tmp_path / "out"
    temp = tmp_path / "temp"
    done, _wall_ms = _run(
        ["--only", "plot-dark", "--fixtures", str(folder), "--out", str(out)], temp
    )
    assert done.returncode == 1, done.stdout + done.stderr
    assert "plot-dark: huge_sparse.h5 did not open" in done.stderr
    assert not out.exists()
    assert [p.name for p in temp.iterdir() if p.name.startswith(ms.LINK_PREFIX)] == []
