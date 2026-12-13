"""Render the README screenshots from the ci fixtures (Milestone 6 contract 2.6, 4.7, 7 #12).

Usage::

    uv run python scripts/make_screenshots.py [--fixtures DIR] [--out docs/screenshots]
        [--only NAMES] [--native]

Four shots of the real window, built by ``tinyh5.app.build_app`` exactly as the app and its
self-test build it, each 1280 × 800 at device pixel ratio 1:

* ``browse-light``: light theme; ``zoo.h5`` and ``big_table.h5`` open, ``big_table.h5 /table`` on
  the Data tab with the Inspector;
* ``plot-dark``: dark theme; ``huge_sparse.h5 /series_1e9`` plotted and settled (the exact
  plot, painted), the Inspector hidden so the plot is wide enough for its row-axis labels;
* ``image-light``: light theme; ``zoo.h5 /images/gray`` on the Image tab, Viridis with the
  colour bar (the canvas built, fitted and painted with every axis sized for the labels it
  shows, :func:`forget_axis_text_space`);
* ``search-dark``: dark theme; ``wide_group.h5`` searched for ``c00`` with the Search Results
  pane shown.

Each shot runs in a process of its own (this script with the internal ``--child`` option):
offscreen Qt (``QT_QPA_PLATFORM=offscreen``, ``QT_SCALE_FACTOR=1``, Qt's other scaling, font
and theme variables removed), a fresh ``TINYH5_APP_DIR`` in this run's temporary folder (default
settings, no recent files, its own plot cache, its log; the user's are never read or written),
``MallocLargeCache=0`` on macOS. The child drives the window through its public APIs
(``opener()``, ``navigation()``, ``registry.action(...)``, the panels' controllers), waits until
every view involved has settled, the I/O thread is idle, no task runs and the event loop has
been quiet for :data:`QUIET_MS` (the image shot: its layout signature unchanged too,
``_Driver.layout_signature``), then saves the window's ``grab()``. Each shot's "wrote" line is
followed by its layout signature (:data:`LAYOUT_LABEL`).

No native window opens unless ``--native`` asks for one (contract rule 89): it then captures the
platform's own window (cocoa, windows, xcb) at the screen's device pixel ratio, for comparison
only, as ``<name>-native.png`` (a 2x screen gives 2560 × 1600), and closes it again. Native
shots need an ``--out`` folder outside the repository (usage error otherwise), so a committed
shot is never replaced or joined by a native capture.

File paths: the window shows the opened files' absolute paths (the Summary page of a file, the
Inspector's "Copy as code"), so the shots never open the fixtures where they lie: every file of
the fixtures a run needs is linked (symbolic link, else hard link, else copied) into a fresh
``tinyh5-screenshots-*`` folder in the temporary folder, and the shots open those links (TinyH5
shows ``os.path.abspath``, not the link's target). For PNGs written into the repository (the
README's), that folder's path must name nobody (:func:`names_user`: neither the home folder nor
the login name): when the temporary folder's path does, ``/tmp`` is used (POSIX), and when no
such folder exists the run stops before any shot (exit 1).

Encoding: Qt writes each PNG at zlib level 9 with a fixed 72 dpi and no text chunk. Each shot is
palette-reduced when that keeps text legible (contract section 9, W3-A): at most 256 colours
chosen by a median cut over the image's colour histogram (:func:`median_cut`, here), each pixel
mapped to its nearest colour by Qt (``QImage.convertToFormat`` with that colour table, no
dithering) and encoded by Qt. "Legible" (:class:`Legibility`): at least
:data:`LEGIBLE_MIN_SHARE` of the pixels within :data:`LEGIBLE_CHANNEL_ERROR` of the full-colour
image in every channel (glyph fills and anti-aliased edges keep their shade) and at most
:data:`LEGIBLE_MAX_OUTLIER_SHARE` of them further than :data:`LEGIBLE_OUTLIER_ERROR` (isolated
pixels such as a rare tint on a thin plot line). Otherwise, or when the palette file is not
smaller, the full-colour PNG is kept; a shot over :data:`MAX_BYTES` either way fails, the limit
is never relaxed. The fixtures are read only: a missing ci fixture is generated first with
``make_fixtures.py --ci --only <names>``; a fixture made at another profile is an error (the
shots show the ci fixtures).

Checks of every shot (exit 1 when one fails; the shot is then not written to ``--out``): the PNG
is 1280 × 800 (native shots: any size), at most :data:`MAX_BYTES` (native shots: not checked),
not blank (at least :data:`BLANK_MIN_SHARE` of the :data:`SAMPLE_STEP`-spaced sample pixels
differ from the most common sample colour), and, when the run makes light and dark shots, every
dark shot is darker on average than every light one. The status bar shows live values (memory,
timings) and the link folder's name is random, so two runs give the same names, sizes and
themes but not the same bytes.

Exit codes: 0 success, 1 a shot failed or missed a limit, 2 usage.
"""

from __future__ import annotations

import argparse
import contextlib
import getpass
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal

REPO: Final = Path(__file__).resolve().parents[1]
DEFAULT_OUT: Final = REPO / "docs" / "screenshots"
#: The tests' fixture folder (``tests/conftest.py``): ``TINYH5_FIXTURES`` or ``<repo>/fixtures``.
FIXTURES_ENV: Final = "TINYH5_FIXTURES"
DEFAULT_FIXTURES: Final = REPO / "fixtures"
MAKE_FIXTURES: Final = REPO / "scripts" / "make_fixtures.py"
MANIFEST: Final = "manifest.json"
FIXTURE_PROFILE: Final = "ci"

#: The window's size in logical pixels and the committed PNGs' size (contract 2.6).
SHOT_SIZE: Final = (1280, 800)
#: Each committed PNG's limit (300 KB, contract 2.6).
MAX_BYTES: Final = 300_000
#: Not blank: this share of the sample pixels differs from the most common sample colour.
BLANK_MIN_SHARE: Final = 0.05
#: Sample pixels for the blank check and the mean brightness: every 8th pixel of every 8th row.
SAMPLE_STEP: Final = 8

#: Palette reduction: colours, and when its text counts as legible (:class:`Legibility`).
PALETTE_COLOURS: Final = 256
LEGIBLE_CHANNEL_ERROR: Final = 8
LEGIBLE_MIN_SHARE: Final = 0.999
LEGIBLE_OUTLIER_ERROR: Final = 32
LEGIBLE_MAX_OUTLIER_SHARE: Final = 0.0001
#: The folder of links to the fixtures (its path is what the shots show).
LINK_PREFIX: Final = "tinyh5-screenshots-"
#: The classic shared temporary folder, used for the links when the temporary folder's path
#: names the user (POSIX only).
POSIX_TMP: Final = Path("/tmp")  # noqa: S108  (links only, in a fresh mkdtemp folder)

#: 72 dpi in every PNG (Qt would otherwise write the screen's logical dpi).
DOTS_PER_METER: Final = 2835
#: Qt maps PNG quality 0 to zlib compression level 9.
PNG_QUALITY: Final = 0
#: Qt's image format name: PySide6's stub says bytes, but the binding accepts only a str.
PNG_FORMAT: Final[Any] = "PNG"
PNG_SIGNATURE: Final = b"\x89PNG\r\n\x1a\n"

#: A child (one shot) that runs longer than this is ended and the shot fails.
CHILD_TIMEOUT_S: Final = 240.0
#: The longest generation of one missing ci fixture (``tests/conftest.py`` allows the same).
GENERATE_TIMEOUT_S: Final = 240.0
#: The longest wait for one step of a shot (a file to open, a view to settle).
STEP_TIMEOUT_S: Final = 60.0
#: How often a wait polls its condition (ms).
POLL_MS: Final = 10
#: The event loop runs this long with every condition still true before the grab (ms).
QUIET_MS: Final = 600
#: After each "wrote" line, "<shot> layout: <JSON>" gives the shot's layout signature
#: (``_Driver.layout_signature``) for comparing two runs' shots.
LAYOUT_LABEL: Final = "layout:"

#: Qt variables a shot runs without: scaling, fonts and platform themes of the caller's desktop
#: would change the pixels (``QT_SCALE_FACTOR`` is set to 1 instead).
QT_DROPPED_ENV: Final = (
    "QT_AUTO_SCREEN_SCALE_FACTOR",
    "QT_DEVICE_PIXEL_RATIO",
    "QT_ENABLE_HIGHDPI_SCALING",
    "QT_FONT_DPI",
    "QT_QPA_PLATFORMTHEME",
    "QT_SCALE_FACTOR_ROUNDING_POLICY",
    "QT_SCREEN_SCALE_FACTORS",
    "QT_STYLE_OVERRIDE",
    "QT_USE_PHYSICAL_DPI",
)
#: TinyH5 variables of tests and of the self-test a shot runs without (a shot is a plain run).
TINYH5_DROPPED_ENV: Final = (
    "TINYH5_CHILD_HOOK",
    "TINYH5_SELFTEST_TMP",
    "TINYH5_TEST_EXPECT_FILES",
    "TINYH5_TEST_QUIT_AFTER_MS",
)
APP_DIR_ENV: Final = "TINYH5_APP_DIR"
NO_REEXEC_ENV: Final = "TINYH5_NO_REEXEC"
MALLOC_ENV: Final = "MallocLargeCache"

type Theme = Literal["light", "dark"]


@dataclass(frozen=True, slots=True)
class Shot:
    """One README screenshot: its file stem, theme, the fixtures it needs (their generator
    names, as ``make_fixtures.py --only`` takes them) and what it shows."""

    name: str
    theme: Theme
    fixtures: tuple[str, ...]
    shows: str

    @property
    def file_name(self) -> str:
        return f"{self.name}.png"

    def native_name(self) -> str:
        return f"{self.name}-native.png"


SHOTS: Final = (
    Shot(
        "browse-light",
        "light",
        ("zoo", "big_table"),
        "zoo.h5 and big_table.h5 open, big_table.h5 /table on the Data tab with the Inspector",
    ),
    Shot(
        "plot-dark",
        "dark",
        ("huge_sparse",),
        "huge_sparse.h5 /series_1e9 plotted and settled (Inspector hidden)",
    ),
    Shot(
        "image-light",
        "light",
        ("zoo",),
        "zoo.h5 /images/gray on the Image tab, Viridis with the colour bar",
    ),
    Shot(
        "search-dark",
        "dark",
        ("wide_group",),
        "wide_group.h5 searched for c00 with the Search Results pane shown",
    ),
)
SHOT_NAMES: Final = tuple(shot.name for shot in SHOTS)
_BY_NAME: Final = {shot.name: shot for shot in SHOTS}

#: The objects the shots show and the search text (contract section 9, W3-A).
TABLE_OBJECT: Final = "/table"
SERIES_OBJECT: Final = "/series_1e9"
IMAGE_OBJECT: Final = "/images/gray"
SEARCH_TEXT: Final = "c00"
#: The share of the sidebar's height the Search Results pane gets in its shot.
SEARCH_PANE_SHARE: Final = 0.6
IMAGE_COLORMAP_ACTION: Final = "image.cmap_viridis"
IMAGE_COLORBAR_ACTION: Final = "image.colorbar"


class ShotError(Exception):
    """A shot could not be made (a file did not open, a view did not settle, Qt failed)."""


# =============================================================================================
# helpers without Qt (the parent process; unit-tested)
# =============================================================================================
def parse_only(text: str | None) -> tuple[Shot, ...]:
    """The shots ``--only`` names (a comma list, in :data:`SHOTS` order); all without it.
    ``ValueError`` names an unknown or missing name."""
    if text is None:
        return SHOTS
    names = [part.strip() for part in text.split(",")]
    if not any(names):
        raise ValueError(f"--only needs one or more of {', '.join(SHOT_NAMES)}")
    unknown = sorted({n for n in names if n and n not in _BY_NAME})
    if unknown:
        raise ValueError(
            f"unknown screenshot {', '.join(unknown)}; choose from {', '.join(SHOT_NAMES)}"
        )
    wanted = {n for n in names if n}
    return tuple(shot for shot in SHOTS if shot.name in wanted)


def fixture_problems(folder: Path, shots: Sequence[Shot]) -> tuple[list[str], list[str]]:
    """``(missing, problems)`` for the fixtures ``shots`` need in ``folder``: generator names to
    generate first (no manifest entry, or a file of the entry missing at the ci profile), and
    fixtures that cannot be used (made at another profile; a broken manifest)."""
    names = sorted({name for shot in shots for name in shot.fixtures})
    try:
        text = (folder / MANIFEST).read_text("utf-8")
    except FileNotFoundError:
        return names, []
    except OSError as exc:
        return [], [f"cannot read {folder / MANIFEST}: {exc}"]
    try:
        manifest = json.loads(text)
        entries = manifest.get("fixtures", {}) if isinstance(manifest, dict) else None
        if not isinstance(entries, dict):
            raise ValueError("no 'fixtures' table")
    except ValueError as exc:
        return [], [f"{folder / MANIFEST} is not a fixture manifest ({exc})"]
    missing: list[str] = []
    problems: list[str] = []
    for name in names:
        entry = entries.get(name)
        if not isinstance(entry, dict):
            missing.append(name)
            continue
        profile = entry.get("profile", FIXTURE_PROFILE)
        if profile != FIXTURE_PROFILE:
            problems.append(
                f"{name} in {folder} was made at the {profile} profile; the screenshots show "
                f"the ci fixtures (make one with: make_fixtures.py --ci --out DIR, then "
                f"--fixtures DIR)"
            )
            continue
        files = entry.get("files", [])
        if not isinstance(files, list) or not all((folder / str(f)).is_file() for f in files):
            missing.append(name)
    return missing, problems


def generate_fixtures(folder: Path, names: Sequence[str]) -> None:
    """``make_fixtures.py --ci --only <names> --out <folder>`` (idempotent); ``ShotError`` when
    it fails."""
    command = [
        sys.executable,
        os.fspath(MAKE_FIXTURES),
        "--ci",
        "--only",
        ",".join(names),
        "--out",
        os.fspath(folder),
        "--quiet",
    ]
    print(f"generating the ci fixtures {', '.join(names)} in {folder}", flush=True)
    try:
        proc = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=GENERATE_TIMEOUT_S * len(names),
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ShotError(f"make_fixtures.py did not finish: {exc}") from exc
    if proc.returncode != 0:
        tail = (proc.stdout + proc.stderr).strip().splitlines()[-20:]
        raise ShotError(f"make_fixtures.py failed (exit {proc.returncode}):\n" + "\n".join(tail))


def child_environ(
    base: Mapping[str, str], *, app_dir: Path, native: bool, platform: str = sys.platform
) -> dict[str, str]:
    """The environment of a shot's process: offscreen Qt at scale 1 (``native``: the platform's
    own plugin), without the caller's Qt scaling, font and theme variables and TinyH5's test
    hooks, in its own app folder, with the allocator policy on macOS and no re-exec."""
    env = {k: v for k, v in base.items() if k not in QT_DROPPED_ENV + TINYH5_DROPPED_ENV}
    if native:
        env.pop("QT_QPA_PLATFORM", None)
    else:
        env["QT_QPA_PLATFORM"] = "offscreen"
    env["QT_SCALE_FACTOR"] = "1"
    env[APP_DIR_ENV] = os.fspath(app_dir)
    env[NO_REEXEC_ENV] = "1"
    if platform == "darwin":
        env[MALLOC_ENV] = "0"
    env.setdefault("PYTHONUTF8", "1")
    return env


def png_size(data: bytes) -> tuple[int, int]:
    """Width and height from a PNG's ``IHDR`` chunk; ``ValueError`` for anything else."""
    if len(data) < 24 or not data.startswith(PNG_SIGNATURE) or data[12:16] != b"IHDR":
        raise ValueError("not a PNG file")
    width, height = struct.unpack(">II", data[16:24])
    return int(width), int(height)


def shot_problems(shot: Shot, data: bytes, result: Mapping[str, Any], *, native: bool) -> list[str]:
    """What is wrong with the PNG ``data`` a child wrote for ``shot`` and its ``result``."""
    problems: list[str] = []
    try:
        width, height = png_size(data)
    except ValueError as exc:
        return [f"{shot.name}: {exc}"]
    if not native and (width, height) != SHOT_SIZE:
        problems.append(
            f"{shot.name}: {width} × {height} pixels, not {SHOT_SIZE[0]} × {SHOT_SIZE[1]}"
        )
    if not native and len(data) > MAX_BYTES:
        problems.append(f"{shot.name}: {len(data):,} B, over the {MAX_BYTES:,} B limit")
    share = float(result.get("distinct_share", 0.0))
    if share < BLANK_MIN_SHARE:
        problems.append(
            f"{shot.name}: blank ({share:.1%} of the sample pixels differ from the background, "
            f"at least {BLANK_MIN_SHARE:.0%} needed)"
        )
    return problems


def theme_problems(results: Mapping[str, Mapping[str, Any]]) -> list[str]:
    """Every dark shot must be darker on average than every light one (when both were made)."""
    lights = {n: float(r["mean_luma"]) for n, r in results.items() if r.get("theme") == "light"}
    darks = {n: float(r["mean_luma"]) for n, r in results.items() if r.get("theme") == "dark"}
    return [
        f"{dark}: mean brightness {dark_luma:.1f} is not darker than {light}'s {light_luma:.1f}"
        for dark, dark_luma in sorted(darks.items())
        for light, light_luma in sorted(lights.items())
        if dark_luma >= light_luma
    ]


def median_cut(histogram: Mapping[int, int], colours: int = PALETTE_COLOURS) -> list[int]:
    """At most ``colours`` opaque ``0xffRRGGBB`` palette entries for the ``0xAARRGGBB`` colour
    counts ``histogram``: the box of colours holding the most pixels that still spans more than
    one value is split at its weighted median along its widest channel, until there are
    ``colours`` boxes; each entry is its box's pixel-weighted mean colour. Fewer distinct
    colours than ``colours`` give each colour exactly. Deterministic (ties broken by value)."""
    items = sorted((rgb & 0xFFFFFF, count) for rgb, count in _merge_rgb(histogram).items())
    if not items:
        return []
    if len(items) <= colours:
        return [0xFF000000 | rgb for rgb, _count in items]
    # each box: (pixels in it, its colours); a box of one colour cannot be split
    boxes: list[tuple[int, list[tuple[int, int]]]] = [(sum(n for _rgb, n in items), items)]
    while len(boxes) < colours:
        splittable = [i for i, (_weight, box) in enumerate(boxes) if len(box) > 1]
        if not splittable:
            break
        best = max(splittable, key=lambda i: (boxes[i][0], -i))  # the first of the heaviest
        weight, box = boxes.pop(best)
        shift = _widest_shift(box)
        box.sort(key=lambda item: (((item[0] >> shift) & 0xFF), item[0]))
        running = 0
        cut = 1
        for position, (_rgb, count) in enumerate(box[:-1], start=1):
            running += count
            cut = position
            if running * 2 >= weight:
                break
        left = sum(n for _rgb, n in box[:cut])
        boxes.append((left, box[:cut]))
        boxes.append((weight - left, box[cut:]))
    return sorted(_mean_colour(box) for _weight, box in boxes)


def _merge_rgb(histogram: Mapping[int, int]) -> dict[int, int]:
    merged: dict[int, int] = {}
    for colour, count in histogram.items():
        rgb = int(colour) & 0xFFFFFF
        merged[rgb] = merged.get(rgb, 0) + int(count)
    return merged


def _widest_shift(box: Sequence[tuple[int, int]]) -> int:
    """The bit shift (16 red, 8 green, 0 blue) of the channel with the widest range in ``box``
    (red before green before blue on a tie)."""
    best_shift, best_range = 16, -1
    for shift in (16, 8, 0):
        values = [(rgb >> shift) & 0xFF for rgb, _count in box]
        spread = max(values) - min(values)
        if spread > best_range:
            best_shift, best_range = shift, spread
    return best_shift


def _mean_colour(box: Sequence[tuple[int, int]]) -> int:
    total = sum(count for _rgb, count in box) or 1
    red = sum(((rgb >> 16) & 0xFF) * count for rgb, count in box)
    green = sum(((rgb >> 8) & 0xFF) * count for rgb, count in box)
    blue = sum((rgb & 0xFF) * count for rgb, count in box)
    return (
        0xFF000000 | (round(red / total) << 16) | (round(green / total) << 8) | round(blue / total)
    )


@dataclass(frozen=True, slots=True)
class Legibility:
    """How far a palette reduction moved the pixels: ``pixels`` compared, ``within`` of them
    no further than :data:`LEGIBLE_CHANNEL_ERROR` in any channel, ``outliers`` further than
    :data:`LEGIBLE_OUTLIER_ERROR`, and the largest channel error."""

    pixels: int
    within: int
    outliers: int
    worst: int

    @property
    def within_share(self) -> float:
        return self.within / self.pixels if self.pixels else 0.0

    @property
    def outlier_share(self) -> float:
        return self.outliers / self.pixels if self.pixels else 1.0

    @property
    def ok(self) -> bool:
        """Text stays legible: the thresholds of the module notes."""
        return (
            self.pixels > 0
            and self.within_share >= LEGIBLE_MIN_SHARE
            and self.outlier_share <= LEGIBLE_MAX_OUTLIER_SHARE
        )

    def text(self) -> str:
        return (
            f"{self.within_share:.3%} of the pixels within {LEGIBLE_CHANNEL_ERROR}, "
            f"{self.outliers:,} further than {LEGIBLE_OUTLIER_ERROR}, largest error {self.worst}"
        )


def legibility(original: Sequence[int], reduced: Sequence[int]) -> Legibility:
    """Compare a palette-reduced image with its full-colour original, both as equally long
    ``0xAARRGGBB`` pixel sequences in the same order (alpha ignored)."""
    if len(original) != len(reduced) or not original:
        raise ValueError("the images differ in size")
    errors: Counter[int] = Counter()
    pairs: Counter[tuple[int, int]] = Counter(
        (a & 0xFFFFFF, b & 0xFFFFFF) for a, b in zip(original, reduced, strict=True)
    )
    for (a, b), count in pairs.items():
        error = max(abs(((a >> s) & 0xFF) - ((b >> s) & 0xFF)) for s in (16, 8, 0))
        errors[error] += count
    return Legibility(
        pixels=len(original),
        within=sum(n for error, n in errors.items() if error <= LEGIBLE_CHANNEL_ERROR),
        outliers=sum(n for error, n in errors.items() if error > LEGIBLE_OUTLIER_ERROR),
        worst=max(errors),
    )


def error_text(error: object) -> str:
    """An ``ErrorInfo``'s message, with its detail when that adds something."""
    message = str(getattr(error, "user_message", "") or "")
    detail = str(getattr(error, "detail", "") or "")
    if detail and detail not in message:
        return f"{message} ({detail})" if message else detail
    return message or repr(error)


def luma(rgb: int) -> float:
    """Rec. 601 brightness (0-255) of a ``0xAARRGGBB`` colour."""
    return 0.299 * ((rgb >> 16) & 0xFF) + 0.587 * ((rgb >> 8) & 0xFF) + 0.114 * (rgb & 0xFF)


def sample_stats(pixels: Sequence[int], width: int, height: int) -> tuple[float, float]:
    """``(share of sample pixels unlike the most common sample colour, mean sample
    brightness)`` over every :data:`SAMPLE_STEP`-th pixel of every :data:`SAMPLE_STEP`-th row
    of a row-major ``0xAARRGGBB`` image."""
    if width <= 0 or height <= 0 or len(pixels) != width * height:
        raise ValueError("the pixel count does not match the size")
    samples = [
        pixels[y * width + x] & 0xFFFFFF
        for y in range(SAMPLE_STEP // 2, height, SAMPLE_STEP)
        for x in range(SAMPLE_STEP // 2, width, SAMPLE_STEP)
    ] or [pixel & 0xFFFFFF for pixel in pixels]  # an image smaller than the sampling grid
    counts = Counter(samples)
    _background, most = counts.most_common(1)[0]
    distinct = 1.0 - most / len(samples)
    mean = sum(luma(rgb) * n for rgb, n in counts.items()) / len(samples)
    return distinct, mean


def user_markers() -> tuple[str, ...]:
    """Lower-case texts a committed shot's file paths must not contain: the home folder and
    the login name (each only when it is known and at least 3 characters long)."""
    found: list[str] = []
    with contextlib.suppress(RuntimeError, OSError, KeyError):  # no home folder
        found.append(os.path.abspath(Path.home()))
    with contextlib.suppress(OSError, KeyError, ImportError):  # no login name
        found.append(getpass.getuser())
    return tuple(sorted({text.lower() for text in found if len(text.strip(os.sep)) >= 3}))


def names_user(path: str | os.PathLike[str], markers: Sequence[str]) -> bool:
    """Whether the absolute form of ``path`` (as TinyH5 shows it: ``os.path.abspath``, links
    not resolved) contains one of ``markers``, case-insensitively."""
    shown = os.path.abspath(path).lower()
    return any(marker in shown for marker in markers)


def link_base(*, committed: bool, markers: Sequence[str]) -> Path | None:
    """The folder that receives the links the shots open: the temporary folder; for PNGs that
    go into the repository, the first of it and ``/tmp`` (POSIX) whose path names nobody and
    that is a writable folder, ``None`` when neither is."""
    temp = Path(tempfile.gettempdir())
    if not committed:
        return temp
    candidates = [temp, POSIX_TMP] if os.name == "posix" else [temp]
    for folder in candidates:
        if not names_user(folder, markers) and folder.is_dir() and os.access(folder, os.W_OK):
            return folder
    return None


def fixture_files(folder: Path, names: Sequence[str]) -> list[str]:
    """Every file the fixtures ``names`` made in ``folder`` (their manifest entries' ``files``;
    the sources of zoo.h5's external links and virtual datasets included), sorted."""
    manifest = json.loads((folder / MANIFEST).read_text("utf-8"))
    entries = manifest["fixtures"]
    return sorted({str(f) for name in names for f in entries[name]["files"]})


def link_files(source: Path, files: Sequence[str], dest: Path) -> str:
    """Make each of ``files`` of ``source`` appear in ``dest`` under its own name: a symbolic
    link to it, else a hard link (Windows without the symbolic-link right), else a copy (another
    volume). Returns how the last file was linked (``"symlink"``, ``"hardlink"`` or ``"copy"``)."""
    how = "symlink"
    for name in files:
        original = (source / name).resolve()
        target = dest / name
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.symlink(original, target)
            how = "symlink"
        except OSError:
            try:
                os.link(original, target)
                how = "hardlink"
            except OSError:
                shutil.copyfile(original, target)
                how = "copy"
    return how


def inside(path: Path, folder: Path) -> bool:
    """Whether ``path`` is ``folder`` or lies below it (both resolved)."""
    try:
        path.resolve().relative_to(folder.resolve())
    except ValueError:
        return False
    return True


# =============================================================================================
# the parent: fixtures, one child per shot, checks, the files in --out
# =============================================================================================
def _write_atomically(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    try:
        temporary.write_bytes(data)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _run_child(
    shot: Shot, *, fixtures: Path, work: Path, native: bool
) -> tuple[bytes | None, dict[str, Any], list[str]]:
    """One shot in its own process: ``(png bytes, result, problems)``."""
    folder = work / shot.name
    folder.mkdir(parents=True, exist_ok=True)
    png = folder / "shot.png"
    result_file = folder / "result.json"
    command = [
        sys.executable,
        os.fspath(Path(__file__).resolve()),
        "--child",
        shot.name,
        "--fixtures",
        os.fspath(fixtures),
        "--shot-file",
        os.fspath(png),
        "--result-file",
        os.fspath(result_file),
    ]
    if native:
        command.append("--native")
    env = child_environ(os.environ, app_dir=folder / "app", native=native)
    started = time.perf_counter()
    try:
        proc = subprocess.run(
            command,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=CHILD_TIMEOUT_S,
            env=env,
            cwd=os.fspath(REPO),
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        output = _text(exc.stdout) + _text(exc.stderr)
        return None, {}, [f"{shot.name}: no screenshot within {CHILD_TIMEOUT_S:g} s{_tail(output)}"]
    seconds = time.perf_counter() - started
    result: dict[str, Any] = {}
    with contextlib.suppress(OSError, ValueError):
        loaded = json.loads(result_file.read_text("utf-8"))
        if isinstance(loaded, dict):
            result = loaded
    result["process_s"] = round(seconds, 2)
    output = proc.stdout + proc.stderr
    if proc.returncode != 0 or not png.is_file():
        error = result.get("error") or f"exit {proc.returncode}"
        return None, result, [f"{shot.name}: {error}{_tail(output)}"]
    data = png.read_bytes()
    return data, result, shot_problems(shot, data, result, native=native)


def _text(value: object) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    return value if isinstance(value, str) else ""


def _tail(output: str, lines: int = 25) -> str:
    kept = output.strip().splitlines()[-lines:]
    return ("\n  " + "\n  ".join(kept)) if kept else ""


def _describe(shot: Shot, data: bytes, result: Mapping[str, Any]) -> str:
    width, height = png_size(data)
    encoding = result.get("encoding", "?")
    if encoding == "palette":
        encoding = f"palette of {result.get('colours', '?')} colours"
    ratio = result.get("device_pixel_ratio", 1.0)
    return (
        f"{width} × {height} px (device pixel ratio {ratio:g}), {len(data):,} B, {encoding}, "
        f"{shot.theme}, mean brightness {float(result.get('mean_luma', 0.0)):.1f}, "
        f"{float(result.get('process_s', 0.0)):.1f} s"
    )


def layout_text(result: Mapping[str, Any]) -> str:
    """The shot's layout signature as one line of JSON (``null`` when the child recorded
    none)."""
    return json.dumps(result.get("layout"), sort_keys=True, separators=(",", ":"))


def _prepare_fixtures(fixtures: Path, shots: Sequence[Shot]) -> None:
    """The ci fixtures ``shots`` need, generated in ``fixtures`` when missing; ``ShotError``
    when one cannot be used or made."""
    missing, problems = fixture_problems(fixtures, shots)
    if problems:
        raise ShotError("; ".join(problems))
    if not missing:
        return
    fixtures.mkdir(parents=True, exist_ok=True)
    generate_fixtures(fixtures, missing)
    missing, problems = fixture_problems(fixtures, shots)
    problems += [f"the fixture {name} was not generated in {fixtures}" for name in missing]
    if problems:
        raise ShotError("; ".join(problems))


def _link_folder(out: Path) -> Path:
    """A fresh folder for the fixture links (module notes, "File paths")."""
    committed = inside(out, REPO)
    markers = user_markers()
    base = link_base(committed=committed, markers=markers)
    if base is None:
        raise ShotError(
            f"the screenshots would show file paths under {tempfile.gettempdir()}, which names "
            f"your home folder or login; set TMPDIR to a folder whose path does not"
        )
    folder = Path(tempfile.mkdtemp(prefix=LINK_PREFIX, dir=os.fspath(base)))
    if names_user(folder, markers):
        if committed:
            shutil.rmtree(folder, ignore_errors=True)
            raise ShotError(f"the screenshots would show file paths under {folder}")
        print(f"note: the screenshots show file paths under {folder}", flush=True)
    return folder


def parent_main(args: argparse.Namespace, shots: Sequence[Shot]) -> int:
    fixtures: Path = args.fixtures.resolve()
    out: Path = args.out.resolve()
    native: bool = args.native
    try:
        _prepare_fixtures(fixtures, shots)
        data_dir = _link_folder(out)
    except (ShotError, OSError, ValueError) as exc:
        print(f"make_screenshots: {exc}", file=sys.stderr)
        return 1
    work: Path | None = None
    made: dict[str, tuple[Shot, bytes, dict[str, Any]]] = {}
    failures: list[str] = []
    try:
        names = sorted({name for shot in shots for name in shot.fixtures})
        how = link_files(fixtures, fixture_files(fixtures, names), data_dir)
        print(f"fixtures from {fixtures}, opened as {data_dir} ({how})", flush=True)
        work = Path(tempfile.mkdtemp(prefix=LINK_PREFIX + "work-"))
        for shot in shots:
            print(f"== {shot.name}: {shot.shows}", flush=True)
            data, result, shot_failures = _run_child(
                shot, fixtures=data_dir, work=work, native=native
            )
            if data is None or shot_failures:
                failures.extend(shot_failures)
                continue
            made[shot.name] = (shot, data, result)
        failures.extend(theme_problems({name: r for name, (_s, _d, r) in made.items()}))
        for name, (shot, data, result) in made.items():
            if any(problem.startswith(f"{name}:") for problem in failures):
                continue
            target = out / (shot.native_name() if native else shot.file_name)
            _write_atomically(target, data)
            print(f"wrote {_display(target)}: {_describe(shot, data, result)}", flush=True)
            print(f"{shot.name} {LAYOUT_LABEL} {layout_text(result)}", flush=True)
    except (OSError, ValueError, KeyError) as exc:
        failures.append(f"cannot make the screenshots: {exc!r}")
    finally:
        shutil.rmtree(data_dir, ignore_errors=True)
        if work is not None:
            shutil.rmtree(work, ignore_errors=True)
    if failures:
        for problem in failures:
            print(f"make_screenshots: {problem}", file=sys.stderr)
        return 1
    kind = "native comparison shots" if native else "screenshots"
    print(f"{len(made)} {kind} in {_display(out)}", flush=True)
    return 0


def _display(path: Path) -> str:
    try:
        return path.relative_to(REPO).as_posix()
    except ValueError:
        return os.fspath(path)


# =============================================================================================
# the child: one shot of the real window (Qt)
# =============================================================================================
class Steady:
    """A condition that holds while ``signature()`` equals its value at the previous call
    (the first call compares with the value at construction): a change makes one call False,
    so :meth:`_Driver.quiet` starts its quiet period again."""

    def __init__(self, signature: Callable[[], object]) -> None:
        self._signature = signature
        self._last: object = signature()

    def __call__(self) -> bool:
        now = self._signature()
        same = bool(now == self._last)
        self._last = now
        return same


def canvas_axes(canvas: Any) -> list[Any]:
    """The image canvas' visible pyqtgraph axes (the plot's and the colour bar's), by
    orientation."""
    import pyqtgraph as pg  # the canvas exists: pyqtgraph is imported

    axes = [
        item
        for item in canvas.scene().items()
        if isinstance(item, pg.AxisItem) and item.isVisible()
    ]
    return sorted(axes, key=lambda axis: str(axis.orientation))


def forget_axis_text_space(canvas: Any) -> None:
    """Size every visible axis of the image canvas for the labels it shows now, at its next
    paint. pyqtgraph's ``AxisItem._updateMaxTextSize`` widens a vertical axis for a wider tick
    label at once but narrows it only when its labels get more than 10 px narrower (a
    horizontal axis's height likewise), so an axis remembers the labels of every view it has
    painted: a passing view with wider labels (on a slower run) left it up to 10 px wider and
    the image smaller. With no text space remembered, the next paint sizes it from its labels
    alone."""
    for axis in canvas_axes(canvas):
        if axis.orientation in ("left", "right"):
            axis.textWidth = 0
        else:
            axis.textHeight = 0
        axis.picture = None  # the cached drawing skips the measurement
        axis.update()


class _Driver:
    """Drives the window of one shot on the UI thread: :meth:`wait` runs the event loop until a
    condition holds (a local ``QEventLoop`` polled by a ``QTimer``, both children of the
    driver's host object and deleted on this thread)."""

    def __init__(self, parts: Any) -> None:
        from PySide6.QtCore import QObject

        self.parts = parts
        self.app: Any = parts.app
        self.window: Any = parts.window
        self.services: Any = parts.services
        self.host: Any = QObject()

    def close(self) -> None:
        import shiboken6

        shiboken6.delete(self.host)

    def wait(
        self, predicate: Callable[[], bool], what: str, timeout_s: float = STEP_TIMEOUT_S
    ) -> None:
        """Run the event loop until ``predicate()`` holds; ``ShotError`` after ``timeout_s``."""
        import shiboken6
        from PySide6.QtCore import QEventLoop, Qt, QTimer

        if predicate():
            return
        loop = QEventLoop(self.host)
        timer = QTimer(self.host)
        timer.setTimerType(Qt.TimerType.PreciseTimer)
        timer.setInterval(POLL_MS)
        deadline = time.monotonic() + timeout_s
        state: dict[str, BaseException | bool | None] = {"ok": False, "error": None}

        def check() -> None:
            try:
                if predicate():
                    state["ok"] = True
                    loop.quit()
                elif time.monotonic() > deadline:
                    loop.quit()
            except Exception as exc:  # the condition itself failed: stop and report it
                state["error"] = exc
                loop.quit()

        timer.timeout.connect(check)
        timer.start()
        try:
            loop.exec()
        finally:
            timer.stop()
            shiboken6.delete(timer)
            shiboken6.delete(loop)
        error = state["error"]
        if isinstance(error, BaseException):
            raise ShotError(f"checking for {what} failed: {error!r}") from error
        if not state["ok"]:
            raise ShotError(f"timed out after {timeout_s:g} s waiting for {what}")

    def idle(self, ms: int) -> None:
        """Run the event loop for ``ms`` milliseconds."""
        end = time.monotonic() + ms / 1000.0
        self.wait(lambda: time.monotonic() >= end, f"{ms} ms to pass", timeout_s=ms / 1000 + 5)

    def quiet(self, settled: Callable[[], bool], what: str) -> None:
        """Wait until ``settled()`` and the services are idle, then until both stay so for
        :data:`QUIET_MS` (a change meanwhile starts the quiet period again)."""
        deadline = time.monotonic() + STEP_TIMEOUT_S
        # state["since"]: when the current quiet period began; state["calm"]: it lasted
        state: dict[str, float | bool] = {"since": 0.0, "calm": False}

        def still() -> bool:
            if not (settled() and self.services_idle()):
                state["calm"] = False
                return True
            return time.monotonic() - float(state["since"]) >= QUIET_MS / 1000.0

        while True:
            self.wait(lambda: settled() and self.services_idle(), what)
            state["since"], state["calm"] = time.monotonic(), True
            self.wait(still, what)
            if state["calm"]:
                return
            if time.monotonic() > deadline:
                raise ShotError(f"{what} did not stay settled for {QUIET_MS} ms")

    def services_idle(self) -> bool:
        """The I/O thread has nothing queued or running, no task runs (the status bar shows
        none) and the worker is up."""
        io = self.services.io
        return bool(
            io.pending_count() == 0
            and io.busy() is None
            and len(self.services.tasks) == 0
            and self.services.worker.state == "ready"
        )

    def layout_signature(self) -> dict[str, Any]:
        """What the window's layout and the image's view are now (each shot's result records
        it, the run prints it; the image shot's quiet period starts again whenever it
        changes): every visible splitter's sizes and, on the Image tab, its canvas' view rect,
        device target, view box geometry, axis sizes, colour bar and levels (None before the
        canvas is built)."""
        from PySide6.QtWidgets import QSplitter

        window = self.window
        out: dict[str, Any] = {
            "splitters": [
                [int(n) for n in splitter.sizes()]
                for splitter in window.findChildren(QSplitter)
                if splitter.isVisible()
            ]
        }
        if window.center().page() != "image":
            return out
        panel = window.image_panel()
        canvas = panel.canvas()
        if canvas is None:
            out["image"] = None
            return out
        rect = canvas.view_rect()
        box = canvas.getPlotItem().getViewBox().geometry()
        levels = panel.controller.levels
        out["image"] = {
            "view": [round(float(v), 3) for v in (rect.r0, rect.r1, rect.c0, rect.c1)],
            "target": [int(n) for n in canvas.device_target()],
            "box": [round(float(v), 2) for v in (box.x(), box.y(), box.width(), box.height())],
            "axes": [
                [str(axis.orientation), round(float(axis.width()), 2), round(axis.height(), 2)]
                for axis in canvas_axes(canvas)
            ],
            "colorbar": [bool(canvas.colorbar_visible()), *canvas.colorbar_texts()],
            "levels": None if levels is None else [str(levels.lo), str(levels.hi)],
        }
        return out

    # ------------------------------------------------------------------ steps
    def start(self, theme: Theme, *, native: bool) -> None:
        """The theme, the window shown at 1280 × 800 and the worker ready."""
        window = self.window
        window.set_theme(theme)
        window.show()
        # after the first show, which fits a first-start window to the screen (the offscreen
        # screen is 800 px wide)
        window.resize(*SHOT_SIZE)
        if native:  # the desktop decides the final size (a small screen may clamp it)
            window.raise_()
            window.activateWindow()
        self.wait(
            lambda: (
                window.windowHandle() is not None
                and bool(window.windowHandle().isExposed())
                and (native or (window.width(), window.height()) == SHOT_SIZE)
            ),
            "the window to show at 1280 × 800",
        )
        worker = self.services.worker
        self.wait(
            lambda: worker.state in ("ready", "unavailable", "stopped"),
            "the background worker to start",
        )
        if worker.state != "ready":
            raise ShotError(f"the background worker is {worker.state}")

    def open(self, path: Path, object_path: str | None = None) -> int:
        """Open ``path`` (selecting ``object_path`` once it is open, as the command line does);
        its file id."""
        from tinyh5.services.cli import OpenRequest
        from tinyh5.services.types import FileOpened, FileOpenFailed

        browse = self.services.browse
        seen: list[object] = []

        def opened(event: object) -> None:
            seen.append(event)

        browse.fileOpened.connect(opened)
        browse.fileOpenFailed.connect(opened)
        try:
            self.window.opener().open_request(OpenRequest(os.fspath(path), object_path))
            self.wait(lambda: bool(seen), f"{path.name} to open")
        finally:
            for signal in (browse.fileOpened, browse.fileOpenFailed):
                with contextlib.suppress(RuntimeError, TypeError):
                    signal.disconnect(opened)
        event = seen[0]
        if isinstance(event, FileOpenFailed):
            raise ShotError(f"{path.name} did not open: {error_text(event.error)}")
        if not isinstance(event, FileOpened):
            raise ShotError(f"unexpected open event {event!r}")
        fid = int(event.file_id)
        model = self.window.model()
        self.wait(lambda: any(f == fid for f, _name in model.files()), f"{path.name}'s tree row")
        return fid

    def select(self, fid: int, path: str) -> None:
        """``path`` of file ``fid`` selected (the open's own navigation finished first)."""
        nav = self.window.navigation()
        failures: list[object] = []

        def failed(error: object) -> None:
            failures.append(error)

        nav.navigationFailed.connect(failed)
        try:
            self.wait(lambda: bool(failures) or not nav.busy, f"the window to select {path}")
            if not failures and not self._located(fid, path):
                nav.go(fid, path)
                self.wait(lambda: bool(failures) or not nav.busy, f"the window to select {path}")
        finally:
            with contextlib.suppress(RuntimeError, TypeError):
                nav.navigationFailed.disconnect(failed)
        if failures:
            raise ShotError(f"{path} could not be selected: {error_text(failures[0])}")
        if not self._located(fid, path):
            raise ShotError(f"the window did not select {path}")

    def _located(self, fid: int, path: str) -> bool:
        entry = self.window.navigation().location()
        return (
            entry is not None
            and getattr(entry, "file_id", None) == fid
            and getattr(entry, "path", None) == path
        )

    def tab(self, action_id: str, page: str, path: str) -> None:
        """Show the center's ``page`` for the selected dataset through ``action_id``."""
        center = self.window.center()
        action = self.window.registry.action(action_id)
        self.wait(action.isEnabled, f"{action_id} to be enabled")
        if center.page() != page:
            action.trigger()
        self.wait(lambda: center.page() == page, f"the {page} tab for {path}")

    def grid_settled(self, fid: int, path: str) -> Callable[[], bool]:
        panel = self.window.grid_panel()
        controller = panel.controller

        def settled() -> bool:
            if panel.current() != (fid, path) or controller.phase != "ready":
                return False
            if controller.tile_errors:
                raise ShotError(f"a tile of {path} could not be read")
            return bool(
                controller.filled
                and controller.rows.view_px > 0
                and controller.cols.view_px > 0
                and controller.needed
            )

        return settled

    def inspector_shows(self, fid: int, path: str) -> Callable[[], bool]:
        inspector = self.window.inspector()

        def shows() -> bool:
            return inspector.current() == (fid, path) and inspector.info() is not None

        return shows

    # ------------------------------------------------------------------ the four shots
    def browse_light(self, fixtures: Path) -> None:
        self.open(fixtures / "zoo.h5")
        fid = self.open(fixtures / "big_table.h5", TABLE_OBJECT)
        self.select(fid, TABLE_OBJECT)
        self.window.set_pane_visible("inspector", True)
        self.tab("view.center_data", "data", TABLE_OBJECT)
        grid = self.grid_settled(fid, TABLE_OBJECT)
        inspector = self.inspector_shows(fid, TABLE_OBJECT)
        self.quiet(lambda: grid() and inspector(), f"the Data tab of {TABLE_OBJECT}")

    def plot_dark(self, fixtures: Path) -> None:
        # beside the Inspector the plot is about 350 px wide and the row axis's nine-digit tick
        # labels run into each other; without it the plot gets about 670 px
        self.window.set_pane_visible("inspector", False)
        fid = self.open(fixtures / "huge_sparse.h5", SERIES_OBJECT)
        self.select(fid, SERIES_OBJECT)
        self.tab("view.center_plot", "plot", SERIES_OBJECT)
        plot = self.window.plot_panel()
        controller = plot.controller

        def settled() -> bool:
            if plot.current() != (fid, SERIES_OBJECT) or plot.sync_pending():
                return False
            phase = controller.phase
            if phase in ("error", "empty"):
                raise ShotError(f"the plot of {SERIES_OBJECT} is {phase}")
            return bool(phase == "ready" and not controller.approximate and plot.view is not None)

        self.wait(settled, f"the exact plot of {SERIES_OBJECT}")
        since = time.perf_counter_ns()

        def painted() -> bool:
            return any(
                part == "plot" and start >= since for part, start, _ms in plot.paint_trace.entries()
            )

        self.window.update()
        with contextlib.suppress(ShotError):  # a window no screen shows gets no paint event
            self.wait(painted, "a painted plot frame", timeout_s=5.0)
        self.quiet(settled, f"the plot of {SERIES_OBJECT}")

    def image_light(self, fixtures: Path) -> None:
        from tinyh5.ui.image.controller import LOADING_SUFFIX

        fid = self.open(fixtures / "zoo.h5", IMAGE_OBJECT)
        self.select(fid, IMAGE_OBJECT)
        self.tab("view.center_image", "image", IMAGE_OBJECT)
        panel = self.window.image_panel()
        controller = panel.controller

        def settled() -> bool:
            if panel.current() != (fid, IMAGE_OBJECT):
                return False
            phase = controller.phase
            if phase in ("error", "empty", "stopped"):
                raise ShotError(f"the image of {IMAGE_OBJECT} is {phase}")
            return bool(
                phase == "ready"
                and panel.canvas() is not None  # pyqtgraph is ready and the canvas draws
                and not controller.mapping_pending()
                and LOADING_SUFFIX not in controller.status_text()
            )

        self.wait(settled, f"the image of {IMAGE_OBJECT}")
        registry = self.window.registry
        colormap = registry.action(IMAGE_COLORMAP_ACTION)
        self.wait(colormap.isEnabled, "the Viridis colormap to be enabled")
        colormap.trigger()
        colorbar = registry.action(IMAGE_COLORBAR_ACTION)
        if not colorbar.isChecked():
            colorbar.trigger()

        def styled() -> bool:
            return bool(
                settled() and controller.colormap == "viridis" and controller.colorbar is True
            )

        what = f"the Viridis image of {IMAGE_OBJECT} with its colour bar"
        self.wait(styled, what)
        canvas = panel.canvas()
        if canvas is None:  # settled() needs it; for type checkers
            raise ShotError(f"the image of {IMAGE_OBJECT} has no canvas")
        forget_axis_text_space(canvas)
        canvas.fit()
        since = time.perf_counter_ns()

        def painted() -> bool:  # the axes measured the labels they show now
            return any(
                part == "image" and start >= since
                for part, start, _ms in panel.paint_trace.entries()
            )

        canvas.viewport().update()
        with contextlib.suppress(ShotError):  # a window no screen shows gets no paint event
            self.wait(painted, "a painted image frame", timeout_s=5.0)
        steady = Steady(self.layout_signature)
        self.quiet(lambda: styled() and steady(), what)

    def search_dark(self, fixtures: Path) -> None:
        fid = self.open(fixtures / "wide_group.h5")
        self.select(fid, "/")
        self.window.registry.action("edit.search_file").trigger()
        pane = self.window.search_pane()
        self.wait(lambda: not pane.isHidden(), "the Search Results pane")
        pane.start(SEARCH_TEXT)
        controller = pane.controller

        def finished() -> bool:
            state = controller.state()
            if state.phase in ("failed", "unavailable"):
                raise ShotError(f"the search is {state.phase}: {error_text(state.error)}")
            return bool(
                state.phase in ("done", "stopped")
                and state.query == SEARCH_TEXT
                and state.matches > 0
                and controller.pending() == 0
            )

        self.wait(finished, f"the search for {SEARCH_TEXT}")
        # the results get most of the sidebar, as a user drags the splitter (the tree above
        # shows only the file's three groups)
        sidebar = self.window.sidebar()
        sizes = [int(n) for n in sidebar.sizes()]
        if len(sizes) == 2 and sum(sizes) > 0:
            tree = round(sum(sizes) * (1.0 - SEARCH_PANE_SHARE))
            sidebar.setSizes([tree, sum(sizes) - tree])
        pane.focus_results()
        self.quiet(finished, f"the results of the search for {SEARCH_TEXT}")

    # ------------------------------------------------------------------ grab and save
    def grab(self) -> Any:
        """The window's pixels as an opaque ``QImage`` (``Format_RGB32``)."""
        from PySide6.QtGui import QImage

        pixmap = self.window.grab()
        if pixmap.isNull():
            raise ShotError("the window could not be grabbed")
        image = pixmap.toImage().convertToFormat(QImage.Format.Format_RGB32)
        image.setDotsPerMeterX(DOTS_PER_METER)
        image.setDotsPerMeterY(DOTS_PER_METER)
        return image

    def shutdown(self) -> None:
        """The app's own shutdown path (``app.shutdown_app``; an I/O thread that does not stop
        ends the process with exit code 1 there), then the window closes."""
        from tinyh5 import app as app_module

        parts = self.parts
        try:
            app_module.shutdown_app(parts.window, parts.services, parts.settings, exit_code=1)
        finally:
            parts.finish()
            self.window.close()
            self.app.processEvents()


def encode_png(image: Any) -> bytes:
    """``image`` as PNG bytes (Qt, zlib level 9); ``ShotError`` when Qt fails."""
    from PySide6.QtCore import QBuffer, QByteArray, QIODevice

    data = QByteArray()
    buffer = QBuffer(data)
    buffer.open(QIODevice.OpenModeFlag.WriteOnly)
    try:
        ok = image.save(buffer, PNG_FORMAT, PNG_QUALITY)
    finally:
        buffer.close()
    if not ok:
        raise ShotError("Qt could not encode the PNG")
    return bytes(data.data())


def image_pixels(image: Any) -> list[int]:
    """The ``0xAARRGGBB`` pixels of an ``Format_RGB32`` image, row by row."""
    width, height = int(image.width()), int(image.height())
    line = int(image.bytesPerLine())
    raw = bytes(image.constBits())
    pixels: list[int] = []
    for y in range(height):
        row = raw[y * line : y * line + width * 4]
        pixels.extend(value for (value,) in struct.iter_unpack("=I", row))
    return pixels


def reduce_palette(image: Any, pixels: Sequence[int]) -> tuple[Any, int, Legibility]:
    """``(Indexed8 image, colours, legibility)``: ``image`` (``Format_RGB32``) mapped by Qt to
    the median-cut palette of its own colours (nearest colour, no dithering)."""
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QImage

    palette = median_cut(Counter(pixels))
    flags = Qt.ImageConversionFlag.ThresholdDither | Qt.ImageConversionFlag.AvoidDither
    reduced = image.convertToFormat(QImage.Format.Format_Indexed8, palette, flags)
    if reduced.isNull():
        raise ShotError("Qt could not reduce the image to a palette")
    reduced.setDotsPerMeterX(DOTS_PER_METER)
    reduced.setDotsPerMeterY(DOTS_PER_METER)
    back = image_pixels(reduced.convertToFormat(QImage.Format.Format_RGB32))
    return reduced, len(palette), legibility(pixels, back)


def save_shot(image: Any) -> tuple[bytes, dict[str, Any]]:
    """The PNG of ``image`` (``Format_RGB32``) and what the result records about it: the
    palette reduction when it keeps text legible and is smaller, else full colour (the parent
    fails a shot over :data:`MAX_BYTES` either way)."""
    full = encode_png(image)
    pixels = image_pixels(image)
    width, height = int(image.width()), int(image.height())
    distinct, mean = sample_stats(pixels, width, height)
    reduced, colours, check = reduce_palette(image, pixels)
    info: dict[str, Any] = {
        "encoding": "rgb",
        "full_colour_bytes": len(full),
        "distinct_share": round(distinct, 4),
        "mean_luma": round(mean, 2),
        "palette_colours": colours,
        "palette_check": check.text(),
        "palette_legible": check.ok,
    }
    if not check.ok:
        return full, info
    small = encode_png(reduced)
    info["palette_bytes"] = len(small)
    if len(small) >= len(full):
        return full, info
    info.update({"encoding": "palette", "colours": colours})
    return small, info


def child_main(args: argparse.Namespace) -> int:
    """One shot (the ``--child`` process): build the app, drive it, grab, save, write the
    result, shut down. 0 when the shot and the shutdown succeeded."""
    import faulthandler
    import traceback

    faulthandler.enable()
    shot = _BY_NAME[args.child]
    result: dict[str, Any] = {"name": shot.name, "theme": shot.theme}
    started = time.perf_counter()
    driver: _Driver | None = None
    ok = False
    try:
        driver = _build_child()
        _child_shot(driver, shot, args, result)
        ok = True
    except ShotError as exc:
        result["error"] = str(exc)
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()
    result["child_s"] = round(time.perf_counter() - started, 2)
    try:  # before the shutdown, which ends the process at once when the I/O thread hangs
        _write_atomically(
            Path(args.result_file), json.dumps(result, indent=1, sort_keys=True).encode()
        )
    except OSError as exc:
        print(f"make_screenshots: cannot write {args.result_file}: {exc}", file=sys.stderr)
        ok = False
    if driver is not None:
        try:
            driver.shutdown()
        except Exception:
            traceback.print_exc()
            ok = False
        finally:
            driver.close()
    return 0 if ok else 1


def _build_child() -> _Driver:
    """Logging, the allocator policy and the app as ``app.main`` sets them up, in this shot's
    own ``TINYH5_APP_DIR``."""
    from tinyh5 import app as app_module
    from tinyh5.services.cli import CliArgs
    from tinyh5.services.paths import AppPaths

    paths = AppPaths.default()
    app_module.setup_logging(paths)
    app_module.apply_allocator_policy()  # macOS: already "0" (no re-exec); Linux: mallopt
    return _Driver(app_module.build_app(CliArgs((), (), None), paths))


def _child_shot(
    driver: _Driver, shot: Shot, args: argparse.Namespace, result: dict[str, Any]
) -> None:
    from PySide6.QtCore import qVersion
    from PySide6.QtGui import QGuiApplication

    result["qt_platform"] = str(QGuiApplication.platformName())
    result["qt_version"] = str(qVersion())
    driver.start(shot.theme, native=bool(args.native))
    scenario: Callable[[Path], None] = getattr(driver, shot.name.replace("-", "_"))
    scenario(Path(args.fixtures))
    result["layout"] = driver.layout_signature()
    image = driver.grab()
    result["device_pixel_ratio"] = float(driver.window.devicePixelRatioF())
    result["width"], result["height"] = int(image.width()), int(image.height())
    data, info = save_shot(image)
    result.update(info)
    result["bytes"] = len(data)
    _write_atomically(Path(args.shot_file), data)


# =============================================================================================
# command line
# =============================================================================================
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="make_screenshots.py",
        description=(
            "Render the README screenshots (browse-light, plot-dark, image-light, search-dark) "
            "of the real window offscreen at 1280 x 800, device pixel ratio 1, from the ci "
            "fixtures."
        ),
    )
    env_fixtures = os.environ.get(FIXTURES_ENV, "").strip()
    parser.add_argument(
        "--fixtures",
        type=Path,
        default=Path(env_fixtures) if env_fixtures else DEFAULT_FIXTURES,
        metavar="DIR",
        help="the ci fixture folder; missing fixtures are generated there "
        "(default: $TINYH5_FIXTURES or fixtures/)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT,
        metavar="DIR",
        help="where the PNGs go (default: docs/screenshots)",
    )
    parser.add_argument(
        "--only",
        metavar="NAMES",
        help=f"comma-separated subset of: {', '.join(SHOT_NAMES)}",
    )
    parser.add_argument(
        "--native",
        action="store_true",
        help="capture the platform's own window instead (a real window opens and closes "
        "again; saved as <name>-native.png, for comparison only: needs an --out folder "
        "outside the repository)",
    )
    parser.add_argument("--child", choices=SHOT_NAMES, help=argparse.SUPPRESS)
    parser.add_argument("--shot-file", help=argparse.SUPPRESS)
    parser.add_argument("--result-file", help=argparse.SUPPRESS)
    return parser


def _tolerant_streams() -> None:
    """Characters the console cannot encode (``×`` on a narrow Windows code page) print as
    ``?`` instead of ending the run."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            with contextlib.suppress(ValueError, OSError):
                reconfigure(errors="replace")


def main(argv: Sequence[str] | None = None) -> int:
    _tolerant_streams()
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.child is not None:
        if not args.shot_file or not args.result_file:
            parser.error("--child needs --shot-file and --result-file")
        return child_main(args)
    try:
        shots = parse_only(args.only)
    except ValueError as exc:
        parser.error(str(exc))
    if args.native and inside(args.out, REPO):
        parser.error(
            "--native shots are for comparison only: pass --out with a folder outside the "
            "repository"
        )
    return parent_main(args, shots)


if __name__ == "__main__":
    raise SystemExit(main())
