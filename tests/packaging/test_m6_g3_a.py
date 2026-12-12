"""Gate 3 (a) of Milestone 6 (contract section 9, after wave 3): ``make_screenshots.py`` run twice.

Both runs make all four README shots into folders outside the repository. The first runs in a
user's plain environment. The second is adversarial: it runs from another working folder with
a relative ``--out`` whose four files already hold junk, takes the fixtures from
``TINYH5_FIXTURES`` instead of ``--fixtures``, names the shots out of order with spaces, and has
a hostile environment. That environment holds Qt scaling, font, style and theme variables, a
platform plugin that does not exist, a ``TINYH5_APP_DIR`` that must stay untouched, the test
quit hooks and the test session's child hook. The contract's checks: the same four file names
each time, each 1280 × 800 and at most 300 KB, none blank, and the dark shots darker on average
than the light ones. "The same" means names, sizes and themes, so the committed shots are
compared on those three as well.

This file decodes every PNG itself (Qt reads the file; the statistics are NumPy, not the
script's). It also checks what the shots claim to show where pixels can tell: the image shot's
Viridis colour bar and the plot shot's painted curve. The two runs must agree pixel for pixel
apart from the random link-folder names and the live status values, which shows that the
caller's Qt variables never reach the shots (a shot that disagrees is reported with where its
pixels differ and both runs' layout signatures, the script's "<shot> layout:" lines, and each
run's differing area is attached to the JUnit report as a small PNG). Neither run may change the
committed shots or the fixtures, leave a link folder or a process behind, or write into the given
``TINYH5_APP_DIR``.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import struct
import subprocess
import sys
import time
import uuid
import zlib
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PySide6.QtCore import QBuffer, QIODevice
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication

from tests.conftest import CHILD_HOOK_ENV, REEXEC_GUARD_ENV, FixtureStore
from tests.timing import limit

pytestmark = pytest.mark.slow

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "make_screenshots.py"
COMMITTED_DIR = REPO / "docs" / "screenshots"

#: Contract 2.6 and section 9 (W3-A): the four shots and their themes (a literal here, not the
#: script's own table).
THEMES: dict[str, str] = {
    "browse-light": "light",
    "plot-dark": "dark",
    "image-light": "light",
    "search-dark": "dark",
}
FILE_NAMES = sorted(f"{name}.png" for name in THEMES)
SIZE = (1280, 800)
MAX_BYTES = 300_000
#: Contract 8.1: not blank when at least 5 % of the sampled pixels differ from the background.
BLANK_MIN_SHARE = 0.05
SAMPLE_STEP = 8
#: The ci fixtures the four shots open (contract section 9, W3-A).
NEEDED_FIXTURES = {
    "zoo": "zoo.h5",
    "big_table": "big_table.h5",
    "huge_sparse": "huge_sparse.h5",
    "wide_group": "wide_group.h5",
}
#: Contract 8.7: one shot takes at most 60 s locally (180 s in CI); a run makes four.
SHOT_LIMIT_MS = limit(60_000, 180_000)
RUN_TIMEOUT_S = 4 * 180 + 120
#: The chunks a committed-quality PNG may hold: no text, time, Exif or colour-profile chunk.
ALLOWED_CHUNKS = {"IHDR", "PLTE", "pHYs", "IDAT", "IEND"}
#: The script fixes 72 dpi (2835 dots per metre) in every PNG.
DOTS_PER_METRE = 2835
#: A dark theme's shot stays below this mean brightness and a light one above the other (the
#: committed shots measure 32-34 and 228-243).
DARK_MAX_LUMA = 96.0
LIGHT_MIN_LUMA = 160.0
#: Each shot's mean brightness stays this close to the committed shot's ("the same" themes).
LUMA_TOLERANCE = 10.0
#: The two runs agree on this share of pixels within 8 per channel (the link folders' random
#: names and the live status-bar values are the only intended differences).
RUN_AGREEMENT_MIN = 0.97
AGREEMENT_CHANNEL_ERROR = 8
#: A disagreement is reported by cells of this many pixels a side (the largest few), and each
#: run's differing area is attached as a PNG of at most this many base64 characters (halved
#: until it fits).
DIFF_CELL = 160
DIFF_CELLS_SHOWN = 12
CROP_MAX_CHARS = 64 * 1024
#: Qt's image format name: PySide6's stub says bytes, but the binding accepts only a str.
PNG_FORMAT: Any = "PNG"
#: Viridis' ends (matplotlib's ``viridis``: index 0 and 255).
VIRIDIS_LOW = (68, 1, 84)
VIRIDIS_HIGH = (253, 231, 37)
VIRIDIS_TOLERANCE = 24
#: The colour bar is taller than the 512 × 512 image beside it can ever be drawn (the plot
#: area's width bounds the image's height).
COLOURBAR_MIN_RUN = 400
#: A plotted series is a vertical blue run at least this long (the curve of /series_1e9).
CURVE_MIN_RUN = 200
#: Processes started by a run may need this long to finish after the run returned.
LEFTOVER_GRACE_S = 15.0
LINK_PREFIX = "tinyh5-screenshots-"
POSIX_TMP = Path("/tmp")  # only listed, never written

WROTE_RE = re.compile(
    r"^wrote .*?[\\/](?P<name>[\w-]+)\.png: (?P<width>\d+) × (?P<height>\d+) px "
    r"\(device pixel ratio (?P<dpr>[\d.]+)\), (?P<bytes>[\d,]+) B, (?P<encoding>.+?), "
    r"(?P<theme>light|dark), mean brightness (?P<luma>[\d.]+), (?P<seconds>[\d.]+) s$",
    re.M,
)
#: The script's "<shot> layout: <JSON>" line after each "wrote" line (its layout signature).
LAYOUT_RE = re.compile(r"^(?P<name>[\w-]+) layout: (?P<json>.*)$", re.M)


# =============================================================================================
# helpers
# =============================================================================================
def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tree(folder: Path) -> dict[str, str]:
    """Every file below ``folder`` and its SHA-256 (``{}`` for a missing folder)."""
    if not folder.is_dir():
        return {}
    return {
        p.relative_to(folder).as_posix(): _sha256(p)
        for p in sorted(folder.rglob("*"))
        if p.is_file()
    }


def _link_folders(folder: Path) -> set[str]:
    try:
        return {p.name for p in folder.iterdir() if p.name.startswith(LINK_PREFIX)}
    except OSError:
        return set()


def _fixture_state(root: Path, names: list[str]) -> dict[str, tuple[int, int]]:
    """Size and modification time of the manifest and of every file the needed fixtures made."""
    manifest = json.loads((root / "manifest.json").read_text("utf-8"))
    files = {"manifest.json"}
    for name in names:
        files.update(str(f) for f in manifest["fixtures"][name]["files"])
    state: dict[str, tuple[int, int]] = {}
    for name in sorted(files):
        info = (root / name).stat()
        state[name] = (info.st_size, info.st_mtime_ns)
    return state


def _processes_with(marker: str) -> list[str]:
    """Processes whose environment holds ``marker`` (darwin: ``ps -E``; linux: ``/proc``).
    Windows cannot list another process's environment without extra tools: ``[]``."""
    system: str = sys.platform  # a plain str: every branch is checked on every OS
    if system == "darwin":
        listing = subprocess.run(
            ["ps", "-E", "-ww", "-ax", "-o", "pid=,command="],
            capture_output=True,
            text=True,
            errors="replace",
            check=False,
            timeout=60,
        ).stdout
        return [line.strip()[:200] for line in listing.splitlines() if marker in line]
    if system.startswith("linux"):
        found: list[str] = []
        for entry in Path("/proc").iterdir():
            if not entry.name.isdigit():
                continue
            try:
                environ = (entry / "environ").read_bytes()
            except OSError:
                continue
            if marker.encode() in environ:
                found.append(entry.name)
        return found
    return []


def png_chunks(data: bytes) -> list[tuple[str, bytes]]:
    """The chunks of a PNG file, each CRC checked."""
    assert data[:8] == b"\x89PNG\r\n\x1a\n", "not a PNG file"
    chunks: list[tuple[str, bytes]] = []
    at = 8
    while at < len(data):
        (length,) = struct.unpack(">I", data[at : at + 4])
        kind = data[at + 4 : at + 8]
        body = data[at + 8 : at + 8 + length]
        (crc,) = struct.unpack(">I", data[at + 8 + length : at + 12 + length])
        assert zlib.crc32(kind + body) == crc, f"bad CRC in chunk {kind!r}"
        chunks.append((kind.decode("ascii"), body))
        at += 12 + length
    return chunks


def png_problems(name: str, data: bytes) -> list[str]:
    """What is wrong with a shot's PNG structure (contract 2.6 and the script's encoder)."""
    problems: list[str] = []
    chunks = png_chunks(data)
    kinds = [kind for kind, _body in chunks]
    if kinds[0] != "IHDR" or kinds[-1] != "IEND":
        problems.append(f"{name}: chunk order {kinds}")
    extra = sorted(set(kinds) - ALLOWED_CHUNKS)
    if extra:
        problems.append(f"{name}: unexpected chunks {extra} (text, time or profile data)")
    width, height, depth, colour, compression, filtering, interlace = struct.unpack(
        ">IIBBBBB", chunks[0][1]
    )
    if (width, height) != SIZE:
        problems.append(f"{name}: IHDR says {width} × {height}")
    if depth != 8 or colour not in (2, 3) or (compression, filtering, interlace) != (0, 0, 0):
        problems.append(f"{name}: IHDR depth {depth}, colour type {colour}, interlace {interlace}")
    palettes = [body for kind, body in chunks if kind == "PLTE"]
    if colour == 3 and (len(palettes) != 1 or len(palettes[0]) % 3 or len(palettes[0]) > 768):
        problems.append(f"{name}: a palette image needs one PLTE of at most 256 entries")
    phys = [body for kind, body in chunks if kind == "pHYs"]
    if phys and struct.unpack(">IIB", phys[0]) != (DOTS_PER_METRE, DOTS_PER_METRE, 1):
        problems.append(f"{name}: pHYs {struct.unpack('>IIB', phys[0])}, not 72 dpi")
    return problems


def decode_rgb(path: Path) -> np.ndarray:
    """The PNG's pixels as an ``(height, width, 3)`` int array of R, G, B (Qt decodes)."""
    image = QImage(str(path))
    assert not image.isNull(), f"Qt cannot read {path}"
    image = image.convertToFormat(QImage.Format.Format_RGB32)
    width, height, line = image.width(), image.height(), image.bytesPerLine()
    raw = np.frombuffer(bytes(image.constBits()), dtype=np.uint8).reshape(height, line)
    pixels = raw[:, : width * 4].reshape(height, width, 4)
    if sys.byteorder == "little":  # 0xffRRGGBB stored as B, G, R, A
        return pixels[..., [2, 1, 0]].astype(np.int32)
    return pixels[..., [1, 2, 3]].astype(np.int32)


def luma(rgb: np.ndarray) -> np.ndarray:
    """Rec. 601 brightness of every pixel."""
    weighted: np.ndarray = rgb @ np.array([0.299, 0.587, 0.114])
    return weighted


def distinct_share(rgb: np.ndarray) -> float:
    """This test's blank check: the share of every 8th pixel of every 8th row that differs
    from the most common of them."""
    samples = rgb[SAMPLE_STEP // 2 :: SAMPLE_STEP, SAMPLE_STEP // 2 :: SAMPLE_STEP].reshape(-1, 3)
    packed = (samples[:, 0] << 16) | (samples[:, 1] << 8) | samples[:, 2]
    _values, counts = np.unique(packed, return_counts=True)
    return float(1.0 - counts.max() / packed.size)


def longest_vertical_run(mask: np.ndarray) -> tuple[int, int, int, int]:
    """``(length, column, first row, last row)`` of the longest vertical run of True."""
    best = (0, -1, -1, -1)
    padded = np.vstack(
        [np.zeros((1, mask.shape[1]), bool), mask, np.zeros((1, mask.shape[1]), bool)]
    )
    edges = np.diff(padded.astype(np.int8), axis=0)
    for column in range(mask.shape[1]):
        starts = np.flatnonzero(edges[:, column] == 1)
        ends = np.flatnonzero(edges[:, column] == -1)
        if starts.size == 0:
            continue
        lengths = ends - starts
        i = int(lengths.argmax())
        if lengths[i] > best[0]:
            best = (int(lengths[i]), column, int(starts[i]), int(ends[i]) - 1)
    return best


def near(colour: np.ndarray, target: tuple[int, int, int], tolerance: int) -> bool:
    return bool(np.abs(colour - np.array(target)).max() <= tolerance)


def differing(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Where two shots disagree: a pixel differs by more than ``AGREEMENT_CHANNEL_ERROR`` in a
    channel."""
    mask: np.ndarray = np.abs(a - b).max(axis=2) > AGREEMENT_CHANNEL_ERROR
    return mask


def where_they_differ(mask: np.ndarray) -> tuple[str, tuple[int, int, int, int] | None]:
    """The differing pixels described (how many, their bounding box ``x0, y0, x1, y1`` with
    the ends excluded, and the ``DIFF_CELL``-pixel cells holding most of them), and that box."""
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return "no pixel differs", None
    box = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
    height, width = mask.shape
    cells = sorted(
        (
            (int(mask[y : y + DIFF_CELL, x : x + DIFF_CELL].sum()), x, y)
            for y in range(0, height, DIFF_CELL)
            for x in range(0, width, DIFF_CELL)
        ),
        reverse=True,
    )
    shown = ", ".join(f"x {x}, y {y}: {n:,}" for n, x, y in cells[:DIFF_CELLS_SHOWN] if n)
    text = (
        f"{int(xs.size):,} pixels differ within x {box[0]}-{box[2]}, y {box[1]}-{box[3]}; "
        f"by {DIFF_CELL}-pixel cell: {shown}"
    )
    return text, box


def png_base64(rgb: np.ndarray, max_chars: int = CROP_MAX_CHARS) -> str:
    """``rgb`` (an ``(height, width, 3)`` array) as a base64 PNG of at most ``max_chars``
    characters, halved in size until it fits (a crop for a JUnit property)."""
    pixels = np.ascontiguousarray(np.clip(rgb, 0, 255).astype(np.uint8))
    while True:
        height, width = pixels.shape[:2]
        image = QImage(pixels.data, width, height, width * 3, QImage.Format.Format_RGB888)
        buffer = QBuffer()
        buffer.open(QIODevice.OpenModeFlag.WriteOnly)
        assert image.save(buffer, PNG_FORMAT), "Qt could not encode the crop"
        text = base64.b64encode(bytes(buffer.data().data())).decode("ascii")
        buffer.close()
        if len(text) <= max_chars or min(height, width) <= 16:
            return text
        pixels = np.ascontiguousarray(pixels[::2, ::2])


# =============================================================================================
# the two runs (once for the module)
# =============================================================================================
@dataclass
class Run:
    label: str
    out: Path
    temp: Path
    returncode: int
    stdout: str
    stderr: str
    wall_ms: float
    leftovers: list[str]
    wrote: dict[str, dict[str, str]] = field(default_factory=dict)
    layouts: dict[str, str] = field(default_factory=dict)

    def text(self) -> str:
        return f"[{self.label}] exit {self.returncode}\n{self.stdout}\n{self.stderr}"


@dataclass
class Runs:
    plain: Run
    hostile: Run
    committed_before: dict[str, str]
    committed_after: dict[str, str]
    fixtures_before: dict[str, tuple[int, int]]
    fixtures_after: dict[str, tuple[int, int]]
    tmp_before: set[str]
    tmp_after: set[str]
    app_dir: Path
    app_dir_before: dict[str, str]
    app_dir_after: dict[str, str]
    junk: bytes

    def both(self) -> tuple[Run, Run]:
        return self.plain, self.hostile


def _user_environ(temp: Path, marker: str) -> dict[str, str]:
    """A user's environment: no app folder or test hooks, the temporary folder in ``temp``."""
    env = dict(os.environ)
    for name in (
        "TINYH5_APP_DIR",
        CHILD_HOOK_ENV,
        REEXEC_GUARD_ENV,
        "TINYH5_TEST_QUIT_AFTER_MS",
        "TINYH5_TEST_EXPECT_FILES",
        "TINYH5_SELFTEST_TMP",
        "TINYH5_FIXTURES",
    ):
        env.pop(name, None)
    for name in ("TMPDIR", "TEMP", "TMP"):
        env[name] = str(temp)
    env["PYTHONUTF8"] = "1"  # the "1280 × 800" lines are read back as UTF-8
    env["TINYH5_G3A_MARK"] = marker  # finds every process a run started (leftover check)
    return env


def _run(
    label: str, argv: list[str], *, env: dict[str, str], cwd: Path, out: Path, marker: str
) -> Run:
    started = time.perf_counter()
    done = subprocess.run(
        [sys.executable, str(SCRIPT), *argv],
        env=env,
        cwd=cwd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=RUN_TIMEOUT_S,
        check=False,
    )
    wall_ms = (time.perf_counter() - started) * 1000.0
    deadline = time.monotonic() + LEFTOVER_GRACE_S
    leftovers = _processes_with(marker)
    while leftovers and time.monotonic() < deadline:
        time.sleep(0.5)
        leftovers = _processes_with(marker)
    run = Run(
        label,
        out,
        Path(env["TMPDIR"]),
        done.returncode,
        done.stdout,
        done.stderr,
        wall_ms,
        leftovers,
    )
    run.wrote = {m["name"]: m.groupdict() for m in WROTE_RE.finditer(done.stdout)}
    run.layouts = {m["name"]: m["json"] for m in LAYOUT_RE.finditer(done.stdout)}
    return run


@pytest.fixture(scope="module")
def runs(tmp_path_factory: pytest.TempPathFactory, fixtures: FixtureStore) -> Runs:
    for name, file in NEEDED_FIXTURES.items():
        fixtures.path(name, file)
        if fixtures.entry(name).get("profile", "ci") != "ci":
            pytest.skip(f"the screenshots show the ci fixtures; {name} is at another profile")
    names = sorted(NEEDED_FIXTURES)
    committed_before = _tree(COMMITTED_DIR)
    fixtures_before = _fixture_state(fixtures.root, names)
    tmp_before = _link_folders(POSIX_TMP) if os.name == "posix" else set()

    # run 1: a user's plain environment, every shot, --fixtures given
    marker_a = uuid.uuid4().hex
    temp_a = tmp_path_factory.mktemp("g3a_ta")
    out_a = tmp_path_factory.mktemp("g3a_outa") / "shots"
    plain = _run(
        "plain",
        ["--fixtures", str(fixtures.root), "--out", str(out_a)],
        env=_user_environ(temp_a, marker_a),
        cwd=REPO,
        out=out_a,
        marker=marker_a,
    )

    # run 2: hostile, from another folder, relative --out over junk, fixtures from the variable
    marker_b = uuid.uuid4().hex
    temp_b = tmp_path_factory.mktemp("g3a_tb")  # as long as run 1's: same text layout
    cwd_b = tmp_path_factory.mktemp("g3a_cwdb")
    out_b = cwd_b / "shots"
    out_b.mkdir()
    junk = b"junk from an earlier run\n"
    for file_name in FILE_NAMES:
        (out_b / file_name).write_bytes(junk)
    app_dir = tmp_path_factory.mktemp("g3a_appdir")
    (app_dir / "settings.json").write_text('{"theme": "dark", "font_size": 40}\n', "utf-8")
    app_dir_before = _tree(app_dir)
    env_b = _user_environ(temp_b, marker_b)
    env_b.update(
        {
            CHILD_HOOK_ENV: os.environ.get(CHILD_HOOK_ENV, "tests.guard:install"),
            REEXEC_GUARD_ENV: "1",
            "TINYH5_FIXTURES": str(fixtures.root),
            "TINYH5_APP_DIR": str(app_dir),
            "TINYH5_TEST_QUIT_AFTER_MS": "0",
            "TINYH5_TEST_EXPECT_FILES": "1",
            "TINYH5_SELFTEST_TMP": str(app_dir),
            "QT_QPA_PLATFORM": "tinyh5-no-such-platform-plugin",
            "QT_SCALE_FACTOR": "2",
            "QT_SCREEN_SCALE_FACTORS": "2",
            "QT_DEVICE_PIXEL_RATIO": "2",
            "QT_ENABLE_HIGHDPI_SCALING": "1",
            "QT_FONT_DPI": "192",
            "QT_STYLE_OVERRIDE": "windows",
            "QT_QPA_PLATFORMTHEME": "gtk3",
        }
    )
    hostile = _run(
        "hostile",
        ["--only", " search-dark, image-light,plot-dark ,browse-light", "--out", "shots"],
        env=env_b,
        cwd=cwd_b,
        out=out_b,
        marker=marker_b,
    )
    return Runs(
        plain=plain,
        hostile=hostile,
        committed_before=committed_before,
        committed_after=_tree(COMMITTED_DIR),
        fixtures_before=fixtures_before,
        fixtures_after=_fixture_state(fixtures.root, names),
        tmp_before=tmp_before,
        tmp_after=_link_folders(POSIX_TMP) if os.name == "posix" else set(),
        app_dir=app_dir,
        app_dir_before=app_dir_before,
        app_dir_after=_tree(app_dir),
        junk=junk,
    )


# =============================================================================================
# the contract's checks
# =============================================================================================
def test_both_runs_succeed_and_write_exactly_the_four_files(
    runs: Runs, record_property: Callable[[str, object], None]
) -> None:
    for run in runs.both():
        record_property(f"g3a_{run.label}_wall_ms", round(run.wall_ms, 1))
        assert run.returncode == 0, run.text()
        assert sorted(p.name for p in run.out.iterdir()) == FILE_NAMES, run.text()
        assert sorted(run.wrote) == sorted(THEMES), run.text()
        assert "4 screenshots in " in run.stdout, run.text()
    # the hostile run replaced every stale file (atomically: no temporary file is left)
    for file_name in FILE_NAMES:
        assert (runs.hostile.out / file_name).read_bytes() != runs.junk


def test_each_shot_is_1280_by_800_within_300_kb_and_a_clean_png(
    runs: Runs, qapp: QApplication, record_property: Callable[[str, object], None]
) -> None:
    problems: list[str] = []
    for run in runs.both():
        for name in THEMES:
            path = run.out / f"{name}.png"
            data = path.read_bytes()
            record_property(f"g3a_{run.label}_{name}_bytes", len(data))
            if len(data) > MAX_BYTES:
                problems.append(f"{run.label} {name}: {len(data):,} B, over {MAX_BYTES:,} B")
            problems += [f"{run.label} {p}" for p in png_problems(name, data)]
            rgb = decode_rgb(path)
            if rgb.shape[:2] != (SIZE[1], SIZE[0]):
                problems.append(f"{run.label} {name}: decodes to {rgb.shape[1]} × {rgb.shape[0]}")
            line = run.wrote[name]
            if (int(line["width"]), int(line["height"])) != SIZE or float(line["dpr"]) != 1.0:
                problems.append(f"{run.label} {name}: reported {line}")
            if int(line["bytes"].replace(",", "")) != len(data):
                problems.append(f"{run.label} {name}: reported {line['bytes']} B, file {len(data)}")
    assert problems == []


def test_no_shot_is_blank(
    runs: Runs, qapp: QApplication, record_property: Callable[[str, object], None]
) -> None:
    for run in runs.both():
        for name in THEMES:
            share = distinct_share(decode_rgb(run.out / f"{name}.png"))
            record_property(f"g3a_{run.label}_{name}_distinct", round(share, 4))
            assert share >= BLANK_MIN_SHARE, f"{run.label} {name}: {share:.2%} differ"


def test_dark_shots_are_darker_than_light_ones_in_both_runs_and_the_committed(
    runs: Runs, qapp: QApplication, record_property: Callable[[str, object], None]
) -> None:
    means: dict[tuple[str, str], float] = {}
    folders = {"plain": runs.plain.out, "hostile": runs.hostile.out, "committed": COMMITTED_DIR}
    for label, folder in folders.items():
        for name in THEMES:
            means[label, name] = float(luma(decode_rgb(folder / f"{name}.png")).mean())
            record_property(f"g3a_{label}_{name}_luma", round(means[label, name], 1))
    darks = {k: v for k, v in means.items() if THEMES[k[1]] == "dark"}
    lights = {k: v for k, v in means.items() if THEMES[k[1]] == "light"}
    assert max(darks.values()) < min(lights.values()), means
    for (label, name), value in means.items():
        if THEMES[name] == "dark":
            assert value < DARK_MAX_LUMA, (label, name, value)
        else:
            assert value > LIGHT_MIN_LUMA, (label, name, value)
    # the script's own report names each shot's theme as the contract does
    for run in runs.both():
        assert {n: run.wrote[n]["theme"] for n in THEMES} == THEMES


def test_the_same_names_sizes_and_themes_as_the_committed_shots(
    runs: Runs, qapp: QApplication
) -> None:
    assert sorted(runs.committed_before) == FILE_NAMES
    for name in THEMES:
        committed = decode_rgb(COMMITTED_DIR / f"{name}.png")
        committed_luma = float(luma(committed).mean())
        for run in runs.both():
            fresh = decode_rgb(run.out / f"{name}.png")
            assert fresh.shape == committed.shape, (run.label, name)
            fresh_luma = float(luma(fresh).mean())
            assert abs(fresh_luma - committed_luma) <= LUMA_TOLERANCE, (
                f"{run.label} {name}: mean brightness {fresh_luma:.1f}, committed "
                f"{committed_luma:.1f}"
            )


# =============================================================================================
# adversarial: what the shots show, the hostile environment, side effects
# =============================================================================================
def test_the_image_shot_shows_the_viridis_colour_bar(runs: Runs, qapp: QApplication) -> None:
    for label, folder in (
        ("plain", runs.plain.out),
        ("hostile", runs.hostile.out),
        ("committed", COMMITTED_DIR),
    ):
        rgb = decode_rgb(folder / "image-light.png")
        saturated = (rgb.max(axis=2) - rgb.min(axis=2)) >= 40
        length, column, first, last = longest_vertical_run(saturated)
        assert length >= COLOURBAR_MIN_RUN, f"{label}: no colour bar (longest run {length} px)"
        top = rgb[first : first + 10, column].mean(axis=0)
        bottom = rgb[last - 9 : last + 1, column].mean(axis=0)
        assert near(top, VIRIDIS_HIGH, VIRIDIS_TOLERANCE), f"{label}: top {top}"
        assert near(bottom, VIRIDIS_LOW, VIRIDIS_TOLERANCE), f"{label}: bottom {bottom}"


def test_the_plot_shot_shows_a_painted_curve(runs: Runs, qapp: QApplication) -> None:
    for label, folder in (
        ("plain", runs.plain.out),
        ("hostile", runs.hostile.out),
        ("committed", COMMITTED_DIR),
    ):
        rgb = decode_rgb(folder / "plot-dark.png")
        red, green, blue = rgb[..., 0], rgb[..., 1], rgb[..., 2]
        series = (blue >= 150) & (blue - red >= 60) & (blue - green >= 20)
        length, _column, _first, _last = longest_vertical_run(series)
        assert length >= CURVE_MIN_RUN, f"{label}: no painted curve (longest {length} px)"


def test_the_callers_qt_variables_never_reach_the_shots(
    runs: Runs, qapp: QApplication, record_property: Callable[[str, object], None]
) -> None:
    """The hostile run (scale 2, font dpi 192, the windows style, a missing platform plugin)
    gives the plain run's pixels: only the random link-folder names and live values differ.
    A shot that disagrees is reported with where its pixels differ, both runs' brightness and
    layout signatures, and (JUnit properties) each run's differing area as a small PNG."""
    problems: list[str] = []
    for name in THEMES:
        a = decode_rgb(runs.plain.out / f"{name}.png")
        b = decode_rgb(runs.hostile.out / f"{name}.png")
        mask = differing(a, b)
        agree = float(1.0 - mask.mean())
        if agree >= RUN_AGREEMENT_MIN:
            continue
        where, box = where_they_differ(mask)
        problems.append(
            f"{name}: only {agree:.2%} of the pixels agree; {where}; mean brightness plain "
            f"{float(luma(a).mean()):.1f}, hostile {float(luma(b).mean()):.1f}; layout plain "
            f"{runs.plain.layouts.get(name)}, hostile {runs.hostile.layouts.get(name)}"
        )
        if box is not None:
            x0, y0, x1, y1 = box
            record_property(f"g3a_disagree_{name}_box", f"{x0},{y0},{x1},{y1}")
            for run, rgb in ((runs.plain, a), (runs.hostile, b)):
                crop = png_base64(rgb[y0:y1, x0:x1])
                record_property(f"g3a_disagree_{name}_{run.label}_png_base64", crop)
    assert problems == []
    assert all(run.wrote[n]["dpr"] in ("1", "1.0") for run in runs.both() for n in THEMES)


def test_the_given_app_folder_is_never_used(runs: Runs) -> None:
    assert runs.app_dir_after == runs.app_dir_before, sorted(runs.app_dir_after)


def test_committed_shots_and_fixtures_are_untouched(runs: Runs) -> None:
    assert runs.committed_after == runs.committed_before
    assert runs.fixtures_after == runs.fixtures_before


def test_no_link_folder_or_process_is_left(runs: Runs) -> None:
    for run in runs.both():
        assert _link_folders(run.temp) == set(), run.label
        assert run.leftovers == [], f"{run.label}: processes left running: {run.leftovers}"
    assert runs.tmp_after - runs.tmp_before == set()


def test_each_run_and_each_shot_stays_within_the_time_budget(
    runs: Runs, record_property: Callable[[str, object], None]
) -> None:
    for run in runs.both():
        for name in THEMES:
            seconds = float(run.wrote[name]["seconds"])
            record_property(f"g3a_{run.label}_{name}_s", seconds)
            assert seconds * 1000.0 <= SHOT_LIMIT_MS, (run.label, name, seconds)
        assert run.wall_ms <= 4 * SHOT_LIMIT_MS + 60_000, (run.label, run.wall_ms)
