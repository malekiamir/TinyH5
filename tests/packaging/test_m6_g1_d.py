"""Gate 1 (d) of the Milestone 6 contract (section 9): the committed app icons.

* ``scripts/make_app_icon.py --check`` passes as a real subprocess started from a folder outside
  the repository, without ``QT_QPA_PLATFORM`` in its environment, and changes nothing: no
  committed file's bytes or modification time, no stray temporary file. It is not vacuous: a
  different artwork (the SVG with another tile colour, in a folder with a space and a
  non-ASCII letter) fails it for every one of the ten files, and damaged committed files
  (entries swapped, a truncated container, a wrong size, garbage, a stale extra PNG) are each
  reported as a problem, never as a crash.
* ``iconutil`` (macOS; it decodes through IconServices, as Finder and the Dock do) reads
  ``TinyH5.icns`` into the ten standard iconset images, each the same picture as iconutil's
  decoding of the ICNS it builds itself from the same window PNGs, and builds an ``.icns``
  again from them.
* Qt reads both containers (``QImageReader``): every PNG entry of the ICNS and the eight ICO
  images, at the contract's sizes, each the same pixels as the window PNG of its size (within
  the ``--check`` tolerance: at least 99.9 % of the pixels, premultiplied, within 2 in every
  channel); the ICO directory describes its payloads exactly.
* ``app_icon()`` has exactly the eight sizes, each pixmap the committed PNG; the eight sizes
  agree across ``app_icon``, ``make_app_icon`` and ``ship.rules`` (W1-B and W1-C), and the
  bundle rules keep every PNG and require each one.

The comparison helpers are written here, not taken from the script under test.
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from PySide6.QtCore import QSize
from PySide6.QtGui import QImage, QImageReader
from PySide6.QtWidgets import QApplication
from ship import meta, rules

from tinyh5.ui.theme import app_icon as app_icon_module
from tinyh5.ui.theme.app_icon import APP_ICON_SIZES, app_icon

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "make_app_icon.py"
SVG = REPO / "packaging" / "icons" / "tinyh5.svg"
ICNS = REPO / "packaging" / "icons" / "TinyH5.icns"
ICO = REPO / "packaging" / "icons" / "TinyH5.ico"
PNG_DIR = REPO / "tinyh5" / "resources" / "app"
SIZES = (16, 24, 32, 48, 64, 128, 256, 512)
OUTPUTS = (
    *(f"tinyh5/resources/app/tinyh5-{n}.png" for n in SIZES),
    "packaging/icons/TinyH5.icns",
    "packaging/icons/TinyH5.ico",
)
ICNS_SIZES = [16, 32, 32, 64, 128, 256, 256, 512, 512, 1024]
ICO_SIZES = [16, 20, 24, 32, 40, 48, 64, 256]
TOLERANCE = 2
EQUAL_MIN = 0.999
RUN_TIMEOUT_S = 120


def _script_env() -> dict[str, str]:
    env = dict(os.environ)
    env.pop("QT_QPA_PLATFORM", None)  # the script must choose offscreen itself
    env["MallocLargeCache"] = "0"
    return env


def _run_script(*args: str, cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        cwd=cwd,
        env=_script_env(),
        capture_output=True,
        text=True,
        timeout=RUN_TIMEOUT_S,
        check=False,
    )


def _snapshot() -> dict[str, tuple[str, int]]:
    """sha256 and mtime of the SVG, every generated file and everything beside them."""
    out: dict[str, tuple[str, int]] = {}
    for folder in (PNG_DIR, SVG.parent):
        for path in sorted(folder.iterdir()):
            if path.is_file():
                data = path.read_bytes()
                out[str(path.relative_to(REPO))] = (
                    hashlib.sha256(data).hexdigest(),
                    path.stat().st_mtime_ns,
                )
    return out


def _premultiplied(image: QImage) -> bytes:
    converted = image.convertToFormat(QImage.Format.Format_RGBA8888_Premultiplied)
    width, height, stride = converted.width(), converted.height(), converted.bytesPerLine()
    bits = bytes(converted.constBits())
    return b"".join(bits[y * stride : y * stride + 4 * width] for y in range(height))


def _same_pixels(want: QImage, got: QImage) -> str | None:
    """Why ``got`` is not ``want`` within the contract's tolerance (4.7), or None."""
    if want.size() != got.size():
        return f"{got.width()}x{got.height()} instead of {want.width()}x{want.height()}"
    a, b = _premultiplied(want), _premultiplied(got)
    off = 0
    for i in range(0, len(a), 4):
        if (
            a[i : i + 4] != b[i : i + 4]
            and max(abs(x - y) for x, y in zip(a[i : i + 4], b[i : i + 4], strict=True)) > TOLERANCE
        ):
            off += 1
    total = len(a) // 4
    if (total - off) / total >= EQUAL_MIN:
        return None
    return f"{off} of {total} pixels differ by more than {TOLERANCE}"


def _window_png(size: int) -> QImage:
    image = QImage(str(PNG_DIR / f"tinyh5-{size}.png"))
    assert not image.isNull(), size
    return image


def _not_blank(image: QImage) -> None:
    """A transparent corner (the tile is inset) and an opaque centre."""
    assert image.pixelColor(0, 0).alpha() == 0
    centre = image.pixelColor(image.width() // 2, image.height() // 2)
    assert centre.alpha() == 255


def _read_all(path: Path, fmt: str) -> list[QImage]:
    reader = QImageReader(str(path))
    assert reader.canRead(), f"Qt cannot read {path.name}: {reader.errorString()}"
    assert bytes(reader.format().data()).decode() == fmt
    images: list[QImage] = []
    for index in range(reader.imageCount()):
        assert reader.jumpToImage(index), index
        image = reader.read()
        assert not image.isNull(), f"{path.name} image {index}: {reader.errorString()}"
        images.append(image)
    return images


def _load_script() -> ModuleType:
    name = "_m6_g1_d_make_app_icon"
    loaded = sys.modules.get(name)
    if loaded is not None:
        return loaded
    spec = importlib.util.spec_from_file_location(name, SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # its slotted dataclass looks the module up while being built
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def mai() -> ModuleType:
    return _load_script()


# ---------------------------------------------------------------------------------------------
# make_app_icon.py --check
# ---------------------------------------------------------------------------------------------
def test_check_passes_from_another_folder_and_writes_nothing(tmp_path: Path) -> None:
    before = _snapshot()
    result = _run_script("--check", cwd=tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "10 icon files match the render (pixels)" in result.stdout
    assert result.stderr.strip() == "" or "make_app_icon:" not in result.stderr
    assert _snapshot() == before  # same files, bytes and modification times
    assert list(tmp_path.iterdir()) == []  # nothing written into the working folder


def test_check_fails_for_a_different_artwork(tmp_path: Path) -> None:
    source = SVG.read_text(encoding="utf-8")
    assert "#3A88DD" in source
    folder = tmp_path / "Icons Ü"
    folder.mkdir()
    changed = folder / "tinyh5.svg"
    changed.write_text(source.replace("#3A88DD", "#D0402B"), encoding="utf-8")
    before = _snapshot()
    result = _run_script("--check", "--svg", str(changed), cwd=tmp_path)
    assert result.returncode == 1, result.stdout + result.stderr
    for relpath in OUTPUTS:
        assert f"make_app_icon: {relpath}:" in result.stderr, relpath
    assert _snapshot() == before


def test_check_reports_damaged_files_without_crashing(
    qapp: QApplication, mai: ModuleType, tmp_path: Path
) -> None:
    rendered: dict[str, bytes] = mai.render_all(SVG)
    assert sorted(rendered) == sorted(OUTPUTS)
    root = tmp_path / "repo"
    for relpath in OUTPUTS:
        (root / relpath).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO / relpath, root / relpath)
    assert mai.check(rendered, root, exact=False) == []

    # ICNS: two entries swapped
    entries = mai.parse_icns((root / OUTPUTS[8]).read_bytes())
    entries[4], entries[5] = entries[5], entries[4]
    (root / OUTPUTS[8]).write_bytes(mai.icns_bytes(entries))
    # ICO: cut in half (the directory points past the end)
    ico = (root / OUTPUTS[9]).read_bytes()
    (root / OUTPUTS[9]).write_bytes(ico[: len(ico) // 2])
    # 16 px PNG replaced by the 24 px one; 512 px PNG replaced by garbage
    shutil.copyfile(REPO / OUTPUTS[1], root / OUTPUTS[0])
    (root / OUTPUTS[7]).write_bytes(b"\x89PNG\r\n\x1a\n" + b"\0" * 64)
    # a stale extra size
    shutil.copyfile(REPO / OUTPUTS[2], root / "tinyh5/resources/app/tinyh5-20.png")

    problems: list[str] = mai.check(rendered, root, exact=False)
    by_file = {relpath: [p for p in problems if p.startswith(relpath + ":")] for relpath in OUTPUTS}
    for relpath in (OUTPUTS[0], OUTPUTS[7], OUTPUTS[8], OUTPUTS[9]):
        assert by_file[relpath], f"{relpath} damaged but not reported: {problems}"
    for relpath in (OUTPUTS[1], OUTPUTS[2], OUTPUTS[6]):
        assert by_file[relpath] == [], by_file[relpath]
    assert "tinyh5/resources/app/tinyh5-20.png: not written by this script" in problems

    # an ICNS cut inside an entry is a problem too, not an exception
    icns = (REPO / OUTPUTS[8]).read_bytes()
    (root / OUTPUTS[8]).write_bytes(icns[: len(icns) - 100])
    assert any(p.startswith(OUTPUTS[8] + ":") for p in mai.check(rendered, root, exact=False))


# ---------------------------------------------------------------------------------------------
# iconutil and Qt read the containers
# ---------------------------------------------------------------------------------------------
#: ``iconutil -c iconset`` file names -> pixel size (scale 1 and 2 of each point size).
ICONSET = {
    f"icon_{points}x{points}{suffix}.png": points * scale
    for points in (16, 32, 128, 256, 512)
    for scale, suffix in ((1, ""), (2, "@" + "2x"))
}


def _icns_entries(data: bytes) -> list[tuple[str, bytes]]:
    assert data[:4] == b"icns"
    assert struct.unpack(">I", data[4:8])[0] == len(data)
    entries: list[tuple[str, bytes]] = []
    offset = 8
    while offset < len(data):
        kind = data[offset : offset + 4].decode("latin-1")
        (length,) = struct.unpack(">I", data[offset + 4 : offset + 8])
        assert length >= 8, kind
        entries.append((kind, data[offset + 8 : offset + length]))
        offset += length
    assert offset == len(data)
    return entries


def _iconutil(*args: str) -> None:
    done = subprocess.run(
        ["iconutil", *args], capture_output=True, text=True, timeout=RUN_TIMEOUT_S, check=False
    )
    assert done.returncode == 0, f"iconutil {' '.join(args)}: {done.stdout}{done.stderr}"


@pytest.mark.skipif(sys.platform != "darwin", reason="iconutil exists only on macOS")
def test_iconutil_decodes_the_icns_like_apples_own_encoding(
    qapp: QApplication, tmp_path: Path
) -> None:
    """``iconutil`` (an IconServices client, as Finder and the Dock are) must decode every
    entry of ``TinyH5.icns`` to the same picture it decodes from the ICNS it builds itself
    from the same window PNGs (Apple's own encoding of those pixels). A mismatch means
    IconServices shows something else than the artwork at that size.

    Found by this gate on macOS 26.3: the PNG ``icp4`` (16 px) and ``icp5`` (32 px) entries
    the contract's 8.1 row asks for decode as noise in iconutil and in NSWorkspace's icon at
    16 and 32 px @1x, while NSImage and ImageIO decode them correctly; iconutil itself writes
    those two sizes as ``ic04``/``ic05`` ARGB entries."""
    committed = tmp_path / "Tiny H5 Ü.iconset"
    _iconutil("-c", "iconset", "-o", str(committed), str(ICNS))
    assert sorted(p.name for p in committed.iterdir()) == sorted(ICONSET)

    # Apple's encoding of the same pixels: an iconset of the window PNGs (and the ICNS's own
    # 1024 px PNG, which has no window PNG), built into an ICNS by iconutil, then decoded again
    ours = dict(_icns_entries(ICNS.read_bytes()))
    reference_set = tmp_path / "reference.iconset"
    reference_set.mkdir()
    for name, size in ICONSET.items():
        source = (PNG_DIR / f"tinyh5-{size}.png").read_bytes() if size in SIZES else ours["ic10"]
        (reference_set / name).write_bytes(source)
    reference_icns = tmp_path / "reference.icns"
    _iconutil("-c", "icns", "-o", str(reference_icns), str(reference_set))
    reference = tmp_path / "reference-decoded.iconset"
    _iconutil("-c", "iconset", "-o", str(reference), str(reference_icns))

    problems: list[str] = []
    for name, size in ICONSET.items():
        got, want = QImage(str(committed / name)), QImage(str(reference / name))
        assert not got.isNull(), name
        assert not want.isNull(), name
        assert (got.width(), got.height()) == (size, size), name
        problem = _same_pixels(want, got)
        if problem is not None:
            problems.append(f"{name}: {problem}")
    apple_kinds = [kind for kind, _ in _icns_entries(reference_icns.read_bytes())]
    our_kinds = [kind for kind, _ in _icns_entries(ICNS.read_bytes())]
    assert problems == [], (
        f"iconutil decodes TinyH5.icns differently from Apple's own encoding: {problems}; "
        f"TinyH5.icns entries {our_kinds}, iconutil writes {apple_kinds}"
    )

    rebuilt = tmp_path / "rebuilt.icns"
    _iconutil("-c", "icns", "-o", str(rebuilt), str(committed))
    assert rebuilt.read_bytes()[:4] == b"icns"


def test_qt_reads_the_icns(qapp: QApplication) -> None:
    """Qt's ``icns`` plugin returns every PNG entry, at its size, with the window PNG's
    pixels. (Qt decodes PNG and JPEG 2000 entries, not the ARGB run-length ``ic04``/``ic05``
    entries; the app never reads the ICNS through Qt, it uses the window PNGs.)"""
    formats = {bytes(f.data()).decode() for f in QImageReader.supportedImageFormats()}
    if "icns" not in formats:
        pytest.skip("this Qt build has no ICNS image plugin (macOS wheels ship qicns)")
    entries = _icns_entries(ICNS.read_bytes())
    png_sizes = []
    for _kind, payload in entries:
        if payload[:8] == b"\x89PNG\r\n\x1a\n":
            image = QImage.fromData(payload)
            png_sizes.append(image.width())
    assert len(entries) == len(ICNS_SIZES)
    images = _read_all(ICNS, "icns")
    assert png_sizes
    assert sorted(i.width() for i in images) == sorted(png_sizes)
    for image in images:
        assert image.width() == image.height()
        if image.width() in SIZES:
            problem = _same_pixels(_window_png(image.width()), image)
            assert problem is None, f"{image.width()} px: {problem}"
        else:
            _not_blank(image)


def test_qt_reads_the_ico(qapp: QApplication) -> None:
    images = _read_all(ICO, "ico")
    assert [(i.width(), i.height()) for i in images] == [(n, n) for n in ICO_SIZES]
    for image in images:
        _not_blank(image)
        if image.width() in SIZES:
            problem = _same_pixels(_window_png(image.width()), image)
            assert problem is None, f"{image.width()} px: {problem}"


def test_ico_directory_matches_its_payloads() -> None:
    """The ICO directory's sizes, bit counts, lengths and offsets describe its payloads
    exactly (Windows Explorer and Inno Setup read the directory, not the payloads)."""
    data = ICO.read_bytes()
    reserved, kind, count = struct.unpack_from("<HHH", data, 0)
    assert (reserved, kind, count) == (0, 1, len(ICO_SIZES))
    end = 6 + 16 * count
    for index, size in enumerate(ICO_SIZES):
        width, height, colours, zero, planes, bits, length, offset = struct.unpack_from(
            "<BBBBHHII", data, 6 + 16 * index
        )
        assert (width or 256, height or 256) == (size, size)
        assert (colours, zero, planes, bits) == (0, 0, 1, 32)
        assert offset == end, f"image {size} px at {offset}, expected {end}"
        payload = data[offset : offset + length]
        assert len(payload) == length
        if size == 256:
            assert payload[:8] == b"\x89PNG\r\n\x1a\n"
        else:
            header = struct.unpack_from("<IiiHH", payload, 0)
            assert header == (40, size, 2 * size, 1, 32)
            mask_stride = ((size + 31) // 32) * 4
            assert length == 40 + 4 * size * size + mask_stride * size
        end = offset + length
    assert end == len(data)


# ---------------------------------------------------------------------------------------------
# app_icon() and the sizes across tools
# ---------------------------------------------------------------------------------------------
def test_app_icon_has_the_eight_committed_sizes(qapp: QApplication) -> None:
    icon = app_icon()
    assert not icon.isNull()
    available = icon.availableSizes()
    assert len(available) == 8
    assert sorted((s.width(), s.height()) for s in available) == [(n, n) for n in SIZES]
    for size in SIZES:
        image = icon.pixmap(QSize(size, size)).toImage()
        assert (image.width(), image.height()) == (size, size)
        assert _same_pixels(_window_png(size), image) is None, size
    # at device pixel ratio 2 the 16 pt icon is drawn from the 32 px PNG
    hi_dpi = icon.pixmap(QSize(16, 16), 2.0).toImage()
    assert (hi_dpi.width(), hi_dpi.height()) == (32, 32)
    assert _same_pixels(_window_png(32), hi_dpi) is None


def test_icon_sizes_agree_across_app_and_ship_tools(qapp: QApplication, mai: ModuleType) -> None:
    assert tuple(APP_ICON_SIZES) == SIZES
    assert tuple(mai.PNG_SIZES) == SIZES
    assert tuple(rules.APP_ICON_SIZES) == SIZES
    committed = sorted(p.name for p in PNG_DIR.iterdir() if p.is_file())
    assert committed == sorted(f"tinyh5-{n}.png" for n in SIZES)
    for target in meta.TARGETS:
        for size in SIZES:
            dest = f"tinyh5/resources/app/tinyh5-{size}.png"
            assert rules.keep(dest, target), (target, dest)
            assert any(rules.pattern_matches(p, dest) for p in rules.REQUIRED[target]), (
                target,
                dest,
            )
            forbidden = [p for p in rules.FORBIDDEN if rules.pattern_matches(p, dest)]
            assert forbidden == [], (target, dest, forbidden)


def test_app_icon_reads_through_importlib_resources(qapp: QApplication) -> None:
    """The PNGs come from ``importlib.resources`` (a frozen app has no repository): the
    module's folder is the package's ``resources/app`` and every file name it asks for is
    there."""
    directory: Any = app_icon_module.APP_ICON_DIR
    for size in SIZES:
        name = app_icon_module.app_icon_file_name(size)
        assert name == f"tinyh5-{size}.png"
        assert (directory / name).read_bytes() == (PNG_DIR / name).read_bytes()
