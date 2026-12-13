"""``scripts/make_app_icon.py`` and the committed icons (M6 contract 4.7 and 8.1).

The committed PNGs, ``TinyH5.icns`` and ``TinyH5.ico`` match a fresh render of
``packaging/icons/tinyh5.svg``: decoded pixels on every OS, bytes on macOS arm64 only (Qt's
raster and PNG code may differ by CPU and build). The containers are read back with this
file's own readers, with Qt and, on macOS, with ``iconutil`` and ``sips`` (probe IC1).
"""

from __future__ import annotations

import importlib.util
import platform
import re
import shutil
import struct
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from PySide6.QtCore import QBuffer, QByteArray, QIODevice
from PySide6.QtGui import QColor, QImage, QImageReader
from PySide6.QtWidgets import QApplication

from tinyh5.ui.theme.app_icon import APP_ICON_SIZES

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "make_app_icon.py"
SVG = REPO / "packaging" / "icons" / "tinyh5.svg"
ICNS = REPO / "packaging" / "icons" / "TinyH5.icns"
ICO = REPO / "packaging" / "icons" / "TinyH5.ico"
PNG_DIR = REPO / "tinyh5" / "resources" / "app"
ON_DARWIN = sys.platform == "darwin"
ON_DARWIN_ARM64 = ON_DARWIN and platform.machine() == "arm64"

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
#: ``QImage.save``'s format: PySide6's stub says bytes, but the binding accepts only a str.
PNG_FORMAT: Any = "PNG"
#: Contract 8.1, in file order, as gate 1 (d) changed it: never ``icp6`` (iconutil reads it as
#: 48 px), and ``ic04``/``ic05`` (ARGB run-length, as ``iconutil`` writes them) instead of PNG
#: ``icp4``/``icp5``, which IconServices decodes as noise on macOS 26.
ICNS_TYPES = [
    ("ic04", 16),
    ("ic05", 32),
    ("ic11", 32),
    ("ic12", 64),
    ("ic07", 128),
    ("ic13", 256),
    ("ic08", 256),
    ("ic14", 512),
    ("ic09", 512),
    ("ic10", 1024),
]
ICNS_ARGB = {"ic04", "ic05"}
ICO_DIB_SIZES = [16, 20, 24, 32, 40, 48, 64]
ICO_PNG_SIZE = 256
#: What ``iconutil -c iconset`` makes of the ICNS: file name -> pixel size, for each point size
#: at scale 1 and 2 (the names are built, so no literal here looks like an address).
ICONSET = {
    f"icon_{points}x{points}{suffix}.png": points * scale
    for points in (16, 32, 128, 256, 512)
    for scale, suffix in ((1, ""), (2, "@" + "2x"))
}
MAX_TOTAL_BYTES = 200_000
#: Chunks a committed PNG may hold: no time, text or colour profile, so renders are stable.
PNG_CHUNKS = {"IHDR", "pHYs", "IDAT", "IEND"}


def _load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("_tinyh5_make_app_icon", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # Registered before it runs: its slotted dataclass looks its module up while being built.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def mai() -> ModuleType:
    return _load_script()


@pytest.fixture(scope="module")
def rendered(mai: ModuleType, qapp: QApplication) -> dict[str, bytes]:
    result: dict[str, bytes] = mai.render_all(SVG)
    return result


# -- this file's own readers -------------------------------------------------------------------


def _png_chunks(data: bytes) -> list[tuple[str, bytes]]:
    assert data.startswith(PNG_SIGNATURE)
    chunks: list[tuple[str, bytes]] = []
    offset = len(PNG_SIGNATURE)
    while offset < len(data):
        (length,) = struct.unpack(">I", data[offset : offset + 4])
        kind = data[offset + 4 : offset + 8].decode("ascii")
        chunks.append((kind, data[offset + 8 : offset + 8 + length]))
        offset += 12 + length
    assert offset == len(data)
    return chunks


def _png_size(data: bytes) -> tuple[int, int]:
    """Width and height from the IHDR chunk, which must be first."""
    kind, body = _png_chunks(data)[0]
    assert kind == "IHDR"
    width, height = struct.unpack(">II", body[:8])
    return width, height


def _read_icns(data: bytes) -> list[tuple[str, bytes]]:
    assert data[:4] == b"icns"
    assert struct.unpack(">I", data[4:8])[0] == len(data)
    entries: list[tuple[str, bytes]] = []
    offset = 8
    while offset < len(data):
        kind = data[offset : offset + 4].decode("ascii")
        (length,) = struct.unpack(">I", data[offset + 4 : offset + 8])
        assert length > 8
        entries.append((kind, data[offset + 8 : offset + length]))
        offset += length
    assert offset == len(data)
    return entries


def _read_argb(payload: bytes, size: int) -> bytes:
    """An ICNS ``ARGB`` entry as straight RGBA bytes (this file's own reader: a control byte
    below 0x80 is followed by that many plus one literal bytes, from 0x80 the next byte
    repeats control - 125 times; four planes A, R, G, B of ``size * size`` bytes)."""
    assert payload[:4] == b"ARGB"
    planes: list[bytes] = []
    i = 4
    for _ in range(4):
        plane = bytearray()
        while len(plane) < size * size:
            control = payload[i]
            if control < 0x80:
                plane += payload[i + 1 : i + 2 + control]
                i += 2 + control
            else:
                plane += payload[i + 1 : i + 2] * (control - 125)
                i += 2
        assert len(plane) == size * size
        planes.append(bytes(plane))
    assert i == len(payload)
    alpha, red, green, blue = planes
    out = bytearray(4 * size * size)
    out[0::4], out[1::4], out[2::4], out[3::4] = red, green, blue, alpha
    return bytes(out)


def _read_ico(data: bytes) -> list[tuple[int, int, bytes]]:
    """``(size, bit count, payload)`` per image."""
    reserved, kind, count = struct.unpack("<HHH", data[:6])
    assert (reserved, kind) == (0, 1)
    images: list[tuple[int, int, bytes]] = []
    for i in range(count):
        width, height, colors, res, planes, bits, size, offset = struct.unpack(
            "<BBBBHHII", data[6 + 16 * i : 22 + 16 * i]
        )
        assert width == height
        assert (colors, res, planes) == (0, 0, 1)
        assert offset + size <= len(data)
        images.append((width or 256, bits, data[offset : offset + size]))
    return images


def _qt_images(data: bytes, fmt: bytes) -> list[QImage]:
    buffer = QBuffer()
    buffer.setData(QByteArray(data))
    buffer.open(QIODevice.OpenModeFlag.ReadOnly)
    try:
        reader = QImageReader(buffer, QByteArray(fmt))
        images: list[QImage] = []
        for index in range(reader.imageCount()):
            assert reader.jumpToImage(index)
            image = reader.read()
            assert not image.isNull(), reader.errorString()
            images.append(image)
        return images
    finally:
        buffer.close()


# -- the committed files -----------------------------------------------------------------------


def test_check_passes_on_committed_files() -> None:
    """``--check`` (decoded pixels) passes on every OS, as a real command line."""
    done = subprocess.run(
        [sys.executable, str(SCRIPT), "--check"],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    assert "10 icon files match the render (pixels)" in done.stdout


@pytest.mark.skipif(not ON_DARWIN_ARM64, reason="byte-identical renders only on macOS arm64")
def test_exact_check_and_second_render_on_darwin_arm64(
    mai: ModuleType, rendered: dict[str, bytes], capsys: pytest.CaptureFixture[str]
) -> None:
    assert mai.main(["--check", "--exact"]) == 0
    assert "match the render (bytes)" in capsys.readouterr().out
    again: dict[str, bytes] = mai.render_all(SVG)
    assert again == rendered


def test_sizes_agree_with_the_contract(mai: ModuleType) -> None:
    assert tuple(mai.PNG_SIZES) == APP_ICON_SIZES == (16, 24, 32, 48, 64, 128, 256, 512)
    assert [tuple(entry) for entry in mai.ICNS_ENTRIES] == ICNS_TYPES
    assert list(mai.ICO_DIB_SIZES) == ICO_DIB_SIZES
    assert list(mai.ICO_PNG_SIZES) == [ICO_PNG_SIZE]
    assert list(mai.output_relpaths()) == [
        *(f"tinyh5/resources/app/tinyh5-{n}.png" for n in APP_ICON_SIZES),
        "packaging/icons/TinyH5.icns",
        "packaging/icons/TinyH5.ico",
    ]


def test_icns_holds_exactly_the_contract_entries(qapp: QApplication) -> None:
    """PNG entries of the right pixel sizes, and ``ic04``/``ic05`` ARGB entries that decode
    (with this file's reader) to the committed window PNG of their size."""
    entries = _read_icns(ICNS.read_bytes())
    assert [kind for kind, _ in entries] == [kind for kind, _ in ICNS_TYPES]
    for (kind, payload), (_, size) in zip(entries, ICNS_TYPES, strict=True):
        if kind in ICNS_ARGB:
            assert not payload.startswith(PNG_SIGNATURE), kind
            window = QImage(str(PNG_DIR / f"tinyh5-{size}.png"))
            window = window.convertToFormat(QImage.Format.Format_RGBA8888)
            rows = b"".join(
                bytes(window.constBits())[y * window.bytesPerLine() :][: 4 * size]
                for y in range(size)
            )
            assert _read_argb(payload, size) == rows, kind
        else:
            assert payload.startswith(PNG_SIGNATURE), kind
            assert _png_size(payload) == (size, size), kind


def test_argb_entries_round_trip_and_reject_damage(mai: ModuleType, qapp: QApplication) -> None:
    """The script's ARGB writer and reader invert each other (runs of every length, literals
    longer than 128 bytes, all-transparent and noisy images), and damaged data raises
    ``ValueError``."""
    import random

    rng = random.Random(6)
    for case in range(200):
        size = rng.choice([1, 2, 3, 5, 16, 32])
        palette = [0, 0, 255, rng.randrange(256)]
        data = bytes(
            rng.choice(palette) if case % 2 else rng.randrange(256) for _ in range(4 * size * size)
        )
        image = QImage(data, size, size, 4 * size, QImage.Format.Format_RGBA8888).copy()
        payload = mai.argb_bytes(image)
        assert mai.decode_argb(payload, size) == image, case
        assert _read_argb(payload, size) == data, case
    tile = mai.IconRenderer(SVG.read_bytes()).image(16)
    good = mai.argb_bytes(tile)
    damaged = [
        (b"ARGX" + good[4:], "not an ARGB"),
        (good[:-1], "truncated"),
        (good + b"\0", "left over"),
        (b"ARGB\xff\x00", "truncated"),
    ]
    for payload, reason in damaged:
        with pytest.raises(ValueError, match=reason):
            mai.decode_argb(payload, 16)
    with pytest.raises(ValueError, match="crosses"):
        mai.decode_argb(b"ARGB\xff\x00", 2)  # a run of 130 into a plane of 4


def test_ico_holds_dibs_and_a_png(qapp: QApplication, mai: ModuleType) -> None:
    data = ICO.read_bytes()
    images = _read_ico(data)
    assert [size for size, _, _ in images] == [*ICO_DIB_SIZES, ICO_PNG_SIZE]
    assert all(bits == 32 for _, bits, _ in images)
    for size, _, payload in images[:-1]:
        header = struct.unpack("<IiiHHI", payload[:20])
        assert header == (40, size, 2 * size, 1, 32, 0), size
        mask_stride = ((size + 31) // 32) * 4
        assert len(payload) == 40 + 4 * size * size + mask_stride * size
        # The AND mask marks exactly the fully transparent pixels (bottom-up rows, MSB first).
        for y in range(size):
            row = payload[40 + 4 * size * y : 40 + 4 * size * (y + 1)]
            mask = payload[40 + 4 * size * size + mask_stride * y :][:mask_stride]
            for x in range(size):
                transparent = row[4 * x + 3] == 0
                assert bool(mask[x >> 3] & (0x80 >> (x & 7))) == transparent, (size, x, y)
    last_size, _, last = images[-1]
    assert last_size == ICO_PNG_SIZE
    assert last.startswith(PNG_SIGNATURE)
    assert _png_size(last) == (ICO_PNG_SIZE, ICO_PNG_SIZE)
    # Qt's ico plugin reads all eight images at their sizes.
    qt = _qt_images(data, b"ico")
    assert [image.width() for image in qt] == [*ICO_DIB_SIZES, ICO_PNG_SIZE]
    assert [image.height() for image in qt] == [*ICO_DIB_SIZES, ICO_PNG_SIZE]
    # The script's DIB reader inverts its writer.
    tile = mai.IconRenderer(SVG.read_bytes()).image(16)
    assert mai.decode_dib(mai.dib_bytes(tile)) == tile


def test_window_pngs_are_plain_rgba_at_their_sizes() -> None:
    # Hidden files (a Finder .DS_Store) are never committed and never bundled (ship.rules).
    names = sorted(p.name for p in PNG_DIR.iterdir() if not p.name.startswith("."))
    assert names == sorted(f"tinyh5-{n}.png" for n in APP_ICON_SIZES)
    for size in APP_ICON_SIZES:
        data = (PNG_DIR / f"tinyh5-{size}.png").read_bytes()
        chunks = _png_chunks(data)
        assert {kind for kind, _ in chunks} <= PNG_CHUNKS, size
        width, height, depth, colour = struct.unpack(">IIBB", chunks[0][1][:10])
        assert (width, height, depth, colour) == (size, size, 8, 6), size  # 8-bit RGBA


@pytest.mark.skipif(not ON_DARWIN, reason="iconutil and sips exist only on macOS")
def test_iconutil_and_sips_accept_the_containers(tmp_path: Path) -> None:
    iconutil, sips = shutil.which("iconutil"), shutil.which("sips")
    if iconutil is None or sips is None:
        pytest.skip("iconutil or sips is not on PATH")
    iconset = tmp_path / "TinyH5.iconset"
    subprocess.run(
        [iconutil, "-c", "iconset", "-o", str(iconset), str(ICNS)],
        check=True,
        capture_output=True,
        timeout=60,
    )
    found = {p.name: _png_size(p.read_bytes()) for p in iconset.iterdir()}
    assert found == {name: (size, size) for name, size in ICONSET.items()}
    for path, size in ((ICO, ICO_PNG_SIZE), (ICNS, 1024)):
        done = subprocess.run(
            [sips, "-g", "pixelWidth", "-g", "pixelHeight", str(path)],
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert f"pixelWidth: {size}" in done.stdout, done.stdout
        assert f"pixelHeight: {size}" in done.stdout, done.stdout


def test_svg_is_self_contained_artwork() -> None:
    text = SVG.read_text(encoding="utf-8")
    # The repository's own file, not untrusted input.
    root = ET.fromstring(text)  # noqa: S314
    assert root.tag == "{http://www.w3.org/2000/svg}svg"
    assert root.get("viewBox") == "0 0 1024 1024"
    names = {element.tag.rpartition("}")[2] for element in root.iter()}
    forbidden = {"text", "tspan", "textPath", "image", "foreignObject", "script", "feImage"}
    assert not names & forbidden
    # No external reference: every href and url() points inside the file, and the only URI
    # is the SVG namespace.
    assert all(ref.startswith("#") for ref in re.findall(r'href\s*=\s*"([^"]*)"', text))
    assert all(ref.startswith("#") for ref in re.findall(r"url\(\s*([^)]*)\)", text))
    assert re.findall(r"[a-z]+://[^\"'\s]*", text) == ["http://www.w3.org/2000/svg"]
    assert "@import" not in text
    classes = [element.get("class") for element in root.iter() if element.get("class")]
    assert classes
    assert set(classes) == {"detail"}


def test_total_committed_size(mai: ModuleType) -> None:
    files = [SVG, ICNS, ICO, *(PNG_DIR / f"tinyh5-{n}.png" for n in APP_ICON_SIZES)]
    total = sum(p.stat().st_size for p in files)
    assert total <= MAX_TOTAL_BYTES, f"{total:,} B"
    assert mai.total_size(REPO, SVG) == total


# -- the generator's behaviour -----------------------------------------------------------------


def test_detail_is_left_out_below_48_px(mai: ModuleType, qapp: QApplication) -> None:
    svg = SVG.read_bytes()
    small = mai.strip_detail(svg)
    assert b"detail" not in small
    assert small.count(b"<rect") == svg.count(b"<rect")
    full_icon, small_icon = mai.IconRenderer(svg), mai.IconRenderer(small)
    assert full_icon.image(32) == small_icon.image(32)
    assert full_icon.image(48) != small_icon.image(48)
    assert mai.strip_detail(small) == small


def test_write_is_atomic_and_idempotent(
    mai: ModuleType, rendered: dict[str, bytes], tmp_path: Path
) -> None:
    stale = tmp_path / "tinyh5" / "resources" / "app" / "tinyh5-20.png"
    stale.parent.mkdir(parents=True)
    stale.write_bytes(b"old")
    first: list[str] = mai.write(rendered, tmp_path)
    assert [line.split()[0] for line in first] == ["wrote"] * 10 + ["removed"]
    assert not stale.exists()
    assert {rel: (tmp_path / rel).read_bytes() for rel in rendered} == rendered
    assert not list(tmp_path.rglob("*.tmp"))
    second: list[str] = mai.write(rendered, tmp_path)
    assert [line.split()[0] for line in second] == ["unchanged"] * 10


def _save_png(image: QImage, path: Path, quality: int = -1) -> None:
    assert image.save(str(path), PNG_FORMAT, quality)


def _shift_pixels(path: Path, count: int, delta: int) -> None:
    """Add ``delta`` to the red channel of the first ``count`` opaque pixels (row by row from
    the middle row down) whose red channel has room for it."""
    image = QImage(str(path)).convertToFormat(QImage.Format.Format_RGBA8888)
    changed = 0
    for y in range(image.height() // 2, image.height()):
        for x in range(image.width()):
            if changed == count:
                break
            colour = image.pixelColor(x, y)
            if colour.alpha() == 255 and colour.red() + delta <= 255:
                image.setPixelColor(
                    x, y, QColor(colour.red() + delta, colour.green(), colour.blue())
                )
                changed += 1
    assert changed == count
    _save_png(image, path)


def test_check_tolerance_and_problems(
    mai: ModuleType, rendered: dict[str, bytes], tmp_path: Path, qapp: QApplication
) -> None:
    mai.write(rendered, tmp_path)
    assert mai.check(rendered, tmp_path, exact=False) == []
    assert mai.check(rendered, tmp_path, exact=True) == []
    big = tmp_path / "tinyh5" / "resources" / "app" / "tinyh5-512.png"
    big_rel = "tinyh5/resources/app/tinyh5-512.png"

    # Same pixels, other bytes: only --exact objects.
    _save_png(QImage(str(big)), big, quality=100)
    assert big.read_bytes() != rendered[big_rel]
    assert mai.check(rendered, tmp_path, exact=False) == []
    exact = mai.check(rendered, tmp_path, exact=True)
    assert len(exact) == 1
    assert exact[0].startswith(f"{big_rel}: bytes differ")

    # Every channel within 2 counts as equal, however many pixels are off.
    big.write_bytes(rendered[big_rel])
    _shift_pixels(big, 5000, 2)
    assert mai.check(rendered, tmp_path, exact=False) == []

    # 262 of 262,144 pixels (under 0.1 %) may be off by more.
    big.write_bytes(rendered[big_rel])
    _shift_pixels(big, 262, 3)
    assert mai.check(rendered, tmp_path, exact=False) == []

    # 263 may not.
    big.write_bytes(rendered[big_rel])
    _shift_pixels(big, 263, 3)
    (problem,) = mai.check(rendered, tmp_path, exact=False)
    assert problem == (
        f"{big_rel}: 263 of 262144 pixels differ by more than 2 in a channel "
        "(at most 0.1% may), largest difference 3"
    )
    big.write_bytes(rendered[big_rel])

    # Up to 31 px no pixel may be off by more than 2.
    small_rel = "tinyh5/resources/app/tinyh5-16.png"
    _shift_pixels(tmp_path / small_rel, 1, 3)
    (problem,) = mai.check(rendered, tmp_path, exact=False)
    assert problem.startswith(f"{small_rel}: 1 of 256 pixels differ by more than 2")
    (tmp_path / small_rel).write_bytes(rendered[small_rel])

    # A PNG of the wrong size.
    (tmp_path / small_rel).write_bytes(rendered["tinyh5/resources/app/tinyh5-24.png"])
    (problem,) = mai.check(rendered, tmp_path, exact=False)
    assert problem == f"{small_rel}: 24x24 px where 16x16 px are expected"
    (tmp_path / small_rel).write_bytes(rendered[small_rel])

    # ICNS entries out of order.
    icns_rel = "packaging/icons/TinyH5.icns"
    entries = mai.parse_icns(rendered[icns_rel])
    (tmp_path / icns_rel).write_bytes(mai.icns_bytes(entries[::-1]))
    (problem,) = mai.check(rendered, tmp_path, exact=False)
    assert problem.startswith(f"{icns_rel}: entries ic10 ic09")
    (tmp_path / icns_rel).write_bytes(rendered[icns_rel])

    # A visible change inside the 16 px ICO DIB (its first pixel row, red channel).
    ico_rel = "packaging/icons/TinyH5.ico"
    images = mai.parse_ico(rendered[ico_rel])
    dib = bytearray(images[0].payload)
    pixel = 40 + 4 * (16 * 8 + 8)  # an opaque pixel in the middle of the tile
    assert dib[pixel + 3] == 255
    dib[pixel + 2] = (dib[pixel + 2] + 40) % 256
    payloads = [(e.width, e.payload) for e in images]
    payloads[0] = (16, bytes(dib))
    (tmp_path / ico_rel).write_bytes(mai.ico_bytes(payloads))
    (problem,) = mai.check(rendered, tmp_path, exact=False)
    assert problem.startswith(f"{ico_rel}: image 16 px: 1 of 256 pixels differ")
    (tmp_path / ico_rel).write_bytes(b"\x00\x00\x02\x00\x01\x00")
    (problem,) = mai.check(rendered, tmp_path, exact=False)
    assert problem == f"{ico_rel}: not an ico file"
    (tmp_path / ico_rel).write_bytes(rendered[ico_rel])

    # A missing file and a stale one.
    (tmp_path / small_rel).unlink()
    stale = tmp_path / "tinyh5" / "resources" / "app" / "tinyh5-20.png"
    stale.write_bytes(rendered[small_rel])
    assert mai.check(rendered, tmp_path, exact=False) == [
        f"{small_rel}: missing",
        "tinyh5/resources/app/tinyh5-20.png: not written by this script",
    ]


def test_usage_and_failure_exit_codes(
    mai: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str], qapp: QApplication
) -> None:
    with pytest.raises(SystemExit) as usage:
        mai.main(["--exact"])
    assert usage.value.code == 2
    assert "--exact needs --check" in capsys.readouterr().err
    assert mai.main(["--check", "--svg", str(tmp_path / "absent.svg")]) == 1
    assert "cannot read" in capsys.readouterr().err
    broken = tmp_path / "broken.svg"
    broken.write_text("<svg xmlns='http://www.w3.org/2000/svg'><rect", encoding="utf-8")
    assert mai.main(["--check", "--svg", str(broken)]) == 1
    assert "not well-formed XML" in capsys.readouterr().err
