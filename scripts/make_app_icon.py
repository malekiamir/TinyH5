"""Render TinyH5's application icon from ``packaging/icons/tinyh5.svg`` (M6 contract 4.7).

Usage::

    uv run python scripts/make_app_icon.py [--check [--exact]] [--svg packaging/icons/tinyh5.svg]

From the one SVG source, rendered with ``QSvgRenderer``, it writes:

* ``tinyh5/resources/app/tinyh5-<n>.png`` for n = 16, 24, 32, 48, 64, 128, 256 and 512: the
  window icon (``tinyh5.ui.theme.app_icon``) and the Linux desktop icons;
* ``packaging/icons/TinyH5.icns``, the macOS bundle icon: entries ``ic04 ic05 ic11 ic12 ic07
  ic13 ic08 ic14 ic09 ic10`` (16 to 1024 px), PNG except the 16 and 32 px ``ic04``/``ic05``,
  which hold ARGB run-length data as Apple's ``iconutil`` writes them: IconServices (Finder, the
  Dock, Spotlight) decodes PNG ``icp4``/``icp5`` entries as noise on macOS 26 (gate 1 (d)).
  ``icp6`` is never written, because ``iconutil`` reads it as 48 px instead of 64 (probe IC1);
* ``packaging/icons/TinyH5.ico``, the Windows executable and installer icon: 16, 20, 24, 32, 40,
  48 and 64 px as 32-bpp DIBs with their AND masks, 256 px as PNG.

The containers are written here in Python; Qt only rasterizes and encodes PNG. Elements of the
SVG with ``class="detail"`` are left out below 48 px, where their thin lines would only blur
the hierarchy. Every PNG is encoded at zlib level 9 with a fixed 72 dpi and no text, time or
colour-profile chunk, so a second render with the same Qt build on the same CPU is
byte-identical.

``--check`` writes nothing and exits 1 when a committed file differs from what this script
would write: it needs the same container entries and pixel sizes, and at least 99.9 % of the
decoded pixels of every image equal to the render, a pixel counting as equal when each of its
channels (premultiplied RGBA) is within 2 of the render's. Below 1,000 pixels (every image up
to 31 px) that leaves no pixel outside the tolerance. Qt's raster and PNG code may differ by CPU
and build, so ``--exact`` (byte-identical files) is meant for macOS arm64, where the committed
files are made. Both modes also fail when the SVG and the generated files together exceed
200,000 bytes.

Exit codes: 0 success, 1 a check or the render failed, 2 usage.
"""

from __future__ import annotations

import argparse
import os
import struct
import sys
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from PySide6.QtCore import QBuffer, QByteArray, QIODevice, QRectF, Qt
from PySide6.QtGui import QGuiApplication, QImage, QPainter
from PySide6.QtSvg import QSvgRenderer

REPO: Final = Path(__file__).resolve().parents[1]
DEFAULT_SVG: Final = REPO / "packaging" / "icons" / "tinyh5.svg"

#: Window and desktop icon sizes; equal to ``tinyh5.ui.theme.app_icon.APP_ICON_SIZES``.
PNG_SIZES: Final = (16, 24, 32, 48, 64, 128, 256, 512)
PNG_DIR: Final = "tinyh5/resources/app"
PNG_PREFIX: Final = "tinyh5-"
ICNS_PATH: Final = "packaging/icons/TinyH5.icns"
ICO_PATH: Final = "packaging/icons/TinyH5.ico"

#: ICNS entry types and their pixel sizes, in file order (16 and 32 pt at scale 1, both at
#: scale 2, then 128, 256 and 512 pt each at scale 1 and 2). PNG data, except the types of
#: ``ICNS_ARGB_TYPES``.
ICNS_ENTRIES: Final = (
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
)
#: ICNS types holding ``ARGB`` run-length data instead of PNG, as ``iconutil -c icns`` writes
#: the 16 and 32 px images: IconServices garbles PNG data in the older ``icp4``/``icp5`` types.
ICNS_ARGB_TYPES: Final = frozenset({"ic04", "ic05"})
ICNS_ARGB_MAGIC: Final = b"ARGB"
#: Run-length control bytes: below ``0x80`` the next ``c + 1`` bytes are literal; from ``0x80``
#: the next byte repeats ``c - ICNS_RUN_BIAS`` times (3 to 130).
ICNS_RUN_BIAS: Final = 125
ICNS_RUN_MAX: Final = 130
ICNS_LITERAL_MAX: Final = 128
#: ICO images: 32-bpp DIBs up to 64 px (what every Windows shell reads), PNG at 256 px.
ICO_DIB_SIZES: Final = (16, 20, 24, 32, 40, 48, 64)
ICO_PNG_SIZES: Final = (256,)

#: SVG elements with this class are left out of renders smaller than ``DETAIL_MIN_PX``.
DETAIL_CLASS: Final = "detail"
DETAIL_MIN_PX: Final = 48

#: 72 dpi in every PNG (Qt would otherwise write the screen's logical dpi).
DOTS_PER_METER: Final = 2835
#: Qt maps PNG quality 0 to zlib compression level 9.
PNG_QUALITY: Final = 0
#: Qt's image format name: PySide6's stub says bytes, but the binding accepts only a str (a
#: bytes value raises "called with wrong argument values").
PNG_FORMAT: Final[Any] = "PNG"
PNG_SIGNATURE: Final = b"\x89PNG\r\n\x1a\n"

#: ``--check`` without ``--exact``: the share of pixels that must be equal, and how far each
#: channel of an equal pixel may be from the render's.
PIXEL_EQUAL_MIN: Final = 0.999
CHANNEL_TOLERANCE: Final = 2
#: The SVG and every generated file together (contract 8.1).
MAX_TOTAL_BYTES: Final = 200_000

SVG_NS: Final = "http://www.w3.org/2000/svg"
BITMAPINFOHEADER_SIZE: Final = 40

# The QGuiApplication this script creates when none exists (kept referenced while it runs).
_APP: list[QGuiApplication] = []


class IconError(Exception):
    """The SVG could not be read or rendered, or Qt failed to encode an image."""


def png_relpath(size: int) -> str:
    """Repository-relative path of the window/desktop PNG of ``size`` px."""
    return f"{PNG_DIR}/{PNG_PREFIX}{size}.png"


def output_relpaths() -> tuple[str, ...]:
    """Every file this script writes, repository-relative, in writing order."""
    return (*(png_relpath(n) for n in PNG_SIZES), ICNS_PATH, ICO_PATH)


# -- rendering ---------------------------------------------------------------------------------


def ensure_gui() -> None:
    """Create an offscreen ``QGuiApplication`` unless the process already has one."""
    if QGuiApplication.instance() is None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        _APP.append(QGuiApplication(["make_app_icon"]))


def strip_detail(svg: bytes) -> bytes:
    """``svg`` without its ``class="detail"`` elements (unchanged bytes when it has none)."""
    ET.register_namespace("", SVG_NS)
    try:
        # The project's own icon source, never a user's file.
        root = ET.fromstring(svg)  # noqa: S314
    except ET.ParseError as exc:
        raise IconError(f"the SVG is not well-formed XML: {exc}") from exc
    doomed = [
        (parent, child)
        for parent in root.iter()
        for child in parent
        if DETAIL_CLASS in child.get("class", "").split()
    ]
    if not doomed:
        return svg
    for parent, child in doomed:
        parent.remove(child)
    stripped: bytes = ET.tostring(root, encoding="utf-8")
    return stripped


def _svg_renderer(svg: bytes, what: str) -> QSvgRenderer:
    renderer = QSvgRenderer(QByteArray(svg))
    if not renderer.isValid():
        raise IconError(f"Qt could not load the {what} SVG")
    return renderer


def png_bytes(image: QImage) -> bytes:
    """``image`` encoded as PNG by Qt (zlib level 9; the image's 72 dpi; no other chunk)."""
    data = QByteArray()
    buffer = QBuffer(data)
    buffer.open(QIODevice.OpenModeFlag.WriteOnly)
    try:
        ok = image.save(buffer, PNG_FORMAT, PNG_QUALITY)
    finally:
        buffer.close()
    if not ok:
        raise IconError(f"Qt could not encode a {image.width()} px PNG")
    return bytes(data.data())


class IconRenderer:
    """The SVG rendered at any pixel size, each size once. UI thread (QPainter on QImage)."""

    def __init__(self, svg: bytes) -> None:
        small = strip_detail(svg)  # first: malformed XML fails here, before Qt warns about it
        self._full = _svg_renderer(svg, "icon")
        self._small = _svg_renderer(small, "detail-free icon")
        self._images: dict[int, QImage] = {}
        self._pngs: dict[int, bytes] = {}

    def image(self, size: int) -> QImage:
        """The icon at ``size`` x ``size`` px, ``Format_RGBA8888`` (straight alpha), 72 dpi."""
        image = self._images.get(size)
        if image is None:
            renderer = self._full if size >= DETAIL_MIN_PX else self._small
            canvas = QImage(size, size, QImage.Format.Format_ARGB32_Premultiplied)
            canvas.fill(Qt.GlobalColor.transparent)
            painter = QPainter(canvas)
            try:
                painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
                renderer.render(painter, QRectF(0, 0, size, size))
            finally:
                painter.end()
            image = canvas.convertToFormat(QImage.Format.Format_RGBA8888)
            image.setDotsPerMeterX(DOTS_PER_METER)
            image.setDotsPerMeterY(DOTS_PER_METER)
            self._images[size] = image
        return image

    def png(self, size: int) -> bytes:
        """``image(size)`` as PNG bytes."""
        data = self._pngs.get(size)
        if data is None:
            data = self._pngs[size] = png_bytes(self.image(size))
        return data


def image_rows(image: QImage) -> list[bytes]:
    """The pixel rows of a 32-bit ``image``, top to bottom, without line padding."""
    width, height, stride = image.width(), image.height(), image.bytesPerLine()
    bits = bytes(image.constBits())
    return [bits[y * stride : y * stride + 4 * width] for y in range(height)]


def _swap_red_blue(row: bytes) -> bytes:
    """RGBA bytes to BGRA (and back: the swap is its own inverse)."""
    out = bytearray(row)
    out[0::4] = row[2::4]
    out[2::4] = row[0::4]
    return bytes(out)


def _mask_stride(width: int) -> int:
    return ((width + 31) // 32) * 4


def dib_bytes(image: QImage) -> bytes:
    """An ICO image entry: BITMAPINFOHEADER, bottom-up BGRA rows, then the 1-bpp AND mask.

    ``image`` is ``Format_RGBA8888`` (straight alpha, as ICO DIBs store it); the mask marks the
    fully transparent pixels, for shells that ignore the alpha channel.
    """
    width, height = image.width(), image.height()
    pixels = bytearray()
    mask = bytearray()
    for row in reversed(image_rows(image)):
        pixels += _swap_red_blue(row)
        bits = bytearray(_mask_stride(width))
        for x, alpha in enumerate(row[3::4]):
            if alpha == 0:
                bits[x >> 3] |= 0x80 >> (x & 7)
        mask += bits
    header = struct.pack(
        "<IiiHHIIiiII",
        BITMAPINFOHEADER_SIZE,
        width,
        2 * height,  # the XOR image and the AND mask
        1,
        32,
        0,  # BI_RGB
        len(pixels) + len(mask),
        0,
        0,
        0,
        0,
    )
    return header + bytes(pixels) + bytes(mask)


def _icns_rle(channel: bytes) -> bytes:
    """One channel plane packed the way ICNS ``ARGB`` entries are (``ICNS_RUN_BIAS``)."""
    out = bytearray()
    i, n = 0, len(channel)
    while i < n:
        run = 1
        while i + run < n and run < ICNS_RUN_MAX and channel[i + run] == channel[i]:
            run += 1
        if run >= 3:
            out += bytes((run + ICNS_RUN_BIAS, channel[i]))
            i += run
            continue
        start = i
        while i < n and i - start < ICNS_LITERAL_MAX:
            if i + 2 < n and channel[i] == channel[i + 1] == channel[i + 2]:
                break
            i += 1
        out.append(i - start - 1)
        out += channel[start:i]
    return bytes(out)


def argb_bytes(image: QImage) -> bytes:
    """An ICNS ``ARGB`` entry payload: the magic, then the alpha, red, green and blue planes of
    ``image`` (``Format_RGBA8888``, straight alpha), each run-length packed."""
    pixels = b"".join(image_rows(image))
    return ICNS_ARGB_MAGIC + b"".join(_icns_rle(pixels[c::4]) for c in (3, 0, 1, 2))


def decode_argb(payload: bytes, size: int) -> QImage:
    """An ICNS ``ARGB`` entry of ``size`` x ``size`` px as a ``Format_RGBA8888`` image;
    ``ValueError`` when the data is malformed (wrong magic, truncated, a run crossing a
    plane, bytes left over)."""
    if not payload.startswith(ICNS_ARGB_MAGIC):
        raise ValueError("not an ARGB icns entry")
    plane = size * size
    planes: list[bytes] = []
    i, n = len(ICNS_ARGB_MAGIC), len(payload)
    for _ in range(4):
        out = bytearray()
        while len(out) < plane:
            if i >= n:
                raise ValueError("truncated ARGB data")
            control = payload[i]
            i += 1
            if control < 0x80:
                count = control + 1
                if i + count > n:
                    raise ValueError("truncated ARGB data")
                chunk = payload[i : i + count]
                i += count
            else:
                if i >= n:
                    raise ValueError("truncated ARGB data")
                chunk = bytes((payload[i],)) * (control - ICNS_RUN_BIAS)
                i += 1
            if len(out) + len(chunk) > plane:
                raise ValueError("an ARGB run crosses a channel plane")
            out += chunk
        planes.append(bytes(out))
    if i != n:
        raise ValueError(f"{n - i} bytes left over after the ARGB planes")
    alpha, red, green, blue = planes
    pixels = bytearray(4 * plane)
    pixels[0::4], pixels[1::4], pixels[2::4], pixels[3::4] = red, green, blue, alpha
    return QImage(bytes(pixels), size, size, 4 * size, QImage.Format.Format_RGBA8888).copy()


def icns_bytes(entries: Sequence[tuple[str, bytes]]) -> bytes:
    """An ICNS file of ``(type, payload)`` entries, in the given order."""
    body = b"".join(
        kind.encode("ascii") + struct.pack(">I", 8 + len(payload)) + payload
        for kind, payload in entries
    )
    return b"icns" + struct.pack(">I", 8 + len(body)) + body


def ico_bytes(entries: Sequence[tuple[int, bytes]]) -> bytes:
    """An ICO file of ``(size, payload)`` square 32-bpp entries (PNG or DIB payloads)."""
    directory = bytearray()
    offset = 6 + 16 * len(entries)
    for size, payload in entries:
        # Width and height bytes hold the size, 0 meaning 256.
        directory += struct.pack(
            "<BBBBHHII", size % 256, size % 256, 0, 0, 1, 32, len(payload), offset
        )
        offset += len(payload)
    header = struct.pack("<HHH", 0, 1, len(entries))
    return header + bytes(directory) + b"".join(payload for _, payload in entries)


def render_all(svg_path: Path) -> dict[str, bytes]:
    """Every output file's bytes by repository-relative path (``output_relpaths`` order)."""
    try:
        svg = svg_path.read_bytes()
    except OSError as exc:
        raise IconError(f"cannot read {svg_path}: {exc.strerror or exc}") from exc
    ensure_gui()
    icon = IconRenderer(svg)
    out = {png_relpath(n): icon.png(n) for n in PNG_SIZES}
    out[ICNS_PATH] = icns_bytes(
        [
            (kind, argb_bytes(icon.image(n)) if kind in ICNS_ARGB_TYPES else icon.png(n))
            for kind, n in ICNS_ENTRIES
        ]
    )
    out[ICO_PATH] = ico_bytes(
        [(n, dib_bytes(icon.image(n))) for n in ICO_DIB_SIZES]
        + [(n, icon.png(n)) for n in ICO_PNG_SIZES]
    )
    return out


# -- reading the containers back ---------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class IcoEntry:
    """One image of an ICO file."""

    width: int
    height: int
    bit_count: int
    is_png: bool
    payload: bytes


def parse_icns(data: bytes) -> list[tuple[str, bytes]]:
    """The ``(type, payload)`` entries of an ICNS file; ``ValueError`` when it is malformed."""
    if len(data) < 8 or data[:4] != b"icns":
        raise ValueError("not an icns file")
    (total,) = struct.unpack(">I", data[4:8])
    if total != len(data):
        raise ValueError(f"icns length field {total} differs from the file size {len(data)}")
    entries: list[tuple[str, bytes]] = []
    offset = 8
    while offset < total:
        if offset + 8 > total:
            raise ValueError("truncated icns entry header")
        kind = data[offset : offset + 4].decode("latin-1")
        (length,) = struct.unpack(">I", data[offset + 4 : offset + 8])
        if length < 8 or offset + length > total:
            raise ValueError(f"icns entry {kind!r} has a bad length {length}")
        entries.append((kind, data[offset + 8 : offset + length]))
        offset += length
    return entries


def parse_ico(data: bytes) -> list[IcoEntry]:
    """The images of an ICO file; ``ValueError`` when it is malformed."""
    if len(data) < 6:
        raise ValueError("not an ico file")
    reserved, kind, count = struct.unpack("<HHH", data[:6])
    if reserved != 0 or kind != 1 or count == 0:
        raise ValueError("not an ico file")
    first = 6 + 16 * count
    if first > len(data):
        raise ValueError("truncated ico directory")
    entries: list[IcoEntry] = []
    for i in range(count):
        width, height, _colors, _res, _planes, bit_count, size, offset = struct.unpack(
            "<BBBBHHII", data[6 + 16 * i : 22 + 16 * i]
        )
        if offset < first or offset + size > len(data):
            raise ValueError(f"ico image {i} lies outside the file")
        payload = data[offset : offset + size]
        entries.append(
            IcoEntry(
                width or 256, height or 256, bit_count, payload.startswith(PNG_SIGNATURE), payload
            )
        )
    return entries


def decode_png(data: bytes) -> QImage:
    """A PNG decoded by Qt; ``ValueError`` when Qt cannot read it."""
    image = QImage.fromData(data, PNG_FORMAT)
    if image.isNull():
        raise ValueError("not a readable PNG")
    return image


def decode_dib(payload: bytes) -> QImage:
    """A 32-bpp ICO DIB entry as a ``Format_RGBA8888`` image; ``ValueError`` when malformed."""
    if len(payload) < BITMAPINFOHEADER_SIZE:
        raise ValueError("truncated DIB header")
    header_size, width, double_height, planes, bit_count, compression = struct.unpack(
        "<IiiHHI", payload[:20]
    )
    height = double_height // 2
    if (
        header_size != BITMAPINFOHEADER_SIZE
        or width <= 0
        or height <= 0
        or double_height != 2 * height
        or planes != 1
        or bit_count != 32
        or compression != 0
    ):
        raise ValueError("not a 32-bpp BI_RGB icon DIB")
    stride = 4 * width
    expected = BITMAPINFOHEADER_SIZE + (stride + _mask_stride(width)) * height
    if len(payload) != expected:
        raise ValueError(f"DIB of {len(payload)} bytes, expected {expected}")
    rows = [
        _swap_red_blue(
            payload[
                BITMAPINFOHEADER_SIZE + (height - 1 - y) * stride : BITMAPINFOHEADER_SIZE
                + (height - y) * stride
            ]
        )
        for y in range(height)
    ]
    return QImage(b"".join(rows), width, height, stride, QImage.Format.Format_RGBA8888).copy()


# -- comparing ---------------------------------------------------------------------------------


def _premultiplied_pixels(image: QImage) -> bytes:
    converted = image.convertToFormat(QImage.Format.Format_RGBA8888_Premultiplied)
    return b"".join(image_rows(converted))


def compare_images(want: QImage, got: QImage) -> str | None:
    """Why ``got`` is not ``want`` within the ``--check`` tolerance, or ``None`` when it is.

    A pixel is equal when every channel is within ``CHANNEL_TOLERANCE``; at least
    ``PIXEL_EQUAL_MIN`` of the pixels must be. Pixels are compared premultiplied, so a fully
    transparent pixel matches whatever colour it stores, and a faint edge pixel counts its
    colour only as much as it shows.
    """
    if want.size() != got.size():
        return (
            f"{got.width()}x{got.height()} px where {want.width()}x{want.height()} px are expected"
        )
    want_bytes, got_bytes = _premultiplied_pixels(want), _premultiplied_pixels(got)
    if want_bytes == got_bytes:
        return None
    a, b = memoryview(want_bytes).cast("I"), memoryview(got_bytes).cast("I")
    unequal = 0
    largest = 0
    for x, y in zip(a, b, strict=True):
        if x != y:
            worst = max(abs(((x >> s) & 0xFF) - ((y >> s) & 0xFF)) for s in (0, 8, 16, 24))
            largest = max(largest, worst)
            if worst > CHANNEL_TOLERANCE:
                unequal += 1
    total = len(a)
    if (total - unequal) / total >= PIXEL_EQUAL_MIN:
        return None
    return (
        f"{unequal} of {total} pixels differ by more than {CHANNEL_TOLERANCE} in a channel "
        f"(at most {1 - PIXEL_EQUAL_MIN:.1%} may), largest difference {largest}"
    )


def _compare_png(want: bytes, got: bytes) -> list[str]:
    try:
        image = decode_png(got)
    except ValueError as exc:
        return [str(exc)]
    problem = compare_images(decode_png(want), image)
    return [problem] if problem else []


def _compare_icns(want: bytes, got: bytes) -> list[str]:
    try:
        got_entries = parse_icns(got)
    except ValueError as exc:
        return [str(exc)]
    want_entries = parse_icns(want)
    got_kinds = [kind for kind, _ in got_entries]
    want_kinds = [kind for kind, _ in want_entries]
    if got_kinds != want_kinds:
        return [f"entries {' '.join(got_kinds)} where {' '.join(want_kinds)} are expected"]
    sizes = dict(ICNS_ENTRIES)
    problems: list[str] = []
    for (kind, want_payload), (_, got_payload) in zip(want_entries, got_entries, strict=True):
        if kind in ICNS_ARGB_TYPES:
            try:
                got_image = decode_argb(got_payload, sizes[kind])
            except ValueError as exc:
                problems.append(f"entry {kind}: {exc}")
                continue
            problem = compare_images(decode_argb(want_payload, sizes[kind]), got_image)
            found = [problem] if problem else []
        else:
            found = _compare_png(want_payload, got_payload)
        problems.extend(f"entry {kind}: {item}" for item in found)
    return problems


def _ico_image(entry: IcoEntry) -> QImage:
    return decode_png(entry.payload) if entry.is_png else decode_dib(entry.payload)


def _compare_ico(want: bytes, got: bytes) -> list[str]:
    try:
        got_entries = parse_ico(got)
    except ValueError as exc:
        return [str(exc)]
    want_entries = parse_ico(want)

    def layout(entries: list[IcoEntry]) -> list[str]:
        return [
            f"{e.width}x{e.height}/{e.bit_count}bpp/{'png' if e.is_png else 'dib'}" for e in entries
        ]

    if layout(got_entries) != layout(want_entries):
        got_text, want_text = " ".join(layout(got_entries)), " ".join(layout(want_entries))
        return [f"images {got_text} where {want_text} are expected"]
    problems: list[str] = []
    for want_entry, got_entry in zip(want_entries, got_entries, strict=True):
        name = f"image {want_entry.width} px"
        try:
            got_image = _ico_image(got_entry)
        except ValueError as exc:
            problems.append(f"{name}: {exc}")
            continue
        problem = compare_images(_ico_image(want_entry), got_image)
        if problem:
            problems.append(f"{name}: {problem}")
    return problems


def compare_file(relpath: str, want: bytes, got: bytes) -> list[str]:
    """Problems of a committed file ``got`` against the rendered ``want`` (pixel tolerance)."""
    if got == want:
        return []
    if relpath.endswith(".icns"):
        return _compare_icns(want, got)
    if relpath.endswith(".ico"):
        return _compare_ico(want, got)
    return _compare_png(want, got)


def stale_pngs(root: Path) -> list[str]:
    """``tinyh5-*.png`` files in the PNG folder under ``root`` that this script does not write."""
    folder = root / PNG_DIR
    if not folder.is_dir():
        return []
    wanted = {png_relpath(n) for n in PNG_SIZES}
    found = (f"{PNG_DIR}/{p.name}" for p in folder.glob(f"{PNG_PREFIX}*.png") if p.is_file())
    return sorted(rel for rel in found if rel not in wanted)


def check(rendered: Mapping[str, bytes], root: Path, *, exact: bool) -> list[str]:
    """Problems of the files under ``root`` against ``rendered``; empty when they match."""
    problems: list[str] = []
    for relpath, want in rendered.items():
        try:
            got = (root / relpath).read_bytes()
        except FileNotFoundError:
            problems.append(f"{relpath}: missing")
            continue
        except OSError as exc:
            problems.append(f"{relpath}: cannot be read ({exc.strerror or exc})")
            continue
        if exact:
            if got != want:
                problems.append(
                    f"{relpath}: bytes differ ({len(got):,} B committed, {len(want):,} B rendered)"
                )
            continue
        problems.extend(f"{relpath}: {problem}" for problem in compare_file(relpath, want, got))
    problems.extend(f"{relpath}: not written by this script" for relpath in stale_pngs(root))
    return problems


def total_size(root: Path, svg_path: Path) -> int:
    """Bytes of the SVG plus every generated file that exists under ``root``."""
    paths = [svg_path, *(root / relpath for relpath in output_relpaths())]
    return sum(p.stat().st_size for p in paths if p.is_file())


# -- writing -----------------------------------------------------------------------------------


def write(rendered: Mapping[str, bytes], root: Path) -> list[str]:
    """Write ``rendered`` under ``root`` (atomically, unchanged files untouched) and remove
    stale ``tinyh5-*.png`` files; one report line per file."""
    lines: list[str] = []
    for relpath, data in rendered.items():
        path = root / relpath
        try:
            old: bytes | None = path.read_bytes()
        except OSError:
            old = None
        if old == data:
            lines.append(f"unchanged {relpath} ({len(data):,} B)")
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".tmp")
        try:
            temporary.write_bytes(data)
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
        lines.append(f"wrote {relpath} ({len(data):,} B)")
    for relpath in stale_pngs(root):
        (root / relpath).unlink()
        lines.append(f"removed {relpath}")
    return lines


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="make_app_icon.py",
        description="Render the TinyH5 window PNGs, TinyH5.icns and TinyH5.ico from the SVG.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="write nothing; exit 1 when a committed file differs from the render "
        "(container entries, sizes, decoded pixels)",
    )
    parser.add_argument(
        "--exact",
        action="store_true",
        help="with --check: require byte-identical files (macOS arm64)",
    )
    parser.add_argument(
        "--svg",
        type=Path,
        default=DEFAULT_SVG,
        metavar="PATH",
        help="icon source (default: packaging/icons/tinyh5.svg)",
    )
    args = parser.parse_args(argv)
    if args.exact and not args.check:
        parser.error("--exact needs --check")
    svg_path: Path = args.svg
    try:
        rendered = render_all(svg_path)
    except IconError as exc:
        print(f"make_app_icon: {exc}", file=sys.stderr)
        return 1
    if args.check:
        problems = check(rendered, REPO, exact=args.exact)
    else:
        try:
            lines = write(rendered, REPO)
        except OSError as exc:
            print(f"make_app_icon: cannot write the icons: {exc}", file=sys.stderr)
            return 1
        for line in lines:
            print(line)
        problems = []
    size = total_size(REPO, svg_path)
    if size > MAX_TOTAL_BYTES:
        problems.append(f"icon files total {size:,} B, over the {MAX_TOTAL_BYTES:,} B limit")
    if problems:
        for problem in problems:
            print(f"make_app_icon: {problem}", file=sys.stderr)
        return 1
    if args.check:
        state = f"match the render ({'bytes' if args.exact else 'pixels'})"
    else:
        state = "are up to date"
    print(f"{len(rendered)} icon files {state}; with the SVG {size:,} B")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
