"""Plot exports: PNG at 2×, SVG, and the file dialogs (contract 4.4.9, 4.6, 5.4) [PL24][PL25]
[CS4][CR3]. (pg): imports pyqtgraph (through the view it renders).

* **PNG** (:func:`render_png`, :func:`encode_png`): the plot widget (axes, legend and colour bar
  included; the panel's series list, banners and "Approximate" chip are not part of it) is
  rendered on the UI thread into a ``QImage`` of twice its logical size with a device pixel
  ratio of 2, antialiased (4.3-5.1 ms [PL25]); the encoding (108-172 ms) and the write run on the
  short-lived helper thread ``tinyh5-export``, where ``QImage.save`` releases the GIL (main
  thread late at most 2.06 ms [PL25]). The format is passed explicitly: with the
  ``.tinyh5-part`` suffix ``QImage.save`` would infer none and write nothing [CR3].
* **SVG** (:func:`render_svg`, :func:`write_bytes`): ``QSvgGenerator`` on a ``QBuffer`` and the
  widget rendered into it on the UI thread (15.2 ms for lines with a second axis and an image,
  no "nan" in the output [PL24]); scatter points are drawn as vector circles (64 ms at 10,000
  [PL24]), and more than :data:`SVG_SCATTER_MAX` points are refused
  (:class:`SvgScatterTooLarge`; PNG is offered instead, 1.3 #8). A density grid is merged
  2 × 2 (exact count sums) until at most :data:`SVG_DENSITY_MAX_BINS` bins remain: about 30 ms
  at 0.23 µs per bin [CS4] (7 #25). The bytes are written on ``tinyh5-export``. Recording into
  a ``QPicture`` for an off-thread replay holds the GIL as long as rendering (54.6 / 243.7 ms
  gaps [CS4]), so it is not used.
* **Files** are written under ``<path>.tinyh5-part`` and then moved into place with
  ``os.replace``; a failure removes the part file. ``done`` is called on the UI thread with None
  or the error text (``strerror``). The helper thread is a daemon: quitting during a write ends
  it, and the part file it was writing stays (the chosen file is never half written).
* **CSV** goes through ``PlotPort.export_csv`` (the I/O thread formats and writes it, rule 16);
  ``PlotController.csv_request`` builds the request, so nothing here imports the controller.
* :func:`export_dialog`: a non-modal ``QFileDialog`` (``AcceptSave``, shown with ``open()``
  [M2:S8]) with the titles and filters of 4.6 and the native overwrite prompt;
  :func:`default_name`: ``{dataset}_{first series}.{ext}`` in ``[A-Za-z0-9._-]``.

pyqtgraph's exporters are never used: they leave parameter-tree QObjects in cyclic garbage and
took 160 s and 652 MB for a 50,000-point scatter SVG [PL24][PL28].

**Threads** (rule 25): the helper thread's target is the module-level :func:`_write_file`; it
creates no Python QObject (``QImage.save`` is a C++ call) and holds only a weak reference to the
export's ``_Bridge``, a ``QObject`` created on the UI thread and parented to the application,
through which it reports under ``_LOCK`` while ``_LIVE`` still holds the bridge (the pattern of
``runtime.py``). On the UI thread the bridge calls ``done`` and is deleted with
``deleteLater()``.

Thread: UI, except :func:`_write_file` (``tinyh5-export``).
"""

from __future__ import annotations

import contextlib
import itertools
import logging
import os
import re
import threading
import weakref
from collections.abc import Callable
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Final, Literal

import numpy as np
import shiboken6
from PySide6.QtCore import (
    QBuffer,
    QCoreApplication,
    QIODevice,
    QObject,
    QPoint,
    QRect,
    QSize,
    QStandardPaths,
    Qt,
    Signal,
)
from PySide6.QtGui import QImage, QPainter, QRegion
from PySide6.QtSvg import QSvgGenerator
from PySide6.QtWidgets import QFileDialog, QWidget

from tinyh5.services.plot_types import DensitySnapshot
from tinyh5.ui.errors import guarded

if TYPE_CHECKING:
    from tinyh5.ui.plot.view import PlotView

__all__ = [
    "DIALOG_FILTERS",
    "DIALOG_TITLES",
    "EXPORT_THREAD",
    "NAME_MAX",
    "PART_SUFFIX",
    "PNG_SCALE",
    "SVG_DENSITY_MAX_BINS",
    "SVG_SCATTER_MAX",
    "SvgScatterTooLarge",
    "default_name",
    "encode_png",
    "export_dialog",
    "merge_density",
    "render_png",
    "render_svg",
    "write_bytes",
]

log = logging.getLogger(__name__)

#: The PNG is the plot at this many device pixels per logical pixel [PL25].
PNG_SCALE: Final = 2
#: A scatter SVG draws at most this many points as vector circles [PL24] (1.3 #8).
SVG_SCATTER_MAX: Final = 10_000
#: A density SVG holds at most this many bins: about 30 ms of SVG rendering at 0.23 µs per bin
#: [CS4] (7 #25).
SVG_DENSITY_MAX_BINS: Final = 131_072
#: Name of the helper thread that encodes and writes an export.
EXPORT_THREAD: Final = "tinyh5-export"
#: Exports are written under ``<path>`` + this, then renamed (4.4.9).
PART_SUFFIX: Final = ".tinyh5-part"
#: Longest default file name, extension included.
NAME_MAX: Final = 120
#: Dialog titles (4.6).
DIALOG_TITLES: Final = {
    "png": "Export Plot as PNG",
    "svg": "Export Plot as SVG",
    "csv": "Export Plotted Data as CSV",
}
#: Dialog name filters (4.6).
DIALOG_FILTERS: Final = {
    "png": "PNG image, 2× (*.png)",
    "svg": "SVG image (*.svg)",
    "csv": "CSV of plotted points (*.csv)",
}

type ExportKind = Literal["png", "svg", "csv"]
type Done = Callable[[str | None], None]
#: Called on the UI thread before ``done(None)`` with the written file's size in bytes (the
#: export notice's "({size})", 4.6), measured on ``tinyh5-export``: rule 40 keeps the file
#: system off the UI thread.
type Sized = Callable[[int], None]

_UINT32_MAX: Final = int(np.iinfo(np.uint32).max)
#: ``QImage.save``'s format: PySide6's stub says bytes, but the binding accepts only a str (a
#: bytes value raises "called with wrong argument values").
_PNG_FORMAT: Final[Any] = "PNG"
_NAME_BAD: Final = re.compile(r"[^A-Za-z0-9._-]+")

#: Guards every report from a helper thread and every change of ``_LIVE``.
_LOCK: Final = threading.Lock()
#: Bridges a running export may still report through, by key: a strong reference held for the
#: helper thread, dropped only on the UI thread under ``_LOCK``.
_LIVE: dict[int, _Bridge] = {}
_KEYS: Final = itertools.count(1)


class SvgScatterTooLarge(Exception):
    """A scatter plot draws more than :data:`SVG_SCATTER_MAX` points: the panel shows the
    banner of 4.6 ("SVG export of a scatter plot is limited to 10,000 points …")."""

    def __init__(self, points: int) -> None:
        super().__init__(
            f"SVG export of a scatter plot is limited to {SVG_SCATTER_MAX:,} points "
            f"(this one has {points:,})."
        )
        self.points = points


# =============================================================================================
# rendering (UI thread)
# =============================================================================================
def _render_into(view: PlotView, painter: QPainter) -> None:
    """Render the plot (the view's viewport: the scene with the axes, legend and colour bar;
    no child widget such as the panel's chip) into ``painter``."""
    viewport = view.viewport()
    viewport.render(painter, QPoint(0, 0), QRegion(), QWidget.RenderFlag.DrawWindowBackground)


def render_png(view: PlotView) -> QImage:
    """UI: the plot at :data:`PNG_SCALE` × its logical size (a 1200 × 800 plot gives 2400 ×
    1600 pixels), antialiased, on the plot's background colour (4.3-5.1 ms [PL25])."""
    viewport = view.viewport()
    w, h = max(1, viewport.width()), max(1, viewport.height())
    image = QImage(w * PNG_SCALE, h * PNG_SCALE, QImage.Format.Format_ARGB32_Premultiplied)
    image.setDevicePixelRatio(float(PNG_SCALE))
    image.fill(view.backgroundBrush().color())
    painter = QPainter(image)
    try:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
        with view.export_mode(antialias=True, vector=False):
            _render_into(view, painter)
    finally:
        painter.end()
    return image


def merge_density(snap: DensitySnapshot, max_bins: int) -> tuple[DensitySnapshot, int]:
    """``snap`` with its bins merged 2 × 2 (exact count sums, saturating at the uint32 maximum
    as the snapshot does) until at most ``max_bins`` remain, and the merge factor (1: none, 2:
    2 × 2, 4: 4 × 4, …). An odd count of rows or columns is padded with an empty bin, so the
    merged grid reaches one source bin beyond the range there (its ranges are widened to
    match; the padding holds no rows)."""
    if max_bins < 1:
        raise ValueError(f"max_bins is at least 1, not {max_bins}")
    counts = np.asarray(snap.counts)
    ny, nx = counts.shape
    if ny * nx <= max_bins:
        return snap, 1
    (x0, x1), (y0, y1) = snap.x_range, snap.y_range
    wx = (x1 - x0) / nx if nx else 0.0
    wy = (y1 - y0) / ny if ny else 0.0
    grid = counts.astype(np.uint64)
    factor = 1
    while grid.shape[0] * grid.shape[1] > max_bins and (grid.shape[0] > 1 or grid.shape[1] > 1):
        gy, gx = grid.shape
        py, px = gy % 2, gx % 2
        if py or px:
            grid = np.pad(grid, ((0, py), (0, px)))
        gy, gx = grid.shape
        grid = grid.reshape(gy // 2, 2, gx // 2, 2).sum(axis=(1, 3), dtype=np.uint64)
        factor *= 2
    merged = np.minimum(grid, _UINT32_MAX).astype(np.uint32)
    my, mx = merged.shape
    x_range = (x0, x0 + wx * mx * factor) if mx * factor != nx else (x0, x1)
    y_range = (y0, y0 + wy * my * factor) if my * factor != ny else (y0, y1)
    return replace(snap, counts=merged, x_range=x_range, y_range=y_range), factor


def render_svg(view: PlotView) -> tuple[bytes, int]:
    """UI: the plot as SVG (``QSvgGenerator`` into memory) and the density merge factor (1 when
    no density grid was merged). Scatter points are vector circles; more than
    :data:`SVG_SCATTER_MAX` of them raise :class:`SvgScatterTooLarge`. A density grid is drawn
    merged 2 × 2 until at most :data:`SVG_DENSITY_MAX_BINS` bins remain."""
    points = view.scatter_points()
    if points > SVG_SCATTER_MAX:
        raise SvgScatterTooLarge(points)
    density = view.density_snapshot()
    merged: DensitySnapshot | None = None
    factor = 1
    if density is not None:
        candidate, factor = merge_density(density, SVG_DENSITY_MAX_BINS)
        merged = candidate if factor > 1 else None
    viewport = view.viewport()
    w, h = max(1, viewport.width()), max(1, viewport.height())
    buffer = QBuffer()
    buffer.open(QIODevice.OpenModeFlag.WriteOnly)
    try:
        generator = QSvgGenerator()
        generator.setOutputDevice(buffer)
        generator.setSize(QSize(w, h))
        generator.setViewBox(QRect(0, 0, w, h))
        generator.setTitle(view.accessibleName())
        generator.setDescription(view.accessibleDescription())
        painter = QPainter(generator)
        try:
            with view.export_mode(antialias=False, vector=True, density=merged):
                _render_into(view, painter)
        finally:
            painter.end()
        data = bytes(buffer.data().data())
    finally:
        buffer.close()
    return data, factor


# =============================================================================================
# writing (tinyh5-export)
# =============================================================================================
class _Bridge(QObject):
    """Carries one export's outcome to the UI thread (a child of the application)."""

    finished = Signal(object)  # None, or the error text
    sized = Signal(object)  # the written file's size in bytes (before ``finished``)

    def __init__(self, key: int, done: Done, sized: Sized | None = None) -> None:
        super().__init__(QCoreApplication.instance())
        self._key = key
        self._done: Done | None = done
        self._sized: Sized | None = sized
        self.sized.connect(self._on_sized, Qt.ConnectionType.QueuedConnection)
        self.finished.connect(self._on_finished, Qt.ConnectionType.QueuedConnection)

    @guarded
    def _on_sized(self, nbytes: object) -> None:
        sized = self._sized
        if sized is not None and isinstance(nbytes, int):
            sized(nbytes)

    @guarded
    def _on_finished(self, error: object) -> None:
        with _LOCK:
            _LIVE.pop(self._key, None)
        done, self._done = self._done, None
        self._sized = None
        self.deleteLater()
        if done is not None:
            done(None if error is None else str(error))


def _error_text(exc: OSError) -> str:
    return exc.strerror or str(exc)


def _discard(path: str) -> None:
    with contextlib.suppress(OSError):
        os.unlink(path)


def _write_file(
    key: int,
    bridge_ref: weakref.ref[_Bridge],
    path: str,
    image: QImage | None,
    data: bytes | None,
) -> None:
    """``tinyh5-export``: write ``image`` (as PNG) or ``data`` to ``path + PART_SUFFIX``, then
    ``os.replace`` it onto ``path``; report None or the error text through the bridge.

    Creates no Python QObject and touches no widget. The bridge is dereferenced only under
    ``_LOCK`` while ``_LIVE`` holds it, so this thread never drops its last reference."""
    part = path + PART_SUFFIX
    error: str | None = None
    nbytes: int | None = None
    try:
        if image is not None:
            with open(part, "wb"):  # an OSError (folder gone, no permission) has a strerror
                pass
            if not image.save(part, _PNG_FORMAT):  # explicit format: the suffix names none [CR3]
                error = "The image could not be encoded as PNG"
        else:
            with open(part, "wb") as out:
                out.write(data or b"")
        if error is None:
            os.replace(part, path)
            with contextlib.suppress(OSError):
                nbytes = os.path.getsize(path)
    except OSError as exc:
        error = _error_text(exc)
    except Exception as exc:  # never silent: the panel shows the export banner
        error = str(exc) or type(exc).__name__
    if error is not None:
        _discard(part)
    with _LOCK:
        if key not in _LIVE:
            return
        bridge = bridge_ref()
        try:
            if bridge is not None and shiboken6.isValid(bridge):
                if error is None and nbytes is not None:
                    bridge.sized.emit(nbytes)
                bridge.finished.emit(error)
        finally:
            del bridge


def _start(
    path: str, done: Done, *, image: QImage | None, data: bytes | None, sized: Sized | None
) -> None:
    key = next(_KEYS)
    bridge = _Bridge(key, done, sized)
    with _LOCK:
        _LIVE[key] = bridge
    thread = threading.Thread(
        target=_write_file,
        args=(key, weakref.ref(bridge), os.fspath(path), image, data),
        name=EXPORT_THREAD,
        daemon=True,
    )
    thread.start()


def encode_png(image: QImage, path: str, done: Done, *, sized: Sized | None = None) -> None:
    """UI: start ``tinyh5-export`` to encode ``image`` as PNG into ``path`` (through
    ``path + ".tinyh5-part"`` and ``os.replace``); ``done(None)`` or ``done(error text)`` runs on
    the UI thread afterwards. ``sized`` (an addition) receives the written file's size in bytes
    just before ``done(None)``."""
    _start(path, done, image=QImage(image), data=None, sized=sized)


def write_bytes(data: bytes, path: str, done: Done, *, sized: Sized | None = None) -> None:
    """UI: start ``tinyh5-export`` to write ``data`` (an SVG) into ``path`` (through the part
    file and ``os.replace``); ``done`` and ``sized`` as :func:`encode_png`."""
    _start(path, done, image=None, data=bytes(data), sized=sized)


# =============================================================================================
# dialogs and names (UI thread)
# =============================================================================================
def export_dialog(
    parent: QWidget,
    kind: ExportKind,
    directory: str,
    name: str,
    on_chosen: Callable[[str], None],
) -> QFileDialog:
    """UI: a non-modal save dialog for ``kind`` (title, filter and suffix of 4.6), opened in
    ``directory`` (the ``plot/export_dir`` setting; empty: the Documents folder) with ``name``
    proposed. ``on_chosen(path)`` runs when a file is chosen; the dialog deletes itself when
    it closes. It is shown with ``open()`` [M2:S8]; the native overwrite prompt stays on."""
    if kind not in DIALOG_TITLES:
        raise ValueError(f"unknown export kind {kind!r}")
    folder = directory or QStandardPaths.writableLocation(
        QStandardPaths.StandardLocation.DocumentsLocation
    )
    dialog = QFileDialog(parent, DIALOG_TITLES[kind])
    dialog.setObjectName(f"plotExport{kind.upper()}")
    dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
    dialog.setAcceptMode(QFileDialog.AcceptMode.AcceptSave)
    dialog.setFileMode(QFileDialog.FileMode.AnyFile)
    dialog.setNameFilter(DIALOG_FILTERS[kind])
    dialog.setDefaultSuffix(kind)
    if folder:
        dialog.setDirectory(folder)
    dialog.selectFile(name)
    dialog.fileSelected.connect(on_chosen)
    dialog.open()
    return dialog


def default_name(dataset: str, first_series: str, ext: str) -> str:
    """``{dataset}_{first series}.{ext}`` (4.6) in ``[A-Za-z0-9._-]``, at most
    :data:`NAME_MAX` characters: ``dataset`` is a dataset path or name (its last component is
    used), runs of other characters become one ``_``, and a leading dot is dropped so the file
    is never hidden. An empty result is ``plot``."""
    suffix = _NAME_BAD.sub("", ext.lstrip(".")) or "dat"
    base = dataset.rstrip("/").rsplit("/", 1)[-1]
    parts = [p for p in (base, first_series) if p]
    stem = _NAME_BAD.sub("_", "_".join(parts)).strip("._-") or "plot"
    room = NAME_MAX - len(suffix) - 1
    stem = stem[: max(1, room)].rstrip("._-") or "plot"
    return f"{stem}.{suffix}"
