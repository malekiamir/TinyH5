"""``ImageControls``: the Image tab's side panel (Milestone 5a contract 4.4.3, 5.1, 5.4).

Top to bottom: **Colormap** (Viridis, Magma, Gray, Blue–White–Red), **Contrast** (Auto (1–99 %),
Min to Max, Visible Area, Custom) with the **Low** and **High** fields, **Color Bar**,
**Complex Part** (complex images only: Magnitude, Phase, Real Part, Imaginary Part) and M3's
:class:`~tinyh5.ui.grid.slicebar.SliceBar` for stacks (step, play, typed index, dimension
pickers). No pyqtgraph (rule 48).

The controls only report what the user chose; the panel applies it to the controller and shows
the result back with :meth:`ImageControls.set_values` and :meth:`set_level_texts`. Typing in Low
or High (Return, or leaving the field) chooses Custom with both texts; a refusal ("Low must be
below High.") is shown under the fields by :meth:`set_error`. Colour images are drawn as stored:
the colormap, contrast and color bar controls are disabled with the tooltip "Colour images are
shown as stored." (5.1).

Signals (4.4.3): ``colormapChosen(str)``, ``contrastChosen((mode, (low, high) | None))`` (the
typed texts only when Low or High was edited; Custom chosen from the list keeps the levels),
``colorbarToggled(bool)``, ``partChosen(Selector)``, ``indexChanged(tuple)`` (each slice the
slice bar's throttle emits). Addition: ``dimsChanged((row_dim, col_dim))`` when the slice bar's
dimension pickers choose another plane.

Accessible names (5.4): "Colormap", "Contrast", "Low", "High", "Color bar", "Complex part"; the
slice bar keeps its own. Focus order: colormap, contrast, Low, High, color bar, part, the slice
bar. Thread: UI.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final, cast

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QPalette
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFormLayout,
    QLabel,
    QLineEdit,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from tinyh5.core.decimate import Selector
from tinyh5.services.gridgeom import SliceSpec
from tinyh5.ui.errors import guarded
from tinyh5.ui.grid.slicebar import SliceBar
from tinyh5.ui.image.model import (
    COLORMAP_NAMES,
    COLORMAP_TEXTS,
    CONTRAST_MODES,
    CONTRAST_TEXTS,
    ColormapName,
    ContrastMode,
)
from tinyh5.ui.plot.picker import PART_TEXTS
from tinyh5.ui.theme.manager import ThemeManager
from tinyh5.ui.theme.tokens import Space
from tinyh5.ui.widgets.focus import chain_after

__all__ = [
    "COLOUR_TOOLTIP",
    "ImageControls",
]

#: The tooltip of the controls a colour image disables (5.1).
COLOUR_TOOLTIP: Final = "Colour images are shown as stored."


class ImageControls(QWidget):
    """The Image tab's side panel (module notes; objectName ``imageControls``). Thread: UI."""

    colormapChosen = Signal(str)  # noqa: N815  ColormapName
    contrastChosen = Signal(object)  # noqa: N815  (ContrastMode, (low, high) | None)
    colorbarToggled = Signal(bool)  # noqa: N815
    partChosen = Signal(object)  # noqa: N815  Selector
    indexChanged = Signal(object)  # noqa: N815  tuple, through the slice bar's throttle
    dimsChanged = Signal(object)  # noqa: N815  (row_dim, col_dim)

    def __init__(self, theme: ThemeManager, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("imageControls")
        self.setAccessibleName("Image controls")
        self._theme = theme
        self._rgb = False
        self._dims: tuple[int, int] | None = None  #: the plane's (row, column) dimensions
        self.slice_bar: SliceBar | None = None

        self.colormap = QComboBox(self)
        self.colormap.setObjectName("imageColormap")
        self.colormap.setAccessibleName("Colormap")
        for name in COLORMAP_NAMES:
            self.colormap.addItem(COLORMAP_TEXTS[name], name)
        self.contrast = QComboBox(self)
        self.contrast.setObjectName("imageContrast")
        self.contrast.setAccessibleName("Contrast")
        for mode in CONTRAST_MODES:
            self.contrast.addItem(CONTRAST_TEXTS[mode], mode)
        self.low = QLineEdit(self)
        self.low.setObjectName("imageLow")
        self.low.setAccessibleName("Low")
        self.high = QLineEdit(self)
        self.high.setObjectName("imageHigh")
        self.high.setAccessibleName("High")
        self.error = QLabel(self)
        self.error.setObjectName("imageContrastError")
        self.error.setWordWrap(True)
        self.error.setTextFormat(Qt.TextFormat.PlainText)
        self.error.setForegroundRole(QPalette.ColorRole.PlaceholderText)
        self.error.hide()
        self.colorbar = QCheckBox("Color Bar", self)
        self.colorbar.setObjectName("imageColorbar")
        self.colorbar.setAccessibleName("Color bar")
        self.part = QComboBox(self)
        self.part.setObjectName("imagePart")
        self.part.setAccessibleName("Complex part")
        for selector, text in PART_TEXTS:
            self.part.addItem(text, selector.value)
        self._part_label = QLabel("Complex Part", self)
        self._part_label.setBuddy(self.part)

        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.setSpacing(Space.S1)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        self._labels: list[QLabel] = []
        for text, field in (
            ("Colormap", self.colormap),
            ("Contrast", self.contrast),
            ("Low", self.low),
            ("High", self.high),
        ):
            label = QLabel(text, self)
            label.setBuddy(field)
            self._labels.append(label)
            form.addRow(label, field)
        form.addRow(self.error)
        form.addRow(self.colorbar)
        form.addRow(self._part_label, self.part)
        self._form = form
        self._slice_host = QWidget(self)
        self._slice_host.setObjectName("imageSliceHost")
        self._slice_layout = QVBoxLayout(self._slice_host)
        self._slice_layout.setContentsMargins(0, 0, 0, 0)
        self._slice_layout.setSpacing(0)
        self._slice_host.hide()

        layout = QVBoxLayout(self)
        layout.setContentsMargins(Space.S1, Space.S1, Space.S1, Space.S1)
        layout.setSpacing(Space.S1)
        layout.addLayout(form)
        layout.addWidget(self._slice_host)
        layout.addStretch(1)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)
        self.set_complex(False)

        self.colormap.activated.connect(self._on_colormap)
        self.contrast.activated.connect(self._on_contrast)
        self.low.editingFinished.connect(self._on_levels_typed)
        self.high.editingFinished.connect(self._on_levels_typed)
        self.colorbar.clicked.connect(self._on_colorbar)
        self.part.activated.connect(self._on_part)
        self._chain()

    # =========================================================================== state shown
    def set_values(
        self, colormap: ColormapName, contrast: ContrastMode, colorbar: bool, part: Selector
    ) -> None:
        """Show the image's choices (no signal)."""
        _select(self.colormap, colormap)
        _select(self.contrast, contrast)
        self.colorbar.setChecked(bool(colorbar))
        _select(self.part, Selector(part).value)

    def set_level_texts(self, low: str, high: str) -> None:
        """Show the levels in the Low and High fields (a field being edited keeps its text)."""
        for field, text in ((self.low, low), (self.high, high)):
            if field.hasFocus() and field.isModified():
                continue
            if field.text() != text:
                field.setText(text)
            field.setModified(False)

    def set_error(self, text: str | None) -> None:
        """Show (or clear) the refusal of typed levels ("Low must be below High.")."""
        self.error.setText(text or "")
        self.error.setVisible(bool(text))

    def set_rgb(self, on: bool) -> None:
        """A colour image: colormap, contrast, Low, High and the color bar are disabled with the
        tooltip of 5.1."""
        self._rgb = bool(on)
        tip = COLOUR_TOOLTIP if on else ""
        for widget in (self.colormap, self.contrast, self.low, self.high, self.colorbar):
            widget.setEnabled(not on)
            widget.setToolTip(tip)
        for label in self._labels:
            label.setEnabled(not on)
            label.setToolTip(tip)
        if on:
            self.set_error(None)

    def set_complex(self, on: bool) -> None:
        """Show the Complex Part control (complex images only)."""
        self._form.setRowVisible(self.part, bool(on))

    def set_slices(self, spec: SliceSpec | None, labels: Sequence[str] = ()) -> None:
        """The slice bar of a stack (``spec`` of the image's shape, plane and index; ``labels``
        one per dimension), or none."""
        old, self.slice_bar = self.slice_bar, None
        if old is not None:
            self._slice_layout.removeWidget(old)
            old.hide()
            old.deleteLater()
        if spec is None or not spec.sliders:
            self._slice_host.hide()
            self._chain()
            return
        bar = SliceBar(spec, labels, self._theme, compound=False, parent=self._slice_host)
        self._dims = None if spec.col_dim is None else (spec.row_dim, spec.col_dim)
        bar.specChanged.connect(self._on_spec)
        self._slice_layout.addWidget(bar)
        self.slice_bar = bar
        self._slice_host.show()
        self._chain()

    def show_spec(self, spec: SliceSpec) -> None:
        """Show ``spec`` on the slice bar without emitting it."""
        bar = self.slice_bar
        if bar is not None and bar.spec.shape == spec.shape:
            bar.set_spec(spec)

    def slice_shown(self) -> None:
        """The plane the slice bar asked for is drawn (its throttle and Play go on)."""
        if self.slice_bar is not None:
            self.slice_bar.slice_shown()

    def tab_order(self) -> list[QWidget]:
        """The focusable controls in focus order (5.4)."""
        out: list[QWidget] = [self.colormap, self.contrast, self.low, self.high, self.colorbar]
        if self.part.isVisibleTo(self) or not self.part.isHidden():
            out.append(self.part)
        if self.slice_bar is not None:
            out.extend(self.slice_bar.tab_order())
        return out

    # =========================================================================== internals
    def _chain(self) -> None:
        order = self.tab_order()
        if len(order) > 1:
            chain_after(order[0], order[1:])

    @guarded
    def _on_colormap(self, index: int) -> None:
        name = self.colormap.itemData(index)
        if isinstance(name, str):
            self.colormapChosen.emit(name)

    @guarded
    def _on_contrast(self, index: int) -> None:
        mode = self.contrast.itemData(index)
        if not isinstance(mode, str):
            return
        # Custom from the list keeps the levels shown (their texts may be formatted times or
        # use separators); typed Low and High come through _on_levels_typed
        self.contrastChosen.emit((cast("ContrastMode", mode), None))

    @guarded
    def _on_levels_typed(self) -> None:
        if not (self.low.isModified() or self.high.isModified()):
            return
        self.low.setModified(False)
        self.high.setModified(False)
        _select(self.contrast, "custom")
        self.contrastChosen.emit(("custom", (self.low.text(), self.high.text())))

    @guarded
    def _on_colorbar(self, _checked: bool = False) -> None:
        self.colorbarToggled.emit(self.colorbar.isChecked())

    @guarded
    def _on_part(self, index: int) -> None:
        value = self.part.itemData(index)
        if isinstance(value, str):
            self.partChosen.emit(Selector(value))

    @guarded
    def _on_spec(self, spec: object) -> None:
        if not isinstance(spec, SliceSpec) or self.slice_bar is None or spec.col_dim is None:
            return
        dims = (spec.row_dim, spec.col_dim)
        if self._dims is not None and dims != self._dims:
            self._dims = dims
            self.dimsChanged.emit(dims)
            return
        self._dims = dims
        self.indexChanged.emit(spec.index)


def _select(combo: QComboBox, data: str) -> None:
    index = combo.findData(data)
    if index >= 0 and index != combo.currentIndex():
        combo.blockSignals(True)
        try:
            combo.setCurrentIndex(index)
        finally:
            combo.blockSignals(False)
