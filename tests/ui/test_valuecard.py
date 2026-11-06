"""The value card of scalar datasets (M3 contract 4.5.3, 4.6, 8.2): zoo's ``scalar_f8``,
``scalar_str`` and ``scalar_compound`` (one row per field; ``copy_text`` one ``name<TAB>value``
line per field), Show Full Value for cut values, the accessible name, styles, references and
number formats. Tiles come from ``FakeGrid``, built as ``grid_jobs`` builds them."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QGuiApplication, QPalette
from pytestqt.qtbot import QtBot

from tests.fakes.grid import FakeGrid
from tests.ui.conftest import IconsTheme
from tinyh5.core.budget import READ_SCRATCH, MemoryBudget
from tinyh5.core.util import MiB
from tinyh5.services.cells import CELL_CHARS, F_TRUNC, LINK, SPECIAL, STYLE_MASK, NumberFormat
from tinyh5.services.grid_types import GridOpened, GridTile, TileRequest
from tinyh5.services.requests import Priority
from tinyh5.ui.grid.valuecard import FIELD_ROWS_MAX, SHOW_FULL_VALUE, ValueCard
from tinyh5.ui.theme.fonts import fallback_data_font

pytestmark = pytest.mark.gui

VIEW = ("grid", 0)
ZOO = 1
TMP = 2
LONG = "long text: " + "0123456789" * 1_000  # 10,011 characters, clipped at 4,096 bytes
WIDE_FIELDS = 600


@dataclass
class Scalar:
    opened: GridOpened
    tile: GridTile


class Source:
    """Scalar tiles read by a synchronous ``FakeGrid``."""

    def __init__(self, grid: FakeGrid) -> None:
        self.grid = grid
        self._opened: list[GridOpened] = []
        self._tiles: list[GridTile] = []
        grid.opened.connect(self._opened.append)
        grid.tilesReady.connect(lambda t: self._tiles.extend(t.tiles))

    def scalar(self, file_id: int, path: str) -> Scalar:
        self.grid.open(VIEW, file_id, path)
        opened = self._opened[-1]
        geometry = opened.geometry
        assert geometry.kind == "scalar"
        keys = geometry.tiles((0, 1), (0, geometry.ncols), opened.spec)
        request = TileRequest(VIEW, opened.gen, file_id, path, opened.spec, geometry, tuple(keys))
        self.grid.request_tiles(request, priority=Priority.VISIBLE, key=("grid-vis", 0))
        (tile,) = self._tiles[-1:]
        assert tile.kind == "scalar"
        return Scalar(opened, tile)


def _make_tmp(path: Path) -> None:
    rec = np.dtype([("a", "<i4"), ("note", h5py.string_dtype("utf-8")), ("p", "<f8")])
    with h5py.File(path, "w") as f:
        f.create_dataset("long_str", data=np.array(LONG, dtype=h5py.string_dtype("utf-8")))
        f.create_dataset("rec_long", data=np.array((1, LONG, 0.5), dtype=rec))
        f.create_dataset("rec_tab", data=np.array((2, "a\tb", 1.5), dtype=rec))
        f.create_dataset("nan", data=np.array(np.nan, "<f8"))
        f.create_dataset("target", data=np.arange(3))
        f.create_dataset("ref", data=f["target"].ref, dtype=h5py.ref_dtype)
        # an array-typed scalar (h5py's high-level API would turn the array into dimensions)
        tid = h5py.h5t.array_create(h5py.h5t.NATIVE_DOUBLE, (3,))
        dsid = h5py.h5d.create(f.id, b"arr", tid, h5py.h5s.create(h5py.h5s.SCALAR))
        dsid.write(h5py.h5s.ALL, h5py.h5s.ALL, np.array([1.5, 2.5, 3.5]), mtype=tid)
        wide = np.dtype([(f"f{i:03d}", "<i1") for i in range(WIDE_FIELDS)])
        f.create_dataset("wide", data=np.zeros((), dtype=wide))


@pytest.fixture
def source(qtbot: QtBot, ci_fixture_path, tmp_path: Path) -> Iterator[Source]:
    budget = MemoryBudget(256 * MiB)
    grid = FakeGrid(budget, delay_ms=None)
    grid.add_file(ZOO, ci_fixture_path("zoo.h5"))
    tmp = tmp_path / "scalars ü.h5"
    _make_tmp(tmp)
    grid.add_file(TMP, tmp)
    out = Source(grid)
    yield out
    for tile in out._tiles:
        tile.release()
    grid.close()
    assert budget.used(READ_SCRATCH) == 0


@pytest.fixture
def card(qtbot: QtBot, icons_theme: IconsTheme) -> Iterator[ValueCard]:
    widget = ValueCard(icons_theme.theme, fallback_data_font())
    qtbot.addWidget(widget)
    widget.resize(700, 400)
    widget.show()
    qtbot.waitExposed(widget)
    yield widget
    widget.close()


def _show(card: ValueCard, scalar: Scalar, fmt: NumberFormat | None = None, **kw: object) -> None:
    name = scalar.opened.path.rsplit("/", 1)[-1]
    options: dict[str, object] = {"name": name}
    options.update(kw)
    card.set_value(scalar.opened.columns, scalar.tile, fmt or NumberFormat(), **options)  # type: ignore[arg-type]


def test_scalar_float(qtbot: QtBot, card: ValueCard, source: Source) -> None:
    _show(card, source.scalar(ZOO, "/shapes/scalar_f8"))
    assert card.objectName() == "valueCard"
    assert card.accessibleName() == "Value of scalar_f8"
    assert card.type_text() == "float64"
    assert card.texts() == [("", "2.718281828459045")]
    assert card.copy_text() == "2.718281828459045"
    assert card.truncated_columns() == ()
    assert card.full_button.isHidden()
    assert card.state.state() == "content"
    (label,) = card.value_labels()
    flags = label.textInteractionFlags()
    assert flags & Qt.TextInteractionFlag.TextSelectableByMouse
    assert flags & Qt.TextInteractionFlag.TextSelectableByKeyboard
    assert label.focusPolicy() & Qt.FocusPolicy.TabFocus
    assert label.font().family() == fallback_data_font().family()
    qtbot.mouseClick(card.copy_button, Qt.MouseButton.LeftButton)
    assert QGuiApplication.clipboard().text() == "2.718281828459045"


def test_number_format_changes_the_text_not_the_copy(card: ValueCard, source: Source) -> None:
    scalar = source.scalar(ZOO, "/shapes/scalar_f8")
    _show(card, scalar, NumberFormat(float_mode="scientific", float_decimals=3))
    assert card.texts() == [("", "2.718e+00")]
    assert card.copy_text() == "2.718281828459045"  # canonical full precision (5.1.1)
    _show(card, scalar, NumberFormat(float_mode="fixed", float_decimals=2))
    assert card.texts() == [("", "2.72")]


def test_scalar_string(card: ValueCard, source: Source) -> None:
    _show(card, source.scalar(ZOO, "/shapes/scalar_str"))
    assert card.accessibleName() == "Value of scalar_str"
    assert card.type_text() == "string (vlen, utf-8)"
    assert card.texts() == [("", "scalar string ✓")]
    assert card.copy_text() == "scalar string ✓"
    assert card.full_button.isHidden()


def test_scalar_compound_has_a_row_per_field(qtbot: QtBot, card: ValueCard, source: Source) -> None:
    _show(card, source.scalar(ZOO, "/shapes/scalar_compound"))
    assert card.accessibleName() == "Value of scalar_compound"
    assert card.type_text() == "compound (3 fields)"
    assert card.texts() == [("id", "7"), ("value", "2.5"), ("tag", "label")]
    assert card.copy_text() == "id\t7\nvalue\t2.5\ntag\tlabel"
    assert [label.accessibleName() for label in card.value_labels()] == [
        "id value",
        "value value",
        "tag value",
    ]
    assert card.full_button.isHidden()
    qtbot.mouseClick(card.copy_button, Qt.MouseButton.LeftButton)
    assert QGuiApplication.clipboard().text() == "id\t7\nvalue\t2.5\ntag\tlabel"


def test_show_full_value_for_a_cut_value(qtbot: QtBot, card: ValueCard, source: Source) -> None:
    scalar = source.scalar(TMP, "/long_str")
    assert scalar.tile.lengths  # the I/O-thread clip happened (3.4)
    _show(card, scalar)
    ((_, text),) = card.texts()
    assert len(text) == CELL_CHARS
    assert text == LONG[: CELL_CHARS - 1] + "…"
    assert card.styles()[0] & F_TRUNC
    assert card.truncated_columns() == (0,)
    assert card.full_button.isVisible()
    assert card.full_button.text() == SHOW_FULL_VALUE
    with qtbot.waitSignal(card.valueRequested, timeout=10_000):
        qtbot.mouseClick(card.full_button, Qt.MouseButton.LeftButton)
    assert card.requested_column() == 0
    # Copy has the part the tile holds (4,096 bytes) and says it is cut; the popover has it all
    assert card.copy_text() == LONG[:4096] + "…"


def test_show_full_value_per_compound_field(qtbot: QtBot, card: ValueCard, source: Source) -> None:
    _show(card, source.scalar(TMP, "/rec_long"))
    assert [name for name, _ in card.texts()] == ["a", "note", "p"]
    assert card.truncated_columns() == (1,)
    assert card.full_button.isHidden()  # compounds: a button in the field's row
    buttons = [b for b in card.findChildren(type(card.full_button)) if b.text() == SHOW_FULL_VALUE]
    row_button = next(b for b in buttons if b is not card.full_button)
    assert row_button.accessibleName() == "Show Full Value of note"
    with qtbot.waitSignal(card.valueRequested, timeout=10_000):
        qtbot.mouseClick(row_button, Qt.MouseButton.LeftButton)
    assert card.requested_column() == 1
    lines = card.copy_text().split("\n")
    assert lines[0] == "a\t1"
    assert lines[1] == "note\t" + LONG[:4096] + "…"
    assert lines[2] == "p\t0.5"


def test_compound_copy_quotes_tabs(card: ValueCard, source: Source) -> None:
    _show(card, source.scalar(TMP, "/rec_tab"))
    assert card.texts()[1] == ("note", "a\\tb")  # shown escaped
    assert card.copy_text() == 'a\t2\nnote\t"a\tb"\np\t1.5'


def test_special_values_are_styled_and_follow_the_theme(
    card: ValueCard, source: Source, icons_theme: IconsTheme
) -> None:
    _show(card, source.scalar(TMP, "/nan"))
    assert card.texts() == [("", "NaN")]
    assert card.styles()[0] & STYLE_MASK == SPECIAL
    (label,) = card.value_labels()
    assert label.font().italic()
    theme = icons_theme.theme
    assert label.palette().color(QPalette.ColorRole.WindowText).name() == (
        theme.tokens.secondary_text
    )
    theme.set_preference("dark")
    assert label.palette().color(QPalette.ColorRole.WindowText).name() == (
        theme.tokens.secondary_text
    )
    assert card.copy_text() == "nan"


def test_reference_scalar_with_and_without_paths(card: ValueCard, source: Source) -> None:
    scalar = source.scalar(TMP, "/ref")
    (refs,) = scalar.tile.refs.values()
    addr = refs[0].addr
    _show(card, scalar)  # no paths: the address, no link (degraded text)
    assert card.texts() == [("", f"→ dataset at address {addr}")]
    assert card.copy_text() == f"<dataset at address {addr}>"
    _show(card, scalar, paths={addr: "/target"})
    assert card.texts() == [("", "→ /target")]
    assert card.styles()[0] & STYLE_MASK == LINK
    assert card.value_labels()[0].font().underline()
    assert card.copy_text() == "/target"


def test_array_typed_scalar(card: ValueCard, source: Source) -> None:
    _show(card, source.scalar(TMP, "/arr"))
    assert card.type_text().startswith("float64")
    assert card.texts() == [("", "[1.5, 2.5, 3.5]")]
    assert card.copy_text() == "[1.5, 2.5, 3.5]"


def test_a_wide_compound_shows_its_first_fields_and_copies_all(
    card: ValueCard, source: Source
) -> None:
    _show(card, source.scalar(TMP, "/wide"))
    assert len(card.texts()) == FIELD_ROWS_MAX
    assert card.type_text() == f"compound ({WIDE_FIELDS} fields)"
    assert card._note.text() == (
        f"Showing the first {FIELD_ROWS_MAX} of {WIDE_FIELDS} fields. "
        "Copy Value copies all of them."
    )
    lines = card.copy_text().split("\n")
    assert len(lines) == WIDE_FIELDS
    assert lines[-1] == f"f{WIDE_FIELDS - 1:03d}\t0"


def test_loading_and_replacing(qtbot: QtBot, card: ValueCard, source: Source) -> None:
    card.set_loading(name="scalar_f8")
    assert card.accessibleName() == "Value of scalar_f8"
    assert card.copy_text() == ""
    assert not card.has_value()
    assert not card.copy_button.isEnabled()
    qtbot.waitUntil(lambda: card.state.state() == "loading", timeout=10_000)
    scalar = source.scalar(ZOO, "/shapes/scalar_compound")
    card.set_value(scalar.opened.columns, scalar.tile, NumberFormat())  # name kept
    assert card.accessibleName() == "Value of scalar_f8"
    assert card.state.state() == "content"
    assert card.copy_button.isEnabled()
    _show(card, source.scalar(ZOO, "/shapes/scalar_f8"))
    assert card.texts() == [("", "2.718281828459045")]  # the compound's rows are gone
    assert len(card.value_labels()) == 1
    assert card._grid.columnStretch(1) == 0  # the plain value takes the whole width
    card.set_loading()
    assert card.accessibleName() == "Value"
    with pytest.raises(ValueError, match="column specs"):
        card.set_value(scalar.opened.columns[:1], scalar.tile, NumberFormat())
