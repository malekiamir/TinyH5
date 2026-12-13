"""``ui/image/colormaps.py``: the four lookup tables (Milestone 5a contract 4.4.1, 8.2, rule 48).

* Every table is ``(256, 4)`` ``uint8``: slot 0 (``NAN_INDEX``) fully transparent, slots
  1..255 opaque; cached and read-only.
* The embedded Viridis, Magma and ``CET-D1A`` tables equal pyqtgraph 0.14.0's
  ``colormap.get(name).getLookupTable(nPts=255)`` (this test imports pyqtgraph; the module
  does not); Gray is the arithmetic ramp ``round(255 * k / 254)``.
* Building the tables reads no file (``open`` spied) and importing the module in a fresh
  interpreter loads no pyqtgraph.
"""

from __future__ import annotations

import builtins
import io
import os
import pathlib
import subprocess
import sys
from typing import Any

import numpy as np
import pytest

from tests.ui.plotdriver import REPO
from tinyh5.core.imaging import NAN_INDEX
from tinyh5.ui.image import colormaps
from tinyh5.ui.image.colormaps import LUT_SIZE, TABLE_ENTRIES, lut, table_bytes
from tinyh5.ui.image.model import COLORMAP_NAMES

PG_NAMES = {"viridis": "viridis", "magma": "magma", "diverging": "CET-D1A"}


def test_every_table_has_a_transparent_nan_slot_and_255_opaque_colours() -> None:
    assert (LUT_SIZE, TABLE_ENTRIES, NAN_INDEX) == (256, 255, 0)
    for name in COLORMAP_NAMES:
        table = lut(name)
        assert table.shape == (256, 4), name
        assert table.dtype == np.uint8, name
        assert table[NAN_INDEX].tolist() == [0, 0, 0, 0], name
        assert (table[1:, 3] == 255).all(), name
        assert not table.flags.writeable, name
        assert lut(name) is table, name  # cached
        with pytest.raises(ValueError, match="read-only"):
            table[1, 0] = 7


def test_embedded_tables_equal_pyqtgraph_0_14_0() -> None:
    import pyqtgraph as pg

    assert pg.__version__ == "0.14.0"
    for name, pg_name in PG_NAMES.items():
        expected = pg.colormap.get(pg_name).getLookupTable(nPts=255)
        assert expected.shape == (255, 3)
        assert expected.dtype == np.uint8
        table = lut(name)
        assert np.array_equal(table[1:, :3], expected), name
        assert table_bytes(name) == expected.tobytes(), name  # type: ignore[arg-type]
    diverging = lut("diverging")  # IM2's CET-D1A stops: blue, a light middle, red
    assert diverging[1, :3].tolist() == [23, 41, 114]
    assert diverging[128, :3].tolist() == [238, 227, 232]
    assert diverging[255, :3].tolist() == [102, 7, 2]


def test_gray_is_an_arithmetic_black_to_white_ramp() -> None:
    table = lut("gray")
    k = np.arange(255)
    expected = np.array([round(255 * v / 254) for v in k.tolist()], dtype=np.uint8)
    assert np.array_equal(table[1:, 0], expected)
    assert np.array_equal(table[1:, 0], table[1:, 1])
    assert np.array_equal(table[1:, 1], table[1:, 2])
    assert table[1, :3].tolist() == [0, 0, 0]
    assert table[255, :3].tolist() == [255, 255, 255]
    assert (np.diff(table[1:, 0].astype(np.int16)) >= 1).all()  # strictly increasing
    assert table_bytes("gray") is None


def test_unknown_names_are_refused() -> None:
    with pytest.raises(ValueError, match="unknown colormap"):
        lut("jet")
    with pytest.raises(ValueError, match="unknown colormap"):
        table_bytes("CET-D1A")  # type: ignore[arg-type]


def test_building_the_tables_reads_no_file(monkeypatch: pytest.MonkeyPatch) -> None:
    opened: list[object] = []

    def recording(real: Any) -> Any:
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            opened.append(args[0] if args else None)
            return real(*args, **kwargs)

        return wrapper

    monkeypatch.setattr(builtins, "open", recording(builtins.open))
    monkeypatch.setattr(io, "open", recording(io.open))
    monkeypatch.setattr(os, "open", recording(os.open))
    monkeypatch.setattr(pathlib.Path, "open", recording(pathlib.Path.open))
    colormaps.lut.cache_clear()
    try:
        tables = [lut(name) for name in COLORMAP_NAMES]
        assert opened == []
        with open(__file__, "rb"):  # the spy itself sees a read
            pass
    finally:
        monkeypatch.undo()
        colormaps.lut.cache_clear()
    assert opened == [__file__]
    assert len(tables) == 4


def test_importing_the_module_loads_no_pyqtgraph() -> None:
    code = (
        "import sys\n"
        "from tinyh5.ui.image import colormaps\n"
        "colormaps.lut('viridis'); colormaps.lut('diverging')\n"
        "print(sorted(m for m in sys.modules if m.split('.')[0] == 'pyqtgraph'))\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.strip() == "[]"
