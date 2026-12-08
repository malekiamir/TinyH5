"""Settings over one INI file: typed round trips across processes, validation, corruption
(contract 4.13, 8.1) [S13][S14][S15]; the six Milestone 3 keys (M3 contract 4.2.12, 8.1.2);
the Plot tab and the eleven plot keys of Milestone 4 (M4 contract 4.2.8, 8.1.2); the Image tab
and the eleven image, statistics and export keys of Milestone 5a (M5a contract 4.6, 8.1.2); the
eight memory, cache-folder, prefetch, search and dialog keys of Milestone 5b (5b contract 4.6,
8.1.2): the validate-or-default matrix, the INI round trip, the setters' refusals, and the budget
bounds at memory ceilings of 1, 4, 8 and 64 GiB through ``services.preferences``; AppPaths."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, get_args

import numpy as np
import platformdirs
import pytest
from PySide6.QtCore import QByteArray, QSettings

from tests.conftest import absolute_path
from tinyh5.core import stats, sysmem
from tinyh5.core.util import GiB, MiB
from tinyh5.services import cells, preferences
from tinyh5.services import settings as settings_module
from tinyh5.services.paths import APP_DIR_ENV, AppPaths
from tinyh5.services.settings import (
    BELOW_SIZE_MAX,
    CACHE_CAP_MAX_BYTES,
    DEFAULT_BELOW_SIZES,
    DEFAULT_BUDGET_BYTES,
    DEFAULT_CACHE_CAP_BYTES,
    DEFAULT_CACHE_DIR,
    DEFAULT_DATA_BELOW,
    DEFAULT_DATASET_TAB,
    DEFAULT_DENSITY_THRESHOLD,
    DEFAULT_EXPORT_FORMAT,
    DEFAULT_EXPORT_HEADER,
    DEFAULT_EXPORT_ROW_NUMBERS,
    DEFAULT_FLOAT_DECIMALS,
    DEFAULT_FLOAT_FORMAT,
    DEFAULT_HIST_BINS,
    DEFAULT_HIST_LOG_Y,
    DEFAULT_IMAGE_COLORBAR,
    DEFAULT_IMAGE_COLORMAP,
    DEFAULT_IMAGE_CONTRAST,
    DEFAULT_IMAGE_CONTROLS,
    DEFAULT_INT_FORMAT,
    DEFAULT_LAST_WIDTHS,
    DEFAULT_PIN_INDEX,
    DEFAULT_PLOT_GRID_LINES,
    DEFAULT_PLOT_LEGEND,
    DEFAULT_PREFETCH_SCREENS,
    DEFAULT_SEARCH_ATTR_NAMES,
    DEFAULT_SEARCH_ATTR_VALUES,
    DEFAULT_SEARCH_SHOWN,
    DEFAULT_SEARCH_SIZES,
    DEFAULT_SERIES_PANEL,
    DEFAULT_SETTINGS_PAGE,
    DEFAULT_STATS_PANE,
    DEFAULT_STATS_SIZES,
    DEFAULT_THOUSANDS_SEPARATOR,
    DENSITY_THRESHOLD_MAX,
    DENSITY_THRESHOLD_MIN,
    FLOAT_DECIMALS_MAX,
    HIST_BIN_CHOICES,
    IMAGE_CONTROLS_WIDTH_MAX,
    IMAGE_CONTROLS_WIDTH_MIN,
    SERIES_PANEL_WIDTH_MAX,
    SERIES_PANEL_WIDTH_MIN,
    SETTINGS_VERSION,
    DatasetTab,
    ExportFileFormat,
    ImageColormap,
    ImageContrast,
    Settings,
    SettingsPage,
    snap_hist_bins,
)

RECENT = [
    "/data/données é 数据/run 1.h5",
    "/data/a, b; c # d.h5",
    "C:\\Users\\Ünïcode\\semi;colon,comma#hash.h5",
    "/data/plain.h5",
]

#: Reads every accessor in a fresh interpreter (as a restarted app does) and prints JSON.
_READER = """
import json, sys
from pathlib import Path
from tinyh5.services.settings import Settings

s = Settings(Path(sys.argv[1]))
def b(v):
    return None if v is None else bytes(v.data()).hex()
print(json.dumps({
    "status_ok": s.status_ok(),
    "geometry": b(s.geometry()),
    "window_state": b(s.window_state()),
    "splitter_main": b(s.splitter("main")),
    "sidebar": s.panel_visible("sidebar"),
    "inspector": s.panel_visible("inspector"),
    "last_widths": list(s.last_widths()),
    "recent": s.recent(),
    "theme": s.theme(),
    "columns": s.tree_column_widths(),
    "float_format": s.float_format(),
    "float_decimals": s.float_decimals(),
    "int_format": s.int_format(),
    "thousands_separator": s.thousands_separator(),
    "pin_index": s.pin_index(),
    "dataset_tab": s.dataset_tab(),
    "density_threshold": s.density_threshold(),
    "hist_bins": s.hist_bins(),
    "hist_log_y": s.hist_log_y(),
    "plot_grid_lines": s.plot_grid_lines(),
    "plot_legend": s.plot_legend(),
    "data_below": s.data_below(),
    "export_dir": s.export_dir(),
    "cache_cap_bytes": s.cache_cap_bytes(),
    "series_panel": list(s.series_panel()),
    "below_sizes": list(s.below_sizes()),
    "image_colormap": s.image_colormap(),
    "image_contrast": s.image_contrast(),
    "image_colorbar": s.image_colorbar(),
    "image_controls": list(s.image_controls()),
    "stats_pane": s.stats_pane(),
    "stats_sizes": list(s.stats_sizes()),
    "data_export_dir": s.data_export_dir(),
    "export_format": s.export_format(),
    "export_row_numbers": s.export_row_numbers(),
    "export_header": s.export_header(),
    "budget_bytes": s.budget_bytes(),
    "cache_dir": s.cache_dir(),
    "prefetch_screens": s.prefetch_screens(),
    "search_attr_names": s.search_attr_names(),
    "search_attr_values": s.search_attr_values(),
    "search_sizes": list(s.search_sizes()),
    "search_shown": s.search_shown(),
    "settings_page": s.settings_page(),
}))
"""

DEFAULTS: dict[str, Any] = {
    "status_ok": True,
    "geometry": None,
    "window_state": None,
    "splitter_main": None,
    "sidebar": True,
    "inspector": True,
    "last_widths": list(DEFAULT_LAST_WIDTHS),
    "recent": [],
    "theme": "system",
    "columns": [],
    "float_format": "auto",
    "float_decimals": 6,
    "int_format": "plain",
    "thousands_separator": "comma",
    "pin_index": True,
    "dataset_tab": "data",
}
#: What a fresh process reads for the eleven plot keys of a file that has none (M4 4.2.8).
PLOT_DEFAULTS: dict[str, Any] = {
    "density_threshold": 200_000,
    "hist_bins": 100,
    "hist_log_y": False,
    "plot_grid_lines": True,
    "plot_legend": True,
    "data_below": False,
    "export_dir": "",
    "cache_cap_bytes": 1 << 30,
    "series_panel": [240, False],
    "below_sizes": [600, 300],
}
DEFAULTS.update(PLOT_DEFAULTS)
#: What a fresh process reads for the eleven image, statistics and export keys (M5a 4.6).
M5A_DEFAULTS: dict[str, Any] = {
    "image_colormap": "viridis",
    "image_contrast": "auto",
    "image_colorbar": True,
    "image_controls": [220, False],
    "stats_pane": False,
    "stats_sizes": [600, 160],
    "data_export_dir": "",
    "export_format": "csv",
    "export_row_numbers": True,
    "export_header": True,
}
DEFAULTS.update(M5A_DEFAULTS)
#: What a fresh process reads for the eight Milestone 5b keys (5b 4.6).
M5B_DEFAULTS: dict[str, Any] = {
    "budget_bytes": 0,
    "cache_dir": "",
    "prefetch_screens": 1,
    "search_attr_names": False,
    "search_attr_values": False,
    "search_sizes": [420, 240],
    "search_shown": False,
    "settings_page": "general",
}
DEFAULTS.update(M5B_DEFAULTS)


def read_in_subprocess(path: Path) -> dict[str, Any]:
    proc = subprocess.run(
        [sys.executable, "-c", _READER, str(path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
        check=False,
        env={**os.environ, "PYTHONUTF8": "1"},
    )
    assert proc.returncode == 0, proc.stderr
    result: dict[str, Any] = json.loads(proc.stdout)
    return result


def ini_text(value: str) -> str:
    """``value`` as QSettings' INI format writes it to the file: a backslash (every separator of
    a Windows path) is escaped as two; reading gives the plain value back."""
    return value.replace("\\", "\\\\")


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(tmp_path / "settings.ini")


def write_ini(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")


def test_round_trip_through_a_subprocess(tmp_path: Path) -> None:
    ini = tmp_path / "settings.ini"
    s = Settings(ini)
    s.set_geometry(QByteArray(b"\x01\xd9\xd0\xcb\x00geometry"))
    s.set_window_state(QByteArray(b"\x00\xff\x00state"))
    s.set_splitter("main", QByteArray(b"\x00\x00\x00\xffsplitter"))
    s.set_panel_visible("sidebar", False)
    s.set_panel_visible("inspector", True)
    s.set_last_widths((301, 402))
    s.set_recent(RECENT)
    s.set_theme("dark")
    s.set_tree_column_widths([240, 160, 90])
    s.set_float_format("scientific")
    s.set_float_decimals(17)
    s.set_int_format("hex")
    s.set_thousands_separator("thin_space")
    s.set_pin_index(False)
    s.set_dataset_tab("summary")
    s.sync()

    got = read_in_subprocess(ini)
    assert got == {
        "status_ok": True,
        "geometry": b"\x01\xd9\xd0\xcb\x00geometry".hex(),
        "window_state": b"\x00\xff\x00state".hex(),
        "splitter_main": b"\x00\x00\x00\xffsplitter".hex(),
        "sidebar": False,
        "inspector": True,
        "last_widths": [301, 402],
        "recent": RECENT,
        "theme": "dark",
        "columns": [240, 160, 90],
        "float_format": "scientific",
        "float_decimals": 17,
        "int_format": "hex",
        "thousands_separator": "thin_space",
        "pin_index": False,
        "dataset_tab": "summary",
        **PLOT_DEFAULTS,
        **M5A_DEFAULTS,
        **M5B_DEFAULTS,
    }


@pytest.mark.parametrize(
    "recent",
    [[], ["/only/one.h5"], ["/one, two.h5"], ["/x;y.h5", "/#z.h5"]],
    ids=["empty", "single", "single-with-comma", "semicolon-hash"],
)
def test_lists_keep_their_type_across_processes(tmp_path: Path, recent: list[str]) -> None:
    # INI turns a one-item list into a string and an empty list into None [S14].
    ini = tmp_path / "settings.ini"
    s = Settings(ini)
    s.set_recent(recent)
    s.set_tree_column_widths([123])
    s.sync()
    got = read_in_subprocess(ini)
    assert got["recent"] == recent
    assert got["columns"] == [123]


def test_missing_file_reads_defaults(tmp_path: Path) -> None:
    ini = tmp_path / "nothing-here.ini"
    assert read_in_subprocess(ini) == DEFAULTS
    s = Settings(ini)
    assert s.status_ok()
    assert not ini.exists()  # reading never creates the file


def test_bad_values_read_as_defaults(tmp_path: Path) -> None:
    ini = tmp_path / "settings.ini"
    write_ini(
        ini,
        "[window]\n"
        "geometry=not bytes at all\n"
        "state=@ByteArray(abc)\n"
        "state_version=99\n"
        "[splitter]\n"
        "main=12\n"
        "last_widths=0, 320\n"
        "[panels]\n"
        "sidebar=maybe\n"
        "inspector=2\n"
        "[recent]\n"
        "files=\n"
        "[ui]\n"
        "theme=purple\n"
        "[tree]\n"
        "column_widths=200, -5, 90\n"
        "[grid]\n"
        "float_format=engineering\n"
        "float_decimals=18\n"
        "int_format=octal\n"
        "thousands_separator=,\n"
        "pin_index=perhaps\n"
        "[center]\n"
        "dataset_tab=graph\n"
        "[plot]\n"
        "density_threshold=999\n"
        "hist_bins=0\n"
        "hist_log_y=perhaps\n"
        "grid_lines=2\n"
        "legend=nope\n"
        "data_below=yes\n"
        "export_dir=relative/folder\n"
        "cache_cap_bytes=-1\n"
        "series_panel_width=159\n"
        "series_panel_collapsed=maybe\n"
        "below_sizes=600\n",
    )
    got = read_in_subprocess(ini)
    assert got == DEFAULTS
    s = Settings(ini)
    assert s.status_ok()
    assert s.geometry() is None
    assert s.window_state() is None  # wrong state_version
    assert s.last_widths() == DEFAULT_LAST_WIDTHS


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("last_widths=280\n", DEFAULT_LAST_WIDTHS),  # one value
        ("last_widths=1, 2, 3\n", DEFAULT_LAST_WIDTHS),  # three values
        ("last_widths=abc, 300\n", DEFAULT_LAST_WIDTHS),
        ("last_widths=100001, 300\n", DEFAULT_LAST_WIDTHS),  # implausible width
        ("last_widths=99999, 99999\n", DEFAULT_LAST_WIDTHS),  # wider than any screen
        ("last_widths=300, 8001\n", DEFAULT_LAST_WIDTHS),
        ("last_widths=7680, 320\n", (7680, 320)),  # an 8K screen at 100 %
        ("last_widths=true, 300\n", DEFAULT_LAST_WIDTHS),
        ("last_widths= 250 , 330\n", (250, 330)),  # whitespace is fine
    ],
)
def test_last_widths_validation(tmp_path: Path, text: str, expected: tuple[int, int]) -> None:
    ini = tmp_path / "settings.ini"
    write_ini(ini, "[splitter]\n" + text)
    assert Settings(ini).last_widths() == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [("true", True), ("false", False), ("TRUE", True), ("0", False), ("1", True), ("yes", True)],
)
def test_panel_visibility_values(tmp_path: Path, value: str, expected: bool) -> None:
    # "yes" is not a bool INI value: the default (True) is used.
    ini = tmp_path / "settings.ini"
    write_ini(ini, f"[panels]\ninspector={value}\nsidebar={value}\n")
    s = Settings(ini)
    assert s.panel_visible("inspector") is expected
    assert s.panel_visible("sidebar") is expected


def test_recent_drops_non_paths_and_caps_at_ten(tmp_path: Path) -> None:
    ini = tmp_path / "settings.ini"
    paths = [f"/data/file{i:02d}.h5" for i in range(14)]
    s = Settings(ini)
    s.set_recent(paths)
    s.sync()
    assert Settings(ini).recent() == paths[:10]
    write_ini(ini, '[recent]\nfiles="", /a.h5, , /b.h5\n')
    assert Settings(ini).recent() == ["/a.h5", "/b.h5"]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("5, 99999, 99999", []),  # a damaged or foreign file: the view's defaults
        ("388, 76, 8001", []),
        ("7680, 400, 60", [7680, 400, 60]),
    ],
)
def test_implausible_column_widths_read_as_default(
    tmp_path: Path, text: str, expected: list[int]
) -> None:
    ini = tmp_path / "settings.ini"
    write_ini(ini, f"[tree]\ncolumn_widths={text}\n")
    assert Settings(ini).tree_column_widths() == expected


def test_too_many_columns_read_as_default(tmp_path: Path) -> None:
    ini = tmp_path / "settings.ini"
    write_ini(ini, "[tree]\ncolumn_widths=" + ", ".join(["50"] * 65) + "\n")
    assert Settings(ini).tree_column_widths() == []


@pytest.mark.parametrize(
    "garbage",
    [
        b"[window\ngeometry=@ByteArray(x)\n[ui\ntheme=dark\n",
        b"\x00\xff\xfe garbage \x00\n[[[\n=\n",
    ],
    ids=["broken-sections", "binary"],
)
def test_corrupt_ini_uses_defaults_and_recovers(tmp_path: Path, garbage: bytes) -> None:
    ini = tmp_path / "settings.ini"
    ini.write_bytes(garbage)
    s = Settings(ini)
    assert not s.status_ok()
    assert s.theme() == "system"
    assert s.geometry() is None
    assert s.recent() == []
    assert s.last_widths() == DEFAULT_LAST_WIDTHS
    assert (tmp_path / "settings.ini.corrupt").read_bytes() == garbage
    got = read_in_subprocess(ini)
    assert got == {**DEFAULTS, "status_ok": False}

    # The next write replaces the damaged file; a restart reads it cleanly.
    s.set_theme("light")
    s.set_recent(["/x.h5"])
    s.sync()
    again = Settings(ini)
    assert again.status_ok()
    assert again.theme() == "light"
    assert again.recent() == ["/x.h5"]


def test_window_state_needs_the_current_version(tmp_path: Path) -> None:
    ini = tmp_path / "settings.ini"
    s = Settings(ini)
    s.set_window_state(QByteArray(b"state-bytes"))
    s.sync()
    assert Settings(ini).window_state() == QByteArray(b"state-bytes")
    raw = QSettings(str(ini), QSettings.Format.IniFormat)
    raw.setValue("window/state_version", SETTINGS_VERSION + 1)
    raw.sync()
    del raw
    assert Settings(ini).window_state() is None


def test_writes_reach_disk_on_sync(tmp_path: Path) -> None:
    ini = tmp_path / "sub dir é" / "settings.ini"
    s = Settings(ini)
    s.set_theme("light")
    s.sync()
    assert ini.exists()
    assert "theme=light" in ini.read_text("utf-8")
    assert s.path == ini


def test_invalid_names_and_values_raise(settings: Settings) -> None:
    with pytest.raises(ValueError, match="splitter"):
        settings.splitter("last_widths")
    with pytest.raises(ValueError, match="splitter"):
        settings.set_splitter("a/b", QByteArray(b"x"))
    with pytest.raises(ValueError, match="panel"):
        settings.panel_visible("toolbar")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="theme"):
        settings.set_theme("blue")  # type: ignore[arg-type]


# -- Milestone 3 keys (contract 4.2.12) -------------------------------------------------------

#: Every value each new key accepts, as its setter takes it and as a fresh process reads it.
M3_VALUES: dict[str, list[Any]] = {
    "float_format": ["auto", "fixed", "scientific"],
    "float_decimals": [0, 1, 6, 16, 17],
    "int_format": ["plain", "grouped", "hex"],
    "thousands_separator": ["comma", "underscore", "space", "apostrophe", "thin_space"],
    "pin_index": [True, False],
    "dataset_tab": ["data", "plot", "summary", "image"],
}


def test_m3_defaults(settings: Settings) -> None:
    assert settings.float_format() == DEFAULT_FLOAT_FORMAT == "auto"
    assert settings.float_decimals() == DEFAULT_FLOAT_DECIMALS == 6
    assert settings.int_format() == DEFAULT_INT_FORMAT == "plain"
    assert settings.thousands_separator() == DEFAULT_THOUSANDS_SEPARATOR == "comma"
    assert settings.pin_index() is DEFAULT_PIN_INDEX is True
    assert settings.dataset_tab() == DEFAULT_DATASET_TAB == "data"
    assert FLOAT_DECIMALS_MAX == 17


@pytest.mark.parametrize("index", range(5))
def test_m3_keys_round_trip_through_a_subprocess(tmp_path: Path, index: int) -> None:
    """Each accepted value of each key survives a restart (INI loses types [S14])."""
    ini = tmp_path / "settings.ini"
    s = Settings(ini)
    chosen = {key: values[index % len(values)] for key, values in M3_VALUES.items()}
    for key, value in chosen.items():
        getattr(s, f"set_{key}")(value)
        assert getattr(s, key)() == value  # read back in this process too
    s.sync()
    got = read_in_subprocess(ini)
    assert {key: got[key] for key in M3_VALUES} == chosen
    assert type(got["float_decimals"]) is int
    assert type(got["pin_index"]) is bool


def test_m3_keys_are_stored_as_plain_values(tmp_path: Path) -> None:
    ini = tmp_path / "settings.ini"
    s = Settings(ini)
    s.set_float_format("fixed")
    s.set_float_decimals(3)
    s.set_int_format("grouped")
    s.set_thousands_separator("apostrophe")
    s.set_pin_index(False)
    s.set_dataset_tab("summary")
    s.sync()
    text = ini.read_text("utf-8")
    for line in (
        "[grid]",
        "float_format=fixed",
        "float_decimals=3",
        "int_format=grouped",
        "thousands_separator=apostrophe",
        "pin_index=false",
        "[center]",
        "dataset_tab=summary",
    ):
        assert line in text.splitlines(), line


@pytest.mark.parametrize(
    ("section", "line", "key"),
    [
        ("grid", "float_format=Fixed", "float_format"),  # names are case-sensitive
        ("grid", "float_format=", "float_format"),
        ("grid", "float_format=fixed, scientific", "float_format"),  # a list
        ("grid", "float_decimals=-1", "float_decimals"),
        ("grid", "float_decimals=18", "float_decimals"),
        ("grid", "float_decimals=6.5", "float_decimals"),
        ("grid", "float_decimals=six", "float_decimals"),
        ("grid", "float_decimals=true", "float_decimals"),
        ("grid", "float_decimals=99999999999999999999999", "float_decimals"),
        ("grid", "int_format=HEX", "int_format"),
        ("grid", "int_format=0", "int_format"),
        ("grid", "thousands_separator=thin space", "thousands_separator"),
        ("grid", "thousands_separator=_", "thousands_separator"),
        ("grid", "pin_index=maybe", "pin_index"),
        ("grid", "pin_index=2", "pin_index"),
        ("center", "dataset_tab=Data", "dataset_tab"),
        ("center", "dataset_tab=1", "dataset_tab"),
        ("grid", "dataset_tab=summary", "dataset_tab"),  # the wrong section
    ],
)
def test_m3_bad_values_read_as_defaults(tmp_path: Path, section: str, line: str, key: str) -> None:
    ini = tmp_path / "settings.ini"
    write_ini(ini, f"[{section}]\n{line}\n")
    s = Settings(ini)
    assert getattr(s, key)() == DEFAULTS[key]
    assert s.status_ok()


@pytest.mark.parametrize(
    ("line", "key", "expected"),
    [
        ("float_decimals= 12 ", "float_decimals", 12),  # whitespace is fine
        ("float_decimals=0", "float_decimals", 0),
        ("float_decimals=17", "float_decimals", 17),
        ("pin_index=FALSE", "pin_index", False),
        ("pin_index=0", "pin_index", False),
        ("pin_index=1", "pin_index", True),
    ],
)
def test_m3_values_written_by_hand(tmp_path: Path, line: str, key: str, expected: object) -> None:
    ini = tmp_path / "settings.ini"
    write_ini(ini, f"[grid]\n{line}\n")
    assert getattr(Settings(ini), key)() == expected


@pytest.mark.parametrize(
    ("setter", "value"),
    [
        ("set_float_format", "engineering"),
        ("set_float_format", None),
        ("set_float_decimals", -1),
        ("set_float_decimals", 18),
        ("set_float_decimals", 6.0),
        ("set_float_decimals", "6"),
        ("set_float_decimals", True),
        ("set_int_format", "octal"),
        ("set_thousands_separator", ","),
        ("set_dataset_tab", "graph"),
    ],
)
def test_m3_setters_refuse_unknown_values(settings: Settings, setter: str, value: object) -> None:
    with pytest.raises(ValueError, match=r"unknown|invalid|outside"):
        getattr(settings, setter)(value)
    settings.sync()
    assert read_in_subprocess(settings.path) == DEFAULTS  # nothing was written


def test_m3_decimals_accept_numpy_integers(settings: Settings) -> None:
    settings.set_float_decimals(np.int64(9))  # type: ignore[arg-type]
    assert settings.float_decimals() == 9
    settings.sync()
    assert read_in_subprocess(settings.path)["float_decimals"] == 9


def test_splitters_are_independent(settings: Settings) -> None:
    settings.set_splitter("main", QByteArray(b"main"))
    settings.set_splitter("inner_2", QByteArray(b"inner"))
    assert settings.splitter("main") == QByteArray(b"main")
    assert settings.splitter("inner_2") == QByteArray(b"inner")
    assert settings.splitter("other") is None
    assert settings.last_widths() == DEFAULT_LAST_WIDTHS


@pytest.mark.gui
def test_garbage_geometry_restore_returns_false(tmp_path: Path, qtbot: Any) -> None:
    """A stored geometry Qt rejects gives the caller the False path (default layout) [S15]."""
    from PySide6.QtWidgets import QMainWindow

    ini = tmp_path / "settings.ini"
    write_ini(ini, "[window]\ngeometry=@ByteArray(this is not a geometry)\n")
    s = Settings(ini)
    stored = s.geometry()
    assert stored == QByteArray(b"this is not a geometry")
    window = QMainWindow()
    qtbot.addWidget(window)
    assert window.restoreGeometry(stored) is False
    assert window.restoreState(QByteArray(b"garbage")) is False

    # A real geometry round-trips and restores.
    window.resize(640, 480)
    s.set_geometry(window.saveGeometry())
    s.sync()
    other = QMainWindow()
    qtbot.addWidget(other)
    restored = Settings(ini).geometry()
    assert restored is not None
    assert other.restoreGeometry(restored) is True
    assert other.size().width() == 640


# -- AppPaths ----------------------------------------------------------------------------------


def test_app_paths_default_uses_platformdirs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(APP_DIR_ENV, raising=False)
    paths = AppPaths.default()
    assert paths.config_dir == Path(platformdirs.user_config_dir("TinyH5", appauthor=False))
    assert paths.log_dir == Path(platformdirs.user_log_dir("TinyH5", appauthor=False))
    assert paths.cache_dir == Path(platformdirs.user_cache_dir("TinyH5", appauthor=False))
    assert paths.settings_file == paths.config_dir / "settings.ini"
    assert paths.log_file == paths.log_dir / "tinyh5.log"
    assert paths.fault_log == paths.log_dir / "faulthandler.log"
    assert paths.last_crash_log == paths.log_dir / "last-crash.log"
    # appauthor=None would double the folder on Windows [S13].
    assert paths.config_dir.parts.count("TinyH5") == 1


def test_app_paths_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "portable é"
    monkeypatch.setenv(APP_DIR_ENV, str(root))
    paths = AppPaths.default()
    assert paths == AppPaths(root / "config", root / "log", root / "cache")
    assert not root.exists()  # nothing is created
    monkeypatch.setenv(APP_DIR_ENV, "   ")
    assert AppPaths.default().config_dir != root / "config"


def test_app_paths_is_frozen() -> None:
    paths = AppPaths(Path("c"), Path("l"), Path("k"))
    with pytest.raises(AttributeError):
        paths.config_dir = Path("x")  # type: ignore[misc]


def test_grid_number_keys_match_the_renderers() -> None:
    """Wave-1 integration: the stored values of the four number keys (W1-E) are exactly the
    modes, separators and defaults of ``cells.NumberFormat`` (W1-C), so W2-0's
    ``number_format()`` can build one from them without a translation table."""
    settings = settings_module
    assert get_args(settings.FloatFormat) == get_args(cells.FloatMode.__value__)
    assert get_args(settings.IntFormat) == get_args(cells.IntMode.__value__)
    assert set(get_args(settings.ThousandsSeparator)) == set(cells.SEPARATORS)
    default = cells.NumberFormat()
    assert default.float_mode == settings.DEFAULT_FLOAT_FORMAT
    assert default.float_decimals == settings.DEFAULT_FLOAT_DECIMALS
    assert default.int_mode == settings.DEFAULT_INT_FORMAT
    assert default.separator == cells.SEPARATORS[settings.DEFAULT_THOUSANDS_SEPARATOR]
    assert settings.FLOAT_DECIMALS_MAX == 17  # NumberFormat.float_decimals: 0..17 (4.2.5)


# ---------------------------------------------------------------------------------- number format
#: Prints ``Settings.number_format()`` of the file in a fresh interpreter, as JSON.
_NUMBER_READER = """
import dataclasses, json, sys
from pathlib import Path
from tinyh5.services.settings import Settings

print(json.dumps(dataclasses.asdict(Settings(Path(sys.argv[1])).number_format())))
"""

NUMBER_FORMATS = [
    cells.NumberFormat(),
    cells.NumberFormat("fixed", 0, "grouped", "_"),
    cells.NumberFormat("scientific", 17, "hex", " "),
    cells.NumberFormat("auto", 3, "grouped", "'"),
    cells.NumberFormat("fixed", 12, "plain", " "),
]


def test_number_format_defaults(settings: Settings) -> None:
    assert settings.number_format() == cells.NumberFormat()


@pytest.mark.parametrize("fmt", NUMBER_FORMATS)
def test_number_format_round_trips_through_a_subprocess(
    tmp_path: Path, fmt: cells.NumberFormat
) -> None:
    """``set_number_format`` writes the four grid keys; a restarted app reads the same
    ``NumberFormat`` back (M3 contract 4.2.12)."""
    ini = tmp_path / "settings.ini"
    s = Settings(ini)
    s.set_number_format(fmt)
    assert s.number_format() == fmt
    s.sync()
    proc = subprocess.run(
        [sys.executable, "-c", _NUMBER_READER, str(ini)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
        check=False,
        env={**os.environ, "PYTHONUTF8": "1"},
    )
    assert proc.returncode == 0, proc.stderr
    assert cells.NumberFormat(**json.loads(proc.stdout)) == fmt
    # The separator is stored by its name, never as the character.
    name = {char: key for key, char in cells.SEPARATORS.items()}[fmt.separator]
    assert f"thousands_separator={name}" in ini.read_text("utf-8").splitlines()
    assert read_in_subprocess(ini)["thousands_separator"] == name


def test_number_format_is_the_four_grid_keys(settings: Settings) -> None:
    settings.set_number_format(cells.NumberFormat("scientific", 2, "hex", " "))
    assert settings.float_format() == "scientific"
    assert settings.float_decimals() == 2
    assert settings.int_format() == "hex"
    assert settings.thousands_separator() == "thin_space"
    settings.set_int_format("grouped")  # the single-key setters change the same keys
    settings.set_thousands_separator("apostrophe")
    assert settings.number_format() == cells.NumberFormat("scientific", 2, "grouped", "'")


def test_number_format_reads_each_key_on_its_own(tmp_path: Path) -> None:
    """A damaged key reads as its default; the other three keep their values."""
    ini = tmp_path / "settings.ini"
    write_ini(
        ini,
        "[grid]\nfloat_format=fixed\nfloat_decimals=99\nint_format=hex\n"
        "thousands_separator=nonsense\n",
    )
    assert Settings(ini).number_format() == cells.NumberFormat("fixed", 6, "hex", ",")


@pytest.mark.parametrize(
    "bad",
    [
        cells.NumberFormat(float_mode="engineering"),  # type: ignore[arg-type]
        cells.NumberFormat(float_decimals=18),
        cells.NumberFormat(float_decimals=-1),
        cells.NumberFormat(float_decimals=True),
        cells.NumberFormat(int_mode="octal"),  # type: ignore[arg-type]
        cells.NumberFormat(separator="x"),
        cells.NumberFormat(separator="comma"),  # the name, not the character
    ],
)
def test_set_number_format_refuses_bad_values_and_writes_nothing(
    settings: Settings, bad: cells.NumberFormat
) -> None:
    kept = cells.NumberFormat("fixed", 3, "grouped", "_")
    settings.set_number_format(kept)
    settings.sync()
    with pytest.raises(ValueError, match=r"unknown|invalid|outside"):
        settings.set_number_format(bad)
    assert settings.number_format() == kept  # all or nothing: no key was written
    settings.sync()
    assert read_in_subprocess(settings.path)["float_decimals"] == 3


def test_set_number_format_needs_a_number_format(settings: Settings) -> None:
    with pytest.raises(TypeError, match="NumberFormat"):
        settings.set_number_format({"float_mode": "auto"})  # type: ignore[arg-type]
    assert settings.number_format() == cells.NumberFormat()


# -- Milestone 4: the Plot tab and the plot keys (contract 4.2.8) ------------------------------

#: The contract's histogram bin choices (4.1.2 ``stats.BIN_CHOICES``), copied from the contract.
CONTRACT_BIN_CHOICES = (
    10, 20, 25, 40, 50, 100, 120, 200, 250, 360, 400, 500, 600, 720, 800,
    900, 1_000, 1_200, 1_440, 1_600, 1_800, 2_000, 2_400,
)  # fmt: skip


def _plot_values(folder: Path) -> list[dict[str, Any]]:
    """Five sets of accepted values of the twelve keys (the dataset tab and the eleven plot
    keys) as a fresh process reads them; the export folders exist."""
    first = folder / "exports é, 数据; #1"
    second = folder / "second"
    first.mkdir()
    second.mkdir()
    return [
        {
            "dataset_tab": "plot",
            "density_threshold": DENSITY_THRESHOLD_MIN,
            "hist_bins": 10,
            "hist_log_y": True,
            "plot_grid_lines": False,
            "plot_legend": False,
            "data_below": True,
            "export_dir": str(first),
            "cache_cap_bytes": 0,
            "series_panel": [SERIES_PANEL_WIDTH_MIN, True],
            "below_sizes": [1, 1],
        },
        {
            "dataset_tab": "summary",
            "density_threshold": DENSITY_THRESHOLD_MAX,
            "hist_bins": 2_400,
            "hist_log_y": False,
            "plot_grid_lines": True,
            "plot_legend": True,
            "data_below": False,
            "export_dir": str(second),
            "cache_cap_bytes": CACHE_CAP_MAX_BYTES,  # beyond 32 bits
            "series_panel": [SERIES_PANEL_WIDTH_MAX, False],
            "below_sizes": [BELOW_SIZE_MAX, BELOW_SIZE_MAX],
        },
        {
            "dataset_tab": "data",
            "density_threshold": 199_999,
            "hist_bins": 1_440,
            "hist_log_y": True,
            "plot_grid_lines": True,
            "plot_legend": False,
            "data_below": True,
            "export_dir": "",
            "cache_cap_bytes": (5 << 30) + 7,
            "series_panel": [241, True],
            "below_sizes": [750, 2],
        },
        {
            "dataset_tab": "plot",
            "density_threshold": 200_001,
            "hist_bins": 360,
            "hist_log_y": False,
            "plot_grid_lines": False,
            "plot_legend": True,
            "data_below": False,
            "export_dir": str(first),
            "cache_cap_bytes": 1,
            "series_panel": [400, False],
            "below_sizes": [3_000, 4_500],
        },
        {
            "dataset_tab": "data",
            "density_threshold": 1_000_000,
            "hist_bins": 25,
            "hist_log_y": True,
            "plot_grid_lines": True,
            "plot_legend": True,
            "data_below": True,
            "export_dir": str(second),
            "cache_cap_bytes": 1 << 30,
            "series_panel": [160, False],
            "below_sizes": [600, 300],
        },
    ]


def _store(s: Settings, values: dict[str, Any]) -> None:
    """Write ``values`` (keys as in the subprocess reader) through the public setters."""
    s.set_dataset_tab(values["dataset_tab"])
    s.set_density_threshold(values["density_threshold"])
    s.set_hist_bins(values["hist_bins"])
    s.set_hist_log_y(values["hist_log_y"])
    s.set_plot_grid_lines(values["plot_grid_lines"])
    s.set_plot_legend(values["plot_legend"])
    s.set_data_below(values["data_below"])
    s.set_export_dir(values["export_dir"])
    s.set_cache_cap_bytes(values["cache_cap_bytes"])
    s.set_series_panel(*values["series_panel"])
    s.set_below_sizes(*values["below_sizes"])


def _read_back(s: Settings) -> dict[str, Any]:
    """The twelve keys as this process reads them (same shapes as the subprocess reader)."""
    return {
        "dataset_tab": s.dataset_tab(),
        "density_threshold": s.density_threshold(),
        "hist_bins": s.hist_bins(),
        "hist_log_y": s.hist_log_y(),
        "plot_grid_lines": s.plot_grid_lines(),
        "plot_legend": s.plot_legend(),
        "data_below": s.data_below(),
        "export_dir": s.export_dir(),
        "cache_cap_bytes": s.cache_cap_bytes(),
        "series_panel": list(s.series_panel()),
        "below_sizes": list(s.below_sizes()),
    }


def test_plot_defaults(settings: Settings) -> None:
    assert get_args(DatasetTab) == ("data", "plot", "summary", "image")
    assert settings.dataset_tab() == DEFAULT_DATASET_TAB == "data"
    assert settings.density_threshold() == DEFAULT_DENSITY_THRESHOLD == 200_000
    assert settings.hist_bins() == DEFAULT_HIST_BINS == 100
    assert settings.hist_log_y() is DEFAULT_HIST_LOG_Y is False
    assert settings.plot_grid_lines() is DEFAULT_PLOT_GRID_LINES is True
    assert settings.plot_legend() is DEFAULT_PLOT_LEGEND is True
    assert settings.data_below() is DEFAULT_DATA_BELOW is False
    assert settings.export_dir() == ""
    assert settings.cache_cap_bytes() == DEFAULT_CACHE_CAP_BYTES == 1 << 30
    assert settings.series_panel() == DEFAULT_SERIES_PANEL == (240, False)
    assert settings.below_sizes() == DEFAULT_BELOW_SIZES == (600, 300)
    assert (DENSITY_THRESHOLD_MIN, DENSITY_THRESHOLD_MAX) == (1_000, 10_000_000)
    assert CACHE_CAP_MAX_BYTES == 64 * 2**30
    assert (SERIES_PANEL_WIDTH_MIN, SERIES_PANEL_WIDTH_MAX) == (160, 640)
    assert not settings.path.exists()  # reading never creates the file


@pytest.mark.parametrize("index", range(5))
def test_plot_keys_round_trip_through_a_subprocess(tmp_path: Path, index: int) -> None:
    """The twelve keys (the dataset tab with ``plot`` and the eleven plot keys) survive a
    restart with their types (INI loses them [S14]), each set read back in this process too."""
    ini = tmp_path / "settings.ini"
    chosen = _plot_values(tmp_path)[index]
    s = Settings(ini)
    _store(s, chosen)
    assert _read_back(s) == chosen
    s.sync()
    got = read_in_subprocess(ini)
    assert {key: got[key] for key in chosen} == chosen
    for key in ("density_threshold", "hist_bins", "cache_cap_bytes"):
        assert type(got[key]) is int
    for key in ("hist_log_y", "plot_grid_lines", "plot_legend", "data_below"):
        assert type(got[key]) is bool
    assert [type(v) for v in got["series_panel"]] == [int, bool]
    assert [type(v) for v in got["below_sizes"]] == [int, int]
    assert {key: got[key] for key in M3_VALUES if key != "dataset_tab"} == {
        key: DEFAULTS[key] for key in M3_VALUES if key != "dataset_tab"
    }  # the plot keys write nothing else


def test_plot_keys_are_stored_as_plain_values(tmp_path: Path) -> None:
    ini = tmp_path / "settings.ini"
    folder = tmp_path / "out"
    folder.mkdir()
    s = Settings(ini)
    s.set_dataset_tab("plot")
    s.set_density_threshold(150_000)
    s.set_hist_bins(200)
    s.set_hist_log_y(True)
    s.set_plot_grid_lines(False)
    s.set_plot_legend(False)
    s.set_data_below(True)
    s.set_export_dir(str(folder))
    s.set_cache_cap_bytes(5 * 2**30)
    s.set_series_panel(300, True)
    s.set_below_sizes(640, 320)
    s.sync()
    lines = ini.read_text("utf-8").splitlines()
    for line in (
        "[center]",
        "dataset_tab=plot",
        "[plot]",
        "density_threshold=150000",
        "hist_bins=200",
        "hist_log_y=true",
        "grid_lines=false",
        "legend=false",
        "data_below=true",
        f"export_dir={ini_text(str(folder))}",
        "cache_cap_bytes=5368709120",
        "series_panel_width=300",
        "series_panel_collapsed=true",
        "below_sizes=640, 320",
    ):
        assert line in lines, line


@pytest.mark.parametrize(
    ("line", "key"),
    [
        ("density_threshold=999", "density_threshold"),
        ("density_threshold=10000001", "density_threshold"),
        ("density_threshold=2e5", "density_threshold"),
        ("density_threshold=true", "density_threshold"),
        ("density_threshold=", "density_threshold"),
        ("density_threshold=200000, 300000", "density_threshold"),  # a list
        ("hist_bins=0", "hist_bins"),
        ("hist_bins=-100", "hist_bins"),
        ("hist_bins=100.0", "hist_bins"),
        ("hist_bins=many", "hist_bins"),
        ("hist_bins=false", "hist_bins"),
        ("hist_log_y=maybe", "hist_log_y"),
        ("hist_log_y=2", "hist_log_y"),
        ("grid_lines=nope", "plot_grid_lines"),
        ("legend=", "plot_legend"),
        ("data_below=yes", "data_below"),
        ("export_dir=relative/folder", "export_dir"),
        ("export_dir=12", "export_dir"),
        ("export_dir=/a, /b", "export_dir"),  # a list
        ("cache_cap_bytes=-1", "cache_cap_bytes"),
        ("cache_cap_bytes=68719476737", "cache_cap_bytes"),  # 64 GiB + 1
        ("cache_cap_bytes=1GiB", "cache_cap_bytes"),
        ("cache_cap_bytes=99999999999999999999999999999", "cache_cap_bytes"),
        ("below_sizes=600", "below_sizes"),
        ("below_sizes=600, 300, 100", "below_sizes"),
        ("below_sizes=0, 300", "below_sizes"),
        ("below_sizes=600, -1", "below_sizes"),
        ("below_sizes=600, 8001", "below_sizes"),
        ("below_sizes=600, true", "below_sizes"),
        ("below_sizes=a, b", "below_sizes"),
    ],
)
def test_plot_bad_values_read_as_defaults(tmp_path: Path, line: str, key: str) -> None:
    ini = tmp_path / "settings.ini"
    write_ini(ini, f"[plot]\n{line}\n")
    s = Settings(ini)
    got = getattr(s, key)()
    assert (list(got) if isinstance(got, tuple) else got) == DEFAULTS[key]
    assert s.status_ok()
    assert read_in_subprocess(ini)[key] == DEFAULTS[key]


def test_plot_values_written_by_hand(tmp_path: Path) -> None:
    ini = tmp_path / "settings.ini"
    write_ini(
        ini,
        "[center]\ndataset_tab=plot\n"
        "[plot]\ndensity_threshold= 5000 \nhist_log_y=TRUE\ngrid_lines=0\nlegend=1\n"
        "cache_cap_bytes=0\nbelow_sizes= 700 , 200\n",
    )
    s = Settings(ini)
    assert s.dataset_tab() == "plot"
    assert s.density_threshold() == 5_000
    assert s.hist_log_y() is True
    assert s.plot_grid_lines() is False
    assert s.plot_legend() is True
    assert s.cache_cap_bytes() == 0  # the disk cache is off
    assert s.below_sizes() == (700, 200)


def test_dataset_tab_names_are_exact(tmp_path: Path) -> None:
    ini = tmp_path / "settings.ini"
    for text in ("Plot", '"plot "', "plots", "graph", "Image", "images"):  # quoted: blank kept
        write_ini(ini, f"[center]\ndataset_tab={text}\n")
        assert Settings(ini).dataset_tab() == "data", text


def test_hist_bin_choices_divide_the_fine_bins() -> None:
    """The choices are the contract's: divisors of 72,000 from 10 to 2,400, ascending, so a
    display re-bin merges whole fine bins [DC16]."""
    assert HIST_BIN_CHOICES == CONTRACT_BIN_CHOICES
    assert HIST_BIN_CHOICES is stats.BIN_CHOICES  # one tuple: plot/hist_bins snaps to it (4.2.8)
    assert all(72_000 % n == 0 for n in HIST_BIN_CHOICES)
    assert list(HIST_BIN_CHOICES) == sorted(set(HIST_BIN_CHOICES))
    assert DEFAULT_HIST_BINS in HIST_BIN_CHOICES


def _brute_snap(n: int) -> int:
    best = HIST_BIN_CHOICES[0]
    for choice in HIST_BIN_CHOICES:
        if abs(choice - n) < abs(best - n):  # strictly nearer: a tie keeps the smaller
            best = choice
    return best


def test_snap_hist_bins_is_nearest_with_ties_to_the_smaller() -> None:
    for n in range(-10, 5_000):
        assert snap_hist_bins(n) == _brute_snap(n) == stats.snap_bins(n), n
    for choice in HIST_BIN_CHOICES:
        assert snap_hist_bins(choice) == choice
    assert snap_hist_bins(15) == 10  # a tie between 10 and 20
    assert snap_hist_bins(75) == 50  # a tie between 50 and 100
    assert snap_hist_bins(2_200) == 2_000  # a tie between 2,000 and 2,400
    assert snap_hist_bins(10**30) == 2_400
    assert snap_hist_bins(-5) == 10


@pytest.mark.parametrize(
    ("stored", "expected"),
    [("1", 10), ("15", 10), ("16", 20), ("99", 100), ("110", 100), ("111", 120),
     ("2200", 2_000), ("2201", 2_400), ("100000", 2_400), ("99999999999999999999", 2_400)],
)  # fmt: skip
def test_hist_bins_snap_when_read(tmp_path: Path, stored: str, expected: int) -> None:
    ini = tmp_path / "settings.ini"
    write_ini(ini, f"[plot]\nhist_bins={stored}\n")
    assert Settings(ini).hist_bins() == expected
    assert read_in_subprocess(ini)["hist_bins"] == expected


def test_set_hist_bins_stores_the_snapped_value(tmp_path: Path) -> None:
    ini = tmp_path / "settings.ini"
    s = Settings(ini)
    s.set_hist_bins(130)
    assert s.hist_bins() == 120
    s.set_hist_bins(np.int64(1_441))  # type: ignore[arg-type]
    assert s.hist_bins() == 1_440
    s.sync()
    assert "hist_bins=1440" in ini.read_text("utf-8").splitlines()


def test_series_panel_validates_each_part(tmp_path: Path) -> None:
    ini = tmp_path / "settings.ini"
    cases = [
        ("series_panel_width=159\nseries_panel_collapsed=true\n", (240, True)),
        ("series_panel_width=641\n", (240, False)),
        ("series_panel_width=wide\nseries_panel_collapsed=false\n", (240, False)),
        ("series_panel_width=160\nseries_panel_collapsed=maybe\n", (160, False)),
        ("series_panel_width=640\nseries_panel_collapsed=1\n", (640, True)),
        ("series_panel_width=300, 400\n", (240, False)),
    ]
    for text, expected in cases:
        write_ini(ini, "[plot]\n" + text)
        assert Settings(ini).series_panel() == expected, text


@pytest.mark.parametrize(
    ("width", "stored"),
    [(0, 160), (-40, 160), (159, 160), (160, 160), (333, 333), (640, 640), (641, 640),
     (10**12, 640)],
)  # fmt: skip
def test_set_series_panel_clamps_the_width(settings: Settings, width: int, stored: int) -> None:
    """A splitter reports 0 for a collapsed pane: the width is clamped, never refused."""
    settings.set_series_panel(width, collapsed=width <= 0)
    assert settings.series_panel() == (stored, width <= 0)


@pytest.mark.parametrize(
    ("plot", "grid", "stored"),
    [(600, 0, (600, 1)), (0, 0, (1, 1)), (-5, 300, (1, 300)), (9_000, 300, (BELOW_SIZE_MAX, 300)),
     (1, 1, (1, 1)), (BELOW_SIZE_MAX, 2, (BELOW_SIZE_MAX, 2))],
)  # fmt: skip
def test_set_below_sizes_clamps_into_the_valid_range(
    tmp_path: Path, plot: int, grid: int, stored: tuple[int, int]
) -> None:
    """A collapsed pane (0) is kept as 1 px, so the restored splitter keeps it collapsed."""
    ini = tmp_path / "settings.ini"
    s = Settings(ini)
    s.set_below_sizes(plot, grid)
    assert s.below_sizes() == stored
    s.sync()
    assert read_in_subprocess(ini)["below_sizes"] == list(stored)


@pytest.mark.parametrize(
    ("setter", "args"),
    [
        ("set_dataset_tab", ("Plot",)),
        ("set_density_threshold", (999,)),
        ("set_density_threshold", (10_000_001,)),
        ("set_density_threshold", (200_000.0,)),
        ("set_density_threshold", ("200000",)),
        ("set_density_threshold", (True,)),
        ("set_hist_bins", (0,)),
        ("set_hist_bins", (-1,)),
        ("set_hist_bins", (100.0,)),
        ("set_hist_bins", (True,)),
        ("set_hist_bins", ("100",)),
        ("set_cache_cap_bytes", (-1,)),
        ("set_cache_cap_bytes", (CACHE_CAP_MAX_BYTES + 1,)),
        ("set_cache_cap_bytes", (1.5,)),
        ("set_cache_cap_bytes", (None,)),
        ("set_export_dir", ("relative/folder",)),
        ("set_export_dir", ("/bad\0path",)),
        ("set_export_dir", (None,)),
        ("set_export_dir", (Path("/tmp"),)),
        ("set_series_panel", (240.0, False)),
        ("set_series_panel", (True, False)),
        ("set_series_panel", ("240", False)),
        ("set_below_sizes", (600.0, 300)),
        ("set_below_sizes", (600, "300")),
        ("set_below_sizes", (None, 300)),
    ],
)
def test_plot_setters_refuse_bad_values(
    settings: Settings, setter: str, args: tuple[Any, ...]
) -> None:
    with pytest.raises(ValueError, match=r"unknown|invalid|outside"):
        getattr(settings, setter)(*args)
    settings.sync()
    assert read_in_subprocess(settings.path) == DEFAULTS  # nothing was written


def test_plot_setters_accept_numpy_integers(settings: Settings) -> None:
    settings.set_density_threshold(np.int32(50_000))  # type: ignore[arg-type]
    settings.set_cache_cap_bytes(np.uint64(2**35))  # type: ignore[arg-type]
    settings.set_series_panel(np.int16(200), np.bool_(True))  # type: ignore[arg-type]
    settings.set_below_sizes(np.intp(500), np.int64(250))  # type: ignore[arg-type]
    settings.sync()
    got = read_in_subprocess(settings.path)
    assert got["density_threshold"] == 50_000
    assert got["cache_cap_bytes"] == 2**35
    assert got["series_panel"] == [200, True]
    assert got["below_sizes"] == [500, 250]


def test_export_dir_must_be_an_existing_folder(tmp_path: Path) -> None:
    ini = tmp_path / "settings.ini"
    folder = tmp_path / "exports"
    folder.mkdir()
    s = Settings(ini)
    s.set_export_dir(str(folder))
    assert s.export_dir() == str(folder)
    s.sync()
    assert read_in_subprocess(ini)["export_dir"] == str(folder)
    folder.rmdir()  # gone since it was chosen: the dialog starts in Documents
    assert s.export_dir() == ""
    assert read_in_subprocess(ini)["export_dir"] == ""
    folder.write_text("now a file", encoding="utf-8")
    assert s.export_dir() == ""
    folder.unlink()
    folder.mkdir()  # back again: remembered
    assert Settings(ini).export_dir() == str(folder)
    s.set_export_dir("")  # forget it
    assert s.export_dir() == ""
    s.sync()
    assert "export_dir=" in ini.read_text("utf-8").splitlines()


def test_cache_cap_beyond_32_bits_survives_a_restart(tmp_path: Path) -> None:
    ini = tmp_path / "settings.ini"
    s = Settings(ini)
    for cap in (2**31 - 1, 2**31, 2**32 + 1, CACHE_CAP_MAX_BYTES):
        s.set_cache_cap_bytes(cap)
        s.sync()
        assert Settings(ini).cache_cap_bytes() == cap
    assert read_in_subprocess(ini)["cache_cap_bytes"] == CACHE_CAP_MAX_BYTES


def test_plot_keys_of_a_corrupt_file_read_as_defaults(tmp_path: Path) -> None:
    ini = tmp_path / "settings.ini"
    ini.write_bytes(b"[plot\nhist_bins=200\n[center\ndataset_tab=plot\n")
    s = Settings(ini)
    assert not s.status_ok()
    assert s.dataset_tab() == "data"
    assert _read_back(s) == {"dataset_tab": "data", **PLOT_DEFAULTS}


# -- Milestone 5a: the Image tab and the image, statistics and export keys (contract 4.6) -------


def _m5a_values(folder: Path) -> list[dict[str, Any]]:
    """Five sets of accepted values of the twelve keys (the dataset tab with ``image`` and the
    eleven 5a keys) as a fresh process reads them; the export folders exist."""
    first = folder / "données é, 数据; #2"
    second = folder / "csv out"
    first.mkdir()
    second.mkdir()
    return [
        {
            "dataset_tab": "image",
            "image_colormap": "magma",
            "image_contrast": "minmax",
            "image_colorbar": False,
            "image_controls": [IMAGE_CONTROLS_WIDTH_MIN, True],
            "stats_pane": True,
            "stats_sizes": [1, 1],
            "data_export_dir": str(first),
            "export_format": "npy",
            "export_row_numbers": False,
            "export_header": False,
        },
        {
            "dataset_tab": "data",
            "image_colormap": "gray",
            "image_contrast": "auto",
            "image_colorbar": True,
            "image_controls": [IMAGE_CONTROLS_WIDTH_MAX, False],
            "stats_pane": False,
            "stats_sizes": [BELOW_SIZE_MAX, BELOW_SIZE_MAX],
            "data_export_dir": str(second),
            "export_format": "csv",
            "export_row_numbers": True,
            "export_header": True,
        },
        {
            "dataset_tab": "image",
            "image_colormap": "diverging",
            "image_contrast": "minmax",
            "image_colorbar": True,
            "image_controls": [221, True],
            "stats_pane": True,
            "stats_sizes": [750, 2],
            "data_export_dir": "",
            "export_format": "npy",
            "export_row_numbers": True,
            "export_header": False,
        },
        {
            "dataset_tab": "summary",
            "image_colormap": "viridis",
            "image_contrast": "auto",
            "image_colorbar": False,
            "image_controls": [400, False],
            "stats_pane": False,
            "stats_sizes": [3_000, 4_500],
            "data_export_dir": str(first),
            "export_format": "csv",
            "export_row_numbers": False,
            "export_header": True,
        },
        {
            "dataset_tab": "plot",
            "image_colormap": "gray",
            "image_contrast": "minmax",
            "image_colorbar": True,
            "image_controls": [220, True],
            "stats_pane": True,
            "stats_sizes": [600, 160],
            "data_export_dir": str(second),
            "export_format": "npy",
            "export_row_numbers": True,
            "export_header": True,
        },
    ]


def _store_m5a(s: Settings, values: dict[str, Any]) -> None:
    """Write ``values`` (keys as in the subprocess reader) through the public setters."""
    s.set_dataset_tab(values["dataset_tab"])
    s.set_image_colormap(values["image_colormap"])
    s.set_image_contrast(values["image_contrast"])
    s.set_image_colorbar(values["image_colorbar"])
    s.set_image_controls(*values["image_controls"])
    s.set_stats_pane(values["stats_pane"])
    s.set_stats_sizes(*values["stats_sizes"])
    s.set_data_export_dir(values["data_export_dir"])
    s.set_export_format(values["export_format"])
    s.set_export_row_numbers(values["export_row_numbers"])
    s.set_export_header(values["export_header"])


def _read_back_m5a(s: Settings) -> dict[str, Any]:
    """The twelve keys as this process reads them (same shapes as the subprocess reader)."""
    return {
        "dataset_tab": s.dataset_tab(),
        "image_colormap": s.image_colormap(),
        "image_contrast": s.image_contrast(),
        "image_colorbar": s.image_colorbar(),
        "image_controls": list(s.image_controls()),
        "stats_pane": s.stats_pane(),
        "stats_sizes": list(s.stats_sizes()),
        "data_export_dir": s.data_export_dir(),
        "export_format": s.export_format(),
        "export_row_numbers": s.export_row_numbers(),
        "export_header": s.export_header(),
    }


def test_m5a_defaults(settings: Settings) -> None:
    """Contract 4.6: the names, ranges and defaults of the eleven keys."""
    assert get_args(ImageColormap) == ("viridis", "magma", "gray", "diverging")
    assert get_args(ImageContrast) == ("auto", "minmax")
    assert get_args(ExportFileFormat) == ("csv", "npy")
    assert settings.image_colormap() == DEFAULT_IMAGE_COLORMAP == "viridis"
    assert settings.image_contrast() == DEFAULT_IMAGE_CONTRAST == "auto"
    assert settings.image_colorbar() is DEFAULT_IMAGE_COLORBAR is True
    assert settings.image_controls() == DEFAULT_IMAGE_CONTROLS == (220, False)
    assert (IMAGE_CONTROLS_WIDTH_MIN, IMAGE_CONTROLS_WIDTH_MAX) == (160, 640)
    assert settings.stats_pane() is DEFAULT_STATS_PANE is False
    assert settings.stats_sizes() == DEFAULT_STATS_SIZES == (600, 160)
    assert settings.data_export_dir() == ""
    assert settings.export_format() == DEFAULT_EXPORT_FORMAT == "csv"
    assert settings.export_row_numbers() is DEFAULT_EXPORT_ROW_NUMBERS is True
    assert settings.export_header() is DEFAULT_EXPORT_HEADER is True
    assert _read_back_m5a(settings) == {"dataset_tab": "data", **M5A_DEFAULTS}
    assert not settings.path.exists()  # reading never creates the file


@pytest.mark.parametrize("index", range(5))
def test_m5a_keys_round_trip_through_a_subprocess(tmp_path: Path, index: int) -> None:
    """The twelve keys (the dataset tab with ``image`` and the eleven 5a keys) survive a
    restart with their types (INI loses them [S14]), each set read back in this process too."""
    ini = tmp_path / "settings.ini"
    chosen = _m5a_values(tmp_path)[index]
    s = Settings(ini)
    _store_m5a(s, chosen)
    assert _read_back_m5a(s) == chosen
    s.sync()
    got = read_in_subprocess(ini)
    assert {key: got[key] for key in chosen} == chosen
    for key in ("image_colorbar", "stats_pane", "export_row_numbers", "export_header"):
        assert type(got[key]) is bool
    assert [type(v) for v in got["image_controls"]] == [int, bool]
    assert [type(v) for v in got["stats_sizes"]] == [int, int]
    others = {key: value for key, value in DEFAULTS.items() if key not in chosen}
    assert {key: got[key] for key in others} == others  # the 5a keys write nothing else


def test_m5a_keys_are_stored_as_plain_values(tmp_path: Path) -> None:
    ini = tmp_path / "settings.ini"
    folder = tmp_path / "out"
    folder.mkdir()
    s = Settings(ini)
    s.set_dataset_tab("image")
    s.set_image_colormap("diverging")
    s.set_image_contrast("minmax")
    s.set_image_colorbar(False)
    s.set_image_controls(300, True)
    s.set_stats_pane(True)
    s.set_stats_sizes(700, 200)
    s.set_data_export_dir(str(folder))
    s.set_export_format("npy")
    s.set_export_row_numbers(False)
    s.set_export_header(False)
    s.sync()
    lines = ini.read_text("utf-8").splitlines()
    for line in (
        "[center]",
        "dataset_tab=image",
        "[image]",
        "colormap=diverging",
        "contrast=minmax",
        "colorbar=false",
        "controls_width=300",
        "controls_collapsed=true",
        "[grid]",
        "stats_pane=true",
        "stats_sizes=700, 200",
        "[export]",
        f"dir={ini_text(str(folder))}",
        "format=npy",
        "row_numbers=false",
        "header=false",
    ):
        assert line in lines, line


@pytest.mark.parametrize(
    ("section", "line", "key"),
    [
        ("image", "colormap=Viridis", "image_colormap"),  # names are case-sensitive
        ("image", "colormap=jet", "image_colormap"),
        ("image", "colormap=", "image_colormap"),
        ("image", "colormap=gray, magma", "image_colormap"),  # a list
        ("image", "contrast=visible", "image_contrast"),  # not remembered (4.6)
        ("image", "contrast=custom", "image_contrast"),
        ("image", "contrast=MinMax", "image_contrast"),
        ("image", "colorbar=maybe", "image_colorbar"),
        ("image", "colorbar=2", "image_colorbar"),
        ("image", "controls_width=159", "image_controls"),
        ("image", "controls_width=641", "image_controls"),
        ("image", "controls_width=wide", "image_controls"),
        ("image", "controls_width=300.0", "image_controls"),
        ("image", "controls_width=220, 300", "image_controls"),
        ("image", "controls_collapsed=perhaps", "image_controls"),
        ("grid", "stats_pane=yes", "stats_pane"),
        ("grid", "stats_pane=", "stats_pane"),
        ("grid", "stats_sizes=600", "stats_sizes"),
        ("grid", "stats_sizes=600, 160, 100", "stats_sizes"),
        ("grid", "stats_sizes=0, 160", "stats_sizes"),
        ("grid", "stats_sizes=600, -1", "stats_sizes"),
        ("grid", "stats_sizes=600, 8001", "stats_sizes"),
        ("grid", "stats_sizes=600, true", "stats_sizes"),
        ("grid", "stats_sizes=a, b", "stats_sizes"),
        ("export", "dir=relative/folder", "data_export_dir"),
        ("export", "dir=12", "data_export_dir"),
        ("export", "dir=/a, /b", "data_export_dir"),  # a list
        ("export", "format=CSV", "export_format"),
        ("export", "format=xlsx", "export_format"),
        ("export", "format=", "export_format"),
        ("export", "row_numbers=sometimes", "export_row_numbers"),
        ("export", "header=2", "export_header"),
        ("image", "stats_pane=true", "stats_pane"),  # the wrong section
        ("plot", "colormap=gray", "image_colormap"),
        ("export", "stats_sizes=700, 200", "stats_sizes"),
    ],
)
def test_m5a_bad_values_read_as_defaults(tmp_path: Path, section: str, line: str, key: str) -> None:
    ini = tmp_path / "settings.ini"
    write_ini(ini, f"[{section}]\n{line}\n")
    s = Settings(ini)
    got = getattr(s, key)()
    assert (list(got) if isinstance(got, tuple) else got) == DEFAULTS[key]
    assert s.status_ok()
    assert read_in_subprocess(ini)[key] == DEFAULTS[key]


def test_m5a_values_written_by_hand(tmp_path: Path) -> None:
    ini = tmp_path / "settings.ini"
    write_ini(
        ini,
        "[center]\ndataset_tab=image\n"
        "[image]\ncolormap=diverging\ncontrast=minmax\ncolorbar=0\ncontrols_width= 300 \n"
        "controls_collapsed=TRUE\n"
        "[grid]\nstats_pane=1\nstats_sizes= 700 , 200\n"
        "[export]\nformat=npy\nrow_numbers=false\nheader=FALSE\n",
    )
    s = Settings(ini)
    assert s.dataset_tab() == "image"
    assert s.image_colormap() == "diverging"
    assert s.image_contrast() == "minmax"
    assert s.image_colorbar() is False
    assert s.image_controls() == (300, True)
    assert s.stats_pane() is True
    assert s.stats_sizes() == (700, 200)
    assert s.export_format() == "npy"
    assert s.export_row_numbers() is False
    assert s.export_header() is False


def test_image_controls_validate_each_part(tmp_path: Path) -> None:
    ini = tmp_path / "settings.ini"
    cases = [
        ("controls_width=159\ncontrols_collapsed=true\n", (220, True)),
        ("controls_width=641\n", (220, False)),
        ("controls_width=narrow\ncontrols_collapsed=false\n", (220, False)),
        ("controls_width=160\ncontrols_collapsed=maybe\n", (160, False)),
        ("controls_width=640\ncontrols_collapsed=1\n", (640, True)),
    ]
    for text, expected in cases:
        write_ini(ini, "[image]\n" + text)
        assert Settings(ini).image_controls() == expected, text


@pytest.mark.parametrize(
    ("width", "stored"),
    [(0, 160), (-40, 160), (159, 160), (160, 160), (333, 333), (640, 640), (641, 640),
     (10**12, 640)],
)  # fmt: skip
def test_set_image_controls_clamps_the_width(settings: Settings, width: int, stored: int) -> None:
    """A splitter reports 0 for a collapsed panel: the width is clamped, never refused."""
    settings.set_image_controls(width, collapsed=width <= 0)
    assert settings.image_controls() == (stored, width <= 0)


@pytest.mark.parametrize(
    ("grid", "pane", "stored"),
    [(600, 0, (600, 1)), (0, 0, (1, 1)), (-5, 160, (1, 160)), (9_000, 160, (BELOW_SIZE_MAX, 160)),
     (1, 1, (1, 1)), (BELOW_SIZE_MAX, 2, (BELOW_SIZE_MAX, 2))],
)  # fmt: skip
def test_set_stats_sizes_clamps_into_the_valid_range(
    tmp_path: Path, grid: int, pane: int, stored: tuple[int, int]
) -> None:
    """A collapsed pane (0) is kept as 1 px, so the restored splitter keeps it collapsed."""
    ini = tmp_path / "settings.ini"
    s = Settings(ini)
    s.set_stats_sizes(grid, pane)
    assert s.stats_sizes() == stored
    s.sync()
    assert read_in_subprocess(ini)["stats_sizes"] == list(stored)


@pytest.mark.parametrize(
    ("setter", "args"),
    [
        ("set_dataset_tab", ("Image",)),
        ("set_dataset_tab", ("images",)),
        ("set_image_colormap", ("jet",)),
        ("set_image_colormap", ("Viridis",)),
        ("set_image_colormap", (None,)),
        ("set_image_contrast", ("visible",)),
        ("set_image_contrast", ("custom",)),
        ("set_image_contrast", ("Auto",)),
        ("set_image_controls", (220.0, False)),
        ("set_image_controls", ("220", False)),
        ("set_image_controls", (True, False)),
        ("set_stats_sizes", (600.0, 160)),
        ("set_stats_sizes", (600, "160")),
        ("set_stats_sizes", (None, 160)),
        ("set_data_export_dir", ("relative/folder",)),
        ("set_data_export_dir", ("/bad\0path",)),
        ("set_data_export_dir", (None,)),
        ("set_data_export_dir", (Path("/tmp"),)),
        ("set_export_format", ("xlsx",)),
        ("set_export_format", ("CSV",)),
        ("set_export_format", (None,)),
    ],
)
def test_m5a_setters_refuse_bad_values(
    settings: Settings, setter: str, args: tuple[Any, ...]
) -> None:
    with pytest.raises(ValueError, match=r"unknown|invalid|outside"):
        getattr(settings, setter)(*args)
    settings.sync()
    assert read_in_subprocess(settings.path) == DEFAULTS  # nothing was written


def test_m5a_setters_accept_numpy_values(settings: Settings) -> None:
    settings.set_image_controls(np.int16(200), np.bool_(True))  # type: ignore[arg-type]
    settings.set_stats_sizes(np.intp(500), np.int64(250))  # type: ignore[arg-type]
    settings.set_image_colormap(np.str_("magma"))  # type: ignore[arg-type]
    settings.set_export_format(np.str_("npy"))  # type: ignore[arg-type]
    settings.set_export_header(np.bool_(False))  # type: ignore[arg-type]
    settings.sync()
    got = read_in_subprocess(settings.path)
    assert got["image_controls"] == [200, True]
    assert got["stats_sizes"] == [500, 250]
    assert got["image_colormap"] == "magma"
    assert got["export_format"] == "npy"
    assert got["export_header"] is False


def test_data_export_dir_is_its_own_existing_folder(tmp_path: Path) -> None:
    """``export/dir`` (data exports) and ``plot/export_dir`` (PNG exports) are separate keys;
    each reads as ``""`` once its folder is gone (the dialog then starts in Documents)."""
    ini = tmp_path / "settings.ini"
    data_folder = tmp_path / "csv"
    png_folder = tmp_path / "png"
    data_folder.mkdir()
    png_folder.mkdir()
    s = Settings(ini)
    s.set_data_export_dir(str(data_folder))
    assert (s.data_export_dir(), s.export_dir()) == (str(data_folder), "")
    s.set_export_dir(str(png_folder))
    assert (s.data_export_dir(), s.export_dir()) == (str(data_folder), str(png_folder))
    s.sync()
    got = read_in_subprocess(ini)
    assert (got["data_export_dir"], got["export_dir"]) == (str(data_folder), str(png_folder))
    lines = ini.read_text("utf-8").splitlines()
    assert f"dir={ini_text(str(data_folder))}" in lines
    assert f"export_dir={ini_text(str(png_folder))}" in lines
    data_folder.rmdir()  # gone since it was chosen
    assert (s.data_export_dir(), s.export_dir()) == ("", str(png_folder))
    data_folder.write_text("now a file", encoding="utf-8")
    assert s.data_export_dir() == ""
    data_folder.unlink()
    data_folder.mkdir()  # back again: remembered
    assert Settings(ini).data_export_dir() == str(data_folder)
    s.set_data_export_dir("")  # forget it
    assert s.data_export_dir() == ""
    assert s.export_dir() == str(png_folder)


def test_m5a_keys_of_a_corrupt_file_read_as_defaults(tmp_path: Path) -> None:
    ini = tmp_path / "settings.ini"
    ini.write_bytes(b"[image\ncolormap=gray\n[export\nformat=npy\n[center\ndataset_tab=image\n")
    s = Settings(ini)
    assert not s.status_ok()
    assert _read_back_m5a(s) == {"dataset_tab": "data", **M5A_DEFAULTS}


def test_image_colormap_names_match_the_image_model() -> None:
    """The stored colormap names are the Image tab's ``ColormapName`` (``ui/image/model.py``,
    Milestone 5a wave 2; skipped until it exists)."""
    model = pytest.importorskip("tinyh5.ui.image.model")
    assert get_args(ImageColormap) == get_args(model.ColormapName.__value__)
    assert set(get_args(ImageColormap)) == set(model.COLORMAP_TEXTS)
    assert set(get_args(ImageContrast)) < set(model.CONTRAST_TEXTS)


# -- Milestone 5b: memory, cache folder, prefetch, search and the dialog (contract 4.6) ---------
def exact(text: str) -> str:
    """A ``match=`` pattern for exactly ``text``."""
    return f"^{re.escape(text)}$"


def _m5b_values(folder: Path) -> list[dict[str, Any]]:
    """Five sets of accepted values of the eight 5b keys as a fresh process reads them. Budgets
    stay within 128-512 MiB, which every computer accepts (the upper bound is at least 512 MiB),
    because the subprocess checks them against this computer's own memory ceiling; cache
    folders need not exist (no file-system check when read)."""
    return [
        {
            "budget_bytes": 512 * MiB,
            "cache_dir": str(folder / "données é, 数据; #2"),
            "prefetch_screens": 0,
            "search_attr_names": True,
            "search_attr_values": True,
            "search_sizes": [1, 1],
            "search_shown": True,
            "settings_page": "memory",
        },
        {
            "budget_bytes": 128 * MiB,
            "cache_dir": str(folder / "missing" / "cache"),
            "prefetch_screens": 2,
            "search_attr_names": False,
            "search_attr_values": True,
            "search_sizes": [BELOW_SIZE_MAX, BELOW_SIZE_MAX],
            "search_shown": False,
            "settings_page": "search",
        },
        {
            "budget_bytes": 0,
            "cache_dir": "",
            "prefetch_screens": 4,
            "search_attr_names": True,
            "search_attr_values": False,
            "search_sizes": [600, 2],
            "search_shown": True,
            "settings_page": "export",
        },
        {
            "budget_bytes": 300 * MiB + 1,
            "cache_dir": str(folder),
            "prefetch_screens": 1,
            "search_attr_names": False,
            "search_attr_values": False,
            "search_sizes": [3_000, 4_500],
            "search_shown": False,
            "settings_page": "cache",
        },
        {
            "budget_bytes": 256 * MiB,
            "cache_dir": str(folder / ("x" * 200)),
            "prefetch_screens": 2,
            "search_attr_names": True,
            "search_attr_values": True,
            "search_sizes": [420, 240],
            "search_shown": True,
            "settings_page": "image",
        },
    ]


def _store_m5b(s: Settings, values: dict[str, Any]) -> None:
    """Write ``values`` (keys as in the subprocess reader) through the public setters."""
    s.set_budget_bytes(values["budget_bytes"])
    s.set_cache_dir(values["cache_dir"])
    s.set_prefetch_screens(values["prefetch_screens"])
    s.set_search_attr_names(values["search_attr_names"])
    s.set_search_attr_values(values["search_attr_values"])
    s.set_search_sizes(*values["search_sizes"])
    s.set_search_shown(values["search_shown"])
    s.set_settings_page(values["settings_page"])


def _read_back_m5b(s: Settings) -> dict[str, Any]:
    """The eight keys as this process reads them (same shapes as the subprocess reader)."""
    return {
        "budget_bytes": s.budget_bytes(),
        "cache_dir": s.cache_dir(),
        "prefetch_screens": s.prefetch_screens(),
        "search_attr_names": s.search_attr_names(),
        "search_attr_values": s.search_attr_values(),
        "search_sizes": list(s.search_sizes()),
        "search_shown": s.search_shown(),
        "settings_page": s.settings_page(),
    }


def test_m5b_defaults(settings: Settings) -> None:
    """Contract 4.6: the names, ranges and defaults of the eight keys."""
    assert get_args(SettingsPage) == (
        "general", "memory", "cache", "data", "plot", "image", "export", "search"
    )  # fmt: skip
    assert settings.budget_bytes() == DEFAULT_BUDGET_BYTES == 0
    assert settings.cache_dir() == DEFAULT_CACHE_DIR == ""
    assert settings.prefetch_screens() == DEFAULT_PREFETCH_SCREENS == 1
    assert settings.search_attr_names() is DEFAULT_SEARCH_ATTR_NAMES is False
    assert settings.search_attr_values() is DEFAULT_SEARCH_ATTR_VALUES is False
    assert settings.search_sizes() == DEFAULT_SEARCH_SIZES == (420, 240)
    assert settings.search_shown() is DEFAULT_SEARCH_SHOWN is False
    assert settings.settings_page() == DEFAULT_SETTINGS_PAGE == "general"
    assert _read_back_m5b(settings) == M5B_DEFAULTS
    assert settings_module.SETTINGS_VERSION == 1  # new keys only
    assert not settings.path.exists()  # reading never creates the file


@pytest.mark.parametrize("index", range(5))
def test_m5b_keys_round_trip_through_a_subprocess(tmp_path: Path, index: int) -> None:
    """The eight keys survive a restart with their types (INI loses them [S14]), each set read
    back in this process too; they write nothing else."""
    ini = tmp_path / "settings.ini"
    chosen = _m5b_values(tmp_path)[index]
    s = Settings(ini)
    _store_m5b(s, chosen)
    assert _read_back_m5b(s) == chosen
    s.sync()
    got = read_in_subprocess(ini)
    assert {key: got[key] for key in chosen} == chosen
    for key in ("search_attr_names", "search_attr_values", "search_shown"):
        assert type(got[key]) is bool
    for key in ("budget_bytes", "prefetch_screens"):
        assert type(got[key]) is int
    assert [type(v) for v in got["search_sizes"]] == [int, int]
    others = {key: value for key, value in DEFAULTS.items() if key not in chosen}
    assert {key: got[key] for key in others} == others


def test_m5b_keys_are_stored_as_plain_values(tmp_path: Path) -> None:
    ini = tmp_path / "settings.ini"
    folder = tmp_path / "cache folder"
    s = Settings(ini)
    s.set_budget_bytes(512 * MiB)
    s.set_cache_dir(str(folder))
    s.set_prefetch_screens(4)
    s.set_search_attr_names(True)
    s.set_search_attr_values(False)
    s.set_search_sizes(500, 200)
    s.set_search_shown(True)
    s.set_settings_page("plot")
    s.sync()
    lines = ini.read_text("utf-8").splitlines()
    for line in (
        "[memory]",
        "budget_bytes=536870912",
        "[cache]",
        f"dir={ini_text(str(folder))}",
        "[grid]",
        "prefetch_screens=4",
        "[search]",
        "attr_names=true",
        "attr_values=false",
        "[sidebar]",
        "search_sizes=500, 200",
        "search_shown=true",
        "[settings]",
        "page=plot",
    ):
        assert line in lines, line
    assert not folder.exists()  # storing a folder creates nothing


@pytest.mark.parametrize(
    ("section", "line", "key"),
    [
        ("memory", "budget_bytes=abc", "budget_bytes"),
        ("memory", "budget_bytes=536870912.0", "budget_bytes"),
        ("memory", "budget_bytes=-536870912", "budget_bytes"),
        ("memory", "budget_bytes=134217727", "budget_bytes"),  # 1 byte below 128 MiB
        ("memory", "budget_bytes=1", "budget_bytes"),
        ("memory", f"budget_bytes={2**80}", "budget_bytes"),  # above any computer's bound
        ("memory", "budget_bytes=true", "budget_bytes"),
        ("memory", "budget_bytes=536870912, 1", "budget_bytes"),  # a list
        ("cache", "dir=relative/folder", "cache_dir"),
        ("cache", "dir=12", "cache_dir"),
        ("cache", "dir=~/cache", "cache_dir"),
        ("cache", "dir=/a, /b", "cache_dir"),  # a list
        ("grid", "prefetch_screens=3", "prefetch_screens"),
        ("grid", "prefetch_screens=8", "prefetch_screens"),
        ("grid", "prefetch_screens=-1", "prefetch_screens"),
        ("grid", "prefetch_screens=one", "prefetch_screens"),
        ("grid", "prefetch_screens=2.0", "prefetch_screens"),
        ("grid", "prefetch_screens=", "prefetch_screens"),
        ("search", "attr_names=maybe", "search_attr_names"),
        ("search", "attr_values=2", "search_attr_values"),
        ("sidebar", "search_sizes=420", "search_sizes"),
        ("sidebar", "search_sizes=420, 240, 100", "search_sizes"),
        ("sidebar", "search_sizes=0, 240", "search_sizes"),
        ("sidebar", "search_sizes=420, -1", "search_sizes"),
        ("sidebar", "search_sizes=420, 8001", "search_sizes"),
        ("sidebar", "search_sizes=a, b", "search_sizes"),
        ("sidebar", "search_shown=yes", "search_shown"),
        ("settings", "page=General", "settings_page"),  # names are case-sensitive
        ("settings", "page=advanced", "settings_page"),
        ("settings", "page=", "settings_page"),
        ("settings", "page=memory, cache", "settings_page"),  # a list
        ("grid", "budget_bytes=536870912", "budget_bytes"),  # the wrong section
        ("search", "dir=/abs/cache", "cache_dir"),
        ("panels", "search_shown=true", "search_shown"),
    ],
)
def test_m5b_bad_values_read_as_defaults(tmp_path: Path, section: str, line: str, key: str) -> None:
    ini = tmp_path / "settings.ini"
    write_ini(ini, f"[{section}]\n{line}\n")
    s = Settings(ini)
    got = getattr(s, key)()
    assert (list(got) if isinstance(got, tuple) else got) == DEFAULTS[key]
    assert s.status_ok()
    assert read_in_subprocess(ini)[key] == DEFAULTS[key]


def test_m5b_values_written_by_hand(tmp_path: Path) -> None:
    ini = tmp_path / "settings.ini"
    cache_dir = absolute_path("/Volumes/Data Disk/TinyH5 cache")
    escaped = cache_dir.replace("\\", "\\\\")  # INI escapes: a backslash is written twice
    write_ini(
        ini,
        "[memory]\nbudget_bytes= 268435456 \n"
        f"[cache]\ndir={escaped}\n"
        "[grid]\nprefetch_screens= 4 \n"
        "[search]\nattr_names=1\nattr_values=TRUE\n"
        "[sidebar]\nsearch_sizes= 700 , 200\nsearch_shown=0\n"
        "[settings]\npage=search\n",
    )
    s = Settings(ini)
    assert s.budget_bytes() == 256 * MiB
    assert s.cache_dir() == cache_dir
    assert s.prefetch_screens() == 4
    assert s.search_attr_names() is True
    assert s.search_attr_values() is True
    assert s.search_sizes() == (700, 200)
    assert s.search_shown() is False
    assert s.settings_page() == "search"


CEILINGS = [1 * GiB, 4 * GiB, 8 * GiB, 64 * GiB]


@pytest.mark.parametrize("ceiling", CEILINGS)
def test_budget_bounds_follow_the_memory_ceiling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ceiling: int
) -> None:
    """The settings matrix of 8.1.2: at ceilings of 1, 4, 8 and 64 GiB the stored budget is 0
    or a total within ``preferences.budget_bounds`` (looked up at each call); the setter refuses
    the totals just outside with 5.3's message, and accepts 0, both ends and numpy ints."""
    monkeypatch.setattr(sysmem, "memory_ceiling_bytes", lambda: ceiling)
    lo, hi = preferences.budget_bounds(ceiling)
    assert lo == 128 * MiB
    assert hi == max(512 * MiB, ceiling * 3 // 4)
    message = f"Enter a budget between 128 MB and {preferences.mb_text(hi)}."
    s = Settings(tmp_path / "settings.ini")
    for value in (lo, hi, (lo + hi) // 2, 0):
        s.set_budget_bytes(value)
        assert s.budget_bytes() == value
    s.set_budget_bytes(np.int64(hi))  # type: ignore[arg-type]
    assert s.budget_bytes() == hi
    for value in (lo - 1, hi + 1, -1, 1):
        with pytest.raises(ValueError, match=exact(message)):
            s.set_budget_bytes(value)
        assert s.budget_bytes() == hi  # nothing written
    # a value stored on this computer, read on a computer with less memory: automatic
    smaller = ceiling // 2
    monkeypatch.setattr(sysmem, "memory_ceiling_bytes", lambda: smaller)
    expected = hi if hi <= preferences.budget_bounds(smaller)[1] else 0
    assert s.budget_bytes() == expected
    monkeypatch.setattr(sysmem, "memory_ceiling_bytes", lambda: ceiling)
    assert s.budget_bytes() == hi


def test_the_budget_bound_of_this_computer_reads_in_a_subprocess(tmp_path: Path) -> None:
    """A fresh process checks the stored budget against its own memory ceiling: the largest
    total this computer accepts survives a restart."""
    ini = tmp_path / "settings.ini"
    s = Settings(ini)
    _lo, hi = preferences.budget_bounds(sysmem.memory_ceiling_bytes())
    s.set_budget_bytes(hi)
    s.sync()
    assert read_in_subprocess(ini)["budget_bytes"] == hi


@pytest.mark.parametrize(
    ("grid", "results", "stored"),
    [(420, 0, (420, 1)), (0, 0, (1, 1)), (-5, 240, (1, 240)), (9_000, 240, (BELOW_SIZE_MAX, 240)),
     (1, 1, (1, 1)), (BELOW_SIZE_MAX, 2, (BELOW_SIZE_MAX, 2))],
)  # fmt: skip
def test_set_search_sizes_clamps_into_the_valid_range(
    tmp_path: Path, grid: int, results: int, stored: tuple[int, int]
) -> None:
    """A layout setter clamps (a collapsed pane is kept as 1 px), never refuses a number."""
    ini = tmp_path / "settings.ini"
    s = Settings(ini)
    s.set_search_sizes(grid, results)
    assert s.search_sizes() == stored
    s.sync()
    assert read_in_subprocess(ini)["search_sizes"] == list(stored)


@pytest.mark.parametrize(
    ("setter", "args", "message"),
    [
        ("set_budget_bytes", (512.0 * MiB,), "invalid memory budget"),
        ("set_budget_bytes", ("536870912",), "invalid memory budget"),
        ("set_budget_bytes", (True,), "invalid memory budget"),
        ("set_budget_bytes", (None,), "invalid memory budget"),
        ("set_budget_bytes", (127 * MiB,), "Enter a budget between 128 MB and "),
        ("set_budget_bytes", (2**80,), "Enter a budget between 128 MB and "),
        ("set_budget_bytes", (-1,), "Enter a budget between 128 MB and "),
        ("set_cache_dir", ("relative/folder",), "Enter an absolute folder path."),
        ("set_cache_dir", ("/bad\0path",), "Enter an absolute folder path."),
        ("set_cache_dir", ("~/cache",), "Enter an absolute folder path."),
        ("set_cache_dir", (None,), "invalid cache folder"),
        ("set_cache_dir", (Path("/tmp"),), "invalid cache folder"),
        ("set_cache_dir", (b"/tmp",), "invalid cache folder"),
        ("set_prefetch_screens", (3,), "Choose Off, 1 screen, 2 screens or 4 screens."),
        ("set_prefetch_screens", (-1,), "Choose Off, 1 screen, 2 screens or 4 screens."),
        ("set_prefetch_screens", (1.0,), "invalid prefetch screens"),
        ("set_prefetch_screens", (True,), "invalid prefetch screens"),
        ("set_prefetch_screens", ("2",), "invalid prefetch screens"),
        ("set_search_sizes", (420.0, 240), "invalid tree height"),
        ("set_search_sizes", (420, "240"), "invalid search results height"),
        ("set_search_sizes", (None, 240), "invalid tree height"),
        ("set_settings_page", ("General",), "unknown settings page"),
        ("set_settings_page", ("advanced",), "unknown settings page"),
        ("set_settings_page", (None,), "unknown settings page"),
    ],
)
def test_m5b_setters_refuse_bad_values(
    settings: Settings, setter: str, args: tuple[Any, ...], message: str
) -> None:
    with pytest.raises(ValueError, match=f"^{re.escape(message)}"):
        getattr(settings, setter)(*args)
    settings.sync()
    assert read_in_subprocess(settings.path) == DEFAULTS  # nothing was written


def test_m5b_setters_accept_numpy_values(settings: Settings, tmp_path: Path) -> None:
    settings.set_budget_bytes(np.uint64(256 * MiB))  # type: ignore[arg-type]
    settings.set_cache_dir(np.str_(str(tmp_path / "np")))
    settings.set_prefetch_screens(np.int8(2))  # type: ignore[arg-type]
    settings.set_search_attr_names(np.bool_(True))  # type: ignore[arg-type]
    settings.set_search_sizes(np.intp(500), np.int64(250))  # type: ignore[arg-type]
    settings.set_settings_page(np.str_("data"))  # type: ignore[arg-type]
    settings.sync()
    got = read_in_subprocess(settings.path)
    assert got["budget_bytes"] == 256 * MiB
    assert got["cache_dir"] == str(tmp_path / "np")
    assert got["prefetch_screens"] == 2
    assert got["search_attr_names"] is True
    assert got["search_sizes"] == [500, 250]
    assert got["settings_page"] == "data"


def test_cache_dir_is_read_without_the_file_system(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The cache folder is checked on the I/O thread at start (3.5.3, rule 71), never by
    ``Settings``: a stored folder that does not exist (an unmounted volume) reads as stored,
    with no stat, and ``""`` forgets it."""
    ini = tmp_path / "settings.ini"
    missing = str(tmp_path / "unmounted" / "cache")
    s = Settings(ini)
    s.set_cache_dir(missing)
    s.sync()

    def refuse(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("Settings touched the file system for cache/dir")

    with monkeypatch.context() as m:
        for name in ("exists", "isdir", "isfile", "realpath"):
            m.setattr(os.path, name, refuse)
        assert s.cache_dir() == missing
        s.set_cache_dir("")
        assert s.cache_dir() == ""
        s.set_cache_dir(missing)
    assert Settings(ini).cache_dir() == missing
    assert not (tmp_path / "unmounted").exists()


def test_settings_page_names_follow_the_dialog_order(tmp_path: Path) -> None:
    """5.3's page list order; each name round-trips, nothing else does."""
    ini = tmp_path / "settings.ini"
    s = Settings(ini)
    for page in get_args(SettingsPage):
        s.set_settings_page(page)
        assert s.settings_page() == page
    s.sync()
    assert read_in_subprocess(ini)["settings_page"] == "search"


def test_m5b_keys_of_a_corrupt_file_read_as_defaults(tmp_path: Path) -> None:
    ini = tmp_path / "settings.ini"
    ini.write_bytes(
        b"[memory\nbudget_bytes=536870912\n[grid\nprefetch_screens=4\n[settings\npage=cache\n"
    )
    s = Settings(ini)
    assert not s.status_ok()
    assert _read_back_m5b(s) == M5B_DEFAULTS


def test_the_moved_bounds_are_re_exported() -> None:
    """``DENSITY_THRESHOLD_MIN``/``MAX`` and ``CACHE_CAP_MAX_BYTES`` live in the Qt-free
    ``preferences`` (R6) and ``settings.py`` re-exports them (5b 4.2.4, M13)."""
    for name in ("DENSITY_THRESHOLD_MIN", "DENSITY_THRESHOLD_MAX", "CACHE_CAP_MAX_BYTES"):
        assert getattr(settings_module, name) is getattr(preferences, name)
        assert name in settings_module.__all__
    assert (DENSITY_THRESHOLD_MIN, DENSITY_THRESHOLD_MAX) == (
        preferences.DENSITY_THRESHOLD_MIN,
        preferences.DENSITY_THRESHOLD_MAX,
    )
    assert CACHE_CAP_MAX_BYTES is preferences.CACHE_CAP_MAX_BYTES
    for name in settings_module.__all__:
        assert hasattr(settings_module, name), name
