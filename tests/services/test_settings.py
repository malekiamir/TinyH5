"""Settings over one INI file: typed round trips across processes, validation, corruption
(contract 4.13, 8.1) [S13][S14][S15]; the six Milestone 3 keys (M3 contract 4.2.12, 8.1.2);
AppPaths."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, get_args

import platformdirs
import pytest
from PySide6.QtCore import QByteArray, QSettings

from tinyh5.services import cells
from tinyh5.services import settings as settings_module
from tinyh5.services.paths import APP_DIR_ENV, AppPaths
from tinyh5.services.settings import (
    DEFAULT_DATASET_TAB,
    DEFAULT_FLOAT_DECIMALS,
    DEFAULT_FLOAT_FORMAT,
    DEFAULT_INT_FORMAT,
    DEFAULT_LAST_WIDTHS,
    DEFAULT_PIN_INDEX,
    DEFAULT_THOUSANDS_SEPARATOR,
    FLOAT_DECIMALS_MAX,
    SETTINGS_VERSION,
    Settings,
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
        "dataset_tab=plot\n",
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
    "dataset_tab": ["data", "summary"],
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
        ("set_dataset_tab", "plot"),
    ],
)
def test_m3_setters_refuse_unknown_values(settings: Settings, setter: str, value: object) -> None:
    with pytest.raises(ValueError, match=r"unknown|invalid|outside"):
        getattr(settings, setter)(value)
    settings.sync()
    assert read_in_subprocess(settings.path) == DEFAULTS  # nothing was written


def test_m3_decimals_accept_numpy_integers(settings: Settings) -> None:
    import numpy as np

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
