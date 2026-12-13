"""RecentFiles: ordered, deduplicated, at most ten absolute paths (contract 4.13, 8.1)."""

from __future__ import annotations

import ntpath
import os
from pathlib import Path

import pytest

from tinyh5.services.recent import MAX_RECENT, RecentEntry, RecentFiles
from tinyh5.services.settings import Settings

ODD_NAMES = ["données é 数据.h5", "a, b.h5", "semi;colon.h5", "hash#tag.h5", "😀 emoji.h5"]


def test_twelve_adds_keep_the_ten_most_recent(tmp_path: Path) -> None:
    recent = RecentFiles()
    paths = [str(tmp_path / f"f{i:02d}.h5") for i in range(12)]
    for p in paths:
        result = recent.add(p)
    assert MAX_RECENT == 10
    assert result == list(reversed(paths))[:10]
    assert recent.paths() == result
    assert len(recent) == 10


def test_re_adding_moves_to_front_without_duplicates(tmp_path: Path) -> None:
    a, b, c = (str(tmp_path / n) for n in ("a.h5", "b.h5", "c.h5"))
    recent = RecentFiles([a, b, c])
    assert recent.add(c) == [c, a, b]
    assert recent.add(b) == [b, c, a]
    assert recent.add(os.path.join(str(tmp_path), "x", "..", "a.h5")) == [a, b, c]


def test_dedupe_uses_normcase(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Windows' normcase folds case and slashes; patch it in so the rule is tested on every OS.
    monkeypatch.setattr(os.path, "normcase", ntpath.normcase)
    recent = RecentFiles()
    first = str(tmp_path / "Data" / "Run.H5")
    recent.add(first)
    second = str(tmp_path / "data" / "run.h5")
    assert recent.add(second) == [second]
    assert recent.remove(str(tmp_path / "DATA" / "RUN.h5")) == []


def test_paths_are_made_absolute(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    recent = RecentFiles()
    assert recent.add("rel.h5") == [str(tmp_path / "rel.h5")]
    assert recent.remove("./rel.h5") == []


def test_constructor_dedupes_caps_and_skips_invalid(tmp_path: Path) -> None:
    paths = [str(tmp_path / f"{i}.h5") for i in range(15)]
    recent = RecentFiles(["", paths[0], paths[0], "bad\0path", *paths[1:]])
    assert recent.paths() == paths[:10]


def test_invalid_values_change_nothing(tmp_path: Path) -> None:
    a = str(tmp_path / "a.h5")
    recent = RecentFiles([a])
    assert recent.add("") == [a]
    assert recent.add("x\0y") == [a]
    assert recent.remove("") == [a]
    assert recent.remove(str(tmp_path / "missing.h5")) == [a]


def test_paths_returns_a_copy(tmp_path: Path) -> None:
    recent = RecentFiles([str(tmp_path / "a.h5")])
    recent.paths().clear()
    assert len(recent.paths()) == 1


def test_odd_names_round_trip_through_settings(tmp_path: Path) -> None:
    folder = tmp_path / "folder with spaces, commas; and #"
    recent = RecentFiles()
    for name in ODD_NAMES:
        recent.add(str(folder / name))
    ini = tmp_path / "settings.ini"
    s = Settings(ini)
    s.set_recent(recent.paths())
    s.sync()
    restored = RecentFiles(Settings(ini).recent())
    assert restored.paths() == recent.paths()
    assert restored.paths()[0].endswith("😀 emoji.h5")


def test_long_path_round_trips(tmp_path: Path) -> None:
    long_path = str(tmp_path / ("x" * 200) / ("y" * 200) / "file.h5")
    recent = RecentFiles()
    recent.add(long_path)
    ini = tmp_path / "settings.ini"
    s = Settings(ini)
    s.set_recent(recent.paths())
    s.sync()
    assert Settings(ini).recent() == [long_path]


def test_recent_entry() -> None:
    entry = RecentEntry("/a.h5", None)
    assert entry.exists is None
    assert entry == RecentEntry("/a.h5", None)
    with pytest.raises(AttributeError):
        entry.exists = True  # type: ignore[misc]
