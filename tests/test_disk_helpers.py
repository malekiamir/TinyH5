"""The free-disk helpers of ``tests/conftest.py`` (M5a rule 61, 13 L-4): ``free_disk_bytes``
names the volume of a folder a test is about to create, and ``require_free_disk`` skips with
both sizes unless the volume has room, adding the export's 1 GiB margin when asked."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any, NamedTuple

import pytest

from tests.conftest import free_disk_bytes, require_free_disk
from tinyh5.services.export_types import EXPORT_FREE_MARGIN

GiB = 1 << 30


class _Usage(NamedTuple):
    total: int
    used: int
    free: int


def _patch_free(monkeypatch: pytest.MonkeyPatch, free: int) -> list[Path]:
    """``shutil.disk_usage`` answering ``free`` free bytes; returns the folders it was asked."""
    asked: list[Path] = []

    def usage(path: Any) -> _Usage:
        asked.append(Path(path))
        return _Usage(100 * GiB, 100 * GiB - free, free)

    monkeypatch.setattr(shutil, "disk_usage", usage)
    return asked


def test_free_disk_bytes_asks_the_nearest_existing_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = int(shutil.disk_usage(tmp_path).free)
    assert abs(free_disk_bytes(tmp_path) - real) < 256 * 2**20  # the same volume
    asked = _patch_free(monkeypatch, 7 * GiB)
    assert free_disk_bytes(tmp_path / "not" / "yet" / "made.csv") == 7 * GiB
    assert asked == [tmp_path.absolute()]
    assert not (tmp_path / "not").exists()


def test_require_free_disk_returns_the_free_bytes_when_there_is_room(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_free(monkeypatch, 3 * GiB)
    assert require_free_disk(tmp_path, 3 * GiB, what="a test file") == 3 * GiB
    assert require_free_disk(tmp_path, -5, what="nothing") == 3 * GiB
    assert require_free_disk(tmp_path, 2 * GiB, what="an export", export=True) == 3 * GiB


#: (free bytes, nbytes, export, the needed and the free size as the reason names them)
SKIP_CASES: list[tuple[int, int, bool, str, str]] = [
    (2 * GiB, 3 * GiB, False, "3.00 GiB", "2.00 GiB"),
    # an export also needs EXPORT_FREE_MARGIN (1 GiB) beyond its size (rule 53)
    (3 * GiB - 1, 2 * GiB, True, "3.00 GiB", "3.00 GiB"),
    (GiB, 512 * 2**20, True, "1.50 GiB", "1.00 GiB"),
]


@pytest.mark.parametrize("case", SKIP_CASES)
def test_require_free_disk_skips_naming_what_and_both_sizes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: tuple[int, int, bool, str, str]
) -> None:
    free, nbytes, export, need_text, free_text = case
    assert GiB == EXPORT_FREE_MARGIN
    _patch_free(monkeypatch, free)
    with pytest.raises(pytest.skip.Exception) as info:
        require_free_disk(tmp_path / "out.csv", nbytes, what="the 1 GB CSV", export=export)
    text = str(info.value)
    assert text.startswith(f"the 1 GB CSV needs {need_text} free on the volume of "), text
    assert str(tmp_path / "out.csv") in text
    assert text.endswith(f"it has {free_text}"), text
