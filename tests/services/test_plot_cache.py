"""The plot's disk cache (contract 3.9, 4.2.5, 8.1.2 ``test_plot_cache.py``).

``CacheKey`` names are content-addressed and stable; ``PlotCache`` looks up with an mtime touch,
decides with the cap, the per-file quarter and the free-space floor, commits with
``os.replace``, deletes older versions of a column, evicts least recently used files to the cap,
reports its size, clears, and cleans up temporaries by age and by pid. Every method except
``temp_path`` tolerates vanished files, failed removals, failed renames and read-only folders
without raising. Three spawned processes racing on one folder leave only valid files (the port
of ``$M4/probe-scan/cachedir.py`` [SC20]). Milestone 5b (W1-D, 3.5.3, 4.2.5): ``clear_root``,
``drop`` and ``check_cache_dir``.
"""

from __future__ import annotations

import ast
import contextlib
import dataclasses
import errno
import json
import logging
import os
import pickle
import random
import re
import shutil
import subprocess
import sys
import time
import traceback
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Final, NamedTuple

import numpy as np
import pytest
from numpy.typing import NDArray

from tinyh5.core import decimate as d
from tinyh5.core import pyramidfile as pf
from tinyh5.core.stats import Moments
from tinyh5.core.util import GiB, KiB, MiB
from tinyh5.services import plot_cache as pc
from tinyh5.services.plot_cache import CacheKey, PlotCache
from tinyh5.services.preferences import (
    ABSOLUTE_FOLDER_TEXT,
    CACHE_FILE_TEXT,
    CACHE_INSIDE_TEXT,
    cache_dir_problem,
)

pytestmark = pytest.mark.filterwarnings("error")

REPO_ROOT: Final = Path(__file__).resolve().parents[2]
MODULE_FILE: Final = Path(pc.__file__)
LOGGER: Final = "tinyh5.services.plot_cache"
ENTRY_RE: Final = re.compile(r"[0-9a-f]{16}-[0-9a-f]{24}\.pyr")
TEMP_RE: Final = re.compile(r"([0-9a-f]{16}-[0-9a-f]{24}\.pyr)\.tmp\.([0-9]+)\.([0-9a-f]{8})")
BASE: Final = CacheKey(
    path="/data/run.h5",
    size=123_456,
    mtime_ns=1_700_000_000_123_456_789,
    dataset="/table",
    column="value|axis=0|index=0|part=value",
    dtype="float64",
    shape=(262_144,),
)
#: ``BASE.path`` as the key normalises it (``os.path.normpath``: Windows separators there).
BASE_PATH: Final = "\\data\\run.h5" if sys.platform == "win32" else "/data/run.h5"
#: ``BASE.name()``, computed independently with ``hashlib`` over strict JSON of the contract's
#: fields (3.9): a change of the naming scheme orphans every user's cache, so it is pinned. The
#: path is part of the name, so Windows (``BASE_PATH``) has its own (also seen on its CI runner).
BASE_NAME: Final = (
    "dfb85841efac99cf-ffdf1bdc00259010af9598a5.pyr"
    if sys.platform == "win32"
    else "342d96720ef07e3c-dfbcc91c68a099bc6bc9b529.pyr"
)
PAGE: Final = 64 * KiB
NOW: Final = time.time()


class FakeUsage(NamedTuple):
    """``shutil.disk_usage``'s result."""

    total: int
    used: int
    free: int


# ------------------------------------------------------------------------------ helpers
def _key(**changes: Any) -> CacheKey:
    return dataclasses.replace(BASE, **changes)


def _column_key(column: int, version: int = 0) -> CacheKey:
    """Columns differ in their prefix; versions of one column share it."""
    return _key(column=f"c{column}|axis=0|index=0|part=value", mtime_ns=10**18 + version)


def _set_mtime(path: Path, mtime: float) -> None:
    os.utime(path, (mtime, mtime))


def _entry(cache: PlotCache, key: CacheKey, nbytes: int = PAGE, *, mtime: float) -> Path:
    """A committed-looking file (the cache never parses files)."""
    cache.root.mkdir(parents=True, exist_ok=True)
    path = cache.root / key.name()
    path.write_bytes(b"\x01" * nbytes)
    _set_mtime(path, mtime)
    return path


def _temp(cache: PlotCache, key: CacheKey, pid: int, nbytes: int = PAGE, *, age_s: float) -> Path:
    path = cache.temp_path(key, pid)
    path.write_bytes(b"\x02" * nbytes)
    _set_mtime(path, time.time() - age_s)
    return path


def _names(root: Path) -> set[str]:
    return {p.name for p in root.iterdir()} if root.exists() else set()


def _warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        r.getMessage() for r in caplog.records if r.name == LOGGER and r.levelno >= logging.WARNING
    ]


def _real_file(cache: PlotCache, key: CacheKey, values: NDArray[Any]) -> Path:
    """A real cache file written as the worker does: temp_path, PyramidWriter, finish, commit."""
    n = len(values)
    writer = pf.PyramidWriter(
        str(cache.temp_path(key, os.getpid())),
        n,
        values.dtype,
        range(1, d.top_level(n) + 1),
        key.as_json(),
    )
    committed = False
    try:
        builder = d.PyramidBuilder(n, values.dtype)
        builder.feed(d.to_real(values))
        builder.finish()
        for delta in builder.take_deltas():
            writer.write(delta)
        moments = Moments()
        moments.update(values)
        writer.finish(moments.result(rows=n, exact=True), {"sorted": None, "first_break_row": None})
        assert cache.can_store(writer.nbytes)
        final = cache.commit(Path(writer.path), key)
        assert final is not None
        committed = True
        return final
    finally:
        if not committed:
            writer.abort()


@pytest.fixture
def cache(tmp_path: Path) -> PlotCache:
    return PlotCache(tmp_path / "cache" / pc.CACHE_SUBDIR, 1 * GiB, min_free=0)


@pytest.fixture
def no_permissions() -> None:
    if sys.platform == "win32":
        pytest.skip("Windows ignores folder permission bits")
    if os.geteuid() == 0:
        pytest.skip("root ignores folder permission bits")


# ------------------------------------------------------------------------------ constants and keys
def test_constants_are_the_contracts() -> None:
    assert pc.CACHE_SUBDIR == "pyramids"
    assert (pc.CACHE_CAP_DEFAULT, pc.CACHE_MIN_FREE_BYTES) == (1 << 30, 2 << 30)
    assert pc.CACHE_MIN_SCAN_S == 1.0
    assert pc.TEMP_MAX_AGE_S == 3_600.0
    assert pc.TEMP_LIVE_S == 60.0
    assert pc.IN_USE_PAUSES_S == (0.001, 0.004, 0.016)
    assert pc._WINDOWS is (sys.platform == "win32")
    assert set(pc.__all__) >= {
        "CACHE_SUBDIR", "CACHE_CAP_DEFAULT", "CACHE_MIN_FREE_BYTES", "CACHE_MIN_SCAN_S",
        "TEMP_MAX_AGE_S", "TEMP_LIVE_S", "IN_USE_PAUSES_S", "CacheKey", "PlotCache",
    }  # fmt: skip


def test_the_name_is_content_addressed_and_pinned() -> None:
    name = BASE.name()
    assert name == BASE_NAME
    assert ENTRY_RE.fullmatch(name)
    assert BASE.prefix() == name[:16]
    assert _key().name() == name  # deterministic


def test_the_name_changes_with_size_and_mtime_and_keeps_the_prefix() -> None:
    """Size and mtime are the file's version (``FileKey``): a changed file is a new name with
    the same 16-character prefix, so the commit of the new version deletes the old one."""
    names = {BASE.name()}
    for change in (
        {"size": BASE.size + 1},
        {"mtime_ns": BASE.mtime_ns + 1},
        {"dtype": "float32"},
        {"shape": (262_145,)},
        {"shape": (262_144, 1)},
    ):
        other = _key(**change)
        assert other.prefix() == BASE.prefix(), change
        assert other.name() not in names, change
        names.add(other.name())


@pytest.mark.parametrize(
    "change",
    [
        {"path": "/data/run2.h5"},
        {"dataset": "/table2"},
        {"column": "value|axis=0|index=0|part=abs"},
        {"column": "id|axis=0|index=0|part=value"},
        {"column": "value|axis=1|index=0,0|part=value"},
    ],
)
def test_another_column_has_another_prefix(change: dict[str, Any]) -> None:
    other = _key(**change)
    assert other.prefix() != BASE.prefix()
    assert other.name() != BASE.name()


def test_the_format_version_is_part_of_the_name(monkeypatch: pytest.MonkeyPatch) -> None:
    """A new file format invalidates every entry (the old files are then evicted as LRU)."""
    before = BASE.name()
    monkeypatch.setattr(pc, "FORMAT_VERSION", pf.FORMAT_VERSION + 1)
    after = BASE.name()
    assert after != before
    assert after[:16] == before[:16]


def test_keys_are_normalised_and_round_trip_through_json_and_pickle() -> None:
    key = CacheKey(
        path="/data/./sub/../run.h5",
        size=np.int64(123_456),  # type: ignore[arg-type]  # NumPy ints are accepted
        mtime_ns=np.uint64(1_700_000_000_123_456_789),  # type: ignore[arg-type]
        dataset="/table",
        column="value|axis=0|index=0|part=value",
        dtype="<f8",
        shape=(np.int64(262_144),),  # type: ignore[arg-type]
    )
    assert key == BASE
    assert hash(key) == hash(BASE)
    assert key.path == BASE_PATH
    assert key.dtype == "<f8"
    assert type(key.size) is int
    assert type(key.mtime_ns) is int
    assert all(type(s) is int for s in key.shape)
    doc = key.as_json()
    assert doc == {
        "path": BASE_PATH,
        "size": 123_456,
        "mtime_ns": 1_700_000_000_123_456_789,
        "dataset": "/table",
        "column": "value|axis=0|index=0|part=value",
        "dtype": "<f8",
        "shape": [262_144],
    }
    text = json.dumps(doc, allow_nan=False)  # strict JSON: the cache header stores it
    assert CacheKey.from_json(json.loads(text)) == key
    assert pickle.loads(pickle.dumps(key)) == key  # noqa: S301 (our own bytes)
    assert CacheKey.from_json({**doc, "shape": (262_144,)}) == key
    assert _key(dtype="uint8").dtype == "|u1"
    assert _key(dtype="uint64").dtype == "<u8"


def test_odd_text_round_trips(tmp_path: Path) -> None:
    """A lone surrogate (an undecodable file name), non-ASCII and a 5,044-character dataset
    path name a file, survive JSON and the cache header."""
    key = _key(path="/data/\udcff-mesures-été.h5", dataset="/deep" + "/ü" * 2_519)
    assert ENTRY_RE.fullmatch(key.name())
    assert CacheKey.from_json(json.loads(json.dumps(key.as_json()))) == key
    cache = PlotCache(tmp_path, 64 * MiB, min_free=0)
    final = _real_file(cache, key, np.arange(5_000.0))
    with pf.PyramidReader(str(final)) as reader:
        assert CacheKey.from_json(reader.header.key) == key


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"path": "relative/run.h5"}, "absolute"),
        ({"path": b"/data/run.h5"}, "string"),
        ({"size": -1}, "at least 0"),
        ({"size": True}, "integer"),
        ({"size": 1.0}, "integer"),
        ({"mtime_ns": 1.5}, "integer"),
        ({"dataset": None}, "string"),
        ({"column": 3}, "string"),
        ({"dtype": "no such dtype"}, "dtype"),
        ({"dtype": np.float64}, "string"),
        ({"dtype": "bool"}, "aggregation dtype"),
        ({"dtype": "<M8[ns]"}, "aggregation dtype"),
        ({"dtype": "c16"}, "aggregation dtype"),
        ({"dtype": "|V8"}, "aggregation dtype"),
        ({"shape": "10"}, "shape"),
        ({"shape": 10}, "shape"),
        ({"shape": (10, -1)}, "at least 0"),
        ({"shape": (10.0,)}, "integer"),
    ],
)
def test_bad_key_fields_are_refused(change: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _key(**change)


@pytest.mark.parametrize(
    ("doc", "message"),
    [
        ({}, "lacks path, size, mtime_ns"),
        ({"path": "/x.h5"}, "lacks size"),
        ([("path", "/x.h5")], "mapping"),
        ({**BASE.as_json(), "shape": "262144"}, "shape"),
        ({**BASE.as_json(), "size": "123456"}, "size must be an integer"),
        ({**BASE.as_json(), "mtime_ns": None}, "mtime_ns must be an integer"),
        ({**BASE.as_json(), "dtype": "|O"}, "dtype"),
    ],
)
def test_from_json_refuses_damaged_keys(doc: Any, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        CacheKey.from_json(doc)


# ------------------------------------------------------------------------------ construction
def test_construction_touches_nothing_on_disk(tmp_path: Path) -> None:
    root = tmp_path / "a" / "b" / pc.CACHE_SUBDIR
    cache = PlotCache(root)
    assert cache.root == root
    assert cache.cap == pc.CACHE_CAP_DEFAULT
    assert cache.min_free == pc.CACHE_MIN_FREE_BYTES
    assert cache.per_file_max() == pc.CACHE_CAP_DEFAULT // 4
    assert not (tmp_path / "a").exists()
    assert PlotCache(str(root), 0).per_file_max() == 0  # type: ignore[arg-type]  # str accepted
    with pytest.raises(ValueError, match="cap"):
        PlotCache(root, -1)
    with pytest.raises(ValueError, match="min_free"):
        PlotCache(root, 10, min_free=-1)


# ------------------------------------------------------------------------------ lookup
def test_lookup_touches_the_mtime_of_a_hit(cache: PlotCache) -> None:
    path = _entry(cache, BASE, mtime=1_000_000.0)
    before = time.time()
    assert cache.lookup(BASE) == path
    assert path.stat().st_mtime >= before - 2.0
    assert path.read_bytes() == b"\x01" * PAGE  # a touch, not a write


def test_lookup_misses_without_creating_anything(cache: PlotCache) -> None:
    assert cache.lookup(BASE) is None
    assert not cache.root.exists()
    _temp(cache, BASE, 4242, age_s=0)
    assert cache.lookup(BASE) is None  # a temporary of the key is not a hit
    (cache.root / _key(size=7).name()).mkdir()
    assert cache.lookup(_key(size=7)) is None  # a folder of the key's name is not a hit
    assert cache.lookup(_key(size=8)) is None


def test_lookup_on_a_volume_where_the_touch_fails(
    cache: PlotCache, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A read-only volume: an existing file is still a hit (logged), a missing one a miss."""
    path = _entry(cache, BASE, mtime=1_000_000.0)

    def read_only(*args: Any, **kwargs: Any) -> None:
        raise OSError(errno.EROFS, "Read-only file system")

    monkeypatch.setattr(os, "utime", read_only)
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        assert cache.lookup(BASE) == path
        assert cache.lookup(_key(size=1)) is None
    assert len(_warnings(caplog)) == 1
    assert path.stat().st_mtime == 1_000_000.0


def test_lru_by_mtime_keeps_every_touched_entry(cache: PlotCache) -> None:
    """[SC20]: 40 entries, 10 looked up, evicted to 10 entries: the 10 touched ones stay."""
    keys = [_column_key(c) for c in range(40)]
    for i, key in enumerate(keys):
        _entry(cache, key, mtime=1_000_000.0 + i)
    touched = random.Random(5).sample(keys, 10)
    for key in touched:
        assert cache.lookup(key) is not None
    cache.cap = 10 * PAGE
    assert cache.evict() == 30 * PAGE
    assert _names(cache.root) == {key.name() for key in touched}


# ------------------------------------------------------------------------------ temporaries
def test_temp_path_creates_the_folder_and_names_a_fresh_temporary(cache: PlotCache) -> None:
    first = cache.temp_path(BASE, 4242)
    second = cache.temp_path(BASE, 4242)
    assert cache.root.is_dir()
    assert first.parent == second.parent == cache.root
    assert first != second
    for path in (first, second):
        match = TEMP_RE.fullmatch(path.name)
        assert match is not None
        assert match.group(1) == BASE.name()
        assert match.group(2) == "4242"
        assert not path.exists()  # the writer creates it
    assert cache.temp_path(BASE, np.int64(7)).name.split(".")[3] == "7"  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="pid"):
        cache.temp_path(BASE, -1)


def test_temp_path_raises_when_the_folder_cannot_be_created(tmp_path: Path) -> None:
    blocker = tmp_path / "file"
    blocker.write_bytes(b"x")
    cache = PlotCache(blocker / pc.CACHE_SUBDIR)
    with pytest.raises((NotADirectoryError, FileExistsError, FileNotFoundError)):
        cache.temp_path(BASE, 1)


def test_cleanup_temps_by_pid_and_by_age(cache: PlotCache) -> None:
    mine_new = _temp(cache, BASE, 111, PAGE, age_s=1)
    mine_old = _temp(cache, _column_key(1), 111, 2 * PAGE, age_s=7_200)
    other_new = _temp(cache, BASE, 222, 3 * PAGE, age_s=5)
    other_old = _temp(cache, _column_key(2), 222, 4 * PAGE, age_s=pc.TEMP_MAX_AGE_S + 60)
    entry = _entry(cache, _column_key(3), mtime=1_000.0)  # committed files are never temporaries
    foreign = cache.root / "notes.tmp.222.deadbeef"
    foreign.write_bytes(b"not ours")
    _set_mtime(foreign, 1_000.0)

    assert cache.cleanup_temps(pid=111) == 3 * PAGE  # every temporary of a crashed worker
    assert not mine_new.exists()
    assert not mine_old.exists()
    assert cache.cleanup_temps(pid=333) == 0
    assert cache.cleanup_temps() == 4 * PAGE  # older than an hour
    assert not other_old.exists()
    assert other_new.exists()
    assert cache.cleanup_temps(max_age_s=60.0) == 0
    assert cache.cleanup_temps(max_age_s=1.0) == 3 * PAGE
    assert _names(cache.root) == {entry.name, foreign.name}
    with pytest.raises(ValueError, match="pid"):
        cache.cleanup_temps(pid=-5)


# ------------------------------------------------------------------------------ can_store
def test_can_store_honours_the_cap_the_quarter_and_the_free_space_floor(
    cache: PlotCache, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked: list[Path] = []
    free = [3 * GiB]

    def disk_usage(path: Any) -> FakeUsage:
        if not Path(path).exists():
            raise FileNotFoundError(errno.ENOENT, "No such file or directory", str(path))
        asked.append(Path(path))
        return FakeUsage(100 * GiB, 100 * GiB - free[0], free[0])

    monkeypatch.setattr(shutil, "disk_usage", disk_usage)
    big = PlotCache(cache.root, 8 * GiB, min_free=2 * GiB)
    assert big.per_file_max() == 2 * GiB
    assert big.can_store(1 * GiB)  # 3 GiB free - 1 GiB = the 2 GiB floor
    assert not big.can_store(1 * GiB + 1)
    assert big.can_store(0)
    assert not big.can_store(-1)
    free[0] = 2 * GiB - 1
    assert not big.can_store(0)  # already under the floor

    free[0] = 100 * GiB
    quarter = PlotCache(cache.root, 4 * MiB, min_free=2 * GiB)
    assert quarter.can_store(1 * MiB)
    assert not quarter.can_store(1 * MiB + 1)
    off = PlotCache(cache.root, 0, min_free=0)
    calls = len(asked)
    assert not off.can_store(0)  # cap 0: no disk cache, the volume is not even asked
    assert len(asked) == calls
    assert asked[0] == cache.root.parent.parent  # the nearest existing folder
    with pytest.raises(ValueError, match="nbytes"):
        big.can_store(1.5)  # type: ignore[arg-type]


def test_can_store_is_false_when_the_free_space_is_unknown(
    cache: PlotCache, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def broken(path: Any) -> FakeUsage:
        raise PermissionError(errno.EACCES, "Permission denied", str(path))

    monkeypatch.setattr(shutil, "disk_usage", broken)
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        assert not cache.can_store(10)
    assert len(_warnings(caplog)) == 1


def test_can_store_uses_the_real_volume(cache: PlotCache) -> None:
    free = shutil.disk_usage(cache.root.parent.parent).free
    assert PlotCache(cache.root, 4 * GiB, min_free=0).can_store(1 * MiB) == (free >= MiB)
    assert not PlotCache(cache.root, 4 * GiB, min_free=free + GiB).can_store(0)


# ------------------------------------------------------------------------------ commit
def test_commit_renames_deletes_older_versions_and_evicts_to_the_cap(
    cache: PlotCache, caplog: pytest.LogCaptureFixture
) -> None:
    old_version = _entry(cache, _column_key(0, version=1), mtime=NOW - 50)
    oldest = _entry(cache, _column_key(1), mtime=NOW - 400)
    older = _entry(cache, _column_key(2), mtime=NOW - 300)
    newer = _entry(cache, _column_key(3), mtime=NOW - 100)
    foreign = [cache.root / "readme.txt", cache.root / "x.pyr", cache.root / f"{BASE_NAME}.bak"]
    for path in foreign:
        path.write_bytes(b"not a cache file")
        _set_mtime(path, 1.0)
    other_temp = _temp(cache, _column_key(4), 999, PAGE, age_s=500)  # another writer's
    key = _column_key(0, version=2)
    tmp = _temp(cache, key, os.getpid(), PAGE, age_s=10_000)  # the oldest mtime of all
    cache.cap = 3 * PAGE + PAGE // 2
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        final = cache.commit(tmp, key)
    assert final == cache.root / key.name()
    assert final.read_bytes() == b"\x02" * PAGE
    assert not tmp.exists()
    assert not old_version.exists()  # same prefix: an older version of the column
    assert not oldest.exists()  # evicted: the least recently used
    assert older.exists()
    assert newer.exists()
    assert other_temp.exists()  # temporaries are never evicted
    assert all(path.exists() for path in foreign)  # files the cache does not own stay
    assert cache.size() == (4 * PAGE, 4)
    assert _warnings(caplog) == []


def test_commit_keeps_the_new_file_even_alone_over_the_cap(cache: PlotCache) -> None:
    others = [_entry(cache, _column_key(c), mtime=NOW - 10 * c) for c in range(1, 4)]
    tmp = _temp(cache, BASE, os.getpid(), 2 * PAGE, age_s=0)
    cache.cap = PAGE
    final = cache.commit(tmp, BASE)
    assert final is not None
    assert final.exists()
    assert not any(path.exists() for path in others)


def test_commit_of_a_vanished_temporary_is_a_logged_miss(
    cache: PlotCache, caplog: pytest.LogCaptureFixture
) -> None:
    """Another instance's ``clear`` removed the temporary (3.9)."""
    tmp = _temp(cache, BASE, os.getpid(), age_s=0)
    tmp.unlink()
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        assert cache.commit(tmp, BASE) is None
    assert len(_warnings(caplog)) == 1
    assert _names(cache.root) == set()
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        assert PlotCache(cache.root.parent / "gone").commit(tmp, BASE) is None


def test_permission_error_on_replace_is_tolerated(
    cache: PlotCache, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Windows: the target is open in another instance. The existing file of the same key has
    the same content, so it is kept and the temporary removed; without one, a logged miss."""
    existing = _entry(cache, BASE, 3 * PAGE, mtime=NOW - 30)
    tmp = _temp(cache, BASE, os.getpid(), PAGE, age_s=0)
    other_version = _entry(cache, _key(size=1), mtime=NOW - 60)

    def denied(src: Any, dst: Any) -> None:
        raise PermissionError(errno.EACCES, "Access is denied", str(dst))

    monkeypatch.setattr(os, "replace", denied)
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        assert cache.commit(tmp, BASE) == existing
    assert existing.read_bytes() == b"\x01" * (3 * PAGE)
    assert not tmp.exists()
    assert not other_version.exists()
    assert len(_warnings(caplog)) == 1

    caplog.clear()
    key = _column_key(9)
    tmp = _temp(cache, key, os.getpid(), PAGE, age_s=0)
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        assert cache.commit(tmp, key) is None
    assert not tmp.exists()
    assert not (cache.root / key.name()).exists()
    assert len(_warnings(caplog)) == 1


def test_any_other_rename_error_is_a_logged_miss(
    cache: PlotCache, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    tmp = _temp(cache, BASE, os.getpid(), age_s=0)

    def cross_device(src: Any, dst: Any) -> None:
        raise OSError(errno.EXDEV, "Invalid cross-device link")

    monkeypatch.setattr(os, "replace", cross_device)
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        assert cache.commit(tmp, BASE) is None
    assert not tmp.exists()
    assert len(_warnings(caplog)) == 1


# ------------------------------------------------------------------------------ evict, size, clear
def test_evict_deletes_the_least_recently_used_files_and_reports_the_bytes(
    cache: PlotCache,
) -> None:
    entries = [_entry(cache, _column_key(c), (c + 1) * PAGE, mtime=NOW - 100 + c) for c in range(5)]
    temp = _temp(cache, BASE, 77, 8 * PAGE, age_s=0)
    assert cache.size() == (23 * PAGE, 6)
    cache.cap = 10 * PAGE
    assert cache.evict() == 6 * PAGE  # the three oldest: 1 + 2 + 3 pages
    assert [p.exists() for p in entries] == [False, False, False, True, True]
    assert cache.evict() == 0
    cache.cap = 0
    assert cache.evict() == 9 * PAGE  # a cap of 0 removes every committed file
    assert _names(cache.root) == {temp.name}


def test_evict_ties_are_broken_by_name(cache: PlotCache) -> None:
    keys = sorted((_column_key(c) for c in range(4)), key=CacheKey.name)
    for key in keys:
        _entry(cache, key, mtime=1_000_000.0)
    cache.cap = 2 * PAGE
    assert cache.evict() == 2 * PAGE
    assert _names(cache.root) == {keys[2].name(), keys[3].name()}


def test_size_counts_entries_and_temporaries_only(cache: PlotCache) -> None:
    assert cache.size() == (0, 0)  # no folder yet
    _entry(cache, BASE, 3 * PAGE, mtime=NOW)
    _temp(cache, _column_key(1), 5, 2 * PAGE, age_s=0)
    (cache.root / "other.bin").write_bytes(b"x" * PAGE)
    (cache.root / f"{_column_key(2).name()}").mkdir()  # a folder named like an entry
    if sys.platform != "win32":
        (cache.root / _column_key(3).name()).symlink_to(cache.root / BASE.name())
    assert cache.size() == (5 * PAGE, 2)


def test_clear_keeps_live_temporaries(cache: PlotCache) -> None:
    """``clear`` frees committed files and stale temporaries; a temporary modified within
    ``TEMP_LIVE_S`` belongs to a live writer (a scan in another instance) and stays."""
    entries = [_entry(cache, _column_key(c), PAGE, mtime=NOW - c) for c in range(3)]
    live = _temp(cache, _column_key(5), 1, 2 * PAGE, age_s=pc.TEMP_LIVE_S - 20)
    stale = _temp(cache, _column_key(6), 1, 4 * PAGE, age_s=pc.TEMP_LIVE_S + 20)
    foreign = cache.root / "keep.me"
    foreign.write_bytes(b"x")
    assert cache.clear() == 3 * PAGE + 4 * PAGE
    assert not any(path.exists() for path in entries)
    assert not stale.exists()
    assert live.exists()
    assert foreign.exists()
    assert cache.size() == (2 * PAGE, 1)
    assert cache.clear() == 0
    assert PlotCache(cache.root.parent / "missing").clear() == 0


# ------------------------------------------------------------------------------ vanishing files
def test_files_that_vanish_during_a_listing_are_skipped(
    cache: PlotCache, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Another instance deletes a file between the folder listing and its ``stat``."""
    keep = _entry(cache, BASE, 2 * PAGE, mtime=NOW)
    victim = _entry(cache, _column_key(1), 3 * PAGE, mtime=NOW)
    real_scandir = os.scandir

    def scandir(path: Any) -> contextlib.nullcontext[Iterator[os.DirEntry[str]]]:
        with real_scandir(path) as it:
            listed = list(it)
        with contextlib.suppress(FileNotFoundError):
            victim.unlink()
        return contextlib.nullcontext(iter(listed))

    monkeypatch.setattr(os, "scandir", scandir)
    # POSIX stats each entry after the listing: the deleted file is skipped. Windows reads every
    # entry's size and times with the listing itself (``DirEntry.stat`` makes no system call
    # there), so the file deleted after it was already measured, as one deleted after its stat.
    listed = (5 * PAGE, 2) if sys.platform == "win32" else (2 * PAGE, 1)
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        assert cache.size() == listed
        assert not victim.exists()
        assert cache.clear() == 2 * PAGE  # the vanished file is not counted as freed
    assert not keep.exists()
    assert _warnings(caplog) == []


def test_files_another_instance_removes_first_are_not_counted_as_freed(
    cache: PlotCache, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    entries = [_entry(cache, _column_key(c), PAGE, mtime=NOW - 10 + c) for c in range(4)]
    real_unlink = os.unlink

    def raced(path: Any, *args: Any, **kwargs: Any) -> None:
        if Path(path) == entries[0]:
            real_unlink(path)  # the other instance wins
        real_unlink(path, *args, **kwargs)

    monkeypatch.setattr(os, "unlink", raced)
    cache.cap = 2 * PAGE
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        assert cache.evict() == PAGE  # entries[0] is gone but not freed by this call
    assert [p.exists() for p in entries] == [False, False, True, True]
    assert _warnings(caplog) == []


def test_a_file_that_cannot_be_deleted_is_skipped(
    cache: PlotCache, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Windows: a file open in another instance cannot be deleted. Eviction skips it (logged)
    and deletes the next one instead, so the other files still fit the cap."""
    entries = [_entry(cache, _column_key(c), PAGE, mtime=NOW - 10 + c) for c in range(4)]
    real_unlink = os.unlink

    def busy(path: Any, *args: Any, **kwargs: Any) -> None:
        if Path(path) == entries[0]:
            raise PermissionError(errno.EACCES, "The file is in use", str(path))
        real_unlink(path, *args, **kwargs)

    monkeypatch.setattr(os, "unlink", busy)
    cache.cap = 2 * PAGE
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        assert cache.evict() == 2 * PAGE
        assert cache.clear() == PAGE
    assert [p.exists() for p in entries] == [True, False, False, False]
    assert len(_warnings(caplog)) == 2


# ------------------------------------------------------------------------ Windows: files in use
#: Windows' words for the ``OSError.winerror`` codes of a file that another process holds.
WIN_TEXT: Final = {
    5: "Access is denied",
    32: "The process cannot access the file because it is being used by another process",
}
#: The DEBUG record of a file a delete kept because it is in use (Windows).
IN_USE_LOG: Final = "plot cache: %s is in use; it is kept (%s)"
#: Whether this test runs on Windows (a value, so every platform type-checks both branches).
ON_WINDOWS: Final = os.name == "nt"


class WinError(PermissionError):
    """Windows' ``PermissionError`` on any system: ``winerror`` 5 (access denied: the file is
    being deleted by another process, "delete pending", or is the open target of a rename) or
    32 (a sharing violation: the file is open in another process)."""

    def __init__(self, winerror: int, path: object) -> None:
        super().__init__(errno.EACCES, WIN_TEXT[winerror], str(path))
        self.winerror = winerror


@pytest.fixture
def windows(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """The Windows rules of files in use, on any system; the pauses taken (none is slept)."""
    pauses: list[float] = []
    monkeypatch.setattr(pc, "_WINDOWS", True)
    monkeypatch.setattr(pc, "_sleep", pauses.append)
    return pauses


def _debug(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [r for r in caplog.records if r.name == LOGGER and r.levelno == logging.DEBUG]


def test_windows_a_file_open_in_another_process_is_kept_quietly(
    cache: PlotCache,
    windows: list[float],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Windows: a file a reader holds (the I/O thread keeps up to 8 open while the worker
    evicts; another instance) cannot be deleted: a sharing violation (32). The delete is
    retried after each pause, then the file is kept at DEBUG, never a WARNING; eviction deletes
    the next file instead, so the others fit the cap, and a later pass evicts it."""
    entries = [_entry(cache, _column_key(c), PAGE, mtime=NOW - 10 + c) for c in range(4)]
    real_unlink = os.unlink
    tries: list[str] = []

    def held(path: Any, *args: Any, **kwargs: Any) -> None:
        if Path(path) == entries[0]:
            tries.append(os.fspath(path))
            raise WinError(32, path)
        real_unlink(path, *args, **kwargs)

    monkeypatch.setattr(os, "unlink", held)
    cache.cap = 2 * PAGE
    with caplog.at_level(logging.DEBUG, logger=LOGGER):
        assert cache.evict() == 2 * PAGE
        assert [p.exists() for p in entries] == [True, False, False, True]
        assert len(tries) == 1 + len(pc.IN_USE_PAUSES_S)
        assert windows == list(pc.IN_USE_PAUSES_S)
        assert cache.clear() == PAGE  # entries[3]; entries[0] is still open
    assert [p.exists() for p in entries] == [True, False, False, False]
    assert _warnings(caplog) == []
    kept = _debug(caplog)
    assert [(r.msg, r.args[0] if isinstance(r.args, tuple) else None) for r in kept] == [
        (IN_USE_LOG, str(entries[0]))
    ] * 2
    monkeypatch.setattr(os, "unlink", real_unlink)  # the reader closed it
    cache.cap = 0
    assert cache.evict() == PAGE
    assert _names(cache.root) == set()


def test_windows_codes_mean_nothing_on_other_systems(
    cache: PlotCache, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Without the Windows rules a failed delete is never retried and always a WARNING."""
    pauses: list[float] = []
    monkeypatch.setattr(pc, "_WINDOWS", False)
    monkeypatch.setattr(pc, "_sleep", pauses.append)
    entry = _entry(cache, BASE, mtime=NOW)

    def held(path: Any, *args: Any, **kwargs: Any) -> None:
        raise WinError(32, path)

    monkeypatch.setattr(os, "unlink", held)
    with caplog.at_level(logging.DEBUG, logger=LOGGER):
        assert cache.clear() == 0
    assert entry.exists()
    assert pauses == []
    assert len(_warnings(caplog)) == 1
    assert _debug(caplog) == []


def test_windows_a_file_another_process_is_deleting_is_gone_after_a_pause(
    cache: PlotCache,
    windows: list[float],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Windows: while another process deletes a file ("delete pending": two evictions pick the
    same oldest file) this delete is denied (5). After a pause the file is gone: another
    instance removed it, so it is not freed by this call, it no longer counts against the cap,
    and nothing is logged."""
    entries = [_entry(cache, _column_key(c), PAGE, mtime=NOW - 10 + c) for c in range(4)]
    real_unlink = os.unlink

    def pending(path: Any, *args: Any, **kwargs: Any) -> None:
        if Path(path) == entries[0] and not windows:  # the other process is still at it
            raise WinError(5, path)
        real_unlink(path, *args, **kwargs)

    def other_process_finishes(seconds: float) -> None:
        windows.append(seconds)
        real_unlink(entries[0])

    monkeypatch.setattr(os, "unlink", pending)
    monkeypatch.setattr(pc, "_sleep", other_process_finishes)
    cache.cap = 2 * PAGE
    with caplog.at_level(logging.DEBUG, logger=LOGGER):
        assert cache.evict() == PAGE  # entries[1]; entries[0] went meanwhile
    assert [p.exists() for p in entries] == [False, False, True, True]
    assert windows == [pc.IN_USE_PAUSES_S[0]]
    assert _warnings(caplog) == []
    assert _debug(caplog) == []


def test_windows_permission_problems_stay_warnings(
    cache: PlotCache,
    windows: list[float],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Windows: a read-only file (denied at once: never retried) and an access denial that
    outlasts every pause (an access list) are WARNINGs; eviction deletes the next files."""
    entries = [_entry(cache, _column_key(c), PAGE, mtime=NOW - 10 + c) for c in range(4)]
    real_unlink = os.unlink

    def denied(path: Any, *args: Any, **kwargs: Any) -> None:
        if Path(path) in entries[:2]:
            raise WinError(5, path)
        real_unlink(path, *args, **kwargs)

    monkeypatch.setattr(os, "unlink", denied)
    entries[0].chmod(0o444)  # Windows: the read-only attribute
    try:
        cache.cap = 2 * PAGE
        with caplog.at_level(logging.DEBUG, logger=LOGGER):
            assert cache.evict() == 2 * PAGE
        assert [p.exists() for p in entries] == [True, True, False, False]
        assert windows == list(pc.IN_USE_PAUSES_S)  # entries[1] only
        warned = _warnings(caplog)
        assert len(warned) == 2
        assert all(w.startswith("plot cache: cannot delete ") for w in warned)
        assert _debug(caplog) == []
    finally:
        entries[0].chmod(0o644)


def test_windows_commit_waits_for_a_target_in_use(
    cache: PlotCache,
    windows: list[float],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Windows: a rename onto the file of the same key while another process reads or deletes
    it is denied (5). It is retried: once the target is free the commit goes through; a target
    still open after every pause is kept at DEBUG (it has the same content) and the temporary
    removed."""
    existing = _entry(cache, BASE, 3 * PAGE, mtime=NOW - 30)
    tmp = _temp(cache, BASE, os.getpid(), PAGE, age_s=0)
    real_replace = os.replace
    denials = [1]

    def held(src: Any, dst: Any) -> None:
        if denials[0] > 0:
            denials[0] -= 1
            raise WinError(5, src)
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", held)
    with caplog.at_level(logging.DEBUG, logger=LOGGER):
        assert cache.commit(tmp, BASE) == existing
    assert existing.read_bytes() == b"\x02" * PAGE  # the new file
    assert not tmp.exists()
    assert windows == [pc.IN_USE_PAUSES_S[0]]
    assert _warnings(caplog) == []
    assert _debug(caplog) == []

    windows.clear()
    tmp = _temp(cache, BASE, os.getpid(), PAGE, age_s=0)
    tmp.write_bytes(b"\x03" * PAGE)
    denials[0] = 1 + len(pc.IN_USE_PAUSES_S)
    with caplog.at_level(logging.DEBUG, logger=LOGGER):
        assert cache.commit(tmp, BASE) == existing
    assert existing.read_bytes() == b"\x02" * PAGE  # kept
    assert not tmp.exists()
    assert windows == list(pc.IN_USE_PAUSES_S)
    assert _warnings(caplog) == []
    assert [r.getMessage().split(" (")[0] for r in _debug(caplog)] == [
        f"plot cache: kept the existing {existing}, in use"
    ]


def test_windows_lookup_of_a_file_being_deleted_is_a_miss(
    cache: PlotCache,
    windows: list[float],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Windows: touching a file another process is deleting is denied (5), and so is every open
    of it: a miss, nothing logged. A file that opens is a hit whose touch failed (an access list
    without the right to write attributes), logged as on a read-only volume. A lookup never
    waits."""
    path = _entry(cache, BASE, mtime=1_000_000.0)
    real_open = os.open

    def denied(target: Any, *args: Any, **kwargs: Any) -> None:
        raise WinError(5, target)

    def pending(target: Any, *args: Any, **kwargs: Any) -> int:
        if Path(target) == path:
            raise WinError(5, target)
        return real_open(target, *args, **kwargs)

    monkeypatch.setattr(os, "utime", denied)
    monkeypatch.setattr(os, "open", pending)
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        assert cache.lookup(BASE) is None
        assert _warnings(caplog) == []
        monkeypatch.setattr(os, "open", real_open)
        assert cache.lookup(BASE) == path
    assert len(_warnings(caplog)) == 1
    assert windows == []
    assert path.stat().st_mtime == 1_000_000.0


def test_an_unreadable_folder_is_an_empty_cache(
    cache: PlotCache, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    _entry(cache, BASE, mtime=NOW)

    def denied(path: Any) -> Any:
        raise PermissionError(errno.EACCES, "Permission denied", str(path))

    monkeypatch.setattr(os, "scandir", denied)
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        assert cache.size() == (0, 0)
        assert cache.evict() == 0
        assert cache.clear() == 0
        assert cache.cleanup_temps(pid=1) == 0
    assert len(_warnings(caplog)) == 4


def test_a_root_that_is_a_file_is_an_empty_cache(tmp_path: Path) -> None:
    root = tmp_path / "pyramids"
    root.write_bytes(b"x")
    cache = PlotCache(root, PAGE, min_free=0)
    assert cache.lookup(BASE) is None
    assert cache.size() == (0, 0)
    assert cache.evict() == cache.clear() == cache.cleanup_temps() == 0


# ------------------------------------------------------------------------------ read-only folders
@pytest.mark.usefixtures("no_permissions")
def test_a_read_only_root_never_raises_but_temp_path(
    cache: PlotCache, caplog: pytest.LogCaptureFixture
) -> None:
    entry = _entry(cache, BASE, 2 * PAGE, mtime=1_000_000.0)
    stale = _temp(cache, _column_key(1), 31, PAGE, age_s=2 * pc.TEMP_MAX_AGE_S)
    key = _column_key(2)
    tmp = _temp(cache, key, os.getpid(), PAGE, age_s=0)
    cache.root.chmod(0o555)
    try:
        with caplog.at_level(logging.WARNING, logger=LOGGER):
            assert cache.lookup(BASE) == entry  # the file itself stays writable
            assert cache.lookup(key) is None
            path = cache.temp_path(_column_key(3), os.getpid())  # the folder exists
            with pytest.raises(PermissionError):  # the writer cannot create it: it aborts
                pf.PyramidWriter(str(path), 64, np.dtype(np.float64), [1], key.as_json())
            assert isinstance(cache.can_store(PAGE), bool)
            assert cache.commit(tmp, key) is None
            assert cache.size() == (4 * PAGE, 3)
            cache.cap = 0
            assert cache.evict() == 0
            assert cache.clear() == 0
            assert cache.cleanup_temps() == 0
            assert cache.cleanup_temps(pid=31) == 0
        assert entry.exists()
        assert stale.exists()
        assert tmp.exists()
        assert _warnings(caplog)  # every failed rename and removal is logged
    finally:
        cache.root.chmod(0o755)


@pytest.mark.usefixtures("no_permissions")
def test_a_missing_root_under_a_read_only_folder(tmp_path: Path) -> None:
    parent = tmp_path / "locked"
    parent.mkdir()
    parent.chmod(0o555)
    cache = PlotCache(parent / pc.CACHE_SUBDIR, 4 * MiB, min_free=0)
    try:
        with pytest.raises(PermissionError):
            cache.temp_path(BASE, 1)  # the only method that raises: the caller aborts
        assert cache.lookup(BASE) is None
        assert isinstance(cache.can_store(PAGE), bool)
        assert cache.commit(tmp_path / "nothing", BASE) is None
        assert cache.size() == (0, 0)
        assert cache.evict() == cache.clear() == cache.cleanup_temps(pid=1) == 0
    finally:
        parent.chmod(0o755)


# ------------------------------------------------------------------------------ with real files
def test_a_written_file_is_committed_found_and_read_back(tmp_path: Path) -> None:
    """The worker's sequence (temp_path, PyramidWriter, finish, can_store, commit), then the
    I/O thread's (lookup, PyramidReader); a new version of the column replaces the old one."""
    cache = PlotCache(tmp_path / pc.CACHE_SUBDIR, 64 * MiB, min_free=0)
    values = np.cumsum(np.random.default_rng(3).standard_normal(300_000))
    final = _real_file(cache, BASE, values)
    assert final == cache.root / BASE_NAME
    assert cache.lookup(BASE) == final
    with pf.PyramidReader(str(final)) as reader:
        assert CacheKey.from_json(reader.header.key) == BASE
        assert reader.header.n == len(values)
        top = reader.read_level(3, 0, 2)
        assert top.vmin.min() == values.min()
        assert top.vmax.max() == values.max()
    assert cache.size() == (final.stat().st_size, 1)

    newer = _key(mtime_ns=BASE.mtime_ns + 10**9)
    assert cache.lookup(newer) is None
    replaced = _real_file(cache, newer, values[::-1].copy())
    assert _names(cache.root) == {replaced.name}
    assert cache.lookup(BASE) is None


def test_the_module_never_signals_a_process() -> None:
    """Liveness is judged by mtime only: ``os.kill(pid, 0)`` terminates the process on Windows
    (3.9), so the module names no ``kill`` and imports no ``signal``."""
    tree = ast.parse(MODULE_FILE.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            assert node.attr not in {"kill", "killpg", "pidfd_send_signal"}, ast.unparse(node)
        if isinstance(node, ast.Name):
            assert node.id not in {"kill", "killpg"}
        if isinstance(node, ast.Import):
            assert all(alias.name.partition(".")[0] != "signal" for alias in node.names)
        if isinstance(node, ast.ImportFrom):
            assert (node.module or "").partition(".")[0] != "signal"
            assert all(alias.name not in {"kill", "killpg"} for alias in node.names)


# ------------------------------------------------------------------------------ 5b: former roots
def test_clear_root_empties_a_former_folder_and_removes_it(tmp_path: Path) -> None:
    """Contract 3.5.3: committed files and temporaries older than ``TEMP_LIVE_S`` are deleted,
    a temporary touched within 60 s (a scan still writing) is kept, the folder goes when
    empty; files of other names are never touched (and keep the folder)."""
    current = PlotCache(tmp_path / "new" / pc.CACHE_SUBDIR, 1 * GiB, min_free=0)
    former = PlotCache(tmp_path / "old" / pc.CACHE_SUBDIR, 1 * GiB, min_free=0)
    _entry(former, _column_key(0), 1_000, mtime=NOW - 10)
    _entry(former, _column_key(1), 2_000, mtime=NOW)
    stale = _temp(former, _column_key(2), 4242, 300, age_s=pc.TEMP_LIVE_S + 5)
    live = _temp(former, _column_key(3), 4243, 400, age_s=1.0)
    assert current.clear_root(former.root) == 3_300
    assert _names(former.root) == {live.name}
    assert not stale.exists()
    _set_mtime(live, time.time() - pc.TEMP_LIVE_S - 1)  # the writer died: its file goes next
    assert current.clear_root(former.root) == 400
    assert not former.root.exists()
    assert former.root.parent.exists()  # only the cache folder itself is removed
    assert current.clear_root(former.root) == 0  # gone: nothing to do, nothing raised
    other = PlotCache(tmp_path / "other" / pc.CACHE_SUBDIR, 1 * GiB, min_free=0)
    _entry(other, _column_key(4), 10, mtime=NOW)
    (other.root / "notes.txt").write_text("mine")
    assert current.clear_root(other.root) == 10
    assert _names(other.root) == {"notes.txt"}
    assert not current.root.exists()  # the instance's own folder is not involved


def test_drop_deletes_one_cache_file_only(
    cache: PlotCache, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """``drop`` deletes a committed file or a temporary of the two cache patterns, and nothing
    else: other names (WARNING), folders, links and missing files answer ``False``."""
    committed = _entry(cache, _column_key(0), mtime=NOW)
    temporary = _temp(cache, _column_key(1), 77, age_s=0.0)
    assert cache.drop(committed)
    assert not committed.exists()
    assert cache.drop(temporary)
    assert not cache.drop(committed)  # already gone
    foreign = cache.root / "data.h5"
    foreign.write_bytes(b"x")
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        assert not cache.drop(foreign)
    assert foreign.exists()
    assert any("not a cache file" in w for w in _warnings(caplog))
    folder = cache.root / _column_key(2).name()
    folder.mkdir()
    assert not cache.drop(folder)
    assert folder.is_dir()
    target = tmp_path / "precious.bin"
    target.write_bytes(b"y")
    link = cache.root / _column_key(3).name()
    with contextlib.suppress(OSError, NotImplementedError):
        link.symlink_to(target)
        assert not cache.drop(link)
        assert target.read_bytes() == b"y"
    assert pc.is_cache_file(_column_key(0).name())
    assert pc.is_cache_file(temporary.name)
    assert not pc.is_cache_file("data.h5")
    assert not pc.is_cache_file(_column_key(0).name() + ".bak")


# ------------------------------------------------------------------------------ 5b: folder checks
def _check(path: str | Path, current: Path | None = None, **kw: Any) -> pc.CacheDirCheck:
    return pc.check_cache_dir(str(path), None if current is None else str(current), **kw)


def _probes(folder: Path) -> list[str]:
    return [p.name for p in folder.iterdir() if p.name.startswith(pc.WRITE_TEST_PREFIX)]


def _case_insensitive(folder: Path) -> bool:
    probe = folder / "CaseProbe"
    probe.mkdir()
    try:
        return (folder / "caseprobe").exists()
    finally:
        probe.rmdir()


def test_check_cache_dir_creates_probes_and_measures(tmp_path: Path) -> None:
    """A missing folder (and its parents) is created, written, probed and measured; no probe
    file is left; the path is the real path."""
    target = tmp_path / "a" / "b" / "cache"
    got = _check(target)
    assert got.ok
    assert (got.problem, got.same) == (None, False)
    assert got.path == os.path.realpath(target)
    assert target.is_dir()
    assert _probes(target) == []
    assert got.free_bytes == shutil.disk_usage(target).free or got.free_bytes > 0
    assert got.warning is None or got.free_bytes < pc.CACHE_MIN_FREE_BYTES
    again = _check(target)  # an existing folder is fine
    assert again.ok
    assert _probes(target) == []
    pickle.loads(pickle.dumps(got))  # noqa: S301  (our own bytes)


def test_check_cache_dir_texts_of_5_3(tmp_path: Path) -> None:
    """Empty, relative and NUL paths give ``preferences.cache_dir_problem``'s text (gate 1
    (e)); a file, a folder that cannot be created and a missing parent at start are refused
    with 5.3's texts; nothing is created for a refused path."""
    for text in ("", "relative/cache", "   ", f"{tmp_path}/a\x00b", "./x"):
        got = pc.check_cache_dir(text, None)
        assert not got.ok
        assert got.problem == cache_dir_problem(text) == ABSOLUTE_FOLDER_TEXT
        assert got.free_bytes == 0
    assert pc.check_cache_dir(loose_text(None), None).problem == ABSOLUTE_FOLDER_TEXT
    afile = tmp_path / "file.bin"
    afile.write_bytes(b"x")
    got = _check(afile)
    assert (got.ok, got.problem) == (False, CACHE_FILE_TEXT)
    under = _check(afile / "sub")
    assert not under.ok
    assert under.problem is not None
    assert under.problem.startswith("TinyH5 cannot write in this folder: ")
    assert under.problem.endswith(".")
    missing = tmp_path / "unmounted" / "volume" / "cache"
    start = _check(missing, create_parents=False)
    assert not start.ok
    # the operating system's words for the missing parent folder
    words = (
        "The system cannot find the path specified"
        if sys.platform == "win32"
        else "No such file or directory"
    )
    assert start.problem == f"TinyH5 cannot write in this folder: {words}."
    assert not (tmp_path / "unmounted").exists()
    with pytest.raises(ValueError, match="problem"):
        pc.CacheDirCheck("/x", True, "a problem", None, 0)


def loose_text(value: object) -> Any:
    return value


@pytest.mark.usefixtures("no_permissions")
def test_check_cache_dir_refuses_a_read_only_folder(tmp_path: Path) -> None:
    folder = tmp_path / "ro"
    folder.mkdir()
    folder.chmod(0o555)
    try:
        got = _check(folder)
        assert not got.ok
        assert got.problem == "TinyH5 cannot write in this folder: Permission denied."
        nested = _check(folder / "inner")
        assert nested.problem == "TinyH5 cannot write in this folder: Permission denied."
    finally:
        folder.chmod(0o755)
    assert _probes(folder) == []


def test_check_cache_dir_inside_the_current_folder(tmp_path: Path) -> None:
    """A folder inside the current cache folder (``<folder>/pyramids`` is the current root),
    the root itself, or below it, is refused; the current folder itself is ``same``; also
    through a case-changed spelling on a case-insensitive volume, a symlinked spelling and a
    trailing separator."""
    folder = tmp_path / "Cache"
    root = folder / pc.CACHE_SUBDIR
    root.mkdir(parents=True)
    for inside in (root, root / "deeper", folder / "sub", folder / "sub" / "x"):
        got = _check(inside, root)
        assert (got.ok, got.problem) == (False, CACHE_INSIDE_TEXT), inside
    assert not (folder / "sub").exists()  # nothing is created for a refused folder
    same = _check(folder, root)
    assert (same.ok, same.same, same.problem) == (True, True, None)
    assert _check(str(folder) + os.sep, root).same
    other = _check(tmp_path / "elsewhere", root)
    assert (other.ok, other.same) == (True, False)
    parent = _check(tmp_path, root)  # an ancestor of the current folder is not inside it
    assert (parent.ok, parent.same) == (True, False)
    link = tmp_path / "alias"
    with contextlib.suppress(OSError, NotImplementedError):
        link.symlink_to(folder, target_is_directory=True)
        assert _check(link / "sub", root).problem == CACHE_INSIDE_TEXT
        assert _check(link, root).same
    if _case_insensitive(tmp_path):
        changed = Path(str(folder).replace("Cache", "cACHE"))
        assert _check(changed / "sub", root).problem == CACHE_INSIDE_TEXT
        assert _check(changed, root).same
        assert _check(Path(str(root).upper()), root).problem == CACHE_INSIDE_TEXT
    # a current root that is not named "pyramids" is its own folder
    plain = tmp_path / "plain"
    assert _check(plain / "x", plain).problem == CACHE_INSIDE_TEXT
    assert pc.same_folder(folder, str(folder) + os.sep)
    assert not pc.same_folder(folder, root)
    assert not pc.same_folder(tmp_path / "nowhere", tmp_path / "nowhere2")


def test_check_cache_dir_warns_on_low_space(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    free = 1_536 * MiB

    def disk_usage(path: Any) -> FakeUsage:
        del path
        return FakeUsage(10 * GiB, 10 * GiB - free, free)

    monkeypatch.setattr(shutil, "disk_usage", disk_usage)
    got = _check(tmp_path / "small")
    assert got.ok
    assert got.free_bytes == free
    assert got.warning == (
        "Only 1.5 GB free on this volume; the cache writes nothing while less than 2.0 GB is free."
    )

    def broken(path: Any) -> FakeUsage:
        raise OSError(errno.EIO, "I/O error")

    monkeypatch.setattr(shutil, "disk_usage", broken)
    unknown = _check(tmp_path / "small")
    assert (unknown.ok, unknown.warning, unknown.free_bytes) == (True, None, 0)


def test_check_cache_dir_replaces_a_stale_probe_and_never_follows_one(tmp_path: Path) -> None:
    folder = tmp_path / "c"
    folder.mkdir()
    probe = folder / f"{pc.WRITE_TEST_PREFIX}{os.getpid()}"
    probe.write_bytes(b"left by a crash")
    assert _check(folder).ok
    assert not probe.exists()
    victim = tmp_path / "victim.txt"
    victim.write_text("keep me")
    with contextlib.suppress(OSError, NotImplementedError):
        probe.symlink_to(victim)
        assert _check(folder).ok
        assert victim.read_text() == "keep me"
        assert not probe.exists()
        assert not probe.is_symlink()
    probe.mkdir()
    blocked = _check(folder)
    assert not blocked.ok
    assert blocked.problem is not None
    assert blocked.problem.startswith("TinyH5 cannot write in this folder: ")


# ------------------------------------------------------------------------------ processes racing
RACE_ROWS: Final = 1 << 18  # f8 rows: levels 1 and 2, a 172 KiB file
RACE_COLUMNS: Final = 8
RACE_VERSIONS: Final = 4  # 32 keys
RACE_CAP: Final = 20 * PAGE  # 1.25 MiB [SC20]: about 7 files fit, so commits evict
RACE_OPS: Final = 300
RACE_SEEDS: Final = (1, 2, 3)
RACE_COUNTS: Final = (
    "errors", "invalid", "warnings", "writes", "commits", "failed_commits", "refused",
    "reads", "misses", "vanished", "in_use", "kept_in_use", "other_ops",
)  # fmt: skip
RACE_CHILD: Final = (
    "import json, sys\n"
    "from tests.services.test_plot_cache import race\n"
    "print(json.dumps(race(sys.argv[1], int(sys.argv[2]))))\n"
)


def race_key(k: int) -> CacheKey:
    """Key ``k`` of 32: 8 columns (8 prefixes) of 4 versions each (size and mtime)."""
    column, version = divmod(k, RACE_VERSIONS)
    return CacheKey(
        path=f"/data/race{column}.h5",
        size=10_000 + version,
        mtime_ns=1_700_000_000_000_000_000 + version,
        dataset="/series",
        column="|axis=0|index=0|part=value",
        dtype="<f8",
        shape=(RACE_ROWS,),
    )


def race_values(k: int) -> NDArray[np.float64]:
    column, version = divmod(k, RACE_VERSIONS)
    return np.arange(RACE_ROWS, dtype=np.float64) * (column + 1) + version * 1e7


def race_problem(reader: pf.PyramidReader, k: int) -> str | None:
    """Why the open file of key ``k`` is not exactly what a writer of ``k`` wrote, or None."""
    if dict(reader.header.key) != race_key(k).as_json():
        return f"key {reader.header.key!r} in the file of key {k}"
    if reader.header.n != RACE_ROWS or [e.level for e in reader.header.levels] != [1, 2]:
        return "rows or levels"
    column, version = divmod(k, RACE_VERSIONS)
    for level in (1, 2):
        count = d.level_count(RACE_ROWS, level)
        got = reader.read_level(level, 0, count)
        start = np.arange(count, dtype=np.int64) * d.level_bucket(level)
        stop = np.minimum(start + d.level_bucket(level), RACE_ROWS)
        low = start * (column + 1) + version * 1e7
        high = (stop - 1) * (column + 1) + version * 1e7
        same = (
            np.array_equal(got.vmin, low)
            and np.array_equal(got.vmax, high)
            and np.array_equal(got.first, low)
            and np.array_equal(got.last, high)
            and not got.imin_off.any()
            and np.array_equal(got.imax_off, stop - start - 1)
            and not got.nbad.any()
        )
        if not same:
            return f"level {level} records"
    return None


class _Warnings(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self.records: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record.getMessage())


class _KeptInUse(logging.Handler):
    """The names of the files a delete kept because they were in use (Windows, DEBUG)."""

    def __init__(self) -> None:
        super().__init__(logging.DEBUG)
        self.names: set[str] = set()

    def emit(self, record: logging.LogRecord) -> None:
        if record.msg == IN_USE_LOG and isinstance(record.args, tuple):
            self.names.add(Path(str(record.args[0])).name)


def _opened_in_use(exc: pf.CacheFileError) -> bool:
    """Windows: opening the file failed because another process was deleting it (a sharing
    violation with its delete, 32, or "delete pending", 5) or renaming onto it: not an invalid
    file, a read that found the file in use (``PyramidReader`` opens without
    ``FILE_SHARE_DELETE``). ``PyramidReader`` opens with ``os.open``, which goes through the C
    runtime: it reports both as ``EACCES`` without a ``winerror`` (CI run 17:
    ``[Errno 13] Permission denied``)."""
    cause = exc.__cause__
    if not ON_WINDOWS or not isinstance(cause, PermissionError):
        return False
    code = getattr(cause, "winerror", None)
    return code in WIN_TEXT or (code is None and cause.errno == errno.EACCES)


def _race_write(cache: PlotCache, k: int, rng: random.Random, counts: dict[str, int]) -> None:
    key = race_key(k)
    values = race_values(k)
    tmp = cache.temp_path(key, os.getpid())
    writer = pf.PyramidWriter(str(tmp), RACE_ROWS, values.dtype, (1, 2), key.as_json())
    committed = False
    try:
        builder = d.PyramidBuilder(RACE_ROWS, values.dtype)
        cut = rng.randrange(1, RACE_ROWS)
        for a, b in ((0, cut), (cut, RACE_ROWS)):
            builder.feed(values[a:b])
            if b == RACE_ROWS:
                builder.finish()
            for delta in builder.take_deltas():
                writer.write(delta)
            writer.touch()
        moments = Moments()
        moments.update(values)
        stats = moments.result(rows=RACE_ROWS, exact=True)
        writer.finish(stats, {"sorted": "increasing", "first_break_row": None})
        counts["writes"] += 1
        if not cache.can_store(writer.nbytes):
            counts["refused"] += 1
            return
        committed = cache.commit(Path(writer.path), key) is not None
        counts["commits" if committed else "failed_commits"] += 1
    finally:
        if not committed:
            writer.abort()


def _race_read(cache: PlotCache, k: int, counts: dict[str, int]) -> None:
    path = cache.lookup(race_key(k))
    if path is None:
        counts["misses"] += 1
        return
    try:
        reader = pf.PyramidReader(str(path))
    except FileNotFoundError:  # evicted by another process after the lookup: a miss
        counts["vanished"] += 1
        return
    except pf.CacheFileError as exc:
        if _opened_in_use(exc):
            counts["in_use"] += 1
            return
        counts["invalid"] += 1
        sys.stderr.write(f"invalid file {path}: {exc.detail}\n")
        return
    with reader:
        problem = race_problem(reader, k)
    if problem is not None:
        counts["invalid"] += 1
        sys.stderr.write(f"wrong content in {path}: {problem}\n")
    counts["reads"] += 1


def race(root: str, seed: int, ops: int = RACE_OPS) -> dict[str, Any]:
    """One racing process (run in a spawned child): ``ops`` random operations on the 32 keys,
    about 45 % writes (write, finish, commit), 45 % lookups that read and check the file, and
    sizes, evictions, age cleanups and clears; every unexpected exception is an error. The
    counts of :data:`RACE_COUNTS` and ``"kept"``, the names of the files a delete kept because
    they were in use (Windows)."""
    rng = random.Random(seed)
    cache = PlotCache(Path(root), RACE_CAP, min_free=0)
    handler = _Warnings()
    kept = _KeptInUse()
    logging.getLogger("tinyh5").addHandler(handler)
    logging.getLogger(LOGGER).addHandler(kept)
    logging.getLogger(LOGGER).setLevel(logging.DEBUG)
    counts = dict.fromkeys(RACE_COUNTS, 0)
    for _ in range(ops):
        k = rng.randrange(RACE_COLUMNS * RACE_VERSIONS)
        choice = rng.random()
        try:
            if choice < 0.45:
                _race_write(cache, k, rng, counts)
            elif choice < 0.90:
                _race_read(cache, k, counts)
            else:
                counts["other_ops"] += 1
                if choice < 0.94:
                    cache.size()
                elif choice < 0.97:
                    cache.evict()
                elif choice < 0.985:
                    cache.cleanup_temps()
                else:
                    cache.clear()
        except Exception:
            counts["errors"] += 1
            traceback.print_exc()
    counts["warnings"] = len(handler.records)
    counts["kept_in_use"] = len(kept.names)
    for message in handler.records:
        sys.stderr.write(f"warning: {message}\n")
    return {**counts, "kept": sorted(kept.names)}


def test_three_processes_racing_on_32_keys_leave_only_valid_files(tmp_path: Path) -> None:
    """[SC20] 3 spawned processes x 300 random operations on 32 keys with a 1.25 MiB cap:
    0 errors, 0 invalid files, 0 warnings, 0 temporaries left, at most one version of a column
    and the cache within its cap. Windows (by design, see ``plot_cache``): a file open in
    another process cannot be deleted, so a read may find its file in use and an older version
    a delete kept in use may stay; only the files the children reported kept may be such extra
    versions."""
    root = tmp_path / pc.CACHE_SUBDIR
    root.mkdir()
    started = time.perf_counter()
    children = [
        subprocess.Popen(
            [sys.executable, "-c", RACE_CHILD, str(root), str(seed)],
            cwd=REPO_ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env={**os.environ, "PYTHONUTF8": "1"},
        )
        for seed in RACE_SEEDS
    ]
    results: list[dict[str, Any]] = []
    for child in children:
        out, err = child.communicate(timeout=180)
        assert child.returncode == 0, err
        assert err == "", err
        results.append(json.loads(out.strip().splitlines()[-1]))
    elapsed = time.perf_counter() - started
    for seed, counts in zip(RACE_SEEDS, results, strict=True):
        assert counts["errors"] == 0, (seed, counts)
        assert counts["invalid"] == 0, (seed, counts)
        assert counts["warnings"] == 0, (seed, counts)
        assert counts["failed_commits"] == counts["refused"] == 0, (seed, counts)
        assert counts["commits"] == counts["writes"] > 0, (seed, counts)
    assert sum(counts["reads"] for counts in results) > 0, results

    names = _names(root)
    assert not [name for name in names if ".tmp." in name]  # 0 temporaries left
    assert all(ENTRY_RE.fullmatch(name) for name in names), names
    by_name = {race_key(k).name(): k for k in range(RACE_COLUMNS * RACE_VERSIONS)}
    total = 0
    for name in names:
        with pf.PyramidReader(str(root / name)) as reader:
            assert race_problem(reader, by_name[name]) is None
        total += (root / name).stat().st_size
    kept = {name for counts in results for name in counts["kept"]}
    if sys.platform != "win32":
        assert not kept
        assert sum(counts["in_use"] for counts in results) == 0
    versions: dict[str, set[str]] = {}
    for name in names:
        versions.setdefault(name[:16], set()).add(name)
    for column in versions.values():  # at most one version of a column, but those kept in use
        assert len(column - kept) <= 1, (column, kept)
    assert total <= RACE_CAP
    assert PlotCache(root, RACE_CAP, min_free=0).size() == (total, len(names))
    sys.stdout.write(f"\nrace: {elapsed:.2f} s, {len(names)} files left, {results}\n")
