"""The plot cache file format (contract 4.1.3, 8.1.1 ``test_pyramidfile.py``).

A file written by :class:`~tinyh5.core.pyramidfile.PyramidWriter` from the deltas of a
:class:`~tinyh5.core.decimate.PyramidBuilder`, finished, committed (``os.replace``, as
``PlotCache.commit`` does) and read back by :class:`~tinyh5.core.pyramidfile.PyramidReader`
holds every level bit for bit. Damaged files raise ``CacheFileError``; I/O is positioned
(``os.pread``/``os.pwrite``, or the ``lseek`` fallback Windows uses) and the module never
memory-maps; write errors propagate and ``abort`` cleans up. Property-style cases are seeded
and run :func:`property_trials` trials (rule 36).
"""

from __future__ import annotations

import ast
import errno
import gc
import itertools
import json
import os
import pickle
import struct
import sys
import time
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any, Protocol, cast

import numpy as np
import pytest
from numpy.typing import NDArray

from tests.conftest import property_trials
from tinyh5.core import decimate as d
from tinyh5.core import pyramidfile as pf
from tinyh5.core.errors import TinyH5Error
from tinyh5.core.stats import ColumnStats, Moments

pytestmark = pytest.mark.filterwarnings("error")

TRIALS = property_trials()
LEVEL_ARRAYS = ("vmin", "vmax", "first", "last", "imin_off", "imax_off", "nbad")
PREFIX = struct.Struct("<8sIII")
MODULE_FILE = Path(pf.__file__)
KEY: dict[str, object] = {
    "path": "/data/run.h5",
    "size": 123_456,
    "mtime_ns": 1_700_000_000_000_000_000,
    "dataset": "/series",
    "column": "|axis=0|index=0|part=value",
    "dtype": "<f8",
    "shape": [1_000_000],
}
MONOTONIC: dict[str, object] = {"sorted": "no", "first_break_row": 8}

type Array = NDArray[Any]


class LevelSinkLike(Protocol):
    """``plot_scan.LevelSink`` (wave 2-0 rule 43: the scanner's module is not imported)."""

    def write(self, delta: d.PyramidLevel) -> None: ...
    def touch(self) -> None: ...


# ------------------------------------------------------------------------------ helpers
def _rng(*seed: int) -> np.random.Generator:
    return np.random.default_rng(list(seed))


def _values(kind: str, n: int, rng: np.random.Generator) -> Array:
    """Raw values of ``kind`` with the edge cases the records must keep."""
    if kind == "f8":
        x = np.cumsum(rng.standard_normal(n))
        if n > 10:
            x[rng.integers(0, n, n // 97 + 1)] = np.nan
            x[n // 3 : n // 3 + min(5000, n // 5)] = np.nan  # a NaN run
            x[rng.integers(0, n, 3)] = np.inf
            x[rng.integers(0, n, 3)] = -np.inf
        return x
    if kind == "i8":
        ints = rng.integers(-(2**62), 2**62, n, dtype=np.int64)
        if n > 10:
            ints[rng.integers(0, n, n // 101 + 1)] = d.NAT  # NaT codes are non-finite in int64
        return ints
    if kind == "u8":
        return np.uint64(2**64 - 1) - rng.integers(0, 2**20, n, dtype=np.uint64)
    if kind == "f4":
        x = rng.standard_normal(n).astype(np.float32)
        x[:: max(1, n // 13)] = np.float32(9.97e36)
        return x
    if kind == "i2":
        return rng.integers(-32768, 32767, n, dtype=np.int16)
    if kind == "bool":
        return rng.random(n) < 0.5
    if kind == "time":
        x = rng.integers(0, 2**61, n, dtype=np.int64).astype("M8[ns]")
        if n > 10:
            x[rng.integers(0, n, 7)] = np.datetime64("NaT", "ns")
        return x
    if kind == "time_s":  # seconds from year 1 to 9999 (never converted to nanoseconds)
        lo = int(np.datetime64("0001-01-01T00:00:00", "s").astype(np.int64))
        hi = int(np.datetime64("9999-12-31T23:59:59", "s").astype(np.int64))
        x = rng.integers(lo, hi, n, dtype=np.int64, endpoint=True).astype("M8[s]")
        x[:: max(1, n // 5)] = np.datetime64("NaT", "s")
        return x
    if kind == "nonfinite":  # no finite value at all: NaN and both infinities
        return rng.choice(np.array([np.nan, np.inf, -np.inf]), n)
    raise AssertionError(kind)


def _cuts(n: int, rng: np.random.Generator, pieces: int) -> list[int]:
    inner = sorted(set(rng.integers(0, n + 1, pieces).tolist()))
    return [0, *[c for c in inner if 0 < c < n], n]


def _stats(values: Array) -> ColumnStats:
    m = Moments()
    m.update(d.to_real(values))
    return m.result(rows=len(values), exact=True)


def _build(
    values: Array,
    rng: np.random.Generator,
    *,
    emit_from: int = 1,
    sinks: Sequence[LevelSinkLike] = (),
    pieces: int = 37,
) -> dict[int, list[d.PyramidLevel]]:
    """Feeds ``values`` at random cuts, taking deltas at random moments; every delta goes to
    ``sinks`` and into the returned in-memory levels."""
    n = len(values)
    builder = d.PyramidBuilder(n, values.dtype, emit_from=emit_from)
    deltas: dict[int, list[d.PyramidLevel]] = {lv: [] for lv in builder.levels}
    agg = d.to_real(values)

    def take() -> None:
        for delta in builder.take_deltas():
            deltas[delta.level].append(delta)
            for sink in sinks:
                sink.write(delta)
                sink.touch()

    cuts = _cuts(n, rng, pieces)
    for a, b in itertools.pairwise(cuts):
        builder.feed(agg[a:b])
        if rng.random() < 0.5:
            take()
    builder.finish()
    take()
    return deltas


def _same_level(got: d.PyramidLevel, deltas: Sequence[d.PyramidLevel], j0: int, j1: int) -> None:
    assert got.j0 == j0
    assert got.count == j1 - j0
    if not deltas:  # a level without records (an empty column)
        assert j1 == j0
        return
    for name in LEVEL_ARRAYS:
        want = np.concatenate([getattr(dl, name) for dl in deltas])[j0:j1]
        arr = getattr(got, name)
        assert arr.dtype == want.dtype, name
        assert arr.tobytes() == want.tobytes(), name  # bit for bit (NaN payloads, -0.0)


def _write_file(
    tmp_path: Path,
    values: Array,
    levels: Sequence[int],
    rng: np.random.Generator,
    *,
    emit_from: int = 1,
    key: dict[str, object] | None = None,
    name: str = "col.pyr",
) -> tuple[Path, dict[int, list[d.PyramidLevel]], pf.PyramidWriter]:
    """Writes, finishes and commits (``os.replace``) a file of ``levels``."""
    tmp = tmp_path / f"{name}.tmp.{os.getpid()}.0badf00d"
    writer = pf.PyramidWriter(str(tmp), len(values), values.dtype, levels, key or KEY)
    deltas = _build(values, rng, emit_from=emit_from, sinks=[writer])
    writer.finish(_stats(values), MONOTONIC)
    final = tmp_path / name
    os.replace(writer.path, final)
    return final, deltas, writer


def _rewrite_header(path: Path, mutate: Callable[[dict[str, Any]], None]) -> None:
    """Rewrites a file's JSON header after ``mutate`` (the region size is kept)."""
    with path.open("r+b") as f:
        head = f.read(pf.HEADER_BYTES)
        magic, version, region, length = PREFIX.unpack_from(head)
        f.seek(0)
        whole = f.read(region)
        doc = json.loads(whole[PREFIX.size : PREFIX.size + length])
        mutate(doc)
        raw = json.dumps(doc, separators=(",", ":")).encode("ascii")
        assert PREFIX.size + len(raw) <= region
        f.seek(0)
        f.write(PREFIX.pack(magic, version, region, len(raw)) + raw)
        f.write(bytes(region - PREFIX.size - len(raw)))


def _patch_prefix(path: Path, **fields: Any) -> None:
    with path.open("r+b") as f:
        names = ("magic", "version", "region", "length")
        values = dict(zip(names, PREFIX.unpack(f.read(20)), strict=True))
        values.update(fields)
        f.seek(0)
        f.write(PREFIX.pack(values["magic"], values["version"], values["region"], values["length"]))


class FdSpy:
    """Counts calls of ``os`` I/O functions on the descriptors ``os.open`` returned while the
    spy is installed (other callers of ``os.read`` in the process are not counted)."""

    NAMES = ("pread", "pwrite", "read", "write", "lseek", "close")

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.opened: list[int] = []
        self.calls: dict[str, int] = dict.fromkeys(self.NAMES, 0)
        self.closed: list[int] = []
        real_open = os.open

        def spy_open(*args: Any, **kwargs: Any) -> int:
            fd = real_open(*args, **kwargs)
            self.opened.append(fd)
            return fd

        monkeypatch.setattr(os, "open", spy_open)
        for name in self.NAMES:
            if hasattr(os, name):  # os.pread / os.pwrite do not exist on Windows
                monkeypatch.setattr(os, name, self._wrap(name, getattr(os, name)))

    def _wrap(self, name: str, real: Callable[..., Any]) -> Callable[..., Any]:
        def wrapper(fd: int, *args: Any) -> Any:
            if fd in self.opened:
                self.calls[name] += 1
                if name == "close":
                    self.closed.append(fd)
            return real(fd, *args)

        return wrapper


def _assert_closed(fd: int) -> None:
    # Windows reports a closed descriptor as an invalid handle (WinError 6, errno EBADF)
    text = "handle is invalid" if sys.platform == "win32" else "Bad file descriptor"
    with pytest.raises(OSError, match=text) as info:
        os.fstat(fd)
    assert info.value.errno == errno.EBADF


@pytest.fixture
def good_file(tmp_path: Path) -> Path:
    values = _values("f8", 50_000, _rng(5))
    path, _, _ = _write_file(tmp_path, values, [1, 2], _rng(6))
    return path


# ------------------------------------------------------------------------------ round trips
@pytest.mark.parametrize("kind", ["f8", "i8"])
def test_round_trip_of_every_level_of_a_million_rows(tmp_path: Path, kind: str) -> None:
    """Write / finish / commit / read of every level of a 10^6-row f8 and int64 column equals
    the in-memory levels bit for bit, whole and in random record ranges."""
    n = 1_000_000
    rng = _rng(1, len(kind))
    values = _values(kind, n, rng)
    levels = list(range(1, d.top_level(n) + 1))
    assert levels == [1, 2, 3]
    path, deltas, writer = _write_file(tmp_path, values, levels, rng)
    assert writer.levels == (1, 2, 3)
    assert os.path.getsize(path) == writer.nbytes
    with pf.PyramidReader(str(path)) as reader:
        header = reader.header
        assert header.n == n
        assert np.dtype(header.dtype) == d.agg_dtype(values.dtype)
        assert header.complete
        assert header.finest == 1
        assert [e.level for e in header.levels] == levels
        for entry in header.levels:
            count = d.level_count(n, entry.level)
            assert entry.count == count
            _same_level(reader.read_level(entry.level, 0, count), deltas[entry.level], 0, count)
            for _ in range(TRIALS // 10 + 3):
                j0, j1 = sorted(int(v) for v in rng.integers(0, count + 1, 2))
                _same_level(reader.read_level(entry.level, j0, j1), deltas[entry.level], j0, j1)


@pytest.mark.parametrize(
    "kind", ["f8", "i8", "u8", "f4", "i2", "bool", "time", "time_s", "nonfinite"]
)
def test_round_trip_of_every_kind_at_random_sizes(tmp_path: Path, kind: str) -> None:
    """The aggregation kinds (uint64 near 2**64, NaT codes, float32 fills, bool as uint8) keep
    every record exactly, for sizes around the bucket boundaries and random file levels."""
    rng = _rng(2, len(kind), ord(kind[0]))
    sizes = [1, 63, 64, 65, 4095, 4096, 4097, 64**3 + 1]
    for trial in range(max(len(sizes), TRIALS // 10)):
        n = sizes[trial] if trial < len(sizes) else int(rng.integers(1, 300_000))
        values = _values(kind, n, rng)
        top = d.top_level(n)
        emit_from = int(rng.integers(1, top + 1))
        levels = sorted(
            set(
                rng.choice(
                    np.arange(emit_from, top + 1), int(rng.integers(1, top - emit_from + 2))
                ).tolist()
            )
        )
        path, deltas, _ = _write_file(
            tmp_path, values, levels, rng, emit_from=emit_from, name=f"t{trial}.pyr"
        )
        with pf.PyramidReader(str(path)) as reader:
            for level in levels:
                count = d.level_count(n, level)
                _same_level(reader.read_level(level, 0, count), deltas[level], 0, count)
        path.unlink()


def test_read_arrays_are_fresh_and_adopted_by_a_level_buffer(good_file: Path) -> None:
    """``read_level`` returns owned, writeable, C-contiguous native arrays, so
    ``LevelBuffer.fill_all`` adopts them without a copy (``np.shares_memory``)."""
    with pf.PyramidReader(str(good_file)) as reader:
        entry = reader.header.levels[0]
        level = reader.read_level(entry.level, 0, entry.count)
        for name in LEVEL_ARRAYS:
            arr = getattr(level, name)
            assert arr.base is None
            assert arr.flags.c_contiguous
            assert arr.flags.writeable
            assert arr.dtype.isnative
        buffer = d.LevelBuffer(entry.level, reader.header.n, np.dtype(reader.header.dtype))
        buffer.fill_all(level)
        view = buffer.view()
        for name in LEVEL_ARRAYS:
            assert np.shares_memory(getattr(view, name), getattr(level, name))
        again = reader.read_level(entry.level, 0, entry.count)
        assert not np.shares_memory(again.vmin, level.vmin)


def test_header_round_trip_of_key_stats_and_sortedness(tmp_path: Path) -> None:
    values = _values("f8", 20_000, _rng(3))
    stats = _stats(values)
    before = time.time_ns()
    assert d.top_level(len(values)) == 2
    path, _, _ = _write_file(tmp_path, values, [1, 2], _rng(4))
    with pf.PyramidReader(str(path)) as reader:
        header = reader.header
    assert dict(header.key) == KEY
    assert header.stats is not None
    assert ColumnStats.from_json(header.stats) == stats
    assert header.monotonic == MONOTONIC
    assert header.complete is True
    assert before - 10**9 <= header.created_ns <= time.time_ns()


def test_non_finite_statistics_are_written_as_unknown(tmp_path: Path) -> None:
    """A std rounded past DBL_MAX is stored as null: the header stays strict JSON."""
    n = 64
    values = np.arange(n, dtype=np.float64)
    tmp = tmp_path / "s.tmp"
    writer = pf.PyramidWriter(str(tmp), n, values.dtype, [1], KEY)
    _build(values, _rng(9), sinks=[writer])
    stats = ColumnStats(n, n, n, 0, 0, 0, 0.0, 63.0, 31.5, float("inf"), exact=True)
    writer.finish(stats, {"sorted": None, "first_break_row": None})
    with pf.PyramidReader(str(tmp)) as reader:
        assert reader.header.stats is not None
        assert reader.header.stats["std"] is None
        assert reader.header.stats["mean"] == 31.5
        assert reader.header.monotonic == {"sorted": None, "first_break_row": None}


def test_a_billion_rows_of_fill_runs_and_written_chunks(tmp_path: Path) -> None:
    """``/series_1e9``'s shape [8.1.4]: 10^9 f8 rows in 2^19-row chunks, 16 of them written
    with the saw and the rest NaN fill fed by arithmetic, as a worker scan with
    ``emit_from=2`` and ``file_levels`` 2-4 (level 1 would be 547 MB, 3.5). Every level read
    back equals the scan's own deltas, also across delta and piece boundaries."""
    n = 10**9
    chunk = 1 << 19
    written = (0, 1, 2, 3, 270, 424, 953, 954, 955, 956, 1190, 1466, 1568, 1904, 1906, 1907)
    builder = d.PyramidBuilder(n, np.dtype(np.float64), emit_from=2)
    levels = list(builder.levels)
    assert levels == [2, 3, 4]
    tmp = tmp_path / "series.tmp"
    writer = pf.PyramidWriter(str(tmp), n, np.dtype(np.float64), levels, KEY)
    deltas: dict[int, list[d.PyramidLevel]] = {lv: [] for lv in levels}

    def take() -> None:
        for delta in builder.take_deltas():
            writer.write(delta)
            deltas[delta.level].append(delta)
        writer.touch()

    done = 0
    for c in written:
        r0, r1 = c * chunk, min((c + 1) * chunk, n)
        if r0 > done:
            builder.feed_constant(r0 - done, np.float64(np.nan))
        rows = np.arange(r0, r1, dtype=np.int64)
        saw = ((rows % 65_536) - 32_768).astype(np.float64)
        saw[rows % 1_000_003 == 7] = 1e6
        saw[rows % 999_983 == 11] = -1e6
        builder.feed(saw)
        done = r1
        take()
    assert done == n
    builder.finish()
    take()
    stats = ColumnStats(n, n, 8_047_104, n - 8_047_104, 0, 0, -1e6, 1e6, 0.0, 1.0, exact=True)
    writer.finish(stats, {"sorted": "no", "first_break_row": 8})
    entries, size = pf.layout(n, np.dtype(np.float64), levels)
    assert size == writer.nbytes == os.path.getsize(tmp) < 10 * 2**20
    with pf.PyramidReader(str(tmp)) as reader:
        assert reader.header.levels == entries
        assert reader.header.finest == 2
        for level in levels:
            count = d.level_count(n, level)
            _same_level(reader.read_level(level, 0, count), deltas[level], 0, count)
        middle = reader.read_level(2, 116_000, 117_000)  # around the written chunks 953-956
        _same_level(middle, deltas[2], 116_000, 117_000)
        top = reader.read_level(4, 0, d.level_count(n, 4))
        assert np.fmax.reduce(top.vmax) == 1e6
        assert np.fmin.reduce(top.vmin) == -1e6
        assert int(top.nbad.sum()) == n - 8_047_104


def test_a_constant_column_of_2_68e10_rows(tmp_path: Path) -> None:
    """``/contig_200g``'s shape: levels 4..top built by ``feed_constant`` round-trip."""
    n = 26_843_545_600
    builder = d.PyramidBuilder(n, np.dtype(np.float64), emit_from=4)
    levels = list(builder.levels)
    tmp = tmp_path / "c.tmp"
    writer = pf.PyramidWriter(str(tmp), n, np.dtype(np.float64), levels, KEY)
    deltas: dict[int, list[d.PyramidLevel]] = {lv: [] for lv in levels}
    done = 0
    step = 4 * 10**9
    while done < n:
        count = min(step, n - done)
        builder.feed_constant(count, np.float64(-2.0))
        done += count
        for delta in builder.take_deltas():
            writer.write(delta)
            deltas[delta.level].append(delta)
    builder.finish()
    for delta in builder.take_deltas():
        writer.write(delta)
        deltas[delta.level].append(delta)
    stats = ColumnStats(n, n, n, 0, 0, 0, -2.0, -2.0, -2.0, 0.0, exact=True)
    writer.finish(stats, {"sorted": "constant", "first_break_row": None})
    with pf.PyramidReader(str(tmp)) as reader:
        assert reader.header.n == n
        for level in levels:
            count = d.level_count(n, level)
            got = reader.read_level(level, 0, count)
            _same_level(got, deltas[level], 0, count)
            assert np.all(got.vmin == -2.0)
            assert np.all(got.nbad == 0)


@pytest.mark.parametrize("n", [0, 1])
def test_empty_and_one_row_columns(tmp_path: Path, n: int) -> None:
    values = np.full(n, 7.5)
    tmp = tmp_path / "e.tmp"
    writer = pf.PyramidWriter(str(tmp), n, values.dtype, [1], KEY)
    deltas = _build(values, _rng(1), sinks=[writer], pieces=2)
    writer.finish(_stats(values), MONOTONIC)
    with pf.PyramidReader(str(tmp)) as reader:
        got = reader.read_level(1, 0, n)
        _same_level(got, deltas[1], 0, n)
        empty = reader.read_level(1, n, n)
        assert empty.count == 0
        assert empty.j0 == n


def test_long_and_odd_keys_grow_the_header_region(tmp_path: Path) -> None:
    """A 5,044-character dataset path, non-ASCII text and a lone surrogate (an undecodable
    file name) round-trip; the header region grows in 4 KiB steps and arrays stay aligned."""
    key = dict(KEY)
    key["dataset"] = "/deep" + "/ü" * 2_519
    key["path"] = "/data/\udcff-mesures-été.h5"
    assert len(str(key["dataset"])) == 5_043
    values = _values("f8", 5_000, _rng(8))
    path, deltas, writer = _write_file(tmp_path, values, [1, 2], _rng(9), key=key)
    region = PREFIX.unpack(path.read_bytes()[:20])[2]
    assert region > pf.HEADER_BYTES
    assert region % pf.ALIGN == 0
    with pf.PyramidReader(str(path)) as reader:
        assert dict(reader.header.key) == key
        assert reader.header.levels[0].arrays[0].offset == region
        _same_level(reader.read_level(1, 0, 79), deltas[1], 0, 79)
    _, size = pf.layout(5_000, np.dtype(np.float64), [1, 2], header_bytes=region)
    assert size == writer.nbytes == os.path.getsize(path)


# ------------------------------------------------------------------------------ layout
@pytest.mark.parametrize(
    ("n", "dtype", "levels"),
    [
        (1_000_000, "f8", [1, 2, 3]),
        (10**9, "f8", [2, 3, 4]),
        (26_843_545_600, "f4", [3, 4, 5]),
        (2**63 - 1, "u8", [9, 10]),
        (12_345, "bool", [1, 2]),
        (300_000, "i2", [1, 2, 3]),
        (777, "i1", [1]),
        (5_000, "u4", [2]),
        (0, "f8", [1]),
    ],
)
def test_layout_offsets_are_aligned_and_disjoint(n: int, dtype: str, levels: list[int]) -> None:
    entries, size = pf.layout(n, np.dtype(dtype), levels)
    agg = d.agg_dtype(np.dtype(dtype))
    end = pf.HEADER_BYTES
    assert [e.level for e in entries] == sorted(levels)
    for entry in entries:
        assert entry.count == d.level_count(n, entry.level)
        assert [a.name for a in entry.arrays] == list(LEVEL_ARRAYS)
        for a in entry.arrays:
            assert a.offset % pf.ALIGN == 0
            assert a.offset >= end
            assert a.count == entry.count
            want = agg if a.name in LEVEL_ARRAYS[:4] else d.offset_dtype(entry.level)
            assert np.dtype(a.dtype) == want.newbyteorder("<")
            assert a.dtype[0] in "<|"
            end = a.offset + a.count * np.dtype(a.dtype).itemsize
    assert size % pf.ALIGN == 0
    assert end <= size < end + pf.ALIGN


def test_layout_sizes_match_the_record_arithmetic() -> None:
    """Every level's arrays hold ``level_nbytes`` of records (f8: 35 B at L1, 38 at L2, 44 at
    L3 [DC11]); the file adds at most one page per array for alignment."""
    n = 10**9
    entries, size = pf.layout(n, np.dtype(np.float64), [1, 2, 3])
    payload = 0
    for entry in entries:
        level_bytes = sum(a.count * np.dtype(a.dtype).itemsize for a in entry.arrays)
        assert level_bytes == d.level_nbytes(n, np.dtype(np.float64), entry.level)
        payload += level_bytes
    assert payload + pf.HEADER_BYTES <= size <= payload + pf.HEADER_BYTES + 21 * pf.ALIGN


@pytest.mark.parametrize("levels", [[], [0], [4], [1, 1], [2, -1]])
def test_layout_refuses_levels_a_column_does_not_have(levels: list[int]) -> None:
    with pytest.raises(ValueError, match="level"):
        pf.layout(1_000_000, np.dtype(np.float64), levels)


def test_layout_refuses_a_misaligned_header_and_unplottable_dtypes() -> None:
    with pytest.raises(ValueError, match="multiple"):
        pf.layout(10, np.dtype(np.float64), [1], header_bytes=5000)
    with pytest.raises(ValueError, match="aggregation"):
        pf.layout(10, np.dtype("S4"), [1])
    with pytest.raises(TypeError):
        pf.layout(10, np.dtype(np.float64), cast(Any, "1"))


def test_the_file_matches_its_layout(tmp_path: Path) -> None:
    values = _values("i8", 300_000, _rng(10))
    path, _, writer = _write_file(tmp_path, values, [1, 2, 3], _rng(11))
    entries, size = pf.layout(len(values), values.dtype, [1, 2, 3])
    with pf.PyramidReader(str(path)) as reader:
        assert reader.header.levels == entries
    assert size == writer.nbytes == os.path.getsize(path)
    head = path.read_bytes()[: pf.HEADER_BYTES]
    magic, version, region, length = PREFIX.unpack(head[:20])
    assert (magic, version, region) == (pf.MAGIC, pf.FORMAT_VERSION, pf.HEADER_BYTES)
    json.loads(head[20 : 20 + length])  # strict JSON
    assert set(head[20 + length :]) <= {0}


# ------------------------------------------------------------------------------ damaged files
def test_a_missing_file_raises_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        pf.PyramidReader(str(tmp_path / "gone.pyr"))


@pytest.mark.parametrize("keep", [0, 19, pf.HEADER_BYTES - 1, pf.HEADER_BYTES, 9_000])
def test_a_truncated_file_raises(good_file: Path, keep: int) -> None:
    with good_file.open("r+b") as f:
        f.truncate(keep)
    with pytest.raises(pf.CacheFileError, match="truncated"):
        pf.PyramidReader(str(good_file))


def test_a_wrong_magic_raises(good_file: Path) -> None:
    _patch_prefix(good_file, magic=b"TH5PYR01")
    with pytest.raises(pf.CacheFileError, match="magic"):
        pf.PyramidReader(str(good_file))


def test_a_wrong_version_raises(good_file: Path) -> None:
    _patch_prefix(good_file, version=pf.FORMAT_VERSION + 1)
    with pytest.raises(pf.CacheFileError, match="version"):
        pf.PyramidReader(str(good_file))


@pytest.mark.parametrize(
    ("region", "length"),
    [
        (100, 50),
        (pf.HEADER_BYTES + 1, 50),
        (1 << 30, 50),
        (pf.HEADER_BYTES, 0),
        (pf.HEADER_BYTES, 4090),
    ],
)
def test_a_wrong_header_length_raises(good_file: Path, region: int, length: int) -> None:
    _patch_prefix(good_file, region=region, length=length)
    with pytest.raises(pf.CacheFileError, match="length"):
        pf.PyramidReader(str(good_file))


def test_an_array_beyond_the_end_raises(good_file: Path) -> None:
    size = os.path.getsize(good_file)

    def move(doc: dict[str, Any]) -> None:
        doc["levels"][-1][2][-1][1] = size + pf.ALIGN

    _rewrite_header(good_file, move)
    with pytest.raises(pf.CacheFileError, match="array table"):
        pf.PyramidReader(str(good_file))


def test_more_rows_than_the_arrays_hold_raises(good_file: Path) -> None:
    """A header claiming more rows describes arrays beyond the end of the file."""

    def grow(doc: dict[str, Any]) -> None:
        doc["n"] = doc["n"] * 4
        for level in doc["levels"]:
            level[1] = d.level_count(doc["n"], level[0])

    _rewrite_header(good_file, grow)
    with pytest.raises(pf.CacheFileError):
        pf.PyramidReader(str(good_file))


def test_an_incomplete_file_raises(tmp_path: Path) -> None:
    """A writer's file says ``complete: false`` until ``finish``; a header set to false too."""
    tmp = tmp_path / "w.tmp"
    writer = pf.PyramidWriter(str(tmp), 1_000, np.dtype(np.float64), [1], KEY)
    with pytest.raises(pf.CacheFileError, match="not complete"):
        pf.PyramidReader(str(tmp))
    _build(np.arange(1_000.0), _rng(1), sinks=[writer])
    with pytest.raises(pf.CacheFileError, match="not complete"):
        pf.PyramidReader(str(tmp))
    writer.finish(_stats(np.arange(1_000.0)), MONOTONIC)
    pf.PyramidReader(str(tmp)).close()
    _rewrite_header(tmp, lambda doc: doc.update(complete=False))
    with pytest.raises(pf.CacheFileError, match="not complete"):
        pf.PyramidReader(str(tmp))


def test_trailing_bytes_raise(good_file: Path) -> None:
    with good_file.open("ab") as f:
        f.write(b"\0" * pf.ALIGN)
    with pytest.raises(pf.CacheFileError, match="bytes"):
        pf.PyramidReader(str(good_file))


@pytest.mark.parametrize(
    "mutate",
    [
        lambda doc: doc.update(dtype="|O"),
        lambda doc: doc.update(dtype="<M8[ns]"),
        lambda doc: doc.update(dtype="<f2"),
        lambda doc: doc.update(dtype=">f8"),
        lambda doc: doc.update(dtype="no such dtype"),
        lambda doc: doc.update(dtype=8),
        lambda doc: doc.update(n=-1),
        lambda doc: doc.update(n=True),
        lambda doc: doc.update(key=[1, 2]),
        lambda doc: doc.update(levels=[]),
        lambda doc: doc.update(levels=[[1, 2]]),
        lambda doc: doc.update(levels=[[1, 782, [[1, 2, 3, 4]]]]),
        lambda doc: doc.update(stats={"rows": -1}),
        lambda doc: doc.update(monotonic={"sorted": "sideways"}),
        lambda doc: doc.update(monotonic={"first_break_row": -3}),
        lambda doc: doc.update(complete="yes"),
        lambda doc: doc.update(created_ns=1.5),
        lambda doc: doc.pop("stats"),
        lambda doc: doc["levels"][0][2][0].__setitem__(2, "|O"),
        lambda doc: doc["levels"][0][2].reverse(),
    ],
)
def test_a_damaged_header_raises(good_file: Path, mutate: Callable[[dict[str, Any]], None]) -> None:
    _rewrite_header(good_file, mutate)
    with pytest.raises(pf.CacheFileError):
        pf.PyramidReader(str(good_file))


def test_garbage_json_and_non_finite_constants_raise(good_file: Path) -> None:
    for raw in (b"{not json", b'{"n": NaN}', b"\xff\xfe", b"[" * 2000 + b"]" * 2000):
        with good_file.open("r+b") as f:
            f.seek(0)
            f.write(PREFIX.pack(pf.MAGIC, pf.FORMAT_VERSION, pf.HEADER_BYTES, len(raw)))
            f.write(raw[: pf.HEADER_BYTES - 20])
        with pytest.raises(pf.CacheFileError):
            pf.PyramidReader(str(good_file))


def test_a_folder_or_an_empty_file_raises(tmp_path: Path) -> None:
    (tmp_path / "dir.pyr").mkdir()
    with pytest.raises(pf.CacheFileError):
        pf.PyramidReader(str(tmp_path / "dir.pyr"))
    (tmp_path / "empty.pyr").write_bytes(b"")
    with pytest.raises(pf.CacheFileError, match="truncated"):
        pf.PyramidReader(str(tmp_path / "empty.pyr"))


def test_cache_file_error_is_a_tinyh5_error_that_pickles(tmp_path: Path) -> None:
    exc = pf.CacheFileError(str(tmp_path / "x.pyr"), "its magic is wrong")
    assert isinstance(exc, TinyH5Error)
    assert "x.pyr" in exc.user_message
    again = pickle.loads(pickle.dumps(exc))  # noqa: S301 (our own bytes)
    assert type(again) is pf.CacheFileError
    assert again.reason == "its magic is wrong"
    assert again.path == exc.path


# ------------------------------------------------------------------------------ writer lifecycle
def test_abort_removes_the_temporary_file_and_never_raises(tmp_path: Path) -> None:
    tmp = tmp_path / "a.tmp"
    writer = pf.PyramidWriter(str(tmp), 10_000, np.dtype(np.float64), [1, 2], KEY)
    assert tmp.exists()
    writer.abort()
    assert not tmp.exists()
    writer.abort()  # idempotent
    with pytest.raises(ValueError, match="aborted"):
        writer.write(d.PyramidBuilder(10_000, np.dtype(np.float64)).take_deltas()[0])
    writer.touch()  # nothing once aborted

    gone = pf.PyramidWriter(str(tmp_path / "b.tmp"), 100, np.dtype(np.float64), [1], KEY)
    if sys.platform == "win32":
        # Windows refuses to delete a file that is open, so nobody removes it from under the
        # writer there (after a commit the name is gone too: the "finished" case below)
        with pytest.raises(PermissionError):
            (tmp_path / "b.tmp").unlink()
    else:
        (tmp_path / "b.tmp").unlink()  # removed by someone else
    gone.abort()
    assert not (tmp_path / "b.tmp").exists()

    finished = pf.PyramidWriter(str(tmp_path / "c.tmp"), 64, np.dtype(np.float64), [1], KEY)
    _build(np.arange(64.0), _rng(2), sinks=[finished])
    finished.finish(_stats(np.arange(64.0)), MONOTONIC)
    os.replace(finished.path, tmp_path / "c.pyr")
    finished.abort()  # after a commit: the committed file stays
    assert (tmp_path / "c.pyr").exists()

    unfinished = pf.PyramidWriter(str(tmp_path / "d.tmp"), 64, np.dtype(np.float64), [1], KEY)
    _build(np.arange(64.0), _rng(2), sinks=[unfinished])
    unfinished.finish(_stats(np.arange(64.0)), MONOTONIC)
    unfinished.abort()  # finished but not committed: the temporary is removed
    assert not (tmp_path / "d.tmp").exists()


def test_finish_closes_the_descriptor(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    spy = FdSpy(monkeypatch)
    writer = pf.PyramidWriter(str(tmp_path / "f.tmp"), 4097, np.dtype(np.int64), [1, 2], KEY)
    _build(np.arange(4097, dtype=np.int64), _rng(3), sinks=[writer])
    assert spy.closed == []
    writer.finish(_stats(np.arange(4097, dtype=np.int64)), MONOTONIC)
    assert len(spy.opened) == 1
    assert spy.closed == spy.opened
    _assert_closed(spy.opened[0])
    with pytest.raises(ValueError, match="finished"):
        writer.finish(_stats(np.arange(4097, dtype=np.int64)), MONOTONIC)


def test_reads_and_writes_are_positioned(
    good_file: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spy = FdSpy(monkeypatch)
    with pf.PyramidReader(str(good_file)) as reader:
        reader.read_level(1, 0, reader.header.levels[0].count)
    writer = pf.PyramidWriter(str(tmp_path / "p.tmp"), 640, np.dtype(np.float64), [1], KEY)
    _build(np.arange(640.0), _rng(4), sinks=[writer])
    writer.finish(_stats(np.arange(640.0)), MONOTONIC)
    if pf._HAS_PREAD and pf._HAS_PWRITE:
        assert spy.calls["pread"] >= 8  # the header, then the 7 arrays
        assert spy.calls["pwrite"] >= 9  # two headers and the 7 arrays
        assert spy.calls["read"] == spy.calls["write"] == spy.calls["lseek"] == 0
    else:  # Windows: every read and write is positioned by an lseek just before it
        assert spy.calls["read"] >= 8
        assert spy.calls["write"] >= 9
        assert spy.calls["lseek"] == spy.calls["read"] + spy.calls["write"]
        assert spy.calls["pread"] == spy.calls["pwrite"] == 0


def _control_bytes_column() -> tuple[Array, Array]:
    """uint8 and int64 values whose bytes are full of LF, CR and SUB (0x0A, 0x0D, 0x1A)."""
    small = np.tile(np.array([10, 13, 26, 10, 26, 13], dtype=np.uint8), 700)
    word = int.from_bytes(bytes([0x0A, 0x0D, 0x1A, 0x0A, 0x0D, 0x1A, 0x0A, 0x0D]), "little")
    big = np.full(4200, word, dtype=np.int64)
    big[::7] = word - 0x0A0D
    return small, big


@pytest.mark.parametrize("which", [0, 1])
def test_the_lseek_fallback_gives_the_same_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, which: int
) -> None:
    """Without ``os.pread``/``os.pwrite`` (Windows) the ``lseek`` + ``read``/``write``
    fallback writes and reads the same bytes, including 0x0A, 0x0D and 0x1A (text mode would
    translate CR/LF and stop at 0x1A; ``O_BINARY`` prevents it there)."""
    values = _control_bytes_column()[which]
    raw = values.tobytes()
    assert {0x0A, 0x0D, 0x1A} <= set(raw)
    stamp = 1_234_567_890_123_456_789
    monkeypatch.setattr(time, "time_ns", lambda: stamp)
    normal, deltas, _ = _write_file(tmp_path, values, [1, 2], _rng(5), name="normal.pyr")
    with pf.PyramidReader(str(normal)) as reader:
        want = {e.level: reader.read_level(e.level, 0, e.count) for e in reader.header.levels}

    spy = FdSpy(monkeypatch)
    monkeypatch.setattr(pf, "_HAS_PREAD", False)
    monkeypatch.setattr(pf, "_HAS_PWRITE", False)
    fallback, _, _ = _write_file(tmp_path, values, [1, 2], _rng(5), name="fallback.pyr")
    assert spy.calls["write"] >= 16  # two headers and the 7 arrays of each level
    assert spy.calls["lseek"] >= spy.calls["write"]
    assert fallback.read_bytes() == normal.read_bytes()
    with pf.PyramidReader(str(fallback)) as reader:
        for entry in reader.header.levels:
            got = reader.read_level(entry.level, 0, entry.count)
            for name in LEVEL_ARRAYS:
                assert getattr(got, name).tobytes() == getattr(want[entry.level], name).tobytes()
            _same_level(got, deltas[entry.level], 0, entry.count)
            part = reader.read_level(entry.level, 1, entry.count)  # unaligned start offsets
            _same_level(part, deltas[entry.level], 1, entry.count)
    assert spy.calls["read"] >= 8
    assert spy.calls["lseek"] >= spy.calls["read"] + spy.calls["write"]
    assert spy.calls["pread"] == spy.calls["pwrite"] == 0


@pytest.mark.parametrize("fallback", [False, True], ids=["native", "lseek-fallback"])
def test_enospc_from_a_positioned_write_propagates_and_abort_cleans_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fallback: bool
) -> None:
    if fallback:
        monkeypatch.setattr(pf, "_HAS_PWRITE", False)
    # the call that writes: os.pwrite, or os.write after an lseek where there is none (Windows)
    call = "pwrite" if pf._HAS_PWRITE else "write"
    tmp = tmp_path / "full.tmp"
    writer = pf.PyramidWriter(str(tmp), 100_000, np.dtype(np.float64), [1, 2], KEY)
    real = getattr(os, call)

    def full(fd: int, data: Any, *offset: int) -> int:
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(os, call, full)
    with pytest.raises(OSError, match="No space") as info:
        _build(np.arange(100_000.0), _rng(6), sinks=[writer])
    assert info.value.errno == errno.ENOSPC
    writer.abort()
    assert not tmp.exists()

    monkeypatch.setattr(os, call, real)
    late = pf.PyramidWriter(str(tmp_path / "late.tmp"), 640, np.dtype(np.float64), [1], KEY)
    _build(np.arange(640.0), _rng(7), sinks=[late])
    monkeypatch.setattr(os, call, full)
    with pytest.raises(OSError, match="No space"):
        late.finish(_stats(np.arange(640.0)), MONOTONIC)
    late.abort()
    assert list(tmp_path.iterdir()) == []

    with pytest.raises(OSError, match="No space"):
        pf.PyramidWriter(str(tmp_path / "early.tmp"), 640, np.dtype(np.float64), [1], KEY)
    assert list(tmp_path.iterdir()) == []  # nothing left behind by a failed constructor


def test_an_existing_temporary_name_is_never_overwritten(tmp_path: Path) -> None:
    tmp = tmp_path / "taken.tmp"
    tmp.write_bytes(b"someone else's")
    with pytest.raises(FileExistsError):
        pf.PyramidWriter(str(tmp), 64, np.dtype(np.float64), [1], KEY)
    assert tmp.read_bytes() == b"someone else's"


def test_writer_argument_and_order_errors(tmp_path: Path) -> None:
    n = 5_000
    writer = pf.PyramidWriter(str(tmp_path / "o.tmp"), n, np.dtype(np.float64), [1, 2], KEY)
    builder = d.PyramidBuilder(n, np.dtype(np.float64), emit_from=1)
    builder.feed(np.arange(n, dtype=np.float64))
    builder.finish()
    deltas = {dl.level: dl for dl in builder.take_deltas()}
    with pytest.raises(ValueError, match="cannot follow"):
        writer.write(d.PyramidLevel.from_records(1, n, 3, deltas[1].records(3, 10)))
    other = d.PyramidBuilder(n + 1, np.dtype(np.float64))
    other.feed(np.arange(n + 1, dtype=np.float64))
    other.finish()
    with pytest.raises(ValueError, match="rows"):
        writer.write(other.take_deltas()[0])
    f4 = d.PyramidBuilder(n, np.dtype(np.float32))
    f4.feed(np.arange(n, dtype=np.float32))
    f4.finish()
    with pytest.raises(ValueError, match="field vmin"):
        writer.write(f4.take_deltas()[0])
    with pytest.raises(ValueError, match="not complete"):
        writer.finish(_stats(np.arange(float(n))), MONOTONIC)
    writer.write(deltas[1])
    writer.write(d.PyramidLevel.from_records(2, n, 0, deltas[2].records(0, 1)))
    with pytest.raises(ValueError, match="level 2: 1 of 2"):
        writer.finish(_stats(np.arange(float(n))), MONOTONIC)
    writer.write(d.PyramidLevel.from_records(2, n, 1, deltas[2].records(1, 2)))
    with pytest.raises(ValueError, match="sorted"):
        writer.finish(_stats(np.arange(float(n))), {"sorted": "upwards"})
    with pytest.raises(TypeError):
        writer.finish(_stats(np.arange(float(n))), [("sorted", "no")])  # type: ignore[arg-type]
    writer.finish(_stats(np.arange(float(n))), {"sorted": "increasing", "first_break_row": None})
    writer.abort()


def test_levels_the_file_does_not_hold_are_ignored(tmp_path: Path) -> None:
    """The scanner hands every delta it takes to its sink; a file of levels 2-3 skips L1."""
    values = _values("f8", 300_000, _rng(12))
    tmp = tmp_path / "skip.tmp"
    writer = pf.PyramidWriter(str(tmp), len(values), values.dtype, [2, 3], KEY)
    deltas = _build(values, _rng(13), emit_from=1, sinks=[writer])
    writer.finish(_stats(values), MONOTONIC)
    with pf.PyramidReader(str(tmp)) as reader:
        assert reader.header.finest == 2
        assert [e.level for e in reader.header.levels] == [2, 3]
        for level in (2, 3):
            count = d.level_count(len(values), level)
            _same_level(reader.read_level(level, 0, count), deltas[level], 0, count)
        with pytest.raises(ValueError, match="holds levels 2, 3"):
            reader.read_level(1, 0, 1)


@pytest.mark.parametrize(
    "case",
    [
        (100, "f8", [], KEY, ValueError),
        (100, "f8", [2], KEY, ValueError),
        (100, "f8", [1, 1], KEY, ValueError),
        (-1, "f8", [1], KEY, ValueError),
        (100, "S8", [1], KEY, ValueError),
        (100, "f8", [1], {"size": np.int64(3)}, ValueError),
        (100, "f8", [1], {"x": float("nan")}, ValueError),
        (100, "f8", [1], {1: "a"}, ValueError),
        (100, "f8", [1], [("path", "/x")], TypeError),
        (True, "f8", [1], KEY, TypeError),
    ],
)
def test_writer_refuses_bad_arguments(tmp_path: Path, case: tuple[Any, ...]) -> None:
    n, dtype, levels, key, error = case
    with pytest.raises(error):
        pf.PyramidWriter(str(tmp_path / "bad.tmp"), n, np.dtype(dtype), levels, key)
    assert list(tmp_path.iterdir()) == []


def test_touch_marks_the_file_live(tmp_path: Path) -> None:
    tmp = tmp_path / "t.tmp"
    writer = pf.PyramidWriter(str(tmp), 64, np.dtype(np.float64), [1], KEY)
    os.utime(tmp, (1_000_000, 1_000_000))
    writer.touch()
    assert time.time() - tmp.stat().st_mtime < 60
    if sys.platform == "win32":
        # Windows refuses to delete a file that is open: it cannot vanish from under the writer
        with pytest.raises(PermissionError):
            tmp.unlink()
        writer.touch()
    else:
        tmp.unlink()
        with pytest.raises(FileNotFoundError):
            writer.touch()
    writer.abort()
    assert not tmp.exists()


def test_a_dropped_writer_removes_its_file_and_a_dropped_reader_closes(tmp_path: Path) -> None:
    tmp = tmp_path / "dropped.tmp"
    writer = pf.PyramidWriter(str(tmp), 64, np.dtype(np.float64), [1], KEY)
    fd = writer._fd
    del writer
    gc.collect()
    assert not tmp.exists()
    _assert_closed(fd)

    values = np.arange(64.0)
    path, _, _ = _write_file(tmp_path, values, [1], _rng(1))
    reader = pf.PyramidReader(str(path))
    rfd = reader._fd
    del reader
    gc.collect()
    _assert_closed(rfd)
    assert path.exists()


def test_reader_range_checks_and_close(good_file: Path) -> None:
    reader = pf.PyramidReader(str(good_file))
    assert reader.path == str(good_file)
    count = reader.header.levels[0].count
    with pytest.raises(ValueError, match="outside"):
        reader.read_level(1, 0, count + 1)
    with pytest.raises(ValueError, match="outside"):
        reader.read_level(1, 5, 4)
    with pytest.raises(ValueError, match="outside"):
        reader.read_level(1, -1, 3)
    open_before = not reader.closed
    reader.close()
    reader.close()
    assert open_before
    assert reader.closed
    with pytest.raises(ValueError, match="closed"):
        reader.read_level(1, 0, 1)


def test_the_writer_is_a_level_sink(tmp_path: Path) -> None:
    writer = pf.PyramidWriter(str(tmp_path / "s.tmp"), 64, np.dtype(np.float64), [1], KEY)
    sink: LevelSinkLike = writer  # statically checked against the scanner's Protocol
    assert callable(sink.write)
    assert callable(sink.touch)
    writer.abort()


@pytest.mark.skipif(sys.platform == "win32", reason="Windows refuses to delete an open file")
def test_a_reader_survives_the_file_being_replaced_or_deleted(tmp_path: Path) -> None:
    """Another instance replacing or evicting the entry does not disturb an open reader
    (POSIX keeps the inode; Windows refuses the delete instead)."""
    values = _values("f8", 70_000, _rng(14))
    path, deltas, _ = _write_file(tmp_path, values, [1, 2], _rng(15))
    with pf.PyramidReader(str(path)) as reader:
        path.unlink()
        count = d.level_count(len(values), 1)
        _same_level(reader.read_level(1, 0, count), deltas[1], 0, count)


# ------------------------------------------------------------------------------ static checks
def _calls(tree: ast.AST) -> Iterator[ast.Call]:
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            yield node


def _is_os_attr(node: ast.AST, attr: str) -> bool:
    return (
        isinstance(node, ast.Attribute)
        and node.attr == attr
        and isinstance(node.value, ast.Name)
        and node.value.id == "os"
    )


def _o_binary(node: ast.AST) -> bool:
    """``getattr(os, "O_BINARY", 0)`` somewhere in a ``|`` expression."""
    for sub in ast.walk(node):
        if (
            isinstance(sub, ast.Call)
            and isinstance(sub.func, ast.Name)
            and sub.func.id == "getattr"
            and len(sub.args) == 3
            and isinstance(sub.args[0], ast.Name)
            and sub.args[0].id == "os"
            and isinstance(sub.args[1], ast.Constant)
            and sub.args[1].value == "O_BINARY"
            and isinstance(sub.args[2], ast.Constant)
            and sub.args[2].value == 0
        ):
            return True
    return False


def test_every_os_open_passes_o_binary_and_nothing_memory_maps() -> None:
    tree = ast.parse(MODULE_FILE.read_text(encoding="utf-8"))
    opens = [c for c in _calls(tree) if _is_os_attr(c.func, "open")]
    assert len(opens) == 2  # the writer and the reader
    for call in opens:
        assert len(call.args) >= 2
        flags = call.args[1]
        assert isinstance(flags, ast.BinOp)
        assert isinstance(flags.op, ast.BitOr)
        assert _o_binary(flags), ast.unparse(call)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all(alias.name.partition(".")[0] != "mmap" for alias in node.names)
        if isinstance(node, ast.ImportFrom):
            assert (node.module or "").partition(".")[0] != "mmap"
        if isinstance(node, ast.Attribute):
            assert node.attr not in {"memmap", "open_memmap", "mmap"}
        if isinstance(node, ast.keyword):
            assert node.arg != "mmap_mode"
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    assert "open" not in names  # no builtins.open: every descriptor comes from os.open


def test_the_module_only_reads_with_positioned_calls() -> None:
    """Values reach memory through ``os.pread`` (or the ``lseek`` + ``os.read`` fallback),
    never through ``np.fromfile`` or a file object's ``read``."""
    tree = ast.parse(MODULE_FILE.read_text(encoding="utf-8"))
    reads = [
        c
        for c in _calls(tree)
        if isinstance(c.func, ast.Attribute)
        and c.func.attr in {"read", "pread", "fromfile", "readinto"}
    ]
    assert reads
    for call in reads:
        assert _is_os_attr(call.func, "read") or _is_os_attr(call.func, "pread"), ast.unparse(call)
