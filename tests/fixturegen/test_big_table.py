"""big_table.h5, generated at the ci profile into a temporary directory."""

from __future__ import annotations

import dataclasses
import json
import subprocess
import sys
import textwrap
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest
from fixturegen import big_table
from fixturegen.common import PROFILES, FixtureContext, Profile

from tests.guard import allow_direct_reads

SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts"
CI_ROWS = PROFILES["ci"].table_rows
FIELDS = ("id", "value", "flag", "kind", "code", "note", "ts")
MiB = 1 << 20

Generated = tuple[Path, dict[str, Any]]


def _generate(out: Path, profile: Profile) -> Generated:
    ctx = FixtureContext(out, profile, verbose=False)
    with allow_direct_reads():  # the generator verifies its own output by reading it back
        result = big_table.generate(ctx)
    assert result.name == "big_table"
    assert result.files == ["big_table.h5"]
    info = json.loads(json.dumps(result.info))
    assert info == result.info
    return out / "big_table.h5", info


@pytest.fixture(scope="module")
def table(tmp_path_factory: pytest.TempPathFactory) -> Generated:
    return _generate(tmp_path_factory.mktemp("big_table"), PROFILES["ci"])


def _note(value: Any) -> str:
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def test_rows_chunks_and_fields(table: Generated) -> None:
    path, info = table
    assert info["rows"] == CI_ROWS
    assert info["chunk_rows"] == 65_536
    assert info["fields"] == list(FIELDS)
    with h5py.File(path, "r") as f:
        dset = f["/table"]
        assert tuple(int(s) for s in dset.shape) == (CI_ROWS,)
        assert dset.chunks == (65_536,)
        assert int(dset.id.get_num_chunks()) == CI_ROWS // 65_536
        dtype = dset.dtype
        assert dtype.names == FIELDS
        assert dtype["id"] == np.dtype("<i8")
        assert dtype["value"] == np.dtype("<f8")
        assert dtype["flag"] == np.dtype("?")
        assert h5py.check_enum_dtype(dtype["kind"]) == {"A": 0, "B": 1, "C": 2}
        assert dtype["kind"] == np.dtype("i1")
        assert dtype["code"] == np.dtype("S8")
        note = h5py.check_string_dtype(dtype["note"])
        assert note is not None
        assert note.encoding == "utf-8"
        assert note.length is None
        assert dtype["ts"] == np.dtype("<i8")
        file_type = dset.id.get_type()
        classes = {
            file_type.get_member_name(i).decode(): int(file_type.get_member_class(i))
            for i in range(int(file_type.get_nmembers()))
        }
    assert classes["kind"] == h5py.h5t.ENUM
    assert classes["flag"] == h5py.h5t.ENUM  # h5py stores numpy bool as an enum
    assert classes["note"] == h5py.h5t.STRING
    assert info["kind_labels"] == {"A": 0, "B": 1, "C": 2}


def test_filter_pipeline_in_order(table: Generated) -> None:
    path, info = table
    with h5py.File(path, "r") as f:
        dcpl = f["/table"].id.get_create_plist()
        pipeline = [dcpl.get_filter(i) for i in range(int(dcpl.get_nfilters()))]
    assert [int(p[0]) for p in pipeline] == [2, 32015, 1] == info["filters"]
    assert tuple(int(v) for v in pipeline[1][2]) == (3,)  # Zstandard level
    assert tuple(int(v) for v in pipeline[2][2]) == (4,)  # gzip level
    assert int(pipeline[1][1]) & h5py.h5z.FLAG_OPTIONAL == 0  # Zstandard is mandatory


def test_spot_checked_rows(table: Generated) -> None:
    path, info = table
    picks = [0, 1, 2, 3, 4, 65_535, 65_536, 99_999, CI_ROWS // 2, CI_ROWS - 1]
    with h5py.File(path, "r") as f, allow_direct_reads():
        dset = f["/table"]
        records = {row: dset[row] for row in picks}
        samples = {s["row"]: dset[s["row"]] for s in info["samples"]}
    codes = info["codes"]
    pool = set(info["note_pool"])
    for row, rec in records.items():
        assert int(rec["id"]) == row
        assert bool(rec["flag"]) == (row % 3 == 0)
        assert bytes(rec["code"]).decode("ascii") == codes[row % len(codes)]
        assert int(rec["kind"]) in (0, 1, 2)
        assert _note(rec["note"]) in pool
        jitter = int(rec["ts"]) - (info["t0_ns"] + row * info["ts_step_ns"])
        assert 0 <= jitter < info["ts_step_ns"]
    assert [s["row"] for s in info["samples"]] == sorted(
        {0, 1, 2, 65_535, 65_536, CI_ROWS // 2, CI_ROWS - 2, CI_ROWS - 1}
    )
    for sample in info["samples"]:
        rec = samples[sample["row"]]
        assert int(rec["id"]) == sample["id"] == sample["row"]
        assert float(rec["value"]) == sample["value"]
        assert bool(rec["flag"]) == sample["flag"]
        assert int(rec["kind"]) == sample["kind"] == info["kind_labels"][sample["kind_label"]]
        assert bytes(rec["code"]).decode("ascii") == sample["code"]
        assert _note(rec["note"]) == sample["note"]
        assert int(rec["ts"]) == sample["ts"]


def test_columns_follow_their_formulas(table: Generated) -> None:
    path, info = table
    with h5py.File(path, "r") as f, allow_direct_reads():
        dset = f["/table"]
        ts = np.asarray(dset.fields("ts")[:])
        value = np.asarray(dset.fields("value")[:])
        kind = np.asarray(dset.fields("kind")[:])
        code = np.asarray(dset.fields("code")[:])
        flag = np.asarray(dset.fields("flag")[:])
    rows = np.arange(CI_ROWS, dtype=np.int64)
    assert bool(np.all(np.diff(ts) > 0))  # strictly increasing
    jitter = ts - (info["t0_ns"] + rows * info["ts_step_ns"])
    assert int(jitter.min()) >= 0
    assert int(jitter.max()) < info["ts_step_ns"]
    np.testing.assert_array_equal(flag, rows % 3 == 0)
    expected_codes = np.array([c.encode("ascii") for c in info["codes"]], dtype="S8")
    np.testing.assert_array_equal(code, expected_codes[rows % len(info["codes"])])
    # Seeded standard normal and uniform kinds (262,144 draws: tolerances are > 10 sigma).
    assert abs(float(value.mean())) < 0.03
    assert abs(float(value.std()) - 1.0) < 0.03
    shares = np.bincount(kind.astype(np.int64), minlength=3) / CI_ROWS
    assert np.allclose(shares, 1 / 3, atol=0.01)


def test_attributes_and_epoch(table: Generated) -> None:
    path, info = table
    with h5py.File(path, "r") as f:
        attrs = f["/table"].attrs
        units = attrs["ts_units"]
        fields = [_note(x) for x in attrs["datetime_fields"]]
    assert _note(units) == "nanoseconds since 1970-01-01T00:00:00Z" == info["ts_units"]
    assert fields == ["ts"] == info["datetime_fields"]
    assert info["t0_ns"] == int(datetime(2020, 1, 1, tzinfo=UTC).timestamp()) * 10**9


def test_note_pool(table: Generated) -> None:
    _, info = table
    pool = info["note_pool"]
    assert len(pool) == len(set(pool)) == 256
    assert all(8 <= len(note) <= 40 for note in pool)
    assert any(note.isascii() for note in pool)
    assert sum(not note.isascii() for note in pool) > 100
    assert any(any(ord(ch) > 0xFFFF for ch in note) for note in pool)  # astral (emoji)
    assert all("\x00" not in note for note in pool)
    assert info["codes"] == ["ALPHA", "BRAVO", "CHARLIE", "DELTA", "ECHO", "FOXTROT", "NOVEMBER"]
    assert all(len(code) <= 8 for code in info["codes"])


def test_generation_is_deterministic(tmp_path: Path, table: Generated) -> None:
    path, info = table
    again, again_info = _generate(tmp_path, PROFILES["ci"])
    assert again_info == info
    assert again.read_bytes() == path.read_bytes()


def test_small_table_clamps_the_chunk(tmp_path: Path) -> None:
    profile = dataclasses.replace(PROFILES["ci"], table_rows=1000)
    path, info = _generate(tmp_path, profile)
    assert info["rows"] == 1000
    assert info["chunk_rows"] == 1000
    with h5py.File(path, "r") as f:
        assert f["/table"].chunks == (1000,)
        assert int(f["/table"].id.get_num_chunks()) == 1


def test_rejects_unusable_row_counts(tmp_path: Path) -> None:
    for rows in (0, 10**13):
        profile = dataclasses.replace(PROFILES["ci"], table_rows=rows)
        with pytest.raises(ValueError, match="row"):
            big_table.generate(FixtureContext(tmp_path, profile, verbose=False))
    assert list(tmp_path.iterdir()) == []


_PEAK_RSS_CHILD = textwrap.dedent(
    """
    import dataclasses, sys
    from pathlib import Path

    sys.path.insert(0, sys.argv[1])
    from fixturegen import big_table
    from fixturegen.common import PROFILES, FixtureContext

    profile = dataclasses.replace(PROFILES["ci"], table_rows=int(sys.argv[3]))
    big_table.generate(FixtureContext(Path(sys.argv[2]), profile, verbose=False))
    try:
        import resource
    except ImportError:  # Windows
        import psutil

        print(psutil.Process().memory_info().peak_wset)
    else:
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform.startswith("linux"):
            # Linux keeps in ru_maxrss the peak of the address space execve replaced: in a
            # child of fork or vfork, its parent's (pytest's) memory. VmHWM is this process's
            # own peak (KiB, like ru_maxrss there).
            with open("/proc/self/status", encoding="ascii") as status:
                peak = next(int(line.split()[1]) for line in status if line.startswith("VmHWM:"))
        print(peak if sys.platform == "darwin" else peak * 1024)
    """
)


def test_peak_rss_stays_below_200_mb_with_full_blocks(tmp_path: Path) -> None:
    """One full 1,048,576-row block plus a 1-row block (and a 1-row last chunk), in a fresh
    process so its peak (``ru_maxrss``; on Linux ``VmHWM``, as there ``ru_maxrss`` includes the
    parent's peak) measures the generator alone. Measured: 152 MiB at 16.7M rows."""
    rows = big_table.BLOCK_ROWS + 1
    proc = subprocess.run(
        [sys.executable, "-c", _PEAK_RSS_CHILD, str(SCRIPTS_DIR), str(tmp_path), str(rows)],
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    peak = int(proc.stdout.strip().splitlines()[-1])
    assert peak < 200 * MiB, f"peak RSS {peak / MiB:.1f} MiB"
    with h5py.File(tmp_path / "big_table.h5", "r") as f:
        assert tuple(int(s) for s in f["/table"].shape) == (rows,)
        assert int(f["/table"].id.get_num_chunks()) == big_table.CHUNKS_PER_BLOCK + 1
