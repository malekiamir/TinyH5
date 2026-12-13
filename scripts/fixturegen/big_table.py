"""``big_table.h5``: a long compound table behind a two-compressor filter pipeline.

``/table`` is a 1-D compound dataset ``{id <i8, value <f8, flag ?, kind enum i1 {A, B, C},
code S8, note vlen utf-8, ts <i8}`` with ``profile.table_rows`` rows, chunks of 65,536 rows and
the pipeline shuffle → Zstandard (level 3) → gzip 4, built with ``make_dcpl`` because h5py's
``create_dataset`` cannot stack two compressors. ``ts`` holds nanoseconds since the Unix epoch
(attributes ``ts_units`` and ``datetime_fields`` say so).

Rows are generated vectorised, 1,048,576 at a time: 16 whole chunks, so every chunk is
compressed and written exactly once and memory does not grow with the row count.

Run stand-alone with ``PYTHONPATH=scripts python -m fixturegen.big_table --out DIR``.
"""

from __future__ import annotations

import time
from typing import Any, Final

import h5py
import hdf5plugin
import numpy as np

from fixturegen.common import (
    FixtureContext,
    FixtureResult,
    atomic_output,
    create_with_dcpl,
    main_for,
    make_dcpl,
)

NAME: Final = "big_table"
FILENAME: Final = "big_table.h5"
TABLE_PATH: Final = "/table"

CHUNK_ROWS: Final = 65_536
CHUNKS_PER_BLOCK: Final = 16
BLOCK_ROWS: Final = CHUNK_ROWS * CHUNKS_PER_BLOCK  # 1,048,576
ZSTD_LEVEL: Final = 3
GZIP_LEVEL: Final = 4
#: Filter pipeline in order: shuffle, Zstandard (hdf5plugin), deflate.
FILTER_IDS: Final = (2, 32015, 1)

FIELDS: Final = ("id", "value", "flag", "kind", "code", "note", "ts")
KIND_LABELS: Final = {"A": 0, "B": 1, "C": 2}
#: ``code = CODES[row % len(CODES)]``; "NOVEMBER" fills all 8 bytes (no NUL terminator).
CODES: Final = ("ALPHA", "BRAVO", "CHARLIE", "DELTA", "ECHO", "FOXTROT", "NOVEMBER")
NOTE_POOL_SIZE: Final = 256
NOTE_MIN_CHARS: Final = 8
NOTE_MAX_CHARS: Final = 40
#: The first notes of the pool are fixed so every table has these scripts in it.
FIXED_NOTES: Final = (
    "plain ascii note",
    "naïve café crème brûlée",
    "Grüße aus Köln",
    "日本語のメモ・東京",
    "emoji 🚀 launch 🌍",
    "Ωμέγα και άλφα",
    "  leading and trailing  ",
)
_NOTE_ALPHABET: Final = (
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    "      .,;:-_/()"
    "äöüßéèêçñøåæœÄÖÜÉ"
    "αβγδεΩπσ"
    "日本語東京中文한국어"
    "→★✓€£"
    "😀🚀🌍"
)

#: 2020-01-01T00:00:00Z in nanoseconds since the Unix epoch.
T0_NS: Final = 1_577_836_800_000_000_000
TS_STEP_NS: Final = 1_000_000
TS_UNITS: Final = "nanoseconds since 1970-01-01T00:00:00Z"

FORMULAS: Final = {
    "id": "row",
    "value": "standard normal from the seeded generator (exact values in samples)",
    "flag": "row % 3 == 0",
    "kind": "uniform over kind_labels from the seeded generator",
    "code": "codes[row % len(codes)]",
    "note": "note_pool[k] with k uniform in [0, 256) from the seeded generator",
    "ts": "t0_ns + row * ts_step_ns + jitter with 0 <= jitter < ts_step_ns (strictly increasing)",
}


def table_dtype() -> np.dtype[Any]:
    """The in-memory dtype of a ``/table`` row (h5py maps it to the HDF5 compound)."""
    return np.dtype(
        [
            ("id", "<i8"),
            ("value", "<f8"),
            ("flag", "?"),
            ("kind", h5py.enum_dtype(KIND_LABELS, basetype="i1")),
            ("code", "S8"),
            ("note", h5py.string_dtype("utf-8")),
            ("ts", "<i8"),
        ]
    )


def make_note_pool(rng: np.random.Generator) -> list[str]:
    """256 distinct strings of 8-40 characters, ASCII and non-ASCII (incl. astral emoji)."""
    pool = list(FIXED_NOTES)
    seen = set(pool)
    alphabet = list(_NOTE_ALPHABET)
    while len(pool) < NOTE_POOL_SIZE:
        length = int(rng.integers(NOTE_MIN_CHARS, NOTE_MAX_CHARS + 1))
        note = "".join(alphabet[int(i)] for i in rng.integers(0, len(alphabet), length))
        if note not in seen:
            seen.add(note)
            pool.append(note)
    return pool


def sample_rows(rows: int, chunk_rows: int, block_rows: int) -> list[int]:
    """Rows recorded in the manifest: both ends, chunk and block boundaries, the middle."""
    candidates = {
        0,
        1,
        2,
        chunk_rows - 1,
        chunk_rows,
        block_rows - 1,
        block_rows,
        rows // 2,
        rows - 2,
        rows - 1,
    }
    return sorted(r for r in candidates if 0 <= r < rows)


def _fill_block(
    block: np.ndarray[Any, Any],
    start: int,
    rng: np.random.Generator,
    codes: np.ndarray[Any, Any],
    notes: np.ndarray[Any, Any],
) -> None:
    """Fill ``block`` with rows ``start ... start + len(block) - 1``. The generator is drawn in
    a fixed order (value, kind, note, jitter) so the table is reproducible."""
    n = len(block)
    block["value"] = rng.standard_normal(n)
    block["kind"] = rng.integers(0, len(KIND_LABELS), size=n, dtype=np.int8)
    scratch = rng.integers(0, len(notes), size=n, dtype=np.int64)
    np.take(notes, scratch, out=block["note"], mode="clip")
    ts = rng.integers(0, TS_STEP_NS, size=n, dtype=np.int64)  # jitter, turned into ts below
    rows = np.arange(start, start + n, dtype=np.int64)
    block["id"] = rows
    np.remainder(rows, 3, out=scratch)
    np.equal(scratch, 0, out=block["flag"])
    np.remainder(rows, len(CODES), out=scratch)
    np.take(codes, scratch, out=block["code"], mode="clip")
    rows *= TS_STEP_NS
    ts += rows
    ts += T0_NS
    block["ts"] = ts


def _row_to_json(row: int, rec: Any) -> dict[str, Any]:
    labels = {v: k for k, v in KIND_LABELS.items()}
    note = rec["note"]
    return {
        "row": row,
        "id": int(rec["id"]),
        "value": float(rec["value"]),
        "flag": bool(rec["flag"]),
        "kind": int(rec["kind"]),
        "kind_label": labels[int(rec["kind"])],
        "code": bytes(rec["code"]).decode("ascii"),
        "note": note.decode("utf-8") if isinstance(note, bytes) else str(note),
        "ts": int(rec["ts"]),
    }


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def _verify(
    f: h5py.File, rows: int, chunk_rows: int, samples: list[dict[str, Any]], pool: list[str]
) -> None:
    dset = f[TABLE_PATH]
    dsid = dset.id
    _check(tuple(int(s) for s in dset.shape) == (rows,), f"/table shape {dset.shape}")
    _check(tuple(dset.chunks) == (chunk_rows,), f"/table chunks {dset.chunks}")
    dtype = dset.dtype
    _check(tuple(dtype.names or ()) == FIELDS, f"/table fields {dtype.names}")
    _check(h5py.check_enum_dtype(dtype["kind"]) == KIND_LABELS, "/table kind is not the enum")
    string_info = h5py.check_string_dtype(dtype["note"])
    _check(
        string_info is not None and string_info.encoding == "utf-8" and string_info.length is None,
        "/table note is not a vlen UTF-8 string",
    )
    _check(dtype["code"] == np.dtype("S8") and dtype["flag"] == np.dtype("?"), "/table types")
    dcpl = dsid.get_create_plist()
    pipeline = [dcpl.get_filter(i) for i in range(int(dcpl.get_nfilters()))]
    ids = tuple(int(p[0]) for p in pipeline)
    _check(ids == FILTER_IDS, f"/table filter pipeline {ids}, expected {FILTER_IDS}")
    _check(tuple(int(v) for v in pipeline[1][2]) == (ZSTD_LEVEL,), "/table Zstd level")
    _check(tuple(int(v) for v in pipeline[2][2]) == (GZIP_LEVEL,), "/table gzip level")
    expected_chunks = -(-rows // chunk_rows)
    _check(int(dsid.get_num_chunks()) == expected_chunks, "/table is missing chunks")
    _check(dset.attrs["ts_units"] == TS_UNITS, "/table ts_units attribute")
    fields = [x.decode() if isinstance(x, bytes) else str(x) for x in dset.attrs["datetime_fields"]]
    _check(fields == ["ts"], f"/table datetime_fields attribute {fields}")

    pool_set = set(pool)
    for sample in samples:
        row = sample["row"]
        got = _row_to_json(row, dset[row])
        _check(got == sample, f"/table row {row} reads {got}, wrote {sample}")
        _check(got["id"] == row and got["flag"] == (row % 3 == 0), f"/table row {row} formula")
        _check(got["code"] == CODES[row % len(CODES)], f"/table row {row} code")
        _check(got["note"] in pool_set, f"/table row {row} note is not from the pool")
    # ts over the first and last chunk and across the first chunk boundary.
    windows = {(0, min(chunk_rows, rows)), (max(0, rows - chunk_rows), rows)}
    if rows > chunk_rows:
        windows.add((chunk_rows - 2, min(chunk_rows + 2, rows)))
    for a, b in sorted(windows):
        ts = np.asarray(dset.fields("ts")[a:b], dtype=np.int64)
        base = T0_NS + np.arange(a, b, dtype=np.int64) * TS_STEP_NS
        jitter = ts - base
        _check(bool(np.all(np.diff(ts) > 0)), f"/table ts not increasing in rows {a}:{b}")
        _check(
            bool(np.all((jitter >= 0) & (jitter < TS_STEP_NS))),
            f"/table ts off its formula in rows {a}:{b}",
        )


def generate(ctx: FixtureContext) -> FixtureResult:
    """big_table.h5: a compound table of profile.table_rows rows, shuffle → Zstd → gzip."""
    rows = int(ctx.profile.table_rows)
    if rows < 1:
        raise ValueError(f"big_table needs at least one row, not {rows}")
    if T0_NS + rows * TS_STEP_NS > np.iinfo(np.int64).max:
        raise ValueError(f"{rows} rows would overflow the int64 nanosecond timestamps")
    # HDF5 requires chunk <= extent for fixed-size dimensions.
    chunk_rows = min(CHUNK_ROWS, rows)
    block_rows = chunk_rows * CHUNKS_PER_BLOCK
    dtype = table_dtype()
    pool = make_note_pool(ctx.rng(f"{NAME}.notes"))
    notes = np.empty(len(pool), dtype=object)
    notes[:] = pool
    codes = np.array([c.encode("ascii") for c in CODES], dtype="S8")
    wanted = sample_rows(rows, chunk_rows, block_rows)
    samples: list[dict[str, Any]] = []
    rng = ctx.rng(NAME)
    zstd = hdf5plugin.Zstd(clevel=ZSTD_LEVEL)
    zstd_filter = (int(zstd.filter_id), tuple(int(v) for v in zstd.filter_options))

    final = ctx.path(FILENAME)
    with atomic_output(final) as partial:
        with h5py.File(partial, "w") as f:
            dcpl = make_dcpl((chunk_rows,), shuffle=True, filters=[zstd_filter], deflate=GZIP_LEVEL)
            dcpl.set_obj_track_times(False)
            dset = create_with_dcpl(f, TABLE_PATH.lstrip("/"), dtype, (rows,), dcpl)
            dset.attrs["ts_units"] = TS_UNITS
            dset.attrs["datetime_fields"] = np.array(["ts"], dtype=h5py.string_dtype("utf-8"))
            buffer = np.empty(min(block_rows, rows), dtype=dtype)
            started = time.perf_counter()
            last_log = started
            for start in range(0, rows, block_rows):
                stop = min(start + block_rows, rows)
                block = buffer[: stop - start]
                _fill_block(block, start, rng, codes, notes)
                samples.extend(
                    _row_to_json(r, block[r - start]) for r in wanted if start <= r < stop
                )
                # One write per chunk. A single 1,048,576-row write peaked at 274 MiB RSS
                # (HDF5 converts the whole selection, vlen strings included, at once);
                # chunk-sized writes peak at 152 MiB. Each chunk is still written once.
                for c0 in range(start, stop, chunk_rows):
                    c1 = min(c0 + chunk_rows, stop)
                    dset[c0:c1] = block[c0 - start : c1 - start]
                now = time.perf_counter()
                if now - last_log >= 5.0 or stop == rows:
                    rate = stop / max(now - started, 1e-9)
                    ctx.log(
                        f"/table: {stop:,}/{rows:,} rows ({100 * stop / rows:.1f} %), "
                        f"{rate:,.0f} rows/s"
                    )
                    last_log = now
            del buffer, block
        with h5py.File(partial, "r") as f:
            _verify(f, rows, chunk_rows, samples, pool)

    info: dict[str, Any] = {
        "path": TABLE_PATH,
        "rows": rows,
        "chunk_rows": chunk_rows,
        "block_rows": block_rows,
        "fields": list(FIELDS),
        "dtypes": {
            "id": "<i8",
            "value": "<f8",
            "flag": "bool",
            "kind": "enum int8",
            "code": "S8",
            "note": "vlen utf-8",
            "ts": "<i8",
        },
        "filters": list(FILTER_IDS),
        "zstd_level": ZSTD_LEVEL,
        "gzip_level": GZIP_LEVEL,
        "codes": list(CODES),
        "kind_labels": dict(KIND_LABELS),
        "t0_ns": T0_NS,
        "ts_step_ns": TS_STEP_NS,
        "ts_units": TS_UNITS,
        "datetime_fields": ["ts"],
        "formulas": dict(FORMULAS),
        "note_pool": pool,
        "samples": samples,
    }
    return FixtureResult(NAME, files=[FILENAME], info=info)


if __name__ == "__main__":
    raise SystemExit(main_for(generate))
