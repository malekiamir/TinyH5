"""Plumbing shared by every fixture generator: profiles, context, results, atomic output and
low-level HDF5 helpers that h5py's high-level API does not cover."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import time
import zlib
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from importlib import metadata
from pathlib import Path
from typing import Any, Final

import h5py
import numpy as np

DEFAULT_SEED: Final = 20261031
MANIFEST_NAME: Final = "manifest.json"
MANIFEST_FORMAT: Final = 1
#: Fixture names understood by ``make_fixtures.py --only`` and recorded in the manifest.
FIXTURE_NAMES: Final = (
    "huge_sparse",
    "huge_contig",
    "big_table",
    "wide_group",
    "zoo",
    "pandas_store",
    "bad",
)
PROFILE_ORDER: Final = ("ci", "medium", "full")
#: Distributions that write the fixtures. The files and the info recorded about them depend on
#: their versions (HDF5's error texts, the filters hdf5plugin provides, PyTables' layout), so
#: those versions are part of :func:`generator_hash`.
LIBRARIES: Final = ("h5py", "hdf5plugin", "numpy", "pandas", "tables")
_PACKAGE_DIR: Final = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Profile:
    """Size knobs for one generation profile (``ci``, ``medium``, ``full``)."""

    name: str
    sparse_chunks: int  # chunks written into huge_sparse.h5:/sparse
    table_rows: int  # rows of big_table.h5:/table
    children: int  # children of wide_group.h5:/wide
    depth: int  # levels of wide_group.h5:/deep
    image_side: int  # side length of zoo.h5:/images/large
    pandas_rows: int  # rows of the frames in pandas_store.h5


PROFILES: Final[dict[str, Profile]] = {
    "ci": Profile("ci", 12, 262_144, 20_000, 1024, 2048, 10_000),
    "medium": Profile("medium", 20, 16_777_216, 200_000, 1024, 4096, 100_000),
    "full": Profile("full", 20, 200_000_000, 2_000_000, 1024, 8192, 1_000_000),
}


@dataclass
class FixtureContext:
    out_dir: Path
    profile: Profile
    seed: int = DEFAULT_SEED
    verbose: bool = True

    def rng(self, name: str) -> np.random.Generator:
        """Deterministic generator for ``name``: independent, reproducible streams per item."""
        return np.random.default_rng([self.seed, zlib.crc32(name.encode("utf-8"))])

    def path(self, filename: str) -> Path:
        return self.out_dir / filename

    def log(self, message: str) -> None:
        if self.verbose:
            print(f"  {message}", flush=True)


@dataclass
class FixtureResult:
    """What a generator produced. ``info`` must be JSON-serialisable: tests read it from the
    manifest (for example the coordinates of the chunks written into huge_sparse.h5)."""

    name: str
    files: list[str] = field(default_factory=list)  # names relative to out_dir
    skipped: dict[str, str] = field(default_factory=dict)  # optional item -> reason
    info: dict[str, Any] = field(default_factory=dict)


GeneratorFn = Callable[[FixtureContext], FixtureResult]


@contextlib.contextmanager
def atomic_output(final: Path) -> Iterator[Path]:
    """Yield ``<final>.partial`` to write into; rename it to ``final`` only on success.

    Close every HDF5 handle on the partial file before leaving the block (Windows cannot
    rename open files).
    """
    final.parent.mkdir(parents=True, exist_ok=True)
    partial = final.with_name(final.name + ".partial")
    partial.unlink(missing_ok=True)
    try:
        yield partial
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    os.replace(partial, final)


def set_ascii_attr(obj: Any, name: str, value: str) -> None:
    """Write a scalar, fixed-length, NULL-terminated ASCII string attribute.

    The HDF5 Image and Palette specification requires exactly this type for ``CLASS``,
    ``IMAGE_SUBCLASS``, ``IMAGE_VERSION`` and friends; h5py's default for ``np.bytes_`` is
    NULLPAD. ``obj`` is an h5py high-level object or an ObjectID.
    """
    oid = obj.id if hasattr(obj, "id") else obj
    raw = value.encode("ascii") + b"\x00"
    bname = name.encode("utf-8")
    tid = h5py.h5t.C_S1.copy()
    tid.set_size(len(raw))
    tid.set_strpad(h5py.h5t.STR_NULLTERM)
    tid.set_cset(h5py.h5t.CSET_ASCII)
    if h5py.h5a.exists(oid, bname):
        h5py.h5a.delete(oid, bname)
    aid = h5py.h5a.create(oid, bname, tid, h5py.h5s.create(h5py.h5s.SCALAR))
    aid.write(np.array(raw, dtype=f"S{len(raw)}"), mtype=tid)


def bitfield_type(nbytes: int, *, big_endian: bool = False) -> Any:
    """The predefined HDF5 bitfield type of ``nbytes`` bytes (``H5T_STD_B8LE`` and friends)."""
    if nbytes not in (1, 2, 4, 8):
        raise ValueError(f"bitfields are 1, 2, 4 or 8 bytes, not {nbytes}")
    return getattr(h5py.h5t, f"STD_B{8 * nbytes}{'BE' if big_endian else 'LE'}")


def make_dcpl(
    chunks: Sequence[int] | None,
    *,
    shuffle: bool = False,
    filters: Sequence[tuple[int, Sequence[int]]] = (),
    deflate: int | None = None,
    fletcher32: bool = False,
    alloc_time: int | None = None,
    fill_value: np.ndarray[Any, Any] | None = None,
) -> Any:
    """Build a dataset-creation property list. Filters run in call order: shuffle, then each
    ``(filter_id, cd_values)`` in ``filters`` (flagged mandatory), then deflate, then
    fletcher32. This is how a pipeline with two compressors (for example Zstd then gzip) is
    created, which h5py's ``create_dataset`` cannot express."""
    dcpl = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
    if chunks is not None:
        dcpl.set_chunk(tuple(int(c) for c in chunks))
    if shuffle:
        dcpl.set_shuffle()
    for filter_id, cd_values in filters:
        dcpl.set_filter(int(filter_id), h5py.h5z.FLAG_MANDATORY, tuple(int(v) for v in cd_values))
    if deflate is not None:
        dcpl.set_deflate(int(deflate))
    if fletcher32:
        dcpl.set_fletcher32()
    if alloc_time is not None:
        dcpl.set_alloc_time(alloc_time)
    if fill_value is not None:
        dcpl.set_fill_value(fill_value)
    return dcpl


def create_with_dcpl(
    parent: h5py.Group,
    name: str,
    dtype: np.dtype[Any],
    shape: Sequence[int],
    dcpl: Any,
    *,
    maxshape: Sequence[int | None] | None = None,
) -> h5py.Dataset:
    """Create ``parent[name]`` from a hand-built dcpl and return the high-level dataset."""
    tid = h5py.h5t.py_create(np.dtype(dtype), logical=True)
    dims = tuple(int(s) for s in shape)
    if maxshape is None:
        space = h5py.h5s.create_simple(dims)
    else:
        maxdims = tuple(h5py.h5s.UNLIMITED if m is None else int(m) for m in maxshape)
        space = h5py.h5s.create_simple(dims, maxdims)
    dsid = h5py.h5d.create(parent.id, name.encode("utf-8"), tid, space, dcpl=dcpl)
    return h5py.Dataset(dsid)


def allocated_bytes(path: Path) -> int:
    """Bytes actually allocated on disk (sparse-aware on POSIX)."""
    st = path.stat()
    blocks = getattr(st, "st_blocks", None)
    return int(blocks) * 512 if blocks is not None else int(st.st_size)


def human_bytes(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB", "PB"):
        if abs(n) < 1024 or unit == "PB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    raise AssertionError("unreachable")


def library_versions() -> dict[str, str]:
    """Versions of the HDF5 library h5py uses and of :data:`LIBRARIES`, read from their
    distribution metadata (nothing is imported)."""
    versions = {"hdf5": str(h5py.version.hdf5_version)}
    for name in LIBRARIES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = "not installed"
    return versions


def generator_hash() -> str:
    """Hash of every generator source file and of :func:`library_versions`: a manifest entry
    with another hash is stale."""
    digest = hashlib.sha256()
    for source in sorted(_PACKAGE_DIR.glob("*.py")):
        digest.update(source.name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(source.read_bytes())
        digest.update(b"\0")
    for name, version in sorted(library_versions().items()):
        digest.update(f"{name}={version}".encode())
        digest.update(b"\0")
    return digest.hexdigest()[:16]


def read_manifest(out_dir: Path) -> dict[str, Any]:
    """The manifest in ``out_dir`` (an empty one if none was written yet)."""
    path = out_dir / MANIFEST_NAME
    if not path.exists():
        return {"format": MANIFEST_FORMAT, "fixtures": {}}
    data: dict[str, Any] = json.loads(path.read_text("utf-8"))
    data.setdefault("fixtures", {})
    return data


def write_json_atomic(path: Path, data: Any) -> None:
    partial = path.with_name(path.name + ".partial")
    partial.write_text(json.dumps(data, indent=2, sort_keys=True, default=str) + "\n", "utf-8")
    os.replace(partial, path)


def record_result(
    out_dir: Path,
    result: FixtureResult,
    *,
    profile: Profile,
    seed: int,
    seconds: float,
    params: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Merge ``result`` into ``out_dir/manifest.json`` and return the new entry."""
    sizes = [out_dir / name for name in result.files if (out_dir / name).exists()]
    entry: dict[str, Any] = {
        "files": list(result.files),
        "skipped": dict(result.skipped),
        "info": result.info,
        "profile": profile.name,
        "params": dict(params) if params is not None else asdict(profile),
        "seed": seed,
        "seconds": round(seconds, 2),
        "bytes": sum(p.stat().st_size for p in sizes),
        "allocated_bytes": sum(allocated_bytes(p) for p in sizes),
        "generator_hash": generator_hash(),
        "libraries": library_versions(),
    }
    manifest = read_manifest(out_dir)
    manifest["format"] = MANIFEST_FORMAT
    manifest["fixtures"][result.name] = entry
    write_json_atomic(out_dir / MANIFEST_NAME, manifest)
    return entry


def main_for(generate: GeneratorFn, argv: Sequence[str] | None = None) -> int:
    """Run one generator stand-alone (``python -m fixturegen.<module> --out DIR``) and record
    its result in ``DIR/manifest.json``."""
    parser = argparse.ArgumentParser(description=generate.__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--profile", choices=sorted(PROFILES), default="ci")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    profile = PROFILES[args.profile]
    ctx = FixtureContext(args.out, profile, args.seed)
    started = time.perf_counter()
    result = generate(ctx)
    entry = record_result(
        args.out, result, profile=profile, seed=args.seed, seconds=time.perf_counter() - started
    )
    print(json.dumps({"name": result.name, **entry}, indent=2, default=str))
    return 0
