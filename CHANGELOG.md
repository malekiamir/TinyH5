# Changelog

All notable changes to TinyH5 are documented here. The format follows
[Keep a Changelog 1.1](https://keepachangelog.com/en/1.1.0/). Each milestone lists what was
cut, if anything, so nothing is left as a silent gap.

## [Unreleased]

### Milestone 1: Foundation

#### Added

- Project scaffold: `pyproject.toml` with exactly pinned dependencies, ruff, mypy (strict) and
  pytest configuration, MIT license, Python 3.12 pin.
- `docs/ARCHITECTURE.md`: module map, thread and process model, memory accounting, and the life
  of a read request from scroll event to painted cell.
- `tinyh5/core/` (no Qt imports): `sniff` (HDF5 signature at any user-block offset; friendly
  messages for HDF4, MAT v5 and NetCDF-3), `filehandle` (abstract `FileHandle`, `LocalH5File`
  with a lock retry using `locking=False`, a dataset pool with chunk caches sized per dataset,
  change and deletion detection, Refresh), `nodeinfo` (lazy metadata, paged child listing,
  attributes under the budget, link resolution that never blocks), `dtypes`, `filters`,
  `selection` (exact Python-int geometry for 10^10-row and 1 TB shapes), `cost` (the estimate
  made before every read), `slicer` (the only code that reads dataset values; chunk-aligned
  blocks, unwritten chunks served from the fill value, variable-length data capped by bytes),
  `blockcache` (LRU with byte accounting), `budget` (one global budget: 25 % of RAM, or of
  the Linux cgroup limit when lower, clamped to 256 MB-2 GB), `errors` (plain-sentence
  messages with details and hints), `sysmem` and `util`.
- `scripts/make_fixtures.py` with `ci`, `medium` and `full` profiles: `huge_sparse.h5`
  (1.10 TB logical), `huge_contig.h5`, `big_table.h5` (2x10^8 rows in full mode),
  `wide_group.h5` (2,000,004 links in full mode, plus a 1,024-level path), `zoo.h5` and its
  companions, `pandas_store.h5` and the `bad_*` files. Generation is deterministic and
  records a manifest; tests regenerate stale ci fixtures on demand (51 MB, about 5 s).
- Tests: 3,587 pass. They include a static and a runtime read-path guard, the import-direction
  and no-Qt-in-core rules, and a robustness walk over every fixture that allows no exception
  other than `TinyH5Error`.
- `.github/workflows/ci.yml`: lint job plus tests on Ubuntu, Windows and macOS arm64, and
  macOS Intel as an experimental job that may fail.
- `scripts/measure_m1.py` and `docs/PERFORMANCE.md`: every target this milestone can measure is
  met on an Apple Silicon laptop. Examples: open plus root listing under 1 ms; first page of
  the 2,000,004-link group 9.3 ms (target 300 ms); last rows of a 215 GB dataset 0.32 ms; a
  viewport of the 1.1 TB sparse dataset 9.0 ms on first read.

#### Changed from the specification

- `zoo.h5`'s widest compound has 2,340 fields, not 3,000: HDF5 limits a datatype message to
  64 KiB.
- The pandas HDFStore and PyTables objects live in `pandas_store.h5`, not `zoo.h5`. They are
  written by a separate process so pandas and PyTables never share a process with h5py.
- `zoo.h5` differs in 16 bytes between generations: h5py cannot turn off the timestamps of
  committed datatypes. Data and listings are identical.
- SWMR and files changed while open are tested with writer processes started by the tests;
  there is no static SWMR fixture.

#### Deferred to later milestones

- `Decimator` and `Stats` (Milestone 4) and `Adapters` (Milestone 5).
- The scripted memory session, its Linux `MemoryMax` CI job, the responsiveness watchdog and
  the 64-bit scroll-mapping test need the application (Milestones 2-4).
- CI has not run yet: the repository has no GitHub remote. Windows has not been run locally.

#### Known limitations

- In a 2,000,004-link old-style group, the last page takes 352 ms and the child count 377 ms
  (HDF5 walks the group's B-tree). Inspecting one child takes 29 ms because the metadata cache
  is capped at 32 MiB per file; the Milestone 2 tree must decide how many badges to fetch.
- HDF5 cannot size an attribute's variable-length data before reading it. `read_attr` holds
  all free budget during such a read and refuses afterwards if the value does not fit, but the
  read itself can briefly exceed the budget.
- Upstream bugs: h5py 3.16 does not byte-swap big-endian vlen elements (TinyH5 repairs them);
  hdf5plugin 7.1's SZ3 decodes norm2-mode data as zeros (not repairable; a strict xfail tracks
  it). SZIP needs an HDF5 build with libaec; the h5py wheels have none, so SZIP datasets show
  the unavailable-filter message.
- Virtual datasets: source existence ignores `HDF5_VDS_PREFIX`, and only the first 1,024 source
  files are checked for an HDF5 signature.
- Measured but not adopted: a dataset pool of 16 instead of 8 was faster on a 15-dataset
  rotation (0.13 ms vs 0.35 ms per read), and the chunk-cache bypass threshold could be 0. See
  `docs/PERFORMANCE.md`.
