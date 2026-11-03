# TinyH5

A cross-platform, **read-only** HDF5 viewer. Open any HDF5 file, from 1 KB to hundreds of
gigabytes, on a laptop with 4 GB of RAM; browse it, inspect it and plot its columns, and the
application never freezes, never runs out of memory and never crashes.

**Status: pre-alpha.** Milestone 2 (Browse) is done: the window opens files, browses them in a
lazy tree, and shows each object's metadata, attributes and an h5py snippet. There is no data
grid yet (Milestone 3) and no plotting (Milestone 4). The design is in
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), measurements in
[docs/PERFORMANCE.md](docs/PERFORMANCE.md), and progress in [CHANGELOG.md](CHANGELOG.md).

## Running it

Requires [uv](https://docs.astral.sh/uv/) 0.8 or newer; uv downloads Python 3.12 for the
project.

```sh
uv sync                                      # runtime and dev dependencies
uv run tinyh5                                # the welcome screen: Open File..., Open Sample File
uv run tinyh5 data.h5 /group/dataset         # open a file and select an object in it
uv run tinyh5 a.h5 b.h5 /results             # several files; "/path" belongs to the file before it
uv run python -m tinyh5 data.h5::/group      # the same entry point, FILE::/OBJECT form
```

Files can also be dropped anywhere on the window or picked from recent files. Several files
can be open at once; files with the same name are told apart by their folder.

What M2 shows:

- **Tree** (left): every group, dataset, named datatype and link, with a type badge
  (`float32 · 4096×4096×300`) and the size on disk. Groups list their links in pages of 1,000
  as you scroll (10,000 per page, from the background worker, deep in a large group), at most
  100,000 at a time ("Show links N–M" rows move the window), so a group with millions of links
  opens at once. Type to jump to a sibling; the filter field (⌘F / Ctrl+F) searches the names
  already loaded.
- **Summary** (center) and **Inspector** (right): shape, type with compound fields expanded,
  logical and stored size, layout, chunks, filters (with an install hint when one is missing),
  fill value, dimension scales, virtual sources, attributes with "Show more" (previews of
  variable-length values, such as strings, follow from the background worker), and Copy as
  Code.
- **Navigation**: the breadcrumb, Go to Path (⌘L / Ctrl+L), Back and Forward (⌘[ ⌘] on macOS,
  Alt+← Alt+→ elsewhere). Menu entries show their shortcuts; About, the three Theme choices,
  Restart Background Worker and the recent files have none.
- **Status bar**: background tasks (click to cancel) and the memory gauge (used vs budget).
- Light and dark themes follow the OS (View > Theme overrides it). ⌘⇧D / Ctrl+Shift+D shows the
  responsiveness overlay.

Settings and logs live in the platform folders (`~/Library/Logs/TinyH5` on macOS,
`%LOCALAPPDATA%\TinyH5\Logs` on Windows, `~/.local/state/TinyH5/log` on Linux);
`TINYH5_APP_DIR=DIR` moves config, logs and cache under `DIR`. Help > About TinyH5 shows the
library versions, the log folder and the third-party licences.

## How it stays small and responsive

- Every read is a bounded, chunk-aligned hyperslab whose memory cost is estimated before it
  runs. Reads that would not fit are split, downsampled or refused with a clear message.
- One global memory budget (25 % of RAM by default, clamped to 256 MB-2 GB) covers the block
  cache, HDF5 caches, the tree's names and badges and decoded strings, and is shown live in the
  status bar.
- HDF5 is touched only from one I/O thread and from a separate worker process; the UI thread
  never waits on I/O. Calls that would hold Python's GIL long (counting or listing deep into
  huge groups, very large or variable-length attribute values, including the previews of
  string attributes) run in the worker process.

## Development

```sh
uv sync --all-groups                          # runtime, dev and fixture dependencies
uv run python scripts/make_fixtures.py --ci   # about 50 MB of test files in ./fixtures
uv run pytest                                 # also regenerates stale ci fixtures
uv run ruff check . && uv run ruff format --check . && uv run mypy
```

GUI tests run offscreen (`QT_QPA_PLATFORM=offscreen`, set by `tests/conftest.py`). Timing
assertions use the relaxed CI limits unless `TINYH5_STRICT_TIMING=1` is set; scenario R7b also
multiplies them by the runner's measured CPU slowdown (`tests/timing.py`, never below 1).
On macOS, `TINYH5_NATIVE_GUI=1` also runs one launch test on the native window system (a
window appears for about 2 s); the macOS CI job sets it.

`--profile full` fixtures need about 14 GB of disk (big_table.h5 alone is about 13.3 GB).
Generate them with `uv run python scripts/make_fixtures.py --profile full` before running
`TINYH5_FIXTURE_PROFILE=full uv run pytest`: only ci fixtures are generated on demand. CI uses
`--ci`. The large-fixture scenario test reads the 2,000,000-link file from `TINYH5_WIDE_2M`.

Measurements: `uv run python scripts/measure_m1.py` (core) and
`uv run python scripts/measure_m2.py [--wide-2m PATH] [--native]` (the application) rewrite
their sections of `docs/PERFORMANCE.md`.

## License

MIT. Qt is used under the LGPLv3 through PySide6 and is shipped as replaceable shared
libraries; the About dialog lists the third-party notices, and the installers (Milestone 6)
will ship them.
