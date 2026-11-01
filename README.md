# TinyH5

A cross-platform, **read-only** HDF5 viewer. Open any HDF5 file, from 1 KB to hundreds of
gigabytes, on a laptop with 4 GB of RAM; browse it, inspect it and plot its columns, and the
application never freezes, never runs out of memory and never crashes.

**Status: pre-alpha.** Milestone 1 (core layer, fixtures, CI) is done; there is no GUI yet.
The window arrives with Milestone 2. The design is in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md),
measurements in [docs/PERFORMANCE.md](docs/PERFORMANCE.md), and progress in
[CHANGELOG.md](CHANGELOG.md).

## How it stays small

- Every read is a bounded, chunk-aligned hyperslab whose memory cost is estimated before it
  runs. Reads that would not fit are split, downsampled or refused with a clear message.
- One global memory budget (25 % of RAM by default, clamped to 256 MB-2 GB) covers the block
  cache, HDF5 caches, plot buffers and decoded strings, and is shown live in the status bar.
- HDF5 is touched only from one I/O thread and from a separate worker process; the UI thread
  never waits on I/O.

## Development

Requires [uv](https://docs.astral.sh/uv/) 0.8 or newer; uv downloads Python 3.12 for the
project.

```sh
uv sync --all-groups                          # runtime, dev and fixture dependencies
uv run python scripts/make_fixtures.py --ci   # about 50 MB of test files in ./fixtures
uv run pytest                                 # also regenerates stale ci fixtures
uv run ruff check . && uv run ruff format --check . && uv run mypy
```

`--profile full` fixtures need about 14 GB of disk (big_table.h5 alone is about 13.3 GB).
Generate them with `uv run python scripts/make_fixtures.py --profile full` before running
`TINYH5_FIXTURE_PROFILE=full uv run pytest`: only ci fixtures are generated on demand. CI uses
`--ci`.

## Trying the core layer

Until the window exists, the core layer can be used from `uv run python`:

```python
from tinyh5.core.blockcache import ENTRY_OVERHEAD, BlockCache
from tinyh5.core.budget import MemoryBudget
from tinyh5.core.filehandle import open_file
from tinyh5.core.nodeinfo import child_names, inspect_node
from tinyh5.core.slicer import ReadRequest, Slicer

budget = MemoryBudget()
slicer = Slicer(budget, BlockCache(budget, entry_overhead=ENTRY_OVERHEAD))
with open_file("fixtures/huge_sparse.h5", budget) as f:
    print(child_names(f, "/", 0, 100), inspect_node(f, "/sparse").badge)
    with slicer.read(f, ReadRequest("/sparse", (slice(0, 5), slice(0, 5)))) as result:
        print(result.cost.describe())
        print(result.array)
```

Every read is priced first; one that does not fit the budget raises a `TinyH5Error` subclass
with a plain-sentence message.

## License

MIT. Qt is used under the LGPLv3 through PySide6 and is shipped as replaceable shared
libraries; third-party notices are added with the packaging milestone.
