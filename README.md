# TinyH5

A cross-platform, **read-only** HDF5 viewer. Open any HDF5 file, from 1 KB to hundreds of
gigabytes, on a laptop with 4 GB of RAM; browse it, inspect it and plot its columns, and the
application never freezes, never runs out of memory and never crashes.

**Status: pre-alpha.** Milestone 1 (core layer, fixtures, CI) is in progress; there is no GUI
yet. The design is in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and progress is tracked in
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
project. The commands below become available as Milestone 1 lands.

```sh
uv sync --all-groups                          # runtime, dev and fixture dependencies
uv run python scripts/make_fixtures.py --ci   # ~150 MB of test files in ./fixtures
uv run pytest
uv run ruff check . && uv run ruff format --check . && uv run mypy
```

`--profile full` fixtures are about 12 GB and take 10-15 minutes to generate; CI uses `--ci`.

## License

MIT. Qt is used under the LGPLv3 through PySide6 and is shipped as replaceable shared
libraries; third-party notices are added with the packaging milestone.
