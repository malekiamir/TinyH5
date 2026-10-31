# TinyH5 Architecture

TinyH5 is a cross-platform, read-only HDF5 viewer. Any file, from 1 KB to 500 GB, must browse,
inspect and plot on a 4 GB laptop without freezing, exhausting memory or crashing. Six rules
shape the design: every read is a bounded hyperslab whose cost is estimated first; one global
memory budget covers every byte TinyH5 holds; the UI thread never touches HDF5; files open
read-only; features are identical on Windows, macOS and Linux; and no file, however broken,
takes the app down.

## 1. Module map

Dependencies point one way: `ui → services → core`.

**core:** pure Python, no Qt, `mypy --strict`, fully unit-testable.

| Module | Responsibility |
|---|---|
| `errors` | `TinyH5Error(user_message, detail, hint)` hierarchy; translation of h5py exceptions. |
| `budget`, `sysmem` | The global `MemoryBudget` (section 3); physical RAM detection. |
| `sniff` | Format detection by signature (HDF5 at offsets 0, 512, 1024, …); HDF4, MAT v5 and NetCDF-3 get a "not supported" message. |
| `filehandle` | `FileHandle` ABC (a remote backend can be added later) and `LocalH5File`: lock retry with `locking=False`, SWMR refresh, liveness checks, and a pool of open datasets with per-dataset chunk caches. |
| `dtypes`, `filters` | Readable type descriptions (compound fields flattened, enums, vlen, references, opaque, bitfield); filter table with availability and install hints. |
| `nodeinfo` | Lazy metadata: kind, shape, dtype, layout, chunks, filters, logical vs storage size, fill value, dimension scales, VDS sources, bounded attributes, paged children, object addresses for cycle detection. |
| `selection`, `cost` | Pure integer geometry, exact at 10¹⁰ rows: chunk-aligned block plans, plus the cost estimator and the read / split / refuse decision. |
| `slicer` | **The only code that reads dataset values.** |
| `blockcache` | Byte-accounted LRU keyed by (file, dataset, block, fields). |
| `decimator`, `stats`, `adapters` | Milestones 4–5: M4 and the min/max pyramid; streaming statistics and histograms; table views of compound, PyTables, pandas, NetCDF and image conventions. |

**services** (Milestone 2 on): `io_thread`, the interactive I/O thread and its priority queue;
`worker`, the spawned scan process and its IPC; a bridge that turns budget callbacks into Qt
signals.

**ui** (Milestone 2 on): main window, lazy tree, inspector, windowed grid with a 64-bit
scrollbar, plot and image views, command palette, themes. It talks to services through signals
only.

Two tests enforce these boundaries. The import test checks that `core` imports neither
`services` nor `ui`, that `services` never imports `ui`, that h5py is imported only in `core`,
and that Qt is never imported in `core`. The read-path guard fails any test that reads dataset
values outside `core/slicer.py`: a static check bans `read_direct`, `fields`, `asstr` and
low-level `DatasetID` reads elsewhere, and runtime wrappers around h5py's Python-level read
methods, `astype` and iteration included, require `slicer.py` on the call stack.

Every h5py call in `core` runs inside a guard that turns h5py exceptions into typed errors such
as `NotHDF5Error`, `FileGoneError`, `CorruptFileError` and `FilterUnavailableError`, so a broken
file becomes an inline message in one panel. External links are never followed while listing,
and a deleted file is detected before each read.

## 2. Thread and process model

- **UI thread.** Owns Qt, never imports h5py, never blocks. It posts requests and receives
  results through queued signals.
- **One interactive I/O thread.** h5py serialises every HDF5 call behind one global lock, so
  more threads add contention, not throughput. A priority queue orders the work: visible
  cells, then prefetch, then metadata. Each request carries its view's generation token; when
  the view scrolls on or closes, the token advances and stale requests are dropped before they
  run. Work units (one block, one page of children, one object's metadata) are sized to about
  30 ms, so an urgent request never waits long.
- **A worker process for long scans:** histograms, pyramids, statistics, whole-file search and
  export. It is started with `spawn` and opens its own read-only handle, so it never holds the
  h5py lock against interactive reads. It streams progress and partial results over a pipe,
  checks a cancel flag between blocks (cancel within 200 ms), and runs its own budget sized to
  the worker share. A worker crash becomes an error in the panel that started it.

## 3. Memory accounting

`MemoryBudget` is the single ledger. The default total is RAM / 4 clamped to [256 MB, 2 GB];
the user can change it, and the status-bar gauge updates from listener callbacks.

| Account | Share | Holds |
|---|---|---|
| `block_cache` | 40 % | Decoded blocks kept for redisplay. |
| `hdf5_caches` | 15 % | Per-dataset chunk caches, plus a 32 MB metadata cache per open file. |
| `read_scratch` | 15 % | The output array and one block in flight. |
| `plot_buffers` | 10 % | Decimated series, pyramid levels, histogram bins. |
| `decoded_strings` | 5 % | Strings decoded from vlen data and attributes. |
| `worker` | 15 % | The worker process's own budget. |

Holders reserve before allocating and release through a lease. A reservation is atomic against
both its account and the total. When the total changes, shares are recomputed and holders trim
themselves: the cache evicts, and the dataset pool reopens datasets with smaller caches.

**Cost estimator.** Before every read the Slicer computes two numbers.

- `peak` = output + one decompressed chunk (or contiguous slab) + its copy + vlen estimate +
  the dataset's chunk cache + HDF5's 1 MB conversion buffer. It must fit in `read_scratch`.
- `total_work` = output + the decompressed size of every chunk touched + the chunk cache.
  Services use it to send heavy work to the worker or to downsample.

When `peak` fits, the read runs block by block, so the peak, not the sum, is reserved. When a
single chunk cannot fit, the read is refused with `Chunk too large for memory budget (2.0 GB
chunk, 512 MB budget)` and an offer to raise the budget temporarily. Variable-length blocks are
capped by bytes learned from a small probe, never by row count.

## 4. Life of a read request

1. The grid scrolls. The windowed model maps the 64-bit scrollbar position to a row window,
   adds a prefetch margin in the scroll direction, and paints placeholders for cells without
   data, so the layout never jumps.
2. The model advances its generation token and posts one coalesced request: dataset,
   selection and visible fields. Fast scrolling replaces pending requests, so only the final
   position is read.
3. The I/O thread pops the highest-priority request, drops it if its token is stale, and calls
   `Slicer.read`.
4. The Slicer checks that the file still exists, rejects unavailable filters before touching
   data, plans blocks on the chunk grid (1–4 MB slabs for contiguous data), estimates the cost
   and reserves `peak`.
5. For each block, a `BlockCache` hit returns the array, and a never-written chunk yields fill
   values without reading data. Otherwise h5py reads the block through the pooled handle, and
   HDF5 converts byte order and selects compound fields inside one `H5Dread`. The block is
   cached and its requested part is copied into the output.
6. The result crosses to the UI thread as a queued signal. The model stores it and emits
   `dataChanged`, and the delegate paints formatted values over the placeholders. A failure
   travels the same path as a typed `TinyH5Error` and is shown inline with Details and Copy.
