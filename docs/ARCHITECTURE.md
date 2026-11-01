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
low-level `DatasetID` reads elsewhere (in `core`, any `.read` that is not on an attribute id, an
open file or the Slicer), and runtime wrappers around h5py's Python-level read methods, `astype`
and iteration included, require `slicer.py` on the call stack.

Every h5py call in `core` runs inside a guard that turns h5py exceptions into typed errors such
as `NotHDF5Error`, `FileGoneError`, `CorruptFileError` and `FilterUnavailableError`, so a broken
file becomes an inline message in one panel. External links are never followed while listing,
and a deleted or changed file is detected before each read and between blocks
(`FileChangedError`: Refresh; SWMR files excepted).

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
| `hdf5_caches` | 15 % | Chunk caches of pooled datasets (HDF5 bookkeeping included) and each open file's metadata cache at its measured size (at most 32 MB), shared by every open file; the least recently used chunk cache in any file is closed first when a reservation does not fit. |
| `read_scratch` | 15 % | The output array and one block in flight. |
| `plot_buffers` | 10 % | Decimated series, pyramid levels, histogram bins. |
| `decoded_strings` | 5 % | Strings decoded from vlen data and attributes; the Slicer's NodeInfo snapshots (identical type descriptions kept once) and its lists of written chunks. |
| `worker` | 15 % | The worker process's own budget. |

Holders reserve before allocating and release through a lease. A reservation is checked
atomically against its account and the total, with two exceptions. Reads and decoded attribute
strings borrow: only the total is checked, so they may use memory other accounts leave free.
HDF5's metadata caches are reserved by force, because a file cannot be opened without one;
chunk caches are reserved only when they fit (else a smaller one, down to none). Both count in
`hdf5_caches` and the total. When the total changes,
shares are recomputed and holders trim themselves: the cache evicts, and the dataset pool
reopens datasets with smaller caches.

**Cost estimator.** Before every read the Slicer computes two numbers.

- `peak` = output + one block buffer (each with its vlen estimate) + decode memory (chunked
  data: one chunk if it is filtered or larger than the chunk cache, two if both; virtual data:
  one block plus the largest source chunk the read touches, decoded whole because the sources
  inherit the virtual dataset's 0-byte chunk cache, twice that when it is filtered) + HDF5's
  1 MB conversion buffer when types are converted + 640 KiB per source file a virtual dataset
  holds open. The chunk cache is not in it: `hdf5_caches` already holds it. `peak` must fit in
  the free part of the total budget, plus any temporary raise the user approved.
- `total_work` = output + the decompressed size of every chunk decoded (a filtered chunk
  larger than the chunk cache once per block that reads part of it) + the chunk cache.
  Services use it to send heavy work to the worker or to downsample.

When `peak` fits, the read runs block by block, so the peak, not the sum, is reserved. When
decoding a single chunk (twice its size when it is filtered and bypasses the cache) cannot fit
in the whole budget, the read is refused with `Chunk too large for memory budget (2.0 GB
chunk, 512 MB budget)`. Every refusal for memory carries `required_raise`, the temporary raise
with which the read fits, so the UI can offer one that works. Variable-length blocks are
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
4. The Slicer checks that the file still exists and that no other program changed it since it
   was opened, rejects unavailable filters (those of a virtual dataset's sources included)
   before touching data, plans blocks on the chunk grid (whole chunks when a filtered chunk
   does not fit its chunk cache and the peak allows it; 1–4 MB slabs for contiguous data;
   virtual datasets use slabs cut to the selected rows, read in groups of at most 32 source
   files, with the virtual dataset closed in between), estimates the cost and reserves `peak`.
5. For each block, a `BlockCache` hit returns the array, and a never-written chunk yields fill
   values without reading data (the chunks that hold data are listed once per file
   generation, up to 65,536). Otherwise h5py reads the block through the pooled handle (a
   virtual dataset through the Slicer's own open of it), and
   HDF5 converts byte order and selects compound fields inside one `H5Dread`. The block is
   cached and its requested part is copied into the output.
6. The result crosses to the UI thread as a queued signal. The model stores it and emits
   `dataChanged`, and the delegate paints formatted values over the placeholders. A failure
   travels the same path as a typed `TinyH5Error` and is shown inline with Details and Copy.
