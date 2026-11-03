# TinyH5 Architecture

TinyH5 is a cross-platform, read-only HDF5 viewer. Any file, from 1 KB to 500 GB, must browse,
inspect and plot on a 4 GB laptop without freezing, exhausting memory or crashing. Six rules
shape the design: every read is a bounded hyperslab whose cost is estimated first; one global
memory budget covers every byte TinyH5 holds; the UI thread never touches HDF5; files open
read-only; features are identical on Windows, macOS and Linux; and no file, however broken,
takes the app down. Milestones 1 (core) and 2 (browse) are built; the grid, plots and scans of
Milestones 3-5 are designed here, not yet code.

## 1. Module map

Dependencies point one way, `ui → services → core`; `tinyh5/app.py` is the composition root.
`tests/architecture.py` enforces it: `core` imports neither layer above it, h5py only in `core`,
no Qt in `core` or the Qt-free services modules (marked QF), no `processEvents`, `repaint` or
`Signal(int)`, no argument-less `QSettings()`, and `ui` imports no file handle, slicer or HDF5
call from `core`. A read-path guard fails any test that reads dataset values outside
`core/slicer.py`.

**core** (no Qt, `mypy --strict`). `errors` (typed `TinyH5Error`s with message, detail and hint);
`budget`, `sysmem`; `sniff` (signature detection, friendly HDF4 / MAT v5 / NetCDF-3 messages);
`filehandle` (`LocalH5File`: lock retry with `locking=False`, SWMR refresh, change and deletion
detection, dataset pool, a metadata-cache cap that can be raised per file); `dtypes`, `filters`;
`nodeinfo` (lazy metadata, `child_entries` pages that read each child's kind inside the
iteration, `locate_child`, bounded attributes, storage size skipped above 25,000 chunks);
`selection`, `cost`, `slicer` (**the only code that reads dataset values**), `blockcache`.

**services** (QF modules may run in the worker). `io_service`: the I/O thread and its queue.
`io_context` (QF): the I/O thread's open files and every I/O job. `browse`: `BrowseService`, the
UI's single facade; it allocates file ids, routes every request to the I/O thread or the worker,
drops results for files no longer open, names same-named files by folder and polls liveness.
`page_cost` (QF): I/O thread or worker, by link offset. `worker_main` / `worker_protocol` (QF)
and `worker_client`: the worker process. `badges` (QF): per-row badges, shared by both.
`types`, `requests`, `errorinfo`, `ports` (QF): the plain records and protocols that cross
threads. Also `statprobe`, `budget_bridge`, `tasks`, `settings` (one INI file), `recent`, `cli`,
`paths`, `sample`, `codegen` (copy as code), `describe` (display rows), `navigation` (history),
`latency`, `runtime`.

**ui**. `tree/` (flat tree model, view, delegate, filter, panel), `inspector/`, `center/`
(welcome, object summary, empty selection), `breadcrumb`, `statusbar` (memory gauge, tasks),
`navigation`, `open_flows`, `actions` (every menu entry is a registry action with explicit
per-platform shortcuts), `main_window`, `crash`, `watchdog`, `debug_overlay`, `theme/` (Fusion
+ `TinyStyle` + a token palette), `widgets/` (empty, loading, partial and error states). The UI
calls `BrowseService` and receives its signals; it never sees an h5py object, a file handle or
a core exception.

## 2. Thread and process model

- **UI thread.** Owns every QObject. Results arrive as plain records (strings, numbers, numpy
  arrays, frozen dataclasses) through one queued `Signal(object)`; a core exception is turned
  into a plain `ErrorInfo` on the thread that caught it, because dropping an object that holds
  an h5py id takes h5py's process-wide lock (78-87 ms while the I/O thread was in a read).
- **One I/O thread** (`tinyh5-io`, a plain `threading.Thread` and a heap under a condition).
  Priorities: visible, then prefetch, then metadata; FIFO within one. Each request carries its
  view's generation and an optional coalescing key; stale or superseded work is dropped when
  popped, at `token.check()` and on delivery. **GIL rule:** h5py holds the GIL for the whole of
  almost every HDF5 call (18 of 395 wrapped functions release it), so a job costs the UI its
  longest single call, not its total. A call may run on this thread only if it is estimated to
  hold the GIL at most 15 ms; jobs of many calls stop after 20 ms and return a continuation, and
  the switch interval is 1 ms so Python work between calls yields.
- **One worker process** (`tinyh5-worker`, `spawn`, its own budget share, 4 MiB metadata caps).
  M2 sends it the calls that break the rule: counting a large group, pages beyond link 78,947
  (name order) or 300,000 (creation order), locating a name, badges of files whose local heap
  cannot be cached, storage sizes of datasets with more than 25,000 chunks, and variable-length
  or larger than 16 MiB attribute values, and the previews of variable-length attribute values
  (`ATTR_PREVIEWS`: the I/O thread's attribute listing reads none, because `H5Aread` of
  variable-length data holds the GIL for the whole read and cannot be sized first; a 60 MiB
  string cost 44-88 ms in the UI process). It runs the lowest (priority, request id) first,
  checks a cancel flag every 10,000 links and is killed only when the job it runs (it
  publishes the request id in a shared slot) is a cancelled one still running 3 s after its
  cancel; a cancelled request that waits behind another job is answered when that job ends
  (the UI drops the callback at once). A reply that arrived before the client ended the
  process is still delivered, and the worker's log records are forwarded over the pipe and
  logged under `tinyh5.worker`. A crash fails the outstanding requests and respawns it;
  a fourth crash in 60 s leaves it unavailable, with degraded texts and a Restart action.
  Milestones 4-5 add the long scans.
- **Helper threads** (`tinyh5-worker-writer`, `-reader`, `tinyh5-statprobe`,
  `tinyh5-statprobe-stat`) only block in GIL-releasing waits (pipe, queue, `os.stat` with a
  timeout), so the UI process has two GIL-active threads. The stat probe answers liveness
  (every 5 s), recent-file and external-link-folder checks; a hung mount times out there.
- **QObject lifetimes.** Thread targets are module-level functions holding a weak reference to
  their bridge; no QObject is freed on a foreign thread, and a bridge whose thread outlives
  `close()` is parked for good (a late emit followed by a foreign-thread free crashed 9 of 20
  runs). A QObject's last reference must never drop inside a slot of its own child timer.
- **Wiring and shutdown.** `build_services` builds stat probe, I/O service, worker client,
  task registry, `BrowseService` and budget bridge; `MainWindow` connects the model first
  (`connect_browse`: Qt calls slots in connection order), then the panels, which connect
  themselves, then the navigation and open controllers, which wait on the model's `fileReady`
  and `pageApplied`. On quit the window saves its layout and releases its reservations, then
  the browse service closes the I/O thread (which closes every handle), the worker, the stat
  probe and the bridge. If the I/O thread does not join within 1 s, settings are written and
  the process ends with `os._exit(0)`: finalising while it holds h5py's lock hangs.

## 3. Memory accounting

`MemoryBudget` is the single ledger: RAM / 4 clamped to [256 MB, 2 GB], shown live in the status
bar. Accounts: `block_cache` 40 %, `hdf5_caches` 15 %, `read_scratch` 15 %, `plot_buffers` 10 %,
`decoded_strings` 5 %, `worker` 15 %. Holders reserve before allocating and release through a
lease; leases grow and shrink atomically. Reads may borrow free budget from other accounts;
what the UI keeps never borrows: tree rows (each page's measured bytes plus 16 B per row),
badges (20,000-entry LRU, each entry charged `getsizeof(badge)` + 216 B plus its badge error,
if any), the inspector's NodeInfo cache, the summary's NodeInfo, the shown attribute list and
"Show more" text (`io_context.attr_text_nbytes`: the string, the editor's UTF-16 copy and about
600 B per display line, measured, for at most the 10,000 lines the popup shows; not
4 × len + 64) are charged to `decoded_strings` within its limit, and a refusal is a designed
partial state ("Memory budget reached" row, eviction, or an offer to read with a temporary
raise). HDF5 metadata caches are reserved by force in `hdf5_caches` at
`max(max_size, cur_size) + max(0, cur_size − 2 MiB)` plus overhead, which follows RSS for
oversize local heaps. When a group's local heap does not fit the 32 MiB cap, the file's cap is
raised to the heap plus 4 MiB, in 4 MiB steps, at most 128 MiB (52 MiB for the 2,000,004-link
group); a heap that cannot fit marks the file `huge_heap` and its badges go to the worker. The
`worker` account mirrors the child's own budget use.

**Cost estimator** (core, before every read). `peak` = output + one block (vlen estimates
included) + decode memory (one or two chunks, or a virtual dataset's largest source chunk) +
HDF5's conversion buffer; it must fit in the free budget plus any temporary raise the user
approved. `total_work` adds every chunk decoded, so services can send heavy reads to the worker
or downsample. A chunk whose decoding cannot fit the whole budget is refused with "Chunk too
large for memory budget (2.0 GB chunk, 512 MB budget)", and every memory refusal carries the
raise that would make it fit. Variable-length blocks are capped by bytes, never rows.

## 4. Life of a request, from scroll event to painted cell

**Tree (M2).** The tree is a flattened `QTableView` over a columnar store (a `QTreeView` over a
Python model relayouts every row per insert: 2.7 s at 1M rows). (1) The view scrolls and paints
from the store; `data()` is O(1) and never starts I/O, and rows without a badge or size show
fixed-size skeletons. (2) After its base paint the view reports the painted range; a 0 ms timer
asks for the next page when a group's last loaded row was painted (one page in flight per
group) and for the badges of painted rows (80 ms debounce while scrolling, 300 ms for huge-heap
files). (3) `BrowseService` routes by offset and file: I/O thread or worker. (4) The I/O thread
pops the most urgent request, skips it if stale, runs `child_entries` or the sliced badge job
and emits its result. (5) On the UI thread a result for a closed file or an old generation is
dropped; a page becomes one row insert and a lease growth, badges an LRU entry and one
`dataChanged` per contiguous run, then a repaint. A group shows at most 100,000 links at once;
"Show links N–M" rows move the window, and Go to Path to a deep child asks the worker for its
position and moves the window around it.

**Grid (M3, designed).** The windowed model maps a 64-bit scrollbar position to a row window
plus a prefetch margin and paints placeholders; it advances its generation and posts one
coalesced request. The I/O thread drops it if stale, and the Slicer checks the file, rejects
unavailable filters, plans chunk-aligned blocks (1-4 MB slabs for contiguous data), reserves
`peak`, serves blocks from the `BlockCache` or the fill value of unwritten chunks, and reads the
rest in one `H5Dread` per block (which releases the GIL). The result crosses as a queued signal;
the model stores it and the delegate paints values over the placeholders. Failures travel the
same way and appear inline with Details and Copy.
