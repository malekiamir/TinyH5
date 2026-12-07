# TinyH5 Architecture

TinyH5 is a cross-platform, read-only HDF5 viewer. Any file, from 1 KB to 500 GB, must browse,
inspect and plot on a 4 GB laptop without freezing, exhausting memory or crashing. Six rules
shape the design: every read is a bounded hyperslab whose cost is estimated first; one global
memory budget covers every byte TinyH5 holds; the UI thread never touches HDF5; files open
read-only; features are identical on Windows, macOS and Linux; and no file, however broken,
takes the app down. Milestones 1 (core), 2 (browse), 3 (data grid) and 4 (plots) are built;
so are Milestone 5's image view, column statistics and data export (section 6) and its whole-file
search, command palette, Settings dialog and adapters (section 7); the frozen app is section 8.

## 1. Module map

Dependencies point one way, `ui → services → core`; `tinyh5/app.py` is the composition root.
`tests/architecture.py` enforces it: `core` imports neither layer above it, h5py only in `core`,
no Qt in `core` or the Qt-free services modules (marked QF), no `processEvents`, `repaint` or
`Signal(int)`, no argument-less `QSettings()`, `ui` imports no file handle, slicer, HDF5 call
or reference resolver from `core`, nothing under `tinyh5/` calls `H5Iget_name`/`H5Rget_name`
(they hold the GIL for 12-160 ms), and the grid uses no `QStaticText` or `QStyledItemDelegate`.
A read-path guard fails any test that reads dataset values outside `core/slicer.py`.

**core** (no Qt, `mypy --strict`). `errors` (typed `TinyH5Error`s with message, detail and hint);
`budget`, `sysmem`; `sniff` (signature detection, friendly HDF4 / MAT v5 / NetCDF-3 messages);
`filehandle` (`LocalH5File`: lock retry with `locking=False`, SWMR refresh, change and deletion
detection, dataset pool, a metadata-cache cap that can be raised per file); `dtypes`, `filters`;
`nodeinfo` (lazy metadata, `child_entries` pages that read each child's kind inside the
iteration, `locate_child`, bounded attributes, storage size skipped above 25,000 chunks,
dimension-scale paths by a bounded link lookup); `selection`, `cost`, `slicer` (**the only code
that reads dataset values**; unallocated contiguous data served as fill, 2-D slabs capped at
an 8 MiB file span, one NodeInfo per dataset shared with the Inspector), `blockcache`;
`scrollmap` (exact 64-bit scroll arithmetic in Python ints: thumb, wheel, keys); `refs`
(`RefCell` records of object and region references, and one `H5Lvisit` walk that finds paths).
Plots add `decimate` (M4 on int64 bucket edges that follow the device pixels; a 64× pyramid of
first, last, extremes with their rows, non-finite counts), `stats` (streaming moments, exact
re-binning histograms, 2-D grids, sortedness), `pyramidfile` (the cache file, positioned I/O,
never mmap) and `Slicer.fill_runs` (rows that unwritten storage fills: counted, never read).

**services** (QF modules may run in the worker). `io_service`: the I/O thread and its queue.
`io_context` (QF): the I/O thread's open files and every I/O job. `browse`: `BrowseService`, the
UI's single facade; it allocates file ids, routes every request to the I/O thread or the worker,
drops results for files no longer open, names same-named files by folder and polls liveness.
`page_cost` (QF): I/O thread or worker, by link offset. `worker_main` / `worker_protocol` (QF)
and `worker_client`: the worker process. `badges` (QF): per-row badges, shared by both.
`types`, `requests`, `errorinfo`, `ports` (QF): the plain records and protocols that cross
threads. Also `statprobe`, `budget_bridge`, `tasks`, `settings` (one INI file), `recent`, `cli`,
`paths`, `sample`, `codegen` (copy as code, also of a grid selection), `describe` (display
rows), `navigation` (history), `latency`, `runtime` (the allocator policy). The data grid adds
the QF modules `gridgeom` (column layout, 64-bit selection, slice spec, tile keys and tile
geometry), `goto` (Go to Row's grammar), `timefmt`, `colspec` and `cells` (one column spec per
leaf field and every value renderer), `grid_types` (the payloads) and `grid_jobs` (the I/O
thread's grid jobs), and `grid_service` (`GridService`, the grid's facade: I/O thread or
worker, generations, copy tasks, the address → path cache). Plots add the QF modules
`plot_types` (payloads), `plot_axes` (axis kinds, overflow-safe time coordinates, readouts in
the grid's texts), `plot_scan` (the step-wise column scanner of the I/O thread and the worker),
`plot_jobs` (the I/O thread's plot jobs), `plot_cache` (content-addressed pyramid files under
the cache folder, 1 GiB cap, LRU) and `plot_service` (`PlotService`, the plots' facade).

**ui**. `tree/` (flat tree model, view, delegate, filter, panel), `inspector/`, `center/`
(welcome, object summary, empty selection), `breadcrumb`, `statusbar` (memory gauge, tasks),
`navigation`, `open_flows`, `actions` (every menu entry is a registry action with explicit
per-platform shortcuts), `main_window`, `crash`, `watchdog`, `debug_overlay`, `theme/` (Fusion
+ `TinyStyle` + a token palette), `widgets/` (empty, loading, partial and error states, the value
popup). `grid/` is the data grid: `view` (`DataGrid`, a painted composite: header strip, pinned
index, row labels, cells, two 64-bit `LogicalScrollBar`s; the cells part is a `QTableView`
shell that only gives focus and a screen-reader table of the visible window), `painter`,
`controller` (one dataset view's state and requests), `tilestore`, `textcache`, `a11y`,
`slicebar`, `gobar`, `valuecard` and `panel` (`GridPanel`: banners, states, position line).
`plot/` is the Plot tab: `runtime` imports pyqtgraph on a helper thread after the first paint;
only `view` (`PlotView`), `axes`, `items`, `viewbox` and `export` touch pyqtgraph (rule R13);
`controller` holds one plot's levels, previews, views, leases and its single-flight throttle;
`state`, `picker` (the series panel) and `panel` (`PlotPanel`: states, banners, the grid below
the plot). `center/tabs` shows Data | Plot | Summary for datasets. The UI calls
`BrowseService`, `GridService` and `PlotService` and receives their signals; it never sees an
h5py object, a file handle or a core exception.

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
  The grid adds three jobs: `LOCATE_ADDRS` (the paths of reference targets, one link walk at
  1.2-1.4 µs per link), `CONVENTIONS` (variable-length convention attributes such as CF `units`)
  and `READ_CELL` (the full text of a cell value above 64 KiB). Milestone 3 adds no thread: a
  third GIL-active thread tripled the UI's stalls.
- **Plots (M4)** add no long-lived thread. The worker runs `SCAN` and `M4_RANGE` as step
  jobs: one read window (8 MiB, or one larger chunk) per step, the cancel slot checked before
  each read, a `WProgress` partial every 100 ms, re-queued with a fresh sequence so jobs of one
  priority alternate; files no queued job uses are closed before a scan plans. Short helper
  threads `tinyh5-pgimport` (the pyqtgraph import) and `tinyh5-export` (a PNG encode or file
  write) create no QObject; no plot code touches HDF5 or a cache file on the UI thread.
- **Allocator policy.** On macOS every gzip chunk decode otherwise leaves its decoded size in
  the process footprint for good (libmalloc's large cache), so the app re-executes itself once
  at start with `MallocLargeCache=0`, and the worker and every test process get it too; on Linux
  the app sets glibc's mmap and trim thresholds with `mallopt` instead.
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
`worker` account mirrors the child's own budget use. The grid's holders: each stored tile keeps
the `read_scratch` lease of its read, resized to the tile's measured bytes (at most 64 tiles
and 16 MiB beyond the tiles under the viewport); formatted cell texts are one
`decoded_strings` lease of at most 4 MiB, evicted least recently used, which chunks under the
viewport may force up to 1.5 MiB; the open dataset's column specs, the address → path cache
(10,000 per file) and the per-dataset view states (32) are charged there too, and a copy's TSV
borrows while it is built. A temporary raise approved for a chunk larger than `hdf5_caches`
holds a one-chunk cache, forced into that account, until Stop Raise or another selection.
Plots reserve in `plot_buffers` without borrowing (levels kept per column, at most 8 MiB each;
previews, views, the scatter image, histogram and density grids); a refusal draws a coarser
level, stops the preview or halves the grid. Worker scans reserve in the worker's own share.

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

**Grid (M3).** No Qt item view holds the 10^10 rows (a `QHeaderView` overflows at 89,478,486
rows of 24 px): rows, columns, pixel offsets and selections are Python ints in
`core.scrollmap.Axis`, `ColumnLayout` (runs of widths, 10^6 columns and more) and
`Selection64`, and no Qt int range, row count or `Signal(int)` ever carries one.

1. *Viewport change.* A wheel step, key or small drag moves the axis by exact rows or pixels
   and blits the painted parts with `QWidget.scroll`, painting only the exposed strip; a jump
   (thumb, Go to Row, End) repaints everything. The controller then computes the visible rows
   and columns and, in one call proportional to the tiles returned, the **tiles** they need.
2. *Tiles and keys.* A tile is the request and display unit: 4,096 rows of a 1-D dataset,
   1,024 rows of a record (all fields up to 1 KiB per row, aligned groups of 64 fields above),
   256 rows × 64 columns of a matrix, each halved until it holds at most 2 MiB and spans at most
   256 chunks; powers of two, so tiles stay aligned to the chunk grid and to each other. A
   `TileKey` is (source: data or a dimension scale, the row and column dimensions, the slice
   index, tile row, tile column); keys stay valid for the life of the view.
3. *Requests.* Missing = needed − stored − in flight − failed. When that is not empty the
   controller submits **one** visible job for all missing tiles, nearest the centre first,
   under the coalescing key `("grid-vis", view)`: a newer one stops the older one at its next
   tile, and tiles it already delivered are kept. Datasets whose filtered chunks are larger than
   32 MiB and than their chunk cache wait until the viewport has been still for 40 ms, unless
   the read boxes were delivered before. After a scroll the next tile row (or column) in the
   scroll direction is prefetched at prefetch priority (key `("grid-pre", view)`); jumps
   prefetch nothing.
4. *Generations.* `GridService.bump` changes the view's generation only when what the cells
   mean changes: another dataset, a slice or dimension change, a refresh, close or change on
   disk, an approved raise. **Never on scroll**: scrolling relies on keys and coalescing, and
   bumping per scroll would drop the prefetches. Popover reads and copies have views of their
   own, so a slice change cancels a popover explicitly and lets a copy finish.
5. *I/O thread.* `job_grid_tiles` reads each tile through the Slicer (chunk-aligned blocks,
   the BlockCache, fill values; heavy datasets read a read box of up to 16 MiB once and cut its
   tiles as copies), clips strings at 4 KiB and sequences at 256 elements, turns references
   into `RefCell`s, transposes when the row dimension follows the column dimension, resizes the
   tile's lease to its bytes and returns a continuation after 20 ms.
6. *UI thread.* Results of an older generation or a closed file are released and dropped. Each
   tile is stored under the dataset's epoch (file, refresh count, path), and only the
   rectangles of arriving tiles that intersect the viewport are updated. A paint reads the
   tile store and formats at most one 128-row chunk per visible column into the text cache
   (`drawText` of right-aligned text in a monospaced font); `data()`, paint and tooltips never
   start I/O. 100 ms after scrolling stops the accessible table is synced to the window.

Slider steps go through a single-flight throttle (the newest index is read once the shown one
is done); reference targets are located by the worker and cached per file; Copy builds its TSV
on the I/O thread in 20 ms slices; failures of tiles appear in their cells and in a banner below
the grid, and a whole-dataset failure as the Data tab's error state with Details and Copy.

## 5. Life of a plot request

1. *Open.* `PlotService.open` bumps the generation; `job_plot_open` (I/O thread) reads specs,
   `fill_runs`, a decode estimate and the cache, and picks a flow: **cached** (levels from the
   file), **constant** (arithmetic), **I/O scan** (≤ 48 MiB decoded), **worker scan**, or
   **coarse only** (no worker).
2. *Coarse preview:* the I/O thread reads whole chunks (1 MiB windows of contiguous data) in a
   bit-reversed spread, one per continuation, for 400 ms; dotted joins, an "Approximate" chip.
3. *Scan:* one pass per dataset builds pyramid, statistics and sortedness; deltas every 100 ms;
   a scan of ≥ 1 s commits its levels to a cache file with `os.replace`.
4. *Zoom and pan:* each event redraws from the levels in memory; then one `ViewRequest` in
   flight (latest wins, no bump) gets raw M4 on the pixel grid up to 24 MiB decoded, else the
   file's finer levels, and once settled the worker's exact M4 up to 256 MiB; a result is
   applied only to the range and pixel grid it was made for. Histograms and densities are
   worker scans; leaving a dataset cancels its scans.

## 6. Images, statistics and export (Milestone 5a)

They add no thread. New: pure `core.imaging` (block means as float32 differences from an offset,
the uint8 mapping) and `Slicer.plane_tiles` (a plane's written chunks, no value read); QF
`image_types`, `image_scan`, `image_jobs`, `stats_types`, `export_types` and `export_jobs` (the
one user of `numpy.lib.format`); `ImageService`, `StatsService`, `ExportService`; `ui/image/`
(only `canvas` touches pyqtgraph), `ui/stats/`, `ui/export/`. *Image:* `job_image_open` (I/O)
lists the written tiles and picks a constant overview, an I/O build (≤ 48 MiB decoded) or the
worker step job `IMAGE_OVERVIEW`: bands of whole chunk rows in spread order, one read (≤ 8 MiB or
a chunk) per step, ≤ 2^21 block means, unwritten tiles by arithmetic. Each view asks (single
flight) for detail at device resolution: I/O ≤ 24 MiB, else `IMAGE_REGION` ≤ 256 MiB streamed per
band, else the overview. The UI maps values to uint8 in 2^20-pixel slices (a 256-colour table)
and reserves both layers in `plot_buffers` through a swap. *Statistics* are M4's open, I/O scan
and worker `SCAN` (writing the plot cache). *Export* is the worker step job `EXPORT` on the chunk
grid: bands of chunk rows (≤ max(8 MiB, one chunk) of values), groups of whole chunk columns
(unwritten: fill, no read); a read step decodes one group, format steps emit ≤ 2^16 cells, then
an `fsync` step and `os.replace` of the part file (the I/O thread deletes it if the worker dies).
Free disk is checked first and every 256 MiB; decoding over 16× the values and 1 GiB is refused.

## 7. Search, palette, settings and adapters (Milestone 5b)

No new thread. **Search** is the worker step job `SEARCH` (`search_scan` on `core.linkwalk`, no
value read): a depth-first walk of hard links holding link names only (≤ 4,096 levels, 16 MiB of
stack, 100,000 multiply-linked addresses, so cycles are walked once), never following soft or
external links, checking cancel every 256 links or attributes and resuming a big group at its link
index. A step yields to a better job after min(skip, 50 ms) of walking, to an equal job or for
progress after max(50 or 100 ms, 2 × skip), so restarts stay a third of the walk; hits (≤ 10,000,
8 MiB) stream as `SearchPart`s. **Palette:** per keystroke one NumPy prefilter over a `MaskArena`
of 64-bit character masks, then scoring in 8 ms turns. **Tables:** a pandas key is the target
`"<group>\x00table"`; only `Slicer.info`/`read`/`vlen_estimate`/`fill_runs` resolve it
(`core.tables`, plans in a 64-entry LRU), plots and statistics get its source datasets through
`services.tables.column_ref`, and pure `core.adapters` reads pandas' protocol-0 lists literally,
never unpickling (R17). **Settings**, validated by QF `preferences`, apply live: the caches and the
worker (`SET_BUDGET`) follow `MemoryBudget.set_total` through their existing listeners; a new cache
folder is checked on the I/O thread and the old one cleared, keeping live scans' files.

## 8. The frozen app (Milestone 6)

PyInstaller one-folder bundles (`packaging/tinyh5.spec`, rules in `scripts/ship/`) run the source
unchanged. **Entry:** `tinyh5/__main__.py` calls `freeze_support()` first, so the spawned worker and
the resource tracker, both the bundle's own executable, branch off before `app.main()`. **Runtime
hook:** `packaging/pyinstaller/rthooks.dat` replaces PyInstaller's PySide6 hook, which imported
QtCore in every process, with `tinyh5_rth_pyside6.py`, which only sets `QT_PLUGIN_PATH`; `app` drops
it once the `QApplication` has computed its library paths, and programs outside the bundle
(`ui/external.open_url`, the desktop-integration updaters) get `runtime.external_environ()`, free of
the bundle's `LD_LIBRARY_PATH`, Qt paths and `_PYI_*` names (Windows resets its DLL directory). Only
`services/runtime.py` reads `sys.frozen` or `sys._MEIPASS` (R18). **Re-exec:** a macOS terminal
start re-executes the bundle once with `MallocLargeCache=0` (marked `TINYH5_REEXECED=1`;
`PYINSTALLER_RESET_ENVIRONMENT=1` makes it a new top-level instance); `LSEnvironment` in
`Info.plist` sets the variable for Finder, Dock and file starts, and a LaunchServices start without
it is not re-executed (that could lose its open-file event). **Worker:** still `spawn`; frozen, the
child runs the bootloader and the Qt-free hook, then `worker_main` with `tinyh5.core` only (h5py,
hdf5plugin's twelve filters, NumPy), ready 0.41 s after the event loop (0.22 s from source). CI runs
the ten-phase `--self-test` (`tinyh5/selftest.py`, the real window) from every installer.
