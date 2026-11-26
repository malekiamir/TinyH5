# TinyH5

A cross-platform, **read-only** HDF5 viewer. Open any HDF5 file, from 1 KB to hundreds of
gigabytes, on a laptop with 4 GB of RAM; browse it, inspect it, plot its columns, view its images
and export its data, and the application never freezes, never runs out of memory and never
crashes.

**Status: pre-alpha.** Milestone 5 (5a: image view, column statistics, data export; 5b: whole-file
search, the command palette, the Settings dialog and the pandas, PyTables and NetCDF adapters) is
done: the window opens files, browses them in a lazy tree, searches a whole file in the
background, shows each object's metadata, attributes and an h5py snippet, shows any dataset's
values in a grid that scrolls through 10^10 rows and 10^6 columns, shows pandas frames as tables,
plots columns of 10^9 points and more (a preview in well under a second, refined in the
background), shows images of any size, computes column statistics and exports selections, row
ranges or whole datasets to CSV or NPY. Installers come in Milestone 6. The design is in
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

What it shows:

- **Tree** (left): every group, dataset, named datatype and link, with a type badge
  (`float32 · 4096×4096×300`) and the size on disk. Groups list their links in pages of 1,000
  as you scroll (10,000 per page, from the background worker, deep in a large group), at most
  100,000 at a time ("Show links N–M" rows move the window), so a group with millions of links
  opens at once. Type to jump to a sibling; the filter field (⌘F / Ctrl+F) searches the names
  already loaded, and its "Search whole file for “…”" row searches everywhere.
- **Search Results** (left, under the tree; Edit > Search Whole File… ⇧⌘F / Ctrl+Shift+F, View >
  Show Search Results ⌥⌘4 / Alt+4): a search of the whole file in the background worker, groups
  the tree has not loaded included, with results listed as they are found. It matches link names
  as substrings (case-insensitive), as globs (`*`, `?`, `[`) or, when the query holds `/`, whole
  paths; its Options also match attribute names and short text attribute values. Every hard link
  is a result; soft and external links are found by name and never followed, and hard-link cycles
  are walked once. Stop or Escape ends it at once; at most 10,000 results are kept. Return or a
  click selects a result in the tree, however deep in a large group it is.
- **Command palette** (⌘K / Ctrl+K, or "Search commands and objects" at the right of the
  toolbar): type to find any enabled command or any object name the tree has loaded, ranked by a
  fuzzy match; `>` lists commands only and a leading `/` matches object paths. Return runs the
  command or selects the object, Escape closes it.
- **Data** (center, for datasets; ⌥⌘1 / Alt+1, and Summary ⌥⌘0 / Alt+0): the values in a grid
  that reads only what is on screen, so a 10^10 × 10^6 dataset scrolls like a small one. The
  index column shows 0-based row numbers; headers show each column's name and type, and the
  values of a dimension scale label rows, columns and sliders. Compound datasets get one column
  per field; N-D datasets get Rows / Columns pickers and a slider per other dimension (Previous,
  Next, a value field, Play); scalars a value card. Floats, integers (plain, grouped, hex),
  enums by label, bitfields, complex numbers, strings, opaque bytes, arrays, timestamps (NumPy,
  pandas, CF `units`, PyTables) and object or region references (Return or a click follows
  them) each have their renderer; Data > Number Format sets the float mode, decimals, integer
  format and thousands separator (remembered). Go to Row (⌘G / Ctrl+G) accepts `1e9`, `50%`,
  `-1`, `end-5` and an optional column; Home/End (or ⌘↑/⌘↓, Ctrl+Up/Down) go to the first or
  last row; arrows, Page keys and Shift extend the selection; columns can be moved, resized,
  hidden and fitted by mouse or keyboard (Data menu). Copy (⌘C / Ctrl+C) puts the selection on
  the clipboard as tab-separated text with full precision (up to 100,000 cells, beyond which the
  banner offers Export Selection…; Copy with Headers adds names and row numbers), and Copy as
  Code (⇧⌘P / Ctrl+Shift+P) gives the h5py lines that read exactly that selection. Space, Return
  or a double-click shows a cell's full value.
- **Plot** (center, ⌥⌘2 / Alt+2): line, scatter, density and histogram charts of a dataset's
  columns, fields, rows or N-D series, up to 8 series, against the row index, a dimension
  scale or another column (Plot ⌥⌘L / Alt+Shift+L from the grid; Plot Selected; Plot Row; Use
  Column as X Axis; Add Dataset… for an equal-length dataset). Any size plots at once: a coarse
  preview of a 10^9-point column appears in well under a second and is refined from a
  background scan, whose overview is cached on disk (Plot > Clear Plot Cache… empties it), so
  zooming a reopened plot is redrawn at screen resolution within milliseconds. Wheel zooms,
  drag pans, Shift+drag zooms to a box, double-click or R resets; the crosshair reads out row,
  x and y, and clicking a point selects its row in the data grid (View > Show Data Below Plot
  keeps the grid under the plot). Log axes, grid lines, legend, a right axis, complex parts,
  histogram bins (exact re-binning) and export as PNG (2×), SVG or CSV of the plotted points
  are in the Plot menu, each with a shortcut.
- **Image** (center, ⌥⌘3 / Alt+3): for datasets marked `CLASS=IMAGE`, 2-D numbers of at least
  64 × 64, RGB or RGBA uint8 images and stacks whose last two dimensions are at least 64 (a
  slider per other dimension, with Play). Wheel zooms about the pointer, drag pans, Shift+drag
  zooms to a box, double-click or R fits, 1 shows actual pixels; the readout names the pixel
  under the pointer, and a click selects a pixel and reads its stored value (Show Pixel in Data
  finds it in the grid). Viridis, Magma, Gray and Blue–White–Red with a colour bar; Auto
  (1-99 %), Min to Max, Visible Area or Custom contrast; Export Image as PNG… (all in the Image
  menu). A large image shows at once from an overview built in the background with progress
  (unwritten chunks are never read: a 10^10 × 10^6 dataset with scattered written chunks builds
  in a quarter of a second), and the visible region is read at the screen's resolution as you
  zoom. Images longer or wider than 16:1 are stretched to fit (Image > Square Pixels).
- **Column Statistics** (View > Show Column Statistics, ⌥⌘S / Ctrl+Shift+S): a pane under the
  grid with the count of finite values, NaN count, min, max, mean and std of the current column
  or of up to 8 selected ones. Large columns are scanned in the background with live "Approximate ·
  37% scanned" results, and the scan is kept in the plot cache, so a later plot or statistics of
  that column is instant.
- **Export** (Data > Export Data…, ⌘E / Ctrl+E; also the copy banner's Export Selection… and
  the grid's menus): the selection, a range of rows or the whole dataset (or slice) as CSV
  (Copy's full-precision texts, with optional row numbers and column names) or NPY (the stored
  types; compounds as structured arrays). Exports stream from the background worker chunk by
  chunk with progress and Cancel and hold bounded memory whatever their size (CSV at 30-84 MB/s
  on an M1); each writes a part file that is renamed when complete, and the free disk is checked
  first.
- **pandas, PyTables and NetCDF.** Selecting a pandas `HDFStore` key (fixed or table format)
  shows the frame as one table in Data, Plot and Summary: its column names, its index as row
  labels (timestamps in their time zone), times, durations and categorical labels; columns that
  pandas stored as Python pickles are shown as not loaded and are never unpickled. Copy, Copy as
  Code (a `pd.read_hdf` snippet), Export, statistics and plots (against the index) work on it, and
  the raw datasets stay in the tree. PyTables tables gain their column names, defaults and index
  notes in the header tooltips and the Inspector; a NetCDF variable without a coordinate variable
  gets its rows labelled by a CF auxiliary coordinate (`coordinates`), a time-like one first.
- **Summary** (center) and **Inspector** (right): shape, type with compound fields expanded,
  logical and stored size, layout, chunks, filters (with an install hint when one is missing),
  fill value, dimension scales, virtual sources, attributes with "Show more" (previews of
  variable-length values, such as strings, follow from the background worker), and Copy as
  Code (on the Data tab, the grid selection's code).
- **Navigation**: the breadcrumb, Go to Path (⌘L / Ctrl+L), Back and Forward (⌘[ ⌘] on macOS,
  Alt+← Alt+→ elsewhere). Menu entries show their shortcuts; About, the three Theme choices,
  the radio choices of the Data, Plot and Image menus, Square Pixels, Clear Plot Cache…, Restart
  Background Worker and the recent files have none.
- **Status bar**: background tasks (click to cancel) and the memory gauge (used vs budget).
- Light and dark themes follow the OS (View > Theme overrides it). ⌘⇧D / Ctrl+Shift+D shows the
  responsiveness overlay.

**Settings** (⌘, in the application menu on macOS, Edit > Settings… / Ctrl+, elsewhere) change
the theme, the memory budget, the plot cache's folder, size limit and clearing, number formats,
prefetch, the density threshold, histogram bins and the image, export and search defaults. Each
value is checked and applies at once, without OK or Cancel; Restore Defaults resets a page.
Settings and logs live in the platform folders (`~/Library/Logs/TinyH5` on macOS,
`%LOCALAPPDATA%\TinyH5\Logs` on Windows, `~/.local/state/TinyH5/log` on Linux);
`TINYH5_APP_DIR=DIR` moves config, logs and cache under `DIR`. Help > About TinyH5 shows the
library versions, the log folder and the third-party licences.

## How it stays small and responsive

- Every read is a bounded, chunk-aligned hyperslab whose memory cost is estimated before it
  runs. Reads that would not fit are split, downsampled or refused with a clear message.
- One global memory budget (25 % of RAM by default, clamped to 256 MB-2 GB; Settings accepts
  128 MB up to the larger of 512 MB and 75 % of RAM, and a change applies at once) covers the block
  cache, HDF5 caches, the tree's names and badges, the grid's tiles and formatted cells,
  decoded strings, plot levels and image layers, and is shown live in the status bar. A chunk
  too large for the budget gets a clear message and, when this computer can hold it, an offer to
  read it with a temporary raise.
- HDF5 is touched only from one I/O thread and from a separate worker process; the UI thread
  never waits on I/O. Calls that would hold Python's GIL long (counting or listing deep into
  huge groups, very large or variable-length attribute values, including the previews of
  string attributes) run in the worker process, and so do whole-file searches, which hold only
  link names and stop at 10,000 results.

## Development

```sh
uv sync --all-groups                          # runtime, dev and fixture dependencies
uv run python scripts/make_fixtures.py --ci   # about 54 MiB of test files in ./fixtures
uv run pytest                                 # also regenerates stale ci fixtures
uv run ruff check . && uv run ruff format --check . && uv run mypy
```

The whole suite (about 12,900 tests) peaks above 1 GB in one process; CI runs it as three
processes, which is also the way to run it on a small machine:

```sh
MallocLargeCache=0 uv run pytest tests/core tests/services tests/fixturegen tests/system tests/test_*.py -m "not slow and not memory and not large_fixtures"
MallocLargeCache=0 uv run pytest tests/ui -m "not slow and not memory and not large_fixtures"
MallocLargeCache=0 uv run pytest tests -m "slow and not memory and not large_fixtures"
```

**On macOS run the tests as `MallocLargeCache=0 uv run pytest …`** (and every script that reads
data, such as `measure_m3.py`): without it, every decoded gzip chunk stays in the process's
memory footprint for good (libmalloc's large-allocation cache), and the tests that decode
128 MiB chunks grow the pytest process by gigabytes. `tests/conftest.py` stops a macOS session
without the variable with a usage error that names this command; the CI macOS jobs set it. The
app itself re-executes once at start to set it (`TINYH5_NO_REEXEC=1` turns that off).

GUI tests run offscreen (`QT_QPA_PLATFORM=offscreen`, set by `tests/conftest.py`). Timing
assertions use the relaxed CI limits unless `TINYH5_STRICT_TIMING=1` is set; scenario R7b also
multiplies them by the runner's measured CPU slowdown (`tests/timing.py`, never below 1).
On macOS, `TINYH5_NATIVE_GUI=1` also runs one launch test on the native window system (a
window appears for about 2 s); the macOS CI job sets it.

`--profile full` fixtures need about 14 GB of disk (big_table.h5 alone is about 13.3 GB).
Generate them with `uv run python scripts/make_fixtures.py --profile full` before running
`TINYH5_FIXTURE_PROFILE=full uv run pytest`: only ci fixtures are generated on demand. CI uses
`--ci`. The large-fixture scenario test reads the 2,000,000-link file from `TINYH5_WIDE_2M`.

The memory session (`pytest -m memory`) runs the window in a fresh process at a 256 MiB budget
and checks that the peak footprint of the app and its worker stays within PROMPT 7's formula;
its "export 1 GB to CSV" step writes the file into the session's work folder and deletes it at
once, and runs only when that disk has at least 3 GiB free (CI's memory jobs require it). It is
left out of the main CI matrix and has its own jobs.

Measurements: `uv run python scripts/measure_m1.py` (core),
`uv run python scripts/measure_m2.py [--wide-2m PATH] [--native]` (browsing),
`MallocLargeCache=0 uv run python scripts/measure_m3.py [--wide-2m PATH] [--native] [--cold]`
(the data grid, about 30 minutes; `--only jump,copy` runs some parts),
`MallocLargeCache=0 uv run python scripts/measure_m4.py [--native]` (plotting, about 25
minutes; it writes measurement files of up to 1.4 GB into a temporary folder one part at a time,
skips a file when the disk would keep less than 3 GiB free, and deletes them) and
`MallocLargeCache=0 uv run python scripts/measure_m5a.py` (images, statistics and export, about
3 minutes; it writes an 8192² image of about 160 MB and a 1 GB CSV only when the disk keeps at
least 3 GiB free, and deletes them; `--render-only --results DIR` rewrites its section from an
earlier run's results) and `MallocLargeCache=0 uv run python scripts/measure_m5b.py` (search,
palette, Settings and pandas tables, about 5 minutes; it writes two files of 400,000 links, about
62 MB, only with at least 2 GiB free and deletes them; `--only soak` runs the 10-minute
idle-worker soak, `--render-only --results DIR` as above) rewrite their sections of
`docs/PERFORMANCE.md`. Run them on a quiet machine: each part reports the swap and load around
it and is flagged noisy when they moved.

## License

MIT. Qt is used under the LGPLv3 through PySide6 and is shipped as replaceable shared
libraries; the About dialog lists the third-party notices, and the installers (Milestone 6)
will ship them.
