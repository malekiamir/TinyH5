# TinyH5: Build Prompt

## Role

You are a senior desktop-application engineer with deep expertise in HDF5 internals, out-of-core data processing, and high-performance UI. Build **TinyH5**, a cross-platform, **read-only** HDF5 viewer, from scratch in this empty repository.

## Goal

A user can open **any** HDF5 file, from 1 KB to 500 GB or more, on a laptop with as little as **4 GB of RAM**. They can browse it, inspect it, and plot its columns, and the app never freezes, never runs out of memory, and never crashes.

---

## 1. Hard constraints (non-negotiable)

1. **Never load a whole dataset into memory.** Every read is a bounded hyperslab. Before any read, estimate its true memory cost: output size, plus the decompressed size of every chunk it touches, plus HDF5 cache overhead. If that cost exceeds the budget, split the read, downsample it, or refuse with a clear message. Never "just try it".
2. **One global memory budget** covers everything TinyH5 holds: the block cache, HDF5 chunk caches and metadata caches, plot buffers, and decoded strings. The default is 25% of physical RAM, clamped to [256 MB, 2 GB], and the user can change it. Enforce it in code and show it live in the status bar.
3. **The UI thread never touches HDF5 and never waits on I/O.** The target is no UI stall longer than 50 ms, and this is measured, not assumed.
4. **Read-only.** Files open in mode `"r"`, and TinyH5 never modifies a user's file or writes next to it.
5. **Cross-platform with identical features:** Windows 10/11 (x64), macOS 12+ (Apple Silicon and Intel), and Linux (x86_64, glibc 2.31+).
6. **Nothing takes the app down.** Corrupt files, missing compression filters, broken links, permission errors, and files deleted while open each produce an inline error in the affected panel, and the rest of the app keeps working.

## 2. Tech stack

Use this stack. If you hit a concrete blocker, stop and explain it before switching.

- **Python 3.12+**, **h5py**, **hdf5plugin**, and **numpy**. hdf5plugin registers Blosc, Blosc2, Zstd, LZ4, Bitshuffle, BZip2, Zfp, and SZ on import.
- **PySide6 (Qt 6) Widgets** with a custom QSS theme (light and dark).
- **pyqtgraph** for plotting.
- **platformdirs** for settings and cache locations.
- Tooling: `uv`, `ruff`, `mypy` (strict on `core/`), `pytest`, and `pytest-qt`.
- Packaging: **PyInstaller in one-folder mode**, producing:
  - an Inno Setup installer for Windows
  - a `.dmg` for macOS, with separate arm64 and x86_64 builds
  - an AppImage for Linux

  A **GitHub Actions matrix** builds and tests on all three OSes. PySide6 is LGPLv3, so keep its shared libraries replaceable (one-folder mode does this) and ship the license notices.

*Why this stack:* h5py with hdf5plugin reads the widest range of real-world HDF5 files, including all common filters, VDS, external links, and SWMR. Qt provides a native-feeling, HiDPI-correct UI with virtualized views. pyqtgraph is built for interactive plotting of numeric arrays.

## 3. Architecture

Dependencies point one way only: `ui → services → core`.

### `tinyh5/core/`: pure Python with **no Qt imports**, fully unit-testable

| Component | Responsibilities |
|---|---|
| `FileHandle` | Opens files with tuned `rdcc_nbytes`/`rdcc_nslots`. h5py's default 1 MB chunk cache causes repeated decompression ("thrashing") whenever chunks are larger than 1 MB. If opening fails because of file locking, which is common on network drives, it retries with `locking=False` and shows a notice. It is an abstract interface, so a remote backend can be added later. |
| `NodeInfo` | Lazy metadata: kind, shape, dtype, layout, chunks, filters, logical vs. storage size, fill value, maxshape, and dimension scales. |
| `Slicer` | **The only code path allowed to read dataset values.** It does chunk-aligned block reads and contains the memory-cost estimator. |
| `BlockCache` | An LRU cache with byte accounting, keyed by `(file, dataset path, block coords)` and drawing from the global budget. |
| `Decimator` | M4 (min/max/first/last per pixel bucket) aggregation and a progressively built multi-resolution min/max pyramid. |
| `Stats` | Streaming min, max, mean, std, NaN count, and histogram over chunks. |
| `Adapters` | Present higher-level conventions as tables: compound datasets (fields become columns), PyTables tables, pandas HDFStore (`fixed` and `table` formats), NetCDF-4 dimension scales and coordinates, and `CLASS=IMAGE`. The raw view stays available. |

### `tinyh5/services/`: I/O scheduling

- **Interactive I/O runs on one dedicated I/O thread.** h5py serializes every HDF5 call behind a global lock, so more threads add contention, not throughput.
  - Requests go through a priority queue: visible cells, then prefetch, then metadata enumeration.
  - Each request carries a generation token, and stale requests (scrolled away, tab closed) are dropped before they run.
  - Each task stays under about 30 ms, so urgent requests never wait long behind other work.
- **Long scans run in a separate worker process** started with `spawn`. This covers histograms, pyramids, stats, whole-file search, and export. The worker opens its own read-only handle, so it never holds the h5py lock against interactive reads.
  - It streams progress and partial results back.
  - It can be cancelled within 200 ms.
  - It stays inside its own share of the memory budget.

### `tinyh5/ui/`: Qt widgets, models, and theming

The UI talks to services through signals only.

---

## 4. Features

### 4.1 Opening files

- **Ways to open:** the Open dialog, drag-and-drop, a recent-files list, the CLI (`tinyh5 data.h5 [/path/inside/file]`), and OS file associations for `.h5`, `.hdf5`, `.he5`, `.nc`, `.nc4`, and `.mat`.
- **Format detection:** detect HDF5 by its file signature, not its extension. Give HDF4, MAT v5, and NetCDF-3 files a friendly "not supported" message.
- **Multiple files** can be open at once.
- **Speed:** the root of any file is visible in **under 1 s**, because opening reads only root metadata.
- **Path and storage handling:** support Unicode and long paths on Windows and slow network storage. Files being written by an SWMR writer get a "Refresh" action.

### 4.2 Object tree (left sidebar)

- **Lazy loading:** a group's children are listed only when it is expanded, and in pages of about 1,000 (`canFetchMore`/`fetchMore`). A group with 10 million links must still expand instantly.
- **What each row shows:**
  - an icon by type: group, dataset, named datatype, soft link, external link, or broken link
  - the name
  - a compact badge such as `float32 · 4096×4096×300` or `1.2e9 rows · 7 fields`
  - the on-disk size
- **Links:** soft and external links resolve lazily. A broken link shows its target, and an external link to a missing file never blocks the tree.
- **Search:**
  - An instant filter searches nodes that are already loaded.
  - **Search whole file** runs a cancellable background walk, and results stream into a list as they are found. Track object addresses so hard-link cycles are never walked twice.
- **Navigation:**
  - a breadcrumb path bar: clicking a segment navigates there, and the path can be copied
  - back/forward history (Alt+←/→ on Windows and Linux, Cmd+[ and Cmd+] on macOS)

### 4.3 Inspector (right panel, collapsible)

- **Overview:**
  - path, kind, shape, and dtype, in human-readable form with compound fields expanded
  - logical size vs. storage size and the compression ratio
  - layout (contiguous, chunked, compact, or virtual), chunk shape, and chunk size in bytes
  - filters with their parameters, with a warning badge for any filter that is unavailable
  - fill value, maxshape, and attached dimension scales
- **Attributes:** shown with name, dtype, and value. Large attribute values follow the same bounded-read rule and get a "show more" option.
- **Copy as code:** an h5py snippet for the current selection, for example `f["/imu"].fields(["ax", "ay"])[1_000_000:1_000_100]`.

### 4.4 Data grid (main view)

- **Virtualization:** only visible cells plus a prefetch margin in the scroll direction are read. Reads align to the dataset's chunk grid on the scrolled axis, or use blocks of about 1–4 MB for contiguous data.
- **Scale target: 10¹⁰ rows and 10⁶ columns.**
  - Qt item views use 32-bit row counts and pixel offsets, and pixel offsets overflow at about 70 million rows of 30 px.
  - So implement a **windowed model plus a custom 64-bit logical scrollbar**:
    - Dragging the thumb anywhere jumps straight to that row.
    - Wheel and arrow-key scrolling stays precise to one row.
- **Loading behaviour:** cells that have not loaded yet show a subtle placeholder and fill in without the layout jumping. Fast scrolling merges requests, so only the final position is read.
- **Layout by dataset shape:**

  | Shape | Display |
  |---|---|
  | Scalar | A value card |
  | 1-D | An index column and a value column |
  | 2-D | Rows × columns |
  | N-D | The user picks the row and column dimensions; every other dimension gets an index slider with step and play controls, and slice changes are debounced |
  | Compound | One column per field; nested fields are flattened with dotted names; in very wide compound types (thousands of fields), only the visible fields are read |

- **Headers:** each column header shows the name and dtype. Use dimension scales, NetCDF coordinates, or pandas index/column labels when they exist.
- **Value rendering:**
  - **Numbers:**
    - floats can be shown as auto, fixed N decimals, or scientific
    - ints can have thousands separators or be shown in hex
    - NaN and Inf have a distinct style
  - **Other numeric types:**
    - complex values display as `a+bj`
    - float16 and big-endian types are supported
    - enums show their label, with the raw value in a tooltip
  - **Text and binary:**
    - fixed and variable-length UTF-8/ASCII strings are truncated, with a popover that shows the full value
    - bytes that fail to decode are shown escaped
    - opaque data is shown as a hex preview
  - **References and time:**
    - object and region references become clickable links to their targets
    - vlen arrays show a preview
    - datetime-like columns render as timestamps; this covers pandas `datetime64` and CF `units = "seconds since …"`
- **Navigation:**
  - "Go to row" (Ctrl/Cmd+G) accepts input like `1e9` or `50%`
  - Home and End jump to the first and last rows
  - full keyboard navigation of cells
  - columns can be resized, reordered, and hidden, and the index column can be pinned
- **Copy:** copy the selection as TSV. Above 100,000 cells, prompt the user to export instead.
- **Export:** export a selection, a range, or a whole dataset to CSV or NPY. Export streams chunk by chunk in the worker process, shows progress, can be cancelled, and uses bounded memory regardless of output size.
- **Column stats** (min, max, mean, std, and NaN count) run as a background job. Partial results show live, labelled "approximate · 37% scanned", until the job completes.

### 4.5 Plotting (key feature)

**Sources and entry points:**

- **What you can plot:** fields of a compound dataset, columns or rows of a 2-D dataset, a 1-D dataset, or separate 1-D datasets of equal length (common in NetCDF and flat layouts).
- **How to start a plot:**
  - right-click a column header and choose **Plot**
  - multi-select columns and choose **Plot selected**
  - use the **Plot** tab's column picker, where X is the index or any column and Y is one or more columns

**Chart types:**

- **Line:** Y vs. index or vs. an X column, with multiple series and an optional second Y axis. If the X column is not monotonic (checked during the scan), default to scatter.
- **Scatter:** above about 200,000 points it switches automatically to a **density heatmap**, a 2-D histogram with a log color scale.
- **Histogram:** adjustable bins and a log-Y toggle.
- **Complex data:** a magnitude, phase, real, or imaginary selector.

**Scaling to billions of points:**

- **Line decimation:** line plots use **M4 decimation**, which keeps at most 4 points per horizontal pixel. The result is visually identical to plotting every point.
- **First render:** the first plot draws immediately from a coarse sample. It then **refines progressively** as the worker builds a min/max pyramid chunk by chunk, with levels about 64× apart.
- **Zoom and pan:**
  - These are served from the best pyramid level available.
  - The visible range is re-requested at screen resolution, and stale requests are cancelled.
  - Once the visible range is smaller than about 2× the screen width in points, raw data is read directly.
- **Histograms and density plots** are computed by streaming and update progressively.
- **Disk cache:**
  - Pyramids and stats may be cached in the OS cache directory, keyed by `(absolute path, size, mtime, dataset, column)`.
  - The cache has a size cap and LRU eviction, and the user can clear it in Settings.

**Interaction:**

- **Zoom and pan:**
  - wheel to zoom and drag to pan
  - box zoom
  - wheel over an axis to zoom that axis only
  - double-click or press `R` to reset
- **Readout and linking:**
  - a crosshair shows x, y, and the row index
  - **clicking a point scrolls the data grid to that row** (linked selection)
- **Display options:**
  - log axes
  - grid and legend toggles
  - per-series color and visibility
  - NaN values appear as gaps in the line
- **Export:** PNG at 2× scale, SVG, and CSV of the plotted (decimated) data.

### 4.6 Image view

**When it appears:** datasets get an **Image** tab when they:

- carry the `CLASS=IMAGE` attribute,
- are 2-D with both dimensions ≥ 64, or
- are 3-D uint8 with a last dimension of 3 or 4.

**What it offers:**

- pan and zoom, with the pixel value under the cursor
- colormaps (viridis, magma, gray, and diverging), with percentile auto-contrast and a colorbar
- a slice slider for 3-D stacks

**Large images:** only the visible region is rendered, at screen resolution. Overview levels are built in the background with progress, because strided reads still touch every chunk and so cannot run synchronously.

---

## 5. UX and visual design

- **Layout:**
  - **Left:** the tree and search.
  - **Center:** the Data, Plot, and Image tabs.
  - **Right:** the Inspector.
  - **Top:** Open, back/forward, the breadcrumb, and the command palette.
  - **Status bar:** file size, a summary of the selected object, background tasks (click to view or cancel), and a **memory gauge showing used vs. budget**.
- **Command palette** (Ctrl/Cmd+K): jump to any loaded object or run any command.
- **Visual style:** modern, quiet, and content-first.
  - one accent color and an 8 px spacing grid
  - the system UI font for interface text, and a monospaced font with tabular numerals for data
  - subtle zebra striping
  - SVG icons that stay sharp on HiDPI and Retina displays
  - light and dark themes that follow the OS, with a manual override
  - smooth 60 fps scrolling
- **Every panel has designed states:**
  - empty
  - loading, using skeletons or placeholders and never a frozen spinner
  - partial
  - error, with human-readable text and the technical detail behind a **Details** and **Copy** control
- **Welcome screen:** recent files, a drop target, and "Open sample file".
- **Keyboard and platform conventions:**
  - every action has a shortcut
  - Cmd on macOS and Ctrl elsewhere
  - a native menu bar on macOS
- **Accessibility:** WCAG AA contrast, visible focus rings, and accessible names on all controls.
- **Persistence and settings:**
  - TinyH5 remembers window layout, recent files, theme, number formats, and memory budget.
  - The Settings dialog covers memory budget, cache directory, cache cap and clearing, theme, number formats, prefetch size, and the density threshold.

## 6. Edge cases to handle explicitly

- **A chunk larger than the budget** (for example, a single 2 GB compressed chunk). Decompressing it would exceed the budget, so show "Chunk too large for memory budget (2.0 GB chunk, 512 MB budget)" and offer a temporary budget raise. Never just attempt the read.
- **Contiguous datasets of hundreds of GB.** Use cheap partial reads.
- **Filters that aren't available.** Show the filter ID and name with an installation hint, and keep metadata browsable.
- **VDS with missing source files.** Show the fill values with a warning.
- **Unusual shapes and hierarchies:**
  - null dataspaces, zero-size datasets, scalars, and empty groups
  - groups with millions of children
  - nesting more than 1,000 levels deep
  - hard-link cycles
- **Variable-length data.** Strings and vlen arrays have an unknown per-row cost, so cap blocks **by bytes, not by row count**.
- **Rare types:** bitfields, long double, and non-native byte orders.
- **Unreliable files:**
  - files modified or deleted while open
  - slow network storage
  - non-HDF5, truncated, or corrupt files

## 7. Acceptance criteria

### Fixtures

`scripts/make_fixtures.py` generates test files, with sizes set by CLI flags and a small `--ci` mode.

| File | Contents |
|---|---|
| `huge_sparse.h5` | A chunked float64 dataset with a **logical size ≥ 1 TB** in which only scattered chunks are written. It is tiny on disk and tests very large index arithmetic. |
| `big_table.h5` | A compound dataset of at least 2×10⁸ rows. Its fields include int, float, bool, enum, fixed string, vlen string, and datetime. It is compressed with gzip plus one hdf5plugin filter, and is 10 GB or more in full mode. |
| `wide_group.h5` | One group with 2,000,000 children, plus a 500-level-deep path. |
| `zoo.h5` | Every dtype and layout listed above, soft, external, and broken links, references, VDS, attributes, images, 5-D data, pandas HDFStore (`fixed` and `table`), and a PyTables table. |
| `bad_*.h5` | A truncated file, a corrupt file, and a file that uses an unavailable filter ID. |

### Automated tests (CI on all three OSes)

- **Core unit tests** cover:
  - chunk-aligned slicing
  - the cost estimator
  - LRU byte accounting
  - **M4 preserving the min and max of each bucket exactly**
  - pyramid output matching brute force
  - streaming stats matching numpy
  - 64-bit scroll mapping at 10¹⁰ rows (first, last, and middle rows all reachable)
- **Read-path guard:** a test fails if any module other than `Slicer` reads dataset values directly.
- **Memory test:** a scripted session on the large fixtures does the following:
  - 500 random jumps
  - jump to the end
  - plot 3 columns full-range
  - zoom 20×
  - build a histogram
  - export 1 GB to CSV

  Pass condition: **peak RSS ≤ baseline + budget + 15%**. On Linux, also run the session under a hard memory cap (a cgroup `MemoryMax` or a container limit), and it must finish without an out-of-memory (OOM) kill.
- **Responsiveness test:** a watchdog measures event-loop latency during the scripted session. It fails if any stall exceeds 100 ms or the p99 latency exceeds 50 ms. Expose the same measurements in a debug overlay (Ctrl+Shift+D).
- **Robustness test:** open every fixture, including the bad ones, and visit every reachable object with zero unhandled exceptions.

### Performance targets

These are for a mid-range laptop with an SSD. Record the measured numbers in `docs/PERFORMANCE.md`.

| Action | Target |
|---|---|
| Open any file and show the root | < 1 s |
| Expand a 2M-child group (first page) | < 300 ms |
| Grid scrolling | 60 fps; cells filled < 150 ms after scrolling stops (uncached) |
| Jump to row 10¹⁰ − 1 | < 300 ms |
| First plot of a 10⁹-point column | coarse preview < 1 s, then progressive refinement |
| Zoom or pan on a cached plot | < 100 ms per update |

## 8. Milestones

Build in order. Each milestone must end runnable, tested, and committed, with a short entry in `CHANGELOG.md`. Do not start the next milestone until the current one meets its criteria.

1. **Foundation:** project layout, the core layer (`FileHandle`, `NodeInfo`, `Slicer`, `BlockCache`, cost estimator), the fixtures script, and a CI matrix running tests on all three OSes.
2. **Browse:** main window, lazy tree, inspector, attributes, I/O scheduler, error states, and theming.
3. **Data grid:** 64-bit virtual scrolling, all dtype renderers, N-D slicing, copy, and go-to.
4. **Plotting:** line (M4 plus pyramid), scatter and density, histogram, linked cursor, and export.
5. **Breadth:** image view, whole-file search, column stats, data export, command palette, settings, and adapters (pandas, PyTables, NetCDF).
6. **Ship:** installers for all three OSes built in CI and uploaded as artifacts, file associations, app icon, optional signing and notarization driven by CI secrets, the performance report, and a README with screenshots.

## 9. Working agreement

- **Before writing app code,** write `docs/ARCHITECTURE.md` and present it for my review. Keep it to at most two pages covering the module map, the thread and process model, memory accounting, and the life of a read request from scroll event to painted cell.
- **No placeholders, stubs, or silent TODOs** in a finished milestone. If something is cut, say so explicitly in the changelog.
- **Measure, don't guess.** Benchmark block sizes, prefetch margins, and thresholds on the fixtures, and record the results.
- **Dependencies:** keep them minimal and pinned, with licenses compatible with binary distribution.
- **Out of scope for v1:**
  - editing or writing HDF5 files
  - remote or cloud sources such as S3 and HSDS (keep `FileHandle` abstract so they can be added later)
  - row-filter expressions and Parquet export
