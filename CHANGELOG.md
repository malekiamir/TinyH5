# Changelog

All notable changes to TinyH5 are documented here. The format follows
[Keep a Changelog 1.1](https://keepachangelog.com/en/1.1.0/). Each milestone lists what was
cut, if anything, so nothing is left as a silent gap.

## [Unreleased]

### Milestone 3: Data grid

#### Added

- A **Data | Summary** tab bar above the center for dataset rows (View > Show Data ⌥⌘1 / Alt+1,
  Show Summary ⌥⌘0 / Alt+0); Data by default, then the last tab chosen for datasets
  (remembered). Groups, links, files and error rows keep the Milestone 2 summary with no tab
  bar. The Summary tab inspects a dataset only when it is shown.
- **The data grid.** A custom-painted grid (header strip, pinned index column, row labels,
  cells, two scroll bars) for datasets of any size up to 2^63 − 1 rows and 10^6 columns and
  more: exact 64-bit scrolling (the thumb dragged anywhere lands on the nearest row, the end of
  the track is exactly the last row, wheel steps and arrow keys move exactly one row),
  blit scrolling that paints only the exposed strip, only the tiles on screen read (aligned to
  the chunk grid, at most 2 MiB and 256 chunks each, one coalesced request per change plus a
  prefetch in the scroll direction), placeholders with the cells' exact geometry so nothing
  moves when values arrive, and fast scrolling that reads only where it stops. Its cells part
  is a `QTableView` shell that gives screen readers a table of the visible window with the
  64-bit row numbers as row headers.
- Layouts: a value card for scalars (fields of compound scalars, Copy Value, Show Full Value);
  null dataspaces and zero-size shapes with their own states; 1-D (index and value column);
  2-D; N-D with Rows / Columns dimension pickers and one slider per other dimension
  (Previous / Next with auto-repeat, a value field that also takes 64-bit indices, Play), slice
  changes through a single-flight throttle; compound datasets with one column per leaf field
  (dotted names, nested compounds flattened). Headers show the name and the type; a dimension
  with one attached 1-D scale of its length labels the rows, the columns or the slider readout
  with the scale's values (netCDF coordinate variables included).
- Value renderers: floats in auto (shortest round trip), fixed or scientific notation with 0-17
  decimals; integers plain, grouped (comma, underscore, space, apostrophe or thin space) or hex
  (two's complement at the type's width); NaN, Inf and NaT styled; complex numbers; float16,
  long double, big-endian types; enums by label (the raw value in the tooltip, unlabelled values
  in a warning style); bool; bitfields (hex, the set bits in the tooltip); fixed and
  variable-length strings (escaped, cut at 200 characters, the full value in a popup); opaque
  bytes as hex; fixed arrays and variable-length sequences as previews; object and region
  references as links (Return or a click goes to the target; a region selects its bounding
  box there); timestamps from NumPy datetime64 / timedelta64, pandas, CF `units = "… since …"`,
  PyTables Time64 and HDF5 TIME, in UTC with per-column precision ("Show Times as Numbers"
  switches one column back). A number wider than its column is shown in scientific notation
  with fewer digits, or as `###`, never cut at the end. Tooltips and the value popup (Space,
  Return or a double-click on any loaded cell) give the exact value.
- **Go to Row** (⌘G / Ctrl+G, or start typing a digit or `-` in the grid): an inline bar with a
  live preview that accepts `1e9`, `50%`, `-1`, `end-5`, grouped and locale digits, Unicode
  digits, `0x10` and an optional column (`1e6, 7` or a field name); out-of-range rows clamp
  with a note.
- Keyboard and mouse: arrows, Page Up/Down, Home/End and ⌘↑/⌘↓ (Ctrl+Up/Down) to the first or
  last row, ⌘Home/⌘End, ⌘←/⌘→, Shift to extend, Escape to collapse, `.` / `,` for the next or
  previous slice, Menu and Shift+F10 for the context menu, Tab to leave the grid; click,
  Shift-click, ⌘/Ctrl-click ranges, drags, a header click selects a column, the index a row,
  the corner everything; columns are reordered by dragging their header, resized at its edge,
  fitted by a double-click, and hidden or shown again; every column command also has a key
  (Data > Move Column Left / Right, Widen / Narrow Column, Hide Column, Show All Columns, Fit
  Column Width) and the index column can be unpinned. Right-click acts on the clicked cell.
- **Copy** (⌘C / Ctrl+C while the grid has focus) puts the selection on the clipboard as
  tab-separated text with full-precision values (shortest round-trip floats, plain integers,
  enum labels, decoded text, ISO-like timestamps, paths for references), built on the I/O
  thread with a progress task; a selection of several ranges copies the rows and columns they
  touch. Copy with Headers (⌥⇧⌘C / Alt+Shift+H) adds column names and row numbers. Above
  100,000 cells a banner offers "Copy First N Rows". Select All (⌘A / Ctrl+A) follows the focus:
  a text view's text, else the grid. Copy as Code gives the h5py lines that read exactly the
  grid selection in grid orientation (slider indices, `.T` for transposed views, `.fields(…)`
  for some fields, member lookups for nested ones, the low-level hyperslab form for types
  slicing cannot read), and the Inspector's code view follows the selection.
- A **Data** menu: Show Full Value, Previous / Next Slice, Play Slices, Swap Row and Column
  Dimensions, the column commands, Pin Index Column, Show Times as Numbers, Cycle Float Format,
  Cycle Integer Format and the Number Format submenu (float mode, decimals, integers, thousands
  separator). Number formats and the pinned index are remembered in the settings file. View >
  Focus Center (⌘2 / Ctrl+2) focuses the grid.
- Designed states with exact texts: opening (skeleton rows after 120 ms), cells loading
  (skeleton bars in place), a long read of a large chunk (a task with "Discard Result"), null
  dataspace, zero-size shapes ("No rows (shape 0 × 5)" …), errors (filter not available, chunk
  too large for the memory budget with the temporary raise, corrupt data, file changed or
  deleted), partial failures ("⚠" cells and a banner with Retry), missing virtual-dataset
  sources (a banner with Show Sources), conversion notes ("80-bit long double shown as
  float64"), a held raise (a banner with Stop Raise), copy refused, cancelled or failed. Banners
  never move the cells: what is known at open sits above the grid, what comes later below it.
- Core read path: object-holding outputs zero-initialised (the GIL hold of `np.empty` on
  65,536 objects was 28 ms); `Slicer.info` and the chunk listing bounded for datasets with more
  than 25,000 chunks; unallocated contiguous data served as fill with no data call and no cache
  entry; 2-D contiguous reads capped at an 8 MiB file span per block; one `NodeInfo` per
  dataset shared by the Inspector and the grid; a one-chunk chunk cache held while a temporary
  raise is approved, so a chunk larger than the cache is decoded once, not once per read;
  dimension-scale paths found without `H5Iget_name` (157.8 ms with the GIL held behind 100,000
  links before); `core.scrollmap` and `core.refs`.
- The background worker's new jobs: the paths of reference targets (one link walk, cached per
  file), variable-length convention attributes (CF `units`, `calendar` …) and the full text of
  cell values above 64 KiB.
- macOS: the app re-executes itself once at start with `MallocLargeCache=0` (and gives it to
  the worker), so decoded chunks do not stay in the process footprint; Linux sets glibc's mmap
  and trim thresholds with `mallopt` instead.
- Accessibility: accessible names for every part of the grid, the slice bar and the go bar; a
  focus ring on the current cell that stays visible on a selected cell; five colour pairs added
  to the WCAG AA token test; the visible window as an accessible table.
- The watchdog's stall reports and the debug overlay include the grid's paint times.
- Fixtures: `/grid_1e10x1e6` in `huge_sparse.h5` (10^10 × 10^6 int64, 12 written chunks), 13
  renderer cases in `zoo.h5` `/dtypes` and 4 zero-size and 2-D compound shapes in `/shapes`.
- Tests: 6,799 pass in about 11 minutes locally (9 skipped on this OS, without full-profile
  fixtures or without `TINYH5_NATIVE_GUI=1`; 2 strict xfails track the upstream bugs listed under
  Milestone 1). New: the 64-bit scroll mapping at 10^10 and 2^63 − 1 rows (first, last and
  middle rows reachable, exact steps); unit and component tests of every grid module; the
  responsiveness scenarios G1-G7 on the grid (wheel and thumb storms, 500 jumps, N-D play, a
  2,340-field compound, copy, frame pacing at device pixel ratios 1 and 2); cold jumps to row
  10^10 − 1; the scripted memory session in a fresh process (`tests/system/`, `-m memory`);
  the robustness walk now opens every dataset's grid and goes to its end.
- CI: the macOS jobs set `MallocLargeCache=0`; new jobs `memory-cap` (Linux, 768 MB hard cap,
  no swap, the session with and without the glibc variables) and `memory` (macOS, Windows).
- `scripts/measure_m3.py` and the Milestone 3 section of `docs/PERFORMANCE.md`, measured in the
  running application (macOS arm64, offscreen and native): a cold jump to row
  10^10 − 1 filled and painted in 13.7 ms (target 300 ms) and every jump of the run within
  53 ms; cells filled 0.5-1.3 ms after a wheel storm and 15-17 ms after an uncached thumb storm
  on big_table; 60 Hz scrolling at device pixel ratios 1 and 2 with 2 of 13,104 frames dropped
  (worst p95 3.75 ms); a slice step over 4 MiB chunks shown in 35 ms; 100,000 cells on the
  clipboard in 61-140 ms; five memory sessions at 0.276-0.282 × the budget above their
  baselines (allowed 1.15) with a largest gap of 54-56 ms; all 39 measuring windows of the
  scenarios G1-G7 within 100 ms largest gap and 50 ms p99\*; the robustness walk over all 26
  ci files clean. The limits missed are reported, not relaxed (Known limitations).

#### Changed from the specification

- Above 100,000 cells Copy offers "Copy First N Rows" (or "Copy First 100,000 Columns"), not
  Export (PROMPT 4.4): export is Milestone 5.
- Headers do not use pandas index or column labels or NetCDF auxiliary `coordinates` (PROMPT
  4.4): they need the adapters of Milestone 5. Dimension scales (NetCDF coordinate variables)
  are used.
- Decoding a chunk larger than its chunk cache (90-140 ms for a 128 MiB gzip chunk) runs as one
  I/O-thread task, beyond PROMPT 3's "about 30 ms": it holds the GIL for under 1 ms, so the
  window does not stall, but other panels' requests wait. Read boxes (one decode serves every
  tile of up to 16 MiB of the chunk) and a 40 ms quiet wait while scrolling such datasets limit
  how often. A read with a temporary raise of a 2 GB chunk occupies the I/O thread for 1.6-2.3 s
  and cannot be stopped within PROMPT 3's 200 ms: its task offers "Discard Result" (the result is
  dropped, the decode finishes), and the raised one-chunk cache makes it happen once per chunk.
- Screen readers see the visible window as a table, not all 10^10 rows: PySide6 cannot expose
  a custom accessible table interface.
- Tab leaves the grid; the arrow keys move between columns (no keyboard trap, as everywhere in
  TinyH5).
- Slice changes are not debounced by a trailing timer: a single-flight scheme reads the first
  position at once, keeps one read in flight, shows the intermediate slices and always reads the
  final position.
- Number formats are global; only "Show Times as Numbers" is per column (for the session), and
  there is no global "show all times as numbers" setting.
- On macOS the app re-executes itself once at start to set `MallocLargeCache=0` (about 20-35 ms
  more to the window).
- The temporary raise is offered unless the read would need more than 90 % of this computer's
  memory (then the message explains why); above 75 % the offer carries a warning.
- Wide compounds are read in aligned groups of 64 top-level fields, and all fields at once when
  a row holds at most 1 KiB (PROMPT 4.4 says only the visible fields are read): one block that
  serves every column took 13.9 ms against 24-36 ms for subsets, and stable groups make later
  windows cache hits.
- About 30 Number Format radio items (float mode, decimals 0-17, integer format, thousands
  separator) have no shortcut (PROMPT 5): they are reached from the Data menu like the theme
  items (⌃F2 on macOS, Alt mnemonics elsewhere); the two Cycle actions have shortcuts.
- The ci fixture set grew to 53.8 MiB (56,379,099 bytes), above the "about 52 MB" planned: the
  1 MiB `long_text` value and the 1 MiB `vlen_f8_big` row live in the global heap, which
  filters never compress.

#### Fixed

- `core.util.measure_graph_bytes` could skip objects: NumPy returns a new mapping proxy for each
  `dtype.fields` access, and the walk kept the id of a freed one, so a later object at the same
  address was not counted. Charges of column specs and NodeInfos could come out short depending
  on allocator state; every visited object is now kept until the walk ends (+0.8 % time).
- A parentless QObject (the grid's accessible model, M2's `NavigationController`) left in a
  garbage cycle could be destroyed by the cyclic garbage collector on the I/O thread and
  deadlock against the UI thread on Qt's signal mutex (seen once in a strict test run); both
  are Qt children of their windows now.
- Copy as Code of big-endian variable-length numbers (h5py 3.16 reads the elements unswapped)
  swaps them back.

#### Deferred

- Export (CSV/NPY of a selection, a range or a whole dataset, streamed in the worker) and column
  statistics with a live "approximate · 37% scanned": Milestone 5. The above-100,000-cells
  banner gains Export then.
- Plotting, the Plot tab and "Plot selected", the linked cursor (the grid exposes
  `DataGrid.scroll_to_row` for it): Milestone 4.
- The image tab, whole-file search, the command palette (⌘K / Ctrl+K stays reserved), the
  Settings dialog and the adapters (pandas index and column labels, NetCDF auxiliary
  `coordinates`, PyTables `FIELD_n_NAME`, pandas time zones of table-format columns,
  non-standard CF calendars): Milestone 5. Installers, file associations and `LSEnvironment`
  in the macOS bundle (the bundle's form of the re-exec): Milestone 6.
- The memory session's steps "plot 3 columns full-range", "zoom 20×", "build a histogram"
  (Milestone 4) and "export 1 GB to CSV" (Milestone 5).
- **The Linux `memory-cap` job (no OOM kill under a 768 MB cap) and the Windows `memory` job
  have never run**: the repository has no remote, and no Linux or Windows machine or container
  was available. Both jobs are written and non-blocking until their first numbers (Linux
  `VmHWM` and `memory.peak` with and without the glibc variables) are in
  `docs/PERFORMANCE.md`; the memory session is verified on macOS only, and the 768 MB cap is
  provisional.

#### Known limitations

- A read with a temporary raise of a 2 GB chunk occupies the I/O thread for 1.6-2.3 s; other
  panels wait; "Discard Result" drops the result but cannot stop the decode. A raise approved
  from the copy banner stays held for the dataset (with the "Raise held" banner) until Stop
  Raise or another selection.
- The first read of a chunked dataset with more than 25,000 chunks walks its chunk index once
  (up to 65,536 written chunks): 82.5 ms median (80-91 ms) on the I/O thread, during which other panels' requests
  wait; the window does not (it stays within about 5 ms).
- At 2560 × 1440 on a 2x display a jump (thumb drag, Page, End, Go to Row) repaints the whole
  grid in 19-26 ms offscreen (the 25 ms strict limit was
  missed by one frame of 25.66 ms in one of three repeats), so thumb drags run below 60 fps there; wheel and arrow scrolling blit.
- The text Copy places on the clipboard is outside the memory budget (at most 16,000,000
  characters per copy).
- Non-standard CF calendars (`noleap`, `360_day`, `julian`, `all_leap`) and `months`/`years`
  units stay numeric with the reason in the header tooltip; pandas table-format time zones are
  shown as UTC (the zone lives only in a pickle, which TinyH5 never runs).
- Long double is shown as float64 on macOS and Windows.
- Following a reference needs the background worker to find the target's path; without it the
  cell shows the target's address only. An object no link leads to shows its address with
  "(no path)".
- A dimension scale that is neither a link named after its NAME nor among the first 1,000 links
  of the dataset's group and of each ancestor gets no path: it labels nothing in the grid, and
  the Inspector shows its name without a link.
- The first time a session draws a character the data font lacks (CJK text, for example), Qt
  looks up a fallback font: the window pauses once for about 30-50 ms.
- Copying one row of 100,000 columns pauses the window for about 80 ms while the request is
  built.
- Widen / Narrow Column use `]` / `[`, which need AltGr on some keyboard layouts (German,
  French); the Data menu reaches them there.
- With the focus in the grid of a zero-size dataset (a header strip and no rows) Copy copies
  nothing, where Copy in the tree copies the row's path.
- Targets missed on this Mac (reported, limits unchanged): the cells are filled 141-168 ms
  after an uncached thumb drag over the 128 MiB-chunk dataset, against a strict 150 ms (a 40 ms
  quiet wait plus one 93 ms decode); one full repaint of 25.66 ms at 2560 × 1440 on a 2x display
  against 25 ms; opening the grid of the 2,340-field compound takes 43 ms (40.9-50.2 ms) as one
  I/O task, above PROMPT 3's "about 30 ms"; Milestone 2's Close All of 200 files takes 50-62 ms
  against its strict 50 ms. Finding a reference target's path in a 2,000,004-link file takes
  2.8 s in the worker.
- Not verified: real ⌘G, ⌘A and ⌘↑/⌘↓ key events through the macOS menu bar
  (posting key events needs a permission this machine's sessions did not have; the tests send
  Qt key events), and VoiceOver on the grid's accessible table.
- Every timing is from macOS arm64, mostly offscreen; Windows and Linux paint, blit at
  fractional scaling (125 %, 150 %) and allocator behaviour are unmeasured.

### Milestone 2: Browse

#### Added

- The application: `uv run tinyh5 [FILE [/OBJECT]]...` and `python -m tinyh5` (also
  `FILE::/OBJECT`; a `/` argument belongs to the file before it unless it ends in an
  HDF5-family suffix such as `.h5` or `.nc`, so `tinyh5 /d/a.h5 /d/b.h5` opens two files;
  `--version` and `--help` answer before Qt is imported). Main window with the
  tree, a center area and the inspector in one splitter; a toolbar with Open, Back, Forward and
  the breadcrumb; a status bar with notices, the selected object, background tasks (with
  Cancel) and a live memory gauge (used vs budget, per account); a native menu bar on macOS.
- Opening files: the Open dialog, drag-and-drop anywhere on the window, recent files (10, on
  the welcome screen and in File > Open Recent, missing ones marked), the command line, macOS
  file-open events, Open Sample File (a bundled 285 KB `sample.h5`, generated by
  `scripts/fixturegen/sample/`), Reopen Closed File (the last 20, with their selected object).
  Several files at once; opening an open file selects it; two files with the same name are
  told apart by their folder. An "Opening…" row turns into "Still opening (slow storage)…"
  after 2 s and can be cancelled. Lock-retry and SWMR notices carry Refresh. Files changed,
  deleted or not answering while open get a banner (checked every 5 s by a stat probe).
- Object tree: a lazy, flattened tree; pages of 1,000 links (10,000 when the background worker
  lists them, deep in a group) requested by the rows the view paints; at most 100,000 links of
  a group shown at once, with "Show links N–M" rows; type badges and sizes fetched only for
  painted rows, with fixed-size skeletons; counts of large groups in the background ("1,000+
  items" meanwhile); soft, external, broken and user-defined links (never expanded: they
  navigate), hard-link cycle rows, nesting beyond 1,000 levels (indentation stops at 24
  levels, or earlier where a narrow Name column would leave less than 40 px of name; such rows
  show their depth number). A filter over the loaded names (debounced, scanned in 50,000-name
  slices, narrowing when a query is extended; matches bold and underlined) and type-ahead over
  the loaded siblings. Context menu (also by the Menu key and Shift+F10).
- Breadcrumb (segments, overflow menu, copy, Go to Path with ⌘L / Ctrl+L) and back/forward
  history (arrowing through rows adds one entry; it becomes permanent after 1 s).
- Inspector: Overview (kind, shape, type with a "Fields" block for compound types, logical and
  stored size, compression ratio, layout, chunks, filters with parameters and a warning plus
  install hint when unavailable, fill value, max shape, dimension scales and labels, virtual
  sources with warnings, external files, attribute and child counts, link targets and broken
  reasons, a warning when one chunk is larger than the memory budget); Attributes (the first
  10,000, "Show more" with the full value read under the budget and an offer to read it once
  with a temporary raise when it does not fit); Copy as Code (an h5py snippet that runs as is:
  `import hdf5plugin` when a filter needs it, raw reads for opaque, time and long-double data,
  `${ORIGIN}` for external raw files, `locking=False` / `swmr=True` when the open needed
  them).
- Center: a welcome page (recent files, drop target, Open File…, Open Sample File, last-crash
  notice), object summary cards (dataset dimensions, type, storage, virtual sources and
  external files; group counts and kinds; link target with Go to Target / Open Target File;
  file mode and Refresh) and an empty-selection page.
- Designed empty, loading (skeletons after 120 ms), partial and error states in every panel;
  every error shows a plain message, Details and Copy, and its actions (Retry, Refresh, Close,
  Restart Background Worker, Read with a temporary raise…). No text points to a Settings
  dialog that does not exist yet.
- The background worker process (`spawn`) for the calls that hold Python's GIL too long in the
  UI process: counts of large groups, pages deep into old-style groups, locating a name,
  badges of files whose local heap cannot be cached, storage sizes of datasets with more than
  25,000 chunks, variable-length or larger than 16 MiB attribute values. It restarts after a
  crash; after a fourth crash in 60 s it stops, the window says what no longer works and
  offers View > Restart Background Worker.
- Themes: light and dark following the OS, with a System / Light / Dark override (remembered);
  Fusion with `TinyStyle` and a token palette that passes WCAG AA (98 colour pairs tested), 2
  px focus rings, underlined links, zebra striping, 30 monochrome SVG icons drawn by
  `scripts/make_icons.py`, the system font for text and a monospaced font with tabular digits
  for data.
- Keyboard: every menu and context-menu entry is an action with explicit macOS and
  Windows/Linux shortcuts (exempt: the theme radio items, About, the restart action and recent
  files); actions are enabled only when they can act.
- Persistence in one INI file: window geometry, toolbar, splitter sizes, each pane's last
  width, recent files, theme, tree column widths. A corrupt file is kept as
  `settings.ini.corrupt` and defaults are used. `TINYH5_APP_DIR` moves the settings, log and
  cache folders (tests use it).
- Crash containment: exception hooks for every thread, unraisable exceptions and Qt messages go
  to the log and to one non-modal, deduplicating error dialog; a fault log is renamed
  `last-crash.log` at the next start and the welcome page offers it. About dialog with library
  versions, the log folder and third-party licence notices.
- A responsiveness watchdog (`TINYH5_WATCHDOG=1`) and the debug overlay (⌘⇧D / Ctrl+Shift+D:
  tick percentiles, coordinated-omission-corrected p99, largest gap, stalls with the I/O job
  that caused them, queue depth, worker state, budget).
- Core: `child_entries` (a page of names, kinds and addresses read in one iteration),
  `locate_child`, `storage_size` and `inspect_node(storage_size_max_chunks=)`,
  `LocalH5File.metadata_cache_status()` / `raise_metadata_cache()` / `locking`,
  `BudgetLease.grow()` / `resize()`, `library_versions()`; the metadata-cache reservation now
  follows its real memory for oversize local heaps.
- Tests: 5,385 pass (8 skipped on this OS, without full-profile fixtures or without
  `TINYH5_NATIVE_GUI=1`; 2 strict xfails track the upstream bugs listed under Milestone 1). New
  layering rules (no `processEvents`, `repaint`, `Signal(int)` or argument-less `QSettings()`;
  `ui` imports no HDF5 code), a gate that fails any test logging an ERROR from a `tinyh5`
  logger, GUI tests offscreen, responsiveness scenarios under a 5 ms watchdog and a robustness
  walk that opens every fixture and visits every reachable object in the window.
- `scripts/measure_m2.py` and the Milestone 2 section of `docs/PERFORMANCE.md`, measured on the
  running application (macOS arm64, mostly offscreen; regenerated after the review fixes): the
  root of every file painted within 19 ms of the request (target 1 s); the first page of the
  2,000,004-link group painted in 35 ms (target 300 ms) and its badges for one screen 17 ms
  later; worker count, deep page and locate in that group in 354, 311 and 634 ms with the UI's
  largest gap at 5 ms; page inserts 0.05-0.06 ms at up to 300,000 loaded rows; filter slices at
  most 8.5 ms; type-ahead 2.8-8.1 ms per key; window shown 451 ms after launch; all 33 runs of
  the responsiveness scenarios (R1-R7, R9 and the 2,000,004-link sequence L1) within 100 ms
  largest gap and 50 ms corrected p99.

#### Changed from the specification

- Tree paging does not use `canFetchMore`/`fetchMore` (PROMPT 4.2): Qt's idle fetch loop
  loaded a whole 20,004-link group without any scrolling and caused 101-110 ms stalls. Pages
  are requested for the rows the view paints.
- Pages deep in a group are 10,000 links, not about 1,000 (PROMPT 4.2): listing from offset N
  makes HDF5 skip N links in one call (0.19 µs per link in old-style groups, 370 ms at
  2,000,000), so such pages come from the background worker, which pays the skip once per
  10,000 links instead of once per 1,000. They start beyond offset 78,947 (300,000 in groups
  that index creation order) or after a page of the group took more than 40 ms on the I/O
  thread; nearer the start pages stay 1,000. Go to Path to `/wide/c1500000` in the
  2,000,004-link group therefore inserts one 10,000-link page (10,005 tree rows afterwards).
- Not every action has a shortcut (PROMPT 5): About (the platform's About item), the three
  Theme items System / Light / Dark (Cycle Theme has ⇧⌘L / Ctrl+Shift+L), Restart Background
  Worker (enabled only when the worker has stopped; also a status-bar button) and the Open
  Recent entries are reached through the menus (⌃F2 on macOS, Alt mnemonics elsewhere).
- The tree is a flattened `QTableView`, not a `QTreeView`: under a Python model a `QTreeView`
  relayouts every row per insert (2.7 s per page at 1,000,000 rows; the flat table 2.8 ms).
- A group shows at most 100,000 links at a time, with "Show links N–M" rows and Go to Path
  for any name; the 2,000,000 names of a huge group are never all loaded.
- The worker process starts in Milestone 2 (it was planned for the scans of Milestones 4-5)
  for the calls listed above.
- The center area has no Data, Plot or Image tabs yet; it shows the welcome page and the object
  summary.
- Links are not expandable in the tree; they navigate to their target.
- The metadata-cache cap is raised per file above 32 MiB (up to HDF5's 128 MiB maximum) when a
  group's local heap does not fit, and its reservation is charged closer to real memory.
- The robustness walk selects only every 100th child of the ci `/wide` group (paged to the
  end); every other object of every ci fixture is visited and selected.
- Product decisions where PROMPT.md is silent: Backspace is not Back on Windows and Linux (it
  would fire in lists and text views); Go to Path clears a filter that hides its target, a
  click or key selection cancels a running Go to Path, soft links in the middle of a path are
  followed (at most 16), and a missing path selects and records the deepest group found; the
  sample file is never a recent file; the newest open request owns the selection; the window
  title follows the selection; the About dialog is non-modal (`show()`); the memory gauge also
  refreshes once a second (the budget notifies only on 1 % steps); a text view or scroll area
  gets a drawn focus ring (neither style marks focus there); first-start tree columns are
  76 / 60 px; a single-line value longer than 400 characters in the inspector or the summary
  (a path 1,024 levels deep has 5,044) is shown shortened in the middle, while Copy, the
  copy button and the accessible description keep the whole value (laying the whole path out
  made every selection deep in such a chain pause the window for 250-500 ms); the Show more
  popup shows the first 10,000 display lines of a value with a note, and Copy value copies all
  of it; Inspector values get a break chance every 12 characters, and the error buttons wrap;
  attribute Name and Type columns are sized to their text, at most 30 % of the table each; a
  file that cannot be opened because it is damaged gets its own hint; the summary also charges
  its NodeInfo to `decoded_strings`; Collapse All is disabled while a filter is applied (the
  filtered tree ignores it, as it ignores Expand/Collapse); closing the file that holds the
  selection returns to the history's current entry, as Refresh does; a first start fits the
  window (1200x800 at most) and its frame into the screen's available area; the menu bar
  offers no toolbar toggle and a toolbar saved as hidden is shown again; a deleted, moved or
  replaced file's banner offers Reopen once the stat probe finds its path again, and the error
  panels offer only Close File; restored pane widths wider than 60 % of the screen fall back to
  the defaults; the window title shows at most 200 characters of a file name.

#### Fixed in review

- The Inspector's attribute listing on the I/O thread no longer reads variable-length values
  (core `list_attrs(read_vlen=False)`): `H5Aread` of such data holds the GIL for the whole read
  and cannot be sized first. Listing a scalar 60 MiB string in the UI process took 44-88 ms,
  stalled a 1 ms ticker for 41-77 ms and left 330 MB of RSS outside the budget; now 0.3 ms with
  no RSS growth (swap 1,544 MB used during the measurement). Their previews come from the
  worker (`WOp.ATTR_PREVIEWS`, `BrowseService.attrPreviewsReady` with the listing's token, the
  rows updated in place); until then, or for good while the worker is down, such rows show only
  "Show more" (no "16 B value": the stored size of variable-length data is its heap ids).
- The worker is killed only for a cancelled job that is actually running; replies already
  received when the worker restarts are delivered; worker warnings reach `tinyh5.log`.
- Close All and opening many files are O(files sharing a name), with a new
  `BrowseService.close_files`; Close All of 200 files makes one tree removal and one action
  update and returns after 40-46 ms (192 ms before; the profile counts 11 ms of window and
  service work in it, the rest is waiting for the GIL while the I/O thread closes the files);
  the open controller syncs the settings once per burst of opens
  (at most 250 ms after a change, and when the window closes) instead of on every open (0.48 s
  over 400 opens; now 5-6 syncs, 3-6 ms), and the Open Recent menu is rebuilt only when its
  list changed (it was rebuilt twice per opened file: 0.43 s over 400 opens, now 0.23 s).
- Show-more text is charged for what the editor holds (string + UTF-16 copy + about 600 B per
  line, for at most the 10,000 lines shown).
- I/O trace labels keep at most 120 characters of a path; internal errors are logged at ERROR
  with their traceback and also reach the crash handler's error dialog
  (`CrashHandler.report_error`, contract 7.5).
- Expand in Tree is not offered for links, hard-link cycle rows or a row that is expanded, and
  follows the row as it is expanded or collapsed in the tree.
- Restored widths above 8,000 px are treated as damage.
- A 100,000-character link name no longer stalls the window per paint or selection: the tree
  row measures only what fits (344-359 ms per paint before), the breadcrumb lays out at most
  400 characters per segment (87 ms per location change before), the window title at most
  200, and a Copy as Code literal with nothing to escape is built in one scan (50 ms before).
- File rows that fail to open name the detected format ("HDF4 file", "MATLAB v5 file",
  "NetCDF-3 file", "empty file", "folder", "not an HDF5 file"); "changed on disk" and "not
  responding" file rows show the warning icon, and a deleted file reads "deleted or moved" with
  the error icon; a failed open shows the error icon plus a red file icon; inside a selected
  row, filter matches and "Show links" text use the selection's text colour; "&" in names is
  shown literally in the breadcrumb and its overflow menu; Go to Path on the pre-filled path
  returns to the exact object, and text typed as the tree shows escaped names (`\t`, `\xNN`)
  finds them; Tab reaches the tree filter, walks the breadcrumb left to right, and reaches the
  summary cards and the Inspector's overview links in place (they were after the status bar);
  a row's badge error is charged and evicted with its badge LRU entry; the badge LRU charge is
  `getsizeof(badge)` + 216 B per entry (measured 278-284 B for a churned LRU).
- Found by the native macOS check: `tinyh5 zoo.h5 /dtypes` showed zoo.h5 at its root plus a
  failed file "dtypes". While a Cocoa app launches, macOS sends each plain command-line
  argument back as a file-open event, and Qt drops those only when `QApplication.arguments()`
  holds the same string; TinyH5 gave Qt only the program name. Qt now also gets the plain
  arguments of the real command line (`sys.orig_argv`; never an option, so Qt still parses
  none of them), and file-open events are logged. `test_app_main` runs the command on the
  native window system when `TINYH5_NATIVE_GUI=1` (set by the macOS CI job; it failed before
  the fix), and every launch test now checks the object the command line selected.

#### Deferred

- Whole-file search, column statistics, the command palette (⌘K / Ctrl+K reserved), the
  Settings dialog (budget, cache folder, number formats) and the image view: Milestone 5. Data
  grid and Go to Row (⌘G / Ctrl+G reserved): Milestone 3. Plots: Milestone 4. OS file
  associations and installers: Milestone 6.
- The scripted memory session and its Linux `MemoryMax` job (Milestones 3-4), recycling an idle
  worker whose memory stays high after deep paging (Milestone 4), a custom accessibility
  interface that reports the tree as a tree.
- CI has still not run (no remote), so the per-OS offscreen warnings and timing noise floors
  are not recorded and CI uses relaxed timing limits (R7b, the selections deep in the chain,
  multiplies them by the runner's CPU slowdown against a fixed Python workload, never by less
  than 1); Windows and Linux were not run locally.
  Slow and network storage and cold-cache timings were not measured (no network mount, no
  administrator rights).

#### Known limitations

- Screen readers see the tree as a table; each row's accessible text and description carry its
  level, state and badge.
- The filter searches loaded names only, and type-ahead only the current group's loaded names.
- On slow or network storage the window can pause during each HDF5 metadata read (open,
  listing, inspecting), because those calls hold Python's GIL while they wait; liveness and
  external-link checks use timed stat calls and do not pause.
- Old-style groups above about 5.7 million links cannot keep their local heap cached (HDF5's
  128 MiB maximum): their badges come from the worker at about 1.3 s per screen. With the
  worker stopped they load on the I/O thread one row per job. In such a file the inspector's
  own reads of a selected child still run on the I/O thread, each reloading the heap: the
  2,000,004-link sequence at a 32 MiB ceiling paused the window for up to 75 ms (within the
  100 ms limit, above the 50 ms target).
- Only the first 10,000 attributes of an object are listed.
- A small (compact) group that tracks creation order lists its links in the order HDF5 keeps
  them in the object header, which can differ from the order they were created in.
- Windows High Contrast themes are not followed (Qt reports them as an unknown scheme, shown
  light).
- At small memory budgets a group can show fewer than 100,000 links per window ("Memory budget
  reached" row).
- External links show their target in the tree without checking it; the target is checked
  (with a 1 s limit on its folder) only when the link itself is selected, and Go to Path stops
  at an external link in the middle of a path.
- Go to Path into the 1,024-level chain takes 5.2-5.9 s (one round trip and repaint per
  level); the window stays responsive meanwhile.
- On a Retina display a theme switch with its repaint takes 16-19 ms (target 16 ms; 11 ms
  offscreen). Minimizing the window on macOS blocks the event loop for about 0.5 s (the
  animation).
- A full Python garbage collection pauses the window in proportion to the objects browsing
  created: up to 63 ms with 300,000 names loaded.
- Cancelling a count from the task popup cancels it for every panel that waits for it.
- Copy as Code shows its snippet whole: for a 100,000-character link name its text view takes
  26 ms to set and 27 ms per paint, so selecting such an object pauses the window for up to
  75-84 ms (scenario R13, within the 100 ms limit).
- The previews of variable-length attribute values appear a moment after the listing (one
  worker round trip); while the worker is unavailable such rows show only "Show more".
- Every timing is from macOS arm64 (mostly offscreen).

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
