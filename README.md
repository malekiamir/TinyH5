# TinyH5

A cross-platform, **read-only** HDF5 viewer. Open any HDF5 file, from 1 KB to hundreds of
gigabytes, on a laptop with 4 GB of RAM; browse it, inspect it, plot its columns, view its images
and export its data, and the application never freezes, never runs out of memory and never
crashes.

**Status: pre-alpha, version 0.1.0.** All six milestones of the plan are built: browsing, the
data grid, plots, images, column statistics, data export, whole-file search, the command palette,
Settings and the pandas, PyTables and NetCDF adapters (Milestones 1-5), and installers for macOS,
Windows and Linux with file associations and an app icon (Milestone 6). The installers are built
and smoke-tested by the release workflow in GitHub Actions, on GitHub's runners for all four
targets; only the macOS Apple-silicon build has also been run by hand, on one Mac. No release
has been published yet. Installers are unsigned unless the repository is given signing certificates
([docs/RELEASING.md](docs/RELEASING.md)); publicly trusted Windows signing now needs a cloud
signing service, which the workflow does not use yet, so the Windows installer is unsigned for
now. The design is in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), measurements in
[docs/PERFORMANCE.md](docs/PERFORMANCE.md), and each milestone, with what was cut, in
[CHANGELOG.md](CHANGELOG.md).

## Screenshots

![The light theme: zoo.h5 and big_table.h5 open in the tree, big_table.h5's 262,144-row compound table in the data grid and its metadata in the Inspector](docs/screenshots/browse-light.png)

*Browsing (light theme): two files open, `big_table.h5 /table` (a compound of seven fields) in
the data grid, its layout, filters and attributes in the Inspector, the memory gauge at the
bottom right.*

![The dark theme: the 10^9-point column series_1e9 of huge_sparse.h5 plotted as a line against the row index](docs/screenshots/plot-dark.png)

*Plotting (dark theme): `huge_sparse.h5 /series_1e9`, 1,000,000,000 rows, plotted and refined
in the background; the series panel on the right.*

![The light theme: the 512 by 512 image zoo.h5 /images/gray on the Image tab with the Viridis colormap and its colour bar](docs/screenshots/image-light.png)

*Images (light theme): `zoo.h5 /images/gray` on the Image tab with the Viridis colormap, the
colour bar and Auto contrast.*

![The dark theme: a whole-file search of wide_group.h5 for c00 listing its first 10,000 matches in the Search Results pane](docs/screenshots/search-dark.png)

*Whole-file search (dark theme): `wide_group.h5` searched for `c00`; the Search Results pane under
the tree lists the first 10,000 matches.*

The four images are 1280 × 800 pixels at device pixel ratio 1, rendered offscreen from the test
fixtures by `scripts/make_screenshots.py`.

## Install

Each installer is built on the system it is for:

| System | Installer | Needs |
|---|---|---|
| macOS, Apple silicon | `TinyH5-<version>-macos-arm64.dmg` | macOS 12 or later |
| macOS, Intel | `TinyH5-<version>-macos-x86_64.dmg` | macOS 12 or later |
| Windows x64 | `TinyH5-<version>-windows-x64-setup.exe` | Windows 10 version 1809 or later, or Windows 11 |
| Linux x86_64 | `TinyH5-<version>-linux-x86_64.AppImage` | glibc 2.31 or later (Ubuntu 20.04, Debian 11 or newer) and an X11 or Wayland desktop |

An installed TinyH5 writes nothing into its own folder, which may be read-only (`Program Files`,
a mounted `.dmg`, the AppImage): settings, logs and the plot cache go to your user folders, named
below for each system.

**Where to get them.** No GitHub Release is published yet. Every run of the release workflow
(`.github/workflows/release.yml`: version tags and manual runs) attaches the artifacts
`installer-macos-arm64`, `installer-macos-x86_64`, `installer-windows-x64` and
`installer-linux-x86_64`, each a zip holding the installer and its build and self-test reports,
and `release-checksums` with `SHA256SUMS.txt`. Artifacts of a version tag are kept 30 days, others
3 days. Check a download against `SHA256SUMS.txt`:

```sh
shasum -a 256 -c --ignore-missing SHA256SUMS.txt      # macOS
sha256sum -c --ignore-missing SHA256SUMS.txt          # Linux
Get-FileHash -Algorithm SHA256 TinyH5-0.1.0-windows-x64-setup.exe   # Windows PowerShell
```

### macOS

1. Open the `.dmg` for your Mac (`arm64` for Apple silicon, `x86_64` for Intel; `uname -m` in
   Terminal tells which) and drag TinyH5 onto Applications.
2. **First start of an unsigned build.** Unless the build was signed with a Developer ID and
   notarized, macOS refuses the first start ("Apple could not verify 'TinyH5' is free of
   malware"). Then:
   - macOS 15 or later: open TinyH5 once and choose **Done**, then choose
     **System Settings > Privacy & Security > Open Anyway** and confirm with your password.
   - macOS 12-14: Control-click TinyH5 in Applications, choose **Open**, then **Open** again.
   - Or, in Terminal: `xattr -dr com.apple.quarantine /Applications/TinyH5.app`

   Unsigned builds are signed ad hoc with the hardened runtime; nothing else needs changing.
3. **File types.** TinyH5 registers as a default handler for `.h5`, `.hdf5` and `.he5` files and
   as an "Open With" choice only for `.hdf`, `.nc`, `.nc4`, `.mat` and `.h5ad` (they may be HDF4,
   NetCDF-3 or MAT v5 files, which TinyH5 cannot read). To make it the default for a type, use
   Finder's **Get Info > Open with > Change All…**. A file opened from Finder while TinyH5 runs
   opens in the running window.
4. Settings, logs and the plot cache live in `~/Library/Application Support/TinyH5`,
   `~/Library/Logs/TinyH5` and `~/Library/Caches/TinyH5`. To uninstall, move TinyH5 from
   Applications to the Bin and delete those folders if you want them gone.

From a terminal: `/Applications/TinyH5.app/Contents/MacOS/TinyH5 data.h5 /group/dataset`, or
`open -a TinyH5 data.h5`. A terminal start restarts itself once to set its memory-allocator policy
(`MallocLargeCache=0`); starts from Finder, the Dock or a file get the policy without a restart.

### Windows

1. Run `TinyH5-<version>-windows-x64-setup.exe`. An unsigned installer gets SmartScreen's
   "Windows protected your PC": choose **More info > Run anyway**. On Windows 11 with
   **Smart App Control** turned on, an unsigned TinyH5 is blocked outright, with no "Run anyway"
   and no exception for one program: install a signed build, or turn Smart App Control off
   (**Windows Security > App & browser control > Smart App Control settings**); older Windows 11
   versions can turn it back on only by resetting Windows.
2. Setup installs for you only by default, into `%LOCALAPPDATA%\Programs\TinyH5`, without an
   administrator prompt; its first question also offers an install for all users (into
   `C:\Program Files\TinyH5`, with administrator rights). Its tasks: **Open .h5, .hdf5 and .he5
   files with TinyH5** (checked) and a desktop icon (unchecked). `.hdf`, `.nc`, `.nc4`, `.mat`
   and `.h5ad` files list TinyH5 under "Open with" only. Windows 10 and 11 keep a default app you
   chose yourself and may ask "How do you want to open this file?" once.
3. Unattended install, as CI tests it (use `/ALLUSERS` instead of `/CURRENTUSER` from an
   administrator prompt to install for all users):

   ```bat
   TinyH5-0.1.0-windows-x64-setup.exe /VERYSILENT /SUPPRESSMSGBOXES /NORESTART /CURRENTUSER /TASKS=associate
   ```

4. Uninstall from **Settings > Apps** (Installed apps on Windows 11, Apps & features on Windows
   10): TinyH5 > Uninstall. It removes the program folder and the registry entries the installer
   wrote; the `.h5`, `.hdf5` and `.he5` defaults go only while they still point to TinyH5.
   Settings, logs and the plot cache stay in `%LOCALAPPDATA%\TinyH5` until you delete that
   folder.

`TinyH5.exe` is a windowed program: `--help` and `--version` print nothing (Help > About TinyH5
shows the version), and each file opened from Explorer starts a window of its own.

### Linux

1. Make the AppImage executable (downloaded artifacts lose the executable bit) and start it,
   optionally with files:

   ```sh
   chmod +x TinyH5-0.1.0-linux-x86_64.AppImage
   ./TinyH5-0.1.0-linux-x86_64.AppImage data.h5 /group/dataset
   ```

2. To add TinyH5 to your applications menu and to "Open With", run it once with
   `--install-desktop-integration`; `--remove-desktop-integration` undoes it:

   ```sh
   ./TinyH5-0.1.0-linux-x86_64.AppImage --install-desktop-integration
   ```

   **What an AppImage can and cannot register:** running an AppImage registers nothing: no menu entry, icon, MIME type or default. It cannot register system-wide or make itself the default. On request, `TinyH5-<v>-linux-x86_64.AppImage --install-desktop-integration` adds, for the current user only, the menu entry (with `Exec` = the AppImage's current path), the icons and the MIME package, and refreshes the desktop databases; TinyH5 then appears under "Open With" for HDF5, HDF and NetCDF files, and the desktop decides the default. Moving the AppImage breaks the entry until the option runs again; `--remove-desktop-integration` undoes it. Integration tools (AppImageLauncher, Gear Lever) work as with any AppImage.

   The option writes only under `~/.local/share` (or `$XDG_DATA_HOME`); it never writes
   `mimeapps.list` and never creates a GTK icon cache (it refreshes one that exists). The
   AppImage's folder path must be UTF-8 text, which a desktop entry needs; otherwise the option
   says so and writes nothing.
3. **Without FUSE** (containers, some minimal systems) the AppImage cannot mount itself; run it
   as `APPIMAGE_EXTRACT_AND_RUN=1 ./TinyH5-0.1.0-linux-x86_64.AppImage`, which unpacks it into a
   temporary folder on each start, or unpack it once with `--appimage-extract` and start
   `squashfs-root/AppRun`.
4. The AppImage uses your desktop's own glib, GTK, fontconfig, FreeType, HarfBuzz, X11 or Wayland
   and OpenGL libraries, which every glibc 2.31 desktop has; it carries the rest (Qt, the xcb
   helper libraries, Python, HDF5). It is not signed: check it against `SHA256SUMS.txt`.
   Settings, logs and the plot cache live in `~/.config/TinyH5`, `~/.local/state/TinyH5/log` and
   `~/.cache/TinyH5`. To uninstall, run `--remove-desktop-integration` if you used the option,
   then delete the AppImage and those folders.

## Using TinyH5

**Opening files.** File > Open… (⌘O / Ctrl+O), Open Sample File, Open Recent, dropping files on
the window, the operating system's file associations, or the command line:

```sh
tinyh5 data.h5 /group/dataset      # open a file and select an object in it
tinyh5 a.h5 b.h5 /results          # several files; "/path" belongs to the file before it
tinyh5 data.h5::/group             # FILE::/OBJECT in one argument
tinyh5 --self-test                 # check this copy: open the bundled sample offscreen, read it,
                                   # start the background worker, plot; exit 0 when all works
```

`tinyh5` stands for the installed program (`/Applications/TinyH5.app/Contents/MacOS/TinyH5`,
`TinyH5.exe`, the AppImage) or `uv run tinyh5` in a source checkout. `--self-test FILE /OBJECT`
tests a file of yours, `--self-test-report PATH` writes its JSON report and
`--self-test-shot PATH` a PNG of its window; it never touches your settings or recent files.
Several files can be open at once; files with the same name are told apart by their folder. HDF5
is recognised by its signature, not its extension (NetCDF-4, HDF-EOS5, MATLAB v7.3, pandas,
PyTables and AnnData files are HDF5); HDF4, NetCDF-3 and MAT v5 files get a "not supported"
message.

What it shows:

- **Tree** (left): every group, dataset, named datatype and link, with a type badge
  (`float32 · 4096×4096×300`) and the size on disk. Groups list their links in pages of 1,000
  as you scroll (10,000 per page from the background worker, deep in a large group), at most
  100,000 at a time ("Show links N–M" rows move the window), so a group with millions of links
  opens at once. Type to jump to a sibling; the filter field searches the names already loaded,
  and its "Search whole file for “…”" row searches everywhere.
- **Search Results** (left, under the tree; Edit > Search Whole File…): a search of the whole
  file in the background worker, groups the tree has not loaded included, with results listed as
  they are found. It matches link names as substrings (case-insensitive), as globs (`*`, `?`,
  `[`) or, when the query holds `/`, whole paths; its Options also match attribute names and
  short text attribute values. Soft and external links are found by name and never followed, and
  hard-link cycles are walked once. Stop or Escape ends it at once; at most 10,000 results are
  kept. Return or a click selects a result in the tree, however deep in a large group it is.
- **Command palette** (⌘K / Ctrl+K, or "Search commands and objects" in the toolbar): type to
  find any enabled command or any object name the tree has loaded; `>` lists commands only and a
  leading `/` matches object paths.
- **Data** (center, for datasets): the values in a grid that reads only what is on screen, so a
  10^10 × 10^6 dataset scrolls like a small one. Headers show each column's name and type, and
  dimension scales label rows, columns and sliders. Compound datasets get one column per field;
  N-D datasets get Rows / Columns pickers and a slider per other dimension (Previous, Next, a
  value field, Play); scalars a value card. Floats, integers (plain, grouped, hex), enums by
  label, bitfields, complex numbers, strings, opaque bytes, arrays, timestamps (NumPy, pandas, CF
  `units`, PyTables) and object or region references (Return or a click follows them) each have
  their renderer; Data > Number Format sets the float mode, decimals, integer format and
  thousands separator. Go to Row accepts `1e9`, `50%`, `-1`, `end-5` and an optional column;
  Home/End (or ⌘↑/⌘↓, Ctrl+Up/Down) go to the first or last row; arrows, Page keys and Shift
  extend the selection; columns can be moved, resized, hidden and fitted (Data menu). Copy puts
  the selection on the clipboard as tab-separated text with full precision (up to 100,000 cells;
  beyond that the banner offers Export Selection…), Copy with Headers adds names and row numbers,
  and Copy as Code gives the h5py lines that read exactly that selection. Space, Return or a
  double-click shows a cell's full value.
- **Plot** (center): line, scatter, density and histogram charts of a dataset's columns, fields,
  rows or N-D series, up to 8 series, against the row index, a dimension scale or another column
  (Plot, Plot Selected, Plot Row, Use Column as X Axis, Add Dataset… for an equal-length
  dataset). A coarse preview of a 10^9-point column appears in well under a second and is refined
  from a background scan, whose overview is cached on disk (Plot > Clear Plot Cache… empties it),
  so zooming a reopened plot is redrawn within milliseconds. Wheel zooms, drag pans, Shift+drag
  zooms to a box, double-click or R resets; the crosshair reads out row, x and y, and clicking a
  point selects its row in the grid (View > Show Data Below Plot keeps the grid under the plot).
  Log axes, grid lines, legend, a right axis, complex parts, histogram bins and export as PNG
  (2×), SVG or CSV of the plotted points are in the Plot menu.
- **Image** (center): datasets marked `CLASS=IMAGE`, 2-D numbers of at least 64 × 64, RGB or RGBA
  uint8 images and stacks whose last two dimensions are at least 64 (a slider per other
  dimension, with Play). Wheel zooms about the pointer, drag pans, Shift+drag zooms to a box,
  double-click or R fits, 1 shows actual pixels; a click selects a pixel and reads its stored
  value (Show Pixel in Data finds it in the grid). Viridis, Magma, Gray and Blue–White–Red with a
  colour bar; Auto (1-99 %), Min to Max, Visible Area or Custom contrast; Export Image as PNG….
  A large image shows at once from an overview built in the background, and the visible region
  is read at the screen's resolution as you zoom.
- **Column Statistics** (View > Show Column Statistics): count of finite values, NaN count, min,
  max, mean and std of the current column or of up to 8 selected ones; large columns are scanned
  in the background with live "Approximate · 37% scanned" results.
- **Export** (Data > Export Data…): the selection, a range of rows or the whole dataset (or
  slice) as CSV (Copy's full-precision texts, optional row numbers and column names) or NPY (the
  stored types; compounds as structured arrays). Exports stream from the background worker with
  progress and Cancel and hold bounded memory whatever their size; each writes a part file that is
  renamed when complete, and the free disk is checked first.
- **pandas, PyTables and NetCDF.** A pandas `HDFStore` key (fixed or table format) shows as one
  table in Data, Plot and Summary, with its column names, its index as row labels, times,
  durations and categorical labels; columns pandas stored as Python pickles are shown as not
  loaded and are never unpickled. PyTables tables gain their column names, defaults and index
  notes; a NetCDF variable without a coordinate variable gets its rows labelled by a CF
  auxiliary coordinate.
- **Summary** (center) and **Inspector** (right): shape, type with compound fields expanded,
  logical and stored size, layout, chunks, filters (with an install hint when one is missing),
  fill value, dimension scales, virtual sources, attributes with "Show more", and Copy as Code.
- **Navigation**: the breadcrumb, Go to Path, Back and Forward.
- **Status bar**: background tasks (click to cancel) and the memory gauge (used vs budget).
- Light and dark themes follow the system (View > Theme overrides it); the debug overlay shows the
  window's responsiveness.

**Settings** (⌘, in the TinyH5 menu on macOS, Edit > Settings… / Ctrl+, elsewhere) change the
theme, the memory budget, the plot cache's folder and size limit, number formats, prefetch, the
density threshold, histogram bins and the image, export and search defaults; each value is
checked and applies at once. `TINYH5_APP_DIR=DIR` moves settings, logs and cache under `DIR`.
Help > About TinyH5 shows the library versions, the log folder and the third-party licences; in
an installed copy its **Show Licence Files** button opens the full licence texts.

## Keyboard shortcuts

Every command with a shortcut, from the application's action table (`tinyh5/ui/actions.py`), in
menu order. On macOS ⌘ is Command, ⌥ Option, ⇧ Shift and ⌃ Control. The Image menu also holds
Plot's Zoom In, Zoom Out and Reset Zoom and Data's Previous Slice, Next Slice and Play Slices.
Menu entries show their shortcuts; About, the Theme choices, the radio choices of the Data, Plot
and Image menus, Square Pixels, Clear Plot Cache…, Restart Background Worker and the recent files
have none.

| Menu | Command | ⌘ (macOS) | Ctrl (Windows, Linux) |
|---|---|---|---|
| File | Open… | `⌘O` | `Ctrl+O` |
| File | Open Sample File | `⇧⌘O` | `Ctrl+Shift+O` |
| File | Reopen Closed File | `⇧⌘T` | `Ctrl+Shift+T` |
| File | Close File | `⌘W` | `Ctrl+W` |
| File | Close All Files | `⌥⌘W` | `Ctrl+Shift+W` |
| File | Refresh File | `⌘R` | `F5` or `Ctrl+R` |
| File | Open Target File | `⇧⌘↓` | `Ctrl+Shift+↓` |
| File | Show in File Manager | `⌥⌘R` | `Alt+Shift+R` |
| File (macOS: TinyH5) | Quit TinyH5 | `⌘Q` | `Ctrl+Q` |
| Edit | Copy | `⌘C` | `Ctrl+C` |
| Edit | Copy with Headers | `⌥⇧⌘C` | `Alt+Shift+H` |
| Edit | Copy Name | `⌥⌘C` | `Alt+Shift+C` |
| Edit | Copy Path | `⇧⌘C` | `Ctrl+Shift+C` |
| Edit | Copy as Code | `⇧⌘P` | `Ctrl+Shift+P` |
| Edit | Select All | `⌘A` | `Ctrl+A` |
| Edit | Filter Tree | `⌘F` | `Ctrl+F` |
| Edit | Search Whole File… | `⇧⌘F` | `Ctrl+Shift+F` |
| Edit | Go to Path… | `⌘L` | `Ctrl+L` |
| Edit (macOS: TinyH5) | Settings… | `⌘,` | `Ctrl+,` |
| Go | Back | `⌘[` | `Alt+←` |
| Go | Forward | `⌘]` | `Alt+→` |
| Go | Enclosing Group | `⌘↑` | `Alt+↑` |
| Go | Go to Target | `⌘↓` | `Ctrl+↓` |
| Go | Go to Row… | `⌘G` | `Ctrl+G` |
| View | Command Palette… | `⌘K` | `Ctrl+K` |
| View | Toggle Sidebar | `⌘B` | `Ctrl+B` |
| View | Toggle Inspector | `⌘I` | `Ctrl+I` |
| View | Show Search Results | `⌥⌘4` | `Alt+4` |
| View | Show Data | `⌥⌘1` | `Alt+1` |
| View | Show Plot | `⌥⌘2` | `Alt+2` |
| View | Show Data Below Plot | `⌥⌘U` | `Alt+Shift+U` |
| View | Show Column Statistics | `⌥⌘S` | `Ctrl+Shift+S` |
| View | Show Summary | `⌥⌘0` | `Alt+0` |
| View | Show Image | `⌥⌘3` | `Alt+3` |
| View | Focus Tree | `⌘1` | `Ctrl+1` |
| View | Focus Center | `⌘2` | `Ctrl+2` |
| View | Focus Inspector | `⌘3` | `Ctrl+3` |
| View | Next Pane | `F6` | `F6` |
| View | Previous Pane | `⇧F6` | `Shift+F6` |
| View | Collapse All | `⌥⌘←` | `Ctrl+Shift+←` |
| View | Cycle Theme | `⇧⌘L` | `Ctrl+Shift+L` |
| View | Full Screen | `⌃⌘F` | `F11` |
| View | Show Background Tasks | `⇧⌘J` | `Ctrl+Shift+J` |
| View | Show Memory Details | `⇧⌘M` | `Ctrl+Shift+M` |
| View | Debug Overlay | `⇧⌘D` | `Ctrl+Shift+D` |
| Data | Export Data… | `⌘E` | `Ctrl+E` |
| Data | Show Full Value | `⌥⌘V` | `Alt+Shift+V` |
| Data | Previous Slice | `⌥⌘↑` | `Alt+Shift+↑` |
| Data | Next Slice | `⌥⌘↓` | `Alt+Shift+↓` |
| Data | Play Slices | `⌥⌘P` | `Alt+Shift+P` |
| Data | Swap Row and Column Dimensions | `⌥⌘T` | `Alt+Shift+T` |
| Data | Hide Column | `⇧⌘H` | `Ctrl+Shift+H` |
| Data | Show All Columns | `⌥⇧⌘H` | `Alt+Shift+A` |
| Data | Move Column Left | `⌥⇧⌘←` | `Alt+Shift+←` |
| Data | Move Column Right | `⌥⇧⌘→` | `Alt+Shift+→` |
| Data | Widen Column | `⌥⌘]` | `Ctrl+]` |
| Data | Narrow Column | `⌥⌘[` | `Ctrl+[` |
| Data | Fit Column Width | `⌥⌘F` | `Alt+Shift+F` |
| Data | Pin Index Column | `⌥⌘I` | `Alt+Shift+I` |
| Data | Show Times as Numbers | `⌥⌘N` | `Alt+Shift+N` |
| Data | Cycle Float Format | `⌥⌘E` | `Alt+Shift+E` |
| Data | Cycle Integer Format | `⌥⌘X` | `Alt+Shift+X` |
| Plot | Plot | `⌥⌘L` | `Alt+Shift+L` |
| Plot | Plot Selected | `⌥⇧⌘L` | `Alt+Shift+S` |
| Plot | Plot Row | `⌥⇧⌘O` | `Alt+Shift+O` |
| Plot | Use Column as X Axis | `⌥⌘J` | `Alt+Shift+J` |
| Plot | Show Row in Data | `⌥⌘Return` | `Alt+Shift+Return` |
| Plot | Reset Zoom | `⌘0` | `Ctrl+0` |
| Plot | Zoom In | `⌘=` | `Ctrl+=` |
| Plot | Zoom Out | `⌘-` | `Ctrl+-` |
| Plot | Logarithmic X Axis | `⌥⇧⌘X` | `Ctrl+Shift+X` |
| Plot | Logarithmic Y Axis | `⌥⇧⌘Y` | `Ctrl+Shift+Y` |
| Plot | Show Grid Lines | `⌥⌘G` | `Alt+Shift+G` |
| Plot | Show Legend | `⌥⌘K` | `Alt+Shift+K` |
| Plot | Show Series on Right Axis | `⌥⇧⌘R` | `Ctrl+Shift+R` |
| Plot | Cycle Chart Type | `⌥⌘Y` | `Alt+Shift+Y` |
| Plot | Cycle Complex Part | `⌥⇧⌘M` | `Alt+Shift+M` |
| Plot | More Bins | `⌥⌘B` | `Alt+Shift+B` |
| Plot | Fewer Bins | `⌥⇧⌘B` | `Ctrl+Shift+B` |
| Plot | Export Plot as PNG… | `⇧⌘E` | `Ctrl+Shift+E` |
| Plot | Export Plot as SVG… | `⌥⇧⌘E` | `Alt+Shift+W` |
| Plot | Export Plotted Data as CSV… | `⌥⇧⌘D` | `Alt+Shift+D` |
| Plot | Add Dataset… | `⌥⌘A` | `Ctrl+Shift+A` |
| Image | Actual Pixels | `⌥⌘Z` | `Alt+Shift+Z` |
| Image | Cycle Colormap | `⌥⇧⌘K` | `Ctrl+Shift+K` |
| Image | Cycle Contrast | `⌥⇧⌘N` | `Ctrl+Shift+N` |
| Image | Fit Contrast to Visible Area | `⌥⇧⌘V` | `Ctrl+Shift+V` |
| Image | Show Color Bar | `⌥⇧⌘G` | `Ctrl+Shift+G` |
| Image | Cycle Complex Part | `⌥⇧⌘U` | `Alt+Shift+Q` |
| Image | Show Pixel in Data | `⌥⇧⌘Return` | `Ctrl+Shift+Return` |
| Image | Export Image as PNG… | `⌥⇧⌘I` | `Ctrl+Shift+I` |
| Tree (context menu) | Expand | `Space` | `Space` |
| Tree (context menu) | Open | `Return` or `Enter` | `Return` or `Enter` |

Zoom In and Zoom Out depend on where the keyboard layout puts `=` and `-`, and Widen and Narrow
Column on `]` and `[` (AltGr on some layouts); the menus reach them everywhere.

## Limits

The main ones; each milestone's "Known limitations" in [CHANGELOG.md](CHANGELOG.md) lists every
limit with its numbers.

**Files and formats**

- HDF5 only: HDF4, NetCDF-3 and MAT v5 files get a "not supported" message. Local and mounted
  files only (no S3, HSDS or other remote sources); on slow or network storage the window can
  pause during HDF5 metadata reads, which hold Python's lock while they wait.
- Compression filters are HDF5's own and hdf5plugin's (Blosc, Blosc2, Bitshuffle, BZip2, LZ4,
  Zstd, ZFP, SZ, SZ3, SPERR, FCIDECOMP, HTJ2K); a dataset with another filter shows its id, name
  and an install hint, and its metadata stays browsable. SZIP decodes only on Linux (h5py's
  Linux wheel, and so the AppImage, bundles libaec); h5py's macOS and Windows wheels carry no
  SZIP library, so there SZIP datasets show the unavailable-filter message. hdf5plugin 7.1
  decodes SZ3's norm2 mode as zeros.
- Long double is shown as float64 on macOS and Windows; non-standard CF calendars (`noleap`,
  `360_day`, …) stay numeric; pandas table-format time zones show as UTC (the zone lives only in
  a pickle, which TinyH5 never runs); only the first 10,000 attributes of an object are listed.

**Large data**

- Whole-file search keeps at most 10,000 results, matches names (optionally attribute names and
  short text values, never variable-length attribute values) and walks about 60,000-130,000 links
  per second, so a 2,000,000-link dense group takes about half a minute. The filter field and the
  command palette know only the names the tree has loaded.
- A 10^9-point plot overview takes about 13 s (zstd) to 30 s (gzip) to refine after its preview;
  a column of a 2-D dataset decodes whole chunks, so large matrices plotted by column scan
  slowly. On a narrow plot long row numbers on the X axis can overlap, and the image colour bar's
  top label can be cut at the widget's edge.
- Image overviews are not cached on disk (a revisit builds them again); images export as PNG
  only.
- CSV has one dialect (comma, LF line ends, UTF-8 without a BOM) and is written at about 30-84 MB
  per second, so a whole 10^9-value float column (about 20 GB of CSV) takes 4-11 minutes.
- Copy's text on the clipboard is outside the memory budget (at most 100,000 cells and 16,000,000
  characters per copy); a variable-length attribute read can briefly exceed the budget, because
  HDF5 cannot size such a value before reading it.

**Installers and platforms**

- Only the macOS Apple-silicon installer has been built and tested so far; the Intel macOS,
  Windows and Linux installers are verified when the release workflow first runs in CI, and their
  size limits are ceilings until then.
- Installers are unsigned unless certificates are configured (macOS asks for "Open Anyway",
  Windows shows SmartScreen, and Windows 11's Smart App Control, when on, blocks an unsigned
  TinyH5); the Windows installer stays unsigned until a cloud signing service is wired. Only the
  `.dmg` is notarized and stapled: an app copied from it and first opened offline needs
  Gatekeeper's online check at that first start.
- Windows and Linux start one window and process per file opened from the file manager (macOS
  sends it to the running app); on Windows `--help` and `--version` print nothing.
- TinyH5 never declares itself the default for `.hdf`, `.nc`, `.nc4`, `.mat` or `.h5ad` files,
  but where it is the only program that lists such a type (a Linux desktop without another HDF
  or NetCDF viewer, a Mac with no other app for the type), the system may still pick it; HDF4,
  NetCDF-3 and MAT v5 files then get its "not supported" message.
- The AppImage registers nothing until `--install-desktop-integration` runs. glibc 2.31 systems
  such as Ubuntu 20.04 run it but are outside Qt 6.9's own tested set (RHEL 8, Ubuntu 22.04 and
  24.04, Debian 11).
- An installed copy starts its background worker about 0.2 s later than a source checkout
  (about 0.41 s against 0.22 s after the window's event loop starts, on an M1).
- Screen readers see the tree as a table and the plot only by its name, readout and series list;
  VoiceOver was not tried on most panes. Windows High Contrast themes are not followed.
- Every timing was measured on one 8 GB Apple M1 Mac under heavy swap, mostly offscreen; Windows
  and Linux timings are unmeasured.

## Building from source

Requires [uv](https://docs.astral.sh/uv/) 0.8 or newer; uv downloads Python 3.12 for the project.

```sh
uv sync                                      # runtime and dev dependencies
uv run tinyh5                                # the welcome screen: Open File..., Open Sample File
uv run tinyh5 data.h5 /group/dataset         # open a file and select an object in it
uv run python -m tinyh5 data.h5::/group      # the same entry point, FILE::/OBJECT form
```

On Linux, Qt needs the system's X11, xcb, OpenGL, fontconfig and D-Bus libraries; on Ubuntu 24.04
CI installs them with:

```sh
sudo apt-get install -y --no-install-recommends \
  libegl1 libgl1 libopengl0 libxkbcommon0 libfontconfig1 libdbus-1-3 libglib2.0-0t64 \
  libxkbcommon-x11-0 libx11-xcb1 libxcb1 libxcb-cursor0 libxcb-icccm4 libxcb-image0 \
  libxcb-keysyms1 libxcb-randr0 libxcb-render-util0 libxcb-shape0 libxcb-shm0 libxcb-sync1 \
  libxcb-xfixes0 libxcb-xinerama0 libxcb-xkb1 fonts-dejavu-core
```

On macOS the app restarts itself once at start with `MallocLargeCache=0` (`TINYH5_NO_REEXEC=1`
turns that off): without it every decoded gzip chunk stays in the process's memory footprint for
good (libmalloc's large-allocation cache).

## Building the installers

One PyInstaller spec (`packaging/tinyh5.spec`, one-folder mode, so the Qt libraries stay
replaceable) and one orchestrator (`scripts/build_release.py`) build all four installers, each on
its own system: a `.dmg` per macOS architecture, an Inno Setup installer for Windows and an
AppImage for Linux. `.github/workflows/release.yml` does it in CI for all four;
[docs/RELEASING.md](docs/RELEASING.md) covers versions, signing, notarization and the first CI run.

Local build on a Mac (Apple silicon; on an Intel Mac use `x86_64-apple-darwin` and
`--target macos-x86_64`). The build gets an environment of its own, synced for the macOS 12
floor (a plain `uv sync` on macOS 14 or later installs NumPy's macOS 14 wheel), and writes only
into the `--work` and `--out` folders:

```sh
UV_PROJECT_ENVIRONMENT=/tmp/tinyh5-build/venv MACOSX_DEPLOYMENT_TARGET=12.0 \
  uv sync --locked --no-dev --group build --python-platform aarch64-apple-darwin
MallocLargeCache=0 UV_PROJECT_ENVIRONMENT=/tmp/tinyh5-build/venv \
  uv run --no-sync python scripts/build_release.py --target macos-arm64 \
  --work /tmp/tinyh5-build/work --out /tmp/tinyh5-build/out
```

It leaves `TinyH5.app` in `<work>/dist`, and `TinyH5-0.1.0-macos-arm64.dmg` and its bundle report
`bundle-macos-arm64.json` in `<out>`: about 70 s and 0.65 GB of disk on an M1 (a 134 MiB app, a
41 MB `.dmg`). `--dry-run` prints every step's command and runs none; `--skip-installer` builds
and checks the bundle only; `--sign-identity`, `--notarize` and `--sign-sha1` sign (RELEASING).
Then check the bundle and smoke-test the installer as CI does:

```sh
MallocLargeCache=0 uv run python scripts/check_bundle.py --target macos-arm64 \
  --installer /tmp/tinyh5-build/out/TinyH5-0.1.0-macos-arm64.dmg /tmp/tinyh5-build/work/dist/TinyH5.app
MallocLargeCache=0 uv run python scripts/smoke_release.py --target macos-arm64 \
  --artifact /tmp/tinyh5-build/out/TinyH5-0.1.0-macos-arm64.dmg --fixture fixtures/zoo.h5 \
  --object /filters/zstd --out /tmp/tinyh5-build/reports --work /tmp/tinyh5-build/smoke
```

The smoke test mounts the image, runs the app's self-test from it and from a copy in a folder
named `Apps Ü` and verifies the signature (`--qt-platform cocoa` adds a run on the real window
system, which shows a window for a few seconds; `--launchservices` opens `zoo.h5` through
LaunchServices instead). `uv run python scripts/make_fixtures.py --ci --only zoo` writes
`fixtures/zoo.h5`; the other ci fixtures also need the `fixtures` dependency group
(`uv sync --all-groups`, as under [Testing](#testing)).

- **Windows** (x64): the same two commands in Git Bash without `MACOSX_DEPLOYMENT_TARGET` and
  `--python-platform`, with `--target windows-x64` and folders on a Windows drive (for example
  `C:/tinyh5-build/work`). Set `MSYS_NO_PATHCONV=1` and `MSYS2_ARG_CONV_EXCL="*"` as the workflow
  does, so `/`-switches and object paths such as `/filters/zstd` reach the programs unchanged.
  Inno Setup 6.3 or later must be installed (`ISCC.exe` on `PATH` or in
  `C:\Program Files (x86)\Inno Setup 6`).
- **Linux** (x86_64): inside the `quay.io/pypa/manylinux_2_28_x86_64` container (glibc 2.28, below
  the 2.31 floor) with the packages of release.yml's "Install build packages" step, synced with
  `--python-platform x86_64-manylinux_2_28`, and `--target linux-x86_64`. Only CI has built this
  so far.

The icons come from `packaging/icons/tinyh5.svg`: `uv run python scripts/make_app_icon.py`
renders the window PNGs (16 to 512 pixels, so high-density screens get sharp icons),
`TinyH5.icns` and `TinyH5.ico`; `--check` compares the committed files with a fresh render by
their decoded pixels, and `--check --exact` byte for byte (macOS arm64 only).
`uv run python scripts/make_screenshots.py` renders the README screenshots (`--only NAMES` for
some of them).

## Testing

```sh
uv sync --all-groups                          # runtime, dev and fixture dependencies
uv run python scripts/make_fixtures.py --ci   # about 54 MiB of test files in ./fixtures
uv run ruff check . && uv run ruff format --check . && uv run mypy
```

The whole suite (about 14,300 tests) peaks above 1 GB in one process; CI runs it as three
processes, which is also the way to run it on a small machine:

```sh
MallocLargeCache=0 uv run pytest tests/core tests/services tests/fixturegen tests/system tests/packaging tests/test_*.py -m "not slow and not memory and not large_fixtures"
MallocLargeCache=0 uv run pytest tests/ui -m "not slow and not memory and not large_fixtures"
MallocLargeCache=0 uv run pytest tests -m "slow and not memory and not large_fixtures"
```

**On macOS run the tests as `MallocLargeCache=0 uv run pytest …`** (and every script that reads
data): without it the tests that decode 128 MiB chunks grow the pytest process by gigabytes;
`tests/conftest.py` stops a macOS session without the variable with a usage error that names
this command. GUI tests run offscreen (`QT_QPA_PLATFORM=offscreen`, set by `tests/conftest.py`).
Timing assertions use the relaxed CI limits unless `TINYH5_STRICT_TIMING=1` is set. On macOS,
`TINYH5_NATIVE_GUI=1` also runs one launch test on the native window system (a window appears for
about 2 s); the macOS CI job sets it.

- `tests/packaging` tests the release tools (version and tag checks, the bundle rules, the
  Mach-O, ELF and PE floor scanner, licence collection, the Windows and Linux installer steps,
  the smoke checks, the workflows) with fake trees and recording runners, so no build is needed;
  a few tests skip without Windows, Linux, PowerShell or Ruby.
- `tests/test_selftest.py` runs `tinyh5 --self-test` from source. A built bundle is tested by
  `tests/packaging/test_frozen_bundle.py` (marker `bundle`, skipped without `TINYH5_BUNDLE`):

  ```sh
  TINYH5_BUNDLE=/tmp/tinyh5-build/work/dist/TinyH5.app MallocLargeCache=0 uv run pytest tests/packaging/test_frozen_bundle.py
  ```

- `--profile full` fixtures need about 14 GB of disk (`big_table.h5` alone is about 13.3 GB):
  `uv run python scripts/make_fixtures.py --profile full`, then
  `TINYH5_FIXTURE_PROFILE=full uv run pytest`. The large-fixture scenario test reads the
  2,000,000-link file from `TINYH5_WIDE_2M`.
- The memory session (`pytest -m memory`) runs the window in a fresh process at a 256 MiB budget
  and checks that the peak footprint of the app and its worker stays within PROMPT 7's formula;
  its 1 GB CSV export step runs only with at least 3 GiB of free disk. It has its own CI jobs.

CI (`.github/workflows/ci.yml`) runs `lint` and the three test groups on `ubuntu-24.04`,
`windows-latest` and `macos-latest` for every pull request; the experimental Intel macOS leg and
the memory sessions on macOS and Windows run on pushes to `main` and on manual runs only.
`.github/workflows/release.yml` builds and smoke-tests the installers (RELEASING).

## Performance

How it stays small and responsive:

- Every read is a bounded, chunk-aligned hyperslab whose memory cost is estimated before it
  runs; reads that would not fit are split, downsampled or refused with a clear message.
- One global memory budget (25 % of RAM by default, clamped to 256 MB-2 GB; Settings accepts
  128 MB up to the larger of 512 MB and 75 % of RAM) covers the block cache, HDF5 caches, the
  tree, the grid, decoded strings, plot levels and image layers, and is shown live in the status
  bar. A chunk too large for the budget gets a clear message and, when this computer can hold it,
  an offer to read it with a temporary raise.
- HDF5 is touched only from one I/O thread and a separate worker process; the UI thread never
  waits on I/O. Calls that would hold Python's lock long (deep listings of huge groups, large or
  variable-length attribute values, searches, scans and exports) run in the worker.

On an 8 GB Apple M1 (numbers from [docs/PERFORMANCE.md](docs/PERFORMANCE.md), whose top block
quotes 29 rows of the milestone measurements against PROMPT 7's eight targets: 26 meet, 3 miss):

| PROMPT 7 target | Measured (median) |
|---|---|
| Open any file and show the root: < 1 s | every fixture ≤ 19.0 ms |
| Expand a 2M-child group (first page): < 300 ms | 34.7 ms |
| Grid: 60 fps; cells filled < 150 ms after scrolling stops | frame p95 ≤ 3.75 ms; cells 0.8-16 ms, but 147 ms with 1 of 7 runs above 150 ms after a thumb drag over 128 MiB chunks (**misses**) |
| Jump to row 10^10 − 1: < 300 ms | 13.7 ms |
| First plot of a 10^9-point column: coarse preview < 1 s | 110-522 ms |
| Zoom or pan on a cached plot: < 100 ms per update | medians 5.4-15.2 ms, slowest 74.7 ms |
| Memory: peak ≤ baseline + budget + 15 % | 0.28-0.62 × the budget |
| Responsiveness: no stall over 100 ms, p99 ≤ 50 ms | met in Milestones 2, 3, 5a and 5b; **misses** in Milestone 4: one 163.7 ms gap in its export scenario and up to 127.5 ms in one of five memory sessions |

The shipped app on the same Mac: `TinyH5.app` 133.7 MiB (limit 150 MiB), the `.dmg` 41.1 MB
(limit 50 MB); from process start to the background worker ready 1.24 s with the allocator policy
preset (as a Finder, Dock or file start gets it, no restart) and 1.28 s from a terminal (one
restart), against 0.85 s from source; the self-test runs in 1.1 s.

The measurement scripts rewrite their sections of `docs/PERFORMANCE.md`. Run them on a quiet
machine: each part reports the swap and load around it and is flagged noisy when they moved.

```sh
MallocLargeCache=0 uv run python scripts/measure_m1.py                 # core
MallocLargeCache=0 uv run python scripts/measure_m2.py [--native]      # browsing
MallocLargeCache=0 uv run python scripts/measure_m3.py [--native] [--cold]   # data grid, ~30 min
MallocLargeCache=0 uv run python scripts/measure_m4.py [--native]      # plotting, ~25 min
MallocLargeCache=0 uv run python scripts/measure_m5a.py                # images, statistics, export
MallocLargeCache=0 uv run python scripts/measure_m5b.py                # search, palette, Settings
MallocLargeCache=0 uv run python scripts/measure_m6.py --bundle TinyH5.app \
  --artifact TinyH5-0.1.0-macos-arm64.dmg --results DIR                # the shipped app, summary
```

`measure_m2.py` and `measure_m3.py` take the 2,000,004-link file with `--wide-2m PATH`;
`measure_m1.py` keeps its full-profile table, which the summary quotes, only with
`--full-wide DIR` or `--generate-full-wide DIR`; `measure_m6.py --ci-reports DIR` adds the CI
targets' reports. Parts that write large files check the free disk first and delete them
afterwards; `--only` runs some parts, and `--render-only --results DIR` (M2-M6) rewrites a
section from saved results.

## License

TinyH5 is released under the MIT License ([LICENSE](LICENSE)). Qt 6.9.3 is used through PySide6
6.9.3 under the LGPL 3.0 and ships as replaceable shared libraries (one-folder bundles). Every
installer carries a `licenses` folder (`TinyH5.app/Contents/Resources/licenses` on macOS,
`_internal\licenses` in the Windows install folder, `usr/lib/tinyh5/_internal/licenses` inside
the AppImage) with `THIRD_PARTY_NOTICES.txt`, the full licence texts of every bundled component
(h5py and HDF5, hdf5plugin's filters and the libraries they embed, NumPy with OpenBLAS,
pyqtgraph, colorama, platformdirs, Python and the libraries built into it, the PyInstaller
bootloader, Qt's own third-party components and, on Linux, ICU, libaec, the AppImage runtime and
the libraries taken from the build system) and `LGPL-RELINKING.txt`, which says how to replace
the Qt libraries. Help > About TinyH5 lists the components, and **Show Licence Files** opens the
folder.

**Source code.** TinyH5's complete source code is this repository, under the MIT License; every
installer is built from it by `.github/workflows/release.yml`. The Linux installer's Python
contains Berkeley DB 6.0.19 (Sleepycat License); `licenses/PYTHON-RUNTIME.txt` names where its
source and the source of the Python module that uses it are published.
