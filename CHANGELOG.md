# Changelog

All notable changes to TinyH5 are documented here. The format follows
[Keep a Changelog 1.1](https://keepachangelog.com/en/1.1.0/). Each milestone lists what was
cut, if anything, so nothing is left as a silent gap.

## [Unreleased]

### After 0.1.0

#### Fixed

- Copy as code shows a line longer than 1,000 characters shortened in the middle, under a
  comment saying so; Copy still copies the full code. Laying out a 100,001-character name there
  took about 100 ms on every selection of the object (R13: p99* 31.4-31.6 ms before, 7.5-8.9 ms
  after on the development Mac; CI run 18 missed at 105.1 ms on macOS).
- The end of an image overview build takes the Auto contrast levels once, not once per part
  it brings: a build that finished out of order ends with a part per run of rows, and each part
  took percentiles over the whole overview (CI run 19: I1 stalled 211 ms on Linux in them).
- Auto contrast counts a value that fills more than half of the overview's samples instead of
  partitioning it, with the same levels: an overview of unwritten chunks is one fill value, and
  on one Linux runner `np.partition` took 88-160 ms on such samples, against 0.1-0.8 ms on the
  development Mac (CI run 22: I1 p99* 104.8 ms). The test report header now names the CPU,
  NumPy's SIMD extensions and `np.partition`'s times, so a run's log tells the runners apart.
- The first paint of CJK, Hangul or emoji text in a session no longer stalls: the main window
  finds their fallback fonts while it is built, before it takes input (56-58 ms once on the
  development Mac). That paint was the macOS memory session's largest stall on CI, one cells
  paint of `/table` taking 235.4-257.9 ms (CI runs 21 and 24; 31-93 ms on the development Mac,
  120.4 ms on CI's Windows runner).
- Symbols such as `★` and `✓` after Latin or Chinese text no longer search for a font in the
  first paint that shows them: that search too now happens while the main window is built. Qt
  looks for fallback fonts per script, on Windows through every installed font for Latin text,
  and the start-up sample had symbols after Korean text only. It is a possible cause of a freeze
  of 151.1 ms in CI's Windows memory session (CI run 40, limit 250): two fonts were left to
  search there (CI run 41).
- The first plot of a session freezes the window for a shorter time: the plot's view is built in
  an event-loop pass of its own, no longer in one go with the tab switch, the layout and the
  drawing. On the development Mac, slowed down as CI's macOS runner is, the longest freeze went
  from 60.4 to 43.2 ms in a fresh process (medians of 5). On CI that freeze was 160.7-179.8 ms in
  three P4 misses on macOS (CI runs 30 and 42, p99* 105.8-124.9 ms, limit 100).
- The plot's data is read only once its view is built, and the view's code is loaded in the
  background after the start, no longer by the first plot. Since the view was built in a pass of
  its own, the read could start first and compete with the build: on CI's Linux runner the
  longest freeze of the memory session's first plot was 119 ms (CI run 44), against 55-58 ms
  before. On the development Mac, slowed down as CI's macOS runner is, it went from 49.0 to
  31.4 ms (medians of 8).
- Opening a large dataset whose chunks are all written no longer lists them first: 16 chunks are
  looked up instead, and only a dataset with unwritten ones is listed. For 400,000 chunks the
  listing called back into Python 65,536 times and was then thrown away, which held the UI
  thread up (CI's Linux runner: R10 p99* 36.6-106.6 ms in CI runs 26-32, limit 100).
- The window no longer waits through several pauses of the reading thread beside a burst of small
  reads. That thread pauses every 20 ms to let the window work, but on a slow processor a pause
  could end before the window had had its turn. Now it lasts until then, for at most 4 ms. On
  CI's AMD EPYC 7763 runners, where R5 missed its limit of 100 ms in CI runs 26 and 44 (p99*
  161.7 and 126.1 ms), the worst of 16 runs went from 123.7 to 15.9 ms.
- Selecting an object no longer freezes the window for as long while its plot is built. The Info
  panel built all its rows again for each fact that arrived and laid them out once per label;
  now it keeps the rows it can and lays them out once. Two event filters that saw every
  event of the whole app now only see the few they are for. On CI's AMD EPYC 7763 runners, where
  P4 missed its limit of 100 ms in CI run 44 (p99* 101.7 ms), the worst of 24 runs is 47.5 ms,
  against 118.1 ms on the main of that run.
- Saving a setting no longer holds the window up while the disk is busy: a thread of its own
  writes the settings file. Until now the UI thread wrote it, flushed to the disk, whenever a
  setting changed (the tab shown, an export's options), and again 250 ms after a file was opened.
  Beside a large export that is the likely cause of the freezes of 233.0-682.1 ms in CI's Windows
  memory session (CI runs 24, 26 and 38).
- Task progress in the status bar comes at most every 250 ms on Windows too: the throttle used
  `time.monotonic`, which steps by 15.6 ms there under Python 3.12, so an update could come one
  step early (234 ms apart; CI run 18).

#### Changed

- CI's experimental Intel macOS test leg (pushes to `main` and manual runs) has 120 minutes; it
  ran out of the test job's 60 in its first run (CI run 17).
- The responsiveness tests' stall lines give the UI thread's CPU time over each stall, which
  tells a UI thread busy in C++ from one that got no CPU when its Python stack shows only the
  event loop (CI run 21's macOS stalls of 140-360 ms).
- CI's macOS memory session waits until the runner's 1-minute load is at most 4 (checked every
  15 s, for 10 minutes at most) and starts either way, its limits unchanged. Both its CI runs
  so far (17 and 21) started on a runner still busy (load 48-55) and missed the 250 ms gap
  limit in stalls such as a 257.9 ms grid paint that otherwise takes at most 3.5 ms. Started
  quiet (CI run 24), it still missed in that paint: the first CJK paint, fixed above.
- The memory session's stalls say what held them, as the responsiveness tests' do: the garbage
  collector's passes, the I/O thread's share, how late the stall sampler woke and the UI
  thread's CPU time (not its stack, which the sampler reads there no more after the session
  crashed once in CI run 27). Its failure message names the longest stall. CI's Windows
  session missed its gap limit twice with almost no UI work in the stall (CI runs 24 and 26:
  682.1 ms in the CSV export, 624.9 ms in the plot's scan of `/table`). They also give the
  readings of the two processes below: CI's macOS session stalled for 301.0 ms with the sampler
  on time and 2 ms of UI CPU (CI run 34).
- A failed macOS CI job uploads the crash reports macOS wrote during it, so a test process
  that crashes leaves its native stack (CI run 27's bus error left only its Python one).
- The responsiveness tests' stall lines say how late a second process woke, which tells a runner
  that paused everything from a UI thread that waited while it held the GIL: macOS stalls of
  296.0 and 366.3 ms in R7 and 228.8 ms in R3 (CI runs 27, 29 and 30) read the same either way.
  They also say how long a third process, of the tests' own priority, waited for the CPU: in CI
  run 33 the second one was on time through a 387.5 ms stall, which a thread that got no CPU
  and one blocked while holding the GIL both explain.
- A timing test that misses a limit while the runner gives the tests no CPU is measured once more
  against the same limits: the third process waited 15 ms or more for the CPU during the miss
  (28.0-236.2 ms in CI run 38's three macOS misses, at most 3.5 ms with the CPU free). The second
  reading counts, every repeat is reported, and any other miss fails at once.

### Milestone 6: Ship

The last milestone: installers for macOS, Windows and Linux built in CI, file associations, an
app icon, optional signing and notarization, the performance report and a README with
screenshots. It delivers what Milestones 2-5b deferred to it (installers, file associations,
`LSEnvironment`, the PyInstaller spec that keeps pyqtgraph's Qt modules, signing, the
performance report as a release artifact and README screenshots). The release version is 0.1.0;
no tag has been cut yet. CI was brought up on GitHub's runners in December 2026 (the repository
is public); the release workflow builds and tests all four installers there
(`docs/PERFORMANCE.md`, *CI targets*).

#### Added

- **Installers for four targets**, each made from one PyInstaller one-folder bundle
  (`packaging/tinyh5.spec`) by `scripts/build_release.py`:
  - macOS: a disk image per architecture, `TinyH5-<version>-macos-arm64.dmg` (Apple silicon) and
    `TinyH5-<version>-macos-x86_64.dmg` (Intel), each holding TinyH5 and a link to Applications;
    macOS 12 or later. Each is built for its own architecture (no universal2 app).
  - Windows: `TinyH5-<version>-windows-x64-setup.exe` (Inno Setup; Windows 10 version 1809 or
    later). It installs for the current user without an administrator prompt, or for all users
    when chosen in its dialog or with `/ALLUSERS`, adds a Start-menu entry and, on request, a
    desktop icon, shows the MIT licence, closes a running TinyH5 before updating, and its
    uninstaller removes everything it added.
  - Linux: `TinyH5-<version>-linux-x86_64.AppImage`, built inside the `manylinux_2_28` container
    (glibc 2.28) for desktops with glibc 2.31 or later. hdf5plugin's Linux filter libraries
    arrive with 171 MB of debug sections; the build strips those (`strip --strip-debug`).
  - The bundles leave out the Qt modules and translations TinyH5 does not use, the tests and the
    fixtures: on this Mac the app is 133.7 MiB (357 files) and its disk image 41.1 MB, within the
    limits of 150 MiB and 50 MB.
- **The installed app behaves as the source app.** The background worker still starts as a
  separate process without Qt (TinyH5's own PyInstaller runtime hook replaces PySide6's, which
  imported Qt into every process); hdf5plugin's twelve compression filters load in the window's
  process and in the worker; logs, crash logs, settings and the plot cache stay in the same
  per-user folders, and nothing is written into the install folder, which may be read-only
  (Program Files, a mounted disk image, an AppImage). Files open from the command line, from
  Finder and "Open With" (macOS open-document events) and by drag and drop as before. On macOS
  the app's `Info.plist` sets `MallocLargeCache=0` for launches from Finder, the Dock and file
  associations (`LSEnvironment`), so they start with the memory policy and never restart; a
  launch of the app's executable from a terminal restarts it once, as a source run does.
- **Programs TinyH5 starts get a clean environment** in the installed app: the browser, the file
  manager and the folder opener (About links, Show Log Folder, Show Licence Files) and the Linux
  desktop-database tools never inherit the bundle's library path, Qt plugin path or PyInstaller
  variables, so they cannot load TinyH5's copies of Qt or of system libraries. The worker keeps
  them (it is the bundle's own program).
- **Self-test**: `TinyH5 --self-test [FILE [/OBJECT]] [--self-test-report PATH]
  [--self-test-shot PATH]` opens FILE (default: the bundled sample) in the real window,
  offscreen, and runs ten phases: the runtime (on macOS the memory policy; in an installed app the
  clean environment for outside programs), the bundled icons, image plugins and licence files,
  the hdf5plugin filters, opening the file, a grid read, the background worker (started, and free
  of Qt), a worker read of one value compared with the window's own reading of it, a plot,
  importing every TinyH5 module, and a clean shutdown. It prints one line per phase, writes a
  JSON report (and with `--self-test-shot` a picture of the window), and exits 0 only when every
  phase passed. It runs in a temporary application folder that it removes, so it never touches
  the user's settings, recent files or cache. From the built app on this Mac, 7 of 7 self-tests
  on `zoo.h5 /filters/zstd` passed, the slowest exiting after 1,554 ms (60 s allowed).
- **Release workflow** (`.github/workflows/release.yml`). It builds every installer on GitHub's
  `macos-15` (Apple silicon), `macos-15-intel`, `windows-2025` and `ubuntu-24.04` runners (Linux
  inside the `manylinux_2_28` container, pinned by its digest), checks each bundle (required
  files, forbidden files, its size, and that every binary meets the platform's floor: macOS 12.0
  and the target's architecture, glibc 2.31 and GLIBCXX 3.4.28, 64-bit Windows), then installs or
  mounts each artifact and runs the self-test from it, offscreen and on the platform's own Qt
  plugin (cocoa; windows; xcb under Xvfb with the GNOME desktop and the GTK theme):
  - macOS: from the mounted disk image and from a copy in a folder named `Apps Ü` (a space and a
    non-ASCII letter), the signature checked, plus a Finder-style launch with a document (the
    memory policy set, no restart, the file opened).
  - Windows: silent per-user and all-users installs into folders named `TinyH5 Prüfung`, the
    registry entries checked after installing, and after a silent uninstall the folder, every
    TinyH5 key and value and every extension key the install created gone.
  - Linux: the AppImage extracted and run in the build container and again on a plain Ubuntu
    24.04 runner, with an `ldd` check of every bundled library and both desktop-integration
    options.
  - It uploads each installer once (already compressed, so stored as is) with its bundle and
    self-test reports and screenshots, then `SHA256SUMS.txt` and `release-report.md` (each
    target's installer and bundle sizes, largest parts, tool versions and self-test phases, also
    shown as the run's summary: the performance report as a release artifact).
  - It runs on version tags `v*`, on demand (with a `sign` choice), and on pull requests that
    touch packaging while they carry the label `release`; artifacts are kept 3 days, 30 for a
    tag. Every action is pinned by its full commit SHA.
- `ci.yml` runs the new `tests/packaging` group, uses `ubuntu-24.04` (`ubuntu-latest` now means
  26.04), and runs its Intel macOS leg and its `memory` job on pushes to `main` and on demand,
  not on pull requests.
- **File associations** from one table (`tinyh5/services/associations.py`). TinyH5 may be the
  default application for `.h5`, `.hdf5` and `.he5`, and is offered under "Open With" for `.hdf`,
  `.nc`, `.nc4`, `.mat` and `.h5ad`.
  - macOS: document types and imported type declarations in the app's `Info.plist` (macOS has no
    type of its own for HDF5).
  - Windows: the program identifiers `TinyH5.HDF5File` ("HDF5 file") and `TinyH5.DataFile`
    ("Scientific data file (TinyH5)"), "Open With" entries for every extension, and the
    installer task "Open .h5, .hdf5 and .he5 files with TinyH5" (checked by default).
    Uninstalling removes every key and value the installer added and keeps another program's
    later choice.
  - Linux: the desktop entry lists `application/x-hdf`, `application/x-hdf5` and
    `application/x-netcdf`; a small shared-mime-info package adds `application/x-hdf5` for
    `*.he5` (a kind of `application/x-hdf`, without a magic rule, so other programs' files are
    detected as before) and a `*.nc4` pattern for NetCDF.
- **Linux desktop integration on request.** Running an AppImage registers nothing: no menu
  entry, icon, MIME type or default. It cannot register system-wide or make itself the default.
  On request, `TinyH5-<v>-linux-x86_64.AppImage --install-desktop-integration` adds, for the
  current user only, the menu entry (with `Exec` = the AppImage's current path), the icons and the
  MIME package, and refreshes the desktop databases; TinyH5 then appears under "Open With" for
  HDF5, HDF and NetCDF files, and the desktop decides the default. Moving the AppImage breaks the
  entry until the option runs again; `--remove-desktop-integration` undoes it. Integration tools
  (AppImageLauncher, Gear Lever) work as with any AppImage. The option never writes
  `mimeapps.list` and never creates a GTK icon cache (one that exists is refreshed).
- **App icon**: original artwork (a rounded tile in two blues holding a white hierarchy: a
  group, two datasets, a table and a line plot; no letters), `packaging/icons/tinyh5.svg`,
  rendered by `scripts/make_app_icon.py` into the window icon (eight sizes), `TinyH5.icns` and
  `TinyH5.ico`; it is the window, Dock and taskbar icon, the bundle and installer icon and the
  Linux desktop icon. `make_app_icon.py --check` compares the committed files with a fresh
  rendering.
- **Optional signing and notarization in CI**, driven by repository secrets (listed in
  `docs/RELEASING.md`):
  - macOS: every binary signed with a Developer ID and the hardened runtime (one entitlement,
    `disable-library-validation`, so users' own HDF5 plugins still load), the disk image signed,
    notarized with an App Store Connect API key and stapled.
  - Windows: `signtool` signs the program, its unsigned libraries, the installer and the
    uninstaller with a code-signing certificate that a step imports into the runner's
    certificate store; no password reaches a command line.
  - Signing runs only on version tags and on manual runs with `sign` chosen, never on pull
    requests. A run with only some of a group's secrets fails, and so does a tag that would sign
    macOS without notarizing it. Without secrets each step prints a notice and the build goes on:
    the macOS app is then signed ad hoc with the hardened runtime and the Windows installer is
    unsigned.
- **Licence files in every installer** (`licenses/`, opened by the About dialog's new "Show
  Licence Files" button in an installed app): `THIRD_PARTY_NOTICES.txt` (each component's name,
  version, licence, files and source), the LGPL 3.0 and GPL 3.0 texts, how to replace the Qt
  libraries (`LGPL-RELINKING.txt`, with the Qt and PySide6 versions and their sources), every
  bundled distribution's own licence files, Python's licence and those of the libraries built
  into the Python runtime (OpenSSL, libffi, expat, SQLite and others, `PYTHON-RUNTIME.txt`), the
  PyInstaller bootloader's, each hdf5plugin filter's and those of the libraries it embeds, Qt's
  own third-party components (`QT-THIRD-PARTY.txt`), and `SOURCES.md` (where each committed text
  came from). The About dialog gains rows for pyqtgraph, colorama, Python, the PyInstaller
  bootloader and the AppImage runtime, and notes on the libraries NumPy, h5py, Qt and hdf5plugin
  bundle.
- **One version number**: the release version lives only in `pyproject.toml`;
  `tinyh5.__version__`, `--version`, the About dialog, the macOS `Info.plist`, the Windows version
  resource, the installer and the artifact names derive from it, and a release tag must be
  `v<version>`.
- **Performance summary at the top of `docs/PERFORMANCE.md`** (`scripts/measure_m6.py`): the
  PROMPT 7 targets with the numbers quoted from the milestone sections (29 rows: 26 meet; 3 miss,
  Milestone 3's uncached thumb storm on `/bigchunk_128m` and Milestone 4's responsiveness
  scenarios P1-P6 and memory-session responsiveness), the shipped app's sizes, start-up and
  self-test phases on this Mac, and, once CI has run, each CI target's sizes and self-tests
  (`--ci-reports`); the hand-written "Milestones 1-5 in brief" follows it, and `measure_m1.py`
  keeps everything above its own title.
  Start-up of the built app on this Mac (`zoo.h5 /dtypes`, medians of 7): the event loop ran
  875 ms after a terminal launch (with its one restart) and 833 ms after a Finder-style launch,
  against 625 ms from source; the background worker was ready after 1,283 and 1,240 ms, against
  850 ms.
- **README rewritten for users** (install per operating system with the first-run steps of
  unsigned builds, usage, shortcuts, limits, building and testing) with four screenshots, light
  and dark (browsing a table, a plot of `/series_1e9`, an image with its colour bar, a whole-file
  search), made offscreen by `scripts/make_screenshots.py` from the ci fixtures; new
  `docs/RELEASING.md` (cutting a release, the secrets, signing and notarization, the CI budget,
  the first CI run).
- **Ship tools** (`scripts/ship/`, standard library only, so a bare Python on a fresh runner runs
  the smoke test): `build_release.py` (build, sign and package one target; `--dry-run` prints
  every command and runs none), `smoke_release.py` (mount or install an artifact, self-test it,
  check the registry or the desktop files, uninstall; `--summarize` writes the release report),
  `check_bundle.py` (required and forbidden files, sizes, and the platform floor read from each
  Mach-O, ELF and PE header). Builds never write into the repository.
- Code: `tinyh5/selftest.py`; `services/runtime.py` answers every frozen-app question
  (architecture rule R18: no other module reads `sys.frozen` or `sys._MEIPASS`);
  `services/associations.py` and `services/desktop_integration.py` (both Qt-free, rule R6);
  `ui/external.py` (the one opener of URLs and folders); `ui/theme/app_icon.py`;
  `app.build_app` builds the window for the app and the self-test alike. `packaging/` holds the
  spec, the runtime hook, the entitlements, the Inno Setup script, the Linux desktop files and
  the committed licence texts.
- On this Mac the arm64 build passed every local acceptance check in a quiet run: the bundle
  check, self-tests from the mounted disk image without the memory variable (each restarted once
  and ran with the policy), from the `Apps Ü` copy and once on the native cocoa platform, the ad
  hoc hardened-runtime signature, and a Finder-style launch with `zoo.h5` as the document (the
  policy set, no restart, the file opened); PyInstaller's cache stayed in the build's work
  folder. A second quiet build, for the measurements above (2026-11-29), gave an app of the same
  size. The final check built it once more from the final tree (2026-12-07, quiet: build 65 s,
  disk image 30 s) and repeated every one of these checks, all passed: the app was again
  140,240,391 bytes in 357 files, and its disk image is the 41.1 MB one quoted above (the same
  app's disk image measured 41,032,407, 41,033,362 and 41,057,663 bytes in the three builds).
  The start-up and self-test medians above are those of 2026-11-29, measured on an app of the
  same size; `docs/PERFORMANCE.md` dates each part's run.
- Tests: **1,186 tests in Milestone 6's new test files**, 671 for its code (the workflows 119;
  the ship tools, packaging files, runtime hook and icon script 378; the desktop integration 37;
  the measurement and screenshot scripts 52; the self-test 11; the version, About,
  outside-program opener and app icon 44; the documentation checks 27; and 3 that run against a
  built bundle named in `TINYH5_BUNDLE`) and 515 in the cross-test files of the four integration
  checks (197, 193, 21 and 104), besides additions to the tests of the runtime, the command line,
  the start-up, the architecture rules and the icon generator. The final check's whole-suite run
  (2026-12-07, CI's three steps, every cross-test file included): 14,238 passed, 15 skipped on
  this OS, 2 strict xfails and 6 failed (14,261 collected). The six failures were the
  `make_icons.py` bug listed under Fixed (three tests) and three statements of `README.md` and
  this entry written before that run (the suite size, the per-check test counts and one word of
  the AppImage text); all are fixed, and every Milestone 6 test file, cross-test files included,
  then passed again with the tests of the modules the fixes touched (1,231 passed, 9 skipped for
  a missing bundle, Windows or Linux tool). pytest now collects 14,295 tests (14,291 without the
  memory and full-profile tests, as CI runs them), after the first CI run's fixes. New: the self-test from source on every
  filtered dataset of `zoo.h5`; the replacement runtime hook run as the bootloader runs it, with
  no Qt module imported; the floor readers on synthetic and real Mach-O, ELF and PE files; the
  licence inventory against the real environment for macOS and Linux; the Windows registry
  checks against a fake registry; the AppImage layout and its `ldd` check on canned output;
  both workflows parsed, with every script call checked against the script's real options;
  `build_release.py --dry-run` for every target with all secrets set and none printed; the
  documentation's links, quoted options, shortcut table, job and step names and quoted
  measurements against the files, programs and generated report they describe.

#### Changed from the specification

- **`.nc`, `.nc4`, `.mat`, `.hdf` and `.h5ad` are "Open With" associations, not defaults**
  (PROMPT 4.1 lists `.nc`, `.nc4` and `.mat` among the operating-system associations):
  NetCDF-3, HDF4 and MAT v5 files cannot be opened, so TinyH5 never declares itself their
  default; only `.h5`, `.hdf5` and `.he5` may be.
- **Windows 10 means version 1809 or later** (Qt 6.9's floor); the installer refuses older
  versions.
- **An AppImage registers file types only when asked** (`--install-desktop-integration`, for the
  current user).
- **The Linux floor is met by building on glibc 2.28** (manylinux_2_28), but Qt 6.9's own
  reference distributions start at RHEL 8, Ubuntu 22.04 and Debian 11 (preview): glibc-2.31
  systems such as Ubuntu 20.04 run the AppImage but are outside Qt's tested set.
- **The installers are unsigned unless certificates are added.** Buying an Apple Developer ID,
  creating the App Store Connect API key and choosing a Windows signing service are the user's
  (`docs/RELEASING.md`). Unsigned macOS builds are signed ad hoc with the hardened runtime;
  Gatekeeper asks the user to allow them.
- **Windows signing covers a certificate delivered as a PFX file only, and no publicly trusted
  one can still be valid.** Since 2023-06-01 the keys of publicly trusted code-signing
  certificates live in hardware modules and are no longer issued as PFX files, and the last
  certificates issued before then (valid for at most 39 months) expired by 2026-08-31. The wired
  path therefore signs only with a certificate of the user's own certificate authority, which
  SmartScreen and Smart App Control do not trust. Public Windows signing needs a cloud signer
  (Azure Artifact Signing, DigiCert KeyLocker, SSL.com eSigner), the user's account and a
  `signtool /dlib` variant, which `docs/RELEASING.md` describes but the workflow does not wire;
  until then the Windows installer is unsigned.
- **The AppImage is not signed** (appimagetool's GPG signing is not used).
- **Only the disk image is notarized and stapled**, not the app inside it (one notarization per
  release).
- **The disk image has no background picture or icon layout**: a plain window with TinyH5 and an
  Applications link.
- **Qt's own third-party components** (PCRE2, double-conversion, HarfBuzz, FreeType, md4c and
  others inside the Qt libraries) are covered by one committed `QT-THIRD-PARTY.txt`, generated
  once from the `qt_attribution.json` files of the qtbase, qtsvg and qtwayland 6.9.3 sources: a
  superset of what the bundle links (PySide6's wheels ship no licence texts). A Qt update
  regenerates it by the steps in `packaging/licenses/SOURCES.md`.
- **On Windows `--help` and `--version` print nothing**: `TinyH5.exe` is a windowed program
  without a console. About shows the version, and the self-test writes its report to a file.
- **Release builds run on version tags, on demand and on pull requests labelled `release`**,
  not on every push to `main` or every pull-request push: a release run uses two macOS runners,
  and a private repository's included CI minutes cover only a few runs a month
  (`docs/RELEASING.md`).
- **The macOS x86_64 app and every Windows and Linux installer are built and tested in CI
  only**: this Mac builds and tests `macos-arm64` alone (no Rosetta build, no Windows or Linux
  machine, no Docker).
- **colorama ships, with its licence and an About row**: pyqtgraph 0.14.0 requires and imports
  it, so every bundle carries it.
- **Qt for Python's Windows wheels carry Qt's commercial terms** (`LicenseRef-Qt-Commercial.txt`),
  which TinyH5 does not use and does not ship: PySide6 and shiboken6 are always listed under the
  LGPL 3.0 with the Qt texts.
- **The Linux AppImage carries more licence texts**: ICU 73.2 (part of Qt's Linux libraries),
  libaec 1.1.4 (h5py's Linux wheel bundles it for SZIP), the AppImage runtime's (libfuse under the
  LGPL 2.1, squashfuse, zstd, zlib, mimalloc 2.1.7 and musl), and the licences of the system
  libraries taken from the build container (the X11 and Wayland helpers, xkbcommon, D-Bus,
  zstd), read from their packages at build time into `licenses/linux-system/`; a package that
  lists no licence file fails the build unless its text is committed as
  `packaging/licenses/linux-system/<package>/` (then shipped, on Linux only, for that package).
  The Linux Python runtime also contains Berkeley DB 6.0.19 (Sleepycat licence), named in
  `PYTHON-RUNTIME.txt` with where its source can be obtained.
  About's HDF5 row says that h5py bundles zlib on macOS and Windows and libaec on Linux, and its
  Qt row that the Linux installers include ICU.
- **The Windows bundle leaves out Qt's software OpenGL renderer** (`opengl32sw.dll`): TinyH5
  never creates an OpenGL context, and the file had no licence text.
- **The 16 and 32 pixel images of the macOS icon are stored as ARGB data, not PNG**: macOS 26's
  icon services (Finder, the Dock) drew the PNG forms as noise. Apple's own `iconutil` writes
  those sizes the same way.
- `.gitattributes` keeps the licence texts, the icons and the Linux files byte for byte on a
  Windows checkout.
- **The Finder-style launch check runs on the native cocoa platform** (a real window for a few
  seconds that closes by itself), in CI and locally: only Qt's cocoa plugin turns the system's
  open-document event into a file-open event; offscreen, the file never arrived.
- **Desktop integration refreshes a GTK icon cache only when one exists**, and never creates one:
  a cache TinyH5 created would hide icons other programs later add, and it would outlive
  `--remove-desktop-integration`. Installing or removing icons renews the icon folder's time, so
  running programs look again.
- **The AppImage's top-level desktop entry carries `X-AppImage-Version=<version>`**, which
  appimagetool adds; the smoke test accepts exactly that one line beyond the committed entry.
- **The bundle report is written as soon as the bundle passes its check** and rewritten with the
  installer's size, so a failing installer, signing or notarization step still leaves the report
  for the upload.
- **Texts the specification did not give**: `Note: <tool> failed; the file types appear after
  your next log-in.` when a desktop-database tool fails; `Desktop integration failed: <error>`
  (exit 1) when a file cannot be written or deleted or the AppImage's folder name is not UTF-8
  text; the self-test's last line `Self-test failed: report (could not write <path>).` when its
  report cannot be written.
- **The release workflow is stricter than specified**: uploads and later smoke steps also run
  after a failure, checkouts keep no credentials, keychain passwords go to `security` on standard
  input, and the `version` job also checks that the version in `pyproject.toml` is written in its
  canonical form.
- **The performance summary files the memory session's responsiveness rows under the
  responsiveness target** (PROMPT 7 defines that test as the watchdog during the scripted
  session), so Milestone 4's session miss is listed there; every peak-memory row meets.
- **The `plot-dark` screenshot hides the Inspector**, so the plot is wide enough for its
  nine-digit row-axis labels.
- `measure_m6.py` also takes `--fixtures DIR` and `--work DIR`, and its `bundle` part fails when
  the bundle fails its check.
- **A plot's view answer that arrives after the range moved on is drawn while it covers the
  view** (Milestone 4's 3.6 #6 drew only an answer for the current range): where the view's
  round trip is longer than the time between wheel events (CI's Windows runner: about 13 ms
  against 10), every answer was late and the plot refined only once the storm paused. It is
  drawn on the same pixel grid where it is finer than what is drawn, never over an exact view,
  and the current range is asked next. **While the view grows in steps** (zooming out: two
  steps in a row, each at most `AHEAD_MAX_FACTOR`, 2×) faster than the answers come, that next
  range is asked ahead, grown about the zoom's anchor by the steps one round trip spans plus
  one (at most `AHEAD_MAX_STEPS`, 4), so that its answer covers the view it arrives in; it is
  drawn as a late answer, and once the view stops growing its own range is asked.

#### Fixed

- `scripts/make_icons.py` (Milestone 2) took `--help` for its output folder and wrote its 30
  icons into a folder named `--help`; it now has a real command line
  (`make_icons.py [-h] [outdir]`). The documentation checks, which run every script the docs
  name with `--help`, run it in an empty temporary folder.
- `.gitignore` hides the release workflow's output folders (`dist-release/`, `smoke-report/`,
  `release/`), so a workflow command repeated locally leaves no installer or report for a
  commit to pick up.
- A scatter plot (Milestone 4) drew its points into its cached image three times as it opened:
  the panel pushed the same points again and each push counted as new, and the left axis
  widened for its new tick texts only after a frame was drawn. 200,000 points take 70-110 ms a
  render on CI's Windows runner. Now the same points change nothing and the axes are sized
  and laid out when the ranges are set.
- A series on the right Y axis (Milestone 4) could be drawn one device pixel off in X against
  the left axis' series: the right view took the main view's bounding rectangle, half a pixel
  larger than its box.

#### Deferred

- Not in Milestone 6: a Windows on ARM, Linux aarch64 or universal2 macOS build (PROMPT names
  x64, x86_64 and two separate macOS builds).
- Not planned: Flatpak, Snap, `.deb`, `.rpm`, `.pkg`, MSI, Homebrew, winget or Chocolatey
  packages; automatic updates; a single-instance mode (Windows and Linux start one process per
  opened file; macOS sends later opens to the running app); publishing a GitHub Release or
  uploading anywhere but the workflow's artifacts (a draft release from tag builds would need
  write access to the repository's contents).
- After the project, as the user decided: the worker's search throughput (Milestone 5b's first
  known limitation), the Milestone 3 and 4 reviews, and Milestone 5b's open questions (the
  10,000-result cap, attribute matching by default, non-standard CF calendars, matching
  variable-length attribute values, memory messages that name the Settings dialog).
- Still waiting for the user's decision from earlier milestones: shortening
  `docs/ARCHITECTURE.md` to two pages, the one-time CJK fallback-font pause, the 100,000-column
  copy pause, P2's strict miss, the overlapping plot X ticks and Milestone 5a's known limits.
- Questions for the user before the first release: the bundle identifier `org.tinyh5.TinyH5`
  uses a domain nobody in the project owns (if one is available, change it before the first
  signed release: a later change resets macOS privacy permissions, and the Windows installer's
  `AppId` must stay); the publisher name "TinyH5 project" in the Windows installer; whether the
  `associate` task stays checked by default; running the release workflow on every push to
  `main` now that the repository is public; the first release number (0.1.0 or 1.0.0; a change
  needs `uv lock`); Windows signing through a cloud signer, and which; and dropping Qt's unused
  QtNetwork framework.

#### Known limitations

- **Only `macos-arm64` was run by hand, on this Mac.** The other three installers are tested
  only by the release workflow on GitHub's runners (release run 11, `docs/PERFORMANCE.md`, *CI
  targets*): every size within its limit (installers of 41.5 MB for macOS arm64, 49.8 MB for
  macOS x86_64, 39.6 MB for Windows and 80.5 MB for Linux), the self-tests offscreen and on
  cocoa, Windows and xcb (1.2-12.2 s each, and 28.6 s once on the Intel Mac runner), the
  per-user and all-users Windows installs, the LaunchServices launch with a document on both
  Macs (blocking since it passed) and `ldd` on a plain Ubuntu 24.04. Not checked by CI: whether
  the AppImage runtime sets `APPIMAGE` when it runs extracted (the desktop integration of an
  extracted AppImage).
- **Windows**: `--help` and `--version` print nothing (a windowed program). Windows 10 and 11
  keep the user's own default app over the installer's `associate` task and may ask once "How do
  you want to open this file?".
- **The bundled app's worker is ready later than a source run's**: on this Mac (medians of 7,
  under heavy swap) the worker was ready 409-411 ms after the event loop started, against
  220 ms from source, and the event loop ran 833-875 ms after launch, against 625 ms. These are
  runs of the built app; the disk image was measured for its size only.
- **macOS: a launch of the app's executable from a terminal restarts it once** for the memory
  policy, as a source run does; Finder, Dock and file-association launches do not
  (`LSEnvironment`). A Finder launch that misses `LSEnvironment` (a stale LaunchServices
  registration) runs without the memory policy rather than restart and risk losing the file it
  was asked to open; the log says so.
- **Unsigned builds need the user's consent once**: macOS 15 and later ask for "Open Anyway" in
  System Settings > Privacy & Security (or the quarantine attribute is removed with
  `xattr -dr com.apple.quarantine /Applications/TinyH5.app`); Windows SmartScreen asks for
  "More info > Run anyway". **Windows 11's Smart App Control, when turned on, blocks an unsigned
  TinyH5 outright** and allows no exception for one program: such users need a signed build or
  must turn Smart App Control off (older Windows 11 versions turn it back on only by a reset).
- **Only the disk image is notarized and stapled**: an app copied to Applications and first
  opened offline has no stapled ticket, so Gatekeeper must check it online at that first launch.
- **Replacing the Qt libraries in a signed macOS app invalidates its signature**;
  `LGPL-RELINKING.txt` says to re-sign it ad hoc.
- **The bundle keeps QtNetwork's unused framework** (nothing links it, and dropping a Qt library
  by name risks a load failure) **and the QtOpenGL bindings** that pyqtgraph imports.
- **Where TinyH5 is the only application that lists a type** (a Linux desktop without another
  HDF or NetCDF viewer; a Mac with no other application for an "Open With" type), the desktop may
  pick it implicitly for HDF4, NetCDF-3 or MAT v5 files, which it then reports as not supported.
  TinyH5 never declares itself their default.
- **The AppImage takes glib, fontconfig, freetype, harfbuzz, libpng, graphite and the X11 and
  OpenGL libraries from the system**, as every desktop with glibc 2.31 provides them; the
  bundle report lists the 26 container packages whose libraries are bundled and the 12 libraries
  left out, and on a plain Ubuntu 24.04 `ldd` finds every library of the bundle's 156 binaries.
  Where FUSE is missing, it runs with `APPIMAGE_EXTRACT_AND_RUN=1`.
- **A PySide6 or h5py update that brings another ICU or libaec version fails the Linux build**
  until the matching licence text is committed and `ship.licenses.LINUX_NATIVES` records the new
  version (the build checks their versions); a container library whose package holds no licence
  file fails it too, until its text is committed as
  `packaging/licenses/linux-system/<package>/<file>`.
- **The release report (`release-report.md`) leaves out the Ubuntu 24.04 smoke run's
  self-tests**; they stay in that run's own artifact (`smoke-linux-ubuntu-24.04`).
- **A self-test ended by its timeout** leaves its `tinyh5-selftest-*` and `pymp-*` folders in
  the temporary folder (no process keeps running). The ship tools' JSON reports can leave a
  `.tmp` file beside them when the final rename fails (the run fails anyway, and the file is
  uploaded with the installer).
- The Windows installer compiler may echo the signing command line, which holds a custom
  `WINDOWS_TIMESTAMP_URL`; GitHub masks registered secrets in logs (to be checked on the first
  signed run).
- **Viewer issues seen in the screenshots** (not changed in Milestone 6): the plot's row-axis tick
  labels run into each other when the plot is narrow and the row numbers have nine digits, and
  the image colour bar's top value label is cut in half at the widget's top edge. The committed
  screenshots show a `/tmp/tinyh5-screenshots-<random>/…` path in the Inspector's
  "Copy as code".
- **P2 (the zoom-and-pan storm on `/series_1e9`) still misses its strict limit** of 100 ms from
  an event to its served frame: on this Mac the slowest wheel event took 118.5-198.0 ms in the
  runs of 2026-12-10. CI runs the timing tests with relaxed limits (500 ms for P2); Linux
  passes P2 with room (128.2 ms, CI run 10), macOS with less (378.0 ms), and Windows passed in
  CI runs 9 and 12 (439.5 and 290.6 ms) and missed in CI run 11 (526.1 ms): a view's round
  trip there (a view job of 11.4 ms and 7.7 ms until its answer is handled, medians) is longer
  than the 10 ms between wheel events. Late view answers are now drawn when they cover the view, and while zooming out
  the range is asked ahead of the view (Changed from the specification): here, with each view
  job slowed by 9 ms, P2's slowest wheel event went from 329.0-347.6 ms to 232.5-238.8 ms; CI
  has not yet run it. A drag's late answers never cover the view. The limits are unchanged.
- Every timing in `docs/PERFORMANCE.md`'s tables is from macOS arm64 (an 8 GB Apple M1 under
  heavy swap); CI records its own runs only in each run's test results. CI's macOS runner runs
  its jobs with their QoS clamped to `utility` (each macOS run's report header names it, since
  CI run 14), whose timers macOS lets fire tens of milliseconds late, so the macOS timings CI
  records, P2's included, are those of a clamped process. The Linux `memory-cap`
  job passed in CI run 10 (both sessions under a 768 MB cgroup without swap: peaks 466.6 and
  477.5 MB against limits of 556.0 and 544.8 MB); the macOS and Windows `memory` jobs run only
  on pushes to `main` and have not run yet.

### Milestone 5b: Whole-file search, command palette, Settings and adapters

The second part of Milestone 5 ("Breadth"); Milestone 5a is below.

#### Added

- **Whole-file search** (Edit > Search Whole File… ⇧⌘F / Ctrl+Shift+F; the row
  "Search whole file for “q”" under the tree's filter field, or ⇧Return in the filter; the tree's
  context menu): the **Search Results** pane under the tree (View > Show Search Results ⌥⌘4 /
  Alt+4; hidden until first used, its height remembered) searches the whole file of the current
  selection in the background worker, groups the tree has not loaded included, and lists the
  results as they are found, at most 10 updates a second. Each row shows its kind's icon, the name
  with the matched characters highlighted, the parent path and what matched. Link names are matched
  case-insensitively as a substring, or as a glob when the query holds `*`, `?` or `[`; a query
  holding `/` is matched against the whole path. The pane's Options menu (remembered, off at first)
  also matches attribute names and fixed-length text attribute values of at most 4,096 bytes.
- **Every hard link is a result**, so two links to one dataset are two results. Soft and external
  links are found by their own names (" → soft link", " → external link") and never followed; the
  search never opens another file. A link back to an ancestor (" (cycle)") and a group already
  searched through another hard link (" (already searched)") are listed and not walked again, so
  hard-link cycles never repeat. Groups of millions of links are searched in steps that resume at
  the link reached; the search holds only link names (at most 4,096 levels deep, 16 MiB of walk
  state and 100,000 recorded addresses of multiply-linked objects) and never reads a dataset value
  or a variable-length attribute value.
- Results are capped at 10,000 (or 8 MiB) with a banner asking to refine the search. Stop, Escape
  or the task's Cancel ends a search at once and keeps its results; groups that cannot be read are
  counted in a banner with Details and Copy; closing the file clears its results, and a refresh, a
  change on disk or a worker restart ends the search with a message and Search Again, keeping its
  results. Return or a click on a result selects it in the tree, loading groups and pages on the
  way (a link deep in a group of millions included), and keeps the focus in the list, so Down and
  Return walk through the results; the list's menu has Show in Tree and Copy Path, and Copy (⌘C /
  Ctrl+C) copies the selected paths. Tree pages and other urgent background requests are answered
  during a search (25.5 ms median while wide_group.h5 is searched).
- **Command palette** (⌘K / Ctrl+K, View > Command Palette…, or the "Search commands and objects"
  button at the right end of the toolbar): a panel inside the window with a query field and a
  ranked list of every enabled menu command (with its menu, shortcut and check mark) and Open
  Recent entry, and of every object name the tree has loaded in every open file (with its parent
  path, and its file when several are open). Fuzzy matching ranks prefixes, word starts and
  consecutive characters first; `>` lists commands only, and a leading `/` matches objects by their
  paths. It is driven from the keyboard: arrows, Page Up/Down and Home/End move, Return runs the
  command or selects the object in the tree, and Escape, ⌘K again or a click outside closes it and
  gives the focus back. An empty query lists the session's last 8 picks, then every enabled
  command. ⌘K / Ctrl+K also opens it from text fields, on Linux too, where Qt binds Ctrl+K to
  deleting to the end of the line. Its work runs in turns of about 8 ms, so typing never waits: at
  202,004 loaded names the first results appear 10-18 ms after a keystroke and "t" is fully ranked
  in 66 ms.
- **Settings dialog** (⌘, in the application menu on macOS, where TinyH5 gives the item Qt names
  "Preferences..." the text "Settings…"; Edit > Settings…, Ctrl+, elsewhere; non-modal, one
  window) with the pages General (theme), Memory (Automatic or a custom budget from
  128 MB up to the larger of 512 MB and 75 % of this computer's memory, a warning above half of it,
  and each account's limit and use), Cache (the plot cache's folder with Choose… and Use Default,
  its size limit, its use and Clear Cache…), Data (number formats, and the prefetch: Off, 1, 2 or 4
  screens), Plot (the density threshold and the histogram bins), Image (colormap, contrast, colour
  bar), Export (format, row numbers, column names, folder) and Search (attribute matching). Every
  value is validated, with its message under the field, and applied and stored when the field
  commits it (Return, leaving the field, a toggle); Restore Defaults resets the page shown, and
  values changed elsewhere (the theme, the Data menu, the search options, the plot's bins, the
  image controls, the Export dialog) follow in the open dialog.
- **Settings apply live.** A budget change re-splits the accounts at once, and the block cache, the
  HDF5 chunk caches and the worker shrink to their new limits (2 GiB to 256 MB with 717 MiB of
  block cache trimmed in 11 ms); the status bar's gauge follows. A lower cache limit evicts at
  once, and 0 turns the disk cache off. A new cache folder is checked in the background (created,
  probed for writing, its free space measured); the old folder's cache files are then deleted,
  while files that running scans still write are kept and deleted once committed. Clear Cache… asks
  first. A stored cache folder that is not available at start (an unmounted volume), or whose check
  does not answer within 10 s, gives way to the default folder for the session with a notice.
- **pandas tables** (`pandas.HDFStore` keys in fixed and table format, DataFrames and Series):
  selecting a key's group shows the Data, Plot and Summary tabs for the whole frame as one table,
  with the frame's column names (MultiIndex columns joined with " / "), its index as row labels
  (integers, strings, or timestamps in their time zone), datetime and timedelta columns as times
  and durations in their stored unit, categoricals by label (up to 4,096 categories), and columns
  that pandas pickled as Python objects shown as "not loaded" with the reason (never read, never
  unpickled). The table is read chunk-aligned from the frame's own datasets. Copy, Copy as Code (a
  `pd.read_hdf` snippet), Export (CSV and NPY), Go to Row, column statistics and plots work on it,
  values-block columns included, with the frame's column names in legends, readouts and statistics
  and its index as the default X axis (a time axis for a datetime index). The tree's badge names
  the key ("pandas DataFrame", "pandas Series" or "pandas table", then the count), and the raw
  datasets stay in the tree, one click away. pandas' column-name lists, stored as protocol-0
  pickles, are read by a decoder that accepts literal values only. A key that cannot be shown as a
  table says why on its Summary ("Shown as raw HDF5: …").
- **PyTables tables** (`CLASS=TABLE`): the header tooltips gain each column's PyTables name and
  default (`FIELD_n_NAME`, `FIELD_n_FILL`) and "Indexed (…)" with the index's kind and optimisation
  level; the Inspector and the Summary show "PyTables table · N rows · indexed: …". The raw columns
  and their order are unchanged.
- **NetCDF auxiliary coordinates** (CF `coordinates`): when the row dimension of a 1-D or 2-D
  variable has no coordinate variable, a 1-D auxiliary coordinate of its length labels the rows, a
  time-like one first (`axis` T, `standard_name` time or CF time `units`); every listed coordinate
  is named in the header tooltip ("CF coordinates: …") and in the Inspector ("Coordinates", with
  " · rows labelled by …"). A variable-length `coordinates` attribute is read by the worker, and
  its labels arrive without reopening the grid.
- Settings: `memory/budget_bytes` (0 is Automatic), `cache/dir`, `grid/prefetch_screens`,
  `search/attr_names`, `search/attr_values`, `sidebar/search_sizes`, `sidebar/search_shown` and
  `settings/page`; Milestone 4's `plot/density_threshold` and `plot/cache_cap_bytes` get their
  controls.
- 4 new actions (145 in all): Command Palette… (⌘K / Ctrl+K), Search Whole File… (⇧⌘F /
  Ctrl+Shift+F), Show Search Results (⌥⌘4 / Alt+4) and Settings… (⌘, / Ctrl+,), checked
  conflict-free on macOS, Windows and Linux; ⌘K and ⌘, are no longer reserved. The palette's and
  the results pane's keys belong to them and are not window shortcuts.
- Core: `core.linkwalk` (the resumable link walk of a whole file), `core.adapters` (pure: table
  targets, the literal-only protocol-0 decoder, pandas table plans, CF coordinates) and
  `core.tables` (plans and reads of a table through the Slicer); the Slicer resolves table targets
  and keeps at most 64 plans within the memory budget. Services: the Qt-free `search_types`,
  `search_scan`, `fuzzy`, `palette_types`, `preferences` (every setting's validation) and `tables`;
  `SearchService`; the worker's step job `SEARCH`. UI: `ui/search/`, `ui/palette/`, `ui/settings/`.
  Architecture rule R17: nothing under `tinyh5/` imports pandas, PyTables or a pickle loader, or
  passes `allow_pickle=True`.
- Fixtures: eight pandas variants in `pandas_store.h5` (time zones across a DST change, a table
  without data columns, a categorical, a string index, a table-format Series, MultiIndex rows,
  MultiIndex columns whose blocks are not in column order, an empty frame) and `/netcdf_dsg` in
  `zoo.h5` (fixed- and variable-length auxiliary coordinates); +0.49 MB.
- System tests: the responsiveness scenarios F1 (search while browsing, its tree pages served by
  the worker that the search keeps busy), F2 (the palette at 200,000 loaded names), F3 (a live
  budget change) and F4 (pandas tables); the robustness walk searches every ci file and opens every
  pandas table's Data and Plot tabs with a small CSV export; the memory session gains step 11
  "search whole file" (the worker's search memory back to 0 once it ends, by PING) and step 12
  "pandas table" and checks that the worker grows by at most 64 MB. CI gains an optional
  `perf-m5b` job.
- Tests: **12,876 in CI's selection (12,868 passed, 6 skipped on this OS, 2 strict xfails)**, all
  run as CI's three steps in the review run of 2026-11-26 (10,403, 2,437 and 28 passed; ui 13.5 min,
  peak 1.08 GB). The final integration (2026-11-25) ran 12,314 of them as CI's three steps in 6.8 min (core, services,
  fixtures, system), 12.0 min (ui) and 3.6 min (slow), peaking at 638, 758 and 704 MB (two ui tests
  timed out while the Mac slept on battery and passed when run again), the 553 tests of the
  integration cross-test files separately (2.1 min; 1,006 MB for the one that fills a block cache on
  purpose) and its own 6 new tests in targeted runs. New: the link walk against an independent
  oracle on every ci fixture and on random trees with cycles, soft and external links, plus a
  4,100-level chain and seeded properties (a walk resumed at random points equals an uninterrupted
  one); restart costs modelled up to 10^7 links; the protocol-0 decoder on every pickled attribute
  of the fixtures, every refused opcode, hostile memo references and fuzzing; every pandas key read
  through the Slicer equal to an h5py oracle, also in spawned processes; the palette's prefilter
  never dropping a match (property) and its turns under 16 ms; the search, palette, Settings and
  table views with their exact texts; the real worker's search, cancel and pages; cache moves while
  scans write.
- `scripts/measure_m5b.py` and the Milestone 5b section of `docs/PERFORMANCE.md`, measured on the
  real services and widgets (macOS arm64, offscreen): whole-file searches of wide_group.h5 in
  106 ms (target 1 s) and zoo.h5 in 91.7 ms (0.5 s; 142 ms with attribute names and values, 1 s); a
  Stop answered by the worker in at most 32.1 ms (median per point; 200 ms); a tree page during a
  search in 25.5 ms (50 ms); dense groups at 73,581 links/s (30,000); the palette's first results
  9.85 ms after a keystroke at 202,004 names (50 ms), "t" ranked in 66.1 ms (250 ms) and its masks
  complete in 194 ms (500 ms); a budget change from 2 GiB to 256 MB in 10.6 ms (50 ms); a
  cache-folder move in 3.89 ms (500 ms); table plans in at most 5.31 ms (20 ms) and the first tiles
  of `/fixed` and `/table` in 10.8 and 6.96 ms (300 ms). Three memory sessions with Milestone 5a's
  steps peaked at 0.693-0.740 × the budget above their baselines (allowed 1.15). Old-style search
  throughput through the worker and one palette turn missed their strict targets (*Known
  limitations*).
- Final integration (2026-11-25, alone on the machine, swap 3.4 of 5.0 GiB used, load
  0.95-2.7): the strict responsiveness scenarios F1-F4, I1, I2, S1, E1 and P1-P6 three times each,
  every limit met except Milestone 4's known P2 miss (118-124 ms against 100 ms). F1: first search
  results painted within 175 ms of Return (300 ms), a Stop answered by the worker within 29.1 ms
  (200 ms), tree pages asked during a search, all served by the busy worker, within 49.8 ms
  (150 ms); F2: first results within 16.5 ms of each key at 202,004 names (50 ms), palette turns at
  most 9.06 ms (16 ms); F3: `set_total` at most 0.54 ms, the gauge within 111 ms and the worker
  within 123 ms; F4: first tiles within 60.6 ms (300 ms) and the first plot frame within 93.0 ms
  (1,000 ms). The robustness walk passed. Three memory sessions with all twelve steps peaked at
  0.635-0.721 × the budget above their baselines (allowed 1.15); the search stopped at 10,000
  results after 11,261 links in 97-114 ms with the pane holding 1.68 MB, and the worker's search
  memory was back at 0; the worker grew by 27.4-30.8 MB from step 1 to the end (64 MB allowed).
  A 10-minute soak of searches and table reads through one worker: RSS slope −1.50 MB per minute
  (+1 MB allowed). Measured in `docs/PERFORMANCE.md`, *Milestone 5b notes*.

#### Changed from the specification

- **A search covers one file**, the file of the current selection (the results header names it),
  and a new search replaces the previous one; several files, a part of a file, regular expressions
  and dataset values are not searched. It matches link names (substrings or globs; whole paths when
  the query holds `/`); attribute names and short text values are matched only when asked.
- **Results are capped at 10,000 matches (or 8 MiB)**, with a banner asking to refine the search.
- **Every hard link is a result**: groups are walked once (PROMPT:
  "hard-link cycles are never walked twice"), but each link to them is listed. Soft and external
  links are found by their own names and never followed, so a dataset reachable only through one is
  found by that link's name, not by its target's path.
- **A search shows no percentage**: the number of links in a file is unknown until it is walked, so
  the pane shows the links and groups searched so far.
- **Attribute matching is opt-in** (the pane's Options, or the Search page of Settings) and reads
  attribute names and fixed-length text values of at most 4,096 bytes holding one value;
  variable-length text (h5py's default for `str` attributes) and numbers are not searched.
- **Cancelling a search takes longer than 200 ms** (PROMPT 3) when it resumes deep in a large
  old-style group: the cancel waits for the restart of that group's iteration, 0.2 µs per link
  before the resume point (about 0.4 s at 2,000,000 links, 2 s at 10,000,000).
- **The command palette searches loaded objects only** (like the tree's filter; its empty state
  points to Search Whole File) and **lists enabled commands only** (disabled ones are left out, not
  greyed). It is a panel inside the window, not a separate popup window, so it needs no input grab
  and an input method's candidate window cannot close it.
- **The Settings dialog applies each change as it is made** (no OK or Cancel; Restore Defaults per
  page) and also holds the image, export and search defaults. The memory budget accepts 128 MB up
  to the larger of 512 MB and 75 % of this computer's memory.
- **Moving the cache folder deletes the old folder's cache files** (derived data); files of scans
  running at the move are kept until they are committed, then deleted.
- **pandas tables open on the key's group**; the raw datasets stay in the tree, so the raw view
  needs no switch.
- **Time zones that pandas stores as Python objects are shown as UTC** with the note "Times are
  shown in UTC: pandas stored the time zone as a Python object."; the stored instants are UTC, so
  the times are exact. pandas 3.1 stores every zone of a table-format column that way.
- **A pandas MultiIndex row index, or an index stored as Python objects, is shown as row numbers**
  with a note; MultiIndex columns are named by their levels joined with " / " (a missing level is
  empty). A table-format frame with several index columns uses the first as row labels and shows
  the others as columns.
- **Columns that pandas pickled as Python objects are refused, not decoded**: CSV writes their
  fields empty and NPY refuses them.
- **Categorical labels are shown for at most 4,096 categories** of numbers or fixed-width strings;
  larger or variable-length category sets show their codes with a note.
- **Frames of more than 100,000 columns or 256 block datasets, frames whose label datasets exceed
  4 MB, and key groups of more than 1,024 links are shown as raw HDF5**, and the Summary says why.
- **PyTables tables are annotated, not reshaped**: their columns and order stay; PyTables
  attributes other than `CLASS`, `FIELD_n_NAME`, `FIELD_n_FILL`, `NROWS` and the index group appear
  only in the attribute list.
- **Auxiliary coordinates label rows only** (not columns or sliders), and only 1-D ones; 2-D
  auxiliary coordinates (curvilinear grids) are listed, not drawn. Coordinate variables (dimension
  scales) stay the first choice.
- **An idle worker is not recycled** (deferred since Milestone 2 for lack of a measured need): the
  memory session checks that the worker grows by at most 64 MB (it grew by 27-31 MB), and a
  10-minute soak of `measure_m5b.py` measures its growth rate (−1.50 MB per minute against the
  +1 MB that would reopen the question).
- Repeated or empty pandas column names are told apart by their position ("u", "u (2)",
  "column (3)").
- A pandas table without rows (pandas keeps one-value placeholder datasets for it) offers nothing
  to plot and no statistics.
- The lookup of a variable's CF coordinates makes at most 512 link checks and stops after 50 ms;
  names still unresolved then label nothing (real files take about 1 ms).
- The Plot tab's series panel lists the first 1,024 columns of a wider table; the grid's Plot
  Column and Plot Selected reach every column.
- Prefetch (Settings > Data) sets how many screens of rows are read ahead; columns keep
  Milestone 3's one screen, and Off turns both off.
- The budget field switches to Custom only when it was edited: leaving it untouched keeps
  Automatic, while typing the value shown and pressing Return sets it as a custom budget.
- Error states wrap long names and paths inside their text (with zero-width break points; Copy and
  the accessible texts keep the original text, a label's own right-click Copy keeps the break
  points), so a long path no longer widens a narrow panel.
- The palette leaves the field it was opened from as it was (its selection, or an edit in the
  breadcrumb). ⌘K pressed while the palette's list has the focus moves the focus to its field
  without selecting the query.

#### Fixed

- A status-bar notice could vanish when a hover status tip arrived just after it (for example
  "Open... (⌘O)" from the toolbar under the pointer when the Export Data dialog closed and a
  small export finished within milliseconds): Qt hides the status bar's notice area while it shows
  a tip, and the notice stayed hidden until the pointer moved; a tip that arrived just before a
  notice was painted under it. A shown notice now keeps the message area and the tip is dropped,
  whichever comes first; with no notice shown, the tips show as before. This made
  `test_the_export_context_of_every_kind_of_grid` fail about half the time when run alone (since
  Milestone 5a); three status-bar tests cover both orders.

#### Deferred

- Installers, file associations, the PyInstaller spec, signing, the performance report as a release
  artifact and README screenshots: Milestone 6 (delivered in Milestone 6, above).
- **Non-standard CF calendars** (`noleap`, `all_leap`, `360_day`, `julian`), which Milestone 3
  deferred to "Milestone 5 with the adapters": not in Milestone 5b; such time variables still show
  their numbers. They need dates that `datetime64` cannot hold ("2020-02-30" in `360_day`), so they
  would be shown as text, not on a time axis; the user decides which milestone takes them.
- Matching variable-length attribute values in a search: not in Milestone 5b. HDF5 cannot size such
  a value before reading it; a bound by the file's size (searching them only in files under, say,
  64 MiB) would make it safe.
- Not planned: searching several files at once, a search scope narrower than the file (a
  "this group" search would be cheap to add), regular-expression queries, searching dataset values,
  and keeping settings anywhere but the INI file (no import or export).
- Waiting for the user's decision: the Milestone 3 and 4 reviews, shortening `docs/ARCHITECTURE.md`
  to two pages, the one-time CJK fallback-font pause, the 100,000-column copy pause, P2's strict
  miss, the overlapping plot X ticks and Milestone 5a's known limits (the 256 MiB `/sparse`
  worker-view refusal, one overview level, no overview disk cache, one CSV dialect); from
  Milestone 5b, the worker's metadata cache during searches, memory messages that name the
  Settings dialog, the 10,000-result cap, attribute matching
  by default, UTC zones read from pickled metadata without unpickling, and grouping several links
  to one dataset in the results.

#### Known limitations

- **Search throughput through the background worker.** Old-style (symbol-table) groups are searched
  at about 120,000-130,000 links per second on this Mac, against strict targets of 200,000 for a
  walk and 150,000 for a search with matches: the worker caps each file's metadata cache at 4 MiB,
  which a large group's name heap outgrows (the same search in process runs at 218,000 links per
  second with HDF5's default 32 MiB). Dense (new-style) groups are searched at about 60,000-80,000
  links per second, because HDF5 looks up every object header by name, so a 2,000,000-link dense
  group takes about half a minute. Raising the worker's cap during searches would trade worker
  memory for speed; the user decides.
- While a search walks deep in a large old-style group, a tree page or another urgent background
  request can wait for one restart of that group's iteration (0.2 µs per link before the resume
  point: about 0.4 s at 2,000,000 links) plus at most 50 ms of walking, so the search still
  progresses under a stream of tree pages (at 400,000 links: 79.5 ms median, 97.8 ms at most).
- In a single old-style group of more than about 15,000,000 links, a Stop that arrives during a
  resume skip (then over 3 s) reaches the worker's 3 s kill: the worker restarts, and other
  background jobs running then (an export, a plot scan) fail with the restart message.
- Groups deeper than 4,096 levels are not entered (they are listed as unreadable: "more than 4,096
  levels deep; not searched"), and a path query with a glob costs time in proportion to each path's
  length.
- Matching attribute names makes a search up to about 5 times slower, because every object is
  opened (1.6 × on zoo.h5, 4.8 × on pandas_store.h5), and with text values up to 11 times;
  variable-length attribute values are never searched.
- The palette knows only the names the tree has loaded, and matches within the first 256 characters
  of a name (with `/`, the last 256 characters of its parent path and the first 256 of the name).
- Palette turns take 8 ms (median), but on this Mac under heavy swap one turn in about 1,100 took
  13-17 ms (16.8 ms once against the strict 16 ms).
- The first Plot of a pandas key (`/fixed` in the F4 scenario) pauses the window once for 55-59 ms,
  within the 100 ms limit but over the 50 ms the scenarios report as stalls; the cause is not
  identified.
- A NetCDF auxiliary coordinate whose `axis`, `standard_name` or `units` is a variable-length
  string is not recognised as time-like; the first listed coordinate labels the rows instead.
- A pandas column whose labels are stored as variable-length strings, or a frame whose metadata
  attributes exceed 1 MB (64 KiB per attribute), is shown as raw HDF5. A key group of more than
  1,024 links is refused only after its links are counted: a hostile group of millions of links
  holds the I/O thread for about 0.4 s, once per file version.
- The PyTables "Table" row and the NetCDF "Coordinates" row appear once the Data tab's grid has
  opened the dataset: a dataset shown first on its Summary tab gets them when Data is shown.
- Memory messages still do not name the Settings dialog: the hint
  "or raise the memory budget in Settings" is shown as the offer of a temporary raise (or left
  out); the budget itself is changed on the Memory page.
- On macOS the application menu's "Settings…" comes from a one-string translation of Qt's own
  "Preferences..." (Qt 6.9.3 holds no other text for that item); it was checked through Qt's
  translation call, not on a screen.
- Cosmetic: the empty frame's integer column shows the placeholder's float64 type (0 rows); the
  plot's X picker shows a pandas time column's stored type (`int64`) while its axis is a time axis.
- A fixed pandas Series whose values and index are both pickled shows as a table of 0 rows rather
  than a refusal (its raw datasets stay in the tree).
- Moving the cache folder clears the old folder in one background job, as Clear Cache… clears the
  current one (about 57 µs per file: 0.6 s for 10,000 files, while other background reads wait);
  temporaries that a crashed worker left in an old cache folder stay there (at most one per scan
  running at the move).
- Conventions that are still being read when a granted raise, its end or Discard Result restarts a
  grid view are not asked for again (from Milestone 3), so such a variable-length attribute (CF
  `units`, `coordinates`) can stay unread until the dataset is selected again.
- Every timing is from macOS arm64 (an 8 GB Apple M1), offscreen; the Linux `memory-cap` and
  Windows `memory` CI jobs have still never run (no remote). Not verified: the palette with a real
  input method typed by a person (the check sent Qt's input-method events), VoiceOver on the search
  pane, the palette and the Settings dialog, and the shortcuts as key events from the operating
  system.
- Architecture rule R17 checks spellings, not behaviour: dynamic forms such as
  `sys.modules["pickle"].loads` or a computed `importlib.import_module` name would pass it (none
  occurs in the code).

### Milestone 5a: Image view, column statistics and data export

Milestone 5 ("Breadth") is built in two parts: 5a, below, and 5b (above).

#### Added

- An **Image** tab, the fourth after Data, Plot and Summary (View > Show Image ⌥⌘3 / Alt+3),
  offered only for datasets that can be shown as an image: datasets marked `CLASS=IMAGE` (a
  fixed-length string attribute of at most 64 bytes), 2-D numeric datasets whose sides are both at
  least 64, 3-D uint8 datasets whose last dimension is 3 or 4 (RGB, RGBA), and stacks: numeric
  datasets of three or more dimensions whose last two are at least 64, with a slider per other
  dimension (step, Play, a typed index, Rows and Columns pickers; Page Up and Page Down step
  through the slices). Booleans, enums, bitfields and complex numbers (Magnitude, Phase, Real
  Part, Imaginary Part; Cycle Complex Part ⌥⇧⌘U / Alt+Shift+Q) count as numbers. A marked image
  that cannot be shown (another rank, a null dataspace, a scalar, text, no pixels) gets the tab
  with its reason and Show Data. 28 datasets of the ci fixtures qualify. When the Image tab was
  the last tab chosen, other datasets show Data and the choice is kept.
- **Pan and zoom:** the wheel zooms about the pointer, a drag pans, Shift+drag zooms to a box, a
  double-click, R or Home fits the image, 1 shows actual pixels (Image > Actual Pixels ⌥⌘Z /
  Alt+Shift+Z), + and − zoom, the arrow keys pan; Zoom In, Zoom Out and Reset Zoom of the Plot
  menu act on the image too. Row 0 is at the top, with exact integer ticks up to 10^10 rows.
  Pixels are square for images up to 16:1; longer or wider images are stretched to fit (Image >
  Square Pixels, per dataset).
- **The pixel value under the pointer** in a readout under the image ("Row 1,024 · Column 77 ·
  0.25"; "≈ 0.25 (mean of 4 × 4 pixels)" when the view is reduced; R, G, B and A for colour
  images). A click, or Shift+arrow from the keyboard, selects a pixel and reads its stored value;
  Copy gives its row, column and value as tab-separated text, and Show Pixel in Data (⌥⇧⌘↩ /
  Ctrl+Shift+Return, or Return on the image) makes it the grid's current cell, slice included.
- **Colours:** Viridis, Magma, Gray and Blue–White–Red (diverging, centred at 0 when the range
  spans 0), with a colour bar (Show Color Bar ⌥⇧⌘G / Ctrl+Shift+G) and Cycle Colormap (⌥⇧⌘K /
  Ctrl+Shift+K). **Contrast:** Auto (the 1st to 99th percentile of the overview), Min to Max (the
  image's exact minimum and maximum), Visible Area (Fit Contrast to Visible Area ⌥⇧⌘V /
  Ctrl+Shift+V) and Custom (typed Low and High); Cycle Contrast ⌥⇧⌘N / Ctrl+Shift+N. NaN and
  infinite pixels are transparent. `CLASS=IMAGE`, uint8 and uint16 images open in Gray, others in
  the colormap chosen last (Viridis at first); colour images are drawn as stored.
- **Large images:** an overview of at most 2,097,152 pixels, each the mean of the finite values of
  its block, is built in the background (on the I/O thread when the image decodes at most 48 MiB,
  else in the worker) with an "Approximate" chip, "Overview 37% built" and the task "Building
  image overview of {name}". Its rows arrive spread over the whole image, so all of it shows
  early; unwritten chunks are filled by arithmetic, never read, so the 10^10 × 10^6
  `/grid_1e10x1e6` builds in 0.23 s. Cancel stops the build and keeps what is built; Build
  Overview Again starts it anew. **Only the visible region is rendered at screen resolution:**
  each view reads its pixels at the display's device resolution (up to 4,194,304 pixels): on the
  I/O thread up to 24 MiB decoded, in the worker up to 256 MiB (streamed band by band), larger
  views from the overview, which the status line says. One request is in flight per image and the
  newest view wins. A worker crash during a build shows a banner with Retry, Details and Copy (the
  build waits for Retry); without the worker, zoomed-in views are read directly and a banner
  offers Restart Background Worker.
- Export Image as PNG… (⌥⇧⌘I / Ctrl+Shift+I) at 2×. The Image menu (between Plot and Help) and the
  image's context menu hold every image command; the image has an accessible name and a
  description of its size, colormap, contrast and status.
- **Column Statistics** (View > Show Column Statistics ⌥⌘S / Ctrl+Shift+S; remembered, off at
  first): a pane under the data grid, also when the grid is below the plot, with the count of
  finite values, the NaN count (+Inf and −Inf in its tooltip), min, max, mean and std of the
  grid's current column, or of the selected columns (up to 8), 300 ms after the target changes and
  only while the pane and the grid are shown. Results come from the plot cache file (at once),
  from arithmetic for unwritten storage, from an I/O-thread scan (at most 48 MiB decoded) or from
  a worker scan whose partial results show as "Approximate · 37% scanned" until they are exact
  (Stop keeps them; Compute Again). A worker scan writes the same cache file a plot does, so a
  later plot or statistics of that column is instant. Times show their mean as an instant and
  their std as a duration; Copy copies the table as tab-separated text.
- **Data export:** Data > Export Data… (⌘E / Ctrl+E), the grid's cell, header and index menus, and
  the copy banner's new Export Selection… (above 100,000 cells) open a non-modal dialog: CSV or
  NumPy (.npy); the selection, a range of rows ("from" and "to" in Go to Row's grammar, `1e9`,
  `50%`, `-1`), or the whole dataset (an N-D dataset's slice, or with NPY all its dimensions; a
  scalar exports its value, null and zero-size datasets a header line or an empty array); CSV row
  numbers and column names. The export follows the grid: its orientation, slice and visible
  columns (hidden columns are left out, and the dialog says how many), and a selection keeps empty
  fields for unselected cells inside its rows and columns, as Copy does. CSV is UTF-8 without a
  BOM, comma-separated with LF line ends and quoted only where needed, holding Copy's
  full-precision texts (times as ISO text, enums by label, references as
  `<dataset at address N>`); NPY keeps the stored types (a structured array named by dotted field
  names for compounds, in native byte order).
- **Exports run in the background worker** on the dataset's chunk grid (one read per band of chunk
  rows, formatted in small steps; unwritten chunks are written from the fill value without a read)
  with a task ("Exporting 'name' to CSV") showing progress and Cancel, and use bounded memory
  whatever the output size: a 1 GB CSV grew the worker by 10 MB. An export writes
  `<target>.<pid>-<id>.tinyh5-part` next to its target and renames it when complete; Cancel, a
  failure or a worker crash deletes it. It stops with a message when its size plus 1 GiB does not
  fit the disk (NPY before writing, CSV after its first band, both again every 256 MiB written),
  and it refuses an open HDF5 file as its target and a target another export writes. When done, a
  notice gives the rows, the file and its size, with Show in Finder (Explorer, File Manager); a
  failure opens a non-modal box with the reason, Copy, and an "Export with a temporary … raise"
  button when memory was the cause. Exports keep running while you browse; closing, refreshing or
  changing their file cancels them, and quitting cancels them without asking.
- Settings: `image/colormap`, `image/contrast` (Auto or Min to Max), `image/colorbar`,
  `image/controls_width`, `image/controls_collapsed`, `grid/stats_pane`, `grid/stats_sizes`,
  `export/dir`, `export/format`, `export/row_numbers` and `export/header`. Per-dataset image views
  (colormap, contrast, levels, view, slice, square pixels) are kept for the session (32 datasets).
- 20 new actions (141 in all), 11 of them with shortcuts, checked conflict-free on macOS, Windows
  and Linux; the image's keys (R, Home, 1, +, −, arrows, Shift+arrows, Page Up, Page Down, Return,
  Escape, Menu) belong to the image itself and are not window shortcuts.
- Core: `core.imaging` (overview and reduction factors, exact block means kept as float32
  differences from an offset, so int64 times and large float64 values keep their variation;
  percentiles; the mapping to 8-bit colour indices), `Slicer.plane_tiles` (a plane's written
  chunks from the chunk index, no value read) and `NodeInfo.class_name`. Services: the image,
  statistics and export services and their Qt-free jobs; the worker runs three new step jobs
  (image overview, image region, export), interleaved with the others as Milestone 4's scans.
- The memory session gains "export 1 GB to CSV" (run when the disk has at least 3 GiB free, and
  required in CI's memory jobs), "image overview and zoom" and "column statistics"; the
  responsiveness scenarios gain I1 (overview and zoom), I2 (stack and contrast), S1 (statistics
  walk) and E1 (export while browsing); the robustness walk also shows each dataset's Image tab
  and statistics and exports a small selection of it. At the final integration (macOS arm64,
  offscreen) I1, I2, S1 and E1 met their strict limits three times in a row: the largest UI gap
  38.5 ms, the first overview frame 45-75 ms after the tab was shown, the detail after the last
  wheel event 2.3-11.4 ms, a colormap change painted within 7.8 ms, the first `/series_1e9`
  statistics 110-119 ms after the scan started, an export's cancel done in 10.7-22.6 ms. The walk
  showed 28 Image tabs (26 drawn, 2 designed refusals), 50 statistics panes and 749 exports. Three
  memory sessions with all seven steps peaked at 0.707-0.729 × the budget above their baselines
  (allowed 1.15; Milestone 4's four steps alone gave 0.594-0.598 that evening); their 1 GB CSV
  took 10.1-12.5 s with the worker at most 20.9 MB above its start (64 MB allowed).
- Tests: 10,610 in CI's selection (10,602 passed, 6 skipped on this OS, 2 strict xfails), run as
  CI's three steps in 5.7 min (core, services, fixtures, system), 10.7 min (ui) and 2.9 min
  (slow), peaking at 747, 699 and 667 MB. New: block means equal brute force for every dtype and
  factor, with exact offsets for int64 times and uint64 near 2^63; overviews and views on the real fixtures read only written chunks (spied);
  every zoo dataset's CSV equals Copy's text; NPY round trips through `numpy.load` (compounds,
  field names beyond Latin-1, headers over 64 KiB, all dimensions); exports, image builds and
  statistics in the real worker, with cancel, restart and kill (no part file left); the canvas
  paints the brute-force colours of real overviews; the panels' states with their exact texts; the
  window wiring. Architecture rule R16 keeps `numpy.lib.format` in one module and bans whole-array
  `numpy.save` / `load` / `tofile`; R13 and R15 cover the image canvas.
- CI: the memory jobs require the export step and print the free disk first; an optional
  `perf-m5a` job runs `measure_m5a.py`.
- `scripts/measure_m5a.py` and the Milestone 5a section of `docs/PERFORMANCE.md`, measured on the
  real services and panels (macOS arm64, offscreen): the first overview frame of a 2048² image
  38.9 ms after the tab is shown (target 400 ms); the worker overview of `/sparse` complete in
  192 ms (1.5 s) and of an 8192² float32 gzip image in 1.48 s; a view's detail painted 13.0 ms
  (median) after the zoom on the 2048² image and within 106 ms on `/sparse` (250 ms); mapping 2^20
  pixels in 2.09 ms (6 ms); frames at 1200 × 800 in 1.66 ms and, on a 2× display, 5.71 ms (16 ms);
  statistics from the cache in 1.41 ms, an I/O scan of three columns in 87.6 ms and the first
  worker result in 112 ms (300 ms); Cancel of an export in 42.7 ms, of a build in 2.40 ms, of
  statistics in 0.66 ms (200 ms); CSV at 29.8 MB/s (mixed fields) and 83.5 MB/s (mostly fill), NPY
  at 71.0 MB/s; the 1 GB CSV in 9.9 s with the worker 10.3 MB above its start (64 MB allowed).
  Every strict target measured is met; three memory sessions with Milestone 4's steps peaked at
  0.536-0.538 × the budget above their baselines (allowed 1.15) at the run before the last wave.

#### Changed from the specification

- **Stacks qualify by shape:** datasets of three or more numeric dimensions whose last two are at
  least 64 get the Image tab with a slider per other dimension (PROMPT 4.6 names `CLASS=IMAGE`,
  2-D ≥ 64 and 3-D RGB): most detector and microscopy stacks, like the zoo's `/images/stack`,
  carry no `CLASS`.
- **The Image tab is the fourth tab, after Summary, and appears only for image datasets** (PROMPT
  5 lists Data, Plot and Image), so it never moves the other three.
- **One overview level instead of several.** The overview holds at most 2^21 block means in
  memory; closer views are read from the stored pixels at screen resolution (the I/O thread up to
  24 MiB decoded, the worker up to 256 MiB); views between the two are drawn from the overview and
  look soft until zoomed in further.
- **Overview pixels are block means** of the finite values, and **Auto contrast uses the 1st and
  99th percentiles of the overview**, not of the stored pixels; the percentiles are fixed (there
  is no histogram or levels control).
- **"Screen resolution" is the view's device pixels up to 4,194,304** and within the display
  budget; larger windows (2560 × 1440 on a 2× display is 14.7 million) are drawn at a coarser
  stride.
- **Long or wide images (beyond 16:1) are stretched to fit** with separate row and column
  reductions, and the status line says " · stretched to fit"; Image > Square Pixels restores
  square pixels. Square, `/grid_1e10x1e6` would fit 0.07 px wide and need about 31 wheel notches
  before a square region showed, and a 10^8 × 128 matrix would get a 781,250 × 1 overview.
- **The readout of a reduced view is a block mean** ("≈ … (mean of 4 × 4 pixels)"); the stored
  value appears when the pixel is clicked, or at 1:1.
- **Column statistics appear in a pane under the grid for at most 8 columns,** computed
  automatically while the pane is shown; the partial label is "Approximate · 37% scanned"
  (Milestone 4's capitalisation); std is the population standard deviation, and there is no median
  or percentile.
- **Statistics are cached only through the plot cache**, one column per scanned dataset: the
  columns found in the cache are exact at once, so repeating a multi-column request scans one
  column fewer each time.
- **Export follows the data grid** (it needs the dataset's grid to have been opened): its
  orientation, slice and visible columns; a selection exports Copy's rows and columns with empty
  unselected cells.
- **Export needs the background worker and 1 GiB of free disk beyond its size.**
- **NPY refuses variable-length strings, sequences, references and pandas object columns** (they
  would need pickled object arrays; hide them or export CSV), and a selection that is not
  rectangular.
- **Cancelling an image build, a view's read or an export takes longer than 200 ms** (PROMPT 3)
  when one chunk decodes longer, or while the export's single `fsync` runs: a cancel that arrives
  during the `fsync` waits for it, and one that overruns the worker's 3 s kill limit ends the
  worker, whose part file the I/O thread then deletes.
- **Nine image commands have no shortcut:** the four colormap and four contrast choices (reached
  through Cycle Colormap and Cycle Contrast) and Square Pixels.

#### Deferred

- Milestone 5b: whole-file search, the command palette (⌘K / Ctrl+K stays reserved), the Settings
  dialog (⌘, stays reserved: memory budget, cache folder and cap, density threshold, image
  defaults) and the pandas, PyTables and NetCDF adapters (delivered in Milestone 5b, above).
- Recycling an idle worker (moved from Milestone 4): still no measured need (the worker's
  footprint stayed at 67-68 MB through Milestone 4's memory session); Milestone 5b decides
  (decided there: not built).
- Installers, file associations, the PyInstaller spec and signing: Milestone 6.
- The Milestone 3 and 4 reviews, shortening `docs/ARCHITECTURE.md` to two pages, the one-time CJK
  fallback-font pause, the 100,000-column copy pause, P2's strict miss and the overlapping plot X
  ticks wait for the user's decision.

#### Known limitations

- **Sharper views through the worker at the smallest budget (256 MB):** views of images with 8 MiB
  gzip chunks (`/sparse`) that decode more than 24 MiB do not fit the worker's 38.4 MB share (its
  open file, a chunk read priced at 24 MiB because the chunk is larger than the worker's chunk
  cache, and a band); they are refused twice and drawn from the overview with the status "drawn
  from the overview (not enough memory for a sharper view)". They stream at a 384 MB budget. Views
  that decode at most 24 MiB are read on the I/O thread and are unaffected.
- Views between the overview and a direct read are soft on images that decode more than 256 MiB
  per view. **Overviews are not cached on disk:** leaving a dataset discards its overview and a
  revisit builds it again (1.5 s for an 8192² float32 gzip image).
- **Pixels more than 3.4 × 10^38 from the image's offset are drawn in the colormap's end colour.**
  Layers hold float32 differences from an offset (the first finite value an image meets, or 0 for
  types that float32 holds exactly), and differences beyond the float32 range are clipped; their
  readout is "≈" until the pixel is clicked. Only images that mix such values with ordinary ones
  are affected.
- Auto contrast of mostly-unwritten images shows the fill value: `/grid_1e10x1e6` is one colour
  (Low = High) and `/sparse`'s written chunks are dots until Min to Max is chosen or the view
  zooms in. Without its overview (no worker), an image's Auto contrast follows each view.
- Chunks that span several planes of a stack are decoded again for each plane shown.
- Not interpreted: `CLASS` stored as a variable-length string (such datasets still get the tab by
  their shape), `IMAGE_INDEXED` palettes (shown with the chosen colormap), plane-interlaced
  truecolor (3, H, W) (shown as a 3-slice stack) and non-uint8 (H, W, 3 or 4) `CLASS=IMAGE` data
  (a plane with a channel slider); 4-D colour stacks (N, H, W, 3 or 4) get no Image tab. The image
  exports as PNG only (no SVG of a raster).
- At 2560 × 1440 on a 2× display a canvas frame takes 16.6 ms median and up to 24.8 ms, so pans
  there do not hold 60 fps on every frame. The column axis's labels can overlap on a narrow
  canvas, and at 1200 × 800 with the tree and the Inspector shown a stack's controls leave about
  140 px of canvas.
- An int64 pixel holding exactly −2^63 counts as missing (NumPy's NaT) in the image's statistics
  but as a value in its block means.
- CSV is written at 29.8 MB/s for a mixed table and 83.5 MB/s for a mostly-fill column (floats
  format at about 2.9 million values per second), so a whole 10^9-value float column, about a
  20 GB CSV, takes about 4-11 minutes.
- Exports of matrices whose chunk rows do not fit 8 MiB (or one chunk) across the exported columns
  decode each chunk once per band; above 16 times the data and 1 GiB the export is refused with
  its estimate ("Exporting these rows would decode about …"). The rule also counts every chunk a
  single column of a large dense matrix with wide chunks touches, so such a column can be refused;
  a smaller range of rows passes.
- Exports of variable-length text shrink their steps to what memory allows; a single row too large
  for the budget fails with the offer of a temporary raise.
- A worker killed after the **shutdown** timeout (quitting while an export's last chunk decode or
  `fsync` runs) can leave a `<target>.<pid>-<id>.tinyh5-part` file next to the export's target; a
  worker that crashes or is killed while the app runs has its part files deleted.
- A matrix whose columns mix "Show Times as Numbers" exports all of them as times unless every
  exported column shows numbers, so its CSV can differ from Copy in those columns.
- NPY files whose header exceeds 10,000 bytes (wide compounds, whose headers list every field)
  load only with `numpy.load(path, max_header_size=...)`, NumPy's own limit.
- CSV has one dialect (comma, LF line ends, UTF-8 without a BOM); a dialect for Excel on Windows
  (CRLF, a BOM) is not offered.
- Statistics of a column of a 2-D dataset decode whole chunk columns (Milestone 4's limitation);
  the mean of nanosecond times carries float64 precision (about 256 ns near 2020).
- Texts with a count of one read in the plural ("1 hidden columns are left out.", "Whole dataset
  (1 values)", "1 selected columns hold …").
- Not verified: the shortcut keys as key events from the operating system through the macOS menu
  bar (the native check typed them as Qt key sequences on the active window, and all 12 fired),
  and VoiceOver on the image and the statistics table.
- Every timing is from macOS arm64 (an 8 GB Apple M1), offscreen; the Linux `memory-cap` and
  Windows `memory` CI jobs, now with the 1 GB export, have still never run (no remote).

### Milestone 4: Plotting

#### Added

- A **Plot** tab between Data and Summary (View > Show Plot ⌥⌘2 / Alt+2; the last tab chosen
  for datasets is remembered). Switching between a dataset's tabs keeps its grid and its plot
  open; leaving the dataset closes both and cancels their reads and scans. Every dataset that
  has nothing to plot (null dataspace, zero size, a scalar, one value, text or other values)
  gets a designed state with its reason and a Show Data button.
- **What can be plotted:** a 1-D dataset; the fields of a compound (every numeric leaf, nested
  ones by dotted name); the columns of a 2-D dataset and one of its rows (**Plot Row**); the
  series of an N-D dataset along the grid's row dimension at the grid's slice; and other
  equal-length 1-D datasets of the same file (**Add Dataset…**, ⌥⌘A / Ctrl+Shift+A: the row
  dimension's scale first, then equal-length siblings among the first 1,000 links, then a path
  field). Floats (float16 to long double, big-endian), integers (uint64 near 2^64 exactly),
  booleans, enums (label ticks), bitfields, complex numbers (Magnitude, Phase, Real Part,
  Imaginary Part), and times and durations (NumPy, pandas, CF `units`, PyTables and HDF5 TIME,
  year 1 to 9999 exact, UTC ticks) all plot; X is the row index, the row dimension's scale or
  any X-capable column. At most 8 series per plot.
- **Entry points:** Plot (⌥⌘L / Alt+Shift+L) and Plot Selected (⌥⇧⌘L / Alt+Shift+S) in the
  Plot menu and the grid's header and cell menus (only plottable columns count), Plot Row
  (⌥⇧⌘O / Alt+Shift+O) in the index menu, Use Column as X Axis (⌥⌘J / Alt+Shift+J), and the
  Plot tab's series panel: X, a checkable Y list (a "Columns" field with Go to Row's grammar
  above 4,096 columns), chart type, complex part, bins, Log X, Log Y, Grid Lines and Legend.
- **Charts:** Line (several series, an optional right axis that series move to only by your
  choice; a banner suggests it when scales differ by more than 1,000×); Scatter while the drawn
  points (rows × visible series) are at most 200,000, above that a **Density** heatmap of one
  series (log colour scale, transparent empty bins, a colour bar), which can also be chosen at
  any size; **Histogram** of one series with bins snapped to the divisors of 72,000 (10-2,400,
  re-binned exactly without reading again), integer-width bins for integers and times, and Log
  Y as the count axis. An X column found unsorted during the scan switches Line to Scatter
  (or Density) with a notice.
- **Large data:** lines are drawn by M4 decimation on buckets of one device pixel column each
  (the view's real mapping, so a decimated curve lights the same pixels as drawing every
  point); a min/max pyramid with levels 64× apart (first, last, extremes with their rows,
  non-finite counts) is built in the background worker together with the column statistics
  and the sortedness check. The first view is a coarse preview of whole chunks spread over the
  whole range (≈ 400 ms of reading, dotted joins between the sampled stretches, an
  "Approximate" chip), refined as the worker's levels arrive every 100 ms. Zoom and pan redraw
  at once from the levels in memory, then the view is read again at screen resolution through
  a single-flight, latest-wins request: raw M4 on the I/O thread when the range decodes at
  most 24 MiB, the cache file's finer levels otherwise, and once the view settles the worker's
  exact M4 for ranges up to 256 MiB. Unwritten chunks and unallocated storage are counted by
  arithmetic, never read: `/contig_200g` (2.68 × 10^10 rows) plots without a read.
- **Plot cache:** the pyramids and statistics of scans of at least 1 s are kept in
  `pyramids/` under the cache folder (`~/Library/Caches/TinyH5` on macOS), keyed by file path,
  size, modification time, dataset, column, complex part and type; at most 1 GiB, a quarter
  per file, never written when the disk would keep less than 2 GiB free, least recently used
  evicted first. A plot reopened from its cache file needs no scan. **Plot > Clear Plot
  Cache…** empties it.
- **Interaction:** wheel zoom around the pointer (X and every Y), wheel over an axis zooms that
  axis, drag pans, Shift+drag zooms to a box, double-click, R or Home resets (Reset Zoom ⌘0 /
  Ctrl+0; Zoom In / Out ⌘= / ⌘-); a crosshair with "Row · x · y (series)" in a readout under
  the plot (bars and bins read out on histograms and density plots); **clicking a point** makes
  its row current in the data grid once the double-click interval has passed (Show Row in Data
  ⌥⌘↩ / Alt+Shift+Return brings the Data tab to it), and the grid's current row is a marker on
  the plot when X is the row index. Log X and Log Y (non-positive values left out, said in the
  status), grid lines, legend (click a sample to hide a series), a palette colour per series,
  NaN and infinite values as gaps. **Show Data Below Plot** (⌥⌘U / Alt+Shift+U) moves the live
  grid under the plot, where Copy, Go to Row and the column commands act on it.
- **Export:** PNG at 2× (rendered on the UI thread, encoded and written on a helper thread),
  SVG (scatter up to 10,000 points; density grids merged 2 × 2 until at most 131,072 bins) and
  CSV of the plotted points (long form, full precision, times as ISO UTC text, written by the
  I/O thread in slices); each written under a temporary name and renamed.
- **Keyboard and accessibility:** 23 new actions with shortcuts (checked conflict-free on
  macOS, Windows and Linux) and plot keys (R, Home, End, +, -, arrows, ⌘←/⌘→ to step through
  points, Return, Escape, Menu); the series list is keyboard-operable (Space hides a series,
  Delete removes it); the plot has an accessible name and a description of its content, and
  Copy with the plot focused copies the selected point's stored values. Light and dark
  palettes of 8 validated colours (3:1 contrast, colour-blind separation) and a contrast-safe
  density colour range per theme follow theme switches live.
- Settings: `plot/hist_bins`, `plot/hist_log_y`, `plot/grid_lines`, `plot/legend`,
  `plot/data_below`, `plot/export_dir`, the series panel's width and state and the splitter
  sizes; `plot/density_threshold` (200,000) and `plot/cache_cap_bytes` (1 GiB) have no control
  until Milestone 5's Settings dialog. Per-dataset plot choices (series, X, chart, part, log
  axes, ranges) are kept for the session (32 datasets).
- Core: `core.decimate` (the Decimator: M4, pixel grids, the pyramid builder, serving and line
  points), `core.stats` (streaming moments with pivot and scaling, unsigned-safe; fixed,
  integer and adaptive histograms; a 2-D density; the sortedness check), `core.pyramidfile`
  (the cache file format, positioned reads and writes, never mmap) and `Slicer.fill_runs`.
- The background worker runs scans as resumable step jobs (one chunk per step, interleaved
  round-robin with other jobs, progress messages every 100 ms, cancellation checked before
  every chunk), closes files no queued job uses before a scan plans, and writes cache files
  under a temporary name per process (left-overs are removed by age and after a crash).
- pyqtgraph 0.14 draws the plots; it is imported on a helper thread after the window first
  paints, so start-up and the first Plot click do not wait for it.
- Fixtures: `/series_1e9` in `huge_sparse.h5` (10^9 float64 rows in 4 MiB chunks, 16 written,
  the rest NaN fill; it exercises the worker scan, the coarse preview and the exact refinement
  with a closed-form oracle).
- Tests: 9,128 in all (CI's selection, without the 4 memory and full-profile tests: 9,116 passed,
  6 skipped on this OS, 2 strict xfails in the final gate's runs); the suite runs as three
  processes (core and services 4.5 min, ui 9 min, slow 2.5 min on an M1). New: the
  PROMPT 7 core tests (M4 keeps each bucket's min and max exactly, the pyramid equals brute force,
  streaming statistics match an exact reference and NumPy) with seeded property trials
  (`TINYH5_PROPERTY_TRIALS`); the scanner, cache, jobs, service and worker step jobs on real and
  fake workers; the plot widgets offscreen at device pixel ratios 1 and 2, including a rendered
  check that the decimated curve lights the same pixels as drawing every point; the responsiveness
  scenarios P1-P6 (first plot and refinement, zoom and pan storms, histogram, density and scatter,
  crosshair and linked cursor, export); the memory session's plot steps; the robustness walk shows
  every dataset's Plot tab. Architecture rules R13-R15 keep pyqtgraph in five modules and the core
  plot modules pure.
- CI: the test job runs as three pytest steps (core and services, ui, slow) with their own
  JUnit files; an optional `perf-m4` job runs `measure_m4.py`.
- `scripts/measure_m4.py` and the Milestone 4 section of `docs/PERFORMANCE.md`, measured in the
  running application (macOS arm64, offscreen and native): the coarse preview of a 10^9-point zstd
  column painted 443 ms after View > Show Plot (435-534 ms; target 1 s) and its overview complete in
  13.0-13.8 s; previews of 10^8-point gzip, small-chunk and contiguous columns in 440-522 ms; every
  one of 2,655 zoom and pan views of a plot reopened from its cache file painted at screen
  resolution within 75 ms (target 100 ms); the overview's Cancel in 2.4-2.6 ms; every frame,
  crosshair, hover, export and serve row of the contract met at device pixel ratios 1 and 2 (8 dense
  series at 2560 × 1440 on a 2× display reported at 154 ms, 88 ms after the fallback); five memory
  sessions with the plot steps at 0.539-0.623 × the budget above their baselines (allowed 1.15) with
  no budget refusal; the robustness walk over all ci files clean. The limits missed are reported,
  not relaxed (Known limitations).

#### Changed from the specification

- Before the pyqtgraph import starts on its helper thread, the UI thread creates every PySide
  type pyqtgraph uses (about 820 names, about 50 ms in 4 ms slices). PySide 6.9 creates its types
  lazily, and creating one on the helper thread while the UI thread painted with it crashed the
  app (SIGSEGV in `QPainter.fillRect`, 2 of 40 launches under load; 0 of 80 after the change).
- Raw values are read for a view whenever that is affordable, not only below "about 2× the
  screen width in points" (PROMPT 4.5): exact M4 on the device-pixel grid for views that
  decode at most 24 MiB on the I/O thread (up to 4 Mi rows) and 256 MiB in the worker; larger
  views come from the finest pyramid level and the status says so.
- The disk cache keeps the finest pyramid level only when the file fits a quarter of the cap
  (level 1 takes 547 MB per 10^9 float64 points, so it is kept up to about 4.9 × 10^8 points);
  its key adds the complex part and the type to PROMPT's (path, size, mtime, dataset,
  column). One cache file is written per dataset scan, so a multi-column plot of a large
  dataset reaches its cache for every column after one reopen per column.
- The cache cap (1 GiB) and the density threshold (200,000) are settings without a control,
  and the cache is cleared from Plot > Clear Plot Cache…, until the Settings dialog of
  Milestone 5 (PROMPT 5 puts them in Settings).
- The chart type is chosen from the whole dataset and does not change on zoom: a density plot
  re-bins the visible ranges.
- Histogram bins snap to the divisors of 72,000 (10-2,400) so they change exactly without a
  rescan; integer columns get integer-width bins (PROMPT: "adjustable bins"). The bars' edges
  are the exact fine edges, which can differ from `numpy.histogram(bins=n)`'s rounded ones by
  one float step.
- Lines are 1 px with antialiasing off for decimated data and on for sparse raw series; there
  is no "smooth lines" option (wider or antialiased dense curves cost 18-1,020 ms per frame).
- A non-finite value anywhere in a pixel's rows breaks the line in that pixel; an int64 column
  holding exactly −2^63 (NumPy's NaT) shows a gap there, whether or not it is a time.
- Log axes leave out values ≤ 0, and on Log Y a decimated pixel whose minimum is ≤ 0 shows a
  gap; the status says so.
- pyqtgraph is imported on a helper thread after the window first paints; a Plot tab shown
  before that shows its loading state.
- Scans run as resumable worker steps interleaved with other background jobs, not one job at a
  time; columns that decode at most 48 MiB are scanned on the I/O thread in 20 ms slices
  instead of the worker (PROMPT 3), which also works while the worker is down.
- At the 256 MB minimum budget some scans need the temporary raise (the worker's share is
  38.4 MB; a density scan needs about 300 MB of budget).
- The Plot tab sits between Data and Summary (PROMPT 5 lists Data, Plot and Image).
- N-D plots use the grid's slice when Plot is chosen; the Plot tab has no sliders. Plot Row
  plots one row. A histogram or density plot shows one series at a time. Histograms have no
  Log X.
- Per-dataset plot settings last for the session; the plot's layout is persisted.
- Scatter SVG export stops at 10,000 points (PNG is offered); density SVG export merges bins
  2 × 2 until at most 131,072 remain (PNG keeps every bin).
- Each series takes one of 8 validated palette colours (its row menu chooses another), and a
  plot holds at most 8 series.
- Nine plot commands have no shortcut: the four chart-type and four complex-part radios
  (reached through Cycle Chart Type ⌥⌘Y / Alt+Shift+Y and Cycle Complex Part ⌥⇧⌘M /
  Alt+Shift+M) and Clear Plot Cache…; a series' colour is reached through its row menu (Menu).
- Add Dataset… adds datasets of the same file only.
- Cancelling a worker scan takes longer than PROMPT 3's 200 ms when one chunk decodes longer
  (chunks above about 150 MiB); a 2 GiB chunk keeps the 3 s kill.
- Dense line plots whose frames take more than 50 ms switch to one bucket per logical pixel
  (on a 2× display no longer pixel-identical to drawing every point).
- Readouts and CSV texts are the grid's cell texts (`0x01` for a bitfield, `1,500 s` for a
  duration, `NaN`), plus `RED (0)` for enums and the stored value after a complex part.
- Number axes use no SI prefix: column specs carry no units for non-time columns yet.
- Views against an X column are served by raw reads and the worker's exact M4 only (the cache
  file's levels serve row-index plots).

#### Deferred

- Export of data (CSV/NPY of a selection, a range or a whole dataset, streamed by the worker)
  and the memory session's "export 1 GB to CSV": Milestone 5 (M4's CSV is the plotted,
  decimated data only).
- The column statistics UI (min, max, mean, std, NaN count with "approximate · 37% scanned"):
  Milestone 5; M4 computes the statistics in every scan and stores them in the cache file.
- The image tab, whole-file search, the command palette (⌘K / Ctrl+K stays reserved), the
  Settings dialog (density threshold, cache cap, cache folder) and the adapters (pandas index
  labels as X, PyTables, NetCDF auxiliary coordinates): Milestone 5.
- Installers, file associations, `LSEnvironment`, and the PyInstaller spec that keeps
  `QtOpenGL`, `QtOpenGLWidgets`, `QtSvg` and `QtTest` for pyqtgraph: Milestone 6.
- Recycling an idle worker whose memory stays high: moved to Milestone 5 (no measurement shows
  a need).
- Milestone 3's review, shortening `docs/ARCHITECTURE.md` to two pages, the one-time CJK
  fallback-font pause and the 100,000-column copy pause wait for the user's decision.

#### Known limitations

- Every timing is from macOS arm64 (an 8 GB Apple M1), mostly offscreen; Windows and Linux
  frame costs, file replacement and cold-disk scan rates are unmeasured, and the Linux
  `memory-cap` and Windows `memory` CI jobs have still never run (no remote).
- Targets missed on this Mac (reported, limits unchanged): in the zoom-and-pan storm P2 (a
  wheel event every 10 ms on `/series_1e9`) the slowest event waited 102.7-128.3 ms for the
  frame of a served view in 3 of 3 runs against a strict 100 ms (medians 7.0-8.5 ms; 40 ms
  apart, 2,655 views all made it within 75 ms); the export scenario P6 had one 163.7 ms gap in
  1 of 3 runs with no task or paint behind it; one memory session of five stalled 127.5 ms in
  Milestone 3's jump step (the one-time CJK fallback-font lookup).
- A 10^9-point overview takes about 13 s with zstd and about 26-30 s for a realistic gzip
  column; the preview appears in under a second, and each 10^8 points add about 1-3 s.
- The coarse preview of large contiguous (unchunked) datasets reads 1 MiB windows on the I/O
  thread and leaves the window up to about 60 ms behind while it runs.
- Eight dense (white-noise) series at 2560 × 1440 on a 2× display take about 154 ms per
  frame with one bucket per device pixel and about 88 ms after the slow-frame fallback;
  random-walk-like data takes 2-12 ms. Each crosshair move repaints the curves (2-6 ms for 8
  series of about 4,600 points; a dense 8-series repaint on a 2× display about 33 ms); scatter
  plots repaint from a cached image instead.
- In the default 1200 × 800 window the plot area beside the tree, the Inspector and the series
  panel is about 270-320 pt wide: histograms show at most that many bars and the default
  density grid is about 110-155 × 307 bins; collapse the series panel or widen the window for
  more.
- A column of a 2-D dataset decodes whole chunks (one column of 262,144 × 256 f8 in 1024 × 256
  chunks took 430 ms in the probes): large matrices plotted by column scan slowly.
- Datasets whose chunks decode more than 32 MiB get no preview on the I/O thread; their first
  curve comes from the worker's first partial (about 110 ms after the scan starts plus one
  chunk's decode).
- Under Log X, buckets narrower than the finest level held are drawn from the overview until
  raw rows or the worker's refinement arrive; on a column larger than 256 MiB decoded with no
  cache file the left end of a log axis stays approximate.
- The histogram range is the finite min..max, so sentinel values (±DBL_MAX fills not marked
  as missing) squeeze the useful bins; CF `_FillValue` of time columns is plotted as an
  instant.
- Zooming a density plot scans again (2.3-3.1 s for 10^8 rows against the row index; a whole
  pass for an unsorted X).
- Leaving a dataset cancels its overview scan; returning scans again unless an earlier scan
  completed and was cached. A plot of several columns of one large dataset caches one column
  per scan.
- Zoom In / Zoom Out (⌘= / ⌘-, Ctrl+= / Ctrl+-) depend on where the keyboard layout puts `=`
  and `-`; the Plot menu reaches them everywhere.
- On a narrow plot long row numbers on the X axis can overlap (tick spacing does not measure
  the labels' width).
- The plot is opaque to screen readers apart from its name, description, readout and series
  list; its accessible description repeats the row count when the status is the row count.
  VoiceOver was not tried.
- Not verified: the plot's shortcut keys as real key events through the macOS menu bar on an
  active window (the tests send Qt key events).
- The memory session with the plot steps peaks at 0.54-0.62 × the budget above its baselines
  (allowed 1.15; Milestone 3's steps alone 0.28).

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
