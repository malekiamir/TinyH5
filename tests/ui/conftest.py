"""Base fixtures for the Qt tests (contract 8.2).

* ``no_modal_dialogs`` (autouse): modal dialog entry points raise "unpatched modal dialog", so a
  forgotten patch fails at once instead of blocking the run (an un-patched modal ``QFileDialog``
  blocked offscreen until closed [S20]). Patch the call your test expects with ``monkeypatch``.
* ``qsettings_isolation`` (session, autouse): ``QSettings`` in INI format, user and system
  scope, live in a temporary folder, and ``TINYH5_APP_DIR`` points every TinyH5 folder (config,
  logs, cache) there too. Native ``QSettings()`` cannot be redirected on macOS [S13]; TinyH5
  never uses it (architecture rule R8).
* ``settings``: a :class:`~tinyh5.services.settings.Settings` on a fresh INI file.
* ``app_runtime``: the runtime configuration of ``app.main`` (switch interval), restored after.
* ``qapp_cls``: pytest-qt's ``qapp`` is an ``Application``, as in ``app.main``.
* ``icons_theme``: an ``IconSet`` and a light ``ThemeManager`` on the test ``QApplication``;
  application style, palette, tooltip palette and colour-scheme override are restored after
  the test.
* ``ci_fixture_path``: ``ci_fixture_path("zoo.h5")`` -> path of a generated fixture file.

Added by wave 3 (W3-A):

* ``app_paths``: an ``AppPaths`` (config, log, cache) in the test's temp folder.
* ``services``: the real ``AppServices`` of ``app.build_services``: a thread-mode ``IoService``
  (payload checks on), the real ``WorkerClient`` (its process is spawned on the first
  event-loop pass), ``BrowseService``, the data grid's ``GridService`` (``services.grid``, M3
  4.3), the plot service (``services.plot``, M4 4.3; its disk cache under the test's
  ``app_paths.cache_dir``), stat probe, budget bridge, sample file, on a 512 MiB budget. Shut
  down after the test (the plot service first, then the grid service); the shutdown must be
  clean, every HDF5 cache, every stored tile's ``read_scratch`` lease and every
  ``plot_buffers`` lease released.
* ``make_main_window``: ``make_main_window(**kwargs)`` builds a ``MainWindow`` on ``services``,
  the ``icons_theme`` theme and the ``settings`` INI (``settings=`` another one, ``platform=``
  another shortcut table, ``show=False``), restores its layout and shows it. The window's
  ``PlotRuntime`` is made ready synchronously before the show (``ensure_ready()``, M4 4.4.1),
  so no ``tinyh5-pgimport`` thread runs in tests; ``plot_ready=False`` keeps the product's
  import after the first show. Every window made is released, closed and deleted after the
  test.
* ``main_window``: one such window, shown.

Added by wave 3b (W3-A2):

* ``grid_window``: a :class:`GridWindow`: a shown, active ``MainWindow`` of 1200 x 800 (the
  product's default, wider than the offscreen screen) with helpers for the Data tab:
  ``open("zoo.h5")`` (a ci fixture name or a path) -> file id, ``go(file_id, path)``,
  ``show(file_id, path)`` (go, then wait until the Data tab's grid has opened and, with
  ``settle``, filled its viewport), ``settle()``, ``panel`` / ``controller`` / ``grid``.
  Dataset rows open on the Data tab (``center/dataset_tab`` is ``data`` on a fresh INI).

Added by M4 wave 3b (W3-A2):

* ``plot_window``: a :class:`PlotWindow`, the ``grid_window`` with the Plot tab's helpers:
  ``show_plot(file_id, path)`` (go, then View > Show Plot, then wait until the plot settled:
  scans ended, or its empty or error state), ``wait_plotted``, ``plot_panel`` / ``plot`` (the
  ``PlotController``) / ``view`` (the ``PlotView``).

Added by M5a wave 4 (W4-A):

* ``services`` holds the Milestone 5a services too: ``services.image`` (``ImageService``),
  ``services.stats`` (``StatsService``) and ``services.export`` (``ExportService``), stopped
  first by ``AppServices.shutdown``.
* ``make_main_window``: after every window made is released, ``plot_buffers`` is back to 0 (the
  plot's and the image's layers and leases), before the services shut down.
* ``image_window``: an :class:`ImageWindow`, the ``plot_window`` with the Image tab's helpers:
  ``show_image(file_id, path)`` (go, wait for the Image tab to be offered, View > Show Image,
  then wait until the image settled: its phase ``ready``, ``stopped``, ``empty`` or ``error``,
  nothing left to map and no sharper view loading), ``wait_image``, ``image_panel`` / ``image``
  (the ``ImageController``) / ``canvas`` (the ``ImageCanvas``), ``stats_pane``.

Added by M5b wave 3 (W3-A):

* ``services`` holds the whole-file search service too (``services.search``, stopped first of
  all by ``AppServices.shutdown``); ``services.cache_check`` is None (the test INI stores no
  cache folder).
* ``make_main_window``: after every window made is released, the search results' and the
  palette's ``decoded_strings`` leases are back to 0 (each window's search model and palette
  arena), before the services shut down.
* ``search_window``: a :class:`SearchWindow`, the ``image_window`` with the Search Results
  pane's helpers: ``start_search(text)`` (the pane shown, its field filled, Return),
  ``wait_search`` (until the search ended and every hit is appended), ``search_pane`` /
  ``search`` (the ``SearchController``) / ``results`` (its ``SearchResultsModel``),
  ``table(file_id, group)`` (select a pandas key's group and wait until the Data tab shows its
  table's grid).

Added for the Windows CI:

* ``kill_now(pid)``: kill a process at once, as a crash does (``SIGKILL`` on POSIX,
  ``TerminateProcess`` on Windows).
* ``process_alive(pid)``: the process still runs (``os.kill(pid, 0)`` and a zombie's reaping
  on POSIX, psutil on Windows).
* Offscreen Qt on Windows gets the system fonts: ``tests/conftest.py`` sets ``QT_QPA_FONTDIR``
  for every test (the tests outside ``tests/ui`` paint text too).
"""

from __future__ import annotations

import contextlib
import os
import platform
import signal
import sys
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple, NoReturn

import pytest
from PySide6.QtCore import QSettings
from PySide6.QtGui import QGuiApplication, QPalette
from PySide6.QtWidgets import (
    QApplication,
    QColorDialog,
    QDialog,
    QFileDialog,
    QFontDialog,
    QInputDialog,
    QMessageBox,
    QToolTip,
)

from tests.conftest import FixtureStore, _load_fixturegen_common
from tinyh5.services.paths import APP_DIR_ENV, AppPaths
from tinyh5.services.runtime import configure_runtime
from tinyh5.services.settings import Settings
from tinyh5.ui.open_flows import Application

#: (class, attribute, is_static) of every modal entry point the guard replaces.
_MODAL_ENTRY_POINTS: tuple[tuple[type, str, bool], ...] = (
    (QFileDialog, "getOpenFileName", True),
    (QFileDialog, "getOpenFileNames", True),
    (QFileDialog, "getOpenFileUrl", True),
    (QFileDialog, "getOpenFileUrls", True),
    (QFileDialog, "getSaveFileName", True),
    (QFileDialog, "getSaveFileUrl", True),
    (QFileDialog, "getExistingDirectory", True),
    (QFileDialog, "getExistingDirectoryUrl", True),
    (QFileDialog, "exec", False),
    (QDialog, "exec", False),
    (QMessageBox, "exec", False),
    (QMessageBox, "information", True),
    (QMessageBox, "warning", True),
    (QMessageBox, "critical", True),
    (QMessageBox, "question", True),
    (QMessageBox, "about", True),
    (QMessageBox, "aboutQt", True),
    (QInputDialog, "getText", True),
    (QInputDialog, "getMultiLineText", True),
    (QInputDialog, "getItem", True),
    (QInputDialog, "getInt", True),
    (QInputDialog, "getDouble", True),
    (QColorDialog, "getColor", True),
    (QFontDialog, "getFont", True),
)


class UnpatchedModalDialog(AssertionError):
    """A test reached a modal dialog it did not patch."""


def _modal_guard(name: str, *, static: bool) -> Any:
    def refuse(*_args: Any, **_kwargs: Any) -> NoReturn:
        raise UnpatchedModalDialog(
            f"unpatched modal dialog: {name}. TinyH5 opens dialogs with open()/show(); patch "
            "this call in the test if it is expected."
        )

    return staticmethod(refuse) if static else refuse


@pytest.fixture(scope="session")
def qapp_cls() -> type[QApplication]:
    """pytest-qt's ``qapp`` is the product's application class."""
    return Application


@pytest.fixture(autouse=True)
def no_modal_dialogs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make every modal dialog entry point raise (contract 8.2) [S20]."""
    for cls, attr, static in _MODAL_ENTRY_POINTS:
        if hasattr(cls, attr):
            guard = _modal_guard(f"{cls.__name__}.{attr}", static=static)
            monkeypatch.setattr(cls, attr, guard)


@pytest.fixture(autouse=True, scope="session")
def qsettings_isolation(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    """INI ``QSettings`` and every TinyH5 folder in a session temp folder [S13]."""
    root = tmp_path_factory.mktemp("tinyh5-settings")
    previous_format = QSettings.defaultFormat()
    QSettings.setDefaultFormat(QSettings.Format.IniFormat)
    for scope in (QSettings.Scope.UserScope, QSettings.Scope.SystemScope):
        QSettings.setPath(QSettings.Format.IniFormat, scope, str(root / scope.name))
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(APP_DIR_ENV, str(root / "app"))
        yield root
    QSettings.setDefaultFormat(previous_format)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    """Settings on a fresh INI file in the test's temp folder."""
    return Settings(tmp_path / "settings.ini")


@pytest.fixture
def app_runtime() -> Iterator[None]:
    """Apply ``configure_runtime()`` as ``app.main`` does; restore the switch interval after."""
    previous = sys.getswitchinterval()
    configure_runtime()
    try:
        yield
    finally:
        sys.setswitchinterval(previous)


class IconsTheme(NamedTuple):
    """What ``icons_theme`` yields (typed as ``Any`` so this module imports no theme code)."""

    icons: Any  # tinyh5.ui.theme.icons.IconSet
    theme: Any  # tinyh5.ui.theme.manager.ThemeManager


@pytest.fixture
def icons_theme(qapp: QApplication) -> Iterator[IconsTheme]:
    """A light ``ThemeManager`` with its ``IconSet``; the app's look is restored after."""
    from tinyh5.ui.theme.icons import IconSet
    from tinyh5.ui.theme.manager import ThemeManager

    old_style = qapp.style().name()
    old_palette = QPalette(qapp.palette())
    old_tooltip_palette = QPalette(QToolTip.palette())
    icons = IconSet()
    theme = ThemeManager(qapp, icons, preference="light")
    try:
        yield IconsTheme(icons, theme)
    finally:
        hints = QGuiApplication.styleHints()
        with contextlib.suppress(RuntimeError, TypeError):
            hints.colorSchemeChanged.disconnect(theme.on_os_scheme)
        hints.unsetColorScheme()
        qapp.setStyle(old_style)
        qapp.setPalette(old_palette)
        QToolTip.setPalette(old_tooltip_palette)
        theme.deleteLater()


@pytest.fixture(scope="session")
def ci_fixture_path(fixtures: FixtureStore) -> Callable[[str], Path]:
    """``ci_fixture_path("wide_group.h5")``: the generated fixture file, made on first use."""
    common = _load_fixturegen_common()
    names: tuple[str, ...] = tuple(common.FIXTURE_NAMES) if common is not None else ()

    def path(filename: str) -> Path:
        for name, entry in fixtures.manifest()["fixtures"].items():
            if filename in entry.get("files", []):
                return fixtures.path(name, filename)
        for name in names:  # not generated yet: generate until a fixture produces it
            if filename in fixtures.entry(name).get("files", []):
                return fixtures.path(name, filename)
        pytest.fail(f"no fixture produces {filename!r} (fixtures: {', '.join(names)})")

    return path


# ---------------------------------------------------------------------------------------------
# wave 3: the real services and the main window
# ---------------------------------------------------------------------------------------------
#: Budget of the ``services`` fixture: roomy, but far below this Mac's default 2 GiB.
SERVICES_BUDGET_MIB = 512


def kill_now(pid: int) -> None:
    """Kill a process at once, as a crash does: ``SIGKILL`` on POSIX. Windows has no
    ``SIGKILL``; ``os.kill`` with any other signal there is ``TerminateProcess``, as abrupt."""
    os.kill(pid, getattr(signal, "SIGKILL", signal.SIGTERM))


def process_alive(pid: int) -> bool:
    """The process still runs; a zombie child of this process is reaped and counts as gone.
    Windows: psutil, as ``os.kill(pid, 0)`` there terminates the process."""
    if platform.system() == "Windows":
        import psutil

        return psutil.pid_exists(pid)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:  # a zombie child of this process: reap it
        done, _status = os.waitpid(pid, os.WNOHANG)
    except ChildProcessError:
        return False
    return done == 0


@pytest.fixture
def app_paths(tmp_path: Path) -> AppPaths:
    """Config, log and cache folders in the test's temp folder."""
    return AppPaths(tmp_path / "config", tmp_path / "log", tmp_path / "cache")


@pytest.fixture
def services(qapp: QApplication, app_paths: AppPaths, app_runtime: None) -> Iterator[Any]:
    """The real ``AppServices`` (thread-mode I/O, real worker); shut down cleanly after."""
    from tinyh5.app import build_services
    from tinyh5.core.budget import HDF5_CACHES, PLOT_BUFFERS, READ_SCRATCH, MemoryBudget
    from tinyh5.core.util import MiB

    budget = MemoryBudget(SERVICES_BUDGET_MIB * MiB)
    built = build_services(budget, app_paths, start_worker=True, check_payloads=True)
    try:
        yield built
    finally:
        clean = built.shutdown(2.0)
        assert clean, "the I/O thread did not stop within 2 s"
        assert budget.used(HDF5_CACHES) == 0, "an HDF5 handle was left open"
        assert budget.used(READ_SCRATCH) == 0, "a grid tile's read lease was not released"
        assert budget.used(PLOT_BUFFERS) == 0, "a plot's buffer lease was not released"


@pytest.fixture
def make_main_window(
    qtbot: Any, services: Any, settings: Settings, icons_theme: IconsTheme
) -> Iterator[Callable[..., Any]]:
    """``make_main_window(*, settings=..., platform=..., show=True, plot_ready=True,
    **kwargs)``."""
    import shiboken6

    from tinyh5.ui.main_window import MainWindow
    from tinyh5.ui.theme.fonts import fallback_data_font

    made: list[Any] = []

    def make(
        *, settings: Settings = settings, show: bool = True, plot_ready: bool = True, **kwargs: Any
    ) -> MainWindow:
        window = MainWindow(
            services,
            icons_theme.theme,
            icons_theme.icons,
            settings,
            fallback_data_font(),
            **kwargs,
        )
        made.append(window)
        if plot_ready:  # pyqtgraph on this thread now: the show starts no import thread
            window.plot_runtime().ensure_ready()
        window.restore_layout()
        if show:
            window.show()
            qtbot.waitExposed(window)
        return window

    try:
        yield make
    finally:
        from tinyh5.core.budget import PLOT_BUFFERS

        leases: list[tuple[str, Any]] = []
        for window in made:
            if shiboken6.isValid(window):
                # 5b: the search results' and the palette arena's decoded_strings leases
                leases.append(("search results", window.search_controller().model))
                leases.append(("palette arena", window.palette_objects()))
                window.release()
                window.close()
                shiboken6.delete(window)
        if made:  # the plot's and the image's layers are back once the windows released them
            used = services.budget.used(PLOT_BUFFERS)
            assert used == 0, f"plot_buffers holds {used} bytes after the windows' release()"
        for name, holder in leases:
            held = holder.nbytes if name == "search results" else holder.lease_bytes
            assert held == 0, f"the {name} lease holds {held} bytes after release()"


@pytest.fixture
def main_window(make_main_window: Callable[..., Any]) -> Any:
    """A shown ``MainWindow`` on the real services."""
    return make_main_window()


# ---------------------------------------------------------------------------------------------
# wave 3b: the main window's data grid
# ---------------------------------------------------------------------------------------------
#: Waits behind the I/O thread and the worker (contract 8 general rules: 10-30 s).
GRID_WAIT_MS = 30_000


@dataclass
class GridWindow:
    """A shown, active ``MainWindow`` (1200 x 800) on the real services, with helpers for the
    Data tab (``grid_window``). Everything waits with ``qtbot.waitUntil`` (rule 0.7)."""

    qtbot: Any
    window: Any  #: tinyh5.ui.main_window.MainWindow
    fixture_path: Callable[[str], Path]

    @property
    def panel(self) -> Any:
        """The Data tab's ``GridPanel``."""
        return self.window.grid_panel()

    @property
    def controller(self) -> Any:
        """The panel's ``GridController``."""
        return self.panel.controller

    @property
    def grid(self) -> Any:
        """The panel's ``DataGrid``."""
        return self.panel.grid

    def open(self, path: Path | str) -> int:
        """Open ``path`` (a ci fixture's file name, or a path) and wait until its file row has
        settled and is selected; returns its file id."""
        from tinyh5.services.types import Kind

        target = Path(path)
        if not target.is_absolute() and not target.exists():
            target = self.fixture_path(str(path))
        window = self.window
        model = window.model()
        before = {fid for fid, _ in model.files()}
        window.opener().open_paths([str(target)])

        def settled() -> bool:
            new = [fid for fid, _ in model.files() if fid not in before]
            return bool(new) and model.file_kind(new[0]) in (Kind.FILE, Kind.FILE_ERROR)

        self.qtbot.waitUntil(settled, timeout=GRID_WAIT_MS)
        file_id: int = next(fid for fid, _ in model.files() if fid not in before)
        self.qtbot.waitUntil(
            lambda: (
                (ref := window.tree_view().current_ref()) is not None and ref.file_id == file_id
            ),
            timeout=GRID_WAIT_MS,
        )
        return file_id

    def go(self, file_id: int, path: str) -> None:
        """Navigate to ``path`` and wait until it is the tree's current row."""
        window = self.window
        window.navigation().go(file_id, path)

        def there() -> bool:
            ref = window.tree_view().current_ref()
            return ref is not None and (ref.file_id, ref.path) == (file_id, path)

        self.qtbot.waitUntil(there, timeout=GRID_WAIT_MS)

    def wait_shown(self, file_id: int, path: str, *, settle: bool = True) -> Any:
        """Wait until the Data tab shows ``path``'s grid opened (the ``"ready"``, ``"empty"`` or
        ``"error"`` phase) and, with ``settle``, its viewport filled and its slice bar shown
        (widgets added to a shown layout are shown on the next event-loop pass, which may come
        after the tiles); returns the panel."""
        window, panel = self.window, self.panel
        c = panel.controller
        self.qtbot.waitUntil(
            lambda: window.center().page() == "data" and panel.current() == (file_id, path),
            timeout=GRID_WAIT_MS,
        )
        self.qtbot.waitUntil(lambda: c.phase not in ("idle", "opening"), timeout=GRID_WAIT_MS)
        if settle and c.phase == "ready":
            self.settle()
            bar = panel.slicebar
            if bar is not None:
                self.qtbot.waitUntil(
                    lambda: all(x.isVisible() for x in bar.tab_order()), timeout=GRID_WAIT_MS
                )
        return panel

    def show(self, file_id: int, path: str, *, settle: bool = True) -> Any:
        """Select the dataset ``path`` (Data tab) and wait as :meth:`wait_shown`."""
        self.go(file_id, path)
        return self.wait_shown(file_id, path, settle=settle)

    def settle(self) -> None:
        """Wait until every tile the viewport needs is stored and no read is in flight."""
        c = self.controller
        self.qtbot.waitUntil(lambda: c.filled and not c.in_flight, timeout=GRID_WAIT_MS)


@pytest.fixture
def grid_window(
    qtbot: Any, make_main_window: Callable[..., Any], ci_fixture_path: Callable[[str], Path]
) -> GridWindow:
    """A shown, active 1200 x 800 ``MainWindow`` with the Data tab helpers of
    :class:`GridWindow`."""
    window = make_main_window()
    window.resize(1200, 800)
    qtbot.waitUntil(lambda: window.splitter().width() == 1200, timeout=10_000)
    window.activateWindow()
    qtbot.waitUntil(window.isActiveWindow, timeout=10_000)
    return GridWindow(qtbot, window, ci_fixture_path)


# ---------------------------------------------------------------------------------------------
# M4 wave 3b: the main window's plot
# ---------------------------------------------------------------------------------------------
#: The plot phases in which a plot has settled: its scans ended, or its designed state.
PLOT_SETTLED = ("ready", "empty", "error")


@dataclass
class PlotWindow(GridWindow):
    """The ``grid_window`` with helpers for the Plot tab (``plot_window``). The window's plot
    runtime is ready (``make_main_window``), so the ``PlotView`` is built for the first plot."""

    @property
    def plot_panel(self) -> Any:
        """The Plot tab's ``PlotPanel``."""
        return self.window.plot_panel()

    @property
    def plot(self) -> Any:
        """The panel's ``PlotController``."""
        return self.plot_panel.controller

    @property
    def view(self) -> Any:
        """The panel's ``PlotView`` (None until the first plot is shown)."""
        return self.plot_panel.view

    def wait_plotted(
        self, file_id: int, path: str, *, phases: tuple[str, ...] = PLOT_SETTLED
    ) -> Any:
        """Wait until the Plot tab shows ``path``'s plot in one of ``phases`` and the panel
        has applied it (view, series panel and labels follow one pass after a phase change);
        returns the panel."""
        window, panel = self.window, self.plot_panel
        c = panel.controller
        self.qtbot.waitUntil(
            lambda: window.center().page() == "plot" and panel.current() == (file_id, path),
            timeout=GRID_WAIT_MS,
        )
        self.qtbot.waitUntil(
            lambda: c.phase in phases and not panel.sync_pending(), timeout=GRID_WAIT_MS
        )
        if c.phase in ("coarse", "scanning", "ready"):
            self.qtbot.waitUntil(lambda: panel.view is not None, timeout=GRID_WAIT_MS)
        return panel

    def show_plot(self, file_id: int, path: str, *, phases: tuple[str, ...] = PLOT_SETTLED) -> Any:
        """Select the dataset ``path``, choose View > Show Plot and wait as
        :meth:`wait_plotted`."""
        self.go(file_id, path)
        action = self.window.registry.action("view.center_plot")
        self.qtbot.waitUntil(action.isEnabled, timeout=GRID_WAIT_MS)
        action.trigger()
        return self.wait_plotted(file_id, path, phases=phases)


@pytest.fixture
def plot_window(
    qtbot: Any, make_main_window: Callable[..., Any], ci_fixture_path: Callable[[str], Path]
) -> PlotWindow:
    """A shown, active 1200 x 800 ``MainWindow`` with the Plot tab helpers of
    :class:`PlotWindow`."""
    window = make_main_window()
    window.resize(1200, 800)
    qtbot.waitUntil(lambda: window.splitter().width() == 1200, timeout=10_000)
    window.activateWindow()
    qtbot.waitUntil(window.isActiveWindow, timeout=10_000)
    return PlotWindow(qtbot, window, ci_fixture_path)


# ---------------------------------------------------------------------------------------------
# M5a wave 4: the main window's image
# ---------------------------------------------------------------------------------------------
#: The image phases in which an image has settled (its designed states included).
IMAGE_SETTLED = ("ready", "stopped", "empty", "error")


@dataclass
class ImageWindow(PlotWindow):
    """The ``plot_window`` with helpers for the Image tab (``image_window``). The window's
    plot runtime is ready (``make_main_window``), so the ``ImageCanvas`` is built at the first
    image shown."""

    @property
    def image_panel(self) -> Any:
        """The Image tab's ``ImagePanel``."""
        return self.window.image_panel()

    @property
    def image(self) -> Any:
        """The panel's ``ImageController``."""
        return self.image_panel.controller

    @property
    def canvas(self) -> Any:
        """The panel's ``ImageCanvas`` (None until the first image is shown)."""
        return self.image_panel.canvas()

    @property
    def stats_pane(self) -> Any:
        """The window's Column Statistics pane."""
        return self.window.stats_pane()

    def settle_image(self) -> None:
        """Nothing left to map and no sharper view in flight."""
        c = self.image
        self.qtbot.waitUntil(
            lambda: not c.mapping_pending() and "loading a sharper view" not in c.status_text(),
            timeout=GRID_WAIT_MS,
        )

    def wait_image(
        self, file_id: int, path: str, *, phases: tuple[str, ...] = IMAGE_SETTLED
    ) -> Any:
        """Wait until the Image tab shows ``path``'s image in one of ``phases`` (settled when
        ready); returns the panel."""
        window, panel = self.window, self.image_panel
        c = panel.controller
        self.qtbot.waitUntil(
            lambda: window.center().page() == "image" and panel.current() == (file_id, path),
            timeout=GRID_WAIT_MS,
        )
        self.qtbot.waitUntil(lambda: c.phase in phases, timeout=GRID_WAIT_MS)
        if c.phase in ("building", "ready", "stopped"):
            self.qtbot.waitUntil(lambda: panel.canvas() is not None, timeout=GRID_WAIT_MS)
        if c.phase == "ready":
            self.settle_image()
        return panel

    def wait_image_offered(self) -> None:
        """Wait until View > Show Image is enabled (the selection's NodeInfo said image)."""
        action = self.window.registry.action("view.center_image")
        self.qtbot.waitUntil(action.isEnabled, timeout=GRID_WAIT_MS)

    def show_image(
        self, file_id: int, path: str, *, phases: tuple[str, ...] = IMAGE_SETTLED
    ) -> Any:
        """Select the dataset ``path``, choose View > Show Image once it is offered and wait as
        :meth:`wait_image`."""
        self.go(file_id, path)
        self.wait_image_offered()
        self.window.registry.action("view.center_image").trigger()
        return self.wait_image(file_id, path, phases=phases)


@pytest.fixture
def image_window(
    qtbot: Any, make_main_window: Callable[..., Any], ci_fixture_path: Callable[[str], Path]
) -> ImageWindow:
    """A shown, active 1200 x 800 ``MainWindow`` with the Image tab helpers of
    :class:`ImageWindow`."""
    window = make_main_window()
    window.resize(1200, 800)
    qtbot.waitUntil(lambda: window.splitter().width() == 1200, timeout=10_000)
    window.activateWindow()
    qtbot.waitUntil(window.isActiveWindow, timeout=10_000)
    return ImageWindow(qtbot, window, ci_fixture_path)


# ---------------------------------------------------------------------------------------------
# M5b wave 3: the Search Results pane and pandas tables
# ---------------------------------------------------------------------------------------------
@dataclass
class SearchWindow(ImageWindow):
    """The ``image_window`` with helpers for the Search Results pane under the tree and for
    pandas tables (``search_window``)."""

    @property
    def search_pane(self) -> Any:
        """The window's ``SearchPane``."""
        return self.window.search_pane()

    @property
    def search(self) -> Any:
        """The pane's ``SearchController``."""
        return self.window.search_controller()

    @property
    def results(self) -> Any:
        """The pane's ``SearchResultsModel``."""
        return self.search.model

    def start_search(self, text: str) -> None:
        """Show the pane, type ``text`` into its field and press Return (the search starts)."""
        from PySide6.QtCore import Qt
        from PySide6.QtTest import QTest

        window = self.window
        action = window.registry.action("view.search_results")
        if not action.isChecked():
            action.trigger()
        pane = self.search_pane
        self.qtbot.waitUntil(pane.isVisible, timeout=GRID_WAIT_MS)
        pane.field.setText(text)
        pane.field.setFocus(Qt.FocusReason.OtherFocusReason)
        self.qtbot.waitUntil(pane.field.hasFocus, timeout=GRID_WAIT_MS)
        QTest.keyClick(pane.field, Qt.Key.Key_Return)

    def wait_search(self) -> Any:
        """Wait until the search ended (any phase but ``running``) and every hit received is
        appended; returns the controller's ``SearchViewState``."""
        controller = self.search
        self.qtbot.waitUntil(
            lambda: controller.state().phase != "running" and controller.pending() == 0,
            timeout=GRID_WAIT_MS,
        )
        return controller.state()

    def table(self, file_id: int, group: str, *, settle: bool = True) -> Any:
        """Select the pandas key ``group`` and wait until the Data tab shows its table's grid
        (the table target ``"<group>\\x00table"``) opened; returns the grid panel."""
        from tinyh5.core.adapters import table_target

        self.go(file_id, group)
        self.qtbot.waitUntil(
            lambda: self.window.table_shown() == (file_id, group), timeout=GRID_WAIT_MS
        )
        return self.wait_shown(file_id, table_target(group), settle=settle)


@pytest.fixture
def search_window(
    qtbot: Any, make_main_window: Callable[..., Any], ci_fixture_path: Callable[[str], Path]
) -> SearchWindow:
    """A shown, active 1200 x 800 ``MainWindow`` with the helpers of :class:`SearchWindow`."""
    window = make_main_window()
    window.resize(1200, 800)
    qtbot.waitUntil(lambda: window.splitter().width() == 1200, timeout=10_000)
    window.activateWindow()
    qtbot.waitUntil(window.isActiveWindow, timeout=10_000)
    return SearchWindow(qtbot, window, ci_fixture_path)
