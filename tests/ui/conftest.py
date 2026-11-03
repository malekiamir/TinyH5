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
* ``icons_theme``: an ``IconSet`` and a light ``ThemeManager`` on the test ``QApplication``;
  application style, palette, tooltip palette and colour-scheme override are restored after
  the test.
* ``ci_fixture_path``: ``ci_fixture_path("zoo.h5")`` -> path of a generated fixture file.

Added by wave 3 (W3-A):

* ``app_paths``: an ``AppPaths`` (config, log, cache) in the test's temp folder.
* ``services``: the real ``AppServices`` of ``app.build_services``: a thread-mode ``IoService``
  (payload checks on), the real ``WorkerClient`` (its process is spawned on the first
  event-loop pass), ``BrowseService``, stat probe, budget bridge, sample file, on a 512 MiB
  budget. Shut down after the test; the shutdown must be clean and every HDF5 cache released.
* ``make_main_window``: ``make_main_window(**kwargs)`` builds a ``MainWindow`` on ``services``,
  the ``icons_theme`` theme and the ``settings`` INI (``settings=`` another one, ``platform=``
  another shortcut table, ``show=False``), restores its layout and shows it. Every window made
  is released, closed and deleted after the test.
* ``main_window``: one such window, shown.
"""

from __future__ import annotations

import contextlib
import sys
from collections.abc import Callable, Iterator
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


@pytest.fixture
def app_paths(tmp_path: Path) -> AppPaths:
    """Config, log and cache folders in the test's temp folder."""
    return AppPaths(tmp_path / "config", tmp_path / "log", tmp_path / "cache")


@pytest.fixture
def services(qapp: QApplication, app_paths: AppPaths, app_runtime: None) -> Iterator[Any]:
    """The real ``AppServices`` (thread-mode I/O, real worker); shut down cleanly after."""
    from tinyh5.app import build_services
    from tinyh5.core.budget import HDF5_CACHES, MemoryBudget
    from tinyh5.core.util import MiB

    budget = MemoryBudget(SERVICES_BUDGET_MIB * MiB)
    built = build_services(budget, app_paths, start_worker=True, check_payloads=True)
    try:
        yield built
    finally:
        clean = built.shutdown(2.0)
        assert clean, "the I/O thread did not stop within 2 s"
        assert budget.used(HDF5_CACHES) == 0, "an HDF5 handle was left open"


@pytest.fixture
def make_main_window(
    qtbot: Any, services: Any, settings: Settings, icons_theme: IconsTheme
) -> Iterator[Callable[..., Any]]:
    """``make_main_window(*, settings=..., platform=..., show=True, **kwargs)``."""
    import shiboken6

    from tinyh5.ui.main_window import MainWindow
    from tinyh5.ui.theme.fonts import fallback_data_font

    made: list[Any] = []

    def make(*, settings: Settings = settings, show: bool = True, **kwargs: Any) -> MainWindow:
        window = MainWindow(
            services,
            icons_theme.theme,
            icons_theme.icons,
            settings,
            fallback_data_font(),
            **kwargs,
        )
        made.append(window)
        window.restore_layout()
        if show:
            window.show()
            qtbot.waitExposed(window)
        return window

    try:
        yield make
    finally:
        for window in made:
            if shiboken6.isValid(window):
                window.release()
                window.close()
                shiboken6.delete(window)


@pytest.fixture
def main_window(make_main_window: Callable[..., Any]) -> Any:
    """A shown ``MainWindow`` on the real services."""
    return make_main_window()
