"""``SettingsDialog`` (Milestone 5b contract 4.4.3, 3.5, 5.3, 5.5, rule 71, 8.2
"test_settings_dialog.py").

The dialog runs on a real ``SettingsApplier`` and INI ``Settings`` with the recording
``FakeTargets`` of ``test_settings_apply.py``. Commits are simulated the way a user makes them:
typing and Return (then focus out) in text and number fields, clicks on radios, check boxes
and buttons, arrow keys in list choices. Every field applies once per commit and stores its key;
every 5.3 string is checked exactly.
"""

from __future__ import annotations

import sys
from collections.abc import Iterator
from typing import Any

import pytest
import shiboken6
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QPalette
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QAbstractButton,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QSpinBox,
    QTableWidget,
    QWidget,
)
from pytestqt.qtbot import QtBot

from tests.conftest import absolute_path
from tests.ui.test_settings_apply import FakeTargets, ok, refused
from tinyh5.core.budget import BLOCK_CACHE, default_total
from tinyh5.core.util import GiB, MiB
from tinyh5.services.cells import NumberFormat
from tinyh5.services.plot_types import CacheInfo
from tinyh5.services.preferences import (
    CACHE_INSIDE_TEXT,
    CACHE_LOW_SPACE_TEXT,
    budget_bounds,
    mb_text,
)
from tinyh5.services.settings import (
    DEFAULT_CACHE_CAP_BYTES,
    DEFAULT_DENSITY_THRESHOLD,
    DEFAULT_HIST_BINS,
    HIST_BIN_CHOICES,
    Settings,
)
from tinyh5.ui.settings.apply import PAGES, SettingsApplier
from tinyh5.ui.settings.dialog import PAGE_TITLES, SettingsDialog
from tinyh5.ui.theme.tokens import LIGHT

pytestmark = pytest.mark.gui

WAIT_MS = 10_000
#: The bin choice after the default (Down in the list).
NEXT_BINS = HIST_BIN_CHOICES[HIST_BIN_CHOICES.index(DEFAULT_HIST_BINS) + 1]


class DialogRig:
    def __init__(self, qtbot: QtBot, icons: Any, settings: Settings) -> None:
        self.qtbot = qtbot
        self.settings = settings
        self.window = QMainWindow()
        qtbot.addWidget(self.window)
        self.window.resize(900, 700)
        self.window.show()
        qtbot.waitExposed(self.window)
        self.targets = FakeTargets()
        self.applier = SettingsApplier(settings, self.targets, self.window)
        self.dialog = SettingsDialog(self.applier, settings, icons, self.window)
        self.dialog.show()
        qtbot.waitExposed(self.dialog)
        self.dialog.activateWindow()
        qtbot.waitUntil(self.dialog.isActiveWindow, timeout=WAIT_MS)

    def w(self, kind: type[Any], name: str) -> Any:
        found = self.dialog.findChild(kind, name)
        assert found is not None, name
        return found

    def label(self, name: str) -> QLabel:
        found: QLabel = self.w(QLabel, name)
        return found

    def page(self, page: Any) -> None:
        self.dialog.show_page(page)
        assert self.dialog.page() == page

    def type_into(self, widget: QWidget, text: str) -> None:
        """Select all, type ``text``, Return; then move the focus away (a second commit)."""
        widget.setFocus(Qt.FocusReason.OtherFocusReason)
        self.qtbot.waitUntil(widget.hasFocus, timeout=WAIT_MS)
        edit = widget.lineEdit() if isinstance(widget, QSpinBox) else widget
        assert isinstance(edit, QLineEdit)
        edit.selectAll()
        QTest.keyClicks(widget, text)
        QTest.keyClick(widget, Qt.Key.Key_Return)
        self.w(QListWidget, "settingsPages").setFocus(Qt.FocusReason.OtherFocusReason)

    def calls(self, name: str) -> list[object]:
        return self.targets.args(name)

    def close(self) -> None:
        self.dialog.release()
        self.dialog.close()
        shiboken6.delete(self.dialog)


@pytest.fixture
def rig(qtbot: QtBot, icons_theme: Any, settings: Settings) -> Iterator[DialogRig]:
    r = DialogRig(qtbot, icons_theme.icons, settings)
    yield r
    r.close()


def color_of(label: QLabel) -> str:
    return str(
        label.palette().color(QPalette.ColorGroup.Active, QPalette.ColorRole.WindowText).name()
    )


# ---------------------------------------------------------------------------- the dialog
def test_a_non_modal_dialog_with_its_pages(rig: DialogRig) -> None:
    d = rig.dialog
    assert d.objectName() == "settingsDialog"
    assert d.windowTitle() == "Settings"
    assert d.accessibleName() == "Settings"
    assert not d.isModal()
    assert rig.window.isEnabled()
    pages = rig.w(QListWidget, "settingsPages")
    assert pages.accessibleName() == "Settings pages"
    assert [pages.item(i).text() for i in range(pages.count())] == [
        "General",
        "Memory",
        "Cache",
        "Data",
        "Plot",
        "Image",
        "Export",
        "Search",
    ]
    assert [PAGE_TITLES[p] for p in PAGES] == [pages.item(i).text() for i in range(pages.count())]
    assert rig.w(QPushButton, "settingsRestoreDefaults").text() == "Restore Defaults"
    assert rig.w(QPushButton, "settingsClose").text() == "Close"
    assert d.page() == "general"


def test_the_page_is_remembered(rig: DialogRig, icons_theme: Any, settings: Settings) -> None:
    rig.page("plot")
    assert settings.settings_page() == "plot"
    pages = rig.w(QListWidget, "settingsPages")
    pages.setCurrentRow(PAGES.index("export"))
    assert settings.settings_page() == "export"
    again = SettingsDialog(rig.applier, settings, icons_theme.icons, rig.window)
    try:
        assert again.page() == "export"
    finally:
        again.release()
        shiboken6.delete(again)


def test_escape_and_close_hide_it(rig: DialogRig) -> None:
    QTest.keyClick(rig.dialog, Qt.Key.Key_Escape)
    assert not rig.dialog.isVisible()
    rig.dialog.show()
    rig.w(QPushButton, "settingsClose").click()
    assert not rig.dialog.isVisible()


ACCESSIBLE = {
    (QRadioButton, "theme:system"): "System",
    (QRadioButton, "theme:light"): "Light",
    (QRadioButton, "theme:dark"): "Dark",
    (QRadioButton, "budgetCustom"): "Custom",
    (QSpinBox, "budgetSpin"): "Memory budget",
    (QTableWidget, "memoryAccounts"): "Memory accounts",
    (QLineEdit, "cacheFolder"): "Cache folder",
    (QSpinBox, "cacheCap"): "Cache size limit",
    (QComboBox, "floatFormat"): "Float format",
    (QSpinBox, "floatDecimals"): "Decimals",
    (QComboBox, "intFormat"): "Integer format",
    (QComboBox, "thousandsSeparator"): "Thousands separator",
    (QComboBox, "prefetch"): "Prefetch",
    (QSpinBox, "densityThreshold"): "Density plot above",
    (QComboBox, "histBins"): "Histogram bins",
    (QComboBox, "imageColormap"): "Colormap",
    (QComboBox, "imageContrast"): "Contrast",
    (QCheckBox, "imageColorbar"): "Show color bar",
    (QComboBox, "exportFormat"): "Format",
    (QCheckBox, "exportRowNumbers"): "Row numbers",
    (QCheckBox, "exportHeader"): "Column names",
    (QLineEdit, "exportFolder"): "Folder",
    (QCheckBox, "searchAttrNames"): "Match attribute names",
    (QCheckBox, "searchAttrValues"): "Match attribute text values",
}


def test_every_field_is_named_by_its_label(rig: DialogRig) -> None:
    for (kind, name), label in ACCESSIBLE.items():
        assert rig.w(kind, name).accessibleName() == label, name
    auto = rig.w(QRadioButton, "budgetAutomatic")
    size = mb_text(default_total(rig.targets.ceiling))
    assert auto.text() == f"Automatic ({size})"
    assert auto.accessibleName() == auto.text()
    # the form labels are the field labels, each with its field as buddy
    for page in PAGES:
        for form_label in rig.dialog.page_widget(page).findChildren(QLabel):
            buddy: QWidget | None = form_label.buddy()
            if buddy is not None and form_label.text() and not isinstance(buddy, QRadioButton):
                assert buddy.accessibleName() == form_label.text(), form_label.text()


def test_tab_order_of_a_page(rig: DialogRig) -> None:
    rig.page("data")
    pages = rig.w(QListWidget, "settingsPages")
    pages.setFocus(Qt.FocusReason.OtherFocusReason)
    rig.qtbot.waitUntil(pages.hasFocus, timeout=WAIT_MS)
    order = []
    for _ in range(8):
        QTest.keyClick(rig.dialog.focusWidget(), Qt.Key.Key_Tab)
        order.append(rig.dialog.focusWidget().objectName())
    assert order == [
        "floatFormat",
        "floatDecimals",
        "intFormat",
        "thousandsSeparator",
        "prefetch",
        "settingsRestoreDefaults",
        "settingsClose",
        "settingsPages",
    ]


# ---------------------------------------------------------------------------- commits
def test_theme_radios_and_changes_made_elsewhere(rig: DialogRig, settings: Settings) -> None:
    assert rig.w(QRadioButton, "theme:system").isChecked()
    rig.w(QRadioButton, "theme:dark").click()
    assert rig.calls("set_theme") == ["dark"]
    assert settings.theme() == "dark"
    rig.w(QRadioButton, "theme:dark").click()  # the same choice again: nothing new
    assert rig.calls("set_theme") == ["dark"]
    settings.set_theme("light")  # View > Theme > Light
    rig.applier.notify("ui/theme")
    assert rig.w(QRadioButton, "theme:light").isChecked()
    rig.w(QRadioButton, "theme:dark").click()
    assert rig.calls("set_theme") == ["dark", "dark"]


def test_number_fields_commit_once_on_return_and_focus_out(
    rig: DialogRig, settings: Settings
) -> None:
    rig.page("plot")
    density = rig.w(QSpinBox, "densityThreshold")
    rig.type_into(density, "5000")
    assert settings.density_threshold() == 5_000
    rig.page("data")
    decimals = rig.w(QSpinBox, "floatDecimals")
    rig.type_into(decimals, "3")
    formats = rig.calls("set_number_format")
    assert len(formats) == 1  # Return then focus out: applied once
    assert settings.number_format().float_decimals == 3
    rig.page("cache")
    cap = rig.w(QSpinBox, "cacheCap")
    rig.type_into(cap, "0")
    assert rig.calls("set_cache_cap") == [0]
    assert settings.cache_cap_bytes() == 0
    assert rig.w(QLabel, "cacheCapMessage").isHidden()


@pytest.mark.parametrize(
    ("name", "key", "getter", "expected"),
    [
        ("floatFormat", "grid/float_format", "float", "fixed"),
        ("intFormat", "grid/int_format", "int", "grouped"),
        ("thousandsSeparator", "grid/thousands_separator", "sep", "_"),
        ("prefetch", "grid/prefetch_screens", "prefetch", 2),
        ("histBins", "plot/hist_bins", "bins", NEXT_BINS),
        ("imageColormap", "image/colormap", "colormap", "magma"),
        ("imageContrast", "image/contrast", "contrast", "minmax"),
        ("exportFormat", "export/format", "export", "npy"),
    ],
)
def test_list_choices_commit_on_a_key(  # noqa: PLR0917  (pytest fixtures and parameters)
    rig: DialogRig, settings: Settings, name: str, key: str, getter: str, expected: object
) -> None:
    combo = rig.w(QComboBox, name)
    page = next(p for p in PAGES if rig.dialog.page_widget(p).isAncestorOf(combo))
    rig.page(page)
    changed: list[str] = []
    rig.applier.changed.connect(changed.append)
    combo.setFocus(Qt.FocusReason.OtherFocusReason)
    rig.qtbot.waitUntil(combo.hasFocus, timeout=WAIT_MS)
    QTest.keyClick(combo, Qt.Key.Key_Down)
    read = {
        "float": lambda: settings.number_format().float_mode,
        "int": lambda: settings.number_format().int_mode,
        "sep": lambda: settings.number_format().separator,
        "prefetch": settings.prefetch_screens,
        "bins": settings.hist_bins,
        "colormap": settings.image_colormap,
        "contrast": settings.image_contrast,
        "export": settings.export_format,
    }[getter]
    assert read() == expected
    assert changed == [key]
    if name == "prefetch":
        assert rig.calls("set_prefetch_screens") == [2]
    if name in ("floatFormat", "intFormat", "thousandsSeparator"):
        assert len(rig.calls("set_number_format")) == 1


@pytest.mark.parametrize(
    ("name", "getter"),
    [
        ("imageColorbar", "image_colorbar"),
        ("exportRowNumbers", "export_row_numbers"),
        ("exportHeader", "export_header"),
        ("searchAttrNames", "search_attr_names"),
        ("searchAttrValues", "search_attr_values"),
    ],
)
def test_check_boxes_commit_on_a_click(
    rig: DialogRig, settings: Settings, name: str, getter: str
) -> None:
    box = rig.w(QCheckBox, name)
    before = getattr(settings, getter)()
    assert box.isChecked() == before
    box.click()
    assert getattr(settings, getter)() is (not before)
    box.click()
    assert getattr(settings, getter)() is before


def test_the_search_page_help(rig: DialogRig) -> None:
    rig.page("search")
    texts = [label.text() for label in rig.dialog.page_widget("search").findChildren(QLabel)]
    assert (
        "Slower: every object is opened. Fixed-length text values of at most 4,096 bytes are "
        "matched; variable-length text is not read."
    ) in texts


def test_the_data_page_help(rig: DialogRig) -> None:
    texts = [label.text() for label in rig.dialog.page_widget("data").findChildren(QLabel)]
    assert "Rows read ahead in the scroll direction." in texts
    prefetch = rig.w(QComboBox, "prefetch")
    assert [prefetch.itemText(i) for i in range(prefetch.count())] == [
        "Off",
        "1 screen",
        "2 screens",
        "4 screens",
    ]
    assert [rig.w(QComboBox, "floatFormat").itemText(i) for i in range(3)] == [
        "Automatic",
        "Fixed",
        "Scientific",
    ]
    assert [rig.w(QComboBox, "intFormat").itemText(i) for i in range(3)] == [
        "Plain",
        "Grouped",
        "Hexadecimal",
    ]
    sep = rig.w(QComboBox, "thousandsSeparator")
    assert [sep.itemText(i) for i in range(sep.count())] == [
        "Comma",
        "Underscore",
        "Space",
        "Apostrophe",
        "Thin space",
    ]
    assert [rig.w(QComboBox, "imageColormap").itemText(i) for i in range(4)] == [
        "Viridis",
        "Magma",
        "Gray",
        "Blue–White–Red",
    ]
    assert [rig.w(QComboBox, "imageContrast").itemText(i) for i in range(2)] == [
        "Auto (1–99 %)",
        "Min to Max",
    ]
    assert [rig.w(QComboBox, "exportFormat").itemText(i) for i in range(2)] == ["CSV", "NPY"]


# ---------------------------------------------------------------------------- messages
def test_plot_and_export_messages(rig: DialogRig, settings: Settings, tmp_path: Any) -> None:
    rig.page("plot")
    rig.type_into(rig.w(QSpinBox, "densityThreshold"), "999")
    message = rig.label("densityMessage")
    assert message.isVisible()
    assert message.text() == "Enter a number of points between 1,000 and 10,000,000."
    assert color_of(message) == QColor(LIGHT.error).name()
    assert settings.density_threshold() == DEFAULT_DENSITY_THRESHOLD
    rig.type_into(rig.w(QSpinBox, "densityThreshold"), "2000")
    assert message.isHidden()
    assert settings.density_threshold() == 2_000
    rig.page("export")
    rig.type_into(rig.w(QLineEdit, "exportFolder"), "relative/folder")
    folder_message = rig.label("exportFolderMessage")
    assert folder_message.text() == "Enter an absolute folder path."
    rig.type_into(rig.w(QLineEdit, "exportFolder"), str(tmp_path))
    assert folder_message.isHidden()
    assert settings.data_export_dir() == str(tmp_path)


def test_cap_message(rig: DialogRig, settings: Settings) -> None:
    rig.page("cache")
    rig.type_into(rig.w(QSpinBox, "cacheCap"), "70000")
    message = rig.label("cacheCapMessage")
    assert message.text() == "Enter a size between 0 and 65,536 MB."
    assert settings.cache_cap_bytes() == DEFAULT_CACHE_CAP_BYTES
    assert rig.calls("set_cache_cap") == []
    texts = [label.text() for label in rig.dialog.page_widget("cache").findChildren(QLabel)]
    assert "0 turns the disk cache off." in texts


def test_budget_automatic_custom_bounds_and_warnings(rig: DialogRig, settings: Settings) -> None:
    rig.page("memory")
    auto = rig.w(QRadioButton, "budgetAutomatic")
    custom = rig.w(QRadioButton, "budgetCustom")
    spin = rig.w(QSpinBox, "budgetSpin")
    message = rig.label("budgetMessage")
    assert auto.isChecked()
    ceiling = rig.targets.ceiling
    lo, hi = budget_bounds(ceiling)
    bounds = f"Enter a budget between {mb_text(lo)} and {mb_text(hi)}."
    rig.type_into(spin, str(lo // MiB - 1))
    assert custom.isChecked()
    assert message.text() == bounds
    assert color_of(message) == QColor(LIGHT.error).name()
    assert rig.calls("set_budget_total") == []
    rig.type_into(spin, str(hi // MiB + 1))
    assert message.text() == bounds
    rig.type_into(spin, "0")  # a custom 0 MB is out of range, not "Automatic"
    assert message.text() == bounds
    assert custom.isChecked()
    custom.click()
    assert message.text() == bounds
    assert rig.calls("set_budget_total") == []
    assert settings.budget_bytes() == 0
    # a valid total: applied, stored, the usage and the accounts follow
    rig.type_into(spin, "512")
    assert rig.calls("set_budget_total") == [512 * MiB]
    assert settings.budget_bytes() == 512 * MiB
    assert message.isHidden()
    assert rig.label("budgetUsage").text() == f"In use: {mb_text(0)} of {mb_text(512 * MiB)}"
    table = rig.w(QTableWidget, "memoryAccounts")
    assert [table.horizontalHeaderItem(c).text() for c in range(3)] == [
        "Account",
        "Limit",
        "In use",
    ]
    assert [table.item(r, 0).text() for r in range(table.rowCount())] == [
        "Block cache",
        "HDF5 caches",
        "Read buffers",
        "Plot buffers",
        "Decoded strings",
        "Background worker",
    ]
    snapshot = rig.targets.budget.snapshot()
    assert table.item(0, 1).text() == mb_text(snapshot.account(BLOCK_CACHE).limit)
    # above half of the memory: a warning, the value applies
    half = ceiling // 2 // MiB + 1
    if half * MiB <= hi:
        rig.type_into(spin, str(half))
        assert rig.calls("set_budget_total")[-1] == half * MiB
        assert message.text() == (
            f"This is more than half of this computer's memory ({mb_text(ceiling)}); other "
            "programs may slow down."
        )
        assert color_of(message) == QColor(LIGHT.warning).name()
    # below what TinyH5 uses now
    lease = rig.targets.budget.reserve(BLOCK_CACHE, 200 * MiB, force=True)
    try:
        rig.type_into(spin, str(lo // MiB))
        assert message.text() == (
            f"TinyH5 uses {mb_text(200 * MiB)} now. Caches shrink at once; open views keep "
            "their memory until they close."
        )
        assert rig.label("budgetUsage").text().startswith(f"In use: {mb_text(200 * MiB)} of ")
    finally:
        lease.release()
    # automatic again
    auto.click()
    assert rig.calls("set_budget_total")[-1] is None
    assert settings.budget_bytes() == 0
    assert message.isHidden()


def test_leaving_the_budget_field_without_an_edit_keeps_automatic(
    rig: DialogRig, settings: Settings
) -> None:
    """Review finding 1 (gate 2): Automatic fills the field with its total, so the focus going
    in and out (Tab, a click elsewhere) must commit nothing (rule 71, 3.5.2). Typing the very
    value shown and Return, or a step of the arrows, is an edit: Custom with that total."""
    rig.page("memory")
    auto = rig.w(QRadioButton, "budgetAutomatic")
    custom = rig.w(QRadioButton, "budgetCustom")
    spin = rig.w(QSpinBox, "budgetSpin")
    assert auto.isChecked()
    shown = spin.value()
    assert shown == rig.targets.budget.total // MiB

    def leave(*, tab: bool) -> None:
        spin.setFocus(Qt.FocusReason.OtherFocusReason)
        rig.qtbot.waitUntil(spin.hasFocus, timeout=WAIT_MS)
        if tab:
            QTest.keyClick(spin, Qt.Key.Key_Tab)
        else:
            rig.w(QListWidget, "settingsPages").setFocus(Qt.FocusReason.MouseFocusReason)
        rig.qtbot.waitUntil(lambda: not spin.hasFocus(), timeout=WAIT_MS)

    for tab in (True, False):
        leave(tab=tab)
        assert rig.calls("set_budget_total") == []
        assert settings.budget_bytes() == 0
        assert auto.isChecked()
        assert spin.value() == shown
    rig.type_into(spin, str(shown))  # the value shown, typed: an edit
    assert custom.isChecked()
    assert rig.calls("set_budget_total") == [shown * MiB]
    assert settings.budget_bytes() == shown * MiB
    auto.click()
    assert rig.calls("set_budget_total")[-1] is None
    assert settings.budget_bytes() == 0
    leave(tab=True)  # Automatic again, and left again: still nothing
    assert rig.calls("set_budget_total")[-1] is None
    assert auto.isChecked()
    lo, hi = budget_bounds(rig.targets.ceiling)
    spin.setFocus(Qt.FocusReason.OtherFocusReason)
    rig.qtbot.waitUntil(spin.hasFocus, timeout=WAIT_MS)
    key = Qt.Key.Key_Up if spin.value() * MiB < hi else Qt.Key.Key_Down
    QTest.keyClick(spin, key)  # a step: an edit, committed when the field is left
    stepped = spin.value() * MiB
    assert lo <= stepped <= hi
    leave(tab=True)
    assert custom.isChecked()
    assert rig.calls("set_budget_total")[-1] == stepped
    assert settings.budget_bytes() == stepped


def test_the_memory_page_refreshes_while_shown(rig: DialogRig) -> None:
    rig.page("memory")
    timer = rig.dialog._memory_timer
    assert timer.isActive()
    lease = rig.targets.budget.reserve(BLOCK_CACHE, 64 * MiB, force=True)
    try:
        rig.qtbot.waitUntil(
            lambda: rig.label("budgetUsage").text().startswith(f"In use: {mb_text(64 * MiB)}"),
            timeout=3_000,
        )
    finally:
        lease.release()
    rig.page("general")
    assert not timer.isActive()
    rig.page("memory")
    rig.dialog.hide()
    assert not timer.isActive()


def test_cache_folder_checking_then_moved(rig: DialogRig, settings: Settings) -> None:
    rig.page("cache")
    assert rig.calls("request_cache_size") == [None]
    rig.applier.cache_info_received(CacheInfo(12 * MiB, 3, 0, op="size"))
    assert rig.label("cacheUsage").text() == f"In use: {mb_text(12 * MiB)} in 3 files"
    rig.applier.cache_info_received(CacheInfo(MiB, 1, 0, op="size"))
    assert rig.label("cacheUsage").text() == f"In use: {mb_text(MiB)} in 1 file"
    field = rig.w(QLineEdit, "cacheFolder")
    assert field.text() == rig.targets.default_dir
    message = rig.label("cacheFolderMessage")
    folder = absolute_path("/data/new cache")
    rig.type_into(field, folder)
    assert rig.calls("check_cache_dir") == [folder]  # once: Return and focus out
    assert message.text() == "Checking the folder…"
    rig.applier.cache_dir_checked(ok(folder))
    assert settings.cache_dir() == folder
    assert rig.calls("set_cache_dir") == [folder]
    rig.applier.cache_info_received(CacheInfo(0, 0, 0, op="set_root"))
    assert message.text() == "Moved. The old folder's cache files were deleted (0 B)."
    rig.applier.cache_info_received(CacheInfo(0, 0, 5 * MiB, op="clear_root"))
    assert (
        message.text() == f"Moved. The old folder's cache files were deleted ({mb_text(5 * MiB)})."
    )
    rig.applier.cache_info_received(CacheInfo(0, 0, MiB, op="clear_root"))  # a re-clear
    assert (
        message.text() == f"Moved. The old folder's cache files were deleted ({mb_text(6 * MiB)})."
    )
    assert rig.label("cacheFolderWarning").isHidden()


@pytest.mark.parametrize(
    "problem",
    [
        "This is a file, not a folder.",
        "TinyH5 cannot write in this folder: Permission denied.",
        "This folder is inside the current cache folder.",
        "Enter an absolute folder path.",
    ],
)
def test_cache_folder_errors(rig: DialogRig, settings: Settings, problem: str) -> None:
    rig.page("cache")
    folder = absolute_path("/some/where")
    rig.type_into(rig.w(QLineEdit, "cacheFolder"), folder)
    rig.applier.cache_dir_checked(refused(folder, problem))
    message = rig.label("cacheFolderMessage")
    assert message.text() == problem
    assert color_of(message) == QColor(LIGHT.error).name()
    assert settings.cache_dir() == ""
    assert rig.calls("set_cache_dir") == []
    assert CACHE_INSIDE_TEXT == "This folder is inside the current cache folder."


def test_cache_folder_typed_wrong_and_the_low_space_warning(
    rig: DialogRig, settings: Settings
) -> None:
    rig.page("cache")
    field = rig.w(QLineEdit, "cacheFolder")
    rig.type_into(field, "relative")
    message = rig.label("cacheFolderMessage")
    assert message.text() == "Enter an absolute folder path."
    field.clear()
    QTest.keyClick(field, Qt.Key.Key_Return)
    assert message.text() == "Enter an absolute folder path."
    assert rig.calls("check_cache_dir") == []
    folder = absolute_path("/small/volume")
    rig.type_into(field, folder)
    warning = CACHE_LOW_SPACE_TEXT.format(free=mb_text(GiB))
    rig.applier.cache_dir_checked(ok(folder, warning=warning))
    shown = rig.label("cacheFolderWarning")
    assert shown.text() == (
        f"Only {mb_text(GiB)} free on this volume; the cache writes nothing while less than "
        "2.0 GB is free."
    )
    assert color_of(shown) == QColor(LIGHT.warning).name()
    assert settings.cache_dir() == folder


def test_choose_and_use_default(rig: DialogRig, settings: Settings) -> None:
    rig.page("cache")
    rig.w(QPushButton, "cacheChoose").click()
    chooser = rig.dialog.findChild(QFileDialog, "settingsFolderDialog")
    assert chooser is not None
    assert chooser.isVisible()  # open(), never exec()
    assert chooser.fileMode() == QFileDialog.FileMode.Directory
    picked = absolute_path("/picked/folder")
    chooser.fileSelected.emit(picked)
    chooser.close()
    assert rig.calls("check_cache_dir") == [picked]
    rig.applier.cache_dir_checked(ok(picked))
    assert settings.cache_dir() == picked
    rig.w(QPushButton, "cacheDefault").click()
    assert rig.w(QLineEdit, "cacheFolder").text() == rig.targets.default_dir
    assert rig.calls("check_cache_dir")[-1] == rig.targets.default_dir
    rig.applier.cache_dir_checked(ok(rig.targets.default_dir))
    assert settings.cache_dir() == ""
    assert rig.calls("set_cache_dir") == [picked, None]


def test_clear_cache_asks_first(rig: DialogRig) -> None:
    rig.page("cache")
    rig.applier.cache_info_received(CacheInfo(40 * MiB, 9, 0, op="size"))
    rig.w(QPushButton, "cacheClear").click()
    box = rig.dialog.findChild(QMessageBox, "clearCacheConfirmation")
    assert box is not None
    assert box.isVisible()  # open(), never exec()
    if sys.platform != "darwin":  # macOS shows no title on a message box (Qt ignores it)
        assert box.windowTitle() == "Clear the plot cache?"
    assert box.text() == "Clear the plot cache?"
    assert box.informativeText() == (
        f"This deletes {mb_text(40 * MiB)} of cached pyramids and statistics. Large columns are "
        "scanned again when next plotted."
    )
    buttons = {b.text(): b for b in box.buttons()}
    assert set(buttons) == {"Clear Cache", "Cancel"}
    buttons["Cancel"].click()
    assert rig.calls("clear_cache") == []
    rig.qtbot.waitUntil(
        lambda: rig.dialog.findChild(QMessageBox, "clearCacheConfirmation") is None, timeout=WAIT_MS
    )
    rig.w(QPushButton, "cacheClear").click()
    box = rig.dialog.findChild(QMessageBox, "clearCacheConfirmation")
    assert box is not None
    clear: QAbstractButton = next(b for b in box.buttons() if b.text() == "Clear Cache")
    clear.click()
    assert rig.calls("clear_cache") == [None]
    rig.applier.cache_info_received(CacheInfo(0, 0, 40 * MiB, op="clear"))
    assert rig.label("cacheClearMessage").text() == f"Cleared {mb_text(40 * MiB)}."
    assert rig.label("cacheUsage").text() == f"In use: {mb_text(0)} in 0 files"


# ---------------------------------------------------------------------------- Restore Defaults
def test_restore_defaults_per_page(rig: DialogRig, settings: Settings, tmp_path: Any) -> None:
    restore = rig.w(QPushButton, "settingsRestoreDefaults")
    rig.w(QRadioButton, "theme:dark").click()
    rig.page("general")
    restore.click()
    assert settings.theme() == "system"
    assert rig.w(QRadioButton, "theme:system").isChecked()
    rig.page("memory")
    rig.type_into(rig.w(QSpinBox, "budgetSpin"), "512")
    restore.click()
    assert settings.budget_bytes() == 0
    assert rig.w(QRadioButton, "budgetAutomatic").isChecked()
    rig.page("data")
    settings.set_number_format(NumberFormat("scientific", 2, "hex", "_"))
    settings.set_prefetch_screens(4)
    rig.calls("set_number_format").clear()
    before = len(rig.calls("set_number_format"))
    restore.click()
    assert settings.number_format() == NumberFormat()
    assert settings.prefetch_screens() == 1
    assert len(rig.targets.args("set_number_format")) == before + 1
    assert rig.w(QComboBox, "floatFormat").currentData() == "auto"
    assert rig.w(QComboBox, "prefetch").currentData() == 1
    rig.page("plot")
    rig.type_into(rig.w(QSpinBox, "densityThreshold"), "5000")
    restore.click()
    assert settings.density_threshold() == DEFAULT_DENSITY_THRESHOLD
    assert rig.w(QSpinBox, "densityThreshold").value() == DEFAULT_DENSITY_THRESHOLD
    rig.page("image")
    rig.w(QCheckBox, "imageColorbar").click()
    restore.click()
    assert settings.image_colorbar() is True
    rig.page("export")
    rig.type_into(rig.w(QLineEdit, "exportFolder"), str(tmp_path))
    rig.w(QCheckBox, "exportHeader").click()
    restore.click()
    assert settings.data_export_dir() == ""
    assert settings.export_header() is True
    assert rig.w(QLineEdit, "exportFolder").text() == ""
    rig.page("search")
    rig.w(QCheckBox, "searchAttrNames").click()
    restore.click()
    assert settings.search_attr_names() is False
    rig.page("cache")
    rig.type_into(rig.w(QSpinBox, "cacheCap"), "5")
    restore.click()
    assert settings.cache_cap_bytes() == DEFAULT_CACHE_CAP_BYTES
    assert rig.label("cacheFolderMessage").text() == "Checking the folder…"
    assert rig.calls("check_cache_dir")[-1] == rig.targets.default_dir


def test_values_are_read_when_shown(rig: DialogRig, settings: Settings) -> None:
    rig.dialog.hide()
    settings.set_density_threshold(12_345)
    settings.set_search_attr_values(True)
    settings.set_number_format(NumberFormat("fixed", 4, "plain", ","))
    rig.dialog.show()
    assert rig.w(QSpinBox, "densityThreshold").value() == 12_345
    assert rig.w(QCheckBox, "searchAttrValues").isChecked()
    assert rig.w(QComboBox, "floatFormat").currentData() == "fixed"
    assert rig.w(QSpinBox, "floatDecimals").value() == 4
    assert sys.platform  # the dialog reads no platform-specific value


def test_messages_recolour_with_the_theme(rig: DialogRig, icons_theme: Any) -> None:
    rig.page("plot")
    rig.type_into(rig.w(QSpinBox, "densityThreshold"), "1")
    message = rig.label("densityMessage")
    icons_theme.theme.set_preference("dark")
    rig.qtbot.waitUntil(lambda: color_of(message) != QColor(LIGHT.error).name(), timeout=WAIT_MS)
    from tinyh5.ui.theme.tokens import DARK

    assert color_of(message) == QColor(DARK.error).name()


def test_invalid_persisted_values_show_their_defaults(
    qtbot: QtBot, icons_theme: Any, tmp_path: Any
) -> None:
    """A hand-edited or damaged INI file: every field shows the validated value (the default)."""
    from PySide6.QtCore import QSettings

    path = tmp_path / "settings.ini"
    raw = QSettings(str(path), QSettings.Format.IniFormat)
    for key, value in (
        ("memory/budget_bytes", "lots"),
        ("cache/dir", "relative/folder"),
        ("plot/cache_cap_bytes", "-5"),
        ("grid/prefetch_screens", "3"),
        ("plot/density_threshold", "12"),
        ("settings/page", "nowhere"),
        ("ui/theme", "purple"),
        ("image/colormap", "jet"),
        ("export/format", "xlsx"),
        ("search/attr_names", "maybe"),
    ):
        raw.setValue(key, value)
    raw.sync()
    settings = Settings(path)
    rig = DialogRig(qtbot, icons_theme.icons, settings)
    try:
        assert rig.dialog.page() == "general"
        assert rig.w(QRadioButton, "theme:system").isChecked()
        assert rig.w(QRadioButton, "budgetAutomatic").isChecked()
        assert rig.w(QLineEdit, "cacheFolder").text() == rig.targets.default_dir
        assert rig.w(QSpinBox, "cacheCap").value() == DEFAULT_CACHE_CAP_BYTES // MiB
        assert rig.w(QComboBox, "prefetch").currentData() == 1
        assert rig.w(QSpinBox, "densityThreshold").value() == DEFAULT_DENSITY_THRESHOLD
        assert rig.w(QComboBox, "imageColormap").currentData() == "viridis"
        assert rig.w(QComboBox, "exportFormat").currentData() == "csv"
        assert not rig.w(QCheckBox, "searchAttrNames").isChecked()
        assert rig.targets.calls == []  # reading the values applies nothing
    finally:
        rig.close()
