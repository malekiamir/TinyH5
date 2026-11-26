"""The Settings dialog (Milestone 5b contract 4.4.3, 3.5.1-3.5.4, 5.3, 5.5, rule 71). UI thread
only.

:class:`SettingsDialog` (objectName ``settingsDialog``, title "Settings") is non-modal: the
window shows it with ``show()`` and raises it again on a second ⌘, (rule 7: never ``exec()``),
so every change is visible behind it. A page list on the left ("Settings pages": General,
Memory, Cache, Data, Plot, Image, Export, Search) switches the page shown (remembered as
``settings/page``); "Restore Defaults" applies the defaults of the page shown and "Close" (or
Escape) hides the dialog. There is no OK or Cancel: a field commits when the user commits it
(Return or focus out of a text or number field, a click on a radio, a check box or a list
choice), never on each keystroke, through :meth:`SettingsApplier.apply`; an invalid value shows
its 5.3 message under the field in the error colour and changes nothing, a warning in the
warning colour. A field commits a value once (Return then focus out applies it once).

The dialog reads every value from ``Settings`` when it is shown and again for each
``SettingsApplier.changed(key)``, so changes made elsewhere (the theme and number format menus,
the image controls) show in an open dialog. The Memory page reads the budget's snapshot when
shown and once a second while it is the page shown; the Cache page asks for the cache's size
when shown and follows every ``CacheInfo`` (its ``op`` says what answered). Folder choosers
and the Clear Cache confirmation open with ``open()``.

Colours are the theme's tokens (the application style's ``TinyStyle.tokens``), read again on
every palette change, so a theme switch recolours the messages.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Final

import shiboken6
from PySide6.QtCore import QEvent, Qt, QTimer
from PySide6.QtGui import QColor, QHideEvent, QPalette, QShowEvent
from PySide6.QtWidgets import (
    QAbstractItemView,
    QAbstractSpinBox,
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QSpinBox,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from tinyh5.core.budget import ACCOUNTS, default_total
from tinyh5.core.util import MiB
from tinyh5.services.cells import SEPARATORS
from tinyh5.services.plot_cache import CacheDirCheck
from tinyh5.services.plot_types import CacheInfo
from tinyh5.services.preferences import (
    ABSOLUTE_FOLDER_TEXT,
    budget_warning,
    mb_text,
    validate_budget,
)
from tinyh5.services.settings import HIST_BIN_CHOICES, Settings
from tinyh5.ui.image.model import COLORMAP_TEXTS, CONTRAST_TEXTS
from tinyh5.ui.settings.apply import (
    DEFAULTS,
    KEY_BUDGET,
    KEY_CACHE_CAP,
    KEY_CACHE_DIR,
    KEY_DENSITY,
    KEY_EXPORT_DIR,
    KEY_EXPORT_FORMAT,
    KEY_EXPORT_HEADER,
    KEY_EXPORT_ROW_NUMBERS,
    KEY_FLOAT_DECIMALS,
    KEY_FLOAT_FORMAT,
    KEY_HIST_BINS,
    KEY_IMAGE_COLORBAR,
    KEY_IMAGE_COLORMAP,
    KEY_IMAGE_CONTRAST,
    KEY_INT_FORMAT,
    KEY_PREFETCH,
    KEY_SEARCH_ATTR_NAMES,
    KEY_SEARCH_ATTR_VALUES,
    KEY_SEPARATOR,
    KEY_THEME,
    PAGE_KEYS,
    PAGES,
    SettingsApplier,
    SettingsPage,
)
from tinyh5.ui.theme import log_override_error
from tinyh5.ui.theme.icons import IconSet
from tinyh5.ui.theme.tokens import LIGHT, Palette, Space, Type
from tinyh5.ui.widgets.states import scaled_font

__all__ = [
    "ACCOUNT_NAMES",
    "CACHE_CHECKING_TEXT",
    "CACHE_CLEARED_TEXT",
    "CACHE_CLEAR_TEXT",
    "CACHE_CLEAR_TITLE",
    "CACHE_MOVED_TEXT",
    "CACHE_USAGE_TEXT",
    "MEMORY_USAGE_TEXT",
    "PAGE_TITLES",
    "SettingsDialog",
]

log = logging.getLogger(__name__)

#: The page list's titles, in order (5.3).
PAGE_TITLES: Final[dict[SettingsPage, str]] = {
    "general": "General",
    "memory": "Memory",
    "cache": "Cache",
    "data": "Data",
    "plot": "Plot",
    "image": "Image",
    "export": "Export",
    "search": "Search",
}
#: The Memory page's account rows (``core.budget.ACCOUNTS`` order).
ACCOUNT_NAMES: Final[dict[str, str]] = {
    "block_cache": "Block cache",
    "hdf5_caches": "HDF5 caches",
    "read_scratch": "Read buffers",
    "plot_buffers": "Plot buffers",
    "decoded_strings": "Decoded strings",
    "worker": "Background worker",
}

# -- the strings of contract 5.3 (rule 39; the validation messages are ``preferences``') ---------
MEMORY_USAGE_TEXT: Final = "In use: {used} of {total}"
AUTOMATIC_TEXT: Final = "Automatic ({size})"
CACHE_CHECKING_TEXT: Final = "Checking the folder…"
CACHE_MOVED_TEXT: Final = "Moved. The old folder's cache files were deleted ({freed})."
CACHE_USAGE_TEXT: Final = "In use: {size} in {n:,} files"
CACHE_CLEAR_TITLE: Final = "Clear the plot cache?"
CACHE_CLEAR_TEXT: Final = (
    "This deletes {size} of cached pyramids and statistics. Large columns are scanned again "
    "when next plotted."
)
CACHE_CLEARED_TEXT: Final = "Cleared {freed}."
CAP_HELP_TEXT: Final = "0 turns the disk cache off."
PREFETCH_HELP_TEXT: Final = "Rows read ahead in the scroll direction."
ATTR_VALUES_HELP_TEXT: Final = (
    "Slower: every object is opened. Fixed-length text values of at most 4,096 bytes are "
    "matched; variable-length text is not read."
)

_FLOAT_CHOICES: Final = (("Automatic", "auto"), ("Fixed", "fixed"), ("Scientific", "scientific"))
_INT_CHOICES: Final = (("Plain", "plain"), ("Grouped", "grouped"), ("Hexadecimal", "hex"))
_SEPARATOR_CHOICES: Final = (
    ("Comma", "comma"),
    ("Underscore", "underscore"),
    ("Space", "space"),
    ("Apostrophe", "apostrophe"),
    ("Thin space", "thin_space"),
)
_PREFETCH_CHOICES: Final = (("Off", 0), ("1 screen", 1), ("2 screens", 2), ("4 screens", 4))
_THEME_CHOICES: Final = (("System", "system"), ("Light", "light"), ("Dark", "dark"))
_COLORMAPS: Final = ("viridis", "magma", "gray", "diverging")
_CONTRASTS: Final = ("auto", "minmax")
_EXPORT_FORMATS: Final = (("CSV", "csv"), ("NPY", "npy"))
#: Number fields accept more than their bounds, so an out-of-range value reaches the
#: validation and shows its message instead of being clamped silently.
_SPIN_MAX: Final = 2_000_000_000
#: The Memory page's refresh while shown (ms).
_MEMORY_REFRESH_MS: Final = 1_000
_SEPARATOR_KEYS: Final[dict[str, str]] = {char: name for name, char in SEPARATORS.items()}
_UNSET: Final = object()
#: The committed budget after a custom 0 MB (refused; "Automatic" is the radio).
_CUSTOM_ZERO: Final = object()
#: Events after which the messages take their colours from the theme again.
_PALETTE_EVENTS: Final = frozenset(
    {
        QEvent.Type.PaletteChange,
        QEvent.Type.ApplicationPaletteChange,
        QEvent.Type.StyleChange,
    }
)


def _tokens() -> Palette:
    tokens = getattr(QApplication.style(), "tokens", None)
    return tokens if isinstance(tokens, Palette) else LIGHT


def _files_text(n: int) -> str:
    return CACHE_USAGE_TEXT.format(size="{size}", n=n).replace(" 1 files", " 1 file")


class _Message(QLabel):
    """A message under a field: plain text, word-wrapped, in the colour of its level."""

    def __init__(self, name: str, parent: QWidget) -> None:
        super().__init__(parent)
        self.setObjectName(name)
        self.setWordWrap(True)
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.setFont(scaled_font(self.font(), Type.SMALL_DELTA))
        self._level = "info"
        self.setVisible(False)

    @property
    def level(self) -> str:
        return self._level

    def show_text(self, text: str | None, level: str = "info") -> None:
        """Show ``text`` as ``"error"``, ``"warning"`` or ``"info"``; ``None``/"" hides it."""
        self._level = level
        self.setText(text or "")
        self.setVisible(bool(text))
        self.recolor()

    def recolor(self) -> None:
        """Take the colour of the level from the theme's tokens again (a theme switch)."""
        tokens = _tokens()
        color = {
            "error": tokens.error,
            "warning": tokens.warning,
        }.get(self._level, tokens.secondary_text)
        palette = QPalette(self.palette())
        for group in (QPalette.ColorGroup.Active, QPalette.ColorGroup.Inactive):
            palette.setColor(group, QPalette.ColorRole.WindowText, QColor(color))
        self.setPalette(palette)


def _help(text: str, parent: QWidget) -> QLabel:
    label = QLabel(text, parent)
    label.setWordWrap(True)
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setForegroundRole(QPalette.ColorRole.PlaceholderText)  # secondary text
    label.setFont(scaled_font(label.font(), Type.SMALL_DELTA))
    return label


def _spin(name: str, label: str, parent: QWidget, *, lo: int, hi: int, suffix: str) -> QSpinBox:
    spin = QSpinBox(parent)
    spin.setObjectName(name)
    spin.setAccessibleName(label)
    spin.setRange(lo, hi)
    spin.setSuffix(suffix)
    spin.setGroupSeparatorShown(True)
    spin.setKeyboardTracking(False)
    spin.setCorrectionMode(QAbstractSpinBox.CorrectionMode.CorrectToNearestValue)
    return spin


def _combo(
    name: str, label: str, parent: QWidget, choices: tuple[tuple[str, object], ...]
) -> QComboBox:
    combo = QComboBox(parent)
    combo.setObjectName(name)
    combo.setAccessibleName(label)
    for text, value in choices:
        combo.addItem(text, value)
    return combo


def _select(combo: QComboBox, value: object) -> None:
    i = combo.findData(value)
    if i >= 0 and combo.currentIndex() != i:
        combo.setCurrentIndex(i)


def _check(name: str, text: str, parent: QWidget) -> QCheckBox:
    box = QCheckBox(text, parent)
    box.setObjectName(name)
    box.setAccessibleName(text)
    return box


class SettingsDialog(QDialog):
    """The Settings dialog (5.3); objectName ``settingsDialog``; shown with ``show()``. UI
    thread."""

    def __init__(
        self, applier: SettingsApplier, settings: Settings, icons: IconSet, parent: QWidget
    ) -> None:
        super().__init__(parent)
        self._applier = applier
        self._settings = settings
        self._icons = icons
        self._committed: dict[str, object] = {}
        #: The budget field was typed in or stepped since the dialog last filled it: only
        #: then does leaving it commit a total (rule 71; Automatic fills it with its total).
        self._budget_edited = False
        self._budget_filling = False
        self._moving = False
        self._freed = 0
        self._clearing = False
        self._cache_bytes: int | None = None
        self._refreshers: dict[str, Callable[[], None]] = {}
        self.setObjectName("settingsDialog")
        self.setWindowTitle("Settings")
        self.setAccessibleName("Settings")
        self.setModal(False)
        self.setSizeGripEnabled(True)

        self._list = QListWidget(self)
        self._list.setObjectName("settingsPages")
        self._list.setAccessibleName("Settings pages")
        self._list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        for page in PAGES:
            self._list.addItem(PAGE_TITLES[page])
        self._list.setFixedWidth(self._list.sizeHintForColumn(0) + 4 * Space.S2)

        self._stack = QStackedWidget(self)
        builders: dict[SettingsPage, Callable[[QWidget], None]] = {
            "general": self._build_general,
            "memory": self._build_memory,
            "cache": self._build_cache,
            "data": self._build_data,
            "plot": self._build_plot,
            "image": self._build_image,
            "export": self._build_export,
            "search": self._build_search,
        }
        self._pages: dict[SettingsPage, QWidget] = {}
        for page in PAGES:
            widget = QWidget(self._stack)
            widget.setObjectName(f"settingsPage:{page}")
            widget.setAccessibleName(PAGE_TITLES[page])
            builders[page](widget)
            self._stack.addWidget(widget)
            self._pages[page] = widget

        self._restore = QPushButton("Restore Defaults", self)
        self._restore.setObjectName("settingsRestoreDefaults")
        self._restore.setAutoDefault(False)
        self._close = QPushButton("Close", self)
        self._close.setObjectName("settingsClose")
        self._close.setAutoDefault(False)
        self._restore.clicked.connect(self._on_restore)
        self._close.clicked.connect(self.close)

        body = QHBoxLayout()
        body.setSpacing(Space.S2)
        body.addWidget(self._list)
        body.addWidget(self._stack, 1)
        buttons = QHBoxLayout()
        buttons.addWidget(self._restore)
        buttons.addStretch(1)
        buttons.addWidget(self._close)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(Space.S3, Space.S3, Space.S3, Space.S3)
        layout.setSpacing(Space.S2)
        layout.addLayout(body, 1)
        layout.addLayout(buttons)

        self._memory_timer = QTimer(self)
        self._memory_timer.setInterval(_MEMORY_REFRESH_MS)
        self._memory_timer.timeout.connect(self._refresh_memory)

        applier.changed.connect(self._on_changed)
        applier.cacheDirChecked.connect(self._on_dir_checked)
        applier.cacheInfo.connect(self._on_cache_info)
        self._list.currentRowChanged.connect(self._on_page_row)
        self._refresh_all()
        self.show_page(settings.settings_page())
        self.resize(720, 480)

    # -- public ------------------------------------------------------------------------------------
    def show_page(self, page: SettingsPage) -> None:
        """Show ``page`` (remembered as ``settings/page``)."""
        row = PAGES.index(page)
        if self._list.currentRow() != row:
            self._list.setCurrentRow(row)
        else:
            self._on_page_row(row)

    def page(self) -> SettingsPage:
        row = self._list.currentRow()
        return PAGES[row] if 0 <= row < len(PAGES) else PAGES[0]

    def page_widget(self, page: SettingsPage) -> QWidget:
        return self._pages[page]

    # -- pages -------------------------------------------------------------------------------------
    @staticmethod
    def _form(page: QWidget) -> QFormLayout:
        form = QFormLayout(page)
        form.setContentsMargins(0, 0, 0, 0)
        form.setHorizontalSpacing(Space.S2)
        form.setVerticalSpacing(Space.S1)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        return form

    @staticmethod
    def _label(text: str, buddy: QWidget, page: QWidget) -> QLabel:
        label = QLabel(text, page)
        label.setBuddy(buddy)
        return label

    def _build_general(self, page: QWidget) -> None:
        form = self._form(page)
        box = QWidget(page)
        row = QHBoxLayout(box)
        row.setContentsMargins(0, 0, 0, 0)
        self._theme_group = QButtonGroup(page)
        self._theme_radios: dict[str, QRadioButton] = {}
        for text, value in _THEME_CHOICES:
            radio = QRadioButton(text, box)
            radio.setObjectName(f"theme:{value}")
            radio.setAccessibleName(text)
            radio.setAccessibleDescription("Theme")
            self._theme_group.addButton(radio)
            self._theme_radios[value] = radio
            row.addWidget(radio)
            radio.clicked.connect(lambda _c=False, v=value: self._commit(KEY_THEME, v))
        row.addStretch(1)
        form.addRow(self._label("Theme", self._theme_radios["system"], page), box)
        self._refreshers[KEY_THEME] = self._refresh_theme

    def _build_memory(self, page: QWidget) -> None:
        form = self._form(page)
        box = QWidget(page)
        col = QVBoxLayout(box)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(Space.HALF)
        self._budget_group = QButtonGroup(page)
        self._budget_auto = QRadioButton(box)
        self._budget_auto.setObjectName("budgetAutomatic")
        self._budget_custom = QRadioButton("Custom", box)
        self._budget_custom.setObjectName("budgetCustom")
        self._budget_custom.setAccessibleName("Custom")
        self._budget_group.addButton(self._budget_auto)
        self._budget_group.addButton(self._budget_custom)
        self._budget_spin = _spin(
            "budgetSpin", "Memory budget", box, lo=0, hi=_SPIN_MAX, suffix=" MB"
        )
        custom = QHBoxLayout()
        custom.setContentsMargins(0, 0, 0, 0)
        custom.addWidget(self._budget_custom)
        custom.addWidget(self._budget_spin)
        custom.addStretch(1)
        col.addWidget(self._budget_auto)
        col.addLayout(custom)
        self._budget_message = _Message("budgetMessage", box)
        col.addWidget(self._budget_message)
        form.addRow(self._label("Memory budget", self._budget_auto, page), box)
        self._budget_usage = QLabel(page)
        self._budget_usage.setObjectName("budgetUsage")
        form.addRow("", self._budget_usage)
        self._accounts = QTableWidget(len(ACCOUNTS), 3, page)
        self._accounts.setObjectName("memoryAccounts")
        self._accounts.setAccessibleName("Memory accounts")
        self._accounts.setHorizontalHeaderLabels(["Account", "Limit", "In use"])
        self._accounts.verticalHeader().setVisible(False)
        self._accounts.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._accounts.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self._accounts.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        for i, name in enumerate(ACCOUNTS):
            self._accounts.setItem(i, 0, QTableWidgetItem(ACCOUNT_NAMES.get(name, name)))
            for c in (1, 2):
                item = QTableWidgetItem("")
                item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self._accounts.setItem(i, c, item)
        form.addRow(self._accounts)
        self._budget_auto.clicked.connect(lambda _c=False: self._commit_budget(0))
        self._budget_custom.clicked.connect(lambda _c=False: self._on_custom_budget())
        self._budget_spin.editingFinished.connect(self._on_budget_spin)
        self._budget_spin.valueChanged.connect(self._on_budget_edited)  # a step (arrows, wheel)
        self._budget_spin.lineEdit().textEdited.connect(self._on_budget_edited)  # typing
        self._refreshers[KEY_BUDGET] = self._refresh_budget

    def _build_cache(self, page: QWidget) -> None:
        form = self._form(page)
        box = QWidget(page)
        col = QVBoxLayout(box)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(Space.HALF)
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        self._cache_dir = QLineEdit(box)
        self._cache_dir.setObjectName("cacheFolder")
        self._cache_dir.setAccessibleName("Cache folder")
        self._cache_choose = QPushButton("Choose…", box)
        self._cache_choose.setObjectName("cacheChoose")
        self._cache_choose.setAutoDefault(False)
        self._cache_default = QPushButton("Use Default", box)
        self._cache_default.setObjectName("cacheDefault")
        self._cache_default.setAutoDefault(False)
        row.addWidget(self._cache_dir, 1)
        row.addWidget(self._cache_choose)
        row.addWidget(self._cache_default)
        col.addLayout(row)
        self._cache_dir_message = _Message("cacheFolderMessage", box)
        self._cache_dir_warning = _Message("cacheFolderWarning", box)
        col.addWidget(self._cache_dir_message)
        col.addWidget(self._cache_dir_warning)
        form.addRow(self._label("Cache folder", self._cache_dir, page), box)

        cap_box = QWidget(page)
        cap_col = QVBoxLayout(cap_box)
        cap_col.setContentsMargins(0, 0, 0, 0)
        cap_col.setSpacing(Space.HALF)
        self._cache_cap = _spin(
            "cacheCap", "Cache size limit", cap_box, lo=0, hi=_SPIN_MAX, suffix=" MB"
        )
        cap_col.addWidget(self._cache_cap, 0, Qt.AlignmentFlag.AlignLeft)
        cap_col.addWidget(_help(CAP_HELP_TEXT, cap_box))
        self._cache_cap_message = _Message("cacheCapMessage", cap_box)
        cap_col.addWidget(self._cache_cap_message)
        form.addRow(self._label("Cache size limit", self._cache_cap, page), cap_box)

        use_box = QWidget(page)
        use_row = QHBoxLayout(use_box)
        use_row.setContentsMargins(0, 0, 0, 0)
        self._cache_usage = QLabel(use_box)
        self._cache_usage.setObjectName("cacheUsage")
        self._cache_clear = QPushButton("Clear Cache…", use_box)
        self._cache_clear.setObjectName("cacheClear")
        self._cache_clear.setAutoDefault(False)
        use_row.addWidget(self._cache_usage, 1)
        use_row.addWidget(self._cache_clear)
        form.addRow("", use_box)
        self._cache_clear_message = _Message("cacheClearMessage", page)
        form.addRow("", self._cache_clear_message)

        self._cache_dir.editingFinished.connect(self._on_cache_dir_edited)
        self._cache_choose.clicked.connect(self._choose_cache_dir)
        self._cache_default.clicked.connect(self._use_default_cache_dir)
        self._cache_cap.editingFinished.connect(self._on_cap_edited)
        self._cache_clear.clicked.connect(self._confirm_clear)
        self._refreshers[KEY_CACHE_DIR] = self._refresh_cache_dir
        self._refreshers[KEY_CACHE_CAP] = self._refresh_cache_cap

    def _build_data(self, page: QWidget) -> None:
        form = self._form(page)
        self._float_format = _combo("floatFormat", "Float format", page, _FLOAT_CHOICES)
        self._float_decimals = _spin("floatDecimals", "Decimals", page, lo=0, hi=17, suffix="")
        self._float_decimals.setGroupSeparatorShown(False)
        self._int_format = _combo("intFormat", "Integer format", page, _INT_CHOICES)
        self._separator = _combo(
            "thousandsSeparator", "Thousands separator", page, _SEPARATOR_CHOICES
        )
        self._prefetch = _combo("prefetch", "Prefetch", page, _PREFETCH_CHOICES)
        form.addRow(self._label("Float format", self._float_format, page), self._float_format)
        form.addRow(self._label("Decimals", self._float_decimals, page), self._float_decimals)
        form.addRow(self._label("Integer format", self._int_format, page), self._int_format)
        form.addRow(self._label("Thousands separator", self._separator, page), self._separator)
        form.addRow(self._label("Prefetch", self._prefetch, page), self._prefetch)
        form.addRow("", _help(PREFETCH_HELP_TEXT, page))
        self._data_message = _Message("dataMessage", page)
        form.addRow("", self._data_message)
        self._float_format.activated.connect(
            lambda _i: self._commit(
                KEY_FLOAT_FORMAT, self._float_format.currentData(), self._data_message
            )
        )
        self._float_decimals.editingFinished.connect(
            lambda: self._commit(
                KEY_FLOAT_DECIMALS, self._float_decimals.value(), self._data_message
            )
        )
        self._int_format.activated.connect(
            lambda _i: self._commit(
                KEY_INT_FORMAT, self._int_format.currentData(), self._data_message
            )
        )
        self._separator.activated.connect(
            lambda _i: self._commit(
                KEY_SEPARATOR, self._separator.currentData(), self._data_message
            )
        )
        self._prefetch.activated.connect(
            lambda _i: self._commit(KEY_PREFETCH, self._prefetch.currentData(), self._data_message)
        )
        for key in (KEY_FLOAT_FORMAT, KEY_FLOAT_DECIMALS, KEY_INT_FORMAT, KEY_SEPARATOR):
            self._refreshers[key] = self._refresh_number_format
        self._refreshers[KEY_PREFETCH] = self._refresh_prefetch

    def _build_plot(self, page: QWidget) -> None:
        form = self._form(page)
        box = QWidget(page)
        col = QVBoxLayout(box)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(Space.HALF)
        self._density = _spin(
            "densityThreshold", "Density plot above", box, lo=0, hi=_SPIN_MAX, suffix=" points"
        )
        col.addWidget(self._density, 0, Qt.AlignmentFlag.AlignLeft)
        self._density_message = _Message("densityMessage", box)
        col.addWidget(self._density_message)
        form.addRow(self._label("Density plot above", self._density, page), box)
        self._bins = _combo(
            "histBins", "Histogram bins", page, tuple((f"{n:,}", n) for n in HIST_BIN_CHOICES)
        )
        form.addRow(self._label("Histogram bins", self._bins, page), self._bins)
        self._density.editingFinished.connect(
            lambda: self._commit(KEY_DENSITY, self._density.value(), self._density_message)
        )
        self._bins.activated.connect(
            lambda _i: self._commit(KEY_HIST_BINS, self._bins.currentData())
        )
        self._refreshers[KEY_DENSITY] = self._refresh_density
        self._refreshers[KEY_HIST_BINS] = self._refresh_bins

    def _build_image(self, page: QWidget) -> None:
        form = self._form(page)
        self._colormap = _combo(
            "imageColormap", "Colormap", page, tuple((COLORMAP_TEXTS[n], n) for n in _COLORMAPS)
        )
        self._contrast = _combo(
            "imageContrast", "Contrast", page, tuple((CONTRAST_TEXTS[n], n) for n in _CONTRASTS)
        )
        self._colorbar = _check("imageColorbar", "Show color bar", page)
        form.addRow(self._label("Colormap", self._colormap, page), self._colormap)
        form.addRow(self._label("Contrast", self._contrast, page), self._contrast)
        form.addRow("", self._colorbar)
        self._colormap.activated.connect(
            lambda _i: self._commit(KEY_IMAGE_COLORMAP, self._colormap.currentData())
        )
        self._contrast.activated.connect(
            lambda _i: self._commit(KEY_IMAGE_CONTRAST, self._contrast.currentData())
        )
        self._colorbar.clicked.connect(lambda on: self._commit(KEY_IMAGE_COLORBAR, bool(on)))
        self._refreshers[KEY_IMAGE_COLORMAP] = self._refresh_image
        self._refreshers[KEY_IMAGE_CONTRAST] = self._refresh_image
        self._refreshers[KEY_IMAGE_COLORBAR] = self._refresh_image

    def _build_export(self, page: QWidget) -> None:
        form = self._form(page)
        self._export_format = _combo("exportFormat", "Format", page, _EXPORT_FORMATS)
        self._row_numbers = _check("exportRowNumbers", "Row numbers", page)
        self._header = _check("exportHeader", "Column names", page)
        box = QWidget(page)
        col = QVBoxLayout(box)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(Space.HALF)
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        self._export_dir = QLineEdit(box)
        self._export_dir.setObjectName("exportFolder")
        self._export_dir.setAccessibleName("Folder")
        self._export_choose = QPushButton("Choose…", box)
        self._export_choose.setObjectName("exportChoose")
        self._export_choose.setAutoDefault(False)
        row.addWidget(self._export_dir, 1)
        row.addWidget(self._export_choose)
        col.addLayout(row)
        self._export_message = _Message("exportFolderMessage", box)
        col.addWidget(self._export_message)
        form.addRow(self._label("Format", self._export_format, page), self._export_format)
        form.addRow("", self._row_numbers)
        form.addRow("", self._header)
        form.addRow(self._label("Folder", self._export_dir, page), box)
        self._export_format.activated.connect(
            lambda _i: self._commit(KEY_EXPORT_FORMAT, self._export_format.currentData())
        )
        self._row_numbers.clicked.connect(lambda on: self._commit(KEY_EXPORT_ROW_NUMBERS, bool(on)))
        self._header.clicked.connect(lambda on: self._commit(KEY_EXPORT_HEADER, bool(on)))
        self._export_dir.editingFinished.connect(
            lambda: self._commit(KEY_EXPORT_DIR, self._export_dir.text(), self._export_message)
        )
        self._export_choose.clicked.connect(self._choose_export_dir)
        for key in (KEY_EXPORT_FORMAT, KEY_EXPORT_ROW_NUMBERS, KEY_EXPORT_HEADER, KEY_EXPORT_DIR):
            self._refreshers[key] = self._refresh_export

    def _build_search(self, page: QWidget) -> None:
        form = self._form(page)
        self._attr_names = _check("searchAttrNames", "Match attribute names", page)
        self._attr_values = _check("searchAttrValues", "Match attribute text values", page)
        form.addRow("", self._attr_names)
        form.addRow("", self._attr_values)
        form.addRow("", _help(ATTR_VALUES_HELP_TEXT, page))
        self._attr_names.clicked.connect(lambda on: self._commit(KEY_SEARCH_ATTR_NAMES, bool(on)))
        self._attr_values.clicked.connect(lambda on: self._commit(KEY_SEARCH_ATTR_VALUES, bool(on)))
        self._refreshers[KEY_SEARCH_ATTR_NAMES] = self._refresh_search
        self._refreshers[KEY_SEARCH_ATTR_VALUES] = self._refresh_search

    # -- commits -----------------------------------------------------------------------------------
    def _commit(self, key: str, value: object, message: _Message | None = None) -> str | None:
        """Apply ``value`` of ``key`` once (a value equal to the last one committed or read
        is not applied again); show the result under the field."""
        try:
            if self._committed.get(key, _UNSET) == value:
                return None
            self._committed[key] = value
            result = self._applier.apply(key, value)
            if message is not None:
                message.show_text(result, "error")
            return result
        except Exception:
            log.exception("applying the setting %s failed", key)
            return None

    def _spin_budget(self) -> int:
        return self._budget_spin.value() * MiB

    def _on_budget_edited(self, _value: object = None) -> None:
        if not self._budget_filling:
            self._budget_edited = True

    def _on_budget_spin(self) -> None:
        try:
            edited, self._budget_edited = self._budget_edited, False
            if not edited and self._budget_auto.isChecked():
                return  # the focus left without an edit: Automatic stays (rule 71, 3.5.2)
            n = self._spin_budget()
            if self._committed.get(KEY_BUDGET, _UNSET) == n:
                return
            self._budget_custom.setChecked(True)
            self._on_custom_budget()
        except Exception:
            log.exception("applying the memory budget failed")

    def _on_custom_budget(self) -> None:
        """A custom total: the spin box's value (0 MB is out of range here, not automatic)."""
        n = self._spin_budget()
        if n == 0:
            self._committed[KEY_BUDGET] = _CUSTOM_ZERO
            try:
                validate_budget(0, self._applier.memory_ceiling())
            except ValueError as exc:
                self._budget_message.show_text(str(exc), "error")
            return
        self._commit_budget(n)

    def _commit_budget(self, n: int) -> None:
        if self._committed.get(KEY_BUDGET, _UNSET) == n:
            return
        result = self._commit(KEY_BUDGET, n)
        if result is not None:
            self._budget_message.show_text(result, "error")
            return
        warning = None
        if n:
            snapshot = self._applier.budget_snapshot()
            warning = budget_warning(n, self._applier.memory_ceiling(), snapshot.used)
        self._budget_message.show_text(warning, "warning")
        self._refresh_memory()

    def _on_cache_dir_edited(self) -> None:
        try:
            text = self._cache_dir.text()
            if self._committed.get(KEY_CACHE_DIR, _UNSET) == text:
                return
            if not text.strip():
                self._committed[KEY_CACHE_DIR] = text
                self._cache_dir_message.show_text(ABSOLUTE_FOLDER_TEXT, "error")
                return
            self._commit_cache_dir(text, text)
        except Exception:
            log.exception("choosing the cache folder failed")

    def _commit_cache_dir(self, shown: str, value: str) -> None:
        self._committed[KEY_CACHE_DIR] = shown
        self._moving = False
        self._cache_dir_warning.show_text(None)
        result = self._applier.apply(KEY_CACHE_DIR, value)
        if result is not None:
            self._cache_dir_message.show_text(result, "error")
        else:
            self._cache_dir_message.show_text(CACHE_CHECKING_TEXT, "info")

    def _use_default_cache_dir(self) -> None:
        try:
            default = self._applier.default_cache_dir()
            self._cache_dir.setText(default)
            self._commit_cache_dir(default, "")
        except Exception:
            log.exception("choosing the default cache folder failed")

    def _folder_dialog(self, title: str, start: str, slot: Callable[[str], None]) -> QFileDialog:
        dialog = QFileDialog(self, title, start)
        dialog.setObjectName("settingsFolderDialog")
        dialog.setFileMode(QFileDialog.FileMode.Directory)
        dialog.setOption(QFileDialog.Option.ShowDirsOnly, True)
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        dialog.fileSelected.connect(slot)
        dialog.open()
        return dialog

    def _choose_cache_dir(self) -> None:
        try:
            self._folder_dialog(
                "Choose the Cache Folder", self._cache_dir.text(), self._cache_dir_chosen
            )
        except Exception:
            log.exception("opening the cache folder chooser failed")

    def _cache_dir_chosen(self, path: str) -> None:
        try:
            if path:
                self._cache_dir.setText(path)
                self._committed.pop(KEY_CACHE_DIR, None)
                self._commit_cache_dir(path, path)
        except Exception:
            log.exception("choosing the cache folder failed")

    def _choose_export_dir(self) -> None:
        try:
            self._folder_dialog(
                "Choose the Export Folder", self._export_dir.text(), self._export_dir_chosen
            )
        except Exception:
            log.exception("opening the export folder chooser failed")

    def _export_dir_chosen(self, path: str) -> None:
        try:
            if path:
                self._export_dir.setText(path)
                self._commit(KEY_EXPORT_DIR, path, self._export_message)
        except Exception:
            log.exception("choosing the export folder failed")

    def _on_cap_edited(self) -> None:
        try:
            self._commit(KEY_CACHE_CAP, self._cache_cap.value() * MiB, self._cache_cap_message)
        except Exception:
            log.exception("applying the cache size limit failed")

    def _confirm_clear(self) -> None:
        """Clear Cache…: a confirmation box shown with ``open()`` (5.3)."""
        try:
            size = mb_text(self._cache_bytes or 0)
            box = QMessageBox(self)
            box.setObjectName("clearCacheConfirmation")
            box.setIcon(QMessageBox.Icon.Warning)
            box.setTextFormat(Qt.TextFormat.PlainText)
            # macOS shows no window title on a message box: the title is the bold text there,
            # the explanation its informative text (as M4's Clear Plot Cache…)
            box.setWindowTitle(CACHE_CLEAR_TITLE)
            box.setText(CACHE_CLEAR_TITLE)
            box.setInformativeText(CACHE_CLEAR_TEXT.format(size=size))
            clear = box.addButton("Clear Cache", QMessageBox.ButtonRole.DestructiveRole)
            cancel = box.addButton("Cancel", QMessageBox.ButtonRole.RejectRole)
            box.setDefaultButton(cancel)
            box.setEscapeButton(cancel)
            box.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)

            def clicked(button: object) -> None:
                try:
                    if button is clear:
                        self._clearing = True
                        self._cache_clear_message.show_text(None)
                        self._applier.clear_cache()
                except Exception:
                    log.exception("clearing the plot cache failed")

            box.buttonClicked.connect(clicked)
            box.open()
        except Exception:
            log.exception("asking to clear the plot cache failed")

    def _on_restore(self) -> None:
        try:
            page = self.page()
            for message in self._pages[page].findChildren(_Message):
                message.show_text(None)
            for key in PAGE_KEYS[page]:
                self._committed.pop(key, None)
            if page == "cache":
                default = self._applier.default_cache_dir()
                self._cache_dir.setText(default)
                self._commit_cache_dir(default, "")
                self._applier.apply(KEY_CACHE_CAP, DEFAULTS[KEY_CACHE_CAP])
                return
            self._applier.restore_defaults(page)
            if page == "memory":
                self._budget_message.show_text(None)
                self._refresh_memory()
        except Exception:
            log.exception("restoring the defaults failed")

    # -- answers -----------------------------------------------------------------------------------
    def _on_changed(self, key: str) -> None:
        try:
            refresh = self._refreshers.get(key)
            if refresh is not None:
                refresh()
        except Exception:
            log.exception("showing the changed setting %s failed", key)

    def _on_dir_checked(self, check: object) -> None:
        try:
            if not isinstance(check, CacheDirCheck):
                return
            if not check.ok:
                self._cache_dir_message.show_text(check.problem, "error")
                self._cache_dir_warning.show_text(None)
                return
            self._cache_dir_warning.show_text(check.warning, "warning")
            if check.same:
                self._cache_dir_message.show_text(None)
                return
            self._moving = True
            self._freed = 0
        except Exception:
            log.exception("showing the cache folder check failed")

    def _on_cache_info(self, info: object) -> None:
        try:
            if not isinstance(info, CacheInfo):
                return
            self._cache_bytes = info.nbytes
            self._cache_usage.setText(_files_text(info.files).format(size=mb_text(info.nbytes)))
            if info.op == "clear" and self._clearing:
                self._clearing = False
                self._cache_clear_message.show_text(
                    CACHE_CLEARED_TEXT.format(freed=mb_text(info.freed)), "info"
                )
            elif info.op in ("set_root", "clear_root") and self._moving:
                if info.op == "clear_root":
                    self._freed += info.freed
                self._cache_dir_message.show_text(
                    CACHE_MOVED_TEXT.format(freed=mb_text(self._freed)), "info"
                )
        except Exception:
            log.exception("showing the plot cache's size failed")

    # -- refresh from Settings ---------------------------------------------------------------------
    def _refresh_all(self) -> None:
        done: set[Callable[[], None]] = set()
        for refresh in self._refreshers.values():
            if refresh not in done:
                done.add(refresh)
                refresh()

    def _refresh_theme(self) -> None:
        value = self._settings.theme()
        radio = self._theme_radios.get(value)
        if radio is not None:
            radio.setChecked(True)
        self._committed[KEY_THEME] = value

    def _refresh_budget(self) -> None:
        n = self._settings.budget_bytes()
        ceiling = self._applier.memory_ceiling()
        self._budget_auto.setText(AUTOMATIC_TEXT.format(size=mb_text(default_total(ceiling))))
        self._budget_auto.setAccessibleName(self._budget_auto.text())
        self._budget_filling = True
        try:
            if n:
                self._budget_custom.setChecked(True)
                self._budget_spin.setValue(min(_SPIN_MAX, n // MiB))
            else:
                self._budget_auto.setChecked(True)
                total = self._applier.budget_snapshot().total
                self._budget_spin.setValue(min(_SPIN_MAX, total // MiB))
        finally:
            self._budget_filling = False
            self._budget_edited = False
        self._committed[KEY_BUDGET] = n
        self._refresh_memory()

    def _refresh_memory(self) -> None:
        snapshot = self._applier.budget_snapshot()
        self._budget_usage.setText(
            MEMORY_USAGE_TEXT.format(used=mb_text(snapshot.used), total=mb_text(snapshot.total))
        )
        for i, name in enumerate(ACCOUNTS):
            try:
                account = snapshot.account(name)
            except KeyError:
                continue
            limit = self._accounts.item(i, 1)
            used = self._accounts.item(i, 2)
            if limit is not None:
                limit.setText(mb_text(account.limit))
            if used is not None:
                used.setText(mb_text(account.used))

    def _refresh_cache_dir(self) -> None:
        stored = self._settings.cache_dir()
        shown = stored or self._applier.default_cache_dir()
        if not self._cache_dir.hasFocus():
            self._cache_dir.setText(shown)
        self._committed[KEY_CACHE_DIR] = shown

    def _refresh_cache_cap(self) -> None:
        n = self._settings.cache_cap_bytes() // MiB
        self._cache_cap.setValue(min(_SPIN_MAX, n))
        self._committed[KEY_CACHE_CAP] = n * MiB

    def _refresh_number_format(self) -> None:
        fmt = self._settings.number_format()
        _select(self._float_format, fmt.float_mode)
        self._float_decimals.setValue(fmt.float_decimals)
        _select(self._int_format, fmt.int_mode)
        _select(self._separator, _SEPARATOR_KEYS.get(fmt.separator, "comma"))
        self._committed[KEY_FLOAT_FORMAT] = fmt.float_mode
        self._committed[KEY_FLOAT_DECIMALS] = fmt.float_decimals
        self._committed[KEY_INT_FORMAT] = fmt.int_mode
        self._committed[KEY_SEPARATOR] = _SEPARATOR_KEYS.get(fmt.separator, "comma")

    def _refresh_prefetch(self) -> None:
        n = self._settings.prefetch_screens()
        _select(self._prefetch, n)
        self._committed[KEY_PREFETCH] = n

    def _refresh_density(self) -> None:
        n = self._settings.density_threshold()
        self._density.setValue(n)
        self._committed[KEY_DENSITY] = n

    def _refresh_bins(self) -> None:
        n = self._settings.hist_bins()
        _select(self._bins, n)
        self._committed[KEY_HIST_BINS] = n

    def _refresh_image(self) -> None:
        colormap = self._settings.image_colormap()
        contrast = self._settings.image_contrast()
        colorbar = self._settings.image_colorbar()
        _select(self._colormap, colormap)
        _select(self._contrast, contrast)
        self._colorbar.setChecked(colorbar)
        self._committed[KEY_IMAGE_COLORMAP] = colormap
        self._committed[KEY_IMAGE_CONTRAST] = contrast
        self._committed[KEY_IMAGE_COLORBAR] = colorbar

    def _refresh_export(self) -> None:
        fmt = self._settings.export_format()
        rows = self._settings.export_row_numbers()
        header = self._settings.export_header()
        folder = self._settings.data_export_dir()
        _select(self._export_format, fmt)
        self._row_numbers.setChecked(rows)
        self._header.setChecked(header)
        if not self._export_dir.hasFocus():
            self._export_dir.setText(folder)
        self._committed[KEY_EXPORT_FORMAT] = fmt
        self._committed[KEY_EXPORT_ROW_NUMBERS] = rows
        self._committed[KEY_EXPORT_HEADER] = header
        self._committed[KEY_EXPORT_DIR] = folder

    def _refresh_search(self) -> None:
        names = self._settings.search_attr_names()
        values = self._settings.search_attr_values()
        self._attr_names.setChecked(names)
        self._attr_values.setChecked(values)
        self._committed[KEY_SEARCH_ATTR_NAMES] = names
        self._committed[KEY_SEARCH_ATTR_VALUES] = values

    # -- page changes and visibility ---------------------------------------------------------------
    def _on_page_row(self, row: int) -> None:
        try:
            if not 0 <= row < len(PAGES):
                return
            page = PAGES[row]
            self._stack.setCurrentIndex(row)
            self._settings.set_settings_page(page)
            self._page_shown(page)
        except Exception:
            log.exception("showing a Settings page failed")

    def _page_shown(self, page: SettingsPage) -> None:
        if page == "memory" and self.isVisible():
            self._refresh_memory()
            self._memory_timer.start()
        else:
            self._memory_timer.stop()
        if page == "cache" and self.isVisible():
            self._applier.request_cache_size()

    def showEvent(self, event: QShowEvent) -> None:  # noqa: N802
        try:
            self._refresh_all()
            self._page_shown(self.page())
        except Exception:
            log_override_error(self, "showEvent")
        super().showEvent(event)

    def changeEvent(self, event: QEvent) -> None:  # noqa: N802
        super().changeEvent(event)
        try:
            if event.type() in _PALETTE_EVENTS:
                for message in self.findChildren(_Message):
                    message.recolor()
        except Exception:
            log_override_error(self, "changeEvent")

    def hideEvent(self, event: QHideEvent) -> None:  # noqa: N802
        try:
            self._memory_timer.stop()
        except Exception:
            log_override_error(self, "hideEvent")
        super().hideEvent(event)

    def release(self) -> None:
        """Stop following the applier (the window closes)."""
        self._memory_timer.stop()
        for signal, slot in (
            (self._applier.changed, self._on_changed),
            (self._applier.cacheDirChecked, self._on_dir_checked),
            (self._applier.cacheInfo, self._on_cache_info),
        ):
            if shiboken6.isValid(self._applier):
                try:
                    signal.disconnect(slot)
                except (RuntimeError, TypeError):
                    log.debug("the settings dialog was already disconnected")
