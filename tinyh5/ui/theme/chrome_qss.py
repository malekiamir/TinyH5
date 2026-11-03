"""Widget-level style-sheet templates for chrome (never set on QApplication; see manager.py)."""

TOOLBAR = (
    "QToolBar { border: none; border-bottom: 1px solid $border; spacing: 4px; padding: 4px 8px; }"
)
STATUSBAR = (
    "QStatusBar { border-top: 1px solid $border; }"
    " QStatusBar QLabel { color: $secondary_text; padding: 0 8px; }"
)
SPLITTER = "QSplitter::handle { background: $border; }"
