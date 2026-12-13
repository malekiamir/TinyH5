"""Design tokens: colours, spacing and type roles. Pure Python (no Qt) so tests can check them.

Every text/background pair used by the UI meets WCAG 2.2 AA (4.5:1 for text, 3:1 for icons,
control boundaries and the focus ring); ``tests/ui/test_tokens.py`` recomputes the ratios.
One accent hue (219 degrees) is used: ``accent`` fills (selection, primary button, gauge) are
identical in both themes; ``accent_fg`` is the same hue tuned for text and outlines on the
theme's backgrounds.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Final, Literal

ThemeName = Literal["light", "dark"]


@dataclass(frozen=True, slots=True)
class Palette:
    """Opaque sRGB colours as ``#rrggbb``. Alpha is never used, so contrast is exact."""

    window: str  # chrome: toolbars, sidebars, status bar, dialogs
    base: str  # item views and editors
    alternate_base: str  # zebra stripe on ``base`` (decorative)
    text: str  # body text on window/base/alternate_base
    secondary_text: str  # badges, sizes, captions, placeholders
    disabled_text: str  # inactive controls (WCAG 1.4.3 exempts them)
    accent: str  # fills: selection, default button, gauge, checked boxes
    accent_text: str  # text and icons on ``accent``
    accent_fg: str  # links and accent-coloured text/icons on window/base
    border: str  # separators and panel edges (decorative)
    control_border: str  # outlines that identify a control: inputs, buttons (3:1)
    focus_ring: str  # keyboard focus indicator (3:1 against window/base)
    selection: str  # selected rows in a focused view
    selection_text: str
    selection_secondary_text: str  # badges inside a selected row (white: tints fail 4.5:1)
    selection_inactive: str  # selected rows when the view is not focused
    selection_inactive_text: str
    icon: str  # default tint for monochrome icons (3:1)
    error: str  # error text and icons
    error_bg: str  # inline error panel
    warning: str
    warning_bg: str
    success: str
    success_bg: str
    skeleton: str  # loading placeholders (decorative)
    tooltip_bg: str
    tooltip_text: str


LIGHT: Final = Palette(
    window="#f5f6f8",
    base="#ffffff",
    alternate_base="#f6f7f9",
    text="#1a1d21",
    secondary_text="#5c6470",
    disabled_text="#a0a6af",
    accent="#2f6bdb",
    accent_text="#ffffff",
    accent_fg="#2f6bdb",
    border="#dcdfe4",
    control_border="#838b97",
    focus_ring="#2f6bdb",
    selection="#2f6bdb",
    selection_text="#ffffff",
    selection_secondary_text="#ffffff",
    selection_inactive="#e2e6ec",
    selection_inactive_text="#1a1d21",
    icon="#4d5562",
    error="#c42b2b",
    error_bg="#fdeeee",
    warning="#8c5a00",
    warning_bg="#fff5df",
    success="#1e7a3f",
    success_bg="#eaf6ee",
    skeleton="#e8ebef",
    tooltip_bg="#2a2e34",
    tooltip_text="#f5f6f8",
)

DARK: Final = Palette(
    window="#1e2024",
    base="#16171a",
    alternate_base="#1b1d20",
    text="#e6e8eb",
    secondary_text="#9aa2ad",
    disabled_text="#5e656e",
    accent="#2f6bdb",
    accent_text="#ffffff",
    accent_fg="#7daaff",
    border="#2d3036",
    control_border="#6c7480",
    focus_ring="#7daaff",
    selection="#2f6bdb",
    selection_text="#ffffff",
    selection_secondary_text="#ffffff",
    selection_inactive="#2b2f36",
    selection_inactive_text="#e6e8eb",
    icon="#aeb5bf",
    error="#ff7b7b",
    error_bg="#3b1f21",
    warning="#e5a83b",
    warning_bg="#3a2f18",
    success="#4fc27f",
    success_bg="#173222",
    skeleton="#26292e",
    tooltip_bg="#30343b",
    tooltip_text="#e6e8eb",
)

PALETTES: Final[dict[ThemeName, Palette]] = {"light": LIGHT, "dark": DARK}
TOKEN_NAMES: Final = tuple(f.name for f in fields(Palette))


class Space:
    """8 px grid, in device-independent pixels. ``HALF`` is the only off-grid step."""

    HALF: Final = 4  # icon-to-label gap, badge padding
    S1: Final = 8  # panel padding, gap between related controls
    S2: Final = 16  # gap between groups, dialog content margin on compact panels
    S3: Final = 24  # dialog margins, empty-state block spacing
    S4: Final = 32
    S6: Final = 48  # empty/welcome screen vertical rhythm

    ROW: Final = 24  # tree and grid row height (3 steps)
    CONTROL: Final = 24  # line edits, combo boxes, small buttons
    TOOLBAR_BUTTON: Final = 32  # square tool buttons; 16 px icon + 8 px padding each side
    TOOLBAR: Final = 40  # toolbar height: 32 px button + 4 px above and below
    ICON: Final = 16  # icons in rows, toolbars and menus
    ICON_LARGE: Final = 32  # empty states and error panels
    RADIUS: Final = 4  # corner radius of controls and panels
    FOCUS_WIDTH: Final = 2  # focus ring stroke
    SPLITTER: Final = 1  # visible splitter line (handle hit area stays wider)


class Type:
    """Type roles as offsets from the platform's UI font size (points)."""

    BODY_DELTA: Final = 0.0  # the system UI font as is
    SMALL_DELTA: Final = -1.0  # badges, status bar
    TITLE_DELTA: Final = 3.0  # inspector heading, empty-state title
    # Monospace data font: sized so its x-height matches the UI font's (measured, not a ratio).
    DATA_FAMILIES: Final = (
        "SF Mono",  # macOS (not exposed to apps by default; used when present)
        "Menlo",  # macOS 10.6+
        "Cascadia Mono",  # Windows, when installed (not verified on a Windows machine)
        "Consolas",  # Windows (not verified on a Windows machine)
        "JetBrains Mono",
        "DejaVu Sans Mono",  # common on Linux (not verified here)
        "Noto Sans Mono",
        "Liberation Mono",
        "Ubuntu Mono",
        "Courier New",
    )
