"""Write TinyH5's original 16 px SVG icons (drawn for this project; no third-party set).

Grid: 16x16 viewBox, 1 px strokes on half-pixel coordinates so lines land on whole device
pixels at 100 % and 200 %. Colour is always ``currentColor``; the theme injects
``color="#rrggbb"`` on the root element before rendering (QtSvg resolves currentColor from it).
Status icons are filled shapes, so the shape differs and not only the colour (WCAG 1.4.1).

Usage: ``uv run python scripts/make_icons.py [OUTDIR]`` (default ``tinyh5/resources/icons``).
``tests/ui/test_icons.py`` checks that the committed files equal this script's output.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Final

DEFAULT_OUT: Final = Path(__file__).resolve().parents[1] / "tinyh5" / "resources" / "icons"

ROOT: Final = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 16 16" '
    'fill="none" stroke="currentColor" stroke-width="1" stroke-linecap="round" '
    'stroke-linejoin="round">'
)
FILLED: Final = 'fill="currentColor" stroke="none" fill-rule="evenodd"'


def x_polygon(cx: float, cy: float, half_len: float, half_w: float) -> str:
    """An X of two bars (length ``2*half_len``, width ``2*half_w``) as one closed path."""
    s = 1 / math.sqrt(2)
    ln, w = half_len, half_w
    n = w * math.sqrt(2)
    pts = [
        (cx, cy - n),
        (cx + (ln - w) * s, cy - (ln + w) * s),
        (cx + (ln + w) * s, cy - (ln - w) * s),
        (cx + n, cy),
        (cx + (ln + w) * s, cy + (ln - w) * s),
        (cx + (ln - w) * s, cy + (ln + w) * s),
        (cx, cy + n),
        (cx - (ln - w) * s, cy + (ln + w) * s),
        (cx - (ln + w) * s, cy + (ln - w) * s),
        (cx - n, cy),
        (cx - (ln + w) * s, cy - (ln - w) * s),
        (cx - (ln - w) * s, cy - (ln + w) * s),
    ]
    return "M" + "L".join(f"{x:.2f} {y:.2f}" for x, y in pts) + "Z"


def dot(cx: float, cy: float, r: float) -> str:
    """A filled circle as a path segment (two arcs)."""
    return f"M{cx - r:g} {cy:g}a{r:g} {r:g} 0 1 0 {2 * r:g} 0a{r:g} {r:g} 0 1 0 {-2 * r:g} 0z"


ICONS: Final[dict[str, str]] = {
    # --- object kinds (tree, summary header) ---
    "group": (
        '<path d="M1.5 4.5v8a1 1 0 0 0 1 1h11a1 1 0 0 0 1-1v-6a1 1 0 0 0-1-1H8L6.5 3.5h-4'
        'a1 1 0 0 0-1 1z"/>'
    ),
    "dataset": (
        '<rect x="1.5" y="2.5" width="13" height="11" rx="1"/>'
        '<path d="M1.5 6.5h13M1.5 10.5h13M6.5 6.5v7"/>'
        f'<path {FILLED} d="M2.5 2.5h11a1 1 0 0 1 1 1v3h-13v-3a1 1 0 0 1 1-1z"/>'
    ),
    "datatype": (
        '<rect x="1.5" y="1.5" width="13" height="13" rx="2"/><path d="M4.5 5.5h6M7.5 5.5v6"/>'
    ),
    "soft_link": (
        '<path d="M6.5 9.5l3-3"/>'
        '<path d="M7 4.5l1.25-1.25a2.47 2.47 0 0 1 3.5 3.5L10.5 8"/>'
        '<path d="M9 11.5l-1.25 1.25a2.47 2.47 0 0 1-3.5-3.5L5.5 8"/>'
    ),
    "external_link": (
        '<path d="M12.5 9.5v3a1 1 0 0 1-1 1h-8a1 1 0 0 1-1-1v-8a1 1 0 0 1 1-1h3"/>'
        '<path d="M9.5 2.5h4v4M13.5 2.5l-6 6"/>'
    ),
    "broken_link": (
        '<path d="M7 4.5l1.25-1.25a2.47 2.47 0 0 1 3.5 3.5L10.5 8"/>'
        '<path d="M9 11.5l-1.25 1.25a2.47 2.47 0 0 1-3.5-3.5L5.5 8"/>'
        '<path d="M2 5.5h2M5.5 2v2M14 10.5h-2M10.5 14v-2"/>'
    ),
    # A document with a folded corner: file root rows, welcome recent list.
    "file": '<path d="M3.5 1.5h6l3 3v10h-9z"/><path d="M9.5 1.5v3h3"/>',
    # Two chasing arrows around a centre dot: a hard-link cycle row (not expandable).
    "cycle": (
        '<path d="M2.5 8a5.5 5.5 0 0 1 9.4-3.9"/><path d="M12.5 1.5v3h-3"/>'
        '<path d="M13.5 8a5.5 5.5 0 0 1-9.4 3.9"/><path d="M3.5 14.5v-3h3"/>'
        f'<path {FILLED} d="{dot(8, 8, 1.25)}"/>'
    ),
    # --- status (filled shapes: the shape differs, not only the colour; WCAG 1.4.1) ---
    "warning": f'<path {FILLED} d="M8 1.25L15 14.25H1zM7 6h2v4.5H7zM7 11.5h2v1.5H7z"/>',
    "error": f'<path {FILLED} d="M8 1a7 7 0 1 0 0 14A7 7 0 1 0 8 1z{x_polygon(8, 8, 3.4, 0.75)}"/>',
    "info": f'<path {FILLED} d="M8 1a7 7 0 1 0 0 14A7 7 0 1 0 8 1zM7 7h2v5H7zM7 4h2v2H7z"/>',
    # --- commands (toolbar, menus, banners) ---
    "refresh": '<path d="M13.5 8a5.5 5.5 0 1 1-1.6-3.9"/><path d="M12.5 1.5v3h-3"/>',
    "open": (
        '<path d="M1.5 12.5v-9a1 1 0 0 1 1-1h3.5l1.5 1.5h5a1 1 0 0 1 1 1v2"/>'
        '<path d="M1.5 12.5l2.2-5h11l-2.2 5z"/>'
    ),
    "back": '<path d="M13.5 7.5h-11M6.5 3.5l-4 4 4 4"/>',
    "forward": '<path d="M2.5 7.5h11M9.5 3.5l4 4-4 4"/>',
    "up": '<path d="M7.5 13.5v-11M3.5 6.5l4-4 4 4"/>',
    "copy": (
        '<rect x="5.5" y="5.5" width="9" height="9" rx="1"/>'
        '<path d="M3.5 10.5h-1a1 1 0 0 1-1-1v-7a1 1 0 0 1 1-1h7a1 1 0 0 1 1 1v1"/>'
    ),
    "code": '<path d="M5 4.5L1.5 8 5 11.5M11 4.5L14.5 8 11 11.5M9.5 2.5l-3 11"/>',
    "filter": '<path d="M1.5 2.5h13l-5 6v5l-3 1.5v-6.5z"/>',
    "search": '<circle cx="7" cy="7" r="4.5"/><path d="M10.5 10.5l4 4"/>',
    "close": '<path d="M4.5 4.5l7 7M11.5 4.5l-7 7"/>',
    "chevron_right": '<path d="M6 3.5l4.5 4.5L6 12.5"/>',
    "chevron_down": '<path d="M3.5 6l4.5 4.5L12.5 6"/>',
    # Three dots: MORE rows in the tree, breadcrumb overflow.
    "more": f'<path {FILLED} d="{dot(3, 8, 1.25)}{dot(8, 8, 1.25)}{dot(13, 8, 1.25)}"/>',
    # Window outline with the left / right pane filled: View > Toggle Sidebar / Inspector.
    "sidebar_left": (
        '<rect x="1.5" y="2.5" width="13" height="11" rx="1"/>'
        f'<path {FILLED} d="M2.5 2.5h3.5v11h-3.5a1 1 0 0 1-1-1v-9a1 1 0 0 1 1-1z"/>'
    ),
    "sidebar_right": (
        '<rect x="1.5" y="2.5" width="13" height="11" rx="1"/>'
        f'<path {FILLED} d="M13.5 2.5h-3.5v11h3.5a1 1 0 0 0 1-1v-9a1 1 0 0 0-1-1z"/>'
    ),
    # A pulse line: background tasks.
    "activity": '<path d="M1.5 8.5h3l2-5 3 9 2-4h3"/>',
    # A half-filled disc: View > Theme.
    "theme": f'<circle cx="8" cy="8" r="6.5"/><path {FILLED} d="M8 1.5a6.5 6.5 0 0 1 0 13z"/>',
    # A price tag with a hole: attribute section heading.
    "tag": (
        '<path d="M1.5 2.5v5l7 7a1 1 0 0 0 1.4 0l4.6-4.6a1 1 0 0 0 0-1.4l-7-7h-5a1 1 0 0 0-1 1z"/>'
        f'<path {FILLED} d="{dot(5, 5, 1.25)}"/>'
    ),
    # An open tray: welcome drop target.
    "inbox": (
        '<path d="M1.5 9.5l2-6h9l2 6v4a1 1 0 0 1-1 1h-11a1 1 0 0 1-1-1z"/>'
        '<path d="M1.5 9.5h4l1 2h3l1-2h4"/>'
    ),
}


def render() -> dict[str, str]:
    """File name -> SVG text for every icon."""
    return {f"{name}.svg": ROOT + body + "</svg>\n" for name, body in ICONS.items()}


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="make_icons.py", description="Write TinyH5's 16 px SVG icons."
    )
    parser.add_argument(
        "outdir",
        nargs="?",
        type=Path,
        default=DEFAULT_OUT,
        help="output folder (default: tinyh5/resources/icons)",
    )
    out: Path = parser.parse_args(argv[1:]).outdir
    out.mkdir(parents=True, exist_ok=True)
    for filename, text in render().items():
        (out / filename).write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {len(ICONS)} icons to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
