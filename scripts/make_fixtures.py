"""Generate TinyH5's test fixtures, for example ``uv run python scripts/make_fixtures.py --ci``.

A thin shim around :mod:`fixturegen.cli`; run with ``--help`` for the options.
"""

from __future__ import annotations

import sys
from pathlib import Path

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if sys.path[:1] != [_SCRIPTS_DIR]:
    sys.path.insert(0, _SCRIPTS_DIR)

from fixturegen.cli import main  # noqa: E402  (needs the sys.path entry above)

if __name__ == "__main__":
    raise SystemExit(main())
