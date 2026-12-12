"""Build TinyH5's one-folder bundle and installer for one target (Milestone 6 contract 4.7).

Usage::

    uv run --no-sync python scripts/build_release.py --target TARGET --work DIR --out DIR
        [--sign-identity ID] [--entitlements PATH] [--notarize] [--sign-sha1 THUMBPRINT]
        [--skip-installer] [--dry-run]

Run it in the synced build environment (contract 3.9): PyInstaller runs as
``sys.executable -m PyInstaller``. Everything is written under ``--work`` and ``--out``: the
installer ``<out>/TinyH5-<version>-<target>.<ext>`` and its bundle report
``<out>/bundle-<target>.json``. ``--dry-run`` prints the commands of every step and runs none.
Exit codes: 0 success, 1 a check or tool failed, 2 usage. The steps are ``ship.build``'s.

Standard library only (rule 80); it puts its own folder on ``sys.path``, so ``python -I`` works.
"""

from __future__ import annotations

import sys
from pathlib import Path

_SCRIPTS = str(Path(__file__).resolve().parent)
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

from ship import build  # noqa: E402  (needs scripts/ on sys.path)

if __name__ == "__main__":
    raise SystemExit(build.main())
