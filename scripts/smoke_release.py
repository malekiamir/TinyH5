"""Smoke-test a TinyH5 installer, or summarize a release's reports (Milestone 6 contract 4.7).

Usage::

    python3 scripts/smoke_release.py --target TARGET --artifact PATH --fixture FILE --object PATH
        --out DIR --work DIR [--qt-platform LIST] [--all-users] [--ldd] [--launchservices]
    python3 scripts/smoke_release.py --summarize DIR --out DIR

The first form mounts (macOS), installs (Windows) or extracts (Linux) the installer, runs the
app's ``--self-test`` once per Qt platform of ``--qt-platform`` (a comma list, default
``offscreen``) and writes ``selftest-<target>[-<label>].json`` and its PNG into ``--out``;
``--all-users`` (Windows) tests the all-users install, ``--ldd`` (Linux) checks the extracted
AppImage's libraries, ``--launchservices`` (macOS) only opens ``--fixture`` through LaunchServices
and writes ``launchservices-<target>.txt``. ``--summarize`` writes ``release-report.md`` from the
bundle and self-test reports under DIR. Exit codes: 0 passed, 1 a problem, 2 usage.

Standard library only (rule 80): it runs under a bare ``python3 -I`` on a fresh runner (it puts
its own folder on ``sys.path``). The steps are ``ship.smoke``'s.
"""

from __future__ import annotations

import sys
from pathlib import Path

_SCRIPTS = str(Path(__file__).resolve().parent)
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

from ship import smoke  # noqa: E402  (needs scripts/ on sys.path)

if __name__ == "__main__":
    raise SystemExit(smoke.main())
