"""Check a built TinyH5 bundle: required and forbidden files, platform floor, sizes, version.

Usage::

    python scripts/check_bundle.py --target TARGET [--installer PATH] [--json OUT] BUNDLE

``BUNDLE`` is ``TinyH5.app`` (macOS), the ``TinyH5`` folder holding ``_internal`` (Windows,
Linux) or an AppDir or extracted AppImage. The release version is ``pyproject.toml``'s. Prints one
line per problem and a summary; ``--json`` writes the report (``ship.bundlecheck``, the layout of
``bundle-<target>.json``). Exit codes: 0 the bundle passes, 1 a problem or a failure, 2 usage.

Standard library only (rule 80); it also runs under ``python3 -I`` (it puts its own folder on
``sys.path``, which ``-I`` leaves out).
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path

_SCRIPTS = str(Path(__file__).resolve().parent)
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

from ship import bundlecheck, meta  # noqa: E402  (needs scripts/ on sys.path)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="check_bundle.py",
        description="Check a built TinyH5 bundle against the release rules.",
    )
    parser.add_argument("--target", required=True, choices=meta.TARGETS, help="the build target")
    parser.add_argument(
        "--installer", type=Path, help="the installer built from the bundle (its size is checked)"
    )
    parser.add_argument("--json", type=Path, metavar="OUT", help="write the JSON report to OUT")
    parser.add_argument("bundle", type=Path, metavar="BUNDLE", help="TinyH5.app or TinyH5 folder")
    return parser


def _write_json(path: Path, data: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def main(argv: Sequence[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):  # a path the console cannot encode never crashes
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(errors="backslashreplace")
    args = _parser().parse_args(argv)
    try:
        version = meta.project_version()
        report = bundlecheck.check(
            args.bundle, args.target, version=version, installer=args.installer
        )
    except meta.ShipError as exc:
        print(f"check_bundle: {exc}", file=sys.stderr)
        return 1
    if args.json is not None:
        _write_json(args.json, report.to_json())
    for problem in report.problems:
        print(f"problem: {problem}")
    size = f"{report.bundle_bytes / (1024 * 1024):.1f} MiB"
    summary = f"{report.files} files, {size}, {report.floor.binaries} binaries"
    if report.installer_bytes is not None:
        summary += f", installer {report.installer_bytes / 1_000_000:.1f} MB"
    if report.ok:
        print(f"check_bundle: {args.target} bundle {version} passes ({summary})")
        return 0
    count = len(report.problems)
    print(f"check_bundle: {args.target} bundle {version} has {count} problem(s) ({summary})")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
