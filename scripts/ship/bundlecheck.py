"""The bundle check and its JSON report (Milestone 6 contract 4.6.4; ``scripts/check_bundle.py``).

Standard library only. :func:`check` inspects one built one-folder bundle (``TinyH5.app`` on
macOS, the ``TinyH5`` folder with ``_internal`` elsewhere, or an AppDir or extracted AppImage
holding ``usr/lib/tinyh5``) and reports one problem string per finding, and nothing else:

* a :data:`ship.rules.REQUIRED` pattern no file matches;
* a :data:`ship.rules.FORBIDDEN` pattern some path matches (one problem per pattern, naming up to
  three of the paths);
* a floor offender of :func:`ship.binfloor.scan` (one problem per file);
* a bundle or installer above :data:`ship.rules.SIZE_LIMITS`;
* a ``tinyh5-*.dist-info`` whose version is not the release version.

The bundle's ``_MEIPASS`` view on macOS is the union of ``Contents/Frameworks`` and
``Contents/Resources``: PyInstaller keeps data files in ``Resources`` and links them into
``Frameworks`` (= ``sys._MEIPASS``), so a path relative to either folder is a ``_MEIPASS`` path.
Sizes count regular files once (symbolic links are never followed).
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

from ship import binfloor, meta, rules

__all__ = ["REPORT_SCHEMA", "BundleReport", "check", "meipass_dirs"]

#: Version of :meth:`BundleReport.to_json`'s layout.
REPORT_SCHEMA: Final = 1
#: How many of the largest top-level ``_MEIPASS`` entries the report lists.
COMPONENTS_LISTED: Final = 15
_EXAMPLES: Final = 3


@dataclass(frozen=True, slots=True)
class BundleReport:
    """The result of :func:`check`; ``ok`` is True when ``problems`` is empty."""

    target: str
    version: str
    ok: bool
    problems: list[str]
    bundle_bytes: int
    installer: str | None
    installer_bytes: int | None
    files: int
    #: The :data:`COMPONENTS_LISTED` largest top-level ``_MEIPASS`` entries, largest first.
    components: list[tuple[str, int]]
    floor: binfloor.FloorReport
    tools: dict[str, str] = field(default_factory=dict)
    pruned: list[str] = field(default_factory=list)
    #: Linux: every top-level ``_internal/*.so*`` name, for review; empty elsewhere.
    top_level_libs: list[str] = field(default_factory=list)

    def to_json(self) -> dict[str, object]:
        """A JSON-ready dict (``bundle-<target>.json``); tuples become lists."""

        def version(value: tuple[int, ...] | None) -> list[int] | None:
            return None if value is None else list(value)

        return {
            "schema": REPORT_SCHEMA,
            "target": self.target,
            "version": self.version,
            "ok": self.ok,
            "problems": list(self.problems),
            "bundle_bytes": self.bundle_bytes,
            "installer": self.installer,
            "installer_bytes": self.installer_bytes,
            "files": self.files,
            "components": [[name, size] for name, size in self.components],
            "floor": {
                "binaries": self.floor.binaries,
                "per_arch": dict(self.floor.per_arch),
                "macos_max": version(self.floor.macos_max),
                "glibc_max": version(self.floor.glibc_max),
                "glibcxx_max": version(self.floor.glibcxx_max),
                "cxxabi_max": version(self.floor.cxxabi_max),
                "offenders": list(self.floor.offenders),
            },
            "tools": dict(self.tools),
            "pruned": list(self.pruned),
            "top_level_libs": list(self.top_level_libs),
        }


def meipass_dirs(root: Path, target: str) -> list[Path]:
    """The folders that make up the bundle's ``_MEIPASS`` view (module docstring).

    Raises :class:`ship.meta.ShipError` when ``root`` is not a bundle of ``target``'s layout."""
    if meta.target_os(target) == "macos":
        frameworks = root / "Contents" / "Frameworks"
        if not frameworks.is_dir():
            raise meta.ShipError(f"{root} is not a {target} app bundle (no Contents/Frameworks)")
        resources = root / "Contents" / "Resources"
        return [frameworks, resources] if resources.is_dir() else [frameworks]
    for candidate in (root / "_internal", root / "usr" / "lib" / "tinyh5" / "_internal"):
        if candidate.is_dir():
            return [candidate]
    raise meta.ShipError(f"{root} is not a {target} bundle (no _internal folder)")


@dataclass(slots=True)
class _Inventory:
    #: Regular files and links to existing files, by ``_MEIPASS``-relative path.
    files: set[str] = field(default_factory=set)
    #: Every path: files, folders and links.
    paths: set[str] = field(default_factory=set)
    #: Bytes of regular files under each top-level name.
    top_sizes: dict[str, int] = field(default_factory=dict)


def _walk(top: Path, inventory: _Inventory) -> None:
    for dirpath, dirnames, filenames in os.walk(top, followlinks=False):
        rel_dir = Path(dirpath).relative_to(top)
        for name in dirnames:
            rel = (rel_dir / name).as_posix()
            if not Path(dirpath, name).is_symlink() or Path(dirpath, name).exists():
                inventory.paths.add(rel)
        for name in filenames:
            path = Path(dirpath, name)
            rel = (rel_dir / name).as_posix()
            if path.is_symlink():
                if path.is_file():  # a link to an existing file
                    inventory.files.add(rel)
                    inventory.paths.add(rel)
                elif path.exists():  # a link to a folder listed among the files
                    inventory.paths.add(rel)
                continue
            inventory.files.add(rel)
            inventory.paths.add(rel)
            first = rel.split("/", 1)[0]
            inventory.top_sizes[first] = inventory.top_sizes.get(first, 0) + path.lstat().st_size
        for name in dirnames:
            inventory.top_sizes.setdefault((rel_dir / name).as_posix().split("/", 1)[0], 0)


def _sizes(root: Path) -> tuple[int, int]:
    """(bytes, count) of the regular files under ``root``; links are not followed."""
    total = count = 0
    for dirpath, _dirnames, filenames in os.walk(root, followlinks=False):
        for name in filenames:
            path = Path(dirpath, name)
            if not path.is_symlink():
                total += path.lstat().st_size
                count += 1
    return total, count


def _examples(paths: Iterable[str]) -> str:
    ordered = sorted(paths)
    shown = ", ".join(ordered[:_EXAMPLES])
    more = len(ordered) - _EXAMPLES
    return shown + (f" and {more} more" if more > 0 else "")


def _dist_info_version(folder: Path) -> str | None:
    try:
        with (folder / "METADATA").open(encoding="utf-8", errors="replace") as handle:
            for line in handle:
                if not line.strip():
                    break  # the headers end at the first empty line
                if line.startswith("Version:"):
                    return line.partition(":")[2].strip()
    except OSError:
        return None
    return None


def _mib(value: int) -> str:
    return f"{value / (1024 * 1024):.1f} MiB"


def check(
    root: Path,
    target: str,
    *,
    version: str,
    installer: Path | None = None,
    tools: Mapping[str, str] | None = None,
    pruned: Sequence[str] = (),
) -> BundleReport:
    """Check the bundle at ``root`` for ``target`` and release ``version`` (module docstring).

    Raises :class:`ship.meta.ShipError` when ``root`` is not a bundle or ``installer`` is
    missing; every other finding is a problem in the report."""
    meta.check_target(target)
    if not root.is_dir():
        raise meta.ShipError(f"bundle folder {root} does not exist")
    tops = meipass_dirs(root, target)
    inventory = _Inventory()
    for top in tops:
        _walk(top, inventory)
    problems = [
        f"missing: nothing matches {pattern}"
        for pattern in rules.REQUIRED[target]
        if not any(rules.pattern_matches(pattern, path) for path in inventory.files)
    ]
    for pattern in rules.FORBIDDEN:
        hits = {
            path
            for path in inventory.paths
            if path not in rules.FORBIDDEN_ALLOWED and rules.pattern_matches(pattern, path)
        }
        if hits:
            problems.append(f"forbidden: {pattern} matches {_examples(hits)}")
    floor = binfloor.scan(root, target)
    problems.extend(f"floor: {offender}" for offender in floor.offenders)
    bundle_bytes, files = _sizes(root)
    bundle_limit, installer_limit = rules.SIZE_LIMITS[target]
    if bundle_bytes > bundle_limit:
        problems.append(
            f"size: the bundle has {bundle_bytes:,} bytes ({_mib(bundle_bytes)}), above the "
            f"{target} limit of {bundle_limit:,} bytes ({_mib(bundle_limit)})"
        )
    installer_bytes: int | None = None
    if installer is not None:
        if not installer.is_file():
            raise meta.ShipError(f"installer {installer} does not exist")
        installer_bytes = installer.stat().st_size
        if installer_bytes > installer_limit:
            problems.append(
                f"size: the installer {installer.name} has {installer_bytes:,} bytes, above the "
                f"{target} limit of {installer_limit:,} bytes"
            )
    for name in sorted(path for path in inventory.paths if "/" not in path):
        if not (name.startswith("tinyh5-") and name.endswith(".dist-info")):
            continue
        named = name[len("tinyh5-") : -len(".dist-info")]
        stated = named
        for top in tops:
            found = _dist_info_version(top / name)
            if found is not None:
                stated = found
                break
        if named != version or stated != version:
            problems.append(
                f"version: {name} records version {stated}, but the release is {version}"
            )
    components = sorted(inventory.top_sizes.items(), key=lambda item: (-item[1], item[0]))
    top_level_libs: list[str] = []
    if meta.target_os(target) == "linux":
        top_level_libs = sorted(
            path
            for path in inventory.paths
            if "/" not in path and (path.endswith(".so") or ".so." in path)
        )
    return BundleReport(
        target=target,
        version=version,
        ok=not problems,
        problems=problems,
        bundle_bytes=bundle_bytes,
        installer=None if installer is None else installer.name,
        installer_bytes=installer_bytes,
        files=files,
        components=components[:COMPONENTS_LISTED],
        floor=floor,
        tools=dict(sorted((tools or {}).items())),
        pruned=sorted(pruned),
        top_level_libs=top_level_libs,
    )
