"""Release identifiers, targets, version and tag checks, artifact names, the build context, the
macOS ``Info.plist`` and the file-type table (Milestone 6 contract 4.1, 4.2, 4.6.1, 4.8, 6.2).

Standard library only (rule 80). The release version lives only in ``pyproject.toml``
``[project] version`` (rule 79): :func:`project_version` reads it, and every installer, plist,
version resource and artifact name is derived from it here.

The file-type table is ``tinyh5/services/associations.py``, read **by file path** under the
private module name ``_tinyh5_associations`` (registered in ``sys.modules`` before the module runs,
or its frozen dataclass fails in ``dataclasses._is_type``), so ``tinyh5`` itself is never imported.
"""

from __future__ import annotations

import importlib.util
import io
import re
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Final, Literal, Protocol, cast

__all__ = [
    "APP_NAME",
    "ASSOCIATIONS_MODULE",
    "ASSOCIATIONS_PATH",
    "BUNDLE_ID",
    "CXXABI_MAX",
    "GLIBCXX_MAX",
    "GLIBC_MAX",
    "MACOS_MIN",
    "PUBLISHER",
    "REPO_ROOT",
    "TARGETS",
    "WINDOWS_APP_ID",
    "BuildContext",
    "FileTypeLike",
    "ShipError",
    "artifact_name",
    "associations",
    "associations_module",
    "check_tag",
    "check_target",
    "info_plist",
    "numeric_version",
    "project_version",
    "report_name",
    "target_arch",
    "target_os",
    "utf8_output",
    "windows_version_tuple",
]

#: The repository root (``scripts/ship/meta.py`` lies two folders below it).
REPO_ROOT: Final = Path(__file__).resolve().parents[2]
APP_NAME: Final = "TinyH5"
#: macOS bundle identifier; equals ``associations.APP_ID`` (gate 1 (a) checks it).
BUNDLE_ID: Final = "org.tinyh5.TinyH5"
#: Publisher and company name of the Windows installer and version resource.
PUBLISHER: Final = "TinyH5 project"
#: Inno Setup ``AppId`` (written with a doubled opening brace in the ``.iss``).
WINDOWS_APP_ID: Final = "{2D515C5A-AA0F-4587-A4B0-15C9FC9A3BDD}"
#: ``LSMinimumSystemVersion`` and the highest ``minos`` any bundled Mach-O slice may carry.
MACOS_MIN: Final = "12.0"
#: The Linux floor (rule 84): the newest symbol versions a bundled ELF file may need.
GLIBC_MAX: Final = (2, 31)
GLIBCXX_MAX: Final = (3, 4, 28)
#: GCC 10's libstdc++, the same release as ``GLIBCXX_3.4.28`` (contract 4.6.3).
CXXABI_MAX: Final = (1, 3, 12)
TARGETS: Final = ("macos-arm64", "macos-x86_64", "windows-x64", "linux-x86_64")

#: Where the file-type table lives and the private name it is loaded under (rule 80).
ASSOCIATIONS_PATH: Final = REPO_ROOT / "tinyh5" / "services" / "associations.py"
ASSOCIATIONS_MODULE: Final = "_tinyh5_associations"

_TARGET_OS: Final[dict[str, Literal["macos", "windows", "linux"]]] = {
    "macos-arm64": "macos",
    "macos-x86_64": "macos",
    "windows-x64": "windows",
    "linux-x86_64": "linux",
}
_TARGET_ARCH: Final[dict[str, Literal["arm64", "x86_64"]]] = {
    "macos-arm64": "arm64",
    "macos-x86_64": "x86_64",
    "windows-x64": "x86_64",
    "linux-x86_64": "x86_64",
}
_ARTIFACT_SUFFIX: Final = {
    "macos-arm64": "macos-arm64.dmg",
    "macos-x86_64": "macos-x86_64.dmg",
    "windows-x64": "windows-x64-setup.exe",
    "linux-x86_64": "linux-x86_64.AppImage",
}
_RELEASE: Final = re.compile(r"(\d+(?:\.\d+)*)")
_PLATFORM_NAME: Final = re.compile(r"[A-Za-z0-9_.-]+")
_WINDOWS_PART_MAX: Final = 65535


class ShipError(Exception):
    """A release step cannot continue; the message says why (the tools print it and exit 1)."""


def utf8_output() -> None:
    """Write ``sys.stdout`` and ``sys.stderr`` as UTF-8 whatever the console's or pipe's code
    page, so every printed path reads back exactly: a Windows pipe otherwise gets the ANSI code
    page (cp1252: ``Ü`` becomes one byte that is not UTF-8, a CJK name a ``\\u`` escape), and
    ``python -I`` ignores ``PYTHONUTF8``/``PYTHONIOENCODING``. A name that is not valid Unicode
    (undecodable POSIX bytes) is shown backslash-escaped and never crashes the tool."""
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(encoding="utf-8", errors="backslashreplace")


def check_target(target: str) -> str:
    """Return ``target`` when it is one of :data:`TARGETS`, else raise :class:`ShipError`."""
    if target not in _TARGET_OS:
        raise ShipError(f"unknown target {target!r}; expected one of {', '.join(TARGETS)}")
    return target


def target_os(target: str) -> Literal["macos", "windows", "linux"]:
    """The operating system of a target: ``"macos"``, ``"windows"`` or ``"linux"``."""
    return _TARGET_OS[check_target(target)]


def target_arch(target: str) -> Literal["arm64", "x86_64"]:
    """The CPU architecture of a target (PyInstaller's ``target_arch`` on macOS)."""
    return _TARGET_ARCH[check_target(target)]


def project_version(root: Path = REPO_ROOT) -> str:
    """The release version: ``[project] version`` of ``<root>/pyproject.toml`` (rule 79)."""
    path = root / "pyproject.toml"
    try:
        with path.open("rb") as handle:
            data = tomllib.load(handle)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ShipError(f"cannot read the version from {path}: {exc}") from exc
    project = data.get("project")
    version = project.get("version") if isinstance(project, dict) else None
    if not isinstance(version, str) or not version.strip():
        raise ShipError(f"{path} has no [project] version")
    return version.strip()


def check_tag(tag: str, version: str) -> None:
    """Raise :class:`ShipError` unless ``tag`` is ``v<version>`` (a release tag's own check)."""
    if tag != f"v{version}":
        raise ShipError(
            f"tag {tag} does not match the version {version} in pyproject.toml "
            f"(expected v{version})"
        )


def _release_numbers(version: str) -> list[int]:
    """The leading release numbers of a PEP 440 version (``1.2.3rc1`` gives ``[1, 2, 3]``)."""
    match = _RELEASE.match(version)
    if match is None or "!" in version:
        raise ShipError(
            f"version {version!r} must start with its release numbers, such as 1.2.3 "
            "(no epoch, no leading 'v')"
        )
    return [int(part) for part in match.group(1).split(".")]


def windows_version_tuple(version: str) -> tuple[int, int, int, int]:
    """The four-number form of the Windows version resource and Inno's ``VersionInfoVersion``:
    the release numbers padded with zeros (a suffix such as ``rc1`` is dropped)."""
    numbers = [*_release_numbers(version), 0, 0, 0, 0][:4]
    for number in numbers:
        if number > _WINDOWS_PART_MAX:
            raise ShipError(
                f"version {version!r}: Windows version numbers are at most {_WINDOWS_PART_MAX}"
            )
    return (numbers[0], numbers[1], numbers[2], numbers[3])


def numeric_version(version: str) -> str:
    """``"X.Y.Z"``: the first three release numbers (``CFBundleVersion`` and
    ``CFBundleShortVersionString`` must be period-separated integers)."""
    numbers = [*_release_numbers(version), 0, 0, 0][:3]
    return ".".join(str(number) for number in numbers)


def artifact_name(target: str, version: str) -> str:
    """The installer's file name (contract 4.8), e.g. ``TinyH5-<v>-windows-x64-setup.exe``."""
    return f"{APP_NAME}-{version}-{_ARTIFACT_SUFFIX[check_target(target)]}"


def report_name(
    kind: Literal["bundle", "selftest"], target: str, platform: str = "offscreen"
) -> str:
    """``bundle-<target>.json``, ``selftest-<target>.json`` (offscreen) or
    ``selftest-<target>-<platform>.json`` for another Qt platform or ``allusers``."""
    check_target(target)
    if _PLATFORM_NAME.fullmatch(platform) is None:
        raise ShipError(f"invalid platform name {platform!r} for a report")
    if kind == "bundle":
        if platform != "offscreen":
            raise ShipError("a bundle report has no Qt platform")
        return f"bundle-{target}.json"
    if kind == "selftest":
        if platform == "offscreen":
            return f"selftest-{target}.json"
        return f"selftest-{target}-{platform}.json"
    raise ShipError(f"unknown report kind {kind!r}")


class FileTypeLike(Protocol):
    """What the ship tools read of ``associations.FileType`` (loaded by path, rule 80)."""

    @property
    def key(self) -> str: ...
    @property
    def description(self) -> str: ...
    @property
    def extensions(self) -> tuple[str, ...]: ...
    @property
    def uti(self) -> str: ...
    @property
    def mime(self) -> str | None: ...
    @property
    def rank(self) -> str: ...
    @property
    def progid(self) -> str: ...


def associations_module(path: Path = ASSOCIATIONS_PATH) -> ModuleType:
    """``tinyh5/services/associations.py`` loaded by path as ``_tinyh5_associations``.

    The module is put into ``sys.modules`` before it runs (a frozen, slotted dataclass in a
    module missing from ``sys.modules`` fails in ``dataclasses._is_type``) and taken out again
    if it fails; a second call returns the registered module."""
    loaded = sys.modules.get(ASSOCIATIONS_MODULE)
    if loaded is not None:
        return loaded
    spec = importlib.util.spec_from_file_location(ASSOCIATIONS_MODULE, path)
    if spec is None or spec.loader is None:
        raise ShipError(f"cannot load the file-type table {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[ASSOCIATIONS_MODULE] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(ASSOCIATIONS_MODULE, None)
        raise
    return module


def associations() -> tuple[FileTypeLike, ...]:
    """``associations.FILE_TYPES``, read by path without importing ``tinyh5`` (rule 80)."""
    types = getattr(associations_module(), "FILE_TYPES", None)
    if not isinstance(types, tuple) or not types:
        raise ShipError(f"{ASSOCIATIONS_PATH} defines no FILE_TYPES table")
    return cast("tuple[FileTypeLike, ...]", types)


def info_plist(version: str) -> dict[str, object]:
    """The keys TinyH5 adds to its bundle's ``Info.plist`` (contract 6.2 and 4.6.1).

    The document types and imported UTIs follow :func:`associations` in table order; versions
    follow 4.1 (``CFBundleVersion`` and ``CFBundleShortVersionString`` numeric, the full version
    in ``CFBundleGetInfoString``); ``LSEnvironment`` starts LaunchServices launches with the
    allocator policy (3.4)."""
    numeric = numeric_version(version)
    document_types: list[dict[str, object]] = []
    imported: list[dict[str, object]] = []
    for file_type in associations():
        document_types.append(
            {
                "CFBundleTypeName": file_type.description,
                "CFBundleTypeRole": "Viewer",
                "LSHandlerRank": file_type.rank,
                "LSItemContentTypes": [file_type.uti],
            }
        )
        tags: dict[str, object] = {
            "public.filename-extension": [ext.removeprefix(".") for ext in file_type.extensions]
        }
        if file_type.mime is not None:
            tags["public.mime-type"] = [file_type.mime]
        imported.append(
            {
                "UTTypeIdentifier": file_type.uti,
                "UTTypeDescription": file_type.description,
                "UTTypeConformsTo": ["public.data"],
                "UTTypeTagSpecification": tags,
            }
        )
    return {
        "CFBundleName": APP_NAME,
        "CFBundleDisplayName": APP_NAME,
        "CFBundleIdentifier": BUNDLE_ID,
        "CFBundleShortVersionString": numeric,
        "CFBundleVersion": numeric,
        "CFBundleGetInfoString": version,
        "LSMinimumSystemVersion": MACOS_MIN,
        "NSHighResolutionCapable": True,
        "NSRequiresAquaSystemAppearance": False,
        "NSSupportsAutomaticGraphicsSwitching": True,
        "LSApplicationCategoryType": "public.app-category.developer-tools",
        "LSEnvironment": {"MallocLargeCache": "0"},
        "NSHumanReadableCopyright": "MIT License",
        "CFBundleDocumentTypes": document_types,
        "UTImportedTypeDeclarations": imported,
    }


@dataclass(frozen=True, slots=True)
class BuildContext:
    """Everything one build of one target needs (``scripts/build_release.py`` resolves it)."""

    target: str
    version: str
    repo: Path
    work: Path
    out: Path
    #: macOS signing identity; None signs ad hoc (``-``).
    sign_identity: str | None = None
    entitlements: Path | None = None
    notarize: bool = False
    #: Thumbprint of the certificate the workflow imported into the user's ``My`` store.
    windows_cert_sha1: str | None = None
    dry_run: bool = False

    def __post_init__(self) -> None:
        check_target(self.target)

    def onedir(self) -> Path:
        """PyInstaller's output: ``<work>/dist/TinyH5`` (macOS: ``<work>/dist/TinyH5.app``)."""
        name = f"{APP_NAME}.app" if target_os(self.target) == "macos" else APP_NAME
        return self.work / "dist" / name
