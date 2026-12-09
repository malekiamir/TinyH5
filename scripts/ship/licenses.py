"""The installers' licence folder and ``THIRD_PARTY_NOTICES.txt`` (Milestone 6 contract 3.5, 4.6.5).

Standard library only. :func:`collect` runs in the build environment before PyInstaller (the spec
adds the folder as data ``licenses/``) and assembles:

* ``TinyH5/LICENSE``: the repository's ``LICENSE`` (the editable ``tinyh5`` dist-info holds no
  licence file of its own; the folder is named ``TinyH5`` so that it cannot clash with a
  ``tinyh5`` folder on a case-insensitive file system);
* ``<dist>/...``: for each other :data:`RUNTIME_DISTS` entry, every file of its dist-info
  ``licenses/`` folder and each of its ``License-File`` entries, at their relative paths; a
  distribution of :data:`COVERED_BY` (PySide6-Essentials, shiboken6: their macOS and Linux
  wheels carry no licence file, their Windows wheels only Qt's commercial-licence blurb, which
  is not shipped) always gets ``<dist>/LICENSE-NOTE.txt`` naming the committed texts it is
  used under;
* ``Python/LICENSE.txt`` (:func:`python_license`) and ``PyInstaller/COPYING.txt`` (the bootloader);
* every committed file of ``packaging/licenses/`` at its path (:data:`LINUX_ONLY`: the AppImage
  runtime's texts and those of ICU and libaec, which only the Linux wheels carry, only for
  ``linux-x86_64``), hdf5plugin's filter texts among them;
* ``THIRD_PARTY_NOTICES.txt``: one block per component (name, version, licence, source, files).

It raises :class:`ship.meta.ShipError` when a committed file is missing, when a distribution has
no licence file and no committed text covers it, when a bundled hdf5plugin filter library has no
row in :data:`HDF5PLUGIN_TEXTS` or one of that row's files is missing, when an installed Linux
wheel carries ICU or libaec at another version than :data:`LINUX_NATIVES` records, or when two
sources would write different files to the same path. The output is deterministic: no time
stamps, fixed order.

:func:`linux_system_licenses` adds, after PyInstaller has run in the Linux build container, the
licences of the libraries PyInstaller copied from that system (contract 3.10: the xcb helpers,
libxkbcommon, libdbus-1, libzstd ...), found through their RPM packages; a package that lists no
licence file is covered by a text committed as ``packaging/licenses/linux-system/<package>/``,
which :func:`collect` copies for Linux only.
"""

from __future__ import annotations

import importlib.metadata
import platform
import re
import shutil
import subprocess
import sys
import sysconfig
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Final

from ship import meta

__all__ = [
    "APPIMAGE_RUNTIME_VERSION",
    "COMMITTED",
    "COVERED_BY",
    "HDF5PLUGIN_TEXTS",
    "LINUX_NATIVES",
    "LINUX_ONLY",
    "NOTE_NAME",
    "NOTICES_NAME",
    "NOT_SHIPPED",
    "RUNTIME_DISTS",
    "SYSTEM_FOLDER",
    "Component",
    "Inventory",
    "NativeLibrary",
    "append_notices",
    "bundled_hdf5plugin_libraries",
    "collect",
    "folder_name",
    "linux_native_problems",
    "linux_system_licenses",
    "python_license",
]

#: The distributions whose files the bundle ships (the About dialog lists each one).
RUNTIME_DISTS: Final = (
    "tinyh5",
    "h5py",
    "hdf5plugin",
    "numpy",
    "PySide6-Essentials",
    "shiboken6",
    "pyqtgraph",
    "platformdirs",
    "colorama",  # pyqtgraph 0.14.0 requires and imports it (pyqtgraph/util/cprint.py), gate 1 (e)
)
_QT_TEXTS: Final = ("LGPL-3.0.txt", "GPL-3.0.txt", "QT-NOTICE.txt", "QT-THIRD-PARTY.txt")
#: Committed texts of the licence a distribution is used under, which its wheel does not carry
#: [LC1]: always written as ``<dist>/LICENSE-NOTE.txt`` plus these files.
COVERED_BY: Final[dict[str, tuple[str, ...]]] = {
    "PySide6-Essentials": _QT_TEXTS,
    "shiboken6": _QT_TEXTS,
}
#: Licence files that are not the terms TinyH5 uses a distribution under, so they are never
#: shipped and never count as its licence: the Windows PySide6-Essentials and shiboken6 wheels
#: carry only ``licenses/LicenseRef-Qt-Commercial.txt``, the terms of a commercial Qt licence
#: (TinyH5 uses Qt under the LGPL; the macOS and Linux wheels carry no licence file at all), so
#: without :data:`COVERED_BY` such a wheel ships no licence file on any platform.
NOT_SHIPPED: Final = frozenset({"LicenseRef-Qt-Commercial.txt"})
#: The committed texts of ``packaging/licenses/`` (contract 2.2), each required by :func:`collect`.
COMMITTED: Final = (
    "LGPL-3.0.txt",
    "GPL-3.0.txt",
    "LGPL-2.1.txt",
    "LGPL-RELINKING.txt",
    "QT-NOTICE.txt",
    "QT-THIRD-PARTY.txt",
    "PYTHON-RUNTIME.txt",
    "APPIMAGE-RUNTIME.txt",
    "ICU-LICENSE.txt",
    "LIBAEC-LICENSE.txt",
    "SOURCES.md",
)
#: Committed texts copied only into the Linux AppImage.
LINUX_ONLY: Final = frozenset(
    {"APPIMAGE-RUNTIME.txt", "LGPL-2.1.txt", "ICU-LICENSE.txt", "LIBAEC-LICENSE.txt"}
)
#: The release of the AppImage type-2 runtime the Linux build embeds (``ship.linux.RUNTIME``).
APPIMAGE_RUNTIME_VERSION: Final = "20251108"
NOTICES_NAME: Final = "THIRD_PARTY_NOTICES.txt"
#: The licence folder's subfolder for the libraries a Linux build copies from the build system.
SYSTEM_FOLDER: Final = "linux-system"


@dataclass(frozen=True, slots=True)
class NativeLibrary:
    """A native library a Linux wheel carries beside its own code, with its committed licence:
    ``pattern`` matches its path in ``dist``'s file list, its group 1 the version part that
    must equal ``soname_version`` (the release ``version`` the committed ``text`` is for)."""

    name: str
    dist: str
    pattern: str
    soname_version: str
    version: str
    license: str
    text: str
    source: str


#: The native libraries outside Qt and HDF5 that only the Linux wheels carry (read from the
#: wheels of ``uv.lock`` on 2026-11-29; the macOS and Windows wheels carry neither): QtCore of
#: the PySide6-Essentials 6.9.3 manylinux wheel links ICU 73.2 from ``PySide6/Qt/lib/``, and
#: h5py 3.16.0's HDF5 links libaec 1.1.4 (``libaec`` and its SZIP-compatible ``libsz``) from
#: ``h5py.libs/``. :func:`collect` fails when an installed wheel holds another version.
LINUX_NATIVES: Final = (
    NativeLibrary(
        "ICU (bundled with Qt on Linux)",
        "PySide6-Essentials",
        r"PySide6/Qt/lib/libicuuc\.so\.(\d+)",
        "73",
        "73.2",
        "Unicode-DFS-2016, with the third-party terms in ICU-LICENSE.txt",
        "ICU-LICENSE.txt",
        "https://github.com/unicode-org/icu/releases/tag/release-73-2",
    ),
    NativeLibrary(
        "libaec (bundled with h5py on Linux)",
        "h5py",
        r"h5py\.libs/libaec-[0-9a-f]+\.so\.(\d+\.\d+\.\d+)",
        "0.1.4",
        "1.1.4",
        "BSD-2-Clause",
        "LIBAEC-LICENSE.txt",
        "https://github.com/Deutsches-Klimarechenzentrum/libaec/releases/tag/v1.1.4",
    ),
)
#: The file written for each :data:`COVERED_BY` distribution, naming the texts it is used under.
NOTE_NAME: Final = "LICENSE-NOTE.txt"

#: Each hdf5plugin filter library (file stem) and its files under
#: ``packaging/licenses/hdf5plugin/``: the plugin wrapper's licence and every embedded library's,
#: per hdf5plugin's own table [HP1]; a trailing ``/`` means every file of that folder. The paths
#: are those of the hdf5plugin 7.1.0 sdist's ``lib/`` folder, as ``packaging/licenses/SOURCES.md``
#: section 3 lists them (contract 4.6.5: the LZ4 and Zstandard filters come from the HDF Group's
#: ``hdf5_plugins``, the Blosc2 filter from ``HDF5-Blosc2``).
HDF5PLUGIN_TEXTS: Final[dict[str, tuple[str, ...]]] = {
    "libh5bshuf": (
        "bitshuffle/LICENSE",
        "lz4-clib/LICENSE",
        "lz4-clib/lib/LICENSE",
        "zstd/LICENSE",
    ),
    "libh5blosc": (
        "hdf5-blosc/LICENSES/",
        "c-blosc/LICENSE.txt",
        "c-blosc/LICENSES/",
        "lz4-clib/LICENSE",
        "lz4-clib/lib/LICENSE",
        "snappy/COPYING",
        "c-blosc/internal-complibs/zlib-1.3.1/LICENSE",
        "zstd/LICENSE",
    ),
    "libh5blosc2": (
        "HDF5-Blosc2/LICENSE.txt",
        "HDF5-Blosc2/LICENSES/",
        "PyTables/LICENSE.txt",
        "c-blosc2/LICENSE.txt",
        "c-blosc2/LICENSES/",
        "c-blosc2-zfp/LICENSE",
        "lz4-clib/LICENSE",
        "lz4-clib/lib/LICENSE",
        "zfp/LICENSE",
        "c-blosc/internal-complibs/zlib-1.3.1/LICENSE",
        "zstd/LICENSE",
    ),
    "libh5bzip2": ("PyTables/LICENSE.txt", "bzip2/LICENSE"),
    "libh5fcidecomp": ("fcidecomp/LICENSE", "charls/LICENSE.md", "SPERR/LICENSE"),
    "libh5lz4": (
        "hdf5_plugins/COPYING",
        "hdf5_plugins/LZ4/Additional_Legal/",
        "lz4-clib/LICENSE",
        "lz4-clib/lib/LICENSE",
    ),
    "libh5sperr": ("H5Z-SPERR/LICENSE", "SPERR/LICENSE"),
    "libh5sz": (
        "SZ/copyright-and-BSD-license.txt",
        "SZ/hdf5-filter/H5Z-SZ/COPYRIGHT.txt",
        "c-blosc/internal-complibs/zlib-1.3.1/LICENSE",
        "zstd/LICENSE",
    ),
    "libh5sz3": (
        "SZ3/copyright-and-BSD-license.txt",
        "SZ3/include/SZ3/utils/inih/LICENSE.txt",
        "SZ3/include/SZ3/utils/ska_hash/LICENSE.txt",
        "zstd/LICENSE",
        "SPERR/LICENSE",
    ),
    "libh5zfp": ("H5Z-ZFP/LICENSE", "zfp/LICENSE"),
    "libh5zstd": ("hdf5_plugins/COPYING", "hdf5_plugins/ZSTD/Additional_Legal/", "zstd/LICENSE"),
    "libh5htj2k": ("h5z-htj2k/LICENSE", "h5z-htj2k/vendored/OpenJPH/LICENSE"),
}

_LICENSE_FALLBACK: Final = {"hdf5plugin": "MIT", "tinyh5": "MIT"}
_URL_PREFERENCE: Final = ("source", "source code", "repository", "homepage")
_NO_URL: Final = "not stated in the package metadata"
_SKIP_NAMES: Final = frozenset({".DS_Store"})
_LICENSE_TEXT_MAX: Final = 120


@dataclass(frozen=True, slots=True)
class Component:
    """One block of ``THIRD_PARTY_NOTICES.txt``; ``files`` are relative to the licence folder
    and ``dist`` names the distribution the component comes from, if any."""

    name: str
    version: str
    license: str
    files: tuple[str, ...]
    source: str
    dist: str | None = None


@dataclass(frozen=True, slots=True)
class Inventory:
    """What :func:`collect` wrote: its components and every file (relative POSIX paths)."""

    target: str
    dest: Path
    components: tuple[Component, ...]
    files: tuple[str, ...]

    def component(self, name: str) -> Component:
        """The component named ``name`` (``KeyError`` if there is none)."""
        for item in self.components:
            if item.name == name:
                return item
        raise KeyError(name)


def folder_name(dist: str) -> str:
    """The licence folder of a distribution: ``TinyH5`` for ``tinyh5``, else the dist's name."""
    return meta.APP_NAME if dist == "tinyh5" else dist


def python_license(stdlib: Path, base_prefix: Path) -> Path:
    """Python's ``LICENSE.txt``: ``<stdlib>/LICENSE.txt`` (macOS and Linux layout), else
    ``<base_prefix>/LICENSE.txt`` (the Windows layout: the installation root)."""
    for candidate in (stdlib / "LICENSE.txt", base_prefix / "LICENSE.txt"):
        if candidate.is_file():
            return candidate
    raise meta.ShipError(
        f"Python's LICENSE.txt is in neither {stdlib} nor {base_prefix}; "
        "the build needs a full CPython installation"
    )


def _distribution(name: str) -> importlib.metadata.Distribution:
    try:
        return importlib.metadata.distribution(name)
    except importlib.metadata.PackageNotFoundError as exc:
        raise meta.ShipError(
            f"the distribution {name} is not installed in {sys.executable}'s environment"
        ) from exc


def _dist_info(dist: importlib.metadata.Distribution) -> Path:
    for item in dist.files or ():
        if item.name == "METADATA" and item.parent.name.endswith(".dist-info"):
            return Path(str(dist.locate_file(item.parent)))
    folder = getattr(dist, "_path", None)  # a PathDistribution without RECORD
    if isinstance(folder, Path) and folder.is_dir():
        return folder
    raise meta.ShipError(f"cannot find the .dist-info folder of {dist.metadata['Name']}")


def _safe_relative(text: str) -> PurePosixPath | None:
    rel = PurePosixPath(text.replace("\\", "/"))
    if rel.is_absolute() or not rel.parts or ".." in rel.parts:
        return None
    return rel


def _license_files(dist: importlib.metadata.Distribution) -> list[tuple[str, Path]]:
    """``(relative path, file)`` of the dist-info ``licenses/`` files and ``License-File``
    entries of ``dist``, without duplicates, in sorted order."""
    info = _dist_info(dist)
    found: dict[str, Path] = {}
    folder = info / "licenses"
    if folder.is_dir():
        for path in sorted(folder.rglob("*")):
            if path.is_file() and path.name not in _SKIP_NAMES:
                found.setdefault(path.relative_to(folder).as_posix(), path)
    for entry in dist.metadata.get_all("License-File") or []:
        rel = _safe_relative(entry)
        if rel is None:
            continue
        for candidate in (folder / rel, info / rel):
            if candidate.is_file():
                found.setdefault(rel.as_posix(), candidate)
                break
    return sorted(found.items())


def _metadata_license(dist: importlib.metadata.Distribution, name: str) -> str:
    meta_fields = dist.metadata
    expression = meta_fields.get("License-Expression")
    if expression and expression.strip():
        return expression.strip()
    text = meta_fields.get("License")
    if text and text.strip() and "\n" not in text.strip() and len(text) <= _LICENSE_TEXT_MAX:
        return text.strip()
    for classifier in map(str, meta_fields.get_all("Classifier") or []):
        if classifier.startswith("License ::"):
            return classifier.rsplit("::", 1)[-1].strip()
    return _LICENSE_FALLBACK.get(name, "see the licence files listed")


def _metadata_source(dist: importlib.metadata.Distribution) -> str:
    urls: list[tuple[str, str]] = []
    for entry in dist.metadata.get_all("Project-URL") or []:
        label, _, url = entry.partition(",")
        if url.strip():
            urls.append((label.strip().lower(), url.strip()))
    for wanted in _URL_PREFERENCE:
        for label, url in urls:
            if label == wanted:
                return url
    home = dist.metadata.get("Home-page")
    if home and home.strip():
        return home.strip()
    return urls[0][1] if urls else _NO_URL


def bundled_hdf5plugin_libraries() -> list[str]:
    """The stems of the installed ``hdf5plugin/plugins/libh5*`` libraries (what the bundle
    collects), found in the distribution's file list without importing hdf5plugin."""
    dist = _distribution("hdf5plugin")
    stems: set[str] = set()
    names: Iterable[str]
    if dist.files is not None:
        names = (
            item.parts[2]
            for item in dist.files
            if len(item.parts) == 3 and item.parts[:2] == ("hdf5plugin", "plugins")
        )
    else:
        folder = Path(str(dist.locate_file("hdf5plugin/plugins")))
        names = (path.name for path in folder.iterdir()) if folder.is_dir() else ()
    for name in names:
        if name.startswith("libh5"):
            stems.add(name.split(".", 1)[0])
    return sorted(stems)


class _Writer:
    """Copies files into the licence folder, refusing to overwrite a different file."""

    def __init__(self, dest: Path) -> None:
        self.dest = dest
        self.written: dict[str, Path] = {}

    def copy(self, source: Path, rel: str) -> str:
        target = self.dest / rel
        if rel in self.written:
            if self.written[rel].read_bytes() != source.read_bytes():
                raise meta.ShipError(
                    f"licence files {self.written[rel]} and {source} both want {rel}"
                )
            return rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        self.written[rel] = source
        return rel

    def text(self, rel: str, content: str) -> str:
        if rel in self.written:
            raise meta.ShipError(f"two licence files want {rel}")
        target = self.dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content.encode("utf-8"))
        self.written[rel] = target
        return rel


def _prepare(dest: Path) -> None:
    """Empty ``dest`` if it holds an earlier collection; refuse any other non-empty folder."""
    if dest.exists():
        if not dest.is_dir():
            raise meta.ShipError(f"{dest} exists and is not a folder")
        if any(dest.iterdir()):
            if not (dest / NOTICES_NAME).is_file():
                raise meta.ShipError(f"{dest} is not empty and holds no earlier licence folder")
            shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)


def _check_committed(committed: Path, bundled: list[str]) -> None:
    missing = [name for name in COMMITTED if not (committed / name).is_file()]
    for stem in bundled:
        if stem not in HDF5PLUGIN_TEXTS:
            raise meta.ShipError(
                f"the bundled hdf5plugin library {stem} has no row in HDF5PLUGIN_TEXTS; add its "
                "wrapper and embedded-library licences to packaging/licenses/hdf5plugin/"
            )
        for entry in HDF5PLUGIN_TEXTS[stem]:
            path = committed / "hdf5plugin" / entry
            if entry.endswith("/"):
                if not path.is_dir() or not any(p.is_file() for p in path.rglob("*")):
                    missing.append(f"hdf5plugin/{entry}")
            elif not path.is_file():
                missing.append(f"hdf5plugin/{entry}")
    if missing:
        raise meta.ShipError(
            f"committed licence texts missing under {committed}: "
            + ", ".join(dict.fromkeys(missing))
        )


def _filter_files(committed: Path, stem: str) -> tuple[str, ...]:
    out: list[str] = []
    for entry in HDF5PLUGIN_TEXTS[stem]:
        path = committed / "hdf5plugin" / entry
        if entry.endswith("/"):
            out.extend(
                f"hdf5plugin/{p.relative_to(committed / 'hdf5plugin').as_posix()}"
                for p in sorted(path.rglob("*"))
                if p.is_file() and p.name not in _SKIP_NAMES
            )
        else:
            out.append(f"hdf5plugin/{entry}")
    return tuple(dict.fromkeys(out))


def _pbs_build(base_prefix: Path) -> str | None:
    """The python-build-standalone release of a uv-managed CPython (its ``BUILD`` file)."""
    try:
        text = (base_prefix / "BUILD").read_text(encoding="utf-8").strip()
    except (OSError, UnicodeDecodeError):
        return None
    return text if text.isdigit() else None


def _notice_note(dist: str, version: str, licence: str, texts: tuple[str, ...]) -> str:
    lines = [
        f"TinyH5 uses {dist} {version} under {licence}.",
        "The wheel carries no text of those terms; the full texts are in this folder's parent:",
        *(f"  ../{text}" for text in texts),
        "",
    ]
    return "\n".join(lines)


def linux_native_problems(files: Mapping[str, Iterable[str]]) -> list[str]:
    """Why the committed texts of :data:`LINUX_NATIVES` may not cover the installed wheels:
    ``files`` maps a distribution to its installed file paths (POSIX). A library found at
    another version is a problem; one that is absent (a macOS or Windows wheel) is not."""
    problems: list[str] = []
    for native in LINUX_NATIVES:
        pattern = re.compile(native.pattern)
        found = sorted(
            {
                match.group(1)
                for path in files.get(native.dist, ())
                if (match := pattern.fullmatch(path.replace("\\", "/")))
            }
        )
        if found and found != [native.soname_version]:
            problems.append(
                f"{native.dist} carries {native.name.split(' (')[0]} {', '.join(found)} where "
                f"packaging/licenses/{native.text} covers {native.soname_version}: update the "
                "text, LINUX_NATIVES and the About dialog"
            )
    return problems


def _notices(target: str, version: str, components: Iterable[Component]) -> str:
    title = f"TinyH5 {version}: third-party notices ({target})"
    lines = [
        title,
        "=" * len(title),
        "",
        "TinyH5 includes the components below. Each block names a component, its version, its",
        "licence, where its source is, and the files in this folder with its full licence texts.",
        "LGPL-RELINKING.txt explains how to replace the Qt libraries; SOURCES.md records where",
        "each committed text came from.",
        "",
    ]
    for item in components:
        lines += _block(item)
    return "\n".join(lines)


def _block(item: Component) -> list[str]:
    return [
        f"{item.name} {item.version}",
        f"  Licence: {item.license}",
        f"  Source: {item.source}",
        "  Files:",
        *(f"    {name}" for name in item.files),
        "",
    ]


def append_notices(dest: Path, components: Sequence[Component]) -> None:
    """Add ``components`` to the ``THIRD_PARTY_NOTICES.txt`` of the licence folder ``dest``
    (a folder :func:`collect` wrote, also inside a built bundle), in its block format."""
    notices = dest / NOTICES_NAME
    try:
        text = notices.read_text(encoding="utf-8")
    except OSError as exc:
        raise meta.ShipError(f"{dest} holds no {NOTICES_NAME}: {exc}") from exc
    for item in components:
        missing = [name for name in item.files if not (dest / name).is_file()]
        if missing:
            raise meta.ShipError(f"{item.name}: {', '.join(missing)} not in {dest}")
    lines = [line for item in components for line in _block(item)]
    notices.write_bytes((text.rstrip("\n") + "\n\n" + "\n".join(lines)).encode("utf-8"))


#: ``rpm --queryformat`` of :func:`linux_system_licenses`: one tab-separated line per package.
_RPM_QUERY: Final = "%{NAME}\\t%{VERSION}-%{RELEASE}\\t%{LICENSE}\\t%{URL}\\n"
_RPM_TIMEOUT_S: Final = 60


def _rpm(run: Callable[..., subprocess.CompletedProcess[str]], args: list[str]) -> str:
    try:
        done = run(args, capture_output=True, text=True, timeout=_RPM_TIMEOUT_S, check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        raise meta.ShipError(f"{' '.join(args)} failed: {exc}") from exc
    if done.returncode != 0:
        detail = (done.stderr or done.stdout or "").strip()
        raise meta.ShipError(f"{' '.join(args)} exited with {done.returncode}: {detail}")
    return done.stdout or ""


def linux_system_licenses(
    dest: Path,
    libraries: Sequence[Path],
    *,
    run: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> list[Component]:
    """Copy the licence files of the libraries a Linux build took from the build system into
    ``dest/linux-system/<package>/`` and return one component per RPM package (for
    :func:`append_notices`). ``libraries`` are the system paths PyInstaller copied them from (in
    the build container, contract 3.10: the xcb helpers, libxkbcommon, libdbus-1, libzstd ...).

    Each library is mapped to its package with ``rpm -qf`` and each package's licence files
    are listed with ``rpm -qL``. A package whose ``rpm -qL`` lists no existing file is covered by
    the texts committed as ``packaging/licenses/linux-system/<package>/*``, which :func:`collect`
    has already put into ``dest/linux-system/<package>/`` (Linux builds only).
    :class:`ship.meta.ShipError` when a library belongs to no package (``rpm`` fails) or
    packages list no licence file that exists and have no committed text either (one error
    naming every such package, so one build shows all the texts to commit)."""
    packages: dict[str, tuple[str, str, str, list[str]]] = {}
    for library in libraries:
        out = _rpm(run, ["rpm", "-qf", "--queryformat", _RPM_QUERY, str(library)])
        fields = (out.splitlines() or [""])[0].split("\t")
        if len(fields) != 4 or not fields[0]:
            raise meta.ShipError(f"rpm -qf {library} named no package: {out.strip()!r}")
        name, version, licence, url = fields
        packages.setdefault(name, (version, licence, url, []))[3].append(library.name)
    components: list[Component] = []
    unlicensed: list[str] = []
    for name in sorted(packages):
        libs = packages[name][3]
        listed = [line.strip() for line in _rpm(run, ["rpm", "-qL", name]).splitlines()]
        # the files are absolute paths; "(contains no files)" is not one
        texts = sorted({Path(line) for line in listed if Path(line).is_absolute()})
        texts = [path for path in texts if path.is_file()]
        if not texts:
            committed = dest / SYSTEM_FOLDER / name
            files = sorted(
                f"{SYSTEM_FOLDER}/{name}/{path.name}"
                for path in (committed.iterdir() if committed.is_dir() else ())
                if path.is_file() and path.name not in _SKIP_NAMES
            )
            if not files:
                unlicensed.append(
                    f"the package {name} of {', '.join(sorted(libs))} lists no licence file "
                    f"(commit its licence text as packaging/licenses/{SYSTEM_FOLDER}/{name}/"
                    "<file>)"
                )
                continue
            components.append(_system_component(name, packages[name], files))
            continue
        files = []
        for text in texts:
            rel = f"{SYSTEM_FOLDER}/{name}/{text.name}"
            if rel in files:
                rel = f"{SYSTEM_FOLDER}/{name}/{text.parent.name}-{text.name}"
            target = dest / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(text, target)
            files.append(rel)
        components.append(_system_component(name, packages[name], files))
    if unlicensed:
        raise meta.ShipError(
            "; ".join(unlicensed) + ": with each text's source in packaging/licenses/SOURCES.md, "
            "or stop bundling those libraries"
        )
    return components


def _system_component(
    name: str, package: tuple[str, str, str, list[str]], files: Sequence[str]
) -> Component:
    """One build-system package's notice: ``package`` is ``(version, licence, url, libraries)``."""
    version, licence, url, libs = package
    return Component(
        f"{name} (from the build system: {', '.join(sorted(set(libs)))})",
        version,
        licence or "see the licence files listed",
        tuple(files),
        url if url and url != "(none)" else _NO_URL,
    )


def collect(
    dest: Path,
    *,
    target: str,
    repo: Path = meta.REPO_ROOT,
    stdlib: Path | None = None,
    base_prefix: Path | None = None,
) -> Inventory:
    """Assemble the licence folder for ``target`` in ``dest`` (module docstring) from the
    running environment and ``<repo>``'s committed texts; returns what was written."""
    meta.check_target(target)
    linux = meta.target_os(target) == "linux"
    committed = repo / "packaging" / "licenses"
    bundled = bundled_hdf5plugin_libraries()
    _check_committed(committed, bundled)
    if linux:
        installed = {
            native.dist: [item.as_posix() for item in _distribution(native.dist).files or ()]
            for native in LINUX_NATIVES
        }
        problems = linux_native_problems(installed)
        if problems:
            raise meta.ShipError("; ".join(problems))
    repo_license = repo / "LICENSE"
    if not repo_license.is_file():
        raise meta.ShipError(f"the repository licence {repo_license} is missing")
    stdlib = stdlib if stdlib is not None else Path(sysconfig.get_path("stdlib"))
    base_prefix = base_prefix if base_prefix is not None else Path(sys.base_prefix)
    python_text = python_license(stdlib, base_prefix)

    _prepare(dest)
    writer = _Writer(dest)
    components: list[Component] = []
    versions: dict[str, str] = {}
    for name in RUNTIME_DISTS:
        dist = _distribution(name)
        version = dist.version
        versions[name] = version
        licence = _metadata_license(dist, name)
        folder = folder_name(name)
        files: list[str] = []
        texts = COVERED_BY.get(name)
        if name == "tinyh5":
            files.append(writer.copy(repo_license, f"{folder}/LICENSE"))
        for rel, path in _license_files(dist):
            if name == "tinyh5" and rel == "LICENSE":
                continue  # the repository's LICENSE is that file
            if PurePosixPath(rel).name in NOT_SHIPPED:
                continue  # Qt's commercial terms (Windows wheels): never what TinyH5 uses
            files.append(writer.copy(path, f"{folder}/{rel}"))
        if texts is not None:
            note = _notice_note(name, version, licence, texts)
            files += [writer.text(f"{folder}/{NOTE_NAME}", note), *texts]
        elif not files:
            raise meta.ShipError(
                f"{name} {version} ships no licence file and no committed text covers it; "
                "add its licence to packaging/licenses/ and to COVERED_BY"
            )
        display = meta.APP_NAME if name == "tinyh5" else name
        components.append(
            Component(display, version, licence, tuple(files), _metadata_source(dist), name)
        )

    for path in sorted(committed.rglob("*")):
        rel = path.relative_to(committed).as_posix()
        if not path.is_file() or path.name in _SKIP_NAMES:
            continue
        if (rel in LINUX_ONLY or rel.startswith(f"{SYSTEM_FOLDER}/")) and not linux:
            continue
        writer.copy(path, rel)

    qt_version = versions["PySide6-Essentials"]
    components += [
        Component(
            "Qt",
            qt_version,
            "LGPL-3.0-only (or GPL-2.0-only or GPL-3.0-only)",
            ("LGPL-3.0.txt", "GPL-3.0.txt", "QT-NOTICE.txt", "LGPL-RELINKING.txt"),
            "https://download.qt.io/official_releases/qt/",
        ),
        Component(
            "Qt's third-party components",
            qt_version,
            "the licences listed in QT-THIRD-PARTY.txt",
            ("QT-THIRD-PARTY.txt",),
            "https://doc.qt.io/qt-6/licenses-used-in-qt.html",
        ),
    ]
    components += [
        Component(
            f"hdf5plugin filter {stem}",
            versions["hdf5plugin"],
            "the filter wrapper's licence and each embedded library's, in the files listed",
            _filter_files(committed, stem),
            "https://github.com/silx-kit/hdf5plugin",
        )
        for stem in bundled
    ]
    python_version = platform.python_version()
    build = _pbs_build(base_prefix)
    pyinstaller = _distribution("pyinstaller")
    copying = [path for rel, path in _license_files(pyinstaller) if rel.endswith("COPYING.txt")]
    if not copying:
        raise meta.ShipError("PyInstaller's COPYING.txt (the bootloader's licence) is missing")
    components += [
        Component(
            "Python",
            python_version,
            "Python Software Foundation License Version 2",
            (writer.copy(python_text, "Python/LICENSE.txt"),),
            "https://www.python.org/downloads/source/",
        ),
        Component(
            "Libraries built into the Python runtime",
            f"python-build-standalone {build}" if build else python_version,
            "OpenSSL under the Apache License 2.0; the others under the licences in "
            "PYTHON-RUNTIME.txt",
            ("PYTHON-RUNTIME.txt",),
            "https://github.com/astral-sh/python-build-standalone",
        ),
        Component(
            "PyInstaller bootloader",
            pyinstaller.version,
            "GPL 2.0 or later with the PyInstaller bootloader exception",
            (writer.copy(copying[0], "PyInstaller/COPYING.txt"),),
            _metadata_source(pyinstaller),
            "pyinstaller",
        ),
    ]
    if linux:
        components += [
            Component(n.name, n.version, n.license, (n.text,), n.source) for n in LINUX_NATIVES
        ]
        components.append(
            Component(
                "AppImage runtime (type2-runtime)",
                APPIMAGE_RUNTIME_VERSION,
                "MIT; it links libfuse 3 (LGPL-2.1), squashfuse, zstd, zlib, mimalloc and musl "
                "statically",
                ("APPIMAGE-RUNTIME.txt", "LGPL-2.1.txt"),
                "https://github.com/AppImage/type2-runtime",
            )
        )
    writer.text(NOTICES_NAME, _notices(target, versions["tinyh5"], components))
    return Inventory(
        target=target,
        dest=dest,
        components=tuple(components),
        files=tuple(sorted(writer.written)),
    )
