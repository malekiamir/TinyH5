"""Gate 1 (e) of the Milestone 6 contract: the licence inventory against the real tree and About.

``ship.licenses.collect`` (W1-C) runs against this environment's ``.venv`` and W1-D's real
``packaging/licenses/`` for ``macos-arm64`` and ``linux-x86_64``, into ``tmp_path``. Checked:

* every ``RUNTIME_DISTS`` entry has a component with its installed version and its own licence
  files (byte-equal to the dist-info files), PySide6-Essentials and shiboken6 a note naming the
  four Qt texts; Python's licence and the PyInstaller bootloader's ``COPYING.txt`` are there;
  ``QT-THIRD-PARTY.txt`` and ``PYTHON-RUNTIME.txt`` are byte-equal copies; ``APPIMAGE-RUNTIME.txt``
  and ``LGPL-2.1.txt`` exist only for Linux; every ``licenses/*`` pattern of
  ``ship.rules.REQUIRED`` is met and no ``FORBIDDEN`` pattern is hit; the folder holds exactly the
  inventory's files; ``THIRD_PARTY_NOTICES.txt`` names every component with its version and files
  and no absolute path of the build machine; two collections are byte-identical;
* the twelve filter libraries: the installed ``libh5*`` stems, ``HDF5PLUGIN_TEXTS`` and
  ``ship.rules.HDF5PLUGIN_LIBS`` are the same twelve; ``HDF5PLUGIN_TEXTS`` is 4.6.5's map aligned
  to the 7.1.0 sdist paths W1-D reported (:data:`ALIGNED`, equal to ``SOURCES.md`` section 3, to
  W1-D's ``test_packaging_files.HDF5PLUGIN_FILES`` and to W1-C's ``test_licenses.TABLE_4_6_5``);
  each filter component lists exactly its row's files; every committed hdf5plugin text belongs
  to a row; where ``nm`` can read the installed filter binaries, every embedded library whose
  symbols are in a binary has its licence in that library's row;
* every distribution the app imports (all ``tinyh5`` modules and ``WARM_MODULES``, in a fresh
  interpreter) is a ``RUNTIME_DISTS`` entry, so the bundle never carries code without its licence;
* the Linux licence folder names ICU, which the PySide6-Essentials 6.9.3 manylinux wheel ships
  next to the Qt libraries (:data:`LINUX_WHEEL_ICU`);
* every component of each inventory has an About notice (PySide6-Essentials and shiboken6
  under the Qt for Python row) whose licence agrees, every About row is backed by the
  inventory, and the literal list in ``tests/ui/test_about.py`` equals ``RUNTIME_DISTS``.

Needs PyInstaller (the bootloader's licence comes from its dist-info): skipped with the reason
when the ``build`` group is not installed. No network, no PyInstaller run.
"""

from __future__ import annotations

import ast
import html
import importlib.metadata
import json
import os
import re
import shutil
import subprocess
import sys
import sysconfig
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path

import pytest
from ship import licenses, meta, rules

from tinyh5.ui import about

REPO = meta.REPO_ROOT
COMMITTED = REPO / "packaging" / "licenses"
FILTER_TEXTS = COMMITTED / "hdf5plugin"
SOURCES_MD = COMMITTED / "SOURCES.md"
TEST_ABOUT = REPO / "tests" / "ui" / "test_about.py"
TEST_LICENSES = REPO / "tests" / "packaging" / "test_licenses.py"
TEST_PACKAGING_FILES = REPO / "tests" / "packaging" / "test_packaging_files.py"
TARGETS = ("macos-arm64", "linux-x86_64")
LINUX_ONLY = ("APPIMAGE-RUNTIME.txt", "LGPL-2.1.txt")
QT_TEXTS = ("LGPL-3.0.txt", "GPL-3.0.txt", "QT-NOTICE.txt", "QT-THIRD-PARTY.txt")
FILTER_PREFIX = "hdf5plugin filter "
SUBPROCESS_TIMEOUT_S = 120

#: Contract 4.6.5's map with the paths of the hdf5plugin 7.1.0 sdist that W1-D reported
#: (``SOURCES.md`` section 3): the LZ4 and Zstandard filters come from the HDF Group's
#: ``hdf5_plugins`` sources, the Blosc2 filter from ``HDF5-Blosc2`` with ``c-blosc2-zfp``, and
#: the wrapper and embedded-library texts the contract's table missed are added. The map's
#: meaning (the wrapper's licence plus every embedded library's) is the binding part.
ALIGNED: dict[str, tuple[str, ...]] = {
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

#: Native libraries outside Qt that the PySide6-Essentials 6.9.3 ``manylinux_2_28_x86_64``
#: wheel ships in ``PySide6/Qt/lib/`` (read from the wheel's zip central directory, the URL in
#: ``uv.lock``, on 2026-11-29): QtCore links them, so the Linux bundle carries them. The
#: macOS wheel ships none (Qt uses the system's ICU there).
LINUX_WHEEL_ICU = ("libicudata.so.73", "libicui18n.so.73", "libicuuc.so.73")

#: Top-level modules a fresh interpreter shows after importing the app that belong to no
#: distribution: shiboken's and Cython's built-in modules and multiprocessing's alias.
VIRTUAL_MODULES = frozenset(
    {"__feature__", "__mp_main__", "shibokensupport", "signature_bootstrap", "cython_runtime"}
)

#: The About row (its ``<b>`` name; ``None`` = the dialog's first line) that covers each
#: component of the inventory, and a phrase that row must hold for it ("" = the row suffices).
QT_ROW = "Qt for Python (PySide6) and Qt"
INTRO = None
COMPONENT_ROWS: dict[str, tuple[str | None, str]] = {
    "tinyh5": (INTRO, "TinyH5 is free software under the MIT License"),
    "h5py": ("h5py", ""),
    "hdf5plugin": ("hdf5plugin", ""),
    "numpy": ("NumPy", ""),
    "PySide6-Essentials": (QT_ROW, ""),
    "shiboken6": (QT_ROW, ""),
    "pyqtgraph": ("pyqtgraph", ""),
    "platformdirs": ("platformdirs", ""),
    "Qt": (QT_ROW, "ships them as separate shared libraries that can be replaced"),
    "Qt's third-party components": (
        QT_ROW,
        (
            "Qt's own third-party components are listed at "
            "https://doc.qt.io/qt-6/licenses-used-in-qt.html; the installers include their "
            "licence texts."
        ),
    ),
    FILTER_PREFIX: (
        "hdf5plugin",
        (
            "Each compression filter's licence, and those of the libraries it embeds, are "
            "among the installers' licence files."
        ),
    ),
    "Python": ("Python", ""),
    "Libraries built into the Python runtime": (
        "Python",
        "with the libraries built into them (OpenSSL under the Apache License 2.0",
    ),
    "PyInstaller bootloader": ("PyInstaller bootloader", ""),
}
#: The first SPDX term of a distribution's licence and the words its About licence must hold.
LICENCE_WORDS = {
    "MIT": "MIT",
    "BSD-3-Clause": "BSD 3-Clause",
    "LGPL-3.0-only": "LGPLv3",
    "BSD License": "BSD",  # a classifier-only licence (colorama 0.4.6's metadata)
}
#: What backs each About row in the inventory: a component key or a collected file.
ROW_EVIDENCE = {
    QT_ROW: ("component", "Qt"),
    "h5py": ("component", "h5py"),
    "HDF5 (bundled with h5py)": ("file", "h5py/licenses/hdf5.txt"),
    "hdf5plugin": ("component", "hdf5plugin"),
    "NumPy": ("component", "numpy"),
    "platformdirs": ("component", "platformdirs"),
    "pyqtgraph": ("component", "pyqtgraph"),
    "Python": ("component", "Python"),
    "PyInstaller bootloader": ("component", "PyInstaller bootloader"),
}


def _normal(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _installed(name: str) -> bool:
    try:
        importlib.metadata.distribution(name)
    except importlib.metadata.PackageNotFoundError:
        return False
    return True


pytestmark = [
    pytest.mark.skipif(
        not _installed("pyinstaller"),
        reason="PyInstaller (uv's 'build' group) is not installed; the bootloader's licence "
        "comes from its dist-info",
    ),
    pytest.mark.skipif(
        not COMMITTED.is_dir(), reason="packaging/licenses/ (W1-D's texts) does not exist"
    ),
]


# ---------------------------------------------------------------------------------------------
# the collection (once per target per module)
# ---------------------------------------------------------------------------------------------
@dataclass
class Collected:
    target: str
    dest: Path
    inventory: licenses.Inventory | None
    error: str | None

    def get(self) -> licenses.Inventory:
        if self.inventory is None:
            pytest.fail(f"ship.licenses.collect({self.target}) raised: {self.error}")
        return self.inventory


@pytest.fixture(scope="module")
def collected(tmp_path_factory: pytest.TempPathFactory) -> Iterator[dict[str, Collected]]:
    out: dict[str, Collected] = {}
    for target in TARGETS:
        dest = tmp_path_factory.mktemp(f"licenses-{target}") / "licenses"
        try:
            inventory = licenses.collect(dest, target=target)
        except meta.ShipError as exc:
            out[target] = Collected(target, dest, None, str(exc))
        else:
            out[target] = Collected(target, dest, inventory, None)
    yield out
    for item in out.values():
        shutil.rmtree(item.dest.parent, ignore_errors=True)


def _component(inventory: licenses.Inventory, key: str) -> licenses.Component:
    for item in inventory.components:
        if key in {item.dist, item.name}:
            return item
    raise AssertionError(f"no component {key!r} in the {inventory.target} inventory")


def _key(component: licenses.Component) -> str:
    if component.dist in licenses.RUNTIME_DISTS:
        return component.dist
    if component.name.startswith(FILTER_PREFIX):
        return FILTER_PREFIX
    return component.name


def _tree(root: Path) -> dict[str, bytes]:
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def _expand(entry: str) -> list[str]:
    """``entry`` of a map row as ``hdf5plugin/...`` paths of the committed tree (a trailing
    ``/`` means every file of that folder)."""
    path = FILTER_TEXTS / entry
    if entry.endswith("/"):
        return [
            f"hdf5plugin/{item.relative_to(FILTER_TEXTS).as_posix()}"
            for item in sorted(path.rglob("*"))
            if item.is_file() and item.name != ".DS_Store"
        ]
    return [f"hdf5plugin/{entry}"]


def _row_files(row: tuple[str, ...]) -> list[str]:
    return list(dict.fromkeys(name for entry in row for name in _expand(entry)))


# ---------------------------------------------------------------------------------------------
# the inventory on the real tree
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("target", TARGETS)
def test_collect_runs_on_the_real_tree(collected: dict[str, Collected], target: str) -> None:
    item = collected[target]
    inventory = item.get()
    assert inventory.target == target
    on_disk = _tree(item.dest)
    assert set(on_disk) == set(inventory.files), "the folder holds exactly the inventory's files"
    for name, data in on_disk.items():
        assert data, f"{name} is empty"
        assert not (item.dest / name).is_symlink(), name
        assert Path(name).name != ".DS_Store"


@pytest.mark.parametrize("target", TARGETS)
def test_every_runtime_dist_is_covered(collected: dict[str, Collected], target: str) -> None:
    inventory = collected[target].get()
    dest = collected[target].dest
    files = set(inventory.files)
    for name in licenses.RUNTIME_DISTS:
        component = _component(inventory, name)
        assert component.version == importlib.metadata.version(name), name
        assert component.files, f"{name} has no licence file"
        assert set(component.files) <= files, name
        folder = licenses.folder_name(name)
        own = [f for f in component.files if f.startswith(f"{folder}/")]
        assert own, f"{name}: nothing under {folder}/"
        if name in licenses.COVERED_BY:
            assert own == [f"{folder}/{licenses.NOTE_NAME}"], name
            assert set(QT_TEXTS) <= set(component.files), name
            note = (dest / own[0]).read_text(encoding="utf-8")
            assert all(f"../{text}" in note for text in QT_TEXTS), note
    assert (dest / "TinyH5" / "LICENSE").read_bytes() == (REPO / "LICENSE").read_bytes()
    assert not (dest / "tinyh5").exists() or (dest / "tinyh5").samefile(dest / "TinyH5")


@pytest.mark.parametrize("target", TARGETS)
def test_python_and_the_bootloader_licences(collected: dict[str, Collected], target: str) -> None:
    inventory = collected[target].get()
    dest = collected[target].dest
    python = licenses.python_license(Path(sysconfig.get_path("stdlib")), Path(sys.base_prefix))
    assert (dest / "Python" / "LICENSE.txt").read_bytes() == python.read_bytes()
    assert "PYTHON SOFTWARE FOUNDATION LICENSE VERSION 2" in python.read_text(encoding="utf-8")
    assert "Python/LICENSE.txt" in _component(inventory, "Python").files

    bootloader = _component(inventory, "PyInstaller bootloader")
    assert bootloader.files == ("PyInstaller/COPYING.txt",)
    assert bootloader.version == importlib.metadata.version("pyinstaller")
    copying = (dest / "PyInstaller" / "COPYING.txt").read_text(encoding="utf-8")
    assert "Bootloader Exception" in copying


@pytest.mark.parametrize("target", TARGETS)
def test_committed_texts_and_the_linux_only_ones(
    collected: dict[str, Collected], target: str
) -> None:
    inventory = collected[target].get()
    dest = collected[target].dest
    for name in ("QT-THIRD-PARTY.txt", "PYTHON-RUNTIME.txt", "LGPL-RELINKING.txt", *QT_TEXTS):
        assert (dest / name).read_bytes() == (COMMITTED / name).read_bytes(), name
    assert _component(inventory, "Qt's third-party components").files == ("QT-THIRD-PARTY.txt",)
    assert (
        "PYTHON-RUNTIME.txt"
        in _component(inventory, "Libraries built into the Python runtime").files
    )
    linux = meta.target_os(target) == "linux"
    for name in LINUX_ONLY:
        assert (dest / name).is_file() is linux, f"{name} on {target}"
        if linux:
            assert (dest / name).read_bytes() == (COMMITTED / name).read_bytes()
    appimage = [c for c in inventory.components if "AppImage" in c.name]
    if linux:
        assert len(appimage) == 1
        assert set(appimage[0].files) == set(LINUX_ONLY)
    else:
        assert appimage == []


@pytest.mark.parametrize("target", TARGETS)
def test_the_bundle_checks_accept_the_licence_folder(
    collected: dict[str, Collected], target: str
) -> None:
    """The spec adds the folder as ``licenses/`` (3.10): ``bundlecheck`` must find every
    ``licenses/*`` pattern of ``REQUIRED`` in it and no ``FORBIDDEN`` match."""
    inventory = collected[target].get()
    paths = [f"licenses/{name}" for name in inventory.files]
    wanted = [p for p in rules.REQUIRED[target] if p.startswith("licenses/")]
    # 4 everywhere; Linux adds the AppImage runtime's two texts and (since this gate) the
    # ICU and libaec texts of the libraries only the Linux wheels carry
    assert len(wanted) == (8 if meta.target_os(target) == "linux" else 4)
    for pattern in wanted:
        assert any(rules.pattern_matches(pattern, path) for path in paths), pattern
    folders = {"/".join(p.split("/")[:n]) for p in paths for n in range(1, p.count("/") + 1)}
    hits = [
        (pattern, path)
        for pattern in rules.FORBIDDEN
        for path in sorted(folders | set(paths))
        if path not in rules.FORBIDDEN_ALLOWED and rules.pattern_matches(pattern, path)
    ]
    assert hits == []


@pytest.mark.parametrize("target", TARGETS)
def test_notices_name_every_component_and_no_build_path(
    collected: dict[str, Collected], target: str
) -> None:
    inventory = collected[target].get()
    dest = collected[target].dest
    notices = (dest / licenses.NOTICES_NAME).read_text(encoding="utf-8")
    assert target in notices.splitlines()[0]
    for component in inventory.components:
        assert f"{component.name} {component.version}\n" in notices, component.name
        for name in component.files:
            assert f"    {name}\n" in notices, (component.name, name)
    # No absolute path of this machine (the build's home folder or checkout) in any file.
    leaks = [str(REPO), str(Path.home()), str(Path(sys.prefix)), str(Path(sys.base_prefix))]
    for name, data in _tree(dest).items():
        text = data.decode("utf-8", errors="replace")
        found = [leak for leak in leaks if leak in text]
        assert not found, f"{name} holds a local path"


def test_collect_is_deterministic_on_the_real_tree(tmp_path: Path) -> None:
    first = licenses.collect(tmp_path / "one" / "licenses", target="linux-x86_64")
    second = licenses.collect(tmp_path / "two" / "licenses", target="linux-x86_64")
    assert first.files == second.files
    assert _tree(tmp_path / "one" / "licenses") == _tree(tmp_path / "two" / "licenses")


# ---------------------------------------------------------------------------------------------
# the twelve filter libraries (4.6.5's map, aligned to the sdist)
# ---------------------------------------------------------------------------------------------
def test_the_twelve_filter_libraries_agree_everywhere() -> None:
    bundled = licenses.bundled_hdf5plugin_libraries()
    assert len(bundled) == 12
    assert set(bundled) == set(licenses.HDF5PLUGIN_TEXTS) == set(ALIGNED)
    assert set(rules.HDF5PLUGIN_LIBS) == set(bundled)


def test_hdf5plugin_texts_is_the_aligned_map() -> None:
    actual = {stem: set(files) for stem, files in licenses.HDF5PLUGIN_TEXTS.items()}
    assert actual == {stem: set(files) for stem, files in ALIGNED.items()}
    for stem, files in licenses.HDF5PLUGIN_TEXTS.items():
        assert len(files) == len(set(files)), f"{stem} names a file twice"


def _literal(path: Path, name: str) -> object:
    target: ast.expr
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.AnnAssign) and node.value is not None:
            target, value = node.target, node.value
        elif isinstance(node, ast.Assign) and len(node.targets) == 1:
            target, value = node.targets[0], node.value
        else:
            continue
        if isinstance(target, ast.Name) and target.id == name:
            return ast.literal_eval(value)
    raise AssertionError(f"{path.name} has no literal {name}")


def _sources_md_map() -> dict[str, set[str]]:
    text = SOURCES_MD.read_text(encoding="utf-8")
    section = text.split("\n## 3.", 1)[1].split("\n## 4.", 1)[0]
    rows: dict[str, set[str]] = {}
    for line in section.splitlines():
        match = re.match(r"^\| `(libh5\w+)` \| (.+) \|$", line)
        if match:
            rows[match.group(1)] = set(re.findall(r"`([^`]+)`", match.group(2)))
    return rows


def test_the_aligned_map_matches_sources_md_and_both_wave1_tests() -> None:
    aligned = {stem: set(files) for stem, files in ALIGNED.items()}
    assert _sources_md_map() == aligned, "SOURCES.md section 3"
    w1d = _literal(TEST_PACKAGING_FILES, "HDF5PLUGIN_FILES")
    assert isinstance(w1d, dict)
    assert {stem: set(files) for stem, files in w1d.items()} == aligned, "W1-D's test"
    w1c = _literal(TEST_LICENSES, "TABLE_4_6_5")
    assert isinstance(w1c, dict)
    assert {stem: set(files) for stem, files in w1c.items()} == aligned, "W1-C's test"


def test_every_committed_filter_text_belongs_to_a_row() -> None:
    committed = {
        f"hdf5plugin/{path.relative_to(FILTER_TEXTS).as_posix()}"
        for path in FILTER_TEXTS.rglob("*")
        if path.is_file() and path.name != ".DS_Store"
    }
    claimed = {name for row in licenses.HDF5PLUGIN_TEXTS.values() for name in _row_files(row)}
    assert committed - claimed == set(), "committed texts no filter component lists"
    assert claimed - committed == set(), "row files that are not committed"


@pytest.mark.parametrize("target", TARGETS)
def test_each_filter_component_lists_exactly_its_row(
    collected: dict[str, Collected], target: str
) -> None:
    inventory = collected[target].get()
    filters = {
        c.name.removeprefix(FILTER_PREFIX): c
        for c in inventory.components
        if c.name.startswith(FILTER_PREFIX)
    }
    assert set(filters) == set(ALIGNED)
    files = set(inventory.files)
    for stem, row in ALIGNED.items():
        expected = _row_files(row)
        assert set(filters[stem].files) == set(expected), stem
        assert set(expected) <= files, stem
        assert filters[stem].version == importlib.metadata.version("hdf5plugin")


@dataclass(frozen=True)
class Signature:
    library: str
    matches: Callable[[str], bool]
    texts: tuple[str, ...]  # any one of these licence files covers it


#: Symbols that show an embedded library in a filter binary, and the licence files (under
#: ``packaging/licenses/hdf5plugin/``) that cover it. Names are compared without Mach-O's
#: leading underscore; C++ names stay mangled.
SIGNATURES = (
    Signature("LZ4", lambda s: s == "LZ4_compress_default", ("lz4-clib/lib/LICENSE",)),
    Signature("Zstandard", lambda s: s == "ZSTD_compress", ("zstd/LICENSE",)),
    Signature(
        "zlib",
        lambda s: s in {"deflate", "inflate"},
        ("c-blosc/internal-complibs/zlib-1.3.1/LICENSE",),
    ),
    Signature(
        "Snappy",
        lambda s: "6snappy" in s or s.startswith("snappy_"),
        ("snappy/COPYING", "c-blosc/LICENSES/SNAPPY.txt"),
    ),
    Signature("bzip2", lambda s: s == "BZ2_bzCompress", ("bzip2/LICENSE",)),
    Signature("ZFP", lambda s: s == "zfp_stream_open", ("zfp/LICENSE",)),
    Signature("CharLS", lambda s: "charls" in s.lower(), ("charls/LICENSE.md",)),
    Signature("OpenJPH", lambda s: "ojph" in s, ("h5z-htj2k/vendored/OpenJPH/LICENSE",)),
    Signature("SPERR", lambda s: "sperr" in s.lower(), ("SPERR/LICENSE",)),
    Signature(
        "inih",
        lambda s: "9INIReader" in s or s.startswith("ini_parse"),
        ("SZ3/include/SZ3/utils/inih/LICENSE.txt",),
    ),
    Signature("ska_hash", lambda s: "3ska" in s, ("SZ3/include/SZ3/utils/ska_hash/LICENSE.txt",)),
    Signature(
        "Bitshuffle",
        lambda s: "bshuf_" in s,  # c-blosc renames its copy blosc_internal_bshuf_*
        (
            "bitshuffle/LICENSE",
            "c-blosc/LICENSES/BITSHUFFLE.txt",
            "c-blosc2/LICENSES/BITSHUFFLE.txt",
        ),
    ),
    Signature(
        "BloscLZ (FastLZ)",
        lambda s: s.startswith("blosclz_"),
        ("c-blosc/LICENSES/FASTLZ.txt", "c-blosc2/LICENSES/FASTLZ.txt"),
    ),
    Signature("C-Blosc2", lambda s: s.startswith("blosc2_"), ("c-blosc2/LICENSE.txt",)),
    Signature(
        "C-Blosc",
        lambda s: s.startswith("blosc_compress"),
        ("c-blosc/LICENSE.txt", "c-blosc2/LICENSE.txt"),
    ),
    Signature(
        "SZ",
        lambda s: s.startswith("SZ_"),
        ("SZ/copyright-and-BSD-license.txt", "SZ3/copyright-and-BSD-license.txt"),
    ),
)
_MIN_SYMBOLS = 20


def _defined_symbols(path: Path, nm: str) -> set[str]:
    commands = [[nm, str(path)]]
    if sys.platform.startswith("linux"):
        commands.append([nm, "-D", str(path)])  # stripped wheels keep the dynamic table
    names: set[str] = set()
    for command in commands:
        done = subprocess.run(
            command, capture_output=True, text=True, timeout=SUBPROCESS_TIMEOUT_S, check=False
        )
        for line in done.stdout.splitlines():
            parts = line.split()
            if len(parts) == 3 and parts[1] not in {"U", "w", "v"}:
                name = parts[2]
                names.add(name[1:] if sys.platform == "darwin" and name.startswith("_") else name)
    return names


def _filter_binaries() -> dict[str, Path]:
    dist = importlib.metadata.distribution("hdf5plugin")
    folder = Path(str(dist.locate_file("hdf5plugin/plugins")))
    return {
        path.name.split(".", 1)[0]: path
        for path in sorted(folder.iterdir())
        if path.name.startswith("libh5") and path.is_file()
    }


def test_filter_binaries_embed_only_libraries_their_row_licenses() -> None:
    nm = shutil.which("nm")
    if sys.platform == "win32" or nm is None:
        pytest.skip("needs nm and Mach-O or ELF filter binaries (macOS, Linux)")
    binaries = _filter_binaries()
    assert set(binaries) == set(licenses.HDF5PLUGIN_TEXTS)
    problems: list[str] = []
    readable = 0
    for stem, path in binaries.items():
        symbols = _defined_symbols(path, nm)
        if len(symbols) < _MIN_SYMBOLS:
            continue  # stripped beyond use: nothing to conclude from this binary
        readable += 1
        row_files = _row_files(licenses.HDF5PLUGIN_TEXTS[stem])
        row = {name.removeprefix("hdf5plugin/") for name in row_files}
        found = [s for s in SIGNATURES if any(s.matches(symbol) for symbol in symbols)]
        problems += [
            f"{stem} embeds {s.library}; its row lacks every one of {s.texts}"
            for s in found
            if not row & set(s.texts)
        ]
    if readable == 0:
        pytest.skip("nm read no symbols from any filter binary")
    assert problems == []


# ---------------------------------------------------------------------------------------------
# what the bundle carries against RUNTIME_DISTS
# ---------------------------------------------------------------------------------------------
_IMPORTS_CHILD = r"""
import importlib
import json
import pkgutil
import sys

before = set(sys.modules)
import tinyh5
from tinyh5.ui.plot import runtime as plot_runtime

for info in pkgutil.walk_packages(tinyh5.__path__, "tinyh5."):
    importlib.import_module(info.name)
for name in plot_runtime.WARM_MODULES:
    importlib.import_module(name)
tops = sorted({name.split(".")[0] for name in set(sys.modules) - before})

import importlib.metadata

owners = importlib.metadata.packages_distributions()
sys.stdout.write(json.dumps({top: owners.get(top, []) for top in tops}))
"""


def test_every_distribution_the_app_imports_is_a_runtime_dist(tmp_path: Path) -> None:
    """PyInstaller collects whatever the app imports. A distribution outside ``RUNTIME_DISTS``
    would ship without its licence files and without an About notice."""
    env = dict(os.environ)
    env.update(
        MallocLargeCache="0",
        QT_QPA_PLATFORM="offscreen",
        TINYH5_APP_DIR=str(tmp_path / "app"),
    )
    env.pop("PYTHONPATH", None)
    done = subprocess.run(
        [sys.executable, "-I", "-c", _IMPORTS_CHILD],
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=REPO,
        env=env,
        timeout=SUBPROCESS_TIMEOUT_S,
        check=False,
    )
    assert done.returncode == 0, done.stderr[-4000:]
    owners: dict[str, list[str]] = json.loads(done.stdout)
    covered = {_normal(name) for name in licenses.RUNTIME_DISTS}
    missing: dict[str, list[str]] = {}
    unknown: list[str] = []
    for top, dists in owners.items():
        if top in sys.stdlib_module_names or top == "tinyh5":
            continue
        if not dists:
            if not (
                top in VIRTUAL_MODULES
                or re.fullmatch(r"_cython_\d+_\d+_\d+\w*", top)
                or top.startswith("_sysconfigdata_")
            ):
                unknown.append(top)
            continue
        outside = sorted({d for d in dists if _normal(d) not in covered})
        if outside:
            missing[top] = outside
    assert unknown == [], "modules of unknown origin in the app's import closure"
    assert missing == {}, (
        "the app imports these distributions, so the bundle carries them, but RUNTIME_DISTS "
        "(licence folder, notices, About) does not list them"
    )


def test_the_linux_licence_folder_names_icu(collected: dict[str, Collected]) -> None:
    if sys.platform.startswith("linux"):
        import PySide6  # the installed wheel must still match the recorded fact

        lib = Path(PySide6.__file__).parent / "Qt" / "lib"
        assert set(LINUX_WHEEL_ICU) <= {path.name for path in lib.glob("libicu*")}, lib
    inventory = collected["linux-x86_64"].get()
    dest = collected["linux-x86_64"].dest
    named = [
        name
        for name in inventory.files
        if name != "SOURCES.md"
        and re.search(
            r"\bICU\b|International Components for Unicode",
            (dest / name).read_text(encoding="utf-8", errors="replace"),
        )
    ]
    assert named, (
        "the Linux bundle carries ICU 73 (PySide6/Qt/lib/libicu*.so.73, linked by QtCore) "
        "but no licence file or notice of the linux-x86_64 folder names it"
    )


# ---------------------------------------------------------------------------------------------
# the inventory against the About dialog (W1-A)
# ---------------------------------------------------------------------------------------------
def _plain(fragment: str) -> str:
    return " ".join(html.unescape(re.sub(r"<[^>]+>", "", fragment)).split())


def about_rows() -> dict[str | None, tuple[str, str]]:
    """The About notices as ``{row name: (licence, plain text)}``; ``None`` is the first
    line above the list."""
    markup = about.notices_html()
    intro, _, items = markup.partition("<ul>")
    rows: dict[str | None, tuple[str, str]] = {INTRO: ("", _plain(intro))}
    for name, rest in re.findall(r"<li><b>(.*?)</b>(.*?)</li>", items, flags=re.S):
        text = _plain(rest).removeprefix(": ")
        licence = re.split(r"\.(?:\s|$)", text, maxsplit=1)[0]  # "GPL 2.0 or later ..." keeps 2.0
        rows[html.unescape(name)] = (licence, text)
    return rows


def test_the_about_literal_list_equals_runtime_dists() -> None:
    literal = _literal(TEST_ABOUT, "RUNTIME_DISTS")
    assert literal == licenses.RUNTIME_DISTS, "tests/ui/test_about.py RUNTIME_DISTS"
    covered = _literal(TEST_ABOUT, "COVERED_BY")
    assert isinstance(covered, dict)
    assert set(licenses.RUNTIME_DISTS) <= set(covered)


def _first_word(name: str) -> str:
    return name.split(maxsplit=1)[0].casefold()


def _row_for(
    component: licenses.Component, rows: Mapping[str | None, tuple[str, str]]
) -> tuple[str | None, str] | None:
    """The About row (and required phrase) covering ``component``: the fixed table first; a
    component added later (a new distribution, the AppImage runtime, ICU) is covered by a row
    named after it, else by a row whose text names it."""
    key = _key(component)
    if key in COMPONENT_ROWS:
        return COMPONENT_ROWS[key]
    word = _first_word(component.dist or component.name)
    for name in rows:
        if name is not None and word in name.casefold():
            return name, ""
    for name, (_, text) in rows.items():
        if name is not None and re.search(rf"\b{re.escape(word)}\b", text, flags=re.I):
            return name, ""
    return None


@pytest.mark.parametrize("target", TARGETS)
def test_every_inventory_component_has_an_about_notice(
    collected: dict[str, Collected], target: str
) -> None:
    inventory = collected[target].get()
    rows = about_rows()
    problems: list[str] = []
    for component in inventory.components:
        found = _row_for(component, rows)
        if found is None:
            problems.append(f"{component.name} ({component.license}): no About notice")
            continue
        row, phrase = found
        if row not in rows:
            problems.append(f"{component.name}: the About row {row!r} is missing")
            continue
        licence, text = rows[row]
        if phrase and phrase not in text:
            problems.append(f"{component.name}: the About row {row!r} lacks {phrase!r}")
        if component.dist in licenses.RUNTIME_DISTS:
            first = re.split(r"\s+(?:AND|OR)\s+", component.license)[0].strip("() ")
            words = LICENCE_WORDS.get(first)
            if words is None or words not in (licence if row is not INTRO else text):
                problems.append(
                    f"{component.name}: licence {component.license!r} against About {licence!r}"
                )
        elif (
            _key(component) in ("Python", "PyInstaller bootloader") and component.license != licence
        ):
            problems.append(f"{component.name}: {component.license!r} against About {licence!r}")
    assert problems == []


def test_every_about_row_is_backed_by_an_inventory(collected: dict[str, Collected]) -> None:
    """The dialog is the same on every OS: each row must name something at least one of the
    inventories holds (a Linux-only row such as the AppImage runtime's is backed by Linux's)."""
    inventories = [collected[target].get() for target in TARGETS]
    components = [c for inventory in inventories for c in inventory.components]
    files = {name for inventory in inventories for name in inventory.files}
    words = {_first_word(c.dist or c.name) for c in components}
    for row in (name for name in about_rows() if name is not INTRO):
        if row in ROW_EVIDENCE:
            kind, value = ROW_EVIDENCE[row]
            if kind == "component":
                assert any(value in {c.dist, c.name} for c in components), (row, value)
            else:
                assert value in files, (row, value)
        else:
            assert _first_word(row) in words, f"About row {row!r} names nothing that is bundled"
