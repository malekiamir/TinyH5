"""``ship.licenses``: the installers' licence folder (contract 3.5, 4.6.5, 8.1).

``collect`` runs against the running environment's distributions with a **fake committed tree**
(``tmp_path/repo`` holding every file name of 2.2 and of 4.6.5's table; rule 91: the real texts
are W1-D's). The real ``packaging/licenses/`` gets the same checks when it exists.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import subprocess
import sys
import sysconfig
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pytest
from ship import licenses, meta, rules

needs_pyinstaller = pytest.mark.skipif(
    importlib.util.find_spec("PyInstaller") is None,
    reason="PyInstaller (the build dependency group) is not installed; the bootloader licence "
    "comes from its distribution",
)

#: Contract 4.6.5's table, aligned (as 4.6.5 allows) with the hdf5plugin 7.1.0 sdist paths that
#: ``packaging/licenses/SOURCES.md`` section 3 records (the LZ4 and Zstandard filters' licences
#: are under ``hdf5_plugins/``; the Blosc2 wrapper, c-blosc, c-blosc2, LZ4, SZ and SZ3 rows gain
#: the wrapper and embedded-library texts the contract's list missed).
TABLE_4_6_5 = {
    "libh5bshuf": {
        "bitshuffle/LICENSE",
        "lz4-clib/LICENSE",
        "lz4-clib/lib/LICENSE",
        "zstd/LICENSE",
    },
    "libh5blosc": {
        "hdf5-blosc/LICENSES/",
        "c-blosc/LICENSE.txt",
        "c-blosc/LICENSES/",
        "lz4-clib/LICENSE",
        "lz4-clib/lib/LICENSE",
        "snappy/COPYING",
        "c-blosc/internal-complibs/zlib-1.3.1/LICENSE",
        "zstd/LICENSE",
    },
    "libh5blosc2": {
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
    },
    "libh5bzip2": {"PyTables/LICENSE.txt", "bzip2/LICENSE"},
    "libh5fcidecomp": {"fcidecomp/LICENSE", "charls/LICENSE.md", "SPERR/LICENSE"},
    "libh5lz4": {
        "hdf5_plugins/COPYING",
        "hdf5_plugins/LZ4/Additional_Legal/",
        "lz4-clib/LICENSE",
        "lz4-clib/lib/LICENSE",
    },
    "libh5sperr": {"H5Z-SPERR/LICENSE", "SPERR/LICENSE"},
    "libh5sz": {
        "SZ/copyright-and-BSD-license.txt",
        "SZ/hdf5-filter/H5Z-SZ/COPYRIGHT.txt",
        "c-blosc/internal-complibs/zlib-1.3.1/LICENSE",
        "zstd/LICENSE",
    },
    "libh5sz3": {
        "SZ3/copyright-and-BSD-license.txt",
        "SZ3/include/SZ3/utils/inih/LICENSE.txt",
        "SZ3/include/SZ3/utils/ska_hash/LICENSE.txt",
        "zstd/LICENSE",
        "SPERR/LICENSE",
    },
    "libh5zfp": {"H5Z-ZFP/LICENSE", "zfp/LICENSE"},
    "libh5zstd": {"hdf5_plugins/COPYING", "hdf5_plugins/ZSTD/Additional_Legal/", "zstd/LICENSE"},
    "libh5htj2k": {"h5z-htj2k/LICENSE", "h5z-htj2k/vendored/OpenJPH/LICENSE"},
}
QT_TEXTS = ("LGPL-3.0.txt", "GPL-3.0.txt", "QT-NOTICE.txt", "QT-THIRD-PARTY.txt")


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def fake_repo(root: Path) -> Path:
    """A repository with a ``LICENSE`` and every committed licence file name (fake texts)."""
    _write(root / "LICENSE", "MIT License (test copy)\n")
    committed = root / "packaging" / "licenses"
    for name in licenses.COMMITTED:
        _write(committed / name, f"committed text {name}\n")
    for entries in licenses.HDF5PLUGIN_TEXTS.values():
        for entry in entries:
            path = committed / "hdf5plugin" / entry
            if entry.endswith("/"):
                _write(path / "LICENSE.txt", f"folder text {entry}\n")
            else:
                _write(path, f"filter text {entry}\n")
    _write(committed / ".DS_Store", "finder\n")
    return root


def _tree(dest: Path) -> dict[str, bytes]:
    return {
        path.relative_to(dest).as_posix(): path.read_bytes()
        for path in sorted(dest.rglob("*"))
        if path.is_file()
    }


def _check_inventory(inventory: licenses.Inventory, repo: Path, target: str) -> None:
    dest = inventory.dest
    files = _tree(dest)
    assert set(files) == set(inventory.files)
    assert list(inventory.files) == sorted(inventory.files)
    for dist in licenses.RUNTIME_DISTS:
        folder = licenses.folder_name(dist)
        assert any(name.startswith(f"{folder}/") for name in files), dist
    assert licenses.folder_name("tinyh5") == "TinyH5"
    assert files["TinyH5/LICENSE"] == (repo / "LICENSE").read_bytes()
    stdlib = Path(sysconfig.get_path("stdlib"))
    python = licenses.python_license(stdlib, Path(sys.base_prefix))
    assert files["Python/LICENSE.txt"] == python.read_bytes()
    assert b"GNU GENERAL PUBLIC LICENSE" in files["PyInstaller/COPYING.txt"]
    assert "h5py/licenses/hdf5.txt" in files  # h5py's bundled HDF5 and LZF [LC1]
    assert "h5py/lzf/LICENSE.txt" in files
    assert "numpy/LICENSE.txt" in files
    for dist in ("PySide6-Essentials", "shiboken6"):
        note = files[f"{dist}/{licenses.NOTE_NAME}"].decode()
        for text in QT_TEXTS:
            assert f"../{text}" in note
    committed = repo / "packaging" / "licenses"
    for path in committed.rglob("*"):
        rel = path.relative_to(committed).as_posix()
        if not path.is_file() or path.name == ".DS_Store":
            continue
        linux_only = rel in licenses.LINUX_ONLY or rel.startswith(f"{licenses.SYSTEM_FOLDER}/")
        if linux_only and target != "linux-x86_64":
            assert rel not in files
        else:
            assert files[rel] == path.read_bytes(), rel
    assert not any(name.endswith(".DS_Store") for name in files)
    linux = target == "linux-x86_64"
    for name in ("APPIMAGE-RUNTIME.txt", "LGPL-2.1.txt", "ICU-LICENSE.txt", "LIBAEC-LICENSE.txt"):
        assert (name in files) is linux, name

    names = [item.name for item in inventory.components]
    assert len(names) == len(set(names))
    by_dist = {item.dist: item for item in inventory.components if item.dist}
    assert set(licenses.RUNTIME_DISTS) <= set(by_dist)
    for dist in licenses.RUNTIME_DISTS:
        assert by_dist[dist].version == importlib.metadata.version(dist)
    for name in (
        "TinyH5",
        "Qt",
        "Qt's third-party components",
        "Python",
        "Libraries built into the Python runtime",
        "PyInstaller bootloader",
    ):
        assert name in names
    filters = [n for n in names if n.startswith("hdf5plugin filter ")]
    assert filters == [f"hdf5plugin filter {s}" for s in licenses.bundled_hdf5plugin_libraries()]
    assert ("AppImage runtime (type2-runtime)" in names) is linux
    for native in licenses.LINUX_NATIVES:
        assert (native.name in names) is linux, native.name
        if linux:
            assert inventory.component(native.name).files == (native.text,)
            assert inventory.component(native.name).version == native.version
    for item in inventory.components:
        assert item.files, item.name
        for name in item.files:
            assert name in files, (item.name, name)
    assert inventory.component("Qt").files == (
        "LGPL-3.0.txt",
        "GPL-3.0.txt",
        "QT-NOTICE.txt",
        "LGPL-RELINKING.txt",
    )
    assert inventory.component("Qt's third-party components").files == ("QT-THIRD-PARTY.txt",)
    assert inventory.component("Libraries built into the Python runtime").files == (
        "PYTHON-RUNTIME.txt",
    )
    # every filter component lists exactly its row's files (a folder entry: each file in it)
    filter_root = repo / "packaging" / "licenses" / "hdf5plugin"
    for stem in licenses.bundled_hdf5plugin_libraries():
        expected: set[str] = set()
        for entry in TABLE_4_6_5[stem]:
            if entry.endswith("/"):
                expected |= {
                    f"hdf5plugin/{path.relative_to(filter_root).as_posix()}"
                    for path in (filter_root / entry).rglob("*")
                    if path.is_file() and path.name != ".DS_Store"
                }
            else:
                expected.add(f"hdf5plugin/{entry}")
        assert set(inventory.component(f"hdf5plugin filter {stem}").files) == expected, stem
    zstd = inventory.component("hdf5plugin filter libh5zstd")
    assert {"hdf5plugin/hdf5_plugins/COPYING", "hdf5plugin/zstd/LICENSE"} <= set(zstd.files)

    notices = files[licenses.NOTICES_NAME].decode()
    assert notices.startswith(f"TinyH5 {importlib.metadata.version('tinyh5')}: third-party")
    for item in inventory.components:
        assert f"\n{item.name} {item.version}\n" in notices, item.name
        assert f"  Licence: {item.license}\n" in notices
        assert f"  Source: {item.source}\n" in notices
    for text in ("QT-THIRD-PARTY.txt", "PYTHON-RUNTIME.txt", "LGPL-RELINKING.txt"):
        assert text in notices
    assert ("APPIMAGE-RUNTIME.txt" in notices) is linux


@needs_pyinstaller
@pytest.mark.parametrize("target", ["macos-arm64", "linux-x86_64", "windows-x64"])
def test_collect_with_a_fake_committed_tree(tmp_path: Path, target: str) -> None:
    repo = fake_repo(tmp_path / "repo")
    inventory = licenses.collect(tmp_path / "licenses", target=target, repo=repo)
    assert inventory.target == target
    _check_inventory(inventory, repo, target)


@needs_pyinstaller
@pytest.mark.parametrize("target", ["macos-arm64", "linux-x86_64", "windows-x64"])
def test_committed_build_system_texts_go_only_into_the_linux_folder(
    tmp_path: Path, target: str
) -> None:
    """A text committed as ``packaging/licenses/linux-system/<package>/`` (for a container
    package that lists no licence file) is copied for Linux only, where
    :func:`licenses.linux_system_licenses` finds it."""
    repo = fake_repo(tmp_path / "repo")
    rel = f"{licenses.SYSTEM_FOLDER}/libzstd/LICENSE"
    _write(repo / "packaging" / "licenses" / rel, "BSD licence of zstd\n")
    inventory = licenses.collect(tmp_path / "licenses", target=target, repo=repo)
    _check_inventory(inventory, repo, target)
    assert (rel in _tree(inventory.dest)) is (target == "linux-x86_64")


@needs_pyinstaller
def test_collect_is_deterministic_and_replaces_an_earlier_collection(tmp_path: Path) -> None:
    repo = fake_repo(tmp_path / "repo")
    first = licenses.collect(tmp_path / "a", target="macos-arm64", repo=repo)
    second = licenses.collect(tmp_path / "Lizenzen Ü", target="macos-arm64", repo=repo)
    assert _tree(first.dest) == _tree(second.dest)
    assert first.components == second.components
    (tmp_path / "a" / "stale.txt").write_text("left from an earlier build")
    again = licenses.collect(tmp_path / "a", target="macos-arm64", repo=repo)
    assert _tree(again.dest) == _tree(second.dest)


@needs_pyinstaller
def test_collect_refuses_a_foreign_folder(tmp_path: Path) -> None:
    repo = fake_repo(tmp_path / "repo")
    dest = tmp_path / "busy"
    dest.mkdir()
    (dest / "keep.txt").write_text("someone's file")
    with pytest.raises(meta.ShipError, match="not empty"):
        licenses.collect(dest, target="macos-arm64", repo=repo)
    assert (dest / "keep.txt").exists()
    with pytest.raises(meta.ShipError, match="unknown target"):
        licenses.collect(tmp_path / "x", target="macos-ppc", repo=repo)


def test_python_license_layouts(tmp_path: Path) -> None:
    posix = tmp_path / "posix"
    _write(posix / "lib" / "python3.12" / "LICENSE.txt", "PSF (POSIX layout)\n")
    found = licenses.python_license(posix / "lib" / "python3.12", posix)
    assert found == posix / "lib" / "python3.12" / "LICENSE.txt"
    windows = tmp_path / "windows"
    _write(windows / "LICENSE.txt", "PSF (Windows layout)\n")
    (windows / "Lib").mkdir()
    assert licenses.python_license(windows / "Lib", windows) == windows / "LICENSE.txt"
    neither = tmp_path / "neither"
    (neither / "Lib").mkdir(parents=True)
    with pytest.raises(meta.ShipError, match=r"LICENSE\.txt"):
        licenses.python_license(neither / "Lib", neither)


def test_hdf5plugin_texts_table() -> None:
    assert {stem: set(files) for stem, files in licenses.HDF5PLUGIN_TEXTS.items()} == TABLE_4_6_5
    for stem, files in licenses.HDF5PLUGIN_TEXTS.items():
        assert len(files) == len(set(files)), stem
    assert set(licenses.HDF5PLUGIN_TEXTS) == set(rules.HDF5PLUGIN_LIBS)
    installed = licenses.bundled_hdf5plugin_libraries()
    assert len(installed) == 12
    assert set(installed) <= set(licenses.HDF5PLUGIN_TEXTS)


def test_constants() -> None:
    assert licenses.RUNTIME_DISTS == (
        "tinyh5",
        "h5py",
        "hdf5plugin",
        "numpy",
        "PySide6-Essentials",
        "shiboken6",
        "pyqtgraph",
        "platformdirs",
        "colorama",
    )
    assert licenses.COVERED_BY == {"PySide6-Essentials": QT_TEXTS, "shiboken6": QT_TEXTS}
    assert {"LicenseRef-Qt-Commercial.txt"} == licenses.NOT_SHIPPED
    assert set(licenses.COMMITTED) == {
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
    }
    assert {
        "APPIMAGE-RUNTIME.txt",
        "LGPL-2.1.txt",
        "ICU-LICENSE.txt",
        "LIBAEC-LICENSE.txt",
    } == licenses.LINUX_ONLY
    assert [(n.text, n.version) for n in licenses.LINUX_NATIVES] == [
        ("ICU-LICENSE.txt", "73.2"),
        ("LIBAEC-LICENSE.txt", "1.1.4"),
    ]


@needs_pyinstaller
@pytest.mark.parametrize(
    "missing",
    [
        "QT-THIRD-PARTY.txt",
        "PYTHON-RUNTIME.txt",
        "LGPL-RELINKING.txt",
        "APPIMAGE-RUNTIME.txt",
        "hdf5plugin/zstd/LICENSE",
        "hdf5plugin/c-blosc2/LICENSES/LICENSE.txt",
    ],
)
def test_a_missing_committed_file_raises(tmp_path: Path, missing: str) -> None:
    repo = fake_repo(tmp_path / "repo")
    (repo / "packaging" / "licenses" / missing).unlink()
    label = missing.rsplit("/", 1)[0] + "/" if missing.endswith("LICENSES/LICENSE.txt") else missing
    with pytest.raises(meta.ShipError, match="committed licence texts missing") as caught:
        licenses.collect(tmp_path / "out", target="macos-arm64", repo=repo)
    assert label in str(caught.value)
    assert not (tmp_path / "out").exists()


@needs_pyinstaller
def test_a_missing_repository_license_raises(tmp_path: Path) -> None:
    repo = fake_repo(tmp_path / "repo")
    (repo / "LICENSE").unlink()
    with pytest.raises(meta.ShipError, match="repository licence"):
        licenses.collect(tmp_path / "out", target="linux-x86_64", repo=repo)


@needs_pyinstaller
def test_a_distribution_without_licence_and_coverage_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = fake_repo(tmp_path / "repo")
    monkeypatch.setattr(licenses, "COVERED_BY", {"PySide6-Essentials": QT_TEXTS})
    with pytest.raises(meta.ShipError, match=r"shiboken6 \S+ ships no licence file"):
        licenses.collect(tmp_path / "out", target="macos-arm64", repo=repo)


@needs_pyinstaller
def test_an_unknown_bundled_filter_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = fake_repo(tmp_path / "repo")
    stems = [*licenses.bundled_hdf5plugin_libraries(), "libh5newfilter"]
    monkeypatch.setattr(licenses, "bundled_hdf5plugin_libraries", lambda: stems)
    with pytest.raises(meta.ShipError, match="libh5newfilter has no row in HDF5PLUGIN_TEXTS"):
        licenses.collect(tmp_path / "out", target="macos-arm64", repo=repo)


@needs_pyinstaller
def test_two_sources_for_one_path_raise(tmp_path: Path) -> None:
    repo = fake_repo(tmp_path / "repo")
    _write(repo / "packaging" / "licenses" / "hdf5plugin" / "LICENSE", "not hdf5plugin's text\n")
    with pytest.raises(meta.ShipError, match="both want hdf5plugin/LICENSE"):
        licenses.collect(tmp_path / "out", target="macos-arm64", repo=repo)


REAL_COMMITTED = meta.REPO_ROOT / "packaging" / "licenses"


@needs_pyinstaller
@pytest.mark.skipif(
    not REAL_COMMITTED.is_dir(),
    reason="packaging/licenses/ (W1-D's committed licence texts) does not exist yet",
)
@pytest.mark.parametrize("target", ["macos-arm64", "linux-x86_64"])
def test_collect_with_the_real_committed_tree(tmp_path: Path, target: str) -> None:
    inventory = licenses.collect(tmp_path / "licenses", target=target, repo=meta.REPO_ROOT)
    _check_inventory(inventory, meta.REPO_ROOT, target)
    files = set(inventory.files)
    for stem in licenses.bundled_hdf5plugin_libraries():
        for entry in licenses.HDF5PLUGIN_TEXTS[stem]:
            if entry.endswith("/"):
                assert any(name.startswith(f"hdf5plugin/{entry}") for name in files), entry
            else:
                assert f"hdf5plugin/{entry}" in files, entry


# ---------------------------------------------------------------------------------------------
# what only other platforms' wheels carry (gate 1 review), with fake distributions
# ---------------------------------------------------------------------------------------------
def fake_dist(
    site: Path, name: str, version: str, *, licence_files: dict[str, str], other: Sequence[str]
) -> importlib.metadata.Distribution:
    """A dist-info folder under ``site`` (METADATA, RECORD, ``licenses/`` files) and the
    empty files ``other`` (paths relative to ``site``)."""
    info = site / f"{name.replace('-', '_')}-{version}.dist-info"
    lines = ["Metadata-Version: 2.4", f"Name: {name}", f"Version: {version}"]
    lines.append("License: LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only")
    lines += [f"License-File: {rel}" for rel in licence_files]
    _write(info / "METADATA", "\n".join(lines) + "\n")
    for rel, text in licence_files.items():
        _write(info / "licenses" / rel, text)
    record = [f"{info.name}/METADATA,,", *(f"{info.name}/licenses/{r},," for r in licence_files)]
    record += [f"{path},," for path in other]
    for path in other:  # importlib.metadata lists only files that exist
        _write(site / path, "")
    _write(info / "RECORD", "\n".join(record) + "\n")
    return importlib.metadata.PathDistribution(info)


def _replace_dists(
    monkeypatch: pytest.MonkeyPatch, fakes: dict[str, importlib.metadata.Distribution]
) -> None:
    real: Callable[[str], importlib.metadata.Distribution] = licenses._distribution
    monkeypatch.setattr(licenses, "_distribution", lambda name: fakes.get(name) or real(name))


COMMERCIAL = "Licensees holding valid commercial Qt licenses may use this software ...\n"


@needs_pyinstaller
def test_windows_qt_wheels_ship_the_lgpl_note_not_the_commercial_terms(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The Windows PySide6-Essentials and shiboken6 wheels carry only
    ``licenses/LicenseRef-Qt-Commercial.txt``: the note and the Qt texts are written anyway,
    and the commercial terms (not what TinyH5 uses Qt under) are not shipped."""
    site = tmp_path / "site"
    fakes = {
        dist: fake_dist(
            site,
            dist,
            importlib.metadata.version(dist),
            licence_files={"LicenseRef-Qt-Commercial.txt": COMMERCIAL},
            other=[],
        )
        for dist in ("PySide6-Essentials", "shiboken6")
    }
    _replace_dists(monkeypatch, fakes)
    repo = fake_repo(tmp_path / "repo")
    inventory = licenses.collect(tmp_path / "licenses", target="windows-x64", repo=repo)
    _check_inventory(inventory, repo, "windows-x64")
    for dist in ("PySide6-Essentials", "shiboken6"):
        component = next(item for item in inventory.components if item.dist == dist)
        assert component.files == (f"{dist}/{licenses.NOTE_NAME}", *QT_TEXTS)
        note = (inventory.dest / dist / licenses.NOTE_NAME).read_text(encoding="utf-8")
        assert note.startswith(f"TinyH5 uses {dist} ")
        assert "LGPL-3.0-only" in note
    assert not any("Commercial" in name for name in inventory.files)
    assert not list(inventory.dest.rglob("LicenseRef-*"))


def test_linux_native_problems() -> None:
    icu = ["PySide6/Qt/lib/libicuuc.so.73", "PySide6/Qt/lib/libicudata.so.73"]
    aec = ["h5py.libs/libaec-a27cf049.so.0.1.4", "h5py.libs/libsz-c6be10dd.so.2.0.1"]
    assert licenses.linux_native_problems({"PySide6-Essentials": icu, "h5py": aec}) == []
    # a macOS or Windows environment carries neither: nothing to check
    assert licenses.linux_native_problems({"PySide6-Essentials": ["PySide6/QtCore.abi3.so"]}) == []
    assert licenses.linux_native_problems({}) == []
    newer = licenses.linux_native_problems(
        {
            "PySide6-Essentials": ["PySide6/Qt/lib/libicuuc.so.74"],
            "h5py": ["h5py.libs\\libaec-0f.so.0.1.7"],
        }
    )
    assert len(newer) == 2
    assert "ICU 74 where packaging/licenses/ICU-LICENSE.txt covers 73" in newer[0]
    assert "libaec 0.1.7 where packaging/licenses/LIBAEC-LICENSE.txt covers 0.1.4" in newer[1]


@needs_pyinstaller
def test_a_linux_wheel_with_another_icu_fails_the_linux_collection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = fake_dist(
        tmp_path / "site",
        "PySide6-Essentials",
        importlib.metadata.version("PySide6-Essentials"),
        licence_files={},
        other=["PySide6/Qt/lib/libicuuc.so.74"],
    )
    _replace_dists(monkeypatch, {"PySide6-Essentials": fake})
    repo = fake_repo(tmp_path / "repo")
    with pytest.raises(meta.ShipError, match="ICU 74 where"):
        licenses.collect(tmp_path / "linux", target="linux-x86_64", repo=repo)
    # the same wheel is no problem for a target whose bundle does not carry it
    licenses.collect(tmp_path / "mac", target="macos-arm64", repo=repo)


class FakeRpm:
    """``rpm -qf`` / ``rpm -qL`` answers from tables; records every call."""

    def __init__(self, owners: dict[str, str], texts: dict[str, list[str]]) -> None:
        self.owners, self.texts = owners, texts
        self.calls: list[list[str]] = []

    def __call__(self, args: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        self.calls.append(list(args))
        assert kwargs["timeout"] > 0
        assert kwargs["check"] is False
        if args[:2] == ["rpm", "-qf"]:
            assert args[2:4] == [
                "--queryformat",
                "%{NAME}\\t%{VERSION}-%{RELEASE}\\t%{LICENSE}\\t%{URL}\\n",
            ]
            # the owners are keyed by POSIX paths; a Windows host spells Path("/usr/...") with
            # backslashes, so compare in POSIX form
            line = self.owners.get(Path(args[4]).as_posix())
            if line is None:
                return subprocess.CompletedProcess(
                    args, 1, "", f"file {args[4]} is not owned by any package\n"
                )
            return subprocess.CompletedProcess(args, 0, line + "\n", "")
        assert args[:2] == ["rpm", "-qL"]
        return subprocess.CompletedProcess(
            args, 0, "".join(f"{p}\n" for p in self.texts[args[2]]), ""
        )


def test_linux_system_licenses_copies_each_package_licence(tmp_path: Path) -> None:
    """3.10's container libraries: each mapped to its RPM, its licence files copied once per
    package under ``linux-system/``, one notice block per package appended."""
    system = tmp_path / "usr" / "share" / "licenses"
    _write(system / "libxcb" / "COPYING", "X11 licence of libxcb\n")
    _write(system / "libxkbcommon" / "LICENSE", "MIT licence of libxkbcommon\n")
    _write(system / "dbus-libs" / "COPYING", "AFL-2.1 or GPL-2.0-or-later\n")
    _write(system / "dbus-libs" / "sub" / "COPYING", "a second COPYING\n")
    rpm = FakeRpm(
        owners={
            "/usr/lib64/libxcb-cursor.so.0": "xcb-util-cursor\t0.1.3-9.el8\tMIT\thttps://xcb.freedesktop.org",
            "/usr/lib64/libxcb-icccm.so.4": "xcb-util-wm\t0.4.1-12.el8\tMIT\t(none)",
            "/usr/lib64/libxkbcommon.so.0": "libxkbcommon\t0.9.1-1.el8\tMIT\thttps://xkbcommon.org",
            "/usr/lib64/libxkbcommon-x11.so.0": "libxkbcommon-x11\t0.9.1-1.el8\tMIT\thttps://xkbcommon.org",
            "/usr/lib64/libdbus-1.so.3": "dbus-libs\t1.12.8-26.el8\t(GPLv2+ or AFL) and GPLv2+\thttp://www.freedesktop.org/Software/dbus/",
        },
        texts={
            "xcb-util-cursor": [str(system / "libxcb" / "COPYING")],
            "xcb-util-wm": [str(system / "libxcb" / "COPYING")],
            "libxkbcommon": [str(system / "libxkbcommon" / "LICENSE")],
            "libxkbcommon-x11": [str(system / "libxkbcommon" / "LICENSE")],
            "dbus-libs": [
                str(system / "dbus-libs" / "COPYING"),
                str(system / "dbus-libs" / "sub" / "COPYING"),
            ],
        },
    )
    dest = tmp_path / "licenses"
    _write(dest / licenses.NOTICES_NAME, "TinyH5 x: third-party notices\n\nblock\n")
    libraries = [Path(p) for p in rpm.owners]
    components = licenses.linux_system_licenses(dest, libraries, run=rpm)
    assert [c.name.split(" (")[0] for c in components] == sorted(
        ["xcb-util-cursor", "xcb-util-wm", "libxkbcommon", "libxkbcommon-x11", "dbus-libs"]
    )
    by_name = {c.name.split(" (")[0]: c for c in components}
    assert (
        by_name["xcb-util-cursor"].name
        == "xcb-util-cursor (from the build system: libxcb-cursor.so.0)"
    )
    assert by_name["xcb-util-cursor"].files == ("linux-system/xcb-util-cursor/COPYING",)
    assert by_name["xcb-util-cursor"].version == "0.1.3-9.el8"
    assert by_name["xcb-util-wm"].source == "not stated in the package metadata"
    assert by_name["dbus-libs"].files == (
        "linux-system/dbus-libs/COPYING",
        "linux-system/dbus-libs/sub-COPYING",
    )
    assert (dest / "linux-system" / "dbus-libs" / "sub-COPYING").read_text() == "a second COPYING\n"
    assert sum(call[:2] == ["rpm", "-qL"] for call in rpm.calls) == 5  # once per package
    licenses.append_notices(dest, components)
    notices = (dest / licenses.NOTICES_NAME).read_text(encoding="utf-8")
    assert notices.startswith("TinyH5 x: third-party notices\n\nblock\n\n")
    for component in components:
        assert f"\n{component.name} {component.version}\n" in notices
        assert f"    {component.files[0]}\n" in notices


def test_a_committed_text_covers_a_package_without_licence_files(tmp_path: Path) -> None:
    """``rpm -qL`` lists nothing for libzstd: the text :func:`licenses.collect` copied from
    ``packaging/licenses/linux-system/libzstd/`` covers it; libxcb's own file is still copied."""
    system = tmp_path / "usr" / "share" / "licenses"
    _write(system / "libxcb" / "COPYING", "X11 licence of libxcb\n")
    dest = tmp_path / "licenses"
    _write(dest / licenses.NOTICES_NAME, "notices\n")
    _write(dest / licenses.SYSTEM_FOLDER / "libzstd" / "LICENSE", "BSD licence of zstd\n")
    _write(dest / licenses.SYSTEM_FOLDER / "libzstd" / ".DS_Store", "finder\n")
    rpm = FakeRpm(
        owners={
            "/usr/lib64/libzstd.so.1": "libzstd\t1.4.4-1.el8\tBSD\t(none)",
            "/usr/lib64/libxcb-cursor.so.0": "xcb-util-cursor\t0.1.3-9.el8\tMIT\t(none)",
        },
        texts={
            "libzstd": ["(contains no files)"],
            "xcb-util-cursor": [str(system / "libxcb" / "COPYING")],
        },
    )
    components = licenses.linux_system_licenses(dest, [Path(p) for p in rpm.owners], run=rpm)
    by_name = {c.name.split(" (")[0]: c for c in components}
    assert by_name["libzstd"].files == ("linux-system/libzstd/LICENSE",)
    assert by_name["libzstd"].name == "libzstd (from the build system: libzstd.so.1)"
    assert by_name["libzstd"].version == "1.4.4-1.el8"
    assert by_name["xcb-util-cursor"].files == ("linux-system/xcb-util-cursor/COPYING",)
    licenses.append_notices(dest, components)
    assert "    linux-system/libzstd/LICENSE\n" in (dest / licenses.NOTICES_NAME).read_text()


def test_linux_system_licenses_fails_closed(tmp_path: Path) -> None:
    dest = tmp_path / "licenses"
    _write(dest / licenses.NOTICES_NAME, "notices\n")
    rpm = FakeRpm(
        owners={"/usr/lib64/libzstd.so.1": "libzstd\t1.4.4-1.el8\tBSD\t(none)"},
        texts={"libzstd": ["(contains no files)"]},
    )
    with pytest.raises(meta.ShipError, match="not owned by any package"):
        licenses.linux_system_licenses(dest, [Path("/usr/local/lib/libfoo.so.1")], run=rpm)
    with pytest.raises(
        meta.ShipError, match=r"libzstd of libzstd\.so\.1 lists no licence file"
    ) as info:
        licenses.linux_system_licenses(dest, [Path("/usr/lib64/libzstd.so.1")], run=rpm)
    assert "packaging/licenses/linux-system/libzstd/" in str(info.value)
    assert "packaging/licenses/SOURCES.md" in str(info.value)
    with pytest.raises(meta.ShipError, match=r"holds no THIRD_PARTY_NOTICES\.txt"):
        licenses.append_notices(tmp_path / "elsewhere", [])
    missing = licenses.Component("x", "1", "MIT", ("linux-system/x/COPYING",), "none")
    with pytest.raises(meta.ShipError, match="not in"):
        licenses.append_notices(dest, [missing])


def test_every_package_without_a_licence_is_named_at_once(tmp_path: Path) -> None:
    """Two packages list no licence file and have no committed text: one error names both (a
    build in the container shows every text to commit, not one per run), and a package with
    its own licence file between them is no problem."""
    system = tmp_path / "usr" / "share" / "licenses"
    _write(system / "libxcb" / "COPYING", "X11 licence of libxcb\n")
    dest = tmp_path / "licenses"
    _write(dest / licenses.NOTICES_NAME, "notices\n")
    rpm = FakeRpm(
        owners={
            "/usr/lib64/libXau.so.6": "libXau\t1.0.9-3.el8\tMIT\t(none)",
            "/usr/lib64/libxcb-cursor.so.0": "xcb-util-cursor\t0.1.3-9.el8\tMIT\t(none)",
            "/usr/lib64/libzstd.so.1": "libzstd\t1.4.4-1.el8\tBSD\t(none)",
        },
        texts={
            "libXau": ["(contains no files)"],
            "xcb-util-cursor": [str(system / "libxcb" / "COPYING")],
            "libzstd": ["(contains no files)"],
        },
    )
    with pytest.raises(meta.ShipError) as info:
        licenses.linux_system_licenses(dest, [Path(p) for p in rpm.owners], run=rpm)
    text = str(info.value)
    assert "the package libXau of libXau.so.6 lists no licence file" in text
    assert "the package libzstd of libzstd.so.1 lists no licence file" in text
    assert "packaging/licenses/linux-system/libXau/<file>" in text
    assert "packaging/licenses/linux-system/libzstd/<file>" in text
    assert "xcb-util-cursor" not in text
    assert sum(call[:2] == ["rpm", "-qL"] for call in rpm.calls) == 3  # every package checked
