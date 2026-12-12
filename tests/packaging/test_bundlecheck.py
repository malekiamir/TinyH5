"""``ship.bundlecheck`` and ``scripts/check_bundle.py`` on fake bundle trees (contract 4.6.4, 8.1).

A fake tree per target holds one file for every ``REQUIRED`` pattern (synthetic binaries for the
executable, the Python library and the platform plugin) and passes; each missing ``REQUIRED``
pattern, each ``FORBIDDEN`` match, a floor offender, a size over the limit and a wrong dist-info
version then give exactly one problem each.
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest
from ship import bundlecheck, meta, rules

from tests.packaging.test_binfloor import elf, macho, pe

VERSION = "1.2.3"
CHECK_BUNDLE = meta.REPO_ROOT / "scripts" / "check_bundle.py"
CONCRETE = {
    "tinyh5-*.dist-info/METADATA": "tinyh5-{version}.dist-info/METADATA",
    "libpython3.*.dylib": "libpython3.12.dylib",
    "libpython3.*.so*": "libpython3.12.so.1.0",
    "python3[0-9]*.dll": "python312.dll",
}
FORBIDDEN_EXAMPLES = {
    "PySide6/Qt/translations": "PySide6/Qt/translations/qt_de.qm",
    "PySide6/translations": "PySide6/translations/qt_de.qm",
    "tests": "tests/test_app.py",
    "fixtures": "fixtures/manifest.json",
    "scripts": "scripts/make_fixtures.py",
    "**/QtNetwork.abi3.so": "PySide6/QtNetwork.abi3.so",
    "**/QtNetwork.pyd": "PySide6/QtNetwork.pyd",
    "**/QtQml*": "PySide6/Qt/lib/QtQml.framework/Versions/A/QtQml",
    "**/*Qt6Qml*": "PySide6/Qt/lib/libQt6Qml.so.6",
    "**/*pyside6qml*": "PySide6/libpyside6qml.abi3.so.6.9",
    "PySide6/opengl32sw.dll": "PySide6/opengl32sw.dll",
    "**/*.h5": "tinyh5/resources/extra.h5",
    "**/direct_url.json": "tinyh5-{version}.dist-info/direct_url.json",
    "**/.DS_Store": "tinyh5/resources/.DS_Store",
    "libglib-2.0.so.0": "libglib-2.0.so.0",
    "libgobject-2.0.so.0": "libgobject-2.0.so.0",
    "libgio-2.0.so.0": "libgio-2.0.so.0",
    "libgmodule-2.0.so.0": "libgmodule-2.0.so.0",
    "libgthread-2.0.so.0": "libgthread-2.0.so.0",
}
LIBC = "libc.so.6"


def concrete(pattern: str, version: str = VERSION) -> str:
    """A file name a ``REQUIRED`` pattern matches."""
    if any(char in pattern for char in "*?["):
        return CONCRETE[pattern].format(version=version)
    return pattern


def _binary(target: str, rel: str) -> bytes | None:
    """Synthetic contents for the executable, the Python library and the platform plugins."""
    system = meta.target_os(target)
    if not (rel.startswith(("libpython", "python3")) or "/platforms/" in rel or rel == "exe"):
        return None
    if system == "macos":
        return macho(meta.target_arch(target), (12, 0, 0))
    if system == "linux":
        return elf(needed=[LIBC], versions={LIBC: ["GLIBC_2.17"]})
    return pe(0x8664)


def _write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def meipass(root: Path, target: str, rel: str) -> Path:
    """Where a ``_MEIPASS``-relative file lives in a fake bundle (macOS: data in Resources)."""
    if meta.target_os(target) == "macos":
        data = rel.startswith(("tinyh5", "licenses"))
        return root / "Contents" / ("Resources" if data else "Frameworks") / rel
    return root / "_internal" / rel


def make_bundle(parent: Path, target: str, version: str = VERSION) -> Path:
    """A fake one-folder bundle of ``target`` that passes the check."""
    if meta.target_os(target) == "macos":
        root = parent / "TinyH5.app"
        exe = root / "Contents" / "MacOS" / "TinyH5"
        _write(root / "Contents" / "Resources" / "TinyH5.icns", b"icns")
        _write(root / "Contents" / "Info.plist", b"<plist/>")
    else:
        root = parent / "TinyH5"
        exe = root / ("TinyH5.exe" if meta.target_os(target) == "windows" else "TinyH5")
    _write(exe, _binary(target, "exe") or b"")
    for pattern in rules.REQUIRED[target]:
        rel = concrete(pattern, version)
        if rel.endswith("METADATA"):
            data = f"Metadata-Version: 2.4\nName: tinyh5\nVersion: {version}\n\nText\n".encode()
        else:
            data = _binary(target, rel) or f"contents of {rel}\n".encode()
        _write(meipass(root, target, rel), data)
    _write(meipass(root, target, "base_library.zip"), b"PK\x03\x04" + bytes(4000))
    return root


@contextlib.contextmanager
def added(path: Path, data: bytes = b"x") -> Iterator[None]:
    """Create ``path`` (and its missing folders) for the block, then remove what was created."""
    first_new = path
    while not first_new.parent.exists():
        first_new = first_new.parent
    _write(path, data)
    try:
        yield
    finally:
        if first_new.is_dir():
            shutil.rmtree(first_new)
        else:
            first_new.unlink()


@pytest.fixture(params=meta.TARGETS)
def target(request: pytest.FixtureRequest) -> str:
    value: str = request.param
    return value


def test_fake_bundle_passes(tmp_path: Path, target: str) -> None:
    root = make_bundle(tmp_path / "Apps Ü", target)  # a space and a non-ASCII letter
    report = bundlecheck.check(root, target, version=VERSION)
    assert report.problems == []
    assert report.ok
    assert report.target == target
    assert report.version == VERSION
    assert report.installer is None
    assert report.installer_bytes is None
    assert report.floor.binaries >= 3
    assert report.floor.offenders == []
    assert report.files >= len(rules.REQUIRED[target])
    sizes = [size for _name, size in report.components]
    assert sizes == sorted(sizes, reverse=True)
    assert len(report.components) <= bundlecheck.COMPONENTS_LISTED
    total = sum(path.stat().st_size for path in root.rglob("*") if path.is_file())
    assert report.bundle_bytes == total


def test_each_missing_required_pattern_is_one_problem(tmp_path: Path, target: str) -> None:
    root = make_bundle(tmp_path / "tree", target)
    aside = tmp_path / "aside"
    aside.mkdir()
    for pattern in rules.REQUIRED[target]:
        path = meipass(root, target, concrete(pattern))
        moved = aside / path.name
        path.rename(moved)
        try:
            report = bundlecheck.check(root, target, version=VERSION)
        finally:
            moved.rename(path)
        assert report.problems == [f"missing: nothing matches {pattern}"], pattern


def test_each_forbidden_pattern_is_one_problem(tmp_path: Path, target: str) -> None:
    assert set(FORBIDDEN_EXAMPLES) == set(rules.FORBIDDEN)
    root = make_bundle(tmp_path, target)
    for pattern, example in FORBIDDEN_EXAMPLES.items():
        rel = example.format(version=VERSION)
        with added(meipass(root, target, rel)):
            report = bundlecheck.check(root, target, version=VERSION)
        assert len(report.problems) == 1, (pattern, report.problems)
        assert report.problems[0].startswith(f"forbidden: {pattern} matches "), report.problems
        assert rel in report.problems[0] or rel.split("/")[0] in report.problems[0]
    # The sample file is allowed although **/*.h5 matches it.
    assert bundlecheck.check(root, target, version=VERSION).ok


def test_forbidden_problem_names_at_most_three_paths(tmp_path: Path) -> None:
    root = make_bundle(tmp_path, "linux-x86_64")
    for name in ("a", "b", "c", "d", "e"):
        _write(root / "_internal" / "tinyh5" / f"{name}.h5", b"x")
    report = bundlecheck.check(root, "linux-x86_64", version=VERSION)
    assert report.problems == [
        "forbidden: **/*.h5 matches tinyh5/a.h5, tinyh5/b.h5, tinyh5/c.h5 and 2 more"
    ]


def test_floor_offender_is_one_problem(tmp_path: Path, target: str) -> None:
    root = make_bundle(tmp_path, target)
    system = meta.target_os(target)
    if system == "macos":
        bad = macho(meta.target_arch(target), (14, 0, 0))
    elif system == "linux":
        bad = elf(needed=[LIBC], versions={LIBC: ["GLIBC_2.34"]})
    else:
        bad = pe(0xAA64)
    with added(meipass(root, target, "numpy/_core/_simd.bin"), bad):
        report = bundlecheck.check(root, target, version=VERSION)
    assert len(report.problems) == 1
    assert report.problems[0].startswith("floor: ")
    assert "_simd.bin" in report.problems[0]
    assert report.floor.offenders == [report.problems[0].removeprefix("floor: ")]


def test_sizes_over_the_limits(
    tmp_path: Path, target: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = make_bundle(tmp_path / "tree", target)
    installer = tmp_path / meta.artifact_name(target, VERSION)
    installer.write_bytes(bytes(100))
    monkeypatch.setitem(rules.SIZE_LIMITS, target, (1, 10**12))
    report = bundlecheck.check(root, target, version=VERSION, installer=installer)
    assert len(report.problems) == 1
    assert report.problems[0].startswith("size: the bundle has ")
    monkeypatch.setitem(rules.SIZE_LIMITS, target, (10**12, 99))
    report = bundlecheck.check(root, target, version=VERSION, installer=installer)
    assert report.problems == [
        f"size: the installer {installer.name} has 100 bytes, above the {target} limit of 99 bytes"
    ]
    assert report.installer == installer.name
    assert report.installer_bytes == 100
    monkeypatch.setitem(rules.SIZE_LIMITS, target, (10**12, 100))
    assert bundlecheck.check(root, target, version=VERSION, installer=installer).ok
    with pytest.raises(meta.ShipError, match="does not exist"):
        bundlecheck.check(root, target, version=VERSION, installer=tmp_path / "missing.dmg")


def test_wrong_dist_info_version_is_one_problem(tmp_path: Path, target: str) -> None:
    root = make_bundle(tmp_path, target)
    report = bundlecheck.check(root, target, version="9.9.9")
    assert report.problems == [
        f"version: tinyh5-{VERSION}.dist-info records version {VERSION}, but the release is 9.9.9"
    ]
    metadata = meipass(root, target, f"tinyh5-{VERSION}.dist-info/METADATA")
    metadata.write_text("Metadata-Version: 2.4\nName: tinyh5\nVersion: 1.2.4\n\n")
    report = bundlecheck.check(root, target, version=VERSION)
    assert report.problems == [
        f"version: tinyh5-{VERSION}.dist-info records version 1.2.4, but the release is {VERSION}"
    ]


def test_json_report(tmp_path: Path, target: str) -> None:
    root = make_bundle(tmp_path, target)
    report = bundlecheck.check(
        root,
        target,
        version=VERSION,
        tools={"python": "3.12.11", "pyinstaller": "6.22.3"},
        pruned=["libpcre.so.1", "libblkid.so.1"],
    )
    data = json.loads(json.dumps(report.to_json()))
    assert set(data) == {
        "schema",
        "target",
        "version",
        "ok",
        "problems",
        "bundle_bytes",
        "installer",
        "installer_bytes",
        "files",
        "components",
        "floor",
        "tools",
        "pruned",
        "top_level_libs",
    }
    assert data["schema"] == bundlecheck.REPORT_SCHEMA == 1
    assert data["target"] == target
    assert data["ok"] is True
    assert data["tools"] == {"pyinstaller": "6.22.3", "python": "3.12.11"}
    assert data["pruned"] == ["libblkid.so.1", "libpcre.so.1"]
    assert all(isinstance(name, str) and isinstance(size, int) for name, size in data["components"])
    assert set(data["floor"]) == {
        "binaries",
        "per_arch",
        "macos_max",
        "glibc_max",
        "glibcxx_max",
        "cxxabi_max",
        "offenders",
    }
    system = meta.target_os(target)
    assert (data["floor"]["macos_max"] == [12, 0, 0]) is (system == "macos")
    assert (data["floor"]["glibc_max"] == [2, 17]) is (system == "linux")
    if system == "linux":
        assert "libpython3.12.so.1.0" in data["top_level_libs"]
    else:
        assert data["top_level_libs"] == []


def test_appdir_layout(tmp_path: Path) -> None:
    tree = make_bundle(tmp_path / "build", "linux-x86_64")
    appdir = tmp_path / "TinyH5.AppDir"
    (appdir / "usr" / "lib").mkdir(parents=True)
    tree.rename(appdir / "usr" / "lib" / "tinyh5")
    assert bundlecheck.check(appdir, "linux-x86_64", version=VERSION).ok


@pytest.mark.skipif(sys.platform == "win32", reason="needs symbolic links")
def test_macos_frameworks_links_into_resources(tmp_path: Path) -> None:
    root = make_bundle(tmp_path, "macos-arm64")
    frameworks = root / "Contents" / "Frameworks"
    os.symlink("../Resources/tinyh5", frameworks / "tinyh5")
    os.symlink("../Resources/licenses", frameworks / "licenses")
    os.symlink("../Resources/missing.txt", frameworks / "broken")
    report = bundlecheck.check(root, "macos-arm64", version=VERSION)
    assert report.ok
    sizes = dict(report.components)
    resources = root / "Contents" / "Resources" / "tinyh5"
    assert sizes["tinyh5"] == sum(p.stat().st_size for p in resources.rglob("*") if p.is_file())
    # A forbidden file reached through a link is found once, under its _MEIPASS path.
    with added(root / "Contents" / "Resources" / "tinyh5" / ".DS_Store"):
        report = bundlecheck.check(root, "macos-arm64", version=VERSION)
    assert report.problems == ["forbidden: **/.DS_Store matches tinyh5/.DS_Store"]


def test_not_a_bundle(tmp_path: Path) -> None:
    with pytest.raises(meta.ShipError, match="does not exist"):
        bundlecheck.check(tmp_path / "nothing", "linux-x86_64", version=VERSION)
    with pytest.raises(meta.ShipError, match="no Contents/Frameworks"):
        bundlecheck.check(tmp_path, "macos-arm64", version=VERSION)
    with pytest.raises(meta.ShipError, match="no _internal folder"):
        bundlecheck.check(tmp_path, "windows-x64", version=VERSION)
    with pytest.raises(meta.ShipError, match="unknown target"):
        bundlecheck.check(tmp_path, "windows-arm64", version=VERSION)


def _run_cli(*args: str | Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-I", str(CHECK_BUNDLE), *map(str, args)],
        capture_output=True,
        text=True,
        encoding="utf-8",  # check_bundle.py writes UTF-8 whatever the code page (meta.utf8_output)
        timeout=120,
        check=False,
    )


def test_check_bundle_cli(tmp_path: Path) -> None:
    version = meta.project_version()
    target = "linux-x86_64"
    root = make_bundle(tmp_path / "Builds Ü", target, version)
    out = tmp_path / "reports" / "bundle-linux-x86_64.json"
    done = _run_cli("--target", target, "--json", out, root)
    assert done.returncode == 0, done.stdout + done.stderr
    assert f"check_bundle: {target} bundle {version} passes" in done.stdout
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["ok"] is True
    assert data["version"] == version
    assert not out.with_name(out.name + ".tmp").exists()

    _write(root / "_internal" / "tests" / "test_x.py", b"")
    done = _run_cli("--target", target, "--json", out, root)
    assert done.returncode == 1
    assert "problem: forbidden: tests matches tests" in done.stdout
    assert json.loads(out.read_text(encoding="utf-8"))["ok"] is False

    done = _run_cli("--target", "macos-arm64", root)
    assert done.returncode == 1
    assert "no Contents/Frameworks" in done.stderr

    done = _run_cli(root)
    assert done.returncode == 2
    done = _run_cli("--target", "solaris", root)
    assert done.returncode == 2
    help_text = _run_cli("--help")
    assert help_text.returncode == 0
    for flag in ("--target", "--installer", "--json", "BUNDLE"):
        assert flag in help_text.stdout
