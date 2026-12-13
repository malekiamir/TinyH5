"""Gate 1 (c): the floor scan on real environments and the bundle check on forbidden folders.

Milestone 6 contract section 9, gate duties after wave 1, (c):

* ``ship.binfloor.scan`` on the repository ``.venv`` site-packages and on the uv-managed CPython
  behind it: NumPy's 19 binaries at macOS 14.0 are the offenders above the 12.0 floor [FL1], and
  the interpreter is at most 11.0. Every Mach-O file the scan reads is cross-checked against an
  independent reader (macholib, PyInstaller's own dependency) so a parser slip cannot hide an
  offender, and symbolic links are never counted twice.
* ``ship.bundlecheck.check`` (and ``scripts/check_bundle.py`` under ``python -I``) rejects a fake
  bundle tree containing ``PySide6/Qt/translations`` or a ``tests/`` folder, for every target and
  layout (macOS ``Contents/Resources`` plus its ``Frameworks`` link, the onedir ``_internal``
  folder, a Linux AppDir), while the same tree without them passes.

The real-environment half needs macOS (the repository ``.venv`` there is the one [FL1] measured)
and skips with its reason elsewhere; the fake-tree half runs on every OS.
"""

from __future__ import annotations

import json
import mmap
import os
import platform
import struct
import subprocess
import sys
import sysconfig
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from ship import binfloor, bundlecheck, meta, rules

REPO = Path(__file__).resolve().parents[2]
VENV = REPO / ".venv"
CHECK_BUNDLE = REPO / "scripts" / "check_bundle.py"

#: [FL1]: the repository ``.venv`` (plain ``uv sync`` on macOS 26) holds NumPy's
#: ``macosx_14_0_arm64`` wheel with 19 binaries at 14.0; uv's CPython 3.12.11 has 9, all <= 11.0.
NUMPY_BINARIES_ARM64 = 19
NUMPY_MINOS = (14, 0, 0)
CPYTHON_MAX = (11, 0, 0)
CPYTHON_BINARIES_3_12_11 = 9
FLOOR = (12, 0, 0)

_MACHO_HEADS = frozenset(
    {
        b"\xca\xfe\xba\xbe",
        b"\xca\xfe\xba\xbf",
        b"\xfe\xed\xfa\xce",
        b"\xfe\xed\xfa\xcf",
        b"\xce\xfa\xed\xfe",
        b"\xcf\xfa\xed\xfe",
    }
)
#: macholib's CPU type names -> binfloor's arch names.
_ARCH = {"ARM64": "arm64", "x86_64": "x86_64", "i386": "i386", "ARM": "arm"}

on_macos = pytest.mark.skipif(
    sys.platform != "darwin",
    reason="the repository .venv measured by [FL1] is the macOS one (NumPy macosx_14_0 wheel)",
)


# ---------------------------------------------------------------------------------------------
# independent readers
# ---------------------------------------------------------------------------------------------
def _host_target() -> str:
    return "macos-arm64" if platform.machine() == "arm64" else "macos-x86_64"


def _site_packages() -> Path:
    """The repository ``.venv``'s site-packages (not the running interpreter's: rule of (c))."""
    found = sorted(VENV.glob("lib/python3.*/site-packages"))
    if not found:
        pytest.skip(f"no repository .venv site-packages under {VENV}")
    return found[0]


def _pyvenv_cfg() -> dict[str, str]:
    cfg = VENV / "pyvenv.cfg"
    if not cfg.is_file():
        pytest.skip(f"{cfg} is missing")
    out: dict[str, str] = {}
    for line in cfg.read_text(encoding="utf-8").splitlines():
        key, sep, value = line.partition("=")
        if sep:
            out[key.strip()] = value.strip()
    return out


def _uv_cpython() -> Path:
    """The uv-managed CPython the repository ``.venv`` was made from (``pyvenv.cfg`` ``home``)."""
    cfg = _pyvenv_cfg()
    if "uv" not in cfg or "home" not in cfg:
        pytest.skip(f"the repository .venv was not made by uv: {cfg}")
    base = Path(cfg["home"]).parent
    if not base.is_dir() or "uv" not in base.parts:
        pytest.skip(f"{base} is not a uv-managed CPython folder")
    return base


def _regular_files(root: Path) -> Iterator[tuple[str, Path]]:
    """``(relative POSIX path, path)`` of every regular file under ``root``; links skipped."""
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames.sort()
        for name in sorted(filenames):
            path = Path(dirpath, name)
            if path.is_symlink() or not path.is_file():
                continue
            yield path.relative_to(root).as_posix(), path


def _head(path: Path, size: int = 4) -> bytes:
    with path.open("rb") as handle:
        return handle.read(size)


def _is_pe(path: Path) -> bool:
    with path.open("rb") as handle:
        data = handle.read(4096)
    if len(data) < 64 or data[:2] != b"MZ":
        return False
    (pe,) = struct.unpack_from("<I", data, 0x3C)
    if pe + 4 > len(data):
        with path.open("rb") as handle:
            handle.seek(pe)
            return handle.read(4) == b"PE\0\0"
    return data[pe : pe + 4] == b"PE\0\0"


def _unpack(packed: int) -> tuple[int, int, int]:
    return (packed >> 16, (packed >> 8) & 0xFF, packed & 0xFF)


@dataclass(frozen=True)
class Inventory:
    """What the independent readers found under one root."""

    #: Mach-O file -> sorted ``(arch, minos)`` of its slices, per macholib.
    macho: dict[str, list[tuple[str, tuple[int, int, int] | None]]]
    #: PE files (``MZ`` + ``PE\\0\\0``).
    pe: set[str]
    #: Symbolic links to Mach-O files (never scanned).
    links: set[str]


def _macholib_slices(path: Path) -> list[tuple[str, tuple[int, int, int] | None]]:
    machos = pytest.importorskip("macholib.MachO", reason="macholib (PyInstaller's) is missing")
    mach_o = pytest.importorskip("macholib.mach_o", reason="macholib (PyInstaller's) is missing")
    parsed: Any = machos.MachO(str(path))
    out: list[tuple[str, tuple[int, int, int] | None]] = []
    for header in parsed.headers:
        cputype = int(header.header.cputype) & 0xFFFFFFFF
        name = mach_o.CPU_TYPE_NAMES.get(cputype, hex(cputype))
        minos: tuple[int, int, int] | None = None
        for load, command, _data in header.commands:
            found: tuple[int, int, int] | None = None
            if load.cmd == mach_o.LC_BUILD_VERSION:
                found = _unpack(int(command.minos))
            elif load.cmd == mach_o.LC_VERSION_MIN_MACOSX:
                found = _unpack(int(command.version))
            if found is not None and (minos is None or found > minos):
                minos = found
        out.append((_ARCH.get(name, name), minos))
    return sorted(out, key=repr)


def _inventory(root: Path) -> Inventory:
    macho: dict[str, list[tuple[str, tuple[int, int, int] | None]]] = {}
    pe: set[str] = set()
    for rel, path in _regular_files(root):
        head = _head(path)
        if head in _MACHO_HEADS:
            slices = _macholib_slices(path)
            if slices:
                macho[rel] = slices
        elif head[:2] == b"MZ" and _is_pe(path):
            pe.add(rel)
    links: set[str] = set()
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        for name in [*dirnames, *filenames]:
            path = Path(dirpath, name)
            if path.is_symlink() and path.is_file() and _head(path) in _MACHO_HEADS:
                links.add(path.relative_to(root).as_posix())
    return Inventory(macho, pe, links)


def _offender_paths(report: binfloor.FloorReport, needle: str) -> dict[str, str]:
    """Offender path -> message, for offenders whose message holds ``needle``."""
    out: dict[str, str] = {}
    for line in report.offenders:
        rel, _, reasons = line.partition(": ")
        if needle in reasons:
            out[rel] = reasons
    return out


def _numpy_wheel_tags(site: Path) -> list[str]:
    infos = sorted(site.glob("numpy-*.dist-info/WHEEL"))
    if not infos:
        pytest.skip(f"NumPy is not installed in {site}")
    return [
        line.partition(":")[2].strip()
        for line in infos[0].read_text(encoding="utf-8").splitlines()
        if line.startswith("Tag:")
    ]


@pytest.fixture(scope="module")
def venv_scan() -> tuple[Path, binfloor.FloorReport]:
    if platform.system() != "Darwin":
        pytest.skip("macOS only")
    site = _site_packages()
    return site, binfloor.scan(site, _host_target())


@pytest.fixture(scope="module")
def venv_inventory() -> Inventory:
    if platform.system() != "Darwin":
        pytest.skip("macOS only")
    return _inventory(_site_packages())


# ---------------------------------------------------------------------------------------------
# (c) part 1: the repository .venv and the uv-managed CPython
# ---------------------------------------------------------------------------------------------
@on_macos
def test_numpy_binaries_are_exactly_the_minos_offenders(
    venv_scan: tuple[Path, binfloor.FloorReport], venv_inventory: Inventory
) -> None:
    site, report = venv_scan
    target = _host_target()
    arch = meta.target_arch(target)
    tags = _numpy_wheel_tags(site)
    wanted_tag = f"macosx_14_0_{arch}"
    if not any(tag.endswith(wanted_tag) for tag in tags):
        pytest.skip(f"NumPy's wheel is {tags}, not the {wanted_tag} wheel [FL1] measured")
    numpy_files = {rel for rel in venv_inventory.macho if rel.startswith("numpy/")}
    # macholib agrees that every NumPy binary is at 14.0 (the independent half of the claim)
    assert numpy_files
    for rel in numpy_files:
        assert {m for _a, m in venv_inventory.macho[rel]} == {NUMPY_MINOS}, rel
    if arch == "arm64":
        assert len(numpy_files) == NUMPY_BINARIES_ARM64, sorted(numpy_files)
    minos = _offender_paths(report, "minos")
    # the floor offenders are NumPy's binaries, all of them and nothing else
    assert set(minos) == numpy_files, sorted(set(minos) ^ numpy_files)
    for rel, reasons in minos.items():
        assert f"{arch} minos 14.0.0 is above macOS {meta.MACOS_MIN}" in reasons, (rel, reasons)
    assert report.macos_max == NUMPY_MINOS
    numpy_only = binfloor.scan(site / "numpy", target)
    assert numpy_only.binaries == len(numpy_files)
    assert numpy_only.macos_max == NUMPY_MINOS
    assert len(numpy_only.offenders) == len(numpy_files)
    assert numpy_only.per_arch == {arch: len(numpy_files)}


@on_macos
def test_venv_scan_agrees_with_an_independent_macho_reader(
    venv_scan: tuple[Path, binfloor.FloorReport], venv_inventory: Inventory
) -> None:
    """Every Mach-O file of site-packages: binfloor's slices equal macholib's; files with a slice
    of another architecture or above the floor are offenders; links are never counted."""
    site, report = venv_scan
    target = _host_target()
    arch = meta.target_arch(target)
    mismatched: list[str] = []
    for rel, expected in venv_inventory.macho.items():
        with (
            (site / rel).open("rb") as handle,
            mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as data,
        ):
            got = sorted(((s.arch, s.minos) for s in binfloor.macho_slices(data)), key=repr)
        if got != expected:
            mismatched.append(f"{rel}: binfloor {got} != macholib {expected}")
    assert not mismatched, mismatched[:10]
    # binaries counts files: every regular Mach-O and PE file once, never a link to one
    assert report.binaries == len(venv_inventory.macho) + len(venv_inventory.pe)
    offenders = {line.partition(": ")[0] for line in report.offenders}
    should_offend = {
        rel
        for rel, slices in venv_inventory.macho.items()
        if any(a != arch or (m is not None and m > FLOOR) for a, m in slices)
    } | venv_inventory.pe
    assert offenders == should_offend, sorted(offenders ^ should_offend)[:20]
    assert not offenders & venv_inventory.links
    wrong_arch = _offender_paths(report, f"slice in a {target} bundle")
    for rel, slices in venv_inventory.macho.items():
        if any(a != arch for a, _m in slices):
            assert rel in wrong_arch, rel
    slices_per_arch: dict[str, int] = {}
    for slices in venv_inventory.macho.values():
        for a, _m in slices:
            slices_per_arch[a] = slices_per_arch.get(a, 0) + 1
    for a, count in slices_per_arch.items():
        assert report.per_arch.get(a, 0) >= count, (a, report.per_arch)


@on_macos
def test_uv_cpython_is_at_most_macos_11() -> None:
    base = _uv_cpython()
    target = _host_target()
    report = binfloor.scan(base, target)
    inventory = _inventory(base)
    assert inventory.macho, f"no Mach-O file under {base}"
    assert report.macos_max is not None
    assert report.macos_max <= CPYTHON_MAX, report.macos_max
    for rel, slices in inventory.macho.items():
        for a, minos in slices:
            assert a == meta.target_arch(target), (rel, a)
            assert minos is not None, rel
            assert minos <= CPYTHON_MAX, (rel, minos)
    names = set(inventory.macho)
    assert "bin/python3.12" in names or any(n.startswith("bin/python3") for n in names), names
    assert any(n.startswith("lib/libpython3") for n in names), names
    if _pyvenv_cfg().get("version_info") == "3.12.11" and target == "macos-arm64":
        assert len(inventory.macho) == CPYTHON_BINARIES_3_12_11, sorted(inventory.macho)
    # no Mach-O file of the interpreter offends; only pip's Windows launchers (never bundled)
    for line in report.offenders:
        rel, _, reasons = line.partition(": ")
        assert rel in inventory.pe, line
        assert reasons == f"PE binary in a {target} bundle", line
        assert "/site-packages/" in f"/{rel}", line
    # symbolic links (bin/python3 -> python3.12) are not scanned twice
    assert report.binaries == len(inventory.macho) + len(inventory.pe)


@on_macos
@pytest.mark.parametrize("target", [t for t in meta.TARGETS if t != _host_target()])
def test_numpy_tree_offends_every_other_target(target: str) -> None:
    """The same 19 files scanned for another target: each is an offender for the right reason."""
    site = _site_packages()
    if not (site / "numpy").is_dir():
        pytest.skip("NumPy is not installed in the repository .venv")
    host = meta.target_arch(_host_target())
    report = binfloor.scan(site / "numpy", target)
    count = sum(1 for _rel, path in _regular_files(site / "numpy") if _head(path) in _MACHO_HEADS)
    assert report.binaries == count
    assert len(report.offenders) == count
    expected = (
        f"{host} slice in a {target} bundle"
        if meta.target_os(target) == "macos"
        else f"Mach-O binary in a {target} bundle"
    )
    for line in report.offenders:
        assert expected in line, line
    assert report.glibc_max is None
    assert report.glibcxx_max is None


# ---------------------------------------------------------------------------------------------
# (c) part 2: fake bundle trees with forbidden folders
# ---------------------------------------------------------------------------------------------
def _macho(arch: str) -> bytes:
    """A thin 64-bit Mach-O dylib of ``arch`` with ``LC_BUILD_VERSION`` minos 12.0."""
    cputype = {"arm64": 0x0100000C, "x86_64": 0x01000007}[arch]
    header = struct.pack("<IiiIIIII", 0xFEEDFACF, cputype, 0, 6, 1, 24, 0, 0)
    build = struct.pack("<IIIIII", 0x32, 24, 1, 12 << 16, 14 << 16, 0)
    return header + build


def _elf() -> bytes:
    """A minimal x86-64 ELF64 shared object without sections (needs no symbol version)."""
    ident = b"\x7fELF" + bytes([2, 1, 1, 0]) + bytes(8)
    return ident + struct.pack("<HHIQQQIHHHHHH", 3, 62, 1, 0, 0, 0, 0, 64, 56, 0, 64, 0, 0)


def _pe() -> bytes:
    """A minimal x64 PE image header."""
    dos = bytearray(64)
    dos[:2] = b"MZ"
    struct.pack_into("<I", dos, 0x3C, 64)
    return bytes(dos) + b"PE\0\0" + struct.pack("<H", 0x8664) + bytes(18)


def _binary(target: str) -> bytes:
    system = meta.target_os(target)
    if system == "macos":
        return _macho(meta.target_arch(target))
    return _elf() if system == "linux" else _pe()


def _materialize(pattern: str, version: str) -> str:
    """A concrete ``_MEIPASS`` path the ``REQUIRED`` glob ``pattern`` matches."""
    if pattern == "tinyh5-*.dist-info/METADATA":
        rel = f"tinyh5-{version}.dist-info/METADATA"
    else:
        rel = pattern.replace("**/", "").replace("[0-9]", "2").replace("*", "12").replace("?", "x")
    assert rules.pattern_matches(pattern, rel), (pattern, rel)
    return rel


@dataclass(frozen=True)
class Layout:
    """One fake bundle: its target, root and ``_MEIPASS`` folder (and macOS ``Resources``)."""

    name: str
    target: str
    root: Path
    meipass: Path
    resources: Path | None


def _write(path: Path, data: bytes = b"") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def _make_bundle(base: Path, name: str) -> Layout:
    """A tree that passes ``bundlecheck.check`` for its target (asserted by the tests)."""
    target = {
        "macos-arm64": "macos-arm64",
        "macos-x86_64": "macos-x86_64",
        "windows-x64": "windows-x64",
        "linux-onedir": "linux-x86_64",
        "linux-appdir": "linux-x86_64",
    }[name]
    version = meta.project_version()
    folder = base / "Apps Ü" / name  # a space and a non-ASCII letter, as the CI smoke uses
    resources: Path | None = None
    if meta.target_os(target) == "macos":
        root = folder / "TinyH5.app"
        meipass = root / "Contents" / "Frameworks"
        resources = root / "Contents" / "Resources"
        _write(root / "Contents" / "MacOS" / "TinyH5", _binary(target))
        _write(resources / "TinyH5.icns", b"icns")
    elif name == "linux-appdir":
        root = folder / "TinyH5.AppDir"
        meipass = root / "usr" / "lib" / "tinyh5" / "_internal"
        _write(root / "usr" / "lib" / "tinyh5" / "TinyH5", _binary(target))
        _write(root / "AppRun", b"#!/bin/sh\n")
        _write(root / "org.tinyh5.TinyH5.desktop", b"[Desktop Entry]\n")
    else:
        root = folder / "TinyH5"
        meipass = root / "_internal"
        exe = "TinyH5.exe" if meta.target_os(target) == "windows" else "TinyH5"
        _write(root / exe, _binary(target))
    for pattern in rules.REQUIRED[target]:
        rel = _materialize(pattern, version)
        data = b""
        if rel.startswith(("libpython", "python3")) or "/platforms/" in rel:
            data = _binary(target)
        elif rel.endswith("METADATA"):
            data = f"Metadata-Version: 2.4\nName: tinyh5\nVersion: {version}\n\n".encode()
        _write(meipass / rel, data)
    return Layout(name, target, root, meipass, resources)


LAYOUTS = ("macos-arm64", "macos-x86_64", "windows-x64", "linux-onedir", "linux-appdir")


def _translation_names() -> list[str]:
    """Real ``.qm`` names from the installed PySide6 when present (else a fixed few)."""
    site = Path(sysconfig.get_paths()["purelib"])
    for folder in (site / "PySide6" / "Qt" / "translations", site / "PySide6" / "translations"):
        if folder.is_dir():
            names = sorted(p.name for p in folder.glob("*.qm"))[:25]
            if names:
                return names
    return ["qtbase_de.qm", "qt_fr.qm", "qt_help_ja.qm"]


def _translations(layout: Layout, rel: str = "PySide6/Qt/translations") -> None:
    for name in _translation_names():
        _write(layout.meipass / rel / name, b"<qm>")


def _translations_empty(layout: Layout) -> None:
    (layout.meipass / "PySide6" / "Qt" / "translations").mkdir(parents=True)


def _translations_windows(layout: Layout) -> None:
    _translations(layout, "PySide6/translations")


def _tests_folder(layout: Layout) -> None:
    _write(layout.meipass / "tests" / "conftest.py", b"# test helpers\n")
    _write(layout.meipass / "tests" / "ui" / "test_app_main.py", b"def test(): pass\n")


def _tests_empty(layout: Layout) -> None:
    (layout.meipass / "tests").mkdir()


Mutation = Callable[[Layout], None]
#: name -> (mutation, the FORBIDDEN pattern that must be named)
MUTATIONS: dict[str, tuple[Mutation, str]] = {
    "translations": (_translations, "PySide6/Qt/translations"),
    "empty-translations-folder": (_translations_empty, "PySide6/Qt/translations"),
    "windows-translations": (_translations_windows, "PySide6/translations"),
    "tests-folder": (_tests_folder, "tests"),
    "empty-tests-folder": (_tests_empty, "tests"),
}


def _check(layout: Layout) -> bundlecheck.BundleReport:
    return bundlecheck.check(layout.root, layout.target, version=meta.project_version())


@pytest.mark.parametrize("name", LAYOUTS)
def test_the_clean_fake_tree_passes(tmp_path: Path, name: str) -> None:
    """The control: without a forbidden folder the same tree passes (so a rejection below is
    caused by the folder alone), with real binaries for the floor scan to read."""
    layout = _make_bundle(tmp_path, name)
    report = _check(layout)
    assert report.problems == []
    assert report.ok
    assert report.floor.binaries >= 3  # the executable, the Python library, the platform plugin


@pytest.mark.parametrize("mutation", list(MUTATIONS))
@pytest.mark.parametrize("name", LAYOUTS)
def test_a_forbidden_folder_is_rejected(tmp_path: Path, name: str, mutation: str) -> None:
    layout = _make_bundle(tmp_path, name)
    mutate, pattern = MUTATIONS[mutation]
    mutate(layout)
    report = _check(layout)
    assert not report.ok
    assert len(report.problems) == 1, report.problems
    problem = report.problems[0]
    assert problem.startswith(f"forbidden: {pattern} matches "), problem
    assert pattern.split("/")[-1] in problem.removeprefix(f"forbidden: {pattern} matches ")
    assert report.to_json()["ok"] is False


@pytest.mark.parametrize("name", LAYOUTS)
def test_translations_and_tests_together_give_two_problems(tmp_path: Path, name: str) -> None:
    layout = _make_bundle(tmp_path, name)
    _translations(layout)
    _tests_folder(layout)
    report = _check(layout)
    forbidden = sorted(p for p in report.problems if p.startswith("forbidden: "))
    assert len(report.problems) == 2, report.problems
    assert forbidden[0].startswith("forbidden: PySide6/Qt/translations matches ")
    assert forbidden[1].startswith("forbidden: tests matches ")


def _link_dir(link: Path, target: Path) -> None:
    link.parent.mkdir(parents=True, exist_ok=True)
    try:
        link.symlink_to(os.path.relpath(target, link.parent), target_is_directory=True)
    except (OSError, NotImplementedError) as exc:  # Windows without symlink rights
        pytest.skip(f"cannot create a symbolic link here: {exc}")


@pytest.mark.parametrize("linked", [True, False], ids=["frameworks-link", "resources-only"])
@pytest.mark.parametrize("folder", ["PySide6/Qt/translations", "tests"])
@pytest.mark.parametrize("name", ["macos-arm64", "macos-x86_64"])
def test_macos_resources_folders_are_part_of_the_check(
    tmp_path: Path, name: str, folder: str, linked: bool
) -> None:
    """PyInstaller keeps data in ``Contents/Resources`` and links it into ``Contents/Frameworks``
    (= ``sys._MEIPASS``); a forbidden data folder there is still rejected, and only once."""
    layout = _make_bundle(tmp_path, name)
    assert layout.resources is not None
    real = layout.resources / folder
    for item in _translation_names() if folder.endswith("translations") else ["conftest.py"]:
        _write(real / item, b"data")
    if linked:
        _link_dir(layout.meipass / folder, real)
    report = _check(layout)
    assert not report.ok
    assert len(report.problems) == 1, report.problems
    assert report.problems[0].startswith(f"forbidden: {folder} matches {folder}"), report.problems


def _run_check_bundle(layout: Layout, out: Path) -> subprocess.CompletedProcess[str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}
    env["PYTHONIOENCODING"] = "utf-8"
    return subprocess.run(
        [
            sys.executable,
            "-I",
            str(CHECK_BUNDLE),
            "--target",
            layout.target,
            "--json",
            str(out),
            str(layout.root),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120,
        check=False,
        env=env,
        cwd=out.parent,
    )


@pytest.mark.parametrize("name", LAYOUTS)
def test_check_bundle_cli_rejects_the_forbidden_tree(tmp_path: Path, name: str) -> None:
    """``python -I scripts/check_bundle.py`` (as CI runs it, rule 80): exit 0 on the clean tree,
    exit 1 with one ``problem: forbidden:`` line per folder once both are added, and a JSON
    report equal to the in-process one."""
    layout = _make_bundle(tmp_path, name)
    clean_json = tmp_path / "clean.json"
    done = _run_check_bundle(layout, clean_json)
    assert done.returncode == 0, done.stdout + done.stderr
    assert json.loads(clean_json.read_text(encoding="utf-8"))["ok"] is True
    _translations(layout)
    _tests_folder(layout)
    bad_json = tmp_path / "bad.json"
    done = _run_check_bundle(layout, bad_json)
    assert done.returncode == 1, done.stdout + done.stderr
    lines = [line for line in done.stdout.splitlines() if line.startswith("problem: ")]
    assert len(lines) == 2, done.stdout
    assert any(line.startswith("problem: forbidden: PySide6/Qt/translations ") for line in lines)
    assert any(line.startswith("problem: forbidden: tests ") for line in lines)
    data = json.loads(bad_json.read_text(encoding="utf-8"))
    assert data["ok"] is False
    assert data["problems"] == _check(layout).problems
    assert data["schema"] == bundlecheck.REPORT_SCHEMA
