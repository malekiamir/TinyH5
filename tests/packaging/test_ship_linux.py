"""``ship.linux``: the AppDir, appimagetool, the AppImage smoke test and the ``ldd`` check
(contract 3.10, 4.6.8, 6.4, 8.1).

No Linux tool runs here and nothing is downloaded: appimagetool and the runtime are "fetched"
from local files, commands go to recording runners, the extracted AppImage is an AppDir built
from a fake bundle, and ``ldd`` answers with canned output. The AppDir tests need POSIX modes
and symbolic links, as the Linux build does; they are skipped on Windows.
"""

from __future__ import annotations

import hashlib
import json
import os
import shlex
import stat
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import pytest
from ship import binfloor, licenses, linux, meta

from tests.packaging.test_binfloor import DEBUG_BYTES, DEBUG_SECTIONS, named_elf

TARGET = "linux-x86_64"
FIXTURE_OBJECT = "/filters/zstd"

posix_only = pytest.mark.skipif(
    sys.platform == "win32",
    reason="the AppDir is built and smoke-tested on Linux: POSIX modes and symbolic links",
)

Completed = subprocess.CompletedProcess[str]


def _done(args: Sequence[str], code: int = 0, out: str = "") -> Completed:
    return subprocess.CompletedProcess(list(args), code, out, None)


def _mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


def _ctx(work: Path, out: Path, **kwargs: Any) -> meta.BuildContext:
    return meta.BuildContext(TARGET, "0.1.0", meta.REPO_ROOT, work, out, **kwargs)


def _fake_onedir(folder: Path, *, system_licences: bool = True) -> Path:
    """A one-folder bundle: the executable, a library with its symbolic link, a licence."""
    (folder / "_internal" / "licenses").mkdir(parents=True)
    exe = folder / "TinyH5"
    exe.write_bytes(b"#!/bin/sh\n")
    exe.chmod(0o755)
    (folder / "_internal" / "libfoo.so.1").write_bytes(b"not an ELF file")
    if sys.platform != "win32":  # symbolic links need a privilege there; the AppDir tests skip
        (folder / "_internal" / "libfoo.so").symlink_to("libfoo.so.1")
    (folder / "_internal" / "licenses" / "THIRD_PARTY_NOTICES.txt").write_text("notices\n")
    if system_licences:
        system = folder / "_internal" / "licenses" / licenses.SYSTEM_FOLDER / "xcb-util-cursor"
        system.mkdir(parents=True)
        (system / "COPYING").write_text("licence\n")
    return folder


def _tree(root: Path) -> set[str]:
    found: set[str] = set()
    for dirpath, _dirnames, filenames in os.walk(root):
        for name in filenames:
            found.add(Path(dirpath, name).relative_to(root).as_posix())
        for name in _dirnames:
            if Path(dirpath, name).is_symlink():
                found.add(Path(dirpath, name).relative_to(root).as_posix())
    return found


# ---------------------------------------------------------------------------------------------
# Pins


def test_pinned_tools_are_exactly_the_contracts() -> None:
    assert linux.APPIMAGETOOL == (
        (
            "https://github.com/AppImage/appimagetool/releases/download/1.9.1/"
            "appimagetool-x86_64.AppImage"
        ),
        "ed4ce84f0d9caff66f50bcca6ff6f35aae54ce8135408b3fa33abfc3cb384eb0",
    )
    assert linux.RUNTIME == (
        "https://github.com/AppImage/type2-runtime/releases/download/20251108/runtime-x86_64",
        "2fca8b443c92510f1483a883f60061ad09b46b978b2631c807cd873a47ec260d",
    )


def test_the_runtime_is_the_release_whose_licences_ship() -> None:
    """Wave-1 note 3.3: the runtime's release equals ``licenses.APPIMAGE_RUNTIME_VERSION``."""
    assert linux.release_of(linux.RUNTIME[0]) == licenses.APPIMAGE_RUNTIME_VERSION == "20251108"
    assert linux.release_of(linux.APPIMAGETOOL[0]) == "1.9.1"
    with pytest.raises(meta.ShipError, match="not a GitHub release"):
        linux.release_of("https://example.test/runtime")


def test_tool_versions(tmp_path: Path) -> None:
    assert linux.tool_versions(_ctx(tmp_path, tmp_path)) == {
        "appimagetool": "1.9.1",
        "AppImage runtime": "20251108",
    }


def test_package_refuses_a_runtime_without_matching_licences(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(licenses, "APPIMAGE_RUNTIME_VERSION", "20990101")
    with pytest.raises(meta.ShipError, match=r"APPIMAGE-RUNTIME\.txt"):
        linux.package(_ctx(tmp_path, tmp_path, dry_run=True))


# ---------------------------------------------------------------------------------------------
# fetch


def _local(tmp_path: Path, content: bytes) -> tuple[str, str]:
    source = tmp_path / "upstream" / "tool.AppImage"
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_bytes(content)
    return source.as_uri(), hashlib.sha256(content).hexdigest()


def test_fetch_checks_the_sha256_and_makes_the_tool_executable(tmp_path: Path) -> None:
    url, digest = _local(tmp_path, b"\x7fELF tool")
    dest = tmp_path / "Tools Ü" / "appimagetool-x86_64.AppImage"
    assert linux.fetch(url, digest.upper(), dest) == dest
    assert dest.read_bytes() == b"\x7fELF tool"
    assert not dest.with_name(dest.name + ".part").exists()
    if sys.platform != "win32":
        assert _mode(dest) == 0o755


def test_fetch_refuses_a_wrong_checksum(tmp_path: Path) -> None:
    url, _digest = _local(tmp_path, b"tampered")
    dest = tmp_path / "tools" / "runtime-x86_64"
    with pytest.raises(meta.ShipError) as caught:
        linux.fetch(url, "0" * 64, dest)
    assert "not the pinned " + "0" * 64 in str(caught.value)
    assert hashlib.sha256(b"tampered").hexdigest() in str(caught.value)
    assert not dest.exists()
    assert not dest.with_name(dest.name + ".part").exists()


def test_fetch_reuses_a_verified_copy_without_downloading(tmp_path: Path) -> None:
    dest = tmp_path / "tools" / "runtime-x86_64"
    dest.parent.mkdir()
    dest.write_bytes(b"runtime")
    missing = (tmp_path / "nowhere" / "runtime").as_uri()
    assert linux.fetch(missing, hashlib.sha256(b"runtime").hexdigest(), dest) == dest


def test_fetch_replaces_a_stale_copy(tmp_path: Path) -> None:
    url, digest = _local(tmp_path, b"new tool")
    dest = tmp_path / "tools" / "tool"
    dest.parent.mkdir()
    dest.write_bytes(b"old tool")
    linux.fetch(url, digest, dest)
    assert dest.read_bytes() == b"new tool"


def test_fetch_refuses_an_oversized_download_and_cleans_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    url, digest = _local(tmp_path, b"x" * 4096)
    monkeypatch.setattr(linux, "FETCH_MAX_BYTES", 1024)
    monkeypatch.setattr(linux, "_CHUNK", 512)
    dest = tmp_path / "tools" / "tool"
    with pytest.raises(meta.ShipError, match="larger than 1,024 bytes"):
        linux.fetch(url, digest, dest)
    assert list(dest.parent.iterdir()) == []


def test_fetch_retries_then_reports_a_network_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(linux, "FETCH_RETRY_S", 0.0)
    missing = (tmp_path / "gone" / "tool").as_uri()
    dest = tmp_path / "tools" / "tool"
    with pytest.raises(meta.ShipError, match="cannot download"):
        linux.fetch(missing, "0" * 64, dest)
    assert capsys.readouterr().out.count("trying again") == linux.FETCH_TRIES - 1
    assert list(dest.parent.iterdir()) == []


@pytest.mark.parametrize("url", ["http://example.test/tool", "ftp://example.test/tool"])
def test_fetch_accepts_only_https(tmp_path: Path, url: str) -> None:
    with pytest.raises(meta.ShipError, match="only https"):
        linux.fetch(url, "0" * 64, tmp_path / "tool")


# ---------------------------------------------------------------------------------------------
# The AppDir


@posix_only
def test_make_appdir_lays_out_3_10(tmp_path: Path) -> None:
    base = tmp_path / "Build Ü"
    ctx = _ctx(base / "work", base / "out")
    onedir = _fake_onedir(ctx.onedir())
    appdir = ctx.work / "AppDir"
    assert linux.make_appdir(ctx, onedir, appdir) == appdir
    bundle = {f"usr/lib/tinyh5/{rel}" for rel in _tree(onedir)}
    assert _tree(appdir) == set(linux.APPDIR_FILES) | bundle
    assert set(linux.APPDIR_FILES) == {
        "AppRun",
        "org.tinyh5.TinyH5.desktop",
        "org.tinyh5.TinyH5.png",
        ".DirIcon",
        "usr/bin/tinyh5",
        "usr/share/applications/org.tinyh5.TinyH5.desktop",
        "usr/share/mime/packages/org.tinyh5.TinyH5.xml",
        *(
            f"usr/share/icons/hicolor/{n}x{n}/apps/org.tinyh5.TinyH5.png"
            for n in (16, 24, 32, 48, 64, 128, 256, 512)
        ),
    }
    link = appdir / "usr" / "bin" / "tinyh5"
    assert link.is_symlink()
    assert os.readlink(link) == "../lib/tinyh5/TinyH5"
    assert link.resolve() == (appdir / "usr" / "lib" / "tinyh5" / "TinyH5").resolve()
    assert os.readlink(appdir / ".DirIcon") == "org.tinyh5.TinyH5.png"
    assert os.readlink(appdir / "usr/lib/tinyh5/_internal/libfoo.so") == "libfoo.so.1"
    assert _mode(appdir / "AppRun") == 0o755
    assert _mode(appdir / "usr/lib/tinyh5/TinyH5") == 0o755
    assert _mode(appdir / "org.tinyh5.TinyH5.desktop") == 0o644
    linux_dir = meta.REPO_ROOT / "packaging" / "linux"
    icons = meta.REPO_ROOT / "tinyh5" / "resources" / "app"
    assert (appdir / "AppRun").read_bytes() == (linux_dir / "AppRun").read_bytes()
    desktop = (linux_dir / "org.tinyh5.TinyH5.desktop").read_bytes()
    assert (appdir / "org.tinyh5.TinyH5.desktop").read_bytes() == desktop
    assert (appdir / "usr/share/applications/org.tinyh5.TinyH5.desktop").read_bytes() == desktop
    assert (appdir / "usr/share/mime/packages/org.tinyh5.TinyH5.xml").read_bytes() == (
        linux_dir / "org.tinyh5.TinyH5.xml"
    ).read_bytes()
    assert (appdir / "org.tinyh5.TinyH5.png").read_bytes() == (
        icons / "tinyh5-256.png"
    ).read_bytes()
    for n in (16, 512):
        icon = appdir / f"usr/share/icons/hicolor/{n}x{n}/apps/org.tinyh5.TinyH5.png"
        assert icon.read_bytes() == (icons / f"tinyh5-{n}.png").read_bytes()
    assert linux.appdir_problems(appdir) == []


@posix_only
def test_make_appdir_replaces_its_own_appdir_and_refuses_others(tmp_path: Path) -> None:
    ctx = _ctx(tmp_path / "work", tmp_path / "out")
    onedir = _fake_onedir(ctx.onedir())
    appdir = ctx.work / "AppDir"
    linux.make_appdir(ctx, onedir, appdir)
    (appdir / "stale.txt").write_text("from an earlier build")
    linux.make_appdir(ctx, onedir, appdir)
    assert not (appdir / "stale.txt").exists()
    outside = tmp_path / "elsewhere" / "AppDir"
    outside.mkdir(parents=True)
    with pytest.raises(meta.ShipError, match="outside"):
        linux.make_appdir(ctx, onedir, outside)
    assert outside.is_dir()


@posix_only
def test_make_appdir_needs_a_one_folder_bundle(tmp_path: Path) -> None:
    ctx = _ctx(tmp_path / "work", tmp_path / "out")
    (ctx.onedir()).mkdir(parents=True)
    with pytest.raises(meta.ShipError, match="not a one-folder bundle"):
        linux.make_appdir(ctx, ctx.onedir(), ctx.work / "AppDir")


def test_make_appdir_dry_run_writes_nothing(tmp_path: Path) -> None:
    ctx = _ctx(tmp_path / "work", tmp_path / "out", dry_run=True)
    assert linux.make_appdir(ctx, ctx.onedir(), ctx.work / "AppDir") == ctx.work / "AppDir"
    assert not (tmp_path / "work").exists()


@posix_only
def test_appdir_problems_name_each_defect(tmp_path: Path) -> None:
    ctx = _ctx(tmp_path / "work", tmp_path / "out")
    appdir = linux.make_appdir(ctx, _fake_onedir(ctx.onedir()), ctx.work / "AppDir")
    (appdir / "AppRun").chmod(0o644)
    link = appdir / "usr" / "bin" / "tinyh5"
    link.unlink()
    link.symlink_to(appdir / "usr" / "lib" / "tinyh5" / "TinyH5")  # absolute: breaks when moved
    (appdir / "org.tinyh5.TinyH5.desktop").write_text("[Desktop Entry]\n")
    (appdir / "usr/share/icons/hicolor/48x48/apps/org.tinyh5.TinyH5.png").unlink()
    (appdir / ".DirIcon").unlink()
    problems = linux.appdir_problems(appdir)
    assert problems == [
        "AppRun is missing or not executable",
        "usr/bin/tinyh5 is not the relative link ../lib/tinyh5/TinyH5",
        (
            "org.tinyh5.TinyH5.desktop is missing or differs from "
            f"{Path('packaging/linux/org.tinyh5.TinyH5.desktop')}"
        ),
        (
            "usr/share/icons/hicolor/48x48/apps/org.tinyh5.TinyH5.png is missing or differs from "
            f"{Path('tinyh5/resources/app/tinyh5-48.png')}"
        ),
        ".DirIcon is missing",
    ]


# ---------------------------------------------------------------------------------------------
# appimagetool and package


def test_appimagetool_command_and_environment(tmp_path: Path) -> None:
    tool, runtime = tmp_path / "t" / "appimagetool", tmp_path / "t" / "runtime-x86_64"
    appdir, out = tmp_path / "App Dir", tmp_path / "out" / "TinyH5.AppImage"
    assert linux.appimagetool_command(tool, runtime, appdir, out) == [
        str(tool),
        "--runtime-file",
        str(runtime),
        str(appdir),
        str(out),
    ]
    env = linux.appimagetool_environ("0.1.0", tmpdir=tmp_path / "tmp", environ={"PATH": "/bin"})
    assert env == {
        "PATH": "/bin",
        "APPIMAGE_EXTRACT_AND_RUN": "1",
        "ARCH": "x86_64",
        "VERSION": "0.1.0",
        "TMPDIR": str(tmp_path / "tmp"),
    }


class Recorder:
    """A runner that records every command and answers through ``answer``."""

    def __init__(self, answer: Callable[[list[str], Mapping[str, Any]], Completed] | None = None):
        self.calls: list[tuple[list[str], dict[str, Any]]] = []
        self.answer = answer

    def __call__(self, args: Sequence[str], **kwargs: Any) -> Completed:
        self.calls.append((list(args), kwargs))
        if self.answer is not None:
            return self.answer(list(args), kwargs)
        return _done(args)


def _never(args: Any, **kwargs: Any) -> Completed:
    raise AssertionError(f"nothing may run: {args!r}")


@posix_only
def test_package_builds_the_appimage(tmp_path: Path) -> None:
    ctx = _ctx(tmp_path / "work", tmp_path / "out")
    _fake_onedir(ctx.onedir())
    fetched: list[tuple[str, str, Path]] = []

    def fetcher(url: str, sha256: str, dest: Path) -> Path:
        fetched.append((url, sha256, dest))
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"tool")
        return dest

    out = ctx.out / "TinyH5-0.1.0-linux-x86_64.AppImage"

    def appimagetool(args: list[str], kwargs: Mapping[str, Any]) -> Completed:
        assert (ctx.work / "AppDir" / "AppRun").is_file()
        Path(args[-1]).write_bytes(b"\x7fELF AppImage")
        return _done(args)

    runner = Recorder(appimagetool)
    assert linux.package(ctx, run=runner, fetcher=fetcher) == out
    tools = ctx.work / "appimage-tools"
    assert fetched == [
        (*linux.APPIMAGETOOL, tools / "appimagetool-x86_64.AppImage"),
        (*linux.RUNTIME, tools / "runtime-x86_64"),
    ]
    [(command, kwargs)] = runner.calls
    assert command == [
        str(tools / "appimagetool-x86_64.AppImage"),
        "--runtime-file",
        str(tools / "runtime-x86_64"),
        str(ctx.work / "AppDir"),
        str(out),
    ]
    env = kwargs["env"]
    assert (env["APPIMAGE_EXTRACT_AND_RUN"], env["ARCH"], env["VERSION"]) == (
        "1",
        "x86_64",
        "0.1.0",
    )
    assert env["TMPDIR"] == str(ctx.work / "tmp")
    assert kwargs["capture_output"] is False
    assert _mode(out) == 0o755


def test_package_fails_when_appimagetool_fails(tmp_path: Path) -> None:
    if sys.platform == "win32":
        pytest.skip("the AppDir needs symbolic links (Linux build)")
    ctx = _ctx(tmp_path / "work", tmp_path / "out")
    _fake_onedir(ctx.onedir())

    def fetcher(url: str, sha256: str, dest: Path) -> Path:
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"tool")
        return dest

    with pytest.raises(meta.ShipError, match="appimagetool exited with 1"):
        linux.package(ctx, run=Recorder(lambda a, _k: _done(a, 1)), fetcher=fetcher)
    with pytest.raises(meta.ShipError, match="wrote no"):
        linux.package(ctx, run=Recorder(), fetcher=fetcher)


def test_package_dry_run_prints_the_steps_and_runs_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ctx = _ctx(tmp_path / "work", tmp_path / "out", dry_run=True)

    def no_fetch(url: str, sha256: str, dest: Path) -> Path:
        raise AssertionError("a dry run downloads nothing")

    out = linux.package(ctx, run=_never, fetcher=no_fetch)
    assert out == ctx.out / "TinyH5-0.1.0-linux-x86_64.AppImage"
    assert not (tmp_path / "work").exists()
    assert not (tmp_path / "out").exists()
    lines = capsys.readouterr().out.splitlines()
    tools = ctx.work / "appimage-tools"
    tmpdir = ctx.work / "tmp"
    assert lines == [
        "== AppDir",
        f"make the AppDir {ctx.work / 'AppDir'} from {ctx.onedir()}",
        "== appimagetool",
        (
            f"fetch {linux.APPIMAGETOOL[0]} (sha256 {linux.APPIMAGETOOL[1]}) -> "
            f"{tools / 'appimagetool-x86_64.AppImage'}"
        ),
        f"fetch {linux.RUNTIME[0]} (sha256 {linux.RUNTIME[1]}) -> {tools / 'runtime-x86_64'}",
        "$ "
        + shlex.join(
            [
                "APPIMAGE_EXTRACT_AND_RUN=1",
                "ARCH=x86_64",
                f"TMPDIR={tmpdir}",
                "VERSION=0.1.0",
                str(tools / "appimagetool-x86_64.AppImage"),
                "--runtime-file",
                str(tools / "runtime-x86_64"),
                str(ctx.work / "AppDir"),
                str(out),
            ]
        ),
    ]


def test_package_refuses_another_target(tmp_path: Path) -> None:
    ctx = meta.BuildContext("windows-x64", "0.1.0", meta.REPO_ROOT, tmp_path, tmp_path)
    with pytest.raises(meta.ShipError, match="Linux targets"):
        linux.package(ctx, run=_never)


# ---------------------------------------------------------------------------------------------
# ldd_check


QT_LIB = "/x/squashfs-root/usr/lib/tinyh5/_internal/PySide6/Qt/lib"
LDD_QXCB = f"""\
\tlinux-vdso.so.1 (0x00007ffd5a1f2000)
\tlibQt6XcbQpa.so.6 => {QT_LIB}/libQt6XcbQpa.so.6 (0x00007f2a)
\tlibxcb-cursor.so.0 => not found
\tlibxcb.so.1 => /lib/x86_64-linux-gnu/libxcb.so.1 (0x00007f2b)
\tlibc.so.6 => /lib/x86_64-linux-gnu/libc.so.6 (0x00007f2c)
"""
LDD_WAYLAND = """\
\tlibwayland-client.so.0 => not found
\tlibfontconfig.so.1 => not found
\tlibQt6Gui.so.6 => /x/libQt6Gui.so.6 (0x00007f2a)
"""
VERSION_LINE = (
    "/x/libfoo.so: /lib/x86_64-linux-gnu/libstdc++.so.6: version `GLIBCXX_3.4.32' not found "
    "(required by /x/libfoo.so)"
)
LDD_VERSION = f"""\
{VERSION_LINE}
\tlibstdc++.so.6 => /lib/x86_64-linux-gnu/libstdc++.so.6 (0x00007f2a)
"""


def _elf(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\x7fELF" + bytes(60))


def test_ldd_check_sorts_missing_libraries(tmp_path: Path) -> None:
    root = tmp_path / "squashfs root"
    internal = root / "usr" / "lib" / "tinyh5" / "_internal"
    plugins = internal / "PySide6" / "Qt" / "plugins"
    _elf(root / "usr" / "lib" / "tinyh5" / "TinyH5")
    _elf(plugins / "platforms" / "libqxcb.so")
    _elf(plugins / "wayland-shell-integration" / "libxdg-shell.so")
    _elf(internal / "libfoo.so")
    _elf(internal / "libstatic.so")
    _elf(internal / "libbroken.so")
    (internal / "base_library.zip").write_bytes(b"PK")
    (root / "AppRun").write_text("#!/bin/sh\n")
    if sys.platform != "win32":
        (internal / "libfoo.so.1").symlink_to("libfoo.so")
    canned = {
        "libqxcb.so": (0, LDD_QXCB),
        "libxdg-shell.so": (0, LDD_WAYLAND),
        "libfoo.so": (0, LDD_VERSION),
        "libstatic.so": (1, "\tnot a dynamic executable\n"),
        "libbroken.so": (1, "ldd: exited with unknown exit code (139)\n"),
        "TinyH5": (0, "\tlibz.so.1 => /lib/x86_64-linux-gnu/libz.so.1 (0x1)\n"),
    }

    def answer(args: list[str], kwargs: Mapping[str, Any]) -> Completed:
        code, out = canned[Path(args[1]).name]
        return _done(args, code, out)

    runner = Recorder(answer)
    report = linux.ldd_check(root, run=runner)
    assert sorted(Path(args[1]).name for args, _k in runner.calls) == sorted(canned)
    for args, kwargs in runner.calls:
        assert args[0] == "ldd"
        assert kwargs["env"]["LD_LIBRARY_PATH"] == str(internal)
        assert kwargs["timeout"] == 60.0
    assert report.checked == 6
    assert report.host_missing == ["libfontconfig.so.1", "libwayland-client.so.0"]
    # In walk order: a folder's files before its subfolders, each sorted.
    assert report.problems == [
        (
            "usr/lib/tinyh5/_internal/libbroken.so: ldd exited with 1: "
            "ldd: exited with unknown exit code (139)"
        ),
        f"usr/lib/tinyh5/_internal/libfoo.so: {VERSION_LINE}",
        (
            "usr/lib/tinyh5/_internal/PySide6/Qt/plugins/platforms/libqxcb.so: "
            "libxcb-cursor.so.0 not found"
        ),
    ]
    assert report.to_json() == {
        "problems": report.problems,
        "host_missing": report.host_missing,
        "checked": 6,
    }


def test_ldd_check_reports_a_runner_failure(tmp_path: Path) -> None:
    _elf(tmp_path / "usr" / "lib" / "tinyh5" / "TinyH5")

    def broken(args: Any, **kwargs: Any) -> Completed:
        raise FileNotFoundError(2, "No such file or directory: 'ldd'")

    report = linux.ldd_check(tmp_path, run=broken)
    assert report.problems == [
        "usr/lib/tinyh5/TinyH5: ldd failed ([Errno 2] No such file or directory: 'ldd')"
    ]


# ---------------------------------------------------------------------------------------------
# Debug sections

DEBUG_ELF: Final = named_elf(DEBUG_SECTIONS)
PLAIN_ELF: Final = named_elf([(".text", 1, 64), (".symtab", 2, 48)])


def _put(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def _strips(args: list[str], kwargs: Mapping[str, Any]) -> Completed:
    Path(args[-1]).write_bytes(PLAIN_ELF)
    return _done(args)


def test_strip_debug_strips_only_the_files_with_dwarf(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = tmp_path / "Tiny H5"
    internal = root / "_internal"
    plugins = internal / "hdf5plugin" / "plugins"
    for name in ("libh5zstd.so", "libh5sz3.so"):
        _put(plugins / name, DEBUG_ELF)
    _put(internal / "libQt6Core.so.6", PLAIN_ELF)
    # A FIPS HMAC covers the library's bytes: they stay (release run 7 bundles four .hmac files).
    _put(internal / "libcrypto.so.1.1", DEBUG_ELF)
    (internal / ".libcrypto.so.1.1.hmac").write_text("0123\n", encoding="utf-8")
    (internal / "base_library.zip").write_bytes(b"PK")
    runner = Recorder(_strips)
    stripped = linux.strip_debug(root, run=runner)
    # In walk order: a folder's files before its subfolders, each sorted.
    order = ("libh5sz3.so", "libh5zstd.so")
    assert [args for args, _k in runner.calls] == [
        ["strip", "--strip-debug", str(plugins / name)] for name in order
    ]
    assert all(kwargs["timeout"] == linux.STRIP_TIMEOUT_S for _a, kwargs in runner.calls)
    assert stripped == [
        (f"_internal/hdf5plugin/plugins/{name}", len(DEBUG_ELF), len(PLAIN_ELF)) for name in order
    ]
    assert binfloor.elf_debug_bytes(DEBUG_ELF) == DEBUG_BYTES
    assert (internal / "libcrypto.so.1.1").read_bytes() == DEBUG_ELF
    assert (internal / "libQt6Core.so.6").read_bytes() == PLAIN_ELF
    assert (
        "kept the debug sections of _internal/libcrypto.so.1.1: its .hmac covers its bytes"
        in capsys.readouterr().out
    )
    assert linux.strip_debug(root, run=_never) == []  # nothing left to strip
    assert linux.strip_debug(tmp_path / "missing", run=_never) == []


def test_strip_debug_fails_when_strip_fails_or_leaves_dwarf(tmp_path: Path) -> None:
    _put(tmp_path / "lib.so", DEBUG_ELF)
    failing = Recorder(lambda a, _k: _done(a, 1, "strip: lib.so: file format not recognized\n"))
    with pytest.raises(
        meta.ShipError, match=r"strip exited with 1 on lib\.so:\nstrip: lib\.so: file"
    ):
        linux.strip_debug(tmp_path, run=failing)
    with pytest.raises(meta.ShipError, match=f"left {DEBUG_BYTES:,} bytes of DWARF in lib.so"):
        linux.strip_debug(tmp_path, run=Recorder())  # exits 0 and strips nothing

    def broken(args: Any, **kwargs: Any) -> Completed:
        raise FileNotFoundError(2, "No such file or directory: 'strip'")

    with pytest.raises(meta.ShipError, match="strip could not start"):
        linux.strip_debug(tmp_path, run=broken)
    assert (tmp_path / "lib.so").read_bytes() == DEBUG_ELF


# ---------------------------------------------------------------------------------------------
# The smoke test


@dataclass
class Host:
    artifact: Path
    fixture: Path
    out: Path
    work: Path
    environ: dict[str, str]
    onedir: Path


@pytest.fixture
def host(tmp_path: Path) -> Host:
    artifact = tmp_path / "download" / "TinyH5-0.1.0-linux-x86_64.AppImage"
    artifact.parent.mkdir()
    artifact.write_bytes(b"\x7fELF AppImage")
    artifact.chmod(0o644)  # as upload-artifact delivers it [UA1]
    fixture = tmp_path / "fixtures" / "zoo.h5"
    fixture.parent.mkdir()
    fixture.write_bytes(b"\x89HDF\r\n\x1a\n")
    environ = {
        "PATH": "/usr/bin:/bin",
        "HOME": str(tmp_path / "home"),
        "DISPLAY": ":99",
        "QT_QPA_PLATFORMTHEME": "gtk3",
        "LD_LIBRARY_PATH": "/opt/rh/gcc-toolset/lib64",
        "MallocLargeCache": "0",
        "TINYH5_APP_DIR": "/elsewhere",
        "_PYI_ARCHIVE_FILE": "/bundle/x",
        "VIRTUAL_ENV": "/venv",
    }
    onedir = _fake_onedir(tmp_path / "bundle" / "TinyH5")
    return Host(artifact, fixture, tmp_path / "out", tmp_path / "work dir", environ, onedir)


class FakeAppImage:
    """The AppImage as one recording runner: the self-test, the desktop integration and
    ``--appimage-extract`` (an AppDir made by ``make_appdir`` from the host's fake bundle)."""

    def __init__(
        self,
        host: Host,
        *,
        selftest_code: int = 0,
        remove_leaves: str | None = None,
        writes_mimeapps: bool = False,
        try_exec: str | None = None,
        version_line: str | None = "X-AppImage-Version=0.1.0",
    ) -> None:
        self.host = host
        self.version_line = version_line
        self.selftest_code = selftest_code
        self.remove_leaves = remove_leaves
        self.writes_mimeapps = writes_mimeapps
        self.try_exec = try_exec
        self.calls: list[tuple[list[str], dict[str, Any]]] = []
        self.modes: list[int] = []
        self.extracted: Path | None = None

    def __call__(self, args: Sequence[str], **kwargs: Any) -> Completed:
        command = list(args)
        self.calls.append((command, kwargs))
        self.modes.append(_mode(Path(command[0])))
        option = command[1]
        env = kwargs["env"]
        if option == "--self-test":
            return self._selftest(command, env)
        xdg = Path(env.get("XDG_DATA_HOME", "/nonexistent"))
        if option == "--install-desktop-integration":
            for rel in linux.INTEGRATION_FILES:
                (xdg / rel).parent.mkdir(parents=True, exist_ok=True)
                (xdg / rel).write_text("x")
            entry = xdg / linux.INTEGRATION_FILES[0]
            path = self.try_exec if self.try_exec is not None else command[0]
            escaped = path.replace("\\", "\\\\")  # a Desktop Entry string value
            entry.write_text(f"[Desktop Entry]\nTryExec={escaped}\n", encoding="utf-8")
            if self.writes_mimeapps:
                (xdg / "applications" / "mimeapps.list").write_text("[Default Applications]\n")
            return _done(command, 0, "Added TinyH5 to your applications and file types\n")
        if option == "--remove-desktop-integration":
            for rel in linux.INTEGRATION_FILES:
                if self.remove_leaves is None or not rel.endswith(self.remove_leaves):
                    (xdg / rel).unlink()
            return _done(command, 0, "Removed TinyH5's desktop integration (10 files).\n")
        assert option == "--appimage-extract"
        cwd = Path(kwargs["cwd"])
        ctx = meta.BuildContext(TARGET, "0.1.0", meta.REPO_ROOT, cwd, cwd / "out")
        self.extracted = linux.make_appdir(ctx, self.host.onedir, cwd / "squashfs-root")
        if self.version_line is not None:  # what appimagetool 1.9.1 does with VERSION set
            entry = self.extracted / "org.tinyh5.TinyH5.desktop"
            entry.write_bytes(entry.read_bytes() + self.version_line.encode() + b"\n")
        return _done(command, 0, "squashfs-root/AppRun\n")

    def _selftest(self, command: list[str], env: Mapping[str, str]) -> Completed:
        report = Path(command[command.index("--self-test-report") + 1])
        shot = Path(command[command.index("--self-test-shot") + 1])
        ok = self.selftest_code == 0
        report.write_text(
            json.dumps(
                {
                    "schema": 1,
                    "ok": ok,
                    "qt_platform": env["QT_QPA_PLATFORM"],
                    "phases": [
                        {"name": "worker", "ok": ok, "ms": 1.0, "detail": "" if ok else "no worker"}
                    ],
                    "log_tail": [] if ok else ["ERROR worker failed"],
                }
            ),
            encoding="utf-8",
        )
        if ok:
            shot.write_bytes(b"\x89PNG\r\n\x1a\n")
        return _done(command, self.selftest_code)

    def options(self) -> list[str]:
        return [command[1] for command, _kwargs in self.calls]


def _smoke(host: Host, fake: Any, **kwargs: Any) -> list[dict[str, object]]:
    return linux.smoke(
        TARGET,
        host.artifact,
        host.fixture,
        FIXTURE_OBJECT,
        host.out,
        host.work,
        run=fake,
        environ=host.environ,
        **kwargs,
    )


@posix_only
def test_smoke_runs_the_appimage_like_a_user_without_fuse(host: Host) -> None:
    _elf(host.onedir / "_internal" / "PySide6" / "Qt" / "plugins" / "platforms" / "libqxcb.so")
    fake = FakeAppImage(host)
    ldd = Recorder(lambda a, _k: _done(a, 0, "\tlibwayland-client.so.0 => not found\n"))
    reports = _smoke(host, fake, platforms=("offscreen", "xcb"), ldd=True, ldd_run=ldd)
    artifact = host.artifact.resolve()
    work = host.work.resolve()
    out = host.out.resolve()
    assert fake.modes[0] == 0o755  # made executable before the first run
    assert fake.options() == [
        "--self-test",
        "--self-test",
        "--install-desktop-integration",
        "--remove-desktop-integration",
        "--appimage-extract",
    ]
    for (command, kwargs), name in zip(
        fake.calls[:2], ["selftest-linux-x86_64", "selftest-linux-x86_64-xcb"], strict=True
    ):
        assert command == [
            str(artifact),
            "--self-test",
            str(host.fixture.resolve()),
            FIXTURE_OBJECT,
            "--self-test-report",
            str(out / f"{name}.json"),
            "--self-test-shot",
            str(out / f"{name}.png"),
        ]
        env = kwargs["env"]
        assert env["APPIMAGE_EXTRACT_AND_RUN"] == "1"
        assert env["TMPDIR"] == str(work)
        assert env["QT_QPA_PLATFORMTHEME"] == "gtk3"  # the run's theme reaches the app
        for scrubbed in (
            "LD_LIBRARY_PATH",
            "MallocLargeCache",
            "TINYH5_APP_DIR",
            "_PYI_ARCHIVE_FILE",
            "VIRTUAL_ENV",
        ):
            assert scrubbed not in env
        assert kwargs["timeout"] == 240.0
    assert [k["env"]["QT_QPA_PLATFORM"] for _c, k in fake.calls[:2]] == ["offscreen", "xcb"]
    install_env = fake.calls[2][1]["env"]
    assert install_env["XDG_DATA_HOME"] == str(work / "xdg")
    assert install_env["APPIMAGE_EXTRACT_AND_RUN"] == "1"
    assert fake.calls[4][1]["cwd"] == work
    assert "APPIMAGE_EXTRACT_AND_RUN" not in fake.calls[4][1]["env"]
    assert fake.calls[4][1]["env"]["TMPDIR"] == str(work)
    assert [r["qt_platform"] for r in reports] == ["offscreen", "xcb"]
    assert (out / "selftest-linux-x86_64-xcb.png").is_file()
    assert not (work / "squashfs-root").exists()  # removed after the checks
    assert not any((work / "xdg" / rel).exists() for rel in linux.INTEGRATION_FILES)
    internal = work / "squashfs-root" / "usr" / "lib" / "tinyh5" / "_internal"
    [(ldd_command, ldd_kwargs)] = ldd.calls
    assert ldd_command == ["ldd", str(internal / "PySide6/Qt/plugins/platforms/libqxcb.so")]
    assert ldd_kwargs["env"]["LD_LIBRARY_PATH"] == str(internal)
    assert json.loads((out / "ldd-linux-x86_64.json").read_text()) == {
        "checked": 1,
        "host_missing": ["libwayland-client.so.0"],
        "problems": [],
    }


@posix_only
def test_smoke_matches_an_escaped_try_exec(tmp_path: Path, host: Host) -> None:
    """A path with a backslash, a space and Ü is written escaped (``\\\\``) in ``TryExec``."""
    odd = tmp_path / "Down\\loads Ü" / host.artifact.name
    odd.parent.mkdir()
    host.artifact.rename(odd)
    host.artifact = odd
    reports = _smoke(host, FakeAppImage(host))
    assert len(reports) == 1


@posix_only
def test_smoke_without_ldd_does_not_run_it(host: Host) -> None:
    _smoke(host, FakeAppImage(host), ldd_run=_never)
    assert not (host.out / "ldd-linux-x86_64.json").exists()


@posix_only
def test_smoke_collects_every_problem(host: Host, capsys: pytest.CaptureFixture[str]) -> None:
    fake = FakeAppImage(
        host,
        selftest_code=1,
        remove_leaves="512x512/apps/org.tinyh5.TinyH5.png",
        writes_mimeapps=True,
        try_exec="/moved/TinyH5.AppImage",
    )
    with pytest.raises(meta.ShipError) as caught:
        _smoke(host, fake)
    message = str(caught.value)
    assert "self-test (offscreen) exited with 1: worker (no worker)" in message
    assert "icons/hicolor/512x512/apps/org.tinyh5.TinyH5.png still there after " in message
    assert "mimeapps.list (TinyH5 never sets a default)" in message
    assert "TryExec is ['/moved/TinyH5.AppImage']" in message
    assert "found 4 problem(s)" in message
    assert "ERROR worker failed" in capsys.readouterr().out
    assert fake.options()[-1] == "--appimage-extract"  # the later checks still ran


@posix_only
def test_smoke_checks_the_extracted_tree(host: Host, monkeypatch: pytest.MonkeyPatch) -> None:
    host.onedir = _fake_onedir(host.onedir.parent.parent / "bare" / "TinyH5", system_licences=False)

    def offending_scan(root: Path, target: str) -> binfloor.FloorReport:
        assert root.name == "squashfs-root"
        assert target == TARGET
        return binfloor.FloorReport(
            binaries=1,
            per_arch={"x86_64": 1},
            macos_max=None,
            glibc_max=(2, 34),
            glibcxx_max=None,
            cxxabi_max=None,
            offenders=[
                "usr/lib/tinyh5/_internal/libnew.so: needs GLIBC_2.34 (the floor is GLIBC_2.31)"
            ],
        )

    monkeypatch.setattr(binfloor, "scan", offending_scan)
    with pytest.raises(meta.ShipError) as caught:
        _smoke(host, FakeAppImage(host))
    message = str(caught.value)
    assert "licenses/linux-system/ is missing or empty" in message
    assert "floor: usr/lib/tinyh5/_internal/libnew.so: needs GLIBC_2.34" in message


@posix_only
@pytest.mark.parametrize(
    ("version_line", "passes"),
    [
        ("X-AppImage-Version=0.1.0", True),
        (None, False),  # the extracted entry must carry the version appimagetool wrote
        ("X-AppImage-Version=0.0.9", False),
    ],
)
def test_smoke_accepts_only_appimagetools_version_line_in_the_top_level_entry(
    host: Host, version_line: str | None, passes: bool
) -> None:
    """Gate 2 review (high): with ``VERSION`` set (4.6.8) appimagetool rewrites the AppDir's
    top-level desktop entry before packing, adding ``X-AppImage-Version=<version>``; the
    extracted entry is the committed one plus exactly that line."""
    fake = FakeAppImage(host, version_line=version_line)
    if passes:
        assert len(_smoke(host, fake)) == 1
        return
    with pytest.raises(meta.ShipError) as caught:
        _smoke(host, fake)
    message = str(caught.value)
    assert "found 1 problem(s)" in message
    assert (
        "layout: org.tinyh5.TinyH5.desktop is missing or is not "
        f"{Path('packaging/linux/org.tinyh5.TinyH5.desktop')} plus the line "
        "X-AppImage-Version=0.1.0"
    ) in message


@posix_only
def test_appdir_problems_with_a_version_checks_the_added_line_exactly(tmp_path: Path) -> None:
    ctx = _ctx(tmp_path / "work", tmp_path / "out")
    appdir = linux.make_appdir(ctx, _fake_onedir(ctx.onedir()), ctx.work / "AppDir")
    entry = appdir / "org.tinyh5.TinyH5.desktop"
    committed = entry.read_bytes()
    shared = appdir / "usr/share/applications/org.tinyh5.TinyH5.desktop"
    assert linux.appdir_problems(appdir) == []
    assert len(linux.appdir_problems(appdir, version="0.1.0")) == 1  # the line is missing
    for text, ok in (
        (committed + b"X-AppImage-Version=0.1.0\n", True),
        # GKeyFile puts the new key after the group's last key; any one place is accepted
        (
            committed.replace(b"Terminal=false\n", b"Terminal=false\nX-AppImage-Version=0.1.0\n"),
            True,
        ),
        (committed + b"X-AppImage-Version=0.1.0\nX-AppImage-Version=0.1.0\n", False),
        (committed + b"X-AppImage-Version=0.1.0 \n", False),
        (
            committed.replace(b"Terminal=false", b"Terminal=true") + b"X-AppImage-Version=0.1.0\n",
            False,
        ),
        (committed + b"X-AppImage-Version=0.1.0", False),  # the file's last newline is kept
    ):
        entry.write_bytes(text)
        assert (linux.appdir_problems(appdir, version="0.1.0") == []) is ok, text
        # before packing the byte comparison stays strict
        assert (linux.appdir_problems(appdir) == []) is (text == committed)
    entry.write_bytes(committed + b"X-AppImage-Version=0.1.0\n")
    shared.write_bytes(committed + b"X-AppImage-Version=0.1.0\n")  # appimagetool leaves it alone
    shared_problem = (
        "usr/share/applications/org.tinyh5.TinyH5.desktop is missing or differs from "
        f"{Path('packaging/linux/org.tinyh5.TinyH5.desktop')}"
    )
    assert linux.appdir_problems(appdir, version="0.1.0") == [shared_problem]


def test_smoke_refuses_the_all_users_option_and_bad_inputs(host: Host) -> None:
    with pytest.raises(meta.ShipError, match="for the Windows installer"):
        _smoke(host, _never, all_users=True)
    with pytest.raises(meta.ShipError, match="must start with '/'"):
        linux.smoke(
            TARGET, host.artifact, host.fixture, "filters/zstd", host.out, host.work, run=_never
        )
    with pytest.raises(meta.ShipError, match="does not exist"):
        linux.smoke(
            TARGET,
            host.artifact.with_name("missing.AppImage"),
            host.fixture,
            FIXTURE_OBJECT,
            host.out,
            host.work,
            run=_never,
        )
    with pytest.raises(meta.ShipError, match="Linux targets"):
        linux.smoke(
            "macos-arm64",
            host.artifact,
            host.fixture,
            FIXTURE_OBJECT,
            host.out,
            host.work,
            run=_never,
        )


@posix_only
def test_run_bounded_kills_the_whole_process_group() -> None:
    """A grandchild that holds the output pipe (as the app's worker does) is killed with its
    group: without that, collecting the output would wait the full ``KILL_TIMEOUT_S``."""
    script = (
        "import subprocess, sys, time\n"
        "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'])\n"
        "print('started', flush=True)\n"
        "time.sleep(120)\n"
    )
    start = time.monotonic()
    with pytest.raises(subprocess.TimeoutExpired):
        linux.run_bounded([sys.executable, "-c", script], timeout=3.0)
    assert time.monotonic() - start < linux.KILL_TIMEOUT_S / 2
    done = linux.run_bounded([sys.executable, "-c", "print('ok')"], timeout=60)
    assert (done.returncode, done.stdout) == (0, "ok\n")
