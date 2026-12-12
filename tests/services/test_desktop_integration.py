"""The AppImage's per-user desktop integration (Milestone 6 contract 4.5.3, 5.3, 6.4, 8.2;
``tinyh5.services.desktop_integration``).

Installed into a temporary ``XDG_DATA_HOME`` with a fake ``APPIMAGE`` and a recording runner in
place of ``subprocess.run`` (no desktop tool runs here): exactly the ten files of 4.5.3, the
desktop entry equal to ``packaging/linux/org.tinyh5.TinyH5.desktop`` apart from ``Exec`` and
``TryExec`` (quoted and escaped per the Desktop Entry specification), the MIME package equal to
``packaging/linux/org.tinyh5.TinyH5.xml``, the icons equal to ``tinyh5/resources/app``; the three
updaters (only those on ``PATH``, 30 s each) with the outside programs' environment (rule 93: from
a fake frozen Linux bundle, no bundle ``LD_LIBRARY_PATH``, ``QT_PLUGIN_PATH`` or ``_PYI_*``); a
second install changes nothing; the removal deletes them all and only them; no ``mimeapps.list``
anywhere; every text of 5.3, the exit codes off Linux and without ``APPIMAGE``. The committed
packaging files belong to another agent of an earlier wave; a test that compares with them skips
when they are missing (rule 91).
"""

from __future__ import annotations

import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from importlib.resources import files
from pathlib import Path
from typing import Any

import pytest

from tinyh5.services import desktop_integration as di
from tinyh5.services import runtime
from tinyh5.services.associations import APP_ID, LINUX_MIME_TYPES

REPO = Path(__file__).resolve().parents[2]
COMMITTED_DESKTOP = REPO / "packaging" / "linux" / "org.tinyh5.TinyH5.desktop"
COMMITTED_MIME = REPO / "packaging" / "linux" / "org.tinyh5.TinyH5.xml"
TOOLS = ("update-mime-database", "update-desktop-database", "gtk-update-icon-cache")
#: Without an icon cache only these run (the cache updater never creates one: gate 2 review).
DATABASE_TOOLS = TOOLS[:2]
NOT_FOUND = "Note: {tool} was not found; the file types appear after your next log-in."
FAILED = "Note: {tool} failed; the file types appear after your next log-in."


class Recorder:
    """Stands for ``subprocess.run``: records each call; ``codes`` gives return codes (or
    exceptions to raise) by tool name."""

    def __init__(self, codes: dict[str, int | BaseException] | None = None) -> None:
        self.calls: list[tuple[list[str], dict[str, Any]]] = []
        self.codes = codes or {}

    def __call__(self, argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        self.calls.append((list(argv), kwargs))
        outcome = self.codes.get(Path(argv[0]).name, 0)
        if isinstance(outcome, BaseException):
            raise outcome
        return subprocess.CompletedProcess(argv, outcome)

    def tools(self) -> list[str]:
        return [Path(argv[0]).name for argv, _ in self.calls]


def _committed(path: Path) -> str:
    if not path.is_file():
        pytest.skip(f"{path.relative_to(REPO)} is not committed yet (another agent's file)")
    return path.read_text(encoding="utf-8")


@pytest.fixture
def linux(monkeypatch: pytest.MonkeyPatch) -> None:
    """This process looks like Linux to the module (``sys.platform``)."""
    monkeypatch.setattr(sys, "platform", "linux")


@pytest.fixture
def tool_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A ``PATH`` holding only fake updater programs (never run: the runner records them)."""
    folder = tmp_path / "bin dir"
    folder.mkdir()
    for tool in TOOLS:
        program = folder / tool
        program.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        program.chmod(0o755)
    monkeypatch.setenv("PATH", str(folder))
    return folder


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A fresh ``XDG_DATA_HOME`` (with a space and a non-ASCII letter)."""
    folder = tmp_path / "data home Ü"
    monkeypatch.setenv(di.XDG_DATA_HOME_ENV, str(folder))
    return folder


@pytest.fixture
def appimage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A fake AppImage file named by ``APPIMAGE`` (as the AppImage runtime sets it)."""
    path = tmp_path / "Apps Ü" / "TinyH5-0-linux-x86_64.AppImage"
    path.parent.mkdir()
    path.write_bytes(b"\x7fELF fake")
    monkeypatch.setenv(di.APPIMAGE_ENV, str(path))
    return path


def _with_icon_cache(home: Path) -> Path:
    """An icon cache the user's desktop made earlier (``gtk-update-icon-cache`` then runs)."""
    cache = home / "icons" / "hicolor" / di.ICON_CACHE
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_bytes(b"a cache")
    return cache


def _relative(paths: list[Path], root: Path) -> list[str]:
    return [p.relative_to(root).as_posix() for p in paths]


EXPECTED_FILES = [
    f"applications/{APP_ID}.desktop",
    *(f"icons/hicolor/{n}x{n}/apps/{APP_ID}.png" for n in (16, 24, 32, 48, 64, 128, 256, 512)),
    f"mime/packages/{APP_ID}.xml",
]


def _all_files(root: Path) -> list[str]:
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())


# ---------------------------------------------------------------------------------------------
# the texts
# ---------------------------------------------------------------------------------------------
def test_names() -> None:
    assert di.DESKTOP_FILE == "org.tinyh5.TinyH5.desktop"
    assert di.MIME_FILE == "org.tinyh5.TinyH5.xml"
    assert di.ICON_SIZES == (16, 24, 32, 48, 64, 128, 256, 512)
    assert di.UPDATER_TIMEOUT_S == 30.0


def test_icon_sizes_are_the_application_icons() -> None:
    from tinyh5.ui.theme.app_icon import APP_ICON_SIZES

    assert di.ICON_SIZES == APP_ICON_SIZES
    folder = files("tinyh5.resources") / "app"
    for n in di.ICON_SIZES:
        assert (folder / f"tinyh5-{n}.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_the_appdir_entry_is_the_committed_file() -> None:
    """6.4: ``desktop_entry("tinyh5")`` is ``packaging/linux/org.tinyh5.TinyH5.desktop``."""
    assert di.desktop_entry("tinyh5") == _committed(COMMITTED_DESKTOP)


def test_the_entry_holds_the_texts_of_5_4_and_the_mime_types_of_6_4() -> None:
    lines = di.desktop_entry("tinyh5").splitlines()
    keys = dict(line.split("=", 1) for line in lines[1:])
    assert lines[0] == "[Desktop Entry]"
    assert keys == {
        "Type": "Application",
        "Name": "TinyH5",
        "GenericName": "HDF5 Viewer",
        "Comment": "Browse, inspect and plot HDF5 files of any size",
        "Exec": "tinyh5 %F",
        "TryExec": "tinyh5",
        "Icon": APP_ID,
        "Terminal": "false",
        "Categories": "Science;DataVisualization;Qt;",
        "MimeType": "".join(f"{mime};" for mime in LINUX_MIME_TYPES),
        "Keywords": "HDF5;h5;NetCDF;viewer;data;",
        "StartupWMClass": "TinyH5",
    }
    assert keys["MimeType"] == "application/x-hdf;application/x-hdf5;application/x-netcdf;"


def _unescape_string(value: str) -> str:
    """A Desktop Entry string value's escapes (``\\s \\n \\t \\r \\\\``) undone."""
    out: list[str] = []
    chars = iter(value)
    for ch in chars:
        if ch != "\\":
            out.append(ch)
            continue
        nxt = next(chars)
        out.append({"s": " ", "n": "\n", "t": "\t", "r": "\r", "\\": "\\"}[nxt])
    return "".join(out)


def _exec_arguments(value: str) -> list[str]:
    """``Exec``'s arguments as a launcher reads them: string escapes, then quoting (``\\``
    before ``"``, `````, ``$``, ``\\`` inside quotes), then ``%%`` as a literal percent."""
    text = _unescape_string(value)
    args: list[str] = []
    current: list[str] = []
    quoted = False
    started = False
    chars = iter(text)
    for ch in chars:
        if quoted:
            if ch == "\\":
                nxt = next(chars)
                assert nxt in '"`$\\', f"bad escape \\{nxt} in {value!r}"
                current.append(nxt)
            elif ch == '"':
                quoted = False
            else:
                current.append(ch)
        elif ch == '"':
            quoted = started = True
        elif ch == " ":
            if started:
                args.append("".join(current))
            current, started = [], False
        else:
            assert ch not in '"`$\\', f"reserved {ch!r} outside quotes in {value!r}"
            current.append(ch)
            started = True
    assert not quoted, f"unterminated quote in {value!r}"
    if started:
        args.append("".join(current))
    return [arg.replace("%%", "%") if arg != "%F" else arg for arg in args]


@pytest.mark.parametrize(
    "path",
    [
        "/home/u/Applications/TinyH5-0.1-linux-x86_64.AppImage",
        "/home/u/My Apps Ü/TinyH5.AppImage",
        '/home/u/a"b/Tiny`H5$HOME.AppImage',
        "/home/u/back\\slash/100%/TinyH5.AppImage",
    ],
)
def test_an_appimage_path_is_quoted_per_the_desktop_entry_spec(path: str) -> None:
    """6.4: ``Exec="<path>" %F`` and ``TryExec=<path>``; a launcher recovers the exact path."""
    entry = di.desktop_entry(path)
    keys = dict(line.split("=", 1) for line in entry.splitlines()[1:])
    assert keys["Exec"].startswith('"')
    assert _exec_arguments(keys["Exec"]) == [path, "%F"]
    assert _unescape_string(keys["TryExec"]) == path
    assert "\n" not in keys["TryExec"]


def test_only_exec_and_tryexec_differ_from_the_committed_entry() -> None:
    committed = _committed(COMMITTED_DESKTOP).splitlines()
    mine = di.desktop_entry("/opt/x y/TinyH5.AppImage").splitlines()
    assert len(mine) == len(committed)
    differ = [a.split("=", 1)[0] for a, b in zip(mine, committed, strict=True) if a != b]
    assert differ == ["Exec", "TryExec"]


def test_the_mime_package_is_the_committed_file() -> None:
    assert di.mime_package() == _committed(COMMITTED_MIME)


def test_the_mime_package_defines_exactly_6_4() -> None:
    """``application/x-hdf5`` (comment, sub-class of ``application/x-hdf``, ``*.he5``, no
    magic) and a ``*.nc4`` glob for ``application/x-netcdf``; nothing else."""
    ns = "{http://www.freedesktop.org/standards/shared-mime-info}"
    root = ET.fromstring(di.mime_package().encode())  # noqa: S314  (our own text)
    assert root.tag == f"{ns}mime-info"
    types = {t.get("type"): t for t in root}
    assert list(types) == ["application/x-hdf5", "application/x-netcdf"]
    hdf5 = types["application/x-hdf5"]
    assert [(c.tag.removeprefix(ns), c.attrib, c.text) for c in hdf5] == [
        ("comment", {}, "HDF5 file"),
        ("sub-class-of", {"type": "application/x-hdf"}, None),
        ("glob", {"pattern": "*.he5"}, None),
    ]
    netcdf = types["application/x-netcdf"]
    assert [(c.tag.removeprefix(ns), c.attrib) for c in netcdf] == [("glob", {"pattern": "*.nc4"})]
    assert root.find(f".//{ns}magic") is None


def test_data_home_follows_the_xdg_rules(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    default = Path.home() / ".local" / "share"
    monkeypatch.setenv(di.XDG_DATA_HOME_ENV, str(tmp_path))
    assert di.data_home() == tmp_path
    monkeypatch.setenv(di.XDG_DATA_HOME_ENV, "relative/share")  # invalid: ignored
    assert di.data_home() == default
    monkeypatch.setenv(di.XDG_DATA_HOME_ENV, "")
    assert di.data_home() == default
    monkeypatch.delenv(di.XDG_DATA_HOME_ENV)
    assert di.data_home() == default
    assert di.data_home({di.XDG_DATA_HOME_ENV: str(tmp_path)}) == tmp_path


# ---------------------------------------------------------------------------------------------
# install and remove
# ---------------------------------------------------------------------------------------------
@pytest.mark.usefixtures("linux")
def test_install_writes_exactly_the_files_and_runs_the_updaters(
    tmp_path: Path, home: Path, tool_dir: Path
) -> None:
    runner = Recorder()
    target = tmp_path / "Apps Ü" / "TinyH5.AppImage"
    written = di.install(target, run=runner)
    assert _relative(written, home) == EXPECTED_FILES
    assert _all_files(home) == sorted(EXPECTED_FILES)
    desktop = (home / "applications" / di.DESKTOP_FILE).read_text(encoding="utf-8")
    assert desktop == di.desktop_entry(str(target))
    icons = files("tinyh5.resources") / "app"
    for n, path in zip(di.ICON_SIZES, di.icon_files(home), strict=True):
        assert path.read_bytes() == (icons / f"tinyh5-{n}.png").read_bytes()
    mime = home / "mime" / "packages" / di.MIME_FILE
    assert mime.read_text(encoding="utf-8") == di.mime_package()
    if os.name == "posix":
        assert {p.stat().st_mode & 0o777 for p in written} == {0o644}
    # the updaters, in order, each for its folder, 30 s, no input; no icon cache is created
    assert runner.tools() == list(DATABASE_TOOLS)
    argv = [call[0] for call in runner.calls]
    assert argv == [
        [str(tool_dir / TOOLS[0]), str(home / "mime")],
        [str(tool_dir / TOOLS[1]), str(home / "applications")],
    ]
    for _argv, kwargs in runner.calls:
        assert kwargs["timeout"] == 30.0
        assert kwargs["check"] is False
        assert kwargs["stdin"] == subprocess.DEVNULL
    # never a default: no mimeapps.list anywhere below the test's folder
    assert not list(tmp_path.rglob("mimeapps.list"))


@pytest.mark.usefixtures("linux")
def test_a_second_install_changes_nothing(home: Path, tool_dir: Path, tmp_path: Path) -> None:
    target = tmp_path / "TinyH5.AppImage"
    first = di.install(target, run=Recorder())
    stamps = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in first}
    second = di.install(target, run=Recorder())
    assert second == first
    assert {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in second} == stamps
    assert _all_files(home) == sorted(EXPECTED_FILES)


@pytest.mark.usefixtures("linux")
def test_a_moved_appimage_rewrites_only_its_entry(
    home: Path, tool_dir: Path, tmp_path: Path
) -> None:
    di.install(tmp_path / "old" / "TinyH5.AppImage", run=Recorder())
    di.install(tmp_path / "new place" / "TinyH5.AppImage", run=Recorder())
    text = (home / "applications" / di.DESKTOP_FILE).read_text(encoding="utf-8")
    # a Desktop Entry string value doubles each backslash (a Windows host's temporary path)
    moved = str(tmp_path / "new place" / "TinyH5.AppImage").replace("\\", "\\\\")
    assert f"TryExec={moved}\n" in text
    assert _all_files(home) == sorted(EXPECTED_FILES)


@pytest.mark.usefixtures("linux")
def test_remove_deletes_them_all_and_only_them(home: Path, tool_dir: Path, tmp_path: Path) -> None:
    di.install(tmp_path / "TinyH5.AppImage", run=Recorder())
    others = [
        home / "applications" / "other.desktop",
        home / "icons" / "hicolor" / "16x16" / "apps" / "other.png",
        home / "mime" / "packages" / "other.xml",
        home / "applications" / "mimeinfo.cache",  # an updater's output stays theirs
    ]
    for path in others:
        path.write_text("other\n", encoding="utf-8")
    runner = Recorder()
    removed = di.remove(run=runner)
    assert _relative(removed, home) == EXPECTED_FILES
    assert _all_files(home) == sorted(p.relative_to(home).as_posix() for p in others)
    assert runner.tools() == list(DATABASE_TOOLS)  # the databases forget TinyH5 again
    again = Recorder()
    assert di.remove(run=again) == []
    assert again.calls == []  # nothing was there: nothing to refresh
    assert di.remove(home=tmp_path / "never", run=again) == []


@pytest.mark.usefixtures("linux")
def test_only_updaters_on_path_run(
    home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "some bin"
    folder.mkdir()
    program = folder / TOOLS[1]
    program.write_text("#!/bin/sh\n", encoding="utf-8")
    program.chmod(0o755)
    monkeypatch.setenv("PATH", str(folder))
    runner = Recorder()
    di.install(tmp_path / "TinyH5.AppImage", run=runner)
    assert runner.tools() == [TOOLS[1]]


@pytest.mark.usefixtures("linux")
def test_no_icon_cache_is_created_and_none_is_left_behind(
    home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Gate 2 review: GTK trusts ``icon-theme.cache`` while it is not older than the hicolor
    folder (it ignores the size folders), so a cache TinyH5 created would hide icons other
    programs add later and outlive the removal. Without one, ``gtk-update-icon-cache`` never
    runs (and a missing one is no note); the hicolor folder's time is renewed when icons were
    written or removed, and left alone when nothing changed."""
    empty = tmp_path / "empty bin"
    empty.mkdir()
    monkeypatch.setenv("PATH", str(empty))
    monkeypatch.setenv(di.APPIMAGE_ENV, str(tmp_path / "TinyH5.AppImage"))
    (tmp_path / "TinyH5.AppImage").write_bytes(b"\x7fELF")
    hicolor = home / "icons" / "hicolor"
    assert di.run_cli("install") == 0
    out, _err = capsys.readouterr()
    assert _lines(out)[1:] == [NOT_FOUND.format(tool=tool) for tool in DATABASE_TOOLS]
    assert not (hicolor / di.ICON_CACHE).exists()
    tools = tmp_path / "bin"
    tools.mkdir()
    for tool in TOOLS:
        (tools / tool).write_text("#!/bin/sh\n", encoding="utf-8")
        (tools / tool).chmod(0o755)
    monkeypatch.setenv("PATH", str(tools))
    old = 1_000_000_000
    os.utime(hicolor, (old, old))
    runner = Recorder()
    di.install(tmp_path / "TinyH5.AppImage", run=runner)  # nothing changed
    assert hicolor.stat().st_mtime == old
    assert runner.tools() == list(DATABASE_TOOLS)
    di.icon_files(home)[3].write_bytes(b"damaged")
    os.utime(hicolor, (old, old))
    di.install(tmp_path / "TinyH5.AppImage", run=runner)  # one icon repaired
    assert hicolor.stat().st_mtime > old
    os.utime(hicolor, (old, old))
    assert len(di.remove(run=runner)) == 10
    assert hicolor.stat().st_mtime > old
    assert not (hicolor / di.ICON_CACHE).exists()
    assert "gtk-update-icon-cache" not in runner.tools()


@pytest.mark.usefixtures("linux")
def test_an_existing_icon_cache_is_outdated_first_then_refreshed(
    home: Path, tool_dir: Path, tmp_path: Path
) -> None:
    """With a cache the user's desktop made, the hicolor folder's time is renewed before
    ``gtk-update-icon-cache -f -t`` runs (so GTK ignores the old cache even when the updater
    fails or is missing), on install and on removal."""
    cache = _with_icon_cache(home)
    hicolor = cache.parent
    old = 1_000_000_000
    seen: list[float] = []

    class Watching(Recorder):
        def __call__(self, argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
            if Path(argv[0]).name == TOOLS[2]:
                seen.append(hicolor.stat().st_mtime)
            return super().__call__(argv, **kwargs)

    for action in ("install", "remove"):
        os.utime(cache, (old, old))
        os.utime(hicolor, (old, old))
        runner = Watching()
        if action == "install":
            di.install(tmp_path / "TinyH5.AppImage", run=runner)
        else:
            di.remove(run=runner)
        assert runner.tools() == list(TOOLS)
        assert runner.calls[2][0] == [str(tool_dir / TOOLS[2]), "-f", "-t", str(hicolor)]
        assert seen[-1] > cache.stat().st_mtime  # the old cache counts as outdated
    assert cache.read_bytes() == b"a cache"  # refreshed by the tool, never written by TinyH5


@pytest.mark.usefixtures("linux")
def test_an_appimage_path_that_is_not_utf8_fails_cleanly(
    home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Gate 2 (d): a folder name in another encoding reaches Python with surrogate escapes; a
    desktop entry is UTF-8, so the option fails with its error line (exit 1), not a traceback,
    and writes nothing."""
    # what os.fsdecode gives on Linux for the byte 0xFC (UTF-8 with surrogate escapes); spelt
    # out because a Windows host decodes file names strictly (they are UTF-16 there)
    bad = (
        str(tmp_path) + "/Pr" + b"\xfc".decode("utf-8", "surrogateescape") + "fung/TinyH5.AppImage"
    )
    monkeypatch.setenv(di.APPIMAGE_ENV, bad)
    real_isfile = os.path.isfile
    monkeypatch.setattr(os.path, "isfile", lambda p: p == bad or real_isfile(p))
    with pytest.raises(UnicodeError, match="not UTF-8"):
        di.install(Path(bad), run=Recorder())
    runner = Recorder()
    assert di.run_cli("install", run=runner) == 1
    out, err = capsys.readouterr()
    assert out == ""
    expected = (
        "Desktop integration failed: the AppImage's path is not UTF-8 text, which a desktop "
        "entry needs; move the AppImage to a folder whose name is UTF-8 and run this option again"
    )
    assert _lines(err) == [expected]
    assert not home.exists()
    assert runner.calls == []


@pytest.fixture
def frozen_linux(monkeypatch: pytest.MonkeyPatch) -> Path:
    """A fake frozen Linux bundle: the bootloader's ``LD_LIBRARY_PATH`` (bundle first, the
    original kept in ``LD_LIBRARY_PATH_ORIG``), the runtime hook's ``QT_PLUGIN_PATH`` and a
    ``_PYI_*`` variable in this process's environment."""
    root = Path("/opt/TinyH5 bundle/usr/lib/tinyh5/_internal")
    monkeypatch.setattr(runtime, "is_frozen", lambda: True)
    monkeypatch.setattr(runtime, "bundle_root", lambda: root)
    monkeypatch.setenv("LD_LIBRARY_PATH", f"{root}:/usr/lib/user")
    monkeypatch.setenv("LD_LIBRARY_PATH_ORIG", "/usr/lib/user")
    monkeypatch.setenv("QT_PLUGIN_PATH", f"{root}/PySide6/Qt/plugins")
    monkeypatch.setenv("_PYI_APPLICATION_HOME_DIR", str(root))
    monkeypatch.setenv(runtime.PYI_RESET_ENV, "1")
    return root


@pytest.mark.usefixtures("linux", "frozen_linux")
def test_the_updaters_get_the_outside_programs_environment(
    home: Path, tool_dir: Path, tmp_path: Path
) -> None:
    """Rule 93: from a frozen app the updaters run with ``runtime.external_environ()``: the
    user's ``LD_LIBRARY_PATH``, no bundle plugin path, no bootloader variable."""
    _with_icon_cache(home)  # all three updaters run
    runner = Recorder()
    di.install(tmp_path / "TinyH5.AppImage", run=runner)
    removal = Recorder()
    di.remove(run=removal)
    for _argv, kwargs in [*runner.calls, *removal.calls]:
        env = kwargs["env"]
        assert env["LD_LIBRARY_PATH"] == "/usr/lib/user"
        assert "LD_LIBRARY_PATH_ORIG" not in env
        assert "QT_PLUGIN_PATH" not in env
        assert not [k for k in env if k.startswith("_PYI_")]
        assert runtime.PYI_RESET_ENV not in env
        assert env["PATH"] == str(tool_dir)
    assert len(runner.calls) == len(removal.calls) == 3


@pytest.mark.usefixtures("linux")
def test_from_source_the_updaters_get_this_environment(
    home: Path, tool_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LD_LIBRARY_PATH", "/usr/lib/mine")
    monkeypatch.setattr(runtime, "is_frozen", lambda: False)
    runner = Recorder()
    di.install(tmp_path / "TinyH5.AppImage", run=runner)
    assert {kwargs["env"]["LD_LIBRARY_PATH"] for _argv, kwargs in runner.calls} == {"/usr/lib/mine"}


# ---------------------------------------------------------------------------------------------
# the command line (5.3)
# ---------------------------------------------------------------------------------------------
def _lines(text: str) -> list[str]:
    return text.splitlines()


@pytest.mark.usefixtures("linux", "tool_dir")
def test_run_cli_install_and_remove_print_5_3(
    home: Path, appimage: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _with_icon_cache(home)
    runner = Recorder()
    assert di.run_cli("install", run=runner) == 0
    out, err = capsys.readouterr()
    added = (
        f"Added TinyH5 to your applications and file types (10 files under {home}). It will "
        'open .h5, .hdf5 and .he5 files when you choose it in "Open With"; your desktop '
        "decides the default."
    )
    assert _lines(out) == [added]
    assert err == ""
    assert (home / "applications" / di.DESKTOP_FILE).read_text(encoding="utf-8") == (
        di.desktop_entry(str(appimage))
    )
    assert di.run_cli("remove", run=runner) == 0
    out, err = capsys.readouterr()
    assert _lines(out) == ["Removed TinyH5's desktop integration (10 files)."]
    assert di.run_cli("remove", run=runner) == 0
    out, err = capsys.readouterr()
    assert _lines(out) == ["TinyH5's desktop integration was not installed."]
    assert err == ""
    assert runner.tools() == [*TOOLS, *TOOLS]


@pytest.mark.usefixtures("linux", "appimage")
def test_run_cli_notes_missing_and_failing_updaters(
    home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """5.3: an updater that is missing or fails adds a note; the exit code stays 0."""
    _with_icon_cache(home)
    empty = tmp_path / "empty bin"
    empty.mkdir()
    monkeypatch.setenv("PATH", str(empty))
    assert di.run_cli("install", run=Recorder()) == 0
    out, _err = capsys.readouterr()
    assert _lines(out)[1:] == [NOT_FOUND.format(tool=tool) for tool in TOOLS]
    folder = tmp_path / "bin"
    folder.mkdir()
    for tool in TOOLS:
        (folder / tool).write_text("#!/bin/sh\n", encoding="utf-8")
        (folder / tool).chmod(0o755)
    monkeypatch.setenv("PATH", str(folder))
    runner = Recorder(
        {
            TOOLS[0]: 1,
            TOOLS[1]: subprocess.TimeoutExpired(TOOLS[1], 30.0),
            TOOLS[2]: OSError(8, "Exec format error"),
        }
    )
    assert di.run_cli("remove", run=runner) == 0
    out, _err = capsys.readouterr()
    assert _lines(out) == [
        "Removed TinyH5's desktop integration (10 files).",
        *(FAILED.format(tool=tool) for tool in TOOLS),
    ]


@pytest.mark.parametrize(
    ("platform", "name"),
    [("darwin", "macOS"), ("win32", "Windows"), ("freebsd14", "freebsd14")],
)
@pytest.mark.parametrize("action", ["install", "remove"])
@pytest.mark.usefixtures("appimage")
def test_run_cli_is_for_linux_only(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    platform: str,
    name: str,
    action: Any,
) -> None:
    monkeypatch.setattr(sys, "platform", platform)
    runner = Recorder()
    assert di.run_cli(action, run=runner) == 2
    out, err = capsys.readouterr()
    assert out == ""
    assert _lines(err) == [
        f"Desktop integration is for Linux; on {name} the installer registers TinyH5."
    ]
    assert runner.calls == []


@pytest.mark.usefixtures("linux")
@pytest.mark.parametrize("value", [None, "", "relative/TinyH5.AppImage", "missing"])
def test_install_needs_the_appimage(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    home: Path,
    tmp_path: Path,
    value: str | None,
) -> None:
    """5.3: without ``APPIMAGE`` naming an existing file (run from source, or from an extracted
    tree) the install refuses with exit 2 and writes nothing."""
    if value is None:
        monkeypatch.delenv(di.APPIMAGE_ENV, raising=False)
    elif value == "missing":
        monkeypatch.setenv(di.APPIMAGE_ENV, str(tmp_path / "gone.AppImage"))
    else:
        monkeypatch.setenv(di.APPIMAGE_ENV, value)
    assert di.run_cli("install", run=Recorder()) == 2
    out, err = capsys.readouterr()
    assert out == ""
    assert _lines(err) == [
        "Desktop integration is for the TinyH5 AppImage: run this option from the AppImage itself."
    ]
    assert not home.exists()


@pytest.mark.usefixtures("linux", "appimage", "tool_dir")
def test_a_file_that_cannot_be_written_is_an_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    blocker = tmp_path / "a file"
    blocker.write_text("x", encoding="utf-8")
    monkeypatch.setenv(di.XDG_DATA_HOME_ENV, str(blocker))  # a file where a folder must go
    assert di.run_cli("install", run=Recorder()) == 1
    out, err = capsys.readouterr()
    assert out == ""
    assert err.startswith("Desktop integration failed: ")


def test_the_module_imports_no_qt() -> None:
    """R6 at run time: a fresh interpreter importing the module loads no Qt, h5py or NumPy."""
    probe = (
        "import sys\n"
        "import tinyh5.services.desktop_integration\n"
        "heavy = sorted(m for m in ('PySide6', 'h5py', 'numpy') if m in sys.modules)\n"
        "print('RESULT', ','.join(heavy) or '-')\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
        cwd=REPO,
    )
    assert done.returncode == 0, done.stderr
    assert "RESULT -" in done.stdout


def test_the_unescape_helper_reads_what_the_spec_writes() -> None:
    """The test's own reader: ``\\\\`` is one backslash, ``\\s`` a space."""
    assert _unescape_string("a\\sb\\\\c\\n") == "a b\\c\n"
    assert _exec_arguments('"/x y/a\\\\"b" %F') == ['/x y/a"b', "%F"]
