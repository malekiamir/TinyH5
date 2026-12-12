"""Gate 2 (d) of Milestone 6 (contract section 9, 4.5.3, 5.3, 6.4): the AppImage's desktop
integration into a temporary ``XDG_DATA_HOME``.

Install writes exactly the ten files of 4.5.3 (written out literally here, not taken from the
module), a second install changes nothing, remove deletes them all and nothing else, and the
installed ``.desktop`` equals ``packaging/linux/org.tinyh5.TinyH5.desktop`` except ``Exec`` and
``TryExec``, which name the AppImage. The entry is decoded with this file's own reading of the
Desktop Entry specification (string escapes first, then the ``Exec`` quoting rules), so the
module's writer is checked against an independent reader. Adversarial cases: paths with every
reserved character, a newline that must not inject a key, a moved AppImage, a damaged file, a
user's own files beside ours, a path that is not UTF-8, the files ``ship.linux``'s smoke test
expects, and the real ``app.main`` entry in a fresh interpreter that plays a frozen Linux
AppImage, with fake updaters on ``PATH`` that record their arguments and environment (rule 93).
Where the real desktop tools exist (Linux CI), they validate and register the entry.
"""

from __future__ import annotations

import json
import os
import shutil
import stat
import struct
import subprocess
import sys
import textwrap
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from tinyh5.services import desktop_integration as di

REPO = Path(__file__).resolve().parents[2]
SCRIPTS = REPO / "scripts"
COMMITTED_DESKTOP = REPO / "packaging" / "linux" / "org.tinyh5.TinyH5.desktop"
COMMITTED_MIME = REPO / "packaging" / "linux" / "org.tinyh5.TinyH5.xml"
ICON_SOURCE = REPO / "tinyh5" / "resources" / "app"

SIZES = (16, 24, 32, 48, 64, 128, 256, 512)
#: Contract 4.5.3, written out: the desktop entry, eight hicolor icons and the MIME package.
DESKTOP_REL = "applications/org.tinyh5.TinyH5.desktop"
MIME_REL = "mime/packages/org.tinyh5.TinyH5.xml"
ICON_RELS = tuple(f"icons/hicolor/{n}x{n}/apps/org.tinyh5.TinyH5.png" for n in SIZES)
EXPECTED = frozenset({DESKTOP_REL, MIME_REL, *ICON_RELS})
TOOLS = ("update-mime-database", "update-desktop-database", "gtk-update-icon-cache")
#: Contract 4.5.3 as amended by gate 2's review: gtk-update-icon-cache runs only when the hicolor
#: folder already holds icon-theme.cache (TinyH5 never creates one); these always run.
DATABASE_TOOLS = TOOLS[:2]
ICON_CACHE_REL = "icons/hicolor/icon-theme.cache"

#: Contract 5.3, written out.
NOT_FOUND = "Note: {tool} was not found; the file types appear after your next log-in."
INSTALLED = (
    "Added TinyH5 to your applications and file types ({n} files under {home}). It will open "
    '.h5, .hdf5 and .he5 files when you choose it in "Open With"; your desktop decides the '
    "default."
)
REMOVED = "Removed TinyH5's desktop integration ({n} files)."
NOT_INSTALLED = "TinyH5's desktop integration was not installed."
NOT_APPIMAGE = (
    "Desktop integration is for the TinyH5 AppImage: run this option from the AppImage itself."
)

POSIX = pytest.mark.skipif(sys.platform == "win32", reason="POSIX file modes and sh scripts")
ENV_PREFIXES = ("XDG_", "APPIMAGE")


# ---------------------------------------------------------------------------------------------
# an independent reader of the Desktop Entry specification (1.5)
# ---------------------------------------------------------------------------------------------
_STRING_ESCAPES = {"s": " ", "n": "\n", "t": "\t", "r": "\r", "\\": "\\"}
#: Characters that force an Exec argument into double quotes (spec, "The Exec key").
_RESERVED = set(" \t\n\"'\\><~|&;$*?#()`")


def unescape_string(value: str) -> str:
    """A value of type string: ``\\s``, ``\\n``, ``\\t``, ``\\r`` and ``\\\\`` resolved."""
    out: list[str] = []
    i = 0
    while i < len(value):
        char = value[i]
        if char == "\\" and i + 1 < len(value) and value[i + 1] in _STRING_ESCAPES:
            out.append(_STRING_ESCAPES[value[i + 1]])
            i += 2
        else:
            assert char != "\\", f"a lone backslash in a string value: {value!r}"
            out.append(char)
            i += 1
    return "".join(out)


def split_exec(raw: str) -> list[str]:
    """The program and arguments of an ``Exec`` value as a launcher reads it: string escapes
    first, then the quoting rules (inside double quotes ``"``, `````, ``$`` and ``\\`` take a
    backslash; no field code inside a quoted argument; ``%%`` is a literal percent). Field codes
    outside quotes stay as written (``%F``)."""
    value = unescape_string(raw)
    args: list[str] = []
    i, n = 0, len(value)
    while i < n:
        if value[i] == " ":
            i += 1
            continue
        if value[i] == '"':
            i += 1
            buf: list[str] = []
            while True:
                assert i < n, f"an unterminated quoted argument in {raw!r}"
                char = value[i]
                if char == "\\":
                    assert i + 1 < n, f"a backslash ends {raw!r}"
                    assert value[i + 1] in '"`$\\', f"a bad escape in {raw!r}"
                    buf.append(value[i + 1])
                    i += 2
                    continue
                if char == '"':
                    i += 1
                    break
                assert char not in "`$", f"an unescaped {char!r} inside quotes in {raw!r}"
                buf.append(char)
                i += 1
            assert i >= n or value[i] == " ", f"text right after a closing quote in {raw!r}"
            text = "".join(buf)
            assert "%" not in text.replace("%%", ""), f"a field code inside quotes in {raw!r}"
            args.append(text.replace("%%", "%"))
        else:
            start = i
            while i < n and value[i] != " ":
                assert value[i] not in _RESERVED, f"reserved {value[i]!r} unquoted in {raw!r}"
                i += 1
            args.append(value[start:i])
    return args


def parse_entry(text: str) -> list[tuple[str, str]]:
    """The ``key=value`` lines of a one-group desktop entry, in order (no duplicates)."""
    lines = text.split("\n")
    assert lines[-1] == "", "the entry must end with a newline"
    lines = lines[:-1]
    assert lines[0] == "[Desktop Entry]", lines[:1]
    pairs: list[tuple[str, str]] = []
    for line in lines[1:]:
        assert line, "an empty line"
        assert not line.startswith(("#", "[")), f"unexpected line {line!r}"
        key, sep, value = line.partition("=")
        assert sep, f"not a key=value line: {line!r}"
        assert key, f"no key: {line!r}"
        assert key == key.strip(), f"spaces around the key: {line!r}"
        pairs.append((key, value))
    keys = [k for k, _ in pairs]
    assert len(keys) == len(set(keys)), f"duplicate keys: {keys}"
    return pairs


def png_size(data: bytes) -> tuple[int, int]:
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    assert data[12:16] == b"IHDR"
    width, height = struct.unpack(">II", data[16:24])
    return width, height


@pytest.mark.parametrize(
    "raw",
    [
        '"/a b/$x/TinyH5" %F',  # $ inside quotes needs a backslash
        '"/a/`id`/TinyH5" %F',  # so does a backtick
        "/a;b/TinyH5 %F",  # a reserved character outside quotes
        '"/a/%F/TinyH5" %F',  # a field code inside quotes
        '"/a/\\b/TinyH5" %F',  # a lone backslash (no string escape)
        '"/a/TinyH5 %F',  # an unterminated quote
        '"/a/TinyH5"x %F',  # text glued to the closing quote
    ],
)
def test_the_reader_rejects_what_the_spec_forbids(raw: str) -> None:
    """This file's reader is strict, so a writer that gets the quoting wrong cannot pass."""
    with pytest.raises(AssertionError):
        split_exec(raw)


def test_the_reader_reads_the_specs_own_examples() -> None:
    assert split_exec("tinyh5 %F") == ["tinyh5", "%F"]
    assert split_exec('"/a b/TinyH5" %F') == ["/a b/TinyH5", "%F"]
    # four backslashes in the file are one in the argument (spec: string escape, then quoting)
    assert split_exec('"/a/\\\\\\\\x" %F') == ["/a/\\x", "%F"]
    assert split_exec('"/a/\\\\$HOME/\\\\"q\\\\"/100%%" %F') == ['/a/$HOME/"q"/100%', "%F"]
    assert unescape_string("a\\sb\\\\c\\td") == "a b\\c\td"


# ---------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------
class Recorder:
    """``subprocess.run``'s stand-in: records each updater call, runs nothing."""

    def __init__(self, returncode: int = 0) -> None:
        self.calls: list[tuple[list[str], dict[str, Any]]] = []
        self.returncode = returncode

    def __call__(self, argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        self.calls.append(([str(a) for a in argv], kwargs))
        return subprocess.CompletedProcess(argv, self.returncode)


def files_below(root: Path) -> set[str]:
    return {p.relative_to(root).as_posix() for p in root.rglob("*") if not p.is_dir()}


def snapshot(root: Path) -> dict[str, tuple[str, bytes | None, int, int, int]]:
    """Every entry below ``root``: kind, bytes (files), mode, mtime_ns, inode."""
    out: dict[str, tuple[str, bytes | None, int, int, int]] = {}
    for path in sorted(root.rglob("*")):
        info = path.lstat()
        kind = "dir" if path.is_dir() else "file"
        data = path.read_bytes() if kind == "file" else None
        out[path.relative_to(root).as_posix()] = (
            kind,
            data,
            info.st_mode,
            info.st_mtime_ns,
            info.st_ino,
        )
    return out


def make_appimage(folder: Path, name: str = "TinyH5-0.1.0-linux-x86_64.AppImage") -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_bytes(b"\x7fELF fake AppImage\n")
    if sys.platform != "win32":
        path.chmod(0o755)
    return path


def check_entry(text: str, appimage: str) -> None:
    """The installed entry: the committed entry's lines in order, except ``Exec`` (the
    AppImage path then ``%F``) and ``TryExec`` (the AppImage path)."""
    committed = parse_entry(COMMITTED_DESKTOP.read_text(encoding="utf-8"))
    installed = parse_entry(text)
    assert [k for k, _ in installed] == [k for k, _ in committed]
    for (key, value), (_, mine) in zip(committed, installed, strict=True):
        if key == "Exec":
            assert split_exec(value) == ["tinyh5", "%F"]
            assert split_exec(mine) == [appimage, "%F"], mine
        elif key == "TryExec":
            assert unescape_string(mine) == appimage, mine
        else:
            assert mine == value, key


@pytest.fixture
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in list(os.environ):
        if name.startswith(ENV_PREFIXES):
            monkeypatch.delenv(name, raising=False)


@pytest.fixture
def linux(monkeypatch: pytest.MonkeyPatch, clean_env: None) -> None:
    """``run_cli`` reads ``sys.platform`` when it runs; play Linux (POSIX hosts only)."""
    monkeypatch.setattr(sys, "platform", "linux")


@pytest.fixture
def tool_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Three executables named as the updaters, alone on ``PATH`` (never run: a recorder runs
    in their place)."""
    folder = tmp_path / "tools"
    folder.mkdir()
    for tool in TOOLS:
        path = folder / tool
        path.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        path.chmod(0o755)
    monkeypatch.setenv("PATH", str(folder))
    return folder


# ---------------------------------------------------------------------------------------------
# install
# ---------------------------------------------------------------------------------------------
@POSIX
def test_install_writes_exactly_the_files_of_4_5_3(tmp_path: Path, tool_dir: Path) -> None:
    home = tmp_path / "xdg data"
    appimage = make_appimage(tmp_path / "Apps Ü $HOME")
    run = Recorder()
    written = di.install(appimage, home=home, run=run)
    assert len(written) == len(EXPECTED) == 10
    assert {p.relative_to(home).as_posix() for p in written} == EXPECTED
    # nothing else below the data home: no temporary file, no mimeapps.list (rule 86)
    assert files_below(home) == EXPECTED
    for rel in EXPECTED:
        mode = stat.S_IMODE((home / rel).stat().st_mode)
        assert mode == 0o644, (rel, oct(mode))
    # the updaters of 4.5.3, in order, each bounded and with the outside environment; with no
    # icon cache there, none is created (amended 4.5.3)
    assert [argv for argv, _ in run.calls] == [
        [str(tool_dir / "update-mime-database"), str(home / "mime")],
        [str(tool_dir / "update-desktop-database"), str(home / "applications")],
    ]
    assert not (home / ICON_CACHE_REL).exists()
    for _, kwargs in run.calls:
        assert kwargs.get("timeout") == 30
        assert isinstance(kwargs.get("env"), dict)


def test_the_installed_files_hold_the_committed_bytes(tmp_path: Path) -> None:
    home = tmp_path / "xdg"
    appimage = make_appimage(tmp_path / "Apps Ü")
    di.install(appimage, home=home, run=Recorder())
    for size, rel in zip(SIZES, ICON_RELS, strict=True):
        data = (home / rel).read_bytes()
        assert data == (ICON_SOURCE / f"tinyh5-{size}.png").read_bytes(), rel
        assert png_size(data) == (size, size), rel
    assert (home / MIME_REL).read_bytes() == COMMITTED_MIME.read_bytes()
    text = (home / DESKTOP_REL).read_bytes().decode("utf-8")
    check_entry(text, str(appimage))


def test_the_linux_smoke_checks_the_same_files(tmp_path: Path) -> None:
    """``ship.linux.smoke`` (W2-C) checks ``INTEGRATION_FILES`` after the AppImage's
    ``--install-desktop-integration`` (W2-A): both must name the files 4.5.3 lists."""
    if str(SCRIPTS) not in sys.path:
        sys.path.insert(0, str(SCRIPTS))
    from ship import linux

    home = tmp_path / "xdg"
    written = di.install(make_appimage(tmp_path / "a"), home=home, run=Recorder())
    assert set(linux.INTEGRATION_FILES) == EXPECTED
    assert {p.relative_to(home).as_posix() for p in written} == set(linux.INTEGRATION_FILES)
    # the smoke test reads the menu entry first: INTEGRATION_FILES[0] is the .desktop file
    assert linux.INTEGRATION_FILES[0] == DESKTOP_REL


# Paths an AppImage may live at: every reserved character of the Exec rules, the four that take
# a backslash inside quotes, a literal percent that looks like a field code, a tab, a newline
# that must not start a new key, and non-ASCII letters.
WEIRD_PATHS = (
    "/home/u/TinyH5-0.1.0-linux-x86_64.AppImage",
    "/home/u/My Apps/TinyH5.AppImage",
    '/home/u/say "hi"/TinyH5.AppImage',
    "/home/u/`id`/TinyH5.AppImage",
    "/home/u/$HOME/${PATH}/TinyH5.AppImage",
    "/home/u/back\\slash\\\\two/TinyH5.AppImage",
    "/home/u/100%F %u %%/TinyH5.AppImage",
    "/home/u/it's;a#b=c&d|e<f>g*h?i(j)k~/TinyH5.AppImage",
    "/home/u/tab\there/TinyH5.AppImage",
    "/home/u/x\nTerminal=true\nExec=evil/TinyH5.AppImage",
    "/home/u/cr\rhere/TinyH5.AppImage",
    "/home/u/Prüfung Ü ß 日本/TinyH5.AppImage",
    "/home/u/\\s\\n\\t/TinyH5.AppImage",
)


@pytest.mark.parametrize("path", WEIRD_PATHS)
def test_exec_and_tryexec_name_any_appimage_path_exactly(path: str) -> None:
    """The entry for any path decodes back to that path (independent reader), keeps all other
    lines of the committed entry, and a newline in the path never adds a key."""
    text = di.desktop_entry(path)
    assert text.count("\n") == COMMITTED_DESKTOP.read_text(encoding="utf-8").count("\n")
    check_entry(text, path)
    assert dict(parse_entry(text))["Terminal"] == "false"


# ---------------------------------------------------------------------------------------------
# a second install, a moved AppImage, a damaged file
# ---------------------------------------------------------------------------------------------
def test_a_second_install_changes_nothing(tmp_path: Path) -> None:
    home = tmp_path / "xdg"
    appimage = make_appimage(tmp_path / "Apps Ü")
    first = di.install(appimage, home=home, run=Recorder())
    before = snapshot(home)
    second = di.install(appimage, home=home, run=Recorder())
    assert snapshot(home) == before  # bytes, modes, mtimes and inodes of files and folders
    assert sorted(second) == sorted(first)


def test_a_repeated_install_repairs_files_and_follows_a_moved_appimage(tmp_path: Path) -> None:
    home = tmp_path / "xdg"
    old = make_appimage(tmp_path / "old place")
    di.install(old, home=home, run=Recorder())
    damaged_icon, untouched_icon = home / ICON_RELS[3], home / ICON_RELS[5]
    damaged_icon.write_bytes(damaged_icon.read_bytes()[:40])
    (home / MIME_REL).write_text("<mime-info/>\n", encoding="utf-8")
    keep = untouched_icon.stat()
    new = make_appimage(tmp_path / "new place Ü")
    old.unlink()
    di.install(new, home=home, run=Recorder())
    assert files_below(home) == EXPECTED
    assert damaged_icon.read_bytes() == (ICON_SOURCE / f"tinyh5-{SIZES[3]}.png").read_bytes()
    assert (home / MIME_REL).read_bytes() == COMMITTED_MIME.read_bytes()
    check_entry((home / DESKTOP_REL).read_text(encoding="utf-8"), str(new))
    after = untouched_icon.stat()
    assert (after.st_mtime_ns, after.st_ino) == (keep.st_mtime_ns, keep.st_ino)


# ---------------------------------------------------------------------------------------------
# remove
# ---------------------------------------------------------------------------------------------
def test_remove_deletes_them_all_and_nothing_else(tmp_path: Path) -> None:
    home = tmp_path / "xdg"
    users = {
        "applications/other.desktop": b"[Desktop Entry]\nType=Application\nName=Other\n",
        "applications/mimeapps.list": b"[Default Applications]\napplication/x-hdf5=o.desktop;\n",
        "applications/mimeinfo.cache": b"[MIME Cache]\n",
        "icons/hicolor/48x48/apps/other.png": b"not ours",
        "icons/hicolor/index.theme": b"[Icon Theme]\nName=Hicolor\n",
        "icons/hicolor/icon-theme.cache": b"cache",
        "mime/packages/other.xml": b"<mime-info/>\n",
        "mime/mime.cache": b"cache",
        "applications/org.tinyh5.TinyH5.desktop.bak": b"a user's backup",
    }
    for rel, data in users.items():
        (home / rel).parent.mkdir(parents=True, exist_ok=True)
        (home / rel).write_bytes(data)
    run = Recorder()
    di.install(make_appimage(tmp_path / "a"), home=home, run=run)
    assert files_below(home) == EXPECTED | set(users)
    removed = di.remove(home=home, run=run)
    assert {p.relative_to(home).as_posix() for p in removed} == EXPECTED
    assert files_below(home) == set(users)
    for rel, data in users.items():
        assert (home / rel).read_bytes() == data, rel
    # The install and the removal each ran the updaters this host has on PATH, in order (none
    # on macOS; a Linux host may lack any of them); the icon cache is here, so its tool too.
    found = [tool for tool in TOOLS if shutil.which(tool) is not None]
    assert [Path(argv[0]).name for argv, _ in run.calls] == found + found
    calls = len(run.calls)
    assert di.remove(home=home, run=run) == []  # nothing left to remove: no updater runs
    assert len(run.calls) == calls


@POSIX
@pytest.mark.usefixtures("linux")
def test_run_cli_prints_the_texts_of_5_3(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    home = tmp_path / "xdg data Ü"
    empty = tmp_path / "empty bin"
    empty.mkdir()
    monkeypatch.setenv("XDG_DATA_HOME", str(home))
    monkeypatch.setenv("APPIMAGE", str(make_appimage(tmp_path / "Apps Ü")))
    monkeypatch.setenv("PATH", str(empty))
    notes = [NOT_FOUND.format(tool=tool) for tool in DATABASE_TOOLS]  # no icon cache: no note
    assert di.run_cli("install") == 0
    out = capsys.readouterr()
    assert out.out.splitlines() == [INSTALLED.format(n=10, home=home), *notes]
    assert out.err == ""
    assert files_below(home) == EXPECTED
    assert di.run_cli("install") == 0  # again: the same text and count
    assert capsys.readouterr().out.splitlines() == [INSTALLED.format(n=10, home=home), *notes]
    assert di.run_cli("remove") == 0
    assert capsys.readouterr().out.splitlines() == [REMOVED.format(n=10), *notes]
    assert files_below(home) == set()
    assert di.run_cli("remove") == 0
    assert capsys.readouterr().out.splitlines() == [NOT_INSTALLED]


@POSIX
@pytest.mark.usefixtures("linux")
def test_without_the_appimage_variable_nothing_is_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    home = tmp_path / "xdg"
    monkeypatch.setenv("XDG_DATA_HOME", str(home))
    assert di.run_cli("install") == 2
    out = capsys.readouterr()
    assert out.err.splitlines() == [NOT_APPIMAGE]
    assert out.out == ""
    assert not home.exists()


# ---------------------------------------------------------------------------------------------
# the real entry point, as a frozen Linux AppImage runs it
# ---------------------------------------------------------------------------------------------
_CHILD = textwrap.dedent(
    """
    import json, logging, sys
    import tinyh5.app as app
    sys.frozen = True            # play the AppImage's bootloader (runtime reads these)
    sys._MEIPASS = {root!r}
    sys.platform = "linux"
    code = app.main([{option!r}])
    loaded = sorted(m for m in sys.modules if m.split(".")[0] in ("PySide6", "shiboken6",
                    "pyqtgraph", "h5py", "numpy"))
    print("RESULT " + json.dumps({{"code": code, "loaded": loaded,
                                   "handlers": len(logging.getLogger().handlers)}}))
    """
)

_FAKE_TOOL = """#!/bin/sh
printf '%s' "${{0##*/}}" >> "{log}"
for arg in "$@"; do printf '\\t%s' "$arg" >> "{log}"; done
printf '\\n' >> "{log}"
/usr/bin/env > "{envs}/${{0##*/}}-$$.env"
exit 0
"""


def _child(option: str, env: dict[str, str], root: Path) -> tuple[dict[str, Any], list[str], str]:
    code = _CHILD.format(root=str(root), option=option)
    done = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120,
        check=False,
    )
    assert done.returncode == 0, (done.stdout, done.stderr)
    lines = done.stdout.splitlines()
    result = [line for line in lines if line.startswith("RESULT ")]
    assert len(result) == 1, done.stdout
    return (
        json.loads(result[0][7:]),
        [line for line in lines if not line.startswith("RESULT ")],
        (done.stderr),
    )


@POSIX
def test_the_app_entry_runs_the_updaters_with_the_outside_environment(tmp_path: Path) -> None:
    """``app.main`` in a fresh interpreter that looks like the frozen AppImage: the desktop
    integration returns before logging and Qt, the real updaters found on ``PATH`` run with
    their arguments of 4.5.3 and without the bundle's ``LD_LIBRARY_PATH``, ``QT_PLUGIN_PATH``,
    ``_PYI_*`` variables (rule 93), and the files appear and go."""
    root = tmp_path / "squashfs-root" / "usr" / "lib" / "tinyh5" / "_internal"
    home = tmp_path / "xdg data"
    app_dir = tmp_path / "app dir"
    tools = tmp_path / "bin"
    envs = tmp_path / "envs"
    log = tmp_path / "tools.log"
    for folder in (tools, envs):
        folder.mkdir()
    for tool in TOOLS:
        path = tools / tool
        path.write_text(_FAKE_TOOL.format(log=log, envs=envs), encoding="utf-8")
        path.chmod(0o755)
    appimage = make_appimage(tmp_path / "Apps Ü")
    # the user's desktop made an icon cache earlier, so all three updaters run (amended 4.5.3)
    (home / ICON_CACHE_REL).parent.mkdir(parents=True)
    (home / ICON_CACHE_REL).write_bytes(b"cache")
    env = {k: v for k, v in os.environ.items() if not k.startswith(ENV_PREFIXES)}
    env.update(
        {
            "PATH": os.pathsep.join([str(tools), "/usr/bin", "/bin"]),
            "XDG_DATA_HOME": str(home),
            "APPIMAGE": str(appimage),
            "TINYH5_APP_DIR": str(app_dir),
            "MallocLargeCache": "0",
            "LD_LIBRARY_PATH": f"{root}{os.pathsep}{root}/lib",
            "LD_LIBRARY_PATH_ORIG": "/usr/lib/the-users-own",
            "QT_PLUGIN_PATH": f"{root}/PySide6/Qt/plugins",
            "QML2_IMPORT_PATH": "/opt/the-users-own/qml",
            "_PYI_APPLICATION_HOME_DIR": str(root),
            "_PYI_ARCHIVE_FILE": str(root.parent / "TinyH5"),
            "PYINSTALLER_RESET_ENVIRONMENT": "1",
        }
    )
    result, out, err = _child("--install-desktop-integration", env, root)
    assert result["code"] == 0, (out, err)
    assert out == [INSTALLED.format(n=10, home=home)], out  # every updater ran and passed
    assert err == ""
    assert result["loaded"] == []  # before Qt ...
    assert result["handlers"] == 0  # ... and before logging
    assert not app_dir.exists()
    assert files_below(home) == EXPECTED | {ICON_CACHE_REL}
    check_entry((home / DESKTOP_REL).read_text(encoding="utf-8"), str(appimage))

    result, out, err = _child("--remove-desktop-integration", env, root)
    assert (result["code"], out, err) == (0, [REMOVED.format(n=10)], "")
    assert files_below(home) == {ICON_CACHE_REL}  # the user's own cache stays

    calls = [line.split("\t") for line in log.read_text(encoding="utf-8").splitlines()]
    expected = [
        ["update-mime-database", str(home / "mime")],
        ["update-desktop-database", str(home / "applications")],
        ["gtk-update-icon-cache", "-f", "-t", str(home / "icons" / "hicolor")],
    ]
    assert calls == expected * 2
    dumps = sorted(envs.glob("*.env"))
    assert len(dumps) == 6
    for dump in dumps:
        seen = dict(
            line.split("=", 1)
            for line in dump.read_text(encoding="utf-8").splitlines()
            if "=" in line
        )
        assert seen.get("LD_LIBRARY_PATH") == "/usr/lib/the-users-own", dump.name
        assert "LD_LIBRARY_PATH_ORIG" not in seen
        assert "QT_PLUGIN_PATH" not in seen
        assert seen.get("QML2_IMPORT_PATH") == "/opt/the-users-own/qml"
        assert not [
            k for k in seen if k.startswith("_PYI_") or k == "PYINSTALLER_RESET_ENVIRONMENT"
        ]
        assert seen.get("XDG_DATA_HOME") == str(home)


def test_the_entry_point_on_this_system(tmp_path: Path) -> None:
    """``python -m tinyh5 --install-desktop-integration`` here: macOS and Windows refuse with
    5.3's text and exit 2, Linux without ``APPIMAGE`` refuses with the AppImage text; nothing is
    written and the app's folders are never created (the option returns before logging)."""
    home = tmp_path / "xdg"
    app_dir = tmp_path / "app"
    env = {k: v for k, v in os.environ.items() if not k.startswith(ENV_PREFIXES)}
    env.update(
        {"XDG_DATA_HOME": str(home), "TINYH5_APP_DIR": str(app_dir), "MallocLargeCache": "0"}
    )
    for option in ("--install-desktop-integration", "--remove-desktop-integration"):
        done = subprocess.run(
            [sys.executable, "-m", "tinyh5", option],
            cwd=REPO,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=120,
            check=False,
        )
        if sys.platform.startswith("linux"):
            if option.startswith("--remove"):
                assert (done.returncode, done.stdout.splitlines()) == (0, [NOT_INSTALLED])
                continue
            expected = [NOT_APPIMAGE]
        else:
            name = {"darwin": ("macOS", "darwin"), "win32": ("Windows", "win32")}[sys.platform]
            expected = [
                f"Desktop integration is for Linux; on {n} the installer registers TinyH5."
                for n in name
            ]
        assert done.returncode == 2, (done.stdout, done.stderr)
        assert done.stdout == ""
        assert len(done.stderr.splitlines()) == 1, done.stderr
        assert done.stderr.splitlines()[0] in expected
    assert not home.exists()
    assert not app_dir.exists()


# ---------------------------------------------------------------------------------------------
# robustness: a path no desktop entry can hold
# ---------------------------------------------------------------------------------------------
@POSIX
@pytest.mark.usefixtures("linux")
def test_an_appimage_path_that_is_not_utf8_is_refused_without_a_traceback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """On Linux a folder name may be any bytes; Python hands such a path over with surrogate
    escapes (``Prüfung`` written in Latin-1). A desktop entry is UTF-8 and cannot hold it, so
    the option must fail with its error line and exit 1 (``run_cli``'s own promise for a file
    it cannot write) instead of ending in a ``UnicodeEncodeError`` traceback, and leave no
    partial integration behind."""
    home = tmp_path / "xdg"
    bad = os.fsdecode(os.fsencode(str(tmp_path)) + b"/Pr\xfcfung/TinyH5.AppImage")
    try:
        Path(bad).parent.mkdir()
        Path(bad).write_bytes(b"\x7fELF")
    except OSError:  # a file system that only takes UTF-8 names (APFS): play the file's presence
        real_isfile: Callable[[Any], bool] = os.path.isfile
        monkeypatch.setattr(os.path, "isfile", lambda p: p == bad or real_isfile(p))
    monkeypatch.setenv("XDG_DATA_HOME", str(home))
    monkeypatch.setenv("APPIMAGE", bad)
    monkeypatch.setenv("PATH", str(tmp_path))
    try:
        code = di.run_cli("install")
    except UnicodeError as exc:  # the bug: the exception escapes to the user as a traceback
        pytest.fail(f"run_cli('install') raised {type(exc).__name__}: {exc}")
    out = capsys.readouterr()
    assert code == 1
    assert out.err.startswith("Desktop integration failed: "), out.err
    assert not (home / DESKTOP_REL).exists()
    assert (files_below(home) if home.exists() else set()) == set()


# ---------------------------------------------------------------------------------------------
# the real desktop tools, where they exist (Linux CI)
# ---------------------------------------------------------------------------------------------
@pytest.mark.skipif(
    shutil.which("desktop-file-validate") is None, reason="no desktop-file-validate"
)
@pytest.mark.parametrize("folder", ["plain", "My Apps Ü", "it's $x `y` 100%"])
def test_desktop_file_validate_accepts_the_installed_entry(tmp_path: Path, folder: str) -> None:
    home = tmp_path / "xdg"
    appimage = make_appimage(tmp_path / folder)
    di.install(appimage, home=home, run=Recorder())
    done = subprocess.run(
        ["desktop-file-validate", str(home / DESKTOP_REL)],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    assert "error" not in (done.stdout + done.stderr).lower(), done.stdout + done.stderr


@pytest.mark.skipif(
    shutil.which("update-mime-database") is None or shutil.which("update-desktop-database") is None,
    reason="no update-mime-database or update-desktop-database here",
)
def test_the_real_updaters_register_and_unregister_the_types(tmp_path: Path) -> None:
    """The real tools accept the package and the entry: ``*.he5`` and ``*.nc4`` reach the user's
    MIME database and TinyH5 is listed for HDF5 files, then both go with the removal."""
    home = tmp_path / "xdg"
    di.install(make_appimage(tmp_path / "Apps Ü"), home=home, run=subprocess.run)
    globs = (home / "mime" / "globs2").read_text(encoding="utf-8")
    assert "application/x-hdf5:*.he5" in globs
    assert "application/x-netcdf:*.nc4" in globs
    assert (home / "mime" / "application" / "x-hdf5.xml").is_file()
    cache = (home / "applications" / "mimeinfo.cache").read_text(encoding="utf-8")
    hdf5 = [line for line in cache.splitlines() if line.startswith("application/x-hdf5=")]
    assert hdf5, cache
    assert "org.tinyh5.TinyH5.desktop" in hdf5[0]
    di.remove(home=home, run=subprocess.run)
    assert EXPECTED.isdisjoint(files_below(home))
    globs_path = home / "mime" / "globs2"
    assert not globs_path.exists() or "*.he5" not in globs_path.read_text(encoding="utf-8")
    cache_path = home / "applications" / "mimeinfo.cache"
    assert not cache_path.exists() or "org.tinyh5.TinyH5" not in cache_path.read_text(
        encoding="utf-8"
    )
