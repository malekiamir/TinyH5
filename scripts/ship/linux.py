"""Linux packaging: the AppDir, appimagetool with pinned checksums, the extract-and-run smoke test
and the ``ldd`` check (Milestone 6 contract 3.10, 4.6.8, 6.4).

Standard library only (rule 80); nothing here needs Linux to be imported, and the tests drive
every step with recording runners and fake trees (no download, no AppImage run).

* :func:`strip_debug` removes the DWARF sections of the bundled ELF files that carry them
  (``strip --strip-debug``): hdf5plugin's filter libraries.
* :func:`make_appdir` lays out the AppDir of 3.10 around a copy of the PyInstaller one-folder
  bundle: ``usr/lib/tinyh5/`` (the bundle), ``usr/bin/tinyh5`` (a relative link to
  ``../lib/tinyh5/TinyH5``), ``AppRun``, the desktop entry, the MIME package and the icons.
* :func:`package` fetches appimagetool and the type-2 runtime by their pinned SHA-256
  (:data:`APPIMAGETOOL`, :data:`RUNTIME` [AI1]) and builds the AppImage with
  ``APPIMAGE_EXTRACT_AND_RUN=1`` (the build container has no FUSE).
* :func:`smoke` runs the artifact as users without FUSE do (``APPIMAGE_EXTRACT_AND_RUN=1``):
  the self-test once per Qt platform, ``--install-desktop-integration`` and
  ``--remove-desktop-integration`` into a temporary ``XDG_DATA_HOME``, then
  ``--appimage-extract`` for the layout, licence, floor and (with ``ldd``) :func:`ldd_check`.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import time
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

from ship import binfloor, licenses, meta, rules

__all__ = [
    "APPDIR_FILES",
    "APPIMAGETOOL",
    "APPIMAGE_VERSION_KEY",
    "ICON_NAME",
    "INTEGRATION_FILES",
    "RUNTIME",
    "STRIP",
    "LddReport",
    "Runner",
    "appdir_problems",
    "appimagetool_command",
    "appimagetool_environ",
    "fetch",
    "ldd_check",
    "make_appdir",
    "package",
    "release_of",
    "run_bounded",
    "smoke",
    "strip_debug",
    "tool_versions",
]

#: appimagetool 1.9.1 and its SHA-256 [AI1].
APPIMAGETOOL: Final = (
    "https://github.com/AppImage/appimagetool/releases/download/1.9.1/appimagetool-x86_64.AppImage",
    "ed4ce84f0d9caff66f50bcca6ff6f35aae54ce8135408b3fa33abfc3cb384eb0",
)
#: The type-2 runtime ``20251108`` and its SHA-256 [AI1]; its release must equal
#: ``ship.licenses.APPIMAGE_RUNTIME_VERSION`` (the licence texts describe that release).
RUNTIME: Final = (
    "https://github.com/AppImage/type2-runtime/releases/download/20251108/runtime-x86_64",
    "2fca8b443c92510f1483a883f60061ad09b46b978b2631c807cd873a47ec260d",
)

#: The application id names the desktop entry, the MIME package and the icon (6.4).
DESKTOP_NAME: Final = f"{meta.BUNDLE_ID}.desktop"
MIME_NAME: Final = f"{meta.BUNDLE_ID}.xml"
ICON_NAME: Final = f"{meta.BUNDLE_ID}.png"
#: The bundle's place inside the AppDir and the launcher's link to its executable.
LIB_DIR: Final = "usr/lib/tinyh5"
BIN_LINK: Final = "usr/bin/tinyh5"
BIN_TARGET: Final = "../lib/tinyh5/TinyH5"
#: The icon the AppDir root shows (``.DirIcon`` links to it).
ROOT_ICON_SIZE: Final = 256
#: appimagetool (with ``VERSION`` set, 4.6.8) writes this key into the AppDir's top-level desktop
#: entry before it packs the image (``g_key_file_set_string`` and ``g_key_file_save_to_file`` in
#: ``src/appimagetool.c`` of 1.9.1), so an extracted AppImage's entry is the committed one plus
#: the line ``X-AppImage-Version=<version>``; ``usr/share/applications/`` keeps the committed bytes.
APPIMAGE_VERSION_KEY: Final = "X-AppImage-Version"


def _icon_path(size: int) -> str:
    return f"usr/share/icons/hicolor/{size}x{size}/apps/{ICON_NAME}"


#: Every file :func:`make_appdir` adds around the bundle, relative to the AppDir (3.10).
APPDIR_FILES: Final = (
    "AppRun",
    DESKTOP_NAME,
    ICON_NAME,
    ".DirIcon",
    BIN_LINK,
    f"usr/share/applications/{DESKTOP_NAME}",
    f"usr/share/mime/packages/{MIME_NAME}",
    *(_icon_path(size) for size in rules.APP_ICON_SIZES),
)
#: The files ``--install-desktop-integration`` writes under ``XDG_DATA_HOME`` (4.5.3).
INTEGRATION_FILES: Final = (
    f"applications/{DESKTOP_NAME}",
    *(f"icons/hicolor/{size}x{size}/apps/{ICON_NAME}" for size in rules.APP_ICON_SIZES),
    f"mime/packages/{MIME_NAME}",
)

#: binutils' ``strip`` (PyInstaller needs binutils on Linux, so the build container has it).
STRIP: Final = "strip"
STRIP_TIMEOUT_S: Final = 300.0
SELFTEST_TIMEOUT_S: Final = 240.0
INTEGRATION_TIMEOUT_S: Final = 120.0
EXTRACT_TIMEOUT_S: Final = 600.0
APPIMAGETOOL_TIMEOUT_S: Final = 1800.0
LDD_TIMEOUT_S: Final = 60.0
FETCH_TIMEOUT_S: Final = 60.0
FETCH_TRIES: Final = 3
FETCH_RETRY_S: Final = 5.0
#: A pinned download larger than this is refused (appimagetool is 15 MB [AI1]).
FETCH_MAX_BYTES: Final = 64 * 1024 * 1024
KILL_TIMEOUT_S: Final = 30.0
_CHUNK: Final = 1024 * 1024
_ELF: Final = b"\x7fELF"
_LDD_NOT_FOUND: Final = re.compile(r"^\s*(\S+)\s+=>\s+not found\s*$")
_LDD_VERSION: Final = re.compile(r"version [`'](\S+)' not found")
_LDD_NOT_DYNAMIC: Final = ("not a dynamic executable", "statically linked")
_RELEASE: Final = re.compile(r"/releases/download/([^/]+)/")
#: Variables a self-test of an extracted AppImage never inherits (see ``ship.windows``), plus the
#: library path of the shell that runs the smoke test.
_SCRUBBED: Final = (
    "PYTHONPATH",
    "PYTHONHOME",
    "VIRTUAL_ENV",
    "QT_PLUGIN_PATH",
    "QT_QPA_PLATFORM_PLUGIN_PATH",
    "QML2_IMPORT_PATH",
    "LD_LIBRARY_PATH",
    "LD_LIBRARY_PATH_ORIG",
    "LD_PRELOAD",
    "MallocLargeCache",
    "TINYH5_NO_REEXEC",
    "TINYH5_REEXECED",
    "TINYH5_APP_DIR",
    "TINYH5_SELFTEST_TMP",
    "TINYH5_TEST_QUIT_AFTER_MS",
    "TINYH5_TEST_EXPECT_FILES",
    "PYINSTALLER_RESET_ENVIRONMENT",
    "APPIMAGE",
    "APPDIR",
    "OWD",
    "ARGV0",
)

#: ``subprocess.run``'s calling convention; every call passes ``env``, ``timeout``,
#: ``capture_output``, ``text`` and ``check`` as keywords (and ``cwd`` where it matters).
Runner = Callable[..., "subprocess.CompletedProcess[str]"]
#: :func:`fetch`'s signature (tests pass a fake).
Fetcher = Callable[[str, str, Path], Path]


def _say(text: str) -> None:
    print(text, flush=True)


def _step(name: str) -> None:
    _say(f"== {name}")


def _show(command: Sequence[str], env: Mapping[str, str] | None = None) -> str:
    prefix = [f"{key}={value}" for key, value in sorted((env or {}).items())]
    return shlex.join([*prefix, *command])


def release_of(url: str) -> str:
    """The release tag of a GitHub release-asset URL (``.../releases/download/<tag>/<file>``)."""
    match = _RELEASE.search(url)
    if match is None:
        raise meta.ShipError(f"{url} is not a GitHub release download URL")
    return match.group(1)


def tool_versions(ctx: meta.BuildContext) -> dict[str, str]:
    """What this target's packaging used, for the bundle report's ``tools``."""
    meta.check_target(ctx.target)
    return {
        "appimagetool": release_of(APPIMAGETOOL[0]),
        "AppImage runtime": release_of(RUNTIME[0]),
    }


def _check_runtime_release() -> None:
    """The pinned runtime must be the release whose licences the installers ship (fail
    closed: a runtime bump needs the new ``APPIMAGE-RUNTIME.txt``)."""
    pinned = release_of(RUNTIME[0])
    if pinned != licenses.APPIMAGE_RUNTIME_VERSION:
        raise meta.ShipError(
            f"the AppImage runtime {pinned} is not the release {licenses.APPIMAGE_RUNTIME_VERSION}"
            " that packaging/licenses/APPIMAGE-RUNTIME.txt describes"
        )


# ---------------------------------------------------------------------------------------------
# Running programs


def _kill_group(pid: int) -> None:
    killpg = getattr(os, "killpg", None)
    if killpg is not None:
        with contextlib.suppress(OSError):
            killpg(pid, getattr(signal, "SIGKILL", signal.SIGTERM))


def run_bounded(
    args: Sequence[str],
    *,
    env: Mapping[str, str] | None = None,
    cwd: Path | None = None,
    timeout: float | None = None,
    capture_output: bool = True,
    text: bool = True,
    check: bool = False,
) -> subprocess.CompletedProcess[str]:
    """``subprocess.run`` that starts the program in its own session and kills that whole
    process group when ``timeout`` expires (the AppImage runtime, the app, its worker and the
    resource tracker). Output, when captured, is decoded as UTF-8 with replacement and merged
    into ``stdout``."""
    del text  # always text
    pipe = subprocess.PIPE if capture_output else None
    merged = subprocess.STDOUT if capture_output else None
    with subprocess.Popen(
        list(args),
        env=None if env is None else dict(env),
        cwd=cwd,
        stdout=pipe,
        stderr=merged,
        text=True,
        encoding="utf-8",
        errors="replace",
        start_new_session=True,
    ) as proc:
        try:
            output, _ = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            _kill_group(proc.pid)
            proc.kill()
            with contextlib.suppress(subprocess.TimeoutExpired):
                proc.communicate(timeout=KILL_TIMEOUT_S)
            raise
    done = subprocess.CompletedProcess(list(args), proc.returncode, output, None)
    if check:
        done.check_returncode()
    return done


def _run(
    run: Runner,
    command: Sequence[str],
    *,
    what: str,
    timeout: float,
    env: Mapping[str, str] | None = None,
    cwd: Path | None = None,
    capture: bool = True,
) -> subprocess.CompletedProcess[str]:
    """Run one step's command; :class:`ship.meta.ShipError` when it cannot start or times out."""
    try:
        return run(
            list(command),
            env=None if env is None else dict(env),
            cwd=cwd,
            timeout=timeout,
            capture_output=capture,
            text=True,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise meta.ShipError(
            f"{what} did not finish within {timeout:.0f} s: {shlex.join(command)}"
        ) from exc
    except OSError as exc:
        raise meta.ShipError(f"{what} could not start ({exc}): {shlex.join(command)}") from exc


def _tail(text: str | None, lines: int = 40) -> str:
    return "\n".join((text or "").strip().splitlines()[-lines:])


# ---------------------------------------------------------------------------------------------
# Downloads


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(url: str, sha256: str, dest: Path) -> Path:
    """Download ``url`` to ``dest`` (made executable) and return it; a ``dest`` that already has
    the pinned ``sha256`` is reused without a download. The file is written through
    ``<dest>.part`` and published only when its SHA-256 matches; a mismatch removes it and raises
    :class:`ship.meta.ShipError`. Only ``https`` (and ``file`` for local copies) is accepted;
    network errors are retried :data:`FETCH_TRIES` times."""
    expected = sha256.lower()
    scheme = urllib.parse.urlsplit(url).scheme
    if scheme not in ("https", "file"):
        raise meta.ShipError(f"refusing to fetch {url}: only https downloads are pinned")
    if dest.is_file() and _sha256(dest) == expected:
        _say(f"fetch {url}: {dest} already has the pinned SHA-256")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    _say(f"fetch {url} -> {dest}")
    for attempt in range(1, FETCH_TRIES + 1):
        try:
            actual = _download(url, part)
            break
        except OSError as exc:  # urllib's URLError, time-outs, a dropped connection
            part.unlink(missing_ok=True)
            if attempt == FETCH_TRIES:
                raise meta.ShipError(f"cannot download {url}: {exc}") from exc
            _say(f"download failed ({exc}); trying again in {FETCH_RETRY_S:.0f} s")
            time.sleep(FETCH_RETRY_S)
        except BaseException:
            part.unlink(missing_ok=True)
            raise
    if actual != expected:
        part.unlink(missing_ok=True)
        raise meta.ShipError(
            f"{url} has SHA-256 {actual}, not the pinned {expected}; refusing to use it"
        )
    os.replace(part, dest)
    dest.chmod(0o755)
    return dest


def _download(url: str, part: Path) -> str:
    digest = hashlib.sha256()
    size = 0
    with (
        urllib.request.urlopen(url, timeout=FETCH_TIMEOUT_S) as response,  # noqa: S310  (scheme checked)
        part.open("wb") as handle,
    ):
        for chunk in iter(lambda: response.read(_CHUNK), b""):
            size += len(chunk)
            if size > FETCH_MAX_BYTES:
                raise meta.ShipError(f"{url} is larger than {FETCH_MAX_BYTES:,} bytes")
            digest.update(chunk)
            handle.write(chunk)
    return digest.hexdigest()


# ---------------------------------------------------------------------------------------------
# The AppDir and the AppImage


def _within(path: Path, folder: Path) -> bool:
    try:
        path.resolve().relative_to(folder.resolve())
    except ValueError:
        return False
    return True


def _copy(src: Path, dest: Path, *, mode: int = 0o644) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dest)
    dest.chmod(mode)


def make_appdir(ctx: meta.BuildContext, onedir: Path, appdir: Path) -> Path:
    """Lay out ``appdir`` (3.10) around a copy of the one-folder bundle ``onedir`` and return it.

    ``AppRun``, the desktop entry and the MIME package come from ``<repo>/packaging/linux/``, the
    icons from ``<repo>/tinyh5/resources/app/``. An existing ``appdir`` inside ``ctx.work`` is
    replaced; one elsewhere is refused (builds write only under the work folder, rule 83). A dry
    run only prints the step."""
    _say(f"make the AppDir {appdir} from {onedir}")
    if ctx.dry_run:
        return appdir
    repo = ctx.repo
    linux = repo / "packaging" / "linux"
    icons = repo / "tinyh5" / "resources" / "app"
    if not (onedir / meta.APP_NAME).is_file() or not (onedir / "_internal").is_dir():
        raise meta.ShipError(f"{onedir} is not a one-folder bundle (TinyH5 and _internal)")
    if appdir.exists() or appdir.is_symlink():
        if not _within(appdir, ctx.work):
            raise meta.ShipError(f"refusing to replace {appdir}: it is outside {ctx.work}")
        shutil.rmtree(appdir)
    lib = appdir / LIB_DIR
    lib.parent.mkdir(parents=True)
    shutil.copytree(onedir, lib, symlinks=True)
    link = appdir / BIN_LINK
    link.parent.mkdir(parents=True)
    link.symlink_to(BIN_TARGET)
    _copy(linux / "AppRun", appdir / "AppRun", mode=0o755)
    for dest in (appdir / DESKTOP_NAME, appdir / "usr" / "share" / "applications" / DESKTOP_NAME):
        _copy(linux / DESKTOP_NAME, dest)
    _copy(linux / MIME_NAME, appdir / "usr" / "share" / "mime" / "packages" / MIME_NAME)
    for size in rules.APP_ICON_SIZES:
        _copy(icons / f"tinyh5-{size}.png", appdir / _icon_path(size))
    _copy(icons / f"tinyh5-{ROOT_ICON_SIZE}.png", appdir / ICON_NAME)
    (appdir / ".DirIcon").symlink_to(ICON_NAME)
    problems = appdir_problems(appdir, repo)
    if problems:
        raise meta.ShipError(f"the AppDir {appdir} is incomplete:\n" + "\n".join(problems))
    return appdir


def _same_bytes(path: Path, reference: Path) -> bool:
    try:
        return path.read_bytes() == reference.read_bytes()
    except OSError:
        return False


def _same_entry_plus_version(path: Path, reference: Path, version: str) -> bool:
    """``path`` is ``reference`` plus exactly one line ``X-AppImage-Version=<version>`` (what
    appimagetool makes of the top-level desktop entry, :data:`APPIMAGE_VERSION_KEY`)."""
    try:
        lines = path.read_bytes().split(b"\n")
        expected = reference.read_bytes()
    except OSError:
        return False
    key = f"{APPIMAGE_VERSION_KEY}=".encode()
    added = [index for index, line in enumerate(lines) if line.startswith(key)]
    if len(added) != 1 or lines[added[0]] != key + version.encode("utf-8"):
        return False
    del lines[added[0]]
    return b"\n".join(lines) == expected


def appdir_problems(
    root: Path, repo: Path = meta.REPO_ROOT, *, version: str | None = None
) -> list[str]:
    """What is wrong with the AppDir (or extracted AppImage) at ``root`` against 3.10: the
    launcher, the relative link to the executable, the bundle, and the desktop entry, MIME
    package and icons byte-equal to the repository's files.

    ``version`` is for an extracted AppImage: its top-level desktop entry must then be the
    committed one plus exactly the line ``X-AppImage-Version=<version>`` that appimagetool adds
    (:data:`APPIMAGE_VERSION_KEY`); without it (the AppDir before packing) the bytes must be
    equal."""
    problems: list[str] = []
    linux = repo / "packaging" / "linux"
    icons = repo / "tinyh5" / "resources" / "app"
    app_run = root / "AppRun"
    if not app_run.is_file() or not os.access(app_run, os.X_OK):
        problems.append("AppRun is missing or not executable")
    elif not _same_bytes(app_run, linux / "AppRun"):
        problems.append("AppRun differs from packaging/linux/AppRun")
    link = root / BIN_LINK
    if not link.is_symlink() or os.readlink(link) != BIN_TARGET:
        problems.append(f"{BIN_LINK} is not the relative link {BIN_TARGET}")
    exe = root / LIB_DIR / meta.APP_NAME
    if not exe.is_file() or not os.access(exe, os.X_OK):
        problems.append(f"{LIB_DIR}/{meta.APP_NAME} is missing or not executable")
    if not (root / LIB_DIR / "_internal").is_dir():
        problems.append(f"{LIB_DIR}/_internal is missing")
    expected = {
        DESKTOP_NAME: linux / DESKTOP_NAME,
        f"usr/share/applications/{DESKTOP_NAME}": linux / DESKTOP_NAME,
        f"usr/share/mime/packages/{MIME_NAME}": linux / MIME_NAME,
        ICON_NAME: icons / f"tinyh5-{ROOT_ICON_SIZE}.png",
        **{_icon_path(size): icons / f"tinyh5-{size}.png" for size in rules.APP_ICON_SIZES},
    }
    for rel, reference in expected.items():
        if rel == DESKTOP_NAME and version is not None:
            if not _same_entry_plus_version(root / rel, reference, version):
                problems.append(
                    f"{rel} is missing or is not {reference.relative_to(repo)} plus the line "
                    f"{APPIMAGE_VERSION_KEY}={version}"
                )
        elif not _same_bytes(root / rel, reference):
            problems.append(f"{rel} is missing or differs from {reference.relative_to(repo)}")
    dir_icon = root / ".DirIcon"
    if not dir_icon.is_file():
        problems.append(".DirIcon is missing")
    return problems


def appimagetool_command(tool: Path, runtime: Path, appdir: Path, out: Path) -> list[str]:
    """``[tool, "--runtime-file", runtime, appdir, out]`` (4.6.8), run with
    :func:`appimagetool_environ`."""
    return [str(tool), "--runtime-file", str(runtime), str(appdir), str(out)]


def appimagetool_environ(
    version: str, *, tmpdir: Path, environ: Mapping[str, str] | None = None
) -> dict[str, str]:
    """appimagetool's environment: ``APPIMAGE_EXTRACT_AND_RUN=1`` (no FUSE in the build
    container), ``ARCH=x86_64``, ``VERSION=<version>``, and ``TMPDIR`` under the work folder
    (extract-and-run needs an executable temporary folder)."""
    env = dict(os.environ if environ is None else environ)
    env.update(
        {
            "APPIMAGE_EXTRACT_AND_RUN": "1",
            "ARCH": "x86_64",
            "VERSION": version,
            "TMPDIR": str(tmpdir),
        }
    )
    return env


def package(
    ctx: meta.BuildContext,
    *,
    run: Runner = run_bounded,
    fetcher: Fetcher = fetch,
) -> Path:
    """Build ``<out>/TinyH5-<v>-linux-x86_64.AppImage`` from ``ctx.onedir()`` (3.10, 4.6.8):
    the AppDir under ``<work>/AppDir``, the pinned tools under ``<work>/appimage-tools``. A dry
    run prints every step and runs none (no download)."""
    if meta.target_os(ctx.target) != "linux":
        raise meta.ShipError(f"ship.linux packages Linux targets, not {ctx.target}")
    _check_runtime_release()
    onedir = ctx.onedir()
    appdir = ctx.work / "AppDir"
    tools = ctx.work / "appimage-tools"
    tmpdir = ctx.work / "tmp"
    tool = tools / APPIMAGETOOL[0].rsplit("/", 1)[1]
    runtime = tools / RUNTIME[0].rsplit("/", 1)[1]
    out = ctx.out / meta.artifact_name(ctx.target, ctx.version)
    command = appimagetool_command(tool, runtime, appdir, out)
    shown_env = appimagetool_environ(ctx.version, tmpdir=tmpdir, environ={})

    _step("AppDir")
    make_appdir(ctx, onedir, appdir)
    _step("appimagetool")
    if ctx.dry_run:
        for url, sha256 in (APPIMAGETOOL, RUNTIME):
            _say(f"fetch {url} (sha256 {sha256}) -> {tools / url.rsplit('/', 1)[1]}")
        _say(f"$ {_show(command, shown_env)}")
        return out
    fetcher(APPIMAGETOOL[0], APPIMAGETOOL[1], tool)
    fetcher(RUNTIME[0], RUNTIME[1], runtime)
    tmpdir.mkdir(parents=True, exist_ok=True)
    ctx.out.mkdir(parents=True, exist_ok=True)
    out.unlink(missing_ok=True)
    _say(f"$ {_show(command, shown_env)}")
    env = appimagetool_environ(ctx.version, tmpdir=tmpdir)
    done = _run(
        run, command, what="appimagetool", timeout=APPIMAGETOOL_TIMEOUT_S, env=env, capture=False
    )
    if done.returncode != 0:
        raise meta.ShipError(f"appimagetool exited with {done.returncode}: {shlex.join(command)}")
    if not out.is_file():
        raise meta.ShipError(f"appimagetool reported success but wrote no {out}")
    out.chmod(0o755)
    return out


# ---------------------------------------------------------------------------------------------
# The ldd check


@dataclass(frozen=True, slots=True)
class LddReport:
    """The result of :func:`ldd_check`."""

    #: One line per ELF file and unresolved name that the bundle should have provided.
    problems: list[str] = field(default_factory=list)
    #: Unresolved names the host must provide (``ship.rules.host_provided``), sorted; a plain
    #: runner without a desktop library lists it here (informational).
    host_missing: list[str] = field(default_factory=list)
    #: How many ELF files ``ldd`` checked.
    checked: int = 0

    def to_json(self) -> dict[str, object]:
        return {
            "problems": list(self.problems),
            "host_missing": list(self.host_missing),
            "checked": self.checked,
        }


def _elf_files(root: Path) -> list[Path]:
    found: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames.sort()
        for name in sorted(filenames):
            path = Path(dirpath, name)
            if path.is_symlink() or not path.is_file():
                continue
            try:
                with path.open("rb") as handle:
                    head = handle.read(4)
            except OSError:
                continue
            if head == _ELF:
                found.append(path)
    return found


def strip_debug(root: Path, *, run: Runner = subprocess.run) -> list[tuple[str, int, int]]:
    """Remove the DWARF sections from every ELF file under ``root`` that has them
    (``strip --strip-debug``; nothing at run time reads them): hdf5plugin 7.1.0's manylinux wheel
    ships its 12 filter libraries with 171 MB of them, which put the bundle 131 MiB over its
    limit (release run 3). Code, symbol tables and every other file stay as they are; so does a
    library whose FIPS ``.<name>.hmac`` beside it covers its bytes. Returns ``(path relative to
    root, bytes before, bytes after)`` per stripped file; :class:`ship.meta.ShipError` when
    ``strip`` fails or leaves DWARF behind."""
    stripped: list[tuple[str, int, int]] = []
    for path in _elf_files(root):
        if not binfloor.elf_debug_bytes(path.read_bytes()):
            continue
        rel = path.relative_to(root).as_posix()
        if path.with_name(f".{path.name}.hmac").exists():
            _say(f"kept the debug sections of {rel}: its .hmac covers its bytes")
            continue
        before = path.stat().st_size
        command = [STRIP, "--strip-debug", str(path)]
        done = _run(run, command, what="strip", timeout=STRIP_TIMEOUT_S)
        if done.returncode != 0:
            tail = _tail(done.stderr or done.stdout)
            raise meta.ShipError(f"strip exited with {done.returncode} on {rel}:\n{tail}")
        left = binfloor.elf_debug_bytes(path.read_bytes())
        if left:
            raise meta.ShipError(f"strip --strip-debug left {left:,} bytes of DWARF in {rel}")
        stripped.append((rel, before, path.stat().st_size))
    return stripped


def ldd_check(root: Path, *, run: Runner = subprocess.run) -> LddReport:
    """Run ``ldd`` on every ELF file under the extracted AppImage ``root`` with
    ``LD_LIBRARY_PATH=<root>/usr/lib/tinyh5/_internal`` (the bootloader's value [PY5], so the
    libraries PyInstaller put at the top of ``_internal`` are found as in the running app).
    A ``not found`` name that ``ship.rules.host_provided`` accepts goes to ``host_missing``;
    any other, a missing symbol version and a failing ``ldd`` are problems."""
    lib_dir = root / LIB_DIR / "_internal"
    env = {**os.environ, "LD_LIBRARY_PATH": str(lib_dir)}
    problems: list[str] = []
    host_missing: set[str] = set()
    files = _elf_files(root)
    for path in files:
        rel = path.relative_to(root).as_posix()
        try:
            done = run(
                ["ldd", str(path)],
                env=env,
                timeout=LDD_TIMEOUT_S,
                capture_output=True,
                text=True,
                check=False,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            problems.append(f"{rel}: ldd failed ({exc})")
            continue
        output = f"{done.stdout or ''}\n{done.stderr or ''}"
        if done.returncode != 0:
            if not any(marker in output for marker in _LDD_NOT_DYNAMIC):
                problems.append(f"{rel}: ldd exited with {done.returncode}: {_tail(output, 3)}")
            continue
        for line in output.splitlines():
            missing = _LDD_NOT_FOUND.match(line)
            if missing is not None:
                name = missing.group(1)
                if rules.host_provided(name):
                    host_missing.add(name)
                else:
                    problems.append(f"{rel}: {name} not found")
                continue
            version = _LDD_VERSION.search(line)
            if version is not None:
                problems.append(f"{rel}: {line.strip()}")
    return LddReport(problems=problems, host_missing=sorted(host_missing), checked=len(files))


# ---------------------------------------------------------------------------------------------
# The smoke test


def _scrubbed_environ(environ: Mapping[str, str]) -> dict[str, str]:
    return {
        key: value
        for key, value in environ.items()
        if key not in _SCRUBBED and not key.startswith("_PYI_")
    }


def _failed_phases(report: Mapping[str, object]) -> str:
    phases = report.get("phases")
    failed = [
        f"{phase.get('name')} ({phase.get('detail')})"
        for phase in (phases if isinstance(phases, list) else [])
        if isinstance(phase, dict) and not phase.get("ok")
    ]
    return ", ".join(failed) or "no failed phase recorded"


def _load_report(path: Path) -> dict[str, object] | None:
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return loaded if isinstance(loaded, dict) else None


def _selftest(
    run: Runner,
    artifact: Path,
    *,
    target: str,
    fixture: Path,
    obj: str,
    out: Path,
    platform: str,
    environ: Mapping[str, str],
) -> tuple[dict[str, object] | None, list[str]]:
    """One self-test of the AppImage on one Qt platform; the report and the PNG go to
    ``<out>/selftest-<target>[-<platform>].{json,png}``."""
    report = out / meta.report_name("selftest", target, platform)
    shot = report.with_suffix(".png")
    for stale in (report, shot):
        stale.unlink(missing_ok=True)
    command = [
        str(artifact),
        "--self-test",
        str(fixture),
        obj,
        "--self-test-report",
        str(report),
        "--self-test-shot",
        str(shot),
    ]
    env = {**environ, "QT_QPA_PLATFORM": platform}
    what = f"self-test ({platform})"
    _step(what)
    _say(f"$ {_show(command, {'QT_QPA_PLATFORM': platform})}")
    try:
        done = run(
            command,
            env=env,
            timeout=SELFTEST_TIMEOUT_S,
            capture_output=True,
            text=True,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return _load_report(report), [f"{what} did not finish within {SELFTEST_TIMEOUT_S:.0f} s"]
    except OSError as exc:
        return None, [f"{what} could not start: {exc}"]
    if done.stdout:
        _say(done.stdout.rstrip())
    loaded = _load_report(report)
    if loaded is None:
        return None, [
            f"{what} wrote no readable report {report.name} (exit code {done.returncode})"
        ]
    problems: list[str] = []
    if done.returncode != 0:
        problems.append(f"{what} exited with {done.returncode}: {_failed_phases(loaded)}")
        tail = loaded.get("log_tail")
        if isinstance(tail, list) and tail:
            _say("\n".join(str(line) for line in tail))
    elif not shot.is_file():
        problems.append(f"{what} wrote no screenshot {shot.name}")
    return loaded, problems


def _desktop_integration(
    run: Runner, artifact: Path, work: Path, environ: Mapping[str, str]
) -> list[str]:
    """``--install-desktop-integration`` then ``--remove-desktop-integration`` with
    ``XDG_DATA_HOME=<work>/xdg``: both exit 0, the files of 4.5.3 appear (the menu entry naming
    this AppImage) and go, and no ``mimeapps.list`` is written (rule 86)."""
    xdg = work / "xdg"
    config = work / "xdg-config"
    for folder in (xdg, config):
        if folder.exists():
            shutil.rmtree(folder)
    env = {**environ, "XDG_DATA_HOME": str(xdg), "XDG_CONFIG_HOME": str(config)}
    problems: list[str] = []
    for option, present in (
        ("--install-desktop-integration", True),
        ("--remove-desktop-integration", False),
    ):
        command = [str(artifact), option]
        _step(option)
        _say(f"$ {_show(command, {'XDG_DATA_HOME': str(xdg)})}")
        try:
            done = _run(run, command, what=option, timeout=INTEGRATION_TIMEOUT_S, env=env)
        except meta.ShipError as exc:
            problems.append(str(exc))
            continue
        if done.stdout:
            _say(done.stdout.rstrip())
        if done.returncode != 0:
            problems.append(f"{option} exited with {done.returncode}: {_tail(done.stdout, 5)}")
        wrong = [rel for rel in INTEGRATION_FILES if (xdg / rel).is_file() != present]
        if wrong:
            state = "missing after" if present else "still there after"
            problems.append(f"{', '.join(wrong)} {state} {option}")
        if present:
            problems += _desktop_entry_problems(xdg / INTEGRATION_FILES[0], artifact)
    for listing in (xdg / "applications" / "mimeapps.list", config / "mimeapps.list"):
        if listing.exists():
            problems.append(f"desktop integration wrote {listing} (TinyH5 never sets a default)")
    return problems


_ESCAPES: Final = {"s": " ", "n": "\n", "t": "\t", "r": "\r", "\\": "\\"}


def _unescape(value: str) -> str:
    """A Desktop Entry *string* value with its escapes (``\\s``, ``\\n``, ``\\t``,
    ``\\r``, ``\\\\``) resolved."""
    out: list[str] = []
    chars = iter(value)
    for char in chars:
        if char == "\\":
            following = next(chars, "")
            out.append(_ESCAPES.get(following, "\\" + following))
        else:
            out.append(char)
    return "".join(out)


def _desktop_entry_problems(entry: Path, artifact: Path) -> list[str]:
    """The installed menu entry's ``TryExec`` names this AppImage (6.4)."""
    try:
        lines = entry.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []  # reported as missing
    try_exec = [_unescape(line.partition("=")[2]) for line in lines if line.startswith("TryExec=")]
    if try_exec != [str(artifact)]:
        return [f"the installed menu entry's TryExec is {try_exec!r}, not [{str(artifact)!r}]"]
    return []


def _extracted_problems(
    run: Runner,
    artifact: Path,
    *,
    target: str,
    out: Path,
    work: Path,
    environ: Mapping[str, str],
    ldd: bool,
    ldd_run: Runner,
) -> list[str]:
    """``--appimage-extract`` into ``<work>/squashfs-root``, then the AppDir layout, the
    build-system licences, the floor scan and (with ``ldd``) :func:`ldd_check`."""
    root = work / "squashfs-root"
    if root.exists():
        shutil.rmtree(root)
    # Extracting needs no FUSE; without the variable the runtime cannot mistake the option
    # for an argument of an extract-and-run launch.
    environ = {k: v for k, v in environ.items() if k != "APPIMAGE_EXTRACT_AND_RUN"}
    command = [str(artifact), "--appimage-extract"]
    _step("--appimage-extract")
    _say(f"$ cd {shlex.quote(str(work))} && {_show(command)}")
    try:
        done = _run(
            run,
            command,
            what="--appimage-extract",
            timeout=EXTRACT_TIMEOUT_S,
            env=environ,
            cwd=work,
        )
    except meta.ShipError as exc:
        return [str(exc)]
    if done.returncode != 0 or not root.is_dir():
        return [f"--appimage-extract exited with {done.returncode}: {_tail(done.stdout, 5)}"]
    try:
        layout = appdir_problems(root, version=meta.project_version())
        problems = [f"layout: {item}" for item in layout]
        system = root / LIB_DIR / "_internal" / "licenses" / licenses.SYSTEM_FOLDER
        if not system.is_dir() or not any(path.is_file() for path in system.rglob("*")):
            problems.append(
                f"licenses/{licenses.SYSTEM_FOLDER}/ is missing or empty (the build-system "
                "libraries' licences)"
            )
        floor = binfloor.scan(root, target)
        _say(
            f"floor: {floor.binaries} binaries, glibc {floor.glibc_max}, "
            f"glibcxx {floor.glibcxx_max}, cxxabi {floor.cxxabi_max}"
        )
        problems += [f"floor: {offender}" for offender in floor.offenders]
        if ldd:
            _step("ldd")
            report = ldd_check(root, run=ldd_run)
            name = f"ldd-{target}.json"
            (out / name).write_text(
                json.dumps(report.to_json(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            _say(f"ldd: {report.checked} ELF files checked; report in {out / name}")
            if report.host_missing:
                _say(
                    "ldd: not on this host, provided by desktops: " + ", ".join(report.host_missing)
                )
            problems += [f"ldd: {item}" for item in report.problems]
        return problems
    finally:
        shutil.rmtree(root, ignore_errors=True)


def smoke(  # noqa: PLR0917  (the common smoke signature of contract 4.6.7)
    target: str,
    artifact: Path,
    fixture: Path,
    obj: str,
    out: Path,
    work: Path,
    *,
    platforms: Sequence[str] = ("offscreen",),
    all_users: bool = False,
    ldd: bool = False,
    run: Runner = run_bounded,
    ldd_run: Runner = subprocess.run,
    environ: Mapping[str, str] | None = None,
) -> list[dict[str, object]]:
    """Smoke-test the AppImage ``artifact`` (4.6.8): make it executable (downloaded artifacts
    lose the bit [UA1]), run its self-test once per Qt platform with
    ``APPIMAGE_EXTRACT_AND_RUN=1`` and ``TMPDIR=<work>``, check the desktop integration in a
    temporary ``XDG_DATA_HOME``, and check the extracted tree (layout, licences, floor and, with
    ``ldd``, :func:`ldd_check`). Returns the self-test reports in ``platforms`` order;
    :class:`ship.meta.ShipError` lists every problem at the end."""
    if meta.target_os(target) != "linux":
        raise meta.ShipError(f"ship.linux smoke-tests Linux targets, not {target}")
    if all_users:
        raise meta.ShipError(
            "--all-users is for the Windows installer; an AppImage installs nothing"
        )
    if not platforms:
        raise meta.ShipError("the smoke test needs at least one Qt platform")
    if not obj.startswith("/"):
        raise meta.ShipError(f"the object path {obj!r} must start with '/'")
    artifact, fixture = artifact.resolve(), fixture.resolve()
    out, work = out.resolve(), work.resolve()
    for path, what in ((artifact, "AppImage"), (fixture, "fixture")):
        if not path.is_file():
            raise meta.ShipError(f"the {what} {path} does not exist")
    # Downloaded artifacts come back with mode 644 [UA1]; an AppImage must be executable.
    os.chmod(artifact, 0o755)  # noqa: S103
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    env = {
        **_scrubbed_environ(os.environ if environ is None else environ),
        "APPIMAGE_EXTRACT_AND_RUN": "1",
        "TMPDIR": str(work),
    }
    problems: list[str] = []
    reports: list[dict[str, object]] = []
    for platform in platforms:
        report, found = _selftest(
            run,
            artifact,
            target=target,
            fixture=fixture,
            obj=obj,
            out=out,
            platform=platform,
            environ=env,
        )
        problems += found
        if report is not None:
            reports.append(report)
    problems += _desktop_integration(run, artifact, work, {**env, "QT_QPA_PLATFORM": "offscreen"})
    problems += _extracted_problems(
        run, artifact, target=target, out=out, work=work, environ=env, ldd=ldd, ldd_run=ldd_run
    )
    if problems:
        raise meta.ShipError(
            f"the smoke test of {artifact.name} found {len(problems)} problem(s):\n"
            + "\n".join(f"- {item}" for item in problems)
        )
    _say(f"smoke test passed: {len(reports)} self-test(s), desktop integration, extracted tree")
    return reports
