"""Windows packaging: the version resource, Inno Setup, signtool, and the install/uninstall smoke
test with the registry checks of the file associations (Milestone 6 contract 3.11, 4.6.8, 6.3).

Standard library only (rule 80). Nothing here needs Windows to be imported: the tools that only
exist on Windows (``ISCC.exe``, ``signtool.exe``, ``winreg``) are looked up when a step runs, and
the tests drive every step with recording runners, fake trees and a fake ``winreg``.

* :func:`version_file` writes PyInstaller's ``VSVersionInfo`` text for ``TinyH5.exe`` (the spec
  reads it through ``TINYH5_VERSION_FILE``); the Inno Setup script reads the four-number version
  back from the built executable.
* :func:`package` signs ``TinyH5.exe`` and every ``*.dll``/``*.pyd`` of ``_internal`` that
  ``signtool verify /pa`` rejects (only with ``--sign-sha1``: the certificate was imported into
  ``Cert:\\CurrentUser\\My`` by the workflow, so no password reaches a command line, rule 81),
  then compiles ``packaging/windows/tinyh5.iss`` with ``ISCC.exe`` (Inno signs the setup and the
  uninstaller through its ``tinyh5sign`` tool).
* :func:`smoke` installs the setup silently (per user into HKCU, or for all users into HKLM),
  runs the installed app's self-test once per Qt platform, checks the registry entries of 6.3,
  uninstalls silently and checks that nothing is left behind.

Printed command lines show ``<redacted>`` for every argument that came from a secret (the
optional ``WINDOWS_TIMESTAMP_URL``); the certificate thumbprint is not a secret.
"""

from __future__ import annotations

import contextlib
import importlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Protocol, cast

from ship import meta

__all__ = [
    "DEFAULT_TIMESTAMP_URL",
    "INNO_INSTALL_HINT",
    "INSTALL_FOLDER",
    "ISCC_DEFAULT",
    "KITS_ROOT",
    "SIGN_BATCH",
    "TIMESTAMP_ENV",
    "Runner",
    "WinReg",
    "files_to_sign",
    "find_iscc",
    "find_signtool",
    "install_command",
    "iscc_command",
    "package",
    "resolve_timestamp_url",
    "run_bounded",
    "sign_command",
    "sign_files",
    "smoke",
    "tool_versions",
    "uninstall_command",
    "version_file",
    "version_file_text",
]

#: Where Inno Setup 6 installs its compiler (Chocolatey's ``innosetup`` package included).
ISCC_DEFAULT: Final = Path(r"C:\Program Files (x86)\Inno Setup 6\ISCC.exe")
#: How the workflow's ``Check Inno Setup`` step installs the compiler when it is missing.
INNO_INSTALL_HINT: Final = "choco install innosetup --version 6.7.1 -y --no-progress"
#: The Windows SDK's tool folders (``<version>\x64\signtool.exe``); not on ``PATH`` on
#: ``windows-2025`` [GA2].
KITS_ROOT: Final = Path(r"C:\Program Files (x86)\Windows Kits\10\bin")
#: The optional secret naming an RFC 3161 timestamp server, and the server used without it.
TIMESTAMP_ENV: Final = "WINDOWS_TIMESTAMP_URL"
DEFAULT_TIMESTAMP_URL: Final = "http://timestamp.digicert.com"
#: The variable the workflow's ``Check Inno Setup`` step writes (the bundle report's tools).
INNO_VERSION_ENV: Final = "INNO_VERSION"
#: At most this many files per ``signtool sign`` call [SG3].
SIGN_BATCH: Final = 64
#: The ``SignTool=`` name of ``tinyh5.iss`` (defined on ISCC's command line with ``/S``).
SIGN_TOOL_NAME: Final = "tinyh5sign"
#: The install folder's name in the smoke test: a space and a non-ASCII letter.
INSTALL_FOLDER: Final = "TinyH5 Prüfung"
EXE_NAME: Final = f"{meta.APP_NAME}.exe"
UNINSTALLER_NAME: Final = "unins000.exe"

SELFTEST_TIMEOUT_S: Final = 240.0
INSTALL_TIMEOUT_S: Final = 900.0
UNINSTALL_TIMEOUT_S: Final = 300.0
UNINSTALL_WAIT_S: Final = 60.0
ISCC_TIMEOUT_S: Final = 3600.0
SIGNTOOL_TIMEOUT_S: Final = 900.0
VERIFY_TIMEOUT_S: Final = 120.0
KILL_TIMEOUT_S: Final = 60.0
_POLL_S: Final = 0.5
_LOG_TAIL: Final = 40
_REDACTED: Final = "<redacted>"

_THUMBPRINT: Final = re.compile(r"[0-9A-Fa-f]{40}")
_SDK_VERSION: Final = re.compile(r"\d+(?:\.\d+)+")
#: An HDF5 object path rewritten by MSYS (Git Bash) into a Windows path: ``C:/Program Files/...``.
_MSYS_CONVERTED: Final = re.compile(r"[A-Za-z]:[\\/]")
_SIGNED_SUFFIXES: Final = (".dll", ".pyd")
_CLASSES: Final = "Software\\Classes"
_UNINSTALL_KEY: Final = (
    f"Software\\Microsoft\\Windows\\CurrentVersion\\Uninstall\\{meta.WINDOWS_APP_ID}_is1"
)
_APPLICATION_KEY: Final = f"{_CLASSES}\\Applications\\{EXE_NAME}"
#: Variables a self-test of an installed or extracted artifact never inherits: Python and Qt
#: search paths of the build environment, the allocator and quit-hook test switches, the app
#: folder (the self-test makes its own) and PyInstaller's own markers.
_SCRUBBED: Final = (
    "PYTHONPATH",
    "PYTHONHOME",
    "VIRTUAL_ENV",
    "QT_PLUGIN_PATH",
    "QT_QPA_PLATFORM_PLUGIN_PATH",
    "QML2_IMPORT_PATH",
    "MallocLargeCache",
    "TINYH5_NO_REEXEC",
    "TINYH5_REEXECED",
    "TINYH5_APP_DIR",
    "TINYH5_SELFTEST_TMP",
    "TINYH5_TEST_QUIT_AFTER_MS",
    "TINYH5_TEST_EXPECT_FILES",
    "PYINSTALLER_RESET_ENVIRONMENT",
)

#: ``subprocess.run``'s calling convention; every call passes ``env``, ``timeout``,
#: ``capture_output``, ``text`` and ``check`` as keywords.
Runner = Callable[..., "subprocess.CompletedProcess[str]"]


# ---------------------------------------------------------------------------------------------
# Command lines and their printing


def _redact(args: Sequence[str], secrets: Sequence[str]) -> list[str]:
    shown: list[str] = []
    for arg in args:
        text = arg
        for secret in secrets:
            if secret:
                text = text.replace(secret, _REDACTED)
        shown.append(text)
    return shown


def _show(command: str | Sequence[str], secrets: Sequence[str] = ()) -> str:
    """A command line as Windows receives it, with every secret replaced by ``<redacted>``."""
    if isinstance(command, str):
        return _redact([command], secrets)[0]
    return subprocess.list2cmdline(_redact(command, secrets))


def _say(text: str) -> None:
    print(text, flush=True)


def _step(name: str) -> None:
    _say(f"== {name}")


def resolve_timestamp_url(environ: Mapping[str, str] | None = None) -> str:
    """The RFC 3161 server: the secret ``WINDOWS_TIMESTAMP_URL`` when it is set, else
    :data:`DEFAULT_TIMESTAMP_URL`. A value that is not an ``http(s)`` URL is refused without
    echoing it (it is a secret)."""
    value = _getenv(os.environ if environ is None else environ, TIMESTAMP_ENV).strip()
    if not value:
        return DEFAULT_TIMESTAMP_URL
    if not value.startswith(("http://", "https://")) or any(ch.isspace() for ch in value):
        raise meta.ShipError(f"{TIMESTAMP_ENV} is set but is not an http(s) URL")
    return value


def _thumbprint(value: str) -> str:
    """The certificate thumbprint in upper case; :class:`ShipError` unless it has 40 hex digits
    (an empty ``--sign-sha1`` must not build an unsigned installer silently)."""
    if _THUMBPRINT.fullmatch(value) is None:
        raise meta.ShipError(
            "--sign-sha1 needs the 40-character SHA-1 thumbprint of the certificate imported "
            "into Cert:\\CurrentUser\\My"
        )
    return value.upper()


def _url_secrets(url: str) -> list[str]:
    """A timestamp URL other than the default came from the secret ``WINDOWS_TIMESTAMP_URL``."""
    return [] if url == DEFAULT_TIMESTAMP_URL else [url]


# ---------------------------------------------------------------------------------------------
# Running programs


def run_bounded(
    args: str | Sequence[str],
    *,
    env: Mapping[str, str] | None = None,
    cwd: Path | None = None,
    timeout: float | None = None,
    capture_output: bool = True,
    text: bool = True,
    check: bool = False,
) -> subprocess.CompletedProcess[str]:
    """``subprocess.run`` that ends the whole process tree when ``timeout`` expires (a
    self-test leaves a worker and a resource tracker behind, which would keep the install
    folder in use): ``taskkill /F /T`` on Windows, the process itself elsewhere. Output, when
    captured, is decoded as UTF-8 with replacement and merged into ``stdout``."""
    del text  # always text
    pipe = subprocess.PIPE if capture_output else None
    merged = subprocess.STDOUT if capture_output else None
    with subprocess.Popen(
        args,
        env=None if env is None else dict(env),
        cwd=cwd,
        stdout=pipe,
        stderr=merged,
        text=True,
        encoding="utf-8",
        errors="replace",
    ) as proc:
        try:
            output, _ = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            if sys.platform == "win32":
                with contextlib.suppress(OSError, subprocess.SubprocessError):
                    subprocess.run(
                        ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                        capture_output=True,
                        timeout=KILL_TIMEOUT_S,
                        check=False,
                    )
            proc.kill()
            with contextlib.suppress(subprocess.TimeoutExpired):
                proc.communicate(timeout=KILL_TIMEOUT_S)
            raise
    done = subprocess.CompletedProcess(args, proc.returncode, output, None)
    if check:
        done.check_returncode()
    return done


def _run(
    run: Runner,
    command: str | Sequence[str],
    *,
    what: str,
    timeout: float,
    env: Mapping[str, str] | None = None,
    capture: bool = True,
    secrets: Sequence[str] = (),
) -> subprocess.CompletedProcess[str]:
    """Run one step's command; :class:`ship.meta.ShipError` when it cannot start or times out
    (the message shows the redacted command)."""
    try:
        return run(
            command,
            env=None if env is None else dict(env),
            timeout=timeout,
            capture_output=capture,
            text=True,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise meta.ShipError(
            f"{what} did not finish within {timeout:.0f} s: {_show(command, secrets)}"
        ) from exc
    except OSError as exc:
        raise meta.ShipError(f"{what} could not start ({exc}): {_show(command, secrets)}") from exc


def _tail(text: str | None, lines: int = _LOG_TAIL) -> str:
    rows = (text or "").strip().splitlines()
    return "\n".join(rows[-lines:])


def _scrubbed_environ(environ: Mapping[str, str]) -> dict[str, str]:
    """``environ`` without :data:`_SCRUBBED` and ``_PYI_*``; names compare case-insensitively,
    as Windows does (``os.environ`` upper-cases them there)."""
    scrubbed = {name.upper() for name in _SCRUBBED}
    return {
        key: value
        for key, value in environ.items()
        if key.upper() not in scrubbed and not key.upper().startswith("_PYI_")
    }


def _getenv(environ: Mapping[str, str], name: str) -> str:
    """A variable of ``environ`` looked up case-insensitively (Windows names); "" if unset."""
    if name in environ:
        return environ[name]
    wanted = name.upper()
    return next((value for key, value in environ.items() if key.upper() == wanted), "")


# ---------------------------------------------------------------------------------------------
# The version resource


def version_file_text(version: str) -> str:
    """PyInstaller's ``VSVersionInfo`` text for ``TinyH5.exe`` (contract 4.1, 4.6.8): the fixed
    file and product versions are the four numbers of :func:`ship.meta.windows_version_tuple`
    (a suffix such as ``rc1`` is dropped there), the string table keeps the full version."""
    numbers = meta.windows_version_tuple(version)
    strings = (
        ("CompanyName", meta.PUBLISHER),
        ("FileDescription", meta.APP_NAME),
        ("FileVersion", version),
        ("InternalName", meta.APP_NAME),
        ("LegalCopyright", "MIT License"),
        ("OriginalFilename", EXE_NAME),
        ("ProductName", meta.APP_NAME),
        ("ProductVersion", version),
    )
    table = ",\n".join(f"          StringStruct({key!r}, {value!r})" for key, value in strings)
    return (
        "# UTF-8\n"
        "# The version resource of TinyH5.exe, written by scripts/ship/windows.py from the\n"
        "# version in pyproject.toml; PyInstaller evaluates this text.\n"
        "VSVersionInfo(\n"
        "  ffi=FixedFileInfo(\n"
        f"    filevers={numbers!r},\n"
        f"    prodvers={numbers!r},\n"
        "    mask=0x3F,\n"
        "    flags=0x0,\n"
        "    OS=0x40004,\n"
        "    fileType=0x1,\n"
        "    subtype=0x0,\n"
        "    date=(0, 0),\n"
        "  ),\n"
        "  kids=[\n"
        "    StringFileInfo(\n"
        "      [\n"
        "        StringTable(\n"
        "          '040904B0',\n"
        "          [\n"
        f"{table},\n"
        "          ],\n"
        "        ),\n"
        "      ]\n"
        "    ),\n"
        "    VarFileInfo([VarStruct('Translation', [1033, 1200])]),\n"
        "  ],\n"
        ")\n"
    )


def version_file(ctx: meta.BuildContext) -> Path:
    """Write :func:`version_file_text` to ``<work>/version_info.txt`` and return its path (the
    build passes it to the spec as ``TINYH5_VERSION_FILE``); a dry run only prints it."""
    path = ctx.work / "version_info.txt"
    numbers = ".".join(str(n) for n in meta.windows_version_tuple(ctx.version))
    _say(f"write {path} (version resource {numbers}, {ctx.version})")
    if not ctx.dry_run:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(version_file_text(ctx.version).encode("utf-8"))
    return path


# ---------------------------------------------------------------------------------------------
# Locating the tools


def find_iscc(
    *, which: Callable[[str], str | None] = shutil.which, default: Path = ISCC_DEFAULT
) -> Path:
    """``ISCC.exe`` on ``PATH``, else Inno Setup 6's default install path; :class:`ShipError`
    naming the Chocolatey command otherwise."""
    for name in ("ISCC.exe", "iscc"):
        found = which(name)
        if found:
            return Path(found)
    if default.is_file():
        return default
    raise meta.ShipError(
        f"Inno Setup's ISCC.exe is neither on PATH nor at {default}; install Inno Setup 6.3 "
        f"or later, e.g. with: {INNO_INSTALL_HINT}"
    )


def _sdk_version(name: str) -> tuple[int, ...] | None:
    if _SDK_VERSION.fullmatch(name) is None:
        return None
    return tuple(int(part) for part in name.split("."))


def find_signtool(
    *, kits_root: Path = KITS_ROOT, which: Callable[[str], str | None] = shutil.which
) -> Path:
    """``signtool.exe`` on ``PATH``, else the one of the highest SDK version under
    ``<kits_root>\\<version>\\x64\\``; :class:`ShipError` when there is none (3.11)."""
    for name in ("signtool.exe", "signtool"):
        found = which(name)
        if found:
            return Path(found)
    best: tuple[tuple[int, ...], Path] | None = None
    if kits_root.is_dir():
        for child in kits_root.iterdir():
            version = _sdk_version(child.name)
            tool = child / "x64" / "signtool.exe"
            if version is None or not tool.is_file():
                continue
            if best is None or version > best[0]:
                best = (version, tool)
    if best is None:
        raise meta.ShipError(
            f"signtool.exe is neither on PATH nor under {kits_root}\\<version>\\x64; install "
            "the Windows SDK's signing tools"
        )
    return best[1]


# ---------------------------------------------------------------------------------------------
# Signing and Inno Setup


def sign_command(signtool: Path, cert_sha1: str, url: str, files: Sequence[Path]) -> list[str]:
    """``<signtool> sign /sha1 <thumbprint> /s My /fd SHA256 /tr <url> /td SHA256 /d TinyH5
    <files…>``: the certificate is selected from the user's ``My`` store by thumbprint, so no
    file and no password appear (3.11, rule 81)."""
    return [
        str(signtool),
        "sign",
        "/sha1",
        cert_sha1,
        "/s",
        "My",
        "/fd",
        "SHA256",
        "/tr",
        url,
        "/td",
        "SHA256",
        "/d",
        meta.APP_NAME,
        *(str(path) for path in files),
    ]


def _verify_command(signtool: Path, files: Sequence[Path]) -> list[str]:
    return [str(signtool), "verify", "/pa", "/q", *(str(path) for path in files)]


def sign_files(
    files: Sequence[Path],
    *,
    signtool: Path,
    cert_sha1: str,
    timestamp_url: str,
    run: Runner = run_bounded,
) -> int:
    """Sign ``files`` with :func:`sign_command` in batches of at most :data:`SIGN_BATCH`, then
    check every batch with ``signtool verify /pa``; returns the number of files signed. A
    timestamp URL other than the default came from a secret and is printed as ``<redacted>``."""
    thumbprint = _thumbprint(cert_sha1)
    secrets = _url_secrets(timestamp_url)
    batches = [files[i : i + SIGN_BATCH] for i in range(0, len(files), SIGN_BATCH)]
    for batch in batches:
        command = sign_command(signtool, thumbprint, timestamp_url, batch)
        _say(f"$ {_show(command, secrets)}")
        done = _run(run, command, what="signtool sign", timeout=SIGNTOOL_TIMEOUT_S, secrets=secrets)
        if done.returncode != 0:
            output = _redact([done.stdout or ""], secrets)[0]
            raise meta.ShipError(
                f"signtool sign exited with {done.returncode}: {_show(command, secrets)}\n"
                f"{_tail(output)}"
            )
    for batch in batches:
        command = _verify_command(signtool, batch)
        done = _run(run, command, what="signtool verify", timeout=VERIFY_TIMEOUT_S)
        if done.returncode != 0:
            raise meta.ShipError(
                f"signtool verify /pa rejects a file it has just signed: {_show(command)}\n"
                f"{_tail(done.stdout)}"
            )
    return len(files)


def files_to_sign(onedir: Path, signtool: Path, *, run: Runner = run_bounded) -> list[Path]:
    """``TinyH5.exe`` (always: PyInstaller builds it unsigned) and every ``*.dll``/``*.pyd``
    under ``_internal`` that ``signtool verify /pa`` rejects, in sorted order (3.11): the Qt and
    Python libraries their vendors signed keep their own signatures."""
    internal = onedir / "_internal"
    candidates = sorted(
        path
        for path in internal.rglob("*")
        if path.suffix.lower() in _SIGNED_SUFFIXES and path.is_file() and not path.is_symlink()
    )
    unsigned = [onedir / EXE_NAME]
    for path in candidates:
        command = _verify_command(signtool, [path])
        done = _run(run, command, what="signtool verify", timeout=VERIFY_TIMEOUT_S)
        if done.returncode != 0:
            unsigned.append(path)
    return unsigned


def iscc_command(
    ctx: meta.BuildContext,
    iscc: Path,
    *,
    signtool: Path | None,
    timestamp_url: str | None = None,
) -> list[str]:
    """ISCC's command line (4.6.8): the defines the ``.iss`` requires and, with ``signtool``, the
    ``tinyh5sign`` tool that signs the setup and the uninstaller with the imported certificate
    (``$q`` is Inno's quote, ``$f`` the quoted file name). ``timestamp_url`` defaults to
    :func:`resolve_timestamp_url`."""
    stem = meta.artifact_name(ctx.target, ctx.version).removesuffix(".exe")
    command = [
        str(iscc),
        f"/DAppVersion={ctx.version}",
        f"/DSourceDir={ctx.onedir()}",
        f"/DRepoDir={ctx.repo}",
        f"/DOutputDir={ctx.out}",
        f"/DOutputBase={stem}",
        f"/DIconFile={ctx.repo / 'packaging' / 'icons' / 'TinyH5.ico'}",
    ]
    if signtool is not None:
        if ctx.windows_cert_sha1 is None:
            raise meta.ShipError("signing the installer needs the certificate's thumbprint")
        thumbprint = _thumbprint(ctx.windows_cert_sha1)
        url = timestamp_url if timestamp_url is not None else resolve_timestamp_url()
        tool = (
            f"$q{signtool}$q sign /sha1 {thumbprint} /s My /fd SHA256 /tr {url} /td SHA256 "
            f"/d $q{meta.APP_NAME}$q $f"
        )
        command += ["/DSign=1", f"/S{SIGN_TOOL_NAME}={tool}"]
    command.append(str(ctx.repo / "packaging" / "windows" / "tinyh5.iss"))
    return command


def tool_versions(
    ctx: meta.BuildContext, environ: Mapping[str, str] | None = None
) -> dict[str, str]:
    """What this target's packaging used, for the bundle report's ``tools``: Inno Setup's
    version as the workflow's ``Check Inno Setup`` step recorded it in ``INNO_VERSION``."""
    meta.check_target(ctx.target)
    inno = _getenv(os.environ if environ is None else environ, INNO_VERSION_ENV).strip()
    return {"Inno Setup": inno or f"unknown ({INNO_VERSION_ENV} is not set)"}


def package(
    ctx: meta.BuildContext,
    *,
    run: Runner = run_bounded,
    environ: Mapping[str, str] | None = None,
    iscc: Path | None = None,
    signtool: Path | None = None,
) -> Path:
    """Sign the bundle when ``ctx.windows_cert_sha1`` is set, compile the installer with ISCC
    and return ``<out>/TinyH5-<v>-windows-x64-setup.exe`` (3.11, 4.6.8). A dry run prints every
    command and runs none. ``iscc``/``signtool`` replace the lookups (tests)."""
    if meta.target_os(ctx.target) != "windows":
        raise meta.ShipError(f"ship.windows packages Windows targets, not {ctx.target}")
    env = os.environ if environ is None else environ
    onedir = ctx.onedir()
    setup = ctx.out / meta.artifact_name(ctx.target, ctx.version)
    signing = ctx.windows_cert_sha1 is not None
    thumbprint = _thumbprint(ctx.windows_cert_sha1) if ctx.windows_cert_sha1 is not None else ""
    url = resolve_timestamp_url(env) if signing else DEFAULT_TIMESTAMP_URL
    secrets = _url_secrets(url)
    if not ctx.dry_run and not (onedir / EXE_NAME).is_file():
        raise meta.ShipError(f"{onedir} holds no {EXE_NAME}: run PyInstaller first")

    tool: Path | None = None
    if signing:
        _step("sign the executables")
        tool = signtool or _lookup(find_signtool, Path("signtool.exe"), dry_run=ctx.dry_run)
        if ctx.dry_run:
            example = sign_command(tool, thumbprint, url, [onedir / EXE_NAME])
            _say(f"$ {_show(example, secrets)}")
            _say(
                f"  (and, in batches of at most {SIGN_BATCH}, every *.dll and *.pyd under "
                f"{onedir / '_internal'} that 'signtool verify /pa' rejects)"
            )
        else:
            unsigned = files_to_sign(onedir, tool, run=run)
            count = sign_files(
                unsigned, signtool=tool, cert_sha1=thumbprint, timestamp_url=url, run=run
            )
            _say(f"signed {count} files")

    _step("Inno Setup")
    compiler = iscc or _lookup(find_iscc, ISCC_DEFAULT, dry_run=ctx.dry_run)
    command = iscc_command(ctx, compiler, signtool=tool, timestamp_url=url)
    _say(f"$ {_show(command, secrets)}")
    if ctx.dry_run:
        return setup
    ctx.out.mkdir(parents=True, exist_ok=True)
    setup.unlink(missing_ok=True)
    done = _run(run, command, what="ISCC", timeout=ISCC_TIMEOUT_S, capture=False, secrets=secrets)
    if done.returncode != 0:
        raise meta.ShipError(f"ISCC exited with {done.returncode}: {_show(command, secrets)}")
    if not setup.is_file():
        raise meta.ShipError(f"ISCC reported success but wrote no {setup}")
    if tool is not None:
        verify = _verify_command(tool, [setup])
        checked = _run(run, verify, what="signtool verify", timeout=VERIFY_TIMEOUT_S)
        if checked.returncode != 0:
            raise meta.ShipError(
                f"signtool verify /pa rejects the signed setup: {_show(verify)}\n"
                f"{_tail(checked.stdout)}"
            )
    return setup


def _lookup(find: Callable[[], Path], shown: Path, *, dry_run: bool) -> Path:
    """``find()``; a dry run on a machine without the tool shows ``shown`` instead."""
    try:
        return find()
    except meta.ShipError:
        if dry_run:
            return shown
        raise


# ---------------------------------------------------------------------------------------------
# The registry (``winreg`` or a fake with the same calls)


class WinReg(Protocol):
    """The part of ``winreg`` the smoke test uses (``importlib`` loads the real module on
    Windows; tests pass a fake)."""

    HKEY_CURRENT_USER: int
    HKEY_LOCAL_MACHINE: int
    KEY_READ: int
    KEY_WOW64_64KEY: int

    def OpenKey(  # noqa: N802  (winreg's name)
        self, key: int, sub_key: str, reserved: int, access: int, /
    ) -> contextlib.AbstractContextManager[Any]: ...

    def QueryValueEx(self, key: Any, name: str, /) -> tuple[object, int]: ...  # noqa: N802

    def EnumValue(self, key: Any, index: int, /) -> tuple[str, object, int]: ...  # noqa: N802


def _winreg() -> WinReg:
    try:
        module = importlib.import_module("winreg")
    except ImportError as exc:
        raise meta.ShipError(
            "the Windows smoke test runs on Windows only (it needs winreg)"
        ) from exc
    return cast("WinReg", module)


@dataclass(frozen=True, slots=True)
class _Registry:
    """Reads of one registry root in the 64-bit view; a missing key or value reads as None."""

    reg: WinReg
    root: int

    @contextlib.contextmanager
    def _key(self, sub: str) -> Iterator[Any]:
        access = self.reg.KEY_READ | self.reg.KEY_WOW64_64KEY
        try:
            handle = self.reg.OpenKey(self.root, sub, 0, access)
        except FileNotFoundError:
            yield None
            return
        except OSError as exc:
            raise meta.ShipError(f"cannot read the registry key {sub}: {exc}") from exc
        with handle as key:
            yield key

    def exists(self, sub: str) -> bool:
        with self._key(sub) as key:
            return key is not None

    def value(self, sub: str, name: str = "") -> object | None:
        with self._key(sub) as key:
            if key is None:
                return None
            try:
                return self.reg.QueryValueEx(key, name)[0]
            except FileNotFoundError:
                return None

    def value_names(self, sub: str) -> list[str]:
        names: list[str] = []
        with self._key(sub) as key:
            if key is None:
                return names
            index = 0
            while True:
                try:
                    names.append(self.reg.EnumValue(key, index)[0])
                except OSError:  # ERROR_NO_MORE_ITEMS
                    return names
                index += 1


@dataclass(frozen=True, slots=True)
class _Snapshot:
    """What the smoke test records before installing."""

    #: Extension → (its ``Software\\Classes`` key exists, its default value).
    extensions: dict[str, tuple[bool, object | None]]
    #: Whether the other root (HKLM for a per-user install, HKCU for all users) held a ProgID.
    other_root_progids: dict[str, bool]


def _file_types() -> list[tuple[str, str, bool]]:
    """(extension, ProgID, may be the default) for every row of the file-type table (6.1)."""
    return [
        (ext, row.progid, row.rank == "Default")
        for row in meta.associations()
        for ext in row.extensions
    ]


def _progid_names() -> dict[str, str]:
    names = getattr(meta.associations_module(), "PROGID_NAMES", None)
    if not isinstance(names, dict) or not names:
        raise meta.ShipError(f"{meta.ASSOCIATIONS_PATH} defines no PROGID_NAMES")
    return {str(key): str(value) for key, value in names.items()}


def _snapshot(registry: _Registry, other: _Registry) -> _Snapshot:
    return _Snapshot(
        extensions={
            ext: (registry.exists(f"{_CLASSES}\\{ext}"), registry.value(f"{_CLASSES}\\{ext}"))
            for ext, _progid, _default in _file_types()
        },
        other_root_progids={
            progid: other.exists(f"{_CLASSES}\\{progid}") for progid in _progid_names()
        },
    )


def _same_text(found: object | None, expected: str) -> bool:
    return isinstance(found, str) and found.casefold() == expected.casefold()


def _installed_problems(
    registry: _Registry,
    other: _Registry,
    install_dir: Path,
    before: _Snapshot,
    version: str,
) -> list[str]:
    """The registry and files a finished install must hold (6.3)."""
    problems: list[str] = []
    exe = install_dir / EXE_NAME
    command = f'"{exe}" "%1"'
    problems.extend(
        f"install: {install_dir / name} does not exist"
        for name in (EXE_NAME, UNINSTALLER_NAME)
        if not (install_dir / name).is_file()
    )
    for progid, title in _progid_names().items():
        key = f"{_CLASSES}\\{progid}"
        if not _same_text(registry.value(key), title):
            problems.append(f"install: {key} is {registry.value(key)!r}, expected {title!r}")
        icon = registry.value(f"{key}\\DefaultIcon")
        if not _same_text(icon, f"{exe},0"):
            problems.append(f"install: {key}\\DefaultIcon is {icon!r}, expected '{exe},0'")
        found = registry.value(f"{key}\\shell\\open\\command")
        if not _same_text(found, command):
            problems.append(
                f"install: {key}\\shell\\open\\command is {found!r}, expected {command!r}"
            )
        if other.exists(f"{_CLASSES}\\{progid}") and not before.other_root_progids[progid]:
            problems.append(f"install: {progid} was also registered under the other root")
    for ext, progid, may_default in _file_types():
        key = f"{_CLASSES}\\{ext}"
        if progid not in registry.value_names(f"{key}\\OpenWithProgids"):
            problems.append(f"install: {key}\\OpenWithProgids has no {progid} value")
        default = registry.value(key)
        if may_default:
            if default != progid:
                problems.append(f"install: {key} default is {default!r}, expected {progid!r}")
        elif default != before.extensions[ext][1]:
            problems.append(
                f"install: {key} default changed from {before.extensions[ext][1]!r} to "
                f"{default!r} (TinyH5 is only an Open With choice for {ext})"
            )
    if not _same_text(registry.value(_APPLICATION_KEY, "FriendlyAppName"), meta.APP_NAME):
        problems.append(f"install: {_APPLICATION_KEY} FriendlyAppName is not {meta.APP_NAME!r}")
    supported = {
        name.casefold() for name in registry.value_names(f"{_APPLICATION_KEY}\\SupportedTypes")
    }
    for ext, _progid, _default in _file_types():
        if ext.casefold() not in supported:
            problems.append(f"install: {_APPLICATION_KEY}\\SupportedTypes lacks {ext}")
    found = registry.value(f"{_APPLICATION_KEY}\\shell\\open\\command")
    if not _same_text(found, command):
        problems.append(
            f"install: {_APPLICATION_KEY}\\shell\\open\\command is {found!r}, expected {command!r}"
        )
    displayed = registry.value(_UNINSTALL_KEY, "DisplayVersion")
    if displayed != version:
        problems.append(
            f"install: {_UNINSTALL_KEY} DisplayVersion is {displayed!r}, expected {version!r}"
        )
    return problems


def _uninstalled_problems(registry: _Registry, other: _Registry, before: _Snapshot) -> list[str]:
    """What a finished uninstall must have removed, and what it must have left alone (6.3)."""
    problems: list[str] = []
    for progid in _progid_names():
        key = f"{_CLASSES}\\{progid}"
        if registry.exists(key):
            problems.append(f"uninstall: {key} is still there")
        if other.exists(key) != before.other_root_progids[progid]:
            problems.append(f"uninstall: {progid} under the other root changed")
    problems.extend(
        f"uninstall: {key} is still there"
        for key in (_APPLICATION_KEY, _UNINSTALL_KEY)
        if registry.exists(key)
    )
    for ext, progid, may_default in _file_types():
        key = f"{_CLASSES}\\{ext}"
        existed, default_before = before.extensions[ext]
        if not existed:
            if registry.exists(key):
                problems.append(f"uninstall: {key} did not exist before the install and is left")
            continue
        names = [
            n for n in registry.value_names(f"{key}\\OpenWithProgids") if n.startswith("TinyH5.")
        ]
        if names:
            problems.append(f"uninstall: {key}\\OpenWithProgids still names {', '.join(names)}")
        default = registry.value(key)
        if default == progid and may_default:
            problems.append(f"uninstall: {key} default still names {progid}")
        elif not may_default and default != default_before:
            problems.append(
                f"uninstall: {key} default changed from {default_before!r} to {default!r}"
            )
    return problems


# ---------------------------------------------------------------------------------------------
# The smoke test


def install_command(setup: Path, install_dir: Path, log: Path, *, all_users: bool) -> str:
    """The silent install's command line, exactly as Windows receives it (4.6.8): per user with
    the ``associate`` task, or ``/ALLUSERS``; ``/DIR`` and ``/LOG`` quoted for Inno's parser."""
    scope = "/ALLUSERS" if all_users else "/CURRENTUSER"
    return (
        f'"{setup}" /VERYSILENT /SUPPRESSMSGBOXES /NORESTART {scope} /TASKS=associate '
        f'/DIR="{install_dir}" /LOG="{log}"'
    )


def uninstall_command(install_dir: Path) -> str:
    """``"<dir>\\unins000.exe" /VERYSILENT /SUPPRESSMSGBOXES /NORESTART``."""
    return f'"{install_dir / UNINSTALLER_NAME}" /VERYSILENT /SUPPRESSMSGBOXES /NORESTART'


def _install_dir(all_users: bool, work: Path, environ: Mapping[str, str]) -> Path:
    """``<Program Files>\\TinyH5 Prüfung`` (the 64-bit folder) for all users, else
    ``<RUNNER_TEMP or work>\\TinyH5 Prüfung``."""
    if all_users:
        base = (
            _getenv(environ, "ProgramW6432")
            or _getenv(environ, "ProgramFiles")
            or r"C:\Program Files"
        )
        return Path(base) / INSTALL_FOLDER
    return Path(_getenv(environ, "RUNNER_TEMP") or work) / INSTALL_FOLDER


def _tree(folder: Path) -> set[str]:
    return {path.relative_to(folder).as_posix() for path in folder.rglob("*") if not path.is_dir()}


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


@dataclass(frozen=True, slots=True)
class _SelfTestRun:
    report: dict[str, object] | None
    problems: list[str]
    timed_out: bool = False


def _selftest(
    run: Runner,
    exe: Path,
    *,
    target: str,
    fixture: Path,
    obj: str,
    out: Path,
    label: str,
    platform: str,
    environ: Mapping[str, str],
) -> _SelfTestRun:
    """One self-test of the installed executable on one Qt platform: the report and the PNG go
    to ``<out>/selftest-<target>[-<label>].{json,png}`` (``label`` is the platform, or
    ``allusers`` for the all-users install)."""
    report = out / meta.report_name("selftest", target, label)
    shot = report.with_suffix(".png")
    for stale in (report, shot):
        stale.unlink(missing_ok=True)
    command = [
        str(exe),
        "--self-test",
        str(fixture),
        obj,
        "--self-test-report",
        str(report),
        "--self-test-shot",
        str(shot),
    ]
    env = {**_scrubbed_environ(environ), "QT_QPA_PLATFORM": platform}
    what = f"self-test ({label})"
    _step(what)
    _say(f"$ set QT_QPA_PLATFORM={platform} && {_show(command)}")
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
        late = f"{what} did not finish within {SELFTEST_TIMEOUT_S:.0f} s"
        return _SelfTestRun(_load_report(report), [late], timed_out=True)
    except OSError as exc:
        return _SelfTestRun(None, [f"{what} could not start: {exc}"])
    if done.stdout:
        _say(done.stdout.rstrip())
    loaded = _load_report(report)
    if loaded is None:
        missing = f"{what} wrote no readable report {report.name} (exit code {done.returncode})"
        return _SelfTestRun(None, [missing])
    problems: list[str] = []
    if done.returncode != 0:
        problems.append(f"{what} exited with {done.returncode}: {_failed_phases(loaded)}")
        tail = loaded.get("log_tail")
        if isinstance(tail, list) and tail:
            _say("\n".join(str(line) for line in tail))
    elif not shot.is_file():
        problems.append(f"{what} wrote no screenshot {shot.name}")
    return _SelfTestRun(loaded, problems)


def _check_object(obj: str) -> None:
    if _MSYS_CONVERTED.match(obj):
        raise meta.ShipError(
            f"the object path {obj!r} looks rewritten by MSYS; run the step with "
            "MSYS_NO_PATHCONV=1 and MSYS2_ARG_CONV_EXCL='*'"
        )
    if not obj.startswith("/"):
        raise meta.ShipError(f"the object path {obj!r} must start with '/'")


def _wait_gone(folder: Path, *, sleep: Callable[[float], None], clock: Callable[[], float]) -> bool:
    deadline = clock() + UNINSTALL_WAIT_S
    while folder.exists():
        if clock() >= deadline:
            return False
        sleep(_POLL_S)
    return True


def _label(platform: str, all_users: bool) -> str:
    if not all_users:
        return platform
    return "allusers" if platform == "offscreen" else f"allusers-{platform}"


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
    registry: WinReg | None = None,
    run: Runner = run_bounded,
    environ: Mapping[str, str] | None = None,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> list[dict[str, object]]:
    """Install ``artifact`` silently, self-test the installed app once per Qt platform, check the
    registry, uninstall and check the cleanup (4.6.8, 6.3); returns the self-test reports in
    ``platforms`` order. Per user: HKCU, ``<RUNNER_TEMP>\\TinyH5 Prüfung``; ``all_users``:
    ``/ALLUSERS``, HKLM, ``<Program Files>\\TinyH5 Prüfung``. Every problem is collected, the
    uninstall always runs, and :class:`ship.meta.ShipError` lists the problems at the end."""
    if meta.target_os(target) != "windows":
        raise meta.ShipError(f"ship.windows smoke-tests Windows targets, not {target}")
    _check_object(obj)
    if not platforms:
        raise meta.ShipError("the smoke test needs at least one Qt platform")
    reg = registry if registry is not None else _winreg()
    env = dict(os.environ if environ is None else environ)
    artifact, fixture = artifact.resolve(), fixture.resolve()
    out, work = out.resolve(), work.resolve()
    for path, what in ((artifact, "installer"), (fixture, "fixture")):
        if not path.is_file():
            raise meta.ShipError(f"the {what} {path} does not exist")
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    version = meta.project_version()
    if all_users:
        root, other_root = reg.HKEY_LOCAL_MACHINE, reg.HKEY_CURRENT_USER
        scope = "all users (HKLM)"
    else:
        root, other_root = reg.HKEY_CURRENT_USER, reg.HKEY_LOCAL_MACHINE
        scope = "this user (HKCU)"
    registry_view, other = _Registry(reg, root), _Registry(reg, other_root)
    install_dir = _install_dir(all_users, work, env)
    if install_dir.exists():
        raise meta.ShipError(f"{install_dir} already exists; remove it before the smoke test")
    for progid in _progid_names():
        if registry_view.exists(f"{_CLASSES}\\{progid}"):
            raise meta.ShipError(
                f"TinyH5 is already registered for {scope} ({progid}); uninstall it first"
            )
    before = _snapshot(registry_view, other)

    log = out / ("install-allusers.log" if all_users else "install.log")
    command = install_command(artifact, install_dir, log, all_users=all_users)
    _step(f"install for {scope}")
    _say(f"$ {command}")
    done = _run(run, command, what="the installer", timeout=INSTALL_TIMEOUT_S)
    if done.returncode != 0:
        log_text = log.read_text(encoding="utf-8", errors="replace") if log.is_file() else ""
        # A half-finished install that already wrote its uninstaller is removed again.
        left = (
            _uninstall(run, install_dir, sleep=sleep, clock=clock)
            if (install_dir / UNINSTALLER_NAME).is_file()
            else []
        )
        raise meta.ShipError(
            f"the installer exited with {done.returncode}; the end of {log.name}:\n"
            f"{_tail(log_text)}" + "".join(f"\n- {item}" for item in left)
        )

    problems: list[str] = []
    reports: list[dict[str, object]] = []
    timed_out = False
    try:
        problems += _installed_problems(registry_view, other, install_dir, before, version)
        installed = _tree(install_dir) if install_dir.is_dir() else set()
        for platform in platforms:
            result = _selftest(
                run,
                install_dir / EXE_NAME,
                target=target,
                fixture=fixture,
                obj=obj,
                out=out,
                label=_label(platform, all_users),
                platform=platform,
                environ=env,
            )
            timed_out = timed_out or result.timed_out
            problems += result.problems
            if result.report is not None:
                reports.append(result.report)
        if install_dir.is_dir():
            added = sorted(_tree(install_dir) - installed)
            if added:
                shown = ", ".join(added[:5]) + (" ..." if len(added) > 5 else "")
                problems.append(f"the app wrote into its install folder: {shown}")
    finally:
        if timed_out:  # a hung worker would keep the install folder in use
            kill = ["taskkill", "/F", "/T", "/IM", EXE_NAME]
            with contextlib.suppress(meta.ShipError):
                _run(run, kill, what="taskkill", timeout=KILL_TIMEOUT_S)
        problems += _uninstall(run, install_dir, sleep=sleep, clock=clock)
    problems += _uninstalled_problems(registry_view, other, before)
    if problems:
        raise meta.ShipError(
            f"the smoke test of {artifact.name} for {scope} found {len(problems)} problem(s):\n"
            + "\n".join(f"- {item}" for item in problems)
        )
    _say(f"smoke test passed for {scope}: {len(reports)} self-test(s), registry and uninstall")
    return reports


def _uninstall(
    run: Runner,
    install_dir: Path,
    *,
    sleep: Callable[[float], None],
    clock: Callable[[], float],
) -> list[str]:
    uninstaller = install_dir / UNINSTALLER_NAME
    if not uninstaller.is_file():
        return [f"uninstall: {uninstaller} does not exist, so nothing was uninstalled"]
    command = uninstall_command(install_dir)
    _step("uninstall")
    _say(f"$ {command}")
    try:
        done = _run(run, command, what="the uninstaller", timeout=UNINSTALL_TIMEOUT_S)
    except meta.ShipError as exc:
        return [f"uninstall: {exc}"]
    problems: list[str] = []
    if done.returncode != 0:
        problems.append(f"uninstall: the uninstaller exited with {done.returncode}")
    if not _wait_gone(install_dir, sleep=sleep, clock=clock):
        left = sorted(_tree(install_dir))
        problems.append(
            f"uninstall: {install_dir} still exists {UNINSTALL_WAIT_S:.0f} s after the "
            f"uninstaller started ({len(left)} files left)"
        )
    return problems
