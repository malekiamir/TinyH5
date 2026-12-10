"""The release build: licences, PyInstaller, bundle check, installer, reports (Milestone 6 contract
4.6.6, 4.7; ``scripts/build_release.py``).

Standard library only (rule 80). PyInstaller runs as ``sys.executable -m PyInstaller``, so the
build must run in the synced build environment (``uv run --no-sync python
scripts/build_release.py``, 3.9); a preflight stops with a :class:`ship.meta.ShipError`
otherwise. Steps (each printed as ``== <step>``, with every command line, secrets redacted):

1. resolve the :class:`ship.meta.BuildContext` (version from ``pyproject.toml``, rule 79) and, on
   a tag run (``GITHUB_REF_TYPE=tag``), check that the tag is ``v<version>``;
2. collect the licence folder (``ship.licenses.collect``) into ``<work>/licenses``; on Windows
   write the version resource (``ship.windows.version_file``);
3. run PyInstaller on ``packaging/tinyh5.spec`` with ``--workpath <work>/pyi --distpath
   <work>/dist`` and ``PYINSTALLER_CONFIG_DIR=<work>/pyinstaller-config``, so its binary cache
   lives and dies with the work folder (rule 83);
4. on Linux, add the licences of the libraries PyInstaller copied from the build system (the
   spec lists them in ``TINYH5_SYSTEM_LIBS_FILE``; ``ship.licenses.linux_system_licenses``) and
   remove the DWARF sections of the bundled ELF files that carry them (``ship.linux.strip_debug``);
5. check the bundle (``ship.bundlecheck``) and write ``<out>/bundle-<target>.json`` (with the
   Linux build-system packages as ``system_packages``); a problem ends the build (exit 1);
6. package it with ``ship.<os>.package(ctx)`` (imported by name, rule 91) into
   ``<out>/<artifact>``, check the bundle again with the installer's size and rewrite
   ``<out>/bundle-<target>.json`` with it (a packaging step that fails leaves the report of 5).

Nothing is written outside ``--work`` and ``--out``. ``--dry-run`` prints every step's commands
and runs none (no PyInstaller, no signing, no network).

The spec imports this module for two helpers that need PyInstaller's analysis results:
:func:`foreign_distributions` (the build fails when it collected a module of a distribution whose
licence the installers do not carry) and :func:`system_libraries` (the Linux libraries taken from
the build system).
"""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import importlib.util
import json
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from types import ModuleType
from typing import Final

from ship import bundlecheck, licenses, meta, smoke

__all__ = [
    "REDACTED",
    "SECRET_ENV",
    "Runner",
    "call",
    "dry_runner",
    "echo",
    "foreign_distributions",
    "main",
    "preflight",
    "pyinstaller_command",
    "read_json_list",
    "redact",
    "run_build",
    "secret_values",
    "step",
    "system_libraries",
    "tool_versions",
    "write_json_list",
]

Runner = Callable[..., subprocess.CompletedProcess[str]]

REDACTED: Final = "<redacted>"
#: Variables that hold secrets in CI (contract 4.10): their values never appear in printed
#: command lines or tool output, wherever they occur.
SECRET_ENV: Final = (
    "MACOS_CERTIFICATE_P12_BASE64",
    "MACOS_CERTIFICATE_PASSWORD",
    "MACOS_SIGNING_IDENTITY",
    "MACOS_NOTARY_KEY_P8_BASE64",
    "MACOS_NOTARY_KEY_ID",
    "MACOS_NOTARY_ISSUER_ID",
    "WINDOWS_CERTIFICATE_PFX_BASE64",
    "WINDOWS_CERTIFICATE_PASSWORD",
)
#: The spec's inputs (contract 3.10 and the wave-1 notes 3.2).
SPEC_ENV: Final = (
    "TINYH5_TARGET",
    "TINYH5_VERSION",
    "TINYH5_LICENSES_DIR",
    "TINYH5_VERSION_FILE",
    "TINYH5_PRUNED_FILE",
    "TINYH5_SYSTEM_LIBS_FILE",
)
#: Modules that belong to PyInstaller's bootstrap (they map to no distribution by import name).
_PYINSTALLER_OWN: Final = ("pyimod", "pyi_rth_", "_pyi_rth_utils", "_pyi_")
_ALLOWED_EXTRA: Final = frozenset({"pyinstaller"})
_THUMBPRINT: Final = re.compile(r"[0-9A-Fa-f]{40}")
_ERROR_TAIL: Final = 20
_STARTED: Final = time.perf_counter()


# ---------------------------------------------------------------------------------------------
# printing and running commands
# ---------------------------------------------------------------------------------------------
def step(name: str) -> None:
    """Print ``== <name>`` with the seconds since the tool started (the build's step times)."""
    print(f"== {name} [{time.perf_counter() - _STARTED:.1f} s]", flush=True)


def secret_values(
    environ: Mapping[str, str] | None = None, extra: Iterable[str | None] = ()
) -> list[str]:
    """The secret strings to hide: the values of :data:`SECRET_ENV` set in ``environ`` (default
    ``os.environ``) and ``extra`` (e.g. the signing identity), without empty ones and ``-`` (the
    ad hoc identity), longest first."""
    env = os.environ if environ is None else environ
    values = {env.get(name, "") for name in SECRET_ENV} | {value or "" for value in extra}
    return sorted((v for v in values if v.strip() and v != "-"), key=lambda v: (-len(v), v))


def redact(command: Iterable[object], secrets: Iterable[str] = ()) -> list[str]:
    """``command`` as strings, every secret (``secrets`` and :func:`secret_values`) replaced
    by :data:`REDACTED`, also inside a longer argument such as ``--key=<secret>``."""
    hidden = secret_values(extra=secrets)
    shown: list[str] = []
    for arg in command:
        text = str(arg)
        for secret in hidden:
            text = text.replace(secret, REDACTED)
        shown.append(text)
    return shown


def _redact_text(text: str, secrets: Iterable[str]) -> str:
    for secret in secret_values(extra=secrets):
        text = text.replace(secret, REDACTED)
    return text


def echo(
    command: Iterable[object], secrets: Iterable[str] = (), env: Mapping[str, str] | None = None
) -> str:
    """Print ``$ <command>`` (redacted, shell-quoted) and, when ``env`` is given, the variables
    the command gets on top of the inherited environment; returns the printed command."""
    shown = shlex.join(redact(command, secrets))
    print(f"$ {shown}", flush=True)
    added = dict(env or {})
    for key in sorted(added):
        print(f"    with {key}={shlex.quote(_redact_text(added[key], secrets))}", flush=True)
    return shown


def dry_runner(command: Sequence[object], **_kwargs: object) -> subprocess.CompletedProcess[str]:
    """A runner that runs nothing (``--dry-run``): every command succeeds with no output."""
    return subprocess.CompletedProcess([str(arg) for arg in command], 0, stdout="", stderr="")


def call(
    command: Sequence[object],
    *,
    run: Runner = subprocess.run,
    secrets: Iterable[str] = (),
    env: Mapping[str, str] | None = None,
    extra_env: Mapping[str, str] | None = None,
    cwd: Path | None = None,
    timeout: float | None = None,
    capture: bool = True,
) -> subprocess.CompletedProcess[str]:
    """Print and run ``command``; :class:`ship.meta.ShipError` (redacted) when it cannot start,
    times out or exits non-zero. ``extra_env`` is added to ``env`` (default ``os.environ``) and
    printed; ``capture=False`` lets the output stream to the console."""
    secrets = list(secrets)
    shown = echo(command, secrets, extra_env)
    full_env = None
    if env is not None or extra_env is not None:
        full_env = {**(os.environ if env is None else env), **(extra_env or {})}
    options: dict[str, object] = {"env": full_env, "cwd": cwd, "timeout": timeout, "check": False}
    if capture:
        options.update(capture_output=True, encoding="utf-8", errors="replace")
    try:
        done = run([str(arg) for arg in command], **options)
    except subprocess.TimeoutExpired as exc:
        raise meta.ShipError(f"{shown} did not finish within {timeout:.0f} s") from exc
    except (OSError, subprocess.SubprocessError) as exc:
        raise meta.ShipError(f"{shown} could not run: {exc}") from exc
    if done.returncode != 0:
        output = "\n".join(part for part in (done.stdout, done.stderr) if part)
        tail = "\n".join(output.strip().splitlines()[-_ERROR_TAIL:])
        detail = f":\n{_redact_text(tail, secrets)}" if tail else ""
        raise meta.ShipError(f"{shown} exited with {done.returncode}{detail}")
    return done


# ---------------------------------------------------------------------------------------------
# helpers for the spec
# ---------------------------------------------------------------------------------------------
def _norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _top_names(entries: Iterable[tuple[str, ...] | str]) -> set[str]:
    """Top-level names: the first folder of a destination path, else the part of a module or
    file name before its first dot (``numpy.linalg`` and ``_ssl.pyd`` give ``numpy``, ``_ssl``)."""
    names: set[str] = set()
    for entry in entries:
        name = (entry if isinstance(entry, str) else entry[0]).replace("\\", "/")
        names.add(name.split("/", 1)[0] if "/" in name else name.split(".", 1)[0])
    return names


def foreign_distributions(
    entries: Iterable[tuple[str, ...] | str],
    mapping: Mapping[str, Sequence[str]] | None = None,
) -> dict[str, list[str]]:
    """``{distribution: [top-level names]}`` of collected entries (module names, or PyInstaller
    TOC tuples whose first item is a module name or a ``/``-separated destination) that belong
    (``mapping``, default ``importlib.metadata.packages_distributions()``) to a distribution
    outside ``ship.licenses.RUNTIME_DISTS`` and PyInstaller; the standard library and
    PyInstaller's bootstrap modules are never foreign. A non-empty result means the installers
    would carry code whose licence their licence folder lacks (wave-1 review R2)."""
    dists = importlib.metadata.packages_distributions() if mapping is None else mapping
    allowed = {_norm(name) for name in licenses.RUNTIME_DISTS} | _ALLOWED_EXTRA
    foreign: dict[str, list[str]] = {}
    for top in sorted(_top_names(entries)):
        if top in sys.stdlib_module_names or top.startswith(_PYINSTALLER_OWN):
            continue
        owners = list(dists.get(top, ()))
        if not owners or any(_norm(owner) in allowed for owner in owners):
            continue
        for owner in owners:
            foreign.setdefault(owner, []).append(top)
    return foreign


def system_libraries(
    binaries: Iterable[tuple[str, str, str]], prefixes: Iterable[str]
) -> list[str]:
    """The source paths of the top-level ``lib*.so*`` ``BINARY`` entries whose source lies
    outside every folder of ``prefixes`` (``sys.base_prefix``, ``sys.prefix``, site-packages):
    what PyInstaller copied from the Linux build system (wave-1 notes 3.2)."""
    roots = [os.path.realpath(prefix).rstrip("/\\") + os.sep for prefix in prefixes if prefix]
    found: set[str] = set()
    for dest, src, typecode in binaries:
        name = dest.replace("\\", "/")
        if typecode != "BINARY" or "/" in name or not name.startswith("lib"):
            continue
        if not (name.endswith(".so") or ".so." in name):
            continue
        real = os.path.realpath(src)
        if not any(real.startswith(root) for root in roots):
            found.add(src)
    return sorted(found)


def write_json_list(path: str | Path, items: Iterable[str]) -> None:
    """Write ``items`` as a JSON list (the spec's ``TINYH5_PRUNED_FILE`` and
    ``TINYH5_SYSTEM_LIBS_FILE``)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(sorted(items), indent=1) + "\n", encoding="utf-8")


def read_json_list(path: Path) -> list[str]:
    """A JSON list of strings written by :func:`write_json_list`."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise meta.ShipError(f"cannot read {path}: {exc}") from exc
    if not isinstance(data, list) or not all(isinstance(item, str) for item in data):
        raise meta.ShipError(f"{path} is not a JSON list of strings")
    return list(data)


# ---------------------------------------------------------------------------------------------
# the steps
# ---------------------------------------------------------------------------------------------
def preflight(version: str) -> None:
    """Raise :class:`ship.meta.ShipError` unless PyInstaller and the ``tinyh5`` dist-info of
    ``version`` are importable from this interpreter (the synced build environment, 3.9)."""
    message = (
        f"PyInstaller and the tinyh5 dist-info must be importable from {sys.executable}; "
        "run through 'uv run --no-sync'"
    )
    if importlib.util.find_spec("PyInstaller") is None:
        raise meta.ShipError(message)
    try:
        installed = importlib.metadata.version("tinyh5")
    except importlib.metadata.PackageNotFoundError as exc:
        raise meta.ShipError(message) from exc
    if installed != version:
        raise meta.ShipError(
            f"the tinyh5 dist-info in {sys.executable}'s environment is {installed}, but "
            f"pyproject.toml says {version}; sync the build environment again"
        )


def pyinstaller_command(
    ctx: meta.BuildContext, version_file: Path | None = None
) -> tuple[list[str], dict[str, str]]:
    """PyInstaller's command line and the variables it gets on top of the environment: the
    spec's inputs and ``PYINSTALLER_CONFIG_DIR=<work>/pyinstaller-config``."""
    command = [
        sys.executable,
        "-m",
        "PyInstaller",
        str(ctx.repo / "packaging" / "tinyh5.spec"),
        "--noconfirm",
        "--clean",
        "--log-level",
        "WARN",
        "--workpath",
        str(ctx.work / "pyi"),
        "--distpath",
        str(ctx.work / "dist"),
    ]
    env = {
        "TINYH5_TARGET": ctx.target,
        "TINYH5_VERSION": ctx.version,
        "TINYH5_LICENSES_DIR": str(ctx.work / "licenses"),
        "PYINSTALLER_CONFIG_DIR": str(ctx.work / "pyinstaller-config"),
    }
    system = meta.target_os(ctx.target)
    if system == "windows":
        if version_file is None:
            raise meta.ShipError("a Windows build needs its version resource file")
        env["TINYH5_VERSION_FILE"] = str(version_file)
    if system == "linux":
        env["TINYH5_PRUNED_FILE"] = str(ctx.work / "pruned.json")
        env["TINYH5_SYSTEM_LIBS_FILE"] = str(ctx.work / "system-libs.json")
    return command, env


def tool_versions(ctx: meta.BuildContext, module: ModuleType | None = None) -> dict[str, str]:
    """The tools the build used (the bundle report's ``tools``): PyInstaller, Python and, per
    OS, ``hdiutil`` (the macOS release), Inno Setup (``INNO_VERSION``, set by CI's check step),
    or appimagetool, the AppImage runtime and glibc."""
    tools = {"Python": platform.python_version()}
    try:
        tools["PyInstaller"] = importlib.metadata.version("pyinstaller")
    except importlib.metadata.PackageNotFoundError:
        tools["PyInstaller"] = "not installed"
    system = meta.target_os(ctx.target)
    if system == "macos":
        tools["hdiutil"] = f"macOS {platform.mac_ver()[0] or 'unknown'}"
    elif system == "windows":
        tools["Inno Setup"] = os.environ.get("INNO_VERSION", "").strip() or "unknown"
    else:
        tool = getattr(module, "APPIMAGETOOL", None)
        url = tool[0] if isinstance(tool, tuple) and tool else ""
        match = re.search(r"/download/([^/]+)/", str(url))
        tools["appimagetool"] = match.group(1) if match else "unknown"
        tools["type2-runtime"] = licenses.APPIMAGE_RUNTIME_VERSION
        libc, libc_version = platform.libc_ver()
        tools["glibc"] = libc_version if libc == "glibc" and libc_version else "unknown"
    return dict(sorted(tools.items()))


def _os_module(ctx: meta.BuildContext) -> ModuleType:
    name = f"ship.{meta.target_os(ctx.target)}"
    try:
        return importlib.import_module(name)
    except ImportError as exc:
        raise meta.ShipError(f"{name} is not available: {exc}") from exc


def _write_report(
    ctx: meta.BuildContext, report: bundlecheck.BundleReport, packages: Sequence[str]
) -> Path:
    data = report.to_json()
    data["system_packages"] = list(packages)
    path = ctx.out / meta.report_name("bundle", ctx.target)
    smoke.write_json(path, data)
    return path


def _print_report(report: bundlecheck.BundleReport) -> None:
    for problem in report.problems:
        print(f"problem: {problem}")
    size = f"{report.bundle_bytes / (1024 * 1024):.1f} MiB"
    line = f"bundle: {report.files} files, {size}, {report.floor.binaries} binaries"
    if report.installer_bytes is not None:
        line += f"; installer {report.installer} {report.installer_bytes / 1_000_000:.1f} MB"
    print(line, flush=True)


def _system_licences(ctx: meta.BuildContext, run: Runner) -> tuple[list[str], list[str]]:
    """Linux: the pruned names and the build-system packages whose licences were added."""
    pruned_file = ctx.work / "pruned.json"
    libs_file = ctx.work / "system-libs.json"
    dest = ctx.onedir() / "_internal" / "licenses"
    step("Linux build-system licences")
    if ctx.dry_run:
        print(f"(the spec lists the libraries in {libs_file}; for each library and package:)")
        echo(
            [
                "rpm",
                "-qf",
                "--queryformat",
                "%{NAME}\\t%{VERSION}-%{RELEASE}\\t%{LICENSE}\\t%{URL}\\n",
                "<library>",
            ]
        )
        echo(["rpm", "-qL", "<package>"])
        print(f"(licence files copied to {dest / licenses.SYSTEM_FOLDER}, notices appended)")
        return [], []
    pruned = read_json_list(pruned_file)
    libraries = [Path(item) for item in read_json_list(libs_file)]
    if pruned:
        print(f"pruned: {', '.join(pruned)}")
    components = licenses.linux_system_licenses(dest, libraries, run=run)
    licenses.append_notices(dest, components)
    packages = [item.name.split(" (", 1)[0] for item in components]
    print(f"build-system packages: {', '.join(packages) or 'none'}", flush=True)
    return pruned, packages


def _strip_debug(ctx: meta.BuildContext, module: ModuleType, run: Runner) -> None:
    """Linux: ``ship.linux.strip_debug`` on the bundle, each file and the bytes it saved."""
    step("Linux debug sections")
    if ctx.dry_run:
        echo([module.STRIP, "--strip-debug", "<each bundled ELF file with DWARF sections>"])
        return
    stripped = module.strip_debug(ctx.onedir(), run=run)
    for rel, before, after in stripped:
        print(f"stripped {rel}: {before:,} -> {after:,} bytes")
    saved = sum(before - after for _rel, before, after in stripped)
    print(f"files stripped: {len(stripped)}; bytes saved: {saved:,}", flush=True)


def run_build(
    ctx: meta.BuildContext, *, skip_installer: bool = False, run: Runner | None = None
) -> int:
    """Run the build of ``ctx`` (module docstring); 0 when the bundle (and installer) pass,
    1 when a check fails. A step that cannot run raises :class:`ship.meta.ShipError`."""
    runner: Runner = run if run is not None else (dry_runner if ctx.dry_run else subprocess.run)
    system = meta.target_os(ctx.target)
    note = " (dry run: nothing runs)" if ctx.dry_run else ""
    step(f"TinyH5 {ctx.version} for {ctx.target}{note}")
    print(f"work folder {ctx.work}; output folder {ctx.out}")
    if os.environ.get("GITHUB_REF_TYPE") == "tag":
        meta.check_tag(os.environ.get("GITHUB_REF_NAME", ""), ctx.version)
    if not ctx.dry_run:
        preflight(ctx.version)
    ctx.work.mkdir(parents=True, exist_ok=True)
    ctx.out.mkdir(parents=True, exist_ok=True)

    step("licences")
    licence_dir = ctx.work / "licenses"
    if ctx.dry_run:
        print(f"(ship.licenses.collect into {licence_dir} for {ctx.target})")
    else:
        inventory = licenses.collect(licence_dir, target=ctx.target, repo=ctx.repo)
        print(f"{len(inventory.components)} components, {len(inventory.files)} files")
    version_file: Path | None = None
    # Windows needs its module for the version resource, Linux for the appimagetool version.
    module = None if system == "macos" else _os_module(ctx)
    if module is not None and system == "windows":
        step("Windows version resource")
        version_file = Path(module.version_file(ctx))
        print(f"version resource {version_file}")

    step("PyInstaller")
    command, extra = pyinstaller_command(ctx, version_file)
    call(command, run=runner, extra_env=extra, cwd=ctx.work, capture=False)
    pruned: list[str] = []
    packages: list[str] = []
    if system == "linux":
        pruned, packages = _system_licences(ctx, runner)
        _strip_debug(ctx, module or _os_module(ctx), runner)

    tools = tool_versions(ctx, module)
    step("bundle check")
    if ctx.dry_run:
        print(f"(ship.bundlecheck.check {ctx.onedir()} for {ctx.target})")
    else:
        report = bundlecheck.check(
            ctx.onedir(), ctx.target, version=ctx.version, tools=tools, pruned=pruned
        )
        _print_report(report)
        written = _write_report(ctx, report, packages)
        if not report.ok or skip_installer:
            print(f"wrote {written}")
            return 0 if report.ok else 1
        # Written now, so that a packaging step that fails (ISCC, signing, appimagetool,
        # hdiutil, notarization) still leaves the bundle's sizes and libraries for the uploaded
        # artifact; rewritten with the installer's size after the second check.
        print(f"wrote {written} (rewritten with the installer's size below)")
    if skip_installer:
        print("(--skip-installer: no installer)")
        return 0

    module = module or _os_module(ctx)
    step(f"installer ({module.__name__})")
    made = Path(module.package(ctx))
    artifact = ctx.out / meta.artifact_name(ctx.target, ctx.version)
    if ctx.dry_run:
        print(f"(the installer {artifact} and {ctx.out / meta.report_name('bundle', ctx.target)})")
        return 0
    if made.resolve() != artifact.resolve():
        artifact.unlink(missing_ok=True)
        shutil.move(str(made), str(artifact))
    step("bundle check with the installer")
    report = bundlecheck.check(
        ctx.onedir(),
        ctx.target,
        version=ctx.version,
        installer=artifact,
        tools=tools,
        pruned=pruned,
    )
    _print_report(report)
    print(f"wrote {artifact} and {_write_report(ctx, report, packages)}", flush=True)
    return 0 if report.ok else 1


# ---------------------------------------------------------------------------------------------
# the command line
# ---------------------------------------------------------------------------------------------
def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="build_release.py",
        description="Build TinyH5's one-folder bundle and installer for one target. Run it in "
        "the synced build environment: uv run --no-sync python scripts/build_release.py ...",
    )
    parser.add_argument("--target", required=True, choices=meta.TARGETS, help="the build target")
    parser.add_argument("--work", required=True, type=Path, metavar="DIR", help="scratch folder")
    parser.add_argument("--out", required=True, type=Path, metavar="DIR", help="output folder")
    parser.add_argument(
        "--sign-identity",
        metavar="ID",
        help="(macOS) codesign identity; without it the app is signed ad hoc",
    )
    parser.add_argument(
        "--entitlements",
        type=Path,
        metavar="PATH",
        help="(macOS) entitlements (default packaging/macos/entitlements.plist)",
    )
    parser.add_argument(
        "--notarize",
        action="store_true",
        help="(macOS) notarize and staple the disk image (needs --sign-identity)",
    )
    parser.add_argument(
        "--sign-sha1",
        metavar="THUMBPRINT",
        help="(Windows) sign with the certificate of this thumbprint in the user's store",
    )
    parser.add_argument(
        "--skip-installer", action="store_true", help="build and check the bundle only"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="print the commands of every step, run none"
    )
    return parser


def _context(parser: argparse.ArgumentParser, args: argparse.Namespace) -> meta.BuildContext:
    system = meta.target_os(args.target)
    identity = (args.sign_identity or "").strip() or None
    thumbprint = (args.sign_sha1 or "").strip() or None
    if system != "macos" and (identity or args.entitlements or args.notarize):
        parser.error("--sign-identity, --entitlements and --notarize are for macOS targets")
    if system != "windows" and thumbprint:
        parser.error("--sign-sha1 is for the Windows target")
    if args.notarize and identity in (None, "-"):
        parser.error("--notarize needs a Developer ID signature: pass --sign-identity")
    if thumbprint and _THUMBPRINT.fullmatch(thumbprint) is None:
        parser.error("--sign-sha1 must be a certificate thumbprint (40 hexadecimal digits)")
    if args.work.absolute() == args.out.absolute():
        parser.error("--work and --out must be different folders")
    repo = meta.REPO_ROOT
    entitlements = args.entitlements
    if system == "macos" and entitlements is None:
        entitlements = repo / "packaging" / "macos" / "entitlements.plist"
    return meta.BuildContext(
        target=args.target,
        version=meta.project_version(repo),
        repo=repo,
        work=args.work.absolute(),
        out=args.out.absolute(),
        sign_identity=identity,
        entitlements=None if entitlements is None else entitlements.absolute(),
        notarize=bool(args.notarize),
        windows_cert_sha1=thumbprint,
        dry_run=bool(args.dry_run),
    )


def main(argv: Sequence[str] | None = None) -> int:
    """``build_release.py`` (contract 4.7): 0 success, 1 a check or tool failed, 2 usage."""
    meta.utf8_output()  # printed paths read back exactly, whatever the code page
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        ctx = _context(parser, args)
        return run_build(ctx, skip_installer=bool(args.skip_installer))
    except meta.ShipError as exc:
        print(
            f"build_release: {_redact_text(str(exc), [args.sign_identity or ''])}", file=sys.stderr
        )
        return 1
