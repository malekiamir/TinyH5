"""macOS packaging: inside-out signing, the ``.dmg``, notarization and stapling, mounting, the
smoke test and the LaunchServices launch check (Milestone 6 contract 3.4, 3.8, 3.11, 4.6.7, 8.5).

Standard library only (rule 80); the tools (``codesign``, ``ditto``, ``hdiutil``, ``xcrun``,
``open``, ``lsregister``) run only when a step runs, so the module imports anywhere and the tests
drive every step with recording runners.

* :func:`sign_app` signs every Mach-O file of the bundle deepest first with the hardened runtime,
  then the executable and the app with ``packaging/macos/entitlements.plist``, and verifies the
  result; the identity ``-`` signs ad hoc (``--timestamp=none``) [HR1].
* :func:`make_dmg` stages the app (copied with ``ditto``, which keeps the ``Frameworks`` to
  ``Resources`` links and the signature) and an ``/Applications`` link and makes a ULMO image
  [DM1]; ``hdiutil create`` and ``attach`` are tried up to three times, five seconds apart, on
  "Resource busy" (a known hosted-runner flake).
* :func:`notarize` submits with an App Store Connect API key and waits; :func:`staple` staples and
  validates the ticket. The key comes from the environment of the build step:
  :data:`NOTARY_KEY_FILE_ENV` (the ``.p8`` file the workflow decoded), :data:`NOTARY_KEY_ID_ENV`
  and :data:`NOTARY_ISSUER_ENV`; the id and issuer are secrets and print as ``<redacted>``.
* :func:`smoke` runs the installed app's self-test from the mounted image once per Qt platform
  and, when ``offscreen`` is among them, once more offscreen from a ``ditto`` copy in
  ``<work>/Apps Ü/`` (a space and a non-ASCII letter; a cocoa-only run, CI's second macOS smoke
  step, does not repeat it), without ``MallocLargeCache`` and ``TINYH5_NO_REEXEC`` (the frozen app
  must re-execute itself, 3.4), and verifies the signatures.
* :func:`launchservices_check` opens a document with ``open -W -n -a <copy>`` and checks the
  app's log: the ``LSEnvironment`` policy, no re-exec, the ``QFileOpenEvent`` and the file
  selected at the quit (3.8); the copy is unregistered from LaunchServices afterwards. It runs on
  the ``cocoa`` platform (:data:`LAUNCH_QT_PLATFORM`): only Qt's cocoa plugin installs the
  application delegate that turns LaunchServices' open-document event into a ``QFileOpenEvent``.
  With ``offscreen`` the event never arrives and the app quits at the quit hook's one-minute cap
  with nothing open (measured 2026-11-29: offscreen no open line in 64 s, cocoa the open line and
  the quit in 3.0 s), so the check keeps the quit hook and ``TINYH5_TEST_EXPECT_FILES=1`` instead.

A native Qt platform (``cocoa``) opens a real window for a few seconds and quits by itself
(rule 89's exception for CI and the brief local checks of 8.5 and 13 L-2).
"""

from __future__ import annotations

import contextlib
import json
import os
import plistlib
import posixpath
import shutil
import signal
import subprocess
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Final

from ship import build, meta
from ship import smoke as smoke_reports

__all__ = [
    "COPY_FOLDER",
    "HDIUTIL_RETRY_S",
    "HDIUTIL_TRIES",
    "LAUNCH_QT_PLATFORM",
    "LAUNCH_TIMEOUT_S",
    "LSREGISTER",
    "NOTARY_ISSUER_ENV",
    "NOTARY_KEY_FILE_ENV",
    "NOTARY_KEY_ID_ENV",
    "SMOKE_TIMEOUT_S",
    "LaunchCheckError",
    "copy_app",
    "dmg_command",
    "launchservices_check",
    "launchservices_command",
    "macho_files",
    "make_dmg",
    "match_launch_log",
    "mount",
    "notarize",
    "notarize_command",
    "package",
    "run_app",
    "sign_app",
    "sign_command",
    "sign_dmg",
    "smoke",
    "staple",
]

Runner = build.Runner

LSREGISTER: Final = (
    "/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/"
    "Support/lsregister"
)
HDIUTIL_TRIES: Final = 3
HDIUTIL_RETRY_S: Final = 5.0
_BUSY: Final = "Resource busy"
#: The Qt platform of the LaunchServices launch: the open-document event needs cocoa's
#: application delegate (module docstring); the quit hook ends the run within seconds.
LAUNCH_QT_PLATFORM: Final = "cocoa"
#: Each self-test of the installed app (4.6.7) and the LaunchServices launch (3.8).
SMOKE_TIMEOUT_S: Final = 240.0
LAUNCH_TIMEOUT_S: Final = 120.0
NOTARY_TIMEOUT_S: Final = 35 * 60.0
#: After the app's own process ended, how long its worker and resource tracker may linger.
_LEFTOVER_GRACE_S: Final = 10.0
#: The folder of the copied app: a space and a non-ASCII letter (8.5).
COPY_FOLDER: Final = "Apps Ü"
#: The build step's variables for notarization: the ``.p8`` key file the workflow's "Write the
#: notarization key" step decoded under ``$RUNNER_TEMP``, the key id and the issuer (both
#: secrets, contract 4.10).
NOTARY_KEY_FILE_ENV: Final = "MACOS_NOTARY_KEY_PATH"
NOTARY_KEY_ID_ENV: Final = "MACOS_NOTARY_KEY_ID"
NOTARY_ISSUER_ENV: Final = "MACOS_NOTARY_ISSUER_ID"
_APP: Final = f"{meta.APP_NAME}.app"
_LOG_TAIL: Final = 40
_FAT_MAX_ARCHS: Final = 30
_MACHO_THIN: Final = frozenset(
    {b"\xfe\xed\xfa\xce", b"\xfe\xed\xfa\xcf", b"\xce\xfa\xed\xfe", b"\xcf\xfa\xed\xfe"}
)
_MACHO_FAT: Final = frozenset({b"\xca\xfe\xba\xbe", b"\xca\xfe\xba\xbf"})
#: Log texts of 3.4 and 3.8 (``tinyh5/app.py``, ``tinyh5/ui/open_flows.py``).
POLICY_LINE: Final = "allocator policy: MallocLargeCache=0"
REEXEC_LINE: Final = "re-executing the app"
OPEN_LINE: Final = "the system asked to open "
QUIT_LINE: Final = "TINYH5_TEST_QUIT_AFTER_MS: quitting with "


class LaunchCheckError(meta.ShipError):
    """The LaunchServices launch failed; ``log_tail`` holds the app log's last lines."""

    def __init__(self, message: str, log_tail: Sequence[str] = ()) -> None:
        super().__init__(message)
        self.log_tail = list(log_tail)


# ---------------------------------------------------------------------------------------------
# signing
# ---------------------------------------------------------------------------------------------
def _is_macho(path: Path) -> bool:
    try:
        with path.open("rb") as handle:
            head = handle.read(8)
    except OSError:
        return False
    if head[:4] in _MACHO_THIN:
        return True
    # a CAFEBABE file with more than 30 slices is a Java class file, not a fat Mach-O
    return head[:4] in _MACHO_FAT and len(head) == 8 and int.from_bytes(head[4:], "big") <= 30


def macho_files(app: Path) -> list[Path]:
    """Every regular Mach-O file under ``Contents/Frameworks`` and ``Contents/Resources``
    (symbolic links are skipped, never followed), deepest first, then by path."""
    found: list[Path] = []
    for folder in (app / "Contents" / "Frameworks", app / "Contents" / "Resources"):
        if not folder.is_dir():
            continue
        for dirpath, _dirnames, filenames in os.walk(folder, followlinks=False):
            for name in filenames:
                path = Path(dirpath, name)
                if not path.is_symlink() and path.is_file() and _is_macho(path):
                    found.append(path)

    def order(path: Path) -> tuple[int, str]:
        rel = path.relative_to(app)
        return (-len(rel.parts), rel.as_posix())

    return sorted(found, key=order)


def sign_command(path: Path, identity: str, *, entitlements: Path | None = None) -> list[str]:
    """``codesign --force --options runtime --timestamp --sign <identity> [--entitlements E]
    <path>``; ``--timestamp=none`` for the ad hoc identity ``-`` (3.11)."""
    stamp = "--timestamp=none" if identity == "-" else "--timestamp"
    command = ["codesign", "--force", "--options", "runtime", stamp, "--sign", identity]
    if entitlements is not None:
        command += ["--entitlements", str(entitlements)]
    return [*command, str(path)]


def _secrets(identity: str | None) -> list[str]:
    return [identity] if identity and identity != "-" else []


def sign_app(app: Path, identity: str, entitlements: Path, *, run: Runner = subprocess.run) -> int:
    """Sign ``app`` inside out (module docstring) and verify it with ``codesign --verify
    --strict --deep``; returns the number of signatures made (nested files, the executable and
    the app)."""
    executable = app / "Contents" / "MacOS" / meta.APP_NAME
    if not executable.is_file():
        raise meta.ShipError(f"{app} has no executable {executable.name}")
    if not entitlements.is_file():
        raise meta.ShipError(f"the entitlements file {entitlements} does not exist")
    secrets = _secrets(identity)
    nested = macho_files(app)
    for path in nested:
        build.call(sign_command(path, identity), run=run, secrets=secrets)
    build.call(
        sign_command(executable, identity, entitlements=entitlements), run=run, secrets=secrets
    )
    build.call(sign_command(app, identity, entitlements=entitlements), run=run, secrets=secrets)
    build.call(["codesign", "--verify", "--strict", "--deep", "--verbose=2", str(app)], run=run)
    return len(nested) + 2


# ---------------------------------------------------------------------------------------------
# disk images
# ---------------------------------------------------------------------------------------------
def _hdiutil(
    command: Sequence[str], *, run: Runner, sleep: Callable[[float], None]
) -> subprocess.CompletedProcess[str]:
    """Run an ``hdiutil`` command, again after :data:`HDIUTIL_RETRY_S` on "Resource busy", at
    most :data:`HDIUTIL_TRIES` times; any other failure raises at once."""
    attempt = 1
    while True:
        try:
            return build.call(command, run=run)
        except meta.ShipError as exc:
            if _BUSY not in str(exc) or attempt >= HDIUTIL_TRIES:
                raise
        print(f"hdiutil: resource busy; trying again in {HDIUTIL_RETRY_S:.0f} s", flush=True)
        sleep(HDIUTIL_RETRY_S)
        attempt += 1


def copy_app(source: Path, dest: Path, *, run: Runner = subprocess.run) -> Path:
    """Copy an app bundle with ``ditto`` (links and signature kept); returns ``dest``."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    build.call(["ditto", str(source), str(dest)], run=run)
    return dest


def dmg_command(stage: Path, dmg: Path, *, volname: str = meta.APP_NAME) -> list[str]:
    """``hdiutil create -volname <volname> -srcfolder <stage> -fs HFS+ -format ULMO -ov <dmg>``:
    the smallest image (40.8 MB against 59.0 MB UDZO [DM1]), readable on macOS 10.15+."""
    return [
        "hdiutil",
        "create",
        "-volname",
        volname,
        "-srcfolder",
        str(stage),
        "-fs",
        "HFS+",
        "-format",
        "ULMO",
        "-ov",
        str(dmg),
    ]


def make_dmg(
    app: Path,
    dmg: Path,
    *,
    volname: str = meta.APP_NAME,
    run: Runner = subprocess.run,
    sleep: Callable[[float], None] = time.sleep,
    stage: Path | None = None,
) -> Path:
    """Make the ULMO disk image ``dmg`` holding ``app`` and an ``Applications`` link (3.11); the
    staging folder (default ``<dmg>.stage`` beside it) is removed afterwards."""
    stage = stage if stage is not None else dmg.with_name(dmg.name + ".stage")
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    try:
        copy_app(app, stage / app.name, run=run)
        os.symlink("/Applications", stage / "Applications")
        dmg.parent.mkdir(parents=True, exist_ok=True)
        _hdiutil(dmg_command(stage, dmg, volname=volname), run=run, sleep=sleep)
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    return dmg


def sign_dmg(dmg: Path, identity: str, *, run: Runner = subprocess.run) -> None:
    """Sign the disk image with a Developer ID identity (never ad hoc) and verify it."""
    if identity == "-":
        raise meta.ShipError("a disk image is signed only with a Developer ID identity")
    command = ["codesign", "--force", "--sign", identity, "--timestamp", str(dmg)]
    build.call(command, run=run, secrets=_secrets(identity))
    build.call(["codesign", "--verify", "--verbose=2", str(dmg)], run=run)


def _mount_point(output: str) -> Path:
    start = output.find("<?xml")
    try:
        data = plistlib.loads(output[max(start, 0) :].encode("utf-8"))
    except (plistlib.InvalidFileException, ValueError) as exc:
        raise meta.ShipError(f"hdiutil attach printed no property list: {exc}") from exc
    entities = data.get("system-entities", []) if isinstance(data, dict) else []
    for entity in entities:
        point = entity.get("mount-point") if isinstance(entity, dict) else None
        if isinstance(point, str) and point:
            return Path(point)
    raise meta.ShipError("hdiutil attach mounted no volume")


@contextlib.contextmanager
def mount(
    dmg: Path, *, run: Runner = subprocess.run, sleep: Callable[[float], None] = time.sleep
) -> Iterator[Path]:
    """Attach ``dmg`` read-only without Finder (``-nobrowse -readonly -noautoopen``) and yield
    its mount point; detached on exit (forced after three busy tries)."""
    command = ["hdiutil", "attach", "-nobrowse", "-readonly", "-noautoopen", "-plist", str(dmg)]
    point = _mount_point(_hdiutil(command, run=run, sleep=sleep).stdout or "")
    try:
        yield point
    finally:
        for attempt in range(1, HDIUTIL_TRIES + 1):
            force = ["-force"] if attempt == HDIUTIL_TRIES else []
            try:
                build.call(["hdiutil", "detach", *force, str(point)], run=run)
                break
            except meta.ShipError as exc:
                if attempt == HDIUTIL_TRIES:
                    print(f"warning: could not detach {point}: {exc}", flush=True)
                else:
                    sleep(HDIUTIL_RETRY_S)


# ---------------------------------------------------------------------------------------------
# notarization
# ---------------------------------------------------------------------------------------------
def _notary_auth(key: Path, key_id: str, issuer: str) -> list[str]:
    return ["--key", str(key), "--key-id", key_id, "--issuer", issuer]


def notarize_command(dmg: Path, *, key: Path, key_id: str, issuer: str) -> list[str]:
    """``xcrun notarytool submit <dmg> --key … --key-id … --issuer … --wait --timeout 30m
    --output-format json`` [SG1]."""
    return [
        "xcrun",
        "notarytool",
        "submit",
        str(dmg),
        *_notary_auth(key, key_id, issuer),
        "--wait",
        "--timeout",
        "30m",
        "--output-format",
        "json",
    ]


def notarize(
    dmg: Path, *, key: Path, key_id: str, issuer: str, run: Runner = subprocess.run
) -> str:
    """Submit ``dmg`` for notarization and wait; returns the submission id. A status other than
    ``Accepted`` prints the notary log and raises :class:`ship.meta.ShipError`."""
    secrets = [key_id, issuer]
    done = build.call(
        notarize_command(dmg, key=key, key_id=key_id, issuer=issuer),
        run=run,
        secrets=secrets,
        timeout=NOTARY_TIMEOUT_S,
    )
    text = done.stdout or ""
    try:
        result = json.loads(text[text.find("{") :] if "{" in text else text)
    except ValueError as exc:
        raise meta.ShipError(f"notarytool printed no JSON result: {exc}") from exc
    submission = str(result.get("id", "")) if isinstance(result, dict) else ""
    status = str(result.get("status", "")) if isinstance(result, dict) else ""
    print(f"notarization: submission {submission}, status {status}", flush=True)
    if status != "Accepted":
        if submission:
            log = ["xcrun", "notarytool", "log", submission, *_notary_auth(key, key_id, issuer)]
            with contextlib.suppress(meta.ShipError):
                print(build.call(log, run=run, secrets=secrets, timeout=300.0).stdout or "")
        raise meta.ShipError(
            f"notarization of {dmg.name} ended with status {status or 'unknown'} "
            f"(submission {submission or 'unknown'})"
        )
    return submission


def staple(dmg: Path, *, run: Runner = subprocess.run) -> None:
    """Staple the notarization ticket to ``dmg`` and validate it."""
    build.call(["xcrun", "stapler", "staple", str(dmg)], run=run)
    build.call(["xcrun", "stapler", "validate", str(dmg)], run=run)


def _notary_credentials(environ: Mapping[str, str], *, dry_run: bool) -> tuple[Path, str, str]:
    key_text = environ.get(NOTARY_KEY_FILE_ENV, "").strip()
    key_id = environ.get(NOTARY_KEY_ID_ENV, "").strip()
    issuer = environ.get(NOTARY_ISSUER_ENV, "").strip()
    missing = [
        name
        for name, value in (
            (NOTARY_KEY_FILE_ENV, key_text),
            (NOTARY_KEY_ID_ENV, key_id),
            (NOTARY_ISSUER_ENV, issuer),
        )
        if not value
    ]
    if dry_run:
        return (
            Path(key_text or f"<{NOTARY_KEY_FILE_ENV}>"),
            key_id or f"<{NOTARY_KEY_ID_ENV}>",
            issuer or f"<{NOTARY_ISSUER_ENV}>",
        )
    if missing:
        raise meta.ShipError(f"--notarize needs {', '.join(missing)} in the environment")
    key = Path(key_text)
    if not key.is_file():
        raise meta.ShipError(f"the notarization key file {key} does not exist")
    return key, key_id, issuer


# ---------------------------------------------------------------------------------------------
# the installer
# ---------------------------------------------------------------------------------------------
def package(ctx: meta.BuildContext) -> Path:
    """Sign the app (``ctx.sign_identity`` or ad hoc), make ``<out>/TinyH5-<v>-<target>.dmg``,
    sign it with a real identity, and notarize and staple it when ``ctx.notarize``. A dry run
    prints every command and runs none."""
    if meta.target_os(ctx.target) != "macos":
        raise meta.ShipError(f"ship.macos packages macOS targets, not {ctx.target}")
    run: Runner = build.dry_runner if ctx.dry_run else subprocess.run
    app = ctx.onedir()
    identity = ctx.sign_identity or "-"
    entitlements = ctx.entitlements or ctx.repo / "packaging" / "macos" / "entitlements.plist"
    dmg = ctx.out / meta.artifact_name(ctx.target, ctx.version)
    kind = "ad hoc" if identity == "-" else "Developer ID"
    build.step(f"sign the app ({kind}, hardened runtime)")
    if ctx.dry_run:
        secrets = _secrets(identity)
        build.echo(
            sign_command(Path(f"<each Mach-O file of {app.name}, deepest first>"), identity),
            secrets,
        )
        for target in (app / "Contents" / "MacOS" / meta.APP_NAME, app):
            build.echo(sign_command(target, identity, entitlements=entitlements), secrets)
        build.echo(["codesign", "--verify", "--strict", "--deep", "--verbose=2", str(app)])
    else:
        count = sign_app(app, identity, entitlements, run=run)
        print(f"signed {count} files", flush=True)
    build.step("disk image (ULMO)")
    stage = ctx.work / "dmg-stage"
    if ctx.dry_run:
        build.echo(["ditto", str(app), str(stage / app.name)])
        print(f"(and the link {stage / 'Applications'} -> /Applications)")
        build.echo(dmg_command(stage, dmg))
    else:
        make_dmg(app, dmg, run=run, stage=stage)
    if ctx.sign_identity:
        build.step("sign the disk image")
        sign_dmg(dmg, identity, run=run)
    if ctx.notarize:
        build.step("notarize and staple")
        key, key_id, issuer = _notary_credentials(os.environ, dry_run=ctx.dry_run)
        if ctx.dry_run:
            build.echo(
                notarize_command(dmg, key=key, key_id=key_id, issuer=issuer), [key_id, issuer]
            )
        else:
            notarize(dmg, key=key, key_id=key_id, issuer=issuer, run=run)
        staple(dmg, run=run)
    return dmg


# ---------------------------------------------------------------------------------------------
# running the installed app
# ---------------------------------------------------------------------------------------------
def _group_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def run_app(
    command: Sequence[str],
    *,
    env: Mapping[str, str],
    timeout: float,
    output: Path,
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[int | None, float]:
    """Run an app in its own process group with its output in the file ``output``; returns
    ``(exit code or None on a timeout, wall milliseconds)``. On a timeout the whole group (the
    app, its worker and resource tracker) is killed; processes of the group still alive
    :data:`_LEFTOVER_GRACE_S` after the app ended are killed too (and reported)."""
    build.echo(command)
    output.parent.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    with output.open("wb") as sink:
        process = subprocess.Popen(
            list(command),
            env=dict(env),
            stdout=sink,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
        try:
            code: int | None = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            code = None
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            process.wait()
    wall_ms = (time.perf_counter() - start) * 1000.0
    waited = 0.0
    while _group_alive(process.pid) and waited < _LEFTOVER_GRACE_S:
        sleep(0.25)
        waited += 0.25
    if _group_alive(process.pid):
        print(f"warning: processes of {command[0]} outlived it; killing them", flush=True)
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
    return code, wall_ms


def _load_report(path: Path) -> dict[str, object] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _selftest(
    app: Path,
    *,
    target: str,
    fixture: Path,
    obj: str,
    out: Path,
    work: Path,
    label: str,
    qt_platform: str,
) -> dict[str, object]:
    name = meta.report_name("selftest", target, label)
    report_path = out / name
    shot = report_path.with_suffix(".png")
    for stale in (report_path, shot):
        stale.unlink(missing_ok=True)
    command = [
        str(app / "Contents" / "MacOS" / meta.APP_NAME),
        "--self-test",
        str(fixture),
        obj,
        "--self-test-report",
        str(report_path),
        "--self-test-shot",
        str(shot),
    ]
    build.step(f"self-test ({label}, Qt platform {qt_platform})")
    console = work / f"{report_path.stem}.out"
    code, wall_ms = run_app(
        command,
        env=smoke_reports.selftest_environ(os.environ, qt_platform),
        timeout=SMOKE_TIMEOUT_S,
        output=console,
    )
    text = console.read_text(encoding="utf-8", errors="replace") if console.is_file() else ""
    if text.strip():
        print(text.rstrip(), flush=True)
    report = _load_report(report_path)
    if report is None:
        state = f"timed out after {SMOKE_TIMEOUT_S:.0f} s" if code is None else f"exit {code}"
        tail = text.strip().splitlines()[-_LOG_TAIL:]
        report = {
            "schema": None,
            "ok": False,
            "phases": [],
            "error": f"no readable report {name} ({state})",
            "console_tail": tail,
        }
    report["exit_code"] = code if code is not None else "timeout"
    report["wall_ms"] = round(wall_ms, 1)
    report["installed_app"] = str(app)
    smoke_reports.write_json(report_path, report)
    return report


def smoke(  # noqa: PLR0917  (the common signature of every OS module, contract 4.6.7)
    target: str,
    artifact: Path,
    fixture: Path,
    obj: str,
    out: Path,
    work: Path,
    *,
    platforms: Sequence[str] = ("offscreen",),
    all_users: bool = False,
    run: Runner = subprocess.run,
) -> list[dict[str, object]]:
    """Self-test the app of the disk image ``artifact`` (module docstring): one report per Qt
    platform from the mounted image, then, when ``offscreen`` is among them, one offscreen from
    the ``Apps Ü`` copy; the reports are also written to
    ``<out>/selftest-<target>[-<label>].json`` with their PNGs. ``run`` runs the tools
    (``hdiutil``, ``ditto``, ``codesign``, ``lsregister``), not the app."""
    if meta.target_os(target) != "macos":
        raise meta.ShipError(f"ship.macos smoke-tests macOS targets, not {target}")
    if all_users:
        raise meta.ShipError("--all-users is a Windows install option")
    if not platforms:
        raise meta.ShipError("the smoke test needs at least one Qt platform")
    artifact, fixture = artifact.absolute(), fixture.absolute()
    for path, what in ((artifact, "disk image"), (fixture, "fixture")):
        if not path.is_file():
            raise meta.ShipError(f"the {what} {path} does not exist")
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    copy_root = work / COPY_FOLDER
    if copy_root.exists():
        shutil.rmtree(copy_root)
    reports: list[dict[str, object]] = []

    def selftest(app: Path, index: int, qt_platform: str) -> None:
        label = smoke_reports.report_label(index, platforms)
        reports.append(
            _selftest(
                app,
                target=target,
                fixture=fixture,
                obj=obj,
                out=out,
                work=work,
                label=label,
                qt_platform=qt_platform,
            )
        )

    verify = ["codesign", "--verify", "--strict", "--deep", "--verbose=2"]
    with_copy = "offscreen" in platforms
    try:
        with mount(artifact, run=run) as point:
            app = point / _APP
            build.call([*verify, str(app)], run=run)
            try:
                for index, qt_platform in enumerate(platforms):
                    selftest(app, index, qt_platform)
                if with_copy:
                    copy_app(app, copy_root / _APP, run=run)
            finally:  # a launched app registers itself; forget the mounted one
                with contextlib.suppress(meta.ShipError):
                    build.call([LSREGISTER, "-u", str(app)], run=run)
        if with_copy:
            selftest(copy_root / _APP, len(platforms), "offscreen")
            build.call([*verify, str(copy_root / _APP)], run=run)
    finally:
        if (copy_root / _APP).exists():
            with contextlib.suppress(meta.ShipError):
                build.call([LSREGISTER, "-u", str(copy_root / _APP)], run=run)
        shutil.rmtree(copy_root, ignore_errors=True)
    return reports


# ---------------------------------------------------------------------------------------------
# the LaunchServices launch (3.8)
# ---------------------------------------------------------------------------------------------
def launchservices_command(
    copy: Path, fixture: Path, app_dir: Path, *, qt_platform: str = LAUNCH_QT_PLATFORM
) -> list[str]:
    """``open -W -n --env … -a <copy> <fixture>``: on ``qt_platform`` (default cocoa, module
    docstring), the app folder in the work folder, quit at once when the opened file is selected
    (``TINYH5_TEST_EXPECT_FILES=1`` makes the quit hook wait for the ``QFileOpenEvent``)."""
    return [
        "open",
        "-W",
        "-n",
        "--env",
        f"QT_QPA_PLATFORM={qt_platform}",
        "--env",
        f"TINYH5_APP_DIR={app_dir}",
        "--env",
        "TINYH5_TEST_QUIT_AFTER_MS=0",
        "--env",
        "TINYH5_TEST_EXPECT_FILES=1",
        "-a",
        str(copy),
        str(fixture),
    ]


def _same_path(text: str, fixture: Path) -> bool:
    """Whether a logged path names ``fixture`` (``/tmp`` and ``/private/tmp`` are one folder)."""

    def norm(value: str) -> str:
        value = posixpath.normpath(value.replace("\\", "/"))
        return value.removeprefix("/private") if value.startswith("/private/") else value

    return norm(text.strip()) in {norm(str(fixture)), norm(os.path.realpath(fixture))}


def match_launch_log(lines: Sequence[str], fixture: Path) -> list[str]:
    """The log lines that prove a LaunchServices launch with ``fixture`` worked (3.8): the
    ``LSEnvironment`` policy, the open event for the fixture and the quit with a selection; no
    re-exec. :class:`LaunchCheckError` names every missing or wrong line."""
    policy = [line for line in lines if POLICY_LINE in line]
    reexec = [line for line in lines if REEXEC_LINE in line]
    opened = [
        line
        for line in lines
        if OPEN_LINE in line and _same_path(line.split(OPEN_LINE, 1)[1], fixture)
    ]
    quits = [line for line in lines if QUIT_LINE in line]
    problems: list[str] = []
    if not policy:
        problems.append(f"no '{POLICY_LINE}' line (LSEnvironment did not reach the app)")
    if reexec:
        problems.append(f"the app re-executed itself: {reexec[0].strip()}")
    if not opened:
        problems.append(f"no '{OPEN_LINE}{fixture}' line (the open-document event got lost)")
    if not quits:
        problems.append("no quit line (the app did not quit through the test hook)")
    elif all(f"{QUIT_LINE}nothing" in line for line in quits):
        problems.append(f"the app quit with nothing selected: {quits[-1].strip()}")
    if problems:
        raise LaunchCheckError("; ".join(problems), lines[-_LOG_TAIL:])
    chosen = next(line for line in quits if f"{QUIT_LINE}nothing" not in line)
    return [policy[0].strip(), opened[0].strip(), chosen.strip()]


def launchservices_check(
    artifact: Path,
    fixture: Path,
    work: Path,
    *,
    run: Runner = subprocess.run,
    qt_platform: str = LAUNCH_QT_PLATFORM,
) -> str:
    """Open ``fixture`` with a ``ditto`` copy of the image's app through LaunchServices and check
    the app's log (:func:`match_launch_log`); the copy is unregistered afterwards, also on
    failure. Returns the matched log lines."""
    artifact, fixture = artifact.absolute(), fixture.absolute()
    copy_root = work / "LS"
    app_dir = work / "ls-app"
    for folder in (copy_root, app_dir):
        if folder.exists():
            shutil.rmtree(folder)
    copy = copy_root / _APP
    with mount(artifact, run=run) as point:
        copy_app(point / _APP, copy, run=run)
    log = app_dir / "log" / "tinyh5.log"
    try:
        build.step("LaunchServices launch with a document")
        try:
            command = launchservices_command(copy, fixture, app_dir, qt_platform=qt_platform)
            build.call(command, run=run, timeout=LAUNCH_TIMEOUT_S)
        except meta.ShipError:
            with contextlib.suppress(meta.ShipError):
                build.call(["pkill", "-f", str(copy / "Contents" / "MacOS")], run=run)
            raise
        try:
            lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError as exc:
            raise LaunchCheckError(f"the app wrote no log {log}: {exc}") from exc
        matched = match_launch_log(lines, fixture)
    finally:
        with contextlib.suppress(meta.ShipError):
            build.call([LSREGISTER, "-u", str(copy)], run=run)
        shutil.rmtree(copy_root, ignore_errors=True)
    for line in matched:
        print(f"log: {line}", flush=True)
    return "\n".join(matched)
