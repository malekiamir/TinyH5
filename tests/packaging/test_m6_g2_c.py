"""Gate 2 (c) of Milestone 6: ``build_release.py --dry-run`` for all four targets.

Contract section 9, gate duties after wave 2, (c): the dry run prints commands that write only
under ``--work`` and ``--out`` (``PYINSTALLER_CONFIG_DIR`` included), with the Windows ISCC and
signtool lines (``/sha1``, no ``/p`` or ``/f``) and the Linux appimagetool line exactly as
4.6.8, and secrets redacted. This joins W2-B's orchestrator (``ship.build``, ``ship.macos``) with
W2-C's ``ship.windows``/``ship.linux`` and W1-D's ``tinyh5.iss`` as the real CLI runs them, and
tries to break them:

* every dry run (four targets, plus signed macOS and Windows runs) is started the way CI starts
  the script, but under a bare interpreter without PyInstaller or TinyH5's packages (rule 80)
  and with a Python audit hook that records every file the process writes, every program it
  starts and every network call: the only writes are under ``--work``/``--out``, nothing is
  started, nothing is fetched, and no PyInstaller, TinyH5, NumPy, Qt or h5py module is loaded;
* the ``--work``/``--out`` folders hold a space, Ü, ``'`` and ``$``: every printed command line
  splits back (POSIX quoting for ``ship.build``/``macos``/``linux``, Windows quoting for
  ``ship.windows``) into arguments that name those folders exactly;
* PyInstaller's line and variables, the macOS sign/dmg/notarize lines, the Windows ISCC and
  signtool lines (and the ``/S`` sign tool Inno runs), the Linux fetch, appimagetool and
  build-system licence lines are compared with 3.10, 3.11, 4.6.6 and 4.6.8 argument by argument;
  every define the ``.iss`` requires (``#error`` guards) is passed and the sign tool's name
  matches ``SignTool=``;
* secrets (every name of 4.10, the notary key id and issuer, the signing identity, a custom
  timestamp URL) never appear in the output, also with surrounding whitespace, when the identity
  comes only from the flag, and when a malformed timestamp URL is refused;
* a tag run whose tag does not match exits 1 with 4.1's message before writing anything.
"""

from __future__ import annotations

import json
import ntpath
import os
import re
import shlex
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "build_release.py"
#: A bare interpreter: no PyInstaller, no TinyH5, no NumPy (the dry run must not need them).
BASE_PYTHON = Path(getattr(sys, "_base_executable", "") or sys.executable)
#: Folder names that quoting must survive.
ODD = "w 'q' $HOME Ü"
THUMB = "0123456789ABCDEF0123456789ABCDEF01234567"
SECRETS: dict[str, str] = {
    "MACOS_CERTIFICATE_P12_BASE64": "UDEyLXNlY3JldC1ibG9iLXg5",
    "MACOS_CERTIFICATE_PASSWORD": "p12-pass-Zq7",
    "MACOS_SIGNING_IDENTITY": "Developer ID Application: Example Org (ABCDE12345)",
    "MACOS_NOTARY_KEY_P8_BASE64": "UDgtc2VjcmV0LWJsb2ItcTQ=",
    "MACOS_NOTARY_KEY_ID": "KEYID9X8Y7Z",
    "MACOS_NOTARY_ISSUER_ID": "c0ffee00-1111-2222-3333-444455556666",
    "WINDOWS_CERTIFICATE_PFX_BASE64": "UEZYLXNlY3JldC1ibG9iLWs4",
    "WINDOWS_CERTIFICATE_PASSWORD": "pfx-pass-Qw3",
    "WINDOWS_TIMESTAMP_URL": "http://ts.example.invalid/rfc3161?token=tsa-secret-77",
}
#: Pieces of the secrets that must not leak on their own either.
SECRET_FRAGMENTS = (
    "ABCDE12345",
    "Example Org",
    "KEYID9X8Y7Z",
    "c0ffee00",
    "tsa-secret-77",
    "ts.example.invalid",
    "p12-pass",
    "pfx-pass",
    "UDEyLXNlY3JldC",
    "UDgtc2VjcmV0",
    "UEZYLXNlY3JldC",
)
REDACTED = "<redacted>"
FORBIDDEN_MODULES = ("PyInstaller", "tinyh5", "numpy", "PySide6", "shiboken6", "h5py", "pyqtgraph")

#: Runs build_release.py under an audit hook; writes {"code", "events", "modules"} to argv[2].
AUDIT = r"""
import json, os, runpy, sys
script, events_out = sys.argv[1], sys.argv[2]
sys.argv = [script, *sys.argv[3:]]
events = []
active = [True]
WRITE = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC
ONE = ("os.mkdir", "os.remove", "os.rmdir", "os.chmod", "os.chown", "os.truncate", "os.utime",
       "shutil.rmtree", "tempfile.mkstemp", "tempfile.mkdtemp", "os.chflags", "os.lchmod")
TWO = ("os.rename", "os.link", "os.symlink", "shutil.copyfile", "shutil.copytree", "shutil.move",
       "shutil.copymode", "shutil.copystat")
RUN = ("subprocess.", "os.exec", "os.spawn", "os.posix_spawn", "os.fork", "os.forkpty",
       "os.system", "os.startfile", "os.popen", "socket.", "urllib.", "http.", "ftplib.",
       "webbrowser.", "ctypes.dlopen")
def text(p):
    return os.fsdecode(p) if isinstance(p, (str, bytes, os.PathLike)) else None
def hook(event, args):
    if not active[0]:
        return
    if event == "open":
        path, mode, flags = (list(args) + [None, None, None])[:3]
        name = text(path)
        if name is None:
            return
        writes = (isinstance(mode, str) and any(c in mode for c in "wax+")) or (
            isinstance(flags, int) and flags & WRITE)
        if writes:
            events.append(["write", name])
    elif event in ONE:
        name = text(args[0])
        if name is not None:
            events.append([event, name])
    elif event in TWO:
        events.append([event, text(args[0]) or "", text(args[1]) or ""])
    elif event.startswith(RUN):
        events.append(["run", event, repr(args)[:300]])
sys.addaudithook(hook)
code = 0
try:
    runpy.run_path(script, run_name="__main__")
except SystemExit as exc:
    code = exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 1)
active[0] = False
sys.stdout.flush()
sys.stderr.flush()
with open(events_out, "w", encoding="utf-8") as fh:
    json.dump({"code": code, "events": events, "modules": sorted(sys.modules)}, fh)
raise SystemExit(code)
"""


def _ship() -> tuple[Any, Any, Any]:
    from ship import linux, meta, windows

    return meta, windows, linux


# =============================================================================================
# running the dry run
# =============================================================================================
@dataclass
class DryRun:
    target: str
    signed: bool
    work: Path
    out: Path
    cwd: Path
    home: Path
    temp: Path
    key: Path
    code: int
    stdout: str
    stderr: str
    events: list[list[str]]
    modules: list[str]


def _environ(base: Path, extra: Mapping[str, str | None]) -> dict[str, str]:
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in SECRETS
        and not key.startswith(("GITHUB_", "MACOS_", "WINDOWS_", "TINYH5_", "PYINSTALLER_"))
        and key not in ("INNO_VERSION", "RUNNER_TEMP")
    }
    env.update(
        HOME=str(base / "home"),
        USERPROFILE=str(base / "home"),
        TMPDIR=str(base / "tmp"),
        TEMP=str(base / "tmp"),
        TMP=str(base / "tmp"),
        MallocLargeCache="0",
        PYTHONIOENCODING="utf-8",
    )
    for key, value in extra.items():
        if value is None:
            env.pop(key, None)
        else:
            env[key] = value
    return env


def _dry_run(
    base: Path,
    target: str,
    *,
    signed: bool = False,
    flags: Sequence[str] = (),
    extra: Mapping[str, str | None] | None = None,
    work: Path | None = None,
    out: Path | None = None,
    relative: bool = False,
) -> DryRun:
    for name in ("home", "tmp", "cwd", "keys"):
        (base / name).mkdir(parents=True, exist_ok=True)
    cwd = base / "cwd"
    work = work or base / f"{ODD} work"
    out = out or base / f"{ODD} out"
    key = base / "keys" / "AuthKey_test.p8"
    # every secret is in the environment, also for runs that do not sign (a same-repository
    # pull request receives secrets; a developer may have them exported): none may show
    env_extra: dict[str, str | None] = {**SECRETS, "MACOS_NOTARY_KEY_PATH": str(key)}
    command_flags = list(flags)
    if signed and target.startswith("macos-"):
        command_flags += ["--sign-identity", SECRETS["MACOS_SIGNING_IDENTITY"], "--notarize"]
    if signed and target == "windows-x64":
        command_flags += ["--sign-sha1", THUMB]
    env_extra.update(extra or {})
    events_file = base / "events.json"
    work_arg = os.path.relpath(work, cwd) if relative else str(work)
    out_arg = os.path.relpath(out, cwd) if relative else str(out)
    done = subprocess.run(
        [
            str(BASE_PYTHON),
            "-I",
            "-B",
            "-c",
            AUDIT,
            str(SCRIPT),
            str(events_file),
            "--target",
            target,
            "--work",
            work_arg,
            "--out",
            out_arg,
            *command_flags,
            "--dry-run",
        ],
        cwd=cwd,
        env=_environ(base, env_extra),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
        check=False,
    )
    data = json.loads(events_file.read_text(encoding="utf-8"))
    events_file.unlink()
    assert data["code"] == done.returncode, (data["code"], done.returncode)
    return DryRun(
        target,
        signed,
        work,
        out,
        cwd,
        base / "home",
        base / "tmp",
        key,
        done.returncode,
        done.stdout,
        done.stderr,
        data["events"],
        data["modules"],
    )


VARIANTS = [
    ("macos-arm64", False),
    ("macos-x86_64", False),
    ("windows-x64", False),
    ("linux-x86_64", False),
    ("macos-arm64", True),
    ("windows-x64", True),
]
VARIANT_IDS = [f"{t}{'-signed' if s else ''}" for t, s in VARIANTS]


@pytest.fixture(scope="module")
def dry_runs(tmp_path_factory: pytest.TempPathFactory) -> dict[tuple[str, bool], DryRun]:
    """Every variant's dry run, once for this module."""
    runs: dict[tuple[str, bool], DryRun] = {}
    for index, (target, signed) in enumerate(VARIANTS):
        base = tmp_path_factory.mktemp(f"g2c-{index}")
        runs[(target, signed)] = _dry_run(base, target, signed=signed)
    return runs


# =============================================================================================
# parsing what it printed
# =============================================================================================
def split_windows(line: str) -> list[str]:
    """Split a command line the way the Microsoft C runtime does (the inverse of
    ``subprocess.list2cmdline``, which ``ship.windows`` prints with)."""
    args: list[str] = []
    current: list[str] = []
    quoted = False
    have = False
    i = 0
    n = len(line)
    while i < n:
        char = line[i]
        if char == "\\":
            j = i
            while j < n and line[j] == "\\":
                j += 1
            count = j - i
            if j < n and line[j] == '"':
                current.append("\\" * (count // 2))
                if count % 2:
                    current.append('"')
                    i = j + 1
                else:
                    i = j
            else:
                current.append("\\" * count)
                i = j
            have = True
            continue
        if char == '"':
            quoted = not quoted
            have = True
            i += 1
            continue
        if char in " \t" and not quoted:
            if have:
                args.append("".join(current))
                current = []
                have = False
            i += 1
            continue
        current.append(char)
        have = True
        i += 1
    if have:
        args.append("".join(current))
    return args


@dataclass(frozen=True)
class Printed:
    step: str
    argv: list[str]
    env: dict[str, str]
    windows_quoted: bool


def commands(run: DryRun) -> list[Printed]:
    """Every ``$ …`` line with the step it belongs to; ``ship.windows`` lines are split with the
    Windows rules, the others with POSIX ``shlex``; leading ``NAME=value`` words are the
    command's variables, and ``    with NAME=value`` lines after a command add to them."""
    found: list[Printed] = []
    step = ""
    in_windows = False
    for line in run.stdout.splitlines():
        if line.startswith("== "):
            step = line[3:].split(" [", 1)[0]
            if step.startswith("installer ("):
                in_windows = step == "installer (ship.windows)"
            continue
        if line.startswith("    with ") and found:
            name, _, value = shlex.split(line.strip())[1].partition("=")
            found[-1].env[name] = value
            continue
        if not line.startswith("$ "):
            continue
        text = line[2:]
        words = split_windows(text) if in_windows else shlex.split(text)
        env: dict[str, str] = {}
        while words and "=" in words[0] and words[0].split("=", 1)[0].isidentifier():
            name, _, value = words.pop(0).partition("=")
            env[name] = value
        found.append(Printed(step, words, env, in_windows))
    return found


def _within(path: str, *roots: Path) -> bool:
    candidate = Path(path)
    if not candidate.is_absolute():
        return False
    resolved = candidate.resolve()
    return any(resolved == r.resolve() or resolved.is_relative_to(r.resolve()) for r in roots)


def _one(found: list[Printed], program: str, *first: str) -> list[Printed]:
    """The printed commands whose program's base name is ``program`` and whose next arguments
    start with ``first``."""
    hits = []
    for item in found:
        if not item.argv:
            continue
        name = ntpath.basename(item.argv[0]) if item.windows_quoted else Path(item.argv[0]).name
        if name.lower() == program.lower() and item.argv[1 : 1 + len(first)] == list(first):
            hits.append(item)
    return hits


def _version() -> str:
    meta, _windows, _linux = _ship()
    return str(meta.project_version())


# =============================================================================================
# (c) nothing is written outside --work/--out, nothing runs, nothing is fetched
# =============================================================================================
@pytest.mark.parametrize(("target", "signed"), VARIANTS, ids=VARIANT_IDS)
def test_dry_run_writes_only_under_work_and_out_and_runs_nothing(
    dry_runs: dict[tuple[str, bool], DryRun], target: str, signed: bool
) -> None:
    run = dry_runs[(target, signed)]
    assert run.code == 0, run.stdout + run.stderr
    assert "dry run: nothing runs" in run.stdout
    started = [e for e in run.events if e[0] == "run"]
    assert started == [], started
    outside = [
        e
        for e in run.events
        if e[0] != "run" and not all(_within(p, run.work, run.out) for p in e[1:] if p)
    ]
    assert outside == [], outside
    # what it may create: the two folders themselves, nothing inside them in a dry run
    assert sorted({e[1] for e in run.events}) == sorted({str(run.work), str(run.out)})
    assert run.work.is_dir()
    assert run.out.is_dir()
    assert list(run.work.iterdir()) == []
    assert list(run.out.iterdir()) == []
    for folder in (run.cwd, run.home, run.temp):
        assert list(folder.iterdir()) == [], folder
    loaded = sorted({m.split(".")[0] for m in run.modules} & set(FORBIDDEN_MODULES))
    assert loaded == [], loaded


@pytest.mark.parametrize(("target", "signed"), VARIANTS, ids=VARIANT_IDS)
def test_every_printed_path_is_an_input_or_lies_under_work_or_out(
    dry_runs: dict[tuple[str, bool], DryRun], target: str, signed: bool
) -> None:
    """Every absolute path a printed command names (also inside ``/D…=`` and ``NAME=`` words)
    is under ``--work``/``--out``, or a read-only input: the repository, the interpreter, the
    notary key, ``/Applications`` (the disk image's link) or a Windows tool."""
    run = dry_runs[(target, signed)]
    readable = (REPO, BASE_PYTHON.parent.parent, run.key.parent, Path("/Applications"))
    found = commands(run)
    assert found, run.stdout
    checked = 0
    for item in found:
        # the program itself (argv[0]) is read, never written: the interpreter or a tool
        for word in [*item.argv[1:], *item.env.values()]:
            if item.windows_quoted and re.fullmatch(r"/[A-Za-z0-9]+", word):
                continue  # a Windows switch (/sha1, /s, /tr ...), not a path
            value = word.split("=", 1)[1] if word.startswith("/") and "=" in word else word
            if os.name != "nt" and len(value) > 2 and value[1:3] == ":\\":
                continue  # a Windows path shown by the dry run on another OS
            if not os.path.isabs(value):
                continue
            checked += 1
            assert _within(value, run.work, run.out, *readable), (item, value)
    assert checked >= 5, run.stdout


# =============================================================================================
# the commands, argument by argument
# =============================================================================================
@pytest.mark.parametrize(("target", "signed"), VARIANTS, ids=VARIANT_IDS)
def test_pyinstaller_line_and_its_variables(
    dry_runs: dict[tuple[str, bool], DryRun], target: str, signed: bool
) -> None:
    run = dry_runs[(target, signed)]
    version = _version()
    found = [c for c in commands(run) if c.step == "PyInstaller"]
    assert len(found) == 1, run.stdout
    item = found[0]
    assert item.argv == [
        str(BASE_PYTHON),
        "-m",
        "PyInstaller",
        str(REPO / "packaging" / "tinyh5.spec"),
        "--noconfirm",
        "--clean",
        "--log-level",
        "WARN",
        "--workpath",
        str(run.work / "pyi"),
        "--distpath",
        str(run.work / "dist"),
    ]
    expected = {
        "PYINSTALLER_CONFIG_DIR": str(run.work / "pyinstaller-config"),
        "TINYH5_LICENSES_DIR": str(run.work / "licenses"),
        "TINYH5_TARGET": target,
        "TINYH5_VERSION": version,
    }
    if target == "windows-x64":
        expected["TINYH5_VERSION_FILE"] = str(run.work / "version_info.txt")
    if target == "linux-x86_64":
        expected["TINYH5_PRUNED_FILE"] = str(run.work / "pruned.json")
        expected["TINYH5_SYSTEM_LIBS_FILE"] = str(run.work / "system-libs.json")
    assert item.env == expected
    steps = [line[3:].split(" [", 1)[0] for line in run.stdout.splitlines() if line[:3] == "== "]
    system = target.split("-", maxsplit=1)[0]
    must = ["licences", "PyInstaller", "bundle check", f"installer (ship.{system})"]
    if system == "windows":
        must.insert(1, "Windows version resource")
    if system == "linux":
        must.insert(2, "Linux build-system licences")
    positions = [steps.index(name) for name in must]
    assert positions == sorted(positions), steps
    meta, _windows, _linux = _ship()
    artifact = run.out / meta.artifact_name(target, version)
    report = run.out / meta.report_name("bundle", target)
    assert run.stdout.rstrip().splitlines()[-1] == f"(the installer {artifact} and {report})"


@pytest.mark.parametrize("signed", [False, True], ids=["unsigned", "signed"])
def test_macos_sign_dmg_and_notarize_lines(
    dry_runs: dict[tuple[str, bool], DryRun], signed: bool
) -> None:
    run = dry_runs[("macos-arm64", signed)]
    version = _version()
    found = commands(run)
    app = run.work / "dist" / "TinyH5.app"
    dmg = run.out / f"TinyH5-{version}-macos-arm64.dmg"
    ident = REDACTED if signed else "-"
    stamp = "--timestamp" if signed else "--timestamp=none"
    entitlements = str(REPO / "packaging" / "macos" / "entitlements.plist")
    signs = _one(found, "codesign", "--force", "--options", "runtime")
    assert [c.argv[1:] for c in signs[1:]] == [
        ["--force", "--options", "runtime", stamp, "--sign", ident, "--entitlements",
         entitlements, str(app / "Contents" / "MacOS" / "TinyH5")],
        ["--force", "--options", "runtime", stamp, "--sign", ident, "--entitlements",
         entitlements, str(app)],
    ]  # fmt: skip
    assert signs[0].argv[1:6] == ["--force", "--options", "runtime", stamp, "--sign"]
    assert signs[0].argv[6] == ident
    assert "--entitlements" not in signs[0].argv
    assert [c.argv for c in _one(found, "ditto")] == [
        ["ditto", str(app), str(run.work / "dmg-stage" / "TinyH5.app")]
    ]
    assert [c.argv for c in _one(found, "hdiutil")] == [
        ["hdiutil", "create", "-volname", "TinyH5", "-srcfolder", str(run.work / "dmg-stage"),
         "-fs", "HFS+", "-format", "ULMO", "-ov", str(dmg)]
    ]  # fmt: skip
    assert f"(and the link {run.work / 'dmg-stage' / 'Applications'} -> /Applications)" in (
        run.stdout
    )
    xcrun = [c.argv for c in _one(found, "xcrun")]
    if not signed:
        assert xcrun == []
        assert _one(found, "codesign", "--force", "--sign") == []
        return
    assert [c.argv for c in _one(found, "codesign", "--force", "--sign")] == [
        ["codesign", "--force", "--sign", REDACTED, "--timestamp", str(dmg)]
    ]
    assert xcrun == [
        ["xcrun", "notarytool", "submit", str(dmg), "--key", str(run.key), "--key-id", REDACTED,
         "--issuer", REDACTED, "--wait", "--timeout", "30m", "--output-format", "json"],
        ["xcrun", "stapler", "staple", str(dmg)],
        ["xcrun", "stapler", "validate", str(dmg)],
    ]  # fmt: skip


def _iss_required_defines() -> tuple[set[str], str]:
    text = (REPO / "packaging" / "windows" / "tinyh5.iss").read_text(encoding="utf-8")
    required: set[str] = set()
    pending: str | None = None
    sign_tool = ""
    for raw in text.splitlines():
        line = raw.strip()
        if line.lower().startswith("#ifndef "):
            pending = line.split()[1]
        elif pending and line.lower().startswith("#error"):
            required.add(pending)
            pending = None
        elif line.lower().startswith("#endif"):
            pending = None
        if line.lower().startswith("signtool="):
            sign_tool = line.split("=", 1)[1].strip()
    return required, sign_tool


@pytest.mark.parametrize("signed", [False, True], ids=["unsigned", "signed"])
def test_windows_iscc_and_signtool_lines(
    dry_runs: dict[tuple[str, bool], DryRun], signed: bool
) -> None:
    run = dry_runs[("windows-x64", signed)]
    version = _version()
    found = commands(run)
    onedir = run.work / "dist" / "TinyH5"
    isccs = [c for c in found if c.step == "Inno Setup"]
    assert len(isccs) == 1, run.stdout
    iscc = isccs[0].argv
    assert ntpath.basename(iscc[0]).lower() in ("iscc.exe", "iscc"), iscc
    expected = [
        f"/DAppVersion={version}",
        f"/DSourceDir={onedir}",
        f"/DRepoDir={REPO}",
        f"/DOutputDir={run.out}",
        f"/DOutputBase=TinyH5-{version}-windows-x64-setup",
        f"/DIconFile={REPO / 'packaging' / 'icons' / 'TinyH5.ico'}",
    ]
    required, sign_tool = _iss_required_defines()
    assert {a[2:].split("=", 1)[0] for a in expected} == required
    signtools = [c for c in found if c.step == "sign the executables"]
    if signed:
        assert len(signtools) == 1, run.stdout
        sign = signtools[0].argv
        tool = sign[0]
        assert ntpath.basename(tool).lower() in ("signtool.exe", "signtool"), sign
        assert sign[1:] == [
            "sign", "/sha1", THUMB, "/s", "My", "/fd", "SHA256", "/tr", REDACTED, "/td",
            "SHA256", "/d", "TinyH5", str(onedir / "TinyH5.exe"),
        ]  # fmt: skip
        definition = (
            f"/S{sign_tool}=$q{tool}$q sign /sha1 {THUMB} /s My /fd SHA256 /tr {REDACTED} "
            "/td SHA256 /d $qTinyH5$q $f"
        )
        expected += ["/DSign=1", definition]
    else:
        assert signtools == []
    expected.append(str(REPO / "packaging" / "windows" / "tinyh5.iss"))
    assert iscc[1:] == expected
    assert sign_tool == "tinyh5sign"
    # no password and no certificate file anywhere, also not inside the /S definition
    words = [w for c in found for arg in c.argv for w in arg.split()]
    assert not [w for w in words if w.lower() in ("/p", "/f", "-p", "-f", "/csp", "/kc")]
    assert ".pfx" not in run.stdout.lower()


def test_linux_fetch_appimagetool_and_licence_lines(
    dry_runs: dict[tuple[str, bool], DryRun],
) -> None:
    meta, _windows, linux = _ship()
    from ship import licenses

    run = dry_runs[("linux-x86_64", False)]
    version = _version()
    tools = run.work / "appimage-tools"
    pins = {
        "appimagetool": (
            (
                "https://github.com/AppImage/appimagetool/releases/download/1.9.1/"
                "appimagetool-x86_64.AppImage"
            ),
            "ed4ce84f0d9caff66f50bcca6ff6f35aae54ce8135408b3fa33abfc3cb384eb0",
        ),
        "runtime": (
            "https://github.com/AppImage/type2-runtime/releases/download/20251108/runtime-x86_64",
            "2fca8b443c92510f1483a883f60061ad09b46b978b2631c807cd873a47ec260d",
        ),
    }
    assert tuple(linux.APPIMAGETOOL) == pins["appimagetool"]
    assert tuple(linux.RUNTIME) == pins["runtime"]
    assert f"/download/{licenses.APPIMAGE_RUNTIME_VERSION}/" in linux.RUNTIME[0]
    for url, sha in pins.values():
        line = f"fetch {url} (sha256 {sha}) -> {tools / url.rsplit('/', 1)[1]}"
        assert line in run.stdout.splitlines(), run.stdout
    tool = tools / "appimagetool-x86_64.AppImage"
    runtime = tools / "runtime-x86_64"
    appdir = run.work / "AppDir"
    appimage = run.out / meta.artifact_name("linux-x86_64", version)
    assert linux.appimagetool_command(tool, runtime, appdir, appimage) == [
        str(tool), "--runtime-file", str(runtime), str(appdir), str(appimage),
    ]  # fmt: skip
    found = [c for c in commands(run) if c.step == "appimagetool"]
    assert len(found) == 1, run.stdout
    item = found[0]
    assert item.argv == [str(tool), "--runtime-file", str(runtime), str(appdir), str(appimage)]
    # the three variables of 4.6.8 exactly; W2-C's TMPDIR (a reported deviation) under --work
    assert {k: item.env[k] for k in ("APPIMAGE_EXTRACT_AND_RUN", "ARCH", "VERSION")} == {
        "APPIMAGE_EXTRACT_AND_RUN": "1",
        "ARCH": "x86_64",
        "VERSION": version,
    }
    assert set(item.env) <= {"APPIMAGE_EXTRACT_AND_RUN", "ARCH", "VERSION", "TMPDIR"}
    if "TMPDIR" in item.env:
        assert _within(item.env["TMPDIR"], run.work)
    assert f"make the AppDir {appdir} from {run.work / 'dist' / 'TinyH5'}" in run.stdout
    # the wave-1 notes 3.6: the dry run shows the Linux build-system licence step
    rpm = [c.argv for c in commands(run) if c.step == "Linux build-system licences"]
    assert rpm == [
        ["rpm", "-qf", "--queryformat", "%{NAME}\\t%{VERSION}-%{RELEASE}\\t%{LICENSE}\\t%{URL}\\n",
         "<library>"],
        ["rpm", "-qL", "<package>"],
    ]  # fmt: skip
    dest = run.work / "dist" / "TinyH5" / "_internal" / "licenses" / "linux-system"
    assert f"(licence files copied to {dest}, notices appended)" in run.stdout


# =============================================================================================
# secrets
# =============================================================================================
def _leaks(text: str) -> list[str]:
    return [s for s in (*SECRETS.values(), *SECRET_FRAGMENTS) if s in text]


@pytest.mark.parametrize(("target", "signed"), VARIANTS, ids=VARIANT_IDS)
def test_no_secret_reaches_the_output(
    dry_runs: dict[tuple[str, bool], DryRun], target: str, signed: bool
) -> None:
    run = dry_runs[(target, signed)]
    assert _leaks(run.stdout + run.stderr) == []
    if signed:
        assert REDACTED in run.stdout


def test_a_padded_identity_from_the_flag_only_and_padded_notary_ids_stay_hidden(
    tmp_path: Path,
) -> None:
    """A pasted secret often ends with a newline; the identity may come only from the flag (a
    local build): none of it may show."""
    padded = {
        "MACOS_NOTARY_KEY_ID": f"  {SECRETS['MACOS_NOTARY_KEY_ID']}\n",
        "MACOS_NOTARY_ISSUER_ID": f"{SECRETS['MACOS_NOTARY_ISSUER_ID']}\n",
        "MACOS_NOTARY_KEY_PATH": str(tmp_path / "keys" / "AuthKey_test.p8"),
        "MACOS_SIGNING_IDENTITY": None,
    }
    run = _dry_run(
        tmp_path,
        "macos-arm64",
        flags=["--sign-identity", SECRETS["MACOS_SIGNING_IDENTITY"] + "\n", "--notarize"],
        extra=padded,
    )
    assert run.code == 0, run.stdout + run.stderr
    assert _leaks(run.stdout + run.stderr) == []
    assert run.stdout.count(REDACTED) >= 6


def test_windows_default_timestamp_url_when_the_secret_is_unset(tmp_path: Path) -> None:
    run = _dry_run(
        tmp_path,
        "windows-x64",
        flags=["--sign-sha1", THUMB.lower()],
        extra={"WINDOWS_TIMESTAMP_URL": None},
    )
    assert run.code == 0, run.stdout + run.stderr
    found = commands(run)
    sign = next(c for c in found if c.step == "sign the executables").argv
    assert sign[sign.index("/tr") + 1] == "http://timestamp.digicert.com"
    assert sign[sign.index("/sha1") + 1] == THUMB  # the store's upper-case form
    iscc = next(c for c in found if c.step == "Inno Setup").argv
    definition = [a for a in iscc if a.startswith("/Stinyh5sign=")]
    assert len(definition) == 1
    assert " /tr http://timestamp.digicert.com /td SHA256 " in definition[0]


@pytest.mark.parametrize(
    "bad_url",
    ["ftp://tsa.invalid/tsa-secret-77", "tsa-secret-77", "http://tsa.invalid/a tsa-secret-77"],
)
def test_a_malformed_timestamp_secret_is_refused_without_echo(tmp_path: Path, bad_url: str) -> None:
    run = _dry_run(
        tmp_path,
        "windows-x64",
        flags=["--sign-sha1", THUMB],
        extra={"WINDOWS_TIMESTAMP_URL": bad_url},
    )
    assert run.code == 1, run.stdout + run.stderr
    assert "WINDOWS_TIMESTAMP_URL" in run.stderr
    assert "tsa-secret-77" not in run.stdout + run.stderr
    assert "tsa.invalid" not in run.stdout + run.stderr


# =============================================================================================
# tags and relative folders
# =============================================================================================
def test_a_mismatched_tag_fails_before_anything_is_written(tmp_path: Path) -> None:
    version = _version()
    run = _dry_run(
        tmp_path / "bad",
        "linux-x86_64",
        extra={"GITHUB_REF_TYPE": "tag", "GITHUB_REF_NAME": "v9.9.9"},
    )
    assert run.code == 1, run.stdout + run.stderr
    message = (
        f"tag v9.9.9 does not match the version {version} in pyproject.toml (expected v{version})"
    )
    assert message in run.stderr
    assert run.events == []
    assert not run.work.exists()
    assert not run.out.exists()
    good = _dry_run(
        tmp_path / "good",
        "linux-x86_64",
        extra={"GITHUB_REF_TYPE": "tag", "GITHUB_REF_NAME": f"v{version}"},
    )
    assert good.code == 0, good.stdout + good.stderr


def test_relative_work_and_out_resolve_under_the_working_folder(tmp_path: Path) -> None:
    run = _dry_run(
        tmp_path,
        "linux-x86_64",
        work=tmp_path / "cwd" / "w",
        out=tmp_path / "cwd" / "o",
        relative=True,
    )
    assert run.code == 0, run.stdout + run.stderr
    cwd = Path(os.path.realpath(run.cwd))
    pyinstaller = next(c for c in commands(run) if c.step == "PyInstaller")
    assert pyinstaller.argv[-3:] == [str(cwd / "w" / "pyi"), "--distpath", str(cwd / "w" / "dist")]
    assert pyinstaller.env["PYINSTALLER_CONFIG_DIR"] == str(cwd / "w" / "pyinstaller-config")
    assert sorted(e[1] for e in run.events) == sorted([str(cwd / "w"), str(cwd / "o")])


def test_the_windows_splitter_inverts_list2cmdline() -> None:
    samples = [
        [r"C:\Program Files (x86)\Inno Setup 6\ISCC.exe", "/DSourceDir=C:\\a b\\Ü 'q' $x"],
        ["a", 'say "hi"', "tail\\", 'x\\\\"y', "", "/S=n=$qC:\\t s\\x.exe$q sign $f"],
    ]
    for sample in samples:
        assert split_windows(subprocess.list2cmdline(sample)) == sample
