"""``ship.build``, ``ship.macos`` and ``scripts/build_release.py`` without PyInstaller or any
macOS tool: dry runs per target (fakes for ``ship.windows``/``ship.linux``, rule 91), the
orchestration with recording runners, signing order, disk-image retries, notarization, the
LaunchServices launch and its log matching, and secret redaction (contract 4.6.6, 4.6.7, 8.1).
"""

from __future__ import annotations

import contextlib
import importlib.metadata
import importlib.util
import json
import os
import shlex
import subprocess
import sys
import types
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

import pytest
from ship import binfloor, build, bundlecheck, licenses, macos, meta

from tests.packaging.test_binfloor import macho

VERSION = meta.project_version()
BUILD_RELEASE = meta.REPO_ROOT / "scripts" / "build_release.py"
SPEC = meta.REPO_ROOT / "packaging" / "tinyh5.spec"
IDENTITY = "Developer ID Application: Example Corp (ABCDE12345)"
KEY_ID = "KEYID12345"
ISSUER = "0f0e0d0c-0b0a-0908-0706-050403020100"


class Recorder:
    """A ``subprocess.run`` stand-in: records ``(command, options)`` and answers through
    ``respond(command) -> (returncode, stdout, stderr)``."""

    def __init__(self, respond: Callable[[list[str]], tuple[int, str, str]] | None = None) -> None:
        self.calls: list[list[str]] = []
        self.options: list[dict[str, Any]] = []
        self.respond = respond

    def __call__(self, command: Sequence[str], **options: Any) -> subprocess.CompletedProcess[str]:
        args = [str(arg) for arg in command]
        self.calls.append(args)
        self.options.append(options)
        code, out, err = self.respond(args) if self.respond else (0, "", "")
        return subprocess.CompletedProcess(args, code, stdout=out, stderr=err)


def no_process(*args: object, **_kwargs: object) -> None:
    raise AssertionError(f"a process was started: {args!r}")


def fake_windows() -> types.ModuleType:
    module = types.ModuleType("ship.windows")

    def version_file(ctx: meta.BuildContext) -> Path:
        path = ctx.work / "version_info.txt"
        path.write_text("VSVersionInfo()", encoding="utf-8")
        return path

    def package(ctx: meta.BuildContext) -> Path:
        artifact = ctx.out / meta.artifact_name(ctx.target, ctx.version)
        build.echo(["ISCC.exe", f"/DOutputDir={ctx.out}", f"/DSourceDir={ctx.onedir()}"])
        return artifact

    module.version_file = version_file  # type: ignore[attr-defined]
    module.package = package  # type: ignore[attr-defined]
    return module


def fake_linux() -> types.ModuleType:
    module = types.ModuleType("ship.linux")
    module.APPIMAGETOOL = (  # type: ignore[attr-defined]
        "https://github.com/AppImage/appimagetool/releases/download/1.9.1/appimagetool-x86_64.AppImage",
        "0" * 64,
    )

    def package(ctx: meta.BuildContext) -> Path:
        artifact = ctx.out / meta.artifact_name(ctx.target, ctx.version)
        build.echo(
            ["appimagetool", "--runtime-file", "runtime", str(ctx.work / "AppDir"), artifact]
        )
        return artifact

    def strip_debug(root: Path, *, run: Any) -> list[tuple[str, int, int]]:
        module.stripped.append((root, run))
        return [("_internal/hdf5plugin/plugins/libh5sz3.so", 98_832_696, 12_920_319)]

    module.package = package  # type: ignore[attr-defined]
    module.STRIP = "strip"  # type: ignore[attr-defined]
    module.stripped = []  # type: ignore[attr-defined]
    module.strip_debug = strip_debug  # type: ignore[attr-defined]
    return module


@pytest.fixture
def fakes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fake OS modules for the other agents' targets and no real process anywhere."""
    monkeypatch.setitem(sys.modules, "ship.windows", fake_windows())
    monkeypatch.setitem(sys.modules, "ship.linux", fake_linux())
    monkeypatch.setattr(subprocess, "Popen", no_process)
    for name in ("GITHUB_REF_TYPE", "GITHUB_REF_NAME", *build.SECRET_ENV):
        monkeypatch.delenv(name, raising=False)


def listing(root: Path) -> set[str]:
    """Every path under ``root`` except bytecode caches (other test processes may write those)."""
    if not root.exists():
        return set()
    paths = (p.relative_to(root).as_posix() for p in root.rglob("*"))
    return {path for path in paths if "__pycache__" not in path}


# ---------------------------------------------------------------------------------------------
# dry runs
# ---------------------------------------------------------------------------------------------
EXPECTED_STEPS = {
    "macos-arm64": [
        "codesign --force --options runtime --timestamp=none --sign -",
        "hdiutil create",
    ],
    "macos-x86_64": ["-format ULMO", "ditto "],
    "windows-x64": ["== Windows version resource", "ISCC.exe", "/DOutputDir="],
    "linux-x86_64": [
        "== Linux build-system licences",
        "rpm -qf",
        "rpm -qL",
        "== Linux debug sections",
        "strip --strip-debug",
        "appimagetool",
    ],
}


@pytest.mark.usefixtures("fakes")
@pytest.mark.parametrize("target", meta.TARGETS)
def test_dry_run_prints_every_step_and_writes_only_under_work_and_out(
    target: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    work, out = tmp_path / "work dir", tmp_path / "out Ü"
    (tmp_path / "keep.txt").write_text("x", encoding="utf-8")
    before_tmp = listing(tmp_path)
    repo_before = {
        name: listing(meta.REPO_ROOT / name) for name in ("packaging", "scripts/ship", "tinyh5")
    }
    top_before = {p.name for p in meta.REPO_ROOT.iterdir()}
    argv = ["--target", target, "--work", str(work), "--out", str(out), "--dry-run"]
    assert build.main(argv) == 0
    printed = capsys.readouterr().out
    assert f"== TinyH5 {VERSION} for {target} (dry run: nothing runs)" in printed
    assert "== PyInstaller" in printed
    assert f"-m PyInstaller {shlex.quote(str(SPEC))} --noconfirm" in printed
    assert "--noconfirm --clean --log-level WARN" in printed
    if target.startswith("macos"):
        assert not (work / "dmg-stage").exists()  # a dry run makes no staging folder
    for expected in EXPECTED_STEPS[target]:
        assert expected in printed, expected
    after_tmp = listing(tmp_path)
    created = after_tmp - before_tmp
    assert all(path.split("/", 1)[0] in ("work dir", "out Ü") for path in created), sorted(created)
    assert before_tmp <= after_tmp
    for name, files in repo_before.items():
        assert listing(meta.REPO_ROOT / name) == files, name
    assert {p.name for p in meta.REPO_ROOT.iterdir()} == top_before


def test_pyinstaller_command_keeps_every_output_in_the_work_folder(tmp_path: Path) -> None:
    for target in meta.TARGETS:
        ctx = meta.BuildContext(target, VERSION, meta.REPO_ROOT, tmp_path / "w", tmp_path / "o")
        version_file = tmp_path / "w" / "version_info.txt"
        command, env = build.pyinstaller_command(ctx, version_file)
        assert command[:4] == [sys.executable, "-m", "PyInstaller", str(SPEC)]
        assert command[command.index("--workpath") + 1] == str(tmp_path / "w" / "pyi")
        assert command[command.index("--distpath") + 1] == str(tmp_path / "w" / "dist")
        assert env["PYINSTALLER_CONFIG_DIR"] == str(tmp_path / "w" / "pyinstaller-config")
        assert env["TINYH5_LICENSES_DIR"] == str(tmp_path / "w" / "licenses")
        assert (env["TINYH5_TARGET"], env["TINYH5_VERSION"]) == (target, VERSION)
        system = meta.target_os(target)
        assert ("TINYH5_VERSION_FILE" in env) == (system == "windows")
        assert ("TINYH5_PRUNED_FILE" in env) == (system == "linux")
        assert ("TINYH5_SYSTEM_LIBS_FILE" in env) == (system == "linux")
        assert set(env) <= {*build.SPEC_ENV, "PYINSTALLER_CONFIG_DIR"}
        for value in env.values():
            if os.sep in value:
                assert Path(value).is_relative_to(tmp_path / "w"), value
    windows = meta.BuildContext("windows-x64", VERSION, meta.REPO_ROOT, tmp_path, tmp_path / "o")
    with pytest.raises(meta.ShipError, match="version resource"):
        build.pyinstaller_command(windows)


def test_the_spec_reads_only_the_contracts_inputs() -> None:
    text = SPEC.read_text(encoding="utf-8")
    assert len(text.splitlines()) <= 120
    compile(text, str(SPEC), "exec")  # valid Python
    for name in ("TINYH5_TARGET", "TINYH5_VERSION", "TINYH5_LICENSES_DIR"):
        assert f'os.environ["{name}"]' in text
    assert "/plugins/" not in text  # only ship.rules.keep trims plugins (rule 87)
    for needed in (
        "rules.keep(",
        "rules.prune_linux_orphans(",
        "rules.hidden_imports()",
        "rules.EXCLUDES",
        "meta.info_plist(VERSION)",
        "argv_emulation=False",
        "console=False",
        "upx=False",
        'hookspath=[os.path.join(REPO, "packaging", "pyinstaller")]',
        "build.foreign_distributions(",
        "build.system_libraries(",
    ):
        assert needed in text, needed
    assert not (meta.REPO_ROOT / "packaging" / "__init__.py").exists()


# ---------------------------------------------------------------------------------------------
# the build with recording runners
# ---------------------------------------------------------------------------------------------
def fake_report(target: str, ok: bool = True, installer: Path | None = None) -> Any:
    return bundlecheck.BundleReport(
        target=target,
        version=VERSION,
        ok=ok,
        problems=[] if ok else ["missing: nothing matches licenses/THIRD_PARTY_NOTICES.txt"],
        bundle_bytes=1000,
        installer=None if installer is None else installer.name,
        installer_bytes=None if installer is None else 10,
        files=3,
        components=[("PySide6", 600)],
        floor=binfloor.FloorReport(1, {"arm64": 1}, (12, 0, 0), None, None, None, []),
    )


@pytest.fixture
def recorded_build(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fakes: None) -> dict[str, Any]:
    """``run_build`` pieces replaced: preflight passes, ``collect`` and ``check`` are fakes."""
    seen: dict[str, Any] = {"checks": [], "collect": []}
    monkeypatch.setattr(build, "preflight", lambda _version: None)

    def collect(dest: Path, *, target: str, repo: Path) -> licenses.Inventory:
        seen["collect"].append((dest, target))
        return licenses.Inventory(target, dest, (), ())

    def check(root: Path, target: str, **kwargs: Any) -> Any:
        seen["checks"].append((root, kwargs))
        return fake_report(target, seen.get("ok", True), kwargs.get("installer"))

    monkeypatch.setattr(licenses, "collect", collect)
    monkeypatch.setattr(bundlecheck, "check", check)
    seen["work"], seen["out"] = tmp_path / "work", tmp_path / "out"
    return seen


def test_run_build_runs_pyinstaller_in_the_work_folder_and_writes_the_report(
    recorded_build: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    work, out = recorded_build["work"], recorded_build["out"]
    ctx = meta.BuildContext("windows-x64", VERSION, meta.REPO_ROOT, work, out)
    monkeypatch.setenv("INNO_VERSION", "6.7.1")

    def package(ctx: meta.BuildContext) -> Path:
        made = ctx.work / "setup.exe"
        made.write_bytes(b"setup")
        return made

    monkeypatch.setattr(sys.modules["ship.windows"], "package", package)
    recorder = Recorder()
    assert build.run_build(ctx, run=recorder) == 0
    (command,) = recorder.calls
    options = recorder.options[0]
    assert command[1:3] == ["-m", "PyInstaller"]
    assert options["cwd"] == work
    assert options["env"]["PYINSTALLER_CONFIG_DIR"] == str(work / "pyinstaller-config")
    assert options["env"]["TINYH5_VERSION_FILE"] == str(work / "version_info.txt")
    assert "capture_output" not in options  # PyInstaller's output streams to the console
    assert recorded_build["collect"] == [(work / "licenses", "windows-x64")]
    artifact = out / meta.artifact_name("windows-x64", VERSION)
    assert artifact.read_bytes() == b"setup"  # moved into --out under the artifact name
    assert [kwargs.get("installer") for _root, kwargs in recorded_build["checks"]] == [
        None,
        artifact,
    ]
    report = json.loads((out / "bundle-windows-x64.json").read_text(encoding="utf-8"))
    assert report["installer"] == artifact.name
    assert report["system_packages"] == []
    assert recorded_build["checks"][1][1]["tools"]["Inno Setup"] == "6.7.1"
    printed = capsys.readouterr().out
    assert "== bundle check with the installer" in printed


def test_a_failing_bundle_check_stops_before_the_installer(
    recorded_build: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    recorded_build["ok"] = False
    work, out = recorded_build["work"], recorded_build["out"]
    ctx = meta.BuildContext("windows-x64", VERSION, meta.REPO_ROOT, work, out)
    monkeypatch.setattr(sys.modules["ship.windows"], "package", no_process)
    assert build.run_build(ctx, run=Recorder()) == 1
    report = json.loads((out / "bundle-windows-x64.json").read_text(encoding="utf-8"))
    assert report["ok"] is False
    assert "problem: missing: nothing matches licenses/THIRD_PARTY_NOTICES.txt" in (
        capsys.readouterr().out
    )


def test_a_failing_installer_step_keeps_the_bundle_report(
    recorded_build: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Gate 2 review: when packaging fails after a passing bundle check (ISCC, signing,
    appimagetool, hdiutil, notarization), ``bundle-<target>.json`` from the first check is
    already in ``--out``, so the uploaded artifact still shows the sizes and libraries."""
    work, out = recorded_build["work"], recorded_build["out"]
    ctx = meta.BuildContext("windows-x64", VERSION, meta.REPO_ROOT, work, out)

    def package(_ctx: meta.BuildContext) -> Path:
        raise meta.ShipError("ISCC exited with 2")

    monkeypatch.setattr(sys.modules["ship.windows"], "package", package)
    with pytest.raises(meta.ShipError, match="ISCC exited with 2"):
        build.run_build(ctx, run=Recorder())
    report = json.loads((out / "bundle-windows-x64.json").read_text(encoding="utf-8"))
    assert report["ok"] is True
    assert report["installer"] is None
    assert report["installer_bytes"] is None
    assert len(recorded_build["checks"]) == 1
    assert not (out / meta.artifact_name("windows-x64", VERSION)).exists()


def test_skip_installer_writes_the_bundle_report_only(
    recorded_build: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    work, out = recorded_build["work"], recorded_build["out"]
    ctx = meta.BuildContext("linux-x86_64", VERSION, meta.REPO_ROOT, work, out)
    work.mkdir(parents=True)
    build.write_json_list(work / "pruned.json", ["libpcre.so.1"])
    build.write_json_list(work / "system-libs.json", ["/usr/lib64/libxkbcommon.so.0"])
    calls: list[tuple[Path, list[Path]]] = []
    recorder = Recorder()

    stripped = sys.modules["ship.linux"].stripped

    def system_licenses(dest: Path, libraries: Sequence[Path], **kwargs: object) -> list[Any]:
        # Wave-1 notes 3.2: right after PyInstaller, before the first bundle check, with the
        # build's own runner (rpm runs only in the container).
        assert [command[1:3] for command in recorder.calls] == [["-m", "PyInstaller"]]
        assert recorded_build["checks"] == []
        assert stripped == []
        assert kwargs.get("run") is recorder
        calls.append((dest, list(libraries)))
        return [licenses.Component("libxkbcommon (from the build system: x)", "0.9", "MIT", (), "")]

    checked = bundlecheck.check

    def check_after_strip(root: Path, target: str, **kwargs: Any) -> Any:
        assert stripped == [(ctx.onedir(), recorder)]
        return checked(root, target, **kwargs)

    noticed: list[Path] = []
    monkeypatch.setattr(bundlecheck, "check", check_after_strip)
    monkeypatch.setattr(licenses, "linux_system_licenses", system_licenses)
    monkeypatch.setattr(licenses, "append_notices", lambda dest, _components: noticed.append(dest))
    monkeypatch.setattr(sys.modules["ship.linux"], "package", no_process)
    assert build.run_build(ctx, skip_installer=True, run=recorder) == 0
    # The debug sections go after the licences, before the bundle check, with the same runner.
    assert stripped == [(ctx.onedir(), recorder)]
    printed = capsys.readouterr().out
    assert "stripped _internal/hdf5plugin/plugins/libh5sz3.so: 98,832,696 -> 12,920,319" in printed
    assert "files stripped: 1; bytes saved: 85,912,377" in printed
    assert calls == [
        (ctx.onedir() / "_internal" / "licenses", [Path("/usr/lib64/libxkbcommon.so.0")])
    ]
    assert noticed == [ctx.onedir() / "_internal" / "licenses"]
    report = json.loads((out / "bundle-linux-x86_64.json").read_text(encoding="utf-8"))
    assert report["system_packages"] == ["libxkbcommon"]
    assert recorded_build["checks"][0][1]["pruned"] == ["libpcre.so.1"]
    assert recorded_build["checks"][0][1]["tools"]["appimagetool"] == "1.9.1"
    assert not (out / meta.artifact_name("linux-x86_64", VERSION)).exists()


@pytest.mark.usefixtures("fakes")
def test_the_preflight_needs_pyinstaller_and_the_dist_info(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = ["--target", "macos-arm64", "--work", str(tmp_path / "w"), "--out", str(tmp_path / "o")]
    real_find_spec = importlib.util.find_spec

    def no_pyinstaller(name: str, *args: Any) -> Any:
        return None if name == "PyInstaller" else real_find_spec(name, *args)

    monkeypatch.setattr(importlib.util, "find_spec", no_pyinstaller)
    assert build.main(argv) == 1
    assert capsys.readouterr().err == (
        f"build_release: PyInstaller and the tinyh5 dist-info must be importable from "
        f"{sys.executable}; run through 'uv run --no-sync'\n"
    )
    monkeypatch.setattr(importlib.util, "find_spec", lambda _name, *_args: object())
    monkeypatch.setattr(importlib.metadata, "version", lambda _name: "9.9.9")
    with pytest.raises(meta.ShipError, match=r"tinyh5 dist-info .* is 9\.9\.9, but pyproject"):
        build.preflight(VERSION)


@pytest.mark.usefixtures("fakes")
def test_a_tag_that_does_not_match_the_version_exits_1(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = ["--target", "linux-x86_64", "--work", str(tmp_path / "w"), "--out", str(tmp_path / "o")]
    monkeypatch.setenv("GITHUB_REF_TYPE", "tag")
    monkeypatch.setenv("GITHUB_REF_NAME", "v9.9.9")
    assert build.main([*argv, "--dry-run"]) == 1
    assert capsys.readouterr().err == (
        f"build_release: tag v9.9.9 does not match the version {VERSION} in pyproject.toml "
        f"(expected v{VERSION})\n"
    )
    monkeypatch.setenv("GITHUB_REF_NAME", f"v{VERSION}")
    assert build.main([*argv, "--dry-run"]) == 0
    monkeypatch.setenv("GITHUB_REF_TYPE", "branch")
    monkeypatch.setenv("GITHUB_REF_NAME", "main")
    assert build.main([*argv, "--dry-run"]) == 0
    capsys.readouterr()


USAGE = [
    (["--target", "linux-x86_64", "--sign-identity", "X"], "for macOS targets"),
    (["--target", "windows-x64", "--notarize"], "for macOS targets"),
    (["--target", "macos-arm64", "--sign-sha1", "A" * 40], "for the Windows target"),
    (["--target", "macos-arm64", "--notarize"], "needs a Developer ID signature"),
    (["--target", "macos-arm64", "--notarize", "--sign-identity", "-"], "Developer ID"),
    (["--target", "windows-x64", "--sign-sha1", "not-a-thumbprint"], "40 hexadecimal digits"),
    (["--target", "solaris"], "invalid choice"),
]


@pytest.mark.usefixtures("fakes")
@pytest.mark.parametrize(("args", "message"), USAGE)
def test_usage_errors_exit_2(
    args: list[str], message: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as raised:
        build.main([*args, "--work", str(tmp_path / "w"), "--out", str(tmp_path / "o")])
    assert raised.value.code == 2
    assert message in capsys.readouterr().err


@pytest.mark.usefixtures("fakes")
def test_empty_signing_values_mean_unsigned(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = ["--work", str(tmp_path / "w"), "--out", str(tmp_path / "o"), "--dry-run"]
    assert build.main(["--target", "macos-arm64", "--sign-identity", "", *argv]) == 0
    assert "--sign -" in capsys.readouterr().out
    assert build.main(["--target", "windows-x64", "--sign-sha1", " ", *argv]) == 0
    capsys.readouterr()


# ---------------------------------------------------------------------------------------------
# secrets
# ---------------------------------------------------------------------------------------------
def test_redact_hides_secrets_inside_arguments(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in build.SECRET_ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("MACOS_NOTARY_KEY_ID", KEY_ID)
    shown = build.redact(
        ["codesign", "--sign", IDENTITY, "--key-id", KEY_ID, f"--key-id={KEY_ID}", "-", ""],
        [IDENTITY, "-", ""],
    )
    assert shown == [
        "codesign",
        "--sign",
        "<redacted>",
        "--key-id",
        "<redacted>",
        "--key-id=<redacted>",
        "-",
        "",
    ]
    monkeypatch.setenv("MACOS_SIGNING_IDENTITY", IDENTITY)
    assert build.secret_values() == [IDENTITY, KEY_ID]


def test_a_failing_command_redacts_its_output(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in build.SECRET_ENV:
        monkeypatch.delenv(name, raising=False)
    recorder = Recorder(lambda _args: (1, "", f"error: no identity {IDENTITY} found"))
    with pytest.raises(meta.ShipError) as raised:
        build.call(["codesign", "--sign", IDENTITY, "x"], run=recorder, secrets=[IDENTITY])
    assert IDENTITY not in str(raised.value)
    assert "codesign --sign '<redacted>' x exited with 1" in str(raised.value)
    assert "no identity <redacted> found" in str(raised.value)


@pytest.mark.usefixtures("fakes")
def test_a_signed_notarized_dry_run_prints_no_secret(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    key = tmp_path / "AuthKey.p8"
    monkeypatch.setenv("MACOS_SIGNING_IDENTITY", IDENTITY)
    monkeypatch.setenv(macos.NOTARY_KEY_FILE_ENV, str(key))
    monkeypatch.setenv(macos.NOTARY_KEY_ID_ENV, KEY_ID)
    monkeypatch.setenv(macos.NOTARY_ISSUER_ENV, ISSUER)
    argv = ["--target", "macos-arm64", "--work", str(tmp_path / "w"), "--out", str(tmp_path / "o")]
    assert build.main([*argv, "--sign-identity", IDENTITY, "--notarize", "--dry-run"]) == 0
    printed = capsys.readouterr().out
    for secret in (IDENTITY, KEY_ID, ISSUER):
        assert secret not in printed
    assert "--sign '<redacted>' --entitlements" in printed
    assert "--timestamp --sign '<redacted>'" in printed  # a real identity is timestamped
    assert "== sign the disk image" in printed
    dmg = tmp_path / "o" / meta.artifact_name("macos-arm64", VERSION)
    assert f"notarytool submit {shlex.quote(str(dmg))} --key" in printed
    assert "--key-id '<redacted>' --issuer '<redacted>' --wait --timeout 30m" in printed
    assert "xcrun stapler staple" in printed
    assert "xcrun stapler validate" in printed


# ---------------------------------------------------------------------------------------------
# helpers the spec calls
# ---------------------------------------------------------------------------------------------
def test_foreign_distributions_finds_unlicensed_code() -> None:
    mapping = {
        "numpy": ["numpy"],
        "PySide6": ["PySide6_Essentials"],
        "packaging": ["packaging"],
        "yaml": ["PyYAML"],
        "PyInstaller": ["pyinstaller"],
        "h5py.libs": ["h5py"],
    }
    entries: list[tuple[str, ...] | str] = [
        ("numpy.linalg", "/x/numpy/linalg/__init__.py", "PYMODULE"),
        ("PySide6/QtCore.abi3.so", "/x/QtCore.abi3.so", "EXTENSION"),
        ("packaging.version", "/x/packaging/version.py", "PYMODULE"),
        ("json", "/x/json/__init__.py", "PYMODULE"),
        ("pyimod02_importers", "/x/pyimod02_importers.py", "PYMODULE"),
        ("yaml\\__init__.py", "/x/yaml/__init__.py", "DATA"),
        ("h5py.libs/libz.so.1", "/x/libz.so.1", "BINARY"),
        ("_ssl.pyd", "C:/x/_ssl.pyd", "EXTENSION"),
        "unknown_module",
    ]
    assert build.foreign_distributions(entries, mapping) == {
        "PyYAML": ["yaml"],
        "packaging": ["packaging"],
    }


def test_the_runtime_distributions_are_not_foreign_here() -> None:
    names = [
        "tinyh5",
        "h5py",
        "hdf5plugin",
        "numpy",
        "PySide6",
        "shiboken6",
        "pyqtgraph",
        "platformdirs",
        "colorama",
    ]
    assert build.foreign_distributions(names) == {}


def test_system_libraries_are_those_outside_python(tmp_path: Path) -> None:
    base, site = tmp_path / "python", tmp_path / "venv" / "site-packages"
    system = tmp_path / "usr" / "lib64"
    binaries = [
        ("libxcb-cursor.so.0", str(system / "libxcb-cursor.so.0"), "BINARY"),
        ("libzstd.so.1", str(system / "libzstd.so.1"), "BINARY"),
        ("libpython3.12.so.1.0", str(base / "lib" / "libpython3.12.so.1.0"), "BINARY"),
        ("h5py.libs/libz.so", str(system / "libz.so"), "BINARY"),
        ("libfoo.so", str(site / "foo" / "libfoo.so"), "BINARY"),
        ("libbar.so.1", str(system / "libbar.so.1"), "EXTENSION"),
        ("README.so.txt", str(system / "README.so.txt"), "BINARY"),
    ]
    assert build.system_libraries(binaries, [str(base), str(site), ""]) == [
        str(system / "libxcb-cursor.so.0"),
        str(system / "libzstd.so.1"),
    ]
    out = tmp_path / "lists" / "system.json"
    build.write_json_list(out, ["b", "a"])
    assert build.read_json_list(out) == ["a", "b"]
    out.write_text('{"a": 1}', encoding="utf-8")
    with pytest.raises(meta.ShipError, match="not a JSON list"):
        build.read_json_list(out)


# ---------------------------------------------------------------------------------------------
# macOS: signing, disk image, notarization
# ---------------------------------------------------------------------------------------------
def fake_app(root: Path) -> Path:
    """A ``TinyH5.app`` with Mach-O files at several depths, a fat one, data, a Java class and
    (POSIX) links that must not be signed."""
    app = root / "TinyH5.app"
    files = {
        "Contents/MacOS/TinyH5": macho(),
        "Contents/Frameworks/libpython3.12.dylib": macho(),
        "Contents/Frameworks/fat.so": b"\xca\xfe\xba\xbe\x00\x00\x00\x02" + bytes(64),
        "Contents/Frameworks/java.class": b"\xca\xfe\xba\xbe\x00\x00\x00\x41" + bytes(64),
        "Contents/Frameworks/PySide6/QtCore.abi3.so": macho(),
        "Contents/Frameworks/numpy/_core/_umath.so": macho(),
        "Contents/Frameworks/PySide6/Qt/lib/QtCore.framework/Versions/A/QtCore": macho(),
        "Contents/Frameworks/data.txt": b"text",
        "Contents/Resources/base_library.zip": b"PK\x03\x04",
    }
    for rel, data in files.items():
        path = app / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    if sys.platform != "win32":
        framework = app / "Contents/Frameworks/PySide6/Qt/lib/QtCore.framework"
        (framework / "QtCore").symlink_to("Versions/A/QtCore")
        (app / "Contents/Resources/libpython3.12.dylib").symlink_to(
            "../Frameworks/libpython3.12.dylib"
        )
    return app


def test_sign_app_signs_inside_out(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    app = fake_app(tmp_path)
    entitlements = tmp_path / "entitlements.plist"
    entitlements.write_text("<plist/>", encoding="utf-8")
    recorder = Recorder()
    assert macos.sign_app(app, "-", entitlements, run=recorder) == 7
    signed = [call[-1] for call in recorder.calls]
    frameworks = app / "Contents" / "Frameworks"
    assert signed == [
        str(frameworks / "PySide6/Qt/lib/QtCore.framework/Versions/A/QtCore"),
        str(frameworks / "numpy/_core/_umath.so"),
        str(frameworks / "PySide6/QtCore.abi3.so"),
        str(frameworks / "fat.so"),
        str(frameworks / "libpython3.12.dylib"),
        str(app / "Contents" / "MacOS" / "TinyH5"),
        str(app),
        str(app),
    ]
    for call in recorder.calls[:5]:
        assert call[:7] == [
            "codesign",
            "--force",
            "--options",
            "runtime",
            "--timestamp=none",
            "--sign",
            "-",
        ]
        assert "--entitlements" not in call
    for call in recorder.calls[5:7]:
        assert call[-3:-1] == ["--entitlements", str(entitlements)]
    assert recorder.calls[7] == [
        "codesign",
        "--verify",
        "--strict",
        "--deep",
        "--verbose=2",
        str(app),
    ]
    real = Recorder()
    macos.sign_app(app, IDENTITY, entitlements, run=real)
    assert all("--timestamp" in call for call in real.calls[:-1])
    assert IDENTITY not in capsys.readouterr().out


def test_sign_app_needs_the_executable_and_the_entitlements(tmp_path: Path) -> None:
    app = fake_app(tmp_path)
    with pytest.raises(meta.ShipError, match="entitlements file"):
        macos.sign_app(app, "-", tmp_path / "missing.plist", run=Recorder())
    (app / "Contents" / "MacOS" / "TinyH5").unlink()
    with pytest.raises(meta.ShipError, match="has no executable"):
        macos.sign_app(app, "-", tmp_path, run=Recorder())


def busy_twice(tool: str) -> Callable[[list[str]], tuple[int, str, str]]:
    failures = {"left": 2}

    def respond(args: list[str]) -> tuple[int, str, str]:
        if args[:2] == ["hdiutil", tool] and failures["left"]:
            failures["left"] -= 1
            return 1, "", f"hdiutil: {tool} failed - Resource busy"
        if args[:2] == ["hdiutil", "attach"]:
            plist = (
                '<?xml version="1.0" encoding="UTF-8"?><plist version="1.0"><dict>'
                "<key>system-entities</key><array><dict><key>mount-point</key>"
                "<string>/Volumes/TinyH5</string></dict></array></dict></plist>"
            )
            return 0, plist, ""
        return 0, "", ""

    return respond


@pytest.mark.skipif(sys.platform == "win32", reason="the stage holds an /Applications link")
def test_make_dmg_copies_with_ditto_and_retries_a_busy_hdiutil(tmp_path: Path) -> None:
    app = fake_app(tmp_path / "dist")
    recorder = Recorder(busy_twice("create"))
    sleeps: list[float] = []
    dmg = tmp_path / "out" / "TinyH5-0.1.0-macos-arm64.dmg"
    stage = tmp_path / "work" / "dmg-stage"
    assert macos.make_dmg(app, dmg, run=recorder, sleep=sleeps.append, stage=stage) == dmg
    assert recorder.calls[0] == ["ditto", str(app), str(stage / "TinyH5.app")]
    creates = [call for call in recorder.calls if call[:2] == ["hdiutil", "create"]]
    assert len(creates) == 3
    assert creates[0] == [
        "hdiutil",
        "create",
        "-volname",
        "TinyH5",
        "-srcfolder",
        str(stage),
        "-fs",
        "HFS+",
        "-format",
        "ULMO",
        "-ov",
        str(dmg),
    ]
    assert sleeps == [macos.HDIUTIL_RETRY_S] * 2
    assert not stage.exists()


@pytest.mark.skipif(sys.platform == "win32", reason="the stage holds an /Applications link")
def test_hdiutil_gives_up_after_three_tries_and_at_once_on_other_errors(tmp_path: Path) -> None:
    app = fake_app(tmp_path / "dist")
    dmg = tmp_path / "TinyH5.dmg"

    def answer(error: str) -> Callable[[list[str]], tuple[int, str, str]]:
        return lambda args: (1, "", error) if args[:2] == ["hdiutil", "create"] else (0, "", "")

    always_busy = Recorder(answer("hdiutil: create failed - Resource busy"))
    with pytest.raises(meta.ShipError, match="Resource busy"):
        macos.make_dmg(app, dmg, run=always_busy, sleep=lambda _s: None)
    assert sum(call[:2] == ["hdiutil", "create"] for call in always_busy.calls) == 3
    broken = Recorder(answer("hdiutil: create failed - no space left on device"))
    with pytest.raises(meta.ShipError, match="no space left"):
        macos.make_dmg(app, dmg, run=broken, sleep=lambda _s: None)
    assert sum(call[:2] == ["hdiutil", "create"] for call in broken.calls) == 1


def test_mount_retries_attach_and_detaches_on_exit() -> None:
    recorder = Recorder(busy_twice("attach"))
    sleeps: list[float] = []
    # the arguments are str(path) of this host's paths (macOS: "/tmp/TinyH5.dmg"; a Windows
    # host running this test spells the same Path with backslashes)
    dmg, volume = Path("/tmp/TinyH5.dmg"), Path("/Volumes/TinyH5")
    with macos.mount(dmg, run=recorder, sleep=sleeps.append) as point:
        assert point == volume
        assert recorder.calls[-1][:2] == ["hdiutil", "attach"]
    attaches = [call for call in recorder.calls if call[:2] == ["hdiutil", "attach"]]
    assert len(attaches) == 3
    assert attaches[0] == [
        "hdiutil",
        "attach",
        "-nobrowse",
        "-readonly",
        "-noautoopen",
        "-plist",
        str(dmg),
    ]
    assert recorder.calls[-1] == ["hdiutil", "detach", str(volume)]
    assert sleeps == [macos.HDIUTIL_RETRY_S] * 2


def test_copy_app_uses_ditto_everywhere(tmp_path: Path) -> None:
    recorder = Recorder()
    macos.copy_app(tmp_path / "a" / "TinyH5.app", tmp_path / "b c" / "TinyH5.app", run=recorder)
    assert recorder.calls == [
        ["ditto", str(tmp_path / "a" / "TinyH5.app"), str(tmp_path / "b c" / "TinyH5.app")]
    ]
    source = Path(macos.__file__).read_text(encoding="utf-8")
    assert "copytree" not in source  # ditto keeps the links and the signature
    assert "copy2" not in source


def test_notarize_returns_the_submission_and_fails_closed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    dmg, key = tmp_path / "TinyH5.dmg", tmp_path / "AuthKey.p8"
    accepted = Recorder(lambda _args: (0, '{"id": "abc-123", "status": "Accepted"}', ""))
    assert macos.notarize(dmg, key=key, key_id=KEY_ID, issuer=ISSUER, run=accepted) == "abc-123"
    assert accepted.calls[0] == macos.notarize_command(dmg, key=key, key_id=KEY_ID, issuer=ISSUER)
    assert accepted.calls[0][:4] == ["xcrun", "notarytool", "submit", str(dmg)]
    assert accepted.options[0]["timeout"] == macos.NOTARY_TIMEOUT_S

    def invalid(args: list[str]) -> tuple[int, str, str]:
        if args[2] == "log":
            return 0, '{"issues": [{"message": "The binary is not signed."}]}', ""
        return 0, '{"id": "abc-124", "status": "Invalid"}', ""

    rejected = Recorder(invalid)
    with pytest.raises(meta.ShipError, match=r"status Invalid \(submission abc-124\)"):
        macos.notarize(dmg, key=key, key_id=KEY_ID, issuer=ISSUER, run=rejected)
    assert rejected.calls[1][:4] == ["xcrun", "notarytool", "log", "abc-124"]
    printed = capsys.readouterr().out
    assert "The binary is not signed." in printed
    assert KEY_ID not in printed
    assert ISSUER not in printed


def test_staple_staples_then_validates(tmp_path: Path) -> None:
    recorder = Recorder()
    macos.staple(tmp_path / "x.dmg", run=recorder)
    assert [call[:3] for call in recorder.calls] == [
        ["xcrun", "stapler", "staple"],
        ["xcrun", "stapler", "validate"],
    ]


@pytest.mark.skipif(sys.platform == "win32", reason="the stage holds an /Applications link")
def test_package_signs_makes_signs_notarizes_and_staples(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in build.SECRET_ENV:
        monkeypatch.delenv(name, raising=False)
    work, out = tmp_path / "work", tmp_path / "out"
    app = fake_app(work / "dist")
    key = tmp_path / "AuthKey.p8"
    key.write_text("key", encoding="utf-8")
    recorder = Recorder(
        lambda args: (
            (0, '{"id": "s1", "status": "Accepted"}', "") if "submit" in args else (0, "", "")
        )
    )
    monkeypatch.setattr(subprocess, "run", recorder)
    plain = meta.BuildContext("macos-arm64", VERSION, meta.REPO_ROOT, work, out)
    dmg = macos.package(plain)
    assert dmg == out / meta.artifact_name("macos-arm64", VERSION)
    tools = [call[0] for call in recorder.calls]
    assert tools.count("codesign") == 8
    assert "xcrun" not in tools
    assert recorder.calls[-1][:2] == ["hdiutil", "create"]
    assert app.exists()
    recorder.calls.clear()
    signed = meta.BuildContext(
        "macos-arm64", VERSION, meta.REPO_ROOT, work, out, sign_identity=IDENTITY, notarize=True
    )
    monkeypatch.setenv(macos.NOTARY_KEY_FILE_ENV, str(key))
    monkeypatch.setenv(macos.NOTARY_KEY_ID_ENV, KEY_ID)
    monkeypatch.setenv(macos.NOTARY_ISSUER_ENV, ISSUER)
    macos.package(signed)
    tail = [call[:3] for call in recorder.calls[-6:]]
    assert tail == [
        ["hdiutil", "create", "-volname"],
        ["codesign", "--force", "--sign"],
        ["codesign", "--verify", "--verbose=2"],
        ["xcrun", "notarytool", "submit"],
        ["xcrun", "stapler", "staple"],
        ["xcrun", "stapler", "validate"],
    ]
    monkeypatch.delenv(macos.NOTARY_ISSUER_ENV)
    with pytest.raises(meta.ShipError, match="--notarize needs MACOS_NOTARY_ISSUER_ID"):
        macos.package(signed)


# ---------------------------------------------------------------------------------------------
# the LaunchServices launch
# ---------------------------------------------------------------------------------------------
FIXTURE = Path("/private/tmp/data/zoo.h5")
GOOD_LOG = [
    "2026-11-29 12:00:00,000 INFO tinyh5.app [MainThread]: allocator policy: MallocLargeCache=0",
    (
        "2026-11-29 12:00:00,100 INFO tinyh5.app [MainThread]: TinyH5 0.1.0 starting; command "
        "line opens nothing"
    ),
    (
        "2026-11-29 12:00:01,000 INFO tinyh5.ui.open_flows [MainThread]: the system asked to "
        "open /tmp/data/zoo.h5"
    ),
    (
        "2026-11-29 12:00:02,000 INFO tinyh5.app [MainThread]: TINYH5_TEST_QUIT_AFTER_MS: "
        "quitting with / (file 1) selected"
    ),
]


def test_launchservices_command_line(tmp_path: Path) -> None:
    command = macos.launchservices_command(tmp_path / "LS" / "TinyH5.app", FIXTURE, tmp_path / "a")
    assert command == [
        "open",
        "-W",
        "-n",
        "--env",
        "QT_QPA_PLATFORM=cocoa",  # only cocoa delivers the open-document event (ship.macos)
        "--env",
        f"TINYH5_APP_DIR={tmp_path / 'a'}",
        "--env",
        "TINYH5_TEST_QUIT_AFTER_MS=0",
        "--env",
        "TINYH5_TEST_EXPECT_FILES=1",
        "-a",
        str(tmp_path / "LS" / "TinyH5.app"),
        str(FIXTURE),
    ]


LOG_CASES = [
    ("passes", GOOD_LOG, None),
    ("no-open-line", [GOOD_LOG[0], GOOD_LOG[3]], "the open-document event got lost"),
    (
        "other-file",
        [*GOOD_LOG[:2], GOOD_LOG[2].replace("zoo.h5", "big.h5"), GOOD_LOG[3]],
        "the open-document event got lost",
    ),
    (
        "re-exec",
        [
            "... re-executing the app with MallocLargeCache=0 for the macOS allocator policy",
            *GOOD_LOG,
        ],
        "the app re-executed itself",
    ),
    (
        "quit-nothing",
        [*GOOD_LOG[:3], GOOD_LOG[3].replace("/ (file 1)", "nothing")],
        "the app quit with nothing selected",
    ),
    ("no-quit", GOOD_LOG[:3], "no quit line"),
    ("no-policy", GOOD_LOG[1:], "LSEnvironment did not reach the app"),
]


@pytest.mark.parametrize(
    ("lines", "problem"), [c[1:] for c in LOG_CASES], ids=[c[0] for c in LOG_CASES]
)
def test_the_launch_log_is_matched(lines: list[str], problem: str | None) -> None:
    if problem is None:
        matched = macos.match_launch_log(lines, FIXTURE)
        assert matched == [GOOD_LOG[0], GOOD_LOG[2], GOOD_LOG[3]]
        return
    with pytest.raises(macos.LaunchCheckError, match=problem) as raised:
        macos.match_launch_log(lines, FIXTURE)
    assert raised.value.log_tail == lines


def _ls_runner(log: list[str]) -> Recorder:
    def respond(args: list[str]) -> tuple[int, str, str]:
        if args[0] == "open":
            app_dir = Path(args[args.index("--env", 5) + 1].split("=", 1)[1])
            (app_dir / "log").mkdir(parents=True)
            (app_dir / "log" / "tinyh5.log").write_text("\n".join(log) + "\n", encoding="utf-8")
        return 0, "", ""

    return Recorder(respond)


@pytest.mark.skipif(sys.platform == "win32", reason="macOS paths (the launch is macOS only)")
@pytest.mark.parametrize("good", [True, False])
def test_launchservices_check_unregisters_the_copy(
    good: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    volume = tmp_path / "Volumes" / "TinyH5"
    (volume / "TinyH5.app").mkdir(parents=True)

    @contextlib.contextmanager
    def fake_mount(dmg: Path, **_kwargs: object) -> Iterator[Path]:
        yield volume

    monkeypatch.setattr(macos, "mount", fake_mount)
    recorder = _ls_runner(GOOD_LOG if good else GOOD_LOG[:3])
    work = tmp_path / "work"
    copy = work / "LS" / "TinyH5.app"
    if good:
        lines = macos.launchservices_check(tmp_path / "x.dmg", FIXTURE, work, run=recorder)
        assert lines.splitlines() == [GOOD_LOG[0], GOOD_LOG[2], GOOD_LOG[3]]
    else:
        with pytest.raises(macos.LaunchCheckError, match="no quit line"):
            macos.launchservices_check(tmp_path / "x.dmg", FIXTURE, work, run=recorder)
    assert recorder.calls[0] == ["ditto", str(volume / "TinyH5.app"), str(copy)]
    assert recorder.calls[1] == macos.launchservices_command(copy, FIXTURE, work / "ls-app")
    assert recorder.options[1]["timeout"] == macos.LAUNCH_TIMEOUT_S
    assert recorder.calls[-1] == [macos.LSREGISTER, "-u", str(copy)]
    assert not (work / "LS").exists()


# ---------------------------------------------------------------------------------------------
# stdlib only (rule 80)
# ---------------------------------------------------------------------------------------------
def test_the_tools_import_only_the_standard_library(tmp_path: Path) -> None:
    probe = (
        "import sys\n"
        f"sys.path.insert(0, {str(meta.REPO_ROOT / 'scripts')!r})\n"
        "import ship.build, ship.macos, ship.smoke\n"
        "tops = {name.split('.')[0] for name in sys.modules}\n"
        "print(sorted(t for t in tops if t not in sys.stdlib_module_names and t != 'ship'"
        " and not t.startswith('_')))\n"
    )
    done = subprocess.run(
        [sys.executable, "-I", "-c", probe],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
        cwd=tmp_path,
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "[]"


def test_build_release_help_lists_the_flags_of_4_7(tmp_path: Path) -> None:
    done = subprocess.run(
        [sys.executable, "-I", str(BUILD_RELEASE), "--help"],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
        cwd=tmp_path,
    )
    assert done.returncode == 0, done.stderr
    for flag in (
        "--target",
        "--work",
        "--out",
        "--sign-identity",
        "--entitlements",
        "--notarize",
        "--sign-sha1",
        "--skip-installer",
        "--dry-run",
    ):
        assert flag in done.stdout
