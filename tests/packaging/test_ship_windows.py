"""``ship.windows``: version resource, Inno Setup, signtool and the install smoke test
(contract 3.11, 4.6.8, 6.3, 8.1).

No Windows tool runs here: commands go to recording runners, the SDK and Inno Setup are fake
trees, and the registry is a fake ``winreg`` (HKCU and HKLM). The fake installer applies the
``[Registry]`` section of the real ``packaging/windows/tinyh5.iss`` with Inno Setup's install and
uninstall semantics, so the smoke test's checks are exercised against the script it ships.
"""

from __future__ import annotations

import ast
import json
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Any

import pytest
from ship import meta, windows

THUMB = "0123456789ABCDEF0123456789ABCDEF01234567"
FIXTURE_OBJECT = "/filters/zstd"
TARGET = "windows-x64"
SIGNTOOL = Path(r"C:\Program Files (x86)\Windows Kits\10\bin\10.0.26100.0\x64\signtool.exe")
ISCC = Path(r"C:\Program Files (x86)\Inno Setup 6\ISCC.exe")
ISS = meta.REPO_ROOT / "packaging" / "windows" / "tinyh5.iss"
UNINSTALL_KEY = (
    "Software\\Microsoft\\Windows\\CurrentVersion\\Uninstall\\"
    "{2D515C5A-AA0F-4587-A4B0-15C9FC9A3BDD}_is1"
)
EXTENSIONS = (".h5", ".hdf5", ".he5", ".hdf", ".nc", ".nc4", ".mat", ".h5ad")

Completed = subprocess.CompletedProcess[str]


def _done(args: str | Sequence[str], code: int = 0, out: str = "") -> Completed:
    return subprocess.CompletedProcess(args, code, out, None)


def _ctx(tmp_path: Path, **kwargs: Any) -> meta.BuildContext:
    base = tmp_path / "Builds Ü"
    return meta.BuildContext(
        target=TARGET,
        version="0.1.0",
        repo=meta.REPO_ROOT,
        work=base / "work",
        out=base / "out",
        **kwargs,
    )


def _onedir(ctx: meta.BuildContext) -> Path:
    onedir = ctx.onedir()
    files = (
        "TinyH5.exe",
        "_internal/python312.dll",
        "_internal/PySide6/Qt6Core.dll",
        "_internal/numpy/_core/_multiarray_umath.cp312-win_amd64.pyd",
        "_internal/base_library.zip",
        "_internal/h5py/defs.cp312-win_amd64.PYD",
    )
    for rel in files:
        path = onedir / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"MZ")
    return onedir


# ---------------------------------------------------------------------------------------------
# The version resource


VERSION_TEXT_0_1_0 = """\
# UTF-8
# The version resource of TinyH5.exe, written by scripts/ship/windows.py from the
# version in pyproject.toml; PyInstaller evaluates this text.
VSVersionInfo(
  ffi=FixedFileInfo(
    filevers=(0, 1, 0, 0),
    prodvers=(0, 1, 0, 0),
    mask=0x3F,
    flags=0x0,
    OS=0x40004,
    fileType=0x1,
    subtype=0x0,
    date=(0, 0),
  ),
  kids=[
    StringFileInfo(
      [
        StringTable(
          '040904B0',
          [
          StringStruct('CompanyName', 'TinyH5 project'),
          StringStruct('FileDescription', 'TinyH5'),
          StringStruct('FileVersion', '0.1.0'),
          StringStruct('InternalName', 'TinyH5'),
          StringStruct('LegalCopyright', 'MIT License'),
          StringStruct('OriginalFilename', 'TinyH5.exe'),
          StringStruct('ProductName', 'TinyH5'),
          StringStruct('ProductVersion', '0.1.0'),
          ],
        ),
      ]
    ),
    VarFileInfo([VarStruct('Translation', [1033, 1200])]),
  ],
)
"""


def test_version_file_text_is_exact() -> None:
    assert windows.version_file_text("0.1.0") == VERSION_TEXT_0_1_0
    assert windows.version_file_text("0.1.0") == windows.version_file_text("0.1.0")


class _Stub:
    """A stand-in for PyInstaller's version-info classes: keeps its arguments."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.args = args
        self.kwargs = kwargs


def _stub_namespace() -> dict[str, Any]:
    names = (
        "VSVersionInfo",
        "FixedFileInfo",
        "StringFileInfo",
        "StringTable",
        "StringStruct",
        "VarFileInfo",
        "VarStruct",
    )
    return {name: type(name, (_Stub,), {}) for name in names}


def test_version_file_keeps_the_suffix_only_in_the_strings() -> None:
    text = windows.version_file_text("1.2.3rc1")
    info = eval(text, _stub_namespace())  # noqa: S307  (our own generated text)
    ffi = info.kwargs["ffi"]
    assert ffi.kwargs["filevers"] == (1, 2, 3, 0)
    assert ffi.kwargs["prodvers"] == (1, 2, 3, 0)
    table = info.kwargs["kids"][0].args[0][0]
    assert table.args[0] == "040904B0"
    strings = {item.args[0]: item.args[1] for item in table.args[1]}
    assert strings == {
        "CompanyName": meta.PUBLISHER,
        "FileDescription": "TinyH5",
        "FileVersion": "1.2.3rc1",
        "InternalName": "TinyH5",
        "LegalCopyright": "MIT License",
        "OriginalFilename": "TinyH5.exe",
        "ProductName": "TinyH5",
        "ProductVersion": "1.2.3rc1",
    }


def _pyinstaller_versioninfo() -> Path | None:
    import importlib.util

    spec = importlib.util.find_spec("PyInstaller")
    if spec is None or spec.origin is None:
        return None
    path = Path(spec.origin).parent / "utils" / "win32" / "versioninfo.py"
    return path if path.is_file() else None


def test_version_file_evaluates_with_pyinstallers_own_classes() -> None:
    """PyInstaller ``eval``s the text in its ``versioninfo`` module; that module imports the
    Windows-only ``pefile``, so its seven classes are taken from its source by AST."""
    source = _pyinstaller_versioninfo()
    if source is None:
        pytest.skip("PyInstaller (the build dependency group) is not installed")
    tree = ast.parse(source.read_text(encoding="utf-8"))
    wanted = {
        "VSVersionInfo",
        "FixedFileInfo",
        "StringFileInfo",
        "StringTable",
        "StringStruct",
        "VarFileInfo",
        "VarStruct",
    }
    classes: list[ast.stmt] = [
        node for node in tree.body if isinstance(node, ast.ClassDef) and node.name in wanted
    ]
    assert {node.name for node in classes if isinstance(node, ast.ClassDef)} == wanted
    namespace: dict[str, Any] = {}
    code = compile(ast.Module(body=classes, type_ignores=[]), str(source), "exec")
    exec(code, namespace)  # noqa: S102  (PyInstaller's own class definitions)
    info = eval(windows.version_file_text("1.2.3rc1"), namespace)  # noqa: S307
    assert type(info).__name__ == "VSVersionInfo"
    assert (info.ffi.fileVersionMS, info.ffi.fileVersionLS) == ((1 << 16) | 2, 3 << 16)
    assert (info.ffi.productVersionMS, info.ffi.productVersionLS) == ((1 << 16) | 2, 3 << 16)
    table = info.kids[0].kids[0]
    assert table.name == "040904B0"
    assert {kid.name: kid.val for kid in table.kids}["FileVersion"] == "1.2.3rc1"
    assert info.kids[1].kids[0].kids == [1033, 1200]


def test_version_file_writes_under_work_and_a_dry_run_writes_nothing(tmp_path: Path) -> None:
    ctx = _ctx(tmp_path)
    path = windows.version_file(ctx)
    assert path == ctx.work / "version_info.txt"
    assert path.read_bytes() == VERSION_TEXT_0_1_0.encode("utf-8")
    dry = _ctx(tmp_path / "dry", dry_run=True)
    assert windows.version_file(dry) == dry.work / "version_info.txt"
    assert not dry.work.exists()


# ---------------------------------------------------------------------------------------------
# Locating ISCC and signtool


def _which(found: Mapping[str, str]) -> Callable[[str], str | None]:
    table = dict(found)
    return table.get


def test_find_iscc_on_path_then_default_then_error(tmp_path: Path) -> None:
    on_path = str(tmp_path / "bin" / "ISCC.exe")
    assert windows.find_iscc(which=_which({"ISCC.exe": on_path})) == Path(on_path)
    default = tmp_path / "Inno Setup 6" / "ISCC.exe"
    default.parent.mkdir()
    default.write_bytes(b"MZ")
    assert windows.find_iscc(which=_which({}), default=default) == default
    with pytest.raises(meta.ShipError) as caught:
        windows.find_iscc(which=_which({}), default=tmp_path / "missing" / "ISCC.exe")
    assert windows.INNO_INSTALL_HINT in str(caught.value)
    assert "choco install innosetup --version 6.7.1 -y --no-progress" in str(caught.value)


def _kits(root: Path, versions: Sequence[str], *, without_tool: Sequence[str] = ()) -> None:
    for version in versions:
        folder = root / version / "x64"
        folder.mkdir(parents=True)
        if version not in without_tool:
            (folder / "signtool.exe").write_bytes(b"MZ")


def test_find_signtool_highest_sdk_version_wins(tmp_path: Path) -> None:
    kits = tmp_path / "Windows Kits" / "10" / "bin"
    _kits(
        kits,
        ["10.0.9.0", "10.0.17763.0", "10.0.26100.0", "10.0.99999.0", "arm64", "10.0.10.0"],
        without_tool=["10.0.99999.0"],
    )
    (kits / "x64").mkdir()  # a tool folder that is not a version
    found = windows.find_signtool(kits_root=kits, which=_which({}))
    assert found == kits / "10.0.26100.0" / "x64" / "signtool.exe"


def test_find_signtool_numeric_not_textual_order(tmp_path: Path) -> None:
    kits = tmp_path / "bin"
    _kits(kits, ["10.0.9.0", "10.0.10.0"])
    assert windows.find_signtool(kits_root=kits, which=_which({})).parent.parent.name == "10.0.10.0"


def test_find_signtool_path_wins_and_none_is_an_error(tmp_path: Path) -> None:
    kits = tmp_path / "bin"
    _kits(kits, ["10.0.26100.0"])
    on_path = str(tmp_path / "sdk" / "signtool.exe")
    found = windows.find_signtool(kits_root=kits, which=_which({"signtool.exe": on_path}))
    assert found == Path(on_path)
    with pytest.raises(meta.ShipError, match=r"signtool\.exe is neither on PATH"):
        windows.find_signtool(kits_root=tmp_path / "nothing", which=_which({}))
    empty = tmp_path / "empty"
    _kits(empty, ["10.0.26100.0"], without_tool=["10.0.26100.0"])
    with pytest.raises(meta.ShipError):
        windows.find_signtool(kits_root=empty, which=_which({}))


# ---------------------------------------------------------------------------------------------
# ISCC and signtool command lines


def _no_password_or_file_switch(command: Sequence[str]) -> None:
    tokens = [token for arg in command for token in arg.replace("$q", " ").split()]
    for forbidden in ("/p", "/f", "/P", "/F"):
        assert forbidden not in tokens


def test_iscc_command_without_signing(tmp_path: Path) -> None:
    ctx = _ctx(tmp_path)
    command = windows.iscc_command(ctx, ISCC, signtool=None)
    repo = meta.REPO_ROOT
    assert command == [
        str(ISCC),
        "/DAppVersion=0.1.0",
        f"/DSourceDir={ctx.work / 'dist' / 'TinyH5'}",
        f"/DRepoDir={repo}",
        f"/DOutputDir={ctx.out}",
        "/DOutputBase=TinyH5-0.1.0-windows-x64-setup",
        f"/DIconFile={repo / 'packaging' / 'icons' / 'TinyH5.ico'}",
        str(repo / "packaging" / "windows" / "tinyh5.iss"),
    ]
    assert not any(arg.startswith(("/DSign", "/S")) for arg in command)
    # Windows receives the arguments with spaces quoted whole, Ü unchanged (ISCC is Unicode).
    line = subprocess.list2cmdline(command)
    assert f'"/DSourceDir={ctx.work / "dist" / "TinyH5"}"' in line
    assert f'"/DOutputDir={ctx.out}"' in line
    assert "Builds Ü" in line
    assert line.startswith(f'"{ISCC}" /DAppVersion=0.1.0 ')


def test_iscc_command_with_signing(tmp_path: Path) -> None:
    ctx = _ctx(tmp_path, windows_cert_sha1=THUMB.lower())
    command = windows.iscc_command(
        ctx, ISCC, signtool=SIGNTOOL, timestamp_url="http://timestamp.digicert.com"
    )
    assert command[-3] == "/DSign=1"
    assert command[-2] == (
        f"/Stinyh5sign=$q{SIGNTOOL}$q sign /sha1 {THUMB} /s My /fd SHA256 "
        "/tr http://timestamp.digicert.com /td SHA256 /d $qTinyH5$q $f"
    )
    assert command[-1] == str(meta.REPO_ROOT / "packaging" / "windows" / "tinyh5.iss")
    _no_password_or_file_switch(command)
    line = subprocess.list2cmdline(command)
    # The /S definition is one argument; the signtool path keeps its spaces inside Inno's $q.
    assert f'"/Stinyh5sign=$q{SIGNTOOL}$q sign /sha1 {THUMB} ' in line


def test_iscc_command_reads_the_timestamp_secret(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(windows.TIMESTAMP_ENV, "https://ts.example.test/rfc3161")
    ctx = _ctx(tmp_path, windows_cert_sha1=THUMB)
    command = windows.iscc_command(ctx, ISCC, signtool=SIGNTOOL)
    assert "/tr https://ts.example.test/rfc3161 /td SHA256" in command[-2]
    monkeypatch.delenv(windows.TIMESTAMP_ENV)
    assert (
        "/tr http://timestamp.digicert.com "
        in windows.iscc_command(ctx, ISCC, signtool=SIGNTOOL)[-2]
    )


def test_iscc_command_signing_needs_a_thumbprint(tmp_path: Path) -> None:
    with pytest.raises(meta.ShipError, match="thumbprint"):
        windows.iscc_command(_ctx(tmp_path), ISCC, signtool=SIGNTOOL)


@pytest.mark.parametrize("bad", ["", "abc", THUMB + "0", "G" * 40, f" {THUMB}"])
def test_a_bad_thumbprint_never_builds_an_unsigned_installer(tmp_path: Path, bad: str) -> None:
    ctx = _ctx(tmp_path, windows_cert_sha1=bad)
    with pytest.raises(meta.ShipError, match="40-character SHA-1 thumbprint"):
        windows.package(ctx, run=_fail_runner, iscc=ISCC, signtool=SIGNTOOL, environ={})


def _fail_runner(args: Any, **kwargs: Any) -> Completed:
    raise AssertionError(f"nothing may run: {args!r}")


@pytest.mark.parametrize("value", ["ftp://ts.example.test", "timestamp.example.test", "http://a b"])
def test_a_timestamp_secret_that_is_no_url_is_refused_without_echo(value: str) -> None:
    with pytest.raises(meta.ShipError) as caught:
        windows.resolve_timestamp_url({windows.TIMESTAMP_ENV: value})
    assert value not in str(caught.value)
    assert windows.resolve_timestamp_url({}) == windows.DEFAULT_TIMESTAMP_URL
    assert (
        windows.resolve_timestamp_url({windows.TIMESTAMP_ENV: "  "})
        == "http://timestamp.digicert.com"
    )


def test_sign_command_selects_the_certificate_by_thumbprint() -> None:
    files = [Path("C:/b/TinyH5.exe"), Path("C:/b/_internal/x.dll")]
    command = windows.sign_command(SIGNTOOL, THUMB, "http://timestamp.digicert.com", files)
    assert command == [
        str(SIGNTOOL),
        "sign",
        "/sha1",
        THUMB,
        "/s",
        "My",
        "/fd",
        "SHA256",
        "/tr",
        "http://timestamp.digicert.com",
        "/td",
        "SHA256",
        "/d",
        "TinyH5",
        *(str(path) for path in files),
    ]
    _no_password_or_file_switch(command)


class Recorder:
    """A runner that records every command and answers through ``answer``."""

    def __init__(self, answer: Callable[[Any, Mapping[str, Any]], Completed] | None = None):
        self.calls: list[tuple[Any, dict[str, Any]]] = []
        self.answer = answer

    def __call__(self, args: Any, **kwargs: Any) -> Completed:
        self.calls.append((args, kwargs))
        if self.answer is not None:
            return self.answer(args, kwargs)
        return _done(args)

    def commands(self) -> list[Any]:
        return [args for args, _kwargs in self.calls]


def test_sign_files_in_batches_of_64_then_verifies(capsys: pytest.CaptureFixture[str]) -> None:
    files = [Path(f"C:/bundle/_internal/lib{i:03}.dll") for i in range(130)]
    runner = Recorder()
    count = windows.sign_files(
        files,
        signtool=SIGNTOOL,
        cert_sha1=THUMB,
        timestamp_url="https://ts.example.test/secret",
        run=runner,
    )
    assert count == 130
    commands = runner.commands()
    signs = [c for c in commands if c[1] == "sign"]
    verifies = [c for c in commands if c[1] == "verify"]
    assert [len(c) - 14 for c in signs] == [64, 64, 2]
    assert [c[14:] for c in signs] == [
        [str(p) for p in files[0:64]],
        [str(p) for p in files[64:128]],
        [str(p) for p in files[128:]],
    ]
    assert [c[:4] for c in verifies] == [[str(SIGNTOOL), "verify", "/pa", "/q"]] * 3
    assert commands.index(signs[-1]) < commands.index(verifies[0])
    for command in signs:
        assert command[:14] == windows.sign_command(
            SIGNTOOL, THUMB, "https://ts.example.test/secret", []
        )
        _no_password_or_file_switch(command)
    printed = capsys.readouterr().out
    assert "https://ts.example.test/secret" not in printed
    assert "/tr <redacted>" in printed


def test_sign_files_failures_raise_with_the_url_redacted() -> None:
    def fail_sign(args: Any, kwargs: Mapping[str, Any]) -> Completed:
        return _done(
            args, 1 if args[1] == "sign" else 0, "SignTool Error: https://ts.example.test/s"
        )

    with pytest.raises(meta.ShipError) as caught:
        windows.sign_files(
            [Path("C:/a.dll")],
            signtool=SIGNTOOL,
            cert_sha1=THUMB,
            timestamp_url="https://ts.example.test/s",
            run=Recorder(fail_sign),
        )
    assert "signtool sign exited with 1" in str(caught.value)
    assert "https://ts.example.test/s" not in str(caught.value)

    def fail_verify(args: Any, kwargs: Mapping[str, Any]) -> Completed:
        return _done(args, 1 if args[1] == "verify" else 0)

    with pytest.raises(meta.ShipError, match="rejects a file it has just signed"):
        windows.sign_files(
            [Path("C:/a.dll")],
            signtool=SIGNTOOL,
            cert_sha1=THUMB,
            timestamp_url=windows.DEFAULT_TIMESTAMP_URL,
            run=Recorder(fail_verify),
        )


# ---------------------------------------------------------------------------------------------
# package


def _iscc_writes_setup(ctx: meta.BuildContext, *, signed_dlls: Sequence[str] = ()) -> Recorder:
    def answer(args: Any, kwargs: Mapping[str, Any]) -> Completed:
        if args[0] == str(ISCC):
            setup = ctx.out / meta.artifact_name(ctx.target, ctx.version)
            setup.write_bytes(b"MZ setup")
            return _done(args)
        if args[1] == "verify" and len(args) == 5:
            name = Path(args[4]).name
            signed = name in signed_dlls or name.endswith("-setup.exe")
            return _done(args, 0 if signed else 1)
        return _done(args)

    return Recorder(answer)


def test_package_unsigned_runs_only_iscc(tmp_path: Path) -> None:
    ctx = _ctx(tmp_path)
    _onedir(ctx)
    runner = _iscc_writes_setup(ctx)
    setup = windows.package(ctx, run=runner, iscc=ISCC, environ={})
    assert setup == ctx.out / "TinyH5-0.1.0-windows-x64-setup.exe"
    assert setup.is_file()
    assert runner.commands() == [windows.iscc_command(ctx, ISCC, signtool=None)]
    assert runner.calls[0][1]["capture_output"] is False


def test_package_signs_what_signtool_rejects_then_inno_signs_the_setup(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ctx = _ctx(tmp_path, windows_cert_sha1=THUMB)
    onedir = _onedir(ctx)
    runner = _iscc_writes_setup(ctx, signed_dlls=["Qt6Core.dll"])
    private_url = "https://ts.example.test/private"
    setup = windows.package(
        ctx, run=runner, iscc=ISCC, signtool=SIGNTOOL, environ={windows.TIMESTAMP_ENV: private_url}
    )
    commands = runner.commands()
    internal = onedir / "_internal"
    candidates = sorted(
        [
            internal / "python312.dll",
            internal / "PySide6" / "Qt6Core.dll",
            internal / "numpy" / "_core" / "_multiarray_umath.cp312-win_amd64.pyd",
            internal / "h5py" / "defs.cp312-win_amd64.PYD",
        ]
    )
    checks = [[str(SIGNTOOL), "verify", "/pa", "/q", str(path)] for path in candidates]
    assert commands[: len(checks)] == checks
    unsigned = [onedir / "TinyH5.exe", *(p for p in candidates if p.name != "Qt6Core.dll")]
    assert commands[len(checks)] == windows.sign_command(SIGNTOOL, THUMB, private_url, unsigned)
    assert commands[len(checks) + 1] == [
        str(SIGNTOOL),
        "verify",
        "/pa",
        "/q",
        *(str(p) for p in unsigned),
    ]
    iscc = commands[len(checks) + 2]
    assert iscc == windows.iscc_command(ctx, ISCC, signtool=SIGNTOOL, timestamp_url=private_url)
    assert "/DSign=1" in iscc
    assert commands[-1] == [str(SIGNTOOL), "verify", "/pa", "/q", str(setup)]
    for command in commands:
        _no_password_or_file_switch(command)
    printed = capsys.readouterr().out
    assert private_url not in printed
    assert printed.count("<redacted>") >= 2  # the sign batch and the ISCC line
    assert f"/sha1 {THUMB}" in printed


def test_package_fails_when_iscc_fails_or_writes_nothing(tmp_path: Path) -> None:
    ctx = _ctx(tmp_path)
    _onedir(ctx)
    with pytest.raises(meta.ShipError, match="ISCC exited with 2"):
        windows.package(ctx, run=Recorder(lambda a, _k: _done(a, 2)), iscc=ISCC, environ={})
    with pytest.raises(meta.ShipError, match="wrote no"):
        windows.package(ctx, run=Recorder(), iscc=ISCC, environ={})
    with pytest.raises(meta.ShipError, match=r"holds no TinyH5\.exe"):
        windows.package(_ctx(tmp_path / "empty"), run=Recorder(), iscc=ISCC, environ={})


def test_package_refuses_another_target(tmp_path: Path) -> None:
    ctx = meta.BuildContext("linux-x86_64", "0.1.0", meta.REPO_ROOT, tmp_path, tmp_path)
    with pytest.raises(meta.ShipError, match="Windows targets"):
        windows.package(ctx, run=Recorder())


def test_package_dry_run_prints_every_command_and_runs_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def missing() -> Path:
        raise meta.ShipError("not here")

    monkeypatch.setattr(windows, "find_iscc", missing)
    monkeypatch.setattr(windows, "find_signtool", missing)
    ctx = _ctx(tmp_path, windows_cert_sha1=THUMB, dry_run=True)
    setup = windows.package(
        ctx, run=_fail_runner, environ={windows.TIMESTAMP_ENV: "https://ts.example.test/x"}
    )
    assert setup == ctx.out / "TinyH5-0.1.0-windows-x64-setup.exe"
    assert not (tmp_path / "Builds Ü").exists()
    printed = capsys.readouterr().out
    lines = printed.splitlines()
    assert "== sign the executables" in lines
    assert "== Inno Setup" in lines
    sign_line = subprocess.list2cmdline(
        [
            "signtool.exe",
            "sign",
            "/sha1",
            THUMB,
            "/s",
            "My",
            "/fd",
            "SHA256",
            "/tr",
            "<redacted>",
            "/td",
            "SHA256",
            "/d",
            "TinyH5",
            str(ctx.onedir() / "TinyH5.exe"),
        ]
    )
    assert f"$ {sign_line}" in lines
    iscc = windows.iscc_command(
        ctx, windows.ISCC_DEFAULT, signtool=Path("signtool.exe"), timestamp_url="<redacted>"
    )
    assert f"$ {subprocess.list2cmdline(iscc)}" in lines
    assert "https://ts.example.test/x" not in printed


def test_tool_versions_records_inno_setup(tmp_path: Path) -> None:
    ctx = _ctx(tmp_path)
    assert windows.tool_versions(ctx, {"INNO_VERSION": "6.7.1.0"}) == {"Inno Setup": "6.7.1.0"}
    assert windows.tool_versions(ctx, {}) == {"Inno Setup": "unknown (INNO_VERSION is not set)"}


# ---------------------------------------------------------------------------------------------
# A fake winreg and a fake Inno Setup that applies the real script's [Registry] section


class FakeKey:
    def __init__(self, root: int, path: str) -> None:
        self.root = root
        self.path = path

    def __enter__(self) -> FakeKey:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
        /,
    ) -> None:
        return None


class FakeWinReg:
    """``winreg`` over a dict: case-insensitive key paths and value names, values in order."""

    HKEY_CURRENT_USER = 0x80000001
    HKEY_LOCAL_MACHINE = 0x80000002
    KEY_READ = 0x20019
    KEY_WOW64_64KEY = 0x0100

    def __init__(self) -> None:
        self.keys: dict[tuple[int, str], dict[str, object]] = {}
        self.access: set[int] = set()

    # -- the winreg calls the smoke test makes
    def OpenKey(self, key: int, sub_key: str, _reserved: int, access: int, /) -> FakeKey:  # noqa: N802
        self.access.add(access)
        if (key, sub_key.casefold()) not in self.keys:
            raise FileNotFoundError(2, "The system cannot find the file specified")
        return FakeKey(key, sub_key)

    def QueryValueEx(self, key: Any, name: str, /) -> tuple[object, int]:  # noqa: N802
        values = self.keys[(key.root, key.path.casefold())]
        for stored, value in values.items():
            if stored.casefold() == name.casefold():
                return value, 1
        raise FileNotFoundError(2, "The system cannot find the file specified")

    def EnumValue(self, key: Any, index: int, /) -> tuple[str, object, int]:  # noqa: N802
        items = list(self.keys[(key.root, key.path.casefold())].items())
        if index >= len(items):
            raise OSError(259, "No more data is available")
        return items[index][0], items[index][1], 1

    # -- helpers for the fakes
    def create(self, root: int, path: str) -> None:
        parts = path.split("\\")
        for end in range(1, len(parts) + 1):
            self.keys.setdefault((root, "\\".join(parts[:end]).casefold()), {})

    def set(self, root: int, path: str, name: str, value: object) -> None:
        self.create(root, path)
        values = self.keys[(root, path.casefold())]
        for stored in list(values):
            if stored.casefold() == name.casefold():
                del values[stored]
        values[name] = value

    def get(self, root: int, path: str, name: str = "") -> object | None:
        for stored, value in self.keys.get((root, path.casefold()), {}).items():
            if stored.casefold() == name.casefold():
                return value
        return None

    def has(self, root: int, path: str) -> bool:
        return (root, path.casefold()) in self.keys

    def delete_value(self, root: int, path: str, name: str) -> None:
        values = self.keys.get((root, path.casefold()), {})
        for stored in list(values):
            if stored.casefold() == name.casefold():
                del values[stored]

    def _children(self, root: int, path: str) -> list[tuple[int, str]]:
        prefix = path.casefold() + "\\"
        return [key for key in self.keys if key[0] == root and key[1].startswith(prefix)]

    def delete_tree(self, root: int, path: str) -> None:
        for key in [*self._children(root, path), (root, path.casefold())]:
            self.keys.pop(key, None)

    def delete_if_empty(self, root: int, path: str) -> None:
        empty = self.has(root, path) and not self.keys[(root, path.casefold())]
        if empty and not self._children(root, path):
            del self.keys[(root, path.casefold())]

    def snapshot(self, root: int) -> dict[str, dict[str, object]]:
        return {path: dict(values) for (r, path), values in self.keys.items() if r == root}


_PARAM = re.compile(r'\s*(\w+):\s*(?:"((?:[^"]|"")*)"|([^;]*?))\s*(?:;|$)')


def iss_registry() -> list[dict[str, str]]:
    """The ``[Registry]`` entries of the real ``tinyh5.iss``, parsed as Inno Setup does."""
    entries: list[dict[str, str]] = []
    section = ""
    for raw in ISS.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line.startswith("[") and line.endswith("]"):
            section = line
            continue
        if section != "[Registry]" or not line or line.startswith(";"):
            continue
        entry: dict[str, str] = {}
        pos = 0
        while pos < len(line):
            match = _PARAM.match(line, pos)
            assert match is not None, line
            name, quoted, plain = match.groups()
            entry[name] = quoted.replace('""', '"') if quoted is not None else plain.strip()
            if match.end() == pos:
                break
            pos = match.end()
        entries.append(entry)
    return entries


@pytest.fixture(scope="module")
def registry_entries() -> list[dict[str, str]]:
    entries = iss_registry()
    assert len(entries) == 43  # 6 ProgID, 24 Open With, 10 Applications, 3 default lines
    return entries


class FakeInno:
    """The installer, the uninstaller and the installed app, as one recording runner.

    Install: every ``[Registry]`` entry in order (``Tasks: associate`` only with that task),
    ``{app}`` expanded, plus Inno's uninstall key; files ``TinyH5.exe`` and ``unins000.exe``.
    Uninstall: the script's ``[Code]`` (the default value of .h5/.hdf5/.he5 while it names
    TinyH5.HDF5File), then the entries in reverse with ``uninsdeletevalue``,
    ``uninsdeletekey`` and ``uninsdeletekeyifempty``; the folder goes."""

    def __init__(
        self,
        reg: FakeWinReg,
        entries: list[dict[str, str]],
        *,
        selftest_code: int = 0,
        selftest_writes_into_install: bool = False,
        selftest_times_out: bool = False,
        uninstall_leaves_folder: bool = False,
        uninstall_keeps: str | None = None,
        install_code: int = 0,
    ) -> None:
        self.reg = reg
        self.entries = entries
        self.selftest_code = selftest_code
        self.selftest_writes_into_install = selftest_writes_into_install
        self.selftest_times_out = selftest_times_out
        self.uninstall_leaves_folder = uninstall_leaves_folder
        self.uninstall_keeps = uninstall_keeps
        self.install_code = install_code
        self.calls: list[tuple[Any, dict[str, Any]]] = []
        self.root = 0
        self.app: Path | None = None
        self.applied: list[dict[str, str]] = []

    def __call__(self, args: Any, **kwargs: Any) -> Completed:
        self.calls.append((args, kwargs))
        if isinstance(args, str) and "unins000.exe" in args:
            self._uninstall()
            return _done(args)
        if isinstance(args, str):
            return self._install(args)
        if args[0] == "taskkill":
            return _done(args, 128)
        assert "--self-test" in args
        return self._selftest(args, kwargs)

    def _install(self, command: str) -> Completed:
        match = re.search(r'/DIR="([^"]+)"', command)
        assert match is not None
        self.app = Path(match.group(1))
        self.root = (
            self.reg.HKEY_LOCAL_MACHINE if "/ALLUSERS" in command else self.reg.HKEY_CURRENT_USER
        )
        task_match = re.search(r"/TASKS=(\S+)", command)
        tasks = set(task_match.group(1).split(",")) if task_match is not None else set()
        log = re.search(r'/LOG="([^"]+)"', command)
        assert log is not None
        Path(log.group(1)).write_text(
            "Log opened.\nInstallation process succeeded.\n", encoding="utf-8"
        )
        self.app.mkdir(parents=True)
        for name in ("TinyH5.exe", "unins000.exe"):
            (self.app / name).write_bytes(b"MZ")
        if self.install_code:  # failed after copying the files, before the registry
            return _done(command, self.install_code)
        for entry in self.entries:
            if "Tasks" in entry and entry["Tasks"] not in tasks:
                continue
            assert entry["Root"] == "HKA"
            self.applied.append(entry)
            subkey = entry["Subkey"]
            self.reg.create(self.root, subkey)
            if "ValueType" in entry:
                data = entry.get("ValueData", "").replace("{app}\\", str(self.app) + os.sep)
                self.reg.set(self.root, subkey, entry.get("ValueName", ""), data)
        self.reg.set(self.root, UNINSTALL_KEY, "DisplayVersion", meta.project_version())
        return _done(command)

    def _uninstall(self) -> None:
        for ext in (".h5", ".hdf5", ".he5"):  # the script's [Code] at usUninstall
            key = f"Software\\Classes\\{ext}"
            if self.reg.get(self.root, key) == "TinyH5.HDF5File":
                self.reg.delete_value(self.root, key, "")
        for entry in reversed(self.applied):
            flags = entry.get("Flags", "").split()
            subkey = entry["Subkey"]
            if self.uninstall_keeps is not None and subkey.endswith(self.uninstall_keeps):
                continue
            if "uninsdeletevalue" in flags:
                self.reg.delete_value(self.root, subkey, entry.get("ValueName", ""))
            if "uninsdeletekey" in flags:
                self.reg.delete_tree(self.root, subkey)
            if "uninsdeletekeyifempty" in flags:
                self.reg.delete_if_empty(self.root, subkey)
        self.reg.delete_tree(self.root, UNINSTALL_KEY)
        assert self.app is not None
        if not self.uninstall_leaves_folder:
            shutil.rmtree(self.app)

    def _selftest(self, args: list[str], kwargs: Mapping[str, Any]) -> Completed:
        if self.selftest_times_out:
            raise subprocess.TimeoutExpired(args, kwargs["timeout"])
        report = Path(args[args.index("--self-test-report") + 1])
        shot = Path(args[args.index("--self-test-shot") + 1])
        ok = self.selftest_code == 0
        phases = [{"name": "runtime", "ok": True, "ms": 1.0, "detail": ""}]
        phases.append({"name": "plot", "ok": ok, "ms": 2.0, "detail": "" if ok else "no frame"})
        report.write_text(
            json.dumps(
                {
                    "schema": 1,
                    "ok": ok,
                    "qt_platform": kwargs["env"]["QT_QPA_PLATFORM"],
                    "phases": phases,
                    "log_tail": [] if ok else ["ERROR plot failed"],
                }
            ),
            encoding="utf-8",
        )
        if ok:
            shot.write_bytes(b"\x89PNG\r\n\x1a\n")
        if self.selftest_writes_into_install:
            assert self.app is not None
            (self.app / "__pycache__").mkdir(exist_ok=True)
            (self.app / "__pycache__" / "x.pyc").write_bytes(b"")
        return _done(args, self.selftest_code, "TinyH5 self-test 0.1.0 (frozen)\n")

    def selftests(self) -> list[tuple[list[str], dict[str, Any]]]:
        return [(a, k) for a, k in self.calls if isinstance(a, list) and "--self-test" in a]


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps = 0

    def sleep(self, seconds: float) -> None:
        self.sleeps += 1
        self.now += seconds

    def clock(self) -> float:
        return self.now


@dataclass(frozen=True)
class Host:
    """The smoke test's inputs: the setup, the fixture, the out and work folders, the
    environment (with variables the self-test must not inherit) and the fake registry."""

    setup: Path
    fixture: Path
    out: Path
    work: Path
    environ: dict[str, str]
    reg: FakeWinReg


@pytest.fixture
def host(tmp_path: Path) -> Host:
    setup = tmp_path / "dist-release" / "TinyH5-0.1.0-windows-x64-setup.exe"
    setup.parent.mkdir(parents=True)
    setup.write_bytes(b"MZ setup")
    fixture = tmp_path / "fixtures" / "zoo.h5"
    fixture.parent.mkdir()
    fixture.write_bytes(b"\x89HDF\r\n\x1a\n")
    environ = {
        "RUNNER_TEMP": str(tmp_path / "runner temp"),
        "ProgramW6432": str(tmp_path / "Program Files"),
        "PATH": "C:\\Windows\\system32",
        "MallocLargeCache": "0",
        "TINYH5_APP_DIR": "C:\\elsewhere",
        "_PYI_APPLICATION_HOME_DIR": "C:\\bundle",
        "QT_PLUGIN_PATH": "C:\\bundle\\PySide6\\plugins",
        "QT_QPA_PLATFORM": "offscreen",
    }
    return Host(setup, fixture, tmp_path / "dist-release", tmp_path / "work", environ, FakeWinReg())


def _smoke(
    host: Host,
    fake: Any,
    *,
    all_users: bool = False,
    platforms: Sequence[str] = ("offscreen",),
    clock: FakeClock | None = None,
    obj: str = FIXTURE_OBJECT,
    registry: FakeWinReg | None = None,
) -> list[dict[str, object]]:
    timer = clock or FakeClock()
    return windows.smoke(
        TARGET,
        host.setup,
        host.fixture,
        obj,
        host.out,
        host.work,
        platforms=platforms,
        all_users=all_users,
        registry=registry if registry is not None else host.reg,
        run=fake,
        environ=host.environ,
        sleep=timer.sleep,
        clock=timer.clock,
    )


def test_smoke_per_user_install_registry_and_clean_uninstall(
    tmp_path: Path, host: Host, registry_entries: list[dict[str, str]]
) -> None:
    reg = host.reg
    reg.set(reg.HKEY_LOCAL_MACHINE, "Software\\Classes\\.mat", "", "Other.MatFile")
    hklm_before = reg.snapshot(reg.HKEY_LOCAL_MACHINE)
    fake = FakeInno(reg, registry_entries)
    reports = _smoke(host, fake, platforms=("offscreen", "windows"))
    install_dir = tmp_path / "runner temp" / "TinyH5 Prüfung"
    out = host.out
    assert fake.calls[0][0] == (
        f'"{host.setup}" /VERYSILENT /SUPPRESSMSGBOXES /NORESTART /CURRENTUSER /TASKS=associate '
        f'/DIR="{install_dir}" /LOG="{out / "install.log"}"'
    )
    assert fake.root == reg.HKEY_CURRENT_USER
    selftests = fake.selftests()
    assert [k["env"]["QT_QPA_PLATFORM"] for _a, k in selftests] == ["offscreen", "windows"]
    names = ["selftest-windows-x64.json", "selftest-windows-x64-windows.json"]
    for (args, kwargs), name in zip(selftests, names, strict=True):
        assert args == [
            str(install_dir / "TinyH5.exe"),
            "--self-test",
            str(host.fixture),
            FIXTURE_OBJECT,
            "--self-test-report",
            str(out / name),
            "--self-test-shot",
            str(out / name.replace(".json", ".png")),
        ]
        assert kwargs["timeout"] == 240.0
        env = kwargs["env"]
        for scrubbed in (
            "MallocLargeCache",
            "TINYH5_APP_DIR",
            "_PYI_APPLICATION_HOME_DIR",
            "QT_PLUGIN_PATH",
        ):
            assert scrubbed not in env
        assert env["PATH"] == "C:\\Windows\\system32"
    assert fake.calls[-1][0] == (
        f'"{install_dir / "unins000.exe"}" /VERYSILENT /SUPPRESSMSGBOXES /NORESTART'
    )
    assert [r["qt_platform"] for r in reports] == ["offscreen", "windows"]
    assert (out / "selftest-windows-x64.png").is_file()
    assert (out / "selftest-windows-x64-windows.png").is_file()
    assert not install_dir.exists()
    # Nothing of TinyH5 is left in HKCU (only the parents the fake made); HKLM never changed.
    assert reg.snapshot(reg.HKEY_CURRENT_USER) == {
        path: {}
        for path in (
            "software",
            "software\\classes",
            "software\\classes\\applications",
            "software\\microsoft",
            "software\\microsoft\\windows",
            "software\\microsoft\\windows\\currentversion",
            "software\\microsoft\\windows\\currentversion\\uninstall",
        )
    }
    assert reg.snapshot(reg.HKEY_LOCAL_MACHINE) == hklm_before
    assert reg.access == {reg.KEY_READ | reg.KEY_WOW64_64KEY}


def test_smoke_all_users_installs_into_program_files_and_hklm(
    tmp_path: Path, host: Host, registry_entries: list[dict[str, str]]
) -> None:
    reg = host.reg
    fake = FakeInno(reg, registry_entries)
    reports = _smoke(host, fake, all_users=True)
    install_dir = tmp_path / "Program Files" / "TinyH5 Prüfung"
    command = fake.calls[0][0]
    assert command == windows.install_command(
        host.setup, install_dir, host.out / "install-allusers.log", all_users=True
    )
    assert " /ALLUSERS /TASKS=associate " in command
    assert f'/DIR="{install_dir}"' in command
    assert fake.root == reg.HKEY_LOCAL_MACHINE
    assert len(reports) == 1
    assert (host.out / "selftest-windows-x64-allusers.json").is_file()
    assert (host.out / "selftest-windows-x64-allusers.png").is_file()
    assert not install_dir.exists()
    assert not reg.has(reg.HKEY_LOCAL_MACHINE, "Software\\Classes\\TinyH5.HDF5File")
    assert not reg.has(reg.HKEY_LOCAL_MACHINE, UNINSTALL_KEY)


def test_smoke_reports_a_leftover_empty_extension_key(
    host: Host, registry_entries: list[dict[str, str]]
) -> None:
    fake = FakeInno(host.reg, registry_entries, uninstall_keeps="\\.nc")
    with pytest.raises(meta.ShipError) as caught:
        _smoke(host, fake)
    message = str(caught.value)
    assert "Software\\Classes\\.nc did not exist before the install and is left" in message
    assert "found 1 problem(s)" in message


def test_smoke_leaves_a_pre_existing_extension_key_alone(
    host: Host, registry_entries: list[dict[str, str]]
) -> None:
    reg = host.reg
    hkcu = reg.HKEY_CURRENT_USER
    reg.set(hkcu, "Software\\Classes\\.h5", "", "Other.HDF5")
    reg.set(hkcu, "Software\\Classes\\.h5\\OpenWithProgids", "Other.HDF5", "")
    reg.set(hkcu, "Software\\Classes\\.nc", "", "Other.NetCDF")
    _smoke(host, FakeInno(reg, registry_entries))
    # The .h5 key and its other value stay; Inno's [Code] removed TinyH5's default only.
    assert reg.has(hkcu, "Software\\Classes\\.h5")
    assert reg.get(hkcu, "Software\\Classes\\.h5\\OpenWithProgids", "Other.HDF5") == ""
    assert reg.get(hkcu, "Software\\Classes\\.h5") is None
    # An Open With type keeps the other program's default throughout.
    assert reg.get(hkcu, "Software\\Classes\\.nc") == "Other.NetCDF"


def test_smoke_checks_what_the_install_registered(
    host: Host, registry_entries: list[dict[str, str]]
) -> None:
    command_key = "Software\\Classes\\TinyH5.HDF5File\\shell\\open\\command"
    broken = [
        {**entry, "ValueData": entry["ValueData"].replace('"%1"', '"%2"')}
        if entry["Subkey"] == command_key
        else entry
        for entry in registry_entries
        if entry["Subkey"] != "Software\\Classes\\.nc4\\OpenWithProgids" or "ValueName" not in entry
    ]
    with pytest.raises(meta.ShipError) as caught:
        _smoke(host, FakeInno(host.reg, broken))
    message = str(caught.value)
    assert f"install: {command_key} is" in message
    assert "Software\\Classes\\.nc4\\OpenWithProgids has no TinyH5.DataFile value" in message


def test_smoke_reports_a_default_taken_for_an_open_with_type(
    host: Host, registry_entries: list[dict[str, str]]
) -> None:
    claims_nc = [
        *registry_entries,
        {
            "Root": "HKA",
            "Subkey": "Software\\Classes\\.nc",
            "ValueType": "string",
            "ValueName": "",
            "ValueData": "TinyH5.DataFile",
            "Tasks": "associate",
        },
    ]
    with pytest.raises(meta.ShipError) as caught:
        _smoke(host, FakeInno(host.reg, claims_nc))
    expected = "Software\\Classes\\.nc default changed from None to 'TinyH5.DataFile'"
    assert expected in str(caught.value)


def test_smoke_failures_still_uninstall(
    tmp_path: Path,
    host: Host,
    registry_entries: list[dict[str, str]],
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake = FakeInno(host.reg, registry_entries, selftest_code=1, selftest_writes_into_install=True)
    with pytest.raises(meta.ShipError) as caught:
        _smoke(host, fake)
    assert not (tmp_path / "runner temp" / "TinyH5 Prüfung").exists()
    message = str(caught.value)
    assert "self-test (offscreen) exited with 1: plot (no frame)" in message
    assert "the app wrote into its install folder: __pycache__/x.pyc" in message
    assert "ERROR plot failed" in capsys.readouterr().out
    assert isinstance(fake.calls[-1][0], str)
    assert "unins000.exe" in fake.calls[-1][0]


def test_smoke_timeout_kills_the_app_then_uninstalls(
    host: Host, registry_entries: list[dict[str, str]]
) -> None:
    fake = FakeInno(host.reg, registry_entries, selftest_times_out=True)
    with pytest.raises(meta.ShipError, match="did not finish within 240 s"):
        _smoke(host, fake)
    commands = [a for a, _k in fake.calls]
    kill = ["taskkill", "/F", "/T", "/IM", "TinyH5.exe"]
    assert kill in commands
    assert commands.index(kill) == len(commands) - 2  # right before the uninstaller


def test_smoke_waits_for_the_uninstaller_at_most_60_s(
    host: Host, registry_entries: list[dict[str, str]]
) -> None:
    fake = FakeInno(host.reg, registry_entries, uninstall_leaves_folder=True)
    clock = FakeClock()
    with pytest.raises(meta.ShipError, match="still exists 60 s after the uninstaller"):
        _smoke(host, fake, clock=clock)
    assert clock.now >= 60.0
    assert clock.sleeps == 120


def test_smoke_install_failure_shows_the_log(
    host: Host, registry_entries: list[dict[str, str]]
) -> None:
    fake = FakeInno(host.reg, registry_entries, install_code=5)
    with pytest.raises(meta.ShipError) as caught:
        _smoke(host, fake)
    assert "the installer exited with 5" in str(caught.value)
    assert "Installation process succeeded." in str(caught.value)
    # The half-finished install is uninstalled again; the self-test never ran.
    assert len(fake.calls) == 2
    assert "unins000.exe" in fake.calls[1][0]
    assert not Path(host.environ["RUNNER_TEMP"], "TinyH5 Prüfung").exists()


def test_smoke_refuses_an_existing_install(
    tmp_path: Path, host: Host, registry_entries: list[dict[str, str]]
) -> None:
    reg = host.reg
    reg.set(reg.HKEY_CURRENT_USER, "Software\\Classes\\TinyH5.HDF5File", "", "HDF5 file")
    fake = FakeInno(reg, registry_entries)
    with pytest.raises(meta.ShipError, match="already registered for this user"):
        _smoke(host, fake)
    (tmp_path / "Program Files" / "TinyH5 Prüfung").mkdir(parents=True)
    with pytest.raises(meta.ShipError, match="already exists"):
        _smoke(host, fake, all_users=True)
    assert fake.calls == []


@pytest.mark.parametrize("obj", ["C:/Program Files/Git/filters/zstd", "filters/zstd"])
def test_smoke_refuses_an_object_path_rewritten_by_msys(host: Host, obj: str) -> None:
    with pytest.raises(meta.ShipError, match="object path"):
        _smoke(host, _fail_runner, obj=obj)


@pytest.mark.skipif(os.name == "nt", reason="winreg exists on Windows")
def test_smoke_needs_winreg(host: Host) -> None:
    with pytest.raises(meta.ShipError, match="runs on Windows only"):
        windows.smoke(
            TARGET,
            host.setup,
            host.fixture,
            FIXTURE_OBJECT,
            host.out,
            host.work,
            run=_fail_runner,
            environ=host.environ,
        )


def test_install_and_uninstall_command_lines() -> None:
    setup = Path("D:/a/_temp/TinyH5-0.1.0-windows-x64-setup.exe")
    folder = Path("C:/Program Files/TinyH5 Prüfung")
    log = Path("D:/a/out/install.log")
    assert windows.install_command(setup, folder, log, all_users=False) == (
        f'"{setup}" /VERYSILENT /SUPPRESSMSGBOXES /NORESTART /CURRENTUSER /TASKS=associate '
        f'/DIR="{folder}" /LOG="{log}"'
    )
    assert windows.install_command(setup, folder, log, all_users=True) == (
        f'"{setup}" /VERYSILENT /SUPPRESSMSGBOXES /NORESTART /ALLUSERS /TASKS=associate '
        f'/DIR="{folder}" /LOG="{log}"'
    )
    assert windows.uninstall_command(folder) == (
        f'"{folder / "unins000.exe"}" /VERYSILENT /SUPPRESSMSGBOXES /NORESTART'
    )


def test_the_script_registers_every_extension_of_the_table(
    registry_entries: list[dict[str, str]],
) -> None:
    """The fake installer's input covers the table the smoke test checks against."""
    open_with = {
        entry["Subkey"].split("\\")[2]: entry["ValueName"]
        for entry in registry_entries
        if entry["Subkey"].endswith("\\OpenWithProgids") and "ValueName" in entry
    }
    expected = {ext: row.progid for row in meta.associations() for ext in row.extensions}
    assert open_with == expected
    assert tuple(expected) == EXTENSIONS


def test_run_bounded_returns_merged_text_output() -> None:
    done = windows.run_bounded(
        [sys.executable, "-c", "import sys; print('out'); print('err', file=sys.stderr)"],
        timeout=60,
    )
    assert done.returncode == 0
    assert sorted(done.stdout.split()) == ["err", "out"]
    with pytest.raises(subprocess.TimeoutExpired):
        windows.run_bounded(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            timeout=0.5,
        )


def test_smoke_reads_windows_environment_names_in_any_case(
    tmp_path: Path, host: Host, registry_entries: list[dict[str, str]]
) -> None:
    """``os.environ`` upper-cases names on Windows: ``PROGRAMW6432`` still names Program Files
    and ``MALLOCLARGECACHE`` or ``_pyi_*`` never reach the installed app."""
    host.environ.pop("ProgramW6432")
    host.environ["PROGRAMW6432"] = str(tmp_path / "Program Files")
    host.environ["MALLOCLARGECACHE"] = "0"
    host.environ["_pyi_parent_process_level"] = "1"
    fake = FakeInno(host.reg, registry_entries)
    _smoke(host, fake, all_users=True)
    assert f'/DIR="{tmp_path / "Program Files" / "TinyH5 Prüfung"}"' in fake.calls[0][0]
    [(_args, kwargs)] = fake.selftests()
    names = {name.upper() for name in kwargs["env"]}
    assert not names & {"MALLOCLARGECACHE", "_PYI_PARENT_PROCESS_LEVEL", "TINYH5_APP_DIR"}
    assert windows.tool_versions(_ctx(tmp_path), {"inno_version": "6.7.1"}) == {
        "Inno Setup": "6.7.1"
    }
    assert windows.resolve_timestamp_url({"windows_timestamp_url": "https://ts.example.test"}) == (
        "https://ts.example.test"
    )
