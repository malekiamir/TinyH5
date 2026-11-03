"""Command line parsing before Qt is imported (contract 4.13, 8.1) [S17]."""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

from tinyh5 import __version__
from tinyh5.services.cli import CliArgs, OpenRequest, parse_cli


def req(path: str, obj: str | None = None) -> OpenRequest:
    return OpenRequest(path, obj)


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        ([], ()),
        (["data.h5"], (req("data.h5"),)),
        (["data.h5", "/group/dataset"], (req("data.h5", "/group/dataset"),)),
        (["a.h5", "b.h5"], (req("a.h5"), req("b.h5"))),
        (
            ["a.h5", "/x", "b.h5", "/y", "c.h5"],
            (req("a.h5", "/x"), req("b.h5", "/y"), req("c.h5")),
        ),
        (["a.h5::/g/d"], (req("a.h5", "/g/d"),)),
        (["a.h5::/g", "b.h5"], (req("a.h5", "/g"), req("b.h5"))),
        (["a.h5::"], (req("a.h5"),)),
        (["C:\\data\\run 1.h5::/images/stack"], (req("C:\\data\\run 1.h5", "/images/stack"),)),
        (["weird::name.h5"], (req("weird::name.h5"),)),  # no "/" after "::": a file name
        (["/abs/a.h5", "/abs/b.h5"], (req("/abs/a.h5"), req("/abs/b.h5"))),
        (["/abs/a.h5", "/abs/b.H5", "/grp"], (req("/abs/a.h5"), req("/abs/b.H5", "/grp"))),
        (["/abs/a.h5", "/grp", "/other"], (req("/abs/a.h5", "/grp"), req("/other"))),
        (["/x"], (req("/x"),)),  # nothing before it: a file
        (["a.h5", "//server/share/b.h5"], (req("a.h5"), req("//server/share/b.h5"))),
        (["a.h5", "/"], (req("a.h5", "/"),)),
        (["a.h5::/g", "/h"], (req("a.h5", "/g"), req("/h"))),
        (["données é 数据.h5", "/grüße"], (req("données é 数据.h5", "/grüße"),)),
        (["missing/never.h5"], (req("missing/never.h5"),)),  # kept; the open fails inline
    ],
)
def test_requests(argv: list[str], expected: tuple[OpenRequest, ...]) -> None:
    result = parse_cli(argv)
    assert result == CliArgs(expected, (), None)


def test_unknown_options_become_notices() -> None:
    result = parse_cli(["-q", "a.h5", "--fancy=1", "/obj", "-x.h5", "-"])
    assert result.requests == (req("a.h5", "/obj"),)
    assert result.notices == (
        "Unknown option ignored: -q",
        "Unknown option ignored: --fancy=1",
        "Unknown option ignored: -x.h5",
        "Unknown option ignored: -",
    )
    assert result.exit_code is None


def test_double_dash_ends_options() -> None:
    result = parse_cli(["a.h5", "--", "-x.h5", "/obj", "--version", "--"])
    assert result == CliArgs(
        (req("a.h5"), req("-x.h5", "/obj"), req("--version"), req("--")), (), None
    )


def test_empty_arguments_are_noticed() -> None:
    result = parse_cli(["", "a.h5", "--", ""])
    assert result.requests == (req("a.h5"),)
    assert result.notices == ("Empty argument ignored.", "Empty argument ignored.")


def test_flag_with_a_value_is_a_notice_not_a_failure() -> None:
    result = parse_cli(["--version=3", "a.h5"])
    assert result.requests == (req("a.h5"),)
    assert result.exit_code is None
    assert result.notices == ("Option --version takes no value; ignored: --version=3",)


def test_abbreviations_are_not_options() -> None:
    result = parse_cli(["--vers", "a.h5"])
    assert result.exit_code is None
    assert result.notices == ("Unknown option ignored: --vers",)


def test_version(capsys: pytest.CaptureFixture[str]) -> None:
    result = parse_cli(["a.h5", "--version"])
    assert result == CliArgs((), (), 0)
    assert capsys.readouterr().out == f"TinyH5 {__version__}\n"


@pytest.mark.parametrize("flag", ["-h", "--help"])
def test_help(capsys: pytest.CaptureFixture[str], flag: str) -> None:
    result = parse_cli([flag, "--version"])
    assert result == CliArgs((), (), 0)
    out = capsys.readouterr().out
    assert out.startswith("usage: tinyh5 [-h] [--version] [FILE [/OBJECT]] ...")
    assert "FILE::/OBJECT" in out
    assert "--version" in out
    assert "Settings" not in out


def test_no_stdout(monkeypatch: pytest.MonkeyPatch) -> None:
    # pythonw / GUI launchers: sys.stdout is None; printing must not fail.
    monkeypatch.setattr(sys, "stdout", None)
    assert parse_cli(["--version"]).exit_code == 0
    assert parse_cli(["--help"]).exit_code == 0


def test_argv_may_be_a_tuple() -> None:
    assert parse_cli(("a.h5", "/g")).requests == (req("a.h5", "/g"),)


def test_version_without_qt_or_h5py_in_a_subprocess() -> None:
    """``--version`` answers before Qt (and h5py) is imported [S16b]."""
    code = (
        "import json, sys\n"
        "from tinyh5.services.cli import parse_cli\n"
        "result = parse_cli(['--version'])\n"
        "print(json.dumps({'exit': result.exit_code,"
        " 'qt': sorted(m for m in sys.modules if m.startswith('PySide6')),"
        " 'h5py': 'h5py' in sys.modules}))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
        env={**os.environ, "PYTHONUTF8": "1"},
    )
    assert proc.returncode == 0, proc.stderr
    lines = proc.stdout.splitlines()
    assert lines[0] == f"TinyH5 {__version__}"
    report = json.loads(lines[1])
    assert report == {"exit": 0, "qt": [], "h5py": False}
