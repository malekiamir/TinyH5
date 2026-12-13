"""Command line parsing before Qt is imported (contract 4.13, 8.1) [S17].

Milestone 6 (contract 4.3, 8.2): ``--self-test`` with ``--self-test-report``/``--self-test-shot``
(``PATH`` and ``=PATH``), their notices, one file for the self-test, the two desktop-integration
options and their conflict (exit code 2), positional pairing unchanged, and ``--version``
printing the installed metadata's version."""

from __future__ import annotations

import importlib.metadata
import json
import os
import subprocess
import sys

import pytest

import tinyh5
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
    assert out.startswith("usage: tinyh5 [-h] [--version] [--self-test] [FILE [/OBJECT]] ...")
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


# ------------------------------------------------------------------- Milestone 6 (4.3)
HELP_LINES = """\
  --self-test            open FILE (default: the bundled sample) offscreen, read it, start the
                         background worker, plot, exit 0 when everything works
  --self-test-report PATH  write the self-test's JSON report to PATH
  --self-test-shot PATH  save a PNG of the self-test's window to PATH
  --install-desktop-integration  (Linux AppImage) add TinyH5 to this user's applications and
                         file types
  --remove-desktop-integration   undo --install-desktop-integration
"""
NEEDS_REPORT = "Option --self-test-report needs --self-test; ignored."
NEEDS_SHOT = "Option --self-test-shot needs --self-test; ignored."
ONE_FILE = "The self-test opens one file; the others are ignored."
CONFLICT = "Choose one of --install-desktop-integration and --remove-desktop-integration."


def test_help_lists_the_milestone_6_options(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    for columns in ("40", "200"):  # the block is written as is, whatever the terminal width
        monkeypatch.setenv("COLUMNS", columns)
        assert parse_cli(["--help"]).exit_code == 0
        out = capsys.readouterr().out
        assert HELP_LINES in out
        assert "\n  -h, --help             show this help and exit\n" in out
        assert "\n  --version              show the version and exit\n" in out
        assert out.count("--self-test ") >= 1


def test_new_fields_default_to_off() -> None:
    result = parse_cli(["a.h5"])
    assert result == CliArgs((req("a.h5"),), (), None)
    assert (result.self_test, result.self_test_report, result.self_test_shot) == (False, None, None)
    assert result.desktop_integration is None


@pytest.mark.parametrize(
    "argv",
    [
        ["--self-test", "--self-test-report", "r.json", "--self-test-shot", "s.png"],
        ["--self-test", "--self-test-report=r.json", "--self-test-shot=s.png"],
        ["--self-test-shot=s.png", "--self-test-report", "r.json", "--self-test"],
        ["--self-test-report", "r.json", "--self-test", "--self-test-shot", "s.png", "--"],
    ],
)
def test_self_test_with_its_report_and_shot(argv: list[str]) -> None:
    result = parse_cli(argv)
    assert result == CliArgs(
        (), (), None, self_test=True, self_test_report="r.json", self_test_shot="s.png"
    )


def test_self_test_paths_keep_spaces_and_non_ascii_letters() -> None:
    report = "C:\\Users\\Jörg\\TinyH5 Prüfung\\selftest report.json"
    shot = "/tmp/Apps Ü/shot=1.png"  # "=" inside the path stays part of it
    result = parse_cli(["--self-test", f"--self-test-report={report}", "--self-test-shot", shot])
    assert (result.self_test_report, result.self_test_shot) == (report, shot)
    assert result.notices == ()


@pytest.mark.parametrize(
    ("argv", "requests"),
    [
        (["--self-test"], ()),
        (["--self-test", "zoo.h5", "/filters/zstd"], (req("zoo.h5", "/filters/zstd"),)),
        (["zoo.h5", "--self-test", "/filters/zstd"], (req("zoo.h5", "/filters/zstd"),)),
        (["--self-test", "zoo.h5::/filters/zstd"], (req("zoo.h5", "/filters/zstd"),)),
        (["--self-test", "--", "-odd.h5", "/x"], (req("-odd.h5", "/x"),)),
        (["--self-test", "données é 数据.h5"], (req("données é 数据.h5"),)),
    ],
)
def test_self_test_positional_rules_are_unchanged(
    argv: list[str], requests: tuple[OpenRequest, ...]
) -> None:
    result = parse_cli(argv)
    assert result == CliArgs(requests, (), None, self_test=True)


def test_self_test_opens_the_first_file_only() -> None:
    result = parse_cli(["--self-test", "a.h5", "/x", "b.h5", "c.h5::/y"])
    assert result.requests == (req("a.h5", "/x"),)
    assert result.notices == (ONE_FILE,)
    assert result.self_test is True
    # without the self-test every file is opened, as before
    assert parse_cli(["a.h5", "/x", "b.h5"]).requests == (req("a.h5", "/x"), req("b.h5"))


@pytest.mark.parametrize(
    ("argv", "notices"),
    [
        (["--self-test-report", "r.json"], (NEEDS_REPORT,)),
        (["--self-test-shot=s.png", "a.h5"], (NEEDS_SHOT,)),
        (["--self-test-shot", "s.png", "--self-test-report=r.json"], (NEEDS_REPORT, NEEDS_SHOT)),
    ],
)
def test_report_and_shot_need_the_self_test(argv: list[str], notices: tuple[str, ...]) -> None:
    result = parse_cli(argv)
    assert result.notices == notices
    assert (result.self_test, result.self_test_report, result.self_test_shot) == (False, None, None)
    assert result.exit_code is None
    assert result.requests == ((req("a.h5"),) if "a.h5" in argv else ())


@pytest.mark.parametrize(
    ("argv", "requests", "notices"),
    [
        (
            ["--self-test", "--self-test-report"],
            (),
            ("Command line: argument --self-test-report: expected one argument",),
        ),
        (
            ["--self-test", "--self-test-shot", "--self-test-report", "r.json", "a.h5"],
            (req("a.h5"),),
            ("Command line: argument --self-test-shot: expected one argument",),
        ),
        (
            ["--self-test", "--self-test-report=", "a.h5"],
            (req("a.h5"),),
            ("Command line: argument --self-test-report: expected one argument",),
        ),
        (
            ["--self-test", "--self-test-shot", "-x.png", "a.h5"],
            (req("a.h5"),),
            (
                "Command line: argument --self-test-shot: expected one argument",
                "Unknown option ignored: -x.png",
            ),
        ),
    ],
)
def test_a_missing_path_is_a_notice_and_the_rest_still_counts(
    argv: list[str], requests: tuple[OpenRequest, ...], notices: tuple[str, ...]
) -> None:
    result = parse_cli(argv)
    assert result.notices == notices
    assert result.requests == requests
    assert result.self_test is True
    assert result.exit_code is None


@pytest.mark.parametrize(
    "flag",
    ["--self-test", "--install-desktop-integration", "--remove-desktop-integration"],
)
def test_switches_with_a_value_are_notices(flag: str) -> None:
    result = parse_cli([f"{flag}=yes", "a.h5"])
    assert result == CliArgs(
        (req("a.h5"),), (f"Option {flag} takes no value; ignored: {flag}=yes",), None
    )


@pytest.mark.parametrize(
    ("argv", "action"),
    [
        (["--install-desktop-integration"], "install"),
        (["--remove-desktop-integration"], "remove"),
        (["--install-desktop-integration", "--install-desktop-integration"], "install"),
        (["a.h5", "--remove-desktop-integration"], "remove"),
    ],
)
def test_desktop_integration(argv: list[str], action: str) -> None:
    result = parse_cli(argv)
    assert result.desktop_integration == action
    assert result.exit_code is None
    assert result.notices == ()


@pytest.mark.parametrize(
    "argv",
    [
        ["--install-desktop-integration", "--remove-desktop-integration"],
        ["--remove-desktop-integration", "a.h5", "--self-test", "--install-desktop-integration"],
    ],
)
def test_both_desktop_integration_options_exit_2(
    capsys: pytest.CaptureFixture[str], argv: list[str]
) -> None:
    result = parse_cli(argv)
    assert result.exit_code == 2
    assert result.requests == ()
    assert result.desktop_integration is None
    out, err = capsys.readouterr()
    assert err == CONFLICT + "\n"
    assert out == ""


def test_the_conflict_without_stderr(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "stderr", None)  # Windows GUI program: no streams
    result = parse_cli(["--install-desktop-integration", "--remove-desktop-integration"])
    assert result.exit_code == 2


def test_help_and_version_win_over_the_new_options(capsys: pytest.CaptureFixture[str]) -> None:
    assert parse_cli(["--self-test", "--version"]) == CliArgs((), (), 0)
    assert capsys.readouterr().out == f"TinyH5 {tinyh5.__version__}\n"
    both = ["--install-desktop-integration", "--remove-desktop-integration", "-h"]
    assert parse_cli(both).exit_code == 0


def test_new_options_after_double_dash_are_files() -> None:
    result = parse_cli(["--", "--self-test", "--install-desktop-integration"])
    assert result.requests == (req("--self-test"), req("--install-desktop-integration"))
    assert (result.self_test, result.desktop_integration) == (False, None)


def test_abbreviated_new_options_are_unknown() -> None:
    result = parse_cli(["--self", "--install-desktop", "a.h5"])
    assert result.notices == (
        "Unknown option ignored: --self",
        "Unknown option ignored: --install-desktop",
    )
    assert (result.self_test, result.desktop_integration) == (False, None)


def test_version_prints_the_installed_metadata_version(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """M6 4.1: ``--version`` prints ``tinyh5.__version__``, the installed metadata's."""
    assert parse_cli(["--version"]).exit_code == 0
    assert capsys.readouterr().out == f"TinyH5 {importlib.metadata.version('tinyh5')}\n"
