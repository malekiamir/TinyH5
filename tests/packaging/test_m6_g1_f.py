"""Gate 1 (f): one version source, and the new command-line flags with ``--version`` before Qt.

Milestone 6 contract section 9, gate duties after wave 1, (f):

* ``tinyh5.__version__`` equals ``ship.meta.project_version()`` (and the installed metadata, and
  ``pyproject.toml`` read here with ``tomllib``), in this process, in fresh ``python -I``
  interpreters started outside the repository, and through the ``pyproject.toml`` fallback; the
  value is never stored as a module attribute (rule 79: no assignment).
* No other version literal exists under ``tinyh5/``, ``scripts/`` or ``packaging/``: an
  independent scan of every file (the third-party licence texts and binary files included) for
  the version, its tag form ``v<version>`` and its four-number Windows form.
* The flags of 4.3 parse (``--self-test``, ``--self-test-report PATH``/``=PATH``,
  ``--self-test-shot PATH``/``=PATH``, ``--install-desktop-integration``,
  ``--remove-desktop-integration``) with the exact notices and exit code 2 for the conflict;
  the help lists 4.3's lines verbatim; and ``python -m tinyh5 --version`` still returns before
  Qt (``-X importtime`` shows no PySide6, h5py, NumPy, hdf5plugin or pyqtgraph and no
  ``tinyh5.ui``/``tinyh5.core`` module), within ``test_version_returns_fast_without_qt``'s limit,
  even when the new flags are on the same command line, and with no standard output at all.
"""

from __future__ import annotations

import ast
import importlib.metadata
import os
import re
import subprocess
import sys
import sysconfig
import time
import tomllib
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from ship import meta

import tinyh5
from tests.conftest import CHILD_HOOK_ENV
from tests.timing import limit
from tinyh5.services import cli
from tinyh5.services.cli import CliArgs, OpenRequest, parse_cli

REPO = Path(__file__).resolve().parents[2]
SCRIPTS = REPO / "scripts"
#: Rule 79's folders.
SCANNED = ("tinyh5", "scripts", "packaging")
#: Modules ``--version`` must never load (it returns before Qt and before the core).
HEAVY_TOP = ("PySide6", "shiboken6", "h5py", "numpy", "hdf5plugin", "pyqtgraph")
HEAVY_PREFIXES = ("tinyh5.ui", "tinyh5.core")
#: ``tests/ui/test_app_main.py::test_version_returns_fast_without_qt``'s limit.
VERSION_LIMIT_MS = limit(2000, 10_000)
RUN_TIMEOUT_S = 120

DESKTOP_CONFLICT = "Choose one of --install-desktop-integration and --remove-desktop-integration."
REPORT_NEEDS = "Option --self-test-report needs --self-test; ignored."
SHOT_NEEDS = "Option --self-test-shot needs --self-test; ignored."
ONE_FILE = "The self-test opens one file; the others are ignored."
USAGE = "usage: tinyh5 [-h] [--version] [--self-test] [FILE [/OBJECT]] ..."
#: Contract 4.3, verbatim.
HELP_BLOCK = """\
  --self-test            open FILE (default: the bundled sample) offscreen, read it, start the
                         background worker, plot, exit 0 when everything works
  --self-test-report PATH  write the self-test's JSON report to PATH
  --self-test-shot PATH  save a PNG of the self-test's window to PATH
  --install-desktop-integration  (Linux AppImage) add TinyH5 to this user's applications and
                         file types
  --remove-desktop-integration   undo --install-desktop-integration
"""


def pyproject_version() -> str:
    data = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
    assert data["project"]["name"] == "tinyh5"
    version = data["project"]["version"]
    assert isinstance(version, str)
    return version


# ---------------------------------------------------------------------------------------------
# one version source
# ---------------------------------------------------------------------------------------------
def test_version_equals_ship_meta_project_version() -> None:
    version = meta.project_version()
    assert tinyh5.__version__ == version
    assert meta.project_version(REPO) == version
    assert version == pyproject_version()
    assert importlib.metadata.version("tinyh5") == version
    # the derived forms (4.1) start from the package's value too
    plist = meta.info_plist(tinyh5.__version__)
    assert plist["CFBundleGetInfoString"] == version
    assert plist["CFBundleShortVersionString"] == meta.numeric_version(version)
    assert plist["CFBundleVersion"] == meta.numeric_version(version)


def test_exactly_one_tinyh5_distribution_is_installed() -> None:
    """A second, stale ``tinyh5-*.dist-info`` would make the metadata lookup ambiguous."""
    found = [
        dist
        for dist in importlib.metadata.distributions()
        if (dist.metadata["Name"] or "").lower() == "tinyh5"
    ]
    assert len(found) == 1, [(d.metadata["Name"], d.version) for d in found]
    assert found[0].version == meta.project_version()


def _isolated(code: str, cwd: Path) -> str:
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}
    done = subprocess.run(
        [sys.executable, "-I", "-c", code],
        capture_output=True,
        text=True,
        timeout=RUN_TIMEOUT_S,
        check=False,
        cwd=cwd,
        env=env,
    )
    assert done.returncode == 0, done.stderr
    return done.stdout


def test_fresh_isolated_interpreters_agree(tmp_path: Path) -> None:
    """``python -I`` outside the repository: the package's version, read twice, is the one
    ``ship.meta`` reads (itself stdlib-only: ``tinyh5`` never imported), and it is computed, not
    stored in the module (no ``__version__`` assignment, rule 79)."""
    out = _isolated(
        "import sys, tinyh5\n"
        "before = 'importlib.metadata' in sys.modules\n"
        "first = tinyh5.__version__\n"
        "second = tinyh5.__version__\n"
        "print(first, second, before, '__version__' in vars(tinyh5))\n",
        tmp_path,
    )
    first, second, before, stored = out.split()
    assert first == second == meta.project_version()
    assert before == "False"  # the worker imports tinyh5 and must not pay for the metadata
    assert stored == "False"
    out = _isolated(
        f"import sys\nsys.path.insert(0, {str(SCRIPTS)!r})\n"
        "from ship import meta\n"
        "print(meta.project_version(), 'tinyh5' in sys.modules)\n",
        tmp_path,
    )
    assert out.split() == [meta.project_version(), "False"]


def test_pyproject_version_is_normalized() -> None:
    """``tinyh5.__version__`` comes from the metadata, which holds the PEP 440 normal form, while
    ``ship.meta.project_version`` returns ``pyproject.toml``'s text as written: the two stay equal
    (and the tag check, the plist and the bundle's dist-info agree) only while that text is
    already normalized (``0.2.0-beta.1`` would become ``0.2.0b1`` in the metadata)."""
    version_mod = pytest.importorskip("packaging.version", reason="PyPA packaging is missing")
    raw = meta.project_version()
    assert str(version_mod.Version(raw)) == raw


@pytest.fixture
def fresh_version() -> Iterator[None]:
    tinyh5._version.cache_clear()
    yield
    tinyh5._version.cache_clear()


def test_pyproject_fallback_equals_ship_meta(
    monkeypatch: pytest.MonkeyPatch, fresh_version: None
) -> None:
    """Without metadata (a checkout never installed) the fallback still gives ``ship.meta``'s
    version: the two readers of ``pyproject.toml`` agree."""

    def missing(name: str) -> str:
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(importlib.metadata, "version", missing)
    assert tinyh5.__version__ == meta.project_version()


# ---------------------------------------------------------------------------------------------
# no other version literal
# ---------------------------------------------------------------------------------------------
def _files() -> Iterator[tuple[str, bytes]]:
    for top in SCANNED:
        for path in sorted((REPO / top).rglob("*")):
            if not path.is_file() or path.is_symlink():
                continue
            if any(part in {"__pycache__", ".mypy_cache", ".ruff_cache"} for part in path.parts):
                continue
            yield path.relative_to(REPO).as_posix(), path.read_bytes()


def _literal_patterns(version: str) -> dict[str, re.Pattern[bytes]]:
    major, minor, patch = (int(p) for p in meta.numeric_version(version).split("."))
    dotted = re.escape(version.encode())
    return {
        # the version itself or as a tag (v0.1.0); 10.1.0 and 0.1.0.7 are other numbers
        "version": re.compile(rb"(?<![\w.])v?" + dotted + rb"(?![\w]|\.[1-9])(?!\.0\d)"),
        # the Windows four-number form, dotted ...
        "windows-dotted": re.compile(rb"(?<![\w.])%d\.%d\.%d\.0(?![\w.])" % (major, minor, patch)),
        # ... or as a VSVersionInfo tuple such as filevers=(0, 1, 0, 0)
        "windows-tuple": re.compile(
            rb"\(\s*%d\s*,\s*%d\s*,\s*%d\s*,\s*0\s*\)" % (major, minor, patch)
        ),
    }


def test_no_other_version_literal_exists() -> None:
    """Every file under ``tinyh5/``, ``scripts/`` and ``packaging/``, licence texts and binary
    files included (an embedded ``0.1.0`` in a resource would ship as stale as one in code)."""
    version = meta.project_version()
    patterns = _literal_patterns(version)
    hits: list[str] = []
    scanned = 0
    for rel, data in _files():
        scanned += 1
        for kind, pattern in patterns.items():
            if kind == "windows-tuple" and rel.startswith("tinyh5/"):
                # (0, 1, 0, 0) is also a QRect margin or an RGBA tuple in the UI code; a
                # version resource can only come from scripts/ship or packaging/
                continue
            for match in pattern.finditer(data):
                line = data.count(b"\n", 0, match.start()) + 1
                hits.append(f"{rel}:{line}: {kind} {match.group().decode(errors='replace')}")
    assert scanned > 250, scanned  # the scan saw the trees (313 files at wave 1)
    assert hits == []


def test_no_version_assignment_in_python_sources() -> None:
    """No ``__version__`` binding of any form under rule 79's folders: assignment, annotated or
    augmented assignment, ``globals()[...]``/``vars()[...]`` subscripts,
    ``setattr(..., "__version__", ...)`` or an ``import ... as __version__``."""
    found: list[str] = []
    for rel, data in _files():
        if not rel.endswith(".py"):
            continue
        tree = ast.parse(data, filename=rel)
        for node in ast.walk(tree):
            targets: list[ast.expr] = []
            if isinstance(node, ast.Assign):
                targets = list(node.targets)
            elif isinstance(node, ast.AnnAssign | ast.AugAssign | ast.NamedExpr):
                targets = [node.target]
            elif (
                isinstance(node, ast.Call)
                and getattr(node.func, "id", None) == "setattr"
                and len(node.args) >= 2
                and isinstance(node.args[1], ast.Constant)
                and node.args[1].value == "__version__"
            ):
                found.append(f"{rel}:{node.lineno}: setattr")
            elif isinstance(node, ast.alias) and node.asname == "__version__":
                found.append(f"{rel}: import as __version__")
            for target in targets:
                for sub in ast.walk(target):
                    if isinstance(sub, ast.Name) and sub.id == "__version__":
                        found.append(f"{rel}:{sub.lineno}: assigns __version__")
                    elif isinstance(sub, ast.Attribute) and sub.attr == "__version__":
                        found.append(f"{rel}:{sub.lineno}: assigns .__version__")
                    elif (
                        isinstance(sub, ast.Subscript)
                        and isinstance(sub.slice, ast.Constant)
                        and sub.slice.value == "__version__"
                    ):
                        found.append(f"{rel}:{sub.lineno}: assigns [__version__]")
    assert found == []


# ---------------------------------------------------------------------------------------------
# the new flags parse
# ---------------------------------------------------------------------------------------------
WIN_FIXTURE = r"C:\Users\runneradmin\AppData\Local\Temp\TinyH5 Prüfung\zoo.h5"
WIN_REPORT = r"D:\a\_temp\out dir\selftest-windows-x64.json"

CASES: dict[str, tuple[list[str], CliArgs]] = {
    "self-test alone (the bundled sample)": (["--self-test"], CliArgs((), (), None, True)),
    "the smoke command line (4.6.7)": (
        [
            "--self-test",
            "/Volumes/TinyH5/zoo.h5",
            "/filters/zstd",
            "--self-test-report",
            "/tmp/out/selftest-macos-arm64.json",
            "--self-test-shot",
            "/tmp/out/selftest-macos-arm64.png",
        ],
        CliArgs(
            (OpenRequest("/Volumes/TinyH5/zoo.h5", "/filters/zstd"),),
            (),
            None,
            self_test=True,
            self_test_report="/tmp/out/selftest-macos-arm64.json",
            self_test_shot="/tmp/out/selftest-macos-arm64.png",
        ),
    ),
    "=PATH forms": (
        ["--self-test-report=r.json", "--self-test-shot=s.png", "--self-test"],
        CliArgs((), (), None, True, "r.json", "s.png"),
    ),
    "= inside the path": (
        ["--self-test", "--self-test-report=/tmp/a=b.json"],
        CliArgs((), (), None, True, "/tmp/a=b.json"),
    ),
    "Windows paths with a space and a non-ASCII letter": (
        ["--self-test", WIN_FIXTURE, "/filters/zstd", "--self-test-report", WIN_REPORT],
        CliArgs((OpenRequest(WIN_FIXTURE, "/filters/zstd"),), (), None, True, WIN_REPORT),
    ),
    "flag after the file and object": (
        ["zoo.h5", "/filters/zstd", "--self-test"],
        CliArgs((OpenRequest("zoo.h5", "/filters/zstd"),), (), None, True),
    ),
    "FILE::/OBJECT with the self-test": (
        ["--self-test", "zoo.h5::/filters/zstd"],
        CliArgs((OpenRequest("zoo.h5", "/filters/zstd"),), (), None, True),
    ),
    "a report path that looks like an object path": (
        ["--self-test", "zoo.h5", "--self-test-report", "/r.json"],
        CliArgs((OpenRequest("zoo.h5", None),), (), None, True, "/r.json"),
    ),
    "report and shot without --self-test": (
        ["--self-test-report", "r.json", "a.h5", "--self-test-shot=s.png"],
        CliArgs((OpenRequest("a.h5", None),), (REPORT_NEEDS, SHOT_NEEDS), None),
    ),
    "shot without --self-test": (
        ["a.h5", "--self-test-shot", "s.png"],
        CliArgs((OpenRequest("a.h5", None),), (SHOT_NEEDS,), None),
    ),
    "two files with the self-test": (
        ["--self-test", "a.h5", "/x", "b.h5", "/y"],
        CliArgs((OpenRequest("a.h5", "/x"),), (ONE_FILE,), None, True),
    ),
    "install": (
        ["--install-desktop-integration"],
        CliArgs((), (), None, desktop_integration="install"),
    ),
    "remove": (
        ["--remove-desktop-integration"],
        CliArgs((), (), None, desktop_integration="remove"),
    ),
    "install twice is still install": (
        ["--install-desktop-integration", "--install-desktop-integration"],
        CliArgs((), (), None, desktop_integration="install"),
    ),
    "after -- every flag is a file name": (
        ["--", "--self-test", "--install-desktop-integration", "--self-test-report=x"],
        CliArgs(
            (
                OpenRequest("--self-test", None),
                OpenRequest("--install-desktop-integration", None),
                OpenRequest("--self-test-report=x", None),
            ),
            (),
            None,
        ),
    ),
    "positional pairing is unchanged": (
        ["a.h5", "/g/d", "b.h5", "/data/c.h5", "/x"],
        CliArgs(
            (
                OpenRequest("a.h5", "/g/d"),
                OpenRequest("b.h5", None),
                OpenRequest("/data/c.h5", "/x"),
            ),
            (),
            None,
        ),
    ),
}


@pytest.mark.parametrize("case", list(CASES))
def test_new_flags_parse(case: str, capsys: pytest.CaptureFixture[str]) -> None:
    argv, expected = CASES[case]
    assert parse_cli(argv) == expected
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == ""


def test_the_self_test_constructor_form_of_4_4_still_works() -> None:
    """``selftest`` builds ``CliArgs((OpenRequest(file, obj),), (), None)`` (4.4)."""
    args = CliArgs((OpenRequest("zoo.h5", "/filters/zstd"),), (), None)
    assert args.self_test is False
    assert args.self_test_report is None
    assert args.self_test_shot is None
    assert args.desktop_integration is None
    assert [f.name for f in cli.CliArgs.__dataclass_fields__.values()] == [
        "requests",
        "notices",
        "exit_code",
        "self_test",
        "self_test_report",
        "self_test_shot",
        "desktop_integration",
    ]


@pytest.mark.parametrize(
    "argv",
    [
        ["--install-desktop-integration", "--remove-desktop-integration"],
        ["--remove-desktop-integration", "a.h5", "--install-desktop-integration"],
        ["--self-test", "--install-desktop-integration", "--remove-desktop-integration"],
    ],
)
def test_both_desktop_options_exit_2_with_the_message(
    argv: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    args = parse_cli(argv)
    assert args.exit_code == 2
    assert args.requests == ()
    captured = capsys.readouterr()
    assert DESKTOP_CONFLICT in (captured.out + captured.err).splitlines()


@pytest.mark.parametrize("value", ["", None])
def test_a_missing_path_keeps_the_rest_of_the_line(
    value: str | None, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = ["--self-test", "a.h5", "/x"]
    argv += ["--self-test-report="] if value == "" else ["--self-test-report"]
    args = parse_cli([*argv, "--self-test-shot", "s.png"])
    assert args.self_test
    assert args.self_test_report is None
    assert args.self_test_shot == "s.png"
    assert args.requests == (OpenRequest("a.h5", "/x"),)
    assert len(args.notices) == 1
    assert capsys.readouterr().out == ""


def test_help_lists_the_4_3_lines_verbatim(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    for columns in ("200", "40"):  # a narrow terminal must not rewrap the block
        monkeypatch.setenv("COLUMNS", columns)
        args = parse_cli(["--help", "--self-test"])
        assert args.exit_code == 0
        out = capsys.readouterr().out
        assert out.splitlines()[0] == USAGE, out
        assert HELP_BLOCK in out, out


@pytest.mark.parametrize(
    "argv",
    [
        ["--version"],
        ["--self-test", "--version"],
        ["--version", "--self-test-report", "r.json", "--self-test-shot=s.png"],
        ["--install-desktop-integration", "--version"],
        ["--install-desktop-integration", "--remove-desktop-integration", "--version"],
    ],
)
def test_version_wins_over_the_new_flags(
    argv: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    args = parse_cli(argv)
    assert args.exit_code == 0
    assert capsys.readouterr().out == f"TinyH5 {meta.project_version()}\n"


def test_version_without_stdout(monkeypatch: pytest.MonkeyPatch) -> None:
    """A Windows GUI program has ``sys.stdout is None`` (1.3 #7): nothing printed, no error."""
    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)
    assert parse_cli(["--version"]).exit_code == 0
    conflict = parse_cli(["--install-desktop-integration", "--remove-desktop-integration"])
    assert conflict.exit_code == 2


# ---------------------------------------------------------------------------------------------
# --version returns before Qt (subprocesses)
# ---------------------------------------------------------------------------------------------
def _app_env(tmp_path: Path) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}
    env.pop(CHILD_HOOK_ENV, None)
    env.pop("TINYH5_WATCHDOG", None)
    env["QT_QPA_PLATFORM"] = "offscreen"
    env["TINYH5_APP_DIR"] = str(tmp_path / "app")
    temp = tmp_path / "tmpdir"
    temp.mkdir(exist_ok=True)
    env["TMPDIR"] = env["TEMP"] = env["TMP"] = str(temp)
    return env


def _imported(stderr: str) -> list[str]:
    names = []
    for line in stderr.splitlines():
        if line.startswith("import time:") and line.count("|") == 2:
            if "imported package" in line:  # the header line
                continue
            names.append(line.rsplit("|", 1)[1].strip())
    return names


def _run_app(
    args: list[str], tmp_path: Path, command: list[str] | None = None
) -> tuple[subprocess.CompletedProcess[str], float]:
    env = _app_env(tmp_path)
    env["PYTHONPROFILEIMPORTTIME"] = "1"  # -X importtime, also for the console script
    start = time.perf_counter()
    done = subprocess.run(
        [*(command or [sys.executable, "-m", "tinyh5"]), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=RUN_TIMEOUT_S,
        check=False,
        cwd=tmp_path,
        env=env,
    )
    return done, (time.perf_counter() - start) * 1000


def _assert_before_qt(done: subprocess.CompletedProcess[str], tmp_path: Path) -> None:
    imported = _imported(done.stderr)
    assert "tinyh5" in imported, done.stderr[-2000:]
    heavy = sorted(
        name
        for name in imported
        if name.split(".")[0] in HEAVY_TOP or name.startswith(HEAVY_PREFIXES)
    )
    assert heavy == []
    assert imported.count("tinyh5") == 1  # one process image: nothing re-executed
    assert not (tmp_path / "app").exists()  # no logging setup, no settings, no cache
    assert list((tmp_path / "tmpdir").iterdir()) == []  # no tinyh5-selftest-* folder
    leftovers = [
        line
        for line in done.stderr.splitlines()
        if line.strip() and not line.startswith("import time:")
    ]
    assert leftovers == []  # no warning, log line or traceback


def test_version_returns_before_qt_and_fast(
    tmp_path: Path, record_property: Callable[[str, object], None]
) -> None:
    times: list[float] = []
    for _ in range(3):
        done, elapsed_ms = _run_app(["--version"], tmp_path)
        assert done.returncode == 0, done.stderr[-2000:]
        assert done.stdout == f"TinyH5 {meta.project_version()}\n"
        _assert_before_qt(done, tmp_path)
        times.append(elapsed_ms)
    record_property("version_ms", ",".join(f"{t:.1f}" for t in times))
    assert max(times) < VERSION_LIMIT_MS, times


@pytest.mark.parametrize(
    "argv",
    [
        ["--self-test", "--version"],
        ["--self-test", "zoo.h5", "/x", "--self-test-report", "r.json", "--version"],
        ["--version", "--self-test-shot=s.png", "--self-test"],
        ["--install-desktop-integration", "--version"],
        ["--version", "--remove-desktop-integration"],
        ["--install-desktop-integration", "--remove-desktop-integration", "--version"],
    ],
)
def test_version_with_new_flags_still_returns_before_qt(tmp_path: Path, argv: list[str]) -> None:
    done, elapsed_ms = _run_app(argv, tmp_path)
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout == f"TinyH5 {meta.project_version()}\n"
    _assert_before_qt(done, tmp_path)
    assert not (tmp_path / "r.json").exists()
    assert not (tmp_path / "s.png").exists()
    assert elapsed_ms < VERSION_LIMIT_MS


def test_console_script_version_returns_before_qt(tmp_path: Path) -> None:
    """The ``tinyh5`` console script (``[project.scripts]``) takes the same early return."""
    scripts = Path(sysconfig.get_paths()["scripts"])
    found = [p for p in (scripts / "tinyh5", scripts / "tinyh5.exe") if p.is_file()]
    if not found:
        pytest.skip(f"no tinyh5 console script in {scripts}")
    done, elapsed_ms = _run_app(["--self-test", "--version"], tmp_path, [str(found[0])])
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout == f"TinyH5 {meta.project_version()}\n"
    _assert_before_qt(done, tmp_path)
    assert elapsed_ms < VERSION_LIMIT_MS


def test_help_with_new_flags_returns_before_qt(tmp_path: Path) -> None:
    done, _elapsed = _run_app(["--self-test", "--help"], tmp_path)
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.splitlines()[0] == USAGE
    assert HELP_BLOCK in done.stdout
    _assert_before_qt(done, tmp_path)


def test_desktop_conflict_exits_2_before_qt(tmp_path: Path) -> None:
    done, _elapsed = _run_app(
        ["--install-desktop-integration", "--remove-desktop-integration"], tmp_path
    )
    assert done.returncode == 2, done.stdout + done.stderr[-2000:]
    assert done.stdout == ""
    message = [line for line in done.stderr.splitlines() if not line.startswith("import time:")]
    assert message == [DESKTOP_CONFLICT]
    imported = _imported(done.stderr)
    assert not [n for n in imported if n.split(".")[0] in HEAVY_TOP or n.startswith(HEAVY_PREFIXES)]
    assert not (tmp_path / "app").exists()


@pytest.mark.skipif(sys.platform == "win32", reason="closes the child's fd 1 with a POSIX shell")
def test_version_with_no_stdout_exits_0_silently(tmp_path: Path) -> None:
    """The Windows GUI case (no console, ``sys.stdout is None``) on POSIX: fd 1 closed."""
    done = subprocess.run(
        ["/bin/sh", "-c", 'exec "$@" >&-', "sh", sys.executable, "-m", "tinyh5", "--version"],
        capture_output=True,
        text=True,
        timeout=RUN_TIMEOUT_S,
        check=False,
        cwd=tmp_path,
        env=_app_env(tmp_path),
    )
    assert done.returncode == 0, done.stderr
    assert done.stderr == ""
    assert not (tmp_path / "app").exists()
