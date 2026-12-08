"""Gate 2 (a) of Milestone 6: the self-test from source against the smoke tool's report check.

Contract section 9, gate duties after wave 2, (a): the self-test from source on zoo.h5
``/filters/zstd`` and on the bundled sample exits 0 and its report passes
``ship.smoke.check_report(..., expect_frozen=False)`` (``external_env_ok`` true, a Qt-free
worker), run three times each. This file joins W2-A's self-test (``tinyh5/selftest.py``,
``tinyh5/app.py``) with W2-B's smoke tool (``scripts/ship/smoke.py``) the way CI joins them, and
then tries to break the join:

* the six required runs, each checked by ``check_report`` (with the contract's arguments and with
  the stricter ones CI uses: version, Qt platform, no re-exec, Linux's offscreen plugin), by the
  5.2 console lines against the report, by the phase times against their limits, by the
  libraries' real versions, and by the worker's process being gone after the exit;
* the smoke tool's copies of the phase names and schema equal the self-test's own;
* ``check_report`` is not vacuous on a real report: every 4.6.9 problem, applied to a real
  report, is reported, and the release report (``summarize``, also through the stdlib-only CLI
  under a bare interpreter) renders the real reports with all ten phase times;
* hostile surroundings: test hooks and an empty ``QT_QPA_PLATFORM`` inherited from a CI step, a
  stale ``TINYH5_SELFTEST_TMP`` pointing at somebody else's folder, a user's own app folder named
  like a self-test folder, relative paths from another working folder with a space and Ü, two
  self-tests at once;
* (slow) every filtered dataset of zoo.h5, not only zstd, through the worker and the I/O thread.

All runs are subprocesses with ``MallocLargeCache=0`` (13 L-2), offscreen, each within the 4.4 /
8.2 limit of ``limit(60 s, 180 s)``; their wall times go to the JUnit properties.
"""

from __future__ import annotations

import copy
import json
import os
import platform
import re
import shutil
import struct
import subprocess
import sys
import time
from collections.abc import Callable, Mapping
from importlib import metadata
from pathlib import Path
from typing import Any

import pytest

import tinyh5.app as app_module
from tests.conftest import CHILD_HOOK_ENV, REEXEC_GUARD_ENV, FixtureStore
from tests.packaging.conftest import host_target
from tests.timing import limit
from tinyh5 import selftest
from tinyh5.services.paths import APP_DIR_ENV
from tinyh5.services.sample import SampleFile

pytestmark = pytest.mark.gui

REPO = Path(__file__).resolve().parents[2]
SCRIPTS = REPO / "scripts"
RUN_TIMEOUT_S = 240
_HOST = host_target()
ZOO_OBJECT = "/filters/zstd"
#: The variables a test session or a CI step may hold that a user's self-test never has.
_TEST_ONLY_ENV = (
    APP_DIR_ENV,
    app_module.SELFTEST_TMP_ENV,
    "QT_QPA_PLATFORM",
    "TINYH5_WATCHDOG",
    CHILD_HOOK_ENV,
    REEXEC_GUARD_ENV,
    app_module.QUIT_AFTER_ENV,
    app_module.EXPECT_FILES_ENV,
)

if _HOST is None:  # pragma: no cover - only on an OS TinyH5 does not ship for
    pytest.skip(f"no release target for {sys.platform}", allow_module_level=True)
TARGET: str = _HOST


def _ship() -> tuple[Any, Any]:
    """``ship.meta`` and ``ship.smoke`` (``tests/packaging/conftest.py`` put ``scripts/`` on
    ``sys.path``)."""
    from ship import meta, smoke

    return meta, smoke


# =============================================================================================
# running the self-test
# =============================================================================================
def _env(temp: Path, extra: Mapping[str, str | None] | None = None) -> dict[str, str]:
    """A user's environment with the allocator policy set (13 L-2) and ``temp`` as the
    temporary folder; ``extra`` adds (or, with ``None``, removes) variables."""
    env = dict(os.environ)
    for name in _TEST_ONLY_ENV:
        env.pop(name, None)
    env["MallocLargeCache"] = "0"
    temp.mkdir(parents=True, exist_ok=True)
    for name in ("TMPDIR", "TEMP", "TMP"):
        env[name] = str(temp)
    for name, value in (extra or {}).items():
        if value is None:
            env.pop(name, None)
        else:
            env[name] = value
    return env


def _start(
    args: list[str], env: dict[str, str], cwd: Path = REPO
) -> tuple[subprocess.Popen[str], float]:
    proc = subprocess.Popen(
        [sys.executable, "-m", "tinyh5", "--self-test", *args],
        env=env,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    return proc, time.perf_counter()


def _finish(
    proc: subprocess.Popen[str], t0: float, report_path: Path
) -> tuple[subprocess.CompletedProcess[str], dict[str, Any], float]:
    try:
        out, err = proc.communicate(timeout=RUN_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        proc.kill()
        out, err = proc.communicate()
        pytest.fail(f"the self-test did not end within {RUN_TIMEOUT_S} s:\n{out}\n{err}")
    wall_ms = (time.perf_counter() - t0) * 1000.0
    done = subprocess.CompletedProcess(proc.args, proc.returncode, out, err)
    assert report_path.is_file(), f"no report at {report_path}:\n{out}\n{err}"
    report: dict[str, Any] = json.loads(report_path.read_text(encoding="utf-8"))
    return done, report, wall_ms


def _self_test(
    temp: Path,
    args: list[str],
    report_path: Path,
    *,
    extra: Mapping[str, str | None] | None = None,
    cwd: Path = REPO,
) -> tuple[subprocess.CompletedProcess[str], dict[str, Any], float]:
    proc, t0 = _start(args, _env(temp, extra), cwd)
    return _finish(proc, t0, report_path)


def _zoo_args(zoo: Path, folder: Path, *, obj: str = ZOO_OBJECT) -> tuple[list[str], Path, Path]:
    report = folder / "selftest.json"
    shot = folder / "selftest.png"
    args = [str(zoo), obj, "--self-test-report", str(report), "--self-test-shot", str(shot)]
    return args, report, shot


def _strict_problems(report: Mapping[str, object]) -> list[str]:
    """``check_report`` as CI calls it for a source run of this machine's target: the version
    of ``pyproject.toml``, offscreen, no re-exec (``MallocLargeCache=0`` was set), and on Linux
    the offscreen plugin among the loaded ones."""
    meta, smoke = _ship()
    plugins = ("libqoffscreen.so",) if TARGET == "linux-x86_64" else ()
    return list(
        smoke.check_report(
            report,
            target=TARGET,
            expect_frozen=False,
            qt_platform="offscreen",
            plugins=plugins,
            version=meta.project_version(),
            expect_reexec=False,
        )
    )


def _contract_problems(report: Mapping[str, object]) -> list[str]:
    """``check_report`` with exactly the arguments the gate duty names."""
    _meta, smoke = _ship()
    return list(smoke.check_report(report, target=TARGET, expect_frozen=False))


def _temp_leftovers(temp: Path) -> list[str]:
    return sorted(
        p.name for p in temp.iterdir() if p.name.startswith((app_module.SELFTEST_TMP_PREFIX,))
    )


def _png_size(path: Path) -> tuple[int, int]:
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n", path
    width, height = struct.unpack(">II", data[16:24])
    return int(width), int(height)


def _gone(pid: int, wait_s: float = 5.0) -> bool:
    """The process ``pid`` no longer exists (POSIX; polled for ``wait_s``)."""
    deadline = time.monotonic() + wait_s
    while True:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        except PermissionError:  # another user's process took the number
            return True
        if time.monotonic() > deadline:
            return False
        time.sleep(0.05)


_LINE = re.compile(r"^(PASS|FAIL) (\w+) ([\d,]+) ms(?:: .*)?$")


def _check_consistent(done: subprocess.CompletedProcess[str], report: Mapping[str, Any]) -> None:
    """The 5.2 console lines agree with the report; phase times obey their limits and add up
    to at most the whole run; versions are this environment's."""
    _meta, smoke = _ship()
    phases = report["phases"]
    names = [p["name"] for p in phases]
    assert names == list(smoke.PHASES) == list(selftest.PHASES), names
    printed: dict[str, int] = {}
    for line in done.stdout.splitlines():
        match = _LINE.match(line)
        if match:
            printed[match.group(2)] = int(match.group(3).replace(",", ""))
    assert list(printed) == names, done.stdout
    for phase in phases:
        assert phase["ok"] is True, phase
        assert abs(printed[phase["name"]] - phase["ms"]) <= 1.0, (phase, done.stdout)
        cap = selftest.PHASE_LIMITS_S.get(phase["name"])
        if cap is not None:
            assert phase["ms"] <= cap * 1000.0, phase
    total = sum(float(p["ms"]) for p in phases)
    assert total <= float(report["elapsed_ms"]) + 1.0, (total, report["elapsed_ms"])
    summary = done.stdout.splitlines()[-1]
    match = re.fullmatch(r"Self-test passed in (\d+\.\d) s\.", summary)
    assert match is not None, done.stdout
    assert abs(float(match.group(1)) - report["elapsed_ms"] / 1000.0) <= 0.5, summary
    import h5py
    import numpy
    from PySide6.QtCore import qVersion

    versions = report["versions"]
    assert versions["python"] == platform.python_version()
    assert versions["numpy"] == numpy.__version__
    assert versions["h5py"] == h5py.version.version
    assert versions["hdf5"] == h5py.version.hdf5_version
    assert versions["hdf5plugin"] == metadata.version("hdf5plugin")
    assert versions["qt"] == qVersion()
    assert versions["pyside6"] == metadata.version("PySide6-Essentials")
    assert versions["pyqtgraph"] == metadata.version("pyqtgraph")
    assert report["platform"] == sys.platform
    assert report["machine"] == platform.machine()
    assert os.path.samefile(report["executable"], sys.executable)


def _check_run(
    done: subprocess.CompletedProcess[str],
    report: dict[str, Any],
    wall_ms: float,
    temp: Path,
    report_path: Path,
) -> None:
    assert done.returncode == 0, done.stdout + done.stderr
    assert "Traceback" not in done.stderr, done.stderr
    assert _contract_problems(report) == [], report
    assert _strict_problems(report) == [], report
    assert report["external_env_ok"] is True
    assert report["worker"]["qt_modules"] == []
    assert report["frozen"] is False
    assert report["reexec"] is False
    assert report["log_tail"] == []
    if TARGET == "linux-x86_64":
        assert "libqoffscreen.so" in report["qt_plugins_loaded"]
    else:
        assert report["qt_plugins_loaded"] == []
    _check_consistent(done, report)
    assert wall_ms <= limit(60_000, 180_000), f"{wall_ms:.0f} ms"
    # nothing left behind: the temporary app folder and the report's temporary file
    assert _temp_leftovers(temp) == []
    assert not Path(str(report_path) + ".tmp").exists()
    pid = report["worker"]["pid"]
    assert isinstance(pid, int)
    assert pid > 0
    assert pid != os.getpid()
    if os.name == "posix":
        assert _gone(pid), f"the worker {pid} still runs after the self-test ended"


# =============================================================================================
# (a) the duty: three runs each, every report passes check_report(expect_frozen=False)
# =============================================================================================
@pytest.mark.parametrize("attempt", [1, 2, 3])
def test_zoo_zstd_self_test_passes_the_smoke_check(
    attempt: int,
    tmp_path: Path,
    fixtures: FixtureStore,
    record_property: Callable[[str, object], None],
) -> None:
    zoo = fixtures.path("zoo", "zoo.h5")
    args, report_path, shot = _zoo_args(zoo, tmp_path / "out Ü")
    temp = tmp_path / "temp"
    done, report, wall_ms = _self_test(temp, args, report_path)
    record_property(f"g2a_zoo_{attempt}_wall_ms", round(wall_ms, 1))
    record_property(f"g2a_zoo_{attempt}_elapsed_ms", report.get("elapsed_ms"))
    _check_run(done, report, wall_ms, temp, report_path)
    assert report["file"] == str(zoo)
    assert report["object"] == ZOO_OBJECT
    by_name = {p["name"]: p for p in report["phases"]}
    assert by_name["filters"]["detail"] == "12 filters"
    assert by_name["read"]["detail"] == "250 rows x 400 columns"
    assert by_name["worker_read"]["detail"].startswith("element (0, 0) = ")
    assert by_name["plot"]["detail"].endswith(f"screenshot {shot}")
    assert _png_size(shot) == (1280, 800)
    assert shot.stat().st_size > 10_000  # a rendered window, not an empty image


@pytest.mark.parametrize("attempt", [1, 2, 3])
def test_bundled_sample_self_test_passes_the_smoke_check(
    attempt: int, tmp_path: Path, record_property: Callable[[str, object], None]
) -> None:
    report_path = tmp_path / "selftest-sample.json"
    temp = tmp_path / "temp"
    done, report, wall_ms = _self_test(temp, ["--self-test-report", str(report_path)], report_path)
    record_property(f"g2a_sample_{attempt}_wall_ms", round(wall_ms, 1))
    record_property(f"g2a_sample_{attempt}_elapsed_ms", report.get("elapsed_ms"))
    _check_run(done, report, wall_ms, temp, report_path)
    sample = SampleFile()
    try:
        assert report["file"] == sample.path()
    finally:
        sample.close()
    assert report["object"] == selftest.SAMPLE_OBJECT == "/signals/temperature"
    by_name = {p["name"]: p for p in report["phases"]}
    assert by_name["worker_read"]["detail"].startswith("element (0,) = ")


def test_the_smoke_tool_copies_the_self_tests_phases_and_schema() -> None:
    """``ship.smoke`` may not import ``tinyh5`` (rule 80), so it keeps copies; they must agree,
    or every CI smoke would fail (or pass) for the wrong reason."""
    _meta, smoke = _ship()
    assert tuple(smoke.PHASES) == tuple(selftest.PHASES)
    assert smoke.REPORT_SCHEMA == selftest.REPORT_SCHEMA == 1
    assert len(set(selftest.PHASES)) == 10
    assert set(selftest.PHASE_LIMITS_S) <= set(selftest.PHASES)
    assert set(selftest.PHASE_NEEDS) <= set(selftest.PHASES)


# =============================================================================================
# check_report is not vacuous on real reports; the release report renders them
# =============================================================================================
@pytest.fixture(scope="module")
def real_reports(
    tmp_path_factory: pytest.TempPathFactory, fixtures: FixtureStore
) -> dict[str, dict[str, Any]]:
    """One passing report of each kind (zoo zstd, the sample), made once for this module."""
    root = tmp_path_factory.mktemp("g2a-real")
    zoo = fixtures.path("zoo", "zoo.h5")
    args, zoo_report, _shot = _zoo_args(zoo, root / "zoo")
    done, report_zoo, _ms = _self_test(root / "temp", args, zoo_report)
    assert done.returncode == 0, done.stdout + done.stderr
    sample_report = root / "sample" / "selftest.json"
    done, report_sample, _ms = _self_test(
        root / "temp", ["--self-test-report", str(sample_report)], sample_report
    )
    assert done.returncode == 0, done.stdout + done.stderr
    return {"zoo": report_zoo, "sample": report_sample}


def _set_phase(report: dict[str, Any], name: str, **values: object) -> None:
    for phase in report["phases"]:
        if phase["name"] == name:
            phase.update(values)


MUTATIONS: list[tuple[str, Callable[[dict[str, Any]], None], str]] = [
    ("schema 2", lambda r: r.update(schema=2), "schema is 2"),
    ("schema missing", lambda r: r.pop("schema"), "schema is None"),
    ("ok false", lambda r: r.update(ok=False), "ok is not true"),
    ("ok 1, not true", lambda r: r.update(ok=1), "ok is not true"),
    (
        "a phase missing",
        lambda r: r.update(phases=[p for p in r["phases"] if p["name"] != "imports"]),
        "phase imports is missing",
    ),
    ("no phases", lambda r: r.update(phases=[]), "no phases"),
    (
        "a phase failed",
        lambda r: _set_phase(r, "worker_read", ok=False, detail="texts differ"),
        "phase worker_read failed: texts differ",
    ),
    (
        "a phase ok as a string",
        lambda r: _set_phase(r, "plot", ok="true"),
        "phase plot failed",
    ),
    ("frozen true", lambda r: r.update(frozen=True), "frozen is True, expected False"),
    ("frozen missing", lambda r: r.pop("frozen"), "frozen is None"),
    (
        "Qt in the worker",
        lambda r: r["worker"].update(qt_modules=["PySide6", "PySide6.QtCore"]),
        "the worker loaded Qt modules: PySide6, PySide6.QtCore",
    ),
    ("no worker", lambda r: r.pop("worker"), "no list of the worker's Qt modules"),
    ("another version", lambda r: r.update(version="9.9.9"), "version is '9.9.9'"),
    ("another Qt platform", lambda r: r.update(qt_platform="cocoa"), "qt_platform is 'cocoa'"),
    ("external_env_ok false", lambda r: r.update(external_env_ok=False), "external_env_ok"),
    ("external_env_ok missing", lambda r: r.pop("external_env_ok"), "external_env_ok"),
    ("external_env_ok a string", lambda r: r.update(external_env_ok="true"), "external_env_ok"),
    ("exit code 1", lambda r: r.update(exit_code=1), "exited with 1"),
    ("smoke error", lambda r: r.update(error="it timed out"), "smoke: it timed out"),
]


@pytest.mark.parametrize("subject", ["zoo", "sample"])
@pytest.mark.parametrize(("label", "mutate", "expected"), MUTATIONS, ids=[m[0] for m in MUTATIONS])
def test_check_report_flags_each_problem_on_a_real_report(
    real_reports: dict[str, dict[str, Any]],
    subject: str,
    label: str,
    mutate: Callable[[dict[str, Any]], None],
    expected: str,
) -> None:
    report = copy.deepcopy(real_reports[subject])
    assert _contract_problems(report) == []
    assert _strict_problems(report) == []
    mutate(report)
    problems = _contract_problems(report)
    assert any(expected in problem for problem in problems), (label, problems)


@pytest.mark.parametrize("subject", ["zoo", "sample"])
def test_check_report_flags_target_specific_problems_on_a_real_report(
    real_reports: dict[str, dict[str, Any]], subject: str
) -> None:
    _meta, smoke = _ship()
    report = copy.deepcopy(real_reports[subject])
    # the allocator policy matters on the macOS targets only
    report["malloc_large_cache"] = None
    assert any(
        "malloc_large_cache" in p
        for p in smoke.check_report(report, target="macos-arm64", expect_frozen=False)
    )
    assert not any(
        "malloc_large_cache" in p
        for p in smoke.check_report(report, target="windows-x64", expect_frozen=False)
    )
    # a required plugin the report does not list (CI's xcb and GNOME run on Linux)
    report = copy.deepcopy(real_reports[subject])
    problems = smoke.check_report(
        report, target=TARGET, expect_frozen=False, plugins=("libqxcb.so", "libqgtk3.so")
    )
    assert "the Qt plugin libqxcb.so was not loaded" in problems
    assert "the Qt plugin libqgtk3.so was not loaded" in problems
    # a frozen expectation is not met by a source run
    assert "frozen is False, expected True" in smoke.check_report(report, target=TARGET)
    # a re-exec expectation (the frozen terminal launch) is not met by this run
    assert any(
        "reexec" in p
        for p in smoke.check_report(report, target=TARGET, expect_frozen=False, expect_reexec=True)
    )


def _phase_cells(markdown: str, target: str, report_name: str) -> list[str]:
    for line in markdown.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) > 4 and cells[0] == target and cells[1] == report_name:
            return cells
    raise AssertionError(f"no self-test row for {report_name}:\n{markdown}")


def test_the_release_report_renders_the_real_reports(
    real_reports: dict[str, dict[str, Any]], tmp_path: Path
) -> None:
    meta, smoke = _ship()
    folder = tmp_path / "reports"
    folder.mkdir()
    zoo_name = meta.report_name("selftest", TARGET)
    sample_name = f"selftest-{TARGET}-sample.json"
    smoke.write_json(folder / zoo_name, real_reports["zoo"])
    smoke.write_json(folder / sample_name, real_reports["sample"])
    text = smoke.summarize(folder)
    assert f"Release {meta.project_version()}; reports for 1 of 4 targets." in text
    for name, report in ((zoo_name, real_reports["zoo"]), (sample_name, real_reports["sample"])):
        cells = _phase_cells(text, TARGET, name)
        assert cells[2] == "offscreen"
        assert cells[3] == "passed"
        phase_cells = cells[5 : 5 + len(smoke.PHASES)]
        assert len(phase_cells) == 10, cells
        for cell, phase in zip(phase_cells, report["phases"], strict=True):
            assert re.fullmatch(r"[\d,]+", cell), (cell, cells)
            assert int(cell.replace(",", "")) == round(float(phase["ms"])), (cell, phase)
    for other in meta.TARGETS:
        if other != TARGET:
            assert f"| {other} | missing |" in text
    # the stdlib-only CLI, under a bare interpreter without TinyH5's packages (rule 80)
    base = Path(getattr(sys, "_base_executable", "") or sys.executable)
    out = tmp_path / "out"
    done = subprocess.run(
        [
            str(base),
            "-I",
            "-B",
            str(SCRIPTS / "smoke_release.py"),
            "--summarize",
            str(folder),
            "--out",
            str(out),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
        check=False,
        cwd=tmp_path,
        env={**os.environ, "MallocLargeCache": "0"},
    )
    assert done.returncode == 0, done.stdout + done.stderr
    assert (out / smoke.RELEASE_REPORT).read_text(encoding="utf-8") == text


# =============================================================================================
# hostile surroundings
# =============================================================================================
def test_inherited_test_hooks_and_a_stale_temp_name_do_not_disturb_the_self_test(
    tmp_path: Path, fixtures: FixtureStore, record_property: Callable[[str, object], None]
) -> None:
    """A CI step's quit hook and file wait (the LaunchServices check sets both), an empty
    ``QT_QPA_PLATFORM`` and a stale ``TINYH5_SELFTEST_TMP`` naming a folder that is not this
    run's: the self-test still passes offscreen, removes only its own folder and leaves the
    other one (named like a self-test folder, directly in the temporary folder) untouched."""
    zoo = fixtures.path("zoo", "zoo.h5")
    temp = tmp_path / "temp"
    decoy = temp / f"{app_module.SELFTEST_TMP_PREFIX}decoy"
    decoy.mkdir(parents=True)
    (decoy / "keep.txt").write_text("not the self-test's", encoding="utf-8")
    args, report_path, _shot = _zoo_args(zoo, tmp_path / "out")
    done, report, wall_ms = _self_test(
        temp,
        args,
        report_path,
        extra={
            app_module.QUIT_AFTER_ENV: "0",
            app_module.EXPECT_FILES_ENV: "1",
            "QT_QPA_PLATFORM": "",
            app_module.SELFTEST_TMP_ENV: str(decoy),
        },
    )
    record_property("g2a_hooks_wall_ms", round(wall_ms, 1))
    assert done.returncode == 0, done.stdout + done.stderr
    assert _strict_problems(report) == [], report
    assert report["qt_platform"] == "offscreen"
    assert (decoy / "keep.txt").read_text(encoding="utf-8") == "not the self-test's"
    assert _temp_leftovers(temp) == [decoy.name]


def test_a_users_own_app_folder_named_like_a_self_test_folder_is_kept(
    tmp_path: Path, fixtures: FixtureStore
) -> None:
    """``TINYH5_APP_DIR`` set by the user wins (4.3); even a folder whose name and place look
    exactly like the self-test's own temporary folder is used and kept, with its contents."""
    zoo = fixtures.path("zoo", "zoo.h5")
    temp = tmp_path / "temp"
    users = temp / f"{app_module.SELFTEST_TMP_PREFIX}mine"
    users.mkdir(parents=True)
    (users / "notes.txt").write_text("my own", encoding="utf-8")
    args, report_path, _shot = _zoo_args(zoo, tmp_path / "out")
    done, report, _wall = _self_test(temp, args, report_path, extra={APP_DIR_ENV: str(users)})
    assert done.returncode == 0, done.stdout + done.stderr
    assert _strict_problems(report) == [], report
    assert (users / "notes.txt").read_text(encoding="utf-8") == "my own"
    # the run used the user's folder (its log is there)
    assert any(p.name == "tinyh5.log" for p in users.rglob("*")), sorted(users.rglob("*"))


def test_relative_paths_from_another_working_folder(tmp_path: Path, fixtures: FixtureStore) -> None:
    """FILE, the report and the screenshot given relative to a working folder with a space and
    Ü (a user's terminal run): the report names the file's absolute path and lands where asked."""
    # a copy beside the working folder: a relative path cannot cross drives (Windows CI keeps
    # the checkout, and so the fixtures, on D: and the temporary folders on C:)
    zoo = tmp_path / "data" / "zoo.h5"
    zoo.parent.mkdir()
    shutil.copyfile(fixtures.path("zoo", "zoo.h5"), zoo)
    cwd = tmp_path / "cwd Ü"
    cwd.mkdir()
    relative = os.path.relpath(zoo, cwd)
    assert not os.path.isabs(relative)
    report_rel = Path("rep Ü") / "r.json"
    shot_rel = Path("rep Ü") / "s.png"
    done, report, _wall = _self_test(
        tmp_path / "temp",
        [
            relative,
            ZOO_OBJECT,
            f"--self-test-report={report_rel}",
            f"--self-test-shot={shot_rel}",
        ],
        cwd / report_rel,
        cwd=cwd,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    assert _strict_problems(report) == [], report
    assert os.path.isabs(report["file"])
    assert os.path.samefile(report["file"], zoo)
    assert _png_size(cwd / shot_rel) == (1280, 800)


def test_a_report_that_cannot_be_written_fails_the_run_and_says_so(tmp_path: Path) -> None:
    """The smoke tool reads the report; when it cannot be written the run must fail (exit 1),
    its console summary must not claim success (5.2: the last line is the run's verdict, and CI
    logs show it next to the failed step), and no ``<report>.tmp`` may be left beside it (the
    atomic write of 4.4)."""
    blocked = tmp_path / "report-is-a-folder"
    blocked.mkdir()
    temp = tmp_path / "temp"
    proc, _t0 = _start(["--self-test-report", str(blocked)], _env(temp))
    out, err = proc.communicate(timeout=RUN_TIMEOUT_S)
    assert proc.returncode == 1, out + err
    assert f"Could not write the self-test report {blocked}: " in err
    summary = out.splitlines()[-1]
    assert summary.startswith("Self-test failed"), summary
    assert not (tmp_path / "report-is-a-folder.tmp").exists(), sorted(tmp_path.iterdir())
    assert list(blocked.iterdir()) == []
    assert _temp_leftovers(temp) == []


def test_two_self_tests_at_once(
    tmp_path: Path, fixtures: FixtureStore, record_property: Callable[[str, object], None]
) -> None:
    """Two self-tests of the same file at the same time (a CI step retried while the first
    still runs, or two users): each gets its own app folder and worker, both pass, and both
    folders are gone afterwards."""
    zoo = fixtures.path("zoo", "zoo.h5")
    temp = tmp_path / "temp"
    runs = []
    for index in (1, 2):
        args, report_path, _shot = _zoo_args(zoo, tmp_path / f"out{index}")
        proc, t0 = _start(args, _env(temp))
        runs.append((proc, t0, report_path))
    results = [_finish(proc, t0, report_path) for proc, t0, report_path in runs]
    pids = set()
    for index, (done, report, wall_ms) in enumerate(results, 1):
        record_property(f"g2a_parallel_{index}_wall_ms", round(wall_ms, 1))
        assert done.returncode == 0, done.stdout + done.stderr
        assert _strict_problems(report) == [], report
        assert wall_ms <= limit(60_000, 180_000), f"{wall_ms:.0f} ms"
        pids.add(report["worker"]["pid"])
    assert len(pids) == 2
    assert _temp_leftovers(temp) == []


# =============================================================================================
# every filter, through the worker and the I/O thread (CI's frozen smoke proves zstd only)
# =============================================================================================
@pytest.mark.slow
def test_every_filtered_zoo_dataset_passes_the_self_test(
    tmp_path: Path, fixtures: FixtureStore, record_property: Callable[[str, object], None]
) -> None:
    import h5py

    zoo = fixtures.path("zoo", "zoo.h5")
    with h5py.File(zoo, "r") as handle:  # names only: no value is read here
        names = sorted(handle["filters"].keys())
    assert len(names) >= 12, names
    failures: dict[str, list[str]] = {}
    walls: list[float] = []
    for name in names:
        obj = f"/filters/{name}"
        args, report_path, _shot = _zoo_args(zoo, tmp_path / name, obj=obj)
        done, report, wall_ms = _self_test(tmp_path / "temp", args, report_path)
        walls.append(wall_ms)
        problems = _strict_problems(report)
        if done.returncode != 0:
            problems.append(f"exit {done.returncode}")
        if wall_ms > limit(60_000, 180_000):
            problems.append(f"{wall_ms:.0f} ms")
        if problems:
            failures[obj] = problems
    record_property("g2a_filters_runs", len(names))
    record_property("g2a_filters_max_wall_ms", round(max(walls), 1))
    assert failures == {}
    assert _temp_leftovers(tmp_path / "temp") == []
