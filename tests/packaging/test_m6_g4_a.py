"""Gate 4 (a) of Milestone 6 (contract section 9, the final gate): the suite as CI runs it.

The duty: "the suite as CI's three groups, ``tests/packaging`` included, with totals equal to
one run, plus ``test_selftest.py`` three times". Everything here is read from the real
``.github/workflows/ci.yml`` and run through the real pytest, never from a copy of the commands:

1. **The three groups partition one run** (``slow``, always on; four collections, a few seconds
   each). The commands of CI's steps "Run tests (core, services, fixtures, system)", "Run tests
   (ui)" and "Run tests (slow)" are parsed from ``ci.yml`` (by this file's own reader, checked
   against Ruby's YAML parser where Ruby exists), their shell globs expanded as bash does, and
   collected; so is one run of ``pytest tests -m "not memory and not large_fixtures"`` and the
   whole suite without ``-m``. The groups must be pairwise disjoint, their union must be that
   one run, nothing may be collected twice, every deselected test must carry ``memory`` or
   ``large_fixtures``, every ``slow`` test must be in the slow group and no other, the first
   step must name ``tests/packaging``, every test of ``tests/packaging`` and of
   ``tests/test_selftest.py`` must be in some group, every cross-test file of the M6 gates must
   contribute tests, every test file on disk must give the whole collection a test or be
   skipped at module level (a file pytest silently sees nothing in drops out of every total),
   and the later two steps must run ``if: always()`` (otherwise a failure in the first step
   would drop the others' totals).
2. **``tests/test_selftest.py`` three times** (``slow``, always on): three fresh pytest
   processes in CI's environment; each exits 0, the three give the same node ids with the same
   outcomes (no flake), and both subprocess self-tests (the filtered dataset and the bundled
   sample) pass in every round.
3. **The whole suite as CI's three steps** (``slow``; opt-in with ``TINYH5_GATE_SUITE=1``,
   because it runs the entire suite, about 25 minutes here; CI already runs the steps
   themselves): each step runs as its own pytest process with CI's arguments and environment
   (``MallocLargeCache=0``, offscreen Qt, ``PYTHONUTF8``, ``PYTHONFAULTHANDLER``, the ``ci``
   fixture profile; ``TINYH5_NATIVE_GUI=0`` locally, rule 89). A recording plugin, loaded with
   ``-p``, writes every collected node id and every test's phases as JSON lines, so a step that
   dies halfway still shows which tests never reported. Each step must exit 0 with no failure
   or error, every collected test must report an outcome, and the three steps' tests must add
   up exactly to one run's collection (same node ids).

``TINYH5_GATE_REPORT_DIR`` (optional) keeps the summaries and the steps' logs in that folder
(otherwise they go under ``tmp_path``); the variable and ``TINYH5_GATE_SUITE`` are removed from
the inner runs' environment, so nested runs never recurse or overwrite the summaries.
"""

from __future__ import annotations

import contextlib
import glob
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

REPO = Path(__file__).resolve().parents[2]
CI_YML = REPO / ".github" / "workflows" / "ci.yml"
TESTS = REPO / "tests"

#: CI's three test steps of the ``test`` job, in order (contract 4.9, ``ci.yml``).
GROUP_STEPS: tuple[tuple[str, str], ...] = (
    ("a", "Run tests (core, services, fixtures, system)"),
    ("b", "Run tests (ui)"),
    ("c", "Run tests (slow)"),
)
#: One run of CI's selection (``ci.yml``'s comment: "Together they select every test of
#: ``-m "not memory and not large_fixtures"`` exactly once").
ONE_RUN_MARKS = "not memory and not large_fixtures"
DESELECTED_MARKERS = frozenset({"memory", "large_fixtures"})

#: Opt-in for the whole-suite run (test 3) and the folder for summaries and logs.
SUITE_ENV = "TINYH5_GATE_SUITE"
REPORT_DIR_ENV = "TINYH5_GATE_REPORT_DIR"
#: The recorder plugin's module name and the file it appends to.
PLUGIN = "_gate4a_recorder"
RECORD_ENV = "TINYH5_GATE4A_RECORD"
#: Variables of this session that CI's runs never see (pytest's own, the session guards of
#: tests/conftest.py, this file's switches).
DROPPED_ENV = frozenset(
    {"TINYH5_NO_REEXEC", "TINYH5_CHILD_HOOK", SUITE_ENV, REPORT_DIR_ENV, RECORD_ENV}
)
#: CI's environment for the test steps (``ci.yml``: workflow ``env`` and the job's ``env``);
#: ``TINYH5_NATIVE_GUI`` is ``1`` on CI's macOS runners, ``0`` here (no native window, rule 89).
CI_ENV: Mapping[str, str] = {
    "PYTHONUTF8": "1",
    "PYTHONFAULTHANDLER": "1",
    "QT_QPA_PLATFORM": "offscreen",
    "UV_NO_PROGRESS": "1",
    "TINYH5_FIXTURE_PROFILE": "ci",
    "TINYH5_NATIVE_GUI": "0",
    "MallocLargeCache": "0",
}

COLLECT_TIMEOUT_S = 600
SELFTEST_RUN_TIMEOUT_S = 900
GROUP_TIMEOUT_S = 3 * 3600
#: Free disk a whole-suite step needs before it starts (13 L-4: never below 3 GB; the suite's
#: base temp holds the 23 MB names file and the tests' files).
SUITE_MIN_FREE_BYTES = 3_300_000_000
#: The two subprocess self-tests of tests/test_selftest.py (contract 8.2).
SELFTEST_FILE = "tests/test_selftest.py"
SELFTEST_SUBPROCESS_TESTS = (
    "tests/test_selftest.py::test_the_self_test_passes_on_a_filtered_dataset",
    "tests/test_selftest.py::test_the_self_test_passes_on_the_bundled_sample",
)

PLUGIN_SOURCE = '''\
"""Gate 4 (a) recorder, written by tests/packaging/test_m6_g4_a.py into a temporary folder.

Appends one JSON line per collected session, per failed collector, per test phase and at the
session's end to the file named by TINYH5_GATE4A_RECORD."""

import json
import os

_PATH = os.environ.get("TINYH5_GATE4A_RECORD", "")


def _write(record):
    if _PATH:
        with open(_PATH, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\\n")


def pytest_collectreport(report):
    if report.failed:
        _write({"collect_error": report.nodeid, "text": str(report.longrepr)[-3000:]})
    elif report.skipped:
        _write({"collect_skipped": report.nodeid})


def pytest_collection_finish(session):
    items = [[item.nodeid, sorted({mark.name for mark in item.iter_markers()})]
             for item in session.items]
    _write({"collected": items})


def pytest_runtest_logreport(report):
    _write({
        "nodeid": report.nodeid,
        "when": report.when,
        "outcome": report.outcome,
        "xfail": hasattr(report, "wasxfail"),
        "duration": report.duration,
    })


def pytest_sessionfinish(session, exitstatus):
    _write({"exitstatus": int(exitstatus)})
'''


# --------------------------------------------------------------------------------------------
# ci.yml


@dataclass(frozen=True, slots=True)
class Step:
    """One step of a ``ci.yml`` job: its name, ``run`` command and ``if`` condition."""

    name: str
    run: str
    condition: str | None


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def _is_skippable(line: str) -> bool:
    stripped = line.strip()
    return not stripped or stripped.startswith("#")


def read_job_steps(text: str, job: str) -> dict[str, Step]:
    """The steps of ``jobs.<job>`` in ``ci.yml``'s text: block scalars (``>-``, ``>``, ``|``,
    ``|-``) folded or kept as YAML does for single-indent bodies; comments skipped."""
    lines = text.splitlines()
    try:
        start = lines.index(f"  {job}:")
    except ValueError:
        pytest.fail(f"ci.yml has no job {job!r}")
    end = next(
        (k for k in range(start + 1, len(lines)) if re.match(r"^  \S", lines[k])), len(lines)
    )
    steps: dict[str, Step] = {}
    k = start + 1
    while k < end:
        match = re.match(r"^(\s*)- name: (.+)$", lines[k])
        if match is None:
            k += 1
            continue
        key_indent = len(match.group(1)) + 2
        name = match.group(2).strip()
        fields: dict[str, str] = {}
        j = k + 1
        while j < end:
            line = lines[j]
            if _is_skippable(line):
                j += 1
                continue
            if _indent(line) < key_indent:
                break
            key_match = re.match(r"^\s*([A-Za-z_-]+):\s*(.*)$", line)
            if _indent(line) != key_indent or key_match is None:
                j += 1
                continue
            key, value = key_match.group(1), key_match.group(2).strip()
            j += 1
            if value in {">-", ">", "|", "|-"}:
                body: list[str] = []
                while j < end and (not lines[j].strip() or _indent(lines[j]) > key_indent):
                    body.append(lines[j].strip())
                    j += 1
                joiner = " " if value.startswith(">") else "\n"
                fields[key] = joiner.join(part for part in body if part)
            else:
                fields[key] = value
        steps[name] = Step(name=name, run=fields.get("run", ""), condition=fields.get("if"))
        k = j
    return steps


def ruby_job_steps(job: str) -> dict[str, Step] | None:
    """The same steps through Ruby's YAML parser, or ``None`` when Ruby is missing."""
    ruby = shutil.which("ruby")
    if ruby is None:
        return None
    completed = subprocess.run(
        [ruby, "-ryaml", "-rjson", "-e", "puts JSON.generate(YAML.load_file(ARGV[0]))", CI_YML],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert completed.returncode == 0, completed.stderr
    data = json.loads(completed.stdout)
    return {
        step["name"]: Step(
            name=step["name"],
            run=str(step.get("run", "")).strip(),
            condition=None if step.get("if") is None else str(step["if"]),
        )
        for step in data["jobs"][job]["steps"]
        if "name" in step
    }


def group_arguments(run: str) -> list[str]:
    """pytest's arguments of a CI step's ``uv run pytest …`` command: shell words, globs
    expanded as bash expands them (relative to the checkout), ``--junitxml`` dropped."""
    words = shlex.split(run)
    assert words[:3] == ["uv", "run", "pytest"], f"not a 'uv run pytest' command: {run!r}"
    arguments: list[str] = []
    skip_next = False
    for word in words[3:]:
        if skip_next:
            skip_next = False
            continue
        if word == "--junitxml":
            skip_next = True
            continue
        if word.startswith("--junitxml="):
            continue
        if not word.startswith("-") and any(char in word for char in "*?["):
            # POSIX separators on every system: CI's Windows runner runs the step in bash.
            matches = sorted(Path(match).as_posix() for match in glob.glob(word, root_dir=REPO))
            assert matches, f"the glob {word!r} of {run!r} matches nothing"
            arguments.extend(matches)
            continue
        arguments.append(word)
    return arguments


@dataclass(frozen=True, slots=True)
class CiGroups:
    """CI's three test steps: their pytest arguments and ``if`` conditions by group letter."""

    arguments: dict[str, list[str]]
    conditions: dict[str, str | None]
    runs: dict[str, str]


def ci_groups() -> CiGroups:
    steps = read_job_steps(CI_YML.read_text(encoding="utf-8"), "test")
    ruby = ruby_job_steps("test")
    arguments: dict[str, list[str]] = {}
    conditions: dict[str, str | None] = {}
    runs: dict[str, str] = {}
    for letter, name in GROUP_STEPS:
        assert name in steps, f"ci.yml's test job has no step {name!r}"
        step = steps[name]
        if ruby is not None:
            assert name in ruby, f"Ruby's parse of ci.yml has no step {name!r}"
            assert ruby[name].run == step.run, (ruby[name].run, step.run)
            assert ruby[name].condition == step.condition, (ruby[name], step)
        arguments[letter] = group_arguments(step.run)
        conditions[letter] = step.condition
        runs[letter] = step.run
    return CiGroups(arguments=arguments, conditions=conditions, runs=runs)


# --------------------------------------------------------------------------------------------
# Running pytest with the recorder


@dataclass(slots=True)
class PytestRun:
    """What one pytest process recorded."""

    label: str
    command: list[str]
    returncode: int
    wall_s: float
    log: Path
    collected: list[str] = field(default_factory=list)
    markers: dict[str, set[str]] = field(default_factory=dict)
    collect_errors: list[str] = field(default_factory=list)
    #: Collectors skipped as a whole (a module-level ``pytest.skip``), by node id.
    collect_skipped: list[str] = field(default_factory=list)
    phases: dict[str, dict[str, dict[str, Any]]] = field(default_factory=dict)
    exitstatus: int | None = None
    timed_out: bool = False

    def outcomes(self) -> dict[str, str]:
        """One outcome per test that reported (``passed``, ``failed``, ``error``, ``skipped``,
        ``xfailed``, ``xpassed``; ``incomplete`` when its phases stopped halfway)."""
        return {nodeid: outcome_of(phases) for nodeid, phases in self.phases.items()}

    def counts(self) -> Counter[str]:
        return Counter(self.outcomes().values())

    def log_tail(self, lines: int = 60) -> str:
        try:
            text = self.log.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            return f"(log unreadable: {exc})"
        return "\n".join(text.splitlines()[-lines:])


def outcome_of(phases: Mapping[str, Mapping[str, Any]]) -> str:
    setup, call, teardown = (phases.get(name) for name in ("setup", "call", "teardown"))
    if setup is not None and setup["outcome"] == "failed":
        return "error"
    if call is not None and call["outcome"] == "failed":
        return "failed"
    if teardown is not None and teardown["outcome"] == "failed":
        return "error"
    for phase in (setup, call):
        if phase is not None and phase["outcome"] == "skipped":
            return "xfailed" if phase["xfail"] else "skipped"
    if call is not None and call["outcome"] == "passed":
        return "xpassed" if call["xfail"] else "passed"
    return "incomplete"


def inner_environ(record: Path, plugin_dir: Path) -> dict[str, str]:
    """CI's environment for an inner pytest process, plus the recorder."""
    env = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith("PYTEST_") and name not in DROPPED_ENV
    }
    env.update(CI_ENV)
    env.setdefault("TINYH5_FIXTURES", str(REPO / "fixtures"))
    env[RECORD_ENV] = str(record)
    env["PYTHONPATH"] = os.pathsep.join(
        part for part in (str(plugin_dir), os.environ.get("PYTHONPATH", "")) if part
    )
    return env


def _kill_tree(process: subprocess.Popen[bytes]) -> None:
    if sys.platform == "win32":
        process.kill()
        return
    with contextlib.suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGKILL)


def run_pytest(
    work: Path,
    label: str,
    arguments: Sequence[str],
    *,
    timeout: float,
    collect_only: bool = False,
) -> PytestRun:
    """Runs ``python -m pytest <arguments>`` from the checkout with the recorder loaded."""
    plugin_dir = work / "plugin"
    plugin_dir.mkdir(parents=True, exist_ok=True)
    (plugin_dir / f"{PLUGIN}.py").write_text(PLUGIN_SOURCE, encoding="utf-8")
    record = work / f"{label}.jsonl"
    record.unlink(missing_ok=True)
    log = work / f"{label}.log"
    command = [sys.executable, "-m", "pytest", *arguments, "-p", PLUGIN, "-p", "no:cacheprovider"]
    if collect_only:
        command += ["--collect-only", "-q"]
    started = time.monotonic()
    timed_out = False
    with log.open("wb") as output:
        process = subprocess.Popen(
            command,
            cwd=REPO,
            env=inner_environ(record, plugin_dir),
            stdout=output,
            stderr=subprocess.STDOUT,
            start_new_session=sys.platform != "win32",
        )
        try:
            returncode = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            _kill_tree(process)
            returncode = process.wait()
    run = PytestRun(
        label=label,
        command=command,
        returncode=returncode,
        wall_s=time.monotonic() - started,
        log=log,
        timed_out=timed_out,
    )
    if record.exists():
        for line in record.read_text(encoding="utf-8").splitlines():
            entry = json.loads(line)
            if "collected" in entry:
                run.collected.extend(nodeid for nodeid, _ in entry["collected"])
                run.markers.update({nodeid: set(names) for nodeid, names in entry["collected"]})
            elif "collect_error" in entry:
                run.collect_errors.append(f"{entry['collect_error']}: {entry['text']}")
            elif "collect_skipped" in entry:
                run.collect_skipped.append(entry["collect_skipped"])
            elif "exitstatus" in entry:
                run.exitstatus = entry["exitstatus"]
            else:
                run.phases.setdefault(entry["nodeid"], {})[entry["when"]] = entry
    return run


def collect(work: Path, label: str, arguments: Sequence[str]) -> PytestRun:
    run = run_pytest(work, label, arguments, timeout=COLLECT_TIMEOUT_S, collect_only=True)
    assert run.returncode == 0, (
        f"collecting {label} ({shlex.join(arguments)}) exited {run.returncode}:\n{run.log_tail()}"
    )
    assert not run.collect_errors, "\n".join(run.collect_errors)
    assert run.exitstatus == 0, f"{label}: session exit status {run.exitstatus}"
    assert run.collected, f"{label} collected nothing"
    return run


def report_dir(tmp_path: Path) -> Path:
    raw = os.environ.get(REPORT_DIR_ENV, "").strip()
    folder = Path(raw) if raw else tmp_path / "report"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def machine_state() -> dict[str, str]:
    """Swap, load and free disk, recorded next to every timing (13 L-5)."""
    state: dict[str, str] = {"time": time.strftime("%H:%M:%S")}
    if sys.platform == "darwin":
        completed = subprocess.run(
            ["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True, check=False
        )
        state["swap"] = completed.stdout.strip()
    if hasattr(os, "getloadavg"):
        state["load"] = " ".join(f"{value:.2f}" for value in os.getloadavg())
    state["free_disk_gib"] = f"{shutil.disk_usage(REPO).free / 2**30:.2f}"
    return state


def duplicates(items: Sequence[str]) -> list[str]:
    return sorted(name for name, count in Counter(items).items() if count > 1)


def files_on_disk(root: Path = TESTS, base: Path = REPO) -> list[str]:
    """Every file pytest's default ``python_files`` (``test_*.py``, ``*_test.py``) names under
    ``root``, relative to ``base`` (pytest's rootdir), outside caches and dot folders (the
    generated ``tests/.fixtures``)."""
    found: set[str] = set()
    for pattern in ("test_*.py", "*_test.py"):
        for path in root.rglob(pattern):
            parts = path.relative_to(root).parts
            if any(part == "__pycache__" or part.startswith(".") for part in parts):
                continue
            found.add(path.relative_to(base).as_posix())
    return sorted(found)


def silent_test_files(run: PytestRun, root: Path = TESTS, base: Path = REPO) -> list[str]:
    """Test files on disk that gave ``run`` no test and were not skipped as a whole."""
    collected = {nodeid.split("::", 1)[0] for nodeid in run.collected}
    skipped = {nodeid.split("::", 1)[0] for nodeid in run.collect_skipped}
    return [path for path in files_on_disk(root, base) if path not in collected | skipped]


# --------------------------------------------------------------------------------------------
# 1. The three groups partition one run


@pytest.mark.slow
@pytest.mark.timeout(1800)
def test_the_three_ci_groups_partition_one_run(tmp_path: Path) -> None:
    groups = ci_groups()
    work = tmp_path / "collect"
    work.mkdir()

    # The contract's own reading of the steps (4.9, 8.0, rule 92's comment in ci.yml).
    assert "tests/packaging" in groups.arguments["a"], groups.runs["a"]
    for letter in "abc":
        arguments = groups.arguments[letter]
        assert "-m" in arguments, groups.runs[letter]
        expression = arguments[arguments.index("-m") + 1]
        assert expression.endswith(ONE_RUN_MARKS), (letter, expression)
    for letter in "bc":
        assert groups.conditions[letter] == "always()", (
            f"step {letter} must run even when an earlier step failed, so the three steps "
            f"always add up to one run: if: {groups.conditions[letter]!r}"
        )

    everything = collect(work, "all", ["tests"])
    one = collect(work, "one", ["tests", "-m", ONE_RUN_MARKS])
    parts = {letter: collect(work, letter, groups.arguments[letter]) for letter in "abc"}

    problems: list[str] = [
        f"{run.label}: collected twice: {dup[:10]}"
        for run in (everything, one, *parts.values())
        if (dup := duplicates(run.collected))
    ]
    one_set = set(one.collected)
    for first, second in (("a", "b"), ("a", "c"), ("b", "c")):
        if both := set(parts[first].collected) & set(parts[second].collected):
            problems.append(f"groups {first} and {second} share {len(both)}: {sorted(both)[:10]}")
    union: set[str] = set()
    for run in parts.values():
        union |= set(run.collected)
    if missing := sorted(one_set - union):
        problems.append(f"{len(missing)} tests of one run are in no CI group: {missing[:20]}")
    if extra := sorted(union - one_set):
        problems.append(f"{len(extra)} tests in a CI group are not in one run: {extra[:20]}")
    total = sum(len(run.collected) for run in parts.values())
    if total != len(one.collected):
        problems.append(f"the groups hold {total} tests, one run {len(one.collected)}")

    # What one run leaves out is exactly the memory and full-profile tests.
    problems += [
        f"deselected without memory/large_fixtures: {nodeid}"
        for nodeid in sorted(set(everything.collected) - one_set)
        if not everything.markers[nodeid] & DESELECTED_MARKERS
    ]
    problems += [
        f"selected although marked {sorted(one.markers[nodeid])}: {nodeid}"
        for nodeid in one.collected
        if one.markers[nodeid] & DESELECTED_MARKERS
    ]
    # Slow tests run only in the slow step.
    problems += [
        f"group {letter} holds {nodeid} ({sorted(run.markers[nodeid])})"
        for letter, run in parts.items()
        for nodeid in run.collected
        if ("slow" in run.markers[nodeid]) != (letter == "c")
    ]

    # The folders the contract names are covered.
    for prefix in ("tests/packaging/", f"{SELFTEST_FILE}::"):
        mine = {nodeid for nodeid in one.collected if nodeid.startswith(prefix)}
        if not mine:
            problems.append(f"one run collects nothing under {prefix}")
        if lost := sorted(mine - union):
            problems.append(f"{prefix} tests in no group: {lost[:10]}")
    selftest_in_a = {n for n in parts["a"].collected if n.startswith(f"{SELFTEST_FILE}::")}
    problems += [
        f"CI's first step does not run {nodeid} from source (8.6)"
        for nodeid in SELFTEST_SUBPROCESS_TESTS
        if nodeid not in selftest_in_a
    ]
    gate_files = sorted(
        path.relative_to(REPO).as_posix() for path in TESTS.rglob("test_m6_g*_*.py")
    )
    problems += [
        f"the cross-test file {path} adds no test to any CI group"
        for path in gate_files
        if not any(nodeid.startswith(f"{path}::") for nodeid in union)
    ]
    # Every test file on disk is collected (or skipped as a whole on this platform): a file
    # whose tests pytest never sees would drop out of every group and every total unnoticed.
    problems += [
        f"the test file {path} collects no test and was not skipped at module level"
        for path in silent_test_files(everything)
    ]

    summary = {
        "machine": machine_state(),
        "collected_all": len(everything.collected),
        "one_run": len(one.collected),
        "groups": {letter: len(run.collected) for letter, run in parts.items()},
        "group_arguments": groups.arguments,
        "deselected": sorted(set(everything.collected) - one_set),
        "gate_files": gate_files,
        "collect_wall_s": {
            run.label: round(run.wall_s, 2) for run in (everything, one, *parts.values())
        },
    }
    (report_dir(tmp_path) / "g4a-partition.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    assert not problems, "\n".join(problems)


# --------------------------------------------------------------------------------------------
# 2. tests/test_selftest.py three times


@pytest.mark.slow
@pytest.mark.timeout(3 * SELFTEST_RUN_TIMEOUT_S + 300)
def test_test_selftest_passes_three_times_in_a_row(tmp_path: Path) -> None:
    work = tmp_path / "selftest"
    work.mkdir()
    runs: list[PytestRun] = []
    states: list[dict[str, str]] = []
    for round_number in range(1, 4):
        states.append(machine_state())
        runs.append(
            run_pytest(
                work,
                f"selftest-{round_number}",
                [SELFTEST_FILE, "--timeout=900", "-o", "faulthandler_timeout=840"],
                timeout=SELFTEST_RUN_TIMEOUT_S,
            )
        )
    states.append(machine_state())

    problems: list[str] = []
    first = runs[0]
    for run in runs:
        outcomes = run.outcomes()
        if run.timed_out or run.returncode != 0 or run.exitstatus != 0:
            problems.append(
                f"{run.label}: exit {run.returncode} (timed out: {run.timed_out})\n"
                f"{run.log_tail(40)}"
            )
        if not run.collected:
            problems.append(f"{run.label}: nothing collected")
        if silent := sorted(set(run.collected) - set(outcomes)):
            problems.append(f"{run.label}: no outcome for {silent}")
        if bad := {n: o for n, o in outcomes.items() if o not in {"passed", "skipped"}}:
            problems.append(f"{run.label}: {bad}")
        problems += [
            f"{run.label}: {nodeid} is {outcomes.get(nodeid)!r}"
            for nodeid in SELFTEST_SUBPROCESS_TESTS
            if outcomes.get(nodeid) != "passed"
        ]
        if run.collected != first.collected:
            problems.append(f"{run.label} collected other tests than {first.label}")
        if outcomes != first.outcomes():
            changed = {
                n: (first.outcomes().get(n), o)
                for n, o in outcomes.items()
                if first.outcomes().get(n) != o
            }
            problems.append(f"{run.label} differs from {first.label} (flaky): {changed}")

    summary = {
        "machine": states,
        "rounds": [
            {
                "label": run.label,
                "exit": run.returncode,
                "wall_s": round(run.wall_s, 2),
                "counts": dict(run.counts()),
                "subprocess_tests_s": {
                    nodeid.rsplit("::", 1)[1]: round(
                        run.phases.get(nodeid, {}).get("call", {}).get("duration", -1.0), 2
                    )
                    for nodeid in SELFTEST_SUBPROCESS_TESTS
                },
            }
            for run in runs
        ],
    }
    (report_dir(tmp_path) / "g4a-selftest.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    assert not problems, "\n\n".join(problems)


# --------------------------------------------------------------------------------------------
# 3. The whole suite as CI's three steps (opt-in)


@pytest.mark.slow
@pytest.mark.timeout(4 * GROUP_TIMEOUT_S)
def test_the_whole_suite_as_ci_runs_it(tmp_path: Path) -> None:
    if os.environ.get(SUITE_ENV) != "1":
        pytest.skip(
            f"runs the entire suite as CI's three steps (about 25 minutes); set {SUITE_ENV}=1 "
            "(Milestone 6 gate 4 (a)); CI runs the steps themselves"
        )
    groups = ci_groups()
    folder = report_dir(tmp_path)
    work = folder / "suite"
    work.mkdir(parents=True, exist_ok=True)
    one = collect(work, "one", ["tests", "-m", ONE_RUN_MARKS])

    runs: dict[str, PytestRun] = {}
    machine: dict[str, dict[str, str]] = {}
    problems: list[str] = []
    for letter in "abc":
        machine[f"before {letter}"] = machine_state()
        free = shutil.disk_usage(REPO).free
        if free < SUITE_MIN_FREE_BYTES:
            problems.append(
                f"step {letter} not started: {free:,} bytes free, it needs "
                f"{SUITE_MIN_FREE_BYTES:,} (13 L-4)"
            )
            break
        basetemp = tmp_path / f"bt-{letter}"
        runs[letter] = run_pytest(
            work,
            f"group-{letter}",
            [
                *groups.arguments[letter],
                f"--basetemp={basetemp}",
                "-o",
                "tmp_path_retention_policy=failed",
                "-rfE",
            ],
            timeout=GROUP_TIMEOUT_S,
        )
        shutil.rmtree(basetemp, ignore_errors=True)
        machine[f"after {letter}"] = machine_state()

    for letter, run in runs.items():
        outcomes = run.outcomes()
        if run.timed_out or run.returncode != 0 or run.exitstatus != 0:
            problems.append(
                f"step {letter}: exit {run.returncode}, session {run.exitstatus}, "
                f"timed out {run.timed_out}\n{run.log_tail(30)}"
            )
        if run.collect_errors:
            problems.append(f"step {letter}: collection errors {run.collect_errors[:5]}")
        if silent := sorted(set(run.collected) - set(outcomes)):
            problems.append(f"step {letter}: {len(silent)} tests never reported: {silent[:10]}")
        if stray := sorted(set(outcomes) - set(run.collected)):
            problems.append(f"step {letter}: outcomes for uncollected tests: {stray[:10]}")
        bad = sorted(n for n, o in outcomes.items() if o in {"failed", "error", "incomplete"})
        if bad:
            problems.append(f"step {letter}: {len(bad)} failed: {bad[:30]}")
    if len(runs) == len(GROUP_STEPS):
        union = [nodeid for run in runs.values() for nodeid in run.collected]
        if dup := duplicates(union):
            problems.append(f"{len(dup)} tests ran in two steps: {dup[:10]}")
        if set(union) != set(one.collected) or len(union) != len(one.collected):
            problems.append(
                f"the steps ran {len(union)} tests, one run collects {len(one.collected)}; "
                f"missing {sorted(set(one.collected) - set(union))[:10]}, "
                f"extra {sorted(set(union) - set(one.collected))[:10]}"
            )

    totals: Counter[str] = Counter()
    for run in runs.values():
        totals.update(run.counts())
    summary = {
        "machine": machine,
        "one_run": len(one.collected),
        "steps": {
            letter: {
                "arguments": groups.arguments[letter],
                "collected": len(run.collected),
                "counts": dict(run.counts()),
                "exit": run.returncode,
                "wall_s": round(run.wall_s, 1),
                "slowest": sorted(
                    (
                        (round(phases.get("call", {}).get("duration", 0.0), 1), nodeid)
                        for nodeid, phases in run.phases.items()
                    ),
                    reverse=True,
                )[:5],
                "not_passed": sorted(
                    f"{outcome}: {nodeid}"
                    for nodeid, outcome in run.outcomes().items()
                    if outcome != "passed"
                ),
            }
            for letter, run in runs.items()
        },
        "totals": dict(totals),
        "total_tests": sum(totals.values()),
    }
    (folder / "g4a-suite.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    assert not problems, "\n\n".join(problems)


# --------------------------------------------------------------------------------------------
# The helpers themselves (fast, always on): a wrong reader would make the checks above vacuous.


def test_the_ci_reader_folds_block_scalars_and_keeps_conditions() -> None:
    text = (
        "jobs:\n"
        "  test:\n"
        "    steps:\n"
        "      # a comment before the step\n"
        "      - name: Run tests (core)\n"
        "        run: >-\n"
        "          uv run pytest tests/core\n"
        '          -m "not slow"\n'
        "\n"
        "          --timeout=900\n"
        "      - name: Run tests (ui)\n"
        "        if: always()\n"
        "        # a comment inside the step\n"
        "        run: |\n"
        "          echo one\n"
        "          echo two\n"
        "  other:\n"
        "    steps:\n"
        "      - name: Run tests (core)\n"
        "        run: nothing\n"
    )
    steps = read_job_steps(text, "test")
    assert steps == {
        "Run tests (core)": Step(
            "Run tests (core)", 'uv run pytest tests/core -m "not slow" --timeout=900', None
        ),
        "Run tests (ui)": Step("Run tests (ui)", "echo one\necho two", "always()"),
    }


def test_group_arguments_expand_globs_and_drop_the_junit_file() -> None:
    arguments = group_arguments(
        'uv run pytest tests/core tests/test_*.py -m "not slow and not memory" '
        '--timeout=900 -o faulthandler_timeout=840 --junitxml="junit-core-${{ matrix.os }}.xml"'
    )
    globbed = sorted(
        path.relative_to(REPO).as_posix() for path in TESTS.glob("test_*.py") if path.is_file()
    )
    assert globbed
    assert arguments == [
        "tests/core",
        *globbed,
        "-m",
        "not slow and not memory",
        "--timeout=900",
        "-o",
        "faulthandler_timeout=840",
    ]
    with pytest.raises(AssertionError, match="not a 'uv run pytest' command"):
        group_arguments("pytest tests")


@pytest.mark.parametrize(
    ("phases", "expected"),
    [
        ({"setup": "passed", "call": "passed", "teardown": "passed"}, "passed"),
        ({"setup": "failed", "teardown": "passed"}, "error"),
        ({"setup": "passed", "call": "failed", "teardown": "passed"}, "failed"),
        ({"setup": "passed", "call": "passed", "teardown": "failed"}, "error"),
        ({"setup": "skipped", "teardown": "passed"}, "skipped"),
        ({"setup": "passed", "call": "skipped!", "teardown": "passed"}, "xfailed"),
        ({"setup": "passed", "call": "passed!", "teardown": "passed"}, "xpassed"),
        ({"setup": "passed"}, "incomplete"),
    ],
)
def test_outcomes_follow_pytest_s_own_counting(phases: dict[str, str], expected: str) -> None:
    records = {
        when: {"outcome": value.rstrip("!"), "xfail": value.endswith("!")}
        for when, value in phases.items()
    }
    assert outcome_of(records) == expected


def test_the_inner_environment_is_ci_s_and_never_recurses(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv(SUITE_ENV, "1")
    monkeypatch.setenv(REPORT_DIR_ENV, str(tmp_path))
    monkeypatch.setenv("PYTEST_ADDOPTS", "-k nothing")
    monkeypatch.setenv("TINYH5_NATIVE_GUI", "1")
    monkeypatch.setenv("TINYH5_FIXTURE_PROFILE", "full")
    env = inner_environ(tmp_path / "r.jsonl", tmp_path / "plugin")
    assert SUITE_ENV not in env
    assert REPORT_DIR_ENV not in env
    assert "PYTEST_ADDOPTS" not in env
    assert "TINYH5_NO_REEXEC" not in env  # tests/conftest.py sets it for this session only
    assert {name: env[name] for name in CI_ENV} == dict(CI_ENV)
    assert env[RECORD_ENV] == str(tmp_path / "r.jsonl")
    assert env["PYTHONPATH"].split(os.pathsep)[0] == str(tmp_path / "plugin")


def test_the_recorder_sees_a_crashed_session_s_silent_tests(tmp_path: Path) -> None:
    """A test file whose second test ends the process: the recorder still names the test that
    never reported, which the whole-suite check turns into a problem."""
    folder = tmp_path / "proj"
    folder.mkdir()
    (folder / "test_crash.py").write_text(
        "import os\n\n"
        "def test_fine():\n    pass\n\n"
        "def test_dies():\n    os._exit(3)\n\n"
        "def test_never():\n    pass\n",
        encoding="utf-8",
    )
    run = run_pytest(
        tmp_path / "work",
        "crash",
        [str(folder / "test_crash.py"), "-p", "no:randomly", "--rootdir", str(folder)],
        timeout=COLLECT_TIMEOUT_S,
    )
    assert run.returncode == 3
    assert run.exitstatus is None  # the session never finished
    assert [nodeid.rsplit("::", 1)[1] for nodeid in run.collected] == [
        "test_fine",
        "test_dies",
        "test_never",
    ]
    outcomes = {nodeid.rsplit("::", 1)[1]: outcome for nodeid, outcome in run.outcomes().items()}
    assert outcomes == {"test_fine": "passed", "test_dies": "incomplete"}


def test_a_test_file_that_collects_nothing_is_named(tmp_path: Path) -> None:
    """A file whose functions pytest does not see (misnamed) is reported; a file skipped at
    module level and a file with a test are not: the per-file check of test 1 is not vacuous."""
    folder = tmp_path / "proj"
    tests = folder / "tests"
    (tests / "sub").mkdir(parents=True)
    (tests / "test_fine.py").write_text("def test_one():\n    pass\n", encoding="utf-8")
    (tests / "sub" / "test_misnamed.py").write_text(
        "def check_one():\n    pass\n", encoding="utf-8"
    )
    (tests / "sub" / "test_elsewhere.py").write_text(
        "import pytest\n\npytest.skip('another system', allow_module_level=True)\n\n"
        "def test_two():\n    pass\n",
        encoding="utf-8",
    )
    (tests / "helpers_test.py").write_text("x = 1\n", encoding="utf-8")
    (tests / ".fixtures").mkdir()
    (tests / ".fixtures" / "test_generated.py").write_text("x = 1\n", encoding="utf-8")
    run = run_pytest(
        tmp_path / "work",
        "silent",
        [str(tests), "-p", "no:randomly", "--rootdir", str(folder)],
        timeout=COLLECT_TIMEOUT_S,
        collect_only=True,
    )
    assert run.collected == ["tests/test_fine.py::test_one"], run.log_tail()
    assert run.collect_skipped == ["tests/sub/test_elsewhere.py"]
    assert files_on_disk(tests, folder) == [
        "tests/helpers_test.py",
        "tests/sub/test_elsewhere.py",
        "tests/sub/test_misnamed.py",
        "tests/test_fine.py",
    ]
    assert silent_test_files(run, tests, folder) == [
        "tests/helpers_test.py",
        "tests/sub/test_misnamed.py",
    ]
