"""A timing miss of a starved runner is measured once more, and nothing else is
(:mod:`tests.measure_again`): each case is a small test file run by its own pytest."""

from __future__ import annotations

import os
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import pytest

from tests.timing import STARVED_MS, STRICT_ENV

REPO = Path(__file__).resolve().parents[1]

_INI = """[pytest]
addopts = --strict-markers
junit_family = xunit1
markers =
    measured: a timing window
"""

#: ``READINGS``: one entry per run of the test: None passes, a number misses with that wait.
_FILE = """
import pytest
from tests.timing import TimingMiss

RUNS = []

@pytest.fixture
def fresh():
    RUNS.append("set up")
    yield len([r for r in RUNS if r == "set up"])
    RUNS.append("torn down")
    {teardown}

{marker}
def test_window(fresh, record_property):
    reading = {readings}[fresh - 1]
    record_property("gap_ms", 100 * fresh)
    if reading == "bug":
        assert 1 == 2, "not a timing miss"
    if reading is not None:
        raise TimingMiss(f"window {{fresh}}: gap too long\\nmore lines", reading)

def test_fixtures_were_built_anew():
    print("RUNS", RUNS)
"""


@dataclass
class Outcome:
    out: str
    properties: dict[str, str]

    @property
    def runs(self) -> int:
        found = re.search(r"RUNS (\[.*\])", self.out)
        assert found is not None, self.out
        assert found[1].count("torn down") == found[1].count("set up"), found[1]
        return found[1].count("set up")

    def counted(self, text: str) -> bool:
        return text in self.out.splitlines()[-1]


def run(
    tmp_path: Path,
    readings: list[object],
    *,
    marker: str = "@pytest.mark.measured",
    teardown: str = "",
    env: dict[str, str] | None = None,
) -> Outcome:
    (tmp_path / "pytest.ini").write_text(_INI, encoding="utf-8")
    (tmp_path / "test_case.py").write_text(
        _FILE.format(readings=readings, marker=marker, teardown=teardown), encoding="utf-8"
    )
    base = {k: v for k, v in os.environ.items() if k not in (STRICT_ENV, "GITHUB_ACTIONS")}
    done = subprocess.run(
        [
            *(sys.executable, "-m", "pytest", "-q", "-s", "-p", "tests.measure_again"),
            *("-p", "no:cacheprovider", "--junitxml=junit.xml", "test_case.py"),
        ],
        cwd=tmp_path,
        env={**base, "PYTHONPATH": str(REPO), "PYTHONUTF8": "1", **(env or {})},
        capture_output=True,
        encoding="utf-8",
        timeout=120,
        check=False,
    )
    assert done.returncode in (0, 1), done.stdout + done.stderr
    report = ET.parse(tmp_path / "junit.xml").getroot()  # noqa: S314  (this run wrote it)
    case = next(c for c in report.iter("testcase") if c.get("name") == "test_window")
    properties = {p.get("name", ""): p.get("value", "") for p in case.iter("property")}
    return Outcome(done.stdout.strip(), properties)


def test_a_starved_miss_is_measured_again_and_reported(tmp_path: Path) -> None:
    got = run(tmp_path, [159.1, None])
    assert got.counted("2 passed"), got.out
    assert got.runs == 2
    assert "test_case.py::test_window: passed the second time" in got.out
    assert "waited 159.1 ms for the CPU): window 1: gap too long" in got.out
    assert "::warning" not in got.out
    assert got.properties == {"first_gap_ms": "100", "gap_ms": "200"}


def test_the_second_reading_counts(tmp_path: Path) -> None:
    """Starved again: the test fails, and there is no third run."""
    got = run(tmp_path, [159.1, 80.0, None], env={"GITHUB_ACTIONS": "true"})
    assert got.counted("1 failed, 1 passed"), got.out
    assert got.runs == 2
    assert "TimingMiss: window 2: gap too long" in got.out
    assert "test_case.py::test_window: FAILED the second time" in got.out
    assert "::warning title=Measured again (FAILED)::test_case.py::test_window: an ord" in got.out


@pytest.mark.parametrize(
    ("first", "options"),
    [
        pytest.param(3.5, {}, id="the CPU was free"),
        pytest.param(STARVED_MS - 0.1, {}, id="just under the threshold"),
        pytest.param("bug", {}, id="another assertion"),
        pytest.param(159.1, {"marker": ""}, id="not marked"),
        pytest.param(159.1, {"env": {STRICT_ENV: "1"}}, id="strict mode"),
    ],
)
def test_any_other_failure_stands(
    tmp_path: Path, first: object, options: dict[str, object]
) -> None:
    got = run(tmp_path, [first, None], **options)  # type: ignore[arg-type]
    assert got.counted("1 failed, 1 passed"), got.out
    assert got.runs == 1
    assert "measured again" not in got.out


def test_an_error_in_the_tear_down_stands(tmp_path: Path) -> None:
    """A starved miss whose clean-up fails too is no mere timing miss."""
    got = run(tmp_path, [159.1, None], teardown="raise RuntimeError('left something behind')")
    assert got.counted("1 failed, 1 passed, 1 error"), got.out
    assert got.runs == 1


def test_a_passing_window_runs_once(tmp_path: Path) -> None:
    got = run(tmp_path, [None])
    assert got.counted("2 passed"), got.out
    assert got.runs == 1
    assert got.properties == {"gap_ms": "100"}
