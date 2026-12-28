"""A timing miss of a starved runner is measured once more (``tests/conftest.py`` has the hooks).

A test marked ``measured`` runs a :class:`tests.timing.Heartbeat` beside its window. When it
misses a limit it raises :class:`tests.timing.TimingMiss`, which carries how long an ordinary
process waited for the CPU *during the miss*. At :data:`tests.timing.STARVED_MS` or more the
runner did not give the tests the CPU (CI run 38: 159 and 236 ms on macOS, at most 3.5 ms with
the CPU free), and the reading says nothing about TinyH5. Such a test runs again, once, from its
fixtures up:

* the limits are the same, and the second run's outcome is the test's outcome;
* any other failure stands at once: a miss with the CPU free, another assertion, an error in the
  set-up or the tear-down;
* in strict mode (``TINYH5_STRICT_TIMING=1``, the development machine's limits) nothing is
  measured again;
* every repeat is listed at the end of the run, passed or not, on GitHub as a warning of the job
  too, and the first run's recorded properties stay in the JUnit file as ``first_*``.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, Final

import pytest
from _pytest.runner import runtestprotocol

from tests.timing import STARVED_MS, TimingMiss, strict

MARKER: Final = "measured"


@dataclass(frozen=True, slots=True)
class Miss:
    """A starved miss: plain values, so that nothing of the failed test stays alive."""

    text: str
    waited_ms: float


@dataclass(frozen=True, slots=True)
class Repeat:
    nodeid: str
    first: Miss
    passed: bool


_MISS: Final = pytest.StashKey[Miss]()
_REPEATS: Final = pytest.StashKey[list[Repeat]]()


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(
    item: pytest.Item, call: pytest.CallInfo[None]
) -> Iterator[None]:  # the wrapped result goes through unchanged
    if call.when == "call" and call.excinfo is not None:
        error = call.excinfo.value
        if isinstance(error, TimingMiss) and (error.waited_ms or 0.0) >= STARVED_MS:
            item.stash[_MISS] = Miss(str(error).splitlines()[0], float(error.waited_ms or 0.0))
    return (yield)


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_protocol(item: pytest.Item, nextitem: pytest.Item | None) -> bool | None:
    if item.get_closest_marker(MARKER) is None or strict():
        return None  # pytest's own protocol
    hook = item.ihook
    hook.pytest_runtest_logstart(nodeid=item.nodeid, location=item.location)
    reports = _run(item, nextitem)
    first = item.stash.get(_MISS, None)
    if first is not None and all(r.passed for r in reports if r.when != "call"):
        item.user_properties[:] = [(f"first_{key}", v) for key, v in item.user_properties]
        reports = _run(item, nextitem)
        repeat = Repeat(item.nodeid, first, all(r.passed for r in reports))
        item.config.stash.setdefault(_REPEATS, []).append(repeat)
    for report in reports:
        hook.pytest_runtest_logreport(report=report)
    hook.pytest_runtest_logfinish(nodeid=item.nodeid, location=item.location)
    return True


def _run(item: pytest.Item, nextitem: pytest.Item | None) -> list[pytest.TestReport]:
    if _MISS in item.stash:
        del item.stash[_MISS]
    return runtestprotocol(item, log=False, nextitem=nextitem)


def pytest_terminal_summary(terminalreporter: Any, config: pytest.Config) -> None:
    repeats = config.stash.get(_REPEATS, [])
    if not repeats:
        return
    terminalreporter.section("measured again: the runner was short of CPU")
    for repeat in repeats:
        outcome = "passed" if repeat.passed else "FAILED"
        waited = f"an ordinary process waited {repeat.first.waited_ms:.1f} ms for the CPU"
        terminalreporter.write_line(f"{repeat.nodeid}: {outcome} the second time")
        terminalreporter.write_line(f"  first time ({waited}): {repeat.first.text}")
        if os.environ.get("GITHUB_ACTIONS") == "true":
            terminalreporter.write_line(
                f"::warning title=Measured again ({outcome})::{repeat.nodeid}: {waited}"
            )
