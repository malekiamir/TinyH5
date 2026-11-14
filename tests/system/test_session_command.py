"""The memory session's command line, exercised on every macOS test run (contract 8.6, 8.8).

The CI ``memory-cap`` (Linux) and ``memory`` (macOS, Windows) jobs run only the ``memory``
tests, and the Linux and Windows jobs have not run: the repository has no remote (8.8, 11.2).
So this test, not marked ``memory``, runs :mod:`tests.system.session_main` with exactly the
command and environment those jobs give it (:func:`~tests.system.session_main.session_argv`,
:func:`~tests.system.session_main.session_env`, without ``systemd-run``) on a 3-jump step list
followed by the plot steps of M4 8.6 (plot 3 columns full-range, zoom 20x, build a histogram,
plot a 10^9-point column), and checks the session's pass rule, the plot checks included, on
its JSON; ``test_memory_session.py`` runs the 500 jumps. macOS only: the local test suite runs
here.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Final

import pytest

from tests.conftest import FixtureStore
from tests.system.session_main import DATASETS, MODULE, PLOT_STEPS, SEED
from tests.system.test_memory_session import check_session, run_session, summary

pytestmark = [
    pytest.mark.gui,
    pytest.mark.skipif(sys.platform != "darwin", reason="the local suite runs on macOS"),
]

#: Jumps of the short run (the step list's other steps stay as they are).
SHORT_JUMPS: Final = 3


def test_the_session_command_runs_end_to_end(fixtures: FixtureStore, tmp_path: Path) -> None:
    """The CI jobs' child command (``python -m tests.system.session_main ...``) in the CI
    environment runs every step, writes a complete JSON and passes the session's rule."""
    result, proc = run_session(fixtures, tmp_path, jumps=SHORT_JUMPS, malloc=True, seed=SEED)
    text = summary(result)
    sys.stdout.write(text + "\n")
    assert proc.returncode == 0, f"{text}\n{proc.stderr[-4000:]}"
    argv = result["runner"]["argv"]
    assert argv[1:3] == ["-m", MODULE], argv
    assert result["env"]["MallocLargeCache"] == "0"  # runtime.malloc_env("darwin") reached it
    assert result["env"]["TINYH5_CHILD_HOOK"] == "tests.guard:install"
    assert result["steps"] == [
        "show the six datasets",
        "jumps",
        "jump to the end of each dataset",
        *PLOT_STEPS,
    ]
    assert result["datasets"] == [f"{f}:{p}" for f, p in DATASETS]
    for key in ("baseline", "files_open", "end", "watchdog", "budget", "latency_ms", "plot"):
        assert key in result, key
    assert [step["step"] for step in result["plot"]] == list(PLOT_STEPS)
    assert result["watchdog"]["stalls_longest"] == sorted(
        result["watchdog"]["stalls_longest"], key=lambda stall: -stall[0]
    )
    check_session(result, jumps=SHORT_JUMPS)  # the watchdog's limits need the 500-jump window
