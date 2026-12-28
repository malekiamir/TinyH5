"""The memory session's command line, exercised on every macOS test run (contract 8.6, 8.8).

The CI ``memory-cap`` (Linux) and ``memory`` (macOS, Windows) jobs run only the ``memory``
tests, and the Linux and Windows jobs have not run: the repository has no remote (8.8, 11.2).
So this test, not marked ``memory``, runs :mod:`tests.system.session_main` with exactly the
command and environment those jobs give it (:func:`~tests.system.session_main.session_argv`,
:func:`~tests.system.session_main.session_env`, without ``systemd-run``) on a 3-jump step list
followed by the plot steps of M4 8.6 (plot 3 columns full-range, zoom 20x, build a histogram,
plot a 10^9-point column), the Milestone 5a steps of M5a 8.6 (export to CSV, image overview
and zoom, column statistics) and the Milestone 5b steps of M5b 8.6 (search whole file, pandas
table), and checks the session's pass rule, the plot and M5a checks
included, on its JSON; ``test_memory_session.py`` runs the 500 jumps and the 1 GB export. Here
the export step writes :data:`SHORT_EXPORT_ROWS` rows (about 13 MB, read back line by line in
the child) instead of the 1 GB file, so every local suite run exercises the step's whole path
without its gigabyte. macOS only: the local test suite runs here.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Final

import pytest

from tests.conftest import FixtureStore, require_free_disk
from tests.system.session_main import (
    DATASETS,
    M5A_STEPS,
    M5B_STEPS,
    MODULE,
    PLOT_STEPS,
    SEED,
    STEPS,
    export_free_needed,
    plot_column_step,
)
from tests.system.test_memory_session import (
    check_m5b_order,
    check_session,
    run_session,
    summary,
)

pytestmark = [
    pytest.mark.gui,
    pytest.mark.skipif(sys.platform != "darwin", reason="the local suite runs on macOS"),
]

#: Jumps of the short run (the step list's other steps stay as they are).
SHORT_JUMPS: Final = 3
#: Rows of the short run's CSV export of ``/series_1e9`` (about 13 MB).
SHORT_EXPORT_ROWS: Final = 1_000_000


@pytest.mark.measured
def test_the_session_command_runs_end_to_end(fixtures: FixtureStore, tmp_path: Path) -> None:
    """The CI jobs' child command (``python -m tests.system.session_main ...``) in the CI
    environment runs every step, writes a complete JSON and passes the session's rule."""
    require_free_disk(
        tmp_path, export_free_needed(SHORT_EXPORT_ROWS), what="the session's CSV export step"
    )
    result, proc = run_session(
        fixtures,
        tmp_path,
        jumps=SHORT_JUMPS,
        malloc=True,
        seed=SEED,
        export_rows=SHORT_EXPORT_ROWS,
    )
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
        *M5A_STEPS,
        *M5B_STEPS,
    ]
    assert result["export_rows"] == SHORT_EXPORT_ROWS
    assert result["datasets"] == [f"{f}:{p}" for f, p in DATASETS]
    for key in ("baseline", "files_open", "end", "watchdog", "budget", "latency_ms", "plot"):
        assert key in result, key
    assert [step["step"] for step in result["plot"]] == [*PLOT_STEPS, *M5A_STEPS, *M5B_STEPS]
    export = next(step for step in result["plot"] if step["step"] == M5A_STEPS[0])
    assert export["skipped"] is None, export  # the free disk was checked above
    assert export["lines"] == SHORT_EXPORT_ROWS + 1, export
    assert result["watchdog"]["stalls_longest"] == sorted(
        result["watchdog"]["stalls_longest"], key=lambda stall: -stall[0]
    )
    # the stall sampler ran through the steps, real-time on macOS and reading no UI stack
    # (watchdog_result; session_main's docstring: CI run 27)
    sampler = result["watchdog"]["sampler"]
    assert sampler["wakes"] >= result["steps_wall_s"] * 50, sampler  # every 10 ms, at least half
    assert sampler["realtime"] is True, sampler
    assert sampler["stacks"] is False, sampler
    # so did the heartbeat's two processes
    beat = result["watchdog"]["heartbeat"]
    assert beat["wakes"] >= result["steps_wall_s"] * 50, beat
    assert beat["answers"] == beat["wakes"], beat
    assert beat["realtime"] is True, beat
    for stall in result["watchdog"]["stalls_longest"]:
        assert len(stall) == 4, stall
        assert stall[3].startswith("sampler"), stall
        assert "UI at +" not in stall[3], stall
        assert "; heartbeat process" in stall[3], stall
        assert "; ordinary process" in stall[3], stall
    check_session(result, jumps=SHORT_JUMPS)  # the watchdog's limits need the 500-jump window


def test_the_5b_steps_follow_5a_and_only_the_plot_column_step_may_follow_them() -> None:
    """``check_m5b_order`` (the wave-4 review's finding 1): the session's own step list passes,
    and so does a ``--plot-column`` session's (``measure_m4``'s memory part appends
    ``plot_column_step()`` after the 5b steps); a 5b step missing, repeated, out of order or
    followed by another step fails."""
    names = [name for name, _step in STEPS]
    column = plot_column_step()[0]
    check_m5b_order(names)
    check_m5b_order([*names, column])
    bad = [
        names[:-1],
        [*names[:-2], names[-1], names[-2]],
        [*names, names[-1]],
        [*names, "jumps"],
        [*names[:-3], *names[-2:], names[-3]],
    ]
    for steps in bad:
        with pytest.raises(AssertionError):
            check_m5b_order(steps)
