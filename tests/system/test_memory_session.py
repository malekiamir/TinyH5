"""The scripted memory session (contract 8.6; PROMPT 7) in a fresh interpreter.

The test runs :mod:`tests.system.session_main` (the real ``MainWindow`` and services offscreen,
``MemoryBudget(256 MiB)``, 500 seeded jumps round-robin over G3's six datasets, then the end of
each) with the command and environment of :func:`~tests.system.session_main.session_argv` and
:func:`~tests.system.session_main.session_env`, and asserts on the JSON the child writes:

* Σ peaks ≤ Σ baselines + 1.15 × budget over the UI process and the worker (the tighter
  reading of PROMPT 7, D-16). Peaks are the OS's own per-process peak counters read at the end
  while both processes live: macOS ``ri_lifetime_max_phys_footprint``, Linux ``VmHWM`` (reset at
  the baseline), Windows ``peak_wset`` (:mod:`tests.system.peakmem`) [TS3]. The wave-3b gate
  measured Σ peaks − Σ baselines = 0.276-0.283 × budget in 5 sessions here (74.2-75.9 MB).
* The event loop during the steps: max gap ≤ ``scenario_max_gap_ms()`` and p99* ≤
  ``scenario_p99_ms()`` (8.4's scenario limits; ``TINYH5_STRICT_TIMING=1`` for the strict ones),
  for a window of at least 1,000 ticks as every scenario's [S4].
* The worker's pid unchanged, no ``WorkerCrashed`` (no state after the first ``ready``), a clean
  shutdown, the budget never ``over_limit``, no ``ERROR`` from a ``tinyh5`` logger in the child,
  every dataset shown and every jump ended in "filled" or the designed error state.
* The plot steps (M4 contract 8.6, :func:`check_plot`): each ends in phase "ready" with no
  budget refusal in this process (any account) and no ``PlotService.failed``; the three
  ``/table`` fields plotted complete from the I/O thread's scan ("262,144 rows"); the zoom 20x
  (span ratio 19.5) drawn exactly; the histogram of ``value`` exact with 100 bins summing to
  262,144; ``/series_1e9`` complete from a worker scan and exact after its zoom; after the switch
  to ``/contig_200g`` the worker's step jobs gone within 3 s with its pid unchanged. The wave-3b
  gate measured Σ peaks − Σ baselines = 0.597-0.621 × budget with these steps (M3's three alone:
  0.276-0.283 ×).
* The Milestone 5a steps (M5a 8.6, :func:`check_m5a`), with the same rule (no budget refusal,
  no failure of the plot, image, statistics or export service, the worker's pid unchanged):
  "export 1 GB to CSV" wrote exactly 1,037,615,190 bytes [EX2] (a shorter ``export_rows`` run:
  one line per row plus the header), announced them with 5.3's done notice, left no part file,
  deleted the file and kept the worker's footprint within its value before the export + 64 MB
  (8.4); it may be skipped for want of free disk (3 GiB on the work folder's volume, 13 L-4),
  which fails the session only when ``TINYH5_REQUIRE_EXPORT_STEP=1`` (the CI memory jobs);
  "image overview and zoom" built ``/sparse``'s overview in the worker and drew the detail of
  its written chunk (512, 64) at 8 data pixels per device pixel from the I/O thread; "column
  statistics" ended with ``id``, ``value`` and ``ts`` exact.
* The Milestone 5b steps (M5b 8.6, :func:`check_m5b`), with the same rule (no budget refusal,
  no service failure, the worker's pid unchanged): "search whole file" searched wide_group.h5
  for "c00" through the Search Results pane and stopped at the 10,000-result cap (11,261 links
  in 1,028 groups) with the pane's lease within 8 MiB; the child's search lease was released
  (PING's ``read_scratch`` with the file still open: after the search at most its value before
  Return, 0 when no step job lives); with the file closed the worker's used bytes (PING) were
  back at most at their value before the step; "pandas table" showed pandas_store.h5
  ``/table``'s 10,000 rows, paged
  down 20 times and painted the plot of ``value`` against the frame's index. The worker's
  footprint at the session's end is at most its footprint after step 1 + 64 MB (3.10: a miss
  reopens idle-worker recycling).
* With ``TINYH5_EXPECT_MEMORY_CAP`` set (the CI ``memory-cap`` job runs pytest inside a
  ``systemd-run --scope -p MemoryMax=768M -p MemorySwapMax=0`` scope), the cgroup's
  ``memory.max`` equals it and ``memory.events`` reports no OOM kill.

``TINYH5_SESSION_MALLOC=0`` runs the child without ``runtime.malloc_env()`` (the ``memory-cap``
job runs the session both ways to record Linux ``VmHWM`` and ``memory.peak`` with and without
the glibc variables, 11.3 #2); ``TINYH5_SESSION_SEED`` changes the seed. The JSON is copied to
``memory-session-{platform}-{malloc|nomalloc}.json`` in ``TINYH5_SESSION_JSON_DIR`` (CI uploads
it; default: the test's temp folder) with the parent's swap, load and free disk before and
after. Wall time about 40 s per session with the 1 GB export (25 s for M4's steps [TS4]).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Final

import pytest

from tests.conftest import FixtureStore, free_disk_bytes
from tests.system.session_main import (
    BUDGET_MIB,
    DATASETS,
    EXPORT_BYTES,
    EXPORT_ROWS,
    EXPORT_WORKER_GROWTH_MAX,
    HIST_BINS,
    HIST_COUNT,
    HIST_FIELD,
    IMAGE_ZOOM,
    JUMPS,
    LEAVE_TO,
    LEAVE_WAIT_S,
    LIMIT_FACTOR,
    M5A_STEPS,
    M5B_STEPS,
    PLOT_COLUMN_STEP,
    PLOT_COLUMNS,
    PLOT_STEPS,
    REQUIRE_EXPORT_ENV,
    SEARCH_FILE,
    SEED,
    TABLE_COLUMN,
    TABLE_FILE,
    TABLE_KEY,
    WORKER_GROWTH_MAX,
    session_argv,
    session_env,
)
from tests.timing import TimingMiss, scenario_max_gap_ms, scenario_p99_ms, strict

pytestmark = [pytest.mark.memory, pytest.mark.gui, pytest.mark.slow, pytest.mark.measured]

REPO: Final = Path(__file__).resolve().parents[2]
#: Longest run of one session (about 25 s here; CI runners are 2-3x slower).
SESSION_TIMEOUT_S: Final = 600
#: Tasks of the longest stall that the summary line quotes.
LONGEST_TASKS: Final = 6
EXPECT_CAP_ENV: Final = "TINYH5_EXPECT_MEMORY_CAP"
MALLOC_SWITCH_ENV: Final = "TINYH5_SESSION_MALLOC"
SEED_ENV: Final = "TINYH5_SESSION_SEED"
JSON_DIR_ENV: Final = "TINYH5_SESSION_JSON_DIR"
#: The fixture of each file the session opens (Milestone 5b's steps 11-12 add two).
FIXTURE_OF: Final = {
    "huge_sparse.h5": "huge_sparse",
    "huge_contig.h5": "huge_contig",
    "big_table.h5": "big_table",
    SEARCH_FILE: "wide_group",
    TABLE_FILE: "pandas_store",
}
#: Step 11 on wide_group.h5 (gate 2 (b)): the cap's 10,000 results after 11,261 links in
#: 1,028 groups.
SEARCH_RESULTS: Final = 10_000
SEARCH_LINKS: Final = 11_261
SEARCH_GROUPS: Final = 1_028
#: Step 12: pandas_store.h5 ``/table``'s rows.
TABLE_ROWS: Final = 10_000
#: A measuring window's minimum tick count for the scenario limits (M2 8.3 [S4]).
MIN_TICKS: Final = 1_000
#: Worker states that mean it died or could not start (8.6: no ``WorkerCrashed``).
BAD_WORKER_STATES: Final = frozenset({"restarting", "unavailable", "stopped"})


def fixtures_root(fixtures: FixtureStore) -> Path:
    """The folder holding the session's three fixture files (generated on first use)."""
    roots = {fixtures.path(fixture, name).parent for name, fixture in FIXTURE_OF.items()}
    assert len(roots) == 1, roots
    return roots.pop()


#: The header line of step 5's CSV (row numbers and the column's name).
EXPORT_HEADER: Final = "row,series_1e9"
#: The routes of a detail region that read the stored pixels (step 6: the I/O thread's).
IO_ROUTE: Final = "io"


def machine(folder: Path | None = None) -> dict[str, Any]:
    """Swap in use, the load average and the free disk of ``folder``'s volume (8.4: reported
    with every timed run; 8.6: the export step's disk check)."""
    out: dict[str, Any] = {"time": time.strftime("%H:%M:%S")}
    if folder is not None:
        out["free_disk_gb"] = round(free_disk_bytes(folder) / 2**30, 2)
    try:
        import psutil

        out["swap_used_mb"] = round(psutil.swap_memory().used / 1e6, 1)
    except Exception:
        out["swap_used_mb"] = None
    try:
        out["load"] = [round(x, 2) for x in os.getloadavg()]
    except (AttributeError, OSError):  # Windows
        out["load"] = None
    return out


def run_session(
    fixtures: FixtureStore,
    tmp_path: Path,
    *,
    jumps: int,
    malloc: bool,
    seed: int = SEED,
    export_rows: int = EXPORT_ROWS,
) -> tuple[dict[str, Any], subprocess.CompletedProcess[str]]:
    """Run the child with the CI command and environment; returns its JSON and the process."""
    out = tmp_path / "session.json"
    argv = session_argv(
        out,
        fixtures_root(fixtures),
        tmp_path / "work",
        jumps=jumps,
        seed=seed,
        export_rows=export_rows,
    )
    before = machine(tmp_path)
    t0 = time.perf_counter()
    proc = subprocess.run(
        argv,
        cwd=REPO,
        env=session_env(malloc=malloc),
        capture_output=True,
        text=True,
        timeout=SESSION_TIMEOUT_S,
        check=False,
    )
    wall = time.perf_counter() - t0
    output = (
        f"exit {proc.returncode} after {wall:.1f} s\n{proc.stdout[-3000:]}\n{proc.stderr[-6000:]}"
    )
    assert out.exists(), output
    result: dict[str, Any] = json.loads(out.read_text(encoding="utf-8"))
    result["runner"] = {
        "argv": argv,
        "rc": proc.returncode,
        "wall_s": round(wall, 2),
        "before": before,
        "after": machine(tmp_path),
        "malloc_env": malloc,
        "strict": strict(),
        "parent_cgroup": _parent_cgroup(),
    }
    out.write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")
    return result, proc


def _parent_cgroup() -> dict[str, Any] | None:
    from tests.system.peakmem import cgroup_memory

    return cgroup_memory()


def sums(result: dict[str, Any]) -> tuple[int, int, int]:
    """(Σ baselines, Σ peaks, limit) in bytes over the UI process and the worker."""
    base, end = result["baseline"], result["end"]
    baselines = base["ui"]["current"] + base["worker"]["current"]
    peaks = end["ui"]["peak"] + end["worker"]["peak"]
    limit = baselines + int(LIMIT_FACTOR * result["budget_bytes"])
    return baselines, peaks, limit


def summary(result: dict[str, Any]) -> str:
    """One paragraph for the report (and for a failure message)."""
    if "end" not in result or "baseline" not in result:
        return f"incomplete session: errors {result.get('errors')}"
    baselines, peaks, limit = sums(result)
    budget = result["budget_bytes"]
    base, end = result["baseline"], result["end"]
    w = result.get("watchdog", {})
    run = result.get("runner", {})
    return (
        f"session (seed {result['seed']}, {result['jumps']} jumps, malloc env "
        f"{run.get('malloc_env')}): baselines UI {base['ui']['current'] / 1e6:.1f} + worker "
        f"{base['worker']['current'] / 1e6:.1f} = {baselines / 1e6:.1f} MB; peaks UI "
        f"{end['ui']['peak'] / 1e6:.1f} + worker {end['worker']['peak'] / 1e6:.1f} = "
        f"{peaks / 1e6:.1f} MB; limit {limit / 1e6:.1f} MB; peaks - baselines "
        f"{(peaks - baselines) / 1e6:.1f} MB = {(peaks - baselines) / budget:.3f} x budget; "
        f"budget max used {result['budget']['max_used'] / 1e6:.1f} MB; watchdog max gap "
        f"{w.get('max_gap_ms')} ms, p99* {w.get('p99_corrected_ms')} ms, {w.get('stall_count')} "
        f"stalls{longest_brief(w)}; steps {result.get('steps_wall_s')} s, child "
        f"{result.get('wall_s')} s; swap "
        f"{run.get('before', {}).get('swap_used_mb')} -> {run.get('after', {}).get('swap_used_mb')}"
        f" MB, load {run.get('before', {}).get('load')} -> {run.get('after', {}).get('load')}; "
        f"free disk {run.get('before', {}).get('free_disk_gb')} -> "
        f"{run.get('after', {}).get('free_disk_gb')} GiB; {_export_brief(result)}; "
        f"{_m5b_brief(result)}; cgroup {result.get('cgroup')}"
    )


def longest_brief(watchdog: dict[str, Any]) -> str:
    """The longest stall in a few words (the summary line, so a failure message names it): its
    step, its first tasks and what the stall sampler saw of it (``session_main.watchdog_result``;
    CI runs 24 and 26's Windows misses showed the gap and its step only)."""
    longest = watchdog.get("stalls_longest") or []
    if not longest:
        return ""
    stall = longest[0]
    tasks = ", ".join(str(task) for task in stall[2][:LONGEST_TASKS]) if len(stall) > 2 else ""
    seen = f"; {stall[3]}" if len(stall) > 3 else ""
    return f", the longest {stall[0]} ms in {stall[1]!r} ({tasks or 'no task'}{seen})"


def _export_brief(result: dict[str, Any]) -> str:
    """Step 5 in a few words (the summary line)."""
    step = next((s for s in result.get("plot", ()) if s.get("step") == M5A_STEPS[0]), None)
    if step is None:
        return "no export step"
    if step.get("skipped"):
        return f"export skipped ({step['skipped']})"
    return (
        f"export {step.get('rows', 0):,} rows: {step.get('bytes')} B in {step.get('seconds')} s "
        f"({step.get('mb_per_s')} MB/s)"
    )


def _m5b_brief(result: dict[str, Any]) -> str:
    """Steps 11-12 and the worker's growth in a few words (the summary line)."""
    steps = {s.get("step"): s for s in result.get("plot", ())}
    search, table = steps.get(M5B_STEPS[0]), steps.get(M5B_STEPS[1])
    parts: list[str] = []
    if search is not None:
        parts.append(
            f"search {search.get('links')} links in {search.get('elapsed_ms')} ms, "
            f"{search.get('matches')} matches ({search.get('stopped')}), pane lease "
            f"{search.get('lease_max')} B, worker used "
            f"{search.get('worker_before', {}).get('used')} -> "
            f"{search.get('worker_after', {}).get('used')} B, child read_scratch "
            f"{search.get('worker_opened', {}).get('scratch')} -> "
            f"{search.get('worker_done', {}).get('scratch')} B (live steps "
            f"{search.get('worker_done', {}).get('steps_live')})"
        )
    if table is not None:
        parts.append(
            f"table first tiles {table.get('first_tiles_ms')} ms, plot painted "
            f"{table.get('plot_painted_ms')} ms"
        )
    try:
        first, end = worker_growth(result)
        parts.append(f"worker {first / 1e6:.1f} MB after step 1 -> {end / 1e6:.1f} MB at the end")
    except (KeyError, StopIteration, TypeError):
        parts.append("worker growth unknown")
    return "; ".join(parts)


def check_session(result: dict[str, Any], *, jumps: int) -> None:
    """The pass rule of 8.6 on one session's JSON."""
    text = summary(result)
    assert result["errors"] == [], f"{text}\n{result['errors']}"
    assert result.get("logged_error_count") == 0, result.get("logged_errors")
    assert result["clean_shutdown"] is True, text
    assert result.get("work_left") == [], result.get("work_left")  # 13 L-4
    # every dataset shown, every jump "filled" or the designed error state
    outcomes: dict[str, dict[str, int]] = result["outcomes"]
    assert set(outcomes) == {f"{f}:{p}" for f, p in DATASETS}, outcomes
    done = sum(n for o in outcomes.values() for k, n in o.items() if k.startswith("jump:"))
    ends = sum(n for o in outcomes.values() for k, n in o.items() if k.startswith("end:"))
    assert (done, ends) == (jumps, len(DATASETS)), outcomes
    for name, kinds in outcomes.items():
        phases = {k.split(":", 1)[1] for k in kinds}
        assert phases <= {"ready", "error"}, (name, kinds)
    for key in result.get("fatal", {}):  # the designed error states only
        assert key.startswith("ChunkTooLargeError"), result["fatal"]
    # the worker lived through the session
    assert result["worker_pid_start"] == result["worker_pid_end"], text
    states = result["worker_states"]
    assert not BAD_WORKER_STATES & set(states), states
    # the budget held
    assert result["budget"]["over_limit_seen"] == [], result["budget"]
    # memory: PROMPT 7's formula
    _baselines, peaks, limit = sums(result)
    assert peaks <= limit, text
    # responsiveness during the session: the scenario limits need a window of at least
    # MIN_TICKS ticks [S4] (the 500 jumps give about 4,800; a 3-jump run about 230)
    w = result["watchdog"]
    assert w["ticks"] > 0, text
    check_plot(result)
    check_m5a(result)
    check_m5b(result)
    # a hard cap (CI memory-cap): the scope is capped as expected and nothing was OOM-killed
    cap = os.environ.get(EXPECT_CAP_ENV, "").strip()
    if cap:
        cgroup = result.get("cgroup") or {}
        assert cgroup.get("max") == int(cap), cgroup
        assert cgroup.get("events", {}).get("oom_kill", 0) == 0, cgroup
        parent = result["runner"].get("parent_cgroup") or {}
        assert parent.get("events", {}).get("oom_kill", 0) == 0, parent
    # last: a miss of a starved runner is measured again, and hides no other failure
    missed = w["max_gap_ms"] > scenario_max_gap_ms() or w["p99_corrected_ms"] > scenario_p99_ms()
    if w["ticks"] >= MIN_TICKS and missed:
        raise TimingMiss(text, w.get("longest_waited_ms"))


def check_plot(result: dict[str, Any]) -> None:
    """The plot steps' rule (8.6) on one session's JSON: every plot step ran, ended ready and
    met no budget refusal and no plot failure; each step's own outcome as listed in the module
    docstring."""
    names = [name for name in result["steps"] if name in PLOT_STEPS]
    assert names == list(PLOT_STEPS), result["steps"]
    steps = {step["step"]: step for step in result["plot"]}
    assert list(steps)[: len(PLOT_STEPS)] == list(PLOT_STEPS), list(steps)
    for name, step in steps.items():
        brief = {k: v for k, v in step.items() if k not in ("ui_footprint", "worker_footprint")}
        assert step["refusals"] == {}, (name, brief)
        assert step["failures"] == [], (name, brief)
        assert step.get("phase", "ready") == "ready", (name, brief)
        assert step["worker_pid"] == result["worker_pid_start"], (name, brief)
    plot3, zoom, hist, series = (steps[name] for name in PLOT_STEPS)
    # 1. three compressed fields in one dataset scan, complete
    assert plot3["selection_count"] == len(PLOT_COLUMNS), plot3
    assert plot3["ys"] == list(PLOT_COLUMNS), plot3
    assert plot3["approximate"] is False, plot3
    assert plot3["status"] == f"{HIST_COUNT:,} rows", plot3
    assert plot3["flow"] in ("io_scan", "worker_scan", "cached"), plot3
    # 2. 0.743^10 = 1/19.6 of the span, every series drawn exactly
    assert 19.0 <= zoom["span_ratio"] <= 20.0, zoom
    assert zoom["exact"] == [True] * len(PLOT_COLUMNS), zoom
    assert "every value drawn" in zoom["status"], zoom
    # 3. the histogram of `value`: the exact snapshot, 100 bins, every row
    assert hist["chart"] == "histogram", hist
    assert (hist["bins_chosen"], hist["bins"]) == (HIST_BINS, HIST_BINS), hist
    assert hist["count_sum"] == HIST_COUNT, hist
    assert hist["status"] == f"{HIST_COUNT:,} values in {HIST_BINS:,} bins · 0 NaN skipped", (
        HIST_FIELD,
        hist,
    )
    # 4. /series_1e9: a worker scan, complete, exact after the zoom; leaving ends its jobs
    assert series["flow"] == "worker_scan", series
    assert series["approximate"] is False, series
    assert series["status"] == "1,000,000,000 rows", series
    assert series["files_open_max"] >= 1, series  # its progress messages arrived
    assert series["zoom"]["exact"] == [True], series
    assert 19.0 <= series["zoom"]["span_ratio"] <= 20.0, series
    assert series["leave_flow"] == "constant", (LEAVE_TO, series)
    assert series["worker_steps_after_leave"] == 0, series
    assert series["leave_s"] <= LEAVE_WAIT_S, series
    assert series["pid_unchanged"] is True, series


def check_m5a(result: dict[str, Any]) -> None:
    """The Milestone 5a steps' rule (8.6) on one session's JSON: steps 5-7 ran after M4's, each
    without a budget refusal or a service failure (:func:`check_plot`'s loop covers every
    recorded step) and each with its own outcome as listed in the module docstring."""
    names = [name for name in result["steps"] if name in M5A_STEPS]
    assert names == list(M5A_STEPS), result["steps"]
    steps = {step["step"]: step for step in result["plot"]}
    for name in M5A_STEPS:
        assert name in steps, (name, list(steps))
    export, image, stats = (steps[name] for name in M5A_STEPS)
    brief = {k: v for k, v in export.items() if k not in ("ui_footprint", "worker_footprint")}
    # 5. the export (or its recorded skip for want of free disk)
    rows = int(result.get("export_rows", EXPORT_ROWS))
    assert export["rows"] == rows, brief
    if export["skipped"]:
        required = os.environ.get(REQUIRE_EXPORT_ENV, "").strip() == "1"
        assert not required, f"{REQUIRE_EXPORT_ENV}=1 and the export was skipped: {brief}"
    else:
        assert export["started"] is True, brief
        assert export["failure_boxes"] == [], brief
        assert export["notice"] == export["notice_expected"], brief
        assert export["header"] == EXPORT_HEADER, brief
        if rows == EXPORT_ROWS:
            assert export["bytes"] == EXPORT_BYTES, brief
        if "lines" in export:
            assert export["lines"] == rows + 1, brief
        assert export["part_files"] == [], brief
        assert export["deleted"] is True, brief
        before = export["worker_before"]["current"]
        assert export["worker_samples"] >= 1, brief
        assert export["worker_current_max"] <= before + EXPORT_WORKER_GROWTH_MAX, brief
        peak_before = export["worker_before"]["peak"]
        peak_after = export["worker_after"]["peak"]
        assert peak_after <= max(peak_before, before + EXPORT_WORKER_GROWTH_MAX), brief
    # 6. /sparse: the worker's overview, then the I/O thread's detail of its written chunks
    assert image["phase"] == "ready", image
    assert image["flow"] == "worker_build", image
    assert "Overview" not in image["status_complete"], image
    detail = image["detail"]
    assert detail is not None, image
    assert detail["kr"] <= IMAGE_ZOOM, image
    assert detail["kc"] <= IMAGE_ZOOM, image
    assert image["routes"], image
    assert all(route == IO_ROUTE for route, _bytes in image["routes"]), image
    assert image["no_room"] is False, image
    assert "(mean)" in image["status"] or "every pixel drawn" in image["status"], image
    # 7. three columns of big_table, exact
    assert [r["label"] for r in stats["rows"]] == list(PLOT_COLUMNS), stats
    assert all(r["phase"] == "exact" for r in stats["rows"]), stats
    assert all(r["rows_done"] == r["rows_total"] == HIST_COUNT for r in stats["rows"]), stats
    assert stats["pane_visible"] is True, stats


def worker_growth(result: dict[str, Any]) -> tuple[int, int]:
    """(the worker's footprint after step 1, at the end) in bytes (3.10)."""
    first = next(s for s in result["samples"] if s.get("tag") == "datasets_shown")
    return int(first["worker"]["current"]), int(result["end"]["worker"]["current"])


def check_m5b_order(names: Sequence[str]) -> None:
    """Steps 11-12 come right after Milestone 5a's last step, each once, followed by nothing
    but the optional :data:`PLOT_COLUMN_STEP` (``--plot-column``, which ``measure_m4``'s memory
    sessions add)."""
    steps = list(names)
    assert [name for name in steps if name in M5B_STEPS] == list(M5B_STEPS), steps
    first = steps.index(M5B_STEPS[0])
    assert first > 0, steps
    assert steps[first - 1] == M5A_STEPS[-1], steps
    assert steps[first : first + len(M5B_STEPS)] == list(M5B_STEPS), steps
    assert set(steps[first + len(M5B_STEPS) :]) <= {PLOT_COLUMN_STEP}, steps


def check_m5b(result: dict[str, Any]) -> None:
    """The Milestone 5b steps' rule (8.6) on one session's JSON: steps 11-12 ran after
    Milestone 5a's, without a budget refusal or a service failure (:func:`check_plot`'s loop
    covers every recorded step); the search stopped at the 10,000-result cap with the pane's
    lease within 8 MiB; with its file still open the child's ``read_scratch`` after the search
    was at most its value before Return, and 0 when no step job lived (its search lease
    released); once its file was closed the worker's used bytes were back at most where they
    were before the step; the table's first tiles, its 20
    pages and its plot of ``value`` against the index painted; and the worker's footprint at
    the end within its footprint after step 1 + :data:`WORKER_GROWTH_MAX` (3.10)."""
    check_m5b_order(result["steps"])
    steps = {step["step"]: step for step in result["plot"]}
    for name in M5B_STEPS:
        assert name in steps, (name, list(steps))
    search, table = (steps[name] for name in M5B_STEPS)
    brief = {k: v for k, v in search.items() if k not in ("ui_footprint", "worker_footprint")}
    # 11. the cap, the pane's lease, the child's lease
    assert search["searched_file"] == SEARCH_FILE, brief
    assert (search["search_phase"], search["stopped"]) == ("done", "results"), brief
    assert search["matches"] == search["rows"] == SEARCH_RESULTS, brief
    assert (search["links"], search["groups"], search["errors"]) == (
        SEARCH_LINKS,
        SEARCH_GROUPS,
        0,
    ), brief
    assert 0 < search["lease_max"] <= search["lease_cap"], brief
    assert search["lease_end"] <= search["lease_cap"], brief
    assert search["lease_after_close"] == 0, brief
    # the child's search lease: read_scratch with the file still open, before Return and
    # after the SearchDone (like with like: the idle close of earlier files cannot hide it)
    opened, done = search["worker_opened"], search["worker_done"]
    assert opened["ok"], brief
    assert done["ok"], brief
    assert done["scratch"] <= opened["scratch"], brief
    if done["steps_live"] == 0:
        assert done["scratch"] == 0, brief
    before, after = search["worker_before"], search["worker_after"]
    assert before["ok"], brief
    assert after["ok"], brief
    assert after["files"] <= before["files"], brief
    assert after["used"] <= before["used"], brief
    # 12. the table, its pages and its plot of `value` against the frame's index
    tbrief = {k: v for k, v in table.items() if k not in ("ui_footprint", "worker_footprint")}
    assert (table["grid_phase"], table["table_rows"]) == ("ready", TABLE_ROWS), tbrief
    assert table["row_after_pages"] > 0, tbrief
    assert table["series"] == [TABLE_COLUMN], tbrief
    assert table["x"] == f"{TABLE_KEY}/table", tbrief  # the table's index field
    assert table["plot_phase"] in ("coarse", "scanning", "ready"), tbrief
    assert table["first_tiles_ms"] > 0, tbrief
    assert table["plot_painted_ms"] > 0, tbrief
    # 3.10: no idle-worker recycling, while the worker grows by at most 64 MB in a session
    first, end = worker_growth(result)
    assert end <= first + WORKER_GROWTH_MAX, (first, end, WORKER_GROWTH_MAX)


def save_artifact(result_path: Path, *, malloc: bool) -> Path | None:
    """Copy the session JSON to ``TINYH5_SESSION_JSON_DIR`` (CI uploads ``memory-session-*``);
    a session measured again keeps the first one's beside it (``...-first.json``)."""
    target = os.environ.get(JSON_DIR_ENV, "").strip()
    if not target:
        return None
    folder = Path(target)
    folder.mkdir(parents=True, exist_ok=True)
    name = f"memory-session-{sys.platform}-{'malloc' if malloc else 'nomalloc'}.json"
    if (folder / name).exists():
        (folder / name).replace(folder / name.replace(".json", "-first.json"))
    shutil.copyfile(result_path, folder / name)
    return folder / name


def test_memory_session(fixtures: FixtureStore, tmp_path: Path, record_property: Any) -> None:
    """500 jumps and the ends of G3's datasets at 256 MiB stay within PROMPT 7's memory
    formula, responsive, with one worker and a clean shutdown."""
    malloc = os.environ.get(MALLOC_SWITCH_ENV, "1").strip() != "0"
    seed = int(os.environ.get(SEED_ENV, str(SEED)))
    result, proc = run_session(fixtures, tmp_path, jumps=JUMPS, malloc=malloc, seed=seed)
    save_artifact(tmp_path / "session.json", malloc=malloc)
    text = summary(result)
    sys.stdout.write(text + "\n")
    if "end" in result:
        baselines, peaks, limit = sums(result)
        for key, value in (
            ("sum_baselines_mb", round(baselines / 1e6, 1)),
            ("sum_peaks_mb", round(peaks / 1e6, 1)),
            ("limit_mb", round(limit / 1e6, 1)),
            ("margin_x_budget", round((peaks - baselines) / result["budget_bytes"], 3)),
            ("max_gap_ms", result["watchdog"]["max_gap_ms"]),
            ("p99_corrected_ms", result["watchdog"]["p99_corrected_ms"]),
        ):
            record_property(f"memory_session_{key}", value)
        try:  # 3.10 / 11.3 #1: the worker's growth over the session
            first, end = worker_growth(result)
        except (KeyError, StopIteration, TypeError):
            pass
        else:
            record_property("memory_session_worker_after_step1_mb", round(first / 1e6, 1))
            record_property("memory_session_worker_end_mb", round(end / 1e6, 1))
            record_property("memory_session_worker_growth_mb", round((end - first) / 1e6, 1))
    assert proc.returncode == 0, f"{text}\n{proc.stderr[-4000:]}"
    assert "Traceback" not in proc.stderr, proc.stderr[-4000:]
    assert result["budget_mib"] == BUDGET_MIB
    check_session(result, jumps=JUMPS)
