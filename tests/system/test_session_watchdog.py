"""The memory session's watchdog JSON and summary line (after 0.1.0), without a session.

CI's Windows memory session missed its gap limit twice in a row with almost no UI work in the
stall (CI runs 24 and 26), and its JSON named only the step and the overlapping jobs. The child
now runs ``tests.timing.StallSampler`` and the watchdog's diagnostics; these tests check that
every stall carries what the sampler saw, that a stall's tasks are kept whole (the UI labels
come after up to eight I/O labels), and that the summary line, which is the failure message,
names the longest stall.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from tests.system.session_main import watchdog_result
from tests.system.test_memory_session import LONGEST_TASKS, longest_brief

MS = 1_000_000


@dataclass
class FakeStall:
    at_ns: int  # the stall's end, as the watchdog records it
    duration_ms: float
    tasks: tuple[str, ...]


@dataclass
class FakeReport:
    stalls: list[FakeStall]
    interval_ms: int = 5
    ticks: int = 4_800
    p50_ms: float = 0.1
    p99_ms: float = 12.0
    p99_corrected_ms: float = 30.0
    max_ms: float = 99.0
    max_gap_ms: float = 104.0


@dataclass
class FakeSampler:
    wakes: list[tuple[int, float]] = field(default_factory=list)
    stacks: list[tuple[int, int, str]] = field(default_factory=list)
    cpu: list[tuple[int, int]] = field(default_factory=list)
    read_stacks: bool = False
    realtime: bool = True


@dataclass
class FakeBeat:
    wakes: list[tuple[int, float]] = field(default_factory=list)
    answers: list[tuple[int, float]] = field(default_factory=list)
    realtime: bool = True


#: Twelve tasks, as a stall under ``diagnostics`` lists them: the collector's passes and the
#: I/O thread's share, eight I/O jobs, then the UI thread's parts.
TASKS = (
    "GC gen0 0.6 ms (0 collected; tinyh5-io)",
    "I/O busy 96.0 ms (400 jobs; longest 1.0 ms)",
    *(f"burst /groups/dense_5000/item_{i:04d}" for i in range(8)),
    "UI I/O results 0.7 ms",
    "UI cells 0.2 ms",
)


def test_every_stall_carries_what_the_sampler_saw() -> None:
    long = FakeStall(at_ns=1_000 * MS, duration_ms=100.0, tasks=TASKS)
    short = FakeStall(at_ns=2_000 * MS, duration_ms=50.0, tasks=("plot scan /table",))
    sampler = FakeSampler(
        wakes=[(950 * MS, 2.0), (1_005 * MS, 3.5)],  # none from 1,950 to 2,010 ms
        stacks=[(960 * MS, 900 * MS, "view.py:399 paintEvent < qt_compat.py:160 exec")],
        cpu=[(895 * MS, 10 * MS), (1_002 * MS, 50 * MS)],
        read_stacks=True,
    )
    beat = FakeBeat(
        wakes=[(940 * MS, 0.2), (1_004 * MS, 0.3)],
        answers=[(940 * MS, 58.0), (1_004 * MS, 0.1)],
    )

    def step_of(at_ns: int) -> str:
        return "jumps" if at_ns < 1_500 * MS else "plot 3 columns full-range"

    w = watchdog_result(FakeReport([short, long]), 7, step_of, sampler, beat)

    seen_long = (
        "sampler late max 3.5 ms; UI thread CPU 40 ms of 107; "
        "UI at +60 ms: view.py:399 paintEvent < qt_compat.py:160 exec; "
        "heartbeat process late max 0.3 ms; ordinary process late max 58.0 ms"
    )
    seen_short = "sampler: no wake-up; heartbeat process: no wake-up; ordinary process: no answer"
    assert w["stalls"] == [
        [50.0, ["plot scan /table"], seen_short],
        [100.0, list(TASKS), seen_long],
    ]
    assert w["stalls_longest"] == [
        [100.0, "jumps", list(TASKS), seen_long],
        [50.0, "plot 3 columns full-range", ["plot scan /table"], seen_short],
    ]
    assert w["max_gap_by_step"] == {"jumps": 100.0, "plot 3 columns full-range": 50.0}
    assert w["sampler"] == {"wakes": 2, "late_max_ms": 3.5, "stacks": True, "realtime": True}
    assert w["heartbeat"] == {
        "wakes": 2,
        "late_max_ms": 0.3,
        "realtime": True,
        "answers": 2,
        "ordinary_late_max_ms": 58.0,
    }
    assert (w["stall_count"], w["ticks"], w["max_gap_ms"], w["p99_corrected_ms"]) == (
        7,
        4_800,
        104.0,
        30.0,
    )


def test_a_window_without_wake_ups_says_so() -> None:
    stall = FakeStall(at_ns=1_000 * MS, duration_ms=60.0, tasks=())
    w = watchdog_result(
        FakeReport([stall]),
        1,
        lambda _at: "jumps",
        FakeSampler(realtime=False),
        FakeBeat(realtime=False),
    )
    seen = "sampler: no wake-up; heartbeat process: no wake-up; ordinary process: no answer"
    assert w["stalls_longest"] == [[60.0, "jumps", [], seen]]
    assert w["heartbeat"] == {
        "wakes": 0,
        "late_max_ms": None,
        "realtime": False,
        "answers": 0,
        "ordinary_late_max_ms": None,
    }
    assert w["sampler"] == {"wakes": 0, "late_max_ms": None, "stacks": False, "realtime": False}


def test_the_summary_names_the_longest_stall_and_what_the_sampler_saw() -> None:
    seen = "sampler late max 2.0 ms; UI thread CPU 0 ms of 630"
    w = {
        "stalls_longest": [
            [624.9, "plot 3 columns full-range", list(TASKS), seen],
            [99.2, "export 1 GB to CSV", [], "sampler: no wake-up"],
        ]
    }
    quoted = ", ".join(TASKS[:LONGEST_TASKS])
    assert longest_brief(w) == (
        f", the longest 624.9 ms in 'plot 3 columns full-range' ({quoted}; {seen})"
    )


def test_the_summary_reads_a_json_from_before_the_sampler() -> None:
    old = {"stalls_longest": [[682.1, "export 1 GB to CSV", ["plot view /series_1e9"]]]}
    assert (
        longest_brief(old)
        == ", the longest 682.1 ms in 'export 1 GB to CSV' (plot view /series_1e9)"
    )
    no_tasks = {"stalls_longest": [[45.0, "jumps", [], "sampler: no wake-up"]]}
    assert (
        longest_brief(no_tasks) == ", the longest 45.0 ms in 'jumps' (no task; sampler: no wake-up)"
    )
    assert longest_brief({"stalls_longest": []}) == ""
    assert longest_brief({}) == ""
