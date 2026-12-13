"""``scripts/measure_m5b.py`` without measuring (Milestone 5b contract 8.8, W3-C's row):
``--render-only`` on a results folder built here (every part's JSON in the shapes the parts
write) is byte-identical when run twice, places its block after Milestone 5a's end marker and
notes, keeps the hand-written *Milestone 5b notes* on a re-render, reports strict misses as
misses (never relaxed), renders parts that did not run, skipped files and part errors, and
``--clean`` removes measurement and part files. The script's pure helpers (the skip ratios, the
soak's slope, the cancel points) and its worker step probe (on zoo.h5, in this process) are
checked too, and importing the script loads no Qt and nothing of ``tinyh5`` (the spawned worker
imports it: its start hook and the spawn's main module).

No Qt and no worker are started: the render reads only the JSON.
"""

from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

_REPO = Path(__file__).resolve().parents[1]
_SCRIPTS_DIR = str(_REPO / "scripts")
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

import measure_m5b as m5b  # noqa: E402  (needs scripts/ on sys.path)
from measure_m2 import Machine  # noqa: E402
from measure_m3 import PartData  # noqa: E402

from tests.conftest import FixtureStore  # noqa: E402

SCRIPT = _REPO / "scripts" / "measure_m5b.py"
DOC_HEAD = """# TinyH5 performance

Milestone 1-4 text.

<!-- measure_m5a.py: begin (generated; edits between the markers are overwritten) -->

# TinyH5 performance (Milestone 5a: image, statistics, export)

Milestone 5a numbers.

<!-- measure_m5a.py: end -->

## Milestone 5a notes

Hand-written Milestone 5a notes.
"""
DOC_TAIL = """
# A later section

Kept as it is.
"""
NOTES = f"{m5b.NOTES_HEADING}\n\nHand-written Milestone 5b notes.\n"


# =============================================================================================
# a results folder in the parts' shapes
# =============================================================================================
def _dog(gap: float = 9.5, p99: float = 1.2) -> dict[str, Any]:
    return {"ticks": 400, "max_gap_ms": gap, "p99_corrected_ms": p99, "stalls": []}


def _machine(swap: float = 2704.0, load: float = 2.3) -> dict[str, float]:
    return {"swap_before": swap, "swap_after": swap + 4.0, "load_before": load, "load_after": load}


def _part(name: str, data: dict[str, Any], **extra: Any) -> dict[str, Any]:
    part = {
        "part": name,
        "timings": [],
        "facts": {"qt platform": "offscreen", "qt version": "6.9.3"},
        "data": data,
        "rss_peak": 188_000_000,
        "worker_rss": None,
        "errors": [],
        "skipped": None,
        "seconds": 31.0,
        "machine": _machine(),
    }
    part.update(extra)
    return part


def _search(
    links: int,
    ui_ms: float,
    *,
    groups: int = 204,
    hits: int = 0,
    parts: int = 0,
    skip_ms: float = 0.0,
    walk_ms: float | None = None,
    stopped: str | None = None,
    first_ms: float | None = None,
    objects: int = 64,
) -> dict[str, Any]:
    walk = ui_ms - 2.0 if walk_ms is None else walk_ms
    return {
        "query": "x",
        "attr_names": False,
        "attr_values": False,
        "parts": parts,
        "first_ms": first_ms if first_ms is not None else ui_ms,
        "outcome": "done",
        "links": links,
        "groups": groups,
        "objects": objects,
        "errors": 0,
        "hits": hits,
        "stopped": stopped,
        "ui_ms": ui_ms,
        "worker_ms": ui_ms - 1.5,
        "links_s": round(links / (ui_ms / 1e3), 1),
        "steps": parts + 1,
        "walk_ms": walk,
        "skip_ms": skip_ms,
        "max_skip_ms": skip_ms / 4 if skip_ms else 0.0,
        "max_step_ms": 130.0,
        "median_step_ms": 105.0,
    }


def _cancel(ms: float, current: str = "/wide") -> dict[str, Any]:
    return {"outcome": "cancelled", "ms": ms, "parts": 3, "current": current}


def _page(ms: float, at: str = "after part 1") -> dict[str, Any]:
    return {
        "outcome": "answered",
        "ms": ms,
        "at": at,
        "current": "/wide",
        "names": 10_000,
        "search_after_page": True,
    }


def _search_data() -> dict[str, Any]:
    old = [_search(400_268, 1_700.0, parts=16, skip_ms=300.0, walk_ms=1_690.0)] * 3
    b1 = [_search(400_268, 1_800.0, parts=17, skip_ms=380.0, walk_ms=1_790.0, hits=400)] * 3
    attrs = {
        key: {
            "names": [_search(5_156, 96.0, groups=5_022, hits=55, objects=122)] * 3,
            "attr_names": [_search(5_156, 130.0, groups=5_022, hits=424, objects=122)] * 3,
            "attr_values": [_search(5_156, 139.0, groups=5_022, hits=448, objects=122)] * 3,
        }
        for key in ("zoo", "wide_group", "pandas_store")
    }
    old_points = {"plan": [_cancel(0.9, "")] * 5} | {
        f"after part {k}": [_cancel(3.3 * k + 3.0)] * 5 for k in range(1, 10)
    }
    wide_points = {"plan": [_cancel(0.9, "")] * 5} | {
        f"{9 * k} ms after sending": [_cancel(1.2, "")] * 5 for k in range(1, 10)
    }
    return {
        "files": {
            "old_style": {"bytes": 48_703_992, "seconds": 1.6, "free_before": 7.0e9},
            "dense": {"bytes": 13_071_379, "seconds": 1.9, "free_before": 7.0e9},
        },
        "walk_inprocess": {
            "old_style": [{"links": 400_268, "groups": 204, "events": 400_268, "ms": 1_347.0}],
            "dense": [{"links": 400_268, "groups": 204, "events": 400_268, "ms": 7_778.0}],
        },
        "throughput": {
            "zoo": [_search(5_156, 95.4, groups=5_022)] * 3,
            "wide_group": [_search(21_096, 93.5, groups=1_028)] * 3,
            "pandas_store": [_search(203, 8.3, groups=30)] * 3,
            "old_style": old,
            "dense": [_search(400_268, 5_692.0, parts=52, skip_ms=300.0, walk_ms=5_690.0)] * 3,
        },
        "b1": b1,
        "b1_inprocess": {
            "worker": [{**b1[0], "mdc_max": 4 * 2**20, "links_s": 136_000.0}] * 3,
            "default": [{**b1[0], "mdc_max": 32 * 2**20, "links_s": 238_000.0}] * 3,
        },
        "cap": [_search(11_261, 103.0, groups=1_028, hits=10_000, stopped="results")] * 3,
        "attrs": attrs,
        "watchdog": [["search old_style", _dog()], ["search B1", _dog(11.0, 1.5)]],
        "cancel": {"old_style": old_points, "wide_group": wide_points},
        "page": {
            "old_style": [_page(80.0)] * 5,
            "wide_group": [_page(29.0, "9 ms after sending")] * 5,
        },
    }


def _palette_data() -> dict[str, Any]:
    built = {
        "masks_ms": 213.0,
        "firsts": [10.0, 9.9, 10.3, 10.1, 9.8, 10.0, 10.2, 9.9, 10.0, 10.1],
        "completes": {"t": 71.7, "te": 40.0, "tem": 30.0, "temp": 26.4, "c00012": 14.2},
        "t_complete_ms": 71.7,
        "long": {"long": [9.2, 19.7], "/long/long": [9.1, 23.2], "/g": [8.8, 241.0]},
        "turns": [8.0, 8.1, 8.9, 7.9] * 30,
        "masked": 202_004,
        "lease_bytes": 4_849_664,
    }
    unbuilt = {
        "first_ms": 10.5,
        "complete_ms": 294.0,
        "turns": [8.0, 8.4, 8.2] * 12,
        "masks_complete": True,
    }
    return {
        "files": {"names": {"bytes": 23_028_120, "seconds": 1.3, "free_before": 7.0e9}},
        "masks_4096_ms": [3.8] * 12,
        "prefilter_ms": {
            "name": {"t": [0.69] * 7, "temp": [0.48] * 7},
            "path": {"t": [1.07] * 7, "temp": [0.84] * 7},
        },
        "arena": {"names": 200_000, "nodes": 50_000},
        "tree": {"loaded": m5b.PALETTE_LOADED, "load_ms": 920.0},
        "built": [built] * 3,
        "unbuilt": [unbuilt] * 3,
        "watchdog": [["palette typing", _dog(27.9, 16.7)]],
    }


def _settings_data() -> dict[str, Any]:
    return {
        "budget": {
            "set_total_ms": [14.4, 12.2, 15.8],
            "commit_ms": [15.1, 12.7, 16.3],
            "filled": [858_587_136] * 3,
            "freed": [751_500_000] * 3,
            "block_limit_hi": 858_993_459,
            "block_limit_lo": 107_374_182,
            "worker_follow_ms": 18.7,
            "worker_budget_ok": True,
            "gauge_follow_ms": 18.7,
        },
        "move_ms": [5.2, 4.3, 5.5],
        "clear": [{"ms": 2.4, "files_left": 0, "text": "Cleared 3.0 MB."}] * 3,
    }


def _tables_data() -> dict[str, Any]:
    keys = list(m5b.PANDAS_KEYS)
    return {
        "keys": keys,
        "plan_ms": {key: [3.0 + i * 0.3] * 3 for i, key in enumerate(keys)},
        "plans": {
            key: {"kind": "pandas_frame", "rows": 1_000, "columns": 2, "sources": 1} for key in keys
        },
        "read": {
            key: [
                {
                    "table_ms": 10.0,
                    "table_bytes": 4_000_000,
                    "raw_ms": 7.0,
                    "raw_bytes": 4_000_000,
                    "rows": 10_000,
                    "sources": 4,
                }
            ]
            * 3
            for key in m5b.READ_KEYS
        },
        "first_tiles": {
            key: [
                {
                    "first_ms": 11.6,
                    "filled_ms": 14.2,
                    "phase": "ready",
                    "rows": 10_000,
                    "columns": 6,
                }
            ]
            * 3
            for key in m5b.TILE_KEYS
        },
    }


def _soak_data(minutes: float = 10.0, slope: float = 0.12) -> dict[str, Any]:
    samples = [[10.0 * i, 94_000_000 + int(slope * 1e6 * i / 6)] for i in range(61)]
    return {
        "minutes": minutes,
        "seconds": minutes * 60.0,
        "rss_before_warmup": 67_000_000,
        "samples": samples,
        "slope_mb_min": slope,
        "cycles": 1_900,
        "searches": 5_700,
        "search_failures": 0,
        "plans": 24_700,
        "plan_errors": 1_900,
        "pid_unchanged": True,
    }


def results_parts() -> dict[str, dict[str, Any]]:
    """Every part's JSON as the parts write it (``PartData.to_json``)."""
    search = _part("search", _search_data())
    search["facts"].update(
        {
            "worker start hook": m5b.STEP_PROBE,
            "worker Qt modules": "none",
            "worker pid unchanged": "yes",
        }
    )
    return {
        "generate": _part("generate", {"files": _search_data()["files"]}, rss_peak=0),
        "search": search,
        "palette": _part("palette", _palette_data()),
        "settings": _part("settings", _settings_data()),
        "tables": _part("tables", _tables_data()),
        "soak": _part("soak", _soak_data()),
    }


def machine_json() -> dict[str, Any]:
    return {
        "lines": [
            "* macOS 26.3 (Darwin 25.3.0), arm64; CPU: Apple M1 (8 cores); RAM: 8.0 GB.",
            "* Python 3.12.11, h5py 3.16.0, HDF5 2.0.0, numpy 2.5.4, PySide6-Essentials 6.9.3.",
            "* Load average when the run started: 2.79 / 2.36 / 2.54 (1 / 5 / 15 min).",
        ],
        "swap": [["before the run", "2,704 MB used of 4,096 MB"]],
        "generated": [],
        "date": "2026-11-24",
        "seconds": 900.0,
    }


def write_results(folder: Path, parts: dict[str, dict[str, Any]]) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "machine.json").write_text(json.dumps(machine_json()), encoding="utf-8")
    for name, part in parts.items():
        (folder / f"{name}.json").write_text(json.dumps(part), encoding="utf-8")
    return folder


def render_only(results: Path, doc: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), "--render-only", "--results", str(results),
         "--doc", str(doc)],
        cwd=_REPO, capture_output=True, text=True, timeout=120, check=False,
    )  # fmt: skip


def rendered(parts: dict[str, dict[str, Any]], runs: int = 7) -> str:
    """The section rendered in this process (``render``)."""
    results = {name: PartData.from_json(copy.deepcopy(part)) for name, part in parts.items()}
    args = m5b.parse_args(["--runs", str(runs)])
    return m5b.render(results, Machine(**machine_json()), args)


def targets(text: str) -> str:
    """The targets table of a rendered section."""
    return text.split("## Milestone 5b targets", 1)[1].split("\n## ", 1)[0]


def target_row(text: str, start: str) -> str:
    rows = [line for line in targets(text).splitlines() if line.startswith(f"| {start}")]
    assert len(rows) == 1, (start, rows)
    return rows[0]


# =============================================================================================
# the render
# =============================================================================================
def test_render_only_is_byte_identical_twice_and_goes_after_milestone_5a(tmp_path: Path) -> None:
    results = write_results(tmp_path / "results", results_parts())
    doc = tmp_path / "PERFORMANCE.md"
    doc.write_text(DOC_HEAD + DOC_TAIL, encoding="utf-8")
    first = render_only(results, doc)
    assert first.returncode == 0, first.stderr[-3000:]
    once = doc.read_bytes()
    second = render_only(results, doc)
    assert second.returncode == 0, second.stderr[-3000:]
    assert doc.read_bytes() == once
    text = once.decode("utf-8")
    assert text.startswith(DOC_HEAD.rstrip("\n"))
    assert text.endswith(DOC_TAIL)
    begin, end = text.index(m5b.BEGIN_MARK), text.index(m5b.END_MARK)
    assert (
        text.index("Hand-written Milestone 5a notes.")
        < begin
        < end
        < text.index("# A later section")
    )
    assert text.count(m5b.BEGIN_MARK) == text.count(m5b.END_MARK) == 1
    block = text[begin:end]
    assert m5b.TITLE in block
    assert "**misses**" not in block
    assert "Errors in this Milestone 5b run" not in block
    # the printed section is the written one
    assert block.split("\n", 2)[2].strip() in first.stdout


def test_a_rerender_keeps_the_milestone_5b_notes(tmp_path: Path) -> None:
    parts = results_parts()
    results = write_results(tmp_path / "results", parts)
    doc = tmp_path / "PERFORMANCE.md"
    doc.write_text(DOC_HEAD, encoding="utf-8")
    assert render_only(results, doc).returncode == 0
    text = doc.read_text("utf-8")
    doc.write_text(text.rstrip("\n") + "\n\n" + NOTES, encoding="utf-8")
    parts["settings"]["data"]["move_ms"] = [7.0, 7.0, 7.0]
    write_results(results, parts)
    assert render_only(results, doc).returncode == 0
    again = doc.read_text("utf-8")
    assert again.endswith(NOTES)
    assert again.count(m5b.BEGIN_MARK) == 1
    assert "median 7.00 ms, max 7.00 ms (n 3)" in again
    assert "median 5.20 ms, max 5.50 ms (n 3)" not in again
    assert again.index(m5b.END_MARK) < again.index(NOTES.split("\n", maxsplit=1)[0])


def test_write_section_without_milestone_5a_appends_and_replaces(tmp_path: Path) -> None:
    doc = tmp_path / "doc.md"
    m5b.write_section(doc, "# Section one\n")
    assert doc.read_text("utf-8") == f"{m5b.BEGIN_MARK}\n\n# Section one\n\n{m5b.END_MARK}\n"
    doc.write_text("# Other\n\ntext\n", encoding="utf-8")
    m5b.write_section(doc, "# Section two")
    m5b.write_section(doc, "# Section three")
    text = doc.read_text("utf-8")
    assert text == f"# Other\n\ntext\n\n{m5b.BEGIN_MARK}\n\n# Section three\n\n{m5b.END_MARK}\n"


def test_every_target_row_meets_on_good_numbers() -> None:
    text = rendered(results_parts())
    table = [line for line in targets(text).splitlines() if line.startswith("| ")]
    verdicts = [line.rsplit("|", 2)[1].strip() for line in table[1:]]
    assert verdicts, table
    assert set(verdicts) <= {"meets", "reported"}, [r for r in table if "misses" in r]
    assert verdicts.count("meets") >= 22
    for heading in (
        "## Milestone 5b machine", "## Milestone 5b method", "## Milestone 5b measurement files",
        "## Whole-file search", "## Search cancel and a tree page during a search",
        "## Command palette", "## Settings", "## pandas tables", "## Idle-worker soak",
        "## Milestone 5b parts",
    ):  # fmt: skip
        assert heading in text
    assert "Not run." not in text
    assert "No part logged an ERROR record" in text
    # the soak ran its 10 minutes: a verdict, not "reported"
    assert target_row(text, "Idle-worker question").endswith("| meets |")
    # B1's two skip ratios and the match count are shown
    b1 = target_row(text, "Search throughput B1")
    assert "Σ skips ≤ 21.2 % of the walk time" in b1
    assert "400 matches" in b1
    assert "| `/fixed` | pandas_frame | 1,000 | 2 | 1 |" in text
    worker_cap = target_row(text, "B1 in process (`search_scan`, a part after every step), 4 MiB")
    assert "136,000 links/s" in worker_cap
    assert worker_cap.endswith("| reported |")
    assert "measure_m5b:install_step_probe" in text


def _set_in(node: Any, path: tuple[str, ...], value: object) -> None:
    """Set ``value`` at ``path`` below ``node``; ``"*"`` steps into every run of a list."""
    key, rest = path[0], path[1:]
    if isinstance(node, list):
        targets = range(len(node)) if key == "*" else [int(key)]
        for i in targets:
            if rest:
                node[i] = copy.deepcopy(node[i])
                _set_in(node[i], rest, value)
            else:
                node[i] = value
        return
    if rest:
        _set_in(node[key], rest, value)
    else:
        node[key] = value


def _set(parts: dict[str, dict[str, Any]], path: tuple[str, ...], value: object) -> None:
    _set_in(parts[path[0]]["data"], path[1:], value)


@pytest.mark.parametrize(
    ("path", "value", "row"),
    [
        (
            ("search", "throughput", "wide_group"),
            [_search(21_096, 1_000.5, groups=1_028)],
            "Search complete, real worker",
        ),
        (
            ("search", "attrs", "zoo", "names"),
            [_search(5_156, 500.5, hits=55)],
            "Search complete: `zoo.h5` “a”, names",
        ),
        (
            ("search", "attrs", "zoo", "attr_values"),
            [_search(5_156, 1_000.5, hits=448)],
            "Search complete: `zoo.h5` “a”, with attribute",
        ),
        (
            ("search", "attrs", "zoo", "names"),
            [_search(5_156, 320.0, hits=55, first_ms=300.5)],
            "First search part after submit",
        ),
        (
            ("search", "cancel", "old_style", "after part 9"),
            [_cancel(200.5)] * 5,
            "Search cancel → reply, real child, old-style",
        ),
        (
            ("search", "cancel", "wide_group", "plan"),
            [_cancel(1.0)] * 4 + [{"outcome": "finished first", "parts": 0}] * 11,
            "Search cancel → reply, real child, ci",
        ),
        (
            ("search", "throughput", "old_style"),
            [_search(400_268, 2_001.4, parts=16, skip_ms=300.0)],
            "Walk throughput, old-style",
        ),
        (
            ("search", "throughput", "dense"),
            [_search(400_268, 13_343.0, parts=52, skip_ms=300.0)],
            "Walk throughput, dense",
        ),
        (
            ("search", "b1"),
            [_search(400_268, 2_670.0, parts=17, skip_ms=380.0, hits=400)],
            "Search throughput B1",
        ),
        (
            ("search", "b1"),
            [_search(400_268, 1_800.0, parts=17, skip_ms=900.0, walk_ms=1_790.0, hits=400)],
            "Search throughput B1",
        ),
        (
            ("search", "b1"),
            [_search(400_268, 1_800.0, parts=17, skip_ms=380.0, hits=399)],
            "Search throughput B1",
        ),
        (("search", "page", "wide_group"), [_page(50.5)] * 5, "Better-priority job"),
        (("search", "page", "wide_group"), [_page(10.0)] * 4, "Better-priority job"),
        (("palette", "masks_4096_ms"), [8.1] * 12, "Palette masks:"),
        (("palette", "prefilter_ms", "path", "t"), [3.1] * 7, "Palette arena prefilter"),
        (("palette", "built", "0", "turns"), [8.0] * 10 + [16.1], "Palette turn"),
        (("palette", "unbuilt", "*", "turns"), [10.1] * 400, "Palette turn"),
        (("palette", "built", "1", "firsts"), [10.0, 50.1], "Palette first results"),
        (("palette", "built", "*", "t_complete_ms"), 251.0, "Palette complete ranking"),
        (("palette", "built", "*", "masks_ms"), 500.5, "Palette masks complete"),
        (("palette", "unbuilt", "*", "complete_ms"), 750.5, "Palette “t” typed at once"),
        (("palette", "unbuilt", "1", "first_ms"), 50.1, "Palette “t” typed at once"),
        (("settings", "budget", "set_total_ms"), [50.5, 51.0, 12.0], "Budget change"),
        (("settings", "budget", "commit_ms"), [50.5], "Budget commit"),
        (("settings", "budget", "worker_follow_ms"), 1_000.5, "The worker's budget"),
        (("settings", "budget", "worker_budget_ok"), False, "The worker's budget"),
        (("settings", "move_ms"), [500.5], "Cache folder move"),
        (
            ("settings", "clear"),
            [{"ms": 2.0, "files_left": 1, "text": "Cleared 2.0 MB."}],
            "Clear Cache…",
        ),
        (("tables", "plan_ms", "/variants/tz_fixed"), [20.5] * 3, "Table plan"),
        (
            ("tables", "first_tiles", "/table"),
            [{"first_ms": 300.5, "filled_ms": 310.0, "phase": "ready", "rows": 1, "columns": 1}],
            "Table first tiles: `/table`",
        ),
        (("soak", "slope_mb_min"), 1.01, "Idle-worker question"),
        (("soak", "pid_unchanged"), False, "Idle-worker question"),
        (("search", "watchdog"), [["search B1", _dog(100.5, 2.0)]], "UI heartbeat"),
    ],
)
def test_strict_misses_are_reported_as_misses(
    path: tuple[str, ...], value: object, row: str
) -> None:
    parts = results_parts()
    _set(parts, path, value)
    line = target_row(rendered(parts), row)
    assert line.endswith("| **misses** |"), line


def test_a_short_soak_and_a_failed_search_are_reported_not_judged() -> None:
    parts = results_parts()
    parts["soak"]["data"] = _soak_data(minutes=1.0, slope=15.9)
    failed = {"query": "x", "outcome": "failed", "error": "WorkerCrashed", "ui_ms": 3.0}
    parts["search"]["data"]["throughput"]["wide_group"] = [
        _search(21_096, 93.0, groups=1_028),
        failed,
    ]
    text = rendered(parts)
    soak = target_row(text, "Idle-worker question")
    assert soak.endswith("| reported |")
    assert "a 1-minute run" in soak
    wide = target_row(text, "Search complete, real worker")
    assert "1 of 2 runs failed" in wide
    assert wide.endswith("| **misses** |")


def test_missing_parts_skips_and_errors_render(tmp_path: Path) -> None:
    text = rendered({"tables": results_parts()["tables"]})
    assert text.count("Not run.") >= 5
    assert "Not run (`--only soak`" in text
    full = results_parts()
    search = full["search"]
    for key in ("old_style", "dense"):
        search["data"]["throughput"].pop(key)
        search["data"]["files"].pop(key)
        search["facts"][f"skipped {key}"] = f"`{key}.h5` not generated: 1.5 GiB free"
    search["data"].pop("b1")
    search["data"]["walk_inprocess"].clear()
    search["data"]["cancel"].pop("old_style")
    search["data"]["page"].pop("old_style")
    full["palette"]["errors"] = ["tinyh5.ui.palette.popup: something failed"]
    full.pop("generate")
    text = rendered(full)
    for key in ("old-style", "dense"):
        assert target_row(text, f"Walk throughput, {key}").endswith("| not run |")
    assert target_row(text, "Search throughput B1").endswith("| not run |")
    assert "* `old_style.h5` not generated: 1.5 GiB free." in text
    assert "## Errors in this Milestone 5b run" in text
    assert "* `palette`: tinyh5.ui.palette.popup: something failed" in text
    results = write_results(tmp_path / "results", full)
    done = render_only(results, tmp_path / "doc.md")
    assert done.returncode == 1  # a part reported errors
    assert "part palette reported errors" in done.stderr
    assert m5b.BEGIN_MARK in (tmp_path / "doc.md").read_text("utf-8")


def test_render_only_needs_its_results(tmp_path: Path) -> None:
    done = subprocess.run(
        [sys.executable, str(SCRIPT), "--render-only", "--results", str(tmp_path),
         "--no-write"],
        cwd=_REPO, capture_output=True, text=True, timeout=120, check=False,
    )  # fmt: skip
    assert done.returncode != 0
    assert "machine.json" in done.stderr
    with pytest.raises(SystemExit):
        m5b.parse_args(["--runs", "0"])
    with pytest.raises(SystemExit):
        m5b.parse_args(["--soak-minutes", "0"])
    args = m5b.parse_args(["--only", "search,soak", "--soak-minutes", "1"])
    assert (args.only, args.soak_minutes, args.runs) == ("search,soak", 1.0, 7)


def test_clean_removes_measurement_part_and_folder_files(tmp_path: Path) -> None:
    work = tmp_path / "work"
    (work / "search").mkdir(parents=True)
    (work / "search" / "links_old.h5").write_bytes(b"x")
    (work / "elsewhere").mkdir()
    (work / "elsewhere" / "names_200k.h5").write_bytes(b"x")
    (work / "elsewhere" / "big.csv.123-4.tinyh5-part").write_bytes(b"x")
    (work / "elsewhere" / ".tinyh5-write-test-77").write_bytes(b"x")
    (work / "elsewhere" / "keep.txt").write_bytes(b"x")
    (work / "app").mkdir()
    m5b.clean_work(work)
    assert not (work / "search").exists()
    assert not (work / "app").exists()
    assert sorted(p.name for p in (work / "elsewhere").iterdir()) == ["keep.txt"]


# =============================================================================================
# the contract's constants and the pure helpers
# =============================================================================================
def test_parts_files_and_limits_are_the_contracts() -> None:
    assert m5b.PARTS == ("generate", "search", "palette", "settings", "tables", "soak")
    assert sorted(m5b.OPTIONAL_PARTS) == ["soak"]
    assert m5b.M5A_END_MARK == "<!-- measure_m5a.py: end -->"
    assert m5b.TITLE == "# TinyH5 performance (Milestone 5b: search, palette, settings, adapters)"
    assert (m5b.LINKS, m5b.LINK_FILE_LINKS, m5b.B1_HITS, m5b.QUERY_B1) == (
        400_000, 400_268, 400, "*999",
    )  # fmt: skip
    assert m5b.FREE_MIN == 2 * 2**30
    assert m5b.FILES["old_style"].args == ("earliest", 400_000)
    assert m5b.FILES["dense"].args == ("latest", 400_000)
    assert "track_order=False" in m5b.FILES["dense"].script
    assert m5b.GENERATED == ("old_style", "dense")
    assert (m5b.SOAK_MINUTES, m5b.SOAK_SAMPLE_S, m5b.SOAK_SLOPE_MB_MIN) == (10.0, 10, 1.0)
    assert (m5b.CANCEL_POINTS, m5b.MIN_TIMED) == (10, 5)
    # 8.4's strict local limits
    assert (m5b.WIDE_COMPLETE_MS, m5b.ZOO_COMPLETE_MS, m5b.ZOO_ATTRS_COMPLETE_MS) == (
        1_000.0, 500.0, 1_000.0,
    )  # fmt: skip
    assert (m5b.FIRST_PART_MS, m5b.CANCEL_MS, m5b.PAGE_MS) == (300.0, 200.0, 50.0)
    assert (m5b.OLD_WALK_LINKS_S, m5b.B1_LINKS_S, m5b.DENSE_WALK_LINKS_S) == (
        200_000.0, 150_000.0, 30_000.0,
    )  # fmt: skip
    assert m5b.B1_SKIP_FRACTION == 0.5
    assert (m5b.MASKS_MS, m5b.TURN_MAX_MS, m5b.TURN_MEDIAN_MS) == (8.0, 16.0, 10.0)
    assert (m5b.FIRST_RESULTS_MS, m5b.T_COMPLETE_MS, m5b.MASKS_COMPLETE_MS) == (50.0, 250.0, 500.0)
    assert m5b.UNBUILT_COMPLETE_MS == 750.0
    assert (m5b.SET_TOTAL_MS, m5b.MOVE_MS, m5b.PLAN_MS, m5b.FIRST_TILES_MS) == (
        50.0, 500.0, 20.0, 300.0,
    )  # fmt: skip
    assert m5b.PALETTE_LOADED == 202_004


def test_pandas_keys_come_from_the_manifest(fixtures: FixtureStore, tmp_path: Path) -> None:
    """The ci manifest names the 13 pandas groups the constant lists (wave 1-0's
    ``pandas_groups``); a folder without a manifest falls back to the constant."""
    fixtures.path("pandas_store", "pandas_store.h5")  # generated, with its manifest entry
    assert m5b.pandas_keys(fixtures.root) == m5b.PANDAS_KEYS
    assert tuple(sorted(m5b.PANDAS_KEYS)) == m5b.PANDAS_KEYS
    assert m5b.pandas_keys(tmp_path) == m5b.PANDAS_KEYS  # no manifest
    manifest = {"fixtures": {"pandas_store": {"info": {"pandas_groups": {"/b": "x", "/a": "y"}}}}}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    assert m5b.pandas_keys(tmp_path) == ("/a", "/b")


def test_skip_fractions_slope_and_triggers() -> None:
    assert m5b.skip_fractions({"walk_ms": 1_000.0, "skip_ms": 250.0}) == (0.25, 250.0 / 750.0)
    assert m5b.skip_fractions({"walk_ms": None, "skip_ms": 1.0}) is None
    assert m5b.skip_fractions({}) is None
    samples = [[60.0 * i, 100e6 + 2e6 * i] for i in range(5)]  # +2 MB per minute
    slope = m5b.rss_slope_mb_min(samples)
    assert slope is not None
    assert abs(slope - 2.0) < 1e-9
    assert m5b.rss_slope_mb_min(samples[:1]) is None
    assert m5b.rss_slope_mb_min([[5.0, 1.0], [5.0, 2.0]]) is None
    parts = m5b._triggers(12, 1_000.0)
    assert parts[0] == ("plan", 0.0)
    assert parts[1:] == [("part", float(k)) for k in range(1, 10)]
    delays = m5b._triggers(0, 100.0)
    assert len(delays) == 10
    assert all(kind == "delay" and 0 < ms <= 81.0 for kind, ms in delays[1:])
    assert [m5b._trigger_label(t) for t in (parts[0], parts[3], delays[2])] == [
        "plan", "after part 3", "18 ms after sending",
    ]  # fmt: skip
    steps = [[100.0, 0.0, 30_000], [110.0, 10.0, 60_000], [90.0, 20.0, 90_000]]
    summary = m5b.step_summary(steps)
    assert summary == {
        "steps": 3,
        "walk_ms": 300.0,
        "skip_ms": 30.0,
        "max_skip_ms": 20.0,
        "max_step_ms": 110.0,
        "median_step_ms": 100.0,
    }
    assert m5b.step_summary([]) == {}


# =============================================================================================
# the worker step probe and the script's imports
# =============================================================================================
def test_the_step_probe_logs_every_step_of_a_search(
    fixtures: FixtureStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The start hook the search part gives its worker, run here: every ``search_step`` is
    logged with its wall time, the walk's restart skip and the links walked; the line is
    written when the search closes; the undo restores ``search_scan``."""
    from tinyh5.core.budget import MemoryBudget
    from tinyh5.core.filehandle import LocalH5File
    from tinyh5.services import search_scan
    from tinyh5.services.search_types import SearchSpec

    monkeypatch.delenv(m5b.STEP_LOG_ENV, raising=False)
    real = (search_scan.search_step, search_scan.close_search)
    m5b.install_step_probe()  # no log named: nothing is wrapped
    assert (search_scan.search_step, search_scan.close_search) == real
    log = tmp_path / "steps.jsonl"
    undo = m5b._install_step_probe(log)
    try:
        assert search_scan.search_step is not real[0]
        budget = MemoryBudget(256 * 2**20)
        handle = LocalH5File(fixtures.path("zoo", "zoo.h5"), budget)
        handle.open()
        with handle:
            state = search_scan.plan_search(handle, SearchSpec(77, "temp", False, False), budget)
            steps = 0
            try:
                while True:
                    steps += 1
                    more = search_scan.search_step(
                        state,
                        handle,
                        check=lambda: None,
                        better_waiting=lambda: False,
                        others_waiting=lambda: True,  # rule (b): steps end after 50 ms
                    )
                    if not more:
                        break
                done = search_scan.search_result(state)
            finally:
                search_scan.close_search(state)
    finally:
        undo()
    assert (search_scan.search_step, search_scan.close_search) == real
    logged = m5b.read_step_log(log)
    assert list(logged) == [77]
    assert len(logged[77]) == steps
    assert all(ms >= 0.0 and skip >= 0.0 for ms, skip, _links in logged[77])
    assert logged[77][-1][2] == done.links
    assert m5b.read_step_log(tmp_path / "missing.jsonl") == {}
    assert m5b.read_step_log(None) == {}


def test_importing_the_script_loads_no_qt_and_nothing_of_tinyh5() -> None:
    """The spawned worker imports the script (as the spawn's main module and through its start
    hook), and its PING must report no Qt module (M4 rule): at module level the script imports
    only the standard library and the earlier measure scripts."""
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]); import measure_m5b; "
        "print(sorted({m.split('.')[0] for m in sys.modules if m.startswith(('PySide6', "
        "'shiboken6', 'tinyh5', 'h5py', 'numpy', 'pyqtgraph'))}))"
    )
    done = subprocess.run(
        [sys.executable, "-c", code, _SCRIPTS_DIR],
        cwd=_REPO, capture_output=True, text=True, timeout=120, check=False,
    )  # fmt: skip
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.strip() == "[]"
