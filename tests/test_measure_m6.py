"""``scripts/measure_m6.py`` and the kept head of ``scripts/measure_m1.py`` (Milestone 6
contract 8.1, W3-B's row; 4.7, 4.11).

* ``--render-only`` on a results folder built here (every part's JSON in the shapes the parts
  write) is byte-identical when run twice, puts its block at the very top of the report and
  keeps everything else, the hand-written *Milestones 1-5 in brief* after its end marker too.
* The three ``startup`` launches carry the labels of 4.11.
* ``targets`` finds every ``TARGET_ROWS`` row in the real ``docs/PERFORMANCE.md``.
* A block inserted at the top survives ``measure_m1.kept_head`` (and a real ``measure_m1``
  write with its measurements replaced by fakes).
* Misses keep "**misses**" (quoted target rows, size limits, the bundle check).

Also: the start-up measurement on a fake app (log parsing, the re-exec of the terminal launch,
self-test reports checked with ``ship.smoke.check_report``), CI's reports, the target of a
bundle, the marker handling, and that importing the script loads no Qt and nothing of
``tinyh5``. No build, no Qt and no TinyH5 process is started.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import struct
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path
from typing import Any

import pytest

_REPO = Path(__file__).resolve().parents[1]
_SCRIPTS_DIR = str(_REPO / "scripts")
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

import measure_m1 as m1  # noqa: E402  (needs scripts/ on sys.path)
import measure_m6 as m6  # noqa: E402
from measure_m3 import PartData  # noqa: E402
from ship import meta, smoke  # noqa: E402

SCRIPT = _REPO / "scripts" / "measure_m6.py"
REAL_DOC = _REPO / "docs" / "PERFORMANCE.md"
VERSION = meta.project_version()

M1_PART = f"""{m1.TITLE}

Milestone 1 text.

## Full profile: `wide_group.h5` with 2,000,004 links

| Action | Fixture | Target | Cold (median) | Warm (median) | read_scratch reserved | Result |
|---|---|---|---|---|---|---|
| `/wide` first page (1,000 links) | wide_group (full) | < 300 ms | 9.29 ms | 8 ms | — | meets |

## Notes

Hand-written Milestone 1 notes.

<!-- measure_m2.py: begin (generated; edits between the markers are overwritten) -->

# TinyH5 performance (Milestone 2: browse)

## Milestone 2 targets

| Target (PROMPT.md 7, contract 8.4) | Threshold | Measured (median of runs) | Result |
|---|---|---|---|
| Open any file and show the root (request → root rows painted) | < 1 s | 19.0 ms | meets |
| Expand the 2M-child group: first page painted | < 300 ms | 412 ms | **misses** |

<!-- measure_m2.py: end -->

## Milestone 2 notes

Hand-written Milestone 2 notes.
"""
BRIEF = f"{m6.BRIEF_HEADING}\n\n* Hand-written brief.\n\n"


# =============================================================================================
# a results folder in the parts' shapes
# =============================================================================================
def _machine(swap: float = 4_300.0, load: float = 2.0) -> dict[str, float]:
    return {"swap_before": swap, "swap_after": swap + 20.0, "load_before": load, "load_after": load}


def _part(name: str, data: dict[str, Any], **extra: Any) -> dict[str, Any]:
    part: dict[str, Any] = {
        "part": name,
        "timings": [],
        "facts": {},
        "data": data,
        "rss_peak": 40_000_000,
        "worker_rss": None,
        "errors": [],
        "skipped": None,
        "seconds": 12.0,
        "machine": _machine(),
    }
    part.update(extra)
    return part


def _bundle_data(**changes: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "schema": 1,
        "target": "macos-arm64",
        "version": VERSION,
        "ok": True,
        "problems": [],
        "bundle_bytes": 140_240_391,
        "installer": f"TinyH5-{VERSION}-macos-arm64.dmg",
        "installer_bytes": 41_032_407,
        "files": 357,
        "components": [["PySide6", 61_300_000], ["numpy", 26_400_000], ["hdf5plugin", 17_600_000]],
        "floor": {
            "binaries": 84,
            "per_arch": {"arm64": 84},
            "macos_max": [12, 0, 0],
            "glibc_max": None,
            "glibcxx_max": None,
            "cxxabi_max": None,
            "offenders": [],
        },
        "tools": {},
        "pruned": [],
        "top_level_libs": [],
        "bundle_name": "TinyH5.app",
        "how": "built bundle",
    }
    data.update(changes)
    return data


def _run(
    index: int, event: float, worker: float, wall: float, *, reexec: bool = False, qt: str = "none"
) -> dict[str, Any]:
    return {
        "exit": 0,
        "event_loop_ms": event,
        "worker_ready_ms": worker,
        "worker_qt": qt,
        "reexec": reexec,
        "policy": "0",
        "quit": True,
        "wall_ms": wall,
        "leftover": False,
        "ok": True,
        "problem": "",
        "index": index,
        "warmup": index == 0,
    }


def _selftest(index: int, scale: float = 1.0) -> dict[str, Any]:
    phases = {name: round((n + 1) * 10.0 * scale, 1) for n, name in enumerate(smoke.PHASES)}
    return {
        "index": index,
        "exit": 0,
        "wall_ms": 2_600.0 * scale,
        "elapsed_ms": 1_400.0 * scale,
        "phases": phases,
        "ok": True,
        "problems": [],
        "reexec": True,
        "malloc_large_cache": "0",
        "qt_platform": "offscreen",
    }


def _startup_data(runs: int = 3) -> dict[str, Any]:
    def series(base: float, *, reexec: bool = False, qt: str = "none") -> list[dict[str, Any]]:
        return [
            _run(i, base + 10 * i, base + 300 + 10 * i, base + 450 + 10 * i, reexec=reexec, qt=qt)
            for i in range(runs + 1)
        ]

    return {
        "fixture": "zoo.h5 /dtypes",
        "selftest_fixture": "zoo.h5 /filters/zstd",
        "runs": runs,
        "warmups": 1,
        "target": "macos-arm64",
        "platform": "darwin",
        "launches": {
            "source": series(650.0, qt="none"),
            "terminal": series(900.0, reexec=True),
            "preset": series(850.0),
        },
        "selftests": [_selftest(i, 1.0 + i / 10) for i in range(runs)],
        "bundle_versions": {"python": "3.12.11", "qt": "6.9.3", "h5py": "3.16.0"},
        "bundle_name": "TinyH5.app",
        "how": "built bundle",
    }


def _targets_data() -> dict[str, Any]:
    rows, missing = m6.select_target_rows(M1_PART, specs=TWO_SPECS, optional=())
    return {"doc": "PERFORMANCE.md", "rows": rows, "missing": missing}


TWO_SPECS = (
    (m6.PROMPT_OPEN, "## Milestone 2 targets", "Open any file and show the root"),
    (m6.PROMPT_EXPAND, "## Full profile: `wide_group.h5` with 2,000,004 links", "`/wide` first"),
    (m6.PROMPT_EXPAND, "## Milestone 2 targets", "Expand the 2M-child group"),
)


def results_parts() -> dict[str, dict[str, Any]]:
    return {
        "bundle": _part("bundle", _bundle_data()),
        "startup": _part("startup", _startup_data()),
        "targets": _part("targets", _targets_data()),
    }


def machine_json() -> dict[str, Any]:
    return {
        "date": "2026-11-29",
        "version": VERSION,
        "seconds": 95.0,
        "lines": ["* macOS 26.3 (Darwin 25.3.0), arm64; CPU: Apple M1 (8 cores); RAM: 8.0 GB."],
        "readings": [
            ["before parts `bundle`, `startup`, `targets`", "4,300 MB used of 5,120 MB", "2.00"],
            ["after parts `bundle`, `startup`, `targets`", "4,320 MB used of 5,120 MB", "2.10"],
        ],
    }


def write_results(folder: Path, parts: dict[str, dict[str, Any]]) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "machine.json").write_text(json.dumps(machine_json()), encoding="utf-8")
    for name, part in parts.items():
        (folder / f"{name}.json").write_text(json.dumps(part), encoding="utf-8")
    return folder


def run_script(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        cwd=_REPO, capture_output=True, text=True, timeout=120, check=False,
    )  # fmt: skip


def rendered(parts: dict[str, dict[str, Any]], ci: dict[str, Any] | None = None) -> str:
    results = {name: PartData.from_json(json.loads(json.dumps(p))) for name, p in parts.items()}
    return m6.render(results, m6.RunInfo(**machine_json()), ci)


def block_of(text: str) -> str:
    begin, end = text.index(m6.BEGIN_MARK), text.index(m6.END_MARK)
    return text[begin:end]


# =============================================================================================
# --render-only and the place of the block
# =============================================================================================
def test_render_only_is_byte_identical_twice_and_goes_to_the_very_top(tmp_path: Path) -> None:
    results = write_results(tmp_path / "results", results_parts())
    doc = tmp_path / "PERFORMANCE.md"
    doc.write_text(M1_PART, encoding="utf-8")
    first = run_script("--render-only", "--results", str(results), "--doc", str(doc))
    assert first.returncode == 0, first.stderr[-3000:]
    once = doc.read_bytes()
    second = run_script("--render-only", "--results", str(results), "--doc", str(doc))
    assert second.returncode == 0, second.stderr[-3000:]
    assert doc.read_bytes() == once
    assert first.stdout == second.stdout
    text = once.decode("utf-8")
    assert text.startswith(m6.BEGIN_MARK + "\n\n" + m6.TITLE_PREFIX + VERSION + ")\n")
    assert text.count(m6.BEGIN_MARK) == text.count(m6.END_MARK) == 1
    # everything that was there follows the end marker, unchanged
    assert text.endswith(m6.END_MARK + "\n\n" + M1_PART)
    block = block_of(text)
    for heading in (m6.SECTION_TARGETS, m6.SECTION_SHIPPED, m6.SECTION_METHOD):
        assert f"\n{heading}\n" in block
    assert block.index(m6.SECTION_TARGETS) < block.index(m6.SECTION_SHIPPED)
    assert block.index(m6.SECTION_SHIPPED) < block.index(m6.SECTION_METHOD)
    assert "No part reported an error." in block
    # the printed block is the written one
    assert block.split("\n", 2)[2].strip() in first.stdout


def test_a_rerender_keeps_the_hand_written_brief_and_the_rest(tmp_path: Path) -> None:
    parts = results_parts()
    results = write_results(tmp_path / "results", parts)
    doc = tmp_path / "PERFORMANCE.md"
    doc.write_text(M1_PART, encoding="utf-8")
    assert run_script("--render-only", "--results", str(results), "--doc", str(doc)).returncode == 0
    text = doc.read_text("utf-8")
    at = text.index(m6.END_MARK) + len(m6.END_MARK)
    doc.write_text(text[:at] + "\n\n" + BRIEF + text[at:].lstrip("\n"), encoding="utf-8")
    parts["startup"]["data"]["selftests"][0]["elapsed_ms"] = 999.0
    write_results(results, parts)
    assert run_script("--render-only", "--results", str(results), "--doc", str(doc)).returncode == 0
    after = doc.read_text("utf-8")
    assert after.split(m6.END_MARK, 1)[1] == "\n\n" + BRIEF + M1_PART
    assert after.count(m6.BEGIN_MARK) == 1


def test_write_block_inserts_at_the_top_replaces_and_refuses_one_marker(tmp_path: Path) -> None:
    doc = tmp_path / "docs" / "PERFORMANCE.md"
    m6.write_block(doc, "first\n")
    assert doc.read_text("utf-8") == f"{m6.BEGIN_MARK}\n\nfirst\n\n{m6.END_MARK}\n"
    doc.write_text(f"{m6.BEGIN_MARK}\n\nold\n\n{m6.END_MARK}\n\n{BRIEF}{M1_PART}", encoding="utf-8")
    m6.write_block(doc, "new")
    assert doc.read_text("utf-8") == f"{m6.BEGIN_MARK}\n\nnew\n\n{m6.END_MARK}\n\n{BRIEF}{M1_PART}"
    m6.write_block(doc, "new")  # the same block again: the same bytes
    assert doc.read_text("utf-8") == f"{m6.BEGIN_MARK}\n\nnew\n\n{m6.END_MARK}\n\n{BRIEF}{M1_PART}"
    for broken in (f"{m6.BEGIN_MARK}\n{M1_PART}", f"{m6.END_MARK}\nx\n{m6.BEGIN_MARK}\n"):
        doc.write_text(broken, encoding="utf-8")
        with pytest.raises(SystemExit, match=r"only one of measure_m6\.py's markers"):
            m6.write_block(doc, "new")
        assert doc.read_text("utf-8") == broken


def test_render_only_needs_results_and_its_machine_file(tmp_path: Path) -> None:
    done = run_script("--render-only", "--doc", str(tmp_path / "d.md"))
    assert done.returncode == 2
    assert "--render-only and --reuse need --results" in done.stderr
    empty = tmp_path / "empty"
    empty.mkdir()
    done = run_script("--render-only", "--results", str(empty), "--doc", str(tmp_path / "d.md"))
    assert done.returncode == 1
    assert "machine.json does not exist" in done.stderr
    assert not (tmp_path / "d.md").exists()
    done = run_script("--only", "bundle,nonsense", "--no-write")
    assert done.returncode == 2
    assert "unknown parts ['nonsense']" in done.stderr


def test_the_rendered_block_never_splits_measure_m1s_report() -> None:
    """``measure_m1`` keeps everything above the first line equal to its title and the notes
    from the first ``## Notes`` line after it: the block holds neither line."""
    text = rendered(results_parts())
    lines = text.splitlines()
    assert m1.TITLE not in lines
    assert m1.NOTES_HEADING not in lines
    assert m6.BRIEF_HEADING not in lines


# =============================================================================================
# the three start-up launches (4.11)
# =============================================================================================
def test_the_three_startup_launches_are_labelled_as_the_contract_says() -> None:
    text = rendered(results_parts())
    shipped = text.split(m6.SECTION_SHIPPED, 1)[1].split(m6.SECTION_METHOD, 1)[0]
    rows = [line for line in shipped.splitlines() if line.startswith("| **")]
    assert [row.split(" | ")[0] for row in rows] == [
        "| **source** (`python -m tinyh5` with `MallocLargeCache=0`, as tests run it)",
        (
            "| **frozen, terminal launch** (`MallocLargeCache` unset: includes the one re-exec, as "
            "a command-line start does)"
        ),
        (
            "| **frozen, policy preset** (`MallocLargeCache=0`: no re-exec, as a Finder, Dock or "
            "file-association launch with `LSEnvironment`)"
        ),
    ]
    # medians of the timed runs (the first launch is apart): runs 1-3 of the source series
    source = rows[0].split(" | ")
    assert source[1] == "670 ms (660 ms–680 ms)"  # start → event loop
    assert source[2] == "970 ms (960 ms–980 ms)"  # start → worker ready
    assert source[3] == "300 ms (300 ms–300 ms)"  # worker spawn
    assert source[5] == "950 ms, wall 1,100 ms"  # the first launch, apart
    assert "re-exec in 3" in rows[1]
    assert "re-exec in 0" in rows[2]
    assert "worker Qt-free in 3" in rows[1]
    assert "worker Qt-free in" not in rows[0]
    assert "3 of 3 runs pass `ship.smoke.check_report`" in shipped
    for name in smoke.PHASES:
        assert f"| `{name}` |" in shipped
    assert "| `open` | 44.0 ms (40.0 ms–48.0 ms) | 15 s |" in shipped
    assert "meets the 8.5 limit of 60 s" in shipped


def test_a_failed_launch_or_self_test_is_shown_not_averaged() -> None:
    parts = results_parts()
    data = parts["startup"]["data"]
    bad = data["launches"]["terminal"][2]
    bad.update(ok=False, exit=1, problem="exit 1", event_loop_ms=None)
    data["selftests"][1].update(ok=False, problems=["phase plot failed: no frame"])
    parts["startup"]["errors"] = ["terminal launch 3: exit 1", "self-test 2: phase plot failed"]
    text = rendered(parts)
    row = next(ln for ln in text.splitlines() if ln.startswith("| **frozen, terminal"))
    assert "2 of 3 ok" in row
    assert "2 of 3 runs pass" in text
    assert f"({m6.MISSES} the 8.5 limit" in text
    assert "### Errors in this run" in text
    assert "* `startup`: terminal launch 3: exit 1" in text


def test_without_a_bundle_only_the_source_launch_is_shown() -> None:
    parts = results_parts()
    parts["bundle"] = _part("bundle", {}, skipped="no bundle given (`--bundle`, or …)")
    data = parts["startup"]["data"]
    data["launches"] = {"source": data["launches"]["source"]}
    data["selftests"], data["bundle_versions"] = [], None
    data["how"] = "no bundle given (`--bundle`, or a macOS disk image as `--artifact`)"
    text = rendered(parts)
    assert "Bundle and installer sizes: not measured: no bundle given" in text
    assert "The frozen launches did not run: no bundle given" in text
    assert "**frozen, terminal launch**" not in text
    assert "Frozen self-test" not in text


# =============================================================================================
# targets (4.11)
# =============================================================================================
def test_targets_finds_every_target_row_in_the_real_report() -> None:
    text = REAL_DOC.read_text("utf-8")
    rows, missing = m6.select_target_rows(text)
    assert missing == []
    for target, heading, prefix in m6.TARGET_ROWS:
        found = [
            r
            for r in rows
            if r["target"] == target
            and r["label"].startswith(prefix)
            and r["section"].endswith(heading.lstrip("# "))
        ]
        assert found, (heading, prefix)
        for row in found:
            assert row["measured"] not in ("", "—"), row
            assert row["result"] in ("meets", m6.MISSES, "passes", "reported"), row
    assert {r["target"] for r in rows} == set(m6.PROMPT_TARGETS)
    # rows come in PROMPT 7 order
    order = [m6.PROMPT_TARGETS.index(r["target"]) for r in rows]
    assert order == sorted(order)
    # the memory target quotes the peak-RSS rows; the memory session's responsiveness rows
    # (gaps, PROMPT 7's watchdog "during the scripted session") are the responsiveness target
    memory = [r for r in rows if r["target"] == m6.PROMPT_MEMORY]
    assert len(memory) == 2
    assert all("max gap" not in r["threshold"] for r in memory), memory
    session_gaps = [r for r in rows if r["label"].startswith("Memory session responsiveness")]
    assert len(session_gaps) == 2
    assert all(r["target"] == m6.PROMPT_RESPONSIVE for r in session_gaps), session_gaps
    assert all(r["result"] != m6.MISSES for r in memory)  # every peak-RSS row meets
    # the Milestone 1 full-profile row joins its fixture and takes the cold median
    full = next(r for r in rows if r["section"].startswith("Milestone 1"))
    assert full["label"].startswith("`/wide` first page (1,000 links), wide_group (full")
    assert full["threshold"].startswith("< 300 ms")


def test_the_targets_part_reads_the_report_in_its_own_process(tmp_path: Path) -> None:
    results = tmp_path / "results"
    done = run_script(
        "--only", "targets", "--no-write", "--results", str(results), "--work",
        str(tmp_path / "work"), "--doc", str(REAL_DOC),
    )  # fmt: skip
    assert done.returncode == 0, done.stderr[-3000:]
    data = json.loads((results / "targets.json").read_text("utf-8"))
    assert data["errors"] == []
    assert data["data"]["missing"] == []
    assert data["machine"]["load_before"] is None or data["machine"]["load_before"] >= 0
    assert (results / "machine.json").is_file()
    assert not (tmp_path / "work" / "targets").exists()  # a part's folder never outlives it
    assert m6.SECTION_TARGETS in done.stdout
    # the real report is not touched by --no-write
    assert m6.BEGIN_MARK not in done.stdout


def test_a_reusing_run_dates_each_parts_readings(tmp_path: Path) -> None:
    """``--reuse`` mixes parts of two days (the final check re-measured only ``bundle``): the
    block's swap and load lines must say which day each part ran."""
    results = write_results(tmp_path / "results", results_parts())
    done = run_script(
        "--only", "targets", "--reuse", "--no-write", "--results", str(results), "--work",
        str(tmp_path / "work"), "--doc", str(REAL_DOC),
    )  # fmt: skip
    assert done.returncode == 0, done.stderr[-3000:]
    today = dt.date.today().isoformat()
    machine = json.loads((results / "machine.json").read_text("utf-8"))
    assert machine["date"] == today
    assert [r[0] for r in machine["readings"]] == [
        "before parts `bundle`, `startup`, `targets` (2026-11-29)",
        "after parts `bundle`, `startup`, `targets` (2026-11-29)",
        f"before parts `targets` ({today})",
        f"after parts `targets` ({today})",
    ]
    assert (
        "* Swap before parts `bundle`, `startup`, `targets` (2026-11-29): 4,300 MB" in done.stdout
    )
    assert f"* Swap after parts `targets` ({today}): " in done.stdout
    # a second reuse adds no second date to the earlier readings
    again = run_script(
        "--only", "targets", "--reuse", "--no-write", "--results", str(results), "--work",
        str(tmp_path / "work"), "--doc", str(REAL_DOC),
    )  # fmt: skip
    assert again.returncode == 0, again.stderr[-3000:]
    labels = [r[0] for r in json.loads((results / "machine.json").read_text("utf-8"))["readings"]]
    assert labels[:4] == [r[0] for r in machine["readings"]]
    assert len(labels) == 6


def test_dated_reading() -> None:
    reading = ["before parts `bundle`", "1 MB", "2.0"]
    assert m6.dated_reading(reading, "2026-11-29") == [
        "before parts `bundle` (2026-11-29)", "1 MB", "2.0",
    ]  # fmt: skip
    assert m6.dated_reading(["x (2026-12-07)", "1 MB", "2.0"], "2026-11-29")[0] == "x (2026-12-07)"
    assert m6.dated_reading(reading, "") == reading


def test_a_missing_target_row_is_an_error() -> None:
    text = M1_PART.replace("Expand the 2M-child group", "Expand a group")
    rows, missing = m6.select_target_rows(text, specs=TWO_SPECS, optional=())
    assert len(rows) == 2
    assert missing == [
        "Milestone 2, ## Milestone 2 targets: no table row starts with 'Expand the 2M-child group'"
    ]
    _rows, missing = m6.select_target_rows(M1_PART.replace("## Milestone 2 targets", "## X"))
    assert any("## Milestone 2 targets" in m and "no generated section" in m for m in missing)
    parts = results_parts()
    parts["targets"]["data"]["missing"] = missing
    parts["targets"]["errors"] = [f"target row missing: {m}" for m in missing]
    text = rendered(parts)
    assert "**Rows not found** (an error of the `targets` part)" in text


def test_optional_rows_and_this_scripts_own_block_are_handled() -> None:
    own = (
        f"{m6.BEGIN_MARK}\n\n## Milestone 2 targets\n\n| Target | Threshold | Measured | Result |\n"
        "|---|---|---|---|\n| Open any file and show the root | x | y | meets |\n\n"
        f"{m6.END_MARK}\n\n"
    )
    rows, missing = m6.select_target_rows(
        own + M1_PART,
        specs=TWO_SPECS,
        optional=((m6.PROMPT_MEMORY, "## Milestone 2 targets", "Memory session"),),
    )
    assert missing == []
    assert [r["measured"] for r in rows if r["target"] == m6.PROMPT_OPEN] == ["19.0 ms"]


# =============================================================================================
# misses stay misses
# =============================================================================================
def test_misses_keep_their_bold_result() -> None:
    text = rendered(results_parts())
    table = text.split(m6.SECTION_TARGETS, 1)[1].split(m6.SECTION_SHIPPED, 1)[0]
    row = next(ln for ln in table.splitlines() if "Expand the 2M-child group" in ln)
    assert row.endswith(f"| 412 ms | {m6.MISSES} |")
    assert f"2 meet, 1 {m6.MISSES}. The misses: Expand the 2M-child group" in table
    # the real report's misses stay misses too
    real, _missing = m6.select_target_rows(REAL_DOC.read_text("utf-8"))
    quoted = [r for r in real if r["result"] == m6.MISSES]
    assert quoted
    parts = results_parts()
    parts["targets"]["data"]["rows"] = real
    table = rendered(parts).split(m6.SECTION_TARGETS, 1)[1].split(m6.SECTION_SHIPPED, 1)[0]
    assert table.count(f"| {m6.MISSES} |") == len(quoted)


def test_sizes_over_their_limits_and_bundle_problems_are_misses() -> None:
    parts = results_parts()
    parts["bundle"]["data"] = _bundle_data(
        bundle_bytes=151 * 2**20 + 1,
        installer_bytes=50_000_001,
        ok=False,
        problems=["size: the bundle has 158,334,977 bytes", "floor: /Users/someone/x.dylib"],
    )
    parts["bundle"]["data"]["floor"]["offenders"] = ["x.dylib: minos 14.0"]
    text = rendered(parts)
    rows = [ln for ln in text.splitlines() if ln.startswith(("| Bundle", "| Installer", "| Plat"))]
    assert len(rows) == 4
    assert all(row.endswith(f"| {m6.MISSES} |") for row in rows), rows
    assert "/Users/someone" not in text  # paths never reach the docs
    good = rendered(results_parts())
    rows = [ln for ln in good.splitlines() if ln.startswith(("| Bundle", "| Installer", "| Plat"))]
    assert len(rows) == 4
    assert all(row.endswith("| meets |") for row in rows), rows
    assert "| ≤ 150 MiB | meets |" in good
    assert "| ≤ 50 MB | meets |" in good
    assert "highest macOS minimum 12.0; 0 offenders" in good


# =============================================================================================
# measure_m1 keeps the block (4.11)
# =============================================================================================
def _doc_with_block(tmp_path: Path) -> tuple[Path, str]:
    doc = tmp_path / "PERFORMANCE.md"
    doc.write_text(M1_PART, encoding="utf-8")
    m6.write_block(doc, rendered(results_parts()))
    text = doc.read_text("utf-8")
    at = text.index(m6.END_MARK) + len(m6.END_MARK)
    text = text[:at] + "\n\n" + BRIEF + text[at:].lstrip("\n")
    doc.write_text(text, encoding="utf-8")
    return doc, text[: text.index(m1.TITLE)]


def test_a_block_inserted_at_the_top_survives_measure_m1_kept_head(tmp_path: Path) -> None:
    doc, head = _doc_with_block(tmp_path)
    assert m1.kept_head(doc) == head
    assert head.startswith(m6.BEGIN_MARK)
    assert head.endswith(BRIEF)
    notes = m1.kept_notes(doc)
    assert notes.startswith("\n## Notes\n\nHand-written Milestone 1 notes.")
    assert notes.endswith("Hand-written Milestone 2 notes.\n")
    # a "## Notes" line above the title never counts as Milestone 1's notes
    doc.write_text("## Notes\n\nabove\n\n" + doc.read_text("utf-8"), encoding="utf-8")
    assert m1.kept_notes(doc) == notes
    assert m1.kept_head(doc) == "## Notes\n\nabove\n\n" + head
    # nothing above the title, no title, no file
    doc.write_text(M1_PART, encoding="utf-8")
    assert m1.kept_head(doc) == ""
    doc.write_text("no report here\n", encoding="utf-8")
    assert m1.kept_head(doc) == ""
    assert m1.kept_head(tmp_path / "missing.md") == ""


def _patch_m1_measurements(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """measure_m1's measurements replaced by empty results (its write path stays real)."""
    for name in (
        "measure_roots",
        "measure_wide",
        "measure_sparse",
        "measure_contig",
        "measure_stored_tail",
        "measure_table",
    ):
        monkeypatch.setattr(m1, name, lambda _m, _fx: [])
    monkeypatch.setattr(m1, "cache_get_ns", lambda _runs: 25.0)
    fixtures = tmp_path / "fixtures"
    fixtures.mkdir()
    manifest = {"fixtures": {"zoo": {"profile": "ci", "files": ["zoo.h5"], "info": {}}}}
    (fixtures / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return fixtures


def test_measure_m1_rewrites_its_report_between_the_kept_head_and_notes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    doc, head = _doc_with_block(tmp_path)
    notes = m1.kept_notes(doc)
    fixtures = _patch_m1_measurements(monkeypatch, tmp_path)
    args = ["--fixtures", str(fixtures), "--doc", str(doc), "--skip-sweeps", "--runs", "1"]
    before = doc.read_text("utf-8")
    assert m1.main([*args, "--no-write"]) == 0
    printed = capsys.readouterr().out
    assert doc.read_text("utf-8") == before  # --no-write
    assert head + m1.TITLE + "\n" in printed  # the kept block is printed before the report
    assert f"a write keeps the {len(head.splitlines())} lines above the title" in printed
    assert m1.main(args) == 0
    after = doc.read_text("utf-8")
    assert after.startswith(head + m1.TITLE + "\n")
    assert after.endswith(notes)
    assert "Milestone 1 text." not in after  # the report itself was rewritten
    assert after.count(m6.BEGIN_MARK) == after.count(m6.END_MARK) == 1
    # and measure_m6 still finds and replaces its block afterwards
    m6.write_block(doc, "replaced")
    assert doc.read_text("utf-8").startswith(f"{m6.BEGIN_MARK}\n\nreplaced\n\n{m6.END_MARK}")
    assert doc.read_text("utf-8").endswith(notes)


# =============================================================================================
# the start-up measurement on a fake app
# =============================================================================================
FAKE_APP = textwrap.dedent(
    """
    import datetime, json, os, sys, time

    def stamp():
        now = datetime.datetime.now()
        return now.strftime("%Y-%m-%d %H:%M:%S,") + f"{now.microsecond // 1000:03d}"

    args = sys.argv[1:]
    if "--self-test" in args:
        assert "TINYH5_APP_DIR" not in os.environ and "MallocLargeCache" not in os.environ
        phases = [{"name": n, "ok": True, "ms": 10.0 + i, "detail": ""}
                  for i, n in enumerate(json.loads(os.environ["FAKE_PHASES"]))]
        report = {"schema": 1, "ok": True, "version": os.environ["FAKE_VERSION"],
                  "frozen": True, "qt_platform": os.environ["QT_QPA_PLATFORM"],
                  "malloc_large_cache": "0", "reexec": True, "external_env_ok": True,
                  "worker": {"pid": 1, "qt_modules": []}, "phases": phases,
                  "elapsed_ms": 321.0, "versions": {"python": "3.12.11", "qt": "6.9.3"},
                  "executable": sys.executable, "file": args[1]}
        path = args[args.index("--self-test-report") + 1]
        with open(path, "w", encoding="utf-8") as out:
            json.dump(report, out)
        sys.exit(0)
    assert os.environ["TINYH5_TEST_QUIT_AFTER_MS"] == "0"
    assert "PYTHONPATH" not in os.environ and "TINYH5_NO_REEXEC" not in os.environ
    log = os.path.join(os.environ["TINYH5_APP_DIR"], "log", "tinyh5.log")
    os.makedirs(os.path.dirname(log), exist_ok=True)
    with open(log, "a", encoding="utf-8") as out:
        def line(text):
            out.write(f"{stamp()} INFO tinyh5.app [MainThread]: {text}\\n")
            out.flush()
        if os.environ.get("MallocLargeCache") != "0":
            line("re-executing the app with MallocLargeCache=0 for the macOS allocator policy")
        line("allocator policy: MallocLargeCache=0")
        time.sleep(0.03)
        line("event loop running")
        time.sleep(0.03)
        line("background worker ready (pid 7; Qt modules loaded: none)")
        line(f"TINYH5_TEST_QUIT_AFTER_MS: quitting with {args[1]} (file 1) selected")
    sys.exit(int(os.environ.get("FAKE_EXIT", "0")))
    """
)


def test_measure_startup_on_a_fake_app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    app = tmp_path / "fake app Ü.py"
    app.write_text(FAKE_APP, encoding="utf-8")
    fixture = tmp_path / "zoo.h5"
    fixture.write_bytes(b"not read by the fake")
    monkeypatch.setenv("FAKE_PHASES", json.dumps(list(smoke.PHASES)))
    monkeypatch.setenv("FAKE_VERSION", VERSION)
    monkeypatch.setenv("TINYH5_NO_REEXEC", "1")  # an installed app never inherits these
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    monkeypatch.setenv("MallocLargeCache", "0")
    work = tmp_path / "work dir Ü"
    work.mkdir()
    command = [sys.executable, str(app)]
    data, errors = m6.measure_startup(
        source=command,
        frozen=command,
        fixture=fixture,
        work=work,
        runs=2,
        target="macos-arm64",
        source_cwd=tmp_path,
    )
    assert errors == []
    launches = data["launches"]
    assert list(launches) == ["source", "terminal", "preset"]
    for key, runs in launches.items():
        assert [r["warmup"] for r in runs] == [True, False, False]
        for run in runs:
            assert run["ok"], run
            assert 0 < run["event_loop_ms"] < run["worker_ready_ms"] <= run["wall_ms"] + 1
            assert run["worker_ready_ms"] - run["event_loop_ms"] >= 25
            assert run["worker_qt"] == "none"
            assert run["policy"] == "0"
            assert run["reexec"] is (key == "terminal")
    assert len(data["selftests"]) == 2
    for test in data["selftests"]:
        assert test["ok"], test
        assert test["elapsed_ms"] == 321.0
        assert list(test["phases"]) == list(smoke.PHASES)
        assert "versions" not in test
    assert data["bundle_versions"] == {"python": "3.12.11", "qt": "6.9.3"}
    assert not list(work.glob("selftest-*.json"))  # the reports are read and removed
    # every launch kind kept its own application folder in the work folder
    for key in launches:
        log = (work / f"app-{key}" / "log" / "tinyh5.log").read_text("utf-8")
        assert log.count("event loop running") == 3
    # the render of these runs
    parts = results_parts()
    parts["startup"]["data"] = data
    text = rendered(parts)
    assert "2 of 2 runs pass `ship.smoke.check_report`" in text


def test_a_failing_fake_app_is_an_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    app = tmp_path / "app.py"
    app.write_text(FAKE_APP, encoding="utf-8")
    fixture = tmp_path / "zoo.h5"
    fixture.write_bytes(b"")
    monkeypatch.setenv("FAKE_EXIT", "3")
    data, errors = m6.measure_startup(
        source=[sys.executable, str(app)],
        frozen=None,
        fixture=fixture,
        work=tmp_path,
        runs=1,
        target="macos-arm64",
        source_cwd=tmp_path,
    )
    assert list(data["launches"]) == ["source"]
    assert data["selftests"] == []
    assert len(errors) == 2
    assert errors[0].startswith("source launch 1: exit 3")
    assert all(not run["ok"] for run in data["launches"]["source"])


def test_parse_log_reads_the_apps_lines() -> None:
    started = m6.log_stamp("2026-11-29 10:00:00,000")
    lines = [
        (
            "2026-11-29 10:00:00,120 INFO tinyh5.app [MainThread]: re-executing the app with "
            "MallocLargeCache=0 for the macOS allocator policy"
        ),
        (
            "2026-11-29 10:00:00,300 INFO tinyh5.app [MainThread]: allocator policy: "
            "MallocLargeCache=0"
        ),
        "2026-11-29 10:00:00,850 INFO tinyh5.app [MainThread]: event loop running",
        (
            "2026-11-29 10:00:01,400 INFO tinyh5.app [MainThread]: background worker ready "
            "(pid 42; Qt modules loaded: none)"
        ),
        (
            "2026-11-29 10:00:01,500 INFO tinyh5.app [MainThread]: TINYH5_TEST_QUIT_AFTER_MS: "
            "quitting with /dtypes (file 1) selected"
        ),
    ]
    parsed = m6.parse_log(lines, started)
    assert parsed == {
        "event_loop_ms": 850.0,
        "worker_ready_ms": 1400.0,
        "worker_qt": "none",
        "reexec": True,
        "policy": "0",
        "quit": True,
    }
    unset = (
        "2026-11-29 10:00:00,300 INFO tinyh5.app [MainThread]: allocator policy: "
        "MallocLargeCache=unset; started by LaunchServices without LSEnvironment, not re-executing"
    )
    assert m6.parse_log([unset], started)["policy"] == "unset"
    empty = m6.parse_log(["garbage", ""], started)
    assert empty["event_loop_ms"] is None
    assert empty["quit"] is False


def test_launch_environment_is_an_installed_apps(tmp_path: Path) -> None:
    environ = {
        "PATH": "/usr/bin",
        "MallocLargeCache": "0",
        "TINYH5_NO_REEXEC": "1",
        "TINYH5_APP_DIR": "/somewhere",
        "PYTHONPATH": "/repo",
        "TINYH5_CHILD_HOOK": "measure_m5b:install_step_probe",
        "QT_QPA_PLATFORM": "cocoa",
    }
    env = m6.launch_environ(environ, tmp_path, app_dir=tmp_path / "app", extra={})
    assert env["QT_QPA_PLATFORM"] == "offscreen"
    assert env["TINYH5_APP_DIR"] == str(tmp_path / "app")
    assert env["TINYH5_TEST_QUIT_AFTER_MS"] == "0"
    for name in ("MallocLargeCache", "TINYH5_NO_REEXEC", "PYTHONPATH", "TINYH5_CHILD_HOOK"):
        assert name not in env
    tmp = env["TMP"] if sys.platform == "win32" else env["TMPDIR"]
    assert Path(tmp) == tmp_path / "tmp"
    assert Path(tmp).is_dir()
    preset = m6.launch_environ(environ, tmp_path, app_dir=None, extra={"MallocLargeCache": "0"})
    assert preset["MallocLargeCache"] == "0"
    assert "TINYH5_APP_DIR" not in preset
    assert "TINYH5_TEST_QUIT_AFTER_MS" not in preset


# =============================================================================================
# CI's reports, the bundle's target, the script's own rules
# =============================================================================================
def _ci_tree(root: Path) -> Path:
    folder = root / "downloaded"
    arm = folder / "installer-macos-arm64"
    arm.mkdir(parents=True)
    bundle = _bundle_data()
    for key in ("bundle_name", "how"):
        bundle.pop(key)
    (arm / "bundle-macos-arm64.json").write_text(json.dumps(bundle), encoding="utf-8")
    report = {
        "schema": 1,
        "ok": True,
        "exit_code": 0,
        "qt_platform": "offscreen",
        "elapsed_ms": 3300.0,
        "wall_ms": 13_800.0,
        "executable": "/Volumes/TinyH5/TinyH5.app/Contents/MacOS/TinyH5",
        "phases": [{"name": n, "ok": True, "ms": 5.0} for n in smoke.PHASES],
    }
    (arm / "selftest-macos-arm64.json").write_text(json.dumps(report), encoding="utf-8")
    cocoa = dict(report, qt_platform="cocoa", ok=False)
    (arm / "selftest-macos-arm64-cocoa.json").write_text(json.dumps(cocoa), encoding="utf-8")
    (arm / "selftest-macos-arm64-copy.json").write_text("{broken", encoding="utf-8")
    (arm / "unrelated.json").write_text("{}", encoding="utf-8")
    # the Linux container job and the ubuntu-24.04 smoke job write the same file name
    linux = dict(report, executable="/tmp/x/squashfs-root/AppRun")
    for artifact, ok in (("installer-linux-x86_64", True), ("smoke-linux-ubuntu-24.04", False)):
        (folder / artifact).mkdir()
        (folder / artifact / "selftest-linux-x86_64.json").write_text(
            json.dumps(dict(linux, ok=ok)), encoding="utf-8"
        )
    return folder


def test_ci_reports_are_read_rendered_and_kept_for_later_renders(tmp_path: Path) -> None:
    folder = _ci_tree(tmp_path)
    ci = m6.read_ci_reports(folder)
    assert [b["target"] for b in ci["bundles"]] == ["macos-arm64"]
    assert [(t["artifact"], t["label"], t["ok"]) for t in ci["selftests"]] == [  # by path
        ("installer-linux-x86_64", "offscreen", True),
        ("installer-macos-arm64", "cocoa", False),
        ("installer-macos-arm64", "offscreen", True),
        ("smoke-linux-ubuntu-24.04", "offscreen", False),
    ]
    assert ci["unreadable"] == ["installer-macos-arm64/selftest-macos-arm64-copy.json"]
    assert "/Volumes" not in json.dumps(ci)
    text = rendered(results_parts(), ci)
    ci_part = text.split("### CI targets", 1)[1].split(m6.SECTION_METHOD, 1)[0]
    assert "| macos-arm64 | TinyH5-" in ci_part
    for target in ("macos-x86_64", "windows-x64", "linux-x86_64"):
        assert f"| {target} | no report |" in ci_part
    assert "41.0 MB (≤ 50 MB): meets" in ci_part
    assert "| macos-arm64 | `installer-macos-arm64` | cocoa | cocoa | **failed** |" in ci_part
    # the two Linux reports of the same name say which job wrote them
    assert "| linux-x86_64 | `installer-linux-x86_64` | offscreen | offscreen | passed |" in ci_part
    assert (
        "| linux-x86_64 | `smoke-linux-ubuntu-24.04` | offscreen | offscreen | **failed** |"
        in ci_part
    )
    assert "/tmp/x" not in json.dumps(ci)
    # a report lying at the top of the folder has no artifact
    (folder / "selftest-windows-x64.json").write_text(
        (folder / "installer-macos-arm64" / "selftest-macos-arm64.json").read_text("utf-8"),
        encoding="utf-8",
    )
    top = m6.read_ci_reports(folder)
    assert [t["artifact"] for t in top["selftests"] if t["target"] == "windows-x64"] == [""]
    assert "| windows-x64 | — | offscreen |" in rendered(results_parts(), top)
    (folder / "selftest-windows-x64.json").unlink()
    assert "Unreadable reports" in ci_part
    # kept in --results: a later --render-only without --ci-reports shows the same
    results = write_results(tmp_path / "results", results_parts())
    doc = tmp_path / "PERFORMANCE.md"
    first = run_script(
        "--render-only", "--results", str(results), "--doc", str(doc), "--ci-reports", str(folder)
    )
    assert first.returncode == 0, first.stderr[-3000:]
    assert (results / "ci.json").is_file()
    once = doc.read_bytes()
    second = run_script("--render-only", "--results", str(results), "--doc", str(doc))
    assert second.returncode == 0, second.stderr[-3000:]
    assert doc.read_bytes() == once
    assert "41.0 MB (≤ 50 MB): meets" in once.decode("utf-8")


def _macho(cputype: int) -> bytes:
    return struct.pack("<IiiIIIII", 0xFEEDFACF, cputype, 0, 2, 0, 0, 0, 0)


def test_the_target_follows_from_the_bundle(tmp_path: Path) -> None:
    for name, cputype, target in (
        ("arm", 0x0100000C, "macos-arm64"),
        ("intel", 0x01000007, "macos-x86_64"),
    ):
        main = tmp_path / name / "TinyH5.app" / "Contents" / "MacOS" / "TinyH5"
        main.parent.mkdir(parents=True)
        main.write_bytes(_macho(cputype))
        assert m6.infer_target(main.parents[2]) == target
        assert m6.executable(main.parents[2], target) == main
    windows = tmp_path / "win" / "TinyH5"
    windows.mkdir(parents=True)
    (windows / "TinyH5.exe").write_bytes(b"MZ")
    assert m6.infer_target(windows) == "windows-x64"
    assert m6.executable(windows, "windows-x64") == windows / "TinyH5.exe"
    appdir = tmp_path / "squashfs-root" / "usr" / "lib" / "tinyh5"
    appdir.mkdir(parents=True)
    (appdir / "TinyH5").write_bytes(b"\x7fELF")
    assert m6.infer_target(appdir.parents[2]) == "linux-x86_64"
    assert m6.executable(appdir.parents[2], "linux-x86_64") == appdir / "TinyH5"
    with pytest.raises(meta.ShipError, match="not a TinyH5 bundle"):
        m6.infer_target(tmp_path / "win")
    fat = tmp_path / "fat" / "TinyH5.app" / "Contents" / "MacOS" / "TinyH5"
    fat.parent.mkdir(parents=True)
    fat.write_bytes(b"\x00" * 64)
    with pytest.raises(meta.ShipError, match="architectures are unknown"):
        m6.infer_target(fat.parents[2])


def test_bundle_data_runs_the_bundle_check_on_a_bundle(tmp_path: Path) -> None:
    app = tmp_path / "TinyH5.app"
    (app / "Contents" / "MacOS").mkdir(parents=True)
    (app / "Contents" / "MacOS" / "TinyH5").write_bytes(_macho(0x0100000C))
    (app / "Contents" / "Frameworks" / "PySide6").mkdir(parents=True)
    (app / "Contents" / "Frameworks" / "PySide6" / "lib.bin").write_bytes(b"x" * 5000)
    dmg = tmp_path / "TinyH5.dmg"
    dmg.write_bytes(b"d" * 1234)
    data = m6.bundle_data(app, "built bundle", dmg)
    assert data["target"] == "macos-arm64"
    assert data["bundle_name"] == "TinyH5.app"
    assert data["installer"] == "TinyH5.dmg"
    assert data["installer_bytes"] == 1234
    assert data["components"][0] == ["PySide6", 5000]
    assert data["ok"] is False  # a fake bundle lacks the required files
    parts = results_parts()
    parts["bundle"]["data"] = data
    text = rendered(parts)
    check = next(ln for ln in text.splitlines() if ln.startswith("| Bundle check"))
    assert check.endswith(f"| {m6.MISSES} |")


def test_a_bundle_that_fails_its_check_is_an_error_of_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A bundle CI would reject makes the run exit 1 and is listed under the errors, never only
    a **misses** cell beside "No part reported an error" (reviewer finding, wave 3)."""
    app = tmp_path / "TinyH5.app"
    (app / "Contents" / "MacOS").mkdir(parents=True)
    (app / "Contents" / "MacOS" / "TinyH5").write_bytes(_macho(0x0100000C))
    (app / "Contents" / "Frameworks" / "PySide6").mkdir(parents=True)
    (app / "Contents" / "Frameworks" / "PySide6" / "lib.bin").write_bytes(b"x" * 5000)
    # in this process: the part's error follows the check's verdict
    args = argparse.Namespace(bundle=app, artifact=None)
    for data, errors in (
        (_bundle_data(), []),
        (_bundle_data(ok=False, problems=[]), ["bundle check failed: 0 problems"]),
        (
            _bundle_data(ok=False, problems=[f"size: p{i}" for i in range(7)]),
            [
                "bundle check failed: 7 problems: "
                + "; ".join(f"size: p{i}" for i in range(5))
                + "; …"
            ],
        ),
    ):
        monkeypatch.setattr(m6, "bundle_data", lambda *_a, d=data: dict(d))
        result = PartData("bundle")
        m6.part_bundle(args, result)
        assert result.errors == errors
    monkeypatch.undo()
    # the whole run on a fake bundle that lacks the required files: exit 1, errors shown
    results, doc = tmp_path / "results", tmp_path / "PERFORMANCE.md"
    doc.write_text(M1_PART, encoding="utf-8")
    done = run_script(
        "--only", "bundle", "--bundle", str(app), "--results", str(results),
        "--work", str(tmp_path / "work"), "--doc", str(doc), "--no-write",
    )  # fmt: skip
    assert done.returncode == 1, done.stdout[-2000:] + done.stderr[-2000:]
    saved = json.loads((results / "bundle.json").read_text("utf-8"))
    assert saved["data"]["ok"] is False
    assert saved["errors"]
    assert saved["errors"][0].startswith("bundle check failed: ")
    assert "### Errors in this run" in done.stdout
    assert "* `bundle`: bundle check failed: " in done.stdout
    assert "No part reported an error." not in done.stdout
    assert str(tmp_path) not in done.stdout
    assert doc.read_text("utf-8") == M1_PART


def test_scrub_shortens_paths() -> None:
    assert m6.scrub("File /Users/someone/x y/z.py, line 3") == "File ~/x y/z.py, line 3"
    assert m6.scrub(r"C:\Users\someone\a.txt failed") == r"~\a.txt failed"
    assert m6.scrub("no path here, 4 / 5 MB/s") == "no path here, 4 / 5 MB/s"
    assert m6.scrub("see https://example.com/a/b/c") == "see https://example.com/a/b/c"


def test_scrub_drops_home_folders_with_spaces_and_keeps_relative_paths() -> None:
    """A home folder's name (often a person's name, with a space) never reaches the docs, and
    a bundle check's relative paths stay readable (reviewer finding, wave 3)."""
    cases = {
        "FileNotFoundError: /Users/John Smith/Desktop/TinyH5/fixtures/zoo.h5": (
            "FileNotFoundError: …/zoo.h5"
        ),
        r"cannot open C:\Users\Jane Doe\AppData\Local\Temp\x\tinyh5.log": (
            "cannot open …/tinyh5.log"
        ),
        "/home/Ann Lee/work/x.py: boom": "…/x.py: boom",
        "missing: nothing matches PySide6/Qt/plugins/platforms/libqoffscreen.dylib": (
            "missing: nothing matches PySide6/Qt/plugins/platforms/libqoffscreen.dylib"
        ),
        "forbidden: PySide6/Qt/translations matches PySide6/Qt/translations/qt_de.qm": (
            "forbidden: PySide6/Qt/translations matches PySide6/Qt/translations/qt_de.qm"
        ),
    }
    for text, expected in cases.items():
        assert m6.scrub(text) == expected, text
    # this machine's own folders, whatever their names: home, repository, temporary folder
    home = Path.home()
    assert m6.scrub(f"{home}/a b c/d.txt") == "~/a b c/d.txt"
    assert m6.scrub(f'File "{home}"') == 'File "~"'
    assert m6.scrub(f'File "{m6.REPO_ROOT}/scripts/x.py", line 3') == 'File "…/x.py", line 3'
    assert m6.scrub(f"{tempfile.gettempdir()}/tinyh5 m6/log.txt") == "<tmp>/tinyh5 m6/log.txt"
    for text in cases:
        for name in ("John Smith", "Jane Doe", "Ann Lee"):
            assert name not in m6.scrub(text)
    # a known root only counts as a whole folder name
    assert m6.scrub(f"{home}2/x/y.txt") == "…/y.txt"


def test_selftest_limits_and_phases_are_the_apps() -> None:
    from tinyh5 import selftest

    assert dict(m6.SELFTEST_PHASE_LIMITS_S) == selftest.PHASE_LIMITS_S
    assert m6.SELFTEST_TOTAL_LIMIT_S == selftest.SELFTEST_TIMEOUT_S
    assert tuple(smoke.PHASES) == selftest.PHASES
    assert m6.SELFTEST_TIMEOUT_S >= m6.SELFTEST_TOTAL_LIMIT_S
    assert set(m6.LAUNCH_LABELS) == set(m6.LAUNCHES)
    assert m6.PARTS == ("bundle", "startup", "targets")


#: Contract 4.7's command line of this script, and its two documented additions.
CONTRACT_FLAGS = frozenset(
    {
        "--only",
        "--bundle",
        "--artifact",
        "--ci-reports",
        "--runs",
        "--results",
        "--reuse",
        "--render-only",
        "--no-write",
        "--doc",
    }
)
EXTRA_FLAGS = frozenset({"--fixtures", "--work"})


def test_help_offers_the_contract_command_line() -> None:
    done = run_script("--help")
    assert done.returncode == 0, done.stderr[-2000:]
    offered = set(re.findall(r"(?<![\w-])--[a-z][a-z0-9-]*", done.stdout))
    assert offered == CONTRACT_FLAGS | EXTRA_FLAGS | {"--help"}  # --part, --part-out hidden
    usage = " ".join(done.stdout.split("\n\n", 1)[0].split())
    for shown in (
        "[--only PARTS]",
        "[--bundle PATH]",
        "[--artifact PATH]",
        "[--ci-reports DIR]",
        "[--runs N]",
        "[--results DIR]",
        "[--doc PATH]",
    ):
        assert shown in usage, usage


def test_importing_the_script_loads_no_qt_and_nothing_of_tinyh5() -> None:
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]); import measure_m6; "
        "print(sorted({m.split('.')[0] for m in sys.modules if m.startswith(('PySide6', "
        "'shiboken6', 'tinyh5', 'h5py', 'numpy', 'pyqtgraph'))}))"
    )
    done = subprocess.run(
        [sys.executable, "-c", code, _SCRIPTS_DIR],
        cwd=_REPO, capture_output=True, text=True, timeout=120, check=False,
        env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"},
    )  # fmt: skip
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.strip() == "[]"
