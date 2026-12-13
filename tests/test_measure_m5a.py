"""``scripts/measure_m5a.py`` without measuring (Milestone 5a contract 8.8, W4-B's row):
``--render-only`` on a results folder built here (every part's JSON in the shapes the parts
write) is byte-identical when run twice, places its block after Milestone 4's end marker and
notes, keeps the hand-written *Milestone 5a notes* on a re-render, reports strict misses as
misses (never relaxed), renders parts that did not run, a skipped 1 GB export and part errors,
and ``--clean`` removes measurement and part files.

No Qt, no worker, no fixture is opened: the render reads only the JSON.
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

import measure_m5a as m5a  # noqa: E402  (needs scripts/ on sys.path)
from measure_m2 import Machine  # noqa: E402
from measure_m3 import PartData  # noqa: E402

SCRIPT = _REPO / "scripts" / "measure_m5a.py"
DOC_HEAD = """# TinyH5 performance

Milestone 1-3 text.

<!-- measure_m4.py: begin (generated; edits between the markers are overwritten) -->

# TinyH5 performance (Milestone 4: plotting)

Milestone 4 numbers.

<!-- measure_m4.py: end -->

## Milestone 4 notes

Hand-written Milestone 4 notes.
"""
DOC_TAIL = """
# A later section

Kept as it is.
"""
NOTES = f"{m5a.NOTES_HEADING}\n\nHand-written Milestone 5a notes.\n"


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
        "rss_peak": 388_000_000,
        "worker_rss": None,
        "errors": [],
        "skipped": None,
        "seconds": 31.0,
        "machine": _machine(),
    }
    part.update(extra)
    return part


def _overview(
    flow: str, rows: int, cols: int, factors: list[int], *, first: float, done: float
) -> dict[str, Any]:
    return {
        "flow": flow,
        "rows": rows,
        "cols": cols,
        "factors": factors,
        "decode_bytes": 4_194_304,
        "opened_ms": 6.1,
        "first_part_ms": first - 8.0,
        "first_paint_ms": first,
        "complete_ms": done,
        "complete_painted_ms": done + 5.0,
        "elapsed_ms": done - 8.0,
        "parts": 5,
        "timeline": [[first - 8.0, 512], [done - 10.0, rows]],
        "status": f"{rows:,} × {cols:,} pixels · min 0 · max 255",
        "watchdog": _dog(),
    }


def _detail(k: int, route: str | None, latency: float | None) -> dict[str, Any]:
    if route is None:
        return {"requests": 0, "status": "drawn from the overview", "outcome": "overview",
                "latency_ms": 3.6, "k": k}  # fmt: skip
    return {
        "requests": 1,
        "status": "every pixel drawn",
        "kr": k,
        "kc": k,
        "region": [0, 700 * k, 0, 800 * k],
        "parts": 0 if route == "io" else 6,
        "failures": [],
        "route": route,
        "decode_bytes": 8_388_608 * k,
        "outcome": "detail",
        "mapped_ms": None if latency is None else latency - 2.0,
        "latency_ms": latency,
        "k": k,
    }


def _image_data() -> dict[str, Any]:
    storm = {**_detail(1, "io", 6.2), "events": 200, "requests_during": 9, "frames": 406}
    storm["watchdog"] = _dog(11.1, 3.5)
    box = {
        "asked": [[2, 2], [4, 4]],
        "failures": ["BudgetExceededError", "BudgetExceededError"],
        "routes": [],
        "parts": 2,
        "status": "1,049,076 × 131,372 pixels · drawn from the overview (not enough memory "
        "for a sharper view)",
        "outcome": "refused, drawn from the overview",
        "ms": 20.6,
        "worker_pid_unchanged": True,
    }
    streamed = {**box, "asked": [[2, 2]], "failures": [], "routes": ["worker"], "parts": 4}
    streamed.update(outcome="streamed", ms=77.7)
    return {
        "files": {"img8k_f4": {"bytes": 159_000_000, "seconds": 6.1, "free_before": 7.0e9}},
        "overview": {
            "images_large": [
                _overview("io_build", 2048, 2048, [2, 2], first=38.1 + i, done=54.0)
                for i in range(3)
            ],
            "sparse": [
                _overview("worker_build", 1_049_076, 131_372, [512, 512], first=25.0, done=211.0)
            ]
            * 3,
            "grid": [
                _overview("worker_build", 10**10, 10**6, [2**23, 2**10], first=31.0, done=241.0)
            ]
            * 3,
            "img8k": [_overview("worker_build", 8192, 8192, [8, 8], first=115.0, done=1545.0)] * 3,
        },
        "detail": {
            "images_large": {"1": [_detail(1, "io", 14.2)] * 3}
            | {str(k): [_detail(k, None, None)] * 3 for k in (2, 4, 8)},
            "sparse": {str(k): [_detail(k, "io", 20.0 + 5 * k)] * 3 for k in (1, 2, 4, 8)},
            "img8k": {
                "1": [_detail(1, "io", 29.4)] * 3,
                "2": [_detail(2, "io", 104.0)] * 3,
                "4": [_detail(4, "worker", 291.0)] * 3,
                "8": [_detail(8, None, None)] * 3,
            },
        },
        "storm": {"images_large": [storm] * 3, "sparse": [{**storm, "latency_ms": 31.9}] * 3},
        "device_target": [714, 815],
        "cancel": {
            "file": "img8k",
            "runs": [{"outcome": "stopped", "ui_ms": 3.0, "worker_ms": 5.6, "status": "x"}] * 3,
        },
        "colormap_panel_ms": [2.2, 2.4, 3.4] * 10 + [2.0, 2.1],
        "worker_regions": {
            "img8k k = 4 at 256 MiB": [_detail(4, "worker", 271.0)] * 3,
            "/sparse kr = kc = 2 at 256 MiB": [box] * 3,
            "/sparse kr = kc = 2 at 384 MiB": [streamed] * 3,
        },
        "mapping_controller": {"slices": 406, "max_pixels": 1 << 20, "ms": [2.1, 2.3, 4.9]},
        "percentile_controller_ms": [0.8, 0.9, 2.2],
        "mapping_bench_ms": [2.1] * 60 + [2.6] * 4,
        "percentile_bench_ms": [3.4] * 30 + [3.7] * 2,
    }


def _stats_run(shown: float, *, scans: int = 0, first: float | None = None) -> dict[str, Any]:
    return {
        "phases": ["exact"],
        "arrived_ms": shown - 0.4,
        "shown_ms": shown,
        "worker_scans": scans,
        "scanning_updates": 1 if first else 0,
        "first_partial_after_submit_ms": first,
        "first_values_after_submit_ms": first,
        "partial_gaps_ms": [100.5] if first else [],
    }


def _stats_data() -> dict[str, Any]:
    return {
        "flows": {
            "A": [_stats_run(1.2)] * 3,
            "B": [_stats_run(2.0)] * 3,
            "C": [_stats_run(103.0)] * 3,
            "D": [_stats_run(117.0, scans=1, first=109.0)] * 3,
        },
        "flow_a_priming": {**_stats_run(180.0, scans=1), "cache_files": ["series.tp"]},
        "cancel": [
            {"outcome": "stopped", "ui_ms": 0.7, "worker_ms": 1.4, "partials_before": 0},
            {"outcome": "finished before the stop", "worker_ms": 2.0},
        ],
    }


def _inproc(nbytes: int, mb_s: float) -> dict[str, Any]:
    return {
        "ms": nbytes / 1e3 / mb_s,
        "plan_ms": 1.3,
        "bytes": nbytes,
        "rows": 262_144,
        "mb_s": mb_s,
        "steps": {"read": [56.3, 66.4], "format": [28.3, 41.5], "flush": [0.1], "sync": [1.3]},
        "read_steps": 5,
        "format_steps": 32,
        "write_steps": 0,
        "max_step_cells": 65_534,
        "max_read_decode": 0,
        "decode_bytes": 22_020_096,
        "band_rows": 65_536,
        "read_scratch_peak": 16_766_654,
    }


def _worker_run(nbytes: int, mb_s: float) -> dict[str, Any]:
    return {
        "ms": nbytes / 1e3 / mb_s,
        "rss_before": 80_000_000,
        "rss_peak": 107_000_000,
        "rss_after": 94_000_000,
        "watchdog": _dog(10.9, 0.9),
        "progress": 3,
        "part_left": False,
        "bytes": nbytes,
        "file_bytes": nbytes,
        "mb_s": mb_s,
    }


def _export_data() -> dict[str, Any]:
    big = {k: v for k, v in _inproc(134_276_952, 32.5).items() if k != "steps"}
    big.update(
        reads=[[[0, 0]], [[0, 0]]],
        boxes=[[[0, 2048], [0, 8192]], [[2048, 4096], [0, 8192]]],
        decoded_bytes=268_435_456,
        chunk_bytes=134_217_728,
        values_bytes=268_435_456,
        max_read_decode=134_217_728,
        decode_bytes=268_435_456,
        band_rows=2048,
        read_scratch_peak=336_000_000,
    )
    return {
        "inprocess": {
            "big_table_csv": [_inproc(29_995_487, 27.7)] * 3,
            "series_csv": [_inproc(127_615_190, 81.9)] * 3,
            "big_table_npy": [_inproc(8_913_088, 85.5)] * 3,
        },
        "bigchunk": big,
        "worker": {
            "big_table_csv": [_worker_run(29_995_487, 29.6)] * 3,
            "series_csv": [_worker_run(127_615_190, 83.3)] * 3,
            "big_table_npy": [_worker_run(8_913_088, 73.9)] * 3,
        },
        "cancel": [
            {"outcome": "cancelled", "ui_ms": 37.1, "part_gone_ms": 38.3, "target_written": False}
        ]
        * 3,
        "csv_1gb": {
            **_worker_run(1_037_615_190, 103.5),
            "rss_before": 118_000_000,
            "rss_peak": 129_000_000,
            "free_before": 7.4e9,
        },
    }


def _costs_data() -> dict[str, Any]:
    def child(dpr: int, frame: float, change: float, big: float) -> dict[str, Any]:
        return {
            "exit": 0,
            "wall_s": 2.0,
            "machine": _machine(),
            "cases": {
                "frame 1200×800": [frame] * 31 + [frame + 1.0],
                "colormap change 1200×800": [change] * 31 + [change + 2.0],
                "frame 2560×1440": [big] * 31 + [big + 3.0],
            },
            "dpr": float(dpr),
            "target": [760 * dpr, 1109 * dpr],
            "rss_peak": 204_000_000 * dpr,
        }

    return {"dpr1": child(1, 1.7, 2.0, 6.0), "dpr2": child(2, 5.7, 6.3, 16.5)}


def _native_data() -> dict[str, Any]:
    return {
        "first_paint_ms": [47.5, 43.7, 48.0],
        "storm": {**_detail(1, "io", 17.1), "events": 200},
        "frames": [3.4, 1.8, 3.6],
        "colormap_ms": [4.5, 3.6, 3.3],
    }


def results_parts() -> dict[str, dict[str, Any]]:
    """Every part's JSON as the parts write it (``PartData.to_json``)."""
    native = _part("native", _native_data())
    native["facts"]["screen"] = "Built-in 1512×982 pt, device pixel ratio 2; window 1200×800 pt"
    return {
        "generate": _part("generate", {"files": _image_data()["files"]}, rss_peak=0),
        "image": _part("image", _image_data()),
        "stats": _part("stats", _stats_data()),
        "export": _part("export", _export_data()),
        "costs": _part("costs", _costs_data()),
        "native": native,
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
        "date": "2026-11-14",
        "seconds": 1500.0,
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
    args = m5a.parse_args(["--runs", str(runs)])
    return m5a.render(results, Machine(**machine_json()), args)


def targets(text: str) -> str:
    """The targets table of a rendered section."""
    return text.split("## Milestone 5a targets", 1)[1].split("\n## ", 1)[0]


def target_row(text: str, start: str) -> str:
    rows = [line for line in targets(text).splitlines() if line.startswith(f"| {start}")]
    assert len(rows) == 1, (start, rows)
    return rows[0]


# =============================================================================================
# tests
# =============================================================================================
def test_render_only_is_byte_identical_twice_and_goes_after_milestone_4(tmp_path: Path) -> None:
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
    begin, end = text.index(m5a.BEGIN_MARK), text.index(m5a.END_MARK)
    assert (
        text.index("Hand-written Milestone 4 notes.")
        < begin
        < end
        < text.index("# A later section")
    )
    assert text.count(m5a.BEGIN_MARK) == text.count(m5a.END_MARK) == 1
    block = text[begin:end]
    assert m5a.TITLE in block
    assert "**misses**" not in block
    assert "Errors in this Milestone 5a run" not in block
    # the printed section is the written one
    assert block.split("\n", 2)[2].strip() in first.stdout


def test_a_rerender_keeps_the_milestone_5a_notes(tmp_path: Path) -> None:
    parts = results_parts()
    results = write_results(tmp_path / "results", parts)
    doc = tmp_path / "PERFORMANCE.md"
    doc.write_text(DOC_HEAD, encoding="utf-8")
    assert render_only(results, doc).returncode == 0
    text = doc.read_text("utf-8")
    doc.write_text(text.rstrip("\n") + "\n\n" + NOTES, encoding="utf-8")
    parts["image"]["data"]["mapping_bench_ms"] = [2.0] * 64
    write_results(results, parts)
    assert render_only(results, doc).returncode == 0
    again = doc.read_text("utf-8")
    assert again.endswith(NOTES)
    assert again.count(m5a.BEGIN_MARK) == 1
    assert "median 2.00 ms, max 2.00 ms (n 64)" in again
    assert "median 2.10 ms, max 2.60 ms (n 64)" not in again
    assert again.index(m5a.END_MARK) < again.index(NOTES.split("\n", maxsplit=1)[0])


def test_write_section_without_milestone_4_appends_and_replaces(tmp_path: Path) -> None:
    doc = tmp_path / "doc.md"
    m5a.write_section(doc, "# Section one\n")
    assert doc.read_text("utf-8") == f"{m5a.BEGIN_MARK}\n\n# Section one\n\n{m5a.END_MARK}\n"
    doc.write_text("# Other\n\ntext\n", encoding="utf-8")
    m5a.write_section(doc, "# Section two")
    m5a.write_section(doc, "# Section three")
    text = doc.read_text("utf-8")
    assert text == f"# Other\n\ntext\n\n{m5a.BEGIN_MARK}\n\n# Section three\n\n{m5a.END_MARK}\n"


def test_every_target_row_meets_on_good_numbers() -> None:
    text = rendered(results_parts())
    rows = [line for line in text.splitlines() if line.startswith("| ") and " | " in line]
    table = [line for line in targets(text).splitlines() if line.startswith("| ")]
    verdicts = [line.rsplit("|", 2)[1].strip() for line in table[1:]]
    assert verdicts, table
    assert set(verdicts) <= {"meets", "reported"}, verdicts
    assert verdicts.count("meets") >= 20
    assert any("| frame 2560×1440 |" in line for line in rows)
    for heading in (
        "## Image overviews", "## Image details (zoom and pan)", "## Image mapping and contrast",
        "## Column statistics", "## Data export", "## Image frame costs",
        "## Native platform (Milestone 5a)", "## Milestone 5a parts",
    ):  # fmt: skip
        assert heading in text
    assert "Not run." not in text
    assert "No part logged an ERROR record" in text
    # counts are plain numbers, times are times
    assert "| 9 | 406 | io |" in text


@pytest.mark.parametrize(
    ("path", "value", "row"),
    [
        (("image", "mapping_bench_ms"), [2.0] * 63 + [12.5], "Mapping slice (UI)"),
        (("image", "percentile_bench_ms"), [5.5] * 32, "Percentiles (UI)"),
        (("stats", "flows", "B"), [_stats_run(151.0)], "Statistics: constant shown"),
        (("stats", "flows", "C"), [_stats_run(1001.0)], "Statistics: exact, flow C"),
        (
            ("stats", "flows", "D"),
            [_stats_run(400.0, scans=1, first=301.0)],
            "Statistics: first partial (worker)",
        ),
        (
            ("export", "worker", "big_table_csv"),
            [_worker_run(29_995_487, 30.0), _worker_run(29_995_487, 14.9)],
            "CSV, big_table all 7 fields",
        ),
        (
            ("export", "worker", "series_csv"),
            [_worker_run(127_615_190, 59.9)],
            "CSV, `/series_1e9` rows 0..10^7",
        ),
        (
            ("export", "worker", "big_table_npy"),
            [_worker_run(8_913_088, 39.9)],
            "NPY, big_table's six fixed-size fields",
        ),
        (
            ("export", "csv_1gb", "rss_peak"),
            118_000_000 + 64 * 10**6 + 1,
            "Export memory: the 1 GB CSV",
        ),
        (
            ("export", "cancel"),
            [{"outcome": "cancelled", "ui_ms": 200.5, "part_gone_ms": 201.0}],
            "Worker cancel → cancelled on the UI: export",
        ),
    ],
)
def test_strict_misses_are_reported_as_misses(
    path: tuple[str, ...], value: object, row: str
) -> None:
    parts = results_parts()
    node: Any = parts[path[0]]["data"]
    for key in path[1:-1]:
        node = node[key]
    node[path[-1]] = value
    line = target_row(rendered(parts), row)
    assert line.endswith("| **misses** |"), line


def test_frame_and_detail_misses_are_reported() -> None:
    parts = results_parts()
    cases = parts["costs"]["data"]["dpr2"]["cases"]
    cases["colormap change 1200×800"] = [6.0] * 31 + [25.5]
    cases["frame 1200×800"] = [16.5] * 32
    parts["image"]["data"]["detail"]["sparse"]["8"] = [_detail(8, "io", 250.5)]
    failed = {**_detail(1, "io", None), "outcome": "failed", "failures": ["OSError"]}
    parts["image"]["data"]["detail"]["images_large"]["1"] = [_detail(1, "io", 14.0), failed]
    parts["image"]["data"]["overview"]["images_large"][0]["first_paint_ms"] = 400.5
    parts["image"]["data"]["storm"]["sparse"][0] = {
        **parts["image"]["data"]["storm"]["sparse"][0], "latency_ms": None, "outcome": "failed",
    }  # fmt: skip
    text = rendered(parts)
    for row in (
        "Colormap change → painted, 1200 × 800, DPR 2",
        "Canvas frame, 1200 × 800, DPR 2",
        "Image: detail painted after the zoom event (I/O route), `/sparse`",
        "Image: detail painted after the zoom event (I/O route), `/images/large`",
        "Image: first overview paint",
        "Image: detail painted after the last event of a 2 s wheel storm, `/sparse`",
    ):
        assert target_row(text, row).endswith("| **misses** |"), row
    assert target_row(text, "Canvas frame, 1200 × 800, DPR 1").endswith("| meets |")


def test_missing_parts_skips_and_errors_render(tmp_path: Path) -> None:
    parts = {"costs": results_parts()["costs"]}
    text = rendered(parts)
    assert text.count("Not run.") >= 6
    assert "Not run (`--native`; Milestone 5a does not run it, 13 L-2)." in text
    full = results_parts()
    full["image"]["data"].pop("files")
    full["image"]["data"]["overview"].pop("img8k")
    full["image"]["facts"]["skipped img8k_f4"] = "`img8k_f4.h5` not generated: 2.0 GB free"
    full["export"]["data"].pop("csv_1gb")
    full["export"]["facts"]["skipped csv_1gb"] = "the 1 GB CSV was not written: 2.0 GiB free"
    full["stats"]["errors"] = ["tinyh5.services.stats_service: something failed"]
    full.pop("generate")
    text = rendered(full)
    assert target_row(text, "Image: overview complete (worker), `img8k_f4.h5`").endswith(
        "| not run |"
    )
    assert target_row(text, "Export memory: the 1 GB CSV").endswith("| not run |")
    assert "* `img8k_f4.h5` not generated: 2.0 GB free." in text
    assert "## Errors in this Milestone 5a run" in text
    assert "* `stats`: tinyh5.services.stats_service: something failed" in text
    results = write_results(tmp_path / "results", full)
    done = render_only(results, tmp_path / "doc.md")
    assert done.returncode == 1  # a part reported errors
    assert "part stats reported errors" in done.stderr
    assert m5a.BEGIN_MARK in (tmp_path / "doc.md").read_text("utf-8")


def test_render_only_needs_its_results(tmp_path: Path) -> None:
    done = subprocess.run(
        [sys.executable, str(SCRIPT), "--render-only", "--results", str(tmp_path),
         "--no-write"],
        cwd=_REPO, capture_output=True, text=True, timeout=120, check=False,
    )  # fmt: skip
    assert done.returncode != 0
    assert "machine.json" in done.stderr
    with pytest.raises(SystemExit):
        m5a.parse_args(["--runs", "0"])
    assert m5a.parse_args(["--only", "image,costs"]).only == "image,costs"


def test_clean_removes_measurement_part_and_folder_files(tmp_path: Path) -> None:
    work = tmp_path / "work"
    (work / "image").mkdir(parents=True)
    (work / "image" / "img8k_f4.h5").write_bytes(b"x")
    (work / "elsewhere").mkdir()
    (work / "elsewhere" / "big.csv.123-4.tinyh5-part").write_bytes(b"x")
    (work / "elsewhere" / "keep.txt").write_bytes(b"x")
    (work / "app").mkdir()
    m5a.clean_work(work)
    assert not (work / "image").exists()
    assert not (work / "app").exists()
    assert sorted(p.name for p in (work / "elsewhere").iterdir()) == ["keep.txt"]


def test_parts_and_files_are_the_contracts() -> None:
    assert m5a.PARTS == ("generate", "image", "stats", "export", "costs", "native")
    assert sorted(m5a.OPTIONAL_PARTS) == ["native"]
    assert (m5a.MAP_SLICES, m5a.PERCENTILE_CALLS, m5a.FRAMES, m5a.COLORMAP_CHANGES) == (
        64, 32, 32, 32,
    )  # fmt: skip
    assert m5a.WINDOW == (1200, 800)
    assert m5a.REGION_BUDGETS_MIB[0] == 256
    spec = m5a.FILES["img8k_f4"]
    assert spec.args == (8192, 512)
    assert "compression_opts=1" in spec.script
    assert m5a.CSV_1GB_BYTES == 1_037_615_190
    assert m5a.CSV_1GB_FREE == 3 * 2**30
