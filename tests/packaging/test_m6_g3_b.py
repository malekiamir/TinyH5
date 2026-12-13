"""Gate 3 (b) of Milestone 6 (contract section 9, after wave 3): the report block.

Three claims, each tested against the real scripts and the real ``docs/PERFORMANCE.md``:

1. ``measure_m6.py --render-only`` twice on the same results is byte-identical. The results
   come from a real short run of the script (``targets``, ``bundle`` without a bundle, and
   ``startup`` from source), not from hand-made JSON. The renders vary everything that is not
   the results: another day's time zone, another locale, another hash seed, another working
   folder, a relative ``--results``, a copy of the results folder elsewhere, a document that
   already holds the block, and CI reports read once and kept. The results folder itself must
   not change, and the block must not name the home folder, the login name or a temporary
   folder.
2. Every ``TARGET_ROWS`` row is found in the real ``docs/PERFORMANCE.md``. This file parses the
   generated sections itself and checks the script's selection against that parse. It also
   checks the selection against the coverage contract 4.11 lists (every "Cells filled after
   scrolling stops" row, DPR 1 and 2 of "Frame pacing G7", and so on), against the PROMPT 7
   table, and that each quoted row keeps its own Result cell. It checks that the selection does
   not change when the block and a hand-written brief with a decoy table sit above the
   Milestone 1 title.
3. ``measure_m1.py --no-write`` keeps a block placed above its title. The block is real and the
   head is adversarial: a ``## Notes`` heading and the title's text inside a sentence. The file
   must stay byte-identical, and the head must be printed right before the new report with the
   counts the script states. A real write on a copy must keep the head and the notes byte for
   byte, after which ``--render-only`` replaces the block in place.
"""

from __future__ import annotations

import getpass
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

import measure_m1 as m1  # scripts/ is on sys.path (tests/packaging/conftest.py)
import measure_m6 as m6
import pytest

from tests.conftest import FixtureStore

REPO = Path(__file__).resolve().parents[2]
SCRIPTS = REPO / "scripts"
REAL_DOC = REPO / "docs" / "PERFORMANCE.md"
PROMPT_MD = REPO / "PROMPT.md"
RUN_TIMEOUT_S = 900

#: Contract 4.11, literally (not the script's constants).
BEGIN_MARK = "<!-- measure_m6.py: begin (generated; edits between the markers are overwritten) -->"
END_MARK = "<!-- measure_m6.py: end -->"
M1_TITLE = "# TinyH5 performance (Milestone 1: core layer)"
BLOCK_TITLE_PREFIX = "# TinyH5 performance summary (release "
BLOCK_SECTIONS = (
    "## PROMPT 7 targets",
    "## The shipped application",
    "## How these numbers were taken",
)
MISSES = "**misses**"
FULL_PROFILE_HEADING = "## Full profile: `wide_group.h5` with 2,000,004 links"

#: Contract 4.11's list of what ``TARGET_ROWS`` covers: ``(PROMPT 7 target's first words,
#: section heading, row-label prefix)``; every row of the generated section's first table under
#: the heading that starts with the prefix must be quoted under that target. The memory
#: session's own responsiveness rows go to the responsiveness target (PROMPT 7: the watchdog
#: runs "during the scripted session"), its peak-RSS rows to the memory target (wave-3 notes,
#: an amendment of 4.11's "the Memory session rows").
COVERAGE: tuple[tuple[str, str, str], ...] = (
    (
        "Open any file and show the root",
        "## Milestone 2 targets",
        "Open any file and show the root",
    ),
    ("Expand a 2M-child group", FULL_PROFILE_HEADING, "`/wide` first page (1,000 links)"),
    ("Expand a 2M-child group", "## Milestone 2 targets", "Expand the 2M-child group"),
    ("Grid scrolling", "## Milestone 3 targets", "Frame pacing G7, DPR 1"),
    ("Grid scrolling", "## Milestone 3 targets", "Frame pacing G7, DPR 2"),
    ("Grid scrolling", "## Milestone 3 targets", "Cells filled after scrolling stops"),
    ("Jump to row 10¹⁰ − 1", "## Milestone 3 targets", "Jump to row 10^10 − 1"),
    ("First plot of a 10⁹-point column", "## Milestone 4 targets", "First plot: coarse preview"),
    ("Zoom or pan on a cached plot", "## Milestone 4 targets", "Zoom or pan on a cached plot"),
    ("Memory test", "## Milestone 3 targets", "Memory session:"),
    ("Memory test", "## Milestone 4 targets", "Memory session with the plot steps"),
    ("Responsiveness test", "## Milestone 2 targets", "Responsiveness"),
    ("Responsiveness test", "## Milestone 3 targets", "Responsiveness scenarios G1-G7"),
    ("Responsiveness test", "## Milestone 3 targets", "Memory session responsiveness"),
    ("Responsiveness test", "## Milestone 4 targets", "Responsiveness scenarios P1-P6"),
    ("Responsiveness test", "## Milestone 4 targets", "Memory session responsiveness"),
)
#: Every row of these tables starting with this is quoted (under the memory or the
#: responsiveness target, by the rows of COVERAGE above).
MEMORY_SESSION_TABLES = ("## Milestone 3 targets", "## Milestone 4 targets")
#: "M5a/M5b's when present": a responsiveness row of each of their generated target tables.
LATER_RESPONSIVENESS = ("## Milestone 5a targets", "## Milestone 5b targets")


# =============================================================================================
# an independent reader of the report's generated sections
# =============================================================================================
def generated_sections(text: str) -> dict[str, str]:
    """``{name: text}`` of the generated sections: Milestone 1 from the line equal to its title
    to its ``## Notes``, every other ``measure_m<x>.py`` block between its markers, except
    ``measure_m6.py``'s own."""
    sections: dict[str, str] = {}
    lines = text.split("\n")
    if M1_TITLE in lines:
        start = (
            text.index("\n" + M1_TITLE + "\n") + 1 if not text.startswith(M1_TITLE + "\n") else 0
        )
        end = text.find("\n## Notes\n", start)
        sections["m1"] = text[start : end if end >= 0 else len(text)]
    for match in re.finditer(r"^<!-- measure_m(\w+)\.py: begin \(generated[^\n]*-->$", text, re.M):
        suffix = match.group(1)
        if suffix == "6":
            continue
        end = text.index(f"<!-- measure_m{suffix}.py: end -->", match.end())
        sections[f"m{suffix}"] = text[match.end() : end]
    return sections


def cells(line: str) -> list[str]:
    body = line.strip()[1:]
    if body.endswith("|") and not body.endswith("\\|"):
        body = body[:-1]
    return [c.strip() for c in re.split(r"(?<!\\)\|", body)]


def first_table(section: str, heading: str) -> tuple[list[str], list[list[str]]]:
    """Header and rows of the first table after the line ``heading`` (before the next heading)."""
    lines = section.split("\n")
    at = lines.index(heading)
    table: list[list[str]] = []
    for line in lines[at + 1 :]:
        if line.startswith("#"):
            break
        if line.startswith("|"):
            table.append(cells(line))
        elif table:
            break
    assert len(table) >= 3, f"no table under {heading}"
    assert all(re.fullmatch(r":?-{3,}:?", c) for c in table[1]), table[1]
    return table[0], table[2:]


def has_row(text: str, heading: str, prefix: str) -> bool:
    """Whether the generated section holding ``heading`` has a table row under it that starts
    with ``prefix`` (False when no section or no table)."""
    holders = [s for s in generated_sections(text).values() if heading in s.split("\n")]
    if len(holders) != 1:
        return False
    lines = holders[0].split("\n")
    for line in lines[lines.index(heading) + 1 :]:
        if line.startswith("#"):
            break
        if line.startswith("|") and cells(line)[0].startswith(prefix):
            return True
    return False


@dataclass(frozen=True)
class SourceRow:
    section: str
    heading: str
    first: str
    threshold: str
    measured: str
    result: str


def source_rows(text: str, heading: str, prefix: str) -> list[SourceRow]:
    """The rows under ``heading`` in the one generated section that has it, starting with
    ``prefix``; an assertion when no section or more than one has the heading."""
    holders = [n for n, s in generated_sections(text).items() if heading in s.split("\n")]
    assert len(holders) == 1, f"{heading}: in sections {holders}"
    header, rows = first_table(generated_sections(text)[holders[0]], heading)
    lowered = [h.lower() for h in header]
    threshold = next(
        i for i, h in enumerate(lowered) if i and h.startswith(("threshold", "target"))
    )
    measured = next(i for i, h in enumerate(lowered) if i and h.startswith(("measured", "cold")))
    result = lowered.index("result")
    return [
        SourceRow(holders[0], heading, r[0], r[threshold], r[measured], r[result])
        for r in rows
        if r[0].startswith(prefix)
    ]


# =============================================================================================
# running the scripts
# =============================================================================================
def run_script(
    script: str,
    *args: str,
    env: Mapping[str, str] | None = None,
    cwd: Path = REPO,
) -> subprocess.CompletedProcess[str]:
    environ = dict(os.environ if env is None else env)
    environ["PYTHONUTF8"] = "1"
    return subprocess.run(
        [sys.executable, str(SCRIPTS / script), *args],
        cwd=cwd,
        env=environ,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=RUN_TIMEOUT_S,
        check=False,
    )


def tree_hashes(folder: Path) -> dict[str, str]:
    return {
        p.relative_to(folder).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(folder.rglob("*"))
        if p.is_file()
    }


def block_of(text: str) -> str:
    """The text between the markers (which must open the file)."""
    assert text.startswith(BEGIN_MARK + "\n"), text[:200]
    end = text.index(END_MARK)
    return text[len(BEGIN_MARK) : end]


def private_markers(*extra: Path) -> list[str]:
    """Texts the block must never hold: the home folder, the login name, temporary folders."""
    found = [str(Path.home()), os.path.realpath(Path.home())]
    try:
        login = getpass.getuser()
    except (OSError, KeyError, ImportError):
        login = ""
    # a CI runner's account ("runner") names nobody; its home folder is still checked
    if len(login) >= 3 and not os.environ.get("CI"):
        found.append(login)
    for path in extra:
        found += [str(path), os.path.realpath(path)]
    return sorted({m for m in found if len(m.strip(os.sep)) >= 3})


@dataclass
class Measured:
    results: Path
    doc_copy: Path
    stdout: str
    stderr: str
    returncode: int
    #: What ``--render-only`` exits with on these results: 1 when a part reported an error.
    render_code: int
    temp: Path


@pytest.fixture(scope="module")
def measured(tmp_path_factory: pytest.TempPathFactory, fixtures: FixtureStore) -> Measured:
    """One real short ``measure_m6.py`` run: ``targets`` on a copy of the real report,
    ``bundle`` (no bundle: skipped), ``startup`` from source (2 runs), results kept."""
    fixtures.path("zoo", "zoo.h5")
    base = tmp_path_factory.mktemp("g3b_measure")
    doc = base / "PERFORMANCE.md"
    shutil.copyfile(REAL_DOC, doc)
    real_before = REAL_DOC.read_bytes()
    results = base / "results"
    done = run_script(
        "measure_m6.py",
        "--only",
        "targets,bundle,startup",
        "--runs",
        "2",
        "--results",
        str(results),
        "--work",
        str(base / "work"),
        "--doc",
        str(doc),
        "--fixtures",
        str(fixtures.root),
        "--no-write",
    )
    assert REAL_DOC.read_bytes() == real_before, "a --no-write run changed the real report"
    assert doc.read_bytes() == real_before, "a --no-write run changed its --doc"
    errors = any(
        json.loads(path.read_text("utf-8")).get("errors")
        for path in results.glob("*.json")
        if path.name != "machine.json"
    )
    return Measured(results, doc, done.stdout, done.stderr, done.returncode, int(errors), base)


# =============================================================================================
# 1. --render-only twice is byte-identical
# =============================================================================================
@pytest.mark.slow
def test_the_measuring_run_kept_its_results(measured: Measured) -> None:
    detail = measured.stdout[-3000:] + measured.stderr[-3000:]
    # measure_m6.py runs on the release Mac (contract 4.11); elsewhere its exit code must at
    # least agree with the errors its parts saved
    assert measured.returncode == measured.render_code, detail
    if sys.platform == "darwin":
        assert measured.returncode == 0, detail
    names = sorted(p.name for p in measured.results.iterdir())
    assert names == ["bundle.json", "machine.json", "startup.json", "targets.json"], names
    targets = json.loads((measured.results / "targets.json").read_text("utf-8"))
    assert targets["errors"] == [], targets
    assert targets["data"]["missing"] == [], targets


@pytest.mark.slow
def test_render_only_twice_is_byte_identical_whatever_else_differs(
    measured: Measured,
    tmp_path: Path,
    record_property: Callable[[str, object], None],
) -> None:
    results_before = tree_hashes(measured.results)
    original = REAL_DOC.read_text("utf-8")
    docs = {name: tmp_path / f"{name}.md" for name in ("a", "b", "c", "e")}
    for path in docs.values():
        shutil.copyfile(REAL_DOC, path)

    first = run_script(
        "measure_m6.py",
        "--render-only",
        "--results",
        str(measured.results),
        "--doc",
        str(docs["a"]),
    )
    assert first.returncode == measured.render_code, first.stdout[-2000:] + first.stderr[-2000:]
    text_a = docs["a"].read_text("utf-8")

    # another time zone, locale and hash seed, another folder, a relative --results
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    hostile = dict(os.environ)
    hostile.update(
        {"TZ": "Pacific/Kiritimati", "LC_ALL": "C", "LANG": "C", "PYTHONHASHSEED": "4242"}
    )
    relative = os.path.relpath(measured.results, elsewhere)
    second = run_script(
        "measure_m6.py",
        "--render-only",
        "--results",
        relative,
        "--doc",
        str(docs["b"]),
        env=hostile,
        cwd=elsewhere,
    )
    assert second.returncode == measured.render_code, second.stdout[-2000:] + second.stderr[-2000:]
    assert docs["b"].read_bytes() == docs["a"].read_bytes()

    # a copy of the results in another folder (the block never names the folder)
    copied = tmp_path / "copied-results-in-a-longer-folder"
    shutil.copytree(measured.results, copied)
    third = run_script(
        "measure_m6.py", "--render-only", "--results", str(copied), "--doc", str(docs["c"])
    )
    assert third.returncode == measured.render_code
    assert docs["c"].read_bytes() == docs["a"].read_bytes()

    # rendering over a document that already holds the block changes nothing
    again = run_script(
        "measure_m6.py",
        "--render-only",
        "--results",
        str(measured.results),
        "--doc",
        str(docs["a"]),
    )
    assert again.returncode == measured.render_code
    assert docs["a"].read_text("utf-8") == text_a

    # --no-write prints the same block and writes nothing
    before_e = docs["e"].read_bytes()
    printed = run_script(
        "measure_m6.py",
        "--render-only",
        "--no-write",
        "--results",
        str(measured.results),
        "--doc",
        str(docs["e"]),
    )
    assert printed.returncode == measured.render_code
    assert docs["e"].read_bytes() == before_e
    assert block_of(text_a).strip() in printed.stdout
    # the measuring run printed the very block a later --render-only writes from its results
    assert block_of(text_a).strip() in measured.stdout

    # every render printed the same block (only the "wrote <doc>" line differs)
    def shown(done: subprocess.CompletedProcess[str]) -> str:
        return "\n".join(ln for ln in done.stdout.splitlines() if not ln.startswith("wrote "))

    assert shown(first) == shown(second) == shown(third) == shown(again) == shown(printed)

    # the block opens the file, the old report follows unchanged (an old block is replaced)
    block = block_of(text_a)
    rest = (
        original[original.index(END_MARK) + len(END_MARK) :]
        if original.startswith(BEGIN_MARK)
        else f"\n\n{original}"
    )
    assert text_a == f"{BEGIN_MARK}{block}{END_MARK}{rest}"
    assert block.startswith(f"\n\n{BLOCK_TITLE_PREFIX}")
    positions = [block.index(f"\n{heading}\n") for heading in BLOCK_SECTIONS]
    assert positions == sorted(positions), positions
    for marker in private_markers(measured.temp, tmp_path):
        assert marker.lower() not in block.lower(), f"the block names {marker!r}"

    assert tree_hashes(measured.results) == results_before, "--render-only changed --results"
    record_property("g3b_block_lines", block.count("\n"))


def _ci_reports(root: Path) -> Path:
    """CI's downloaded artifacts, as ``actions/download-artifact`` lays them out, with runner
    paths and keys the block must not show, and one unreadable report."""
    phases = [
        {"name": name, "ok": True, "ms": float(10 + i)}
        for i, name in enumerate(
            (
                "runtime",
                "resources",
                "filters",
                "open",
                "read",
                "worker",
                "worker_read",
                "plot",
                "imports",
                "shutdown",
            )
        )
    ]
    files: dict[str, object] = {
        "installer-macos-arm64/bundle-macos-arm64.json": {
            "schema": 1,
            "target": "macos-arm64",
            "version": "0.1.0",
            "ok": True,
            "problems": [],
            "bundle_bytes": 140_240_391,
            "installer": "TinyH5-0.1.0-macos-arm64.dmg",
            "installer_bytes": 41_070_559,
            "files": 357,
            "components": [["PySide6", 58_500_000], ["numpy", 25_300_000]],
            "floor": {
                "binaries": 84,
                "macos_max": [12, 0, 0],
                "offenders": [],
                "per_arch": {"arm64": 84},
            },
            "bundle": "/Users/runner/work/TinyH5/TinyH5/dist/TinyH5.app",
        },
        "installer-macos-arm64/selftest-macos-arm64.json": {
            "schema": 1,
            "ok": True,
            "exit_code": 0,
            "qt_platform": "offscreen",
            "elapsed_ms": 1121.0,
            "wall_ms": 1557.0,
            "phases": phases,
            "version": "0.1.0",
            "log_tail": ["/Users/runner/Library/Logs/TinyH5/tinyh5.log"],
        },
        "installer-macos-arm64/selftest-macos-arm64-cocoa.json": {
            "schema": 1,
            "ok": True,
            "qt_platform": "cocoa",
            "elapsed_ms": 2000.0,
            "wall_ms": 2600.0,
            "phases": phases,
            "version": "0.1.0",
        },
        "installer-windows-x64/bundle-windows-x64.json": {
            "target": "windows-x64",
            "ok": False,
            "problems": ["C:\\Users\\runneradmin\\x: big"],
            "bundle_bytes": 300 * 2**20,
            "installer": "TinyH5-0.1.0-windows-x64-setup.exe",
            "installer_bytes": 90_000_000,
            "files": 900,
            "floor": {"binaries": 120},
        },
    }
    for rel, data in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data), "utf-8")
    broken = root / "installer-linux-x86_64" / "selftest-linux-x86_64.json"
    broken.parent.mkdir(parents=True, exist_ok=True)
    broken.write_text("{not json", "utf-8")
    return root


@pytest.mark.slow
def test_ci_reports_render_byte_identical_and_are_kept_for_later_renders(
    measured: Measured, tmp_path: Path
) -> None:
    ci = _ci_reports(tmp_path / "ci")
    renders: list[bytes] = []
    kept: list[bytes] = []
    for name in ("one", "two"):
        results = tmp_path / f"results-{name}"
        shutil.copytree(measured.results, results)
        doc = tmp_path / f"{name}.md"
        shutil.copyfile(REAL_DOC, doc)
        done = run_script(
            "measure_m6.py",
            "--render-only",
            "--results",
            str(results),
            "--ci-reports",
            str(ci),
            "--doc",
            str(doc),
        )
        assert done.returncode == measured.render_code, done.stdout[-2000:] + done.stderr[-2000:]
        renders.append(doc.read_bytes())
        kept.append((results / "ci.json").read_bytes())
    assert renders[0] == renders[1]
    assert kept[0] == kept[1]

    # a later render without --ci-reports keeps CI's rows (from ci.json)
    later = tmp_path / "later.md"
    shutil.copyfile(REAL_DOC, later)
    done = run_script(
        "measure_m6.py",
        "--render-only",
        "--results",
        str(tmp_path / "results-one"),
        "--doc",
        str(later),
    )
    assert done.returncode == measured.render_code
    assert later.read_bytes() == renders[0]

    block = block_of(renders[0].decode("utf-8"))
    assert "TinyH5-0.1.0-macos-arm64.dmg" in block
    assert "Unreadable reports" in block
    assert "selftest-linux-x86_64.json" in block
    for runner_path in ("/Users/runner", "runneradmin", str(tmp_path)):
        assert runner_path not in block, runner_path


# =============================================================================================
# 2. every TARGET_ROWS row is in the real report
# =============================================================================================
def test_every_target_row_is_found_in_the_real_report() -> None:
    text = REAL_DOC.read_text("utf-8")
    rows, missing = m6.select_target_rows(text)
    assert missing == []
    # each spec, by this file's own reader of the generated sections
    for target, heading, prefix in m6.TARGET_ROWS:
        found = source_rows(text, heading, prefix)
        assert found, f"{heading}: no row starts with {prefix!r}"
        for source in found:
            quoted = [r for r in rows if r["label"].startswith(source.first)]
            assert quoted, f"{source.first!r} ({heading}) is not quoted"
            assert any(
                r["target"] == target
                and r["result"] == source.result
                and r["measured"] == source.measured
                and r["threshold"] == source.threshold
                for r in quoted
            ), (source, quoted)
    # nothing else is quoted: the selection is exactly the rows the specs name
    expected = sum(len(source_rows(text, h, p)) for _t, h, p in m6.TARGET_ROWS)
    optional = 0
    for _t, heading, prefix in m6.OPTIONAL_TARGET_ROWS:
        holders = [s for s in generated_sections(text).values() if heading in s.split("\n")]
        if len(holders) == 1:
            optional += len(source_rows(text, heading, prefix))
    assert len(rows) == expected + optional


def test_the_selection_covers_what_contract_4_11_lists() -> None:
    text = REAL_DOC.read_text("utf-8")
    rows, _missing = m6.select_target_rows(text)
    for target_start, heading, prefix in COVERAGE:
        found = source_rows(text, heading, prefix)
        assert found, f"contract 4.11: {heading} has no row starting with {prefix!r}"
        for source in found:
            assert any(
                r["label"].startswith(source.first)
                and r["target"].startswith(target_start)
                and r["result"] == source.result
                for r in rows
            ), f"contract 4.11: {source.first!r} of {heading} is not quoted under {target_start}"
    for heading in LATER_RESPONSIVENESS:
        assert any(
            r["target"].startswith("Responsiveness test") and heading.lstrip("# ") in r["section"]
            for r in rows
        ), f"no responsiveness row quoted from {heading}"
    # every memory-session row is quoted, and a row is filed by what it measures: an event-loop
    # gap threshold is the responsiveness test, never the memory (peak RSS) test
    for heading in MEMORY_SESSION_TABLES:
        sources = source_rows(text, heading, "Memory session")
        assert len(sources) >= 2, heading
        for source in sources:
            assert any(r["label"].startswith(source.first) for r in rows), source
    for row in rows:
        gap = "max gap" in row["threshold"]
        if row["target"].startswith("Memory test"):
            assert not gap, row
            assert "budget" in row["threshold"] + row["label"], row
        if row["label"].startswith("Memory session") and gap:
            assert row["target"].startswith("Responsiveness test"), row
    # all eight PROMPT 7 targets, in PROMPT 7's order, misses kept bold
    order = [m6.PROMPT_TARGETS.index(r["target"]) for r in rows]
    assert order == sorted(order)
    assert set(order) == set(range(len(m6.PROMPT_TARGETS)))
    source_misses = [
        s.first
        for _t, h, p in m6.TARGET_ROWS
        for s in source_rows(text, h, p)
        if MISSES in s.result
    ]
    quoted_misses = [r["label"] for r in rows if MISSES in r["result"]]
    assert len(quoted_misses) == len(source_misses)
    assert all(any(q.startswith(s) for q in quoted_misses) for s in source_misses)


def test_the_block_quotes_prompt_7_word_for_word() -> None:
    prompt = PROMPT_MD.read_text("utf-8")
    section = prompt[prompt.index("### Performance targets") :]
    _header, rows = first_table("\n" + section.split("\n## ", 1)[0], "### Performance targets")
    assert len(rows) == 6
    for action, target in rows:
        assert f"{action}: {target}" in m6.PROMPT_TARGETS, (action, target)
    assert any(t.startswith("Memory test") for t in m6.PROMPT_TARGETS)
    assert any(t.startswith("Responsiveness test") for t in m6.PROMPT_TARGETS)
    assert len(m6.PROMPT_TARGETS) == 8


def _adversarial_head(block_text: str) -> str:
    """The block and a hand-written brief holding a decoy target table, a ``## Notes``
    heading and the Milestone 1 title inside a sentence (none of which may count)."""
    return (
        f"{BEGIN_MARK}\n\n{block_text.strip()}\n\n{END_MARK}\n\n"
        "## Milestones 1-5 in brief\n\n"
        "* Milestone 1: the core layer; its section starts with "
        f"`{M1_TITLE}` below.\n"
        "* A decoy table that no selection may quote:\n\n"
        "## Milestone 3 targets\n\n"
        "| Target | Threshold | Measured | Result |\n|---|---|---|---|\n"
        "| Memory session decoy | none | 1 ms | **misses** |\n"
        "| Cells filled after scrolling stops (decoy) | none | 1 ms | meets |\n\n"
        "## Notes\n\n* a hand-written note inside the head, not Milestone 1's notes\n\n"
    )


def test_the_selection_ignores_the_block_and_a_hand_written_head() -> None:
    text = REAL_DOC.read_text("utf-8")
    rows, missing = m6.select_target_rows(text)
    head = _adversarial_head(m6.render({}, m6.RunInfo(date="2026-11-29", version="0.1.0"), None))
    rows_with_head, missing_with_head = m6.select_target_rows(head + text)
    assert missing_with_head == missing == []
    assert rows_with_head == rows
    assert not any("decoy" in r["label"] for r in rows_with_head)


# =============================================================================================
# 3. measure_m1.py keeps a block placed above its title
# =============================================================================================
def _doc_with_head(measured: Measured, folder: Path) -> tuple[Path, str]:
    """A copy of the real report with the real rendered block and the adversarial brief
    above the Milestone 1 title (and no block of measure_m6 below it)."""
    original = REAL_DOC.read_text("utf-8")
    if original.startswith(BEGIN_MARK):  # once W4-B wrote the block: start from the report
        original = original[original.index("\n" + M1_TITLE + "\n") + 1 :]
    rendered = folder / "rendered.md"
    rendered.write_text("", "utf-8")
    done = run_script(
        "measure_m6.py", "--render-only", "--results", str(measured.results), "--doc", str(rendered)
    )
    assert done.returncode == measured.render_code, done.stderr[-2000:]
    head = _adversarial_head(block_of(rendered.read_text("utf-8")))
    doc = folder / "PERFORMANCE.md"
    doc.write_text(head + original, "utf-8", newline="\n")
    return doc, head


def _notes_of(text: str) -> str:
    """Milestone 1's notes: from its ``## Notes`` after the title to the end."""
    title_at = text.index("\n" + M1_TITLE + "\n")
    return text[text.index("\n## Notes\n", title_at) :]


@pytest.mark.slow
def test_measure_m1_no_write_keeps_a_block_above_its_title(
    measured: Measured, fixtures: FixtureStore, tmp_path: Path
) -> None:
    doc, head = _doc_with_head(measured, tmp_path)
    before = doc.read_bytes()
    stat = doc.stat()
    assert m1.kept_head(doc) == head
    assert m1.kept_notes(doc) == _notes_of(doc.read_text("utf-8"))

    env = dict(os.environ)
    env["TMPDIR"] = env["TEMP"] = env["TMP"] = str(tmp_path)
    done = run_script(
        "measure_m1.py",
        "--no-write",
        "--skip-sweeps",
        "--runs",
        "1",
        "--fixtures",
        str(fixtures.root),
        "--doc",
        str(doc),
        env=env,
    )
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    assert doc.read_bytes() == before
    assert doc.stat().st_mtime_ns == stat.st_mtime_ns
    # the kept head is printed once, right before the report it would write
    assert done.stdout.count(head) == 1
    assert done.stdout[done.stdout.index(head) + len(head) :].startswith(M1_TITLE + "\n")
    notes = _notes_of(before.decode("utf-8"))
    counts = (
        f"a write keeps the {len(head.splitlines())} lines above the title (printed first) and "
        f"the {len(notes.lstrip(chr(10)).splitlines())} lines from '## Notes' on"
    )
    assert counts in done.stdout, done.stdout[-600:]


@pytest.mark.slow
def test_measure_m1_write_keeps_head_and_notes_and_the_block_is_rerendered_in_place(
    measured: Measured, fixtures: FixtureStore, tmp_path: Path
) -> None:
    doc, head = _doc_with_head(measured, tmp_path)
    notes = _notes_of(doc.read_text("utf-8"))
    env = dict(os.environ)
    env["TMPDIR"] = env["TEMP"] = env["TMP"] = str(tmp_path)
    done = run_script(
        "measure_m1.py",
        "--skip-sweeps",
        "--runs",
        "1",
        "--fixtures",
        str(fixtures.root),
        "--doc",
        str(doc),
        env=env,
    )
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    rewritten = doc.read_text("utf-8")
    assert rewritten.startswith(head + M1_TITLE + "\n")
    assert rewritten.endswith(notes)
    assert rewritten.count(BEGIN_MARK) == 1
    assert rewritten.count(END_MARK) == 1

    # measure_m6 rewrites its block in place: the brief and the report below stay
    again = run_script(
        "measure_m6.py", "--render-only", "--results", str(measured.results), "--doc", str(doc)
    )
    assert again.returncode == measured.render_code
    assert doc.read_text("utf-8") == rewritten
    assert m1.kept_head(doc) == head

    # Milestone 1's rewrite (no --full-wide) drops its full-profile table: the targets part
    # must then report the row as missing (an error, never a silent gap; contract 4.11)
    checked = run_script(
        "measure_m6.py",
        "--only",
        "targets",
        "--no-write",
        "--results",
        str(tmp_path / "targets-results"),
        "--work",
        str(tmp_path / "work"),
        "--doc",
        str(doc),
    )
    assert doc.read_text("utf-8") == rewritten
    targets = json.loads((tmp_path / "targets-results" / "targets.json").read_text("utf-8"))
    missing = targets["data"]["missing"]
    if has_row(rewritten, FULL_PROFILE_HEADING, "`/wide` first page (1,000 links)"):
        assert checked.returncode == 0
        assert missing == []
    else:
        assert checked.returncode == 1
        assert any("`/wide` first page" in m for m in missing), missing
        assert "**Rows not found**" in checked.stdout
