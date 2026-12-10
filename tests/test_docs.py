"""The user documentation of Milestone 6 (contract 9, wave 4: what W4-A and W4-B "must test").

The documents: ``README.md``, ``docs/RELEASING.md``, ``docs/ARCHITECTURE.md``, the Milestone 6
entry of ``CHANGELOG.md`` and ``docs/PERFORMANCE.md`` up to its Milestone 1 section (the generated
summary block and the hand-written "Milestones 1-5 in brief").

* W4-A (links, images, commands): every relative link and image resolves (the file exists in the
  repository; a ``#anchor`` names one of its headings, as GitHub derives them); every repository
  path named in code exists; the README shows the four screenshots of 2.6 (1280 × 800 PNGs of at
  most 300 KB). Every quoted command uses real flags: a ``--flag`` after one of TinyH5's programs
  (``scripts/<name>.py``, ``tinyh5``, the installed app, the AppImage) is in that program's own
  ``--help`` output; after an outside tool it is one of that tool's documented options in
  :data:`EXTERNAL_FLAGS`; named without a program it is in some TinyH5 ``--help`` or in that
  table. The shortcut table is the action table of ``tinyh5/ui/actions.py``; RELEASING's job and
  step tables are ``release.yml``'s (read with Ruby's YAML reader, as
  ``tests/packaging/test_workflows.py`` reads it; skipped without Ruby).
* W4-B (numbers): each "Milestones 1-5 in brief" bullet quotes only numbers that occur in its
  milestone's generated section, and the shipped-app numbers that README, ARCHITECTURE and
  CHANGELOG quote are the generated block's (a block re-rendered with new numbers fails here
  until they are updated too).
"""

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile
from collections import Counter
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from functools import cache
from pathlib import Path, PurePosixPath
from typing import Any, Final, cast

import pytest

_SCRIPTS_DIR = str(Path(__file__).resolve().parents[1] / "scripts")
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

import measure_m1 as m1  # noqa: E402  (needs scripts/ on sys.path)
import measure_m6 as m6  # noqa: E402

from tinyh5.ui import actions  # noqa: E402

REPO: Final = Path(__file__).resolve().parents[1]
SCRIPTS: Final = REPO / "scripts"
README: Final = REPO / "README.md"
RELEASING: Final = REPO / "docs" / "RELEASING.md"
ARCHITECTURE: Final = REPO / "docs" / "ARCHITECTURE.md"
CHANGELOG: Final = REPO / "CHANGELOG.md"
PERFORMANCE: Final = REPO / "docs" / "PERFORMANCE.md"
RELEASE_YML: Final = REPO / ".github" / "workflows" / "release.yml"
DOCS: Final = (README, RELEASING, ARCHITECTURE, CHANGELOG, PERFORMANCE)
#: The hand-written documents whose commands are checked (PERFORMANCE's block is written by
#: ``measure_m6.py``, which also names its hidden per-part option; its brief quotes no command).
COMMAND_DOCS: Final = (README, RELEASING, ARCHITECTURE, CHANGELOG)

M6_ENTRY: Final = "### Milestone 6: Ship"
#: The README screenshots (2.6) and their limits.
SCREENSHOTS: Final = tuple(
    f"docs/screenshots/{name}.png"
    for name in ("browse-light", "plot-dark", "image-light", "search-dark")
)
SHOT_SIZE: Final = (1280, 800)
MAX_SHOT_BYTES: Final = 300_000

#: Options of the outside tools the docs quote, each a documented option of that tool (its manual
#: or ``--help``): ``uv sync``/``run``/``lock``, ``gh`` (``pr``, ``api``, ``run``, ``release``,
#: ``workflow``), ``codesign``, ``xcrun notarytool``, ``spctl``, GNU ``sha256sum`` and Perl
#: ``shasum``, ``apt-get``, GNU binutils' ``strip``, ``ruff format``, ``mypy`` and the AppImage
#: type-2 runtime's own option.
#: A flag not listed here fails the test until it is checked and added.
EXTERNAL_FLAGS: Final[Mapping[str, frozenset[str]]] = {
    "uv": frozenset(
        {
            "--all-groups",
            "--check",
            "--directory",
            "--group",
            "--locked",
            "--no-dev",
            "--no-sync",
            "--python-platform",
        }
    ),
    "gh": frozenset(
        {
            "--add-label",
            "--base",
            "--branch",
            "--draft",
            "--head",
            "--log-failed",
            "--notes-file",
            "--paginate",
            "--ref",
            "--remove-label",
            "--title",
            "--workflow",
        }
    ),
    "codesign": frozenset(
        {
            "--deep",
            "--force",
            "--options",
            "--sign",
            "--strict",
            "--timestamp",
            "--verbose",
            "--verify",
        }
    ),
    "xcrun": frozenset({"--issuer", "--key", "--key-id", "--timeout", "--wait"}),
    "spctl": frozenset({"--context"}),
    "sha256sum": frozenset({"--check", "--ignore-missing"}),
    "shasum": frozenset({"--check", "--ignore-missing"}),
    "apt-get": frozenset({"--no-install-recommends"}),
    "strip": frozenset({"--strip-debug"}),
    "ruff": frozenset({"--check"}),
    "mypy": frozenset({"--strict"}),
    "pytest": frozenset(),
    "AppImage": frozenset({"--appimage-extract"}),
}

_FENCE: Final = re.compile(r"^[ \t]*```[^\n]*\n(.*?)^[ \t]*```[ \t]*$", re.M | re.S)
_SPAN: Final = re.compile(r"(?<!`)`([^`]+)`(?!`)")
_LINK: Final = re.compile(r"(!?)\[((?:[^\[\]]|\[[^\[\]]*\])*)\]\(([^()\s]+)(?:\s+\"[^\"]*\")?\)")
_HEADING: Final = re.compile(r"^(#{1,6})[ \t]+(.+?)[ \t#]*$", re.M)
_HELP_FLAG: Final = re.compile(r"(?<![\w-])--[a-z][a-z0-9-]*")
_NUMBER: Final = re.compile(r"(?<![\w.])\d+(?:,\d{3})*(?:\.\d+)?")
#: Top-level folders whose paths the docs name in code (``fixtures/`` is generated, not committed).
_REPO_DIRS: Final = ("tinyh5/", "tests/", "scripts/", "packaging/", "docs/", ".github/")
#: Paths written relative to the package (ARCHITECTURE's module map).
_PACKAGE_DIRS: Final = ("core/", "services/", "ui/", "worker/")
_PLACEHOLDER: Final = re.compile(r"[*<>{}…\[\]$%]")
#: Suffixes of the files the docs name (a dotted last part with another suffix is code).
_FILE_SUFFIXES: Final = frozenset(
    {
        ".py", ".md", ".yml", ".spec", ".iss", ".plist", ".svg", ".png", ".icns", ".ico",
        ".xml", ".desktop", ".txt", ".dat", ".json", ".toml", ".lock", ".sh",
    }
)  # fmt: skip


# --------------------------------------------------------------------------------------------
# Reading the documents
# --------------------------------------------------------------------------------------------


@cache
def doc_text(path: Path) -> str:
    """The part of ``path`` this test checks: CHANGELOG's Milestone 6 entry, PERFORMANCE up to
    its Milestone 1 title, every other document whole."""
    text = path.read_text(encoding="utf-8")
    if path == CHANGELOG:
        start = text.index(M6_ENTRY)
        return text[start : text.index("\n### Milestone", start + len(M6_ENTRY))]
    if path == PERFORMANCE:
        return text[: text.index(m1.TITLE)]
    return text


def prose(text: str) -> str:
    """``text`` without its fenced code blocks."""
    return _FENCE.sub("", text)


def code_commands(text: str) -> Iterator[str]:
    """Each logical line of every fenced block (backslash continuations joined) and every inline
    code span (a line break inside it read as a space)."""
    for block in _FENCE.findall(text):
        pending = ""
        for raw in block.splitlines():
            if raw.rstrip().endswith("\\"):
                pending += raw.rstrip()[:-1] + " "
                continue
            yield pending + raw
            pending = ""
        if pending:
            yield pending
    for span in _SPAN.findall(prose(text)):
        yield " ".join(span.split())


def slug(title: str) -> str:
    """GitHub's anchor for a heading: link texts kept, lower case, every character but letters,
    digits, ``_``, ``-`` and spaces dropped, spaces as ``-``."""
    title = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", title)
    return re.sub(r"[^\w\- ]", "", title.strip().lower()).replace(" ", "-")


@cache
def anchors(path: Path) -> frozenset[str]:
    """Every heading anchor of ``path`` (repeated headings get ``-1``, ``-2``, … as on GitHub)."""
    seen: Counter[str] = Counter()
    found: set[str] = set()
    for match in _HEADING.finditer(prose(path.read_text(encoding="utf-8"))):
        base = slug(match.group(2))
        found.add(base if seen[base] == 0 else f"{base}-{seen[base]}")
        seen[base] += 1
    return frozenset(found)


def links(text: str) -> Iterator[tuple[bool, str, str]]:
    """``(is_image, text, target)`` of every inline link and image outside code."""
    for match in _LINK.finditer(_SPAN.sub("", prose(text))):
        yield match.group(1) == "!", match.group(2), match.group(3)


def table_rows(text: str, header: str) -> list[list[str]]:
    """The cells of the Markdown table whose header line starts with ``header``."""
    lines = text.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(header))
    rows: list[list[str]] = []
    for line in lines[start + 2 :]:
        if not line.startswith("|"):
            break
        rows.append([cell.strip() for cell in line.strip().strip("|").split("|")])
    return rows


def ticked(cell: str) -> list[str]:
    """The code spans of a table cell."""
    return _SPAN.findall(cell)


# --------------------------------------------------------------------------------------------
# Links, images and paths
# --------------------------------------------------------------------------------------------


def link_problems(doc: Path, text: str, root: Path = REPO) -> tuple[list[str], int]:
    """What is wrong with the relative links and images of ``text`` (the document ``doc``
    inside ``root``), and how many there are; web links are not followed."""
    problems: list[str] = []
    found = 0
    for _image, _text, target in links(text):
        if re.match(r"(?i)(https?|mailto):", target):
            continue
        found += 1
        name, _, anchor = target.partition("#")
        path = (doc.parent / name).resolve() if name else doc
        if not path.is_relative_to(root.resolve()) or not path.exists():
            problems.append(f"{target}: no such file in the repository")
        elif anchor and (path.suffix != ".md" or anchor not in anchors(path)):
            problems.append(f"{target}: {path.name} has no heading #{anchor}")
    return problems, found


@pytest.mark.parametrize("doc", DOCS, ids=lambda p: p.name)
def test_relative_links_and_images_resolve(doc: Path) -> None:
    problems, found = link_problems(doc, doc_text(doc))
    assert not problems, f"{doc.name}: {problems}"
    if doc in (README, RELEASING):
        assert found, f"{doc.name} links no repository file"


def test_the_readme_shows_the_four_screenshots() -> None:
    images = [(text, target) for image, text, target in links(doc_text(README)) if image]
    assert [target for _text, target in images] == list(SCREENSHOTS)
    for text, target in images:
        assert len(text.split()) >= 5, f"{target}: alt text {text!r} does not describe the shot"
        data = (REPO / target).read_bytes()
        assert len(data) <= MAX_SHOT_BYTES, f"{target}: {len(data):,} bytes"
        assert data[:8] == b"\x89PNG\r\n\x1a\n", target
        assert data[12:16] == b"IHDR", target
        assert struct.unpack(">II", data[16:24]) == SHOT_SIZE, target


def repository_paths(text: str) -> Iterator[str]:
    """Every repository path named in code: a token starting with a top-level folder (or a
    package folder, as ARCHITECTURE writes them), without placeholders or wildcards."""
    for command in code_commands(text):
        for word in re.split(r"[\s,;()\"'`=]+", command):
            token = word.split("::", 1)[0].rstrip(".:")
            if _PLACEHOLDER.search(token) or "/" not in token:
                continue
            suffix = PurePosixPath(token).suffix
            if suffix and suffix not in _FILE_SUFFIXES:
                continue  # ``ui/external.open_url``: a module and its function
            if token.startswith(_REPO_DIRS):
                yield token
            elif token.startswith(_PACKAGE_DIRS):
                yield f"tinyh5/{token}"


@pytest.mark.parametrize("doc", DOCS, ids=lambda p: p.name)
def test_repository_paths_named_in_code_exist(doc: Path) -> None:
    named = set(repository_paths(doc_text(doc)))
    missing = sorted(path for path in named if not (REPO / path).exists())
    assert not missing, f"{doc.name} names paths that do not exist: {missing}"
    if doc in (README, RELEASING, ARCHITECTURE):
        assert named, f"{doc.name}: no repository path found (the scanner is broken)"


# --------------------------------------------------------------------------------------------
# Commands and flags
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class FlagUse:
    """One ``--flag`` in a quoted command: the program it belongs to (None when the code names
    none) and the command it came from."""

    doc: str
    program: str | None
    flag: str
    command: str


def program_of(token: str) -> str | None:
    """The program a command token starts: a TinyH5 script (``build_release.py``), ``tinyh5``
    (also the installed app and ``python -m tinyh5``), ``AppImage``, or a tool of
    :data:`EXTERNAL_FLAGS`; None for anything else."""
    word = token.strip("[]()\"'")
    match = re.fullmatch(r"(?:.*/)?([a-z0-9_]+\.py)", word)
    if match and (SCRIPTS / match.group(1)).is_file():
        return match.group(1)
    if word in {"tinyh5", "TinyH5", "TinyH5.exe"} or word.endswith("/MacOS/TinyH5"):
        return "tinyh5"
    if word.endswith(".AppImage"):
        return "AppImage"
    if word in EXTERNAL_FLAGS:
        return word
    return None


def flag_uses(doc: Path, text: str | None = None) -> list[FlagUse]:
    """Every ``--flag`` in the commands of ``doc`` (or of ``text``), with its program."""
    uses: list[FlagUse] = []
    for command in code_commands(doc_text(doc) if text is None else text):
        if "--" not in command:
            continue
        try:
            tokens = shlex.split(command, comments=True)
        except ValueError:
            tokens = command.split()
        program: str | None = None
        for raw in tokens:
            token = raw.rstrip(";")
            if token in {"|", "||", "&&", "do", "then"}:
                program = None
                continue
            started = program_of(token)
            if started is not None:
                program = started
            word = token.lstrip("[(")
            if word.startswith("--") and len(word) > 2 and word[2].isalpha():
                flag = re.split(r"[=\])]", word, maxsplit=1)[0].rstrip(".,:")
                uses.append(FlagUse(doc.name, program, flag, command))
            if raw.endswith(";"):
                program = None
    return uses


@cache
def offered(program: str) -> frozenset[str]:
    """The flags a TinyH5 program's ``--help`` names (the AppImage: the app's and the AppImage
    runtime's own)."""
    if program in {"tinyh5", "AppImage"}:
        command = [sys.executable, "-m", "tinyh5", "--help"]
    else:
        command = [sys.executable, str(SCRIPTS / program), "--help"]
    env = dict(os.environ, PYTHONUTF8="1", COLUMNS="200")
    # An empty temporary working folder, never the checkout: a script that takes ``--help`` for
    # an output folder must not leave a ``--help/`` folder in the repository.
    with tempfile.TemporaryDirectory(prefix="tinyh5-help-") as cwd:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            encoding="utf-8",
            cwd=cwd,
            env=env,
            timeout=180,
            check=False,
        )
    assert result.returncode == 0, f"{program} --help: {result.stderr}"
    assert "usage:" in result.stdout.lower(), f"{program} --help printed no usage"
    flags = frozenset(_HELP_FLAG.findall(result.stdout))
    assert "--help" in flags, f"{program} --help printed no options: {result.stdout!r}"
    if program == "AppImage":
        flags |= EXTERNAL_FLAGS["AppImage"]
    return flags


def own_programs() -> list[str]:
    """``tinyh5`` and every TinyH5 script any of the documents names in code."""
    named = {"tinyh5"}
    for doc in COMMAND_DOCS:
        for command in code_commands(doc_text(doc)):
            for token in command.split():
                program = program_of(token)
                if program is not None and program not in EXTERNAL_FLAGS:
                    named.add(program)
    return sorted(named)


def flag_problems(uses: list[FlagUse]) -> list[str]:
    """Flags their program does not offer (TinyH5's: its ``--help``; outside tools':
    :data:`EXTERNAL_FLAGS`)."""
    problems: list[str] = []
    for use in uses:
        if use.program is None:
            continue
        if use.program in EXTERNAL_FLAGS and use.program != "AppImage":
            allowed = EXTERNAL_FLAGS[use.program]
        else:
            allowed = offered(use.program)
        if use.flag not in allowed:
            problems.append(f"{use.program} has no {use.flag}: {use.command}")
    return problems


def unknown_flags(uses: list[FlagUse]) -> list[str]:
    """Flags named without a program that no TinyH5 program and no outside tool offers."""
    known: set[str] = set().union(*EXTERNAL_FLAGS.values())
    for program in own_programs():
        known |= offered(program)
    return sorted({use.flag for use in uses if use.program is None and use.flag not in known})


@pytest.mark.parametrize("doc", COMMAND_DOCS, ids=lambda p: p.name)
def test_quoted_commands_use_real_flags(doc: Path) -> None:
    problems = flag_problems(flag_uses(doc))
    assert not problems, f"{doc.name}: {problems}"


@pytest.mark.parametrize("doc", COMMAND_DOCS, ids=lambda p: p.name)
def test_flags_named_without_a_program_are_real(doc: Path) -> None:
    unknown = unknown_flags(flag_uses(doc))
    assert not unknown, f"{doc.name} names flags no program offers: {unknown}"


def test_the_command_scanner_finds_the_commands_of_the_docs() -> None:
    """The scanner itself: the README and RELEASING commands it must attribute."""
    readme = {(use.program, use.flag) for use in flag_uses(README)}
    assert {
        ("build_release.py", "--target"),
        ("check_bundle.py", "--installer"),
        ("smoke_release.py", "--fixture"),
        ("measure_m6.py", "--bundle"),
        ("measure_m3.py", "--cold"),
        ("make_fixtures.py", "--ci"),
        ("tinyh5", "--self-test"),
        ("AppImage", "--install-desktop-integration"),
        ("uv", "--python-platform"),
    } <= readme
    releasing = {(use.program, use.flag) for use in flag_uses(RELEASING)}
    assert {
        ("measure_m6.py", "--ci-reports"),
        ("build_release.py", "--sign-sha1"),
        ("gh", "--add-label"),
        ("codesign", "--verify"),
    } <= releasing
    assert ("uv", "--no-sync") in {
        (use.program, use.flag) for use in flag_uses(README) if "build_release.py" in use.command
    }


def test_the_checks_catch_a_wrong_flag_link_anchor_and_path(tmp_path: Path) -> None:
    """Each check fails on a document with one mistake of its kind (and passes the good lines)."""
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "OTHER.md").write_text("# Other\n\n## The part\n", encoding="utf-8")
    doc = tmp_path / "README.md"
    text = (
        "# Title\n\n## Install it\n\n[ok](docs/OTHER.md#the-part) [here](#install-it) "
        "[gone](docs/GONE.md) [wrong](docs/OTHER.md#no-such-part) [web](https://example.org/x)\n\n"
        "```sh\n"
        "MallocLargeCache=0 uv run --no-sync python scripts/build_release.py \\\n"
        "  --target macos-arm64 --sign-identty X\n"
        "uv sync --locked --no-such-uv-flag  # comment --not-a-flag\n"
        "```\n\n"
        "Use `smoke_release.py --ldd`, `--self-test-reprot PATH` and `scripts/no_such_tool.py`;"
        " `tinyh5 --version`, `scripts/ship/meta.py`.\n"
    )
    doc.write_text(text, encoding="utf-8")
    problems, found = link_problems(doc, text, root=tmp_path)
    assert found == 4
    assert problems == [
        "docs/GONE.md: no such file in the repository",
        "docs/OTHER.md#no-such-part: OTHER.md has no heading #no-such-part",
    ]
    uses = flag_uses(doc, text)
    assert [(use.program, use.flag) for use in uses] == [
        ("uv", "--no-sync"),
        ("build_release.py", "--target"),
        ("build_release.py", "--sign-identty"),
        ("uv", "--locked"),
        ("uv", "--no-such-uv-flag"),
        ("smoke_release.py", "--ldd"),
        (None, "--self-test-reprot"),
        ("tinyh5", "--version"),
    ]
    assert [problem.split(":")[0] for problem in flag_problems(uses)] == [
        "build_release.py has no --sign-identty",
        "uv has no --no-such-uv-flag",
    ]
    assert unknown_flags(uses) == ["--self-test-reprot"]
    named = sorted(set(repository_paths(text)))
    assert named == ["scripts/build_release.py", "scripts/no_such_tool.py", "scripts/ship/meta.py"]
    assert [path for path in named if not (REPO / path).exists()] == ["scripts/no_such_tool.py"]


# --------------------------------------------------------------------------------------------
# The shortcut table
# --------------------------------------------------------------------------------------------

_ARROWS: Final = {"Up": "↑", "Down": "↓", "Left": "←", "Right": "→"}
#: Qt's modifier names on macOS (``Ctrl`` is Command, ``Meta`` is Control) in Apple's order.
_MAC_GLYPHS: Final = (("Meta", "⌃"), ("Alt", "⌥"), ("Shift", "⇧"), ("Ctrl", "⌘"))


def _split(sequence: str) -> tuple[list[str], str]:
    if sequence.endswith("++"):
        return sequence[:-2].split("+"), "+"
    *modifiers, key = sequence.split("+")
    return modifiers, key


def mac_keys(sequence: str) -> str:
    modifiers, key = _split(sequence)
    assert set(modifiers) <= {name for name, _glyph in _MAC_GLYPHS}, sequence
    glyphs = "".join(glyph for name, glyph in _MAC_GLYPHS if name in modifiers)
    return glyphs + _ARROWS.get(key, key)


def other_keys(sequence: str) -> str:
    modifiers, key = _split(sequence)
    return "+".join([*modifiers, _ARROWS.get(key, key)])


def test_the_shortcut_table_is_the_action_table() -> None:
    section = README.read_text(encoding="utf-8").split("\n## Keyboard shortcuts\n", 1)[1]
    section = section.split("\n## ", 1)[0]
    rows = table_rows(section, "| Menu | Command |")
    documented = Counter(
        (command, tuple(ticked(mac)), tuple(ticked(other))) for _menu, command, mac, other in rows
    )
    expected = Counter(
        (
            spec.text.replace("...", "…"),
            tuple(mac_keys(key) for key in spec.mac),
            tuple(other_keys(key) for key in spec.other),
        )
        for spec in actions._SPECS
        if spec.mac or spec.other
    )
    assert documented == expected
    assert sum(expected.values()) == sum(1 for spec in actions._SPECS if spec.mac or spec.other)


# --------------------------------------------------------------------------------------------
# RELEASING and release.yml
# --------------------------------------------------------------------------------------------

_RUBY_LOADER: Final = (
    'print JSON.generate(YAML.safe_load(File.read(ARGV[0], encoding: "UTF-8")), ascii_only: true)'
)


@pytest.fixture(scope="module")
def release() -> dict[str, Any]:
    ruby = shutil.which("ruby")
    if ruby is None:
        pytest.skip("Ruby is not installed: release.yml is read with ruby -ryaml (8.1)")
    result = subprocess.run(
        [ruby, "-ryaml", "-rjson", "-e", _RUBY_LOADER, str(RELEASE_YML)],
        capture_output=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr.decode("utf-8", "replace")
    data = json.loads(result.stdout.decode("ascii"))
    assert isinstance(data, dict)
    return cast(dict[str, Any], data)


def job_names(job: Mapping[str, Any]) -> list[str]:
    """The names GitHub shows for a job, its ``matrix`` expressions expanded."""
    name = str(job["name"])
    keys = re.findall(r"\$\{\{\s*matrix\.([\w-]+)\s*\}\}", name)
    if not keys:
        return [name]
    matrix = job["strategy"]["matrix"]
    legs = matrix.get("include") or [{key: value} for key in keys for value in matrix[key]]
    names = []
    for leg in legs:
        shown = name
        for key in keys:
            shown = re.sub(r"\$\{\{\s*matrix\." + re.escape(key) + r"\s*\}\}", str(leg[key]), shown)
        names.append(shown)
    return names


def test_releasing_names_the_jobs_and_steps_of_release_yml(release: dict[str, Any]) -> None:
    text = RELEASING.read_text(encoding="utf-8")
    expected = {
        shown: [str(step["name"]) for step in job["steps"]]
        for job in release["jobs"].values()
        for shown in job_names(job)
    }
    steps = {
        shown: [name.strip() for name in cells[1].split(";")]
        for cells in table_rows(text, "| Job | Steps |")
        for shown in ticked(cells[0])
    }
    assert steps == expected
    jobs = [
        shown
        for cells in table_rows(text, "| Job (as GitHub shows it) |")
        for shown in ticked(cells[0])
    ]
    assert sorted(jobs) == sorted(expected)
    # Step names quoted in the prose ("Check Inno Setup") are steps of release.yml.
    every_step = {name for names in expected.values() for name in names}
    plain = " ".join(_SPAN.sub("", prose(text)).split())
    quoted = set(re.findall(r'"([^"]+)"', plain))
    looks_like_a_step = re.compile(
        r"(Check|Smoke-test|Build|Import|Remove|Write|Upload|Install|Sync|Generate|Download"
        r"|Note|Read|Summarize|Set up) .+"
    )
    named = sorted(name for name in quoted if looks_like_a_step.fullmatch(name))
    assert named, "the scanner found no quoted step name"
    assert set(named) <= every_step, (
        f"RELEASING quotes steps release.yml lacks: {sorted(set(named) - every_step)}"
    )


# --------------------------------------------------------------------------------------------
# Numbers (W4-B)
# --------------------------------------------------------------------------------------------


def generated_sections() -> dict[str, str]:
    """Each generated section of docs/PERFORMANCE.md by its script: the text between a script's
    two marker comments, and ``measure_m1``'s from its title to its ``## Notes``."""
    text = PERFORMANCE.read_text(encoding="utf-8")
    sections = {
        match.group(1): match.group(2)
        for match in re.finditer(
            r"<!-- (measure_m\w+)\.py: begin[^\n]*-->(.*?)<!-- \1\.py: end -->", text, re.S
        )
    }
    head = text[text.index(m1.TITLE) :]
    sections["measure_m1"] = head[: head.index("\n## Notes")]
    return sections


def numbers(text: str) -> set[str]:
    return set(_NUMBER.findall(text))


#: Which generated sections each brief bullet quotes.
BRIEF_SOURCES: Final = {
    "1": ("measure_m1",),
    "2": ("measure_m2",),
    "3": ("measure_m3",),
    "4": ("measure_m4",),
    "5": ("measure_m5a", "measure_m5b"),
}


def test_the_brief_quotes_only_numbers_of_its_milestones_generated_section() -> None:
    text = PERFORMANCE.read_text(encoding="utf-8")
    assert text.startswith(m6.BEGIN_MARK)
    brief = text.split(m6.END_MARK, 1)[1]
    assert brief.lstrip("\n").startswith(m6.BRIEF_HEADING + "\n")
    brief = brief[: brief.index(m1.TITLE)]
    sections = generated_sections()
    assert set(sections) == {"measure_m1", "measure_m2", "measure_m3", "measure_m4"} | {
        "measure_m5a",
        "measure_m5b",
        "measure_m6",
    }
    intro, *bullets = brief.split("\n* ")
    assert numbers(intro) <= numbers("\n".join(sections.values()))
    milestones: list[str] = []
    for bullet in bullets:
        match = re.match(r"\*\*Milestone (\d)", bullet)
        assert match is not None, f"a brief bullet names no milestone: {bullet[:60]!r}"
        milestone = match.group(1)
        milestones.append(milestone)
        source = "\n".join(sections[name] for name in BRIEF_SOURCES[milestone])
        missing = sorted(numbers(bullet) - numbers(source))
        assert not missing, f"Milestone {milestone} quotes numbers not in its section: {missing}"
    assert milestones == list(BRIEF_SOURCES)


@dataclass(frozen=True, slots=True)
class Shipped:
    """The shipped-app numbers of the generated block (strings as the block writes them)."""

    app_mib: str
    files: str
    dmg_mb: str
    #: launch label -> (start → event loop, start → worker ready, event loop → worker ready), ms
    startup: dict[str, tuple[str, str, str]]
    selftest_ms: str
    slowest_ms: str


def ms(value: str) -> float:
    return float(value.replace(",", ""))


def shipped() -> Shipped:
    block = generated_sections()["measure_m6"]
    app = re.search(
        r"\| Bundle `TinyH5\.app` \| ([\d.]+) MiB \([\d,]+ bytes\); ([\d,]+) files", block
    )
    dmg = re.search(r"\| Installer `[^`]+\.dmg` \| ([\d.]+) MB", block)
    selftest = re.search(r"\| whole self-test \(`elapsed_ms`\) \| ([\d,]+) ms", block)
    slowest = re.search(r"the slowest exited after ([\d,]+) ms", block)
    assert app is not None, "the generated block lost its bundle row"
    assert dmg is not None, "the generated block lost its installer row"
    assert selftest is not None, "the generated block lost its self-test row"
    assert slowest is not None, "the generated block lost the slowest self-test"
    startup = {
        match.group(1): (match.group(2), match.group(3), match.group(4))
        for match in re.finditer(
            r"^\| \*\*(source|frozen, terminal launch|frozen, policy preset)\*\*[^|]*"
            r"\| ([\d,]+) ms[^|]*\| ([\d,]+) ms[^|]*\| ([\d,]+) ms",
            block,
            re.M,
        )
    }
    assert len(startup) == 3, startup
    return Shipped(
        app.group(1), app.group(2), dmg.group(1), startup, selftest.group(1), slowest.group(1)
    )


def seconds(value: str, places: int) -> str:
    return f"{ms(value) / 1000:.{places}f} s"


def test_readme_quotes_the_shipped_app_numbers_of_the_generated_block() -> None:
    numbers_ = shipped()
    readme = README.read_text(encoding="utf-8")
    performance = readme.split("\n## Performance\n", 1)[1].split("\n## ", 1)[0]
    paragraph = performance[performance.index("The shipped app") :].split("\n\n", 1)[0]
    paragraph = " ".join(paragraph.split())
    worker = {label: ready for label, (_loop, ready, _spawn) in numbers_.startup.items()}
    for quoted in (
        f"{numbers_.app_mib} MiB",
        f"{numbers_.dmg_mb} MB",
        seconds(worker["frozen, policy preset"], 2),
        seconds(worker["frozen, terminal launch"], 2),
        seconds(worker["source"], 2),
        seconds(numbers_.selftest_ms, 1),
    ):
        assert quoted in paragraph, f"README's Performance does not quote {quoted!r}: {paragraph}"


def test_the_worker_start_quoted_in_readme_and_architecture_is_the_blocks() -> None:
    spawn = {label: s for label, (_loop, _ready, s) in shipped().startup.items()}
    frozen = {
        seconds(spawn["frozen, terminal launch"], 2),
        seconds(spawn["frozen, policy preset"], 2),
    }
    source = seconds(spawn["source"], 2)
    for doc in (README, ARCHITECTURE):
        text = " ".join(doc.read_text(encoding="utf-8").split())
        assert any(value in text for value in frozen), f"{doc.name} does not quote {frozen}"
        assert source in text, f"{doc.name} does not quote {source}"


def test_changelog_quotes_the_shipped_app_numbers_of_the_generated_block() -> None:
    numbers_ = shipped()
    entry = numbers(doc_text(CHANGELOG))
    expected = {numbers_.app_mib, numbers_.files, numbers_.dmg_mb, numbers_.slowest_ms}
    for loop, ready, _spawn in numbers_.startup.values():
        expected |= {loop, ready}
    assert expected <= entry, f"CHANGELOG's Milestone 6 entry lacks {sorted(expected - entry)}"
