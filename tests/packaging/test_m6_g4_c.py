"""Gate 4 (c) of Milestone 6 (contract section 9, after wave 4): the docs.

The duty, claim by claim, against the real files:

1. Every README link and image path exists: relative links resolve inside the repository and
   their anchors name a heading (GitHub's slugs), external links are plain ``https`` URLs (never
   fetched), and the README shows exactly the four committed screenshots.
2. Each screenshot is at most 300 KB (300,000 bytes, ``make_screenshots.MAX_BYTES``), a PNG of
   1280 x 800, and ``docs/screenshots/`` holds nothing else.
3. ``docs/ARCHITECTURE.md`` gained at most 20 lines over Milestone 5b's file. The baseline is
   embedded (each line's SHA-256 prefix), so the check needs no git history; where the 5b blob
   is in the local object store it is read back to prove the baseline (no git command runs).
4. ``CHANGELOG.md`` has the "Milestone 6: Ship" entry, newest first, with its parts (Added,
   Changed from the specification, Deferred, Known limitations) and the test count, whose
   figures add up and, on macOS where they were taken, equal what pytest collects now.
5. ``docs/RELEASING.md`` holds contract 12.0's CI budget (the table row for row, the prices, the
   storage and the three choices; the arithmetic is redone here), the ``release`` label of
   ``release.yml``, the artifact clean-up command byte for byte (and it parses), and every
   secret of 4.10 (equal to the secrets ``release.yml`` reads).
6. Its "First CI run" (section 12 for the user) matches ``release.yml``: the step table holds
   every job's display name and its step names in order, every job name it quotes exists (and
   "must be green" names every job), every step name it quotes is a step of ``release.yml``, and
   the macOS and Windows signing walk-throughs list their job's steps in the job's order.

Beyond the duty, the docs' checkable claims are held against what they describe, because a docs
wave is where text and code drift apart: the 5.5 section titles, the unsigned first-run steps,
6.4's AppImage statement word for word (README and CHANGELOG), the 5.6 notices, the README's test
commands and Linux packages against ``ci.yml``, every script or ``tinyh5`` flag the docs quote
against the program's real ``--help``, the README's command lines against the real parser, the
quoted measurements against ``docs/PERFORMANCE.md``'s generated block, the keyboard-shortcut
table against the action table, artifact and installer names against ``release.yml`` and
``ship.meta``, each start-up number against the launch it names, the frozen-app section's
statements against the code, the budget's job lists against the workflows' conditions, the
clean-up command's filters run through jq, and the README's suite size against pytest's
collection. The workflows are read line by line (no Ruby needed), and that reader is checked
against Ruby's YAML reader where Ruby exists.
"""

from __future__ import annotations

import ast
import difflib
import hashlib
import importlib.util
import json
import os
import re
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile
import urllib.parse
import zlib
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from functools import cache
from pathlib import Path

import pytest
from pytestqt.qtbot import QtBot
from ship import meta  # scripts/ is on sys.path (tests/packaging/conftest.py)

REPO = Path(__file__).resolve().parents[2]
README = REPO / "README.md"
RELEASING = REPO / "docs" / "RELEASING.md"
ARCHITECTURE = REPO / "docs" / "ARCHITECTURE.md"
CHANGELOG = REPO / "CHANGELOG.md"
PERFORMANCE = REPO / "docs" / "PERFORMANCE.md"
SHOTS_DIR = REPO / "docs" / "screenshots"
RELEASE_YML = REPO / ".github" / "workflows" / "release.yml"
CI_YML = REPO / ".github" / "workflows" / "ci.yml"
SCRIPTS = REPO / "scripts"
TIMEOUT_S = 600

# --------------------------------------------------------------------------------------------
# The contract's texts and numbers, literally (not read from the docs under test)
# --------------------------------------------------------------------------------------------
#: 2.6: the four committed screenshots, each 1280 x 800 and at most 300 KB.
SHOT_NAMES = ("browse-light", "plot-dark", "image-light", "search-dark")
SHOT_SIZE = (1280, 800)
SHOT_MAX_BYTES = 300_000

#: 5.5, in this order (README's ``###`` are the three under Install).
README_TITLES = (
    "# TinyH5",
    "## Screenshots",
    "## Install",
    "## Using TinyH5",
    "## Keyboard shortcuts",
    "## Limits",
    "## Building from source",
    "## Building the installers",
    "## Testing",
    "## Performance",
    "## License",
)
README_INSTALL_SUBSECTIONS = ("### macOS", "### Windows", "### Linux")
RELEASING_TITLES = (
    "# Releasing TinyH5",
    "## Version",
    "## Cutting a release",
    "## Secrets",
    "## macOS signing and notarization",
    "## Windows signing",
    "## Linux",
    "## First CI run",
)

#: 5.5: the unsigned-build first-run steps, per README subsection.
FIRST_RUN_STEPS = {
    "### macOS": (
        "System Settings > Privacy & Security > Open Anyway",
        "xattr -dr com.apple.quarantine /Applications/TinyH5.app",
    ),
    "### Windows": ("More info > Run anyway",),
    "### Linux": ("chmod +x", "--install-desktop-integration", "APPIMAGE_EXTRACT_AND_RUN=1"),
}

#: 6.4: "README and CHANGELOG say exactly this" (from its first word on; the first letter may be
#: a capital where a sentence starts).
APPIMAGE_STATEMENT = (
    "running an AppImage registers nothing: no menu entry, icon, MIME type or default. It cannot "
    "register system-wide or make itself the default. On request, "
    "`TinyH5-<v>-linux-x86_64.AppImage --install-desktop-integration` adds, for the current user "
    "only, the menu entry (with `Exec` = the AppImage's current path), the icons and the MIME "
    'package, and refreshes the desktop databases; TinyH5 then appears under "Open With" for '
    "HDF5, HDF and NetCDF files, and the desktop decides the default. Moving the AppImage breaks "
    "the entry until the option runs again; `--remove-desktop-integration` undoes it. "
    "Integration tools (AppImageLauncher, Gear Lever) work as with any AppImage."
)

#: 4.10, every secret (the timestamp URL is optional but still a secret).
SECRETS = (
    "MACOS_CERTIFICATE_P12_BASE64",
    "MACOS_CERTIFICATE_PASSWORD",
    "MACOS_SIGNING_IDENTITY",
    "MACOS_NOTARY_KEY_P8_BASE64",
    "MACOS_NOTARY_KEY_ID",
    "MACOS_NOTARY_ISSUER_ID",
    "WINDOWS_CERTIFICATE_PFX_BASE64",
    "WINDOWS_CERTIFICATE_PASSWORD",
    "WINDOWS_TIMESTAMP_URL",
)

#: 5.6, exactly (the first five are notices, the last the tag error).
CI_NOTICES = (
    (
        "macOS signing skipped: the secret MACOS_CERTIFICATE_P12_BASE64 is not set; the app is "
        "signed ad hoc."
    ),
    "macOS notarization skipped: the secret MACOS_NOTARY_KEY_P8_BASE64 is not set.",
    (
        "Windows signing skipped: the secret WINDOWS_CERTIFICATE_PFX_BASE64 is not set; the "
        "installer is unsigned."
    ),
    (
        "macOS signing skipped: this run does not sign (only version tags and manual runs with "
        "sign=true do); the app is signed ad hoc."
    ),
    (
        "Windows signing skipped: this run does not sign (only version tags and manual runs with "
        "sign=true do); the installer is unsigned."
    ),
)
CI_ERROR = (
    "A signed macOS release must be notarized: set MACOS_NOTARY_KEY_P8_BASE64, "
    "MACOS_NOTARY_KEY_ID and MACOS_NOTARY_ISSUER_ID, or remove the signing secrets."
)

#: 12.0's budget table, row for row.
BUDGET_ROWS = (
    (
        "| `ci.yml`, pull-request push | `lint`, `test` on Linux, Windows and macOS arm64, "
        "`memory-cap` | Linux ≈ 50, Windows ≈ 40, macOS ≈ 35 | ≈ $2.9 |"
    ),
    (
        "| `ci.yml`, push to `main` | the above plus `test (macos-15-intel)` and `memory` (macOS, "
        "Windows) | plus macOS ≈ 75, Windows ≈ 15 | ≈ $7.7 |"
    ),
    (
        "| `release.yml` (labelled pull request, dispatch or tag) | `version`, `macos` × 2, "
        "`windows`, `linux`, `linux-smoke`, `checksums` | macOS ≈ 50, Windows ≈ 25, Linux ≈ 45 "
        "| ≈ $3.6 |"
    ),
)
#: 12.0's prices sentence (whitespace-normalised).
BUDGET_PRICES = (
    "A private repository draws on the account's included amount: $12 of compute and 500 MB of "
    "artifact storage a month on Free, $18 and 1 GB on Pro; Linux costs $0.006, Windows $0.010 "
    "and macOS $0.062 a minute; storage accrues hourly and is shared with Packages; without a "
    "payment method, jobs are **blocked** once the compute is used up. Standard runners are "
    "free in a public repository."
)
#: 12.0's other facts that RELEASING repeats (in its own words around them).
BUDGET_FACTS = (
    "about 260 MB",
    "41 and 45 MB",
    "at most 360 MB",
    "Kept 3 days, one run uses about 26 MB-months",
    "Free's 500 MB holds about 19 runs a month",
    "a tag run keeps 30 days",
    "260 MB-months, half of Free",
    "about four unlabelled pull-request pushes a month, or two labelled ones",
    "a bring-up of 10-20 pushes does not fit",
    "a **public** repository",
    "a **payment method with a budget**",
    "a **slow bring-up**",
    "about $50 on top of Free's included $12",
    "8 unlabelled pushes at $2.9",
    "6 labelled ones at $6.5",
    "push `ci.yml` fixes without the label",
    "add the label `release` only when packaging must be tested and remove it after a green run",
    "rely on both workflows' `concurrency` to cancel superseded runs",
)
#: 12.0's clean-up command, byte for byte, and its keep-one-run filter.
CLEANUP_COMMAND = (
    'gh api --paginate "repos/{owner}/{repo}/actions/artifacts?per_page=100" \\\n'
    "  -q '.artifacts[] | select(.expired == false) | .id' |\n"
    '  while read -r id; do gh api -X DELETE "repos/{owner}/{repo}/actions/artifacts/$id"; done'
)
CLEANUP_KEEP_ONE_RUN = "| select(.workflow_run.id != <run id>)"
#: GitHub's per-minute prices and included amounts of 12.0 [BL1].
PRICE_PER_MINUTE = {"Linux": 0.006, "Windows": 0.010, "macOS": 0.062}
FREE_COMPUTE_USD = 12.0
FREE_STORAGE_MB = 500.0

#: docs/ARCHITECTURE.md at ``fd0a6ff`` (Milestone 5b): its commit, its git blob id and the first
#: 8 hex digits of each line's SHA-256 (UTF-8, without the line end), in order.
ARCH_BASELINE_COMMIT = "fd0a6fff89eefeb1be67420fff24dcadd7385d4a"
ARCH_BASELINE_BLOB = "cba2cc69690ee27799879c6022843460585014ee"
_ARCH_BASELINE_TEXT = (
    "62e74e4d e3b0c442 7a1d9949 2cf67415 5783bbd3 52c11c39 7dbde5e9 cedc9edb 19ee696e "
    "914d1cbc e3b0c442 305b2def e3b0c442 ce940d26 dc75d31a 4d55bba9 4e841fc6 611c3142 "
    "a9710b18 1642accc e3b0c442 09b050c0 343101f3 e172a9f1 bdf999e9 6c12b780 8f59d319 "
    "6d37bd01 d03bf336 963e9509 63e6b51d 1426c780 b1e8425b 1fa401f0 06dd3faf bc8f8719 "
    "e3b0c442 2f6b212d d75eafd7 db948db2 8328da2d 44a80600 fdecbff6 900b3128 f2d39b69 "
    "3ff77188 f345a396 80e9c5d4 69b7d387 fb86dac1 a3851a9e eb6e4cfd 1b02a6e9 ffb58afc "
    "6709c2e2 88c0774e e3b0c442 653b373c 724fe944 cf55490c 55fa8865 5277f8b0 b007df51 "
    "ce59ec27 a58bf36f 733b150e 0e253c2b c3a4f363 e2112045 2e8cca95 583c28ce 62bbd8e5 "
    "4b739c5b 1c13e0f2 e3b0c442 0236374e e3b0c442 f5e2efe6 6e4bf064 f8f58ad7 8b5f09e5 "
    "e88df46c 197c6b36 afeb2c3d 05f537a4 6c447859 f5a2fb6c 6906fd78 887ef2d2 ab6ca2d5 "
    "7f07e791 98c3f57f 6c83c22b e552c1e9 2ae09c9a cd94a1ec 9ecae31b 9e1532f0 1bf4ab81 "
    "d90a8215 8f5adc72 5a24cda4 ac303462 34730dff a6cb4aa4 59f21933 d309859b cf44fe5e "
    "4d3d0efd a35143a9 81cdf5fc 575798de d312973e 90278617 285449c5 a3f6b595 1b6e97ea "
    "9a9d49f6 b8c644c9 1a7c2491 5d6a2edd afd16c49 94061e95 bd692367 7c9e4639 ce9d8cd6 "
    "a243d275 90f04dd5 d8f7f4cc 3d104c7e c351237c 41138e48 c995c37e fd91a3aa e3b0c442 "
    "b8476ef2 e3b0c442 ad6053b6 5afa0627 a145ce64 dc5b9862 dd97cb97 5bac7977 334851ce "
    "4a3e44dd 7c108f4f f105f070 dcdb0654 419d35fd c07558bc 63d79cb8 901027ae 5dc5320b "
    "7b721c3f 08afc6be 635d94ff 39885f72 866f29f0 07a14104 a0847938 455c31bc 40d9f7a2 "
    "56b58f05 bc83611e e3b0c442 bcb2811d ebfe6137 e40fcaa9 7ac4a22e bfd4679e a2823c22 "
    "4b231bf3 e3b0c442 e3428e05 e3b0c442 4ec857bd 33a30662 facb4488 a79c21f6 9065df7d "
    "0b301e22 3513a0c1 dab3484e 24994e56 d59b3513 536081c9 673f2c73 83d19fd3 e3b0c442 "
    "72925a1a 2e4869b2 9cb9fc5d 0da64110 e3b0c442 b0bdd1d5 c57cfe0f 53d12094 851d263b "
    "89726ce0 3935ce3a 9cb94175 29b3ddaa e2c3e8b4 078ffba1 9f17de7f 38d2f741 467b52d6 "
    "61c90303 0224c405 43325cb4 cb9a5b41 c6e4d8b2 344f82bb 57b0c7c6 c3f44c99 aadb1aec "
    "a5db5964 35d47ad3 c31cd23c 2fb893c6 892d877d f1915f3b c464e459 5638b676 71bbeb12 "
    "669e4e3b ea2a96ed ea391c4b e3b0c442 839dca41 0d6b038d ea113770 85ee02a0 e3b0c442 "
    "04bd464c e3b0c442 a7c455d0 07defe4d 5c2e9f4f 6aebd7d4 8cafa057 9e4f38f1 6a65e3d9 "
    "74258ed4 430b70d1 2bb82a6f 54fd3fa1 31ddb51a f297ec9a e3b0c442 166ce35a e3b0c442 "
    "27735368 c9d4bdbc 90232e58 b4d340a2 1fd25727 0eb027d4 4d5cd25c 95a2d5b4 36995b8b "
    "0751e248 68c245a8 413425e7 d4532f4d 4d03a00b 79a75e75 e9b7b120 e3b0c442 720f16aa "
    "e3b0c442 0077afed 733d1214 eb1dd8fd 05bb8d0b 2432cfeb e104ba9b f83dc3bc 6ed9d047 "
    "027ddff8 1fcc5a1b 57bf6019 595288e2 c0386f57 a1cf5c82"
)
ARCH_BASELINE = _ARCH_BASELINE_TEXT.split()
ARCH_BASELINE_HEADINGS = (
    "# TinyH5 Architecture",
    "## 1. Module map",
    "## 2. Thread and process model",
    "## 3. Memory accounting",
    "## 4. Life of a request, from scroll event to painted cell",
    "## 5. Life of a plot request",
    "## 6. Images, statistics and export (Milestone 5a)",
    "## 7. Search, palette, settings and adapters (Milestone 5b)",
)
#: 2.6: "at most 20 added lines: the frozen app (entry, runtime hook, re-exec, worker)".
ARCH_MAX_ADDED = 20
ARCH_FROZEN_TOPICS = ("entry", "runtime hook", "re-exec", "worker")

#: 2.6: the parts of the Milestone 6 entry (the test count is a bullet of Added, as before).
CHANGELOG_PARTS = ("Added", "Changed from the specification", "Deferred", "Known limitations")

#: Milestone 6's new test files outside the gate files (contract 8.1, 8.2, and the final check's
#: documentation checks); the gate files are every ``tests/**/test_m6_g<k>_<letter>.py``.
M6_TEST_FILES = (
    "tests/packaging/test_binfloor.py",
    "tests/packaging/test_build_release.py",
    "tests/packaging/test_bundlecheck.py",
    "tests/packaging/test_frozen_bundle.py",
    "tests/packaging/test_licenses.py",
    "tests/packaging/test_make_app_icon.py",
    "tests/packaging/test_packaging_files.py",
    "tests/packaging/test_rthook.py",
    "tests/packaging/test_ship_linux.py",
    "tests/packaging/test_ship_meta.py",
    "tests/packaging/test_ship_rules.py",
    "tests/packaging/test_ship_smoke.py",
    "tests/packaging/test_ship_windows.py",
    "tests/packaging/test_workflows.py",
    "tests/services/test_desktop_integration.py",
    "tests/test_docs.py",
    "tests/test_make_screenshots.py",
    "tests/test_measure_m6.py",
    "tests/test_selftest.py",
    "tests/test_version.py",
    "tests/ui/test_about.py",
    "tests/ui/test_app_icon.py",
    "tests/ui/test_external.py",
)
GATE_FILE = re.compile(r"test_m6_g(\d+)_[a-z]+\.py")
NUMBER_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6}

#: Flags of programs that are not TinyH5's (the AppImage runtime's own).
APPIMAGE_RUNTIME_FLAGS = frozenset({"--appimage-extract", "--appimage-extract-and-run"})
#: Other programs' flags the docs quote in prose: uv's (checked against ``uv sync --help``) and
#: codesign's (checked against the command lines ``ship.macos`` runs).
UV_FLAGS = frozenset({"--python-platform", "--locked", "--no-dev", "--group", "--all-groups"})
CODESIGN_FLAGS = frozenset({"--sign", "--timestamp", "--force", "--deep", "--options"})
#: Repository paths quoted in the docs start with one of these.
REPO_PATH_PREFIXES = ("tinyh5/", "scripts/", "tests/", "packaging/", "docs/", ".github/")
REPO_TOP_FILES = frozenset(
    {"pyproject.toml", "uv.lock", "LICENSE", "README.md", "CHANGELOG.md", ".gitattributes"}
)


# --------------------------------------------------------------------------------------------
# Markdown helpers
# --------------------------------------------------------------------------------------------
@cache
def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


@dataclass(frozen=True, slots=True)
class Fence:
    info: str
    text: str


def _split_fences(text: str) -> tuple[str, tuple[Fence, ...]]:
    """``text`` with every fenced block's lines blanked (line numbers kept), and the blocks."""
    prose: list[str] = []
    fences: list[Fence] = []
    info: str | None = None
    body: list[str] = []
    for line in text.split("\n"):
        stripped = line.strip()
        if stripped.startswith("```"):
            if info is None:
                info, body = stripped[3:].strip(), []
            else:
                fences.append(Fence(info, "\n".join(body)))
                info = None
            prose.append("")
            continue
        if info is not None:
            body.append(line)
            prose.append("")
        else:
            prose.append(line)
    assert info is None, "an unclosed code fence"
    return "\n".join(prose), tuple(fences)


def _prose(text: str) -> str:
    return _split_fences(text)[0]


def _fences(text: str) -> tuple[Fence, ...]:
    return _split_fences(text)[1]


def _normal(text: str) -> str:
    """Whitespace collapsed to single spaces (Markdown wraps lines anywhere)."""
    return " ".join(text.split())


def _headings(text: str) -> list[str]:
    """Every heading line (``## Title``) outside the code fences, in order."""
    return [
        line.rstrip()
        for line in _prose(text).split("\n")
        if re.match(r"#{1,6} \S", line) is not None
    ]


def _section(text: str, heading: str) -> str:
    """The lines below the heading line ``heading`` up to the next heading of its level or a
    higher one (fenced blocks included)."""
    level = len(heading) - len(heading.lstrip("#"))
    lines, prose = text.split("\n"), _prose(text).split("\n")
    starts = [i for i, line in enumerate(prose) if line.rstrip() == heading]
    assert len(starts) == 1, f"{heading!r} is a heading {len(starts)} times"
    start = starts[0] + 1
    for i in range(start, len(prose)):
        match = re.match(r"(#{1,6}) \S", prose[i])
        if match is not None and len(match.group(1)) <= level:
            return "\n".join(lines[start:i])
    return "\n".join(lines[start:])


def _paragraphs(text: str) -> list[str]:
    """The prose's paragraphs: blank-line separated (fenced blocks are blank), and each list
    item starts a paragraph of its own."""
    chunks = re.split(r"\n\s*\n", _prose(text))
    pieces = [piece for chunk in chunks for piece in re.split(r"\n(?=- |\d+\. )", chunk)]
    return [piece for piece in pieces if piece.strip()]


def _list_item(text: str, number: int) -> str:
    """Item ``number`` of the numbered list in ``text``, with its indented lines."""
    lines: list[str] = []
    for line in _prose(text).split("\n"):
        if not lines:
            if line.startswith(f"{number}. "):
                lines.append(line)
        elif re.match(r"\d+\. ", line) or (line.strip() and not line.startswith(" ")):
            break
        else:
            lines.append(line)
    assert lines, f"no item {number}."
    return "\n".join(lines)


def _bullets(text: str) -> list[str]:
    """The top-level ``- `` items of ``text``, each with its continuation lines, normalised."""
    items: list[list[str]] = []
    open_item = False
    for line in _prose(text).split("\n"):
        if line.startswith("- "):
            items.append([line[2:]])
            open_item = True
        elif open_item and line.startswith(" ") and line.strip():
            items[-1].append(line)
        elif line.strip():
            open_item = False
    return [_normal(" ".join(item)) for item in items]


def _numbered_list(text: str) -> str:
    """The first numbered list of ``text``: its items with their indented lines."""
    lines: list[str] = []
    for line in _prose(text).split("\n"):
        if not lines:
            if re.match(r"1\. ", line):
                lines.append(line)
        elif not line.strip() or line.startswith(" ") or re.match(r"\d+\. ", line):
            lines.append(line)
        else:
            break
    return "\n".join(lines)


def _code_spans(text: str) -> list[tuple[int, str]]:
    """The inline code spans of the prose, with their positions."""
    return [(m.start(), m.group(1)) for m in re.finditer(r"`([^`]+)`", _prose(text))]


def _slug(heading_text: str) -> str:
    """GitHub's anchor for a heading's text."""
    text = heading_text.replace("`", "").strip().lower()
    text = "".join(ch for ch in text if ch.isalnum() or ch in " -_")
    return text.replace(" ", "-")


def _anchors(text: str) -> set[str]:
    seen: dict[str, int] = {}
    anchors: set[str] = set()
    for heading in _headings(text):
        slug = _slug(heading.lstrip("#"))
        count = seen.get(slug, 0)
        anchors.add(slug if count == 0 else f"{slug}-{count}")
        seen[slug] = count + 1
    return anchors


@dataclass(frozen=True, slots=True)
class Link:
    image: bool
    text: str
    target: str


def _links(text: str) -> list[Link]:
    """Inline links and images, reference definitions and HTML ``src``/``href`` of the prose.
    Code spans are masked first, so a ``[`` inside one never starts a link."""
    prose = _prose(text)
    masked = re.sub(r"`[^`]+`", lambda m: "\0" * len(m.group(0)), prose)
    links = [
        Link(m.group(1) == "!", prose[m.start(2) : m.end(2)], m.group(3))
        for m in re.finditer(
            r"(!?)\[([^\[\]]*)\]\(\s*<?([^()\s<>]+)>?(?:\s+\"[^\"]*\")?\s*\)", masked
        )
    ]
    links += [
        Link(False, m.group(1), m.group(2))
        for m in re.finditer(r"^ {0,3}\[([^\]]+)\]:\s*<?(\S+?)>?\s*$", masked, re.MULTILINE)
    ]
    links += [
        Link(m.group(1) == "img", "", m.group(2))
        for m in re.finditer(r"<(img|a)\s[^>]*?(?:src|href)=\"([^\"]+)\"", masked)
    ]
    return links


def _link_problem(doc: Path, target: str) -> str | None:
    if target.startswith("mailto:") or "@" in target.split("#", 1)[0].split("/", 1)[0]:
        return "an e-mail address"
    if re.match(r"[a-z][a-z0-9+.-]*:", target):
        if not target.startswith("https://"):
            return "an external link that is not https"
        return None
    path_part, _, anchor = target.partition("#")
    dest = (doc.parent / urllib.parse.unquote(path_part)).resolve() if path_part else doc
    if dest != REPO and REPO not in dest.parents:
        return "a path outside the repository"
    if not dest.exists() or (
        dest != REPO and not _exists_exactly(dest.relative_to(REPO).as_posix())
    ):
        return "a missing file (as spelled)"
    if anchor:
        if dest.suffix != ".md":
            return "an anchor into a file that is not Markdown"
        if anchor not in _anchors(_read(dest)):
            return f"no heading has the anchor #{anchor} in {dest.relative_to(REPO)}"
    return None


def _png_size(path: Path) -> tuple[int, int]:
    head = path.read_bytes()[:24]
    assert head[:8] == b"\x89PNG\r\n\x1a\n", f"{path.name} is not a PNG"
    assert head[12:16] == b"IHDR", f"{path.name} does not start with IHDR"
    width, height = struct.unpack(">II", head[16:24])
    return int(width), int(height)


# --------------------------------------------------------------------------------------------
# Workflow reader (line based; checked against Ruby's YAML reader where Ruby exists)
# --------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class Job:
    job_id: str
    template: str
    runs_on: str
    condition: str
    steps: tuple[str, ...]
    matrix: Mapping[str, tuple[str, ...]]

    def _expand(self, text: str) -> tuple[str, ...]:
        keys = re.findall(r"\$\{\{\s*matrix\.([\w-]+)\s*\}\}", text)
        if not keys:
            return (text,)
        assert len(set(keys)) == 1, f"{self.job_id}: one matrix key per name, got {keys}"
        values = self.matrix.get(keys[0], ())
        assert values, f"{self.job_id}: no matrix values for {keys[0]}"
        return tuple(re.sub(r"\$\{\{\s*matrix\.[\w-]+\s*\}\}", value, text) for value in values)

    @property
    def names(self) -> tuple[str, ...]:
        """The names GitHub shows (one per matrix value of the name's key)."""
        return self._expand(self.template)

    @property
    def runners(self) -> tuple[str, ...]:
        return self._expand(self.runs_on)


def _unquote(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
        return value[1:-1]
    return value


def _add(values: dict[str, list[str]], key: str, value: str) -> None:
    value = _unquote(value)
    if value.startswith(("${{", "[")) or not value:
        return
    if value not in values.setdefault(key, []):
        values[key].append(value)


def _matrix(body: list[str]) -> dict[str, tuple[str, ...]]:
    values: dict[str, list[str]] = {}
    inside = False
    for line in body:
        if re.match(r"^      matrix:\s*$", line):
            inside = True
            continue
        if inside:
            if line.strip() and len(line) - len(line.lstrip()) <= 6:
                break
            if line.lstrip().startswith("#"):
                continue
            for key, value in re.findall(r'"([\w-]+)"\s*:\s*"([^"]*)"', line):
                _add(values, key, value)
            listed = re.match(r"^\s+([\w-]+): \[(.*)\]\s*$", line)
            if listed is not None:
                for value in listed.group(2).split(","):
                    _add(values, listed.group(1), value)
                continue
            scalar = re.match(r"^\s+(?:- )?([\w-]+): (.+?)\s*$", line)
            if scalar is not None and scalar.group(1) != "include":
                _add(values, scalar.group(1), scalar.group(2))
    return {key: tuple(vals) for key, vals in values.items()}


@cache
def _jobs(path: Path) -> tuple[Job, ...]:
    lines = _read(path).split("\n")
    start = lines.index("jobs:")
    blocks: list[tuple[str, list[str]]] = []
    for line in lines[start + 1 :]:
        if re.match(r"^[^\s#]", line):
            break
        header = re.match(r"^  ([A-Za-z0-9_-]+):\s*$", line)
        if header is not None:
            blocks.append((header.group(1), []))
        elif blocks:
            blocks[-1][1].append(line)
    jobs: list[Job] = []
    for job_id, body in blocks:
        name, runs_on, condition, steps = job_id, "", "", []
        for i, line in enumerate(body):
            if (m := re.match(r"^    name: (.+)$", line)) is not None:
                name = _unquote(m.group(1))
            elif (m := re.match(r"^    runs-on: (.+)$", line)) is not None:
                runs_on = _unquote(m.group(1))
            elif (m := re.match(r"^    if: (.*)$", line)) is not None:
                condition = m.group(1).strip()
                if condition in {">-", ">", "|", "|-"}:
                    more = []
                    for follow in body[i + 1 :]:
                        if follow.strip() and len(follow) - len(follow.lstrip()) <= 4:
                            break
                        more.append(follow.strip())
                    condition = " ".join(part for part in more if part)
            elif (m := re.match(r"^      - name: (.+)$", line)) is not None:
                steps.append(_unquote(m.group(1)))
        jobs.append(Job(job_id, name, runs_on, condition, tuple(steps), _matrix(body)))
    return tuple(jobs)


def _job(path: Path, job_id: str) -> Job:
    found = [job for job in _jobs(path) if job.job_id == job_id]
    assert len(found) == 1, f"{path.name} has no job {job_id}"
    return found[0]


def _all_names(path: Path) -> set[str]:
    return {name for job in _jobs(path) for name in job.names}


def _runs_on_event(job: Job, event: str) -> bool:
    """Whether ``job`` runs on ``event`` (``pull_request``, ``push`` or ``workflow_dispatch``);
    only the condition forms ``ci.yml`` uses are understood."""
    condition = job.condition.replace("${{", "").replace("}}", "").strip()
    if not condition:
        return True
    if condition == "github.event_name != 'pull_request'":
        return event != "pull_request"
    if condition == "github.event_name == 'workflow_dispatch'":
        return event == "workflow_dispatch"
    raise AssertionError(f"{job.job_id}: a condition this test does not read: {job.condition}")


@pytest.mark.skipif(shutil.which("ruby") is None, reason="needs Ruby's YAML reader")
@pytest.mark.parametrize("path", [RELEASE_YML, CI_YML], ids=["release.yml", "ci.yml"])
def test_the_workflow_reader_agrees_with_ruby(path: Path) -> None:
    """The line reader above (used everywhere in this file, also without Ruby) against Ruby's
    YAML reader: job ids in order, names, runners, conditions, step names and the names GitHub
    shows for matrix jobs. Every release step has a name (RELEASING lists them all)."""
    done = subprocess.run(
        ["ruby", "-ryaml", "-rjson", "-e", "puts JSON.generate(YAML.load_file(ARGV[0]))", path],
        capture_output=True,
        text=True,
        timeout=TIMEOUT_S,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    jobs = json.loads(done.stdout)["jobs"]
    mine = _jobs(path)
    assert [job.job_id for job in mine] == list(jobs)
    for job in mine:
        raw = jobs[job.job_id]
        assert job.template == raw.get("name", job.job_id)
        assert job.runs_on == raw["runs-on"]
        assert _normal(job.condition) == _normal(str(raw.get("if", "")))
        steps = raw.get("steps", [])
        assert job.steps == tuple(step["name"] for step in steps if "name" in step)
        if path == RELEASE_YML:
            assert all("name" in step for step in steps), job.job_id
        matrix = raw.get("strategy", {}).get("matrix", {})
        values: dict[str, list[str]] = {}
        for key, listed in matrix.items():
            if key != "include":
                values.setdefault(key, []).extend(str(v) for v in listed)
        include = matrix.get("include", [])
        pairs = (
            re.findall(r'"([\w-]+)":"([^"]*)"', include)
            if isinstance(include, str)
            else [(k, str(v)) for item in include for k, v in item.items()]
        )
        for key, value in pairs:
            if value not in values.setdefault(key, []):
                values[key].append(value)
        keys = re.findall(r"\$\{\{\s*matrix\.([\w-]+)\s*\}\}", job.template)
        names = (
            tuple(job.template.replace(f"${{{{ matrix.{keys[0]} }}}}", v) for v in values[keys[0]])
            if keys
            else (job.template,)
        )
        assert job.names == names, (job.names, names)


# --------------------------------------------------------------------------------------------
# Programs: --help and pytest's collection
# --------------------------------------------------------------------------------------------
def _env() -> dict[str, str]:
    env = dict(os.environ)
    env.update(MallocLargeCache="0", QT_QPA_PLATFORM="offscreen", PYTHONUTF8="1")
    env.pop("PYTEST_ADDOPTS", None)
    return env


@cache
def _help_flags(program: str) -> frozenset[str]:
    """The ``--flags`` of ``scripts/<program>.py --help`` or, for ``tinyh5``, the app's.

    It runs in an empty temporary folder, never in the checkout: a script that took ``--help``
    for an output folder once left a ``--help/`` folder in the checkout on every suite run."""
    command = (
        [sys.executable, "-m", "tinyh5", "--help"]
        if program == "tinyh5"
        else [sys.executable, str(SCRIPTS / f"{program}.py"), "--help"]
    )
    with tempfile.TemporaryDirectory(prefix="tinyh5-help-") as cwd:
        done = subprocess.run(
            command,
            cwd=cwd,
            env=_env(),
            capture_output=True,
            text=True,
            timeout=TIMEOUT_S,
            check=False,
        )
    assert done.returncode == 0, f"{program} --help exited {done.returncode}: {done.stderr}"
    assert "usage:" in done.stdout.lower(), f"{program} --help printed no usage: {done.stdout!r}"
    flags = frozenset(re.findall(r"(?<![\w-])--[a-z0-9][a-z0-9-]*", done.stdout))
    assert "--help" in flags, f"{program} --help printed no options"
    return flags


@cache
def _collected(paths: tuple[str, ...]) -> dict[str, int]:
    """``pytest --collect-only -qq`` on ``paths``: test file (relative, ``/``) -> tests."""
    done = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-qq", "-p", "no:cacheprovider", *paths],
        cwd=REPO,
        env=_env(),
        capture_output=True,
        text=True,
        encoding="utf-8",  # _env() puts the child in UTF-8 mode, whatever this host's code page
        timeout=TIMEOUT_S,
        check=False,
    )
    assert done.returncode == 0, f"collection failed:\n{done.stdout[-3000:]}\n{done.stderr[-3000:]}"
    counts: dict[str, int] = {}
    for line in done.stdout.splitlines():
        match = re.fullmatch(r"(\S+\.py): (\d+)", line.strip())
        if match is not None:
            counts[match.group(1).replace("\\", "/")] = int(match.group(2))
    assert counts, f"no counts in pytest's output:\n{done.stdout[-3000:]}"
    return counts


def _gate_files() -> dict[int, list[str]]:
    by_check: dict[int, list[str]] = {}
    for path in sorted((REPO / "tests").rglob("test_m6_g*_*.py")):
        match = GATE_FILE.fullmatch(path.name)
        if match is not None:
            by_check.setdefault(int(match.group(1)), []).append(path.relative_to(REPO).as_posix())
    return by_check


def _int(text: str) -> int:
    return int(text.replace(",", ""))


# --------------------------------------------------------------------------------------------
# Measurements quoted from docs/PERFORMANCE.md's generated block
# --------------------------------------------------------------------------------------------
_QUANTITY = re.compile(
    r"(?<![\w.,^])(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?"
    r"(?:\s*[-–]\s*(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?)?\s?(ms|s|MiB|MB|×)(?![\w])"
)
_UNIT_SCALE = {"ms": ("time", Decimal(1)), "s": ("time", Decimal(1000))}


@dataclass(frozen=True, slots=True)
class Quantity:
    value: Decimal
    places: int
    unit: str

    @property
    def dimension(self) -> str:
        return _UNIT_SCALE.get(self.unit, (self.unit, Decimal(1)))[0]

    @property
    def base(self) -> Decimal:
        return self.value * _UNIT_SCALE.get(self.unit, (self.unit, Decimal(1)))[1]


def _quantities(text: str) -> list[Quantity]:
    found: list[Quantity] = []
    for match in _QUANTITY.finditer(text):
        unit = match.group(5)
        for whole, fraction in ((match.group(1), match.group(2)), (match.group(3), match.group(4))):
            if whole is None:
                continue
            digits = whole.replace(",", "") + (fraction or "")
            found.append(
                Quantity(Decimal(digits), len(fraction or "") - 1 if fraction else 0, unit)
            )
    return found


def _performance_block() -> str:
    doc = _read(PERFORMANCE)
    begin = doc.index("<!-- measure_m6.py: begin")
    return doc[begin : doc.index("<!-- measure_m6.py: end -->")]


def _quoted_from_block(quantity: Quantity, block: list[Quantity]) -> bool:
    """Whether ``quantity`` is one of the block's values in its unit, rounded half up to the
    places the doc gives (``1.28 s`` quotes ``1,283 ms``)."""
    step = Decimal(1).scaleb(-quantity.places)
    scale = _UNIT_SCALE.get(quantity.unit, (quantity.unit, Decimal(1)))[1]
    for value in block:
        if value.dimension != quantity.dimension:
            continue
        shown = (value.base / scale).quantize(step, rounding=ROUND_HALF_UP)
        if shown == quantity.value:
            return True
    return False


# --------------------------------------------------------------------------------------------
# 1. Links and images
# --------------------------------------------------------------------------------------------
LINKED_DOCS = (README, RELEASING, ARCHITECTURE, CHANGELOG, PERFORMANCE)


@pytest.mark.parametrize("doc", LINKED_DOCS, ids=lambda p: p.relative_to(REPO).as_posix())
def test_every_link_and_image_path_resolves(doc: Path) -> None:
    links = _links(_read(doc))
    if doc == README:
        assert len(links) >= 10, "the README's links were not found"
    problems = [
        f"{link.target}: {problem}"
        for link in links
        if (problem := _link_problem(doc, link.target)) is not None
    ]
    assert problems == [], f"{doc.name}: {problems}"


def test_the_readme_shows_exactly_the_four_screenshots() -> None:
    images = [link for link in _links(_read(README)) if link.image]
    targets = [image.target for image in images]
    expected = [f"docs/screenshots/{name}.png" for name in SHOT_NAMES]
    assert sorted(targets) == sorted(expected), targets
    assert len(set(targets)) == len(targets), "a screenshot is shown twice"
    for image in images:
        alt = _normal(image.text)
        assert len(alt) >= 20, f"{image.target}: alt text {alt!r} does not describe the shot"
    alts = [_normal(image.text) for image in images]
    assert len(set(alts)) == len(alts), "two screenshots share their alt text"
    shown = _section(_read(README), "## Screenshots")
    assert all(target in shown for target in targets), "a screenshot sits outside Screenshots"


def test_each_screenshot_is_a_1280x800_png_of_at_most_300_kb() -> None:
    files = sorted(path.name for path in SHOTS_DIR.iterdir() if not path.name.startswith("."))
    assert files == sorted(f"{name}.png" for name in SHOT_NAMES), files
    for name in SHOT_NAMES:
        path = SHOTS_DIR / f"{name}.png"
        size = path.stat().st_size
        assert 0 < size <= SHOT_MAX_BYTES, f"{path.name}: {size:,} bytes (limit 300,000)"
        assert _png_size(path) == SHOT_SIZE, f"{path.name}: {_png_size(path)}"


def _exists_exactly(relative: str) -> bool:
    """Whether ``relative`` names a repository file or folder with exactly this spelling (a
    case-insensitive file system would accept ``TinyH5.spec`` for ``tinyh5.spec``)."""
    folder = REPO
    for part in Path(relative).parts:
        if part not in os.listdir(folder):
            return False
        folder = folder / part
    return True


def test_every_repository_path_the_docs_quote_exists() -> None:
    sources = {
        README: _read(README),
        RELEASING: _read(RELEASING),
        ARCHITECTURE: _section(_read(ARCHITECTURE), _arch_frozen_heading()),
        CHANGELOG: _m6_entry(),
    }
    missing: list[str] = []
    for doc, text in sources.items():
        tokens = [span for _, span in _code_spans(text)]
        for fence in _fences(text):
            tokens += fence.text.split()
        for raw in tokens:
            token = raw.strip("\"'(),;:")
            if any(ch in token for ch in "<>*{}…$ ") or "::" in token:
                continue
            if not (token.startswith(REPO_PATH_PREFIXES) or token in REPO_TOP_FILES):
                continue
            if not _exists_exactly(token):
                missing.append(f"{doc.name}: {token}")
    assert missing == [], missing


# --------------------------------------------------------------------------------------------
# 2. docs/ARCHITECTURE.md
# --------------------------------------------------------------------------------------------
def _fingerprint(line: str) -> str:
    return hashlib.sha256(line.encode("utf-8")).hexdigest()[:8]


def _lines(text: str) -> list[str]:
    lines = text.split("\n")
    return lines[:-1] if lines and lines[-1] == "" else lines


def test_architecture_gained_at_most_20_lines() -> None:
    now = _lines(_read(ARCHITECTURE))
    assert len(ARCH_BASELINE) == 285
    gained = len(now) - len(ARCH_BASELINE)
    assert gained <= ARCH_MAX_ADDED, f"{gained} lines more than Milestone 5b's 285"
    matcher = difflib.SequenceMatcher(
        a=ARCH_BASELINE, b=[_fingerprint(line) for line in now], autojunk=False
    )
    added = 0
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag in {"insert", "replace"}:
            added += j2 - j1
        assert tag != "delete", f"Milestone 5b's lines {i1 + 1}-{i2} were deleted"
        if tag == "replace":
            assert i2 - i1 <= j2 - j1, f"Milestone 5b's lines {i1 + 1}-{i2} lost text"
    assert added <= ARCH_MAX_ADDED, f"{added} lines added or changed (limit {ARCH_MAX_ADDED})"
    headings = _headings(_read(ARCHITECTURE))
    assert [h for h in headings if h in ARCH_BASELINE_HEADINGS] == list(ARCH_BASELINE_HEADINGS)


def _git_object(sha: str) -> tuple[str, bytes]:
    path = REPO / ".git" / "objects" / sha[:2] / sha[2:]
    if not path.is_file():
        pytest.skip(f"git object {sha[:7]} is not a loose object here (a shallow or packed clone)")
    raw = zlib.decompress(path.read_bytes())
    assert hashlib.sha1(raw, usedforsecurity=False).hexdigest() == sha
    header, _, body = raw.partition(b"\0")
    kind, size = header.decode("ascii").split()
    assert int(size) == len(body)
    return kind, body


def _tree_entry(tree_sha: str, name: str) -> str:
    kind, body = _git_object(tree_sha)
    assert kind == "tree"
    i = 0
    while i < len(body):
        space, nul = body.index(b" ", i), body.index(b"\0", i)
        if body[space + 1 : nul].decode("utf-8") == name:
            return body[nul + 1 : nul + 21].hex()
        i = nul + 21
    raise AssertionError(f"no {name} in tree {tree_sha[:7]}")


def test_the_architecture_baseline_is_milestone_5b_s_file() -> None:
    """Read back from the local object store (no git command): the commit's tree names the
    blob, and the blob's lines have the embedded fingerprints."""
    kind, commit = _git_object(ARCH_BASELINE_COMMIT)
    assert kind == "commit"
    tree = commit.split(b"\n", 1)[0].split()[1].decode("ascii")
    blob = _tree_entry(_tree_entry(tree, "docs"), "ARCHITECTURE.md")
    assert blob == ARCH_BASELINE_BLOB
    kind, body = _git_object(blob)
    assert kind == "blob"
    lines = _lines(body.decode("utf-8"))
    assert [_fingerprint(line) for line in lines] == ARCH_BASELINE
    assert [line for line in lines if line.startswith("#")] == list(ARCH_BASELINE_HEADINGS)


def _arch_frozen_heading() -> str:
    headings = [h for h in _headings(_read(ARCHITECTURE)) if h.startswith("## ")]
    frozen = [h for h in headings if "frozen app" in h.lower()]
    assert len(frozen) == 1, f"no single frozen-app section: {headings}"
    return frozen[0]


def test_architecture_adds_the_frozen_app_as_its_last_numbered_section() -> None:
    text = _read(ARCHITECTURE)
    numbered = [h for h in _headings(text) if h.startswith("## ")]
    numbers = [int(match.group(1)) for h in numbered if (match := re.match(r"## (\d+)\.", h))]
    assert numbers == list(range(1, len(numbered) + 1)), numbered
    assert numbered[-1] == _arch_frozen_heading()
    assert numbered[-1].startswith(f"## {len(numbered)}. ")
    intro = _normal(text.split("\n## 1.", 1)[0])
    named = {int(n) for n in re.findall(r"\bsection (\d+)\b", intro)}
    assert len(numbered) in named, "the introduction does not point to the frozen-app section"
    assert max(named) <= len(numbered), f"the introduction names a missing section: {named}"
    body = _normal(_section(text, numbered[-1])).lower()
    for topic in ARCH_FROZEN_TOPICS:
        assert f"{topic}:" in body.replace("**", ""), f"the frozen-app section lacks {topic!r}"


def test_the_frozen_app_section_states_what_the_code_does() -> None:
    from tinyh5 import selftest
    from tinyh5.services import runtime
    from tinyh5.ui import external

    body = _normal(_section(_read(ARCHITECTURE), _arch_frozen_heading()))
    # Entry: freeze_support() before the application is imported or started.
    module = ast.parse(_read(REPO / "tinyh5" / "__main__.py"))
    guard = [node for node in module.body if isinstance(node, ast.If)]
    assert len(guard) == 1
    calls = [ast.unparse(node) for node in guard[0].body]
    first_app = next(i for i, text in enumerate(calls) if "tinyh5.app" in text or "main()" in text)
    support = next(i for i, text in enumerate(calls) if "freeze_support()" in text)
    assert "`freeze_support()` first" in body
    assert support < first_app, calls
    # Runtime hook: the registry replaces PySide6's hook with one that only sets QT_PLUGIN_PATH.
    registry = ast.literal_eval(_read(REPO / "packaging" / "pyinstaller" / "rthooks.dat"))
    assert registry == {"PySide6": ["tinyh5_rth_pyside6.py"]}
    assert "`tinyh5_rth_pyside6.py`, which only sets `QT_PLUGIN_PATH`" in body
    hook = ast.parse(
        _read(REPO / "packaging" / "pyinstaller" / "rthooks" / "tinyh5_rth_pyside6.py")
    )
    imported = {
        alias.name
        for node in ast.walk(hook)
        if isinstance(node, ast.Import | ast.ImportFrom)
        for alias in node.names
    }
    assert imported <= {"os", "sys"}, imported
    set_keys = [
        ast.unparse(target.slice)
        for node in ast.walk(hook)
        if isinstance(node, ast.Assign)
        for target in node.targets
        if isinstance(target, ast.Subscript) and ast.unparse(target.value) == "os.environ"
    ]
    assert set_keys == ["'QT_PLUGIN_PATH'"], set_keys
    # Re-exec: the names it quotes are the runtime's.
    assert f"`{runtime.REEXEC_MARK_ENV}=1`" in body
    assert f"`{runtime.PYI_RESET_ENV}=1`" in body
    assert meta.info_plist("0.1.0")["LSEnvironment"] == {"MallocLargeCache": "0"}
    assert "`LSEnvironment` in `Info.plist`" in body
    # The outside-program opener and the clean environment exist under the quoted names.
    assert callable(external.open_url)
    assert "`ui/external.open_url`" in body
    assert callable(runtime.external_environ)
    assert "`runtime.external_environ()`" in body
    assert "R18" in _read(REPO / "tests" / "architecture.py")
    assert "(R18)" in body
    # Worker and self-test: twelve filters, ten phases.
    spec = importlib.util.find_spec("hdf5plugin")
    assert spec is not None
    assert spec.submodule_search_locations is not None
    plugins = Path(next(iter(spec.submodule_search_locations))) / "plugins"
    assert len(list(plugins.glob("libh5*"))) == 12
    assert "hdf5plugin's twelve filters" in body
    assert len(selftest.PHASES) == 10
    assert "ten-phase `--self-test`" in body


# --------------------------------------------------------------------------------------------
# 3. CHANGELOG.md
# --------------------------------------------------------------------------------------------
def _m6_entry() -> str:
    return _section(_read(CHANGELOG), "### Milestone 6: Ship")


def _tests_bullet() -> str:
    bullets = [b for b in _bullets(_section(_m6_entry(), "#### Added")) if b.startswith("Tests:")]
    assert len(bullets) == 1, "the Milestone 6 entry's Added has no single 'Tests:' bullet"
    return bullets[0]


def test_changelog_has_the_milestone_6_entry_with_its_parts() -> None:
    headings = _headings(_read(CHANGELOG))
    milestones = [h for h in headings if h.startswith("### Milestone ")]
    assert milestones[0] == "### Milestone 6: Ship", "Milestone 6 is not the newest entry"
    assert milestones.count("### Milestone 6: Ship") == 1
    entry = _m6_entry()
    parts = [h[5:] for h in _headings(entry) if h.startswith("#### ")]
    assert [p for p in parts if p in CHANGELOG_PARTS] == list(CHANGELOG_PARTS), parts
    for part in CHANGELOG_PARTS:
        assert _bullets(_section(entry, f"#### {part}")), f"{part} has no item"
    count = _tests_bullet()
    assert re.search(r"\d{1,3},\d{3} tests", count), f"no test count in {count[:120]!r}"


def test_changelog_test_count_adds_up() -> None:
    bullet = _tests_bullet()
    total = re.search(r"([\d,]+) tests in Milestone 6's new test files", bullet)
    code = re.search(r"([\d,]+) for its code \(([^()]*)\)", bullet)
    cross = re.search(
        r"([\d,]+) in the cross-test files of the (\w+) integration checks \(([^()]*)\)", bullet
    )
    assert total is not None, f"no total in {bullet!r}"
    assert code is not None, f"no count for Milestone 6's code in {bullet!r}"
    assert cross is not None, f"no count of the cross tests in {bullet!r}"
    parts = [_int(n) for n in re.findall(r"\b\d[\d,]*\b", code.group(2))]
    checks = [_int(n) for n in re.findall(r"\b\d[\d,]*\b", cross.group(3))]
    assert sum(parts) == _int(code.group(1)), (parts, code.group(1))
    assert sum(checks) == _int(cross.group(1)), (checks, cross.group(1))
    assert NUMBER_WORDS.get(cross.group(2), -1) == len(checks), cross.group(0)
    assert _int(total.group(1)) == _int(code.group(1)) + _int(cross.group(1))
    figures = {
        word: _int(m.group(1))
        for word, pattern in (
            ("passed", r"([\d,]+) passed"),
            ("skipped", r"([\d,]+) skipped"),
            ("xfailed", r"([\d,]+) (?:strict )?xfail"),
            ("failed", r"([\d,]+) failed"),
            ("collected", r"([\d,]+) collected"),
        )
        if (m := re.search(pattern, bullet)) is not None
    }
    assert "passed" in figures, figures
    assert "collected" in figures, figures
    ran = sum(figures.get(w, 0) for w in ("passed", "skipped", "xfailed", "failed"))
    assert ran == figures["collected"], figures


@pytest.mark.skipif(sys.platform != "darwin", reason="the CHANGELOG's counts were taken on macOS")
def test_changelog_test_count_is_what_pytest_collects() -> None:
    """The figures name Milestone 6's test files: they must equal pytest's collection now, and
    the cross tests must cover every integration check whose files exist."""
    bullet = _tests_bullet()
    gates = _gate_files()
    unlisted = sorted(
        path.relative_to(REPO).as_posix()
        for path in (REPO / "tests" / "packaging").glob("test_*.py")
        if GATE_FILE.fullmatch(path.name) is None
        and path.relative_to(REPO).as_posix() not in M6_TEST_FILES
    )
    assert unlisted == [], f"new packaging test files this test does not know: {unlisted}"
    files = (*M6_TEST_FILES, *(path for paths in gates.values() for path in paths))
    counts = _collected(tuple(files))
    code = sum(counts.get(path, 0) for path in M6_TEST_FILES)
    per_check = [sum(counts.get(path, 0) for path in gates[k]) for k in sorted(gates)]
    stated_code = re.search(r"([\d,]+) for its code", bullet)
    stated = re.search(r"cross-test files of the \w+ integration checks \(([^()]*)\)", bullet)
    assert stated_code is not None
    assert stated is not None
    stated_checks = [_int(n) for n in re.findall(r"\b\d[\d,]*\b", stated.group(1))]
    assert _int(stated_code.group(1)) == code, f"tests for Milestone 6's code: {code} collected"
    assert stated_checks == per_check, (
        f"cross tests per integration check: stated {stated_checks}, collected {per_check} "
        f"(checks {sorted(gates)})"
    )


def test_changelog_states_6_4_appimage_text_and_the_phrase_releasing_quotes() -> None:
    entry = _m6_entry()
    _assert_appimage_statement(entry, "CHANGELOG.md's Milestone 6 entry")
    # section 12 #6 is done: RELEASING names the phrase the first green run took out
    quoted = re.search(r'removed "([^"]+)"', _normal(_read(RELEASING)))
    assert quoted is not None
    limits = _normal(_section(entry, "#### Known limitations"))
    assert quoted.group(1) not in limits, f"RELEASING says {quoted.group(1)!r} was removed"


# --------------------------------------------------------------------------------------------
# 4. docs/RELEASING.md: budget, label, clean-up, secrets, notices
# --------------------------------------------------------------------------------------------
def _budget() -> str:
    return _section(_read(RELEASING), "### CI budget")


def test_releasing_holds_the_ci_budget_of_12_0() -> None:
    budget = _budget()
    lines = [line.rstrip() for line in budget.split("\n")]
    assert "| Run | Jobs that run | Minutes (estimate) | Compute |" in lines
    rows = [line for line in lines if line.startswith("| `")]
    assert rows == list(BUDGET_ROWS), rows
    text = _normal(budget)
    assert BUDGET_PRICES in text
    missing = [fact for fact in BUDGET_FACTS if fact not in text]
    assert missing == [], missing


def test_the_ci_budget_adds_up() -> None:
    """12.0's estimates redone from its own minutes and GitHub's prices."""
    cost: list[float] = []
    for row in BUDGET_ROWS:
        minutes = re.findall(r"(Linux|Windows|macOS) ≈ (\d+)", row.split("|")[3])
        cost.append(sum(PRICE_PER_MINUTE[os_name] * int(n) for os_name, n in minutes))
    stated = [float(m) for m in re.findall(r"≈ \$(\d+\.\d)", " ".join(BUDGET_ROWS))]
    pr_push, main_push, release = cost
    assert [round(pr_push, 1), round(pr_push + main_push, 1), round(release, 1)] == stated
    labelled = round(pr_push, 1) + round(release, 1)
    assert f"${round(labelled, 1)}" in _normal(_budget())
    assert round(FREE_COMPUTE_USD / round(pr_push, 1)) == 4
    assert round(FREE_COMPUTE_USD / labelled) == 2
    assert round(8 * round(pr_push, 1) + 6 * labelled) == 50 + FREE_COMPUTE_USD
    assert round(260 * 3 / 30) == 26
    assert round(FREE_STORAGE_MB / 26) == 19


def test_the_ci_budget_names_the_jobs_the_workflows_run() -> None:
    ci_jobs = _jobs(CI_YML)
    on_pr = {job.job_id for job in ci_jobs if _runs_on_event(job, "pull_request")}
    on_main = {job.job_id for job in ci_jobs if _runs_on_event(job, "push")}
    cells = [row.split(" | ")[1] for row in BUDGET_ROWS]
    named = [set(re.findall(r"`([^`]+)`", cell)) for cell in cells]
    assert named[0] == on_pr, (named[0], on_pr)
    test = _job(CI_YML, "test")
    intel = [name for name in test.names if "intel" in name]
    assert intel == ["test (macos-15-intel)"]
    assert "fromJSON(github.event_name != 'pull_request'" in _read(CI_YML)
    assert named[1] == (on_main - on_pr) | set(intel), (named[1], on_main - on_pr)
    release_ids = [job.job_id for job in _jobs(RELEASE_YML)]
    assert sorted(named[2]) == sorted(release_ids)
    assert f"`macos` × {len(_job(RELEASE_YML, 'macos').names)}" in cells[2]


def test_releasing_names_the_release_label_of_release_yml() -> None:
    version = _job(RELEASE_YML, "version")
    labels = set(re.findall(r"labels\.\*\.name, '([^']+)'\)", version.condition))
    labels |= set(re.findall(r"github\.event\.label\.name == '([^']+)'", version.condition))
    assert labels == {"release"}, version.condition
    label = labels.pop()
    text = _read(RELEASING)
    for option in ("gh label create", "--add-label", "--remove-label"):
        named = re.findall(rf"{option} ([^\s`]+)", text)
        assert named, f"RELEASING never runs {option}"
        assert set(named) == {label}, f"{option} names {sorted(set(named))}, not {label!r}"
    said = re.findall(r"\blabels? `([^`]+)`", _normal(text))
    assert said, "RELEASING never names the label"
    assert set(said) == {label}, said


def test_releasing_holds_the_artifact_clean_up_command() -> None:
    fences = [fence.text for fence in _fences(_budget())]
    assert CLEANUP_COMMAND in fences, "the clean-up command is not one code block of its own"
    assert CLEANUP_KEEP_ONE_RUN in _read(RELEASING)


@pytest.mark.skipif(
    sys.platform == "win32" or shutil.which("bash") is None,
    reason="needs a POSIX bash (on Windows `bash` may be WSL's)",
)
def test_the_clean_up_command_is_valid_shell() -> None:
    done = subprocess.run(
        ["bash", "-n", "-c", CLEANUP_COMMAND], capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stderr


@pytest.mark.skipif(shutil.which("jq") is None, reason="needs jq (gh -q uses the same language)")
def test_the_clean_up_filters_select_what_they_say() -> None:
    page = json.dumps(
        {
            "artifacts": [
                {"id": 1, "expired": False, "workflow_run": {"id": 10}},
                {"id": 2, "expired": True, "workflow_run": {"id": 10}},
                {"id": 3, "expired": False, "workflow_run": {"id": 11}},
            ]
        }
    )
    every = re.search(r"-q '([^']+)'", CLEANUP_COMMAND)
    assert every is not None
    keep = every.group(1).replace(" | .id", f" {CLEANUP_KEEP_ONE_RUN} | .id")
    keep = keep.replace("<run id>", "11")
    for jq_filter, ids in ((every.group(1), ["1", "3"]), (keep, ["1"])):
        done = subprocess.run(
            ["jq", jq_filter], input=page, capture_output=True, text=True, check=False
        )
        assert done.returncode == 0, done.stderr
        assert done.stdout.split() == ids, (jq_filter, done.stdout)


def test_releasing_lists_every_secret_of_4_10() -> None:
    secrets = _section(_read(RELEASING), "## Secrets")
    rows = [line for line in secrets.split("\n") if line.startswith("| `")]
    listed = [m.group(1) for row in rows if (m := re.match(r"\| `([A-Z0-9_]+)` \|", row))]
    assert sorted(listed) == sorted(SECRETS), listed
    used = set(re.findall(r"secrets\.([A-Z0-9_]+)", _read(RELEASE_YML)))
    assert used == set(SECRETS), used
    assert "secrets." not in _read(CI_YML)


def test_releasing_quotes_the_flag_expression_of_release_yml() -> None:
    quoted = [
        line.strip()
        for fence in _fences(_read(RELEASING))
        for line in fence.text.split("\n")
        if line.strip().startswith("HAS_")
    ]
    assert quoted, "no HAS_ flag is quoted"
    workflow = {line.strip() for line in _read(RELEASE_YML).split("\n")}
    assert all(line in workflow for line in quoted), quoted


def test_releasing_quotes_the_notices_of_5_6_and_release_yml_echoes_them() -> None:
    text = _read(RELEASING)
    workflow = _read(RELEASE_YML)
    for notice in CI_NOTICES:
        assert f"- `{notice}`" in text, notice
        assert f'echo "::notice::{notice}"' in workflow, notice
    assert f"`{CI_ERROR}`" in text
    assert f'echo "::error::{CI_ERROR}"' in workflow


def test_releasing_version_rules_are_the_workflow_s() -> None:
    workflow = _read(RELEASE_YML)
    pattern = re.search(r'pattern = r"([^"]+)"', workflow)
    assert pattern is not None
    canonical = re.compile(pattern.group(1))
    version = _normal(_section(_read(RELEASING), "## Version"))
    rules = re.search(
        r"accepted \(the `version` job fails otherwise\): (.+?); not (`[^`]+`)", version
    )
    assert rules is not None, "the canonical versions are not listed"
    for good in re.findall(r"`([^`]+)`", rules.group(1)):
        assert canonical.fullmatch(good), good
    assert canonical.fullmatch(rules.group(2).strip("`")) is None
    message = re.search(r"fails in `version` with `([^`]+)`", version)
    assert message is not None
    with pytest.raises(meta.ShipError) as raised:
        meta.check_tag("v0.1.1", "0.1.0")
    assert str(raised.value) == message.group(1)
    echoed = re.search(r'echo "::error::(tag \$GITHUB_REF_NAME [^"]+)"', workflow)
    assert echoed is not None
    rendered = echoed.group(1).replace("$GITHUB_REF_NAME", "v0.1.1").replace("$VERSION", "0.1.0")
    assert rendered == message.group(1)


def test_releasing_lists_the_paths_the_release_workflow_watches() -> None:
    paragraph = next(
        p for p in _paragraphs(_read(RELEASING)) if "the workflow watches:" in _normal(p)
    )
    quoted = re.findall(r"`([^`]+)`", _normal(paragraph).split("the workflow watches:")[1])
    lines = _read(RELEASE_YML).split("\n")
    start = lines.index("    paths:")
    watched = []
    for line in lines[start + 1 :]:
        match = re.match(r'^      - "([^"]+)"$', line)
        if match is None:
            break
        watched.append(match.group(1))
    assert quoted == watched, (quoted, watched)


# --------------------------------------------------------------------------------------------
# 5. Section 12 (RELEASING's "First CI run") against release.yml's jobs and steps
# --------------------------------------------------------------------------------------------
def _first_ci_run() -> str:
    return _section(_read(RELEASING), "## First CI run")


def test_the_first_ci_run_step_table_is_release_yml_s() -> None:
    section = _first_ci_run()
    table = section.split("The release workflow's steps, in order", 1)[1]
    rows = [line for line in table.split("\n") if line.startswith("| `")]
    parsed = [
        (
            tuple(re.findall(r"`([^`]+)`", cells[0])),
            tuple(step.strip() for step in cells[1].split(";")),
        )
        for row in rows
        if (cells := [cell.strip() for cell in row.strip().strip("|").split(" | ")])
    ]
    expected = [(job.names, job.steps) for job in _jobs(RELEASE_YML)]
    assert parsed == expected


def test_the_job_table_names_every_release_job_with_its_runner() -> None:
    head = _read(RELEASING).split("## Version", 1)[0]
    table = head.split("| Job (as GitHub shows it) |", 1)[1].split("\n\n", 1)[0]
    rows = [line for line in table.split("\n") if line.startswith("| `")]
    jobs = list(_jobs(RELEASE_YML))
    assert len(rows) == len(jobs)
    for row, job in zip(rows, jobs, strict=True):
        cells = [cell.strip() for cell in row.strip().strip("|").split(" | ")]
        assert tuple(re.findall(r"`([^`]+)`", cells[0])) == job.names, row
        runners = [
            r for r in re.findall(r"`([^`]+)`", cells[1]) if re.match(r"(ubuntu|macos|windows)-", r)
        ]
        assert tuple(runners) == job.runners, (row, job.runners)


def test_every_job_name_releasing_quotes_is_a_real_job() -> None:
    names = _all_names(RELEASE_YML) | _all_names(CI_YML)
    quoted = {
        span
        for _, span in _code_spans(_read(RELEASING))
        if re.fullmatch(r"[a-z][a-z0-9-]*(?: [a-z]+)*(?: [A-Za-z]+)* \(.+\)", span)
    }
    assert quoted, "no job name in parentheses form is quoted"
    assert sorted(quoted - names) == [], f"not a job of either workflow: {sorted(quoted - names)}"


def test_must_be_green_covers_every_job() -> None:
    """Section 12 #5: every release job must be green, so must ``lint`` and the three test legs,
    and every other ci.yml job is named as allowed to stay non-blocking (by name or id)."""
    text = _normal(_list_item(_first_ci_run(), 5))
    assert text.startswith("5. **Must be green for the milestone**"), text[:60]
    required, _, allowed = text.partition("Allowed to stay non-blocking")
    required_names = set(re.findall(r"`([^`]+)`", required))
    allowed_names = set(re.findall(r"`([^`]+)`", allowed))
    release_names = _all_names(RELEASE_YML)
    assert release_names <= required_names, release_names - required_names
    ci_jobs = _jobs(CI_YML)
    named = required_names | allowed_names
    unnamed = [
        name
        for job in ci_jobs
        for name in job.names
        if name not in named and job.job_id not in named
    ]
    assert unnamed == [], f"ci.yml jobs section 12 #5 does not name: {unnamed}"
    lint = _job(CI_YML, "lint")
    legs = [name for name in _job(CI_YML, "test").names if "intel" not in name]
    assert {*lint.names, *legs} <= required_names, required_names
    ids = {job.job_id for job in ci_jobs} | {job.job_id for job in _jobs(RELEASE_YML)}
    files = {"ci.yml", "release.yml", "release"}
    stray = (required_names | allowed_names) - _all_names(CI_YML) - release_names - ids - files
    assert stray == set(), f"named but not a job: {stray}"


def _ci_job_text(job_id: str) -> str:
    text = _read(CI_YML)
    start = text.index(f"\n  {job_id}:\n")
    following = re.search(r"\n  [A-Za-z0-9_-]+:\n", text[start + 1 :])
    return text[start : start + 1 + following.start()] if following else text[start:]


def test_every_step_name_releasing_quotes_is_a_step_of_its_job() -> None:
    steps = {job.job_id: job.steps for job in _jobs(RELEASE_YML)}
    every = {step for job_steps in steps.values() for step in job_steps}
    quoted = re.findall(r'"([A-Z][^"\n]+)"', _normal(_strip_code(_read(RELEASING))))
    assert quoted, "no step name is quoted"
    assert sorted(set(quoted) - every) == [], f"not a step: {sorted(set(quoted) - every)}"
    for heading, job_id in (
        ("## macOS signing and notarization", "macos"),
        ("## Windows signing", "windows"),
    ):
        steps_text = _section(_read(RELEASING), heading).split(f"What the `{job_id}` job does")[1]
        in_order = re.findall(r'"([A-Z][^"\n]+)"', _normal(_strip_code(_numbered_list(steps_text))))
        assert in_order, heading
        positions = [steps[job_id].index(step) for step in in_order]
        assert positions == sorted(positions), f"{heading}: steps out of order {in_order}"


def _strip_code(text: str) -> str:
    return re.sub(r"`[^`]+`", "", _prose(text))


# --------------------------------------------------------------------------------------------
# 6. The README's claims
# --------------------------------------------------------------------------------------------
def test_readme_and_releasing_follow_the_5_5_titles() -> None:
    readme = _headings(_read(README))
    assert [h for h in readme if not h.startswith("###")] == list(README_TITLES), readme
    install = _headings(_section(_read(README), "## Install"))
    assert [h for h in install if h.startswith("### ")] == list(README_INSTALL_SUBSECTIONS)
    releasing = _headings(_read(RELEASING))
    assert [h for h in releasing if not h.startswith("###")] == list(RELEASING_TITLES)


def test_readme_gives_the_unsigned_first_run_steps_per_system() -> None:
    install = _section(_read(README), "## Install")
    for heading, steps in FIRST_RUN_STEPS.items():
        text = _normal(_section(install, heading)).replace("**", "")
        missing = [step for step in steps if step not in text]
        assert missing == [], f"{heading}: {missing}"


def _assert_appimage_statement(text: str, where: str) -> None:
    flat = _normal(text).replace("**", "")
    tail = APPIMAGE_STATEMENT[1:]
    starts = [m.start() for m in re.finditer(re.escape(tail), flat)]
    assert starts, f"{where} does not state 6.4's AppImage text word for word"
    assert any(flat[s - 1].lower() == APPIMAGE_STATEMENT[0] for s in starts if s), where


def test_readme_states_6_4_appimage_text_in_linux() -> None:
    linux = _section(_section(_read(README), "## Install"), "### Linux")
    _assert_appimage_statement(linux, "README's Linux section")


def test_readme_test_commands_are_ci_s_three_groups() -> None:
    testing = _section(_read(README), "## Testing")
    readme = [
        (m.group(1).strip(), m.group(2))
        for fence in _fences(testing)
        for m in re.finditer(r"uv run pytest (\S[^\n]*?) -m \"([^\"]+)\"", fence.text)
    ]
    ci = re.findall(r"uv run pytest ([^\s-][^\n]*)\n\s+-m \"([^\"]+)\"", _read(CI_YML))
    assert readme == [(paths.strip(), marks) for paths, marks in ci], (readme, ci)
    assert any("tests/packaging" in paths for paths, _ in readme)


def _apt_packages(text: str) -> list[list[str]]:
    joined = text.replace("\\\n", " ")
    return [
        match.group(1).split()
        for match in re.finditer(r"apt-get install -y --no-install-recommends ([^\n]+)", joined)
    ]


def test_readme_linux_packages_are_ci_s() -> None:
    build = _section(_read(README), "## Building from source")
    readme = [packages for fence in _fences(build) for packages in _apt_packages(fence.text)]
    test_job = _ci_job_text("test")
    assert readme == _apt_packages(test_job)[:1], readme


def _program(token: str) -> str | None:
    """The program a command-line token starts: a script's name, ``tinyh5`` or ``appimage``."""
    name = token.rsplit("/", 1)[-1]
    script = token.startswith("scripts/") or "/" not in token
    if script and name.endswith(".py") and (SCRIPTS / name).is_file():
        return name[:-3]
    if token in {"tinyh5", "TinyH5.exe"} or token.endswith(("/TinyH5", "/tinyh5")):
        return "tinyh5"
    if name.endswith(".AppImage"):
        return "appimage"
    return None


def _command_flags(tokens: list[str]) -> Iterator[tuple[str, str]]:
    """(program, flag) for every flag that follows a TinyH5 program in ``tokens``."""
    program: str | None = None
    for word in tokens:
        if word in {"|", "||", "&&", ";", "do", "then"}:
            program = None
            continue
        found = _program(word)
        if found is not None:
            program = found
            continue
        flag = re.sub(r"[\[\]]", "", word).split("=", 1)[0]
        if program is not None and flag.startswith("--"):
            yield program, flag


def _tokens(line: str) -> list[str]:
    try:
        return shlex.split(line, comments=True)
    except ValueError:
        return line.split("#", 1)[0].split()


def _allowed(program: str, flag: str) -> bool:
    if program == "appimage":
        return flag in APPIMAGE_RUNTIME_FLAGS or flag in _help_flags("tinyh5")
    return flag in _help_flags(program)


@cache
def _uv_sync_flags() -> frozenset[str]:
    uv = shutil.which("uv")
    if uv is None:
        return UV_FLAGS
    done = subprocess.run(
        [uv, "sync", "--help"], capture_output=True, text=True, timeout=TIMEOUT_S, check=False
    )
    assert done.returncode == 0, done.stderr
    return frozenset(re.findall(r"(?<![\w-])--[a-z0-9][a-z0-9-]*", done.stdout))


def _external_flag(flag: str) -> bool:
    if flag in UV_FLAGS:
        return flag in _uv_sync_flags()
    if flag in CODESIGN_FLAGS:
        return f'"{flag}"' in _read(SCRIPTS / "ship" / "macos.py")
    return False


def _all_script_flags() -> frozenset[str]:
    programs = {path.stem for path in SCRIPTS.glob("*.py")} | {"tinyh5"}
    used = {
        program
        for program in programs
        if any(
            f"{program}.py" in _read(doc) or program == "tinyh5"
            for doc in (README, RELEASING, CHANGELOG)
        )
    }
    flags: set[str] = set(APPIMAGE_RUNTIME_FLAGS)
    for program in sorted(used):
        flags |= _help_flags(program)
    return frozenset(flags)


def test_every_flag_the_docs_quote_is_a_real_option() -> None:
    """In code blocks and code spans, a flag after a script or ``tinyh5`` must be in that
    program's ``--help``; a span of bare flags belongs to the last program its paragraph names
    before it (or, with none, to any TinyH5 program)."""
    sources = {
        "README.md": _read(README),
        "RELEASING.md": _read(RELEASING),
        "CHANGELOG.md (Milestone 6)": _m6_entry(),
    }
    problems: list[str] = []
    checked = 0
    for where, text in sources.items():
        for fence in _fences(text):
            if fence.info in {"yaml", "yml"}:
                continue
            for line in fence.text.replace("\\\n", " ").split("\n"):
                for program, flag in _command_flags(_tokens(line)):
                    checked += 1
                    if not _allowed(program, flag):
                        problems.append(f"{where}: {program} {flag}")
        for paragraph in _paragraphs(text):
            last: str | None = None
            for span in re.findall(r"`([^`]+)`", paragraph):
                tokens = _tokens(span)
                named = [p for p in (_program(t) for t in tokens) if p is not None]
                bare = [t for t in tokens if t.endswith(".py") and (SCRIPTS / t).is_file()]
                if named or bare or span in {"tinyh5", "uv run tinyh5"}:
                    flags = list(_command_flags(tokens))
                    for program, flag in flags:
                        checked += 1
                        if not _allowed(program, flag):
                            problems.append(f"{where}: {program} {flag}")
                    last = named[-1] if named else bare[-1][:-3] if bare else "tinyh5"
                    continue
                if tokens and tokens[0].startswith("--"):
                    for token in tokens:
                        flag = token.split("=", 1)[0]
                        if not flag.startswith("--"):
                            continue
                        checked += 1
                        ok = (
                            _allowed(last, flag)
                            if last
                            else flag in _all_script_flags() or _external_flag(flag)
                        )
                        if not ok:
                            problems.append(f"{where}: {last or 'any program'} {flag}")
    assert checked >= 40, f"only {checked} flags found"
    assert problems == [], problems


def test_readme_command_lines_parse_as_they_say() -> None:
    from tinyh5.services import cli

    lines = [
        line
        for fence in _fences(_read(README))
        for line in fence.text.replace("\\\n", " ").split("\n")
    ]
    checked = 0
    for line in lines:
        tokens = _tokens(line)
        starts = [i for i, t in enumerate(tokens) if _program(t) in {"tinyh5", "appimage"}]
        if not starts:
            continue
        args = [t for t in tokens[starts[0] + 1 :] if t not in APPIMAGE_RUNTIME_FLAGS]
        parsed = cli.parse_cli(args)
        checked += 1
        assert parsed.exit_code is None, (line, parsed)
        assert parsed.notices == (), (line, parsed)
        objects = [t for t in args if t.startswith("/") or "::/" in t]
        assert len([r for r in parsed.requests if r.object_path]) == len(objects), (line, parsed)
    assert checked >= 6, checked


def test_readme_states_the_current_suite_size() -> None:
    match = re.search(r"about ([\d,]+) tests", _normal(_section(_read(README), "## Testing")))
    assert match is not None
    stated = _int(match.group(1))
    collected = sum(_collected(("tests",)).values())
    assert abs(collected - stated) <= 0.02 * collected, (
        f"README says about {stated:,} tests; pytest collects {collected:,}"
    )


def test_quoted_measurements_come_from_the_performance_block() -> None:
    block = _quantities(_performance_block())
    readme = _section(_read(README), "## Performance")
    measured = readme.split("| PROMPT 7 target |", 1)[1].split("The measurement scripts", 1)[0]
    sources = {
        "README Performance": measured,
        "ARCHITECTURE frozen app": _section(_read(ARCHITECTURE), _arch_frozen_heading()),
    }
    problems = [
        f"{where}: {q.value} {q.unit}"
        for where, text in sources.items()
        for q in _quantities(re.sub(r"\b\d+ MiB chunks\b", "", _normal(text)))
        if not _quoted_from_block(q, block)
    ]
    assert problems == [], problems
    rows = _section(_performance_block(), "## PROMPT 7 targets").split("\n")
    results = [line.rstrip(" |").rsplit("| ", 1)[-1] for line in rows if line.startswith("| ")]
    meets, misses = results.count("meets"), results.count("**misses**")
    text = _normal(readme)
    assert f"quotes {meets + misses} rows" in text
    assert f"{meets} meet, {misses} miss" in text


def _menu_order(qtbot: QtBot) -> list[str]:
    """The action ids of the real menu bar (Linux layout), in menu order, then the actions that
    live outside it (the tree's context menu), in the action table's order."""
    from PySide6.QtWidgets import QMainWindow, QMenu, QMenuBar

    from tinyh5.ui import actions
    from tinyh5.ui.theme.icons import IconSet

    window = QMainWindow()
    qtbot.addWidget(window)
    registry = actions.ActionRegistry(IconSet(), window, platform="linux")
    ids = {id(action): action_id for action_id, action in registry.all().items()}
    order: list[str] = []

    def walk(menu: QMenu | QMenuBar) -> None:
        for action in menu.actions():
            sub = action.menu()
            if isinstance(sub, QMenu):
                walk(sub)
            elif (action_id := ids.get(id(action))) is not None and action_id not in order:
                order.append(action_id)

    walk(registry.build_menu_bar(window))
    return order + [action_id for action_id in actions.ACTION_IDS if action_id not in order]


def _startup_medians() -> dict[str, tuple[int, int, int, int]]:
    """The block's start-up medians in ms per launch (``source``, ``terminal``, ``preset``):
    start to event loop, start to worker ready, event loop to worker ready, wall time."""
    medians: dict[str, tuple[int, int, int, int]] = {}
    for label, key in (
        ("**source**", "source"),
        ("**frozen, terminal launch**", "terminal"),
        ("**frozen, policy preset**", "preset"),
    ):
        rows = [line for line in _performance_block().split("\n") if line.startswith(f"| {label}")]
        assert len(rows) == 1, label
        cells = [cell.strip() for cell in rows[0].strip().strip("|").split(" | ")]
        found = [re.match(r"([\d,]+) ms", cell) for cell in cells[1:5]]
        values = [_int(match.group(1)) for match in found if match is not None]
        assert len(values) == 4, cells
        medians[key] = (values[0], values[1], values[2], values[3])
    return medians


def _seconds(ms: int, places: int) -> str:
    return str((Decimal(ms) / 1000).quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP))


def test_start_up_claims_quote_the_right_launch() -> None:
    """Each start-up number the docs quote is the block's median for the launch it names (a
    tolerant match alone would accept another row's value)."""
    medians = _startup_medians()
    selftest = re.search(r"whole self-test \(`elapsed_ms`\) \| ([\d,]+) ms", _performance_block())
    assert selftest is not None
    readme = _normal(_section(_read(README), "## Performance"))
    claim = re.search(
        r"background worker ready ([\d.]+) s with the allocator policy preset .*? and ([\d.]+) s "
        r"from a terminal \(one restart\), against ([\d.]+) s from source; the self-test runs "
        r"in ([\d.]+) s",
        readme,
    )
    assert claim is not None, "the README's start-up sentence was not found"
    preset, terminal, source, run = claim.groups()
    assert preset == _seconds(medians["preset"][1], 2), preset
    assert terminal == _seconds(medians["terminal"][1], 2), terminal
    assert source == _seconds(medians["source"][1], 2), source
    assert run == _seconds(_int(selftest.group(1)), 1), run
    frozen = _normal(_section(_read(ARCHITECTURE), _arch_frozen_heading()))
    worker = re.search(r"ready ([\d.]+) s after the event loop \(([\d.]+) s from source\)", frozen)
    assert worker is not None
    spawn = {_seconds(medians[key][2], 2) for key in ("terminal", "preset")}
    assert worker.group(1) in spawn, (worker.group(1), spawn)
    assert worker.group(2) == _seconds(medians["source"][2], 2)
    added = _normal(_section(_m6_entry(), "#### Added"))
    expected = (
        f"the event loop ran {medians['terminal'][0]:,} ms after a terminal launch (with its one "
        f"restart) and {medians['preset'][0]:,} ms after a Finder-style launch, against "
        f"{medians['source'][0]:,} ms from source; the background worker was ready after "
        f"{medians['terminal'][1]:,} and {medians['preset'][1]:,} ms, against "
        f"{medians['source'][1]:,} ms"
    )
    assert expected in added, "CHANGELOG's start-up sentence does not quote the block"


def test_readme_shortcut_table_is_the_action_table(qtbot: QtBot) -> None:
    """Every action with a shortcut, its text and both platforms' keys from the action table,
    in the real menus' order (the README says "in menu order")."""
    from tinyh5.ui import actions

    section = _section(_read(README), "## Keyboard shortcuts")
    rows = [
        [cell.strip() for cell in line.strip().strip("|").split(" | ")]
        for line in section.split("\n")
        if line.startswith("| ") and not line.startswith(("| Menu", "|---"))
    ]
    mac_table, other_table = actions.shortcut_table("darwin"), actions.shortcut_table("linux")
    texts = {spec.action_id: spec.text.replace("...", "…") for spec in actions._SPECS}
    expected = [
        (
            texts[action_id],
            _shown(mac_table[action_id], mac=True),
            _shown(other_table[action_id], mac=False),
        )
        for action_id in _menu_order(qtbot)
        if mac_table[action_id] or other_table[action_id]
    ]
    shown = [(row[1], row[2], row[3]) for row in rows]
    assert sorted(shown) == sorted(expected), "the table's rows differ from the action table"
    assert shown == expected, "the table is not in menu order"


_ARROWS = {"Up": "↑", "Down": "↓", "Left": "←", "Right": "→"}
_MAC_GLYPHS = (("Meta", "⌃"), ("Alt", "⌥"), ("Shift", "⇧"), ("Ctrl", "⌘"))


def _shown(sequences: tuple[str, ...], *, mac: bool) -> str:
    shown: list[str] = []
    for sequence in sequences:
        parts = sequence.split("+") if sequence != "+" else ["+"]
        if sequence.endswith("++"):
            parts = [*sequence[:-2].split("+"), "+"]
        modifiers, key = parts[:-1], _ARROWS.get(parts[-1], parts[-1])
        if mac:
            text = "".join(glyph for name, glyph in _MAC_GLYPHS if name in modifiers) + key
        else:
            text = "+".join([*modifiers, key])
        shown.append(f"`{text}`")
    return " or ".join(shown)


def test_artifact_and_installer_names_are_release_yml_s() -> None:
    workflow = _read(RELEASE_YML)
    arches = _job(RELEASE_YML, "macos").matrix["arch"]
    uploaded: set[str] = set()
    for template in re.findall(
        r"^\s+name: ((?:installer|smoke|release)-.+?)\s*$", workflow, re.MULTILINE
    ):
        uploaded |= {template.replace("${{ matrix.arch }}", arch) for arch in arches}
    assert len(uploaded) == 6, uploaded
    quoted = {
        span
        for doc in (README, RELEASING)
        for _, span in _code_spans(_read(doc))
        if re.fullmatch(r"(?:installer|smoke|release)-[\w.-]+", span)
        and re.search(r"\.(md|txt|json|png|log)$", span) is None
    }
    assert sorted(quoted - uploaded) == [], f"no such artifact: {sorted(quoted - uploaded)}"
    releasing = {span for _, span in _code_spans(_read(RELEASING))}
    assert uploaded <= releasing, f"RELEASING does not list {uploaded - releasing}"
    install = _section(_read(README), "## Install")
    for target in meta.TARGETS:
        assert f"`{meta.artifact_name(target, '<version>')}`" in install, target
