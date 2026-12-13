"""Gate 4 (d) of Milestone 6 (contract section 9, the final gate): repository hygiene.

The duty: "no ``build/``, ``dist/``, ``.dmg``, ``.AppImage``, ``.exe`` or file over 2 MB added,
no ``__init__.py`` under ``packaging/``, nothing that looks like a secret, a personal name or an
e-mail address in any new file, ``~/Library/Application Support/pyinstaller`` absent, and
``$TMP6`` emptied" (rules 83, 90, 13 L-4, L-10).

What "the repository" means here: every file git would see, i.e. the working tree without
what ``.gitignore`` (and ``.git/info/exclude``, and nested ``.gitignore`` files) ignores, read by
this file's own small gitignore reader, plus every path the git index tracks. "New" means not in
the index (``.git/index`` read directly, never by running git: 13 L-7) and "changed" means its
blob hash differs from the index's (also after turning CRLF into LF, for Windows checkouts). In
a fresh CI checkout of a later commit nothing is new, so the personal-data check there is
vacuous by design; the e-mail and secret checks always cover the whole repository.

1. No build output anywhere in the working tree (ignored folders included, ``.git`` and
   ``.venv`` and tool caches excepted): no ``build``/``dist``/``dist-release``/
   ``smoke-report``/``squashfs-root``/``pyinstaller-config`` folder, no ``*.app``/``*.AppDir``
   folder, no one-folder bundle (a folder holding ``_internal``), no installer or PyInstaller
   artefact (``.dmg``, ``.AppImage``, ``.exe``, ``.msi``, ``.pkg``, ``.zsync``, ``.pyz``,
   ``.toc``, ``warn-*.txt``, ``xref-*.html``, a ``.spec`` other than ``packaging/tinyh5.spec``,
   the release reports of 4.8), and the generated-asset folders hold only their files.
2. No repository file over 2 MB (2,000,000 bytes).
3. No ``__init__.py`` under ``packaging/`` (ignored folders included); the runtime hook is its
   only ``.py`` file; ``import packaging`` from the checkout still finds PyPA's library.
4. No secret: PEM private keys, DER blobs in base64 (``MII…``), long base64 blobs, provider
   token formats, Apple app-specific passwords, key and certificate files; outside ``tests/``
   also no quoted literal assigned to a password/secret/token/key name and no
   ``--password <literal>``. ``tests/`` may hold short, obviously fake values (the redaction
   tests need them), never one of the strong formats.
5. No e-mail address in any repository file except the third-party texts of
   ``packaging/licenses/`` (they keep their copyright holders' addresses verbatim: wave-1 notes
   3.6); the folder's own texts (``SOURCES.md``, ``LGPL-RELINKING.txt``, ``QT-NOTICE.txt``) are
   checked like every other file.
6. In every new or changed file (text, and binary files byte for byte, PNG text chunks
   decoded): no author name (read from ``pyproject.toml``), login name or home folder of this
   machine. Exempt: ``LICENSE`` and ``pyproject.toml``'s ``authors`` line (the user's own, 13
   L-10) and the third-party texts of ``packaging/licenses/``.
7. PyInstaller's default cache folder is absent (its path computed as PyInstaller 6 computes it,
   and checked against PyInstaller's own function under a fake home).
8. ``$TMP6`` is empty or absent: ``TINYH5_TMP6`` when set, else every
   ``<tmp>/claude-<uid>/<checkout path with '-'>/*/scratchpad/m6build`` (the contract's
   ``$TMP6``). The entry that holds this pytest session's own base temp is exempt (named in
   the output), so the check can run from inside it.
9. Nothing a run left in the checkout: no file or folder whose name starts with ``-`` (an
   option taken for a path: ``scripts/make_icons.py --help`` writes its 30 icons into
   ``./--help/``), and every new file lies under a root entry the index already tracks, under
   ``packaging/`` (2.2) or is ``.gitattributes``.
10. Every repository path checks out on CI's three systems: no character or device name Windows
    forbids, no final dot or space, at most 200 characters, no two paths that differ only in
    case or Unicode normalization.
11. ``scripts/<each>.py --help`` prints its usage and exits 0 without writing anything into its
    working folder, the temporary folder or the checkout (the docs' checks run every script the
    docs name with ``--help`` from the checkout).
12. No TinyH5 temporary folder (prefix ``tinyh5-``/``.tinyh5-``) untouched for 30 minutes in the
    system's temporary folders, and on macOS no disk image from a temporary or ``$TMP6`` folder
    still attached.
13. Every new file of the contract's file map (2.1-2.6) and every file of the folders Milestone 6
    adds is a repository file: present, and not hidden by an ignore rule from the commit.
14. Every folder of the checkout that ``release.yml`` writes into (``--out``, ``mkdir -p``,
    uploaded ``path:``) is ignored, so a CI command repeated locally leaves no installer or
    report for a commit to pick up (final check, audit finding).
"""

from __future__ import annotations

import getpass
import hashlib
import json
import os
import plistlib
import re
import struct
import subprocess
import sys
import tempfile
import time
import tomllib
import unicodedata
import zlib
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
MAX_FILE_BYTES = 2_000_000

#: Never walked: git's own folder, the environment and the tools' caches.
NOT_WALKED = frozenset(
    {".git", ".venv", "__pycache__", ".mypy_cache", ".ruff_cache", ".pytest_cache"}
)
#: Folders a build or smoke run makes (4.6.6-4.6.9, 4.8, 3.10; CI's out folders).
BUILD_DIR_NAMES = frozenset(
    {"build", "dist", "dist-release", "smoke-report", "squashfs-root", "pyinstaller-config"}
)
BUILD_DIR_SUFFIXES = (".app", ".appdir")
BUILD_FILE_SUFFIXES = (".dmg", ".appimage", ".exe", ".msi", ".pkg", ".zsync", ".pyz", ".toc")
BUILD_FILE_PATTERNS = (
    re.compile(r"warn-.*\.txt"),
    re.compile(r"xref-.*\.html"),
    re.compile(r"(bundle|selftest)-(macos|windows|linux)-.*\.(json|png)"),
    re.compile(r"launchservices-.*\.txt"),
    re.compile(r"SHA256SUMS(\.txt)?"),
    re.compile(r"release-report\.md"),
    re.compile(r"TinyH5-.*-(macos|windows|linux)-.*"),
)
THE_SPEC = "packaging/tinyh5.spec"
#: Folders of committed generated files and exactly what they hold (2.1, 2.2, 2.6).
GENERATED_FOLDERS: dict[str, frozenset[str]] = {
    "docs/screenshots": frozenset(
        {"browse-light.png", "plot-dark.png", "image-light.png", "search-dark.png"}
    ),
    "packaging/icons": frozenset({"tinyh5.svg", "TinyH5.icns", "TinyH5.ico"}),
    "tinyh5/resources/app": frozenset(
        f"tinyh5-{size}.png" for size in (16, 24, 32, 48, 64, 128, 256, 512)
    ),
}
RUNTIME_HOOK = "packaging/pyinstaller/rthooks/tinyh5_rth_pyside6.py"

#: Third-party texts that keep their holders' names and addresses (wave-1 notes 3.6).
THIRD_PARTY_PREFIX = "packaging/licenses/"
#: The texts of that folder the project wrote itself (3.5, 5.4): checked like every other file.
PROJECT_LICENCE_TEXTS = frozenset(
    {
        "packaging/licenses/SOURCES.md",
        "packaging/licenses/LGPL-RELINKING.txt",
        "packaging/licenses/QT-NOTICE.txt",
    }
)
#: The user's own files (13 L-10): the licence and the pyproject author line.
OWN_FILES = frozenset({"LICENSE"})
#: Logins that name a CI machine, not a person (their home paths appear in CI-path test data).
GENERIC_LOGINS = frozenset(
    {"runner", "runneradmin", "root", "admin", "administrator", "user", "vscode", "ubuntu"}
)

EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b")
STRONG_SECRETS: dict[str, re.Pattern[str]] = {
    "PEM private key": re.compile(r"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY(?: BLOCK)?-----"),
    "DER key or certificate in base64": re.compile(r"(?<![A-Za-z0-9+/])MII[A-Za-z0-9+/]{60,}"),
    "long base64 blob": re.compile(r"(?<![A-Za-z0-9+/])[A-Za-z0-9+/]{200,}={0,2}"),
    "GitHub token": re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{40,})"),
    "AWS access key": re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    "Slack token": re.compile(r"\bxox[abposr]-[A-Za-z0-9-]{10,}"),
    "Google API key": re.compile(r"\bAIza[0-9A-Za-z_-]{35}"),
    "API secret key": re.compile(r"\bsk-(?:ant-|proj-)?[A-Za-z0-9_-]{32,}"),
    "Stripe live key": re.compile(r"\b[rs]k_live_[0-9A-Za-z]{20,}"),
    "JSON web token": re.compile(r"\beyJ[\w-]{10,}\.eyJ[\w-]{10,}\.[\w-]{10,}"),
    "Apple app-specific password": re.compile(
        r"(?<![\w-])[a-z]{4}-[a-z]{4}-[a-z]{4}-[a-z]{4}(?![\w-])"
    ),
}
SECRET_ASSIGNMENT = re.compile(
    r"(?i)\b(?P<name>[\w.-]*(?:password|passwd|passphrase|secret|token|api[_-]?key"
    r"|private[_-]?key|access[_-]?key)[\w.-]*)[\"']?\s*[:=]\s*(?P<q>[\"'])"
    r"(?P<value>[^\"'\s]{6,})(?P=q)"
)
PASSWORD_FLAG = re.compile(
    r"(?i)--(?:password|passphrase|token|api-key|secret)[= ][\"']?(?P<value>[^\s\"']+)"
)
#: Files that hold keys, certificates or credentials, by suffix or name.
SECRET_FILE_SUFFIXES = (
    ".p12", ".pfx", ".p8", ".pem", ".key", ".cer", ".crt", ".der", ".keychain",
    ".keychain-db", ".mobileprovision", ".provisionprofile", ".jks", ".keystore",
)  # fmt: skip
SECRET_FILE_NAMES = frozenset({".env", ".netrc", ".npmrc", ".pypirc", "credentials.json"})

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
#: Samples for the readers' own tests are put together at run time, so this file never holds a
#: string that its own checks would flag.
AT = "@"
DASHES = "-" * 5
TMP6_ENV = "TINYH5_TMP6"

#: Root entries Milestone 6 adds beside the ones the index already tracks: the packaging folder
#: (2.2) and the line-ending rules of the wave-1 integration check.
NEW_ROOT_ENTRIES = frozenset({"packaging", ".gitattributes"})
#: Names no Windows checkout can create (CI checks the repository out on Windows runners).
WINDOWS_RESERVED = re.compile(r"(?i)(?:CON|PRN|AUX|NUL|COM[0-9]|LPT[0-9])(?:\..*)?")
WINDOWS_FORBIDDEN = frozenset('<>:"|?*\\') | frozenset(chr(code) for code in range(32))
#: A Windows runner checks out under ``D:\a\<repo>\<repo>\``; git there refuses a path of 260
#: characters or more unless ``core.longpaths`` is set, so repository paths stay well below.
MAX_PATH_CHARS = 200
#: Every script a user, CI or a test runs from ``scripts/`` (4.7 and the earlier milestones').
SCRIPT_NAMES = tuple(sorted(path.name for path in (REPO / "scripts").glob("*.py")))
#: Milestone 6's new files that must reach the commit (contract 2.1-2.6 and the wave-1
#: line-ending rules): a missing one, or one an ignore rule hides from ``git add``, would leave
#: CI without it.
M6_DELIVERABLES: tuple[str, ...] = (
    ".gitattributes",
    ".github/workflows/release.yml",
    "docs/RELEASING.md",
    *(f"docs/screenshots/{name}" for name in sorted(GENERATED_FOLDERS["docs/screenshots"])),
    *(f"packaging/icons/{name}" for name in sorted(GENERATED_FOLDERS["packaging/icons"])),
    "packaging/linux/AppRun",
    "packaging/linux/org.tinyh5.TinyH5.desktop",
    "packaging/linux/org.tinyh5.TinyH5.xml",
    "packaging/macos/entitlements.plist",
    "packaging/pyinstaller/rthooks.dat",
    RUNTIME_HOOK,
    THE_SPEC,
    "packaging/windows/tinyh5.iss",
    *(
        f"packaging/licenses/{name}"
        for name in (
            "APPIMAGE-RUNTIME.txt",
            "GPL-3.0.txt",
            "LGPL-2.1.txt",
            "LGPL-3.0.txt",
            "LGPL-RELINKING.txt",
            "PYTHON-RUNTIME.txt",
            "QT-NOTICE.txt",
            "QT-THIRD-PARTY.txt",
            "SOURCES.md",
        )
    ),
    *(
        f"scripts/{name}.py"
        for name in (
            "build_release",
            "check_bundle",
            "make_app_icon",
            "make_screenshots",
            "measure_m6",
            "smoke_release",
        )
    ),
    *(
        f"scripts/ship/{name}.py"
        for name in (
            "__init__",
            "binfloor",
            "build",
            "bundlecheck",
            "licenses",
            "linux",
            "macos",
            "meta",
            "rules",
            "smoke",
            "windows",
        )
    ),
    "tests/packaging/__init__.py",
    "tests/packaging/conftest.py",
    *(f"tinyh5/resources/app/{name}" for name in sorted(GENERATED_FOLDERS["tinyh5/resources/app"])),
    "tinyh5/selftest.py",
    "tinyh5/services/associations.py",
    "tinyh5/services/desktop_integration.py",
    "tinyh5/ui/external.py",
    "tinyh5/ui/theme/app_icon.py",
)
#: Folders whose every file (caches and Finder's ``.DS_Store`` aside) belongs to the commit.
M6_WHOLE_FOLDERS = (
    "packaging",
    "scripts/ship",
    "tests/packaging",
    "docs/screenshots",
    "tinyh5/resources/app",
)
#: ``tempfile`` prefixes of TinyH5 and its scripts (``tinyh5-selftest-``,
#: ``tinyh5-screenshots-``, ``tinyh5-m6-``, ``.tinyh5-write-test-``, …), and the age at which a
#: folder with one counts as left behind rather than in use by a run under way.
TEMP_PREFIXES = ("tinyh5-", ".tinyh5-")
LEFTOVER_AGE_S = 30 * 60


# --------------------------------------------------------------------------------------------
# .gitignore


@dataclass(frozen=True, slots=True)
class IgnoreRule:
    """One ``.gitignore`` line: ``base`` is the folder of its file (``""`` at the root)."""

    base: str
    regex: re.Pattern[str]
    negated: bool
    dir_only: bool
    anchored: bool


def _glob_regex(pattern: str) -> re.Pattern[str]:
    """gitignore's glob: ``*`` and ``?`` stop at ``/``, ``**/`` and a final ``/**`` cross it."""
    out: list[str] = []
    i = 0
    while i < len(pattern):
        if pattern.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
            continue
        if pattern.startswith("/**", i) and i + 3 == len(pattern):
            out.append("/.*")
            i += 3
            continue
        char = pattern[i]
        if char == "*":
            out.append("[^/]*")
        elif char == "?":
            out.append("[^/]")
        elif char == "[" and (end := pattern.find("]", i + 2)) != -1:
            body = pattern[i + 1 : end]
            out.append("[" + ("^" + body[1:] if body.startswith("!") else body) + "]")
            i = end
        else:
            out.append(re.escape(char))
        i += 1
    return re.compile("".join(out) + r"\Z")


def parse_gitignore(text: str, base: str = "") -> list[IgnoreRule]:
    rules: list[IgnoreRule] = []
    for raw in text.splitlines():
        line = raw.rstrip()
        if not line or line.startswith("#"):
            continue
        negated = line.startswith("!")
        if negated:
            line = line[1:]
        if line.startswith("\\"):
            line = line[1:]
        dir_only = line.endswith("/")
        line = line.rstrip("/")
        anchored = "/" in line
        line = line.lstrip("/")
        if line:
            rules.append(IgnoreRule(base, _glob_regex(line), negated, dir_only, anchored))
    return rules


def is_ignored(path: str, is_dir: bool, rules: Iterable[IgnoreRule]) -> bool:
    """Whether git ignores ``path`` (POSIX, relative to the checkout); the last match wins."""
    ignored = False
    for rule in rules:
        if rule.dir_only and not is_dir:
            continue
        if rule.base:
            if not path.startswith(rule.base + "/"):
                continue
            sub = path[len(rule.base) + 1 :]
        else:
            sub = path
        target = sub if rule.anchored else sub.rsplit("/", 1)[-1]
        if rule.regex.match(target):
            ignored = not rule.negated
    return ignored


# --------------------------------------------------------------------------------------------
# The git index (read directly; git is never run)


def git_dir() -> Path | None:
    dotgit = REPO / ".git"
    if dotgit.is_dir():
        return dotgit
    if dotgit.is_file():
        match = re.match(r"gitdir:\s*(.+)", dotgit.read_text(encoding="utf-8").strip())
        if match:
            return (REPO / match.group(1)).resolve()
    return None


def _varint(data: bytes, pos: int) -> tuple[int, int]:
    """git's offset varint (``decode_varint`` of ``varint.c``)."""
    byte = data[pos]
    pos += 1
    value = byte & 0x7F
    while byte & 0x80:
        value += 1
        byte = data[pos]
        pos += 1
        value = (value << 7) + (byte & 0x7F)
    return value, pos


def parse_index(data: bytes) -> dict[str, bytes]:
    """Path (NFC, POSIX) to blob SHA-1 for every entry of a version 2, 3 or 4 git index."""
    assert data[:4] == b"DIRC", "not a git index"
    version, count = struct.unpack(">II", data[4:12])
    assert version in {2, 3, 4}, f"git index version {version}"
    entries: dict[str, bytes] = {}
    pos = 12
    previous = b""
    for _ in range(count):
        start = pos
        sha = data[start + 40 : start + 60]
        (flags,) = struct.unpack(">H", data[start + 60 : start + 62])
        pos = start + 62
        if version >= 3 and flags & 0x4000:
            pos += 2
        if version == 4:
            strip, pos = _varint(data, pos)
            end = data.index(b"\0", pos)
            name = previous[: len(previous) - strip] + data[pos:end]
            pos = end + 1
        else:
            end = data.index(b"\0", pos)
            name = data[pos:end]
            pos = start + ((end - start + 8) & ~7)
        previous = name
        entries[unicodedata.normalize("NFC", name.decode("utf-8", "surrogateescape"))] = sha
    return entries


def blob_sha(content: bytes) -> bytes:
    return hashlib.sha1(b"blob %d\0" % len(content) + content, usedforsecurity=False).digest()


@cache
def index_entries() -> dict[str, bytes] | None:
    folder = git_dir()
    if folder is None or not (folder / "index").is_file():
        return None
    return parse_index((folder / "index").read_bytes())


# --------------------------------------------------------------------------------------------
# The repository's files


def _posix(path: Path) -> str:
    return unicodedata.normalize("NFC", path.relative_to(REPO).as_posix())


def walk(*, honour_ignore: bool) -> Iterator[tuple[Path, bool]]:
    """``(path, is_dir)`` below the checkout, top-down, without :data:`NOT_WALKED`; with
    ``honour_ignore`` also without what git ignores (ignored folders are not entered)."""
    rules: list[IgnoreRule] = []
    if honour_ignore:
        folder = git_dir()
        exclude = folder / "info" / "exclude" if folder else None
        if exclude is not None and exclude.is_file():
            rules += parse_gitignore(exclude.read_text(encoding="utf-8"))
    for root, dirs, files in os.walk(REPO):
        here = Path(root)
        rel_here = "" if here == REPO else _posix(here)
        if honour_ignore and ".gitignore" in files:
            rules += parse_gitignore((here / ".gitignore").read_text(encoding="utf-8"), rel_here)
        kept: list[str] = []
        for name in sorted(dirs):
            path = here / name
            if name in NOT_WALKED or path.is_symlink():
                continue
            if honour_ignore and is_ignored(_posix(path), True, rules):
                continue
            kept.append(name)
            yield path, True
        dirs[:] = kept
        for name in sorted(files):
            path = here / name
            if honour_ignore and is_ignored(_posix(path), False, rules):
                continue
            yield path, False


@cache
def repository_files() -> tuple[str, ...]:
    """Every file git would see: the non-ignored working tree plus every tracked path."""
    found = {_posix(path) for path, is_dir in walk(honour_ignore=True) if not is_dir}
    found |= {path for path in index_entries() or {} if (REPO / path).is_file()}
    return tuple(sorted(found))


@cache
def new_or_changed_files() -> tuple[str, ...] | None:
    """Repository files not in the index or whose content differs from it (``None`` without
    an index)."""
    entries = index_entries()
    if entries is None:
        return None
    result: list[str] = []
    for path in repository_files():
        sha = entries.get(path)
        if sha is None:
            result.append(path)
            continue
        content = (REPO / path).read_bytes()
        if blob_sha(content) != sha and blob_sha(content.replace(b"\r\n", b"\n")) != sha:
            result.append(path)
    return tuple(result)


def read_text(path: str) -> str | None:
    """The file as UTF-8 text, or ``None`` for a binary file."""
    data = (REPO / path).read_bytes()
    if b"\0" in data[:8192]:
        return None
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return None


def png_texts(data: bytes) -> list[str]:
    """The text of every ``tEXt``, ``zTXt``, ``iTXt`` and ``eXIf`` chunk of every PNG stream
    in ``data`` (also the PNGs inside ``.icns`` and ``.ico`` files)."""
    texts: list[str] = []
    start = data.find(PNG_SIGNATURE)
    while start != -1:
        pos = start + len(PNG_SIGNATURE)
        while pos + 8 <= len(data):
            length, kind = struct.unpack(">I4s", data[pos : pos + 8])
            body = data[pos + 8 : pos + 8 + length]
            if kind == b"tEXt":
                texts.append(body.replace(b"\0", b": ").decode("latin-1"))
            elif kind == b"zTXt":
                key, _, rest = body.partition(b"\0")
                texts.append(
                    key.decode("latin-1") + ": " + zlib.decompress(rest[1:]).decode("latin-1")
                )
            elif kind == b"iTXt":
                key, _, rest = body.partition(b"\0")
                compressed, rest = rest[0], rest[2:]
                _, _, rest = rest.partition(b"\0")
                _, _, text = rest.partition(b"\0")
                if compressed:
                    text = zlib.decompress(text)
                texts.append(key.decode("latin-1") + ": " + text.decode("utf-8", "replace"))
            elif kind == b"eXIf":
                texts.append(body.decode("latin-1"))
            if kind == b"IEND" or length > len(data):
                break
            pos += 12 + length
        start = data.find(PNG_SIGNATURE, start + len(PNG_SIGNATURE))
    return texts


# --------------------------------------------------------------------------------------------
# Personal data of this machine and project


@dataclass(frozen=True, slots=True)
class Personal:
    """Words that must not appear: the author's names, the login and the home folder."""

    words: tuple[str, ...]
    home: str | None

    def text_hits(self, text: str) -> list[str]:
        hits = [
            word
            for word in self.words
            if re.search(rf"(?<![A-Za-z0-9]){re.escape(word)}(?![A-Za-z0-9])", text, re.I)
        ]
        if self.home and self.home.lower() in text.lower():
            hits.append(self.home)
        return hits

    def byte_hits(self, data: bytes) -> list[str]:
        lowered = data.lower()
        needles = [word for word in self.words if len(word) >= 4]
        if self.home:
            needles.append(self.home)
        return [
            needle
            for needle in needles
            if needle.lower().encode("utf-8") in lowered
            or needle.lower().encode("utf-16-le") in lowered
        ]


@cache
def personal() -> Personal:
    project = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    people = [*project.get("authors", []), *project.get("maintainers", [])]
    words: set[str] = set()
    for person in people:
        name = str(person.get("name", ""))
        words |= {part for part in re.split(r"[\s,.;()]+", name) if len(part) >= 3}
        if name.strip():
            words.add(name.strip())
        if person.get("email"):
            words.add(str(person["email"]))
    logins = {getpass.getuser(), Path.home().name}
    personal_logins = {login for login in logins if login and login.lower() not in GENERIC_LOGINS}
    words |= {login for login in personal_logins if len(login) >= 3}
    home = str(Path.home()) if personal_logins & {Path.home().name} else None
    return Personal(words=tuple(sorted(words)), home=home)


def is_third_party_text(path: str) -> bool:
    """A licence text copied verbatim from a third party (not one the project wrote)."""
    return path.startswith(THIRD_PARTY_PREFIX) and path not in PROJECT_LICENCE_TEXTS


def without_author_line(text: str) -> str:
    """``pyproject.toml`` without its ``authors``/``maintainers`` lines (the user's own)."""
    return "\n".join(
        line for line in text.splitlines() if not re.match(r"\s*(authors|maintainers)\s*=", line)
    )


# --------------------------------------------------------------------------------------------
# 1-3. Build output, sizes, packaging/


def test_no_build_output_anywhere_in_the_checkout() -> None:
    problems: list[str] = []
    for path, is_dir in walk(honour_ignore=False):
        rel = _posix(path)
        name = path.name.lower()
        if is_dir:
            if name in BUILD_DIR_NAMES or name.endswith(BUILD_DIR_SUFFIXES):
                problems.append(f"build folder: {rel}/")
            elif (path / "_internal").is_dir():
                problems.append(f"one-folder bundle: {rel}/")
            continue
        if name.endswith(BUILD_FILE_SUFFIXES):
            problems.append(f"installer or build file: {rel}")
        elif any(pattern.fullmatch(path.name) for pattern in BUILD_FILE_PATTERNS):
            problems.append(f"build or smoke report: {rel}")
        elif name.endswith(".spec") and rel != THE_SPEC:
            problems.append(f"a spec other than {THE_SPEC}: {rel}")
    for folder, expected in GENERATED_FOLDERS.items():
        present = {entry.name for entry in (REPO / folder).iterdir() if entry.name != ".DS_Store"}
        if present != expected:
            problems.append(
                f"{folder} holds {sorted(present - expected)} beyond, and lacks "
                f"{sorted(expected - present)} of, its generated files"
            )
    assert not problems, "\n".join(problems)


def test_no_repository_file_is_over_2_mb() -> None:
    files = repository_files()
    assert len(files) > 400, f"the walk found only {len(files)} files"
    big = {path: size for path in files if (size := (REPO / path).stat().st_size) > MAX_FILE_BYTES}
    assert not big, f"files over {MAX_FILE_BYTES:,} bytes: {big}"


def test_packaging_is_not_a_python_package() -> None:
    packaging = REPO / "packaging"
    inits = sorted(_posix(path) for path in packaging.rglob("__init__.py"))
    assert not inits, f"__init__.py under packaging/ (rule 90): {inits}"
    python_files = sorted(_posix(path) for path in packaging.rglob("*.py"))
    assert python_files == [RUNTIME_HOOK], python_files
    # From the checkout (the current folder first on sys.path), "packaging" is PyPA's library.
    completed = subprocess.run(
        [sys.executable, "-c", "import packaging, json; print(json.dumps(packaging.__file__))"],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert completed.returncode == 0, completed.stderr
    location = json.loads(completed.stdout)
    assert location is not None, "'import packaging' found the namespace folder of the checkout"
    assert not Path(location).resolve().is_relative_to(REPO / "packaging"), location


def test_no_name_in_the_checkout_starts_with_a_dash() -> None:
    """An option taken for a path (``script.py --help`` writing into ``./--help/``) leaves a
    file or folder whose name starts with ``-``; none may exist, ignored folders included."""
    problems = [
        f"{_posix(path)}{'/' if is_dir else ''}: {_size(path)[0]} files, {_size(path)[1]:,} bytes"
        for path, is_dir in walk(honour_ignore=False)
        if path.name.startswith("-")
    ]
    assert not problems, "an option was taken for a path:\n" + "\n".join(problems)


def stray_new_files(
    new_files: Iterable[str], tracked: Iterable[str], allowed_roots: frozenset[str]
) -> dict[str, list[str]]:
    """New files whose first path part is neither a root entry the index tracks nor one of
    ``allowed_roots``, by that first part."""
    tracked_roots = {path.split("/", 1)[0] for path in tracked}
    stray: dict[str, list[str]] = {}
    for path in new_files:
        root = path.split("/", 1)[0]
        if root not in tracked_roots and root not in allowed_roots:
            stray.setdefault(root, []).append(path)
    return stray


def test_new_files_lie_in_folders_the_project_already_has() -> None:
    """Milestone 6 adds files under the project's own folders (2.1-2.6) and one root file;
    anything else at the root is a run's leftover."""
    entries = index_entries()
    files = new_or_changed_files()
    if entries is None or files is None:
        pytest.skip("no git index: new files cannot be told from old ones")
    new = [path for path in files if path not in entries]
    stray = stray_new_files(new, entries, NEW_ROOT_ENTRIES)
    assert not stray, "new entries at the root of the checkout:\n" + "\n".join(
        f"{root}: {len(paths)} files, e.g. {paths[:3]}" for root, paths in sorted(stray.items())
    )


def test_no_milestone_6_deliverable_is_missing_or_ignored() -> None:
    """Every new file of the contract's file map, and every file of the folders Milestone 6
    adds, is a repository file: present and not hidden by ``.gitignore`` (whose ``build/`` and
    ``dist/`` rules match at any depth)."""
    files = set(repository_files())
    problems = [
        f"{path}: {'ignored by git' if (REPO / path).is_file() else 'missing'}"
        for path in M6_DELIVERABLES
        if path not in files
    ]
    for folder in M6_WHOLE_FOLDERS:
        for path in sorted((REPO / folder).rglob("*")):
            if not path.is_file() or path.name == ".DS_Store" or "__pycache__" in path.parts:
                continue
            if (rel := _posix(path)) not in files:
                problems.append(f"{rel}: ignored by git")
    assert not problems, "\n".join(problems)


RELEASE_YML = REPO / ".github" / "workflows" / "release.yml"
#: A relative folder ``release.yml`` writes into: ``--out X``, ``mkdir -p X``, upload ``path: X/``.
RELEASE_OUTPUT = re.compile(
    r"(?:--out\s+|mkdir\s+-p\s+|^\s*path:\s+)(?P<folder>[A-Za-z0-9][\w.-]*)(?:/|\s|$)",
    re.MULTILINE,
)


def release_output_folders(text: str) -> set[str]:
    """The checkout-relative top folders a workflow writes (``$RUNNER_TEMP`` ones excluded)."""
    return {match.group("folder") for match in RELEASE_OUTPUT.finditer(text)}


def test_the_release_workflow_s_output_folders_are_ignored() -> None:
    folders = release_output_folders(RELEASE_YML.read_text(encoding="utf-8"))
    assert {"dist-release", "smoke-report", "release"} <= folders, folders
    rules = parse_gitignore((REPO / ".gitignore").read_text(encoding="utf-8"))
    not_ignored = sorted(folder for folder in folders if not is_ignored(folder, True, rules))
    assert not not_ignored, (
        f"release.yml writes into folders .gitignore does not hide: {not_ignored}"
    )
    # The rules hide only those folders: the workflow file and the docs that name them stay.
    for path in (".github/workflows/release.yml", "docs/RELEASING.md", "scripts/smoke_release.py"):
        assert not is_ignored(path, False, rules), path
    assert not is_ignored("docs/release", True, rules)


def test_the_output_folder_reader_finds_what_it_should() -> None:
    text = (
        'run: build.py --work "$RUNNER_TEMP/work" --out dist-release\n'
        '          --out "$RUNNER_TEMP/x"\n'
        "          mkdir -p release\n"
        '          mkdir -p "$RUNNER_TEMP/tinyh5-notary"\n'
        "          path: smoke-report/\n"
        "          path: ${{ runner.temp }}/appimage\n"
    )
    assert release_output_folders(text) == {"dist-release", "release", "smoke-report"}


def checkout_problems(paths: Iterable[str]) -> list[str]:
    """Why each path (POSIX, relative) could not be checked out on Windows or on the default
    case-insensitive file systems of macOS and Windows."""
    every: set[str] = set()
    for path in paths:
        parts = path.split("/")
        every |= {"/".join(parts[: k + 1]) for k in range(len(parts))}
    problems: list[str] = []
    folded: dict[str, list[str]] = {}
    for path in sorted(every):
        name = path.rsplit("/", 1)[-1]
        if set(name) & WINDOWS_FORBIDDEN:
            problems.append(f"{path}: a character Windows forbids")
        if name.endswith((".", " ")):
            problems.append(f"{path}: Windows drops a final dot or space")
        if WINDOWS_RESERVED.fullmatch(name):
            problems.append(f"{path}: a reserved Windows device name")
        if len(path) > MAX_PATH_CHARS:
            problems.append(f"{path}: {len(path)} characters (at most {MAX_PATH_CHARS})")
        folded.setdefault(unicodedata.normalize("NFC", path).casefold(), []).append(path)
    problems += [f"differ only in case: {same}" for same in folded.values() if len(same) > 1]
    return problems


def test_every_repository_path_checks_out_on_every_ci_system() -> None:
    problems = checkout_problems(repository_files())
    assert not problems, "\n".join(problems)


@pytest.mark.parametrize("script", SCRIPT_NAMES)
def test_asking_a_script_for_help_writes_nothing(script: str, tmp_path: Path) -> None:
    """``scripts/<script> --help`` (what a user, the docs and the docs' checks run) prints its
    usage and exits 0 without writing a file: not in its working folder, not in the temporary
    folder, not in the checkout."""
    cwd = tmp_path / "cwd"
    temp = tmp_path / "tmp"
    cwd.mkdir()
    temp.mkdir()
    env = {name: value for name, value in os.environ.items() if not name.startswith("PYTEST_")}
    env.update(
        MallocLargeCache="0",
        QT_QPA_PLATFORM="offscreen",
        PYTHONUTF8="1",
        PYTHONDONTWRITEBYTECODE="1",
        COLUMNS="200",
        TMPDIR=str(temp),
        TEMP=str(temp),
        TMP=str(temp),
    )
    before = sorted(entry.name for entry in REPO.iterdir())
    completed = subprocess.run(
        [sys.executable, str(REPO / "scripts" / script), "--help"],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=180,
        check=False,
    )
    after = sorted(entry.name for entry in REPO.iterdir())
    problems: list[str] = []
    if completed.returncode != 0:
        problems.append(f"exit {completed.returncode}: {completed.stderr[-600:]}")
    if "usage:" not in completed.stdout.lower():
        problems.append(f"no usage printed; stdout: {completed.stdout[-300:]!r}")
    for label, folder in (("its working folder", cwd), ("the temporary folder", temp)):
        written = sorted(path.relative_to(folder).as_posix() for path in folder.rglob("*"))
        if written:
            problems.append(f"wrote {len(written)} entries into {label}: {written[:5]}")
    if after != before:
        problems.append(f"changed the checkout's root: {sorted(set(after) ^ set(before))}")
    assert not problems, f"{script} --help:\n" + "\n".join(problems)


# --------------------------------------------------------------------------------------------
# 4-6. Secrets, e-mail addresses, personal data


def test_nothing_in_the_repository_looks_like_a_secret() -> None:
    problems: list[str] = []
    for path in repository_files():
        name = path.rsplit("/", 1)[-1].lower()
        if name.endswith(SECRET_FILE_SUFFIXES) or name in SECRET_FILE_NAMES:
            problems.append(f"{path}: a key, certificate or credentials file")
        text = read_text(path)
        if text is None:
            continue
        for label, pattern in STRONG_SECRETS.items():
            problems += [f"{path}: {label}: {m.group(0)[:60]}" for m in pattern.finditer(text)]
        if path.startswith("tests/"):
            continue
        for match in SECRET_ASSIGNMENT.finditer(text):
            value = match.group("value")
            if value[0] in "$<{%(" or re.fullmatch(r"[A-Z][A-Z0-9_]*", value):
                continue  # an expression, a placeholder or a variable's name
            problems.append(f"{path}: {match.group('name')} = {value[:4]}…")
        for match in PASSWORD_FLAG.finditer(text):
            value = match.group("value")
            if value[0] in "$<{%(@" or value.startswith("-"):
                continue
            problems.append(f"{path}: {match.group(0)[:40]}…")
    assert not problems, "\n".join(problems)


def test_no_e_mail_address_in_the_repository() -> None:
    problems: list[str] = []
    for path in repository_files():
        if is_third_party_text(path):
            continue
        data = (REPO / path).read_bytes()
        text = read_text(path)
        texts = [text] if text is not None else png_texts(data)
        problems += [f"{path}: {m.group(0)}" for t in texts for m in EMAIL.finditer(t)]
    assert not problems, "\n".join(problems)


def test_no_personal_name_login_or_home_folder_in_new_or_changed_files() -> None:
    files = new_or_changed_files()
    if files is None:
        pytest.skip("no git index: new files cannot be told from old ones")
    who = personal()
    assert who.words, "pyproject.toml names no author"
    entries = index_entries() or {}
    # The reader is not vacuous: a file the index does not know is scanned.
    if "tinyh5/selftest.py" not in entries:
        assert "tinyh5/selftest.py" in files
    problems: list[str] = []
    for path in files:
        if path in OWN_FILES or is_third_party_text(path):
            continue
        data = (REPO / path).read_bytes()
        text = read_text(path)
        if text is not None:
            if path == "pyproject.toml":
                text = without_author_line(text)
            hits = who.text_hits(text)
        else:
            hits = who.byte_hits(data) + [hit for t in png_texts(data) for hit in who.text_hits(t)]
        problems += [f"{path}: names {hit!r}" for hit in sorted(set(hits))]
    assert not problems, "\n".join(problems)


# --------------------------------------------------------------------------------------------
# 7-8. PyInstaller's cache and $TMP6


def pyinstaller_default_caches(
    home: Path, environ: dict[str, str], platform: str = sys.platform
) -> list[Path]:
    """Where PyInstaller 6 keeps its cache without ``PYINSTALLER_CONFIG_DIR``
    (``PyInstaller.configure._get_pyinstaller_cache_dir``; on Linux also its old place)."""
    if platform == "darwin":
        return [home / "Library" / "Application Support" / "pyinstaller"]
    if platform == "win32":
        local = environ.get("LOCALAPPDATA")
        return [Path(local) / "pyinstaller" if local else home / "Application Data" / "pyinstaller"]
    cache_home = environ.get("XDG_CACHE_HOME") or str(home / ".cache")
    data_home = environ.get("XDG_DATA_HOME") or str(home / ".local" / "share")
    return [Path(cache_home) / "pyinstaller", Path(data_home) / "pyinstaller"]


def test_pyinstaller_s_default_cache_is_absent(tmp_path: Path) -> None:
    caches = pyinstaller_default_caches(Path.home(), dict(os.environ))
    present = [str(path) for path in caches if path.exists()]
    assert not present, f"PyInstaller's cache outside a build's work folder (4.6.6): {present}"

    # The path is the one PyInstaller itself computes (under a fake home, so nothing real moves).
    probe = (
        "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('PyInstaller') else 3)"
    )
    if subprocess.run([sys.executable, "-c", probe], check=False, timeout=120).returncode == 3:
        return  # PyInstaller is in the build group only; the formula above still applies
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    env = {
        name: value
        for name, value in os.environ.items()
        if name not in {"PYINSTALLER_CONFIG_DIR", "XDG_CACHE_HOME", "XDG_DATA_HOME"}
    }
    env.update(HOME=str(fake_home), USERPROFILE=str(fake_home), LOCALAPPDATA=str(fake_home / "L"))
    code = (
        "import json; from PyInstaller.configure import _get_pyinstaller_cache_dir as f; "
        "print(json.dumps(f()))"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )
    assert completed.returncode == 0, completed.stderr[-2000:]
    expected = pyinstaller_default_caches(fake_home, env)[0]
    assert Path(json.loads(completed.stdout.strip().splitlines()[-1])) == expected
    real = pyinstaller_default_caches(Path.home(), dict(os.environ))
    assert not any(path.exists() for path in real), f"the probe created {real}"


def tmp6_folders() -> list[Path]:
    raw = os.environ.get(TMP6_ENV, "").strip()
    if raw:
        return [Path(raw)]
    if not hasattr(os, "getuid"):
        return []
    slug = re.sub(r"[^A-Za-z0-9]", "-", str(REPO))
    found: dict[Path, None] = {}
    for root in (Path("/private/tmp"), Path("/tmp")):
        base = root / f"claude-{os.getuid()}" / slug
        if base.is_dir():
            for folder in sorted(base.glob("*/scratchpad/m6build")):
                found.setdefault(folder.resolve(), None)
    return list(found)


def _size(path: Path) -> tuple[int, int]:
    if path.is_file() or path.is_symlink():
        return 1, path.lstat().st_size
    files = [p for p in path.rglob("*") if p.is_file() and not p.is_symlink()]
    return len(files), sum(p.stat().st_size for p in files)


def test_tmp6_is_emptied(tmp_path_factory: pytest.TempPathFactory) -> None:
    own = tmp_path_factory.getbasetemp().resolve()
    problems: list[str] = []
    for folder in tmp6_folders():
        if not folder.exists():
            continue
        for entry in sorted(folder.iterdir()):
            resolved = entry.resolve()
            if own == resolved or own.is_relative_to(resolved):
                continue  # this session's own base temp lies in it
            count, size = _size(entry)
            problems.append(f"{entry}: {count} files, {size:,} bytes")
    assert not problems, "$TMP6 is not emptied:\n" + "\n".join(problems)


def temporary_roots() -> list[Path]:
    """The system's temporary folders: ``tempfile``'s and, where they exist, ``/tmp`` and
    ``/var/tmp`` (W3-A's link folders go to ``/tmp``: wave-3 notes 2.7)."""
    roots = {Path(tempfile.gettempdir()).resolve(): None}
    for raw in ("/tmp", "/var/tmp"):
        if Path(raw).is_dir():
            roots.setdefault(Path(raw).resolve(), None)
    return list(roots)


def leftover_temporaries(roots: Iterable[Path], now: float) -> list[str]:
    """Entries of ``roots`` with a TinyH5 prefix untouched for :data:`LEFTOVER_AGE_S`."""
    found: list[str] = []
    for root in roots:
        try:
            entries = sorted(root.iterdir())
        except OSError:
            continue
        for entry in entries:
            if not entry.name.startswith(TEMP_PREFIXES):
                continue
            try:
                age = now - entry.lstat().st_mtime
            except OSError:
                continue  # removed meanwhile
            if age >= LEFTOVER_AGE_S:
                found.append(f"{entry}: untouched for {age / 60:.0f} minutes")
    return found


def mounted_temporary_images(info: Mapping[str, object], roots: Iterable[Path]) -> list[str]:
    """Disk images in ``hdiutil info -plist``'s ``info`` whose file lies in one of ``roots``
    (a build's ``.dmg`` that a smoke run or measurement never detached)."""
    folders = [Path(os.path.realpath(root)) for root in roots]
    found: list[str] = []
    images = info.get("images", [])
    for image in images if isinstance(images, list) else []:
        raw = image.get("image-path") if isinstance(image, dict) else None
        if not isinstance(raw, str):
            continue
        path = Path(os.path.realpath(raw))
        if any(path.is_relative_to(folder) for folder in folders):
            mounts = [
                entity.get("mount-point")
                for entity in image.get("system-entities", [])
                if isinstance(entity, dict) and entity.get("mount-point")
            ]
            found.append(f"{raw} mounted at {mounts}")
    return found


def test_no_temporary_folder_or_build_image_is_left_behind() -> None:
    """Beside ``$TMP6``: no TinyH5 temporary folder (self-test app folder, screenshot links,
    measurement work folders) left in the system's temporary folders, and no ``.dmg`` from a
    temporary or ``$TMP6`` folder still attached (8.5: "no image is mounted")."""
    problems = leftover_temporaries(temporary_roots(), time.time())
    if sys.platform == "darwin":
        completed = subprocess.run(
            ["hdiutil", "info", "-plist"], capture_output=True, check=False, timeout=120
        )
        assert completed.returncode == 0, completed.stderr.decode("utf-8", "replace")
        info = plistlib.loads(completed.stdout)
        roots = [*temporary_roots(), Path("/private/var/folders"), *tmp6_folders()]
        problems += mounted_temporary_images(info, roots)
    assert not problems, "left behind:\n" + "\n".join(problems)


# --------------------------------------------------------------------------------------------
# The readers themselves (a wrong reader would make the checks above vacuous)


def test_the_gitignore_reader_follows_git_s_rules() -> None:
    rules = parse_gitignore(
        "# comment\nfixtures/\ntests/.fixtures/\n*.pyc\n/top.txt\nbuild/\n!keep.pyc\n"
        "docs/**/draft-*.md\n"
    )
    rules += parse_gitignore("local.txt\n", "tinyh5")
    cases = {
        ("fixtures", True): True,
        ("fixtures", False): False,  # a file named like the folder pattern
        ("deep/fixtures", True): True,  # unanchored: at any depth
        ("tests/.fixtures", True): True,
        ("other/tests/.fixtures", True): False,  # anchored
        ("a/b.pyc", False): True,
        ("a/keep.pyc", False): False,  # negated later
        ("top.txt", False): True,
        ("a/top.txt", False): False,
        ("scripts/ship/build.py", False): False,
        ("scripts/build", True): True,
        ("docs/a/b/draft-1.md", False): True,
        ("docs/draft-1.md", False): True,
        ("docs/final.md", False): False,
        ("tinyh5/local.txt", False): True,
        ("local.txt", False): False,
    }
    got = {key: is_ignored(key[0], key[1], rules) for key in cases}
    assert got == cases


def _index_entry(name: bytes, sha: bytes, *, version: int, previous: bytes = b"") -> bytes:
    head = struct.pack(">10I", *range(10)) + sha + struct.pack(">H", min(len(name), 0xFFF))
    if version == 4:
        common = next(
            (i for i, (x, y) in enumerate(zip(previous, name, strict=False)) if x != y),
            min(len(previous), len(name)),
        )
        strip = len(previous) - common
        assert strip < 0x80
        return head + bytes([strip]) + name[common:] + b"\0"
    entry = head + name
    return entry + b"\0" * (8 - len(entry) % 8)


@pytest.mark.parametrize("version", [2, 4])
def test_the_index_reader_parses_synthetic_indexes(version: int) -> None:
    names = [b"LICENSE", b"tinyh5/app.py", b"tinyh5/applet.py", "docs/Ü.md".encode()]
    data = b"DIRC" + struct.pack(">II", version, len(names))
    previous = b""
    for number, name in enumerate(names):
        data += _index_entry(name, bytes([number]) * 20, version=version, previous=previous)
        previous = name
    data += b"TREE" + b"\0" * 16  # an extension after the entries is ignored
    assert parse_index(data) == {
        name.decode(): bytes([number]) * 20 for number, name in enumerate(names)
    }


def test_the_index_reader_agrees_with_the_real_index() -> None:
    entries = index_entries()
    if entries is None:
        pytest.skip("no git index in this checkout")
    for path in ("LICENSE", "pyproject.toml", "tinyh5/__init__.py", "uv.lock"):
        assert path in entries, path
    # An unchanged file hashes to its index entry: the reader is aligned (a Windows runner's
    # checkout writes CRLF for text files under core.autocrlf, so LF is tried as well).
    content = (REPO / "PROMPT.md").read_bytes()
    assert entries["PROMPT.md"] in {blob_sha(content), blob_sha(content.replace(b"\r\n", b"\n"))}
    assert len(entries) > 400, len(entries)


def test_the_png_text_reader_finds_every_text_chunk() -> None:
    def chunk(kind: bytes, body: bytes) -> bytes:
        return (
            struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))
        )

    png = PNG_SIGNATURE + chunk(b"IHDR", b"\0" * 13)
    address = f"someone{AT}example.org"
    png += chunk(b"tEXt", b"Author\0" + address.encode())
    png += chunk(b"zTXt", b"Comment\0\0" + zlib.compress(b"/Users/someone/x"))
    png += chunk(b"iTXt", b"Title\0\x01\0en\0Titel\0" + zlib.compress("Jörg".encode()))
    png += chunk(b"IEND", b"")
    texts = png_texts(b"icns-header" + png + png)
    assert (
        texts
        == [
            f"Author: {address}",
            "Comment: /Users/someone/x",
            "Title: Jörg",
        ]
        * 2
    )
    assert [m.group(0) for t in texts for m in EMAIL.finditer(t)] == [address] * 2
    who = Personal(words=("Jörg", "someone"), home="/Users/someone")
    assert who.text_hits(texts[1]) == ["someone", "/Users/someone"]
    assert who.byte_hits(png) == ["someone"]  # only tEXt is plain bytes; zTXt is compressed


def test_the_secret_patterns_catch_real_shapes_and_spare_references() -> None:
    caught = {
        f"{DASHES}BEGIN PRIVATE KEY{DASHES}": "PEM private key",
        f"{DASHES}BEGIN RSA PRIVATE KEY{DASHES}": "PEM private key",
        "MIIKZgIBAzCCCi" + "A" * 80: "DER key or certificate in base64",
        "ghp_" + "a1" * 18: "GitHub token",
        "AKIA" + "ABCDEFGHIJKLMNOP": "AWS access key",
        "-".join(("abcd", "efgh", "ijkl", "mnop")): "Apple app-specific password",
        "Q" * 240: "long base64 blob",
    }
    for text, label in caught.items():
        assert STRONG_SECRETS[label].search(text), (label, text)
    spared = [
        'grep -q "BEGIN PRIVATE KEY" "$key"',
        "WINDOWS_CERTIFICATE_PASSWORD: ${{ secrets.WINDOWS_CERTIFICATE_PASSWORD }}",
        "sha256: " + "0123456789abcdef" * 4,
        "uses: actions/checkout@" + "0" * 40 + " # v7",
        "read-only-mode",
    ]
    for text in spared:
        assert not any(p.search(text) for p in STRONG_SECRETS.values()), text
    assert SECRET_ASSIGNMENT.search('PASSWORD = "hunter2-real"')
    assert not EMAIL.search("actions/checkout@v7 and react@18.3.1")
    assert EMAIL.search(f"write to someone.else{AT}mail.example.com")


def test_personal_words_come_from_the_project_not_from_this_file() -> None:
    who = personal()
    project = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    for author in project.get("authors", []):
        assert author["name"].strip() in who.words
    source = Path(__file__).read_text(encoding="utf-8")
    assert not who.text_hits(source), "this file must not name the author, login or home"


def test_only_third_party_licence_texts_are_exempt() -> None:
    """The project's own texts in ``packaging/licenses/`` exist and are scanned; a copied
    third-party text is exempt, and nothing outside the folder is."""
    for path in sorted(PROJECT_LICENCE_TEXTS):
        assert (REPO / path).is_file(), path
        assert not is_third_party_text(path), path
    assert is_third_party_text("packaging/licenses/QT-THIRD-PARTY.txt")
    assert is_third_party_text("packaging/licenses/hdf5plugin/zstd/LICENSE")
    assert not is_third_party_text("packaging/licenses-extra/LICENSE")
    assert not is_third_party_text("docs/RELEASING.md")


def test_stray_new_files_are_told_by_their_root() -> None:
    tracked = ["LICENSE", "docs/ARCHITECTURE.md", "tests/conftest.py", ".github/workflows/ci.yml"]
    new = [
        "docs/RELEASING.md",
        ".github/workflows/release.yml",
        "tests/packaging/test_x.py",
        "packaging/linux/AppRun",
        ".gitattributes",
        "--help/up.svg",
        "--help/back.svg",
        "notes.txt",
    ]
    assert stray_new_files(new, tracked, NEW_ROOT_ENTRIES) == {
        "--help": ["--help/up.svg", "--help/back.svg"],
        "notes.txt": ["notes.txt"],
    }


def test_checkout_problems_name_each_unportable_path_once() -> None:
    fine = [
        "docs/screenshots/plot-dark.png",
        "packaging/licenses/hdf5plugin/LICENSE",
        "\u00dc/\u00e4.md",
    ]
    assert checkout_problems(fine) == []
    composed, decomposed = "\u00dc", "U\u0308"  # the same name in NFC and in NFD (macOS)
    long_name = "x" * (MAX_PATH_CHARS + 1)
    problems = checkout_problems(
        [
            "a:b/one.txt",
            "a:b/two.txt",
            "docs/aux.md",
            "docs/README.md",
            "docs/readme.md",
            "trailing./x",
            long_name,
            f"{composed}/a.md",
            f"{decomposed}/a.md",
        ]
    )
    assert sorted(problems) == sorted(
        [
            "a:b: a character Windows forbids",
            "docs/aux.md: a reserved Windows device name",
            "trailing.: Windows drops a final dot or space",
            f"{long_name}: {len(long_name)} characters (at most {MAX_PATH_CHARS})",
            "differ only in case: ['docs/README.md', 'docs/readme.md']",
            f"differ only in case: {sorted([composed, decomposed])}",
            f"differ only in case: {sorted([f'{composed}/a.md', f'{decomposed}/a.md'])}",
        ]
    )


def test_leftover_temporaries_need_the_prefix_and_the_age(tmp_path: Path) -> None:
    now = time.time()
    for name, age in (
        ("tinyh5-selftest-old", LEFTOVER_AGE_S + 60),
        (".tinyh5-write-test-old", LEFTOVER_AGE_S + 60),
        ("tinyh5-screenshots-new", 60),
        ("pytest-of-someone", LEFTOVER_AGE_S * 4),
    ):
        folder = tmp_path / name
        folder.mkdir()
        os.utime(folder, (now - age, now - age))
    found = leftover_temporaries([tmp_path, tmp_path / "missing"], now)
    # the path ends before ": untouched" (a Windows path has a ":" after its drive letter)
    assert [line.split(": untouched for ", 1)[0] for line in found] == [
        str(tmp_path / ".tinyh5-write-test-old"),
        str(tmp_path / "tinyh5-selftest-old"),
    ]


def test_mounted_images_count_only_from_temporary_folders(tmp_path: Path) -> None:
    build = tmp_path / "m6build" / "check" / "out"
    build.mkdir(parents=True)
    info = {
        "images": [
            {
                "image-path": str(build / "TinyH5-0.1.0-macos-arm64.dmg"),
                "system-entities": [
                    {"content-hint": "GUID_partition_scheme"},
                    {"mount-point": "/Volumes/TinyH5"},
                ],
            },
            {"image-path": "/Users/someone/Downloads/TinyH5-0.1.0-macos-arm64.dmg"},
            {"no-image-path": True},
            "not a dict",
        ]
    }
    assert mounted_temporary_images(info, [tmp_path / "m6build"]) == [
        f"{build / 'TinyH5-0.1.0-macos-arm64.dmg'} mounted at ['/Volumes/TinyH5']"
    ]
    assert mounted_temporary_images({"images": []}, [tmp_path]) == []
    assert mounted_temporary_images({}, [tmp_path]) == []
