"""One version source (Milestone 6 contract 4.1, rule 79, 8.2 "test_version.py").

``tinyh5.__version__`` is the version of ``pyproject.toml`` (through the installed metadata);
``from tinyh5 import __version__`` works; no ``__version__ =`` assignment and no literal equal to
the version exists under ``tinyh5/``, ``scripts/`` or ``packaging/``; the fallback chain
(metadata missing -> ``pyproject.toml`` -> ``"0+unknown"``); importing ``tinyh5`` does not
import ``importlib.metadata`` (the spawned worker imports the package).

The test reads ``pyproject.toml`` itself (``ship.meta.project_version`` is another wave-1
agent's module, rule 91; gate 1 (f) compares the two).
"""

from __future__ import annotations

import ast
import importlib.metadata
import json
import os
import re
import subprocess
import sys
import tomllib
from collections.abc import Iterator
from pathlib import Path

import pytest

import tinyh5

REPO = Path(__file__).resolve().parents[1]
#: Where no TinyH5 version literal may appear (rule 79).
SCANNED = ("tinyh5", "scripts", "packaging")
#: Third-party licence texts: other projects' versions, never TinyH5's (W1-D's committed texts).
THIRD_PARTY = ("packaging/licenses",)
#: Text files larger than this are generated data, not sources (none exists today).
MAX_TEXT_BYTES = 2_000_000


def project_version() -> str:
    """``[project] version`` of the repository's ``pyproject.toml``."""
    data = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
    version = data["project"]["version"]
    assert isinstance(version, str)
    return version


@pytest.fixture
def fresh_version() -> Iterator[None]:
    """Clear the cached version before and after the test (lookups are monkeypatched)."""
    tinyh5._version.cache_clear()
    yield
    tinyh5._version.cache_clear()


def test_version_is_the_pyproject_version() -> None:
    assert tinyh5.__version__ == project_version()
    assert tinyh5.__version__ == importlib.metadata.version("tinyh5")


def test_from_import_works() -> None:
    from tinyh5 import __version__

    assert __version__ == project_version()
    namespace: dict[str, object] = {}
    exec("from tinyh5 import __version__ as v", namespace)  # noqa: S102  (the import form itself)
    assert namespace["v"] == project_version()


def test_other_attributes_still_raise() -> None:
    with pytest.raises(AttributeError, match=r"module 'tinyh5' has no attribute 'version'"):
        _ = tinyh5.version
    assert not hasattr(tinyh5, "__wrapped__")
    assert getattr(tinyh5, "__version__", None) == project_version()
    # a submodule still imports by name (from-import falls back to the import system)
    from tinyh5 import services

    assert services.__name__ == "tinyh5.services"


def _text_files() -> Iterator[tuple[str, str]]:
    """``(relative path, text)`` of every UTF-8 text file under :data:`SCANNED` (binary files,
    caches and the third-party licence texts skipped)."""
    for top in SCANNED:
        base = REPO / top
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*")):
            relpath = path.relative_to(REPO).as_posix()
            if not path.is_file() or "__pycache__" in path.parts:
                continue
            if any(relpath.startswith(prefix + "/") for prefix in THIRD_PARTY):
                continue
            if path.stat().st_size > MAX_TEXT_BYTES:
                continue
            try:
                text = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:  # PNG, ICNS, ICO, HDF5 sample, ...
                continue
            yield relpath, text


def test_no_other_version_literal_exists() -> None:
    """Rule 79: no ``__version__ =`` assignment and no ``"<major>.<minor>.<patch>"`` literal
    equal to the version anywhere under ``tinyh5/``, ``scripts/`` or ``packaging/`` (a token, so
    ``10.1.0`` or ``0.1.0.1`` are other numbers)."""
    version = project_version()
    token = re.compile(rf"(?<![\w.]){re.escape(version)}(?![\w]|\.\d)")
    assignments: list[str] = []
    literals: list[str] = []
    scanned = 0
    for relpath, text in _text_files():
        scanned += 1
        if relpath.endswith(".py"):
            tree = ast.parse(text, filename=relpath)
            for node in ast.walk(tree):
                targets: list[ast.expr]
                if isinstance(node, ast.Assign):
                    targets = list(node.targets)
                elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
                    targets = [node.target]
                else:
                    continue
                assignments.extend(
                    f"{relpath}:{node.lineno}"
                    for target in targets
                    if isinstance(target, ast.Name) and target.id == "__version__"
                )
        for number, line in enumerate(text.splitlines(), start=1):
            if token.search(line):
                literals.append(f"{relpath}:{number}: {line.strip()}")
    assert scanned > 50  # the scan saw the package and the scripts
    assert assignments == []
    assert literals == [], "version literals:\n" + "\n".join(literals)


def test_the_literal_scan_finds_a_planted_version() -> None:
    """The token pattern of the scan above finds the version as a string and ignores longer
    numbers around it."""
    version = project_version()
    token = re.compile(rf"(?<![\w.]){re.escape(version)}(?![\w]|\.\d)")
    assert token.search(f'VERSION = "{version}"')
    assert token.search(f"AppVersion={version}")
    assert token.search(f"TinyH5 {version}.")  # a sentence's full stop
    assert not token.search(f"1{version}")
    assert not token.search(f"{version}1")
    assert not token.search(f"{version}.1")
    assert not token.search(f"v{version}")  # a tag name is another word


def test_fallback_to_pyproject_when_the_metadata_is_missing(
    monkeypatch: pytest.MonkeyPatch, fresh_version: None
) -> None:
    def missing(name: str) -> str:
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(importlib.metadata, "version", missing)
    assert tinyh5.__version__ == project_version()
    assert tinyh5._pyproject_file() == REPO / "pyproject.toml"


@pytest.mark.parametrize(
    "content",
    [
        None,  # no pyproject.toml next to the package (a frozen app, an installed wheel)
        '[project]\nname = "other"\nversion = "9.9.9"\n',  # another project's file
        '[project]\nname = "tinyh5"\n',  # no version
        '[project]\nname = "tinyh5"\nversion = 3\n',  # not a string
        "[project\nname = ",  # not TOML
        '[tool.x]\nname = "tinyh5"\n',  # no [project] table
    ],
    ids=["missing", "other-project", "no-version", "not-a-string", "broken", "no-project"],
)
def test_fallback_to_unknown(
    monkeypatch: pytest.MonkeyPatch, fresh_version: None, tmp_path: Path, content: str | None
) -> None:
    def missing(name: str) -> str:
        raise importlib.metadata.PackageNotFoundError(name)

    pyproject = tmp_path / "pyproject.toml"
    if content is not None:
        pyproject.write_text(content, encoding="utf-8")
    monkeypatch.setattr(importlib.metadata, "version", missing)
    monkeypatch.setattr(tinyh5, "_pyproject_file", lambda: pyproject)
    assert tinyh5.__version__ == "0+unknown"


def test_pyproject_fallback_reads_a_named_file(
    monkeypatch: pytest.MonkeyPatch, fresh_version: None, tmp_path: Path
) -> None:
    def missing(name: str) -> str:
        raise importlib.metadata.PackageNotFoundError(name)

    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text('[project]\nname = "tinyh5"\nversion = "1.2.3rc1"\n', encoding="utf-8")
    monkeypatch.setattr(importlib.metadata, "version", missing)
    monkeypatch.setattr(tinyh5, "_pyproject_file", lambda: pyproject)
    assert tinyh5.__version__ == "1.2.3rc1"


def test_metadata_wins_and_is_cached(
    monkeypatch: pytest.MonkeyPatch, fresh_version: None, tmp_path: Path
) -> None:
    calls: list[str] = []

    def installed(name: str) -> str:
        calls.append(name)
        return "7.8.9"

    monkeypatch.setattr(importlib.metadata, "version", installed)
    monkeypatch.setattr(tinyh5, "_pyproject_file", lambda: tmp_path / "missing.toml")
    assert tinyh5.__version__ == "7.8.9"
    assert tinyh5.__version__ == "7.8.9"
    assert calls == ["tinyh5"]


def test_importing_tinyh5_does_not_import_importlib_metadata() -> None:
    """4.1: the worker imports ``tinyh5`` and must not pay for ``importlib.metadata``; the
    version is read on first use."""
    code = (
        "import json, sys\n"
        "import tinyh5\n"
        "before = 'importlib.metadata' in sys.modules\n"
        "version = tinyh5.__version__\n"
        "print(json.dumps([before, 'importlib.metadata' in sys.modules, version]))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-I", "-c", code],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
        check=False,
        cwd=REPO,
        env={**os.environ, "PYTHONUTF8": "1"},
    )
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout) == [False, True, project_version()]
