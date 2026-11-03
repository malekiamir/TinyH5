"""Session-wide test setup.

* The runtime read-path guard (``tests/guard.py``) is active for the whole suite; set
  ``TINYH5_READ_GUARD=0`` to disable it while debugging.
* The ``fixtures`` fixture gives access to the generated fixture files. ``TINYH5_FIXTURES``
  selects the directory (default ``fixtures/``) and ``TINYH5_FIXTURE_PROFILE`` the profile
  (default ``ci``). At the ci profile each fixture is generated on first use with
  ``scripts/make_fixtures.py --only <name>`` (a no-op when the manifest entry is fresh); medium
  and full fixtures take longer than the per-test timeout, so a test that needs one that is
  missing or stale fails with the ``make_fixtures.py --profile`` command to run first.
* Tests marked ``large_fixtures`` run only when ``TINYH5_FIXTURE_PROFILE=full``.
* Qt runs offscreen (``QT_QPA_PLATFORM=offscreen``) unless the variable is already set.
* Logged errors fail tests: every UI callback and Qt override catches and logs its exceptions,
  so a test fails at teardown when a ``tinyh5.*`` logger recorded anything at ``ERROR`` or above
  during it, unless the test is marked ``@pytest.mark.allow_logged_errors``.
"""

from __future__ import annotations

import contextlib
import dataclasses
import importlib.util
import json
import logging
import os
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from tests import guard

# Qt tests run offscreen unless the developer asks for a platform plugin explicitly (CI sets the
# same value); set before anything imports Qt.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
MAKE_FIXTURES = SCRIPTS_DIR / "make_fixtures.py"
PROFILE_ORDER = ("ci", "medium", "full")
#: Longest on-demand generation of one ci fixture (each takes a few seconds). It stays below
#: pytest-timeout's 300 s (pyproject.toml), so a slow generation fails as itself; on Windows the
#: timeout's thread method would end the whole session.
GENERATE_TIMEOUT_S = 240


@pytest.fixture(autouse=True, scope="session")
def _read_path_guard() -> Iterator[None]:
    if os.environ.get("TINYH5_READ_GUARD", "1") == "0":
        yield
        return
    guard.install()
    try:
        yield
    finally:
        guard.uninstall()


class _ErrorRecords(logging.Handler):
    """Collects ``ERROR`` and worse records (thread-safe: ``Handler.handle`` takes a lock)."""

    def __init__(self) -> None:
        super().__init__(level=logging.ERROR)
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


def _describe_record(record: logging.LogRecord) -> str:
    try:
        message = record.getMessage()
    except Exception as exc:  # a broken format string must still be reported
        message = f"{record.msg!r} (unformattable: {exc!r})"
    text = f"{record.levelname} {record.name} [{record.threadName}]: {message}"
    if record.exc_info and record.exc_info[1] is not None:
        text += "\n" + "".join(logging.Formatter().formatException(record.exc_info))
    elif record.exc_text:
        text += "\n" + record.exc_text
    return text


@pytest.fixture(autouse=True)
def _fail_on_logged_errors(request: pytest.FixtureRequest) -> Iterator[None]:
    """Fail the test if a ``tinyh5.*`` logger recorded ``ERROR`` or worse while it ran."""
    handler = _ErrorRecords()
    logger = logging.getLogger("tinyh5")
    logger.addHandler(handler)
    try:
        yield
    finally:
        logger.removeHandler(handler)
    if handler.records and request.node.get_closest_marker("allow_logged_errors") is None:
        details = "\n\n".join(_describe_record(r) for r in handler.records[:20])
        more = len(handler.records) - 20
        if more > 0:
            details += f"\n\n... and {more} more"
        pytest.fail(
            f"{len(handler.records)} ERROR record(s) were logged by tinyh5 loggers (mark the "
            f"test allow_logged_errors if this is deliberate):\n\n{details}",
            pytrace=False,
        )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if os.environ.get("TINYH5_FIXTURE_PROFILE", "ci") == "full":
        return
    skip_large = pytest.mark.skip(reason="needs TINYH5_FIXTURE_PROFILE=full fixtures")
    for item in items:
        if "large_fixtures" in item.keywords:
            item.add_marker(skip_large)


def _load_fixturegen_common() -> Any:
    """Load ``scripts/fixturegen/common.py`` (None if it does not exist)."""
    common = SCRIPTS_DIR / "fixturegen" / "common.py"
    if not common.exists():
        return None
    spec = importlib.util.spec_from_file_location("_tinyh5_fixturegen_common", common)
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    # dataclasses look string annotations up in sys.modules[cls.__module__] (common.py uses
    # ``from __future__ import annotations``), so the module must be registered first.
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(spec.name, None)
        raise
    return module


@contextlib.contextmanager
def _file_lock(path: Path) -> Iterator[None]:
    """Cross-process exclusive lock so concurrent test runs never generate the same fixture."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as fh:
        if sys.platform == "win32":
            import msvcrt
            import time

            fh.seek(0)
            while True:
                try:
                    msvcrt.locking(fh.fileno(), msvcrt.LK_LOCK, 1)
                    break
                except OSError:
                    time.sleep(0.1)
            try:
                yield
            finally:
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


class FixtureStore:
    """Generated fixture files and their manifest entries, generated on first use."""

    def __init__(self, root: Path, profile: str) -> None:
        self.root = root
        self.profile = profile
        self._ensured: set[str] = set()
        common = _load_fixturegen_common()
        self._hash: str | None = str(common.generator_hash()) if common is not None else None
        # Default params per profile, as the CLI records them: an entry generated with size
        # overrides (--rows, --children, ...) is not a valid stand-in for a profile.
        self._default_params: dict[str, dict[str, Any]] = (
            {
                name: {**dataclasses.asdict(prof), "seed": common.DEFAULT_SEED}
                for name, prof in common.PROFILES.items()
            }
            if common is not None
            else {}
        )

    def manifest(self) -> dict[str, Any]:
        path = self.root / "manifest.json"
        if not path.exists():
            return {"fixtures": {}}
        data: dict[str, Any] = json.loads(path.read_text("utf-8"))
        data.setdefault("fixtures", {})
        return data

    def _stale_reason(self, name: str) -> str | None:
        """Why the manifest entry of ``name`` cannot be used (``None``: it is fresh)."""
        entry = self.manifest()["fixtures"].get(name)
        if entry is None:
            return "not generated yet"
        if entry.get("generator_hash") != self._hash:
            return "made by other generator code or library versions"
        profile = entry.get("profile", "ci")
        if profile not in PROFILE_ORDER:
            return f"unknown profile {profile!r}"
        if PROFILE_ORDER.index(profile) < PROFILE_ORDER.index(self.profile):
            return f"generated at the {profile} profile"
        if entry.get("params") != self._default_params.get(profile):
            return "generated with size overrides"
        for filename in entry.get("files", []):
            if not (self.root / filename).exists():
                return f"{filename} is missing"
        return None

    def _fresh(self, name: str) -> bool:
        return self._stale_reason(name) is None

    def _ensure(self, name: str) -> None:
        if name in self._ensured:
            return
        reason = self._stale_reason(name)
        if reason is None:
            self._ensured.add(name)
            return
        if self.profile != "ci":
            pytest.fail(
                f"fixture {name!r} in {self.root} is not usable at the {self.profile} profile "
                f"({reason}). Only ci fixtures are generated on demand; run `uv run python "
                f"scripts/make_fixtures.py --profile {self.profile} --out {self.root}` first."
            )
        if not MAKE_FIXTURES.exists():
            pytest.skip("scripts/make_fixtures.py is not available yet")
        with _file_lock(self.root / ".generate.lock"):
            if not self._fresh(name):
                command = [
                    sys.executable,
                    str(MAKE_FIXTURES),
                    "--profile",
                    self.profile,
                    "--only",
                    name,
                    "--out",
                    str(self.root),
                ]
                try:
                    proc = subprocess.run(
                        command,
                        capture_output=True,
                        text=True,
                        timeout=GENERATE_TIMEOUT_S,
                        check=False,
                    )
                except subprocess.TimeoutExpired:
                    pytest.fail(
                        f"generating fixture {name!r} took more than {GENERATE_TIMEOUT_S} s"
                    )
                if proc.returncode != 0:
                    pytest.fail(
                        f"generating fixture {name!r} failed (exit {proc.returncode}):\n"
                        f"{proc.stdout[-4000:]}\n{proc.stderr[-4000:]}"
                    )
        self._ensured.add(name)

    def entry(self, name: str) -> dict[str, Any]:
        """The manifest entry for ``name`` (generating the fixture first if needed)."""
        self._ensure(name)
        entry = self.manifest()["fixtures"].get(name)
        if entry is None:
            pytest.skip(f"fixture {name!r} was not generated")
        result: dict[str, Any] = entry
        return result

    def info(self, name: str) -> dict[str, Any]:
        info: dict[str, Any] = self.entry(name)["info"]
        return info

    def skipped(self, name: str) -> dict[str, str]:
        skipped: dict[str, str] = self.entry(name).get("skipped", {})
        return skipped

    def path(self, name: str, filename: str) -> Path:
        """Path of ``filename`` produced by fixture ``name``; skips if it was not produced."""
        entry = self.entry(name)
        if filename not in entry.get("files", []):
            pytest.skip(f"fixture {name!r} did not produce {filename!r}")
        return self.root / filename


@pytest.fixture(scope="session")
def fixtures() -> FixtureStore:
    root = Path(os.environ.get("TINYH5_FIXTURES", str(REPO_ROOT / "fixtures")))
    root.mkdir(parents=True, exist_ok=True)
    profile = os.environ.get("TINYH5_FIXTURE_PROFILE", "ci")
    if profile not in PROFILE_ORDER:
        raise pytest.UsageError(f"TINYH5_FIXTURE_PROFILE must be one of {PROFILE_ORDER}")
    return FixtureStore(root, profile)
