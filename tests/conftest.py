"""Session-wide test setup.

* On macOS every run needs ``MallocLargeCache=0`` (``MallocLargeCache=0 uv run pytest …``):
  ``pytest_configure`` stops a session without it with a usage error. Each decode of a big gzip
  chunk otherwise leaves about the chunk's decoded size in the process footprint for good
  (libmalloc's large-allocation cache: +1,611.8 MB after twelve 128 MiB decodes), and the
  variable is read only when a process starts (M3 contract 3.7, rule 0.24).
* On macOS a pytest process whose QoS is clamped (started by a background launchd job, as CI's
  runner may start it) re-executes itself in ``pytest_configure`` as an interactive process,
  as an app the user opens runs, and the report header names the QoS (``tests/timing.py``):
  clamped, its timers fire up to about 100 ms late.
* ``TINYH5_NO_REEXEC=1`` is set for the whole session (``pytest_configure``; restored by
  ``pytest_unconfigure``), so an in-process ``tinyh5.app.main`` never re-executes the pytest
  runner to set the macOS allocator policy; subprocess tests of the re-exec remove it from their
  environment (``tests/ui/test_app_main.py``'s ``app_env`` drops it unless a test passes it).
* The runtime read-path guard (``tests/guard.py``) is active for the whole suite; set
  ``TINYH5_READ_GUARD=0`` to disable it while debugging. While it is installed,
  ``TINYH5_CHILD_HOOK=tests.guard:install`` is set, so the background worker installs it too
  (the previous value is restored afterwards).
* The ``fixtures`` fixture gives access to the generated fixture files. ``TINYH5_FIXTURES``
  selects the directory (default ``fixtures/``) and ``TINYH5_FIXTURE_PROFILE`` the profile
  (default ``ci``). At the ci profile each fixture is generated on first use with
  ``scripts/make_fixtures.py --only <name>`` (a no-op when the manifest entry is fresh); medium
  and full fixtures take longer than the per-test timeout, so a test that needs one that is
  missing or stale fails with the ``make_fixtures.py --profile`` command to run first.
* Tests marked ``large_fixtures`` run only when ``TINYH5_FIXTURE_PROFILE=full``.
* Qt runs offscreen (``QT_QPA_PLATFORM=offscreen``) unless the variable is already set.
  Offscreen Qt on Windows gets the system fonts (``QT_QPA_FONTDIR`` set to
  ``%WINDIR%\\Fonts`` unless already set), for every test and the child processes.
* Paths of the OS the tests run on: :func:`absolute_path` turns a POSIX example path such as
  ``/data/cache`` into an absolute path there (``C:\\data\\cache`` on Windows);
  :func:`vanishing_folder`, :func:`make_gone` and :func:`bring_back` make a file TinyH5 holds
  open name no file, and then a new one, on every OS (on Windows through a directory junction:
  an open HDF5 file can be neither deleted nor renamed there).
* Logged errors fail tests: every UI callback and Qt override catches and logs its exceptions,
  so a test fails at teardown when a ``tinyh5.*`` logger recorded anything at ``ERROR`` or above
  during it, unless the test is marked ``@pytest.mark.allow_logged_errors``.
* Seeded property tests run :func:`property_trials` trials per case: ``TINYH5_PROPERTY_TRIALS``
  (a positive integer), 100 by default (Milestone 4 rule 36). ``pytest_configure`` refuses any
  other value with a usage error, so a typo never silently runs the default.
* Free disk (M5a rule 61, 13 L-4): :func:`free_disk_bytes` reads the free space of the volume
  that holds a path; :func:`require_free_disk` skips the calling test with the reason when the
  volume lacks the bytes it will write (a data export also needs ``EXPORT_FREE_MARGIN``, 1 GiB,
  beyond its size, or the worker refuses it: M5a rule 53).
* ``names_file`` (session, Milestone 5b 8.3 F2): a :class:`NamesFile`, an HDF5 file under
  pytest's base temp with two old-style groups of 100,000 hard links named by probe PL1's
  generator and a group of 2,000 links whose names have 1,000 characters (about 23 MB, at most
  :data:`NAMES_FILE_MAX_BYTES`). A child process writes it on first use (about 1.5 s); it is
  deleted when the session ends (13 L-4).
"""

from __future__ import annotations

import contextlib
import dataclasses
import importlib.util
import json
import logging
import os
import platform
import shutil
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from h5py import h5t

from tests import guard, timing

# Qt tests run offscreen unless the developer asks for a platform plugin explicitly (CI sets the
# same value); set before anything imports Qt.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
# Offscreen Qt on Windows reads fonts only from QT_QPA_FONTDIR (else PySide6's lib/fonts, which
# PySide6 does not ship): without it a test that measures or paints text sees no glyphs, and
# the first font lookup warns "QFontDatabase: Cannot find font directory" (a Qt warning fails
# the test). It points at the system fonts before any QApplication exists; a developer's own
# setting wins, and child processes inherit it.
if platform.system() == "Windows" and os.environ["QT_QPA_PLATFORM"].startswith("offscreen"):
    os.environ.setdefault(
        "QT_QPA_FONTDIR", str(Path(os.environ.get("WINDIR", "C:\\Windows")) / "Fonts")
    )

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
MAKE_FIXTURES = SCRIPTS_DIR / "make_fixtures.py"
PROFILE_ORDER = ("ci", "medium", "full")
#: Longest on-demand generation of one ci fixture (each takes a few seconds). It stays below
#: pytest-timeout's 300 s (pyproject.toml), so a slow generation fails as itself; on Windows the
#: timeout's thread method would end the whole session.
GENERATE_TIMEOUT_S = 240
#: macOS allocator policy every test process needs (M3 contract 3.7, rule 0.24).
MALLOC_ENV = "MallocLargeCache"
MALLOC_USAGE = "On macOS run the tests as: MallocLargeCache=0 uv run pytest …"
#: Stops ``tinyh5.app.main`` re-executing itself (``services.runtime.REEXEC_GUARD_ENV``).
REEXEC_GUARD_ENV = "TINYH5_NO_REEXEC"
#: ``"module:function"`` the background worker imports and calls when it starts.
CHILD_HOOK_ENV = "TINYH5_CHILD_HOOK"
CHILD_HOOK = "tests.guard:install"
#: Trials per seeded property-test case (Milestone 4 rule 36): about 10 s for the core suite
#: at 100 trials, 27-31 s at 300 [TS1].
PROPERTY_TRIALS_ENV = "TINYH5_PROPERTY_TRIALS"
PROPERTY_TRIALS_DEFAULT = 100

#: Whether ``np.longdouble`` is wider than float64: x87 80-bit extended precision in 16 bytes on
#: x86_64 Linux, float64 on macOS arm64 and Windows. ``scripts/fixturegen/zoo.py`` writes
#: ``/dtypes/longdouble`` only then, so zoo.h5 (generated on the machine that tests it) has one
#: more link, object and dataset there than on macOS.
ZOO_LONGDOUBLE: bool = np.dtype(np.longdouble).itemsize > 8


def _x87_numpy() -> np.dtype[Any] | None:
    """h5py's NumPy type for HDF5's x87 80-bit float padded to 16 bytes (zoo.h5's
    ``/dtypes/float80_raw``), or ``None`` where NumPy cannot hold it."""
    tid = h5t.IEEE_F64LE.copy()
    tid.set_size(16)
    tid.set_precision(80)
    tid.set_fields(79, 64, 15, 0, 64)
    tid.set_ebias(16383)
    tid.set_norm(h5t.NORM_NONE)
    try:
        dtype: np.dtype[Any] = np.dtype(tid.dtype)
    except (TypeError, ValueError):  # h5py: "Insufficient precision in available types ..."
        return None
    return dtype


#: np.longdouble on x86_64 Linux, where the x87 type is then read as it is (no conversion note);
#: ``None`` on macOS arm64 and Windows, where HDF5 converts it to float64 ("80-bit long double
#: shown as float64").
X87_NUMPY: np.dtype[Any] | None = _x87_numpy()


def property_trials() -> int:
    """Trials each seeded property-test case runs: ``TINYH5_PROPERTY_TRIALS`` when it is set
    (a positive integer, surrounding blanks ignored), else :data:`PROPERTY_TRIALS_DEFAULT`.

    Raises :class:`ValueError` for any other value (``pytest_configure`` turns that into a usage
    error before collection). Tests call it, never read the variable themselves."""
    text = os.environ.get(PROPERTY_TRIALS_ENV, "").strip()
    if not text:
        return PROPERTY_TRIALS_DEFAULT
    trials = int(text) if text.isascii() and text.isdigit() else 0
    if trials < 1:
        raise ValueError(
            f"{PROPERTY_TRIALS_ENV} must be a positive integer (trials per property-test case), "
            f"not {text!r}"
        )
    return trials


#: Values the session replaced in ``os.environ`` (``None``: unset), restored at its end.
_saved_environ: dict[str, str | None] = {}


def _set_environ(name: str, value: str, saved: dict[str, str | None]) -> None:
    saved.setdefault(name, os.environ.get(name))
    os.environ[name] = value


def _restore_environ(saved: dict[str, str | None]) -> None:
    for name, value in saved.items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value
    saved.clear()


#: Why a clamped pytest process still runs clamped (:func:`_run_unclamped`), for the header.
_unclamp_failure: list[str] = []


def _run_unclamped(config: pytest.Config) -> None:
    """macOS: replace a pytest process whose QoS is clamped with the same command run as an
    interactive process (``timing.exec_unclamped``), once; the standard streams are given back
    from pytest's capture first. If that fails the run goes on clamped and the header says
    why."""
    if timing.qos_class() not in timing.CLAMPED_QOS or os.environ.get(timing.UNCLAMPED_FROM_ENV):
        return
    capture = config.pluginmanager.getplugin("capturemanager")
    if capture is not None:
        capture.stop_global_capturing()
    sys.stdout.flush()
    sys.stderr.flush()
    try:
        timing.exec_unclamped([sys.executable, *sys.orig_argv[1:]])
    except OSError as exc:
        _unclamp_failure.append(f"re-executing it failed: {exc}")
        if capture is not None:
            capture.start_global_capturing()


def pytest_report_header(config: pytest.Config) -> list[str]:
    if platform.system() != "Darwin":
        return []
    return [f"macOS QoS: {'; '.join([timing.qos_note(), *_unclamp_failure])}"]


def pytest_configure(config: pytest.Config) -> None:
    if sys.platform == "darwin" and os.environ.get(MALLOC_ENV) != "0":
        raise pytest.UsageError(MALLOC_USAGE)
    _run_unclamped(config)
    try:
        property_trials()
    except ValueError as exc:
        raise pytest.UsageError(str(exc)) from None
    _set_environ(REEXEC_GUARD_ENV, "1", _saved_environ)


def pytest_unconfigure(config: pytest.Config) -> None:
    _restore_environ(_saved_environ)


@pytest.fixture(autouse=True, scope="session")
def _read_path_guard() -> Iterator[None]:
    if os.environ.get("TINYH5_READ_GUARD", "1") == "0":
        yield
        return
    guard.install()
    saved: dict[str, str | None] = {}
    _set_environ(CHILD_HOOK_ENV, CHILD_HOOK, saved)
    try:
        yield
    finally:
        _restore_environ(saved)
        guard.uninstall()


@pytest.fixture(autouse=True, scope="session")
def _collect_before_io_threads() -> Iterator[None]:
    """Rule [C3] in the test process: no QObject may be destroyed on a foreign thread.

    Tests build and drop services (``BrowseService``, ``GridService``, ``TaskRegistry``,
    ``WorkerClient``, ``BudgetBridge``) and settings whose wrappers sit in reference cycles
    after teardown; the app never drops them. The cyclic GC then destroys them on whichever
    thread collects next, often a later test's I/O thread (allocation-heavy grid jobs; M2's
    idle ``gc.collect()`` there [G4]). A destructor that needs the GIL while it holds a Qt
    signal-slot mutex deadlocked there with a UI thread that held the GIL and waited for that
    mutex (wave-3b gate: ``test_r10_many_chunks`` hung in a strict run). So before a
    thread-mode ``IoService`` starts its thread on the main thread, the garbage of earlier tests
    is collected here, on the UI thread (about 18 ms per such test)."""
    import gc
    import threading

    from tinyh5.services import io_service

    real_init = io_service.IoService.__init__

    def init(self: io_service.IoService, *args: Any, **kwargs: Any) -> None:
        if (
            kwargs.get("mode", "thread") == "thread"
            and threading.current_thread() is threading.main_thread()
        ):
            gc.collect()
        real_init(self, *args, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(io_service.IoService, "__init__", init)
        yield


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


# ---------------------------------------------------------------------------------------------
# free disk (M5a rule 61, 13 L-4)
# ---------------------------------------------------------------------------------------------
def free_disk_bytes(path: Path | str) -> int:
    """Free bytes on the volume holding ``path`` (its nearest existing ancestor, so a folder a
    test is about to create can be named)."""
    folder = Path(path).absolute()
    while not folder.exists() and folder.parent != folder:
        folder = folder.parent
    return int(shutil.disk_usage(folder).free)


def require_free_disk(path: Path | str, nbytes: int, *, what: str, export: bool = False) -> int:
    """Skip the calling test, naming ``what`` and both sizes, unless the volume holding
    ``path`` has at least ``nbytes`` free (M5a rule 61: every test writing more than 100 MB
    checks first); returns the free bytes. ``export``:
    ``nbytes`` are a data export's, which also needs ``EXPORT_FREE_MARGIN`` (1 GiB) free beyond
    its size, or the worker refuses it before writing (M5a rule 53)."""
    need = max(0, int(nbytes))
    if export:
        from tinyh5.services.export_types import EXPORT_FREE_MARGIN

        need += int(EXPORT_FREE_MARGIN)
    free = free_disk_bytes(path)
    if free < need:
        pytest.skip(
            f"{what} needs {need / 2**30:.2f} GiB free on the volume of {path}; it has "
            f"{free / 2**30:.2f} GiB"
        )
    return free


# ---------------------------------------------------------------------------------------------
# paths of the OS the tests run on
# ---------------------------------------------------------------------------------------------
def absolute_path(posix: str) -> str:
    r"""``posix``, an absolute POSIX example path such as ``/data/cache``, as an absolute path
    of the OS the tests run on: itself on macOS and Linux; on Windows on drive ``C:`` with
    backslashes (``C:\data\cache``), as ``/data/cache`` names a folder of the current drive there
    and ``preferences.is_absolute_path`` wants a drive or a UNC share. Text only."""
    if platform.system() != "Windows":
        return posix
    return "C:" + posix.replace("/", "\\")


def _junction(link: Path, target: Path) -> None:
    """A directory junction ``link`` leading to the folder ``target`` (Windows only; unlike a
    symbolic link it needs no privilege)."""
    if sys.platform == "win32":
        import _winapi

        _winapi.CreateJunction(str(target), str(link))
    else:
        raise OSError("directory junctions exist on Windows only")


def _next_target(folder: Path) -> Path:
    """A new folder beside ``folder`` for :func:`_junction` to lead to: ``<name> 1``, ``2``…"""
    number = 1
    while (target := folder.with_name(f"{folder.name} {number}")).exists():
        number += 1
    target.mkdir()
    return target


def vanishing_folder(tmp_path: Path, name: str = "data") -> Path:
    """A new folder ``tmp_path / name`` for a file a test makes name no file while TinyH5 holds
    it open (:func:`make_gone`). A plain folder on macOS and Linux. On Windows a directory
    junction to a folder beside it: HDF5 opens a file there without ``FILE_SHARE_DELETE``, so an
    open file can be neither deleted nor renamed (WinError 32), but the junction on its path can
    be removed, and then the path names no file, as after a deletion (``FileHandle.alive``: the
    path no longer leads to the file that was opened)."""
    folder = tmp_path / name
    if sys.platform == "win32":
        _junction(folder, _next_target(folder))
    else:
        folder.mkdir()
    return folder


def make_gone(path: Path) -> None:
    """Make ``path``, a file TinyH5 holds open in a :func:`vanishing_folder`, name no file:
    deleted on macOS and Linux. On Windows deleting it fails while it is open (asserted), so the
    folder's junction is removed instead: the file stays, still open, in the junction's
    target."""
    if sys.platform == "win32":
        with pytest.raises(PermissionError):  # WinError 32: no delete access is shared
            path.unlink()
        os.rmdir(path.parent)  # the junction only
    else:
        path.unlink()


def bring_back(path: Path, source: Path) -> None:
    """After :func:`make_gone`, a new file at ``path`` again: a copy of ``source``, another file
    than the one TinyH5 opened (as a user's copying the file back makes). Copied in place on
    macOS and Linux; on Windows into a new folder that a new junction in the old one's place
    leads to."""
    if sys.platform == "win32":
        target = _next_target(path.parent)
        shutil.copyfile(source, target / path.name)
        _junction(path.parent, target)
    else:
        shutil.copyfile(source, path)


# ---------------------------------------------------------------------------------------------
# Milestone 5b 8.3 F2: 200,000 names the tree loads, and 2,000 names of 1,000 characters
# ---------------------------------------------------------------------------------------------
#: The two big groups (old-style: ``libver`` earliest, as wide_group.h5), each with this many
#: hard links to ``/d``: exactly one tree window each (``NODE_ROW_CAP``), so the tree holds all.
NAMES_GROUPS: tuple[str, ...] = ("/g1", "/g2")
NAMES_GROUP_LINKS = 100_000
#: The group of long names ("long-name-" repeated to 1,000 characters, numbered at the end).
NAMES_LONG_GROUP = "/long"
NAMES_LONG_LINKS = 2_000
NAMES_LONG_CHARS = 1_000
#: The file's size limit (13 L-4; about 23 MB is written).
NAMES_FILE_MAX_BYTES = 32 * 2**20
#: Longest write of the file (about 1.5 s here).
NAMES_WRITE_TIMEOUT_S = 240

#: The child that writes the names file (``python -c``, the repository as its working
#: directory so that ``tests.services.palette_names`` imports): PL1's generator, each repeated
#: name made unique by its index (as the palette's cross tests do).
_MAKE_NAMES = """
import sys

import h5py
import numpy as np

from tests.services.palette_names import realistic_names

path, per_group, groups = sys.argv[1], int(sys.argv[2]), sys.argv[3].split(",")
long_group, long_links, long_chars = sys.argv[4], int(sys.argv[5]), int(sys.argv[6])
names = realistic_names(per_group * len(groups))
seen = set()
unique = []
for i, name in enumerate(names):
    k = 0
    while name in seen:
        name = f"{names[i]}_{i}" + (f"_{k}" if k else "")
        k += 1
    seen.add(name)
    unique.append(name)
if len(set(unique)) != len(unique):
    raise SystemExit("the names are not unique")
unit = "long-name-" * (long_chars // 10 + 1)
longs = [unit[: long_chars - 4] + f"{i:04d}" for i in range(long_links)]
with h5py.File(path, "w", libver="earliest") as f:
    f.create_dataset("d", data=np.zeros(1, np.int8))
    chunks = [unique[k * per_group : (k + 1) * per_group] for k in range(len(groups))]
    for group, chunk in [*zip(groups, chunks), (long_group, longs)]:
        gid = f.create_group(group).id
        for name in chunk:
            gid.links.create_hard(name.encode("utf-8"), f.id, b"/d")
"""


@dataclasses.dataclass(frozen=True)
class NamesFile:
    """F2's file (see the module notes): its path and what it holds."""

    path: Path
    groups: tuple[str, ...]
    group_links: int
    long_group: str
    long_links: int
    long_chars: int
    nbytes: int

    @property
    def names(self) -> int:
        """Links under the three groups (the root's own links not counted)."""
        return len(self.groups) * self.group_links + self.long_links


@pytest.fixture(scope="session")
def names_file(tmp_path_factory: pytest.TempPathFactory) -> Iterator[NamesFile]:
    """F2's 200,000-name file (module notes), written once per session under pytest's base
    temp and deleted at the session's end."""
    folder = tmp_path_factory.mktemp("names_200k")
    require_free_disk(folder, NAMES_FILE_MAX_BYTES, what="the 200,000-name file")
    path = folder / "names_200k.h5"
    command = [
        sys.executable,
        "-c",
        _MAKE_NAMES,
        str(path),
        str(NAMES_GROUP_LINKS),
        ",".join(g.lstrip("/") for g in NAMES_GROUPS),
        NAMES_LONG_GROUP.lstrip("/"),
        str(NAMES_LONG_LINKS),
        str(NAMES_LONG_CHARS),
    ]
    try:
        proc = subprocess.run(
            command,
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=NAMES_WRITE_TIMEOUT_S,
            check=False,
        )
        if proc.returncode != 0:
            pytest.fail(
                f"writing the 200,000-name file failed (exit {proc.returncode}):\n"
                f"{proc.stdout[-4000:]}\n{proc.stderr[-4000:]}"
            )
        nbytes = path.stat().st_size
        if nbytes > NAMES_FILE_MAX_BYTES:
            pytest.fail(
                f"the 200,000-name file has {nbytes:,} bytes; at most "
                f"{NAMES_FILE_MAX_BYTES:,} are allowed (13 L-4)"
            )
        yield NamesFile(
            path,
            NAMES_GROUPS,
            NAMES_GROUP_LINKS,
            NAMES_LONG_GROUP,
            NAMES_LONG_LINKS,
            NAMES_LONG_CHARS,
            nbytes,
        )
    finally:
        path.unlink(missing_ok=True)
        with contextlib.suppress(OSError):
            folder.rmdir()
