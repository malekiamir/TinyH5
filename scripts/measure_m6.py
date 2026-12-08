"""Measure the shipped TinyH5 (Milestone 6) and write the summary block at the very top of
``docs/PERFORMANCE.md`` (contract 4.7, 4.11).

    MallocLargeCache=0 uv run python scripts/measure_m6.py --bundle WORK/dist/TinyH5.app \\
        --artifact OUT/TinyH5-<version>-macos-arm64.dmg --results DIR    # every default part
    MallocLargeCache=0 uv run python scripts/measure_m6.py --only targets --no-write
    MallocLargeCache=0 uv run python scripts/measure_m6.py --render-only --results DIR \\
        --ci-reports DOWNLOADED                                           # after CI (12 #6)

Parts, each in a process of its own (``--part NAME``, internal), with the swap in use and the
1-minute load average read before and after it (a part is flagged noisy when swap moved by more
than 100 MB or the load exceeded 4, as in Milestones 3-5b):

* ``bundle``: the sizes of a built bundle and its installer through ``ship.bundlecheck.check``,
  the check CI runs: total bytes, files, binaries per architecture, the platform floor, the 15
  largest components, and ``ship.rules.SIZE_LIMITS``. The bundle is ``--bundle``
  (``TinyH5.app``, or the ``TinyH5`` one-folder); without it a macOS disk image given as
  ``--artifact`` is mounted read-only and its app is measured. The target follows from the bundle
  (the main executable's Mach-O architecture on macOS).
* ``startup``: ``--runs`` runs (7) of each of three launches on ``zoo.h5 /dtypes``, offscreen with
  ``TINYH5_TEST_QUIT_AFTER_MS=0`` (the app quits once the file is shown and the worker answered),
  interleaved round by round after one first launch of each that is reported apart: **source**
  (``python -m tinyh5`` with ``MallocLargeCache=0``); **frozen, terminal launch**
  (``MallocLargeCache`` unset: includes the one re-exec, as a command-line start does);
  **frozen, policy preset** (``MallocLargeCache=0``: no re-exec, as a Finder, Dock or
  file-association launch with ``LSEnvironment``). Each run: process start (the wall clock just
  before the process is started) to the log's ``event loop running`` and ``background worker
  ready`` lines, and the wall time to its exit; each launch has its own application folder in the
  work folder. Then ``--runs`` frozen self-tests (``--self-test zoo.h5 /filters/zstd``, started
  as CI and the local acceptance start them: a terminal launch), each checked with
  ``ship.smoke.check_report`` and timed per phase. The frozen launches need the bundle.
* ``targets``: no measuring: the PROMPT 7 rows (:data:`TARGET_ROWS`, plus
  :data:`OPTIONAL_TARGET_ROWS` when present) of the generated target tables of the Milestone
  1-5b sections of ``--doc``, quoted with their own Result cells; a selected row that is missing
  is an error.

``--ci-reports DIR`` adds CI's targets from the ``bundle-*.json`` and ``selftest-*.json`` files
under DIR (the downloaded installer artifacts, any depth) and keeps them in ``--results`` as
``ci.json``, so a later ``--render-only`` keeps them. ``--render-only`` measures nothing: it
rewrites the block from the JSON in ``--results`` (byte-identical for the same results).
``--reuse`` keeps the saved JSON of the parts not run now.

The block lies between this script's two marker comments at the very top of the file (inserted
there when the markers are missing); everything else in the file, the hand-written *Milestones
1-5 in brief* after the end marker included, is kept. ``measure_m1.py`` keeps everything above
its own title, so the block survives its runs. This script never imports ``tinyh5`` or Qt: the
app runs in its own processes. The block names files, never folders: error texts pass through
:func:`scrub`, so no home-folder path or user name reaches the docs.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import importlib.metadata
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Final

from measure_m2 import (
    cpu_name,
    fmt_ms,
    fmt_range,
    load_text,
    os_name,
    rss_peak,
    run_text,
    storage_kind,
    swap_used_mb,
)
from measure_m3 import PartData, cell, run_child
from ship import bundlecheck, meta, rules
from ship import smoke as ship_smoke
from ship.binfloor import macho_slices

REPO_ROOT: Final = Path(__file__).resolve().parents[1]
DEFAULT_DOC: Final = REPO_ROOT / "docs" / "PERFORMANCE.md"
DEFAULT_FIXTURES: Final = REPO_ROOT / "fixtures"
BEGIN_MARK: Final = (
    "<!-- measure_m6.py: begin (generated; edits between the markers are overwritten) -->"
)
END_MARK: Final = "<!-- measure_m6.py: end -->"
#: The block's title is this prefix, the release and ``)``.
TITLE_PREFIX: Final = "# TinyH5 performance summary (release "
#: The block's three sections (contract 4.11), in this order.
SECTION_TARGETS: Final = "## PROMPT 7 targets"
SECTION_SHIPPED: Final = "## The shipped application"
SECTION_METHOD: Final = "## How these numbers were taken"
#: ``measure_m1.py``'s title and hand-written tail: the first generated section of the file.
M1_TITLE: Final = "# TinyH5 performance (Milestone 1: core layer)"
M1_NOTES_HEADING: Final = "## Notes"
#: The hand-written section that follows the end marker (written by hand, never by this script).
BRIEF_HEADING: Final = "## Milestones 1-5 in brief"
PARTS: Final = ("bundle", "startup", "targets")
PART_TIMEOUT_S: Final = 3_600.0
#: One start-up launch, and one self-test (``ship.macos.SMOKE_TIMEOUT_S``).
LAUNCH_TIMEOUT_S: Final = 120.0
SELFTEST_TIMEOUT_S: Final = 240.0
#: How long the processes of a launch's group (worker, resource tracker) may outlive it.
LEFTOVER_GRACE_S: Final = 10.0
#: First launches of each kind before the timed runs (reported apart, not in the medians).
WARMUPS: Final = 1
STARTUP_FILE: Final = "zoo.h5"
STARTUP_OBJECT: Final = "/dtypes"
SELFTEST_OBJECT: Final = "/filters/zstd"
#: The three start-up launches (contract 4.11) and their report labels.
LAUNCHES: Final = ("source", "terminal", "preset")
LAUNCH_LABELS: Final[Mapping[str, str]] = {
    "source": "**source** (`python -m tinyh5` with `MallocLargeCache=0`, as tests run it)",
    "terminal": (
        "**frozen, terminal launch** (`MallocLargeCache` unset: includes the one re-exec, as a "
        "command-line start does)"
    ),
    "preset": (
        "**frozen, policy preset** (`MallocLargeCache=0`: no re-exec, as a Finder, Dock or "
        "file-association launch with `LSEnvironment`)"
    ),
}
#: ``tinyh5.selftest.PHASE_LIMITS_S`` and ``SELFTEST_TIMEOUT_S`` (copied: this script imports
#: nothing of ``tinyh5``; a test compares them).
SELFTEST_PHASE_LIMITS_S: Final[Mapping[str, float]] = {
    "open": 15.0,
    "read": 15.0,
    "worker": 30.0,
    "worker_read": 15.0,
    "plot": 30.0,
    "imports": 30.0,
    "shutdown": 10.0,
}
SELFTEST_TOTAL_LIMIT_S: Final = 180.0
#: Contract 8.5: each self-test from the bundle exits 0 within this.
SELFTEST_ACCEPT_S: Final = 60.0
MiB: Final = 2**20

# ---------------------------------------------------------------------------------------------
# the PROMPT 7 targets (contract 4.11)
# ---------------------------------------------------------------------------------------------
PROMPT_OPEN: Final = "Open any file and show the root: < 1 s"
PROMPT_EXPAND: Final = "Expand a 2M-child group (first page): < 300 ms"
PROMPT_GRID: Final = (
    "Grid scrolling: 60 fps; cells filled < 150 ms after scrolling stops (uncached)"
)
PROMPT_JUMP: Final = "Jump to row 10¹⁰ − 1: < 300 ms"
PROMPT_PLOT: Final = (
    "First plot of a 10⁹-point column: coarse preview < 1 s, then progressive refinement"
)
PROMPT_ZOOM: Final = "Zoom or pan on a cached plot: < 100 ms per update"
PROMPT_MEMORY: Final = "Memory test: peak RSS ≤ baseline + budget + 15 % over the scripted session"
PROMPT_RESPONSIVE: Final = "Responsiveness test: no stall over 100 ms, p99 ≤ 50 ms"
PROMPT_TARGETS: Final = (
    PROMPT_OPEN,
    PROMPT_EXPAND,
    PROMPT_GRID,
    PROMPT_JUMP,
    PROMPT_PLOT,
    PROMPT_ZOOM,
    PROMPT_MEMORY,
    PROMPT_RESPONSIVE,
)
#: ``(PROMPT 7 target, section heading, row-label prefix)``: every row of the first table under
#: the heading (in a generated Milestone 1-5b section) whose first cell starts with the prefix.
TARGET_ROWS: Final[tuple[tuple[str, str, str], ...]] = (
    (PROMPT_OPEN, "## Milestone 2 targets", "Open any file and show the root"),
    (
        PROMPT_EXPAND,
        "## Full profile: `wide_group.h5` with 2,000,004 links",
        "`/wide` first page (1,000 links)",
    ),
    (PROMPT_EXPAND, "## Milestone 2 targets", "Expand the 2M-child group"),
    (PROMPT_GRID, "## Milestone 3 targets", "Frame pacing G7"),
    (PROMPT_GRID, "## Milestone 3 targets", "Cells filled after scrolling stops"),
    (PROMPT_JUMP, "## Milestone 3 targets", "Jump to row 10^10 − 1"),
    (PROMPT_PLOT, "## Milestone 4 targets", "First plot: coarse preview painted"),
    (PROMPT_ZOOM, "## Milestone 4 targets", "Zoom or pan on a cached plot"),
    # the memory session's peak-RSS rows; its responsiveness rows (the watchdog "during the
    # scripted session", PROMPT 7) belong to the responsiveness target below
    (PROMPT_MEMORY, "## Milestone 3 targets", "Memory session:"),
    (PROMPT_MEMORY, "## Milestone 4 targets", "Memory session with the plot steps"),
    (PROMPT_RESPONSIVE, "## Milestone 2 targets", "Responsiveness"),
    (PROMPT_RESPONSIVE, "## Milestone 3 targets", "Responsiveness scenarios G1-G7"),
    (PROMPT_RESPONSIVE, "## Milestone 3 targets", "Memory session responsiveness"),
    (PROMPT_RESPONSIVE, "## Milestone 4 targets", "Responsiveness scenarios P1-P6"),
    (PROMPT_RESPONSIVE, "## Milestone 4 targets", "Memory session responsiveness"),
    (PROMPT_RESPONSIVE, "## Milestone 5a targets", "UI heartbeat"),
    (PROMPT_RESPONSIVE, "## Milestone 5b targets", "UI heartbeat"),
)
#: Rows quoted when present ("any of M5a/M5b's", 4.11); their absence is not an error.
OPTIONAL_TARGET_ROWS: Final[tuple[tuple[str, str, str], ...]] = (
    (PROMPT_MEMORY, "## Milestone 5a targets", "Memory session"),
    (PROMPT_MEMORY, "## Milestone 5b targets", "Memory session"),
    (PROMPT_RESPONSIVE, "## Milestone 5a targets", "Responsiveness"),
    (PROMPT_RESPONSIVE, "## Milestone 5b targets", "Responsiveness"),
)
_GENERATED_BEGIN: Final = re.compile(
    r"^<!-- (measure_m(\w+))\.py: begin \(generated; edits between the markers are "
    r"overwritten\) -->$",
    re.M,
)
MISSES: Final = "**misses**"

# ---------------------------------------------------------------------------------------------
# the application's log (``tinyh5.app``'s format and lines)
# ---------------------------------------------------------------------------------------------
_STAMP: Final = r"(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d{3})"
EVENT_LOOP_RE: Final = re.compile(_STAMP + r" INFO tinyh5\.app \[[^\]]*\]: event loop running$")
WORKER_READY_RE: Final = re.compile(
    _STAMP + r" INFO tinyh5\.app \[[^\]]*\]: background worker ready \(pid [^;]*; Qt modules "
    r"loaded: (.*)\)$"
)
POLICY_RE: Final = re.compile(r"allocator policy: MallocLargeCache=([^;\s]+)")
REEXEC_TEXT: Final = "re-executing the app with MallocLargeCache=0"
QUIT_TEXT: Final = "TINYH5_TEST_QUIT_AFTER_MS: quitting with "
#: Variables a measured launch never inherits beyond ``ship.smoke.SELFTEST_ENV_DROPS``.
LAUNCH_ENV_DROPS: Final = ("TINYH5_CHILD_HOOK", "TINYH5_STRICT_TIMING", "QT_SCALE_FACTOR")
#: A home folder (``/Users/<name>``, ``/home/<name>``, ``C:\Users\<name>``) followed by more of a
#: path: the name may hold spaces ("Jane Doe"), so it ends only at the next separator.
_HOME_RE: Final = re.compile(r"(?:[A-Za-z]:)?[\\/](?:Users|home)[\\/][^\\/\n|`'\"]+(?=[\\/])")
#: An absolute path of at least two parts that starts a word (not the middle of a relative
#: path such as ``PySide6/Qt/plugins/…``), also after :func:`scrub`'s root placeholders.
_PATH_RE: Final = re.compile(
    r"(?<![^\s'\"`(\[=,:])(?:~|<repo>|<tmp>|[A-Za-z]:)?(?:[\\/][^\s\\/'\"`|()]+){2,}"
)
#: Where a known root (:func:`known_roots`) may start and end in a text.
_ROOT_START: Final = r"(?<![^\s'\"`(\[=,:])"
_ROOT_END: Final = r"(?=$|[\\/\s'\"`|),:;])"


# =============================================================================================
# small helpers
# =============================================================================================
def _mib(value: object) -> str:
    return f"{value / MiB:,.1f} MiB" if isinstance(value, int) else "—"


def _size(value: int) -> str:
    """A component's size: MiB, or KiB below 0.1 MiB."""
    return _mib(value) if value >= MiB // 10 else f"{value / 1024:,.0f} KiB"


def _duration(seconds: float) -> str:
    return f"{seconds:.0f} s" if seconds < 120 else f"{seconds / 60:.0f} min"


def _mb(value: object) -> str:
    return f"{value / 1e6:,.1f} MB" if isinstance(value, int) else "—"


def _ms(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value)


def _verdict(ok: bool) -> str:
    return "meets" if ok else MISSES


def _dict(value: object) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _count(value: object) -> str:
    return f"{value:,}" if isinstance(value, int) and not isinstance(value, bool) else "—"


def _version_text(value: object) -> str:
    if not isinstance(value, list) or not value:
        return "—"
    parts = [str(x) for x in value]
    if len(parts) == 3 and parts[2] == "0":
        parts = parts[:2]
    return ".".join(parts)


def known_roots() -> list[tuple[str, str]]:
    """``(folder, placeholder)`` for the folders an error text may name, longest first: the
    repository (``<repo>``), the temporary folder (``<tmp>``) and the home folder (``~``), each
    as given and resolved."""
    candidates: list[tuple[Path, str]] = [
        (REPO_ROOT, "<repo>"),
        (Path(tempfile.gettempdir()), "<tmp>"),
    ]
    with contextlib.suppress(RuntimeError, KeyError, OSError):
        candidates.append((Path.home(), "~"))
    pairs: dict[str, str] = {}
    for folder, token in candidates:
        for form in (str(folder), os.path.realpath(folder)):
            if len(form.rstrip("\\/")) > 3:  # never "/" or "C:\"
                pairs.setdefault(form.rstrip("\\/"), token)
    return sorted(pairs.items(), key=lambda item: (-len(item[0]), item[0]))


def scrub(text: str) -> str:
    """``text`` with no folder of this machine in it (error texts may name the work folder or
    the home folder; the docs never show them): the known roots (:func:`known_roots`) become
    placeholders, any other home folder (its name may hold spaces) becomes ``~``, then every
    absolute path of two or more parts is shortened to ``…/<last part>``. Relative paths, such
    as a bundle check's ``PySide6/Qt/plugins/…``, are kept."""
    for folder, token in known_roots():
        text = re.sub(_ROOT_START + re.escape(folder) + _ROOT_END, token, text)
    text = _HOME_RE.sub("~", text)
    return _PATH_RE.sub(lambda m: "…/" + re.split(r"[\\/]", m.group(0))[-1], text)


def _line_offset(text: str, line: str) -> int:
    """The offset of the first line of ``text`` equal to ``line``, or -1."""
    offset = 0
    for current in text.splitlines(keepends=True):
        if current.rstrip("\r\n") == line:
            return offset
        offset += len(current)
    return -1


def ram_text() -> str:
    """Physical memory (no ``tinyh5`` import), or "unknown"."""
    total: int | None = None
    if sys.platform == "darwin":
        out = run_text(["sysctl", "-n", "hw.memsize"]).strip()
        total = int(out) if out.isdigit() else None
    elif hasattr(os, "sysconf"):
        with contextlib.suppress(ValueError, OSError):
            total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    return f"{total / 2**30:.1f} GB" if total else "unknown"


def dist_versions() -> str:
    """Versions of the measuring environment's distributions (``importlib.metadata``)."""
    names = ("tinyh5", "h5py", "hdf5plugin", "numpy", "PySide6-Essentials", "pyqtgraph")
    out = []
    for name in names:
        try:
            out.append(f"{name} {importlib.metadata.version(name)}")
        except importlib.metadata.PackageNotFoundError:
            out.append(f"{name} not installed")
    return ", ".join(out)


def host_target() -> str:
    """This machine's target name (the frozen self-test checks are per target)."""
    machine, system = platform.machine().lower(), platform.system()
    if system == "Darwin":
        return "macos-arm64" if machine in ("arm64", "aarch64") else "macos-x86_64"
    if system == "Windows":
        return "windows-x64"
    return "linux-x86_64"


# =============================================================================================
# the bundle
# =============================================================================================
def infer_target(root: Path) -> str:
    """The target of the bundle at ``root``: a ``.app`` by its main executable's Mach-O
    architecture, a folder with ``TinyH5.exe`` Windows, one with ``TinyH5`` (or an AppDir's
    ``usr/lib/tinyh5/TinyH5``) Linux. Raises ``ship.meta.ShipError`` otherwise."""
    main = root / "Contents" / "MacOS" / meta.APP_NAME
    if main.is_file():
        arches = {s.arch for s in macho_slices(main.read_bytes())}
        if arches == {"arm64"}:
            return "macos-arm64"
        if arches == {"x86_64"}:
            return "macos-x86_64"
        raise meta.ShipError(
            f"{root.name}: the main executable's architectures are {sorted(arches) or 'unknown'}"
        )
    if (root / f"{meta.APP_NAME}.exe").is_file():
        return "windows-x64"
    if (root / meta.APP_NAME).is_file() or (
        root / "usr" / "lib" / "tinyh5" / meta.APP_NAME
    ).is_file():
        return "linux-x86_64"
    raise meta.ShipError(f"{root.name} is not a TinyH5 bundle (no TinyH5 executable found)")


def executable(root: Path, target: str) -> Path:
    """The app's executable inside the bundle ``root`` of ``target``."""
    system = meta.target_os(target)
    if system == "macos":
        return root / "Contents" / "MacOS" / meta.APP_NAME
    if system == "windows":
        return root / f"{meta.APP_NAME}.exe"
    direct = root / meta.APP_NAME
    return direct if direct.is_file() else root / "usr" / "lib" / "tinyh5" / meta.APP_NAME


def _unregister(app: Path) -> None:
    """Forget ``app`` in LaunchServices (a launched app may register itself; 13 L-1)."""
    if platform.system() != "Darwin" or app.suffix != ".app":
        return
    from ship import macos

    with contextlib.suppress(OSError, subprocess.SubprocessError):
        subprocess.run(
            [macos.LSREGISTER, "-u", str(app)], capture_output=True, timeout=60, check=False
        )


@contextlib.contextmanager
def opened_bundle(bundle: Path | None, artifact: Path | None) -> Iterator[tuple[Path | None, str]]:
    """``(bundle folder, how it was found)``, or ``(None, why there is none)``: ``bundle``
    itself, else the app of the macOS disk image ``artifact`` mounted read-only (detached on
    exit; a part that launched the app unregisters it first, :func:`_unregister`)."""
    if bundle is not None:
        yield bundle, "built bundle"
        return
    if artifact is not None and artifact.suffix.lower() == ".dmg" and sys.platform == "darwin":
        from ship import macos

        with macos.mount(artifact) as point:
            yield point / f"{meta.APP_NAME}.app", f"app of the mounted disk image `{artifact.name}`"
        return
    yield None, "no bundle given (`--bundle`, or a macOS disk image as `--artifact`)"


def bundle_data(root: Path, how: str, artifact: Path | None) -> dict[str, Any]:
    """The ``bundle`` part's data: ``ship.bundlecheck.check`` of ``root`` (with the installer's
    size when ``artifact`` is given) plus the bundle's name and how it was found."""
    target = infer_target(root)
    report = bundlecheck.check(root, target, version=meta.project_version(), installer=artifact)
    data: dict[str, Any] = report.to_json()
    data.update(bundle_name=root.name, how=how)
    return data


# =============================================================================================
# processes and the log
# =============================================================================================
def _kill_group(process: subprocess.Popen[bytes]) -> None:
    if sys.platform == "win32":
        with contextlib.suppress(OSError):
            process.kill()
    else:
        import signal

        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(process.pid, signal.SIGKILL)


def _group_alive(pgid: int) -> bool:
    if sys.platform == "win32":
        return False
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def run_process(
    command: Sequence[str],
    *,
    env: Mapping[str, str],
    cwd: Path,
    output: Path,
    timeout: float,
) -> tuple[int | None, float, float, bool]:
    """Run ``command`` in its own process group, its output in the file ``output``; returns
    ``(exit code or None after a timeout, wall-clock start (epoch s), wall ms to its exit,
    leftover)``. After a timeout the whole group is killed; processes of the group (worker,
    resource tracker) still alive :data:`LEFTOVER_GRACE_S` after the exit are killed and
    ``leftover`` is True."""
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as sink:
        started = time.time()
        clock = time.perf_counter()
        if sys.platform == "win32":
            process = subprocess.Popen(
                list(command),
                env=dict(env),
                cwd=cwd,
                stdout=sink,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                creationflags=subprocess.CREATE_NEW_PROCESS_GROUP,
            )
        else:
            process = subprocess.Popen(
                list(command),
                env=dict(env),
                cwd=cwd,
                stdout=sink,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
            )
        code: int | None
        try:
            code = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            code = None
            _kill_group(process)
            process.wait()
        wall_ms = (time.perf_counter() - clock) * 1e3
    waited = 0.0
    while _group_alive(process.pid) and waited < LEFTOVER_GRACE_S:
        time.sleep(0.05)
        waited += 0.05
    leftover = _group_alive(process.pid)
    if leftover:
        _kill_group(process)
    return code, started, wall_ms, leftover


def log_stamp(text: str) -> float:
    """Epoch seconds of a ``logging`` time stamp (``asctime``: local time, milliseconds)."""
    return dt.datetime.strptime(text, "%Y-%m-%d %H:%M:%S,%f").timestamp()


def read_log(path: Path, offset: int) -> list[str]:
    """The lines written to the log ``path`` after byte ``offset`` (all of it when the file is
    shorter: it was rotated)."""
    try:
        data = path.read_bytes()
    except OSError:
        return []
    if len(data) < offset:
        offset = 0
    return data[offset:].decode("utf-8", "replace").splitlines()


def parse_log(lines: Sequence[str], started: float) -> dict[str, Any]:
    """What one launch's log lines say: ms from ``started`` (epoch s) to ``event loop running``
    and to ``background worker ready``, the worker's Qt modules, whether the process re-executed
    itself, the last allocator-policy value, and whether the quit hook quit."""
    event: float | None = None
    worker: float | None = None
    worker_qt: str | None = None
    reexec = False
    policy: str | None = None
    quit_seen = False
    for line in lines:
        if REEXEC_TEXT in line:
            reexec = True
        found = POLICY_RE.search(line)
        if found is not None:
            policy = found.group(1)
        if QUIT_TEXT in line:
            quit_seen = True
        match = EVENT_LOOP_RE.match(line)
        if match is not None and event is None:
            event = round((log_stamp(match.group(1)) - started) * 1e3, 1)
        match = WORKER_READY_RE.match(line)
        if match is not None and worker is None:
            worker = round((log_stamp(match.group(1)) - started) * 1e3, 1)
            worker_qt = match.group(2)
    return {
        "event_loop_ms": event,
        "worker_ready_ms": worker,
        "worker_qt": worker_qt,
        "reexec": reexec,
        "policy": policy,
        "quit": quit_seen,
    }


def launch_environ(
    environ: Mapping[str, str], work: Path, *, app_dir: Path | None, extra: Mapping[str, str]
) -> dict[str, str]:
    """A measured launch's environment: ``environ`` without what an installed app never
    inherits (``ship.smoke.selftest_environ``: the allocator policy and its guard, the test
    hooks, the app folder, ``QT_PLUGIN_PATH``, ``PYTHONPATH``/``PYTHONHOME``) and
    :data:`LAUNCH_ENV_DROPS`, offscreen, the temporary folder in ``work``, then ``app_dir`` as
    the app folder with the quit hook at 0 ms (none for a self-test, which makes its own) and
    ``extra``."""
    env = ship_smoke.selftest_environ(environ, "offscreen")
    for name in LAUNCH_ENV_DROPS:
        env.pop(name, None)
    tmp = work / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    if sys.platform == "win32":
        env["TMP"] = env["TEMP"] = str(tmp)
    else:
        env["TMPDIR"] = str(tmp)
    if app_dir is not None:
        env["TINYH5_APP_DIR"] = str(app_dir)
        env["TINYH5_TEST_QUIT_AFTER_MS"] = "0"
    env.update(extra)
    return env


def launch_once(
    command: Sequence[str], *, env: Mapping[str, str], cwd: Path, app_dir: Path, output: Path
) -> dict[str, Any]:
    """One start-up run: the app's exit, wall time and what its log says (:func:`parse_log`),
    with ``ok`` (exit 0, both log lines, the quit hook's line, nothing left running) and
    ``problem``."""
    log = app_dir / "log" / "tinyh5.log"
    offset = log.stat().st_size if log.is_file() else 0
    code, started, wall_ms, leftover = run_process(
        command, env=env, cwd=cwd, output=output, timeout=LAUNCH_TIMEOUT_S
    )
    run: dict[str, Any] = {"exit": code if code is not None else "timeout"}
    run.update(parse_log(read_log(log, offset), started))
    run["wall_ms"] = round(wall_ms, 1)
    run["leftover"] = leftover
    problems = []
    if code is None:
        problems.append(f"timed out after {LAUNCH_TIMEOUT_S:.0f} s")
    elif code != 0:
        problems.append(f"exit {code}")
    if run["event_loop_ms"] is None:
        problems.append("no 'event loop running' line")
    if run["worker_ready_ms"] is None:
        problems.append("no 'background worker ready' line")
    if not run["quit"]:
        problems.append("the quit hook never quit")
    if leftover:
        problems.append(f"processes outlived it by {LEFTOVER_GRACE_S:.0f} s and were killed")
    if problems:
        tail = (
            output.read_text("utf-8", "replace").strip().splitlines()[-5:]
            if output.is_file()
            else []
        )
        problems.extend(tail)
    run["ok"] = not problems
    run["problem"] = "; ".join(problems)
    return run


def selftest_once(
    command: Sequence[str],
    *,
    env: Mapping[str, str],
    work: Path,
    fixture: Path,
    index: int,
    target: str,
) -> dict[str, Any]:
    """One frozen self-test on ``fixture`` :data:`SELFTEST_OBJECT`: exit, wall time, the
    report's total and phase times, ``ship.smoke.check_report``'s problems (frozen; on macOS the
    policy and the re-exec of a terminal launch)."""
    report_path = work / f"selftest-{index}.json"
    report_path.unlink(missing_ok=True)
    full = [
        *command,
        "--self-test",
        str(fixture),
        SELFTEST_OBJECT,
        "--self-test-report",
        str(report_path),
    ]
    output = work / f"selftest-{index}.out"
    code, _started, wall_ms, leftover = run_process(
        full, env=env, cwd=work, output=output, timeout=SELFTEST_TIMEOUT_S
    )
    report: dict[str, Any] | None = None
    with contextlib.suppress(OSError, ValueError):
        loaded = json.loads(report_path.read_text("utf-8"))
        report = loaded if isinstance(loaded, dict) else None
    exit_code: int | str = code if code is not None else "timeout"
    if report is None:
        problems = [f"no readable self-test report (exit {exit_code})"]
        report = {}
    else:
        report["exit_code"] = exit_code
        problems = ship_smoke.check_report(
            report,
            target=target,
            expect_frozen=True,
            expect_reexec=True if meta.target_os(target) == "macos" else None,
        )
    if leftover:
        problems.append(f"processes outlived it by {LEFTOVER_GRACE_S:.0f} s and were killed")
    phases: dict[str, float | None] = {}
    for item in report.get("phases") or []:
        if isinstance(item, Mapping) and isinstance(item.get("name"), str):
            phases[str(item["name"])] = _ms(item.get("ms")) if item.get("ok") is True else None
    report_path.unlink(missing_ok=True)
    return {
        "index": index,
        "exit": exit_code,
        "wall_ms": round(wall_ms, 1),
        "elapsed_ms": _ms(report.get("elapsed_ms")),
        "phases": phases,
        "ok": not problems,
        "problems": problems,
        "reexec": report.get("reexec"),
        "malloc_large_cache": report.get("malloc_large_cache"),
        "qt_platform": report.get("qt_platform"),
        "versions": report.get("versions") if isinstance(report.get("versions"), dict) else None,
    }


def measure_startup(
    *,
    source: Sequence[str],
    frozen: Sequence[str] | None,
    fixture: Path,
    work: Path,
    runs: int,
    target: str,
    warmups: int = WARMUPS,
    source_cwd: Path = REPO_ROOT,
) -> tuple[dict[str, Any], list[str]]:
    """The ``startup`` part (module docstring): ``source`` and ``frozen`` are the commands
    before the file arguments (``frozen`` None: the source launch only). Returns the part's data
    and its errors (failed launches and self-tests)."""
    kinds: dict[str, tuple[Sequence[str], dict[str, str], Path]] = {
        "source": (source, {"MallocLargeCache": "0"}, source_cwd)
    }
    if frozen is not None:
        kinds["terminal"] = (frozen, {}, work)
        kinds["preset"] = (frozen, {"MallocLargeCache": "0"}, work)
    launches: dict[str, list[dict[str, Any]]] = {key: [] for key in kinds}
    errors: list[str] = []
    for key in kinds:
        shutil.rmtree(work / f"app-{key}", ignore_errors=True)
    for index in range(warmups + runs):
        for key, (command, extra, cwd) in kinds.items():
            app_dir = work / f"app-{key}"
            env = launch_environ(os.environ, work, app_dir=app_dir, extra=extra)
            run = launch_once(
                [*command, str(fixture), STARTUP_OBJECT],
                env=env,
                cwd=cwd,
                app_dir=app_dir,
                output=work / f"{key}-{index}.out",
            )
            run["index"] = index
            run["warmup"] = index < warmups
            launches[key].append(run)
            if not run["ok"]:
                errors.append(f"{key} launch {index + 1}: {run['problem']}")
            print(
                f"  {key} {index + 1}: worker ready {fmt_ms(run['worker_ready_ms'])}, "
                f"wall {fmt_ms(run['wall_ms'])}{'' if run['ok'] else ' FAILED'}",
                flush=True,
            )
    selftests: list[dict[str, Any]] = []
    versions: dict[str, Any] | None = None
    if frozen is not None:
        env = launch_environ(os.environ, work, app_dir=None, extra={})
        for index in range(runs):
            result = selftest_once(
                frozen, env=env, work=work, fixture=fixture, index=index, target=target
            )
            found = result.pop("versions")
            versions = versions or found
            selftests.append(result)
            if not result["ok"]:
                errors.append(f"self-test {index + 1}: " + "; ".join(result["problems"]))
            print(
                f"  self-test {index + 1}: {fmt_ms(result['elapsed_ms'])}, wall "
                f"{fmt_ms(result['wall_ms'])}{'' if result['ok'] else ' FAILED'}",
                flush=True,
            )
    data = {
        "fixture": f"{fixture.name} {STARTUP_OBJECT}",
        "selftest_fixture": f"{fixture.name} {SELFTEST_OBJECT}",
        "runs": runs,
        "warmups": warmups,
        "target": target,
        "platform": sys.platform,
        "launches": launches,
        "selftests": selftests,
        "bundle_versions": versions,
    }
    return data, errors


# =============================================================================================
# the PROMPT 7 rows of the generated sections
# =============================================================================================
@dataclass(frozen=True)
class Region:
    """A generated milestone section of the report."""

    milestone: str
    text: str


def generated_regions(text: str) -> list[Region]:
    """The generated sections of the report ``text``: Milestone 1 from its title to its
    ``## Notes`` (or the first marker comment), and each other ``measure_m*.py`` block between
    its markers (this script's own block excluded)."""
    regions: list[Region] = []
    start = _line_offset(text, M1_TITLE)
    if start >= 0:
        end = len(text)
        for stop in (f"\n{M1_NOTES_HEADING}\n", "\n<!-- measure_m"):
            found = text.find(stop, start)
            if found >= 0:
                end = min(end, found)
        regions.append(Region("Milestone 1", text[start:end]))
    for match in _GENERATED_BEGIN.finditer(text):
        name, suffix = match.group(1), match.group(2)
        if name == "measure_m6":
            continue
        end_at = text.find(f"<!-- {name}.py: end -->", match.end())
        if end_at >= 0:
            regions.append(Region(f"Milestone {suffix}", text[match.end() : end_at]))
    return regions


def split_row(line: str) -> list[str]:
    """The cells of a Markdown table row (escaped ``\\|`` stays inside its cell)."""
    body = line.strip()
    if body.startswith("|"):
        body = body[1:]
    if body.endswith("|") and not body.endswith("\\|"):
        body = body[:-1]
    return [part.strip() for part in re.split(r"(?<!\\)\|", body)]


def table_after(text: str, heading: str) -> list[list[str]]:
    """The rows (header first, the rule line dropped) of the first table after the line
    ``heading`` in ``text``, before the next heading; ``[]`` when there is none."""
    lines = text.split("\n")
    starts = [i for i, line in enumerate(lines) if line.rstrip() == heading]
    if not starts:
        return []
    rows: list[list[str]] = []
    for line in lines[starts[0] + 1 :]:
        stripped = line.strip()
        if stripped.startswith("#"):
            break
        if stripped.startswith("|"):
            cells = split_row(stripped)
            if not all(re.fullmatch(r":?-{3,}:?", c) for c in cells):
                rows.append(cells)
            continue
        if rows:
            break
    return rows


def _column(header: Sequence[str], *names: str) -> int | None:
    for index, name in enumerate(header):
        if index and name.lower().startswith(names):
            return index
    return None


def _cell_at(row: Sequence[str], index: int | None) -> str:
    return row[index] if index is not None and index < len(row) else "—"


def select_target_rows(
    text: str,
    specs: Sequence[tuple[str, str, str]] = TARGET_ROWS,
    optional: Sequence[tuple[str, str, str]] = OPTIONAL_TARGET_ROWS,
) -> tuple[list[dict[str, str]], list[str]]:
    """The rows of ``specs`` (required) and ``optional`` found in the generated sections of
    ``text``, ordered by PROMPT 7 target, and one message per required spec that found nothing.
    A row keeps its own threshold, measured and Result cells (Milestone 1's "Target" and
    "Cold (median)" columns; its fixture joins the label)."""
    regions = generated_regions(text)
    found_rows: list[tuple[int, int, dict[str, str]]] = []
    missing: list[str] = []
    all_specs = [(spec, True) for spec in specs] + [(spec, False) for spec in optional]
    for order, ((target, heading, prefix), required) in enumerate(all_specs):
        holders = [r for r in regions if any(ln.rstrip() == heading for ln in r.text.split("\n"))]
        if len(holders) != 1:
            if required:
                where = (
                    "no generated section has" if not holders else f"{len(holders)} sections have"
                )
                missing.append(f"{heading} ({prefix}…): {where} this heading")
            continue
        region = holders[0]
        table = table_after(region.text, heading)
        picked = [row for row in table[1:] if row and row[0].startswith(prefix)] if table else []
        if not picked:
            if required:
                missing.append(
                    f"{region.milestone}, {heading}: no table row starts with {prefix!r}"
                )
            continue
        header = table[0]
        threshold = _column(header, "threshold", "target")
        measured = _column(header, "measured", "cold")
        result = _column(header, "result")
        fixture = _column(header, "fixture")
        section = heading.lstrip("#").strip()
        if not section.startswith(region.milestone):
            section = f"{region.milestone}: {section}"
        for row in picked:
            label = row[0] if fixture is None else f"{row[0]}, {_cell_at(row, fixture)}"
            found_rows.append(
                (
                    PROMPT_TARGETS.index(target),
                    order,
                    {
                        "target": target,
                        "section": section,
                        "label": label,
                        "threshold": _cell_at(row, threshold),
                        "measured": _cell_at(row, measured),
                        "result": _cell_at(row, result),
                    },
                )
            )
    found_rows.sort(key=lambda item: (item[0], item[1]))
    return [row for _t, _o, row in found_rows], missing


# =============================================================================================
# CI's reports (``--ci-reports``)
# =============================================================================================
_BUNDLE_KEYS: Final = (
    "target",
    "version",
    "ok",
    "problems",
    "bundle_bytes",
    "installer",
    "installer_bytes",
    "files",
    "components",
    "floor",
    "tools",
    "pruned",
    "system_packages",
)


def _selftest_label(name: str, target: str) -> str | None:
    stem = f"selftest-{target}"
    if not (name.startswith(stem) and name.endswith(".json")):
        return None
    rest = name[len(stem) : -len(".json")]
    if not rest:
        return "offscreen"
    return rest[1:] if rest.startswith("-") and len(rest) > 1 else None


def read_ci_reports(folder: Path) -> dict[str, Any]:
    """The bundle and self-test reports under ``folder`` (any depth), in a stable order (by
    relative path), reduced to what the block shows (no paths of the runners)."""
    bundles: list[dict[str, Any]] = []
    selftests: list[dict[str, Any]] = []
    unreadable: list[str] = []
    paths = sorted(folder.rglob("*.json"), key=lambda p: p.relative_to(folder).as_posix())
    for path in paths:
        rel = path.relative_to(folder).as_posix()
        # the downloaded artifact holding the report: the Linux container job and the
        # ubuntu-24.04 smoke job both write selftest-linux-x86_64.json (release.yml)
        artifact = rel.split("/", 1)[0] if "/" in rel else ""
        for target in meta.TARGETS:
            label = _selftest_label(path.name, target)
            is_bundle = path.name == f"bundle-{target}.json"
            if not is_bundle and label is None:
                continue
            try:
                data = json.loads(path.read_text("utf-8"))
            except (OSError, UnicodeDecodeError, ValueError):
                data = None
            if not isinstance(data, dict):
                unreadable.append(rel)
            elif is_bundle:
                kept = {key: data.get(key) for key in _BUNDLE_KEYS}
                kept["target"] = target
                bundles.append(kept)
            else:
                phases = {
                    str(p["name"]): _ms(p.get("ms")) if p.get("ok") is True else None
                    for p in data.get("phases") or []
                    if isinstance(p, dict) and isinstance(p.get("name"), str)
                }
                selftests.append(
                    {
                        "target": target,
                        "artifact": artifact,
                        "label": label,
                        "ok": data.get("ok") is True and data.get("exit_code", 0) == 0,
                        "qt_platform": data.get("qt_platform"),
                        "elapsed_ms": _ms(data.get("elapsed_ms")),
                        "wall_ms": _ms(data.get("wall_ms")),
                        "phases": phases,
                        "version": data.get("version"),
                    }
                )
    return {
        "folder": folder.name,
        "bundles": bundles,
        "selftests": selftests,
        "unreadable": unreadable,
    }


# =============================================================================================
# the part processes
# =============================================================================================
def part_bundle(args: argparse.Namespace, result: PartData) -> None:
    with opened_bundle(args.bundle, args.artifact) as (root, how):
        if root is None:
            result.skipped = how
            if args.artifact is not None:
                result.data = {
                    "installer": args.artifact.name,
                    "installer_bytes": args.artifact.stat().st_size,
                }
            return
        result.data = bundle_data(root, how, args.artifact)
    print(f"  bundle {result.data['bundle_name']}: {_mib(result.data['bundle_bytes'])}", flush=True)
    result.errors.extend(bundle_errors(result.data))


def bundle_errors(data: Mapping[str, Any]) -> list[str]:
    """The ``bundle`` part's error for a bundle that fails ``ship.bundlecheck`` (its problems
    include every size over ``ship.rules.SIZE_LIMITS`` and every floor offender), so a bundle CI
    would reject makes the run exit 1 (4.7) instead of only showing **misses**."""
    problems = [str(p) for p in data.get("problems") or []]
    if data.get("ok") is True and not problems:
        return []
    count = f"{len(problems)} problem{'s' if len(problems) != 1 else ''}"
    shown = "; ".join(problems[:5]) + ("; …" if len(problems) > 5 else "")
    return [f"bundle check failed: {count}" + (f": {shown}" if problems else "")]


def part_startup(args: argparse.Namespace, result: PartData) -> None:
    fixture = args.fixtures / STARTUP_FILE
    if not fixture.is_file():
        result.skipped = (
            f"`{STARTUP_FILE}` is missing from the fixtures folder (generate it with "
            "`uv run python scripts/make_fixtures.py --ci --only zoo`)"
        )
        return
    with opened_bundle(args.bundle, args.artifact) as (root, how):
        target = host_target() if root is None else infer_target(root)
        frozen = None if root is None else [str(executable(root, target))]
        data, errors = measure_startup(
            source=[sys.executable, "-m", "tinyh5"],
            frozen=frozen,
            fixture=fixture,
            work=args.work,
            runs=args.runs,
            target=target,
        )
        data["bundle_name"] = None if root is None else root.name
        data["how"] = how
        if root is not None:
            _unregister(root)
    result.data = data
    result.errors.extend(errors)


def part_targets(args: argparse.Namespace, result: PartData) -> None:
    rows, missing = select_target_rows(args.doc.read_text("utf-8"))
    result.data = {"doc": args.doc.name, "rows": rows, "missing": missing}
    result.errors.extend(f"target row missing: {m}" for m in missing)


PART_FUNCS: Final[Mapping[str, Callable[[argparse.Namespace, PartData], None]]] = {
    "bundle": part_bundle,
    "startup": part_startup,
    "targets": part_targets,
}


def child_main(args: argparse.Namespace) -> int:
    """Run one part in this process and write its ``PartData`` as JSON."""
    result = PartData(args.part)
    started = time.perf_counter()
    args.work.mkdir(parents=True, exist_ok=True)
    try:
        PART_FUNCS[args.part](args, result)
    except Exception:
        result.errors.append(traceback.format_exc()[-4000:])
    result.rss_peak = rss_peak()
    result.seconds = time.perf_counter() - started
    args.part_out.write_text(json.dumps(result.to_json()), encoding="utf-8")
    return 1 if result.errors else 0


# =============================================================================================
# the parent process
# =============================================================================================
@dataclass
class RunInfo:
    """The machine and the run around the parts (``machine.json`` in the results folder)."""

    date: str = field(default_factory=lambda: dt.date.today().isoformat())
    version: str = ""
    seconds: float = 0.0
    lines: list[str] = field(default_factory=list)
    #: ``[moment, swap in use, load average]`` readings of the parent.
    readings: list[list[str]] = field(default_factory=list)

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> RunInfo:
        data = json.loads(path.read_text("utf-8"))
        return cls(
            date=str(data.get("date", "")),
            version=str(data.get("version", "")),
            seconds=float(data.get("seconds", 0.0)),
            lines=[str(x) for x in data.get("lines", [])],
            readings=[[str(x) for x in r] for r in data.get("readings", [])],
        )


def dated_reading(reading: list[str], date: str) -> list[str]:
    """``reading`` (``[moment, swap, load]``) with ``(date)`` after its moment, unless it has
    one already: a run with ``--reuse`` keeps the earlier parts' readings, and the block must
    say which day each was taken."""
    moment, *rest = reading
    if not date or re.search(r"\(\d{4}-\d{2}-\d{2}\)$", moment):
        return reading
    return [f"{moment} ({date})", *rest]


def machine_lines(work: Path) -> list[str]:
    free = shutil.disk_usage(work).free
    return [
        (
            f"* {os_name()}, {platform.machine()}; CPU: {cpu_name()} ({os.cpu_count()} cores); "
            f"RAM: {ram_text()}."
        ),
        f"* Disk: {storage_kind(work)}; {free / 1e9:.1f} GB free when the run started.",
        (
            f"* Measuring environment (it runs the source launch): Python "
            f"{platform.python_version()}, {dist_versions()}."
        ),
    ]


def _parse_only(text: str | None) -> list[str]:
    selected = [p.strip() for p in (text or "").split(",") if p.strip()]
    return list(dict.fromkeys(selected)) or list(PARTS)


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0] if __doc__ else None,
        epilog="Parts: bundle, startup, targets (all three by default).",
    )
    # metavars as contract 4.7 writes the command line
    parser.add_argument(
        "--only", metavar="PARTS", help="comma-separated parts to run (default: all three)"
    )
    parser.add_argument(
        "--bundle", type=Path, metavar="PATH", help="the built bundle (TinyH5.app or TinyH5/)"
    )
    parser.add_argument(
        "--artifact",
        type=Path,
        metavar="PATH",
        help="its installer (.dmg, setup .exe, .AppImage)",
    )
    parser.add_argument(
        "--ci-reports",
        type=Path,
        metavar="DIR",
        help="CI's downloaded reports (bundle-*.json, selftest-*.json)",
    )
    parser.add_argument(
        "--runs", type=int, default=7, metavar="N", help="runs per launch (median; default 7)"
    )
    parser.add_argument(
        "--results",
        type=Path,
        metavar="DIR",
        help="keep each part's JSON here (and reuse with --reuse)",
    )
    parser.add_argument(
        "--reuse", action="store_true", help="reuse JSON in --results for parts not run now"
    )
    parser.add_argument(
        "--render-only",
        action="store_true",
        help="measure nothing: rewrite the block from the JSON in --results",
    )
    parser.add_argument("--no-write", action="store_true", help="print the block only")
    parser.add_argument(
        "--doc", type=Path, default=DEFAULT_DOC, metavar="PATH", help="the report to write"
    )
    parser.add_argument(
        "--fixtures",
        type=Path,
        default=DEFAULT_FIXTURES,
        metavar="DIR",
        help="folder holding the ci zoo.h5",
    )
    parser.add_argument(
        "--work", type=Path, metavar="DIR", help="folder for the parts' files (default: temp)"
    )
    parser.add_argument("--part", choices=PARTS, help=argparse.SUPPRESS)
    parser.add_argument("--part-out", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.runs < 1:
        parser.error("--runs must be at least 1")
    unknown = sorted(set(_parse_only(args.only)) - set(PARTS))
    if unknown:
        parser.error(f"unknown parts {unknown}; expected some of {list(PARTS)}")
    if (args.render_only or args.reuse) and args.results is None:
        parser.error("--render-only and --reuse need --results")
    for name in ("bundle", "artifact", "ci_reports", "results", "doc", "fixtures", "work"):
        value = getattr(args, name)
        if value is not None:
            setattr(args, name, value.expanduser().absolute())
    if args.part is None and not args.render_only:
        if args.bundle is not None and not args.bundle.is_dir():
            parser.error(f"--bundle {args.bundle} is not a folder")
        if args.artifact is not None and not args.artifact.is_file():
            parser.error(f"--artifact {args.artifact} is not a file")
    if args.ci_reports is not None and not args.ci_reports.is_dir():
        parser.error(f"--ci-reports {args.ci_reports} is not a folder")
    return args


def run_part(part: str, args: argparse.Namespace, work: Path, results: Path) -> PartData:
    """One part in a fresh process, the swap and load before and after it (``run_child``); its
    work folder is deleted when it ends."""
    out = results / f"{part}.json"
    out.unlink(missing_ok=True)
    part_work = work / part
    shutil.rmtree(part_work, ignore_errors=True)
    part_work.mkdir(parents=True)
    command = [
        sys.executable, str(Path(__file__).resolve()),
        "--part", part, "--part-out", str(out), "--work", str(part_work),
        "--runs", str(args.runs), "--doc", str(args.doc), "--fixtures", str(args.fixtures),
    ]  # fmt: skip
    if args.bundle is not None:
        command += ["--bundle", str(args.bundle)]
    if args.artifact is not None:
        command += ["--artifact", str(args.artifact)]
    env = dict(os.environ)
    if sys.platform == "darwin":
        env["MallocLargeCache"] = "0"
    print(f"part {part}: started (swap {swap_used_mb()}, load {load_text()})", flush=True)
    code, text, wall, readings = run_child(command, env, PART_TIMEOUT_S)
    if out.is_file():
        result = PartData.from_json(json.loads(out.read_text("utf-8")))
    else:
        result = PartData(part, errors=[f"the part's process wrote no result (exit {code})", text])
    result.machine = readings
    out.write_text(json.dumps(result.to_json(), indent=1), encoding="utf-8")
    shutil.rmtree(part_work, ignore_errors=True)
    print(f"part {part}: {wall:.0f} s, exit {code}", flush=True)
    return result


def load_results(folder: Path) -> dict[str, PartData]:
    out: dict[str, PartData] = {}
    for part in PARTS:
        path = folder / f"{part}.json"
        if path.is_file():
            out[part] = PartData.from_json(json.loads(path.read_text("utf-8")))
    return out


def load_ci(args: argparse.Namespace, results: Path | None) -> dict[str, Any] | None:
    """CI's reports: read from ``--ci-reports`` (and kept as ``ci.json`` in ``results``), else
    the ``ci.json`` an earlier run kept, else None."""
    if args.ci_reports is not None:
        ci = read_ci_reports(args.ci_reports)
        if results is not None:
            results.mkdir(parents=True, exist_ok=True)
            (results / "ci.json").write_text(json.dumps(ci, indent=1), encoding="utf-8")
        return ci
    if results is not None and (results / "ci.json").is_file():
        data = json.loads((results / "ci.json").read_text("utf-8"))
        return data if isinstance(data, dict) else None
    return None


def parent_main(args: argparse.Namespace) -> int:
    selected = _parse_only(args.only)
    temporary = args.work is None
    work: Path = Path(tempfile.mkdtemp(prefix="tinyh5-m6-")) if temporary else args.work
    work.mkdir(parents=True, exist_ok=True)
    results_dir: Path = args.results if args.results is not None else work / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    try:
        info = RunInfo()
        if args.reuse and (results_dir / "machine.json").is_file():
            info = RunInfo.load(results_dir / "machine.json")
            # The reused parts ran on an earlier day: their readings keep that day.
            info.readings = [dated_reading(r, info.date) for r in info.readings]
        today = dt.date.today().isoformat()
        info.lines = machine_lines(work)
        info.version = meta.project_version()
        names = ", ".join(f"`{p}`" for p in selected)
        info.readings.append([f"before parts {names} ({today})", swap_used_mb(), load_text()])
        started = time.perf_counter()
        results: dict[str, PartData] = {}
        for part in selected:
            results[part] = run_part(part, args, work, results_dir)
        info.readings.append([f"after parts {names} ({today})", swap_used_mb(), load_text()])
        info.seconds = (info.seconds if args.reuse else 0.0) + time.perf_counter() - started
        info.date = today
        if args.reuse:
            for part, saved in load_results(results_dir).items():
                results.setdefault(part, saved)
        info.save(results_dir / "machine.json")
        ci = load_ci(args, results_dir if args.results is not None else None)
        return finish({p: results[p] for p in PARTS if p in results}, info, ci, args)
    finally:
        if temporary:
            shutil.rmtree(work, ignore_errors=True)


def render_only(args: argparse.Namespace) -> int:
    machine = args.results / "machine.json"
    if not machine.is_file():
        raise SystemExit(f"{machine} does not exist: run the measurement with --results first")
    info = RunInfo.load(machine)
    return finish(load_results(args.results), info, load_ci(args, args.results), args)


def finish(
    results: Mapping[str, PartData],
    info: RunInfo,
    ci: Mapping[str, Any] | None,
    args: argparse.Namespace,
) -> int:
    text = render(results, info, ci)
    print(text)
    if not args.no_write:
        write_block(args.doc, text)
        print(f"wrote {args.doc}")
    failed = [p for p, r in results.items() if r.errors]
    for part in failed:
        print(f"part {part} reported errors:\n" + "\n".join(results[part].errors), file=sys.stderr)
    return 1 if failed else 0


# =============================================================================================
# the block
# =============================================================================================
def _targets_section(part: PartData | None) -> list[str]:
    if part is None:
        return ["Not measured: the `targets` part has not run (`--only targets`)."]
    rows = list(part.data.get("rows") or [])
    missing = list(part.data.get("missing") or [])
    lines = [
        "| PROMPT 7 target | Quoted from | Row | Threshold | Measured | Result |",
        "|---|---|---|---|---|---|",
    ]
    lines += [
        f"| {r['target']} | {r['section']} | {r['label']} | {r['threshold']} | {r['measured']} | "
        f"{r['result']} |"
        for r in rows
    ]
    misses = [r for r in rows if MISSES in str(r["result"])]
    meets = sum(1 for r in rows if str(r["result"]).strip() == "meets")
    others = len(rows) - meets - len(misses)
    covered = sum(1 for t in PROMPT_TARGETS if any(r["target"] == t for r in rows))
    summary = (
        f"{len(rows)} rows quoted unchanged from the generated target tables of the Milestone "
        f"1-5b sections below (each row's own threshold, measured value and result); they cover "
        f"{covered} of the {len(PROMPT_TARGETS)} PROMPT 7 targets: {meets} meet, "
        f"{len(misses)} {MISSES}"
        + (f", {others} carry another result" if others else "")
        + (
            ". The misses: "
            + "; ".join(f"{r['label']} ({r['section']})" for r in misses)
            + ". Misses are reported, never relaxed."
            if misses
            else "."
        )
    )
    out = ["\n".join(lines), summary]
    if missing:
        out.append(
            "**Rows not found** (an error of the `targets` part): " + "; ".join(missing) + "."
        )
    return out


def _size_rows(data: Mapping[str, Any]) -> list[str]:
    target = str(data.get("target"))
    bundle_limit, installer_limit = rules.SIZE_LIMITS.get(target, (0, 0))
    floor = _dict(data.get("floor"))
    per_arch = _dict(floor.get("per_arch"))
    arches = ", ".join(f"{n} {a}" for a, n in sorted(per_arch.items()))
    rows = [
        "| Item | Measured | Limit | Result |",
        "|---|---|---|---|",
    ]
    bundle_bytes = data.get("bundle_bytes")
    if isinstance(bundle_bytes, int):
        rows.append(
            f"| Bundle `{data.get('bundle_name', 'TinyH5')}` | {_mib(bundle_bytes)} "
            f"({bundle_bytes:,} bytes); {_count(data.get('files'))} files, "
            f"{_count(floor.get('binaries'))} binaries ({arches or 'none'}) | "
            f"≤ {bundle_limit / MiB:g} MiB | {_verdict(bundle_bytes <= bundle_limit)} |"
        )
    installer_bytes = data.get("installer_bytes")
    if isinstance(installer_bytes, int):
        rows.append(
            f"| Installer `{data.get('installer')}` | {_mb(installer_bytes)} "
            f"({installer_bytes:,} bytes) | ≤ {installer_limit / 1e6:g} MB | "
            f"{_verdict(installer_bytes <= installer_limit)} |"
        )
    elif isinstance(bundle_bytes, int):
        rows.append("| Installer | not given (`--artifact`) | — | — |")
    system = meta.target_os(target) if target in meta.TARGETS else ""
    offenders = floor.get("offenders") or []
    if system == "macos":
        found = f"highest macOS minimum {_version_text(floor.get('macos_max'))}"
        limit = f"macOS ≤ {meta.MACOS_MIN}, {meta.target_arch(target)} only"
    elif system == "linux":
        found = (
            f"GLIBC {_version_text(floor.get('glibc_max'))}, GLIBCXX "
            f"{_version_text(floor.get('glibcxx_max'))}, CXXABI "
            f"{_version_text(floor.get('cxxabi_max'))}"
        )
        limit = (
            f"GLIBC ≤ {'.'.join(map(str, meta.GLIBC_MAX))}, GLIBCXX ≤ "
            f"{'.'.join(map(str, meta.GLIBCXX_MAX))}"
        )
    else:
        found, limit = f"{_count(floor.get('binaries'))} PE files", "x64 only"
    if isinstance(bundle_bytes, int):
        rows.append(
            f"| Platform floor (`ship.binfloor`) | {found}; "
            f"{len(offenders)} offender{'s' if len(offenders) != 1 else ''} | {limit} | "
            f"{_verdict(not offenders)} |"
        )
        problems = data.get("problems") or []
        shown = "; ".join(cell(scrub(str(p))) for p in problems[:3])
        rows.append(
            f"| Bundle check (`ship.bundlecheck`, as CI runs it) | "
            f"{'no problem' if not problems else f'{len(problems)} problems: {shown}'} | "
            f"no problem | {_verdict(not problems)} |"
        )
    return rows


def _bundle_section(part: PartData | None) -> list[str]:
    if part is None:
        return ["Bundle and installer sizes: not measured (the `bundle` part has not run)."]
    if part.skipped:
        out = [f"Bundle and installer sizes: not measured: {part.skipped}."]
        if isinstance(part.data.get("installer_bytes"), int):
            out.append(
                f"Installer `{part.data.get('installer')}`: "
                f"{_mb(part.data['installer_bytes'])} ({part.data['installer_bytes']:,} bytes)."
            )
        return out
    data = part.data
    if not isinstance(data.get("bundle_bytes"), int):
        return ["Bundle and installer sizes: the `bundle` part failed (see the errors below)."]
    components = data.get("components") or []
    listed = ", ".join(
        f"{name} {_size(size)}"
        for name, size in components
        if isinstance(name, str) and isinstance(size, int)
    )
    return [
        (
            f"Measured on the {data.get('how', 'bundle')} (`{data.get('bundle_name')}`, release "
            f"{data.get('version')}), limits from `ship.rules.SIZE_LIMITS` (contract 4.6.2):"
        ),
        "\n".join(_size_rows(data)),
        f"Largest parts of the bundle (top-level entries): {listed or 'none listed'}.",
    ]


def _timed(runs: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    return [r for r in runs if not r.get("warmup")]


def _values(runs: Sequence[Mapping[str, Any]], key: str) -> list[float]:
    return [v for r in runs if r.get("ok") and (v := _ms(r.get(key))) is not None]


def _launch_row(key: str, runs: Sequence[Mapping[str, Any]], platform_name: str) -> str:
    timed = _timed(runs)
    event = _values(timed, "event_loop_ms")
    worker = _values(timed, "worker_ready_ms")
    spawn = [
        w - e
        for r in timed
        if r.get("ok")
        and (e := _ms(r.get("event_loop_ms"))) is not None
        and (w := _ms(r.get("worker_ready_ms"))) is not None
    ]
    wall = _values(timed, "wall_ms")
    firsts = [r for r in runs if r.get("warmup")]
    first = (
        "; ".join(
            f"{fmt_ms(_ms(r.get('worker_ready_ms')))}, wall {fmt_ms(_ms(r.get('wall_ms')))}"
            + ("" if r.get("ok") else " (failed)")
            for r in firsts
        )
        or "—"
    )
    ok = sum(1 for r in timed if r.get("ok"))
    checks = [f"{ok} of {len(timed)} ok"]
    if platform_name == "darwin":
        reexec = sum(1 for r in timed if r.get("reexec"))
        checks.append(f"re-exec in {reexec}")
        policy = sum(1 for r in timed if r.get("policy") == "0")
        checks.append(f"policy `0` in {policy}")
    if key != "source":
        qt_free = sum(1 for r in timed if r.get("worker_qt") == "none")
        checks.append(f"worker Qt-free in {qt_free}")
    return (
        f"| {LAUNCH_LABELS[key]} | {fmt_range(event)} | {fmt_range(worker)} | "
        f"{fmt_range(spawn)} | {fmt_range(wall)} | {first} | {', '.join(checks)} |"
    )


def _startup_section(part: PartData | None) -> list[str]:
    if part is None:
        return ["Start-up and self-test: not measured (the `startup` part has not run)."]
    if part.skipped:
        return [f"Start-up and self-test: not measured: {part.skipped}."]
    data = part.data
    launches = data.get("launches") or {}
    if not launches:
        return ["Start-up and self-test: the `startup` part failed (see the errors below)."]
    runs, warmups = data.get("runs"), data.get("warmups")
    platform_name = str(data.get("platform"))
    frozen_note = (
        ""
        if "terminal" in launches
        else f" The frozen launches did not run: {data.get('how', 'no bundle')}."
    )
    first = "one first launch" if warmups == 1 else f"{warmups} first launches"
    head = (
        f"Start-up on `{data.get('fixture')}` (offscreen, `TINYH5_TEST_QUIT_AFTER_MS=0`): the "
        f"median of {runs} run{'s' if runs != 1 else ''} of each launch, the range in brackets, "
        "from process start to "
        f"the log's lines and to the exit; {first} of each kind ran before them and is shown "
        f"apart (start → worker ready, wall).{frozen_note}"
    )
    table = [
        (
            "| Launch | Start → event loop running | Start → background worker ready | "
            "Event loop → worker ready (worker spawn) | Wall time to exit | First launch | "
            "Checks (timed runs) |"
        ),
        "|---|---|---|---|---|---|---|",
    ]
    table += [_launch_row(key, launches[key], platform_name) for key in LAUNCHES if key in launches]
    out = [head, "\n".join(table)]
    out += _selftest_lines(data)
    return out


def _selftest_lines(data: Mapping[str, Any]) -> list[str]:
    tests = list(data.get("selftests") or [])
    if not tests:
        return []
    passed = [t for t in tests if t.get("ok")]
    table = ["| Phase | Median (range) | Phase limit |", "|---|---|---|"]
    for name in ship_smoke.PHASES:
        values = [v for t in passed if (v := _ms((t.get("phases") or {}).get(name))) is not None]
        limit = SELFTEST_PHASE_LIMITS_S.get(name)
        table.append(f"| `{name}` | {fmt_range(values)} | {f'{limit:g} s' if limit else '—'} |")
    elapsed = [v for t in passed if (v := _ms(t.get("elapsed_ms"))) is not None]
    walls = [v for t in tests if (v := _ms(t.get("wall_ms"))) is not None]
    table.append(
        f"| whole self-test (`elapsed_ms`) | {fmt_range(elapsed)} | {SELFTEST_TOTAL_LIMIT_S:g} s |"
    )
    table.append(f"| wall time to exit | {fmt_range(walls)} | {SELFTEST_ACCEPT_S:g} s (8.5) |")
    slowest = max(walls) if walls else None
    within = slowest is not None and slowest <= SELFTEST_ACCEPT_S * 1e3
    lines = [
        (
            f"Frozen self-test (`--self-test {data.get('selftest_fixture')}`, a terminal launch "
            f"as CI and the local acceptance start it): {len(passed)} of {len(tests)} runs pass "
            "`ship.smoke.check_report` (exit 0, every phase, frozen, worker Qt-free"
            + (
                ", `malloc_large_cache` `0` and the re-exec"
                if data.get("platform") == "darwin"
                else ""
            )
            + f"); the slowest exited after {fmt_ms(slowest)} "
            f"({_verdict(within and len(passed) == len(tests))} the 8.5 limit of "
            f"{SELFTEST_ACCEPT_S:g} s, every run passing)."
        ),
        "\n".join(table),
    ]
    versions = data.get("bundle_versions")
    if isinstance(versions, dict) and versions:
        lines.append(
            "The bundle's libraries (its self-test report): "
            + ", ".join(f"{name} {versions[name]}" for name in sorted(versions))
            + "."
        )
    return lines


def _ci_section(ci: Mapping[str, Any] | None) -> list[str]:
    if ci is None:
        return [
            (
                "No CI reports yet: after the first green release run, `--render-only "
                "--results DIR --ci-reports DOWNLOADED` adds each CI target's bundle and "
                "installer sizes and its self-tests here (contract 12 #6)."
            )
        ]
    bundles = list(ci.get("bundles") or [])
    tests = list(ci.get("selftests") or [])
    sizes = [
        (
            "| Target | Installer | Installer size (limit) | Bundle size (limit) | "
            "Files / binaries | Floor | Bundle check |"
        ),
        "|---|---|---|---|---|---|---|",
    ]
    for target in meta.TARGETS:
        mine = [b for b in bundles if b.get("target") == target]
        if not mine:
            sizes.append(f"| {target} | no report | — | — | — | — | — |")
        for b in mine:
            bundle_limit, installer_limit = rules.SIZE_LIMITS[target]
            ib, bb = b.get("installer_bytes"), b.get("bundle_bytes")
            floor = _dict(b.get("floor"))
            if meta.target_os(target) == "macos":
                floor_text = f"macOS {_version_text(floor.get('macos_max'))}"
            elif meta.target_os(target) == "linux":
                floor_text = (
                    f"GLIBC {_version_text(floor.get('glibc_max'))}, GLIBCXX "
                    f"{_version_text(floor.get('glibcxx_max'))}"
                )
            else:
                floor_text = "PE x64"
            offenders = floor.get("offenders") or []
            floor_text += "" if not offenders else f", {len(offenders)} offenders"
            problems = b.get("problems") or []
            sizes.append(
                f"| {target} | {cell(b.get('installer') or 'not built')} | "
                + (
                    f"{_mb(ib)} (≤ {installer_limit / 1e6:g} MB): {_verdict(ib <= installer_limit)}"
                    if isinstance(ib, int)
                    else "—"
                )
                + " | "
                + (
                    f"{_mib(bb)} (≤ {bundle_limit / MiB:g} MiB): {_verdict(bb <= bundle_limit)}"
                    if isinstance(bb, int)
                    else "—"
                )
                + f" | {_count(b.get('files'))} / {_count(floor.get('binaries'))} | {floor_text} | "
                + (
                    "passed"
                    if not problems and b.get("ok")
                    else f"{MISSES}: {len(problems)} problems"
                )
                + " |"
            )
    out = [
        (
            f"From the reports under `{ci.get('folder')}` (the downloaded CI artifacts): "
            f"{len(bundles)} bundle and {len(tests)} self-test reports."
        ),
        "\n".join(sizes),
    ]
    if tests:
        head = (
            "| Target | Artifact | Run | Qt platform | Result | Total | Wall | "
            + " | ".join(f"`{p}`" for p in ship_smoke.PHASES)
            + " |"
        )
        rule = "|---|---|---|---|---|---|---|" + "---|" * len(ship_smoke.PHASES)
        rows = [head, rule]
        for target in meta.TARGETS:
            for t in (t for t in tests if t.get("target") == target):
                phases = t.get("phases") or {}
                artifact = f"`{cell(t['artifact'])}`" if t.get("artifact") else "—"
                rows.append(
                    f"| {target} | {artifact} | {cell(t.get('label'))} | "
                    f"{cell(t.get('qt_platform') or '—')} | "
                    f"{'passed' if t.get('ok') else '**failed**'} | "
                    f"{fmt_ms(_ms(t.get('elapsed_ms')))} | {fmt_ms(_ms(t.get('wall_ms')))} | "
                    + " | ".join(fmt_ms(_ms(phases.get(p))) for p in ship_smoke.PHASES)
                    + " |"
                )
        out.append("\n".join(rows))
    unreadable = list(ci.get("unreadable") or [])
    if unreadable:
        out.append("Unreadable reports: " + ", ".join(f"`{cell(u)}`" for u in unreadable) + ".")
    return out


METHOD: Final = """\
* Every part ran in a process of its own (`--part NAME`); the parent read the swap in use and
  the 1-minute load before and after each (the parts table below). A part is flagged
  **noisy** when swap moved by more than 100 MB or the load exceeded 4; timings from a noisy
  run, or from a run beside other work, are informational (contract 13 L-5).
* `bundle`: `ship.bundlecheck.check`, the check CI runs on every build: sizes count regular
  files once (no symbolic link is followed); MiB = 2^20 bytes and MB = 10^6 bytes, as the
  limits of `ship.rules.SIZE_LIMITS` are written; binaries and the floor come from
  `ship.binfloor.scan` (Mach-O, ELF and PE headers).
* `startup`: each launch is a new process started the way its label says, with its own
  application folder (`TINYH5_APP_DIR`) in the work folder and the environment an installed
  app sees (no `PYTHONPATH`, no test hooks except `TINYH5_TEST_QUIT_AFTER_MS=0`). "Start" is the
  wall clock just before the process is started; the event-loop and worker lines are read from
  the app's own log (`logging` time stamps, millisecond resolution); the wall time ends when the
  process has exited. Runs go round by round (source, terminal, preset), so drift of the
  machine reaches all three alike; the first round is the first launch and is shown apart.
* The self-tests start the bundle's executable with `--self-test` as `smoke_release.py` does
  (without `MallocLargeCache`: on macOS each re-executes once), report every phase in their
  JSON report, and are checked with `ship.smoke.check_report`.
* `targets` measures nothing: it quotes the rows named in `measure_m6.TARGET_ROWS` from the
  generated target tables below this block."""


def _parts_table(results: Mapping[str, PartData]) -> str:
    lines = [
        "| Part | Wall time | Swap before → after | Load before → after | Noisy |",
        "|---|---|---|---|---|",
    ]
    for name, r in results.items():
        m = r.machine
        swap = (
            f"{m.get('swap_before') or 0:,.0f} → {m.get('swap_after') or 0:,.0f} MB"
            if m.get("swap_before") is not None
            else "—"
        )
        load = (
            f"{m.get('load_before') or 0:.2f} → {m.get('load_after') or 0:.2f}"
            if m.get("load_before") is not None
            else "—"
        )
        lines.append(f"| `{name}` | {r.seconds:.0f} s | {swap} | {load} | {r.noisy() or 'no'} |")
    return "\n".join(lines)


def render(results: Mapping[str, PartData], info: RunInfo, ci: Mapping[str, Any] | None) -> str:
    """The block between the markers (deterministic: only ``results``, ``info`` and ``ci``)."""
    version = info.version or meta.project_version()
    local = results.get("bundle")
    target = (
        str(local.data.get("target"))
        if local is not None and isinstance(local.data.get("target"), str)
        else str((results.get("startup") or PartData("startup")).data.get("target") or "")
    )
    out = [
        f"{TITLE_PREFIX}{version})",
        (
            f"Generated by `scripts/measure_m6.py` on {info.date} in {_duration(info.seconds)}; "
            "regenerate with `MallocLargeCache=0 uv run python scripts/measure_m6.py --bundle "
            "TinyH5.app --artifact TinyH5-<version>-<target>.dmg --results DIR` (a built bundle, "
            "`scripts/build_release.py`), or rewrite it from saved results with `--render-only "
            "--results DIR [--ci-reports DIR]`. The script rewrites only this block, between its "
            f"two marker comments; the hand-written *{BRIEF_HEADING.lstrip('# ')}* after it and "
            "the milestone sections below are kept. The targets table quotes the generated "
            "milestone sections; every other number here was measured by that script or read "
            "from CI's reports."
        ),
        SECTION_TARGETS,
        *_targets_section(results.get("targets")),
        SECTION_SHIPPED,
        f"### This machine{f' ({target})' if target else ''}",
        *_bundle_section(local),
        *_startup_section(results.get("startup")),
        "### CI targets",
        *_ci_section(ci),
        SECTION_METHOD,
        "\n".join(
            [
                *info.lines,
                *(f"* Swap {moment}: {swap}; load {load}." for moment, swap, load in info.readings),
            ]
        ),
        METHOD,
        _parts_table(results),
    ]
    errors = [(part, e) for part, r in results.items() for e in r.errors]
    if errors:
        out.append("### Errors in this run")
        out.append("\n".join(f"* `{part}`: {cell(scrub(e.strip()[-600:]))}" for part, e in errors))
    else:
        out.append("No part reported an error.")
    return "\n\n".join(x for x in out if x) + "\n"


def write_block(doc: Path, block_text: str) -> None:
    """Put ``block_text`` between this script's markers in ``doc``, keeping everything else;
    without the markers the block goes at the very top. A file holding only one marker (or the
    end before the begin) is left alone with an error."""
    text = doc.read_text("utf-8") if doc.exists() else ""
    block = f"{BEGIN_MARK}\n\n{block_text.strip()}\n\n{END_MARK}"
    begin, end = text.find(BEGIN_MARK), text.find(END_MARK)
    if begin >= 0 and end > begin:
        text = text[:begin] + block + text[end + len(END_MARK) :]
    elif begin >= 0 or end >= 0:
        raise SystemExit(
            f"{doc} holds only one of measure_m6.py's markers, or the end before the begin: "
            "fix the file by hand"
        )
    else:
        text = block + "\n" + (f"\n{text}" if text else "")
    doc.parent.mkdir(parents=True, exist_ok=True)
    doc.write_text(text, encoding="utf-8", newline="\n")


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.part is not None:
        return child_main(args)
    if args.render_only:
        return render_only(args)
    return parent_main(args)


if __name__ == "__main__":
    raise SystemExit(main())
