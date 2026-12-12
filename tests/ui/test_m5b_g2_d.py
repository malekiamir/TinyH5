"""Gate 2 (d) of the Milestone 5b contract (section 9): ``SettingsDialog`` + ``SettingsApplier``
on a live ``MemoryBudget`` with a filled block cache (2 GiB -> 256 MiB <= 50 ms, 8.4) and a cache
move through the real ``PlotService`` (3.5.2, 3.5.3, rule 71-73, 5.3).

The services are the app's own (``app.build_services``: thread-mode I/O with the default
``IoContext`` and its plot cache in ``AppPaths.cache_dir / "pyramids"``, the spawned worker, the
budget bridge). :class:`LiveTargets` is ``SettingsTargets`` as the window implements it (W3-A,
4.4.3): ``set_budget_total`` calls ``MemoryBudget.set_total`` on the UI thread (rule 73), the
cache folder goes through ``PlotService.check_cache_dir`` / ``set_cache_root`` (and
``StatsService.set_cache_root``), ``PlotService.cacheDirChecked`` and ``cacheInfo`` go to the
applier. Every value is committed the way a user commits it in the dialog (typing and Return).

* **Budget:** the I/O thread's real ``BlockCache`` (the ``IoContext``'s Slicer) is filled to its
  limit at 2 GiB with touched 1 MiB blocks (as [ST1]); Return on 256 MB in the Memory page
  trims it synchronously on the UI thread. Five repeats (M4 rule 44: ``gc.collect`` +
  ``gc.freeze``, median asserted, max reported) of ``set_total`` alone and of the whole commit;
  after each: the total, the trimmed account, the stored value, no "uses more" warning (the
  use is measured after the trim), the usage line and the accounts table. Then the worker's
  PING ``budget_total`` equals the worker share, the gauge's bridge shows the total, and
  Automatic / 1 GiB follow.
* **Cache folder:** a move with committed files in the old root (the files deleted, the user's
  own file kept, "Moved. … ({freed})" with the bytes really freed, both services' former roots,
  the I/O context's root, the size line), then five moves between empty folders timed from
  Return to "Moved." (8.4: <= 500 ms), refusals (a file, the cache's own ``pyramids`` folder),
  the current folder (nothing moves), Use Default (back to a former root), and a folder of the
  user's that the cache leaves again (only its ``pyramids`` subfolder goes).
* **Cap and Clear:** a lower cap evicts at once (``op="evict"``) and Clear Cache… frees the rest
  ("Cleared {freed}.").
* **Adversarial (rule 71, 3.5.2, 3.5.3):** leaving the budget field without an edit keeps
  Automatic; the applier acts only on the answer to its own folder check while the window's
  start-time check of a stored folder on a slow volume is still running on the I/O thread
  (both go through the one ``PlotService.check_cache_dir``); other spellings of the current
  folder (case, trailing separator, ``.``/``..``, a symlink) move nothing and delete nothing;
  a move into a folder holding an earlier session's cache keeps that cache and shows its size.

Machine numbers are printed with a ``G2D`` prefix (run with ``-s``) and recorded as properties.
"""

from __future__ import annotations

import gc
import os
import platform
import statistics
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import shiboken6
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QAbstractButton,
    QLabel,
    QLineEdit,
    QListWidget,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QSpinBox,
    QTableWidget,
    QWidget,
)
from pytestqt.qtbot import QtBot

from tests.timing import strict, ui_limit
from tinyh5.core.blockcache import ENTRY_OVERHEAD, BlockKey
from tinyh5.core.budget import BLOCK_CACHE, WORKER, BudgetSnapshot, MemoryBudget, default_total
from tinyh5.core.sysmem import memory_ceiling_bytes
from tinyh5.core.util import GiB, MiB
from tinyh5.services import plot_jobs
from tinyh5.services.cells import NumberFormat
from tinyh5.services.io_context import IoContext
from tinyh5.services.paths import AppPaths
from tinyh5.services.plot_cache import CACHE_SUBDIR, CacheDirCheck, check_cache_dir
from tinyh5.services.plot_types import CacheInfo
from tinyh5.services.preferences import (
    CACHE_FILE_TEXT,
    CACHE_INSIDE_TEXT,
    budget_bounds,
    budget_warning,
    mb_text,
)
from tinyh5.services.requests import Outcome, Priority
from tinyh5.services.settings import Preference, Settings
from tinyh5.services.worker_protocol import WOp, WReply
from tinyh5.ui.settings.apply import SettingsApplier, SettingsTargets
from tinyh5.ui.settings.dialog import (
    CACHE_CLEARED_TEXT,
    CACHE_MOVED_TEXT,
    CACHE_USAGE_TEXT,
    MEMORY_USAGE_TEXT,
    SettingsDialog,
)

pytestmark = pytest.mark.gui

WAIT_MS = 60_000
TOTAL_HI = 2 * GiB
TOTAL_LO = 256 * MiB
#: One cached block: 1 MiB of float64, touched (np.ones), as ST1 filled the cache.
BLOCK_BYTES = 1 * MiB
#: M4 rule 44: the median of at least five repeats.
REPEATS = 5
#: 8.4: Budget change (set_total, UI thread), 2 GiB -> 256 MiB with a full block cache.
SET_TOTAL_LIMIT_MS = 50.0
#: 8.4: Cache folder move, an empty cache, from Return to "Moved.".
MOVE_LIMIT_MS = 500.0
#: F3: the worker's budget follows within 1 s, the gauge within 1.2 s.
WORKER_FOLLOW_MS = 1_000
GAUGE_FOLLOW_MS = 1_200
_IO_VIEW = ("gate2d", 0)


def _note(record: Callable[[str, object], None], name: str, value: object) -> None:
    record(name, value)
    print(f"G2D {name}: {value}")  # noqa: T201  (machine numbers for the gate's notes)


def _machine() -> str:
    try:
        import subprocess

        swap = subprocess.run(
            ["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True, check=False
        ).stdout.strip()
    except OSError:
        swap = "?"
    try:
        load: object = os.getloadavg()
    except (AttributeError, OSError):  # Windows has no load average
        load = "n/a"
    return f"swap [{swap}], load {load}"


def _maxrss_mb() -> float:
    """This process's peak resident set in MB: ``ru_maxrss`` (bytes on macOS, KiB on Linux), or
    the peak working set on Windows, which has no ``resource`` module."""
    try:
        import resource
    except ImportError:  # Windows
        import psutil

        info = psutil.Process().memory_info()
        return float(getattr(info, "peak_wset", info.rss)) / MiB
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / MiB if platform.system() == "Darwin" else rss / 1024


# ---------------------------------------------------------------------------------- targets
class LiveTargets:
    """``SettingsTargets`` as the main window implements it (4.4.3, 3.5), on the real services
    of ``build_services``. ``set_budget_total`` times ``MemoryBudget.set_total`` alone."""

    def __init__(self, services: Any) -> None:
        self.services = services
        self.budget: MemoryBudget = services.budget
        self.set_total_ms: list[float] = []
        self.totals: list[int] = []
        self.calls: list[tuple[str, object]] = []

    def args(self, name: str) -> list[object]:
        return [a for n, a in self.calls if n == name]

    def set_budget_total(self, nbytes: int | None) -> None:
        total = nbytes if nbytes else default_total()
        t0 = time.perf_counter()
        self.budget.set_total(total)
        self.set_total_ms.append((time.perf_counter() - t0) * 1000.0)
        self.totals.append(total)

    def budget_snapshot(self) -> BudgetSnapshot:
        return self.budget.snapshot()

    def memory_ceiling(self) -> int:
        return memory_ceiling_bytes()

    def set_theme(self, pref: Preference) -> None:
        self.calls.append(("set_theme", pref))

    def set_number_format(self, fmt: NumberFormat) -> None:
        self.calls.append(("set_number_format", fmt))

    def set_prefetch_screens(self, n: int) -> None:
        self.calls.append(("set_prefetch_screens", n))

    def set_cache_cap(self, nbytes: int) -> None:
        self.calls.append(("set_cache_cap", nbytes))
        self.services.plot.set_cache_cap(nbytes)

    def check_cache_dir(self, path: str) -> None:
        self.calls.append(("check_cache_dir", path))
        self.services.plot.check_cache_dir(path)

    def set_cache_dir(self, path: str | None) -> None:
        self.calls.append(("set_cache_dir", path))
        folder = Path(path) if path is not None else Path(self.default_cache_dir())
        root = folder / CACHE_SUBDIR
        self.services.plot.set_cache_root(root)
        self.services.stats.set_cache_root(root)

    def clear_cache(self) -> None:
        self.calls.append(("clear_cache", None))
        self.services.plot.clear_cache()

    def request_cache_size(self) -> None:
        self.calls.append(("request_cache_size", None))
        self.services.plot.cache_info()

    def default_cache_dir(self) -> str:
        return str(self.services.paths.cache_dir)


# ---------------------------------------------------------------------------------- rig
@dataclass
class Live:
    qtbot: QtBot
    services: Any
    settings: Settings
    targets: LiveTargets
    applier: SettingsApplier
    dialog: SettingsDialog
    window: QMainWindow
    infos: list[tuple[float, CacheInfo, str]] = field(default_factory=list)
    checks: list[CacheDirCheck] = field(default_factory=list)
    #: ``time.perf_counter()`` when the last Return was sent
    last_return: float = 0.0

    @property
    def budget(self) -> MemoryBudget:
        return self.targets.budget

    def w(self, kind: type[Any], name: str) -> Any:
        found = self.dialog.findChild(kind, name)
        assert found is not None, name
        return found

    def label(self, name: str) -> QLabel:
        found: QLabel = self.w(QLabel, name)
        return found

    def type_into(self, widget: QWidget, text: str, *, frozen: bool = False) -> float:
        """Select all, type ``text``, then Return (timed, ms; with ``frozen`` the collector is
        collected and frozen around it, M4 rule 44); then the focus moves away (a second commit
        attempt, which must apply nothing)."""
        widget.setFocus(Qt.FocusReason.OtherFocusReason)
        self.qtbot.waitUntil(widget.hasFocus, timeout=WAIT_MS)
        edit = widget.lineEdit() if isinstance(widget, QSpinBox) else widget
        assert isinstance(edit, QLineEdit)
        edit.selectAll()
        QTest.keyClicks(widget, text)
        if frozen:
            gc.collect()
            gc.freeze()
        try:
            t0 = self.last_return = time.perf_counter()
            QTest.keyClick(widget, Qt.Key.Key_Return)
            ms = (time.perf_counter() - t0) * 1000.0
        finally:
            if frozen:
                gc.unfreeze()
        self.w(QListWidget, "settingsPages").setFocus(Qt.FocusReason.OtherFocusReason)
        return ms

    def run_io(self, job: Callable[[IoContext, Any], object], label: str) -> object:
        """Run ``job`` on the I/O thread (VISIBLE) and wait for its value."""
        box: list[Outcome] = []
        self.services.io.submit(Priority.VISIBLE, _IO_VIEW, job, box.append, label=label)
        self.qtbot.waitUntil(lambda: bool(box), timeout=WAIT_MS)
        out = box[-1]
        assert out.ok, out.error
        return out.value

    def settle(self) -> None:
        """Every I/O job submitted so far has run and been delivered."""
        io = self.services.io
        for _ in range(3):
            self.qtbot.waitUntil(
                lambda: io.pending_count() == 0 and io.busy() is None, timeout=WAIT_MS
            )
            self.qtbot.wait(20)

    def ops_since(self, start: int) -> list[str]:
        return [info.op for _, info, _ in self.infos[start:]]

    def ping_worker_budget(self) -> int:
        got: list[WReply] = []
        self.services.worker.submit(
            WOp.PING, file_path="", file_key=(0, 0, 0, 0), on_reply=got.append
        )
        self.qtbot.waitUntil(lambda: bool(got), timeout=WAIT_MS)
        reply = got[-1]
        assert reply.ok, reply.error
        value = reply.value
        assert isinstance(value, dict)
        return int(value["budget_total"])


@pytest.fixture
def live(  # noqa: PLR0917  (pytest fixtures arrive as positional arguments)
    qtbot: QtBot,
    qapp: Any,
    app_paths: AppPaths,
    settings: Settings,
    icons_theme: Any,
    app_runtime: None,
) -> Iterator[Live]:
    from tinyh5.app import build_services

    del qapp, app_runtime
    budget = MemoryBudget(TOTAL_HI)
    services = build_services(
        budget, app_paths, start_worker=True, check_payloads=True, settings=settings
    )
    window = QMainWindow()
    qtbot.addWidget(window)
    window.resize(900, 700)
    window.show()
    qtbot.waitExposed(window)
    live_targets = LiveTargets(services)
    targets: SettingsTargets = live_targets  # mypy: the window's interface (4.4.3)
    applier = SettingsApplier(settings, targets, window)
    services.plot.cacheDirChecked.connect(applier.cache_dir_checked)
    services.plot.cacheInfo.connect(applier.cache_info_received)
    dialog = SettingsDialog(applier, settings, icons_theme.icons, window)
    rig = Live(qtbot, services, settings, live_targets, applier, dialog, window)
    message = dialog.findChild(QLabel, "cacheFolderMessage")
    assert message is not None

    def on_info(info: object) -> None:  # connected after the dialog's own slot: sees its text
        if isinstance(info, CacheInfo):
            rig.infos.append((time.perf_counter(), info, message.text()))

    def on_check(check: object) -> None:
        if isinstance(check, CacheDirCheck):
            rig.checks.append(check)

    applier.cacheInfo.connect(on_info)
    applier.cacheDirChecked.connect(on_check)
    dialog.show()
    qtbot.waitExposed(dialog)
    dialog.activateWindow()
    qtbot.waitUntil(dialog.isActiveWindow, timeout=WAIT_MS)
    qtbot.waitUntil(lambda: services.worker.state == "ready", timeout=WAIT_MS)
    try:
        yield rig
    finally:
        dialog.release()
        dialog.close()
        services.plot.cacheDirChecked.disconnect(applier.cache_dir_checked)
        services.plot.cacheInfo.disconnect(applier.cache_info_received)
        shiboken6.delete(dialog)
        assert services.shutdown(2.0), "the I/O thread did not stop within 2 s"


# ---------------------------------------------------------------------------------- budget
def _fill_block_cache(ctx: IoContext, token: Any, *, base: int) -> int:
    """Fill the I/O context's block cache to its limit with touched 1 MiB blocks (I/O
    thread); the bytes it then holds."""
    del token
    cache = ctx.slicer.cache
    limit = ctx.budget.limit(BLOCK_CACHE)
    cost = BLOCK_BYTES + ENTRY_OVERHEAD
    i = 0
    while cache.bytes_used + cost <= limit:
        block = np.ones(BLOCK_BYTES // 8, dtype=np.float64)
        key = BlockKey(("gate2d-fill", base), "/fill", (i,), (i + 1,), None, repr(block.dtype), 0)
        if not cache.put(key, block):
            break
        i += 1
    return int(cache.bytes_used)


def _cell(table: QTableWidget, row: int, column: int) -> str:
    item = table.item(row, column)
    assert item is not None, (row, column)
    return item.text()


def _cache_bytes(ctx: IoContext, token: Any) -> int:
    del token
    return int(ctx.slicer.cache.bytes_used)


def test_a_budget_change_from_2_gib_to_256_mib_with_a_full_block_cache(
    live: Live, record_property: Callable[[str, object], None], monkeypatch: pytest.MonkeyPatch
) -> None:
    budget = live.budget
    shares: list[object] = []  # rule 73: no code path calls set_shares
    monkeypatch.setattr(budget, "set_shares", shares.append)
    ceiling = memory_ceiling_bytes()
    _lo, hi = budget_bounds(ceiling)
    assert hi >= TOTAL_HI, f"2 GiB is outside this computer's budget bounds (up to {hi:,})"
    _note(record_property, "machine_before", _machine())
    live.dialog.show_page("memory")
    spin: QSpinBox = live.w(QSpinBox, "budgetSpin")
    message = live.label("budgetMessage")
    usage = live.label("budgetUsage")
    table: QTableWidget = live.w(QTableWidget, "memoryAccounts")
    cost = BLOCK_BYTES + ENTRY_OVERHEAD
    set_ms: list[float] = []
    commit_ms: list[float] = []
    freed: list[int] = []
    for rep in range(REPEATS):
        before = len(live.targets.totals)
        live.type_into(spin, str(TOTAL_HI // MiB))
        assert live.targets.totals[before:] == [TOTAL_HI]  # one commit (rule 71)
        assert budget.total == TOTAL_HI
        assert live.settings.budget_bytes() == TOTAL_HI
        limit_hi = budget.limit(BLOCK_CACHE)
        filled = live.run_io(partial(_fill_block_cache, base=rep), "gate2d fill")
        assert isinstance(filled, int)
        assert limit_hi - cost < filled <= limit_hi, (filled, limit_hi)
        assert budget.used(BLOCK_CACHE) == filled

        ms = live.type_into(spin, str(TOTAL_LO // MiB), frozen=True)
        assert live.targets.totals[before + 1 :] == [TOTAL_LO]  # one commit, focus-out none
        commit_ms.append(ms)
        set_ms.append(live.targets.set_total_ms[-1])
        assert budget.total == TOTAL_LO
        assert live.settings.budget_bytes() == TOTAL_LO
        limit_lo = budget.limit(BLOCK_CACHE)
        held = budget.used(BLOCK_CACHE)
        # the listener trimmed the cache on the UI thread, inside set_total, to its new limit
        assert held <= limit_lo, (held, limit_lo)
        assert held > limit_lo - cost, (held, limit_lo)  # only what had to go went
        assert live.run_io(_cache_bytes, "gate2d cache bytes") == held
        freed.append(filled - held)
        snapshot = budget.snapshot()
        assert snapshot.used < TOTAL_LO
        # the dialog judged the use after the trim: no "TinyH5 uses … now" warning
        assert budget_warning(TOTAL_LO, ceiling, snapshot.used) is None
        assert message.isHidden(), message.text()
        assert usage.text() == MEMORY_USAGE_TEXT.format(
            used=mb_text(snapshot.used), total=mb_text(TOTAL_LO)
        )
        row = 0  # "Block cache" (core.budget.ACCOUNTS order)
        assert _cell(table, row, 0) == "Block cache"
        assert _cell(table, row, 1) == mb_text(limit_lo)
        assert _cell(table, row, 2) == mb_text(held)
    _note(record_property, "machine_after", _machine())
    _note(record_property, "maxrss_mb", round(_maxrss_mb(), 1))
    _note(record_property, "freed_mib", [round(f / MiB, 1) for f in freed])
    _note(record_property, "set_total_ms", [round(x, 2) for x in set_ms])
    _note(record_property, "commit_ms", [round(x, 2) for x in commit_ms])
    _note(
        record_property,
        "set_total_median_max_ms",
        (round(statistics.median(set_ms), 2), round(max(set_ms), 2)),
    )
    _note(
        record_property,
        "commit_median_max_ms",
        (round(statistics.median(commit_ms), 2), round(max(commit_ms), 2)),
    )
    _note(record_property, "strict", strict())

    # F3: the worker's budget and the gauge follow
    t0 = time.perf_counter()
    assert live.ping_worker_budget() == budget.limit(WORKER)
    assert (time.perf_counter() - t0) * 1000.0 <= ui_limit(WORKER_FOLLOW_MS)
    bridge = live.services.bridge
    live.qtbot.waitUntil(
        lambda: bridge.latest().total == TOTAL_LO, timeout=int(ui_limit(GAUGE_FOLLOW_MS))
    )

    assert statistics.median(set_ms) <= ui_limit(SET_TOTAL_LIMIT_MS), set_ms
    assert statistics.median(commit_ms) <= ui_limit(SET_TOTAL_LIMIT_MS), commit_ms

    # Automatic, then 1 GiB (F3's third total): applied, stored, the spin follows
    auto: QRadioButton = live.w(QRadioButton, "budgetAutomatic")
    auto.click()
    assert budget.total == default_total()
    assert live.settings.budget_bytes() == 0
    assert spin.value() == default_total() // MiB
    live.type_into(spin, str(GiB // MiB))
    assert budget.total == GiB
    assert live.settings.budget_bytes() == GiB
    assert live.w(QRadioButton, "budgetCustom").isChecked()
    assert live.ping_worker_budget() == budget.limit(WORKER)
    assert shares == []


# ---------------------------------------------------------------------------------- cache
def _cache_file(folder: Path, n: int, size: int, mtime: float | None = None) -> Path:
    """A committed cache file of the plot cache's name pattern."""
    path = folder / f"{n:016x}-{n:024x}.pyr"
    path.write_bytes(os.urandom(size))
    if mtime is not None:
        os.utime(path, (mtime, mtime))
    return path


def _context_root(ctx: IoContext, token: Any) -> str:
    del token
    root = ctx.cache_root
    return "" if root is None else str(root)


def _usage_text(nbytes: int, files: int) -> str:
    text = CACHE_USAGE_TEXT.format(size=mb_text(nbytes), n=files)
    return text.replace(" 1 files", " 1 file")


def _moved(freed: int) -> str:
    return CACHE_MOVED_TEXT.format(freed=mb_text(freed))


def _moved_shown(live: Live, start: int) -> bool:
    return any(text.startswith("Moved.") for _, _, text in live.infos[start:])


def _moved_and_cleared(live: Live, start: int) -> bool:
    return live.ops_since(start) == ["set_root", "clear_root"]


def test_a_cache_move_through_the_real_plot_service(
    live: Live, tmp_path: Path, record_property: Callable[[str, object], None]
) -> None:
    plot = live.services.plot
    stats = live.services.stats
    default = Path(live.targets.default_cache_dir())
    old_root = default / CACHE_SUBDIR
    assert live.run_io(_context_root, "gate2d root") == str(old_root)
    old_root.mkdir(parents=True, exist_ok=True)
    files = [_cache_file(old_root, i + 1, size) for i, size in enumerate((MiB, 2 * MiB, MiB // 2))]
    total = sum(f.stat().st_size for f in files)
    notes = old_root / "notes.txt"  # the user's own file in the cache folder: never deleted
    notes.write_text("mine", encoding="utf-8")

    live.dialog.show_page("cache")
    usage = live.label("cacheUsage")
    live.qtbot.waitUntil(lambda: usage.text() == _usage_text(total, 3), timeout=WAIT_MS)
    field_: QLineEdit = live.w(QLineEdit, "cacheFolder")
    message = live.label("cacheFolderMessage")
    warning = live.label("cacheFolderWarning")
    assert field_.text() == str(default)

    # 1. a move away from a cache holding three committed files
    target = tmp_path / "moved cache"
    start = len(live.infos)
    live.type_into(field_, str(target))
    assert live.targets.args("check_cache_dir") == [str(target)]  # once: Return, focus out
    assert message.text() == "Checking the folder…"
    live.qtbot.waitUntil(
        lambda: live.ops_since(start) == ["set_root", "clear_root"], timeout=WAIT_MS
    )
    live.settle()
    assert live.ops_since(start) == ["set_root", "clear_root"]
    (check,) = live.checks
    assert check.ok
    assert not check.same
    assert check.path == os.path.realpath(target)
    assert live.targets.args("set_cache_dir") == [check.path]
    assert live.settings.cache_dir() == str(target)
    assert message.text() == _moved(total), message.text()
    assert warning.text() == (check.warning or "")
    assert not any(f.exists() for f in files)
    assert notes.read_text(encoding="utf-8") == "mine"  # kept, so the folder stays too
    new_root = Path(check.path) / CACHE_SUBDIR  # created by the first write into it
    assert Path(check.path).is_dir()  # the check created the chosen folder
    assert live.run_io(_context_root, "gate2d root") == str(new_root)
    assert plot.former_roots() == (old_root,)
    assert stats.former_roots() == (old_root,)
    assert usage.text() == _usage_text(0, 0)

    # 2. five moves between empty folders, timed from Return to "Moved." (8.4)
    move_ms: list[float] = []
    previous_root = new_root
    for k in range(REPEATS):
        folder = tmp_path / f"empty {k}"
        start = len(live.infos)
        live.type_into(field_, str(folder))
        live.qtbot.waitUntil(partial(_moved_shown, live, start), timeout=WAIT_MS)
        first = next(t for t, _, text in live.infos[start:] if text.startswith("Moved."))
        move_ms.append((first - live.last_return) * 1000.0)
        live.qtbot.waitUntil(partial(_moved_and_cleared, live, start), timeout=WAIT_MS)
        live.settle()
        assert message.text() == _moved(0)
        assert not previous_root.exists()  # an empty former root is removed
        assert previous_root.parent.is_dir()  # its parent (the user's choice) stays
        previous_root = Path(os.path.realpath(folder)) / CACHE_SUBDIR
        assert live.run_io(_context_root, "gate2d root") == str(previous_root)
        assert live.settings.cache_dir() == str(folder)
    _note(record_property, "machine", _machine())
    _note(record_property, "move_ms", [round(x, 2) for x in move_ms])
    _note(
        record_property,
        "move_median_max_ms",
        (round(statistics.median(move_ms), 2), round(max(move_ms), 2)),
    )

    # 3. refusals: a file, the cache's own pyramids folder; nothing moves, nothing is stored
    current_root = previous_root
    stored = live.settings.cache_dir()
    moves = len(live.targets.args("set_cache_dir"))
    a_file = tmp_path / "a file.txt"
    a_file.write_text("x", encoding="utf-8")
    for typed, problem in ((a_file, CACHE_FILE_TEXT), (current_root, CACHE_INSIDE_TEXT)):
        n = len(live.checks)
        live.type_into(field_, str(typed))
        live.qtbot.waitUntil(lambda: len(live.checks) == n + 1, timeout=WAIT_MS)  # noqa: B023
        assert not live.checks[-1].ok
        assert message.text() == problem
        assert live.settings.cache_dir() == stored
        assert len(live.targets.args("set_cache_dir")) == moves
        assert live.run_io(_context_root, "gate2d root") == str(current_root)

    # 4. the current folder again: stored, nothing moves, no message
    n = len(live.checks)
    current_folder = str(current_root.parent)
    live.type_into(field_, current_folder)
    live.qtbot.waitUntil(lambda: len(live.checks) == n + 1, timeout=WAIT_MS)
    assert live.checks[-1].ok
    assert live.checks[-1].same
    assert message.isHidden()
    assert len(live.targets.args("set_cache_dir")) == moves
    assert live.settings.cache_dir() == current_folder

    # 5. a folder of the user's: the cache uses its pyramids subfolder and leaves the rest
    mine = tmp_path / "my documents"
    mine.mkdir()
    keep = mine / "keep.txt"
    keep.write_text("keep", encoding="utf-8")
    lookalike = _cache_file(mine, 0xABC, 1024)  # a cache-named file outside pyramids
    start = len(live.infos)
    live.type_into(field_, str(mine))
    live.qtbot.waitUntil(
        lambda: live.ops_since(start) == ["set_root", "clear_root"], timeout=WAIT_MS
    )
    live.settle()
    mine_root = Path(os.path.realpath(mine)) / CACHE_SUBDIR
    assert live.run_io(_context_root, "gate2d root") == str(mine_root)
    mine_root.mkdir(exist_ok=True)
    resident = _cache_file(mine_root, 0xDEF, 4096)  # a commit made while it is the cache

    # 6. Use Default: back to the first (former) root; the user's folder keeps its own files
    start = len(live.infos)
    default_button: QPushButton = live.w(QPushButton, "cacheDefault")
    default_button.click()
    live.qtbot.waitUntil(
        lambda: live.ops_since(start) == ["set_root", "clear_root"], timeout=WAIT_MS
    )
    live.settle()
    assert live.settings.cache_dir() == ""
    assert live.targets.args("set_cache_dir")[-1] is None
    assert live.run_io(_context_root, "gate2d root") == str(old_root)
    assert message.text() == _moved(4096)
    assert not resident.exists()
    assert not mine_root.exists()
    assert keep.read_text(encoding="utf-8") == "keep"
    assert lookalike.is_file()  # only the pyramids subfolder is the cache's
    assert notes.read_text(encoding="utf-8") == "mine"
    assert old_root not in plot.former_roots()
    assert old_root not in stats.former_roots()
    assert mine_root in plot.former_roots()
    assert field_.text() == str(default)
    assert not list(tmp_path.rglob(".tinyh5-write-test-*"))

    assert statistics.median(move_ms) <= ui_limit(MOVE_LIMIT_MS), move_ms


def test_a_lower_cap_evicts_at_once_and_clear_cache_frees_the_rest(live: Live) -> None:
    default = Path(live.targets.default_cache_dir())
    root = default / CACHE_SUBDIR
    root.mkdir(parents=True, exist_ok=True)
    now = time.time()
    files = [_cache_file(root, i + 1, MiB, mtime=now - 300 + 60 * i) for i in range(3)]
    live.dialog.show_page("cache")
    usage = live.label("cacheUsage")
    live.qtbot.waitUntil(lambda: usage.text() == _usage_text(3 * MiB, 3), timeout=WAIT_MS)

    start = len(live.infos)
    cap: QSpinBox = live.w(QSpinBox, "cacheCap")
    live.type_into(cap, "1")
    assert live.targets.args("set_cache_cap") == [MiB]
    assert live.settings.cache_cap_bytes() == MiB
    live.qtbot.waitUntil(lambda: "evict" in live.ops_since(start), timeout=WAIT_MS)
    live.settle()
    assert [f.exists() for f in files] == [False, False, True]  # least recently used first
    assert usage.text() == _usage_text(MiB, 1)

    live.w(QPushButton, "cacheClear").click()
    box = live.dialog.findChild(QMessageBox, "clearCacheConfirmation")
    assert box is not None
    live.qtbot.waitUntil(box.isVisible, timeout=WAIT_MS)
    assert box.informativeText() == (
        f"This deletes {mb_text(MiB)} of cached pyramids and statistics. Large columns are "
        "scanned again when next plotted."
    )
    clear = next(b for b in box.findChildren(QAbstractButton) if b.text() == "Clear Cache")
    start = len(live.infos)
    clear.click()
    live.qtbot.waitUntil(lambda: "clear" in live.ops_since(start), timeout=WAIT_MS)
    live.settle()
    assert not files[2].exists()
    assert live.label("cacheClearMessage").text() == CACHE_CLEARED_TEXT.format(freed=mb_text(MiB))
    assert usage.text() == _usage_text(0, 0)


# ---------------------------------------------------------------------------------- adversarial
def _leave(live: Live, widget: QWidget, *, tab: bool) -> None:
    """Put the focus in ``widget`` and take it away again without typing (Tab, or a click
    elsewhere), then let queued signals run."""
    widget.setFocus(Qt.FocusReason.OtherFocusReason)
    live.qtbot.waitUntil(widget.hasFocus, timeout=WAIT_MS)
    if tab:
        QTest.keyClick(widget, Qt.Key.Key_Tab)
    else:
        live.w(QListWidget, "settingsPages").setFocus(Qt.FocusReason.MouseFocusReason)
    live.qtbot.waitUntil(lambda: not widget.hasFocus(), timeout=WAIT_MS)
    live.qtbot.wait(20)


def _page_size_shown(live: Live) -> None:
    """The Cache page's own size request (sent when it is shown) has answered."""
    live.qtbot.waitUntil(lambda: "size" in live.ops_since(0), timeout=WAIT_MS)
    live.settle()


def test_leaving_the_budget_field_without_an_edit_keeps_automatic(live: Live) -> None:
    """Rule 71 and 3.5.2: only a committed edit applies a value. A user back on Automatic who
    tabs through the Memory page (or clicks into the budget field and away) changes nothing:
    the stored value stays 0 (automatic), Automatic stays checked, ``set_budget_total`` is not
    called and the live budget keeps its total."""
    live.dialog.show_page("memory")
    spin: QSpinBox = live.w(QSpinBox, "budgetSpin")
    auto: QRadioButton = live.w(QRadioButton, "budgetAutomatic")
    live.type_into(spin, str(GiB // MiB))  # a custom total first, as a user would have
    assert live.settings.budget_bytes() == GiB
    auto.click()  # back to Automatic
    assert live.settings.budget_bytes() == 0
    assert auto.isChecked()
    total = live.budget.total
    assert total == default_total()
    calls = len(live.targets.totals)
    for tab in (True, False):
        _leave(live, spin, tab=tab)
        assert live.targets.totals[calls:] == [], (
            "leaving the budget field without an edit applied a total",
            live.targets.totals[calls:],
            live.settings.budget_bytes(),
        )
        assert live.settings.budget_bytes() == 0, live.settings.budget_bytes()
        assert auto.isChecked()
        assert not live.w(QRadioButton, "budgetCustom").isChecked()
        assert live.budget.total == total


def test_folders_committed_while_a_slow_check_runs_end_in_the_last_one(
    live: Live,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    record_property: Callable[[str, object], None],
) -> None:
    """3.5.3 and rule 71 on the real ``PlotService``: at start the window checks a stored folder
    through the same ``check_cache_dir`` the applier uses. That folder is
    on a slow volume, so its check is still running on the I/O thread when the user commits a
    folder in the dialog and then, before any answer, another one. The applier acts only on
    an answer to its own latest request: the first choice is never stored or moved to, the
    second is checked, stored and moved to once, and the dialog reports only that folder.

    The start-time check has its own coalescing key (``create_parents=False``) and every
    answer carries its ``requested`` text (gate 2's fix of review finding 4), so the window
    still gets its start-time answer and the applier never takes it for its own; the window's
    start-time logic is wave 3's. (Before the fix the I/O queue's coalescing dropped the
    start-time answer, even while its job ran.)"""
    stored = tmp_path / "stored folder on a slow volume"
    stored.mkdir()
    first = tmp_path / "first choice"
    second = tmp_path / "second choice"
    real_check = check_cache_dir  # what plot_jobs calls
    inside = threading.Event()
    release = threading.Event()

    def slow_volume(
        path: str, current_root: str | None, *, create_parents: bool = True
    ) -> CacheDirCheck:
        if path == str(stored):
            inside.set()
            release.wait(WAIT_MS / 1000)
        return real_check(path, current_root, create_parents=create_parents)

    monkeypatch.setattr(plot_jobs, "check_cache_dir", slow_volume)
    plot = live.services.plot
    window_answers: list[CacheDirCheck] = []  # the window's own slot for its start-time check
    plot.cacheDirChecked.connect(window_answers.append)
    try:
        live.dialog.show_page("cache")
        _page_size_shown(live)
        field_: QLineEdit = live.w(QLineEdit, "cacheFolder")
        message = live.label("cacheFolderMessage")
        default_root = Path(live.targets.default_cache_dir()) / CACHE_SUBDIR
        assert live.run_io(_context_root, "gate2d root") == str(default_root)
        plot.check_cache_dir(str(stored), create_parents=False)  # the window, at start
        assert inside.wait(WAIT_MS / 1000), "the start-time check did not start"
        start = len(live.infos)
        live.type_into(field_, str(first))  # the user, while that check still runs
        assert message.text() == "Checking the folder…"
        live.type_into(field_, str(second))  # and again, before any answer
        assert message.text() == "Checking the folder…"
        assert live.checks == []
        release.set()
        live.qtbot.waitUntil(lambda: bool(live.checks), timeout=WAIT_MS)
        live.qtbot.waitUntil(partial(_moved_and_cleared, live, start), timeout=WAIT_MS)
        live.settle()
        got = {
            "checks sent": live.targets.args("check_cache_dir"),
            "applier answers": [c.path for c in live.checks],
            "set_cache_dir": live.targets.args("set_cache_dir"),
            "stored": live.settings.cache_dir(),
            "cache root": live.run_io(_context_root, "gate2d root"),
            "ops": live.ops_since(start),
        }
        want = {
            "checks sent": [str(first), str(second)],
            "applier answers": [os.path.realpath(second)],
            "set_cache_dir": [os.path.realpath(second)],
            "stored": str(second),
            "cache root": str(Path(os.path.realpath(second)) / CACHE_SUBDIR),
            "ops": ["set_root", "clear_root"],
        }
        assert got == want
        assert message.text() == _moved(0)
        assert plot.former_roots() == (default_root,)
        record_property("window_answers", [c.path for c in window_answers])
        assert [c.requested for c in window_answers] == [str(stored), str(first), str(second)]
        assert window_answers[0].path == os.path.realpath(stored)
    finally:
        release.set()
        plot.cacheDirChecked.disconnect(window_answers.append)


def test_other_spellings_of_the_current_folder_move_nothing(
    live: Live, tmp_path: Path, record_property: Callable[[str, object], None]
) -> None:
    """3.5.3: "inside" and "the same" compare real paths and the file system's identity. Typed
    as another spelling (case on this case-insensitive volume, a trailing separator, ``.`` and
    ``..``, a symlink), the current folder is ``same``: nothing moves, its committed cache file
    is kept, the root and the former roots are unchanged. Then a move into a folder that holds
    an earlier session's cache keeps that cache (only the folder left is cleared) and shows
    its size."""
    plot = live.services.plot
    live.dialog.show_page("cache")
    field_: QLineEdit = live.w(QLineEdit, "cacheFolder")
    message = live.label("cacheFolderMessage")
    usage = live.label("cacheUsage")
    _page_size_shown(live)
    here = tmp_path / "Cache Here"
    start = len(live.infos)
    live.type_into(field_, str(here))
    live.qtbot.waitUntil(partial(_moved_and_cleared, live, start), timeout=WAIT_MS)
    live.settle()
    root = Path(os.path.realpath(here)) / CACHE_SUBDIR
    assert live.run_io(_context_root, "gate2d root") == str(root)
    root.mkdir(exist_ok=True)
    committed = _cache_file(root, 0x51, 8192)
    former = plot.former_roots()
    moves = len(live.targets.args("set_cache_dir"))
    (tmp_path / "sub").mkdir()
    alias = tmp_path / "alias of the cache folder"
    alias.symlink_to(here, target_is_directory=True)
    case_changed = tmp_path / "cACHE hERE"
    case_insensitive = case_changed.is_dir()
    record_property("case_insensitive_volume", case_insensitive)
    spellings = [
        str(here) + os.sep,
        str(tmp_path) + f"{os.sep}.{os.sep}Cache Here",
        str(tmp_path / "sub") + f"{os.sep}..{os.sep}Cache Here",
        str(alias),
        *([str(case_changed)] if case_insensitive else []),
    ]
    for typed in spellings:
        n = len(live.checks)
        begin = len(live.infos)
        live.type_into(field_, typed)
        live.qtbot.waitUntil(lambda: len(live.checks) == n + 1, timeout=WAIT_MS)  # noqa: B023
        live.settle()
        check = live.checks[-1]
        assert check.ok, (typed, check)
        assert check.same, (typed, check)
        assert message.isHidden(), (typed, message.text())
        assert len(live.targets.args("set_cache_dir")) == moves, typed
        assert not {"set_root", "clear_root"} & set(live.ops_since(begin)), typed
        assert live.run_io(_context_root, "gate2d root") == str(root), typed
        assert committed.is_file(), f"{typed!r} deleted the current cache's file"
        assert plot.former_roots() == former, typed
        assert live.settings.cache_dir() == typed

    # a folder with an earlier session's cache: kept, and its size is shown
    earlier = tmp_path / "earlier session"
    earlier_root = earlier / CACHE_SUBDIR
    earlier_root.mkdir(parents=True)
    kept = [_cache_file(earlier_root, 0x60 + i, 4096 * (i + 1)) for i in range(2)]
    start = len(live.infos)
    live.type_into(field_, str(earlier))
    live.qtbot.waitUntil(partial(_moved_and_cleared, live, start), timeout=WAIT_MS)
    live.settle()
    assert live.run_io(_context_root, "gate2d root") == str(
        Path(os.path.realpath(earlier)) / CACHE_SUBDIR
    )
    assert all(f.is_file() for f in kept), "a move deleted the new folder's cache"
    assert not committed.exists()  # the folder left is cleared
    assert message.text() == _moved(8192)
    assert usage.text() == _usage_text(4096 + 8192, 2)
