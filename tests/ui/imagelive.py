"""A live Image tab for the Milestone 5a gate-3 tests: ``ImagePanel`` on the real
``ImageService``, ``BrowseService`` and a spawned worker (``app.build_services``: thread-mode
``IoService``, real ``WorkerClient``), as the window will wire it in wave 4.

:func:`live_rigs` is the body of a fixture: it yields a factory of :class:`LiveRig`\\ s and
shuts each one down after the test, checking that ``release()`` returned ``plot_buffers`` and
that the services stopped with nothing left in ``decoded_strings`` or ``read_scratch``.
``step_ms`` (``export_step_ms``) starts the worker with ``tests.services.child_slow``'s hook,
which slows every overview (export) step in the child, so a build or an export can be stopped,
restarted, cancelled or killed in the middle.

Thread: UI (the test's).
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from PySide6.QtWidgets import QVBoxLayout, QWidget
from pytestqt.qtbot import QtBot

from tests.services import child_slow
from tests.ui.conftest import kill_now
from tinyh5.core.budget import DECODED_STRINGS, PLOT_BUFFERS, READ_SCRATCH, MemoryBudget
from tinyh5.core.util import MiB
from tinyh5.services.image_service import ImageService
from tinyh5.services.io_context import IoContext
from tinyh5.services.settings import Settings
from tinyh5.ui.image.panel import ImagePanel
from tinyh5.ui.plot.runtime import PlotRuntime

WAIT_MS = 60_000
CHILD_HOOK_ENV = "TINYH5_CHILD_HOOK"


@dataclass
class LiveRig:
    """One live Image tab and its services."""

    qtbot: QtBot
    services: Any  # tinyh5.app.AppServices
    image: ImageService
    panel: ImagePanel
    budget: MemoryBudget
    runtime: PlotRuntime
    host: QWidget
    settings: Settings
    notices: list[str] = field(default_factory=list)
    picked: list[Any] = field(default_factory=list)
    exported: list[str] = field(default_factory=list)
    signals: dict[str, int] = field(default_factory=dict)
    ids: dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        p = self.panel
        p.noticeRequested.connect(self.notices.append)
        p.pixelPicked.connect(self.picked.append)
        p.exportFinished.connect(self.exported.append)
        for name in ("showDataRequested", "restartWorkerRequested", "showSummaryRequested"):
            getattr(p, name).connect(lambda *_a, n=name: self._count(n))

    def _count(self, name: str) -> None:
        self.signals[name] = self.signals.get(name, 0) + 1

    @property
    def c(self) -> Any:
        return self.panel.controller

    @property
    def canvas(self) -> Any:
        return self.panel.canvas()

    @property
    def worker(self) -> Any:
        return self.services.worker

    @property
    def tasks(self) -> Any:
        return self.services.tasks

    def wait(self, condition: Callable[[], bool], timeout: int = WAIT_MS) -> None:
        self.qtbot.waitUntil(condition, timeout=timeout)

    def file(self, path: Path | str) -> int:
        key = str(path)
        if key not in self.ids:
            browse = self.services.browse
            file_id: int = browse.open_file(key)
            self.wait(lambda: browse.file_info(file_id) is not None)
            self.ids[key] = file_id
        return self.ids[key]

    def show(self, path: Path | str, dataset: str) -> int:
        file_id = self.file(path)
        self.panel.show_dataset(file_id, dataset)
        return file_id

    def wait_phase(self, *phases: str, timeout: int = WAIT_MS) -> None:
        self.wait(lambda: self.c.phase in phases, timeout)

    def wait_page(self, name: str) -> None:
        self.wait(lambda: self.panel.state.state() == name)

    def settle(self) -> None:
        """Nothing left to map and no detail request in flight."""
        c = self.c
        self.wait(
            lambda: not c.mapping_pending() and "loading a sharper view" not in c.status_text()
        )

    def worker_pid(self) -> int:
        worker = self.worker
        self.wait(lambda: worker.state == "ready" and worker.pid is not None)
        pid: int = worker.pid
        return pid

    def kill_worker(self) -> int:
        """Kill the current child at once (``kill_now``); returns its pid."""
        pid = self.worker_pid()
        kill_now(pid)
        return pid

    def respawned(self, old: int) -> int:
        worker = self.worker
        self.wait(lambda: worker.state == "ready" and worker.pid not in (None, old))
        pid: int = worker.pid
        return pid


def live_rigs(
    qtbot: QtBot,
    tmp_path: Path,
    settings: Settings,
    icons_theme: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[Callable[..., LiveRig]]:
    """The factory a ``make_live`` fixture yields (module docstring)."""
    from tinyh5.app import build_services
    from tinyh5.services.paths import AppPaths

    made: list[LiveRig] = []

    def make(
        *,
        total: int = 512 * MiB,
        ready: bool = True,
        runtime: PlotRuntime | None = None,
        step_ms: float = 0.0,
        export_step_ms: float = 0.0,
        **kw: Any,
    ) -> LiveRig:
        if step_ms or export_step_ms:
            monkeypatch.setenv(CHILD_HOOK_ENV, child_slow.HOOK)
        if step_ms:
            monkeypatch.setenv(child_slow.STEP_MS_ENV, str(step_ms))
        if export_step_ms:
            monkeypatch.setenv(child_slow.EXPORT_STEP_MS_ENV, str(export_step_ms))
        budget = MemoryBudget(total)

        def context(b: MemoryBudget, stat: Any) -> IoContext:
            return IoContext(b, stat_probe=stat)

        n = len(made)
        paths = AppPaths(tmp_path / f"config{n}", tmp_path / f"log{n}", tmp_path / f"cache{n}")
        services = build_services(
            budget, paths, start_worker=True, check_payloads=True, io_context=context
        )
        image = ImageService(
            services.io, services.worker, services.browse, services.tasks, budget, settings, **kw
        )
        host = QWidget()
        if runtime is None:
            runtime = PlotRuntime(host)
            if ready:
                runtime.ensure_ready()
        panel = ImagePanel(
            image,
            services.browse,
            budget,
            settings,
            runtime,
            icons_theme.icons,
            host,
            theme=icons_theme.theme,
        )
        layout = QVBoxLayout(host)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(panel)
        host.resize(1400, 900)
        qtbot.addWidget(host)
        host.show()
        qtbot.waitExposed(host)
        rig = LiveRig(qtbot, services, image, panel, budget, runtime, host, settings)
        made.append(rig)
        rig.worker_pid()  # spawned and ready
        return rig

    yield make
    for rig in made:
        rig.panel.release()
        assert rig.budget.used(PLOT_BUFFERS) == 0, rig.budget.snapshot()
        rig.image.shutdown()
        assert rig.services.shutdown(5.0), "the I/O thread did not stop within 5 s"
        assert len(rig.services.tasks) == 0
        assert rig.budget.used(DECODED_STRINGS) == 0, rig.budget.snapshot()
        assert rig.budget.used(READ_SCRATCH) == 0, rig.budget.snapshot()
        rig.image.deleteLater()
        rig.host.deleteLater()
