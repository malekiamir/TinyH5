"""``ExportService`` (Milestone 5a contract 4.3, 3.6 #1 and #5, 8.1.2).

First with a manual-mode ``IoService`` (jobs run when the test calls ``run``), a queued
``FakeWorker`` whose ``EXPORT`` step jobs run on ``export_jobs`` (``tests/fakes/export.py``,
as the child runs them) and the real ``BrowseService``: the task with progress and Cancel, the
finished file equal to the in-process export, ``failed(cancelled=True)`` after a cancel with no
part file left, a ``DataExportDone`` that wins the race with the cancel, the busy-target
refusal, ``WORKER_RESTARTED`` (cleanup, then one resubmission; a second is a crash) and
``WorkerCrashed`` (cleanup) with ``job_export_cleanup`` deleting the part file a dead process
left, a cancelled export killed after its deadline, file close, refresh and change, the worker
unavailable, a file that is not open, shutdown. Then with the real worker and a threaded
``IoService`` where 8.1.2 says so: an export equal to the in-process bytes, and a cancel that
leaves no part file.
"""

from __future__ import annotations

import dataclasses
import functools
import os
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import h5py
import numpy as np
import pytest
from pytestqt.qtbot import QtBot

from tests.conftest import FixtureStore
from tests.fakes import export as export_fakes
from tests.fakes.worker import FakeWorker
from tests.services.plain import assert_plain
from tinyh5.core.budget import MemoryBudget
from tinyh5.core.filehandle import LocalH5File
from tinyh5.core.slicer import Slicer
from tinyh5.core.util import MiB
from tinyh5.services import export_jobs as ej
from tinyh5.services.browse import BrowseService
from tinyh5.services.errorinfo import plain_error
from tinyh5.services.export_service import (
    CLEANUP_VIEW,
    LABEL_CHARS,
    ExportService,
    busy_text,
    task_label,
)
from tinyh5.services.export_types import (
    DataExportDone,
    DataExportFailed,
    DataExportProgress,
    ExportSpec,
    part_path,
)
from tinyh5.services.io_context import IoContext
from tinyh5.services.io_service import IoService
from tinyh5.services.ports import ExportPort, WorkerPort
from tinyh5.services.requests import Priority
from tinyh5.services.statprobe import KeyResult, StatProbe
from tinyh5.services.tasks import TaskRegistry
from tinyh5.services.types import FileClosed, FileStateEvent
from tinyh5.services.worker_client import WorkerClient
from tinyh5.services.worker_protocol import WOp, WRequest

pytestmark = pytest.mark.gui

ROWS = 4_096  #: rows of the column file one export writes in the fast tests
WAIT_MS = 30_000


# ---------------------------------------------------------------------------------- harness
class FakeStatProbe:
    def keys(
        self,
        paths: Sequence[str],
        done: Callable[[dict[str, KeyResult]], None],
        *,
        timeout_s: float | None = None,
    ) -> None:
        del paths, done, timeout_s

    def key_now(self, path: str, timeout_s: float) -> KeyResult:
        del path, timeout_s
        return "timeout"

    def close(self) -> None:
        pass


@dataclass
class Rig:
    export: ExportService
    browse: BrowseService
    io: IoService
    worker: FakeWorker
    tasks: TaskRegistry
    budget: MemoryBudget
    progress: list[DataExportProgress] = field(default_factory=list)
    finished: list[DataExportDone] = field(default_factory=list)
    failed: list[DataExportFailed] = field(default_factory=list)

    def run(self) -> int:
        """Run the I/O thread's and the worker's queues until both are idle."""
        total = 0
        while True:
            ran = self.io.run_pending() + self.worker.run_pending()
            total += ran
            if not ran:
                return total

    def open_file(self, path: Path | str) -> int:
        file_id = self.browse.open_file(str(path))
        self.io.run_pending()
        assert self.browse.file_info(file_id) is not None
        return file_id

    def ends(self) -> list[object]:
        return [*self.finished, *self.failed]

    def exports(self) -> list[WRequest]:
        return [r for r in self.worker.requests if r.op == WOp.EXPORT]

    def cleanup_labels(self) -> list[str]:
        return [t.label for t in self.io.trace() if t.label.startswith("export cleanup")]


def _record(into: list[Any], kind: type, value: object) -> None:
    assert isinstance(value, kind)
    assert_plain(value, max_items=None)
    into.append(value)


def _column_file(path: Path, rows: int = ROWS) -> Path:
    """An f8 column in 1,024-row chunks: several bands and steps per export."""
    with h5py.File(path, "w") as f:
        f.create_dataset(
            "/col",
            data=np.arange(rows, dtype=np.float64) * 0.5,
            chunks=(min(rows, 1024),),
            compression=1,
        )
    return path


def _parts(folder: Path) -> list[Path]:
    return sorted(folder.glob("*.tinyh5-part"))


def _reference(path: Path, spec: ExportSpec, out: Path) -> bytes:
    """The same export run in process: its bytes."""
    budget = MemoryBudget(256 * MiB)
    slicer = Slicer(budget)
    other = dataclasses.replace(
        spec, out_path=str(out), part_path=part_path(str(out), spec.export_id + 10_000, 1)
    )
    try:
        with LocalH5File(path, budget) as handle:
            state = export_fakes.plan_with_tiles(slicer, handle, other)
            try:
                while ej.export_step(state, slicer, handle, check=lambda: None):
                    pass
                ej.finish_export(state)
            finally:
                ej.abort_export(state)
    finally:
        slicer.close()
    return out.read_bytes()


@pytest.fixture
def budget() -> MemoryBudget:
    return MemoryBudget(512 * MiB)


@pytest.fixture
def make(qapp: Any, budget: MemoryBudget) -> Iterator[Callable[..., Rig]]:
    del qapp
    made: list[Rig] = []

    def factory() -> Rig:
        io = IoService(lambda: IoContext(budget), mode="manual", check_payloads=True)
        worker = FakeWorker(MemoryBudget(256 * MiB), step_jobs=export_fakes.handlers())
        tasks = TaskRegistry()
        browse = BrowseService(
            io, cast(WorkerPort, worker), tasks, budget, cast(StatProbe, FakeStatProbe())
        )
        export = ExportService(cast(WorkerPort, worker), io, browse, tasks)
        rig = Rig(export, browse, io, worker, tasks, budget)
        export.progress.connect(functools.partial(_record, rig.progress, DataExportProgress))
        export.finished.connect(functools.partial(_record, rig.finished, DataExportDone))
        export.failed.connect(functools.partial(_record, rig.failed, DataExportFailed))
        made.append(rig)
        return rig

    yield factory
    for rig in made:
        rig.export.shutdown()
        rig.browse.shutdown()
        rig.worker.close()
        assert len(rig.tasks) == 0
    for rig in made:
        assert rig.budget.used() == 0, rig.budget.snapshot()
        rig.export.deleteLater()
        rig.browse.deleteLater()
        rig.tasks.deleteLater()


@pytest.fixture
def rig(make: Callable[..., Rig]) -> Rig:
    return make()


@pytest.fixture
def col(tmp_path: Path) -> Path:
    return _column_file(tmp_path / "col.h5")


@pytest.fixture
def fast_progress(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every step may report progress (the 250 ms cadence would leave a fast test none)."""
    monkeypatch.setattr(ej, "EXPORT_PROGRESS_MS", 0.0)


def _spec(path: Path, out: Path, **kw: Any) -> ExportSpec:
    return export_fakes.export_spec(path, "/col", out, **kw)


def _start(rig: Rig, file_id: int, spec: ExportSpec) -> int:
    return rig.export.start(file_id, spec, label=task_label("col", spec.fmt))


# ---------------------------------------------------------------------------------- the port
def test_the_service_is_an_export_port(rig: Rig) -> None:
    port: ExportPort = rig.export  # the type checker verifies the protocol
    assert port.running() == ()
    assert port.worker_available()
    assert not port.is_target("/nowhere.csv")


def test_texts() -> None:
    assert task_label("col", "csv") == "Exporting 'col' to CSV"
    assert task_label("col", "npy") == "Exporting 'col' to NPY"
    long = task_label("x" * 500, "csv")
    assert len(long) == LABEL_CHARS
    assert long.startswith("Exporting 'xx")
    assert long.endswith("x' to CSV")
    assert "…" in long
    assert busy_text("/tmp/out/a.csv") == (
        "'a.csv' is being exported already; choose another name."
    )


# ---------------------------------------------------------------------------------- flows
@pytest.mark.usefixtures("fast_progress")
def test_an_export_runs_as_a_task_with_progress_and_finishes_with_the_file(
    rig: Rig, col: Path, tmp_path: Path
) -> None:
    """``start`` submits one ``WOp.EXPORT`` (METADATA) with the file's path and key, adds the
    task with the caller's label and progress, and ends with ``finished``: the target holds the
    in-process export's bytes, no part file is left, the task is gone."""
    file_id = rig.open_file(col)
    out = tmp_path / "out.csv"
    spec = _spec(col, out)
    assert _start(rig, file_id, spec) == spec.export_id
    assert rig.export.running() == (1,)
    assert rig.export.is_target(str(out))
    (task,) = rig.tasks._tasks.values()
    assert task.label == "Exporting 'col' to CSV"
    (req,) = rig.exports()
    opened = rig.browse.file_info(file_id)
    assert opened is not None
    assert (req.file_path, req.file_key, req.spec) == (opened.path, opened.file_key, spec)
    assert req.priority == Priority.METADATA
    rig.run()
    assert rig.failed == []
    (done,) = rig.finished
    assert (done.export_id, done.rows, done.out_path) == (1, ROWS, str(out))
    assert out.read_bytes() == _reference(col, spec, tmp_path / "ref.csv")
    assert rig.progress, "no progress was delivered"
    assert [p.rows_done for p in rig.progress] == sorted(p.rows_done for p in rig.progress)
    assert all(p.rows_total == ROWS for p in rig.progress)
    assert _parts(tmp_path) == []
    assert len(rig.tasks) == 0
    assert rig.export.running() == ()
    assert not rig.export.is_target(str(out))


def test_task_progress_follows_the_rows(rig: Rig, col: Path, tmp_path: Path) -> None:
    """The task's progress is rows done / rows total of the last progress record."""
    file_id = rig.open_file(col)
    _start(rig, file_id, _spec(col, tmp_path / "p.csv"))
    (task,) = rig.tasks._tasks.values()
    assert task.progress == 0.0
    (req,) = rig.exports()
    rig.export._on_progress(
        rig.export._exports[1],
        1,
        _progress(req.rid, DataExportProgress(1, ROWS // 4, ROWS, 10)),
    )
    assert task.progress == pytest.approx(0.25)
    assert rig.progress[-1].rows_done == ROWS // 4
    rig.run()


def _progress(rid: int, value: DataExportProgress) -> Any:
    from tinyh5.services.worker_protocol import WProgress

    return WProgress(rid, value, 0, 1)


def test_cancel_ends_the_task_at_once_and_fails_cancelled_without_a_part_file(
    rig: Rig, col: Path, tmp_path: Path
) -> None:
    """Cancel ends the task now and cancels with ``keep_reply``; the worker's ``Cancelled`` is
    ``failed(cancelled=True)``; no part file, no target, no further progress."""
    file_id = rig.open_file(col)
    out = tmp_path / "c.csv"
    spec = _spec(col, out)
    _start(rig, file_id, spec)
    rig.worker.run_pending(max_jobs=3)  # the plan and two steps
    assert Path(spec.part_path).exists()
    seen = len(rig.progress)
    rig.export.cancel(1)
    assert len(rig.tasks) == 0
    assert rig.worker.kept_cancels == [rig.exports()[0].rid]
    assert rig.export.running() == (1,)  # until its final reply
    rig.export.cancel(1)  # a second cancel is ignored
    rig.run()
    (failed,) = rig.failed
    assert failed.cancelled
    assert failed.error.kind == "Cancelled"
    assert (failed.export_id, failed.out_path) == (1, str(out))
    assert rig.finished == []
    assert len(rig.progress) == seen
    assert _parts(tmp_path) == []
    assert not out.exists()
    assert rig.export.running() == ()


def test_the_tasks_cancel_is_the_exports_cancel(rig: Rig, col: Path, tmp_path: Path) -> None:
    file_id = rig.open_file(col)
    _start(rig, file_id, _spec(col, tmp_path / "t.csv"))
    rig.worker.run_pending(max_jobs=2)
    (task_id,) = rig.tasks._tasks
    rig.tasks.cancel(task_id)
    rig.run()
    (failed,) = rig.failed
    assert failed.cancelled
    assert _parts(tmp_path) == []


def test_a_done_that_wins_the_race_with_the_cancel_is_finished(
    rig: Rig, col: Path, tmp_path: Path
) -> None:
    """The export's reply was made before the cancel was read (3.6 #5): ``finished``, the file
    in place."""
    file_id = rig.open_file(col)
    out = tmp_path / "race.csv"
    rig.worker.hold(WOp.EXPORT)
    _start(rig, file_id, _spec(col, out))
    rig.run()
    assert rig.worker.held()
    rig.export.cancel(1)
    assert len(rig.tasks) == 0
    assert rig.worker.release_held() == 1
    assert rig.failed == []
    (done,) = rig.finished
    assert done.rows == ROWS
    assert out.exists()
    assert rig.export.running() == ()


def test_a_second_export_to_a_running_target_is_refused(
    rig: Rig, col: Path, tmp_path: Path
) -> None:
    file_id = rig.open_file(col)
    out = tmp_path / "busy.csv"
    _start(rig, file_id, _spec(col, out))
    with pytest.raises(ValueError, match=r"^'busy\.csv' is being exported already; choose"):
        _start(rig, file_id, _spec(col, out, export_id=2))
    with pytest.raises(ValueError, match=r"'busy\.csv' is being exported already"):
        _start(rig, file_id, _spec(col, tmp_path / "x" / ".." / "busy.csv", export_id=3))
    with pytest.raises(ValueError, match="export 1 is running already"):
        _start(rig, file_id, _spec(col, tmp_path / "other.csv"))
    assert rig.export.is_target(str(tmp_path / "x" / ".." / "busy.csv"))
    assert len(rig.exports()) == 1
    rig.run()
    assert len(rig.finished) == 1
    assert not rig.export.is_target(str(out))
    _start(rig, file_id, _spec(col, out, export_id=4))
    rig.run()
    assert [d.export_id for d in rig.finished] == [1, 4]


def test_worker_restarted_cleans_up_then_submits_once_more(
    rig: Rig, col: Path, tmp_path: Path
) -> None:
    """``WORKER_RESTARTED``: ``job_export_cleanup(part_path)`` runs on the I/O thread (deleting
    what the ended process left), then the export is submitted again from its first row and
    finishes. A second restart of it fails it as a crash, after another cleanup."""
    file_id = rig.open_file(col)
    out = tmp_path / "r.csv"
    spec = _spec(col, out)
    _start(rig, file_id, spec)
    rig.worker.run_pending(max_jobs=2)
    rig.worker.restart()  # the fake's generator closed: write what a killed child leaves
    left = Path(spec.part_path)
    left.write_bytes(b"partial")
    assert rig.export.cleanups == [spec.part_path]
    assert rig.io.pending_count() == 1
    rig.io.run_pending()
    assert not left.exists()  # deleted by job_export_cleanup
    assert rig.cleanup_labels() == [f"export cleanup {left.name}"]
    assert [t.view for t in rig.io.trace() if t.label.startswith("export cleanup")] == [
        CLEANUP_VIEW
    ]
    assert len(rig.exports()) == 2  # submitted again after the cleanup
    assert len(rig.tasks) == 1
    rig.run()
    (done,) = rig.finished
    assert done.rows == ROWS
    assert out.exists()
    assert rig.failed == []

    out2 = tmp_path / "r2.csv"
    spec2 = _spec(col, out2, export_id=2)
    _start(rig, file_id, spec2)
    rig.worker.run_pending(max_jobs=2)
    rig.worker.restart()
    rig.io.run_pending()
    rig.worker.run_pending(max_jobs=2)
    rig.worker.restart()
    rig.run()
    (failed,) = rig.failed
    assert failed.error.kind == "WorkerCrashed"
    assert not failed.cancelled
    assert rig.export.cleanups == [spec.part_path, spec2.part_path, spec2.part_path]
    assert _parts(tmp_path) == []
    assert not out2.exists()
    assert len(rig.tasks) == 0


def test_worker_crashed_cleans_up_and_fails(rig: Rig, col: Path, tmp_path: Path) -> None:
    file_id = rig.open_file(col)
    out = tmp_path / "crash.csv"
    spec = _spec(col, out)
    rig.worker.crash_on(WOp.EXPORT, after_steps=2)
    _start(rig, file_id, spec)
    rig.worker.run_pending()
    Path(spec.part_path).write_bytes(b"partial")  # what a crashed child leaves
    assert rig.export.cleanups == [spec.part_path]
    rig.run()
    (failed,) = rig.failed
    assert failed.error.kind == "WorkerCrashed"
    assert not failed.cancelled
    assert _parts(tmp_path) == []
    assert len(rig.exports()) == 1  # never resubmitted
    assert len(rig.tasks) == 0


def test_a_cancelled_export_killed_after_its_deadline_ends_cancelled_and_cleaned_up(
    rig: Rig, col: Path, tmp_path: Path
) -> None:
    """The cancel did not stop the job in time and the client killed the process: the kept
    reply is ``WORKER_RESTARTED``, the part file is cleaned up and the export ends cancelled,
    never resubmitted."""
    file_id = rig.open_file(col)
    spec = _spec(col, tmp_path / "k.csv")
    _start(rig, file_id, spec)
    rig.worker.run_pending(max_jobs=2)
    rig.export.cancel(1)
    rig.worker.kill()
    Path(spec.part_path).write_bytes(b"partial")
    rig.run()
    (failed,) = rig.failed
    assert failed.cancelled
    assert failed.error.kind == "WorkerRestarted"
    assert rig.export.cleanups == [spec.part_path]
    assert _parts(tmp_path) == []
    assert len(rig.exports()) == 1


def test_a_cancel_while_the_cleanup_runs_ends_it_cancelled(
    rig: Rig, col: Path, tmp_path: Path
) -> None:
    file_id = rig.open_file(col)
    _start(rig, file_id, _spec(col, tmp_path / "w.csv"))
    rig.worker.run_pending(max_jobs=2)
    rig.worker.restart()
    rig.export.cancel(1)  # no request in flight: the cleanup's end decides
    assert rig.failed == []
    rig.run()
    (failed,) = rig.failed
    assert failed.cancelled
    assert len(rig.exports()) == 1


def test_a_file_closed_during_an_export_fails_with_the_file_error(
    rig: Rig, col: Path, tmp_path: Path
) -> None:
    file_id = rig.open_file(col)
    out = tmp_path / "closed.csv"
    _start(rig, file_id, _spec(col, out))
    rig.worker.run_pending(max_jobs=2)
    rig.browse.close_file(file_id)
    rig.run()
    (failed,) = rig.failed
    assert not failed.cancelled
    assert failed.error.kind == "FileClosedError"
    assert failed.error.user_message == "'col.h5' was closed before the export finished."
    assert _parts(tmp_path) == []
    assert not out.exists()
    assert len(rig.tasks) == 0


def test_the_closed_file_event_alone_ends_the_export(rig: Rig, col: Path, tmp_path: Path) -> None:
    """``fileClosed`` arriving before the worker stopped the job (the real client's order):
    the job is cancelled with ``keep_reply`` and its reply becomes the file's failure."""
    file_id = rig.open_file(col)
    _start(rig, file_id, _spec(col, tmp_path / "e.csv"))
    rig.worker.run_pending(max_jobs=2)
    rig.browse.fileClosed.emit(FileClosed(file_id))
    assert len(rig.tasks) == 0
    assert rig.worker.kept_cancels == [rig.exports()[0].rid]
    rig.run()
    (failed,) = rig.failed
    assert failed.error.kind == "FileClosedError"
    assert not failed.cancelled


def test_refresh_and_change_end_exports_with_their_errors(
    rig: Rig, col: Path, tmp_path: Path
) -> None:
    file_id = rig.open_file(col)
    _start(rig, file_id, _spec(col, tmp_path / "f1.csv"))
    rig.worker.run_pending(max_jobs=2)
    rig.browse.refresh_file(file_id)
    rig.run()
    (refreshed,) = rig.failed
    assert refreshed.error.kind == "FileRefreshedError"
    assert refreshed.error.user_message == "'col.h5' was refreshed before the export finished."

    _start(rig, file_id, _spec(col, tmp_path / "f2.csv", export_id=2))
    rig.worker.run_pending(max_jobs=2)
    given = plain_error("FileChangedError", "'col.h5' changed on disk.")
    rig.browse.fileStateChanged.emit(FileStateEvent(file_id, "changed", given))
    rig.run()
    changed = rig.failed[-1]
    assert changed.export_id == 2
    assert changed.error is given
    assert _parts(tmp_path) == []

    _start(rig, file_id, _spec(col, tmp_path / "f3.csv", export_id=3))
    rig.worker.run_pending(max_jobs=2)
    rig.browse.fileStateChanged.emit(FileStateEvent(file_id, "ok", None))  # not an end
    rig.browse.fileStateChanged.emit(FileStateEvent(file_id, "gone", None))
    rig.run()
    gone = rig.failed[-1]
    assert gone.export_id == 3
    assert gone.error.kind == "FileGoneError"
    assert gone.error.user_message == "'col.h5' was deleted, moved or replaced while it was open."
    assert len(rig.failed) == 3
    assert rig.finished == []


def test_another_files_events_leave_the_export_running(rig: Rig, col: Path, tmp_path: Path) -> None:
    other = _column_file(tmp_path / "other.h5", rows=16)
    file_id = rig.open_file(col)
    other_id = rig.open_file(other)
    _start(rig, file_id, _spec(col, tmp_path / "keep.csv"))
    rig.worker.run_pending(max_jobs=2)
    rig.browse.close_file(other_id)
    rig.run()
    assert rig.failed == []
    assert len(rig.finished) == 1


def test_the_worker_unavailable_fails_the_export(rig: Rig, col: Path, tmp_path: Path) -> None:
    file_id = rig.open_file(col)
    rig.worker.state = "unavailable"
    assert not rig.export.worker_available()
    _start(rig, file_id, _spec(col, tmp_path / "u.csv"))
    rig.run()
    (failed,) = rig.failed
    assert failed.error.kind == "WorkerUnavailable"
    assert len(rig.tasks) == 0


def test_a_worker_that_answers_inside_submit(
    budget: MemoryBudget, col: Path, tmp_path: Path, qapp: Any
) -> None:
    """An in-process worker that runs the whole job inside ``submit`` (``FakeWorker``
    "immediate"): the export still ends, with its progress, inside ``start``."""
    del qapp
    io = IoService(lambda: IoContext(budget), mode="manual", check_payloads=True)
    worker = FakeWorker(
        MemoryBudget(256 * MiB), mode="immediate", step_jobs=export_fakes.handlers()
    )
    tasks = TaskRegistry()
    browse = BrowseService(
        io, cast(WorkerPort, worker), tasks, budget, cast(StatProbe, FakeStatProbe())
    )
    export = ExportService(cast(WorkerPort, worker), io, browse, tasks)
    finished: list[DataExportDone] = []
    export.finished.connect(finished.append)
    try:
        file_id = browse.open_file(str(col))
        io.run_pending()
        out = tmp_path / "now.csv"
        export.start(file_id, _spec(col, out), label="x")
        (done,) = finished
        assert done.rows == ROWS
        assert out.exists()
        assert export.running() == ()
        assert len(tasks) == 0
    finally:
        export.shutdown()
        browse.shutdown()
        worker.close()
        export.deleteLater()
        browse.deleteLater()
        tasks.deleteLater()


def test_a_file_that_is_not_open_fails_on_the_next_pass(
    rig: Rig, col: Path, tmp_path: Path, qtbot: QtBot
) -> None:
    spec = _spec(col, tmp_path / "n.csv")
    _start(rig, 99, spec)
    assert rig.failed == []  # never inside the call
    assert rig.export.is_target(spec.out_path)
    qtbot.waitUntil(lambda: bool(rig.failed), timeout=WAIT_MS)
    (failed,) = rig.failed
    assert failed.error.kind == "FileClosedError"
    assert rig.exports() == []
    assert len(rig.tasks) == 0


def test_shutdown_cancels_running_exports_and_emits_nothing(
    rig: Rig, col: Path, tmp_path: Path
) -> None:
    file_id = rig.open_file(col)
    _start(rig, file_id, _spec(col, tmp_path / "s1.csv"))
    _start(rig, file_id, _spec(col, tmp_path / "s2.csv", export_id=2))
    rig.worker.run_pending(max_jobs=3)
    assert _parts(tmp_path)
    rids = [r.rid for r in rig.exports()]
    rig.export.shutdown()
    assert len(rig.tasks) == 0
    assert sorted(rig.worker.cancelled) == sorted(rids)
    assert rig.worker.kept_cancels == []  # no answer needed when quitting
    rig.run()
    assert rig.ends() == []
    assert _parts(tmp_path) == []
    assert rig.export.running() == ()
    assert _start(rig, file_id, _spec(col, tmp_path / "late.csv", export_id=3)) == 3
    rig.run()
    assert rig.ends() == []


def test_a_matrix_export_with_unwritten_tiles_equals_the_in_process_one(
    rig: Rig, tmp_path: Path, fixtures: FixtureStore
) -> None:
    """``/sparse`` rows 0..2,048 of columns 1,000..1,040 and 131,300..131,308 through the
    service: the CSV equals the in-process export (which reads only written chunks)."""
    sparse = fixtures.path("huge_sparse", "huge_sparse.h5")
    file_id = rig.open_file(sparse)
    out = tmp_path / "sparse.csv"
    runs = ((1_000, 40), (131_300, 8))
    spec = export_fakes.export_spec(sparse, "/sparse", out, rows=(0, 2_048), runs=runs)
    rig.export.start(file_id, spec, label=task_label("sparse", "csv"))
    rig.run()
    assert rig.failed == []
    assert out.read_bytes() == _reference(sparse, spec, tmp_path / "ref.csv")


# ---------------------------------------------------------------------------------- real worker
@dataclass
class Live:
    qtbot: QtBot
    export: ExportService
    browse: BrowseService
    worker: WorkerClient
    finished: list[DataExportDone] = field(default_factory=list)
    failed: list[DataExportFailed] = field(default_factory=list)

    def open(self, path: Path) -> int:
        with self.qtbot.waitSignal(self.browse.fileOpened, timeout=WAIT_MS) as blocker:
            file_id = self.browse.open_file(str(path))
        assert blocker.args[0].file_id == file_id
        return file_id


@pytest.fixture
def live(qtbot: QtBot) -> Iterator[Live]:
    budget = MemoryBudget(512 * MiB)
    probe = StatProbe(timeout_s=2.0)
    io = IoService(lambda: IoContext(budget, stat_probe=probe), mode="thread", check_payloads=True)
    worker = WorkerClient(budget)
    worker.start()
    tasks = TaskRegistry()
    browse = BrowseService(io, worker, tasks, budget, probe)
    export = ExportService(worker, io, browse, tasks)
    state = Live(qtbot, export, browse, worker)
    export.finished.connect(state.finished.append)
    export.failed.connect(state.failed.append)
    try:
        qtbot.waitUntil(lambda: worker.state == "ready", timeout=WAIT_MS)
        yield state
    finally:
        export.shutdown()
        assert browse.shutdown(2.0) is True
        worker.close()
        probe.close()
        assert len(tasks) == 0


def test_real_worker_export_equals_the_in_process_bytes_and_cancel_leaves_no_part(
    live: Live, tmp_path: Path, fixtures: FixtureStore
) -> None:
    """Thread mode with the real worker: big_table rows 0..20,000 to CSV equals the in-process
    export byte for byte; a cancelled export of a long column leaves no part file."""
    table = fixtures.path("big_table", "big_table.h5")
    file_id = live.open(table)
    out = tmp_path / "table.csv"
    spec = export_fakes.export_spec(table, "/table", out, rows=(0, 20_000))
    live.export.start(file_id, spec, label=task_label("table", "csv"))
    live.qtbot.waitUntil(lambda: bool(live.finished or live.failed), timeout=WAIT_MS)
    assert live.failed == []
    assert out.read_bytes() == _reference(table, spec, tmp_path / "ref.csv")

    long = _column_file(tmp_path / "long.h5", rows=1 << 22)
    long_id = live.open(long)
    spec = export_fakes.export_spec(long, "/col", tmp_path / "long.csv", export_id=2)
    live.export.start(long_id, spec, label=task_label("col", "csv"))
    live.qtbot.waitUntil(lambda: os.path.exists(spec.part_path), timeout=WAIT_MS)
    live.export.cancel(2)
    live.qtbot.waitUntil(lambda: len(live.failed) == 1, timeout=WAIT_MS)
    (failed,) = live.failed
    assert failed.cancelled
    assert failed.error.kind == "Cancelled"
    assert _parts(tmp_path) == []
    assert not Path(spec.out_path).exists()
