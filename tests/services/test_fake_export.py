"""``FakeExport`` and the export helpers of ``tests/fakes/export.py`` (Milestone 5a contract
4.3, 8.1.2): a structural ``ExportPort`` with ``ExportService``'s signals, its refusals, task,
progress, cancel and the cancel race, injected failures, crash and restart, file events, real
writes, delivery modes and shutdown; ``export_spec`` builds what the dialog builds."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest
from PySide6.QtCore import QObject, Signal
from pytestqt.qtbot import QtBot

from tests.conftest import FixtureStore
from tests.fakes.export import FakeExport, export_spec
from tests.services.plain import assert_plain
from tinyh5.core.errors import CorruptFileError
from tinyh5.services.errorinfo import plain_error
from tinyh5.services.export_service import busy_text
from tinyh5.services.export_types import (
    DataExportDone,
    DataExportFailed,
    DataExportProgress,
    ExportSpec,
)
from tinyh5.services.ports import ExportPort
from tinyh5.services.tasks import TaskRegistry
from tinyh5.services.types import FileClosed, FileStateEvent

pytestmark = pytest.mark.gui

FILE = 1


class Browse(QObject):
    """The browse port's file events and paths (FakeExport follows them)."""

    fileClosed = Signal(object)  # noqa: N815
    fileRefreshed = Signal(object)  # noqa: N815
    fileStateChanged = Signal(object)  # noqa: N815

    def __init__(self, paths: dict[int, Path]) -> None:
        super().__init__()
        self.paths = paths

    def file_path(self, file_id: int) -> str | None:
        path = self.paths.get(file_id)
        return None if path is None else str(path)


@dataclass
class Seen:
    progress: list[DataExportProgress] = field(default_factory=list)
    finished: list[DataExportDone] = field(default_factory=list)
    failed: list[DataExportFailed] = field(default_factory=list)

    def ends(self) -> list[object]:
        return [*self.finished, *self.failed]


def _keep(into: list[Any], value: object) -> None:
    assert_plain(value, max_items=None)
    into.append(value)


@pytest.fixture
def tasks(qapp: Any) -> Iterator[TaskRegistry]:
    del qapp
    registry = TaskRegistry()
    yield registry
    assert len(registry) == 0
    registry.deleteLater()


@pytest.fixture
def col(tmp_path: Path) -> Path:
    path = tmp_path / "col.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("/col", data=np.arange(1000, dtype="f8") / 4, chunks=(100,))
        f.create_dataset(
            "/text", data=np.array(["a", "b,c"], dtype=object), dtype=h5py.string_dtype()
        )
    return path


def _fake(tasks: TaskRegistry | None, col: Path, **kw: Any) -> tuple[FakeExport, Seen, Browse]:
    kw.setdefault("delay_ms", None)
    browse = Browse({FILE: col})
    fake = FakeExport(browse=browse, tasks=tasks, **kw)
    seen = Seen()
    fake.progress.connect(lambda v: _keep(seen.progress, v))
    fake.finished.connect(lambda v: _keep(seen.finished, v))
    fake.failed.connect(lambda v: _keep(seen.failed, v))
    return fake, seen, browse


def _spec(col: Path, out: Path, **kw: Any) -> ExportSpec:
    return export_spec(col, "/col", out, **kw)


# ---------------------------------------------------------------------------------- the port
def test_the_fake_is_an_export_port(tasks: TaskRegistry, col: Path) -> None:
    fake, _, _ = _fake(tasks, col)
    port: ExportPort = fake  # the type checker verifies the protocol
    for name in [n for n in vars(ExportPort) if not n.startswith("_")]:
        assert hasattr(fake, name), name
    assert port.worker_available()
    assert port.running() == ()


def test_an_export_reports_progress_and_finishes(
    tasks: TaskRegistry, col: Path, tmp_path: Path
) -> None:
    fake, seen, _ = _fake(tasks, col, delay_ms=0)
    fake.paused = True
    out = tmp_path / "a.csv"
    assert fake.start(FILE, _spec(col, out), label="Exporting 'col' to CSV") == 1
    assert fake.running() == (1,)
    assert fake.is_target(str(out))
    (task,) = tasks._tasks.values()
    assert task.label == "Exporting 'col' to CSV"
    fake.deliver(1)
    assert [p.rows_done for p in seen.progress] == [333]
    assert task.progress == pytest.approx(333 / 1000)
    fake.resume()
    assert [p.rows_done for p in seen.progress] == [333, 666]
    (done,) = seen.finished
    assert (done.export_id, done.rows, done.out_path, done.nbytes) == (1, 1000, str(out), 8000)
    assert fake.running() == ()
    assert not fake.is_target(str(out))
    assert not out.exists()  # nothing written without write=True
    assert [c.op for c in fake.calls()] == ["start"]


def test_refusals(tasks: TaskRegistry, col: Path, tmp_path: Path) -> None:
    fake, seen, _ = _fake(tasks, col, delay_ms=0)
    fake.paused = True
    out = tmp_path / "b.csv"
    fake.start(FILE, _spec(col, out), label="x")
    with pytest.raises(ValueError, match=r"^'b\.csv' is being exported already"):
        fake.start(FILE, _spec(col, out, export_id=2), label="x")
    assert str(busy_text(str(out))).startswith("'b.csv'")
    with pytest.raises(ValueError, match="export 1 is running already"):
        fake.start(FILE, _spec(col, tmp_path / "c.csv"), label="x")
    assert len(fake.started) == 1
    fake.resume()
    assert len(seen.finished) == 1


def test_cancel_and_the_race(tasks: TaskRegistry, col: Path, tmp_path: Path) -> None:
    fake, seen, _ = _fake(tasks, col, delay_ms=0)
    fake.paused = True
    fake.start(FILE, _spec(col, tmp_path / "c1.csv"), label="x")
    fake.deliver(1)
    fake.cancel(1)
    assert len(tasks) == 0  # at once
    assert seen.failed == []  # delivered like a result
    fake.resume()
    (failed,) = seen.failed
    assert failed.cancelled
    assert failed.error.kind == "Cancelled"
    assert len(seen.progress) == 1

    fake.finish_race()
    fake.paused = True
    fake.start(FILE, _spec(col, tmp_path / "c2.csv", export_id=2), label="x")
    (task_id,) = tasks._tasks
    tasks.cancel(task_id)  # the task's Cancel is the export's cancel
    fake.resume()
    (done,) = seen.finished
    assert done.export_id == 2
    assert [c.op for c in fake.calls("cancel")] == ["cancel", "cancel"]


def test_injected_failures(tasks: TaskRegistry, col: Path, tmp_path: Path) -> None:
    fake, seen, _ = _fake(tasks, col)
    fake.fail("start", CorruptFileError(str(col)))
    fake.start(FILE, _spec(col, tmp_path / "f1.csv"), label="x")
    assert seen.failed[-1].error.kind == "CorruptFileError"
    assert seen.progress == []
    fake.fail("run", plain_error("OSError", "disk full"), after=1)
    fake.start(FILE, _spec(col, tmp_path / "f2.csv", export_id=2), label="x")
    assert len(seen.progress) == 1
    assert seen.failed[-1].error.user_message == "disk full"
    assert not seen.failed[-1].cancelled
    fake.fail("run", match=lambda spec: spec.export_id == 9)
    fake.start(FILE, _spec(col, tmp_path / "f3.csv", export_id=3), label="x")
    assert seen.finished[-1].export_id == 3


def test_crash_restart_and_unavailable(tasks: TaskRegistry, col: Path, tmp_path: Path) -> None:
    fake, seen, _ = _fake(tasks, col, delay_ms=0)
    fake.paused = True
    one = _spec(col, tmp_path / "w1.csv")
    fake.start(FILE, one, label="x")
    fake.deliver(1)
    fake.crash_worker()
    assert seen.failed[-1].error.kind == "WorkerCrashed"
    assert fake.cleanups == [one.part_path]

    two = _spec(col, tmp_path / "w2.csv", export_id=2)
    fake.start(FILE, two, label="x")
    fake.deliver(2)
    fake.restart_worker()  # once: from its first row again
    fake.resume()
    assert seen.finished[-1].export_id == 2
    rows = [p.rows_done for p in seen.progress if p.export_id == 2]
    assert rows == [333, 666, 333, 666]
    assert fake.cleanups == [one.part_path, two.part_path]

    fake.paused = True
    three = _spec(col, tmp_path / "w3.csv", export_id=3)
    fake.start(FILE, three, label="x")
    fake.restart_worker()
    fake.restart_worker()  # twice: a crash
    fake.resume()
    assert (seen.failed[-1].export_id, seen.failed[-1].error.kind) == (3, "WorkerCrashed")

    fake.set_worker_available(False)
    assert not fake.worker_available()
    fake.start(FILE, _spec(col, tmp_path / "w4.csv", export_id=4), label="x")
    fake.resume()
    assert seen.failed[-1].error.kind == "WorkerUnavailable"


def test_file_events_end_the_files_exports(tasks: TaskRegistry, col: Path, tmp_path: Path) -> None:
    fake, seen, browse = _fake(tasks, col, delay_ms=0)
    fake.paused = True
    fake.start(FILE, _spec(col, tmp_path / "e1.csv"), label="x")
    browse.fileClosed.emit(FileClosed(FILE))
    assert len(tasks) == 0
    fake.resume()
    assert seen.failed[-1].error.user_message == "'col.h5' was closed before the export finished."
    fake.paused = True
    fake.start(FILE, _spec(col, tmp_path / "e2.csv", export_id=2), label="x")
    browse.fileRefreshed.emit(FileClosed(FILE))
    fake.resume()
    assert seen.failed[-1].error.kind == "FileRefreshedError"
    fake.paused = True
    fake.start(FILE, _spec(col, tmp_path / "e3.csv", export_id=3), label="x")
    browse.fileStateChanged.emit(FileStateEvent(FILE, "ok", None))
    browse.fileStateChanged.emit(FileStateEvent(2, "gone", None))  # another file
    browse.fileStateChanged.emit(FileStateEvent(FILE, "gone", None))
    fake.resume()
    assert (seen.failed[-1].export_id, seen.failed[-1].error.kind) == (3, "FileGoneError")
    assert seen.finished == []


def test_write_runs_the_export_for_real(tasks: TaskRegistry, col: Path, tmp_path: Path) -> None:
    fake, seen, _ = _fake(tasks, col, write=True)
    out = tmp_path / "real.csv"
    fake.start(FILE, _spec(col, out, rows=(0, 3)), label="x")
    (done,) = seen.finished
    assert out.read_text() == "row,col\n0,0.0\n1,0.25\n2,0.5\n"
    assert done.nbytes == out.stat().st_size
    npy = tmp_path / "text.npy"
    fake.start(FILE, export_spec(col, "/text", npy, fmt="npy", export_id=2), label="x")
    (failed,) = seen.failed
    assert failed.error.user_message.startswith("NPY cannot hold")
    assert not npy.exists()
    assert sorted(tmp_path.glob("*.tinyh5-part")) == []


def test_delivery_modes_and_shutdown(
    tasks: TaskRegistry, col: Path, tmp_path: Path, qtbot: QtBot
) -> None:
    fake, seen, _ = _fake(tasks, col, delay_ms=0)
    fake.start(FILE, _spec(col, tmp_path / "d1.csv"), label="x")
    assert seen.ends() == []  # never inside the call with a delay
    qtbot.waitUntil(lambda: bool(seen.finished))
    fake.paused = True
    fake.start(FILE, _spec(col, tmp_path / "d2.csv", export_id=2), label="x")
    assert fake.pending() == 1
    fake.shutdown()
    fake.resume()
    assert len(seen.finished) == 1
    assert fake.start(FILE, _spec(col, tmp_path / "d3.csv", export_id=3), label="x") == 3
    assert fake.pending() == 0


# ---------------------------------------------------------------------------------- export_spec
def test_export_spec_builds_what_the_dialog_builds(
    col: Path, tmp_path: Path, fixtures: FixtureStore
) -> None:
    spec = _spec(col, tmp_path / "s.csv", rows=(10, 20), export_id=7)
    assert (spec.rows_total, spec.ncols, spec.header_texts) == (10, 1, ("col",))
    assert spec.part_path.endswith("-7.tinyh5-part")
    table = fixtures.path("big_table", "big_table.h5")
    rec = export_spec(table, "/table", tmp_path / "t.csv", runs=((2, 1), (0, 1)))
    assert rec.ncols == 2
    assert [c.name for c in rec.columns] == list(rec.header_texts)
    assert rec.slice_spec.col_dim is None
    sparse = fixtures.path("huge_sparse", "huge_sparse.h5")
    mat = export_spec(sparse, "/sparse", tmp_path / "m.npy", fmt="npy", runs=((0, 5),))
    assert (mat.slice_spec.row_dim, mat.slice_spec.col_dim) == (0, 1)
    assert mat.header_texts == ()
    assert len(mat.columns) == 1
