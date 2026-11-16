"""Milestone 5a gate cross tests after wave 2 (contract 9, "Gate duties"), across modules
written by different agents of the wave (each agent tested its own side alone, rule 62).

* (a) ``FakeImage``, ``FakeStats`` and ``FakeExport`` (W2-B, W1-C) are assignable to their
  ports under mypy: ``test_types.test_m5a_fakes_and_services_satisfy_their_ports``; here the
  real ``StatsService`` and ``FakeStats`` are also the pane's local ``StatsPortLike`` (W2-D),
  and ``FakeImage`` restates no cap of ``image_jobs`` (W2-A) that differs.
* (c) The real worker (thread-mode ``IoService``, a spawned child) exports the whole big_table
  to CSV byte for byte as ``export_jobs`` does in process.
* (d) The real worker exports 4,096 rows of ``/bigchunk_128m`` (4096² chunks of 128 MiB) at a
  raised test budget decoding the written chunk once per band; the child's ``Slicer.read``
  boxes, ``read_scratch`` peak and the export's decode counters come back through a start hook
  (``tests.services.child_probe``).

(b) and (e) are in ``tests/ui/test_m5a_cross2_ui.py``; (f) is
``tests/ui/test_grid_controller.py::test_an_export_of_the_selection_writes_what_copy_copies``
(``export_selection`` → ``ExportSpec`` → CSV equals Copy with Headers through the real
``GridService``, with moved and hidden columns).
"""

from __future__ import annotations

import csv
import dataclasses
import io
import json
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pytest
from pytestqt.qtbot import QtBot

from tests.conftest import FixtureStore
from tests.fakes import export as export_fakes
from tests.fakes import image as image_fakes
from tests.fakes.stats import FakeStats
from tests.services import child_probe
from tests.services.test_export_jobs import h5_values, need_free
from tinyh5.core.budget import MemoryBudget
from tinyh5.core.filehandle import LocalH5File
from tinyh5.core.slicer import Slicer
from tinyh5.core.util import GiB, MiB
from tinyh5.services import cells, image_jobs
from tinyh5.services import export_jobs as ej
from tinyh5.services.browse import BrowseService
from tinyh5.services.export_service import ExportService, task_label
from tinyh5.services.export_types import DataExportDone, DataExportFailed, ExportSpec, part_path
from tinyh5.services.io_context import IoContext
from tinyh5.services.io_service import IoService
from tinyh5.services.settings import Settings
from tinyh5.services.statprobe import StatProbe
from tinyh5.services.stats_service import StatsService
from tinyh5.services.tasks import TaskRegistry
from tinyh5.services.worker_client import WorkerClient
from tinyh5.services.worker_main import CHILD_HOOK_ENV
from tinyh5.ui.stats.controller import StatsPortLike

pytestmark = pytest.mark.gui

WAIT_MS = 120_000


# --------------------------------------------------------------------------- (a) ports and caps
def test_stats_service_and_fake_stats_are_the_panes_port(qtbot: QtBot, tmp_path: Path) -> None:
    """The pane's local ``StatsPortLike`` (W2-D) is satisfied by the real ``StatsService``
    (W1-C) and by ``FakeStats`` (checked by mypy through the annotated assignments)."""
    from typing import cast

    from tests.fakes.worker import FakeWorker
    from tinyh5.services.ports import BrowsePort, WorkerPort

    del qtbot
    budget = MemoryBudget(64 * MiB)
    io = IoService(lambda: IoContext(budget), mode="manual")
    worker = FakeWorker()
    tasks = TaskRegistry()
    settings = Settings(tmp_path / "settings.ini")
    service = StatsService(
        io, cast(WorkerPort, worker), cast(BrowsePort, object()), tasks, budget, settings
    )
    fake = FakeStats()
    ports: tuple[StatsPortLike, ...] = (service, fake)
    for port in ports:
        assert port.worker_available() in {True, False}
        assert hasattr(port, "updated")
    service.shutdown()
    fake.close()
    io.close()
    worker.close()
    for obj in (service, fake, tasks):
        obj.deleteLater()


def test_fake_image_caps_are_the_image_jobs_caps() -> None:
    """``FakeImage`` restated the I/O build, I/O region and worker region caps while
    ``image_jobs`` was written in the same wave (rule 62); they must stay equal."""
    assert image_fakes.IO_BUILD_MAX_BYTES == image_jobs.IMAGE_IO_BUILD_MAX_BYTES == 48 * MiB
    assert image_fakes.IO_REGION_MAX_BYTES == image_jobs.IMAGE_IO_REGION_MAX_BYTES == 24 * MiB
    assert (
        image_fakes.WORKER_REGION_MAX_BYTES == image_jobs.IMAGE_WORKER_REGION_MAX_BYTES == 256 * MiB
    )


# --------------------------------------------------------------------------- the live rig
@dataclass
class Live:
    qtbot: QtBot
    budget: MemoryBudget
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

    def run(self, file_id: int, spec: ExportSpec, label: str) -> DataExportDone:
        count = len(self.finished) + len(self.failed)
        self.export.start(file_id, spec, label=label)
        self.qtbot.waitUntil(lambda: len(self.finished) + len(self.failed) > count, timeout=WAIT_MS)
        assert self.failed == [], self.failed
        return self.finished[-1]


@pytest.fixture
def make_live(qtbot: QtBot, monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[..., Live]]:
    made: list[tuple[Live, IoService, StatProbe, TaskRegistry]] = []

    def make(total: int = 512 * MiB, *, probe_out: Path | None = None) -> Live:
        if probe_out is not None:  # the child copies the environment when it is spawned
            monkeypatch.setenv(CHILD_HOOK_ENV, child_probe.HOOK)
            monkeypatch.setenv(child_probe.PROBE_ENV, str(probe_out))
        budget = MemoryBudget(total)
        probe = StatProbe(timeout_s=2.0)
        io = IoService(
            lambda: IoContext(budget, stat_probe=probe), mode="thread", check_payloads=True
        )
        worker = WorkerClient(budget)
        worker.start()
        tasks = TaskRegistry()
        browse = BrowseService(io, worker, tasks, budget, probe)
        export = ExportService(worker, io, browse, tasks)
        live = Live(qtbot, budget, export, browse, worker)
        export.finished.connect(live.finished.append)
        export.failed.connect(live.failed.append)
        made.append((live, io, probe, tasks))
        qtbot.waitUntil(lambda: worker.state == "ready", timeout=WAIT_MS)
        return live

    try:
        yield make
    finally:
        for live, _io, probe, tasks in made:
            live.export.shutdown()
            assert live.browse.shutdown(2.0) is True
            live.worker.close()
            probe.close()
            assert len(tasks) == 0


def _reference(path: Path, spec: ExportSpec, out: Path) -> bytes:
    """The same export run in process (``export_jobs`` on a Slicer, the worker's plan): its
    bytes; the file is deleted after reading."""
    budget = MemoryBudget(512 * MiB)
    slicer = Slicer(budget)
    other = dataclasses.replace(
        spec, out_path=str(out), part_path=part_path(str(out), spec.export_id + 10_000, 1)
    )
    try:
        with LocalH5File(str(path), budget) as handle:
            state = export_fakes.plan_with_tiles(slicer, handle, other)
            try:
                while ej.export_step(state, slicer, handle, check=lambda: None):
                    pass
                ej.finish_export(state)
            finally:
                ej.abort_export(state)
    finally:
        slicer.close()
    assert budget.used() == 0
    try:
        return out.read_bytes()
    finally:
        out.unlink()


# --------------------------------------------------------------------------- (c) big_table CSV
def test_real_worker_csv_of_big_table_equals_the_in_process_file(
    make_live: Callable[..., Live], fixtures: FixtureStore, tmp_path: Path
) -> None:
    """Every row and field of big_table (262,144 rows; ints, floats, bools, enums, fixed and
    variable-length text, times) with the header and row numbers: the real child's CSV equals
    the in-process ``export_jobs`` file byte for byte, and no part file is left."""
    live = make_live()
    table = fixtures.path("big_table", "big_table.h5")
    file_id = live.open(table)
    out = tmp_path / "table.csv"
    spec = export_fakes.export_spec(table, "/table", out)
    assert spec.rows_total == 262_144
    done = live.run(file_id, spec, task_label("table", "csv"))
    assert done.out_path == str(out)
    try:
        got = out.read_bytes()
        assert got == _reference(table, spec, tmp_path / "ref.csv")
        assert got.count(b"\n") == 262_144 + 1
    finally:
        out.unlink()
    assert sorted(tmp_path.glob("*.tinyh5-part")) == []


# --------------------------------------------------------------------------- (d) bigchunk bands
def _chunks(box: list[list[int | None]], chunks: tuple[int, int]) -> list[tuple[int, int]]:
    """The chunks a read box ``[[r0, r1], [c0, c1]]`` touches."""
    (r0, r1), (c0, c1) = box
    assert r0 is not None
    assert r1 is not None
    assert c0 is not None
    assert c1 is not None
    return [
        (tr, tc)
        for tr in range(r0 // chunks[0], (r1 - 1) // chunks[0] + 1)
        for tc in range(c0 // chunks[1], (c1 - 1) // chunks[1] + 1)
    ]


def test_real_worker_export_of_bigchunk_decodes_each_chunk_once_per_band(
    make_live: Callable[..., Live],
    fixtures: FixtureStore,
    tmp_path: Path,
    record_property: Callable[[str, object], None],
) -> None:
    """Rows 0..4,096 of ``/bigchunk_128m`` (8192², 4096² chunks of 128 MiB; only chunk (0, 0)
    is written) to CSV, every column, at a 4 GiB test budget (the child's account 614 MiB):
    256 MiB of values cut into two bands of 2,048 rows (``cap`` = one chunk); each band
    decodes the written chunk once (2 reads, 256 MiB, never the unwritten chunk (0, 1), whose
    columns are a fill group). The child's ``read_scratch`` peak and the export's decode
    counters are recorded (``record_property``: a JUnit XML property). Writes about 140 MB
    (rule 61)."""
    need_free(tmp_path, 160 * 1000**2)
    record = tmp_path / "probe.jsonl"
    live = make_live(4 * GiB, probe_out=record)
    sparse = fixtures.path("huge_sparse", "huge_sparse.h5")
    file_id = live.open(sparse)
    out = tmp_path / "big.csv"
    spec = export_fakes.export_spec(sparse, "/bigchunk_128m", out, rows=(0, 4096))
    assert spec.ncols == 8192
    started = time.monotonic()
    try:
        done = live.run(file_id, spec, task_label("bigchunk_128m", "csv"))
        elapsed = time.monotonic() - started
        lines = [json.loads(line) for line in record.read_text("utf-8").splitlines()]
        reads = [r for r in lines if r["op"] == "read" and r["path"] == "/bigchunk_128m"]
        (finish,) = [r for r in lines if r["op"] == "finish"]
        per_read = [_chunks(r["box"], (4096, 4096)) for r in reads]
        record_property(
            "gate 2 (d)",
            json.dumps(
                {
                    "reads": per_read,
                    "finish": finish,
                    "child_total": reads[0]["budget_total"],
                    "csv_bytes": done.nbytes,
                    "elapsed_s": round(elapsed, 2),
                }
            ),
        )
        assert all(not r["use_cache"] for r in reads)  # the chunk cache is bypassed (3.6 #3)
        assert per_read == [[(0, 0)], [(0, 0)]]  # the written chunk once per band, nothing else
        assert finish["band_rows"] == 2048
        assert finish["chunk_bytes"] == 128 * MiB
        assert finish["decode_bytes"] == 2 * 128 * MiB
        assert finish["max_read_decode"] <= max(8 * MiB, finish["chunk_bytes"])
        assert finish["rows_done"] == 4096
        peak = finish["read_scratch_peak"]
        assert peak is not None
        assert 0 < peak <= reads[0]["budget_total"]
        assert done.rows == 4096
        # the last row: its number, then the stored values as Copy writes them
        with out.open("rb") as fh:
            fh.seek(max(0, out.stat().st_size - 200_000))
            tail = fh.read().decode("utf-8").splitlines()[-1]
        fields = next(csv.reader(io.StringIO(tail)))
        values = h5_values(sparse, "/bigchunk_128m", np.s_[4095, :])
        assert fields == ["4095", *cells.copy_texts(values, spec.columns[0])]
    finally:
        out.unlink(missing_ok=True)
    assert sorted(tmp_path.glob("*.tinyh5-part")) == []
