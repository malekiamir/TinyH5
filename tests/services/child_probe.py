"""A background-worker start hook for gate tests that look inside the real child process
(Milestone 5a gate 2 (d)).

``TINYH5_CHILD_HOOK=tests.services.child_probe:install`` installs the read-path guard (as
``tests.guard:install`` does) and, when :data:`PROBE_ENV` names a file, appends one JSON line
to it after every ``Slicer.read`` in the child (the dataset, the selection box, the
``read_scratch`` account's use and peak) and one after every ``export_jobs.finish_export``
(the export's own decode counters and the peak). The test reads the file back.

Thread: the worker's job thread (the child has one).
"""

from __future__ import annotations

import json
import os
from typing import Any, Final

from tests import guard

PROBE_ENV: Final = "TINYH5_TEST_PROBE_OUT"
HOOK: Final = "tests.services.child_probe:install"


def _box(selection: Any) -> list[list[int | None]]:
    """``[[start, stop], ...]`` of a read's selection (slices and integers)."""
    items = selection if isinstance(selection, tuple) else (selection,)
    out: list[list[int | None]] = []
    for item in items:
        if isinstance(item, slice):
            out.append([item.start, item.stop])
        elif item is None:
            out.append([None, None])
        else:
            out.append([int(item), int(item) + 1])
    return out


def install() -> None:
    """The guard, then the probe (when :data:`PROBE_ENV` is set). Idempotent enough for one
    child: it runs once at the worker's start."""
    guard.install()
    out = os.environ.get(PROBE_ENV)
    if not out:
        return
    from tinyh5.core.budget import READ_SCRATCH, MemoryBudget
    from tinyh5.core.slicer import Slicer
    from tinyh5.services import export_jobs

    budgets: list[MemoryBudget] = []

    def write(record: dict[str, Any]) -> None:
        with open(out, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")

    real_read = Slicer.read

    def read(self: Slicer, handle: Any, request: Any) -> Any:
        result = real_read(self, handle, request)
        budget: MemoryBudget = self._budget
        if not budgets:
            budgets.append(budget)
        write(
            {
                "op": "read",
                "path": request.path,
                "box": _box(request.selection),
                "use_cache": bool(request.use_cache),
                "read_scratch_used": budget.used(READ_SCRATCH),
                "read_scratch_peak": budget.peak(READ_SCRATCH),
                "budget_total": budget.total,
            }
        )
        return result

    real_finish = export_jobs.finish_export

    def finish(state: Any) -> Any:
        done = real_finish(state)
        peak = budgets[0].peak(READ_SCRATCH) if budgets else None
        write(
            {
                "op": "finish",
                "decode_bytes": int(state.decode_bytes),
                "chunk_bytes": int(state.chunk_bytes),
                "band_rows": int(state.band_rows),
                "max_read_decode": int(state.max_read_decode),
                "read_steps": int(state.read_steps),
                "rows_done": int(state.rows_done),
                "read_scratch_peak": peak,
            }
        )
        return done

    Slicer.read = read  # type: ignore[method-assign]
    export_jobs.finish_export = finish
