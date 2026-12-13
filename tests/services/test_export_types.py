"""``services.export_types`` (M5a contract 4.2.5): the constants, ``part_path``, and the export
payloads: Python ints, validation, ``rows_total`` / ``ncols`` from spans and runs (never one
entry per matrix column), pickling and the payload rule (``check_plain``)."""

from __future__ import annotations

import os
import pickle

import numpy as np
import pytest

from tests.services.plain import assert_plain
from tinyh5.core.dtypes import describe_dtype
from tinyh5.core.util import GiB, MiB
from tinyh5.services import export_types as et
from tinyh5.services.colspec import ColumnSpec
from tinyh5.services.errorinfo import ErrorInfo
from tinyh5.services.export_types import (
    DataExportDone,
    DataExportFailed,
    DataExportProgress,
    ExportSpec,
    part_path,
)
from tinyh5.services.gridgeom import CellRange, SliceSpec


def column(name: str = "", dtype: str = "<f8") -> ColumnSpec:
    dti = describe_dtype(np.dtype(dtype))
    return ColumnSpec(0, name, None, (), "float", dti, dti.short, "")


def matrix_spec(**changes: object) -> ExportSpec:
    fields: dict[str, object] = {
        "export_id": 7,
        "path": "/grid",
        "out_path": "/tmp/out.csv",
        "part_path": part_path("/tmp/out.csv", 7, 1234),
        "open_paths": ("/data/a.h5",),
        "fmt": "csv",
        "scope": "rows",
        "slice_spec": SliceSpec((10**10, 10**6), 0, 1, (0, 0)),
        "row_spans": ((0, 10), (20, 25)),
        "col_spans": ((0, 1_000_000),),
        "col_runs": ((500_000, 500_000), (0, 500_000)),
        "ranges": (),
        "columns": (column(),),
        "header_texts": (),
        "row_label": "row",
        "header": True,
        "precisions": (None,),
    }
    fields.update(changes)
    return ExportSpec(**fields)  # type: ignore[arg-type]


def test_constants_follow_the_contract() -> None:
    assert 8 * MiB == et.EXPORT_BAND_BYTES
    assert et.EXPORT_STEP_CELLS == 1 << 16
    assert et.EXPORT_TEXT_CELL_BYTES == 96
    assert et.EXPORT_VLEN_FIRST_ROWS == 256
    assert et.EXPORT_MAX_DECODE_FACTOR == 16
    assert et.EXPORT_PROGRESS_MS == 250.0
    assert 1 * GiB == et.EXPORT_FREE_MARGIN
    assert 256 * MiB == et.EXPORT_SPACE_CHECK_BYTES
    assert et.EXPORT_PART_SUFFIX == ".tinyh5-part"
    for name in et.__all__:
        assert hasattr(et, name), name


def test_part_path_names_the_ui_process_and_the_export() -> None:
    assert part_path("/x/data.csv", 12, 4321) == "/x/data.csv.4321-12.tinyh5-part"
    assert part_path("C:\\a b\\é.npy", 1, 7).endswith("é.npy.7-1.tinyh5-part")
    assert part_path("/x/d.csv", np.int64(3), np.int32(9)) == "/x/d.csv.9-3.tinyh5-part"  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        part_path("/x/d.csv", 1.0, 9)  # type: ignore[arg-type]


def test_spec_counts_spans_and_runs_without_per_column_entries() -> None:
    spec = matrix_spec()
    assert spec.rows_total == 15
    assert spec.ncols == 1_000_000
    assert len(spec.columns) == 1
    assert all(type(v) is int for pair in spec.col_runs for v in pair)
    # the pickled spec of a 10^6-column export stays tiny (O(spans + runs + leaves))
    assert len(pickle.dumps(spec)) < 8_000
    assert_plain(spec, max_items=None)


def test_spec_converts_numpy_ints_and_checks_its_fields() -> None:
    spec = matrix_spec(
        row_spans=((np.int64(0), np.int64(3)),),
        col_runs=((np.int64(0), np.int64(1_000_000)),),
        export_id=np.int64(9),
    )
    assert type(spec.row_spans[0][0]) is int
    assert type(spec.export_id) is int
    with pytest.raises(ValueError, match="fmt"):
        matrix_spec(fmt="xlsx")
    with pytest.raises(ValueError, match="scope"):
        matrix_spec(scope="all")
    with pytest.raises(ValueError, match="end comes before"):
        matrix_spec(row_spans=((5, 2),))
    with pytest.raises(ValueError, match=">= 0"):
        matrix_spec(row_spans=((-1, 2),))
    with pytest.raises(TypeError):
        matrix_spec(row_spans=((0.0, 2),))
    with pytest.raises(ValueError, match="same number of columns"):
        matrix_spec(col_spans=((0, 3),))
    with pytest.raises(TypeError, match="SliceSpec"):
        matrix_spec(slice_spec=(10, 10))


def test_selection_spec_keeps_its_ranges_and_records_their_leaves() -> None:
    leaves = (column("id", "<i8"), column("pos.x"), column("pos.y"))
    spec = matrix_spec(
        scope="selection",
        slice_spec=SliceSpec((100,), 0, None, (0,)),
        row_spans=((0, 20),),
        col_spans=((0, 2), (3, 4)),
        col_runs=((0, 2), (2, 1)),
        ranges=(CellRange(0, 10, 0, 2), CellRange(5, 20, 3, 4)),
        columns=leaves,
        header_texts=("id", "pos.x", "pos.y"),
        precisions=(None, None, None),
    )
    assert spec.ncols == 3
    assert spec.ranges[1] == CellRange(5, 20, 3, 4)
    assert pickle.loads(pickle.dumps(spec)) == spec  # noqa: S301  (own data)


def test_result_payloads_are_plain_and_pickle() -> None:
    progress = DataExportProgress(np.int64(1), 5, 10, 2048)  # type: ignore[arg-type]
    assert type(progress.export_id) is int
    assert progress.fraction == 0.5
    assert DataExportProgress(1, 0, 0, 0).fraction == 1.0
    done = DataExportDone(1, "/tmp/o.csv", 10, 2048, np.float32(1.5), ["note"])  # type: ignore[arg-type]
    assert done.warnings == ("note",)
    assert type(done.elapsed_ms) is float
    info = ErrorInfo(
        "TinyH5Error", "Could not write 'o.csv': No space left on device.", None, "", "", False
    )
    failed = DataExportFailed(1, "/tmp/o.csv", info, cancelled=0)  # type: ignore[arg-type]
    assert failed.cancelled is False
    for value in (progress, done, failed, matrix_spec()):
        assert_plain(value, max_items=None)
        assert pickle.loads(pickle.dumps(value)) == value  # noqa: S301  (own data)
    with pytest.raises(ValueError, match=">= 0"):
        DataExportProgress(1, -1, 10, 0)


def test_part_path_lives_next_to_its_target() -> None:
    out = os.path.join(os.sep, "folder", "x.npy")
    assert os.path.dirname(part_path(out, 2, 3)) == os.path.dirname(out)
