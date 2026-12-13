"""Table helpers: column references of table columns, the Table label, the pandas snippet
(Milestone 5b contract 4.2.6; Qt-free, I/O-free, pure; thread: any).

pandas keys are shown as tables through *table targets* (``"<group>\\x00table"``,
``core.adapters.table_target``) that only the Slicer resolves (rule 64). Plots and statistics
never read a target: every :class:`~tinyh5.services.plot_types.ColumnRef` built from a
:class:`~tinyh5.services.colspec.ColumnSpec` or :class:`~tinyh5.services.grid_types.ScaleSpec`
goes through :func:`column_ref` / :func:`scale_ref` (rule 65), which use the spec's ``source``
(the dataset, compound member and position that store the column) when it has one:

* a fixed frame's block column ``j`` is M4's 2-D column ref of ``blockK_values``
  (``axis`` the block's row dimension, ``index`` ``(0, j)``, or ``(j, 0)`` for a
  ``transposed = 0`` block);
* a table-format field is a member ref of the ``table`` compound;
* a values-block element is a member ref with ``ColumnRef.element`` (read as
  ``[..., element]``);
* each carries the table's column name as ``ColumnRef.name``, so legends, series lists,
  readouts and statistics titles show "b2", not "column 1" or "values_block_1[1]".

A pickled (``"refused"``) column has no ref (``None``), nor has a column of a table without rows
(pandas stores an empty fixed frame's blocks as one-value placeholders, so colspec gives such a
column no source); any other spec without a source is a dataset's own column and gets M4's ref
unchanged (``ColumnRef`` itself refuses a path holding a NUL).

:func:`table_label` is 5.4's "pandas DataFrame (fixed format) · …" text of a NodeInfo, and
:func:`pandas_snippet` the Copy-as-Code text of a table target (5.4).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

from tinyh5.core.adapters import TABLE_SEP
from tinyh5.core.decimate import Selector
from tinyh5.core.nodeinfo import NodeInfo, SourceRef
from tinyh5.services.colspec import ColumnSpec
from tinyh5.services.describe import table_text
from tinyh5.services.grid_types import ScaleSpec
from tinyh5.services.plot_types import ColumnRef

__all__ = [
    "TABLE_FORMAT_KINDS",
    "column_ref",
    "pandas_snippet",
    "scale_ref",
    "source_ref",
    "table_label",
]

#: Table kinds stored in PyTables' table format (``pd.read_hdf(..., start=, stop=)`` reads
#: their rows; fixed formats read whole and are sliced with ``iloc``).
TABLE_FORMAT_KINDS: Final = frozenset({"pandas_frame_table", "pandas_series_table"})
_SERIES_KINDS: Final = frozenset({"pandas_series", "pandas_series_table"})


def source_ref(
    source: SourceRef, part: Selector = Selector.VALUE, *, name: str | None
) -> ColumnRef:
    """The :class:`ColumnRef` of the values ``source`` names: its dataset, compound member,
    row dimension and index, its array element (``SourceRef.sub`` of a member) and the display
    ``name``. Raises ``ValueError`` for a malformed source (a path holding a NUL, an axis
    outside its index)."""
    element = source.sub if source.member and source.sub is not None else None
    return ColumnRef(
        source.path,
        tuple(source.member),
        source.axis,
        tuple(source.index),
        part,
        element=element,
        name=name,
    )


def column_ref(
    path: str,
    spec: ColumnSpec,
    axis: int,
    index: tuple[int, ...],
    part: Selector = Selector.VALUE,
) -> ColumnRef | None:
    """The series of the grid column ``spec`` describes (rule 65): with ``spec.source`` (a
    table target's column) the ref of its source dataset, member and position, an element of
    a values block as ``ColumnRef.element``, named by the column (``ColumnRef.name``);
    without one M4's ``ColumnRef(path, spec.member_path, axis, index, part)`` of the dataset
    at ``path``. ``None`` for a ``"refused"`` (pickled) column and for a column of a table
    without rows (a spec without a source on a target's path: nothing stores its values, so
    nothing is plotted or counted; a ref never names a table target)."""
    if spec.kind == "refused":
        return None
    if spec.source is not None:
        return source_ref(spec.source, part, name=spec.name or None)
    if TABLE_SEP in path:  # a table without rows (colspec gives its columns no source)
        return None
    return ColumnRef(path, tuple(spec.member_path), axis, tuple(index), part)


def scale_ref(scale: ScaleSpec) -> ColumnRef | None:
    """The series of a row or column scale (an X axis, rule 65): with ``scale.source`` (a
    table's index) the ref of its source, named by the scale's name; else the 1-D scale
    dataset ``ColumnRef(scale.path)``. ``None`` for a phantom scale (a netCDF dimension
    without values) and for a scale whose values are only reachable through a table target
    (never a NUL path)."""
    if scale.phantom:
        return None
    if scale.source is not None:
        return source_ref(scale.source, name=scale.name or None)
    if TABLE_SEP in scale.path:
        return None
    return ColumnRef(scale.path)


def table_label(info: NodeInfo) -> str | None:
    """5.4's Table text of a NodeInfo carrying ``table_kind`` ("pandas DataFrame (fixed
    format) · {rows:,} rows × {cols:,} columns", "pandas Series (table format) · {rows:,}
    rows"): a table target's synthetic NodeInfo gives its rows and columns, a key's group
    only the kind's words; ``None`` without a table kind."""
    kind = info.table_kind
    if kind is None:
        return None
    if info.is_dataset and info.shape:
        return table_text(kind, info.shape[0], len(info.sources))
    return table_text(kind)


def pandas_snippet(
    file_path: str,
    group: str,
    kind: str,
    rows: tuple[int, int] | None,
    columns: Sequence[str] | None,
) -> str:
    """5.4's Copy as Code text of a table target (a pandas script; TinyH5 itself never
    imports pandas, rule 63): the fixed format reads the key and slices it,
    ``df.iloc[{r0}:{r1}][{columns!r}]``; the table format reads only the rows,
    ``pd.read_hdf(file, key, start={r0}, stop={r1})`` then ``df[{columns!r}]``. Without
    ``rows`` every row is read; without ``columns`` (or for a Series, which has no columns)
    the ``[...]`` part is left out. ``kind`` is the table kind (``adapters.TableKind``)."""
    lines = ["import pandas as pd"]
    picked = None if columns is None or kind in _SERIES_KINDS else list(columns)
    selector = "" if picked is None else f"[{picked!r}]"
    if kind in TABLE_FORMAT_KINDS:
        bounds = "" if rows is None else f", start={rows[0]}, stop={rows[1]}"
        lines.append(f"df = pd.read_hdf({file_path!r}, {group!r}{bounds})")
        lines.append(f"df{selector}")
    else:
        lines.append(f"df = pd.read_hdf({file_path!r}, {group!r})")
        sliced = "" if rows is None else f".iloc[{rows[0]}:{rows[1]}]"
        lines.append(f"df{sliced}{selector}")
    return "\n".join(lines) + "\n"
