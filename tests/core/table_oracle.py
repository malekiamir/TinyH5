"""An independent h5py oracle of pandas tables (Milestone 5b, 8.1.2).

:func:`oracle_table` assembles the columns and index of a pandas key from its source datasets
by hand, with h5py only and without TinyH5's planner or literal decoder: the column names come
from ``axis0`` / ``blockK_items`` (MultiIndex levels by their codes, joined with " / ") or from
the ``*_kind`` name lists (parsed with a regular expression: the fixture's names are ASCII
``V`` strings), the values from ``blockK_values`` (transposed when ``transposed = 0``) or the
``table`` compound (``values_block_K`` array members split into their elements). Pickled object
blocks give ``None`` (never read). Callers read inside ``guard.allow_direct_reads()``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import h5py
import numpy as np

__all__ = ["OracleTable", "oracle_table"]

_V_NAME = re.compile(rb"V([^\n]*)\n")
_SHAPE_INT = re.compile(rb"I(\d+)\n")


@dataclass
class OracleTable:
    rows: int
    columns: dict[str, np.ndarray[Any, Any] | None]  #: None: a pickled column (not read)
    order: list[str]
    index: np.ndarray[Any, Any] | None


def _text(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", "surrogateescape")
    if isinstance(value, np.bytes_):
        return bytes(value).decode("utf-8", "surrogateescape")
    return str(value)


def _attr(obj: Any, name: str) -> Any:
    return obj.attrs.get(name)


def _labels(group: h5py.Group, prefix: str) -> list[str]:
    if _text(_attr(group, f"{prefix}_variety")) == "multi":
        levels = int(group.attrs[f"{prefix}_nlevels"])
        parts: list[list[str]] = []
        for level in range(levels):
            values = [_text(v) for v in group[f"{prefix}_level{level}"][()]]
            codes = group[f"{prefix}_label{level}"][()]
            parts.append(["" if c == -1 else values[c] for c in codes])
        return [" / ".join(p[i] for p in parts) for i in range(len(parts[0]))]
    return [_text(v) for v in group[prefix][()]]


def _is_object(dset: h5py.Dataset) -> bool:
    return _text(_attr(dset, "PSEUDOATOM")) == "object"


def _empty(dset: h5py.Dataset) -> bool:
    raw = _attr(dset, "shape")
    if raw is None:
        return False
    return 0 in [int(x) for x in _SHAPE_INT.findall(bytes(raw))]


def _fixed_frame(group: h5py.Group) -> OracleTable:
    names = _labels(group, "axis0")
    columns: dict[str, np.ndarray[Any, Any] | None] = {}
    rows = 0
    for k in range(int(group.attrs["nblocks"])):
        items = _labels(group, f"block{k}_items")
        dset = group[f"block{k}_values"]
        if _is_object(dset):
            for name in items:
                columns[name] = None
            continue
        if _empty(dset):
            values = np.zeros((0, len(items)), dtype=dset.dtype)
        else:
            values = dset[()]
            if values.ndim == 1:
                values = values.reshape(-1, 1)
            elif (
                int(_attr(dset, "transposed") if _attr(dset, "transposed") is not None else 1) == 0
            ):
                values = values.T
        rows = values.shape[0]
        for j, name in enumerate(items):
            columns[name] = values[:, j]
    index = None
    if _text(_attr(group, "axis1_variety")) != "multi":
        axis1 = group["axis1"]
        if not _is_object(axis1):
            index = np.zeros(0, axis1.dtype) if _empty(axis1) else axis1[()]
    return OracleTable(rows, columns, names, index)


def _fixed_series(group: h5py.Group) -> OracleTable:
    values = group["values"]
    name = _text(_attr(group, "name") or group.name.rsplit("/", 1)[1])
    column = None if _is_object(values) else values[()]
    rows = len(column) if column is not None else len(group["index"])
    index = group["index"]
    return OracleTable(rows, {name: column}, [name], None if _is_object(index) else index[()])


def _table_format(group: h5py.Group) -> OracleTable:
    table = group["table"]
    data = table[()]
    names = data.dtype.names or ()
    columns: dict[str, np.ndarray[Any, Any] | None] = {}
    for field in names:
        if field == "index":
            continue
        kind = _attr(table, f"{field}_kind")
        labels = [m.decode("ascii") for m in _V_NAME.findall(bytes(kind))] if kind else []
        values = data[field]
        if values.ndim == 1:
            columns[labels[0] if len(labels) == 1 else field] = values
        else:
            for i in range(values.shape[1]):
                name = labels[i] if len(labels) == values.shape[1] else f"{field}[{i}]"
                columns[name] = values[:, i]
    axes = _attr(group, "non_index_axes")
    order = [m.decode("ascii") for m in _V_NAME.findall(bytes(axes))] if axes else []
    if sorted(order) != sorted(columns):
        order = list(columns)
    return OracleTable(len(data), columns, order, data["index"] if "index" in names else None)


def oracle_table(f: h5py.File, group: str) -> OracleTable:
    """Columns (by name), column order, rows and index of the pandas key at ``group``."""
    node = f[group]
    kind = _text(node.attrs["pandas_type"])
    if kind == "frame":
        return _fixed_frame(node)
    if kind == "series":
        return _fixed_series(node)
    if kind in ("frame_table", "series_table"):
        return _table_format(node)
    raise ValueError(f"no oracle for pandas_type {kind!r}")


# ------------------------------------------------------------------- hand-written stores
def fixed_text(value: str | bytes) -> np.bytes_:
    """A fixed-length string attribute value (h5py writes ``np.bytes_`` as fixed length)."""
    return np.bytes_(value.encode("utf-8") if isinstance(value, str) else value)


def labels_array(names: list[str]) -> np.ndarray[Any, Any]:
    width = max([1, *(len(n.encode("utf-8")) for n in names)])
    return np.array([n.encode("utf-8") for n in names], dtype=f"S{width}")


def write_fixed_frame(
    group: h5py.Group,
    blocks: list[tuple[list[str], np.ndarray[Any, Any]]],
    *,
    index: np.ndarray[Any, Any] | None = None,
    columns: list[str] | None = None,
    transposed: int | None = None,
) -> None:
    """A pandas fixed-format frame written by hand: ``blocks`` of (item names, values of shape
    ``(n, len(items))`` or ``(n,)``), ``axis0`` from ``columns`` (default: the items in block
    order), ``axis1`` from ``index`` (default ``arange(n)``); ``transposed`` 0 stores each 2-D
    block as ``(k, n)``."""
    group.attrs["pandas_type"] = fixed_text("frame")
    group.attrs["ndim"] = np.int64(2)
    group.attrs["nblocks"] = np.int64(len(blocks))
    group.attrs["axis0_variety"] = fixed_text("regular")
    group.attrs["axis1_variety"] = fixed_text("regular")
    names = columns if columns is not None else [n for items, _ in blocks for n in items]
    group["axis0"] = labels_array(names)
    rows = len(blocks[0][1]) if blocks else 0
    group["axis1"] = index if index is not None else np.arange(rows, dtype=np.int64)
    group["axis1"].attrs["kind"] = fixed_text("integer")
    for k, (items, values) in enumerate(blocks):
        group.attrs[f"block{k}_items_variety"] = fixed_text("regular")
        group[f"block{k}_items"] = labels_array(items)
        data = values.T if transposed == 0 and values.ndim == 2 else values
        dset = group.create_dataset(f"block{k}_values", data=data)
        if transposed is not None:
            dset.attrs["transposed"] = np.uint8(transposed)
