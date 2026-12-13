"""Display data for the Inspector and the center summary, computed from core records (pure).

Qt-free and I/O-free: every function here turns a :class:`~tinyh5.core.nodeinfo.NodeInfo`
(and, for groups, the tree's :class:`~tinyh5.services.types.GroupStats`) into plain records
the UI lays out, so the wording is tested without widgets. Thread: any (no state); the I/O
thread and the worker child call :func:`format_value`, the UI thread the rest.

* :func:`overview_rows`: the Inspector's Overview key/value rows, in the documented order;
* :func:`summary_cards`: the center summary's kind-specific cards (Dimensions, Type, Storage,
  Virtual sources, External files, Group, Link);
* :func:`format_value`: an attribute or fill value as text that never exceeds ``max_chars``
  characters plus one "…", with bounded work whatever the value's size;
* :func:`chunk_warning`: the proactive "chunk too large for the memory budget" sentence;
* :func:`kind_word`: "dataset", "soft link", "named datatype" ...
* Milestone 5b (contract 4.2.7, 5.4): :func:`display_path` (a table target named by its
  group's path, rule 64), the "Table" overview row and Summary card of pandas keys and PyTables
  tables (:func:`table_text`, :func:`pytables_text`, :class:`AdapterFacts` from the I/O
  thread), and the NetCDF "Coordinates" row (:func:`coordinates_text`).

No text produced here mentions Settings: the Settings dialog arrives in M5.
"""

from __future__ import annotations

import contextlib
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final, Literal

import numpy as np

from tinyh5.core.adapters import TablePlan, split_target, table_kind
from tinyh5.core.dtypes import DtypeInfo, FieldInfo
from tinyh5.core.filters import FilterInfo
from tinyh5.core.nodeinfo import (
    ExternalFile,
    Layout,
    NodeInfo,
    NodeKind,
    VirtualSource,
    normalize_path,
)
from tinyh5.core.util import ceil_div, fmt_bytes, iprod
from tinyh5.services.types import GroupStats, Kind

__all__ = [
    "ACTION_EXPAND",
    "ACTION_GOTO_TARGET",
    "ACTION_OPEN_TARGET_FILE",
    "CARD_DIMENSIONS",
    "CARD_EXTERNAL_FILES",
    "CARD_GROUP",
    "CARD_LINK",
    "CARD_STORAGE",
    "CARD_TABLE",
    "CARD_TYPE",
    "CARD_VIRTUAL_SOURCES",
    "FIELDS_MAX_LINES",
    "LONG_FORM_MIN_CHARS",
    "PREVIEW_CHARS",
    "AdapterFacts",
    "Card",
    "CardBanner",
    "CardTable",
    "OverviewRow",
    "Severity",
    "chunk_warning",
    "coordinates_text",
    "decode_bytes",
    "display_path",
    "display_text",
    "format_value",
    "group_count_text",
    "kind_word",
    "link_target_path",
    "overview_rows",
    "pytables_text",
    "summary_cards",
    "table_kind_text",
    "table_text",
]

type Severity = Literal["normal", "warning", "error"]

#: Lines of ``DtypeInfo.long`` shown in the Fields row before "… N more fields".
FIELDS_MAX_LINES: Final = 200
#: ``max_chars`` used for one-line previews (attribute rows, fill values).
PREVIEW_CHARS: Final = 200
#: From this ``max_chars`` on, :func:`format_value` writes the long form: top-level strings
#: keep their line breaks and tabs, and arrays of two or more dimensions put each row of their
#: first axis on its own line. Below it every value is one line (previews).
LONG_FORM_MIN_CHARS: Final = 1_000
#: Mappings and external files listed in the summary's tables (core lists at most 1,024).
TABLE_MAX_ROWS: Final = 1_024

#: Card keys (``Card.key``).
CARD_DIMENSIONS: Final = "dimensions"
CARD_TYPE: Final = "type"
CARD_STORAGE: Final = "storage"
CARD_VIRTUAL_SOURCES: Final = "virtual_sources"
CARD_EXTERNAL_FILES: Final = "external_files"
CARD_GROUP: Final = "group"
CARD_LINK: Final = "link"
CARD_TABLE: Final = "table"

#: Action ids of card buttons (``Card.actions``); the summary page wires each to its handler.
ACTION_EXPAND: Final = "expand"
ACTION_GOTO_TARGET: Final = "goto_target"
ACTION_OPEN_TARGET_FILE: Final = "open_target_file"

#: ``H5F_UNLIMITED``: an external raw-data segment that runs to the end of its file.
_UNLIMITED_SIZE: Final = (1 << 64) - 1
_ELLIPSIS: Final = "…"


# ---------------------------------------------------------------------------- records
@dataclass(frozen=True, slots=True)
class OverviewRow:
    """One key/value row of the Inspector's Overview (or of a summary card)."""

    label: str
    value: str
    mono: bool = False  #: shown in the data font
    severity: Severity = "normal"
    hint: str | None = None  #: second line (warning hint, conversion note)
    link: str | None = None  #: object path the value navigates to
    full: str | None = None  #: complete text when ``value`` is clipped (Fields)


@dataclass(frozen=True, slots=True)
class CardTable:
    """A table inside a summary card (Dimensions, Virtual sources, External files)."""

    columns: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]
    #: Per row, per column: the object path the cell navigates to (``()``: no cell links).
    links: tuple[tuple[str | None, ...], ...] = ()
    #: Per row: its severity (``()``: all normal). Status cells of problem rows are warnings.
    severities: tuple[Severity, ...] = ()
    #: Columns holding numbers (right-aligned).
    numeric_columns: tuple[int, ...] = ()
    #: Rows of the source; larger than ``len(rows)`` when only the first ones are listed.
    total: int = 0
    note: str | None = None  #: e.g. "Showing the first 1,024 of 5,000 mappings."
    empty_text: str | None = None  #: shown instead of an empty table


@dataclass(frozen=True, slots=True)
class CardBanner:
    """A banner shown at the top of a card."""

    severity: Literal["info", "warning", "error"]
    message: str


@dataclass(frozen=True, slots=True)
class Card:
    """One card of the center summary. ``title``, ``rows`` and ``tables`` come first (the
    order the UI relies on); the rest is optional per kind."""

    title: str
    rows: tuple[OverviewRow, ...] = ()
    tables: tuple[CardTable, ...] = ()
    key: str = ""  #: one of the ``CARD_*`` constants
    text: str | None = None  #: data-font text block (the Type card's ``DtypeInfo.long``)
    banners: tuple[CardBanner, ...] = ()
    #: Storage card: stored / logical bytes in ``[0, 1]`` for the ratio bar (``None``: no bar).
    bar: float | None = None
    actions: tuple[tuple[str, str], ...] = ()  #: (``ACTION_*`` id, button label)


@dataclass(frozen=True, slots=True)
class AdapterFacts:
    """What the I/O thread found of a dataset's adapter metadata (Milestone 5b, 3.6.5; plain
    values, ``grid_jobs.describe_columns``): a PyTables table's rows (``CLASS="TABLE"``;
    ``None`` for anything else) and its indexed columns (from ``_i_<table>``), and the CF
    ``coordinates`` a variable lists (at most 32) with the one that labels its rows."""

    pytables_rows: int | None = None
    indexed: tuple[str, ...] = ()
    coordinates: tuple[str, ...] = ()
    row_coordinate: str | None = None
    #: ``(top-level member, PyTables tooltip lines)`` of the columns they annotate, so a view
    #: that rebuilds its column specs re-applies them (``colspec.with_notes``)
    column_notes: tuple[tuple[str, str], ...] = ()


# ---------------------------------------------------------------------------- small helpers
_UNSAFE_RE: Final = re.compile(r"[\x00-\x1f\x7f-\x9f\ud800-\udfff]")
_UNSAFE_LONG_RE: Final = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f\ud800-\udfff]")
_ESCAPES: Final[Mapping[str, str]] = {"\n": "\\n", "\r": "\\r", "\t": "\\t"}


def _escape_char(match: re.Match[str]) -> str:
    ch = match.group()
    known = _ESCAPES.get(ch)
    if known is not None:
        return known
    code = ord(ch)
    if 0xDC80 <= code <= 0xDCFF:  # a byte that was not UTF-8 (surrogateescape)
        return f"\\x{code - 0xDC00:02x}"
    if code < 0x100:
        return f"\\x{code:02x}"
    return f"\\u{code:04x}"


def display_text(text: str, *, keep_lines: bool = False) -> str:
    """``text`` safe to show and copy: control characters and lone surrogates (bytes that were
    not UTF-8 in a name or value) become backslash escapes. ``keep_lines`` keeps line breaks
    and tabs."""
    pattern = _UNSAFE_LONG_RE if keep_lines else _UNSAFE_RE
    return pattern.sub(_escape_char, text)


def decode_bytes(raw: bytes, *, keep_lines: bool = False) -> str:
    """``raw`` decoded as UTF-8 and made safe as :func:`display_text` does: bytes that are not
    UTF-8 become ``\\xNN`` and control characters escapes. The same text as
    ``display_text(raw.decode("utf-8", "surrogateescape"), keep_lines=...)``, about twice as
    fast: the decoder writes the escapes of undecodable bytes itself (C level), so the regex's
    Python callback runs only for control characters (1 MB of invalid UTF-8: 92 ms instead of
    231 ms, contract RN9)."""
    return display_text(raw.decode("utf-8", "backslashreplace"), keep_lines=keep_lines)


def display_path(path: str) -> str:
    """The path a user sees for ``path`` (5b rule 64): a table target
    (``"<group>\\x00<part>"``, ``core.adapters.table_target``) is named by its group's path,
    any other path is returned unchanged (callers still pass it through
    :func:`display_text`)."""
    target = split_target(path)
    return path if target is None else target[0]


_TABLE_KIND_TEXTS: Final[Mapping[str, str]] = {
    "pandas_frame": "pandas DataFrame (fixed format)",
    "pandas_frame_table": "pandas DataFrame (table format)",
    "pandas_series": "pandas Series (fixed format)",
    "pandas_series_table": "pandas Series (table format)",
}
_SERIES_KINDS: Final = frozenset({"pandas_series", "pandas_series_table"})
_SOURCES_SHOWN: Final = 3


def table_kind_text(kind: str | None) -> str | None:
    """ "pandas DataFrame (fixed format)", "pandas Series (table format)" … of a table kind
    (``adapters.TableKind``), or ``None``."""
    return _TABLE_KIND_TEXTS.get(kind) if kind is not None else None


def table_text(kind: str | None, rows: int | None = None, columns: int | None = None) -> str | None:
    """5.4's "pandas DataFrame (fixed format) · {rows:,} rows × {cols:,} columns" (a Series:
    "pandas Series (fixed format) · {rows:,} rows"); only the kind's words when ``rows`` is
    not known; ``None`` for a kind that is not a table."""
    words = table_kind_text(kind)
    if words is None:
        return None
    if rows is None:
        return words
    if kind in _SERIES_KINDS or columns is None:
        return f"{words} · {_plural(rows, 'row')}"
    return f"{words} · {_plural(rows, 'row')} × {_plural(columns, 'column')}"


def pytables_text(rows: int, indexed: Sequence[str]) -> str:
    """5.4's "PyTables table · {rows:,} rows · indexed: {names}" ("· no index" without one)."""
    head = f"PyTables table · {_plural(rows, 'row')}"
    if not indexed:
        return f"{head} · no index"
    return f"{head} · indexed: " + ", ".join(display_text(n) for n in indexed)


def coordinates_text(names: Sequence[str], row: str | None = None) -> str:
    """5.4's Coordinates row: the names joined by ", ", then " · rows labelled by {name}"
    when one of them labels the rows."""
    text = ", ".join(display_text(n) for n in names)
    if row is not None:
        text += f" · rows labelled by {display_text(row)}"
    return text


def _plural(n: int, word: str, plural: str | None = None) -> str:
    return f"{n:,} {word if n == 1 else (plural or word + 's')}"


def _dims(values: Sequence[int | None]) -> str:
    return " × ".join("unlimited" if v is None else f"{int(v):,}" for v in values)


def _shape_text(info: NodeInfo) -> str:
    if info.shape is None:
        return "empty (null dataspace)"
    if info.shape == ():
        return "scalar"
    return _dims(info.shape)


def kind_word(kind: NodeKind | int) -> str:
    """Lower-case noun for a node kind (core ``NodeKind``) or a tree row kind (``Kind``)."""
    if isinstance(kind, NodeKind):
        return _NODE_KIND_WORDS[kind]
    try:
        return _ROW_KIND_WORDS[Kind(kind)]
    except ValueError:
        return "object"


_NODE_KIND_WORDS: Final[Mapping[NodeKind, str]] = {
    NodeKind.GROUP: "group",
    NodeKind.DATASET: "dataset",
    NodeKind.DATATYPE: "named datatype",
    NodeKind.SOFT_LINK: "soft link",
    NodeKind.EXTERNAL_LINK: "external link",
    NodeKind.BROKEN_LINK: "broken link",
    NodeKind.UNKNOWN_LINK: "user-defined link",
}
_ROW_KIND_WORDS: Final[Mapping[Kind, str]] = {
    Kind.UNKNOWN: "object",
    Kind.GROUP: "group",
    Kind.DATASET: "dataset",
    Kind.DATATYPE: "named datatype",
    Kind.SOFT: "soft link",
    Kind.EXTERNAL: "external link",
    Kind.BROKEN: "broken link",
    Kind.USER_LINK: "user-defined link",
    Kind.CYCLE: "hard-link cycle",
    Kind.FILE: "file",
    Kind.FILE_ERROR: "file",
    Kind.FILE_OPENING: "file",
    Kind.MORE_BEFORE: "more links",
    Kind.MORE_AFTER: "more links",
}


def _with_article(word: str) -> str:
    return f"{'an' if word[:1] in 'aeiou' else 'a'} {word}"


def link_target_path(info: NodeInfo) -> str | None:
    """Normalised object path a soft link points to (relative targets resolved against the
    link's group); ``None`` for other nodes and external links."""
    link = info.link
    if link is None or link.kind != "soft":
        return None
    if link.path.startswith("/"):
        return normalize_path(link.path)
    parent = info.path.rpartition("/")[0] or "/"
    return normalize_path(f"{parent}/{link.path}")


def chunk_warning(info: NodeInfo, budget_total: int) -> str | None:
    """The proactive warning when decoding one chunk (twice its size if the dataset is
    filtered: the compressed and the decompressed copy) does not fit in the whole budget."""
    chunk = info.chunk_bytes
    if chunk is None or not info.is_dataset:
        return None
    needed = chunk * (2 if info.filters else 1)
    if needed <= budget_total:
        return None
    return (
        f"Chunk too large for memory budget ({fmt_bytes(chunk)} chunk, "
        f"{fmt_bytes(budget_total)} budget). Reading values will need a temporary budget raise."
    )


def _filter_row(f: FilterInfo) -> OverviewRow:
    value = f"{f.name} ({f.id})"
    if f.params:
        value += f" · {f.params}"
    if f.available:
        return OverviewRow("Filter", value)
    return OverviewRow(
        "Filter",
        value + " · not available",
        severity="warning",
        hint=f.hint or "This filter is not installed, so the values cannot be decoded.",
    )


def _fields_row(dtype: DtypeInfo) -> OverviewRow:
    lines = dtype.long.splitlines()
    full = display_text(dtype.long, keep_lines=True)
    if len(lines) <= FIELDS_MAX_LINES:
        return OverviewRow("Fields", full, mono=True)
    shown = "\n".join(lines[:FIELDS_MAX_LINES])
    more = len(lines) - FIELDS_MAX_LINES
    value = f"{display_text(shown, keep_lines=True)}\n{_ELLIPSIS} {more:,} more fields"
    return OverviewRow("Fields", value, mono=True, full=full)


def _fill_text(info: NodeInfo) -> str | None:
    fill = info.fill
    if fill is None:
        return None
    if fill.status == "undefined":
        return "undefined"
    if fill.value is None:
        return "cannot be read"
    text = format_value(fill.value, info.dtype_info, max_chars=PREVIEW_CHARS)
    return f"{text} (default)" if fill.status == "default" else text


def _vds_sentences(info: NodeInfo) -> list[str]:
    """Core's wording for virtual-dataset sources that do not read as their own values."""
    sentences: list[str] = []
    count = info.missing_sources
    if count:
        sentences.append(
            f"{_plural(count, 'source file')} of this virtual dataset "
            f"{'is' if count == 1 else 'are'} missing or cannot be read; "
            f"{'its' if count == 1 else 'their'} part shows the fill value."
        )
    count = info.foreign_sources
    if count:
        sentences.append(
            f"{_plural(count, 'source file')} of this virtual dataset "
            f"{'is' if count == 1 else 'are'} not HDF5; reading "
            f"{'its' if count == 1 else 'their'} part fails."
        )
    count = info.cwd_sources
    if count:
        sentences.append(
            f"{_plural(count, 'source file')} of this virtual dataset "
            f"{'is' if count == 1 else 'are'} not next to it; HDF5 reads a file of the same "
            f"name from the working directory instead, so {'its' if count == 1 else 'their'} "
            "part shows values from another file."
        )
    return sentences


def _unchecked_sentence(info: NodeInfo) -> str | None:
    count = info.unchecked_sources
    if not count:
        return None
    return (
        f"{_plural(count, 'mapping')} of this virtual dataset name source files TinyH5 did not "
        "check (%b series, or more files than it checks); a missing one shows the fill value."
    )


def _missing_externals(info: NodeInfo) -> list[str]:
    return [display_text(f.name) for f in info.external_files if not f.exists]


# ---------------------------------------------------------------------------- overview
def overview_rows(
    info: NodeInfo,
    *,
    budget_total: int,
    table: TablePlan | None = None,
    adapter: AdapterFacts | None = None,
) -> list[OverviewRow]:
    """The Inspector's Overview rows for ``info``, in this order: Path; Kind (with "Link to"
    and "Broken link" rows); Table and Coordinates (Milestone 5b, 5.4); Shape; Max shape; Type;
    Fields; Elements; Logical size; Storage size; Compression ratio; Layout; Chunk shape; Chunk
    size; one Filter row per filter; Fill value; Dimension scales; Dimension labels; Virtual
    sources; External files; Attributes; Children; Index; and the chunk warning. Rows that do
    not apply are left out.

    The Table row describes a pandas key (``info.table_kind`` or a group's ``pandas_type``,
    with ``table``, its plan, when known; a key shown as raw HDF5 gets its "Shown as raw
    HDF5: …" note as the row's hint) or a PyTables table (``adapter.pytables_rows``); the
    Coordinates row the CF ``coordinates`` of ``adapter``. A table target's path is shown as
    its group's (rule 64)."""
    rows: list[OverviewRow] = [
        OverviewRow("Path", display_text(display_path(info.path)), mono=True)
    ]
    rows.extend(_kind_rows(info))
    if info.kind in (NodeKind.BROKEN_LINK, NodeKind.UNKNOWN_LINK):
        return rows
    if info.link is not None and info.target_kind is None:
        return rows  # not resolved (its storage did not answer): nothing known of the target
    rows.extend(_adapter_rows(info, table, adapter))
    dtype = info.dtype_info
    if info.is_dataset:
        rows.append(OverviewRow("Shape", _shape_text(info), mono=True))
        if info.maxshape is not None and info.shape:
            rows.append(OverviewRow("Max shape", _dims(info.maxshape), mono=True))
    if dtype is not None and info.object_kind in (NodeKind.DATASET, NodeKind.DATATYPE):
        rows.append(_type_row(dtype))
        if dtype.hdf5_class == "compound" and dtype.fields:
            rows.append(_fields_row(dtype))
    if info.is_dataset:
        rows.extend(_dataset_rows(info))
    rows.append(OverviewRow("Attributes", f"{info.num_attrs:,}"))
    if info.is_group:
        if info.child_count is not None:
            rows.append(OverviewRow("Children", f"{info.child_count:,}"))
        if info.index_type is not None:
            rows.append(OverviewRow("Index", _index_text(info.index_type)))
    warning = chunk_warning(info, budget_total)
    if warning is not None:
        rows.append(OverviewRow("Memory", warning, severity="error"))
    return rows


def _index_text(index_type: str) -> str:
    return "creation order" if index_type == "creation_order" else "name order"


def _kind_rows(info: NodeInfo) -> list[OverviewRow]:
    word = kind_word(info.kind)
    if info.target_kind is not None and info.target_kind is not info.kind:
        word = f"{word} → {kind_word(info.target_kind)}"
    elif info.is_scale:
        word = f"{word} (dimension scale)"
    rows = [OverviewRow("Kind", word)]
    if info.link is not None:
        rows.append(
            OverviewRow(
                "Link to",
                display_text(info.link.text),
                mono=True,
                link=link_target_path(info) if info.kind is NodeKind.SOFT_LINK else None,
            )
        )
    if info.kind is NodeKind.BROKEN_LINK:
        reason = info.broken_reason or "The link's target cannot be reached."
        rows.append(OverviewRow("Broken link", display_text(reason), severity="error"))
    elif info.kind is NodeKind.UNKNOWN_LINK:
        rows.append(
            OverviewRow("Link", "This user-defined link type is not followed.", severity="warning")
        )
    return rows


def _type_row(dtype: DtypeInfo) -> OverviewRow:
    if dtype.unsupported_reason:
        return OverviewRow(
            "Type",
            display_text(dtype.short),
            mono=True,
            severity="warning",
            hint=display_text(dtype.unsupported_reason),
        )
    note = display_text(dtype.conversion_note) if dtype.conversion_note else None
    return OverviewRow("Type", display_text(dtype.short), mono=True, hint=note)


def _storage_text(info: NodeInfo) -> str:
    if info.storage_pending:
        return "Computing…"
    return fmt_bytes(info.storage_bytes)


def _dataset_rows(info: NodeInfo) -> list[OverviewRow]:
    rows = [
        OverviewRow("Elements", f"{info.size:,}"),
        OverviewRow("Logical size", fmt_bytes(info.logical_bytes)),
        OverviewRow("Storage size", _storage_text(info)),
    ]
    ratio = info.compression_ratio
    if info.filters and ratio is not None and not info.storage_pending:
        rows.append(OverviewRow("Compression ratio", f"{ratio:.2f}×"))
    if info.layout is not None:
        rows.append(OverviewRow("Layout", info.layout.value))
    if info.chunks is not None:
        rows.append(OverviewRow("Chunk shape", _dims(info.chunks), mono=True))
        chunk = info.chunk_bytes
        if chunk is not None:
            rows.append(OverviewRow("Chunk size", fmt_bytes(chunk)))
    rows.extend(_filter_row(f) for f in info.filters)
    fill = _fill_text(info)
    if fill is not None:
        rows.append(OverviewRow("Fill value", fill, mono=True))
    rows.extend(
        OverviewRow(
            f"Dimension {dim} scale",
            display_text(scale.name),
            mono=True,
            link=_navigable(scale.path),
        )
        for dim, scales in enumerate(info.dim_scales)
        for scale in scales
    )
    if any(info.dim_labels):
        labels = ", ".join(display_text(label) if label else "—" for label in info.dim_labels)
        rows.append(OverviewRow("Dimension labels", labels, mono=True))
    if info.is_virtual:
        rows.append(_virtual_row(info))
    if info.external_files:
        rows.append(_external_row(info))
    return rows


def _navigable(path: str | None) -> str | None:
    """``path`` as a link target: a table target leads nowhere in the tree (rule 64)."""
    if path is None or split_target(path) is not None:
        return None
    return path


def _info_table_text(info: NodeInfo, table: TablePlan | None) -> str | None:
    if table is not None:
        return table_text(table.kind, table.rows, len(table.columns))
    kind = info.table_kind
    if kind is None:
        return None
    if info.is_dataset and info.shape:
        return table_text(kind, info.shape[0], len(info.sources))
    return table_text(kind)


def _refused_table(info: NodeInfo) -> str | None:
    """The kind words of a pandas key the inspect could not show as a table (``None`` when it
    is not one, or is a table)."""
    if info.table_kind is not None or not info.table_notes:
        return None
    return table_kind_text(table_kind(info.pandas_type))


def _adapter_rows(
    info: NodeInfo, table: TablePlan | None, adapter: AdapterFacts | None
) -> list[OverviewRow]:
    rows: list[OverviewRow] = []
    text = _info_table_text(info, table)
    notes = table.notes if table is not None else info.table_notes
    if text is not None:
        hint = " ".join(display_text(n) for n in notes) or None
        rows.append(OverviewRow("Table", text, hint=hint))
    else:
        refused = _refused_table(info)
        if refused is not None:
            hint = " ".join(display_text(n) for n in info.table_notes)
            rows.append(OverviewRow("Table", refused, severity="warning", hint=hint))
        elif adapter is not None and adapter.pytables_rows is not None:
            rows.append(OverviewRow("Table", pytables_text(adapter.pytables_rows, adapter.indexed)))
    if adapter is not None and adapter.coordinates:
        rows.append(
            OverviewRow(
                "Coordinates",
                coordinates_text(adapter.coordinates, adapter.row_coordinate),
                mono=True,
            )
        )
    return rows


def _virtual_row(info: NodeInfo) -> OverviewRow:
    parts = [_plural(info.virtual_mappings, "mapping")]
    for count, word in (
        (info.missing_sources, "missing"),
        (info.foreign_sources, "not HDF5"),
        (info.cwd_sources, "from the working directory"),
        (info.unchecked_sources, "not checked"),
    ):
        if count:
            parts.append(f"{count:,} {word}")
    sentences = _vds_sentences(info)
    unchecked = _unchecked_sentence(info)
    if unchecked is not None:
        sentences.append(unchecked)
    severity: Severity = "warning" if _vds_sentences(info) else "normal"
    return OverviewRow(
        "Virtual sources",
        " · ".join(parts),
        severity=severity,
        hint=" ".join(sentences) or None,
    )


def _external_row(info: NodeInfo) -> OverviewRow:
    value = _plural(len(info.external_files), "file")
    missing = _missing_externals(info)
    if not missing:
        return OverviewRow("External files", value)
    return OverviewRow(
        "External files",
        f"{value} · {len(missing):,} missing",
        severity="warning",
        hint="External raw data file missing: " + ", ".join(missing) + ".",
    )


# ---------------------------------------------------------------------------- summary cards
def summary_cards(
    info: NodeInfo,
    stats: GroupStats | None,
    *,
    budget_total: int | None = None,
    table: TablePlan | None = None,
    index_type: str | None = None,
    adapter: AdapterFacts | None = None,
) -> list[Card]:
    """The center summary's cards for ``info`` (the header with icon and name is the page's).

    A link gets its Link card first; a resolved link then gets the cards of its target.
    Datasets: Dimensions, Type, Storage, then Virtual sources and External files when they
    apply; groups: Group (``stats`` from the tree, ``None`` when the tree knows nothing);
    named datatypes: Type. With ``budget_total`` the Storage card carries
    :func:`chunk_warning` as an error banner.

    Milestone 5b (5.4): a pandas key (a group whose inspect set ``table_kind``, or its table
    target; ``table`` its plan when known), a key shown as raw HDF5 (its note) and a PyTables
    table (``adapter``) get a Table card first: the Table row, "Index" ({name} ({type}), a time
    index "(time, {zone or UTC})"; ``index_type`` is the index column's type text), "Stored in"
    ({k} datasets: the first three paths…) and every note as an info banner. A variable with CF
    ``coordinates`` (``adapter``) gets a Coordinates row in its Dimensions card."""
    cards: list[Card] = []
    if info.link is not None or info.kind in (NodeKind.BROKEN_LINK, NodeKind.UNKNOWN_LINK):
        cards.append(_link_card(info))
    if info.kind in (NodeKind.BROKEN_LINK, NodeKind.UNKNOWN_LINK):
        return cards
    if info.link is not None and info.target_kind is None:
        return cards  # not resolved: nothing is known about the target
    card = _table_card(info, table, index_type, adapter)
    if card is not None:
        cards.append(card)
    if info.is_dataset:
        dimensions = _dimensions_card(info)
        if adapter is not None and adapter.coordinates:
            row = OverviewRow(
                "Coordinates",
                coordinates_text(adapter.coordinates, adapter.row_coordinate),
                mono=True,
            )
            dimensions = Card(
                dimensions.title,
                (*dimensions.rows, row),
                dimensions.tables,
                key=dimensions.key,
            )
        cards.append(dimensions)
        cards.append(_type_card(info.dtype_info))
        cards.append(_storage_card(info, budget_total))
        if info.is_virtual:
            cards.append(_virtual_card(info))
        if info.external_files:
            cards.append(_external_card(info))
    elif info.is_group:
        cards.append(_group_card(info, stats))
    elif info.object_kind is NodeKind.DATATYPE:
        cards.append(_type_card(info.dtype_info))
    return cards


def _table_index_text(plan: TablePlan, index_type: str | None) -> str | None:
    index = plan.index
    if index is None:
        return None
    name = display_text(plan.index_name)
    hint = index.hint
    if hint is not None and hint.startswith("datetime64"):
        return f"{name} (time, {display_text(index.tz) if index.tz else 'UTC'})"
    if index_type is None:
        if hint is not None and hint.startswith("timedelta64"):
            index_type = "duration"
        elif hint is not None and hint.startswith("bytes"):
            index_type = "text"
        elif hint == "bool":
            index_type = "bool"
    return f"{name} ({display_text(index_type)})" if index_type else name


def _stored_text(plan: TablePlan) -> str:
    paths = list(plan.sources)
    if plan.index is not None and plan.index.source not in paths:
        paths.append(plan.index.source)
    shown = ", ".join(display_text(p) for p in paths[:_SOURCES_SHOWN])
    more = "…" if len(paths) > _SOURCES_SHOWN else ""
    return f"{_plural(len(paths), 'dataset')}: {shown}{more}"


def _table_card(
    info: NodeInfo, table: TablePlan | None, index_type: str | None, adapter: AdapterFacts | None
) -> Card | None:
    rows: list[OverviewRow] = []
    notes: tuple[str, ...] = ()
    text = _info_table_text(info, table)
    if text is not None:
        rows.append(OverviewRow("Table", text))
        notes = table.notes if table is not None else info.table_notes
        if table is not None:
            index = _table_index_text(table, index_type)
            if index is not None:
                rows.append(OverviewRow("Index", index))
            rows.append(OverviewRow("Stored in", _stored_text(table), mono=True))
    else:
        refused = _refused_table(info)
        if refused is not None:
            rows.append(OverviewRow("Table", refused))
            notes = info.table_notes
        elif adapter is not None and adapter.pytables_rows is not None:
            rows.append(OverviewRow("Table", pytables_text(adapter.pytables_rows, adapter.indexed)))
        else:
            return None
    banners = tuple(CardBanner("info", display_text(n)) for n in notes)
    return Card("Table", tuple(rows), key=CARD_TABLE, banners=banners)


def _link_card(info: NodeInfo) -> Card:
    rows: list[OverviewRow] = []
    actions: list[tuple[str, str]] = []
    target = link_target_path(info)
    if info.link is not None:
        rows.append(OverviewRow("Target", display_text(info.link.text), mono=True, link=target))
    rows.append(OverviewRow("Kind", kind_word(info.kind)))
    if info.kind is NodeKind.BROKEN_LINK:
        reason = info.broken_reason or "The link's target cannot be reached."
        rows.append(OverviewRow("Resolution", display_text(reason), severity="error"))
    elif info.kind is NodeKind.UNKNOWN_LINK:
        rows.append(
            OverviewRow(
                "Resolution", "This user-defined link type is not followed.", severity="warning"
            )
        )
    elif info.target_kind is None:
        rows.append(OverviewRow("Resolution", "Not resolved yet"))
    else:
        rows.append(
            OverviewRow("Resolution", f"Resolves to {_with_article(kind_word(info.target_kind))}")
        )
    if info.kind is NodeKind.SOFT_LINK and target is not None:
        actions.append((ACTION_GOTO_TARGET, "Go to Target"))
    if info.kind is NodeKind.EXTERNAL_LINK:
        actions.append((ACTION_OPEN_TARGET_FILE, "Open Target File"))
    return Card("Link", tuple(rows), key=CARD_LINK, actions=tuple(actions))


def _dimensions_card(info: NodeInfo) -> Card:
    columns = ("Dimension", "Size", "Max size", "Label", "Scales")
    if not info.shape:
        empty = "Scalar: one element." if info.shape == () else "Empty dataspace: no elements."
        table = CardTable(columns, (), empty_text=empty)
        return Card("Dimensions", (), (table,), key=CARD_DIMENSIONS)
    rows: list[tuple[str, ...]] = []
    links: list[tuple[str | None, ...]] = []
    maxshape = info.maxshape
    for dim, size in enumerate(info.shape):
        limit: int | None = size
        if maxshape is not None and dim < len(maxshape):
            limit = maxshape[dim]
        label = info.dim_labels[dim] if dim < len(info.dim_labels) else ""
        scales = info.dim_scales[dim] if dim < len(info.dim_scales) else ()
        names = ", ".join(display_text(s.name) for s in scales)
        first = next((_navigable(s.path) for s in scales if _navigable(s.path) is not None), None)
        rows.append(
            (
                str(dim),
                f"{size:,}",
                "unlimited" if limit is None else f"{limit:,}",
                display_text(label),
                names,
            )
        )
        links.append((None, None, None, None, first))
    has_links = any(row[-1] is not None for row in links)
    table = CardTable(
        columns,
        tuple(rows),
        links=tuple(links) if has_links else (),
        numeric_columns=(0, 1, 2),
        total=len(rows),
    )
    return Card("Dimensions", (), (table,), key=CARD_DIMENSIONS)


def _type_card(dtype: DtypeInfo | None) -> Card:
    if dtype is None:
        return Card("Type", (OverviewRow("Type", "unknown"),), key=CARD_TYPE)
    rows = [_type_row(dtype)]
    return Card("Type", tuple(rows), key=CARD_TYPE, text=display_text(dtype.long, keep_lines=True))


def _chunks_per_dim(info: NodeInfo) -> tuple[int, ...] | None:
    if info.chunks is None or info.shape is None or len(info.chunks) != len(info.shape):
        return None
    return tuple(
        ceil_div(s, c) if c > 0 else 0 for s, c in zip(info.shape, info.chunks, strict=True)
    )


def _storage_card(info: NodeInfo, budget_total: int | None) -> Card:
    logical = info.logical_bytes
    rows = [
        OverviewRow("Logical size", f"{fmt_bytes(logical)} ({logical:,} bytes)"),
        OverviewRow(
            "Stored size",
            "Computing…"
            if info.storage_pending
            else f"{fmt_bytes(info.storage_bytes)} ({info.storage_bytes:,} bytes)",
        ),
    ]
    ratio = info.compression_ratio
    if info.filters and ratio is not None and not info.storage_pending:
        rows.append(OverviewRow("Compression ratio", f"{ratio:.2f}×"))
    if info.layout is not None:
        rows.append(OverviewRow("Layout", info.layout.value))
    if info.chunks is not None:
        rows.append(OverviewRow("Chunk shape", _dims(info.chunks), mono=True))
        chunk = info.chunk_bytes
        if chunk is not None:
            rows.append(OverviewRow("Chunk size", fmt_bytes(chunk)))
        per_dim = _chunks_per_dim(info)
        if per_dim is not None:
            rows.append(OverviewRow("Chunks per dimension", _dims(per_dim), mono=True))
            rows.append(OverviewRow("Chunks", f"{iprod(per_dim):,}"))
    rows.extend(_filter_row(f) for f in info.filters)
    if info.layout is Layout.VIRTUAL:
        rows.append(OverviewRow("Note", "A virtual dataset stores no values of its own."))
    banners: tuple[CardBanner, ...] = ()
    warning = chunk_warning(info, budget_total) if budget_total is not None else None
    if warning is not None:
        banners = (CardBanner("error", warning),)
    bar: float | None = None
    if not info.storage_pending and logical > 0 and info.layout is not Layout.VIRTUAL:
        bar = min(1.0, info.storage_bytes / logical)
    return Card("Storage", tuple(rows), key=CARD_STORAGE, banners=banners, bar=bar)


def _source_status(source: VirtualSource) -> tuple[str, Severity]:
    if source.problem == "not readable":
        return "Not readable", "warning"
    if source.problem is not None:
        return "Not HDF5", "warning"
    if source.cwd_path is not None:
        return "Working directory", "warning"
    if source.exists is None:
        return ("Pattern (not checked)" if source.is_pattern else "Not checked"), "normal"
    if not source.exists:
        return "Missing", "warning"
    return "OK", "normal"


def _virtual_card(info: NodeInfo) -> Card:
    sources = info.virtual_sources[:TABLE_MAX_ROWS]
    rows: list[tuple[str, ...]] = []
    severities: list[Severity] = []
    for source in sources:
        status, severity = _source_status(source)
        rows.append((display_text(source.filename), display_text(source.dataset), status))
        severities.append(severity)
    total = max(info.virtual_mappings, len(info.virtual_sources))
    note = None
    if total > len(rows):
        note = f"Showing the first {len(rows):,} of {total:,} mappings."
    table = CardTable(
        ("File", "Dataset", "Status"),
        tuple(rows),
        severities=tuple(severities) if any(s != "normal" for s in severities) else (),
        total=total,
        note=note,
        empty_text="This virtual dataset has no mappings.",
    )
    banners: list[CardBanner] = []
    missing = info.missing_sources
    if missing:
        banners.append(
            CardBanner(
                "warning",
                f"{missing:,} of {total:,} source files {'is' if missing == 1 else 'are'} "
                f"missing: {'its' if missing == 1 else 'their'} part reads as the fill value",
            )
        )
    foreign = info.foreign_sources
    if foreign:
        banners.append(
            CardBanner(
                "warning",
                f"{foreign:,} of {total:,} source files {'is' if foreign == 1 else 'are'} "
                f"not HDF5: reading {'its' if foreign == 1 else 'their'} part fails",
            )
        )
    cwd = info.cwd_sources
    if cwd:
        banners.append(
            CardBanner(
                "warning",
                f"{cwd:,} of {total:,} source files {'is' if cwd == 1 else 'are'} read from "
                "the working directory: their values come from another file",
            )
        )
    unchecked = _unchecked_sentence(info)
    if unchecked is not None:
        banners.append(CardBanner("info", unchecked))
    return Card("Virtual sources", (), (table,), key=CARD_VIRTUAL_SOURCES, banners=tuple(banners))


def _external_size(f: ExternalFile) -> str:
    return "to end of file" if f.size >= _UNLIMITED_SIZE else fmt_bytes(f.size)


def _external_card(info: NodeInfo) -> Card:
    files = info.external_files[:TABLE_MAX_ROWS]
    rows = tuple(
        (
            display_text(f.name),
            f"{f.offset:,}",
            _external_size(f),
            "OK" if f.exists else "Missing",
        )
        for f in files
    )
    severities: tuple[Severity, ...] = tuple("normal" if f.exists else "warning" for f in files)
    total = len(info.external_files)
    table = CardTable(
        ("File", "Offset", "Size", "Status"),
        rows,
        severities=severities if any(s != "normal" for s in severities) else (),
        numeric_columns=(1, 2),
        total=total,
        note=f"Showing the first {len(rows):,} of {total:,} files." if total > len(rows) else None,
    )
    banners: tuple[CardBanner, ...] = ()
    missing = _missing_externals(info)
    if missing:
        banners = (
            CardBanner("error", "External raw data file missing: " + ", ".join(missing) + "."),
        )
    return Card("External files", (), (table,), key=CARD_EXTERNAL_FILES, banners=banners)


def group_count_text(info: NodeInfo, stats: GroupStats | None) -> str:
    """ "2,000,004 links", "1,000+ links (counting...)", "Empty group" or "Counting links..."."""
    total = info.child_count
    if total is None and stats is not None:
        total = stats.total
        if total is None and stats.exhausted:
            total = stats.base + stats.loaded
    if total is not None:
        return "Empty group" if total == 0 else _plural(total, "link")
    known = stats.base + stats.loaded if stats is not None else 0
    if known > 0:
        return f"{known:,}+ links (counting...)"
    return "Counting links..."


def _loaded_kinds(stats: GroupStats) -> str:
    parts = [
        _plural(n, word)
        for n, word in (
            (stats.groups, "group"),
            (stats.datasets, "dataset"),
            (stats.links, "link"),
            (stats.others, "other"),
        )
        if n
    ]
    return ", ".join(parts) if parts else "none"


def _group_card(info: NodeInfo, stats: GroupStats | None) -> Card:
    count = group_count_text(info, stats)
    rows = [
        OverviewRow("Links", count),
        OverviewRow("Attributes", f"{info.num_attrs:,}"),
    ]
    if info.index_type is not None:
        rows.append(OverviewRow("Index", _index_text(info.index_type)))
    if stats is not None:
        loaded = f"{stats.loaded:,} loaded"
        if stats.base > 0 and stats.loaded > 0:
            loaded += f" (links {stats.base + 1:,}-{stats.base + stats.loaded:,})"
        rows.append(OverviewRow("Loaded", loaded))
        if stats.loaded:
            rows.append(OverviewRow("Among loaded", _loaded_kinds(stats)))
    actions: tuple[tuple[str, str], ...] = ()
    if count != "Empty group" and _tree_can_expand(info, stats):
        actions = ((ACTION_EXPAND, "Expand in Tree"),)
    return Card("Group", tuple(rows), key=CARD_GROUP, actions=actions)


def _tree_can_expand(info: NodeInfo, stats: GroupStats | None) -> bool:
    """Whether "Expand in Tree" would do something: the selected row is the group itself (a
    link to a group is not expandable in the tree, contract 7.6; its Link card goes there),
    the tree expands such rows (not a hard-link cycle) and has not expanded this one."""
    if info.link is not None:
        return False
    return stats is None or (stats.expandable and not stats.expanded)


# ---------------------------------------------------------------------------- format_value
class _Full(Exception):
    """Raised by :class:`_Out` once the text reached its limit."""


class _Out:
    """Text under construction with a hard character limit."""

    __slots__ = ("clipped", "limit", "parts", "size")

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self.parts: list[str] = []
        self.size = 0
        self.clipped = False

    def add(self, text: str) -> None:
        room = self.limit - self.size
        if len(text) <= room:
            self.parts.append(text)
            self.size += len(text)
            return
        if room > 0:
            self.parts.append(text[:room])
            self.size = self.limit
        self.clipped = True
        raise _Full

    @property
    def room(self) -> int:
        return self.limit - self.size

    def text(self) -> str:
        joined = "".join(self.parts)
        return joined + _ELLIPSIS if self.clipped else joined


@dataclass(frozen=True, slots=True)
class _Style:
    long: bool
    enum_labels: Mapping[int, str] | None
    float_type: type[np.floating[Any]] | None  # float32/float16 values read as Python floats
    fields: Mapping[str, DtypeInfo]


def _style_for(dtype: DtypeInfo | None, *, long: bool) -> _Style:
    if dtype is None:
        return _Style(long, None, None, {})
    float_type: type[np.floating[Any]] | None = None
    numpy_dtype = dtype.numpy if dtype.numpy is not None else dtype.read_dtype
    if numpy_dtype is not None and numpy_dtype.kind == "f" and numpy_dtype.itemsize in (2, 4):
        float_type = np.float16 if numpy_dtype.itemsize == 2 else np.float32
    labels = dtype.enum_labels if dtype.is_enum else None
    fields: dict[str, DtypeInfo] = {}
    member: FieldInfo
    for member in dtype.fields:
        fields[member.name] = member.type
    return _Style(long, labels, float_type, fields)


def format_value(value: object, dtype: DtypeInfo | None, *, max_chars: int) -> str:
    """``value`` (an attribute or fill value as core returns it) as text of at most
    ``max_chars`` characters, plus "…" when clipped.

    Bytes are decoded as UTF-8 with escapes for undecodable bytes; strings show control
    characters and undecodable bytes as escapes; enums show their labels; float32 values keep
    their shortest float32 form; arrays and sequences are written element by element and the
    work stops as soon as the text is full, so a value of millions of elements costs about
    ``max_chars`` of work. Below :data:`LONG_FORM_MIN_CHARS` the text is one line."""
    if max_chars < 0:
        raise ValueError(f"max_chars must be >= 0, got {max_chars}")
    out = _Out(max_chars)
    style = _style_for(dtype, long=max_chars >= LONG_FORM_MIN_CHARS)
    with contextlib.suppress(_Full):
        _write(value, style, out, top=True, depth=0)
    return out.text()


def _is_h5py_empty(value: object) -> bool:
    cls = type(value)
    return cls.__name__ == "Empty" and cls.__module__.startswith("h5py")


def _text_of(raw: str | bytes, style: _Style, *, top: bool) -> str:
    if top and isinstance(raw, bytes):
        return decode_bytes(raw, keep_lines=style.long)
    # Quoted (nested) strings escape their backslashes first, so undecodable bytes must stay
    # surrogates until display_text writes their escapes.
    text = raw.decode("utf-8", "surrogateescape") if isinstance(raw, bytes) else raw
    if top:
        return display_text(text, keep_lines=style.long)
    escaped = text.replace("\\", "\\\\").replace('"', '\\"')
    return '"' + display_text(escaped) + '"'


def _bounded_text(raw: str | bytes, out: _Out) -> str | bytes:
    """A prefix of ``raw`` long enough to fill ``out`` (decoding and escaping never shorten
    text below one character per four bytes), so a huge string costs only what is shown."""
    keep = out.room + 2 if isinstance(raw, str) else 4 * out.room + 8
    return raw[:keep] if len(raw) > keep else raw


def _float_text(value: float, style: _Style) -> str:
    if style.float_type is not None:
        return str(style.float_type(value))
    return repr(value)


def _scalar_text(value: object, style: _Style, out: _Out, *, top: bool) -> str | None:
    """Text of a scalar, or ``None`` when ``value`` is a container."""
    if value is None:
        return "None"
    if isinstance(value, (bool, np.bool_)):
        return "True" if value else "False"
    if isinstance(value, (np.datetime64, np.timedelta64)):  # timedelta64 is an np.integer
        return str(value)
    if isinstance(value, (int, np.integer)):
        if style.enum_labels is not None:
            label = style.enum_labels.get(int(value))
            if label is not None:
                return display_text(label)
        return str(int(value))
    if isinstance(value, (np.floating, np.complexfloating)):  # before float: np.float64 is one
        return str(value)
    if isinstance(value, float):
        return _float_text(value, style)
    if isinstance(value, complex):
        return repr(value)
    if isinstance(value, (str, bytes)):
        return _text_of(_bounded_text(value, out), style, top=top)
    if isinstance(value, np.void) and value.dtype.names is None:
        raw = value.tobytes()[: out.room // 2 + 2]
        return "0x" + raw.hex() if raw else "0x"
    if _is_h5py_empty(value):
        return "empty"
    if isinstance(value, (np.ndarray, list, tuple, np.void)):
        return None
    text = str(value)
    return display_text(text[: out.room + 2])


def _write(value: object, style: _Style, out: _Out, *, top: bool, depth: int) -> None:
    text = _scalar_text(value, style, out, top=top)
    if text is not None:
        out.add(text)
        return
    if isinstance(value, np.void):  # structured scalar
        _write_record(value, style, out, depth)
    elif isinstance(value, np.ndarray):
        if value.ndim == 0:
            _write(value[()], style, out, top=top, depth=depth)
        else:
            _write_array(value, style, out, depth)
    elif isinstance(value, (list, tuple)):
        # Every element takes at least one character plus the separator: never look further.
        count = min(len(value), out.room // 2 + 2)
        _write_items(value[:count], style, out, depth, more=count < len(value), separator=", ")


def _write_record(value: np.void, style: _Style, out: _Out, depth: int) -> None:
    names = value.dtype.names or ()
    out.add("(")
    for i, name in enumerate(names):
        if i:
            out.add(", ")
        out.add(f"{display_text(name)}=")
        member = _style_for(style.fields.get(name), long=False)
        _write(value[name], member, out, top=False, depth=depth + 1)
    out.add(")")


def _write_items(
    items: Sequence[object], style: _Style, out: _Out, depth: int, *, more: bool, separator: str
) -> None:
    """``[a, b, …]``; ``more`` adds the "…" of elements left out."""
    out.add("[")
    for i, item in enumerate(items):
        if i:
            out.add(separator)
        _write(item, style, out, top=False, depth=depth + 1)
    if more:
        out.add(separator if items else "")
        out.add(_ELLIPSIS)
    out.add("]")


def _head_items(arr: np.ndarray[Any, Any], count: int) -> Sequence[object]:
    """The first ``count`` elements of a 1-D array as Python objects where that is exact and
    cheap (integers, float64), else as NumPy scalars."""
    head = arr[:count]
    if head.dtype.kind in "biu" or (head.dtype.kind == "f" and head.dtype.itemsize == 8):
        items: list[object] = head.tolist()
        return items
    return [head[i] for i in range(len(head))]


def _write_array(arr: np.ndarray[Any, Any], style: _Style, out: _Out, depth: int) -> None:
    count = min(arr.shape[0], out.room // 2 + 2)
    more = count < arr.shape[0]
    if arr.ndim == 1:
        _write_items(_head_items(arr, count), style, out, depth, more=more, separator=", ")
        return
    separator = ",\n" + " " * (depth + 1) if style.long and depth == 0 else ", "
    out.add("[")
    for i in range(count):
        if i:
            out.add(separator)
        _write_array(arr[i], style, out, depth + 1)
    if more:
        out.add(separator)
        out.add(_ELLIPSIS)
    out.add("]")
