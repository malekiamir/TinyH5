"""Memory and work estimates for a planned read, and the read-or-refuse decision.

Pure arithmetic on a :class:`~tinyh5.core.selection.BlockPlan` and a few dataset facts
(:class:`CostInputs`); nothing here touches h5py. :func:`estimate` computes what a read holds
at its peak (output + one block + transient decode memory + HDF5's conversion buffer + the
source files a virtual dataset holds open) and how much work it does (output + every
decompressed chunk + the chunk cache). :func:`check` refuses a read that cannot fit, in a fixed
order, with typed errors the UI shows inline; a refusal for memory records the temporary budget
raise that would let the read through (:func:`required_raise`). Shrinking blocks to make a read
fit is the Slicer's job, not this module's.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final, Literal, TypeAlias

from tinyh5.core.budget import READ_SCRATCH, MemoryBudget
from tinyh5.core.errors import (
    BudgetExceededError,
    ChunkTooLargeError,
    ReadTooExpensiveError,
    TinyH5Error,
)
from tinyh5.core.selection import BlockPlan
from tinyh5.core.util import KiB, MiB, fmt_bytes, fmt_count, iprod

#: HDF5's default type-conversion buffer, held while a read converts byte order, selects
#: compound members or builds vlen objects. Measured: ``H5Pget_buffer`` on a default dataset
#: transfer property list returns 1,048,576 bytes (HDF5 2.0.0 bundled with h5py 3.16.0).
CONVERSION_BUFFER: Final = 1 * MiB
#: Memory HDF5 holds per source file a virtual dataset has open (file structures, metadata
#: cache, sieve buffer). Measured as RSS growth while reading 10 to 300 sources of 16 × 4
#: float32 one by one: 622 KiB per source at 10, 568 KiB at 300 (macOS arm64, HDF5 2.0.0).
#: Sources with large chunk indexes can cache more metadata than this.
SOURCE_FILE_OVERHEAD: Final = 640 * KiB

LayoutName: TypeAlias = Literal["compact", "contiguous", "chunked", "virtual"]  # noqa: UP040
LAYOUTS: Final[tuple[LayoutName, ...]] = ("compact", "contiguous", "chunked", "virtual")

#: Hint attached when the output array alone does not fit.
OUTPUT_HINT: Final = "Select fewer rows or columns, or raise the memory budget in Settings."
#: Hint attached when decoding one chunk takes more memory than is free, though not more than
#: the whole budget: selecting less cannot help, freeing memory or a temporary raise can.
DECODE_HINT: Final = (
    "Decoding one chunk of this dataset needs more memory than is free right now. Close other "
    "views to free memory, or raise the memory budget temporarily."
)
#: Attribute of a refusal holding :func:`required_raise`'s value (kept by pickling).
_RAISE_ATTR: Final = "required_raise"


@dataclass(frozen=True, slots=True)
class CostInputs:
    """Everything the estimator needs to know about the dataset and the memory type."""

    layout: LayoutName
    file_itemsize: int
    mem_itemsize: int
    chunk_bytes: int  # decompressed bytes of one full chunk; 0 unless chunked
    filtered: bool  # the dataset has at least one filter
    rdcc_bytes: int  # this dataset's chunk cache (held by the hdf5_caches account)
    vlen_bytes_per_element: int  # estimated Python-object bytes per element; 0 for numeric
    needs_conversion: bool  # memory type differs from file type (byte order, field subset, vlen)
    # Virtual datasets only. The source datasets the read touches: decompressed bytes of the
    # chunk whose decode needs the most memory (0 when no source is chunked), whether that
    # source is filtered, and how many source files HDF5 holds open at once during the read.
    source_chunk_bytes: int = 0
    source_filtered: bool = False
    source_files: int = 0

    def __post_init__(self) -> None:
        if self.layout not in LAYOUTS:
            raise ValueError(f"unknown layout {self.layout!r}; expected one of {LAYOUTS}")
        for name in (
            "file_itemsize",
            "mem_itemsize",
            "chunk_bytes",
            "rdcc_bytes",
            "vlen_bytes_per_element",
            "source_chunk_bytes",
            "source_files",
        ):
            value = getattr(self, name)
            if value < 0:
                raise ValueError(f"{name} must be >= 0, got {value}")
        if self.layout != "chunked" and self.chunk_bytes:
            raise ValueError(f"chunk_bytes must be 0 for a {self.layout} dataset")
        if self.layout != "virtual" and (
            self.source_chunk_bytes or self.source_filtered or self.source_files
        ):
            raise ValueError(f"source_* inputs are for virtual datasets, not {self.layout}")

    @property
    def source_decode_bytes(self) -> int:
        """Transient memory to decode one source chunk. The sources inherit the virtual
        dataset's 0-byte chunk cache, so every chunk bypasses it: compressed input plus decoded
        output when filtered, the chunk itself otherwise."""
        return self.source_chunk_bytes * (2 if self.source_filtered else 1)


@dataclass(frozen=True, slots=True)
class ReadCost:
    """The estimate for one read. All sizes are bytes (exact Python ints)."""

    output_bytes: int  # Π out_shape × mem_itemsize + vlen estimate for the output
    block_bytes: int  # largest block buffer (+ its vlen estimate); 0 if read into the output
    decompress_bytes: int  # transient decode memory
    conversion_bytes: int  # CONVERSION_BUFFER if the read converts types, else 0
    rdcc_bytes: int  # the dataset's chunk cache: reported, not reserved again
    chunk_bytes: int
    n_blocks: int
    n_chunks: int
    read_bytes: int  # decompressed bytes processed (chunks for chunked data, else blocks)
    approximate: bool  # vlen sizes or virtual sources make the numbers estimates
    source_bytes: int = 0  # source files of a virtual dataset held open at once

    @property
    def peak(self) -> int:
        """Bytes held at once: output + one block + decode memory + conversion buffer + open
        virtual-dataset sources."""
        return (
            self.output_bytes
            + self.block_bytes
            + self.decompress_bytes
            + self.conversion_bytes
            + self.source_bytes
        )

    @property
    def total_work(self) -> int:
        """Output plus every byte decompressed plus the chunk cache."""
        return self.output_bytes + self.read_bytes + self.rdcc_bytes

    def describe(self) -> str:
        """One-line summary, e.g. ``"needs 12.0 MB: output 4.0 MB, block 2.0 MB, decode
        6.0 MB; 3 blocks, 12 chunks, total work 60.0 MB"`` (zero terms are left out)."""
        terms = [f"output {fmt_bytes(self.output_bytes)}"]
        if self.block_bytes:
            terms.append(f"block {fmt_bytes(self.block_bytes)}")
        if self.decompress_bytes:
            terms.append(f"decode {fmt_bytes(self.decompress_bytes)}")
        if self.conversion_bytes:
            terms.append(f"conversion {fmt_bytes(self.conversion_bytes)}")
        if self.source_bytes:
            terms.append(f"source files {fmt_bytes(self.source_bytes)}")
        about = "about " if self.approximate else ""
        work = [_plural(self.n_blocks, "block")]
        if self.chunk_bytes:
            work.append(_plural(self.n_chunks, "chunk"))
        work.append(f"total work {fmt_bytes(self.total_work)}")
        return f"needs {about}{fmt_bytes(self.peak)}: {', '.join(terms)}; {', '.join(work)}"


def _plural(n: int, noun: str) -> str:
    return f"{fmt_count(n)} {noun}{'' if n == 1 else 's'}"


def estimate(
    plan: BlockPlan, out_shape: tuple[int, ...], inputs: CostInputs, *, direct: bool
) -> ReadCost:
    """Estimate the memory and work of reading ``plan`` into an array of ``out_shape``.

    ``direct`` means values are read straight into the output (no block buffer). Transient
    decode memory: chunked + filtered ``chunk_bytes × (2 if chunk_bytes > rdcc_bytes else 1)``;
    chunked unfiltered ``chunk_bytes`` if the chunk bypasses the cache (larger than it), else 0;
    virtual ``block_bytes`` + :attr:`CostInputs.source_decode_bytes`; contiguous and compact 0.
    A virtual read also holds ``source_files ×`` :data:`SOURCE_FILE_OVERHEAD`, and its work
    counts one source chunk per block. A filtered chunk that bypasses the cache is decoded once
    per block that reads part of it, so its work counts ``n_blocks`` chunks, not ``n_chunks``.
    A plan that touches nothing (an empty selection) decodes, converts and opens nothing.
    """
    per_element = inputs.mem_itemsize + inputs.vlen_bytes_per_element
    touched = plan.n_blocks > 0
    output_bytes = iprod(out_shape) * per_element
    block_bytes = 0 if direct else plan.max_block_nelems * per_element
    chunk_bytes = inputs.chunk_bytes
    if not touched:
        decompress_bytes = 0
    elif inputs.layout == "chunked":
        bypass = chunk_bytes > inputs.rdcc_bytes  # HDF5 does not cache chunks bigger than it
        if inputs.filtered:
            decompress_bytes = chunk_bytes * (2 if bypass else 1)
        else:
            decompress_bytes = chunk_bytes if bypass else 0
    elif inputs.layout == "virtual":
        decompress_bytes = block_bytes + inputs.source_decode_bytes
    else:
        decompress_bytes = 0
    if inputs.layout == "chunked":
        redecoded = inputs.filtered and chunk_bytes > inputs.rdcc_bytes
        read_bytes = (plan.n_blocks if redecoded else plan.n_chunks) * chunk_bytes
    else:
        read_bytes = plan.total_nelems * per_element + plan.n_blocks * inputs.source_chunk_bytes
    return ReadCost(
        output_bytes=output_bytes,
        block_bytes=block_bytes,
        decompress_bytes=decompress_bytes,
        conversion_bytes=CONVERSION_BUFFER if inputs.needs_conversion and touched else 0,
        rdcc_bytes=inputs.rdcc_bytes,
        chunk_bytes=chunk_bytes,
        n_blocks=plan.n_blocks,
        n_chunks=plan.n_chunks,
        read_bytes=read_bytes,
        approximate=inputs.vlen_bytes_per_element > 0 or inputs.layout == "virtual",
        source_bytes=inputs.source_files * SOURCE_FILE_OVERHEAD if touched else 0,
    )


def headroom(budget: MemoryBudget, allow_temporary_budget: int = 0) -> int:
    """Bytes a read may hold: everything free in the budget (a read borrows beyond the
    read_scratch share, other accounts' usage counts) plus a user-approved temporary raise."""
    if allow_temporary_budget < 0:
        raise ValueError(f"allow_temporary_budget must be >= 0, got {allow_temporary_budget}")
    return budget.available(READ_SCRATCH, borrow=True) + allow_temporary_budget


def _refusal[E: TinyH5Error](error: E, cost: ReadCost, raise_by: int | None) -> E:
    error.detail = cost.describe()
    if raise_by is not None:
        setattr(error, _RAISE_ATTR, raise_by)
    return error


def required_raise(error: BaseException) -> int | None:
    """The smallest ``allow_temporary_budget`` (bytes) with which a read that :func:`check`
    refused for memory passes every memory check, as of the refusal: set on its
    :class:`ChunkTooLargeError` and :class:`BudgetExceededError` (and kept when the error is
    pickled), so the UI can offer a temporary raise that works. ``None`` for other errors."""
    value = getattr(error, _RAISE_ATTR, None)
    return value if isinstance(value, int) else None


def _refused_chunk(cost: ReadCost, inputs: CostInputs) -> int:
    """Decompressed bytes of the one chunk every block of the read decodes: the dataset's own
    chunk, or the largest source chunk of a virtual dataset; 0 when the read decodes none."""
    if inputs.layout == "chunked" and cost.n_chunks > 0:
        return inputs.chunk_bytes
    if inputs.layout == "virtual" and cost.n_blocks > 0:
        return inputs.source_chunk_bytes
    return 0


def _floor(cost: ReadCost, inputs: CostInputs) -> int:
    """Memory the read needs however little it selects: the decode of one chunk (one source
    chunk and one open source file for a virtual dataset), HDF5's conversion buffer and one
    output element. No block plan can bring the peak below it."""
    if inputs.layout == "chunked":
        decode = cost.decompress_bytes  # one chunk's buffers, whatever the selection
    elif inputs.layout == "virtual":
        decode = inputs.source_decode_bytes + (SOURCE_FILE_OVERHEAD if cost.source_bytes else 0)
    else:
        decode = 0
    element = inputs.mem_itemsize + inputs.vlen_bytes_per_element
    return decode + cost.conversion_bytes + (element if cost.n_blocks else 0)


def check(
    cost: ReadCost,
    inputs: CostInputs,
    budget: MemoryBudget,
    *,
    allow_temporary_budget: int = 0,
    max_total_work: int | None = None,
) -> None:
    """Refuse a read that cannot be done; return quietly when it can.

    Checks, in order: (1) a read decoding a chunk (of a chunked dataset, or of a virtual
    dataset's sources) that is bigger than the whole budget plus any approved raise, or whose
    decode needs more than that even for one element (a filtered chunk bypassing the cache
    takes twice its size), raises :class:`ChunkTooLargeError`; (2) an output bigger than
    :func:`headroom` raises :class:`BudgetExceededError` (``needed`` = output;
    :data:`OUTPUT_HINT` only when the output alone exceeds the ``read_scratch`` share plus any
    approved raise, else the error's default hint, ``errors.BUDGET_HINT``: other holders use the
    budget, and a smaller selection would not help); (3) a peak bigger than the headroom raises
    :class:`BudgetExceededError` (``needed`` = peak; when even the smallest selection does not
    fit what is free, :data:`DECODE_HINT` if one chunk's decode is why, else the default hint;
    otherwise :data:`OUTPUT_HINT`); (4) ``total_work`` above ``max_total_work`` raises
    :class:`ReadTooExpensiveError`.
    Every error's ``detail`` is :meth:`ReadCost.describe`; (1) to (3) also record
    :func:`required_raise`, ``max(0, peak - free memory)``.
    """
    room = headroom(budget, allow_temporary_budget)  # validates allow_temporary_budget
    raise_by = max(0, cost.peak - (room - allow_temporary_budget))
    limit = budget.total + allow_temporary_budget
    chunk = _refused_chunk(cost, inputs)
    floor = _floor(cost, inputs)
    if chunk and (chunk > limit or floor > limit):
        raise _refusal(ChunkTooLargeError(chunk, budget.total), cost, raise_by)
    if cost.output_bytes > room:
        # Only a selection larger than the read share is the selection's fault; a small one is
        # refused because other holders (caches, plots, open files) use the budget.
        too_big = cost.output_bytes > budget.limit(READ_SCRATCH) + allow_temporary_budget
        raise _refusal(
            BudgetExceededError(
                cost.output_bytes, room, account=READ_SCRATCH, hint=OUTPUT_HINT if too_big else None
            ),
            cost,
            raise_by,
        )
    if cost.peak > room:
        # The Slicer already shrank the blocks: what is left shrinks with the selection, unless
        # even the smallest selection (one chunk's decode, the conversion buffer) does not fit.
        hint: str | None = OUTPUT_HINT
        if floor > room:
            hint = DECODE_HINT if chunk else None
        raise _refusal(
            BudgetExceededError(cost.peak, room, account=READ_SCRATCH, hint=hint), cost, raise_by
        )
    if max_total_work is not None and cost.total_work > max_total_work:
        raise _refusal(ReadTooExpensiveError(cost.total_work, max_total_work), cost, None)
