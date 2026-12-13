"""HDF5 filter pipelines: names, readable parameters, availability and install hints.

:func:`filters_of` reads a dataset-creation property list (``dset.id.get_create_plist()``)
and describes every filter in pipeline order. The pipeline is metadata: a filter that is not
installed is still listed (``available=False`` with an installation hint), so the dataset stays
browsable even when its values cannot be decoded.

Parameters are decoded from the ``cd_values`` stored in the file, i.e. after each filter's
``set_local`` callback has added its own entries (verified for every filter hdf5plugin 7.1
ships, see ``tests/core/test_filters.py``). Values that cannot be decoded are shown raw.
"""

from __future__ import annotations

import os
import re
import struct
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Final

from h5py import h5pl, h5z

from tinyh5.core.errors import TinyH5Error, describe_exception
from tinyh5.core.util import fmt_bytes

__all__ = [
    "FILTER_NAMES",
    "HDF5PLUGIN_IDS",
    "FilterInfo",
    "describe_params",
    "filter_available",
    "filter_name",
    "filters_of",
    "install_hint",
]

#: Display names of the HDF5 built-in filters, h5py's LZF and the filter IDs registered with
#: The HDF Group (https://github.com/HDFGroup/hdf5_plugins/blob/master/docs/
#: RegisteredFilterPlugins.md). IDs that are not listed (32030-32032 among them: their names
#: could not be confirmed offline) fall back to the name stored in the file.
FILTER_NAMES: Final[Mapping[int, str]] = MappingProxyType(
    {
        1: "deflate (gzip)",
        2: "shuffle",
        3: "fletcher32",
        4: "szip",
        5: "nbit",
        6: "scaleoffset",
        305: "LZO",
        307: "BZip2",
        32000: "LZF",
        32001: "Blosc",
        32002: "MAFISC",
        32003: "Snappy",
        32004: "LZ4",
        32005: "APAX",
        32006: "CBF",
        32007: "JPEG-XR",
        32008: "Bitshuffle",
        32009: "SPDP",
        32010: "LPC-Rice",
        32011: "CCSDS-123",
        32012: "JPEG-LS",
        32013: "Zfp",
        32014: "fpzip",
        32015: "Zstandard",
        32016: "B³D",
        32017: "SZ",
        32018: "FCIDECOMP",
        32019: "JPEG",
        32020: "VBZ",
        32021: "FAPEC",
        32022: "BitGroom",
        32023: "Granular BitRound",
        32024: "SZ3",
        32025: "Delta-Rice",
        32026: "Blosc2",
        32027: "FLAC",
        32028: "SPERR",
        32029: "TERSE/PROLIX",
        32033: "HTJ2K",
    }
)

#: Filters registered by ``import hdf5plugin`` (hdf5plugin 7.1: ``hdf5plugin.FILTERS``). Kept
#: literal so the hint stays right even when hdf5plugin itself fails to import.
HDF5PLUGIN_IDS: Final[frozenset[int]] = frozenset(
    {307, 32001, 32004, 32008, 32013, 32015, 32017, 32018, 32024, 32026, 32028, 32033}
)

_SZIP_ID: Final = 4
_FILTER_MAX: Final = int(h5z.FILTER_MAX)  # 65535
_MAX_NAME_CHARS: Final = 60
_MAX_RAW_VALUES: Final = 12

_HDF5PLUGIN_HINT: Final = (
    "This filter ships with hdf5plugin, which TinyH5 bundles; reinstall TinyH5."
)
_SZIP_HINT: Final = "SZIP needs an HDF5 build with libaec support."


@dataclass(frozen=True, slots=True)
class FilterInfo:
    """One filter of a dataset's pipeline."""

    id: int
    name: str
    flags: int  #: raw HDF5 flags (``h5z.FLAG_OPTIONAL`` = 1)
    optional: bool  #: HDF5 skips an optional filter that fails while writing
    cd_values: tuple[int, ...]
    params: str  #: human readable, e.g. ``"level 4"``, ``"clevel 5, lz4, shuffle"``
    available: bool  #: registered with HDF5 and able to decode
    hint: str | None  #: installation hint when not available


# --------------------------------------------------------------------------------------------
# Names, availability, hints


def _clean_name(raw: bytes | str | None) -> str:
    if raw is None:
        return ""
    text = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else str(raw)
    text = text.split("\x00", 1)[0]
    # HDF Group plugins name themselves "HDF5 lz4 filter; see https://...": keep the name.
    text = re.split(r";\s*see\s", text, maxsplit=1)[0]
    text = " ".join("".join(ch if ch.isprintable() else " " for ch in text).split())
    if len(text) > _MAX_NAME_CHARS:
        text = text[: _MAX_NAME_CHARS - 1] + "…"
    return text


def filter_name(filter_id: int, raw_name: bytes | str | None = None) -> str:
    """Display name: :data:`FILTER_NAMES` first, else the name stored in the file (``raw_name``
    from ``get_filter``), else ``"unknown"``."""
    known = FILTER_NAMES.get(filter_id)
    if known is not None:
        return known
    return _clean_name(raw_name) or "unknown"


def filter_available(filter_id: int) -> bool:
    """True if HDF5 can decode with this filter: it is registered (``H5Zfilter_avail``, which
    also tries HDF5's dynamic plugin path) and its decoder is enabled
    (``H5Zget_filter_info``). Measured cost (Apple M-series, HDF5 2.0): 0.5 µs for a
    registered or built-in filter, 2.9 µs for an unknown one, so results are not cached."""
    if not 0 <= filter_id <= _FILTER_MAX:
        return False
    try:
        if not h5z.filter_avail(filter_id):
            return False
        config = int(h5z.get_filter_info(filter_id))
    except Exception:  # HDF5 refuses odd IDs with an error instead of False
        return False
    return bool(config & int(h5z.FILTER_CONFIG_DECODE_ENABLED))


def _display_path(raw: bytes | str) -> str:
    """A plugin folder for display. HDF5 hands out bytes: UTF-8 on macOS and Linux, the ANSI
    code page on Windows (Python's "mbcs" codec). Undecodable bytes become U+FFFD instead of
    failing the hint."""
    if isinstance(raw, str):
        return raw
    data = bytes(raw)
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        codec = "mbcs" if sys.platform == "win32" else sys.getfilesystemencoding() or "utf-8"
        return data.decode(codec, errors="replace")


def _is_folder(raw: bytes | str, shown: str) -> bool:
    """Whether a plugin-path entry names an existing folder. POSIX checks the bytes HDF5
    holds (exact even when they are not UTF-8); Windows checks the decoded text, since HDF5's
    bytes are in the ANSI code page there, with ``%VAR%`` references expanded as HDF5 does."""
    try:
        if sys.platform == "win32":
            return os.path.isdir(os.path.expandvars(shown))
        return os.path.isdir(raw)
    except (OSError, ValueError):  # embedded NUL, unencodable text
        return False


def _plugin_search_path() -> list[str] | None:
    """The folders of HDF5's dynamic plugin search path that exist on this computer (``None``
    if the path cannot be read). Entries that do not exist are left out: an h5py wheel puts
    the plugin folder of the machine that built it first (measured on macOS arm64:
    ``/Users/runner/work/h5py/h5py/cache/hdf5/2.0.0-arm64/lib/plugin``), which no user has."""
    try:
        raws = [h5pl.get(i) for i in range(int(h5pl.size()))]
    except Exception:  # the hint must never fail because the search path is unreadable
        return None
    folders: list[str] = []
    for raw in raws:
        shown = _display_path(raw)
        if _is_folder(raw, shown):
            folders.append(shown)
    return folders


def install_hint(filter_id: int, name: str) -> str:
    """What to do when a filter is missing (shown next to the filter in the Inspector)."""
    if filter_id in HDF5PLUGIN_IDS:
        return _HDF5PLUGIN_HINT
    if filter_id == _SZIP_ID:
        return _SZIP_HINT
    hint = (
        f"Install an HDF5 plugin for filter {filter_id} ({name}) and point HDF5_PLUGIN_PATH "
        "at its folder."
    )
    paths = _plugin_search_path()
    if paths is None:
        return hint
    if paths:
        return f"{hint} Current plugin search path: {', '.join(paths)}."
    return f"{hint} No plugin folder is configured on this computer yet."


# --------------------------------------------------------------------------------------------
# Parameter decoders. Each takes the cd_values stored in the file; IndexError/ValueError/
# struct.error mean "unexpected layout" and fall back to the raw values.


def _raw(cd: Sequence[int]) -> str:
    if not cd:
        return ""
    shown = ", ".join(str(v) for v in cd[:_MAX_RAW_VALUES])
    if len(cd) > _MAX_RAW_VALUES:
        shown += f", … ({len(cd)} values)"
    return f"cd_values ({shown})"


def _int32(value: int) -> int:
    """cd_values are unsigned 32-bit; some filters store signed numbers in them."""
    return value - (1 << 32) if value >= (1 << 31) else value


def _be_double(high: int, low: int) -> float:
    """SZ/SZ3 store doubles as two big-endian 32-bit halves."""
    value: float = struct.unpack(">d", struct.pack(">II", high, low))[0]
    return value


def _none(_cd: Sequence[int]) -> str:
    return ""


def _deflate(cd: Sequence[int]) -> str:
    return f"level {cd[0]}" if cd else ""


def _szip(cd: Sequence[int]) -> str:
    # (options mask, pixels per block, bits per pixel, pixels per scanline) after set_local
    mask, pixels = cd[0], cd[1]
    if mask & int(h5z.SZIP_NN_OPTION_MASK):
        coding = "nearest-neighbour coding"
    elif mask & int(h5z.SZIP_EC_OPTION_MASK):
        coding = "entropy coding"
    else:
        coding = f"options {mask}"
    return f"{coding}, {pixels} pixels per block"


#: nbit type classes in its cd_values (H5Znbit.c).
_NBIT_ATOMIC: Final = 1  # class, size, byte order, precision, offset
_NBIT_ARRAY: Final = 2  # class, size, then the element type
_NBIT_COMPOUND: Final = 3  # class, size, member count, then (member offset, member type) pairs
_NBIT_NOOP: Final = 4  # class, size: stored as is


def _nbit_leaves(cd: Sequence[int]) -> list[tuple[int, int] | None]:
    """``(precision, offset)`` of every packed number in the type description that starts at
    ``cd[3]``, in member order; ``None`` for members stored as is. Iterative, so a malformed
    pipeline cannot recurse deeply."""
    leaves: list[tuple[int, int] | None] = []
    pos = 3
    pending = [False]  # one entry per type still to read: True if a member offset precedes it
    while pending:
        if pending.pop():
            pos += 1
        kind = cd[pos]
        if kind == _NBIT_ATOMIC:
            leaves.append((cd[pos + 3], cd[pos + 4]))
            pos += 5
        elif kind == _NBIT_ARRAY:
            pending.append(False)
            pos += 2
        elif kind == _NBIT_COMPOUND:
            count = cd[pos + 2]
            if len(pending) + count > len(cd):  # every type takes at least two values
                raise ValueError(f"nbit compound with {count} members")
            pending.extend([True] * count)
            pos += 3
        elif kind == _NBIT_NOOP:
            leaves.append(None)
            pos += 2
        else:
            raise ValueError(f"unknown nbit type class {kind}")
    return leaves


def _nbit(cd: Sequence[int]) -> str:
    # (parameter count, need-not-compress flag, elements per chunk, then the type)
    leaves = [] if cd[1] else _nbit_leaves(cd)
    packed = [leaf for leaf in leaves if leaf is not None]
    if not packed:
        return "full precision (nothing to pack)"
    if cd[3] != _NBIT_COMPOUND:  # a number, or an array of one
        precision, offset = packed[0]
        return f"precision {precision} bits, offset {offset}"
    precisions = [str(precision) for precision, _ in packed]
    if len(set(precisions)) == 1:
        text = f"precision {precisions[0]} bits per member"
    else:
        shown = ", ".join(precisions[:_MAX_RAW_VALUES])
        if len(precisions) > _MAX_RAW_VALUES:
            shown += ", …"
        text = f"precision {shown} bits per member"
    unpacked = len(leaves) - len(packed)
    if unpacked:
        text += f", {unpacked} member{'' if unpacked == 1 else 's'} stored as is"
    return text


def _scaleoffset(cd: Sequence[int]) -> str:
    # (scale type, scale factor, nelmts, class, size, sign, order, fill available, fill...)
    kind, factor = cd[0], cd[1]
    if kind == int(h5z.SO_INT):
        return "integer, minbits auto" if factor == 0 else f"integer, minbits {factor}"
    if kind == int(h5z.SO_FLOAT_DSCALE):
        return f"float, {factor} decimal digit{'' if factor == 1 else 's'}"
    if kind == int(h5z.SO_FLOAT_ESCALE):
        return f"float, E-scale {factor}"
    return f"scale type {kind}, factor {factor}"


_BLOSC_CODECS: Final[Mapping[int, str]] = {
    0: "blosclz",
    1: "lz4",
    2: "lz4hc",
    3: "snappy",
    4: "zlib",
    5: "zstd",
}
_BLOSC_SHUFFLES: Final[Mapping[int, str]] = {0: "no shuffle", 1: "shuffle", 2: "bitshuffle"}
_BLOSC2_FILTERS: Final[Mapping[int, str]] = {
    0: "no filter",
    1: "shuffle",
    2: "bitshuffle",
    3: "delta",
    4: "truncated precision",
}


def _blosc_like(cd: Sequence[int], filters: Mapping[int, str]) -> str:
    # (filter rev, blosc version, typesize, chunk bytes, clevel, shuffle, compressor, ...).
    # Missing trailing values take the filter's own defaults: clevel 5, shuffle, blosclz.
    clevel = cd[4] if len(cd) > 4 else 5
    shuffle = cd[5] if len(cd) > 5 else 1
    codec = cd[6] if len(cd) > 6 else 0
    codec_name = _BLOSC_CODECS.get(codec, f"compressor {codec}")
    return f"clevel {clevel}, {codec_name}, {filters.get(shuffle, f'filter {shuffle}')}"


def _blosc(cd: Sequence[int]) -> str:
    return _blosc_like(cd, _BLOSC_SHUFFLES)


def _blosc2(cd: Sequence[int]) -> str:
    return _blosc_like(cd, _BLOSC2_FILTERS)


def _bzip2(cd: Sequence[int]) -> str:
    return f"blocksize {cd[0] if cd else 9}"  # in units of 100 kB; 9 is the filter's default


def _lz4(cd: Sequence[int]) -> str:
    nbytes = cd[0] if cd else 0
    return "default block size" if nbytes == 0 else f"block size {fmt_bytes(nbytes)}"


def _bitshuffle(cd: Sequence[int]) -> str:
    # (major, minor, element size, block size in elements, compression, zstd level)
    block = cd[3] if len(cd) > 3 else 0
    compression = cd[4] if len(cd) > 4 else 0
    if compression == 2:
        text = "lz4"
    elif compression == 3:
        text = f"zstd level {_int32(cd[5])}" if len(cd) > 5 else "zstd"
    elif compression == 0:
        text = "no compression"
    else:
        text = f"compression {compression}"
    return f"{text}, block {block} elements" if block else text


def _zstd(cd: Sequence[int]) -> str:
    return f"level {_int32(cd[0]) if cd else 3}"


_ZFP_MIN_EXP: Final = -1074


def _zfp(cd: Sequence[int]) -> str:
    # (H5Z-ZFP version, then the zfp header as a little-endian bit stream: 32-bit magic
    # "zfp" + codec version, 52-bit field metadata, 12-bit short mode or 0xFFF + 52-bit long
    # mode). Decoding follows zfp's zfp_stream_mode()/zfp_field_metadata().
    if struct.pack("<I", cd[1])[:3] != b"zfp":
        raise ValueError("not a little-endian zfp header")
    meta = cd[2] | ((cd[3] & 0xFFFFF) << 32)
    dims = ((meta >> 2) & 0x3) + 1
    mode = cd[3] >> 20
    if mode < 2048:  # fixed rate: maxbits per block of 4**dims values
        return f"rate {(mode + 1) / 4**dims:g}"
    if mode < 2048 + 128:
        return f"precision {mode - 2048 + 1}"
    if mode == 2048 + 128:
        return "reversible (lossless)"
    if mode < 0xFFF:
        return f"accuracy {2.0 ** (mode - (2048 + 128 + 1) + _ZFP_MIN_EXP):.3g}"
    long_mode = cd[4] | (cd[5] << 32)
    minbits = (long_mode & 0x7FFF) + 1
    maxbits = ((long_mode >> 15) & 0x7FFF) + 1
    maxprec = ((long_mode >> 30) & 0x7F) + 1
    minexp = ((long_mode >> 37) & 0x7FFF) - 16495
    if minbits == maxbits and maxprec >= 64 and minexp == _ZFP_MIN_EXP:
        # Fixed rate above 2048 bits per block (e.g. 4-D float64 at rate 12.25) does not fit
        # the short encoding; zfp_stream_compression_mode() still calls it fixed rate.
        return f"rate {maxbits / 4**dims:g}"
    return f"expert: minbits {minbits}, maxbits {maxbits}, maxprec {maxprec}, minexp {minexp}"


def _sz_bounds(cd: Sequence[int]) -> tuple[int, tuple[float, float, float, float]]:
    """``(error mode, four error bounds)`` of SZ/SZ3: after the header (ndims, data type,
    dimensions; a 1-D size takes two values) come the mode and four doubles."""
    ndims = cd[0]
    if not 1 <= ndims <= 5:
        raise ValueError(f"unexpected SZ dimensionality {ndims}")
    start = 2 + (2 if ndims == 1 else ndims)
    if len(cd) < start + 9:
        raise ValueError("SZ parameters are too short")
    a, b, c, d = (_be_double(cd[start + 1 + 2 * k], cd[start + 2 + 2 * k]) for k in range(4))
    return cd[start], (a, b, c, d)


def _sz(cd: Sequence[int]) -> str:
    mode, (absolute, relative, pointwise, psnr) = _sz_bounds(cd)
    texts = {
        0: f"absolute {absolute:g}",
        1: f"relative {relative:g}",
        2: f"absolute {absolute:g} and relative {relative:g}",
        3: f"absolute {absolute:g} or relative {relative:g}",
        4: f"PSNR {psnr:g}",
        10: f"pointwise relative {pointwise:g}",
    }
    return texts.get(mode, f"error mode {mode}")


def _sz3(cd: Sequence[int]) -> str:
    # Mode numbers as hdf5plugin.SZ3 writes them (absolute, relative, norm2, PSNR).
    mode, (absolute, relative, norm2, psnr) = _sz_bounds(cd)
    texts = {
        0: f"absolute {absolute:g}",
        1: f"relative {relative:g}",
        2: f"norm2 {norm2:g}",
        3: f"PSNR {psnr:g}",
    }
    return texts.get(mode, f"error mode {mode}")


def _sperr(cd: Sequence[int]) -> str:
    # (packed extra info, packed compression config) as H5Z-SPERR encodes them: mode in bits
    # 28-29, sign in bit 27, 16.16 fixed-point quality below, rank-order swap in bit 31,
    # missing-value mode in bits 6-9 of the extra info.
    meta, packed = cd[0], cd[1]
    mode = {(1, 0): "rate", (0, 1): "PSNR", (1, 1): "absolute"}.get(
        ((packed >> 28) & 1, (packed >> 29) & 1)
    )
    if mode is None:
        raise ValueError("unknown SPERR mode")
    quality = (packed & ((1 << 27) - 1)) / 65536.0
    if (packed >> 27) & 1:
        quality = -quality
    text = f"absolute {2.0**quality:.3g}" if mode == "absolute" else f"{mode} {quality:g}"
    if (packed >> 31) & 1:
        text += ", rank-order swap"
    missing = (meta >> 6) & 0xF
    if missing == 1:
        text += ", NaN marks missing values"
    elif missing == 2:
        text += ", values ≥ 1e35 mark missing values"
    return text


_DECODERS: Final[Mapping[int, Callable[[Sequence[int]], str]]] = {
    1: _deflate,
    2: _none,  # shuffle: element size only
    3: _none,  # fletcher32
    4: _szip,
    5: _nbit,
    6: _scaleoffset,
    307: _bzip2,
    32000: _none,  # LZF: filter version, LZF version, chunk bytes
    32001: _blosc,
    32004: _lz4,
    32008: _bitshuffle,
    32013: _zfp,
    32015: _zstd,
    32017: _sz,
    32018: _none,  # FCIDECOMP: derived from the type and chunk shape, no user options
    32024: _sz3,
    32026: _blosc2,
    32028: _sperr,
    32033: _none,  # HTJ2K: derived from the type and chunk shape, no user options
}


def describe_params(filter_id: int, cd_values: Sequence[int]) -> str:
    """Readable parameters, e.g. ``"level 6"`` (deflate), ``"clevel 5, lz4, shuffle"``
    (Blosc), ``"rate 10"`` (Zfp); ``""`` when the filter has nothing to show; the raw values
    (``"cd_values (1, 2, 3)"``) for filters without a decoder or with an unexpected layout."""
    values = tuple(int(v) for v in cd_values)
    decoder = _DECODERS.get(filter_id)
    if decoder is None:
        return _raw(values)
    try:
        return decoder(values)
    except (IndexError, ValueError, OverflowError, struct.error):
        return _raw(values)


# --------------------------------------------------------------------------------------------
# Pipelines


def _filter_info(code: Any, flags: Any, cd_values: Any, raw_name: Any) -> FilterInfo:
    filter_id = int(code)
    flag_bits = int(flags)
    values = tuple(int(v) for v in cd_values)
    name = filter_name(filter_id, raw_name)
    available = filter_available(filter_id)
    return FilterInfo(
        id=filter_id,
        name=name,
        flags=flag_bits,
        optional=bool(flag_bits & int(h5z.FLAG_OPTIONAL)),
        cd_values=values,
        params=describe_params(filter_id, values),
        available=available,
        hint=None if available else install_hint(filter_id, name),
    )


def filters_of(dcpl: Any) -> tuple[FilterInfo, ...]:
    """Describe the filter pipeline of a dataset-creation property list, in pipeline order
    (the order in which HDF5 applies the filters when writing). Metadata only."""
    try:
        entries = [dcpl.get_filter(i) for i in range(int(dcpl.get_nfilters()))]
    except Exception as exc:  # h5py raises ValueError/RuntimeError for an unusable plist
        raise TinyH5Error(
            "The dataset's filter pipeline could not be read.", detail=describe_exception(exc)
        ) from exc
    return tuple(_filter_info(*entry) for entry in entries)
