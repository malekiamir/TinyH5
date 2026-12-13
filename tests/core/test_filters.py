"""tinyh5.core.filters: names, availability, install hints and readable parameters, checked
against the pipelines HDF5, h5py and hdf5plugin 7.1 really write (``cd_values`` as stored,
after each filter's ``set_local`` callback).

All files are small ad-hoc files in tmp. Values are read back only inside
``allow_direct_reads``, to prove that a filter reported available really decodes.
"""

from __future__ import annotations

import math
import os
import pickle
import sys
from collections.abc import Callable, Mapping
from dataclasses import FrozenInstanceError, dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import h5py
import hdf5plugin
import numpy as np
import pytest
from h5py import h5d, h5p, h5pl, h5s, h5t, h5z

from tests.guard import allow_direct_reads, read_counts, reset_read_counts
from tinyh5.core import filters
from tinyh5.core.errors import TinyH5Error
from tinyh5.core.filters import (
    FILTER_NAMES,
    HDF5PLUGIN_IDS,
    FilterInfo,
    describe_params,
    filter_available,
    filter_name,
    filters_of,
    install_hint,
)

#: The names contract section 4.5 fixes.
CONTRACT_NAMES: Mapping[int, str] = {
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
    32008: "Bitshuffle",
    32013: "Zfp",
    32015: "Zstandard",
    32017: "SZ",
    32018: "FCIDECOMP",
    32024: "SZ3",
    32026: "Blosc2",
    32028: "SPERR",
    32033: "HTJ2K",
}
#: Filters ``import hdf5plugin`` registers (contract section 2).
PLUGIN_IDS = frozenset(
    {307, 32001, 32004, 32008, 32013, 32015, 32017, 32018, 32024, 32026, 32028, 32033}
)
#: HDF5's built-in filters available in h5py's wheels, plus h5py's own LZF.
BUILTIN_IDS = (1, 2, 3, 5, 6, 32000)
PLUGIN_HINT = "This filter ships with hdf5plugin, which TinyH5 bundles; reinstall TinyH5."
SZIP_HINT = "SZIP needs an HDF5 build with libaec support."
NO_FOLDER = "No plugin folder is configured on this computer yet."


def generic_hint(filter_id: int, name: str) -> str:
    return (
        f"Install an HDF5 plugin for filter {filter_id} ({name}) and point HDF5_PLUGIN_PATH "
        "at its folder."
    )


def search_path() -> list[str]:
    return [os.fsdecode(h5pl.get(i)) for i in range(int(h5pl.size()))]


def make_dcpl(chunks: tuple[int, ...], setup: Callable[[Any], object]) -> Any:
    dcpl = h5p.create(h5p.DATASET_CREATE)
    dcpl.set_chunk(chunks)
    setup(dcpl)
    return dcpl


def create_low_level(f: h5py.File, name: str, tid: Any, shape: tuple[int, ...], dcpl: Any) -> Any:
    return h5d.create(f.id, name.encode(), tid, h5s.create_simple(shape), dcpl=dcpl)


def summary(infos: tuple[FilterInfo, ...]) -> list[tuple[int, str, str]]:
    return [(info.id, info.name, info.params) for info in infos]


def assert_matches_plist(infos: tuple[FilterInfo, ...], dcpl: Any) -> None:
    """Every FilterInfo carries exactly what HDF5 stores for that pipeline slot."""
    assert len(infos) == int(dcpl.get_nfilters())
    for index, info in enumerate(infos):
        code, flags, cd_values, _name = dcpl.get_filter(index)
        assert (info.id, info.flags, info.cd_values) == (int(code), int(flags), tuple(cd_values))
        assert info.optional == bool(info.flags & h5z.FLAG_OPTIONAL)
        assert info.available == filter_available(info.id)
        assert (info.hint is None) == info.available


# --------------------------------------------------------------------------------------------
# Names and the hdf5plugin ID set


def test_filter_names_table() -> None:
    for filter_id, name in CONTRACT_NAMES.items():
        assert FILTER_NAMES[filter_id] == name
    assert all(1 <= i <= 6 or 305 <= i <= 32033 for i in FILTER_NAMES)
    assert all(name and name == name.strip() for name in FILTER_NAMES.values())
    assert len(set(FILTER_NAMES.values())) == len(FILTER_NAMES)
    with pytest.raises(TypeError):
        FILTER_NAMES[7] = "x"  # type: ignore[index]


def test_hdf5plugin_ids_match_hdf5plugin() -> None:
    assert frozenset(hdf5plugin.FILTERS.values()) == HDF5PLUGIN_IDS == PLUGIN_IDS
    assert FILTER_NAMES.keys() >= HDF5PLUGIN_IDS


@pytest.mark.parametrize(
    ("filter_id", "raw", "expected"),
    [
        (1, b"deflate", "deflate (gzip)"),  # the table wins over the stored name
        (32015, b"HDF5 zstd filter; see https://github.com/HDFGroup/hdf5_plugins", "Zstandard"),
        (32767, b"mystery", "mystery"),
        (32767, "mystery", "mystery"),
        (40000, b"HDF5 foo filter; see https://example.org/foo", "HDF5 foo filter"),
        (40000, b"name\x00trailing garbage", "name"),
        (40000, b" tab\tand\nnewline ", "tab and newline"),
        (40000, b"\xff\xfeok", "\ufffd\ufffdok"),
        (40000, b"", "unknown"),
        (40000, b"   ", "unknown"),
        (40000, None, "unknown"),
        (40000, b"x" * 80, "x" * 59 + "…"),
    ],
)
def test_filter_name(filter_id: int, raw: bytes | str | None, expected: str) -> None:
    assert filter_name(filter_id, raw) == expected


def test_filter_name_without_raw_name() -> None:
    assert filter_name(32001) == "Blosc"
    assert filter_name(32767) == "unknown"


# --------------------------------------------------------------------------------------------
# Availability


@pytest.mark.parametrize("filter_id", [*sorted(PLUGIN_IDS), *BUILTIN_IDS])
def test_registered_and_builtin_filters_are_available(filter_id: int) -> None:
    assert filter_available(filter_id) is True
    assert int(h5z.get_filter_info(filter_id)) & int(h5z.FILTER_CONFIG_DECODE_ENABLED)


@pytest.mark.parametrize("filter_id", [0, 7, 255, 256, 305, 32002, 32767, 65535, -1, 65536, 2**40])
def test_unknown_and_invalid_ids_are_unavailable(filter_id: int) -> None:
    assert filter_available(filter_id) is False


def test_szip_availability_follows_hdf5() -> None:
    # h5py's wheels build HDF5 without libaec, so SZIP is unavailable here (contract 2).
    assert filter_available(4) is bool(h5z.filter_avail(4))


def test_encode_only_or_failing_filter_is_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_info(_filter_id: int) -> int:
        raise ValueError("Can't get filter info")

    fake = SimpleNamespace(
        filter_avail=lambda _filter_id: True,
        get_filter_info=lambda _filter_id: int(h5z.FILTER_CONFIG_ENCODE_ENABLED),
        FILTER_CONFIG_DECODE_ENABLED=h5z.FILTER_CONFIG_DECODE_ENABLED,
    )
    monkeypatch.setattr(filters, "h5z", fake)
    assert filter_available(32015) is False
    fake.get_filter_info = no_info
    assert filter_available(32015) is False


# --------------------------------------------------------------------------------------------
# Install hints


@pytest.mark.parametrize("filter_id", sorted(PLUGIN_IDS))
def test_hdf5plugin_hint(filter_id: int) -> None:
    assert install_hint(filter_id, FILTER_NAMES[filter_id]) == PLUGIN_HINT


def test_szip_hint() -> None:
    assert install_hint(4, "szip") == SZIP_HINT


def test_generic_hint_lists_the_existing_plugin_folders(tmp_path: Path) -> None:
    paths = search_path()
    assert paths  # HDF5 always has a default plugin folder
    existing = [p for p in paths if os.path.isdir(p)]
    if existing:
        expected = f"{generic_hint(32767, 'mystery')} Current plugin search path: "
        expected += f"{', '.join(existing)}."
    else:
        expected = f"{generic_hint(32767, 'mystery')} {NO_FOLDER}"
    assert install_hint(32767, "mystery") == expected
    assert install_hint(305, "LZO").startswith(generic_hint(305, "LZO"))
    # The hint reads the path when it is built, so a folder added at runtime shows up.
    h5pl.prepend(os.fsencode(tmp_path))
    try:
        hint = install_hint(32767, "mystery")
    finally:
        h5pl.remove(0)
    assert hint.endswith(f"Current plugin search path: {', '.join([str(tmp_path), *existing])}.")
    assert search_path() == paths


def test_hint_leaves_out_folders_that_do_not_exist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An h5py wheel puts its build machine's plugin folder first in the search path; a hint
    pointing users there would send them to a folder no computer but that one has."""
    ci_folder = b"/Users/runner/work/h5py/h5py/cache/hdf5/2.0.0-arm64/lib/plugin"
    folders: list[bytes | str] = [ci_folder, os.fsencode(tmp_path)]
    monkeypatch.setattr(filters, "h5pl", SimpleNamespace(size=lambda: 2, get=folders.__getitem__))
    hint = install_hint(32767, "x")
    assert hint == f"{generic_hint(32767, 'x')} Current plugin search path: {tmp_path}."
    # the build machine's folder is left out (the temporary folder itself may contain "runner",
    # as on a CI runner, so the check names the folder, not a word in it)
    assert os.fsdecode(ci_folder) not in hint
    assert "h5py/cache/hdf5" not in hint
    gone: list[bytes | str] = [ci_folder, str(tmp_path / "missing")]
    monkeypatch.setattr(filters, "h5pl", SimpleNamespace(size=lambda: 2, get=gone.__getitem__))
    assert install_hint(32767, "x") == f"{generic_hint(32767, 'x')} {NO_FOLDER}"
    odd: list[bytes | str] = [b"bad\x00path", ""]  # NUL bytes and empty entries name no folder
    monkeypatch.setattr(filters, "h5pl", SimpleNamespace(size=lambda: 2, get=odd.__getitem__))
    assert install_hint(32767, "x") == f"{generic_hint(32767, 'x')} {NO_FOLDER}"


def test_hint_with_empty_unreadable_or_undecodable_search_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken() -> int:
        raise RuntimeError("H5PLsize failed")

    monkeypatch.setattr(filters, "h5pl", SimpleNamespace(size=lambda: 0, get=lambda _i: b""))
    assert install_hint(32767, "x") == f"{generic_hint(32767, 'x')} {NO_FOLDER}"
    monkeypatch.setattr(filters, "h5pl", SimpleNamespace(size=broken, get=lambda _i: b""))
    assert install_hint(32767, "x") == generic_hint(32767, "x")
    # Folders given as text and as UTF-8 bytes are both shown as text.
    text_dir = tmp_path / "already_text"
    utf8_dir = tmp_path / "ü"
    text_dir.mkdir()
    utf8_dir.mkdir()
    folders: list[bytes | str] = [str(text_dir), os.fsencode(utf8_dir)]
    monkeypatch.setattr(filters, "h5pl", SimpleNamespace(size=lambda: 2, get=folders.__getitem__))
    assert install_hint(32767, "x").endswith(f"Current plugin search path: {text_dir}, {utf8_dir}.")
    # Windows: HDF5 hands out folders in the ANSI code page (b"caf\xe9" is cp1252 "café"),
    # decoded with "mbcs" there; elsewhere such bytes are not UTF-8 and show as U+FFFD.
    ansi = b"C:\\Program Files\\caf\xe9\\plugins"
    shown = ansi.decode("mbcs" if sys.platform == "win32" else "utf-8", errors="replace")
    assert filters._display_path(ansi) == shown
    assert shown.endswith("caf\ufffd\\plugins") or sys.platform == "win32"
    assert filters._display_path("/already/text") == "/already/text"


# --------------------------------------------------------------------------------------------
# Built-in pipelines and LZF, created in real files


def test_builtin_pipeline_scaleoffset_shuffle_gzip_fletcher32(tmp_path: Path) -> None:
    """h5py refuses fletcher32 with scaleoffset; HDF5 itself accepts it (lossless for ints)."""

    def pipeline(dcpl: Any) -> None:
        dcpl.set_scaleoffset(h5z.SO_INT, h5z.SO_INT_MINBITS_DEFAULT)
        dcpl.set_shuffle()
        dcpl.set_deflate(6)
        dcpl.set_fletcher32()

    path = tmp_path / "builtin.h5"
    data = (np.arange(1000, dtype="<i4") * 7) % 1000
    with h5py.File(path, "w") as f:
        dcpl = make_dcpl((250,), pipeline)
        create_low_level(f, "all_builtin", h5t.STD_I32LE, (1000,), dcpl).write(
            h5s.ALL, h5s.ALL, data
        )
    with h5py.File(path, "r") as f:
        dset = f["all_builtin"]
        dcpl = dset.id.get_create_plist()
        infos = filters_of(dcpl)
        with allow_direct_reads():
            back = dset[...]
    assert summary(infos) == [
        (6, "scaleoffset", "integer, minbits auto"),
        (2, "shuffle", ""),
        (1, "deflate (gzip)", "level 6"),
        (3, "fletcher32", ""),
    ]
    assert [info.optional for info in infos] == [True, True, True, False]
    assert len(infos[0].cd_values) == 20  # H5Z_SCALEOFFSET_TOTAL_NPARMS
    assert infos[1].cd_values == (4,)  # shuffle: the element size
    assert infos[2].cd_values == (6,)
    assert infos[3].cd_values == ()
    assert all(info.available and info.hint is None for info in infos)
    assert_matches_plist(infos, dcpl)
    np.testing.assert_array_equal(back, data)


HIGH_LEVEL: list[tuple[str, dict[str, Any], str, list[tuple[int, str, str]]]] = [
    (
        "gzip",
        {"compression": "gzip", "compression_opts": 4},
        "<f8",
        [(1, "deflate (gzip)", "level 4")],
    ),
    (
        "shuffle_gzip_fletcher32",
        {"compression": "gzip", "compression_opts": 6, "shuffle": True, "fletcher32": True},
        "<i4",
        [(2, "shuffle", ""), (1, "deflate (gzip)", "level 6"), (3, "fletcher32", "")],
    ),
    (
        "scaleoffset_int",
        {"scaleoffset": True},
        "<i2",
        [(6, "scaleoffset", "integer, minbits auto")],
    ),
    ("scaleoffset_int5", {"scaleoffset": 5}, "<i2", [(6, "scaleoffset", "integer, minbits 5")]),
    (
        "scaleoffset_float",
        {"scaleoffset": 2},
        "<f4",
        [(6, "scaleoffset", "float, 2 decimal digits")],
    ),
    ("lzf", {"compression": "lzf"}, "<f4", [(32000, "LZF", "")]),
    (
        "lzf_shuffle",
        {"compression": "lzf", "shuffle": True},
        "<u2",
        [(2, "shuffle", ""), (32000, "LZF", "")],
    ),
]


@pytest.mark.parametrize(
    ("label", "kwargs", "dtype", "expected"), HIGH_LEVEL, ids=[case[0] for case in HIGH_LEVEL]
)
def test_h5py_pipelines(
    tmp_path: Path, label: str, kwargs: dict[str, Any], dtype: str, expected: list[Any]
) -> None:
    path = tmp_path / f"{label}.h5"
    data = (np.arange(400) % 30).astype(dtype)  # fits scaleoffset's 5 bits
    with h5py.File(path, "w") as f:
        f.create_dataset("d", data=data, chunks=(100,), **kwargs)
    with h5py.File(path, "r") as f:
        dset = f["d"]
        dcpl = dset.id.get_create_plist()
        infos = filters_of(dcpl)
        with allow_direct_reads():
            back = dset[...]
    assert summary(infos) == expected
    assert all(info.available for info in infos)
    assert_matches_plist(infos, dcpl)
    if label == "gzip":
        assert infos[0].flags == 1  # h5py flags gzip OPTIONAL (contract section 2)
    if label == "scaleoffset_float":
        np.testing.assert_allclose(back, data, atol=0.005)
    else:
        np.testing.assert_array_equal(back, data)


def test_nbit_parameters(tmp_path: Path) -> None:
    """h5py has no nbit option: set_filter(5) lets nbit's set_local describe the type."""
    packed12 = h5t.STD_I32LE.copy()
    packed12.set_precision(12)
    packed12.set_offset(4)
    member_types = h5t.create(h5t.COMPOUND, 8)
    member_types.insert(b"a", 0, packed12)
    member_types.insert(b"b", 4, h5t.IEEE_F32LE)
    string_member = h5t.create(h5t.COMPOUND, 12)
    string_member.insert(b"a", 0, packed12)
    fixed = h5t.C_S1.copy()
    fixed.set_size(8)
    string_member.insert(b"s", 4, fixed)
    cases = {
        "packed12": (packed12, "precision 12 bits, offset 4"),
        "full_int": (h5t.STD_I32LE, "full precision (nothing to pack)"),
        "array12": (h5t.array_create(packed12, (3,)), "precision 12 bits, offset 4"),
        "compound": (member_types, "precision 12, 32 bits per member"),
        "with_string": (string_member, "precision 12 bits per member, 1 member stored as is"),
    }
    path = tmp_path / "nbit.h5"
    with h5py.File(path, "w") as f:
        for name, (tid, _) in cases.items():
            dcpl = make_dcpl((50,), lambda p: p.set_filter(h5z.FILTER_NBIT, 0, ()))
            create_low_level(f, name, tid, (100,), dcpl)
    with h5py.File(path, "r") as f:
        for name, (_, params) in cases.items():
            (info,) = filters_of(f[name].id.get_create_plist())
            assert (info.id, info.name, info.params) == (5, "nbit", params), name
            assert info.cd_values[0] == len(info.cd_values)  # nbit's own parameter count
            assert info.available


def test_nbit_values_round_trip(tmp_path: Path) -> None:
    # HDF5 2.0 refuses to create datasets whose type leaves more than half of its bits unused
    # ("unusual datatype", H5Pset_relax_file_integrity_checks), so 12 of 16 bits, not of 32.
    packed12 = h5t.STD_I16LE.copy()
    packed12.set_precision(12)
    data = np.arange(-1000, 1000, 10, dtype="<i2")
    path = tmp_path / "nbit_values.h5"
    with h5py.File(path, "w") as f:
        dcpl = make_dcpl((50,), lambda p: p.set_filter(h5z.FILTER_NBIT, 0, ()))
        create_low_level(f, "d", packed12, data.shape, dcpl).write(
            h5s.ALL, h5s.ALL, data, mtype=h5t.NATIVE_INT16
        )
    with h5py.File(path, "r") as f, allow_direct_reads():
        back = f["d"][...]
        (info,) = filters_of(f["d"].id.get_create_plist())
    assert info.params == "precision 12 bits, offset 0"
    np.testing.assert_array_equal(back, data)


def test_stacked_shuffle_zstd_gzip(tmp_path: Path) -> None:
    """big_table.h5's pipeline: a mandatory hdf5plugin filter between two built-ins."""

    def pipeline(dcpl: Any) -> None:
        dcpl.set_shuffle()
        dcpl.set_filter(32015, h5z.FLAG_MANDATORY, (3,))
        dcpl.set_deflate(4)

    path = tmp_path / "stacked.h5"
    data = np.arange(4000, dtype="<i8") // 3
    with h5py.File(path, "w") as f:
        create_low_level(f, "d", h5t.STD_I64LE, data.shape, make_dcpl((1000,), pipeline)).write(
            h5s.ALL, h5s.ALL, data
        )
    with h5py.File(path, "r") as f:
        dcpl = f["d"].id.get_create_plist()
        infos = filters_of(dcpl)
        with allow_direct_reads():
            back = f["d"][...]
    assert summary(infos) == [
        (2, "shuffle", ""),
        (32015, "Zstandard", "level 3"),
        (1, "deflate (gzip)", "level 4"),
    ]
    assert [info.optional for info in infos] == [True, False, True]
    assert_matches_plist(infos, dcpl)
    np.testing.assert_array_equal(back, data)


def test_contiguous_dataset_has_no_filters(tmp_path: Path) -> None:
    with h5py.File(tmp_path / "plain.h5", "w") as f:
        dset = f.create_dataset("d", data=np.arange(10))
        assert filters_of(dset.id.get_create_plist()) == ()


# --------------------------------------------------------------------------------------------
# Every hdf5plugin filter: created in a real file with a data type it accepts


@dataclass(frozen=True)
class PluginCase:
    label: str
    make: Callable[[], Mapping[str, Any]]  #: lazily built so collection never fails
    dtype: str
    shape: tuple[int, ...]
    chunks: tuple[int, ...]
    filter_id: int
    params: str
    lossless: bool = True
    #: False where the filter fails on the chunk and HDF5 silently skips it (it is optional):
    #: the chunk's filter mask then has the filter's bit set and the values are stored as is.
    applied: bool = True
    #: Why decoded values are not compared (a measured upstream bug); None to compare them.
    values_unchecked: str | None = None


SZ3_NORM2_BUG = "hdf5plugin 7.1's SZ3 decodes norm2-mode data as zeros (measured, any bound)"
S2 = (64, 64)
C2 = (32, 32)
S1 = (4096,)
C1 = (1024,)
P = hdf5plugin

PLUGIN_CASES = [
    PluginCase("blosc_default", P.Blosc, "<f4", S2, C2, 32001, "clevel 5, lz4, shuffle"),
    PluginCase(
        "blosc_zstd_bitshuffle",
        lambda: P.Blosc(cname="zstd", clevel=9, shuffle=P.Blosc.BITSHUFFLE),
        "<f4",
        S2,
        C2,
        32001,
        "clevel 9, zstd, bitshuffle",
    ),
    PluginCase(
        "blosc_lz4hc_noshuffle",
        lambda: P.Blosc(cname="lz4hc", clevel=1, shuffle=P.Blosc.NOSHUFFLE),
        "<i8",
        S1,
        C1,
        32001,
        "clevel 1, lz4hc, no shuffle",
    ),
    PluginCase(
        "blosc_zlib",
        lambda: P.Blosc(cname="zlib", clevel=4),
        "<u2",
        S1,
        C1,
        32001,
        "clevel 4, zlib, shuffle",
    ),
    PluginCase("blosc2_default", P.Blosc2, "<f4", S2, C2, 32026, "clevel 5, blosclz, shuffle"),
    PluginCase(
        "blosc2_zstd_bitshuffle",
        lambda: P.Blosc2(cname="zstd", clevel=7, filters=P.Blosc2.BITSHUFFLE),
        "<f8",
        S2,
        C2,
        32026,
        "clevel 7, zstd, bitshuffle",
    ),
    PluginCase(
        "blosc2_lz4_delta",
        lambda: P.Blosc2(cname="lz4", clevel=3, filters=P.Blosc2.DELTA),
        "<i4",
        S1,
        C1,
        32026,
        "clevel 3, lz4, delta",
    ),
    PluginCase(
        "blosc2_truncated",
        lambda: P.Blosc2(cname="blosclz", clevel=3, filters=P.Blosc2.TRUNC_PREC),
        "<f4",
        S2,
        C2,
        32026,
        "clevel 3, blosclz, truncated precision",
        applied=False,  # hdf5plugin 7.1's Blosc2 fails on TRUNC_PREC chunks (measured)
    ),
    PluginCase("zstd_default", P.Zstd, "<f4", S2, C2, 32015, "level 3"),
    PluginCase("zstd_12", lambda: P.Zstd(clevel=12), "<i2", S1, C1, 32015, "level 12"),
    PluginCase("zstd_negative", lambda: P.Zstd(clevel=-5), "<f8", S1, C1, 32015, "level -5"),
    PluginCase("lz4_default", P.LZ4, "<f4", S2, C2, 32004, "default block size"),
    PluginCase(
        "lz4_1mib", lambda: P.LZ4(nbytes=1024 * 1024), "<f4", S2, C2, 32004, "block size 1.0 MB"
    ),
    PluginCase("bitshuffle_lz4", P.Bitshuffle, "<f4", S2, C2, 32008, "lz4"),
    PluginCase(
        "bitshuffle_none",
        lambda: P.Bitshuffle(cname="none"),
        "<u4",
        S1,
        C1,
        32008,
        "no compression",
    ),
    PluginCase(
        "bitshuffle_zstd",
        lambda: P.Bitshuffle(cname="zstd", clevel=5),
        "<f8",
        S2,
        C2,
        32008,
        "zstd level 5",
    ),
    PluginCase(
        "bitshuffle_block",
        lambda: P.Bitshuffle(nelems=2048, cname="lz4"),
        "<f4",
        S2,
        C2,
        32008,
        "lz4, block 2048 elements",
    ),
    PluginCase("bzip2_default", P.BZip2, "<f4", S2, C2, 307, "blocksize 9"),
    PluginCase("bzip2_5", lambda: P.BZip2(blocksize=5), "<i2", S1, C1, 307, "blocksize 5"),
    PluginCase("zfp_rate", lambda: P.Zfp(rate=10), "<f4", S2, C2, 32013, "rate 10", lossless=False),
    PluginCase(
        "zfp_rate_f64", lambda: P.Zfp(rate=16.5), "<f8", S2, C2, 32013, "rate 16.5", lossless=False
    ),
    PluginCase(
        "zfp_rate_1d", lambda: P.Zfp(rate=8), "<f4", S1, C1, 32013, "rate 8", lossless=False
    ),
    PluginCase(
        # Above 2048 bits per block zfp stores fixed rate in its long (expert) encoding.
        "zfp_rate_4d_long_mode",
        lambda: P.Zfp(rate=12.25),
        "<f8",
        (8, 8, 8, 8),
        (8, 8, 8, 8),
        32013,
        "rate 12.25",
        lossless=False,
    ),
    PluginCase(
        "zfp_precision",
        lambda: P.Zfp(precision=20),
        "<f4",
        S2,
        C2,
        32013,
        "precision 20",
        lossless=False,
    ),
    PluginCase(
        # zfp keeps the largest power of two below the tolerance: 2**-10 for 1e-3.
        "zfp_accuracy",
        lambda: P.Zfp(accuracy=1e-3),
        "<f4",
        S2,
        C2,
        32013,
        "accuracy 0.000977",
        lossless=False,
    ),
    PluginCase(
        "zfp_reversible",
        lambda: P.Zfp(reversible=True),
        "<f4",
        S2,
        C2,
        32013,
        "reversible (lossless)",
    ),
    PluginCase(
        "zfp_expert",
        lambda: P.Zfp(minbits=1, maxbits=16657, maxprec=64, minexp=-1074),
        "<f4",
        S2,
        C2,
        32013,
        "expert: minbits 1, maxbits 16657, maxprec 64, minexp -1074",
        lossless=False,
    ),
    PluginCase(
        "sz_absolute",
        lambda: P.SZ(absolute=0.1),
        "<f4",
        S2,
        C2,
        32017,
        "absolute 0.1",
        lossless=False,
    ),
    PluginCase(
        "sz_relative",
        lambda: P.SZ(relative=0.01),
        "<f4",
        S2,
        C2,
        32017,
        "relative 0.01",
        lossless=False,
    ),
    PluginCase(
        "sz_pointwise",
        lambda: P.SZ(pointwise_relative=0.01),
        "<f4",
        S2,
        C2,
        32017,
        "pointwise relative 0.01",
        lossless=False,
    ),
    PluginCase(
        "sz_1d", lambda: P.SZ(absolute=0.5), "<f8", S1, C1, 32017, "absolute 0.5", lossless=False
    ),
    PluginCase(
        "sz3_absolute",
        lambda: P.SZ3(absolute=0.1),
        "<f4",
        S2,
        C2,
        32024,
        "absolute 0.1",
        lossless=False,
    ),
    PluginCase(
        "sz3_relative",
        lambda: P.SZ3(relative=0.01),
        "<f8",
        S2,
        C2,
        32024,
        "relative 0.01",
        lossless=False,
    ),
    PluginCase(
        "sz3_norm2",
        lambda: P.SZ3(norm2=0.5),
        "<f4",
        S2,
        C2,
        32024,
        "norm2 0.5",
        lossless=False,
        values_unchecked=SZ3_NORM2_BUG,
    ),
    PluginCase(
        "sz3_psnr",
        lambda: P.SZ3(peak_signal_to_noise_ratio=60),
        "<f4",
        S2,
        C2,
        32024,
        "PSNR 60",
        lossless=False,
    ),
    PluginCase(
        "sz3_1d", lambda: P.SZ3(absolute=0.5), "<f4", S1, C1, 32024, "absolute 0.5", lossless=False
    ),
    PluginCase(
        "sperr_rate", lambda: P.Sperr(rate=4), "<f4", S2, C2, 32028, "rate 4", lossless=False
    ),
    PluginCase(
        "sperr_psnr",
        lambda: P.Sperr(peak_signal_to_noise_ratio=80),
        "<f8",
        S2,
        C2,
        32028,
        "PSNR 80",
        lossless=False,
    ),
    PluginCase(
        "sperr_absolute",
        lambda: P.Sperr(absolute=1e-3),
        "<f4",
        S2,
        C2,
        32028,
        "absolute 0.001",
        lossless=False,
    ),
    PluginCase(
        "sperr_swap",
        lambda: P.Sperr(rate=8, swap=True),
        "<f4",
        S2,
        C2,
        32028,
        "rate 8, rank-order swap",
        lossless=False,
    ),
    PluginCase(
        "sperr_missing_nan",
        lambda: P.Sperr(rate=8, missing_value_mode=1),
        "<f4",
        S2,
        C2,
        32028,
        "rate 8, NaN marks missing values",
        lossless=False,
    ),
    PluginCase(
        "sperr_missing_large",
        lambda: P.Sperr(rate=8, missing_value_mode=2),
        "<f4",
        S2,
        C2,
        32028,
        "rate 8, values ≥ 1e35 mark missing values",
        lossless=False,
    ),
    # FCIDECOMP (CharLS JPEG-LS) and HTJ2K accept 8- and 16-bit integers only. With other types
    # their set_local fails and HDF5 silently skips the optional filter; the filter-mask check
    # below catches that.
    PluginCase("fcidecomp_u8", P.FciDecomp, "u1", S2, C2, 32018, ""),
    PluginCase("fcidecomp_i16", P.FciDecomp, "<i2", S2, C2, 32018, ""),
    PluginCase("htj2k_u8", P.Htj2k, "u1", S2, C2, 32033, ""),
    PluginCase("htj2k_i16", P.Htj2k, "<i2", S2, C2, 32033, ""),
    PluginCase("htj2k_u16_1d", P.Htj2k, "<u2", S1, C1, 32033, ""),
]


def sample(dtype: str, shape: tuple[int, ...]) -> np.ndarray[Any, Any]:
    """Smooth, deterministic test data (compressible, inside every filter's value range)."""
    count = math.prod(shape)
    if np.dtype(dtype).kind in "iu":
        return ((np.arange(count) * 37) % 251).astype(dtype).reshape(shape)
    return (np.sin(np.arange(count) / 50.0) * 100.0).astype(dtype).reshape(shape)


def test_every_hdf5plugin_filter_has_cases() -> None:
    assert {case.filter_id for case in PLUGIN_CASES} == PLUGIN_IDS


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("case", PLUGIN_CASES, ids=[case.label for case in PLUGIN_CASES])
def test_hdf5plugin_filter(tmp_path: Path, case: PluginCase) -> None:
    path = tmp_path / f"{case.label}.h5"
    data = sample(case.dtype, case.shape)
    compression = case.make()
    assert int(getattr(compression, "filter_id", -1)) == case.filter_id
    with h5py.File(path, "w") as f:
        f.create_dataset("d", data=data, chunks=case.chunks, **compression)
    with h5py.File(path, "r") as f:
        dset = f["d"]
        dcpl = dset.id.get_create_plist()
        infos = filters_of(dcpl)
        # 0: every filter of the pipeline ran on the first chunk (none was skipped).
        mask = int(dset.id.get_chunk_info(0).filter_mask)
        with allow_direct_reads():
            back = dset[...]
    (info,) = infos
    assert (info.id, info.name, info.params) == (
        case.filter_id,
        FILTER_NAMES[case.filter_id],
        case.params,
    )
    assert info.available is True
    assert info.hint is None
    assert_matches_plist(infos, dcpl)
    assert mask == (0 if case.applied else 1)
    assert back.dtype == data.dtype
    if case.values_unchecked is not None:
        return
    if case.lossless or not case.applied:
        np.testing.assert_array_equal(back, data)
    else:
        assert float(np.max(np.abs(back - data))) <= 0.05 * float(np.ptp(data))


@pytest.mark.filterwarnings("ignore")
@pytest.mark.xfail(reason=SZ3_NORM2_BUG, strict=True, raises=AssertionError)
def test_sz3_norm2_values(tmp_path: Path) -> None:
    """Upstream: the description is right (see sz3_norm2 above), the decoded values are not."""
    path = tmp_path / "sz3_norm2.h5"
    data = sample("<f4", S2)
    with h5py.File(path, "w") as f:
        f.create_dataset("d", data=data, chunks=C2, **hdf5plugin.SZ3(norm2=0.5))
    with h5py.File(path, "r") as f, allow_direct_reads():
        back = f["d"][...]  # a fresh open: decoded from disk, not served by the chunk cache
    assert float(np.max(np.abs(back - data))) <= 0.05 * float(np.ptp(data))


# --------------------------------------------------------------------------------------------
# Unavailable filters


def test_unavailable_filter_on_a_dcpl() -> None:
    dcpl = make_dcpl((4,), lambda p: p.set_filter(32767, h5z.FLAG_OPTIONAL, ()))
    (info,) = filters_of(dcpl)
    assert info == FilterInfo(
        id=32767,
        name="unknown",
        flags=int(h5z.FLAG_OPTIONAL),
        optional=True,
        cd_values=(),
        params="",
        available=False,
        hint=install_hint(32767, "unknown"),
    )
    assert info.hint is not None
    assert info.hint.startswith(generic_hint(32767, "unknown"))
    for folder in search_path():  # only folders that exist are worth pointing users at
        assert (folder in info.hint) is os.path.isdir(folder)


def test_unavailable_filters_in_a_file(tmp_path: Path) -> None:
    """HDF5 accepts optional filters that are not registered into a pipeline. The dataset
    stays describable: the missing filters are listed next to the working ones."""

    def pipeline(dcpl: Any) -> None:
        dcpl.set_shuffle()
        dcpl.set_filter(32767, h5z.FLAG_OPTIONAL, (1, 2, 3))
        dcpl.set_filter(h5z.FILTER_SZIP, h5z.FLAG_OPTIONAL, (h5z.SZIP_NN_OPTION_MASK, 16))
        dcpl.set_deflate(4)

    path = tmp_path / "missing.h5"
    with h5py.File(path, "w") as f:
        create_low_level(f, "d", h5t.STD_I32LE, (100,), make_dcpl((50,), pipeline))
    with h5py.File(path, "r") as f:
        dcpl = f["d"].id.get_create_plist()
        infos = filters_of(dcpl)
    assert summary(infos) == [
        (2, "shuffle", ""),
        (32767, "unknown", "cd_values (1, 2, 3)"),
        (4, "szip", "nearest-neighbour coding, 16 pixels per block"),
        (1, "deflate (gzip)", "level 4"),
    ]
    assert [info.available for info in infos] == [True, False, bool(h5z.filter_avail(4)), True]
    assert infos[1].hint == install_hint(32767, "unknown")
    if not infos[2].available:
        assert infos[2].hint == SZIP_HINT
    assert_matches_plist(infos, dcpl)


# --------------------------------------------------------------------------------------------
# describe_params on hand-made cd_values: every decoder branch and the raw fallbacks


def be_double(value: float) -> tuple[int, int]:
    """SZ/SZ3 store doubles as two big-endian 32-bit halves."""
    bits = int(np.array(value, ">f8").view(">u8"))
    return bits >> 32, bits & 0xFFFFFFFF


SZ_BOUNDS = (*be_double(0.1), *be_double(0.01), *be_double(0.0), *be_double(0.0))
PARAMS: list[tuple[int, tuple[int, ...], str]] = [
    (1, (9,), "level 9"),
    (1, (), ""),
    (2, (8,), ""),
    (3, (), ""),
    (4, (4 | 128, 32, 16, 64), "entropy coding, 32 pixels per block"),
    (4, (32, 16), "nearest-neighbour coding, 16 pixels per block"),
    (4, (1, 8), "options 1, 8 pixels per block"),
    (5, (8, 1, 50, 1, 4, 0, 32, 0), "full precision (nothing to pack)"),
    (5, (10, 0, 50, 2, 12, 1, 4, 0, 12, 4), "precision 12 bits, offset 4"),
    (
        5,
        (15, 0, 9, 3, 6, 2, 0, 4, 2, 2, 1, 2, 0, 11, 0),
        "precision 11 bits per member, 1 member stored as is",
    ),
    (5, (12, 0, 9, 3, 6, 2, 0, 4, 2, 2, 4, 2), "full precision (nothing to pack)"),
    (
        5,
        (0, 0, 9, 3, 99, 14, *[v for k in range(14) for v in (k, 1, 1, 0, k + 1, 0)]),
        "precision 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, … bits per member",
    ),
    (6, (2, 0, 50, 0, 4, 1, 0, 1), "integer, minbits auto"),
    (6, (0, 1, 50, 1, 4, 0, 0, 1), "float, 1 decimal digit"),
    (6, (1, 3, 50, 1, 8, 0, 0, 1), "float, E-scale 3"),
    (6, (9, 4), "scale type 9, factor 4"),
    (307, (), "blocksize 9"),
    (32000, (4, 261, 200), ""),
    (32001, (2, 2, 4, 4096), "clevel 5, blosclz, shuffle"),  # the filter's own defaults
    (32001, (2, 2, 4, 4096, 3, 0, 9), "clevel 3, compressor 9, no shuffle"),
    (32001, (2, 2, 4, 4096, 3, 7, 3), "clevel 3, snappy, filter 7"),
    (32026, (1, 0, 4, 4096, 3, 2, 4, 2, 32, 32), "clevel 3, zlib, bitshuffle"),
    (32004, (), "default block size"),
    (32004, (65536,), "block size 64.0 KB"),
    (32008, (0, 4, 4), "no compression"),
    (32008, (0, 4, 4, 0, 3), "zstd"),
    (32008, (0, 4, 4, 512, 7), "compression 7, block 512 elements"),
    (32015, (), "level 3"),
    (32015, (2**32 - 1,), "level -1"),
    (32017, (2, 0, 32, 32, 2, *SZ_BOUNDS), "absolute 0.1 and relative 0.01"),
    (32017, (2, 0, 32, 32, 3, *SZ_BOUNDS), "absolute 0.1 or relative 0.01"),
    (
        32017,
        (3, 0, 8, 8, 8, 4, *be_double(0), *be_double(0), *be_double(0), *be_double(60)),
        "PSNR 60",
    ),
    (32017, (2, 0, 32, 32, 7, *SZ_BOUNDS), "error mode 7"),
    (32024, (2, 0, 32, 32, 9, *SZ_BOUNDS), "error mode 9"),
    (32018, (1, 1, 32, 32, 8, 1, 0, 0, 0, 0, 0, 0, 0), ""),
    (32033, (1, 1, 32, 32, 1), ""),
]


@pytest.mark.parametrize(("filter_id", "cd_values", "expected"), PARAMS)
def test_describe_params(filter_id: int, cd_values: tuple[int, ...], expected: str) -> None:
    assert describe_params(filter_id, cd_values) == expected


HUGE = 2**70
RAW_FALLBACKS: list[tuple[int, tuple[int, ...]]] = [
    (40000, (1, 2, 3)),  # no decoder for this ID
    (4, (32,)),  # szip needs two values
    (5, (0, 0, 9, 9)),  # unknown nbit type class
    (5, (0, 0, 9, 3, 8, 4000, 3, 8, 4000)),  # more nbit members than values
    (5, (0, 0, 9, 3, 8, 2, 0, 3, 8, 2) * 2),  # truncated nbit nesting
    (32013, (1, 2, 3, 4)),  # not a zfp header
    (32013, (1, HUGE, 3, 4)),  # does not fit 32 bits
    (32017, (9, 0)),  # SZ dimensionality out of range
    (32017, (2, 0, 32, 32, 0)),  # SZ error bounds missing
    (32017, (1, 0, 0, 16, 0, HUGE, 0, 0, 0, 0, 0, 0, 0)),  # a double half beyond 32 bits
    (32028, (1042, 0)),  # no SPERR mode bits
    (32028, ()),
]


@pytest.mark.parametrize(("filter_id", "cd_values"), RAW_FALLBACKS)
def test_describe_params_raw_fallback(filter_id: int, cd_values: tuple[int, ...]) -> None:
    shown = ", ".join(str(v) for v in cd_values[:12])
    if len(cd_values) > 12:
        shown += f", … ({len(cd_values)} values)"
    assert describe_params(filter_id, cd_values) == (f"cd_values ({shown})" if cd_values else "")


def test_describe_params_raw_formatting() -> None:
    assert describe_params(40000, ()) == ""
    assert describe_params(40000, range(20)) == (
        "cd_values (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, … (20 values))"
    )
    numpy_values: Any = (np.uint32(6),)
    assert describe_params(1, numpy_values) == "level 6"  # NumPy integers are accepted
    assert describe_params(1, (HUGE,)) == f"level {HUGE}"  # exact, never overflows


# --------------------------------------------------------------------------------------------
# FilterInfo, errors and the read guard


def test_filter_info_is_frozen_hashable_and_picklable() -> None:
    dcpl = make_dcpl((4,), lambda p: (p.set_deflate(4), p.set_filter(32767, 1, (5,))))
    infos = filters_of(dcpl)
    assert len({*infos, *filters_of(dcpl)}) == 2
    for info in infos:
        assert pickle.loads(pickle.dumps(info)) == info  # noqa: S301 (our own object)
    with pytest.raises(FrozenInstanceError):
        infos[0].available = False  # type: ignore[misc]


def test_unusable_property_list_raises_tinyh5_error() -> None:
    with pytest.raises(TinyH5Error, match="filter pipeline could not be read") as excinfo:
        filters_of(object())
    assert "AttributeError" in excinfo.value.detail
    closed = make_dcpl((4,), lambda p: p.set_deflate(1))
    closed._close()
    with pytest.raises(TinyH5Error):
        filters_of(closed)


def test_filters_of_reads_no_values(tmp_path: Path) -> None:
    path = tmp_path / "guard.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("a", data=np.arange(100), chunks=(10,), compression="gzip")
        f.create_dataset("b", data=np.arange(100.0), chunks=(10,), **hdf5plugin.Zstd())
    reset_read_counts()
    with h5py.File(path, "r") as f:
        names = [
            info.name for key in ("a", "b") for info in filters_of(f[key].id.get_create_plist())
        ]
    assert names == ["deflate (gzip)", "Zstandard"]
    assert sum(read_counts().values()) == 0
