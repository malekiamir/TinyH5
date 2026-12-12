"""bad_* files, generated at the ci profile into a temporary directory."""

from __future__ import annotations

import json
import shutil
import struct
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest
from fixturegen import bad
from fixturegen.common import DEFAULT_SEED, PROFILES, FixtureContext

from tests.guard import allow_direct_reads
from tinyh5.core.errors import (
    CorruptFileError,
    FilterUnavailableError,
    NotHDF5Error,
    TinyH5Error,
    translate_hdf5_error,
)
from tinyh5.core.sniff import sniff_format

Generated = tuple[Path, dict[str, Any]]

#: The only files whose bytes depend on the seed (seeded garbage or random bytes).
SEEDED_FILES = {"bad_corrupt.h5", "bad_corrupt_header.h5", "bad_not_hdf5.bin"}
CATEGORY_ERRORS: dict[str, type[TinyH5Error]] = {
    "truncated": CorruptFileError,
    "corrupt": CorruptFileError,
    "missing_filter": FilterUnavailableError,
    "not_hdf5": NotHDF5Error,
    "empty": NotHDF5Error,
}


def _generate(out: Path, seed: int = DEFAULT_SEED) -> Generated:
    ctx = FixtureContext(out, PROFILES["ci"], seed=seed, verbose=False)
    with allow_direct_reads():  # the generator verifies its own output by reading it back
        result = bad.generate(ctx)
    assert result.name == "bad"
    assert result.files == list(bad.FILES)
    assert result.skipped == {}
    info = json.loads(json.dumps(result.info))  # what tests later read from the manifest
    assert info == result.info
    return out, info


@pytest.fixture(scope="module")
def generated(tmp_path_factory: pytest.TempPathFactory) -> Generated:
    return _generate(tmp_path_factory.mktemp("bad"))


def _capture(call: Callable[[], object]) -> Exception:
    try:
        call()
    except Exception as exc:
        return exc
    raise AssertionError("expected an exception")


def _assert_recorded(exc: Exception, record: dict[str, Any]) -> None:
    """The exception HDF5 raises now is exactly the one the generator recorded."""
    assert (type(exc).__name__, bad.exception_text(exc)) == (record["type"], record["message"])


def _changed_ranges(a: bytes, b: bytes) -> list[tuple[int, int]]:
    """Maximal ``[start, stop)`` byte ranges where equal-length ``a`` and ``b`` differ."""
    assert len(a) == len(b)
    diff = np.flatnonzero(np.frombuffer(a, np.uint8) != np.frombuffer(b, np.uint8))
    if diff.size == 0:
        return []
    breaks = np.flatnonzero(np.diff(diff) > 1)
    starts = [int(diff[0]), *(int(diff[i + 1]) for i in breaks)]
    stops = [*(int(diff[i]) + 1 for i in breaks), int(diff[-1]) + 1]
    return list(zip(starts, stops, strict=True))


def test_every_file_is_produced_with_its_recorded_size(generated: Generated) -> None:
    out, info = generated
    assert list(info["files"]) == list(bad.FILES)
    assert info["base"] == "bad_base.h5"
    assert info["libver"] == "earliest"
    assert info["cut_fraction"] == 0.6
    for name, entry in info["files"].items():
        assert (out / name).stat().st_size == entry["size"], name
        assert set(entry) >= {"format", "size", "opens", "open_error", "lists", "reads", "errors"}
        assert entry["opens"] == (entry["open_error"] is None), name
    assert info["files"]["bad_empty.h5"]["size"] == 0
    assert info["files"]["bad_not_hdf5.bin"]["size"] == 64 * 1024
    assert not list(out.glob("*.partial"))


def test_base_is_superblock_v0_with_v1_object_headers(generated: Generated) -> None:
    out, info = generated
    path = out / "bad_base.h5"
    raw = path.read_bytes()
    assert raw[:8] == b"\x89HDF\r\n\x1a\n"
    assert raw[8] == 0 == info["files"]["bad_base.h5"]["superblock_version"]
    assert int.from_bytes(raw[40:48], "little") == len(raw)  # end-of-file address
    versions = set()
    with h5py.File(path, "r") as f:
        versions.add(int(h5py.h5o.get_info(f.id).hdr.version))
        f.visititems(lambda _n, obj: versions.add(int(h5py.h5o.get_info(obj.id).hdr.version)))
        listing = {group: list(f[group]) for group in bad.BASE_LISTING}
        assert f["/g1"].attrs["title"] == b"kept after the cut"
        with allow_direct_reads():
            values = {p: f[p][()] for p in bad.BASE_SPECS}
        dcpl = f["/corrupt/gz"].id.get_create_plist()
        assert [dcpl.get_filter(i)[0] for i in range(dcpl.get_nfilters())] == [1]
        dcpl = f["/corrupt/fl"].id.get_create_plist()
        assert [dcpl.get_filter(i)[0] for i in range(dcpl.get_nfilters())] == [3]
    assert versions == {1}
    assert listing == bad.BASE_LISTING == info["files"]["bad_base.h5"]["lists"]
    for p, spec in bad.BASE_SPECS.items():
        np.testing.assert_array_equal(values[p], spec.values(), err_msg=p)
        assert info["objects"][p]["formula"] == spec.formula
    np.testing.assert_array_equal(values["/corrupt/gz"], np.sqrt(np.arange(8192)))
    assert values["/tail/late"][-1] == -(65_536 - 1)


def test_tail_data_is_written_last_and_the_cut_lands_inside_partial(generated: Generated) -> None:
    out, info = generated
    entry = info["files"]["bad_base.h5"]
    with h5py.File(out / "bad_base.h5", "r") as f:
        extents = {
            p: (int(f[p].id.get_offset()), int(f[p].id.get_storage_size())) for p in bad.TAIL_PATHS
        }
        headers = [int(h5py.h5o.get_info(f[p].id).addr) for p in bad.BASE_SPECS]
    (partial_at, partial_bytes), (late_at, late_bytes) = (
        extents["/tail/partial"],
        extents["/tail/late"],
    )
    assert entry["tail"]["/tail/partial"] == {"offset": partial_at, "bytes": partial_bytes}
    assert entry["tail"]["/tail/late"] == {"offset": late_at, "bytes": late_bytes}
    assert (partial_bytes, late_bytes) == (1 << 20, 1 << 19)
    assert partial_at + partial_bytes == late_at
    assert late_at + late_bytes == entry["size"]  # /tail/late's data ends the file
    cut = info["files"]["bad_truncated.h5"]["cut_at"]
    assert cut == entry["size"] * 3 // 5
    assert max(headers) < partial_at < cut <= late_at  # all metadata is kept


def test_truncated_opens_lists_root_and_g1_but_tail_late_fails(generated: Generated) -> None:
    out, info = generated
    entry = info["files"]["bad_truncated.h5"]
    path = out / "bad_truncated.h5"
    raw = path.read_bytes()
    assert len(raw) == entry["cut_at"] == entry["eoa"] == entry["size"]
    assert entry["eoa_offset"] == 40
    assert int.from_bytes(raw[40:48], "little") == len(raw)
    base = (out / "bad_base.h5").read_bytes()
    assert raw[:40] == base[:40]  # the cut base file, with only the end-of-file address patched
    assert raw[48:] == base[48 : len(raw)]
    with h5py.File(path, "r") as f:
        assert list(f) == ["corrupt", "g1", "headers", "tail"]
        assert list(f["/g1"]) == ["small_f8", "small_i4", "sub", "text"]
        assert list(f["/tail"]) == ["late", "partial"]
        with allow_direct_reads():
            small = f["/g1/small_i4"][...]
            text = f["/g1/text"][...]
            late = _capture(lambda: f["/tail/late"][...])
            partial = _capture(lambda: f["/tail/partial"][...])
        # Only the data is gone: the object headers precede the cut.
        late_info = h5py.h5o.get_info(f["/tail"].id, b"late")
        assert int(late_info.type) == h5py.h5o.TYPE_DATASET
    np.testing.assert_array_equal(small, np.arange(16, dtype="<i4"))
    assert text.tolist() == [b"alpha", b"beta", b"gamma"]
    _assert_recorded(late, entry["errors"]["/tail/late"])
    _assert_recorded(partial, entry["errors"]["/tail/partial"])
    assert entry["errors"]["/tail/late"]["category"] == "truncated"
    assert "/g1/small_i4" in entry["reads"]
    assert "/tail/late" not in entry["reads"]
    assert entry["lists"]["/g1"] == ["small_f8", "small_i4", "sub", "text"]
    assert entry["headers_intact"] == ["/tail/partial", "/tail/late"]


def test_truncated_noopen_fails_to_open(generated: Generated) -> None:
    out, info = generated
    entry = info["files"]["bad_truncated_noopen.h5"]
    path = out / "bad_truncated_noopen.h5"
    raw = path.read_bytes()
    assert raw == (out / "bad_base.h5").read_bytes()[: entry["cut_at"]]  # a plain cut
    assert int.from_bytes(raw[40:48], "little") == entry["eoa"] == entry["original_size"]
    exc = _capture(lambda: h5py.File(path, "r"))
    assert isinstance(exc, OSError)
    assert "truncated file" in str(exc)
    assert entry["opens"] is False
    _assert_recorded(exc, entry["open_error"])
    assert entry["open_error"]["op"] == "open_file"


@pytest.mark.parametrize("dataset", ["/corrupt/gz", "/corrupt/fl"])
def test_corrupt_chunk0_fails_while_other_chunks_read(generated: Generated, dataset: str) -> None:
    out, info = generated
    entry = info["files"]["bad_corrupt.h5"]
    located = entry["corrupted_chunks"][dataset]
    with h5py.File(out / "bad_corrupt.h5", "r") as f:
        dset = f[dataset]
        chunk = dset.id.get_chunk_info(0)
        assert (int(chunk.byte_offset), int(chunk.size)) == (
            located["byte_offset"],
            located["size"],
        )
        assert int(dset.id.get_num_chunks()) == 4
        with allow_direct_reads():
            first = _capture(lambda: dset[0:2048])
            rest = dset[2048:]
            one = _capture(lambda: dset[5])
    _assert_recorded(first, entry["errors"][dataset])
    assert type(one) is type(first)
    np.testing.assert_array_equal(rest, np.sqrt(np.arange(2048, 8192)))
    assert entry["reads"][dataset] == "[2048:8192]"
    assert entry["errors"][dataset]["selection"] == "[0:2048]"
    start = located["garbage_offset"]
    assert located["byte_offset"] + 1024 <= start
    assert start + 4096 + 1024 <= located["byte_offset"] + located["size"]
    assert located["filter"] == ("gzip" if dataset.endswith("gz") else "fletcher32")


def test_corrupt_damages_only_the_two_chunks(generated: Generated) -> None:
    out, info = generated
    chunks = info["files"]["bad_corrupt.h5"]["corrupted_chunks"]
    base = (out / "bad_base.h5").read_bytes()
    damaged = (out / "bad_corrupt.h5").read_bytes()
    allowed = sorted((c["garbage_offset"], c["garbage_offset"] + 4096) for c in chunks.values())
    for start, stop in _changed_ranges(base, damaged):
        assert any(lo <= start and stop <= hi for lo, hi in allowed), (start, stop)
    assert sum(stop - start for start, stop in _changed_ranges(base, damaged)) > 8000
    with h5py.File(out / "bad_corrupt.h5", "r") as f:
        assert list(f) == ["corrupt", "g1", "headers", "tail"]
        with allow_direct_reads():
            late = f["/tail/late"][...]
    np.testing.assert_array_equal(late, -np.arange(65_536, dtype="<f8"))


def test_corrupt_header_fails_to_open_while_its_parent_lists(generated: Generated) -> None:
    out, info = generated
    entry = info["files"]["bad_corrupt_header.h5"]
    header = entry["corrupted_header"]
    assert header["path"] == "/headers/victim"
    assert header["garbage_bytes"] == 64 <= header["header_bytes"]
    ranges = _changed_ranges(
        (out / "bad_base.h5").read_bytes(), (out / "bad_corrupt_header.h5").read_bytes()
    )
    assert ranges
    assert all(header["address"] <= a and b <= header["address"] + 64 for a, b in ranges)
    with h5py.File(out / "bad_corrupt_header.h5", "r") as f:
        group = f["/headers"]
        assert list(group) == ["sibling", "victim"]
        assert len(group) == 2
        assert "victim" in group
        assert group.id.links.get_info(b"victim").type == h5py.h5l.TYPE_HARD
        opened = _capture(lambda: group["victim"])
        info_exc = _capture(lambda: h5py.h5o.get_info(group.id, b"victim"))
        with allow_direct_reads():
            sibling = group["sibling"][...]
    _assert_recorded(opened, entry["errors"]["/headers/victim"])
    _assert_recorded(info_exc, entry["info_errors"]["/headers/victim"])
    assert isinstance(opened, KeyError)
    np.testing.assert_array_equal(sibling, np.arange(8, dtype="<i4") + 100)
    assert "/headers/sibling" in entry["reads"]
    assert "/headers/victim" not in entry["reads"]


def test_filter_is_patched_to_an_unknown_id(generated: Generated) -> None:
    out, info = generated
    entry = info["files"]["bad_filter.h5"]
    patch = entry["filter"]
    assert (patch["id"], patch["name"], patch["found_in"]) == (32767, "mystery", "object header")
    assert patch["flags"] in (0, 1)
    raw = (out / "bad_filter.h5").read_bytes()
    assert raw[8] == 0
    at = patch["entry_offset"]
    start, stop = patch["header"]
    assert start <= at < at + 24 <= stop
    expected_entry = b"\xff\x7f\x08\x00" + bytes([patch["flags"], 0]) + b"\x01\x00mystery\x00"
    assert raw[at : at + 16] == expected_entry
    assert raw.count(b"deflate\x00") == 0
    assert not h5py.h5z.filter_avail(32767)
    with h5py.File(out / "bad_filter.h5", "r") as f:
        assert list(f) == ["gz", "plain"]
        dcpl = f["/gz"].id.get_create_plist()
        assert dcpl.get_nfilters() == 1
        code, flags, cd_values, name = dcpl.get_filter(0)
        assert (code, flags, tuple(cd_values), name) == (32767, patch["flags"], (4,), b"mystery")
        assert f["/gz"].shape == (1000,)
        assert f["/gz"].chunks == (250,)
        with allow_direct_reads():
            failed = _capture(lambda: f["/gz"][...])
            plain = f["/plain"][...]
    _assert_recorded(failed, entry["read_error"])
    assert entry["read_error"] == entry["errors"]["/gz"]
    assert isinstance(failed, OSError)
    assert str(failed).startswith("Can't synchronously read data")
    np.testing.assert_array_equal(plain, np.arange(10, dtype="<i4"))
    assert entry["reads"] == {"/plain": "all"}


@pytest.mark.parametrize(
    ("name", "kind", "prefix"),
    [
        ("bad_not_hdf5.bin", "unknown", b""),
        ("bad_hdf4.hdf", "hdf4", b"\x0e\x03\x13\x01"),
        ("bad_matv5.mat", "mat5", b"MATLAB 5.0 MAT-file, Platform:"),
        ("bad_netcdf3.nc", "netcdf3", b"CDF\x01"),
        ("bad_empty.h5", "empty", b""),
    ],
)
def test_non_hdf5_files_have_their_magic_and_h5py_refuses_them(
    generated: Generated, name: str, kind: str, prefix: bytes
) -> None:
    out, info = generated
    entry = info["files"][name]
    path = out / name
    raw = path.read_bytes()
    assert raw.startswith(prefix)
    assert entry["format"] == kind == sniff_format(path).kind
    assert entry["magic"] == raw[:8].hex()
    assert bad.hdf5_signature_offsets(raw) == []
    assert not h5py.is_hdf5(path)
    exc = _capture(lambda: h5py.File(path, "r"))
    assert isinstance(exc, OSError)
    assert "file signature not found" in str(exc)
    _assert_recorded(exc, entry["open_error"])
    assert entry["opens"] is False


def test_matv5_header_and_element(generated: Generated) -> None:
    out, _ = generated
    raw = (out / "bad_matv5.mat").read_bytes()
    text = raw[:116]
    assert text.startswith(b"MATLAB 5.0 MAT-file, Platform:")
    assert text.rstrip(b" ") == bad.MAT5_TEXT.encode("ascii")
    assert raw[116:124] == bytes(8)  # subsystem data offset
    assert struct.unpack("<H", raw[124:126]) == (0x0100,)
    assert raw[126:128] == b"IM"
    data_type, nbytes = struct.unpack_from("<II", raw, 128)
    assert (data_type, nbytes, len(raw)) == (14, len(raw) - 136, 136 + nbytes)
    flags_tag, flags = struct.unpack_from("<2I", raw, 136), struct.unpack_from("<2I", raw, 144)
    assert flags_tag == (6, 8)
    assert flags[0] & 0xFF == 6  # mxDOUBLE_CLASS
    assert struct.unpack_from("<2I2i", raw, 152) == (5, 8, 1, 3)
    name_type, name_len = struct.unpack_from("<HH", raw, 168)
    assert (name_type, name_len, raw[172:173]) == (1, 1, b"x")
    assert struct.unpack_from("<2I3d", raw, 176) == (9, 24, 1.0, 2.0, 3.0)


def _parse_netcdf3(raw: bytes) -> dict[str, Any]:
    """A just-sufficient reader for the classic NetCDF header (one variable, text attributes)."""
    pos = 0

    def ints(n: int) -> tuple[int, ...]:
        nonlocal pos
        values = struct.unpack_from(f">{n}i", raw, pos)
        pos += 4 * n
        return values

    def text(length: int) -> str:
        nonlocal pos
        value = raw[pos : pos + length].decode("utf-8")
        pos += length + (-length % 4)
        return value

    def attributes() -> dict[str, str]:
        tag, count = ints(2)
        assert tag == 12
        found = {}
        for _ in range(count):
            key = text(ints(1)[0])
            nc_type, length = ints(2)
            assert nc_type == 2  # NC_CHAR
            found[key] = text(length)
        return found

    assert raw[:4] == b"CDF\x01"
    pos = 4
    assert ints(1) == (0,)  # numrecs
    tag, ndims = ints(2)
    assert (tag, ndims) == (10, 1)
    dims = {text(ints(1)[0]): ints(1)[0]}
    gatts = attributes()
    tag, nvars = ints(2)
    assert (tag, nvars) == (11, 1)
    var_name = text(ints(1)[0])
    rank, dim_id = ints(2)
    vatts = attributes()
    nc_type, vsize, begin = ints(3)
    values = struct.unpack_from(f">{vsize // 4}f", raw, begin)
    assert begin == pos  # the data starts right after the header
    assert begin + vsize == len(raw)
    return {
        "dims": dims,
        "gatts": gatts,
        "var": (var_name, rank, dim_id, nc_type, vatts),
        "values": values,
    }


def test_netcdf3_header_parses(generated: Generated) -> None:
    out, info = generated
    parsed = _parse_netcdf3((out / "bad_netcdf3.nc").read_bytes())
    entry = info["files"]["bad_netcdf3.nc"]
    assert parsed["dims"] == entry["dimensions"] == {"x": 4}
    assert parsed["gatts"] == entry["global_attributes"]
    assert parsed["var"] == ("temperature", 1, 0, 5, {"units": "K"})
    assert list(parsed["values"]) == entry["variables"]["temperature"]["values"]


def test_netcdf3_reads_with_ncdump(generated: Generated) -> None:
    ncdump = shutil.which("ncdump")
    if ncdump is None:
        pytest.skip("ncdump is not installed")
    out, _ = generated
    proc = subprocess.run(
        [ncdump, str(out / "bad_netcdf3.nc")],
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    assert "temperature = 270.5, 271.5, 272.5, 273.5 ;" in proc.stdout
    assert ':title = "TinyH5 bad_netcdf3.nc fixture" ;' in proc.stdout


def test_hdf4_descriptor_block(generated: Generated) -> None:
    out, info = generated
    raw = (out / "bad_hdf4.hdf").read_bytes()
    assert raw[:4] == b"\x0e\x03\x13\x01"
    ndds, next_block = struct.unpack_from(">hi", raw, 4)
    assert (ndds, next_block) == (16, 0)
    descriptors = [struct.unpack_from(">HHii", raw, 10 + 12 * i) for i in range(ndds)]
    tag, ref, offset, length = descriptors[0]
    assert (tag, ref, length) == (30, 1, 92)  # DFTAG_VERSION
    assert all(d == (1, 0, -1, -1) for d in descriptors[1:])  # DFTAG_NULL
    assert offset + length == len(raw)
    assert list(struct.unpack_from(">3I", raw, offset)) == info["files"]["bad_hdf4.hdf"]["version"]
    assert raw[offset + 12 : offset + 92].rstrip(b"\0").decode() == bad.HDF4_VERSION_TEXT


def test_recorded_failures_translate_to_tinyh5_errors(generated: Generated) -> None:
    """``translate_hdf5_error`` classifies every message HDF5 2.0 actually produced."""
    _, info = generated
    exception_types: dict[str, type[Exception]] = {
        "OSError": OSError,
        "KeyError": KeyError,
        "RuntimeError": RuntimeError,
        "ValueError": ValueError,
    }
    checked = 0
    for name, entry in info["files"].items():
        records = [
            entry["open_error"],
            *entry["errors"].values(),
            *entry.get("info_errors", {}).values(),
        ]
        for record in records:
            if record is None:
                continue
            exc = exception_types[record["type"]](record["message"])
            err = translate_hdf5_error(exc, path=record["path"] or "/", file_path=name)
            assert type(err) is CATEGORY_ERRORS[record["category"]], (name, record, err)
            checked += 1
    # 2 truncated + 1 no-open + 2 chunks + 2 header + 1 filter + 5 foreign files
    assert checked == 13


def test_generation_is_deterministic(tmp_path: Path, generated: Generated) -> None:
    out, info = generated
    again, again_info = _generate(tmp_path)
    assert again_info == info
    for name in bad.FILES:
        assert (again / name).read_bytes() == (out / name).read_bytes(), name


def test_seed_only_changes_the_garbage(tmp_path: Path, generated: Generated) -> None:
    out, info = generated
    other, other_info = _generate(tmp_path, seed=DEFAULT_SEED + 1)
    for name in bad.FILES:
        same = (other / name).read_bytes() == (out / name).read_bytes()
        assert same == (name not in SEEDED_FILES), name
    assert other_info["files"]["bad_filter.h5"] == info["files"]["bad_filter.h5"]
    assert (
        other_info["files"]["bad_corrupt.h5"]["errors"] == info["files"]["bad_corrupt.h5"]["errors"]
    )


def test_locate_deflate_entry_requires_exactly_one_match() -> None:
    entry = b"\x01\x00\x08\x00\x01\x00\x01\x00deflate\x00\x04\x00\x00\x00"
    data = b"x" * 40 + entry + b"y" * 40
    assert bad.locate_deflate_entry(data, 30, 80) == (40, "object header")
    assert bad.locate_deflate_entry(data, 0, 10) == (40, "whole file")
    mandatory = entry.replace(b"\x01\x00\x01\x00deflate", b"\x00\x00\x01\x00deflate")
    assert bad.locate_deflate_entry(b"z" * 8 + mandatory, 0, 40) == (8, "object header")
    with pytest.raises(AssertionError, match="found 2"):
        bad.locate_deflate_entry(data + entry, 0, len(data) + len(entry))
    with pytest.raises(AssertionError, match="found 0"):
        bad.locate_deflate_entry(b"nothing here", 0, 12)
    with pytest.raises(AssertionError, match="found 0"):  # level 6, not the level-4 entry
        bad.locate_deflate_entry(entry.replace(b"\x04\x00\x00\x00", b"\x06\x00\x00\x00"), 0, 24)
    patched = bad.patch_filter(data, 40)
    assert len(patched) == len(data)
    assert patched[40:56] == b"\xff\x7f\x08\x00\x01\x00\x01\x00mystery\x00"
    assert patched[:40] == data[:40]
    assert patched[56:] == data[56:]


def test_helpers() -> None:
    signature = b"\x89HDF\r\n\x1a\n"
    assert bad.hdf5_signature_offsets(b"") == []
    assert bad.hdf5_signature_offsets(signature) == [0]
    assert bad.hdf5_signature_offsets(b"\0" * 512 + signature) == [512]
    assert bad.hdf5_signature_offsets(b"\0" * 100 + signature) == []  # not a probed offset
    assert bad.exception_text(KeyError("quoted?")) == "quoted?"
    assert bad.exception_text(OSError("plain")) == "plain"
    spec = bad.DatasetSpec("/x", "<i4", (2, 3), "i + 100")
    np.testing.assert_array_equal(spec.values(), np.arange(100, 106, dtype="<i4").reshape(2, 3))
    with pytest.raises(ValueError, match="unknown formula"):
        bad.DatasetSpec("/y", "<i4", (2,), "i * 3").values()
    assert bad.BASE_SPECS["/corrupt/gz"].describe() == {
        "dtype": "<f8",
        "shape": [8192],
        "layout": "chunked",
        "chunks": [2048],
        "filters": [1],
        "formula": "sqrt(i)",
    }
