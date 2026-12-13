"""``services.codegen.snippet_for``: golden snippets per kind and per read form, literals
(non-UTF-8 names as bytes, underscores, escapes), ``import hdf5plugin`` exactly when a filter
is not built in, ``open_kwargs`` written out, and the arbiter: every dataset and named
datatype of zoo.h5, sample.h5 and big_table.h5, their links, and up to 200 groups, run in one
subprocess whose working directory is an empty temporary folder, with zero failures.

Grid selections (M3 contract 4.2.9, 8.1.2): every selection snippet runs from an empty working
directory and reads what core's Slicer reads for the selection in the grid's orientation: the
ten forms of UX7, the three low-level hyperslab forms of UX8 (and an N-D transposed one), the
compound N-D form on ``/shapes/compound_2d``, big-endian vlen numbers swapped back, and a
default selection of every zoo dataset; ``.fields`` left out when every member is selected,
more than 200 names wrapped 8 per line, the size comment above 16 MiB and the reordered
comment."""

from __future__ import annotations

import ast
import json
import math
import os
import pickle
import subprocess
import sys
import textwrap
from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest

from tests.conftest import X87_NUMPY, FixtureStore
from tinyh5.core.budget import MemoryBudget
from tinyh5.core.dtypes import DtypeInfo, describe_dtype
from tinyh5.core.filehandle import LocalH5File
from tinyh5.core.filters import FilterInfo
from tinyh5.core.nodeinfo import NodeInfo, NodeKind, child_links, inspect_node
from tinyh5.core.slicer import ReadRequest, Slicer
from tinyh5.core.util import MiB
from tinyh5.services.codegen import (
    BUILTIN_FILTERS,
    FIELDS_WRAP_AT,
    LOW_LEVEL_MAX_BYTES,
    SELECTION_SIZE_NOTE,
    snippet_for,
)
from tinyh5.services.gridgeom import GridSelection, SliceSpec

REPO_ROOT = Path(__file__).resolve().parents[2]
SAMPLE = REPO_ROOT / "tinyh5" / "resources" / "sample.h5"
FILE = "/data/zoo.h5"
MAX_GROUPS = 200

#: zoo datasets ``dset[0:100]`` cannot read without ``import hdf5plugin`` [C9].
PLUGIN_DATASETS = {
    "/filters/bitshuffle",
    "/filters/blosc",
    "/filters/blosc2",
    "/filters/bzip2",
    "/filters/fcidecomp",
    "/filters/htj2k",
    "/filters/lz4",
    "/filters/sperr",
    "/filters/stacked_shuffle_zstd_gzip",
    "/filters/sz",
    "/filters/sz3",
    "/filters/zfp_accuracy",
    "/filters/zfp_rate",
    "/filters/zstd",
}
#: zoo datasets plain slicing cannot read even with hdf5plugin, and the form each gets [C9].
SPECIAL_FORMS = {
    "/dtypes/float80_raw": "mtype=h5py.h5t.py_create(buf.dtype)",
    "/dtypes/opaque_tagged": "mtype=dset.id.get_type()",
    "/dtypes/time_unix_d64": "mtype=dset.id.get_type()",
    "/layouts/external_raw": 'dapl.set_efile_prefix(b"${ORIGIN}")',
}
if X87_NUMPY is not None:  # x86_64 Linux: h5py maps x87 to np.longdouble; slicing reads it
    del SPECIAL_FORMS["/dtypes/float80_raw"]


# ---------------------------------------------------------------------------- helpers
def _walk(handle: LocalH5File) -> Iterator[NodeInfo]:
    """Every object once (breadth-first, hard-link cycles followed once), then every link."""
    seen: set[int] = set()
    queue = deque(["/"])
    while queue:
        path = queue.popleft()
        info = inspect_node(handle, path)
        yield info
        if info.kind is not NodeKind.GROUP:
            continue
        start = 0
        while True:
            links = child_links(handle, path, start, 1000)
            for link in links:
                child = f"{path.rstrip('/')}/{link.name}"
                if link.link_type != "hard":
                    yield inspect_node(handle, child)
                elif link.address is not None and link.address not in seen:
                    seen.add(link.address)
                    queue.append(child)
            if len(links) < 1000:
                break
            start += len(links)


def _infos(path: Path) -> list[NodeInfo]:
    with LocalH5File(path, MemoryBudget(512 * MiB)) as handle:
        return list(_walk(handle))


@pytest.fixture(scope="module")
def zoo_path(fixtures: FixtureStore) -> Path:
    return fixtures.path("zoo", "zoo.h5")


@pytest.fixture(scope="module")
def zoo(zoo_path: Path) -> dict[str, NodeInfo]:
    return {info.path: info for info in _infos(zoo_path)}


def _body(snippet: str) -> list[str]:
    """The lines inside the ``with`` block, dedented."""
    lines = snippet.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("with h5py.File("))
    return [line.removeprefix("    ") for line in lines[start + 1 :]]


def _imports(snippet: str) -> list[str]:
    return [line for line in snippet.splitlines() if line.startswith("import ")]


def _compiles(snippet: str) -> None:
    ast.parse(snippet)


def _unmappable_x87(info: NodeInfo) -> NodeInfo:
    """``/dtypes/float80_raw`` as described where NumPy cannot hold the x87 type (macOS arm64,
    Windows; there ``info`` itself): no NumPy type, read through float64 with a note. On x86_64
    Linux h5py maps the type to np.longdouble and the snippet slices it, so the forms for types
    NumPy cannot hold are checked on this description (``snippet_for`` only reads ``info``)."""
    dtype = info.dtype_info
    if X87_NUMPY is None or dtype is None:
        return info
    unmapped = replace(
        dtype,
        numpy=None,
        read_dtype=np.dtype(np.float64),
        conversion_note="80-bit long double shown as float64",
    )
    return replace(info, dtype_info=unmapped)


# ---------------------------------------------------------------------------- golden snippets
def test_golden_slicing(zoo: dict[str, NodeInfo]) -> None:
    assert snippet_for(FILE, zoo["/dtypes/int32"]) == textwrap.dedent(
        """\
        import h5py

        with h5py.File("/data/zoo.h5", "r") as f:
            dset = f["/dtypes/int32"]  # int32 · 5
            data = dset[0:5]
        """
    )
    assert _body(snippet_for(FILE, zoo["/images/large"])) == [
        'dset = f["/images/large"]  # uint8 · 2,048×2,048',
        "data = dset[0:100]",
    ]


def test_golden_shapes(zoo: dict[str, NodeInfo]) -> None:
    assert _body(snippet_for(FILE, zoo["/shapes/scalar_f8"]))[-1] == "value = dset[()]"
    for path in (
        "/shapes/zero_2d",
        "/shapes/zero_cols",
        "/shapes/zero_3d",
        "/shapes/zero_compound",
    ):
        assert _body(snippet_for(FILE, zoo[path]))[-1] == "data = dset[...]", path
    assert _body(snippet_for(FILE, zoo["/shapes/null_f4"])) == [
        'dset = f["/shapes/null_f4"]  # float32 · empty',
        "print(dset.shape)  # None: empty dataspace",
    ]


def test_golden_raw_file_type(zoo: dict[str, NodeInfo]) -> None:
    snippet = snippet_for(FILE, zoo["/dtypes/opaque_tagged"])
    assert _imports(snippet) == ["import h5py", "import numpy"]
    assert _body(snippet) == [
        "dset = f[\"/dtypes/opaque_tagged\"]  # opaque[16] 'tinyh5:uuid' · 3",
        'buf = numpy.empty(dset.shape, "V16")',
        "dset.id.read(h5py.h5s.ALL, h5py.h5s.ALL, buf, mtype=dset.id.get_type())  # raw bytes",
    ]
    assert _body(snippet_for(FILE, zoo["/dtypes/time_unix_d64"]))[1] == (
        'buf = numpy.empty(dset.shape, "V8")'
    )


def test_golden_py_create(zoo: dict[str, NodeInfo]) -> None:
    if X87_NUMPY is not None:  # x86_64 Linux: np.longdouble, read by plain slicing
        snippet = snippet_for(FILE, zoo["/dtypes/float80_raw"])
        assert _imports(snippet) == ["import h5py"]
        assert _body(snippet)[1:] == ["data = dset[0:6]"]
    snippet = snippet_for(FILE, _unmappable_x87(zoo["/dtypes/float80_raw"]))
    assert _imports(snippet) == ["import h5py", "import numpy"]
    assert _body(snippet) == [
        'dset = f["/dtypes/float80_raw"]  # long double (16 bytes) · 6',
        'buf = numpy.empty(dset.shape, numpy.dtype("<f8"))',
        (
            "dset.id.read(h5py.h5s.ALL, h5py.h5s.ALL, buf, mtype=h5py.h5t.py_create(buf.dtype))"
            "  # 80-bit long double shown as float64"
        ),
    ]


def test_golden_external_origin(zoo: dict[str, NodeInfo]) -> None:
    assert _body(snippet_for(FILE, zoo["/layouts/external_raw"])) == [
        "dapl = h5py.h5p.create(h5py.h5p.DATASET_ACCESS)",
        'dapl.set_efile_prefix(b"${ORIGIN}")  # raw files next to this file',
        'dset = h5py.Dataset(h5py.h5d.open(f.id, b"/layouts/external_raw", dapl))  # int32 · 12×10',
        "data = dset[0:12]",
    ]


def test_golden_metadata_only(zoo: dict[str, NodeInfo]) -> None:
    info = zoo["/dtypes/int32"]
    assert info.dtype_info is not None
    bad = replace(
        info, dtype_info=replace(info.dtype_info, unsupported_reason="HDF5 cannot convert it.")
    )
    assert _body(snippet_for(FILE, bad))[-1] == (
        "print(dset.shape)  # values cannot be read: HDF5 cannot convert it."
    )
    big = replace(_unmappable_x87(zoo["/dtypes/float80_raw"]), shape=(2 * MiB,))
    assert big.logical_bytes > LOW_LEVEL_MAX_BYTES
    snippet = snippet_for(FILE, big)
    assert _body(snippet)[-1] == (
        "print(dset.shape)  # needs a low-level read of the whole dataset (32.0 MB)"
    )
    assert "import numpy" not in snippet
    empty_raw = replace(zoo["/dtypes/time_unix_d64"], shape=(0,))
    assert _body(snippet_for(FILE, empty_raw))[-1] == "print(dset.shape)  # no elements to read"


def test_unavailable_filter_gives_metadata_only(zoo: dict[str, NodeInfo]) -> None:
    missing = FilterInfo(32099, "mystery", 0, False, (), "", False, "Install it.")
    info = replace(zoo["/filters/zstd"], filters=(missing,))
    snippet = snippet_for(FILE, info)
    assert _body(snippet)[-1] == (
        "print(dset.shape)  # values cannot be read: filter mystery (32099) is not available"
    )
    assert "import hdf5plugin" in snippet


def test_golden_group(zoo: dict[str, NodeInfo]) -> None:
    assert _body(snippet_for(FILE, zoo["/groups"])) == [
        'grp = f["/groups"]  # group',
        "names = list(grp)[:20]",
    ]
    counted = replace(zoo["/"], child_count=12_345)
    assert _body(snippet_for(FILE, counted))[0] == 'grp = f["/"]  # group · 12,345 links'


def test_golden_links(zoo: dict[str, NodeInfo]) -> None:
    assert _body(snippet_for(FILE, zoo["/links/soft"])) == [
        'link = f.get("/links/soft", getlink=True)  # soft link → /dtypes/int32',
        'dset = f["/links/soft"]  # int32 · 5',
        "data = dset[0:5]",
    ]
    assert _body(snippet_for(FILE, zoo["/links/soft_to_group"])) == [
        'link = f.get("/links/soft_to_group", getlink=True)  # soft link → /groups/compact_3',
        'grp = f["/links/soft_to_group"]  # group',
        "names = list(grp)[:20]",
    ]
    assert _body(snippet_for(FILE, zoo["/links/external"]))[0] == (
        'link = f.get("/links/external", getlink=True)  # external link → zoo_external.h5:/data'
    )
    broken = _body(snippet_for(FILE, zoo["/links/soft_broken"]))
    assert len(broken) == 1
    assert broken[0].startswith(
        'link = f.get("/links/soft_broken", getlink=True)  # broken → /nonexistent: '
    )
    unresolved = NodeInfo(
        "/e", "e", NodeKind.EXTERNAL_LINK, link=zoo["/links/external"].link, target_kind=None
    )
    assert _body(snippet_for(FILE, unresolved))[1] == '# obj = f["/e"] follows the link'
    user = NodeInfo("/u", "u", NodeKind.UNKNOWN_LINK)
    assert _body(snippet_for(FILE, user)) == [
        'link = f.get("/u", getlink=True)  # user-defined link: h5py does not follow it'
    ]


def test_golden_named_datatype(zoo: dict[str, NodeInfo]) -> None:
    assert _body(snippet_for(FILE, zoo["/types/enum_t"])) == [
        'dtype = f["/types/enum_t"].dtype  # enum uint8 (3 labels)'
    ]
    info = zoo["/types/enum_t"]
    assert info.dtype_info is not None
    unmapped = replace(info, dtype_info=replace(info.dtype_info, numpy=None))
    assert _body(snippet_for(FILE, unmapped)) == [
        'tid = h5py.h5t.open(f.id, b"/types/enum_t")  # enum uint8 (3 labels)',
        "size = tid.get_size()  # NumPy has no equivalent of this type",
    ]


def test_golden_attributes(zoo: dict[str, NodeInfo]) -> None:
    info = zoo["/filters/zstd"]
    snippet = snippet_for(FILE, info, attr="units")
    assert _body(snippet) == ['value = f["/filters/zstd"].attrs["units"]']
    assert "import hdf5plugin" not in snippet  # attributes are never filtered
    assert _body(snippet_for(FILE, info, attr="when", attr_unreadable="TIME has no type.")) == [
        (
            'shape = f["/filters/zstd"].attrs.get_id("when").shape'
            "  # values cannot be read: TIME has no type."
        )
    ]
    odd = b"caf\xe9".decode("utf-8", "surrogateescape")
    assert _body(snippet_for(FILE, info, attr=odd)) == [
        'value = f["/filters/zstd"].attrs[b"caf\\xe9"]'
    ]


def test_golden_widened_complex() -> None:
    """HDF5 2.0's complex32 widens only through a native complex memory type."""
    c8 = describe_dtype(np.dtype("<c8"))
    dtype = replace(
        c8, hdf5_class="complex", short="complex32", conversion_note="complex32 shown as complex64"
    )
    info = NodeInfo("/c", "c", NodeKind.DATASET, shape=(4,), dtype_info=dtype)
    assert _body(snippet_for(FILE, info))[1:] == [
        'buf = numpy.empty(dset.shape, numpy.dtype("<c8"))',
        (
            "dset.id.read(h5py.h5s.ALL, h5py.h5s.ALL, buf, mtype=h5py.h5t.NATIVE_FLOAT_COMPLEX)"
            "  # complex32 shown as complex64"
        ),
    ]


def test_structured_read_dtype_literal() -> None:
    read = np.dtype({"names": ["a", "b"], "formats": ["<f8", ("<i4", (3,))], "offsets": [0, 16],
                     "itemsize": 40_000})  # fmt: skip
    dtype: DtypeInfo = replace(describe_dtype(read), numpy=None, read_dtype=read)
    info = NodeInfo("/s", "s", NodeKind.DATASET, shape=(2,), dtype_info=dtype)
    line = _body(snippet_for(FILE, info))[1]
    assert line == (
        'buf = numpy.empty(dset.shape, numpy.dtype({"names": ["a", "b"], "formats": ["<f8", '
        '("<i4", (3,))], "offsets": [0, 16], "itemsize": 40_000}))'
    )
    literal = line.removeprefix("buf = numpy.empty(dset.shape, numpy.dtype(").removesuffix("))")
    assert np.dtype(eval(literal)) == read  # noqa: S307 - a literal this test just checked


def test_variable_length_members_need_tinyh5(zoo: dict[str, NodeInfo]) -> None:
    info = zoo["/dtypes/compound_nested"]
    assert info.dtype_info is not None
    unmapped = replace(info, dtype_info=replace(info.dtype_info, numpy=None))
    assert _body(snippet_for(FILE, unmapped))[-1] == (
        "print(dset.shape)  # values need TinyH5's conversion of variable-length members"
    )


# ---------------------------------------------------------------------------- literals
def test_non_utf8_names_become_bytes_literals() -> None:
    name = "/" + b'caf\xe9 "q"'.decode("utf-8", "surrogateescape")
    info = NodeInfo(name, name[1:], NodeKind.GROUP)
    snippet = snippet_for(FILE, info)
    assert _body(snippet)[0] == 'grp = f[b"/caf\\xe9 \\"q\\""]  # group'
    _compiles(snippet)


def test_unicode_and_escapes_in_string_literals() -> None:
    path = '/données é 数据/a"b\\c\nd'
    info = NodeInfo(path, path.rsplit("/", 1)[1], NodeKind.GROUP)
    snippet = snippet_for("C:\\Users\\Ana\\données é 数据.h5", info)
    assert 'with h5py.File("C:\\\\Users\\\\Ana\\\\données é 数据.h5", "r") as f:' in snippet
    assert _body(snippet)[0] == 'grp = f["/données é 数据/a\\"b\\\\c\\nd"]  # group'
    tree = ast.parse(snippet)
    constants = [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant)]
    assert path in constants
    assert "C:\\Users\\Ana\\données é 数据.h5" in constants


def test_non_utf8_file_path_is_a_bytes_literal() -> None:
    path = "/tmp/" + b"r\xe9sultats.h5".decode("utf-8", "surrogateescape")
    snippet = snippet_for(path, NodeInfo("/", "/", NodeKind.GROUP))
    assert 'with h5py.File(b"/tmp/r\\xe9sultats.h5", "r") as f:' in snippet


def test_comments_stay_on_one_line() -> None:
    reason = "line one\nline two\x00" + b"\xff".decode("utf-8", "surrogateescape") + "x" * 500
    info = NodeInfo("/b", "b", NodeKind.BROKEN_LINK, broken_reason=reason)
    snippet = snippet_for(FILE, info)
    (line,) = _body(snippet)
    assert "line one\\nline two\\x00\\xff" in line
    assert line.endswith("…")
    _compiles(snippet)
    snippet.encode("utf-8")  # no lone surrogates anywhere


def test_open_kwargs_are_written_out(zoo: dict[str, NodeInfo]) -> None:
    info = zoo["/dtypes/int32"]
    snippet = snippet_for(FILE, info, open_kwargs={"locking": False})
    assert 'with h5py.File("/data/zoo.h5", "r", locking=False) as f:' in snippet
    snippet = snippet_for(FILE, info, open_kwargs={"swmr": True, "rdcc_nbytes": 4_194_304})
    assert 'with h5py.File("/data/zoo.h5", "r", swmr=True, rdcc_nbytes=4_194_304) as f:' in snippet
    snippet = snippet_for(FILE, info, open_kwargs={"driver": None, "userblock_size": 512})
    assert '"r", driver=None, userblock_size=512)' in snippet
    with pytest.raises(ValueError, match="keyword"):
        snippet_for(FILE, info, open_kwargs={"not valid": 1})
    with pytest.raises(TypeError, match="open"):
        snippet_for(FILE, info, open_kwargs={"x": object()})


def test_hdf5plugin_import_exactly_for_non_builtin_filters(zoo: dict[str, NodeInfo]) -> None:
    assert frozenset({1, 2, 3, 4, 5, 6, 32000}) == BUILTIN_FILTERS
    for path, info in zoo.items():
        snippet = snippet_for(FILE, info)
        wanted = any(f.id not in BUILTIN_FILTERS for f in info.filters)
        assert ("import hdf5plugin" in snippet) == wanted, path
    for path in PLUGIN_DATASETS:
        assert "import hdf5plugin" in snippet_for(FILE, zoo[path]), path
    for path in ("/filters/lzf", "/layouts/chunked_all_builtin", "/layouts/chunked_nbit"):
        assert "import hdf5plugin" not in snippet_for(FILE, zoo[path]), path


def test_named_regression_forms(zoo: dict[str, NodeInfo]) -> None:
    for path, form in SPECIAL_FORMS.items():
        assert form in snippet_for(FILE, zoo[path]), path
    float80 = "\n".join(_body(snippet_for(FILE, zoo["/dtypes/float80_raw"])))
    assert ("dset[" in float80) == (X87_NUMPY is not None)  # sliced on x86_64 Linux only


def test_every_zoo_snippet_parses(zoo: dict[str, NodeInfo]) -> None:
    for info in zoo.values():
        _compiles(snippet_for(FILE, info))


# ---------------------------------------------------------------------------- the arbiter
_RUNNER = r"""
import contextlib, io, json, sys

snippets = json.load(open(sys.argv[1], encoding="utf-8"))
# Snippets that do not import hdf5plugin run first, so they prove they do not need it.
snippets.sort(key=lambda item: "import hdf5plugin" in item[1])
failures, plugin_before = [], []
for name, code in snippets:
    if "import hdf5plugin" not in code and "hdf5plugin" in sys.modules:
        plugin_before.append(name)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            exec(compile(code, name, "exec"), {"__name__": "__snippet__"})
    except Exception as exc:
        failures.append([name, f"{type(exc).__name__}: {exc}"[:300]])
print(json.dumps({"ran": len(snippets), "failures": failures, "plugin_before": plugin_before}))
"""


def _odd_file(folder: Path) -> Path:
    """A file with names snippets must quote: non-UTF-8, quotes, backslashes, Unicode, plus a
    compound with an OPAQUE member and attributes with odd names."""
    folder.mkdir(parents=True)
    path = folder / "données é 数据.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset(b"caf\xe9", data=np.arange(3))
        f.create_dataset('q"uote\\back', data=np.arange(4.0))
        group = f.create_group("données é 数据")
        group.create_dataset("sub", data=np.arange(200).reshape(20, 10))
        f.create_dataset("rec", data=np.zeros(3, dtype=[("a", "<i4"), ("b", "V4")]))
        f["soft"] = h5py.SoftLink("/données é 数据/sub")
        dset = f["données é 数据/sub"]
        dset.attrs["plain"] = 1.5
        dset.attrs[b"caf\xe9"] = np.arange(3)
        dset.attrs['q"\\'] = "text"
    return path


def _snippets(
    file_path: Path, infos: list[NodeInfo], groups_left: int
) -> tuple[list[list[str]], int]:
    result: list[list[str]] = []
    for info in infos:
        if info.kind is NodeKind.GROUP:
            if groups_left <= 0:
                continue
            groups_left -= 1
        snippet = snippet_for(str(file_path), info)
        result.append([f"{file_path.name}:{info.path}", snippet])
    return result, groups_left


def test_every_snippet_runs_from_an_empty_folder(fixtures: FixtureStore, tmp_path: Path) -> None:
    zoo_path = fixtures.path("zoo", "zoo.h5")
    big_table = fixtures.path("big_table", "big_table.h5")
    odd = _odd_file(tmp_path / "folder with spaces")
    assert SAMPLE.is_file(), "the bundled sample file is missing"
    snippets: list[list[str]] = []
    groups_left = MAX_GROUPS
    # Groups: all of sample.h5's first, then zoo's in walk order, at most 200 in all.
    for path in (SAMPLE, zoo_path, big_table, odd):
        infos = _infos(path)
        made, groups_left = _snippets(path, infos, groups_left if path != odd else 10)
        snippets.extend(made)
    with LocalH5File(odd, MemoryBudget(64 * MiB)) as handle:
        sub = inspect_node(handle, "/données é 数据/sub")
        attrs = ("plain", b"caf\xe9".decode("utf-8", "surrogateescape"), 'q"\\')
        snippets.extend(
            [f"{odd.name}:attr {name!r}", snippet_for(str(odd), sub, attr=name)] for name in attrs
        )
    assert len(snippets) > 300
    names = [name for name, _ in snippets]
    zoo_names = {name.split(":", 1)[1] for name in names if name.startswith("zoo.h5:")}
    assert zoo_names >= PLUGIN_DATASETS
    assert set(SPECIAL_FORMS) <= zoo_names
    kinds_seen = {code.split("\n")[3].split(" = ")[0].strip() for _, code in snippets}
    assert {"dset", "grp", "link", "dtype", "value"} <= kinds_seen

    work = tmp_path / "runner"
    work.mkdir()
    (work / "snippets.json").write_text(json.dumps(snippets), encoding="utf-8")
    (work / "run_snippets.py").write_text(_RUNNER, encoding="utf-8")
    empty = tmp_path / "empty cwd"
    empty.mkdir()
    env = {k: v for k, v in os.environ.items() if k not in ("HDF5_PLUGIN_PATH", "PYTHONPATH")}
    proc = subprocess.run(
        [sys.executable, "-I", str(work / "run_snippets.py"), str(work / "snippets.json")],
        cwd=empty,
        env=env,
        capture_output=True,
        text=True,
        timeout=240,
        check=False,
    )
    assert proc.returncode == 0, (
        f"exit {proc.returncode}\n{proc.stdout[-3000:]}\n{proc.stderr[-3000:]}"
    )
    result: dict[str, Any] = json.loads(proc.stdout.strip().splitlines()[-1])
    assert result["ran"] == len(snippets)
    assert result["failures"] == [], "\n".join(f"{n}: {e}" for n, e in result["failures"])
    assert result["plugin_before"] == []
    assert list(empty.iterdir()) == []  # nothing written to the working directory
    groups = sum(1 for _, code in snippets if "names = list(grp)" in code)
    assert groups <= MAX_GROUPS + 10 + 3  # links to groups and the odd file's add a few


@pytest.mark.parametrize(
    "text",
    ["plain", "a" * 100_001, 'quo"te', "back\\slash", "tab\there", "nbsp\xa0", "é数据🚀", "\x7f"],
)
def test_string_literals_escape_as_per_character(text: str) -> None:
    """The fast path for names with nothing to escape gives the per-character result."""
    from tinyh5.services import codegen

    slow = '"' + "".join(codegen._escape(ch) for ch in text) + '"'
    assert codegen._str_lit(text) == slow
    assert ast.literal_eval(slow) == text


# ------------------------------------------------------------ grid selections (M3 4.2.9)
#: Runs selection snippets from an empty working directory and pickles what each one read
#: (``cols``, else ``data``, else ``buf``, else ``value``) into the file named by argv[2].
_SELECTION_RUNNER = r"""
import contextlib, io, json, pickle, sys

snippets = json.load(open(sys.argv[1], encoding="utf-8"))
snippets.sort(key=lambda item: "import hdf5plugin" in item[1])
results, failures, plugin_before = {}, [], []
for name, code in snippets:
    if "import hdf5plugin" not in code and "hdf5plugin" in sys.modules:
        plugin_before.append(name)
    ns = {"__name__": "__snippet__"}
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            exec(compile(code, name, "exec"), ns)
    except Exception as exc:
        failures.append([name, f"{type(exc).__name__}: {exc}"[:300]])
        continue
    for var in ("cols", "data", "buf", "value"):
        if var in ns:
            try:
                results[name] = (var, pickle.dumps(ns[var]))
            except Exception as exc:  # h5py references do not pickle
                results[name] = (var, None)
            break
with open(sys.argv[2], "wb") as out:
    pickle.dump(results, out)
print(json.dumps({"ran": len(snippets), "failures": failures, "plugin_before": plugin_before}))
"""


@dataclass(frozen=True)
class SelectionCase:
    """One grid selection: the snippet's name, the file, the dataset and the grid's view."""

    name: str
    file: Path
    path: str
    rows: tuple[int, int]
    cols: tuple[int, int] | None = None
    dims: tuple[int, int | None] | None = None  # (row_dim, col_dim); None: the default
    sliders: tuple[tuple[int, int], ...] = ()  # (dimension, index)
    fields: tuple[str, ...] | None = None
    leaves: tuple[str, ...] = ()
    reordered: bool = False


def _grid_selection(info: NodeInfo, case: SelectionCase) -> GridSelection:
    assert info.shape is not None
    assert info.dtype_info is not None
    compound = info.dtype_info.hdf5_class == "compound" and not info.dtype_info.is_complex
    spec = SliceSpec.default(info.shape, compound=compound)
    if case.dims is not None:
        index = tuple(0 for _ in info.shape)
        spec = SliceSpec(info.shape, case.dims[0], case.dims[1], index)
    for dim, value in case.sliders:
        spec = spec.with_index(dim, value)
    return GridSelection(spec, case.rows, case.cols, case.fields, case.leaves, case.reordered)


def _slicer_read(handle: LocalH5File, info: NodeInfo, selection: GridSelection) -> Any:
    """What the grid shows for ``selection``: core's read of the same box, in the grid's
    orientation, with the selected leaves taken out as the snippet's ``cols``."""
    spec = selection.spec
    items: list[int | slice] = []
    for d in range(len(spec.shape)):
        if d == spec.row_dim:
            items.append(slice(*selection.rows))
        elif d == spec.col_dim:
            assert selection.cols is not None
            items.append(slice(*selection.cols))
        else:
            items.append(spec.index[d])
    fields = selection.fields
    if fields is not None:  # GridSelection.fields is in file order
        assert info.dtype_info is not None
        fields = tuple(m.name for m in info.dtype_info.fields if m.name in fields)
    request = ReadRequest(info.path, selection=tuple(items) if items else None, fields=fields)
    slicer = Slicer(MemoryBudget(512 * MiB))
    try:
        with slicer.read(handle, request) as result:
            array = np.array(result.array, copy=True)
    finally:
        slicer.close()
    if spec.transposed:
        array = array.T
    if array.ndim == 0 and array.dtype.kind == "O":
        return array[()]  # h5py gives a scalar's object itself
    if not selection.leaves:
        return array
    columns: dict[str, Any] = {}
    for leaf in selection.leaves:
        value = array
        for name in leaf.split("."):
            value = value[name]
        columns[leaf] = value
    return columns


def _same(got: Any, want: Any) -> str | None:
    """``None`` when the snippet's values equal the reference, else what differs. Raw bytes
    (``V`` types) compare by their bytes: a NUMPY-tagged opaque datetime read raw holds the
    bytes core reads as ``datetime64``."""
    if isinstance(want, dict):
        if not isinstance(got, dict) or got.keys() != want.keys():
            return f"keys {sorted(got) if isinstance(got, dict) else type(got)}"
        for key in want:
            problem = _same(got[key], want[key])
            if problem is not None:
                return f"{key}: {problem}"
        return None
    a, b = np.asarray(got), np.asarray(want)
    if a.shape != b.shape:
        return f"shape {a.shape} != {b.shape}"
    if a.dtype.names is not None or b.dtype.names is not None:
        if a.dtype.names != b.dtype.names:
            return f"members {a.dtype.names} != {b.dtype.names}"
        for name in a.dtype.names or ():
            problem = _same(a[name], b[name])
            if problem is not None:
                return f"{name}: {problem}"
        return None
    if a.dtype.kind == "O" or b.dtype.kind == "O":
        for x, y in zip(a.reshape(-1), b.reshape(-1), strict=True):
            if isinstance(x, np.ndarray) or isinstance(y, np.ndarray):
                problem = _same(x, y)
                if problem is not None:
                    return problem
            elif x != y and not (x != x and y != y):  # noqa: PLR0124 - NaN equals NaN here
                return f"element {x!r} != {y!r}"
        return None
    if "V" in (a.dtype.kind, b.dtype.kind):
        same_bytes = a.dtype.itemsize == b.dtype.itemsize and a.tobytes() == b.tobytes()
        return None if same_bytes else "raw bytes differ"
    if a.dtype != b.dtype:
        return f"dtype {a.dtype.str} != {b.dtype.str}"
    return None if a.tobytes() == b.tobytes() else "values differ"


def _run_selection_snippets(
    tmp_path: Path, snippets: list[list[str]]
) -> dict[str, tuple[str, bytes | None]]:
    """Run ``snippets`` in one interpreter whose working directory is an empty folder; returns
    each one's ``(variable, pickled value)``. Every snippet must run, none may need
    ``import hdf5plugin`` without importing it, and nothing may be written to the folder."""
    work = tmp_path / "runner"
    work.mkdir()
    (work / "snippets.json").write_text(json.dumps(snippets), encoding="utf-8")
    (work / "run.py").write_text(_SELECTION_RUNNER, encoding="utf-8")
    empty = tmp_path / "empty cwd"
    empty.mkdir()
    env = {k: v for k, v in os.environ.items() if k not in ("HDF5_PLUGIN_PATH", "PYTHONPATH")}
    out = work / "results.pkl"
    proc = subprocess.run(
        [sys.executable, "-I", str(work / "run.py"), str(work / "snippets.json"), str(out)],
        cwd=empty,
        env=env,
        capture_output=True,
        text=True,
        timeout=240,
        check=False,
    )
    assert proc.returncode == 0, f"exit {proc.returncode}\n{proc.stdout[-3000:]}\n{proc.stderr}"
    summary: dict[str, Any] = json.loads(proc.stdout.strip().splitlines()[-1])
    assert summary["ran"] == len(snippets)
    assert summary["failures"] == [], "\n".join(f"{n}: {e}" for n, e in summary["failures"])
    assert summary["plugin_before"] == []
    assert list(empty.iterdir()) == []
    with out.open("rb") as stream:
        results: dict[str, tuple[str, bytes | None]] = pickle.load(stream)  # noqa: S301
    return results


def _tagged_opaque_3d(path: Path) -> np.ndarray[Any, Any]:
    """A (3, 4, 5) tagged OPAQUE dataset ``/op`` (only the low-level form reads it) holding
    distinct 4-byte values; returns them."""
    values = np.arange(60, dtype="<u4").reshape(3, 4, 5).view("V4")
    with h5py.File(path, "w") as f:
        tid = h5py.h5t.create(h5py.h5t.OPAQUE, 4)
        tid.set_tag(b"tinyh5:test")
        space = h5py.h5s.create_simple((3, 4, 5))
        dsid = h5py.h5d.create(f.id, b"op", tid, space)
        dsid.write(h5py.h5s.ALL, h5py.h5s.ALL, np.ascontiguousarray(values), mtype=tid)
    return values


def _big_endian_vlen_file(path: Path) -> None:
    """Big-endian vlen numbers as a compound member of a 2-D dataset (``/rec``) and as a
    scalar (``/one``): the snippets must swap what h5py 3.16 leaves unswapped."""
    member = h5py.vlen_dtype(np.dtype(">i4"))
    rec_type = np.dtype([("id", "<i4"), ("seq", member)])
    values = np.empty((3, 2), dtype=rec_type)
    for r in range(3):
        for c in range(2):
            values[r, c] = (10 * r + c, np.array([r, c, 258, -(2**31)], dtype=">i4"))
    with h5py.File(path, "w") as f:
        f.create_dataset("rec", data=values)
        one = f.create_dataset("one", shape=(), dtype=member)
        one[()] = np.array([1, 2, 65536], dtype=">i4")


def _x87_compound_file(path: Path) -> None:
    """``/c``: a (4, 3) compound {a: int32, x: x87 80-bit float}, a type NumPy cannot hold
    (but on x86_64 Linux), so only the low-level form reads it (whole records; the snippet then
    takes ``x`` out)."""
    x87 = h5py.h5t.IEEE_F64LE.copy()
    x87.set_size(16)
    x87.set_precision(80)
    x87.set_fields(79, 64, 15, 0, 64)
    x87.set_ebias(16383)
    x87.set_norm(h5py.h5t.NORM_NONE)

    def x87_bytes(value: float) -> bytes:  # finite, > 0
        mantissa, exponent = math.frexp(value)
        return (int(mantissa * 2.0**64) | ((exponent - 1 + 16383) << 64)).to_bytes(16, "little")

    record = h5py.h5t.create(h5py.h5t.COMPOUND, 20)
    record.insert(b"a", 0, h5py.h5t.STD_I32LE)
    record.insert(b"x", 4, x87)
    raw = b"".join(
        (10 * r + c).to_bytes(4, "little") + x87_bytes(1 + r + c / 4)
        for r in range(4)
        for c in range(3)
    )
    values = np.frombuffer(raw, dtype="V20").reshape(4, 3).copy()
    with h5py.File(path, "w") as f:
        dsid = h5py.h5d.create(f.id, b"c", record, h5py.h5s.create_simple((4, 3)))
        dsid.write(h5py.h5s.ALL, h5py.h5s.ALL, values, mtype=record)


def _selection_cases(fixtures: FixtureStore, tmp_path: Path) -> list[SelectionCase]:
    zoo = fixtures.path("zoo", "zoo.h5")
    table = fixtures.path("big_table", "big_table.h5")
    sparse = fixtures.path("huge_sparse", "huge_sparse.h5")
    contig = fixtures.path("huge_contig", "huge_contig.h5")
    opaque = tmp_path / "data" / "opaque 3d.h5"
    opaque.parent.mkdir()
    _tagged_opaque_3d(opaque)
    big_endian = tmp_path / "data" / "big endian vlen.h5"
    _big_endian_vlen_file(big_endian)
    x87 = tmp_path / "data" / "x87 compound.h5"
    _x87_compound_file(x87)
    wide = tuple(f"f{i:04d}" for i in range(1200, 1212))
    return [
        # the ten forms of UX7
        SelectionCase("contig_200g tail", contig, "/contig_200g",
                      (26_843_545_500, 26_843_545_600)),
        SelectionCase("sparse corner", sparse, "/sparse", (1_000_000, 1_000_040),
                      (131_360, 131_372)),
        SelectionCase("temperature slider", zoo, "/netcdf/temperature", (0, 24), (0, 10),
                      dims=(0, 1), sliders=((2, 5),)),
        SelectionCase("temperature transposed", zoo, "/netcdf/temperature", (0, 20), (0, 24),
                      dims=(2, 0), sliders=((1, 3),)),
        SelectionCase("five_d", zoo, "/shapes/five_d", (1, 5), (0, 7), dims=(2, 4),
                      sliders=((0, 1), (1, 2), (3, 3))),
        SelectionCase("six_d transposed", zoo, "/shapes/six_d", (0, 4), (0, 3), dims=(5, 1),
                      sliders=((0, 1), (2, 2), (3, 1), (4, 0))),
        SelectionCase("big_table fields", table, "/table", (100_000, 100_050),
                      fields=("id", "value", "kind")),
        SelectionCase("big_table all fields", table, "/table", (0, 10)),
        SelectionCase("compound_wide 12 fields", zoo, "/dtypes/compound_wide", (10, 50),
                      fields=wide),
        SelectionCase("nested leaves", zoo, "/dtypes/compound_nested", (0, 4),
                      fields=("id", "pos"), leaves=("id", "pos.x", "pos.err.sx")),
        # the three low-level hyperslab forms of UX8, and one N-D transposed with a slider (on
        # x86_64 Linux h5py maps x87 to np.longdouble: the x87 cases slice there)
        SelectionCase("float80 hyperslab", zoo, "/dtypes/float80_raw", (1, 3)),
        SelectionCase("opaque hyperslab", zoo, "/dtypes/opaque_tagged", (1, 3)),
        SelectionCase("time hyperslab", zoo, "/dtypes/time_unix_d64", (1, 3)),
        SelectionCase("opaque 3-D transposed", opaque, "/op", (1, 5), (0, 3), dims=(2, 0),
                      sliders=((1, 2),)),
        SelectionCase("x87 compound member", x87, "/c", (1, 4), fields=("x",), sliders=((1, 2),)),
        SelectionCase("x87 compound whole hyperslab", x87, "/c", (0, 4), sliders=((1, 1),)),
        # compound N-D, every field, more than FIELDS_WRAP_AT names, edges
        SelectionCase("compound_2d", zoo, "/shapes/compound_2d", (0, 5), fields=("a", "b"),
                      sliders=((1, 2),)),
        SelectionCase("compound_2d every field named", zoo, "/shapes/compound_2d", (995, 1000),
                      fields=("c", "a", "b"), sliders=((1, 3),)),
        SelectionCase("compound_wide 210 fields", zoo, "/dtypes/compound_wide", (0, 100),
                      fields=tuple(f"f{i:04d}" for i in range(210)), reordered=True),
        SelectionCase("big-endian vlen", zoo, "/dtypes/be_vlen_i4", (0, 4)),
        SelectionCase("big-endian vlen member", big_endian, "/rec", (0, 3),
                      fields=("seq",), sliders=((1, 1),)),
        SelectionCase("big-endian vlen scalar", big_endian, "/one", (0, 1)),
        SelectionCase("zero rows", zoo, "/shapes/zero_2d", (0, 0), (0, 5)),
        SelectionCase("zero columns of 3-D", zoo, "/shapes/zero_3d", (0, 0), (0, 3)),
        SelectionCase("zero compound", zoo, "/shapes/zero_compound", (0, 0), fields=("b",)),
        SelectionCase("clamped past the end", zoo, "/dtypes/int32", (3, 10**12)),
        SelectionCase("soft link", zoo, "/links/soft", (1, 4)),
        SelectionCase("scalar compound field", zoo, "/shapes/scalar_compound", (0, 1),
                      fields=("value",)),
    ]  # fmt: skip


def test_selection_snippets_read_what_the_grid_shows(
    fixtures: FixtureStore, tmp_path: Path
) -> None:
    """[UX7][UX8] Each selection snippet runs from an empty working directory and reads exactly
    what core reads for that selection, in the grid's orientation."""
    cases = _selection_cases(fixtures, tmp_path)
    snippets: list[list[str]] = []
    expected: dict[str, Any] = {}
    budget = MemoryBudget(512 * MiB)
    for case in cases:
        with LocalH5File(case.file, budget) as handle:
            info = inspect_node(handle, case.path)
            selection = _grid_selection(info, case)
            snippets.append([case.name, snippet_for(str(case.file), info, selection=selection)])
            want = _slicer_read(handle, info, selection)
            if case.path in ("/rec",):  # big-endian vlen elements: compare the numbers
                want = {"seq": want["seq"]}
            expected[case.name] = want
    assert budget.used() == 0
    results = _run_selection_snippets(tmp_path, snippets)
    assert set(results) == {case.name for case in cases}
    for case in cases:
        var, blob = results[case.name]
        assert blob is not None, case.name
        got = pickle.loads(blob)  # noqa: S301 - our own subprocess's output
        if case.path == "/rec":
            got = {"seq": got["seq"]}
        if case.leaves:
            assert var == "cols", case.name
        elif "scalar" in case.name:
            assert var == "value", case.name
        else:
            sliced = X87_NUMPY is not None and case.name.startswith(("float80", "x87"))
            low_level = "hyperslab" in case.name and not sliced
            assert var == ("buf" if low_level else "data"), case.name
        problem = _same(got, expected[case.name])
        assert problem is None, f"{case.name}: {problem}\n{dict(snippets)[case.name]}"


def test_every_zoo_dataset_selection_snippet_runs_and_matches(
    zoo_path: Path, tmp_path: Path
) -> None:
    """Every zoo dataset (and every link reaching one), opened as the grid opens it with a
    small selection away from the origin (slider indices 1 where the axis allows), gives a
    snippet that runs and reads what core reads; references are compared by running only
    (h5py's reference objects do not pickle)."""
    budget = MemoryBudget(512 * MiB)
    snippets: list[list[str]] = []
    expected: dict[str, Any] = {}
    with LocalH5File(zoo_path, budget) as handle:
        for info in _infos(zoo_path):
            if info.object_kind is not NodeKind.DATASET or info.shape is None:
                continue
            dtype = info.dtype_info
            assert dtype is not None
            compound = dtype.hdf5_class == "compound" and not dtype.is_complex
            spec = SliceSpec.default(info.shape, compound=compound)
            for dim in spec.sliders:
                spec = spec.with_index(dim, 1)
            if spec.row_dim < 0:
                rows, cols = (0, 1), None
            else:
                n = spec.shape[spec.row_dim]
                rows = (min(1, n), min(n, 6))
                cols = None
                if spec.col_dim is not None:
                    cols = (0, min(spec.shape[spec.col_dim], 5))
            selection = GridSelection(spec, rows, cols, None, (), False)
            snippet = snippet_for(str(zoo_path), info, selection=selection)
            snippets.append([info.path, snippet])
            if info.shape == () or dtype.unsupported_reason or info.unavailable_filters:
                continue
            if dtype.hdf5_class == "compound" and "print(dset.shape)" in snippet:
                continue  # TIME/OPAQUE members: metadata only, as without a selection
            expected[info.path] = (_slicer_read(handle, info, selection), dtype.has_refs)
    assert len(snippets) > 100
    results = _run_selection_snippets(tmp_path, snippets)
    compared = 0
    for path, (want, has_refs) in expected.items():
        var, blob = results[path]
        if has_refs:
            assert blob is None or var == "data"
            continue
        assert blob is not None, path
        problem = _same(pickle.loads(blob), want)  # noqa: S301
        assert problem is None, f"{path}: {problem}\n{dict(snippets)[path]}"
        compared += 1
    assert compared > 90


def _selection_body(
    info: NodeInfo,
    rows: tuple[int, int],
    cols: tuple[int, int] | None = None,
    *,
    fields: tuple[str, ...] | None = None,
    leaves: tuple[str, ...] = (),
    reordered: bool = False,
    spec: SliceSpec | None = None,
) -> list[str]:
    assert info.shape is not None
    assert info.dtype_info is not None
    compound = info.dtype_info.hdf5_class == "compound" and not info.dtype_info.is_complex
    spec = spec or SliceSpec.default(info.shape, compound=compound)
    selection = GridSelection(spec, rows, cols, fields, leaves, reordered)
    snippet = snippet_for(FILE, info, selection=selection)
    _compiles(snippet)
    return _body(snippet)


def test_golden_selection_forms(zoo: dict[str, NodeInfo]) -> None:
    assert _selection_body(zoo["/dtypes/int32"], (1, 4)) == [
        'dset = f["/dtypes/int32"]  # int32 · 5',
        "data = dset[1:4]",
    ]
    temperature = zoo["/netcdf/temperature"]
    spec = SliceSpec((24, 10, 20), 2, 0, (0, 3, 0))
    assert _selection_body(temperature, (0, 20), (0, 24), spec=spec)[1:] == [
        "data = dset[0:24, 3, 0:20].T  # rows: axis 2, columns: axis 0"
    ]
    five_d = SliceSpec((3, 4, 5, 6, 7), 2, 4, (1, 2, 0, 3, 0))
    assert _selection_body(zoo["/shapes/five_d"], (1, 5), (0, 7), spec=five_d)[1:] == [
        "data = dset[1, 2, 1:5, 3, 0:7]"
    ]
    compound_2d = SliceSpec((1000, 4), 0, None, (0, 2))
    assert _selection_body(zoo["/shapes/compound_2d"], (0, 5), fields=("a", "b"), spec=compound_2d)[
        1:
    ] == ['data = dset.fields(["a", "b"])[0:5, 2]']
    nested = _selection_body(
        zoo["/dtypes/compound_nested"], (0, 4), fields=("id", "pos"), leaves=("pos.err.sx",)
    )
    assert nested[1:] == [
        'data = dset.fields(["id", "pos"])[0:4]',
        'cols = {"pos.err.sx": data["pos"]["err"]["sx"]}',
    ]
    huge = zoo["/dtypes/int32"]
    big = replace(huge, shape=(10**10,))
    assert _selection_body(big, (9_999_999_000, 10**10))[1:] == [
        "data = dset[9_999_999_000:10_000_000_000]"
    ]


def test_every_field_selected_reads_without_fields(zoo: dict[str, NodeInfo]) -> None:
    info = zoo["/dtypes/compound_nested"]
    for fields in (None, ("id", "pos", "vals", "note"), ("note", "vals", "pos", "id")):
        assert _selection_body(info, (0, 2), fields=fields)[1:] == ["data = dset[0:2]"]
    assert _selection_body(info, (0, 2), fields=("nope",))[1:] == ["data = dset[0:2]"]
    assert _selection_body(info, (0, 2), fields=("note", "id"))[1:] == [
        'data = dset.fields(["id", "note"])[0:2]'  # file order
    ]


def test_more_than_200_names_wrap_8_per_line(zoo: dict[str, NodeInfo]) -> None:
    info = zoo["/dtypes/compound_wide"]
    names = tuple(f"f{i:04d}" for i in range(FIELDS_WRAP_AT))
    body = _selection_body(info, (0, 3), fields=names)
    assert len(body) == 2
    assert body[1].startswith('data = dset.fields(["f0000", "f0001", ')
    names = tuple(f"f{i:04d}" for i in range(FIELDS_WRAP_AT + 1))
    body = _selection_body(info, (0, 3), fields=names)
    assert body[1] == "names = ["
    listed = body[2 : body.index("]")]
    assert len(listed) == 26  # ceil(201 / 8)
    assert all(line.startswith("    ") and line.endswith(",") for line in listed)
    assert [len(line.split(", ")) for line in listed] == [8] * 25 + [1]
    first = ", ".join(f'"f{i:04d}"' for i in range(8))
    assert listed[0] == f"    {first},"
    assert body[-1] == "data = dset.fields(names)[0:3]"


def test_size_comment_above_16_mib(zoo: dict[str, NodeInfo]) -> None:
    assert 16 * MiB == SELECTION_SIZE_NOTE
    column = replace(
        zoo["/dtypes/int32"], shape=(26_843_545_600,), dtype_info=describe_dtype(np.dtype("<f8"))
    )
    limit_rows = SELECTION_SIZE_NOTE // 8
    assert _selection_body(column, (0, limit_rows))[1:] == [f"data = dset[0:{limit_rows:_}]"]
    assert _selection_body(column, (0, limit_rows + 1))[1:] == [
        "# 2,097,153 rows: 16.0 MB in memory",
        "data = dset[0:2_097_153]",
    ]
    assert _selection_body(column, (0, 26_843_545_600))[1] == (
        "# 26,843,545,600 rows: 200 GB in memory"
    )
    grid = replace(column, shape=(10**10, 10**6))
    assert _selection_body(grid, (0, 10**10), (0, 10**6))[1] == (
        "# 10,000,000,000 × 1,000,000 cells: 71.1 PB in memory"
    )
    strings = replace(zoo["/dtypes/vlen_utf8"], shape=(3_000_000,))
    assert _selection_body(strings, (0, 3_000_000))[1] == (
        "# 3,000,000 rows: at least 22.9 MB in memory"  # 8-byte pointers; the strings on top
    )
    wide = zoo["/dtypes/compound_wide"]
    many = replace(wide, shape=(10**6,))
    assert _selection_body(many, (0, 10**6), fields=("f0000",))[1:] == [
        'data = dset.fields(["f0000"])[0:1_000_000]'  # 4 MB: one float32 member only
    ]
    raw = replace(zoo["/dtypes/opaque_tagged"], shape=(2 * MiB,))
    body = _selection_body(raw, (0, 2 * MiB))
    assert body[1] == "# 2,097,152 rows: 32.0 MB in memory"
    assert body[2] == "fspace = dset.id.get_space()"  # the selection's size, not refused


def test_reordered_comment(zoo: dict[str, NodeInfo]) -> None:
    body = _selection_body(zoo["/shapes/compound_2d"], (0, 5), fields=("b",), reordered=True)
    assert body[1:] == [
        "# columns are reordered or hidden in TinyH5; this reads them in file order",
        'data = dset.fields(["b"])[0:5, 0]',
    ]
    plain = _selection_body(zoo["/dtypes/int32"], (0, 5), reordered=False)
    assert not any("reordered" in line for line in plain)


def test_low_level_selection_forms(zoo: dict[str, NodeInfo]) -> None:
    x87 = _unmappable_x87(zoo["/dtypes/float80_raw"])
    snippet = snippet_for(
        FILE,
        x87,
        selection=GridSelection(SliceSpec((6,), 0, None, (0,)), (1, 3), None, None, (), False),
    )
    assert _imports(snippet) == ["import h5py", "import numpy"]
    assert _body(snippet)[1:] == [
        "fspace = dset.id.get_space()",
        "fspace.select_hyperslab((1,), (2,))",
        "mspace = h5py.h5s.create_simple((2,))",
        'buf = numpy.empty((2,), numpy.dtype("<f8"))',
        (
            "dset.id.read(mspace, fspace, buf, mtype=h5py.h5t.py_create(buf.dtype))"
            "  # 80-bit long double shown as float64"
        ),
    ]
    raw_3d = replace(zoo["/dtypes/opaque_tagged"], shape=(3, 4, 5))
    spec = SliceSpec((3, 4, 5), 2, 0, (0, 2, 0))
    assert _selection_body(raw_3d, (1, 5), (0, 3), spec=spec)[1:] == [
        "fspace = dset.id.get_space()",
        "fspace.select_hyperslab((0, 2, 1), (3, 1, 4))",
        "mspace = h5py.h5s.create_simple((3, 4))",
        'buf = numpy.empty((3, 4), "V16")',
        "dset.id.read(mspace, fspace, buf, mtype=dset.id.get_type())  # raw bytes",
        "data = buf.T  # rows: axis 2, columns: axis 0",
    ]
    # the whole-dataset limit applies without a selection only
    big = replace(x87, shape=(2 * MiB,))
    assert _body(snippet_for(FILE, big))[-1].startswith("print(dset.shape)")
    body = _selection_body(big, (5, 10))
    assert body[1:3] == ["fspace = dset.id.get_space()", "fspace.select_hyperslab((5,), (5,))"]


def test_big_endian_vlen_snippets_swap_back(zoo: dict[str, NodeInfo]) -> None:
    """Wave 1-0 open issue: h5py 3.16 reads ``be_vlen_i4``'s elements unswapped, so every
    snippet that slices it swaps them back (with and without a selection)."""
    repair = [
        "for v in data.flat:  # h5py 3.16 returns big-endian variable-length numbers unswapped",
        "    if v.dtype.isnative:",
        "        v.byteswap(inplace=True)",
    ]
    info = zoo["/dtypes/be_vlen_i4"]
    assert _body(snippet_for(FILE, info))[1:] == ["data = dset[0:4]", *repair]
    assert _selection_body(info, (1, 3))[1:] == ["data = dset[1:3]", *repair]
    assert _body(snippet_for(FILE, replace(info, shape=())))[1:] == [
        "value = dset[()]",
        "if value.dtype.isnative:  # " + repair[0].split("# ", 1)[1],
        "    value.byteswap(inplace=True)",
    ]
    native = zoo["/dtypes/vlen_int32"]
    assert not any("byteswap" in line for line in _body(snippet_for(FILE, native)))


def test_selection_is_ignored_where_it_does_not_apply(zoo: dict[str, NodeInfo]) -> None:
    selection = GridSelection(SliceSpec((5,), 0, None, (0,)), (1, 2), None, None, (), False)
    for path in ("/groups", "/types/enum_t", "/links/soft_broken"):
        assert snippet_for(FILE, zoo[path], selection=selection) == snippet_for(FILE, zoo[path])
    attr = snippet_for(FILE, zoo["/dtypes/int32"], attr="units", selection=selection)
    assert attr == snippet_for(FILE, zoo["/dtypes/int32"], attr="units")
    null = zoo["/shapes/null_f4"]
    assert snippet_for(FILE, null, selection=selection) == snippet_for(FILE, null)
    other_shape = GridSelection(SliceSpec((5, 5), 0, 1, (0, 0)), (1, 2), (0, 1), None, (), False)
    int32 = zoo["/dtypes/int32"]
    assert snippet_for(FILE, int32, selection=other_shape) == snippet_for(FILE, int32)
    scalar = zoo["/shapes/scalar_f8"]
    scalar_selection = GridSelection(SliceSpec((), -1, None, ()), (0, 1), None, None, (), False)
    assert _body(snippet_for(FILE, scalar, selection=scalar_selection))[-1] == "value = dset[()]"
