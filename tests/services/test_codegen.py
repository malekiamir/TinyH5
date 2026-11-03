"""``services.codegen.snippet_for``: golden snippets per kind and per read form, literals
(non-UTF-8 names as bytes, underscores, escapes), ``import hdf5plugin`` exactly when a filter
is not built in, ``open_kwargs`` written out, and the arbiter: every dataset and named
datatype of zoo.h5, sample.h5 and big_table.h5, their links, and up to 200 groups, run in one
subprocess whose working directory is an empty temporary folder, with zero failures."""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import textwrap
from collections import deque
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest

from tests.conftest import FixtureStore
from tinyh5.core.budget import MemoryBudget
from tinyh5.core.dtypes import DtypeInfo, describe_dtype
from tinyh5.core.filehandle import LocalH5File
from tinyh5.core.filters import FilterInfo
from tinyh5.core.nodeinfo import NodeInfo, NodeKind, child_links, inspect_node
from tinyh5.core.util import MiB
from tinyh5.services.codegen import BUILTIN_FILTERS, LOW_LEVEL_MAX_BYTES, snippet_for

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
    assert _body(snippet_for(FILE, zoo["/shapes/zero_2d"]))[-1] == "data = dset[...]"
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
    snippet = snippet_for(FILE, zoo["/dtypes/float80_raw"])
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
    big = replace(zoo["/dtypes/float80_raw"], shape=(2 * MiB,))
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
    assert "dset[" not in "\n".join(_body(snippet_for(FILE, zoo["/dtypes/float80_raw"])))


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
