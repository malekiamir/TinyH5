"""Milestone 5b gate 1 (f): R4, R14 and R17 on ``core/tables.py``, ``core/adapters.py`` and
``core/linkwalk.py`` (contract 2.5, rules 63-64, 68; section 9 gate duties).

Three layers, each adversarial in its own way:

* **Static, on the real sources.** The three modules break no rule of ``tests/architecture.py``;
  each forbidden construct of 2.5, planted *inside the real functions* (``read_table``,
  ``inspect_table``, ``walk_step``, ``decode_p0_literal``, ...) or at the end of the real module,
  is found on the planted line by the right rule; and a stricter scan of the three files (no
  dynamic import, ``eval``/``exec``/``compile``, ``sys.modules``, non-constant ``getattr``,
  ``ctypes``, ``multiprocessing``, unpickler names; in the two non-readers no ``h5d``/``h5o``,
  no high-level h5py, no dunder read) holds. That scan exists because the checker cannot see
  those spellings (``sys.modules["pickle"].loads(raw)``, ``dset[()]`` ...): the real modules
  must not contain them.
* **Runtime R4.** ``sys.monitoring`` CALL events see every H5Dread entry point reachable from
  Python (``h5d.DatasetID.read``, ``read_direct_chunk``, ``h5py._selector.Reader.read``) and
  attribute each call to its *innermost* ``tinyh5/`` frame. The suite's read guard
  (``tests/guard.py``) patches only the high-level h5py methods; until gate 1 it also allowed a
  read whenever ``slicer.py`` was anywhere on the stack, and ``tables.py`` only ever runs under
  ``Slicer.info``/``read`` (the gate made a nearer non-reader frame a violation,
  ``tests/test_guard.py``). Every value read while every pandas target is planned and read must
  be the Slicer's own, and a whole-file walk of every ci fixture (attribute values included)
  reads no dataset value at all.
* **Runtime R14 and R17.** Importing ``adapters`` loads nothing but the standard library,
  NumPy and pure core modules (fresh interpreter); everything ``plan_table`` and
  ``label_paths`` receive is plain (no h5py object, no ``DtypeInfo``); and armed canary pickles
  (a protocol-0 GLOBAL+REDUCE of ``os.makedirs`` in every pickled attribute, a binary one in
  the object blocks) never fire while planning, reading, walking and decoding a copy of
  ``pandas_store.h5``, nor is any unpickler, ``marshal`` or ``numpy.load`` called, nor any
  ``eval``/``exec``/``compile``/dynamic import from the three modules.
"""

from __future__ import annotations

import _pickle
import ast
import builtins
import dataclasses
import importlib
import json
import marshal
import os
import pickle
import shutil
import subprocess
import sys
import types
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any, Final

import h5py
import numpy as np
import pytest
from h5py import _selector, h5d

import tinyh5
from tests import guard
from tests.architecture import (
    NON_READER_RELPATHS,
    PURE_MODULES,
    PURE_RELPATHS,
    Violation,
    check_source,
)
from tests.conftest import FixtureStore
from tinyh5.core import adapters
from tinyh5.core import linkwalk as lw
from tinyh5.core import tables as tables_module
from tinyh5.core.adapters import (
    LiteralRefused,
    decode_p0_literal,
    p0_names,
    table_kind,
    table_target,
)
from tinyh5.core.budget import MemoryBudget
from tinyh5.core.errors import TableRefusedError, TinyH5Error
from tinyh5.core.filehandle import LocalH5File, open_file
from tinyh5.core.nodeinfo import list_attrs
from tinyh5.core.slicer import ReadRequest, Slicer
from tinyh5.core.util import MiB

REPO_ROOT = Path(__file__).resolve().parents[2]
TABLES = "tinyh5/core/tables.py"
ADAPTERS = "tinyh5/core/adapters.py"
LINKWALK = "tinyh5/core/linkwalk.py"
SLICER = "tinyh5/core/slicer.py"
THREE = (TABLES, ADAPTERS, LINKWALK)
PKG_DIR = os.path.dirname(os.path.abspath(tinyh5.__file__)) + os.sep
THREE_FILES = frozenset(os.path.join(PKG_DIR, *rel.split("/")[1:]) for rel in THREE)


def _source(relpath: str) -> str:
    return (REPO_ROOT / relpath).read_text(encoding="utf-8")


# =============================================================================================
# static: the real sources
# =============================================================================================
@pytest.mark.parametrize("relpath", THREE)
def test_the_real_modules_break_no_architecture_rule(relpath: str) -> None:
    assert check_source(relpath, _source(relpath)) == []


def test_the_three_modules_are_under_the_5b_rules() -> None:
    assert {TABLES, LINKWALK} <= NON_READER_RELPATHS
    assert ADAPTERS in PURE_RELPATHS
    assert "tinyh5.core.adapters" in PURE_MODULES
    assert TABLES not in PURE_RELPATHS
    assert LINKWALK not in PURE_RELPATHS


def _function(tree: ast.Module, name: str) -> ast.FunctionDef:
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"no function {name!r}")


def _plant(relpath: str, where: str | None, snippet: str) -> tuple[str, range]:
    """The real source with ``snippet`` planted at the start of function ``where``'s body
    (after its docstring) or, for None, appended to the module; and the planted lines."""
    source = _source(relpath)
    lines = source.splitlines()
    planted = snippet.splitlines()
    if where is None:
        start = len(lines) + 3  # after two blank lines
        new = [*lines, "", "", *planted]
    else:
        fn = _function(ast.parse(source), where)
        body = fn.body
        first = (
            body[1]
            if (
                len(body) > 1
                and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)
            )
            else body[0]
        )
        start = first.lineno
        indent = " " * first.col_offset
        new = [*lines[: start - 1], *(indent + p for p in planted), *lines[start - 1 :]]
    return "\n".join(new) + "\n", range(start, start + len(planted))


def _new_violations(relpath: str, source: str, planted: range) -> list[Violation]:
    found = check_source(relpath, source)
    outside = [v for v in found if v.line not in planted]
    assert outside == [], outside  # nothing else moved or broke
    return found


#: Value reads refused in the two non-readers (2.5 R4: ``[...]``, ``read_direct``, ``.read(``,
#: ``astype``, and the general rule's ``fields``/``asstr``/``.id.read``/``h5d.DatasetID.read``).
R4_READS = (
    "values = dset[...]",
    "first = handle_group['x'][...]",
    "dset.read_direct(out)",
    "dset.id.read(mspace, fspace, buf)",
    "from h5py import h5d\nh5d.DatasetID.read(dsid, mspace, fspace, buf)",
    "import h5py\nh5py.h5d.DatasetID.read(dsid, mspace, fspace, buf)",
    "conv = dset.astype('f8')",
    "text = dset.asstr()[0]",
    "cols = dset.fields(['a'])[0]",
    "getattr(dset, 'read_direct')(out)",
    "from h5py import h5o\nobj = h5o.open(gid, b'x')\nobj.read(mspace, fspace, buf)",
)
NON_READER_PLACES = (
    (TABLES, "read_table"),
    (TABLES, "inspect_table"),
    (TABLES, "_read_labels"),
    (TABLES, None),
    (LINKWALK, "walk_step"),
    (LINKWALK, "link"),  # _Step.link: the per-link hot path
    (LINKWALK, "_fixed_text"),  # where attribute values are read
    (LINKWALK, None),
)


@pytest.mark.parametrize(("relpath", "where"), NON_READER_PLACES)
@pytest.mark.parametrize("snippet", R4_READS)
def test_r4_a_value_read_planted_in_a_real_non_reader_is_found(
    relpath: str, where: str | None, snippet: str
) -> None:
    source, planted = _plant(relpath, where, snippet)
    found = _new_violations(relpath, source, planted)
    assert "R4" in {v.rule for v in found}, (snippet, found)
    assert all(v.rule == "R4" for v in found), found


#: Imports a pure module may not make (R14), each also refused under ``TYPE_CHECKING``.
R14_IMPORTS = (
    "import h5py",
    "from h5py import h5t",
    "import hdf5plugin",
    "from tinyh5.core.dtypes import DtypeInfo",
    "from tinyh5.core import nodeinfo",
    "from . import tables",
    "from tinyh5.core.linkwalk import LinkEvent",
    "from tinyh5.core.slicer import ReadRequest",
    "from tinyh5.core.filehandle import FileHandle",
    "import mmap",
    "import numpy as np\nm = np.memmap(path)",
    (
        "from typing import TYPE_CHECKING\n"
        "if TYPE_CHECKING:\n    from tinyh5.core.dtypes import DtypeInfo"
    ),
    "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    import h5py",
)


@pytest.mark.parametrize("where", ["decode_p0_literal", "plan_table", "_decode", None])
@pytest.mark.parametrize("snippet", R14_IMPORTS)
def test_r14_an_impure_import_planted_in_the_real_adapters_is_found(
    where: str | None, snippet: str
) -> None:
    source, planted = _plant(ADAPTERS, where, snippet)
    found = _new_violations(ADAPTERS, source, planted)
    assert "R14" in {v.rule for v in found}, (snippet, found)


def test_r4_a_dataset_read_planted_in_the_real_adapters_is_found() -> None:
    """``adapters`` is under ``core/``: R4's core rule refuses a ``.read`` of an unknown
    receiver there too (besides R14 refusing the import that would give it one)."""
    source, planted = _plant(ADAPTERS, "plan_table", "dsid.read(mspace, fspace, buf)")
    assert [v.rule for v in _new_violations(ADAPTERS, source, planted)] == ["R4"]


#: R17 constructs (rule 63): the unpickling modules in any form, pickle outside the worker,
#: the loaders, ``allow_pickle`` other than the constant False.
R17_CONSTRUCTS = (
    "import pandas as pd",
    "from pandas import read_hdf",
    "from tables import File",
    "import tables as tb",
    "import pickle",
    "from pickle import loads",
    "import _pickle",
    "import pickletools",
    "from copyreg import dispatch_table",
    "import shelve",
    "import marshal",
    "import dill",
    "import joblib",
    "import importlib\nm = importlib.import_module('pandas')",
    "m = __import__('pickle')",
    "import pickle\nvalue = pickle.loads(raw)",
    "import pickle\nloader = getattr(pickle, 'loads')",
    "import numpy as np\nvalue = np.load(f, allow_pickle=True)",
    "import numpy as np\nvalue = np.load(f, allow_pickle=flag)",
    "def lazy():\n    import pandas\n    return pandas",
)


@pytest.mark.parametrize(
    ("relpath", "where"),
    [
        (TABLES, "inspect_table"),
        (ADAPTERS, "decode_p0_literal"),
        (ADAPTERS, None),
        (LINKWALK, "walk_step"),
    ],
)
@pytest.mark.parametrize("snippet", R17_CONSTRUCTS)
def test_r17_an_unpickling_construct_planted_in_a_real_module_is_found(
    relpath: str, where: str | None, snippet: str
) -> None:
    source, planted = _plant(relpath, where, snippet)
    found = _new_violations(relpath, source, planted)
    assert "R17" in {v.rule for v in found}, (snippet, found)


# -- the stricter scan: what the checker cannot see must not be in these three files -----------
#: Modules that unpickle, run code from text, load code or call C directly (R17's spirit for a
#: module that decodes a user's pickles, and R4's for the non-readers).
STRICT_MODULES = frozenset(
    {
        "pickle", "_pickle", "pickletools", "copyreg", "shelve", "marshal", "dill", "joblib",
        "cloudpickle", "pandas", "tables", "multiprocessing", "xmlrpc", "importlib", "ctypes",
        "cffi", "code", "codeop", "runpy", "zipimport",
    }
)  # fmt: skip
STRICT_NAMES = frozenset(
    {"eval", "exec", "compile", "__import__", "globals", "vars", "__builtins__", "breakpoint"}
)
STRICT_ATTRS = frozenset(
    {
        "loads", "load", "Unpickler", "find_class", "ForkingPickler", "attrgetter",
        "methodcaller", "__reduce__", "__reduce_ex__", "__setstate__", "import_module",
    }
)  # fmt: skip
#: In the non-readers: the h5py modules a dataset value can be read through without the Slicer
#: (``h5d``/``h5o`` open DatasetIDs, high-level ``Dataset`` objects read on ``[...]``, ``[()]``,
#: ``[:]``, iteration and ``__array__``), and the dunders those reads hide behind.
NON_READER_H5PY = frozenset({"h5d", "h5o", "_selector", "_hl", "File", "Dataset", "Group"})
NON_READER_ATTRS = frozenset({"__getitem__", "__array__", "__iter__", "File", "Dataset"})


def strict_findings(relpath: str, source: str) -> list[tuple[int, str]]:
    tree = ast.parse(source)
    non_reader = relpath in (TABLES, LINKWALK)
    out: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                if top in STRICT_MODULES:
                    out.append((node.lineno, f"import {alias.name}"))
                if non_reader and top == "h5py":
                    rest = alias.name.split(".")[1:2]
                    if not rest or rest[0] in NON_READER_H5PY:
                        out.append((node.lineno, f"import {alias.name} in a non-reader"))
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            top = node.module.split(".")[0]
            if top in STRICT_MODULES:
                out.append((node.lineno, f"from {node.module} import"))
            if non_reader and top == "h5py":
                parts = node.module.split(".")[1:]
                names = {a.name for a in node.names}
                if (parts and parts[0] in NON_READER_H5PY) or (names & NON_READER_H5PY):
                    out.append((node.lineno, f"from {node.module} import {sorted(names)}"))
        elif isinstance(node, ast.Name) and node.id in STRICT_NAMES:
            out.append((node.lineno, f"name {node.id}"))
        elif isinstance(node, ast.Attribute):
            if node.attr in STRICT_ATTRS:
                out.append((node.lineno, f"attribute .{node.attr}"))
            if (
                node.attr == "modules"
                and isinstance(node.value, ast.Name)
                and node.value.id == "sys"
            ):
                out.append((node.lineno, "sys.modules"))
            if non_reader and node.attr in NON_READER_ATTRS:
                out.append((node.lineno, f"attribute .{node.attr} in a non-reader"))
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in {"getattr", "setattr", "delattr", "hasattr"}
            and not (len(node.args) >= 2 and isinstance(node.args[1], ast.Constant))
        ):
            out.append((node.lineno, f"{node.func.id} with a computed name"))
    return sorted(set(out))


@pytest.mark.parametrize("relpath", THREE)
def test_the_real_modules_hold_nothing_the_checker_cannot_see(relpath: str) -> None:
    assert strict_findings(relpath, _source(relpath)) == []


#: Spellings that unpickle, run text or read values and that ``tests/architecture.py`` does not
#: report (probed at the gate): the stricter scan must find each in the real modules.
EVASIONS = (
    (ADAPTERS, "import sys\nvalue = sys.modules['pickle'].loads(raw)"),
    (
        ADAPTERS,
        "from multiprocessing.reduction import ForkingPickler\nv = ForkingPickler.loads(raw)",
    ),
    (ADAPTERS, "import importlib\nm = importlib.import_module(name)"),
    (ADAPTERS, "m = __import__(name)"),
    (ADAPTERS, "value = eval(text)"),
    (ADAPTERS, "import operator\nv = operator.attrgetter('loads')(mod)(raw)"),
    (ADAPTERS, "v = getattr(mod, name)(raw)"),
    (ADAPTERS, "import ctypes\nlib = ctypes.CDLL(None)"),
    (TABLES, "import h5py\nvalues = h5py.File(path)['d'][()]"),
    (TABLES, "from h5py import h5d\ndsid = h5d.open(fid, b'/x')"),
    (TABLES, "values = dset.__getitem__(())"),
    (TABLES, "values = dset.__array__()"),
    (TABLES, "rows = dset.__iter__()"),
    (TABLES, "getattr(dsid, 're' + 'ad')(a, b, c)"),
    (LINKWALK, "from h5py import h5o\nobj = h5o.open(gid, b'x')"),
    (LINKWALK, "import h5py\nds = h5py.Dataset(oid)"),
    (LINKWALK, "import ctypes\nh5 = ctypes.CDLL('libhdf5.dylib')"),
)


@pytest.mark.parametrize(("relpath", "snippet"), EVASIONS)
def test_the_stricter_scan_finds_what_the_checker_misses(relpath: str, snippet: str) -> None:
    source, planted = _plant(relpath, None, snippet)
    lines = {line for line, _ in strict_findings(relpath, source)}
    assert lines & set(planted), snippet


# =============================================================================================
# runtime monitor
# =============================================================================================
@dataclasses.dataclass(frozen=True)
class Call:
    what: str
    owner: str | None  #: innermost tinyh5/ frame (relative path), None outside the package
    chain: tuple[str, ...]  #: tinyh5/ frames, innermost first ("core/slicer.py:read")


def _rel(filename: str) -> str | None:
    if filename.startswith(PKG_DIR):
        return "tinyh5/" + filename[len(PKG_DIR) :].replace(os.sep, "/")
    return None


#: Every H5Dread entry point reachable from Python code (by id: the objects live as long as h5py).
_READS: Final[Mapping[int, str]] = {
    id(h5d.DatasetID.read): "h5d.DatasetID.read",
    id(h5d.DatasetID.read_direct_chunk): "h5d.DatasetID.read_direct_chunk",
    id(_selector.Reader.read): "_selector.Reader.read",
}
#: The same entry points as bound builtin methods.
_READ_SELF: Final = frozenset(
    {
        (h5d.DatasetID, "read"),
        (h5d.DatasetID, "read_direct_chunk"),
        (_selector.Reader, "read"),
    }
)


class Monitor:
    """``sys.monitoring`` CALL events (any thread) while active: dataset value reads with their
    innermost ``tinyh5/`` frame, unpickler and loader calls from anywhere, and ``eval``/
    ``exec``/``compile``/dynamic imports called from the three modules."""

    def __init__(self) -> None:
        import copyreg
        from multiprocessing.reduction import ForkingPickler

        loaders: list[tuple[object, str]] = [
            (pickle.loads, "pickle.loads"),
            (pickle.load, "pickle.load"),
            (vars(pickle)["_loads"], "pickle._loads"),
            (vars(pickle)["_load"], "pickle._load"),
            (pickle.Unpickler, "pickle.Unpickler"),
            (pickle._Unpickler, "pickle._Unpickler"),
            (_pickle.Unpickler.load, "_pickle.Unpickler.load"),
            (pickle._Unpickler.load, "pickle._Unpickler.load"),
            (_pickle.loads, "_pickle.loads"),
            (_pickle.load, "_pickle.load"),
            (marshal.loads, "marshal.loads"),
            (marshal.load, "marshal.load"),
            (vars(copyreg)["_reconstructor"], "copyreg._reconstructor"),
            (ForkingPickler.loads, "ForkingPickler.loads"),
            (np.load, "numpy.load"),
            (np.lib.format.read_array, "numpy.lib.format.read_array"),
        ]
        self.loaders: dict[int, str] = {}
        for obj, name in loaders:  # aliases (ForkingPickler.loads is pickle.loads): first name
            self.loaders.setdefault(id(obj), name)
        self._keep = loaders  # the ids stay valid while the objects live
        dynamic: list[tuple[object, str]] = [
            (builtins.eval, "eval"),
            (builtins.exec, "exec"),
            (builtins.compile, "compile"),
            (builtins.__import__, "__import__"),
            (importlib.import_module, "importlib.import_module"),
        ]
        self.dynamic = {id(o): n for o, n in dynamic}
        self._keep_dynamic = dynamic
        self.reads: list[Call] = []
        self.unpickles: list[Call] = []
        self.dynamic_calls: list[Call] = []
        self._tool: int | None = None

    @staticmethod
    def _chain() -> tuple[str, ...]:
        frame: types.FrameType | None = sys._getframe(2)
        out: list[str] = []
        while frame is not None and len(out) < 8:
            rel = _rel(frame.f_code.co_filename)
            if rel is not None:
                out.append(f"{rel[len('tinyh5/') :]}:{frame.f_code.co_name}")
            frame = frame.f_back
        return tuple(out)

    def _call(self, what: str) -> Call:
        chain = self._chain()
        owner = "tinyh5/" + chain[0].split(":")[0] if chain else None
        return Call(what, owner, chain)

    def _on_call(self, code: types.CodeType, _offset: int, fn: object, _arg0: object) -> object:
        key = id(fn)
        func = getattr(fn, "__func__", None) if type(fn) is types.MethodType else None
        what = _READS.get(key) or (_READS.get(id(func)) if func is not None else None)
        if what is None and type(fn) is types.BuiltinMethodType:
            owner = getattr(fn, "__self__", None)
            if (type(owner), getattr(fn, "__name__", "")) in _READ_SELF:
                what = f"{type(owner).__name__}.{fn.__name__}"
        if what is not None:
            self.reads.append(self._call(what))
            return None
        loader = self.loaders.get(key) or (self.loaders.get(id(func)) if func is not None else None)
        if loader is not None:
            # the import system unmarshals .pyc files (a lazy import under a tinyh5 frame)
            if not code.co_filename.startswith("<frozen importlib"):
                self.unpickles.append(self._call(loader))
            return None
        dyn = self.dynamic.get(key)
        if dyn is not None and code.co_filename in THREE_FILES:
            self.dynamic_calls.append(self._call(dyn))
        return None

    def __enter__(self) -> Monitor:
        mon = sys.monitoring
        for tool in (3, 4):
            if mon.get_tool(tool) is None:
                mon.use_tool_id(tool, "m5b-gate1-f")
                self._tool = tool
                break
        else:
            raise AssertionError("no free sys.monitoring tool id (3 or 4)")
        mon.register_callback(tool, mon.events.CALL, self._on_call)
        mon.set_events(tool, mon.events.CALL)
        return self

    def __exit__(self, *_exc: object) -> None:
        mon = sys.monitoring
        tool = self._tool
        if tool is None:
            return
        mon.set_events(tool, 0)
        mon.register_callback(tool, mon.events.CALL, None)
        mon.free_tool_id(tool)
        self._tool = None

    def foreign_reads(self) -> list[Call]:
        """Reads whose innermost tinyh5/ frame is a tinyh5 module other than the Slicer."""
        return [c for c in self.reads if c.owner is not None and c.owner != SLICER]


# -- fixtures --------------------------------------------------------------------------------
@pytest.fixture
def budget() -> MemoryBudget:
    return MemoryBudget(512 * MiB)


@pytest.fixture(scope="module")
def pandas_groups(fixtures: FixtureStore) -> dict[str, str]:
    groups: dict[str, str] = fixtures.info("pandas_store")["pandas_groups"]
    assert len(groups) == 13
    return groups


@pytest.fixture
def store(fixtures: FixtureStore, budget: MemoryBudget) -> Iterator[LocalH5File]:
    handle = open_file(fixtures.path("pandas_store", "pandas_store.h5"), budget)
    try:
        yield handle
    finally:
        handle.close()


def _read_every_target(
    slicer: Slicer, handle: LocalH5File, groups: Mapping[str, str]
) -> tuple[int, int, list[str]]:
    """Plan and read every pandas target of ``groups`` through the Slicer's four entry points
    (whole, a row slice, one column); returns (targets read, rows read, refused groups)."""
    targets = rows = 0
    refused: list[str] = []
    for group, ptype in sorted(groups.items()):  # every group is planned: read or refused
        assert table_kind(ptype) is not None, (group, ptype)
        for part in ("table", "index"):
            target = table_target(group, part)
            try:
                info = slicer.info(handle, target)
            except TableRefusedError:
                refused.append(group)
                break
            except TinyH5Error:
                if part == "index":
                    continue
                raise
            targets += 1
            n = info.shape[0] if info.shape else 0
            with slicer.read(handle, ReadRequest(target)) as res:
                rows += len(res.array)
            with slicer.read(handle, ReadRequest(target, selection=slice(n // 3, n // 3 + 7))):
                pass
            dtype = info.dtype_info.numpy if info.dtype_info is not None else None
            names = dtype.names if dtype is not None else None
            if names:
                with slicer.read(handle, ReadRequest(target, fields=(names[-1],))):
                    pass
            slicer.vlen_estimate(handle, target)
            slicer.fill_runs(handle, target, axis=0, index=(0,) * max(1, len(info.shape or ())))
    return targets, rows, refused


# =============================================================================================
# runtime R4
# =============================================================================================
def test_r4_every_value_read_of_every_pandas_target_is_the_slicers(
    store: LocalH5File,
    budget: MemoryBudget,
    pandas_groups: dict[str, str],
    record_property: Callable[[str, object], None],
) -> None:
    slicer = Slicer(budget)
    with Monitor() as mon:
        targets, rows, refused = _read_every_target(slicer, store, pandas_groups)
    record_property("targets", targets)
    record_property("rows", rows)
    record_property("h5dread_calls", len(mon.reads))
    assert refused == []
    assert targets >= 13, targets
    assert rows > 0
    assert mon.reads, "nothing was read: the monitor saw no H5Dread entry point"
    assert mon.foreign_reads() == []
    assert all(c.owner == SLICER for c in mon.reads), {c.owner for c in mon.reads}
    # the plans' label reads and the table reads went through core/tables.py into the Slicer
    via_tables = [c for c in mon.reads if any(f.startswith("core/tables.py:") for f in c.chain)]
    assert {
        f.split(":")[1] for c in via_tables for f in c.chain if f.startswith("core/tables.py:")
    } >= {
        "read_table",
        "_read_labels",
    }
    assert mon.unpickles == []
    assert mon.dynamic_calls == []


CI_FIXTURES = (
    "bad",
    "big_table",
    "huge_contig",
    "huge_sparse",
    "pandas_store",
    "wide_group",
    "zoo",
)


def _ci_files(fixtures: FixtureStore) -> list[Path]:
    """Every ci fixture file that may be an HDF5 file (the walk skips those that do not open)."""
    out: list[Path] = []
    for name in CI_FIXTURES:
        files = fixtures.entry(name).get("files", [])
        out.extend(
            fixtures.path(name, f)
            for f in files
            if f.endswith((".h5", ".mat", ".hdf", ".nc", ".bin"))
        )
    return out


def test_r4_a_whole_file_walk_reads_no_dataset_value(
    fixtures: FixtureStore, budget: MemoryBudget, record_property: Callable[[str, object], None]
) -> None:
    """``linkwalk`` in attribute-values mode over every ci fixture file that opens: the walk
    met links and attributes, and no H5Dread entry point was called at all (not even through
    the Slicer: the walk has none), no guarded h5py read either."""
    walked = links = attrs = 0
    before = guard.read_counts()
    for path in _ci_files(fixtures):
        handle = LocalH5File(path, budget)
        try:
            handle.open()
        except TinyH5Error:
            continue
        try:
            with Monitor() as mon:
                state = lw.start_walk(handle, "/", attrs="values")
                seen: list[int] = [0, 0]

                def on_link(_event: lw.LinkEvent, seen: list[int] = seen) -> None:
                    seen[0] += 1

                def on_attr(_event: lw.AttrEvent, seen: list[int] = seen) -> None:
                    seen[1] += 1

                while lw.walk_step(
                    handle,
                    state,
                    on_link=on_link,
                    on_attr=on_attr,
                    check=lambda: None,
                    should_yield=lambda _walked, _skip: False,
                ):
                    pass
            assert mon.reads == [], (path.name, mon.reads[:3])
            assert mon.unpickles == [], path.name
            assert mon.dynamic_calls == [], path.name
            walked += 1
            links += seen[0]
            attrs += seen[1]
        finally:
            handle.close()
    record_property("files_walked", walked)
    record_property("links", links)
    record_property("attributes", attrs)
    assert walked >= 10, walked
    assert links > 25_000
    assert attrs > 1_000
    assert guard.read_counts() == before


_PLANT_SOURCE = '''
def planted_read_table(slicer, handle, plan, part, request):
    """A value read planted in core/tables.py (the code object carries its file name)."""
    if HOW == "low":
        fid = h5f.open(PATH, h5f.ACC_RDONLY)
        try:
            dsid = h5d.open(fid, b"/x")
            try:
                buf = numpy.empty(dsid.shape, dtype=dsid.dtype)
                dsid.read(h5s.ALL, h5s.ALL, buf)
            finally:
                dsid.close()
        finally:
            fid.close()
    else:
        with h5py.File(PATH, "r") as f:
            f["/x"][()]
    return REAL(slicer, handle, plan, part, request)
'''


@pytest.mark.parametrize("how", ["low", "high"])
def test_r4_the_monitor_sees_a_read_planted_in_tables_py(
    store: LocalH5File,
    budget: MemoryBudget,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    how: str,
) -> None:
    """Positive control. A read made by code of ``core/tables.py`` while the Slicer is on the
    stack is attributed to ``tables.py``. (The suite's guard now refuses the high-level
    variant with ``ReadPathViolation``; see the module notes.)"""
    from h5py import h5f, h5s

    small = tmp_path / "small.h5"
    with h5py.File(small, "w") as f:
        f["x"] = np.arange(10.0)
    namespace: dict[str, Any] = {
        "HOW": how,
        "PATH": os.fsencode(small),
        "REAL": tables_module.read_table,
        "numpy": np,
        "h5py": h5py,
        "h5d": h5d,
        "h5f": h5f,
        "h5s": h5s,
    }
    exec(compile(_PLANT_SOURCE, tables_module.__file__, "exec"), namespace)  # noqa: S102
    monkeypatch.setattr(tables_module, "read_table", namespace["planted_read_table"])
    slicer = Slicer(budget)
    raised = False
    with Monitor() as mon:
        try:
            with slicer.read(store, ReadRequest(table_target("/fixed"), selection=slice(0, 3))):
                pass
        except guard.ReadPathViolation:
            raised = True
    planted = [c for c in mon.foreign_reads() if c.owner == TABLES]
    assert planted or raised, mon.reads
    if planted:
        assert planted[0].chain[0] == "core/tables.py:planted_read_table"
        assert any(f.startswith("core/slicer.py:") for f in planted[0].chain[1:])


_PLANT_UNPICKLER = '''
def planted_decode(raw):
    """An unpickler planted in core/adapters.py (the code object carries its file name)."""
    data = bytes(raw)
    if data.startswith(b"(l"):  # only the fixture's plain lists: harmless to unpickle here
        pickle.loads(data)
    eval("1")
    return REAL(raw)
'''


def test_r17_the_monitor_sees_an_unpickler_planted_in_adapters_py(
    store: LocalH5File, budget: MemoryBudget, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Positive control: ``pickle.loads`` and ``eval`` called by code of ``core/adapters.py``
    while the Slicer plans ``/table`` are seen, with the adapters as their owner."""
    namespace: dict[str, Any] = {"REAL": adapters.decode_p0_literal, "pickle": pickle}
    exec(compile(_PLANT_UNPICKLER, adapters.__file__, "exec"), namespace)  # noqa: S102
    monkeypatch.setattr(adapters, "decode_p0_literal", namespace["planted_decode"])
    with Monitor() as mon:
        Slicer(budget).info(store, table_target("/table"))
    assert mon.unpickles, "the planted pickle.loads was not seen"
    assert {c.owner for c in mon.unpickles} == {ADAPTERS}
    assert {c.what for c in mon.unpickles} <= {"pickle.loads", "_pickle.loads"}
    assert mon.dynamic_calls
    assert {(c.what, c.owner) for c in mon.dynamic_calls} == {("eval", ADAPTERS)}


# =============================================================================================
# runtime R14
# =============================================================================================
def test_r14_importing_the_adapters_adds_only_the_standard_library_and_pure_core() -> None:
    code = (
        "import json, sys\n"
        "import tinyh5.core\n"
        "before = set(sys.modules)\n"
        "import tinyh5.core.adapters\n"
        "print(json.dumps(sorted(set(sys.modules) - before)))\n"
    )
    env = {**os.environ, "MallocLargeCache": "0"}
    proc = subprocess.run(
        [sys.executable, "-I", "-c", code],
        capture_output=True,
        text=True,
        timeout=120,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    added: list[str] = json.loads(proc.stdout.strip().splitlines()[-1])
    assert "tinyh5.core.adapters" in added
    allowed_core = {"tinyh5.core.adapters", "tinyh5.core.util", "tinyh5.core.errors"}
    allowed_core |= {f"tinyh5.core.{m.rsplit('.', 1)[-1]}" for m in PURE_MODULES}
    bad = [
        m
        for m in added
        if not (
            m.split(".")[0] in sys.stdlib_module_names
            or m == "numpy"
            or m.startswith("numpy.")
            or m in allowed_core
        )
    ]
    assert bad == []


_FOREIGN_PREFIXES = (
    "h5py",
    "hdf5plugin",
    "tinyh5.core.dtypes",
    "tinyh5.core.nodeinfo",
    "tinyh5.core.filehandle",
    "tinyh5.core.slicer",
    "tinyh5.core.tables",
    "tinyh5.core.linkwalk",
    "tinyh5.core.blockcache",
    "tinyh5.core.budget",
)
_PLAIN = (str, bytes, int, float, bool, type(None), np.generic, np.dtype)


def _impure(obj: object, where: str, seen: set[int], out: list[str]) -> None:
    t = type(obj)
    if (t.__module__ or "").startswith(_FOREIGN_PREFIXES):
        out.append(f"{where}: {t.__module__}.{t.__qualname__}")
        return
    if isinstance(obj, _PLAIN):
        return
    if id(obj) in seen:
        return
    seen.add(id(obj))
    if isinstance(obj, np.ndarray):
        if obj.dtype == object:
            for i, item in enumerate(obj.flat):
                _impure(item, f"{where}[{i}]", seen, out)
        return
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            _impure(k, f"{where}.key", seen, out)
            _impure(v, f"{where}[{k!r}]", seen, out)
    elif isinstance(obj, (list, tuple, set, frozenset)):
        for i, item in enumerate(obj):
            _impure(item, f"{where}[{i}]", seen, out)
    elif dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        for f in dataclasses.fields(obj):
            _impure(getattr(obj, f.name), f"{where}.{f.name}", seen, out)
    elif isinstance(obj, LiteralRefused):
        return
    else:
        out.append(f"{where}: unexpected {t.__module__}.{t.__qualname__}")


def test_r14_the_planner_receives_plain_values_only(
    store: LocalH5File,
    budget: MemoryBudget,
    pandas_groups: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """What ``core/tables.py`` hands the pure planner (``label_paths``, ``plan_table``) for every
    pandas key: plain values (``ChildMeta``/``ChildType``, text, numbers, NumPy dtypes), never an
    h5py object or a ``DtypeInfo`` (2.5 R14 / critic M5)."""
    calls: list[str] = []
    impure: list[str] = []

    def spy(name: str, real: Callable[..., Any]) -> Callable[..., Any]:
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            calls.append(name)
            _impure((args, kwargs), name, set(), impure)
            result = real(*args, **kwargs)
            _impure(result, f"{name}->", set(), impure)
            return result

        return wrapper

    monkeypatch.setattr(tables_module, "plan_table", spy("plan_table", adapters.plan_table))
    monkeypatch.setattr(tables_module, "label_paths", spy("label_paths", adapters.label_paths))
    _read_every_target(Slicer(budget), store, pandas_groups)
    assert calls.count("plan_table") >= 13
    assert calls.count("label_paths") >= 13
    assert impure == []


# =============================================================================================
# runtime R17: armed canary pickles
# =============================================================================================
class _MakeDirs:
    """Pickles as a call of ``os.makedirs(path)`` (the canary of a binary pickle)."""

    def __init__(self, path: str) -> None:
        self.path = path

    def __reduce__(self) -> tuple[Any, tuple[str]]:
        return (os.makedirs, (self.path,))


def _p0_canary(path: Path) -> bytes:
    """A protocol-0 GLOBAL + REDUCE pickle that calls ``os.makedirs(path)`` when unpickled."""
    text = str(path)
    assert text.isascii()
    assert "\n" not in text
    # as pickle's protocol 0 writes a V string: a backslash (every separator of a Windows path)
    # is escaped, else "\U" of "C:\Users" would read as the start of a \UXXXXXXXX escape
    escaped = text.replace("\\", "\\u005c")
    return b"cos\nmakedirs\n(V" + escaped.encode("raw_unicode_escape") + b"\ntR."


def _canary_file(src: Path, dst: Path, fired: Path, attrs: list[str]) -> list[bytes]:
    """Copy ``src`` to ``dst`` with each pickled attribute (all, or only the ones already refused
    as GLOBALs) and the two object blocks of ``/fixed`` replaced by canaries."""
    shutil.copyfile(src, dst)
    payloads: list[bytes] = []
    with h5py.File(dst, "r+") as f:
        for i, key in enumerate(attrs):
            path, name = key.split("@")
            obj = f[path]
            payload = _p0_canary(fired / f"attr{i}")
            obj.attrs.create(name, np.bytes_(payload))
            payloads.append(payload)
        for j, block in enumerate(("/fixed/block4_values", "/fixed/block5_values")):
            dset = f[block]
            assert h5py.check_vlen_dtype(dset.dtype) == np.dtype(np.uint8)
            raw = pickle.dumps(_MakeDirs(str(fired / f"block{j}")), protocol=2)
            dset[0] = np.frombuffer(raw, dtype=np.uint8)
            payloads.append(raw)
    return payloads


@pytest.mark.parametrize("all_pickles", [False, True], ids=["refused-only", "every-pickle"])
def test_r17_armed_canary_pickles_never_fire(  # noqa: PLR0917  (fixtures)
    fixtures: FixtureStore,
    budget: MemoryBudget,
    pandas_groups: dict[str, str],
    tmp_path: Path,
    record_property: Callable[[str, object], None],
    all_pickles: bool,
) -> None:
    fired = tmp_path / "fired"
    fired.mkdir()
    # the canaries are live: unpickling one runs its call
    probe = tmp_path / "probe"
    pickle.loads(_p0_canary(probe))  # noqa: S301 (the test's own payload)
    assert probe.is_dir()
    probe.rmdir()
    pickle.loads(pickle.dumps(_MakeDirs(str(probe)), protocol=2))  # noqa: S301
    assert probe.is_dir()

    pickled: dict[str, dict[str, Any]] = fixtures.info("pandas_store")["protocol0_attributes"]
    assert len(pickled) == 45
    keys = sorted(k for k, v in pickled.items() if all_pickles or not v["literal"])
    assert len(keys) == (45 if all_pickles else 3)
    path = tmp_path / "canary_store.h5"
    payloads = _canary_file(fixtures.path("pandas_store", "pandas_store.h5"), path, fired, keys)

    handle = open_file(path, budget)
    try:
        slicer = Slicer(budget)
        texts: dict[str, str | None] = {}
        with Monitor() as mon:
            for raw in payloads[: len(keys)]:
                with pytest.raises(LiteralRefused):
                    decode_p0_literal(raw)
                assert p0_names(raw) is None
            targets, _rows, refused = _read_every_target(slicer, handle, pandas_groups)
            for group in pandas_groups:  # the groups' own NodeInfo and attribute listings
                slicer.info(handle, group)
                list_attrs(handle, group)
            for block in ("/fixed/block4_values", "/fixed/block5_values"):
                slicer.info(handle, block)
                with slicer.read(handle, ReadRequest(block)) as res:
                    assert len(res.array) == 1
            state = lw.start_walk(handle, "/", attrs="values")

            def on_attr(event: lw.AttrEvent) -> None:
                if event.text is not None and event.text.startswith("cos\nmakedirs"):
                    texts[lw.event_path(state, event.link) + "@" + event.name] = event.text

            while lw.walk_step(
                handle,
                state,
                on_link=lambda _e: None,
                on_attr=on_attr,
                check=lambda: None,
                should_yield=lambda _w, _s: False,
            ):
                pass
    finally:
        handle.close()

    assert list(fired.iterdir()) == []  # no canary ran
    assert mon.unpickles == []
    assert mon.dynamic_calls == []
    assert mon.foreign_reads() == []
    # the search sees the pickles as the text they are (fixed-length, under ATTR_VALUE_MAX)
    assert len(texts) == len(keys)
    record_property("targets_read", targets)
    record_property("refused", ",".join(refused))
    if not all_pickles:
        assert refused == []  # the three GLOBALs were refused already: every key still plans
        assert targets >= 13
