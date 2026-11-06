"""Architecture rules: the static checker (``tests/architecture.py``) on synthetic sources, the
real ``tinyh5/`` tree, and a run-time check (in a subprocess) that ``tinyh5.core`` loads no Qt.
Also the project settings these rules rely on: pinned dependencies and a test timeout that fails
one test, not the whole session.
"""

from __future__ import annotations

import ast
import dataclasses
import importlib.util
import json
import os
import subprocess
import sys
import textwrap
import tomllib
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import pytest

from tests.architecture import (
    QT_FREE_SERVICES,
    QT_MODULES,
    Violation,
    check_source,
    check_tree,
    iter_package_files,
    module_name,
    normalize_relpath,
    unpinned_requirements,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

CORE = "tinyh5/core/nodeinfo.py"
CORE_INIT = "tinyh5/core/__init__.py"
CORE_NESTED = "tinyh5/core/sub/deep.py"
SLICER = "tinyh5/core/slicer.py"
SERVICES = "tinyh5/services/scheduler.py"
UI = "tinyh5/ui/models.py"
TOP = "tinyh5/__main__.py"


def found(relpath: str, source: str) -> list[Violation]:
    return check_source(relpath, textwrap.dedent(source))


def rules(relpath: str, source: str) -> list[str]:
    return [v.rule for v in found(relpath, source)]


# -- Violation, paths and module names ------------------------------------------------------


def test_violation_is_frozen_and_reads_as_path_line() -> None:
    v = Violation("tinyh5/ui/x.py", 3, "R1", "h5py may be imported only under tinyh5/core/")
    assert str(v) == "tinyh5/ui/x.py:3: [R1] h5py may be imported only under tinyh5/core/"
    with pytest.raises(dataclasses.FrozenInstanceError):
        v.line = 4  # type: ignore[misc]
    assert v == Violation("tinyh5/ui/x.py", 3, "R1", v.message)
    assert len({v, Violation(v.path, v.line, v.rule, v.message)}) == 1


@pytest.mark.parametrize(
    ("relpath", "expected"),
    [
        ("tinyh5/__init__.py", "tinyh5"),
        ("tinyh5/__main__.py", "tinyh5.__main__"),
        ("tinyh5/core/__init__.py", "tinyh5.core"),
        ("tinyh5/core/util.py", "tinyh5.core.util"),
        ("tinyh5\\core\\slicer.py", "tinyh5.core.slicer"),
        ("./tinyh5/ui/models.py", "tinyh5.ui.models"),
        ("tinyh5/services/io/thread.py", "tinyh5.services.io.thread"),
        ("tests/test_x.py", None),
        ("scripts/make_fixtures.py", None),
        ("tinyh5x/core.py", None),
        ("tinyh5/core/notes.txt", None),
        ("tinyh5/my-module.py", None),
        ("tinyh5", None),
        ("", None),
    ],
)
def test_module_name(relpath: str, expected: str | None) -> None:
    assert module_name(relpath) == expected


def test_normalize_relpath() -> None:
    assert normalize_relpath("tinyh5\\core\\util.py") == "tinyh5/core/util.py"
    assert normalize_relpath("./tinyh5/ui/x.py") == "tinyh5/ui/x.py"
    assert normalize_relpath("tinyh5/core/util.py") == "tinyh5/core/util.py"


@pytest.mark.parametrize(
    "relpath", ["tests/test_reads.py", "scripts/fixturegen/zoo.py", "tinyh5x/a.py", "setup.py"]
)
def test_files_outside_the_package_are_not_checked(relpath: str) -> None:
    source = "import h5py\nimport PySide6\ndset.read_direct(a)\ndsid.read(m, f, b)\n"
    assert check_source(relpath, source) == []


def test_files_with_unimportable_names_are_still_checked() -> None:
    assert rules("tinyh5/core/my-tool.py", "import PySide6\n") == ["R2"]
    assert rules("tinyh5/ui/two words.py", "import h5py\n") == ["R1"]
    assert rules("tinyh5/core/my-tool.py", "from ..ui import models\n") == ["R3"]


def test_deeply_nested_source_is_reported_not_crashing() -> None:
    source = "x = " + "(" * 300 + "1" + ")" * 300 + "\n"
    violations = check_source(CORE, source)
    assert [v.rule for v in violations] in ([], ["parse"])


def test_windows_paths_are_normalised() -> None:
    (v,) = found("tinyh5\\ui\\view.py", "import h5py\n")
    assert (v.path, v.line, v.rule) == ("tinyh5/ui/view.py", 1, "R1")
    assert found("tinyh5\\core\\slicer.py", "dset.read_direct(a)\n") == []
    assert rules("tinyh5\\core\\util.py", "dset.read_direct(a)\n") == ["R4"]


@pytest.mark.parametrize("source", ["def f(:\n    pass\n", "x = (\n", "x = 1\n\0\n"])
def test_unparseable_source_is_reported(source: str) -> None:
    (v,) = check_source(CORE, source)
    assert v.rule == "parse"
    assert v.path == CORE
    assert v.line >= 1
    assert v.message.startswith("cannot parse")


def test_line_numbers_point_at_the_offending_statement() -> None:
    source = """\
        '''Docstring mentioning h5py and read_direct is fine.'''
        # import h5py  (a comment is fine too)
        import os

        def f(dset):
            return dset.read_direct(out)

        import hdf5plugin
    """
    assert [(v.line, v.rule) for v in found(UI, source)] == [(6, "R4"), (8, "R1")]


def test_one_violation_per_statement_and_rule() -> None:
    assert rules(UI, "from h5py import File, Group, h5d, h5t\n") == ["R1"]
    assert rules(UI, "import h5py, hdf5plugin\n") == ["R1", "R1"]  # two modules, two messages


def test_results_are_sorted_by_line() -> None:
    source = "dsid.read(a, b, c)\nimport h5py\nfrom PySide6 import QtCore\nx.read_direct(a)\n"
    lines = [v.line for v in found(CORE, source)]
    assert lines == sorted(lines)
    assert lines == [1, 3, 4]


# -- R1: h5py and hdf5plugin only under tinyh5/core/ ----------------------------------------

H5_IMPORTS = [
    "import h5py",
    "import h5py as h",
    "import h5py.h5d",
    "import h5py.h5d as low",
    "import numpy, h5py",
    "from h5py import File",
    "from h5py import h5d as D",
    "from h5py.h5d import DatasetID as DI",
    "from h5py._hl.dataset import Dataset",
    "import hdf5plugin",
    "import hdf5plugin as plugins",
    "from hdf5plugin import Zstd",
    "import importlib\nimportlib.import_module('h5py')",
    "import importlib as il\nil.import_module('hdf5plugin')",
    "from importlib import import_module\nimport_module('h5py.h5t')",
    "__import__('h5py')",
    "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    import h5py",
    "def lazy():\n    import h5py\n    return h5py",
    "try:\n    import hdf5plugin\nexcept ImportError:\n    hdf5plugin = None",
]


@pytest.mark.parametrize("relpath", [UI, SERVICES, TOP, "tinyh5/__init__.py", "tinyh5/app.py"])
@pytest.mark.parametrize("source", H5_IMPORTS)
def test_r1_h5py_outside_core_is_refused(relpath: str, source: str) -> None:
    violations = [v for v in found(relpath, source) if v.rule == "R1"]
    assert len(violations) == 1, violations
    assert "may be imported only under tinyh5/core/" in violations[0].message


@pytest.mark.parametrize("relpath", [CORE, CORE_INIT, CORE_NESTED, SLICER])
@pytest.mark.parametrize("source", H5_IMPORTS)
def test_r1_h5py_inside_core_is_allowed(relpath: str, source: str) -> None:
    assert "R1" not in rules(relpath, source)


@pytest.mark.parametrize(
    "source",
    [
        "import h5pyx",
        "import numpy as h5py",
        "from mypackage import h5py",
        "from tinyh5.core import h5py_helpers",
        "from .core import h5py_helpers",
        "name = 'h5py'",
        "import importlib\nimportlib.import_module(name)",
        "import importlib\nimportlib.import_module('numpy')",
    ],
)
def test_r1_clean_sources_outside_core(source: str) -> None:
    assert rules(UI, source) == []


def test_r1_message_shows_the_statement() -> None:
    (v,) = found(UI, "import h5py as h\n")
    assert v.message == "h5py may be imported only under tinyh5/core/: `import h5py as h`"


# -- R2: no Qt under tinyh5/core/ -------------------------------------------------------------

QT_IMPORTS = [
    "import PySide6",
    "import PySide6.QtCore",
    "from PySide6.QtCore import QObject",
    "from PySide6 import QtWidgets as W",
    "import shiboken6",
    "import PyQt5.QtWidgets as w",
    "from PyQt6 import QtGui",
    "import qtpy",
    "from qtpy.QtCore import Signal",
    "import pyqtgraph as pg",
    "from pyqtgraph.Qt import QtCore",
    "import PySide2",
    "import importlib\nimportlib.import_module('PySide6.QtCore')",
    "__import__('pyqtgraph')",
    "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    from PySide6.QtCore import QObject",
]


@pytest.mark.parametrize("relpath", [CORE, CORE_INIT, CORE_NESTED, SLICER])
@pytest.mark.parametrize("source", QT_IMPORTS)
def test_r2_qt_in_core_is_refused(relpath: str, source: str) -> None:
    violations = found(relpath, source)
    assert [v.rule for v in violations] == ["R2"], violations
    assert "Qt module" in violations[0].message


@pytest.mark.parametrize("relpath", [UI, SERVICES, TOP])
@pytest.mark.parametrize("source", QT_IMPORTS)
def test_r2_qt_outside_core_is_allowed(relpath: str, source: str) -> None:
    assert rules(relpath, source) == []


@pytest.mark.parametrize(
    "source",
    ["import pyside6", "from mypkg import PySide6", "import qtawesome_free_name", "x = 'PySide6'"],
)
def test_r2_clean_core_sources(source: str) -> None:
    assert rules(CORE, source) == []


def test_qt_module_list_covers_the_documented_bindings() -> None:
    required = {"PySide6", "shiboken6", "PyQt5", "PyQt6", "qtpy", "pyqtgraph"}
    assert required <= QT_MODULES


# -- R3: layering ---------------------------------------------------------------------------

CORE_TO_UPPER = [
    (CORE, "import tinyh5.ui"),
    (CORE, "import tinyh5.ui.models as m"),
    (CORE, "import tinyh5.services.worker"),
    (CORE, "from tinyh5.ui import models"),
    (CORE, "from tinyh5.services.worker import run"),
    (CORE, "from tinyh5 import ui"),
    (CORE, "from tinyh5 import __version__, services"),
    (CORE, "from .. import ui"),
    (CORE, "from ..ui import models"),
    (CORE, "from ..services.worker import run as r"),
    (CORE, "from ..ui.models import *"),
    (CORE_INIT, "from ..ui import models"),
    (CORE_INIT, "from .. import services"),
    (CORE_NESTED, "from ...ui import models"),
    (CORE_NESTED, "from ... import services"),
    (CORE, "import importlib\nimportlib.import_module('tinyh5.ui.models')"),
    (CORE, "import importlib\nimportlib.import_module('..ui', 'tinyh5.core')"),
    (CORE, "import importlib\nimportlib.import_module('..services', package='tinyh5.core')"),
    (CORE, "__import__('ui', globals(), locals(), [], 2)"),
    (CORE, "__import__('services', level=2)"),
    (CORE, "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    from tinyh5.ui import models"),
    (SERVICES, "import tinyh5.ui"),
    (SERVICES, "from tinyh5.ui.models import TreeModel"),
    (SERVICES, "from tinyh5 import ui"),
    (SERVICES, "from ..ui import models"),
    (SERVICES, "from .. import ui"),
    ("tinyh5/services/__init__.py", "from ..ui import models"),
    ("tinyh5/services/io/thread.py", "from ...ui.models import TreeModel"),
]


@pytest.mark.parametrize(("relpath", "source"), CORE_TO_UPPER)
def test_r3_upward_imports_are_refused(relpath: str, source: str) -> None:
    violations = found(relpath, source)
    assert [v.rule for v in violations] == ["R3"], violations
    layer = "tinyh5.core" if relpath.startswith("tinyh5/core/") else "tinyh5.services"
    assert violations[0].message.startswith(f"{layer} must not import tinyh5.")


@pytest.mark.parametrize(
    ("relpath", "source"),
    [
        (CORE, "from . import util"),
        (CORE, "from .util import fmt_bytes"),
        (CORE, "from .ui import labels"),  # tinyh5.core.ui is part of core
        (CORE, "from tinyh5.core import budget"),
        (CORE, "from tinyh5.core.ui_text import label"),
        (CORE, "from .. import __version__"),
        (CORE, "import tinyh5"),
        (CORE, "import tinyh5.uix"),
        (CORE, "from tinyh5 import servicesx"),
        (CORE, "from .... import beyond_the_top_level"),
        (CORE, "import importlib\nimportlib.import_module('..ui')"),  # no package: unresolvable
        (CORE_NESTED, "from .. import budget"),
        (SERVICES, "from tinyh5.core.slicer import Slicer"),
        (SERVICES, "from ..core import budget"),
        (SERVICES, "from . import worker"),
        (UI, "from tinyh5.services import scheduler"),
        (UI, "from ..services.scheduler import Scheduler"),
        (UI, "from ..core.util import fmt_bytes"),
        (TOP, "from tinyh5.ui import main"),
        ("tinyh5/__init__.py", "from . import ui, services, core"),
    ],
)
def test_r3_allowed_imports(relpath: str, source: str) -> None:
    assert rules(relpath, source) == []


# -- R4: the read rule --------------------------------------------------------------------------

READ_PATHS = [
    "dset.read_direct(out)",
    "self._dset.read_direct(out, source_sel=sel)",
    "dset.read_direct_chunk((0, 0))",
    "dset.fields(['a', 'b'])[...]",
    "dset.fields('a')[:10]",
    "pooled().fields('a')",
    "dset.asstr()[...]",
    "dset.asstr('latin-1')[0]",
    "reader = dset.read_direct",
    "convert = dset.asstr",
    "getattr(dset, 'read_direct')(out)",
    "fn = getattr(dset, 'read_direct_chunk')",
    "getattr(dset, 'fields')(['a'])",
    "dset._fast_reader.read(sel)",
    "reader = getattr(dset, '_fast_reader')",
    "_fast_reader = None",
    "from h5py import _selector",
    "import h5py._selector",
    "from h5py._selector import Reader",
    "import h5py\nh5py._selector.Reader(dsid_like)",
    "dset.id.read(mspace, fspace, buf)",
    "self._dset.id.read(mspace, fspace, buf, mtype=tid)",
    "read = dset.id.read",
    "dsid.read(mspace, fspace, buf)",
    "self._dsid.read(mspace, fspace, buf)",
    "src_dsid.read(mspace, fspace, buf)",
    "DSID.read(mspace, fspace, buf)",
    "dsids[0].read(mspace, fspace, buf)",
    "getattr(dsid, 'read')(mspace, fspace, buf)",
    "ident = dset.id\nident.read(mspace, fspace, buf)",
    "import h5py\nraw = h5py.h5d.open(fid, b'/x')\nraw.read(mspace, fspace, buf)",
    "from h5py import h5d\nh5d.DatasetID.read(obj, mspace, fspace, buf)",
    "import h5py\nh5py.h5d.DatasetID.read(obj, mspace, fspace, buf)",
    "import h5py as h\nfn = h.h5d.DatasetID.read",
    "from h5py import h5d as low\nlow.DatasetID.read(obj, mspace, fspace, buf)",
    "from h5py.h5d import DatasetID as D\nD.read(obj, mspace, fspace, buf)",
    "from h5py.h5d import DatasetID\nDatasetID.read(obj, mspace, fspace, buf)",
]


@pytest.mark.parametrize("relpath", [CORE, CORE_INIT, "tinyh5/core/filehandle.py", UI, SERVICES])
@pytest.mark.parametrize("source", READ_PATHS)
def test_r4_read_paths_outside_the_slicer_are_refused(relpath: str, source: str) -> None:
    violations = [v for v in found(relpath, source) if v.rule == "R4"]
    assert violations, f"no R4 violation for {source!r} in {relpath}"
    assert all("slicer" in v.message for v in violations)


@pytest.mark.parametrize("source", READ_PATHS)
def test_r4_the_slicer_may_read(source: str) -> None:
    assert rules(SLICER, source) == []


@pytest.mark.parametrize(
    "source",
    [
        "names = dset.dtype.fields",
        "for name, (sub, offset) in dtype.fields.items():\n    pass",
        "members = getattr(dt, 'fields', None)",
        "import dataclasses\ndataclasses.fields(obj)",
        "from dataclasses import fields\nfields(obj)",
        "request.fields",
        "values = arr.astype('f8')",
        "with open(path, 'rb') as fh:\n    head = fh.read(16)",
        "import h5py\naid = h5py.h5a.open(oid, b'units')\naid.read(buf)",
        "dsid.get_chunk_info(0)",
        "dsid.get_storage_size()",
        "dsid.refresh()",
        "dsid.close()",
        "ident = dset.id\nident.get_type()",
        "import h5py\ninfo = h5py.h5o.get_info(f.id)",
        "import h5py\nok = isinstance(x, h5py.h5d.DatasetID)",
        "selector = make_selector()",
        "fast_reader = None",
        "label = 'read_direct and asstr are forbidden; _selector too'",
        "def read_direct_docs():\n    '''read_direct is mentioned here'''",
    ],
)
def test_r4_clean_core_sources(source: str) -> None:
    assert rules(CORE, source) == []


def test_r4_messages_name_the_construct() -> None:
    source = "dset.read_direct(out)\nreader = dset.asstr\ndset.id.read(a, b, c)\n_fast_reader = 1\n"
    messages = [v.message for v in found(CORE, source)]
    assert messages[0].startswith("call to .read_direct reads dataset values")
    assert messages[1].startswith("reference to .asstr reads dataset values")
    assert messages[2].startswith(".id.read reads dataset values")
    assert messages[3].startswith("h5py's fast read path (_fast_reader)")
    assert all("tinyh5/core/slicer.py" in m for m in messages)


def test_r4_dataset_id_name_tracking() -> None:
    source = """\
        import h5py

        def probe(fid):
            handle = h5py.h5d.open(fid, b"/x")
            handle.get_type()
            return handle.read(mspace, fspace, buf)
    """
    (v,) = found(CORE, source)
    assert (v.line, v.rule) == (6, "R4")
    assert "'handle'" in v.message


def test_r4_and_r1_together_outside_core() -> None:
    assert sorted(rules(UI, "from h5py import _selector\n")) == ["R1", "R4"]


# Under tinyh5/core/ a DatasetID can hide behind any name (h5o.open, a helper such as
# nodeinfo._open_typed, a parameter), so ``.read`` there is refused unless its receiver is known.
CORE_UNKNOWN_READS = [
    "obj = _open_typed(fid, b'/x', kind)\nobj.read(h5s.ALL, h5s.ALL, buf)",
    "from h5py import h5o\no = h5o.open(fid, b'/x')\no.read(mspace, fspace, buf)",
    "from h5py import h5o\nh5o.open(fid, b'/x').read(mspace, fspace, buf)",
    "from h5py import h5o\nwith h5o.open(fid, b'/x') as obj:\n    obj.read(mspace, fspace, buf)",
    "d = _ds(f)\nd.read(mspace, fspace, buf)",
    "def f(ident, buf):\n    ident.read(mspace, fspace, buf)",
    "def f(*aid):\n    return aid.read(buf)",
    "fn = obj.read",
    "getattr(obj, 'read')(mspace, fspace, buf)",
    "data = stream.read()",
    "self.read(request)",  # no method here: ``self`` is an ordinary global
    "ids[0].read(mspace, fspace, buf)",
    "for aid in dataset_ids:\n    aid.read(buf)",
    "aid, other = pair\naid.read(buf)",
    "from h5py import h5a\naid = h5a.open(oid, b'units')\naid = ids.pop()\naid.read(buf)",
    "def f(aid, buf):\n    aid.read(buf)\n\ndef g(fid):\n    aid = _open_typed(fid, b'/x', kind)",
    "with open(p, 'rb') as fh:\n    pass\nfh = _open_typed(fid, b'/x', kind)\nfh.read(m, f, buf)",
    "fh = open(p) if text else dataset_id\nfh.read()",
    "x = y\ny = _open_typed(fid, b'/x', kind)\nx.read(mspace, fspace, buf)",
    "from h5py import h5o\nslicer = h5o.open(fid, b'/x')\nslicer.read(mspace, fspace, buf)",
    (
        "class C:\n    def __init__(self, obj):\n        self._fh = obj\n\n    def f(self):\n"
        "        return self._fh.read(mspace, fspace, buf)"
    ),
    "class C:\n    def f(self, dset):\n        self = dset\n        return self.read(m, f, buf)",
]

CORE_HARMLESS_READS = [
    "from h5py import h5a as A\naid = A.open(oid, index=0)\naid.read(buf, mtype=tid)",
    "from h5py import h5a\nh5a.open(oid, b'units').read(buf)",
    "def value(aid, arr, mtype):\n    aid.read(arr, mtype=mtype)",
    "from h5py import h5a\nattr = h5a.open(oid, b'x')\nreader = attr.read\nreader(arr)",
    "with open(path, 'rb') as fh:\n    reader = fh.read",
    "fh = open(path, encoding='utf-8')\ntext = fh.read()",
    "import io\nio.BytesIO(data).read(4)",
    "import os\nwith os.fdopen(fd, 'rb') as stream:\n    stream.read()",
    (
        "class Head:\n    def __init__(self, path):\n        self._fh = open(path, 'rb')\n\n"
        "    def head(self):\n        return self._fh.read(8)"
    ),
    (
        "class Reader:\n    def read(self, request):\n        return request\n\n"
        "    def again(self, request):\n        return self.read(request)"
    ),
    "from tinyh5.core.slicer import Slicer\nslicer = Slicer(budget)\nslicer.read(handle, request)",
    "from .slicer import Slicer\nSlicer(budget).read(handle, request)",
    (
        "def column(slicer, handle, request):\n    with slicer.read(handle, request) as result:\n"
        "        return result.array"
    ),
    (
        "class Stats:\n    def __init__(self, slicer):\n        self._slicer = slicer\n\n"
        "    def run(self, handle, request):\n        return self._slicer.read(handle, request)"
    ),
    "class Wrapper:\n    def __init__(self, reader):\n        self.read = reader",
]


@pytest.mark.parametrize("relpath", [CORE, CORE_INIT, CORE_NESTED, "tinyh5/core/filehandle.py"])
@pytest.mark.parametrize("source", CORE_UNKNOWN_READS)
def test_r4_unknown_reads_in_core_are_refused(relpath: str, source: str) -> None:
    violations = [v for v in found(relpath, source) if v.rule == "R4"]
    assert violations, f"no R4 violation for {source!r} in {relpath}"
    assert all(".read on what may be an h5py DatasetID" in v.message for v in violations)
    assert all("tinyh5/core/slicer.py" in v.message for v in violations)


@pytest.mark.parametrize("source", CORE_UNKNOWN_READS)
def test_r4_unknown_reads_in_the_slicer_are_allowed(source: str) -> None:
    assert rules(SLICER, source) == []


@pytest.mark.parametrize("relpath", [UI, SERVICES, TOP])
@pytest.mark.parametrize("source", CORE_UNKNOWN_READS)
def test_r4_unknown_reads_outside_core_are_left_to_r1(relpath: str, source: str) -> None:
    """Outside core h5py cannot be imported (R1), so only the named DatasetID reads count."""
    assert "R4" not in rules(relpath, source)


@pytest.mark.parametrize("relpath", [CORE, CORE_INIT, "tinyh5/core/filehandle.py"])
@pytest.mark.parametrize("source", CORE_HARMLESS_READS)
def test_r4_harmless_reads_in_core(relpath: str, source: str) -> None:
    assert rules(relpath, source) == []


def test_r4_unknown_read_message() -> None:
    (v,) = found(CORE, "obj = _open_typed(fid, b'/x', kind)\nobj.read(m, f, buf)\n")
    assert (v.line, v.rule) == (2, "R4")
    assert v.message == (
        "call to .read on what may be an h5py DatasetID outside tinyh5/core/slicer.py (in "
        "tinyh5/core/ only attribute ids, open files, the Slicer and self are read): `obj.read`"
    )


@pytest.mark.parametrize("name", ["obj", "aid"])
def test_r4_a_dataset_read_added_to_nodeinfo_is_refused(name: str) -> None:
    """The real nodeinfo module plus a helper that reads every value of a dataset it opened, under
    the name nodeinfo gives inspected objects and under the name its attribute reads use."""
    relpath = "tinyh5/core/nodeinfo.py"
    source = (REPO_ROOT / relpath).read_text("utf-8")
    assert check_source(relpath, source) == []
    leak = f"    {name}.read(h5s.ALL, h5s.ALL, buf)"
    patched = (
        source
        + textwrap.dedent(
            f"""

        def _leak(loc, bname, buf):
            {name} = _open_typed(loc, bname, NodeKind.DATASET)
        """
        )
        + leak
        + "\n"
    )
    leak_line = patched.splitlines().index(leak) + 1
    violations = check_source(relpath, patched)
    assert leak_line in [v.line for v in violations]
    assert {v.rule for v in violations} == {"R4"}


# -- R5: the UI never touches HDF5 through core ---------------------------------------------

UI_TO_HDF5 = [
    "from tinyh5.core.filehandle import LocalH5File",
    "from tinyh5.core.filehandle import MDC_CEILING",
    "import tinyh5.core.slicer",
    "import tinyh5.core.blockcache as bc",
    "from tinyh5.core import selection",
    "from tinyh5.core import cost as c",
    "from ..core.filehandle import FileHandle",
    "from ..core import filehandle",
    "from tinyh5.core.nodeinfo import NodeInfo, inspect_node",
    "from tinyh5.core.nodeinfo import child_names",
    "from tinyh5.core.nodeinfo import child_links as links",
    "from tinyh5.core.nodeinfo import child_entries",
    "from tinyh5.core.nodeinfo import count_children",
    "from tinyh5.core.nodeinfo import list_attrs",
    "from tinyh5.core.nodeinfo import read_attr",
    "from tinyh5.core.nodeinfo import locate_child",
    "from tinyh5.core.nodeinfo import count_allocated_chunks",
    "from tinyh5.core.filehandle import open_file",
    "from ..core.nodeinfo import inspect_node",
    "from tinyh5.core import LocalH5File",
    "import tinyh5.core.nodeinfo\ninfo = tinyh5.core.nodeinfo.inspect_node(h, '/')",
    "from tinyh5.core import nodeinfo\nnodeinfo.list_attrs(h, '/')",
    "from tinyh5.core import nodeinfo as ni\ncall = ni.read_attr",
    "import importlib\nimportlib.import_module('tinyh5.core.filehandle')",
    "if TYPE_CHECKING:\n    from tinyh5.core.filehandle import FileHandle",
    "def lazy():\n    from tinyh5.core.nodeinfo import inspect_node\n    return inspect_node",
    "from tinyh5.core.refs import resolve_refs",
    "from tinyh5.core.refs import RefCell, locate_addresses",
    "from tinyh5.core.refs import locate_addresses as find",
    "from ..core.refs import resolve_refs",
    "from tinyh5.core import refs\ncells = refs.resolve_refs(h, values)",
    "import tinyh5.core.refs\nfound = tinyh5.core.refs.locate_addresses(h, addrs)",
    "from tinyh5.core import refs as r\ncall = r.locate_addresses",
    "if TYPE_CHECKING:\n    from tinyh5.core.refs import resolve_refs",
]


@pytest.mark.parametrize("relpath", [UI, "tinyh5/ui/__init__.py"])
@pytest.mark.parametrize("source", UI_TO_HDF5)
def test_r5_ui_hdf5_access_is_refused(relpath: str, source: str) -> None:
    violations = found(relpath, source)
    assert "R5" in [v.rule for v in violations], violations
    assert {v.rule for v in violations} == {"R5"}, violations


@pytest.mark.parametrize(
    "source",
    [
        "from ...core.nodeinfo import inspect_node",
        "from ...core import filehandle",
        "from tinyh5.core.nodeinfo import read_attr",
    ],
)
def test_r5_nested_ui_modules_are_checked(source: str) -> None:
    assert rules("tinyh5/ui/tree/model.py", source) == ["R5"]
    # Two dots from tinyh5/ui/tree/ name tinyh5.ui.core, which is not core.
    two_dots = source.replace("...", "..")
    expected = [] if two_dots != source else ["R5"]
    assert rules("tinyh5/ui/tree/model.py", two_dots) == expected


@pytest.mark.parametrize(
    "source",
    [
        "from tinyh5.core.nodeinfo import NodeInfo, NodeKind, Layout, LinkTarget",
        "from tinyh5.core.nodeinfo import normalize_path",
        "from tinyh5.core import errors, util, budget, dtypes, filters",
        "from tinyh5.core.errors import TinyH5Error, FileGoneError",
        "from tinyh5.core.util import fmt_bytes, fmt_count",
        "from tinyh5.core.budget import MemoryBudget, BudgetLease",
        "from tinyh5.core.dtypes import DtypeInfo",
        "from tinyh5.core.filters import FilterInfo",
        "from ..core.nodeinfo import NodeInfo",
        "from tinyh5.core import nodeinfo\nkind = nodeinfo.NodeKind.GROUP",
        "from tinyh5.services.browse import BrowseService",
        "self.browse.read_attr(view, fid, path, name)",
        "browse.list_attrs(view, fid, path)",
        "def inspect_node(x):\n    return x",  # a UI function of that name is not core's
        "from tinyh5.services.page_cost import PAGE_SIZE",
        "from tinyh5.core.refs import RefCell",
        "from ..core.refs import RefCell",
        "if TYPE_CHECKING:\n    from tinyh5.core.refs import RefCell",
        "from tinyh5.core import refs\nnull = refs.RefCell('null')",
        "from tinyh5.core.scrollmap import Axis, Wheel, drag_to, key_step",
        "from tinyh5.services.gridgeom import ColumnLayout, Selection64, TileGeometry",
        "from tinyh5.services.goto import parse_goto",
    ],
)
def test_r5_allowed_ui_imports(source: str) -> None:
    assert rules(UI, source) == []


def test_r5_the_grid_controller_may_import_the_reference_record_only() -> None:
    """``ui/grid/controller.py`` needs ``RefCell`` (a record); the functions that touch HDF5
    stay out of the UI even under ``TYPE_CHECKING`` (contract 8.1.3)."""
    controller = "tinyh5/ui/grid/controller.py"
    assert rules(controller, "from tinyh5.core.refs import RefCell\n") == []
    source = "if TYPE_CHECKING:\n    from ...core.refs import RefCell, resolve_refs\n"
    (violation,) = found(controller, source)
    assert violation.rule == "R5"
    assert "resolve_refs" in violation.message
    assert "R5" in rules(controller, "from tinyh5.core.refs import locate_addresses\n")


@pytest.mark.parametrize("relpath", [SERVICES, TOP, "tinyh5/app.py", CORE])
def test_r5_applies_only_to_the_ui(relpath: str) -> None:
    source = "from tinyh5.core.nodeinfo import inspect_node\nfrom tinyh5.core import filehandle\n"
    assert "R5" not in rules(relpath, source)


def test_r5_messages_name_the_module_or_function() -> None:
    (module,) = found(UI, "from tinyh5.core import filehandle\n")
    assert "tinyh5.core.filehandle" in module.message
    (function,) = found(UI, "from tinyh5.core.nodeinfo import inspect_node\n")
    assert "inspect_node" in function.message
    assert function.message.endswith("`from tinyh5.core.nodeinfo import inspect_node`")


# -- R6: Qt-free services modules ---------------------------------------------------------------

QT_FREE_EXAMPLES = sorted(QT_FREE_SERVICES)


@pytest.mark.parametrize("relpath", QT_FREE_EXAMPLES)
@pytest.mark.parametrize(
    "source",
    [
        "from PySide6.QtCore import QObject",
        "import PySide6",
        "import shiboken6",
        "import pyqtgraph as pg",
        "if TYPE_CHECKING:\n    from PySide6.QtCore import Signal",
        "import importlib\nimportlib.import_module('PySide6.QtWidgets')",
    ],
)
def test_r6_qt_in_qt_free_services_is_refused(relpath: str, source: str) -> None:
    assert rules(relpath, source) == ["R6"]


def test_r6_lists_the_documented_modules() -> None:
    names = {Path(p).stem for p in QT_FREE_SERVICES}
    assert names == {
        "types", "requests", "errorinfo", "ports", "io_context", "badges", "runtime",
        "page_cost", "worker_protocol", "worker_main", "recent", "statprobe", "cli", "paths",
        "sample", "codegen", "describe", "navigation", "latency",
        # Milestone 3 (contract 8.1.3): the grid's Qt-free services
        "gridgeom", "goto", "timefmt", "colspec", "cells", "grid_types", "grid_jobs",
    }  # fmt: skip
    # tasks.py imports PySide6 (TaskRegistry is a QObject), so it is not Qt-free.
    assert "tinyh5/services/tasks.py" not in QT_FREE_SERVICES
    assert "tinyh5/services/grid_service.py" not in QT_FREE_SERVICES


@pytest.mark.parametrize(
    "relpath",
    [
        "tinyh5/services/gridgeom.py",
        "tinyh5/services/goto.py",
        "tinyh5/services/timefmt.py",
        "tinyh5/services/colspec.py",
        "tinyh5/services/cells.py",
        "tinyh5/services/grid_types.py",
        "tinyh5/services/grid_jobs.py",
    ],
)
def test_r6_the_grid_services_stay_qt_free(relpath: str) -> None:
    assert rules(relpath, "from PySide6.QtCore import QObject\n") == ["R6"]
    assert rules(relpath, "from tinyh5.services.gridgeom import TileKey\n") == []


@pytest.mark.parametrize(
    "relpath",
    [
        "tinyh5/services/io_service.py",
        "tinyh5/services/browse.py",
        "tinyh5/services/worker_client.py",
        "tinyh5/services/settings.py",
        "tinyh5/services/tasks.py",
        "tinyh5/services/budget_bridge.py",
        UI,
        TOP,
    ],
)
def test_r6_qt_using_modules_may_import_qt(relpath: str) -> None:
    assert rules(relpath, "from PySide6.QtCore import QObject, Signal\n") == []


def test_r6_clean_qt_free_module() -> None:
    source = "from tinyh5.core.util import fmt_bytes\nfrom tinyh5.services.types import Kind\n"
    assert rules("tinyh5/services/describe.py", source) == []


# -- R7-R10: Qt call rules ----------------------------------------------------------------------

ANYWHERE = [CORE, SERVICES, UI, TOP, "tinyh5/app.py", "tinyh5/services/describe.py"]


@pytest.mark.parametrize("relpath", ANYWHERE)
@pytest.mark.parametrize(
    "source",
    [
        "QCoreApplication.processEvents()",
        "QApplication.instance().processEvents()",
        "app.processEvents(QEventLoop.AllEvents, 50)",
        "from PySide6.QtWidgets import QApplication as A\nA.processEvents()",
        "getattr(app, 'processEvents')()",
    ],
)
def test_r7_process_events_is_refused(relpath: str, source: str) -> None:
    assert "R7" in rules(relpath, source)


@pytest.mark.parametrize(
    "source",
    [
        "def processEvents():\n    pass",  # a definition is not a call
        "name = 'processEvents'",
        "events.process()",
        "obj.processEventsLater()",
    ],
)
def test_r7_other_names_are_allowed(source: str) -> None:
    assert rules(UI, source) == []


@pytest.mark.parametrize("relpath", ANYWHERE)
@pytest.mark.parametrize(
    "source",
    [
        "QSettings()",
        "from PySide6.QtCore import QSettings\ns = QSettings()",
        "from PySide6 import QtCore\ns = QtCore.QSettings()",
        "from PySide6.QtCore import QSettings as S\ns = S()",
        "s = QSettings(parent=self)",
    ],
)
def test_r8_default_qsettings_is_refused(relpath: str, source: str) -> None:
    assert "R8" in rules(relpath, source)


@pytest.mark.parametrize(
    "source",
    [
        "QSettings(path, QSettings.Format.IniFormat)",
        "from PySide6.QtCore import QSettings\nQSettings(str(ini), QSettings.IniFormat)",
        "QSettings(*args)",
        "QSettings.setPath(fmt, scope, path)",
        "settings = MySettings()",
    ],
)
def test_r8_explicit_qsettings_is_allowed(source: str) -> None:
    assert rules(SERVICES, source) == []


@pytest.mark.parametrize("relpath", [UI, "tinyh5/ui/tree/view.py"])
@pytest.mark.parametrize(
    "source",
    ["self.repaint()", "self.viewport().repaint()", "w.repaint(rect)", "getattr(w, 'repaint')()"],
)
def test_r9_repaint_in_the_ui_is_refused(relpath: str, source: str) -> None:
    assert rules(relpath, source) == ["R9"]


@pytest.mark.parametrize(
    "source", ["self.update()", "self.viewport().update(rect)", "def repaint(self):\n    pass"]
)
def test_r9_update_is_allowed(source: str) -> None:
    assert rules(UI, source) == []


@pytest.mark.parametrize("relpath", [SERVICES, CORE, TOP, "tinyh5/app.py"])
def test_r9_applies_only_to_the_ui(relpath: str) -> None:
    assert "R9" not in rules(relpath, "w.repaint()\n")


@pytest.mark.parametrize("relpath", [SERVICES, UI, "tinyh5/ui/tree/model.py"])
@pytest.mark.parametrize(
    "source",
    [
        "changed = Signal(int)",
        "changed = Signal(int, str)",
        "from PySide6.QtCore import Signal\nclass A:\n    changed = Signal(int)",
        "from PySide6 import QtCore\nchanged = QtCore.Signal(int, name='changed')",
        "from PySide6.QtCore import Signal as S\nchanged = S(int)",
        "changed = Signal([int], [str])",
        "changed = Signal((int, int))",
        "import builtins\nchanged = Signal(builtins.int)",
    ],
)
def test_r10_int_signals_are_refused(relpath: str, source: str) -> None:
    assert rules(relpath, source) == ["R10"]


@pytest.mark.parametrize(
    "source",
    [
        "changed = Signal(object)",
        "changed = Signal()",
        "changed = Signal(str, int)",  # only the first argument is checked
        "changed = Signal(bool)",
        "changed = Signal(object, object)",
        "changed = Signal([object], [str])",
        "value = int(text)",
    ],
)
def test_r10_other_signals_are_allowed(source: str) -> None:
    assert rules(UI, source) == []


@pytest.mark.parametrize("relpath", [CORE, TOP, "tinyh5/app.py"])
def test_r10_applies_to_services_and_ui_only(relpath: str) -> None:
    assert "R10" not in rules(relpath, "changed = Signal(int)\n")


def test_new_rules_report_lines_and_snippets() -> None:
    source = """\
        from PySide6.QtCore import QSettings, Signal

        class Model:
            changed = Signal(int)

            def refresh(self, app):
                app.processEvents()
                self.repaint()
                return QSettings()
        """
    violations = found("tinyh5/ui/tree/model.py", source)
    assert [(v.line, v.rule) for v in violations] == [(4, "R10"), (7, "R7"), (8, "R9"), (9, "R8")]
    assert violations[0].message.endswith("`Signal(int)`")


# -- R11: no H5Iget_name / H5Rget_name -------------------------------------------------------

NAME_LOOKUPS = [
    "from h5py import h5i\nname = h5i.get_name(oid)",
    "from h5py import h5r\nname = h5r.get_name(ref, oid)",
    "import h5py\nname = h5py.h5i.get_name(oid)",
    "import h5py.h5r\nname = h5py.h5r.get_name(ref, oid)",
    "import h5py.h5i as hi\nname = hi.get_name(oid)",
    "from h5py import h5i as I\nlookup = I.get_name",
    "from h5py.h5i import get_name",
    "from h5py.h5r import get_name as path_of",
    "from h5py import h5i\nname = getattr(h5i, 'get_name')(oid)",
    "import importlib\nname = importlib.import_module('h5py.h5i').get_name(oid)",
    "def f(h5i, oid):\n    return h5i.get_name(oid)",
    "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    from h5py.h5i import get_name",
]


@pytest.mark.parametrize(
    "relpath", [CORE, CORE_NESTED, SLICER, "tinyh5/core/refs.py", SERVICES, UI, TOP]
)
@pytest.mark.parametrize("source", NAME_LOOKUPS)
def test_r11_name_lookups_are_refused_everywhere(relpath: str, source: str) -> None:
    """No allowlist: the Slicer and nodeinfo are covered like every other module (contract
    8.1.3); outside core the h5py import is also an R1 violation."""
    violations = [v for v in found(relpath, source) if v.rule == "R11"]
    assert len(violations) == 1, found(relpath, source)


@pytest.mark.parametrize(
    "source",
    [
        "from h5py import h5f\nname = h5f.get_name(fid)",
        "import h5py\nname = h5py.h5f.get_name(fid)",
        "from h5py import h5i\nkind = h5i.get_type(oid)",
        "from h5py import h5r\nobj = h5r.dereference(ref, fid)",
        "name = scale.get_name()",
        "def get_name(oid):\n    return str(oid)",
        "name = 'get_name'",
        "from h5py import h5ds\nname = h5ds.get_scale_name(sid)",
        "h5i_name = h5f.get_name(fid)",
    ],
)
def test_r11_other_name_calls_are_allowed(source: str) -> None:
    assert "R11" not in rules(CORE, source)
    assert "R11" not in rules(SLICER, source)


def test_r11_messages_name_the_hdf5_call() -> None:
    (core,) = found(CORE, "from h5py import h5i\n\nraw = h5i.get_name(sid)\n")
    assert (core.line, core.rule) == (3, "R11")
    assert "H5Iget_name" in core.message
    assert core.message.endswith("`h5i.get_name`")
    services = found(SERVICES, "from h5py import h5r\nh5r.get_name(r, o)\n")
    assert {v.rule for v in services} == {"R1", "R11"}
    (r11,) = [v for v in services if v.rule == "R11"]
    assert "H5Rget_name" in r11.message


def test_r11_the_m2_scale_lookup_is_what_the_rule_refuses() -> None:
    """M2's ``nodeinfo._scales_of`` looked scale paths up with ``h5i.get_name``; W1-A replaces it
    with a bounded link lookup (contract 4.1.4), and R11 keeps it out."""
    source = """\
        from h5py import h5ds, h5i, h5o

        def _scales_of(dsid, dim):
            for sid in h5ds.iterate(dsid, dim):
                raw_path = h5i.get_name(sid)
                addr = h5o.get_info(sid).addr
    """
    assert [(v.line, v.rule) for v in found(CORE, source)] == [(5, "R11")]


# -- R12: no QStaticText in the UI, no item delegate painting the grid ------------------------

GRID = "tinyh5/ui/grid/painter.py"


@pytest.mark.parametrize("relpath", [UI, GRID, "tinyh5/ui/tree/delegate.py"])
@pytest.mark.parametrize(
    "source",
    [
        "from PySide6.QtGui import QStaticText",
        "from PySide6.QtGui import QPainter, QStaticText as ST",
        "from PySide6 import QtGui\ntext = QtGui.QStaticText('1,234')",
        "import PySide6.QtGui as G\ncache = {0: G.QStaticText()}",
        "from PySide6 import QtGui\nmake = getattr(QtGui, 'QStaticText')",
    ],
)
def test_r12_static_text_in_the_ui_is_refused(relpath: str, source: str) -> None:
    assert rules(relpath, source) == ["R12"]


@pytest.mark.parametrize(
    "source",
    [
        "from PySide6.QtWidgets import QStyledItemDelegate\nclass D(QStyledItemDelegate): ...",
        "from PySide6 import QtWidgets\nclass D(QtWidgets.QStyledItemDelegate):\n    pass",
        "from PySide6.QtWidgets import QStyledItemDelegate as Base\nclass D(Base):\n    pass",
        "import PySide6.QtWidgets as W\nclass D(object, W.QStyledItemDelegate):\n    pass",
    ],
)
def test_r12_delegate_subclasses_in_the_grid_are_refused(source: str) -> None:
    assert rules(GRID, source) == ["R12"]
    assert rules("tinyh5/ui/grid/sub/cells.py", source) == ["R12"]
    # M2's tree and attribute views keep their delegates.
    assert rules("tinyh5/ui/tree/delegate.py", source) == []
    assert rules("tinyh5/ui/inspector/attributes.py", source) == []


@pytest.mark.parametrize(
    "source",
    [
        "from PySide6.QtGui import QPainter, QStaticText_",
        "from PySide6.QtCore import QPointF\np.drawText(QPointF(x, y), text)",
        "from PySide6.QtWidgets import QAbstractItemDelegate\nclass D(QAbstractItemDelegate): ...",
        "from PySide6.QtWidgets import QTableView\nclass CellView(QTableView):\n    pass",
        "static_text = 'QStaticText'",
    ],
)
def test_r12_allowed_grid_sources(source: str) -> None:
    assert rules(GRID, source) == []


@pytest.mark.parametrize("relpath", [SERVICES, TOP, "tinyh5/app.py", "tinyh5/services/tasks.py"])
def test_r12_applies_to_the_ui_only(relpath: str) -> None:
    source = (
        "from PySide6.QtGui import QStaticText\n"
        "from PySide6.QtWidgets import QStyledItemDelegate\n"
        "class D(QStyledItemDelegate):\n    pass\n"
    )
    assert "R12" not in rules(relpath, source)


def test_r12_messages_name_the_construct() -> None:
    (text,) = found(UI, "from PySide6.QtGui import QStaticText\n")
    assert "drawText(QPointF, str)" in text.message
    source = (
        "from PySide6.QtWidgets import QStyledItemDelegate\n\n"
        "class Cells(QStyledItemDelegate):\n    pass\n"
    )
    (delegate,) = found(GRID, source)
    assert delegate.line == 3
    assert delegate.message.endswith("`class Cells(QStyledItemDelegate)`")


# -- run time: importing the Qt-free services modules loads no Qt -------------------------------

_IMPORT_QT_FREE_SCRIPT = """
import importlib, json, sys

qt_roots = set(json.loads(sys.argv[1]))
imported, errors = [], []
for name in json.loads(sys.argv[2]):
    try:
        importlib.import_module(name)
    except Exception as exc:
        errors.append(f"{name}: {exc!r}")
    else:
        imported.append(name)
qt = sorted(m for m in sys.modules if m.partition(".")[0] in qt_roots)
print(json.dumps({"imported": imported, "errors": errors, "qt": qt}))
"""


def _qt_free_modules_on_disk() -> list[str]:
    names = []
    for relpath in sorted(QT_FREE_SERVICES):
        if (REPO_ROOT / relpath).is_file():
            name = module_name(relpath)
            assert name is not None
            names.append(name)
    return names


def test_importing_qt_free_services_loads_no_qt(tmp_path: Path) -> None:
    """R6 checks each module's own imports; this checks what they import transitively (the
    worker child runs them and must not load Qt)."""
    modules = _qt_free_modules_on_disk()
    assert "tinyh5.services.describe" in modules
    script = tmp_path / "import_qt_free.py"
    script.write_text(_IMPORT_QT_FREE_SCRIPT, encoding="utf-8")
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(REPO_ROOT), *filter(None, [env.get("PYTHONPATH")])])
    proc = subprocess.run(
        [sys.executable, str(script), json.dumps(sorted(QT_MODULES)), json.dumps(modules)],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert proc.returncode == 0, f"exit {proc.returncode}\n{proc.stdout}\n{proc.stderr}"
    result = json.loads(proc.stdout.strip().splitlines()[-1])
    assert result["errors"] == [], "Qt-free modules failed to import:\n" + "\n".join(
        result["errors"]
    )
    assert result["imported"] == modules
    assert result["qt"] == [], f"Qt-free services modules loaded Qt: {result['qt']}"


# -- check_tree ---------------------------------------------------------------------------------


def _write(root: Path, relpath: str, content: bytes | str) -> None:
    path = root / relpath
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(content, str):
        path.write_text(content, encoding="utf-8")
    else:
        path.write_bytes(content)


def test_check_tree_on_a_synthetic_package(tmp_path: Path) -> None:
    _write(tmp_path, "tinyh5/__init__.py", "")
    _write(tmp_path, "tinyh5/core/__init__.py", "import hdf5plugin\n")
    _write(tmp_path, "tinyh5/core/slicer.py", "def read(dset, out):\n    dset.read_direct(out)\n")
    _write(tmp_path, "tinyh5/core/meta.py", "import os\n\ndef f(dsid):\n    return dsid.read()\n")
    _write(tmp_path, "tinyh5/core/qt.py", "from PySide6 import QtCore\n")
    _write(tmp_path, "tinyh5/core/broken.py", "def f(:\n")
    _write(tmp_path, "tinyh5/core/bom.py", b"\xef\xbb\xbfimport h5py\n")
    _write(tmp_path, "tinyh5/core/latin.py", b"# -*- coding: latin-1 -*-\nname = '\xe9'\n")
    _write(tmp_path, "tinyh5/services/__init__.py", "from ..ui import models\n")
    _write(tmp_path, "tinyh5/ui/__init__.py", "")
    _write(tmp_path, "tinyh5/ui/models.py", "\n\nimport h5py as h\n")
    _write(tmp_path, "tinyh5/ui/notes.txt", "import h5py\n")
    _write(tmp_path, "tests/test_x.py", "import h5py\ndset.read_direct(a)\n")

    violations = check_tree(tmp_path)
    summary = [(v.path, v.line, v.rule) for v in violations]
    assert summary == [
        ("tinyh5/core/broken.py", 1, "parse"),
        ("tinyh5/core/meta.py", 4, "R4"),
        ("tinyh5/core/qt.py", 1, "R2"),
        ("tinyh5/services/__init__.py", 1, "R3"),
        ("tinyh5/ui/models.py", 3, "R1"),
    ]
    assert str(violations[-1]) == (
        "tinyh5/ui/models.py:3: [R1] h5py may be imported only under tinyh5/core/: "
        "`import h5py as h`"
    )
    files = [p.relative_to(tmp_path).as_posix() for p in iter_package_files(tmp_path)]
    assert "tinyh5/ui/notes.txt" not in files
    assert "tinyh5/core/latin.py" in files


def test_check_tree_without_a_package_fails_loudly(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="tinyh5"):
        check_tree(tmp_path)


def test_check_tree_accepts_str_roots(tmp_path: Path) -> None:
    _write(tmp_path, "tinyh5/ui/view.py", "import hdf5plugin\n")
    (v,) = check_tree(str(tmp_path))
    assert (v.path, v.rule) == ("tinyh5/ui/view.py", "R1")


# -- the real tree ------------------------------------------------------------------------------


def test_real_tree_has_no_violations() -> None:
    files = [p.relative_to(REPO_ROOT).as_posix() for p in iter_package_files(REPO_ROOT)]
    assert "tinyh5/core/__init__.py" in files
    assert "tinyh5/core/budget.py" in files
    violations = check_tree(REPO_ROOT)
    assert not violations, "architecture violations:\n" + "\n".join(map(str, violations))


# -- project settings ---------------------------------------------------------------------------


def test_dependencies_are_pinned() -> None:
    """PROMPT.md section 9: dependencies are minimal and pinned."""
    text = (REPO_ROOT / "pyproject.toml").read_text("utf-8")
    assert unpinned_requirements(text) == []


def test_unpinned_requirements_are_reported() -> None:
    text = textwrap.dedent(
        """\
        [project]
        dependencies = ["numpy==2.5.4", "h5py>=3", "PySide6-Essentials[x] == 6.9.3"]

        [dependency-groups]
        dev = ["ruff", "mypy==2.4.1", "x==1.*", "y~=1.0", "z===7", {include-group = "fixtures"}]
        fixtures = ["pandas==3.1.0; python_version < '3.14'", "tables<4,==3.11.1"]
        """
    )
    assert unpinned_requirements(text) == [
        "project.dependencies: h5py>=3",
        "dependency-groups.dev: ruff",
        "dependency-groups.dev: x==1.*",
        "dependency-groups.dev: y~=1.0",
        "dependency-groups.fixtures: tables<4,==3.11.1",
    ]
    assert unpinned_requirements("[project]\nname = 'x'\n") == []


_TIMEOUT_SUITE = """\
import time


def test_runs_over_its_timeout():
    time.sleep(30)


def test_after_it():
    pass
"""


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has only the thread method")
def test_a_test_that_times_out_fails_alone_and_junit_is_written(tmp_path: Path) -> None:
    """With the pytest-timeout settings of pyproject.toml, a test that runs over its timeout fails
    on its own: the session goes on and writes the junit XML that CI uploads (pytest-timeout's
    thread method would end the whole process with ``os._exit``)."""
    options = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text("utf-8"))["tool"]["pytest"]
    ini = ["[pytest]", "timeout = 1"]
    ini += [
        f"{key} = {value}"
        for key, value in options["ini_options"].items()
        if key.startswith("timeout_") or key == "faulthandler_timeout"
    ]
    (tmp_path / "pytest.ini").write_text("\n".join(ini) + "\n", encoding="utf-8")
    (tmp_path / "test_suite.py").write_text(_TIMEOUT_SUITE, encoding="utf-8")
    junit = tmp_path / "junit.xml"
    env = {k: v for k, v in os.environ.items() if k != "PYTEST_ADDOPTS"}
    env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    command = [sys.executable, "-m", "pytest", "-p", "pytest_timeout", "-p", "no:cacheprovider"]
    proc = subprocess.run(
        [*command, f"--junitxml={junit}", "test_suite.py"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    output = f"exit {proc.returncode}\n{proc.stdout[-3000:]}\n{proc.stderr[-3000:]}"
    assert junit.exists(), f"no junit XML: the session did not finish\n{output}"
    root = ET.parse(junit).getroot()  # noqa: S314 (written by the pytest run above)
    cases = {case.get("name"): case for case in root.iter("testcase")}
    assert set(cases) == {"test_runs_over_its_timeout", "test_after_it"}, output
    failure = cases["test_runs_over_its_timeout"].find("failure")
    assert failure is not None, output
    assert "Timeout" in (failure.get("message") or ""), output
    assert list(cases["test_after_it"]) == [], output  # passed: no failure, error or skip
    assert proc.returncode == 1, output


# -- run time: importing tinyh5.core loads no Qt ------------------------------------------------

# Runs in a fresh interpreter: pytest-qt has already imported PySide6 into this process.
_IMPORT_CORE_SCRIPT = """
import importlib, json, pkgutil, sys

qt_roots = set(json.loads(sys.argv[1]))
for name in json.loads(sys.argv[2]):
    importlib.import_module(name)  # positive control only

import tinyh5.core

imported, errors = ["tinyh5.core"], []


def onerror(name):
    errors.append(f"{name}: {sys.exc_info()[1]!r}")


for info in pkgutil.walk_packages(tinyh5.core.__path__, "tinyh5.core.", onerror=onerror):
    try:
        importlib.import_module(info.name)
    except Exception as exc:
        errors.append(f"{info.name}: {exc!r}")
    else:
        imported.append(info.name)
qt = sorted(m for m in sys.modules if m.partition(".")[0] in qt_roots)
print(json.dumps({"file": tinyh5.core.__file__, "imported": imported, "errors": errors, "qt": qt}))
"""


def _import_core_in_subprocess(workdir: Path, preload: list[str]) -> dict[str, Any]:
    # A script file rather than ``-c``: no multi-line command-line quoting on Windows.
    script = workdir / "import_core.py"
    script.write_text(_IMPORT_CORE_SCRIPT, encoding="utf-8")
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(REPO_ROOT), *filter(None, [env.get("PYTHONPATH")])])
    proc = subprocess.run(
        [sys.executable, str(script), json.dumps(sorted(QT_MODULES)), json.dumps(preload)],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert proc.returncode == 0, f"exit {proc.returncode}\n{proc.stdout}\n{proc.stderr}"
    result: dict[str, Any] = json.loads(proc.stdout.strip().splitlines()[-1])
    return result


def _core_modules_on_disk() -> set[str]:
    names = set()
    for path in sorted((REPO_ROOT / "tinyh5" / "core").rglob("*.py")):
        name = module_name(path.relative_to(REPO_ROOT).as_posix())
        if name is not None:
            names.add(name)
    return names


def test_importing_every_core_module_loads_no_qt(tmp_path: Path) -> None:
    result = _import_core_in_subprocess(tmp_path, [])
    assert Path(result["file"]).resolve().is_relative_to(REPO_ROOT / "tinyh5" / "core")
    assert result["errors"] == [], "core modules failed to import:\n" + "\n".join(result["errors"])
    missing = _core_modules_on_disk() - set(result["imported"])
    assert not missing, f"pkgutil.walk_packages did not import {sorted(missing)}"
    assert result["qt"] == [], f"importing tinyh5.core loaded Qt modules: {result['qt']}"


@pytest.mark.skipif(importlib.util.find_spec("PySide6") is None, reason="PySide6 not installed")
def test_no_qt_check_detects_a_qt_import(tmp_path: Path) -> None:
    result = _import_core_in_subprocess(tmp_path, ["PySide6.QtCore"])
    assert "PySide6" in result["qt"]
    assert "PySide6.QtCore" in result["qt"]


#: Planning documents that lived outside the repository: code must not send readers there.
SCRATCH_DOCUMENTS = ("M1_WAVE", "M1 contract", "M1_CONTRACT")


def test_sources_cite_only_documents_in_the_repository() -> None:
    root = Path(__file__).resolve().parents[1]
    cited = [
        f"{path.relative_to(root)}:{number}: {line.strip()}"
        for path in sorted((root / "tinyh5").rglob("*.py"))
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if any(name in line for name in SCRATCH_DOCUMENTS)
    ]
    assert cited == []


def _attribute_chain(node: ast.expr) -> tuple[str, ...]:
    """``("pytest", "mark", "xfail")`` for ``pytest.mark.xfail``; ``()`` for anything else."""
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return tuple(reversed(parts))
    return ()


def strict_xfails_without_raises(source: str, name: str) -> list[str]:
    """``name:line`` of every ``pytest.mark.xfail(...)`` / ``mark.xfail(...)`` call in
    ``source`` that has ``strict=True`` but no ``raises=``: such a mark passes on any failure,
    including one that has nothing to do with the upstream bug it documents."""
    found = []
    for node in ast.walk(ast.parse(source, filename=name)):
        if not isinstance(node, ast.Call):
            continue
        if _attribute_chain(node.func)[-3:] not in {("pytest", "mark", "xfail"), ("mark", "xfail")}:
            continue
        keywords = {kw.arg: kw.value for kw in node.keywords if kw.arg is not None}
        strict = keywords.get("strict")
        if isinstance(strict, ast.Constant) and strict.value is True and "raises" not in keywords:
            found.append(f"{name}:{node.lineno}")
    return found


def test_strict_xfail_check_finds_marks_without_raises() -> None:
    source = textwrap.dedent(
        """
        import pytest
        from pytest import mark

        @pytest.mark.xfail(reason="upstream", strict=True)
        def test_a(): ...

        @mark.xfail(strict=True)
        def test_b(): ...

        @pytest.mark.xfail(reason="upstream", strict=True, raises=AssertionError)
        def test_c(): ...

        @pytest.mark.xfail(reason="not strict")
        def test_d(): ...

        CASES = [pytest.param(1, marks=pytest.mark.xfail(strict=True))]
        """
    )
    assert strict_xfails_without_raises(source, "t.py") == ["t.py:5", "t.py:8", "t.py:17"]


def test_strict_xfails_name_the_exception_they_expect() -> None:
    tests_dir = Path(__file__).resolve().parent
    found = [
        problem
        for path in sorted(tests_dir.rglob("*.py"))
        for problem in strict_xfails_without_raises(
            path.read_text(encoding="utf-8"), path.relative_to(tests_dir.parent).as_posix()
        )
    ]
    assert found == []
