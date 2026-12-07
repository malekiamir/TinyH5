"""Architecture rules: the static checker (``tests/architecture.py``) on synthetic sources, the
real ``tinyh5/`` tree, and a run-time check (in a subprocess) that ``tinyh5.core`` loads no Qt.
Also the project settings these rules rely on: pinned dependencies and a test timeout that fails
one test, not the whole session. Milestone 5a (contract 2.5, 8.1.3): R5's ``plane_tiles``, R6's
image, statistics and export modules, R13's image canvas and panel, R14's ``imaging``, R15
under ``tinyh5/ui/image/`` and the new R16, each with its positive and negative cases, and the
mypy overrides of the image package and the 5a Qt services. Milestone 5b (contract 2.5, 9 W1-0-B):
R4 in the two modules that read no values (``core/tables.py``, ``core/linkwalk.py``), R5's walk
and table modules and functions (``core/adapters.py`` stays importable by the UI), R6's six new
Qt-free services, R14's ``adapters`` (a ``TYPE_CHECKING`` import of ``tinyh5.core.dtypes`` is a
violation), the new R17 (no pandas, PyTables or unpickling), and the 5b mypy overrides.
Milestone 6 (contract 2.7, 8.2): R6's two new Qt-free modules (``associations``,
``desktop_integration``), the new R18 (only ``services/runtime.py`` reads ``sys.frozen`` and
``sys._MEIPASS``) and ``tinyh5/selftest.py`` checked like ``tinyh5/app.py``.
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

from tests import conftest
from tests.architecture import (
    IMAGE_FORBIDDEN_NAMES,
    NON_READER_RELPATHS,
    PG_FORBIDDEN_NAMES,
    PG_MODULES,
    PG_RELPATHS,
    PICKLE_RELPATH,
    PURE_RELPATHS,
    QT_FREE_SERVICES,
    QT_MODULES,
    UI_FORBIDDEN_CORE_MODULES,
    UI_FORBIDDEN_CORE_NAMES,
    UNPICKLING_MODULES,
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


def _pyqtgraph_rules(source: str) -> list[str]:
    """R13 confines pyqtgraph to the (pg) plot modules, so a pyqtgraph import anywhere else also
    breaks R13 (Milestone 4)."""
    return ["R13"] if "pyqtgraph" in source else []


@pytest.mark.parametrize("relpath", [CORE, CORE_INIT, CORE_NESTED, SLICER])
@pytest.mark.parametrize("source", QT_IMPORTS)
def test_r2_qt_in_core_is_refused(relpath: str, source: str) -> None:
    violations = found(relpath, source)
    assert sorted(v.rule for v in violations) == sorted(["R2", *_pyqtgraph_rules(source)])
    (r2,) = [v for v in violations if v.rule == "R2"]
    assert "Qt module" in r2.message


@pytest.mark.parametrize("relpath", [UI, SERVICES, TOP])
@pytest.mark.parametrize("source", QT_IMPORTS)
def test_r2_qt_outside_core_is_allowed(relpath: str, source: str) -> None:
    assert rules(relpath, source) == _pyqtgraph_rules(source)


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
    # Milestone 4 [CP2]: os.read / os.pread on a descriptor (the plot cache files, rule 31).
    "import os\nos.read(fd, 4096)",
    "import os\ndata = os.pread(fd, n, offset)",
    "import os as _os\nchunk = _os.read(fd, n)",
    "import os.path\nos.read(fd, 8)",
    "import os\nreader = os.read\nreader(fd, 8)",
    "import os\ngetattr(os, 'read')(fd, 8)",
    "import os\n\ndef f(fd):\n    os.lseek(fd, 0, os.SEEK_SET)\n    return os.read(fd, 16)",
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
    # Milestone 4 (contract 8.1.3): the cache file format and the fill-run planner
    "from tinyh5.core.pyramidfile import PyramidReader",
    "from tinyh5.core import pyramidfile",
    "import tinyh5.core.pyramidfile as pf",
    "from ..core.pyramidfile import CacheFileError",
    "from tinyh5.core.slicer import FillRuns",
    "from tinyh5.core.slicer import fill_runs",
    "from tinyh5.core import decimate\ndecimate.fill_runs(h, '/x')",
    "if TYPE_CHECKING:\n    from tinyh5.core.pyramidfile import PyramidHeader",
    # Milestone 5a (contract 2.5, R5): the written tiles of an image plane come from a listing
    "from tinyh5.core.slicer import PlaneTiles",
    "from tinyh5.core.imaging import plane_tiles",
    "from tinyh5.core import imaging\ntiles = imaging.plane_tiles(h, '/sparse')",
    "import tinyh5.core.imaging\ncall = tinyh5.core.imaging.plane_tiles",
    "def lazy():\n    from ..core.imaging import plane_tiles\n    return plane_tiles",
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
        # Milestone 4: the pure plot modules stay importable by the UI (contract 8.1.3, R5)
        "from tinyh5.core.decimate import PixelGrid, LinePoints, serve, line_points",
        "from tinyh5.core.stats import ColumnStats, FixedHistogram, BIN_CHOICES",
        "from tinyh5.core import decimate, stats",
        "from ..core.decimate import LevelBuffer",
        "self.slicer_like.fill_runs(h, path)",  # an attribute of another object, not core's
        # Milestone 5a: the image arithmetic is a pure module the UI uses (contract 2.5, R5)
        "from tinyh5.core.imaging import BlockAccumulator, map_to_index, percentile_levels",
        "from tinyh5.core import imaging\nlevels = imaging.symmetric_levels(-1.0, 2.0)",
        "from ..core.imaging import NAN_INDEX, MAP_SLICE_PIXELS",
        "self.tiles_like.plane_tiles(h, path, dims=(0, 1), index=(0, 0))",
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
    assert sorted(rules(relpath, source)) == sorted(["R6", *_pyqtgraph_rules(source)])


def test_r6_lists_the_documented_modules() -> None:
    names = {Path(p).stem for p in QT_FREE_SERVICES}
    assert names == {
        "types", "requests", "errorinfo", "ports", "io_context", "badges", "runtime",
        "page_cost", "worker_protocol", "worker_main", "recent", "statprobe", "cli", "paths",
        "sample", "codegen", "describe", "navigation", "latency",
        # Milestone 3 (contract 8.1.3): the grid's Qt-free services
        "gridgeom", "goto", "timefmt", "colspec", "cells", "grid_types", "grid_jobs",
        # Milestone 4 (contract 8.1.3, R6): the plot's Qt-free services
        "plot_types", "plot_axes", "plot_scan", "plot_jobs", "plot_cache",
        # Milestone 5a (contract 2.5, R6): image, statistics and export records and jobs
        "image_types", "image_scan", "image_jobs", "stats_types", "export_types", "export_jobs",
        # Milestone 5b (contract 2.5, R6): search, palette, preferences and table helpers
        "search_types", "search_scan", "fuzzy", "palette_types", "preferences", "tables",
        # Milestone 6 (contract 2.7, R6): the file-type table and the desktop integration
        "associations", "desktop_integration",
    }  # fmt: skip
    # tasks.py imports PySide6 (TaskRegistry is a QObject), so it is not Qt-free.
    assert "tinyh5/services/tasks.py" not in QT_FREE_SERVICES
    assert "tinyh5/services/grid_service.py" not in QT_FREE_SERVICES
    # PlotService is a QObject (contract 2.2): Qt, like GridService.
    assert "tinyh5/services/plot_service.py" not in QT_FREE_SERVICES
    # Milestone 5a's three services are QObjects (contract 2.2), and so is 5b's SearchService.
    for name in ("image_service", "stats_service", "export_service", "search_service"):
        assert f"tinyh5/services/{name}.py" not in QT_FREE_SERVICES


@pytest.mark.parametrize(
    "relpath",
    [
        "tinyh5/services/plot_types.py",
        "tinyh5/services/plot_axes.py",
        "tinyh5/services/plot_scan.py",
        "tinyh5/services/plot_jobs.py",
        "tinyh5/services/plot_cache.py",
    ],
)
def test_r6_the_plot_services_stay_qt_free(relpath: str) -> None:
    """Milestone 4: they run on the I/O thread and in the worker, which must not load Qt."""
    assert rules(relpath, "from PySide6.QtCore import QObject\n") == ["R6"]
    assert rules(relpath, "if TYPE_CHECKING:\n    from PySide6.QtGui import QColor\n") == ["R6"]
    clean = "from tinyh5.core.decimate import PixelGrid\nfrom tinyh5.services.cells import fmt\n"
    assert rules(relpath, clean) == []
    assert rules("tinyh5/services/plot_service.py", "from PySide6.QtCore import QObject\n") == []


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
        "tinyh5/services/image_service.py",
        "tinyh5/services/stats_service.py",
        "tinyh5/services/export_service.py",
        UI,
        TOP,
    ],
)
def test_r6_qt_using_modules_may_import_qt(relpath: str) -> None:
    assert rules(relpath, "from PySide6.QtCore import QObject, Signal\n") == []


@pytest.mark.parametrize(
    "relpath",
    [
        "tinyh5/services/image_types.py",
        "tinyh5/services/image_scan.py",
        "tinyh5/services/image_jobs.py",
        "tinyh5/services/stats_types.py",
        "tinyh5/services/export_types.py",
        "tinyh5/services/export_jobs.py",
    ],
)
def test_r6_the_m5a_services_stay_qt_free(relpath: str) -> None:
    """Milestone 5a (contract 2.5): image, statistics and export records and jobs run on the
    I/O thread and in the worker, which must not load Qt."""
    assert rules(relpath, "from PySide6.QtCore import QObject\n") == ["R6"]
    assert rules(relpath, "if TYPE_CHECKING:\n    from PySide6.QtCore import Signal\n") == ["R6"]
    assert sorted(rules(relpath, "import pyqtgraph as pg\n")) == ["R13", "R6"]
    clean = (
        "from tinyh5.core.imaging import BlockAccumulator\n"
        "from tinyh5.services.plot_jobs import job_plot_open\n"
        "from tinyh5.services.cells import copy_texts\n"
    )
    assert rules(relpath, clean) == []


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


# -- R4 in core: the os module's reads (Milestone 4) --------------------------------------------

PYRAMIDFILE = "tinyh5/core/pyramidfile.py"


def test_r4_os_reads_in_pyramidfile_are_allowed_beside_a_refused_dataset_read() -> None:
    """Contract 8.1.3: ``os.read(fd, n)`` in ``core/pyramidfile.py`` passes; ``dsid.read(...)``
    beside it does not [CP2]."""
    assert rules(PYRAMIDFILE, "import os\n\ndef head(fd):\n    return os.read(fd, 4096)\n") == []
    source = "import os\nhead = os.read(fd, 8)\nvalues = dsid.read(mspace, fspace, buf)\n"
    (v,) = found(PYRAMIDFILE, source)
    assert (v.line, v.rule) == (3, "R4")
    assert "dsid" in v.message


@pytest.mark.parametrize(
    "source",
    [
        # ``os`` rebound to something else: anything may hide behind it.
        "import os\nos = _open_typed(fid, b'/x', kind)\nos.read(mspace, fspace, buf)",
        "import os\nfor os in handles:\n    os.read(buf)",
        # not the os module
        "from tinyh5 import os\nos.read(fd, 8)",
        "from os import path as os\nos.read(fd, 8)",
        "def f(os):\n    return os.read(fd, 8)",
        "import os.path as os\nos.read(fd, 8)",
    ],
)
def test_r4_only_the_os_module_itself_is_a_harmless_reader(source: str) -> None:
    assert "R4" in rules(PYRAMIDFILE, source)


# -- R13: pyqtgraph stays in the (pg) plot modules ----------------------------------------------

PLOT = "tinyh5/ui/plot/"
RUNTIME = PLOT + "runtime.py"
PANEL = PLOT + "panel.py"
CONTROLLER = PLOT + "controller.py"
IMAGE = "tinyh5/ui/image/"
CANVAS = IMAGE + "canvas.py"
IMAGE_PANEL = IMAGE + "panel.py"
IMAGE_CONTROLLER = IMAGE + "controller.py"
COLORMAPS = IMAGE + "colormaps.py"
STATS_PANE = "tinyh5/ui/stats/pane.py"
PG_FILES = [
    *(PLOT + f"{name}.py" for name in ("axes", "items", "viewbox", "view", "export")),
    CANVAS,
]
VIEW_IMPORTS = [
    "from tinyh5.ui.plot.view import PlotView",
    "from .view import PlotView",
    "from . import view",
    "import tinyh5.ui.plot.view",
    "from tinyh5.ui.plot import items, model",
    "from .axes import RowAxis",
    "import importlib\nimportlib.import_module('tinyh5.ui.plot.export')",
]
PG_IMPORTS = [
    "import pyqtgraph as pg",
    "import pyqtgraph",
    "from pyqtgraph import PlotCurveItem",
    "from pyqtgraph.Qt import QtCore",
    "import importlib\nimportlib.import_module('pyqtgraph')",
    "__import__('pyqtgraph')",
]
EXPORTERS = [
    "import pyqtgraph.exporters",
    "from pyqtgraph import exporters",
    "from pyqtgraph.exporters import ImageExporter",
    "import pyqtgraph as pg\npg.exporters.SVGExporter(item)",
    "import pyqtgraph as pg\nfactory = getattr(pg, 'exporters')",
    "import importlib\nimportlib.import_module('pyqtgraph.exporters')",
    "def export(item):\n    import pyqtgraph.exporters as ex\n    return ex.ImageExporter(item)",
]


def _in_function(source: str) -> str:
    return "def load():\n" + textwrap.indent(source, "    ") + "\n    return None\n"


def _type_checking(source: str) -> str:
    return "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n" + textwrap.indent(source, "    ")


@pytest.mark.parametrize("relpath", PG_FILES)
@pytest.mark.parametrize("source", PG_IMPORTS)
def test_r13_the_pg_modules_import_pyqtgraph(relpath: str, source: str) -> None:
    assert rules(relpath, source) == []
    assert rules(relpath, _in_function(source)) == []


@pytest.mark.parametrize("relpath", PG_FILES)
@pytest.mark.parametrize("source", VIEW_IMPORTS)
def test_r13_the_pg_modules_import_each_other(relpath: str, source: str) -> None:
    assert rules(relpath, source) == []


@pytest.mark.parametrize("source", PG_IMPORTS)
def test_r13_the_runtime_imports_pyqtgraph_inside_functions_only(source: str) -> None:
    """Positive: a function-level import in runtime.py (the helper thread's); negative: the same
    import at module level, in a class body, under TYPE_CHECKING or in a module-level try."""
    assert rules(RUNTIME, _in_function(source)) == []
    method = "class PlotRuntime:\n    def ensure_ready(self):\n" + textwrap.indent(source, " " * 8)
    assert rules(RUNTIME, method) == []
    nested = "def outer():\n    def inner():\n" + textwrap.indent(source, " " * 8)
    assert rules(RUNTIME, nested) == []
    assert rules(RUNTIME, source) == ["R13"]
    assert rules(RUNTIME, "class PlotRuntime:\n" + textwrap.indent(source, "    ")) == ["R13"]
    assert rules(RUNTIME, _type_checking(source)) == ["R13"]
    guarded = "try:\n" + textwrap.indent(source, "    ") + "\nexcept ImportError:\n    pass\n"
    assert rules(RUNTIME, guarded) == ["R13"]


@pytest.mark.parametrize(
    "relpath",
    [
        "tinyh5/services/grid_service.py",
        "tinyh5/services/plot_service.py",
        "tinyh5/app.py",
        "tinyh5/ui/main_window.py",
        "tinyh5/ui/center/stack.py",
        UI,
        PANEL,
        CONTROLLER,
        PLOT + "model.py",
        PLOT + "theme.py",
        PLOT + "__init__.py",
        # Milestone 5a (contract 2.5): every image module but the canvas, and the other 5a UI
        IMAGE_PANEL,
        IMAGE_CONTROLLER,
        COLORMAPS,
        IMAGE + "model.py",
        IMAGE + "controls.py",
        IMAGE + "__init__.py",
        STATS_PANE,
        "tinyh5/ui/stats/controller.py",
        "tinyh5/ui/export/dialog.py",
        "tinyh5/services/image_service.py",
    ],
)
@pytest.mark.parametrize("source", PG_IMPORTS)
def test_r13_other_modules_never_import_pyqtgraph(relpath: str, source: str) -> None:
    assert rules(relpath, source) == ["R13"]
    assert rules(relpath, _in_function(source)) == ["R13"]  # function-level imports count [CP1]
    assert rules(relpath, _type_checking(source)) == ["R13"]


@pytest.mark.parametrize("source", VIEW_IMPORTS)
def test_r13_the_panel_imports_the_view_inside_a_function_only(source: str) -> None:
    """Positive: a TYPE_CHECKING import of view.py in panel.py, and the import inside a function
    (after PlotRuntime.ready); negative: a module-level import."""
    assert rules(PANEL, _type_checking(source)) == []
    assert rules(PANEL, _in_function(source)) == []
    assert rules(PANEL, source) == ["R13"]


@pytest.mark.parametrize(
    "relpath", [CONTROLLER, PLOT + "state.py", PLOT + "picker.py", PLOT + "model.py", RUNTIME]
)
@pytest.mark.parametrize("source", VIEW_IMPORTS)
def test_r13_other_plot_modules_import_the_pg_modules_for_types_only(
    relpath: str, source: str
) -> None:
    """Negative: a runtime import of view.py in controller.py, also inside a function; positive:
    the same import under TYPE_CHECKING."""
    assert rules(relpath, source) == ["R13"]
    assert rules(relpath, _in_function(source)) == ["R13"]
    assert rules(relpath, _type_checking(source)) == []
    assert rules(relpath, "import typing\nif typing.TYPE_CHECKING:\n    from . import view\n") == []


@pytest.mark.parametrize(
    "relpath",
    [
        "tinyh5/ui/center/stack.py",
        "tinyh5/ui/main_window.py",
        "tinyh5/app.py",
        SERVICES,
        STATS_PANE,
        "tinyh5/ui/export/dialog.py",
        "tinyh5/ui/imagex.py",
    ],
)
def test_r13_the_type_checking_allowance_is_for_the_plot_and_image_packages_only(
    relpath: str,
) -> None:
    assert "R13" in rules(relpath, _type_checking(VIEW_IMPORTS[0]))
    assert "R13" in rules(relpath, _type_checking("from tinyh5.ui.image.canvas import ImageCanvas"))


def test_r13_type_checking_else_branches_run() -> None:
    source = (
        "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    pass\nelse:\n"
        "    from .view import PlotView\n"
    )
    assert rules(CONTROLLER, source) == ["R13"]
    assert rules(CONTROLLER, "if not TYPE_CHECKING:\n    from .view import PlotView\n") == ["R13"]


@pytest.mark.parametrize("relpath", [*PG_FILES, RUNTIME, PANEL, CONTROLLER, UI])
@pytest.mark.parametrize("source", EXPORTERS)
def test_r13_pyqtgraph_exporters_are_never_used(relpath: str, source: str) -> None:
    """Negative: export.py importing pyqtgraph.exporters, and every other module, at any level
    [PL28]."""
    violations = found(relpath, source)
    assert any(v.rule == "R13" and "pyqtgraph.exporters" in v.message for v in violations)
    assert {v.rule for v in violations} == {"R13"}


def test_r13_messages_name_the_allowed_places() -> None:
    (pg,) = found("tinyh5/app.py", "import pyqtgraph as pg\n")
    assert pg.message == (
        "pyqtgraph may be imported only by the (pg) modules tinyh5/ui/image/canvas.py and "
        "tinyh5/ui/plot/{axes,export,items,view,viewbox}.py, and inside functions by "
        "tinyh5/ui/plot/runtime.py: `import pyqtgraph as pg`"
    )
    (view,) = found(CONTROLLER, "from .view import PlotView\n")
    assert view.message.startswith("tinyh5.ui.plot.view imports pyqtgraph:")
    assert "tinyh5/ui/image/panel.py and tinyh5/ui/plot/panel.py inside a function" in view.message
    assert "modules under tinyh5/ui/plot/ and tinyh5/ui/image/ under TYPE_CHECKING" in view.message
    (canvas,) = found(IMAGE_CONTROLLER, "from .canvas import ImageCanvas\n")
    assert canvas.message.startswith("tinyh5.ui.image.canvas imports pyqtgraph:")
    (ex,) = found(PLOT + "export.py", "import pyqtgraph.exporters\n")
    assert ex.message.startswith("pyqtgraph.exporters is never used")


@pytest.mark.parametrize(
    "source",
    [
        "from tinyh5.ui.plot.model import PlotPoint, SeriesStyle",
        "from .theme import PlotTheme",
        "from tinyh5.ui.plot import model, state",
        "from tinyh5.ui.plotting import view",  # another package
        "import pyqtgraphx",
        "name = 'pyqtgraph'",
    ],
)
def test_r13_clean_plot_sources(source: str) -> None:
    for relpath in (CONTROLLER, PANEL, UI, "tinyh5/ui/main_window.py"):
        assert rules(relpath, source) == []


# -- R13, Milestone 5a: the image canvas is a (pg) module (rule 48) ---------------------------

CANVAS_IMPORTS = [
    "from tinyh5.ui.image.canvas import ImageCanvas, render_png",
    "from .canvas import ImageCanvas",
    "from . import canvas",
    "import tinyh5.ui.image.canvas",
    "from tinyh5.ui.image import canvas, model",
    "import importlib\nimportlib.import_module('tinyh5.ui.image.canvas')",
]


def test_r13_pg_relpaths_are_derived_from_the_module_names() -> None:
    """Contract 2.5 (m9): each (pg) file comes from its own dotted name, not from a prefix."""
    assert {name.replace(".", "/") + ".py" for name in PG_MODULES} == PG_RELPATHS
    assert "tinyh5.ui.image.canvas" in PG_MODULES
    assert set(PG_FILES) == PG_RELPATHS
    for relpath in PG_RELPATHS:
        assert module_name(relpath) in PG_MODULES
        if relpath.startswith(PLOT):  # the plot's exist; the canvas arrives in wave 2
            assert (REPO_ROOT / relpath).is_file(), relpath


@pytest.mark.parametrize("source", PG_IMPORTS)
def test_r13_the_canvas_imports_pyqtgraph(source: str) -> None:
    assert rules(CANVAS, source) == []
    assert rules(CANVAS, _in_function(source)) == []


@pytest.mark.parametrize(
    "source",
    [
        "from tinyh5.ui.plot.viewbox import TinyViewBox",
        "from tinyh5.ui.plot.axes import RowAxis",
        "from tinyh5.ui.plot import export",
        "from ..plot.export import render_png",
        "from ..plot import viewbox",
    ],
)
def test_r13_the_canvas_imports_the_plot_pg_modules(source: str) -> None:
    """Positive (rule 48): image (pg) modules may import the plot (pg) modules."""
    assert rules(CANVAS, source) == []
    # ...and a non-(pg) image module may not, except under TYPE_CHECKING
    assert rules(IMAGE_CONTROLLER, source) == ["R13"]
    assert rules(IMAGE_CONTROLLER, _type_checking(source)) == []


@pytest.mark.parametrize("source", CANVAS_IMPORTS)
def test_r13_the_image_panel_imports_the_canvas_inside_a_function_only(source: str) -> None:
    """Positive: a function-level canvas import in ui/image/panel.py (after PlotRuntime.ready)
    and one under TYPE_CHECKING; negative: a module-level one."""
    assert rules(IMAGE_PANEL, _in_function(source)) == []
    assert rules(IMAGE_PANEL, _type_checking(source)) == []
    assert rules(IMAGE_PANEL, source) == ["R13"]
    method = "class ImagePanel:\n    def _build(self):\n" + textwrap.indent(source, " " * 8)
    assert rules(IMAGE_PANEL, method) == []


@pytest.mark.parametrize(
    "relpath",
    [IMAGE_CONTROLLER, IMAGE + "controls.py", IMAGE + "model.py", COLORMAPS, IMAGE + "__init__.py"],
)
@pytest.mark.parametrize("source", CANVAS_IMPORTS)
def test_r13_other_image_modules_import_the_canvas_for_types_only(
    relpath: str, source: str
) -> None:
    """Negative: a runtime import of the canvas in ui/image/controller.py (also inside a
    function); positive: the same import under TYPE_CHECKING."""
    assert rules(relpath, source) == ["R13"]
    assert rules(relpath, _in_function(source)) == ["R13"]
    assert rules(relpath, _type_checking(source)) == []


@pytest.mark.parametrize(
    "relpath",
    [
        STATS_PANE,
        "tinyh5/ui/stats/controller.py",
        "tinyh5/ui/export/dialog.py",
        "tinyh5/ui/main_window.py",
        "tinyh5/ui/center/stack.py",
        PANEL,
        CONTROLLER,
    ],
)
@pytest.mark.parametrize("source", [CANVAS_IMPORTS[0], CANVAS_IMPORTS[3]])
def test_r13_modules_outside_the_image_package_never_import_the_canvas(
    relpath: str, source: str
) -> None:
    assert rules(relpath, source) == ["R13"]
    assert rules(relpath, _in_function(source)) == (["R13"] if relpath != PANEL else [])
    expected = [] if relpath.startswith(PLOT) else ["R13"]
    assert rules(relpath, _type_checking(source)) == expected


@pytest.mark.parametrize("relpath", [COLORMAPS, STATS_PANE])
@pytest.mark.parametrize("source", PG_IMPORTS)
def test_r13_colormaps_and_the_stats_pane_never_import_pyqtgraph(relpath: str, source: str) -> None:
    """Negative (rule 48): ``ui/image/colormaps.py`` holds embedded tables, and the statistics
    pane is a plain widget: neither imports pyqtgraph at any level."""
    assert rules(relpath, source) == ["R13"]
    assert rules(relpath, _in_function(source)) == ["R13"]
    assert rules(relpath, _type_checking(source)) == ["R13"]


def test_r13_the_canvas_never_uses_exporters() -> None:
    for source in EXPORTERS:
        violations = found(CANVAS, source)
        assert {v.rule for v in violations} == {"R13"}, source


# -- R14: the pure plot modules -------------------------------------------------------------

IMAGING = "tinyh5/core/imaging.py"
ADAPTERS = "tinyh5/core/adapters.py"  # Milestone 5b (contract 2.5)
PURE_FILES = ["tinyh5/core/decimate.py", "tinyh5/core/stats.py", PYRAMIDFILE, IMAGING, ADAPTERS]


@pytest.mark.parametrize("relpath", PURE_FILES)
@pytest.mark.parametrize(
    "source",
    [
        "from __future__ import annotations",
        "import math\nimport os\nimport struct\nfrom dataclasses import dataclass",
        "from collections.abc import Callable, Sequence\nfrom enum import StrEnum\nimport hashlib",
        "import numpy as np\nfrom numpy.typing import NDArray",
        "from tinyh5.core.errors import TinyH5Error",
        "from tinyh5.core.util import MiB, GiB",
        "from .errors import TinyH5Error\nfrom .util import KiB",
        "from . import util",
        "from tinyh5.core import errors, util",
        "from tinyh5.core import decimate, stats",
        "from .decimate import PyramidLevel\nfrom .stats import ColumnStats",
        "from tinyh5.core.stats import ColumnStats, Moments",
        "from tinyh5.core import imaging\nfrom .imaging import band_rows",
        "import tinyh5.core.util",
        "import os\nos.pread(fd, n, offset)",
        "if TYPE_CHECKING:\n    from collections.abc import Mapping",
        "values = np.fromfile(path)",
    ],
)
def test_r14_allowed_imports(relpath: str, source: str) -> None:
    assert rules(relpath, source) == []


@pytest.mark.parametrize("relpath", PURE_FILES)
@pytest.mark.parametrize(
    "source",
    [
        "import h5py",
        "import hdf5plugin",
        "from tinyh5.core.slicer import FillRuns",
        "from .slicer import FillRuns",
        "from tinyh5.core import nodeinfo",
        "from tinyh5.core.budget import MemoryBudget",
        "from . import filehandle",
        "import pandas",
        "if TYPE_CHECKING:\n    from tinyh5.core.slicer import FillRuns",
        # Milestone 5b (contract 2.5, M5): an h5py module named for types only is a dependency
        "if TYPE_CHECKING:\n    from tinyh5.core.dtypes import DtypeInfo",
        "def lazy():\n    import scipy",
        "import importlib\nimportlib.import_module('tinyh5.core.blockcache')",
    ],
)
def test_r14_other_imports_are_refused(relpath: str, source: str) -> None:
    violations = found(relpath, source)
    # pandas also breaks R17 (5b rule 63: never imported under tinyh5/)
    assert [v.rule for v in violations if v.rule != "R17"] == ["R14"], violations
    r17 = [v.rule for v in violations if v.rule == "R17"]
    assert r17 == (["R17"] if "pandas" in source else [])
    assert "is a pure module" in next(v.message for v in violations if v.rule == "R14")


@pytest.mark.parametrize("relpath", PURE_FILES)
@pytest.mark.parametrize(
    ("source", "also"),
    [
        ("import mmap", set()),
        ("from mmap import mmap, ACCESS_READ", set()),
        ("import importlib\nimportlib.import_module('mmap')", set()),
        ("import numpy as np\nlevels = np.memmap(path, dtype='<f8', mode='r')", set()),
        ("import numpy\nnumpy.memmap(path)", set()),
        ("from numpy import memmap", set()),
        # numpy.lib.format and np.load also break R16 (Milestone 5a, rule 54)
        ("from numpy.lib.format import open_memmap", {"R16"}),
        ("import numpy as np\nnp.lib.format.open_memmap(path)", {"R16"}),
        ("import numpy as np\narr = np.load(path, mmap_mode='r')", {"R16"}),
    ],
)
def test_r14_memory_mapping_is_refused(relpath: str, source: str, also: set[str]) -> None:
    """No mmap [SC19]: positioned reads keep RSS flat."""
    violations = found(relpath, source)
    assert violations
    assert {v.rule for v in violations} == {"R14", *also}
    assert all("memory mapping" in v.message for v in violations if v.rule == "R14")


@pytest.mark.parametrize(
    "relpath", [SLICER, CORE, "tinyh5/core/blockcache.py", UI, SERVICES, "tinyh5/core/decimatex.py"]
)
def test_r14_applies_to_the_pure_plot_modules_only(relpath: str) -> None:
    source = "import mmap\nfrom tinyh5.core.budget import MemoryBudget\n"
    assert "R14" not in rules(relpath, source)


def test_r14_and_r3_together() -> None:
    source = "from tinyh5.services import plot_types\n"
    assert sorted(rules("tinyh5/core/stats.py", source)) == ["R14", "R3"]


# -- R15: pyqtgraph API the plot does not use -----------------------------------------------

PLOT_FILES = [PLOT + "view.py", PLOT + "items.py", PLOT + "viewbox.py", CONTROLLER, PANEL]
#: Milestone 5a: rule 27's list applies under tinyh5/ui/image/ too (rule 49).
IMAGE_FILES = [CANVAS, IMAGE_PANEL, IMAGE_CONTROLLER, COLORMAPS, IMAGE + "model.py"]


@pytest.mark.parametrize("relpath", [*PLOT_FILES, *IMAGE_FILES])
@pytest.mark.parametrize(
    "source",
    [
        "item = pg.PlotDataItem(x, y)",
        "item = pg.ScatterPlotItem(size=4)",
        "axis = pg.DateAxisItem(orientation='bottom')",
        "axis = DateAxisItem(orientation='bottom')",
        "self.plot_item.showGrid(x=True, y=True)",
        "curve.setDownsampling(auto=True)",
        "self.getPlotItem().setClipToView(True)",
        "self.vb.autoRange()",
        "reset = self.vb.autoRange",
        "getattr(vb, 'autoRange')()",
        "self.autoRange = None",
        "box = pg.ViewBox(name='left')",
        "box = TinyViewBox(enableMenu=False, name='right')",
        "item = pg.PlotItem(name='main')",
        "widget = pg.PlotWidget(name='plot', enableMenu=False)",
        "layout.addPlot(name='p')",
        "layout.addViewBox(name='v')",
    ],
)
def test_r15_forbidden_pyqtgraph_api_in_the_plot(relpath: str, source: str) -> None:
    violations = found(relpath, source)
    assert [v.rule for v in violations] == ["R15"], violations


@pytest.mark.parametrize("relpath", PG_FILES)
@pytest.mark.parametrize(
    "source",
    [
        "from pyqtgraph import ScatterPlotItem",
        "from pyqtgraph import DateAxisItem as Dates",
        "from pyqtgraph.graphicsItems.PlotDataItem import PlotDataItem",
    ],
)
def test_r15_forbidden_imports_in_the_pg_modules(relpath: str, source: str) -> None:
    assert rules(relpath, source) == ["R15"]


@pytest.mark.parametrize(
    "source",
    [
        "vb.enableAutoRange(False)",
        "vb.disableAutoRange()",
        "box = pg.ViewBox(enableMenu=False)",
        "curve = pg.PlotCurveItem(x=x, y=y, name='series 1')",
        "legend.addItem(sample, name='series 1')",
        "self.setRange(xRange=x, yRange=y, padding=0)",
        "label = 'PlotDataItem, ScatterPlotItem and autoRange are never used'",
        "def note():\n    '''showGrid and setDownsampling stay unused.'''",
        "self.setObjectName('plotView')",
        "self.grid = GridLines(theme)",
    ],
)
def test_r15_allowed_plot_sources(source: str) -> None:
    for relpath in [*PLOT_FILES, *IMAGE_FILES]:
        assert rules(relpath, source) == []


#: pyqtgraph API the image view never uses (Milestone 5a, rule 49), as code and as imports.
IMAGE_FORBIDDEN_CODE = [
    "view = pg.ImageView()",
    "lut = pg.HistogramLUTItem(image=item)",
    "widget = pg.HistogramLUTWidget()",
    "bar = pg.ColorBarItem(values=(0, 1), colorMap=cmap)",
    "bar = ColorBarItem()",
    "item.setAutoDownsample(True)",
    "auto = item.setAutoDownsample",
    "getattr(item, 'setAutoDownsample')(True)",
    "item = pg.ImageItem(axisOrder='row-major', autoDownsample=True)",
    "item = pg.ImageItem(autoDownsample=False)",  # the default: never passed at all
    "flag = item.autoDownsample",
    "self.items['autoDownsample'] = getattr(self.item, 'autoDownsample')",
]
IMAGE_FORBIDDEN_IMPORTS = [
    "from pyqtgraph import ColorBarItem",
    "from pyqtgraph import ImageView as View",
    "from pyqtgraph.graphicsItems.HistogramLUTItem import HistogramLUTItem",
    "from pyqtgraph.widgets.HistogramLUTWidget import HistogramLUTWidget",
]


@pytest.mark.parametrize("relpath", IMAGE_FILES)
@pytest.mark.parametrize("source", IMAGE_FORBIDDEN_CODE)
def test_r15_forbidden_image_api_under_the_image_package(relpath: str, source: str) -> None:
    """Negative (rule 49): images are fed uint8 indices with a LUT and levels=None; no
    ImageView, histogram LUT, ColorBarItem or automatic downsampling [IM1]."""
    violations = found(relpath, source)
    assert [v.rule for v in violations] == ["R15"], violations
    assert "image view (rule 49" in violations[0].message


@pytest.mark.parametrize("source", IMAGE_FORBIDDEN_IMPORTS)
def test_r15_forbidden_image_imports_in_the_canvas(source: str) -> None:
    assert rules(CANVAS, source) == ["R15"]
    # elsewhere under tinyh5/ui/image/ the import also breaks R13 (no pyqtgraph there)
    assert sorted(rules(IMAGE_CONTROLLER, source)) == ["R13", "R15"]


@pytest.mark.parametrize(
    "source",
    [
        "item = pg.ImageItem(axisOrder='row-major')",
        "item.setImage(index, levels=None, lut=lut, autoLevels=False)",
        "box = TinyViewBox()\nbox.invertY(True)\nbox.setAspectLocked(True, 1.0)",
        "bar = pg.ImageItem(ramp, axisOrder='row-major')\nstrip = pg.ViewBox(enableMenu=False)",
        "label = 'ColorBarItem, ImageView and autoDownsample are never used'",
        "self.setObjectName('imageCanvas')",
        "item.setLookupTable(lut)",
    ],
)
def test_r15_allowed_image_sources(source: str) -> None:
    for relpath in IMAGE_FILES:
        assert rules(relpath, source) == [], relpath


def test_r15_image_names_stay_allowed_in_the_plot() -> None:
    """The density plot keeps its ColorBarItem (``ui/plot/items.py``): the image names are
    refused under tinyh5/ui/image/ only (contract 2.5)."""
    assert IMAGE_FORBIDDEN_NAMES.isdisjoint(PG_FORBIDDEN_NAMES)
    for source in IMAGE_FORBIDDEN_CODE:
        for relpath in PLOT_FILES:
            assert rules(relpath, source) == [], (relpath, source)
    for source in IMAGE_FORBIDDEN_IMPORTS:
        assert rules(PLOT + "items.py", source) == []


@pytest.mark.parametrize(
    "relpath",
    [
        UI,
        "tinyh5/ui/grid/view.py",
        SERVICES,
        CORE,
        "tinyh5/ui/plotx.py",
        "tinyh5/ui/imagex.py",
        STATS_PANE,
        "tinyh5/ui/export/dialog.py",
        "tinyh5/services/image_service.py",
    ],
)
def test_r15_applies_under_the_plot_and_image_packages_only(relpath: str) -> None:
    source = (
        "self.vb.autoRange()\nbox = ViewBox(name='x')\nitem = ScatterPlotItem()\n"
        "bar = ColorBarItem()\nitem = ImageItem(autoDownsample=True)\nview = ImageView()\n"
    )
    assert "R15" not in rules(relpath, source)


def test_m4_rules_on_a_synthetic_plot_package(tmp_path: Path) -> None:
    """R4, R13, R14 and R15 through check_tree (relative imports resolved per file)."""
    files = {
        "tinyh5/__init__.py": "",
        "tinyh5/core/decimate.py": "import numpy as np\nfrom .util import MiB\n",
        "tinyh5/core/stats.py": "import mmap\nfrom .decimate import FACTOR\n",
        "tinyh5/core/pyramidfile.py": "import os\n\ndef head(fd):\n    return os.read(fd, 8)\n",
        "tinyh5/ui/plot/__init__.py": "",
        "tinyh5/ui/plot/runtime.py": "def load():\n    import pyqtgraph as pg\n    return pg\n",
        "tinyh5/ui/plot/view.py": "import pyqtgraph as pg\nfrom .items import SeriesCurve\n",
        "tinyh5/ui/plot/items.py": "import pyqtgraph as pg\nx = pg.ScatterPlotItem()\n",
        "tinyh5/ui/plot/panel.py": (
            "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    from .view import PlotView\n"
            "\ndef build():\n    from .view import PlotView\n    return PlotView\n"
        ),
        "tinyh5/ui/plot/controller.py": "from .view import PlotView\n",
        "tinyh5/ui/plot/export.py": "from pyqtgraph import exporters\n",
    }
    for relpath, content in files.items():
        _write(tmp_path, relpath, content)
    summary = [(v.path, v.line, v.rule) for v in check_tree(tmp_path)]
    assert summary == [
        ("tinyh5/core/stats.py", 1, "R14"),
        ("tinyh5/ui/plot/controller.py", 1, "R13"),
        ("tinyh5/ui/plot/export.py", 1, "R13"),
        ("tinyh5/ui/plot/items.py", 2, "R15"),
    ]


# -- R16: numpy.lib.format in one module, no whole-array files (Milestone 5a) ---------------

EXPORT_JOBS = "tinyh5/services/export_jobs.py"
EXPORT_SERVICE = "tinyh5/services/export_service.py"
IMAGE_JOBS = "tinyh5/services/image_jobs.py"
NPY_FORMAT_USES = [
    "from numpy.lib import format",
    "from numpy.lib import format as npy",
    "import numpy.lib.format",
    "import numpy.lib.format as fmt",
    "from numpy.lib.format import write_array_header_2_0, MAGIC_PREFIX",
    "import numpy as np\nheader = np.lib.format.header_data_from_array_1_0(a)",
    "import numpy\nmagic = numpy.lib.format.magic(1, 0)",
    "from numpy import lib\nwriter = lib.format.write_array_header_1_0",
    "import numpy as np\nmodule = getattr(np.lib, 'format')",
    "import importlib\nnpy = importlib.import_module('numpy.lib.format')",
    "if TYPE_CHECKING:\n    from numpy.lib import format",
    "def header(d):\n    from numpy.lib import format\n    return format.magic(1, 0)",
]
WHOLE_ARRAY_FILES = [
    "import numpy as np\nnp.save(path, values)",
    "import numpy as np\nnp.savez(path, a=values)",
    "import numpy as np\nnp.savez_compressed(path, a=values)",
    "import numpy as np\nnp.savetxt(path, values, delimiter=',')",
    "import numpy as np\nvalues = np.load(path)",
    "import numpy\nvalues = numpy.load(path, allow_pickle=False)",
    "from numpy import save",
    "from numpy import load as npload",
    "import numpy as np\nwrite = getattr(np, 'savetxt')",
    "values.tofile(f)",
    "self.band.tofile(handle)",
    "getattr(values, 'tofile')(f)",
    "dump = np.asarray(values).tofile",
]


@pytest.mark.parametrize("source", NPY_FORMAT_USES)
def test_r16_export_jobs_may_use_numpy_lib_format(source: str) -> None:
    """Positive: ``from numpy.lib import format`` (and the other spellings) in
    ``services/export_jobs.py``, the NPY header writer (rule 54)."""
    assert rules(EXPORT_JOBS, source) == []


@pytest.mark.parametrize(
    "relpath",
    [EXPORT_SERVICE, IMAGE_JOBS, SERVICES, UI, CORE, SLICER, "tinyh5/ui/export/dialog.py", TOP],
)
@pytest.mark.parametrize("source", NPY_FORMAT_USES)
def test_r16_numpy_lib_format_elsewhere_is_refused(relpath: str, source: str) -> None:
    """Negative: the same import in ``export_service.py`` and every other module."""
    violations = found(relpath, source)
    assert [v.rule for v in violations] == ["R16"], violations
    assert violations[0].message.startswith(
        "numpy.lib.format is used only by tinyh5/services/export_jobs.py"
    )


@pytest.mark.parametrize(
    "relpath", [EXPORT_JOBS, EXPORT_SERVICE, IMAGE_JOBS, UI, CORE, SLICER, CANVAS, TOP]
)
@pytest.mark.parametrize("source", WHOLE_ARRAY_FILES)
def test_r16_whole_array_files_are_refused_everywhere(relpath: str, source: str) -> None:
    """Negative: ``np.save(...)`` in ``export_jobs.py``, ``arr.tofile(f)`` in
    ``image_jobs.py``, and every other whole-array reader or writer anywhere under tinyh5/."""
    violations = found(relpath, source)
    assert [v.rule for v in violations] == ["R16"], violations
    assert "reads or writes a whole array at once" in violations[0].message


def test_r16_a_chained_reference_is_reported_once() -> None:
    source = (
        "import numpy as np\n\ndef head(f, d):\n    np.lib.format.write_array_header_1_0(f, d)\n"
    )
    (violation,) = found(EXPORT_SERVICE, source)
    assert (violation.line, violation.rule) == (4, "R16")
    assert violation.message.endswith("`np.lib.format`")
    (save,) = found(EXPORT_JOBS, "import numpy as np\nnp.save(f, np.lib.format.magic(1, 0))\n")
    assert save.message == (
        "numpy.save reads or writes a whole array at once; values leave TinyH5 only through the "
        "export's bounded steps in tinyh5/services/export_jobs.py (rule 54): `np.save`"
    )


@pytest.mark.parametrize(
    "source",
    [
        "import numpy as np\nvalues = np.frombuffer(data, dtype='<f8')",
        "handle.write(band.tobytes())",
        "handle.write(memoryview(band).cast('B'))",
        "import numpy as np\nview = np.lib.stride_tricks.sliding_window_view(a, 3)",
        "from numpy.lib import stride_tricks",
        "import json\nstate = json.load(f)",
        "self.load(path)",
        "rows = values.tolist()",
        "name = 'np.save and np.lib.format are not used here'",
        "import numpy as np\nfmt = np.format_float_positional(1.5)",
        "from numpy.lib.recfunctions import structured_to_unstructured",
    ],
)
def test_r16_allowed_sources(source: str) -> None:
    for relpath in (EXPORT_JOBS, EXPORT_SERVICE, IMAGE_JOBS, UI, CORE):
        assert "R16" not in rules(relpath, source), (relpath, source)


@pytest.mark.parametrize("relpath", ["tests/test_x.py", "scripts/measure_m5a.py"])
def test_r16_applies_under_tinyh5_only(relpath: str) -> None:
    source = "import numpy as np\nfrom numpy.lib import format\nnp.save(p, a)\na.tofile(f)\n"
    assert rules(relpath, source) == []


def test_m5a_rules_on_a_synthetic_package(tmp_path: Path) -> None:
    """R5, R6, R13, R14, R15 and R16 of Milestone 5a through check_tree (relative imports
    resolved per file)."""
    files = {
        "tinyh5/__init__.py": "",
        "tinyh5/core/imaging.py": (
            "import numpy as np\nfrom .stats import Moments\nfrom .slicer import PlaneTiles\n"
        ),
        "tinyh5/core/stats.py": "import numpy as np\n",
        "tinyh5/ui/image/__init__.py": "",
        "tinyh5/ui/image/canvas.py": (
            "import pyqtgraph as pg\nfrom ..plot.viewbox import TinyViewBox\n"
            "bar = pg.ColorBarItem()\n"
        ),
        "tinyh5/ui/image/colormaps.py": "import numpy as np\nimport pyqtgraph as pg\n",
        "tinyh5/ui/image/panel.py": (
            "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n"
            "    from .canvas import ImageCanvas\n\n"
            "def build():\n    from .canvas import ImageCanvas\n    return ImageCanvas\n"
        ),
        "tinyh5/ui/image/controller.py": (
            "from tinyh5.core.imaging import map_to_index\nfrom .canvas import ImageCanvas\n"
        ),
        "tinyh5/ui/image/model.py": "from tinyh5.core.imaging import plane_tiles\n",
        "tinyh5/ui/plot/__init__.py": "",
        "tinyh5/ui/plot/viewbox.py": "import pyqtgraph as pg\n",
        "tinyh5/ui/plot/items.py": "import pyqtgraph as pg\nbar = pg.ColorBarItem()\n",
        "tinyh5/ui/stats/pane.py": "import pyqtgraph\n",
        "tinyh5/services/image_types.py": "from PySide6.QtCore import QObject\n",
        "tinyh5/services/image_jobs.py": "def dump(values, f):\n    values.tofile(f)\n",
        "tinyh5/services/export_jobs.py": (
            "from numpy.lib import format\nimport numpy as np\n\ndef f(a, out):\n"
            "    np.save(out, a)\n"
        ),
        "tinyh5/services/export_service.py": (
            "from PySide6.QtCore import QObject\nfrom numpy.lib import format\n"
        ),
    }
    for relpath, content in files.items():
        _write(tmp_path, relpath, content)
    summary = [(v.path, v.line, v.rule) for v in check_tree(tmp_path)]
    assert summary == [
        ("tinyh5/core/imaging.py", 3, "R14"),
        ("tinyh5/services/export_jobs.py", 5, "R16"),
        ("tinyh5/services/export_service.py", 2, "R16"),
        ("tinyh5/services/image_jobs.py", 2, "R16"),
        ("tinyh5/services/image_types.py", 1, "R6"),
        ("tinyh5/ui/image/canvas.py", 3, "R15"),
        ("tinyh5/ui/image/colormaps.py", 2, "R13"),
        ("tinyh5/ui/image/controller.py", 2, "R13"),
        ("tinyh5/ui/image/model.py", 1, "R5"),
        ("tinyh5/ui/stats/pane.py", 1, "R13"),
    ]


def _override(options: dict[str, Any], module: str) -> dict[str, Any]:
    """The mypy override section of pyproject.toml whose module list names ``module``."""
    for section in options["tool"]["mypy"]["overrides"]:
        modules = section["module"]
        if module in ([modules] if isinstance(modules, str) else modules):
            result: dict[str, Any] = section
            return result
    raise AssertionError(f"no mypy override names {module}")


def test_mypy_overrides_of_the_m5a_modules() -> None:
    """Contract 2.5: ``tinyh5.ui.image.*`` gets the plot's override (subclassing pyqtgraph's
    classes allowed), and the three Qt services of 5a join the Qt-services relaxations; the
    Qt-free 5a services stay fully strict (no override names them)."""
    options = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text("utf-8"))
    plot = _override(options, "tinyh5.ui.plot.*")
    image = _override(options, "tinyh5.ui.image.*")
    assert image is plot
    assert image["disallow_subclassing_any"] is False
    qt_services = _override(options, "tinyh5.services.plot_service")
    for name in ("image_service", "stats_service", "export_service"):
        assert _override(options, f"tinyh5.services.{name}") is qt_services
    assert set(qt_services) - {"module"} == set(plot) - {"module", "disallow_subclassing_any"}
    assert all(value is False for key, value in qt_services.items() if key != "module")
    named = {
        module
        for section in options["tool"]["mypy"]["overrides"]
        for module in (
            [section["module"]] if isinstance(section["module"], str) else section["module"]
        )
    }
    for relpath in sorted(QT_FREE_SERVICES):
        assert module_name(relpath) not in named, relpath


def test_pure_modules_include_imaging() -> None:
    assert "tinyh5/core/imaging.py" in PURE_RELPATHS
    assert {"tinyh5/core/decimate.py", "tinyh5/core/stats.py"} < PURE_RELPATHS


# -- Milestone 5b (contract 2.5): R4 in the non-readers, R5, R6, R14's adapters, R17 -------------

TABLES = "tinyh5/core/tables.py"
LINKWALK = "tinyh5/core/linkwalk.py"
NON_READERS = [TABLES, LINKWALK]
#: Value reads refused in ``core/tables.py`` and ``core/linkwalk.py`` (rule 64): the contract's
#: negatives (``dset[...]`` in tables.py, ``h5d.DatasetID.read`` in linkwalk.py) and the other
#: spellings of 2.5's list (``[...]``, ``read_direct``, ``.read(``, ``astype``).
NON_READER_READS = [
    "values = dset[...]",
    "def rows(dset):\n    return dset[...]",
    "out = self._dset[...]",
    "first = group['table'][...]",
    "values = dset.astype('f8')[0:10]",
    "conv = dset.astype",
    "getattr(dset, 'astype')('<i8')",
    "from h5py import h5d\nh5d.DatasetID.read(obj, mspace, fspace, buf)",
    "import h5py\nh5py.h5d.DatasetID.read(obj, mspace, fspace, buf)",
    "dset.read_direct(out)",
    "dset.id.read(mspace, fspace, buf)",
    "obj = _open_typed(fid, b'/x', kind)\nobj.read(h5s.ALL, h5s.ALL, buf)",
    "def f(dset_id, buf):\n    dset_id.read(h5s.ALL, h5s.ALL, buf)",
]
#: What the two modules may do: read attributes (``h5a``) as ``nodeinfo`` does, read values
#: through the Slicer (the contract's positive), and index Python and NumPy objects.
NON_READER_CLEAN = [
    "def read_table(slicer, handle, plan, part, request):\n    return slicer.read(handle, request)",
    "def estimate(slicer, handle, path):\n    return slicer.vlen_estimate(handle, path, None)",
    "import h5py\naid = h5py.h5a.open(oid, b'kind')\naid.read(buf)",
    "def text(aid, buf):\n    aid.read(buf)\n    return buf[()]",
    "out[...] = values",
    "out['b2'][...] = block[:, 1]",
    "column = values[..., 0]",
    "rows = shape[0]",
    "kind = attrs['kind']",
    "names = list(children)[:10]",
    "import numpy as np\nview = np.asarray(result.values, dtype='<f8')",
    "kind = info.dtype.kind",
    "import h5py\ninfo = h5py.h5g.get_objinfo(gid, name, follow_link=False)",
]


@pytest.mark.parametrize("relpath", NON_READERS)
@pytest.mark.parametrize("source", NON_READER_READS)
def test_r4_the_non_readers_read_no_values(relpath: str, source: str) -> None:
    """Rule 64 / 2.5 R4: ``core/tables.py`` reads values only through ``Slicer.read`` and
    ``core/linkwalk.py`` reads none; any h5py value read there is refused."""
    violations = found(relpath, source)
    assert violations, source
    assert {v.rule for v in violations} == {"R4"}, violations
    assert all("slicer" in v.message.lower() for v in violations), violations


@pytest.mark.parametrize("relpath", NON_READERS)
@pytest.mark.parametrize("source", NON_READER_CLEAN)
def test_r4_the_non_readers_may_read_attributes_and_use_the_slicer(
    relpath: str, source: str
) -> None:
    assert rules(relpath, source) == []


def test_r4_non_reader_rules_apply_to_those_two_modules_only() -> None:
    """``x[...]`` and ``.astype`` stay allowed in every other module (NumPy idioms there); the
    Slicer may read anything."""
    assert frozenset(NON_READERS) == NON_READER_RELPATHS
    source = "view = arr[...]\nvalues = arr.astype('f8')\n"
    for relpath in (CORE, SLICER, "tinyh5/core/decimate.py", ADAPTERS, SERVICES, UI):
        assert rules(relpath, source) == [], relpath
    for relpath in NON_READERS:
        assert [(v.line, v.rule) for v in found(relpath, source)] == [(1, "R4"), (2, "R4")]
    (message,) = [v.message for v in found(TABLES, "values = dset[...]\n")]
    assert message == (
        "[...] may read h5py values, and tinyh5/core/tables.py reads none: values come through "
        "Slicer.read (tinyh5/core/slicer.py): `dset[...]`"
    )


UI_TO_5B_CORE = [
    "from tinyh5.core.linkwalk import WalkState",
    "import tinyh5.core.linkwalk",
    "from tinyh5.core import linkwalk as lw",
    "from tinyh5.core.linkwalk import start_walk, walk_step",
    "from tinyh5.core.linkwalk import LinkEvent as Event",
    "from tinyh5.core import tables",
    "from tinyh5.core.tables import inspect_table",
    "from tinyh5.core.tables import read_table as rt",
    "import importlib\nimportlib.import_module('tinyh5.core.tables')",
    "if TYPE_CHECKING:\n    from tinyh5.core.tables import SlicerLike",
    "def lazy():\n    from tinyh5.core.linkwalk import walk_step\n    return walk_step",
    "from tinyh5.core import slicer\nslicer.read_table",
]


@pytest.mark.parametrize(
    "source",
    ["from ..core.linkwalk import LinkEvent", "from ..core import tables", "from .. import core"],
)
def test_r5_relative_imports_of_the_5b_core_modules(source: str) -> None:
    """Two dots from ``tinyh5/ui/models.py`` reach ``tinyh5.core``; from a nested UI package
    they need three."""
    expected = [] if source == "from .. import core" else ["R5"]
    assert rules(UI, source) == expected
    nested = source.replace("..", "...", 1)
    assert rules("tinyh5/ui/search/pane.py", nested) == expected


@pytest.mark.parametrize("relpath", [UI, "tinyh5/ui/search/pane.py", "tinyh5/ui/palette/popup.py"])
@pytest.mark.parametrize("source", UI_TO_5B_CORE)
def test_r5_the_ui_never_reaches_the_walk_or_the_table_reader(relpath: str, source: str) -> None:
    violations = found(relpath, source)
    assert violations, source
    assert {v.rule for v in violations} == {"R5"}, violations


def test_r5_lists_the_5b_names_and_modules() -> None:
    assert {"walk_step", "start_walk", "inspect_table", "read_table"} <= UI_FORBIDDEN_CORE_NAMES
    assert {"tinyh5.core.linkwalk", "tinyh5.core.tables"} <= UI_FORBIDDEN_CORE_MODULES
    assert "tinyh5.core.adapters" not in UI_FORBIDDEN_CORE_MODULES
    (function,) = found(UI, "from tinyh5.core.nodeinfo import walk_step\n")
    assert function.message.startswith("the UI must not call core's walk_step")


@pytest.mark.parametrize(
    "source",
    [
        "from tinyh5.core.adapters import TablePlan, table_target, split_target",
        "from tinyh5.core import adapters\ntarget = adapters.table_target('/fixed')",
        "from ..core.adapters import TABLE_SEP, is_table_target",
        "import tinyh5.core.adapters as ad\nnames = ad.coordinate_names('time lat lon')",
        "from tinyh5.services.tables import column_ref, scale_ref, table_label",
        "self.search.start(file_id, query)",
        "self.port.walk_step()",  # an attribute of another object, not core's
    ],
)
def test_r5_the_ui_may_use_the_pure_adapters(source: str) -> None:
    """``core/adapters.py`` is pure (2.5): the UI may import its records and helpers."""
    for relpath in (UI, "tinyh5/ui/grid/controller.py", "tinyh5/ui/center/summary.py"):
        assert rules(relpath, source) == [], relpath


M5B_QT_FREE = [
    f"tinyh5/services/{name}.py"
    for name in ("search_types", "search_scan", "fuzzy", "palette_types", "preferences", "tables")
]


@pytest.mark.parametrize("relpath", M5B_QT_FREE)
def test_r6_the_m5b_services_stay_qt_free(relpath: str) -> None:
    """Contract 2.5: the search records and scan (the worker runs them), the palette's fuzzy
    matching and records, the preferences and the table helpers import no Qt."""
    assert relpath in QT_FREE_SERVICES
    assert rules(relpath, "from PySide6.QtCore import QObject\n") == ["R6"]
    assert rules(relpath, "if TYPE_CHECKING:\n    from PySide6.QtCore import Signal\n") == ["R6"]
    assert sorted(rules(relpath, "import pyqtgraph as pg\n")) == ["R13", "R6"]
    clean = (
        "from tinyh5.core.adapters import TablePlan\n"
        "from tinyh5.services.plot_types import ColumnRef\n"
        "from tinyh5.services.preferences import budget_bounds\n"
    )
    assert rules(relpath, clean) == []
    assert rules("tinyh5/services/search_service.py", "from PySide6.QtCore import QObject\n") == []


@pytest.mark.parametrize(
    "source",
    [
        "from tinyh5.core.dtypes import DtypeInfo",
        "if TYPE_CHECKING:\n    from tinyh5.core.dtypes import DtypeInfo",
        "import typing\nif typing.TYPE_CHECKING:\n    from tinyh5.core import dtypes",
        "if TYPE_CHECKING:\n    from .dtypes import DtypeInfo",
        "if TYPE_CHECKING:\n    import tinyh5.core.dtypes",
        "import h5py",
        "if TYPE_CHECKING:\n    from h5py import Dataset",
        "from tinyh5.core.nodeinfo import NodeInfo",
        "from tinyh5.core.slicer import ReadRequest",
        "from . import tables",
    ],
)
def test_r14_the_adapters_name_no_h5py_module(source: str) -> None:
    """Contract 2.5 R14 / M5: ``core/adapters.py`` is pure, so a child's type reaches it as the
    plain ``ChildType`` (built by ``core/tables.py``); importing ``tinyh5.core.dtypes`` (an h5py
    module) is a violation even under ``TYPE_CHECKING``."""
    violations = found(ADAPTERS, source)
    assert [v.rule for v in violations] == ["R14"], violations
    assert "is a pure module" in violations[0].message
    assert ADAPTERS in PURE_RELPATHS


def test_r14_the_adapters_may_use_the_pure_imports() -> None:
    source = (
        "from __future__ import annotations\nimport re\nfrom collections.abc import Mapping\n"
        "from dataclasses import dataclass, field\nfrom typing import Any, Final, Literal\n"
        "import numpy as np\nfrom tinyh5.core.errors import TinyH5Error\n"
        "from tinyh5.core.util import MiB\nfrom .stats import ColumnStats\n"
    )
    assert rules(ADAPTERS, source) == []


UNPICKLING_IMPORTS = [
    "import pandas as pd",
    "import pandas",
    "from pandas import read_hdf",
    "import pandas.io.pytables",
    "from tables import File",
    "import tables",
    "import tables as tb",
    "import pickletools",
    "from copyreg import dispatch_table",
    "import shelve",
    "import marshal",
    "from marshal import loads",
    "import dill",
    "import joblib",
    "import importlib\nimportlib.import_module('pandas')",
    "if TYPE_CHECKING:\n    import pandas as pd",
    "def lazy():\n    import tables\n    return tables",
]
PICKLE_IMPORTS = [
    "import pickle",
    "import pickle as p",
    "from pickle import PicklingError",
    "import _pickle",
    "import importlib\nimportlib.import_module('pickle')",
]
PICKLE_LOADS = [
    "import pickle\nvalue = pickle.loads(raw)",
    "import pickle\nvalue = pickle.load(f)",
    "import pickle\nreader = pickle.Unpickler(f)",
    "import pickle\nreader = pickle._Unpickler(f)",
    "import pickle as p\nvalue = p.loads(raw)",
    "import pickle\nloader = getattr(pickle, 'loads')",
    "import _pickle\nvalue = _pickle.loads(raw)",
]


@pytest.mark.parametrize(
    "relpath",
    [ADAPTERS, TABLES, "tinyh5/services/codegen.py", "tinyh5/services/tables.py", UI, TOP, CORE],
)
@pytest.mark.parametrize("source", UNPICKLING_IMPORTS)
def test_r17_pandas_tables_and_unpicklers_are_never_imported(relpath: str, source: str) -> None:
    """Rule 63: the contract's negatives (``import pandas as pd`` in ``services/codegen.py``,
    whose snippet is a string, and ``from tables import File`` in ``core/tables.py``) and the
    other modules and spellings."""
    violations = [v for v in found(relpath, source) if v.rule != "R14"]  # R14 in a pure module
    assert [v.rule for v in violations] == ["R17"], violations
    assert "is never imported under tinyh5/" in violations[0].message


@pytest.mark.parametrize("relpath", [ADAPTERS, CORE, SERVICES, "tinyh5/services/worker_client.py"])
@pytest.mark.parametrize("source", PICKLE_IMPORTS)
def test_r17_pickle_is_imported_by_the_worker_only(relpath: str, source: str) -> None:
    violations = [v for v in found(relpath, source) if v.rule != "R14"]
    assert [v.rule for v in violations] == ["R17"], violations
    assert f"is imported only by {PICKLE_RELPATH}" in violations[0].message
    assert rules(PICKLE_RELPATH, source) == []


def test_r17_the_worker_may_import_pickle_for_its_exception_types() -> None:
    """The contract's positive: ``import pickle`` + ``pickle.PicklingError`` in
    ``services/worker_main.py`` (sends that cannot be pickled)."""
    source = (
        "import pickle\n\ndef send(conn, msg):\n    try:\n        conn.send(msg)\n"
        "    except (pickle.PicklingError, TypeError):\n        pass\n"
        "data = pickle.dumps(1, protocol=pickle.HIGHEST_PROTOCOL)\n"
    )
    assert rules(PICKLE_RELPATH, source) == []


@pytest.mark.parametrize("relpath", [PICKLE_RELPATH, ADAPTERS, SERVICES, UI])
@pytest.mark.parametrize("source", PICKLE_LOADS)
def test_r17_pickle_loaders_are_never_referenced(relpath: str, source: str) -> None:
    """The contract's negative ``pickle.loads(raw)`` in ``core/adapters.py``, and every loader
    everywhere, the worker included."""
    violations = [v for v in found(relpath, source) if v.rule == "R17"]
    loaders = [v for v in violations if "unpickles" in v.message]
    assert loaders, (relpath, source, violations)
    assert all(v.line == len(source.splitlines()) for v in loaders), loaders
    assert {v.rule for v in found(relpath, source)} <= {"R17", "R14"}


@pytest.mark.parametrize(
    "source",
    [
        "import numpy as np\nvalues = np.load(f, allow_pickle=True)",
        "import numpy as np\nnp.lib.format.read_array(f, allow_pickle=True)",
    ],
)
@pytest.mark.parametrize("relpath", [ADAPTERS, CORE, SERVICES, EXPORT_JOBS, UI, TOP])
def test_r17_allow_pickle_true_is_refused_anywhere(relpath: str, source: str) -> None:
    """The contract's negative ``np.load(f, allow_pickle=True)`` anywhere (also R16)."""
    violations = found(relpath, source)
    r17 = [v for v in violations if v.rule == "R17"]
    assert len(r17) == 1, violations
    assert r17[0].message.startswith("allow_pickle= lets NumPy unpickle object arrays")
    assert {v.rule for v in violations} <= {"R14", "R16", "R17"}


@pytest.mark.parametrize(
    "source",
    [
        "x = reader(f, allow_pickle=flag)",
        "x = reader(f, allow_pickle=1)",
        "x = reader(f, allow_pickle=not strict)",
    ],
)
def test_r17_allow_pickle_must_be_the_constant_false(source: str) -> None:
    assert rules(SERVICES, source) == ["R17"]
    assert rules(SERVICES, "x = reader(f, allow_pickle=False)") == []


@pytest.mark.parametrize(
    "source",
    [
        "from tinyh5.core import tables",
        "from tinyh5.core.tables import inspect_table, read_table",
        "from . import tables",
        "from .tables import table_node_info",
        "import tinyh5.services.tables as tables",
        "from tinyh5.services.tables import pandas_snippet",
        "SNIPPET = 'import pandas as pd\\ndf = pd.read_hdf(path, key)'",
        "kind = 'pickled'\nnote = 'pickle.loads is never called'",
        "import json\nstate = json.loads(text)",
        "import multiprocessing\nctx = multiprocessing.get_context('spawn')",
        "self.loads(raw)",
        "value = cache.load(key)",
        "import numpy as np\nvalues = np.frombuffer(raw, dtype='<f8')",
    ],
)
def test_r17_allowed_sources(source: str) -> None:
    """TinyH5's own ``tables`` modules, snippets that name pandas as text, and other ``load``
    methods are not unpickling."""
    for relpath in ("tinyh5/core/slicer.py", "tinyh5/services/grid_jobs.py", "tinyh5/core/x.py"):
        assert "R17" not in rules(relpath, source), (relpath, source)


@pytest.mark.parametrize("relpath", ["tests/test_x.py", "scripts/fixturegen/pandas_store.py"])
def test_r17_applies_under_tinyh5_only(relpath: str) -> None:
    """The fixtures' pandas child and the tests may import pandas and pickle (13 L-9)."""
    source = "import pandas as pd\nimport pickle\nvalue = pickle.loads(raw)\n"
    assert rules(relpath, source) == []


def test_r17_lists_the_documented_modules() -> None:
    expected = {"pandas", "tables", "pickletools", "copyreg", "shelve", "marshal", "dill", "joblib"}
    assert frozenset(expected) == UNPICKLING_MODULES
    assert PICKLE_RELPATH == "tinyh5/services/worker_main.py"


def test_m5b_rules_on_a_synthetic_package(tmp_path: Path) -> None:
    """R4, R5, R6, R14 and R17 of Milestone 5b through check_tree (relative imports resolved
    per file): each module's first violation, by line."""
    files = {
        "tinyh5/__init__.py": "",
        "tinyh5/core/__init__.py": "",
        "tinyh5/core/adapters.py": (
            "from typing import TYPE_CHECKING\nimport numpy as np\nif TYPE_CHECKING:\n"
            "    from .dtypes import DtypeInfo\n\ndef decode(raw):\n    import pickle\n"
            "    return pickle.loads(raw)\n"
        ),
        "tinyh5/core/tables.py": (
            "from tables import File\nfrom .adapters import decode\n\n"
            "def read(slicer, handle, request, dset):\n    rows = dset[...]\n"
            "    return slicer.read(handle, request)\n"
        ),
        "tinyh5/core/linkwalk.py": (
            "import h5py\nfrom h5py import h5d\n\ndef walk(obj, aid, buf):\n"
            "    aid.read(buf)\n    h5d.DatasetID.read(obj, 0, 0, buf)\n"
        ),
        "tinyh5/services/__init__.py": "",
        "tinyh5/services/fuzzy.py": "from PySide6.QtCore import QTimer\n",
        "tinyh5/services/codegen.py": "import pandas as pd\nSNIPPET = 'import pandas as pd'\n",
        "tinyh5/services/worker_main.py": (
            "import pickle\nERRORS = (pickle.PicklingError, TypeError)\n"
        ),
        "tinyh5/services/tables.py": "from tinyh5.core.adapters import TablePlan\n",
        "tinyh5/ui/__init__.py": "",
        "tinyh5/ui/search/pane.py": (
            "from tinyh5.core.adapters import table_target\nfrom tinyh5.core import linkwalk\n"
        ),
        "tinyh5/ui/palette/sources.py": "import numpy as np\nnp.load(f, allow_pickle=True)\n",
    }
    for relpath, content in files.items():
        _write(tmp_path, relpath, content)
    summary = [(v.path, v.line, v.rule) for v in check_tree(tmp_path)]
    assert summary == [
        ("tinyh5/core/adapters.py", 4, "R14"),
        ("tinyh5/core/adapters.py", 7, "R17"),  # pickle is the standard library's: R14 allows it
        ("tinyh5/core/adapters.py", 8, "R17"),
        ("tinyh5/core/linkwalk.py", 6, "R4"),
        ("tinyh5/core/tables.py", 1, "R17"),
        ("tinyh5/core/tables.py", 5, "R4"),
        ("tinyh5/services/codegen.py", 1, "R17"),
        ("tinyh5/services/fuzzy.py", 1, "R6"),
        ("tinyh5/ui/palette/sources.py", 2, "R16"),
        ("tinyh5/ui/palette/sources.py", 2, "R17"),
        ("tinyh5/ui/search/pane.py", 2, "R5"),
    ]


def test_mypy_overrides_of_the_m5b_modules() -> None:
    """Contract 2.5: ``tinyh5.services.search_service`` (a QObject) joins the Qt-services
    relaxations; ``tinyh5.ui.search.*``, ``tinyh5.ui.palette.*`` and ``tinyh5.ui.settings.*`` get
    the UI's (no ``disallow_subclassing_any`` change: no pyqtgraph there); the six Qt-free 5b
    services stay fully strict (no override names them)."""
    options = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text("utf-8"))
    qt_services = _override(options, "tinyh5.services.plot_service")
    assert _override(options, "tinyh5.services.search_service") is qt_services
    ui = _override(options, "tinyh5.ui.*")
    for package in ("search", "palette", "settings"):
        section = _override(options, f"tinyh5.ui.{package}.*")
        assert section is ui, package
        assert "disallow_subclassing_any" not in section
    named = {
        module
        for section in options["tool"]["mypy"]["overrides"]
        for module in (
            [section["module"]] if isinstance(section["module"], str) else section["module"]
        )
    }
    for relpath in M5B_QT_FREE:
        assert module_name(relpath) not in named, relpath


def test_pure_modules_include_the_adapters() -> None:
    assert ADAPTERS in PURE_RELPATHS
    assert {"tinyh5/core/decimate.py", "tinyh5/core/stats.py", IMAGING} < PURE_RELPATHS


# -- Milestone 6 (contract 2.7): R6's two modules, R18, the self-test module -------------------

M6_QT_FREE = ["tinyh5/services/associations.py", "tinyh5/services/desktop_integration.py"]
SELFTEST = "tinyh5/selftest.py"


@pytest.mark.parametrize("relpath", M6_QT_FREE)
def test_r6_the_m6_services_stay_qt_free(relpath: str) -> None:
    """Contract 2.7: the file-type table (``ship.meta`` reads it by path, stdlib only) and the
    AppImage's desktop integration (it runs before Qt) import no Qt."""
    assert relpath in QT_FREE_SERVICES
    assert rules(relpath, "from PySide6.QtCore import QObject\n") == ["R6"]
    assert rules(relpath, "if TYPE_CHECKING:\n    from PySide6.QtCore import Signal\n") == ["R6"]
    assert sorted(rules(relpath, "import pyqtgraph as pg\n")) == ["R13", "R6"]
    clean = (
        "import subprocess\nfrom dataclasses import dataclass\n"
        "from tinyh5.services import runtime\nenv = runtime.external_environ()\n"
    )
    assert rules(relpath, clean) == []


R18_SOURCES = [
    ("import sys\nfrozen = sys.frozen\n", 2),
    ("import sys\nfrozen = getattr(sys, 'frozen', False)\n", 2),
    ("import sys\nroot = getattr(sys, '_MEIPASS')\n", 2),
    ("import sys\nif hasattr(sys, '_MEIPASS'):\n    pass\n", 2),
    ("import sys\nroot = sys._MEIPASS\n", 2),
    ("import sys as s\n\ndef f():\n    return s.frozen\n", 4),
    ("from sys import frozen\n", 1),
    ("from sys import _MEIPASS as root\n", 1),
    ("import importlib\nm = importlib.import_module('sys')\nimport sys\nx = sys.frozen\n", 4),
    ("if TYPE_CHECKING:\n    import sys\n    x = sys.frozen\n", 3),
]


@pytest.mark.parametrize(("source", "line"), R18_SOURCES)
@pytest.mark.parametrize(
    "relpath",
    [UI, SERVICES, TOP, "tinyh5/__init__.py", "tinyh5/app.py", SELFTEST, CORE, M6_QT_FREE[1]],
)
def test_r18_frozen_facts_outside_runtime_are_refused(relpath: str, source: str, line: int) -> None:
    """Rule 77: ``sys.frozen`` and ``sys._MEIPASS`` are read only by ``services/runtime.py``."""
    (violation,) = found(relpath, source)
    assert (violation.rule, violation.line) == ("R18", line)
    assert "runtime.is_frozen()" in violation.message
    assert "tinyh5/services/runtime.py" in violation.message


@pytest.mark.parametrize(("source", "line"), R18_SOURCES)
def test_r18_runtime_may_read_the_frozen_facts(source: str, line: int) -> None:
    assert line >= 1
    assert rules("tinyh5/services/runtime.py", source) == []


@pytest.mark.parametrize(
    "source",
    [
        "from tinyh5.services import runtime\nr = runtime.is_frozen() and runtime.bundle_root()\n",
        "from tinyh5.services.runtime import licenses_dir\nfolder = licenses_dir()\n",
        "import os\nx = os.frozen\n",  # another module's attribute of that name
        "x = getattr(options, 'frozen', False)\n",
        "frozen = True\n_MEIPASS = '/x'\n",  # plain names
        "from dataclasses import dataclass\n\n@dataclass(frozen=True)\nclass A:\n    x: int\n",
        "import sys\nfrozen = getattr(sys, name)\n",  # not a constant name
        "import sys\nx = sys.platform\ny = getattr(sys, 'orig_argv')\n",
        "import multiprocessing\nmultiprocessing.freeze_support()\n",
    ],
)
def test_r18_other_code_is_left_alone(source: str) -> None:
    for relpath in (UI, SERVICES, "tinyh5/app.py", SELFTEST):
        assert "R18" not in rules(relpath, source), (relpath, source)


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("import h5py\n", ["R1"]),
        ("from hdf5plugin import FILTERS\n", ["R1"]),
        ("import pyqtgraph as pg\n", ["R13"]),
        ("from tinyh5.ui.plot.view import PlotView\n", ["R13"]),
        ("import sys\nfrozen = getattr(sys, 'frozen', False)\n", ["R18"]),
        ("import pickle\n", ["R17"]),
        (
            (
                "from tinyh5.core import filters\n"
                "from tinyh5.services import runtime\n"
                "from tinyh5.ui.plot.runtime import WARM_MODULES\n"
                "ok = all(filters.filter_available(i) for i in filters.HDF5PLUGIN_IDS)\n"
                "frozen = runtime.is_frozen()\n"
            ),
            [],
        ),
    ],
)
def test_the_self_test_is_checked_like_the_app(source: str, expected: list[str]) -> None:
    """Contract 2.7: ``tinyh5/selftest.py`` is a top-level composition module like ``app.py``:
    it asks ``core.filters`` instead of importing h5py or hdf5plugin, renders through the plot
    panel instead of importing pyqtgraph, and asks ``runtime`` for the frozen facts."""
    assert sorted(rules(SELFTEST, source)) == expected
    assert sorted(rules("tinyh5/app.py", source)) == expected


def test_check_tree_finds_r18_through_a_synthetic_package(tmp_path: Path) -> None:
    _write(tmp_path, "tinyh5/__init__.py", "")
    _write(tmp_path, "tinyh5/services/__init__.py", "")
    _write(
        tmp_path,
        "tinyh5/services/runtime.py",
        "import sys\n\ndef is_frozen():\n    return bool(getattr(sys, 'frozen', False))\n",
    )
    _write(tmp_path, "tinyh5/selftest.py", "import sys\n\nFROZEN = hasattr(sys, '_MEIPASS')\n")
    _write(tmp_path, "tinyh5/ui/__init__.py", "")
    _write(tmp_path, "tinyh5/ui/about.py", "from sys import _MEIPASS\n")
    summary = [(v.path, v.line, v.rule) for v in check_tree(tmp_path)]
    assert summary == [
        ("tinyh5/selftest.py", 3, "R18"),
        ("tinyh5/ui/about.py", 1, "R18"),
    ]


def test_only_runtime_reads_the_frozen_facts_in_the_real_tree() -> None:
    """Rule 77 on the real tree: ``services/runtime.py`` does read the frozen facts (so the rule
    is not vacuous) and the checker finds no other reader under ``tinyh5/``."""
    runtime_text = (REPO_ROOT / "tinyh5/services/runtime.py").read_text(encoding="utf-8")
    assert 'getattr(sys, "frozen", False)' in runtime_text
    assert 'getattr(sys, "_MEIPASS", None)' in runtime_text
    assert [v for v in check_tree(REPO_ROOT) if v.rule == "R18"] == []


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


@pytest.mark.parametrize(
    ("value", "trials"), [(None, 100), ("", 100), ("  ", 100), ("300", 300), (" 7 ", 7), ("1", 1)]
)
def test_property_trials_reads_its_environment_variable(
    monkeypatch: pytest.MonkeyPatch, value: str | None, trials: int
) -> None:
    """Milestone 4 rule 36: seeded property tests run ``TINYH5_PROPERTY_TRIALS`` trials per case
    (default 100), read in one helper."""
    if value is None:
        monkeypatch.delenv(conftest.PROPERTY_TRIALS_ENV, raising=False)
    else:
        monkeypatch.setenv(conftest.PROPERTY_TRIALS_ENV, value)
    assert conftest.property_trials() == trials


@pytest.mark.parametrize("value", ["0", "-5", "abc", "1e3", "2.5", "+3", "١٢"])
def test_property_trials_refuses_other_values(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    monkeypatch.setenv(conftest.PROPERTY_TRIALS_ENV, value)
    with pytest.raises(ValueError, match="TINYH5_PROPERTY_TRIALS must be a positive integer"):
        conftest.property_trials()


def test_a_bad_property_trials_value_stops_the_session() -> None:
    """``pytest_configure`` turns a bad value into a usage error (exit code 4) before any test
    runs, so a typo never silently runs the default."""
    env = {**os.environ, conftest.PROPERTY_TRIALS_ENV: "many"}
    env.pop("PYTEST_ADDOPTS", None)
    command = [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "--co", "-q"]
    proc = subprocess.run(
        [*command, "tests/test_guard.py"],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    output = proc.stdout + proc.stderr
    assert proc.returncode == 4, output
    assert "TINYH5_PROPERTY_TRIALS must be a positive integer" in output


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
