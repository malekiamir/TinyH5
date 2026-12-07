"""Static half of the architecture guard: import direction and the read rule, checked on source.

``check_source(relpath, source)`` checks one module of the ``tinyh5`` package and
``check_tree(root)`` checks every ``tinyh5/**/*.py`` under a repository root. Both return
:class:`Violation` records; ``str(violation)`` is ``path:line: [rule] message``.

Rules (``relpath`` is relative to the repository root; backslashes are accepted):

* **R1** ``h5py`` and ``hdf5plugin`` are imported only under ``tinyh5/core/``.
* **R2** No Qt module (PySide6, shiboken6, PyQt5, PyQt6, qtpy, pyqtgraph, and the older
  PySide2, shiboken2, PyQt4) is imported under ``tinyh5/core/``.
* **R3** Layering: ``tinyh5.core`` never imports ``tinyh5.services`` or ``tinyh5.ui`` and
  ``tinyh5.services`` never imports ``tinyh5.ui`` (absolute or relative imports).
* **R4** Outside ``tinyh5/core/slicer.py``: no call to an attribute named ``read_direct``,
  ``read_direct_chunk``, ``fields`` or ``asstr`` (any reference to ``read_direct``,
  ``read_direct_chunk`` or ``asstr`` counts; ``fields`` only when called, because
  ``numpy.dtype.fields`` is metadata); no reference to ``_selector``, ``_fast_reader`` or
  ``h5py._selector``; no ``.id.read``; no ``.read`` on a name containing ``dsid`` or bound
  from ``<expr>.id`` / ``h5d.open(...)``; no reference to ``h5d.DatasetID.read``. Under
  ``tinyh5/core/``, where h5py objects live, no ``.read`` at all (called or referenced) unless
  its receiver is known to be harmless: an attribute id (bound from ``h5a.open(...)`` or a
  parameter named ``aid``), an open file (``open(...)``, ``io.open``, ``io.BytesIO``,
  ``io.FileIO``, ``os.fdopen``), the ``os`` module itself (``os.read``: the positioned-read
  fallback of the plot cache files, Milestone 4 rule 31), the Slicer (``Slicer(...)`` or a
  parameter named ``slicer``) or ``self`` / ``cls``. A name counts only if every binding of it
  in the module is of one of these kinds; a name bound from another name inherits that name's
  bindings, and a name also bound by a loop, an unpacking, any other import or any other call
  is not harmless (``import os`` / ``import os as x`` bind the ``os`` module). Helpers such as
  ``h5o.open`` or ``nodeinfo._open_typed`` return DatasetIDs under any name. Milestone 5b
  (rule 64): ``tinyh5/core/tables.py`` and ``tinyh5/core/linkwalk.py`` read no values at all
  (:data:`NON_READER_RELPATHS`): besides the core rule, any ``.astype`` reference and any
  ``x[...]`` load (h5py's whole-dataset read) is refused there; ``slicer.read(handle, request)``
  stays the one way ``tables.py`` reads values, and attribute ids (``h5a``) stay readable.

* **R5** Under ``tinyh5/ui/``: no import of ``tinyh5.core.filehandle``, ``tinyh5.core.slicer``,
  ``tinyh5.core.blockcache``, ``tinyh5.core.selection``, ``tinyh5.core.cost`` or
  ``tinyh5.core.pyramidfile`` (the plot cache files, read only off the UI thread), and no import
  (or attribute reference through an imported core module) of the core functions and classes
  that touch HDF5: ``inspect_node``, ``child_names``, ``child_links``, ``child_entries``,
  ``count_children``, ``list_attrs``, ``read_attr``, ``locate_child``,
  ``count_allocated_chunks``, ``open_file``, ``LocalH5File``, ``FileHandle``, ``resolve_refs``,
  ``locate_addresses``, ``fill_runs``, ``plane_tiles`` (Milestone 5a), ``walk_step``,
  ``start_walk``, ``inspect_table`` and ``read_table`` (Milestone 5b), nor
  ``tinyh5.core.linkwalk`` and ``tinyh5.core.tables`` (5b). The UI may import core records and
  formatters (``nodeinfo`` dataclasses and enums, ``refs.RefCell``, ``errors``, ``util``,
  ``budget``, ``dtypes``, ``filters``, ``scrollmap``, and the pure modules ``decimate``,
  ``stats``, ``imaging`` and ``adapters``): every HDF5 call runs on the I/O thread or in the
  worker.
* **R6** The Qt-free services modules (:data:`QT_FREE_SERVICES`, Milestone 5a's image, statistics
  and export records and jobs, Milestone 5b's search, palette, preferences and table helpers and
  Milestone 6's file-type table and Linux desktop integration included) import no Qt module
  (R2's list): they run on the I/O thread and in the spawned worker, which must not load Qt
  (the two Milestone 6 modules run before Qt: ``ship.meta`` reads the table by path, and the
  desktop integration runs from the command line before Qt starts).
* **R7** No call to an attribute named ``processEvents`` anywhere under ``tinyh5/``
  (re-entrant event processing; the code synchronises through signals).
* **R8** No ``QSettings()`` call without positional arguments under ``tinyh5/``: settings live
  in one INI file whose path is passed explicitly.
* **R9** No call to an attribute named ``repaint`` under ``tinyh5/ui/`` (``update()`` only).
* **R10** No ``Signal(int, ...)`` under ``tinyh5/services/`` and ``tinyh5/ui/`` (a first
  argument ``int``, also inside an overload list): PySide6 wraps values of 2**31 and more
  silently; ``Signal(object)`` carries any Python int.
* **R11** No reference to an attribute named ``get_name`` on ``h5i`` or ``h5r`` (``H5Iget_name``,
  ``H5Rget_name``) anywhere under ``tinyh5/``, ``tinyh5/core/slicer.py`` included: the lookup
  walks the file's links with the GIL held (157.8 ms for one name behind 100,000 links). Paths
  come from link lookups and ``H5Lvisit`` walks instead. ``h5f.get_name`` (file names) is fine.
* **R12** Under ``tinyh5/ui/`` no ``QStaticText`` (imported or referenced), and under
  ``tinyh5/ui/grid/`` no subclass of ``QStyledItemDelegate``: the grid paints text with
  ``QPainter.drawText(QPointF, str)``, which measured faster than either.
* **R13** (Milestone 4, rule 26; Milestone 5a, rule 48) ``pyqtgraph`` and any ``pyqtgraph.*``
  are imported only by the (pg) modules :data:`PG_MODULES`
  (``tinyh5/ui/plot/{axes,items,viewbox,view,export}.py`` and ``tinyh5/ui/image/canvas.py``;
  each path is derived from the module's dotted name), and inside functions by
  ``tinyh5/ui/plot/runtime.py`` (which imports it on its helper thread);
  ``pyqtgraph.exporters`` is never imported or referenced, not even by a (pg) module. No other
  module imports a (pg) module, except the panels ``tinyh5/ui/plot/panel.py`` and
  ``tinyh5/ui/image/panel.py`` inside a function (after ``PlotRuntime.ready``); the (pg)
  modules may import each other (the image canvas uses the plot's view box, axes and export),
  and any module under ``tinyh5/ui/plot/`` or ``tinyh5/ui/image/`` may import them under
  ``if TYPE_CHECKING:`` (such imports never run). A UI-thread import that waits on the helper
  thread's import lock would freeze the window.
* **R14** (Milestone 4; Milestone 5a; Milestone 5b) The pure modules
  ``tinyh5/core/{decimate,stats,pyramidfile,imaging,adapters}.py`` import only the standard
  library, ``numpy``, ``tinyh5.core.errors``, ``tinyh5.core.util`` and each other (imports under
  ``if TYPE_CHECKING:`` count: ``adapters`` names no ``DtypeInfo`` of the h5py module
  ``core/dtypes.py``), and never memory-map:
  no ``mmap`` import, no ``numpy.memmap`` / ``open_memmap`` and no ``mmap_mode=`` argument
  (cache files are read with positioned reads: touching 208 MB through ``np.memmap`` raised RSS
  from 32 to 242 MB).
* **R15** (Milestone 4, rule 27; Milestone 5a, rule 49) Under ``tinyh5/ui/plot/`` and
  ``tinyh5/ui/image/`` no reference (a name, an attribute, an imported name or a constant
  ``getattr``) to ``PlotDataItem``, ``ScatterPlotItem``, ``DateAxisItem``, ``showGrid``,
  ``setDownsampling``, ``setClipToView`` or ``autoRange``, and no ``name=`` keyword in a call
  that builds a view box or plot item (a callee whose name ends in ``ViewBox``, ``PlotItem`` or
  ``PlotWidget``, or ``addPlot`` / ``addViewBox``): named views join class-level registries.
  Under ``tinyh5/ui/image/`` also none to ``ImageView``, ``HistogramLUTItem``,
  ``HistogramLUTWidget``, ``ColorBarItem``, ``setAutoDownsample`` or ``autoDownsample`` (a
  keyword argument of that name included): images are drawn from ``uint8`` indices with a
  256-entry lookup table and ``levels=None``, the color bar is a separate ramp item, and
  pyqtgraph never rescales or downsamples them (its float rescale took 25-129 ms at 14.7 Mpx).
  The plot's density image keeps its ``ColorBarItem``.
* **R16** (Milestone 5a, rule 54) ``numpy.lib.format`` (an import, or an attribute reference
  such as ``np.lib.format``) only in ``tinyh5/services/export_jobs.py``; no reference to
  ``save``, ``savez``, ``savez_compressed``, ``savetxt`` or ``load`` on the ``numpy`` module and
  no ``.tofile`` attribute anywhere under ``tinyh5/``: each holds a whole array at once, and the
  export writes NPY headers and bounded bands itself.
* **R17** (Milestone 5b, rule 63) Nothing read from a user's file is ever unpickled: no import of
  ``pandas``, ``tables`` (PyTables), ``pickletools``, ``copyreg``, ``shelve``, ``marshal``,
  ``dill`` or ``joblib`` (any form; ``tinyh5.core.tables`` and ``tinyh5.services.tables`` are
  TinyH5's own modules) anywhere under ``tinyh5/``; ``pickle`` (or ``_pickle``) imported only
  by ``tinyh5/services/worker_main.py`` (its exception types for sends); no reference to
  ``pickle.load``, ``pickle.loads``, ``pickle.Unpickler`` or ``pickle._Unpickler`` (also there);
  no keyword ``allow_pickle`` with any value but the constant ``False``.
* **R18** (Milestone 6, rule 77) Frozen-mode facts are read in one place: outside
  ``tinyh5/services/runtime.py`` no reference to ``sys.frozen`` or ``sys._MEIPASS`` anywhere
  under ``tinyh5/`` (an attribute, ``from sys import frozen``, or a constant ``getattr`` /
  ``hasattr``); every other module asks ``runtime.is_frozen()``, ``runtime.bundle_root()``,
  ``runtime.licenses_dir()``, ``runtime.external_environ()`` or ``runtime.dll_directory_reset()``.
  ``tinyh5/selftest.py`` is a top-level composition module like ``tinyh5/app.py``: every rule
  applies to it as to ``app.py`` (no h5py, no pyqtgraph, no frozen facts of its own).

Imports are resolved through aliases (``import h5py as h``, ``from h5py import h5d as d``),
relative imports are resolved against the module's package, ``importlib.import_module`` /
``__import__`` with constant names count as imports (inside functions too), and
``getattr(obj, "name")`` with a constant name counts as ``obj.name``. Imports under
``if TYPE_CHECKING:`` count too: the layering is about dependencies, not only about what runs
(R13's ``TYPE_CHECKING`` allowance under ``tinyh5/ui/plot/`` and ``tinyh5/ui/image/`` is the
one exception).

Files outside ``tinyh5/`` (tests, scripts) are not subject to these rules: they may import h5py,
and the runtime guard (``tests/guard.py``) covers their reads.

``unpinned_requirements(pyproject_text)`` checks a project rule rather than a source rule: every
dependency is pinned to one version (PROMPT.md section 9).
"""

from __future__ import annotations

import ast
import io
import sys
import tokenize
import tomllib
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Final

from packaging.requirements import InvalidRequirement, Requirement

PACKAGE: Final = "tinyh5"
CORE_PREFIX: Final = "tinyh5/core/"
SLICER_RELPATH: Final = "tinyh5/core/slicer.py"

#: Top-level modules that only ``tinyh5/core/`` may import (R1).
HDF5_MODULES: Final = frozenset({"h5py", "hdf5plugin"})
#: Top-level Qt modules that ``tinyh5/core/`` must never import (R2).
QT_MODULES: Final = frozenset(
    {"PySide6", "shiboken6", "PyQt5", "PyQt6", "qtpy", "pyqtgraph", "PySide2", "shiboken2", "PyQt4"}
)
#: The UI layer (R5, R9) and the layers R10 covers.
UI_PREFIX: Final = "tinyh5/ui/"
SIGNAL_PREFIXES: Final = ("tinyh5/services/", "tinyh5/ui/")
#: Core modules the UI must not import (R5).
UI_FORBIDDEN_CORE_MODULES: Final = frozenset(
    {
        "tinyh5.core.filehandle",
        "tinyh5.core.slicer",
        "tinyh5.core.blockcache",
        "tinyh5.core.selection",
        "tinyh5.core.cost",
        "tinyh5.core.pyramidfile",
        # Milestone 5b (contract 2.5, R5): h5py modules (the walk; the table plans and reads)
        "tinyh5.core.linkwalk",
        "tinyh5.core.tables",
    }
)
#: Core names that touch HDF5, which the UI must not import from ``tinyh5.core.*`` (R5).
UI_FORBIDDEN_CORE_NAMES: Final = frozenset(
    {
        "inspect_node",
        "child_names",
        "child_links",
        "child_entries",
        "count_children",
        "list_attrs",
        "read_attr",
        "locate_child",
        "count_allocated_chunks",
        "open_file",
        "LocalH5File",
        "FileHandle",
        "resolve_refs",
        "locate_addresses",
        "fill_runs",
        # Milestone 5a (contract 2.5, R5): the written tiles of an image plane (a chunk listing)
        "plane_tiles",
        # Milestone 5b (contract 2.5, R5): the whole-file walk and the pandas table planner/reader
        "walk_step",
        "start_walk",
        "inspect_table",
        "read_table",
    }
)
#: Services modules that must stay Qt-free (R6): they run on the I/O thread or in the worker.
QT_FREE_SERVICES: Final = frozenset(
    f"tinyh5/services/{name}.py"
    for name in (
        "types",
        "requests",
        "errorinfo",
        "ports",
        "io_context",
        "badges",
        "runtime",
        "page_cost",
        "worker_protocol",
        "worker_main",
        "recent",
        "statprobe",
        "cli",
        "paths",
        "sample",
        "codegen",
        "describe",
        "navigation",
        "latency",
        "gridgeom",
        "goto",
        "timefmt",
        "colspec",
        "cells",
        "grid_types",
        "grid_jobs",
        # Milestone 4 (contract 2.2, QF): the plot's Qt-free services
        "plot_types",
        "plot_axes",
        "plot_scan",
        "plot_jobs",
        "plot_cache",
        # Milestone 5a (contract 2.2, 2.5, R6): image, statistics and export records and jobs
        "image_types",
        "image_scan",
        "image_jobs",
        "stats_types",
        "export_types",
        "export_jobs",
        # Milestone 5b (contract 2.5, R6): search, palette, preferences and table helpers
        "search_types",
        "search_scan",
        "fuzzy",
        "palette_types",
        "preferences",
        "tables",
        # Milestone 6 (contract 2.7, R6): the file-type table and the AppImage's desktop
        # integration (both run without Qt)
        "associations",
        "desktop_integration",
    )
)
#: Signal factories R10 looks at (the last component of the called name).
SIGNAL_FACTORIES: Final = frozenset({"Signal", "pyqtSignal"})
#: h5py modules whose ``get_name`` walks the file's links with the GIL held (R11).
NAME_LOOKUP_MODULES: Final = frozenset({"h5i", "h5r"})
NAME_LOOKUP_ATTR: Final = "get_name"
#: Qt text cache the UI must not use (R12).
STATIC_TEXT: Final = "QStaticText"
#: The grid package, where no item delegate subclass may paint cells (R12).
GRID_PREFIX: Final = "tinyh5/ui/grid/"
DELEGATE_BASE: Final = "QStyledItemDelegate"

#: The plot package (R13, R15).
PLOT_PREFIX: Final = "tinyh5/ui/plot/"
#: The image package (Milestone 5a: R13, R15).
IMAGE_PREFIX: Final = "tinyh5/ui/image/"
#: Packages whose modules may import the (pg) modules under ``if TYPE_CHECKING:`` (R13) and
#: where R15 applies.
PG_PACKAGE_PREFIXES: Final = (PLOT_PREFIX, IMAGE_PREFIX)
#: The (pg) modules: the only ones that import pyqtgraph at module level (R13).
PG_MODULES: Final = frozenset(
    {
        *(f"tinyh5.ui.plot.{name}" for name in ("axes", "items", "viewbox", "view", "export")),
        "tinyh5.ui.image.canvas",  # Milestone 5a (rule 48)
    }
)


def _relpath_of(module: str) -> str:
    """``tinyh5/ui/image/canvas.py`` for ``tinyh5.ui.image.canvas`` (a module, not a package)."""
    return module.replace(".", "/") + ".py"


#: The (pg) modules' files, each derived from its own dotted name.
PG_RELPATHS: Final = frozenset(_relpath_of(name) for name in PG_MODULES)
#: Imports pyqtgraph inside functions only, on its helper thread (R13).
PG_RUNTIME_RELPATH: Final = "tinyh5/ui/plot/runtime.py"
#: The panels: they import the (pg) modules inside a function, after the runtime is ready (R13).
PG_PANEL_RELPATH: Final = "tinyh5/ui/plot/panel.py"
IMAGE_PANEL_RELPATH: Final = "tinyh5/ui/image/panel.py"
PG_PANEL_RELPATHS: Final = frozenset({PG_PANEL_RELPATH, IMAGE_PANEL_RELPATH})
PYQTGRAPH: Final = "pyqtgraph"
#: Never imported or referenced (R13): its exporters leave cyclic garbage (5,959 objects) and
#: a 50,000-point scatter took 160 s and 652 MB through SVGExporter [PL24][PL28].
PG_EXPORTERS: Final = "pyqtgraph.exporters"
#: The pure modules (R14: the plot's of Milestone 4, the image arithmetic of Milestone 5a and the
#: pandas planner of Milestone 5b) and what they may import besides the standard library and
#: numpy.
PURE_MODULES: Final = frozenset(
    f"tinyh5.core.{name}" for name in ("decimate", "stats", "pyramidfile", "imaging", "adapters")
)
PURE_RELPATHS: Final = frozenset(_relpath_of(name) for name in PURE_MODULES)
PURE_ALLOWED: Final = frozenset({"numpy", "tinyh5.core.errors", "tinyh5.core.util", *PURE_MODULES})
#: Packages a pure module imports anyway with any of its submodules (their ``__init__``).
PURE_PACKAGES: Final = frozenset({"tinyh5", "tinyh5.core"})
#: Memory mapping, which the pure modules never use (R14).
MMAP_MODULE: Final = "mmap"
MEMMAP_NAMES: Final = frozenset({"memmap", "open_memmap"})
MMAP_KEYWORD: Final = "mmap_mode"
#: pyqtgraph API the plot never uses (R15, rule 27).
PG_FORBIDDEN_NAMES: Final = frozenset(
    {
        "PlotDataItem",
        "ScatterPlotItem",
        "DateAxisItem",
        "showGrid",
        "setDownsampling",
        "setClipToView",
        "autoRange",
    }
)
#: pyqtgraph API the image view never uses either (R15 under ``tinyh5/ui/image/``, M5a rule 49):
#: images are fed uint8 indices with a lookup table and ``levels=None``, the color bar is a
#: separate ramp item, and pyqtgraph never rescales nor downsamples them [IM1].
IMAGE_FORBIDDEN_NAMES: Final = frozenset(
    {
        "ImageView",
        "HistogramLUTItem",
        "HistogramLUTWidget",
        "ColorBarItem",
        "setAutoDownsample",
        "autoDownsample",
    }
)
#: Callees that build a view box or a plot item, where ``name=`` is refused (R15).
NAMED_VIEW_SUFFIXES: Final = ("ViewBox", "PlotItem", "PlotWidget")
NAMED_VIEW_METHODS: Final = frozenset({"addPlot", "addViewBox"})
#: The NPY format module and its one user (R16, M5a rule 54).
NUMPY_FORMAT: Final = "numpy.lib.format"
NUMPY_FORMAT_RELPATH: Final = "tinyh5/services/export_jobs.py"
#: Whole-array readers and writers of the numpy module, never used under tinyh5/ (R16).
NUMPY_WHOLE_ARRAY_NAMES: Final = frozenset({"save", "savez", "savez_compressed", "savetxt", "load"})
#: ``ndarray.tofile`` (R16).
TOFILE_ATTR: Final = "tofile"
#: Core modules that read no values at all (R4, 5b rule 64): the pandas table planner/reader,
#: which reads through ``Slicer.read`` only, and the whole-file walk.
NON_READER_RELPATHS: Final = frozenset({"tinyh5/core/tables.py", "tinyh5/core/linkwalk.py"})
#: Value conversions refused in :data:`NON_READER_RELPATHS` (``Dataset.astype`` reads; R4).
NON_READER_ATTRS: Final = frozenset({"astype"})
#: Modules never imported under tinyh5/ (R17, rule 63): pandas and PyTables, and the standard
#: library's other ways to rebuild Python objects from bytes; ``tables`` is PyTables only as a
#: top-level name (``tinyh5.core.tables`` is TinyH5's own).
UNPICKLING_MODULES: Final = frozenset(
    {"pandas", "tables", "pickletools", "copyreg", "shelve", "marshal", "dill", "joblib"}
)
#: The pickle modules: imported only by :data:`PICKLE_RELPATH` (R17).
PICKLE_MODULES: Final = frozenset({"pickle", "_pickle"})
PICKLE_RELPATH: Final = "tinyh5/services/worker_main.py"
#: Their loaders, never referenced under tinyh5/ (R17).
PICKLE_LOADERS: Final = frozenset({"load", "loads", "Unpickler", "_Unpickler"})
#: The keyword that lets NumPy unpickle object arrays (R17).
ALLOW_PICKLE: Final = "allow_pickle"
#: The one module that reads the frozen-mode facts (R18, Milestone 6 rule 77) and the ``sys``
#: attributes it reads.
RUNTIME_RELPATH: Final = "tinyh5/services/runtime.py"
FROZEN_ATTRS: Final = frozenset({"frozen", "_MEIPASS"})
SYS_MODULE: Final = "sys"
#: Built-ins whose constant-name form reads an attribute (R18).
ATTRIBUTE_READERS: Final = frozenset({"getattr", "hasattr"})
_TYPE_CHECKING: Final = "TYPE_CHECKING"


def _files_text(relpaths: Iterable[str]) -> str:
    """Files grouped by folder for a message: ``a/x.py and b/{y,z}.py`` (sorted)."""
    by_folder: dict[str, list[str]] = {}
    for relpath in sorted(relpaths):
        folder, _, name = relpath.rpartition("/")
        by_folder.setdefault(folder, []).append(name.removesuffix(".py"))
    parts = [
        f"{folder}/{names[0]}.py" if len(names) == 1 else f"{folder}/{{{','.join(names)}}}.py"
        for folder, names in by_folder.items()
    ]
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


#: The (pg) modules and the panels as messages name them (R13).
PG_MODULES_TEXT: Final = _files_text(PG_RELPATHS)
PG_PANELS_TEXT: Final = _files_text(PG_PANEL_RELPATHS)
PG_PACKAGES_TEXT: Final = " and ".join(PG_PACKAGE_PREFIXES)

#: Packages each layer must not import (R3).
FORBIDDEN_LAYERS: Final[dict[str, tuple[str, ...]]] = {
    "tinyh5.core": ("tinyh5.services", "tinyh5.ui"),
    "tinyh5.services": ("tinyh5.ui",),
}
#: Attributes whose mere reference is a read path (R4).
READ_ATTRS: Final = frozenset({"read_direct", "read_direct_chunk", "asstr"})
#: Attributes that read values when called (R4); ``fields`` is also ``numpy.dtype.fields``.
READ_CALL_ATTRS: Final = READ_ATTRS | {"fields"}
#: h5py's Cython fast read path (R4).
FAST_PATH_NAMES: Final = frozenset({"_selector", "_fast_reader"})

#: Modules whose ``fields()`` function is metadata, not a dataset read.
FIELDS_FUNCTION_MODULES: Final = frozenset({"dataclasses"})

_IMPORT_FUNCS: Final = frozenset({"importlib.import_module", "__import__", "builtins.__import__"})
_H5D_OPEN: Final = "h5d.open"
_H5A_OPEN: Final = "h5a.open"

# What a name in tinyh5/core/ may hold when ``.read`` is called on it (R4).
_ATTRIBUTE_ID: Final = "attribute id"
_FILE: Final = "file"
_SLICER: Final = "slicer"
_SELF: Final = "self"
_OS: Final = "os module"
_OTHER: Final = "other"
#: Receivers whose ``.read`` reads no dataset values (R4 under tinyh5/core/): ``os.read`` and
#: ``os.pread`` read file descriptors (the plot cache files, Milestone 4 [CP2]).
HARMLESS_READ_KINDS: Final = frozenset({_ATTRIBUTE_ID, _FILE, _SLICER, _SELF, _OS})
#: The module whose ``import`` binds the ``os`` kind (R4).
OS_MODULE: Final = "os"
#: Calls that return an open file (R4).
FILE_OPENERS: Final = frozenset(
    {"open", "builtins.open", "io.open", "io.BytesIO", "io.FileIO", "os.fdopen"}
)
#: The Slicer class: the one reader of dataset values (R4).
SLICER_CLASS: Final = "tinyh5.core.slicer.Slicer"
#: Parameters whose name says what they hold (R4); any other parameter may hold anything.
PARAM_KINDS: Final[dict[str, str]] = {
    "aid": _ATTRIBUTE_ID,
    "slicer": _SLICER,
    "self": _SELF,
    "cls": _SELF,
}
_MAX_SNIPPET: Final = 100


@dataclass(frozen=True, slots=True)
class Violation:
    """One broken rule at ``path:line``."""

    path: str
    line: int
    rule: str
    message: str

    def __str__(self) -> str:
        return f"{self.path}:{self.line}: [{self.rule}] {self.message}"


def normalize_relpath(relpath: str) -> str:
    """``relpath`` with forward slashes and without a leading ``./``."""
    parts = PurePosixPath(relpath.replace("\\", "/")).parts
    return "/".join(p for p in parts if p != ".")


def _module_parts(relpath: str) -> list[str] | None:
    """``["tinyh5", "core", "util"]`` for ``tinyh5/core/util.py`` (``None`` outside tinyh5/)."""
    parts = normalize_relpath(relpath).split("/")
    if len(parts) < 2 or parts[0] != PACKAGE or not parts[-1].endswith(".py"):
        return None
    stem = parts[-1][: -len(".py")]
    return parts[:-1] if stem == "__init__" else [*parts[:-1], stem]


def module_name(relpath: str) -> str | None:
    """Dotted module name of a ``tinyh5/**.py`` path (``None`` for other paths and for file
    names that are not importable, such as ``my-tool.py``)."""
    names = _module_parts(relpath)
    if names is None or not all(n.isidentifier() for n in names):
        return None
    return ".".join(names)


def _package_of(relpath: str, module: str) -> str:
    """The package that relative imports in ``relpath`` are resolved against."""
    if normalize_relpath(relpath).endswith("/__init__.py"):
        return module
    return module.rpartition(".")[0]


def _resolve_relative(package: str, level: int, name: str | None) -> str | None:
    """Absolute module for ``from <level dots><name> import ...`` inside ``package``."""
    if level == 0:
        return name
    base = package.split(".")
    if level - 1 >= len(base):
        return None  # beyond the top-level package: an ImportError at run time
    kept = base[: len(base) - (level - 1)]
    return ".".join([*kept, name] if name else kept)


def _under(module: str, root: str) -> bool:
    return module == root or module.startswith(root + ".")


def _snippet(node: ast.AST) -> str:
    text = " ".join(ast.unparse(node).split())
    return text if len(text) <= _MAX_SNIPPET else text[: _MAX_SNIPPET - 1] + "…"


def _dotted(expr: ast.expr) -> list[str] | None:
    """``a.b.c`` as ``["a", "b", "c"]``; ``None`` unless it is a plain attribute chain."""
    parts: list[str] = []
    while isinstance(expr, ast.Attribute):
        parts.append(expr.attr)
        expr = expr.value
    if not isinstance(expr, ast.Name):
        return None
    parts.append(expr.id)
    parts.reverse()
    return parts


def _terminal_name(expr: ast.expr) -> str | None:
    """The identifier an expression ends in: ``x`` for ``x``, ``self._x``, ``x[0]``."""
    while isinstance(expr, ast.Subscript):
        expr = expr.value
    if isinstance(expr, ast.Name):
        return expr.id
    if isinstance(expr, ast.Attribute):
        return expr.attr
    return None


def _other_bindings(node: ast.AST, known: set[int]) -> Iterator[str]:
    """Names ``node`` binds to a value R4 cannot see (targets in ``known`` are seen)."""
    if isinstance(node, (ast.Name, ast.Attribute)) and isinstance(node.ctx, ast.Store):
        if id(node) not in known:
            yield node.id if isinstance(node, ast.Name) else node.attr
    elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        yield node.name
    elif isinstance(node, ast.alias):
        if id(node) not in known:
            yield node.asname or node.name.partition(".")[0]
    elif isinstance(node, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)):
        if node.name is not None:
            yield node.name
    elif isinstance(node, ast.MatchMapping) and node.rest is not None:
        yield node.rest


def _const_str(node: ast.expr | None) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _const_int(node: ast.expr | None) -> int | None:
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return node.value
    return None


def _keyword(call: ast.Call, name: str) -> ast.expr | None:
    for kw in call.keywords:
        if kw.arg == name:
            return kw.value
    return None


def _arg(call: ast.Call, index: int, name: str) -> ast.expr | None:
    if len(call.args) > index and not any(isinstance(a, ast.Starred) for a in call.args):
        return call.args[index]
    return _keyword(call, name)


class _Checker:
    """Checks one parsed module of the tinyh5 package."""

    def __init__(self, relpath: str, module: str, tree: ast.Module) -> None:
        self.relpath = relpath
        self.module = module
        self.package = _package_of(relpath, module)
        self.tree = tree
        self.in_core = relpath.startswith(CORE_PREFIX)
        self.in_ui = relpath.startswith(UI_PREFIX)
        self.qt_free = relpath in QT_FREE_SERVICES
        self.checks_signals = relpath.startswith(SIGNAL_PREFIXES)
        self.is_slicer = relpath == SLICER_RELPATH
        self.in_grid = relpath.startswith(GRID_PREFIX)
        self.in_plot = relpath.startswith(PLOT_PREFIX)
        self.in_image = relpath.startswith(IMAGE_PREFIX)
        self.in_pg_package = relpath.startswith(PG_PACKAGE_PREFIXES)
        self.is_pg_module = relpath in PG_RELPATHS
        self.is_pure = relpath in PURE_RELPATHS
        # R15: the pyqtgraph names refused here (the image package refuses more, rule 49)
        self.r15_names: frozenset[str] = (
            PG_FORBIDDEN_NAMES | IMAGE_FORBIDDEN_NAMES
            if self.in_image
            else PG_FORBIDDEN_NAMES
            if self.in_plot
            else frozenset()
        )
        self.may_use_npy_format = relpath == NUMPY_FORMAT_RELPATH  # R16
        self.non_reader = relpath in NON_READER_RELPATHS  # R4 (5b)
        self.may_import_pickle = relpath == PICKLE_RELPATH  # R17
        self.may_read_frozen = relpath == RUNTIME_RELPATH  # R18
        self.layer: str | None = None
        self.forbidden_layers: tuple[str, ...] = ()
        for layer, forbidden in FORBIDDEN_LAYERS.items():
            if _under(module, layer):
                self.layer, self.forbidden_layers = layer, forbidden
        self.found: set[Violation] = set()
        self.aliases: dict[str, str] = {}
        self.dataset_id_names: set[str] = set()
        self.call_funcs: set[int] = set()
        # R4 under tinyh5/core/: what each name is bound to, directly or through other names.
        self.bound_kinds: dict[str, set[str]] = {}
        self.bound_from: dict[str, set[str]] = {}
        # R13: nodes inside a function body, and nodes under ``if TYPE_CHECKING:``.
        self.in_function: set[int] = set()
        self.type_checking: set[int] = set()

    # -- collection ------------------------------------------------------------------------

    def _collect(self) -> None:
        """Import aliases, call targets, names bound to dataset ids and what every name is bound
        to (whole module)."""
        os_imports: set[int] = set()  # ``import os`` / ``import os as x``: the os module (R4)
        for node in ast.walk(self.tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.asname is not None:
                        self.aliases[alias.asname] = alias.name
                    else:
                        top = alias.name.partition(".")[0]
                        self.aliases[top] = top
                    binds_os = alias.name == OS_MODULE or (
                        alias.asname is None and alias.name.startswith(OS_MODULE + ".")
                    )
                    if binds_os:
                        os_imports.add(id(alias))
                        self._bind_kind(alias.asname or OS_MODULE, _OS)
            elif isinstance(node, ast.ImportFrom):
                base = _resolve_relative(self.package, node.level, node.module)
                if base is None:
                    continue
                for alias in node.names:
                    if alias.name != "*":
                        self.aliases[alias.asname or alias.name] = f"{base}.{alias.name}"
            elif isinstance(node, ast.Call):
                self.call_funcs.add(id(node.func))
        # A second walk: bindings need the complete alias table.
        bound: set[int] = set()  # Name / Attribute targets whose value is known
        for node in ast.walk(self.tree):
            targets: list[ast.expr] = []
            value: ast.expr | None = None
            if isinstance(node, ast.Assign):
                targets, value = list(node.targets), node.value
            elif isinstance(node, (ast.AnnAssign, ast.NamedExpr)):
                targets, value = [node.target], node.value
            elif isinstance(node, ast.withitem) and node.optional_vars is not None:
                targets, value = [node.optional_vars], node.context_expr
            elif isinstance(node, ast.arguments):
                for arg in (*node.posonlyargs, *node.args, *node.kwonlyargs):
                    self._bind_kind(arg.arg, PARAM_KINDS.get(arg.arg, _OTHER))
                for packed in (node.vararg, node.kwarg):  # *args, **kwargs: a tuple, a dict
                    if packed is not None:
                        self._bind_kind(packed.arg, _OTHER)
            if value is None:
                continue
            is_dataset_id = self._is_dataset_id_expr(value)
            for target in targets:
                name = _terminal_name(target)
                if name is None:
                    continue
                if is_dataset_id:
                    self.dataset_id_names.add(name)
                if isinstance(target, (ast.Name, ast.Attribute)):
                    bound.add(id(target))
                    self._bind(name, value)
        # Every other binding (loop and comprehension targets, unpacking, augmented assignment,
        # imports, except clauses, definitions, match captures) may hold anything.
        for node in ast.walk(self.tree):
            for name in _other_bindings(node, bound | os_imports):
                self._bind_kind(name, _OTHER)
        self._mark_contexts()

    def _is_type_checking(self, test: ast.expr) -> bool:
        """``TYPE_CHECKING`` or ``typing.TYPE_CHECKING`` (any module's, through aliases)."""
        name = self._qualified(test)
        return name is not None and name.rpartition(".")[2] == _TYPE_CHECKING

    def _mark_contexts(self) -> None:
        """Record the nodes inside a function or lambda body and those in the body of an
        ``if TYPE_CHECKING:`` (R13). Iterative: deeply nested sources must not recurse."""
        stack: list[tuple[ast.AST, bool, bool]] = [(self.tree, False, False)]
        while stack:
            node, in_function, type_checking = stack.pop()
            if in_function:
                self.in_function.add(id(node))
            if type_checking:
                self.type_checking.add(id(node))
            for field_name, value in ast.iter_fields(node):
                children = value if isinstance(value, list) else [value]
                child_function = in_function or (
                    field_name == "body"
                    and isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda))
                )
                child_checking = type_checking or (
                    field_name == "body"
                    and isinstance(node, ast.If)
                    and self._is_type_checking(node.test)
                )
                stack.extend(
                    (child, child_function, child_checking)
                    for child in children
                    if isinstance(child, ast.AST)
                )

    def _bind_kind(self, name: str, kind: str) -> None:
        self.bound_kinds.setdefault(name, set()).add(kind)

    def _bind(self, name: str, value: ast.expr) -> None:
        """Record that ``name`` is bound to ``value`` (R4 under tinyh5/core/)."""
        source = _terminal_name(value) if isinstance(value, (ast.Name, ast.Attribute)) else None
        if source is not None and not self._is_dataset_id_expr(value):
            self.bound_from.setdefault(name, set()).add(source)
        else:
            self._bind_kind(name, self._value_kind(value))

    def _value_kind(self, value: ast.expr) -> str:
        """What a call returns, as far as R4 is concerned."""
        if not isinstance(value, ast.Call):
            return _OTHER
        name = self._qualified(value.func)
        if name is None:
            return _OTHER
        if name == _H5A_OPEN or name.endswith("." + _H5A_OPEN):
            return _ATTRIBUTE_ID
        if name in FILE_OPENERS:
            return _FILE
        if name == SLICER_CLASS:
            return _SLICER
        return _OTHER

    def _kinds_of(self, name: str) -> set[str]:
        """Every kind of value ``name`` is bound to in the module, following name-to-name
        bindings; a name bound nowhere in the module (a builtin, a global) may hold anything."""
        kinds: set[str] = set()
        seen: set[str] = set()
        pending = [name]
        while pending:
            current = pending.pop()
            if current in seen:
                continue
            seen.add(current)
            direct = self.bound_kinds.get(current, set())
            sources = self.bound_from.get(current, set())
            if not direct and not sources:
                kinds.add(_OTHER)
            kinds |= direct
            pending.extend(sources)
        return kinds

    def _reads_harmlessly(self, receiver: ast.expr) -> bool:
        """``receiver.read`` reads an attribute or a file, goes through the Slicer or is a method
        of the instance itself (R4)."""
        if isinstance(receiver, ast.Call):
            return self._value_kind(receiver) in HARMLESS_READ_KINDS
        if isinstance(receiver, ast.Name):
            return self._kinds_of(receiver.id) <= HARMLESS_READ_KINDS
        if isinstance(receiver, ast.Attribute):
            return self._kinds_of(receiver.attr) <= HARMLESS_READ_KINDS
        return False  # a subscript, an operator, ...: anything

    def _qualified(self, expr: ast.expr) -> str | None:
        parts = _dotted(expr)
        if parts is None:
            return None
        return ".".join([self.aliases.get(parts[0], parts[0]), *parts[1:]])

    def _is_dataset_id_expr(self, expr: ast.expr) -> bool:
        """``<expr>.id`` or ``h5d.open(...)``: values that may be an h5py DatasetID."""
        if isinstance(expr, ast.Attribute) and expr.attr == "id":
            return True
        if isinstance(expr, ast.Call):
            name = self._qualified(expr.func)
            return name is not None and (name == _H5D_OPEN or name.endswith("." + _H5D_OPEN))
        return False

    # -- reporting -------------------------------------------------------------------------

    def _add(self, node: ast.AST, rule: str, message: str) -> None:
        line = int(getattr(node, "lineno", 1))
        self.found.add(Violation(self.relpath, line, rule, message))

    # -- imports (R1, R2, R3, fast path of R4) ---------------------------------------------

    def _import_targets(self, node: ast.Import | ast.ImportFrom) -> list[str]:
        if isinstance(node, ast.Import):
            return [alias.name for alias in node.names]
        base = _resolve_relative(self.package, node.level, node.module)
        if base is None:
            return []
        return [base, *(f"{base}.{a.name}" for a in node.names if a.name != "*")]

    def _dynamic_import_target(self, call: ast.Call) -> str | None:
        """The module named by ``importlib.import_module("x")`` / ``__import__("x")``."""
        func = self._qualified(call.func)
        if func not in _IMPORT_FUNCS:
            return None
        name = _const_str(_arg(call, 0, "name"))
        if name is None:
            return None
        if func == "importlib.import_module":
            stripped = name.lstrip(".")
            level = len(name) - len(stripped)
            if level == 0:
                return name
            package = _const_str(_arg(call, 1, "package"))
            if package is None:
                return None
            return _resolve_relative(package, level, stripped or None)
        level = _const_int(_arg(call, 4, "level")) or 0
        return _resolve_relative(self.package, level, name)

    def _check_import(self, node: ast.AST, targets: Iterable[str]) -> None:
        text = _snippet(node)
        for target in targets:
            top = target.partition(".")[0]
            if top in HDF5_MODULES and not self.in_core:
                self._add(node, "R1", f"{top} may be imported only under {CORE_PREFIX}: `{text}`")
            if top in QT_MODULES and self.in_core:
                self._add(node, "R2", f"Qt module {top} imported under {CORE_PREFIX}: `{text}`")
            if top in QT_MODULES and self.qt_free:
                self._add(node, "R6", f"Qt module {top} imported by a Qt-free module: `{text}`")
            if self.in_ui:
                self._check_ui_core_reference(node, target, text)
            for forbidden in self.forbidden_layers:
                if _under(target, forbidden):
                    self._add(node, "R3", f"{self.layer} must not import {forbidden}: `{text}`")
            parts = target.split(".")
            if parts[-1] == NAME_LOOKUP_ATTR and len(parts) >= 2:
                self._check_name_lookup(node, parts[-2], text)
            if self.in_ui and parts[-1] == STATIC_TEXT:
                self._add_static_text(node, text)
            fast = [p for p in parts if p in FAST_PATH_NAMES]
            if fast and not self.is_slicer:
                message = f"h5py's fast read path ({fast[0]}) outside {SLICER_RELPATH}: `{text}`"
                self._add(node, "R4", message)
            self._check_pyqtgraph_import(node, target, text)
            if self.is_pure:
                self._check_pure_import(node, target, text)
            if parts[-1] in self.r15_names and len(parts) >= 2:
                self._add_forbidden_pg(node, parts[-1], text)
            self._check_numpy_name(node, target, text)
            self._check_pickle_name(node, target, text, imported=True)
            if target.rpartition(".")[0] == SYS_MODULE:
                self._check_frozen_name(node, target.rpartition(".")[2], text)

    # -- frozen-mode facts (R18) ------------------------------------------------------------

    def _check_frozen_name(self, node: ast.AST, attr: str, text: str) -> None:
        """R18: ``sys.<attr>`` for ``frozen`` and ``_MEIPASS`` outside the runtime module."""
        if attr not in FROZEN_ATTRS or self.may_read_frozen:
            return
        self._add(
            node,
            "R18",
            f"sys.{attr} is read only by {RUNTIME_RELPATH}; ask runtime.is_frozen(), "
            f"runtime.bundle_root() or runtime.licenses_dir() (rule 77): `{text}`",
        )

    def _check_frozen_reference(self, node: ast.expr, owner: ast.expr, attr: str) -> None:
        """R18 on ``owner.attr`` (an attribute, or a constant ``getattr``/``hasattr``)."""
        if attr in FROZEN_ATTRS and self._qualified(owner) == SYS_MODULE:
            self._check_frozen_name(node, attr, _snippet(node))

    def _check_frozen_getattr(self, call: ast.Call) -> None:
        """``getattr(sys, "frozen", False)`` and ``hasattr(sys, "_MEIPASS")`` (R18)."""
        if not (isinstance(call.func, ast.Name) and call.func.id in ATTRIBUTE_READERS):
            return
        if len(call.args) < 2 or any(isinstance(a, ast.Starred) for a in call.args):
            return
        name = _const_str(call.args[1])
        if name is not None:
            self._check_frozen_reference(call, call.args[0], name)

    # -- unpickling (R17) -------------------------------------------------------------------

    def _check_pickle_name(self, node: ast.AST, target: str, text: str, *, imported: bool) -> None:
        """R17 on an imported (``imported``) or referenced dotted name: the modules of
        :data:`UNPICKLING_MODULES` anywhere, the pickle modules outside :data:`PICKLE_RELPATH`
        (imports only) and their loaders anywhere."""
        parts = target.split(".")
        top = parts[0]
        if imported and top in UNPICKLING_MODULES:
            self._add(
                node,
                "R17",
                f"{top} is never imported under tinyh5/ (rule 63: nothing read from a file is "
                f"unpickled; pandas metadata is decoded by core.adapters.decode_p0_literal): "
                f"`{text}`",
            )
        if top not in PICKLE_MODULES:
            return
        if imported and not self.may_import_pickle:
            self._add(
                node,
                "R17",
                f"{top} is imported only by {PICKLE_RELPATH} (its exception types for sends; "
                f"rule 63): `{text}`",
            )
        if len(parts) >= 2 and parts[1] in PICKLE_LOADERS:
            self._add(
                node,
                "R17",
                f"{top}.{parts[1]} unpickles; TinyH5 never unpickles anything read from a file "
                f"(rule 63): `{text}`",
            )

    def _check_pickle_reference(self, node: ast.expr, owner: ast.expr, attr: str) -> None:
        """R17 on ``owner.attr`` (an attribute, or a constant ``getattr``): a pickle loader."""
        if attr not in PICKLE_LOADERS:
            return
        qualified = self._qualified(owner)
        if qualified is not None and qualified in PICKLE_MODULES:
            self._check_pickle_name(node, f"{qualified}.{attr}", _snippet(node), imported=False)

    def _check_pickle_getattr(self, call: ast.Call) -> None:
        """``getattr(pickle, "loads")`` counts as ``pickle.loads`` (R17)."""
        if not (isinstance(call.func, ast.Name) and call.func.id == "getattr"):
            return
        if len(call.args) < 2 or any(isinstance(a, ast.Starred) for a in call.args):
            return
        name = _const_str(call.args[1])
        if name is not None:
            self._check_pickle_reference(call, call.args[0], name)

    def _check_allow_pickle(self, call: ast.Call) -> None:
        """R17: ``allow_pickle=`` with anything but the constant ``False``."""
        value = _keyword(call, ALLOW_PICKLE)
        if value is None:
            return
        if isinstance(value, ast.Constant) and value.value is False:
            return
        self._add(
            call,
            "R17",
            f"{ALLOW_PICKLE}= lets NumPy unpickle object arrays read from a file (rule 63): "
            f"`{_snippet(call)}`",
        )

    # -- pyqtgraph (R13) ------------------------------------------------------------------

    def _check_pyqtgraph_import(self, node: ast.AST, target: str, text: str) -> None:
        """R13: who may import pyqtgraph and the (pg) modules, and where."""
        if _under(target, PYQTGRAPH):
            if _under(target, PG_EXPORTERS):
                self._add_exporters(node, text)
            elif not (
                self.is_pg_module
                or (self.relpath == PG_RUNTIME_RELPATH and id(node) in self.in_function)
            ):
                self._add(
                    node,
                    "R13",
                    f"pyqtgraph may be imported only by the (pg) modules {PG_MODULES_TEXT}, and "
                    f"inside functions by {PG_RUNTIME_RELPATH}: `{text}`",
                )
            return
        pg_module = next((m for m in sorted(PG_MODULES) if _under(target, m)), None)
        if pg_module is None or self.is_pg_module:
            return
        if self.in_pg_package and id(node) in self.type_checking:
            return  # never runs
        if self.relpath in PG_PANEL_RELPATHS and id(node) in self.in_function:
            return  # the panel builds its view or canvas after PlotRuntime.ready
        self._add(
            node,
            "R13",
            f"{pg_module} imports pyqtgraph: only the (pg) modules import it, {PG_PANELS_TEXT} "
            f"inside a function, and modules under {PG_PACKAGES_TEXT} under TYPE_CHECKING: "
            f"`{text}`",
        )

    def _add_exporters(self, node: ast.AST, text: str) -> None:
        self._add(
            node,
            "R13",
            f"{PG_EXPORTERS} is never used (exporters leave cyclic garbage; a 50,000-point "
            f"scatter took 160 s and 652 MB): export through QWidget.render and QSvgGenerator: "
            f"`{text}`",
        )

    # -- the pure plot modules (R14) ------------------------------------------------------

    def _check_pure_import(self, node: ast.AST, target: str, text: str) -> None:
        """R14: a pure module imports the standard library, numpy, ``tinyh5.core.errors``,
        ``tinyh5.core.util`` and the other pure modules only, and never memory-maps."""
        top = target.partition(".")[0]
        if top == MMAP_MODULE or (
            _under(target, "numpy") and target.rpartition(".")[2] in MEMMAP_NAMES
        ):
            self._add_mmap(node, text)
            return
        if top in sys.stdlib_module_names or target in PURE_PACKAGES:
            return
        if any(_under(target, allowed) for allowed in PURE_ALLOWED):
            return
        self._add(
            node,
            "R14",
            f"{self.relpath} is a pure module: it imports only the standard library, numpy, "
            f"tinyh5.core.errors, tinyh5.core.util and the other pure modules: `{text}`",
        )

    def _add_mmap(self, node: ast.AST, text: str) -> None:
        self._add(
            node,
            "R14",
            f"no memory mapping in {self.relpath}: read cache files with positioned reads "
            f"(os.pread), np.memmap counts the pages it touches into RSS: `{text}`",
        )

    def _check_pure_node(self, node: ast.AST) -> None:
        """R14 on references: ``np.memmap`` / ``open_memmap`` and a ``mmap_mode=`` argument."""
        if isinstance(node, ast.Attribute) and node.attr in MEMMAP_NAMES:
            qualified = self._qualified(node)
            if qualified is not None and _under(qualified, "numpy"):
                self._add_mmap(node, _snippet(node))
        elif isinstance(node, ast.Call) and _keyword(node, MMAP_KEYWORD) is not None:
            self._add_mmap(node, _snippet(node))

    # -- pyqtgraph usage (R15) ------------------------------------------------------------

    def _add_forbidden_pg(self, node: ast.AST, name: str, text: str) -> None:
        if name in IMAGE_FORBIDDEN_NAMES:
            message = (
                f"{name} is not used in the image view (rule 49: ImageItems get uint8 indices "
                f"with a 256-entry lookup table and levels=None, the color bar is a separate "
                f"ramp item, pyqtgraph never rescales or downsamples an image): `{text}`"
            )
        else:
            message = (
                f"{name} is not used in the plot or the image view (rule 27: PlotCurveItem and "
                f"FastScatter draw, the custom GridLines draws the grid, ranges are set "
                f"explicitly): `{text}`"
            )
        self._add(node, "R15", message)

    def _check_plot_node(self, node: ast.AST) -> None:
        """R15 on names, attributes, constant ``getattr``, view-building calls and (under
        ``tinyh5/ui/image/``) an ``autoDownsample=`` keyword."""
        names = self.r15_names
        if isinstance(node, ast.Name) and node.id in names:
            self._add_forbidden_pg(node, node.id, node.id)
        elif isinstance(node, ast.Attribute) and node.attr in names:
            self._add_forbidden_pg(node, node.attr, _snippet(node))
        elif isinstance(node, ast.Call):
            name = (
                _const_str(node.args[1])
                if isinstance(node.func, ast.Name)
                and node.func.id == "getattr"
                and len(node.args) >= 2
                else None
            )
            if name in names:
                self._add_forbidden_pg(node, str(name), _snippet(node))
            for keyword in node.keywords:
                if keyword.arg is not None and keyword.arg in names:
                    self._add_forbidden_pg(node, keyword.arg, _snippet(node))
            callee = self._called_attr(node) or (
                node.func.id if isinstance(node.func, ast.Name) else None
            )
            named = callee is not None and (
                callee.endswith(NAMED_VIEW_SUFFIXES) or callee in NAMED_VIEW_METHODS
            )
            if named and _keyword(node, "name") is not None:
                self._add(
                    node,
                    "R15",
                    f"no name= for a view box or plot item (named views join class-level "
                    f"registries): `{_snippet(node)}`",
                )

    # -- whole-array numpy files (R16) -----------------------------------------------------

    def _check_numpy_name(self, node: ast.AST, target: str, text: str) -> None:
        """R16 on an imported or referenced dotted name: ``numpy.lib.format`` outside
        ``export_jobs.py``; ``numpy.save``, ``numpy.load`` and the like anywhere."""
        if target == NUMPY_FORMAT or target.startswith(NUMPY_FORMAT + "."):
            if not self.may_use_npy_format:
                self._add(
                    node,
                    "R16",
                    f"{NUMPY_FORMAT} is used only by {NUMPY_FORMAT_RELPATH}, the data export's "
                    f"NPY writer (rule 54): `{text}`",
                )
            return
        module, _, name = target.rpartition(".")
        if module == "numpy" and name in NUMPY_WHOLE_ARRAY_NAMES:
            self._add_whole_array(node, f"numpy.{name}", text)

    def _add_whole_array(self, node: ast.AST, what: str, text: str) -> None:
        self._add(
            node,
            "R16",
            f"{what} reads or writes a whole array at once; values leave TinyH5 only through "
            f"the export's bounded steps in {NUMPY_FORMAT_RELPATH} (rule 54): `{text}`",
        )

    def _check_numpy_reference(self, node: ast.expr, owner: ast.expr, attr: str) -> None:
        """R16 on ``owner.attr`` (an attribute, or a constant ``getattr``): ``.tofile`` on
        anything, and the names :meth:`_check_numpy_name` refuses. Only the exact
        ``numpy.lib.format`` is matched, so ``np.lib.format.x`` is reported once."""
        text = _snippet(node)
        if attr == TOFILE_ATTR:
            self._add_whole_array(node, f".{TOFILE_ATTR}", text)
            return
        qualified = self._qualified(owner)
        if qualified is None:
            return
        target = f"{qualified}.{attr}"
        if target == NUMPY_FORMAT or target.rpartition(".")[0] == "numpy":
            self._check_numpy_name(node, target, text)

    def _check_numpy_getattr(self, call: ast.Call) -> None:
        """``getattr(np, "save")``, ``getattr(np.lib, "format")``, ``getattr(a, "tofile")``."""
        if not (isinstance(call.func, ast.Name) and call.func.id == "getattr"):
            return
        if len(call.args) < 2 or any(isinstance(a, ast.Starred) for a in call.args):
            return
        name = _const_str(call.args[1])
        if name is not None:
            self._check_numpy_reference(call, call.args[0], name)

    # -- UI and core (R5) -------------------------------------------------------------------

    def _check_ui_core_reference(self, node: ast.AST, target: str, text: str) -> None:
        """R5: ``target`` (an imported or referenced dotted name) must not reach the core
        modules and functions that touch HDF5."""
        if not _under(target, "tinyh5.core"):
            return
        for module in UI_FORBIDDEN_CORE_MODULES:
            if _under(target, module):
                self._add(node, "R5", f"the UI must not use {module} (HDF5 access): `{text}`")
                return
        name = target.rpartition(".")[2]
        if name in UI_FORBIDDEN_CORE_NAMES:
            self._add(
                node,
                "R5",
                f"the UI must not call core's {name} (HDF5 access runs off the UI thread): "
                f"`{text}`",
            )

    # -- name lookups (R11) and grid painting (R12) -----------------------------------------

    def _check_name_lookup(self, node: ast.AST, owner: str | None, text: str) -> None:
        """R11: ``owner.get_name`` where ``owner`` is ``h5i`` or ``h5r``."""
        if owner in NAME_LOOKUP_MODULES:
            api = "H5Iget_name" if owner == "h5i" else "H5Rget_name"
            self._add(
                node,
                "R11",
                f"{owner}.get_name ({api}) walks the file's links with the GIL held; find "
                f"paths by link lookups or an H5Lvisit walk: `{text}`",
            )

    def _owner_module(self, value: ast.expr) -> str | None:
        """The last component of what ``value`` names: ``h5i`` for ``h5i``, ``h5py.h5i``, an
        alias of either or ``importlib.import_module("h5py.h5i")``."""
        if isinstance(value, ast.Call):
            target = self._dynamic_import_target(value)
            return target.rpartition(".")[2] if target is not None else None
        qualified = self._qualified(value)
        if qualified is not None:
            return qualified.rpartition(".")[2]
        return _terminal_name(value)

    def _add_static_text(self, node: ast.AST, text: str) -> None:
        self._add(
            node,
            "R12",
            f"QStaticText in the UI: paint text with QPainter.drawText(QPointF, str): `{text}`",
        )

    def _check_grid_class(self, node: ast.ClassDef) -> None:
        """R12: no ``QStyledItemDelegate`` subclass under ``tinyh5/ui/grid/``."""
        for base in node.bases:
            name = self._qualified(base)
            if name is not None and name.rpartition(".")[2] == DELEGATE_BASE:
                self._add(
                    node,
                    "R12",
                    f"a QStyledItemDelegate subclass in {GRID_PREFIX}: the grid's painter "
                    f"draws the cells: `class {node.name}({_snippet(base)})`",
                )

    def _check_r11_r12_attribute(self, node: ast.AST, value: ast.expr, attr: str) -> None:
        if attr == NAME_LOOKUP_ATTR:
            self._check_name_lookup(node, self._owner_module(value), _snippet(node))
        elif attr == STATIC_TEXT and self.in_ui:
            self._add_static_text(node, _snippet(node))

    # -- Qt calls (R7-R10) ----------------------------------------------------------------

    def _called_attr(self, call: ast.Call) -> str | None:
        """The attribute name a call ends in: ``x.f()`` gives ``"f"``; ``getattr(x, "f")()``
        too (a constant name counts as the attribute)."""
        func = call.func
        if isinstance(func, ast.Attribute):
            return func.attr
        if (
            isinstance(func, ast.Call)
            and isinstance(func.func, ast.Name)
            and func.func.id == "getattr"
            and len(func.args) >= 2
        ):
            return _const_str(func.args[1])
        return None

    def _check_qt_call(self, call: ast.Call) -> None:
        attr = self._called_attr(call)
        text = _snippet(call)
        if attr == "processEvents":
            self._add(call, "R7", f"processEvents() re-enters the event loop: `{text}`")
        if attr == "repaint" and self.in_ui:
            self._add(call, "R9", f"repaint() paints synchronously; use update(): `{text}`")
        name = self._qualified(call.func)
        last = name.rpartition(".")[2] if name is not None else None
        if last == "QSettings" and not call.args:
            self._add(
                call,
                "R8",
                f"QSettings() without arguments ignores the app's INI file; pass its path: "
                f"`{text}`",
            )
        if (
            last in SIGNAL_FACTORIES
            and self.checks_signals
            and call.args
            and self._is_int_type(call.args[0])
        ):
            self._add(
                call,
                "R10",
                f"Signal(int) wraps values of 2**31 and more; use Signal(object): `{text}`",
            )

    def _is_int_type(self, arg: ast.expr) -> bool:
        """``int`` (or ``builtins.int``), also as the first type of an overload list."""
        if isinstance(arg, (ast.List, ast.Tuple)):
            return bool(arg.elts) and self._is_int_type(arg.elts[0])
        return self._qualified(arg) in {"int", "builtins.int"}

    # -- read path (R4) --------------------------------------------------------------------

    def _check_attribute(
        self, node: ast.AST, value: ast.expr, attr: str, *, called: bool, text: str, load: bool
    ) -> None:
        where = SLICER_RELPATH
        if attr == "fields" and self._qualified(value) in FIELDS_FUNCTION_MODULES:
            return  # dataclasses.fields(obj)
        if attr in READ_ATTRS or (called and attr in READ_CALL_ATTRS):
            what = "call to" if called else "reference to"
            self._add(node, "R4", f"{what} .{attr} reads dataset values outside {where}: `{text}`")
        if attr in FAST_PATH_NAMES:
            self._add(node, "R4", f"h5py's fast read path ({attr}) outside {where}: `{text}`")
        if self.non_reader and load and attr in NON_READER_ATTRS:
            self._add_non_reader(node, f".{attr}", text)
        if attr != "read":
            return
        owner = _terminal_name(value)
        qualified = self._qualified(value)
        if isinstance(value, ast.Attribute) and value.attr == "id":
            reason = ".id.read"
        elif owner is not None and ("dsid" in owner.lower() or owner in self.dataset_id_names):
            reason = f"DatasetID.read through {owner!r}"
        elif qualified is not None and qualified.rpartition(".")[2] == "DatasetID":
            reason = "h5d.DatasetID.read"
        elif self.in_core and load and not self._reads_harmlessly(value):
            what = "call to" if called else "reference to"
            self._add(
                node,
                "R4",
                f"{what} .read on what may be an h5py DatasetID outside {where} (in "
                f"{CORE_PREFIX} only attribute ids, open files, the Slicer and self are read): "
                f"`{text}`",
            )
            return
        else:
            return
        self._add(node, "R4", f"{reason} reads dataset values outside {where}: `{text}`")

    def _add_non_reader(self, node: ast.AST, what: str, text: str) -> None:
        """R4 in :data:`NON_READER_RELPATHS` (5b rule 64)."""
        self._add(
            node,
            "R4",
            f"{what} may read h5py values, and {self.relpath} reads none: values come through "
            f"Slicer.read ({SLICER_RELPATH}): `{text}`",
        )

    def _check_non_reader_subscript(self, node: ast.Subscript) -> None:
        """R4 in :data:`NON_READER_RELPATHS`: ``x[...]`` loaded (h5py's whole-dataset read; on
        a NumPy array it is a no-op view)."""
        if not isinstance(node.ctx, ast.Load):
            return
        index = node.slice
        if isinstance(index, ast.Constant) and index.value is Ellipsis:
            self._add_non_reader(node, "[...]", _snippet(node))

    def _check_getattr(self, call: ast.Call) -> None:
        """``getattr(obj, "name")`` counts as ``obj.name`` (called if the result is called)."""
        if not (isinstance(call.func, ast.Name) and call.func.id == "getattr"):
            return
        if len(call.args) < 2 or any(isinstance(a, ast.Starred) for a in call.args):
            return
        name = _const_str(call.args[1])
        if name is not None:
            called = id(call) in self.call_funcs
            self._check_attribute(
                call, call.args[0], name, called=called, text=_snippet(call), load=True
            )

    def _check_r11_r12_getattr(self, call: ast.Call) -> None:
        """``getattr(h5i, "get_name")`` and ``getattr(QtGui, "QStaticText")`` (R11, R12)."""
        if not (isinstance(call.func, ast.Name) and call.func.id == "getattr"):
            return
        if len(call.args) < 2 or any(isinstance(a, ast.Starred) for a in call.args):
            return
        name = _const_str(call.args[1])
        if name is not None:
            self._check_r11_r12_attribute(call, call.args[0], name)

    def _check_exporters_getattr(self, call: ast.Call) -> None:
        """``getattr(pg, "exporters")`` counts as ``pg.exporters`` (R13)."""
        if not (isinstance(call.func, ast.Name) and call.func.id == "getattr"):
            return
        if len(call.args) < 2 or _const_str(call.args[1]) != "exporters":
            return
        owner = self._qualified(call.args[0])
        if owner is not None and owner == PYQTGRAPH:
            self._add_exporters(call, _snippet(call))

    # -- driver ----------------------------------------------------------------------------

    def run(self) -> list[Violation]:
        self._collect()
        for node in ast.walk(self.tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                self._check_import(node, self._import_targets(node))
            elif isinstance(node, ast.Call):
                target = self._dynamic_import_target(node)
                if target is not None:
                    self._check_import(node, [target])
                if not self.is_slicer:
                    self._check_getattr(node)
                self._check_r11_r12_getattr(node)
                self._check_qt_call(node)
            elif isinstance(node, ast.ClassDef) and self.in_grid:
                self._check_grid_class(node)
            if isinstance(node, ast.Attribute):
                self._check_r11_r12_attribute(node, node.value, node.attr)
                if node.attr == "exporters" and self._qualified(node) == PG_EXPORTERS:
                    self._add_exporters(node, _snippet(node))
            if isinstance(node, ast.Call):
                self._check_exporters_getattr(node)
                self._check_numpy_getattr(node)
                self._check_pickle_getattr(node)
                self._check_allow_pickle(node)
                self._check_frozen_getattr(node)
            if isinstance(node, ast.Attribute):
                self._check_numpy_reference(node, node.value, node.attr)
                self._check_pickle_reference(node, node.value, node.attr)
                self._check_frozen_reference(node, node.value, node.attr)
            if self.non_reader and isinstance(node, ast.Subscript):
                self._check_non_reader_subscript(node)
            if self.is_pure:
                self._check_pure_node(node)
            if self.in_pg_package:
                self._check_plot_node(node)
            if self.is_slicer:
                continue
            if isinstance(node, ast.Attribute):
                if self.in_ui:
                    qualified = self._qualified(node)
                    if qualified is not None:
                        self._check_ui_core_reference(node, qualified, _snippet(node))
                called = id(node) in self.call_funcs
                self._check_attribute(
                    node,
                    node.value,
                    node.attr,
                    called=called,
                    text=_snippet(node),
                    load=isinstance(node.ctx, ast.Load),
                )
            elif isinstance(node, ast.Name) and node.id in FAST_PATH_NAMES:
                self._add(
                    node,
                    "R4",
                    f"h5py's fast read path ({node.id}) outside {SLICER_RELPATH}: `{node.id}`",
                )
        return sorted(self.found, key=lambda v: (v.line, v.rule, v.message))


def check_source(relpath: str, source: str) -> list[Violation]:
    """Violations in ``source``, the text of ``relpath`` (a path relative to the repository).

    Paths outside ``tinyh5/`` are not checked. Files inside it are checked even when their
    name is not importable (``tinyh5/core/my-tool.py``). A module that does not parse is
    reported as rule ``parse``.
    """
    path = normalize_relpath(relpath)
    parts = _module_parts(path)
    if parts is None:
        return []
    module = ".".join(parts)
    try:
        tree = ast.parse(source, filename=path)
    except (SyntaxError, ValueError, RecursionError) as exc:  # ValueError: NUL bytes
        line = int(getattr(exc, "lineno", None) or 1)
        return [Violation(path, line, "parse", f"cannot parse: {exc}")]
    return _Checker(path, module, tree).run()


def _decode(data: bytes) -> str:
    """Python source bytes as text, honouring a BOM or an encoding cookie."""
    encoding, _ = tokenize.detect_encoding(io.BytesIO(data).readline)
    return data.decode(encoding)


def iter_package_files(root: str | Path) -> Iterator[Path]:
    """Every ``tinyh5/**/*.py`` under repository ``root``, sorted."""
    package_dir = Path(root) / PACKAGE
    if not package_dir.is_dir():
        raise FileNotFoundError(f"no {PACKAGE}/ package under {root}")
    for path in sorted(package_dir.rglob("*.py")):
        if path.is_file():
            yield path


def check_tree(root: str | Path) -> list[Violation]:
    """Violations in every ``tinyh5/**/*.py`` under the repository ``root``."""
    root_path = Path(root)
    violations: list[Violation] = []
    for path in iter_package_files(root_path):
        relpath = path.relative_to(root_path).as_posix()
        try:
            source = _decode(path.read_bytes())
        except (OSError, SyntaxError, UnicodeDecodeError) as exc:
            violations.append(Violation(relpath, 1, "parse", f"cannot read: {exc}"))
            continue
        violations.extend(check_source(relpath, source))
    return violations


def _pinned(requirement: str) -> bool:
    """``name[extras]==version`` (an environment marker may follow): exactly one version."""
    try:
        specifiers = list(Requirement(requirement).specifier)
    except InvalidRequirement:
        return False
    return (
        len(specifiers) == 1
        and specifiers[0].operator in {"==", "==="}
        and "*" not in specifiers[0].version
    )


def unpinned_requirements(pyproject: str) -> list[str]:
    """Requirements of ``[project].dependencies`` and of every ``[dependency-groups]`` list in
    the text of a ``pyproject.toml`` that are not pinned to one version, as ``"<list>: <req>"``.
    Group includes (``{include-group = ...}``) name no package and are skipped."""
    data: dict[str, Any] = tomllib.loads(pyproject)
    lists: dict[str, list[Any]] = {
        "project.dependencies": data.get("project", {}).get("dependencies", [])
    }
    for group, requirements in data.get("dependency-groups", {}).items():
        lists[f"dependency-groups.{group}"] = requirements
    return [
        f"{where}: {requirement}"
        for where, requirements in lists.items()
        for requirement in requirements
        if isinstance(requirement, str) and not _pinned(requirement)
    ]
