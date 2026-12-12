"""The frozen app's PySide6 runtime hook (Milestone 6 contract 3.2, rule 78, 8.1 W1-D's row).

PyInstaller runs ``packaging/pyinstaller/rthooks/tinyh5_rth_pyside6.py`` before the entry script
in every process of the frozen app, the spawned worker included, in place of its own
``pyi_rth_pyside6`` (which imports ``PySide6.QtCore``). ``runpy.run_path`` runs it here with a
fake ``sys._MEIPASS`` (a folder whose name has a space and a non-ASCII letter) for each
``sys.platform`` of the targets: ``QT_PLUGIN_PATH`` becomes ``<root>/PySide6/plugins`` on Windows
and ``<root>/PySide6/Qt/plugins`` elsewhere, nothing else in the environment changes, the hook
imports only ``os`` and ``sys`` and leaves no name in the namespace it ran in (the bootloader
runs hooks in ``__main__``'s). A fresh ``python -I`` that runs it holds no PySide6, shiboken6 or
pyqtgraph module afterwards (this test process has PySide6 loaded already, by pytest-qt).
``rthooks.dat`` literal-evaluates to the registry ``{'PySide6': ['tinyh5_rth_pyside6.py']}``,
the form PyInstaller's ``hookspath`` reader accepts, and names a file that exists.
"""

from __future__ import annotations

import ast
import builtins
import json
import os
import runpy
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import ModuleType

import pytest

REPO = Path(__file__).resolve().parents[2]
HOOKS_DIR = REPO / "packaging" / "pyinstaller"
HOOK = HOOKS_DIR / "rthooks" / "tinyh5_rth_pyside6.py"
REGISTRY = HOOKS_DIR / "rthooks.dat"
#: Packages the hook must never import (rule 78: the worker stays Qt-free).
FORBIDDEN = ("PySide6", "shiboken6", "pyqtgraph")
#: ``sys.platform`` of each target and the plugin folder under ``_MEIPASS`` (contract 3.2).
PLATFORMS = (
    ("darwin", ("PySide6", "Qt", "plugins")),
    ("linux", ("PySide6", "Qt", "plugins")),
    ("win32", ("PySide6", "plugins")),
)
_CHILD = """
import json, os, runpy, sys
sys._MEIPASS = sys.argv[1]
sys.platform = sys.argv[2]
before = set(sys.modules)
runpy.run_path(sys.argv[3], run_name="__main__")
print(json.dumps({
    "plugin_path": os.environ.get("QT_PLUGIN_PATH"),
    "new": sorted(set(sys.modules) - before),
    "loaded": sorted(sys.modules),
}))
"""


def _is_forbidden(module: str) -> bool:
    return module.split(".", maxsplit=1)[0] in FORBIDDEN


#: ``runpy`` module name: anything but ``__main__``, whose module ``runpy`` would swap meanwhile.
RUN_NAME = "_tinyh5_rthook_under_test"


@pytest.fixture
def fake_root(tmp_path: Path) -> Path:
    """A bundle folder whose path has a space and a non-ASCII letter (it need not exist)."""
    return tmp_path / "Apps Ü" / "TinyH5.app" / "Contents" / "Frameworks"


@pytest.fixture
def no_plugin_path(monkeypatch: pytest.MonkeyPatch) -> None:
    """``QT_PLUGIN_PATH`` unset for the test and restored (or removed again) afterwards: the hook
    sets it, and ``delenv`` alone would not undo a variable that was unset before."""
    monkeypatch.setenv("QT_PLUGIN_PATH", "unset by the fixture")
    monkeypatch.delenv("QT_PLUGIN_PATH")


@pytest.mark.parametrize(("platform", "parts"), PLATFORMS)
def test_hook_sets_only_the_plugin_path(
    platform: str,
    parts: tuple[str, ...],
    fake_root: Path,
    no_plugin_path: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "_MEIPASS", str(fake_root), raising=False)
    monkeypatch.setattr(sys, "platform", platform)
    before = dict(os.environ)
    imported: list[str] = []
    real_import = builtins.__import__

    def recording_import(
        name: str,
        module_globals: Mapping[str, object] | None = None,
        module_locals: Mapping[str, object] | None = None,
        fromlist: Sequence[str] = (),
        level: int = 0,
    ) -> ModuleType:
        if module_globals is not None and module_globals.get("__file__") == str(HOOK):
            imported.append(name)
        return real_import(name, module_globals, module_locals, fromlist, level)

    with monkeypatch.context() as patch:
        patch.setattr(builtins, "__import__", recording_import)
        namespace = runpy.run_path(str(HOOK), run_name=RUN_NAME)
    after = dict(os.environ)

    assert after.pop("QT_PLUGIN_PATH") == os.path.join(str(fake_root), *parts)
    assert after == before, "the hook changed another environment variable"
    assert sorted(set(imported)) == ["os", "sys"]
    assert not [name for name in namespace if not name.startswith("__")]


def test_hook_replaces_a_previous_plugin_path(
    fake_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sys, "_MEIPASS", str(fake_root), raising=False)
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setenv("QT_PLUGIN_PATH", "/opt/other-qt/plugins")
    runpy.run_path(str(HOOK), run_name=RUN_NAME)
    assert os.environ["QT_PLUGIN_PATH"] == os.path.join(str(fake_root), "PySide6", "Qt", "plugins")


@pytest.mark.parametrize(("platform", "parts"), PLATFORMS)
def test_hook_loads_no_qt_in_a_fresh_interpreter(
    platform: str, parts: tuple[str, ...], fake_root: Path
) -> None:
    env = {key: value for key, value in os.environ.items() if key != "QT_PLUGIN_PATH"}
    result = subprocess.run(
        [sys.executable, "-I", "-c", _CHILD, str(fake_root), platform, str(HOOK)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["plugin_path"] == os.path.join(str(fake_root), *parts)
    assert not [name for name in report["loaded"] if _is_forbidden(name)]
    assert not [name for name in report["new"] if _is_forbidden(name)]


def test_hook_source_has_no_module_level_side_effects() -> None:
    """Only the function, its call and its deletion run at module level; no docstring (it would
    become ``__main__.__doc__`` in the frozen app) and no import outside the function."""
    tree = ast.parse(HOOK.read_text(encoding="utf-8"))
    assert ast.get_docstring(tree) is None
    kinds = [type(node).__name__ for node in tree.body]
    assert kinds == ["FunctionDef", "Expr", "Delete"]
    function = tree.body[0]
    assert isinstance(function, ast.FunctionDef)
    imports = [
        alias.name
        for node in ast.walk(function)
        if isinstance(node, ast.Import | ast.ImportFrom)
        for alias in node.names
    ]
    assert sorted(imports) == ["os", "sys"]
    names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    assert not names & set(FORBIDDEN)


def test_registry_names_the_hook_for_pyside6() -> None:
    registry = ast.literal_eval(REGISTRY.read_text(encoding="utf-8"))
    assert registry == {"PySide6": ["tinyh5_rth_pyside6.py"]}
    for files in registry.values():
        for name in files:
            assert (HOOKS_DIR / "rthooks" / name).is_file()


def test_hook_folder_holds_no_regular_hooks() -> None:
    """``hookspath`` also searches the folder for ``hook-*.py`` files: there are none, so the
    folder changes nothing but the PySide6 runtime hook."""
    names = sorted(
        path.relative_to(HOOKS_DIR).as_posix()
        for path in HOOKS_DIR.rglob("*")
        if path.is_file() and "__pycache__" not in path.parts and path.name != ".DS_Store"
    )
    assert names == ["rthooks.dat", "rthooks/tinyh5_rth_pyside6.py"]
