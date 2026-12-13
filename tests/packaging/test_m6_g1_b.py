"""Gate 1 (b) of the Milestone 6 contract: the replacement PySide6 runtime hook, cross-checked.

W1-D wrote ``packaging/pyinstaller/rthooks/tinyh5_rth_pyside6.py`` and W1-C wrote
``ship.rules.qt_plugin_prefix``; neither could import the other's work (rule 91). This file
checks them against each other and against W1-A's ``runtime`` and PyInstaller itself:

* The hook runs the way PyInstaller's bootloader runs it (compiled and executed in
  ``__main__``'s namespace of a fresh ``python -I`` with ``sys.frozen``, a fake ``sys._MEIPASS``
  whose path has a space and non-ASCII letters, the target's ``sys.platform`` and the spawned
  worker's command line). For every target of ``ship.meta.TARGETS``, ``QT_PLUGIN_PATH`` equals
  ``qt_plugin_prefix(target)`` joined to the fake root; nothing else in the environment changes;
  no module at all is imported (so no PySide6, shiboken6 or pyqtgraph module); no name is left
  in ``__main__``.
* With Windows path rules (``os.path`` replaced by ``ntpath``) the value is the Windows join, and
  ``runtime.external_environ`` for a frozen win32 process drops it (case ignored) while keeping a
  user's own plugin folder.
* What the hook sets is what ``runtime.forget_bundle_qt_environ`` and
  ``runtime.external_environ`` remove again (contract 3.2, 3.12): on this host's path rules, and
  on the POSIX rules of a macOS or Linux bundle whatever the host.
* The folder the hook names is the folder ``ship.rules.keep`` trims and ``ship.rules.REQUIRED``
  expects the platform plugins in (rule 87).
* PyInstaller 6.22.3's own registry merge, with the hook folders in the order PyInstaller uses
  them (the spec's ``hookspath``, the ``pyinstaller40`` entry points with
  pyinstaller-hooks-contrib last, then PyInstaller's built-in hooks), selects this hook and
  only this hook for ``PySide6``; every runtime hook registered for a ``PySide6``,
  ``shiboken6`` or ``pyqtgraph`` module keeps the worker and the resource tracker Qt-free
  (rule 78). Skipped with its reason when PyInstaller is not installed.
"""

from __future__ import annotations

import ast
import importlib.metadata
import json
import ntpath
import os
import posixpath
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest
from ship import meta, rules

from tinyh5.services import runtime

REPO = meta.REPO_ROOT
HOOKS_DIR = REPO / "packaging" / "pyinstaller"
HOOK = HOOKS_DIR / "rthooks" / "tinyh5_rth_pyside6.py"
REGISTRY = HOOKS_DIR / "rthooks.dat"
#: Packages no runtime hook may import (rule 78).
FORBIDDEN = ("PySide6", "shiboken6", "pyqtgraph")
#: ``sys.platform`` of each target's OS.
SYS_PLATFORM = {"macos": "darwin", "linux": "linux", "windows": "win32"}
#: The offscreen platform plugin's file name per OS (``REQUIRED`` names it, contract 4.6.2).
OFFSCREEN = {
    "macos": "libqoffscreen.dylib",
    "linux": "libqoffscreen.so",
    "windows": "qoffscreen.dll",
}
#: A TLS backend plugin per OS: a dropped plugin group (contract 3.2).
TLS = {"macos": "libqsecuretransportbackend.dylib", "linux": "libqopensslbackend.so",
       "windows": "qschannelbackend.dll"}  # fmt: skip
#: Arguments after the executable of the frozen spawn worker and of the resource tracker
#: (contract 3.1): every runtime hook runs in these processes too.
WORKER_ARGV = ("--multiprocessing-fork", "tracker_fd=5", "pipe_handle=7")
TRACKER_ARGV = ("-B", "-s", "-c", "from multiprocessing.resource_tracker import main;main(5)")
WINDOWS_ROOT = "C:\\Program Files\\TinyH5 Pr\u00fcfung\\_internal"
#: A macOS bundle's top folder (it need not exist: only strings are joined and compared).
POSIX_ROOT = "/Volumes/Apps \u00dc/TinyH5 Pr\u00fcfung.app/Contents/Frameworks"
SUBPROCESS_TIMEOUT_S = 60

#: Runs runtime hooks as PyInstaller's bootloader does: each file compiled and executed in the
#: namespace of ``__main__`` (pyi_launch's ``PyEval_EvalCode(code, main_dict, main_dict)``),
#: after ``sys.frozen``, ``sys._MEIPASS``, ``sys.platform`` and ``sys.argv`` are set. Everything
#: of its own lives inside ``main`` so the namespace it reports on is clean.
_CHILD = r"""
import json
import sys


def main():
    import os
    import __main__

    args = json.loads(sys.argv[1])
    if args["ntpath"]:
        import ntpath

        os.path = ntpath
    elif args["posixpath"]:
        import posixpath

        os.path = posixpath
    for name, value in args["preset"].items():
        os.environ[name] = value
    sys.frozen = True
    sys._MEIPASS = args["root"]
    sys.platform = args["platform"]
    sys.argv = [args["executable"], *args["argv"]]
    namespace = vars(__main__)
    env_before = dict(os.environ)
    modules_before = set(sys.modules)
    names_before = set(namespace)
    for path in args["hooks"]:
        with open(path, "rb") as handle:
            code = compile(handle.read(), path, "exec")
        exec(code, namespace)
    env_after = dict(os.environ)
    names = sorted(set(namespace) - names_before)
    modules = sorted(set(sys.modules) - modules_before)
    forbidden = sorted(
        name for name in sys.modules if name.split(".")[0] in ("PySide6", "shiboken6", "pyqtgraph")
    )
    changed = sorted(
        name
        for name in set(env_before) | set(env_after)
        if env_before.get(name) != env_after.get(name)
    )
    sys.stdout.write(json.dumps({
        "plugin_path": env_after.get("QT_PLUGIN_PATH"),
        "changed": changed,
        "new_modules": modules,
        "forbidden": forbidden,
        "new_names": names,
    }))


main()
"""


def _child_env() -> dict[str, str]:
    env = dict(os.environ)
    for name in ("QT_PLUGIN_PATH", "QML2_IMPORT_PATH", "PYTHONPATH", "PYTHONSTARTUP"):
        env.pop(name, None)
    env["MallocLargeCache"] = "0"
    return env


def run_hooks(
    hooks: Sequence[Path | str],
    *,
    root: str,
    platform: str,
    argv: Sequence[str] = WORKER_ARGV,
    use_ntpath: bool = False,
    use_posixpath: bool = False,
    preset: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Run ``hooks`` in a fresh ``python -I`` as the bootloader would; returns the child's
    report (``plugin_path``, ``changed``, ``new_modules``, ``forbidden``, ``new_names``).
    ``use_ntpath``/``use_posixpath`` give the child's ``os.path`` Windows or POSIX rules
    (default: this host's)."""
    rules_module = ntpath if use_ntpath else posixpath if use_posixpath else os.path
    args = {
        "hooks": [str(hook) for hook in hooks],
        "root": root,
        "platform": platform,
        "executable": rules_module.join(root, "TinyH5"),
        "argv": list(argv),
        "ntpath": use_ntpath,
        "posixpath": use_posixpath,
        "preset": dict(preset or {}),
    }
    done = subprocess.run(
        [sys.executable, "-I", "-c", _CHILD, json.dumps(args)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=_child_env(),
        timeout=SUBPROCESS_TIMEOUT_S,
        check=False,
    )
    assert done.returncode == 0, f"the hook failed to run:\n{done.stdout}\n{done.stderr}"
    report: dict[str, Any] = json.loads(done.stdout)
    return report


def expected_plugin_path(root: str, target: str, *, use_ntpath: bool = False) -> str:
    """``qt_plugin_prefix(target)`` (``/``-separated, W1-C) joined to ``root``."""
    join = ntpath.join if use_ntpath else os.path.join
    return join(root, *rules.qt_plugin_prefix(target).split("/"))


@pytest.fixture
def fake_root(tmp_path: Path) -> str:
    """A bundle top folder (``_MEIPASS``) whose path has a space and non-ASCII letters; it need
    not exist: the hook only joins strings."""
    return str(tmp_path / "Apps \u00dc" / "TinyH5 Pr\u00fcfung.app" / "Contents" / "Frameworks")


# ---------------------------------------------------------------------------------------------
# the hook against ship.rules.qt_plugin_prefix
# ---------------------------------------------------------------------------------------------
def test_the_hook_file_and_its_registry_are_where_the_spec_looks() -> None:
    registry = ast.literal_eval(REGISTRY.read_text(encoding="utf-8"))
    assert registry == {"PySide6": ["tinyh5_rth_pyside6.py"]}
    assert HOOK.is_file()
    assert not list((REPO / "packaging").rglob("__init__.py")), "rule 90"


@pytest.mark.parametrize("target", meta.TARGETS)
def test_hook_sets_qt_plugin_prefix_joined_to_meipass(fake_root: str, target: str) -> None:
    platform = SYS_PLATFORM[meta.target_os(target)]
    report = run_hooks([HOOK], root=fake_root, platform=platform)
    assert report["plugin_path"] == expected_plugin_path(fake_root, target)
    assert report["changed"] == ["QT_PLUGIN_PATH"], "the hook may set QT_PLUGIN_PATH only (3.2)"
    assert report["new_modules"] == [], "the hook imported modules (it may use os and sys only)"
    assert report["forbidden"] == [], "rule 78: a runtime hook imported Qt or pyqtgraph"
    assert report["new_names"] == [], "the hook left names in __main__'s namespace"


@pytest.mark.parametrize("argv", [(), WORKER_ARGV, TRACKER_ARGV], ids=["ui", "worker", "tracker"])
def test_hook_is_the_same_in_every_process(fake_root: str, argv: tuple[str, ...]) -> None:
    report = run_hooks([HOOK], root=fake_root, platform="darwin", argv=argv)
    assert report["plugin_path"] == expected_plugin_path(fake_root, "macos-arm64")
    assert report["new_modules"] == []
    assert report["forbidden"] == []


def test_hook_replaces_a_plugin_path_set_before_the_app_starts(fake_root: str) -> None:
    """A ``QT_PLUGIN_PATH`` from the user's shell would make the bundle's Qt load foreign
    plugins; the hook sets the bundle's folder alone, as PyInstaller's own hook does."""
    preset = {"QT_PLUGIN_PATH": os.pathsep.join(["/opt/qt 5/plugins", "/usr/lib/qt6/plugins"])}
    report = run_hooks([HOOK], root=fake_root, platform="linux", preset=preset)
    assert report["plugin_path"] == expected_plugin_path(fake_root, "linux-x86_64")


def test_hook_with_windows_path_rules_and_external_environ() -> None:
    report = run_hooks([HOOK], root=WINDOWS_ROOT, platform="win32", use_ntpath=True)
    value = report["plugin_path"]
    assert value == expected_plugin_path(WINDOWS_ROOT, "windows-x64", use_ntpath=True)
    assert value == "C:\\Program Files\\TinyH5 Pr\u00fcfung\\_internal\\PySide6\\plugins"
    assert report["new_modules"] == []
    assert report["forbidden"] == []

    root = Path(WINDOWS_ROOT)  # only its string matters to runtime (pure string work)
    frozen_env = {
        "QT_PLUGIN_PATH": value,
        "Path": "C:\\Windows\\system32",
        "_PYI_APPLICATION_HOME_DIR": WINDOWS_ROOT,
        "_PYI_PARENT_PROCESS_LEVEL": "1",
        runtime.PYI_RESET_ENV: "1",
    }
    clean = runtime.external_environ(frozen_env, platform="win32", frozen=True, root=root)
    assert clean == {"Path": "C:\\Windows\\system32"}

    upper = runtime.external_environ(
        {"QT_PLUGIN_PATH": value.upper()}, platform="win32", frozen=True, root=root
    )
    assert "QT_PLUGIN_PATH" not in upper, "Windows paths ignore case"

    own = "D:\\Qt Plugins"
    mixed = runtime.external_environ(
        {"QT_PLUGIN_PATH": f"{value};{own}"}, platform="win32", frozen=True, root=root
    )
    assert mixed["QT_PLUGIN_PATH"] == own


# ---------------------------------------------------------------------------------------------
# the hook against W1-A's runtime (3.2, 3.12)
# ---------------------------------------------------------------------------------------------
def _host_target() -> str:
    if sys.platform == "win32":
        return "windows-x64"
    return "macos-arm64" if sys.platform == "darwin" else "linux-x86_64"


def test_runtime_forgets_what_the_hook_set(fake_root: str, monkeypatch: pytest.MonkeyPatch) -> None:
    target = _host_target()
    value = run_hooks([HOOK], root=fake_root, platform=sys.platform)["plugin_path"]
    assert value == expected_plugin_path(fake_root, target)

    monkeypatch.setattr(runtime, "is_frozen", lambda: True)
    monkeypatch.setattr(runtime, "bundle_root", lambda: Path(fake_root))
    environ = {"QT_PLUGIN_PATH": value, "HOME": "/home/someone"}
    assert runtime.forget_bundle_qt_environ(environ) == ["QT_PLUGIN_PATH"]
    assert environ == {"HOME": "/home/someone"}
    assert runtime.forget_bundle_qt_environ(environ) == [], "a second call changes nothing"

    own = os.path.join(os.sep, "opt", "qt plugins")
    environ = {"QT_PLUGIN_PATH": os.pathsep.join([value, own])}
    assert runtime.forget_bundle_qt_environ(environ) == ["QT_PLUGIN_PATH"]
    assert environ == {"QT_PLUGIN_PATH": own}


@pytest.mark.parametrize("platform", ["darwin", "linux"])
def test_external_environ_drops_what_the_hook_set(platform: str) -> None:
    # A macOS or Linux bundle: the hook joins with POSIX rules and the lists are ":"-separated on
    # every host. The root is the string the Path that runtime receives gives on this host: the
    # POSIX path itself, or on a Windows host the same path with backslashes (a temporary folder
    # there would bring a drive's ":" into a ":" list).
    root = Path(POSIX_ROOT)
    target = "macos-arm64" if platform == "darwin" else "linux-x86_64"
    report = run_hooks([HOOK], root=str(root), platform=platform, use_posixpath=True)
    value = report["plugin_path"]
    assert value == posixpath.join(str(root), *rules.qt_plugin_prefix(target).split("/"))
    frozen_env = {
        "QT_PLUGIN_PATH": value,
        "PATH": "/usr/bin:/bin",
        "_PYI_ARCHIVE_FILE": posixpath.join(str(root), "TinyH5"),
        "LD_LIBRARY_PATH": ":".join([str(root), "/usr/lib/x86_64-linux-gnu"]),
        "LD_LIBRARY_PATH_ORIG": "/usr/lib/x86_64-linux-gnu",
    }
    clean = runtime.external_environ(frozen_env, platform=platform, frozen=True, root=root)
    assert "QT_PLUGIN_PATH" not in clean
    assert not [name for name in clean if name.startswith("_PYI_")]
    assert clean["PATH"] == "/usr/bin:/bin"
    if platform == "linux":
        assert clean["LD_LIBRARY_PATH"] == "/usr/lib/x86_64-linux-gnu"
        assert "LD_LIBRARY_PATH_ORIG" not in clean
    # From source nothing is touched, whatever the variables say.
    assert runtime.external_environ(frozen_env, platform=platform, frozen=False) == frozen_env


# ---------------------------------------------------------------------------------------------
# the hook against the spec's keep rules (rule 87)
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("target", meta.TARGETS)
def test_the_spec_keeps_the_platform_plugins_where_the_hook_points(target: str) -> None:
    system = meta.target_os(target)
    prefix = rules.qt_plugin_prefix(target)
    assert not prefix.endswith("/")
    offscreen = f"{prefix}/platforms/{OFFSCREEN[system]}"
    assert rules.keep(offscreen, target)
    if system == "windows":
        assert rules.keep(offscreen.replace("/", "\\"), target)
    assert not rules.keep(f"{prefix}/tls/{TLS[system]}", target), "trimmed under the same prefix"
    assert any(rules.pattern_matches(pattern, offscreen) for pattern in rules.REQUIRED[target])
    plugin_patterns = [p for p in rules.REQUIRED[target] if "/platforms/" in p]
    assert plugin_patterns
    assert all(pattern.startswith(prefix + "/") for pattern in plugin_patterns)
    # The other OS family's folder is not where this target's hook points.
    other = "PySide6/Qt/plugins" if system == "windows" else "PySide6/plugins"
    assert not any(pattern.startswith(other + "/") for pattern in plugin_patterns)


# ---------------------------------------------------------------------------------------------
# PyInstaller's own registry (needs the build group's PyInstaller)
# ---------------------------------------------------------------------------------------------
def _pyinstaller_version() -> str | None:
    try:
        return importlib.metadata.version("pyinstaller")
    except importlib.metadata.PackageNotFoundError:
        return None


needs_pyinstaller = pytest.mark.skipif(
    _pyinstaller_version() is None,
    reason="PyInstaller (uv's 'build' group) is not installed in this environment",
)

#: Merges every hook folder's ``rthooks.dat`` with PyInstaller's own ``_merge_rthooks``, in the
#: order ``build_main`` builds ``hookspath`` (6.22.3: the spec's folders, then the
#: ``pyinstaller40`` entry points sorted so pyinstaller-hooks-contrib comes last, then
#: ``PyInstaller/hooks``; ``PyiModuleGraph._reset`` reads them in that order, first one wins).
_REGISTRY_CHILD = r"""
import ast
import importlib.metadata
import json
import os
import sys
from collections import defaultdict

import PyInstaller
from PyInstaller.depend.analysis import PyiModuleGraph

user_dir = sys.argv[1]
dirs = [user_dir]
points = importlib.metadata.entry_points(group="pyinstaller40", name="hook-dirs")
for point in sorted(points, key=lambda p: p.module.startswith("_pyinstaller_hooks_contrib")):
    dirs.extend(point.load()())
dirs.append(os.path.join(os.path.dirname(PyInstaller.__file__), "hooks"))
graph = PyiModuleGraph.__new__(PyiModuleGraph)
graph._available_rthooks = defaultdict(list)
for folder in dirs:
    path = os.path.abspath(os.path.join(folder, "rthooks.dat"))
    try:
        with open(path, encoding="utf-8") as handle:
            data = ast.literal_eval(handle.read())
    except FileNotFoundError:
        continue
    PyiModuleGraph._merge_rthooks(graph, data, folder, path)
sys.stdout.write(json.dumps({
    "dirs": dirs,
    "rthooks": {key: list(value) for key, value in graph._available_rthooks.items()},
}))
"""


def pyinstaller_rthooks(tmp_path: Path) -> dict[str, list[str]]:
    env = _child_env()
    env["PYINSTALLER_CONFIG_DIR"] = str(tmp_path / "pyinstaller-config")  # never the home cache
    done = subprocess.run(
        [sys.executable, "-I", "-c", _REGISTRY_CHILD, str(HOOKS_DIR)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        timeout=SUBPROCESS_TIMEOUT_S,
        check=False,
    )
    assert done.returncode == 0, f"{done.stdout}\n{done.stderr}"
    data = json.loads(done.stdout)
    assert data["dirs"][0] == str(HOOKS_DIR)
    hooks: dict[str, list[str]] = data["rthooks"]
    return hooks


def _qt_keys(hooks: Mapping[str, list[str]]) -> list[str]:
    return sorted(key for key in hooks if key.split(".")[0] in FORBIDDEN)


@needs_pyinstaller
def test_pyinstaller_selects_the_replacement_hook_for_pyside6(tmp_path: Path) -> None:
    assert _pyinstaller_version() == "6.22.3", "the pinned build group's PyInstaller (3.9)"
    hooks = pyinstaller_rthooks(tmp_path)
    assert [Path(path).resolve() for path in hooks["PySide6"]] == [HOOK.resolve()], (
        "PyInstaller's own pyi_rth_pyside6 (imports PySide6.QtCore) would run in the worker"
    )
    assert "shiboken6" not in hooks


@needs_pyinstaller
@pytest.mark.parametrize("argv", [WORKER_ARGV, TRACKER_ARGV, ()], ids=["worker", "tracker", "ui"])
def test_every_qt_keyed_runtime_hook_keeps_the_process_qt_free(
    tmp_path: Path, fake_root: str, argv: tuple[str, ...]
) -> None:
    """Rule 78 for the whole registry, not only TinyH5's file: pyinstaller-hooks-contrib
    registers ``pyi_rth_pyqtgraph_multiprocess`` for ``pyqtgraph``, which the bundle collects,
    so it runs in the worker too."""
    hooks = pyinstaller_rthooks(tmp_path)
    keys = _qt_keys(hooks)
    assert "PySide6" in keys
    files = [path for key in keys for path in hooks[key]]
    report = run_hooks(files, root=fake_root, platform=sys.platform, argv=argv)
    assert report["forbidden"] == [], f"runtime hooks {files} imported {report['forbidden']}"
    assert report["new_modules"] == [], f"runtime hooks {files} imported {report['new_modules']}"
    assert report["plugin_path"] == expected_plugin_path(fake_root, _host_target())
