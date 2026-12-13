"""``ship.rules``: what a bundle keeps, prunes, requires and forbids (contract 3.10, 4.6.2, 8.1).

The ``keep`` tables hold real PyInstaller destination paths (from the probe builds [PI1][PI5]
and the PySide6 6.9.3 wheels' plugin folders); ``prune_linux_orphans`` runs on synthetic ELF
files written into ``tmp_path``; PyInstaller's own exclude list is compared when it is installed.
"""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path

import pytest
from ship import meta, rules

from tests.packaging.test_binfloor import elf

REPO = meta.REPO_ROOT
FILTERS = rules.HDF5PLUGIN_LIBS

MACOS_KEEP: list[tuple[str, bool]] = [
    ("PySide6/Qt/translations/qt_de.qm", False),
    ("PySide6/Qt/translations/qtbase_fr.qm", False),
    ("PySide6/Qt/plugins/platforms/libqcocoa.dylib", True),
    ("PySide6/Qt/plugins/platforms/libqoffscreen.dylib", True),
    ("PySide6/Qt/plugins/platforms/libqminimal.dylib", True),
    ("PySide6/Qt/plugins/styles/libqmacstyle.dylib", True),
    ("PySide6/Qt/plugins/iconengines/libqsvgicon.dylib", True),
    ("PySide6/Qt/plugins/imageformats/libqsvg.dylib", True),
    ("PySide6/Qt/plugins/imageformats/libqjpeg.dylib", False),
    ("PySide6/Qt/plugins/imageformats/libqgif.dylib", False),
    ("PySide6/Qt/plugins/imageformats/libqicns.dylib", False),
    ("PySide6/Qt/plugins/imageformats/libqico.dylib", False),
    ("PySide6/Qt/plugins/imageformats/libqmacheif.dylib", False),
    ("PySide6/Qt/plugins/imageformats/libqmacjp2.dylib", False),
    ("PySide6/Qt/plugins/imageformats/libqtga.dylib", False),
    ("PySide6/Qt/plugins/imageformats/libqtiff.dylib", False),
    ("PySide6/Qt/plugins/imageformats/libqwbmp.dylib", False),
    ("PySide6/Qt/plugins/imageformats/libqwebp.dylib", False),
    ("PySide6/Qt/plugins/tls/libqcertonlybackend.dylib", False),
    ("PySide6/Qt/plugins/tls/libqopensslbackend.dylib", False),
    ("PySide6/Qt/plugins/tls/libqsecuretransportbackend.dylib", False),
    ("PySide6/Qt/plugins/networkinformation/libqscnetworkreachability.dylib", False),
    ("PySide6/Qt/plugins/generic/libqtuiotouchplugin.dylib", False),
    ("PySide6/Qt/lib/QtCore.framework/Versions/A/QtCore", True),
    ("PySide6/Qt/lib/QtGui.framework/Versions/A/QtGui", True),
    ("PySide6/Qt/lib/QtNetwork.framework/Versions/A/QtNetwork", True),
    ("PySide6/QtCore.abi3.so", True),
    ("PySide6/QtWidgets.abi3.so", True),
    ("PySide6/QtOpenGL.abi3.so", True),
    ("PySide6/libpyside6.abi3.6.9.dylib", True),
    ("shiboken6/libshiboken6.abi3.6.9.dylib", True),
    *((f"hdf5plugin/plugins/{stem}.dylib", True) for stem in FILTERS),
    ("h5py/_conv.cpython-312-darwin.so", True),
    ("h5py/.dylibs/libhdf5.320.dylib", True),
    ("numpy/_core/_multiarray_umath.cpython-312-darwin.so", True),
    ("numpy/.dylibs/libscipy_openblas64_.dylib", True),
    ("libpython3.12.dylib", True),
    ("base_library.zip", True),
    ("pyqtgraph/colors/maps/CET-C1.csv", True),
    ("tinyh5/resources/sample.h5", True),
    ("tinyh5/resources/icons/group.svg", True),
    ("tinyh5/resources/app/tinyh5-512.png", True),
    ("tinyh5-0.1.0.dist-info/METADATA", True),
    ("tinyh5-0.1.0.dist-info/RECORD", True),
    ("tinyh5-0.1.0.dist-info/direct_url.json", False),
    ("tinyh5-0.1.0.dist-info/uv_cache.json", False),
    ("tinyh5/resources/.DS_Store", False),
    (".DS_Store", False),
    ("licenses/THIRD_PARTY_NOTICES.txt", True),
    ("licenses/hdf5plugin/zstd/LICENSE", True),
    # Linux system libraries are dropped only on Linux; the Windows plugin prefix is not trimmed.
    ("libglib-2.0.so.0", True),
    ("PySide6/plugins/imageformats/qjpeg.dll", True),
]

LINUX_KEEP: list[tuple[str, bool]] = [
    ("PySide6/Qt/translations/qt_de.qm", False),
    ("PySide6/Qt/plugins/platforms/libqxcb.so", True),
    ("PySide6/Qt/plugins/platforms/libqoffscreen.so", True),
    ("PySide6/Qt/plugins/platforms/libqminimal.so", True),
    ("PySide6/Qt/plugins/platforms/libqwayland-egl.so", True),
    ("PySide6/Qt/plugins/platforms/libqwayland-generic.so", True),
    ("PySide6/Qt/plugins/platforms/libqeglfs.so", True),
    ("PySide6/Qt/plugins/platforms/libqvnc.so", True),
    ("PySide6/Qt/plugins/platformthemes/libqgtk3.so", True),
    ("PySide6/Qt/plugins/platformthemes/libqxdgdesktopportal.so", True),
    ("PySide6/Qt/plugins/platforminputcontexts/libcomposeplatforminputcontextplugin.so", True),
    ("PySide6/Qt/plugins/platforminputcontexts/libibusplatforminputcontextplugin.so", True),
    ("PySide6/Qt/plugins/xcbglintegrations/libqxcb-glx-integration.so", True),
    ("PySide6/Qt/plugins/xcbglintegrations/libqxcb-egl-integration.so", True),
    ("PySide6/Qt/plugins/wayland-decoration-client/libbradient.so", True),
    ("PySide6/Qt/plugins/wayland-graphics-integration-client/libqt-plugin-wayland-egl.so", True),
    ("PySide6/Qt/plugins/wayland-shell-integration/libxdg-shell.so", True),
    ("PySide6/Qt/plugins/egldeviceintegrations/libqeglfs-kms-integration.so", True),
    ("PySide6/Qt/plugins/iconengines/libqsvgicon.so", True),
    ("PySide6/Qt/plugins/imageformats/libqsvg.so", True),
    ("PySide6/Qt/plugins/imageformats/libqjpeg.so", False),
    ("PySide6/Qt/plugins/imageformats/libqgif.so", False),
    ("PySide6/Qt/plugins/tls/libqopensslbackend.so", False),
    ("PySide6/Qt/plugins/networkinformation/libqglib.so", False),
    ("PySide6/Qt/plugins/generic/libqevdevkeyboardplugin.so", False),
    ("PySide6/Qt/plugins/generic/libqtuiotouchplugin.so", False),
    ("PySide6/Qt/lib/libQt6Core.so.6", True),
    ("PySide6/Qt/lib/libQt6XcbQpa.so.6", True),
    ("PySide6/QtGui.abi3.so", True),
    *((f"hdf5plugin/plugins/{stem}.so", True) for stem in FILTERS),
    ("libfontconfig.so.1", False),
    ("libglib-2.0.so.0", False),
    ("libgobject-2.0.so.0", False),
    ("libz.so.1", False),
    ("libstdc++.so.6", False),
    ("libgcc_s.so.1", False),
    ("libpng16.so.16", False),
    ("libgraphite2.so.3", False),
    ("libxcb-cursor.so.0", True),
    ("libxkbcommon-x11.so.0", True),
    ("libdbus-1.so.3", True),
    ("libpython3.12.so.1.0", True),
    ("h5py.libs/libz-a1b2c3d4.so.1", True),
    ("h5py.libs/libhdf5-1f2e3d4c.so.320.0.0", True),
    ("numpy.libs/libscipy_openblas64_-ff651d7f.so", True),
    ("PySide6/Qt/lib/libfontconfig.so.1", True),
    ("PySide6/Qt/lib/libglib-2.0.so.0", True),
    ("tinyh5-0.1.0.dist-info/direct_url.json", False),
    ("tinyh5-0.1.0.dist-info/uv_cache.json", False),
    ("tinyh5/.DS_Store", False),
    ("tinyh5/resources/sample.h5", True),
    ("licenses/APPIMAGE-RUNTIME.txt", True),
]

WINDOWS_KEEP: list[tuple[str, bool]] = [
    ("PySide6/translations/qt_de.qm", False),
    ("PySide6\\translations\\qtbase_ja.qm", False),
    ("PySide6/plugins/platforms/qwindows.dll", True),
    ("PySide6/plugins/platforms/qoffscreen.dll", True),
    ("PySide6/plugins/platforms/qminimal.dll", True),
    ("PySide6/plugins/platforms/qdirect2d.dll", True),
    ("PySide6/plugins/styles/qmodernwindowsstyle.dll", True),
    ("PySide6/plugins/iconengines/qsvgicon.dll", True),
    ("PySide6/plugins/imageformats/qsvg.dll", True),
    ("PySide6\\plugins\\imageformats\\qsvg.dll", True),
    ("PySide6/plugins/imageformats/qjpeg.dll", False),
    ("PySide6\\plugins\\imageformats\\qjpeg.dll", False),
    ("PySide6/plugins/imageformats/qgif.dll", False),
    ("PySide6/plugins/imageformats/qico.dll", False),
    ("PySide6/plugins/imageformats/qtiff.dll", False),
    ("PySide6/plugins/imageformats/qwebp.dll", False),
    ("PySide6/plugins/tls/qschannelbackend.dll", False),
    ("PySide6/plugins/tls/qopensslbackend.dll", False),
    ("PySide6/plugins/networkinformation/qnetworklistmanager.dll", False),
    ("PySide6/plugins/generic/qtuiotouchplugin.dll", False),
    ("PySide6/Qt6Core.dll", True),
    ("PySide6/Qt6Gui.dll", True),
    ("PySide6/Qt6Network.dll", True),
    # Qt's software OpenGL (Mesa llvmpipe): TinyH5 never creates an OpenGL context (gate 1)
    ("PySide6/opengl32sw.dll", False),
    ("PySide6\\opengl32sw.dll", False),
    ("PySide6/Qt6OpenGL.dll", True),
    ("PySide6/Qt6OpenGLWidgets.dll", True),
    ("PySide6/QtCore.pyd", True),
    ("PySide6/pyside6.abi3.dll", True),
    ("shiboken6/shiboken6.abi3.dll", True),
    ("python312.dll", True),
    ("python3.dll", True),
    ("VCRUNTIME140.dll", True),
    *((f"hdf5plugin/plugins/{stem}.dll", True) for stem in FILTERS),
    ("h5py/hdf5.dll", True),
    ("numpy.libs/libscipy_openblas64_-c16e4918366c6bc1f1cd71e28ca36fc0.dll", True),
    ("tinyh5\\resources\\sample.h5", True),
    ("tinyh5-0.1.0.dist-info\\direct_url.json", False),
    ("tinyh5-0.1.0.dist-info/uv_cache.json", False),
    ("tinyh5\\resources\\.DS_Store", False),
    ("libfontconfig.so.1", True),
    ("licenses/THIRD_PARTY_NOTICES.txt", True),
    # The macOS/Linux plugin prefix is not trimmed on Windows (prefixes match exactly).
    ("PySide6/Qt/plugins/imageformats/libqjpeg.so", True),
]


@pytest.mark.parametrize(
    ("target", "table"),
    [
        ("macos-arm64", MACOS_KEEP),
        ("macos-x86_64", MACOS_KEEP),
        ("linux-x86_64", LINUX_KEEP),
        ("windows-x64", WINDOWS_KEEP),
    ],
)
def test_keep_table(target: str, table: list[tuple[str, bool]]) -> None:
    assert len(table) >= 40
    wrong = [(dest, want) for dest, want in table if rules.keep(dest, target) is not want]
    assert wrong == []


def test_hdf5plugin_filters_survive_plugin_trimming() -> None:
    """A substring match on ``/plugins/`` once removed hdf5plugin's twelve libraries [PI5]."""
    assert len(FILTERS) == 12
    for target, ext in (("macos-arm64", "dylib"), ("linux-x86_64", "so"), ("windows-x64", "dll")):
        for stem in FILTERS:
            assert rules.keep(f"hdf5plugin/plugins/{stem}.{ext}", target)


def test_qt_plugin_prefix() -> None:
    assert rules.qt_plugin_prefix("macos-arm64") == "PySide6/Qt/plugins"
    assert rules.qt_plugin_prefix("macos-x86_64") == "PySide6/Qt/plugins"
    assert rules.qt_plugin_prefix("linux-x86_64") == "PySide6/Qt/plugins"
    assert rules.qt_plugin_prefix("windows-x64") == "PySide6/plugins"
    with pytest.raises(meta.ShipError):
        rules.qt_plugin_prefix("linux-arm64")


def _write(path: Path, data: bytes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return str(path)


def test_prune_linux_orphans(tmp_path: Path) -> None:
    src = tmp_path / "src"
    toc = [
        ("libpython3.12.so.1.0", _write(src / "libpython", elf(needed=["libc.so.6"])), "BINARY"),
        (
            "PySide6/Qt/plugins/platforms/libqxcb.so",
            _write(src / "qxcb", elf(needed=["libQt6XcbQpa.so.6", "libc.so.6"])),
            "BINARY",
        ),
        (
            "PySide6/Qt/lib/libQt6XcbQpa.so.6",
            _write(src / "xcbqpa", elf(needed=["libxcb-cursor.so.0", "libxkbcommon.so.0"])),
            "BINARY",
        ),
        ("libxcb-cursor.so.0", _write(src / "cursor", elf(needed=["libc.so.6"])), "BINARY"),
        ("libxkbcommon.so.0", _write(src / "xkb", elf(needed=["libc.so.6"])), "BINARY"),
        # Only the (excluded) glib family needed these: a chain of two.
        ("libmount.so.1", _write(src / "mount", elf(needed=["libblkid.so.1"])), "BINARY"),
        ("libblkid.so.1", _write(src / "blkid", elf(needed=["libuuid.so.1"])), "BINARY"),
        ("libpcre.so.1", _write(src / "pcre", elf(needed=["libpcre.so.1"])), "BINARY"),
        # Needed under its soname only.
        (
            "_struct.cpython-312-x86_64-linux-gnu.so",
            _write(src / "struct", elf(needed=["libffi.so.6"])),
            "EXTENSION",
        ),
        (
            "libffi.so.6.0.2",
            _write(src / "ffi", elf(needed=["libc.so.6"], soname="libffi.so.6")),
            "BINARY",
        ),
        # Needed through a symbolic link's name.
        ("h5py/defs.so", _write(src / "defs", elf(needed=["libsz.so.2"])), "EXTENSION"),
        ("libsz.so.2.0.1", _write(src / "sz", elf(needed=["libc.so.6"])), "BINARY"),
        ("libsz.so.2", "libsz.so.2.0.1", "SYMLINK"),
        # A link to a pruned library goes with it.
        ("libpcre.so", "libpcre.so.1", "SYMLINK"),
        ("base_library.zip", _write(src / "zip", b"PK\x03\x04"), "DATA"),
    ]
    kept, pruned = rules.prune_linux_orphans(toc)
    assert pruned == ["libblkid.so.1", "libmount.so.1", "libpcre.so", "libpcre.so.1"]
    assert [dest for dest, _src, _kind in kept] == [
        dest for dest, _src, _kind in toc if dest not in pruned
    ]


def test_prune_reports_an_unreadable_binary(tmp_path: Path) -> None:
    with pytest.raises(meta.ShipError, match="cannot read"):
        rules.prune_linux_orphans([("libgone.so.1", str(tmp_path / "missing"), "BINARY")])


def test_host_provided() -> None:
    for name in (
        "libwayland-client.so.0",
        "libxcb-dri3.so.0",
        "libGLX.so.0",
        "libglib-2.0.so.0",
        "libc.so.6",
        "libEGL.so.1",
        "libfontconfig.so.1",
    ):
        assert rules.host_provided(name), name
    for name in ("libxcb-cursor.so.0", "libxkbcommon.so.0", "libdbus-1.so.3", "libpython3.12.so"):
        assert not rules.host_provided(name), name


def test_pyinstaller_linux_excludes_equal_the_installed_pyinstaller() -> None:
    spec = importlib.util.find_spec("PyInstaller")
    if spec is None or spec.origin is None:
        pytest.skip("PyInstaller is not installed (the build dependency group)")
    source = Path(spec.origin).parent / "depend" / "dylib.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    found: set[str] | None = None
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "_unix_excludes" for t in node.targets)
            and isinstance(node.value, ast.Set)
        ):
            found = {ast.literal_eval(element) for element in node.value.elts}
    assert found is not None, f"no _unix_excludes set in {source}"
    assert set(rules.PYINSTALLER_LINUX_EXCLUDES) == found
    assert len(rules.PYINSTALLER_LINUX_EXCLUDES) == len(found)


def _static_imports(repo: Path) -> set[str]:
    names: set[str] = set()
    for path in (repo / "tinyh5").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                names.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                names.add(node.module)
                names.update(f"{node.module}.{alias.name}" for alias in node.names)
    return names


def _warm_modules(repo: Path) -> tuple[str, ...]:
    tree = ast.parse((repo / "tinyh5/ui/plot/runtime.py").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        targets: list[ast.expr] = []
        if isinstance(node, ast.AnnAssign):
            targets = [node.target]
        elif isinstance(node, ast.Assign):
            targets = node.targets
        if any(isinstance(t, ast.Name) and t.id == "WARM_MODULES" for t in targets):
            assert isinstance(node, ast.Assign | ast.AnnAssign)
            assert node.value is not None
            value = ast.literal_eval(node.value)
            assert isinstance(value, tuple)
            return value
    raise AssertionError("WARM_MODULES not found")


def test_hidden_imports_cover_warm_modules_and_every_module_file() -> None:
    hidden = rules.hidden_imports()
    assert hidden[:4] == list(rules.WARM_BY_NAME)
    assert len(hidden) == len(set(hidden))
    static = _static_imports(REPO)
    warm = _warm_modules(REPO)
    by_name = [name for name in warm if name not in static]
    assert by_name  # QtOpenGL, QtOpenGLWidgets and QtTest are imported only by name
    assert set(by_name) <= set(hidden)
    assert set(by_name) <= set(rules.WARM_BY_NAME) <= set(warm)
    files: set[str] = set()
    for path in (REPO / "tinyh5").rglob("*.py"):
        if "__pycache__" in path.parts:
            continue
        parts = path.relative_to(REPO).with_suffix("").parts
        files.add(".".join(parts[:-1] if parts[-1] == "__init__" else parts))
    assert files <= set(hidden)
    assert {"tinyh5", "tinyh5.__main__", "tinyh5.app", "tinyh5.services.associations"} <= files
    assert set(hidden) - set(rules.WARM_BY_NAME) == files


def test_tinyh5_modules_of_a_fake_package(tmp_path: Path) -> None:
    for rel in (
        "tinyh5/__init__.py",
        "tinyh5/app.py",
        "tinyh5/core/__init__.py",
        "tinyh5/core/slicer.py",
        "tinyh5/resources/__init__.py",
        "tinyh5/resources/sample.h5",
        "tinyh5/core/__pycache__/slicer.cpython-312.py",
        "tinyh5/not-a-package/helper.py",
    ):
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("")
    assert rules.tinyh5_modules(tmp_path) == [
        "tinyh5",
        "tinyh5.app",
        "tinyh5.core",
        "tinyh5.core.slicer",
        "tinyh5.resources",
    ]
    with pytest.raises(meta.ShipError):
        rules.tinyh5_modules(tmp_path / "nowhere")


def _dynamic_import_constants(repo: Path) -> set[str]:
    """Module names TinyH5 imports by a constant through ``importlib.import_module``, directly
    or through a function that passes its parameter on (one level, e.g. ``_optional_version``)."""
    trees = [ast.parse(p.read_text(encoding="utf-8")) for p in (repo / "tinyh5").rglob("*.py")]

    def is_import_module(call: ast.Call) -> bool:
        func = call.func
        return (isinstance(func, ast.Attribute) and func.attr == "import_module") or (
            isinstance(func, ast.Name) and func.id == "import_module"
        )

    names: set[str] = set()
    forwarders: set[str] = set()
    for tree in trees:
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and is_import_module(node) and node.args:
                arg = node.args[0]
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    names.add(arg.value)
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                params = {a.arg for a in node.args.args}
                for inner in ast.walk(node):
                    if (
                        isinstance(inner, ast.Call)
                        and is_import_module(inner)
                        and inner.args
                        and isinstance(inner.args[0], ast.Name)
                        and inner.args[0].id in params
                    ):
                        forwarders.add(node.name)
    for tree in trees:
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name | ast.Attribute)
                and (node.func.id if isinstance(node.func, ast.Name) else node.func.attr)
                in forwarders
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)
            ):
                names.add(node.args[0].value)
    return names


def test_every_constant_dynamic_import_is_collected() -> None:
    dynamic = _dynamic_import_constants(REPO)
    assert "hdf5plugin" in dynamic  # core.util.library_versions -> _optional_version
    collected = set(rules.hidden_imports()) | _static_imports(REPO)
    missing = sorted(name for name in dynamic if name not in collected)
    assert missing == []
    assert not dynamic & rules.EXCLUDES


def test_excludes() -> None:
    for name in ("PySide6.QtNetwork", "PySide6.QtQml", "tkinter", "pytest", "psutil", "pandas"):
        assert name in rules.EXCLUDES
    assert not set(rules.WARM_BY_NAME) & rules.EXCLUDES
    assert "pyqtgraph.exporters" not in rules.EXCLUDES
    assert len(rules.EXCLUDES) == 29


def test_required_patterns_per_target() -> None:
    icons = sorted((REPO / "tinyh5/resources/icons").glob("*.svg"))
    assert len(icons) == 30
    for target in meta.TARGETS:
        required = rules.REQUIRED[target]
        assert len(required) == len(set(required))
        assert sum(p.startswith("hdf5plugin/plugins/libh5") for p in required) == 12
        assert sum(p.startswith("tinyh5/resources/icons/") for p in required) == 30
        assert sum(p.startswith("tinyh5/resources/app/tinyh5-") for p in required) == 8
        assert "tinyh5/resources/sample.h5" in required
        assert "tinyh5-*.dist-info/METADATA" in required
        for name in ("THIRD_PARTY_NOTICES", "LGPL-RELINKING", "QT-THIRD-PARTY", "PYTHON-RUNTIME"):
            assert f"licenses/{name}.txt" in required
        linux = target == "linux-x86_64"
        assert ("licenses/APPIMAGE-RUNTIME.txt" in required) is linux
        assert ("licenses/LGPL-2.1.txt" in required) is linux
        assert ("licenses/ICU-LICENSE.txt" in required) is linux
        assert ("licenses/LIBAEC-LICENSE.txt" in required) is linux
    assert "PySide6/Qt/plugins/platforms/libqcocoa.dylib" in rules.REQUIRED["macos-arm64"]
    assert "PySide6/Qt/plugins/platforms/libqxcb.so" in rules.REQUIRED["linux-x86_64"]
    assert "PySide6/plugins/platforms/qwindows.dll" in rules.REQUIRED["windows-x64"]
    assert "PySide6/plugins/platforms/qoffscreen.dll" in rules.REQUIRED["windows-x64"]
    assert "PySide6/plugins/imageformats/qsvg.dll" in rules.REQUIRED["windows-x64"]
    assert "PySide6/Qt/plugins/iconengines/libqsvgicon.so" in rules.REQUIRED["linux-x86_64"]
    assert "libpython3.*.dylib" in rules.REQUIRED["macos-x86_64"]
    assert "python3[0-9]*.dll" in rules.REQUIRED["windows-x64"]


def test_pattern_matching() -> None:
    match = rules.pattern_matches
    assert match("tests", "tests")
    assert not match("tests", "numpy/tests")
    assert match("**/.DS_Store", ".DS_Store")
    assert match("**/.DS_Store", "a/b/.DS_Store")
    assert match("**/*.h5", "tinyh5/resources/sample.h5")
    assert not match("*.h5", "tinyh5/sample.h5")
    assert match("**/QtQml*", "PySide6/Qt/lib/QtQml.framework")
    assert match("**/QtQml*", "PySide6\\QtQml.pyd")
    assert match("python3[0-9]*.dll", "python312.dll")
    assert not match("python3[0-9]*.dll", "python3.dll")
    assert match("libpython3.*.so*", "libpython3.12.so.1.0")
    assert match("tinyh5-*.dist-info/METADATA", "tinyh5-1.2.3rc1.dist-info/METADATA")
    assert not match("tinyh5-*.dist-info/METADATA", "tinyh5-1.2.3.dist-info/sub/METADATA")
    assert match("a/**", "a/b/c")
    assert match("a/**/z", "a/z")
    assert match("a/?.txt", "a/b.txt")
    assert not match("a/?.txt", "a/bc.txt")
    assert match("[!x]y", "ay")
    assert not match("[!x]y", "xy")
    assert match("a+b(c)", "a+b(c)")


def test_forbidden_list() -> None:
    assert {"PySide6/Qt/translations", "PySide6/translations", "tests", "fixtures", "scripts"} <= (
        set(rules.FORBIDDEN)
    )
    for pattern in (
        "**/QtNetwork.abi3.so",
        "**/QtNetwork.pyd",
        "**/QtQml*",
        "**/*.h5",
        "**/direct_url.json",
        "**/.DS_Store",
        "libglib-2.0.so.0",
        "libgthread-2.0.so.0",
        "PySide6/opengl32sw.dll",
    ):
        assert pattern in rules.FORBIDDEN
    assert rules.pattern_matches("PySide6/opengl32sw.dll", "PySide6\\opengl32sw.dll")
    assert frozenset({"PySide6/opengl32sw.dll"}) == rules.QT_SOFTWARE_GL
    assert {"tinyh5/resources/sample.h5"} == rules.FORBIDDEN_ALLOWED


def test_size_limits() -> None:
    mib = 1024 * 1024
    assert {
        "macos-arm64": (150 * mib, 50_000_000),
        "macos-x86_64": (170 * mib, 60_000_000),
        "windows-x64": (250 * mib, 110_000_000),
        "linux-x86_64": (260 * mib, 140_000_000),
    } == rules.SIZE_LIMITS
    assert len(rules.LINUX_SYSTEM_LIBS) == 27
    assert set(rules.QT_IMAGEFORMATS) == {"qsvg"}
    assert "tls" not in rules.QT_PLUGIN_GROUPS
    assert "egldeviceintegrations" in rules.QT_PLUGIN_GROUPS
