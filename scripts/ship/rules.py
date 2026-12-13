"""What a TinyH5 bundle collects, drops, must hold and must not hold, and how big it may be
(Milestone 6 contract 3.2, 3.10, 4.6.2; rules 84 and 87).

Standard library only. The PyInstaller spec reads these rules through ``sys.path`` (its logic
lives here, not in the spec), and ``ship.bundlecheck`` checks a built bundle against them.

Destination paths are PyInstaller TOC names: relative to the bundle's ``_MEIPASS`` (the
``_internal`` folder, or ``TinyH5.app/Contents/Frameworks`` with its ``Resources`` twin on macOS),
with ``/`` or ``\\`` separators. Patterns (:data:`REQUIRED`, :data:`FORBIDDEN`) are globs over
such paths with ``/`` separators: ``*`` and ``?`` stay inside one path segment, ``[...]`` is a
character class, and a ``**`` segment spans any number of segments (none included).

Only PySide6's own plugin folder is trimmed (rule 87): ``PySide6/Qt/plugins/`` on macOS and Linux,
``PySide6/plugins/`` on Windows, matched as path prefixes; hdf5plugin's ``plugins`` folder holds
its twelve filter libraries and is never touched.
"""

from __future__ import annotations

import functools
import mmap
import os
import re
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Final

from ship import binfloor, meta

__all__ = [
    "APP_ICON_SIZES",
    "DIST_INFO_DROPS",
    "EXCLUDES",
    "FORBIDDEN",
    "FORBIDDEN_ALLOWED",
    "HDF5PLUGIN_LIBS",
    "LINUX_SYSTEM_LIBS",
    "PYINSTALLER_LINUX_EXCLUDES",
    "QT_IMAGEFORMATS",
    "QT_PLUGIN_GROUPS",
    "QT_SOFTWARE_GL",
    "QT_TRANSLATION_PREFIXES",
    "REQUIRED",
    "SIZE_LIMITS",
    "WARM_BY_NAME",
    "hidden_imports",
    "host_provided",
    "keep",
    "pattern_matches",
    "prune_linux_orphans",
    "qt_plugin_prefix",
    "tinyh5_modules",
]

#: Modules the bundle never contains: unused Qt modules, test tools, other Qt bindings and
#: libraries TinyH5 never imports. pyqtgraph's ``exporters`` stay collectable (R13 keeps TinyH5
#: from importing them; pyqtgraph itself may).
EXCLUDES: Final[frozenset[str]] = frozenset(
    {
        "tkinter",
        "_tkinter",
        "PySide6.QtNetwork",
        "PySide6.QtDBus",
        "PySide6.QtQml",
        "PySide6.QtQuick",
        "PySide6.QtQuickWidgets",
        "PySide6.QtSql",
        "PySide6.QtXml",
        "PySide6.QtPrintSupport",
        "PySide6.QtDesigner",
        "PySide6.QtHelp",
        "PySide6.QtUiTools",
        "PySide6.QtConcurrent",
        "PySide6.QtSvgWidgets",
        "pyqtgraph.opengl",
        "pyqtgraph.examples",
        "pyqtgraph.jupyter",
        "IPython",
        "matplotlib",
        "pandas",
        "tables",
        "scipy",
        "PyQt5",
        "PyQt6",
        "PySide2",
        "pytest",
        "_pytest",
        "psutil",
    }
)

#: The PySide modules of ``ui.plot.runtime.WARM_MODULES`` that TinyH5 imports only by name
#: (``importlib.import_module``), so PyInstaller's analysis cannot see them.
WARM_BY_NAME: Final = (
    "PySide6.QtSvg",
    "PySide6.QtOpenGL",
    "PySide6.QtOpenGLWidgets",
    "PySide6.QtTest",
)

#: Qt plugin groups the bundle keeps (3.2); every other group under the plugin folder goes.
QT_PLUGIN_GROUPS: Final[frozenset[str]] = frozenset(
    {
        "platforms",
        "styles",
        "iconengines",
        "imageformats",
        "platformthemes",
        "platforminputcontexts",
        "xcbglintegrations",
        "wayland-decoration-client",
        "wayland-graphics-integration-client",
        "wayland-shell-integration",
        "egldeviceintegrations",
    }
)
#: The one image format plugin kept: PNG is built into QtGui and TinyH5 reads no other format.
QT_IMAGEFORMATS: Final = frozenset({"qsvg"})
#: Qt's translations (TinyH5 installs no Qt translator besides its one-string menu translator).
QT_TRANSLATION_PREFIXES: Final = ("PySide6/Qt/translations/", "PySide6/translations/")
#: Files of a ``.dist-info`` folder that hold the builder's absolute paths (3.5).
DIST_INFO_DROPS: Final = frozenset({"direct_url.json", "uv_cache.json"})
#: Qt's software OpenGL fallback (Mesa llvmpipe, 20.6 MB, MIT with LLVM's Apache-2.0) that
#: PyInstaller's PySide6 hook collects on Windows. TinyH5 paints with the raster engine and never
#: creates an OpenGL context (``useOpenGL`` is off, rule 27), so it is dropped (gate 1 review).
QT_SOFTWARE_GL: Final = frozenset({"PySide6/opengl32sw.dll"})

#: Linux libraries taken from the host, never bundled at the top of ``_internal`` (3.10): the
#: AppImage excludelist's [AI2], the glib family (EL8's glib 2.56 is older than every glibc-2.31
#: desktop's and would break the host's GTK) and two freetype/harfbuzz dependencies.
LINUX_SYSTEM_LIBS: Final[frozenset[str]] = frozenset(
    {
        "libfontconfig.so.1",
        "libfreetype.so.6",
        "libharfbuzz.so.0",
        "libX11.so.6",
        "libX11-xcb.so.1",
        "libxcb.so.1",
        "libexpat.so.1",
        "libuuid.so.1",
        "libz.so.1",
        "libstdc++.so.6",
        "libgcc_s.so.1",
        "libasound.so.2",
        "libgbm.so.1",
        "libdrm.so.2",
        "libfribidi.so.0",
        "libGL.so.1",
        "libEGL.so.1",
        "libGLX.so.0",
        "libOpenGL.so.0",
        "libGLdispatch.so.0",
        "libglib-2.0.so.0",
        "libgobject-2.0.so.0",
        "libgio-2.0.so.0",
        "libgmodule-2.0.so.0",
        "libgthread-2.0.so.0",
        "libpng16.so.16",
        "libgraphite2.so.3",
    }
)
_GLIB_FAMILY: Final = (
    "libglib-2.0.so.0",
    "libgobject-2.0.so.0",
    "libgio-2.0.so.0",
    "libgmodule-2.0.so.0",
    "libgthread-2.0.so.0",
)

#: ``_unix_excludes`` of PyInstaller 6.22.3's ``depend/dylib.py`` (lines 183-226), verbatim:
#: libraries PyInstaller never bundles on Linux, so the host must provide them [PI6].
#: PyInstaller keeps them in a set; ``tests/packaging/test_ship_rules.py`` compares as sets.
PYINSTALLER_LINUX_EXCLUDES: Final[tuple[str, ...]] = (
    r"libc\.so(\..*)?",
    r"libdl\.so(\..*)?",
    r"libm\.so(\..*)?",
    r"libpthread\.so(\..*)?",
    r"librt\.so(\..*)?",
    r"libthread_db\.so(\..*)?",
    r"ld-linux\.so(\..*)?",
    r"libBrokenLocale\.so(\..*)?",
    r"libanl\.so(\..*)?",
    r"libcidn\.so(\..*)?",
    r"libcrypt\.so(\..*)?",
    r"libnsl\.so(\..*)?",
    r"libnss_compat.*\.so(\..*)?",
    r"libnss_dns.*\.so(\..*)?",
    r"libnss_files.*\.so(\..*)?",
    r"libnss_hesiod.*\.so(\..*)?",
    r"libnss_nis.*\.so(\..*)?",
    r"libnss_nisplus.*\.so(\..*)?",
    r"libresolv\.so(\..*)?",
    r"libutil\.so(\..*)?",
    r"libE?(Open)?GLX?(ESv1_CM|ESv2)?(dispatch)?\.so(\..*)?",
    r"libdrm\.so(\..*)?",
    r"nvidia_drv\.so",
    r"libglxserver_nvidia\.so(\..*)?",
    r"libnvidia-egl-(gbm|wayland)\.so(\..*)?",
    r"libnvidia-(cfg|compiler|e?glcore|glsi|glvkspirv|rtcore|allocator|tls|ml)\.so(\..*)?",
    r"lib(EGL|GLX)_nvidia\.so(\..*)?",
    r"libcuda\.so(\..*)?",
    r"libcudadebugger\.so(\..*)?",
    r"libxcb\.so(\..*)?",
    r"libxcb-dri.*\.so(\..*)?",
    r"libwayland-(client|cursor|egl|server)\.so(\..*)?",
)
# PyInstaller compiles its list with re.IGNORECASE; host_provided matches the same way, in full.
_HOST_PROVIDED: Final = re.compile(
    "(?:" + "|".join(f"(?:{expr})" for expr in PYINSTALLER_LINUX_EXCLUDES) + ")", re.IGNORECASE
)

#: hdf5plugin's twelve filter libraries (file stems; ``.dylib``, ``.so`` or ``.dll``).
HDF5PLUGIN_LIBS: Final = (
    "libh5blosc",
    "libh5blosc2",
    "libh5bshuf",
    "libh5bzip2",
    "libh5fcidecomp",
    "libh5htj2k",
    "libh5lz4",
    "libh5sperr",
    "libh5sz",
    "libh5sz3",
    "libh5zfp",
    "libh5zstd",
)
#: Pixel sizes of the window and Linux desktop icons ``tinyh5/resources/app/tinyh5-<n>.png``.
APP_ICON_SIZES: Final = (16, 24, 32, 48, 64, 128, 256, 512)
_UI_ICONS_DIR: Final = meta.REPO_ROOT / "tinyh5" / "resources" / "icons"

_MiB: Final = 1024 * 1024
#: (bundle bytes, installer bytes) per target: macOS arm64 from measurements (134 MB bundle,
#: 40.8 MB ``.dmg`` [PI5][DM1]); the others are ceilings until the first CI run reports them.
SIZE_LIMITS: Final[dict[str, tuple[int, int]]] = {
    "macos-arm64": (150 * _MiB, 50_000_000),
    "macos-x86_64": (170 * _MiB, 60_000_000),
    "windows-x64": (250 * _MiB, 110_000_000),
    "linux-x86_64": (260 * _MiB, 140_000_000),
}


def qt_plugin_prefix(target: str) -> str:
    """PySide6's Qt plugin folder relative to ``_MEIPASS`` (no trailing slash)."""
    return "PySide6/plugins" if meta.target_os(target) == "windows" else "PySide6/Qt/plugins"


def _identifier_path(parts: Sequence[str]) -> bool:
    return all(part.isidentifier() for part in parts)


def tinyh5_modules(repo: Path = meta.REPO_ROOT) -> list[str]:
    """Every module of the ``tinyh5`` package, found by walking ``<repo>/tinyh5`` (no import):
    packages by their ``__init__.py``, modules by their ``.py`` file, ``__main__`` included."""
    root = repo / "tinyh5"
    if not (root / "__init__.py").is_file():
        raise meta.ShipError(f"{root} is not the tinyh5 package")
    names: set[str] = set()
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(
            name for name in dirnames if name != "__pycache__" and not name.startswith(".")
        )
        rel = Path(dirpath).relative_to(repo).parts
        if not _identifier_path(rel):
            dirnames[:] = []
            continue
        for filename in filenames:
            if not filename.endswith(".py"):
                continue
            stem = filename[: -len(".py")]
            parts = rel if stem == "__init__" else (*rel, stem)
            if _identifier_path(parts):
                names.add(".".join(parts))
    return sorted(names)


def hidden_imports(repo: Path = meta.REPO_ROOT) -> list[str]:
    """The spec's ``hiddenimports``: :data:`WARM_BY_NAME` and every ``tinyh5`` module, so the
    self-test's ``imports`` phase finds each module the app may import by name."""
    return [*WARM_BY_NAME, *tinyh5_modules(repo)]


def host_provided(name: str) -> bool:
    """True for a Linux library the host provides: one of :data:`LINUX_SYSTEM_LIBS` or a name
    one of :data:`PYINSTALLER_LINUX_EXCLUDES` matches in full."""
    return name in LINUX_SYSTEM_LIBS or _HOST_PROVIDED.fullmatch(name) is not None


def _plugin_stem(filename: str, target: str) -> str:
    stem = filename.split(".", 1)[0]
    return stem if meta.target_os(target) == "windows" else stem.removeprefix("lib")


def keep(dest: str, target: str) -> bool:
    """Whether the bundle keeps the TOC entry ``dest``: False for Qt translations, Qt plugin
    groups and image formats outside the lists, Qt's software OpenGL (:data:`QT_SOFTWARE_GL`), the
    top-level :data:`LINUX_SYSTEM_LIBS` on Linux, ``*.dist-info/direct_url.json`` and
    ``uv_cache.json``, and every ``.DS_Store``."""
    path = dest.replace("\\", "/")
    parts = path.split("/")
    name = parts[-1]
    if name == ".DS_Store":
        return False
    if len(parts) >= 2 and parts[-2].endswith(".dist-info") and name in DIST_INFO_DROPS:
        return False
    if path.startswith(QT_TRANSLATION_PREFIXES) or path in QT_SOFTWARE_GL:
        return False
    prefix = qt_plugin_prefix(target) + "/"
    if path.startswith(prefix):
        group, _, rest = path[len(prefix) :].partition("/")
        if group not in QT_PLUGIN_GROUPS:
            return False
        if group == "imageformats" and _plugin_stem(rest, target) not in QT_IMAGEFORMATS:
            return False
    return not (meta.target_os(target) == "linux" and len(parts) == 1 and name in LINUX_SYSTEM_LIBS)


def _elf_names(src: str) -> tuple[list[str], str | None]:
    """``(DT_NEEDED names, DT_SONAME)`` of the file ``src``; ``([], None)`` for a non-ELF file."""
    try:
        with open(src, "rb") as handle:
            if os.fstat(handle.fileno()).st_size < 4 or handle.read(4) != b"\x7fELF":
                return [], None
            with mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as data:
                return binfloor.elf_needed(data), binfloor.elf_soname(data)
    except (OSError, ValueError) as exc:
        raise meta.ShipError(f"cannot read the collected binary {src}: {exc}") from exc


def _is_candidate(dest: str) -> bool:
    """A top-level ``lib*.so*`` of ``_internal`` that pruning may remove (``libpython*`` never:
    the bootloader opens it by name)."""
    name = dest.replace("\\", "/")
    return (
        "/" not in name
        and name.startswith("lib")
        and not name.startswith("libpython")
        and (name.endswith(".so") or ".so." in name)
    )


def prune_linux_orphans(
    binaries: Sequence[tuple[str, str, str]],
) -> tuple[list[tuple[str, str, str]], list[str]]:
    """Remove, until nothing changes, every top-level ``lib*.so*`` entry that no kept ELF file
    names in ``DT_NEEDED`` (3.10): what only the excluded host libraries needed.

    ``binaries`` are PyInstaller TOC entries ``(dest, src, typecode)``; a ``SYMLINK`` entry's
    ``src`` is its target relative to ``dest``'s folder, and it goes with its target. A library
    counts as needed under its file name, its ``DT_SONAME`` and the names of symbolic links to
    it. Returns the kept entries in their order and the sorted pruned top-level names."""
    entries = list(binaries)
    norm = [dest.replace("\\", "/") for dest, _src, _type in entries]
    needs: list[list[str]] = []
    aliases: list[set[str]] = []
    index_of = {dest: i for i, dest in enumerate(norm)}
    link_target: dict[int, int] = {}
    for i, (_dest, src, typecode) in enumerate(entries):
        if typecode == "SYMLINK":
            pointee = os.path.normpath(os.path.join(os.path.dirname(norm[i]), src))
            pointee = pointee.replace("\\", "/")
            if pointee in index_of:
                link_target[i] = index_of[pointee]
            needs.append([])
            aliases.append({norm[i]})
            continue
        needed, soname = _elf_names(src)
        needs.append(needed)
        aliases.append({norm[i].rsplit("/", 1)[-1]} | ({soname} if soname else set()))
    for link, linked in link_target.items():
        aliases[linked].add(norm[link].rsplit("/", 1)[-1])
    alive = [True] * len(entries)
    while True:
        counts: Counter[str] = Counter()
        for i, needed in enumerate(needs):
            if alive[i]:
                counts.update(set(needed))
        dropped = [
            i
            for i in range(len(entries))
            if alive[i]
            and entries[i][2] != "SYMLINK"
            and _is_candidate(norm[i])
            and not any(counts[name] - (name in needs[i]) > 0 for name in aliases[i])
        ]
        if not dropped:
            break
        for i in dropped:
            alive[i] = False
    for link, linked in link_target.items():
        if not alive[linked]:
            alive[link] = False
    kept = [entry for i, entry in enumerate(entries) if alive[i]]
    pruned = sorted(norm[i] for i in range(len(entries)) if not alive[i] and "/" not in norm[i])
    return kept, pruned


def _ui_icons() -> tuple[str, ...]:
    if not _UI_ICONS_DIR.is_dir():
        return ()
    return tuple(sorted(f"tinyh5/resources/icons/{p.name}" for p in _UI_ICONS_DIR.glob("*.svg")))


def _required(target: str) -> tuple[str, ...]:
    system = meta.target_os(target)
    plugins = qt_plugin_prefix(target)
    if system == "windows":
        lib_ext, plugin = ".dll", "{}.dll"
        python = "python3[0-9]*.dll"
        platform = "qwindows"
    else:
        lib_ext = ".dylib" if system == "macos" else ".so"
        plugin = "lib{}" + lib_ext
        python = "libpython3.*.dylib" if system == "macos" else "libpython3.*.so*"
        platform = "qcocoa" if system == "macos" else "qxcb"
    licenses = [
        "licenses/THIRD_PARTY_NOTICES.txt",
        "licenses/LGPL-RELINKING.txt",
        "licenses/QT-THIRD-PARTY.txt",
        "licenses/PYTHON-RUNTIME.txt",
    ]
    if system == "linux":
        licenses += [
            "licenses/APPIMAGE-RUNTIME.txt",
            "licenses/LGPL-2.1.txt",
            "licenses/ICU-LICENSE.txt",
            "licenses/LIBAEC-LICENSE.txt",
        ]
    return (
        f"{plugins}/platforms/{plugin.format('qoffscreen')}",
        f"{plugins}/platforms/{plugin.format(platform)}",
        f"{plugins}/iconengines/{plugin.format('qsvgicon')}",
        f"{plugins}/imageformats/{plugin.format('qsvg')}",
        *(f"hdf5plugin/plugins/{stem}{lib_ext}" for stem in HDF5PLUGIN_LIBS),
        *licenses,
        "tinyh5/resources/sample.h5",
        *_ui_icons(),
        *(f"tinyh5/resources/app/tinyh5-{size}.png" for size in APP_ICON_SIZES),
        "tinyh5-*.dist-info/METADATA",
        python,
    )


#: Glob patterns (relative to ``_MEIPASS``) that must each match a file of the bundle: the
#: platform plugins, the SVG icon engine and image format, hdf5plugin's twelve filters, the
#: licence notices, the sample file, the UI and app icons, the dist-info and the Python library.
REQUIRED: Final[dict[str, tuple[str, ...]]] = {target: _required(target) for target in meta.TARGETS}

#: Glob patterns (relative to ``_MEIPASS``) no path of the bundle may match: Qt translations,
#: the repository's tests, fixtures and scripts, the excluded Qt network and QML modules, Qt's
#: software OpenGL, HDF5 files other than the sample, builder paths, Finder files and, on Linux,
#: the glib family.
FORBIDDEN: Final[tuple[str, ...]] = (
    "PySide6/Qt/translations",
    "PySide6/translations",
    "tests",
    "fixtures",
    "scripts",
    "**/QtNetwork.abi3.so",
    "**/QtNetwork.pyd",
    "**/QtQml*",
    "**/*Qt6Qml*",
    "**/*pyside6qml*",
    *sorted(QT_SOFTWARE_GL),
    "**/*.h5",
    "**/direct_url.json",
    "**/.DS_Store",
    *_GLIB_FAMILY,
)
#: Paths a :data:`FORBIDDEN` pattern matches that are allowed anyway.
FORBIDDEN_ALLOWED: Final = frozenset({"tinyh5/resources/sample.h5"})


def _segment_regex(segment: str) -> str:
    out: list[str] = []
    i = 0
    while i < len(segment):
        char = segment[i]
        if char == "*":
            out.append("[^/]*")
        elif char == "?":
            out.append("[^/]")
        elif char == "[" and "]" in segment[i + 2 :]:
            close = segment.index("]", i + 2)
            body = segment[i + 1 : close]
            if body.startswith("!"):
                body = "^" + body[1:]
            out.append("[" + body.replace("\\", "\\\\") + "]")
            i = close
        else:
            out.append(re.escape(char))
        i += 1
    return "".join(out)


@functools.cache
def _pattern(pattern: str) -> re.Pattern[str]:
    pieces: list[str] = []
    segments = pattern.split("/")
    for index, segment in enumerate(segments):
        last = index == len(segments) - 1
        if segment == "**":
            pieces.append(".*" if last else "(?:[^/]+/)*")
        else:
            pieces.append(_segment_regex(segment) + ("" if last else "/"))
    return re.compile("".join(pieces))


def pattern_matches(pattern: str, path: str) -> bool:
    """Whether the ``/``-separated ``path`` matches the glob ``pattern`` (module docstring)."""
    return _pattern(pattern).fullmatch(path.replace("\\", "/")) is not None
