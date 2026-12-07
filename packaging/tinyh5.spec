# TinyH5's PyInstaller spec (Milestone 6 contract 3.10): a one-folder bundle for one target.
#
# Run only through scripts/build_release.py (uv run --no-sync python ...), which sets the inputs:
# TINYH5_TARGET, TINYH5_VERSION, TINYH5_LICENSES_DIR (ship.licenses.collect's folder),
# TINYH5_VERSION_FILE (Windows) and TINYH5_PRUNED_FILE / TINYH5_SYSTEM_LIBS_FILE (Linux outputs).
# The rules live in scripts/ship (rules, meta, build), read through sys.path; this file only
# wires them into PyInstaller. packaging/ is not a Python package (rule 90).
import os
import site
import sys

from PyInstaller.utils.hooks import collect_data_files, copy_metadata

REPO = os.path.dirname(os.path.abspath(SPECPATH))  # noqa: F821  (PyInstaller defines SPECPATH)
sys.path.insert(0, os.path.join(REPO, "scripts"))
from ship import build, meta, rules  # noqa: E402

TARGET = meta.check_target(os.environ["TINYH5_TARGET"])
VERSION = os.environ["TINYH5_VERSION"]
SYSTEM = meta.target_os(TARGET)
ICONS = os.path.join(REPO, "packaging", "icons")

a = Analysis(  # noqa: F821
    [os.path.join(REPO, "tinyh5", "__main__.py")],
    pathex=[REPO],
    datas=(
        collect_data_files("tinyh5", excludes=["**/__pycache__", "**/.DS_Store"])
        + copy_metadata("tinyh5")
        + [(os.environ["TINYH5_LICENSES_DIR"], "licenses")]
    ),
    hiddenimports=rules.hidden_imports(),
    excludes=sorted(rules.EXCLUDES),
    hookspath=[os.path.join(REPO, "packaging", "pyinstaller")],
    noarchive=False,
    optimize=0,
)
# Trim Qt translations, unused plugin groups and image formats, builder paths, Finder files and
# (Linux) the host's own libraries; only PySide6's plugin folder is trimmed (rule 87).
a.binaries = [entry for entry in a.binaries if rules.keep(entry[0], TARGET)]
a.datas = [entry for entry in a.datas if rules.keep(entry[0], TARGET)]

# Every collected module must belong to a distribution whose licence the installers carry.
foreign = build.foreign_distributions([*a.pure, *a.binaries, *a.datas])
if foreign:
    listed = "; ".join(f"{dist} ({', '.join(tops)})" for dist, tops in sorted(foreign.items()))
    raise SystemExit(
        f"tinyh5.spec: the bundle would include {listed}, which ship.licenses.RUNTIME_DISTS "
        "does not cover: add its licence (and an About notice) or exclude it"
    )

if SYSTEM == "linux":
    # What only the excluded host libraries needed goes too; both lists go to the build report.
    a.binaries, pruned = rules.prune_linux_orphans(a.binaries)
    build.write_json_list(os.environ["TINYH5_PRUNED_FILE"], pruned)
    prefixes = [sys.base_prefix, sys.prefix, *site.getsitepackages()]
    build.write_json_list(
        os.environ["TINYH5_SYSTEM_LIBS_FILE"], build.system_libraries(a.binaries, prefixes)
    )

pyz = PYZ(a.pure)  # noqa: F821
exe = EXE(  # noqa: F821
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name=meta.APP_NAME,
    console=False,
    argv_emulation=False,
    upx=False,
    strip=False,
    codesign_identity=None,
    entitlements_file=None,
    icon={
        "windows": os.path.join(ICONS, "TinyH5.ico"),
        "macos": os.path.join(ICONS, "TinyH5.icns"),
    }.get(SYSTEM),
    version=os.environ["TINYH5_VERSION_FILE"] if SYSTEM == "windows" else None,
    target_arch=meta.target_arch(TARGET) if SYSTEM == "macos" else None,
)
coll = COLLECT(exe, a.binaries, a.datas, name=meta.APP_NAME, upx=False, strip=False)  # noqa: F821
if SYSTEM == "macos":
    app = BUNDLE(  # noqa: F821
        coll,
        name=f"{meta.APP_NAME}.app",
        icon=os.path.join(ICONS, "TinyH5.icns"),
        bundle_identifier=meta.BUNDLE_ID,
        version=VERSION,
        info_plist=meta.info_plist(VERSION),
    )
