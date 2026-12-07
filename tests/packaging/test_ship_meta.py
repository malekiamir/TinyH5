"""``ship.meta`` and the file-type table (contract 4.1, 4.2, 4.6.1, 4.8, 6.1, 6.2, 8.1).

The table is checked twice: imported normally (``tinyh5.services.associations``) and loaded by
path the way the stdlib-only ship tools load it, in a ``python -I`` child process that must not
import ``tinyh5`` (rule 80).
"""

from __future__ import annotations

import dataclasses
import json
import plistlib
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
from ship import meta

from tinyh5.services import associations

TABLE_6_1 = [
    (
        "hdf5",
        "HDF5 file",
        (".h5", ".hdf5", ".he5"),
        "org.hdfgroup.hdf5",
        "application/x-hdf5",
        "Default",
        "TinyH5.HDF5File",
    ),
    (
        "hdf",
        "HDF file (HDF5 or HDF4)",
        (".hdf",),
        "org.hdfgroup.hdf",
        "application/x-hdf",
        "Alternate",
        "TinyH5.DataFile",
    ),
    (
        "netcdf",
        "NetCDF file",
        (".nc", ".nc4"),
        "edu.ucar.unidata.netcdf",
        "application/x-netcdf",
        "Alternate",
        "TinyH5.DataFile",
    ),
    (
        "mat",
        "MATLAB data file",
        (".mat",),
        "com.mathworks.matlab.mat",
        None,
        "Alternate",
        "TinyH5.DataFile",
    ),
    (
        "anndata",
        "AnnData file",
        (".h5ad",),
        "org.scverse.anndata.h5ad",
        None,
        "Alternate",
        "TinyH5.DataFile",
    ),
]


def test_project_version_is_pyproject_s() -> None:
    with (meta.REPO_ROOT / "pyproject.toml").open("rb") as handle:
        expected = tomllib.load(handle)["project"]["version"]
    assert meta.project_version() == expected


def test_project_version_errors(tmp_path: Path) -> None:
    with pytest.raises(meta.ShipError, match="cannot read the version"):
        meta.project_version(tmp_path)
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "tinyh5"\n')
    with pytest.raises(meta.ShipError, match=r"has no \[project\] version"):
        meta.project_version(tmp_path)
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "tinyh5"\nversion = "2.0.1"\n')
    assert meta.project_version(tmp_path) == "2.0.1"


def test_check_tag() -> None:
    meta.check_tag("v0.1.0", "0.1.0")
    for tag in ("0.1.0", "v0.1.1", "v0.1.0-rc1"):
        with pytest.raises(meta.ShipError) as caught:
            meta.check_tag(tag, "0.1.0")
        assert str(caught.value) == (
            f"tag {tag} does not match the version 0.1.0 in pyproject.toml (expected v0.1.0)"
        )


def test_windows_version_tuple() -> None:
    assert meta.windows_version_tuple("0.1.0") == (0, 1, 0, 0)
    assert meta.windows_version_tuple("1.2.3rc1") == (1, 2, 3, 0)
    assert meta.windows_version_tuple("1.2") == (1, 2, 0, 0)
    assert meta.windows_version_tuple("1.2.3.4.5") == (1, 2, 3, 4)
    assert meta.windows_version_tuple("2.0.0.post1") == (2, 0, 0, 0)
    for bad in ("70000.0.0", "v1.0.0", "1!2.0", "", "rc1"):
        with pytest.raises(meta.ShipError):
            meta.windows_version_tuple(bad)


def test_numeric_version() -> None:
    assert meta.numeric_version("1.2.3rc1") == "1.2.3"
    assert meta.numeric_version("0.1.0") == "0.1.0"
    assert meta.numeric_version("2") == "2.0.0"
    assert meta.numeric_version("1.2.3.4") == "1.2.3"
    assert meta.numeric_version("1.0.0.dev3") == "1.0.0"
    with pytest.raises(meta.ShipError):
        meta.numeric_version("beta")


def test_artifact_names() -> None:
    assert meta.artifact_name("macos-arm64", "0.1.0") == "TinyH5-0.1.0-macos-arm64.dmg"
    assert meta.artifact_name("macos-x86_64", "0.1.0") == "TinyH5-0.1.0-macos-x86_64.dmg"
    assert meta.artifact_name("windows-x64", "0.1.0") == "TinyH5-0.1.0-windows-x64-setup.exe"
    assert meta.artifact_name("linux-x86_64", "0.1.0") == "TinyH5-0.1.0-linux-x86_64.AppImage"
    with pytest.raises(meta.ShipError, match="unknown target"):
        meta.artifact_name("linux-aarch64", "0.1.0")


def test_report_names() -> None:
    assert meta.report_name("bundle", "windows-x64") == "bundle-windows-x64.json"
    assert meta.report_name("selftest", "linux-x86_64") == "selftest-linux-x86_64.json"
    assert meta.report_name("selftest", "macos-arm64", "cocoa") == "selftest-macos-arm64-cocoa.json"
    assert meta.report_name("selftest", "windows-x64", "allusers") == (
        "selftest-windows-x64-allusers.json"
    )
    with pytest.raises(meta.ShipError):
        meta.report_name("bundle", "windows-x64", "windows")
    with pytest.raises(meta.ShipError):
        meta.report_name("selftest", "windows-x64", "../x")
    with pytest.raises(meta.ShipError):
        meta.report_name("selftest", "beos", "offscreen")


def test_identifiers_and_targets() -> None:
    assert meta.APP_NAME == "TinyH5"
    assert meta.BUNDLE_ID == associations.APP_ID == "org.tinyh5.TinyH5"
    assert meta.PUBLISHER == "TinyH5 project"
    assert meta.WINDOWS_APP_ID == "{2D515C5A-AA0F-4587-A4B0-15C9FC9A3BDD}"
    assert meta.MACOS_MIN == "12.0"
    assert (meta.GLIBC_MAX, meta.GLIBCXX_MAX, meta.CXXABI_MAX) == ((2, 31), (3, 4, 28), (1, 3, 12))
    assert meta.TARGETS == ("macos-arm64", "macos-x86_64", "windows-x64", "linux-x86_64")
    assert [meta.target_os(t) for t in meta.TARGETS] == ["macos", "macos", "windows", "linux"]
    assert [meta.target_arch(t) for t in meta.TARGETS] == ["arm64", "x86_64", "x86_64", "x86_64"]
    assert Path(__file__).resolve().parents[2] == meta.REPO_ROOT


def test_build_context(tmp_path: Path) -> None:
    for target, name in (
        ("macos-arm64", "TinyH5.app"),
        ("macos-x86_64", "TinyH5.app"),
        ("windows-x64", "TinyH5"),
        ("linux-x86_64", "TinyH5"),
    ):
        ctx = meta.BuildContext(target, "1.2.3", tmp_path, tmp_path / "w", tmp_path / "o")
        assert ctx.onedir() == tmp_path / "w" / "dist" / name
        assert ctx.sign_identity is None
        assert ctx.entitlements is None
        assert ctx.notarize is False
        assert ctx.windows_cert_sha1 is None
        assert ctx.dry_run is False
        with pytest.raises(dataclasses.FrozenInstanceError):
            ctx.target = "linux-x86_64"  # type: ignore[misc]
    with pytest.raises(meta.ShipError, match="unknown target"):
        meta.BuildContext("macos", "1.2.3", tmp_path, tmp_path, tmp_path)


def test_associations_table() -> None:
    rows = [dataclasses.astuple(ft) for ft in associations.FILE_TYPES]
    assert rows == TABLE_6_1
    assert associations.default_extensions() == (".h5", ".hdf5", ".he5")
    assert associations.all_extensions() == (
        ".h5",
        ".hdf5",
        ".he5",
        ".hdf",
        ".nc",
        ".nc4",
        ".mat",
        ".h5ad",
    )
    assert associations.LINUX_MIME_TYPES == (
        "application/x-hdf",
        "application/x-hdf5",
        "application/x-netcdf",
    )
    assert associations.PROGID_NAMES == {
        "TinyH5.HDF5File": "HDF5 file",
        "TinyH5.DataFile": "Scientific data file (TinyH5)",
    }
    extensions = associations.all_extensions()
    assert len(extensions) == len(set(extensions))
    assert all(ext.startswith(".") and ext == ext.lower() for ext in extensions)
    with pytest.raises(dataclasses.FrozenInstanceError):
        associations.FILE_TYPES[0].rank = "Alternate"  # type: ignore[misc]


def test_associations_loaded_by_path_equal_the_import() -> None:
    loaded = meta.associations()
    assert [
        (ft.key, ft.description, ft.extensions, ft.uti, ft.mime, ft.rank, ft.progid)
        for ft in loaded
    ] == TABLE_6_1
    assert sys.modules[meta.ASSOCIATIONS_MODULE] is meta.associations_module()


PROBE = """
import dataclasses, json, sys
sys.path.insert(0, sys.argv[1])
from ship import meta
types = meta.associations()
try:
    types[0].key = "changed"
except dataclasses.FrozenInstanceError:
    frozen = True
else:
    frozen = False
print(json.dumps({
    "rows": [dataclasses.astuple(ft) for ft in types],
    "frozen": frozen,
    "registered": "_tinyh5_associations" in sys.modules,
    "module": type(types[0]).__module__,
    "tinyh5": sorted(m for m in sys.modules if m == "tinyh5" or m.startswith("tinyh5.")),
    "plist_types": len(meta.info_plist("1.2.3")["CFBundleDocumentTypes"]),
}))
"""


def test_associations_by_path_in_an_isolated_interpreter(tmp_path: Path) -> None:
    done = subprocess.run(
        [sys.executable, "-I", "-c", PROBE, str(meta.REPO_ROOT / "scripts")],
        capture_output=True,
        text=True,
        timeout=120,
        cwd=tmp_path,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    result = json.loads(done.stdout)
    assert [tuple(tuple(v) if isinstance(v, list) else v for v in r) for r in result["rows"]] == (
        TABLE_6_1
    )
    assert result["frozen"] is True
    assert result["registered"] is True
    assert result["module"] == "_tinyh5_associations"
    assert result["tinyh5"] == []
    assert result["plist_types"] == 5


def test_info_plist_keys() -> None:
    plist = meta.info_plist("1.2.3rc1")
    assert plist["CFBundleShortVersionString"] == "1.2.3"
    assert plist["CFBundleVersion"] == "1.2.3"
    assert plist["CFBundleGetInfoString"] == "1.2.3rc1"
    assert plist["CFBundleName"] == plist["CFBundleDisplayName"] == "TinyH5"
    assert plist["CFBundleIdentifier"] == "org.tinyh5.TinyH5"
    assert plist["LSMinimumSystemVersion"] == "12.0"
    assert plist["NSHighResolutionCapable"] is True
    assert plist["NSRequiresAquaSystemAppearance"] is False
    assert plist["NSSupportsAutomaticGraphicsSwitching"] is True
    assert plist["LSApplicationCategoryType"] == "public.app-category.developer-tools"
    assert plist["LSEnvironment"] == {"MallocLargeCache": "0"}
    assert plist["NSHumanReadableCopyright"] == "MIT License"
    assert plist["CFBundleDocumentTypes"] == [
        {
            "CFBundleTypeName": description,
            "CFBundleTypeRole": "Viewer",
            "LSHandlerRank": rank,
            "LSItemContentTypes": [uti],
        }
        for _key, description, _exts, uti, _mime, rank, _progid in TABLE_6_1
    ]
    imported = plist["UTImportedTypeDeclarations"]
    assert isinstance(imported, list)
    assert [entry["UTTypeIdentifier"] for entry in imported] == [row[3] for row in TABLE_6_1]
    for entry, (_key, description, exts, _uti, mime, _rank, _progid) in zip(
        imported, TABLE_6_1, strict=True
    ):
        assert entry["UTTypeDescription"] == description
        assert entry["UTTypeConformsTo"] == ["public.data"]
        tags = {"public.filename-extension": [ext[1:] for ext in exts]}
        if mime is not None:
            tags["public.mime-type"] = [mime]
        assert entry["UTTypeTagSpecification"] == tags
    assert "UTExportedTypeDeclarations" not in plist
    document_types = plist["CFBundleDocumentTypes"]
    assert isinstance(document_types, list)
    assert {entry["LSHandlerRank"] for entry in document_types} == {"Default", "Alternate"}


def test_info_plist_round_trips_through_plistlib() -> None:
    plist = meta.info_plist("0.1.0")
    assert plistlib.loads(plistlib.dumps(plist)) == plist
    assert plistlib.loads(plistlib.dumps(plist, fmt=plistlib.FMT_BINARY)) == plist
