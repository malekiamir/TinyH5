"""Gate 1 (a) of the Milestone 6 contract (section 9): the association sources agree.

One table, ``tinyh5/services/associations.py`` (6.1), must drive every platform's registration,
but wave 1 wrote the platforms' files by hand from the contract (rule 91): W1-C the table and
``ship.meta.info_plist()`` (6.2), W1-D ``packaging/windows/tinyh5.iss`` (6.3) and the Linux
``.desktop`` file and MIME package (6.4). These tests read each of them and compare it with the
table, extension by extension, ProgID by ProgID, MIME type by MIME type, UTI by UTI and rank by
rank, so a row edited in one place and not in the others fails here. They also check the
identifiers that tie the platforms together: ``ship.meta.BUNDLE_ID == associations.APP_ID`` and
``runtime.LAUNCHSERVICES_PREFIX == f"application.{APP_ID}."`` (3.4).

The ``.iss`` is parsed with a small Inno Setup parameter reader written here (quoted values with
doubled quotes, ``;``-separated parameters). The plist is checked as data, round-tripped
through ``plistlib`` and, on macOS, linted with ``plutil``. Nothing is written to the
repository.
"""

from __future__ import annotations

import dataclasses
import platform
import plistlib
import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import pytest
from ship import meta

from tinyh5.services import associations, runtime
from tinyh5.services.associations import (
    APP_ID,
    DATA_PROGID,
    FILE_TYPES,
    HDF5_PROGID,
    LINUX_MIME_TYPES,
    PROGID_NAMES,
    all_extensions,
    default_extensions,
)

REPO = Path(__file__).resolve().parents[2]
ISS = REPO / "packaging" / "windows" / "tinyh5.iss"
DESKTOP = REPO / "packaging" / "linux" / f"{APP_ID}.desktop"
MIME_XML = REPO / "packaging" / "linux" / f"{APP_ID}.xml"
MIME_NS = "{http://www.freedesktop.org/standards/shared-mime-info}"

#: What shared-mime-info itself already defines for the Linux types TinyH5 lists (contract 6.4,
#: [MI1]): TinyH5's own package may only add what is missing.
SHARED_MIME_INFO_GLOBS: dict[str, frozenset[str]] = {
    "application/x-hdf": frozenset({"*.hdf", "*.hdf4", "*.h4", "*.hdf5", "*.h5"}),
    "application/x-netcdf": frozenset({"*.cdf", "*.nc"}),
}
#: Contract 6.1, written out, so the table itself is checked against the contract too.
CONTRACT_6_1 = (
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
)
EXE_COMMAND = '"{app}\\TinyH5.exe" "%1"'


def _row(file_type: Any) -> tuple[Any, ...]:
    return (
        file_type.key,
        file_type.description,
        tuple(file_type.extensions),
        file_type.uti,
        file_type.mime,
        file_type.rank,
        file_type.progid,
    )


def _row_of_extension(extension: str) -> Any:
    rows = [ft for ft in FILE_TYPES if extension in ft.extensions]
    assert len(rows) == 1, f"{extension} is in {len(rows)} rows of FILE_TYPES"
    return rows[0]


# ---------------------------------------------------------------------------------------------
# the table itself
# ---------------------------------------------------------------------------------------------
def test_the_table_is_contract_6_1() -> None:
    assert [_row(ft) for ft in FILE_TYPES] == list(CONTRACT_6_1)
    assert default_extensions() == (".h5", ".hdf5", ".he5")
    assert all_extensions() == (".h5", ".hdf5", ".he5", ".hdf", ".nc", ".nc4", ".mat", ".h5ad")
    assert PROGID_NAMES == {HDF5_PROGID: "HDF5 file", DATA_PROGID: "Scientific data file (TinyH5)"}


def test_the_table_is_internally_consistent() -> None:
    """Rule 86 inside the table: only the Default rank uses the HDF5 ProgID; every extension
    lower case with its dot, and in exactly one row; keys and UTIs unique; the Linux MIME list
    is exactly the table's MIME names."""
    extensions = all_extensions()
    assert len(set(extensions)) == len(extensions)
    for extension in extensions:
        assert re.fullmatch(r"\.[a-z0-9]+", extension), extension
    assert len({ft.key for ft in FILE_TYPES}) == len(FILE_TYPES)
    assert len({ft.uti for ft in FILE_TYPES}) == len(FILE_TYPES)
    for file_type in FILE_TYPES:
        expected = HDF5_PROGID if file_type.rank == "Default" else DATA_PROGID
        assert file_type.progid == expected, file_type.key
    assert set(LINUX_MIME_TYPES) == {ft.mime for ft in FILE_TYPES if ft.mime is not None}
    assert len(set(LINUX_MIME_TYPES)) == len(LINUX_MIME_TYPES)


def test_ship_meta_loads_the_same_table_by_path() -> None:
    """``ship.meta.associations()`` (by path, as ``_tinyh5_associations``) holds the same rows
    as the imported module, and is a separate module object (``tinyh5`` is never imported by
    the ship tools)."""
    loaded = meta.associations()
    assert [_row(ft) for ft in loaded] == [_row(ft) for ft in FILE_TYPES]
    module = sys.modules[meta.ASSOCIATIONS_MODULE]
    assert module is not associations
    assert Path(module.__file__ or "").resolve() == Path(associations.__file__).resolve()
    for file_type in loaded:
        assert dataclasses.is_dataclass(type(file_type))
        with pytest.raises(dataclasses.FrozenInstanceError):
            setattr(file_type, "key", "changed")  # noqa: B010  (a frozen field: must raise)
    assert module.APP_ID == APP_ID
    assert module.LINUX_MIME_TYPES == LINUX_MIME_TYPES


# ---------------------------------------------------------------------------------------------
# identifiers
# ---------------------------------------------------------------------------------------------
def test_identifiers_agree() -> None:
    assert meta.BUNDLE_ID == APP_ID == "org.tinyh5.TinyH5"
    expected_prefix = f"application.{APP_ID}."
    assert expected_prefix == runtime.LAUNCHSERVICES_PREFIX
    # the prefix detects TinyH5.app's own launchd label and nothing that merely starts like it
    environ = {runtime.XPC_SERVICE_ENV: f"application.{meta.BUNDLE_ID}.1.2"}
    assert runtime.started_by_launchservices(environ)
    for other in (f"application.{APP_ID}Viewer.1.2", f"application.{APP_ID}", "0", ""):
        assert not runtime.started_by_launchservices({runtime.XPC_SERVICE_ENV: other}), other
    assert meta.info_plist("0.1.0")["CFBundleIdentifier"] == APP_ID


# ---------------------------------------------------------------------------------------------
# macOS: ship.meta.info_plist (6.2)
# ---------------------------------------------------------------------------------------------
def test_info_plist_document_types_follow_the_table() -> None:
    plist = meta.info_plist("1.2.3rc1")
    document_types = plist["CFBundleDocumentTypes"]
    assert isinstance(document_types, list)
    assert document_types == [
        {
            "CFBundleTypeName": ft.description,
            "CFBundleTypeRole": "Viewer",
            "LSHandlerRank": ft.rank,
            "LSItemContentTypes": [ft.uti],
        }
        for ft in FILE_TYPES
    ]
    # rule 86: the Default rank covers exactly the default extensions, nothing is Owner
    imported = {d["UTTypeIdentifier"]: d for d in plist["UTImportedTypeDeclarations"]}  # type: ignore[attr-defined]
    default_exts: list[str] = []
    for document_type in document_types:
        assert document_type["LSHandlerRank"] in ("Default", "Alternate")
        if document_type["LSHandlerRank"] == "Default":
            (uti,) = document_type["LSItemContentTypes"]
            tags = imported[uti]["UTTypeTagSpecification"]
            default_exts += ["." + ext for ext in tags["public.filename-extension"]]
    assert tuple(default_exts) == default_extensions()


def test_info_plist_imports_every_uti_with_its_tags() -> None:
    plist = meta.info_plist("0.1.0")
    assert "UTExportedTypeDeclarations" not in plist  # TinyH5 owns none of these formats
    imported = plist["UTImportedTypeDeclarations"]
    assert isinstance(imported, list)
    assert len(imported) == len(FILE_TYPES)
    plist_exts: list[str] = []
    for declaration, file_type in zip(imported, FILE_TYPES, strict=True):
        tags: dict[str, Any] = {
            "public.filename-extension": [ext.removeprefix(".") for ext in file_type.extensions]
        }
        if file_type.mime is not None:
            tags["public.mime-type"] = [file_type.mime]
        assert declaration == {
            "UTTypeIdentifier": file_type.uti,
            "UTTypeDescription": file_type.description,
            "UTTypeConformsTo": ["public.data"],
            "UTTypeTagSpecification": tags,
        }
        for ext in declaration["UTTypeTagSpecification"]["public.filename-extension"]:
            assert not ext.startswith(".")
            assert ext == ext.lower()
            plist_exts.append("." + ext)
    assert tuple(plist_exts) == all_extensions()
    # every document type's content type is declared, so LaunchServices can map it
    declared = {d["UTTypeIdentifier"] for d in imported}
    for document_type in plist["CFBundleDocumentTypes"]:  # type: ignore[attr-defined]
        assert set(document_type["LSItemContentTypes"]) <= declared


def test_info_plist_is_a_valid_property_list(tmp_path: Path) -> None:
    plist = meta.info_plist("1.2.3rc1")
    data = plistlib.dumps(plist, fmt=plistlib.FMT_XML)
    assert plistlib.loads(data) == plist
    assert plist["CFBundleVersion"] == plist["CFBundleShortVersionString"] == "1.2.3"
    assert plist["LSEnvironment"] == {"MallocLargeCache": "0"}
    if platform.system() != "Darwin" or shutil.which("plutil") is None:
        return  # plutil is macOS only; the data checks above ran everywhere
    path = tmp_path / "Info.plist"
    path.write_bytes(data)
    lint = subprocess.run(
        ["plutil", "-lint", str(path)], capture_output=True, text=True, timeout=60, check=False
    )
    assert lint.returncode == 0, lint.stdout + lint.stderr


# ---------------------------------------------------------------------------------------------
# Windows: packaging/windows/tinyh5.iss (6.3)
# ---------------------------------------------------------------------------------------------
def _inno_params(line: str) -> dict[str, str]:
    """One Inno Setup parameter line -> ``{name: value}``: ``;``-separated ``Name: value``
    pairs, a quoted value holding a literal quote as two quotes."""
    params: dict[str, str] = {}
    i, n = 0, len(line)
    while i < n:
        while i < n and line[i] == " ":
            i += 1
        if i >= n:
            break
        colon = line.index(":", i)
        name = line[i:colon].strip()
        i = colon + 1
        while i < n and line[i] == " ":
            i += 1
        if i < n and line[i] == '"':
            i += 1
            chars: list[str] = []
            while True:
                if i >= n:
                    raise AssertionError(f"unterminated quoted value in: {line}")
                if line[i] == '"':
                    if i + 1 < n and line[i + 1] == '"':
                        chars.append('"')
                        i += 2
                        continue
                    i += 1
                    break
                chars.append(line[i])
                i += 1
            value = "".join(chars)
            while i < n and line[i] == " ":
                i += 1
        else:
            end = line.find(";", i)
            end = n if end < 0 else end
            value = line[i:end].strip()
            i = end
        if i < n:
            assert line[i] == ";", f"expected ';' at column {i} of: {line}"
            i += 1
        assert name not in params, f"{name} twice in: {line}"
        params[name] = value
    return params


def _iss_sections() -> dict[str, list[str]]:
    """The ``.iss`` sections' lines, without blank lines, comments and preprocessor lines."""
    sections: dict[str, list[str]] = {}
    current: list[str] | None = None
    for raw in ISS.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        header = re.fullmatch(r"\[([A-Za-z]+)\]", line)
        if header:
            current = sections.setdefault(header.group(1), [])
            continue
        if current is None or not line or line.startswith((";", "#")):
            continue
        current.append(line)
    return sections


@pytest.fixture(scope="module")
def registry() -> list[dict[str, str]]:
    return [_inno_params(line) for line in _iss_sections()["Registry"]]


def _classes(subkey: str) -> str:
    prefix = "Software\\Classes\\"
    assert subkey.startswith(prefix), subkey
    return subkey[len(prefix) :]


def test_every_registry_line_uses_hka_under_software_classes(
    registry: list[dict[str, str]],
) -> None:
    assert registry
    for entry in registry:
        assert entry["Root"] == "HKA", entry
        _classes(entry["Subkey"])
        assert set(entry) <= {
            "Root",
            "Subkey",
            "ValueType",
            "ValueName",
            "ValueData",
            "Flags",
            "Tasks",
        }


def test_progid_lines_follow_the_table(registry: list[dict[str, str]]) -> None:
    progids = {ft.progid for ft in FILE_TYPES}
    assert progids == set(PROGID_NAMES)
    seen_progids = {
        _classes(e["Subkey"]).split("\\")[0]
        for e in registry
        if _classes(e["Subkey"]).startswith("TinyH5.")
    }
    assert seen_progids == progids
    for progid in sorted(progids):
        lines = [e for e in registry if _classes(e["Subkey"]).split("\\")[0] == progid]
        assert lines == [
            {
                "Root": "HKA",
                "Subkey": f"Software\\Classes\\{progid}",
                "ValueType": "string",
                "ValueName": "",
                "ValueData": PROGID_NAMES[progid],
                "Flags": "uninsdeletekey",
            },
            {
                "Root": "HKA",
                "Subkey": f"Software\\Classes\\{progid}\\DefaultIcon",
                "ValueType": "string",
                "ValueName": "",
                "ValueData": "{app}\\TinyH5.exe,0",
            },
            {
                "Root": "HKA",
                "Subkey": f"Software\\Classes\\{progid}\\shell\\open\\command",
                "ValueType": "string",
                "ValueName": "",
                "ValueData": EXE_COMMAND,
            },
        ], progid


def test_open_with_lines_follow_the_table(registry: list[dict[str, str]]) -> None:
    """Three lines per extension, in table order, each naming its row's ProgID; no other
    extension key is touched."""
    always = [e for e in registry if "Tasks" not in e and _classes(e["Subkey"]).startswith(".")]
    order: list[str] = []
    for index in range(0, len(always), 3):
        key, owp, value = always[index : index + 3]
        extension = _classes(key["Subkey"])
        order.append(extension)
        row = _row_of_extension(extension)
        assert key == {
            "Root": "HKA",
            "Subkey": f"Software\\Classes\\{extension}",
            "Flags": "uninsdeletekeyifempty",
        }
        assert owp == {
            "Root": "HKA",
            "Subkey": f"Software\\Classes\\{extension}\\OpenWithProgids",
            "Flags": "uninsdeletekeyifempty",
        }
        assert value == {
            "Root": "HKA",
            "Subkey": f"Software\\Classes\\{extension}\\OpenWithProgids",
            "ValueType": "string",
            "ValueName": row.progid,
            "ValueData": "",
            "Flags": "uninsdeletevalue",
        }
    assert len(always) == 3 * len(order)
    assert tuple(order) == all_extensions()


def test_defaults_only_for_the_default_rank(registry: list[dict[str, str]]) -> None:
    """Rule 86 on Windows: a default value under an extension key only for the Default rows'
    extensions, only under the ``associate`` task, and only naming the HDF5 ProgID."""
    defaults = [
        e
        for e in registry
        if _classes(e["Subkey"]).startswith(".")
        and "\\" not in _classes(e["Subkey"])
        and e.get("ValueName") == ""
    ]
    assert defaults == [
        {
            "Root": "HKA",
            "Subkey": f"Software\\Classes\\{extension}",
            "ValueType": "string",
            "ValueName": "",
            "ValueData": HDF5_PROGID,
            "Tasks": "associate",
        }
        for extension in default_extensions()
    ]
    tasked = [e for e in registry if "Tasks" in e]
    assert tasked == defaults
    for extension in default_extensions():
        assert _row_of_extension(extension).rank == "Default"


def test_applications_key_lists_every_extension(registry: list[dict[str, str]]) -> None:
    app = [e for e in registry if _classes(e["Subkey"]).startswith("Applications\\")]
    assert app[0] == {
        "Root": "HKA",
        "Subkey": "Software\\Classes\\Applications\\TinyH5.exe",
        "ValueType": "string",
        "ValueName": "FriendlyAppName",
        "ValueData": "TinyH5",
        "Flags": "uninsdeletekey",
    }
    supported = app[1:-1]
    assert [e["ValueName"] for e in supported] == list(all_extensions())
    for entry in supported:
        assert entry == {
            "Root": "HKA",
            "Subkey": "Software\\Classes\\Applications\\TinyH5.exe\\SupportedTypes",
            "ValueType": "string",
            "ValueName": entry["ValueName"],
            "ValueData": "",
        }
    assert app[-1] == {
        "Root": "HKA",
        "Subkey": "Software\\Classes\\Applications\\TinyH5.exe\\shell\\open\\command",
        "ValueType": "string",
        "ValueName": "",
        "ValueData": EXE_COMMAND,
    }


def test_registry_holds_nothing_else(registry: list[dict[str, str]]) -> None:
    """ProgIDs (3 lines each) + Open With (3 per extension) + Applications (2 + one per
    extension) + defaults (one per default extension): every line is accounted for."""
    expected = (
        3 * len(PROGID_NAMES)
        + 3 * len(all_extensions())
        + 2
        + len(all_extensions())
        + len(default_extensions())
    )
    assert len(registry) == expected


def test_associate_task_and_uninstall_code_name_the_default_extensions() -> None:
    sections = _iss_sections()
    tasks = {p["Name"]: p for p in map(_inno_params, sections["Tasks"])}
    defaults = default_extensions()
    listed = ", ".join(defaults[:-1]) + " and " + defaults[-1]
    assert tasks["associate"]["Description"] == f"Open {listed} files with TinyH5"
    assert tasks["associate"]["GroupDescription"] == "File types:"
    assert "Flags" not in tasks["associate"]  # checked by default (11.3 #3 keeps it checked)
    code = "\n".join(sections["Code"])
    assert f"HDF5ProgId = '{HDF5_PROGID}';" in code
    assert tuple(re.findall(r"RemoveDefaultIfOurs\('([^']*)'\)", code)) == defaults


def test_setup_names_match_ship_meta() -> None:
    setup: dict[str, str] = {}
    for line in _iss_sections()["Setup"]:
        name, _, value = line.partition("=")
        setup[name.strip()] = value.strip()
    assert setup["AppId"] == "{" + meta.WINDOWS_APP_ID  # the opening brace doubled
    assert setup["AppPublisher"] == meta.PUBLISHER
    assert setup["AppName"] == meta.APP_NAME
    assert setup["ChangesAssociations"] == "yes"
    assert setup["UninstallDisplayIcon"] == "{app}\\TinyH5.exe"


# ---------------------------------------------------------------------------------------------
# Linux: the .desktop file and the MIME package (6.4)
# ---------------------------------------------------------------------------------------------
def _desktop_entry() -> dict[str, str]:
    lines = DESKTOP.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "[Desktop Entry]"
    entry: dict[str, str] = {}
    for line in lines[1:]:
        if not line or line.startswith("#"):
            continue
        key, sep, value = line.partition("=")
        assert sep, line
        assert key not in entry, f"{key} twice"
        entry[key] = value
    return entry


def test_desktop_entry_lists_the_linux_mime_types() -> None:
    entry = _desktop_entry()
    mime = entry["MimeType"]
    assert mime.endswith(";")
    assert tuple(mime[:-1].split(";")) == LINUX_MIME_TYPES
    assert entry["Icon"] == APP_ID
    assert DESKTOP.name == f"{APP_ID}.desktop"
    assert MIME_XML.name == f"{APP_ID}.xml"
    assert entry["Exec"] == "tinyh5 %F"
    assert entry["Name"] == meta.APP_NAME
    # Qt's xcb plugin uses the application name as the WM_CLASS class (app.py sets "TinyH5")
    assert entry["StartupWMClass"] == meta.APP_NAME


def _mime_package() -> dict[str, dict[str, Any]]:
    root = ET.parse(MIME_XML).getroot()  # noqa: S314  (the repository's own file)
    assert root.tag == f"{MIME_NS}mime-info"
    types: dict[str, dict[str, Any]] = {}
    for element in root:
        assert element.tag == f"{MIME_NS}mime-type", element.tag
        name = element.get("type")
        assert name is not None
        assert name not in types
        children = [child.tag.removeprefix(MIME_NS) for child in element]
        assert set(children) <= {"comment", "sub-class-of", "glob"}, children  # never magic
        types[name] = {
            "comment": [c.text for c in element.findall(f"{MIME_NS}comment")],
            "sub_class_of": [c.get("type") for c in element.findall(f"{MIME_NS}sub-class-of")],
            "globs": [c.get("pattern") for c in element.findall(f"{MIME_NS}glob")],
        }
    return types


def test_mime_package_agrees_with_the_table() -> None:
    types = _mime_package()
    assert set(types) <= set(LINUX_MIME_TYPES)
    hdf5_row = next(ft for ft in FILE_TYPES if ft.key == "hdf5")
    assert types[hdf5_row.mime or ""] == {
        "comment": [hdf5_row.description],
        "sub_class_of": ["application/x-hdf"],
        "globs": ["*.he5"],
    }
    assert types["application/x-netcdf"] == {"comment": [], "sub_class_of": [], "globs": ["*.nc4"]}
    for name, definition in types.items():
        for pattern in definition["globs"]:
            assert re.fullmatch(r"\*\.[a-z0-9]+", pattern), pattern
            extension = pattern[1:]
            # each glob TinyH5 adds belongs to a row whose MIME name is that type
            assert _row_of_extension(extension).mime == name, pattern
            # and never repeats one shared-mime-info defines (detection must not change)
            for existing in SHARED_MIME_INFO_GLOBS.values():
                assert pattern not in existing, pattern


def test_linux_covers_every_extension_of_a_listed_type() -> None:
    """Every extension of a row whose MIME type the desktop entry lists is matched by a glob of
    a listed type: shared-mime-info's own or TinyH5's package (``.mat`` and ``.h5ad`` have no
    MIME type, so Linux offers TinyH5 for them through nothing: contract 6.4)."""
    types = _mime_package()
    listed = set(_desktop_entry()["MimeType"].rstrip(";").split(";"))
    globs: dict[str, set[str]] = {name: set(g) for name, g in SHARED_MIME_INFO_GLOBS.items()}
    for name, definition in types.items():
        globs.setdefault(name, set()).update(definition["globs"])
    covered = {
        pattern[1:] for name, patterns in globs.items() if name in listed for pattern in patterns
    }
    for file_type in FILE_TYPES:
        if file_type.mime is None:
            continue
        assert file_type.mime in listed
        for extension in file_type.extensions:
            assert extension in covered, f"{extension} ({file_type.key}) has no Linux MIME glob"
