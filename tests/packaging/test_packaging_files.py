"""The committed platform templates and licence texts (Milestone 6 contract 2.2, 3.5, 5.4, 6.3,
6.4 and 4.6.5; 8.1 W1-D's row).

* ``packaging/macos/entitlements.plist`` holds exactly the one entitlement of 2.2.
* ``packaging/windows/tinyh5.iss``: every ``[Setup]`` directive of 6.3 with its value, the two
  signing directives only under ``#ifdef Sign``, the ``#error`` guards for the six ``/D``
  defines, no version number but Windows' own minimum, the task, icon and run entries of 5.4, the
  ``[Registry]`` lines of 6.3 for every extension of 6.1 in the table's order (default values only
  for the three HDF5 extensions and only with the ``associate`` task, rule 86), and the ``[Code]``
  that removes a default value only while it still names ``TinyH5.HDF5File``.
* ``packaging/linux/org.tinyh5.TinyH5.desktop`` is the text of 6.4, and it validates as a
  Desktop Entry (required keys, list values ending with ``;``, ``Exec`` with ``%F``, registered
  categories); ``org.tinyh5.TinyH5.xml`` parses and defines exactly the two types of 6.4;
  ``AppRun`` passes ``sh -n``, is executable and starts ``usr/bin/tinyh5`` with every argument.
* Every licence text of 2.2 and every hdf5plugin file of 4.6.5's table (at its path in the
  hdf5plugin 7.1.0 sdist, see :data:`HDF5PLUGIN_FILES`) exists and is not empty;
  ``PYTHON-RUNTIME.txt`` holds the Apache-2.0 text and names the libraries of 3.5;
  ``APPIMAGE-RUNTIME.txt`` names libfuse with its source; ``QT-THIRD-PARTY.txt`` is well formed;
  ``SOURCES.md`` names each committed text with its SHA-256 and source URL.
* Rule 90: no ``__init__.py`` under ``packaging/`` and no Python file but the runtime hook.

The association cross-checks against ``tinyh5/services/associations.py`` and ``ship.meta`` are
gate 1 (a)'s (rule 91); this file keeps its own literal copy of the 6.1 table.
"""

from __future__ import annotations

import hashlib
import importlib.util
import plistlib
import re
import shutil
import subprocess
import sys
import tomllib
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
PACKAGING = REPO / "packaging"
ENTITLEMENTS = PACKAGING / "macos" / "entitlements.plist"
ISS = PACKAGING / "windows" / "tinyh5.iss"
DESKTOP = PACKAGING / "linux" / "org.tinyh5.TinyH5.desktop"
MIME_XML = PACKAGING / "linux" / "org.tinyh5.TinyH5.xml"
APPRUN = PACKAGING / "linux" / "AppRun"
LICENSES = PACKAGING / "licenses"
SOURCES = LICENSES / "SOURCES.md"

HDF5_PROGID = "TinyH5.HDF5File"
DATA_PROGID = "TinyH5.DataFile"
#: Contract 6.1 in its order: (extension, ProgID); the first three are the "Default" rank.
EXTENSIONS = (
    (".h5", HDF5_PROGID),
    (".hdf5", HDF5_PROGID),
    (".he5", HDF5_PROGID),
    (".hdf", DATA_PROGID),
    (".nc", DATA_PROGID),
    (".nc4", DATA_PROGID),
    (".mat", DATA_PROGID),
    (".h5ad", DATA_PROGID),
)
DEFAULT_EXTENSIONS = (".h5", ".hdf5", ".he5")
OPEN_COMMAND = '"{app}\\TinyH5.exe" "%1"'
#: ``[Setup]`` directives of 6.3, 4.2 and 5.4 with their exact values.
SETUP = {
    "AppId": "{{2D515C5A-AA0F-4587-A4B0-15C9FC9A3BDD}",
    "AppName": "TinyH5",
    "AppVersion": "{#AppVersion}",
    "AppVerName": "TinyH5 {#AppVersion}",
    "AppPublisher": "TinyH5 project",
    "UninstallDisplayName": "TinyH5",
    "ChangesAssociations": "yes",
    "PrivilegesRequired": "lowest",
    "PrivilegesRequiredOverridesAllowed": "dialog commandline",
    "DefaultDirName": "{autopf}\\TinyH5",
    "ArchitecturesAllowed": "x64compatible",
    "ArchitecturesInstallIn64BitMode": "x64compatible",
    "MinVersion": "10.0.17763",
    "WizardStyle": "modern",
    "Compression": "lzma2/max",
    "SolidCompression": "yes",
    "CloseApplications": "yes",
    "UninstallDisplayIcon": "{app}\\TinyH5.exe",
    "SetupIconFile": "{#IconFile}",
    "LicenseFile": "{#RepoDir}\\LICENSE",
    "OutputDir": "{#OutputDir}",
    "OutputBaseFilename": "{#OutputBase}",
    "VersionInfoVersion": "{#VersionNumbers}",
    "VersionInfoTextVersion": "{#AppVersion}",
}
SIGN_SETUP = {"SignTool": "tinyh5sign", "SignedUninstaller": "yes"}
ISS_DEFINES = ("AppVersion", "SourceDir", "RepoDir", "OutputDir", "OutputBase", "IconFile")

#: Contract 6.4, the text ``desktop_integration.desktop_entry("tinyh5")`` also writes.
DESKTOP_TEXT = """\
[Desktop Entry]
Type=Application
Name=TinyH5
GenericName=HDF5 Viewer
Comment=Browse, inspect and plot HDF5 files of any size
Exec=tinyh5 %F
TryExec=tinyh5
Icon=org.tinyh5.TinyH5
Terminal=false
Categories=Science;DataVisualization;Qt;
MimeType=application/x-hdf;application/x-hdf5;application/x-netcdf;
Keywords=HDF5;h5;NetCDF;viewer;data;
StartupWMClass=TinyH5
"""
LINUX_MIME_TYPES = ("application/x-hdf", "application/x-hdf5", "application/x-netcdf")
#: Desktop Menu Specification 1.1: the main categories and the additional ones used here.
MAIN_CATEGORIES = frozenset(
    {
        "AudioVideo", "Audio", "Video", "Development", "Education", "Game", "Graphics",
        "Network", "Office", "Science", "Settings", "System", "Utility",
    }
)  # fmt: skip
ADDITIONAL_CATEGORIES = frozenset({"DataVisualization", "Qt"})
#: Keys of the Desktop Entry Specification 1.5 that a Type=Application entry may use here.
DESKTOP_KEYS = frozenset(
    {
        "Type", "Version", "Name", "GenericName", "NoDisplay", "Comment", "Icon", "Hidden",
        "OnlyShowIn", "NotShowIn", "DBusActivatable", "TryExec", "Exec", "Path", "Terminal",
        "Actions", "MimeType", "Categories", "Implements", "Keywords", "StartupNotify",
        "StartupWMClass", "URL", "PrefersNonDefaultGPU", "SingleMainWindow",
    }
)  # fmt: skip
MIME_NS = "{http://www.freedesktop.org/standards/shared-mime-info}"

#: Contract 2.2's committed texts, with the two Linux-only texts gate 1 added (ICU and libaec,
#: which only the Linux wheels carry); ``SOURCES.md`` is checked on its own.
LICENSE_TEXTS = (
    "LGPL-3.0.txt",
    "GPL-3.0.txt",
    "LGPL-2.1.txt",
    "LGPL-RELINKING.txt",
    "QT-NOTICE.txt",
    "QT-THIRD-PARTY.txt",
    "PYTHON-RUNTIME.txt",
    "APPIMAGE-RUNTIME.txt",
    "ICU-LICENSE.txt",
    "LIBAEC-LICENSE.txt",
)
#: Contract 4.6.5's ``HDF5PLUGIN_TEXTS`` at the paths of the hdf5plugin 7.1.0 sdist's ``lib/``
#: (reported to the gate; ``SOURCES.md`` section 3 lists the differences): the LZ4 and Zstandard
#: filters come from the HDF Group's ``hdf5_plugins`` (no ``LZ4/`` or ``HDF5Plugin-Zstandard/``
#: folder exists), and the wrapper and embedded-library licences the documentation's list misses
#: are added. A trailing ``/`` means every file of that folder.
HDF5PLUGIN_FILES: dict[str, tuple[str, ...]] = {
    "libh5bshuf": (
        "bitshuffle/LICENSE",
        "lz4-clib/LICENSE",
        "lz4-clib/lib/LICENSE",
        "zstd/LICENSE",
    ),
    "libh5blosc": (
        "hdf5-blosc/LICENSES/",
        "c-blosc/LICENSE.txt",
        "c-blosc/LICENSES/",
        "lz4-clib/LICENSE",
        "lz4-clib/lib/LICENSE",
        "snappy/COPYING",
        "c-blosc/internal-complibs/zlib-1.3.1/LICENSE",
        "zstd/LICENSE",
    ),
    "libh5blosc2": (
        "HDF5-Blosc2/LICENSE.txt",
        "HDF5-Blosc2/LICENSES/",
        "PyTables/LICENSE.txt",
        "c-blosc2/LICENSE.txt",
        "c-blosc2/LICENSES/",
        "c-blosc2-zfp/LICENSE",
        "lz4-clib/LICENSE",
        "lz4-clib/lib/LICENSE",
        "zfp/LICENSE",
        "c-blosc/internal-complibs/zlib-1.3.1/LICENSE",
        "zstd/LICENSE",
    ),
    "libh5bzip2": ("PyTables/LICENSE.txt", "bzip2/LICENSE"),
    "libh5fcidecomp": ("fcidecomp/LICENSE", "charls/LICENSE.md", "SPERR/LICENSE"),
    "libh5lz4": (
        "hdf5_plugins/COPYING",
        "hdf5_plugins/LZ4/Additional_Legal/",
        "lz4-clib/LICENSE",
        "lz4-clib/lib/LICENSE",
    ),
    "libh5sperr": ("H5Z-SPERR/LICENSE", "SPERR/LICENSE"),
    "libh5sz": (
        "SZ/copyright-and-BSD-license.txt",
        "SZ/hdf5-filter/H5Z-SZ/COPYRIGHT.txt",
        "c-blosc/internal-complibs/zlib-1.3.1/LICENSE",
        "zstd/LICENSE",
    ),
    "libh5sz3": (
        "SZ3/copyright-and-BSD-license.txt",
        "SZ3/include/SZ3/utils/inih/LICENSE.txt",
        "SZ3/include/SZ3/utils/ska_hash/LICENSE.txt",
        "zstd/LICENSE",
        "SPERR/LICENSE",
    ),
    "libh5zfp": ("H5Z-ZFP/LICENSE", "zfp/LICENSE"),
    "libh5zstd": ("hdf5_plugins/COPYING", "hdf5_plugins/ZSTD/Additional_Legal/", "zstd/LICENSE"),
    "libh5htj2k": ("h5z-htj2k/LICENSE", "h5z-htj2k/vendored/OpenJPH/LICENSE"),
}
#: The libraries 3.5 says python-build-standalone links into CPython.
PYTHON_RUNTIME_LIBRARIES = (
    "OpenSSL", "libffi", "Expat", "mpdecimal", "xz", "bzip2", "zlib", "SQLite", "libedit",
    "ncurses", "libuuid",
)  # fmt: skip
LIBFUSE_SOURCE = (
    "https://github.com/libfuse/libfuse/releases/download/fuse-3.15.0/fuse-3.15.0.tar.xz"
)
_SHA256 = re.compile(r"\b[0-9a-f]{64}\b")
_FILE_ROW = re.compile(r"^\| `([^`]+)` \| `([0-9a-f]{64})` \| (.+) \|$")


# --- helpers ----------------------------------------------------------------------------------


def _iss_lines() -> list[str]:
    return ISS.read_text(encoding="utf-8").splitlines()


def _iss_sections() -> dict[str, list[str]]:
    """Section name (``"Setup"``, ``"Registry"`` ...) to its lines, comments and blanks dropped;
    preprocessor lines (``#...``) are kept. Lines before the first section go under ``""``."""
    sections: dict[str, list[str]] = {"": []}
    current = ""
    for raw in _iss_lines():
        line = raw.strip()
        if not line or line.startswith(";"):
            continue
        match = re.fullmatch(r"\[(\w+)\]", line)
        if match:
            current = match.group(1)
            sections.setdefault(current, [])
            continue
        sections[current].append(line)
    return sections


def _iss_params(line: str) -> dict[str, str]:
    """The parameters of an entry line (``Name: value; Name: "quoted"``), quoted values decoded
    (a doubled quote inside quotes is one quote)."""
    params: dict[str, str] = {}
    i = 0
    while i < len(line):
        colon = line.index(":", i)
        name = line[i:colon].strip()
        i = colon + 1
        while i < len(line) and line[i] == " ":
            i += 1
        if i < len(line) and line[i] == '"':
            value: list[str] = []
            i += 1
            while True:
                if line[i] == '"':
                    if i + 1 < len(line) and line[i + 1] == '"':
                        value.append('"')
                        i += 2
                        continue
                    i += 1
                    break
                value.append(line[i])
                i += 1
            text = "".join(value)
            end = line.find(";", i)
            assert line[i : end if end >= 0 else len(line)].strip() == "", line
        else:
            end = line.find(";", i)
            text = line[i : end if end >= 0 else len(line)].strip()
        assert name not in params, f"{name} twice in {line}"
        params[name] = text
        i = end + 1 if end >= 0 else len(line)
        while i < len(line) and line[i] == " ":
            i += 1
    return params


def _registry() -> list[dict[str, str]]:
    return [_iss_params(line) for line in _iss_sections()["Registry"]]


def _desktop_entries() -> list[tuple[str, str]]:
    lines = DESKTOP.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "[Desktop Entry]"
    pairs = []
    for line in lines[1:]:
        assert line, "blank line in the entry"
        assert not line.startswith(("#", "[")), f"unexpected line {line!r}"
        key, sep, value = line.partition("=")
        assert sep, f"not key=value: {line!r}"
        assert key == key.strip(), line
        assert value == value.strip(), line
        pairs.append((key, value))
    return pairs


def _lf_sha256(path: Path) -> str:
    """SHA-256 of a file with CRLF read as LF (Git may check text out with CRLF on Windows)."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _committed_licence_files() -> list[str]:
    return sorted(
        path.relative_to(LICENSES).as_posix()
        for path in LICENSES.rglob("*")
        if path.is_file() and path.name not in {"SOURCES.md", ".DS_Store"}
    )


def _hdf5plugin_entry_files(entry: str) -> list[Path]:
    path = LICENSES / "hdf5plugin" / entry
    if entry.endswith("/"):
        assert path.is_dir(), f"missing folder hdf5plugin/{entry}"
        return sorted(p for p in path.iterdir() if p.is_file() and p.name != ".DS_Store")
    return [path]


# --- macOS ------------------------------------------------------------------------------------


def test_entitlements_hold_exactly_disable_library_validation() -> None:
    data = ENTITLEMENTS.read_bytes()
    assert data.startswith(b'<?xml version="1.0" encoding="UTF-8"?>')
    assert plistlib.loads(data) == {"com.apple.security.cs.disable-library-validation": True}


@pytest.mark.skipif(sys.platform != "darwin", reason="plutil exists on macOS only")
def test_entitlements_pass_plutil_lint() -> None:
    result = subprocess.run(
        ["plutil", "-lint", str(ENTITLEMENTS)], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stdout + result.stderr


# --- Windows (Inno Setup) ---------------------------------------------------------------------


def test_iss_setup_directives() -> None:
    lines = _iss_sections()["Setup"]
    values: dict[str, str] = {}
    signed: dict[str, str] = {}
    in_sign = False
    for line in lines:
        if line == "#ifdef Sign":
            in_sign = True
            continue
        if line == "#endif":
            in_sign = False
            continue
        assert not line.startswith("#"), f"unexpected preprocessor line in [Setup]: {line}"
        key, sep, value = line.partition("=")
        assert sep, line
        target = signed if in_sign else values
        assert key not in values, f"{key} twice"
        assert key not in signed, f"{key} twice"
        target[key] = value
    for key, value in SETUP.items():
        assert values.get(key) == value, f"[Setup] {key}={values.get(key)!r}, expected {value!r}"
    assert signed == SIGN_SETUP


def test_iss_error_guards_for_every_define() -> None:
    lines = [line.strip() for line in _iss_lines()]
    for name in ISS_DEFINES:
        start = lines.index(f"#ifndef {name}")
        assert lines[start + 1].startswith(f"#error {name} is not defined"), lines[start + 1]
        assert lines[start + 2] == "#endif"
        assert f"{{#{name}}}" in ISS.read_text(encoding="utf-8"), f"{name} is never used"
    text = "\n".join(lines)
    assert "#define VersionNumbers GetVersionNumbersString(AppExeFile)" in text
    assert '#if VersionNumbers == ""' in text


def test_iss_holds_no_version_number() -> None:
    """Rule 79: the version comes from ``/DAppVersion``; the only dotted number is Windows'
    own minimum (10.0.17763)."""
    text = ISS.read_text(encoding="utf-8")
    numbers = set(re.findall(r"\b\d+(?:\.\d+){2,}\b", text))
    assert numbers == {"10.0.17763"}
    version = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))["project"][
        "version"
    ]
    assert version not in text


def test_iss_tasks_icons_files_and_run() -> None:
    sections = _iss_sections()
    tasks = {params["Name"]: params for params in map(_iss_params, sections["Tasks"])}
    assert set(tasks) == {"associate", "desktopicon"}
    assert tasks["associate"] == {
        "Name": "associate",
        "Description": "Open .h5, .hdf5 and .he5 files with TinyH5",
        "GroupDescription": "File types:",
    }
    assert tasks["desktopicon"]["Description"] == "{cm:CreateDesktopIcon}"
    assert tasks["desktopicon"]["Flags"] == "unchecked"
    icons = [_iss_params(line) for line in sections["Icons"]]
    assert {"Name": "{autoprograms}\\TinyH5", "Filename": "{app}\\TinyH5.exe"} in icons
    assert {
        "Name": "{autodesktop}\\TinyH5",
        "Filename": "{app}\\TinyH5.exe",
        "Tasks": "desktopicon",
    } in icons
    assert [_iss_params(line) for line in sections["Files"]] == [
        {
            "Source": "{#SourceDir}\\*",
            "DestDir": "{app}",
            "Flags": "ignoreversion recursesubdirs createallsubdirs",
        }
    ]
    assert [_iss_params(line) for line in sections["Run"]] == [
        {
            "Filename": "{app}\\TinyH5.exe",
            "Description": "{cm:LaunchProgram,TinyH5}",
            "Flags": "nowait postinstall skipifsilent",
        }
    ]
    assert [_iss_params(line) for line in sections["Languages"]] == [
        {"Name": "english", "MessagesFile": "compiler:Default.isl"}
    ]


def test_iss_progids_and_applications_key() -> None:
    entries = _registry()
    assert all(entry["Root"] == "HKA" for entry in entries), "every entry uses HKA (6.3)"
    progid_names = ((HDF5_PROGID, "HDF5 file"), (DATA_PROGID, "Scientific data file (TinyH5)"))
    for progid, name in progid_names:
        key = f"Software\\Classes\\{progid}"
        assert {
            "Root": "HKA",
            "Subkey": key,
            "ValueType": "string",
            "ValueName": "",
            "ValueData": name,
            "Flags": "uninsdeletekey",
        } in entries
        assert {
            "Root": "HKA",
            "Subkey": f"{key}\\DefaultIcon",
            "ValueType": "string",
            "ValueName": "",
            "ValueData": "{app}\\TinyH5.exe,0",
        } in entries
        assert {
            "Root": "HKA",
            "Subkey": f"{key}\\shell\\open\\command",
            "ValueType": "string",
            "ValueName": "",
            "ValueData": OPEN_COMMAND,
        } in entries
    app_key = "Software\\Classes\\Applications\\TinyH5.exe"
    assert {
        "Root": "HKA",
        "Subkey": app_key,
        "ValueType": "string",
        "ValueName": "FriendlyAppName",
        "ValueData": "TinyH5",
        "Flags": "uninsdeletekey",
    } in entries
    supported = [
        entry["ValueName"] for entry in entries if entry["Subkey"] == f"{app_key}\\SupportedTypes"
    ]
    assert supported == [ext for ext, _ in EXTENSIONS]
    assert {
        "Root": "HKA",
        "Subkey": f"{app_key}\\shell\\open\\command",
        "ValueType": "string",
        "ValueName": "",
        "ValueData": OPEN_COMMAND,
    } in entries


def test_iss_open_with_lines_per_extension_in_table_order() -> None:
    entries = _registry()
    expected: list[dict[str, str]] = []
    for ext, progid in EXTENSIONS:
        key = f"Software\\Classes\\{ext}"
        expected += [
            {"Root": "HKA", "Subkey": key, "Flags": "uninsdeletekeyifempty"},
            {"Root": "HKA", "Subkey": f"{key}\\OpenWithProgids", "Flags": "uninsdeletekeyifempty"},
            {
                "Root": "HKA",
                "Subkey": f"{key}\\OpenWithProgids",
                "ValueType": "string",
                "ValueName": progid,
                "ValueData": "",
                "Flags": "uninsdeletevalue",
            },
        ]
    start = entries.index(expected[0])
    assert entries[start : start + len(expected)] == expected


def test_iss_defaults_only_for_hdf5_extensions_with_the_associate_task() -> None:
    """Rule 86: a default value (the extension key's unnamed value) is written only for .h5,
    .hdf5 and .he5, and only under the ``associate`` task."""
    defaults = [
        entry
        for entry in _registry()
        if re.fullmatch(r"Software\\Classes\\\.[a-z0-9]+", entry["Subkey"])
        and entry.get("ValueType") is not None
    ]
    assert defaults == [
        {
            "Root": "HKA",
            "Subkey": f"Software\\Classes\\{ext}",
            "ValueType": "string",
            "ValueName": "",
            "ValueData": HDF5_PROGID,
            "Tasks": "associate",
        }
        for ext in DEFAULT_EXTENSIONS
    ]
    assert [entry for entry in _registry() if "Tasks" in entry] == defaults


def test_iss_code_removes_only_its_own_default_value() -> None:
    code = "\n".join(_iss_sections()["Code"])
    assert f"HDF5ProgId = '{HDF5_PROGID}';" in code
    assert "procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);" in code
    assert "if CurUninstallStep = usUninstall then" in code
    assert "if RegQueryStringValue(HKA, Key, '', Value) then" in code
    assert "if CompareText(Value, HDF5ProgId) = 0 then" in code
    assert "RegDeleteValue(HKA, Key, '');" in code
    calls = re.findall(r"RemoveDefaultIfOurs\('([^']+)'\);", code)
    assert calls == list(DEFAULT_EXTENSIONS)
    assert "RegDeleteKey" not in code, "empty keys go through the uninsdeletekeyifempty lines"


# --- Linux ------------------------------------------------------------------------------------


def test_desktop_entry_is_the_contract_text() -> None:
    assert DESKTOP.read_text(encoding="utf-8") == DESKTOP_TEXT


def test_desktop_entry_validates() -> None:
    pairs = _desktop_entries()
    keys = [key for key, _ in pairs]
    assert len(keys) == len(set(keys)), "duplicate keys"
    assert set(keys) <= DESKTOP_KEYS
    entry = dict(pairs)
    assert entry["Type"] == "Application"
    assert entry["Name"]
    assert entry["Terminal"] in {"true", "false"}
    exec_args = entry["Exec"].split()
    assert exec_args == ["tinyh5", "%F"]
    assert entry["TryExec"] == exec_args[0]
    assert re.findall(r"%[a-zA-Z]", entry["Exec"]) == ["%F"]
    for key in ("Categories", "MimeType", "Keywords"):
        assert entry[key].endswith(";"), f"{key} must end with ';'"
    categories = entry["Categories"].rstrip(";").split(";")
    assert set(categories) & MAIN_CATEGORIES == {"Science"}
    assert set(categories) <= MAIN_CATEGORIES | ADDITIONAL_CATEGORIES
    assert tuple(entry["MimeType"].rstrip(";").split(";")) == LINUX_MIME_TYPES
    assert entry["Icon"] == "org.tinyh5.TinyH5" == DESKTOP.stem


def test_mime_package_defines_exactly_the_two_types() -> None:
    root = ET.parse(MIME_XML).getroot()  # noqa: S314  (the repository's own file)
    assert root.tag == f"{MIME_NS}mime-info"
    types = {element.get("type"): element for element in root}
    assert list(types) == ["application/x-hdf5", "application/x-netcdf"]
    assert all(element.tag == f"{MIME_NS}mime-type" for element in root)
    hdf5 = types["application/x-hdf5"]
    assert [(child.tag, child.attrib, (child.text or "").strip()) for child in hdf5] == [
        (f"{MIME_NS}comment", {}, "HDF5 file"),
        (f"{MIME_NS}sub-class-of", {"type": "application/x-hdf"}, ""),
        (f"{MIME_NS}glob", {"pattern": "*.he5"}, ""),
    ]
    netcdf = types["application/x-netcdf"]
    assert [(child.tag, child.attrib) for child in netcdf] == [
        (f"{MIME_NS}glob", {"pattern": "*.nc4"})
    ]
    assert not list(root.iter(f"{MIME_NS}magic")), "no magic: other apps' detection stays as is"
    assert set(types) <= set(LINUX_MIME_TYPES)


def test_apprun_starts_the_bundled_executable() -> None:
    lines = APPRUN.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "#!/bin/sh"
    code = [line for line in lines[1:] if line and not line.startswith("#")]
    assert code == ['HERE="$(dirname "$(readlink -f "$0")")"', 'exec "$HERE/usr/bin/tinyh5" "$@"']


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="Windows has no executable bit and Git may check the script out with CRLF there; "
    "the AppImage is built on Linux",
)
def test_apprun_is_an_executable_lf_script() -> None:
    assert APPRUN.stat().st_mode & 0o111 == 0o111
    assert b"\r" not in APPRUN.read_bytes()


@pytest.mark.skipif(shutil.which("sh") is None, reason="no POSIX sh on this machine")
def test_apprun_passes_sh_syntax_check() -> None:
    sh = shutil.which("sh")
    assert sh is not None
    result = subprocess.run([sh, "-n", str(APPRUN)], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr


# --- licence texts ----------------------------------------------------------------------------


@pytest.mark.parametrize("name", LICENSE_TEXTS)
def test_licence_text_exists_and_is_not_empty(name: str) -> None:
    path = LICENSES / name
    assert path.is_file(), f"missing packaging/licenses/{name}"
    assert path.read_text(encoding="utf-8").strip()


def test_gnu_licence_texts_are_the_right_ones() -> None:
    heads = {
        "LGPL-3.0.txt": ("GNU LESSER GENERAL PUBLIC LICENSE", "Version 3, 29 June 2007"),
        "GPL-3.0.txt": ("GNU GENERAL PUBLIC LICENSE", "Version 3, 29 June 2007"),
        "LGPL-2.1.txt": ("GNU LESSER GENERAL PUBLIC LICENSE", "Version 2.1, February 1999"),
    }
    for name, (title, version) in heads.items():
        lines = (LICENSES / name).read_text(encoding="utf-8").splitlines()
        assert [line.strip() for line in lines[:2]] == [title, version], name


def test_gitattributes_keeps_packaging_bytes() -> None:
    """The repository's ``.gitattributes`` turns line-ending conversion off for the licence
    texts, the Linux files and the icon source, so a Windows checkout ships the same bytes
    (gate 1)."""
    lines = (REPO / ".gitattributes").read_text(encoding="utf-8").splitlines()
    rules = {tuple(line.split()) for line in lines if line.strip() and not line.startswith("#")}
    for folder in ("icons", "licenses", "linux"):
        assert (f"packaging/{folder}/**", "-text") in rules, folder


def test_linux_wheel_library_texts_are_the_right_ones() -> None:
    """ICU 73.2 (the Linux PySide6 wheel's) and libaec 1.1.4 (the Linux h5py wheel's), added by
    gate 1: the Unicode licence with ICU's third-party terms, and libaec's BSD-2-Clause."""
    icu = (LICENSES / "ICU-LICENSE.txt").read_text(encoding="utf-8")
    assert icu.startswith("UNICODE, INC. LICENSE AGREEMENT - DATA FILES AND SOFTWARE\n")
    assert "Copyright © 1991-2023 Unicode, Inc." in icu
    assert "ICU License - ICU 1.8.1 to ICU 57.1" in icu
    aec = (LICENSES / "LIBAEC-LICENSE.txt").read_text(encoding="utf-8")
    assert "Redistributions in binary form must reproduce the above copyright" in aec
    assert aec.splitlines()[0].startswith("Copyright 2025 ")


@pytest.mark.parametrize("library", sorted(HDF5PLUGIN_FILES))
def test_hdf5plugin_library_texts_exist(library: str) -> None:
    for entry in HDF5PLUGIN_FILES[library]:
        files = _hdf5plugin_entry_files(entry)
        assert files, f"{library}: hdf5plugin/{entry} holds no file"
        for path in files:
            assert path.is_file(), f"{library}: missing hdf5plugin/{entry}"
            assert path.stat().st_size > 0, f"{library}: empty {path}"


def test_hdf5plugin_map_covers_the_twelve_libraries_and_every_committed_file() -> None:
    assert len(HDF5PLUGIN_FILES) == 12
    spec = importlib.util.find_spec("hdf5plugin")  # located, not imported
    assert spec is not None
    assert spec.submodule_search_locations
    plugins = Path(spec.submodule_search_locations[0]) / "plugins"
    stems = {path.name.split(".")[0] for path in plugins.glob("libh5*")}
    assert stems == set(HDF5PLUGIN_FILES), "every installed filter library has a row"
    referenced = {
        path.relative_to(LICENSES).as_posix()
        for entries in HDF5PLUGIN_FILES.values()
        for entry in entries
        for path in _hdf5plugin_entry_files(entry)
    }
    committed = {name for name in _committed_licence_files() if name.startswith("hdf5plugin/")}
    assert committed == referenced, "a committed hdf5plugin text belongs to no library"


def test_python_runtime_names_its_libraries_and_holds_apache_2() -> None:
    text = (LICENSES / "PYTHON-RUNTIME.txt").read_text(encoding="utf-8")
    for library in PYTHON_RUNTIME_LIBRARIES:
        assert library in text, library
    for line in (
        "Apache License",
        "Version 2.0, January 2004",
        "TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION",
        "9. Accepting Warranty or Additional Liability.",
        "END OF TERMS AND CONDITIONS",
    ):
        assert line in text, line
    assert "OpenSSL 3.0.16" in text
    assert "python-build-standalone" in text
    assert "20250902" in text


def test_appimage_runtime_names_libfuse_with_its_source() -> None:
    text = (LICENSES / "APPIMAGE-RUNTIME.txt").read_text(encoding="utf-8")
    assert "libfuse 3.15.0" in text
    assert LIBFUSE_SOURCE in text
    assert "LGPL-2.1.txt" in text
    assert "20251108" in text
    assert "2fca8b443c92510f1483a883f60061ad09b46b978b2631c807cd873a47ec260d" in text
    for name in ("squashfuse", "zstd", "zlib", "musl", "mimalloc", "MIT License"):
        assert name in text, name


def test_relinking_notice_names_each_platform() -> None:
    text = (LICENSES / "LGPL-RELINKING.txt").read_text(encoding="utf-8")
    for needle in (
        "{app}\\_internal\\PySide6\\Qt6*.dll",
        "TinyH5.app/Contents/Frameworks/PySide6/Qt/lib/*.framework",
        "codesign --force --deep --sign - TinyH5.app",
        "--appimage-extract",
        "squashfs-root/usr/lib/tinyh5/_internal/PySide6/Qt/lib/libQt6*.so.6",
        "squashfs-root/AppRun",
        "appimagetool",
        "Qt 6.9.3",
        "PySide6 6.9.3",
        "https://code.qt.io/",
        "https://download.qt.io/official_releases/QtForPython/",
    ):
        assert needle in text, needle


def test_qt_notice_names_the_licence_and_the_other_texts() -> None:
    text = (LICENSES / "QT-NOTICE.txt").read_text(encoding="utf-8")
    for needle in (
        "Qt 6.9.3",
        "PySide6-Essentials 6.9.3",
        "shiboken6 6.9.3",
        "LGPL-3.0.txt",
        "GPL-3.0.txt",
        "QT-THIRD-PARTY.txt",
        "LGPL-RELINKING.txt",
        "https://doc.qt.io/qt-6/licenses-used-in-qt.html",
    ):
        assert needle in text, needle


def test_qt_third_party_is_well_formed() -> None:
    """Each component block has its five fields, every text reference resolves to a text block
    in the second part, and the three Qt modules and well-known components are present."""
    text = (LICENSES / "QT-THIRD-PARTY.txt").read_text(encoding="utf-8")
    components, _, texts = text.partition("\nLicence texts\n")
    assert texts, "no licence texts part"
    blocks = components.split("-" * 78 + "\n")[1:]
    assert len(blocks) >= 70
    labels = set(re.findall(r"^\[(T\d+)\] ", texts, flags=re.MULTILINE))
    for block in blocks:
        lines = block.splitlines()
        fields = [line.strip().split(":", 1)[0] for line in lines[1:] if line.startswith("  ")]
        for field in ("Source path", "Version", "Licence", "Copyright", "Licence text"):
            assert field in fields, f"{lines[0]}: no {field}"
        assert re.search(r"\(SPDX: [^)]+\)", block), lines[0]
        refs = re.findall(r"\[(T\d+)\]", block)
        assert refs, lines[0]
        assert set(refs) <= labels, lines[0]
    for module in ("qtbase/", "qtsvg/", "qtwayland/"):
        assert f"Source path: {module}" in components, module
    for name in ("PCRE2", "HarfBuzz-NG", "Freetype 2", "MD4C", "Data Compression Library (zlib)"):
        assert f"\n{name}\n" in components, name


def test_sources_md_names_each_committed_text_with_its_sha256_and_url() -> None:
    rows: dict[str, tuple[str, str]] = {}
    for line in SOURCES.read_text(encoding="utf-8").splitlines():
        match = _FILE_ROW.match(line)
        if match:
            name, digest, source = match.groups()
            assert name not in rows, f"{name} listed twice"
            rows[name] = (digest, source)
    committed = _committed_licence_files()
    assert sorted(rows) == committed
    for name in committed:
        digest, source = rows[name]
        assert digest == _lf_sha256(LICENSES / name), f"{name} changed: update SOURCES.md"
        assert "https://" in source, f"{name}: no source URL"


def test_sources_md_downloads_have_url_and_sha256() -> None:
    text = SOURCES.read_text(encoding="utf-8")
    section = text.split("## 1. Downloads", 1)[1].split("## 2.", 1)[0]
    rows = [line for line in section.splitlines() if line.startswith("| http")]
    assert len(rows) >= 20
    for row in rows:
        assert len(_SHA256.findall(row)) == 1, row
    for needle in (
        "hdf5plugin-7.1.0.tar.gz",
        "qtbase-everywhere-src-6.9.3.tar.xz",
        "qtsvg-everywhere-src-6.9.3.tar.xz",
        "qtwayland-everywhere-src-6.9.3.tar.xz",
        "lgpl-3.0.txt",
        "gpl-3.0.txt",
        "lgpl-2.1.txt",
        "aarch64-apple-darwin-pgo%2Blto-full.tar.zst",
        "runtime-x86_64",
    ):
        assert needle in section, needle


def test_hdf5plugin_sdist_hash_matches_uv_lock() -> None:
    lock = tomllib.loads((REPO / "uv.lock").read_text(encoding="utf-8"))
    (package,) = [p for p in lock["package"] if p["name"] == "hdf5plugin"]
    digest = package["sdist"]["hash"].removeprefix("sha256:")
    text = SOURCES.read_text(encoding="utf-8")
    section = text.split("## 1. Downloads", 1)[1].split("## 2.", 1)[0]
    (row,) = [line for line in section.splitlines() if "hdf5plugin-7.1.0.tar.gz |" in line]
    assert package["sdist"]["url"] in row
    assert digest in row


# --- rule 90 ----------------------------------------------------------------------------------


def test_packaging_is_not_a_python_package() -> None:
    python_files = sorted(
        path.relative_to(PACKAGING).as_posix()
        for path in PACKAGING.rglob("*.py")
        if "__pycache__" not in path.parts
    )
    assert python_files == ["pyinstaller/rthooks/tinyh5_rth_pyside6.py"]
    assert not list(PACKAGING.rglob("__init__.py"))
