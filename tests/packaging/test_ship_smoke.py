"""``ship.smoke`` and ``scripts/smoke_release.py``: report checks, the release report, the command
line's dispatch to the OS modules (fakes, rule 91) and ``ship.macos.smoke``'s flow with a fake
image and a fake app (contract 4.6.7, 4.6.9, 4.7, 8.1). No installer and no app runs here.
"""

from __future__ import annotations

import contextlib
import json
import os
import plistlib
import shutil
import subprocess
import sys
import time
import types
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest
from ship import macos, meta, smoke

VERSION = "1.2.3"
SMOKE_RELEASE = meta.REPO_ROOT / "scripts" / "smoke_release.py"


def passing_report(**changes: object) -> dict[str, Any]:
    """A self-test report that passes ``check_report`` for macos-arm64 offscreen (4.4)."""
    report: dict[str, Any] = {
        "schema": 1,
        "ok": True,
        "version": VERSION,
        "frozen": True,
        "executable": "/Volumes/TinyH5/TinyH5.app/Contents/MacOS/TinyH5",
        "platform": "darwin",
        "machine": "arm64",
        "qt_platform": "offscreen",
        "malloc_large_cache": "0",
        "reexec": True,
        "file": "/data/zoo.h5",
        "object": "/filters/zstd",
        "versions": {"python": "3.12.11", "qt": "6.9.3"},
        "phases": [
            {"name": name, "ok": True, "ms": 10.0 * (index + 1), "detail": ""}
            for index, name in enumerate(smoke.PHASES)
        ],
        "worker": {"pid": 123, "qt_modules": []},
        "external_env_ok": True,
        "qt_plugins_loaded": [],
        "elapsed_ms": 4321.0,
        "log_tail": [],
    }
    report.update(changes)
    return report


def failed_phase(report: dict[str, Any], name: str, detail: str) -> dict[str, Any]:
    for phase in report["phases"]:
        if phase["name"] == name:
            phase.update(ok=False, detail=detail)
    report["ok"] = False
    return report


# ---------------------------------------------------------------------------------------------
# check_report
# ---------------------------------------------------------------------------------------------
def test_a_passing_report_has_no_problem() -> None:
    assert smoke.check_report(passing_report(), target="macos-arm64", version=VERSION) == []
    linux = passing_report(malloc_large_cache=None, qt_plugins_loaded=["libqoffscreen.so"])
    assert smoke.check_report(linux, target="linux-x86_64", version=VERSION) == []


def test_the_version_defaults_to_pyproject() -> None:
    report = passing_report(version=meta.project_version())
    assert smoke.check_report(report, target="macos-arm64") == []
    problems = smoke.check_report(passing_report(version="0.0.0"), target="macos-arm64")
    assert problems == [f"version is '0.0.0', expected {meta.project_version()!r}"]


def _without_phase(name: str) -> dict[str, Any]:
    report = passing_report()
    report["phases"] = [phase for phase in report["phases"] if phase["name"] != name]
    return report


PROBLEMS: list[tuple[str, Callable[[], dict[str, Any]], str, dict[str, Any], list[str]]] = [
    ("schema", lambda: passing_report(schema=2), "macos-arm64", {}, ["schema is 2, expected 1"]),
    (
        "ok-false",
        lambda: passing_report(ok=False),
        "macos-arm64",
        {},
        ["the self-test did not pass (ok is not true)"],
    ),
    (
        "phase-missing",
        lambda: _without_phase("worker_read"),
        "macos-arm64",
        {},
        ["phase worker_read is missing"],
    ),
    (
        "phase-failed",
        lambda: failed_phase(passing_report(), "plot", "no frame painted"),
        "macos-arm64",
        {},
        ["the self-test did not pass (ok is not true)", "phase plot failed: no frame painted"],
    ),
    (
        "no-phases",
        lambda: passing_report(phases=None),
        "macos-arm64",
        {},
        ["the report lists no phases"],
    ),
    (
        "frozen",
        lambda: passing_report(frozen=False),
        "macos-arm64",
        {},
        ["frozen is False, expected True"],
    ),
    (
        "from-source",
        passing_report,
        "macos-arm64",
        {"expect_frozen": False},
        ["frozen is True, expected False"],
    ),
    (
        "worker-qt",
        lambda: passing_report(worker={"pid": 1, "qt_modules": ["PySide6.QtCore"]}),
        "macos-arm64",
        {},
        ["the worker loaded Qt modules: PySide6.QtCore"],
    ),
    (
        "worker-missing",
        lambda: passing_report(worker=None),
        "macos-arm64",
        {},
        ["the report has no list of the worker's Qt modules"],
    ),
    (
        "malloc",
        lambda: passing_report(malloc_large_cache=None),
        "macos-x86_64",
        {},
        ["malloc_large_cache is None, expected '0'"],
    ),
    (
        "version",
        lambda: passing_report(version="1.2.4"),
        "macos-arm64",
        {},
        ["version is '1.2.4', expected '1.2.3'"],
    ),
    (
        "qt-platform",
        lambda: passing_report(qt_platform="offscreen"),
        "macos-arm64",
        {"qt_platform": "cocoa"},
        ["qt_platform is 'offscreen', expected 'cocoa'"],
    ),
    (
        "external-env",
        lambda: passing_report(external_env_ok=False),
        "linux-x86_64",
        {},
        [
            (
                "external_env_ok is not true (a program the app starts would inherit the "
                "bundle's environment)"
            )
        ],
    ),
    (
        "xcb-plugin",
        lambda: passing_report(qt_platform="xcb", qt_plugins_loaded=["libqoffscreen.so"]),
        "linux-x86_64",
        {"qt_platform": "xcb", "plugins": ("libqxcb.so",)},
        ["the Qt plugin libqxcb.so was not loaded"],
    ),
    (
        "reexec",
        lambda: passing_report(reexec=False),
        "macos-arm64",
        {"expect_reexec": True},
        ["reexec is False, expected True"],
    ),
    (
        "exit-code",
        lambda: passing_report(exit_code=1),
        "macos-arm64",
        {},
        ["the self-test exited with 1"],
    ),
    (
        "smoke-error",
        lambda: passing_report(error="no readable report selftest-macos-arm64.json (exit 1)"),
        "macos-arm64",
        {},
        ["smoke: no readable report selftest-macos-arm64.json (exit 1)"],
    ),
]


@pytest.mark.parametrize(
    ("make", "target", "options", "expected"),
    [case[1:] for case in PROBLEMS],
    ids=[case[0] for case in PROBLEMS],
)
def test_each_problem_is_reported_once(
    make: Callable[[], dict[str, Any]],
    target: str,
    options: dict[str, Any],
    expected: list[str],
) -> None:
    report = make()
    if target.startswith("linux") and "malloc_large_cache" in report:
        report["malloc_large_cache"] = None  # not a macOS run
    assert smoke.check_report(report, target=target, version=VERSION, **options) == expected


def test_the_malloc_policy_is_checked_only_on_macos() -> None:
    report = passing_report(malloc_large_cache=None)
    for target in ("windows-x64", "linux-x86_64"):
        assert smoke.check_report(report, target=target, version=VERSION) == []


def test_gtk3_is_required_under_the_gnome_theme_on_linux_only() -> None:
    gnome = {"QT_QPA_PLATFORMTHEME": "gtk3"}
    assert smoke.required_plugins("xcb", "linux-x86_64", {}) == ("libqxcb.so",)
    assert smoke.required_plugins("xcb", "linux-x86_64", gnome) == ("libqxcb.so", "libqgtk3.so")
    assert smoke.required_plugins("offscreen", "linux-x86_64", {}) == ()
    assert smoke.required_plugins("offscreen", "linux-x86_64", gnome) == ()
    assert smoke.required_plugins("cocoa", "macos-arm64", gnome) == ()
    report = passing_report(qt_platform="xcb", qt_plugins_loaded=["libqxcb.so"])
    problems = smoke.check_report(
        report,
        target="linux-x86_64",
        qt_platform="xcb",
        plugins=smoke.required_plugins("xcb", "linux-x86_64", gnome),
        version=VERSION,
    )
    assert problems == ["the Qt plugin libqgtk3.so was not loaded"]
    report["qt_plugins_loaded"] = ["libqgtk3.so", "libqoffscreen.so", "libqxcb.so"]
    assert (
        smoke.check_report(
            report,
            target="linux-x86_64",
            qt_platform="xcb",
            plugins=("libqxcb.so", "libqgtk3.so"),
            version=VERSION,
        )
        == []
    )


def test_selftest_environ_drops_the_policy_and_the_test_hooks() -> None:
    environ = {
        "PATH": "/usr/bin",
        "HOME": "/home/u",
        "MallocLargeCache": "0",
        "TINYH5_NO_REEXEC": "1",
        "TINYH5_APP_DIR": "/tmp/app",
        "TINYH5_TEST_QUIT_AFTER_MS": "0",
        "QT_QPA_PLATFORM": "offscreen",
        "QT_QPA_PLATFORMTHEME": "gtk3",
    }
    env = smoke.selftest_environ(environ, "cocoa")
    assert env == {
        "PATH": "/usr/bin",
        "HOME": "/home/u",
        "QT_QPA_PLATFORM": "cocoa",
        "QT_QPA_PLATFORMTHEME": "gtk3",
    }
    assert "MallocLargeCache" in environ  # the caller's mapping is not changed


def test_selftest_environ_ignores_the_case_of_names_on_windows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Windows ignores the case of variable names and its ``os.environ`` lists them in upper
    case: ``MALLOCLARGECACHE`` is the allocator policy too and must go; elsewhere only the exact
    names go."""
    environ = {
        "PATH": "C:\\Windows",
        "MALLOCLARGECACHE": "0",
        "PythonPath": "C:\\lib",
        "TINYH5_APP_DIR": "C:\\app",
    }
    monkeypatch.setattr(os, "name", "nt")
    on_windows = smoke.selftest_environ(environ, "windows")
    monkeypatch.setattr(os, "name", "posix")
    elsewhere = smoke.selftest_environ(environ, "offscreen")
    monkeypatch.undo()
    assert on_windows == {"PATH": "C:\\Windows", "QT_QPA_PLATFORM": "windows"}
    assert elsewhere == {
        "PATH": "C:\\Windows",
        "MALLOCLARGECACHE": "0",
        "PythonPath": "C:\\lib",
        "QT_QPA_PLATFORM": "offscreen",
    }


def test_report_labels_follow_the_platforms() -> None:
    platforms = ("offscreen", "cocoa")
    labels = [smoke.report_label(i, platforms) for i in range(4)]
    assert labels == ["offscreen", "cocoa", "copy", "extra1"]
    assert [smoke.report_label(i, platforms, all_users=True) for i in range(2)] == [
        "allusers",
        "allusers-cocoa",
    ]
    names = [meta.report_name("selftest", "macos-arm64", label) for label in labels[:3]]
    assert names == [
        "selftest-macos-arm64.json",
        "selftest-macos-arm64-cocoa.json",
        "selftest-macos-arm64-copy.json",
    ]


# ---------------------------------------------------------------------------------------------
# summarize
# ---------------------------------------------------------------------------------------------
def bundle_report(target: str, **changes: object) -> dict[str, Any]:
    data: dict[str, Any] = {
        "schema": 1,
        "target": target,
        "version": VERSION,
        "ok": True,
        "problems": [],
        "bundle_bytes": 140_201_591,
        "installer": meta.artifact_name(target, VERSION),
        "installer_bytes": 41_014_219,
        "files": 357,
        "components": [["PySide6", 58_491_508], ["numpy", 25_236_096]],
        "floor": {"binaries": 84, "offenders": []},
        "tools": {"Python": "3.12.11", "PyInstaller": "6.22.3"},
        "pruned": [],
        "top_level_libs": [],
        "system_packages": [],
    }
    data.update(changes)
    return data


def write(path: Path, data: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


EXPECTED_SMALL = """\
# TinyH5 release report

Release 1.2.3; reports for 1 of 4 targets. Sizes come from each target's bundle report, times \
from its self-tests (milliseconds).

## Installers and bundles

| Target | Installer | Installer size | Bundle size | Files | Binaries | Bundle check |
|---|---|---:|---:|---:|---:|---|
| macos-arm64 | TinyH5-1.2.3-macos-arm64.dmg | 41.0 MB | 133.7 MiB | 357 | 84 | passed |
| macos-x86_64 | missing | | | | | |
| windows-x64 | missing | | | | | |
| linux-x86_64 | missing | | | | | |

## Self-tests

| Target | Report | Qt platform | Result | Total | runtime | resources | filters | open | \
read | worker | worker_read | plot | imports | shutdown |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| macos-arm64 | a/selftest-macos-arm64.json | offscreen | passed | 4,321 | 10 | 20 | 30 | 40 | \
50 | 60 | 70 | 80 | 90 | 100 |
| macos-x86_64 | missing | | | | | | | | | | | | | |
| windows-x64 | missing | | | | | | | | | | | | | |
| linux-x86_64 | missing | | | | | | | | | | | | | |

## Details

### macos-arm64

- Bundle report: a/bundle-macos-arm64.json
- Largest components: PySide6 55.8 MiB, numpy 24.1 MiB
- Pruned libraries: none
- Tools: PyInstaller 6.22.3, Python 3.12.11

### macos-x86_64

missing: no bundle or self-test report

### windows-x64

missing: no bundle or self-test report

### linux-x86_64

missing: no bundle or self-test report
"""


def test_summarize_writes_a_stable_markdown_report(tmp_path: Path) -> None:
    write(tmp_path / "a" / "bundle-macos-arm64.json", bundle_report("macos-arm64"))
    write(tmp_path / "a" / "selftest-macos-arm64.json", passing_report())
    (tmp_path / "a" / "notes.json").write_text("{}", encoding="utf-8")  # not a report: ignored
    text = smoke.summarize(tmp_path)
    assert text == EXPECTED_SMALL
    assert smoke.summarize(tmp_path) == text


def _release_tree(root: Path, order: Iterable[int]) -> None:
    files: list[tuple[str, dict[str, Any]]] = [
        ("installer-macos-arm64/bundle-macos-arm64.json", bundle_report("macos-arm64")),
        ("installer-macos-arm64/selftest-macos-arm64.json", passing_report()),
        (
            "installer-macos-arm64/selftest-macos-arm64-cocoa.json",
            passing_report(qt_platform="cocoa"),
        ),
        ("installer-macos-arm64/selftest-macos-arm64-copy.json", passing_report()),
        (
            "installer-windows-x64/bundle-windows-x64.json",
            bundle_report(
                "windows-x64",
                ok=False,
                problems=["size: too big"],
                tools={"Inno Setup": "6.7.1"},
            ),
        ),
        (
            "installer-windows-x64/selftest-windows-x64-allusers.json",
            failed_phase(passing_report(qt_platform="offscreen"), "shutdown", "worker alive"),
        ),
        (
            "installer-linux-x86_64/bundle-linux-x86_64.json",
            bundle_report(
                "linux-x86_64",
                pruned=["libpcre.so.1"],
                system_packages=["libxkbcommon", "xcb-util-cursor"],
            ),
        ),
        (
            "smoke-linux-ubuntu-24.04/selftest-linux-x86_64-xcb.json",
            passing_report(qt_platform="xcb"),
        ),
        ("installer-linux-x86_64/selftest-linux-x86_64.json", passing_report()),
    ]
    for index in order:
        rel, data = files[index]
        write(root / rel, data)


def test_summarize_is_independent_of_file_order_and_lists_every_report(tmp_path: Path) -> None:
    one, two = tmp_path / "one", tmp_path / "two"
    _release_tree(one, range(9))
    _release_tree(two, reversed(range(9)))
    text = smoke.summarize(one)
    assert text == smoke.summarize(two)
    lines = text.splitlines()
    assert "| macos-x86_64 | missing | | | | | |" in lines
    rows = [line for line in lines if line.startswith("| ") and "selftest-" in line]
    assert [row.split(" | ")[1] for row in rows] == [
        "installer-macos-arm64/selftest-macos-arm64-cocoa.json",
        "installer-macos-arm64/selftest-macos-arm64-copy.json",
        "installer-macos-arm64/selftest-macos-arm64.json",
        "installer-windows-x64/selftest-windows-x64-allusers.json",
        "installer-linux-x86_64/selftest-linux-x86_64.json",
        "smoke-linux-ubuntu-24.04/selftest-linux-x86_64-xcb.json",
    ]
    assert any("| windows-x64 |" in line and "| 1 problem(s) |" in line for line in lines)
    assert any("| failed |" in row and "windows" in row for row in rows)
    assert "- Bundle problem: size: too big" in lines
    assert "- Pruned libraries: libpcre.so.1" in lines
    assert "- Build-system packages: libxkbcommon, xcb-util-cursor" in lines
    assert "- Tools: Inno Setup 6.7.1" in lines
    failed = "installer-windows-x64/selftest-windows-x64-allusers.json"
    assert f"- Self-test {failed} failed: shutdown (worker alive)" in lines


def test_summarize_lists_unreadable_reports_and_disagreeing_versions(tmp_path: Path) -> None:
    write(tmp_path / "bundle-macos-arm64.json", bundle_report("macos-arm64"))
    write(tmp_path / "selftest-linux-x86_64.json", passing_report(version="9.9.9"))
    (tmp_path / "selftest-windows-x64.json").write_text("not json", encoding="utf-8")
    text = smoke.summarize(tmp_path)
    assert "Release reports disagree: 1.2.3, 9.9.9;" in text
    assert text.endswith("## Unreadable reports\n\n- selftest-windows-x64.json\n")


# ---------------------------------------------------------------------------------------------
# the command line
# ---------------------------------------------------------------------------------------------
def test_summarize_command_line(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    reports = tmp_path / "reports"
    write(reports / "bundle-macos-arm64.json", bundle_report("macos-arm64"))
    out = tmp_path / "out"
    assert smoke.main(["--summarize", str(reports), "--out", str(out)]) == 0
    assert (out / smoke.RELEASE_REPORT).read_text(encoding="utf-8") == smoke.summarize(reports)
    assert smoke.main(["--summarize", str(tmp_path / "nothing"), "--out", str(out)]) == 1
    capsys.readouterr()


USAGE_ERRORS = [
    (["--summarize", "x"], "--summarize needs --out"),
    (
        [
            "--target",
            "macos-arm64",
            "--artifact",
            "a",
            "--fixture",
            "f",
            "--out",
            "o",
            "--work",
            "w",
        ],
        "--object",
    ),
    (
        [
            "--target",
            "macos-arm64",
            "--artifact",
            "a",
            "--fixture",
            "f",
            "--object",
            "/x",
            "--out",
            "o",
            "--work",
            "w",
            "--all-users",
        ],
        "--all-users is for the Windows installer",
    ),
    (
        [
            "--target",
            "windows-x64",
            "--artifact",
            "a",
            "--fixture",
            "f",
            "--object",
            "/x",
            "--out",
            "o",
            "--work",
            "w",
            "--ldd",
        ],
        "--ldd is for the Linux AppImage",
    ),
    (
        [
            "--target",
            "linux-x86_64",
            "--artifact",
            "a",
            "--fixture",
            "f",
            "--out",
            "o",
            "--work",
            "w",
            "--launchservices",
        ],
        "--launchservices is for the macOS disk image",
    ),
    (
        [
            "--target",
            "macos-arm64",
            "--artifact",
            "a",
            "--fixture",
            "f",
            "--object",
            "/x",
            "--out",
            "o",
            "--work",
            "w",
            "--qt-platform",
            "offscreen,,bad name",
        ],
        "not a comma list of Qt platform names",
    ),
]


@pytest.mark.parametrize(("argv", "message"), USAGE_ERRORS)
def test_usage_errors_exit_2(
    argv: list[str], message: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as raised:
        smoke.main(argv)
    assert raised.value.code == 2
    assert message in capsys.readouterr().err


def fake_os_module(
    name: str, smoke_function: Callable[..., list[dict[str, object]]], **extra: object
) -> types.ModuleType:
    module = types.ModuleType(name)
    module.smoke = smoke_function  # type: ignore[attr-defined]
    for key, value in extra.items():
        setattr(module, key, value)
    return module


def smoke_argv(target: str, tmp_path: Path, *more: str) -> list[str]:
    fixture = tmp_path / "zoo.h5"
    fixture.write_bytes(b"\x89HDF\r\n\x1a\n")
    artifact = tmp_path / meta.artifact_name(target, VERSION)
    artifact.write_bytes(b"installer")
    return [
        "--target",
        target,
        "--artifact",
        str(artifact),
        "--fixture",
        str(fixture),
        "--object",
        "/filters/zstd",
        "--out",
        str(tmp_path / "out"),
        "--work",
        str(tmp_path / "work"),
        *more,
    ]


def test_main_writes_and_checks_each_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    calls: list[dict[str, object]] = []

    def fake_smoke(*args: object, **kwargs: object) -> list[dict[str, object]]:
        calls.append({"args": args, **kwargs})
        version = meta.project_version()
        plugins = ["libqgtk3.so", "libqoffscreen.so", "libqxcb.so"]
        return [
            passing_report(version=version, malloc_large_cache=None),
            passing_report(
                version=version,
                malloc_large_cache=None,
                qt_platform="xcb",
                qt_plugins_loaded=plugins,
            ),
        ]

    monkeypatch.setitem(sys.modules, "ship.linux", fake_os_module("ship.linux", fake_smoke))
    monkeypatch.setenv("QT_QPA_PLATFORMTHEME", "gtk3")
    argv = smoke_argv("linux-x86_64", tmp_path, "--qt-platform", "offscreen,xcb")
    assert smoke.main(argv) == 0, capsys.readouterr()
    assert calls[0]["platforms"] == ("offscreen", "xcb")
    assert calls[0]["all_users"] is False
    assert "ldd" not in calls[0]
    out = tmp_path / "out"
    assert sorted(p.name for p in out.iterdir()) == [
        "selftest-linux-x86_64-xcb.json",
        "selftest-linux-x86_64.json",
    ]
    written = json.loads((out / "selftest-linux-x86_64-xcb.json").read_text(encoding="utf-8"))
    assert written["qt_platform"] == "xcb"


def test_main_fails_on_a_bad_report_or_a_missing_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def fake_smoke(*_args: object, **_kwargs: object) -> list[dict[str, object]]:
        return [passing_report(version=meta.project_version(), worker={"qt_modules": ["Qt"]})]

    monkeypatch.setitem(sys.modules, "ship.macos", fake_os_module("ship.macos", fake_smoke))
    argv = smoke_argv("macos-arm64", tmp_path, "--qt-platform", "offscreen,cocoa")
    assert smoke.main(argv) == 1
    out = capsys.readouterr().out
    assert "problem: selftest-macos-arm64.json: the worker loaded Qt modules: Qt" in out
    assert "problem: 1 report(s) for 2 Qt platform(s)" in out


def test_main_reports_a_failing_smoke(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def fake_smoke(*_args: object, **_kwargs: object) -> list[dict[str, object]]:
        raise meta.ShipError("the uninstaller left TinyH5.HDF5File behind")

    monkeypatch.setitem(sys.modules, "ship.windows", fake_os_module("ship.windows", fake_smoke))
    assert smoke.main(smoke_argv("windows-x64", tmp_path, "--all-users")) == 1
    assert "the uninstaller left TinyH5.HDF5File behind" in capsys.readouterr().err


class _Ldd:
    def __init__(self, problems: list[str], host_missing: list[str]) -> None:
        self.problems = problems
        self.host_missing = host_missing


def test_ldd_runs_on_the_extracted_tree_when_the_smoke_does_not(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    roots: list[Path] = []

    def fake_smoke(*_args: object, **_kwargs: object) -> list[dict[str, object]]:
        (tmp_path / "work" / "squashfs-root").mkdir(parents=True)
        return [passing_report(version=meta.project_version(), malloc_large_cache=None)]

    def ldd_check(root: Path) -> _Ldd:
        roots.append(root)
        return _Ldd(["libxcb-cursor.so.0 => not found"], ["libwayland-client.so.0"])

    module = fake_os_module("ship.linux", fake_smoke, ldd_check=ldd_check)
    monkeypatch.setitem(sys.modules, "ship.linux", module)
    assert smoke.main(smoke_argv("linux-x86_64", tmp_path, "--ldd")) == 1
    assert roots == [tmp_path / "work" / "squashfs-root"]
    report = json.loads((tmp_path / "out" / "ldd-linux-x86_64.json").read_text(encoding="utf-8"))
    assert report == {
        "problems": ["ldd: libxcb-cursor.so.0 => not found"],
        "host_missing": ["libwayland-client.so.0"],
    }
    assert "libwayland-client.so.0 is not on this runner" in capsys.readouterr().out


def test_ldd_is_passed_to_a_smoke_that_takes_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[object] = []

    def fake_smoke(
        *_args: object, platforms: Sequence[str] = (), all_users: bool = False, ldd: bool = False
    ) -> list[dict[str, object]]:
        seen.append(ldd)
        return [passing_report(version=meta.project_version(), malloc_large_cache=None)]

    monkeypatch.setitem(sys.modules, "ship.linux", fake_os_module("ship.linux", fake_smoke))
    assert smoke.main(smoke_argv("linux-x86_64", tmp_path, "--ldd")) == 0
    assert seen == [True]


def test_launchservices_writes_its_text_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    results: list[object] = ["allocator policy: MallocLargeCache=0\nopen\nquit"]

    def check(artifact: Path, fixture: Path, work: Path) -> str:
        result = results.pop(0)
        if isinstance(result, Exception):
            raise result
        return str(result)

    def no_smoke(*_args: object, **_kwargs: object) -> list[dict[str, object]]:
        return []

    module = fake_os_module("ship.macos", no_smoke, launchservices_check=check)
    monkeypatch.setitem(sys.modules, "ship.macos", module)
    argv = smoke_argv("macos-arm64", tmp_path, "--launchservices")
    del argv[argv.index("--object") : argv.index("--object") + 2]  # --launchservices needs none
    assert smoke.main(argv) == 0
    text_file = tmp_path / "out" / "launchservices-macos-arm64.txt"
    assert text_file.read_text(encoding="utf-8").startswith("passed\nallocator policy")
    results.append(macos.LaunchCheckError("no quit line", ["log line 1", "log line 2"]))
    assert smoke.main(argv) == 1
    assert text_file.read_text(encoding="utf-8") == (
        "failed: no quit line\nlog tail:\nlog line 1\nlog line 2\n"
    )
    capsys.readouterr()


def test_the_cli_runs_under_isolated_python(tmp_path: Path) -> None:
    done = subprocess.run(
        [sys.executable, "-I", str(SMOKE_RELEASE), "--help"],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
        cwd=tmp_path,
    )
    assert done.returncode == 0, done.stderr
    for flag in (
        "--target",
        "--artifact",
        "--fixture",
        "--object",
        "--out",
        "--work",
        "--qt-platform",
        "--all-users",
        "--ldd",
        "--launchservices",
        "--summarize",
    ):
        assert flag in done.stdout


# ---------------------------------------------------------------------------------------------
# ship.macos.smoke with a fake image and a fake app
# ---------------------------------------------------------------------------------------------
class Recorder:
    """A ``subprocess.run`` stand-in that records each command and answers through
    ``respond(command) -> (returncode, stdout, stderr)``."""

    def __init__(self, respond: Callable[[list[str]], tuple[int, str, str]] | None = None) -> None:
        self.calls: list[list[str]] = []
        self.respond = respond

    def __call__(
        self, command: Sequence[str], **_kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        args = [str(arg) for arg in command]
        self.calls.append(args)
        code, out, err = self.respond(args) if self.respond else (0, "", "")
        return subprocess.CompletedProcess(args, code, stdout=out, stderr=err)


class FakeImage:
    """A mounted image holding ``TinyH5.app``, an app that writes passing reports, and a tool
    runner whose ``ditto`` copies (``ship.macos.smoke`` without a disk image or an app)."""

    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.volume = tmp_path / "Volumes" / "TinyH5"
        (self.volume / "TinyH5.app" / "Contents" / "MacOS").mkdir(parents=True)
        self.launches: list[tuple[list[str], dict[str, str]]] = []
        self.timeouts: list[float] = []
        self.recorder = Recorder(self.ditto)
        self.fixture = tmp_path / "zoo.h5"
        self.fixture.write_bytes(b"\x89HDF")
        self.artifact = tmp_path / "TinyH5-1.2.3-macos-arm64.dmg"
        self.artifact.write_bytes(b"dmg")
        self.out, self.work = tmp_path / "out", tmp_path / "work"
        monkeypatch.setattr(macos, "mount", self.mount)
        monkeypatch.setattr(macos, "run_app", self.run_app)
        monkeypatch.setenv("MallocLargeCache", "0")
        monkeypatch.setenv("TINYH5_NO_REEXEC", "1")

    @contextlib.contextmanager
    def mount(self, _dmg: Path, **_kwargs: object) -> Iterator[Path]:
        yield self.volume

    def run_app(
        self, command: Sequence[str], *, env: Mapping[str, str], timeout: float, output: Path
    ) -> tuple[int | None, float]:
        self.launches.append((list(command), dict(env)))
        self.timeouts.append(timeout)
        report = Path(command[command.index("--self-test-report") + 1])
        write(report, passing_report(qt_platform=env["QT_QPA_PLATFORM"]))
        output.write_text("PASS runtime 12 ms\n", encoding="utf-8")
        return 0, 1234.5

    @staticmethod
    def ditto(args: list[str]) -> tuple[int, str, str]:
        if args[0] == "ditto":
            shutil.copytree(args[1], args[2], symlinks=True)
        return 0, "", ""

    def smoke(self, platforms: Sequence[str]) -> list[dict[str, object]]:
        return macos.smoke(
            "macos-arm64",
            self.artifact,
            self.fixture,
            "/filters/zstd",
            self.out,
            self.work,
            platforms=platforms,
            run=self.recorder,
        )


@pytest.mark.skipif(sys.platform == "win32", reason="the macOS smoke copies a bundle with links")
def test_macos_smoke_runs_each_platform_then_the_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    image = FakeImage(tmp_path, monkeypatch)
    reports = image.smoke(("offscreen", "cocoa"))
    assert [r["qt_platform"] for r in reports] == ["offscreen", "cocoa", "offscreen"]
    assert all(r["exit_code"] == 0 and r["wall_ms"] == 1234.5 for r in reports)
    assert image.timeouts == [macos.SMOKE_TIMEOUT_S] * 3 == [240.0] * 3
    volume, work, out = image.volume, image.work, image.out
    copy = work / "Apps Ü" / "TinyH5.app"
    executables = [command[0] for command, _env in image.launches]
    mounted = str(volume / "TinyH5.app" / "Contents" / "MacOS" / "TinyH5")
    assert executables == [mounted, mounted, str(copy / "Contents" / "MacOS" / "TinyH5")]
    for command, env in image.launches:
        assert command[1:4] == ["--self-test", str(image.fixture), "/filters/zstd"]
        assert "MallocLargeCache" not in env
        assert "TINYH5_NO_REEXEC" not in env
    platforms = [env["QT_QPA_PLATFORM"] for _c, env in image.launches]
    assert platforms == ["offscreen", "cocoa", "offscreen"]
    assert sorted(p.name for p in out.iterdir()) == [
        "selftest-macos-arm64-cocoa.json",
        "selftest-macos-arm64-copy.json",
        "selftest-macos-arm64.json",
    ]
    calls = image.recorder.calls
    assert [call[:2] for call in calls] == [
        ["codesign", "--verify"],
        ["ditto", str(volume / "TinyH5.app")],
        [macos.LSREGISTER, "-u"],
        ["codesign", "--verify"],
        [macos.LSREGISTER, "-u"],
    ]
    assert calls[0][-1] == str(volume / "TinyH5.app")
    assert calls[1][2] == str(copy)
    assert calls[2][2] == str(volume / "TinyH5.app")
    assert calls[3][-1] == str(copy)
    assert calls[4][2] == str(copy)
    assert not (work / "Apps Ü").exists()  # the copy is gone afterwards
    assert "PASS runtime 12 ms" in capsys.readouterr().out


@pytest.mark.skipif(sys.platform == "win32", reason="the macOS smoke copies a bundle with links")
def test_a_cocoa_only_smoke_does_not_repeat_the_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    image = FakeImage(tmp_path, monkeypatch)
    reports = image.smoke(("cocoa",))
    assert [r["qt_platform"] for r in reports] == ["cocoa"]
    assert [env["QT_QPA_PLATFORM"] for _c, env in image.launches] == ["cocoa"]
    assert [p.name for p in image.out.iterdir()] == ["selftest-macos-arm64-cocoa.json"]
    assert [call[:2] for call in image.recorder.calls] == [
        ["codesign", "--verify"],
        [macos.LSREGISTER, "-u"],
    ]
    capsys.readouterr()


def test_macos_smoke_refuses_all_users_and_other_targets(tmp_path: Path) -> None:
    with pytest.raises(meta.ShipError, match="Windows install option"):
        macos.smoke("macos-arm64", tmp_path, tmp_path, "/", tmp_path, tmp_path, all_users=True)
    with pytest.raises(meta.ShipError, match="not linux-x86_64"):
        macos.smoke("linux-x86_64", tmp_path, tmp_path, "/", tmp_path, tmp_path)


def gone(pid: int, wait_s: float = 5.0) -> bool:
    """True once ``pid`` no longer exists (a killed orphan stays a zombie until init reaps it)."""
    deadline = time.monotonic() + wait_s
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.05)
    return False


@pytest.mark.skipif(sys.platform == "win32", reason="process groups are POSIX")
def test_run_app_kills_the_process_group_on_a_timeout(tmp_path: Path) -> None:
    marker = tmp_path / "child.pid"
    script = (
        "import subprocess, sys, time\n"
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        f"open({str(marker)!r}, 'w').write(str(child.pid))\n"
        "print('started', flush=True)\n"
        "time.sleep(60)\n"
    )
    code, wall_ms = macos.run_app(
        [sys.executable, "-c", script],
        env=dict(os.environ),
        timeout=3.0,
        output=tmp_path / "out.txt",
    )
    assert code is None
    assert 2_500 <= wall_ms <= 30_000
    assert gone(int(marker.read_text(encoding="utf-8")))  # the grandchild went with the group
    assert (tmp_path / "out.txt").read_text(encoding="utf-8") == "started\n"


@pytest.mark.skipif(sys.platform == "win32", reason="process groups are POSIX")
def test_run_app_returns_the_exit_code_and_ends_leftovers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(macos, "_LEFTOVER_GRACE_S", 0.5)
    marker = tmp_path / "child.pid"
    script = (
        "import subprocess, sys\n"
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'],"
        " stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\n"
        f"open({str(marker)!r}, 'w').write(str(child.pid))\n"
        "sys.exit(3)\n"
    )
    code, _wall = macos.run_app(
        [sys.executable, "-c", script],
        env=dict(os.environ),
        timeout=30.0,
        output=tmp_path / "out.txt",
    )
    assert code == 3
    assert "outlived it; killing them" in capsys.readouterr().out
    assert gone(int(marker.read_text(encoding="utf-8")))


def test_mount_point_is_read_from_the_attach_plist() -> None:
    plist = plistlib.dumps(
        {
            "system-entities": [
                {"content-hint": "GUID_partition_scheme", "dev-entry": "/dev/disk9"},
                {"dev-entry": "/dev/disk9s1", "mount-point": "/Volumes/TinyH5 1"},
            ]
        }
    ).decode("utf-8")
    assert macos._mount_point("warning: something\n" + plist) == Path("/Volumes/TinyH5 1")
    with pytest.raises(meta.ShipError, match="mounted no volume"):
        macos._mount_point(plistlib.dumps({"system-entities": []}).decode("utf-8"))
