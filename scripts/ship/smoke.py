"""The artifact smoke test, the self-test report checks and the release report (Milestone 6
contract 4.6.9, 4.7; ``scripts/smoke_release.py``).

Standard library only (rule 80): the tool also runs under a bare ``python3 -I`` on a plain CI
runner (``linux-smoke``). It never imports ``tinyh5``: the self-test's phase names and report
schema are copied here from contract 4.4 (the gate cross-checks them with ``tinyh5.selftest``).

* :func:`check_report` lists what is wrong with one self-test report (``--self-test-report``).
* :func:`main` runs ``ship.<os>.smoke`` for an installer (``importlib``, rule 91), writes each
  report it returns as ``selftest-<target>[-<label>].json`` into ``--out``, checks it and exits 1
  on any problem; ``--launchservices`` runs ``ship.macos.launchservices_check`` instead and
  writes ``launchservices-<target>.txt``.
* :func:`summarize` (``--summarize DIR``) writes ``release-report.md``: per target the installer
  and bundle sizes, the largest components, pruned libraries, tool versions and every self-test
  with its per-phase times, from the ``bundle-*.json`` and ``selftest-*.json`` files under DIR.

Report labels (:func:`report_label`): the i-th report an OS module returns belongs to the i-th
Qt platform asked for (``offscreen`` gives ``selftest-<target>.json``, ``cocoa``
``selftest-<target>-cocoa.json``); a report beyond them is ``copy`` (macOS: the offscreen run of
the ``Apps Ü`` copy of the app). With ``--all-users`` (Windows) the labels are ``allusers`` and
``allusers-<platform>``.
"""

from __future__ import annotations

import argparse
import importlib
import inspect
import json
import os
import re
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from types import ModuleType
from typing import Final

from ship import meta

__all__ = [
    "GTK3_PLUGIN",
    "NATIVE_PLUGINS",
    "PHASES",
    "RELEASE_REPORT",
    "REPORT_SCHEMA",
    "SELFTEST_ENV_DROPS",
    "check_report",
    "main",
    "report_label",
    "required_plugins",
    "selftest_environ",
    "summarize",
    "write_json",
]

#: The self-test's phases in order (contract 4.4, ``tinyh5.selftest.PHASES``).
PHASES: Final = (
    "runtime",
    "resources",
    "filters",
    "open",
    "read",
    "worker",
    "worker_read",
    "plot",
    "imports",
    "shutdown",
)
#: ``schema`` of a self-test report (``tinyh5.selftest.REPORT_SCHEMA``).
REPORT_SCHEMA: Final = 1
#: Qt plugins a native-platform self-test must have loaded (Linux reports list them from
#: ``/proc/self/maps``; elsewhere ``qt_plugins_loaded`` is empty and nothing is required).
NATIVE_PLUGINS: Final = {"xcb": ("libqxcb.so",)}
#: Also required on Linux when the run's ``QT_QPA_PLATFORMTHEME`` is ``gtk3`` (CI's GNOME run).
GTK3_PLUGIN: Final = "libqgtk3.so"
RELEASE_REPORT: Final = "release-report.md"
#: Variables a self-test of an installed app never inherits: the allocator policy and its guard
#: (the frozen app must set the policy itself, 3.4), the test hooks, the app folder (the self-test
#: makes its own temporary one, 4.3) and anything that would steer the bundled interpreter.
SELFTEST_ENV_DROPS: Final = (
    "MallocLargeCache",
    "TINYH5_NO_REEXEC",
    "TINYH5_REEXECED",
    "PYINSTALLER_RESET_ENVIRONMENT",
    "TINYH5_APP_DIR",
    "TINYH5_SELFTEST_TMP",
    "TINYH5_TEST_QUIT_AFTER_MS",
    "TINYH5_TEST_EXPECT_FILES",
    "QT_PLUGIN_PATH",
    "PYTHONPATH",
    "PYTHONHOME",
)
_PLATFORM: Final = re.compile(r"[A-Za-z0-9_.-]+")
_MiB: Final = 1024 * 1024


# ---------------------------------------------------------------------------------------------
# report checks
# ---------------------------------------------------------------------------------------------
def required_plugins(
    qt_platform: str, target: str, environ: Mapping[str, str] | None = None
) -> tuple[str, ...]:
    """The Qt plugins a self-test of ``target`` on ``qt_platform`` must report as loaded: on
    Linux the :data:`NATIVE_PLUGINS` of a native platform, plus :data:`GTK3_PLUGIN` when the
    run's ``QT_QPA_PLATFORMTHEME`` (``environ``, default ``os.environ``) is ``gtk3`` (CI's GNOME
    run); nothing for ``offscreen`` and elsewhere (only Linux reports list loaded plugins)."""
    env = os.environ if environ is None else environ
    native = NATIVE_PLUGINS.get(qt_platform)
    if meta.target_os(target) != "linux" or native is None:
        return ()
    if env.get("QT_QPA_PLATFORMTHEME", "").strip() == "gtk3":
        return (*native, GTK3_PLUGIN)
    return tuple(native)


def _phase_problems(phases: object) -> list[str]:
    if not isinstance(phases, list) or not phases:
        return ["the report lists no phases"]
    by_name: dict[str, Mapping[str, object]] = {}
    for item in phases:
        if isinstance(item, Mapping) and isinstance(item.get("name"), str):
            by_name.setdefault(str(item["name"]), item)
    problems: list[str] = []
    for name in PHASES:
        phase = by_name.get(name)
        if phase is None:
            problems.append(f"phase {name} is missing")
        elif phase.get("ok") is not True:
            detail = str(phase.get("detail") or "no detail")
            problems.append(f"phase {name} failed: {detail}")
    return problems


def check_report(
    report: Mapping[str, object],
    *,
    target: str,
    expect_frozen: bool = True,
    qt_platform: str = "offscreen",
    plugins: Sequence[str] = (),
    version: str | None = None,
    expect_reexec: bool | None = None,
) -> list[str]:
    """What is wrong with one self-test report (contract 4.6.9); ``[]`` when it passes.

    Problems: ``schema`` not 1, ``ok`` not true, a phase missing or failed, ``frozen`` other
    than ``expect_frozen``, Qt modules in the worker, on macOS targets ``malloc_large_cache``
    other than ``"0"``, a version other than ``version`` (default ``pyproject.toml``'s),
    ``qt_platform`` other than the one asked for, ``external_env_ok`` not true, a name of
    ``plugins`` missing from ``qt_plugins_loaded``; also, when given, ``reexec`` other than
    ``expect_reexec``, a smoke ``error`` and a non-zero ``exit_code`` the smoke recorded."""
    expected_version = meta.project_version() if version is None else version
    problems: list[str] = []
    error = report.get("error")
    if error:
        problems.append(f"smoke: {error}")
    exit_code = report.get("exit_code", 0)
    if exit_code != 0:
        problems.append(f"the self-test exited with {exit_code}")
    schema = report.get("schema")
    if schema != REPORT_SCHEMA:
        problems.append(f"schema is {schema!r}, expected {REPORT_SCHEMA}")
    if report.get("ok") is not True:
        problems.append("the self-test did not pass (ok is not true)")
    problems += _phase_problems(report.get("phases"))
    frozen = report.get("frozen")
    if frozen is not expect_frozen:
        problems.append(f"frozen is {frozen!r}, expected {expect_frozen}")
    worker = report.get("worker")
    modules = worker.get("qt_modules") if isinstance(worker, Mapping) else None
    if not isinstance(modules, list):
        problems.append("the report has no list of the worker's Qt modules")
    elif modules:
        problems.append(f"the worker loaded Qt modules: {', '.join(map(str, modules))}")
    if meta.target_os(target) == "macos":
        cache = report.get("malloc_large_cache")
        if cache != "0":
            problems.append(f"malloc_large_cache is {cache!r}, expected '0'")
    if expect_reexec is not None and report.get("reexec") is not expect_reexec:
        problems.append(f"reexec is {report.get('reexec')!r}, expected {expect_reexec}")
    found_version = report.get("version")
    if found_version != expected_version:
        problems.append(f"version is {found_version!r}, expected {expected_version!r}")
    platform = report.get("qt_platform")
    if platform != qt_platform:
        problems.append(f"qt_platform is {platform!r}, expected {qt_platform!r}")
    if report.get("external_env_ok") is not True:
        problems.append(
            "external_env_ok is not true (a program the app starts would inherit "
            "the bundle's environment)"
        )
    loaded = report.get("qt_plugins_loaded")
    names = {str(name) for name in loaded} if isinstance(loaded, list) else set()
    problems += [f"the Qt plugin {name} was not loaded" for name in plugins if name not in names]
    return problems


# ---------------------------------------------------------------------------------------------
# helpers shared by the OS modules
# ---------------------------------------------------------------------------------------------
def selftest_environ(environ: Mapping[str, str], qt_platform: str) -> dict[str, str]:
    """The environment of an installed app's self-test: ``environ`` without
    :data:`SELFTEST_ENV_DROPS`, with ``QT_QPA_PLATFORM=<qt_platform>``. On Windows names are
    compared without case: the system ignores it, and ``os.environ`` lists every name in upper
    case (``MALLOCLARGECACHE``), so an exact match would keep ``MallocLargeCache``."""
    if os.name == "nt":
        drops = {name.upper() for name in SELFTEST_ENV_DROPS}
        env = {key: value for key, value in environ.items() if key.upper() not in drops}
    else:
        env = {key: value for key, value in environ.items() if key not in SELFTEST_ENV_DROPS}
    env["QT_QPA_PLATFORM"] = qt_platform
    return env


def report_label(index: int, platforms: Sequence[str], *, all_users: bool = False) -> str:
    """The label of the ``index``-th report an OS module's ``smoke`` returned (module
    docstring); :func:`ship.meta.report_name` turns it into the file name."""
    if index < len(platforms):
        base = platforms[index]
    elif index == len(platforms):
        base = "copy"
    else:
        base = f"extra{index - len(platforms)}"
    if all_users:
        return "allusers" if base == "offscreen" else f"allusers-{base}"
    return base


def write_json(path: Path, data: Mapping[str, object]) -> None:
    """Write ``data`` as indented JSON through ``<path>.tmp`` and ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    text = json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    temporary.write_bytes(text.encode("utf-8"))
    os.replace(temporary, path)


def _load(path: Path) -> dict[str, object] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError):
        return None
    return data if isinstance(data, dict) else None


# ---------------------------------------------------------------------------------------------
# the release report
# ---------------------------------------------------------------------------------------------
def _cell(value: object) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def _mb(value: object) -> str:
    return f"{value / 1_000_000:.1f} MB" if isinstance(value, int) else "-"


def _mib(value: object) -> str:
    return f"{value / _MiB:.1f} MiB" if isinstance(value, int) else "-"


def _ms(value: object) -> str:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return "-"
    return f"{value:,.0f}"


def _items(value: object) -> list[object]:
    """``value`` when it is a JSON list, else an empty list."""
    return list(value) if isinstance(value, list) else []


def _selftest_label(name: str, target: str) -> str | None:
    stem = f"selftest-{target}"
    if not (name.startswith(stem) and name.endswith(".json")):
        return None
    rest = name[len(stem) : -len(".json")]
    if rest == "":
        return "offscreen"
    return rest[1:] if rest.startswith("-") and len(rest) > 1 else None


def _phase_cells(report: Mapping[str, object]) -> list[str]:
    phases = report.get("phases")
    by_name: dict[str, Mapping[str, object]] = {}
    if isinstance(phases, list):
        for item in phases:
            if isinstance(item, Mapping) and isinstance(item.get("name"), str):
                by_name.setdefault(str(item["name"]), item)
    cells: list[str] = []
    for name in PHASES:
        phase = by_name.get(name)
        if phase is None:
            cells.append("-")
        elif phase.get("ok") is True:
            cells.append(_ms(phase.get("ms")))
        else:
            cells.append("failed")
    return cells


def summarize(reports: Path) -> str:
    """The release report (Markdown) from every ``bundle-*.json`` and ``selftest-*.json`` under
    ``reports`` (any depth: CI downloads each artifact into its own folder). Deterministic:
    targets in :data:`ship.meta.TARGETS` order, reports by relative path; a target without
    reports is listed as missing."""
    bundles: dict[str, list[tuple[str, dict[str, object]]]] = {t: [] for t in meta.TARGETS}
    selftests: dict[str, list[tuple[str, str, dict[str, object]]]] = {t: [] for t in meta.TARGETS}
    unreadable: list[str] = []
    for path in sorted(reports.rglob("*.json"), key=lambda p: p.relative_to(reports).as_posix()):
        rel = path.relative_to(reports).as_posix()
        for target in meta.TARGETS:
            label = _selftest_label(path.name, target)
            is_bundle = path.name == f"bundle-{target}.json"
            if not is_bundle and label is None:
                continue
            data = _load(path)
            if data is None:
                unreadable.append(rel)
            elif is_bundle:
                bundles[target].append((rel, data))
            else:
                selftests[target].append((rel, label or "offscreen", data))
    found: set[str] = set()
    for target in meta.TARGETS:
        datas = [data for _rel, data in bundles[target]]
        datas += [data for _rel, _label, data in selftests[target]]
        found.update(str(d["version"]) for d in datas if isinstance(d.get("version"), str))
    versions = sorted(found)
    present = [t for t in meta.TARGETS if bundles[t] or selftests[t]]
    release = ", ".join(versions) if versions else "unknown"
    if len(versions) > 1:
        release = f"reports disagree: {release}"
    lines = [
        "# TinyH5 release report",
        "",
        (
            f"Release {release}; reports for {len(present)} of {len(meta.TARGETS)} targets. "
            "Sizes come from each target's bundle report, times from its self-tests "
            "(milliseconds)."
        ),
        "",
        "## Installers and bundles",
        "",
        "| Target | Installer | Installer size | Bundle size | Files | Binaries | Bundle check |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for target in meta.TARGETS:
        if not bundles[target]:
            lines.append(f"| {target} | missing | | | | | |")
            continue
        for _rel, data in bundles[target]:
            floor = data.get("floor")
            binaries = floor.get("binaries") if isinstance(floor, Mapping) else None
            problems = data.get("problems")
            count = len(problems) if isinstance(problems, list) else 0
            check = "passed" if data.get("ok") is True else f"{count} problem(s)"
            lines.append(
                f"| {target} | {_cell(data.get('installer') or 'not built')} | "
                f"{_mb(data.get('installer_bytes'))} | {_mib(data.get('bundle_bytes'))} | "
                f"{_ms(data.get('files'))} | {_ms(binaries)} | {check} |"
            )
    lines += [
        "",
        "## Self-tests",
        "",
        "| Target | Report | Qt platform | Result | Total | " + " | ".join(PHASES) + " |",
        "|---|---|---|---|---:|" + "---:|" * len(PHASES),
    ]
    for target in meta.TARGETS:
        if not selftests[target]:
            lines.append(f"| {target} | missing | | | |" + " |" * len(PHASES))
            continue
        for rel, _label, data in selftests[target]:
            result = "passed" if data.get("ok") is True else "failed"
            lines.append(
                f"| {target} | {_cell(rel)} | {_cell(data.get('qt_platform', '-'))} | {result} | "
                f"{_ms(data.get('elapsed_ms'))} | " + " | ".join(_phase_cells(data)) + " |"
            )
    lines += ["", "## Details", ""]
    for target in meta.TARGETS:
        lines += [f"### {target}", ""]
        if not bundles[target] and not selftests[target]:
            lines += ["missing: no bundle or self-test report", ""]
            continue
        for rel, data in bundles[target]:
            components = data.get("components")
            listed = [
                f"{item[0]} {_mib(item[1])}"
                for item in (components if isinstance(components, list) else [])
                if isinstance(item, list) and len(item) == 2
            ]
            pruned = data.get("pruned")
            packages = data.get("system_packages")
            tools = data.get("tools")
            problems = data.get("problems")
            lines += [
                f"- Bundle report: {_cell(rel)}",
                f"- Largest components: {', '.join(listed) or 'none listed'}",
                f"- Pruned libraries: {', '.join(map(str, _items(pruned))) or 'none'}",
            ]
            if _items(packages):
                lines.append(f"- Build-system packages: {', '.join(map(str, _items(packages)))}")
            if isinstance(tools, Mapping):
                shown = ", ".join(f"{key} {tools[key]}" for key in sorted(tools))
                lines.append(f"- Tools: {shown or 'none recorded'}")
            for problem in _items(problems):
                lines.append(f"- Bundle problem: {_cell(problem)}")
        for rel, _label, data in selftests[target]:
            if data.get("ok") is True:
                continue
            failed = [
                f"{name} ({detail})"
                for name, detail in (
                    (str(p.get("name")), str(p.get("detail") or ""))
                    for p in _items(data.get("phases"))
                    if isinstance(p, Mapping) and p.get("ok") is not True
                )
            ]
            lines.append(
                f"- Self-test {_cell(rel)} failed: {_cell(', '.join(failed) or 'no phase')}"
            )
        lines.append("")
    if unreadable:
        lines += ["## Unreadable reports", "", *(f"- {_cell(rel)}" for rel in unreadable), ""]
    return "\n".join(lines).rstrip("\n") + "\n"


# ---------------------------------------------------------------------------------------------
# the command line
# ---------------------------------------------------------------------------------------------
def _platforms(text: str) -> list[str]:
    names = list(dict.fromkeys(part.strip() for part in text.split(",") if part.strip()))
    if not names or any(_PLATFORM.fullmatch(name) is None for name in names):
        raise argparse.ArgumentTypeError(f"not a comma list of Qt platform names: {text!r}")
    return names


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="smoke_release.py",
        description="Smoke-test a TinyH5 installer: install, mount or extract it, run the app's "
        "self-test and check the reports; or summarize the reports of a release.",
    )
    parser.add_argument("--target", choices=meta.TARGETS, help="the build target")
    parser.add_argument("--artifact", type=Path, metavar="PATH", help="the installer to test")
    parser.add_argument("--fixture", type=Path, metavar="FILE", help="the HDF5 file to open")
    parser.add_argument("--object", metavar="PATH", help="the object the self-test reads")
    parser.add_argument("--out", type=Path, metavar="DIR", help="where the reports go")
    parser.add_argument("--work", type=Path, metavar="DIR", help="scratch folder")
    parser.add_argument(
        "--qt-platform",
        type=_platforms,
        default=["offscreen"],
        metavar="LIST",
        help='comma list of Qt platforms, one self-test each (default "offscreen")',
    )
    parser.add_argument(
        "--all-users", action="store_true", help="(Windows) test the all-users install"
    )
    parser.add_argument(
        "--ldd", action="store_true", help="(Linux) check the extracted AppImage with ldd"
    )
    parser.add_argument(
        "--launchservices",
        action="store_true",
        help="(macOS) only open the fixture through LaunchServices and check the app's log",
    )
    parser.add_argument(
        "--summarize",
        type=Path,
        metavar="DIR",
        help=f"write {RELEASE_REPORT} from the reports under DIR into --out",
    )
    return parser


def _module(target: str) -> ModuleType:
    name = f"ship.{meta.target_os(target)}"
    try:
        return importlib.import_module(name)
    except ImportError as exc:
        raise meta.ShipError(f"{name} is not available: {exc}") from exc


def _smoke(
    args: argparse.Namespace, module: ModuleType
) -> tuple[list[dict[str, object]], list[str]]:
    smoke: Callable[..., list[dict[str, object]]] = module.smoke
    options: dict[str, object] = {"platforms": tuple(args.qt_platform), "all_users": args.all_users}
    problems: list[str] = []
    takes_ldd = "ldd" in inspect.signature(smoke).parameters
    if takes_ldd:
        options["ldd"] = args.ldd
    reports = smoke(
        args.target, args.artifact, args.fixture, args.object, args.out, args.work, **options
    )
    if args.ldd and not takes_ldd:
        problems += _ldd(args, module)
    return list(reports), problems


def _ldd(args: argparse.Namespace, module: ModuleType) -> list[str]:
    """``--ldd`` when the Linux smoke does not run it itself: ``ldd_check`` on the extracted
    AppImage (extracted here when the smoke left no ``squashfs-root`` in the work folder)."""
    root = Path(args.work) / "squashfs-root"
    if not root.is_dir():
        artifact = Path(args.artifact).absolute()
        # downloaded artifacts lose the executable bit [UA1]; an AppImage must be executable
        os.chmod(artifact, 0o755)  # noqa: S103
        done = subprocess.run(
            [str(artifact), "--appimage-extract"],
            cwd=args.work,
            env={**os.environ, "APPIMAGE_EXTRACT_AND_RUN": "1"},
            capture_output=True,
            check=False,
        )
        if done.returncode != 0 or not root.is_dir():
            return [f"--appimage-extract failed with {done.returncode}"]
    report = module.ldd_check(root)
    host_missing = list(getattr(report, "host_missing", []))
    problems = [f"ldd: {problem}" for problem in getattr(report, "problems", [])]
    write_json(
        Path(args.out) / f"ldd-{args.target}.json",
        {"problems": problems, "host_missing": sorted(map(str, host_missing))},
    )
    for name in sorted(map(str, host_missing)):
        print(f"ldd: {name} is not on this runner (the desktop provides it)")
    return problems


def _check_usage(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.summarize is not None:
        if args.out is None:
            parser.error("--summarize needs --out")
        return
    required = ["target", "artifact", "fixture", "out", "work"]
    if not args.launchservices:
        required.append("object")
    missing = [f"--{name}" for name in required if getattr(args, name) is None]
    if missing:
        parser.error(f"the following arguments are required: {', '.join(missing)}")
    system = meta.target_os(args.target)
    if args.all_users and system != "windows":
        parser.error("--all-users is for the Windows installer")
    if args.ldd and system != "linux":
        parser.error("--ldd is for the Linux AppImage")
    if args.launchservices and system != "macos":
        parser.error("--launchservices is for the macOS disk image")


def _launchservices(args: argparse.Namespace, module: ModuleType) -> int:
    path = Path(args.out) / f"launchservices-{args.target}.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        matched = module.launchservices_check(args.artifact, args.fixture, args.work)
    except meta.ShipError as exc:
        tail = [str(line) for line in getattr(exc, "log_tail", [])]
        text = "\n".join([f"failed: {exc}", *(["log tail:", *tail] if tail else [])])
        path.write_bytes((text + "\n").encode("utf-8"))
        print(f"smoke_release: LaunchServices launch failed: {exc}", file=sys.stderr)
        return 1
    path.write_bytes((f"passed\n{matched}\n").encode())
    print(f"smoke_release: the LaunchServices launch with {args.fixture} passed")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """``smoke_release.py`` (contract 4.7); 0 passed, 1 a problem, 2 usage."""
    meta.utf8_output()  # printed paths read back exactly, whatever the code page
    parser = _parser()
    args = parser.parse_args(argv)
    _check_usage(parser, args)
    if args.summarize is not None:
        if not args.summarize.is_dir():
            print(f"smoke_release: {args.summarize} is not a folder", file=sys.stderr)
            return 1
        out = Path(args.out) / RELEASE_REPORT
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(summarize(args.summarize).encode("utf-8"))
        print(f"smoke_release: wrote {out}")
        return 0
    for folder in (args.out, args.work):
        Path(folder).mkdir(parents=True, exist_ok=True)
    try:
        module = _module(args.target)
        if args.launchservices:
            return _launchservices(args, module)
        reports, problems = _smoke(args, module)
    except meta.ShipError as exc:
        print(f"smoke_release: {exc}", file=sys.stderr)
        return 1
    platforms = list(args.qt_platform)
    if len(reports) < len(platforms):
        problems.append(f"{len(reports)} report(s) for {len(platforms)} Qt platform(s)")
    system = meta.target_os(args.target)
    for index, report in enumerate(reports):
        label = report_label(index, platforms, all_users=args.all_users)
        name = meta.report_name("selftest", args.target, label)
        write_json(Path(args.out) / name, report)
        qt_platform = platforms[index] if index < len(platforms) else "offscreen"
        found = check_report(
            report,
            target=args.target,
            expect_frozen=True,
            qt_platform=qt_platform,
            plugins=required_plugins(qt_platform, args.target),
            expect_reexec=True if system == "macos" else None,
        )
        problems += [f"{name}: {problem}" for problem in found]
        state = "passed" if not found else f"{len(found)} problem(s)"
        print(f"smoke_release: {name} ({qt_platform}) {state}")
    for problem in problems:
        print(f"problem: {problem}")
    if problems:
        print(f"smoke_release: {args.target} has {len(problems)} problem(s)", file=sys.stderr)
        return 1
    print(f"smoke_release: {args.target} passed ({len(reports)} self-test(s))")
    return 0
