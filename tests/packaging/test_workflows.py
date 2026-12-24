"""``.github/workflows/release.yml`` and ``ci.yml`` (Milestone 6 contract 4.8-4.10, 5.6, 7 #2-#3,
rules 81, 82, 85 and 92; 8.1 W2-D's row).

Both workflows are parsed with ``ruby -ryaml -rjson`` (the tests skip with the reason when Ruby is
missing; YAML 1.1 reads the key ``on`` as ``true``). Checked:

* release.yml's triggers (``v*`` tags, ``workflow_dispatch`` with the ``sign`` input, pull requests
  ``opened``/``synchronize``/``reopened``/``labeled`` on the packaging paths), permissions,
  concurrency and environment, the ``release`` label gate on ``version`` (every other job needs
  it) and the ``checksums`` condition (rule 92);
* job ids, names, runners, needs, timeouts, shells and environments, and 4.9's step names in order;
* the pins of rule 85: every ``uses:`` by a 40-hex commit SHA with its tag comment, the container
  by digest, uv ``0.8.17``;
* every call of a ``scripts/*.py`` tool: its flags are in :data:`CLI_FLAGS` (the literal table of
  4.7) and, when the script exists, in its ``--help`` (that half skips for W2-B's scripts until
  they exist, rule 91); ``build_release.py`` and ``make_fixtures.py`` (and ``smoke_release.py`` in
  build jobs) run through ``uv run --no-sync python``, ``smoke_release.py`` elsewhere under
  ``python3``; the values (targets, artifact paths of 4.8, fixture, object, Qt platforms);
* secrets (rules 81-82): never inside a ``run:`` body, only in the ``env:`` of the steps that use
  them and empty there unless the run signs; each ``HAS_*`` flag holds the signing-run expression
  and its group's first secret; every signing step is guarded by its flag and has a skip-notice
  twin with the exact texts of 5.6; the tag-only notarization check; no password on a command
  line (the macOS passwords go to ``security -i`` on stdin, the Windows certificate is selected by
  thumbprint);
* the artifact names of 4.8, the retention expression and ``compression-level: 0``;
* :func:`evaluate`, a small interpreter of GitHub's expression language, checks what the
  expressions *do* per event (label gate, concurrency group, signing run, ``HAS_*`` flags, which
  signing steps run, retention, ci.yml's Intel leg and ``memory`` job), and the run bodies are run
  or syntax-checked where that is safe: ``bash -n`` on every bash body, the PowerShell parser where
  ``pwsh`` exists, and the version, tag, notice, build-branch and checksum scripts with fake inputs;
* ci.yml: ``tests/packaging`` in the first test step, ``ubuntu-24.04`` runners, the Intel leg and
  the ``memory`` job off pull requests.

Deliberate extension of 4.9 (reported): a ``labeled`` event for a label other than ``release`` runs
in a concurrency group of its own and skips ``version``, so labelling a pull request for another
reason neither cancels nor restarts a running release build.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform as host_platform
import re
import shlex
import shutil
import subprocess
import sys
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, cast

import pytest
from ship import meta

REPO: Final = Path(__file__).resolve().parents[2]
WORKFLOWS: Final = REPO / ".github" / "workflows"
RELEASE_YML: Final = WORKFLOWS / "release.yml"
CI_YML: Final = WORKFLOWS / "ci.yml"
SCRIPTS: Final = REPO / "scripts"

ON_WINDOWS: Final = sys.platform == "win32"

# --------------------------------------------------------------------------------------------
# The contract's literal values (4.7-4.10, 5.6)
# --------------------------------------------------------------------------------------------

PR_TYPES: Final = ["opened", "synchronize", "reopened", "labeled"]
PR_PATHS: Final = [
    "packaging/**",
    "scripts/ship/**",
    "scripts/build_release.py",
    "scripts/smoke_release.py",
    "scripts/check_bundle.py",
    "scripts/make_app_icon.py",
    "tinyh5/__main__.py",
    "tinyh5/app.py",
    "tinyh5/selftest.py",
    "tinyh5/services/runtime.py",
    ".github/workflows/release.yml",
    "pyproject.toml",
    "uv.lock",
]
SIGN_INPUT: Final = {
    "description": "Sign and notarize with the repository's secrets",
    "type": "boolean",
    "default": False,
}
#: ``<signing run>`` of 4.10, written inline in every ``HAS_*`` flag.
SIGNING_RUN_EXPR: Final = (
    "(startsWith(github.ref, 'refs/tags/v') || "
    "(github.event_name == 'workflow_dispatch' && inputs.sign))"
)
LABEL_GATE: Final = (
    "github.event_name != 'pull_request' || "
    "contains(github.event.pull_request.labels.*.name, 'release')"
)
CHECKSUMS_IF: Final = "${{ !cancelled() && needs.version.result == 'success' }}"
RETENTION: Final = "${{ startsWith(github.ref, 'refs/tags/') && 30 || 3 }}"
UV_VERSION: Final = "0.8.17"
#: Rule 85 / [GA5]: action -> (commit SHA, tag).
PINS: Final = {
    "actions/checkout": ("3d3c42e5aac5ba805825da76410c181273ba90b1", "v7.0.1"),
    "actions/upload-artifact": ("cf430e030ddbb5b0abf93d22962f4752f3646cd9", "v7.0.2"),
    "actions/download-artifact": ("9000827ccba6bdab643e8b6fd33ac0654aef8333", "v8.0.2"),
    "astral-sh/setup-uv": ("1c37ad07a6a961277cf70c0d37d6f313000f5884", "v10.3.0"),
}
CONTAINER: Final = (
    "quay.io/pypa/manylinux_2_28_x86_64"
    "@sha256:138aa47510791068def4919c447e639cbcf5b40ccd70950015782bfda3f0503f"
)
CONTAINER_TAG: Final = "2026.11.27-1"

#: Job id -> (name, runs-on, needs).
JOBS: Final[dict[str, tuple[str, str, tuple[str, ...]]]] = {
    "version": ("version", "ubuntu-24.04", ()),
    "macos": ("macos (${{ matrix.arch }})", "${{ matrix.runner }}", ("version",)),
    "windows": ("windows (x64)", "windows-2025", ("version",)),
    "linux": ("linux (x86_64, manylinux_2_28)", "ubuntu-24.04", ("version",)),
    "linux-smoke": ("linux smoke (ubuntu-24.04)", "ubuntu-24.04", ("linux", "version")),
    "checksums": (
        "checksums",
        "ubuntu-24.04",
        ("version", "macos", "windows", "linux", "linux-smoke"),
    ),
}
BUILD_JOBS: Final = ("macos", "windows", "linux")
#: The macOS matrix: arch -> (runner, uv's --python-platform).
MACOS_LEGS: Final = {
    "arm64": ("macos-15", "aarch64-apple-darwin"),
    "x86_64": ("macos-15-intel", "x86_64-apple-darwin"),
}
#: Job id -> its TARGET for each leg.
JOB_TARGETS: Final = {
    "macos": ("macos-arm64", "macos-x86_64"),
    "windows": ("windows-x64",),
    "linux": ("linux-x86_64",),
    "linux-smoke": ("linux-x86_64",),
}

STEPS: Final[dict[str, tuple[str, ...]]] = {
    "version": ("Check out", "Read the version", "Check the tag"),
    "macos": (
        "Check out",
        "Set up uv",
        "Install Python",
        "Sync the build environment",
        "Generate the zoo fixture",
        "Check the signing configuration",
        "Import the signing certificate",
        "Note that signing is skipped",
        "Write the notarization key",
        "Build the app and the disk image",
        "Smoke-test the disk image",
        "Smoke-test the disk image (cocoa)",
        "Check the LaunchServices launch",
        "Upload the installer",
        "Remove the keychain and keys",
    ),
    "windows": (
        "Check out",
        "Set up uv",
        "Install Python",
        "Sync the build environment",
        "Generate the zoo fixture",
        "Check Inno Setup",
        "Import the signing certificate",
        "Note that signing is skipped",
        "Build the app and the installer",
        "Smoke-test the installer (install, self-test, uninstall)",
        "Smoke-test the all-users install",
        "Upload the installer",
        "Remove the certificate",
    ),
    "linux": (
        "Install build packages",
        "Check out",
        "Set up uv",
        "Install Python",
        "Sync the build environment",
        "Generate the zoo fixture",
        "Build the app and the AppImage",
        "Smoke-test the AppImage (container, glibc 2.28)",
        "Upload the installer",
    ),
    "linux-smoke": (
        "Check out",
        "Install runtime libraries",
        "Set up uv",
        "Install Python",
        "Sync the runtime environment",
        "Generate the zoo fixture",
        "Download the AppImage",
        "Smoke-test the AppImage (ubuntu-24.04)",
        "Smoke-test the AppImage (xcb, GNOME theme)",
        "Upload the report",
    ),
    "checksums": (
        "Check out",
        "Download the installers",
        "Write SHA256SUMS.txt",
        "Summarize",
        "Upload the checksums",
    ),
}

#: The secrets of 4.10, in its order.
SECRETS: Final = (
    "MACOS_CERTIFICATE_P12_BASE64",
    "MACOS_CERTIFICATE_PASSWORD",
    "MACOS_SIGNING_IDENTITY",
    "MACOS_NOTARY_KEY_P8_BASE64",
    "MACOS_NOTARY_KEY_ID",
    "MACOS_NOTARY_ISSUER_ID",
    "WINDOWS_CERTIFICATE_PFX_BASE64",
    "WINDOWS_CERTIFICATE_PASSWORD",
    "WINDOWS_TIMESTAMP_URL",
)
#: Each group flag of 4.10 and the group's first secret.
HAS_FLAGS: Final = {
    "HAS_MACOS_SIGNING": "MACOS_CERTIFICATE_P12_BASE64",
    "HAS_MACOS_NOTARY": "MACOS_NOTARY_KEY_P8_BASE64",
    "HAS_WINDOWS_SIGNING": "WINDOWS_CERTIFICATE_PFX_BASE64",
}
#: Which job holds which flags.
JOB_FLAGS: Final = {
    "macos": ("HAS_MACOS_SIGNING", "HAS_MACOS_NOTARY"),
    "windows": ("HAS_WINDOWS_SIGNING",),
    "checksums": ("HAS_MACOS_SIGNING", "HAS_MACOS_NOTARY", "HAS_WINDOWS_SIGNING"),
}
#: (job, step) -> the secrets its ``env:`` may hand over as values (rule 81).
SECRET_STEPS: Final[dict[tuple[str, str], frozenset[str]]] = {
    ("macos", "Import the signing certificate"): frozenset(
        {"MACOS_CERTIFICATE_P12_BASE64", "MACOS_CERTIFICATE_PASSWORD", "MACOS_SIGNING_IDENTITY"}
    ),
    ("macos", "Write the notarization key"): frozenset({"MACOS_NOTARY_KEY_P8_BASE64"}),
    ("macos", "Build the app and the disk image"): frozenset(
        {"MACOS_SIGNING_IDENTITY", "MACOS_NOTARY_KEY_ID", "MACOS_NOTARY_ISSUER_ID"}
    ),
    ("windows", "Import the signing certificate"): frozenset(
        {"WINDOWS_CERTIFICATE_PFX_BASE64", "WINDOWS_CERTIFICATE_PASSWORD"}
    ),
    ("windows", "Build the app and the installer"): frozenset({"WINDOWS_TIMESTAMP_URL"}),
}

#: 5.6, exact.
NOTICE_MACOS_UNSET: Final = (
    "macOS signing skipped: the secret MACOS_CERTIFICATE_P12_BASE64 is not set; "
    "the app is signed ad hoc."
)
NOTICE_NOTARY_UNSET: Final = (
    "macOS notarization skipped: the secret MACOS_NOTARY_KEY_P8_BASE64 is not set."
)
NOTICE_WINDOWS_UNSET: Final = (
    "Windows signing skipped: the secret WINDOWS_CERTIFICATE_PFX_BASE64 is not set; "
    "the installer is unsigned."
)
NOTICE_MACOS_NOT_SIGNING: Final = (
    "macOS signing skipped: this run does not sign (only version tags and manual runs with "
    "sign=true do); the app is signed ad hoc."
)
NOTICE_WINDOWS_NOT_SIGNING: Final = (
    "Windows signing skipped: this run does not sign (only version tags and manual runs with "
    "sign=true do); the installer is unsigned."
)
NOTARY_ERROR: Final = (
    "A signed macOS release must be notarized: set MACOS_NOTARY_KEY_P8_BASE64, "
    "MACOS_NOTARY_KEY_ID and MACOS_NOTARY_ISSUER_ID, or remove the signing secrets."
)

#: 4.7's command lines, literally (rule 91: no import of the scripts). ``make_fixtures.py`` is not
#: a 4.7 tool: its row is the existing CLI of ``scripts/fixturegen/cli.py``.
CLI_FLAGS: Final[dict[str, frozenset[str]]] = {
    "make_app_icon.py": frozenset({"--check", "--exact", "--svg"}),
    "build_release.py": frozenset(
        {
            "--target",
            "--work",
            "--out",
            "--sign-identity",
            "--entitlements",
            "--notarize",
            "--sign-sha1",
            "--skip-installer",
            "--dry-run",
        }
    ),
    "smoke_release.py": frozenset(
        {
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
        }
    ),
    "check_bundle.py": frozenset({"--target", "--installer", "--json"}),
    "make_screenshots.py": frozenset({"--fixtures", "--out", "--only", "--native"}),
    "measure_m6.py": frozenset(
        {
            "--only",
            "--bundle",
            "--artifact",
            "--ci-reports",
            "--runs",
            "--results",
            "--reuse",
            "--render-only",
            "--no-write",
            "--doc",
        }
    ),
    "make_fixtures.py": frozenset(
        {
            "--out",
            "--profile",
            "--ci",
            "--rows",
            "--children",
            "--depth",
            "--only",
            "--force",
            "--seed",
            "--quiet",
        }
    ),
}
#: Flags that take a value.
VALUE_FLAGS: Final = frozenset(
    {
        "--target",
        "--work",
        "--out",
        "--sign-identity",
        "--entitlements",
        "--sign-sha1",
        "--artifact",
        "--fixture",
        "--object",
        "--qt-platform",
        "--summarize",
        "--installer",
        "--json",
        "--svg",
        "--fixtures",
        "--only",
        "--bundle",
        "--ci-reports",
        "--runs",
        "--results",
        "--doc",
        "--profile",
        "--rows",
        "--children",
        "--depth",
        "--seed",
    }
)
#: The scripts release.yml calls.
RELEASE_SCRIPTS: Final = ("build_release.py", "make_fixtures.py", "smoke_release.py")
UV_RUN: Final = ("uv", "run", "--no-sync", "python")
SMOKE_REQUIRED: Final = frozenset(
    {"--target", "--artifact", "--fixture", "--object", "--out", "--work"}
)
FIXTURE: Final = "$RUNNER_TEMP/fixtures/zoo.h5"
OBJECT: Final = "/filters/zstd"

#: (job, step) -> the Qt platform list of a smoke call (4.9).
SMOKE_PLATFORMS: Final = {
    ("macos", "Smoke-test the disk image"): "offscreen",
    ("macos", "Smoke-test the disk image (cocoa)"): "cocoa",
    ("windows", "Smoke-test the installer (install, self-test, uninstall)"): "offscreen,windows",
    ("windows", "Smoke-test the all-users install"): "offscreen",
    ("linux", "Smoke-test the AppImage (container, glibc 2.28)"): "offscreen",
    ("linux-smoke", "Smoke-test the AppImage (ubuntu-24.04)"): "offscreen",
    ("linux-smoke", "Smoke-test the AppImage (xcb, GNOME theme)"): "xcb",
}

#: 4.9 `Install build packages` (after `epel-release`); deliberately no gtk3 [PI6].
DNF_PACKAGES: Final = frozenset(
    (
        "git",
        "glib2",
        "libX11",
        "libxcb",
        "xcb-util-cursor",
        "xcb-util-image",
        "xcb-util-keysyms",
        "xcb-util-renderutil",
        "xcb-util-wm",
        "libxkbcommon",
        "libxkbcommon-x11",
        "fontconfig",
        "freetype",
        "dbus-libs",
        "mesa-libGL",
        "mesa-libEGL",
        "libglvnd-glx",
        "libglvnd-egl",
        "libwayland-client",
        "libwayland-cursor",
        "libwayland-egl",
        "dejavu-sans-fonts",
        "file",
    )
)
#: 4.9 `Install runtime libraries`; deliberately no libxcb-cursor0 (the AppImage bundles it).
APT_PACKAGES: Final = frozenset(
    (
        "libegl1",
        "libgl1",
        "libopengl0",
        "libxkbcommon0",
        "libxkbcommon-x11-0",
        "libfontconfig1",
        "libfreetype6",
        "libharfbuzz0b",
        "libx11-6",
        "libx11-xcb1",
        "libdbus-1-3",
        "libglib2.0-0t64",
        "libgtk-3-0t64",
        "xvfb",
        "xauth",
        "fonts-dejavu-core",
    )
)

# --------------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------------

_RUBY_LOADER: Final = (
    'print JSON.generate(YAML.safe_load(File.read(ARGV[0], encoding: "UTF-8")), ascii_only: true)'
)


def load_workflow(path: Path) -> dict[str, Any]:
    """The workflow as Ruby's YAML parser (Psych) reads it, through JSON."""
    ruby = shutil.which("ruby")
    if ruby is None:
        pytest.skip("Ruby is not installed: the workflows are parsed with ruby -ryaml (8.1)")
    result = subprocess.run(
        [ruby, "-ryaml", "-rjson", "-e", _RUBY_LOADER, str(path)],
        capture_output=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr.decode("utf-8", "replace")
    data = json.loads(result.stdout.decode("ascii"))
    assert isinstance(data, dict)
    return cast(dict[str, Any], data)


@pytest.fixture(scope="module")
def release() -> dict[str, Any]:
    return load_workflow(RELEASE_YML)


@pytest.fixture(scope="module")
def ci() -> dict[str, Any]:
    return load_workflow(CI_YML)


def triggers(workflow: Mapping[str, Any]) -> dict[str, Any]:
    """The ``on:`` mapping (YAML 1.1 turns the key into ``true``, JSON into ``"true"``)."""
    value = workflow.get("on", workflow.get("true"))
    assert isinstance(value, dict)
    return cast(dict[str, Any], value)


def job(workflow: Mapping[str, Any], job_id: str) -> dict[str, Any]:
    return cast(dict[str, Any], workflow["jobs"][job_id])


def step(workflow: Mapping[str, Any], job_id: str, name: str) -> dict[str, Any]:
    matches = [s for s in job(workflow, job_id)["steps"] if s.get("name") == name]
    assert len(matches) == 1, f"{job_id}: {len(matches)} steps named {name!r}"
    return cast(dict[str, Any], matches[0])


def all_steps(workflow: Mapping[str, Any]) -> Iterator[tuple[str, dict[str, Any]]]:
    for job_id, body in workflow["jobs"].items():
        for item in body.get("steps", []):
            yield job_id, item


def step_shell(workflow: Mapping[str, Any], job_id: str, item: Mapping[str, Any]) -> str:
    shell = item.get("shell") or job(workflow, job_id).get("defaults", {}).get("run", {}).get(
        "shell"
    )
    return str(shell or "bash")


# --------------------------------------------------------------------------------------------
# GitHub's expression language (the parts the workflows use)
# --------------------------------------------------------------------------------------------

_EXPRESSION_TOKEN: Final = re.compile(
    r"\s*(?:(?P<string>'(?:[^']|'')*')"
    r"|(?P<number>\d+(?:\.\d+)?)"
    r"|(?P<operator>&&|\|\||==|!=|<=|>=|[<>!(),])"
    r"|(?P<name>[A-Za-z_][A-Za-z0-9_-]*(?:\.(?:[A-Za-z_][A-Za-z0-9_-]*|\*))*))"
)
_TEMPLATE: Final = re.compile(r"\$\{\{(.*?)\}\}", re.DOTALL)
_LITERALS: Final[dict[str, Any]] = {"true": True, "false": False, "null": None}


def _truthy(value: Any) -> bool:
    if value is None or value is False:
        return False
    if isinstance(value, bool):
        return True
    if isinstance(value, int | float):
        return value != 0 and not math.isnan(value)
    if isinstance(value, str):
        return value != ""
    return True


def _text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    if isinstance(value, dict | list):
        return json.dumps(value)
    return str(value)


def _number(value: Any) -> float:
    if value is None:
        return 0.0
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if isinstance(value, int | float):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.strip()) if value.strip() else 0.0
        except ValueError:
            return math.nan
    return math.nan


def _equal(left: Any, right: Any) -> bool:
    """GitHub's ``==``: strings ignore case; different types compare as numbers."""
    if isinstance(left, str) and isinstance(right, str):
        return left.casefold() == right.casefold()
    if type(left) is type(right):
        return bool(left == right)
    a, b = _number(left), _number(right)
    return not (math.isnan(a) or math.isnan(b)) and a == b


def _resolve(value: Any, segments: Sequence[str]) -> Any:
    for index, segment in enumerate(segments):
        if segment == "*":
            if isinstance(value, list):
                items = list(value)
            elif isinstance(value, dict):
                items = list(value.values())
            else:
                items = []
            return [_resolve(item, segments[index + 1 :]) for item in items]
        value = value.get(segment) if isinstance(value, dict) else None
    return value


def _format(pattern: str, args: Sequence[Any]) -> str:
    def replace(match: re.Match[str]) -> str:
        if match.group(0) in {"{{", "}}"}:
            return match.group(0)[0]
        return _text(args[int(match.group(1))])

    return re.sub(r"\{\{|\}\}|\{(\d+)\}", replace, pattern)


class _Expression:
    """A recursive-descent reader: ``||``, ``&&``, ``==``/``!=``, ``!``, literals, property
    paths with ``*`` filters and the functions the workflows call."""

    def __init__(self, expression: str, context: Mapping[str, Any]) -> None:
        self._source = expression
        self._context = context
        self._tokens: list[tuple[str, str]] = []
        text = expression.rstrip()
        position = 0
        while position < len(text):
            match = _EXPRESSION_TOKEN.match(text, position)
            if match is None or match.lastgroup is None:
                raise ValueError(f"cannot read {text[position:]!r} in {expression!r}")
            self._tokens.append((match.lastgroup, match.group(match.lastgroup)))
            position = match.end()
        self._index = 0

    def value(self) -> Any:
        result = self._or()
        if self._index != len(self._tokens):
            raise ValueError(f"unexpected {self._tokens[self._index][1]!r} in {self._source!r}")
        return result

    def _peek(self) -> str | None:
        if self._index >= len(self._tokens):
            return None
        kind, text = self._tokens[self._index]
        return text if kind == "operator" else None

    def _take(self) -> tuple[str, str]:
        if self._index >= len(self._tokens):
            raise ValueError(f"unexpected end of {self._source!r}")
        token = self._tokens[self._index]
        self._index += 1
        return token

    def _expect(self, operator: str) -> None:
        if self._peek() != operator:
            raise ValueError(f"expected {operator!r} in {self._source!r}")
        self._index += 1

    def _or(self) -> Any:
        result = self._and()
        while self._peek() == "||":
            self._index += 1
            right = self._and()
            result = result if _truthy(result) else right
        return result

    def _and(self) -> Any:
        result = self._comparison()
        while self._peek() == "&&":
            self._index += 1
            right = self._comparison()
            result = right if _truthy(result) else result
        return result

    def _comparison(self) -> Any:
        result = self._unary()
        while self._peek() in {"==", "!="}:
            operator = self._take()[1]
            right = self._unary()
            result = _equal(result, right) == (operator == "==")
        return result

    def _unary(self) -> Any:
        if self._peek() == "!":
            self._index += 1
            return not _truthy(self._unary())
        return self._primary()

    def _primary(self) -> Any:
        kind, text = self._take()
        if kind == "string":
            return text[1:-1].replace("''", "'")
        if kind == "number":
            return float(text) if "." in text else int(text)
        if kind == "operator":
            if text != "(":
                raise ValueError(f"unexpected {text!r} in {self._source!r}")
            result = self._or()
            self._expect(")")
            return result
        if self._peek() == "(":
            self._index += 1
            args: list[Any] = []
            if self._peek() != ")":
                args.append(self._or())
                while self._peek() == ",":
                    self._index += 1
                    args.append(self._or())
            self._expect(")")
            return self._call(text, args)
        if text in _LITERALS:
            return _LITERALS[text]
        return _resolve(self._context, text.split("."))

    def _call(self, name: str, args: list[Any]) -> Any:
        lowered = name.lower()
        if lowered == "contains":
            haystack, needle = args
            if isinstance(haystack, list):
                return any(_equal(item, needle) for item in haystack)
            return _text(needle).casefold() in _text(haystack).casefold()
        if lowered == "startswith":
            return _text(args[0]).casefold().startswith(_text(args[1]).casefold())
        if lowered == "format":
            return _format(_text(args[0]), args[1:])
        if lowered == "fromjson":
            return json.loads(_text(args[0]))
        functions: Mapping[str, Callable[..., Any]] = self._context.get("functions", {})
        if lowered in functions:
            return functions[lowered](*args)
        raise ValueError(f"unknown function {name!r} in {self._source!r}")


def evaluate(expression: str, context: Mapping[str, Any]) -> Any:
    """The value of one expression (without ``${{ }}``)."""
    return _Expression(expression, context).value()


def render(template: Any, context: Mapping[str, Any]) -> Any:
    """A YAML value with ``${{ }}`` parts: the value itself when it is one expression, else the
    text with each part replaced."""
    if not isinstance(template, str):
        return template
    stripped = template.strip()
    if stripped.count("${{") == 1:
        whole = _TEMPLATE.fullmatch(stripped)
        if whole is not None:
            return evaluate(whole.group(1), context)
    return _TEMPLATE.sub(lambda match: _text(evaluate(match.group(1), context)), template)


def condition(value: Any, context: Mapping[str, Any]) -> bool:
    """An ``if:`` (with or without ``${{ }}``); a missing one is true here."""
    if value is None:
        return True
    if isinstance(value, bool):
        return value
    stripped = str(value).strip()
    if stripped.startswith("${{") and stripped.endswith("}}") and stripped.count("${{") == 1:
        stripped = stripped[3:-2]
    return _truthy(evaluate(stripped, context))


@dataclass(frozen=True, slots=True)
class Event:
    """One way the workflow can start."""

    label: str
    name: str
    ref: str
    sign: bool | None = None
    action: str | None = None
    added_label: str | None = None
    labels: tuple[str, ...] = ()


TAG: Final = Event("a v0.1.0 tag", "push", "refs/tags/v0.1.0")
DISPATCH: Final = Event("a manual run", "workflow_dispatch", "refs/heads/main", sign=False)
DISPATCH_SIGN: Final = Event(
    "a manual run with sign=true", "workflow_dispatch", "refs/heads/main", sign=True
)
PR_LABELLED: Final = Event(
    "a push to a pull request labelled release",
    "pull_request",
    "refs/pull/7/merge",
    action="synchronize",
    labels=("release",),
)
PR_UNLABELLED: Final = Event(
    "a pull request without the label", "pull_request", "refs/pull/7/merge", action="opened"
)
PR_ADD_RELEASE: Final = Event(
    "adding the release label",
    "pull_request",
    "refs/pull/7/merge",
    action="labeled",
    added_label="release",
    labels=("release",),
)
PR_ADD_OTHER: Final = Event(
    "adding another label to a release pull request",
    "pull_request",
    "refs/pull/7/merge",
    action="labeled",
    added_label="documentation",
    labels=("release", "documentation"),
)
PR_ADD_OTHER_ONLY: Final = Event(
    "adding another label",
    "pull_request",
    "refs/pull/7/merge",
    action="labeled",
    added_label="documentation",
    labels=("documentation",),
)
PUSH_MAIN: Final = Event("a push to main", "push", "refs/heads/main")
RUN_ID: Final = "4242"


def secret_marker(name: str) -> str:
    """The value a test gives a set secret, easy to find in rendered text."""
    return f"<secret:{name}>"


@dataclass(frozen=True, slots=True)
class Context:
    """Builds the expression contexts of one event."""

    event: Event
    secrets: Collection[str] = ()

    def base(self) -> dict[str, Any]:
        payload: dict[str, Any] = {}
        if self.event.action is not None:
            payload["action"] = self.event.action
        if self.event.added_label is not None:
            payload["label"] = {"name": self.event.added_label}
        if self.event.name == "pull_request":
            payload["pull_request"] = {"labels": [{"name": n} for n in self.event.labels]}
        name = self.event.ref.removeprefix("refs/tags/").removeprefix("refs/heads/")
        return {
            "github": {
                "event_name": self.event.name,
                "ref": self.event.ref,
                "ref_name": name,
                "event": payload,
                "run_id": RUN_ID,
            },
            "inputs": {} if self.event.sign is None else {"sign": self.event.sign},
            "secrets": {s: (secret_marker(s) if s in self.secrets else "") for s in SECRETS},
            "needs": {"version": {"outputs": {"version": "0.1.0"}, "result": "success"}},
            "runner": {"temp": "/runner/temp"},
            "steps": {"build": {"outcome": "success"}, "download": {"outcome": "success"}},
            "functions": {
                "always": lambda: True,
                "success": lambda: True,
                "failure": lambda: False,
                "cancelled": lambda: False,
                "hashfiles": lambda *_patterns: "0" * 64,
            },
        }

    def job(
        self, workflow: Mapping[str, Any], job_id: str, matrix: Mapping[str, Any] | None = None
    ) -> dict[str, Any]:
        """The context of a job's steps: workflow env, then job env, rendered as strings."""
        context = self.base()
        context["matrix"] = dict(matrix or {})
        env: dict[str, str] = {}
        for name, value in (workflow.get("env") or {}).items():
            env[name] = _text(render(value, context))
        for name, value in (job(workflow, job_id).get("env") or {}).items():
            env[name] = _text(render(value, context))
        context["env"] = env
        return context


def runs(item: Mapping[str, Any], context: Mapping[str, Any]) -> bool:
    return condition(item.get("if"), context)


def macos_leg(arch: str) -> dict[str, str]:
    runner, platform = MACOS_LEGS[arch]
    return {"arch": arch, "runner": runner, "python-platform": platform}


def test_the_evaluator_follows_githubs_rules() -> None:
    context = {"a": {"b": [{"n": "X"}, {"n": "y"}]}, "e": "", "t": "true"}
    assert evaluate("contains(a.b.*.n, 'x')", context) is True
    assert evaluate("'' || 3", context) == 3
    assert evaluate("e && 'never' || 'fallback'", context) == "fallback"
    assert evaluate("t == 'TRUE'", context) is True
    assert evaluate("missing != 'labeled'", context) is True
    assert evaluate("!(1 == 1)", context) is False
    assert evaluate("format('-{0}{{x}}', 12)", context) == "-12{x}"
    assert render("a-${{ t }}${{ e }}", context) == "a-true"
    assert render("${{ fromJSON('[1]') }}", context) == [1]
    with pytest.raises(ValueError, match="unknown function"):
        evaluate("nope()", context)


# --------------------------------------------------------------------------------------------
# Script calls in run bodies
# --------------------------------------------------------------------------------------------

_OPERATORS: Final = frozenset({";", "&&", "||", "|", "&", "(", ")", ">", ">>", "<", ";;", "|&"})
_SCRIPT: Final = re.compile(r"(?:.*/)?scripts/([A-Za-z0-9_]+\.py)")


@dataclass(frozen=True, slots=True)
class ScriptCall:
    job: str
    step: str
    script: str
    launcher: tuple[str, ...]
    args: tuple[str, ...]

    @property
    def flags(self) -> tuple[str, ...]:
        return tuple(arg.split("=", 1)[0] for arg in self.args if arg.startswith("--"))

    def value(self, flag: str) -> str | None:
        for index, arg in enumerate(self.args):
            if arg == flag:
                return self.args[index + 1] if index + 1 < len(self.args) else None
            if arg.startswith(flag + "="):
                return arg.split("=", 1)[1]
        return None


def shell_words(line: str) -> list[str]:
    lexer = shlex.shlex(line, posix=True, punctuation_chars=True)
    lexer.whitespace_split = True
    lexer.commenters = ""
    return list(lexer)


def logical_lines(body: str) -> list[str]:
    return body.replace("\\\n", " ").splitlines()


def script_calls(workflow: Mapping[str, Any]) -> list[ScriptCall]:
    calls: list[ScriptCall] = []
    for job_id, item in all_steps(workflow):
        body = item.get("run")
        if not isinstance(body, str) or "scripts/" not in body:
            continue
        for line in logical_lines(body):
            if "scripts/" not in line:
                continue
            words = shell_words(line)
            for index, word in enumerate(words):
                match = _SCRIPT.fullmatch(word)
                if match is None:
                    continue
                start = index
                while start > 0 and words[start - 1] not in _OPERATORS:
                    start -= 1
                end = index + 1
                while end < len(words) and words[end] not in _OPERATORS:
                    end += 1
                calls.append(
                    ScriptCall(
                        job_id,
                        str(item["name"]),
                        match.group(1),
                        tuple(words[start:index]),
                        tuple(words[index + 1 : end]),
                    )
                )
    return calls


@pytest.fixture(scope="module")
def calls(release: dict[str, Any]) -> list[ScriptCall]:
    found = script_calls(release)
    assert found, "release.yml calls no script"
    return found


# --------------------------------------------------------------------------------------------
# release.yml: triggers, gate, jobs, steps
# --------------------------------------------------------------------------------------------


def test_release_triggers(release: dict[str, Any]) -> None:
    on = triggers(release)
    assert set(on) == {"push", "workflow_dispatch", "pull_request"}
    assert on["push"] == {"tags": ["v*"]}
    assert on["workflow_dispatch"] == {"inputs": {"sign": SIGN_INPUT}}
    assert on["pull_request"]["types"] == PR_TYPES
    assert on["pull_request"]["paths"] == PR_PATHS
    assert set(on["pull_request"]) == {"types", "paths"}


def test_release_permissions_concurrency_and_environment(release: dict[str, Any]) -> None:
    assert release["name"] == "Release"
    assert release["permissions"] == {"contents": "read"}
    concurrency = release["concurrency"]
    assert concurrency["group"].startswith("release-${{ github.ref }}")
    assert concurrency["cancel-in-progress"] == "${{ github.event_name == 'pull_request' }}"
    assert release["env"] == {
        "PYTHONUTF8": "1",
        "PYTHONFAULTHANDLER": "1",
        "UV_NO_PROGRESS": "1",
        "SIGNING_RUN": "${{ " + SIGNING_RUN_EXPR[1:-1] + " }}",
    }


@dataclass(frozen=True, slots=True)
class Start:
    """What one event starts: the build, its concurrency group, cancelling, signing."""

    builds: bool
    group: str
    cancels: bool
    signing: bool


@pytest.mark.parametrize(
    ("event", "expected"),
    [
        (TAG, Start(True, "release-refs/tags/v0.1.0", False, True)),
        (DISPATCH, Start(True, "release-refs/heads/main", False, False)),
        (DISPATCH_SIGN, Start(True, "release-refs/heads/main", False, True)),
        (PR_LABELLED, Start(True, "release-refs/pull/7/merge", True, False)),
        (PR_UNLABELLED, Start(False, "release-refs/pull/7/merge", True, False)),
        (PR_ADD_RELEASE, Start(True, "release-refs/pull/7/merge", True, False)),
        (PR_ADD_OTHER, Start(False, f"release-refs/pull/7/merge-{RUN_ID}", True, False)),
        (PR_ADD_OTHER_ONLY, Start(False, f"release-refs/pull/7/merge-{RUN_ID}", True, False)),
    ],
    ids=lambda value: value.label if isinstance(value, Event) else "",
)
def test_what_each_event_starts(release: dict[str, Any], event: Event, expected: Start) -> None:
    """Rule 92 per event: the label gate, the concurrency group (a run for another label gets
    its own, so it cancels nothing) and the signing run of rule 82."""
    context = Context(event, secrets=SECRETS).base()
    assert condition(job(release, "version").get("if"), context) is expected.builds
    assert render(release["concurrency"]["group"], context) == expected.group
    assert _truthy(render(release["concurrency"]["cancel-in-progress"], context)) is (
        expected.cancels
    )
    assert render(release["env"]["SIGNING_RUN"], context) is expected.signing


def test_the_label_gate_holds_the_contract_condition(release: dict[str, Any]) -> None:
    version_if = job(release, "version")["if"]
    assert LABEL_GATE in version_if
    for job_id, body in release["jobs"].items():
        if job_id == "version":
            continue
        needs = body["needs"]
        assert "version" in ([needs] if isinstance(needs, str) else needs), job_id
        assert body.get("if") in (None, CHECKSUMS_IF), f"{job_id} must be skipped with version"
    assert job(release, "checksums")["if"] == CHECKSUMS_IF


@pytest.mark.parametrize(
    ("result", "cancelled", "expected"),
    [("success", False, True), ("success", True, False), ("skipped", False, False)],
)
def test_the_checksums_condition(
    release: dict[str, Any], result: str, cancelled: bool, expected: bool
) -> None:
    context = Context(TAG).base()
    context["needs"]["version"]["result"] = result
    context["functions"]["cancelled"] = lambda: cancelled
    assert condition(job(release, "checksums")["if"], context) is expected


def test_release_jobs(release: dict[str, Any]) -> None:
    assert list(release["jobs"]) == list(JOBS)
    for job_id, (name, runner, needs) in JOBS.items():
        body = job(release, job_id)
        assert body["name"] == name, job_id
        assert body["runs-on"] == runner, job_id
        declared = body.get("needs", [])
        assert tuple([declared] if isinstance(declared, str) else declared) == needs, job_id
        assert isinstance(body.get("timeout-minutes"), int), job_id
    matrix = job(release, "macos")["strategy"]
    assert matrix["fail-fast"] is False
    assert matrix["matrix"] == {"include": [macos_leg(arch) for arch in MACOS_LEGS]}
    assert job(release, "version")["outputs"] == {"version": "${{ steps.read.outputs.version }}"}
    assert step(release, "version", "Read the version")["id"] == "read"


@pytest.mark.parametrize("job_id", list(STEPS))
def test_release_step_names_in_order(release: dict[str, Any], job_id: str) -> None:
    assert tuple(s.get("name") for s in job(release, job_id)["steps"]) == STEPS[job_id]


@pytest.mark.parametrize("job_id", BUILD_JOBS)
def test_build_jobs_share_the_contract_settings(release: dict[str, Any], job_id: str) -> None:
    body = job(release, job_id)
    assert body["timeout-minutes"] == 60
    assert body["defaults"] == {"run": {"shell": "bash"}}
    env = body["env"]
    assert env["VERSION"] == "${{ needs.version.outputs.version }}"
    assert env["QT_QPA_PLATFORM"] == "offscreen"
    assert set(env) >= {"TARGET", *JOB_FLAGS.get(job_id, ())}
    if job_id == "windows":
        assert env["MSYS_NO_PATHCONV"] == "1"
        assert env["MSYS2_ARG_CONV_EXCL"] == "*"
    legs = [macos_leg(arch) for arch in MACOS_LEGS] if job_id == "macos" else [{}]
    targets = [render(env["TARGET"], {"matrix": leg}) for leg in legs]
    assert tuple(targets) == JOB_TARGETS[job_id]
    assert all(target in meta.TARGETS for target in targets)


def test_the_linux_jobs(release: dict[str, Any]) -> None:
    linux = job(release, "linux")
    assert linux["container"] == {"image": CONTAINER}
    smoke = job(release, "linux-smoke")
    assert smoke["env"]["TARGET"] == "linux-x86_64"
    assert smoke["env"]["VERSION"] == "${{ needs.version.outputs.version }}"
    packages = step(release, "linux", "Install build packages")["run"]
    assert "dnf -y install epel-release" in packages
    installs = [line for line in logical_lines(packages) if "dnf -y install git" in line]
    assert len(installs) == 1
    words = shell_words(installs[0])
    assert set(words[words.index("install") + 1 :]) - {"-y"} == DNF_PACKAGES
    assert not any(word.startswith("gtk3") for word in words), "GTK comes from the host [PI6]"
    runtime = step(release, "linux-smoke", "Install runtime libraries")["run"]
    apt = [line for line in logical_lines(runtime) if "apt-get install" in line]
    assert len(apt) == 1
    words = shell_words(apt[0])
    listed = {word for word in words[words.index("install") + 1 :] if not word.startswith("-")}
    assert listed == APT_PACKAGES
    assert "libxcb-cursor0" not in listed, "the AppImage bundles the xcb helpers (4.9)"
    xcb = step(release, "linux-smoke", "Smoke-test the AppImage (xcb, GNOME theme)")
    assert xcb["env"] == {"XDG_CURRENT_DESKTOP": "GNOME", "QT_QPA_PLATFORMTHEME": "gtk3"}
    assert shell_words(xcb["run"])[:5] == [
        "xvfb-run",
        "-a",
        "-s",
        "-screen 0 1920x1080x24",
        "python3",
    ]


def test_sync_commands(release: dict[str, Any]) -> None:
    macos = step(release, "macos", "Sync the build environment")
    assert macos["run"] == (
        'uv sync --locked --no-dev --group build --python-platform "$PYTHON_PLATFORM"'
    )
    assert macos["env"] == {
        "MACOSX_DEPLOYMENT_TARGET": "12.0",
        "PYTHON_PLATFORM": "${{ matrix.python-platform }}",
    }
    for arch, (_runner, platform) in MACOS_LEGS.items():
        assert render(macos["env"]["PYTHON_PLATFORM"], {"matrix": macos_leg(arch)}) == platform
    assert step(release, "windows", "Sync the build environment")["run"] == (
        "uv sync --locked --no-dev --group build"
    )
    assert step(release, "linux", "Sync the build environment")["run"] == (
        "uv sync --locked --no-dev --group build --python-platform x86_64-manylinux_2_28"
    )
    assert step(release, "linux-smoke", "Sync the runtime environment")["run"] == (
        "uv sync --locked --no-dev"
    )
    for job_id in ("macos", "windows", "linux", "linux-smoke"):
        assert step(release, job_id, "Install Python")["run"] == "uv python install"


# --------------------------------------------------------------------------------------------
# Pins (rule 85)
# --------------------------------------------------------------------------------------------

_USES_LINE: Final = re.compile(r"^\s*(?:-\s+)?uses:\s*(\S+)(.*)$")


def test_every_action_is_pinned_by_its_commit(release: dict[str, Any]) -> None:
    seen: set[str] = set()
    for line in RELEASE_YML.read_text(encoding="utf-8").splitlines():
        match = _USES_LINE.match(line)
        if match is None:
            continue
        action, _, sha = match.group(1).partition("@")
        assert action in PINS, f"unexpected action {action}"
        assert re.fullmatch(r"[0-9a-f]{40}", sha), f"{action} is not pinned by a commit: {line}"
        assert (sha, f"# {PINS[action][1]}") == (PINS[action][0], match.group(2).strip()), line
        seen.add(action)
    assert seen == set(PINS)
    for _job_id, item in all_steps(release):
        if "uses" in item:
            action, _, sha = item["uses"].partition("@")
            assert sha == PINS[action][0]


def test_the_container_is_pinned_by_digest(release: dict[str, Any]) -> None:
    assert job(release, "linux")["container"]["image"] == CONTAINER
    lines = [
        line for line in RELEASE_YML.read_text(encoding="utf-8").splitlines() if CONTAINER in line
    ]
    assert len(lines) == 1
    assert lines[0].rstrip().endswith(f"# {CONTAINER_TAG}")


def test_setup_uv_is_pinned_to_the_lock_writer(release: dict[str, Any]) -> None:
    found = 0
    for _job_id, item in all_steps(release):
        if item.get("uses", "").startswith("astral-sh/setup-uv@"):
            found += 1
            assert item["name"] == "Set up uv"
            assert item["with"] == {
                "version": UV_VERSION,
                "enable-cache": True,
                "cache-dependency-glob": "uv.lock",
            }
    assert found == 4


def test_checkouts_keep_no_credentials(release: dict[str, Any]) -> None:
    for job_id in JOBS:
        checkout = step(release, job_id, "Check out")
        assert checkout["uses"].startswith("actions/checkout@")
        assert checkout["with"] == {"persist-credentials": False}


# --------------------------------------------------------------------------------------------
# Script calls (4.7)
# --------------------------------------------------------------------------------------------


def test_release_calls_only_the_known_scripts(calls: list[ScriptCall]) -> None:
    assert {call.script for call in calls} == set(RELEASE_SCRIPTS)


def test_script_calls_use_the_flags_of_4_7(calls: list[ScriptCall]) -> None:
    for call in calls:
        where = f"{call.job} / {call.step}: {call.script} {' '.join(call.args)}"
        assert set(call.flags) <= CLI_FLAGS[call.script], where
        for index, arg in enumerate(call.args):
            if arg in VALUE_FLAGS:
                assert index + 1 < len(call.args), where
                assert not call.args[index + 1].startswith("--"), where
        positional = [
            arg
            for index, arg in enumerate(call.args)
            if not arg.startswith("--") and (index == 0 or call.args[index - 1] not in VALUE_FLAGS)
        ]
        assert positional == [], where
        assert len(set(call.flags)) == len(call.flags), where
        if call.script == "build_release.py":
            assert {"--target", "--work", "--out"} <= set(call.flags), where
        elif call.script == "smoke_release.py":
            if "--summarize" in call.flags:
                assert set(call.flags) == {"--summarize", "--out"}, where
            else:
                assert set(call.flags) >= SMOKE_REQUIRED, where


def test_script_calls_run_in_the_right_python(calls: list[ScriptCall]) -> None:
    for call in calls:
        where = f"{call.job} / {call.step}: {' '.join(call.launcher)} {call.script}"
        if call.script in {"build_release.py", "make_fixtures.py"} or call.job in BUILD_JOBS:
            assert call.launcher == UV_RUN, where
        else:
            assert call.launcher[-1:] == ("python3",), where
            assert call.launcher in {
                ("python3",),
                ("xvfb-run", "-a", "-s", "-screen 0 1920x1080x24", "python3"),
            }, where


@pytest.mark.parametrize("script", RELEASE_SCRIPTS)
def test_script_flags_are_in_the_scripts_help(calls: list[ScriptCall], script: str) -> None:
    path = SCRIPTS / script
    if not path.is_file():
        pytest.skip(
            f"scripts/{script} does not exist yet (a same-wave file, rule 91); "
            "the literal 4.7 table was checked and gate 2 (b) checks the real --help"
        )
    env = dict(os.environ, PYTHONUTF8="1", COLUMNS="200")
    result = subprocess.run(
        [sys.executable, str(path), "--help"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=REPO,
        env=env,
        timeout=180,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    offered = set(re.findall(r"(?<![\w-])--[a-z][a-z0-9-]*", result.stdout))
    used = {flag for call in calls if call.script == script for flag in call.flags}
    assert used, script
    assert used <= offered, f"{script} --help lacks {sorted(used - offered)}"
    assert used <= CLI_FLAGS[script]


def test_fixture_generation(calls: list[ScriptCall]) -> None:
    fixture_calls = [call for call in calls if call.script == "make_fixtures.py"]
    assert {call.job for call in fixture_calls} == {"macos", "windows", "linux", "linux-smoke"}
    for call in fixture_calls:
        assert call.step == "Generate the zoo fixture"
        assert call.args == ("--ci", "--only", "zoo", "--out", "$RUNNER_TEMP/fixtures")
        assert f"{call.value('--out')}/zoo.h5" == FIXTURE


def _targets(call: ScriptCall) -> tuple[str, ...]:
    value = call.value("--target")
    assert value is not None
    if value == "$TARGET":
        return JOB_TARGETS[call.job]
    return (value,)


def test_build_calls(release: dict[str, Any], calls: list[ScriptCall]) -> None:
    builds = [call for call in calls if call.script == "build_release.py"]
    assert {call.job for call in builds} == set(BUILD_JOBS)
    expected_steps = {
        "macos": "Build the app and the disk image",
        "windows": "Build the app and the installer",
        "linux": "Build the app and the AppImage",
    }
    for call in builds:
        assert call.step == expected_steps[call.job]
        assert call.value("--target") == "$TARGET"
        assert call.value("--work") == "$RUNNER_TEMP/work"
        assert call.value("--out") == "dist-release"
        extra = set(call.flags) - {"--target", "--work", "--out"}
        allowed = {
            "macos": {"--sign-identity", "--notarize"},
            "windows": {"--sign-sha1"},
            "linux": set(),
        }[call.job]
        assert extra <= allowed, call
        if "--sign-identity" in extra:
            assert call.value("--sign-identity") == "$MACOS_SIGNING_IDENTITY"
        if "--sign-sha1" in extra:
            assert call.value("--sign-sha1") == "$WINDOWS_CERT_SHA1"
    assert {frozenset(c.flags) for c in builds if c.job == "macos"} == {
        frozenset({"--target", "--work", "--out"}),
        frozenset({"--target", "--work", "--out", "--sign-identity"}),
        frozenset({"--target", "--work", "--out", "--sign-identity", "--notarize"}),
    }
    assert {frozenset(c.flags) for c in builds if c.job == "windows"} == {
        frozenset({"--target", "--work", "--out"}),
        frozenset({"--target", "--work", "--out", "--sign-sha1"}),
    }
    for job_id in BUILD_JOBS:
        assert "--skip-installer" not in {f for c in builds if c.job == job_id for f in c.flags}
        assert "--dry-run" not in {f for c in builds if c.job == job_id for f in c.flags}
    assert step(release, "macos", "Build the app and the disk image")["id"] == "build"
    assert step(release, "windows", "Build the app and the installer")["id"] == "build"


def test_smoke_calls(release: dict[str, Any], calls: list[ScriptCall]) -> None:
    smokes = [c for c in calls if c.script == "smoke_release.py" and "--summarize" not in c.flags]
    platform_steps = {(c.job, c.step) for c in smokes if "--launchservices" not in c.flags}
    assert platform_steps == set(SMOKE_PLATFORMS)
    works: set[tuple[str, str | None]] = set()
    for call in smokes:
        where = f"{call.job} / {call.step}"
        assert call.value("--fixture") == FIXTURE, where
        assert call.value("--object") == OBJECT, where
        work = call.value("--work")
        assert work is not None
        assert work.startswith("$RUNNER_TEMP/"), where
        assert (call.job, work) not in works, f"{where} reuses another smoke's work folder"
        works.add((call.job, work))
        artifact = call.value("--artifact")
        assert artifact is not None
        folder, _, file_name = artifact.rpartition("/")
        for target in _targets(call):
            expanded = file_name.replace("$TARGET", target)
            assert expanded == meta.artifact_name(target, "$VERSION"), where
        if call.job in BUILD_JOBS:
            assert folder == "dist-release", where
            assert call.value("--out") == "dist-release", where
        else:
            assert folder == "$RUNNER_TEMP/appimage", where
            assert call.value("--out") == "smoke-report", where
        if "--launchservices" in call.flags:
            assert (call.job, call.step) == ("macos", "Check the LaunchServices launch")
            assert "--qt-platform" not in call.flags
            continue
        assert call.value("--qt-platform") == SMOKE_PLATFORMS[(call.job, call.step)], where
        assert ("--all-users" in call.flags) == (call.step == "Smoke-test the all-users install")
        assert ("--ldd" in call.flags) == (call.step == "Smoke-test the AppImage (ubuntu-24.04)")
    # blocking since it passed once on CI (section 12 #3)
    launch = step(release, "macos", "Check the LaunchServices launch")
    assert "continue-on-error" not in launch
    summaries = [c for c in calls if "--summarize" in c.flags]
    assert len(summaries) == 1
    assert (summaries[0].job, summaries[0].step) == ("checksums", "Summarize")
    assert summaries[0].value("--summarize") == "$RUNNER_TEMP/installers"
    assert summaries[0].value("--out") == "release"


# --------------------------------------------------------------------------------------------
# Secrets and signing (rules 81, 82; 4.10; 5.6)
# --------------------------------------------------------------------------------------------

_SECRET_REFERENCE: Final = re.compile(r"secrets\.([A-Za-z0-9_]+)")
_SECRET_PRESENCE: Final = re.compile(r"secrets\.([A-Za-z0-9_]+) != ''")


def _walk_strings(value: Any, path: str = "") -> Iterator[tuple[str, str]]:
    if isinstance(value, str):
        yield path, value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from _walk_strings(item, f"{path}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from _walk_strings(item, f"{path}[{index}]")


@pytest.mark.parametrize("path", [RELEASE_YML, CI_YML], ids=["release", "ci"])
def test_no_secret_or_event_text_inside_a_run_body(path: Path) -> None:
    workflow = load_workflow(path)
    for job_id, item in all_steps(workflow):
        body = item.get("run", "")
        assert "${{ secrets." not in body, f"{job_id} / {item.get('name')}"
        assert not re.search(r"secrets\.[A-Za-z_]", body), f"{job_id} / {item.get('name')}"
        for unsafe in ("${{ github.event.", "${{ github.head_ref", "${{ inputs."):
            assert unsafe not in body, f"{job_id} / {item.get('name')}: {unsafe}"


def test_secrets_reach_only_the_steps_that_need_them(release: dict[str, Any]) -> None:
    referenced: set[str] = set()
    for where, text in _walk_strings(release):
        names = set(_SECRET_REFERENCE.findall(text))
        if not names:
            continue
        referenced |= names
        assert set(names) <= set(SECRETS), f"{where}: {names}"
        presence_only = set(_SECRET_PRESENCE.findall(text)) == names and text.count(
            "secrets."
        ) == len(_SECRET_PRESENCE.findall(text))
        if presence_only:
            continue
        # A value: only in the env of a step of SECRET_STEPS, and only its own secrets.
        match = re.fullmatch(r"\.jobs\.([\w-]+)\.steps\[(\d+)\]\.env\.(\w+)", where)
        assert match is not None, f"{where} hands a secret's value outside a step's env"
        job_id, index = match.group(1), int(match.group(2))
        name = job(release, job_id)["steps"][index]["name"]
        assert names <= SECRET_STEPS.get((job_id, name), frozenset()), f"{where}: {names}"
    assert referenced == set(SECRETS)


@pytest.mark.parametrize("job_id", list(JOB_FLAGS))
def test_each_has_flag_holds_the_signing_run_and_its_secret(
    release: dict[str, Any], job_id: str
) -> None:
    env = job(release, job_id)["env"]
    for flag in JOB_FLAGS[job_id]:
        assert env[flag] == f"${{{{ {SIGNING_RUN_EXPR} && secrets.{HAS_FLAGS[flag]} != '' }}}}"
    other_flags = {name for name in env if name.startswith("HAS_")} - set(JOB_FLAGS[job_id])
    assert other_flags == set()


def test_signing_steps_are_guarded_and_have_skip_twins(release: dict[str, Any]) -> None:
    guards = {
        ("macos", "Import the signing certificate"): "env.HAS_MACOS_SIGNING == 'true'",
        ("macos", "Write the notarization key"): "env.HAS_MACOS_NOTARY == 'true'",
        ("macos", "Note that signing is skipped"): (
            "env.HAS_MACOS_SIGNING != 'true' || env.HAS_MACOS_NOTARY != 'true'"
        ),
        ("windows", "Import the signing certificate"): "env.HAS_WINDOWS_SIGNING == 'true'",
        ("windows", "Note that signing is skipped"): "env.HAS_WINDOWS_SIGNING != 'true'",
        ("macos", "Remove the keychain and keys"): "always()",
        ("windows", "Remove the certificate"): "always()",
    }
    for (job_id, name), guard in guards.items():
        assert step(release, job_id, name).get("if") == guard, (job_id, name)
    check = step(release, "macos", "Check the signing configuration")
    assert check["if"] == (
        "env.SIGNING_RUN == 'true' && startsWith(github.ref, 'refs/tags/v') && "
        "env.HAS_MACOS_SIGNING == 'true' && env.HAS_MACOS_NOTARY != 'true'"
    )
    assert check["run"].splitlines() == [f'echo "::error::{NOTARY_ERROR}"', "exit 1"]
    macos_note = step(release, "macos", "Note that signing is skipped")["run"]
    for text in (NOTICE_MACOS_NOT_SIGNING, NOTICE_MACOS_UNSET, NOTICE_NOTARY_UNSET):
        assert macos_note.count(f'echo "::notice::{text}"') == 1, text
    windows_note = step(release, "windows", "Note that signing is skipped")["run"]
    for text in (NOTICE_WINDOWS_NOT_SIGNING, NOTICE_WINDOWS_UNSET):
        assert windows_note.count(f'echo "::notice::{text}"') == 1, text


def test_no_password_reaches_a_command_line(release: dict[str, Any]) -> None:
    """Rule 81: the macOS passwords go to ``security -i`` on stdin; the Windows password goes to
    an in-process cmdlet and signing selects the certificate by thumbprint."""
    macos = step(release, "macos", "Import the signing certificate")["run"]
    assert "| security -i" in macos
    for password in ("MACOS_CERTIFICATE_PASSWORD", "keychain_password"):
        uses = [line.strip() for line in macos.splitlines() if f'"${password}"' in line]
        assert uses, password
        for line in uses:
            assert line.startswith('run_security "'), line
            assert line.count(f'$(quote "${password}")') == line.count(f'"${password}"'), line
    assert not re.search(r"^\s*security\s+(import|create-keychain|unlock-keychain)", macos, re.M)
    for command in ("create-keychain", "import", "set-key-partition-list", "unlock-keychain"):
        assert f'run_security "{command} ' in macos, command
    assert 'find-identity -v -p codesigning "$keychain"' in macos
    windows = step(release, "windows", "Import the signing certificate")
    assert windows["shell"] == "pwsh"
    body = windows["run"]
    assert "Import-PfxCertificate" in body
    assert "-CertStoreLocation Cert:\\CurrentUser\\My" in body
    assert "ConvertTo-SecureString -String $env:WINDOWS_CERTIFICATE_PASSWORD" in body
    assert "WINDOWS_CERT_SHA1=" in body
    assert "Remove-Item -LiteralPath $pfx" in body
    remove = step(release, "windows", "Remove the certificate")
    assert remove["shell"] == "pwsh"
    assert "-DeleteKey" in remove["run"]
    for job_id, item in all_steps(release):
        tokens = item.get("run", "").split()
        assert "/p" not in tokens, f"{job_id} / {item['name']}"
        assert "/f" not in tokens, f"{job_id} / {item['name']}"
        assert "signtool" not in item.get("run", "").lower(), f"{job_id} / {item['name']}"


def test_decoded_secrets_stay_under_runner_temp(release: dict[str, Any]) -> None:
    for name in ("Import the signing certificate", "Write the notarization key"):
        body = step(release, "macos", name)["run"]
        assert "umask 077" in body, name
        assert "chmod 600" in body, name
        assert "base64 --decode >" in body, name
        assert '"$RUNNER_TEMP/' in body, name
    remove = step(release, "macos", "Remove the keychain and keys")["run"]
    assert 'security delete-keychain "$keychain"' in remove
    assert 'rm -rf "$RUNNER_TEMP/tinyh5-notary" "$RUNNER_TEMP/tinyh5-certificate.p12"' in remove


def _expected_macos_notice(signing_run: bool, signs: bool, notarizes: bool) -> str | None:
    if not signing_run:
        return NOTICE_MACOS_NOT_SIGNING
    if not signs:
        return NOTICE_MACOS_UNSET
    if not notarizes:
        return NOTICE_NOTARY_UNSET
    return None


SIGNING_EVENTS: Final = (TAG, DISPATCH, DISPATCH_SIGN, PR_LABELLED)


@pytest.mark.parametrize("event", SIGNING_EVENTS, ids=lambda event: event.label)
@pytest.mark.parametrize(
    ("p12", "p8"), [(False, False), (True, False), (False, True), (True, True)]
)
def test_which_macos_signing_steps_run(
    release: dict[str, Any], event: Event, p12: bool, p8: bool
) -> None:
    """Rule 82 per event and secret configuration (also the tag-only notarization check)."""
    secrets = [
        s
        for s in SECRETS
        if (s.startswith("MACOS_NOTARY") and p8)
        or (s.startswith("MACOS_") and not s.startswith("MACOS_NOTARY") and p12)
    ]
    signing_run = event in (TAG, DISPATCH_SIGN)
    context = Context(event, secrets=secrets).job(release, "macos", macos_leg("arm64"))
    signs, notarizes = signing_run and p12, signing_run and p8
    assert context["env"]["SIGNING_RUN"] == ("true" if signing_run else "false")
    assert context["env"]["HAS_MACOS_SIGNING"] == ("true" if signs else "false")
    assert context["env"]["HAS_MACOS_NOTARY"] == ("true" if notarizes else "false")
    expected = {
        "Check the signing configuration": event is TAG and signs and not notarizes,
        "Import the signing certificate": signs,
        "Note that signing is skipped": not (signs and notarizes),
        "Write the notarization key": notarizes,
    }
    for name, expected_run in expected.items():
        assert runs(step(release, "macos", name), context) is expected_run, name
    notice = _expected_macos_notice(signing_run, signs, notarizes)
    assert (notice is not None) == expected["Note that signing is skipped"]


@pytest.mark.parametrize("event", SIGNING_EVENTS, ids=lambda event: event.label)
@pytest.mark.parametrize("pfx", [False, True])
def test_which_windows_signing_steps_run(release: dict[str, Any], event: Event, pfx: bool) -> None:
    secrets = [s for s in SECRETS if s.startswith("WINDOWS_")] if pfx else []
    signing_run = event in (TAG, DISPATCH_SIGN)
    context = Context(event, secrets=secrets).job(release, "windows")
    signs = signing_run and pfx
    assert context["env"]["HAS_WINDOWS_SIGNING"] == ("true" if signs else "false")
    assert runs(step(release, "windows", "Import the signing certificate"), context) is signs
    assert runs(step(release, "windows", "Note that signing is skipped"), context) is not signs


@pytest.mark.parametrize("event", [DISPATCH, PR_LABELLED, PR_UNLABELLED], ids=lambda e: e.label)
def test_runs_that_do_not_sign_get_no_secret_value(release: dict[str, Any], event: Event) -> None:
    """A same-repository pull request receives secrets but never signs (4.10): no step that runs
    gets a secret's value in its environment."""
    for job_id in JOBS:
        legs = [macos_leg(arch) for arch in MACOS_LEGS] if job_id == "macos" else [{}]
        for leg in legs:
            context = Context(event, secrets=SECRETS).job(release, job_id, leg)
            assert "<secret:" not in json.dumps(context["env"]), job_id
            for item in job(release, job_id)["steps"]:
                if not runs(item, context):
                    continue
                for name, value in (item.get("env") or {}).items():
                    rendered = _text(render(value, context))
                    assert "<secret:" not in rendered, f"{job_id} / {item['name']} / {name}"


def test_signing_runs_hand_the_build_its_secrets(release: dict[str, Any]) -> None:
    context = Context(TAG, secrets=SECRETS).job(release, "macos", macos_leg("arm64"))
    build = step(release, "macos", "Build the app and the disk image")
    env = {name: _text(render(value, context)) for name, value in build["env"].items()}
    assert env["MACOS_SIGNING_IDENTITY"] == "<secret:MACOS_SIGNING_IDENTITY>"
    assert env["MACOS_NOTARY_KEY_ID"] == "<secret:MACOS_NOTARY_KEY_ID>"
    assert env["MACOS_NOTARY_ISSUER_ID"] == "<secret:MACOS_NOTARY_ISSUER_ID>"
    assert env["MACOS_NOTARY_KEY_PATH"] == "/runner/temp/tinyh5-notary/AuthKey.p8"
    windows = Context(TAG, secrets=SECRETS).job(release, "windows")
    timestamp = step(release, "windows", "Build the app and the installer")["env"]
    assert render(timestamp["WINDOWS_TIMESTAMP_URL"], windows) == ("<secret:WINDOWS_TIMESTAMP_URL>")
    unset = Context(TAG, secrets=["WINDOWS_CERTIFICATE_PFX_BASE64"]).job(release, "windows")
    assert render(timestamp["WINDOWS_TIMESTAMP_URL"], unset) == "http://timestamp.digicert.com"


# --------------------------------------------------------------------------------------------
# Artifacts (4.8, rule 92)
# --------------------------------------------------------------------------------------------


def test_uploads(release: dict[str, Any]) -> None:
    uploads = [
        (job_id, item)
        for job_id, item in all_steps(release)
        if item.get("uses", "").startswith("actions/upload-artifact@")
    ]
    names: dict[str, str] = {}
    for job_id, item in uploads:
        settings = item["with"]
        names[settings["name"]] = job_id
        assert settings["retention-days"] == RETENTION, settings["name"]
        assert settings["if-no-files-found"] == "error", settings["name"]
        installer = settings["name"].startswith("installer-")
        assert (settings.get("compression-level") == 0) is installer, settings["name"]
        if installer:
            assert item["name"] == "Upload the installer"
            assert settings["path"] == "dist-release/"
    assert names == {
        "installer-macos-${{ matrix.arch }}": "macos",
        "installer-windows-x64": "windows",
        "installer-linux-x86_64": "linux",
        "smoke-linux-ubuntu-24.04": "linux-smoke",
        "release-checksums": "checksums",
    }
    expanded = {
        render("installer-macos-${{ matrix.arch }}", {"matrix": {"arch": arch}})
        for arch in MACOS_LEGS
    }
    assert expanded | {"installer-windows-x64", "installer-linux-x86_64"} == {
        f"installer-{target}" for target in meta.TARGETS
    }
    report = step(release, "linux-smoke", "Upload the report")["with"]
    assert report["path"] == "smoke-report/"
    checksums = step(release, "checksums", "Upload the checksums")["with"]
    assert checksums["path"].split() == ["release/SHA256SUMS.txt", "release/release-report.md"]


@pytest.mark.parametrize(
    ("event", "days"),
    [(TAG, 30), (DISPATCH, 3), (PR_LABELLED, 3)],
    ids=lambda value: value.label if isinstance(value, Event) else None,
)
def test_retention(event: Event, days: int) -> None:
    assert render(RETENTION, Context(event).base()) == days


def test_downloads(release: dict[str, Any]) -> None:
    appimage = step(release, "linux-smoke", "Download the AppImage")
    assert appimage["with"] == {
        "name": "installer-linux-x86_64",
        "path": "${{ runner.temp }}/appimage",
    }
    installers = step(release, "checksums", "Download the installers")
    assert installers["with"] == {"pattern": "installer-*", "path": "${{ runner.temp }}/installers"}


def test_reports_survive_a_failed_smoke_test(release: dict[str, Any]) -> None:
    """Uploads and the later smoke runs need only a built artifact, so one run reports every
    failure (section 12 #4); hashFiles keeps an upload from failing a job that built nothing."""
    context = Context(PR_LABELLED).base()
    context["functions"]["failure"] = lambda: True
    context["functions"]["success"] = lambda: False
    for job_id, item in all_steps(release):
        if item.get("uses", "").startswith("actions/upload-artifact@"):
            assert runs(item, context), f"{job_id} / {item['name']}"
            empty = dict(context, functions=dict(context["functions"], hashfiles=lambda *_: ""))
            assert not runs(item, empty), f"{job_id} / {item['name']}"
    for job_id, name in (
        ("macos", "Smoke-test the disk image (cocoa)"),
        ("macos", "Check the LaunchServices launch"),
        ("windows", "Smoke-test the all-users install"),
        ("linux-smoke", "Smoke-test the AppImage (xcb, GNOME theme)"),
    ):
        item = step(release, job_id, name)
        assert runs(item, context), name
        unbuilt = dict(
            context, steps={"build": {"outcome": "failure"}, "download": {"outcome": "failure"}}
        )
        assert not runs(item, unbuilt), name


def test_inno_setup_check(release: dict[str, Any]) -> None:
    check = step(release, "windows", "Check Inno Setup")
    assert check["shell"] == "pwsh"
    body = check["run"]
    # --force: "already installed" installs nothing (release run 6)
    assert "choco install innosetup --version 6.7.1 -y --no-progress --force" in body
    assert "C:\\Program Files (x86)\\Inno Setup 6\\ISCC.exe" in body
    assert "Get-Command ISCC.exe -All" in body
    # the compiler, never Chocolatey's shim on PATH; neither has a numeric file version (release
    # runs 1 and 3): the compiler's folder holds the script's compiler:Default.isl
    assert "Join-Path (Split-Path -Parent $path) 'Default.isl'" in body
    assert "FileMajorPart" not in body
    # release run 6 found it in neither Program Files folder: a shim's target (named in lower
    # case, release run 7), the uninstall entries of both install modes and the per-user folder
    assert "--shimgen-help" in body
    assert r"""'(?i)[a-z]:\\[^''"\r\n]*?iscc\.exe'""" in body
    for root in (
        "HKLM:\\SOFTWARE\\Microsoft\\Windows\\CurrentVersion\\Uninstall",
        "HKLM:\\SOFTWARE\\WOW6432Node\\Microsoft\\Windows\\CurrentVersion\\Uninstall",
        "HKCU:\\SOFTWARE\\Microsoft\\Windows\\CurrentVersion\\Uninstall",
    ):
        assert f"'{root}'" in body
    assert "$_.DisplayName -like 'Inno Setup*' -and $_.InstallLocation" in body
    assert "'Programs\\Inno Setup 6\\ISCC.exe'" in body
    assert "C:\\Users\\*\\AppData\\Local\\Programs\\Inno Setup 6\\ISCC.exe" in body
    # the build looks ISCC.exe up on PATH: the compiler checked comes first
    assert "Add-Content -LiteralPath $env:GITHUB_PATH -Value (Split-Path -Parent $iscc)" in body
    # the compiler names its version on a probe that writes nothing; the uninstall entry's
    # DisplayVersion is the fallback
    assert "'Output=no'" in body
    assert r"'Compiler engine version: Inno Setup (\d+\.\d+\.\d+)'" in body
    assert "[string]$entry.DisplayVersion" in body
    assert "[version]'6.3.0'" in body
    assert '"INNO_VERSION=$version"' in body
    assert "$env:GITHUB_ENV" in body


# --------------------------------------------------------------------------------------------
# Run bodies, run or parsed
# --------------------------------------------------------------------------------------------


def _bash() -> str:
    if ON_WINDOWS:
        pytest.skip("the run bodies are executed with bash on macOS and Linux only")
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("bash is not installed")
    return bash


def _run_bash(
    body: str, env: Mapping[str, str], cwd: Path, *, extra_path: Path | None = None
) -> subprocess.CompletedProcess[str]:
    bash = _bash()
    path = os.environ.get("PATH", "")
    if extra_path is not None:
        path = f"{extra_path}{os.pathsep}{path}"
    full_env = {"PATH": path, "LC_ALL": "C", "HOME": str(cwd), **env}
    return subprocess.run(
        [bash, "-c", body],
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=cwd,
        env=full_env,
        timeout=120,
        check=False,
    )


@pytest.mark.parametrize("path", [RELEASE_YML, CI_YML], ids=["release", "ci"])
def test_bash_bodies_parse(path: Path) -> None:
    bash = _bash()
    workflow = load_workflow(path)
    checked = 0
    for job_id, item in all_steps(workflow):
        if "run" not in item or step_shell(workflow, job_id, item) != "bash":
            continue
        result = subprocess.run(
            [bash, "-n"], input=item["run"], capture_output=True, text=True, timeout=60, check=False
        )
        assert result.returncode == 0, f"{job_id} / {item.get('name')}: {result.stderr}"
        checked += 1
    assert checked > 0


def test_powershell_bodies_parse(release: dict[str, Any], tmp_path: Path) -> None:
    pwsh = shutil.which("pwsh")
    if pwsh is None:
        pytest.skip("PowerShell (pwsh) is not installed; CI's runners have it")
    bodies = [
        (f"{job_id}-{index}", item["run"])
        for index, (job_id, item) in enumerate(all_steps(release))
        if "run" in item and step_shell(release, job_id, item) == "pwsh"
    ]
    assert len(bodies) == 3
    folder = tmp_path / "ps"
    folder.mkdir()
    for name, body in bodies:
        (folder / f"{name}.ps1").write_text(body, encoding="utf-8")
    checker = tmp_path / "check.ps1"
    checker.write_text(
        "param([string]$Folder)\n"
        "$failed = $false\n"
        "foreach ($file in Get-ChildItem -LiteralPath $Folder -Filter *.ps1) {\n"
        "  $tokens = $null; $errors = $null\n"
        "  [void][System.Management.Automation.Language.Parser]::ParseFile("
        "$file.FullName, [ref]$tokens, [ref]$errors)\n"
        '  foreach ($e in $errors) { Write-Output "$($file.Name): $e"; $failed = $true }\n'
        "}\n"
        "if ($failed) { exit 1 }\n",
        encoding="utf-8",
    )
    result = subprocess.run(
        [pwsh, "-NoProfile", "-NonInteractive", "-File", str(checker), "-Folder", str(folder)],
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def _python3_shim(tmp_path: Path) -> Path:
    """A ``python3`` that is this interpreter (the runner's python3 is 3.12 with tomllib)."""
    folder = tmp_path / "bin"
    folder.mkdir()
    shim = folder / "python3"
    shim.write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n', encoding="utf-8")
    shim.chmod(0o755)
    return folder


def test_the_version_step_reads_pyproject(release: dict[str, Any], tmp_path: Path) -> None:
    body = step(release, "version", "Read the version")["run"]
    output = tmp_path / "output.txt"
    output.write_text("", encoding="utf-8")
    shim = _python3_shim(tmp_path)
    result = _run_bash(body, {"GITHUB_OUTPUT": str(output)}, REPO, extra_path=shim)
    assert result.returncode == 0, result.stdout + result.stderr
    assert output.read_text(encoding="utf-8") == f"version={meta.project_version()}\n"
    fake = tmp_path / "fake"
    fake.mkdir()
    for version, accepted in (("1.2.3rc1", True), ("0.2.0-beta.1", False), ("1.0 ; x", False)):
        (fake / "pyproject.toml").write_text(
            f'[project]\nname = "tinyh5"\nversion = "{version}"\n', encoding="utf-8"
        )
        output.write_text("", encoding="utf-8")
        result = _run_bash(body, {"GITHUB_OUTPUT": str(output)}, fake, extra_path=shim)
        assert (result.returncode == 0) is accepted, version
        written = output.read_text(encoding="utf-8")
        assert written == (f"version={version}\n" if accepted else ""), version
        if not accepted:
            assert result.stdout.startswith("::error::The version"), result.stdout


@pytest.mark.parametrize(
    ("tag", "accepted"), [("v0.1.0", True), ("v0.1.1", False), ("0.1.0", False)]
)
def test_the_tag_step_matches_ship_meta(
    release: dict[str, Any], tmp_path: Path, tag: str, accepted: bool
) -> None:
    item = step(release, "version", "Check the tag")
    assert item["if"] == "startsWith(github.ref, 'refs/tags/')"
    result = _run_bash(item["run"], {"GITHUB_REF_NAME": tag, "VERSION": "0.1.0"}, tmp_path)
    assert (result.returncode == 0) is accepted
    if accepted:
        meta.check_tag(tag, "0.1.0")
    else:
        with pytest.raises(meta.ShipError) as raised:
            meta.check_tag(tag, "0.1.0")
        assert result.stdout.strip() == f"::error::{raised.value}"


@pytest.mark.parametrize(
    ("signing_run", "signs", "notarizes"),
    [(False, False, False), (True, False, False), (True, True, False), (True, False, True)],
)
def test_the_macos_notice_is_exactly_one_line_of_5_6(
    release: dict[str, Any], tmp_path: Path, signing_run: bool, signs: bool, notarizes: bool
) -> None:
    body = step(release, "macos", "Note that signing is skipped")["run"]
    env = {
        "SIGNING_RUN": str(signing_run).lower(),
        "HAS_MACOS_SIGNING": str(signs).lower(),
        "HAS_MACOS_NOTARY": str(notarizes).lower(),
    }
    result = _run_bash(body, env, tmp_path)
    assert result.returncode == 0, result.stderr
    expected = _expected_macos_notice(signing_run, signs, notarizes)
    assert result.stdout.splitlines() == [f"::notice::{expected}"]


@pytest.mark.parametrize("signing_run", [False, True])
def test_the_windows_notice_is_exactly_one_line_of_5_6(
    release: dict[str, Any], tmp_path: Path, signing_run: bool
) -> None:
    body = step(release, "windows", "Note that signing is skipped")["run"]
    result = _run_bash(body, {"SIGNING_RUN": str(signing_run).lower()}, tmp_path)
    assert result.returncode == 0, result.stderr
    expected = NOTICE_WINDOWS_UNSET if signing_run else NOTICE_WINDOWS_NOT_SIGNING
    assert result.stdout.splitlines() == [f"::notice::{expected}"]


def _recording_uv(tmp_path: Path) -> tuple[Path, Path]:
    folder = tmp_path / "fakebin"
    folder.mkdir()
    record = tmp_path / "uv-args.txt"
    uv = folder / "uv"
    uv.write_text(f'#!/bin/sh\nprintf \'%s\\n\' "$@" > "{record}"\n', encoding="utf-8")
    uv.chmod(0o755)
    return folder, record


@pytest.mark.parametrize(
    ("signs", "notarizes", "extra"),
    [
        (False, False, []),
        (True, False, ["--sign-identity", "Developer ID Application: X (T)"]),
        (True, True, ["--sign-identity", "Developer ID Application: X (T)", "--notarize"]),
    ],
)
def test_the_macos_build_step_passes_the_signing_flags(
    release: dict[str, Any], tmp_path: Path, signs: bool, notarizes: bool, extra: list[str]
) -> None:
    folder, record = _recording_uv(tmp_path)
    env = {
        "HAS_MACOS_SIGNING": str(signs).lower(),
        "HAS_MACOS_NOTARY": str(notarizes).lower(),
        "MACOS_SIGNING_IDENTITY": "Developer ID Application: X (T)" if signs else "",
        "TARGET": "macos-arm64",
        "RUNNER_TEMP": "/runner temp",
    }
    body = step(release, "macos", "Build the app and the disk image")["run"]
    result = _run_bash(body, env, tmp_path, extra_path=folder)
    assert result.returncode == 0, result.stderr
    assert record.read_text(encoding="utf-8").splitlines() == [
        "run",
        "--no-sync",
        "python",
        "scripts/build_release.py",
        "--target",
        "macos-arm64",
        "--work",
        "/runner temp/work",
        "--out",
        "dist-release",
        *extra,
    ]


@pytest.mark.parametrize("signs", [False, True])
def test_the_windows_build_step_passes_the_thumbprint(
    release: dict[str, Any], tmp_path: Path, signs: bool
) -> None:
    folder, record = _recording_uv(tmp_path)
    env = {
        "HAS_WINDOWS_SIGNING": str(signs).lower(),
        "WINDOWS_CERT_SHA1": "0123456789ABCDEF0123456789ABCDEF01234567",
        "TARGET": "windows-x64",
        "RUNNER_TEMP": "D:\\a\\_temp",
    }
    body = step(release, "windows", "Build the app and the installer")["run"]
    result = _run_bash(body, env, tmp_path, extra_path=folder)
    assert result.returncode == 0, result.stderr
    extra = ["--sign-sha1", env["WINDOWS_CERT_SHA1"]] if signs else []
    assert record.read_text(encoding="utf-8").splitlines()[3:] == [
        "scripts/build_release.py",
        "--target",
        "windows-x64",
        "--work",
        "D:\\a\\_temp/work",
        "--out",
        "dist-release",
        *extra,
    ]


@pytest.mark.parametrize("builds_ok", [False, True])
def test_the_checksum_step_writes_sha256sums(
    release: dict[str, Any], tmp_path: Path, builds_ok: bool
) -> None:
    if shutil.which("sha256sum") is None:
        pytest.skip("sha256sum is not installed (the step runs on ubuntu-24.04)")
    installers = tmp_path / "temp" / "installers"
    present = {
        "macos-arm64": "TinyH5-0.1.0-macos-arm64.dmg",
        "linux-x86_64": "TinyH5-0.1.0-linux-x86_64.AppImage",
        "windows-x64": "TinyH5-0.1.0-windows-x64-setup.exe",
    }
    for target, name in present.items():
        folder = installers / f"installer-{target}"
        folder.mkdir(parents=True)
        (folder / name).write_bytes(target.encode() * 1000)
        (folder / f"bundle-{target}.json").write_text("{}", encoding="utf-8")
    work = tmp_path / "work"
    work.mkdir()
    env = {
        "RUNNER_TEMP": str(tmp_path / "temp"),
        "VERSION": "0.1.0",
        "BUILDS_OK": str(builds_ok).lower(),
    }
    result = _run_bash(step(release, "checksums", "Write SHA256SUMS.txt")["run"], env, work)
    assert (result.returncode == 0) is not builds_ok, result.stdout + result.stderr
    assert "TinyH5-0.1.0-macos-x86_64.dmg" in result.stdout
    expected = [
        f"{hashlib.sha256(target.encode() * 1000).hexdigest()}  {present[target]}"
        for target in ("macos-arm64", "windows-x64", "linux-x86_64")
    ]
    assert (work / "release" / "SHA256SUMS.txt").read_text(
        encoding="utf-8"
    ).splitlines() == expected


def test_the_keychain_quoting_round_trips_through_security(
    release: dict[str, Any], tmp_path: Path
) -> None:
    """``quote`` escapes ``\\`` and ``"`` so ``security -i`` reads the exact text (darwin only;
    ``show-keychain-info`` on a missing keychain only reports the path it parsed)."""
    if host_platform.system() != "Darwin" or shutil.which("security") is None:
        pytest.skip("the security tool exists on macOS only")
    body = step(release, "macos", "Import the signing certificate")["run"]
    definitions = [line.strip() for line in body.splitlines() if line.strip().startswith("quote()")]
    assert len(definitions) == 1
    raw = "/nonexistent-tinyh5/a\\b\"c'd $e  f\\\\ \u00fc"
    script = (
        f"{definitions[0]}\n"
        'printf \'show-keychain-info %s\\n\' "$(quote "$RAW")" | security -i 2>&1 || true\n'
    )
    result = _run_bash(script, {"RAW": raw}, tmp_path)
    assert f"SecKeychainCopySettings {raw}:" in result.stdout, result.stdout


# --------------------------------------------------------------------------------------------
# ci.yml (wave-2 changes, rule 92)
# --------------------------------------------------------------------------------------------


def test_ci_first_test_step_selects_tests_packaging(ci: dict[str, Any]) -> None:
    body = step(ci, "test", "Run tests (core, services, fixtures, system)")["run"]
    words = shell_words(body.replace("\n", " "))
    assert words[:9] == [
        "uv",
        "run",
        "pytest",
        "tests/core",
        "tests/services",
        "tests/fixturegen",
        "tests/system",
        "tests/packaging",
        "tests/test_*.py",
    ]


def test_ci_runners(ci: dict[str, Any]) -> None:
    assert job(ci, "lint")["runs-on"] == "ubuntu-24.04"
    matrix = job(ci, "test")["strategy"]["matrix"]
    assert matrix["os"] == ["ubuntu-24.04", "windows-latest", "macos-latest"]
    assert matrix["experimental"] == [False]
    for where, text in _walk_strings(ci):
        assert "ubuntu-latest" not in text, where


@pytest.mark.parametrize(
    ("event", "jobs", "legs"),
    [
        (PR_UNLABELLED, {"lint", "test", "memory-cap"}, 3),
        (PUSH_MAIN, {"lint", "test", "memory-cap", "memory"}, 4),
        (
            DISPATCH,
            {"lint", "test", "memory-cap", "memory", "perf-m4", "perf-m5a", "perf-m5b"},
            4,
        ),
    ],
    ids=lambda value: value.label if isinstance(value, Event) else None,
)
def test_ci_jobs_per_event(ci: dict[str, Any], event: Event, jobs: set[str], legs: int) -> None:
    """Rule 92: the Intel leg and the ``memory`` job never run on pull requests (12.0's table)."""
    context = Context(event).base()
    running = {job_id for job_id, body in ci["jobs"].items() if condition(body.get("if"), context)}
    assert running == jobs
    matrix = job(ci, "test")["strategy"]["matrix"]
    include = render(matrix["include"], context)
    assert isinstance(include, list)
    assert len(matrix["os"]) * len(matrix["experimental"]) + len(include) == legs
    if legs == 4:
        assert include == [{"os": "macos-15-intel", "experimental": True}]
    assert "macos-15-intel" not in matrix["os"]


@pytest.mark.parametrize(("experimental", "minutes"), [(False, 60), (True, 120)])
def test_ci_test_leg_timeouts(ci: dict[str, Any], experimental: bool, minutes: int) -> None:
    """The three standard legs get 60 minutes; the Intel leg (experimental) 120, since it ran
    out of 60 in the core tests (CI run 17)."""
    context = {**Context(PUSH_MAIN).base(), "matrix": {"experimental": experimental}}
    assert render(job(ci, "test")["timeout-minutes"], context) == minutes


SETTLE_STEP: Final = "Wait for the runner to settle"


def test_ci_memory_session_waits_for_the_macos_runner(ci: dict[str, Any]) -> None:
    """CI runs 17 and 21: the macOS session started on a runner still busy (load 48-55) and
    missed the gap limit. The wait comes right before the session, on macOS only, and its
    settings are the ones the comment states (load 4, every 15 s, 600 s at most)."""
    names = [item.get("name") for item in job(ci, "memory")["steps"]]
    assert names.index(SETTLE_STEP) + 1 == names.index("Memory session")
    item = step(ci, "memory", SETTLE_STEP)
    assert item["env"] == {"SETTLE_LOAD": "4", "SETTLE_EVERY_S": "15", "SETTLE_MAX_S": "600"}
    assert "continue-on-error" not in item
    assert "timeout-minutes" not in item
    for os_name, expected in (("macOS", True), ("Windows", False), ("Linux", False)):
        context = {**Context(PUSH_MAIN).base(), "runner": {"os": os_name}}
        assert runs(item, context) is expected, os_name


def _settle(
    ci: dict[str, Any], tmp_path: Path, loads: Sequence[str] | None, every: int, most: int
) -> tuple[subprocess.CompletedProcess[str], list[str]]:
    """Run the wait with a fake ``sysctl`` (``loads`` one reading per call, ``None``: it fails)
    and a ``sleep`` that only records its argument, under GitHub's ``bash -eo pipefail``."""
    shim = tmp_path / "bin"
    shim.mkdir()
    readings = tmp_path / "loads.txt"
    calls = tmp_path / "calls.txt"
    sleeps = tmp_path / "sleeps.txt"
    readings.write_text("".join(f"{line}\n" for line in loads or ()), encoding="utf-8")
    calls.write_text("0\n", encoding="utf-8")
    sleeps.write_text("", encoding="utf-8")
    sysctl = (
        "#!/bin/sh\n"
        '[ "$*" = "-n vm.loadavg" ] || exit 2\n'
        + ("exit 1\n" if loads is None else "")
        + f'n=$(($(cat "{calls}") + 1)); echo "$n" > "{calls}"\n'
        f'sed -n "${{n}}p" "{readings}"\n'
    )
    for name, text in (("sysctl", sysctl), ("sleep", f'#!/bin/sh\necho "$1" >> "{sleeps}"\n')):
        (shim / name).write_text(text, encoding="utf-8")
        (shim / name).chmod(0o755)
    body = "set -eo pipefail\n" + step(ci, "memory", SETTLE_STEP)["run"]
    env = {"SETTLE_LOAD": "4", "SETTLE_EVERY_S": str(every), "SETTLE_MAX_S": str(most)}
    result = _run_bash(body, env, tmp_path, extra_path=shim)
    return result, sleeps.read_text(encoding="utf-8").split()


def test_the_settle_wait_stops_once_the_load_is_low(ci: dict[str, Any], tmp_path: Path) -> None:
    loads = ["{ 55.63 38.07 16.37 }", "{ 20.10 30.00 16.00 }", "{ 4.00 25.00 15.90 }"]
    result, sleeps = _settle(ci, tmp_path, loads, every=15, most=600)
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.splitlines() == [
        "Load average (1, 5, 15 minutes): 55.63 38.07 16.37 after 0 s",
        "Load average (1, 5, 15 minutes): 20.10 30.00 16.00 after 15 s",
        "Load average (1, 5, 15 minutes): 4.00 25.00 15.90 after 30 s",
        "The runner has settled.",
    ]
    assert sleeps == ["15", "15"]


def test_the_settle_wait_gives_up_after_its_maximum(ci: dict[str, Any], tmp_path: Path) -> None:
    result, sleeps = _settle(ci, tmp_path, ["{ 30.00 30.00 30.00 }"] * 10, every=15, most=45)
    assert result.returncode == 0, result.stdout + result.stderr
    lines = result.stdout.splitlines()
    assert [line.rsplit(" after ", 1)[1] for line in lines[:-1]] == ["0 s", "15 s", "30 s", "45 s"]
    assert lines[-1] == (
        "::notice title=Runner load::The 1-minute load is still over 4 after 45 s;"
        " the session starts anyway."
    )
    assert sleeps == ["15", "15", "15"]


def test_the_settle_wait_never_fails_the_job(ci: dict[str, Any], tmp_path: Path) -> None:
    result, sleeps = _settle(ci, tmp_path, None, every=15, most=600)
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.splitlines() == [
        "::warning title=Runner load::sysctl gave no load average; the session starts now."
    ]
    assert sleeps == []


CRASH_STEP: Final = "Upload macOS crash reports"


@pytest.mark.parametrize(
    ("job_id", "after"),
    [("test", "Upload test results"), ("memory", "Upload the session results")],
)
def test_a_failed_macos_job_uploads_its_crash_reports(
    ci: dict[str, Any], job_id: str, after: str
) -> None:
    """CI run 27: the memory session's child died of a bus error in a plot paint on macOS, and
    only its Python stack reached the log. A failed macOS leg of the test and memory jobs
    uploads ReportCrash's reports right after its results (none written: no artifact, no
    failure), under a name no other job of the run uses."""
    names = [item.get("name") for item in job(ci, job_id)["steps"]]
    assert names.index(CRASH_STEP) == names.index(after) + 1
    item = step(ci, job_id, CRASH_STEP)
    assert item["uses"] == "actions/upload-artifact@v7"
    assert item["with"] == {
        "name": f"crash-reports-{job_id}-${{{{ matrix.os }}}}",
        "path": "~/Library/Logs/DiagnosticReports/*.ips",
        "if-no-files-found": "ignore",
        "retention-days": 14,
    }
    base = Context(PUSH_MAIN).base()
    for failed, os_name, expected in (
        (True, "macOS", True),
        (False, "macOS", False),
        (True, "Linux", False),
        (True, "Windows", False),
    ):
        functions = {**base["functions"], "failure": lambda failed=failed: failed}
        context = {**base, "runner": {"os": os_name}, "functions": functions}
        assert runs(item, context) is expected, (failed, os_name)


def test_ci_triggers_unchanged(ci: dict[str, Any]) -> None:
    assert triggers(ci) == {
        "push": {"branches": ["main"]},
        "pull_request": None,
        "workflow_dispatch": None,
    }
    assert job(ci, "memory")["if"] == "github.event_name != 'pull_request'"
