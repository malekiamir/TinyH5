"""Gate 2 (b) of Milestone 6 (contract section 9, 4.7-4.10, 5.6, rules 81, 82, 85, 92): the two
workflows, read the way GitHub reads them.

Both files are parsed with Ruby's YAML (Psych, as 8.1 asks). A small evaluator of GitHub's
expression language, written here independently of ``test_workflows.py``, then plays the events
that matter (a ``v*`` tag, manual runs with and without ``sign``, pull requests with and without
the ``release`` label) and the secret set-ups, and checks what actually happens:

* every script call in ``release.yml`` uses only flags its ``--help`` lists (and 4.7's table),
  runs through ``uv run --no-sync python`` where 4.9 says so (``python3`` where it says so) after
  the step that syncs that environment, and is accepted by the real command line: each
  ``build_release.py`` call with ``--dry-run`` writes the installer ``smoke_release.py`` then
  tests, and each ``smoke_release.py`` call reaches the OS module with the intended arguments;
* artifact, installer and report names match ``ship.meta`` for the four targets, and no two
  smoke steps of a job write the same report into the same uploaded folder;
* the secret names are exactly 4.10's, each reaches only its own steps' ``env:``, no secret value
  reaches any step of a run that does not sign, each signing step has its ``HAS_*`` guard (with
  the signing-run expression) and each skip prints exactly the 5.6 notice (bash bodies run);
* every ``uses:`` is 4.9's full commit SHA with its tag comment, the container 4.9's digest;
* rule 92: the ``release`` label gate, the jobs skipped with ``version``, the retention
  expression, ``compression-level: 0``, ``ci.yml``'s Intel leg and ``memory`` job off pull
  requests; the summary step works on download-artifact's one-folder-per-artifact layout under
  a bare ``python3 -I -S``.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
import types
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import pytest
from ship import meta, smoke  # tests/packaging/conftest.py puts scripts/ on sys.path

REPO: Final = Path(__file__).resolve().parents[2]
RELEASE_YML: Final = REPO / ".github" / "workflows" / "release.yml"
CI_YML: Final = REPO / ".github" / "workflows" / "ci.yml"
SCRIPTS: Final = REPO / "scripts"

VERSION: Final = meta.project_version()
RUNNER_TEMP: Final = "/home/runner/work/_temp"
IDENTITY: Final = "Developer ID Application: Example Maker (ABCDE12345)"
THUMBPRINT: Final = "0123456789ABCDEF0123456789ABCDEF01234567"

#: 4.9's action pins and the build container (rule 85).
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

#: 4.10: the secrets, their groups, each group's flag and first secret.
SIGNING_RUN_EXPR: Final = (
    "(startsWith(github.ref, 'refs/tags/v') || "
    "(github.event_name == 'workflow_dispatch' && inputs.sign))"
)
GROUPS: Final = {
    "HAS_MACOS_SIGNING": (
        "MACOS_CERTIFICATE_P12_BASE64",
        "MACOS_CERTIFICATE_PASSWORD",
        "MACOS_SIGNING_IDENTITY",
    ),
    "HAS_MACOS_NOTARY": (
        "MACOS_NOTARY_KEY_P8_BASE64",
        "MACOS_NOTARY_KEY_ID",
        "MACOS_NOTARY_ISSUER_ID",
    ),
    "HAS_WINDOWS_SIGNING": (
        "WINDOWS_CERTIFICATE_PFX_BASE64",
        "WINDOWS_CERTIFICATE_PASSWORD",
        "WINDOWS_TIMESTAMP_URL",
    ),
}
SECRETS_4_10: Final = frozenset(name for names in GROUPS.values() for name in names)
#: Rule 81 / 4.10: a password reaches only the import step of its group.
PASSWORDS: Final = {
    "MACOS_CERTIFICATE_PASSWORD": ("macos", "Import the signing certificate"),
    "WINDOWS_CERTIFICATE_PASSWORD": ("windows", "Import the signing certificate"),
}

#: 5.6, written out.
NOTICE_MAC_NOT_SIGNING_RUN: Final = (
    "macOS signing skipped: this run does not sign (only version tags and manual runs with "
    "sign=true do); the app is signed ad hoc."
)
NOTICE_MAC_NO_P12: Final = (
    "macOS signing skipped: the secret MACOS_CERTIFICATE_P12_BASE64 is not set; the app is "
    "signed ad hoc."
)
NOTICE_MAC_NO_NOTARY: Final = (
    "macOS notarization skipped: the secret MACOS_NOTARY_KEY_P8_BASE64 is not set."
)
NOTICE_WIN_NOT_SIGNING_RUN: Final = (
    "Windows signing skipped: this run does not sign (only version tags and manual runs with "
    "sign=true do); the installer is unsigned."
)
NOTICE_WIN_NO_PFX: Final = (
    "Windows signing skipped: the secret WINDOWS_CERTIFICATE_PFX_BASE64 is not set; the "
    "installer is unsigned."
)
ERROR_UNNOTARIZED: Final = (
    "A signed macOS release must be notarized: set MACOS_NOTARY_KEY_P8_BASE64, "
    "MACOS_NOTARY_KEY_ID and MACOS_NOTARY_ISSUER_ID, or remove the signing secrets."
)

#: 4.7's flags (a literal table, as 8.1 asks), besides each script's ``--help``.
FLAGS_4_7: Final = {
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
    "make_fixtures.py": frozenset({"--ci", "--only", "--out"}),
}
UV: Final = ["uv", "run", "--no-sync", "python"]
XVFB: Final = ["xvfb-run", "-a", "-s", "-screen 0 1920x1080x24", "python3"]
BUILD_JOBS: Final = ("macos", "windows", "linux")
JOB_TARGETS: Final = {
    "windows": ("windows-x64",),
    "linux": ("linux-x86_64",),
    "linux-smoke": ("linux-x86_64",),
    "macos": ("macos-arm64", "macos-x86_64"),
}


# =============================================================================================
# loading
# =============================================================================================
def _ruby_load(path: Path) -> dict[str, Any]:
    ruby = shutil.which("ruby")
    if ruby is None:
        pytest.skip("Ruby is not installed: the workflows are parsed with ruby -ryaml (8.1)")
    code = (
        "doc = YAML.safe_load(File.read(ARGV[0], encoding: 'UTF-8'));"
        "STDOUT.write(JSON.generate(doc, ascii_only: true))"
    )
    done = subprocess.run(
        [ruby, "-ryaml", "-rjson", "-e", code, str(path)],
        capture_output=True,
        timeout=120,
        check=False,
    )
    assert done.returncode == 0, done.stderr.decode("utf-8", "replace")
    data = json.loads(done.stdout.decode("ascii"))
    assert isinstance(data, dict)
    return data


@pytest.fixture(scope="module")
def release() -> dict[str, Any]:
    return _ruby_load(RELEASE_YML)


@pytest.fixture(scope="module")
def ci() -> dict[str, Any]:
    return _ruby_load(CI_YML)


def _on(workflow: Mapping[str, Any]) -> dict[str, Any]:
    """YAML 1.1 reads the key ``on`` as ``true``."""
    value = workflow.get("on", workflow.get("true"))
    assert isinstance(value, dict), value
    return value


# =============================================================================================
# an evaluator of GitHub's expression language (the subset these workflows use)
# =============================================================================================
_TOKEN = re.compile(
    r"\s*(?:(?P<str>'(?:[^']|'')*')|(?P<num>\d+(?:\.\d+)?)"
    r"|(?P<op>==|!=|<=|>=|&&|\|\||[!<>().,\[\]*])|(?P<name>[A-Za-z_][A-Za-z0-9_-]*))"
)
_TEMPLATE = re.compile(r"\$\{\{(.*?)\}\}", re.S)


class _Filtered(list[Any]):
    """The value of an object filter (``labels.*``)."""


class _Parser:
    def __init__(self, text: str) -> None:
        self.tokens: list[tuple[str, str]] = []
        text, pos = text.strip(), 0
        while pos < len(text):
            match = _TOKEN.match(text, pos)
            assert match is not None, f"cannot read {text[pos:]!r}"
            assert match.lastgroup is not None
            self.tokens.append((match.lastgroup, match.group(match.lastgroup)))
            pos = match.end()
        self.i = 0

    def _peek(self) -> str | None:
        return self.tokens[self.i][1] if self.i < len(self.tokens) else None

    def _take(self, expected: str | None = None) -> tuple[str, str]:
        assert self.i < len(self.tokens), "the expression ended early"
        token = self.tokens[self.i]
        assert expected is None or token[1] == expected, (token, expected)
        self.i += 1
        return token

    def parse(self) -> Any:
        node = self._or()
        assert self.i == len(self.tokens), f"left over: {self.tokens[self.i :]}"
        return node

    def _or(self) -> Any:
        node = self._and()
        while self._peek() == "||":
            self._take()
            node = ("||", node, self._and())
        return node

    def _and(self) -> Any:
        node = self._cmp()
        while self._peek() == "&&":
            self._take()
            node = ("&&", node, self._cmp())
        return node

    def _cmp(self) -> Any:
        node = self._unary()
        while self._peek() in ("==", "!=", "<", ">", "<=", ">="):
            op = self._take()[1]
            node = (op, node, self._unary())
        return node

    def _unary(self) -> Any:
        if self._peek() == "!":
            self._take()
            return ("!", self._unary())
        return self._postfix()

    def _postfix(self) -> Any:
        node = self._primary()
        while True:
            if self._peek() == ".":
                self._take()
                kind, name = self._take()
                node = ("*", node) if name == "*" else (".", node, name)
                assert name == "*" or kind == "name", name
            elif self._peek() == "[":
                self._take()
                index = self._or()
                self._take("]")
                node = ("[]", node, index)
            else:
                return node

    def _primary(self) -> Any:
        kind, value = self._take()
        if kind == "str":
            return ("lit", value[1:-1].replace("''", "'"))
        if kind == "num":
            return ("lit", float(value))
        if value == "(":
            node = self._or()
            self._take(")")
            return node
        assert kind == "name", value
        low = value.lower()
        if low in ("true", "false"):
            return ("lit", low == "true")
        if low == "null":
            return ("lit", None)
        if self._peek() == "(":
            self._take()
            args: list[Any] = []
            if self._peek() != ")":
                args.append(self._or())
                while self._peek() == ",":
                    self._take()
                    args.append(self._or())
            self._take(")")
            return ("call", low, args)
        return ("ctx", low)


def _kind(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, (int, float)):
        return "num"
    if isinstance(value, str):
        return "str"
    return "obj"


def _num(value: Any) -> float:
    kind = _kind(value)
    if kind == "null":
        return 0.0
    if kind in ("bool", "num"):
        return float(value)
    if kind == "str":
        text = str(value).strip()
        if not text:
            return 0.0
        try:
            return float(int(text, 16)) if text.lower().startswith("0x") else float(text)
        except ValueError:
            return math.nan
    return math.nan


def truthy(value: Any) -> bool:
    kind = _kind(value)
    if kind == "null":
        return False
    if kind == "bool":
        return bool(value)
    if kind == "num":
        return float(value) != 0 and not math.isnan(float(value))
    if kind == "str":
        return str(value) != ""
    return True


def as_text(value: Any) -> str:
    """How GitHub turns a value into text (an ``env`` value, an interpolation)."""
    kind = _kind(value)
    if kind == "null":
        return ""
    if kind == "bool":
        return "true" if value else "false"
    if kind == "num":
        number = float(value)
        return str(int(number)) if number.is_integer() else repr(number)
    if kind == "str":
        return str(value)
    return json.dumps(value)


def _equal(a: Any, b: Any) -> bool:
    ka, kb = _kind(a), _kind(b)
    if ka == kb:
        if ka == "str":
            return bool(str(a).casefold() == str(b).casefold())  # GitHub ignores case
        if ka == "obj":
            return a is b
        return bool(a == b)
    return _num(a) == _num(b)


def _prop(base: Any, name: str) -> Any:
    if isinstance(base, _Filtered):
        return _Filtered(_prop(item, name) for item in base)
    if isinstance(base, dict):
        for key, value in base.items():
            if key.casefold() == name.casefold():
                return value
    return None


def _evaluate(node: Any, ctx: Mapping[str, Any]) -> Any:
    op = node[0]
    if op == "lit":
        return node[1]
    if op == "ctx":
        assert node[1] in ctx, f"unknown context {node[1]!r}"
        return ctx[node[1]]
    if op == ".":
        return _prop(_evaluate(node[1], ctx), node[2])
    if op == "*":
        base = _evaluate(node[1], ctx)
        if isinstance(base, list):
            return _Filtered(base)
        return _Filtered(base.values()) if isinstance(base, dict) else _Filtered()
    if op == "[]":
        base, index = _evaluate(node[1], ctx), _evaluate(node[2], ctx)
        if isinstance(base, list):
            position = int(_num(index))
            return base[position] if 0 <= position < len(base) else None
        return _prop(base, as_text(index))
    if op == "!":
        return not truthy(_evaluate(node[1], ctx))
    if op == "&&":
        left = _evaluate(node[1], ctx)
        return _evaluate(node[2], ctx) if truthy(left) else left
    if op == "||":
        left = _evaluate(node[1], ctx)
        return left if truthy(left) else _evaluate(node[2], ctx)
    if op in ("==", "!="):
        same = _equal(_evaluate(node[1], ctx), _evaluate(node[2], ctx))
        return same if op == "==" else not same
    if op == "call":
        return _call(node[1], [_evaluate(arg, ctx) for arg in node[2]], ctx)
    raise AssertionError(f"operator {op!r} is not used by these workflows")


def _call(name: str, args: list[Any], ctx: Mapping[str, Any]) -> Any:
    if name == "startswith":
        return as_text(args[0]).casefold().startswith(as_text(args[1]).casefold())
    if name == "endswith":
        return as_text(args[0]).casefold().endswith(as_text(args[1]).casefold())
    if name == "contains":
        if isinstance(args[0], list):
            return any(_equal(item, args[1]) for item in args[0])
        return as_text(args[1]).casefold() in as_text(args[0]).casefold()
    if name == "format":
        text = as_text(args[0]).replace("{{", "\0").replace("}}", "\1")
        for index, value in enumerate(args[1:]):
            text = text.replace(f"{{{index}}}", as_text(value))
        return text.replace("\0", "{").replace("\1", "}")
    if name == "fromjson":
        return json.loads(as_text(args[0]))
    if name in ("always", "success"):
        return True
    if name in ("cancelled", "failure"):
        return False
    if name == "hashfiles":
        return ctx.get("__hashfiles__", "f" * 64)
    raise AssertionError(f"function {name!r} is not used by these workflows")


def evaluate(text: str, ctx: Mapping[str, Any]) -> Any:
    return _evaluate(_Parser(text).parse(), ctx)


def _single_template(text: str) -> str | None:
    stripped = text.strip()
    found = list(_TEMPLATE.finditer(stripped))
    if len(found) == 1 and found[0].span() == (0, len(stripped)):
        return found[0].group(1)
    return None


def render(value: Any, ctx: Mapping[str, Any]) -> Any:
    """A YAML value with its ``${{ }}`` templates evaluated."""
    if not isinstance(value, str):
        return value
    inner = _single_template(value)
    if inner is not None:
        return evaluate(inner, ctx)
    return _TEMPLATE.sub(lambda m: as_text(evaluate(m.group(1), ctx)), value)


def condition(value: Any, ctx: Mapping[str, Any]) -> bool:
    """An ``if:`` (bare or in ``${{ }}``); none means run."""
    if value is None:
        return True
    if isinstance(value, bool):
        return value
    inner = _single_template(str(value))
    return truthy(evaluate(inner if inner is not None else str(value), ctx))


# =============================================================================================
# events, secrets and runs
# =============================================================================================
@dataclass(frozen=True)
class Event:
    name: str
    event_name: str
    ref: str
    action: str | None = None
    labels: tuple[str, ...] = ()
    label: str | None = None
    sign: bool | None = None

    @property
    def signing_run(self) -> bool:
        return self.ref.startswith("refs/tags/v") or (
            self.event_name == "workflow_dispatch" and self.sign is True
        )

    def github(self) -> dict[str, Any]:
        event: dict[str, Any] = {}
        if self.event_name == "pull_request":
            event = {
                "action": self.action,
                "pull_request": {"labels": [{"name": name} for name in self.labels]},
            }
            if self.label is not None:
                event["label"] = {"name": self.label}
        return {
            "event_name": self.event_name,
            "ref": self.ref,
            "ref_name": self.ref.rsplit("/", 1)[-1],
            "ref_type": "tag" if self.ref.startswith("refs/tags/") else "branch",
            "run_id": 4242,
            "workspace": "/home/runner/work/TinyH5/TinyH5",
            "event": event,
            "workflow": "Release",
        }

    def inputs(self) -> dict[str, Any]:
        return {} if self.sign is None else {"sign": self.sign}


TAG = Event("tag", "push", f"refs/tags/v{VERSION}")
DISPATCH = Event("dispatch", "workflow_dispatch", "refs/heads/main", sign=False)
DISPATCH_SIGN = Event("dispatch-sign", "workflow_dispatch", "refs/heads/main", sign=True)
PUSH_MAIN = Event("push-main", "push", "refs/heads/main")
PR = "pull_request"
PR_REF = "refs/pull/7/merge"
PR_RELEASE = (
    Event("pr-opened-release", PR, PR_REF, "opened", ("release",)),
    Event("pr-synchronize-release", PR, PR_REF, "synchronize", ("docs", "release")),
    Event("pr-reopened-release", PR, PR_REF, "reopened", ("release",)),
    Event("pr-labeled-release", PR, PR_REF, "labeled", ("release",), "release"),
)
PR_UNLABELLED = (
    Event("pr-opened", PR, PR_REF, "opened"),
    Event("pr-synchronize", PR, PR_REF, "synchronize", ("docs",)),
    Event("pr-reopened", PR, PR_REF, "reopened"),
    Event("pr-labeled-docs", PR, PR_REF, "labeled", ("docs",), "docs"),
)
RELEASE_RUNS = (TAG, DISPATCH, DISPATCH_SIGN, *PR_RELEASE)
NOT_SIGNING_RUNS = (DISPATCH, *PR_RELEASE)
SIGNING_RUNS = (TAG, DISPATCH_SIGN)


def _dummy(name: str) -> str:
    if name == "WINDOWS_TIMESTAMP_URL":  # the tools refuse a value that is not an http(s) URL
        return "https://timestamp.example.invalid/secret-rfc3161"
    return f"<secret {name}>"


def secret_values(present: frozenset[str] = SECRETS_4_10) -> dict[str, str]:
    """Distinct dummy values; an unset secret reads as ``''`` in GitHub's expressions."""
    return {name: (_dummy(name) if name in present else "") for name in SECRETS_4_10}


@dataclass
class Job:
    """One job of one matrix leg for one event: its contexts and env."""

    job_id: str
    spec: dict[str, Any]
    ctx: dict[str, Any]

    @property
    def steps(self) -> list[dict[str, Any]]:
        steps = self.spec.get("steps", [])
        assert isinstance(steps, list)
        return steps

    def step(self, name: str) -> dict[str, Any]:
        found = [step for step in self.steps if step.get("name") == name]
        assert len(found) == 1, f"{self.job_id}: {len(found)} steps named {name!r}"
        return found[0]

    def runs(self, step: Mapping[str, Any]) -> bool:
        return condition(step.get("if"), self.ctx)

    def step_env(self, step: Mapping[str, Any]) -> dict[str, str]:
        raw = step.get("env") or {}
        return {key: as_text(render(value, self.ctx)) for key, value in raw.items()}

    def env(self, step: Mapping[str, Any] | None = None) -> dict[str, str]:
        out = dict(self.ctx["env"])
        if step is not None:
            out.update(self.step_env(step))
        return out


def matrix_legs(spec: Mapping[str, Any], ctx: Mapping[str, Any]) -> list[dict[str, Any]]:
    strategy = spec.get("strategy") or {}
    matrix = strategy.get("matrix")
    if matrix is None:
        return [{}]
    include = render(matrix.get("include", []), ctx)
    axes = {k: v for k, v in matrix.items() if k not in ("include", "exclude")}
    legs: list[dict[str, Any]] = [{}]
    for key, values in axes.items():
        legs = [{**leg, key: value} for leg in legs for value in values]
    if axes == {}:
        legs = []
    for extra in include or []:
        legs.append(dict(extra))
    return legs


def jobs_of(
    workflow: Mapping[str, Any],
    event: Event,
    *,
    secrets: Mapping[str, str] | None = None,
    needs_result: str = "success",
) -> Iterator[Job]:
    """Every job and matrix leg of ``workflow`` with its contexts for ``event``."""
    secrets = secret_values() if secrets is None else dict(secrets)
    base: dict[str, Any] = {
        "github": event.github(),
        "inputs": event.inputs(),
        "secrets": secrets,
        "vars": {},
        "runner": {"temp": RUNNER_TEMP, "os": "Linux"},
        "steps": {},
        "strategy": {},
        "__hashfiles__": "f" * 64,
    }
    wf_env = {
        key: as_text(render(value, {**base, "env": {}, "matrix": {}, "needs": {}}))
        for key, value in (workflow.get("env") or {}).items()
    }
    for job_id, spec in workflow["jobs"].items():
        needs = spec.get("needs", [])
        needs = [needs] if isinstance(needs, str) else list(needs)
        needs_ctx = {
            name: {"result": needs_result, "outputs": {"version": VERSION}} for name in needs
        }
        for leg in matrix_legs(spec, {**base, "env": wf_env, "needs": needs_ctx, "matrix": {}}):
            ctx = {**base, "needs": needs_ctx, "matrix": leg, "env": {}}
            job_env = {key: as_text(render(v, ctx)) for key, v in (spec.get("env") or {}).items()}
            steps = {
                step["id"]: {"outcome": "success", "conclusion": "success", "outputs": {}}
                for step in spec.get("steps", [])
                if "id" in step
            }
            ctx = {**ctx, "env": {**wf_env, **job_env}, "steps": steps}
            yield Job(job_id, spec, ctx)


def release_jobs(release: Mapping[str, Any], event: Event, **kw: Any) -> dict[str, list[Job]]:
    out: dict[str, list[Job]] = {}
    for job in jobs_of(release, event, **kw):
        out.setdefault(job.job_id, []).append(job)
    return out


# =============================================================================================
# script calls
# =============================================================================================
_VAR = re.compile(r"\$(?:\{([A-Za-z_][A-Za-z0-9_]*)\}|([A-Za-z_][A-Za-z0-9_]*))")
_STOP: Final = frozenset({"||", "&&", ";", "|", ">", ">>", "2>&1"})


@dataclass(frozen=True)
class Call:
    job: str
    step: str
    target: str | None  #: the leg's TARGET
    script: str
    prefix: tuple[str, ...]
    args: tuple[str, ...]
    env: Mapping[str, str]

    def value(self, flag: str) -> str | None:
        args = list(self.args)
        return args[args.index(flag) + 1] if flag in args else None


def _expand(line: str, env: Mapping[str, str]) -> str:
    return _VAR.sub(lambda m: env.get(m.group(1) or m.group(2), m.group(0)), line)


def _logical_lines(body: str) -> list[str]:
    lines: list[str] = []
    pending = ""
    for raw in body.splitlines():
        if raw.rstrip().endswith("\\"):
            pending += raw.rstrip()[:-1] + " "
            continue
        lines.append(pending + raw)
        pending = ""
    if pending:
        lines.append(pending)
    return lines


def script_calls(job: Job, extra_env: Mapping[str, str] | None = None) -> list[Call]:
    """Every ``scripts/<name>.py`` call in the job's ``run:`` bodies, with the step's env and
    the build-step secrets of a signing run expanded."""
    calls: list[Call] = []
    for step in job.steps:
        body = step.get("run")
        if not isinstance(body, str) or "scripts/" not in body:
            continue
        env = {"RUNNER_TEMP": RUNNER_TEMP, **job.env(step), **(extra_env or {})}
        for line in _logical_lines(body):
            if not re.search(r"scripts/\w+\.py", line):
                continue
            tokens = shlex.split(_expand(line, env))
            index = next(i for i, t in enumerate(tokens) if re.fullmatch(r"scripts/\w+\.py", t))
            args: list[str] = []
            for token in tokens[index + 1 :]:
                if token in _STOP:
                    break
                args.append(token)
            calls.append(
                Call(
                    job=job.job_id,
                    step=str(step.get("name")),
                    target=job.ctx["env"].get("TARGET"),
                    script=tokens[index].split("/", 1)[1],
                    prefix=tuple(tokens[:index]),
                    args=tuple(args),
                    env=env,
                )
            )
    return calls


def all_calls(release: Mapping[str, Any], event: Event = TAG) -> list[Call]:
    extra = {"MACOS_SIGNING_IDENTITY": IDENTITY, "WINDOWS_CERT_SHA1": THUMBPRINT}
    return [call for job in jobs_of(release, event) for call in script_calls(job, extra_env=extra)]


@dataclass(frozen=True)
class Option:
    takes_value: bool
    choices: frozenset[str] | None


def _help_options(script: str) -> tuple[dict[str, Option], set[str], bool]:
    """Options, required options and whether positionals exist, read from ``--help``."""
    done = subprocess.run(
        [sys.executable, str(SCRIPTS / script), "--help"],
        cwd=REPO,
        capture_output=True,
        text=True,
        encoding="utf-8",
        env={**os.environ, "MallocLargeCache": "0"},
        timeout=120,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    text = done.stdout
    options: dict[str, Option] = {}
    for line in text.splitlines():
        match = re.match(r"^\s{2}(?:-\w, )?(--[\w-]+)(?: (\S+))?(?:\s{2,}|$)", line)
        if match is None:
            continue
        metavar = match.group(2)
        choices = None
        if metavar and metavar.startswith("{"):
            choices = frozenset(metavar.strip("{}").split(","))
        options[match.group(1)] = Option(metavar is not None, choices)
    usage = text.split("\n\n", 1)[0]
    flat = re.sub(r"\[[^\[\]]*(?:\[[^\[\]]*\][^\[\]]*)*\]", " ", usage)
    required = set(re.findall(r"(--[\w-]+)", flat))
    positionals = "positional arguments:" in text
    return options, required, positionals


@pytest.fixture(scope="module")
def helps() -> dict[str, tuple[dict[str, Option], set[str], bool]]:
    return {name: _help_options(name) for name in FLAGS_4_7}


# =============================================================================================
# (b) 1: script calls, flags and interpreters
# =============================================================================================
def test_every_script_call_uses_flags_its_help_lists(
    release: dict[str, Any], helps: dict[str, tuple[dict[str, Option], set[str], bool]]
) -> None:
    calls = all_calls(release)
    assert {c.script for c in calls} == set(FLAGS_4_7), sorted({c.script for c in calls})
    problems: list[str] = []
    for call in calls:
        options, required, _positionals = helps[call.script]
        where = f"{call.job} / {call.step}: {call.script} {shlex.join(call.args)}"
        i = 0
        seen: set[str] = set()
        while i < len(call.args):
            token = call.args[i]
            flag = token.split("=", 1)[0]
            if not flag.startswith("--"):
                problems.append(f"{where}: a positional argument {token!r}")
                i += 1
                continue
            if flag not in options:
                problems.append(f"{where}: {flag} is not in its --help")
            if flag not in FLAGS_4_7[call.script]:
                problems.append(f"{where}: {flag} is not a flag of 4.7")
            seen.add(flag)
            option = options.get(flag)
            if option is not None and option.takes_value and "=" not in token:
                value = call.args[i + 1] if i + 1 < len(call.args) else None
                if value is None or value.startswith("--"):
                    problems.append(f"{where}: {flag} has no value")
                elif option.choices is not None and value not in option.choices:
                    problems.append(f"{where}: {flag} {value!r} is not one of its choices")
                i += 2
                continue
            i += 1
        missing = required - seen
        if missing:
            problems.append(f"{where}: the required {sorted(missing)} are missing")
    assert problems == []


def test_scripts_run_through_the_interpreter_4_9_names(release: dict[str, Any]) -> None:
    """``build_release.py`` and ``make_fixtures.py`` always through ``uv run --no-sync python``;
    ``smoke_release.py`` so in build jobs and as ``python3`` in ``linux-smoke`` and
    ``checksums``; every ``uv run --no-sync`` call after the step that syncs that environment."""
    problems: list[str] = []
    for job in jobs_of(release, TAG):
        names = [str(step.get("name")) for step in job.steps]
        synced = [
            i for i, step in enumerate(job.steps) if "uv sync --locked" in str(step.get("run", ""))
        ]
        for call in script_calls(job, {"MACOS_SIGNING_IDENTITY": IDENTITY}):
            where = f"{call.job} / {call.step}: {call.script}"
            if call.script in ("build_release.py", "make_fixtures.py") or call.job in BUILD_JOBS:
                expected: list[list[str]] = [UV]
            elif call.job == "linux-smoke":
                expected = [["python3"], XVFB]
            else:
                expected = [["python3"]]
            if list(call.prefix) not in expected:
                problems.append(f"{where}: runs as {call.prefix}, expected one of {expected}")
            if list(call.prefix) == UV and (not synced or synced[0] > names.index(call.step)):
                problems.append(f"{where}: uv run --no-sync before the environment is synced")
    assert problems == []
    # 3.9's sync commands for the build environments
    syncs = {
        job.job_id: str(job.step("Sync the build environment")["run"])
        for job in jobs_of(release, TAG)
        if job.job_id in BUILD_JOBS
    }
    assert syncs["windows"] == "uv sync --locked --no-dev --group build"
    assert syncs["linux"] == (
        "uv sync --locked --no-dev --group build --python-platform x86_64-manylinux_2_28"
    )
    for leg in release_jobs(release, TAG)["macos"]:
        step = leg.step("Sync the build environment")
        env = leg.env(step)
        command = _expand(str(step["run"]), env)
        platform = {"arm64": "aarch64-apple-darwin", "x86_64": "x86_64-apple-darwin"}
        assert shlex.split(command) == [
            *["uv", "sync", "--locked", "--no-dev", "--group", "build", "--python-platform"],
            platform[leg.ctx["matrix"]["arch"]],
        ]
        assert env["MACOSX_DEPLOYMENT_TARGET"] == "12.0"


def test_each_step_calls_its_scripts_with_4_9s_options(release: dict[str, Any]) -> None:
    calls = all_calls(release)
    by_step: dict[tuple[str, str, str | None], list[Call]] = {}
    for call in calls:
        by_step.setdefault((call.job, call.step, call.target), []).append(call)

    def only(job: str, step: str, target: str | None) -> Call:
        found = by_step[(job, step, target)]
        assert len(found) == 1, found
        return found[0]

    for target in ("macos-arm64", "macos-x86_64"):
        assert only("macos", "Smoke-test the disk image", target).value("--qt-platform") == (
            "offscreen"
        )
        assert only("macos", "Smoke-test the disk image (cocoa)", target).value(
            "--qt-platform"
        ) == ("cocoa")
        assert "--launchservices" in only("macos", "Check the LaunchServices launch", target).args
        builds = by_step[("macos", "Build the app and the disk image", target)]
        assert sorted(len(c.args) for c in builds) == [6, 8, 9]  # unsigned, signed, notarized
    first = only(
        "windows", "Smoke-test the installer (install, self-test, uninstall)", "windows-x64"
    )
    assert first.value("--qt-platform") == "offscreen,windows"
    every = only("windows", "Smoke-test the all-users install", "windows-x64")
    assert "--all-users" in every.args
    assert every.value("--qt-platform") in (None, "offscreen")
    container = only("linux", "Smoke-test the AppImage (container, glibc 2.28)", "linux-x86_64")
    assert container.value("--qt-platform") in (None, "offscreen")
    plain = only("linux-smoke", "Smoke-test the AppImage (ubuntu-24.04)", "linux-x86_64")
    assert "--ldd" in plain.args
    assert plain.value("--qt-platform") in (None, "offscreen")
    xcb = only("linux-smoke", "Smoke-test the AppImage (xcb, GNOME theme)", "linux-x86_64")
    assert xcb.value("--qt-platform") == "xcb"
    assert xcb.env["XDG_CURRENT_DESKTOP"] == "GNOME"
    assert xcb.env["QT_QPA_PLATFORMTHEME"] == "gtk3"
    assert list(xcb.prefix) == XVFB
    for call in calls:
        if call.script == "make_fixtures.py":
            assert call.args[:3] == ("--ci", "--only", "zoo"), call
        if call.script == "smoke_release.py" and "--summarize" not in call.args:
            assert call.value("--object") == "/filters/zstd", call
            assert call.value("--target") == call.target, call
    summary = only("checksums", "Summarize", None)
    downloaded = release_jobs(release, TAG)["checksums"][0]
    download = downloaded.step("Download the installers")
    assert summary.value("--summarize") == render(download["with"]["path"], downloaded.ctx)
    assert download["with"]["pattern"] == "installer-*"


def test_the_fixture_each_smoke_test_opens_is_the_one_its_job_generates(
    release: dict[str, Any], fixtures: Any
) -> None:
    """``--fixture`` is ``make_fixtures.py --only zoo``'s ``zoo.h5`` in the job's ``--out``,
    and ``--object`` names a dataset of that file."""
    for job in jobs_of(release, TAG):
        calls = script_calls(job, {"MACOS_SIGNING_IDENTITY": IDENTITY})
        made = [c for c in calls if c.script == "make_fixtures.py"]
        smokes = [c for c in calls if c.script == "smoke_release.py" and c.value("--fixture")]
        if not smokes:
            continue
        assert len(made) == 1, job.job_id
        out = made[0].value("--out")
        for call in smokes:
            assert call.value("--fixture") == f"{out}/zoo.h5", call
    import h5py

    path = fixtures.path("zoo", "zoo.h5")
    with h5py.File(path, "r") as handle:
        assert isinstance(handle.get("/filters/zstd"), h5py.Dataset)


# =============================================================================================
# (b) 2: the real command lines accept the calls
# =============================================================================================
def test_each_build_call_is_accepted_and_writes_the_artifact_the_smoke_tests_open(
    release: dict[str, Any], tmp_path: Path
) -> None:
    """Each ``build_release.py`` call (every signing branch) run with ``--dry-run`` exits 0 and
    names ``<out>/<ship.meta.artifact_name>``; the job's smoke tests open that file."""
    for job in jobs_of(release, TAG):
        calls = script_calls(
            job, {"MACOS_SIGNING_IDENTITY": IDENTITY, "WINDOWS_CERT_SHA1": THUMBPRINT}
        )
        builds = [c for c in calls if c.script == "build_release.py"]
        if not builds:
            continue
        target = job.ctx["env"]["TARGET"]
        name = meta.artifact_name(target, VERSION)
        for number, call in enumerate(builds):
            cwd = tmp_path / f"{target}-{number}"
            cwd.mkdir()
            args = [a.replace(RUNNER_TEMP, str(cwd / "runner-temp")) for a in call.args]
            env = {
                **os.environ,
                **{
                    k: v.replace(RUNNER_TEMP, str(cwd / "runner-temp")) for k, v in call.env.items()
                },
                "MallocLargeCache": "0",
            }
            env.pop("GITHUB_REF_TYPE", None)
            done = subprocess.run(
                [sys.executable, str(SCRIPTS / "build_release.py"), *args, "--dry-run"],
                cwd=cwd,
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=120,
                check=False,
            )
            assert done.returncode == 0, (call, done.stdout[-2000:], done.stderr[-2000:])
            out = Path(call.value("--out") or "")
            assert str((cwd / out / name).absolute()) in done.stdout, (call, done.stdout[-1500:])
            assert out.as_posix() == "dist-release"
        smokes = [c for c in calls if c.script == "smoke_release.py"]
        for call in smokes:
            assert call.value("--artifact") == f"dist-release/{name}", call
            assert call.value("--out") == "dist-release", call
        uploads = [s for s in job.steps if str(s.get("uses", "")).startswith("actions/upload")]
        assert [str(s["with"]["path"]) for s in uploads] == ["dist-release/"]


class _FakeSmoke(types.ModuleType):
    """Stands in for ``ship.<os>`` (rule 91 dispatch): records the call, runs nothing."""

    def __init__(self, name: str, *, ldd: bool) -> None:
        super().__init__(name)
        self.calls: list[dict[str, Any]] = []
        record = self.calls

        def smoke_with_ldd(  # noqa: PLR0917  (the OS modules' smoke signature, 4.6.7)
            target: str,
            artifact: Path,
            fixture: Path,
            obj: str,
            out: Path,
            work: Path,
            *,
            platforms: tuple[str, ...] = ("offscreen",),
            all_users: bool = False,
            ldd: bool = False,
        ) -> list[dict[str, object]]:
            record.append(
                {
                    "target": target,
                    "artifact": Path(artifact),
                    "fixture": Path(fixture),
                    "object": obj,
                    "platforms": tuple(platforms),
                    "all_users": all_users,
                    "ldd": ldd,
                }
            )
            raise meta.ShipError("fake smoke: nothing was run")

        def smoke_plain(  # noqa: PLR0917  (the OS modules' smoke signature, 4.6.7)
            target: str,
            artifact: Path,
            fixture: Path,
            obj: str,
            out: Path,
            work: Path,
            *,
            platforms: tuple[str, ...] = ("offscreen",),
            all_users: bool = False,
        ) -> list[dict[str, object]]:
            return smoke_with_ldd(
                target, artifact, fixture, obj, out, work, platforms=platforms, all_users=all_users
            )

        def launchservices_check(artifact: Path, fixture: Path, work: Path) -> str:
            record.append({"launchservices": True, "artifact": Path(artifact)})
            raise meta.ShipError("fake LaunchServices check: nothing was run")

        self.smoke = smoke_with_ldd if ldd else smoke_plain
        self.launchservices_check = launchservices_check


def test_the_real_os_modules_take_what_the_dispatcher_passes() -> None:
    """``smoke_release.py`` calls ``ship.<os>.smoke(target, artifact, fixture, obj, out, work,
    platforms=…, all_users=…[, ldd=…])`` and ``ship.macos.launchservices_check(artifact,
    fixture, work)``: the real W2-B/W2-C modules must bind exactly those."""
    import importlib

    args = ("t", Path("a"), Path("f"), "/o", Path("out"), Path("work"))
    for name in ("macos", "windows", "linux"):
        module = importlib.import_module(f"ship.{name}")
        signature = inspect.signature(module.smoke)
        signature.bind(*args, platforms=("offscreen",), all_users=False)
        if name == "linux":
            signature.bind(*args, platforms=("offscreen",), all_users=False, ldd=True)
    macos = importlib.import_module("ship.macos")
    inspect.signature(macos.launchservices_check).bind(Path("a"), Path("f"), Path("w"))


def test_each_smoke_call_is_accepted_and_reaches_its_os_module(
    release: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fakes = {
        "macos": _FakeSmoke("ship.macos", ldd=False),
        "windows": _FakeSmoke("ship.windows", ldd=False),
        "linux": _FakeSmoke("ship.linux", ldd=True),
    }
    for name, fake in fakes.items():
        monkeypatch.setitem(sys.modules, f"ship.{name}", fake)
    monkeypatch.chdir(tmp_path)
    calls = [c for c in all_calls(release) if c.script == "smoke_release.py"]
    calls = [c for c in calls if "--summarize" not in c.args]
    assert len(calls) == 2 * 3 + 2 + 1 + 2
    for call in calls:
        argv = [a.replace(RUNNER_TEMP, str(tmp_path / "runner-temp")) for a in call.args]
        fake = fakes[meta.target_os(str(call.target))]
        before = len(fake.calls)
        try:
            code = smoke.main(argv)
        except SystemExit as exc:  # argparse's usage error
            pytest.fail(f"{call.job} / {call.step}: usage error {exc.code} for {argv}")
        assert code == 1, (call, code)  # the fake ends the run; usage errors would be 2
        assert len(fake.calls) == before + 1, call
        seen = fake.calls[-1]
        assert seen["artifact"].name == meta.artifact_name(str(call.target), VERSION)
        if "--launchservices" in argv:
            assert seen.get("launchservices") is True
            continue
        platforms = tuple((call.value("--qt-platform") or "offscreen").split(","))
        assert seen["target"] == call.target
        assert seen["object"] == "/filters/zstd"
        assert seen["fixture"].name == "zoo.h5"
        assert seen["platforms"] == platforms
        assert seen["all_users"] is ("--all-users" in argv)
        assert seen["ldd"] is ("--ldd" in argv)


# =============================================================================================
# (b) 3: names
# =============================================================================================
def _uploads(job: Job) -> list[tuple[str, dict[str, Any]]]:
    return [
        (str(render(step["with"]["name"], job.ctx)), step)
        for step in job.steps
        if str(step.get("uses", "")).startswith("actions/upload-artifact@")
    ]


def test_artifact_and_installer_names_match_ship_meta(release: dict[str, Any]) -> None:
    jobs = release_jobs(release, TAG)
    targets = {leg.ctx["env"].get("TARGET") for legs in jobs.values() for leg in legs}
    assert targets - {None} == set(meta.TARGETS)
    for job_id, legs in jobs.items():
        for leg in legs:
            target = leg.ctx["env"].get("TARGET")
            if job_id in JOB_TARGETS:
                assert target in JOB_TARGETS[job_id], (job_id, target)
    uploaded = [name for legs in jobs.values() for leg in legs for name, _ in _uploads(leg)]
    installers = [name for name in uploaded if name.startswith("installer-")]
    assert sorted(installers) == sorted(f"installer-{t}" for t in meta.TARGETS)  # each once
    assert sorted(set(uploaded) - set(installers)) == [
        "release-checksums",
        "smoke-linux-ubuntu-24.04",
    ]
    # linux-smoke downloads the AppImage the linux job uploaded and tests that very file
    plain = jobs["linux-smoke"][0]
    download = plain.step("Download the AppImage")
    assert download["with"]["name"] == "installer-linux-x86_64"
    folder = render(download["with"]["path"], plain.ctx)
    for call in script_calls(plain):
        if call.script == "smoke_release.py":
            assert call.value("--artifact") == f"{folder}/" + meta.artifact_name(
                "linux-x86_64", VERSION
            )
            assert call.value("--out") == "smoke-report"
    assert [str(s["with"]["path"]) for _, s in _uploads(plain)] == ["smoke-report/"]


def test_the_checksum_step_names_every_installer_in_target_order(release: dict[str, Any]) -> None:
    job = release_jobs(release, TAG)["checksums"][0]
    body = str(job.step("Write SHA256SUMS.txt")["run"])
    match = re.search(r"for suffix in ([^;\n]+);", body)
    assert match is not None, body
    names = [f"TinyH5-{VERSION}-{suffix}" for suffix in match.group(1).split()]
    assert names == [meta.artifact_name(t, VERSION) for t in meta.TARGETS]
    assert 'name="TinyH5-$VERSION-$suffix"' in body


@pytest.mark.skipif(
    sys.platform == "win32" or shutil.which("bash") is None or shutil.which("sha256sum") is None,
    reason="runs the step's bash body (POSIX bash and sha256sum)",
)
def test_the_checksum_step_on_download_artifacts_layout(
    release: dict[str, Any], tmp_path: Path
) -> None:
    """download-artifact v8 puts each artifact of a pattern in its own folder: the step still
    writes one ``sha256sum`` line per installer, in target order, with the right hash."""
    job = release_jobs(release, TAG)["checksums"][0]
    step = job.step("Write SHA256SUMS.txt")
    installers = tmp_path / "temp" / "installers"
    expected: list[str] = []
    for index, target in enumerate(meta.TARGETS):
        name = meta.artifact_name(target, VERSION)
        folder = installers / f"installer-{target}"
        folder.mkdir(parents=True)
        data = f"installer {index}".encode()
        (folder / name).write_bytes(data)
        (folder / f"bundle-{target}.json").write_text("{}", encoding="utf-8")
        expected.append(f"{hashlib.sha256(data).hexdigest()}  {name}")
    work = tmp_path / "workspace"
    work.mkdir()
    script = tmp_path / "step.sh"
    script.write_text(str(step["run"]), encoding="utf-8")
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        **job.env(step),
        "RUNNER_TEMP": str(tmp_path / "temp"),
        "BUILDS_OK": "true",
    }
    done = subprocess.run(
        ["bash", "--noprofile", "--norc", "-eo", "pipefail", str(script)],
        cwd=work,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    assert (work / "release" / "SHA256SUMS.txt").read_text().splitlines() == expected


def _fake_reports(root: Path, targets: tuple[str, ...]) -> None:
    for target in targets:
        folder = root / f"installer-{target}"
        folder.mkdir(parents=True)
        bundle = {
            "ok": True,
            "version": VERSION,
            "target": target,
            "installer": meta.artifact_name(target, VERSION),
            "installer_bytes": 41_000_000,
            "bundle_bytes": 140_000_000,
            "files": 357,
            "problems": [],
            "components": [["PySide6", 58_000_000]],
            "pruned": [],
            "tools": {"PyInstaller": "6.22.3"},
            "floor": {"binaries": 84},
        }
        (folder / meta.report_name("bundle", target)).write_text(json.dumps(bundle), "utf-8")
        phases = [{"name": n, "ok": True, "ms": 1.0, "detail": ""} for n in smoke.PHASES]
        report = {"schema": 1, "ok": True, "version": VERSION, "qt_platform": "offscreen"}
        report |= {"phases": phases, "elapsed_ms": 1500.0}
        (folder / meta.report_name("selftest", target)).write_text(json.dumps(report), "utf-8")


def test_the_summary_reads_download_artifacts_layout_under_a_bare_python(
    release: dict[str, Any], tmp_path: Path
) -> None:
    """The ``Summarize`` step's command under ``python3 -I -S`` (no site-packages, rule 80) on
    one folder per artifact: all four targets found; with one missing, it is listed as missing
    and the step still gets its report."""
    job = release_jobs(release, TAG)["checksums"][0]
    (call,) = script_calls(job)
    for present in (meta.TARGETS, meta.TARGETS[:-1]):
        root = tmp_path / f"run-{len(present)}"
        downloaded = root / "temp" / "installers"
        _fake_reports(downloaded, present)
        (root / "workspace").mkdir()
        argv = [a.replace(RUNNER_TEMP, str(root / "temp")) for a in call.args]
        done = subprocess.run(
            [sys.executable, "-I", "-S", str(SCRIPTS / "smoke_release.py"), *argv],
            cwd=root / "workspace",
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=120,
            check=False,
        )
        assert done.returncode == 0, done.stdout + done.stderr
        text = (root / "workspace" / "release" / "release-report.md").read_text("utf-8")
        assert f"reports for {len(present)} of {len(meta.TARGETS)} targets" in text, text
        for target in meta.TARGETS:
            missing = f"| {target} | missing |" in text
            assert missing is (target not in present), (target, text)


def test_no_two_smoke_steps_of_a_job_write_the_same_report(release: dict[str, Any]) -> None:
    """The reports (and PNGs) each smoke step writes into its ``--out`` (``report_label`` and
    ``report_name`` of ``ship.smoke``/``ship.meta``; the macOS smoke adds its ``Apps Ü`` copy
    report when offscreen is requested, 4.6.7) never collide inside one uploaded folder."""
    for job in jobs_of(release, TAG):
        written: dict[tuple[str, str], str] = {}
        for call in script_calls(job, {"MACOS_SIGNING_IDENTITY": IDENTITY}):
            if call.script == "build_release.py":
                names = [meta.artifact_name(str(call.target), VERSION)]
                names.append(meta.report_name("bundle", str(call.target)))
            elif call.script == "smoke_release.py" and "--summarize" not in call.args:
                target = str(call.target)
                if "--launchservices" in call.args:
                    names = [f"launchservices-{target}.txt"]
                else:
                    platforms = (call.value("--qt-platform") or "offscreen").split(",")
                    count = len(platforms) + (
                        1 if target.startswith("macos") and "offscreen" in platforms else 0
                    )
                    labels = [
                        smoke.report_label(i, platforms, all_users="--all-users" in call.args)
                        for i in range(count)
                    ]
                    stems = [meta.report_name("selftest", target, label)[:-5] for label in labels]
                    names = [f"{s}.json" for s in stems] + [f"{s}.png" for s in stems]
                    if "--ldd" in call.args:
                        names.append(f"ldd-{target}.json")
            else:
                continue
            out = str(call.value("--out"))
            for name in names:
                owner = written.get((out, name))
                assert owner in (None, call.step), (
                    f"{job.job_id}: {call.step} and {owner} both write {out}/{name}"
                )
                written[(out, name)] = call.step


# =============================================================================================
# (b) 4: secrets, guards and notices
# =============================================================================================
def _strings(node: Any, path: tuple[str, ...] = ()) -> Iterator[tuple[tuple[str, ...], str]]:
    if isinstance(node, dict):
        for key, value in node.items():
            yield from _strings(value, (*path, str(key)))
    elif isinstance(node, list):
        for index, value in enumerate(node):
            yield from _strings(value, (*path, str(index)))
    elif isinstance(node, str):
        yield path, node


#: A reference to a secret (not the word "secrets." ending a sentence of a message).
_SECRET_REF: Final = re.compile(r"\bsecrets\.[A-Za-z_]")


def test_the_secret_names_are_exactly_4_10s(release: dict[str, Any], ci: dict[str, Any]) -> None:
    used = {
        name
        for _, value in _strings(release)
        for name in re.findall(r"secrets\.([A-Za-z_][A-Za-z0-9_]*)", value)
    }
    assert used == SECRETS_4_10
    assert [path for path, value in _strings(ci) if _SECRET_REF.search(value)] == []
    for workflow in (release, ci):
        for path, value in _strings(workflow):
            if not _SECRET_REF.search(value):
                continue
            # only a job's env (the HAS_* flags) or a step's env (rule 81): never run/with/if
            in_job_env = len(path) == 4 and path[2] == "env"
            in_step_env = len(path) == 6 and path[2] == "steps" and path[4] == "env"
            assert path[0] == "jobs", path
            assert in_job_env or in_step_env, path
            if path[2] == "env":
                assert path[3] in GROUPS, path


def test_each_flag_is_4_10s_expression_and_true_only_when_signing(release: dict[str, Any]) -> None:
    flags_seen: set[str] = set()
    for job_id, spec in release["jobs"].items():
        for flag, value in (spec.get("env") or {}).items():
            if not flag.startswith("HAS_"):
                continue
            first = GROUPS[flag][0]
            expected = f"${{{{ {SIGNING_RUN_EXPR} && secrets.{first} != '' }}}}"
            assert " ".join(str(value).split()) == expected, (job_id, flag, value)
            flags_seen.add(flag)
    assert flags_seen == set(GROUPS)
    for event in (*RELEASE_RUNS,):
        for present in (frozenset(), SECRETS_4_10):
            for job in jobs_of(release, event, secrets=secret_values(present)):
                for flag in GROUPS:
                    if flag in job.ctx["env"]:
                        want = "true" if event.signing_run and present else "false"
                        assert job.ctx["env"][flag] == want, (event.name, job.job_id, flag)
        signing = next(jobs_of(release, event)).ctx["env"]["SIGNING_RUN"]
        assert signing == ("true" if event.signing_run else "false"), event.name


def test_no_secret_value_reaches_a_step_of_a_run_that_does_not_sign(
    release: dict[str, Any],
) -> None:
    """Same-repository pull requests and manual runs without ``sign`` receive every secret but
    never sign (4.10): with all secrets set, no step that runs gets a secret's value."""
    values = secret_values()
    for event in NOT_SIGNING_RUNS:
        for job in jobs_of(release, event, secrets=values):
            for step in job.steps:
                if not job.runs(step):
                    continue
                for key, value in job.step_env(step).items():
                    leaked = [n for n, v in values.items() if v and v in value]
                    assert leaked == [], (event.name, job.job_id, step.get("name"), key)


def test_passwords_reach_only_their_import_step(release: dict[str, Any]) -> None:
    for job_id, spec in release["jobs"].items():
        for step in spec.get("steps", []):
            text = json.dumps(step.get("env") or {})
            for secret, (owner_job, owner_step) in PASSWORDS.items():
                if f"secrets.{secret}" in text:
                    assert (job_id, step.get("name")) == (owner_job, owner_step)


def test_a_signing_run_hands_the_build_its_secrets(release: dict[str, Any]) -> None:
    """With every secret set on a tag, the build steps get the identity, the notary id and
    issuer and the timestamp server; without a timestamp secret the default of 3.11."""
    values = secret_values()
    for job in jobs_of(release, TAG, secrets=values):
        if job.job_id == "macos":
            env = job.step_env(job.step("Build the app and the disk image"))
            assert env["MACOS_SIGNING_IDENTITY"] == values["MACOS_SIGNING_IDENTITY"]
            assert env["MACOS_NOTARY_KEY_ID"] == values["MACOS_NOTARY_KEY_ID"]
            assert env["MACOS_NOTARY_ISSUER_ID"] == values["MACOS_NOTARY_ISSUER_ID"]
        if job.job_id == "windows":
            step = job.step("Build the app and the installer")
            assert job.step_env(step)["WINDOWS_TIMESTAMP_URL"] == values["WINDOWS_TIMESTAMP_URL"]
    without = secret_values(SECRETS_4_10 - {"WINDOWS_TIMESTAMP_URL"})
    (windows,) = release_jobs(release, TAG, secrets=without)["windows"]
    step = windows.step("Build the app and the installer")
    assert windows.step_env(step)["WINDOWS_TIMESTAMP_URL"] == "http://timestamp.digicert.com"


def test_the_ship_tools_read_the_names_the_workflow_sets(release: dict[str, Any]) -> None:
    """W2-B's and W2-C's environment names against W2-D's workflow (gate 2 (b))."""
    import importlib

    macos = importlib.import_module("ship.macos")
    windows = importlib.import_module("ship.windows")
    jobs = release_jobs(release, TAG)
    for leg in jobs["macos"]:
        step = leg.step("Build the app and the disk image")
        env = leg.step_env(step)
        for name in (macos.NOTARY_KEY_FILE_ENV, macos.NOTARY_KEY_ID_ENV, macos.NOTARY_ISSUER_ENV):
            assert name in env, name
        body = str(leg.step("Write the notarization key")["run"])
        match = re.search(r'key="([^"]+)"', body)
        assert match is not None
        assert (
            _expand(match.group(1), {"RUNNER_TEMP": RUNNER_TEMP})
            == (env[macos.NOTARY_KEY_FILE_ENV])
        )
    (win,) = jobs["windows"]
    assert windows.TIMESTAMP_ENV in win.step_env(win.step("Build the app and the installer"))
    assert f"{windows.INNO_VERSION_ENV}=$version" in str(win.step("Check Inno Setup")["run"])
    assert windows.DEFAULT_TIMESTAMP_URL in json.dumps(win.step("Build the app and the installer"))
    imported = str(win.step("Import the signing certificate")["run"])
    assert "WINDOWS_CERT_SHA1=" in imported


def _bash(body: str, env: Mapping[str, str], tmp_path: Path) -> tuple[int, list[str]]:
    script = tmp_path / "body.sh"
    script.write_text(body, encoding="utf-8")
    done = subprocess.run(
        ["bash", "--noprofile", "--norc", "-eo", "pipefail", str(script)],
        env={"PATH": os.environ.get("PATH", "/usr/bin:/bin"), **env},
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    lines = [line for line in done.stdout.splitlines() if line.startswith("::")]
    return done.returncode, lines


SIGNING_STEPS: Final = {
    "macos": {
        "Import the signing certificate": "HAS_MACOS_SIGNING",
        "Write the notarization key": "HAS_MACOS_NOTARY",
    },
    "windows": {"Import the signing certificate": "HAS_WINDOWS_SIGNING"},
}


def test_every_signing_step_is_guarded_by_its_flag(release: dict[str, Any]) -> None:
    for job_id, steps in SIGNING_STEPS.items():
        spec = release["jobs"][job_id]
        for name, flag in steps.items():
            (step,) = [s for s in spec["steps"] if s.get("name") == name]
            assert " ".join(str(step.get("if")).split()) == f"env.{flag} == 'true'", name
            assert flag in spec["env"]


@pytest.mark.skipif(
    sys.platform == "win32" or shutil.which("bash") is None, reason="runs the bash bodies"
)
@pytest.mark.parametrize("event", [TAG, DISPATCH_SIGN, DISPATCH, *PR_RELEASE], ids=lambda e: e.name)
@pytest.mark.parametrize("p12", [False, True], ids=["no-p12", "p12"])
@pytest.mark.parametrize("p8", [False, True], ids=["no-p8", "p8"])
def test_macos_signs_or_prints_exactly_one_notice(
    release: dict[str, Any], tmp_path: Path, event: Event, p12: bool, p8: bool
) -> None:
    present = (
        {name for name in SECRETS_4_10 if name.startswith("MACOS_CERTIFICATE")} if p12 else set()
    )
    if p12:
        present.add("MACOS_SIGNING_IDENTITY")
    if p8:
        present |= set(GROUPS["HAS_MACOS_NOTARY"])
    for job in release_jobs(release, event, secrets=secret_values(frozenset(present)))["macos"]:
        check = job.step("Check the signing configuration")
        imported = job.step("Import the signing certificate")
        notice = job.step("Note that signing is skipped")
        notary = job.step("Write the notarization key")
        assert job.steps.index(check) < job.steps.index(imported)  # fail before any import
        ran = {s["name"] for s in (check, imported, notice, notary) if job.runs(s)}
        messages: list[str] = []
        codes: dict[str, int] = {}
        for step in (check, notice):
            if step["name"] in ran:
                code, lines = _bash(str(step["run"]), job.env(step), tmp_path)
                codes[str(step["name"])] = code
                messages += lines
        signing = event.signing_run
        if not signing:
            assert ran == {"Note that signing is skipped"}, (event.name, ran)
            assert messages == [f"::notice::{NOTICE_MAC_NOT_SIGNING_RUN}"]
        elif not p12 and not p8:
            assert ran == {"Note that signing is skipped"}
            assert messages == [f"::notice::{NOTICE_MAC_NO_P12}"]
        elif p12 and not p8 and event is TAG:
            assert "Check the signing configuration" in ran
            assert messages[0] == f"::error::{ERROR_UNNOTARIZED}"
            assert codes["Check the signing configuration"] == 1
        elif p12 and not p8:
            assert ran == {"Import the signing certificate", "Note that signing is skipped"}
            assert messages == [f"::notice::{NOTICE_MAC_NO_NOTARY}"]
        elif p12 and p8:
            assert ran == {"Import the signing certificate", "Write the notarization key"}
            assert messages == []
        else:  # notarization without signing fails closed in the notary step (rule 82)
            assert ran == {"Note that signing is skipped", "Write the notarization key"}
            assert messages == [f"::notice::{NOTICE_MAC_NO_P12}"]
            code, lines = _bash(str(notary["run"]), job.env(notary), tmp_path)
            assert code != 0, lines
            assert lines, "the notary step failed without an error line"
            assert lines[0].startswith("::error::"), lines


@pytest.mark.skipif(
    sys.platform == "win32" or shutil.which("bash") is None, reason="runs the bash bodies"
)
@pytest.mark.parametrize("event", [TAG, DISPATCH_SIGN, DISPATCH, *PR_RELEASE], ids=lambda e: e.name)
@pytest.mark.parametrize("pfx", [False, True], ids=["no-pfx", "pfx"])
def test_windows_signs_or_prints_exactly_one_notice(
    release: dict[str, Any], tmp_path: Path, event: Event, pfx: bool
) -> None:
    present = frozenset(GROUPS["HAS_WINDOWS_SIGNING"]) if pfx else frozenset()
    (job,) = release_jobs(release, event, secrets=secret_values(present))["windows"]
    imported = job.step("Import the signing certificate")
    notice = job.step("Note that signing is skipped")
    ran = {s["name"] for s in (imported, notice) if job.runs(s)}
    if event.signing_run and pfx:
        assert ran == {"Import the signing certificate"}
        return
    assert ran == {"Note that signing is skipped"}
    code, lines = _bash(str(notice["run"]), job.env(notice), tmp_path)
    expected = NOTICE_WIN_NO_PFX if event.signing_run else NOTICE_WIN_NOT_SIGNING_RUN
    assert (code, lines) == (0, [f"::notice::{expected}"])


# =============================================================================================
# (b) 5: pins
# =============================================================================================
def test_every_action_is_pinned_to_4_9s_commit_and_the_container_to_its_digest(
    release: dict[str, Any],
) -> None:
    lines = RELEASE_YML.read_text(encoding="utf-8").splitlines()
    uses = [
        re.fullmatch(r"\s*(?:-\s+)?uses:\s*(\S+?)@(\S+)(?:\s+#\s*(\S+))?\s*", line)
        for line in lines
        if re.match(r"\s*(?:-\s+)?uses:", line)
    ]
    parsed = [s["uses"] for job in release["jobs"].values() for s in job["steps"] if "uses" in s]
    assert len(uses) == len(parsed) > 0
    used_actions: set[str] = set()
    for match in uses:
        assert match is not None
        action, ref, tag = match.groups()
        assert action in PINS, action
        assert (ref, tag) == PINS[action], (action, ref, tag)
        assert re.fullmatch(r"[0-9a-f]{40}", ref)
        used_actions.add(action)
    assert used_actions == set(PINS)
    for value in parsed:
        action, ref = value.split("@")
        assert ref == PINS[action][0]
    images = [
        (job_id, job["container"]) for job_id, job in release["jobs"].items() if "container" in job
    ]
    assert len(images) == 1
    job_id, container = images[0]
    image = container["image"] if isinstance(container, dict) else container
    assert (job_id, image) == ("linux", CONTAINER)
    image_lines = [line for line in lines if CONTAINER in line]
    assert len(image_lines) == 1, image_lines
    assert image_lines[0].rstrip().endswith(f"# {CONTAINER_TAG}")
    for job in release["jobs"].values():
        for step in job["steps"]:
            if str(step.get("uses", "")).startswith("astral-sh/setup-uv@"):
                assert step["with"]["version"] == "0.8.17"
                assert step["with"]["enable-cache"] is True
                assert step["with"]["cache-dependency-glob"] == "uv.lock"


# =============================================================================================
# (b) 6: rule 92
# =============================================================================================
def test_release_runs_only_on_tags_dispatch_and_labelled_pull_requests(
    release: dict[str, Any],
) -> None:
    on = _on(release)
    assert on["push"] == {"tags": ["v*"]}
    assert set(on["pull_request"]["types"]) == {"opened", "synchronize", "reopened", "labeled"}
    sign = on["workflow_dispatch"]["inputs"]["sign"]
    assert (sign["type"], sign["default"]) == ("boolean", False)
    for event in RELEASE_RUNS:
        version = next(j for j in jobs_of(release, event) if j.job_id == "version")
        assert condition(version.spec.get("if"), version.ctx), f"{event.name} must build"
    for event in PR_UNLABELLED:
        version = next(j for j in jobs_of(release, event) if j.job_id == "version")
        assert not condition(version.spec.get("if"), version.ctx), f"{event.name} must not build"
    # every other job needs `version` (directly or through another job) and is skipped with it
    jobs = release["jobs"]

    def needs(job_id: str) -> set[str]:
        direct = jobs[job_id].get("needs", [])
        direct = {direct} if isinstance(direct, str) else set(direct)
        return direct.union(*(needs(n) for n in direct)) if direct else set()

    for job_id in jobs:
        if job_id == "version":
            continue
        assert "version" in needs(job_id), job_id
        for job in jobs_of(release, PR_UNLABELLED[0], needs_result="skipped"):
            if job.job_id == job_id and "if" in job.spec:
                assert not condition(job.spec["if"], job.ctx), job_id
    checks = next(j for j in jobs_of(release, TAG) if j.job_id == "checksums")
    assert "always()" not in str(checks.spec.get("if"))
    assert condition(checks.spec["if"], checks.ctx)


def test_retention_and_compression_of_every_upload(release: dict[str, Any]) -> None:
    for event, days in ((TAG, 30), (DISPATCH, 3), (PR_RELEASE[0], 3)):
        for job in jobs_of(release, event):
            for name, step in _uploads(job):
                raw = " ".join(str(step["with"]["retention-days"]).split())
                assert raw == "${{ startsWith(github.ref, 'refs/tags/') && 30 || 3 }}", name
                assert _num(render(step["with"]["retention-days"], job.ctx)) == days, name
                if name.startswith("installer-"):
                    assert step["with"]["compression-level"] == 0, name


def test_ci_keeps_the_intel_leg_and_the_memory_job_off_pull_requests(ci: dict[str, Any]) -> None:
    on = _on(ci)
    assert "pull_request" in on
    assert on["push"] == {"branches": ["main"]}
    for event in (*PR_RELEASE, *PR_UNLABELLED, PUSH_MAIN, DISPATCH):
        jobs: dict[str, list[Job]] = {}
        for job in jobs_of(ci, event):
            jobs.setdefault(job.job_id, []).append(job)
        test_legs = [job.ctx["matrix"].get("os") for job in jobs["test"]]
        memory = jobs["memory"][0]
        if event.event_name == "pull_request":
            assert "macos-15-intel" not in test_legs, event.name
            assert not condition(memory.spec.get("if"), memory.ctx), event.name
        else:
            assert "macos-15-intel" in test_legs, event.name
            intel = jobs["test"][test_legs.index("macos-15-intel")]
            assert intel.ctx["matrix"].get("experimental") is True
            assert condition(memory.spec.get("if"), memory.ctx), event.name
        assert {"ubuntu-24.04", "windows-latest", "macos-latest"} <= set(test_legs)
        for job_id, legs in jobs.items():
            for leg in legs:
                runner = render(leg.spec.get("runs-on"), leg.ctx)
                if runner == "macos-15-intel":
                    assert job_id == "test"
                    assert event.event_name != "pull_request"
    for job_id in ("lint", "test"):
        legs = list(jobs_of(ci, PR_RELEASE[0]))
        runners = {render(j.spec["runs-on"], j.ctx) for j in legs if j.job_id == job_id}
        assert "ubuntu-latest" not in runners
        assert job_id != "lint" or runners == {"ubuntu-24.04"}


def test_the_version_job_reads_the_version_the_artifacts_carry(
    release: dict[str, Any], tmp_path: Path
) -> None:
    """``Read the version``'s Python, run on this checkout, outputs ``project_version()``,
    the version every artifact name above is built from."""
    step = next(
        s for s in release["jobs"]["version"]["steps"] if s.get("name") == "Read the version"
    )
    body = str(step["run"])
    match = re.search(r"<<'EOF'\n(.*?)\nEOF", body, re.S)
    assert match is not None, body
    output = tmp_path / "github_output"
    code = match.group(1)
    done = subprocess.run(
        [sys.executable, "-I", "-c", code],
        cwd=REPO,
        env={**os.environ, "GITHUB_OUTPUT": str(output)},
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    assert output.read_text(encoding="utf-8") == f"version={VERSION}\n"
    assert release["jobs"]["version"]["outputs"]["version"] == "${{ steps.read.outputs.version }}"
