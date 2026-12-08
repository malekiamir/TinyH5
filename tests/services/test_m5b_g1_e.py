"""Gate 1 (e) cross test (Milestone 5b contract 9, gate duties after wave 1).

``preferences.cache_dir_problem`` (wave 1-0, pure, any thread) and ``plot_cache.check_cache_dir``
(W1-D, the I/O thread's file-system check) must give **identical texts** for an empty, a
relative and a NUL-holding path (contract 4.2.5, 3.5.3, 5.3: "Enter an absolute folder path.").
The check is adversarial: every route a folder text takes to an answer is compared, not only the
two functions:

* the pure check and the file-system check, with no current root, with a live current root,
  with a root whose folder does not exist yet, and with ``create_parents`` on and off;
* ``job_cache_dir_check`` on a real ``IoContext`` (what the I/O thread runs);
* ``PlotService.check_cache_dir`` through a manual ``IoService`` (what ``cacheDirChecked``
  delivers to the Settings dialog);
* ``Settings.set_cache_dir`` (the store refuses the same texts; ``""`` is its default folder).

Each refused text must leave the file system untouched: a relative path is never created
relative to the process's working folder, no probe file is written, the current root keeps
its contents. Positive controls (absolute folders) prove the matrix is not vacuous.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any, cast

import pytest

from tests.fakes import plot_steps
from tests.fakes.worker import FakeWorker
from tinyh5.core.budget import MemoryBudget
from tinyh5.core.util import MiB
from tinyh5.services import plot_cache, preferences
from tinyh5.services.browse import BrowseService
from tinyh5.services.io_context import IoContext
from tinyh5.services.io_service import IoService
from tinyh5.services.plot_cache import CacheDirCheck, check_cache_dir
from tinyh5.services.plot_jobs import job_cache_dir_check
from tinyh5.services.plot_service import PlotService
from tinyh5.services.ports import WorkerPort
from tinyh5.services.preferences import ABSOLUTE_FOLDER_TEXT, cache_dir_problem
from tinyh5.services.requests import CancelToken, Generations
from tinyh5.services.settings import Settings
from tinyh5.services.statprobe import KeyResult, StatProbe
from tinyh5.services.tasks import TaskRegistry

#: The exact 5.3 text (rule 39): both checks must give it for the three cases.
TEXT = "Enter an absolute folder path."

#: Paths that only look absolute: on Windows from the current drive (``\\``, ``/``) or in a
#: drive's current folder (``C:x``); elsewhere a Windows drive path (``C:\\``).
LOOKS_ABSOLUTE: tuple[str, ...] = (
    ("\\cache", "/cache", "C:cache") if sys.platform == "win32" else ("C:\\cache",)
)
#: The three cases of gate 1 (e), each in several spellings. A path that only looks absolute
#: (:data:`LOOKS_ABSOLUTE`) or does after shell expansion (``~``) is relative here; a leading
#: blank makes a path relative too.
EMPTY: tuple[str, ...] = ("",)
RELATIVE: tuple[str, ...] = (
    "cache",
    "pyramids",
    "./cache",
    "../cache",
    ".",
    "..",
    "a/b/c",
    "~/cache",
    " /leading-blank",
    "\t/leading-tab",
    *LOOKS_ABSOLUTE,
    "Grüße/キャッシュ",
    "rel\udcffundecodable",
    "x" * 5_000,
)
NUL: tuple[str, ...] = (
    "\x00",
    "/\x00",
    "/tmp/a\x00b",
    "/abs/\x00",
    "\x00/abs",
    "rel\x00ative",
    "\x00\x00",
)
CASES: tuple[tuple[str, str], ...] = (
    *(("empty", p) for p in EMPTY),
    *(("relative", p) for p in RELATIVE),
    *(("nul", p) for p in NUL),
)
#: Values that are not text at all (a stored value of the wrong type, a widget's None): both
#: checks treat them as no absolute path either.
NOT_TEXT: tuple[object, ...] = (None, b"/abs", 0, Path("/abs"))


def _case_id(case: tuple[str, str]) -> str:
    kind, path = case
    shown = path.encode("unicode_escape", "backslashreplace").decode("ascii")
    return f"{kind}:{shown[:24]}"


def _tree(root: Path) -> list[str]:
    """Every entry under ``root`` (relative paths, sorted)."""
    return sorted(str(p.relative_to(root)) for p in root.rglob("*"))


def _probes(root: Path) -> list[Path]:
    return [p for p in root.rglob("*") if p.name.startswith(".tinyh5-write-test-")]


def _assert_refused(check: CacheDirCheck, path: object) -> None:
    assert isinstance(check, CacheDirCheck)
    assert check.problem == TEXT, (path, check)
    assert check.ok is False
    assert check.warning is None
    assert check.free_bytes == 0
    assert check.same is False


@pytest.fixture
def sandbox(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An empty working folder (a relative path must never be created in it) next to a live
    current cache root holding one committed-looking file."""
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    root = tmp_path / "cache" / "pyramids"
    root.mkdir(parents=True)
    (root / "keep.tinyh5-cache").write_bytes(b"x")
    return tmp_path


def _roots(sandbox: Path) -> tuple[str | None, ...]:
    return (
        None,
        str(sandbox / "cache" / "pyramids"),
        str(sandbox / "missing" / "pyramids"),  # a root whose folder does not exist (yet)
    )


# ------------------------------------------------------------------------- the shared text
def test_the_shared_text_is_the_exact_5_3_string() -> None:
    assert ABSOLUTE_FOLDER_TEXT == TEXT
    assert preferences.ABSOLUTE_FOLDER_TEXT == TEXT
    # the file-system check uses the same function (one copy of the text, wave 1-0 notes 3.1)
    assert vars(plot_cache)["cache_dir_problem"] is preferences.cache_dir_problem


# ------------------------------------------------------------ the pure and the I/O checks
@pytest.mark.parametrize("case", CASES, ids=_case_id)
def test_both_checks_give_the_same_text(case: tuple[str, str], sandbox: Path) -> None:
    """For every spelling of the three cases, at every current root and with
    ``create_parents`` on and off: the same text from both checks, and nothing on disk
    changes (no folder made relative to the working folder, no probe file, the root kept)."""
    _, path = case
    before = _tree(sandbox)
    pure = cache_dir_problem(path)
    assert pure == TEXT
    for root in _roots(sandbox):
        for create_parents in (True, False):
            check = check_cache_dir(path, root, create_parents=create_parents)
            _assert_refused(check, path)
            assert check.problem == pure
            assert check.path == path  # the text as given (5b 4.2.5: not normalised)
    assert _tree(sandbox) == before
    assert os.listdir(".") == []
    assert _probes(sandbox) == []


@pytest.mark.parametrize("value", NOT_TEXT, ids=repr)
def test_values_that_are_not_text_get_the_same_text(value: object, sandbox: Path) -> None:
    before = _tree(sandbox)
    assert cache_dir_problem(cast(str, value)) == TEXT
    for root in _roots(sandbox):
        check = check_cache_dir(cast(str, value), root)
        _assert_refused(check, value)
        assert check.path == ""
    assert _tree(sandbox) == before


def test_the_absolute_spelling_of_each_case_is_accepted(sandbox: Path) -> None:
    """Positive controls: the absolute counterparts of the relative spellings are no problem
    for the pure check and are accepted (created, probed) by the file-system check, which
    leaves no probe file behind; so the matrix above is not vacuous."""
    for name in ("cache", "a/b/c", "Grüße/キャッシュ", " leading-blank"):
        folder = sandbox / "elsewhere" / name
        text = str(folder)
        assert cache_dir_problem(text) is None
        check = check_cache_dir(text, str(sandbox / "cache" / "pyramids"))
        assert check.ok, check
        assert check.problem is None
        assert check.path == os.path.realpath(text)
        assert folder.is_dir()
    assert _probes(sandbox) == []


# ------------------------------------------------------------------------- the I/O job
@pytest.mark.parametrize("with_root", [False, True], ids=["no-root", "live-root"])
def test_the_io_job_gives_the_same_text(with_root: bool, sandbox: Path) -> None:
    """``job_cache_dir_check`` on a real ``IoContext`` (the I/O thread's job) answers every
    case with the pure check's text."""
    budget = MemoryBudget(64 * MiB)
    root = sandbox / "cache" / "pyramids" if with_root else None
    ctx = IoContext(budget, cache_root=root)
    token = CancelToken(Generations(), ("plot-aux", 0), 0)
    before = _tree(sandbox)
    try:
        for _, path in CASES:
            for create_parents in (True, False):
                check = job_cache_dir_check(ctx, token, path=path, create_parents=create_parents)
                _assert_refused(check, path)
                assert check.problem == cache_dir_problem(path)
        assert _tree(sandbox) == before
        assert os.listdir(".") == []
    finally:
        ctx.close_all()


# ----------------------------------------------------------------- the service's answer
class _NoStatProbe:
    def keys(
        self,
        paths: Sequence[str],
        done: Callable[[dict[str, KeyResult]], None],
        *,
        timeout_s: float | None = None,
    ) -> None:
        del paths, done, timeout_s

    def key_now(self, path: str, timeout_s: float) -> KeyResult:
        del path, timeout_s
        return "timeout"

    def close(self) -> None:
        pass


@pytest.fixture
def service(qapp: Any, sandbox: Path) -> Iterator[tuple[PlotService, IoService, FakeWorker]]:
    del qapp
    budget = MemoryBudget(256 * MiB)
    root = sandbox / "cache" / "pyramids"

    def context() -> IoContext:
        return IoContext(budget, cache_root=root)

    io = IoService(context, mode="manual", check_payloads=True)
    worker = FakeWorker(MemoryBudget(128 * MiB), step_jobs=plot_steps.handlers())
    tasks = TaskRegistry()
    browse = BrowseService(
        io, cast(WorkerPort, worker), tasks, budget, cast(StatProbe, _NoStatProbe())
    )
    settings = Settings(sandbox / "settings.ini")
    plots = PlotService(
        io, cast(WorkerPort, worker), browse, tasks, budget, settings, cache_root=root
    )
    try:
        yield plots, io, worker
    finally:
        plots.shutdown()
        browse.shutdown()
        worker.close()
        assert len(tasks) == 0
        assert budget.used() == 0, budget.snapshot()
        plots.deleteLater()
        browse.deleteLater()
        tasks.deleteLater()


def _run(io: IoService, worker: FakeWorker) -> None:
    while io.run_pending() + worker.run_pending():
        pass


def test_the_plot_service_delivers_the_same_text(
    service: tuple[PlotService, IoService, FakeWorker], sandbox: Path
) -> None:
    """``PlotService.check_cache_dir`` (what the Settings dialog calls) answers every case on
    ``cacheDirChecked`` with the pure check's text, one answer per request (submitted one at
    a time: requests coalesce to the latest path)."""
    plots, io, worker = service
    got: list[CacheDirCheck] = []
    plots.cacheDirChecked.connect(got.append)
    before = _tree(sandbox)
    values: list[object] = [p for _, p in CASES] + list(NOT_TEXT)
    for value in values:
        for create_parents in (True, False):
            plots.check_cache_dir(cast(str, value), create_parents=create_parents)
            _run(io, worker)
            assert len(got) == 1, (value, got)
            _assert_refused(got[0], value)
            assert got[0].problem == cache_dir_problem(cast(str, value))
            got.clear()
    assert _tree(sandbox) == before
    assert os.listdir(".") == []


# ------------------------------------------------------------------------- the stored value
@pytest.mark.parametrize("case", [c for c in CASES if c[0] != "empty"], ids=_case_id)
def test_the_settings_store_refuses_with_the_same_text(
    case: tuple[str, str], sandbox: Path
) -> None:
    """``Settings.set_cache_dir`` refuses a relative or NUL path with the same text and keeps
    the stored folder; ``""`` is the store's "default folder" (4.6), not a refusal."""
    _, path = case
    settings = Settings(sandbox / "store.ini")
    stored = str(sandbox / "chosen")
    settings.set_cache_dir(stored)
    with pytest.raises(ValueError, match=r"^Enter an absolute folder path\.$") as caught:
        settings.set_cache_dir(path)
    assert str(caught.value) == cache_dir_problem(path) == TEXT
    assert settings.cache_dir() == stored
    settings.set_cache_dir("")
    assert settings.cache_dir() == ""
