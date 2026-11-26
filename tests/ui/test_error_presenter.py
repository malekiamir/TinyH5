"""ErrorPresenter: the table of contract 7.5 row by row, the [raise_budget] amount, the
"no Settings in M2" rewrite (4.11, [C10]) and the ErrorState it feeds (8.2); M3's "data"
context and its three raise bands (M3 contract 4.5.5, lead note 13 L-1); M4's "plot" context
(M4 contract 4.5.4, 4.6 "Error" [UX17]) with its title, raise bands and "Plot with a temporary
{size} raise"; Milestone 5a's "image", "export" and "stats" contexts (M5a contract 4.5 #5, gate 1
(f)) with their titles, raise bands and the raise verbs Show, Export and Compute; Milestone 5b's
"search" context (5b contract 4.5 #2, 5.1): its title, "Search Again" as every retry, and no
temporary raise in it at all."""

from __future__ import annotations

import dataclasses
import logging
from dataclasses import fields
from pathlib import Path

import pytest
from PySide6.QtGui import QGuiApplication

from tinyh5.core import sysmem
from tinyh5.core.budget import DECODED_STRINGS, MemoryBudget
from tinyh5.core.cost import OUTPUT_HINT
from tinyh5.core.errors import (
    BUDGET_HINT,
    BrokenLinkError,
    BudgetExceededError,
    ChunkTooLargeError,
    CorruptFileError,
    FileChangedError,
    FileGoneError,
    FileOpenError,
    FilterUnavailableError,
    LinkedFileError,
    NotHDF5Error,
    ObjectNotFoundError,
    ReadTooExpensiveError,
    TinyH5Error,
    UnsupportedDtypeError,
)
from tinyh5.core.filehandle import LocalH5File, open_file
from tinyh5.core.slicer import ReadRequest, Slicer
from tinyh5.core.util import GiB, MiB, fmt_bytes
from tinyh5.services.errorinfo import ErrorInfo, error_info, plain_error
from tinyh5.ui import errors as errors_module
from tinyh5.ui.errors import (
    CLOSE,
    COPY_DETAILS,
    CORRUPT_OPEN_HINT,
    GOTO_PARENT,
    INTERNAL_PRESENTED,
    RAISE_BUDGET,
    RAISE_SHARE,
    RAISE_WARN_SHARE,
    REFRESH,
    REMOVE,
    RESTART_WORKER,
    RETRY,
    UNREACHABLE_KIND,
    ErrorPresenter,
    Presentation,
    budget_raise,
    guarded,
    memory_ceiling_bytes,
    raise_label,
    raise_room,
    raise_warn_room,
    without_settings,
)

CONTEXTS = (
    "file", "object", "attr", "page", "data", "plot", "image", "export", "stats", "search"
)  # fmt: skip


def _info(exc: BaseException, **kwargs: str) -> ErrorInfo:
    """``exc`` raised and converted the way the I/O thread converts it (with a traceback)."""
    try:
        raise exc
    except BaseException as caught:
        return error_info(caught, **kwargs)


def _ids(p: Presentation) -> list[str]:
    return [a for a, _ in p.actions]


def _present(error: ErrorInfo, context: str = "object") -> Presentation:
    return ErrorPresenter.present(error, context=context)  # type: ignore[arg-type]


def _all_text(p: Presentation) -> list[str]:
    values: list[str] = [p.title, p.message, p.hint or "", p.details, p.copy_text, p.icon]
    values += [label for _, label in p.actions]
    return values


def _worker_crashed() -> ErrorInfo:
    return plain_error(
        "WorkerCrashed",
        "The background worker stopped unexpectedly.",
        hint="TinyH5 restarted it. Try again.",
    )


def _worker_unavailable() -> ErrorInfo:
    return plain_error(
        "WorkerUnavailable",
        "Background work stopped: very large groups cannot be counted, searched or listed past "
        "their first links.",
        hint="Restart it, or reopen the file.",
    )


def _budget_refusal(needed: int, available: int, *, hint: str | None = None) -> ErrorInfo:
    return _info(BudgetExceededError(needed, available, account=DECODED_STRINGS, hint=hint))


def _chunk_error(required: int | None) -> ErrorInfo:
    exc = ChunkTooLargeError(2 * GiB, 512 * MiB)
    exc.required_raise = required
    return _info(exc)


def every_error(tmp_path: Path, ci_fixture_path) -> list[ErrorInfo]:
    """One record per row of the 7.5 table (plus the generic fall-back kinds)."""
    budget = MemoryBudget(64 * MiB)
    records: list[ErrorInfo] = []
    for path in (ci_fixture_path("bad_hdf4.hdf"), tmp_path / "missing.h5"):
        handle = LocalH5File(str(path), budget)
        try:
            handle.open()
        except TinyH5Error as exc:
            records.append(error_info(exc, file_path=str(path)))
        finally:
            handle.close()
    records += [
        _info(CorruptFileError("/d/zoo.h5", where="/groups"), file_path="/d/zoo.h5"),
        _info(FileChangedError("/d/zoo.h5"), file_path="/d/zoo.h5"),
        _info(FileGoneError("/d/zoo.h5"), file_path="/d/zoo.h5"),
        plain_error(UNREACHABLE_KIND, "'zoo.h5' is not responding (slow or network storage)."),
        _info(BrokenLinkError("/links/soft_broken", "/nonexistent", "component not found")),
        _info(LinkedFileError("/vds/missing", "is missing", files=["/d/vds_src_3.h5"])),
        _info(ObjectNotFoundError("/x/y")),
        _info(FilterUnavailableError(32001, "blosc", hint="Install hdf5plugin.")),
        _chunk_error(int(1.5 * GiB)),
        _chunk_error(None),
        _budget_refusal(80 * MiB, int(74.7 * 1_000_000)),
        _budget_refusal(80 * MiB, 10 * MiB, hint=OUTPUT_HINT),
        _info(UnsupportedDtypeError("float128", "no NumPy equivalent on this platform")),
        _info(ReadTooExpensiveError(10 * GiB, GiB)),
        _worker_crashed(),
        _worker_unavailable(),
        _info(ValueError("boom")),
        plain_error("UnreadableAttribute", "cannot convert", detail="cannot convert"),
    ]
    return records


# ------------------------------------------------------------------ table rows (7.5)
def test_not_hdf5_offers_close_and_try_again(ci_fixture_path) -> None:
    path = ci_fixture_path("bad_hdf4.hdf")
    handle = LocalH5File(str(path), MemoryBudget(64 * MiB))
    with pytest.raises(NotHDF5Error) as caught:
        handle.open()
    error = error_info(caught.value, file_path=str(path))
    p = _present(error, "file")
    assert p.title == "Cannot open 'bad_hdf4.hdf'"
    assert p.message == error.user_message
    assert "HDF4" in p.message  # sniff's friendly text
    assert p.actions == ((REMOVE, "Close"), (RETRY, "Try Again"))
    assert p.severity == "error"
    assert p.icon == "error"


def test_file_open_error_keeps_core_message_and_hint(tmp_path: Path) -> None:
    path = tmp_path / "missing.h5"
    handle = LocalH5File(str(path), MemoryBudget(64 * MiB))
    with pytest.raises(FileOpenError) as caught:
        handle.open()
    error = error_info(caught.value, file_path=str(path))
    p = _present(error, "file")
    assert p.title == "Cannot open 'missing.h5'"
    assert p.message == error.user_message
    assert p.hint == error.hint
    assert _ids(p) == [REMOVE, RETRY]


def test_corrupt_file_affects_the_panel_only() -> None:
    p = _present(_info(CorruptFileError("/d/zoo.h5", where="/groups")))
    assert p.title == "Part of this file is damaged"
    assert "damaged or truncated" in p.message
    assert p.hint == "Other objects in the file may still be readable."
    assert p.actions == ((RETRY, "Retry"),)


def test_a_file_that_cannot_be_opened_is_not_told_other_objects_are_readable(
    ci_fixture_path,
) -> None:
    """Core's CorruptFileError hint ("Other objects in the file may still be readable.") is
    for an object in an open file: a failed open has nothing to browse (review)."""
    path = ci_fixture_path("bad_truncated_noopen.h5")
    handle = LocalH5File(str(path), MemoryBudget(64 * MiB))
    with pytest.raises(CorruptFileError) as caught:
        handle.open()
    handle.close()
    error = error_info(caught.value, file_path=str(path))
    assert error.hint == "Other objects in the file may still be readable."  # core's text
    p = _present(error, "file")
    assert p.title == "Cannot open 'bad_truncated_noopen.h5'"
    assert p.hint == CORRUPT_OPEN_HINT
    texts = (p.title, p.message, p.hint or "", p.details, p.copy_text)
    assert not any("may still be readable" in t for t in texts)
    assert p.actions == ((REMOVE, "Close"), (RETRY, "Try Again"))
    own = _info(CorruptFileError("/d/zoo.h5"))  # a hint of its own is kept
    own = dataclasses.replace(own, hint="Run h5clear first.")
    assert _present(own, "file").hint == "Run h5clear first."


def test_file_changed_is_a_warning_with_refresh_and_close() -> None:
    p = _present(_info(FileChangedError("/d/zoo.h5"), file_path="/d/zoo.h5"))
    assert p.severity == "warning"
    assert p.icon == "warning"
    assert p.title == "'zoo.h5' changed on disk"
    assert p.hint == "Use Refresh to read the file again."
    assert p.actions == ((REFRESH, "Refresh File"), (CLOSE, "Close File"))


def test_file_gone_offers_close_only() -> None:
    """A panel cannot stat the path (no stat on the UI thread), so only the window's banner,
    which asks the stat probe, offers Reopen (contract 7.5: "Reopen (if the path exists
    again)")."""
    p = _present(_info(FileGoneError("/d/zoo.h5"), file_path="/d/zoo.h5"))
    assert p.severity == "error"
    assert p.hint == "Close the file. The banner above offers Reopen once the file is back."
    assert p.actions == ((CLOSE, "Close File"),)


def test_unreachable_state_has_its_hint_and_close() -> None:
    p = _present(
        plain_error(UNREACHABLE_KIND, "'zoo.h5' is not responding (slow or network storage).")
    )
    assert p.severity == "warning"
    assert p.message == "'zoo.h5' is not responding (slow or network storage)."
    assert p.hint == "TinyH5 checks again every 5 s."
    assert p.actions == ((CLOSE, "Close File"),)


def test_broken_link_is_not_an_error_state() -> None:
    p = _present(_info(BrokenLinkError("/links/soft_broken", "/nonexistent", "not found")))
    assert p.severity == "warning"
    assert p.icon == "broken_link"
    assert _ids(p) == [COPY_DETAILS]


def test_linked_file_error_keeps_core_message_and_retries() -> None:
    error = _info(LinkedFileError("/vds/missing", "is missing", files=["/d/vds_src_3.h5"]))
    p = _present(error)
    assert p.message == error.user_message
    assert "vds_src_3.h5" in p.message
    assert p.hint == error.hint
    assert _ids(p) == [RETRY]


def test_object_not_found_goes_to_the_enclosing_group() -> None:
    p = _present(_info(ObjectNotFoundError("/x/y")))
    assert p.message == "Nothing exists at '/x/y' in this file."
    assert p.actions == ((GOTO_PARENT, "Go to Enclosing Group"),)


def test_filter_unavailable_is_a_warning_with_install_hint() -> None:
    p = _present(_info(FilterUnavailableError(32001, "blosc", hint="Install hdf5plugin.")))
    assert p.severity == "warning"
    assert p.message == (
        "Filter 32001 (blosc) is not available, so this dataset's values cannot be decoded."
    )
    assert p.hint == "Install hdf5plugin."
    assert _ids(p) == [COPY_DETAILS]


def test_chunk_too_large_offers_the_required_raise() -> None:
    p = _present(_chunk_error(int(1.5 * GiB)))
    assert p.title == "Chunk too large for memory budget"
    assert p.message == "Chunk too large for memory budget (2.0 GB chunk, 512 MB budget)"
    assert p.actions == (
        (RAISE_BUDGET, f"Read with a temporary {fmt_bytes(int(1.5 * GiB))} raise"),
    )
    without = _present(_chunk_error(None))
    assert RAISE_BUDGET not in _ids(without)


def test_budget_refusal_in_attr_context_offers_needed_minus_available() -> None:
    """An 80 MiB attribute refused with 74.7 MB free had required_raise None [C10]: the raise
    is needed - available rounded up to 1 MiB."""
    needed, available = 80 * MiB, int(74.7 * 1_000_000)
    error = _budget_refusal(needed, available)
    assert error.get("required_raise") is None
    expected = -(-(needed - available) // MiB) * MiB
    assert budget_raise(error) == expected
    p = _present(error, "attr")
    assert p.actions == ((RAISE_BUDGET, raise_label(expected)),)
    assert p.actions[0][1] == f"Read with a temporary {fmt_bytes(expected)} raise"
    assert p.hint == "Close files you are not using, or read it once with a temporary budget raise."


@pytest.mark.parametrize("context", ["object", "page", "file"])
def test_budget_refusal_elsewhere_retries_and_drops_the_settings_ending(context: str) -> None:
    p = _present(_budget_refusal(80 * MiB, 10 * MiB), context)
    assert RAISE_BUDGET not in _ids(p)
    if context != "file":
        assert p.actions == ((RETRY, "Retry"),)
        assert p.hint == "Close files you are not using."


def test_unsupported_dtype_copies_details() -> None:
    p = _present(_info(UnsupportedDtypeError("float128", "no NumPy equivalent")), "attr")
    assert p.message.startswith("Values of type float128 cannot be displayed")
    assert _ids(p) == [COPY_DETAILS]


def test_worker_crashed_retries() -> None:
    p = _present(_worker_crashed())
    assert p.message == "The background worker stopped unexpectedly."
    assert p.hint == "TinyH5 restarted it. Try again."
    assert p.actions == ((RETRY, "Retry"),)


def test_worker_unavailable_restarts_the_worker() -> None:
    p = _present(_worker_unavailable(), "page")
    assert p.message.startswith("Background work stopped")
    assert p.hint == "Restart it, or reopen the file."
    assert p.actions == ((RESTART_WORKER, "Restart Background Worker"),)


def test_internal_error_keeps_the_app_going() -> None:
    error = _info(ValueError("boom"))
    assert error.internal
    p = _present(error)
    assert p.message == INTERNAL_PRESENTED
    assert p.message == "TinyH5 hit an internal error. The rest of the app keeps working."
    assert _ids(p) == [COPY_DETAILS]
    assert "ValueError: boom" in p.details
    file_p = _present(error, "file")
    assert _ids(file_p) == [REMOVE, RETRY, COPY_DETAILS]


def test_unknown_kinds_get_a_context_title_and_retry() -> None:
    error = _info(ReadTooExpensiveError(10 * GiB, GiB))
    assert _present(error, "object").title == "Cannot read this object"
    assert _present(error, "page").title == "Cannot list the links of this group"
    assert _present(error, "attr").title == "Cannot read this attribute"
    assert _ids(_present(error)) == [RETRY]


def test_unreadable_attribute_record_copies_its_full_text() -> None:
    error = plain_error("UnreadableAttribute", "cannot convert", detail="cannot convert")
    p = _present(error, "attr")
    assert p.title == "Cannot read this attribute"
    assert p.copy_text == error.full_text()
    assert _ids(p) == [COPY_DETAILS]


# ------------------------------------------------------------------ cross-cutting rules
def test_details_hold_the_traceback_and_copy_holds_full_text() -> None:
    error = _info(CorruptFileError("/d/zoo.h5"))
    p = _present(error)
    assert error.technical.strip()
    assert error.technical.rstrip("\n") in p.details
    assert p.copy_text == error.full_text()


def test_no_presented_field_mentions_settings(tmp_path: Path, ci_fixture_path) -> None:
    """Contract 4.11 / [C10]: the Settings dialog is M5, so no field of any presentation of
    7.5 names it, in any context."""
    records = every_error(tmp_path, ci_fixture_path)
    assert any("Settings" in (r.hint or "") for r in records)  # the rewrite is exercised
    for record in records:
        for context in CONTEXTS:
            p = _present(record, context)
            for f in fields(p):
                value = getattr(p, f.name)
                texts = (
                    [label for pair in value for label in pair]
                    if f.name == "actions"
                    else [str(value)]
                )
                for text in texts:
                    assert "Settings" not in text, (record.kind, context, f.name, text)


@pytest.mark.parametrize(
    ("hint", "offers", "expected"),
    [
        (
            BUDGET_HINT,
            True,
            "Close files you are not using, or read it once with a temporary budget raise.",
        ),
        (BUDGET_HINT, False, "Close files you are not using."),
        (OUTPUT_HINT, False, "Select fewer rows or columns."),
        (
            (
                "HDF5 keeps each one it reads open (about 1 MB each). Close files you are not "
                "using, or raise the memory budget in\n Settings."
            ),
            False,
            "HDF5 keeps each one it reads open (about 1 MB each). Close files you are not using.",
        ),
        ("Open Settings to change it. Then retry.", False, "Then retry."),
        ("Nothing to rewrite.", True, "Nothing to rewrite."),
    ],
)
def test_without_settings_rewrites(hint: str, offers: bool, expected: str) -> None:
    assert without_settings(hint, offers_raise=offers) == expected


def test_budget_raise_rules() -> None:
    assert budget_raise(_budget_refusal(10 * MiB + 1, 0)) == 11 * MiB
    assert budget_raise(_budget_refusal(5, 5)) is None
    assert budget_raise(plain_error("BudgetExceededError", "x")) is None
    chunk = _chunk_error(3 * MiB + 7)
    assert budget_raise(chunk) == 4 * MiB


def test_every_context_is_known_and_others_are_refused() -> None:
    error = _worker_crashed()
    for context in CONTEXTS:
        assert isinstance(_present(error, context), Presentation)
    with pytest.raises(ValueError, match="unknown error context"):
        _present(error, "dialog")


# ------------------------------------------------------------------ with ErrorState (gui)
@pytest.mark.gui
def test_error_state_shows_details_and_copies_full_text(qtbot, icons_theme) -> None:
    from tinyh5.ui.widgets.states import ErrorState

    error = _info(FileChangedError("/d/zoo.h5"), file_path="/d/zoo.h5")
    p = _present(error)
    state = ErrorState(icons=icons_theme.icons, theme=icons_theme.theme)
    qtbot.addWidget(state)
    state.set_presentation(p)
    assert [b.text() for b in state.action_buttons()] == ["Refresh File", "Close File"]
    assert not state.details_visible()
    state.set_details_visible(True)
    assert state.details_widget().toPlainText() == p.details
    state.copy()
    assert QGuiApplication.clipboard().text() == error.full_text()


# ------------------------------------------------------------------ guarded
class _Owner:
    calls = 0

    @guarded
    def slot(self, value: int) -> int:
        self.calls += 1
        if value < 0:
            raise RuntimeError("negative")
        return value * 2


@pytest.mark.allow_logged_errors
def test_guarded_logs_once_and_returns_none(caplog: pytest.LogCaptureFixture) -> None:
    owner = _Owner()
    assert owner.slot(2) == 4
    with caplog.at_level(logging.ERROR, logger="tinyh5.ui"):
        assert owner.slot(-1) is None
        assert owner.slot(-1) is None
    records = [r for r in caplog.records if "_Owner.slot" in r.getMessage()]
    assert len(records) == 1  # once per (class, method) for the whole session
    assert owner.calls == 3


def test_titles_name_the_file_for_posix_and_windows_paths() -> None:
    for path, name in (
        ("/data/runs/zoo.h5", "zoo.h5"),
        ("C:\\data\\runs\\zoo.h5", "zoo.h5"),
        ("/data/données é 数据.h5", "données é 数据.h5"),
    ):
        error = _info(FileChangedError(path), file_path=path)
        assert _present(error).title == f"'{name}' changed on disk"
    unnamed = plain_error("FileOpenError", "Cannot open it.")
    assert _present(unnamed, "file").title == "Cannot open 'the file'"


# ------------------------------------------------------------------ M3: the "data" context
BUDGET_512 = 512 * MiB


def _bigchunk_2g_refusal(ci_fixture_path) -> ErrorInfo:
    """The real refusal of ``/bigchunk_2g`` at a 512 MiB budget (UX5): never decoded."""
    budget = MemoryBudget(BUDGET_512)
    handle = open_file(str(ci_fixture_path("huge_sparse.h5")), budget)
    slicer = Slicer(budget)
    try:
        with pytest.raises(ChunkTooLargeError) as caught:
            slicer.read(handle, ReadRequest("/bigchunk_2g", selection=(slice(0, 40), slice(0, 12))))
        return error_info(caught.value)
    finally:
        slicer.close()
        handle.close()


def _present_data(error: ErrorInfo, ceiling: int, monkeypatch: pytest.MonkeyPatch) -> Presentation:
    """What the grid's panel shows on a computer with ``ceiling`` bytes of memory."""
    monkeypatch.setattr(sysmem, "memory_ceiling_bytes", lambda: ceiling)
    return ErrorPresenter.present(
        error,
        context="data",
        raise_room=raise_room(BUDGET_512, memory_ceiling_bytes()),
        raise_warn_room=raise_warn_room(BUDGET_512, memory_ceiling_bytes()),
    )


def test_raise_room_formulas() -> None:
    assert RAISE_SHARE == 0.9
    assert RAISE_WARN_SHARE == 0.75
    assert raise_room(BUDGET_512, 8 * GiB) == int(0.9 * 8 * GiB) - BUDGET_512
    assert raise_warn_room(BUDGET_512, 8 * GiB) == int(0.75 * 8 * GiB) - BUDGET_512
    assert raise_room(8 * GiB, 4 * GiB) == 0  # never negative
    assert raise_warn_room(8 * GiB, 4 * GiB) == 0


def test_data_context_has_its_generic_title() -> None:
    p = _present(_info(ReadTooExpensiveError(10 * GiB, GiB)), "data")
    assert p.title == "Cannot read these values"
    assert _ids(p) == [RETRY]
    # the M2 rows hold in the data context (4.6: filter, changed and gone files)
    assert _present(_info(FilterUnavailableError(32767, "mystery")), "data").title == (
        "Filter not available"
    )
    changed = _present(_info(FileChangedError("/d/zoo.h5"), file_path="/d/zoo.h5"), "data")
    assert changed.actions == ((REFRESH, "Refresh File"), (CLOSE, "Close File"))
    unsupported = _info(UnsupportedDtypeError("float128", "no NumPy equivalent"))
    assert _present(unsupported, "data").title == "Values cannot be displayed"


def test_band_1_offers_the_raise(ci_fixture_path, monkeypatch: pytest.MonkeyPatch) -> None:
    """8 GiB computer, 512 MiB budget: the 3.5 GB raise ends at 4.0 GB, below 75 % (4.6)."""
    error = _bigchunk_2g_refusal(ci_fixture_path)
    p = _present_data(error, 8 * GiB, monkeypatch)
    assert p.title == "Chunk too large for memory budget"
    assert p.message == "Chunk too large for memory budget (2.0 GB chunk, 512 MB budget)"
    assert p.actions == ((RAISE_BUDGET, "Read with a temporary 3.5 GB raise"),)
    assert p.hint == "Raise the memory budget temporarily to read this dataset."
    assert p.copy_text == error.full_text()
    # without limits (an M2 caller, or no ceiling known) the offer is the same
    assert ErrorPresenter.present(error, context="data").actions == p.actions


def test_band_2_offers_the_raise_with_a_warning(
    ci_fixture_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """5 GiB: budget plus raise lands between 75 % and 90 % of the computer's memory."""
    error = _bigchunk_2g_refusal(ci_fixture_path)
    p = _present_data(error, 5 * GiB, monkeypatch)
    assert p.actions == ((RAISE_BUDGET, "Read with a temporary 3.5 GB raise"),)
    assert p.message == (
        "Chunk too large for memory budget (2.0 GB chunk, 512 MB budget). This raise uses most "
        "of this computer's memory (5.0 GB); other apps may slow down until you stop it."
    )
    assert p.copy_text.startswith(p.message)  # Copy carries what is shown
    # a message that already ends a sentence gains only the warning sentence
    budget_error = _budget_refusal(3500 * MiB, 0)
    q = _present_data(budget_error, 5 * GiB, monkeypatch)
    assert q.title == "Not enough memory budget"
    assert q.message == (
        "This needs 3.4 GB of memory, but only 0 B of the memory budget is free. This raise "
        "uses most of this computer's memory (5.0 GB); other apps may slow down until you "
        "stop it."
    )
    assert _ids(q) == [RAISE_BUDGET]


def test_band_3_explains_instead_of_offering(
    ci_fixture_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """4 GiB: the read would need more than 90 % of the computer's memory (13 L-1)."""
    error = _bigchunk_2g_refusal(ci_fixture_path)
    p = _present_data(error, 4 * GiB, monkeypatch)
    assert p.title == "Chunk too large for memory budget"
    assert p.message == "Chunk too large for memory budget (2.0 GB chunk, 512 MB budget)"
    assert p.hint == "Reading one chunk needs 4.0 GB; this computer has 4.0 GB."
    assert p.actions == ((COPY_DETAILS, "Copy Details"),)
    assert "Reading one chunk needs 4.0 GB; this computer has 4.0 GB." in p.copy_text
    assert "Raise the memory budget temporarily" not in p.copy_text
    # a refusal whose peak nobody recorded still explains itself
    bare = dataclasses.replace(
        plain_error("ChunkTooLargeError", "Chunk too large."), extra=(("required_raise", 9 * GiB),)
    )
    q = _present_data(bare, 4 * GiB, monkeypatch)
    assert q.hint == "Reading one chunk needs more memory than is free; this computer has 4.0 GB."
    assert _ids(q) == [COPY_DETAILS]


def test_band_edges_are_inclusive() -> None:
    error = _chunk_error(int(1.5 * GiB))
    amount = budget_raise(error)
    assert amount is not None
    at_room = ErrorPresenter.present(error, context="data", raise_room=amount)
    assert _ids(at_room) == [RAISE_BUDGET]  # raise <= raise_room: offered
    at_warn = ErrorPresenter.present(error, context="data", raise_warn_room=amount)
    assert at_warn.message == error.user_message  # raise <= raise_warn_room: no warning
    above = ErrorPresenter.present(error, context="data", raise_room=amount - 1)
    assert _ids(above) == [COPY_DETAILS]


def test_budget_refusal_in_data_context_offers_the_raise() -> None:
    error = _budget_refusal(80 * MiB, 10 * MiB)
    p = _present(error, "data")
    assert p.actions == ((RAISE_BUDGET, raise_label(70 * MiB)),)
    assert p.hint == "Close files you are not using, or read it once with a temporary budget raise."
    without_amount = plain_error("BudgetExceededError", "x")
    assert _ids(_present(without_amount, "data")) == [RETRY]


def test_m2_contexts_ignore_the_bands() -> None:
    error = _chunk_error(int(1.5 * GiB))
    for context in ("file", "object", "attr", "page"):
        with_room = ErrorPresenter.present(
            error,
            context=context,
            raise_room=0,
            raise_warn_room=0,
        )
        assert with_room == ErrorPresenter.present(error, context=context)


def test_memory_ceiling_is_looked_up_at_each_call(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sysmem, "memory_ceiling_bytes", lambda: 3 * GiB)
    assert memory_ceiling_bytes() == 3 * GiB
    monkeypatch.setattr(errors_module, "memory_ceiling_bytes", lambda: 6 * GiB)
    error = _chunk_error(int(5.5 * GiB))
    p = ErrorPresenter.present(error, context="data", raise_room=0)
    assert p.hint is not None
    assert p.hint.endswith("this computer has 6.0 GB.")


# ------------------------------------------------------------------ plot context (M4 4.5.4)
def _present_plot(error: ErrorInfo, ceiling: int, monkeypatch: pytest.MonkeyPatch) -> Presentation:
    """What the plot panel shows on a computer with ``ceiling`` bytes of memory."""
    monkeypatch.setattr(sysmem, "memory_ceiling_bytes", lambda: ceiling)
    return ErrorPresenter.present(
        error,
        context="plot",
        raise_room=raise_room(BUDGET_512, memory_ceiling_bytes()),
        raise_warn_room=raise_warn_room(BUDGET_512, memory_ceiling_bytes()),
    )


def test_raise_label_names_the_verb() -> None:
    assert raise_label(80 * MiB) == f"Read with a temporary {fmt_bytes(80 * MiB)} raise"
    assert raise_label(80 * MiB, "Read") == raise_label(80 * MiB)
    assert raise_label(int(3.5 * GiB), verb="Plot") == "Plot with a temporary 3.5 GB raise"


def test_plot_context_has_its_generic_title() -> None:
    p = _present(_info(ReadTooExpensiveError(10 * GiB, GiB)), "plot")
    assert p.title == "Cannot plot these values"
    assert _ids(p) == [RETRY]
    # filter, file-changed and file-gone keep the M2/M3 titles and actions (4.6 "Error")
    assert _present(_info(FilterUnavailableError(32767, "mystery")), "plot").title == (
        "Filter not available"
    )
    changed = _present(_info(FileChangedError("/d/zoo.h5"), file_path="/d/zoo.h5"), "plot")
    assert changed.title == "'zoo.h5' changed on disk"
    assert changed.actions == ((REFRESH, "Refresh File"), (CLOSE, "Close File"))
    gone = _present(_info(FileGoneError("/d/zoo.h5"), file_path="/d/zoo.h5"), "plot")
    assert gone.title == "'zoo.h5' is no longer there"
    assert gone.actions == ((CLOSE, "Close File"),)
    unsupported = _info(UnsupportedDtypeError("float128", "no NumPy equivalent"))
    assert _present(unsupported, "plot").title == "Values cannot be displayed"
    assert _ids(_present(_worker_unavailable(), "plot")) == [RESTART_WORKER]
    assert _ids(_present(_worker_crashed(), "plot")) == [RETRY]


def test_plot_band_1_offers_a_plot_raise(ci_fixture_path, monkeypatch: pytest.MonkeyPatch) -> None:
    """4.6 "Error": ``/bigchunk_2g`` at 512 MiB on an 8 GiB computer: title "Chunk too large
    for memory budget", its message, and the action "Plot with a temporary 3.5 GB raise"."""
    error = _bigchunk_2g_refusal(ci_fixture_path)
    p = _present_plot(error, 8 * GiB, monkeypatch)
    assert p.title == "Chunk too large for memory budget"
    assert p.message == "Chunk too large for memory budget (2.0 GB chunk, 512 MB budget)"
    assert p.actions == ((RAISE_BUDGET, "Plot with a temporary 3.5 GB raise"),)
    assert p.copy_text == error.full_text()
    # the data context keeps "Read" for the same refusal
    data = _present_data(error, 8 * GiB, monkeypatch)
    assert data.actions == ((RAISE_BUDGET, "Read with a temporary 3.5 GB raise"),)
    assert (data.title, data.message, data.hint) == (p.title, p.message, p.hint)


def test_plot_band_2_warns_and_band_3_explains(
    ci_fixture_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    error = _bigchunk_2g_refusal(ci_fixture_path)
    warned = _present_plot(error, 5 * GiB, monkeypatch)
    assert warned.actions == ((RAISE_BUDGET, "Plot with a temporary 3.5 GB raise"),)
    assert warned.message == (
        "Chunk too large for memory budget (2.0 GB chunk, 512 MB budget). This raise uses most "
        "of this computer's memory (5.0 GB); other apps may slow down until you stop it."
    )
    assert warned.copy_text.startswith(warned.message)
    refused = _present_plot(error, 4 * GiB, monkeypatch)
    assert refused.hint == "Reading one chunk needs 4.0 GB; this computer has 4.0 GB."
    assert refused.actions == ((COPY_DETAILS, "Copy Details"),)
    at_room = ErrorPresenter.present(
        _chunk_error(int(1.5 * GiB)), context="plot", raise_room=int(1.5 * GiB)
    )
    assert _ids(at_room) == [RAISE_BUDGET]  # the band edges are inclusive, as for "data"
    above = ErrorPresenter.present(
        _chunk_error(int(1.5 * GiB)), context="plot", raise_room=int(1.5 * GiB) - 1
    )
    assert _ids(above) == [COPY_DETAILS]


def test_budget_refusal_in_plot_context_offers_a_plot_raise() -> None:
    error = _budget_refusal(80 * MiB, 10 * MiB)
    p = _present(error, "plot")
    assert p.title == "Not enough memory budget"
    assert p.actions == ((RAISE_BUDGET, raise_label(70 * MiB, verb="Plot")),)
    assert p.actions[0][1] == f"Plot with a temporary {fmt_bytes(70 * MiB)} raise"
    assert p.hint == "Close files you are not using, or read it once with a temporary budget raise."
    without_amount = plain_error("BudgetExceededError", "x")
    assert _ids(_present(without_amount, "plot")) == [RETRY]
    chunk = _present(_chunk_error(None), "plot")
    assert _ids(chunk) == [COPY_DETAILS]


def test_earlier_contexts_keep_read(tmp_path: Path, ci_fixture_path) -> None:
    """``raise_label`` keeps "Read" for the M2/M3 contexts; only "plot" says "Plot"; no
    presented field of the plot context mentions Settings."""
    chunk = _chunk_error(int(1.5 * GiB))
    for context in ("file", "object", "attr", "page", "data"):
        labels = [label for _, label in _present(chunk, context).actions]
        assert not any(label.startswith("Plot") for label in labels), context
    assert _present(chunk, "object").actions == (
        (RAISE_BUDGET, f"Read with a temporary {fmt_bytes(int(1.5 * GiB))} raise"),
    )
    for error in every_error(tmp_path, ci_fixture_path):
        p = _present(error, "plot")
        assert not any("Settings" in text for text in _all_text(p)), (error.kind, p)
        assert not any(label.startswith("Read with") for _, label in p.actions), error.kind


# ------------------------------------------------------------------ M5a contexts (4.5 #5)
#: Each 5a context's generic title and raise verb (M5a contract 4.5 #5, 5.1-5.3).
M5A_CONTEXTS: dict[str, tuple[str, str]] = {
    "image": ("Cannot show this image", "Show"),
    "export": ("Cannot export these values", "Export"),
    "stats": ("Cannot compute these statistics", "Compute"),
}


def _present_in(
    error: ErrorInfo, context: str, ceiling: int, monkeypatch: pytest.MonkeyPatch
) -> Presentation:
    """What a 5a panel shows on a computer with ``ceiling`` bytes of memory (512 MiB budget)."""
    monkeypatch.setattr(sysmem, "memory_ceiling_bytes", lambda: ceiling)
    return ErrorPresenter.present(
        error,
        context=context,  # type: ignore[arg-type]
        raise_room=raise_room(BUDGET_512, memory_ceiling_bytes()),
        raise_warn_room=raise_warn_room(BUDGET_512, memory_ceiling_bytes()),
    )


@pytest.mark.parametrize(("context", "title_verb"), M5A_CONTEXTS.items())
def test_m5a_contexts_have_their_generic_titles(context: str, title_verb: tuple[str, str]) -> None:
    title, _verb = title_verb
    p = _present(_info(ReadTooExpensiveError(10 * GiB, GiB)), context)
    assert p.title == title
    assert _ids(p) == [RETRY]
    # the M2-M4 rows keep their titles and actions in the new contexts (5.1, 5.2, 5.3)
    assert _present(_info(FilterUnavailableError(32767, "mystery")), context).title == (
        "Filter not available"
    )
    changed = _present(_info(FileChangedError("/d/zoo.h5"), file_path="/d/zoo.h5"), context)
    assert changed.title == "'zoo.h5' changed on disk"
    assert changed.actions == ((REFRESH, "Refresh File"), (CLOSE, "Close File"))
    gone = _present(_info(FileGoneError("/d/zoo.h5"), file_path="/d/zoo.h5"), context)
    assert gone.title == "'zoo.h5' is no longer there"
    assert gone.actions == ((CLOSE, "Close File"),)
    unsupported = _info(UnsupportedDtypeError("float128", "no NumPy equivalent"))
    assert _present(unsupported, context).title == "Values cannot be displayed"
    assert _ids(_present(_worker_unavailable(), context)) == [RESTART_WORKER]
    assert _ids(_present(_worker_crashed(), context)) == [RETRY]
    internal = _present(_info(ValueError("boom")), context)
    assert (internal.title, internal.message) == ("Internal error", INTERNAL_PRESENTED)
    assert _ids(internal) == [COPY_DETAILS]


@pytest.mark.parametrize(("context", "title_verb"), M5A_CONTEXTS.items())
def test_budget_refusal_in_m5a_contexts_offers_a_raise_with_its_verb(
    context: str, title_verb: tuple[str, str]
) -> None:
    """Gate 1 (f): a ``BudgetExceededError`` in the image, export and stats contexts offers
    "Show / Export / Compute with a temporary {size} raise", as the data and plot contexts do."""
    _title, verb = title_verb
    error = _budget_refusal(80 * MiB, 10 * MiB)
    p = _present(error, context)
    assert p.title == "Not enough memory budget"
    assert p.actions == ((RAISE_BUDGET, raise_label(70 * MiB, verb=verb)),)
    assert p.actions[0][1] == f"{verb} with a temporary {fmt_bytes(70 * MiB)} raise"
    assert p.hint == "Close files you are not using, or read it once with a temporary budget raise."
    without_amount = plain_error("BudgetExceededError", "x")
    assert _ids(_present(without_amount, context)) == [RETRY]
    chunk = _present(_chunk_error(int(1.5 * GiB)), context)
    assert chunk.title == "Chunk too large for memory budget"
    assert chunk.actions == (
        (RAISE_BUDGET, f"{verb} with a temporary {fmt_bytes(int(1.5 * GiB))} raise"),
    )
    assert _ids(_present(_chunk_error(None), context)) == [COPY_DETAILS]


@pytest.mark.parametrize(("context", "title_verb"), M5A_CONTEXTS.items())
def test_m5a_band_1_offers_the_raise_with_its_verb(
    context: str, title_verb: tuple[str, str], ci_fixture_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``/bigchunk_2g`` at 512 MiB on an 8 GiB computer: the image tab offers "Show with a
    temporary 3.5 GB raise" (5.1), the export failure box "Export with ..." (5.3), the
    statistics pane "Compute with ..." (5.2); title, message and hint as for "data"."""
    _title, verb = title_verb
    error = _bigchunk_2g_refusal(ci_fixture_path)
    p = _present_in(error, context, 8 * GiB, monkeypatch)
    assert p.title == "Chunk too large for memory budget"
    assert p.message == "Chunk too large for memory budget (2.0 GB chunk, 512 MB budget)"
    assert p.actions == ((RAISE_BUDGET, f"{verb} with a temporary 3.5 GB raise"),)
    assert p.copy_text == error.full_text()
    data = _present_data(error, 8 * GiB, monkeypatch)
    assert (data.title, data.message, data.hint) == (p.title, p.message, p.hint)
    assert data.actions == ((RAISE_BUDGET, "Read with a temporary 3.5 GB raise"),)


@pytest.mark.parametrize(("context", "title_verb"), M5A_CONTEXTS.items())
def test_m5a_band_2_warns_and_band_3_explains(
    context: str, title_verb: tuple[str, str], ci_fixture_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The raise bands of 13 L-1 apply to the three contexts as to "data" and "plot"."""
    _title, verb = title_verb
    error = _bigchunk_2g_refusal(ci_fixture_path)
    warned = _present_in(error, context, 5 * GiB, monkeypatch)
    assert warned.actions == ((RAISE_BUDGET, f"{verb} with a temporary 3.5 GB raise"),)
    assert warned.message == (
        "Chunk too large for memory budget (2.0 GB chunk, 512 MB budget). This raise uses most "
        "of this computer's memory (5.0 GB); other apps may slow down until you stop it."
    )
    assert warned.copy_text.startswith(warned.message)
    refused = _present_in(error, context, 4 * GiB, monkeypatch)
    assert refused.hint == "Reading one chunk needs 4.0 GB; this computer has 4.0 GB."
    assert refused.actions == ((COPY_DETAILS, "Copy Details"),)
    budget_error = _budget_refusal(3500 * MiB, 0)
    q = _present_in(budget_error, context, 5 * GiB, monkeypatch)
    assert q.message.endswith("other apps may slow down until you stop it.")
    assert q.actions == ((RAISE_BUDGET, f"{verb} with a temporary 3.4 GB raise"),)
    amount = budget_raise(_chunk_error(int(1.5 * GiB)))
    assert amount is not None
    at_room = ErrorPresenter.present(
        _chunk_error(int(1.5 * GiB)),
        context=context,  # type: ignore[arg-type]
        raise_room=amount,
    )
    assert _ids(at_room) == [RAISE_BUDGET]  # the band edges are inclusive
    above = ErrorPresenter.present(
        _chunk_error(int(1.5 * GiB)),
        context=context,  # type: ignore[arg-type]
        raise_room=amount - 1,
    )
    assert _ids(above) == [COPY_DETAILS]


def test_each_context_keeps_its_own_verb(tmp_path: Path, ci_fixture_path) -> None:
    """The verbs never leak: M2/M3 contexts say "Read", "plot" "Plot", the 5a ones theirs; no
    presented field of a 5a context mentions Settings or another context's verb."""
    chunk = _chunk_error(int(1.5 * GiB))
    expected = {
        "object": "Read", "attr": "Read", "page": "Read", "data": "Read",
        "plot": "Plot", "image": "Show", "export": "Export", "stats": "Compute",
    }  # fmt: skip
    # a failed open offers Close / Try Again; a search never offers a raise (5b 4.5 #2)
    assert set(expected) == set(CONTEXTS) - {"file", "search"}
    for context, verb in expected.items():
        p = _present(chunk, context)
        assert p.actions == (
            (RAISE_BUDGET, f"{verb} with a temporary {fmt_bytes(int(1.5 * GiB))} raise"),
        ), context
    others = ("Read with", "Plot with")
    for error in every_error(tmp_path, ci_fixture_path):
        for context in M5A_CONTEXTS:
            p = _present(error, context)
            assert not any("Settings" in text for text in _all_text(p)), (error.kind, context)
            assert not any(label.startswith(others) for _, label in p.actions), (error.kind, p)


def test_m2_contexts_ignore_the_bands_and_5a_contexts_apply_them() -> None:
    error = _chunk_error(int(1.5 * GiB))
    for context in M5A_CONTEXTS:
        bounded = ErrorPresenter.present(
            error,
            context=context,  # type: ignore[arg-type]
            raise_room=0,
            raise_warn_room=0,
        )
        assert _ids(bounded) == [COPY_DETAILS], context
        assert bounded != _present(error, context)


# ------------------------------------------------------------------ the 5b search context (4.5 #2)
SEARCH_AGAIN = ((RETRY, "Search Again"),)


def test_search_context_has_its_title_and_search_again() -> None:
    """5.1's Failure row: title "Cannot search this file", the error's message and hint, Details
    and Copy, and "Search Again" (the [retry] action of every row that retries)."""
    error = _info(ReadTooExpensiveError(10 * GiB, GiB))
    p = _present(error, "search")
    assert p.title == "Cannot search this file"
    assert p.message == error.user_message
    assert p.hint == error.hint
    assert p.actions == SEARCH_AGAIN
    assert p.copy_text == error.full_text()
    assert error.technical.rstrip("\n") in p.details
    assert _present(_worker_crashed(), "search").actions == SEARCH_AGAIN
    assert _present(_worker_crashed(), "search").title == "Background worker stopped"
    corrupt = _present(_info(CorruptFileError("/d/zoo.h5", where="/groups")), "search")
    assert (corrupt.title, corrupt.actions) == ("Part of this file is damaged", SEARCH_AGAIN)
    linked = _info(LinkedFileError("/vds/missing", "is missing", files=["/d/vds_src_3.h5"]))
    assert _present(linked, "search").actions == SEARCH_AGAIN
    # the other contexts keep "Retry"
    for context in ("object", "page", "data", "plot", "image", "export", "stats"):
        assert _present(error, context).actions == ((RETRY, "Retry"),), context


def test_search_context_never_offers_a_raise() -> None:
    """A search reads no values and is never refused for memory with a raise (5b 3.8): a
    ``ChunkTooLargeError`` (a raise in every other context) and a ``BudgetExceededError`` (a
    raise in the value contexts) both answer "Search Again", even with room for any raise."""
    chunk = _chunk_error(int(1.5 * GiB))
    budget = _budget_refusal(80 * MiB, 10 * MiB)
    for error in (chunk, _chunk_error(None), budget, plain_error("BudgetExceededError", "x")):
        p = ErrorPresenter.present(
            error, context="search", raise_room=100 * GiB, raise_warn_room=100 * GiB
        )
        assert p.actions == SEARCH_AGAIN, error.kind
        assert RAISE_BUDGET not in _ids(p)
        assert not any("raise" in label for _, label in p.actions)
    p = _present(chunk, "search")
    assert p.title == "Chunk too large for memory budget"
    assert p.message == "Chunk too large for memory budget (2.0 GB chunk, 512 MB budget)"
    assert _present(budget, "search").hint == "Close files you are not using."
    assert _present(chunk, "object").actions[0][0] == RAISE_BUDGET  # unchanged elsewhere


def test_search_context_keeps_the_rows_of_other_states() -> None:
    """The file rows (changed, gone, not responding), a broken link, a missing object, the
    worker states and internal errors keep their M2-M5a titles and actions in the search
    context; a file the worker cannot open offers Close and "Search Again"."""
    changed = _present(_info(FileChangedError("/d/zoo.h5"), file_path="/d/zoo.h5"), "search")
    assert changed.title == "'zoo.h5' changed on disk"
    assert changed.actions == ((REFRESH, "Refresh File"), (CLOSE, "Close File"))
    gone = _present(_info(FileGoneError("/d/zoo.h5"), file_path="/d/zoo.h5"), "search")
    assert gone.actions == ((CLOSE, "Close File"),)
    unreachable = plain_error(UNREACHABLE_KIND, "'zoo.h5' is not responding.")
    assert _present(unreachable, "search").actions == ((CLOSE, "Close File"),)
    assert _ids(_present(_worker_unavailable(), "search")) == [RESTART_WORKER]
    missing = _present(_info(ObjectNotFoundError("/x/y")), "search")
    assert missing.actions == ((GOTO_PARENT, "Go to Enclosing Group"),)
    internal = _present(_info(ValueError("boom")), "search")
    assert (internal.title, internal.message) == ("Internal error", INTERNAL_PRESENTED)
    assert _ids(internal) == [COPY_DETAILS]
    opened = _info(FileOpenError("/d/zoo.h5", "permission denied"), file_path="/d/zoo.h5")
    p = _present(opened, "search")
    assert p.title == "Cannot open 'zoo.h5'"
    assert p.actions == ((REMOVE, "Close"), (RETRY, "Search Again"))
    assert _present(opened, "file").actions == ((REMOVE, "Close"), (RETRY, "Try Again"))


def test_search_context_mentions_no_settings(tmp_path: Path, ci_fixture_path) -> None:
    """Every row of 7.5 in the search context: no field names Settings and no label offers a
    raise (or another context's verb)."""
    for error in every_error(tmp_path, ci_fixture_path):
        p = _present(error, "search")
        assert not any("Settings" in text for text in _all_text(p)), (error.kind, p)
        assert not any(" raise" in label for _, label in p.actions), (error.kind, p)
        assert not any(label in ("Retry", "Try Again") for _, label in p.actions), (error.kind, p)
