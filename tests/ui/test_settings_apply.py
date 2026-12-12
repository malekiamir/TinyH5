"""``SettingsApplier`` (Milestone 5b contract 4.4.3, 3.5.1-3.5.4, 5.3, rule 71, 8.2
"test_settings_apply.py").

Every key is applied through a recording fake ``SettingsTargets`` and stored in a real INI
``Settings``; invalid values return 5.3's messages and change nothing; Restore Defaults per
page; the cache folder's check-then-move flow (one check outstanding, superseded answers
dropped, the start-time answer ignored) with fake answers and with the real
``plot_cache.check_cache_dir`` on ``tmp_path``.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from pytestqt.qtbot import QtBot

from tests.conftest import absolute_path
from tinyh5.core.budget import MemoryBudget, default_total
from tinyh5.core.sysmem import memory_ceiling_bytes
from tinyh5.core.util import GiB, MiB
from tinyh5.services.cells import SEPARATORS, NumberFormat
from tinyh5.services.plot_cache import CacheDirCheck, check_cache_dir
from tinyh5.services.plot_types import CacheInfo
from tinyh5.services.preferences import (
    ABSOLUTE_FOLDER_TEXT,
    CACHE_CAP_TEXT,
    DENSITY_THRESHOLD_TEXT,
    budget_bounds,
    mb_text,
)
from tinyh5.services.settings import (
    DEFAULT_CACHE_CAP_BYTES,
    DEFAULT_DENSITY_THRESHOLD,
    DEFAULT_HIST_BINS,
    Settings,
)
from tinyh5.ui.settings.apply import (
    DEFAULTS,
    KEY_BUDGET,
    KEY_CACHE_CAP,
    KEY_CACHE_DIR,
    KEY_DENSITY,
    KEY_EXPORT_DIR,
    KEY_EXPORT_FORMAT,
    KEY_EXPORT_HEADER,
    KEY_EXPORT_ROW_NUMBERS,
    KEY_FLOAT_DECIMALS,
    KEY_FLOAT_FORMAT,
    KEY_HIST_BINS,
    KEY_IMAGE_COLORBAR,
    KEY_IMAGE_COLORMAP,
    KEY_IMAGE_CONTRAST,
    KEY_INT_FORMAT,
    KEY_PREFETCH,
    KEY_SEARCH_ATTR_NAMES,
    KEY_SEARCH_ATTR_VALUES,
    KEY_SEPARATOR,
    KEY_THEME,
    PAGE_KEYS,
    PAGES,
    SETTING_KEYS,
    SettingsApplier,
    SettingsPage,
    SettingsTargets,
)

pytestmark = pytest.mark.gui
#: The fakes' default cache folder (``AppPaths.cache_dir``). The folders of these tests are
#: absolute paths of the OS the tests run on (``tests.conftest.absolute_path``); none is touched.
DEFAULT_DIR = absolute_path("/tmp/tinyh5-default-cache")


class FakeTargets:
    """A ``SettingsTargets`` that records every call; the budget is real, the ceiling this
    computer's (as ``Settings`` validates with it)."""

    def __init__(self, default_dir: str = DEFAULT_DIR) -> None:
        self.calls: list[tuple[str, object]] = []
        self.ceiling = memory_ceiling_bytes()
        self.budget = MemoryBudget(512 * MiB)
        self.default_dir = default_dir

    def names(self) -> list[str]:
        return [c[0] for c in self.calls]

    def args(self, name: str) -> list[object]:
        return [c[1] for c in self.calls if c[0] == name]

    def set_budget_total(self, nbytes: int | None) -> None:
        self.calls.append(("set_budget_total", nbytes))
        self.budget.set_total(nbytes if nbytes else default_total(self.ceiling))

    def budget_snapshot(self) -> Any:
        return self.budget.snapshot()

    def memory_ceiling(self) -> int:
        return self.ceiling

    def set_theme(self, pref: Any) -> None:
        self.calls.append(("set_theme", pref))

    def set_number_format(self, fmt: NumberFormat) -> None:
        self.calls.append(("set_number_format", fmt))

    def set_prefetch_screens(self, n: int) -> None:
        self.calls.append(("set_prefetch_screens", n))

    def set_cache_cap(self, nbytes: int) -> None:
        self.calls.append(("set_cache_cap", nbytes))

    def check_cache_dir(self, path: str) -> None:
        self.calls.append(("check_cache_dir", path))

    def set_cache_dir(self, path: str | None) -> None:
        self.calls.append(("set_cache_dir", path))

    def clear_cache(self) -> None:
        self.calls.append(("clear_cache", None))

    def request_cache_size(self) -> None:
        self.calls.append(("request_cache_size", None))

    def default_cache_dir(self) -> str:
        return self.default_dir


class Rig:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.targets = FakeTargets()
        self.applier = SettingsApplier(settings, self.targets)
        self.changed: list[str] = []
        self.checked: list[CacheDirCheck] = []
        self.infos: list[CacheInfo] = []
        self.applier.changed.connect(self.changed.append)
        self.applier.cacheDirChecked.connect(self.checked.append)
        self.applier.cacheInfo.connect(self.infos.append)


@pytest.fixture
def rig(qapp: Any, settings: Settings) -> Iterator[Rig]:
    r = Rig(settings)
    yield r
    r.applier.deleteLater()


def ok(
    path: str, *, same: bool = False, warning: str | None = None, requested: str = ""
) -> CacheDirCheck:
    return CacheDirCheck(path, True, None, warning, 10 * GiB, same, requested=requested)


def refused(path: str, problem: str) -> CacheDirCheck:
    return CacheDirCheck(path, False, problem, None, 0)


def test_the_fake_is_a_settings_target() -> None:
    target: SettingsTargets = FakeTargets()
    assert target.default_cache_dir()


def test_every_key_has_a_default_and_a_page() -> None:
    assert set(SETTING_KEYS) == set(DEFAULTS)
    assert PAGES == ("general", "memory", "cache", "data", "plot", "image", "export", "search")
    assert sum(len(PAGE_KEYS[p]) for p in PAGES) == len(SETTING_KEYS)


# ---------------------------------------------------------------------------- each key
VALID: list[tuple[str, object, str | None, object]] = [
    # key, value, target call, the call's argument (None: no call)
    (KEY_THEME, "dark", "set_theme", "dark"),
    (KEY_BUDGET, 512 * MiB, "set_budget_total", 512 * MiB),
    (KEY_BUDGET, 0, "set_budget_total", None),
    (KEY_CACHE_CAP, 2 * GiB, "set_cache_cap", 2 * GiB),
    (KEY_CACHE_CAP, 0, "set_cache_cap", 0),
    (KEY_PREFETCH, 4, "set_prefetch_screens", 4),
    (KEY_PREFETCH, 0, "set_prefetch_screens", 0),
    (KEY_DENSITY, 1_000, None, None),
    (KEY_HIST_BINS, 50, None, None),
    (KEY_IMAGE_COLORMAP, "magma", None, None),
    (KEY_IMAGE_CONTRAST, "minmax", None, None),
    (KEY_IMAGE_COLORBAR, False, None, None),
    (KEY_EXPORT_FORMAT, "npy", None, None),
    (KEY_EXPORT_ROW_NUMBERS, False, None, None),
    (KEY_EXPORT_HEADER, False, None, None),
    (KEY_SEARCH_ATTR_NAMES, True, None, None),
    (KEY_SEARCH_ATTR_VALUES, True, None, None),
]


def stored(settings: Settings, key: str) -> object:
    return {
        KEY_THEME: settings.theme,
        KEY_BUDGET: settings.budget_bytes,
        KEY_CACHE_CAP: settings.cache_cap_bytes,
        KEY_PREFETCH: settings.prefetch_screens,
        KEY_DENSITY: settings.density_threshold,
        KEY_HIST_BINS: settings.hist_bins,
        KEY_IMAGE_COLORMAP: settings.image_colormap,
        KEY_IMAGE_CONTRAST: settings.image_contrast,
        KEY_IMAGE_COLORBAR: settings.image_colorbar,
        KEY_EXPORT_FORMAT: settings.export_format,
        KEY_EXPORT_ROW_NUMBERS: settings.export_row_numbers,
        KEY_EXPORT_HEADER: settings.export_header,
        KEY_EXPORT_DIR: settings.data_export_dir,
        KEY_SEARCH_ATTR_NAMES: settings.search_attr_names,
        KEY_SEARCH_ATTR_VALUES: settings.search_attr_values,
        KEY_CACHE_DIR: settings.cache_dir,
    }[key]()


@pytest.mark.parametrize(("key", "value", "call", "arg"), VALID)
def test_a_valid_value_is_stored_applied_once_and_announced(
    rig: Rig, key: str, value: object, call: str | None, arg: object
) -> None:
    assert rig.applier.apply(key, value) is None
    assert stored(rig.settings, key) == value
    if call is None:
        assert rig.targets.calls == []
    else:
        assert rig.targets.calls == [(call, arg)]
    assert rig.changed == [key]
    # stored in the INI file: a fresh Settings reads it back
    rig.settings.sync()
    assert stored(Settings(rig.settings.path), key) == value


def test_number_format_keys_change_one_part_each(rig: Rig) -> None:
    assert rig.applier.apply(KEY_FLOAT_FORMAT, "scientific") is None
    assert rig.applier.apply(KEY_FLOAT_DECIMALS, 3) is None
    assert rig.applier.apply(KEY_INT_FORMAT, "hex") is None
    assert rig.applier.apply(KEY_SEPARATOR, "apostrophe") is None
    fmt = rig.settings.number_format()
    assert fmt == NumberFormat("scientific", 3, "hex", SEPARATORS["apostrophe"])
    formats = rig.targets.args("set_number_format")
    assert len(formats) == 4
    assert formats[-1] == fmt
    assert rig.changed == [KEY_FLOAT_FORMAT, KEY_FLOAT_DECIMALS, KEY_INT_FORMAT, KEY_SEPARATOR]


def test_the_export_folder(rig: Rig, tmp_path: Path) -> None:
    assert rig.applier.apply(KEY_EXPORT_DIR, str(tmp_path)) is None
    assert rig.settings.data_export_dir() == str(tmp_path)
    assert rig.applier.apply(KEY_EXPORT_DIR, "") is None  # forgotten: Documents again
    assert rig.settings.data_export_dir() == ""
    for bad in ("relative/folder", "a\0b", 7):
        assert rig.applier.apply(KEY_EXPORT_DIR, bad) == ABSOLUTE_FOLDER_TEXT
    assert rig.changed == [KEY_EXPORT_DIR, KEY_EXPORT_DIR]


# ---------------------------------------------------------------------------- invalid values
def test_invalid_values_return_the_53_messages_and_change_nothing(rig: Rig) -> None:
    lo, hi = budget_bounds(rig.targets.ceiling)
    budget_text = f"Enter a budget between {mb_text(lo)} and {mb_text(hi)}."
    cases: list[tuple[str, object, str]] = [
        (KEY_BUDGET, lo - MiB, budget_text),
        (KEY_BUDGET, hi + MiB, budget_text),
        (KEY_BUDGET, "lots", budget_text),
        (KEY_BUDGET, True, budget_text),
        (KEY_CACHE_CAP, -1, CACHE_CAP_TEXT),
        (KEY_CACHE_CAP, 64 * GiB + 1, CACHE_CAP_TEXT),
        (KEY_CACHE_CAP, 1.5, CACHE_CAP_TEXT),
        (KEY_DENSITY, 999, DENSITY_THRESHOLD_TEXT),
        (KEY_DENSITY, 10_000_001, DENSITY_THRESHOLD_TEXT),
        (KEY_CACHE_DIR, "relative", ABSOLUTE_FOLDER_TEXT),
        (KEY_CACHE_DIR, absolute_path("/a\0b"), ABSOLUTE_FOLDER_TEXT),
        (KEY_CACHE_DIR, None, ABSOLUTE_FOLDER_TEXT),
    ]
    for key, value, text in cases:
        assert rig.applier.apply(key, value) == text, (key, value)
    assert budget_text.startswith("Enter a budget between 128 MB and ")
    assert CACHE_CAP_TEXT == "Enter a size between 0 and 65,536 MB."
    assert DENSITY_THRESHOLD_TEXT == "Enter a number of points between 1,000 and 10,000,000."
    # programming errors the dialog never offers still change nothing
    for key, value in (
        (KEY_THEME, "blue"),
        (KEY_PREFETCH, 3),
        (KEY_PREFETCH, "one"),
        (KEY_HIST_BINS, 0),
        (KEY_FLOAT_DECIMALS, 18),
        (KEY_FLOAT_FORMAT, "nice"),
        (KEY_INT_FORMAT, "roman"),
        (KEY_SEPARATOR, ","),
        (KEY_IMAGE_COLORMAP, "jet"),
        (KEY_IMAGE_CONTRAST, "visible"),
        (KEY_EXPORT_FORMAT, "xlsx"),
        (KEY_IMAGE_COLORBAR, 1),
    ):
        message = rig.applier.apply(key, value)
        assert isinstance(message, str), (key, value)
        assert message, (key, value)
    assert rig.targets.calls == []
    assert rig.changed == []
    assert rig.settings.budget_bytes() == 0
    assert rig.settings.cache_cap_bytes() == DEFAULT_CACHE_CAP_BYTES
    assert rig.settings.density_threshold() == DEFAULT_DENSITY_THRESHOLD
    assert rig.settings.hist_bins() == DEFAULT_HIST_BINS
    assert rig.settings.number_format() == NumberFormat()
    with pytest.raises(KeyError):
        rig.applier.apply("window/geometry", b"")


def test_budget_bounds_are_inclusive(rig: Rig) -> None:
    lo, hi = budget_bounds(rig.targets.ceiling)
    assert rig.applier.apply(KEY_BUDGET, lo) is None
    assert rig.applier.apply(KEY_BUDGET, hi) is None
    assert rig.targets.args("set_budget_total") == [lo, hi]
    assert rig.targets.budget.total == hi
    assert rig.applier.apply(KEY_BUDGET, None) is None  # automatic
    assert rig.targets.args("set_budget_total")[-1] is None
    assert rig.settings.budget_bytes() == 0


# ---------------------------------------------------------------------------- the cache folder
def test_a_cache_folder_is_checked_then_stored_and_moved(rig: Rig) -> None:
    typed, real = absolute_path("/data/cache"), absolute_path("/real/data/cache")
    assert rig.applier.apply(KEY_CACHE_DIR, typed) is None
    assert rig.targets.calls == [("check_cache_dir", typed)]
    assert rig.applier.checking_cache_dir()
    assert rig.settings.cache_dir() == ""  # nothing stored before the answer
    assert rig.changed == []
    rig.applier.cache_dir_checked(ok(real))
    assert not rig.applier.checking_cache_dir()
    assert rig.settings.cache_dir() == typed  # stored as typed
    assert rig.targets.calls[-1] == ("set_cache_dir", real)
    assert [c.path for c in rig.checked] == [real]
    assert rig.changed == [KEY_CACHE_DIR]


def test_the_default_folder(rig: Rig) -> None:
    rig.settings.set_cache_dir(absolute_path("/somewhere"))
    assert rig.applier.apply(KEY_CACHE_DIR, "") is None
    assert rig.targets.calls == [("check_cache_dir", rig.targets.default_dir)]
    rig.applier.cache_dir_checked(ok(rig.targets.default_dir))
    assert rig.settings.cache_dir() == ""
    assert rig.targets.calls[-1] == ("set_cache_dir", None)


def test_the_current_folder_moves_nothing(rig: Rig) -> None:
    same = absolute_path("/same")
    rig.applier.apply(KEY_CACHE_DIR, same)
    rig.applier.cache_dir_checked(ok(same, same=True))
    assert "set_cache_dir" not in rig.targets.names()
    assert rig.settings.cache_dir() == same
    assert rig.checked[-1].same


def test_a_refused_folder_changes_nothing(rig: Rig) -> None:
    a_file = absolute_path("/etc/hosts")
    rig.applier.apply(KEY_CACHE_DIR, a_file)
    rig.applier.cache_dir_checked(refused(a_file, "This is a file, not a folder."))
    assert rig.settings.cache_dir() == ""
    assert "set_cache_dir" not in rig.targets.names()
    assert rig.checked[-1].problem == "This is a file, not a folder."
    assert rig.changed == []


def test_one_check_at_a_time_and_superseded_answers_dropped(rig: Rig) -> None:
    first, second, third = (absolute_path(f"/{n}") for n in ("first", "second", "third"))
    rig.applier.apply(KEY_CACHE_DIR, first)
    rig.applier.apply(KEY_CACHE_DIR, second)
    rig.applier.apply(KEY_CACHE_DIR, third)  # replaces the second in the queue
    assert rig.targets.args("check_cache_dir") == [first]
    rig.applier.cache_dir_checked(ok(first))  # superseded: dropped, the third is checked
    assert rig.targets.args("check_cache_dir") == [first, third]
    assert rig.checked == []
    assert rig.settings.cache_dir() == ""
    rig.applier.cache_dir_checked(ok(third))
    assert rig.settings.cache_dir() == third
    assert rig.targets.args("set_cache_dir") == [third]


def test_an_answer_nobody_asked_for_is_ignored(rig: Rig) -> None:
    """The window's start-time check answers through the same signal (3.5.3)."""
    rig.applier.cache_dir_checked(ok(absolute_path("/start")))
    rig.applier.cache_dir_checked("not a check")
    assert rig.checked == []
    assert rig.targets.calls == []


def test_another_callers_answer_is_never_taken_for_its_own(rig: Rig) -> None:
    """Review finding 4 (gate 2): the window's start-time check of the stored folder answers
    through the same ``PlotService.cacheDirChecked``. When its answer arrives while the
    applier waits for the user's folder, ``CacheDirCheck.requested`` tells them apart: the
    start-time answer is neither stored nor moved to, and the user's own answer still is."""
    typed, real = absolute_path("/data/cache"), absolute_path("/real/data/cache")
    stored = absolute_path("/stored")
    rig.applier.apply(KEY_CACHE_DIR, typed)
    rig.applier.cache_dir_checked(ok(stored, requested=stored))  # the window's answer
    assert rig.applier.checking_cache_dir()
    assert rig.checked == []
    assert rig.settings.cache_dir() == ""
    assert "set_cache_dir" not in rig.targets.names()
    rig.applier.cache_dir_checked(ok(real, requested=typed))
    assert not rig.applier.checking_cache_dir()
    assert rig.settings.cache_dir() == typed
    assert rig.targets.args("set_cache_dir") == [real]
    assert [c.path for c in rig.checked] == [real]


def test_a_start_time_answer_of_the_same_text_is_never_the_users(rig: Rig, tmp_path: Path) -> None:
    """Review finding 4 (gate 3): the window's start-time check of the stored folder
    (``create_parents=False``) and the user's check of the same text carry the same
    ``requested``. ``CacheDirCheck.create_parents`` tells them apart: the start-time failure,
    still queued when the user commits that folder again, is neither shown nor taken, and the
    user's own answer is."""
    stored = str(tmp_path / "volume" / "cache")
    rig.applier.apply(KEY_CACHE_DIR, stored)
    assert rig.targets.args("check_cache_dir") == [stored]
    start = check_cache_dir(stored, None, create_parents=False)  # the window's, at start
    assert (start.ok, start.requested, start.create_parents) == (False, stored, False)
    rig.applier.cache_dir_checked(start)
    assert rig.applier.checking_cache_dir()
    assert rig.checked == []
    assert "set_cache_dir" not in rig.targets.names()
    user = check_cache_dir(stored, None)  # the user's own check (create_parents=True)
    assert (user.ok, user.requested, user.create_parents) == (True, stored, True)
    rig.applier.cache_dir_checked(user)
    assert not rig.applier.checking_cache_dir()
    assert rig.settings.cache_dir() == stored
    assert rig.targets.args("set_cache_dir") == [user.path]
    assert rig.checked == [user]
    assert rig.checked[0].problem is None


def test_cache_infos_are_forwarded(rig: Rig) -> None:
    infos = [CacheInfo(10, 2, 0, op="size"), CacheInfo(0, 0, 10, op="clear_root")]
    for info in infos:
        rig.applier.cache_info_received(info)
    rig.applier.cache_info_received(object())
    assert rig.infos == infos


def test_clear_and_size_pass_through(rig: Rig) -> None:
    rig.applier.clear_cache()
    rig.applier.request_cache_size()
    assert rig.targets.names() == ["clear_cache", "request_cache_size"]
    assert rig.applier.default_cache_dir() == rig.targets.default_dir
    assert rig.applier.memory_ceiling() == rig.targets.ceiling
    assert rig.applier.budget_snapshot().total == 512 * MiB


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX permissions")
def test_with_the_real_folder_check(qtbot: QtBot, rig: Rig, tmp_path: Path) -> None:
    """The fake answers with ``plot_cache.check_cache_dir`` itself (its texts are 5.3's)."""
    root = tmp_path / "current" / "pyramids"
    root.mkdir(parents=True)

    def check(path: str) -> None:
        rig.targets.calls.append(("check_cache_dir", path))
        rig.applier.cache_dir_checked(check_cache_dir(path, str(root)))

    rig.targets.check_cache_dir = check  # type: ignore[method-assign]
    a_file = tmp_path / "file.txt"
    a_file.write_text("x")
    rig.applier.apply(KEY_CACHE_DIR, str(a_file))
    assert rig.checked[-1].problem == "This is a file, not a folder."
    rig.applier.apply(KEY_CACHE_DIR, str(tmp_path / "current" / "inside"))
    assert rig.checked[-1].problem == "This folder is inside the current cache folder."
    if os.geteuid() != 0:
        locked = tmp_path / "locked"
        locked.mkdir()
        locked.chmod(0o500)
        try:
            rig.applier.apply(KEY_CACHE_DIR, str(locked))
            problem = rig.checked[-1].problem
            assert problem is not None
            assert problem.startswith("TinyH5 cannot write in this folder: ")
            assert problem.endswith(".")
        finally:
            locked.chmod(0o700)
    assert rig.settings.cache_dir() == ""
    new = tmp_path / "new" / "cache"
    rig.applier.apply(KEY_CACHE_DIR, str(new))
    assert rig.checked[-1].ok
    assert new.is_dir()  # created by the check
    assert not list(new.iterdir())  # no probe file left
    assert rig.settings.cache_dir() == str(new)
    assert rig.targets.args("set_cache_dir") == [os.path.realpath(new)]


# ---------------------------------------------------------------------------- pages
def change_everything(rig: Rig, tmp_path: Path) -> None:
    for key, value, _call, _arg in VALID:
        if key != KEY_BUDGET or value:
            rig.applier.apply(key, value)
    rig.applier.apply(KEY_FLOAT_FORMAT, "fixed")
    rig.applier.apply(KEY_SEPARATOR, "space")
    rig.applier.apply(KEY_EXPORT_DIR, str(tmp_path))
    custom = absolute_path("/custom")
    rig.applier.apply(KEY_CACHE_DIR, custom)
    rig.applier.cache_dir_checked(ok(custom))


@pytest.mark.parametrize("page", PAGES)
def test_restore_defaults_per_page(rig: Rig, tmp_path: Path, page: SettingsPage) -> None:
    change_everything(rig, tmp_path)
    before = {k: stored(rig.settings, k) for k in SETTING_KEYS if k not in _NUMBER}
    fmt_before = rig.settings.number_format()
    rig.targets.calls.clear()
    rig.changed.clear()
    rig.applier.restore_defaults(page)
    if page == "cache":
        rig.applier.cache_dir_checked(ok(rig.targets.default_dir))
    for key in SETTING_KEYS:
        if key in _NUMBER:
            continue
        expected = DEFAULTS[key] if key in PAGE_KEYS[page] else before[key]
        assert stored(rig.settings, key) == expected, key
    if page == "data":
        assert rig.settings.number_format() == NumberFormat()
        assert len(rig.targets.args("set_number_format")) == 1  # one repaint
    else:
        assert rig.settings.number_format() == fmt_before
    assert set(rig.changed) == set(PAGE_KEYS[page])


_NUMBER = (KEY_FLOAT_FORMAT, KEY_FLOAT_DECIMALS, KEY_INT_FORMAT, KEY_SEPARATOR)


def test_notify_announces_a_change_made_elsewhere(rig: Rig) -> None:
    rig.applier.notify(KEY_THEME)
    assert rig.changed == [KEY_THEME]
    assert rig.targets.calls == []
