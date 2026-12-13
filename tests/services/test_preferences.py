"""services/preferences.py (Milestone 5b contract 4.2.4, 5.3, 7 #10, 8.1.2 W1-0-B): the budget
bounds at ceilings of 1, 4, 8 and 64 GiB (and the edges), every message of 5.3 the module
produces, exact; the cache-folder text checks; the other validators; and that ``settings.py``
validates with these bounds (one copy: re-exported objects, no second definition or literal)."""

from __future__ import annotations

import ast
import inspect
import operator
import os
import re
import sys
from collections.abc import Callable
from pathlib import Path, PureWindowsPath
from typing import Any

import numpy as np
import pytest

from tinyh5.core.util import GiB, MiB, fmt_bytes
from tinyh5.services import preferences
from tinyh5.services import settings as settings_module
from tinyh5.services.preferences import (
    ABSOLUTE_FOLDER_TEXT,
    BUDGET_BELOW_USE_TEXT,
    BUDGET_HALF_TEXT,
    BUDGET_RANGE_TEXT,
    CACHE_CAP_MAX_BYTES,
    CACHE_CAP_TEXT,
    CACHE_FALLBACK_TEXT,
    CACHE_FILE_TEXT,
    CACHE_INSIDE_TEXT,
    CACHE_LOW_SPACE_TEXT,
    CACHE_WRITE_TEXT,
    DENSITY_THRESHOLD_MAX,
    DENSITY_THRESHOLD_MIN,
    DENSITY_THRESHOLD_TEXT,
    MAX_BUDGET_FRACTION,
    MIN_USER_BUDGET,
    PREFETCH_CHOICES,
    PREFETCH_TEXT,
    WARN_BUDGET_FRACTION,
    budget_bounds,
    budget_warning,
    cache_dir_problem,
    mb_text,
    validate_budget,
    validate_cache_cap,
    validate_density_threshold,
    validate_prefetch_screens,
)


def exact(text: str) -> str:
    """A ``match=`` pattern for exactly ``text``."""
    return f"^{re.escape(text)}$"


#: (ceiling, (lo, hi), the 5.3 range message) at 8.1.2's four ceilings and the edges of
#: max(512 MiB, 75 %).
BOUNDS = [
    (1 * GiB, (128 * MiB, 768 * MiB), "Enter a budget between 128 MB and 768 MB."),
    (4 * GiB, (128 * MiB, 3 * GiB), "Enter a budget between 128 MB and 3.0 GB."),
    (8 * GiB, (128 * MiB, 6 * GiB), "Enter a budget between 128 MB and 6.0 GB."),
    (64 * GiB, (128 * MiB, 48 * GiB), "Enter a budget between 128 MB and 48.0 GB."),
    (512 * MiB, (128 * MiB, 512 * MiB), "Enter a budget between 128 MB and 512 MB."),
    ((2048 // 3) * MiB, (128 * MiB, 512 * MiB), "Enter a budget between 128 MB and 512 MB."),
    (0, (128 * MiB, 512 * MiB), "Enter a budget between 128 MB and 512 MB."),
    (-1, (128 * MiB, 512 * MiB), "Enter a budget between 128 MB and 512 MB."),
]


def test_constants_of_4_2_4() -> None:
    assert 128 * MiB == MIN_USER_BUDGET
    assert WARN_BUDGET_FRACTION == 0.50
    assert MAX_BUDGET_FRACTION == 0.75
    assert PREFETCH_CHOICES == (0, 1, 2, 4)
    assert (DENSITY_THRESHOLD_MIN, DENSITY_THRESHOLD_MAX) == (1_000, 10_000_000)
    assert CACHE_CAP_MAX_BYTES == 64 * GiB == 65_536 * MiB
    assert sorted(preferences.__all__) == list(preferences.__all__)
    for name in preferences.__all__:
        assert hasattr(preferences, name), name


@pytest.mark.parametrize(("ceiling", "bounds", "message"), BOUNDS)
def test_budget_bounds_at_each_ceiling(ceiling: int, bounds: tuple[int, int], message: str) -> None:
    """[MIN_USER_BUDGET, max(512 MiB, 75 % of the ceiling)], both ends included (7 #10)."""
    assert budget_bounds(ceiling) == bounds
    lo, hi = bounds
    assert validate_budget(lo, ceiling) == lo
    assert validate_budget(hi, ceiling) == hi
    assert validate_budget((lo + hi) // 2, ceiling) == (lo + hi) // 2
    for outside in (lo - 1, hi + 1, 0, -lo, 2**80):
        with pytest.raises(ValueError, match=exact(message)):
            validate_budget(outside, ceiling)


def test_budget_bounds_are_exact_integers() -> None:
    """75 % in exact integer arithmetic (rounded down), also for ceilings that are not a
    multiple of 4 and far beyond 2**53 bytes."""
    assert budget_bounds(8_000_000_001)[1] == 6_000_000_000
    assert budget_bounds(8_000_000_003)[1] == 6_000_000_002
    assert budget_bounds(2**70 + 1)[1] == 3 * 2**68
    for ceiling in (GiB, 7 * GiB + 3, 2**40 + 7):
        lo, hi = budget_bounds(ceiling)
        assert type(lo) is int
        assert type(hi) is int
        assert hi == max(512 * MiB, (3 * ceiling) // 4)


@pytest.mark.parametrize("value", [True, False, 512.0 * MiB, "536870912", None, [512 * MiB]])
def test_validate_budget_refuses_values_that_are_not_integers(value: Any) -> None:
    with pytest.raises(ValueError, match=r"^Enter a budget between 128 MB and 6\.0 GB\.$"):
        validate_budget(value, 8 * GiB)


def test_validate_budget_accepts_numpy_integers_and_returns_plain_ints() -> None:
    for value in (np.int64(512 * MiB), np.uint64(512 * MiB), np.intp(300 * MiB)):
        got = validate_budget(value, 8 * GiB)  # type: ignore[arg-type]
        assert got == int(value)
        assert type(got) is int


def test_budget_warnings_of_5_3() -> None:
    """Above half of the ceiling, and below the memory in use now; both; neither."""
    half = (
        "This is more than half of this computer's memory (8.0 GB); other programs may slow down."
    )
    below = (
        "TinyH5 uses 300 MB now. Caches shrink at once; open views keep their memory until "
        "they close."
    )
    ceiling = 8 * GiB
    assert budget_warning(4 * GiB, ceiling, 0) is None  # exactly half is not more than half
    assert budget_warning(4 * GiB + 1, ceiling, 0) == half
    assert budget_warning(6 * GiB, ceiling, 100 * MiB) == half
    assert budget_warning(256 * MiB, ceiling, 300 * MiB) == below
    assert budget_warning(300 * MiB, ceiling, 300 * MiB) is None  # not below what is used
    assert budget_warning(512 * MiB, ceiling, 300 * MiB) is None
    both = (
        f"{half} TinyH5 uses 5.3 GB now. Caches shrink at once; open views keep their memory "
        "until they close."
    )
    assert budget_warning(5 * GiB, ceiling, 300 * MiB + 5 * GiB) == both
    assert budget_warning(5 * GiB, 0, 0) is None  # an unknown ceiling warns of nothing
    one_gib = budget_warning(768 * MiB, GiB, 0)
    assert one_gib == (
        "This is more than half of this computer's memory (1.0 GB); other programs may slow down."
    )


@pytest.mark.parametrize("value", [0, 1, 1 * GiB, CACHE_CAP_MAX_BYTES, np.int64(2**35)])
def test_validate_cache_cap_accepts_its_range(value: Any) -> None:
    got = validate_cache_cap(value)
    assert got == int(value)
    assert type(got) is int


@pytest.mark.parametrize(
    "value", [-1, CACHE_CAP_MAX_BYTES + 1, 2**80, 1.5, 1e9, True, "1073741824", None]
)
def test_validate_cache_cap_refuses_with_5_3_text(value: Any) -> None:
    with pytest.raises(ValueError, match=exact("Enter a size between 0 and 65,536 MB.")):
        validate_cache_cap(value)


@pytest.mark.parametrize(
    "value", [DENSITY_THRESHOLD_MIN, 200_000, DENSITY_THRESHOLD_MAX, np.int32(50_000)]
)
def test_validate_density_threshold_accepts_its_range(value: Any) -> None:
    got = validate_density_threshold(value)
    assert got == int(value)
    assert type(got) is int


@pytest.mark.parametrize("value", [999, 10_000_001, 0, -1, 200_000.0, True, "200000", None])
def test_validate_density_threshold_refuses_with_5_3_text(value: Any) -> None:
    text = "Enter a number of points between 1,000 and 10,000,000."
    with pytest.raises(ValueError, match=exact(text)):
        validate_density_threshold(value)


def test_validate_prefetch_screens() -> None:
    for n in PREFETCH_CHOICES:
        assert validate_prefetch_screens(n) == n
        assert validate_prefetch_screens(np.int8(n)) == n  # type: ignore[arg-type]
    assert PREFETCH_TEXT == "Choose Off, 1 screen, 2 screens or 4 screens."
    for bad in (3, 5, 8, -1, 1.0, True, False, "1", None):
        with pytest.raises(ValueError, match=exact(PREFETCH_TEXT)):
            validate_prefetch_screens(bad)  # type: ignore[arg-type]


ABSOLUTE = "Enter an absolute folder path."


@pytest.mark.parametrize(
    "path",
    [
        "",
        "relative/folder",
        "folder",
        "./cache",
        "../cache",
        "~/cache",
        " /leading-space",
        "/bad\0path",
        "\0",
        "C:relative" if sys.platform == "win32" else "C:\\Users\\cache",
    ],
)
def test_cache_dir_problem_refuses_empty_relative_and_nul_paths(path: str) -> None:
    assert cache_dir_problem(path) == ABSOLUTE == ABSOLUTE_FOLDER_TEXT


@pytest.mark.parametrize("value", [None, b"/tmp/cache", Path("/tmp/cache"), 12, ["/tmp"]])
def test_cache_dir_problem_refuses_values_that_are_not_text(value: Any) -> None:
    assert cache_dir_problem(value) == ABSOLUTE


def test_cache_dir_problem_accepts_absolute_paths(tmp_path: Path) -> None:
    absolute = [
        str(tmp_path),
        str(tmp_path / "données é 数据; #1"),
        str(tmp_path / ("x" * 255)),
        os.path.join(str(tmp_path), *["deep"] * 200),
        str(Path.home() / "Library" / "Caches" / "elsewhere"),
    ]
    if sys.platform == "win32":
        absolute += ["C:\\Users\\cache", "\\\\server\\share\\cache"]
    else:
        absolute += ["/", "/Volumes/Missing Disk/cache", "/tmp/../tmp/cache"]
    for path in absolute:
        assert cache_dir_problem(path) is None, path


@pytest.mark.parametrize(
    ("text", "windows", "posix"),
    [
        ("C:\\cache", True, False),
        ("C:/cache", True, False),
        ("\\\\server\\share\\cache", True, False),
        ("//server/share/cache", True, True),
        ("\\\\?\\C:\\cache", True, False),
        ("\\cache", False, False),  # Windows: on the current drive
        ("/cache", False, True),
        ("C:cache", False, False),  # Windows: in drive C's current folder
        ("C:", False, False),
        ("cache", False, False),
        ("", False, False),
    ],
)
def test_absolute_paths_name_their_drive_on_windows(text: str, windows: bool, posix: bool) -> None:
    """A Windows path is absolute with a drive and a root, or as a UNC or device path (as
    pathlib judges it; Python 3.12's ``ntpath.isabs`` accepts ``\\cache`` too)."""
    assert preferences.is_absolute_path(text, "win32") is windows
    assert PureWindowsPath(text).is_absolute() is windows
    assert preferences.is_absolute_path(text, "linux") is posix
    assert preferences.is_absolute_path(text, "darwin") is posix


def test_cache_dir_problem_touches_no_file_system(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pure (rule 71): no stat, no exists, no listing; any thread may ask."""

    def refuse(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("cache_dir_problem touched the file system")

    for name in ("stat", "lstat", "listdir", "scandir", "access", "mkdir"):
        monkeypatch.setattr(os, name, refuse)
    for name in ("exists", "isdir", "isfile", "realpath", "samefile"):
        monkeypatch.setattr(os.path, name, refuse)
    root = "C:\\cache" if sys.platform == "win32" else "/no/such/folder"
    assert cache_dir_problem(root) is None
    assert cache_dir_problem("relative") == ABSOLUTE


@pytest.mark.parametrize(
    ("n", "text"),
    [
        (0, "0 B"),
        (128 * MiB, "128 MB"),
        (512 * MiB, "512 MB"),
        (768 * MiB, "768 MB"),
        (2 * GiB, "2.0 GB"),
        (6 * GiB, "6.0 GB"),
        (48 * GiB, "48.0 GB"),
        (CACHE_CAP_MAX_BYTES, "64.0 GB"),
        (1536, "1.5 KB"),
    ],
)
def test_mb_text_uses_the_app_units(n: int, text: str) -> None:
    assert mb_text(n) == text == fmt_bytes(n)


def test_every_message_of_5_3_is_exact() -> None:
    """The texts of 5.3 the Memory, Cache, Plot and Export pages show, as the module holds
    them and as its functions produce them."""
    assert BUDGET_RANGE_TEXT.format(lo="128 MB", hi="6.0 GB") == (
        "Enter a budget between 128 MB and 6.0 GB."
    )
    assert BUDGET_HALF_TEXT.format(ram="8.0 GB") == (
        "This is more than half of this computer's memory (8.0 GB); other programs may slow down."
    )
    assert BUDGET_BELOW_USE_TEXT.format(used="300 MB") == (
        "TinyH5 uses 300 MB now. Caches shrink at once; open views keep their memory until "
        "they close."
    )
    assert ABSOLUTE_FOLDER_TEXT == "Enter an absolute folder path."
    assert CACHE_FILE_TEXT == "This is a file, not a folder."
    assert CACHE_WRITE_TEXT.format(error="Permission denied") == (
        "TinyH5 cannot write in this folder: Permission denied."
    )
    assert CACHE_INSIDE_TEXT == "This folder is inside the current cache folder."
    assert CACHE_LOW_SPACE_TEXT.format(free="1.5 GB") == (
        "Only 1.5 GB free on this volume; the cache writes nothing while less than 2.0 GB is free."
    )
    assert CACHE_FALLBACK_TEXT.format(path="/Volumes/Gone/cache") == (
        "The cache folder /Volumes/Gone/cache is not available; the default folder is used."
    )
    assert CACHE_CAP_TEXT == "Enter a size between 0 and 65,536 MB."
    assert DENSITY_THRESHOLD_TEXT == "Enter a number of points between 1,000 and 10,000,000."


# -- one copy of every bound: settings.py validates with these ---------------------------------
def _constant_values(source: str) -> set[object]:
    """Every number a constant expression of ``source`` evaluates to (literals and arithmetic
    of literals: ``64 << 30``, ``128 * MiB`` is not constant)."""
    ops: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
        ast.Mult: operator.mul,
        ast.LShift: operator.lshift,
        ast.Pow: operator.pow,
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.FloorDiv: operator.floordiv,
    }

    def value(node: ast.AST) -> object:
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in ops:
            left, right = value(node.left), value(node.right)
            if isinstance(left, (int, float)) and isinstance(right, (int, float)):
                return ops[type(node.op)](left, right)
        return None

    return {v for node in ast.walk(ast.parse(source)) if (v := value(node)) is not None}


def test_settings_validates_with_these_bounds() -> None:
    """Contract 4.6 / M13: the moved bounds are ``preferences``' own objects, re-exported by
    ``settings.py`` (its ``__all__`` keeps them); ``settings.py`` defines none of them and holds
    none of the bounds' values as a literal (gate 1-0: no second copy)."""
    for name in ("DENSITY_THRESHOLD_MIN", "DENSITY_THRESHOLD_MAX", "CACHE_CAP_MAX_BYTES"):
        assert getattr(settings_module, name) is getattr(preferences, name), name
        assert name in settings_module.__all__, name
    namespace = vars(settings_module)  # imported, not re-exported: validated with these
    assert namespace["PREFETCH_CHOICES"] is PREFETCH_CHOICES
    assert namespace["budget_bounds"] is budget_bounds
    assert namespace["cache_dir_problem"] is cache_dir_problem
    assert namespace["validate_budget"] is validate_budget
    assert namespace["validate_prefetch_screens"] is validate_prefetch_screens
    source = inspect.getsource(settings_module)
    tree = ast.parse(source)
    defined = {
        target.id
        for node in tree.body
        if isinstance(node, (ast.Assign, ast.AnnAssign))
        for target in (node.targets if isinstance(node, ast.Assign) else [node.target])
        if isinstance(target, ast.Name)
    }
    moved = {
        "DENSITY_THRESHOLD_MIN",
        "DENSITY_THRESHOLD_MAX",
        "CACHE_CAP_MAX_BYTES",
        "MIN_USER_BUDGET",
        "MAX_BUDGET_FRACTION",
        "WARN_BUDGET_FRACTION",
        "PREFETCH_CHOICES",
    }
    assert not (defined & moved), defined & moved
    values = _constant_values(source)
    bounds = {
        DENSITY_THRESHOLD_MIN,
        DENSITY_THRESHOLD_MAX,
        CACHE_CAP_MAX_BYTES,
        MIN_USER_BUDGET,
        512 * MiB,
        MAX_BUDGET_FRACTION,
        WARN_BUDGET_FRACTION,
    }
    assert not (values & bounds), values & bounds
    assert "(0, 1, 2, 4)" not in source


def test_settings_refuses_what_preferences_refuses(tmp_path: Path) -> None:
    """The setters of 4.6 refuse exactly what these validators refuse (one rule)."""
    s = settings_module.Settings(tmp_path / "settings.ini")
    for n in range(-1, 10):
        if n in PREFETCH_CHOICES:
            s.set_prefetch_screens(n)
            assert s.prefetch_screens() == n
        else:
            with pytest.raises(ValueError, match=exact(PREFETCH_TEXT)):
                s.set_prefetch_screens(n)
    for path in ("", "/abs/folder", "relative", "/nul\0here"):
        problem = None if path == "" else cache_dir_problem(path)
        if problem is None:
            s.set_cache_dir(path)
            assert s.cache_dir() == path
        else:
            with pytest.raises(ValueError, match=exact(problem)):
                s.set_cache_dir(path)
