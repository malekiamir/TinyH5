"""Validation of every user setting, the memory budget's warnings and the size text of the
Settings dialog (Qt-free; any thread). Milestone 5b contract 4.2.4, 5.3, 7 #10, rule 71.

One copy of every bound: :mod:`tinyh5.services.settings` (a Qt module, which this module may
not import, R6) validates its keys with these functions and re-exports
:data:`DENSITY_THRESHOLD_MIN`, :data:`DENSITY_THRESHOLD_MAX` and :data:`CACHE_CAP_MAX_BYTES`;
the Settings dialog shows the messages of the ``ValueError`` these functions raise, which are
the exact texts of contract 5.3.

* **Memory budget** (3.5.2, 7 #10): a custom total lies in :func:`budget_bounds` =
  [:data:`MIN_USER_BUDGET` (128 MiB), max(512 MiB, 75 % of the memory ceiling)], both ends
  included; below 128 MiB the worker's 15 % share cannot hold one open file and one 8 MiB step,
  above 75 % the app would crowd the operating system out. :func:`budget_warning` warns above
  half of the ceiling (:data:`WARN_BUDGET_FRACTION`) and below the memory in use now.
* **Plot cache cap**: 0 (no disk cache) to :data:`CACHE_CAP_MAX_BYTES` (64 GiB).
* **Density threshold**: :data:`DENSITY_THRESHOLD_MIN` to :data:`DENSITY_THRESHOLD_MAX` drawn
  points (the plot's scatter-to-density switch, M4 7 #10).
* **Prefetch**: :data:`PREFETCH_CHOICES` screens (0 = off; M3's margin is one screen).
* **Cache folder**: :func:`cache_dir_problem` refuses an empty, relative or NUL-holding path
  without touching the file system; whether the folder can be created and written is checked
  on the I/O thread (``plot_cache.check_cache_dir``, rule 71), which uses the same texts for the
  same three cases (:data:`ABSOLUTE_FOLDER_TEXT`).

Sizes are shown with :func:`mb_text` (``core.util.fmt_bytes``: binary multiples named "MB" and
"GB", as the rest of the app shows them).
"""

from __future__ import annotations

import operator
import posixpath
import sys
from fractions import Fraction
from typing import Final, SupportsIndex

from tinyh5.core.util import GiB, MiB, fmt_bytes

__all__ = [
    "ABSOLUTE_FOLDER_TEXT",
    "BUDGET_BELOW_USE_TEXT",
    "BUDGET_HALF_TEXT",
    "BUDGET_RANGE_TEXT",
    "CACHE_CAP_MAX_BYTES",
    "CACHE_CAP_TEXT",
    "CACHE_FALLBACK_TEXT",
    "CACHE_FILE_TEXT",
    "CACHE_INSIDE_TEXT",
    "CACHE_LOW_SPACE_TEXT",
    "CACHE_WRITE_TEXT",
    "DENSITY_THRESHOLD_MAX",
    "DENSITY_THRESHOLD_MIN",
    "DENSITY_THRESHOLD_TEXT",
    "MAX_BUDGET_FRACTION",
    "MIN_BUDGET_CEILING",
    "MIN_USER_BUDGET",
    "PREFETCH_CHOICES",
    "PREFETCH_TEXT",
    "WARN_BUDGET_FRACTION",
    "budget_bounds",
    "budget_warning",
    "cache_dir_problem",
    "is_absolute_path",
    "mb_text",
    "validate_budget",
    "validate_cache_cap",
    "validate_density_threshold",
    "validate_prefetch_screens",
]

#: The smallest custom memory budget (contract 7 #10): the worker's 15 % share (19 MiB) still
#: holds one open file and one 8 MiB step.
MIN_USER_BUDGET: Final = 128 * MiB
#: Above this share of the memory ceiling the Memory page warns (5.3).
WARN_BUDGET_FRACTION: Final = 0.50
#: The largest custom budget is this share of the memory ceiling ...
MAX_BUDGET_FRACTION: Final = 0.75
#: ... or this much, whichever is larger (a 512 MiB computer may still choose 512 MiB).
MIN_BUDGET_CEILING: Final = 512 * MiB
#: Screens of rows read ahead in the scroll direction (3.5.4): Off, 1, 2 and 4 screens.
PREFETCH_CHOICES: Final[tuple[int, ...]] = (0, 1, 2, 4)
#: Drawn points (rows x visible series) above which a scatter becomes a density plot: the
#: accepted range (M4 contract 4.2.8; moved here from ``settings.py`` in 5b, M13).
DENSITY_THRESHOLD_MIN: Final = 1_000
DENSITY_THRESHOLD_MAX: Final = 10_000_000
#: The plot disk cache's largest cap (64 GiB); 0 turns the disk cache off (M4 3.9).
CACHE_CAP_MAX_BYTES: Final = 64 * GiB

# -- the texts of contract 5.3 (exact strings, rule 39) ------------------------------------------
#: Memory: a custom total outside :func:`budget_bounds` (``{lo}``, ``{hi}``: :func:`mb_text`).
BUDGET_RANGE_TEXT: Final = "Enter a budget between {lo} and {hi}."
#: Memory: a total above half of the memory ceiling (``{ram}``: the ceiling).
BUDGET_HALF_TEXT: Final = (
    "This is more than half of this computer's memory ({ram}); other programs may slow down."
)
#: Memory: a total below what TinyH5 uses now (``{used}``).
BUDGET_BELOW_USE_TEXT: Final = (
    "TinyH5 uses {used} now. Caches shrink at once; open views keep their memory until they close."
)
#: Cache and Export folders: an empty, relative or NUL-holding path.
ABSOLUTE_FOLDER_TEXT: Final = "Enter an absolute folder path."
#: Cache folder checks made on the I/O thread (``plot_cache.check_cache_dir``).
CACHE_FILE_TEXT: Final = "This is a file, not a folder."
CACHE_WRITE_TEXT: Final = "TinyH5 cannot write in this folder: {error}."
CACHE_INSIDE_TEXT: Final = "This folder is inside the current cache folder."
CACHE_LOW_SPACE_TEXT: Final = (
    "Only {free} free on this volume; the cache writes nothing while less than 2.0 GB is free."
)
#: The status line at start when the stored cache folder fails its check (3.5.3).
CACHE_FALLBACK_TEXT: Final = "The cache folder {path} is not available; the default folder is used."
#: Cache: a size cap outside 0 .. 65,536 MB.
CACHE_CAP_TEXT: Final = (
    f"Enter a size between 0 and {CACHE_CAP_MAX_BYTES // MiB:,} MB."  # 65,536 MB
)
#: Plot: a density threshold outside 1,000 .. 10,000,000 points.
DENSITY_THRESHOLD_TEXT: Final = (
    f"Enter a number of points between {DENSITY_THRESHOLD_MIN:,} and {DENSITY_THRESHOLD_MAX:,}."
)
#: Data: a prefetch size that is not one of the choices (the dialog offers a list, so a user
#: never sees it; a programming error or a hand-edited value does).
PREFETCH_TEXT: Final = "Choose Off, 1 screen, 2 screens or 4 screens."


def mb_text(n: int) -> str:
    """A byte count as the Settings dialog shows it: ``"512 MB"``, ``"2.0 GB"``, ``"0 B"``
    (``core.util.fmt_bytes``, the units every other size in TinyH5 uses)."""
    return fmt_bytes(int(n))


def _whole(value: object) -> int | None:
    """``value`` as a Python int (NumPy integers included); ``None`` for bools, floats, strings
    and everything else that is not an integer."""
    if isinstance(value, bool) or not isinstance(value, SupportsIndex):
        return None
    try:
        return operator.index(value)
    except TypeError:  # an ``__index__`` that refuses (a NumPy bool of an older NumPy)
        return None


def budget_bounds(ceiling: int) -> tuple[int, int]:
    """The custom memory budgets a computer with ``ceiling`` bytes of memory accepts, both ends
    included: ``(MIN_USER_BUDGET, max(512 MiB, 75 % of ceiling))`` (contract 7 #10). The 75 % is
    exact integer arithmetic (rounded down); a ceiling of 0 or less (unknown) gives 512 MiB."""
    room = max(0, int(ceiling))
    high = int(Fraction(MAX_BUDGET_FRACTION) * room)
    return MIN_USER_BUDGET, max(MIN_BUDGET_CEILING, high)


def validate_budget(n: int, ceiling: int) -> int:
    """``n`` (bytes) when it lies within :func:`budget_bounds` of ``ceiling``, as a plain int;
    else ``ValueError`` with 5.3's "Enter a budget between {lo} and {hi}." (also for a value
    that is not an integer, a bool included). 0, the stored "automatic", is not a budget."""
    lo, hi = budget_bounds(ceiling)
    value = _whole(n)
    if value is None or not lo <= value <= hi:
        raise ValueError(BUDGET_RANGE_TEXT.format(lo=mb_text(lo), hi=mb_text(hi)))
    return value


def budget_warning(n: int, ceiling: int, used: int) -> str | None:
    """5.3's warnings for a total of ``n`` bytes on a computer with ``ceiling`` bytes while
    TinyH5 uses ``used`` bytes: "This is more than half of this computer's memory ({ram}); other
    programs may slow down." when ``n`` exceeds :data:`WARN_BUDGET_FRACTION` of the ceiling,
    "TinyH5 uses {used} now. Caches shrink at once; open views keep their memory until they
    close." when ``n`` is below ``used``, both (in that order, one space apart) when both hold,
    else ``None``. The half is exact: 4 GiB of an 8 GiB ceiling is not more than half."""
    total = int(n)
    room = max(0, int(ceiling))
    texts: list[str] = []
    if room and total > Fraction(WARN_BUDGET_FRACTION) * room:
        texts.append(BUDGET_HALF_TEXT.format(ram=mb_text(room)))
    if total < int(used):
        texts.append(BUDGET_BELOW_USE_TEXT.format(used=mb_text(int(used))))
    return " ".join(texts) or None


def validate_cache_cap(n: int) -> int:
    """``n`` (bytes) when it lies in ``0 ..= CACHE_CAP_MAX_BYTES``, as a plain int; else
    ``ValueError`` with 5.3's "Enter a size between 0 and 65,536 MB." (also for a value that is
    not an integer)."""
    value = _whole(n)
    if value is None or not 0 <= value <= CACHE_CAP_MAX_BYTES:
        raise ValueError(CACHE_CAP_TEXT)
    return value


def validate_density_threshold(n: int) -> int:
    """``n`` (drawn points) when it lies in ``DENSITY_THRESHOLD_MIN ..= DENSITY_THRESHOLD_MAX``,
    as a plain int; else ``ValueError`` with 5.3's "Enter a number of points between 1,000 and
    10,000,000." (also for a value that is not an integer)."""
    value = _whole(n)
    if value is None or not DENSITY_THRESHOLD_MIN <= value <= DENSITY_THRESHOLD_MAX:
        raise ValueError(DENSITY_THRESHOLD_TEXT)
    return value


def validate_prefetch_screens(n: int) -> int:
    """``n`` when it is one of :data:`PREFETCH_CHOICES` (0, 1, 2, 4), as a plain int; else
    ``ValueError`` (:data:`PREFETCH_TEXT`)."""
    value = _whole(n)
    if value is None or value not in PREFETCH_CHOICES:
        raise ValueError(PREFETCH_TEXT)
    return value


def is_absolute_path(text: str, platform: str = sys.platform) -> bool:
    r"""Whether ``text`` names its file or folder whatever the working folder is: on Windows
    (``platform == "win32"``) a path with a drive and a root (``C:\x``, ``C:/x``) or a UNC or
    device path (``\\server\share\x``, ``\\?\C:\x``); elsewhere a path from ``/``. On
    Windows ``\x`` (a folder of the current drive) and ``C:x`` (in drive C's current folder) are
    relative, as ``pathlib`` and Python 3.13's ``ntpath.isabs`` judge them (3.12's accepts
    ``\x``). Text only: no file-system call."""
    if platform != "win32":
        return posixpath.isabs(text)
    head = text[:3].replace("/", "\\")
    return head.startswith(":\\", 1) or head.startswith("\\\\")


def cache_dir_problem(path: str) -> str | None:
    """Why ``path`` cannot be a cache folder, judged on its text alone (no file-system call, so
    any thread may ask): 5.3's "Enter an absolute folder path." for an empty or relative path
    (:func:`is_absolute_path`), one holding a NUL character, or a value that is not a string;
    ``None`` when the text is an absolute path (whether that folder can be created and written
    is the I/O thread's check, ``plot_cache.check_cache_dir``, which gives the same text for the
    same three cases)."""
    text: object = path  # a caller may hand anything (a stored value, a widget's text)
    if not isinstance(text, str) or not text or "\0" in text:
        return ABSOLUTE_FOLDER_TEXT
    if not is_absolute_path(text):
        return ABSOLUTE_FOLDER_TEXT
    return None
