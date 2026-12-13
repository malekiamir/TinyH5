"""Name sets for the command palette's tests and timings (Milestone 5b contract 8.1.2, 8.2):
probe PL1's realistic loaded names and probe PL2's adversarial ones [PL1][PL2].

* :func:`realistic_names` is PL1's generator (``pl1_fuzzy.py``: ``c0000123``-style counters,
  ``words_with_underscores_n``, ``CamelCaseWords``, ``word123`` and Unicode-prefixed
  ``ü-word-n`` / ``日本語word-n`` / ``Grüße word-n``) with its own seeded generator instead of
  the module-level ``random`` state, so callers get the same names in any order.
* :func:`adversarial_names` gives PL2's worst cases for the score and the masks: ``"a" × 1,000``
  (queried with ``"aaaaaa"``), ``"long-name-" × 100`` (queried with ``"long"``), ``"x" × 255``
  (``"xxxx"``) and 1,000-character CJK names (``"温度センサ" × 200``, masks); each name is a
  distinct string object (no shared or interned copy hides a cost).
* :func:`split_nodes` cuts a name list into tree-node-sized lists (PL2's 50,000-node arena is
  200,000 names in nodes of 4).
"""

from __future__ import annotations

import random
from typing import Final, Literal

__all__ = [
    "ADVERSARIAL_QUERIES",
    "PL1_QUERIES",
    "WORDS",
    "adversarial_names",
    "realistic_names",
    "split_nodes",
]

#: PL1's vocabulary.
WORDS: Final = (
    "temperature",
    "pressure",
    "lat",
    "lon",
    "time",
    "index",
    "values",
    "block",
    "table",
    "image",
    "detector",
    "frame",
    "event",
    "run",
    "channel",
    "signal",
    "energy",
    "pos",
    "vel",
    "data",
    "raw",
    "calib",
    "meta",
    "group",
    "sample",
    "x",
    "y",
    "z",
    "mask",
    "flag",
)
#: PL1's queries (one to six characters, CJK, no match).
PL1_QUERIES: Final = ("t", "te", "tmp", "temp", "lat", "c00012", "deteng", "日本", "zzqx", "ime_10")

type AdversarialKind = Literal["a1000", "long_name", "x255", "cjk1000"]
#: PL2's query for each adversarial name set (the CJK set is measured for its masks; "温度"
#: is a two-character subsequence of it).
ADVERSARIAL_QUERIES: Final[dict[AdversarialKind, str]] = {
    "a1000": "aaaaaa",
    "long_name": "long",
    "x255": "xxxx",
    "cjk1000": "温度",
}


#: (repeated unit, repeats) of each adversarial kind.
_ADVERSARIAL: Final[dict[AdversarialKind, tuple[str, int]]] = {
    "a1000": ("a", 1_000),
    "long_name": ("long-name-", 100),
    "x255": ("x", 255),
    "cjk1000": ("温度センサ", 200),
}


def realistic_names(n: int, seed: int = 7) -> list[str]:
    """PL1's ``make_names(n)``: five kinds of realistic dataset names in turn."""
    rng = random.Random(seed)
    out: list[str] = []
    for i in range(n):
        r = i % 5
        if r == 0:
            out.append(f"c{i:07d}")
        elif r == 1:
            out.append("_".join(rng.sample(WORDS, 2)) + f"_{i % 977}")
        elif r == 2:
            out.append("".join(w.capitalize() for w in rng.sample(WORDS, 3)))
        elif r == 3:
            out.append(rng.choice(WORDS) + str(i))
        else:
            prefix = rng.choice(["ü-", "日本語", "Grüße ", ""])
            out.append(prefix + rng.choice(WORDS) + f"-{i % 13}")
    return out


def adversarial_names(kind: AdversarialKind, n: int) -> list[str]:
    """``n`` distinct string objects of PL2's adversarial ``kind``."""
    # the unit is a variable, so each product is built at run time (a constant expression
    # would be folded into one shared object by the compiler)
    unit, times = _ADVERSARIAL[kind]
    return [unit * times for _ in range(n)]


def split_nodes(names: list[str], per_node: int) -> list[list[str]]:
    """``names`` cut into lists of ``per_node`` names (the last may be shorter)."""
    if per_node < 1:
        raise ValueError(f"per_node must be at least 1, not {per_node}")
    return [names[i : i + per_node] for i in range(0, len(names), per_node)]
