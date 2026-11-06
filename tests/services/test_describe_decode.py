"""``describe.decode_bytes``: ``format_value`` writes the same text with the hybrid decode
(``backslashreplace`` + ``display_text``) as with M2's ``surrogateescape`` decode, on every
attribute value of zoo.h5 and on rn_fast_escape.py's strings, and formats 1 MB of invalid UTF-8
about twice as fast (contract 4.2.10, RN9)."""

from __future__ import annotations

import statistics
import time
from collections.abc import Callable, Iterator
from typing import Any

import h5py
import numpy as np
import pytest

from tests.conftest import FixtureStore
from tests.timing import ui_limit
from tinyh5.core.budget import MemoryBudget
from tinyh5.core.filehandle import LocalH5File, open_file
from tinyh5.core.nodeinfo import AttrInfo, list_attrs
from tinyh5.core.util import MiB
from tinyh5.services import describe
from tinyh5.services.describe import (
    LONG_FORM_MIN_CHARS,
    PREVIEW_CHARS,
    decode_bytes,
    display_text,
    format_value,
)

#: rn_fast_escape.py's 13 strings; each is formatted short (one line) and long (keep_lines),
#: the probe's 26 cases.
SAMPLES = [
    b"",
    b"plain",
    "héllo wörld".encode(),
    b"\xff\xfe\xfd",
    b"\xc3(",
    b"\xed\xa0\x80",
    b"tab\there\nnl\r\x00\x07\x1b[0m",
    "\u0085\u009f é".encode(),
    "emoji 🚀👍🏽".encode(),
    b"a\\xffb",
    bytes(range(256)),
    bytes(np.random.default_rng(9).integers(0, 256, 5000, dtype=np.uint8)),
    ("日本語" * 100).encode() + b"\xe6\x97",
]
LIMITS = (7, PREVIEW_CHARS, LONG_FORM_MIN_CHARS, 1_000_000)


def m2_decode(raw: bytes, *, keep_lines: bool = False) -> str:
    """The decode ``format_value`` used before Milestone 3."""
    return display_text(raw.decode("utf-8", "surrogateescape"), keep_lines=keep_lines)


def formatted(
    monkeypatch: pytest.MonkeyPatch,
    decode: Callable[..., str] | None,
    values: list[tuple[object, Any]],
) -> list[str]:
    with monkeypatch.context() as patch:
        if decode is not None:
            patch.setattr(describe, "decode_bytes", decode)
        return [
            format_value(value, dtype, max_chars=limit)
            for value, dtype in values
            for limit in LIMITS
        ]


def test_decode_bytes_matches_the_m2_decode() -> None:
    for raw in SAMPLES:
        for keep_lines in (False, True):
            assert decode_bytes(raw, keep_lines=keep_lines) == m2_decode(raw, keep_lines=keep_lines)
    assert decode_bytes(b"\xff") == "\\xff"
    assert decode_bytes(b"a\\xffb") == "a\\xffb"  # a literal backslash stays as it is


def test_format_value_is_unchanged_on_the_probe_strings(monkeypatch: pytest.MonkeyPatch) -> None:
    values: list[tuple[object, Any]] = [(raw, None) for raw in SAMPLES]
    values += [(np.array(SAMPLES[:6], dtype=object), None)]  # nested: quoted strings
    values += [(np.bytes_(raw), None) for raw in SAMPLES[:5]]
    before = formatted(monkeypatch, m2_decode, values)
    after = formatted(monkeypatch, None, values)
    assert after == before


@pytest.fixture(scope="module")
def zoo(fixtures: FixtureStore) -> Iterator[LocalH5File]:
    handle = open_file(fixtures.path("zoo", "zoo.h5"), MemoryBudget(256 * MiB))
    yield handle
    handle.close()


def zoo_attributes(handle: LocalH5File, path: str) -> list[AttrInfo]:
    owners = ["/"]

    def visit(name: str, obj: object) -> None:
        if isinstance(obj, (h5py.Group, h5py.Dataset, h5py.Datatype)) and len(obj.attrs):
            owners.append("/" + name)

    with h5py.File(path, "r") as f:
        f.visititems(visit)
    found: list[AttrInfo] = []
    for owner in owners:
        found += [a for a in list_attrs(handle, owner, read_vlen=True) if a.error is None]
    return found


def test_format_value_is_unchanged_on_every_zoo_attribute(
    zoo: LocalH5File, fixtures: FixtureStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    attrs = zoo_attributes(zoo, str(fixtures.path("zoo", "zoo.h5")))
    assert len(attrs) > 60
    values: list[tuple[object, Any]] = [(a.value, a.dtype) for a in attrs if a.value is not None]
    strings = [v for v, _ in values if isinstance(v, (bytes, str, np.ndarray))]
    assert strings
    before = formatted(monkeypatch, m2_decode, values)
    after = formatted(monkeypatch, None, values)
    assert after == before


def test_one_megabyte_of_invalid_utf8(monkeypatch: pytest.MonkeyPatch) -> None:
    raw = bytes(np.random.default_rng(9).integers(128, 256, 1_000_000, dtype=np.uint8))

    def run() -> tuple[float, str]:
        times = []
        text = ""
        for _ in range(5):
            start = time.perf_counter()
            text = format_value(raw, None, max_chars=1_000_000)
            times.append((time.perf_counter() - start) * 1e3)
        return statistics.median(times), text

    hybrid_ms, hybrid = run()
    with monkeypatch.context() as patch:
        patch.setattr(describe, "decode_bytes", m2_decode)
        m2_ms, old = run()
    assert hybrid == old
    assert hybrid_ms <= ui_limit(150), (hybrid_ms, m2_ms)
    assert hybrid_ms < m2_ms, (hybrid_ms, m2_ms)
