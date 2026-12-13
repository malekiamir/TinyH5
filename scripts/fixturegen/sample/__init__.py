"""The sample file shipped as ``tinyh5/resources/sample.h5`` ("Open Sample File").

Small (about 285 KB), deterministic (fixed seed, no object timestamps: two runs give identical
bytes with the same HDF5 build [S19]) and readable by HDF5 1.10 and later. It is a short tour of
what TinyH5 shows: file attributes, groups, a compound table, a 1-D signal with a dimension
scale, a ``CLASS=IMAGE`` image, a 3-D stack, variable-length UTF-8 strings, a soft link, a
scalar, and gzip + shuffle chunked storage.

Regenerate the committed file with::

    PYTHONPATH=scripts uv run python -m fixturegen.sample

(or pass an output path). This module is a package (``sample/__init__.py``) rather than
``sample.py`` on purpose: ``fixturegen.common.generator_hash`` hashes every ``*.py`` file
directly in ``scripts/fixturegen``, and the sample file is not a test fixture, so editing its
generator must not make every generated fixture stale.

:data:`STRUCTURE` is the spec ``tests/services/test_sample.py`` checks the committed file
against (paths, kinds, shapes and dtypes; not bytes).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal

import h5py
import numpy as np

__all__ = ["DEFAULT_OUT", "SEED", "STRUCTURE", "SampleObject", "generate"]

SEED: Final = 20261101
DEFAULT_OUT: Final = Path(__file__).resolve().parents[3] / "tinyh5" / "resources" / "sample.h5"

_SIGNAL_LEN: Final = 20_000
_TABLE_ROWS: Final = 5_000
_TABLE_DTYPE: Final = np.dtype(
    [("id", "<i8"), ("time", "<f8"), ("sensor", "S8"), ("value", "<f4"), ("ok", "?")]
)
_LABELS: Final = ("α", "beta", "γάμμα")


@dataclass(frozen=True, slots=True)
class SampleObject:
    """One object of the sample file as :func:`generate` writes it."""

    path: str
    kind: Literal["group", "dataset", "soft_link"]
    shape: tuple[int, ...] | None = None  #: datasets only (``()`` for a scalar)
    dtype: np.dtype[Any] | None = None  #: datasets only, as h5py reports it
    target: str | None = None  #: soft links only


STRUCTURE: Final[tuple[SampleObject, ...]] = (
    SampleObject("/", "group"),
    SampleObject("/images", "group"),
    SampleObject("/images/pattern", "dataset", (256, 256), np.dtype("u1")),
    SampleObject("/images/stack", "dataset", (8, 64, 64), np.dtype("<f4")),
    SampleObject("/links", "group"),
    SampleObject("/links/temperature", "soft_link", target="/signals/temperature"),
    SampleObject("/scalar", "dataset", (), np.dtype("<f8")),
    SampleObject("/signals", "group"),
    SampleObject("/signals/temperature", "dataset", (_SIGNAL_LEN,), np.dtype("<f4")),
    SampleObject("/signals/time", "dataset", (_SIGNAL_LEN,), np.dtype("<f8")),
    SampleObject("/strings", "group"),
    SampleObject("/strings/labels", "dataset", (len(_LABELS),), h5py.string_dtype()),
    SampleObject("/table", "dataset", (_TABLE_ROWS,), _TABLE_DTYPE),
)


def _write(f: Any) -> None:
    rng = np.random.default_rng(SEED)
    f.attrs["title"] = "TinyH5 sample file"
    f.attrs["description"] = "A small tour: tables, signals, images and attributes."
    kw: dict[str, Any] = {
        "chunks": True,
        "compression": "gzip",
        "compression_opts": 4,
        "shuffle": True,
        "track_times": False,
    }

    signals = f.create_group("signals", track_order=False)
    n = _SIGNAL_LEN
    time = signals.create_dataset("time", data=np.arange(n, dtype="f8") * 1e-3, **kw)
    time.attrs["units"] = "seconds since 2026-01-01 00:00:00"
    time.make_scale("time")
    temperature = 20 + 2 * np.sin(np.arange(n) * 2 * np.pi / 5000) + rng.normal(0, 0.2, n)
    temp = signals.create_dataset("temperature", data=temperature.astype("f4"), **kw)
    temp.attrs["units"] = "degC"
    temp.dims[0].attach_scale(time)

    rows = _TABLE_ROWS
    table = np.zeros(rows, _TABLE_DTYPE)
    table["id"] = np.arange(rows)
    table["time"] = np.arange(rows) * 0.5
    table["sensor"] = np.array([b"alpha", b"beta", b"gamma", b"delta"])[np.arange(rows) % 4]
    table["value"] = rng.normal(0, 1, rows).astype("f4")
    table["ok"] = rng.random(rows) > 0.05
    f.create_dataset("table", data=table, **kw).attrs["note"] = (
        "compound dataset: one column per field"
    )

    yy, xx = np.mgrid[0:256, 0:256]
    pattern = ((np.sin(xx / 17.0) + np.cos(yy / 23.0) + 2) * 63).astype("u1")
    image = f.create_dataset("images/pattern", data=pattern, **kw)
    image.attrs["CLASS"] = np.bytes_("IMAGE")
    image.attrs["IMAGE_VERSION"] = np.bytes_("1.2")
    cube = rng.normal(0, 1, (8, 64, 64)).astype("f4")
    f.create_dataset("images/stack", data=cube, **kw)

    labels = np.array(list(_LABELS), dtype=h5py.string_dtype())
    f.create_dataset("strings/labels", data=labels, track_times=False)
    f["links/temperature"] = h5py.SoftLink("/signals/temperature")
    f.create_dataset("scalar", data=np.float64(3.14159), track_times=False)


def generate(out: Path | str) -> Path:
    """Write the sample file to ``out`` (atomically: ``<out>.partial`` then rename)."""
    final = Path(out)
    final.parent.mkdir(parents=True, exist_ok=True)
    partial = final.with_name(final.name + ".partial")
    partial.unlink(missing_ok=True)
    try:
        with h5py.File(partial, "w", libver=("earliest", "v110"), track_order=False) as f:
            _write(f)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    os.replace(partial, final)
    return final
