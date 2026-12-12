"""TinyH5: a cross-platform, read-only HDF5 viewer that never loads more than it can afford.

Layers depend in one direction only: ``tinyh5.ui`` -> ``tinyh5.services`` -> ``tinyh5.core``.

``tinyh5.__version__`` (Milestone 6 contract 4.1, rule 79): the release version lives only in
``pyproject.toml``. It is read on first use from the installed package metadata (a frozen app
carries ``tinyh5-<version>.dist-info``), else from the repository's ``pyproject.toml`` (a
checkout that was never installed), else ``"0+unknown"``. Nothing is read when the package is
imported: the spawned worker imports ``tinyh5`` and never pays for ``importlib.metadata``.
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    from pathlib import Path

#: The distribution name whose metadata holds the version.
_DIST_NAME: Final = "tinyh5"
#: The version when neither the metadata nor ``pyproject.toml`` names one.
_UNKNOWN_VERSION: Final = "0+unknown"


def _pyproject_file() -> Path:
    """The repository's ``pyproject.toml`` next to the package folder (tests replace this)."""
    from pathlib import Path  # noqa: PLC0415  (nothing heavy at import: the worker imports us)

    return Path(__file__).resolve().parents[1] / "pyproject.toml"


def _pyproject_version() -> str | None:
    """``[project] version`` of :func:`_pyproject_file` when that file exists and its
    ``[project] name`` is ``tinyh5``; else ``None``."""
    import tomllib  # noqa: PLC0415

    try:
        data = tomllib.loads(_pyproject_file().read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError):
        return None
    project = data.get("project")
    if not isinstance(project, dict) or project.get("name") != _DIST_NAME:
        return None
    version = project.get("version")
    return version if isinstance(version, str) and version else None


@functools.cache
def _version() -> str:
    """The TinyH5 version: installed metadata, else ``pyproject.toml``, else ``"0+unknown"``
    (cached; tests call ``_version.cache_clear()``)."""
    import importlib.metadata  # noqa: PLC0415  (only here: rule 79, 4.1)

    try:
        return importlib.metadata.version(_DIST_NAME)
    except importlib.metadata.PackageNotFoundError:
        pass
    return _pyproject_version() or _UNKNOWN_VERSION


def __getattr__(name: str) -> str:
    """``tinyh5.__version__`` (and ``from tinyh5 import __version__``), computed on first use."""
    if name == "__version__":
        return _version()
    raise AttributeError(f"module 'tinyh5' has no attribute {name!r}")
