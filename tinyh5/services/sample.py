"""The bundled sample file ("Open Sample File"; Qt-free, UI thread).

``importlib.resources.as_file`` gives a real path for ``tinyh5/resources/sample.h5`` whether
TinyH5 runs from a source tree, a wheel or a frozen app (where it may extract a temporary copy);
:class:`SampleFile` keeps that context open for the app's lifetime so the path stays valid while
the file is open in the viewer [S18].
"""

from __future__ import annotations

import contextlib
import os
from importlib import resources
from typing import Final

__all__ = ["SAMPLE_NAME", "SampleFile"]

SAMPLE_NAME: Final = "sample.h5"
_PACKAGE: Final = "tinyh5.resources"


class SampleFile:
    """Path of the bundled sample file, valid until :meth:`close` (UI thread)."""

    def __init__(self) -> None:
        self._stack = contextlib.ExitStack()
        try:
            resource = resources.files(_PACKAGE) / SAMPLE_NAME
            self._path: str | None = os.fspath(
                self._stack.enter_context(resources.as_file(resource))
            )
        except BaseException:
            self._stack.close()
            raise

    def path(self) -> str:
        """Absolute path of the sample file. Raises ``RuntimeError`` after :meth:`close`."""
        if self._path is None:
            raise RuntimeError("the sample file was closed")
        return os.path.abspath(self._path)

    def close(self) -> None:
        """Release the path (a temporary extracted copy is deleted); idempotent."""
        self._path = None
        self._stack.close()
