"""Where TinyH5 keeps its settings, logs and caches (Qt-free).

``AppPaths.default()`` asks platformdirs with ``appauthor=False`` (``None`` would double the
folder on Windows) [S13]; the log folder is ``~/Library/Logs/TinyH5`` on macOS,
``%LOCALAPPDATA%\\TinyH5\\Logs`` on Windows and ``~/.local/state/TinyH5/log`` on Linux [S9].
Setting ``TINYH5_APP_DIR`` puts all three folders under that directory instead (``config``,
``log``, ``cache``), so tests and portable runs never touch the user's real folders.

Nothing here creates a directory: callers create the ones they write to.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import platformdirs

__all__ = ["APP_DIR_ENV", "APP_NAME", "AppPaths"]

APP_NAME: Final = "TinyH5"
#: Environment variable that relocates every TinyH5 folder (tests, portable use).
APP_DIR_ENV: Final = "TINYH5_APP_DIR"


@dataclass(frozen=True, slots=True)
class AppPaths:
    """The three per-user folders TinyH5 uses and the files inside them (any thread)."""

    config_dir: Path
    log_dir: Path
    cache_dir: Path

    @property
    def settings_file(self) -> Path:
        """The INI file behind :class:`tinyh5.services.settings.Settings`."""
        return self.config_dir / "settings.ini"

    @property
    def log_file(self) -> Path:
        """The rotating application log."""
        return self.log_dir / "tinyh5.log"

    @property
    def fault_log(self) -> Path:
        """Where ``faulthandler`` writes while the app runs."""
        return self.log_dir / "faulthandler.log"

    @property
    def last_crash_log(self) -> Path:
        """A non-empty ``faulthandler.log`` is moved here at the next start."""
        return self.log_dir / "last-crash.log"

    @classmethod
    def default(cls) -> AppPaths:
        """The platform folders, or the folders under ``$TINYH5_APP_DIR`` when it is set."""
        override = os.environ.get(APP_DIR_ENV, "").strip()
        if override:
            root = Path(override).expanduser().absolute()
            return cls(root / "config", root / "log", root / "cache")
        return cls(
            Path(platformdirs.user_config_dir(APP_NAME, appauthor=False)),
            Path(platformdirs.user_log_dir(APP_NAME, appauthor=False)),
            Path(platformdirs.user_cache_dir(APP_NAME, appauthor=False)),
        )
