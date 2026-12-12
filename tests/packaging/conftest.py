"""Packaging tests import the release tools (``ship``) from ``scripts/`` (Milestone 6, 2.5).

The ship tools are stdlib-only (rule 80); these tests never run PyInstaller, a network
download or an installer, so they run on every OS in CI's first test step.

The ``bundle`` fixture (contract 8.4) gives the built bundle named by ``TINYH5_BUNDLE``
(``TinyH5.app`` on macOS, the ``TinyH5`` folder holding ``_internal`` elsewhere, or an AppDir or
extracted AppImage holding ``AppRun``); every test that asks for it is skipped without the
variable, which is how CI's test steps leave the ``bundle`` tests out. ``TINYH5_BUNDLE_TARGET``
names the bundle's target when it is not this machine's (``macos-arm64`` on an arm64 Mac, ...).
"""

from __future__ import annotations

import os
import platform
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

#: The built bundle the ``bundle`` tests run (contract 8.4) and, optionally, its target.
BUNDLE_ENV = "TINYH5_BUNDLE"
BUNDLE_TARGET_ENV = "TINYH5_BUNDLE_TARGET"


@dataclass(frozen=True, slots=True)
class BuiltBundle:
    """A built bundle: its folder, its target and the executable a self-test starts."""

    root: Path
    target: str
    executable: Path


def host_target() -> str | None:
    """The release target this machine builds (``None`` on an unsupported system)."""
    system = platform.system()
    if system == "Darwin":
        return "macos-arm64" if platform.machine().lower() == "arm64" else "macos-x86_64"
    if system == "Windows":
        return "windows-x64"
    if system == "Linux":
        return "linux-x86_64"
    return None


def bundle_executable(root: Path, target: str) -> Path:
    """What starts the app in a bundle of ``target``: ``Contents/MacOS/TinyH5``,
    ``TinyH5.exe``, or on Linux ``AppRun`` (an AppDir or extracted AppImage) or ``TinyH5``."""
    if target.startswith("macos-"):
        return root / "Contents" / "MacOS" / "TinyH5"
    if target.startswith("windows-"):
        return root / "TinyH5.exe"
    app_run = root / "AppRun"
    return app_run if app_run.is_file() else root / "TinyH5"


@pytest.fixture(scope="session")
def bundle() -> BuiltBundle:
    """The bundle of ``TINYH5_BUNDLE``; skips the test when the variable is unset."""
    from ship import meta

    raw = os.environ.get(BUNDLE_ENV, "").strip()
    if not raw:
        pytest.skip(f"needs a built bundle: set {BUNDLE_ENV} to TinyH5.app or the TinyH5 folder")
    root = Path(raw).expanduser().absolute()
    target = os.environ.get(BUNDLE_TARGET_ENV, "").strip() or host_target()
    if target is None:
        pytest.skip(f"no release target for {sys.platform}; set {BUNDLE_TARGET_ENV}")
    if target not in meta.TARGETS:
        pytest.fail(f"{BUNDLE_TARGET_ENV}={target!r} is not one of {', '.join(meta.TARGETS)}")
    executable = bundle_executable(root, target)
    if not executable.is_file():
        pytest.fail(f"{BUNDLE_ENV}={raw} holds no executable {executable}")
    return BuiltBundle(root, target, executable)
