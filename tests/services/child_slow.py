"""A background-worker start hook that slows the child's image overview and export steps
(Milestone 5a gate 3 (a), (c)), so a real ``/sparse`` build (about a dozen read steps, 0.2 s at
full speed) or a big_table export lasts long enough to be stopped, restarted, cancelled or
killed in the middle.

``TINYH5_CHILD_HOOK=tests.services.child_slow:install`` installs the read-path guard (as
``tests.guard:install`` does) and, when :data:`STEP_MS_ENV` (or :data:`EXPORT_STEP_MS_ENV`)
holds a number of milliseconds, sleeps that long before every ``image_scan.overview_step`` (or
``export_jobs.export_step``) in the child (``worker_main`` calls both through their modules, so
the patch reaches the step jobs). The sleep happens before the step's own ``check()``, so a
cancel still answers within one sleep plus one step. Nothing here imports Qt: the child's
readiness PING must keep reporting no Qt module.

Thread: the worker's job thread (the child has one).
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from typing import Any, Final

from tests import guard

STEP_MS_ENV: Final = "TINYH5_TEST_IMAGE_STEP_MS"
EXPORT_STEP_MS_ENV: Final = "TINYH5_TEST_EXPORT_STEP_MS"
HOOK: Final = "tests.services.child_slow:install"


def _slowed(real: Callable[..., Any], delay: float) -> Callable[..., Any]:
    def step(*args: Any, **kwargs: Any) -> Any:
        time.sleep(delay)
        return real(*args, **kwargs)

    return step


def _delay(env: str) -> float | None:
    raw = os.environ.get(env, "")
    return max(0.0, float(raw)) / 1e3 if raw else None


def install() -> None:
    """The guard, then the slowed steps (those whose variable is set). Runs once at the
    worker's start."""
    guard.install()
    from tinyh5.services import export_jobs, image_scan

    delay = _delay(STEP_MS_ENV)
    if delay is not None:
        image_scan.overview_step = _slowed(image_scan.overview_step, delay)
    delay = _delay(EXPORT_STEP_MS_ENV)
    if delay is not None:
        export_jobs.export_step = _slowed(export_jobs.export_step, delay)
