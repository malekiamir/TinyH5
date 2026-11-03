"""Theming: tokens, QPalette, focus-ring style, fonts, tinted SVG icons, OS scheme following.

``log_override_error`` is the shared handler for exceptions raised inside Python overrides
that Qt calls (paint, event and icon-engine methods; contract 3.7): it logs the traceback once
per (class, method) so a broken paint cannot flood the log at 60 frames per second.
"""

from __future__ import annotations

import logging
import threading

_log = logging.getLogger("tinyh5.ui")
_reported: set[tuple[str, str]] = set()
_reported_lock = threading.Lock()


def log_override_error(owner: object, method: str) -> None:
    """Log the exception being handled, once per (class of ``owner``, ``method``). Any thread.

    Call it from an ``except Exception:`` block; the caller then returns its safe default.
    """
    key = (type(owner).__qualname__, method)
    with _reported_lock:
        if key in _reported:
            return
        _reported.add(key)
    _log.exception("%s.%s failed (further failures of this method are not logged)", *key)
