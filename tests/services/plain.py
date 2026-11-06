"""``assert_plain(value)``: the payload rule of contract 3.3 as a test assertion.

The same walk as ``IoService(check_payloads=True)`` (``tinyh5.services.io_service.check_plain``):
no h5py object, file handle, exception, QObject, function or method anywhere in ``value``
(tuples, lists, sets, dicts, dataclass fields, object arrays and the object fields of
structured arrays, 6 levels, 10,000 objects). ``max_items=None`` walks every object, as the
grid payload tests do (M3 contract 4.2.6: a reference array placed after 12,000 plain objects
must still be seen [V6]).
"""

from __future__ import annotations

from tinyh5.services.io_service import PAYLOAD_MAX_ITEMS, check_plain

__all__ = ["assert_plain"]


def assert_plain(value: object, *, max_items: int | None = PAYLOAD_MAX_ITEMS) -> None:
    """Fail the test if ``value`` may not cross from the I/O thread to the UI thread.
    ``max_items`` bounds the objects inspected (``None``: no bound)."""
    try:
        check_plain(value, max_items=max_items)
    except TypeError as exc:
        raise AssertionError(str(exc)) from None
