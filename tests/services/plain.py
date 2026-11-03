"""``assert_plain(value)``: the payload rule of contract 3.3 as a test assertion.

The same walk as ``IoService(check_payloads=True)`` (``tinyh5.services.io_service.check_plain``):
no h5py object, file handle, exception, QObject, function or method anywhere in ``value``
(tuples, lists, sets, dicts, dataclass fields and object arrays, 6 levels, 10,000 objects).
"""

from __future__ import annotations

from tinyh5.services.io_service import check_plain

__all__ = ["assert_plain"]


def assert_plain(value: object) -> None:
    """Fail the test if ``value`` may not cross from the I/O thread to the UI thread."""
    try:
        check_plain(value)
    except TypeError as exc:
        raise AssertionError(str(exc)) from None
