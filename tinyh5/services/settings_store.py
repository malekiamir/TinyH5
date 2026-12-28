"""The INI file behind :class:`tinyh5.services.settings.Settings`, written off the UI thread.

``QSettings`` writes its file on the thread that changed it, at that thread's next event-loop
pass: a lock file, a temporary file flushed to the disk (``fsync``) and a rename. Beside a large
export that flush waits for the export's data. CI's Windows runner stalled for 624.9, 682.1 and
274.9 ms (CI runs 26, 24 and 38) in the two steps of the memory session that change a setting,
with the CPU and the GIL free; on the development Mac the slowest write took 4.4 ms, and 41.9
and 78.8 ms while another process wrote 1 GB.

So :class:`SettingsStore` reads the file once, on the UI thread, and keeps the values in memory;
a change goes into a dictionary, and a thread that lives only while there is something to write
(:func:`_write_pending`) gives the changes to a ``QSettings`` of its own. Qt still writes the
file: its format, its lock file, and its merging of the changes of another TinyH5 process, whose
other keys stay. This process reads the file at its start only.

Two properties of PySide 6.9 shape the thread:

* ``QSettings.sync()`` keeps the GIL while it waits for the disk, so on any thread it stops every
  Python thread. Qt's own write, from the ``UpdateRequest`` event that ``setValue`` posts, does
  not: ``QCoreApplication.sendPostedEvents`` delivers that event on the writing thread, without
  an event loop and with the GIL released.
* Two ``QSettings`` of one path share a mutex that is held during a write: ``value()`` and
  ``setValue()`` of the second wait for it, the latter with the GIL. So the UI thread reads and
  changes plain values, and no other ``QSettings`` of the file lives beside the writer's.
"""

from __future__ import annotations

import logging
import shutil
import threading
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

from PySide6.QtCore import QByteArray, QCoreApplication, QEvent, QSettings

__all__ = ["BATCH_S", "SYNC_WAIT_S", "SettingsStore"]

log = logging.getLogger(__name__)

#: How long the writer waits for further changes before it writes (one action often changes
#: several keys: starting an export changes four). :meth:`SettingsStore.sync` cuts it short.
BATCH_S: Final = 0.05
#: How long :meth:`SettingsStore.sync` waits for the disk at most.
SYNC_WAIT_S: Final = 10.0

#: The types ``Settings`` reads its values as.
_KINDS: Final = (str, list, QByteArray)


class _Unreadable:
    """A stored value that Qt cannot convert to the type asked for."""


_UNREADABLE: Final = _Unreadable()


@dataclass(slots=True)
class _Shared:
    """What the UI thread and the writer share. Only plain values are kept here and nothing is
    done under ``wake`` but moving them, so neither thread waits for the other's work."""

    path: str
    wake: threading.Condition = field(default_factory=threading.Condition)
    pending: dict[str, object] = field(default_factory=dict)  #: changes not written yet
    clear: bool = False  #: the file is damaged: drop its content with the next write
    hurry: bool = False  #: ``sync`` waits: write now
    writing: bool = False  #: a writer runs that will look at ``pending`` again
    status: QSettings.Status = QSettings.Status.NoError  #: of the last write


def _write_pending(shared: _Shared) -> None:
    """The writer thread: write batches until nothing is pending. A batch that could not be
    written is put back under newer changes and waits for the next change or ``sync``."""
    while True:
        with shared.wake:
            shared.wake.wait_for(lambda: shared.hurry, timeout=BATCH_S)
            batch, shared.pending = shared.pending, {}
            clear, shared.clear = shared.clear, False
            if not batch and not clear:
                shared.writing = False
                return
        status = QSettings.Status.AccessError
        try:
            status = _write(shared.path, batch, clear=clear)
        except Exception:
            log.exception("writing the settings failed")
        with shared.wake:
            shared.status = status
            if status == QSettings.Status.AccessError:
                shared.pending = {**batch, **shared.pending}
                shared.clear = clear
                shared.writing = False
                return


def _write(path: str, changes: Mapping[str, object], *, clear: bool) -> QSettings.Status:
    """Write ``changes`` to the INI file on the calling thread (the module docstring says why
    through the posted event). The ``QSettings`` is created and destroyed on this thread."""
    qs = QSettings(path, QSettings.Format.IniFormat)
    if clear:
        qs.clear()
    for key, value in changes.items():
        qs.setValue(key, value)
    QCoreApplication.sendPostedEvents(qs, QEvent.Type.UpdateRequest.value)
    if QCoreApplication.instance() is None:
        qs.sync()  # Qt delivers no event without an application (scripts, tests)
    return qs.status()


class SettingsStore:
    """The values of one INI file, by key. Thread: UI, all methods."""

    def __init__(self, path: Path) -> None:
        self._shared = _Shared(str(path))
        self._writer: threading.Thread | None = None
        #: The values set in this process.
        self._set: dict[str, object] = {}
        #: The file's values at the start, as each of :data:`_KINDS`: Qt converts them as
        #: ``QSettings.value(key, type=kind)`` does.
        self._read: dict[str, dict[type, object]] = {}
        qs = QSettings(self._shared.path, QSettings.Format.IniFormat)
        self._initial_status = qs.status()
        if self._initial_status == QSettings.Status.FormatError:
            # Qt parses what it can of a damaged file, and keys from a broken section can land
            # under another name; start from defaults instead (a copy of the file is kept).
            log.warning("settings file %s is damaged; using defaults", path)
            backup = path.with_name(path.name + ".corrupt")
            try:
                shutil.copyfile(path, backup)
            except OSError as exc:
                log.warning("could not keep a copy of the damaged settings file: %s", exc)
            self._shared.clear = True
        else:
            for key in qs.allKeys():
                self._read[key] = {kind: _converted(qs, key, kind) for kind in _KINDS}

    def status(self) -> QSettings.Status:
        """The file's status when it was read if that was an error, else the last write's."""
        if self._initial_status != QSettings.Status.NoError:
            return self._initial_status
        with self._shared.wake:
            return self._shared.status

    def value(self, key: str, kind: type) -> object:
        """The value of ``key`` as ``kind`` (``str``, ``list`` or ``QByteArray``); None when
        the key is missing or its value cannot be converted (logged)."""
        if key in self._set:
            value = _as_kind(self._set[key], kind)
        elif key in self._read:
            value = self._read[key][kind]
        else:
            return None
        if value is _UNREADABLE:
            log.warning("settings key %s holds a value of the wrong type", key)
            return None
        return value

    def set_value(self, key: str, value: object) -> None:
        """Change ``key``: readable at once, on the disk soon after (:data:`BATCH_S` and the
        write itself). Never waits for the disk."""
        self._set[key] = value
        with self._shared.wake:
            self._shared.pending[key] = value
        self._ensure_writer()

    def sync(self, timeout: float = SYNC_WAIT_S) -> bool:
        """Wait until every change is on the disk, at most ``timeout`` seconds; False when it is
        not (the disk did not answer, or the file cannot be written). For the end of the
        process: the waiting thread stands still, though others run."""
        with self._shared.wake:
            waiting = bool(self._shared.pending) or self._shared.clear or self._shared.writing
            self._shared.hurry = True
            self._shared.wake.notify_all()
        try:
            if waiting:
                self._ensure_writer()
            if self._writer is not None:
                self._writer.join(timeout)
                if self._writer.is_alive():
                    return False
                self._writer = None
        finally:
            with self._shared.wake:
                self._shared.hurry = False
        with self._shared.wake:
            return not self._shared.pending and not self._shared.clear

    def _ensure_writer(self) -> None:
        with self._shared.wake:
            if self._shared.writing:
                return
            self._shared.writing = True
        self._writer = threading.Thread(
            target=_write_pending, args=(self._shared,), name="tinyh5-settings", daemon=True
        )
        self._writer.start()


def _converted(qs: QSettings, key: str, kind: type) -> object:
    try:
        return qs.value(key, None, type=kind)
    except Exception:  # Qt raises TypeError/ValueError when it cannot convert the value
        return _UNREADABLE


def _as_kind(value: object, kind: type) -> object:
    """A value set in this process as ``kind``, as ``QSettings.value(key, type=kind)`` gives
    it before a restart: numbers and booleans read as text, lists as they are."""
    if kind is str:
        if isinstance(value, bool):
            return "true" if value else "false"
        if isinstance(value, (int, str)):
            return str(value)
    elif kind is list and isinstance(value, list):
        return list(value)
    elif kind is QByteArray and isinstance(value, QByteArray):
        return QByteArray(value)
    return _UNREADABLE
