"""The settings file is written off the UI thread (:mod:`tinyh5.services.settings_store`).

A slow disk is played by the lock file Qt takes for each write (``settings.ini.lock``): while
another process holds it, a write waits as it does for a disk busy with an export. The holder is
another process so that a regression fails the test instead of hanging it: this one could not
release a lock from a thread that waits for it with the GIL.
"""

from __future__ import annotations

import contextlib
import itertools
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import pytest
from PySide6.QtCore import QByteArray, QCoreApplication, QEventLoop, QSettings, QTimer

from tests.timing import limit
from tinyh5.services import settings_store
from tinyh5.services.settings import Settings
from tinyh5.services.settings_store import BATCH_S, SettingsStore

#: How long the holder keeps the lock, and the longest pause allowed meanwhile (strict, relaxed).
HOLD_S = 1.0
PAUSE_MS = (50.0, 250.0)

_HOLDER = """
import sys, time
from PySide6.QtCore import QLockFile
lock = QLockFile(sys.argv[1])
assert lock.lock()
print("held", flush=True)
sys.stdin.readline()
time.sleep(float(sys.argv[2]))
lock.unlock()
print("released", flush=True)
"""

_OTHER_WINDOW = """
import sys
from pathlib import Path
from tinyh5.services.settings import Settings
s = Settings(Path(sys.argv[1]))
s.set_theme("light")
s.set_float_decimals(3)
s.sync()
"""


@contextlib.contextmanager
def held_lock(ini: Path) -> Iterator[subprocess.Popen[str]]:
    """Another process holds ``ini``'s lock from now until :data:`HOLD_S` after a line on its
    standard input."""
    ini.parent.mkdir(parents=True, exist_ok=True)
    holder = subprocess.Popen(
        [sys.executable, "-c", _HOLDER, f"{ini}.lock", str(HOLD_S)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    assert holder.stdin is not None
    assert holder.stdout is not None
    try:
        assert holder.stdout.readline().strip() == "held"
        yield holder
    finally:
        holder.stdin.close()
        try:
            holder.wait(timeout=30)
        except subprocess.TimeoutExpired:
            holder.kill()
            holder.wait()
        holder.stdout.close()


def let_go(holder: subprocess.Popen[str]) -> None:
    """The holder releases the lock :data:`HOLD_S` from now."""
    assert holder.stdin is not None
    holder.stdin.write("\n")
    holder.stdin.flush()


def writers() -> list[threading.Thread]:
    return [t for t in threading.enumerate() if t.name == "tinyh5-settings"]


def test_a_slow_disk_does_not_hold_the_ui_thread_up(qapp: QCoreApplication, tmp_path: Path) -> None:
    """While a write waits, the event loop turns, values change and read back at once and other
    Python threads run (a write that kept the GIL would stop all of them)."""
    ini = tmp_path / "settings.ini"
    s = Settings(ini)
    with held_lock(ini) as holder:
        turns: list[int] = []
        timer = QTimer()
        timer.setInterval(5)
        timer.timeout.connect(lambda: turns.append(time.perf_counter_ns()))
        beats: list[int] = []
        stop = threading.Event()

        def beat() -> None:
            while not stop.wait(0.005):
                beats.append(time.perf_counter_ns())

        other = threading.Thread(target=beat, name="test-other-thread")
        loop = QEventLoop()
        timer.start()
        other.start()
        changes: list[float] = []
        let_go(holder)
        t_set = time.perf_counter()
        s.set_export_format("npy")  # what starting an export changes
        s.set_export_header(False)
        changes.append((time.perf_counter() - t_set) * 1000)

        def change() -> None:  # in the middle of the wait
            t0 = time.perf_counter()
            s.set_dataset_tab("plot")
            assert s.dataset_tab() == "plot"
            assert s.export_format() == "npy"
            changes.append((time.perf_counter() - t0) * 1000)

        QTimer.singleShot(int(HOLD_S * 500), change)
        QTimer.singleShot(int(HOLD_S * 800), loop.quit)
        loop.exec()
        waiting = not ini.exists() and len(writers()) == 1
        timer.stop()
        stop.set()
        other.join()
    pauses = {
        name: max(b - a for a, b in itertools.pairwise(at)) / 1e6
        for name, at in (("event loop", turns), ("other thread", beats))
    }
    pauses["setters"] = max(changes)
    assert max(pauses.values()) <= limit(*PAUSE_MS), pauses
    assert len(changes) == 2
    assert waiting, "the write did not wait for the lock: the test measured nothing"
    s.sync()
    text = ini.read_text("utf-8").splitlines()
    assert {"format=npy", "header=false", "dataset_tab=plot"} <= set(text)


def test_changes_are_written_without_sync_and_the_thread_ends(
    qapp: QCoreApplication, tmp_path: Path
) -> None:
    ini = tmp_path / "settings.ini"
    s = Settings(ini)
    assert writers() == []  # nothing to write, no thread
    s.set_theme("dark")
    deadline = time.perf_counter() + 10
    while writers() and time.perf_counter() < deadline:
        time.sleep(0.005)
    assert writers() == []
    assert "theme=dark" in ini.read_text("utf-8")
    s.set_theme("light")  # a later change starts another one
    s.sync()
    assert "theme=light" in ini.read_text("utf-8")
    assert writers() == []


def test_a_burst_of_changes_is_one_write(
    qapp: QCoreApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    batches: list[dict[str, object]] = []
    real = settings_store._write

    def counted(path: str, changes: dict[str, object], *, clear: bool) -> QSettings.Status:
        batches.append(dict(changes))
        return real(path, changes, clear=clear)

    monkeypatch.setattr(settings_store, "_write", counted)
    monkeypatch.setattr(settings_store, "BATCH_S", 5.0)  # sync cuts it short
    s = Settings(tmp_path / "settings.ini")
    s.set_export_format("npy")
    s.set_export_row_numbers(False)
    s.set_export_header(False)
    s.set_export_format("csv")
    t0 = time.perf_counter()
    s.sync()
    assert time.perf_counter() - t0 < 4.0
    assert batches == [
        {"export/format": "csv", "export/row_numbers": False, "export/header": False}
    ]
    s.sync()  # nothing changed: nothing written
    assert len(batches) == 1
    assert BATCH_S <= 0.25


def test_a_write_that_fails_is_tried_again(qapp: QCoreApplication, tmp_path: Path) -> None:
    """The folder cannot be made (a file has its name): the change stays, readable, and the next
    ``sync`` writes it once the folder can be."""
    blocker = tmp_path / "folder"
    blocker.write_text("in the way", encoding="utf-8")
    ini = blocker / "settings.ini"
    store = SettingsStore(ini)
    store.set_value("ui/theme", "dark")
    assert store.sync() is False
    assert store.status() == QSettings.Status.AccessError
    assert store.value("ui/theme", str) == "dark"
    blocker.unlink()
    store.set_value("grid/pin_index", False)
    assert store.sync() is True
    assert store.status() == QSettings.Status.NoError
    text = ini.read_text("utf-8")
    assert "theme=dark" in text
    assert "pin_index=false" in text


def test_sync_gives_up_on_a_disk_that_does_not_answer(
    qapp: QCoreApplication, tmp_path: Path
) -> None:
    ini = tmp_path / "settings.ini"
    store = SettingsStore(ini)
    with held_lock(ini) as holder:
        store.set_value("ui/theme", "dark")
        t0 = time.perf_counter()
        assert store.sync(0.2) is False
        assert 0.15 <= time.perf_counter() - t0 <= limit(0.5, 5.0)
        let_go(holder)
        assert store.sync(30.0) is True
    assert "theme=dark" in ini.read_text("utf-8")


def test_another_process_keeps_its_changes(qapp: QCoreApplication, tmp_path: Path) -> None:
    """Two running TinyH5 windows share the file: a write changes this one's keys only."""
    ini = tmp_path / "settings.ini"
    mine = Settings(ini)
    mine.set_theme("dark")
    mine.sync()
    done = subprocess.run(
        [sys.executable, "-c", _OTHER_WINDOW, str(ini)],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    mine.set_pin_index(False)
    mine.sync()
    assert mine.theme() == "dark"  # read at its start only
    again = Settings(ini)
    assert (again.theme(), again.float_decimals(), again.pin_index()) == ("light", 3, False)


def test_values_read_as_qsettings_reads_them(qapp: QCoreApplication, tmp_path: Path) -> None:
    """Each kind of value ``Settings`` stores, set in this process and read from the file."""
    ini = tmp_path / "settings.ini"
    store = SettingsStore(ini)
    values: dict[str, tuple[object, type, object]] = {
        "a/true": (True, str, "true"),
        "a/false": (False, str, "false"),
        "a/int": (1 << 40, str, str(1 << 40)),
        "a/text": ("a, b; c # é 数据", str, "a, b; c # é 数据"),
        "a/list": (["x", "y,z"], list, ["x", "y,z"]),
        "a/bytes": (QByteArray(b"\x00\xff;"), QByteArray, QByteArray(b"\x00\xff;")),
    }
    for key, (value, _kind, _expected) in values.items():
        store.set_value(key, value)
    fresh_reads = {key: store.value(key, kind) for key, (_v, kind, _e) in values.items()}
    assert fresh_reads == {key: expected for key, (_v, _k, expected) in values.items()}
    assert store.sync() is True
    after = SettingsStore(ini)
    reads = {key: after.value(key, kind) for key, (_v, kind, _e) in values.items()}
    assert reads == fresh_reads
    assert after.value("a/missing", str) is None
