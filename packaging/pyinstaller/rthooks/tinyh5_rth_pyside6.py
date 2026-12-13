# TinyH5's PySide6 runtime hook for the frozen app (Milestone 6 contract 3.2, rule 78).
#
# PyInstaller runs the runtime hooks of collected packages before the entry script, in every
# process of the frozen app: the window process, the spawned ``tinyh5-worker`` and the
# multiprocessing resource tracker. Its own ``pyi_rth_pyside6`` imports ``PySide6.QtCore`` to
# check the Qt prefix, which would load Qt into the worker. ``packaging/pyinstaller/rthooks.dat``
# registers this file for ``PySide6`` instead: the hook folders of the spec's ``hookspath`` are
# read first, and PyInstaller then skips its built-in registry entry for the same package
# ("Runtime hooks for PySide6 have already been defined. Skipping ...", expected).
#
# This hook only points Qt at the bundled plugins: ``QT_PLUGIN_PATH`` becomes
# ``<_MEIPASS>/PySide6/plugins`` on Windows and ``<_MEIPASS>/PySide6/Qt/plugins`` elsewhere. It
# imports nothing from PySide6, shiboken6 or pyqtgraph and sets nothing else: no
# ``QML2_IMPORT_PATH`` (no QML), no ``PATH`` or ``DYLD_LIBRARY_PATH`` change (no QtNetwork, so no
# OpenSSL to find), no embedded ``qt.conf`` (the PyPI wheels register their own relocatable
# prefix). The app removes the variable as soon as its ``QApplication`` exists
# (``tinyh5.services.runtime.forget_bundle_qt_environ``), so programs it starts never inherit it.
#
# The bootloader executes runtime hooks in the namespace of ``__main__``, so everything stays
# inside one function that deletes itself (PyInstaller's own hooks do the same), and the file has
# comments instead of a docstring (a docstring would become ``__main__.__doc__``).


def _tinyh5_rthook() -> None:
    import os  # noqa: PLC0415  (inside the function: nothing stays in __main__)
    import sys  # noqa: PLC0415

    root = sys._MEIPASS  # type: ignore[attr-defined]  # set by the bootloader of a frozen app
    if sys.platform.startswith("win"):
        plugins = os.path.join(root, "PySide6", "plugins")
    else:
        plugins = os.path.join(root, "PySide6", "Qt", "plugins")
    os.environ["QT_PLUGIN_PATH"] = plugins


_tinyh5_rthook()
del _tinyh5_rthook
