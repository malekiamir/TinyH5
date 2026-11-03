"""``python -m tinyh5 [FILE [/OBJECT]] ...``.

Nothing runs or imports Qt at module level: the background worker is a ``spawn`` child, which
re-imports this module as ``__mp_main__``; only the guarded block starts the application.
"""

if __name__ == "__main__":
    import multiprocessing

    multiprocessing.freeze_support()  # a frozen (PyInstaller) build's worker child stops here

    from tinyh5.app import main

    raise SystemExit(main())
