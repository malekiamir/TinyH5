"""TinyH5's release tools (Milestone 6): build, check, package, sign and smoke-test installers.

Every module here imports only the standard library and the other ``ship`` modules (rule 80):
no ``tinyh5``, NumPy, Qt or PyInstaller import at module level, so the stdlib-only tools also run
under a bare ``python3 -I`` on a fresh CI runner. PyInstaller runs as
``sys.executable -m PyInstaller``.

* ``ship.meta``: identifiers, targets, the version and tag checks, artifact and report names,
  ``BuildContext``, the macOS ``Info.plist`` and the file-type table (loaded by path).
* ``ship.rules``: what a bundle collects, drops, must hold and must not hold, and its size limits.
* ``ship.binfloor``: Mach-O, ELF and PE readers and the platform-floor scan.
* ``ship.bundlecheck``: the bundle check and its JSON report (``scripts/check_bundle.py``).
* ``ship.licenses``: the licence folder and ``THIRD_PARTY_NOTICES.txt``.
"""
