"""Core layer: pure Python, no Qt, fully unit-testable.

Everything that touches HDF5 lives here. Dataset *values* are read by exactly one module,
``tinyh5.core.slicer``; every other module reads metadata only. See ``docs/ARCHITECTURE.md``.
"""
