"""Deterministic generators for TinyH5's test fixtures.

Run through ``scripts/make_fixtures.py``. Each generator module exposes
``generate(ctx: FixtureContext) -> FixtureResult`` and can also be run on its own with
``PYTHONPATH=scripts python -m fixturegen.<module> --out DIR --profile ci``.
"""
