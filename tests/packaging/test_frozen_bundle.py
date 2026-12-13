"""The built bundle (contract 8.4; marker ``bundle``): skipped unless ``TINYH5_BUNDLE`` names one.

* ``ship.bundlecheck`` passes for the bundle's target (required and forbidden files, platform
  floor, sizes, dist-info version);
* the bundle's own ``--self-test`` on ``zoo.h5 /filters/zstd`` and on the bundled sample passes
  ``ship.smoke.check_report(expect_frozen=True)`` within the 60 s of 8.5 (240 s elsewhere, as in
  CI's smoke), writes its PNG, and on macOS, started without ``MallocLargeCache`` (and without
  the tests' re-exec guard), re-executes itself into the allocator policy (``reexec`` true,
  ``malloc_large_cache`` ``"0"``).

Run it after a build, e.g.::

    MallocLargeCache=0 TINYH5_BUNDLE=<work>/dist/TinyH5.app \
        uv run pytest tests/packaging/test_frozen_bundle.py
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any

import pytest
from ship import bundlecheck, meta, smoke

from tests.packaging.conftest import BuiltBundle
from tests.timing import limit

pytestmark = pytest.mark.bundle

#: A frozen self-test's wall time: 8.5's limit on this Mac, CI's smoke timeout elsewhere.
SELFTEST_LIMIT_MS = limit(60_000, 240_000)
_TIMEOUT_S = 300.0


def run_selftest(
    bundle: BuiltBundle, args: list[str], out: Path, name: str
) -> tuple[dict[str, Any], float, Path, subprocess.CompletedProcess[str]]:
    """Run the bundle's self-test the way ``smoke_release.py`` does (the allocator policy and
    the test hooks removed from the environment, offscreen); returns the report, the wall
    milliseconds, the screenshot path and the finished process."""
    report_path, shot = out / f"{name}.json", out / f"{name}.png"
    command = [
        str(bundle.executable),
        "--self-test",
        *args,
        "--self-test-report",
        str(report_path),
        "--self-test-shot",
        str(shot),
    ]
    env = smoke.selftest_environ(os.environ, "offscreen")
    start = time.perf_counter()
    done = subprocess.run(
        command, env=env, capture_output=True, text=True, timeout=_TIMEOUT_S, check=False
    )
    wall_ms = (time.perf_counter() - start) * 1000.0
    assert report_path.is_file(), f"no report (exit {done.returncode}):\n{done.stdout}{done.stderr}"
    report: dict[str, Any] = json.loads(report_path.read_text(encoding="utf-8"))
    return report, wall_ms, shot, done


def test_the_bundle_passes_the_bundle_check(bundle: BuiltBundle) -> None:
    report = bundlecheck.check(bundle.root, bundle.target, version=meta.project_version())
    assert report.ok, "\n".join(report.problems)
    assert report.floor.offenders == []


@pytest.mark.parametrize("which", ["zoo-zstd", "sample"])
def test_the_bundle_self_test_passes(
    bundle: BuiltBundle,
    which: str,
    fixtures: Any,
    tmp_path: Path,
    record_property: Any,
) -> None:
    args = [str(fixtures.path("zoo", "zoo.h5")), "/filters/zstd"] if which == "zoo-zstd" else []
    report, wall_ms, shot, done = run_selftest(bundle, args, tmp_path, which)
    record_property("selftest_wall_ms", round(wall_ms, 1))
    macos = meta.target_os(bundle.target) == "macos"
    problems = smoke.check_report(
        report,
        target=bundle.target,
        expect_frozen=True,
        expect_reexec=True if macos else None,
    )
    assert problems == [], "\n".join(problems) + f"\n{done.stdout}"
    assert done.returncode == 0
    assert shot.is_file()
    assert shot.stat().st_size > 0
    assert wall_ms <= SELFTEST_LIMIT_MS, f"self-test took {wall_ms:,.0f} ms"
    if macos:
        assert report["malloc_large_cache"] == "0"
        assert report["reexec"] is True
    if which == "zoo-zstd":
        assert report["object"] == "/filters/zstd"
        assert Path(str(report["file"])).name == "zoo.h5"
