"""The bundled sample file: SampleFile gives a real path; the committed ``sample.h5`` matches
its generator's structure spec and walks through core with zero errors; the generator is
deterministic; the wheel and sdist ship it (contract 4.13, 8.1) [S18][S19]."""

from __future__ import annotations

import os
import shutil
import stat
import subprocess
import sys
import tarfile
import zipfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from tinyh5.core.budget import MemoryBudget
from tinyh5.core.filehandle import LocalH5File
from tinyh5.core.nodeinfo import NodeKind, child_links, inspect_node, list_attrs
from tinyh5.services.sample import SAMPLE_NAME, SampleFile

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from fixturegen.sample import STRUCTURE, SampleObject  # noqa: E402  (needs scripts/ on the path)

COMMITTED = REPO_ROOT / "tinyh5" / "resources" / SAMPLE_NAME


@pytest.fixture
def sample() -> Iterator[SampleFile]:
    s = SampleFile()
    try:
        yield s
    finally:
        s.close()


def walk(path: Path) -> dict[str, SampleObject]:
    """Every object reachable from ``/`` through core (links not followed), checked for read
    errors on the way: inspect, attribute listing, child listing."""
    found: dict[str, SampleObject] = {}
    budget = MemoryBudget(256 * 1024 * 1024)
    with LocalH5File(path, budget) as handle:
        handle.open()
        pending = ["/"]
        while pending:
            obj_path = pending.pop(0)
            info = inspect_node(handle, obj_path, resolve_links=False)
            if info.kind is NodeKind.SOFT_LINK:
                assert info.link is not None
                found[obj_path] = SampleObject(obj_path, "soft_link", target=info.link.path)
                continue
            for attr in list_attrs(handle, obj_path):
                assert attr.error is None, f"{obj_path}@{attr.name}: {attr.error}"
            if info.kind is NodeKind.GROUP:
                found[obj_path] = SampleObject(obj_path, "group")
                base = obj_path.rstrip("/")
                pending.extend(
                    f"{base}/{link.name}" for link in child_links(handle, obj_path, 0, 1_000)
                )
            else:
                assert info.kind is NodeKind.DATASET, f"{obj_path}: {info.kind}"
                assert info.dtype_info is not None
                found[obj_path] = SampleObject(
                    obj_path, "dataset", info.shape, info.dtype_info.numpy
                )
        assert handle.alive()
    return found


def expected_structure() -> dict[str, SampleObject]:
    return {o.path: o for o in STRUCTURE}


def assert_matches_spec(path: Path) -> None:
    got = walk(path)
    expected = expected_structure()
    assert sorted(got) == sorted(expected)
    for obj_path, want in expected.items():
        have = got[obj_path]
        assert have.kind == want.kind, obj_path
        assert have.shape == want.shape, obj_path
        assert have.target == want.target, obj_path
        if want.dtype is not None:
            assert have.dtype is not None, obj_path
            assert have.dtype == want.dtype, f"{obj_path}: {have.dtype} != {want.dtype}"
            assert have.dtype.names == want.dtype.names, obj_path


def test_sample_file_path_exists(sample: SampleFile) -> None:
    path = sample.path()
    assert os.path.isabs(path)
    assert os.path.isfile(path)
    assert Path(path).name == SAMPLE_NAME
    assert Path(path).read_bytes()[:8] == b"\x89HDF\r\n\x1a\n"


def test_close_is_idempotent_and_path_raises_after() -> None:
    s = SampleFile()
    assert os.path.isfile(s.path())
    s.close()
    s.close()
    with pytest.raises(RuntimeError, match="closed"):
        s.path()


def test_committed_sample_matches_the_generator_spec() -> None:
    assert COMMITTED.is_file()
    assert 100_000 < COMMITTED.stat().st_size < 1_000_000  # about 285 KB [S19]
    assert_matches_spec(COMMITTED)


def test_sample_attributes_and_scale(sample: SampleFile) -> None:
    budget = MemoryBudget(256 * 1024 * 1024)
    with LocalH5File(sample.path(), budget) as handle:
        handle.open()
        root_attrs = {a.name: a.value for a in list_attrs(handle, "/")}
        assert root_attrs["title"] == "TinyH5 sample file"
        temp = inspect_node(handle, "/signals/temperature")
        assert [s.name for s in temp.dim_scales[0]] == ["time"]
        assert inspect_node(handle, "/signals/time").is_scale
        link = inspect_node(handle, "/links/temperature")
        assert link.kind is NodeKind.SOFT_LINK
        assert link.target_kind is NodeKind.DATASET
        image_attrs = {a.name for a in list_attrs(handle, "/images/pattern")}
        assert {"CLASS", "IMAGE_VERSION"} <= image_attrs


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX permissions")
def test_sample_opens_from_a_read_only_folder(tmp_path: Path) -> None:
    folder = tmp_path / "read only"
    folder.mkdir()
    copy = folder / SAMPLE_NAME
    shutil.copyfile(COMMITTED, copy)
    copy.chmod(stat.S_IRUSR | stat.S_IRGRP)
    folder.chmod(stat.S_IRUSR | stat.S_IXUSR)
    try:
        before = (copy.stat().st_mtime_ns, copy.read_bytes())
        assert_matches_spec(copy)
        assert (copy.stat().st_mtime_ns, copy.read_bytes()) == before
        assert sorted(p.name for p in folder.iterdir()) == [SAMPLE_NAME]
    finally:
        folder.chmod(stat.S_IRWXU)


def _generate(out: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "fixturegen.sample", str(out)],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
        cwd=out.parent.parent,
        env={**os.environ, "PYTHONPATH": str(SCRIPTS_DIR)},
    )


def test_generator_is_deterministic(tmp_path: Path) -> None:
    first, second = tmp_path / "a" / "s.h5", tmp_path / "b" / "s.h5"
    for out in (first, second):
        proc = _generate(out)
        assert proc.returncode == 0, proc.stderr
    assert first.read_bytes() == second.read_bytes()
    assert not list(tmp_path.rglob("*.partial"))
    assert_matches_spec(first)


def test_generator_is_not_part_of_the_fixture_hash() -> None:
    """Editing the sample generator must not make every generated fixture stale."""
    from fixturegen import common

    sources = {p.name for p in (SCRIPTS_DIR / "fixturegen").glob("*.py")}
    assert "sample.py" not in sources
    assert (SCRIPTS_DIR / "fixturegen" / "sample" / "__init__.py").is_file()
    assert common.generator_hash()  # still computable


def _names_in(dist: Path) -> list[str]:
    if dist.suffix == ".whl":
        with zipfile.ZipFile(dist) as zf:
            return zf.namelist()
    with tarfile.open(dist) as tf:
        return [name.split("/", 1)[1] for name in tf.getnames() if "/" in name]


def test_wheel_and_sdist_ship_the_sample_and_icons(tmp_path: Path) -> None:
    uv = shutil.which("uv")
    if uv is None:
        pytest.skip("uv is not on PATH")
    proc = subprocess.run(
        [uv, "build", "--out-dir", str(tmp_path)],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
        cwd=REPO_ROOT,
    )
    assert proc.returncode == 0, proc.stderr
    dists = sorted(tmp_path.glob("tinyh5-*.whl")) + sorted(tmp_path.glob("tinyh5-*.tar.gz"))
    assert len(dists) == 2, [p.name for p in tmp_path.iterdir()]
    for dist in dists:
        names: Any = _names_in(dist)
        assert "tinyh5/resources/sample.h5" in names, dist.name
        assert "tinyh5/resources/__init__.py" in names, dist.name
        icons = [n for n in names if n.startswith("tinyh5/resources/icons/") and n.endswith(".svg")]
        assert icons, f"{dist.name} ships no icons"
        assert not [n for n in names if "__pycache__" in n], dist.name
    with zipfile.ZipFile(dists[0]) as zf:
        entry_points = next(n for n in zf.namelist() if n.endswith("entry_points.txt"))
        assert "tinyh5 = tinyh5.app:main" in zf.read(entry_points).decode()
