"""wide_group.h5, generated at the ci profile into a temporary directory."""

from __future__ import annotations

import dataclasses
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest
from fixturegen import wide_group
from fixturegen.common import PROFILES, FixtureContext, Profile, read_manifest

from tests.guard import allow_direct_reads

MAKE_FIXTURES = Path(__file__).resolve().parents[2] / "scripts" / "make_fixtures.py"
CI_CHILDREN = PROFILES["ci"].children
#: Past link 1,441,792 /wide's local heap no longer fits HDF5's default 32 MiB metadata cache
#: and is written out on every insertion (about 4 ms per link): 1,500,000 links then take about
#: 4 minutes instead of a few seconds.
STALL_CHILDREN = 1_500_000
STALL_LIMIT_S = 90.0
LONG_NAME = ("long-name-" * 100)[:1000]
EXTRAS = ["ü-c", "日本語", "name with spaces", LONG_NAME]

Generated = tuple[Path, dict[str, Any]]


def _generate(out: Path, profile: Profile) -> Generated:
    ctx = FixtureContext(out, profile, verbose=False)
    with allow_direct_reads():  # the generator verifies its own output by reading it back
        result = wide_group.generate(ctx)
    assert result.name == "wide_group"
    assert result.files == ["wide_group.h5"]
    info = json.loads(json.dumps(result.info))
    assert info == result.info
    return out / "wide_group.h5", info


@pytest.fixture(scope="module")
def wide(tmp_path_factory: pytest.TempPathFactory) -> Generated:
    return _generate(tmp_path_factory.mktemp("wide_group"), PROFILES["ci"])


def _native_names(group: h5py.Group, start: int, count: int) -> list[str]:
    """``count`` link names from position ``start`` in the group's native (storage) order."""
    names: list[str] = []

    def take(name: bytes) -> int | None:
        names.append(name.decode("utf-8"))
        return 1 if len(names) == count else None

    group.id.links.iterate(take, idx_type=h5py.h5.INDEX_NAME, order=h5py.h5.ITER_NATIVE, idx=start)
    return names


def _addr(loc: Any, name: str) -> int:
    return int(h5py.h5o.get_info(loc, name.encode("utf-8")).addr)


def test_child_count_includes_extras(wide: Generated) -> None:
    path, info = wide
    assert info["numbered_children"] == CI_CHILDREN
    assert info["children"] == CI_CHILDREN + 4
    with h5py.File(path, "r") as f:
        group = f["/wide"]
        assert len(group) == info["children"]
        assert int(group.id.get_num_objs()) == CI_CHILDREN + 4


def test_first_last_and_extra_names(wide: Generated) -> None:
    path, info = wide
    assert info["name_format"] == "c{i:07d}"
    assert info["extra_names"] == EXTRAS
    assert info["first_name"] == "c0000000"
    assert info["last_name"] == "日本語"
    total = CI_CHILDREN + 4
    with h5py.File(path, "r") as f:
        group = f["/wide"]
        head = _native_names(group, 0, 3)
        tail = _native_names(group, CI_CHILDREN - 1, 5)
        for name in EXTRAS:
            assert name in group
        assert f"c{CI_CHILDREN - 1:07d}" in group
        assert f"c{CI_CHILDREN:07d}" not in group
        assert _native_names(group, total - 1, 1) == ["日本語"]
    assert head == ["c0000000", "c0000001", "c0000002"]
    # Symbol tables keep names in byte order: the extras sort after every c-name.
    assert tail == [f"c{CI_CHILDREN - 1:07d}", LONG_NAME, "name with spaces", "ü-c", "日本語"]
    assert len(LONG_NAME) == 1000


def test_children_are_hard_links_into_the_pool(wide: Generated) -> None:
    path, info = wide
    assert info["pool"] == "/_pool"
    assert info["pool_size"] == 64
    with h5py.File(path, "r") as f:
        pool = f["/_pool"]
        group = f["/wide"]
        assert sorted(pool) == [f"d{k:02d}" for k in range(64)]
        pool_addr = [_addr(pool.id, f"d{k:02d}") for k in range(64)]
        for i in (0, 1, 63, 64, 65, 12_345, CI_CHILDREN - 1):
            link = group.id.links.get_info(f"c{i:07d}".encode())
            assert link.type == h5py.h5l.TYPE_HARD
            assert _addr(group.id, f"c{i:07d}") == pool_addr[i % 64]
        for k, name in enumerate(EXTRAS):
            assert _addr(group.id, name) == pool_addr[k]
        # Reference counts prove every link was created: 1 (pool) + c-links + extras.
        rc0 = int(h5py.h5o.get_info(pool.id, b"d00").rc)
        rc63 = int(h5py.h5o.get_info(pool.id, b"d63").rc)
        dtypes = {str(pool[f"d{k:02d}"].dtype) for k in range(64)}
        shapes = {pool[f"d{k:02d}"].shape for k in range(64)}
    assert rc0 == 1 + len(range(0, CI_CHILDREN, 64)) + 1
    assert rc63 == 1 + len(range(63, CI_CHILDREN, 64))
    assert len(dtypes) >= 12
    assert shapes == {(), (3,), (2, 3), (2, 2, 2)}
    assert [d["name"] for d in info["pool_datasets"]] == [f"d{k:02d}" for k in range(64)]


def test_deep_leaf_1024_levels(wide: Generated) -> None:
    path, info = wide
    depth = PROFILES["ci"].depth
    assert depth == info["depth"] == 1024
    expected = "/deep/" + "/".join(f"l{i}" for i in range(depth)) + "/leaf"
    assert info["leaf"] == expected
    with h5py.File(path, "r") as f:
        leaf = f[info["leaf"]]
        assert leaf.shape == ()
        assert leaf.dtype == np.dtype("<i4")
        assert int(leaf.attrs["depth"]) == 1024
        with allow_direct_reads():
            value = int(leaf[()])
        group = f["/deep"]
        for level in range(depth):  # iterative walk, one level at a time
            assert len(group) == 1
            group = group[f"l{level}"]
        assert list(group) == ["leaf"]
    assert value == 42 == info["leaf_value"]


def test_groups_are_old_style_symbol_tables(wide: Generated) -> None:
    path, info = wide
    assert info["storage"] == "symbol_table"
    assert info["libver"] == "earliest"
    with path.open("rb") as fh:
        assert fh.read(9)[8] == 0  # superblock version 0
    with h5py.File(path, "r") as f:
        for name in ("/wide", "/_pool", "/deep", "/deep/l0"):
            hdr = h5py.h5o.get_info(f[name].id).hdr
            present = int(hdr.mesg.present)
            assert int(hdr.version) == 1, name
            assert present & (1 << 0x11), f"{name} has no symbol-table message"
            assert not present & (1 << 0x02), f"{name} has a link-info message"
        assert int(f["/wide"].id.get_create_plist().get_link_creation_order()) == 0


def test_generation_is_deterministic(tmp_path: Path, wide: Generated) -> None:
    path, info = wide
    again, again_info = _generate(tmp_path, PROFILES["ci"])
    assert again_info == info
    assert again.read_bytes() == path.read_bytes()


def test_no_children_and_shallow_depth(tmp_path: Path) -> None:
    profile = dataclasses.replace(PROFILES["ci"], children=0, depth=0)
    path, info = _generate(tmp_path, profile)
    assert info["children"] == 4
    assert info["first_name"] == LONG_NAME
    assert info["last_name"] == "日本語"
    assert info["leaf"] == "/deep/leaf"
    with h5py.File(path, "r") as f:
        assert sorted(f["/wide"], key=lambda n: n.encode("utf-8")) == sorted(
            EXTRAS, key=lambda n: n.encode("utf-8")
        )
        assert int(f["/deep/leaf"].attrs["depth"]) == 0


@pytest.mark.parametrize(("children", "depth"), [(10**7 + 1, 4), (-1, 4), (10, -1)])
def test_rejects_bad_sizes(tmp_path: Path, children: int, depth: int) -> None:
    profile = dataclasses.replace(PROFILES["ci"], children=children, depth=depth)
    with pytest.raises(ValueError, match=r"children|depth"):
        wide_group.generate(FixtureContext(tmp_path, profile, verbose=False))
    assert list(tmp_path.iterdir()) == []


def test_helpers() -> None:
    assert wide_group.child_name(7) == "c0000007"
    assert wide_group.leaf_path(2) == "/deep/l0/l1/leaf"
    assert wide_group.links_to(0, 130) == 3 + 1
    assert wide_group.links_to(63, 130) == 2
    assert wide_group.links_to(5, 3) == 0
    assert wide_group.name_order(["日本語", "b", "a"]) == ["a", "b", "日本語"]


def test_raises_the_metadata_cache_of_the_file_it_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    caches: list[int] = []

    class RecordingFile(h5py.File):  # type: ignore[misc]  # h5py is untyped
        def close(self) -> None:
            if self.id.valid and self.mode == "r+":  # the file generate() writes
                caches.append(int(self.id.get_mdc_config().max_size))
            super().close()

    monkeypatch.setattr(h5py, "File", RecordingFile)
    _generate(tmp_path, dataclasses.replace(PROFILES["ci"], children=10, depth=1))
    # HDF5's ceiling: a larger max_size is rejected, and the default is 32 MiB.
    assert caches == [wide_group.METADATA_CACHE_BYTES] == [128 * 2**20]


@pytest.mark.slow
def test_more_links_than_the_default_metadata_cache_holds(tmp_path: Path) -> None:
    command = [
        sys.executable,
        str(MAKE_FIXTURES),
        "--ci",
        "--only",
        "wide_group",
        "--children",
        str(STALL_CHILDREN),
        "--depth",
        "1",
        "--quiet",
        "--out",
        str(tmp_path),
    ]
    try:  # a subprocess, so that a stall fails this test instead of the session's timeout
        proc = subprocess.run(
            command, capture_output=True, text=True, timeout=STALL_LIMIT_S, check=False
        )
    except subprocess.TimeoutExpired:
        pytest.fail(f"generating {STALL_CHILDREN:,} links took more than {STALL_LIMIT_S:.0f} s")
    finally:
        for path in tmp_path.glob("wide_group.h5*"):  # about 170 MB
            path.unlink()
    assert proc.returncode == 0, proc.stderr
    info = read_manifest(tmp_path)["fixtures"]["wide_group"]["info"]
    assert info["numbered_children"] == STALL_CHILDREN  # the generator verified the file
    assert info["last_name"] == "日本語"
