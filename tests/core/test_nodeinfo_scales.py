"""Dimension-scale paths without ``H5Iget_name`` (M3 contract 4.1.4, 8.1.1; fact V1).

``h5py.h5i.get_name`` (and ``h5r.get_name``) raise for every test of this module: a scale's
path comes from the hard link named after its NAME in the dataset's group or an ancestor, else
from a scan of at most ``SCALE_SCAN_LINKS`` links per group, else it is ``None``.
"""

from __future__ import annotations

import statistics
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest

from tests.conftest import FixtureStore
from tests.timing import limit
from tinyh5.core.budget import MemoryBudget
from tinyh5.core.filehandle import LocalH5File, open_file
from tinyh5.core.nodeinfo import SCALE_SCAN_LINKS, NodeKind, ScaleRef, inspect_node
from tinyh5.core.util import MiB

PHANTOM = "This is a netCDF dimension but not a netCDF variable.        10"

# Built in a child process (the 100,000-link group takes about a second to write).
MAKE_FILES = """
import sys
import h5py
import numpy as np

out = sys.argv[1]
phantom = sys.argv[2]
# 100,000 links sort before the scale's group: H5Iget_name took 157.8 ms here [V1].
with h5py.File(out + "/behind.h5", "w", libver="earliest") as f:
    target = f.create_dataset("t/target", data=np.zeros(1))
    a = f.create_group("a")
    for i in range(100_000):
        a[f"l{i:06d}"] = target
    z = f.create_group("z")
    scale = z.create_dataset("time", data=np.arange(24.0))
    scale.make_scale("time")
    z.create_dataset("temp", data=np.zeros((24, 4))).dims[0].attach_scale(scale)
# 1,002 links of the dataset's own group sort before a scale whose NAME is not its link.
with h5py.File(out + "/capped.h5", "w", libver="earliest") as f:
    target = f.create_dataset("t/target", data=np.zeros(1))
    g = f.create_group("g")
    for i in range(1_002):
        g[f"l{i:06d}"] = target
    scale = g.create_dataset("zz_time", data=np.arange(24.0))
    scale.make_scale("time axis")
    g.create_dataset("temp", data=np.zeros((24, 4))).dims[0].attach_scale(scale)
# A netCDF dimension without a variable in the root group, used by /grp/sub/t whose group
# holds 1,000 other links.
with h5py.File(out + "/netcdf.h5", "w", libver="earliest") as f:
    target = f.create_dataset("t/target", data=np.zeros(1))
    for i in range(50):
        f[f"r{i:03d}"] = target
    lat = f.create_dataset("lat", data=np.zeros(10))
    lat.make_scale(phantom)
    sub = f.require_group("grp/sub")
    for i in range(1_000):
        sub[f"v{i:04d}"] = target
    sub.create_dataset("t", data=np.zeros((10, 2))).dims[0].attach_scale(lat)
"""


@pytest.fixture(autouse=True)
def no_name_lookups(monkeypatch: pytest.MonkeyPatch) -> None:
    def forbidden(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("H5Iget_name / H5Rget_name must not be called")

    monkeypatch.setattr(h5py.h5i, "get_name", forbidden)
    monkeypatch.setattr(h5py.h5r, "get_name", forbidden)


@pytest.fixture
def budget() -> MemoryBudget:
    return MemoryBudget(256 * MiB)


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("scales")
    subprocess.run([sys.executable, "-c", MAKE_FILES, str(out), PHANTOM], check=True, timeout=240)
    return out


@pytest.fixture
def small(tmp_path: Path, budget: MemoryBudget) -> Iterator[LocalH5File]:
    """Small cases: NAME not a link name, no NAME, a NAME link to another object, a scale in
    an ancestor, unicode names, and links to a scaled dataset."""
    path = tmp_path / "small.h5"
    with h5py.File(tmp_path / "other.h5", "w") as f:
        scale = f.create_dataset("dims/x", data=np.arange(3.0))
        scale.make_scale("x axis")
        f.create_dataset("dims/data", data=np.zeros((3, 2))).dims[0].attach_scale(scale)
    with h5py.File(path, "w") as f:
        x = f.create_dataset("dims/x", data=np.arange(3.0))
        x.make_scale("x axis")
        y = f.create_dataset("dims/y", data=np.arange(2.0))
        y.make_scale()
        data = f.create_dataset("dims/data", data=np.zeros((3, 2)))
        data.dims[0].attach_scale(x)
        data.dims[1].attach_scale(y)
        # A link named after the NAME that leads elsewhere: the scan finds the real one.
        f.create_dataset("mixed/time", data=np.zeros(5))
        t_axis = f.create_dataset("mixed/t_axis", data=np.arange(5.0))
        t_axis.make_scale("time")
        f.create_dataset("mixed/v", data=np.zeros(5)).dims[0].attach_scale(t_axis)
        # The NAME is a link in an ancestor (the root).
        top = f.create_dataset("root_scale", data=np.arange(4.0))
        top.make_scale("root_scale")
        f.create_dataset("a/b/deep", data=np.zeros(4)).dims[0].attach_scale(top)
        # Two scales whose NAMEs are not links, in one group: one resumable scan finds both.
        rows = f.create_dataset("multi/b_rows", data=np.arange(3.0))
        rows.make_scale("row axis")
        cols = f.create_dataset("multi/a_cols", data=np.arange(2.0))
        cols.make_scale("column axis")
        both = f.create_dataset("multi/z_data", data=np.zeros((3, 2)))
        both.dims[0].attach_scale(rows)
        both.dims[1].attach_scale(cols)
        both.dims[1].attach_scale(rows)  # two scales on one dimension
        # Unicode NAME and link name.
        uni = f.create_dataset("uni/日本語 time", data=np.arange(2.0))
        uni.make_scale("日本語 time")
        f.create_dataset("uni/värde", data=np.zeros(2)).dims[0].attach_scale(uni)
        # Links to the scaled dataset.
        f["links/soft_abs"] = h5py.SoftLink("/dims/data")
        f["dims/soft_rel"] = h5py.SoftLink("data")
        f["alias"] = f["dims"]  # a second hard link to the group
        f["links/ext"] = h5py.ExternalLink("other.h5", "/dims/data")
    with open_file(path, budget) as handle:
        yield handle


def address(handle: LocalH5File, path: str) -> int:
    info = inspect_node(handle, path)
    assert info.address is not None
    return info.address.addr


# ------------------------------------------------------------------------------ the rules
def test_scale_behind_100000_links(built: Path, budget: MemoryBudget) -> None:
    times: list[float] = []
    for _ in range(5):
        with open_file(built / "behind.h5", budget) as handle:
            start = time.perf_counter()
            info = inspect_node(handle, "/z/temp")
            times.append((time.perf_counter() - start) * 1e3)
            assert info.dim_scales == ((ScaleRef("time", "/z/time"),), ())
            assert info.dim_scales[0][0].addr == address(handle, "/z/time")
    assert statistics.median(times) <= limit(5, 25)


def test_name_that_is_not_a_link_is_found_by_the_scan(small: LocalH5File) -> None:
    data = inspect_node(small, "/dims/data")
    assert data.dim_scales == (
        (ScaleRef("x axis", "/dims/x"),),
        (ScaleRef("y", "/dims/y"),),  # no NAME: named after the link found
    )
    assert [s[0].addr for s in data.dim_scales] == [
        address(small, "/dims/x"),
        address(small, "/dims/y"),
    ]
    mixed = inspect_node(small, "/mixed/v")
    assert mixed.dim_scales == ((ScaleRef("time", "/mixed/t_axis"),),)
    assert inspect_node(small, "/multi/z_data").dim_scales == (
        (ScaleRef("row axis", "/multi/b_rows"),),
        (ScaleRef("column axis", "/multi/a_cols"), ScaleRef("row axis", "/multi/b_rows")),
    )
    assert inspect_node(small, "/a/b/deep").dim_scales == (
        (ScaleRef("root_scale", "/root_scale"),),
    )
    assert inspect_node(small, "/uni/värde").dim_scales == (
        (ScaleRef("日本語 time", "/uni/日本語 time"),),
    )


def test_links_to_a_scaled_dataset(small: LocalH5File) -> None:
    expected = ((ScaleRef("x axis", "/dims/x"),), (ScaleRef("y", "/dims/y"),))
    for path in ("/links/soft_abs", "/dims/soft_rel"):
        info = inspect_node(small, path)
        assert info.kind is NodeKind.SOFT_LINK
        assert info.dim_scales == expected
    alias = inspect_node(small, "/alias/data")  # a path through another hard link
    assert alias.dim_scales == ((ScaleRef("x axis", "/alias/x"),), (ScaleRef("y", "/alias/y"),))
    # Through an external link the scales live in the other file: no path in this one.
    external = inspect_node(small, "/links/ext")
    assert external.kind is NodeKind.EXTERNAL_LINK
    assert external.dim_scales == ((ScaleRef("x axis", None),), ())
    assert external.dim_scales[0][0].addr > 0


def test_netcdf_dimension_in_an_ancestor(built: Path, budget: MemoryBudget) -> None:
    with open_file(built / "netcdf.h5", budget) as handle:
        info = inspect_node(handle, "/grp/sub/t")
        assert info.dim_scales == ((ScaleRef(PHANTOM, "/lat"),), ())


def test_scale_behind_the_scan_limit_has_no_path(built: Path, budget: MemoryBudget) -> None:
    assert SCALE_SCAN_LINKS == 1_000
    with open_file(built / "capped.h5", budget) as handle:
        info = inspect_node(handle, "/g/temp")
        ((scale,), ()) = info.dim_scales
        assert scale == ScaleRef("time axis", None)
        assert scale.addr == address(handle, "/g/zz_time")


def test_m2_equalities_hold() -> None:
    a = ScaleRef("x", "/dims/x", addr=951)
    b = ScaleRef("x", "/dims/x")
    assert a == b
    assert hash(a) == hash(b)
    assert b.addr == -1
    assert ScaleRef("x", None, addr=5) == ScaleRef("x", None, addr=7)
    assert ScaleRef("x", "/a") != ScaleRef("x", "/b")


def test_zoo_netcdf_scale_paths(fixtures: FixtureStore, budget: MemoryBudget) -> None:
    netcdf = fixtures.info("zoo")["netcdf"]
    with open_file(fixtures.path("zoo", "zoo.h5"), budget) as zoo:
        for path, dims in netcdf["dims"].items():
            info = inspect_node(zoo, path)
            assert len(info.dim_scales) == len(dims)
            for scales, want in zip(info.dim_scales, dims, strict=True):
                assert [s.path for s in scales] == ([] if want is None else [want])
                for scale in scales:
                    assert scale.path is not None
                    assert scale.addr == address(zoo, scale.path)
        bounds = inspect_node(zoo, "/netcdf/time_bnds")
        assert bounds.dim_scales[1][0] == ScaleRef(netcdf["scales"]["/netcdf/nv"], "/netcdf/nv")
