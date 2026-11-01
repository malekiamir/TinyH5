"""The generated fixtures and ``manifest.json``, seen through the session ``fixtures`` store.

Every fixture has a fresh, complete manifest entry, and every object that ``zoo``'s info
promises exists in ``zoo.h5`` with the recorded kind, shape, layout and filters (checked from
metadata alone: no dataset value is read). The store generates only ci fixtures on demand, and
gives up before pytest-timeout would end the session.
"""

from __future__ import annotations

import dataclasses
import json
import math
import re
import subprocess
import sys
from pathlib import Path, PurePosixPath
from typing import Any

import h5py
import numpy as np
import pytest

from tests import guard
from tests.conftest import FixtureStore

_SCRIPTS_DIR = str(Path(__file__).resolve().parents[1] / "scripts")
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from fixturegen import common  # noqa: E402  (needs scripts/ on sys.path)

LAYOUTS = {0: "compact", 1: "contiguous", 2: "chunked", 3: "virtual"}
KIND_CLASSES: dict[str, type] = {
    "group": h5py.Group,
    "dataset": h5py.Dataset,
    "datatype": h5py.Datatype,
}
#: Labels that are plain numpy dtype strings ("<f8", "|u1", ">i4") can be compared directly.
SIMPLE_DTYPE = re.compile(r"[<>|=][a-zA-Z]\d+")


def _strict_json(text: str) -> Any:
    def refuse(token: str) -> Any:
        raise ValueError(f"{token} is not valid JSON")

    return json.loads(text, parse_constant=refuse)


def test_manifest_is_valid_json_with_format_1(fixtures: FixtureStore) -> None:
    fixtures.entry("huge_contig")  # the smallest fixture: makes sure a manifest exists
    path = fixtures.root / common.MANIFEST_NAME
    data = _strict_json(path.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    assert data["format"] == common.MANIFEST_FORMAT == 1
    assert isinstance(data["fixtures"], dict)
    unknown = set(data["fixtures"]) - set(common.FIXTURE_NAMES)
    assert not unknown, f"manifest lists unknown fixtures {sorted(unknown)}"


@pytest.mark.parametrize("name", common.FIXTURE_NAMES)
def test_manifest_entry_is_fresh_and_complete(fixtures: FixtureStore, name: str) -> None:
    entry = fixtures.entry(name)

    files = entry["files"]
    assert isinstance(files, list)
    assert files, f"{name} lists no files"
    assert len(set(files)) == len(files), f"{name} lists a file twice: {files}"
    for filename in files:
        assert isinstance(filename, str)
        relative = PurePosixPath(filename.replace("\\", "/"))
        assert not relative.is_absolute()
        assert ".." not in relative.parts
        assert (fixtures.root / filename).is_file(), f"{name}: {filename} is missing"
    on_disk = sum((fixtures.root / f).stat().st_size for f in files)
    assert entry["bytes"] == on_disk, f"{name}: files changed size since generation"
    assert isinstance(entry["allocated_bytes"], int)
    assert entry["allocated_bytes"] >= 0

    assert entry["libraries"] == common.library_versions(), f"{name}: other library versions"
    assert entry["generator_hash"] == common.generator_hash(), f"{name} is stale"

    profile = entry["profile"]
    assert profile in common.PROFILE_ORDER
    assert common.PROFILE_ORDER.index(profile) >= common.PROFILE_ORDER.index(fixtures.profile)
    expected_params = {
        **dataclasses.asdict(common.PROFILES[profile]),
        "seed": common.DEFAULT_SEED,
    }
    assert entry["params"] == expected_params, f"{name} was generated with overrides"
    assert entry["seed"] == common.DEFAULT_SEED

    info = entry["info"]
    assert isinstance(info, dict)
    assert info, f"{name} recorded no info"

    skipped = entry["skipped"]
    assert isinstance(skipped, dict)
    for item, reason in skipped.items():
        assert isinstance(item, str)
        assert item
        assert isinstance(reason, str)
        assert reason.strip(), f"{name}: {item} skipped without a reason"
    assert fixtures.skipped(name) == skipped

    seconds = entry["seconds"]
    assert isinstance(seconds, (int, float))
    assert math.isfinite(seconds)
    assert seconds >= 0


def test_store_paths_resolve_to_manifest_files(fixtures: FixtureStore) -> None:
    entry = fixtures.entry("zoo")
    for filename in entry["files"]:
        assert fixtures.path("zoo", filename) == fixtures.root / filename
    assert fixtures.info("zoo") == entry["info"]


@pytest.mark.parametrize("profile", ["medium", "full"])
def test_store_never_generates_larger_profiles_on_demand(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, profile: str
) -> None:
    def generate(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        raise AssertionError(f"generated on demand: {command}")

    monkeypatch.setattr(subprocess, "run", generate)
    store = FixtureStore(tmp_path, profile)
    command = f"make_fixtures.py --profile {profile} --out {tmp_path}"
    with pytest.raises(pytest.fail.Exception, match="not generated yet") as excinfo:
        store.entry("wide_group")
    assert command in str(excinfo.value)
    ci_entry = {
        "files": [],
        "generator_hash": common.generator_hash(),
        "params": {**dataclasses.asdict(common.PROFILES["ci"]), "seed": common.DEFAULT_SEED},
        "profile": "ci",
    }
    manifest = {"format": common.MANIFEST_FORMAT, "fixtures": {"wide_group": ci_entry}}
    (tmp_path / common.MANIFEST_NAME).write_text(json.dumps(manifest), "utf-8")
    with pytest.raises(pytest.fail.Exception, match="generated at the ci profile") as excinfo:
        store.entry("wide_group")
    assert command in str(excinfo.value)
    assert FixtureStore(tmp_path, "ci").entry("wide_group") == ci_entry


def test_store_generation_gives_up_before_the_test_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pytestconfig: pytest.Config
) -> None:
    timeouts: list[float] = []

    def generate(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        timeouts.append(float(kwargs["timeout"]))
        raise subprocess.TimeoutExpired(command, kwargs["timeout"])

    monkeypatch.setattr(subprocess, "run", generate)
    with pytest.raises(pytest.fail.Exception, match="'huge_contig' took more than"):
        FixtureStore(tmp_path, "ci").entry("huge_contig")
    # On Windows pytest-timeout's thread method ends the whole session, not just the test that
    # ran over.
    assert len(timeouts) == 1
    assert 0 < timeouts[0] < float(pytestconfig.getini("timeout"))


@pytest.mark.large_fixtures
def test_full_profile_fixtures_have_the_spec_sizes(fixtures: FixtureStore) -> None:
    """PROMPT.md section 7: 2,000,000 children and a 500-level path, at least 2 * 10**8 rows and
    10 GB in the table, at least 1 TB of logical size in huge_sparse."""
    wide = fixtures.info("wide_group")
    assert wide["numbered_children"] >= 2_000_000
    assert wide["depth"] >= 500
    table = fixtures.entry("big_table")
    assert table["info"]["rows"] >= 2 * 10**8
    assert table["bytes"] >= 10 * 10**9
    sparse = fixtures.info("huge_sparse")["sparse"]
    assert math.prod(sparse["shape"]) * 8 >= 10**12


def _check_dataset(obj: h5py.Dataset, record: dict[str, Any]) -> list[str]:
    problems: list[str] = []
    shape = None if obj.shape is None else [int(n) for n in obj.shape]
    if shape != record["shape"]:
        problems.append(f"shape {shape} != {record['shape']}")
    dcpl = obj.id.get_create_plist()
    layout = LAYOUTS.get(int(dcpl.get_layout()), "unknown")
    if layout != record["layout"]:
        problems.append(f"layout {layout} != {record['layout']}")
    filters = [int(dcpl.get_filter(i)[0]) for i in range(int(dcpl.get_nfilters()))]
    if filters != record["filters"]:
        problems.append(f"filters {filters} != {record['filters']}")
    label = record["dtype"]
    simple = isinstance(label, str) and SIMPLE_DTYPE.fullmatch(label) is not None
    if simple and np.dtype(obj.dtype).str != np.dtype(label).str:
        problems.append(f"dtype {obj.dtype.str} != {label}")
    return problems


def _check_object(f: h5py.File, path: str, record: dict[str, Any]) -> list[str]:
    kind = record["kind"]
    if path == "/":
        return [] if kind == "group" else [f"root recorded as {kind}"]
    link = f.get(path, getlink=True)
    if link is None:
        return ["missing"]
    if kind == "soft_link":
        if not isinstance(link, h5py.SoftLink):
            return [f"expected a soft link, found {type(link).__name__}"]
        return [] if link.path == record["target"] else [f"soft link to {link.path}"]
    if kind == "external_link":
        if not isinstance(link, h5py.ExternalLink):
            return [f"expected an external link, found {type(link).__name__}"]
        target = f"{link.filename}:{link.path}"
        return [] if target == record["target"] else [f"external link to {target}"]
    if not isinstance(link, h5py.HardLink):
        return [f"expected a hard link, found {type(link).__name__}"]
    expected_class = KIND_CLASSES.get(kind)
    if expected_class is None:
        return [f"unknown kind {kind!r}"]
    obj = f[path]
    if not isinstance(obj, expected_class):
        return [f"expected a {kind}, found {type(obj).__name__}"]
    if isinstance(obj, h5py.Dataset):
        return _check_dataset(obj, record)
    return []


def test_zoo_info_objects_exist_in_zoo_h5(fixtures: FixtureStore) -> None:
    objects: dict[str, dict[str, Any]] = fixtures.info("zoo")["objects"]
    assert "/" in objects
    kinds = {record["kind"] for record in objects.values()}
    assert {"group", "dataset", "datatype", "soft_link", "external_link"} <= kinds
    path = fixtures.path("zoo", "zoo.h5")

    guard.reset_read_counts()
    problems: list[str] = []
    with h5py.File(path, "r") as f:
        for object_path, record in objects.items():
            problems += [f"{object_path}: {p}" for p in _check_object(f, object_path, record)]
    assert not problems, "zoo.h5 does not match its manifest info:\n" + "\n".join(problems)
    assert guard.read_counts() == {}, "checking zoo.h5 metadata read dataset values"
