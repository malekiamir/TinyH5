"""scripts/make_fixtures.py and fixturegen.cli: staleness, overrides, disk check, lazy imports.

The end-to-end tests run the real script in a subprocess (no read guard there, so generators
may verify their output) on the two cheapest fixtures, huge_contig and wide_group.
"""

from __future__ import annotations

import dataclasses
import shutil
import subprocess
import sys
import time
from dataclasses import asdict
from importlib import metadata
from pathlib import Path
from typing import Any, NamedTuple

import h5py
import pytest
from fixturegen import cli
from fixturegen.common import (
    DEFAULT_SEED,
    FIXTURE_NAMES,
    PROFILES,
    FixtureContext,
    FixtureResult,
    atomic_output,
    generator_hash,
    library_versions,
    read_manifest,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts"
MAKE_FIXTURES = SCRIPTS_DIR / "make_fixtures.py"
OWN = "huge_contig,wide_group"
MiB = 1 << 20
GiB = 1 << 30


class Run(NamedTuple):
    out: Path
    proc: subprocess.CompletedProcess[str]


def _run(*args: str, script: Path = MAKE_FIXTURES) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(script), *args],
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )


def _ci_params(**overrides: int) -> dict[str, Any]:
    params: dict[str, Any] = {**asdict(PROFILES["ci"]), "seed": DEFAULT_SEED}
    params.update(overrides)
    return params


def _summary_rows(stdout: str) -> dict[str, list[str]]:
    lines = stdout.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("fixture "))
    header = lines[start].split()
    assert header == ["fixture", "status", "files", "size", "allocated", "seconds", "skipped"]
    rows: dict[str, list[str]] = {}
    for line in lines[start + 1 :]:
        if line.startswith("skipped items:"):
            break
        rows[line.split()[0]] = line.split()
    return rows


def _stamps(out: Path) -> dict[str, tuple[int, int]]:
    return {p.name: (p.stat().st_ino, p.stat().st_mtime_ns) for p in sorted(out.glob("*.h5"))}


@pytest.fixture(scope="module")
def first_run(tmp_path_factory: pytest.TempPathFactory) -> Run:
    out = tmp_path_factory.mktemp("cli")
    return Run(out, _run("--ci", "--only", OWN, "--out", str(out)))


# --- end to end, through scripts/make_fixtures.py ------------------------------------------


def test_first_run_generates_records_and_summarises(first_run: Run) -> None:
    out, proc = first_run
    assert proc.returncode == 0, proc.stderr
    fixtures = read_manifest(out)["fixtures"]
    assert set(fixtures) == {"huge_contig", "wide_group"}
    for name in ("huge_contig", "wide_group"):
        entry = fixtures[name]
        path = out / f"{name}.h5"
        assert entry["files"] == [path.name]
        assert path.is_file()
        assert not path.with_name(path.name + ".partial").exists()
        assert entry["profile"] == "ci"
        assert entry["params"] == _ci_params()
        assert entry["seed"] == DEFAULT_SEED
        assert entry["bytes"] == path.stat().st_size
        assert len(entry["generator_hash"]) == 16
        assert entry["libraries"] == library_versions()
    assert fixtures["wide_group"]["info"]["children"] == PROFILES["ci"].children + 4
    assert fixtures["huge_contig"]["info"]["contig_200g"]["fillvalue"] == -2.0
    rows = _summary_rows(proc.stdout)
    assert list(rows) == ["huge_contig", "wide_group", "total"]  # generation order
    assert rows["huge_contig"][1] == "generated"
    assert rows["wide_group"][1] == "generated"
    assert "huge_contig: generating (not generated yet)" in proc.stdout


def test_second_run_is_a_noop(first_run: Run) -> None:
    out = first_run.out
    # Other generator modules may be edited while this runs (their hash is in the manifest):
    # retry until one settle-then-measure pair saw the same sources.
    for _ in range(3):
        sources = generator_hash()
        settle = _run("--ci", "--only", OWN, "--out", str(out))
        assert settle.returncode == 0, settle.stderr
        before = read_manifest(out)["fixtures"]
        stamps = _stamps(out)
        started = time.perf_counter()
        proc = _run("--ci", "--only", OWN, "--out", str(out))
        elapsed = time.perf_counter() - started
        if generator_hash() == sources:
            break
    else:
        pytest.skip("generator sources kept changing while the test ran")
    assert proc.returncode == 0, proc.stderr
    assert read_manifest(out)["fixtures"] == before
    assert _stamps(out) == stamps
    assert "generating" not in proc.stdout
    rows = _summary_rows(proc.stdout)
    assert rows["huge_contig"][1:3] == ["up", "to"]
    assert rows["wide_group"][1:3] == ["up", "to"]
    # Generating these two takes ~0.1 s, so time alone proves little; the unchanged manifest
    # and file stamps above are the proof. This bound only catches gross regressions and
    # stays loose because concurrent load on a developer machine stalls subprocesses.
    assert elapsed < 30.0


def test_force_regenerates(first_run: Run) -> None:
    out = first_run.out
    settle = _run("--ci", "--only", OWN, "--out", str(out))
    assert settle.returncode == 0, settle.stderr
    stamps = _stamps(out)
    proc = _run("--ci", "--only", OWN, "--out", str(out), "--force")
    assert proc.returncode == 0, proc.stderr
    assert "huge_contig: generating (--force)" in proc.stdout
    assert "wide_group: generating (--force)" in proc.stdout
    after = _stamps(out)
    assert set(after) == set(stamps)
    assert all(after[name] != stamps[name] for name in stamps)  # new files were renamed in
    fixtures = read_manifest(out)["fixtures"]
    assert fixtures["wide_group"]["params"] == _ci_params()


def test_children_override_changes_params_and_regenerates(tmp_path: Path) -> None:
    base = _run("--ci", "--only", "wide_group", "--out", str(tmp_path))
    assert base.returncode == 0, base.stderr
    assert read_manifest(tmp_path)["fixtures"]["wide_group"]["info"]["children"] == 20_004
    proc = _run("--ci", "--only", "wide_group", "--children", "1000", "--out", str(tmp_path))
    assert proc.returncode == 0, proc.stderr
    assert "wide_group: generating (" in proc.stdout
    entry = read_manifest(tmp_path)["fixtures"]["wide_group"]
    assert entry["params"] == _ci_params(children=1000)
    assert entry["profile"] == "ci"
    assert entry["info"]["children"] == 1004
    with h5py.File(tmp_path / "wide_group.h5", "r") as f:
        assert len(f["/wide"]) == 1004


def test_unknown_fixture_name_exits_nonzero_with_a_message(tmp_path: Path) -> None:
    proc = _run("--ci", "--only", "huge_contig,no_such_fixture", "--out", str(tmp_path))
    assert proc.returncode == 2
    assert "unknown fixture name(s): no_such_fixture" in proc.stderr
    assert "huge_contig" in proc.stderr  # the known names are listed
    assert not (tmp_path / "manifest.json").exists()


def test_own_fixtures_work_without_the_other_generator_modules(tmp_path: Path) -> None:
    """A copy of the scripts without zoo.py, bad.py and pandas_store.py."""
    scripts = tmp_path / "scripts"
    package = scripts / "fixturegen"
    package.mkdir(parents=True)
    shutil.copy2(MAKE_FIXTURES, scripts / "make_fixtures.py")
    for name in ("__init__.py", "common.py", "cli.py", "huge.py", "wide_group.py", "big_table.py"):
        shutil.copy2(SCRIPTS_DIR / "fixturegen" / name, package / name)
    script = scripts / "make_fixtures.py"
    out = tmp_path / "out"
    proc = _run("--ci", "--only", "huge_contig", "--out", str(out), script=script)
    assert proc.returncode == 0, proc.stderr
    assert set(read_manifest(out)["fixtures"]) == {"huge_contig"}
    for name in ("bad", "zoo", "pandas_store"):
        proc = _run("--ci", "--only", name, "--out", str(out), script=script)
        assert proc.returncode == 1
        assert f"cannot import fixturegen.{name}, which generates fixture {name!r}" in proc.stderr
        assert "ModuleNotFoundError" in proc.stderr
    assert set(read_manifest(out)["fixtures"]) == {"huge_contig"}


def test_cli_imports_no_generator_module_at_load_time() -> None:
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]); import fixturegen.cli; "
        "print(sorted(m for m in sys.modules if m.startswith('fixturegen')))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code, str(SCRIPTS_DIR)],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "['fixturegen', 'fixturegen.cli', 'fixturegen.common']"


# --- in process -----------------------------------------------------------------------------


def _tiny_generator(ctx: FixtureContext) -> FixtureResult:
    path = ctx.path("tiny.bin")
    with atomic_output(path) as partial:
        partial.write_bytes(b"tiny")
    return FixtureResult("bad", files=["tiny.bin"], skipped={"thing": "not needed here"})


def _broken_generator(ctx: FixtureContext) -> FixtureResult:
    raise RuntimeError(f"boom in {ctx.profile.name}")


def test_generators_cover_every_fixture_in_generation_order() -> None:
    assert list(cli.GENERATORS) == [
        "bad",
        "huge_contig",
        "huge_sparse",
        "wide_group",
        "zoo",
        "big_table",
        "pandas_store",
    ]
    assert set(cli.GENERATORS) == set(FIXTURE_NAMES)
    for target in cli.GENERATORS.values():
        module, _, function = target.partition(":")
        assert module.startswith("fixturegen.")
        assert function
    assert cli.DEFAULT_OUT == REPO_ROOT / "fixtures"


def test_parse_only() -> None:
    assert cli.parse_only(None) == list(cli.GENERATORS)
    assert cli.parse_only(" wide_group , huge_contig,wide_group,") == ["huge_contig", "wide_group"]
    with pytest.raises(ValueError, match="unknown fixture name"):
        cli.parse_only("zoo,nope")
    with pytest.raises(ValueError, match="at least one"):
        cli.parse_only(" , ")


def test_profile_selection_and_overrides() -> None:
    parser = cli.build_parser()
    assert cli.effective_profile(parser.parse_args([])) == PROFILES["ci"]
    assert cli.effective_profile(parser.parse_args(["--ci"])) == PROFILES["ci"]
    assert cli.effective_profile(parser.parse_args(["--profile", "full"])) == PROFILES["full"]
    args = parser.parse_args(
        ["--profile", "medium", "--rows", "5", "--children", "0", "--depth", "7", "--seed", "3"]
    )
    profile = cli.effective_profile(args)
    assert profile == dataclasses.replace(PROFILES["medium"], table_rows=5, children=0, depth=7)
    assert profile.name == "medium"
    assert args.seed == 3
    huge = cli.effective_profile(parser.parse_args(["--rows", str(10**10)]))
    assert huge.table_rows == 10**10


@pytest.mark.parametrize(
    "argv",
    [
        ["--ci", "--profile", "full"],
        ["--profile", "huge"],
        ["--rows", "0"],
        ["--children", "-1"],
        ["--depth", "deep"],
        ["--seed", "-5"],
        ["--only", ","],
    ],
)
def test_bad_arguments_exit_with_status_2(
    argv: list[str], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as excinfo:
        cli.main([*argv, "--out", str(tmp_path)])
    assert excinfo.value.code == 2
    assert "error:" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == []


def test_size_estimates() -> None:
    for name in FIXTURE_NAMES:
        sizes = [cli.estimate_bytes(name, PROFILES[p]) for p in ("ci", "medium", "full")]
        assert all(s > 0 for s in sizes)
        assert sizes == sorted(sizes)
    full_table = cli.estimate_bytes("big_table", PROFILES["full"])
    assert 12 * 10**9 < full_table < 15 * 10**9  # measured 66.4 B/row: about 13.3 GB
    rows = dataclasses.replace(PROFILES["ci"], table_rows=10**10)
    assert cli.estimate_bytes("big_table", rows) == 2 * MiB + 70 * 10**10
    with pytest.raises(KeyError):
        cli.estimate_bytes("nope", PROFILES["ci"])


def test_check_free_space(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    real = shutil.disk_usage

    def with_free(free: int) -> None:
        monkeypatch.setattr(shutil, "disk_usage", lambda p: real(p)._replace(free=free))

    with_free(1 * GiB)
    assert cli.check_free_space(tmp_path, 100 * MiB) is None
    with_free(300 * MiB)
    message = cli.check_free_space(tmp_path, 100 * MiB)
    assert message is not None
    assert "not enough free disk space" in message
    assert "--only" in message
    with_free(10 * GiB)
    assert cli.check_free_space(tmp_path, 9 * GiB) is None  # margin is 10 % here
    assert cli.check_free_space(tmp_path, 9 * GiB + 600 * MiB) is not None


def test_refuses_to_start_when_disk_space_is_short(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    real = shutil.disk_usage
    monkeypatch.setattr(shutil, "disk_usage", lambda p: real(p)._replace(free=10 * MiB))
    assert cli.main(["--ci", "--only", "huge_contig", "--out", str(tmp_path)]) == 1
    assert "not enough free disk space" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == []


def test_unreadable_manifest_is_reported(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "manifest.json").write_text("{not json", "utf-8")
    assert cli.main(["--ci", "--only", "huge_contig", "--out", str(tmp_path)]) == 1
    assert "manifest.json" in capsys.readouterr().err
    assert sorted(p.name for p in tmp_path.iterdir()) == ["manifest.json"]


def test_stale_reason(tmp_path: Path) -> None:
    params = _ci_params()
    (tmp_path / "a.h5").write_bytes(b"x")
    entry = {"generator_hash": "h", "params": params, "files": ["a.h5"]}
    kwargs: dict[str, Any] = {"out_dir": tmp_path, "current_hash": "h", "params": params}
    assert cli.stale_reason(entry, **kwargs) is None
    assert cli.stale_reason(None, **kwargs) == "not generated yet"
    assert (
        cli.stale_reason({**entry, "generator_hash": "old"}, **kwargs) == "generator code changed"
    )
    assert cli.stale_reason({**entry, "params": _ci_params(seed=1)}, **kwargs) == (
        "parameters changed"
    )
    assert cli.stale_reason({**entry, "files": ["a.h5", "b.h5"]}, **kwargs) == "b.h5 is missing"
    old = {**entry, "generator_hash": "old", "libraries": {"hdf5": "1.14.6", "numpy": "2.0"}}
    libraries = {"hdf5": "2.0.0", "numpy": "2.0", "tables": "3.11"}
    assert cli.stale_reason(old, **kwargs, libraries=libraries) == (
        "library versions changed: hdf5 1.14.6 -> 2.0.0, tables unknown -> 3.11"
    )
    same = {**old, "libraries": libraries}
    assert cli.stale_reason(same, **kwargs, libraries=libraries) == "generator code changed"
    assert cli.stale_reason({**same, "generator_hash": "h"}, **kwargs, libraries={}) is None


def test_unimportable_generator_fails_with_a_clear_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setitem(cli.GENERATORS, "zoo", "fixturegen.no_such_module:generate")
    assert cli.main(["--ci", "--only", "zoo", "--out", str(tmp_path)]) == 1
    err = capsys.readouterr().err
    assert "cannot import fixturegen.no_such_module, which generates fixture 'zoo'" in err
    monkeypatch.setitem(cli.GENERATORS, "zoo", "fixturegen.common:no_such_function")
    assert cli.main(["--ci", "--only", "zoo", "--out", str(tmp_path)]) == 1
    assert "has no function 'no_such_function' to generate fixture 'zoo'" in (
        capsys.readouterr().err
    )
    assert not (tmp_path / "manifest.json").exists()


def test_failures_are_reported_and_the_rest_still_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    here = __name__
    monkeypatch.setitem(cli.GENERATORS, "bad", f"{here}:_tiny_generator")
    monkeypatch.setitem(cli.GENERATORS, "huge_contig", f"{here}:_tiny_generator")  # wrong name
    monkeypatch.setitem(cli.GENERATORS, "zoo", f"{here}:_broken_generator")
    argv = ["--ci", "--only", "zoo,huge_contig,bad", "--out", str(tmp_path), "--quiet"]
    assert cli.main(argv) == 1
    captured = capsys.readouterr()
    assert "boom in ci" in captured.err
    assert "generating fixture 'zoo' failed" in captured.err
    assert "returned a result named 'bad'" in captured.err
    assert "generating" not in captured.out  # --quiet keeps only the summary
    rows = _summary_rows(captured.out)
    assert list(rows) == ["bad", "huge_contig", "zoo", "total"]
    assert rows["bad"][1] == "generated"
    assert rows["huge_contig"][1] == "FAILED"
    assert rows["zoo"][1] == "FAILED"
    assert "  bad: thing: not needed here" in captured.out
    fixtures = read_manifest(tmp_path)["fixtures"]
    assert set(fixtures) == {"bad"}
    assert fixtures["bad"]["params"] == _ci_params()
    assert fixtures["bad"]["skipped"] == {"thing": "not needed here"}
    # Up to date now: nothing is imported or generated again (unless another generator module
    # was edited meanwhile, which changes the hash).
    if generator_hash() == fixtures["bad"]["generator_hash"]:
        monkeypatch.setitem(cli.GENERATORS, "bad", "fixturegen.no_such_module:generate")
        assert cli.main(["--ci", "--only", "bad", "--out", str(tmp_path)]) == 0
        assert _summary_rows(capsys.readouterr().out)["bad"][1:3] == ["up", "to"]


def test_library_upgrade_makes_fixtures_stale(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The recorded info depends on the libraries (HDF5's error texts, hdf5plugin's filters),
    so a fixture made with other versions must be regenerated."""
    monkeypatch.setitem(cli.GENERATORS, "bad", f"{__name__}:_tiny_generator")
    argv = ["--ci", "--only", "bad", "--out", str(tmp_path)]
    assert cli.main(argv) == 0
    entry = read_manifest(tmp_path)["fixtures"]["bad"]
    kwargs: dict[str, Any] = {"out_dir": tmp_path, "params": _ci_params()}
    assert cli.stale_reason(entry, current_hash=generator_hash(), **kwargs) is None
    hdf5 = h5py.version.hdf5_version
    monkeypatch.setattr(h5py.version, "hdf5_version", "9.9.9")
    upgraded = generator_hash()
    assert upgraded != entry["generator_hash"]
    reason = f"library versions changed: hdf5 {hdf5} -> 9.9.9"
    assert cli.stale_reason(entry, current_hash=upgraded, **kwargs) == "generator code changed"
    current = library_versions()
    assert cli.stale_reason(entry, current_hash=upgraded, libraries=current, **kwargs) == reason
    capsys.readouterr()
    assert cli.main(argv) == 0
    assert f"bad: generating ({reason})" in capsys.readouterr().out
    entry = read_manifest(tmp_path)["fixtures"]["bad"]
    assert entry["generator_hash"] == upgraded
    assert entry["libraries"] == library_versions()
    assert entry["libraries"]["hdf5"] == "9.9.9"
    # The other versions come from the distributions' metadata: a new hdf5plugin counts too.
    real_version = metadata.version
    monkeypatch.setattr(
        metadata, "version", lambda name: "0.0.1" if name == "hdf5plugin" else real_version(name)
    )
    plugin = entry["libraries"]["hdf5plugin"]
    assert cli.stale_reason(
        entry, current_hash=generator_hash(), libraries=library_versions(), **kwargs
    ) == (f"library versions changed: hdf5plugin {plugin} -> 0.0.1")
