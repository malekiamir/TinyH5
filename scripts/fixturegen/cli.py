"""Command line behind ``scripts/make_fixtures.py``.

Decides which fixtures are stale, checks free disk space against measured size estimates, runs
the generators in a fixed order, records each one in ``manifest.json`` and prints a summary.
Generator modules are imported lazily, only for fixtures that must be (re)built, so a missing or
broken generator module only affects the fixtures that need it.

A fixture is regenerated when its manifest entry is missing, was made by other generator code or
other library versions (``generator_hash``) or other parameters (the effective profile plus the
seed), when one of its files is missing, or with ``--force``.
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib
import shutil
import sys
import time
import traceback
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Final, cast

from fixturegen.common import (
    DEFAULT_SEED,
    MANIFEST_NAME,
    PROFILE_ORDER,
    PROFILES,
    FixtureContext,
    FixtureResult,
    GeneratorFn,
    Profile,
    generator_hash,
    human_bytes,
    library_versions,
    read_manifest,
    record_result,
)

REPO_ROOT: Final = Path(__file__).resolve().parents[2]
DEFAULT_OUT: Final = REPO_ROOT / "fixtures"

#: Fixture name -> ``"module:function"``, in generation order. Modules are imported only when
#: their fixture is generated.
GENERATORS: Final[dict[str, str]] = {
    "bad": "fixturegen.bad:generate",
    "huge_contig": "fixturegen.huge:generate_contig",
    "huge_sparse": "fixturegen.huge:generate_sparse",
    "wide_group": "fixturegen.wide_group:generate",
    "zoo": "fixturegen.zoo:generate",
    "big_table": "fixturegen.big_table:generate",
    "pandas_store": "fixturegen.pandas_store:generate",
}

_KIB: Final = 1 << 10
_MIB: Final = 1 << 20
#: Free space that must remain after generation, on top of the estimate (or 10 % of it).
DISK_MARGIN: Final = 256 * _MIB

EXIT_OK: Final = 0
EXIT_FAILED: Final = 1


class GeneratorLoadError(Exception):
    """A generator module could not be imported or lacks its generator function."""


def estimate_bytes(name: str, profile: Profile) -> int:
    """Upper estimate of the bytes fixture ``name`` writes to disk under ``profile``.

    Measured on macOS arm64 with HDF5 2.0 at the ci and medium profiles and rounded up; the
    full profile is extrapolated from those measurements.
    """
    match name:
        case "huge_sparse":
            # ci (12 chunks): 13,649,013 B, of which the two constant big chunks are 715,760 B
            # and 11,451,817 B, /grid_1e10x1e6 (12 int64 chunks at every profile) 714,034 B and
            # Milestone 4's /series_1e9 (16 Zstd chunks of 4 MiB at every profile) 109,434 B;
            # a written 1024 x 1024 chunk compresses to about 50-60 KB.
            return 16 * _MIB + profile.sparse_chunks * 128 * _KIB
        case "huge_contig":
            # 1,944 B: nothing is ever allocated.
            return 64 * _KIB
        case "big_table":
            # 66.56 B/row at ci (17,448,516 B) and 66.41 B/row at medium (16,777,216 rows,
            # 1,114,229,899 B), so the full 2e8 rows are about 13.3 GB.
            return 2 * _MIB + profile.table_rows * 70
        case "wide_group":
            # ci (20,000 children): 3,191,480 B; medium (200,000): 24,370,952 B; no children:
            # 1,091,064 B (pool + 1024 levels). Old-style groups grow their local heap by
            # copying, so bytes per child creep up with the count (105 -> 116 B).
            return 2 * _MIB + profile.children * 150 + profile.depth * 1536
        case "zoo":
            # ci 9,981,342 B (all 9 files): 9.46 MiB of fixed objects plus /images/large, a
            # gzip-1 gradient of 0.011-0.016 B/pixel (65,597 B at 2048**2, 756,027 B at
            # 8192**2). Milestone 3's /dtypes and /shapes cases added 2,204,482 B at ci (two
            # 1 MiB variable-length values, unfiltered in the global heap); medium and full
            # were 7,922,945 B and 8,480,370 B before them. 16 MiB covers the fixed part 1.7x.
            return 16 * _MIB + profile.image_side**2 // 32
        case "pandas_store":
            # ci (10,000 rows): 4,968,118 B; medium (100,000): 24,315,440 B; full (10**6):
            # 218,691,113 B, i.e. 215-216 B/row plus about 2.8 MB of PyTables index arrays.
            # Milestone 5b's /variants add 486,915 B at every profile (1,000 rows each).
            return 4 * _MIB + profile.pandas_rows * 240
        case "bad":
            # 7,248,120 B at every profile: bad_base.h5 and two damaged copies (1.7 MB each),
            # two 60 % cuts of it (1.0 MB each), 64 KiB of random bytes and a few small files.
            return 8 * _MIB
    raise KeyError(f"no size estimate for fixture {name!r}")


def check_free_space(out_dir: Path, needed: int) -> str | None:
    """``None`` if ``out_dir``'s volume can take ``needed`` more bytes plus a margin, else the
    message to show."""
    free = int(shutil.disk_usage(out_dir).free)
    margin = max(DISK_MARGIN, needed // 10)
    if free >= needed + margin:
        return None
    return (
        f"not enough free disk space in {out_dir}: the fixtures to generate need about "
        f"{human_bytes(needed)} plus {human_bytes(margin)} of headroom, but only "
        f"{human_bytes(free)} is free. Free some space, choose another --out directory, or "
        f"generate fewer fixtures with --only."
    )


def stale_reason(
    entry: dict[str, Any] | None,
    *,
    out_dir: Path,
    current_hash: str,
    params: dict[str, Any],
    libraries: Mapping[str, str] | None = None,
) -> str | None:
    """Why the fixture with manifest ``entry`` must be regenerated (``None``: it is fresh).

    ``libraries`` (the current :func:`library_versions`) names the changed versions when the
    entry recorded others.
    """
    if entry is None:
        return "not generated yet"
    if entry.get("generator_hash") != current_hash:
        recorded = entry.get("libraries")
        if libraries is not None and isinstance(recorded, dict) and recorded != libraries:
            changes = [
                f"{name} {recorded.get(name, 'unknown')} -> {libraries.get(name, 'unknown')}"
                for name in sorted({*recorded, *libraries})
                if recorded.get(name) != libraries.get(name)
            ]
            return f"library versions changed: {', '.join(changes)}"
        return "generator code changed"
    if entry.get("params") != params:
        return "parameters changed"
    for name in entry.get("files", []):
        if not (out_dir / name).exists():
            return f"{name} is missing"
    return None


def load_generator(name: str) -> GeneratorFn:
    """Import the generator of fixture ``name`` (raises :class:`GeneratorLoadError`)."""
    module_name, _, function_name = GENERATORS[name].partition(":")
    try:
        module = importlib.import_module(module_name)
    except Exception as exc:
        raise GeneratorLoadError(
            f"cannot import {module_name}, which generates fixture {name!r}: "
            f"{type(exc).__name__}: {exc}"
        ) from exc
    function = getattr(module, function_name, None)
    if not callable(function):
        raise GeneratorLoadError(
            f"{module_name} has no function {function_name!r} to generate fixture {name!r}"
        )
    return cast(GeneratorFn, function)


def parse_only(value: str | None) -> list[str]:
    """Fixture names selected by ``--only`` (all when ``None``), in generation order."""
    if value is None:
        return list(GENERATORS)
    requested = [part.strip() for part in value.split(",") if part.strip()]
    if not requested:
        raise ValueError("--only needs at least one fixture name")
    unknown = [n for n in requested if n not in GENERATORS]
    if unknown:
        raise ValueError(
            f"unknown fixture name(s): {', '.join(unknown)} (known: {', '.join(GENERATORS)})"
        )
    return [n for n in GENERATORS if n in set(requested)]


def _int_at_least(lowest: int) -> Callable[[str], int]:
    def parse(text: str) -> int:
        try:
            value = int(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"{text!r} is not an integer") from None
        if value < lowest:
            raise argparse.ArgumentTypeError(f"{value} is less than {lowest}")
        return value

    return parse


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="make_fixtures.py",
        description="Generate TinyH5's test fixtures (deterministic, idempotent).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT,
        help=f"output directory (default: {DEFAULT_OUT})",
    )
    size = parser.add_mutually_exclusive_group()
    size.add_argument("--profile", choices=PROFILE_ORDER, help="size profile (default: ci)")
    size.add_argument("--ci", action="store_true", help="same as --profile ci")
    parser.add_argument("--rows", type=_int_at_least(1), help="rows of big_table.h5:/table")
    parser.add_argument(
        "--children", type=_int_at_least(0), help="numbered children of wide_group.h5:/wide"
    )
    parser.add_argument(
        "--depth", type=_int_at_least(0), help="nesting levels of wide_group.h5:/deep"
    )
    parser.add_argument(
        "--only", metavar="A,B", help=f"comma-separated subset of: {', '.join(GENERATORS)}"
    )
    parser.add_argument("--force", action="store_true", help="regenerate even if up to date")
    parser.add_argument(
        "--seed", type=_int_at_least(0), default=DEFAULT_SEED, help="base random seed"
    )
    parser.add_argument("--quiet", action="store_true", help="print only the summary")
    return parser


def effective_profile(args: argparse.Namespace) -> Profile:
    """The selected profile with ``--rows``, ``--children`` and ``--depth`` applied."""
    profile = PROFILES["ci" if args.ci or args.profile is None else str(args.profile)]
    if args.rows is not None:
        profile = dataclasses.replace(profile, table_rows=int(args.rows))
    if args.children is not None:
        profile = dataclasses.replace(profile, children=int(args.children))
    if args.depth is not None:
        profile = dataclasses.replace(profile, depth=int(args.depth))
    return profile


@dataclass
class Outcome:
    name: str
    status: str  # "generated", "up to date" or "FAILED"
    entry: dict[str, Any] | None
    seconds: float | None  # time spent in this run


def _check_result(name: str, result: FixtureResult, out_dir: Path) -> None:
    if result.name != name:
        raise RuntimeError(f"the generator of {name!r} returned a result named {result.name!r}")
    missing = [f for f in result.files if not (out_dir / f).is_file()]
    if missing:
        raise RuntimeError(f"fixture {name!r} did not produce {', '.join(missing)}")


def format_summary(outcomes: Sequence[Outcome]) -> str:
    """The summary table: name, status, files, size, allocated, seconds, skipped items."""
    header = ("fixture", "status", "files", "size", "allocated", "seconds", "skipped")
    rows: list[tuple[str, ...]] = []
    totals = [0, 0, 0]
    for o in outcomes:
        entry = o.entry or {}
        files = len(entry.get("files", []))
        size = int(entry.get("bytes", 0))
        allocated = int(entry.get("allocated_bytes", 0))
        totals[0] += files
        totals[1] += size
        totals[2] += allocated
        rows.append(
            (
                o.name,
                o.status,
                str(files) if o.entry else "-",
                human_bytes(size) if o.entry else "-",
                human_bytes(allocated) if o.entry else "-",
                f"{o.seconds:.2f}" if o.seconds is not None else "-",
                str(len(entry.get("skipped", {}))) if o.entry else "-",
            )
        )
    rows.append(
        (
            "total",
            "",
            str(totals[0]),
            human_bytes(totals[1]),
            human_bytes(totals[2]),
            f"{sum(o.seconds or 0.0 for o in outcomes):.2f}",
            "",
        )
    )
    widths = [max(len(r[i]) for r in [header, *rows]) for i in range(len(header))]
    numeric = {2, 3, 4, 5, 6}

    def line(cells: tuple[str, ...]) -> str:
        return "  ".join(
            c.rjust(w) if i in numeric else c.ljust(w)
            for i, (c, w) in enumerate(zip(cells, widths, strict=True))
        ).rstrip()

    lines = [line(header), *(line(r) for r in rows)]
    skipped = [
        f"  {o.name}: {item}: {reason}"
        for o in outcomes
        if o.entry
        for item, reason in sorted(o.entry.get("skipped", {}).items())
    ]
    if skipped:
        lines += ["skipped items:", *skipped]
    return "\n".join(lines)


def _error(message: str) -> None:
    print(f"make_fixtures: error: {message}", file=sys.stderr, flush=True)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line; returns the process exit status (usage errors exit with 2)."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        names = parse_only(args.only)
    except ValueError as exc:
        parser.error(str(exc))
    profile = effective_profile(args)
    seed = int(args.seed)
    out_dir = Path(args.out).expanduser().resolve()
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        _error(f"cannot create the output directory {out_dir}: {exc}")
        return EXIT_FAILED
    params: dict[str, Any] = {**asdict(profile), "seed": seed}
    try:
        manifest = read_manifest(out_dir)["fixtures"]
    except (OSError, ValueError) as exc:  # json.JSONDecodeError is a ValueError
        _error(f"cannot read {out_dir / MANIFEST_NAME} ({exc}); delete it to start afresh")
        return EXIT_FAILED
    current_hash = generator_hash()
    libraries = library_versions()

    reasons: dict[str, str] = {}
    for name in names:
        reason = "--force" if args.force else None
        reason = reason or stale_reason(
            manifest.get(name),
            out_dir=out_dir,
            current_hash=current_hash,
            params=params,
            libraries=libraries,
        )
        if reason is not None:
            reasons[name] = reason
    generators: dict[str, GeneratorFn] = {}
    for name in reasons:
        try:
            generators[name] = load_generator(name)
        except GeneratorLoadError as exc:
            _error(str(exc))
            return EXIT_FAILED
    if reasons:
        needed = sum(estimate_bytes(name, profile) for name in reasons)
        problem = check_free_space(out_dir, needed)
        if problem is not None:
            _error(problem)
            return EXIT_FAILED

    if not args.quiet:
        print(f"fixtures in {out_dir} (profile {profile.name}, seed {seed})", flush=True)
    outcomes: list[Outcome] = []
    for name in names:
        if name not in reasons:
            outcomes.append(Outcome(name, "up to date", manifest.get(name), None))
            continue
        if not args.quiet:
            print(f"{name}: generating ({reasons[name]})", flush=True)
        ctx = FixtureContext(out_dir, profile, seed, verbose=not args.quiet)
        started = time.perf_counter()
        try:
            result = generators[name](ctx)
            _check_result(name, result, out_dir)
        except Exception:
            traceback.print_exc()
            _error(f"generating fixture {name!r} failed")
            outcomes.append(Outcome(name, "FAILED", None, time.perf_counter() - started))
            continue
        seconds = time.perf_counter() - started
        entry = record_result(
            out_dir, result, profile=profile, seed=seed, seconds=seconds, params=params
        )
        outcomes.append(Outcome(name, "generated", entry, seconds))

    print(format_summary(outcomes), flush=True)
    failed = [o.name for o in outcomes if o.status == "FAILED"]
    if failed:
        _error(f"failed: {', '.join(failed)}")
        return EXIT_FAILED
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
