"""``python -m fixturegen.sample [OUT]``: write the sample file (default: the committed one)."""

from __future__ import annotations

import argparse
from pathlib import Path

from fixturegen.sample import DEFAULT_OUT, generate


def main() -> int:
    parser = argparse.ArgumentParser(description="Write TinyH5's sample file.")
    parser.add_argument("out", nargs="?", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    path = generate(args.out)
    print(f"{path} ({path.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
