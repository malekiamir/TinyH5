"""Command line parsing, before Qt is imported (Qt-free) [S17].

::

    tinyh5 [-h] [--version] [FILE [/OBJECT]] ...

* ``FILE /OBJECT``: a token starting with ``/`` that follows a file names an object in that file
  (selected once the file is open); ``FILE::/OBJECT`` says the same in one token.
* A ``/`` token is a file of its own when there is no file before it, when the file before it
  already has an object, when it starts with ``//`` (a network path), or when its last component
  ends in an HDF5-family file suffix (``/data/b.h5``). Write ``FILE::/OBJECT`` (or a relative
  path) when this rule guesses wrong; no file is stat'ed here, so a hung mount cannot delay the
  start.
* ``--`` ends the options: every later token is a file or object path, even ``-x.h5``.
* Unknown options become notices shown in the status bar, never an exit; missing files are kept
  (their open fails inline in the window).
* ``--help`` and ``--version`` print and set ``exit_code = 0``: ``app.main`` returns before it
  imports Qt (28 ms [S16b]).
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

from tinyh5 import __version__

__all__ = ["HDF5_SUFFIXES", "OBJECT_SEP", "CliArgs", "OpenRequest", "parse_cli"]

OBJECT_SEP: Final = "::"
#: Suffixes that make a ``/`` token a file rather than an object path.
HDF5_SUFFIXES: Final = frozenset(
    {
        ".h5", ".hdf5", ".he5", ".hdf", ".h5ad", ".h5mu", ".nc", ".nc4", ".cdf", ".mat",
        ".nxs", ".cxi", ".emd", ".loom",
    }
)  # fmt: skip

_DESCRIPTION: Final = """\
TinyH5: a read-only HDF5 viewer that never loads more than it can afford.

arguments:
  FILE           an HDF5 file to open (give several to open them all)
  /OBJECT        an object path inside the FILE given before it, selected after opening
  FILE::/OBJECT  the same as FILE /OBJECT, in one argument
  --             every later argument is a file name, even one starting with '-'

examples:
  tinyh5 data.h5 /group/dataset
  tinyh5 a.h5 b.h5 /results
  tinyh5 "C:\\data\\run 1.h5::/images/stack"
"""


@dataclass(frozen=True, slots=True)
class OpenRequest:
    """One file to open and, optionally, the object to select in it."""

    path: str
    object_path: str | None


@dataclass(frozen=True, slots=True)
class CliArgs:
    """What the command line asked for. ``exit_code`` is set when the app must exit at once
    (``--help``/``--version``, already printed)."""

    requests: tuple[OpenRequest, ...]
    notices: tuple[str, ...]
    exit_code: int | None


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tinyh5",
        usage="%(prog)s [-h] [--version] [FILE [/OBJECT]] ...",
        description=_DESCRIPTION,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        add_help=False,
        allow_abbrev=False,
        exit_on_error=False,
    )
    parser.add_argument("-h", "--help", action="store_true", help="show this help and exit")
    parser.add_argument("--version", action="store_true", help="show the version and exit")
    return parser


def _print(text: str) -> None:
    """Print to stdout if there is one (``pythonw`` and GUI launchers have none)."""
    stream = sys.stdout
    if stream is None:
        return
    try:
        stream.write(text if text.endswith("\n") else text + "\n")
        stream.flush()
    except (OSError, ValueError):  # closed or broken pipe: nothing useful to do
        pass


def _is_file_token(token: str) -> bool:
    """Whether a token starting with ``/`` should still be read as a file (see module doc)."""
    if token.startswith("//"):
        return True
    _, ext = os.path.splitext(token.rstrip("/"))
    return ext.lower() in HDF5_SUFFIXES


def _pair(tokens: Sequence[str]) -> list[OpenRequest]:
    requests: list[OpenRequest] = []
    for token in tokens:
        if OBJECT_SEP in token:
            path, _, obj = token.rpartition(OBJECT_SEP)
            if path and obj.startswith("/"):
                requests.append(OpenRequest(path, obj))
                continue
            if path and not obj:
                requests.append(OpenRequest(path, None))
                continue
        if (
            token.startswith("/")
            and requests
            and requests[-1].object_path is None
            and not _is_file_token(token)
        ):
            requests[-1] = OpenRequest(requests[-1].path, token)
            continue
        requests.append(OpenRequest(token, None))
    return requests


def parse_cli(argv: Sequence[str]) -> CliArgs:
    """Parse ``argv`` (without the program name). Never raises and never exits; ``--help`` and
    ``--version`` are printed here and reported as ``exit_code = 0``."""
    args = [str(a) for a in argv]
    try:
        split = args.index("--")
    except ValueError:
        split = len(args)
    head, tail = args[:split], args[split + 1 :]
    notices: list[str] = []
    # store_true flags given a value ("--version=3") would make argparse refuse the whole line.
    flagged: list[str] = []
    for token in head:
        name = token.split("=", 1)[0]
        if "=" in token and name in ("--help", "--version"):
            notices.append(f"Option {name} takes no value; ignored: {token}")
        else:
            flagged.append(token)
    parser = _parser()
    try:
        namespace, rest = parser.parse_known_args(flagged)
        show_help, show_version = bool(namespace.help), bool(namespace.version)
    except argparse.ArgumentError as exc:
        notices.append(f"Command line: {exc}")
        rest, show_help, show_version = flagged, False, False
    if show_help:
        _print(parser.format_help())
        return CliArgs((), tuple(notices), 0)
    if show_version:
        _print(f"TinyH5 {__version__}")
        return CliArgs((), tuple(notices), 0)
    positional: list[str] = []
    for token in rest:
        if not token:
            notices.append("Empty argument ignored.")
        elif token.startswith("-"):
            notices.append(f"Unknown option ignored: {token}")
        else:
            positional.append(token)
    positional.extend(t for t in tail if t)
    if any(not t for t in tail):
        notices.append("Empty argument ignored.")
    return CliArgs(tuple(_pair(positional)), tuple(notices), None)
