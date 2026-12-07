"""Command line parsing, before Qt is imported (Qt-free) [S17].

::

    tinyh5 [-h] [--version] [--self-test] [FILE [/OBJECT]] ...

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
  imports Qt (28 ms [S16b]). ``--version`` prints ``tinyh5.__version__`` (the installed
  metadata, Milestone 6 4.1).
* Milestone 6 (4.3): ``--self-test`` with ``--self-test-report PATH`` and ``--self-test-shot
  PATH`` (also ``=PATH``; either without ``--self-test`` is ignored with a notice; the self-test
  opens the first file only), and ``--install-desktop-integration`` /
  ``--remove-desktop-integration`` (both together: exit code 2). They are parsed here into
  :class:`CliArgs`; ``app.main`` acts on them.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, Literal

import tinyh5

__all__ = [
    "HDF5_SUFFIXES",
    "INSTALL_DESKTOP_FLAG",
    "OBJECT_SEP",
    "REMOVE_DESKTOP_FLAG",
    "SELF_TEST_FLAG",
    "SELF_TEST_REPORT_FLAG",
    "SELF_TEST_SHOT_FLAG",
    "CliArgs",
    "OpenRequest",
    "parse_cli",
]

OBJECT_SEP: Final = "::"
#: Suffixes that make a ``/`` token a file rather than an object path.
HDF5_SUFFIXES: Final = frozenset(
    {
        ".h5", ".hdf5", ".he5", ".hdf", ".h5ad", ".h5mu", ".nc", ".nc4", ".cdf", ".mat",
        ".nxs", ".cxi", ".emd", ".loom",
    }
)  # fmt: skip

#: Milestone 6 (contract 4.3): the self-test and the Linux AppImage's desktop integration.
SELF_TEST_FLAG: Final = "--self-test"
SELF_TEST_REPORT_FLAG: Final = "--self-test-report"
SELF_TEST_SHOT_FLAG: Final = "--self-test-shot"
INSTALL_DESKTOP_FLAG: Final = "--install-desktop-integration"
REMOVE_DESKTOP_FLAG: Final = "--remove-desktop-integration"
#: Options that take no value: ``--x=value`` is a notice, never a refused command line.
_SWITCHES: Final = (
    "--help",
    "--version",
    SELF_TEST_FLAG,
    INSTALL_DESKTOP_FLAG,
    REMOVE_DESKTOP_FLAG,
)
#: Options that take a path, as ``--x PATH`` or ``--x=PATH``.
_PATH_OPTIONS: Final = (SELF_TEST_REPORT_FLAG, SELF_TEST_SHOT_FLAG)
_DESKTOP_ACTIONS: Final[dict[str, Literal["install", "remove"]]] = {
    INSTALL_DESKTOP_FLAG: "install",
    REMOVE_DESKTOP_FLAG: "remove",
}
_DESKTOP_CONFLICT: Final = f"Choose one of {INSTALL_DESKTOP_FLAG} and {REMOVE_DESKTOP_FLAG}."
_ONE_FILE_NOTICE: Final = "The self-test opens one file; the others are ignored."

_DESCRIPTION: Final = """\
TinyH5: a read-only HDF5 viewer that never loads more than it can afford.

arguments:
  FILE           an HDF5 file to open (give several to open them all)
  /OBJECT        an object path inside the FILE given before it, selected after opening
  FILE::/OBJECT  the same as FILE /OBJECT, in one argument
  --             every later argument is a file name, even one starting with '-'

options:
  -h, --help             show this help and exit
  --version              show the version and exit
  --self-test            open FILE (default: the bundled sample) offscreen, read it, start the
                         background worker, plot, exit 0 when everything works
  --self-test-report PATH  write the self-test's JSON report to PATH
  --self-test-shot PATH  save a PNG of the self-test's window to PATH
  --install-desktop-integration  (Linux AppImage) add TinyH5 to this user's applications and
                         file types
  --remove-desktop-integration   undo --install-desktop-integration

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
    (``--help``/``--version``, already printed: 0; conflicting desktop-integration options: 2).

    Milestone 6 (4.3): ``self_test`` (``--self-test``; ``requests`` then holds at most one
    file), the report and screenshot paths it writes (``None`` unless given with
    ``--self-test``), and ``desktop_integration`` (``"install"``, ``"remove"`` or ``None``)."""

    requests: tuple[OpenRequest, ...]
    notices: tuple[str, ...]
    exit_code: int | None
    self_test: bool = False
    self_test_report: str | None = None
    self_test_shot: str | None = None
    desktop_integration: Literal["install", "remove"] | None = None


def _parser() -> argparse.ArgumentParser:
    """``--help`` and ``--version`` (the help lists every option in the description's raw
    ``options:`` block, so its columns stay as written whatever the terminal width)."""
    parser = argparse.ArgumentParser(
        prog="tinyh5",
        usage="%(prog)s [-h] [--version] [--self-test] [FILE [/OBJECT]] ...",
        description=_DESCRIPTION,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        add_help=False,
        allow_abbrev=False,
        exit_on_error=False,
    )
    parser.add_argument("-h", "--help", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--version", action="store_true", help=argparse.SUPPRESS)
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


def _print_error(text: str) -> None:
    """Print a usage error to stderr if there is one (GUI launchers on Windows have none)."""
    stream = sys.stderr
    if stream is None:
        return
    try:
        stream.write(text if text.endswith("\n") else text + "\n")
        stream.flush()
    except (OSError, ValueError):
        pass


def _takes_value(arg: str) -> bool:
    """Whether the argument after ``--self-test-report`` / ``--self-test-shot`` is its path (as
    argparse decides: not when it looks like an option; ``-`` alone is a value)."""
    return arg == "-" or not arg.startswith("-")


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
    ``--version`` are printed here and reported as ``exit_code = 0``; both desktop-integration
    options print an error and give ``exit_code = 2``."""
    args = [str(a) for a in argv]
    try:
        split = args.index("--")
    except ValueError:
        split = len(args)
    head, tail = args[:split], args[split + 1 :]
    notices: list[str] = []
    # Switches given a value ("--version=3") would make argparse refuse the whole line; the
    # Milestone 6 options are read here, so a missing path never costs the rest of the line.
    flagged: list[str] = []
    self_test = False
    paths: dict[str, str | None] = dict.fromkeys(_PATH_OPTIONS)
    desktop: list[Literal["install", "remove"]] = []
    index = 0
    while index < len(head):
        token = head[index]
        index += 1
        name, equals, value = token.partition("=")
        if equals and name in _SWITCHES:
            notices.append(f"Option {name} takes no value; ignored: {token}")
        elif token == SELF_TEST_FLAG:
            self_test = True
        elif token in _DESKTOP_ACTIONS:
            desktop.append(_DESKTOP_ACTIONS[token])
        elif name in _PATH_OPTIONS:
            if not equals:
                value = ""
                if index < len(head) and _takes_value(head[index]):
                    value = head[index]
                    index += 1
            if value:
                paths[name] = value
            else:
                notices.append(f"Command line: argument {name}: expected one argument")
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
        _print(f"TinyH5 {tinyh5.__version__}")
        return CliArgs((), tuple(notices), 0)
    if len(set(desktop)) > 1:
        _print_error(_DESKTOP_CONFLICT)
        return CliArgs((), tuple(notices), 2)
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
    if not self_test:
        for option in _PATH_OPTIONS:
            if paths[option] is not None:
                notices.append(f"Option {option} needs {SELF_TEST_FLAG}; ignored.")
                paths[option] = None
    requests = _pair(positional)
    if self_test and len(requests) > 1:
        notices.append(_ONE_FILE_NOTICE)
        requests = requests[:1]
    return CliArgs(
        tuple(requests),
        tuple(notices),
        None,
        self_test=self_test,
        self_test_report=paths[SELF_TEST_REPORT_FLAG],
        self_test_shot=paths[SELF_TEST_SHOT_FLAG],
        desktop_integration=desktop[0] if desktop else None,
    )
