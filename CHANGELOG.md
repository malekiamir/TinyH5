# Changelog

All notable changes to TinyH5 are documented here. The format follows
[Keep a Changelog 1.1](https://keepachangelog.com/en/1.1.0/). Each milestone lists what was
cut, if anything, so nothing is left as a silent gap.

## [Unreleased]

### Added

- Project scaffold: `pyproject.toml` with exactly pinned dependencies, ruff, mypy (strict) and
  pytest configuration, MIT license, Python 3.12 pin.
- `docs/ARCHITECTURE.md`: module map, thread and process model, memory accounting, and the life
  of a read request from scroll event to painted cell.
