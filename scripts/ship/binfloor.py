"""Mach-O, ELF and PE readers and the platform-floor scan (Milestone 6 contract 4.6.3, rule 84).

Standard library only. The readers parse the binary formats' own structures, never a string
search:

* Mach-O: thin 32- and 64-bit images in either byte order and fat (universal) files, with each
  slice's ``minos`` from ``LC_BUILD_VERSION`` or ``LC_VERSION_MIN_MACOSX``. A ``CAFEBABE`` file
  that claims more than 30 slices is a Java class file and no Mach-O.
* ELF (32- and 64-bit, either byte order): the version needs of ``.gnu.version_r`` and the
  ``DT_NEEDED``/``DT_SONAME`` entries of ``.dynamic``, found through the section headers, or
  through ``PT_DYNAMIC`` when a file has none; the size of the DWARF sections, by name.
* PE: the COFF ``Machine`` field behind the ``PE\\0\\0`` signature.

Every reader accepts ``bytes`` or a read-only ``mmap`` (:func:`scan` maps each candidate file
instead of reading it) and never raises on a truncated or malformed file: it reports what it
could read. Floors: macOS slices need ``minos`` <= ``meta.MACOS_MIN`` and exactly the target's
architecture; ELF files at most ``GLIBC_2.31``, ``GLIBCXX_3.4.28`` and ``CXXABI_1.3.12`` and the
target's machine; PE files ``0x8664``. ``GLIBC_PRIVATE`` is ignored, ``GLIBC_ABI_DT_RELR`` counts
as glibc 2.36, and any other non-numeric ``GLIBC_*``, ``GLIBCXX_*`` or ``CXXABI_*`` name makes the
file an offender.
"""

from __future__ import annotations

import contextlib
import dataclasses
import mmap
import os
import re
import struct
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal

from ship import meta

__all__ = [
    "ElfInfo",
    "FloorReport",
    "Slice",
    "elf_debug_bytes",
    "elf_info",
    "elf_needed",
    "elf_soname",
    "macho_slices",
    "pe_machine",
    "scan",
]

#: What the readers accept: file contents, or a read-only map of the file.
Data = bytes | mmap.mmap

_FAT_MAGIC: Final = 0xCAFEBABE
_FAT_MAGIC_64: Final = 0xCAFEBABF
#: A fat header claiming more slices than this is a Java class file (same magic).
_FAT_MAX_ARCHS: Final = 30
_MH_MAGIC: Final = 0xFEEDFACE
_MH_MAGIC_64: Final = 0xFEEDFACF
_MH_CIGAM: Final = 0xCEFAEDFE
_MH_CIGAM_64: Final = 0xCFFAEDFE
_LC_VERSION_MIN_MACOSX: Final = 0x24
_LC_BUILD_VERSION: Final = 0x32
_CPU_NAMES: Final = {
    0x0100000C: "arm64",
    0x01000007: "x86_64",
    0x0200000C: "arm64_32",
    0x0000000C: "arm",
    0x00000007: "i386",
    0x00000012: "ppc",
    0x01000012: "ppc64",
}

_ELF_MAGIC: Final = b"\x7fELF"
_SHT_DYNAMIC: Final = 6
_SHT_NOBITS: Final = 8
_SHN_XINDEX: Final = 0xFFFF
#: Section names of DWARF data (``.zdebug``: the old compressed form), which
#: ``strip --strip-debug`` removes.
_DEBUG_PREFIXES: Final = (".debug", ".zdebug")
_SHT_GNU_VERNEED: Final = 0x6FFFFFFE
_PT_LOAD: Final = 1
_PT_DYNAMIC: Final = 2
_DT_NULL: Final = 0
_DT_NEEDED: Final = 1
_DT_STRTAB: Final = 5
_DT_STRSZ: Final = 10
_DT_SONAME: Final = 14
_DT_VERNEED: Final = 0x6FFFFFFE
_DT_VERNEEDNUM: Final = 0x6FFFFFFF
_ELF_MACHINES: Final = {62: "x86_64", 183: "arm64", 3: "i386", 40: "arm"}
#: Upper bound on the entries any table walk visits (a malformed file cannot loop).
_WALK_MAX: Final = 1 << 16

_PE_MACHINES: Final = {0x8664: "x86_64", 0xAA64: "arm64", 0x014C: "i386", 0x01C4: "arm"}
_PE_X64: Final = 0x8664

_VERSION_NAME: Final = re.compile(r"(GLIBC|GLIBCXX|CXXABI)_(.+)")
_NUMERIC: Final = re.compile(r"\d+(?:\.\d+)*")
#: ``GLIBC_ABI_DT_RELR`` marks a DT_RELR-packed binary, which needs glibc 2.36.
_GLIBC_DT_RELR: Final = (2, 36)

_MACHO_HEADS: Final = frozenset(
    {
        b"\xca\xfe\xba\xbe",
        b"\xca\xfe\xba\xbf",
        b"\xfe\xed\xfa\xce",
        b"\xfe\xed\xfa\xcf",
        b"\xce\xfa\xed\xfe",
        b"\xcf\xfa\xed\xfe",
    }
)

Format = Literal["macho", "elf", "pe"]
_TARGET_FORMAT: Final[dict[str, Format]] = {
    "macos-arm64": "macho",
    "macos-x86_64": "macho",
    "windows-x64": "pe",
    "linux-x86_64": "elf",
}
_FORMAT_NAMES: Final[dict[Format, str]] = {"macho": "Mach-O", "elf": "ELF", "pe": "PE"}


@dataclass(frozen=True, slots=True)
class Slice:
    """One architecture of a Mach-O file: ``arch`` is ``"arm64"``, ``"x86_64"`` (or another
    known name, else the CPU type in hex) and ``minos`` the minimum macOS, if the slice says."""

    arch: str
    minos: tuple[int, int, int] | None


@dataclass(frozen=True, slots=True)
class ElfInfo:
    """What an ELF file needs: its machine (``e_machine``), the highest ``GLIBC``, ``GLIBCXX``
    and ``CXXABI`` versions in its version needs (None when it needs none) and ``problems``:
    non-numeric version names other than ``GLIBC_PRIVATE`` and ``GLIBC_ABI_DT_RELR``, and
    version tables that could not be read."""

    machine: int
    glibc: tuple[int, ...] | None
    glibcxx: tuple[int, ...] | None
    cxxabi: tuple[int, ...] | None
    problems: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class FloorReport:
    """The floor scan of one bundle: binaries read, slices or files per architecture, the
    highest floors met and the offenders (``"<relative path>: <reasons>"``, sorted)."""

    binaries: int
    per_arch: dict[str, int]
    macos_max: tuple[int, int, int] | None
    glibc_max: tuple[int, ...] | None
    glibcxx_max: tuple[int, ...] | None
    cxxabi_max: tuple[int, ...] | None
    offenders: list[str]


def _u32(data: Data, offset: int, end: str = "<") -> int | None:
    if offset < 0 or offset + 4 > len(data):
        return None
    value: int = struct.unpack_from(end + "I", data, offset)[0]
    return value


def _version(packed: int) -> tuple[int, int, int]:
    return (packed >> 16, (packed >> 8) & 0xFF, packed & 0xFF)


def _cpu_name(cputype: int) -> str:
    cputype &= 0xFFFFFFFF
    return _CPU_NAMES.get(cputype, hex(cputype))


def _thin_slice(data: Data, base: int, arch_hint: str | None = None) -> Slice | None:
    """The slice of the thin Mach-O image at ``base``; ``None`` when there is none (or, inside
    a fat file, a slice of ``arch_hint`` without a version when the image is not Mach-O)."""
    magic = _u32(data, base)
    if magic in (_MH_MAGIC, _MH_MAGIC_64):
        end = "<"
    elif magic in (_MH_CIGAM, _MH_CIGAM_64):
        end = ">"
    else:
        return None if arch_hint is None else Slice(arch_hint, None)
    header_size = 32 if magic in (_MH_MAGIC_64, _MH_CIGAM_64) else 28
    if base + header_size > len(data):
        return None if arch_hint is None else Slice(arch_hint, None)
    _magic, cputype, _sub, _filetype, ncmds, sizeofcmds, _flags = struct.unpack_from(
        end + "IiiIIII", data, base
    )
    arch = _cpu_name(cputype)
    offset = base + header_size
    limit = min(offset + sizeofcmds, len(data))
    minos: tuple[int, int, int] | None = None
    for _ in range(min(ncmds, _WALK_MAX)):
        if offset + 8 > limit:
            break
        cmd, cmdsize = struct.unpack_from(end + "II", data, offset)
        if cmdsize < 8:
            break
        found: tuple[int, int, int] | None = None
        if cmd == _LC_BUILD_VERSION and offset + 16 <= limit:
            found = _version(struct.unpack_from(end + "I", data, offset + 12)[0])
        elif cmd == _LC_VERSION_MIN_MACOSX and offset + 12 <= limit:
            found = _version(struct.unpack_from(end + "I", data, offset + 8)[0])
        if found is not None and (minos is None or found > minos):
            minos = found
        offset += cmdsize
    return Slice(arch, minos)


def macho_slices(data: Data) -> list[Slice]:
    """Every slice of a thin or fat Mach-O file; ``[]`` for anything else (a ``CAFEBABE`` file
    with more than 30 slices is a Java class file)."""
    head = _u32(data, 0, ">")
    if head in (_FAT_MAGIC, _FAT_MAGIC_64):
        count = _u32(data, 4, ">")
        if count is None or (head == _FAT_MAGIC and count > _FAT_MAX_ARCHS):
            return []
        entry_size = 20 if head == _FAT_MAGIC else 32
        slices: list[Slice] = []
        for index in range(min(count, _FAT_MAX_ARCHS)):
            entry = 8 + index * entry_size
            if entry + entry_size > len(data):
                break
            if head == _FAT_MAGIC:
                cputype, _sub, offset, _size, _align = struct.unpack_from(">iiIII", data, entry)
            else:
                cputype, _sub, offset, _size, _align, _res = struct.unpack_from(
                    ">iiQQII", data, entry
                )
            found = _thin_slice(data, offset, _cpu_name(cputype))
            if found is not None:
                slices.append(found)
        return slices
    found = _thin_slice(data, 0)
    return [] if found is None else [found]


@dataclass(frozen=True, slots=True)
class _Elf:
    end: str
    wide: bool
    machine: int
    phoff: int
    phentsize: int
    phnum: int
    shoff: int
    shentsize: int
    shnum: int
    shstrndx: int


@dataclass(frozen=True, slots=True)
class _Section:
    type: int
    offset: int
    size: int
    link: int
    info: int
    entsize: int
    name: int


@dataclass(frozen=True, slots=True)
class _Dynamic:
    """The dynamic-linking view of an ELF file, in file offsets."""

    entries: list[tuple[int, int]]
    strtab: tuple[int, int] | None
    verneed: tuple[int, int, tuple[int, int] | None] | None
    error: str | None = None


def _elf_header(data: Data) -> _Elf | None:
    if len(data) < 52 or data[:4] != _ELF_MAGIC:
        return None
    ei_class, ei_data = data[4], data[5]
    if ei_class not in (1, 2) or ei_data not in (1, 2):
        return None
    end = "<" if ei_data == 1 else ">"
    if ei_class == 2:
        if len(data) < 64:
            return None
        fields = struct.unpack_from(end + "HHIQQQIHHHHHH", data, 16)
    else:
        fields = struct.unpack_from(end + "HHIIIIIHHHHHH", data, 16)
    _type, machine, _ver, _entry, phoff, shoff, _flags, _ehsize = fields[:8]
    phentsize, phnum, shentsize, shnum, shstrndx = fields[8:]
    elf = _Elf(
        end, ei_class == 2, machine, phoff, phentsize, phnum, shoff, shentsize, shnum, shstrndx
    )
    # Too many sections for the header's fields: section 0's size has the count and its link
    # the index of the section-name table.
    if (shnum == 0 or shstrndx == _SHN_XINDEX) and shoff:
        first = _sections(data, dataclasses.replace(elf, shnum=1))
        if first:
            elf = dataclasses.replace(
                elf,
                shnum=first[0].size if shnum == 0 else shnum,
                shstrndx=first[0].link if shstrndx == _SHN_XINDEX else shstrndx,
            )
    return elf


def _sections(data: Data, elf: _Elf) -> list[_Section]:
    fmt = elf.end + ("IIQQQQIIQQ" if elf.wide else "IIIIIIIIII")
    need = struct.calcsize(fmt)
    if elf.shoff == 0 or elf.shentsize < need:
        return []
    out: list[_Section] = []
    for index in range(min(elf.shnum, _WALK_MAX)):
        offset = elf.shoff + index * elf.shentsize
        if offset + need > len(data):
            break
        # The 32- and 64-bit section headers list the same fields in the same order.
        name, sh_type, _flags, _addr, sh_offset, sh_size, link, info, _align, entsize = (
            struct.unpack_from(fmt, data, offset)
        )
        out.append(_Section(sh_type, sh_offset, sh_size, link, info, entsize, name))
    return out


def _dyn_entries(data: Data, elf: _Elf, offset: int, size: int) -> list[tuple[int, int]]:
    fmt = elf.end + ("qQ" if elf.wide else "iI")
    step = struct.calcsize(fmt)
    entries: list[tuple[int, int]] = []
    stop = min(offset + size, len(data))
    while offset + step <= stop and len(entries) < _WALK_MAX:
        tag, value = struct.unpack_from(fmt, data, offset)
        if tag == _DT_NULL:
            break
        entries.append((tag, value))
        offset += step
    return entries


def _from_sections(data: Data, elf: _Elf, sections: list[_Section]) -> _Dynamic:
    entries: list[tuple[int, int]] = []
    strtab: tuple[int, int] | None = None
    verneed: tuple[int, int, tuple[int, int] | None] | None = None
    for section in sections:
        if section.type == _SHT_DYNAMIC and not entries:
            entries = _dyn_entries(data, elf, section.offset, section.size)
            if 0 <= section.link < len(sections):
                linked = sections[section.link]
                strtab = (linked.offset, linked.size)
        elif section.type == _SHT_GNU_VERNEED and verneed is None:
            names: tuple[int, int] | None = None
            if 0 <= section.link < len(sections):
                names = (sections[section.link].offset, sections[section.link].size)
            verneed = (section.offset, section.info, names)
    return _Dynamic(entries, strtab, verneed)


def _from_segments(data: Data, elf: _Elf) -> _Dynamic:
    fmt = elf.end + ("IIQQQQQQ" if elf.wide else "IIIIIIII")
    need = struct.calcsize(fmt)
    loads: list[tuple[int, int, int]] = []  # (vaddr, filesz, offset)
    dynamic: tuple[int, int] | None = None
    if elf.phoff == 0 or elf.phentsize < need:
        return _Dynamic([], None, None)
    for index in range(min(elf.phnum, _WALK_MAX)):
        offset = elf.phoff + index * elf.phentsize
        if offset + need > len(data):
            break
        fields = struct.unpack_from(fmt, data, offset)
        if elf.wide:
            p_type, _flags, p_offset, p_vaddr, _paddr, p_filesz = fields[:6]
        else:
            p_type, p_offset, p_vaddr, _paddr, p_filesz = fields[:5]
        if p_type == _PT_LOAD:
            loads.append((p_vaddr, p_filesz, p_offset))
        elif p_type == _PT_DYNAMIC and dynamic is None:
            dynamic = (p_offset, p_filesz)
    if dynamic is None:
        return _Dynamic([], None, None)

    def file_offset(vaddr: int) -> int | None:
        for start, size, offset in loads:
            if start <= vaddr < start + size:
                return vaddr - start + offset
        return None

    entries = _dyn_entries(data, elf, *dynamic)
    values = dict(entries[::-1])  # the first entry of each tag wins
    strtab: tuple[int, int] | None = None
    if _DT_STRTAB in values:
        start = file_offset(values[_DT_STRTAB])
        if start is not None:
            strtab = (start, values.get(_DT_STRSZ, len(data) - start))
    verneed: tuple[int, int, tuple[int, int] | None] | None = None
    if _DT_VERNEED in values:
        start = file_offset(values[_DT_VERNEED])
        if start is None:
            return _Dynamic(entries, strtab, None, "the version needs lie outside the file")
        verneed = (start, values.get(_DT_VERNEEDNUM, 0), strtab)
    return _Dynamic(entries, strtab, verneed)


def _dynamic(data: Data) -> tuple[_Elf, _Dynamic] | None:
    elf = _elf_header(data)
    if elf is None:
        return None
    sections = _sections(data, elf)
    if sections:
        return elf, _from_sections(data, elf, sections)
    return elf, _from_segments(data, elf)


def _cstr(data: Data, table: tuple[int, int] | None, offset: int) -> str | None:
    if table is None:
        return None
    start, size = table
    position = start + offset
    stop = min(start + size, len(data))
    if offset < 0 or position >= stop:
        return None
    end = data.find(b"\0", position, stop)
    if end < 0:
        return None
    return data[position:end].decode("utf-8", errors="replace")


def _version_names(data: Data, elf: _Elf, dyn: _Dynamic) -> tuple[list[str], list[str]]:
    """The version names (``vna_name``) of ``.gnu.version_r`` and the problems met reading it."""
    problems: list[str] = [] if dyn.error is None else [dyn.error]
    if dyn.verneed is None:
        return [], problems
    offset, count, names = dyn.verneed
    out: list[str] = []
    for _ in range(min(count, _WALK_MAX)):
        if offset + 16 > len(data):
            problems.append("the version needs are cut short")
            break
        _vn_version, vn_cnt, _vn_file, vn_aux, vn_next = struct.unpack_from(
            elf.end + "HHIII", data, offset
        )
        aux = offset + vn_aux
        for _ in range(min(vn_cnt, _WALK_MAX)):
            if aux + 16 > len(data):
                problems.append("the version needs are cut short")
                break
            _hash, _flags, _other, vna_name, vna_next = struct.unpack_from(
                elf.end + "IHHII", data, aux
            )
            name = _cstr(data, names, vna_name)
            if name is None:
                problems.append("a version name lies outside its string table")
            else:
                out.append(name)
            if vna_next == 0:
                break
            aux += vna_next
        if vn_next == 0:
            break
        offset += vn_next
    return out, problems


def _numbers(text: str) -> tuple[int, ...] | None:
    if _NUMERIC.fullmatch(text) is None:
        return None
    return tuple(int(part) for part in text.split("."))


def elf_info(data: Data) -> ElfInfo | None:
    """Machine and newest ``GLIBC``/``GLIBCXX``/``CXXABI`` version needs of an ELF file, read
    from its ``.gnu.version_r`` (never a string search); None for a file that is not ELF."""
    found = _dynamic(data)
    if found is None:
        return None
    elf, dyn = found
    names, problems = _version_names(data, elf, dyn)
    best: dict[str, tuple[int, ...]] = {}
    for name in names:
        match = _VERSION_NAME.fullmatch(name)
        if match is None:
            continue
        family, suffix = match.groups()
        if family == "GLIBC" and suffix == "PRIVATE":
            continue
        numbers: tuple[int, ...] | None = (
            _GLIBC_DT_RELR if family == "GLIBC" and suffix == "ABI_DT_RELR" else _numbers(suffix)
        )
        if numbers is None:
            problems.append(f"unknown version name {name}")
            continue
        if family not in best or _padded_gt(numbers, best[family]):
            best[family] = numbers
    return ElfInfo(
        machine=elf.machine,
        glibc=best.get("GLIBC"),
        glibcxx=best.get("GLIBCXX"),
        cxxabi=best.get("CXXABI"),
        problems=tuple(dict.fromkeys(problems)),
    )


def elf_debug_bytes(data: Data) -> int | None:
    """The bytes of an ELF file's DWARF sections (``.debug*``, ``.zdebug*``: what
    ``strip --strip-debug`` removes and nothing at run time reads); None for a file that is not
    ELF."""
    elf = _elf_header(data)
    if elf is None:
        return None
    sections = _sections(data, elf)
    if not 0 < elf.shstrndx < len(sections):
        return 0
    names = sections[elf.shstrndx]
    table = (names.offset, names.size)
    total = 0
    for section in sections:
        name = _cstr(data, table, section.name)
        if section.type != _SHT_NOBITS and name is not None and name.startswith(_DEBUG_PREFIXES):
            total += section.size
    return total


def elf_needed(data: Data) -> list[str]:
    """The ``DT_NEEDED`` names of an ELF file, in order; ``[]`` for a file that is not ELF."""
    found = _dynamic(data)
    if found is None:
        return []
    _elf, dyn = found
    out: list[str] = []
    for tag, value in dyn.entries:
        if tag == _DT_NEEDED:
            name = _cstr(data, dyn.strtab, value)
            if name:
                out.append(name)
    return out


def elf_soname(data: Data) -> str | None:
    """The ``DT_SONAME`` of an ELF file, if it has one."""
    found = _dynamic(data)
    if found is None:
        return None
    _elf, dyn = found
    for tag, value in dyn.entries:
        if tag == _DT_SONAME:
            return _cstr(data, dyn.strtab, value)
    return None


def pe_machine(data: Data) -> int | None:
    """The COFF ``Machine`` of a PE file (``0x8664`` for x64); None for anything else."""
    if len(data) < 64 or data[:2] != b"MZ":
        return None
    pe = _u32(data, 0x3C)
    if pe is None or pe + 6 > len(data) or data[pe : pe + 4] != b"PE\0\0":
        return None
    machine: int = struct.unpack_from("<H", data, pe + 4)[0]
    return machine


def _padded_gt(left: tuple[int, ...], right: tuple[int, ...]) -> bool:
    width = max(len(left), len(right))
    return left + (0,) * (width - len(left)) > right + (0,) * (width - len(right))


def _fmt(version: tuple[int, ...]) -> str:
    return ".".join(str(part) for part in version)


def _binaries(root: Path) -> Iterator[tuple[str, Path, str | None]]:
    """``(relative POSIX path, path, error)`` of every regular file under ``root`` whose first
    bytes name a binary format, and of every file that cannot be read (``error`` says why), in
    sorted order; symbolic links are neither followed nor read."""
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames.sort()
        for name in sorted(filenames):
            path = Path(dirpath, name)
            if path.is_symlink() or not path.is_file():
                continue
            rel = path.relative_to(root).as_posix()
            try:
                with path.open("rb") as handle:
                    head = handle.read(4)
            except OSError as exc:
                yield rel, path, exc.strerror or type(exc).__name__
                continue
            if head in _MACHO_HEADS or head == _ELF_MAGIC or head[:2] == b"MZ":
                yield rel, path, None


@contextlib.contextmanager
def _mapped(path: Path) -> Iterator[Data]:
    """The file's contents as a read-only map (an empty file as ``b""``)."""
    with path.open("rb") as handle:
        if os.fstat(handle.fileno()).st_size == 0:
            yield b""
            return
        with mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as mapped:
            yield mapped


def _limit_text(family: str, version: tuple[int, ...]) -> str:
    return f"{family}_{_fmt(version)}"


def scan(root: Path, target: str) -> FloorReport:
    """Scan every binary under ``root`` (symbolic links are not followed) against ``target``'s
    floor; offenders are files above the floor, of another architecture or of another format."""
    meta.check_target(target)
    if not root.is_dir():
        raise meta.ShipError(f"cannot scan {root}: it is not a folder")
    want_format = _TARGET_FORMAT[target]
    want_arch = meta.target_arch(target)
    macos_limit: tuple[int, ...] = _numbers(meta.MACOS_MIN) or (0,)
    per_arch: Counter[str] = Counter()
    binaries = 0
    macos_max: tuple[int, int, int] | None = None
    best: dict[str, tuple[int, ...] | None] = {"GLIBC": None, "GLIBCXX": None, "CXXABI": None}
    limits: dict[str, tuple[int, ...]] = {
        "GLIBC": meta.GLIBC_MAX,
        "GLIBCXX": meta.GLIBCXX_MAX,
        "CXXABI": meta.CXXABI_MAX,
    }
    offenders: list[str] = []
    for rel, path, error in _binaries(root):
        reasons: list[str] = []
        kind: Format | None = None
        try:
            if error is not None:
                raise OSError(error)
            with _mapped(path) as data:
                slices = macho_slices(data)
                info = None if slices else elf_info(data)
                machine = None if slices or info is not None else pe_machine(data)
        except (OSError, ValueError) as exc:  # a file that cannot be checked never passes
            offenders.append(f"{rel}: cannot be read ({exc})")
            continue
        if slices:
            kind = "macho"
            for item in slices:
                per_arch[item.arch] += 1
                if item.minos is not None and (macos_max is None or item.minos > macos_max):
                    macos_max = item.minos
                if want_format != "macho":
                    continue
                if item.arch != want_arch:
                    reasons.append(f"{item.arch} slice in a {target} bundle")
                if item.minos is not None and _padded_gt(item.minos, macos_limit):
                    reasons.append(
                        f"{item.arch} minos {_fmt(item.minos)} is above macOS {meta.MACOS_MIN}"
                    )
        elif info is not None:
            kind = "elf"
            arch = _ELF_MACHINES.get(info.machine, hex(info.machine))
            per_arch[arch] += 1
            needs = {"GLIBC": info.glibc, "GLIBCXX": info.glibcxx, "CXXABI": info.cxxabi}
            for family, version in needs.items():
                current = best[family]
                if version is not None and (current is None or _padded_gt(version, current)):
                    best[family] = version
            if want_format == "elf":
                if arch != want_arch:
                    reasons.append(f"ELF machine {arch} in a {target} bundle")
                for family, version in needs.items():
                    if version is not None and _padded_gt(version, limits[family]):
                        reasons.append(
                            f"needs {_limit_text(family, version)} "
                            f"(the floor is {_limit_text(family, limits[family])})"
                        )
                reasons.extend(info.problems)
        elif machine is not None:
            kind = "pe"
            arch = _PE_MACHINES.get(machine, hex(machine))
            per_arch[arch] += 1
            if want_format == "pe" and machine != _PE_X64:
                reasons.append(f"PE machine {hex(machine)} in a {target} bundle (expected 0x8664)")
        if kind is None:
            continue
        binaries += 1
        if kind != want_format:
            reasons.append(f"{_FORMAT_NAMES[kind]} binary in a {target} bundle")
        if reasons:
            offenders.append(f"{rel}: {'; '.join(dict.fromkeys(reasons))}")
    return FloorReport(
        binaries=binaries,
        per_arch=dict(sorted(per_arch.items())),
        macos_max=macos_max,
        glibc_max=best["GLIBC"],
        glibcxx_max=best["GLIBCXX"],
        cxxabi_max=best["CXXABI"],
        offenders=sorted(offenders),
    )
