"""``ship.binfloor``: Mach-O, ELF and PE readers and the platform-floor scan (contract 4.6.3, 8.1).

Every binary is synthetic, written here with ``struct`` (the builders below are also used by
``test_ship_rules.py`` and ``test_bundlecheck.py``); on macOS the real repository ``.venv``
and the uv-managed CPython are scanned too [FL1].
"""

from __future__ import annotations

import os
import platform
import re
import struct
import sys
import sysconfig
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Final

import pytest
from ship import binfloor, meta
from ship.binfloor import ElfInfo, Slice

CPU = {"arm64": 0x0100000C, "x86_64": 0x01000007, "i386": 7}
LC_UUID = 0x1B
LC_BUILD_VERSION = 0x32
LC_VERSION_MIN_MACOSX = 0x24


def _packed(version: tuple[int, int, int]) -> int:
    return (version[0] << 16) | (version[1] << 8) | version[2]


def macho(
    arch: str = "arm64",
    minos: tuple[int, int, int] | None = (12, 0, 0),
    *,
    command: str = "build",
    bits: int = 64,
    big_endian: bool = False,
) -> bytes:
    """A thin Mach-O image: an ``LC_UUID`` and, unless ``minos`` is None, a version command."""
    end = ">" if big_endian else "<"
    commands = struct.pack(end + "II", LC_UUID, 24) + bytes(16)
    count = 1
    if minos is not None:
        if command == "build":
            commands += struct.pack(end + "IIIIII", LC_BUILD_VERSION, 24, 1, _packed(minos), 0, 0)
        else:
            commands += struct.pack(end + "IIII", LC_VERSION_MIN_MACOSX, 16, _packed(minos), 0)
        count += 1
    magic = 0xFEEDFACF if bits == 64 else 0xFEEDFACE
    header = struct.pack(end + "IiiIIII", magic, CPU[arch], 0, 6, count, len(commands), 0)
    if bits == 64:
        header += bytes(4)
    return header + commands + bytes(64)


def fat(images: Sequence[tuple[str, bytes]], *, wide: bool = False) -> bytes:
    """A fat (universal) file holding each ``(arch, image)`` at a 256-byte aligned offset."""
    entry = 32 if wide else 20
    offset = 256
    entries = b""
    body = b""
    for arch, image in images:
        start = offset + len(body)
        if wide:
            entries += struct.pack(">iiQQII", CPU[arch], 0, start, len(image), 8, 0)
        else:
            entries += struct.pack(">iiIII", CPU[arch], 0, start, len(image), 8)
        body += image + bytes(-len(image) % 256)
    header = struct.pack(">II", 0xCAFEBABF if wide else 0xCAFEBABE, len(images)) + entries
    assert len(header) == 8 + entry * len(images) <= offset
    return header + bytes(offset - len(header)) + body


def java_class() -> bytes:
    """A Java class file: the fat magic followed by version 52 (more than 30 'slices')."""
    return b"\xca\xfe\xba\xbe\x00\x00\x00\x34" + bytes(64)


def pe(machine: int = 0x8664) -> bytes:
    """A minimal PE image: ``MZ`` header, ``e_lfanew`` = 0x80, ``PE\\0\\0`` and the machine."""
    data = bytearray(0x100)
    data[:2] = b"MZ"
    struct.pack_into("<I", data, 0x3C, 0x80)
    data[0x80:0x84] = b"PE\0\0"
    struct.pack_into("<H", data, 0x84, machine)
    return bytes(data)


class _Strings:
    def __init__(self) -> None:
        self.data = bytearray(b"\0")
        self.index: dict[str, int] = {}

    def add(self, text: str) -> int:
        if text not in self.index:
            self.index[text] = len(self.data)
            self.data += text.encode() + b"\0"
        return self.index[text]


def elf(
    *,
    needed: Sequence[str] = (),
    soname: str | None = None,
    versions: Mapping[str, Sequence[str]] | None = None,
    machine: int = 62,
    sections: bool = True,
    bits: int = 64,
    big_endian: bool = False,
) -> bytes:
    """A shared library with ``.dynstr``, ``.dynamic`` (``DT_NEEDED`` in order, ``DT_SONAME``)
    and ``.gnu.version_r`` (``versions``: needed file -> version names), with section headers
    or (``sections=False``) only program headers (``PT_LOAD`` + ``PT_DYNAMIC``)."""
    end = ">" if big_endian else "<"
    wide = bits == 64
    base = 0x400000
    strings = _Strings()
    for name in [*needed, *([soname] if soname else [])]:
        strings.add(name)
    verneed = bytearray()
    files = list((versions or {}).items())
    for index, (file, names) in enumerate(files):
        following = 0 if index == len(files) - 1 else 16 + 16 * len(names)
        verneed += struct.pack(end + "HHIII", 1, len(names), strings.add(file), 16, following)
        for position, name in enumerate(names):
            nxt = 0 if position == len(names) - 1 else 16
            verneed += struct.pack(end + "IHHII", 0, 0, position + 2, strings.add(name), nxt)
    ehsize, phentsize, shentsize = (64, 56, 64) if wide else (52, 32, 40)
    dyn_fmt = end + ("qQ" if wide else "iI")
    phnum = 0 if sections else 2

    def aligned(offset: int) -> int:
        return offset + -offset % 8

    dynstr_off = ehsize + phnum * phentsize
    verneed_off = aligned(dynstr_off + len(strings.data))
    dynamic_off = aligned(verneed_off + len(verneed))
    entries = [(1, strings.index[name]) for name in needed]
    entries += [(14, strings.index[soname])] if soname else []
    entries += [(5, base + dynstr_off), (10, len(strings.data))]
    entries += [(0x6FFFFFFE, base + verneed_off), (0x6FFFFFFF, len(files))] if files else []
    dynamic = b"".join(struct.pack(dyn_fmt, tag, value) for tag, value in [*entries, (0, 0)])
    shoff = aligned(dynamic_off + len(dynamic))

    def shdr(kind: int, offset: int, size: int, link: int = 0, info: int = 0) -> bytes:
        fmt = end + ("IIQQQQIIQQ" if wide else "IIIIIIIIII")
        entsize = struct.calcsize(dyn_fmt) if kind == 6 else 0
        address = base + offset if kind else 0
        return struct.pack(fmt, 0, kind, 2, address, offset, size, link, info, 8, entsize)

    shdrs = [
        shdr(0, 0, 0),
        shdr(3, dynstr_off, len(strings.data)),
        shdr(6, dynamic_off, len(dynamic), link=1),
    ]
    shdrs += [shdr(0x6FFFFFFE, verneed_off, len(verneed), 1, len(files))] if files else []
    total = shoff + (len(shdrs) * shentsize if sections else 0)

    def phdr(kind: int, offset: int, size: int) -> bytes:
        if wide:
            return struct.pack(end + "IIQQQQQQ", kind, 4, offset, base + offset, 0, size, size, 8)
        return struct.pack(end + "IIIIIIII", kind, offset, base + offset, 0, size, size, 4, 8)

    data = bytearray(total)
    data[:4] = b"\x7fELF"
    data[4:7] = bytes([2 if wide else 1, 2 if big_endian else 1, 1])
    struct.pack_into(
        end + ("HHIQQQIHHHHHH" if wide else "HHIIIIIHHHHHH"),
        data,
        16,
        3,  # ET_DYN
        machine,
        1,
        0,
        0 if sections else ehsize,
        shoff if sections else 0,
        0,
        ehsize,
        phentsize,
        phnum,
        shentsize,
        len(shdrs) if sections else 0,
        0,
    )
    if not sections:
        data[ehsize : ehsize + 2 * phentsize] = phdr(1, 0, total) + phdr(
            2, dynamic_off, len(dynamic)
        )
    data[dynstr_off : dynstr_off + len(strings.data)] = strings.data
    data[verneed_off : verneed_off + len(verneed)] = verneed
    data[dynamic_off : dynamic_off + len(dynamic)] = dynamic
    if sections:
        data[shoff:total] = b"".join(shdrs)
    return bytes(data)


def named_elf(
    sections: Sequence[tuple[str, int, int]],
    *,
    bits: int = 64,
    big_endian: bool = False,
    xindex: bool = False,
) -> bytes:
    """An ELF file whose sections are ``(name, type, size)`` (zero contents; ``SHT_NOBITS``,
    type 8, takes no file bytes), named through a trailing ``.shstrtab``. ``xindex``: the
    header's ``e_shstrndx`` is ``SHN_XINDEX`` and section 0's link holds the index."""
    end = ">" if big_endian else "<"
    wide = bits == 64
    ehsize, shentsize = (64, 64) if wide else (52, 40)
    names = _Strings()
    headers: list[tuple[int, int, int, int]] = []
    offset = ehsize
    for name, kind, size in sections:
        headers.append((names.add(name), kind, offset, size))
        offset += 0 if kind == 8 else size
    headers.append((names.add(".shstrtab"), 3, offset, len(names.data)))
    strtab_off = offset
    shoff = offset + len(names.data)
    shoff += -shoff % 8
    shstrndx = len(headers)  # section 0 comes first
    fmt = end + ("IIQQQQIIQQ" if wide else "IIIIIIIIII")
    table = [struct.pack(fmt, 0, 0, 0, 0, 0, 0, shstrndx if xindex else 0, 0, 0, 0)]
    table += [
        struct.pack(fmt, n, kind, 0, 0, at, size, 0, 0, 1, 0) for n, kind, at, size in headers
    ]
    data = bytearray(shoff + len(table) * shentsize)
    data[:4] = b"\x7fELF"
    data[4:7] = bytes([2 if wide else 1, 2 if big_endian else 1, 1])
    struct.pack_into(
        end + ("HHIQQQIHHHHHH" if wide else "HHIIIIIHHHHHH"),
        data,
        16,
        3,  # ET_DYN
        62,
        1,
        0,
        0,
        shoff,
        0,
        ehsize,
        0,
        0,
        shentsize,
        len(table),
        0xFFFF if xindex else shstrndx,
    )
    data[strtab_off : strtab_off + len(names.data)] = names.data
    data[shoff:] = b"".join(table)
    return bytes(data)


#: ``.debug*`` and ``.zdebug*`` count, by name; an ``SHT_NOBITS`` one holds no bytes, and
#: ``.gnu_debuglink`` is no DWARF.
DEBUG_SECTIONS: Final = (
    (".text", 1, 64),
    (".debug_info", 1, 300),
    (".debug_line", 1, 50),
    (".zdebug_str", 1, 20),
    (".debug_empty", 8, 1000),
    (".gnu_debuglink", 1, 16),
    (".symtab", 2, 48),
)
DEBUG_BYTES: Final = 300 + 50 + 20

LIBC = "libc.so.6"
LIBSTDCXX = "libstdc++.so.6"


def test_thin_macho_with_build_version() -> None:
    assert binfloor.macho_slices(macho("arm64", (12, 0, 0))) == [Slice("arm64", (12, 0, 0))]
    assert binfloor.macho_slices(macho("x86_64", (14, 2, 1))) == [Slice("x86_64", (14, 2, 1))]


def test_thin_macho_with_version_min_and_without_version() -> None:
    image = macho("x86_64", (10, 13, 0), command="min")
    assert binfloor.macho_slices(image) == [Slice("x86_64", (10, 13, 0))]
    assert binfloor.macho_slices(macho("arm64", None)) == [Slice("arm64", None)]


def test_thin_macho_32_bit_and_big_endian() -> None:
    assert binfloor.macho_slices(macho("i386", (10, 6, 0), bits=32)) == [Slice("i386", (10, 6, 0))]
    image = macho("arm64", (11, 0, 0), big_endian=True)
    assert binfloor.macho_slices(image) == [Slice("arm64", (11, 0, 0))]


@pytest.mark.parametrize("wide", [False, True])
def test_fat_macho_lists_every_slice(wide: bool) -> None:
    images = [("arm64", macho("arm64", (11, 0, 0))), ("x86_64", macho("x86_64", (10, 9, 0)))]
    data = fat(images, wide=wide)
    assert binfloor.macho_slices(data) == [Slice("arm64", (11, 0, 0)), Slice("x86_64", (10, 9, 0))]


def test_fat_slice_that_is_not_macho_keeps_its_architecture() -> None:
    data = fat([("arm64", b"!<arch>\n" + bytes(64))])
    assert binfloor.macho_slices(data) == [Slice("arm64", None)]


def test_java_class_and_other_files_are_not_macho() -> None:
    assert binfloor.macho_slices(java_class()) == []
    assert binfloor.macho_slices(elf()) == []
    assert binfloor.macho_slices(b"") == []
    assert binfloor.macho_slices(b"plain text, not a binary") == []


def test_truncated_macho_never_raises() -> None:
    image = macho("arm64", (12, 0, 0))
    for size in range(len(image)):
        binfloor.macho_slices(image[:size])
    data = fat([("arm64", image)])
    for size in range(0, len(data), 7):
        binfloor.macho_slices(data[:size])


def test_elf_version_needs_are_parsed_exactly() -> None:
    data = elf(
        needed=[LIBSTDCXX, LIBC],
        versions={
            LIBC: ["GLIBC_2.2.5", "GLIBC_2.28", "GLIBC_2.34"],
            LIBSTDCXX: ["GLIBCXX_3.4", "GLIBCXX_3.4.29", "CXXABI_1.3", "CXXABI_1.3.13"],
        },
    )
    assert binfloor.elf_info(data) == ElfInfo(62, (2, 34), (3, 4, 29), (1, 3, 13), ())


def test_glibc_private_is_ignored() -> None:
    data = elf(needed=[LIBC], versions={LIBC: ["GLIBC_2.17", "GLIBC_PRIVATE"]})
    assert binfloor.elf_info(data) == ElfInfo(62, (2, 17), None, None, ())


def test_glibc_abi_dt_relr_counts_as_2_36() -> None:
    data = elf(needed=[LIBC], versions={LIBC: ["GLIBC_2.17", "GLIBC_ABI_DT_RELR"]})
    info = binfloor.elf_info(data)
    assert info is not None
    assert info.glibc == (2, 36)
    assert info.problems == ()


def test_unknown_version_name_is_a_problem() -> None:
    data = elf(needed=[LIBC], versions={LIBC: ["GLIBC_2.17", "GLIBC_SOMETHING"]})
    info = binfloor.elf_info(data)
    assert info is not None
    assert info.glibc == (2, 17)
    assert info.problems == ("unknown version name GLIBC_SOMETHING",)
    other = elf(needed=[LIBSTDCXX], versions={LIBSTDCXX: ["CXXABI_TM_1", "OTHER_1.0"]})
    other_info = binfloor.elf_info(other)
    assert other_info is not None
    assert other_info.problems == ("unknown version name CXXABI_TM_1",)


def test_elf_without_version_needs() -> None:
    assert binfloor.elf_info(elf(needed=[LIBC])) == ElfInfo(62, None, None, None, ())


def test_elf_needed_in_order_and_soname() -> None:
    names = ["libQt6Gui.so.6", "libQt6Core.so.6", "libxcb-cursor.so.0", LIBC]
    data = elf(needed=names, soname="libqxcb.so")
    assert binfloor.elf_needed(data) == names
    assert binfloor.elf_soname(data) == "libqxcb.so"
    assert binfloor.elf_soname(elf(needed=names)) is None


def test_elf_without_section_headers_uses_the_dynamic_segment() -> None:
    versions = {LIBC: ["GLIBC_2.28"], LIBSTDCXX: ["GLIBCXX_3.4.28", "CXXABI_1.3.12"]}
    data = elf(needed=[LIBSTDCXX, LIBC], soname="libz9.so.1", versions=versions, sections=False)
    assert binfloor.elf_needed(data) == [LIBSTDCXX, LIBC]
    assert binfloor.elf_soname(data) == "libz9.so.1"
    assert binfloor.elf_info(data) == ElfInfo(62, (2, 28), (3, 4, 28), (1, 3, 12), ())


@pytest.mark.parametrize(("bits", "big_endian"), [(32, False), (32, True), (64, True)])
def test_elf_other_classes_and_byte_orders(bits: int, big_endian: bool) -> None:
    for sections in (True, False):
        data = elf(
            needed=["libm.so.6", LIBC],
            versions={LIBC: ["GLIBC_2.4", "GLIBC_2.31"]},
            machine=40 if bits == 32 else 62,
            sections=sections,
            bits=bits,
            big_endian=big_endian,
        )
        assert binfloor.elf_needed(data) == ["libm.so.6", LIBC]
        info = binfloor.elf_info(data)
        assert info is not None
        assert (info.machine, info.glibc) == (40 if bits == 32 else 62, (2, 31))


def test_non_elf_and_truncated_elf() -> None:
    assert binfloor.elf_info(macho()) is None
    assert binfloor.elf_needed(pe()) == []
    assert binfloor.elf_soname(b"") is None
    data = elf(needed=[LIBC], versions={LIBC: ["GLIBC_2.28"]})
    for size in range(0, len(data), 5):
        binfloor.elf_info(data[:size])
        binfloor.elf_needed(data[:size])


@pytest.mark.parametrize(
    ("bits", "big_endian", "xindex"), [(64, False, False), (32, True, False), (64, False, True)]
)
def test_elf_debug_bytes_counts_the_dwarf_sections_by_name(
    bits: int, big_endian: bool, xindex: bool
) -> None:
    data = named_elf(DEBUG_SECTIONS, bits=bits, big_endian=big_endian, xindex=xindex)
    assert binfloor.elf_debug_bytes(data) == DEBUG_BYTES


def test_elf_debug_bytes_of_files_without_dwarf_and_of_other_files() -> None:
    stripped = named_elf([(".text", 1, 64), (".gnu_debugdata", 1, 30), (".symtab", 2, 48)])
    assert binfloor.elf_debug_bytes(stripped) == 0
    assert binfloor.elf_debug_bytes(elf(needed=[LIBC])) == 0  # no section-name table
    assert binfloor.elf_debug_bytes(elf(needed=[LIBC], sections=False)) == 0
    assert binfloor.elf_debug_bytes(macho()) is None
    assert binfloor.elf_debug_bytes(pe()) is None
    assert binfloor.elf_debug_bytes(b"") is None
    data = named_elf(DEBUG_SECTIONS)
    for size in range(0, len(data), 7):
        binfloor.elf_debug_bytes(data[:size])  # never raises


def test_pe_machine() -> None:
    assert binfloor.pe_machine(pe(0x8664)) == 0x8664
    assert binfloor.pe_machine(pe(0xAA64)) == 0xAA64
    assert binfloor.pe_machine(b"MZ" + bytes(100)) is None  # no PE signature
    assert binfloor.pe_machine(elf()) is None
    assert binfloor.pe_machine(pe()[:0x82]) is None


def _write(root: Path, rel: str, data: bytes) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def _symlink(link: Path, target: Path) -> bool:
    try:
        os.symlink(target, link)
    except (OSError, NotImplementedError):  # Windows without the symlink privilege
        return False
    return True


def test_scan_macos_bundle(tmp_path: Path) -> None:
    root = tmp_path / "TinyH5.app"
    _write(root, "Contents/MacOS/TinyH5", macho("arm64", (12, 0, 0)))
    _write(root, "Contents/Frameworks/libok.dylib", macho("arm64", (11, 0, 0)))
    bad = _write(root, "Contents/Frameworks/numpy/_simd.so", macho("arm64", (14, 0, 0)))
    _write(
        root,
        "Contents/Frameworks/QtCore",
        fat([("arm64", macho("arm64", (12, 0, 0))), ("x86_64", macho("x86_64", (12, 0, 0)))]),
    )
    _write(root, "Contents/Resources/Thing.class", java_class())
    _write(root, "Contents/Resources/notes.txt", b"MZ but not a program")
    _write(root, "Contents/Frameworks/stray.so", elf(needed=[LIBC]))
    linked = _symlink(root / "Contents/Frameworks/link.so", bad)
    report = binfloor.scan(root, "macos-arm64")
    assert report.binaries == 5
    assert report.per_arch == {"arm64": 4, "x86_64": 2}
    assert report.macos_max == (14, 0, 0)
    assert report.glibc_max is None
    assert report.offenders == [
        "Contents/Frameworks/QtCore: x86_64 slice in a macos-arm64 bundle",
        "Contents/Frameworks/numpy/_simd.so: arm64 minos 14.0.0 is above macOS 12.0",
        "Contents/Frameworks/stray.so: ELF binary in a macos-arm64 bundle",
    ]
    if linked:  # the link is neither followed nor counted
        assert not any("link.so" in offender for offender in report.offenders)
    intel = binfloor.scan(root, "macos-x86_64")
    assert any(
        offender.startswith("Contents/MacOS/TinyH5: arm64 slice") for offender in intel.offenders
    )


def test_scan_linux_bundle(tmp_path: Path) -> None:
    root = tmp_path / "TinyH5"
    _write(root, "TinyH5", elf(needed=[LIBC], versions={LIBC: ["GLIBC_2.17"]}))
    _write(
        root,
        "_internal/libok.so.1",
        elf(
            needed=[LIBSTDCXX, LIBC],
            versions={LIBC: ["GLIBC_2.31"], LIBSTDCXX: ["GLIBCXX_3.4.28", "CXXABI_1.3.12"]},
        ),
    )
    _write(root, "_internal/libnew.so", elf(needed=[LIBC], versions={LIBC: ["GLIBC_2.34"]}))
    _write(
        root,
        "_internal/libcxx.so",
        elf(needed=[LIBSTDCXX], versions={LIBSTDCXX: ["GLIBCXX_3.4.29", "CXXABI_1.3.13"]}),
    )
    _write(root, "_internal/librelr.so", elf(needed=[LIBC], versions={LIBC: ["GLIBC_ABI_DT_RELR"]}))
    _write(root, "_internal/libodd.so", elf(needed=[LIBC], versions={LIBC: ["GLIBC_WEIRD"]}))
    _write(root, "_internal/libarm.so", elf(needed=[LIBC], machine=183))
    _write(root, "_internal/tool.exe", pe())
    report = binfloor.scan(root, "linux-x86_64")
    assert report.binaries == 8
    assert report.per_arch == {"arm64": 1, "x86_64": 7}
    assert report.glibc_max == (2, 36)
    assert report.glibcxx_max == (3, 4, 29)
    assert report.cxxabi_max == (1, 3, 13)
    assert report.macos_max is None
    assert report.offenders == [
        "_internal/libarm.so: ELF machine arm64 in a linux-x86_64 bundle",
        (
            "_internal/libcxx.so: needs GLIBCXX_3.4.29 (the floor is GLIBCXX_3.4.28); "
            "needs CXXABI_1.3.13 (the floor is CXXABI_1.3.12)"
        ),
        "_internal/libnew.so: needs GLIBC_2.34 (the floor is GLIBC_2.31)",
        "_internal/libodd.so: unknown version name GLIBC_WEIRD",
        "_internal/librelr.so: needs GLIBC_2.36 (the floor is GLIBC_2.31)",
        "_internal/tool.exe: PE binary in a linux-x86_64 bundle",
    ]


def test_scan_windows_bundle(tmp_path: Path) -> None:
    root = tmp_path / "TinyH5"
    _write(root, "TinyH5.exe", pe(0x8664))
    _write(root, "_internal/python312.dll", pe(0x8664))
    _write(root, "_internal/PySide6/QtCore.pyd", pe(0x8664))
    _write(root, "_internal/arm.dll", pe(0xAA64))
    _write(root, "_internal/readme.txt", b"MZ...")
    report = binfloor.scan(root, "windows-x64")
    assert report.binaries == 4
    assert report.per_arch == {"arm64": 1, "x86_64": 3}
    assert report.offenders == [
        "_internal/arm.dll: PE machine 0xaa64 in a windows-x64 bundle (expected 0x8664)"
    ]


def test_scan_rejects_an_unknown_target_and_a_missing_folder(tmp_path: Path) -> None:
    with pytest.raises(meta.ShipError, match="unknown target"):
        binfloor.scan(tmp_path, "macos-universal")
    with pytest.raises(meta.ShipError, match="not a folder"):
        binfloor.scan(tmp_path / "missing", "linux-x86_64")


@pytest.mark.skipif(
    sys.platform == "win32" or os.geteuid() == 0, reason="needs POSIX permissions, not root"
)
def test_scan_reports_an_unreadable_file(tmp_path: Path) -> None:
    root = tmp_path / "TinyH5"
    locked = _write(root, "_internal/liblocked.so", elf(needed=[LIBC]))
    locked.chmod(0)
    try:
        report = binfloor.scan(root, "linux-x86_64")
    finally:
        locked.chmod(0o644)
    assert report.binaries == 0
    assert len(report.offenders) == 1
    assert report.offenders[0].startswith("_internal/liblocked.so: cannot be read (")


def _wheel_macos_floor(dist_info: Path) -> tuple[int, int] | None:
    tags = [
        line.split(":", 1)[1].strip()
        for line in (dist_info / "WHEEL").read_text().splitlines()
        if line.startswith("Tag:")
    ]
    floors = [
        (int(m.group(1)), int(m.group(2)))
        for tag in tags
        if (m := re.search(r"macosx_(\d+)_(\d+)_", tag))
    ]
    return max(floors) if floors else None


@pytest.mark.skipif(sys.platform != "darwin", reason="scans the macOS repository environment")
def test_real_numpy_and_uv_python_floors() -> None:
    """[FL1]: the plain ``uv sync`` NumPy of the repo ``.venv`` targets macOS 14 (its 19
    extension modules carry ``minos`` 14.0 and are offenders); uv's CPython needs at most 11.0."""
    target = "macos-arm64" if platform.machine() == "arm64" else "macos-x86_64"
    site = Path(sysconfig.get_path("purelib"))
    numpy_dirs = sorted(site.glob("numpy-*.dist-info"))
    if not numpy_dirs:
        pytest.skip(f"NumPy is not installed in {site}")
    wheel_floor = _wheel_macos_floor(numpy_dirs[0])
    report = binfloor.scan(site / "numpy", target)
    assert report.binaries >= 19
    assert report.macos_max is not None
    if wheel_floor is not None:
        assert report.macos_max[:2] <= wheel_floor
    if wheel_floor == (14, 0):
        assert report.macos_max == (14, 0, 0)
        above = [o for o in report.offenders if "minos 14.0.0 is above macOS 12.0" in o]
        assert len(above) >= 19
        if target == "macos-arm64":
            assert len(above) == 19  # NumPy 2.5.4's arm64 wheel [FL1]
    base = Path(sys.base_prefix)
    if "uv" not in base.parts and not (base / "BUILD").is_file():
        pytest.skip(f"{base} is not a uv-managed CPython")
    python = binfloor.scan(base, target)
    assert python.macos_max is not None
    assert python.macos_max <= (11, 0, 0)
