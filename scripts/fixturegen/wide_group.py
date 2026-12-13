"""``wide_group.h5``: one very wide old-style group and one very deep path.

The file is created with ``libver="earliest"`` (superblock 0, version-1 object headers), so
groups are symbol tables with a B-tree and a local heap: the layout most real-world large files
have. ``/wide`` holds ``profile.children`` hard links ``c0000000, c0000001, ...`` to 64 tiny
datasets in ``/_pool`` (``c{i:07d}`` points at ``d{i % 64:02d}``), plus four awkward names
(non-ASCII, spaces, 1000 characters) pointing at ``d00`` to ``d03``. ``/deep/l0/l1/.../leaf``
nests ``profile.depth`` groups and ends in a scalar int32 ``42`` with attribute ``depth``.

Run stand-alone with ``PYTHONPATH=scripts python -m fixturegen.wide_group --out DIR``.
"""

from __future__ import annotations

import time
from typing import Any, Final

import h5py
import numpy as np

from fixturegen.common import FixtureContext, FixtureResult, atomic_output, main_for

NAME: Final = "wide_group"
FILENAME: Final = "wide_group.h5"
WIDE_PATH: Final = "/wide"
POOL_PATH: Final = "/_pool"
DEEP_PATH: Final = "/deep"
POOL_SIZE: Final = 64
NAME_FORMAT: Final = "c{i:07d}"
#: Seven digits keep the names in index order when sorted.
MAX_CHILDREN: Final = 10**7
LONG_NAME: Final = ("long-name-" * 100)[:1000]
#: Extra children of ``/wide``; ``EXTRA_NAMES[k]`` links to ``/_pool/d{k:02d}``.
EXTRA_NAMES: Final = ("ü-c", "日本語", "name with spaces", LONG_NAME)
LEAF_NAME: Final = "leaf"
LEAF_VALUE: Final = 42
#: Metadata-cache maximum of the file being written: HDF5's ceiling (a larger value is
#: rejected). /wide's local heap is one cache entry of 88 * 2**n bytes that doubles as names are
#: added; once it outgrows the maximum it is written out on every insertion. With HDF5's default
#: 32 MiB that happens at link 1,441,792 (about 4 ms per link from then on: a full-profile run
#: had not finished after 1 h 26 min); by the same rule 128 MiB holds it up to link 5,767,168.
METADATA_CACHE_BYTES: Final = 128 * 2**20

_POOL_DTYPES: Final = (
    "<i1",
    "<i2",
    "<i4",
    "<i8",
    "<u1",
    "<u2",
    "<u4",
    "<u8",
    "<f2",
    "<f4",
    "<f8",
    ">i4",
    ">f8",
    "?",
    "S8",
    "vlen-utf8",
)
_POOL_SHAPES: Final[tuple[tuple[int, ...], ...]] = ((), (3,), (2, 3), (2, 2, 2))
# HDF5 message type ids, as bits of ObjInfo.hdr.mesg.present.
_MSG_LINK_INFO: Final = 0x02
_MSG_LINK: Final = 0x06
_MSG_SYMBOL_TABLE: Final = 0x11


def child_name(i: int) -> str:
    """Name of numbered child ``i`` of ``/wide``."""
    return NAME_FORMAT.format(i=i)


def leaf_path(depth: int) -> str:
    """``/deep/l0/l1/.../l{depth - 1}/leaf``."""
    return DEEP_PATH + "".join(f"/l{level}" for level in range(depth)) + f"/{LEAF_NAME}"


def name_order(names: list[str]) -> list[str]:
    """``names`` in the order a symbol-table group stores them (byte order of the UTF-8)."""
    return sorted(names, key=lambda n: n.encode("utf-8"))


def links_to(k: int, children: int) -> int:
    """Hard links in ``/wide`` that point at pool dataset ``k``."""
    numbered = max(0, -(-(children - k) // POOL_SIZE))
    return numbered + (1 if k < len(EXTRA_NAMES) else 0)


def _pool_array(index: int) -> tuple[np.ndarray[Any, Any], Any]:
    """Data and dtype of pool dataset ``index``: 16 dtypes x 4 shapes."""
    kind = _POOL_DTYPES[index % len(_POOL_DTYPES)]
    shape = _POOL_SHAPES[(index // len(_POOL_DTYPES)) % len(_POOL_SHAPES)]
    n = 1
    for s in shape:
        n *= s
    base = np.arange(index, index + n, dtype=np.int64)
    if kind == "vlen-utf8":
        dtype: Any = h5py.string_dtype("utf-8")
        data = np.empty(n, dtype=dtype)
        data[:] = [f"pool {index} item {k} ✓" for k in range(n)]
    elif kind == "S8":
        dtype = np.dtype("S8")
        data = np.array([f"d{index:02d}_{k}".encode("ascii") for k in range(n)], dtype=dtype)
    elif kind == "?":
        dtype = np.dtype("?")
        data = base % 2 == 0
    else:
        dtype = np.dtype(kind)
        data = (base / 4).astype(dtype) if dtype.kind == "f" else (base % 100).astype(dtype)
    return data.reshape(shape), dtype


def _describe_pool_dtype(dtype: Any) -> str:
    if h5py.check_string_dtype(dtype) is not None and np.dtype(dtype).kind == "O":
        return "vlen utf-8"
    return np.dtype(dtype).str if np.dtype(dtype).byteorder == ">" else str(np.dtype(dtype))


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def _addr(loc: Any, name: str | None = None) -> int:
    if name is None:
        return int(h5py.h5o.get_info(loc).addr)
    return int(h5py.h5o.get_info(loc, name.encode("utf-8")).addr)


def _native_name(group: h5py.Group, index: int) -> str:
    found: list[bytes] = []

    def take(name: bytes) -> int:
        found.append(name)
        return 1

    group.id.links.iterate(take, idx_type=h5py.h5.INDEX_NAME, order=h5py.h5.ITER_NATIVE, idx=index)
    return found[0].decode("utf-8")


def _verify(path: Any, children: int, depth: int, first: str, last: str) -> None:
    with open(path, "rb") as fh:
        _check(fh.read(9)[8] == 0, "wide_group.h5 should have superblock version 0")
    total = children + len(EXTRA_NAMES)
    with h5py.File(path, "r") as f:
        wide = f[WIDE_PATH]
        hdr = h5py.h5o.get_info(wide.id).hdr
        present = int(hdr.mesg.present)
        _check(
            int(hdr.version) == 1
            and bool(present & (1 << _MSG_SYMBOL_TABLE))
            and not present & ((1 << _MSG_LINK_INFO) | (1 << _MSG_LINK)),
            f"/wide is not an old-style symbol-table group (header v{hdr.version}, "
            f"messages {present:#x})",
        )
        _check(int(wide.id.get_num_objs()) == total, f"/wide has {len(wide)} children")
        _check(_native_name(wide, 0) == first, "/wide first name")
        _check(_native_name(wide, total - 1) == last, "/wide last name")
        pool = f[POOL_PATH]
        pool_addr = [_addr(pool.id, f"d{k:02d}") for k in range(POOL_SIZE)]
        for k in (0, 1, POOL_SIZE - 1):
            rc = int(h5py.h5o.get_info(pool.id, f"d{k:02d}".encode()).rc)
            _check(rc == 1 + links_to(k, children), f"/_pool/d{k:02d} has {rc} links")
        for i in sorted({0, 1, POOL_SIZE - 1, POOL_SIZE, children // 2, children - 1}):
            if 0 <= i < children:
                _check(
                    _addr(wide.id, child_name(i)) == pool_addr[i % POOL_SIZE],
                    f"/wide/{child_name(i)} does not point at /_pool/d{i % POOL_SIZE:02d}",
                )
        for k, extra in enumerate(EXTRA_NAMES):
            _check(_addr(wide.id, extra) == pool_addr[k], f"/wide/{extra[:40]} target")
        leaf = f[leaf_path(depth)]
        _check(int(leaf[()]) == LEAF_VALUE, "deep leaf value")
        _check(int(leaf.attrs["depth"]) == depth, "deep leaf depth attribute")


def generate(ctx: FixtureContext) -> FixtureResult:
    """wide_group.h5: profile.children hard links in one old-style group + a deep path."""
    children = int(ctx.profile.children)
    depth = int(ctx.profile.depth)
    if not 0 <= children <= MAX_CHILDREN:
        raise ValueError(f"wide_group children must be in [0, {MAX_CHILDREN}], not {children}")
    if depth < 0:
        raise ValueError(f"wide_group depth must be >= 0, not {depth}")
    all_names = list(EXTRA_NAMES)
    if children:
        all_names += [child_name(0), child_name(children - 1)]
    ordered = name_order(all_names)
    first, last = ordered[0], ordered[-1]
    pool_info: list[dict[str, Any]] = []

    final = ctx.path(FILENAME)
    with atomic_output(final) as partial:
        with h5py.File(partial, "w", libver="earliest") as f:
            mdc = f.id.get_mdc_config()
            mdc.max_size = METADATA_CACHE_BYTES
            f.id.set_mdc_config(mdc)
            pool = f.create_group(POOL_PATH.lstrip("/"))
            pool_ids = []
            for k in range(POOL_SIZE):
                data, dtype = _pool_array(k)
                dset = pool.create_dataset(f"d{k:02d}", data=data, dtype=dtype, track_times=False)
                pool_ids.append(dset.id)
                pool_info.append(
                    {
                        "name": f"d{k:02d}",
                        "dtype": _describe_pool_dtype(dtype),
                        "shape": list(data.shape),
                    }
                )
            wide = f.create_group(WIDE_PATH.lstrip("/"))
            wid = wide.id
            # HDF5 rewrites a symbol-table group in the new link format as soon as a link
            # flagged UTF-8 is inserted (measured with HDF5 2.0), so every name is flagged
            # ASCII and non-ASCII names are stored as their UTF-8 bytes, as old files do.
            lcpl = h5py.h5p.create(h5py.h5p.LINK_CREATE)
            lcpl.set_char_encoding(h5py.h5t.CSET_ASCII)
            link = h5py.h5o.link
            started = last_log = time.perf_counter()
            for i in range(children):
                link(pool_ids[i % POOL_SIZE], wid, b"c%07d" % i, lcpl)
                if i % 65_536 == 65_535:
                    now = time.perf_counter()
                    if now - last_log >= 5.0:
                        ctx.log(f"/wide: {i + 1:,}/{children:,} links")
                        last_log = now
            for k, extra in enumerate(EXTRA_NAMES):
                link(pool_ids[k], wid, extra.encode("utf-8"), lcpl)
            elapsed = time.perf_counter() - started
            ctx.log(f"/wide: {children + len(EXTRA_NAMES):,} links in {elapsed:.1f} s")
            group = f.create_group(DEEP_PATH.lstrip("/"))
            for level in range(depth):
                group = group.create_group(f"l{level}")
            leaf = group.create_dataset(
                LEAF_NAME, data=np.int32(LEAF_VALUE), dtype="<i4", track_times=False
            )
            leaf.attrs["depth"] = depth
            ctx.log(f"{DEEP_PATH}: {depth} nested groups")
        _verify(partial, children, depth, first, last)

    info: dict[str, Any] = {
        "group": WIDE_PATH,
        "children": children + len(EXTRA_NAMES),
        "numbered_children": children,
        "name_format": NAME_FORMAT,
        "extra_names": list(EXTRA_NAMES),
        "first_name": first,
        "last_name": last,
        "targets": "c{i:07d} -> /_pool/d{i % 64:02d}; extra_names[k] -> /_pool/d{k:02d}",
        "pool": POOL_PATH,
        "pool_size": POOL_SIZE,
        "pool_datasets": pool_info,
        "storage": "symbol_table",
        "libver": "earliest",
        "deep": DEEP_PATH,
        "depth": depth,
        "leaf": leaf_path(depth),
        "leaf_value": LEAF_VALUE,
        "leaf_attrs": {"depth": depth},
    }
    return FixtureResult(NAME, files=[FILENAME], info=info)


if __name__ == "__main__":
    raise SystemExit(main_for(generate))
