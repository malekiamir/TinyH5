"""Independent oracles for the whole-file link walk (``tinyh5.core.linkwalk``, Milestone 5b
contract 8.1.2) and the search scan built on it.

Written for clarity, not speed, with h5py only (never ``tinyh5.core.linkwalk``):

* :func:`oracle_walk` applies the walk's documented rule as a plain depth-first recursion over an
  explicit stack, without steps, frames of names, pending caps, restarts or memory caps: a
  group's links are listed in native order (the tree's index rule), each is classified (a group
  whose address is an ancestor's is a ``"ancestor"`` cycle; one recorded earlier is a
  ``"repeat"``; a group with ``nlink > 1`` is recorded when first met), then the group's new
  subgroups are walked in order. Groups deeper than ``max_depth`` and objects that cannot be read
  count as errors. With ``attrs`` it also lists the attributes of every object reached through a
  hard link (once per object; the root's first), by index in name order, with the values of
  scalar or one-element fixed-length strings of at most 4,096 bytes.
* :func:`visit_triples` is order-independent and uses other HDF5 calls: ``H5Ovisit`` (each
  object once) finds every group reachable through hard links, ``H5Lget_info`` (h5py's
  ``getlink``) and ``H5Oget_info`` give the kind of each of their links. Each link of each
  reachable group is one ``(group address, name, kind)`` triple.
* :func:`parent_address` resolves the group a walk event's path lives in.
* :func:`random_tree` writes a random file (groups, datasets, named datatypes, hard links that
  make DAGs and cycles, soft and external links, attributes) for property tests.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import h5py
import numpy as np
from h5py import h5, h5a, h5g, h5l, h5o, h5p, h5t

#: nodeinfo.ENTRY_* values (core cannot be imported here: an oracle must not share code).
UNKNOWN, GROUP, DATASET, DATATYPE, SOFT, EXTERNAL, USER = 0, 1, 2, 3, 4, 5, 7
ATTRS_PER_OBJECT = 1_000
ATTR_VALUE_MAX = 4_096
_OBJ_KIND = {int(h5g.GROUP): GROUP, int(h5g.DATASET): DATASET, int(h5g.TYPE): DATATYPE}


@dataclass(frozen=True)
class OracleLink:
    path: str
    name: str
    kind: int
    cycle: str | None
    parent: int  #: address of the group holding the link


@dataclass
class OracleWalk:
    links: list[OracleLink] = field(default_factory=list)
    groups: int = 0  #: groups walked, the root included
    errors: int = 0
    #: (object path, attribute name, fixed-length text or None), in walk order per object
    attrs: list[tuple[str, str, str | None]] = field(default_factory=list)

    def pairs(self) -> list[tuple[str, int, str | None]]:
        return sorted((link.path, link.kind, link.cycle) for link in self.links)


def _info(loc: Any, raw: bytes) -> tuple[int, int, int]:
    st = h5g.get_objinfo(loc, raw, follow_link=False)
    return int(st.type), int(st.objno[0]) | (int(st.objno[1]) << 32), int(st.nlink)


def _join(base: str, name: str) -> str:
    return ("" if base == "/" else base) + "/" + name


def _index_of(gid: Any) -> int:
    plist = gid.get_create_plist()
    try:
        flags = int(plist.get_link_creation_order())
    finally:
        plist.close()
    both = int(h5p.CRT_ORDER_TRACKED) | int(h5p.CRT_ORDER_INDEXED)
    return int(h5.INDEX_CRT_ORDER) if flags & both == both else int(h5.INDEX_NAME)


def _fixed_text(aid: Any) -> str | None:
    tid = aid.get_type()
    try:
        if tid.get_class() != h5t.STRING or tid.is_variable_str():
            return None
        size = tid.get_size()
        shape = aid.shape
        if size > ATTR_VALUE_MAX or shape is None or int(np.prod(shape)) != 1:
            return None
        buf = np.zeros(shape, dtype=f"S{size}")
        aid.read(buf, mtype=tid)
        pad = tid.get_strpad()
    finally:
        tid.close()
    raw = bytes(buf.reshape(-1)[0].tobytes())
    if pad == h5t.STR_NULLTERM:
        raw = raw.split(b"\x00", 1)[0]
    elif pad == h5t.STR_SPACEPAD:
        raw = raw.rstrip(b" ")
    else:
        raw = raw.rstrip(b"\x00")
    return raw.decode("utf-8", "surrogateescape")


def object_attrs(obj: Any, *, values: bool) -> list[tuple[str, str | None]]:
    """The first 1,000 attributes of ``obj`` in name order, opened by index (not iterated)."""
    out: list[tuple[str, str | None]] = []
    count = min(int(h5a.get_num_attrs(obj)), ATTRS_PER_OBJECT)
    for i in range(count):
        aid = h5a.open(obj, index=i, index_type=h5.INDEX_NAME, order=h5.ITER_INC)
        try:
            name = bytes(aid.name).decode("utf-8", "surrogateescape")
            text = None
            if values:
                try:
                    text = _fixed_text(aid)
                except Exception:
                    text = None
            out.append((name, text))
        finally:
            aid.close()
    return out


@dataclass
class _Entry:
    path: str
    gid: Any
    address: int
    children: list[tuple[str, bytes, int]]
    next: int = 0


def oracle_walk(
    file_path: str | Path, *, max_depth: int = 4_096, attrs: str = "none"
) -> OracleWalk:
    """The walk's rule as a plain recursion (see the module docstring)."""
    result = OracleWalk()
    visited: set[int] = set()
    ancestors: set[int] = set()
    values = attrs == "values"
    with h5py.File(file_path, "r") as f:
        root = h5g.open(f.id, b"/")
        _, root_addr, _ = _info(root, b".")
        ancestors.add(root_addr)
        result.groups = 1
        if attrs != "none":
            result.attrs += [("/", n, t) for n, t in object_attrs(root, values=values)]
        stack = [
            _Entry(
                "/",
                root,
                root_addr,
                _links(root, "/", root_addr, ancestors, visited, result, attrs),
            )
        ]
        while stack:
            top = stack[-1]
            if top.next < len(top.children):
                child_path, raw, address = top.children[top.next]
                top.next += 1
                if len(stack) >= max_depth:
                    result.errors += 1
                    continue
                try:
                    gid = h5g.open(top.gid, raw)
                except Exception:
                    result.errors += 1
                    continue
                ancestors.add(address)
                result.groups += 1
                children = _links(gid, child_path, address, ancestors, visited, result, attrs)
                stack.append(_Entry(child_path, gid, address, children))
            else:
                stack.pop()
                top.gid.close()
                ancestors.discard(top.address)
    return result


def _links(  # noqa: PLR0917 (the oracle's recursion state, spelled out)
    gid: Any,
    group_path: str,
    group_addr: int,
    ancestors: set[int],
    visited: set[int],
    result: OracleWalk,
    attrs: str,
) -> list[tuple[str, bytes, int]]:
    """Classify the links of one group (in native order); return its new subgroups."""
    listed: list[tuple[bytes, int]] = []

    def collect(name: bytes, info: Any) -> None:
        listed.append((bytes(name), int(info.type)))

    try:
        gid.links.iterate(collect, idx_type=_index_of(gid), order=h5.ITER_NATIVE, info=True)
    except Exception:
        result.errors += 1
    subgroups: list[tuple[str, bytes, int]] = []
    for raw, ltype in listed:
        name = raw.decode("utf-8", "surrogateescape")
        path = _join(group_path, name)
        cycle = None
        search = False
        if ltype == h5l.TYPE_HARD:
            try:
                otype, address, nlink = _info(gid, raw)
            except Exception:
                result.errors += 1
                result.links.append(OracleLink(path, name, UNKNOWN, None, group_addr))
                continue
            kind = _OBJ_KIND.get(otype, UNKNOWN)
            if kind == GROUP:
                if address in ancestors:
                    cycle = "ancestor"
                elif address in visited:
                    cycle = "repeat"
                else:
                    if nlink > 1:
                        visited.add(address)
                    subgroups.append((path, raw, address))
                    search = True
            elif kind != UNKNOWN and attrs != "none":
                if nlink <= 1:
                    search = True
                elif address not in visited:
                    visited.add(address)
                    search = True
        elif ltype == h5l.TYPE_SOFT:
            kind = SOFT
        elif ltype == h5l.TYPE_EXTERNAL:
            kind = EXTERNAL
        else:
            kind = USER
        result.links.append(OracleLink(path, name, kind, cycle, group_addr))
        if search and attrs != "none":
            try:
                obj = h5o.open(gid, raw)
            except Exception:
                result.errors += 1
                continue
            try:
                found = object_attrs(obj, values=attrs == "values")
            except Exception:
                result.errors += 1
                found = []
            finally:
                obj.close()
            result.attrs += [(path, n, t) for n, t in found]
    return subgroups


def visit_triples(file_path: str | Path) -> tuple[set[tuple[int, str, int]], int, set[int]]:
    """``(triples, link count, group addresses)`` from ``H5Ovisit`` (each object once, objects
    not opened) and per-link lookups through ``H5Lget_info`` (h5py's ``getlink``) and
    ``H5Oget_info`` (an object whose header cannot be read is :data:`UNKNOWN`)."""
    triples: set[tuple[int, str, int]] = set()
    count = 0
    with h5py.File(file_path, "r") as f:
        groups: dict[int, str] = {_info(f.id, b"/")[1]: "/"}

        def visit(name: bytes, info: Any) -> None:
            if info.type == h5o.TYPE_GROUP:
                groups.setdefault(
                    int(info.addr), "/" + bytes(name).decode("utf-8", "surrogateescape")
                )

        h5o.visit(f.id, visit, info=True)
        for address, gpath in groups.items():
            grp = f[gpath.encode("utf-8", "surrogateescape")]
            for raw in _names(grp.id):
                link = grp.get(raw, getlink=True)
                if isinstance(link, h5py.SoftLink):
                    kind = SOFT
                elif isinstance(link, h5py.ExternalLink):
                    kind = EXTERNAL
                elif isinstance(link, h5py.HardLink):
                    try:
                        otype = int(h5o.get_info(grp.id, raw).type)
                    except Exception:
                        kind = UNKNOWN
                    else:
                        kind = {
                            int(h5o.TYPE_GROUP): GROUP,
                            int(h5o.TYPE_DATASET): DATASET,
                            int(h5o.TYPE_NAMED_DATATYPE): DATATYPE,
                        }.get(otype, UNKNOWN)
                else:
                    kind = USER
                triples.add((address, raw.decode("utf-8", "surrogateescape"), kind))
                count += 1
    return triples, count, set(groups)


def _names(gid: Any) -> list[bytes]:
    names: list[bytes] = []

    def collect(name: bytes, _info: Any) -> None:
        names.append(bytes(name))

    gid.links.iterate(collect, info=True)
    return names


def object_address(f: h5py.File, path: str) -> int:
    """Address of the object the hard links of ``path`` reach."""
    return _info(f.id, path.encode("utf-8", "surrogateescape"))[1]


def parent_address(f: h5py.File, path: str) -> int:
    """Address of the group holding the link at ``path`` (resolved through hard links)."""
    parent = path.rsplit("/", 1)[0] or "/"
    return _info(f.id, parent.encode("utf-8", "surrogateescape"))[1]


# ---------------------------------------------------------------------------------------------
# random trees
# ---------------------------------------------------------------------------------------------
def random_tree(path: Path, rng: random.Random, *, max_links: int, attrs: bool = False) -> int:
    """Write a random file of at most ``max_links`` links; returns the number written.

    Groups (old-style, compact or dense, by a random ``libver`` and creation-order tracking),
    empty datasets, named datatypes, hard links to existing objects (DAGs, links to ancestors
    and to the group itself), soft links (to existing and missing paths, loops) and external
    links (to a missing file and to the file itself); with ``attrs`` random attributes
    (fixed-length strings short and over 4,096 bytes, null- and space-padded, variable-length
    strings, numbers)."""
    libver = rng.choice(["earliest", "latest"])
    track = rng.random() < 0.3
    budget = max(1, max_links)
    written = 0
    with h5py.File(path, "w", libver=libver, track_order=track) as f:
        groups: list[h5py.Group] = [f]
        objects: list[Any] = [f]
        serial = 0

        def fresh() -> str:
            nonlocal serial
            serial += 1
            pick = rng.random()
            if pick < 0.1:
                return f"n{serial}_é{'x' * rng.randrange(0, 40)}"
            if pick < 0.15:
                return f"N{serial} Space"
            return f"n{serial:05d}"

        while written < budget:
            parent = rng.choice(groups)
            if len(parent) > 5_000:
                continue
            r = rng.random()
            name = fresh()
            if r < 0.30:
                g = parent.create_group(name, track_order=rng.random() < 0.3)
                groups.append(g)
                objects.append(g)
            elif r < 0.55:
                d = parent.create_dataset(name, shape=(0,), dtype="i1")
                objects.append(d)
            elif r < 0.60:
                parent[name] = np.dtype("i4")
                objects.append(parent[name])
            elif r < 0.75:
                target = rng.choice(objects)
                parent[name] = target  # a hard link: DAGs, cycles, self links
            elif r < 0.85:
                target = rng.choice(
                    [*(o.name for o in objects), "/missing", f"{parent.name}/{name}"]
                )
                parent[name] = h5py.SoftLink(target)
            else:
                parent[name] = h5py.ExternalLink(rng.choice(["missing_file.h5", path.name]), "/")
            written += 1
        if attrs:
            for obj in rng.sample(objects, min(len(objects), 1 + len(objects) // 3)):
                for k in range(rng.randrange(0, 6)):
                    _random_attr(obj, f"a{k}_{rng.randrange(1000)}", rng)
    return written


def _random_attr(obj: Any, name: str, rng: random.Random) -> None:
    pick = rng.random()
    if pick < 0.3:
        text = f"text {rng.randrange(10_000)} é".encode()
        obj.attrs.create(name, np.bytes_(text), dtype=h5py.string_dtype("utf-8", len(text) + 2))
    elif pick < 0.4:
        tid = h5t.C_S1.copy()
        tid.set_size(12)
        tid.set_strpad(h5t.STR_SPACEPAD)
        aid = h5a.create(obj.id, name.encode(), tid, h5py.h5s.create(h5py.h5s.SCALAR))
        aid.write(np.array(b"pad me", dtype="S12"), mtype=tid)
        aid.close()
    elif pick < 0.5:
        obj.attrs.create(name, np.bytes_(b"x" * 5_000))  # over ATTR_VALUE_MAX: never read
    elif pick < 0.7:
        obj.attrs[name] = "a variable-length value"
    else:
        obj.attrs[name] = rng.randrange(100)
