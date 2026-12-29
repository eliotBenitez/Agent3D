"""Native editable polygon mesh kernel (BMesh equivalent) for Agent3D.

Supports direct access to vertices, edges, faces, and face corners (loops) with
half-edge/radial connectivity, true quad and n-gon preservation (triangulated only
on export), stable element UIDs with lineage tracking, vertex groups, arbitrary
domain attributes, crease/sharp/seam flags, and full polygonal modeling operations.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Iterable, Iterator

import numpy as np


def _vec3(v: Any) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64)
    if arr.shape != (3,):
        raise ValueError(f"Expected 3D vector, got shape {arr.shape}")
    return arr.copy()


def _normalize(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        return np.array([0.0, 0.0, 1.0], dtype=np.float64)
    return v / n


def _rodrigues(point: np.ndarray, center: np.ndarray, axis: np.ndarray, angle_rad: float) -> np.ndarray:
    k = _normalize(axis)
    p = point - center
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    return center + p * c + np.cross(k, p) * s + k * (float(np.dot(k, p)) * (1.0 - c))


def _poly_normal(coords: list[np.ndarray]) -> np.ndarray:
    """Newell's method normal for arbitrary quad or n-gon."""
    n = np.zeros(3, dtype=np.float64)
    m = len(coords)
    for i in range(m):
        p0 = coords[i]
        p1 = coords[(i + 1) % m]
        n[0] += (p0[1] - p1[1]) * (p0[2] + p1[2])
        n[1] += (p0[2] - p1[2]) * (p0[0] + p1[0])
        n[2] += (p0[0] - p1[0]) * (p0[1] + p1[1])
    return _normalize(n)


def _poly_area(coords: list[np.ndarray]) -> float:
    if len(coords) < 3:
        return 0.0
    n = _poly_normal(coords)
    acc = np.zeros(3, dtype=np.float64)
    p0 = coords[0]
    for i in range(1, len(coords) - 1):
        acc += np.cross(coords[i] - p0, coords[i + 1] - p0)
    return 0.5 * abs(float(np.dot(acc, n)))


def _ear_clip_triangulate(coords: list[np.ndarray]) -> list[tuple[int, int, int]]:
    """Ear-clipping triangulation of a 3D planar/nearly-planar polygon (convex or concave)."""
    n = len(coords)
    if n < 3:
        return []
    if n == 3:
        return [(0, 1, 2)]
    normal = _poly_normal(coords)
    # Build local 2D orthonormal basis
    ref = np.array([1.0, 0.0, 0.0]) if abs(normal[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = _normalize(np.cross(normal, ref))
    v = np.cross(normal, u)
    pts2d = [(float(np.dot(c, u)), float(np.dot(c, v))) for c in coords]

    # Ensure CCW in 2D
    signed_area = 0.0
    for i in range(n):
        x0, y0 = pts2d[i]
        x1, y1 = pts2d[(i + 1) % n]
        signed_area += x0 * y1 - x1 * y0
    indices = list(range(n))
    flip = signed_area < 0.0

    def _cross2(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]) -> float:
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    def _pt_in_tri(p: tuple[float, float], a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]) -> bool:
        c1 = _cross2(a, b, p)
        c2 = _cross2(b, c, p)
        c3 = _cross2(c, a, p)
        if flip:
            return c1 <= 1e-10 and c2 <= 1e-10 and c3 <= 1e-10
        return c1 >= -1e-10 and c2 >= -1e-10 and c3 >= -1e-10

    tris: list[tuple[int, int, int]] = []
    guard = 0
    while len(indices) > 3 and guard < n * n + 8:
        guard += 1
        ear_found = False
        m = len(indices)
        for i in range(m):
            i_prev = indices[(i - 1) % m]
            i_curr = indices[i]
            i_next = indices[(i + 1) % m]
            a, b, c = pts2d[i_prev], pts2d[i_curr], pts2d[i_next]
            cr = _cross2(a, b, c)
            if (cr >= -1e-12) if flip else (cr <= 1e-12):
                continue
            inside = False
            for j in indices:
                if j in (i_prev, i_curr, i_next):
                    continue
                if _pt_in_tri(pts2d[j], a, b, c):
                    inside = True
                    break
            if not inside:
                tris.append((i_prev, i_curr, i_next))
                indices.pop(i)
                ear_found = True
                break
        if not ear_found:
            # Degenerate fallback: fan remaining
            for i in range(1, len(indices) - 1):
                tris.append((indices[0], indices[i], indices[i + 1]))
            return tris
    if len(indices) == 3:
        tris.append((indices[0], indices[1], indices[2]))
    return tris


@dataclass(eq=False)
class BMVert:
    uid: int
    co: np.ndarray
    select: bool = False
    normal: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 1.0], dtype=np.float64))
    link_edges: list["BMEdge"] = field(default_factory=list, repr=False)
    link_loops: list["BMLoop"] = field(default_factory=list, repr=False)
    alive: bool = True

    @property
    def link_faces(self) -> list["BMFace"]:
        seen: dict[int, BMFace] = {}
        for lp in self.link_loops:
            if lp.face.alive:
                seen[lp.face.uid] = lp.face
        return list(seen.values())

    @property
    def valence(self) -> int:
        return sum(1 for e in self.link_edges if e.alive)


@dataclass(eq=False)
class BMEdge:
    uid: int
    v1: BMVert
    v2: BMVert
    select: bool = False
    crease: float = 0.0
    sharp: bool = False
    seam: bool = False
    link_loops: list["BMLoop"] = field(default_factory=list, repr=False)
    alive: bool = True

    @property
    def verts(self) -> tuple[BMVert, BMVert]:
        return (self.v1, self.v2)

    @property
    def link_faces(self) -> list["BMFace"]:
        seen: dict[int, BMFace] = {}
        for lp in self.link_loops:
            if lp.face.alive:
                seen[lp.face.uid] = lp.face
        return list(seen.values())

    @property
    def length(self) -> float:
        return float(np.linalg.norm(self.v2.co - self.v1.co))

    @property
    def center(self) -> np.ndarray:
        return 0.5 * (self.v1.co + self.v2.co)

    @property
    def is_boundary(self) -> bool:
        return len(self.link_faces) == 1

    def other_vert(self, v: BMVert) -> BMVert:
        if v is self.v1:
            return self.v2
        if v is self.v2:
            return self.v1
        raise ValueError("Vertex not part of edge")


@dataclass(eq=False)
class BMLoop:
    """Half-edge / face-corner element with face-cycle and radial-cycle links."""

    uid: int
    vert: BMVert
    edge: BMEdge
    face: "BMFace"
    next: "BMLoop | None" = field(default=None, repr=False)
    prev: "BMLoop | None" = field(default=None, repr=False)
    radial_next: "BMLoop | None" = field(default=None, repr=False)
    radial_prev: "BMLoop | None" = field(default=None, repr=False)
    uv: tuple[float, float] = (0.0, 0.0)
    custom_normal: np.ndarray | None = None
    alive: bool = True


@dataclass(eq=False)
class BMFace:
    uid: int
    loops: list[BMLoop] = field(default_factory=list, repr=False)
    material_name: str | None = None
    select: bool = False
    smooth: bool = False
    custom_normal: np.ndarray | None = None
    alive: bool = True

    @property
    def verts(self) -> list[BMVert]:
        return [lp.vert for lp in self.loops]

    @property
    def edges(self) -> list[BMEdge]:
        return [lp.edge for lp in self.loops]

    @property
    def normal(self) -> np.ndarray:
        if self.custom_normal is not None:
            return _normalize(self.custom_normal)
        return _poly_normal([v.co for v in self.verts])

    @property
    def center(self) -> np.ndarray:
        if not self.loops:
            return np.zeros(3, dtype=np.float64)
        return np.mean([lp.vert.co for lp in self.loops], axis=0)

    @property
    def area(self) -> float:
        return _poly_area([v.co for v in self.verts])

    @property
    def is_quad(self) -> bool:
        return len(self.loops) == 4

    @property
    def is_ngon(self) -> bool:
        return len(self.loops) > 4

    def flip(self) -> None:
        verts = list(reversed(self.verts))
        uvs = list(reversed([lp.uv for lp in self.loops]))
        # Rebuild loop order in place
        n = len(self.loops)
        for i, lp in enumerate(self.loops):
            lp.vert = verts[i]
            lp.uv = uvs[i]
        for i, lp in enumerate(self.loops):
            lp.next = self.loops[(i + 1) % n]
            lp.prev = self.loops[(i - 1) % n]
        if self.custom_normal is not None:
            self.custom_normal = -self.custom_normal


# ---------------------------------------------------------------------------
# Fluent Element Selections
# ---------------------------------------------------------------------------


class _BaseSelection:
    def __init__(self, mesh: "BMesh", items: list[Any]):
        self.mesh = mesh
        self._items = [x for x in items if getattr(x, "alive", True)]

    def __len__(self) -> int:
        return len(self._items)

    def __iter__(self) -> Iterator[Any]:
        return iter(self._items)

    def __getitem__(self, idx: int) -> Any:
        return self._items[idx]

    def __bool__(self) -> bool:
        return bool(self._items)

    @property
    def uids(self) -> list[int]:
        return [x.uid for x in self._items]


class VertSelection(_BaseSelection):
    def translate(self, delta: Iterable[float]) -> "VertSelection":
        d = _vec3(delta)
        for v in self._items:
            v.co = v.co + d
        return self

    def proportional_move(
        self,
        delta: Iterable[float],
        radius: float,
        falloff: str = "smooth",
    ) -> "VertSelection":
        self.mesh.proportional_move(self._items, delta, radius=radius, falloff=falloff)
        return self

    def dissolve(self) -> dict[str, Any]:
        return self.mesh.dissolve_verts(self._items)


class EdgeSelection(_BaseSelection):
    def mark_seam(self, value: bool = True) -> "EdgeSelection":
        for e in self._items:
            e.seam = bool(value)
        return self

    def mark_sharp(self, value: bool = True) -> "EdgeSelection":
        for e in self._items:
            e.sharp = bool(value)
        return self

    def set_crease(self, value: float) -> "EdgeSelection":
        c = max(0.0, min(1.0, float(value)))
        for e in self._items:
            e.crease = c
        return self

    def bevel(self, width: float = 0.02, segments: int = 1) -> "FaceSelection":
        return self.mesh.bevel_edges(self._items, width=width, segments=segments)

    def slide(self, factor: float = 0.25) -> "EdgeSelection":
        self.mesh.edge_slide(self._items, factor=factor)
        return self

    def dissolve(self) -> dict[str, Any]:
        return self.mesh.dissolve_edges(self._items)


class FaceSelection(_BaseSelection):
    def material(self, mat_name: str) -> "FaceSelection":
        for f in self._items:
            f.material_name = str(mat_name)
        return self

    def flip_normals(self) -> "FaceSelection":
        for f in self._items:
            f.flip()
        return self

    def inset(self, thickness: float, depth: float = 0.0, individual: bool = False) -> "FaceSelection":
        return self.mesh.inset_faces(self._items, thickness=thickness, depth=depth, individual=individual)

    def extrude(self, offset: float = 0.1, individual: bool = False) -> "FaceSelection":
        if individual:
            res = self.mesh.extrude_individual_faces(self._items, offset=offset)
        else:
            res = self.mesh.extrude_along_normals(self._items, offset=offset)
        self._items = list(res._items)
        return res

    def extrude_along_normals(self, offset: float = 0.1) -> "FaceSelection":
        res = self.mesh.extrude_along_normals(self._items, offset=offset)
        self._items = list(res._items)
        return res

    def extrude_individual(self, offset: float = 0.1) -> "FaceSelection":
        res = self.mesh.extrude_individual_faces(self._items, offset=offset)
        self._items = list(res._items)
        return res

    def poke(self, offset: float = 0.0) -> "FaceSelection":
        return self.mesh.poke_faces(self._items, offset=offset)

    def split(self) -> "FaceSelection":
        return self.mesh.split_faces(self._items)

    def separate(self) -> "BMesh":
        return self.mesh.separate_faces(self._items)

    def dissolve(self) -> dict[str, Any]:
        return self.mesh.dissolve_faces(self._items)


# ---------------------------------------------------------------------------
# Collection Accessors on BMesh
# ---------------------------------------------------------------------------


class _VertTable:
    def __init__(self, mesh: "BMesh"):
        self._mesh = mesh

    def __len__(self) -> int:
        return len(self._mesh._verts)

    def __iter__(self) -> Iterator[BMVert]:
        return iter(self._mesh._verts)

    def __getitem__(self, idx: int) -> BMVert:
        return self._mesh._verts[idx]

    def new(self, co: Iterable[float]) -> BMVert:
        return self._mesh.add_vert(co)

    def select(self, *, bounds: tuple[Iterable[float], Iterable[float]] | None = None, height: tuple[float, float] | None = None, predicate=None) -> VertSelection:
        out: list[BMVert] = []
        for v in self._mesh._verts:
            if not v.alive:
                continue
            if height is not None and not (height[0] - 1e-9 <= v.co[2] <= height[1] + 1e-9):
                continue
            if bounds is not None:
                lo, hi = _vec3(bounds[0]), _vec3(bounds[1])
                if np.any(v.co < lo - 1e-9) or np.any(v.co > hi + 1e-9):
                    continue
            if predicate is not None and not predicate(v):
                continue
            v.select = True
            out.append(v)
        return VertSelection(self._mesh, out)


class _EdgeTable:
    def __init__(self, mesh: "BMesh"):
        self._mesh = mesh

    def __len__(self) -> int:
        return len(self._mesh._edges)

    def __iter__(self) -> Iterator[BMEdge]:
        return iter(self._mesh._edges)

    def __getitem__(self, idx: int) -> BMEdge:
        return self._mesh._edges[idx]

    def new(self, v1: BMVert, v2: BMVert) -> BMEdge:
        return self._mesh.add_edge(v1, v2)

    def select(self, *, boundary_only: bool = False, sharp_only: bool = False, seam_only: bool = False, min_length: float | None = None, max_length: float | None = None, predicate=None) -> EdgeSelection:
        out: list[BMEdge] = []
        for e in self._mesh._edges:
            if not e.alive:
                continue
            if boundary_only and not e.is_boundary:
                continue
            if sharp_only and not e.sharp:
                continue
            if seam_only and not e.seam:
                continue
            if min_length is not None and e.length < min_length:
                continue
            if max_length is not None and e.length > max_length:
                continue
            if predicate is not None and not predicate(e):
                continue
            e.select = True
            out.append(e)
        return EdgeSelection(self._mesh, out)

    def boundary(self, faces: FaceSelection | Iterable[BMFace]) -> EdgeSelection:
        fset = {f.uid for f in faces}
        out: list[BMEdge] = []
        seen: set[int] = set()
        for f in faces:
            for e in f.edges:
                if e.uid in seen:
                    continue
                linked = [lf for lf in e.link_faces if lf.uid in fset]
                if len(linked) == 1:
                    seen.add(e.uid)
                    out.append(e)
        return EdgeSelection(self._mesh, out)

    def loop(self, start_edge: BMEdge) -> EdgeSelection:
        return EdgeSelection(self._mesh, self._mesh.edge_loop(start_edge))

    def ring(self, start_edge: BMEdge) -> EdgeSelection:
        return EdgeSelection(self._mesh, self._mesh.edge_ring(start_edge))


class _FaceTable:
    def __init__(self, mesh: "BMesh"):
        self._mesh = mesh

    def __len__(self) -> int:
        return len(self._mesh._faces)

    def __iter__(self) -> Iterator[BMFace]:
        return iter(self._mesh._faces)

    def __getitem__(self, idx: int) -> BMFace:
        return self._mesh._faces[idx]

    def new(self, verts: Iterable[BMVert], *, material_name: str | None = None) -> BMFace:
        return self._mesh.add_face(verts, material_name=material_name)

    def select(
        self,
        *,
        normal: Iterable[float] | None = None,
        orientation: str | None = None,
        angle_deg: float = 20.0,
        height: tuple[float, float] | None = None,
        area_gt: float | None = None,
        area_lt: float | None = None,
        material: str | None = None,
        quads_only: bool = False,
        ngons_only: bool = False,
        predicate=None,
    ) -> FaceSelection:
        orient_map = {
            "up": [0, 0, 1],
            "top": [0, 0, 1],
            "down": [0, 0, -1],
            "bottom": [0, 0, -1],
            "front": [0, -1, 0],
            "back": [0, 1, 0],
            "left": [-1, 0, 0],
            "right": [1, 0, 0],
        }
        target_n = None
        if normal is not None:
            target_n = _normalize(_vec3(normal))
        elif orientation is not None:
            key = orientation.lower()
            if key not in orient_map:
                raise ValueError(f"Unknown orientation: {orientation!r}")
            target_n = np.array(orient_map[key], dtype=np.float64)
        cos_thresh = math.cos(math.radians(float(angle_deg)))

        out: list[BMFace] = []
        for f in self._mesh._faces:
            if not f.alive:
                continue
            if target_n is not None and float(np.dot(f.normal, target_n)) < cos_thresh - 1e-9:
                continue
            if height is not None:
                cz = float(f.center[2])
                if not (height[0] - 1e-9 <= cz <= height[1] + 1e-9):
                    continue
            if area_gt is not None and f.area <= area_gt:
                continue
            if area_lt is not None and f.area >= area_lt:
                continue
            if material is not None and f.material_name != material:
                continue
            if quads_only and not f.is_quad:
                continue
            if ngons_only and not f.is_ngon:
                continue
            if predicate is not None and not predicate(f):
                continue
            f.select = True
            out.append(f)
        return FaceSelection(self._mesh, out)


# ---------------------------------------------------------------------------
# Vertex Groups & Custom Attributes
# ---------------------------------------------------------------------------


class VertexGroupStore:
    """Named vertex groups with per-vertex weights in [0, 1]."""

    def __init__(self) -> None:
        self._groups: dict[str, dict[int, float]] = {}

    def create(self, name: str) -> None:
        self._groups.setdefault(name, {})

    def set_weight(self, name: str, vert: BMVert | int, weight: float) -> None:
        uid = vert.uid if isinstance(vert, BMVert) else int(vert)
        self._groups.setdefault(name, {})[uid] = max(0.0, min(1.0, float(weight)))

    def get_weight(self, name: str, vert: BMVert | int, default: float = 0.0) -> float:
        uid = vert.uid if isinstance(vert, BMVert) else int(vert)
        return self._groups.get(name, {}).get(uid, default)

    def members(self, name: str, min_weight: float = 0.0) -> dict[int, float]:
        return {uid: w for uid, w in self._groups.get(name, {}).items() if w > min_weight}

    def names(self) -> list[str]:
        return sorted(self._groups.keys())

    def to_dict(self) -> dict[str, dict[str, float]]:
        return {k: {str(uid): w for uid, w in v.items()} for k, v in self._groups.items()}

    def load_dict(self, data: dict[str, dict[str, float]]) -> None:
        self._groups = {k: {int(uid): float(w) for uid, w in v.items()} for k, v in data.items()}


class AttributeStore:
    """Arbitrary geometry attributes across point, edge, face, and corner domains."""

    DOMAINS = ("point", "edge", "face", "corner")

    def __init__(self) -> None:
        self._attrs: dict[tuple[str, str], dict[str, Any]] = {}

    def create(self, name: str, domain: str = "point", data_type: str = "float", default: Any = 0.0) -> None:
        if domain not in self.DOMAINS:
            raise ValueError(f"Unknown attribute domain {domain!r}; expected one of {self.DOMAINS}")
        self._attrs[(domain, name)] = {"type": data_type, "default": default, "values": {}}

    def set(self, name: str, element: Any, value: Any, *, domain: str | None = None) -> None:
        dom = domain or self._infer_domain(element)
        key = (dom, name)
        if key not in self._attrs:
            self.create(name, domain=dom)
        uid = element.uid if hasattr(element, "uid") else int(element)
        self._attrs[key]["values"][uid] = value

    def get(self, name: str, element: Any, *, domain: str | None = None) -> Any:
        dom = domain or self._infer_domain(element)
        spec = self._attrs.get((dom, name))
        if spec is None:
            return None
        uid = element.uid if hasattr(element, "uid") else int(element)
        return spec["values"].get(uid, spec["default"])

    def list(self) -> list[dict[str, Any]]:
        return [
            {"name": name, "domain": dom, "type": spec["type"], "count": len(spec["values"])}
            for (dom, name), spec in sorted(self._attrs.items())
        ]

    @staticmethod
    def _infer_domain(el: Any) -> str:
        if isinstance(el, BMVert):
            return "point"
        if isinstance(el, BMEdge):
            return "edge"
        if isinstance(el, BMFace):
            return "face"
        if isinstance(el, BMLoop):
            return "corner"
        raise ValueError("Specify domain explicitly when passing raw integer UID")

    def to_dict(self) -> list[dict[str, Any]]:
        out = []
        for (dom, name), spec in sorted(self._attrs.items()):
            out.append(
                {
                    "name": name,
                    "domain": dom,
                    "type": spec["type"],
                    "default": spec["default"],
                    "values": {str(k): v for k, v in spec["values"].items()},
                }
            )
        return out

    def load_dict(self, items: list[dict[str, Any]]) -> None:
        self._attrs.clear()
        for it in items:
            self._attrs[(it["domain"], it["name"])] = {
                "type": it.get("type", "float"),
                "default": it.get("default", 0.0),
                "values": {int(k): v for k, v in (it.get("values") or {}).items()},
            }


# ---------------------------------------------------------------------------
# BMesh Core
# ---------------------------------------------------------------------------


class BMesh:
    """Editable polygon mesh with half-edge connectivity, quad/n-gon support,
    stable element UIDs, lineage tracking, and modeling operations.
    """

    def __init__(self, name: str = "mesh") -> None:
        self.name = name
        self._next_uid = 1
        self._verts: list[BMVert] = []
        self._edges: list[BMEdge] = []
        self._faces: list[BMFace] = []
        self._loops: list[BMLoop] = []
        self._edge_lookup: dict[tuple[int, int], BMEdge] = {}
        self._uid_index: dict[int, Any] = {}
        self.lineage: dict[int, list[int]] = defaultdict(list)
        self.vertex_groups = VertexGroupStore()
        self.attributes = AttributeStore()
        self.saved_selections: dict[str, dict[str, Any]] = {}
        self.verts = _VertTable(self)
        self.edges = _EdgeTable(self)
        self.faces = _FaceTable(self)

    @property
    def loops(self) -> list[BMLoop]:
        return [lp for lp in self._loops if lp.alive]

    def _alloc_uid(self) -> int:
        uid = self._next_uid
        self._next_uid += 1
        return uid

    def _record_lineage(self, parent_uid: int, child_uid: int) -> None:
        if child_uid not in self.lineage[parent_uid]:
            self.lineage[parent_uid].append(child_uid)

    def resolve_uid(self, uid: int) -> list[Any]:
        """Resolve a historical element UID to live element(s) via lineage."""
        obj = self._uid_index.get(uid)
        if obj is not None and getattr(obj, "alive", False):
            return [obj]
        visited: set[int] = set()
        stack = list(self.lineage.get(uid, ()))
        live: list[Any] = []
        while stack:
            cid = stack.pop(0)
            if cid in visited:
                continue
            visited.add(cid)
            cobj = self._uid_index.get(cid)
            if cobj is not None and getattr(cobj, "alive", False):
                live.append(cobj)
            else:
                stack.extend(self.lineage.get(cid, ()))
        return live

    # --- Low-level Topology Construction & Removal ---

    def add_vert(self, co: Iterable[float], *, uid: int | None = None) -> BMVert:
        eid = uid if uid is not None else self._alloc_uid()
        if eid >= self._next_uid:
            self._next_uid = eid + 1
        v = BMVert(uid=eid, co=_vec3(co))
        self._verts.append(v)
        self._uid_index[v.uid] = v
        return v

    def get_edge(self, v1: BMVert, v2: BMVert) -> BMEdge | None:
        key = (v1.uid, v2.uid) if v1.uid < v2.uid else (v2.uid, v1.uid)
        e = self._edge_lookup.get(key)
        return e if (e is not None and e.alive) else None

    def add_edge(self, v1: BMVert, v2: BMVert, *, uid: int | None = None) -> BMEdge:
        if v1 is v2:
            raise ValueError("Cannot create degenerate edge between identical vertices")
        existing = self.get_edge(v1, v2)
        if existing is not None:
            return existing
        eid = uid if uid is not None else self._alloc_uid()
        if eid >= self._next_uid:
            self._next_uid = eid + 1
        e = BMEdge(uid=eid, v1=v1, v2=v2)
        key = (v1.uid, v2.uid) if v1.uid < v2.uid else (v2.uid, v1.uid)
        self._edge_lookup[key] = e
        self._edges.append(e)
        v1.link_edges.append(e)
        v2.link_edges.append(e)
        self._uid_index[e.uid] = e
        return e

    def _link_radial(self, edge: BMEdge, loop: BMLoop) -> None:
        if not edge.link_loops:
            loop.radial_next = loop
            loop.radial_prev = loop
            edge.link_loops.append(loop)
        else:
            first = edge.link_loops[0]
            last = first.radial_prev or edge.link_loops[-1]
            last.radial_next = loop
            loop.radial_prev = last
            loop.radial_next = first
            first.radial_prev = loop
            edge.link_loops.append(loop)

    def _unlink_radial(self, edge: BMEdge, loop: BMLoop) -> None:
        if loop in edge.link_loops:
            edge.link_loops.remove(loop)
        if not edge.link_loops:
            loop.radial_next = None
            loop.radial_prev = None
        else:
            if loop.radial_prev is not None:
                loop.radial_prev.radial_next = loop.radial_next
            if loop.radial_next is not None:
                loop.radial_next.radial_prev = loop.radial_prev

    def add_face(
        self,
        verts: Iterable[BMVert],
        *,
        material_name: str | None = None,
        uvs: list[tuple[float, float]] | None = None,
        uid: int | None = None,
    ) -> BMFace:
        vlist = list(verts)
        if len(vlist) < 3:
            raise ValueError("Face requires at least 3 vertices")
        if len({v.uid for v in vlist}) != len(vlist):
            raise ValueError("Face contains duplicate vertices")
        fid = uid if uid is not None else self._alloc_uid()
        if fid >= self._next_uid:
            self._next_uid = fid + 1
        face = BMFace(uid=fid, material_name=material_name)
        n = len(vlist)
        loops: list[BMLoop] = []
        for i in range(n):
            v_curr = vlist[i]
            v_next = vlist[(i + 1) % n]
            e = self.add_edge(v_curr, v_next)
            lp = BMLoop(
                uid=self._alloc_uid(),
                vert=v_curr,
                edge=e,
                face=face,
                uv=tuple(uvs[i]) if uvs and i < len(uvs) else (0.0, 0.0),
            )
            loops.append(lp)
            self._loops.append(lp)
            self._uid_index[lp.uid] = lp
            v_curr.link_loops.append(lp)
            self._link_radial(e, lp)
        for i in range(n):
            loops[i].next = loops[(i + 1) % n]
            loops[i].prev = loops[(i - 1) % n]
        face.loops = loops
        self._faces.append(face)
        self._uid_index[face.uid] = face
        return face

    def remove_face(self, face: BMFace) -> None:
        if not face.alive:
            return
        face.alive = False
        for lp in face.loops:
            lp.alive = False
            if lp in lp.vert.link_loops:
                lp.vert.link_loops.remove(lp)
            self._unlink_radial(lp.edge, lp)
        if face in self._faces:
            self._faces.remove(face)

    def remove_edge(self, edge: BMEdge) -> None:
        if not edge.alive:
            return
        for f in list(edge.link_faces):
            self.remove_face(f)
        edge.alive = False
        key = (edge.v1.uid, edge.v2.uid) if edge.v1.uid < edge.v2.uid else (edge.v2.uid, edge.v1.uid)
        self._edge_lookup.pop(key, None)
        if edge in edge.v1.link_edges:
            edge.v1.link_edges.remove(edge)
        if edge in edge.v2.link_edges:
            edge.v2.link_edges.remove(edge)
        if edge in self._edges:
            self._edges.remove(edge)

    def remove_vert(self, vert: BMVert) -> None:
        if not vert.alive:
            return
        for e in list(vert.link_edges):
            self.remove_edge(e)
        vert.alive = False
        if vert in self._verts:
            self._verts.remove(vert)

    def compact_loops(self) -> None:
        self._loops = [lp for lp in self._loops if lp.alive]

    # --- Primitive Constructors ---

    @classmethod
    def create_cube(cls, size: tuple[float, float, float] = (1.0, 1.0, 1.0), center: tuple[float, float, float] = (0.0, 0.0, 0.0), name: str = "cube") -> "BMesh":
        bm = cls(name=name)
        hx, hy, hz = size[0] * 0.5, size[1] * 0.5, size[2] * 0.5
        cx, cy, cz = center
        vs = [
            bm.add_vert((cx - hx, cy - hy, cz - hz)),
            bm.add_vert((cx + hx, cy - hy, cz - hz)),
            bm.add_vert((cx + hx, cy + hy, cz - hz)),
            bm.add_vert((cx - hx, cy + hy, cz - hz)),
            bm.add_vert((cx - hx, cy - hy, cz + hz)),
            bm.add_vert((cx + hx, cy - hy, cz + hz)),
            bm.add_vert((cx + hx, cy + hy, cz + hz)),
            bm.add_vert((cx - hx, cy + hy, cz + hz)),
        ]
        quads = [
            (0, 3, 2, 1),  # bottom (-Z)
            (4, 5, 6, 7),  # top (+Z)
            (0, 1, 5, 4),  # front (-Y)
            (2, 3, 7, 6),  # back (+Y)
            (1, 2, 6, 5),  # right (+X)
            (3, 0, 4, 7),  # left (-X)
        ]
        uvs = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
        for q in quads:
            bm.add_face([vs[i] for i in q], uvs=uvs)
        bm.recalc_normals()
        return bm

    @classmethod
    def create_grid(cls, nx: int = 4, ny: int = 4, size_x: float = 1.0, size_y: float = 1.0, z: float = 0.0, name: str = "grid") -> "BMesh":
        bm = cls(name=name)
        grid: list[list[BMVert]] = []
        for j in range(ny + 1):
            row = []
            for i in range(nx + 1):
                x = -size_x * 0.5 + size_x * (i / nx)
                y = -size_y * 0.5 + size_y * (j / ny)
                row.append(bm.add_vert((x, y, z)))
            grid.append(row)
        for j in range(ny):
            for i in range(nx):
                bm.add_face(
                    [grid[j][i], grid[j][i + 1], grid[j + 1][i + 1], grid[j + 1][i]],
                    uvs=[(i / nx, j / ny), ((i + 1) / nx, j / ny), ((i + 1) / nx, (j + 1) / ny), (i / nx, (j + 1) / ny)],
                )
        return bm

    @classmethod
    def from_indexed(cls, verts: Iterable[Iterable[float]], faces: Iterable[Iterable[int]], *, name: str = "mesh", uvs: list[tuple[float, float]] | None = None, materials: list[str | None] | None = None) -> "BMesh":
        bm = cls(name=name)
        vobjs = [bm.add_vert(v) for v in verts]
        for idx, f in enumerate(faces):
            f_idx = list(f)
            if len(f_idx) < 3 or len(set(f_idx)) != len(f_idx):
                continue
            f_uvs = [tuple(uvs[i]) for i in f_idx] if uvs and max(f_idx) < len(uvs) else None
            mat = materials[idx] if materials and idx < len(materials) else None
            bm.add_face([vobjs[i] for i in f_idx], material_name=mat, uvs=f_uvs)
        bm.recalc_normals()
        return bm

    # --- Normals (02.20) ---

    def recalc_normals(self, *, inside: bool = False) -> None:
        """Recalculate vertex normals and consistently orient closed shells outward (or inward)."""
        if self._faces:
            # Compute signed volume to check global winding for closed/mostly-closed shells
            vol6 = 0.0
            for f in self._faces:
                vs = [v.co for v in f.verts]
                p0 = vs[0]
                for i in range(1, len(vs) - 1):
                    vol6 += float(np.dot(p0, np.cross(vs[i], vs[i + 1])))
            if (vol6 < -1e-12 and not inside) or (vol6 > 1e-12 and inside):
                for f in self._faces:
                    f.flip()
        for v in self._verts:
            acc = np.zeros(3, dtype=np.float64)
            for f in v.link_faces:
                acc += f.normal * max(f.area, 1e-9)
            v.normal = _normalize(acc)

    # --- Edge Loop & Edge Ring (02.05) ---

    def edge_loop(self, start_edge: BMEdge) -> list[BMEdge]:
        """Trace an edge loop across 4-valence vertices / quad chains."""
        visited: list[BMEdge] = [start_edge]
        seen = {start_edge.uid}

        def _walk(edge: BMEdge, vertex: BMVert) -> None:
            curr_e, curr_v = edge, vertex
            while True:
                # For valence-4 vertex, pick the edge that does NOT share a face with curr_e
                if curr_v.valence != 4:
                    break
                shared_faces = {f.uid for f in curr_e.link_faces}
                candidates = [
                    e for e in curr_v.link_edges
                    if e.alive and e.uid != curr_e.uid and not ({f.uid for f in e.link_faces} & shared_faces)
                ]
                if len(candidates) != 1:
                    break
                nxt = candidates[0]
                if nxt.uid in seen:
                    break
                seen.add(nxt.uid)
                visited.append(nxt)
                curr_v = nxt.other_vert(curr_v)
                curr_e = nxt

        _walk(start_edge, start_edge.v1)
        _walk(start_edge, start_edge.v2)
        return visited

    def edge_ring(self, start_edge: BMEdge) -> list[BMEdge]:
        """Trace an edge ring across opposite edges of quad faces."""
        ring: list[BMEdge] = [start_edge]
        seen = {start_edge.uid}
        queue = [start_edge]
        while queue:
            e = queue.pop(0)
            for f in e.link_faces:
                if not f.is_quad:
                    continue
                f_edges = f.edges
                idx = next((i for i, fe in enumerate(f_edges) if fe.uid == e.uid), None)
                if idx is None:
                    continue
                opp = f_edges[(idx + 2) % 4]
                if opp.uid not in seen:
                    seen.add(opp.uid)
                    ring.append(opp)
                    queue.append(opp)
        return ring

    # --- Loop Cut (02.06) ---

    def loop_cut(self, edge: BMEdge, cuts: int = 1, factor: float = 0.5) -> EdgeSelection:
        """Insert one or more edge loops along the edge ring containing ``edge``."""
        cuts = max(1, int(cuts))
        ring = self.edge_ring(edge)
        ring_ids = {e.uid for e in ring}
        quad_faces = []
        seen_f: set[int] = set()
        for e in ring:
            for f in e.link_faces:
                if f.is_quad and f.uid not in seen_f:
                    seen_f.add(f.uid)
                    quad_faces.append(f)

        # Create cut vertices along each ring edge
        t_values = [factor] if cuts == 1 else [(i + 1) / (cuts + 1) for i in range(cuts)]
        edge_splits: dict[int, list[BMVert]] = {}
        for e in ring:
            pts = [self.add_vert((1.0 - t) * e.v1.co + t * e.v2.co) for t in t_values]
            edge_splits[e.uid] = pts

        new_edges: list[BMEdge] = []
        for f in quad_faces:
            f_edges = f.edges
            f_verts = f.verts
            mat = f.material_name
            parent_uid = f.uid
            r_idx = [i for i, fe in enumerate(f_edges) if fe.uid in ring_ids]
            if len(r_idx) != 2 or (r_idx[1] - r_idx[0]) % 4 != 2:
                continue
            i0 = r_idx[0]
            e0 = f_edges[i0]
            e2 = f_edges[(i0 + 2) % 4]
            va, vb, vc, vd = f_verts[i0], f_verts[(i0 + 1) % 4], f_verts[(i0 + 2) % 4], f_verts[(i0 + 3) % 4]
            # Order splits along va->vb and vd->vc
            s0 = list(edge_splits[e0.uid])
            if e0.v1 is not va:
                s0.reverse()
            s2 = list(edge_splits[e2.uid])
            if e2.v1 is not vd:
                s2.reverse()
            self.remove_face(f)
            chain_ab = [va, *s0, vb]
            chain_dc = [vd, *s2, vc]
            for k in range(len(chain_ab) - 1):
                nf = self.add_face([chain_ab[k], chain_ab[k + 1], chain_dc[k + 1], chain_dc[k]], material_name=mat)
                self._record_lineage(parent_uid, nf.uid)
            for k in range(1, len(chain_ab) - 1):
                ne = self.get_edge(chain_ab[k], chain_dc[k])
                if ne is not None:
                    new_edges.append(ne)
        # Clean up split original ring edges if unused
        for e in ring:
            if e.alive and not e.link_faces:
                self.remove_edge(e)
        return EdgeSelection(self, new_edges)

    # --- Bisect & Knife (02.07) ---

    def bisect(
        self,
        plane_co: Iterable[float],
        plane_no: Iterable[float],
        *,
        clear_inner: bool = False,
        clear_outer: bool = False,
        fill: bool = False,
    ) -> EdgeSelection:
        """Cut mesh along an infinite plane, optionally clearing one side and capping the cut."""
        p0 = _vec3(plane_co)
        pn = _normalize(_vec3(plane_no))
        eps = 1e-8
        dists = {v.uid: float(np.dot(v.co - p0, pn)) for v in self._verts}
        cut_verts_by_edge: dict[int, BMVert] = {}
        new_cut_edges: list[BMEdge] = []

        for f in list(self._faces):
            vs = f.verts
            ds = [dists[v.uid] for v in vs]
            has_pos = any(d > eps for d in ds)
            has_neg = any(d < -eps for d in ds)
            if not (has_pos and has_neg):
                continue
            mat = f.material_name
            parent_uid = f.uid
            pos_poly: list[BMVert] = []
            neg_poly: list[BMVert] = []
            inter_verts: list[BMVert] = []
            n = len(vs)
            for i in range(n):
                va, vb = vs[i], vs[(i + 1) % n]
                da, db = ds[i], ds[(i + 1) % n]
                if da >= -eps:
                    pos_poly.append(va)
                if da <= eps:
                    neg_poly.append(va)
                if (da > eps and db < -eps) or (da < -eps and db > eps):
                    e = self.get_edge(va, vb)
                    ekey = e.uid if e is not None else min(va.uid, vb.uid) * 1_000_000 + max(va.uid, vb.uid)
                    cv = cut_verts_by_edge.get(ekey)
                    if cv is None:
                        t = da / (da - db)
                        cv = self.add_vert(va.co + t * (vb.co - va.co))
                        dists[cv.uid] = 0.0
                        cut_verts_by_edge[ekey] = cv
                    pos_poly.append(cv)
                    neg_poly.append(cv)
                    inter_verts.append(cv)
            self.remove_face(f)
            if len(pos_poly) >= 3:
                nf = self.add_face(pos_poly, material_name=mat)
                self._record_lineage(parent_uid, nf.uid)
            if len(neg_poly) >= 3:
                nf = self.add_face(neg_poly, material_name=mat)
                self._record_lineage(parent_uid, nf.uid)
            if len(inter_verts) == 2:
                ce = self.get_edge(inter_verts[0], inter_verts[1])
                if ce is not None:
                    new_cut_edges.append(ce)

        if clear_inner or clear_outer:
            for f in list(self._faces):
                fc = float(np.dot(f.center - p0, pn))
                if (clear_inner and fc < -eps) or (clear_outer and fc > eps):
                    self.remove_face(f)
            for e in list(self._edges):
                if not e.link_faces:
                    self.remove_edge(e)
            for v in list(self._verts):
                if not v.link_edges:
                    self.remove_vert(v)
            if fill and new_cut_edges:
                live_cut = [e for e in new_cut_edges if e.alive]
                if live_cut:
                    self.fill(live_cut)
        return EdgeSelection(self, [e for e in new_cut_edges if e.alive])

    def knife(self, points: list[Iterable[float]], normal: Iterable[float]) -> EdgeSelection:
        """Cut faces along a polyline by bisecting with planes defined by each segment and ``normal``."""
        if len(points) < 2:
            raise ValueError("Knife requires at least 2 points")
        n_vec = _normalize(_vec3(normal))
        all_edges: list[BMEdge] = []
        for i in range(len(points) - 1):
            a, b = _vec3(points[i]), _vec3(points[i + 1])
            seg = b - a
            if float(np.linalg.norm(seg)) < 1e-9:
                continue
            p_no = _normalize(np.cross(seg, n_vec))
            sel = self.bisect(a, p_no)
            all_edges.extend(sel)
        return EdgeSelection(self, all_edges)

    # --- Inset Faces (02.08) ---

    def inset_faces(self, faces: Iterable[BMFace], thickness: float, depth: float = 0.0, individual: bool = False) -> FaceSelection:
        """Inset selected faces, returning the newly created inner faces."""
        flist = [f for f in faces if f.alive]
        if not flist:
            return FaceSelection(self, [])
        t = max(0.0, float(thickness))
        inner_faces: list[BMFace] = []
        for f in flist:
            vs = f.verts
            n_vec = f.normal
            center = f.center
            mat = f.material_name
            parent_uid = f.uid
            inner_vs: list[BMVert] = []
            for v in vs:
                to_c = center - v.co
                dist = float(np.linalg.norm(to_c))
                step = min(t, dist * 0.9) if dist > 1e-9 else 0.0
                new_co = v.co + (_normalize(to_c) * step if dist > 1e-9 else 0.0) + n_vec * float(depth)
                inner_vs.append(self.add_vert(new_co))
            self.remove_face(f)
            nf_in = self.add_face(inner_vs, material_name=mat)
            self._record_lineage(parent_uid, nf_in.uid)
            inner_faces.append(nf_in)
            m = len(vs)
            for i in range(m):
                j = (i + 1) % m
                ring_f = self.add_face([vs[i], vs[j], inner_vs[j], inner_vs[i]], material_name=mat)
                self._record_lineage(parent_uid, ring_f.uid)
        return FaceSelection(self, inner_faces)

    # --- Extrude Along Normals & Individual Faces (02.10, 02.11) ---

    def extrude_individual_faces(self, faces: Iterable[BMFace], offset: float = 0.1) -> FaceSelection:
        """Extrude each face independently along its own face normal."""
        flist = [f for f in faces if f.alive]
        new_caps: list[BMFace] = []
        for f in flist:
            vs = f.verts
            n_vec = f.normal
            mat = f.material_name
            parent_uid = f.uid
            top_vs = [self.add_vert(v.co + n_vec * float(offset)) for v in vs]
            self.remove_face(f)
            cap = self.add_face(top_vs, material_name=mat)
            self._record_lineage(parent_uid, cap.uid)
            new_caps.append(cap)
            m = len(vs)
            for i in range(m):
                j = (i + 1) % m
                side = self.add_face([vs[i], vs[j], top_vs[j], top_vs[i]], material_name=mat)
                self._record_lineage(parent_uid, side.uid)
        return FaceSelection(self, new_caps)

    def extrude_along_normals(self, faces: Iterable[BMFace], offset: float = 0.1) -> FaceSelection:
        """Extrude a connected region of faces together along averaged vertex normals."""
        flist = [f for f in faces if f.alive]
        if not flist:
            return FaceSelection(self, [])
        if len(flist) == 1:
            return self.extrude_individual_faces(flist, offset=offset)
        fset = {f.uid for f in flist}
        v_normals: dict[int, np.ndarray] = defaultdict(lambda: np.zeros(3, dtype=np.float64))
        v_map: dict[int, BMVert] = {}
        for f in flist:
            fn = f.normal
            for v in f.verts:
                v_normals[v.uid] += fn
                v_map[v.uid] = v
        new_verts: dict[int, BMVert] = {
            uid: self.add_vert(v.co + _normalize(v_normals[uid]) * float(offset))
            for uid, v in v_map.items()
        }
        # Identify directed boundary edges of the region
        boundary_pairs: list[tuple[BMVert, BMVert, str | None, int]] = []
        face_specs: list[tuple[list[BMVert], str | None, int]] = []
        for f in flist:
            vs = f.verts
            face_specs.append(([new_verts[v.uid] for v in vs], f.material_name, f.uid))
            m = len(vs)
            for i in range(m):
                va, vb = vs[i], vs[(i + 1) % m]
                e = self.get_edge(va, vb)
                if e is not None:
                    in_sel = [lf for lf in e.link_faces if lf.uid in fset]
                    if len(in_sel) == 1:
                        boundary_pairs.append((va, vb, f.material_name, f.uid))
        for f in flist:
            self.remove_face(f)
        caps: list[BMFace] = []
        for nvs, mat, puid in face_specs:
            cap = self.add_face(nvs, material_name=mat)
            self._record_lineage(puid, cap.uid)
            caps.append(cap)
        for va, vb, mat, puid in boundary_pairs:
            side = self.add_face([va, vb, new_verts[vb.uid], new_verts[va.uid]], material_name=mat)
            self._record_lineage(puid, side.uid)
        return FaceSelection(self, caps)

    # --- Bridge Edge Loops (02.09) ---

    def bridge_edge_loops(self, loop_a: Iterable[BMVert | BMEdge], loop_b: Iterable[BMVert | BMEdge], segments: int = 1, twist: int = 0) -> FaceSelection:
        """Connect two ordered vertex/edge loops with quad rings."""
        va = self._ordered_loop_verts(loop_a)
        vb = self._ordered_loop_verts(loop_b)
        if len(va) != len(vb) or len(va) < 2:
            raise ValueError(f"Bridge requires two loops of equal length >= 2 (got {len(va)} and {len(vb)})")
        n = len(va)
        vb = [vb[(i + twist) % n] for i in range(n)]
        # Pick orientation minimizing sum of edge distances
        d_same = sum(float(np.linalg.norm(va[i].co - vb[i].co)) for i in range(n))
        vb_rev = list(reversed(vb))
        d_rev = sum(float(np.linalg.norm(va[i].co - vb_rev[i].co)) for i in range(n))
        if d_rev < d_same:
            vb = vb_rev
        segs = max(1, int(segments))
        rings: list[list[BMVert]] = [va]
        for s in range(1, segs):
            t = s / segs
            rings.append([self.add_vert((1.0 - t) * va[i].co + t * vb[i].co) for i in range(n)])
        rings.append(vb)
        created: list[BMFace] = []
        closed = self.get_edge(va[0], va[-1]) is not None
        step_count = n if closed else n - 1
        for r in range(segs):
            for i in range(step_count):
                j = (i + 1) % n
                created.append(self.add_face([rings[r][i], rings[r][j], rings[r + 1][j], rings[r + 1][i]]))
        return FaceSelection(self, created)

    @staticmethod
    def _ordered_loop_verts(items: Iterable[BMVert | BMEdge]) -> list[BMVert]:
        lst = list(items)
        if not lst:
            return []
        if isinstance(lst[0], BMVert):
            return lst  # type: ignore[return-value]
        edges: list[BMEdge] = lst  # type: ignore[assignment]
        adj: dict[int, list[BMVert]] = defaultdict(list)
        vmap: dict[int, BMVert] = {}
        for e in edges:
            adj[e.v1.uid].append(e.v2)
            adj[e.v2.uid].append(e.v1)
            vmap[e.v1.uid] = e.v1
            vmap[e.v2.uid] = e.v2
        start_uid = next((uid for uid, nb in adj.items() if len(nb) == 1), edges[0].v1.uid)
        ordered = [vmap[start_uid]]
        visited = {start_uid}
        while True:
            cur = ordered[-1]
            nxt = next((v for v in adj[cur.uid] if v.uid not in visited), None)
            if nxt is None:
                break
            visited.add(nxt.uid)
            ordered.append(nxt)
        return ordered

    # --- Merge by Distance (02.12) ---

    def merge_by_distance(self, distance: float = 1e-4) -> dict[str, int]:
        """Weld vertices within ``distance`` and rebuild faces cleanly."""
        dist = max(0.0, float(distance))
        vs = list(self._verts)
        if len(vs) < 2:
            return {"merged_verts": 0, "remaining_verts": len(vs)}
        parent: dict[int, BMVert] = {}
        kept: list[BMVert] = []
        for v in vs:
            target = None
            for kv in kept:
                if float(np.linalg.norm(v.co - kv.co)) <= dist:
                    target = kv
                    break
            if target is None:
                kept.append(v)
                parent[v.uid] = v
            else:
                parent[v.uid] = target
                self._record_lineage(v.uid, target.uid)
        merged_count = len(vs) - len(kept)
        if merged_count == 0:
            return {"merged_verts": 0, "remaining_verts": len(vs)}
        face_specs = []
        for f in list(self._faces):
            mapped = []
            for v in f.verts:
                mv = parent[v.uid]
                if not mapped or mapped[-1] is not mv:
                    mapped.append(mv)
            if len(mapped) >= 2 and mapped[0] is mapped[-1]:
                mapped.pop()
            if len(mapped) >= 3 and len({v.uid for v in mapped}) == len(mapped):
                face_specs.append((mapped, f.material_name, f.uid))
            self.remove_face(f)
        for e in list(self._edges):
            self.remove_edge(e)
        for v in vs:
            if parent[v.uid] is not v:
                self.remove_vert(v)
        for mvs, mat, puid in face_specs:
            nf = self.add_face(mvs, material_name=mat)
            self._record_lineage(puid, nf.uid)
        return {"merged_verts": merged_count, "remaining_verts": len(self._verts)}

    # --- Dissolve Vertices, Edges, Faces (02.13) ---

    def dissolve_edges(self, edges: Iterable[BMEdge]) -> dict[str, int]:
        """Dissolve interior edges by merging their two adjacent faces into a single polygon."""
        dissolved = 0
        for e in list(edges):
            if not e.alive:
                continue
            fs = e.link_faces
            if len(fs) != 2:
                continue
            f1, f2 = fs[0], fs[1]
            v1_list = f1.verts
            v2_list = f2.verts
            # Find edge orientation in f1 and splice f2's vertices
            n1, n2 = len(v1_list), len(v2_list)
            i1 = next((i for i in range(n1) if {v1_list[i].uid, v1_list[(i + 1) % n1].uid} == {e.v1.uid, e.v2.uid}), None)
            if i1 is None:
                continue
            a, b = v1_list[i1], v1_list[(i1 + 1) % n1]
            i2 = next((i for i in range(n2) if v2_list[i] is b and v2_list[(i + 1) % n2] is a), None)
            if i2 is None:
                # Reverse f2 orientation
                v2_list = list(reversed(v2_list))
                i2 = next((i for i in range(n2) if v2_list[i] is b and v2_list[(i + 1) % n2] is a), None)
            if i2 is None:
                continue
            merged_vs: list[BMVert] = []
            # Walk f1 from b -> ... -> a
            for k in range(n1 - 1):
                merged_vs.append(v1_list[(i1 + 1 + k) % n1])
            # Walk f2 from a -> ... -> b (excluding a and b already present)
            for k in range(1, n2 - 1):
                merged_vs.append(v2_list[(i2 + 1 + k) % n2])
            if len(merged_vs) >= 3 and len({v.uid for v in merged_vs}) == len(merged_vs):
                mat = f1.material_name
                p1, p2 = f1.uid, f2.uid
                self.remove_face(f1)
                self.remove_face(f2)
                if e.alive:
                    self.remove_edge(e)
                nf = self.add_face(merged_vs, material_name=mat)
                self._record_lineage(p1, nf.uid)
                self._record_lineage(p2, nf.uid)
                dissolved += 1
        return {"dissolved_edges": dissolved}

    def dissolve_verts(self, verts: Iterable[BMVert]) -> dict[str, int]:
        """Dissolve vertices by merging their incident faces into one polygon (or removing valence-2 verts)."""
        dissolved = 0
        for v in list(verts):
            if not v.alive:
                continue
            fs = v.link_faces
            if not fs:
                self.remove_vert(v)
                dissolved += 1
                continue
            # Collect directed boundary edges of the fan around v
            fset = {f.uid for f in fs}
            mat = fs[0].material_name
            next_map: dict[int, BMVert] = {}
            vmap: dict[int, BMVert] = {}
            for f in fs:
                vs = f.verts
                m = len(vs)
                for i in range(m):
                    va, vb = vs[i], vs[(i + 1) % m]
                    if va is v or vb is v:
                        continue
                    e = self.get_edge(va, vb)
                    if e is not None and len([lf for lf in e.link_faces if lf.uid in fset]) == 1:
                        next_map[va.uid] = vb
                        vmap[va.uid] = va
                        vmap[vb.uid] = vb
            if not next_map:
                continue
            start = next(iter(next_map))
            loop_vs = [vmap[start]]
            cur = start
            for _ in range(len(next_map)):
                nxt = next_map.get(cur)
                if nxt is None or nxt.uid == start:
                    break
                loop_vs.append(nxt)
                cur = nxt.uid
            if len(loop_vs) >= 3 and len({x.uid for x in loop_vs}) == len(loop_vs):
                puids = [f.uid for f in fs]
                self.remove_vert(v)
                nf = self.add_face(loop_vs, material_name=mat)
                for p in puids:
                    self._record_lineage(p, nf.uid)
                dissolved += 1
        return {"dissolved_verts": dissolved}

    def dissolve_faces(self, faces: Iterable[BMFace]) -> dict[str, int]:
        """Dissolve a contiguous group of faces into a single n-gon by removing shared interior edges."""
        flist = [f for f in faces if f.alive]
        fset = {f.uid for f in flist}
        interior = [
            e for e in self._edges
            if e.alive and len([lf for lf in e.link_faces if lf.uid in fset]) == 2
        ]
        res = self.dissolve_edges(interior)
        return {"dissolved_faces": res["dissolved_edges"]}

    # --- Split & Separate (02.14) ---

    def split_faces(self, faces: Iterable[BMFace]) -> FaceSelection:
        """Duplicate boundary vertices of selected faces so they detach from surrounding geometry."""
        flist = [f for f in faces if f.alive]
        if not flist:
            return FaceSelection(self, [])
        fset = {f.uid for f in flist}
        v_clone: dict[int, BMVert] = {}
        new_faces: list[BMFace] = []
        specs = []
        for f in flist:
            nvs = []
            for v in f.verts:
                outside = any(lf.uid not in fset for lf in v.link_faces)
                if outside:
                    if v.uid not in v_clone:
                        nv = self.add_vert(v.co)
                        self._record_lineage(v.uid, nv.uid)
                        v_clone[v.uid] = nv
                    nvs.append(v_clone[v.uid])
                else:
                    nvs.append(v)
            specs.append((nvs, f.material_name, [lp.uv for lp in f.loops], f.uid))
        for f in flist:
            self.remove_face(f)
        for nvs, mat, uvs, puid in specs:
            nf = self.add_face(nvs, material_name=mat, uvs=uvs)
            self._record_lineage(puid, nf.uid)
            new_faces.append(nf)
        return FaceSelection(self, new_faces)

    def separate_faces(self, faces: Iterable[BMFace], name: str | None = None) -> "BMesh":
        """Remove selected faces from this mesh and return them as a new independent BMesh."""
        flist = [f for f in faces if f.alive]
        other = BMesh(name=name or f"{self.name}_part")
        vmap: dict[int, BMVert] = {}
        for f in flist:
            ovs = []
            for v in f.verts:
                if v.uid not in vmap:
                    vmap[v.uid] = other.add_vert(v.co)
                ovs.append(vmap[v.uid])
            other.add_face(ovs, material_name=f.material_name, uvs=[lp.uv for lp in f.loops])
        for f in flist:
            self.remove_face(f)
        for e in list(self._edges):
            if not e.link_faces:
                self.remove_edge(e)
        for v in list(self._verts):
            if not v.link_edges:
                self.remove_vert(v)
        return other

    # --- Fill & Grid Fill (02.15) ---

    def fill(self, loop: Iterable[BMVert | BMEdge], *, material_name: str | None = None) -> BMFace:
        """Create a face filling an ordered boundary loop."""
        vs = self._ordered_loop_verts(loop)
        if len(vs) < 3:
            raise ValueError("Fill requires at least 3 loop vertices")
        return self.add_face(vs, material_name=material_name)

    def grid_fill(self, side_a: list[BMVert], side_b: list[BMVert], side_c: list[BMVert] | None = None, side_d: list[BMVert] | None = None) -> FaceSelection:
        """Fill a 4-sided boundary with a regular quad grid (Coons patch interpolation)."""
        nx = len(side_a) - 1
        if len(side_b) - 1 != nx or nx < 1:
            raise ValueError("Opposite sides side_a and side_b must have equal length >= 2")
        if side_c is None or side_d is None:
            ny = max(1, nx)
            side_c = [side_a[-1]] + [self.add_vert((1.0 - j / ny) * side_a[-1].co + (j / ny) * side_b[-1].co) for j in range(1, ny)] + [side_b[-1]]
            side_d = [side_a[0]] + [self.add_vert((1.0 - j / ny) * side_a[0].co + (j / ny) * side_b[0].co) for j in range(1, ny)] + [side_b[0]]
        else:
            ny = len(side_c) - 1
            if len(side_d) - 1 != ny or ny < 1:
                raise ValueError("Opposite sides side_c and side_d must have equal length >= 2")
        grid: list[list[BMVert]] = [[None] * (nx + 1) for _ in range(ny + 1)]  # type: ignore[list-item]
        for i in range(nx + 1):
            grid[0][i] = side_a[i]
            grid[ny][i] = side_b[i]
        for j in range(ny + 1):
            grid[j][0] = side_d[j]
            grid[j][nx] = side_c[j]
        p00, p10, p01, p11 = side_a[0].co, side_a[-1].co, side_b[0].co, side_b[-1].co
        for j in range(1, ny):
            v = j / ny
            for i in range(1, nx):
                u = i / nx
                # Bilinearly blended Coons patch
                co = (
                    (1 - v) * side_a[i].co
                    + v * side_b[i].co
                    + (1 - u) * side_d[j].co
                    + u * side_c[j].co
                    - ((1 - u) * (1 - v) * p00 + u * (1 - v) * p10 + (1 - u) * v * p01 + u * v * p11)
                )
                grid[j][i] = self.add_vert(co)
        faces: list[BMFace] = []
        for j in range(ny):
            for i in range(nx):
                faces.append(self.add_face([grid[j][i], grid[j][i + 1], grid[j + 1][i + 1], grid[j + 1][i]]))
        return FaceSelection(self, faces)

    # --- Poke Faces (02.16) ---

    def poke_faces(self, faces: Iterable[BMFace], offset: float = 0.0) -> FaceSelection:
        """Split each face into a triangle fan meeting at a new center vertex."""
        created: list[BMFace] = []
        for f in [x for x in faces if x.alive]:
            vs = f.verts
            mat = f.material_name
            parent_uid = f.uid
            center_v = self.add_vert(f.center + f.normal * float(offset))
            self.remove_face(f)
            m = len(vs)
            for i in range(m):
                nf = self.add_face([vs[i], vs[(i + 1) % m], center_v], material_name=mat)
                self._record_lineage(parent_uid, nf.uid)
                created.append(nf)
        return FaceSelection(self, created)

    # --- Spin & Screw (02.17) ---

    def spin(
        self,
        profile_verts: list[BMVert],
        axis: Iterable[float] = (0.0, 0.0, 1.0),
        center: Iterable[float] = (0.0, 0.0, 0.0),
        angle_deg: float = 360.0,
        steps: int = 16,
    ) -> FaceSelection:
        """Lathe/spin a profile vertex chain around an axis."""
        return self.screw(profile_verts, axis=axis, center=center, angle_deg=angle_deg, steps=steps, screw_offset=0.0)

    def screw(
        self,
        profile_verts: list[BMVert],
        axis: Iterable[float] = (0.0, 0.0, 1.0),
        center: Iterable[float] = (0.0, 0.0, 0.0),
        angle_deg: float = 360.0,
        steps: int = 16,
        screw_offset: float = 0.5,
        turns: int = 1,
    ) -> FaceSelection:
        """Helical screw/lathe sweep of a profile vertex chain."""
        if len(profile_verts) < 2:
            raise ValueError("Spin/Screw requires at least 2 profile vertices")
        steps = max(2, int(steps))
        turns = max(1, int(turns))
        ax = _normalize(_vec3(axis))
        ctr = _vec3(center)
        total_steps = steps * turns
        total_angle = math.radians(float(angle_deg) * turns)
        full_circle = abs(abs(float(angle_deg) * turns) - 360.0) < 1e-6 and abs(float(screw_offset)) < 1e-9

        rings: list[list[BMVert]] = [list(profile_verts)]
        for s in range(1, total_steps):
            t = s / total_steps
            ang = total_angle * t
            shift = ax * (float(screw_offset) * turns * t)
            rings.append([self.add_vert(_rodrigues(v.co, ctr, ax, ang) + shift) for v in profile_verts])
        if full_circle:
            rings.append(rings[0])
        else:
            ang = total_angle
            shift = ax * (float(screw_offset) * turns)
            rings.append([self.add_vert(_rodrigues(v.co, ctr, ax, ang) + shift) for v in profile_verts])

        faces: list[BMFace] = []
        m = len(profile_verts)
        for s in range(len(rings) - 1):
            for i in range(m - 1):
                faces.append(self.add_face([rings[s][i], rings[s][i + 1], rings[s + 1][i + 1], rings[s + 1][i]]))
        return FaceSelection(self, faces)

    # --- Edge Slide & Vertex Slide (02.18) ---

    def vertex_slide(self, vert: BMVert, target_edge: BMEdge, factor: float = 0.5) -> BMVert:
        """Slide a vertex along one of its incident edges."""
        other = target_edge.other_vert(vert)
        t = max(0.0, min(1.0, float(factor)))
        vert.co = (1.0 - t) * vert.co + t * other.co
        return vert

    def edge_slide(self, edges: Iterable[BMEdge], factor: float = 0.25) -> EdgeSelection:
        """Slide vertices of selected edges along perpendicular adjacent edges."""
        elist = [e for e in edges if e.alive]
        eset = {e.uid for e in elist}
        t = max(-0.95, min(0.95, float(factor)))
        moved: set[int] = set()
        updates: dict[int, np.ndarray] = {}
        for e in elist:
            for v in (e.v1, e.v2):
                if v.uid in moved:
                    continue
                moved.add(v.uid)
                perp = [oe for oe in v.link_edges if oe.alive and oe.uid not in eset]
                if not perp:
                    continue
                target_e = perp[0] if t >= 0 else perp[-1]
                other = target_e.other_vert(v)
                updates[v.uid] = v.co + abs(t) * (other.co - v.co)
        for uid, new_co in updates.items():
            self._uid_index[uid].co = new_co
        return EdgeSelection(self, elist)

    # --- Proportional Editing (02.19) ---

    def proportional_move(
        self,
        verts: Iterable[BMVert],
        delta: Iterable[float],
        radius: float = 0.5,
        falloff: str = "smooth",
    ) -> int:
        """Move selected vertices and smoothly influence nearby vertices within ``radius``."""
        d = _vec3(delta)
        r = max(1e-6, float(radius))
        sel = [v for v in verts if v.alive]
        if not sel:
            return 0
        sel_ids = {v.uid for v in sel}
        sel_coords = np.array([v.co for v in sel], dtype=np.float64)
        affected = 0
        for v in self._verts:
            if not v.alive:
                continue
            if v.uid in sel_ids:
                w = 1.0
            else:
                dist = float(np.min(np.linalg.norm(sel_coords - v.co, axis=1)))
                if dist >= r:
                    continue
                u = 1.0 - dist / r
                if falloff == "linear":
                    w = u
                elif falloff == "sphere":
                    w = math.sqrt(max(0.0, 1.0 - (dist / r) ** 2))
                elif falloff == "sharp":
                    w = u * u
                elif falloff == "constant":
                    w = 1.0
                else:  # smooth
                    w = u * u * (3.0 - 2.0 * u)
            v.co = v.co + d * w
            affected += 1
        return affected

    # --- Edge Bevel (used in checklist example) ---

    def bevel_edges(self, edges: Iterable[BMEdge], width: float = 0.02, segments: int = 1) -> FaceSelection:
        """Chamfer/bevel selected edges by offsetting adjacent face corners and bridging bevel strips."""
        elist = [e for e in edges if e.alive and len(e.link_faces) == 2]
        if not elist:
            return FaceSelection(self, [])
        w = max(1e-5, float(width))
        segs = max(1, int(segments))
        created_faces: list[BMFace] = []
        for e in elist:
            if not e.alive or len(e.link_faces) != 2:
                continue
            f1, f2 = e.link_faces
            v1, v2 = e.v1, e.v2
            # Inset directions into f1 and f2
            dir1 = _normalize(f1.center - e.center)
            dir2 = _normalize(f2.center - e.center)
            c1a = self.add_vert(v1.co + dir1 * w)
            c1b = self.add_vert(v2.co + dir1 * w)
            c2a = self.add_vert(v1.co + dir2 * w)
            c2b = self.add_vert(v2.co + dir2 * w)
            # Replace v1, v2 in f1 and f2
            for f, ca, cb in ((f1, c1a, c1b), (f2, c2a, c2b)):
                vs = [ca if v is v1 else (cb if v is v2 else v) for v in f.verts]
                mat = f.material_name
                puid = f.uid
                self.remove_face(f)
                if len({x.uid for x in vs}) == len(vs):
                    nf = self.add_face(vs, material_name=mat)
                    self._record_lineage(puid, nf.uid)
            # Bridge bevel strip with `segs` segments
            strip_a = [c1a]
            strip_b = [c1b]
            for s in range(1, segs):
                t = s / segs
                strip_a.append(self.add_vert((1.0 - t) * c1a.co + t * c2a.co))
                strip_b.append(self.add_vert((1.0 - t) * c1b.co + t * c2b.co))
            strip_a.append(c2a)
            strip_b.append(c2b)
            for s in range(segs):
                bf = self.add_face([strip_a[s], strip_b[s], strip_b[s + 1], strip_a[s + 1]], material_name=f1.material_name)
                created_faces.append(bf)
        return FaceSelection(self, created_faces)

    # --- Export to Triangles & Serialization ---

    def to_triangles(self) -> dict[str, Any]:
        """Triangulate quads/n-gons ONLY at export time, preserving UVs and per-face materials."""
        verts_out: list[tuple[float, float, float]] = []
        uvs_out: list[tuple[float, float]] = []
        tris_out: list[tuple[int, int, int]] = []
        face_mats: list[str | None] = []
        face_uids: list[int] = []

        for f in self._faces:
            if not f.alive or len(f.loops) < 3:
                continue
            base = len(verts_out)
            coords = [lp.vert.co for lp in f.loops]
            for lp in f.loops:
                verts_out.append((float(lp.vert.co[0]), float(lp.vert.co[1]), float(lp.vert.co[2])))
                uvs_out.append((float(lp.uv[0]), float(lp.uv[1])))
            local_tris = _ear_clip_triangulate(coords)
            for a, b, c in local_tris:
                tris_out.append((base + a, base + b, base + c))
                face_mats.append(f.material_name)
                face_uids.append(f.uid)
        return {
            "verts": verts_out,
            "uvs": uvs_out,
            "triangles": tris_out,
            "materials": face_mats,
            "face_uids": face_uids,
        }

    def validate_topology(self) -> dict[str, Any]:
        """Check mesh health: NaN/Inf, degenerate faces, open boundary edges, quad/ngon counts."""
        nan_verts = sum(1 for v in self._verts if not np.all(np.isfinite(v.co)))
        degen_faces = sum(1 for f in self._faces if f.area < 1e-12)
        boundary_edges = sum(1 for e in self._edges if e.is_boundary)
        non_manifold_edges = sum(1 for e in self._edges if len(e.link_faces) > 2)
        tris = sum(1 for f in self._faces if len(f.loops) == 3)
        quads = sum(1 for f in self._faces if len(f.loops) == 4)
        ngons = sum(1 for f in self._faces if len(f.loops) > 4)
        return {
            "ok": nan_verts == 0 and degen_faces == 0,
            "verts": len(self._verts),
            "edges": len(self._edges),
            "faces": len(self._faces),
            "loops": len(self.loops),
            "triangles": tris,
            "quads": quads,
            "ngons": ngons,
            "nan_verts": nan_verts,
            "degenerate_faces": degen_faces,
            "boundary_edges": boundary_edges,
            "non_manifold_edges": non_manifold_edges,
        }

    def to_dict(self) -> dict[str, Any]:
        """Serialize full editable topology (quads, n-gons, UVs, flags, groups, attributes, lineage)."""
        return {
            "name": self.name,
            "next_uid": self._next_uid,
            "verts": [{"uid": v.uid, "co": [float(x) for x in v.co]} for v in self._verts],
            "edges": [
                {
                    "uid": e.uid,
                    "v1": e.v1.uid,
                    "v2": e.v2.uid,
                    "crease": e.crease,
                    "sharp": e.sharp,
                    "seam": e.seam,
                }
                for e in self._edges
            ],
            "faces": [
                {
                    "uid": f.uid,
                    "verts": [v.uid for v in f.verts],
                    "uvs": [[float(lp.uv[0]), float(lp.uv[1])] for lp in f.loops],
                    "material": f.material_name,
                    "smooth": f.smooth,
                }
                for f in self._faces
            ],
            "vertex_groups": self.vertex_groups.to_dict(),
            "attributes": self.attributes.to_dict(),
            "lineage": {str(k): list(v) for k, v in self.lineage.items() if v},
            "saved_selections": self.saved_selections,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "BMesh":
        bm = cls(name=data.get("name", "mesh"))
        vmap: dict[int, BMVert] = {}
        for vd in data.get("verts") or []:
            v = bm.add_vert(vd["co"], uid=int(vd["uid"]))
            vmap[v.uid] = v
        for ed in data.get("edges") or []:
            e = bm.add_edge(vmap[int(ed["v1"])], vmap[int(ed["v2"])], uid=int(ed["uid"]))
            e.crease = float(ed.get("crease", 0.0))
            e.sharp = bool(ed.get("sharp", False))
            e.seam = bool(ed.get("seam", False))
        for fd in data.get("faces") or []:
            fvs = [vmap[int(vid)] for vid in fd["verts"]]
            uvs = [(float(u[0]), float(u[1])) for u in (fd.get("uvs") or [])]
            f = bm.add_face(fvs, material_name=fd.get("material"), uvs=uvs or None, uid=int(fd["uid"]))
            f.smooth = bool(fd.get("smooth", False))
        bm.vertex_groups.load_dict(data.get("vertex_groups") or {})
        bm.attributes.load_dict(data.get("attributes") or [])
        for k, vals in (data.get("lineage") or {}).items():
            bm.lineage[int(k)] = [int(x) for x in vals]
        bm.saved_selections = dict(data.get("saved_selections") or {})
        bm._next_uid = max(bm._next_uid, int(data.get("next_uid", bm._next_uid)))
        bm.recalc_normals()
        return bm
