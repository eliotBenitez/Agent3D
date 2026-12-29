"""Geometry Nodes 2.0 engine for Agent3D (Section 8: 08.01 - 08.43).

Vectorized, BMesh-backed procedural geometry graph system featuring:
- Configurable large-scale limits (4096 nodes, 1024 graphs, 10M instances)
- 5 domains (point, edge, face, corner, instance) with domain interpolation
- Named, Capture, Store, and Transfer attributes (via cKDTree)
- Vectorized field math: boolean, vector, matrix, rotation/quaternion,
  sample_index, sample_nearest, geometry_proximity, triangle raycast
- Mesh & curve operations: extrude, boolean (manifold3d), delete, separate,
  merge_by_distance, dual_mesh, triangulate, scale_elements, mesh_to_curve,
  curve_to_points, resample/trim/fillet curve, convex_hull, bounding_box
- Unmaterialized & nested InstanceSet supporting millions of instances
- Reusable Node Groups with typed interfaces, Repeat Zones, Simulation Zones,
  For Each Geometry Element, Switch/Index Switch, per-node caching, and
  intermediate inspection.

Keeps legacy ``src/agent3d/geo_nodes.py`` untouched for full backwards compatibility.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict, deque
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
from scipy.spatial import ConvexHull, cKDTree
from scipy.spatial.transform import Rotation

from agent3d.bmesh import BMesh, _normalize
from agent3d.errors import Agent3DError

DOMAINS = ("point", "edge", "face", "corner", "instance")

GN2_LIMITS: dict[str, int] = {
    "max_nodes": 4096,
    "max_graphs": 1024,
    "max_points": 5_000_000,
    "max_instances": 10_000_000,
    "max_repeat_iterations": 1000,
}


# ---------------------------------------------------------------------------
# Data Containers (08.01 - 08.06, 08.32, 08.42)
# ---------------------------------------------------------------------------


@dataclass
class CurveGeo:
    points: np.ndarray  # (N, 3) float64
    closed: bool = False
    radii: np.ndarray | None = None  # (N,) float64

    def copy(self) -> "CurveGeo":
        return CurveGeo(
            points=self.points.copy(),
            closed=self.closed,
            radii=self.radii.copy() if self.radii is not None else None,
        )

    @property
    def tangents(self) -> np.ndarray:
        n = len(self.points)
        if n == 0:
            return np.zeros((0, 3), dtype=np.float64)
        if n == 1:
            return np.array([[1.0, 0.0, 0.0]], dtype=np.float64)
        tan = np.zeros_like(self.points)
        if self.closed and n > 2:
            tan = np.roll(self.points, -1, axis=0) - np.roll(self.points, 1, axis=0)
        else:
            tan[0] = self.points[1] - self.points[0]
            tan[-1] = self.points[-1] - self.points[-2]
            if n > 2:
                tan[1:-1] = self.points[2:] - self.points[:-2]
        norms = np.linalg.norm(tan, axis=1, keepdims=True)
        norms = np.where(norms < 1e-12, 1.0, norms)
        return tan / norms

    @property
    def segment_lengths(self) -> np.ndarray:
        if len(self.points) < 2:
            return np.zeros((0,), dtype=np.float64)
        pts = np.vstack([self.points, self.points[:1]]) if self.closed else self.points
        return np.linalg.norm(pts[1:] - pts[:-1], axis=1)


@dataclass
class PointsGeo:
    positions: np.ndarray  # (N, 3) float32/float64
    normals: np.ndarray | None = None
    ids: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.positions = np.asarray(self.positions, dtype=np.float32)
        if len(self.positions) > GN2_LIMITS["max_points"]:
            raise Agent3DError("E_INVALID_ARGUMENT", f"Point count {len(self.positions)} exceeds max_points={GN2_LIMITS['max_points']}")
        if self.ids is None:
            self.ids = np.arange(len(self.positions), dtype=np.int32)
        else:
            self.ids = np.asarray(self.ids, dtype=np.int32)
        if self.normals is not None:
            self.normals = np.asarray(self.normals, dtype=np.float32)

    def copy(self) -> "PointsGeo":
        return PointsGeo(
            positions=self.positions.copy(),
            normals=self.normals.copy() if self.normals is not None else None,
            ids=self.ids.copy() if self.ids is not None else None,
        )


@dataclass
class InstanceSet:
    """Compact unmaterialized instance arrays supporting millions of (possibly nested) instances."""

    positions: np.ndarray  # (N, 3) float32
    rotations: np.ndarray  # (N, 3) float32 Euler XYZ degrees
    scales: np.ndarray  # (N, 3) float32
    prototype_indices: np.ndarray  # (N,) int32
    prototypes: list["GeometrySet"]

    def __post_init__(self) -> None:
        self.positions = np.asarray(self.positions, dtype=np.float32)
        self.rotations = np.asarray(self.rotations, dtype=np.float32)
        self.scales = np.asarray(self.scales, dtype=np.float32)
        self.prototype_indices = np.asarray(self.prototype_indices, dtype=np.int32)
        if len(self.positions) > GN2_LIMITS["max_instances"]:
            raise Agent3DError(
                "E_INVALID_ARGUMENT",
                f"Instance count {len(self.positions)} exceeds max_instances={GN2_LIMITS['max_instances']}",
            )

    def __len__(self) -> int:
        return int(len(self.positions))

    def copy(self) -> "InstanceSet":
        return InstanceSet(
            positions=self.positions.copy(),
            rotations=self.rotations.copy(),
            scales=self.scales.copy(),
            prototype_indices=self.prototype_indices.copy(),
            prototypes=[p.copy() for p in self.prototypes],
        )

    def total_nested_count(self) -> int:
        """Total logical instance count including nested sub-instances."""
        total = 0
        for pi in range(len(self.prototypes)):
            cnt = int(np.sum(self.prototype_indices == pi))
            if cnt == 0:
                continue
            sub = self.prototypes[pi].instances
            if sub is not None and len(sub) > 0:
                total += cnt * sub.total_nested_count()
            else:
                total += cnt
        return total


class GeometrySet:
    """Unified Geometry Nodes 2.0 container holding mesh, curve, points, instances, and attributes."""

    def __init__(
        self,
        *,
        mesh: BMesh | None = None,
        curve: CurveGeo | None = None,
        points: PointsGeo | None = None,
        instances: InstanceSet | None = None,
        attributes: dict[tuple[str, str], np.ndarray] | None = None,
    ) -> None:
        self.mesh = mesh
        self.curve = curve
        self.points = points
        self.instances = instances
        self.attributes: dict[tuple[str, str], np.ndarray] = (
            {k: np.asarray(v).copy() for k, v in attributes.items()} if attributes else {}
        )

    def copy(self) -> "GeometrySet":
        return GeometrySet(
            mesh=BMesh.from_dict(self.mesh.to_dict()) if self.mesh is not None else None,
            curve=self.curve.copy() if self.curve is not None else None,
            points=self.points.copy() if self.points is not None else None,
            instances=self.instances.copy() if self.instances is not None else None,
            attributes={k: v.copy() for k, v in self.attributes.items()},
        )

    def count(self, domain: str = "point") -> int:
        if domain == "point":
            if self.mesh is not None:
                return len(self.mesh.verts)
            if self.points is not None:
                return len(self.points.positions)
            if self.curve is not None:
                return len(self.curve.points)
            return 0
        if domain == "edge":
            return len(self.mesh.edges) if self.mesh is not None else 0
        if domain == "face":
            return len(self.mesh.faces) if self.mesh is not None else 0
        if domain == "corner":
            return len(self.mesh.loops) if self.mesh is not None else 0
        if domain == "instance":
            return len(self.instances) if self.instances is not None else 0
        raise Agent3DError("E_INVALID_ARGUMENT", f"Unknown domain {domain!r}; expected one of {DOMAINS}")

    def positions(self, domain: str = "point") -> np.ndarray:
        if domain == "point":
            if self.mesh is not None and len(self.mesh.verts) > 0:
                return np.array([v.co for v in self.mesh.verts], dtype=np.float64)
            if self.points is not None:
                return self.points.positions.astype(np.float64)
            if self.curve is not None:
                return self.curve.points.astype(np.float64)
            return np.zeros((0, 3), dtype=np.float64)
        if domain == "edge" and self.mesh is not None and len(self.mesh.edges) > 0:
            return np.array([e.center for e in self.mesh.edges], dtype=np.float64)
        if domain == "face" and self.mesh is not None and len(self.mesh.faces) > 0:
            return np.array([f.center for f in self.mesh.faces], dtype=np.float64)
        if domain == "corner" and self.mesh is not None and len(self.mesh.loops) > 0:
            return np.array([lp.vert.co for lp in self.mesh.loops], dtype=np.float64)
        if domain == "instance" and self.instances is not None:
            return self.instances.positions.astype(np.float64)
        return np.zeros((0, 3), dtype=np.float64)

    def normals(self, domain: str = "point") -> np.ndarray:
        if domain == "point":
            if self.mesh is not None and len(self.mesh.verts) > 0:
                return np.array([v.normal for v in self.mesh.verts], dtype=np.float64)
            if self.points is not None and self.points.normals is not None:
                return self.points.normals.astype(np.float64)
        if domain == "face" and self.mesh is not None and len(self.mesh.faces) > 0:
            return np.array([f.normal for f in self.mesh.faces], dtype=np.float64)
        if domain == "corner" and self.mesh is not None and len(self.mesh.loops) > 0:
            return np.array([lp.face.normal for lp in self.mesh.loops], dtype=np.float64)
        n = self.count(domain)
        out = np.zeros((n, 3), dtype=np.float64)
        if n > 0:
            out[:, 2] = 1.0
        return out

    def tangents(self, domain: str = "point") -> np.ndarray:
        if self.curve is not None and domain == "point":
            return self.curve.tangents
        if self.mesh is not None and domain == "edge" and len(self.mesh.edges) > 0:
            raw = np.array([e.v2.co - e.v1.co for e in self.mesh.edges], dtype=np.float64)
            norms = np.linalg.norm(raw, axis=1, keepdims=True)
            return raw / np.where(norms < 1e-12, 1.0, norms)
        nrm = self.normals(domain)
        if len(nrm) == 0:
            return nrm
        ref = np.where(np.abs(nrm[:, :1]) < 0.9, [1.0, 0.0, 0.0], [0.0, 1.0, 0.0])
        t = np.cross(nrm, ref)
        norms = np.linalg.norm(t, axis=1, keepdims=True)
        return t / np.where(norms < 1e-12, 1.0, norms)

    def set_attribute(self, name: str, domain: str, values: Any) -> np.ndarray:
        if domain not in DOMAINS:
            raise Agent3DError("E_INVALID_ARGUMENT", f"Invalid domain: {domain!r}")
        arr = np.asarray(values)
        n = self.count(domain)
        if arr.ndim == 0:
            arr = np.full((n,), arr.item(), dtype=arr.dtype if arr.dtype != object else np.float64)
        elif n > 0 and arr.shape[0] != n:
            if arr.shape[0] == 1:
                arr = np.repeat(arr, n, axis=0)
            else:
                raise Agent3DError(
                    "E_INVALID_ARGUMENT",
                    f"Attribute {name!r} on domain {domain!r} length {arr.shape[0]} != {n}",
                )
        self.attributes[(domain, name)] = arr.copy()
        return self.attributes[(domain, name)]

    def get_attribute(self, name: str, domain: str = "point") -> np.ndarray:
        """08.01 & 08.07: Fetch named or built-in attribute, auto-interpolating across domains if needed."""
        if name == "index":
            return np.arange(self.count(domain), dtype=np.int32)
        if name == "id":
            if domain == "point" and self.points is not None and self.points.ids is not None:
                return self.points.ids.copy()
            if domain == "point" and self.mesh is not None:
                return np.array([v.uid for v in self.mesh.verts], dtype=np.int32)
            if domain == "face" and self.mesh is not None:
                return np.array([f.uid for f in self.mesh.faces], dtype=np.int32)
            return np.arange(self.count(domain), dtype=np.int32)
        if name == "position":
            return self.positions(domain)
        if name == "normal":
            return self.normals(domain)
        if name == "tangent":
            return self.tangents(domain)
        if (domain, name) in self.attributes:
            return self.attributes[(domain, name)].copy()
        for (src_dom, aname), arr in self.attributes.items():
            if aname == name:
                return self.interpolate_domain(arr, src_dom, domain)
        raise Agent3DError("E_OBJECT_NOT_FOUND", f"Attribute {name!r} not found on geometry")

    def interpolate_domain(self, values: np.ndarray, from_domain: str, to_domain: str) -> np.ndarray:
        """08.06: Interpolate an attribute array between any pair of point/edge/face/corner/instance domains."""
        arr = np.asarray(values, dtype=np.float64)
        if from_domain == to_domain:
            return arr.copy()
        n_dst = self.count(to_domain)
        if n_dst == 0:
            shape = (0,) + arr.shape[1:]
            return np.zeros(shape, dtype=arr.dtype)
        if self.mesh is not None and from_domain in ("point", "edge", "face", "corner") and to_domain in ("point", "edge", "face", "corner"):
            v_idx = {v.uid: i for i, v in enumerate(self.mesh.verts)}
            e_idx = {e.uid: i for i, e in enumerate(self.mesh.edges)}
            f_idx = {f.uid: i for i, f in enumerate(self.mesh.faces)}
            # Direct point <-> face/edge/corner exact topological averaging
            if from_domain == "point" and to_domain == "face":
                return np.array([arr[[v_idx[v.uid] for v in f.verts]].mean(axis=0) for f in self.mesh.faces])
            if from_domain == "point" and to_domain == "edge":
                return np.array([0.5 * (arr[v_idx[e.v1.uid]] + arr[v_idx[e.v2.uid]]) for e in self.mesh.edges])
            if from_domain == "point" and to_domain == "corner":
                return np.array([arr[v_idx[lp.vert.uid]] for lp in self.mesh.loops])
            if from_domain == "face" and to_domain == "point":
                return np.array([
                    arr[[f_idx[f.uid] for f in v.link_faces]].mean(axis=0) if v.link_faces else np.zeros(arr.shape[1:])
                    for v in self.mesh.verts
                ])
            if from_domain == "face" and to_domain == "edge":
                return np.array([
                    arr[[f_idx[f.uid] for f in e.link_faces]].mean(axis=0) if e.link_faces else np.zeros(arr.shape[1:])
                    for e in self.mesh.edges
                ])
            if from_domain == "face" and to_domain == "corner":
                return np.array([arr[f_idx[lp.face.uid]] for lp in self.mesh.loops])
            if from_domain == "edge" and to_domain == "point":
                return np.array([
                    arr[[e_idx[e.uid] for e in v.link_edges if e.alive]].mean(axis=0) if v.link_edges else np.zeros(arr.shape[1:])
                    for v in self.mesh.verts
                ])
            if from_domain == "edge" and to_domain == "face":
                return np.array([arr[[e_idx[e.uid] for e in f.edges]].mean(axis=0) for f in self.mesh.faces])
            if from_domain == "corner" and to_domain == "face":
                lp_idx = {lp.uid: i for i, lp in enumerate(self.mesh.loops)}
                return np.array([arr[[lp_idx[lp.uid] for lp in f.loops]].mean(axis=0) for f in self.mesh.faces])
            if from_domain == "corner" and to_domain == "point":
                lp_idx = {lp.uid: i for i, lp in enumerate(self.mesh.loops)}
                return np.array([
                    arr[[lp_idx[lp.uid] for lp in v.link_loops if lp.alive]].mean(axis=0) if v.link_loops else np.zeros(arr.shape[1:])
                    for v in self.mesh.verts
                ])
        # Spatial nearest-neighbor fallback for cross-container (e.g. point <-> instance)
        src_p = self.positions(from_domain)
        dst_p = self.positions(to_domain)
        if len(src_p) == 0:
            shape = (n_dst,) + arr.shape[1:]
            return np.zeros(shape, dtype=arr.dtype)
        tree = cKDTree(src_p)
        _, idxs = tree.query(dst_p, k=1)
        return arr[idxs]


# ---------------------------------------------------------------------------
# Vectorized Field & Math Operations (08.08 - 08.15, 08.41)
# ---------------------------------------------------------------------------


def boolean_field(op: str, a: Any, b: Any = None) -> np.ndarray:
    """08.08: Vectorized boolean/comparison field operations."""
    a_arr = np.asarray(a)
    b_arr = np.asarray(b) if b is not None else None
    k = op.lower()
    if k == "not":
        return np.logical_not(a_arr.astype(bool))
    if b_arr is None:
        raise Agent3DError("E_INVALID_ARGUMENT", f"boolean_field op {op!r} requires operand b")
    if k == "and":
        return np.logical_and(a_arr.astype(bool), b_arr.astype(bool))
    if k == "or":
        return np.logical_or(a_arr.astype(bool), b_arr.astype(bool))
    if k == "xor":
        return np.logical_xor(a_arr.astype(bool), b_arr.astype(bool))
    if k == "gt":
        return a_arr > b_arr
    if k == "lt":
        return a_arr < b_arr
    if k == "ge":
        return a_arr >= b_arr
    if k == "le":
        return a_arr <= b_arr
    if k == "eq":
        return np.isclose(a_arr, b_arr)
    raise Agent3DError("E_INVALID_ARGUMENT", f"Unknown boolean_field op: {op!r}")


def vector_math(op: str, a: Any, b: Any = None, factor: float = 0.5) -> np.ndarray:
    """08.09: Vectorized vector math operations."""
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64) if b is not None else None
    k = op.lower()
    if k == "normalize":
        n = np.linalg.norm(va, axis=-1, keepdims=True)
        return va / np.where(n < 1e-12, 1.0, n)
    if k == "length":
        return np.linalg.norm(va, axis=-1)
    if k == "scale":
        return va * float(factor)
    if vb is None:
        raise Agent3DError("E_INVALID_ARGUMENT", f"vector_math op {op!r} requires operand b")
    if k == "add":
        return va + vb
    if k == "sub":
        return va - vb
    if k == "mul":
        return va * vb
    if k == "div":
        return va / np.where(np.abs(vb) < 1e-12, 1.0, vb)
    if k == "dot":
        return np.sum(va * vb, axis=-1)
    if k == "cross":
        return np.cross(va, vb)
    if k == "distance":
        return np.linalg.norm(va - vb, axis=-1)
    if k == "reflect":
        nb = vb / np.where(np.linalg.norm(vb, axis=-1, keepdims=True) < 1e-12, 1.0, np.linalg.norm(vb, axis=-1, keepdims=True))
        return va - 2.0 * np.sum(va * nb, axis=-1, keepdims=True) * nb
    if k == "project":
        denom = np.sum(vb * vb, axis=-1, keepdims=True)
        return (np.sum(va * vb, axis=-1, keepdims=True) / np.where(denom < 1e-12, 1.0, denom)) * vb
    if k == "min":
        return np.minimum(va, vb)
    if k == "max":
        return np.maximum(va, vb)
    if k == "lerp":
        return va * (1.0 - float(factor)) + vb * float(factor)
    raise Agent3DError("E_INVALID_ARGUMENT", f"Unknown vector_math op: {op!r}")


def matrix_op(op: str, a: Any, b: Any = None, *, rotation_deg: Any = None, scale: Any = None) -> np.ndarray:
    """08.10: 4x4 matrix compose, multiply, invert, transpose, transform_point, transform_direction."""
    k = op.lower()
    if k == "compose":
        m = np.eye(4, dtype=np.float64)
        rot = Rotation.from_euler("xyz", rotation_deg if rotation_deg is not None else [0, 0, 0], degrees=True).as_matrix()
        scl = np.asarray(scale if scale is not None else [1, 1, 1], dtype=np.float64)
        m[:3, :3] = rot @ np.diag(scl)
        m[:3, 3] = np.asarray(a, dtype=np.float64)
        return m
    ma = np.asarray(a, dtype=np.float64)
    if k == "invert":
        return np.linalg.inv(ma)
    if k == "transpose":
        return ma.T
    mb = np.asarray(b, dtype=np.float64)
    if k == "multiply":
        return ma @ mb
    if k == "transform_point":
        if mb.ndim == 1:
            return (ma @ np.append(mb, 1.0))[:3]
        ones = np.ones((len(mb), 1), dtype=np.float64)
        return (np.hstack([mb, ones]) @ ma.T)[:, :3]
    if k == "transform_direction":
        if mb.ndim == 1:
            return ma[:3, :3] @ mb
        return mb @ ma[:3, :3].T
    raise Agent3DError("E_INVALID_ARGUMENT", f"Unknown matrix_op: {op!r}")


def rotation_op(op: str, a: Any, b: Any = None, *, factor: float = 0.5) -> np.ndarray:
    """08.11: Rotation & quaternion operations (xyzw convention)."""
    k = op.lower()
    if k == "from_euler":
        return Rotation.from_euler("xyz", a, degrees=True).as_quat()
    if k == "to_euler":
        return Rotation.from_quat(a).as_euler("xyz", degrees=True)
    if k == "from_axis_angle":
        ax = _normalize(np.asarray(a, dtype=np.float64))
        return Rotation.from_rotvec(ax * math.radians(float(b))).as_quat()
    if k == "quat_mul":
        return (Rotation.from_quat(a) * Rotation.from_quat(b)).as_quat()
    if k == "rotate_vector":
        return Rotation.from_quat(a).apply(np.asarray(b, dtype=np.float64))
    if k == "slerp":
        qa = Rotation.from_quat(a).as_quat()
        qb = Rotation.from_quat(b).as_quat()
        if float(np.dot(qa, qb)) < 0.0:
            qb = -qb
        dot = max(-1.0, min(1.0, float(np.dot(qa, qb))))
        if dot > 0.9995:
            res = qa * (1.0 - factor) + qb * factor
            return res / np.linalg.norm(res)
        theta = math.acos(dot)
        return (math.sin((1.0 - factor) * theta) * qa + math.sin(factor * theta) * qb) / math.sin(theta)
    if k == "align_to_vector":
        src = _normalize(np.asarray(a, dtype=np.float64))
        dst = _normalize(np.asarray(b, dtype=np.float64))
        d = max(-1.0, min(1.0, float(np.dot(src, dst))))
        if d > 0.9999:
            return np.array([0.0, 0.0, 0.0, 1.0])
        if d < -0.9999:
            ortho = np.array([1.0, 0.0, 0.0]) if abs(src[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
            ax = _normalize(np.cross(src, ortho))
            return Rotation.from_rotvec(ax * math.pi).as_quat()
        ax = _normalize(np.cross(src, dst))
        return Rotation.from_rotvec(ax * math.acos(d)).as_quat()
    raise Agent3DError("E_INVALID_ARGUMENT", f"Unknown rotation_op: {op!r}")


def sample_index(geo: GeometrySet, attribute: str, index: Any, *, domain: str = "point") -> np.ndarray:
    """08.12: Sample attribute values at explicit element indices."""
    arr = geo.get_attribute(attribute, domain=domain)
    return arr[np.asarray(index, dtype=np.int64)]


def sample_nearest(geo: GeometrySet, query_points: Any, *, attribute: str = "position", domain: str = "point") -> dict[str, np.ndarray]:
    """08.13: Sample nearest geometry element indices, distances, and attribute values via cKDTree."""
    pts = geo.positions(domain)
    q = np.asarray(query_points, dtype=np.float64)
    if len(pts) == 0:
        return {"index": np.zeros((len(q),), dtype=np.int64), "distance": np.full((len(q),), np.inf), "value": np.zeros((len(q),))}
    tree = cKDTree(pts)
    dists, idxs = tree.query(q, k=1)
    vals = geo.get_attribute(attribute, domain=domain)[idxs]
    return {"index": np.asarray(idxs, dtype=np.int64), "distance": np.asarray(dists, dtype=np.float64), "value": vals}


def geometry_proximity(geo: GeometrySet, query_points: Any, *, domain: str = "point") -> dict[str, np.ndarray]:
    """08.14: Compute nearest positions and distances from query points to target geometry."""
    pts = geo.positions(domain)
    q = np.asarray(query_points, dtype=np.float64)
    tree = cKDTree(pts)
    dists, idxs = tree.query(q, k=1)
    return {"distance": np.asarray(dists, dtype=np.float64), "position": pts[idxs], "index": np.asarray(idxs, dtype=np.int64)}


def raycast_geometry(geo: GeometrySet, origins: Any, directions: Any, *, max_distance: float = 1e6) -> dict[str, np.ndarray]:
    """08.15: Vectorized Möller–Trumbore raycast against a GeometrySet's mesh."""
    orig = np.atleast_2d(np.asarray(origins, dtype=np.float64))
    dirs = np.atleast_2d(np.asarray(directions, dtype=np.float64))
    norms = np.linalg.norm(dirs, axis=1, keepdims=True)
    dirs = dirs / np.where(norms < 1e-12, 1.0, norms)
    n_rays = len(orig)

    hit = np.zeros(n_rays, dtype=bool)
    hit_dist = np.full(n_rays, max_distance, dtype=np.float64)
    hit_pos = np.zeros((n_rays, 3), dtype=np.float64)
    hit_normal = np.zeros((n_rays, 3), dtype=np.float64)

    if geo.mesh is None or len(geo.mesh.faces) == 0:
        return {"hit": hit, "distance": hit_dist, "position": hit_pos, "normal": hit_normal}

    tri = geo.mesh.to_triangles()
    verts = np.asarray(tri["verts"], dtype=np.float64)
    tris = np.asarray(tri["triangles"], dtype=np.int64)
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    e1 = v1 - v0
    e2 = v2 - v0
    tri_n = np.cross(e1, e2)
    tn = np.linalg.norm(tri_n, axis=1, keepdims=True)
    tri_n = tri_n / np.where(tn < 1e-12, 1.0, tn)

    for r_i in range(n_rays):
        ro, rd = orig[r_i], dirs[r_i]
        h = np.cross(rd, e2)
        a = np.sum(e1 * h, axis=1)
        valid = np.abs(a) > 1e-8
        if not np.any(valid):
            continue
        f = np.zeros_like(a)
        f[valid] = 1.0 / a[valid]
        s = ro - v0
        u = f * np.sum(s * h, axis=1)
        valid &= (u >= -1e-8) & (u <= 1.0 + 1e-8)
        q = np.cross(s, e1)
        v = f * np.sum(rd * q, axis=1)
        valid &= (v >= -1e-8) & (u + v <= 1.0 + 1e-8)
        t = f * np.sum(e2 * q, axis=1)
        valid &= (t > 1e-8) & (t < max_distance)
        if np.any(valid):
            cand_idx = np.where(valid)[0]
            best_local = int(np.argmin(t[cand_idx]))
            bi = cand_idx[best_local]
            hit[r_i] = True
            hit_dist[r_i] = t[bi]
            hit_pos[r_i] = ro + rd * t[bi]
            hit_normal[r_i] = tri_n[bi]
    return {"hit": hit, "distance": hit_dist, "position": hit_pos, "normal": hit_normal}


# ---------------------------------------------------------------------------
# Mesh / Curve / Instance Geometry Nodes (08.16 - 08.32)
# ---------------------------------------------------------------------------


def _bmesh_to_manifold(bm: BMesh):
    import manifold3d

    tri = bm.to_triangles()
    vp = np.asarray(tri["verts"], dtype=np.float32)
    tv = np.asarray(tri["triangles"], dtype=np.uint32)
    # Weld duplicate vertices for watertight manifold boolean
    uniq, inv = np.unique(np.round(vp, 5), axis=0, return_inverse=True)
    vp_clean = uniq.astype(np.float32)
    tv_clean = inv[tv].astype(np.uint32)
    mesh = manifold3d.Mesh(vert_properties=vp_clean, tri_verts=tv_clean)
    return manifold3d.Manifold(mesh)


def _manifold_to_bmesh(mf, name: str = "bool") -> BMesh:
    out = mf.to_mesh()
    verts = out.vert_properties[:, :3].tolist()
    faces = out.tri_verts.tolist()
    return BMesh.from_indexed(verts, faces, name=name)


def _mesh_boolean(a: BMesh, b: BMesh, op: str = "union") -> BMesh:
    """08.17: Exact CSG boolean via native manifold3d."""
    ma = _bmesh_to_manifold(a)
    mb = _bmesh_to_manifold(b)
    k = op.lower()
    if k == "union":
        res = ma + mb
    elif k == "difference":
        res = ma - mb
    elif k == "intersect":
        res = ma ^ mb
    else:
        raise Agent3DError("E_INVALID_ARGUMENT", f"Unknown boolean op: {op!r}")
    return _manifold_to_bmesh(res, name=a.name)


def _dual_mesh(bm: BMesh) -> BMesh:
    """08.21: Build dual mesh (one vertex per primal face, one polygon per interior primal vertex)."""
    out = BMesh(name=f"{bm.name}_dual")
    f_verts = {f.uid: out.add_vert(f.center) for f in bm.faces}
    for v in bm.verts:
        inc_faces = v.link_faces
        if len(inc_faces) < 3 or any(e.is_boundary for e in v.link_edges):
            continue
        # Order face centers radially around vertex normal
        nrm = v.normal
        ref = np.array([1.0, 0.0, 0.0]) if abs(nrm[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        u = _normalize(np.cross(nrm, ref))
        w = np.cross(nrm, u)
        scored = []
        for f in inc_faces:
            rel = f.center - v.co
            ang = math.atan2(float(np.dot(rel, w)), float(np.dot(rel, u)))
            scored.append((ang, f_verts[f.uid]))
        scored.sort(key=lambda item: item[0])
        out.add_face([dv for _, dv in scored])
    out.recalc_normals()
    return out


def _join_geometry(items: list[GeometrySet]) -> GeometrySet:
    """Join multiple GeometrySets cleanly across mesh, points, and instances."""
    out_bm: BMesh | None = None
    pts_list: list[np.ndarray] = []
    inst_list: list[InstanceSet] = []
    curve: CurveGeo | None = None

    for g in items:
        if g.mesh is not None:
            if out_bm is None:
                out_bm = BMesh.from_dict(g.mesh.to_dict())
            else:
                vmap = {v.uid: out_bm.add_vert(v.co) for v in g.mesh.verts}
                for f in g.mesh.faces:
                    out_bm.add_face([vmap[v.uid] for v in f.verts], material_name=f.material_name, uvs=[lp.uv for lp in f.loops])
        if g.points is not None and len(g.points.positions) > 0:
            pts_list.append(g.points.positions)
        if g.instances is not None and len(g.instances) > 0:
            inst_list.append(g.instances)
        if g.curve is not None and curve is None:
            curve = g.curve.copy()

    merged_pts = PointsGeo(np.vstack(pts_list)) if pts_list else None
    merged_inst: InstanceSet | None = None
    if inst_list:
        pos_all = np.vstack([ins.positions for ins in inst_list])
        rot_all = np.vstack([ins.rotations for ins in inst_list])
        scl_all = np.vstack([ins.scales for ins in inst_list])
        protos: list[GeometrySet] = []
        idx_all = []
        offset = 0
        for ins in inst_list:
            protos.extend(ins.prototypes)
            idx_all.append(ins.prototype_indices + offset)
            offset += len(ins.prototypes)
        merged_inst = InstanceSet(pos_all, rot_all, scl_all, np.concatenate(idx_all), protos)
    return GeometrySet(mesh=out_bm, curve=curve, points=merged_pts, instances=merged_inst)


def _realize_instances_into(bm: BMesh, inst: InstanceSet, parent_mat: np.ndarray | None = None, max_realize: int = 10000) -> int:
    """08.31: Recursively realize (possibly nested) InstanceSet into a single BMesh."""
    if len(inst) > max_realize:
        raise Agent3DError("E_INVALID_ARGUMENT", f"Refusing to realize {len(inst)} instances (limit={max_realize})")
    pm = parent_mat if parent_mat is not None else np.eye(4, dtype=np.float64)
    realized = 0
    for i in range(len(inst)):
        proto = inst.prototypes[int(inst.prototype_indices[i])]
        m_local = matrix_op("compose", inst.positions[i], rotation_deg=inst.rotations[i], scale=inst.scales[i])
        mw = pm @ m_local
        if proto.mesh is not None:
            vmap = {}
            for v in proto.mesh.verts:
                wp = (mw @ np.array([v.co[0], v.co[1], v.co[2], 1.0]))[:3]
                vmap[v.uid] = bm.add_vert(wp)
            for f in proto.mesh.faces:
                bm.add_face([vmap[v.uid] for v in f.verts], material_name=f.material_name, uvs=[lp.uv for lp in f.loops])
            realized += 1
        if proto.instances is not None and len(proto.instances) > 0:
            realized += _realize_instances_into(bm, proto.instances, mw, max_realize=max_realize)
    return realized


def _resample_curve(curve: CurveGeo, count: int) -> CurveGeo:
    """08.26: Uniform arc-length resampling of a CurveGeo."""
    count = max(2, int(count))
    pts = np.vstack([curve.points, curve.points[:1]]) if curve.closed else curve.points
    if len(pts) < 2:
        return curve.copy()
    segs = np.linalg.norm(pts[1:] - pts[:-1], axis=1)
    cum = np.concatenate([[0.0], np.cumsum(segs)])
    total = float(cum[-1])
    if total < 1e-12:
        return curve.copy()
    targets = np.linspace(0.0, total, count, endpoint=not curve.closed)
    xs = np.interp(targets, cum, pts[:, 0])
    ys = np.interp(targets, cum, pts[:, 1])
    zs = np.interp(targets, cum, pts[:, 2])
    return CurveGeo(np.column_stack([xs, ys, zs]), closed=curve.closed)


def _trim_curve(curve: CurveGeo, start: float = 0.0, end: float = 1.0) -> CurveGeo:
    """08.27: Trim a curve to normalized arc-length range [start, end]."""
    s = max(0.0, min(1.0, float(start)))
    e = max(s, min(1.0, float(end)))
    pts = np.vstack([curve.points, curve.points[:1]]) if curve.closed else curve.points
    segs = np.linalg.norm(pts[1:] - pts[:-1], axis=1)
    cum = np.concatenate([[0.0], np.cumsum(segs)])
    total = float(cum[-1])
    if total < 1e-12:
        return curve.copy()
    d0, d1 = s * total, e * total
    inner = pts[(cum > d0) & (cum < d1)]
    p0 = np.array([np.interp(d0, cum, pts[:, c]) for c in range(3)])
    p1 = np.array([np.interp(d1, cum, pts[:, c]) for c in range(3)])
    new_pts = np.vstack([p0, inner, p1]) if len(inner) > 0 else np.vstack([p0, p1])
    return CurveGeo(new_pts, closed=False)


def _fillet_curve(curve: CurveGeo, radius: float = 0.1, segments: int = 3) -> CurveGeo:
    """08.28: Round sharp interior corners of a polyline curve."""
    pts = curve.points
    n = len(pts)
    if n < 3 or radius <= 0:
        return curve.copy()
    segs = max(1, int(segments))
    out: list[np.ndarray] = [pts[0]]
    for i in range(1, n - 1):
        p_prev, p_cur, p_next = pts[i - 1], pts[i], pts[i + 1]
        v1 = p_prev - p_cur
        v2 = p_next - p_cur
        l1, l2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
        if l1 < 1e-9 or l2 < 1e-9:
            out.append(p_cur)
            continue
        r = min(float(radius), l1 * 0.45, l2 * 0.45)
        a = p_cur + (v1 / l1) * r
        b = p_cur + (v2 / l2) * r
        for k in range(segs + 1):
            t = k / segs
            # Quadratic Bézier corner fillet
            pt = ((1 - t) ** 2) * a + 2 * (1 - t) * t * p_cur + (t**2) * b
            out.append(pt)
    out.append(pts[-1])
    return CurveGeo(np.array(out, dtype=np.float64), closed=curve.closed)


# ---------------------------------------------------------------------------
# Node Groups & Graph Evaluator (08.33 - 08.40)
# ---------------------------------------------------------------------------


@dataclass
class GeoNodeGroup:
    """08.33 & 08.34: Reusable Node Group with explicit input/output interfaces."""

    name: str
    inputs: list[dict[str, Any]]
    outputs: list[dict[str, Any]]
    nodes: dict[str, dict[str, Any]]
    output_node: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "inputs": deepcopy(self.inputs),
            "outputs": deepcopy(self.outputs),
            "nodes": deepcopy(self.nodes),
            "output_node": self.output_node,
        }


class GeoNodeGraph:
    """Geometry Nodes 2.0 DAG evaluator with caching, inspection, groups, and zones."""

    def __init__(self, name: str = "GeoGraph", *, node_groups: dict[str, GeoNodeGroup] | None = None) -> None:
        self.name = name
        self.nodes: dict[str, dict[str, Any]] = {}
        self.node_groups: dict[str, GeoNodeGroup] = dict(node_groups or {})
        self.node_cache: dict[str, dict[str, Any]] = {}
        self.sim_states: dict[str, Any] = {}
        self.last_outputs: dict[str, Any] = {}
        self.cache_hits = 0
        self.cache_misses = 0

    def add_node(self, node_id: str, node_type: str, **params: Any) -> str:
        if len(self.nodes) >= GN2_LIMITS["max_nodes"] and node_id not in self.nodes:
            raise Agent3DError("E_INVALID_ARGUMENT", f"Node limit exceeded ({GN2_LIMITS['max_nodes']})")
        self.nodes[node_id] = {"type": node_type, **params}
        return node_id

    def update_node(self, node_id: str, **params: Any) -> None:
        if node_id not in self.nodes:
            raise Agent3DError("E_OBJECT_NOT_FOUND", f"Node not found: {node_id!r}")
        self.nodes[node_id].update(params)

    def inspect_node(self, node_id: str) -> dict[str, Any]:
        """08.40: Inspect intermediate evaluated output of any node."""
        if node_id not in self.last_outputs:
            raise Agent3DError("E_OBJECT_NOT_FOUND", f"Node {node_id!r} has no evaluated output yet")
        val = self.last_outputs[node_id]
        if isinstance(val, GeometrySet):
            return {
                "node_id": node_id,
                "type": self.nodes.get(node_id, {}).get("type"),
                "points": val.count("point"),
                "edges": val.count("edge"),
                "faces": val.count("face"),
                "instances": val.count("instance"),
                "total_nested_instances": val.instances.total_nested_count() if val.instances is not None else 0,
                "attributes": sorted(f"{d}:{n}" for d, n in val.attributes),
            }
        return {"node_id": node_id, "value_type": type(val).__name__}

    def reset_simulation(self, node_id: str | None = None) -> None:
        if node_id is None:
            self.sim_states.clear()
        else:
            self.sim_states.pop(node_id, None)

    def _deps(self, spec: dict[str, Any]) -> list[str]:
        deps: list[str] = []
        for k, v in spec.items():
            if k == "type":
                continue
            if isinstance(v, str) and v.startswith("@"):
                ref = v[1:].split(".", 1)[0]
                if ref in self.nodes:
                    deps.append(ref)
            elif isinstance(v, list):
                for item in v:
                    if isinstance(item, str) and item.startswith("@"):
                        ref = item[1:].split(".", 1)[0]
                        if ref in self.nodes:
                            deps.append(ref)
        return deps

    def _topo_order(self, root_id: str) -> list[str]:
        order: list[str] = []
        state: dict[str, int] = {}

        def _visit(nid: str) -> None:
            st = state.get(nid, 0)
            if st == 1:
                raise Agent3DError("E_INVALID_ARGUMENT", f"Cycle detected at node {nid!r}")
            if st == 2:
                return
            state[nid] = 1
            for d in self._deps(self.nodes[nid]):
                _visit(d)
            state[nid] = 2
            order.append(nid)

        _visit(root_id)
        return order

    def _resolve_val(self, val: Any, env: dict[str, Any]) -> Any:
        if isinstance(val, str) and val.startswith("@"):
            ref = val[1:]
            if ref in env:
                return env[ref]
            raise Agent3DError("E_OBJECT_NOT_FOUND", f"Unresolved node reference: {val!r}")
        if isinstance(val, list):
            return [self._resolve_val(x, env) for x in val]
        return val

    def _exec_node(self, node_id: str, spec: dict[str, Any], env: dict[str, Any], frame: int) -> Any:
        ntype = str(spec["type"]).lower()
        r = lambda k, default=None: self._resolve_val(spec.get(k, default), env)  # noqa: E731

        if ntype == "group_input":
            return env.get("__inputs__", {}).get(spec.get("name"), spec.get("default"))

        if ntype == "mesh_cube":
            sz = tuple(float(x) for x in r("size", (1.0, 1.0, 1.0)))
            ctr = tuple(float(x) for x in r("center", (0.0, 0.0, 0.0)))
            return GeometrySet(mesh=BMesh.create_cube(size=sz, center=ctr, name=node_id))

        if ntype == "mesh_grid":
            return GeometrySet(
                mesh=BMesh.create_grid(
                    nx=int(r("nx", 4)),
                    ny=int(r("ny", 4)),
                    size_x=float(r("size_x", 2.0)),
                    size_y=float(r("size_y", 2.0)),
                    name=node_id,
                )
            )

        if ntype == "curve_line":
            p0 = np.asarray(r("start", [0.0, 0.0, 0.0]), dtype=np.float64)
            p1 = np.asarray(r("end", [1.0, 0.0, 0.0]), dtype=np.float64)
            cnt = max(2, int(r("count", 2)))
            pts = np.linspace(p0, p1, cnt)
            return GeometrySet(curve=CurveGeo(pts, closed=False))

        if ntype == "curve_circle":
            rad = float(r("radius", 1.0))
            res = max(3, int(r("resolution", 16)))
            ang = np.linspace(0.0, 2.0 * np.pi, res, endpoint=False)
            pts = np.column_stack([np.cos(ang) * rad, np.sin(ang) * rad, np.zeros(res)])
            return GeometrySet(curve=CurveGeo(pts, closed=True))

        if ntype == "points_grid":
            nx, ny, nz = int(r("nx", 10)), int(r("ny", 10)), int(r("nz", 1))
            sx, sy, sz = float(r("spacing", 1.0)), float(r("spacing_y", r("spacing", 1.0))), float(r("spacing_z", r("spacing", 1.0)))
            xs = np.arange(nx, dtype=np.float32) * sx
            ys = np.arange(ny, dtype=np.float32) * sy
            zs = np.arange(nz, dtype=np.float32) * sz
            gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
            pos = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
            return GeometrySet(points=PointsGeo(positions=pos))

        if ntype == "distribute_points":
            geo: GeometrySet = r("geometry")
            count = int(r("count", 100))
            seed = int(r("seed", 0))
            rng = np.random.default_rng(seed)
            src = geo.positions("point")
            lo, hi = src.min(axis=0), src.max(axis=0)
            pos = rng.uniform(lo, hi, size=(count, 3)).astype(np.float32)
            return GeometrySet(points=PointsGeo(positions=pos))

        if ntype == "store_named_attribute":
            geo = r("geometry").copy()
            geo.set_attribute(str(r("name")), str(r("domain", "point")), r("value"))
            return geo

        if ntype == "capture_attribute":
            geo = r("geometry").copy()
            geo.set_attribute(str(r("name", f"__cap_{node_id}")), str(r("domain", "point")), r("value"))
            return geo

        if ntype == "named_attribute":
            geo = r("geometry")
            return geo.get_attribute(str(r("name")), str(r("domain", "point")))

        if ntype == "attribute_transfer":
            src_geo: GeometrySet = r("source")
            dst_geo: GeometrySet = r("target").copy()
            aname = str(r("name"))
            dom = str(r("domain", "point"))
            res = sample_nearest(src_geo, dst_geo.positions(dom), attribute=aname, domain=dom)
            dst_geo.set_attribute(aname, dom, res["value"])
            return dst_geo

        if ntype == "extrude_mesh":
            geo = r("geometry").copy()
            if geo.mesh is not None:
                geo.mesh.extrude_individual_faces(list(geo.mesh.faces), offset=float(r("offset", 0.2)))
            return geo

        if ntype == "mesh_boolean":
            ga: GeometrySet = r("a")
            gb: GeometrySet = r("b")
            return GeometrySet(mesh=_mesh_boolean(ga.mesh, gb.mesh, op=str(r("op", "union"))))

        if ntype == "delete_geometry":
            geo = r("geometry").copy()
            mask = np.asarray(r("selection"), dtype=bool)
            dom = str(r("domain", "face"))
            if geo.mesh is not None and dom == "face":
                for f, keep in zip(list(geo.mesh.faces), mask):
                    if keep:
                        geo.mesh.remove_face(f)
            elif geo.points is not None and dom == "point":
                geo.points = PointsGeo(positions=geo.points.positions[~mask], ids=geo.points.ids[~mask])
            return geo

        if ntype == "separate_geometry":
            geo = r("geometry").copy()
            mask = np.asarray(r("selection"), dtype=bool)
            if geo.mesh is not None:
                sel_faces = [f for f, flag in zip(list(geo.mesh.faces), mask) if flag]
                part = geo.mesh.separate_faces(sel_faces)
                return GeometrySet(mesh=part)
            if geo.points is not None:
                return GeometrySet(points=PointsGeo(positions=geo.points.positions[mask], ids=geo.points.ids[mask]))
            return geo

        if ntype == "merge_by_distance":
            geo = r("geometry").copy()
            if geo.mesh is not None:
                geo.mesh.merge_by_distance(float(r("distance", 1e-4)))
            return geo

        if ntype == "dual_mesh":
            geo = r("geometry")
            return GeometrySet(mesh=_dual_mesh(geo.mesh))

        if ntype == "triangulate":
            geo = r("geometry")
            tri = geo.mesh.to_triangles()
            return GeometrySet(mesh=BMesh.from_indexed(tri["verts"], tri["triangles"], name=geo.mesh.name))

        if ntype == "scale_elements":
            geo = r("geometry").copy()
            factor = float(r("scale", 0.5))
            if geo.mesh is not None:
                for f in geo.mesh.faces:
                    c = f.center
                    for v in f.verts:
                        v.co = c + (v.co - c) * factor
            return geo

        if ntype == "mesh_to_curve":
            geo = r("geometry")
            pts = np.array([v.co for v in geo.mesh.verts], dtype=np.float64) if geo.mesh is not None else np.zeros((0, 3))
            return GeometrySet(curve=CurveGeo(pts, closed=False))

        if ntype == "curve_to_points":
            geo = r("geometry")
            c = geo.curve
            return GeometrySet(points=PointsGeo(positions=c.points.astype(np.float32), normals=c.tangents.astype(np.float32)))

        if ntype == "resample_curve":
            geo = r("geometry")
            return GeometrySet(curve=_resample_curve(geo.curve, int(r("count", 16))))

        if ntype == "trim_curve":
            geo = r("geometry")
            return GeometrySet(curve=_trim_curve(geo.curve, float(r("start", 0.0)), float(r("end", 1.0))))

        if ntype == "fillet_curve":
            geo = r("geometry")
            return GeometrySet(curve=_fillet_curve(geo.curve, float(r("radius", 0.1)), int(r("segments", 3))))

        if ntype == "convex_hull":
            geo = r("geometry")
            pts = geo.positions("point")
            hull = ConvexHull(pts)
            return GeometrySet(mesh=BMesh.from_indexed(pts, hull.simplices.tolist(), name=f"{node_id}_hull"))

        if ntype == "bounding_box":
            geo = r("geometry")
            pts = geo.positions("point")
            lo, hi = pts.min(axis=0), pts.max(axis=0)
            sz = np.maximum(hi - lo, 1e-6)
            ctr = 0.5 * (lo + hi)
            return GeometrySet(mesh=BMesh.create_cube(size=tuple(sz.tolist()), center=tuple(ctr.tolist()), name=f"{node_id}_bbox"))

        if ntype == "instance_on_points":
            pts_geo: GeometrySet = r("points")
            inst_geo: GeometrySet = r("instance")
            pos = pts_geo.positions("point").astype(np.float32)
            n = len(pos)
            rot = np.asarray(r("rotation", np.zeros((n, 3), dtype=np.float32)), dtype=np.float32)
            if rot.ndim == 1:
                rot = np.broadcast_to(rot, (n, 3)).copy()
            scl = r("scale", 1.0)
            if np.isscalar(scl):
                scl_arr = np.full((n, 3), float(scl), dtype=np.float32)
            else:
                scl_arr = np.asarray(scl, dtype=np.float32)
                if scl_arr.ndim == 1:
                    scl_arr = np.broadcast_to(scl_arr, (n, 3)).copy()
            proto_idx = np.zeros(n, dtype=np.int32)
            return GeometrySet(instances=InstanceSet(pos, rot, scl_arr, proto_idx, [inst_geo]))

        if ntype == "realize_instances":
            geo = r("geometry")
            out_bm = BMesh.from_dict(geo.mesh.to_dict()) if geo.mesh is not None else BMesh(name=node_id)
            if geo.instances is not None:
                _realize_instances_into(out_bm, geo.instances, max_realize=int(r("max_realize", 50000)))
            return GeometrySet(mesh=out_bm)

        if ntype == "join_geometry":
            return _join_geometry(list(r("geometries", [])))

        if ntype == "transform_geometry":
            geo = r("geometry").copy()
            offset = np.asarray(r("translation", [0.0, 0.0, 0.0]), dtype=np.float64)
            rot_d = r("rotation", [0.0, 0.0, 0.0])
            scl = np.asarray(r("scale", [1.0, 1.0, 1.0]), dtype=np.float64)
            m = matrix_op("compose", offset, rotation_deg=rot_d, scale=scl)
            if geo.mesh is not None:
                for v in geo.mesh.verts:
                    v.co = (m @ np.array([v.co[0], v.co[1], v.co[2], 1.0]))[:3]
            if geo.points is not None:
                ones = np.ones((len(geo.points.positions), 1), dtype=np.float64)
                geo.points.positions = ((np.hstack([geo.points.positions, ones]) @ m.T)[:, :3]).astype(np.float32)
            if geo.curve is not None:
                ones = np.ones((len(geo.curve.points), 1), dtype=np.float64)
                geo.curve.points = (np.hstack([geo.curve.points, ones]) @ m.T)[:, :3]
            return geo

        if ntype == "set_position":
            geo = r("geometry").copy()
            offset = np.asarray(r("offset", [0.0, 0.0, 0.0]), dtype=np.float64)
            if geo.mesh is not None:
                for v in geo.mesh.verts:
                    v.co = v.co + offset
            elif geo.points is not None:
                geo.points.positions = (geo.points.positions + offset).astype(np.float32)
            return geo

        if ntype == "switch":
            return r("true") if bool(r("switch", False)) else r("false")

        if ntype == "index_switch":
            idx = int(r("index", 0))
            items = r("items", [])
            return items[max(0, min(len(items) - 1, idx))]

        if ntype == "repeat_zone":
            # 08.35: Iteratively apply a body callable or delta transform `iterations` times
            iters = min(GN2_LIMITS["max_repeat_iterations"], max(0, int(r("iterations", 1))))
            geo = r("geometry").copy()
            body: Callable[[GeometrySet, int], GeometrySet] | None = spec.get("body")
            step_offset = np.asarray(r("step_offset", [0.0, 0.0, 0.0]), dtype=np.float64)
            for i in range(iters):
                if body is not None:
                    geo = body(geo, i)
                elif geo.mesh is not None and np.any(step_offset):
                    for v in geo.mesh.verts:
                        v.co = v.co + step_offset
                elif geo.points is not None and np.any(step_offset):
                    geo.points.positions = (geo.points.positions + step_offset).astype(np.float32)
            return geo

        if ntype == "simulation_zone":
            # 08.36: Persistent state across frames
            prev = self.sim_states.get(node_id)
            geo = prev.copy() if isinstance(prev, GeometrySet) else r("geometry").copy()
            step_fn: Callable[[GeometrySet, int], GeometrySet] | None = spec.get("step")
            vel = np.asarray(r("velocity", [0.0, 0.0, 0.0]), dtype=np.float64)
            if frame > 0:
                if step_fn is not None:
                    geo = step_fn(geo, frame)
                elif geo.points is not None and np.any(vel):
                    geo.points.positions = (geo.points.positions + vel).astype(np.float32)
                elif geo.mesh is not None and np.any(vel):
                    for v in geo.mesh.verts:
                        v.co = v.co + vel
            self.sim_states[node_id] = geo.copy()
            return geo

        if ntype == "for_each_element":
            # 08.37: Apply a per-element transform/callable across faces or points
            geo = r("geometry").copy()
            fn: Callable[[Any, int], Any] | None = spec.get("fn")
            dom = str(r("domain", "face"))
            if geo.mesh is not None and dom == "face":
                for idx, f in enumerate(geo.mesh.faces):
                    if fn is not None:
                        fn(f, idx)
            elif geo.points is not None and dom == "point":
                for idx in range(len(geo.points.positions)):
                    if fn is not None:
                        geo.points.positions[idx] = np.asarray(fn(geo.points.positions[idx], idx), dtype=np.float32)
            return geo

        if ntype == "group":
            gname = str(spec["group"])
            grp = self.node_groups.get(gname)
            if grp is None:
                raise Agent3DError("E_OBJECT_NOT_FOUND", f"GeoNodeGroup not found: {gname!r}")
            sub = GeoNodeGraph(name=gname, node_groups=self.node_groups)
            sub.nodes = deepcopy(grp.nodes)
            sub_inputs = {inp["name"]: r(inp["name"], inp.get("default")) for inp in grp.inputs}
            return sub.evaluate(grp.output_node, inputs=sub_inputs, frame=frame)

        raise Agent3DError("E_INVALID_ARGUMENT", f"Unknown GN2 node type: {ntype!r}")

    def evaluate(
        self,
        output_node: str,
        *,
        inputs: dict[str, Any] | None = None,
        frame: int = 0,
    ) -> Any:
        """Evaluate DAG to ``output_node`` using per-node signature caching (08.39)."""
        if output_node not in self.nodes:
            raise Agent3DError("E_OBJECT_NOT_FOUND", f"Output node not found: {output_node!r}")
        order = self._topo_order(output_node)
        env: dict[str, Any] = {"__inputs__": dict(inputs or {})}

        for nid in order:
            spec = self.nodes[nid]
            ntype = str(spec["type"]).lower()
            cacheable = ntype not in ("simulation_zone", "repeat_zone", "for_each_element") and not any(
                callable(v) for v in spec.values()
            )
            dep_sigs = {d: self.node_cache[d]["sig"] for d in self._deps(spec) if d in self.node_cache}
            sig_src = {
                "spec": {k: (v if isinstance(v, (str, int, float, bool, type(None), list, dict)) else type(v).__name__) for k, v in spec.items()},
                "deps": dep_sigs,
                "frame": frame if ntype == "simulation_zone" else 0,
            }
            sig = hashlib.sha256(json.dumps(sig_src, sort_keys=True, default=str).encode("utf-8")).hexdigest()
            cached = self.node_cache.get(nid)
            if cacheable and cached is not None and cached["sig"] == sig:
                env[nid] = cached["value"]
                self.cache_hits += 1
            else:
                val = self._exec_node(nid, spec, env, frame=frame)
                env[nid] = val
                self.node_cache[nid] = {"sig": sig, "value": val}
                self.cache_misses += 1
            self.last_outputs[nid] = env[nid]
        return env[output_node]
