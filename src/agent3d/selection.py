"""Semantic, geometric, spatial, image-based, and topology-resilient selection engine.

Implements Section 27 (27.01 - 27.11) for both BMesh elements and Scene objects.
"""

from __future__ import annotations

import fnmatch
import math
from collections import defaultdict
from typing import Any, Iterable

import numpy as np

from agent3d.bmesh import BMEdge, BMFace, BMesh, BMVert, FaceSelection, _normalize, _vec3


def _ray_triangle_intersect(
    origin: np.ndarray,
    direction: np.ndarray,
    v0: np.ndarray,
    v1: np.ndarray,
    v2: np.ndarray,
    eps: float = 1e-8,
) -> float | None:
    """Möller–Trumbore ray-triangle intersection. Returns hit distance t > eps or None."""
    e1 = v1 - v0
    e2 = v2 - v0
    h = np.cross(direction, e2)
    a = float(np.dot(e1, h))
    if -eps < a < eps:
        return None
    f = 1.0 / a
    s = origin - v0
    u = f * float(np.dot(s, h))
    if u < -eps or u > 1.0 + eps:
        return None
    q = np.cross(s, e1)
    v = f * float(np.dot(direction, q))
    if v < -eps or u + v > 1.0 + eps:
        return None
    t = f * float(np.dot(e2, q))
    return t if t > eps else None


def _camera_ray(camera: dict[str, Any], x: float, y: float, size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Compute world-space pinhole ray (origin, unit_dir) for pixel (x, y) in top-left image coords."""
    w, h = int(size[0]), int(size[1])
    eye = _vec3(camera.get("at", [2.0, -2.0, 1.5]))
    look = _vec3(camera.get("look", [0.0, 0.0, 0.0]))
    fov_deg = float(camera.get("fov", 45.0))
    fwd = _normalize(look - eye)
    up_ref = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(fwd, up_ref))) > 0.999:
        up_ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    right = _normalize(np.cross(fwd, up_ref))
    up = np.cross(right, fwd)
    tan_half = math.tan(math.radians(fov_deg) * 0.5)
    aspect = w / max(1, h)
    ndc_x = (2.0 * ((x + 0.5) / w) - 1.0) * aspect * tan_half
    ndc_y = (1.0 - 2.0 * ((y + 0.5) / h)) * tan_half
    direction = _normalize(fwd + right * ndc_x + up * ndc_y)
    return eye, direction


def _project_point(camera: dict[str, Any], pt: np.ndarray, size: tuple[int, int]) -> tuple[float, float, float] | None:
    """Project 3D point into pixel coordinates (px, py, depth). Returns None if behind camera."""
    w, h = int(size[0]), int(size[1])
    eye = _vec3(camera.get("at", [2.0, -2.0, 1.5]))
    look = _vec3(camera.get("look", [0.0, 0.0, 0.0]))
    fov_deg = float(camera.get("fov", 45.0))
    fwd = _normalize(look - eye)
    up_ref = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(fwd, up_ref))) > 0.999:
        up_ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    right = _normalize(np.cross(fwd, up_ref))
    up = np.cross(right, fwd)
    rel = pt - eye
    depth = float(np.dot(rel, fwd))
    if depth <= 1e-6:
        return None
    tan_half = math.tan(math.radians(fov_deg) * 0.5)
    aspect = w / max(1, h)
    nx = float(np.dot(rel, right)) / (depth * aspect * tan_half)
    ny = float(np.dot(rel, up)) / (depth * tan_half)
    px = (nx + 1.0) * 0.5 * w
    py = (1.0 - ny) * 0.5 * h
    return (px, py, depth)


def _mesh_raycast_face(mesh: BMesh, origin: np.ndarray, direction: np.ndarray) -> tuple[BMFace, float] | None:
    """Find the closest BMFace hit by a ray."""
    best_t = float("inf")
    best_f: BMFace | None = None
    for f in mesh.faces:
        vs = [v.co for v in f.verts]
        if len(vs) < 3:
            continue
        v0 = vs[0]
        for i in range(1, len(vs) - 1):
            t = _ray_triangle_intersect(origin, direction, v0, vs[i], vs[i + 1])
            if t is not None and t < best_t:
                best_t = t
                best_f = f
    if best_f is None:
        return None
    return (best_f, best_t)


def _face_signature(f: BMFace) -> tuple[int, float, float, float]:
    """Geometric signature (vert_count, area, perimeter, aspect_ratio) for similarity & pattern matching."""
    vs = [v.co for v in f.verts]
    n = len(vs)
    lengths = [float(np.linalg.norm(vs[(i + 1) % n] - vs[i])) for i in range(n)]
    perim = sum(lengths)
    aspect = max(lengths) / max(min(lengths), 1e-9) if lengths else 1.0
    return (n, f.area, perim, aspect)


def select_mesh_faces(
    mesh: BMesh,
    *,
    normal: Iterable[float] | None = None,
    orientation: str | None = None,
    angle_deg: float = 20.0,
    height: tuple[float, float] | None = None,
    area_gt: float | None = None,
    area_lt: float | None = None,
    material: str | None = None,
    near: Iterable[float] | None = None,
    radius: float | None = None,
    inside_bounds: tuple[Iterable[float], Iterable[float]] | None = None,
    facing: Iterable[float] | None = None,
    exclude_facing: Iterable[float] | None = None,
    facing_angle_deg: float = 45.0,
    quads_only: bool = False,
    ngons_only: bool = False,
    predicate=None,
) -> FaceSelection:
    """27.01 & 27.02: Geometric + spatial face selection on a BMesh."""
    base = mesh.faces.select(
        normal=normal,
        orientation=orientation,
        angle_deg=angle_deg,
        height=height,
        area_gt=area_gt,
        area_lt=area_lt,
        material=material,
        quads_only=quads_only,
        ngons_only=ngons_only,
        predicate=predicate,
    )
    cos_face = math.cos(math.radians(float(facing_angle_deg)))
    near_pt = _vec3(near) if near is not None else None
    face_pt = _vec3(facing) if facing is not None else None
    excl_pt = _vec3(exclude_facing) if exclude_facing is not None else None
    lo_b, hi_b = (_vec3(inside_bounds[0]), _vec3(inside_bounds[1])) if inside_bounds is not None else (None, None)

    out: list[BMFace] = []
    for f in base:
        c = f.center
        if near_pt is not None and radius is not None:
            if float(np.linalg.norm(c - near_pt)) > float(radius) + 1e-9:
                continue
        if lo_b is not None and hi_b is not None:
            if np.any(c < lo_b - 1e-9) or np.any(c > hi_b + 1e-9):
                continue
        if face_pt is not None:
            to_pt = _normalize(face_pt - c)
            if float(np.dot(f.normal, to_pt)) < cos_face - 1e-9:
                continue
        if excl_pt is not None:
            to_excl = _normalize(excl_pt - c)
            if float(np.dot(f.normal, to_excl)) >= cos_face - 1e-9:
                continue
        out.append(f)
    return FaceSelection(mesh, out)


def select_by_pixel(mesh: BMesh, x: float, y: float, size: tuple[int, int], camera: dict[str, Any]) -> FaceSelection:
    """27.04: Select the face hit by a pinhole camera ray through pixel (x, y)."""
    origin, direction = _camera_ray(camera, x, y, size)
    hit = _mesh_raycast_face(mesh, origin, direction)
    return FaceSelection(mesh, [hit[0]] if hit is not None else [])


def select_by_mask(mesh: BMesh, mask: np.ndarray, size: tuple[int, int], camera: dict[str, Any]) -> FaceSelection:
    """27.05: Select faces whose projected centers fall inside a 2D boolean/uint8 mask."""
    arr = np.asarray(mask)
    mh, mw = arr.shape[:2]
    out: list[BMFace] = []
    for f in mesh.faces:
        proj = _project_point(camera, f.center, size)
        if proj is None:
            continue
        px, py, _ = proj
        ix, iy = int(round(px)), int(round(py))
        if 0 <= ix < mw and 0 <= iy < mh and bool(arr[iy, ix]):
            out.append(f)
    return FaceSelection(mesh, out)


def select_similar(mesh: BMesh, target: BMFace, *, tolerance: float = 0.05) -> FaceSelection:
    """27.06: Select faces with similar geometric signature (vertex count, area, perimeter, aspect)."""
    n0, a0, p0, r0 = _face_signature(target)
    tol = max(1e-6, float(tolerance))
    out: list[BMFace] = []
    for f in mesh.faces:
        n1, a1, p1, r1 = _face_signature(f)
        if n1 != n0:
            continue
        if abs(a1 - a0) / max(a0, 1e-9) > tol:
            continue
        if abs(p1 - p0) / max(p0, 1e-9) > tol:
            continue
        if abs(r1 - r0) / max(r0, 1e-9) > tol:
            continue
        out.append(f)
    return FaceSelection(mesh, out)


def select_symmetric(mesh: BMesh, elements: Iterable[BMFace | BMVert], *, axis: str = "x", origin: float = 0.0, tolerance: float = 1e-3) -> list[Any]:
    """27.07: Find symmetric counterpart elements across a plane perpendicular to x/y/z."""
    ax_idx = {"x": 0, "y": 1, "z": 2}.get(axis.lower())
    if ax_idx is None:
        raise ValueError(f"Axis must be 'x', 'y', or 'z', got {axis!r}")
    el_list = list(elements)
    if not el_list:
        return []
    tol = float(tolerance)
    out: list[Any] = []
    seen: set[int] = set()
    is_face = isinstance(el_list[0], BMFace)
    pool = list(mesh.faces) if is_face else list(mesh.verts)
    for el in el_list:
        pt = el.center.copy() if is_face else el.co.copy()
        pt[ax_idx] = 2.0 * float(origin) - pt[ax_idx]
        best = None
        best_d = tol
        for cand in pool:
            cpt = cand.center if is_face else cand.co
            d = float(np.linalg.norm(cpt - pt))
            if d <= best_d:
                best_d = d
                best = cand
        if best is not None and best.uid not in seen:
            seen.add(best.uid)
            out.append(best)
    return out


def find_repeating_patterns(mesh: BMesh, *, tolerance: float = 0.05, min_count: int = 2) -> list[dict[str, Any]]:
    """27.08: Cluster repeating geometric face structures by quantized signature."""
    tol = max(1e-4, float(tolerance))
    buckets: dict[tuple[int, int, int, int], list[BMFace]] = defaultdict(list)
    for f in mesh.faces:
        n, a, p, r = _face_signature(f)
        key = (n, int(round(a / tol)), int(round(p / tol)), int(round(r / tol)))
        buckets[key].append(f)
    groups = []
    for _k, flist in sorted(buckets.items(), key=lambda kv: -len(kv[1])):
        if len(flist) >= min_count:
            groups.append(
                {
                    "count": len(flist),
                    "vert_count": len(flist[0].verts),
                    "avg_area": round(float(np.mean([f.area for f in flist])), 6),
                    "face_uids": [f.uid for f in flist],
                }
            )
    return groups


def select_visibility(mesh: BMesh, camera: dict[str, Any], size: tuple[int, int] = (640, 480)) -> dict[str, FaceSelection]:
    """27.09: Partition mesh faces into camera-visible and occluded sets via raycasting."""
    eye = _vec3(camera.get("at", [2.0, -2.0, 1.5]))
    w, h = int(size[0]), int(size[1])
    visible: list[BMFace] = []
    occluded: list[BMFace] = []
    for f in mesh.faces:
        proj = _project_point(camera, f.center, (w, h))
        if proj is None or not (0 <= proj[0] <= w and 0 <= proj[1] <= h):
            occluded.append(f)
            continue
        to_f = f.center - eye
        dist = float(np.linalg.norm(to_f))
        if dist < 1e-8:
            occluded.append(f)
            continue
        ray_dir = to_f / dist
        # Backface check
        if float(np.dot(f.normal, ray_dir)) >= 0.0:
            occluded.append(f)
            continue
        hit = _mesh_raycast_face(mesh, eye, ray_dir)
        if hit is not None and (hit[0].uid == f.uid or abs(hit[1] - dist) < 1e-3):
            visible.append(f)
        else:
            occluded.append(f)
    return {"visible": FaceSelection(mesh, visible), "occluded": FaceSelection(mesh, occluded)}


# ---------------------------------------------------------------------------
# Named Saved Selections & Topology-Change Recovery (27.10, 27.11)
# ---------------------------------------------------------------------------


def save_mesh_selection(mesh: BMesh, name: str, faces: Iterable[BMFace]) -> dict[str, Any]:
    """27.10: Save a named face selection with geometric fingerprints for topology-change recovery."""
    flist = [f for f in faces if f.alive]
    entries = [
        {
            "uid": f.uid,
            "center": [round(float(x), 6) for x in f.center],
            "normal": [round(float(x), 6) for x in f.normal],
            "area": round(float(f.area), 6),
        }
        for f in flist
    ]
    mesh.saved_selections[name] = {"type": "face", "entries": entries}
    return {"name": name, "count": len(entries)}


def resolve_mesh_selection(mesh: BMesh, name: str, *, centroid_tolerance: float = 0.25) -> dict[str, Any]:
    """27.11: Recover a saved selection after topology edits, reporting exact, mapped, ambiguous, and missing items."""
    rec = mesh.saved_selections.get(name)
    if rec is None:
        raise ValueError(f"Saved selection not found: {name!r}")
    exact: list[int] = []
    mapped: list[int] = []
    ambiguous: list[dict[str, Any]] = []
    missing: list[int] = []
    resolved_faces: dict[int, BMFace] = {}

    for entry in rec.get("entries") or []:
        uid = int(entry["uid"])
        live = mesh.resolve_uid(uid)
        live_faces = [x for x in live if isinstance(x, BMFace) and x.alive]
        if len(live_faces) == 1 and live_faces[0].uid == uid:
            exact.append(uid)
            resolved_faces[uid] = live_faces[0]
        elif len(live_faces) == 1:
            mapped.append(live_faces[0].uid)
            resolved_faces[live_faces[0].uid] = live_faces[0]
        elif len(live_faces) > 1:
            # Topology split created multiple descendant faces -> report ambiguity explicitly
            for lf in live_faces:
                resolved_faces[lf.uid] = lf
            ambiguous.append(
                {
                    "original_uid": uid,
                    "reason": "split_into_multiple_descendants",
                    "candidates": [lf.uid for lf in live_faces],
                }
            )
        else:
            # Geometric fallback by centroid & normal proximity
            c0 = _vec3(entry["center"])
            n0 = _normalize(_vec3(entry["normal"]))
            cands = []
            for f in mesh.faces:
                d = float(np.linalg.norm(f.center - c0))
                if d <= centroid_tolerance and float(np.dot(f.normal, n0)) > 0.85:
                    cands.append((d, f))
            cands.sort(key=lambda x: x[0])
            if len(cands) == 1:
                mapped.append(cands[0][1].uid)
                resolved_faces[cands[0][1].uid] = cands[0][1]
            elif len(cands) > 1:
                resolved_faces[cands[0][1].uid] = cands[0][1]
                ambiguous.append(
                    {
                        "original_uid": uid,
                        "reason": "multiple_geometric_candidates",
                        "candidates": [f.uid for _, f in cands[:4]],
                    }
                )
            else:
                missing.append(uid)

    return {
        "name": name,
        "selection": FaceSelection(mesh, list(resolved_faces.values())),
        "resolved_uids": sorted(resolved_faces.keys()),
        "exact": exact,
        "mapped": mapped,
        "ambiguous": ambiguous,
        "missing": missing,
    }


# ---------------------------------------------------------------------------
# Scene-Level Semantic Selection (objects + faces across scene)
# ---------------------------------------------------------------------------


def select_scene_objects(
    doc: dict[str, Any],
    *,
    role: str | None = None,
    tags: Iterable[str] | None = None,
    group: str | None = None,
    name_pattern: str | None = None,
    height: tuple[float, float] | None = None,
    near: Iterable[float] | None = None,
    radius: float | None = None,
    material: str | None = None,
    exclude_facing: Iterable[float] | None = None,
    facing: Iterable[float] | None = None,
    facing_angle_deg: float = 45.0,
) -> list[str]:
    """27.01 - 27.03: Select object IDs in a scene document by semantic, geometric, and spatial criteria."""
    semantics = doc.get("semantics") or {}
    req_tags = set(tags or ())
    near_pt = _vec3(near) if near is not None else None
    face_pt = _vec3(facing) if facing is not None else None
    excl_pt = _vec3(exclude_facing) if exclude_facing is not None else None
    cos_face = math.cos(math.radians(float(facing_angle_deg)))

    all_objs: dict[str, dict[str, Any]] = {}
    all_objs.update(doc.get("objects") or {})
    all_objs.update(doc.get("imports") or {})

    matched: list[str] = []
    for oid, item in sorted(all_objs.items()):
        if not isinstance(item, dict):
            continue
        sem = semantics.get(oid) or {}
        if role is not None and sem.get("role") != role:
            continue
        if req_tags and not req_tags.issubset(set(sem.get("tags") or ())):
            continue
        if group is not None and item.get("group") != group:
            continue
        if name_pattern is not None and not fnmatch.fnmatch(oid, name_pattern):
            continue
        pos = _vec3(item.get("at") or [0.0, 0.0, 0.0])
        if height is not None and not (height[0] - 1e-9 <= pos[2] <= height[1] + 1e-9):
            continue
        if near_pt is not None and radius is not None:
            if float(np.linalg.norm(pos - near_pt)) > float(radius) + 1e-9:
                continue
        if material is not None:
            m = item.get("material")
            m_preset = m.get("preset") if isinstance(m, dict) else m
            if m_preset != material:
                continue
        # Facing vector from explicit object normal/facing or local -Y rotated by Z yaw
        obj_fwd = item.get("facing")
        if obj_fwd is not None:
            fwd_v = _normalize(_vec3(obj_fwd))
        else:
            rot = item.get("rotate") or [0.0, 0.0, 0.0]
            yaw = math.radians(float(rot[2]) if len(rot) >= 3 else 0.0)
            fwd_v = np.array([math.sin(yaw), -math.cos(yaw), 0.0], dtype=np.float64)
        if face_pt is not None:
            if float(np.dot(fwd_v, _normalize(face_pt - pos))) < cos_face - 1e-9:
                continue
        if excl_pt is not None:
            if float(np.dot(fwd_v, _normalize(excl_pt - pos))) >= cos_face - 1e-9:
                continue
        matched.append(oid)
    return matched
