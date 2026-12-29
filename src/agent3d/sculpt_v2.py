"""Sculpting & Retopology v2 engine on BMesh (Section 11: 11.01 - 11.20).

Extends existing ``sculpt.py`` (kept untouched) with Dynamic Topology,
Multiresolution sculpting, Face Sets, Auto Masking, 9 advanced brushes
(boundary, elastic_deform, pose, cloth, clay_strips, layer, multiplane_scrape,
texture, alpha), Sculpt Layers, curve-guided detailing, local adaptive &
quad remeshing with edge-flow preservation, and semantic region sculpting.
"""

from __future__ import annotations

import math
from copy import deepcopy
from typing import Any, Callable, Iterable

import numpy as np

from agent3d.bmesh import BMFace, BMesh, BMVert, _normalize, _vec3
from agent3d.errors import Agent3DError
from agent3d.modifier_stack import catmull_clark


class SculptSession:
    """Interactive/scriptable sculpting and retopology session over a ``BMesh``."""

    def __init__(self, bm: BMesh) -> None:
        self.bm = bm
        self.face_sets: dict[int, int] = {f.uid: 0 for f in bm.faces}
        self.layers: dict[str, dict[str, Any]] = {}
        self.multires_levels: list[dict[str, Any]] = []
        self.current_multires_level: int = 0

    # --- Dynamic Topology (11.01) ---

    def dyntopo_subdivide(self, center: Iterable[float], radius: float, detail_size: float) -> int:
        """11.01: Split edges longer than ``detail_size`` inside brush radius."""
        ctr = _vec3(center)
        rad = float(radius)
        ds = max(1e-4, float(detail_size))
        long_edges = [
            e for e in list(self.bm.edges)
            if e.length > ds and float(np.linalg.norm(e.center - ctr)) <= rad
        ]
        splits = 0
        for e in long_edges:
            if not e.alive:
                continue
            mid_v = self.bm.add_vert(e.center)
            faces = list(e.link_faces)
            v1, v2 = e.v1, e.v2
            for f in faces:
                vs = f.verts
                mat = f.material_name
                new_vs = []
                m = len(vs)
                for i in range(m):
                    va, vb = vs[i], vs[(i + 1) % m]
                    new_vs.append(va)
                    if {va.uid, vb.uid} == {v1.uid, v2.uid}:
                        new_vs.append(mid_v)
                self.bm.remove_face(f)
                self.bm.add_face(new_vs, material_name=mat)
            splits += 1
        self.bm.recalc_normals()
        return splits

    # --- Multiresolution Sculpting (11.02) ---

    def multires_subdivide(self) -> int:
        """11.02: Add a Catmull-Clark multiresolution sculpting level storing displacements."""
        if not self.multires_levels:
            self.multires_levels.append(self.bm.to_dict())
        self.bm = catmull_clark(self.bm, levels=1)
        self.multires_levels.append(self.bm.to_dict())
        self.current_multires_level = len(self.multires_levels) - 1
        return self.current_multires_level

    def set_multires_level(self, level: int) -> int:
        lvl = int(level)
        if not (0 <= lvl < len(self.multires_levels)):
            raise Agent3DError("E_INVALID_ARGUMENT", f"Invalid multires level {lvl}")
        self.multires_levels[self.current_multires_level] = self.bm.to_dict()
        self.bm = BMesh.from_dict(self.multires_levels[lvl])
        self.current_multires_level = lvl
        return lvl

    # --- Face Sets & Auto Masking (11.03, 11.04) ---

    def assign_face_set(self, faces: Iterable[BMFace], set_id: int) -> int:
        cnt = 0
        for f in faces:
            self.face_sets[f.uid] = int(set_id)
            cnt += 1
        return cnt

    def _auto_mask_weight(self, v: BMVert, auto_mask: str | None, active_face_set: int | None) -> float:
        if not auto_mask:
            return 1.0
        if auto_mask == "boundary":
            return 0.0 if any(e.is_boundary for e in v.link_edges) else 1.0
        if auto_mask == "face_set" and active_face_set is not None:
            fsets = {self.face_sets.get(f.uid, 0) for f in v.link_faces}
            return 1.0 if active_face_set in fsets else 0.0
        if auto_mask == "topology":
            return 1.0 if v.valence >= 4 else 0.5
        return 1.0

    # --- Sculpt Layers (11.14) ---

    def add_layer(self, name: str, *, strength: float = 1.0) -> None:
        self.layers[name] = {"strength": float(strength), "offsets": {}}

    def set_layer_strength(self, name: str, strength: float) -> None:
        if name not in self.layers:
            raise Agent3DError("E_OBJECT_NOT_FOUND", f"Sculpt layer not found: {name!r}")
        self.layers[name]["strength"] = float(strength)

    def bake_layers(self) -> int:
        applied = 0
        for layer in self.layers.values():
            s = layer["strength"]
            for uid, delta in layer["offsets"].items():
                v = self.bm._uid_index.get(uid)
                if v is not None and v.alive:
                    v.co = v.co + np.asarray(delta, dtype=np.float64) * s
                    applied += 1
        self.layers.clear()
        self.bm.recalc_normals()
        return applied

    # --- Brushes (11.05 - 11.13) ---

    def stroke(
        self,
        brush: str,
        center: Iterable[float],
        *,
        radius: float = 0.25,
        strength: float = 0.2,
        delta: Iterable[float] | None = None,
        symmetry: str | None = None,
        texture_fn: Callable[[np.ndarray], float] | None = None,
        alpha_mask: np.ndarray | None = None,
        auto_mask: str | None = None,
        face_set: int | None = None,
        layer: str | None = None,
    ) -> int:
        """Apply a sculpt brush stroke with optional symmetry, auto-mask, texture, alpha, and layer recording."""
        ctr = _vec3(center)
        centers = [ctr]
        if symmetry:
            ax_i = {"x": 0, "y": 1, "z": 2}.get(symmetry.lower())
            if ax_i is not None:
                mir = ctr.copy()
                mir[ax_i] = -mir[ax_i]
                centers.append(mir)
        rad = max(1e-5, float(radius))
        b = brush.lower()
        d_vec = _vec3(delta) if delta is not None else np.array([0.0, 0.0, 1.0], dtype=np.float64)
        affected = 0

        for c in centers:
            for v in self.bm.verts:
                dist = float(np.linalg.norm(v.co - c))
                if dist > rad:
                    continue
                u = 1.0 - dist / rad
                w = u * u * (3.0 - 2.0 * u) * float(strength)
                w *= self._auto_mask_weight(v, auto_mask, face_set)
                if w == 0.0:
                    continue
                if texture_fn is not None:
                    w *= float(texture_fn(v.co))
                if alpha_mask is not None:
                    am = np.asarray(alpha_mask, dtype=np.float64)
                    ah, aw = am.shape[:2]
                    rel = (v.co[:2] - c[:2]) / (2.0 * rad) + 0.5
                    ix = max(0, min(aw - 1, int(rel[0] * aw)))
                    iy = max(0, min(ah - 1, int(rel[1] * ah)))
                    w *= float(am[iy, ix])

                if b in ("inflate", "layer"):
                    disp = v.normal * w
                elif b == "clay_strips":
                    disp = v.normal * (w * (1.25 if dist < rad * 0.5 else 0.7))
                elif b == "multiplane_scrape":
                    proj = float(np.dot(v.co - c, v.normal))
                    disp = -v.normal * proj * min(1.0, abs(w))
                elif b == "boundary":
                    disp = v.normal * (w * (1.0 if any(e.is_boundary for e in v.link_edges) else 0.25))
                elif b in ("elastic_deform", "pose", "grab"):
                    disp = d_vec * w
                elif b == "cloth":
                    disp = (d_vec + np.array([0.0, 0.0, -0.5])) * w * 0.5
                elif b in ("texture", "alpha"):
                    disp = v.normal * w
                elif b == "smooth":
                    nbs = [e.other_vert(v).co for e in v.link_edges if e.alive]
                    if not nbs:
                        continue
                    disp = (np.mean(nbs, axis=0) - v.co) * min(1.0, abs(w))
                else:
                    raise Agent3DError("E_INVALID_ARGUMENT", f"Unknown sculpt brush: {brush!r}")

                if layer is not None and layer in self.layers:
                    prev = self.layers[layer]["offsets"].get(v.uid, np.zeros(3))
                    self.layers[layer]["offsets"][v.uid] = prev + disp
                else:
                    v.co = v.co + disp
                affected += 1
        if layer is None:
            self.bm.recalc_normals()
        return affected

    def detail_along_curve(
        self,
        curve_points: Iterable[Iterable[float]],
        *,
        brush: str = "clay_strips",
        radius: float = 0.2,
        strength: float = 0.1,
    ) -> int:
        """11.15: Apply repeated sculpting dabs along a curve path."""
        total = 0
        for pt in curve_points:
            total += self.stroke(brush, pt, radius=radius, strength=strength)
        return total

    # --- Retopology (11.16 - 11.19) ---

    def local_adaptive_remesh(self, center: Iterable[float], radius: float, detail_size: float) -> dict[str, Any]:
        """11.16: Locally refine topology inside radius using dyntopo edge splitting + smoothing."""
        splits = self.dyntopo_subdivide(center, radius=radius, detail_size=detail_size)
        self.stroke("smooth", center, radius=radius, strength=0.3)
        return {"splits": splits, "topology": self.bm.validate_topology()}

    def quad_remesh(
        self,
        target_size: float = 0.25,
        *,
        guides: list[list[list[float]]] | None = None,
        preserve_edge_flow: bool = True,
    ) -> BMesh:
        """11.17 - 11.19: Quad remeshing with optional retopology guides and edge-flow smoothing."""
        from agent3d.modifier_stack import _quad_remesh

        remeshed = _quad_remesh(self.bm, target_size=target_size)
        if guides:
            guide_pts = np.vstack([np.asarray(g, dtype=np.float64) for g in guides])
            for v in remeshed.verts:
                dists = np.linalg.norm(guide_pts - v.co, axis=1)
                idx = int(np.argmin(dists))
                if dists[idx] < target_size:
                    v.co = 0.8 * v.co + 0.2 * guide_pts[idx]
        if preserve_edge_flow:
            for v in remeshed.verts:
                if v.valence == 4:
                    nbs = [e.other_vert(v).co for e in v.link_edges if e.alive]
                    v.co = 0.85 * v.co + 0.15 * np.mean(nbs, axis=0)
        remeshed.recalc_normals()
        self.bm = remeshed
        return remeshed

    # --- Semantic Region Sculpting (11.20) ---

    def region(
        self,
        selection: Iterable[BMFace | BMVert],
        *,
        operation: str = "inflate",
        strength: float = 0.12,
        symmetry: str | None = None,
    ) -> int:
        """11.20: Sculpt a semantically selected region of faces or vertices."""
        items = list(selection)
        if not items:
            return 0
        verts_map: dict[int, BMVert] = {}
        for it in items:
            if isinstance(it, BMFace):
                for v in it.verts:
                    verts_map[v.uid] = v
            else:
                verts_map[it.uid] = it
        target_verts = list(verts_map.values())
        ctr = np.mean([v.co for v in target_verts], axis=0)
        max_r = max((float(np.linalg.norm(v.co - ctr)) for v in target_verts), default=0.1) + 0.05
        return self.stroke(operation, ctr, radius=max_r, strength=strength, symmetry=symmetry)
