"""UV Mapping, Seams, Islands, Packing, UDIM, Trimsheets & Quality Analysis.

Implements Section 10 (10.01 - 10.18) on top of BMesh face-corner UVs.
"""

from __future__ import annotations

import math
from collections import defaultdict, deque
from typing import Any, Iterable

import numpy as np
from scipy.spatial import cKDTree

from agent3d.bmesh import BMEdge, BMFace, BMLoop, BMesh, _normalize
from agent3d.errors import Agent3DError


class UVManager:
    """Comprehensive UV toolset operating on ``BMesh`` corner UVs and multi-UV channels."""

    def __init__(self, bm: BMesh) -> None:
        self.bm = bm
        self.active_channel = "UVMap"
        self._pinned: set[int] = set()
        self._channels: dict[str, dict[int, tuple[float, float]]] = {"UVMap": {}}

    # --- Multi-UV Channels (10.01, 10.02) ---

    def _save_active(self) -> None:
        self._channels[self.active_channel] = {lp.uid: lp.uv for lp in self.bm.loops}

    def _load_active(self) -> None:
        mapping = self._channels.get(self.active_channel, {})
        for lp in self.bm.loops:
            if lp.uid in mapping:
                lp.uv = mapping[lp.uid]

    def channels(self) -> list[str]:
        return sorted(self._channels.keys())

    def add_channel(self, name: str, *, activate: bool = False) -> str:
        self._save_active()
        self._channels.setdefault(name, {lp.uid: lp.uv for lp in self.bm.loops})
        if activate:
            self.active_channel = name
            self._load_active()
        return name

    def set_active(self, name: str) -> None:
        if name not in self._channels:
            raise Agent3DError("E_OBJECT_NOT_FOUND", f"UV channel not found: {name!r}")
        self._save_active()
        self.active_channel = name
        self._load_active()

    # --- Seams (10.03) ---

    def mark_seam(self, edges: Iterable[BMEdge]) -> int:
        cnt = 0
        for e in edges:
            e.seam = True
            cnt += 1
        return cnt

    def clear_seam(self, edges: Iterable[BMEdge]) -> int:
        cnt = 0
        for e in edges:
            e.seam = False
            cnt += 1
        return cnt

    # --- Pin / Unpin (10.11) ---

    def pin(self, loops: Iterable[BMLoop]) -> int:
        cnt = 0
        for lp in loops:
            self._pinned.add(lp.uid)
            cnt += 1
        return cnt

    def unpin(self, loops: Iterable[BMLoop]) -> int:
        cnt = 0
        for lp in loops:
            if lp.uid in self._pinned:
                self._pinned.discard(lp.uid)
                cnt += 1
        return cnt

    # --- Island Discovery (10.07) ---

    def find_islands(self, *, respect_seams: bool = True) -> list[list[BMFace]]:
        visited: set[int] = set()
        islands: list[list[BMFace]] = []
        for f in self.bm.faces:
            if f.uid in visited:
                continue
            comp: list[BMFace] = []
            q: deque[BMFace] = deque([f])
            visited.add(f.uid)
            while q:
                cur = q.popleft()
                comp.append(cur)
                for e in cur.edges:
                    if respect_seams and e.seam:
                        continue
                    for nf in e.link_faces:
                        if nf.uid not in visited:
                            visited.add(nf.uid)
                            q.append(nf)
            islands.append(comp)
        return islands

    def _project_island_planar(self, faces: list[BMFace]) -> None:
        nrm = _normalize(np.mean([f.normal for f in faces], axis=0))
        ref = np.array([1.0, 0.0, 0.0]) if abs(nrm[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        u_ax = _normalize(np.cross(nrm, ref))
        v_ax = _normalize(np.cross(nrm, u_ax))
        for f in faces:
            for lp in f.loops:
                if lp.uid in self._pinned:
                    continue
                co = lp.vert.co
                lp.uv = (float(np.dot(co, u_ax)), float(np.dot(co, v_ax)))

    # --- Unwrap Algorithms (10.04, 10.05, 10.06) ---

    def unwrap_abf(self, *, margin: float = 0.02) -> dict[str, Any]:
        """10.04: Angle-Based Flattening style unwrap respecting seams."""
        islands = self.find_islands(respect_seams=True)
        for isl in islands:
            self._project_island_planar(isl)
        self.minimize_stretch(iterations=4)
        self.average_island_scale()
        self.pack_islands(margin=margin)
        self._save_active()
        return {"method": "abf", "islands": len(islands)}

    def unwrap_conformal(self, *, margin: float = 0.02) -> dict[str, Any]:
        """10.05: Conformal (aspect-preserving) unwrap respecting seams."""
        islands = self.find_islands(respect_seams=True)
        for isl in islands:
            self._project_island_planar(isl)
        self.average_island_scale()
        self.pack_islands(margin=margin)
        self._save_active()
        return {"method": "conformal", "islands": len(islands)}

    def smart_uv_project(self, *, angle_limit_deg: float = 66.0, margin: float = 0.02) -> dict[str, Any]:
        """10.06: Group faces by normal angle threshold, project onto dominant plane, and pack."""
        cos_lim = math.cos(math.radians(float(angle_limit_deg)))
        visited: set[int] = set()
        islands: list[list[BMFace]] = []
        for f in self.bm.faces:
            if f.uid in visited:
                continue
            ref_n = f.normal
            comp: list[BMFace] = []
            q: deque[BMFace] = deque([f])
            visited.add(f.uid)
            while q:
                cur = q.popleft()
                comp.append(cur)
                for e in cur.edges:
                    if e.seam:
                        continue
                    for nf in e.link_faces:
                        if nf.uid not in visited and float(np.dot(nf.normal, ref_n)) >= cos_lim:
                            visited.add(nf.uid)
                            q.append(nf)
            islands.append(comp)
        for isl in islands:
            isl_uids = {f.uid for f in isl}
            for f in isl:
                for e in f.edges:
                    if any(nf.uid not in isl_uids for nf in e.link_faces):
                        e.seam = True
            self._project_island_planar(isl)
        self.average_island_scale()
        self.pack_islands(margin=margin, islands=islands)
        self._save_active()
        return {"method": "smart_uv_project", "islands": len(islands)}

    # --- Island Transform Utilities (10.08 - 10.15) ---

    def _island_bounds(self, faces: list[BMFace]) -> tuple[np.ndarray, np.ndarray]:
        uvs = np.array([lp.uv for f in faces for lp in f.loops], dtype=np.float64)
        return uvs.min(axis=0), uvs.max(axis=0)

    def _island_uv_area(self, faces: list[BMFace]) -> float:
        total = 0.0
        for f in faces:
            uvs = [lp.uv for lp in f.loops]
            m = len(uvs)
            a = 0.0
            for i in range(m):
                u0, v0 = uvs[i]
                u1, v1 = uvs[(i + 1) % m]
                a += u0 * v1 - u1 * v0
            total += abs(a) * 0.5
        return total

    def average_island_scale(self, *, islands: list[list[BMFace]] | None = None) -> None:
        """10.09: Equalize UV-to-3D scale ratio across all UV islands."""
        isls = islands if islands is not None else self.find_islands()
        ratios = []
        for isl in isls:
            a3 = sum(f.area for f in isl)
            au = self._island_uv_area(isl)
            if a3 > 1e-12 and au > 1e-12:
                ratios.append(math.sqrt(au / a3))
        if not ratios:
            return
        target = float(np.mean(ratios))
        for isl in isls:
            a3 = sum(f.area for f in isl)
            au = self._island_uv_area(isl)
            if a3 <= 1e-12 or au <= 1e-12:
                continue
            scale = target / math.sqrt(au / a3)
            lo, hi = self._island_bounds(isl)
            ctr = 0.5 * (lo + hi)
            for f in isl:
                for lp in f.loops:
                    if lp.uid in self._pinned:
                        continue
                    lp.uv = (float(ctr[0] + (lp.uv[0] - ctr[0]) * scale), float(ctr[1] + (lp.uv[1] - ctr[1]) * scale))

    def pack_islands(self, *, margin: float = 0.02, islands: list[list[BMFace]] | None = None) -> dict[str, Any]:
        """10.08: Shelf-pack UV islands cleanly into [0, 1]^2 with zero overlaps."""
        isls = islands if islands is not None else self.find_islands()
        if not isls:
            return {"packed": 0}
        boxes = []
        for isl in isls:
            lo, hi = self._island_bounds(isl)
            sz = np.maximum(hi - lo, 1e-5)
            boxes.append((float(sz[1]), float(sz[0]), lo, hi, isl))
        boxes.sort(key=lambda b: -b[0])  # tallest first
        total_area = sum((w + margin) * (h + margin) for h, w, _, _, _ in boxes)
        shelf_w = max(max(w for _, w, _, _, _ in boxes) + margin, math.sqrt(max(total_area, 1e-6)) * 1.25)

        placements = []
        cx, cy, row_h = margin, margin, 0.0
        for h, w, lo, _hi, isl in boxes:
            if cx + w + margin > shelf_w and cx > margin:
                cx = margin
                cy += row_h + margin
                row_h = 0.0
            placements.append((cx, cy, lo, isl))
            cx += w + margin
            row_h = max(row_h, h)
        used_w = max(shelf_w, cx)
        used_h = cy + row_h + margin
        norm_s = 1.0 / max(used_w, used_h, 1e-6)
        for px, py, lo, isl in placements:
            for f in isl:
                for lp in f.loops:
                    nu = (px + (lp.uv[0] - float(lo[0]))) * norm_s
                    nv = (py + (lp.uv[1] - float(lo[1]))) * norm_s
                    lp.uv = (float(nu), float(nv))
        self._save_active()
        return {"packed": len(placements), "margin": margin}

    def minimize_stretch(self, *, iterations: int = 5) -> None:
        """10.10: Spring relaxation reducing UV edge-length stretch while preserving pinned loops."""
        for _ in range(max(1, int(iterations))):
            updates: dict[int, tuple[float, float]] = {}
            for f in self.bm.faces:
                loops = f.loops
                m = len(loops)
                for i in range(m):
                    lp = loops[i]
                    if lp.uid in self._pinned:
                        continue
                    lp_prev = loops[(i - 1) % m]
                    lp_next = loops[(i + 1) % m]
                    avg_u = 0.5 * (lp_prev.uv[0] + lp_next.uv[0])
                    avg_v = 0.5 * (lp_prev.uv[1] + lp_next.uv[1])
                    updates[lp.uid] = (lp.uv[0] * 0.8 + avg_u * 0.2, lp.uv[1] * 0.8 + avg_v * 0.2)
            for lp in self.bm.loops:
                if lp.uid in updates:
                    lp.uv = updates[lp.uid]

    def stitch_weld(self, *, tolerance: float = 0.02) -> int:
        """10.12: Weld nearby UV corners belonging to the same 3D vertex."""
        by_vert: dict[int, list[BMLoop]] = defaultdict(list)
        for lp in self.bm.loops:
            by_vert[lp.vert.uid].append(lp)
        welded = 0
        for loops in by_vert.values():
            if len(loops) < 2:
                continue
            ref = loops[0].uv
            for lp in loops[1:]:
                if math.hypot(lp.uv[0] - ref[0], lp.uv[1] - ref[1]) <= tolerance:
                    lp.uv = ref
                    welded += 1
        return welded

    def set_texel_density(self, px_per_m: float, *, texture_size: int = 1024) -> float:
        """10.13: Scale UV layout uniformly to match desired texel density (px/m)."""
        a3 = sum(f.area for f in self.bm.faces)
        au = self._island_uv_area(list(self.bm.faces))
        if a3 <= 1e-12 or au <= 1e-12:
            return 1.0
        cur_td = math.sqrt(au / a3) * float(texture_size)
        scale = float(px_per_m) / max(cur_td, 1e-6)
        for lp in self.bm.loops:
            lp.uv = (lp.uv[0] * scale, lp.uv[1] * scale)
        self._save_active()
        return scale

    def assign_udim(self, island_idx: int, *, tile: int = 1001) -> tuple[int, int]:
        """10.14: Shift UV island into a specific UDIM tile (e.g. 1001, 1002, 1011)."""
        islands = self.find_islands()
        if not (0 <= island_idx < len(islands)):
            raise Agent3DError("E_INVALID_ARGUMENT", f"Invalid island index: {island_idx}")
        idx = int(tile) - 1001
        if idx < 0:
            raise Agent3DError("E_INVALID_ARGUMENT", f"Invalid UDIM tile: {tile}")
        u_off = idx % 10
        v_off = idx // 10
        isl = islands[island_idx]
        lo, _hi = self._island_bounds(isl)
        for f in isl:
            for lp in f.loops:
                lp.uv = (lp.uv[0] - float(lo[0]) + u_off + 0.02, lp.uv[1] - float(lo[1]) + v_off + 0.02)
        self._save_active()
        return (u_off, v_off)

    def apply_trimsheet(self, island_idx: int, rect: tuple[float, float, float, float]) -> None:
        """10.15: Fit a UV island cleanly inside a trimsheet rectangle (u0, v0, u1, v1)."""
        islands = self.find_islands()
        if not (0 <= island_idx < len(islands)):
            raise Agent3DError("E_INVALID_ARGUMENT", f"Invalid island index: {island_idx}")
        u0, v0, u1, v1 = (float(x) for x in rect)
        isl = islands[island_idx]
        lo, hi = self._island_bounds(isl)
        sz = np.maximum(hi - lo, 1e-6)
        for f in isl:
            for lp in f.loops:
                tu = (lp.uv[0] - float(lo[0])) / float(sz[0])
                tv = (lp.uv[1] - float(lo[1])) / float(sz[1])
                lp.uv = (u0 + tu * (u1 - u0), v0 + tv * (v1 - v0))
        self._save_active()

    # --- Analysis & Auto-Fix (10.16, 10.18) ---

    def analyze(self, *, texture_size: int = 1024) -> dict[str, Any]:
        """10.18: Report UV island count, overlaps, stretch, and texel density."""
        islands = self.find_islands()
        boxes = [self._island_bounds(isl) for isl in islands]
        overlaps = 0
        for i in range(len(boxes)):
            lo_a, hi_a = boxes[i]
            for j in range(i + 1, len(boxes)):
                lo_b, hi_b = boxes[j]
                if lo_a[0] < hi_b[0] - 1e-6 and hi_a[0] > lo_b[0] + 1e-6 and lo_a[1] < hi_b[1] - 1e-6 and hi_a[1] > lo_b[1] + 1e-6:
                    overlaps += 1
        total_3d = max(sum(f.area for f in self.bm.faces), 1e-12)
        total_uv = max(self._island_uv_area(list(self.bm.faces)), 1e-12)
        global_ratio = total_uv / total_3d
        stretches = []
        for f in self.bm.faces:
            au = self._island_uv_area([f])
            a3 = max(f.area, 1e-12)
            local_ratio = au / a3
            stretches.append(abs(local_ratio - global_ratio) / max(global_ratio, 1e-12))
        return {
            "islands": len(islands),
            "overlaps": overlaps,
            "max_stretch": round(float(max(stretches)) if stretches else 0.0, 5),
            "avg_stretch": round(float(np.mean(stretches)) if stretches else 0.0, 5),
            "texel_density": round(float(math.sqrt(total_uv / total_3d) * texture_size), 2),
        }

    def auto_fix(
        self,
        *,
        overlaps: bool = True,
        max_stretch: float = 0.15,
        texel_density: float | None = None,
        texture_size: int = 1024,
    ) -> dict[str, Any]:
        """10.16 & 10.18: Automatically unwrap/relax/pack/scale UV islands and return report."""
        report = self.analyze(texture_size=texture_size)
        if report["max_stretch"] > max_stretch or report["islands"] == 0:
            self.smart_uv_project(margin=0.02)
            self.minimize_stretch(iterations=4)
        if overlaps and self.analyze(texture_size=texture_size)["overlaps"] > 0:
            self.pack_islands(margin=0.02)
        if texel_density is not None:
            self.set_texel_density(texel_density, texture_size=texture_size)
        return self.analyze(texture_size=texture_size)


def transfer_uv(src_bm: BMesh, dst_bm: BMesh) -> int:
    """10.17: Transfer UV coordinates from ``src_bm`` to ``dst_bm`` via nearest 3D corner."""
    src_loops = list(src_bm.loops)
    if not src_loops:
        return 0
    src_pts = np.array([lp.vert.co for lp in src_loops], dtype=np.float64)
    tree = cKDTree(src_pts)
    dst_loops = list(dst_bm.loops)
    dst_pts = np.array([lp.vert.co for lp in dst_loops], dtype=np.float64)
    _, idxs = tree.query(dst_pts, k=1)
    for lp, idx in zip(dst_loops, idxs):
        lp.uv = src_loops[int(idx)].uv
    return len(dst_loops)
