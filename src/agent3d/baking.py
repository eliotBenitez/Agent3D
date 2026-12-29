"""Texture Baking, SDK Texture Painting, Projection, Decals & Procedural Masks.

Implements Section 13 (13.01 - 13.17).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree

from agent3d.bmesh import BMesh, _normalize
from agent3d.errors import Agent3DError


def _dilate_padding(img: np.ndarray, valid_mask: np.ndarray, padding: int) -> np.ndarray:
    """13.12: Morphological UV-gutter dilation padding around baked islands."""
    out = img.copy()
    mask = valid_mask.copy()
    h, w = mask.shape
    for _ in range(max(0, int(padding))):
        if np.all(mask):
            break
        nxt = out.copy()
        nxt_m = mask.copy()
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            shifted_m = np.roll(np.roll(mask, dy, axis=0), dx, axis=1)
            shifted_img = np.roll(np.roll(out, dy, axis=0), dx, axis=1)
            if dy == -1:
                shifted_m[-1, :] = False
            elif dy == 1:
                shifted_m[0, :] = False
            if dx == -1:
                shifted_m[:, -1] = False
            elif dx == 1:
                shifted_m[:, 0] = False
            fill = (~nxt_m) & shifted_m
            if np.any(fill):
                nxt[fill] = shifted_img[fill]
                nxt_m[fill] = True
        out = nxt
        mask = nxt_m
    return out


class TextureBaker:
    """13.01 - 13.13: High-poly to low-poly cage-based PBR map baker."""

    ALL_MAPS = (
        "normal",
        "ao",
        "curvature",
        "thickness",
        "position",
        "material_id",
        "displacement",
        "emission",
        "lightmap",
    )

    def bake_high_to_low(
        self,
        high_bm: BMesh,
        low_bm: BMesh,
        *,
        maps: Iterable[str] = ALL_MAPS,
        size: int = 64,
        cage_offset: float = 0.05,
        padding: int = 2,
    ) -> dict[str, np.ndarray]:
        sz = max(8, int(size))
        req = list(maps)
        if not high_bm.verts or not low_bm.faces:
            raise Agent3DError("E_INVALID_ARGUMENT", "Both high_bm and low_bm must contain geometry")

        hi_pts = np.array([v.co for v in high_bm.verts], dtype=np.float64)
        hi_nrms = np.array([v.normal for v in high_bm.verts], dtype=np.float64)
        tree = cKDTree(hi_pts)
        lo_all = hi_pts.min(axis=0)
        hi_all = hi_pts.max(axis=0)
        span = np.maximum(hi_all - lo_all, 1e-6)

        # Estimate vertex curvature on high-poly mesh
        hi_curv = np.zeros(len(high_bm.verts), dtype=np.float64)
        for idx, v in enumerate(high_bm.verts):
            nbs = [e.other_vert(v).co for e in v.link_edges if e.alive]
            if nbs:
                avg_nb = np.mean(nbs, axis=0)
                hi_curv[idx] = float(np.dot(avg_nb - v.co, v.normal))

        # Assign material IDs
        mat_names = sorted({(f.material_name or "default") for f in low_bm.faces})
        mat_to_idx = {m: i + 1 for i, m in enumerate(mat_names)}

        valid = np.zeros((sz, sz), dtype=bool)
        out: dict[str, np.ndarray] = {}
        for m in req:
            out[m] = np.zeros((sz, sz, 3), dtype=np.uint8) if m in ("normal", "position", "material_id", "emission", "lightmap") else np.zeros((sz, sz), dtype=np.uint8)

        # Rasterize low-poly UV triangles & project cage positions onto high-poly
        for f in low_bm.faces:
            loops = f.loops
            if len(loops) < 3:
                continue
            mat_id = mat_to_idx.get(f.material_name or "default", 1)
            fn = f.normal
            # Fan triangulate face for UV rasterization
            for i in range(1, len(loops) - 1):
                l0, l1, l2 = loops[0], loops[i], loops[i + 1]
                uv0 = np.array(l0.uv, dtype=np.float64) * (sz - 1)
                uv1 = np.array(l1.uv, dtype=np.float64) * (sz - 1)
                uv2 = np.array(l2.uv, dtype=np.float64) * (sz - 1)
                min_x = max(0, int(math.floor(min(uv0[0], uv1[0], uv2[0]))))
                max_x = min(sz - 1, int(math.ceil(max(uv0[0], uv1[0], uv2[0]))))
                min_y = max(0, int(math.floor(min(uv0[1], uv1[1], uv2[1]))))
                max_y = min(sz - 1, int(math.ceil(max(uv0[1], uv1[1], uv2[1]))))
                denom = (uv1[1] - uv2[1]) * (uv0[0] - uv2[0]) + (uv2[0] - uv1[0]) * (uv0[1] - uv2[1])
                if abs(denom) < 1e-8:
                    continue
                p0, p1, p2 = l0.vert.co, l1.vert.co, l2.vert.co
                for py in range(min_y, max_y + 1):
                    for px in range(min_x, max_x + 1):
                        w0 = ((uv1[1] - uv2[1]) * (px - uv2[0]) + (uv2[0] - uv1[0]) * (py - uv2[1])) / denom
                        w1 = ((uv2[1] - uv0[1]) * (px - uv2[0]) + (uv0[0] - uv2[0]) * (py - uv2[1])) / denom
                        w2 = 1.0 - w0 - w1
                        if w0 < -1e-4 or w1 < -1e-4 or w2 < -1e-4:
                            continue
                        low_p = w0 * p0 + w1 * p1 + w2 * p2
                        cage_p = low_p + fn * float(cage_offset)
                        dist, hi_i = tree.query(cage_p, k=1)
                        hi_p = hi_pts[hi_i]
                        hi_n = hi_nrms[hi_i]
                        valid[py, px] = True
                        if "normal" in out:
                            out["normal"][py, px] = np.clip((hi_n * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
                        if "position" in out:
                            norm_p = (hi_p - lo_all) / span
                            out["position"][py, px] = np.clip(norm_p * 255.0, 0, 255).astype(np.uint8)
                        if "ao" in out:
                            ao_v = max(0.0, min(1.0, 1.0 - hi_curv[hi_i] * 2.0))
                            out["ao"][py, px] = int(ao_v * 255.0)
                        if "curvature" in out:
                            cv = max(0.0, min(1.0, 0.5 + hi_curv[hi_i] * 2.5))
                            out["curvature"][py, px] = int(cv * 255.0)
                        if "thickness" in out:
                            th = max(0.0, min(1.0, float(np.linalg.norm(hi_p - lo_all) / np.linalg.norm(span))))
                            out["thickness"][py, px] = int(th * 255.0)
                        if "displacement" in out:
                            disp = float(np.dot(hi_p - low_p, fn))
                            dv = max(0.0, min(1.0, 0.5 + disp / max(float(cage_offset) * 2.0, 1e-4)))
                            out["displacement"][py, px] = int(dv * 255.0)
                        if "material_id" in out:
                            out["material_id"][py, px] = [(mat_id * 73) % 255, (mat_id * 151) % 255, (mat_id * 227) % 255]
                        if "emission" in out:
                            is_em = (f.material_name or "").lower().startswith(("glow", "emit", "lamp"))
                            val = 255 if is_em else 0
                            out["emission"][py, px] = [val, val, val]
                        if "lightmap" in out:
                            sun_d = _normalize(np.array([0.4, 0.3, 0.85]))
                            ndotl = max(0.08, float(np.dot(hi_n, sun_d)))
                            v = int(min(1.0, ndotl) * 255.0)
                            out["lightmap"][py, px] = [v, v, v]

        if padding > 0:
            for k in out:
                out[k] = _dilate_padding(out[k], valid, padding=padding)
        return out

    def export_pbr_set(self, maps: dict[str, np.ndarray], out_dir: str | Path, *, prefix: str = "baked") -> dict[str, str]:
        """13.13: Write baked PBR texture maps to disk as PNG files."""
        od = Path(out_dir)
        od.mkdir(parents=True, exist_ok=True)
        paths: dict[str, str] = {}
        for name, arr in maps.items():
            mode = "RGB" if arr.ndim == 3 else "L"
            p = od / f"{prefix}_{name}.png"
            Image.fromarray(arr, mode=mode).save(p)
            paths[name] = str(p)
        return paths


class TexturePainter:
    """13.14 - 13.16: SDK texture painting, image projection, and decals."""

    def __init__(self, width: int = 256, height: int = 256, *, fill: tuple[int, int, int] = (128, 128, 128)) -> None:
        self.width = int(width)
        self.height = int(height)
        self.canvas = np.full((self.height, self.width, 3), fill, dtype=np.uint8)

    def paint_stroke(
        self,
        uv_points: Iterable[Iterable[float]],
        color: tuple[int, int, int],
        *,
        radius_px: int = 8,
        opacity: float = 1.0,
    ) -> None:
        """13.14: Paint a soft circular brush stroke along UV coordinates."""
        pts = list(uv_points)
        col = np.asarray(color, dtype=np.float32)
        op = max(0.0, min(1.0, float(opacity)))
        r = max(1, int(radius_px))
        yy, xx = np.ogrid[: self.height, : self.width]
        for uv in pts:
            cx = float(uv[0]) * (self.width - 1)
            cy = float(uv[1]) * (self.height - 1)
            dist2 = (xx - cx) ** 2 + (yy - cy) ** 2
            mask = dist2 <= r * r
            if np.any(mask):
                fall = np.clip(1.0 - np.sqrt(dist2[mask]) / r, 0.0, 1.0) * op
                self.canvas[mask] = np.clip(
                    self.canvas[mask].astype(np.float32) * (1.0 - fall[:, None]) + col * fall[:, None],
                    0,
                    255,
                ).astype(np.uint8)

    def project_image(self, src_rgb: np.ndarray, *, uv_rect: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)) -> None:
        """13.15: Project an RGB image onto a UV rectangle."""
        u0, v0, u1, v1 = uv_rect
        x0 = max(0, int(round(u0 * self.width)))
        y0 = max(0, int(round(v0 * self.height)))
        x1 = min(self.width, max(x0 + 1, int(round(u1 * self.width))))
        y1 = min(self.height, max(y0 + 1, int(round(v1 * self.height))))
        resized = Image.fromarray(np.asarray(src_rgb, dtype=np.uint8), mode="RGB").resize((x1 - x0, y1 - y0))
        self.canvas[y0:y1, x0:x1] = np.asarray(resized, dtype=np.uint8)

    def apply_decal(
        self,
        decal_rgba: np.ndarray,
        center_uv: tuple[float, float],
        size_uv: tuple[float, float] = (0.25, 0.25),
        *,
        rotation_deg: float = 0.0,
    ) -> None:
        """13.16: Stamp an RGBA decal onto the canvas at ``center_uv`` with rotation."""
        dw = max(1, int(round(size_uv[0] * self.width)))
        dh = max(1, int(round(size_uv[1] * self.height)))
        im = Image.fromarray(np.asarray(decal_rgba, dtype=np.uint8), mode="RGBA").resize((dw, dh))
        if abs(rotation_deg) > 1e-3:
            im = im.rotate(float(rotation_deg), expand=True)
        arr = np.asarray(im, dtype=np.float32)
        rh, rw = arr.shape[:2]
        cx = int(round(center_uv[0] * self.width))
        cy = int(round(center_uv[1] * self.height))
        x0, y0 = cx - rw // 2, cy - rh // 2
        sx0, sy0 = max(0, -x0), max(0, -y0)
        dx0, dy0 = max(0, x0), max(0, y0)
        dx1, dy1 = min(self.width, x0 + rw), min(self.height, y0 + rh)
        if dx1 <= dx0 or dy1 <= dy0:
            return
        patch = arr[sy0 : sy0 + (dy1 - dy0), sx0 : sx0 + (dx1 - dx0)]
        alpha = patch[:, :, 3:4] / 255.0
        dst = self.canvas[dy0:dy1, dx0:dx1].astype(np.float32)
        self.canvas[dy0:dy1, dx0:dx1] = np.clip(dst * (1.0 - alpha) + patch[:, :, :3] * alpha, 0, 255).astype(np.uint8)

    def save(self, path: str | Path) -> str:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(self.canvas, mode="RGB").save(p)
        return str(p)


def generate_procedural_mask(bm: BMesh, *, kind: str = "curvature", size: int = 64) -> np.ndarray:
    """13.17: Generate procedural masks driven by curvature, height, wear, or dirt."""
    sz = max(8, int(size))
    k = kind.lower()
    if k not in ("curvature", "height", "wear", "dirt"):
        raise Agent3DError("E_INVALID_ARGUMENT", f"Unknown procedural mask kind: {kind!r}")
    baker = TextureBaker()
    baked = baker.bake_high_to_low(bm, bm, maps=("curvature", "position", "ao"), size=sz, cage_offset=0.01, padding=2)
    if k == "curvature":
        return baked["curvature"]
    if k == "height":
        return baked["position"][:, :, 2]
    if k == "wear":
        curv = baked["curvature"].astype(np.float32) / 255.0
        return np.clip((curv - 0.45) * 3.0 * 255.0, 0, 255).astype(np.uint8)
    # dirt: inverted AO biased toward lower heights
    ao = baked["ao"].astype(np.float32) / 255.0
    h = baked["position"][:, :, 2].astype(np.float32) / 255.0
    return np.clip(((1.0 - ao) * 0.6 + (1.0 - h) * 0.4) * 255.0, 0, 255).astype(np.uint8)
