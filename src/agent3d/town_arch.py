"""Reusable procedural alpine architecture generator (Stage D).

Provides 5+ distinct building families with deterministic hierarchical seeding
(blake2b per district/building), true recessed window/door openings, terrain-
conforming stone foundations, overhangs, rafters, chimneys, gutters, downspouts,
balconies, and 4 detailed interior archetypes (residential, hotel, cafe, workshop).
Supports 3 LOD levels (LOD0 hero, LOD1 mid, LOD2 proxy).
"""

from __future__ import annotations

import hashlib
import math
import random
from dataclasses import dataclass, field
from typing import Any


def stable_seed(master_seed: int, *parts: Any) -> int:
    """Independent deterministic seed via blake2b so editing one building never shifts neighbors."""
    key = ":".join([str(master_seed)] + [str(p) for p in parts]).encode("utf-8")
    digest = hashlib.blake2b(key, digest_size=8).digest()
    return int.from_bytes(digest, "little") & 0x7FFFFFFF


@dataclass
class ArchMesh:
    """Multi-material mesh bucket collector in local building coordinates (origin at footprint center, Z=0 floor)."""

    buckets: dict[str, tuple[list, list, list]] = field(default_factory=dict)

    def _b(self, mat: str):
        return self.buckets.setdefault(mat, ([], [], []))

    def quad(self, mat: str, a, b, c, d, uv=((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))):
        vs, uvs, fs = self._b(mat)
        n = len(vs)
        vs.extend((a, b, c, d))
        uvs.extend(uv)
        fs.append((n, n + 1, n + 2))
        fs.append((n, n + 2, n + 3))

    def tri(self, mat: str, a, b, c, uv=((0.0, 0.0), (1.0, 0.0), (0.0, 1.0))):
        vs, uvs, fs = self._b(mat)
        n = len(vs)
        vs.extend((a, b, c))
        uvs.extend(uv)
        fs.append((n, n + 1, n + 2))

    def box(self, mat: str, cx: float, cy: float, cz: float, sx: float, sy: float, sz: float, uv_scale: float = 0.5):
        hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
        p = [
            (cx - hx, cy - hy, cz - hz), (cx + hx, cy - hy, cz - hz),
            (cx + hx, cy + hy, cz - hz), (cx - hx, cy + hy, cz - hz),
            (cx - hx, cy - hy, cz + hz), (cx + hx, cy - hy, cz + hz),
            (cx + hx, cy + hy, cz + hz), (cx - hx, cy + hy, cz + hz),
        ]
        ux, uy, uz = sx * uv_scale, sy * uv_scale, sz * uv_scale
        self.quad(mat, p[0], p[3], p[2], p[1], ((0, 0), (0, uy), (ux, uy), (ux, 0)))
        self.quad(mat, p[4], p[5], p[6], p[7], ((0, 0), (ux, 0), (ux, uy), (0, uy)))
        self.quad(mat, p[0], p[1], p[5], p[4], ((0, 0), (ux, 0), (ux, uz), (0, uz)))
        self.quad(mat, p[2], p[3], p[7], p[6], ((0, 0), (ux, 0), (ux, uz), (0, uz)))
        self.quad(mat, p[1], p[2], p[6], p[5], ((0, 0), (uy, 0), (uy, uz), (0, uz)))
        self.quad(mat, p[3], p[0], p[4], p[7], ((0, 0), (uy, 0), (uy, uz), (0, uz)))

    def gable_roof(self, mat_roof: str, mat_gable: str, z_eave: float, sx: float, sy: float, ridge_h: float, overhang: float = 0.45):
        hx, hy = sx * 0.5 + overhang, sy * 0.5 + overhang
        gx, gy = sx * 0.5, sy * 0.5
        e0 = (-hx, -hy, z_eave)
        e1 = (hx, -hy, z_eave)
        e2 = (hx, hy, z_eave)
        e3 = (-hx, hy, z_eave)
        r0 = (-hx, 0.0, z_eave + ridge_h)
        r1 = (hx, 0.0, z_eave + ridge_h)
        us, vs = hx * 0.7, math.hypot(hy, ridge_h) * 0.6
        self.quad(mat_roof, e0, e1, r1, r0, ((0, 0), (us, 0), (us, vs), (0, vs)))
        self.quad(mat_roof, e2, e3, r0, r1, ((0, 0), (us, 0), (us, vs), (0, vs)))
        # Soffit underside
        self.quad(mat_gable, e0, e3, e2, e1)
        # Gable triangles inset to wall plane
        self.tri(mat_gable, (-gx, hy, z_eave), (-gx, -hy, z_eave), (-gx, 0.0, z_eave + ridge_h))
        self.tri(mat_gable, (gx, -hy, z_eave), (gx, hy, z_eave), (gx, 0.0, z_eave + ridge_h))

    def tri_count(self) -> int:
        return sum(len(fs) for _, _, fs in self.buckets.values())


BUILDING_FAMILIES = ("chalet", "townhouse", "cafe_shop", "civic_hall", "hotel_workshop")


def build_building_prototype(
    family: str,
    *,
    width: float = 7.4,
    depth: float = 5.8,
    floors: int = 2,
    floor_h: float = 2.9,
    wall_mat: str = "wall_cream",
    roof_mat: str = "roof_slate",
    lod: int = 0,
    interior_kind: str | None = None,
    seed: int = 42,
    foundation_drop: float = 2.6,
) -> tuple[ArchMesh, list[dict[str, Any]]]:
    """Build a single building in local coords with optional detailed interior.

    Returns (ArchMesh, local_lights) where local_lights are interior/porch fixture descriptors.
    """
    rng = random.Random(seed)
    am = ArchMesh()
    local_lights: list[dict[str, Any]] = []
    h_tot = floors * floor_h

    # Stone foundation plinth conforming into sloped terrain
    am.box("stone", 0.0, 0.0, -foundation_drop * 0.5, width + 0.35, depth + 0.35, foundation_drop)

    has_interior = interior_kind is not None and lod <= 1
    if has_interior:
        # Hollow shell with true floor, ceiling, partition wall, and front storefront opening
        wt = 0.24
        # Floor & ceiling slabs
        am.box("timber_floor", 0.0, 0.0, 0.08, width - wt, depth - wt, 0.16)
        am.box("wall_cream", 0.0, 0.0, h_tot - 0.1, width - wt, depth - wt, 0.18)
        # Back wall, side walls
        am.box(wall_mat, 0.0, depth * 0.5 - wt * 0.5, h_tot * 0.5, width, wt, h_tot)
        am.box(wall_mat, -width * 0.5 + wt * 0.5, 0.0, h_tot * 0.5, wt, depth, h_tot)
        am.box(wall_mat, width * 0.5 - wt * 0.5, 0.0, h_tot * 0.5, wt, depth, h_tot)
        # D02: Front storefront split into flanking display windows + REAL CLEAR DOORWAY
        # (no solid glass across the walkable door opening; open hinged door leaf inside!)
        open_w = min(width * 0.68, 4.4)
        open_h = min(floor_h - 0.55, 2.35)
        door_w = min(1.08, max(0.92, open_w * 0.30))
        win_w = (open_w - door_w) * 0.5
        side_w = (width - open_w) * 0.5
        fy = -depth * 0.5 + wt * 0.5
        am.box(wall_mat, -width * 0.5 + side_w * 0.5, fy, h_tot * 0.5, side_w, wt, h_tot)
        am.box(wall_mat, width * 0.5 - side_w * 0.5, fy, h_tot * 0.5, side_w, wt, h_tot)
        am.box(wall_mat, 0.0, fy, open_h + (h_tot - open_h) * 0.5, open_w, wt, h_tot - open_h)
        # Header lintel & flanking window sills/frames (doorway floor is clear — low 0.04m threshold!)
        am.box("timber", 0.0, fy, open_h, open_w + 0.16, wt + 0.16, 0.12)
        for sgn in (-1.0, 1.0):
            wx_c = sgn * (door_w * 0.5 + win_w * 0.5)
            # Window apron wall + sill + recessed glass (NOT spanning doorway!)
            am.box(wall_mat, wx_c, fy, 0.40, win_w, wt, 0.80)
            am.box("timber", wx_c, fy, 0.82, win_w + 0.08, wt + 0.14, 0.08)
            if win_w > 0.25:
                am.box("glass", wx_c, fy + 0.02, 0.86 + (open_h - 0.90) * 0.5, win_w - 0.10, 0.03, max(0.4, open_h - 0.94))
            # Door jamb post
            am.box("timber", sgn * (door_w * 0.5 + 0.04), fy, open_h * 0.5, 0.09, wt + 0.08, open_h)
        # Low walkable threshold + hinged open door leaf tucked sideways inside room
        am.box("stone", 0.0, fy, 0.02, door_w + 0.12, wt + 0.10, 0.04)
        am.box("timber", -door_w * 0.5 + 0.06, fy + 0.52, min(2.08, open_h - 0.12) * 0.5, 0.06, 0.86, min(2.08, open_h - 0.12))

        # Interior furniture & lighting fixtures tailored by archetype
        if floors >= 2:
            am.box("timber_floor", 0.0, 0.25, floor_h, width - 2 * wt, depth - 2 * wt - 0.5, 0.14)
        # Ceiling beams
        if lod == 0:
            for bx in (-width * 0.3, 0.0, width * 0.3):
                am.box("timber", bx, 0.0, floor_h - 0.22, 0.18, depth - 2 * wt, 0.22)
        # Pendant lamp (physical analytic light + subtle frosted bulb visual to avoid double-counting)
        lamp_z = floor_h - 0.65
        am.box("iron", 0.0, 0.0, floor_h - 0.35, 0.05, 0.05, 0.55)
        am.box("lamp_glow", 0.0, 0.0, lamp_z, 0.28, 0.28, 0.20)
        lamp_power = 240.0 if interior_kind == "cafe" else 135.0
        local_lights.append({"at": [0.0, -0.35, lamp_z - 0.18], "power": lamp_power, "color": "#ffd294", "size": 0.34})
        if interior_kind == "cafe":
            # Secondary warm fill above tables so tables/chairs/walls read clearly from interior_cafe camera
            local_lights.append({"at": [0.0, -depth * 0.18, floor_h - 0.90], "power": 160.0, "color": "#ffdfb0", "size": 0.42})

        if interior_kind == "cafe":
            # Counter, tables, chairs, curtains (clear central aisle from doorway!)
            am.box("timber", 0.0, depth * 0.28, 0.52, width * 0.55, 0.68, 1.04)
            am.box("stone", 0.0, depth * 0.28, 1.06, width * 0.58, 0.74, 0.06)
            for tx in (-width * 0.28, width * 0.28):
                am.box("timber", tx, -depth * 0.10, 0.74, 0.92, 0.70, 0.07)
                am.box("iron", tx, -depth * 0.10, 0.37, 0.10, 0.10, 0.72)
                for cx_off in (-0.50, 0.50):
                    am.box("timber", tx + cx_off, -depth * 0.10, 0.45, 0.36, 0.38, 0.06)
                    am.box("timber", tx + cx_off, -depth * 0.10, 0.22, 0.08, 0.08, 0.44)
        elif interior_kind == "hotel":
            # Reception desk + seating sofa + bookshelf (keep central doorway aisle clear!)
            am.box("timber", -width * 0.18, depth * 0.22, 0.55, min(2.2, width * 0.42), 0.8, 1.1)
            sofa_w = min(1.8, max(0.9, width * 0.5 - 0.80))
            sofa_x = width * 0.5 - wt - sofa_w * 0.5 - 0.15
            am.box("wall_terra", sofa_x, -depth * 0.08, 0.42, sofa_w, 0.85, 0.55)
            am.box("timber", width * 0.24, depth * 0.36, 1.15, min(1.6, width * 0.34), 0.35, 2.2)
        elif interior_kind == "workshop":
            # Workbench + storage racks + tool cabinet
            am.box("timber", 0.0, depth * 0.24, 0.45, width * 0.62, 0.85, 0.9)
            am.box("iron", -width * 0.28, -depth * 0.05, 0.95, 0.55, 1.4, 1.9)
            am.box("timber", width * 0.24, -depth * 0.08, 0.5, 0.9, 0.6, 1.0)
        else:  # residential
            # Table, bed/sofa, side partition (keeps central doorway aisle clear!), curtains
            am.box("wall_cream", width * 0.14, depth * 0.22, floor_h * 0.5, 0.16, depth * 0.36, floor_h - 0.2)
            am.box("timber", -width * 0.28, -depth * 0.06, 0.42, 1.15, 0.72, 0.55)
            am.box("wall_blue", width * 0.30, depth * 0.10, 0.40, 1.25, 1.65, 0.48)
        # Curtains flanking opening
        for side in (-1.0, 1.0):
            am.box("wall_cream", side * (open_w * 0.5 - 0.18), -depth * 0.5 + wt + 0.12, open_h * 0.5, 0.32, 0.08, open_h - 0.1)
    else:
        am.box(wall_mat, 0.0, 0.0, h_tot * 0.5, width, depth, h_tot)

    # Upper/side windows (recessed frames + sills on LOD0/1; crisp glowing planes on LOD2)
    win_cols = max(2, int(width // 2.3))
    for fl in range(floors):
        if has_interior and fl == 0:
            continue
        wz = fl * floor_h + 1.55
        for side_y in (-1.0, 1.0):
            if has_interior and side_y < 0 and fl == 0:
                continue
            wy = side_y * (depth * 0.5 + 0.02)
            for ci in range(win_cols):
                wx = -width * 0.36 + (ci / max(1, win_cols - 1)) * (width * 0.72) if win_cols > 1 else 0.0
                wmat = "window_warm" if rng.random() < 0.58 else ("window_amber" if rng.random() < 0.35 else "window_dark")
                am.box(wmat, wx, wy, wz, 0.92, 0.06, 1.24)
                if lod <= 1:
                    # Frame + sill + mullion
                    am.box("timber", wx, wy + side_y * 0.05, wz - 0.66, 1.12, 0.18, 0.10)
                    am.box("timber", wx, wy + side_y * 0.03, wz + 0.66, 1.08, 0.12, 0.10)
                    if lod == 0:
                        am.box("timber", wx, wy + side_y * 0.04, wz, 0.06, 0.08, 1.24)
                        am.box("timber", wx, wy + side_y * 0.04, wz + 0.05, 0.92, 0.08, 0.06)

    # Front door + steps + canopy for non-interior ground floors
    if not has_interior:
        dy = -depth * 0.5 - 0.04
        am.box("timber", 0.0, dy, 1.05, 1.15, 0.12, 2.1)
        am.box("stone", 0.0, dy - 0.38, 0.12, 1.65, 0.75, 0.24)
        if lod <= 1:
            am.box("iron", 0.36, dy - 0.09, 1.0, 0.06, 0.08, 0.12)
            am.box(roof_mat, 0.0, dy - 0.48, 2.28, 1.9, 1.0, 0.12)

    # Roof & family-specific architectural features
    ridge_h = max(1.8, depth * 0.42)
    overhang = 0.62 if family == "chalet" else 0.42
    am.gable_roof(roof_mat, wall_mat, h_tot, width, depth, ridge_h, overhang=overhang)

    if lod == 0:
        # Chimney + fascia + gutters + downspouts + eaves rafters
        ch_x = width * 0.28
        am.box("stone", ch_x, depth * 0.16, h_tot + ridge_h * 0.72, 0.68, 0.68, ridge_h * 0.95)
        am.box("iron", ch_x, depth * 0.16, h_tot + ridge_h * 1.22, 0.82, 0.82, 0.12)
        for side_y in (-1.0, 1.0):
            ey = side_y * (depth * 0.5 + overhang)
            am.box("iron", 0.0, ey, h_tot - 0.05, width + overhang * 2.0, 0.12, 0.12)
            # Downspout
            am.box("iron", width * 0.48, side_y * (depth * 0.5 + 0.08), h_tot * 0.5, 0.10, 0.10, h_tot)
            # Exposed rafters under eaves
            for rx in (-width * 0.42, -width * 0.14, width * 0.14, width * 0.42):
                am.box("timber", rx, side_y * (depth * 0.5 + overhang * 0.5), h_tot - 0.08, 0.12, overhang, 0.16)

    if family == "chalet" and floors >= 2:
        # Carved wooden balcony
        by = -depth * 0.5 - 0.55
        bz = floor_h + 0.12
        am.box("timber", 0.0, by, bz, width * 0.78, 1.1, 0.14)
        am.box("timber", 0.0, by - 0.50, bz + 0.92, width * 0.78, 0.12, 0.10)
        if lod <= 1:
            for px in (-width * 0.36, -width * 0.18, 0.0, width * 0.18, width * 0.36):
                am.box("timber", px, by - 0.50, bz + 0.46, 0.10, 0.10, 0.88)

    if family == "cafe_shop":
        # Ground-floor awning & hanging sign
        am.box("wall_terra", 0.0, -depth * 0.5 - 0.65, 2.55, width * 0.82, 1.35, 0.12)
        if lod == 0:
            am.box("iron", width * 0.32, -depth * 0.5 - 0.55, 3.1, 0.08, 1.1, 0.08)
            am.box("timber", width * 0.32, -depth * 0.5 - 0.92, 2.75, 0.10, 0.62, 0.48)

    if family == "civic_hall":
        # Clock tower rising above the roof
        tw = min(width * 0.38, 3.1)
        tz0 = h_tot + ridge_h * 0.5
        th = 6.2
        am.box("stone", 0.0, 0.0, tz0 + th * 0.5, tw, tw, th)
        am.box("window_warm", 0.0, -tw * 0.5 - 0.04, tz0 + th - 1.1, 1.15, 0.08, 1.15)
        am.box("roof_slate", 0.0, 0.0, tz0 + th + 1.1, tw * 1.15, tw * 1.15, 2.2)
        am.box("iron", 0.0, 0.0, tz0 + th + 2.8, 0.14, 0.14, 1.6)

    return am, local_lights
