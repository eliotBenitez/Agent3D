"""Generate the Mountain Town stress-test scene (projects/mountain_town).

Builds a detailed alpine valley town (metres, Z up) with zero external downloads:
- Sculpted valley terrain, rocky ridges, snow peaks, wet cobblestone roads
- Sinuous river with animated water shader + 2 arched stone/timber bridges
- 70+ buildings (chalets, townhouses, shops, town hall + clock tower, church,
  2 hero open-interior buildings behind transmissive glass) with glowing windows
- 200+ procedural multi-tier pine/spruce trees
- 6 vehicles with emissive headlights/taillights + 2 moored wooden boats
- Diagonal rain streaks, dusk sky, volumetric valley mist, 16 analytic lights
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import tempfile
import time
from pathlib import Path

from agent3d.assembly import execute_scene
from agent3d.glb_tools import write_scene_glb
from agent3d.hybrid import store_mesh_asset
from agent3d.mesh_io import build_mat_dict
from agent3d.mesh_stage import _MeshObj

WATER_Z = 0.0
TERRAIN_HALF = 80.0
TERRAIN_RES = 120
BRIDGE_YS = (-14.0, 14.0)

# Material definitions compatible with build_mat_dict (wet dusk look via clearcoat/low roughness).
MATS: dict[str, dict] = {
    "terrain_grass": {"color": "#263626", "material": {"roughness": 0.72, "clearcoat": 0.25}},
    "terrain_rock": {"color": "#3c4147", "material": {"roughness": 0.58, "clearcoat": 0.35}},
    "terrain_snow": {"color": "#cfdbe8", "material": {"roughness": 0.42, "clearcoat": 0.2}},
    "road_wet": {"color": "#252930", "material": {"roughness": 0.16, "clearcoat": 0.85}},
    "stone": {"color": "#4f5359", "material": {"roughness": 0.54, "clearcoat": 0.42}},
    "timber": {"color": "#4a3323", "material": {"roughness": 0.52, "clearcoat": 0.3}},
    "wall_cream": {"color": "#bfb6a6", "material": {"roughness": 0.68, "clearcoat": 0.15}},
    "wall_ochre": {"color": "#b09062", "material": {"roughness": 0.66, "clearcoat": 0.15}},
    "wall_timber": {"color": "#5e4029", "material": {"roughness": 0.62, "clearcoat": 0.25}},
    "wall_blue": {"color": "#5c7080", "material": {"roughness": 0.64, "clearcoat": 0.2}},
    "wall_terra": {"color": "#8c4f3d", "material": {"roughness": 0.66, "clearcoat": 0.18}},
    "roof_slate": {"color": "#2a313a", "material": {"roughness": 0.22, "clearcoat": 0.78}},
    "roof_terra": {"color": "#6e3828", "material": {"roughness": 0.28, "clearcoat": 0.68}},
    "window_warm": {
        "color": "#ffd194",
        "material": {"roughness": 0.18, "emissive": "#ffbe6b", "emission": 7.5},
    },
    "window_amber": {
        "color": "#ffab5c",
        "material": {"roughness": 0.2, "emissive": "#ff8d36", "emission": 5.2},
    },
    "window_dark": {
        "color": "#1a2636",
        "material": {"roughness": 0.06, "metallic": 0.15, "clearcoat": 0.9},
    },
    "glass": {
        "color": "#d6ecfa",
        "material": {"roughness": 0.04, "transmission": 0.92, "ior": 1.5},
    },
    "river": {
        "color": "#152a38",
        "metallic": 0.18,
        "material": {"roughness": 0.05, "transmission": 0.35, "ior": 1.33},
    },
    "bark": {"color": "#3d2d20", "material": {"roughness": 0.85}},
    "pine_dark": {"color": "#1a3022", "material": {"roughness": 0.64, "clearcoat": 0.22}},
    "pine_mid": {"color": "#25402b", "material": {"roughness": 0.62, "clearcoat": 0.22}},
    "iron": {"color": "#1e2228", "metallic": 0.85, "material": {"roughness": 0.28, "clearcoat": 0.4}},
    "lamp_glow": {
        "color": "#ffe0a8",
        "material": {"roughness": 0.1, "emissive": "#ffbe66", "emission": 16.0},
    },
    "car_red": {"color": "#8f2424", "metallic": 0.45, "material": {"roughness": 0.14, "clearcoat": 0.95}},
    "car_blue": {"color": "#26486e", "metallic": 0.45, "material": {"roughness": 0.15, "clearcoat": 0.95}},
    "car_silver": {"color": "#8c96a2", "metallic": 0.72, "material": {"roughness": 0.16, "clearcoat": 0.95}},
    "rubber": {"color": "#17191c", "material": {"roughness": 0.75}},
    "headlight": {
        "color": "#fff7e0",
        "material": {"roughness": 0.08, "emissive": "#ffefcc", "emission": 22.0},
    },
    "taillight": {
        "color": "#ff3b30",
        "material": {"roughness": 0.1, "emissive": "#ff2418", "emission": 14.0},
    },
    "rain_streak": {
        "color": "#a8c6e6",
        "material": {"roughness": 0.08, "transmission": 0.72, "ior": 1.33, "emissive": "#6d8fb8", "emission": 0.55},
    },
}


class MeshBucket:
    def __init__(self) -> None:
        self.vertices: list[tuple[float, float, float]] = []
        self.uv: list[tuple[float, float]] = []
        self.faces: list[tuple[int, int, int]] = []

    def add_vertex(self, pos, uv) -> int:
        idx = len(self.vertices)
        self.vertices.append(pos)
        self.uv.append(uv)
        return idx

    def quad_indexed(self, a: int, b: int, c: int, d: int) -> None:
        self.faces.append((a, b, c))
        self.faces.append((a, c, d))

    def tri(self, a, b, c, uv=((0.0, 0.0), (1.0, 0.0), (0.0, 1.0))):
        n = len(self.vertices)
        self.vertices.extend((a, b, c))
        self.uv.extend(uv)
        self.faces.append((n, n + 1, n + 2))

    def quad(self, a, b, c, d, uv=((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))):
        n = len(self.vertices)
        self.vertices.extend((a, b, c, d))
        self.uv.extend(uv)
        self.faces.append((n, n + 1, n + 2))
        self.faces.append((n, n + 2, n + 3))

    def box(self, cx, cy, cz, sx, sy, sz, yaw=0.0):
        c, s = math.cos(yaw), math.sin(yaw)
        self.oriented_box((cx, cy, cz), (c, s, 0.0), (-s, c, 0.0), (0.0, 0.0, 1.0), sx * 0.5, sy * 0.5, sz * 0.5)

    def oriented_box(self, origin, ux, uy, uz, hx, hy, hz):
        def add3(p, dx, dy, dz):
            return (
                p[0] + ux[0] * dx + uy[0] * dy + uz[0] * dz,
                p[1] + ux[1] * dx + uy[1] * dy + uz[1] * dz,
                p[2] + ux[2] * dx + uy[2] * dy + uz[2] * dz,
            )

        p = [
            add3(origin, -hx, -hy, -hz), add3(origin, hx, -hy, -hz),
            add3(origin, hx, hy, -hz), add3(origin, -hx, hy, -hz),
            add3(origin, -hx, -hy, hz), add3(origin, hx, -hy, hz),
            add3(origin, hx, hy, hz), add3(origin, -hx, hy, hz),
        ]
        self.quad(p[0], p[3], p[2], p[1])
        self.quad(p[4], p[5], p[6], p[7])
        self.quad(p[0], p[1], p[5], p[4])
        self.quad(p[2], p[3], p[7], p[6])
        self.quad(p[1], p[2], p[6], p[5])
        self.quad(p[3], p[0], p[4], p[7])

    def prism_cone(self, cx, cy, z0, z1, r0, r1, segs=7, tilt_x=0.0, tilt_y=0.0, phase=0.0, jagged=0.0):
        bot = []
        top = []
        for i in range(segs):
            a = phase + (2.0 * math.pi * i) / segs
            j = 1.0 + jagged * math.sin(i * 2.7 + phase * 3.1)
            ca, sa = math.cos(a), math.sin(a)
            bot.append((cx + r0 * j * ca, cy + r0 * j * sa, z0))
            top.append((cx + tilt_x + r1 * ca, cy + tilt_y + r1 * sa, z1))
        for i in range(segs):
            ni = (i + 1) % segs
            if r1 > 1e-4:
                self.quad(bot[i], bot[ni], top[ni], top[i])
            else:
                self.tri(bot[i], bot[ni], top[0])
        if r0 > 1e-4:
            cb = (cx, cy, z0)
            for i in range(segs):
                ni = (i + 1) % segs
                self.tri(cb, bot[ni], bot[i])

    def gable_roof(self, cx, cy, z_eave, sx, sy, ridge_h, yaw=0.0):
        """Pitched roof with ridge along local X axis."""
        hx, hy = sx * 0.5, sy * 0.5
        c, s = math.cos(yaw), math.sin(yaw)

        def xf(lx, ly, lz):
            return (cx + lx * c - ly * s, cy + lx * s + ly * c, z_eave + lz)

        e0 = xf(-hx, -hy, 0.0)
        e1 = xf(hx, -hy, 0.0)
        e2 = xf(hx, hy, 0.0)
        e3 = xf(-hx, hy, 0.0)
        r0 = xf(-hx, 0.0, ridge_h)
        r1 = xf(hx, 0.0, ridge_h)
        # Slopes
        self.quad(e0, e1, r1, r0)
        self.quad(e2, e3, r0, r1)
        # Slight soffit bottom faces so overhangs never show missing backs
        self.quad(e0, e3, e2, e1)
        # Gables
        self.tri(e3, e0, r0)
        self.tri(e1, e2, r1)


def river_x(y: float) -> float:
    return 7.5 * math.sin(y * 0.042) + 2.4 * math.sin(y * 0.105 + 0.6)


def river_dx_dy(y: float) -> float:
    return 7.5 * 0.042 * math.cos(y * 0.042) + 2.4 * 0.105 * math.cos(y * 0.105 + 0.6)


def river_hw(y: float) -> float:
    return 4.3 + 0.8 * math.sin(y * 0.075 + 1.1)


def west_road_x(y: float) -> float:
    return river_x(y) - river_hw(y) - 4.6


def east_road_x(y: float) -> float:
    return river_x(y) + river_hw(y) + 4.4


def road_yaw(y: float) -> float:
    """Return Z-yaw aligning local +Y with the river/road tangent (dx/dy, 1)."""
    return math.atan2(-river_dx_dy(y), 1.0)


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    t = max(0.0, min(1.0, (x - edge0) / max(edge1 - edge0, 1e-6)))
    return t * t * (3.0 - 2.0 * t)


def terrain_height(x: float, y: float) -> float:
    rx = river_x(y)
    hw = river_hw(y)
    dx = abs(x - rx)

    # Riverbed below WATER_Z rising smoothly to town terrace
    bank_t = _smoothstep(hw * 0.55, hw + 2.4, dx)
    bed_z = -1.6 + 0.18 * math.sin(x * 0.7 + y * 0.4)
    bench_z = 2.0 + 0.45 * math.sin(y * 0.065) + 0.25 * math.cos(x * 0.09)
    # Slight town elevation on east bank
    if x > rx:
        bench_z += 0.85

    # Valley walls & surrounding alpine ridges (wide bench holds 70+ alpine buildings)
    wall_start = hw + 28.0
    wall_t = _smoothstep(wall_start, 72.0, dx)
    ridge = (
        28.0 * (wall_t ** 1.35)
        + 7.5 * math.sin(y * 0.055 + 0.5) * wall_t
        + 4.5 * math.cos(x * 0.07 - y * 0.04) * wall_t
        + 2.4 * math.sin(x * 0.14 + y * 0.13) * _smoothstep(hw + 16.0, 54.0, dx)
    )
    # Distant northern amphitheater peak closing the valley horizon
    north_t = _smoothstep(34.0, 78.0, y)
    north_peak = 32.0 * (north_t ** 1.4) * (0.65 + 0.35 * math.cos(x * 0.055))
    # Subtle southern valley opening so the camera looks down the gorge
    south_drop = 6.0 * _smoothstep(-48.0, -78.0, y) * (1.0 - _smoothstep(0.0, 35.0, dx))
    # Gentle rocky micro-relief away from flat town core
    town_mask = _smoothstep(hw + 18.0, hw + 34.0, dx)
    detail = town_mask * (
        1.1 * math.sin(x * 0.27 + y * 0.21) + 0.65 * math.cos(x * 0.41 - y * 0.33)
    )

    z = bed_z * (1.0 - bank_t) + bench_z * bank_t + ridge + north_peak - south_drop + detail
    return z


def is_on_road(x: float, y: float) -> bool:
    if abs(x - west_road_x(y)) < 2.25 and abs(y) < 58.0:
        return True
    if abs(x - east_road_x(y)) < 2.05 and abs(y) < 54.0:
        return True
    # Town square plaza on west bank near Town Hall
    if abs(y + 1.5) < 6.0 and west_road_x(y) - 9.0 < x < west_road_x(y) + 2.5:
        return True
    # Bridge approach cross-roads
    for by in BRIDGE_YS:
        if abs(y - by) < 2.3 and west_road_x(by) - 2.0 <= x <= east_road_x(by) + 2.0:
            return True
    return False


class MountainTown:
    def __init__(self, seed: int = 42) -> None:
        self.rng = random.Random(seed)
        self.m: dict[str, MeshBucket] = {k: MeshBucket() for k in MATS}
        self.footprints: list[tuple[float, float, float]] = []  # (x, y, radius)
        self.lights: list[dict] = []
        self.stats = {
            "buildings": 0,
            "hero_interior_buildings": 0,
            "trees": 0,
            "vehicles": 0,
            "boats": 0,
            "rain_streaks": 0,
            "emissive_windows": 0,
        }

    def _add_light(self, at, power, color="#ffbe73", size=0.35, kind="point", **extra):
        if len(self.lights) >= 16:
            raise ValueError(f"Analytic light limit (16) exceeded while adding light at {at}")
        entry = {"kind": kind, "at": [round(v, 3) for v in at], "power": power, "color": color, "size": size}
        entry.update(extra)
        self.lights.append(entry)

    def _footprint_free(self, x: float, y: float, r: float, pad: float = 0.8) -> bool:
        for fx, fy, fr in self.footprints:
            if math.hypot(x - fx, y - fy) < (r + fr + pad):
                return False
        return True

    def build_terrain_and_river(self) -> None:
        n = TERRAIN_RES
        step = (2.0 * TERRAIN_HALF) / n
        pts = []
        for j in range(n + 1):
            row = []
            y = -TERRAIN_HALF + j * step
            for i in range(n + 1):
                x = -TERRAIN_HALF + i * step
                row.append((x, y, terrain_height(x, y)))
            pts.append(row)

        vert_cache: dict[str, dict[tuple[int, int], int]] = {}

        def vidx(mat_name: str, i: int, j: int, pos) -> int:
            cache = vert_cache.setdefault(mat_name, {})
            key = (i, j)
            idx = cache.get(key)
            if idx is None:
                idx = self.m[mat_name].add_vertex(pos, (pos[0] * 0.12, pos[1] * 0.12))
                cache[key] = idx
            return idx

        for j in range(n):
            for i in range(n):
                p00 = pts[j][i]
                p10 = pts[j][i + 1]
                p11 = pts[j + 1][i + 1]
                p01 = pts[j + 1][i]
                cx = 0.25 * (p00[0] + p10[0] + p11[0] + p01[0])
                cy = 0.25 * (p00[1] + p10[1] + p11[1] + p01[1])
                cz = 0.25 * (p00[2] + p10[2] + p11[2] + p01[2])

                # Estimate slope magnitude
                dzdx = ((p10[2] - p00[2]) + (p11[2] - p01[2])) * 0.5 / step
                dzdy = ((p01[2] - p00[2]) + (p11[2] - p10[2])) * 0.5 / step
                slope = math.hypot(dzdx, dzdy)

                if is_on_road(cx, cy) and cz > WATER_Z + 0.6:
                    mat = "road_wet"
                elif cz > 18.5 - 2.0 * slope:
                    mat = "terrain_snow"
                elif slope > 0.62 or cz < WATER_Z + 0.65:
                    mat = "terrain_rock"
                else:
                    mat = "terrain_grass"

                self.m[mat].quad_indexed(
                    vidx(mat, i, j, p00),
                    vidx(mat, i + 1, j, p10),
                    vidx(mat, i + 1, j + 1, p11),
                    vidx(mat, i, j + 1, p01),
                )

        # Sinuous river surface mesh following the gorge (indexed grid)
        ny = 120
        nx = 10
        y0, y1 = -TERRAIN_HALF + 1.0, TERRAIN_HALF - 1.0
        river_grid: list[list[int]] = []
        for j in range(ny + 1):
            y = y0 + (y1 - y0) * (j / ny)
            rx = river_x(y)
            hw = river_hw(y) + 1.1
            row_idx: list[int] = []
            for i in range(nx + 1):
                u = -1.0 + 2.0 * (i / nx)
                row_idx.append(self.m["river"].add_vertex((rx + u * hw, y, WATER_Z), (u, y * 0.2)))
            river_grid.append(row_idx)
        for j in range(ny):
            for i in range(nx):
                self.m["river"].quad_indexed(
                    river_grid[j][i],
                    river_grid[j][i + 1],
                    river_grid[j + 1][i + 1],
                    river_grid[j + 1][i],
                )

    def build_bridges(self) -> None:
        for by in BRIDGE_YS:
            x_w = west_road_x(by) - 1.4
            x_e = east_road_x(by) + 1.4
            span = x_e - x_w
            cx = 0.5 * (x_w + x_e)
            deck_w = 4.2
            zw = terrain_height(x_w, by)
            ze = terrain_height(x_e, by)
            base_z = max(zw, ze) + 0.15
            segs = 14
            for i in range(segs):
                t0 = i / segs
                t1 = (i + 1) / segs
                tm = 0.5 * (t0 + t1)
                xa = x_w + span * t0
                xb = x_w + span * t1
                xm = 0.5 * (xa + xb)
                arch = 1.65 * math.sin(math.pi * tm)
                z_deck = base_z + arch
                seg_len = (xb - xa) + 0.08
                # Stone deck slab
                self.m["road_wet"].box(xm, by, z_deck, seg_len, deck_w - 0.5, 0.35)
                # Arch rib under deck
                self.m["stone"].box(xm, by, z_deck - 0.55, seg_len, deck_w, 0.85)
                # Parapets
                for sy in (-1.0, 1.0):
                    self.m["stone"].box(xm, by + sy * (deck_w * 0.5 - 0.18), z_deck + 0.52, seg_len, 0.36, 0.82)
                    self.m["timber"].box(xm, by + sy * (deck_w * 0.5 - 0.18), z_deck + 0.96, seg_len, 0.44, 0.1)

            # Bridge piers near both banks
            for tx in (0.14, 0.86):
                px = x_w + span * tx
                pz = terrain_height(px, by)
                pier_top = base_z + 1.65 * math.sin(math.pi * tx) - 0.3
                h = max(1.0, pier_top - (pz - 1.5))
                self.m["stone"].box(px, by, (pz - 1.5) + h * 0.5, 1.25, deck_w + 0.6, h)

            # Lantern posts on bridge corners
            for tx in (0.28, 0.72):
                px = x_w + span * tx
                z_deck = base_z + 1.65 * math.sin(math.pi * tx)
                for sy in (-1.0, 1.0):
                    py = by + sy * (deck_w * 0.5 - 0.18)
                    self.m["iron"].box(px, py, z_deck + 1.85, 0.12, 0.12, 1.9)
                    self.m["lamp_glow"].box(px, py, z_deck + 2.82, 0.24, 0.24, 0.32)
                    self.m["iron"].box(px, py, z_deck + 3.04, 0.36, 0.36, 0.08)

            # Add 2 analytic warm bridge lights per bridge
            self._add_light([cx - 2.0, by - 2.1, base_z + 4.2], 240.0, "#ffbe73", 0.32)
            self._add_light([cx + 2.0, by + 2.1, base_z + 4.2], 240.0, "#ffbe73", 0.32)
            self.footprints.append((cx, by, span * 0.52))

    def _add_windows(self, cx, cy, z0, sx, sy, floors, floor_h, yaw, lit_prob=0.68):
        c, s = math.cos(yaw), math.sin(yaw)

        def xf(lx, ly, lz):
            return (cx + lx * c - ly * s, cy + lx * s + ly * c, z0 + lz)

        def add_win_on_face(lx, ly, lz, w, h, face_nx, face_ny):
            is_lit = self.rng.random() < lit_prob
            mat = ("window_warm" if self.rng.random() < 0.72 else "window_amber") if is_lit else "window_dark"
            if is_lit:
                self.stats["emissive_windows"] += 1
            # Slight outward offset so window avoids z-fighting
            ox, oy = lx + face_nx * 0.05, ly + face_ny * 0.05
            if abs(face_ny) > 0.5:
                self.m[mat].box(*xf(ox, oy, lz), w, 0.06, h, yaw=yaw)
                self.m["timber"].box(*xf(lx + face_nx * 0.03, ly + face_ny * 0.03, lz), w + 0.14, 0.08, h + 0.14, yaw=yaw)
            else:
                self.m[mat].box(*xf(ox, oy, lz), 0.06, w, h, yaw=yaw)
                self.m["timber"].box(*xf(lx + face_nx * 0.03, ly + face_ny * 0.03, lz), 0.08, w + 0.14, h + 0.14, yaw=yaw)

        nx_w = max(1, int(sx / 2.2))
        ny_w = max(1, int(sy / 2.2))
        for fl in range(floors):
            lz = (fl + 0.55) * floor_h
            for i in range(nx_w):
                lx = -sx * 0.5 + (i + 0.5) * (sx / nx_w)
                add_win_on_face(lx, -sy * 0.5, lz, 0.85, 1.05, 0.0, -1.0)
                add_win_on_face(lx, sy * 0.5, lz, 0.85, 1.05, 0.0, 1.0)
            for j in range(ny_w):
                ly = -sy * 0.5 + (j + 0.5) * (sy / ny_w)
                add_win_on_face(-sx * 0.5, ly, lz, 0.82, 1.05, -1.0, 0.0)
                add_win_on_face(sx * 0.5, ly, lz, 0.82, 1.05, 1.0, 0.0)

    @staticmethod
    def _foundation_bounds(cx: float, cy: float, sx: float, sy: float, yaw: float) -> tuple[float, float]:
        """Return (z_min, z_max) of terrain sampled across the 4 rotated building corners."""
        c, s = math.cos(yaw), math.sin(yaw)
        hx, hy = sx * 0.5, sy * 0.5
        zs = [
            terrain_height(cx + lx * c - ly * s, cy + lx * s + ly * c)
            for lx in (-hx, hx)
            for ly in (-hy, hy)
        ]
        return min(zs), max(zs)

    def _add_building(self, cx, cy, sx, sy, floors, yaw, wall_mat, roof_mat, chimney=True, lit_prob=0.68):
        floor_h = self.rng.uniform(2.55, 2.95)
        h = floors * floor_h
        z_min, z_max = self._foundation_bounds(cx, cy, sx, sy, yaw)
        z_base = z_max + 0.15
        # Foundation extends well below lowest terrain corner
        skirt_bot = z_min - 1.6
        skirt_h = max(0.8, z_base - skirt_bot)
        self.m["stone"].box(cx, cy, skirt_bot + skirt_h * 0.5, sx + 0.18, sy + 0.18, skirt_h, yaw=yaw)
        # Main wall body
        self.m[wall_mat].box(cx, cy, z_base + h * 0.5, sx, sy, h, yaw=yaw)
        # Timber trim belt between stories
        for fl in range(1, floors):
            self.m["timber"].box(cx, cy, z_base + fl * floor_h, sx + 0.12, sy + 0.12, 0.16, yaw=yaw)
        # Pitched roof with generous alpine overhang
        ridge_h = max(1.6, sy * 0.42)
        self.m[roof_mat].gable_roof(cx, cy, z_base + h, sx + 0.9, sy + 1.05, ridge_h, yaw=yaw)
        # Chimney
        if chimney:
            c, s = math.cos(yaw), math.sin(yaw)
            chx = cx + (sx * 0.22) * c - (-sy * 0.18) * s
            chy = cy + (sx * 0.22) * s + (-sy * 0.18) * c
            self.m["stone"].box(chx, chy, z_base + h + ridge_h * 0.65, 0.65, 0.65, ridge_h * 0.9 + 0.7, yaw=yaw)
        self._add_windows(cx, cy, z_base, sx, sy, floors, floor_h, yaw, lit_prob=lit_prob)
        self.stats["buildings"] += 1
        self.footprints.append((cx, cy, 0.5 * math.hypot(sx, sy)))

    def _add_hero_interior_building(self, cx, cy, sx, sy, yaw, wall_mat, roof_mat):
        """Foreground tavern/shop with recessed open interior room behind transmissive glass."""
        z_min, z_max = self._foundation_bounds(cx, cy, sx, sy, yaw)
        z_ground = z_max + 0.15
        h_gf = 3.2
        h_up = 2.8
        wall_t = 0.25
        # Foundation skirt grounded below all 4 rotated terrain corners so slope never clips floor
        skirt_bot = z_min - 1.6
        skirt_h = max(0.8, z_ground - skirt_bot)
        self.m["stone"].box(cx, cy, skirt_bot + skirt_h * 0.5, sx + 0.2, sy + 0.2, skirt_h, yaw=yaw)

        c, s = math.cos(yaw), math.sin(yaw)

        def xf(lx, ly, lz):
            return (cx + lx * c - ly * s, cy + lx * s + ly * c, z_ground + lz)

        # Ground floor shell: open on local -Y face toward river/camera
        self.m["timber"].box(*xf(0, 0, 0.06), sx - 0.1, sy - 0.1, 0.12, yaw=yaw)
        self.m["wall_cream"].box(*xf(0, sy * 0.5 - wall_t * 0.5, h_gf * 0.5), sx, wall_t, h_gf, yaw=yaw)
        self.m["wall_cream"].box(*xf(-sx * 0.5 + wall_t * 0.5, 0, h_gf * 0.5), wall_t, sy, h_gf, yaw=yaw)
        self.m["wall_cream"].box(*xf(sx * 0.5 - wall_t * 0.5, 0, h_gf * 0.5), wall_t, sy, h_gf, yaw=yaw)
        self.m["wall_cream"].box(*xf(0, 0, h_gf - 0.08), sx, sy, 0.16, yaw=yaw)
        # Exterior cladding on back & sides
        self.m[wall_mat].box(*xf(0, sy * 0.5 + 0.04, h_gf * 0.5), sx + 0.16, 0.12, h_gf, yaw=yaw)
        self.m[wall_mat].box(*xf(-sx * 0.5 - 0.04, 0, h_gf * 0.5), 0.12, sy + 0.16, h_gf, yaw=yaw)
        self.m[wall_mat].box(*xf(sx * 0.5 + 0.04, 0, h_gf * 0.5), 0.12, sy + 0.16, h_gf, yaw=yaw)
        # Interior table & bar counter
        self.m["timber"].box(*xf(0, sy * 0.18, 0.55), sx * 0.55, 0.9, 1.1, yaw=yaw)
        self.m["timber"].box(*xf(-sx * 0.22, -sy * 0.15, 0.42), 1.4, 0.85, 0.84, yaw=yaw)
        # Warm glowing ceiling lamp fixture inside the open room
        self.m["lamp_glow"].box(*xf(0, 0, h_gf - 0.35), 0.8, 0.8, 0.16, yaw=yaw)
        # Transmissive glass front pane + mullions
        self.m["glass"].box(*xf(0, -sy * 0.5 + 0.08, h_gf * 0.5), sx - 0.6, 0.06, h_gf - 0.45, yaw=yaw)
        for mx in (-sx * 0.5 + 0.2, 0.0, sx * 0.5 - 0.2):
            self.m["timber"].box(*xf(mx, -sy * 0.5 + 0.05, h_gf * 0.5), 0.2, 0.18, h_gf, yaw=yaw)
        self.m["timber"].box(*xf(0, -sy * 0.5 + 0.05, h_gf - 0.12), sx, 0.2, 0.24, yaw=yaw)

        # Upper floor + pitched roof
        self.m[wall_mat].box(*xf(0, 0, h_gf + h_up * 0.5), sx + 0.15, sy + 0.15, h_up, yaw=yaw)
        self.m[roof_mat].gable_roof(cx, cy, z_ground + h_gf + h_up, sx + 1.0, sy + 1.1, sy * 0.45, yaw=yaw)
        self._add_windows(cx, cy, z_ground + h_gf, sx + 0.15, sy + 0.15, 1, h_up, yaw, lit_prob=0.85)

        # Place an analytic light inside the hero interior
        lp = xf(0, -0.2, h_gf - 0.75)
        self._add_light(list(lp), 420.0, "#ffba6b", 0.45)

        self.stats["buildings"] += 1
        self.stats["hero_interior_buildings"] += 1
        self.footprints.append((cx, cy, 0.5 * math.hypot(sx, sy)))

    def build_landmarks(self) -> None:
        # Town Hall with Clock Tower on the west square
        th_y = -2.0
        th_x = west_road_x(th_y) - 10.5
        th_z = terrain_height(th_x, th_y) + 0.2
        self._add_building(th_x, th_y, 9.5, 7.2, 3, yaw=0.05, wall_mat="wall_cream", roof_mat="roof_slate", chimney=False, lit_prob=0.88)
        # Clock tower rising from center
        tw_h = 12.5
        self.m["stone"].box(th_x, th_y, th_z + 7.5 + tw_h * 0.5, 3.3, 3.3, tw_h)
        for dx, dy in ((0, -1.7), (0, 1.7), (-1.7, 0), (1.7, 0)):
            sx = 1.55 if dy != 0 else 0.08
            sy = 0.08 if dy != 0 else 1.55
            self.m["lamp_glow"].box(th_x + dx, th_y + dy, th_z + 17.5, sx, sy, 1.55)
        self.m["roof_slate"].prism_cone(th_x, th_y, th_z + 20.0, th_z + 26.8, 2.35, 0.06, segs=4, phase=math.pi * 0.25)

        # Town square warm lantern right in front of Town Hall (16th analytic light)
        self._add_light([th_x + 5.2, th_y, th_z + 4.4], 320.0, "#ffbe73", 0.35)

        # Alpine Church with tall spire on the east bank terrace
        ch_y = 6.5
        ch_x = east_road_x(ch_y) + 11.5
        ch_z = terrain_height(ch_x, ch_y) + 0.2
        self._add_building(ch_x, ch_y, 7.0, 10.5, 2, yaw=-0.06, wall_mat="wall_cream", roof_mat="roof_slate", chimney=False, lit_prob=0.9)
        sp_x, sp_y = ch_x - 0.3, ch_y - 3.6
        self.m["wall_cream"].box(sp_x, sp_y, ch_z + 7.5, 3.0, 3.0, 15.0)
        self.m["window_amber"].box(sp_x - 1.53, sp_y, ch_z + 12.2, 0.06, 0.9, 1.8)
        self.m["window_amber"].box(sp_x, sp_y - 1.53, ch_z + 12.2, 0.9, 0.06, 1.8)
        self.m["roof_slate"].prism_cone(sp_x, sp_y, ch_z + 15.0, ch_z + 25.5, 2.1, 0.05, segs=8)

        # 2 Hero Foreground Open-Interior Buildings visible early in the flythrough
        h1_y = -21.0
        h1_x = west_road_x(h1_y) - 6.2
        self._add_hero_interior_building(h1_x, h1_y, 6.4, 5.2, yaw=0.14, wall_mat="wall_ochre", roof_mat="roof_terra")

        h2_y = -18.5
        h2_x = east_road_x(h2_y) + 6.4
        self._add_hero_interior_building(h2_x, h2_y, 6.0, 5.0, yaw=-0.2, wall_mat="wall_timber", roof_mat="roof_slate")

    def build_town_buildings(self) -> None:
        wall_palette = ["wall_cream", "wall_ochre", "wall_timber", "wall_blue", "wall_terra"]
        roof_palette = ["roof_slate", "roof_terra"]

        # Deterministic structured rows along both riverbanks first (dense alpine village fabric)
        for bank in (-1, 1):
            for tier_offset in (5.6, 11.4, 17.6, 24.2):
                y = -54.0
                while y <= 54.0:
                    y_j = y + self.rng.uniform(-1.1, 1.1)
                    if bank < 0:
                        bx = west_road_x(y_j) - tier_offset + self.rng.uniform(-0.8, 0.8)
                    else:
                        bx = east_road_x(y_j) + tier_offset + self.rng.uniform(-0.8, 0.8)
                    sx = self.rng.uniform(3.8, 5.6)
                    sy = self.rng.uniform(3.4, 4.9)
                    rad = 0.45 * math.hypot(sx, sy)
                    y += self.rng.uniform(5.2, 6.8)

                    if abs(bx) > 56.0 or abs(y_j) > 56.0:
                        continue
                    if is_on_road(bx, y_j):
                        continue
                    if terrain_height(bx, y_j) < WATER_Z + 0.9 or terrain_height(bx, y_j) > 18.0:
                        continue
                    if not self._footprint_free(bx, y_j, rad, pad=0.32):
                        continue

                    # Keep slight street orientation aligned with river/road tangent
                    yaw = road_yaw(y_j) + self.rng.uniform(-0.12, 0.12)
                    floors = self.rng.choices([1, 2, 3], weights=[0.22, 0.56, 0.22])[0]
                    wall_mat = self.rng.choice(wall_palette)
                    roof_mat = self.rng.choice(roof_palette)
                    self._add_building(bx, y_j, sx, sy, floors, yaw, wall_mat, roof_mat, lit_prob=0.70)

        # Fill hillside chalets until ~78 buildings
        attempts = 0
        while self.stats["buildings"] < 78 and attempts < 800:
            attempts += 1
            side = self.rng.choice((-1, 1))
            y = self.rng.uniform(-52.0, 52.0)
            off = self.rng.uniform(12.0, 34.0)
            bx = (west_road_x(y) - off) if side < 0 else (east_road_x(y) + off)
            sx = self.rng.uniform(3.9, 5.4)
            sy = self.rng.uniform(3.5, 4.7)
            rad = 0.45 * math.hypot(sx, sy)
            z = terrain_height(bx, y)
            if z < 1.2 or z > 19.0 or is_on_road(bx, y) or not self._footprint_free(bx, y, rad, pad=0.45):
                continue
            yaw = self.rng.uniform(-0.35, 0.35)
            self._add_building(
                bx, y, sx, sy,
                floors=self.rng.choice([1, 2]),
                yaw=yaw,
                wall_mat=self.rng.choice(["wall_timber", "wall_cream", "wall_ochre"]),
                roof_mat=self.rng.choice(roof_palette),
                lit_prob=0.66,
            )

    def build_streetlights(self) -> None:
        # Place visible poles along west & east roads with arms reaching over the road
        pole_positions = []
        for y in range(-36, 38, 12):
            pole_positions.append((west_road_x(y) + 2.15, float(y), -1.0))
            if y % 24 == 0:
                pole_positions.append((east_road_x(y) - 2.05, float(y), 1.0))

        for px, py, arm_dir in pole_positions:
            pz = terrain_height(px, py)
            self.m["iron"].box(px, py, pz + 2.1, 0.12, 0.12, 4.2)
            self.m["iron"].box(px + arm_dir * 0.25, py, pz + 4.15, 0.65, 0.1, 0.1)
            self.m["lamp_glow"].box(px + arm_dir * 0.45, py, pz + 3.92, 0.26, 0.26, 0.34)

        # Promote well-spaced central streetlights to analytic lights (respect 16-light cap)
        analytic_ys = (-30, -18, -6, 6, 18, 30)
        for y in analytic_ys:
            px = west_road_x(y) + 1.8
            pz = terrain_height(px, y)
            self._add_light([px, float(y), pz + 3.9], 290.0, "#ffbe73", 0.35)
        for y in (-6, 18):
            px = east_road_x(y) - 1.8
            pz = terrain_height(px, y)
            self._add_light([px, float(y), pz + 3.9], 260.0, "#ffbe73", 0.35)

    def _add_pine(self, x: float, y: float, height: float) -> None:
        z = terrain_height(x, y) - 0.35
        r_trunk = height * 0.032
        tilt_x = self.rng.uniform(-0.18, 0.18)
        tilt_y = self.rng.uniform(-0.18, 0.18)
        self.m["bark"].prism_cone(x, y, z, z + height * 0.72, r_trunk, r_trunk * 0.25, segs=5, tilt_x=tilt_x, tilt_y=tilt_y)

        foliage_mat = "pine_dark" if self.rng.random() < 0.58 else "pine_mid"
        tiers = 4 if height < 7.5 else 5
        for t in range(tiers):
            ft = t / tiers
            tz0 = z + height * (0.20 + 0.62 * ft)
            tz1 = tz0 + height * (0.34 - 0.04 * ft)
            r0 = height * (0.27 - 0.18 * ft) * self.rng.uniform(0.9, 1.12)
            self.m[foliage_mat].prism_cone(
                x + tilt_x * ft * 0.6,
                y + tilt_y * ft * 0.6,
                tz0, tz1, r0, 0.02,
                segs=7,
                phase=self.rng.uniform(0.0, math.tau),
                jagged=0.14,
            )
        self.stats["trees"] += 1

    def build_forest(self, target_trees: int = 230) -> None:
        attempts = 0
        while self.stats["trees"] < target_trees and attempts < 4000:
            attempts += 1
            x = self.rng.uniform(-68.0, 68.0)
            y = self.rng.uniform(-66.0, 68.0)
            dx = abs(x - river_x(y))
            if dx < river_hw(y) + 2.8:
                continue
            z = terrain_height(x, y)
            if z < 0.8 or z > 20.5:
                continue
            if is_on_road(x, y):
                continue
            if not self._footprint_free(x, y, 1.35, pad=0.35):
                continue
            h = self.rng.uniform(4.8, 11.4)
            self._add_pine(x, y, h)
            self.footprints.append((x, y, 1.25))

    def _add_vehicle(self, x: float, y: float, z: float, yaw: float, body_mat: str, is_van: bool = False) -> None:
        length = 4.45 if is_van else 3.95
        width = 1.85 if is_van else 1.72
        chassis_h = 0.72
        cabin_h = 0.92 if is_van else 0.56
        cabin_l = 3.1 if is_van else 2.05

        c, s = math.cos(yaw), math.sin(yaw)

        def xf(lx, ly, lz):
            return (x + lx * c - ly * s, y + lx * s + ly * c, z + lz)

        # Lower body
        self.m[body_mat].box(*xf(0, 0, 0.36 + chassis_h * 0.5), width, length, chassis_h, yaw=yaw)
        # Upper cabin
        self.m[body_mat].box(*xf(0, -0.15 if not is_van else -0.25, 0.36 + chassis_h + cabin_h * 0.5), width * 0.88, cabin_l, cabin_h, yaw=yaw)
        # Windshield & rear glass
        self.m["window_dark"].box(*xf(0, -0.15 + cabin_l * 0.5 + 0.02, 0.36 + chassis_h + cabin_h * 0.45), width * 0.8, 0.08, cabin_h * 0.72, yaw=yaw)
        # Wheels
        for wx in (-width * 0.46, width * 0.46):
            for wy in (-length * 0.31, length * 0.31):
                self.m["rubber"].box(*xf(wx, wy, 0.34), 0.24, 0.66, 0.66, yaw=yaw)
        # Emissive headlights (front +Y local) & taillights (rear -Y local)
        for lx in (-width * 0.34, width * 0.34):
            self.m["headlight"].box(*xf(lx, length * 0.5 + 0.03, 0.66), 0.28, 0.08, 0.18, yaw=yaw)
            self.m["taillight"].box(*xf(lx, -length * 0.5 - 0.03, 0.68), 0.32, 0.08, 0.14, yaw=yaw)
        self.stats["vehicles"] += 1

    def _add_boat(self, x: float, y: float, yaw: float) -> None:
        self.m["wall_timber"].box(x, y, WATER_Z + 0.24, 1.45, 3.8, 0.48, yaw=yaw)
        c, s = math.cos(yaw), math.sin(yaw)
        self.m["wall_timber"].box(x, y, WATER_Z + 0.48, 1.15, 1.2, 0.22, yaw=yaw)
        # Warm bow lantern
        self.m["lamp_glow"].box(x + 1.5 * (-s), y + 1.5 * c, WATER_Z + 0.78, 0.22, 0.22, 0.28, yaw=yaw)
        self.stats["boats"] += 1

    def build_vehicles_and_boats(self) -> None:
        car_specs = [
            (-26.0, "west", "car_red", False),
            (-17.0, "west", "car_silver", False),
            (-5.0, "west", "car_blue", True),
            (8.0, "west", "iron", False),
            (20.0, "east", "car_silver", False),
        ]
        for y, bank, mat, is_van in car_specs:
            x = (west_road_x(y) - 0.75) if bank == "west" else (east_road_x(y) + 0.55)
            z = terrain_height(x, y)
            yaw = road_yaw(y)
            if bank == "east":
                yaw += math.pi
            self._add_vehicle(x, y, z, yaw, mat, is_van=is_van)

        # One vehicle crossing the south bridge
        by = BRIDGE_YS[0]
        bx = 0.5 * (west_road_x(by) + east_road_x(by))
        bz = max(terrain_height(west_road_x(by) - 1.4, by), terrain_height(east_road_x(by) + 1.4, by)) + 1.82
        self._add_vehicle(bx, by + 0.65, bz, yaw=-math.pi * 0.5, body_mat="car_red", is_van=False)

        # 2 moored river boats
        for by in (-23.0, 2.5):
            bx = river_x(by) + (river_hw(by) - 1.6) * (-1 if by < 0 else 1)
            self._add_boat(bx, by, yaw=road_yaw(by) + 0.15)

    def build_rain(self, count: int = 240) -> None:
        # Thin diagonal rain streaks across the flythrough corridor so dusk rain reads cleanly
        ux = (1.0, 0.0, 0.0)
        dy_slant, dz_slant = 0.14, 0.99
        uy = (0.0, dz_slant, -dy_slant)
        uz = (0.0, dy_slant, dz_slant)
        for _ in range(count):
            rx = self.rng.uniform(-22.0, 20.0)
            ry = self.rng.uniform(-44.0, 26.0)
            rz = self.rng.uniform(2.0, 22.0)
            length = self.rng.uniform(0.65, 1.35)
            self.m["rain_streak"].oriented_box((rx, ry, rz), ux, uy, uz, 0.011, 0.008, length * 0.5)
            self.stats["rain_streaks"] += 1

    def build_all(self) -> None:
        # Reserve the 1st light slot for the cool blue-hour dusk key (max 16 analytic lights)
        self._add_light(
            [-35.0, -28.0, 48.0],
            4.2,
            color="#8fb4e8",
            size=1.0,
            kind="sun",
            look=[0.0, 0.0, 4.0],
        )
        self.build_terrain_and_river()
        self.build_bridges()
        self.build_landmarks()
        self.build_town_buildings()
        self.build_streetlights()
        self.build_forest(target_trees=230)
        self.build_vehicles_and_boats()
        self.build_rain(count=300)

    def objects(self):
        for name, bucket in self.m.items():
            if not bucket.faces:
                continue
            item = MATS[name]
            mat = build_mat_dict(name, item)
            yield name, _MeshObj("p_" + name, bucket.vertices, bucket.faces, mat, uvs=bucket.uv), item


def flythrough_camera(t: float) -> dict:
    """Smooth valley flythrough: swoops over river, approaches south bridge, pans across town square."""
    # t in [0, 1]
    s = t * t * (3.0 - 2.0 * t)
    at = [
        -12.5 + 16.0 * s + 3.5 * math.sin(math.pi * t),
        -46.0 + 38.0 * s,
        16.5 - 8.2 * s + 1.2 * math.sin(math.pi * 2.0 * t),
    ]
    look = [
        river_x(-8.0 + 18.0 * s) - 2.5 * math.sin(math.pi * t),
        -14.0 + 26.0 * s,
        4.2 + 1.4 * s,
    ]
    return {
        "at": [round(v, 3) for v in at],
        "look": [round(v, 3) for v in look],
        "fov": 42.0,
        "aperture": 0.0,
        "focus": 30.0,
    }


def town_scene(lights: list[dict]) -> dict:
    return {
        "camera": flythrough_camera(0.0),
        "world": {
            "top": "#0b172a",
            "horizon": "#2a4161",
            "bottom": "#0e1520",
            "strength": 0.85,
            "mist": {
                "center": [0.0, 2.0, 12.0],
                "size": [150.0, 150.0, 48.0],
                "color": "#4f6d91",
                "density": 0.008,
                "anisotropy": 0.35,
            },
        },
        "lights": lights,
        "render": {
            "engine": "agent3d_gpu",
            "tonemap": "agx",
            "look": "AgX - Medium High Contrast",
            "exposure": 0.2,
            "volume_bounces": 0,
            "water_material": "m_river",
            "bloom": 0.0,
            "spp": 8,
        },
    }


def build(project_dir: Path) -> tuple[dict, dict]:
    t0 = time.perf_counter()
    town = MountainTown(seed=42)
    town.build_all()

    imports = {}
    total_verts = 0
    total_faces = 0
    total_glb_bytes = 0
    bucket_count = 0
    with tempfile.TemporaryDirectory() as td:
        for name, mesh, settings in town.objects():
            tmp = Path(td) / f"{name}.glb"
            write_scene_glb([mesh], tmp)
            raw = tmp.read_bytes()
            src = store_mesh_asset(project_dir, tmp.name, raw)
            imports[name] = {"file": src["file"], "sha256": src["sha256"], **settings}
            total_verts += len(town.m[name].vertices)
            total_faces += len(town.m[name].faces)
            total_glb_bytes += len(raw)
            bucket_count += 1

    build_s = time.perf_counter() - t0
    doc = {
        "mode": "solid",
        "objects": {},
        "params": {},
        "imports": imports,
        "scene": town_scene(town.lights),
    }
    stats = {
        **town.stats,
        "analytic_lights": len(town.lights),
        "mesh_buckets": bucket_count,
        "total_vertices": total_verts,
        "total_triangles": total_faces,
        "glb_size_mb": round(total_glb_bytes / (1024 * 1024), 3),
        "build_seconds": round(build_s, 3),
    }
    return doc, stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path, nargs="?", default=Path("projects/mountain_town"))
    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace an existing project directory (must be empty or contain assembly.json).",
    )
    args = parser.parse_args()
    project_dir = args.project.resolve()
    if project_dir.exists():
        if not project_dir.is_dir():
            raise SystemExit(f"Target path exists and is not a directory: {project_dir}")
        entries = list(project_dir.iterdir())
        if entries:
            if not args.force:
                raise SystemExit(
                    f"Target directory is not empty: {project_dir}. Pass --force to rebuild it."
                )
            if not (project_dir / "assembly.json").is_file():
                raise SystemExit(
                    f"Refusing to remove non-project directory without assembly.json: {project_dir}"
                )
            shutil.rmtree(project_dir)
    project_dir.mkdir(parents=True, exist_ok=True)
    doc, stats = build(project_dir)
    rev = execute_scene(project_dir, "apply", doc, expected=0)
    (project_dir / "stats.json").write_text(json.dumps(stats, indent=2))
    print(f"Built {project_dir} ({rev['file']})")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
