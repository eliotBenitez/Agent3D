"""Generate Mountain Town 2 (projects/mountain_town_v2) using reusable Agent3D engine modules.

Uses:
- src/agent3d/terrain.py        (alpine valley heightfield, thermal erosion, biomes, weather presets)
- src/agent3d/town_arch.py      (5 architectural families, 3 LODs, 22 detailed interiors, blake2b seeds)
- src/agent3d/foliage.py        (spruce/pine/larch 3-LOD tree prototypes + shrubs)
- src/agent3d/town_materials.py (procedural linear-space PBR textures: base, normal, ORM, height, alpha mask)
- src/agent3d/lod.py            (LOD hysteresis, InstanceRecord, CellGrid spatial partitioning)

Preserves projects/mountain_town/ untouched. Supports profiles: preview, final, stress.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

import sys
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from agent3d.assembly import execute_scene
from agent3d.foliage import build_shrub_prototype, build_tree_prototype
from agent3d.glb_tools import write_scene_glb
from agent3d.hybrid import store_mesh_asset
from agent3d.lod import CellGrid, InstanceRecord, compute_lod_updates
from agent3d.mesh_io import build_mat_dict
from agent3d.mesh_stage import _MeshObj
from agent3d.terrain import (
    WEATHER_PRESETS,
    alpine_height_base,
    apply_thermal_erosion,
    apply_weather_to_doc,
    biome_for_sample,
    east_road_x,
    rain_particle_position,
    river_hw,
    river_surface_height,
    river_x,
    road_yaw,
    west_road_x,
)
from agent3d.town_arch import BUILDING_FAMILIES, build_building_prototype, stable_seed
from agent3d.town_materials import build_pbr_bundle, generate_pbr_set

WATER_Z = 0.0
TERRAIN_HALF = 88.0
BRIDGE_YS = (-14.0, 14.0)

PROFILES: dict[str, dict[str, Any]] = {
    "preview": {"terrain_res": 96, "buildings": 78, "interiors": 20, "trees": 600, "shrubs": 120, "rain": 350, "lamps": 32, "tex_size": 128},
    "final": {"terrain_res": 136, "buildings": 82, "interiors": 22, "trees": 2400, "shrubs": 320, "rain": 650, "lamps": 64, "tex_size": 256},
    "stress": {"terrain_res": 144, "buildings": 86, "interiors": 24, "trees": 5200, "shrubs": 400, "rain": 800, "lamps": 512, "tex_size": 256},
}

MAT_TO_PBR: dict[str, str] = {
    "road_wet": "cobble_wet",
    "sidewalk": "stone_masonry",
    "stone": "stone_masonry",
    "timber": "wood_planks",
    "timber_floor": "wood_planks",
    "wall_timber": "wood_planks",
    "wall_cream": "plaster",
    "wall_ochre": "plaster",
    "wall_blue": "plaster",
    "wall_terra": "plaster",
    "roof_slate": "roof_slate",
    "roof_terra": "roof_slate",
    "bark": "bark",
    "iron": "metal_aged",
    "pine_dark": "pine_needles",
    "pine_mid": "pine_needles",
    "larch_olive": "pine_needles",
}

MATS: dict[str, dict] = {
    "terrain_grass": {"color": "#263826", "material": {"roughness": 0.68, "clearcoat": 0.25}},
    "terrain_moss": {"color": "#1f3520", "material": {"roughness": 0.72, "clearcoat": 0.30}},
    "terrain_scree": {"color": "#45484c", "material": {"roughness": 0.64, "clearcoat": 0.25}},
    "terrain_rock": {"color": "#3a3f46", "material": {"roughness": 0.54, "clearcoat": 0.38}},
    "terrain_wet_bank": {"color": "#24272b", "material": {"roughness": 0.22, "clearcoat": 0.78}},
    "terrain_snow": {"color": "#cfdce9", "material": {"roughness": 0.42, "clearcoat": 0.2}},
    "road_wet": {"color": "#2c3138", "material": {"roughness": 0.56, "clearcoat": 0.06}},
    "sidewalk": {"color": "#545962", "material": {"roughness": 0.62, "clearcoat": 0.04}},
    "stone": {"color": "#585c64", "material": {"roughness": 0.68, "clearcoat": 0.04}},
    "timber": {"color": "#543927", "material": {"roughness": 0.64, "clearcoat": 0.04}},
    "timber_floor": {"color": "#6b4c33", "material": {"roughness": 0.50, "clearcoat": 0.12}},
    "wall_cream": {"color": "#c3b9a8", "material": {"roughness": 0.64, "clearcoat": 0.18}},
    "wall_ochre": {"color": "#b49160", "material": {"roughness": 0.62, "clearcoat": 0.18}},
    "wall_timber": {"color": "#5d3f28", "material": {"roughness": 0.58, "clearcoat": 0.28}},
    "wall_blue": {"color": "#566c7e", "material": {"roughness": 0.60, "clearcoat": 0.22}},
    "wall_terra": {"color": "#8f4e3c", "material": {"roughness": 0.62, "clearcoat": 0.20}},
    "roof_slate": {"color": "#2e3742", "material": {"roughness": 0.48, "clearcoat": 0.08}},
    "roof_terra": {"color": "#7b3d2b", "material": {"roughness": 0.52, "clearcoat": 0.06}},
    "window_warm": {"color": "#ffd296", "material": {"roughness": 0.16, "emissive": "#ffbe6b", "emission": 7.8}},
    "window_amber": {"color": "#ffaa58", "material": {"roughness": 0.18, "emissive": "#ff8d36", "emission": 5.5}},
    "window_dark": {"color": "#192638", "material": {"roughness": 0.05, "metallic": 0.18, "clearcoat": 0.92}},
    "glass": {"color": "#d6ecfa", "material": {"roughness": 0.03, "transmission": 0.92, "ior": 1.5}},
    "river": {"color": "#132938", "metallic": 0.16, "material": {"roughness": 0.04, "transmission": 0.38, "ior": 1.33}},
    "foam": {"color": "#c8dae6", "material": {"roughness": 0.35, "clearcoat": 0.5}},
    "bark": {"color": "#3a2a1d", "material": {"roughness": 0.82}},
    "pine_dark": {"color": "#1a3322", "material": {"roughness": 0.58, "clearcoat": 0.24}},
    "pine_mid": {"color": "#24442c", "material": {"roughness": 0.56, "clearcoat": 0.24}},
    "larch_olive": {"color": "#384e2e", "material": {"roughness": 0.60, "clearcoat": 0.20}},
    "iron": {"color": "#1c2026", "metallic": 0.88, "material": {"roughness": 0.24, "clearcoat": 0.45}},
    "lamp_glow": {"color": "#ffe2ae", "material": {"roughness": 0.14, "emissive": "#ffbf66", "emission": 3.5}},
    "car_red": {"color": "#8f2424", "metallic": 0.48, "material": {"roughness": 0.12, "clearcoat": 0.96}},
    "car_blue": {"color": "#234a72", "metallic": 0.48, "material": {"roughness": 0.13, "clearcoat": 0.96}},
    "car_silver": {"color": "#8d98a5", "metallic": 0.76, "material": {"roughness": 0.14, "clearcoat": 0.96}},
    "rubber": {"color": "#15171a", "material": {"roughness": 0.72}},
    "headlight": {"color": "#fff8e4", "material": {"roughness": 0.06, "emissive": "#ffefcc", "emission": 24.0}},
    "taillight": {"color": "#ff382c", "material": {"roughness": 0.08, "emissive": "#ff2216", "emission": 15.0}},
    "rain_streak": {"color": "#b0cef0", "material": {"roughness": 0.08, "transmission": 0.72, "ior": 1.33, "emissive": "#7aa0cc", "emission": 0.6}},
}


def _mat_with_wetness(name: str, wetness: float) -> dict:
    item = json.loads(json.dumps(MATS[name]))
    if name in ("window_warm", "window_amber", "lamp_glow", "headlight", "taillight", "glass", "rain_streak"):
        return item
    mat = item.setdefault("material", {})
    r = mat.get("roughness", 0.5)
    mat["roughness"] = round(max(0.04, r * (1.0 - 0.5 * wetness) + 0.03 * wetness), 3)
    if "clearcoat" in mat:
        mat["clearcoat"] = round(min(1.0, mat["clearcoat"] + 0.25 * wetness), 3)
    return item


class _Bucket:
    def __init__(self) -> None:
        self.v: list[tuple[float, float, float]] = []
        self.uv: list[tuple[float, float]] = []
        self.f: list[tuple[int, int, int]] = []

    def add_v(self, p, uv) -> int:
        i = len(self.v)
        self.v.append(p)
        self.uv.append(uv)
        return i

    def quad_i(self, a: int, b: int, c: int, d: int) -> None:
        self.f.append((a, b, c))
        self.f.append((a, c, d))

    def quad(self, a, b, c, d, uv=((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))):
        n = len(self.v)
        self.v.extend((a, b, c, d))
        self.uv.extend(uv)
        self.f.append((n, n + 1, n + 2))
        self.f.append((n, n + 2, n + 3))

    def obox(self, o, ux, uy, uz, hx, hy, hz):
        def add3(p, dx, dy, dz):
            return (
                p[0] + ux[0] * dx + uy[0] * dy + uz[0] * dz,
                p[1] + ux[1] * dx + uy[1] * dy + uz[1] * dz,
                p[2] + ux[2] * dx + uy[2] * dy + uz[2] * dz,
            )
        p = [
            add3(o, -hx, -hy, -hz), add3(o, hx, -hy, -hz),
            add3(o, hx, hy, -hz), add3(o, -hx, hy, -hz),
            add3(o, -hx, -hy, hz), add3(o, hx, -hy, hz),
            add3(o, hx, hy, hz), add3(o, -hx, hy, hz),
        ]
        self.quad(p[0], p[3], p[2], p[1])
        self.quad(p[4], p[5], p[6], p[7])
        self.quad(p[0], p[1], p[5], p[4])
        self.quad(p[2], p[3], p[7], p[6])
        self.quad(p[1], p[2], p[6], p[5])
        self.quad(p[3], p[0], p[4], p[7])

    def box(self, cx, cy, cz, sx, sy, sz, yaw=0.0):
        c, s = math.cos(yaw), math.sin(yaw)
        self.obox((cx, cy, cz), (c, s, 0.0), (-s, c, 0.0), (0.0, 0.0, 1.0), sx * 0.5, sy * 0.5, sz * 0.5)

    def merge_local(self, arch_buckets: dict, cx: float, cy: float, cz: float, yaw: float):
        c, s = math.cos(yaw), math.sin(yaw)
        for mat_name, (vs, uvs, fs) in arch_buckets.items():
            # Ensure target bucket exists
            dst = _BUCKETS_GLOBAL.setdefault(mat_name, _Bucket()) if mat_name in MATS else None
            if dst is None:
                continue
            base = len(dst.v)
            for lx, ly, lz in vs:
                dst.v.append((cx + lx * c - ly * s, cy + lx * s + ly * c, cz + lz))
            dst.uv.extend(uvs)
            for a, b, d in fs:
                dst.f.append((base + a, base + b, base + d))


_BUCKETS_GLOBAL: dict[str, _Bucket] = {}


def is_on_road(x: float, y: float) -> bool:
    if abs(x - west_road_x(y)) < 2.35 and abs(y) < 62.0:
        return True
    if abs(x - east_road_x(y)) < 2.15 and abs(y) < 58.0:
        return True
    if abs(y + 1.5) < 6.0 and west_road_x(y) - 9.5 < x < west_road_x(y) + 2.5:
        return True
    for by in BRIDGE_YS:
        if abs(y - by) < 2.4 and west_road_x(by) - 2.0 <= x <= east_road_x(by) + 2.0:
            return True
    return False


def is_sidewalk(x: float, y: float) -> bool:
    if is_on_road(x, y):
        return False
    if abs(x - west_road_x(y)) < 3.55 and abs(y) < 54.0:
        return True
    if abs(x - east_road_x(y)) < 3.25 and abs(y) < 50.0:
        return True
    return False


def flythrough_camera(t: float) -> dict:
    """Exact compatibility camera path matching v1 examples/mountain_town.py."""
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
    return {"at": [round(v, 3) for v in at], "look": [round(v, 3) for v in look], "fov": 42.0, "aperture": 0.0, "focus": 30.0}


def named_cameras() -> dict[str, dict]:
    by_s = BRIDGE_YS[0]
    wr_s = west_road_x(by_s)
    wr_mid = west_road_x(-2.0)
    return {
        "overview": flythrough_camera(0.0),
        "main_street": {
            "at": [round(wr_mid + 0.4, 3), -24.0, 4.2],
            "look": [round(west_road_x(4.0) - 1.2, 3), 6.0, 4.0],
            "fov": 46.0,
            "aperture": 0.0,
            "focus": 20.0,
        },
        "bridge": {
            "at": [round(wr_s - 4.0, 3), round(by_s - 12.0, 3), 5.6],
            "look": [round(river_x(by_s) + 1.5, 3), round(by_s + 0.5, 3), 3.0],
            "fov": 44.0,
            "aperture": 0.0,
            "focus": 16.0,
        },
        "forest": {
            "at": [round(west_road_x(-8.0) - 18.0, 3), -26.0, 10.5],
            "look": [round(west_road_x(12.0) - 28.0, 3), 10.0, 8.0],
            "fov": 48.0,
            "aperture": 0.0,
            "focus": 30.0,
        },
        "riverbank": {
            "at": [round(river_x(-24.0) + 2.5, 3), -26.0, 2.2],
            "look": [round(river_x(0.0), 3), 2.0, 2.8],
            "fov": 48.0,
            "aperture": 0.0,
            "focus": 24.0,
        },
        "interior_cafe": {
            # Inside the hero cafe (bz=1.45, floor=1.61, beam_bot=4.02, glass/door y=-23.77, counter front y=-19.88)
            "at": [round(west_road_x(-21.0) - 6.6 - 0.15, 3), -20.25, 2.85],
            "look": [round(west_road_x(-21.0) - 6.6 + 0.35, 3), -24.8, 2.35],
            "fov": 74.0,
            "aperture": 0.0,
            "focus": 3.5,
        },
        "interior_cafe_exterior": {
            "at": [round(west_road_x(-21.0) - 6.6, 3), -29.2, 4.4],
            "look": [round(west_road_x(-21.0) - 6.6, 3), -20.5, 3.8],
            "fov": 52.0,
            "aperture": 0.0,
            "focus": 9.0,
        },
    }


def _yaw_to_quat(yaw: float) -> tuple[float, float, float, float]:
    # Agent3D Z-up quaternion convention is (w, x, y, z)
    return (math.cos(yaw * 0.5), 0.0, 0.0, math.sin(yaw * 0.5))


def _trs_matrix(x: float, y: float, z: float, yaw: float, sx: float, sy: float, sz: float) -> list[float]:
    c, s = math.cos(yaw), math.sin(yaw)
    return [
        c * sx, -s * sy, 0.0, x,
        s * sx, c * sy, 0.0, y,
        0.0, 0.0, sz, z,
        0.0, 0.0, 0.0, 1.0,
    ]


def build_v2(
    project_dir: Path,
    *,
    profile: str = "final",
    weather_name: str = "rainy_dusk",
    seed: int = 42,
    t_sec: float = 0.0,
    rain_override: float | None = None,
    wind_override: float | None = None,
) -> tuple[dict, dict]:
    t0 = time.perf_counter()
    if profile not in PROFILES:
        raise ValueError(f"Unknown profile {profile}; choose from {sorted(PROFILES)}")
    if weather_name not in WEATHER_PRESETS:
        raise ValueError(f"Unknown weather {weather_name}; choose from {sorted(WEATHER_PRESETS)}")

    cfg = PROFILES[profile]
    wp = WEATHER_PRESETS[weather_name]
    rain_intensity = wp.rain_intensity if rain_override is None else max(0.0, min(1.0, rain_override))
    wind_strength = wp.wind_strength if wind_override is None else max(0.0, min(2.0, wind_override))
    wetness = max(wp.wetness, 0.85 * rain_intensity)

    global _BUCKETS_GLOBAL
    _BUCKETS_GLOBAL = {k: _Bucket() for k in MATS}

    # 1. Generate procedural PBR texture sets locally in project_dir/textures (DRY bases; weather adjusts roughness/clearcoat)
    tex_dir = project_dir / "textures"
    pbr_manifest = {}
    for kind in ("wood_planks", "plaster", "stone_masonry", "roof_slate", "cobble_wet", "bark", "metal_aged", "pine_needles"):
        pbr_manifest[kind] = generate_pbr_set(tex_dir, kind, size=cfg["tex_size"], seed=seed, wetness=0.0)

    # 2. Terrain with thermal erosion (seamless heightfield)
    n = cfg["terrain_res"]
    step = (2.0 * TERRAIN_HALF) / n
    raw_h = np.zeros((n + 1, n + 1), dtype=np.float32)
    for j in range(n + 1):
        y = -TERRAIN_HALF + j * step
        for i in range(n + 1):
            x = -TERRAIN_HALF + i * step
            raw_h[j, i] = alpine_height_base(x, y)
    eroded_h = apply_thermal_erosion(raw_h, step, iterations=8, talus_slope=0.68)

    def th(x: float, y: float) -> float:
        fx = max(0.0, min(float(n) - 1e-4, (x + TERRAIN_HALF) / step))
        fy = max(0.0, min(float(n) - 1e-4, (y + TERRAIN_HALF) / step))
        ix, iy = int(fx), int(fy)
        tx, ty = fx - ix, fy - iy
        z00 = float(eroded_h[iy, ix])
        z10 = float(eroded_h[iy, ix + 1])
        z01 = float(eroded_h[iy + 1, ix])
        z11 = float(eroded_h[iy + 1, ix + 1])
        return (z00 * (1 - tx) + z10 * tx) * (1 - ty) + (z01 * (1 - tx) + z11 * tx) * ty

    vert_cache: dict[str, dict[tuple[int, int], int]] = {}
    def tv(mat_name: str, i: int, j: int, p) -> int:
        c = vert_cache.setdefault(mat_name, {})
        key = (i, j)
        idx = c.get(key)
        if idx is None:
            idx = _BUCKETS_GLOBAL[mat_name].add_v(p, (p[0] * 0.14, p[1] * 0.14))
            c[key] = idx
        return idx

    for j in range(n):
        y0 = -TERRAIN_HALF + j * step
        y1 = y0 + step
        for i in range(n):
            x0 = -TERRAIN_HALF + i * step
            x1 = x0 + step
            p00 = (x0, y0, float(eroded_h[j, i]))
            p10 = (x1, y0, float(eroded_h[j, i + 1]))
            p11 = (x1, y1, float(eroded_h[j + 1, i + 1]))
            p01 = (x0, y1, float(eroded_h[j + 1, i]))
            cx = 0.25 * (p00[0] + p10[0] + p11[0] + p01[0])
            cy = 0.25 * (p00[1] + p10[1] + p11[1] + p01[1])
            cz = 0.25 * (p00[2] + p10[2] + p11[2] + p01[2])
            dzdx = ((p10[2] - p00[2]) + (p11[2] - p01[2])) * 0.5 / step
            dzdy = ((p01[2] - p00[2]) + (p11[2] - p10[2])) * 0.5 / step
            slope = math.hypot(dzdx, dzdy)
            if is_on_road(cx, cy) and cz > WATER_Z + 0.5:
                mat = "road_wet"
            elif is_sidewalk(cx, cy) and cz > WATER_Z + 0.5:
                mat = "sidewalk"
            else:
                mat = biome_for_sample(cx, cy, cz, slope, aspect_y=dzdy / max(slope, 1e-4), wetness=wetness)
            _BUCKETS_GLOBAL[mat].quad_i(tv(mat, i, j, p00), tv(mat, i + 1, j, p10), tv(mat, i + 1, j + 1, p11), tv(mat, i, j + 1, p01))

    # E04: Displaced river surface driven by river_surface_height() (waves + rain ripples)
    ny, nx = 148, 16
    ry0, ry1 = -TERRAIN_HALF + 1.0, TERRAIN_HALF - 1.0
    rgrid: list[list[int]] = []
    for j in range(ny + 1):
        y = ry0 + (ry1 - ry0) * (j / ny)
        rx = river_x(y)
        hw = river_hw(y) + 1.15
        row = []
        for i in range(nx + 1):
            u = -1.0 + 2.0 * (i / nx)
            wx = rx + u * hw
            edge_fade = max(0.0, 1.0 - (u * u))
            wz = WATER_Z + edge_fade * (river_surface_height(wx, y, t_sec, rain_intensity, WATER_Z) - WATER_Z)
            row.append(_BUCKETS_GLOBAL["river"].add_v((wx, y, wz), (u, (y + t_sec * 1.4) * 0.22)))
        rgrid.append(row)
    for j in range(ny):
        for i in range(nx):
            _BUCKETS_GLOBAL["river"].quad_i(rgrid[j][i], rgrid[j][i + 1], rgrid[j + 1][i + 1], rgrid[j + 1][i])

    # 3. Arched stone/timber bridges with recessed piers (no slabs protruding onto deck/parapets!) and flow-shaped foam
    for by in BRIDGE_YS:
        xw = west_road_x(by) - 1.5
        xe = east_road_x(by) + 1.5
        span = xe - xw
        deck_w = 4.4
        base_z = max(th(xw, by), th(xe, by)) + 0.18
        segs = 18
        for i in range(segs):
            tm = (i + 0.5) / segs
            xm = xw + span * tm
            arch = 1.45 * math.sin(math.pi * tm)
            z_deck = base_z + arch
            dx = span / segs + 0.06
            _BUCKETS_GLOBAL["stone"].box(xm, by, z_deck - 0.36, dx, deck_w, 0.72)
            _BUCKETS_GLOBAL["road_wet"].box(xm, by, z_deck + 0.015, dx, deck_w - 0.90, 0.03)
            for sy in (-1.0, 1.0):
                _BUCKETS_GLOBAL["stone"].box(xm, by + sy * (deck_w * 0.5 - 0.22), z_deck + 0.50, dx, 0.42, 0.96)
                _BUCKETS_GLOBAL["iron"].box(xm, by + sy * (deck_w * 0.5 - 0.22), z_deck + 1.06, dx, 0.10, 0.10)
        for pt in (0.28, 0.72):
            px = xw + span * pt
            arch_p = 1.45 * math.sin(math.pi * pt)
            z_top = base_z + arch_p - 0.58
            z_bot = WATER_Z - 1.2
            pier_h = max(0.8, z_top - z_bot)
            # Pier sits cleanly INSIDE deck footprint (no protruding side caps)
            _BUCKETS_GLOBAL["stone"].box(px, by, z_bot + pier_h * 0.5, 1.15, deck_w - 0.45, pier_h)
            # Teardrop flow-aligned foam wake downstream around pier base
            fz = WATER_Z + 0.035
            f_pts = []
            for k in range(12):
                ang = (k / 12.0) * math.tau
                wake_r = 0.85 if math.sin(ang) >= 0 else 1.85
                fx = px + math.cos(ang) * 0.95
                fy = by + math.sin(ang) * (deck_w * 0.42 + wake_r * abs(math.sin(ang)))
                f_pts.append((fx, fy, fz))
            fc = _BUCKETS_GLOBAL["foam"].add_v((px, by - 0.6, fz), (0.5, 0.5))
            f_ids = [_BUCKETS_GLOBAL["foam"].add_v(fp, (0.5 + 0.4 * math.cos(k), 0.5 + 0.4 * math.sin(k))) for k, fp in enumerate(f_pts)]
            for k in range(12):
                _BUCKETS_GLOBAL["foam"].f.append((fc, f_ids[k], f_ids[(k + 1) % 12]))

    # 4. Analytic lighting (scalable Light BVH!)
    lights: list[dict] = [
        {
            "id": "sun_key",
            "kind": "sun",
            "at": list(wp.sun_at),
            "look": [0.0, 0.0, 4.0],
            "power": wp.sun_power,
            "color": wp.sun_color,
            "size": 1.2,
        }
    ]

    # 5. Buildings: 5 families, >=20 detailed interiors, independent blake2b seeds
    footprints: list[tuple[float, float, float]] = []
    building_obbs: list[tuple[float, float, float, float, float]] = []  # (bx, by, bw, bd, yaw)
    doorway_corridors: list[tuple[tuple[float, float], tuple[float, float]]] = []  # (outside_xy, inside_xy)
    building_records: list[dict] = []
    shelter_boxes: list[tuple[float, float, float, float, float]] = []  # (x0, x1, y0, y1, z_roof)
    wall_mats = ("wall_cream", "wall_ochre", "wall_timber", "wall_blue", "wall_terra")
    roof_mats = ("roof_slate", "roof_terra")
    interior_kinds = ("cafe", "hotel", "workshop", "residential")

    def fp_free(x: float, y: float, r: float, pad: float = 0.85) -> bool:
        for fx, fy, fr in footprints:
            if math.hypot(x - fx, y - fy) < (r + fr + pad):
                return False
        return True

    def point_in_obb(px: float, py: float, bx: float, by: float, bw: float, bd: float, yaw: float, margin: float = 0.0) -> bool:
        dx = px - bx
        dy = py - by
        c, s = math.cos(-yaw), math.sin(-yaw)
        lx = dx * c - dy * s
        ly = dx * s + dy * c
        return abs(lx) <= (bw * 0.5 + margin) and abs(ly) <= (bd * 0.5 + margin)

    def point_in_any_building(x: float, y: float, margin: float = 0.0) -> bool:
        for bx, by, bw, bd, yaw in building_obbs:
            if point_in_obb(x, y, bx, by, bw, bd, yaw, margin=margin):
                return True
        return False

    def _dist_point_to_seg(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
        abx, aby = bx - ax, by - ay
        denom = abx * abx + aby * aby
        if denom < 1e-9:
            return math.hypot(px - ax, py - ay)
        t = max(0.0, min(1.0, ((px - ax) * abx + (py - ay) * aby) / denom))
        return math.hypot(px - (ax + t * abx), py - (ay + t * aby))

    def point_near_any_doorway(x: float, y: float, margin: float = 1.2) -> bool:
        for (ax, ay), (bx, by) in doorway_corridors:
            if _dist_point_to_seg(x, y, ax, ay, bx, by) < margin:
                return True
        return False

    def segment_hits_any_building(p0_xy: tuple[float, float], p1_xy: tuple[float, float], margin: float = 0.75) -> bool:
        for k in range(7):
            t = k / 6.0
            px = p0_xy[0] + (p1_xy[0] - p0_xy[0]) * t
            py = p0_xy[1] + (p1_xy[1] - p0_xy[1]) * t
            if point_in_any_building(px, py, margin=margin):
                return True
        return False

    def obb_blocks_any_doorway(bx: float, by: float, bw: float, bd: float, yaw: float, margin: float = 0.9) -> bool:
        for (ax, ay), (cx, cy) in doorway_corridors:
            for k in range(5):
                t = k / 4.0
                px = ax + (cx - ax) * t
                py = ay + (cy - ay) * t
                if point_in_obb(px, py, bx, by, bw, bd, yaw, margin=margin):
                    return True
        return False

    def _emit_entry_landing(door_xy: tuple[float, float], outside_xy: tuple[float, float], floor_z: float, yaw: float) -> None:
        lx = 0.5 * (door_xy[0] + outside_xy[0])
        ly = 0.5 * (door_xy[1] + outside_xy[1])
        stoop_h = 3.5
        _BUCKETS_GLOBAL["stone"].box(lx, ly, (floor_z - 0.02) - stoop_h * 0.5, 1.9, 1.9, stoop_h, yaw)

    def _doorway_terrain_clear(door_xy: tuple[float, float], outside_xy: tuple[float, float], floor_z: float, yaw: float) -> bool:
        px_lat, py_lat = math.cos(yaw), math.sin(yaw)
        for t in (0.25, 0.5, 0.75, 1.0, 1.15):
            cx = door_xy[0] + (outside_xy[0] - door_xy[0]) * t
            cy = door_xy[1] + (outside_xy[1] - door_xy[1]) * t
            for lat in (-0.45, 0.0, 0.45):
                if th(cx + px_lat * lat, cy + py_lat * lat) > floor_z + 0.10:
                    return False
        return True

    # P1.4: Collect independent building nodes with shared cached PBR bundles
    building_meshes: list[_MeshObj] = []
    bldg_mat_cache: dict[str, tuple[dict[str, Any], dict[str, Any] | None]] = {}

    def _bldg_mat(mname: str) -> tuple[dict[str, Any], dict[str, Any] | None]:
        cached = bldg_mat_cache.get(mname)
        if cached is not None:
            return cached
        item = _mat_with_wetness(mname, 0.0)
        pbr_kind = MAT_TO_PBR.get(mname)
        if pbr_kind and pbr_kind in pbr_manifest:
            mat_cfg = item.get("material", {})
            mat, pbr_bundle = build_pbr_bundle(
                pbr_manifest[pbr_kind],
                mname,
                roughness=float(mat_cfg.get("roughness", 1.0)),
                metallic=float(item.get("metallic", mat_cfg.get("metallic", 0.0))),
                clearcoat=float(mat_cfg.get("clearcoat", 0.0)),
                normal_scale=1.2,
            )
            res = (mat, pbr_bundle)
        else:
            res = (build_mat_dict(mname, item), None)
        bldg_mat_cache[mname] = res
        return res

    def _emit_building_obj(bid: str, fam: str, lod: int, arch_buckets: dict, bx: float, by: float, bz_pos: float, yaw: float) -> None:
        q = _yaw_to_quat(yaw)
        for mname, (vs, uvs, fs) in arch_buckets.items():
            if not fs:
                continue
            mat, pbr_bundle = _bldg_mat(mname)
            mo = _MeshObj(f"{bid}_{mname}", vs, fs, mat, uvs=uvs, pbr_bundle=pbr_bundle)
            mo.translation = (bx, by, bz_pos)
            mo.rotation = q
            mo.scale = (1.0, 1.0, 1.0)
            mo.extras = {"instance_id": bid, "building_id": bid, "family": fam, "lod": lod, "material": mname}
            building_meshes.append(mo)

    # Place hero civic town hall & hero cafe first (matching v1 landmarks & interior_cafe camera)
    hero_specs = [
        ("civic_hall", west_road_x(-1.5) - 8.2, -1.5, 11.2, 8.2, 2, "wall_cream", "roof_slate", "hotel", 0.05),
        ("cafe_shop", west_road_x(-21.0) - 6.6, -21.0, 7.6, 5.8, 2, "wall_ochre", "roof_terra", "cafe", 0.0),
    ]
    interior_count = 0
    for idx, (fam, bx, by, bw, bd, fl, wm, rm, ik, yaw) in enumerate(hero_specs):
        bseed = stable_seed(seed, "hero", idx)
        bz = max(th(bx, by), WATER_Z + 1.2) + 0.25
        arch, llights = build_building_prototype(
            fam, width=bw, depth=bd, floors=fl, wall_mat=wm, roof_mat=rm, lod=0, interior_kind=ik, seed=bseed, foundation_drop=3.2
        )
        _emit_building_obj(f"b_hero_{idx}", fam, 0, arch.buckets, bx, by, bz, yaw)
        c, s = math.cos(yaw), math.sin(yaw)
        for lidx, ll in enumerate(llights):
            lx, ly, lz = ll["at"]
            wx = bx + lx * c - ly * s
            wy = by + lx * s + ly * c
            base_p = float(ll["power"])
            lights.append({"id": f"hero_int_{idx}_{lidx}", "kind": "point", "at": [round(wx, 3), round(wy, 3), round(bz + lz, 3)], "base_power": base_p, "power": base_p, "color": ll["color"], "size": ll["size"]})
        footprints.append((bx, by, math.hypot(bw, bd) * 0.52))
        building_obbs.append((bx, by, bw, bd, yaw))
        shelter_boxes.append((bx - bw * 0.55, bx + bw * 0.55, by - bd * 0.55, by + bd * 0.55, bz + fl * 2.9 + 2.5))
        interior_count += 1
        # D02: record exact doorway route for geometric walkability check
        dx_out, dy_out = math.sin(yaw), -math.cos(yaw)  # local -Y rotated by yaw
        door_xy = (bx + dx_out * (bd * 0.5 - 0.12), by + dy_out * (bd * 0.5 - 0.12))
        outside_xy = (door_xy[0] + dx_out * 1.4, door_xy[1] + dy_out * 1.4)
        inside_xy = (door_xy[0] - dx_out * 1.6, door_xy[1] - dy_out * 1.6)
        floor_z = bz + 0.16
        _emit_entry_landing(door_xy, outside_xy, floor_z, yaw)
        doorway_corridors.append((outside_xy, inside_xy))
        building_records.append({
            "id": f"b_hero_{idx}", "family": fam, "pos": [round(bx, 2), round(by, 2), round(bz, 2)],
            "size": [bw, bd, fl * 2.9], "floors": fl, "wall_mat": wm, "roof_mat": rm,
            "interior": ik, "seed": bseed, "lod": 0, "yaw": round(yaw, 4),
            "doorway": {
                "door_center": [round(door_xy[0], 3), round(door_xy[1], 3), round(bz + 1.0, 3)],
                "outside": [round(outside_xy[0], 3), round(outside_xy[1], 3), round(floor_z, 3)],
                "inside": [round(inside_xy[0], 3), round(inside_xy[1], 3), round(floor_z, 3)],
                "floor_z": round(floor_z, 3),
            },
        })

    # Populate town districts along both banks (target 78..100 buildings, >=20 TRUE built interiors)
    target_b = cfg["buildings"]
    target_int = cfg["interiors"]
    rng_town = random.Random(stable_seed(seed, "town_layout"))
    attempts = 0
    while len(building_records) < target_b and attempts < 36000:
        attempts += 1
        bank = -1 if attempts % 2 == 0 else 1
        by = rng_town.uniform(-76.0, 74.0)
        if any(abs(by - br) < 4.5 for br in BRIDGE_YS):
            continue
        road_x = west_road_x(by) if bank < 0 else east_road_x(by)
        row_off = rng_town.choice([6.4, 12.6, 18.8, 25.0, 31.2, 37.5])
        bx = road_x + bank * (row_off + rng_town.uniform(-1.0, 1.0))
        if abs(bx) > TERRAIN_HALF - 7.0:
            continue
        if is_on_road(bx, by) or is_sidewalk(bx, by):
            continue
        bz = th(bx, by)
        if bz < WATER_Z + 0.7 or bz > 28.0:
            continue
        bid = len(building_records)
        bseed = stable_seed(seed, "district", bank, bid)
        brng = random.Random(bseed)
        fam = BUILDING_FAMILIES[bid % len(BUILDING_FAMILIES)]
        if fam == "civic_hall":
            fam = "townhouse"
        bw = round(brng.uniform(4.4, 6.4), 2)
        bd = round(brng.uniform(3.8, 5.2), 2)
        rad = math.hypot(bw, bd) * 0.44
        if not fp_free(bx, by, rad, pad=0.25):
            continue
        yaw = road_yaw(by) + brng.uniform(-0.08, 0.08)
        if obb_blocks_any_doorway(bx, by, bw, bd, yaw, margin=0.9):
            continue
        floors = brng.choice([1, 2, 2, 3])
        lod = 0 if row_off < 13.0 else (1 if row_off < 26.0 else 2)
        # Only count an interior when lod <= 1 and doorway has clear terrain & building approach!
        ik = None
        door_xy = outside_xy = inside_xy = None
        floor_z = bz + 0.31
        if interior_count < target_int and lod <= 1:
            cand_ik = interior_kinds[interior_count % len(interior_kinds)]
            for cand_yaw in (yaw, yaw + math.pi):
                dx_out, dy_out = math.sin(cand_yaw), -math.cos(cand_yaw)
                d_xy = (bx + dx_out * (bd * 0.5 - 0.12), by + dy_out * (bd * 0.5 - 0.12))
                o_xy = (d_xy[0] + dx_out * 1.35, d_xy[1] + dy_out * 1.35)
                i_xy = (d_xy[0] - dx_out * 1.35, d_xy[1] - dy_out * 1.35)
                if _doorway_terrain_clear(d_xy, o_xy, floor_z, cand_yaw) and not segment_hits_any_building(o_xy, d_xy, margin=0.8):
                    yaw = cand_yaw
                    ik = cand_ik
                    door_xy, outside_xy, inside_xy = d_xy, o_xy, i_xy
                    break
        wm = brng.choice(wall_mats)
        rm = brng.choice(roof_mats)
        arch, llights = build_building_prototype(
            fam, width=bw, depth=bd, floors=floors, wall_mat=wm, roof_mat=rm, lod=lod, interior_kind=ik, seed=bseed, foundation_drop=4.2
        )
        # Verify interior geometry was actually emitted (light fixture present)
        if ik is not None and llights:
            interior_count += 1
        _emit_building_obj(f"b_{bid}", fam, lod, arch.buckets, bx, by, bz + 0.15, yaw)
        if llights and len(lights) < cfg["lamps"]:
            c, s = math.cos(yaw), math.sin(yaw)
            lx, ly, lz = llights[0]["at"]
            base_p = float(llights[0]["power"])
            lights.append({
                "id": f"int_{bid}",
                "kind": "point",
                "at": [round(bx + lx * c - ly * s, 3), round(by + lx * s + ly * c, 3), round(bz + 0.15 + lz, 3)],
                "base_power": base_p,
                "power": base_p,
                "color": llights[0]["color"],
                "size": llights[0]["size"],
            })
        footprints.append((bx, by, rad))
        building_obbs.append((bx, by, bw, bd, yaw))
        shelter_boxes.append((bx - bw * 0.55, bx + bw * 0.55, by - bd * 0.55, by + bd * 0.55, bz + floors * 2.9 + 2.4))
        brec = {"id": f"b_{bid}", "family": fam, "pos": [round(bx, 2), round(by, 2), round(bz + 0.15, 2)], "size": [bw, bd, floors * 2.9], "floors": floors, "wall_mat": wm, "roof_mat": rm, "interior": ik if (ik and llights) else None, "seed": bseed, "lod": lod, "yaw": round(yaw, 4)}
        if ik and llights and door_xy is not None and outside_xy is not None and inside_xy is not None:
            _emit_entry_landing(door_xy, outside_xy, floor_z, yaw)
            doorway_corridors.append((outside_xy, inside_xy))
            brec["doorway"] = {
                "door_center": [round(door_xy[0], 3), round(door_xy[1], 3), round(bz + 1.15, 3)],
                "outside": [round(outside_xy[0], 3), round(outside_xy[1], 3), round(floor_z, 3)],
                "inside": [round(inside_xy[0], 3), round(inside_xy[1], 3), round(floor_z, 3)],
                "floor_z": round(floor_z, 3),
            }
        building_records.append(brec)

    # 6. C01: Streetscape lights decoupled from target_lamps with STRICT >= 2.5m minimum spacing!
    target_lamps = cfg["lamps"]
    standalone_cell_size = 3.0
    standalone_cells: dict[tuple[int, int], list[tuple[float, float]]] = {}

    def _lamp_clear(lx: float, ly: float, min_dist: float = 2.55) -> bool:
        cx, cy = math.floor(lx / standalone_cell_size), math.floor(ly / standalone_cell_size)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                for ox, oy in standalone_cells.get((cx + dx, cy + dy), ()):
                    if math.hypot(lx - ox, ly - oy) < min_dist:
                        return False
        return True

    lamp_manifest: list[dict[str, Any]] = []

    def _add_standalone_lamp(
        lid: str,
        lx: float,
        ly: float,
        lz: float,
        base_p: float,
        color: str,
        size: float,
        with_pole: bool = True,
        mount_type: str | None = None,
    ) -> bool:
        mtype = mount_type or ("pole" if with_pole else "bridge_parapet")
        if len(lights) >= target_lamps or not _lamp_clear(lx, ly):
            return False
        if mtype == "pole" and (point_in_any_building(lx, ly, margin=0.85) or point_near_any_doorway(lx, ly, margin=1.5)):
            return False
        cx, cy = math.floor(lx / standalone_cell_size), math.floor(ly / standalone_cell_size)
        standalone_cells.setdefault((cx, cy), []).append((lx, ly))
        if mtype == "pole":
            _BUCKETS_GLOBAL["iron"].box(lx, ly, lz + 2.0, 0.12, 0.12, 4.0)
            light_z = lz + 4.05
            # Open-top emissive cap above bulb/fixture offset keeps shade visible without enclosing the point light
            _BUCKETS_GLOBAL["lamp_glow"].box(lx, ly, light_z + 0.08, 0.24, 0.24, 0.12)
            _BUCKETS_GLOBAL["lamp_glow"].box(lx, ly, light_z - 0.10, 0.22, 0.22, 0.06)
        elif mtype == "bridge_parapet":
            # lz is exact bridge deck height at parapet anchor; stone parapet top = lz + 0.98, iron rail = lz + 1.06
            _BUCKETS_GLOBAL["iron"].box(lx, ly, lz + 1.04, 0.22, 0.22, 0.14)  # parapet base collar
            _BUCKETS_GLOBAL["iron"].box(lx, ly, lz + 1.34, 0.09, 0.09, 0.50)  # short mounting post
            light_z = lz + 1.72
            _BUCKETS_GLOBAL["lamp_glow"].box(lx, ly, light_z + 0.09, 0.24, 0.24, 0.10)  # lantern cap
            _BUCKETS_GLOBAL["lamp_glow"].box(lx, ly, light_z - 0.10, 0.22, 0.22, 0.06)  # lantern base
        else:
            light_z = lz + 4.05
            _BUCKETS_GLOBAL["lamp_glow"].box(lx, ly, light_z, 0.24, 0.24, 0.22)
        at_pt = [round(lx, 3), round(ly, 3), round(light_z, 3)]
        lights.append({
            "id": lid,
            "kind": "point",
            "at": at_pt,
            "base_power": base_p,
            "power": base_p,
            "color": color,
            "size": size,
        })
        lamp_manifest.append({
            "id": lid,
            "group": mtype,
            "mount_type": mtype,
            "node": "p_lamp_glow",
            "bracket_node": "p_iron",
            "at": at_pt,
            "base_power": base_p,
            "color": color,
            "size": size,
        })
        return True

    # 6a. Roadway street lamps spaced >= 4.5m along both banks (natural rhythm, independent of target_lamps)
    lamp_ys = np.arange(-74.0, 74.5, 5.2)
    for li, ly in enumerate(lamp_ys):
        for side, rx_fn in ((-1, west_road_x), (1, east_road_x)):
            if len(lights) >= target_lamps:
                break
            lx = rx_fn(float(ly)) + (-side) * 2.65
            lz = th(lx, float(ly))
            if lz < WATER_Z + 0.3:
                continue
            if _add_standalone_lamp(f"street_lamp_{len(lights)}", lx, float(ly), lz, 115.0, "#ffcb82", 0.32, with_pole=True):
                if li % 3 == 0 and side == -1:
                    bx_bench = lx - 1.1
                    by_bench = float(ly)
                    if not point_in_any_building(bx_bench, by_bench, margin=0.9) and not point_near_any_doorway(bx_bench, by_bench, margin=1.5):
                        _BUCKETS_GLOBAL["timber"].box(bx_bench, by_bench, lz + 0.45, 0.48, 1.55, 0.10)
                        _BUCKETS_GLOBAL["iron"].box(bx_bench, by_bench - 0.6, lz + 0.22, 0.44, 0.10, 0.44)
                        _BUCKETS_GLOBAL["iron"].box(bx_bench, by_bench + 0.6, lz + 0.22, 0.44, 0.10, 0.44)

    # 6b. Bridge lanterns (>= 4.5m spacing on both parapets, seated exactly on parapet top!)
    for bi_br, by in enumerate(BRIDGE_YS):
        xw = west_road_x(by) - 1.5
        xe = east_road_x(by) + 1.5
        deck_w = 4.4
        base_z = max(th(xw, by), th(xe, by)) + 0.18
        for fi, t_br in enumerate((0.2, 0.5, 0.8)):
            for sy in (-1.0, 1.0):
                bx_l = xw + (xe - xw) * t_br
                by_l = by + sy * (deck_w * 0.5 - 0.22)
                z_deck = base_z + 1.45 * math.sin(math.pi * t_br)
                _add_standalone_lamp(
                    f"bridge_lamp_{bi_br}_{fi}_{int(sy > 0)}",
                    bx_l,
                    by_l,
                    z_deck,
                    85.0,
                    "#ffd698",
                    0.26,
                    with_pole=False,
                    mount_type="bridge_parapet",
                )

    # 6c. Town plaza, porch & perimeter lights on a strict >= 3.2m grid up to target_lamps (512 in stress!)
    if len(lights) < target_lamps:
        gx_vals = np.arange(-TERRAIN_HALF + 8.0, TERRAIN_HALF - 7.0, 4.2)
        gy_vals = np.arange(-TERRAIN_HALF + 8.0, TERRAIN_HALF - 7.0, 4.2)
        cand_pts: list[tuple[float, float]] = []
        for gx in gx_vals:
            for gy in gy_vals:
                cand_pts.append((float(gx), float(gy)))
        # Prefer lights closer to town center first
        cand_pts.sort(key=lambda pt: pt[0] * pt[0] + pt[1] * pt[1])
        rng_l = random.Random(stable_seed(seed, "area_lamps"))
        for lx, ly in cand_pts:
            if len(lights) >= target_lamps:
                break
            jx = lx + rng_l.uniform(-0.55, 0.55)
            jy = ly + rng_l.uniform(-0.55, 0.55)
            if abs(jx - river_x(jy)) < river_hw(jy) + 1.4:
                continue
            if is_on_road(jx, jy):
                continue
            if point_in_any_building(jx, jy, margin=0.85) or point_near_any_doorway(jx, jy, margin=1.5):
                continue
            lz = th(jx, jy)
            if lz < WATER_Z + 0.45 or lz > 24.0:
                continue
            col = "#ffd29b" if (len(lights) % 3) else "#9bc4ff"
            _add_standalone_lamp(f"area_lamp_{len(lights)}", jx, jy, lz, 48.0, col, 0.25, with_pole=True)

    # 7. P1.4/P1.5/P1.6: Linked vehicle objects (body, 4 wheels, 2 headlights, 2 taillights) & independent boats
    vehicles = []
    vehicle_meshes: list[_MeshObj] = []
    car_mats = ("car_red", "car_blue", "car_silver")
    # Build local prototypes once (shared meshes in vehicles.glb!)
    body_protos: dict[str, tuple[_Bucket, dict[str, Any]]] = {}
    for cmat in car_mats:
        bb = _Bucket()
        bb.box(0.0, 0.0, 0.72, 1.82, 4.15, 0.78, 0.0)
        bb.box(0.0, 0.0, 1.32, 1.55, 2.25, 0.56, 0.0)
        body_protos[cmat] = (bb, build_mat_dict(cmat, _mat_with_wetness(cmat, 0.0)))
    wheel_b = _Bucket()
    wheel_b.box(0.0, 0.0, 0.0, 0.26, 0.68, 0.68, 0.0)
    wheel_mat = build_mat_dict("rubber", _mat_with_wetness("rubber", 0.0))
    hl_b = _Bucket()
    hl_b.box(0.0, 0.0, 0.0, 0.28, 0.10, 0.18, 0.0)
    hl_mat = build_mat_dict("headlight", _mat_with_wetness("headlight", 0.0))
    tl_b = _Bucket()
    tl_b.box(0.0, 0.0, 0.0, 0.32, 0.10, 0.16, 0.0)
    tl_mat = build_mat_dict("taillight", _mat_with_wetness("taillight", 0.0))

    for vi in range(6):
        lane = -1 if vi % 2 == 0 else 1
        y_base = -36.0 + vi * 14.0
        speed = 5.5 if lane < 0 else -4.8
        vy = ((y_base + t_sec * speed + 52.0) % 104.0) - 52.0
        vx = west_road_x(vy) + (0.9 if lane < 0 else -0.9)
        vz = th(vx, vy)
        yaw = road_yaw(vy) + (0.0 if lane < 0 else math.pi)
        q = _yaw_to_quat(yaw)
        c, s = math.cos(yaw), math.sin(yaw)
        cmat = car_mats[vi % len(car_mats)]
        bb, bmat = body_protos[cmat]
        mb = _MeshObj(f"car_{vi}_body", bb.v, bb.f, bmat, uvs=bb.uv)
        mb.prototype = f"veh_body_{cmat}"
        mb.translation = (vx, vy, vz)
        mb.rotation = q
        mb.extras = {"instance_id": f"car_{vi}", "vehicle_id": vi, "part": "body"}
        vehicle_meshes.append(mb)
        # Linked wheels
        for wname, wx_l, wy_l in (("fl", -0.92, 1.3), ("fr", 0.92, 1.3), ("rl", -0.92, -1.3), ("rr", 0.92, -1.3)):
            mw = _MeshObj(f"car_{vi}_wheel_{wname}", wheel_b.v, wheel_b.f, wheel_mat, uvs=wheel_b.uv)
            mw.prototype = "veh_wheel"
            mw.translation = (vx + wx_l * c - wy_l * s, vy + wx_l * s + wy_l * c, vz + 0.36)
            mw.rotation = q
            mw.extras = {"instance_id": f"car_{vi}", "vehicle_id": vi, "part": "wheel", "wheel": wname, "local_offset": [wx_l, wy_l, 0.36]}
            vehicle_meshes.append(mw)
        # Linked headlights & taillights
        for lname, wx_l in (("l", -0.65), ("r", 0.65)):
            mhl = _MeshObj(f"car_{vi}_headlight_{lname}", hl_b.v, hl_b.f, hl_mat, uvs=hl_b.uv)
            mhl.prototype = "veh_headlight"
            mhl.translation = (vx + wx_l * c - 2.08 * s, vy + wx_l * s + 2.08 * c, vz + 0.72)
            mhl.rotation = q
            mhl.extras = {"instance_id": f"car_{vi}", "vehicle_id": vi, "part": "headlight", "local_offset": [wx_l, 2.08, 0.72]}
            vehicle_meshes.append(mhl)
            mtl = _MeshObj(f"car_{vi}_taillight_{lname}", tl_b.v, tl_b.f, tl_mat, uvs=tl_b.uv)
            mtl.prototype = "veh_taillight"
            mtl.translation = (vx + wx_l * c + 2.08 * s, vy + wx_l * s - 2.08 * c, vz + 0.74)
            mtl.rotation = q
            mtl.extras = {"instance_id": f"car_{vi}", "vehicle_id": vi, "part": "taillight", "local_offset": [wx_l, -2.08, 0.74]}
            vehicle_meshes.append(mtl)
        vehicles.append({"id": f"car_{vi}", "pos": [round(vx, 3), round(vy, 3), round(vz, 3)], "yaw": round(yaw, 4), "speed": speed})

    boat_meshes: list[_MeshObj] = []
    boat_b = _Bucket()
    boat_b.box(0.0, 0.0, 0.16, 1.45, 3.6, 0.48, 0.0)
    boat_b.box(0.0, 0.0, 0.36, 1.15, 0.4, 0.12, 0.0)
    boat_mat, boat_pbr = _bldg_mat("timber")
    for bi, by_b in enumerate((-6.0, 22.0)):
        bx_b = river_x(by_b) + (1.4 if bi == 0 else -1.6)
        byaw = road_yaw(by_b)
        cb, sb = math.cos(byaw), math.sin(byaw)
        z_bow = river_surface_height(bx_b - 1.4 * sb, by_b + 1.4 * cb, t_sec, rain_intensity, WATER_Z)
        z_stern = river_surface_height(bx_b + 1.4 * sb, by_b - 1.4 * cb, t_sec, rain_intensity, WATER_Z)
        bob = 0.5 * (z_bow + z_stern)
        mboat = _MeshObj(f"boat_{bi}", boat_b.v, boat_b.f, boat_mat, uvs=boat_b.uv, pbr_bundle=boat_pbr)
        mboat.prototype = "river_boat"
        mboat.translation = (bx_b, by_b, bob)
        mboat.rotation = _yaw_to_quat(byaw)
        mboat.extras = {"instance_id": f"boat_{bi}", "boat_id": bi, "part": "boat", "base_y": by_b, "yaw": round(byaw, 5)}
        boat_meshes.append(mboat)

    # 8. Dynamic multi-layer wrapped rain particles clipped against building shelter boxes
    def shelter_z(rx: float, ry: float) -> float | None:
        for x0, x1, y0, y1, zr in shelter_boxes:
            if x0 <= rx <= x1 and y0 <= ry <= y1:
                return zr
        return None

    rain_count = 0
    num_rain_layers = 6
    rain_layer_buckets = [_Bucket() for _ in range(num_rain_layers)]
    target_rain = int(cfg["rain"] * rain_intensity)
    eff_wind = wind_strength if target_rain > 0 else max(wind_strength, 0.25)
    emit_rain = target_rain if target_rain > 0 else int(cfg["rain"])
    tilt_x = 0.18 * eff_wind
    inv_l = 1.0 / math.sqrt(1.0 + tilt_x * tilt_x + 0.01)
    uz = (tilt_x * inv_l, 0.06 * inv_l, inv_l)
    ux = (inv_l, 0.0, -tilt_x * inv_l)
    uy = (0.0, 1.0, 0.0)
    for pid in range(emit_rain):
        pos = rain_particle_position(pid, t_sec, (-38.0, 38.0, -52.0, 46.0), 32.0, eff_wind, shelter_z)
        if pos is None:
            continue
        rain_layer_buckets[pid % num_rain_layers].obox(pos, ux, uy, uz, 0.011, 0.008, 0.48)
        if target_rain > 0:
            rain_count += 1

    # 9. Procedural instanced trees (shared glTF prototype meshes across 3 species x 3 LODs!)
    species_list = ("spruce", "pine", "larch")
    tree_protos: dict[str, dict[int, list[tuple[str, _MeshObj]]]] = {}
    proto_unique_tris = 0
    for sp in species_list:
        tree_protos[sp] = {}
        for lod in (0, 1, 2):
            fp = build_tree_prototype(sp, lod=lod, seed=stable_seed(seed, "proto", sp, lod))
            if lod == 0:
                proto_unique_tris += fp.tri_count()
            parts = []
            for mname, (vs, uvs, fs) in fp.buckets.items():
                if not fs:
                    continue
                # E01: Store DRY base material on prototypes; apply_weather_to_doc adjusts wetness cleanly
                item = _mat_with_wetness(mname, 0.0)
                mat = build_mat_dict(mname, item)
                parts.append((f"{sp}_l{lod}_{mname}", vs, uvs, fs, mat, item))
            tree_protos[sp][lod] = parts

    cell_grid = CellGrid(cell_size=32.0, max_cached_cells=64)
    tree_records: list[InstanceRecord] = []
    tree_instances: list[_MeshObj] = []
    rng_tree = random.Random(stable_seed(seed, "forest"))
    target_trees = cfg["trees"]
    cam0 = named_cameras()["overview"]["at"]

    attempts = 0
    max_attempts = target_trees * 14
    while len(tree_records) < target_trees and attempts < max_attempts:
        attempts += 1
        tx = rng_tree.uniform(-TERRAIN_HALF + 6.0, TERRAIN_HALF - 6.0)
        ty = rng_tree.uniform(-TERRAIN_HALF + 6.0, TERRAIN_HALF - 6.0)
        rx = river_x(ty)
        hw = river_hw(ty)
        if abs(tx - rx) < hw + 2.4:
            continue
        if is_on_road(tx, ty) or is_sidewalk(tx, ty):
            continue
        tz = th(tx, ty)
        if tz < WATER_Z + 0.8 or tz > 23.0:
            continue
        sc = rng_tree.uniform(0.72, 1.38)
        canopy_r = 2.6 * sc + 0.65
        # Clear full building OBBs & doorway corridors so tree boughs never block buildings/entrances (P0.3/P0.4)
        if point_in_any_building(tx, ty, margin=canopy_r) or point_near_any_doorway(tx, ty, margin=canopy_r + 0.6):
            continue
        if not fp_free(tx, ty, canopy_r, pad=0.25):
            continue
        iid = len(tree_records)
        sp = species_list[iid % len(species_list)]
        yaw = rng_tree.uniform(0.0, math.tau)
        # Deterministic wind sway phase
        cell = cell_grid.insert(iid, tx, ty)
        rec = InstanceRecord(
            instance_id=iid,
            name=f"tree_{iid}",
            prototype=sp,
            transform=_trs_matrix(tx, ty, tz, yaw, sc, sc, sc),
            bounds_min=(tx - 2.4 * sc, ty - 2.4 * sc, tz),
            bounds_max=(tx + 2.4 * sc, ty + 2.4 * sc, tz + 10.0 * sc),
            cell=cell,
            variation={"scale": round(sc, 3), "yaw": round(yaw, 3)},
        )
        tree_records.append(rec)

    lod_stats = compute_lod_updates(tree_records, tuple(cam0), 42.0, 450)
    instanced_tris = 0
    active_lod_tris = 0
    lod0_tris_by_sp = {sp: sum(len(p[3]) for p in tree_protos[sp][0]) for sp in species_list}
    lod_tris_by_sp = {sp: {l: sum(len(p[3]) for p in tree_protos[sp][l]) for l in (0, 1, 2)} for sp in species_list}

    present_proto_lods: set[tuple[str, int]] = set()
    for rec in tree_records:
        sp = rec.prototype
        lod = rec.active_lod
        present_proto_lods.add((sp, lod))
        instanced_tris += lod0_tris_by_sp[sp]
        active_lod_tris += lod_tris_by_sp[sp][lod]
        sc = rec.variation["scale"]
        yaw = rec.variation["yaw"]
        tx, ty, tz = rec.transform[3], rec.transform[7], rec.transform[11]
        for pname, vs, uvs, fs, mat, item in tree_protos[sp][lod]:
            mo = _MeshObj(f"{rec.name}_{pname}", vs, fs, mat, uvs=uvs)
            mo.prototype = pname
            mo.translation = (tx, ty, tz)
            mo.rotation = _yaw_to_quat(yaw)
            mo.scale = (sc, sc, sc)
            mo.extras = {"instance_id": rec.instance_id, "prototype": sp, "lod": lod, "part": pname}
            tree_instances.append(mo)

    # P1.1: Emit hidden prototype anchor nodes for any unused (species, lod) so ALL 9 LODs exist on GPU
    for sp in species_list:
        for lod in (0, 1, 2):
            if (sp, lod) in present_proto_lods:
                continue
            for pname, vs, uvs, fs, mat, item in tree_protos[sp][lod]:
                mo = _MeshObj(f"tree_anchor_{pname}", vs, fs, mat, uvs=uvs)
                mo.prototype = pname
                mo.translation = (0.0, 0.0, -500.0)
                mo.scale = (0.001, 0.001, 0.001)
                mo.extras = {"instance_id": f"anchor_{pname}", "prototype": sp, "lod": lod, "part": pname, "a3d_hidden": True, "lod_anchor": True}
                tree_instances.append(mo)

    # 10. Store buckets (with embedded PBR textures!) + instanced trees (with bark & needle maps!) as GLB imports
    imports: dict[str, Any] = {}
    static_verts = 0
    static_tris = 0
    total_glb_bytes = 0
    bound_pbr_maps = 0
    seen_pbr_hashes: set[bytes] = set()
    for _m_info in bldg_mat_cache.values():
        _pb = _m_info[1]
        if _pb:
            for _im in _pb.get("images") or []:
                _h = hashlib.sha256(_im["bytes"]).digest()
                if _h not in seen_pbr_hashes:
                    seen_pbr_hashes.add(_h)
                    bound_pbr_maps += 1

    with tempfile.TemporaryDirectory() as td:
        for name, b in _BUCKETS_GLOBAL.items():
            if not b.f:
                continue
            # E01: Store DRY base material in doc; apply_weather_to_doc computes wet state from immutable base
            item = _mat_with_wetness(name, 0.0)
            pbr_kind = MAT_TO_PBR.get(name)
            pbr_bundle = None
            if pbr_kind and pbr_kind in pbr_manifest:
                mat_cfg = item.get("material", {})
                mat, pbr_bundle = build_pbr_bundle(
                    pbr_manifest[pbr_kind],
                    name,
                    roughness=float(mat_cfg.get("roughness", 1.0)),
                    metallic=float(item.get("metallic", mat_cfg.get("metallic", 0.0))),
                    clearcoat=float(mat_cfg.get("clearcoat", 0.0)),
                    normal_scale=1.2,
                )
                for _im in pbr_bundle.get("images") or []:
                    _h = hashlib.sha256(_im["bytes"]).digest()
                    if _h not in seen_pbr_hashes:
                        seen_pbr_hashes.add(_h)
                        bound_pbr_maps += 1
            else:
                mat = build_mat_dict(name, item)
            mo = _MeshObj("p_" + name, b.v, b.f, mat, uvs=b.uv, pbr_bundle=pbr_bundle)
            tmp = Path(td) / f"{name}.glb"
            write_scene_glb([mo], tmp)
            raw = tmp.read_bytes()
            src = store_mesh_asset(project_dir, tmp.name, raw)
            imports[name] = {"file": src["file"], "sha256": src["sha256"], **item}
            static_verts += len(b.v)
            static_tris += len(b.f)
            total_glb_bytes += len(raw)

        # Write independent buildings with shared cached PBR textures!
        if building_meshes:
            tmp_bldg = Path(td) / "buildings.glb"
            write_scene_glb(building_meshes, tmp_bldg)
            raw_bldg = tmp_bldg.read_bytes()
            src_bldg = store_mesh_asset(project_dir, tmp_bldg.name, raw_bldg)
            imports["buildings"] = {"file": src_bldg["file"], "sha256": src_bldg["sha256"], **_mat_with_wetness("stone", 0.0)}
            for mo in building_meshes:
                static_verts += len(mo.verts)
                static_tris += len(mo.faces)
            total_glb_bytes += len(raw_bldg)

        # Write linked vehicle objects (body, 4 wheels, 2 headlights, 2 taillights)
        if vehicle_meshes:
            tmp_veh = Path(td) / "vehicles.glb"
            write_scene_glb(vehicle_meshes, tmp_veh)
            raw_veh = tmp_veh.read_bytes()
            src_veh = store_mesh_asset(project_dir, tmp_veh.name, raw_veh)
            imports["vehicles"] = {"file": src_veh["file"], "sha256": src_veh["sha256"], **_mat_with_wetness("car_silver", 0.0)}
            for mo in vehicle_meshes:
                static_verts += len(mo.verts)
                static_tris += len(mo.faces)
            total_glb_bytes += len(raw_veh)

        # Write independent moored boats
        if boat_meshes:
            tmp_boat = Path(td) / "boats.glb"
            write_scene_glb(boat_meshes, tmp_boat)
            raw_boat = tmp_boat.read_bytes()
            src_boat = store_mesh_asset(project_dir, tmp_boat.name, raw_boat)
            imports["boats"] = {"file": src_boat["file"], "sha256": src_boat["sha256"], **_mat_with_wetness("timber", 0.0)}
            for mo in boat_meshes:
                static_verts += len(mo.verts)
                static_tris += len(mo.faces)
            total_glb_bytes += len(raw_boat)

        # Write multi-layer rain streaks (6 wrapped layers inside rain_streak.glb)
        rain_objs: list[_MeshObj] = []
        rain_item = _mat_with_wetness("rain_streak", 0.0)
        rain_mat = build_mat_dict("rain_streak", rain_item)
        for li, rb in enumerate(rain_layer_buckets):
            if not rb.f:
                continue
            mr = _MeshObj(f"rain_layer_{li}", rb.v, rb.f, rain_mat, uvs=rb.uv)
            mr.extras = {"instance_id": f"rain_layer_{li}", "rain_layer": li}
            rain_objs.append(mr)
            static_verts += len(rb.v)
            static_tris += len(rb.f)
        if rain_objs:
            tmp_rain = Path(td) / "rain_streak.glb"
            write_scene_glb(rain_objs, tmp_rain)
            raw_rain = tmp_rain.read_bytes()
            src_rain = store_mesh_asset(project_dir, tmp_rain.name, raw_rain)
            imports["rain_streak"] = {"file": src_rain["file"], "sha256": src_rain["sha256"], **rain_item}
            total_glb_bytes += len(raw_rain)

        # Write instanced trees into a single shared-mesh GLB preserving separate bark & foliage materials!
        if tree_instances:
            tmp_trees = Path(td) / "trees_instanced.glb"
            write_scene_glb(tree_instances, tmp_trees)
            raw_trees = tmp_trees.read_bytes()
            src_trees = store_mesh_asset(project_dir, tmp_trees.name, raw_trees)
            imports["trees_instanced"] = {"file": src_trees["file"], "sha256": src_trees["sha256"], **_mat_with_wetness("pine_mid", 0.0)}
            total_glb_bytes += len(raw_trees)

    cams = named_cameras()
    build_s = time.perf_counter() - t0
    doc = {
        "mode": "solid",
        "objects": {},
        "params": {},
        "imports": imports,
        "scene": {
            "camera": cams["overview"],
            "cameras": cams,
            "light_profile": "scalable",
            "weather": {
                "preset": weather_name,
                "rain_intensity": rain_intensity,
                "wind_strength": wind_strength,
                "wetness": round(wetness, 3),
                "time_sec": t_sec,
            },
            "lod": {
                "counts": lod_stats["counts"],
                "grid": cell_grid.stats(),
            },
            "world": {
                "top": wp.sky_top,
                "horizon": wp.sky_horizon,
                "bottom": wp.sky_bottom,
                "strength": wp.sky_strength,
                "mist": {
                    "center": [0.0, 2.0, 12.0],
                    "size": [170.0, 170.0, 52.0],
                    "color": wp.fog_color,
                    "density": wp.fog_density,
                    "anisotropy": 0.35,
                },
            },
            "lights": lights,
            "render": {
                "engine": "agent3d_gpu",
                "tonemap": "agx",
                "look": "AgX - Medium High Contrast",
                "exposure": wp.exposure,
                "volume_bounces": 0,
                "water_material": "m_river",
                "bloom": 0.08,
                "spp": 8,
            },
        },
    }

    # E01: Apply weather idempotently from DRY base materials and base_power
    doc = apply_weather_to_doc(doc, weather_name, rain_intensity=rain_intensity, wind_strength=wind_strength)
    doc["scene"]["weather"]["time_sec"] = t_sec

    stats = {
        "profile": profile,
        "seed": seed,
        "weather": weather_name,
        "buildings": len(building_records),
        "building_families": sorted({b["family"] for b in building_records}),
        "hero_interior_buildings": interior_count,
        "trees": len(tree_records),
        "tree_lod_counts": lod_stats["counts"],
        "vehicles": len(vehicles),
        "boats": 2,
        "rain_particles": rain_count if rain_intensity > 0.001 else 0,
        "analytic_lights": len(doc["scene"]["lights"]),
        "active_analytic_lights": sum(1 for lt in doc["scene"]["lights"] if lt.get("power", 0) > 0),
        "static_vertices": static_verts,
        "unique_triangles": static_tris + proto_unique_tris,
        "instanced_triangles": static_tris + instanced_tris,
        "active_lod_triangles": static_tris + active_lod_tris,
        "pbr_texture_sets": len(pbr_manifest),
        "pbr_images_bound": bound_pbr_maps,
        "imports_bytes_sum_mb": round(total_glb_bytes / (1024 * 1024), 3),
        "glb_size_mb": round(total_glb_bytes / (1024 * 1024), 3),
        "build_seconds": round(build_s, 3),
        "cells": cell_grid.stats(),
    }
    (project_dir / "buildings.json").write_text(json.dumps(building_records, indent=2))
    (project_dir / "interiors.json").write_text(json.dumps([b for b in building_records if b.get("doorway")], indent=2))
    (project_dir / "lamps.json").write_text(json.dumps(lamp_manifest, indent=2))
    return doc, stats


def _reconcile_glb_stats(glb_path: Path, stats: dict) -> dict:
    """H01: Recompute exact unique/active triangles, mesh/node counts, and GLB bytes from final file."""
    from agent3d.glb_tools import read_glb
    model, _ = read_glb(glb_path)
    mesh_tris = []
    for mesh in model.get("meshes") or []:
        t = 0
        for prim in mesh.get("primitives") or []:
            idx_acc = prim.get("indices")
            if idx_acc is not None:
                t += int(model["accessors"][idx_acc]["count"]) // 3
        mesh_tris.append(t)
    unique_tris = sum(mesh_tris)
    node_count = 0
    active_tris = 0
    visible_tris = 0
    hidden_tris = 0
    hidden_by_name: dict[str, int] = {}
    for nd in model.get("nodes") or []:
        if "mesh" in nd:
            node_count += 1
            t = mesh_tris[nd["mesh"]]
            active_tris += t
            if (nd.get("extras") or {}).get("a3d_hidden"):
                hidden_tris += t
                nm = nd.get("name", "unnamed")
                hidden_by_name[nm] = hidden_by_name.get(nm, 0) + t
            else:
                visible_tris += t
    stats["unique_triangles"] = unique_tris
    stats["active_lod_triangles"] = visible_tris
    stats["all_node_triangles"] = active_tris
    stats["visible_triangles"] = visible_tris
    stats["hidden_triangles"] = hidden_tris
    stats["hidden_triangles_by_node"] = hidden_by_name
    stats["glb_meshes"] = len(model.get("meshes") or [])
    stats["glb_nodes"] = node_count
    stats["glb_images"] = len(model.get("images") or [])
    stats["glb_textures"] = len(model.get("textures") or [])
    stats["assembly_glb_bytes"] = glb_path.stat().st_size
    stats["glb_size_mb"] = round(glb_path.stat().st_size / (1024 * 1024), 3)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path, nargs="?", default=Path("projects/mountain_town_v2"))
    parser.add_argument("--profile", choices=sorted(PROFILES), default="final")
    parser.add_argument("--weather", choices=sorted(WEATHER_PRESETS), default="rainy_dusk")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--time", type=float, default=0.0)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    project_dir = args.project.resolve()
    # Guard against accidentally overwriting v1
    if project_dir.name == "mountain_town" and project_dir.parent.name == "projects":
        raise SystemExit("Refusing to overwrite legacy projects/mountain_town! Use projects/mountain_town_v2.")
    if project_dir.exists() and any(project_dir.iterdir()):
        if not args.force:
            raise SystemExit(f"Target directory is not empty: {project_dir}. Pass --force to rebuild.")
        if not (project_dir / "assembly.json").is_file():
            raise SystemExit(f"Refusing to delete directory without assembly.json: {project_dir}")
        shutil.rmtree(project_dir)

    project_dir.mkdir(parents=True, exist_ok=True)
    doc, stats = build_v2(project_dir, profile=args.profile, weather_name=args.weather, seed=args.seed, t_sec=args.time)
    rev = execute_scene(project_dir, "apply", doc, expected=0)
    stats = _reconcile_glb_stats(project_dir / rev["file"], stats)
    (project_dir / "stats.json").write_text(json.dumps(stats, indent=2))
    (project_dir / "spec_v2.json").write_text(json.dumps({"profile": args.profile, "weather": args.weather, "seed": args.seed, "cameras": doc["scene"]["cameras"]}, indent=2))
    print(f"Built {project_dir} ({rev['file']})")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
