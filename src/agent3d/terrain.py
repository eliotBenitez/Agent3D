"""Reusable alpine terrain, hydraulic/thermal erosion, and weather/water helpers."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np


def smoothstep(edge0: float, edge1: float, x: float) -> float:
    t = max(0.0, min(1.0, (x - edge0) / max(edge1 - edge0, 1e-6)))
    return t * t * (3.0 - 2.0 * t)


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
    return math.atan2(-river_dx_dy(y), 1.0)


def alpine_height_base(x: float, y: float) -> float:
    """Seamless analytical alpine valley heightfield (shared across all spatial chunks)."""
    rx = river_x(y)
    hw = river_hw(y)
    dx = abs(x - rx)
    bank_t = smoothstep(hw * 0.55, hw + 2.4, dx)
    bed_z = -1.65 + 0.18 * math.sin(x * 0.7 + y * 0.4)
    bench_z = 2.0 + 0.45 * math.sin(y * 0.065) + 0.25 * math.cos(x * 0.09)
    if x > rx:
        bench_z += 0.85

    wall_start = hw + 28.0
    wall_t = smoothstep(wall_start, 72.0, dx)
    # Multi-octave ridge lines + secondary gullies
    ridge = (
        30.0 * (wall_t ** 1.32)
        + 8.2 * math.sin(y * 0.055 + 0.5) * wall_t
        + 4.8 * math.cos(x * 0.07 - y * 0.04) * wall_t
        + 2.8 * math.sin(x * 0.14 + y * 0.13) * smoothstep(hw + 16.0, 54.0, dx)
        + 1.6 * (1.0 - abs(math.sin(x * 0.23 - y * 0.19))) * wall_t  # sharp cliff outcrops
    )
    # Gullies eroded down the valley walls
    gully_mask = smoothstep(hw + 24.0, 62.0, dx)
    gullies = -1.8 * (abs(math.sin(y * 0.18 + 0.4 * math.sin(x * 0.09))) ** 3) * gully_mask

    north_t = smoothstep(34.0, 82.0, y)
    north_peak = 36.0 * (north_t ** 1.38) * (0.62 + 0.38 * math.cos(x * 0.052))
    south_drop = 6.0 * smoothstep(-48.0, -78.0, y) * (1.0 - smoothstep(0.0, 35.0, dx))
    town_mask = smoothstep(hw + 18.0, hw + 34.0, dx)
    detail = town_mask * (
        1.25 * math.sin(x * 0.27 + y * 0.21) + 0.7 * math.cos(x * 0.41 - y * 0.33)
    )
    return bed_z * (1.0 - bank_t) + bench_z * bank_t + ridge + gullies + north_peak - south_drop + detail


def apply_thermal_erosion(heights: np.ndarray, cell_size: float, iterations: int = 8, talus_slope: float = 0.65) -> np.ndarray:
    """Deterministic thermal erosion pass creating realistic talus slopes & outcrops."""
    h = heights.astype(np.float32).copy()
    max_diff = talus_slope * cell_size
    for _ in range(iterations):
        dh_n = h - np.roll(h, -1, axis=0)
        dh_s = h - np.roll(h, 1, axis=0)
        dh_e = h - np.roll(h, -1, axis=1)
        dh_w = h - np.roll(h, 1, axis=1)
        # Only move mass where slope exceeds talus threshold (ignore outer border)
        flow = np.zeros_like(h)
        for dh in (dh_n, dh_s, dh_e, dh_w):
            excess = np.maximum(0.0, dh - max_diff)
            flow += 0.125 * excess
        flow[0, :] = flow[-1, :] = flow[:, 0] = flow[:, -1] = 0.0
        h -= flow
        for dh, ax, sh in ((dh_n, 0, -1), (dh_s, 0, 1), (dh_e, 1, -1), (dh_w, 1, 1)):
            excess = np.maximum(0.0, dh - max_diff)
            excess[0, :] = excess[-1, :] = excess[:, 0] = excess[:, -1] = 0.0
            h += np.roll(0.125 * excess, -sh, axis=ax)
    return h


def biome_for_sample(x: float, y: float, z: float, slope: float, aspect_y: float = 0.0, wetness: float = 0.5) -> str:
    """Classify terrain surface biome by elevation, slope, moisture, and north aspect."""
    if z > 20.5 - 2.2 * slope:
        return "terrain_snow"
    if slope > 0.65:
        return "terrain_rock"
    if z < 0.75:
        return "terrain_wet_bank"
    # North-facing damp slopes accumulate moss
    if aspect_y > 0.25 and slope > 0.2 and wetness > 0.35:
        return "terrain_moss"
    if z > 12.5 and slope > 0.38:
        return "terrain_scree"
    return "terrain_grass"


@dataclass(frozen=True)
class WeatherPreset:
    name: str
    sun_at: tuple[float, float, float]
    sun_power: float
    sun_color: str
    sky_top: str
    sky_horizon: str
    sky_bottom: str
    sky_strength: float
    fog_density: float
    fog_color: str
    rain_intensity: float
    wetness: float
    wind_strength: float
    lamp_scale: float
    exposure: float


WEATHER_PRESETS: dict[str, WeatherPreset] = {
    "dry_day": WeatherPreset(
        name="dry_day",
        sun_at=(48.0, -36.0, 62.0),
        sun_power=11.5,
        sun_color="#fff1d6",
        sky_top="#3c6ea8",
        sky_horizon="#bcd4ea",
        sky_bottom="#566258",
        sky_strength=1.25,
        fog_density=0.0022,
        fog_color="#cad8e6",
        rain_intensity=0.0,
        wetness=0.05,
        wind_strength=0.22,
        lamp_scale=0.12,
        exposure=-0.45,
    ),
    "rainy_dusk": WeatherPreset(
        name="rainy_dusk",
        sun_at=(-35.0, -28.0, 48.0),
        sun_power=4.4,
        sun_color="#8fb4e8",
        sky_top="#0b172a",
        sky_horizon="#2a4161",
        sky_bottom="#0e1520",
        sky_strength=0.88,
        fog_density=0.0085,
        fog_color="#4f6d91",
        rain_intensity=0.85,
        wetness=0.88,
        wind_strength=0.55,
        lamp_scale=1.0,
        exposure=0.2,
    ),
    "night": WeatherPreset(
        name="night",
        sun_at=(-24.0, 20.0, 52.0),
        sun_power=1.6,
        sun_color="#6e88b8",
        sky_top="#030712",
        sky_horizon="#0e1828",
        sky_bottom="#05080f",
        sky_strength=0.35,
        fog_density=0.011,
        fog_color="#1c2a40",
        rain_intensity=0.35,
        wetness=0.65,
        wind_strength=0.28,
        lamp_scale=1.35,
        exposure=0.65,
    ),
}


def wind_offset(x: float, y: float, z: float, t_sec: float, wind_strength: float) -> tuple[float, float, float]:
    """Deterministic synchronized wind sway vector field for foliage and grass."""
    phase = x * 0.17 + y * 0.13 + t_sec * (1.8 + 0.8 * wind_strength)
    gust = 0.65 + 0.35 * math.sin(t_sec * 0.7 + x * 0.05)
    amp = 0.16 * max(0.0, wind_strength) * gust
    return (
        amp * math.sin(phase),
        amp * 0.65 * math.cos(phase * 0.83 + 1.1),
        0.0,
    )


def rain_particle_position(
    particle_id: int,
    t_sec: float,
    bounds_xy: tuple[float, float, float, float],
    z_top: float,
    wind_strength: float,
    shelter_fn=None,
) -> tuple[float, float, float] | None:
    """Pure time-parameterized raindrop position with persistent ID and shelter clipping."""
    x0, x1, y0, y1 = bounds_xy
    # Deterministic hash from particle_id
    h1 = ((particle_id * 2654435761) & 0xFFFFFFFF) / 4294967296.0
    h2 = ((particle_id * 2246822519 + 17) & 0xFFFFFFFF) / 4294967296.0
    h3 = ((particle_id * 3266489917 + 53) & 0xFFFFFFFF) / 4294967296.0
    fall_speed = 11.5 + 3.5 * h3
    span_z = max(4.0, z_top)
    z = z_top - ((h3 * span_z + t_sec * fall_speed) % span_z)
    drift = (z_top - z) * 0.18 * wind_strength
    x = x0 + ((h1 * (x1 - x0) + drift) % (x1 - x0))
    y = y0 + ((h2 * (y1 - y0) + drift * 0.35) % (y1 - y0))
    if shelter_fn is not None:
        roof_z = shelter_fn(x, y)
        if roof_z is not None and z < roof_z:
            return None
    return (x, y, z)


def is_precipitation_name(name: str) -> bool:
    """Match explicit precipitation mesh/material/import names without catching 'terrain'."""
    low = str(name or "").lower()
    return (
        low == "rain_streak"
        or low.startswith("rain_")
        or low.startswith("m_rain_")
        or low.startswith("precip_")
        or low.startswith("m_precip_")
        or "rain_streak" in low
    )


def _synthesize_rain_streak_import(project_dir, wind_strength: float) -> dict[str, Any]:
    """Create a real rain_streak GLB asset when switching a dry-built scene to rain."""
    import tempfile
    from pathlib import Path

    from agent3d.glb_tools import write_scene_glb
    from agent3d.hybrid import store_mesh_asset
    from agent3d.mesh_io import build_mat_dict
    from agent3d.mesh_stage import _MeshObj

    proj = Path(project_dir)
    verts: list[tuple[float, float, float]] = []
    uvs: list[tuple[float, float]] = []
    faces: list[tuple[int, int, int]] = []
    tilt_x = 0.18 * max(0.0, wind_strength)
    inv_l = 1.0 / math.sqrt(1.0 + tilt_x * tilt_x + 0.01)
    uz = (tilt_x * inv_l, 0.06 * inv_l, inv_l)
    ux = (inv_l, 0.0, -tilt_x * inv_l)
    uy = (0.0, 1.0, 0.0)
    hx, hy, hz = 0.011, 0.008, 0.48

    def add_quad(a, b, c, d):
        n = len(verts)
        verts.extend((a, b, c, d))
        uvs.extend(((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)))
        faces.append((n, n + 1, n + 2))
        faces.append((n, n + 2, n + 3))

    def add_streak(o):
        def add3(dx, dy, dz):
            return (
                o[0] + ux[0] * dx + uy[0] * dy + uz[0] * dz,
                o[1] + ux[1] * dx + uy[1] * dy + uz[1] * dz,
                o[2] + ux[2] * dx + uy[2] * dy + uz[2] * dz,
            )
        p = [
            add3(-hx, -hy, -hz), add3(hx, -hy, -hz),
            add3(hx, hy, -hz), add3(-hx, hy, -hz),
            add3(-hx, -hy, hz), add3(hx, -hy, hz),
            add3(hx, hy, hz), add3(-hx, hy, hz),
        ]
        add_quad(p[0], p[3], p[2], p[1])
        add_quad(p[4], p[5], p[6], p[7])
        add_quad(p[0], p[1], p[5], p[4])
        add_quad(p[2], p[3], p[7], p[6])
        add_quad(p[1], p[2], p[6], p[5])
        add_quad(p[3], p[0], p[4], p[7])

    for pid in range(400):
        pos = rain_particle_position(pid, 0.0, (-38.0, 38.0, -52.0, 46.0), 32.0, wind_strength)
        if pos is not None:
            add_streak(pos)

    item: dict[str, Any] = {
        "color": "#b0cef0",
        "material": {
            "roughness": 0.08,
            "transmission": 0.72,
            "ior": 1.33,
            "emissive": "#7aa0cc",
            "emission": 0.6,
        },
        "hidden": False,
    }
    mat = build_mat_dict("rain_streak", item)
    mo = _MeshObj("p_rain_streak", verts, faces, mat, uvs=uvs)
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td) / "rain_streak.glb"
        write_scene_glb([mo], tmp)
        src = store_mesh_asset(proj, tmp.name, tmp.read_bytes())
    return {"file": src["file"], "sha256": src["sha256"], **item}


def apply_weather_to_doc(
    doc: dict[str, Any],
    preset: str = "rainy_dusk",
    *,
    rain_intensity: float | None = None,
    wind_strength: float | None = None,
    project_dir: Any = None,
) -> dict[str, Any]:
    """Unified, 100% idempotent weather application for both SDK and Studio HTTP.

    Preserves immutable base_power on lights and base_roughness/base_clearcoat on
    materials so repeated transitions (dry_day -> dry_day -> rainy_dusk) never drift.
    """
    import copy

    if preset not in WEATHER_PRESETS:
        raise ValueError(f"Unknown weather preset: {preset}")
    wp = WEATHER_PRESETS[preset]
    out = copy.deepcopy(doc)
    rain = wp.rain_intensity if rain_intensity is None else max(0.0, min(1.0, float(rain_intensity)))
    wind = wp.wind_strength if wind_strength is None else max(0.0, min(2.0, float(wind_strength)))
    wetness = max(wp.wetness, 0.85 * rain) if rain > 0.01 else min(wp.wetness, 0.12)

    sc = out.setdefault("scene", {})
    w = sc.setdefault("world", {})
    w.update({
        "top": wp.sky_top,
        "horizon": wp.sky_horizon,
        "bottom": wp.sky_bottom,
        "strength": wp.sky_strength,
    })
    if "mist" in w:
        w["mist"]["density"] = wp.fog_density
        w["mist"]["color"] = wp.fog_color
    sc.setdefault("render", {})["exposure"] = wp.exposure
    sc["weather"] = {
        "preset": preset,
        "rain_intensity": round(rain, 3),
        "wind_strength": round(wind, 3),
        "wetness": round(wetness, 3),
        "time_sec": float((sc.get("weather") or {}).get("time_sec", 0.0)),
    }

    for lt in sc.get("lights", []):
        if lt.get("kind") == "sun":
            lt["at"] = list(wp.sun_at)
            lt["power"] = wp.sun_power
            lt["color"] = wp.sun_color
        else:
            if "base_power" not in lt:
                lt["base_power"] = float(lt.get("power", 100.0))
            lt["power"] = round(float(lt["base_power"]) * wp.lamp_scale, 3)

    # Store immutable base material values inside scene.weather.base_materials so
    # import/object schemas stay strictly validated (zero unknown fields).
    base_mats = sc["weather"].setdefault("base_materials", dict((doc.get("scene", {}).get("weather") or {}).get("base_materials") or {}))
    for section in ("imports", "objects"):
        for name, item in (out.get(section) or {}).items():
            if not isinstance(item, dict):
                continue
            if is_precipitation_name(name) or item.get("role") == "precipitation":
                if section == "imports":
                    item["hidden"] = (rain <= 0.001)
                continue
            mat = item.get("material")
            if not isinstance(mat, dict):
                continue
            if mat.get("emission", 0) > 0 or mat.get("transmission", 0) > 0.5:
                continue
            key = f"{section}:{name}"
            if key not in base_mats:
                bm = {}
                if "roughness" in mat:
                    bm["roughness"] = float(mat["roughness"])
                if "clearcoat" in mat:
                    bm["clearcoat"] = float(mat["clearcoat"])
                base_mats[key] = bm
            bm = base_mats[key]
            if "roughness" in bm:
                br = float(bm["roughness"])
                mat["roughness"] = round(max(0.04, br * (1.0 - 0.52 * wetness) + 0.03 * wetness), 3)
            if "clearcoat" in bm:
                bc = float(bm["clearcoat"])
                mat["clearcoat"] = round(min(1.0, bc * (0.25 + 0.75 * wetness) + 0.25 * wetness), 3)

    if rain > 0.001 and project_dir is not None:
        imports = out.setdefault("imports", {})
        has_precip = any(
            isinstance(item, dict) and (is_precipitation_name(name) or item.get("role") == "precipitation")
            for name, item in imports.items()
        )
        if not has_precip:
            imports["rain_streak"] = _synthesize_rain_streak_import(project_dir, wind)
    return out


def river_surface_height(x: float, y: float, t_sec: float, rain_intensity: float = 0.0, base_z: float = 0.0) -> float:
    """Multi-scale flow-aligned wave height + rain ripple offset (shader-wave approximation)."""
    # Flow moves along -Y downstream
    v_flow = 1.6
    wave = (
        0.045 * math.sin(y * 1.1 + t_sec * v_flow * 2.2 + 0.5 * math.sin(x * 0.8))
        + 0.022 * math.cos(x * 2.4 - y * 1.9 + t_sec * 3.1)
    )
    if rain_intensity > 0.0:
        wave += 0.012 * rain_intensity * math.sin(x * 9.0 + t_sec * 7.5) * math.cos(y * 9.0 - t_sec * 6.2)
    return base_z + wave
