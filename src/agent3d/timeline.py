"""Deterministic timeline evaluation for animated Agent3D scenes (Stage F).

Pure function evaluate_town_frame(t_sec) maps any timestamp directly to exact
world transforms for vehicles (with rotating wheels), moored boats, water ripples,
wind-swaying trees, and shelter-clipped rain particles.
"""

from __future__ import annotations

import math
from typing import Any

from agent3d.terrain import (
    alpine_height_base,
    east_road_x,
    rain_particle_position,
    river_surface_height,
    river_x,
    west_road_x,
    wind_offset,
)

BRIDGE_YS = (-14.0, 14.0)


def _build_closed_road_loop(n_samples: int = 512) -> tuple[list[tuple[float, float, float]], list[float], float]:
    """Build a smooth C1 closed arc-length loop across west road, north bridge, east road, and south bridge."""
    by_s, by_n = BRIDGE_YS[0], BRIDGE_YS[1]
    raw: list[tuple[float, float, float]] = []

    def bridge_z(x: float, by: float) -> float:
        xw = west_road_x(by) - 1.5
        xe = east_road_x(by) + 1.5
        span = max(xe - xw, 1e-4)
        tm = max(0.0, min(1.0, (x - xw) / span))
        base_z = max(alpine_height_base(xw, by), alpine_height_base(xe, by)) + 0.18
        return base_z + 1.45 * math.sin(math.pi * tm)

    # 1. West bank northbound (south bridge -> north bridge)
    for i in range(96):
        u = i / 96.0
        y = by_s + (by_n - by_s) * u
        x = west_road_x(y) + 0.65
        raw.append((x, y, alpine_height_base(x, y)))
    # 2. North bridge eastbound
    xw_n, xe_n = west_road_x(by_n) + 0.65, east_road_x(by_n) - 0.65
    for i in range(64):
        u = i / 64.0
        x = xw_n + (xe_n - xw_n) * u
        raw.append((x, by_n, bridge_z(x, by_n)))
    # 3. East bank southbound (north bridge -> south bridge)
    for i in range(96):
        u = i / 96.0
        y = by_n + (by_s - by_n) * u
        x = east_road_x(y) - 0.65
        raw.append((x, y, alpine_height_base(x, y)))
    # 4. South bridge westbound
    xw_s, xe_s = west_road_x(by_s) + 0.65, east_road_x(by_s) - 0.65
    for i in range(64):
        u = i / 64.0
        x = xe_s + (xw_s - xe_s) * u
        raw.append((x, by_s, bridge_z(x, by_s)))

    # Cyclic box-smooth (3 passes) rounds the 4 bridge corners cleanly into a C1 closed loop
    pts = list(raw)
    m = len(pts)
    for _ in range(3):
        nxt: list[tuple[float, float, float]] = []
        win = 6
        denom = 2 * win + 1
        for i in range(m):
            sx = sy = sz = 0.0
            for k in range(-win, win + 1):
                px, py, pz = pts[(i + k) % m]
                sx += px
                sy += py
                sz += pz
            nxt.append((sx / denom, sy / denom, sz / denom))
        pts = nxt

    cum_s: list[float] = [0.0]
    for i in range(1, m + 1):
        p0 = pts[i - 1]
        p1 = pts[i % m]
        cum_s.append(cum_s[-1] + math.sqrt((p1[0] - p0[0]) ** 2 + (p1[1] - p0[1]) ** 2 + (p1[2] - p0[2]) ** 2))
    total_len = cum_s[-1]
    return pts, cum_s, total_len


_ROAD_LOOP_PTS, _ROAD_LOOP_S, _ROAD_LOOP_LEN = _build_closed_road_loop()


def _sample_closed_loop(s: float) -> tuple[float, float, float, float]:
    """Interpolate (x, y, z, yaw) smoothly at arc-length s on the closed road loop."""
    L = _ROAD_LOOP_LEN
    sm = s % L
    pts = _ROAD_LOOP_PTS
    cs = _ROAD_LOOP_S
    m = len(pts)
    lo, hi = 0, m - 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if cs[mid] <= sm:
            lo = mid
        else:
            hi = mid - 1
    i = lo
    s0, s1 = cs[i], cs[i + 1]
    t = (sm - s0) / max(s1 - s0, 1e-6)
    p0 = pts[i]
    p1 = pts[(i + 1) % m]
    x = p0[0] + (p1[0] - p0[0]) * t
    y = p0[1] + (p1[1] - p0[1]) * t
    z = p0[2] + (p1[2] - p0[2]) * t
    # Centered tangent for smooth C1 yaw aligned with +Y forward convention
    pm = pts[(i - 2) % m]
    pp = pts[(i + 3) % m]
    dx = pp[0] - pm[0]
    dy = pp[1] - pm[1]
    yaw = math.atan2(-dx, dy)
    return x, y, z, yaw


def evaluate_vehicle(vehicle_id: int, t_sec: float, *, wheel_radius: float = 0.34, num_vehicles: int = 6) -> dict[str, Any]:
    """Continuous closed-loop arc-length road parameterization (zero teleportation, zero Z cliffs)."""
    L = _ROAD_LOOP_LEN
    s0 = (vehicle_id % max(1, num_vehicles)) * (L / max(1, num_vehicles))
    speed = 5.5
    dist = t_sec * speed
    s = (s0 + dist) % L
    x, y, z, yaw = _sample_closed_loop(s)
    wheel_angle = dist / max(wheel_radius, 0.05)
    return {
        "id": f"car_{vehicle_id}",
        "x": round(x, 4),
        "y": round(y, 4),
        "z": round(z, 4),
        "yaw": round(yaw, 5),
        "wheel_angle": round(wheel_angle, 5),
        "speed": speed,
        "arc_s": round(s, 4),
        "loop_length": round(L, 4),
        "teleported": False,
    }


def evaluate_boat(boat_id: int, t_sec: float, base_y: float) -> dict[str, Any]:
    x = river_x(base_y) + (1.4 if boat_id == 0 else -1.6)
    z = river_surface_height(x, base_y, t_sec, rain_intensity=0.5)
    pitch = 0.03 * math.sin(t_sec * 1.7 + boat_id * 2.1)
    roll = 0.04 * math.cos(t_sec * 1.3 + boat_id * 1.4)
    return {"id": f"boat_{boat_id}", "x": round(x, 4), "y": round(base_y, 4), "z": round(z, 4), "pitch": round(pitch, 5), "roll": round(roll, 5)}


def evaluate_demo_camera(frame_idx: int, total_frames: int = 300) -> dict[str, Any]:
    """300-frame @ 30fps establishing flythrough: overview -> main street -> bridge approach."""
    u = max(0.0, min(1.0, frame_idx / max(1, total_frames - 1)))
    if u < 0.4:
        # Phase 1: establishing high overview sweeping down valley
        t = u / 0.4
        s = t * t * (3.0 - 2.0 * t)
        at = [-14.0 + 6.0 * s, -48.0 + 20.0 * s, 18.0 - 11.5 * s]
        look = [river_x(-16.0 + 14.0 * s) - 2.0, -14.0 + 14.0 * s, 4.2 - 0.6 * s]
        fov = 42.0 + 3.0 * s
    elif u < 0.75:
        # Phase 2: gliding along wet dusk main street past cafe & lamps
        t = (u - 0.4) / 0.35
        s = t * t * (3.0 - 2.0 * t)
        y_cam = -28.0 + 16.0 * s
        at = [west_road_x(y_cam) + 0.6, y_cam, 6.5 - 2.2 * s]
        look = [west_road_x(y_cam + 16.0) - 0.8, y_cam + 16.0, 3.6]
        fov = 45.0
    else:
        # Phase 3: curving toward the arched south bridge and river reflections
        t = (u - 0.75) / 0.25
        s = t * t * (3.0 - 2.0 * t)
        by = -14.0
        at = [west_road_x(-12.0) + 0.6 + 6.0 * s, -12.0 - 14.0 * s, 4.3 + 1.4 * s]
        look = [river_x(by) + 1.2, by + 0.5, 2.6]
        fov = 45.0 - 1.0 * s
    return {"at": [round(v, 3) for v in at], "look": [round(v, 3) for v in look], "fov": round(fov, 2), "aperture": 0.0, "focus": 24.0}


def evaluate_town_state(t_sec: float, *, rain_intensity: float = 0.85, wind_strength: float = 0.55, num_vehicles: int = 6) -> dict[str, Any]:
    """Full deterministic snapshot at time t_sec (safe for random-access frame jumping)."""
    return {
        "time_sec": round(t_sec, 4),
        "vehicles": [evaluate_vehicle(i, t_sec) for i in range(num_vehicles)],
        "boats": [evaluate_boat(0, t_sec, -6.0), evaluate_boat(1, t_sec, 22.0)],
        "wind_sample_origin": [round(v, 4) for v in wind_offset(0.0, 0.0, 5.0, t_sec, wind_strength)],
        "rain_sample_p0": rain_particle_position(0, t_sec, (-38.0, 38.0, -52.0, 46.0), 32.0, wind_strength),
        "rain_intensity": rain_intensity,
    }
