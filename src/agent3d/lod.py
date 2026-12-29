"""Reusable LOD selection, hysteresis, and instance metadata helpers for Agent3D.

Supports screen-space error LOD selection with deadband hysteresis so objects
do not pop during camera motion, and preserves coarse proxies (LOD2+) for
distant/frustum-culled regions so secondary rays (shadows, reflections, GI)
remain consistent.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class LODThresholds:
    """Screen-space pixel radius thresholds for switching between LOD levels."""

    lod0_min_px: float = 42.0
    lod1_min_px: float = 14.0
    hysteresis: float = 0.15  # +/-15% deadband prevents popping


def screen_space_radius(bound_radius: float, distance: float, fov_deg: float, height_px: int) -> float:
    """Estimate projected screen-space radius in pixels for a bounding sphere."""
    if bound_radius <= 0.0:
        return 0.0
    dist = max(distance, 0.1)
    half_tan = math.tan(math.radians(max(1.0, min(170.0, fov_deg)) * 0.5))
    focal_px = (height_px * 0.5) / max(half_tan, 1e-4)
    return (bound_radius * focal_px) / dist


def select_lod(
    bound_radius: float,
    distance: float,
    fov_deg: float,
    height_px: int,
    *,
    num_levels: int = 3,
    prev_lod: int | None = None,
    lod_bias: float = 1.0,
    thresholds: LODThresholds | None = None,
) -> int:
    """Choose LOD level (0=highest detail .. num_levels-1=coarsest proxy) with hysteresis."""
    if num_levels <= 1:
        return 0
    th = thresholds or LODThresholds()
    px = screen_space_radius(bound_radius, distance, fov_deg, height_px) * max(0.1, lod_bias)

    t0 = th.lod0_min_px
    t1 = th.lod1_min_px
    h = th.hysteresis

    if prev_lod is None:
        if px >= t0:
            return 0
        if px >= t1:
            return min(1, num_levels - 1)
        return min(2, num_levels - 1)

    prev_lod = max(0, min(prev_lod, num_levels - 1))
    if prev_lod == 0:
        if px < t0 * (1.0 - h):
            return 1 if px >= t1 * (1.0 - h) else min(2, num_levels - 1)
        return 0
    if prev_lod == 1:
        if px > t0 * (1.0 + h):
            return 0
        if px < t1 * (1.0 - h):
            return min(2, num_levels - 1)
        return 1
    # prev_lod >= 2
    if px > t0 * (1.0 + h):
        return 0
    if px > t1 * (1.0 + h):
        return 1
    return prev_lod


@dataclass
class InstanceRecord:
    """First-class instance separating transform/variation from prototype geometry."""

    instance_id: int
    name: str
    prototype: str
    transform: list[float]  # 16 floats row-major 4x4 (Z-up world space)
    bounds_min: tuple[float, float, float]
    bounds_max: tuple[float, float, float]
    lod_bias: float = 1.0
    variation: dict[str, Any] = field(default_factory=dict)
    material_overrides: dict[str, Any] = field(default_factory=dict)
    active_lod: int = 0
    cell: tuple[int, int] = (0, 0)

    @property
    def center(self) -> tuple[float, float, float]:
        return (
            0.5 * (self.bounds_min[0] + self.bounds_max[0]),
            0.5 * (self.bounds_min[1] + self.bounds_max[1]),
            0.5 * (self.bounds_min[2] + self.bounds_max[2]),
        )

    @property
    def radius(self) -> float:
        return 0.5 * math.sqrt(
            (self.bounds_max[0] - self.bounds_min[0]) ** 2
            + (self.bounds_max[1] - self.bounds_min[1]) ** 2
            + (self.bounds_max[2] - self.bounds_min[2]) ** 2
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.name,
            "instance_id": self.instance_id,
            "prototype": self.prototype,
            "transform": [round(float(v), 6) for v in self.transform],
            "bounds": [list(self.bounds_min), list(self.bounds_max)],
            "lod_bias": self.lod_bias,
            "variation": self.variation,
            "material_overrides": self.material_overrides,
            "active_lod": self.active_lod,
            "cell": list(self.cell),
        }


class CellGrid:
    """Spatial cell partitioning with bounded LRU cache and prefetch support."""

    def __init__(self, cell_size: float = 32.0, max_cached_cells: int = 64) -> None:
        if cell_size <= 0.0:
            raise ValueError("cell_size must be positive")
        self.cell_size = float(cell_size)
        self.max_cached_cells = max(1, int(max_cached_cells))
        self.cells: dict[tuple[int, int], list[int]] = {}
        self.cell_bytes: dict[tuple[int, int], int] = {}
        self._lru: list[tuple[int, int]] = []
        self.loads = 0
        self.hits = 0
        self.evictions = 0
        self.freed_bytes = 0

    def cell_of(self, x: float, y: float) -> tuple[int, int]:
        return (math.floor(x / self.cell_size), math.floor(y / self.cell_size))

    def insert(self, instance_id: int, x: float, y: float, est_bytes: int = 256) -> tuple[int, int]:
        key = self.cell_of(x, y)
        self.cells.setdefault(key, []).append(instance_id)
        self.cell_bytes[key] = self.cell_bytes.get(key, 0) + int(est_bytes)
        return key

    def prefetch_around(self, x: float, y: float, radius_cells: int = 2) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
        """Touch nearby cells in LRU order. Returns (active_cells, evicted_cells)."""
        cx, cy = self.cell_of(x, y)
        active: list[tuple[int, int]] = []
        for dy in range(-radius_cells, radius_cells + 1):
            for dx in range(-radius_cells, radius_cells + 1):
                key = (cx + dx, cy + dy)
                if key in self.cells:
                    active.append(key)
                    if key in self._lru:
                        self._lru.remove(key)
                        self.hits += 1
                    else:
                        self.loads += 1
                    self._lru.append(key)
        evicted: list[tuple[int, int]] = []
        while len(self._lru) > self.max_cached_cells:
            ek = self._lru.pop(0)
            evicted.append(ek)
            self.evictions += 1
            self.freed_bytes += self.cell_bytes.get(ek, 0)
        return active, evicted

    def stats(self) -> dict[str, Any]:
        counts = [len(v) for v in self.cells.values()]
        return {
            "cell_size_m": self.cell_size,
            "num_cells": len(self.cells),
            "cached_cells": len(self._lru),
            "max_cached_cells": self.max_cached_cells,
            "total_instances": sum(counts),
            "max_per_cell": max(counts) if counts else 0,
            "loads": self.loads,
            "hits": self.hits,
            "evictions": self.evictions,
            "freed_bytes": self.freed_bytes,
        }


def stream_frame(
    instances: list[InstanceRecord],
    camera_pos: tuple[float, float, float],
    fov_deg: float,
    height_px: int,
    cell_grid: CellGrid,
    *,
    radius_cells: int = 2,
    num_levels_by_proto: dict[str, int] | None = None,
    thresholds: LODThresholds | None = None,
) -> dict[str, Any]:
    """Perform per-frame CellGrid prefetch/eviction and screen-space LOD selection with telemetry."""
    l0, h0, e0, f0 = cell_grid.loads, cell_grid.hits, cell_grid.evictions, cell_grid.freed_bytes
    active, evicted = cell_grid.prefetch_around(camera_pos[0], camera_pos[1], radius_cells=radius_cells)
    lod_res = compute_lod_updates(
        instances, camera_pos, fov_deg, height_px,
        num_levels_by_proto=num_levels_by_proto,
        thresholds=thresholds,
    )
    return {
        "cam_pos": [round(float(v), 3) for v in camera_pos],
        "height_px": int(height_px),
        "fov_deg": float(fov_deg),
        "lod_counts": lod_res["counts"],
        "lod_switches": lod_res["transitions"],
        "active_cells": len(active),
        "cached_cells": len(cell_grid._lru),
        "cell_loads": cell_grid.loads - l0,
        "cache_hits": cell_grid.hits - h0,
        "evictions": cell_grid.evictions - e0,
        "freed_bytes": cell_grid.freed_bytes - f0,
    }


def compute_lod_updates(
    instances: list[InstanceRecord],
    camera_pos: tuple[float, float, float],
    fov_deg: float,
    height_px: int,
    *,
    num_levels_by_proto: dict[str, int] | None = None,
    thresholds: LODThresholds | None = None,
) -> dict[str, Any]:
    """Update active_lod across all instances with hysteresis; return transition stats."""
    counts = [0, 0, 0]
    transitions = 0
    cx, cy, cz = camera_pos
    for inst in instances:
        icx, icy, icz = inst.center
        dist = math.sqrt((icx - cx) ** 2 + (icy - cy) ** 2 + (icz - cz) ** 2)
        n_lvl = (num_levels_by_proto or {}).get(inst.prototype, 3)
        new_lod = select_lod(
            inst.radius,
            dist,
            fov_deg,
            height_px,
            num_levels=n_lvl,
            prev_lod=inst.active_lod,
            lod_bias=inst.lod_bias,
            thresholds=thresholds,
        )
        if new_lod != inst.active_lod:
            transitions += 1
            inst.active_lod = new_lod
        while new_lod >= len(counts):
            counts.append(0)
        counts[new_lod] += 1
    return {"counts": counts, "transitions": transitions}
