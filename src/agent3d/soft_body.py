"""Soft Bodies, Extended Cloth, Rope & Cable Simulations for Agent3D (Section 20: 20.01 - 20.14).

Pure-Python/NumPy/SciPy XPBD solver with zero Blender/Bob dependency:
- Soft Body & deformable closed meshes with volume-pressure preservation
- Extended Cloth: self-collision (cKDTree), sewing springs, pressure, plasticity,
  tearing, pin groups (static or animated), per-region properties, wind & turbulence
- Rope & Cable 1D chains with bending stiffness and tension readout
- Collisions with animated sphere/box/plane colliders
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

import numpy as np
from scipy.spatial import cKDTree


@dataclass
class AnimatedCollider:
    """20.14: Time-varying collider evaluated at simulation time ``t``."""

    kind: str  # "sphere", "plane", "box"
    position_fn: Callable[[float], Iterable[float]] = lambda t: (0.0, 0.0, 0.0)
    radius: float = 0.5
    half_extents: tuple[float, float, float] = (0.5, 0.5, 0.5)
    normal: tuple[float, float, float] = (0.0, 0.0, 1.0)
    offset: float = 0.0

    def project(self, pos: np.ndarray, t: float, *, margin: float = 0.01) -> None:
        ctr = np.asarray(list(self.position_fn(t)), dtype=np.float64)
        k = self.kind.lower()
        if k == "plane":
            n = np.asarray(self.normal, dtype=np.float64)
            n = n / max(1e-12, float(np.linalg.norm(n)))
            d = (pos - ctr) @ n - self.offset
            mask = d < margin
            if np.any(mask):
                pos[mask] += (margin - d[mask])[:, None] * n[None, :]
        elif k == "sphere":
            r = self.radius + margin
            delta = pos - ctr[None, :]
            dist = np.linalg.norm(delta, axis=1)
            mask = dist < r
            if np.any(mask):
                safe = np.where(dist[mask] > 1e-8, dist[mask], 1.0)
                dirs = np.where((dist[mask] > 1e-8)[:, None], delta[mask] / safe[:, None], np.array([[0.0, 0.0, 1.0]]))
                pos[mask] = ctr[None, :] + dirs * r
        elif k == "box":
            he = np.asarray(self.half_extents, dtype=np.float64) + margin
            local = pos - ctr[None, :]
            inside = np.all(np.abs(local) < he[None, :], axis=1)
            if np.any(inside):
                idxs = np.nonzero(inside)[0]
                for i in idxs:
                    gaps = he - np.abs(local[i])
                    ax = int(np.argmin(gaps))
                    sign = 1.0 if local[i, ax] >= 0.0 else -1.0
                    pos[i, ax] = ctr[ax] + sign * he[ax]


def _wind_force(pos: np.ndarray, t: float, wind: np.ndarray, turbulence: float) -> np.ndarray:
    f = np.broadcast_to(wind[None, :], pos.shape).copy()
    if turbulence > 0.0:
        px, py, pz = pos[:, 0], pos[:, 1], pos[:, 2]
        f[:, 0] += turbulence * np.sin(py * 2.3 + t * 3.1)
        f[:, 1] += turbulence * np.cos(pz * 1.9 + t * 2.7)
        f[:, 2] += turbulence * np.sin(px * 2.7 - t * 2.3) * 0.5
    return f


def _mesh_vertex_normals(pos: np.ndarray, faces: list[tuple[int, int, int]]) -> np.ndarray:
    nrm = np.zeros_like(pos)
    for a, b, c in faces:
        e1 = pos[b] - pos[a]
        e2 = pos[c] - pos[a]
        fn = np.cross(e1, e2)
        nrm[a] += fn
        nrm[b] += fn
        nrm[c] += fn
    ln = np.linalg.norm(nrm, axis=1, keepdims=True)
    return np.where(ln > 1e-12, nrm / np.maximum(ln, 1e-12), np.array([[0.0, 0.0, 1.0]]))


class ClothSimulation:
    """20.02 - 20.10, 20.14: Extended XPBD Cloth with self-collision, sewing, pressure, plasticity, tearing, pins, regions & wind."""

    def __init__(
        self,
        positions: Iterable[Iterable[float]],
        faces: Iterable[Iterable[int]],
        *,
        stiffness: float = 0.85,
        bend_stiffness: float = 0.25,
        damping: float = 0.04,
        gravity: Iterable[float] = (0.0, 0.0, -9.81),
        wind: Iterable[float] = (0.0, 0.0, 0.0),
        turbulence: float = 0.0,
        pressure: float = 0.0,
        plasticity: float = 0.0,
        plastic_threshold: float = 0.15,
        tear_threshold: float | None = None,
        self_collision: bool = False,
        self_collision_radius: float = 0.03,
    ) -> None:
        self.positions = np.asarray(list(positions), dtype=np.float64)
        self.prev_positions = self.positions.copy()
        self.n_verts = len(self.positions)
        self.faces: list[tuple[int, int, int]] = []
        for f in faces:
            ids = list(f)
            for k in range(1, len(ids) - 1):
                self.faces.append((ids[0], ids[k], ids[k + 1]))

        self.inv_mass = np.ones(self.n_verts, dtype=np.float64)
        self.stiffness = np.full(self.n_verts, float(stiffness), dtype=np.float64)
        self.damping = np.full(self.n_verts, float(damping), dtype=np.float64)
        self.bend_stiffness = float(bend_stiffness)
        self.gravity = np.asarray(list(gravity), dtype=np.float64)
        self.wind = np.asarray(list(wind), dtype=np.float64)
        self.turbulence = float(turbulence)
        self.pressure = float(pressure)
        self.plasticity = max(0.0, min(1.0, float(plasticity)))
        self.plastic_threshold = float(plastic_threshold)
        self.tear_threshold = float(tear_threshold) if tear_threshold is not None else None
        self.self_collision = bool(self_collision)
        self.self_collision_radius = float(self_collision_radius)
        self.time: float = 0.0

        self.pinned: set[int] = set()
        self._pin_fns: dict[int, Callable[[float], Iterable[float]]] = {}
        self.colliders: list[AnimatedCollider] = []
        self.torn_edges: list[tuple[int, int]] = []
        self.sewing_springs: list[tuple[int, int, float]] = []

        # Build structural/shear edge constraints
        edge_set: set[tuple[int, int]] = set()
        for a, b, c in self.faces:
            for u, v in ((a, b), (b, c), (c, a)):
                edge_set.add((min(u, v), max(u, v)))
        self.edges: list[tuple[int, int]] = sorted(edge_set)
        self.rest_lengths: list[float] = [
            float(np.linalg.norm(self.positions[b] - self.positions[a])) for a, b in self.edges
        ]
        self.edge_active: list[bool] = [True] * len(self.edges)

    @classmethod
    def from_grid(
        cls,
        nx: int = 8,
        ny: int = 8,
        size: tuple[float, float] = (1.0, 1.0),
        origin: tuple[float, float, float] = (0.0, 0.0, 1.0),
        **kwargs: Any,
    ) -> "ClothSimulation":
        pos = []
        for j in range(ny):
            for i in range(nx):
                x = origin[0] + (i / max(1, nx - 1) - 0.5) * size[0]
                y = origin[1] + (j / max(1, ny - 1) - 0.5) * size[1]
                pos.append([x, y, origin[2]])
        faces = []
        for j in range(ny - 1):
            for i in range(nx - 1):
                a = j * nx + i
                b = a + 1
                c = a + nx + 1
                d = a + nx
                faces.append((a, b, c))
                faces.append((a, c, d))
        return cls(pos, faces, **kwargs)

    def pin_vertices(
        self,
        indices: Iterable[int],
        *,
        animated_fn: Callable[[int, float], Iterable[float]] | None = None,
    ) -> None:
        """20.08: Pin vertices statically or drive them with an animated callback."""
        for idx in indices:
            vi = int(idx)
            self.pinned.add(vi)
            self.inv_mass[vi] = 0.0
            if animated_fn is not None:
                self._pin_fns[vi] = lambda t, _i=vi, _fn=animated_fn: _fn(_i, t)

    def set_region_properties(
        self,
        vertex_indices: Iterable[int],
        *,
        stiffness: float | None = None,
        mass: float | None = None,
        damping: float | None = None,
    ) -> None:
        """20.09: Assign per-region stiffness, mass, or damping properties."""
        for idx in vertex_indices:
            vi = int(idx)
            if stiffness is not None:
                self.stiffness[vi] = max(0.01, min(1.0, float(stiffness)))
            if mass is not None and vi not in self.pinned:
                self.inv_mass[vi] = 0.0 if mass <= 0.0 else 1.0 / float(mass)
            if damping is not None:
                self.damping[vi] = max(0.0, min(0.99, float(damping)))

    def add_sewing_springs(self, pairs: Iterable[tuple[int, int]], *, strength: float = 0.6) -> None:
        """20.04: Add zero-rest-length sewing springs pulling seam pairs together."""
        for a, b in pairs:
            self.sewing_springs.append((int(a), int(b), max(0.0, min(1.0, float(strength)))))

    def add_collider(self, collider: AnimatedCollider) -> None:
        """20.14: Add a static or animated collider."""
        self.colliders.append(collider)

    def step(self, dt: float = 1.0 / 60.0, *, substeps: int = 4) -> dict[str, Any]:
        sub_dt = float(dt) / max(1, int(substeps))
        for _ in range(max(1, int(substeps))):
            self.time += sub_dt
            # Apply animated pins
            for vi, fn in self._pin_fns.items():
                p = np.asarray(list(fn(self.time)), dtype=np.float64)
                self.positions[vi] = p
                self.prev_positions[vi] = p

            vel = (self.positions - self.prev_positions) * (1.0 - self.damping[:, None])
            acc = self.gravity[None, :] + _wind_force(self.positions, self.time, self.wind, self.turbulence)
            if abs(self.pressure) > 1e-8 and self.faces:
                nrm = _mesh_vertex_normals(self.positions, self.faces)
                acc += nrm * self.pressure

            nxt = self.positions + vel + acc * (sub_dt * sub_dt)
            free_mask = self.inv_mass > 0.0
            self.prev_positions = self.positions.copy()
            self.positions[free_mask] = nxt[free_mask]

            # Distance, plasticity & tearing constraints
            for ei, (a, b) in enumerate(self.edges):
                if not self.edge_active[ei]:
                    continue
                wa, wb = self.inv_mass[a], self.inv_mass[b]
                wsum = wa + wb
                if wsum <= 0.0:
                    continue
                delta = self.positions[b] - self.positions[a]
                dist = float(np.linalg.norm(delta))
                if dist < 1e-12:
                    continue
                rest = self.rest_lengths[ei]
                strain = (dist - rest) / max(1e-6, rest)
                if self.tear_threshold is not None and strain > self.tear_threshold:
                    self.edge_active[ei] = False
                    self.torn_edges.append((a, b))
                    continue
                if self.plasticity > 0.0 and abs(strain) > self.plastic_threshold:
                    self.rest_lengths[ei] = rest + (dist - rest) * self.plasticity
                    rest = self.rest_lengths[ei]
                k = 0.5 * (self.stiffness[a] + self.stiffness[b])
                corr = ((dist - rest) / dist) * k * delta / wsum
                self.positions[a] += corr * wa
                self.positions[b] -= corr * wb

            # Sewing springs (20.04)
            for a, b, strength in self.sewing_springs:
                wa, wb = self.inv_mass[a], self.inv_mass[b]
                wsum = wa + wb
                if wsum <= 0.0:
                    continue
                delta = self.positions[b] - self.positions[a]
                corr = delta * strength / wsum
                self.positions[a] += corr * wa
                self.positions[b] -= corr * wb

            # Self collision via cKDTree (20.03)
            if self.self_collision and self.n_verts > 1:
                tree = cKDTree(self.positions)
                pairs = tree.query_pairs(r=self.self_collision_radius)
                for a, b in pairs:
                    wa, wb = self.inv_mass[a], self.inv_mass[b]
                    wsum = wa + wb
                    if wsum <= 0.0:
                        continue
                    d = self.positions[b] - self.positions[a]
                    dist = float(np.linalg.norm(d))
                    if 1e-8 < dist < self.self_collision_radius:
                        push = (self.self_collision_radius - dist) * (d / dist) / wsum
                        self.positions[a] -= push * wa
                        self.positions[b] += push * wb

            # Animated colliders (20.14)
            for col in self.colliders:
                col.project(self.positions, self.time)
            # Re-enforce pins
            for vi, fn in self._pin_fns.items():
                self.positions[vi] = np.asarray(list(fn(self.time)), dtype=np.float64)

        return {"time": self.time, "torn_edges": len(self.torn_edges)}

    def simulate(self, *, frames: int = 24, fps: int = 24) -> np.ndarray:
        dt = 1.0 / max(1, int(fps))
        for _ in range(int(frames)):
            self.step(dt)
        return self.positions.copy()


class SoftBody(ClothSimulation):
    """20.01, 20.13: Deformable closed-volume Soft Body preserving internal volume via pressure."""

    def __init__(
        self,
        positions: Iterable[Iterable[float]],
        faces: Iterable[Iterable[int]],
        *,
        volume_stiffness: float = 0.8,
        stiffness: float = 0.75,
        **kwargs: Any,
    ) -> None:
        super().__init__(positions, faces, stiffness=stiffness, **kwargs)
        self.volume_stiffness = float(volume_stiffness)
        self.rest_volume = self.compute_volume()

    def compute_volume(self) -> float:
        vol = 0.0
        for a, b, c in self.faces:
            vol += float(np.dot(self.positions[a], np.cross(self.positions[b], self.positions[c]))) / 6.0
        return abs(vol)

    def step(self, dt: float = 1.0 / 60.0, *, substeps: int = 4) -> dict[str, Any]:
        cur_vol = self.compute_volume()
        if self.rest_volume > 1e-8 and self.volume_stiffness > 0.0:
            ratio = (self.rest_volume - cur_vol) / self.rest_volume
            self.pressure = ratio * self.volume_stiffness * 25.0
        info = super().step(dt, substeps=substeps)
        info["volume"] = self.compute_volume()
        return info


class RopeSimulation:
    """20.11: 1D XPBD Rope chain with bending, wind, pinning & animated collisions."""

    def __init__(
        self,
        points: Iterable[Iterable[float]],
        *,
        stiffness: float = 0.95,
        bending: float = 0.1,
        damping: float = 0.03,
        gravity: Iterable[float] = (0.0, 0.0, -9.81),
        wind: Iterable[float] = (0.0, 0.0, 0.0),
        turbulence: float = 0.0,
    ) -> None:
        self.positions = np.asarray(list(points), dtype=np.float64)
        self.prev_positions = self.positions.copy()
        self.n_pts = len(self.positions)
        self.inv_mass = np.ones(self.n_pts, dtype=np.float64)
        self.stiffness = float(stiffness)
        self.bending = float(bending)
        self.damping = float(damping)
        self.gravity = np.asarray(list(gravity), dtype=np.float64)
        self.wind = np.asarray(list(wind), dtype=np.float64)
        self.turbulence = float(turbulence)
        self.rest_lengths = [
            float(np.linalg.norm(self.positions[i + 1] - self.positions[i]))
            for i in range(max(0, self.n_pts - 1))
        ]
        self.colliders: list[AnimatedCollider] = []
        self.time: float = 0.0

    def pin(self, indices: Iterable[int]) -> None:
        for i in indices:
            self.inv_mass[int(i)] = 0.0

    def add_collider(self, collider: AnimatedCollider) -> None:
        self.colliders.append(collider)

    def tension(self) -> float:
        """Maximum axial strain across rope segments."""
        if not self.rest_lengths:
            return 0.0
        max_s = 0.0
        for i, rl in enumerate(self.rest_lengths):
            d = float(np.linalg.norm(self.positions[i + 1] - self.positions[i]))
            max_s = max(max_s, (d - rl) / max(1e-6, rl))
        return max_s

    def step(self, dt: float = 1.0 / 60.0, *, substeps: int = 8) -> dict[str, Any]:
        sub_dt = float(dt) / max(1, int(substeps))
        for _ in range(max(1, int(substeps))):
            self.time += sub_dt
            vel = (self.positions - self.prev_positions) * (1.0 - self.damping)
            acc = self.gravity[None, :] + _wind_force(self.positions, self.time, self.wind, self.turbulence)
            nxt = self.positions + vel + acc * (sub_dt * sub_dt)
            free = self.inv_mass > 0.0
            self.prev_positions = self.positions.copy()
            self.positions[free] = nxt[free]

            for _it in range(3):
                for i, rl in enumerate(self.rest_lengths):
                    wa, wb = self.inv_mass[i], self.inv_mass[i + 1]
                    wsum = wa + wb
                    if wsum <= 0.0:
                        continue
                    delta = self.positions[i + 1] - self.positions[i]
                    dist = float(np.linalg.norm(delta))
                    if dist < 1e-12:
                        continue
                    corr = ((dist - rl) / dist) * self.stiffness * delta / wsum
                    self.positions[i] += corr * wa
                    self.positions[i + 1] -= corr * wb

                if self.bending > 0.0:
                    for i in range(1, self.n_pts - 1):
                        if self.inv_mass[i] <= 0.0:
                            continue
                        mid = 0.5 * (self.positions[i - 1] + self.positions[i + 1])
                        self.positions[i] += (mid - self.positions[i]) * (self.bending * 0.25)

            for col in self.colliders:
                col.project(self.positions, self.time)
        return {"time": self.time, "tension": self.tension()}


class CableSimulation(RopeSimulation):
    """20.12: Stiffer elastic Cable simulation with configurable bend resistance & radius."""

    def __init__(
        self,
        points: Iterable[Iterable[float]],
        *,
        radius: float = 0.02,
        stiffness: float = 0.99,
        bending: float = 0.55,
        **kwargs: Any,
    ) -> None:
        super().__init__(points, stiffness=stiffness, bending=bending, **kwargs)
        self.radius = float(radius)
