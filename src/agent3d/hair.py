"""Guide-driven Z-up strand grooming and position-based hair dynamics."""

import numpy as np
from scipy.spatial import cKDTree

from .desk import require
from .fiber_data import Effect, sample_surface, unit, xyz


class Hair(Effect):
    kind = "hair"
    fields = ("points", "rest", "velocity", "guides", "color", "radius", "roughness")

    def __init__(self, root, name="default", seed=0):
        super().__init__(root, name, seed)
        self.guides = np.empty((0, 0, 3), np.float32)
        self.color = xyz([0.24, 0.12, 0.05])
        self.radius = 0.001
        self.roughness = 0.35
        self._reset(self.guides)

    def _reset(self, points):
        self.points = np.ascontiguousarray(points, dtype=np.float32)
        self.rest = self.points.copy()
        self.velocity = np.zeros_like(self.points)
        return self

    def summary(self):
        return {
            "name": self.name,
            "strands": len(self.points),
            "guides": len(self.guides),
            "segments": len(self.points) * (self.points.shape[1] - 1),
        }

    def material(self, color, radius=0.001, roughness=0.35):
        rgb = xyz(color)
        require(
            np.all((rgb >= 0) & (rgb <= 1)) and 0 < radius < np.inf and 0 < roughness <= 1,
            "Invalid hair material",
        )
        self.color, self.radius, self.roughness = rgb, float(radius), float(roughness)
        return self

    def set_guides(self, curves):
        g = np.array(curves, dtype=np.float32, copy=True)
        require(
            g.ndim == 3
            and g.shape[0]
            and g.shape[1] >= 2
            and g.shape[2] == 3
            and np.isfinite(g).all()
            and (np.linalg.norm(np.diff(g, axis=1), axis=2) > 0).all(),
            "Expected nondegenerate guide polylines of equal size",
        )
        self.guides = g
        return self._reset(g.copy())

    def interpolate(self, roots, neighbors=3, clump=0.0):
        roots = np.asarray(roots, dtype=np.float32)
        require(
            type(neighbors) is int
            and len(self.guides)
            and roots.ndim == 2
            and roots.shape[1] == 3
            and len(roots)
            and np.isfinite(roots).all()
            and 0 <= clump <= 1
            and neighbors >= 1,
            "Invalid guide interpolation",
        )
        g = self.guides
        tree = cKDTree(g[:, 0])
        out = np.empty((len(roots), *g.shape[1:]), np.float32)
        offsets = g - g[:, :1]
        t = np.linspace(0, clump, g.shape[1], dtype=np.float32)[None, :, None]
        for start in range(0, len(roots), 32768):
            chunk = roots[start : start + 32768]
            dist, idx = tree.query(chunk, k=list(range(1, min(neighbors, len(g)) + 1)))
            w = 1 / np.maximum(dist, 1e-9)
            w /= w.sum(axis=1, keepdims=True)
            pts = chunk[:, None] + np.einsum("nk,nkij->nij", w, offsets[idx])
            out[start : start + len(chunk)] = pts * (1 - t) + g[idx[:, 0]] * t
        return self._reset(out)

    def fur(self, source, count, length=0.04, segments=4, density_map=None, length_map=None):
        require(
            type(count) is int
            and count > 0
            and type(segments) is int
            and segments >= 1
            and 0 < length < np.inf,
            "Expected positive count, length and segments",
        )
        roots, normals, scale = sample_surface(self.root, source, count, self.rng, density_map, length_map)
        t = np.linspace(0, length, segments + 1, dtype=np.float32)
        pts = roots[:, None] + (normals * scale[:, None])[:, None] * t[None, :, None]
        self.guides = pts[:: max(int(np.ceil(np.sqrt(count))), (count + 511) // 512)].copy()
        return self._reset(pts)

    def groom(self, *, comb=(0, 0, 0), curl=0.0, turns=1.0, frizz=0.0, roughness=0.0, clump=0.0, trim=1.0):
        """Distances are metres. Trim retains a fraction of each strand's arc length."""
        require(
            len(self.points)
            and 0 < trim <= 1
            and 0 <= clump <= 1
            and np.isfinite([curl, turns, frizz, roughness]).all()
            and min(curl, frizz, roughness) >= 0,
            "Invalid grooming parameters",
        )
        editing_guides = np.array_equal(self.points, self.guides)
        pts = self.points.copy()
        axis = unit(pts[:, -1] - pts[:, 0])
        ref = np.eye(3, dtype=np.float32)[np.argmin(abs(axis), axis=1)]
        x = unit(np.cross(axis, ref))[:, None]
        y = np.cross(axis[:, None], x)
        t = np.linspace(0, 1, pts.shape[1], dtype=np.float32)[None, :, None]
        pts += xyz(comb) * t
        if curl:
            phase = t * (2 * np.pi * turns)
            pts += curl * (x * (np.cos(phase) - 1) + y * np.sin(phase))
        if frizz:
            phase = self.rng.uniform(0, 2 * np.pi, (len(pts), 1, 1))
            pts += frizz * t * (x * np.sin(13 * t + phase) + y * np.cos(17 * t + phase))
        if roughness:
            pts += roughness * t * self.rng.standard_normal(pts.shape, dtype=np.float32)
        if clump:
            require(len(self.guides), "Clumping needs guides")
            idx = cKDTree(self.guides[:, 0]).query(pts[:, 0])[1]
            pts += clump * t * (self.guides[idx] - pts)
        if trim < 1:
            lengths = np.linalg.norm(np.diff(pts, axis=1), axis=2).cumsum(axis=1)
            lengths = np.pad(lengths, ((0, 0), (1, 0)))
            rows = np.arange(len(pts))
            source = pts.copy()
            for j in range(1, pts.shape[1]):
                target = lengths[:, -1] * trim * t[0, j, 0]
                i = np.clip((lengths < target[:, None]).sum(axis=1), 1, pts.shape[1] - 1)
                a, b = lengths[rows, i - 1], lengths[rows, i]
                pts[:, j] = (
                    source[rows, i - 1]
                    + (source[rows, i] - source[rows, i - 1])
                    * ((target - a) / np.maximum(b - a, 1e-12))[:, None]
                )
        if editing_guides:
            self.guides = pts.copy()
        return self._reset(pts)

    def feather(self, length=0.25, width=0.04, pairs=40):
        require(length > 0 and width > 0 and type(pairs) is int and pairs > 0, "Invalid feather")
        t = np.linspace(0, 1, 5)
        curves = [np.stack((0 * t, 0 * t, length * t), axis=1)]
        for z in np.linspace(0.08, 0.96, pairs):
            for side in (-1, 1):
                curves.append(
                    np.stack(
                        (
                            side * width * np.sin(np.pi * z) * t,
                            width * 0.15 * t * t,
                            length * (z + 0.35 * (1 - z) * t),
                        ),
                        axis=1,
                    )
                )
        return self.set_guides(curves)

    def fibers(self, count, length=0.2, spread=0.02):
        require(type(count) is int and count > 0 and length > 0 and spread >= 0, "Invalid fibers")
        roots = self.rng.uniform(-spread, spread, (count, 1, 3))
        roots[:, :, 2] = 0
        t = np.linspace(0, 1, 6)[None, :, None]
        bend = self.rng.uniform(-spread, spread, (count, 1, 3))
        return self.set_guides(roots + t * [0, 0, length] + bend * t * t)

    def step(
        self,
        dt=1 / 60,
        steps=1,
        gravity=(0, 0, -9.81),
        wind=(0, 0, 0),
        stiffness=0.05,
        damping=0.08,
        floor=None,
        spheres=(),
        iterations=5,
    ):
        require(
            0 < dt <= 1
            and type(steps) is int
            and steps > 0
            and type(iterations) is int
            and iterations > 0
            and 0 <= stiffness <= 1
            and 0 <= damping <= 1,
            "Invalid hair dynamics",
        )
        colliders = [(xyz(center), float(radius)) for center, radius in spheres]
        require(
            all(0 < r < np.inf for _, r in colliders) and (floor is None or np.isfinite(floor)),
            "Invalid collider",
        )
        accel = xyz(gravity) + xyz(wind)
        rest = np.linalg.norm(np.diff(self.rest, axis=1), axis=2, keepdims=True)
        for _ in range(steps):
            old = self.points.copy()
            p = self.points
            p[:, 1:] += self.velocity[:, 1:] * (dt * (1 - damping)) + accel * dt**2
            p[:, 1:] += stiffness * (self.rest[:, 1:] - p[:, 1:])
            for _ in range(iterations):
                for i in range(1, p.shape[1]):
                    delta = p[:, i] - p[:, i - 1]
                    error = delta - unit(delta) * rest[:, i - 1]
                    if i > 1:
                        p[:, i - 1] += 0.5 * error
                        error *= 0.5
                    p[:, i] -= error
                tips = p[:, 1:]
                for center, r in colliders:
                    delta = tips - center
                    dist = np.linalg.norm(delta, axis=-1, keepdims=True)
                    tips += np.where(dist > 0, unit(delta), [0, 0, 1]) * np.maximum(0, r + self.radius - dist)
                if floor is not None:
                    tips[:, :, 2] = np.maximum(tips[:, :, 2], floor + self.radius)
            self.velocity = (p - old) / dt
        return self.summary()


def pack_strands(root, name, path):
    """Stream tapered segments in the native V2CurveSeg layout, without Python per-segment objects."""
    from .fiber_data import snapshot

    with np.load(snapshot(root, "hair", name), allow_pickle=False) as data, path.open("wb") as stream:
        points = data["points"]
        radius = float(data["radius"])
        roughness = float(data["roughness"])
        color = xyz(data["color"])
        require(
            points.ndim == 3
            and points.shape[2] == 3
            and points.shape[1] > 1
            and len(points)
            and 0 < radius < np.inf
            and 0 < roughness <= 1,
            "Invalid strand snapshot",
        )
        radii = np.linspace(radius, radius * 0.12, points.shape[1], dtype=np.float32)
        count = 0
        for start in range(0, len(points), 16384):
            p = points[start : start + 16384]
            require(np.isfinite(p).all(), "Nonfinite hair positions")
            batch = np.empty((len(p), len(radii) - 1, 12), dtype="<f4")
            batch[:, :, :3] = p[:, :-1]
            batch[:, :, 3:6] = p[:, 1:]
            batch[:, :, 6:9] = color
            batch[:, :, 9] = radii[:-1]
            batch[:, :, 10] = radii[1:]
            batch[:, :, 11] = roughness
            live = (p[:, :-1] != p[:, 1:]).any(axis=2)
            batch[live].tofile(stream)
            count += int(live.sum())
        require(count, "No nondegenerate hair segments")
        return count
