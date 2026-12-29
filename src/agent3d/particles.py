"""Vectorized particle bursts, neighborhood forces and shared-mesh export."""

import struct
import subprocess
from copy import copy

import numpy as np
from scipy.spatial import cKDTree

from .desk import require
from .fiber_data import Effect, mesh_data, sample_surface, unit, xyz


class Particles(Effect):
    kind = "particles"
    fields = ("positions", "velocity", "lifetime", "ids", "next_id", "time", "trails")

    def __init__(self, root, name="default", seed=0):
        super().__init__(root, name, seed)
        self.positions = np.empty((0, 3), np.float32)
        self.velocity = self.positions.copy()
        self.lifetime = np.empty(0, np.float64)
        self.ids = np.empty(0, np.int64)
        self.trails = np.empty((0, 0, 3), np.float32)
        self.next_id = 0
        self.time = 0.0
        self.events = []
        self.device = "cpu"

    def summary(self):
        return {
            "name": self.name,
            "alive": len(self.ids),
            "time": self.time,
            "emitted": self.next_id,
            "device": self.device,
            "events": [{"type": k, "count": len(ids)} for k, ids in self.events],
        }

    def emit(
        self,
        count,
        *,
        origin=(0, 0, 0),
        velocity=(0, 0, 0),
        spread=0.0,
        lifetime=5.0,
        distribution="point",
        source=None,
        size=(1, 1, 1),
        radius=1.0,
        normal_speed=0.0,
    ):
        """Emit a burst from a point, box/sphere volume, sphere shell or scene surface."""
        require(
            type(count) is int
            and count > 0
            and 0 < lifetime <= np.finfo(np.float32).max
            and 0 <= spread < np.inf
            and np.isfinite(normal_speed),
            "Invalid particle burst",
        )
        offset, speed = xyz(origin), xyz(velocity)
        dirs = None
        if distribution == "surface":
            positions, dirs, _ = sample_surface(self.root, source, count, self.rng)
            positions = positions + offset
        elif distribution == "box":
            dims = xyz(size)
            require((dims > 0).all(), "Expected positive box extent")
            positions = offset + (self.rng.random((count, 3), dtype=np.float32) - 0.5) * dims
        elif distribution in ("sphere", "shell"):
            require(0 < radius < np.inf, "Expected positive sphere radius")
            dirs = unit(self.rng.standard_normal((count, 3), dtype=np.float32))
            r = (
                radius
                if distribution == "shell"
                else radius * np.cbrt(self.rng.random((count, 1), dtype=np.float32))
            )
            positions = offset + r * dirs
        else:
            require(distribution == "point", "Unknown emitter distribution")
            positions = np.broadcast_to(offset, (count, 3)).copy()
        velocities = np.broadcast_to(speed, positions.shape).copy()
        if normal_speed:
            require(dirs is not None, "Normal speed needs a surface or sphere")
            velocities += normal_speed * dirs
        if spread:
            velocities += spread * self.rng.standard_normal(positions.shape, dtype=np.float32)
        new_ids = np.arange(self.next_id, self.next_id + count, dtype=np.int64)
        if self.trails.shape[1]:
            extra = np.repeat(positions[:, None], self.trails.shape[1], axis=1)
            self.trails = np.concatenate((self.trails, extra))
        self.ids = np.concatenate((self.ids, new_ids))
        self.positions = np.concatenate((self.positions, positions))
        self.velocity = np.concatenate((self.velocity, velocities))
        self.lifetime = np.concatenate((self.lifetime, np.full(count, lifetime, np.float64)))
        self.events = [("birth", new_ids)]
        self.next_id += count
        return self.summary()

    def _flock(self, radius, alignment, cohesion, separation):
        # Limit the neighborhood even for a very dense flock.
        p, v = self.positions, self.velocity
        dist, idx = cKDTree(p).query(p, k=min(len(p), 17), distance_upper_bound=radius)
        mask = (idx < len(p)) & (idx != np.arange(len(p))[:, None])
        idx = np.minimum(idx, len(p) - 1)
        offset = p[idx] - p[:, None]
        forces = (v[idx] - v[:, None]) * alignment + offset * cohesion
        forces -= separation * offset / np.maximum(dist[:, :, None] ** 2, 1e-6)
        return (forces * mask[:, :, None]).sum(axis=1) / mask.sum(axis=1, keepdims=True).clip(min=1)

    def step(
        self,
        dt=1 / 60,
        steps=1,
        *,
        gravity=(0, 0, -9.81),
        wind=(0, 0, 0),
        drag=0.0,
        turbulence=0.0,
        vortex=0.0,
        attraction=0.0,
        center=(0, 0, 0),
        floor=None,
        bounce=0.5,
        boids=None,
        trail=0,
        backend="cpu",
    ):
        """Positive attraction pulls inward. Negative attraction repels. Vortex axis is Z."""
        require(
            type(steps) is int and steps >= 1 and 0 < dt <= 1 and type(trail) is int and trail >= 0,
            "Invalid timestep, step count or trail length",
        )
        require(
            backend in ("cpu", "gpu")
            and 0 <= bounce <= 1
            and drag >= 0
            and turbulence >= 0
            and np.isfinite([drag, turbulence, vortex, attraction]).all()
            and (floor is None or np.isfinite(floor)),
            "Invalid field, collision or backend",
        )
        if boids is not None:
            require(
                isinstance(boids, dict)
                and set(boids) <= {"radius", "alignment", "cohesion", "separation"}
                and boids.get("radius", 1) > 0
                and np.isfinite(list(boids.values())).all(),
                "Invalid boids",
            )
        acceleration = xyz(gravity) + xyz(wind)
        origin = xyz(center)
        self.events = []
        for _ in range(steps):
            p, v = self.positions, self.velocity
            if len(p) == 0:
                self.time += dt
                continue
            extra = np.zeros_like(v)
            if turbulence:
                extra += turbulence * self.rng.standard_normal(v.shape, dtype=np.float32)
            if boids is not None and len(p) > 1:
                extra += self._flock(
                    **{"radius": 1.0, "alignment": 1.0, "cohesion": 1.0, "separation": 0.05, **boids}
                )
            if backend == "gpu":
                pos, vel, hit, self.device = _compute(
                    p, v, extra, dt, acceleration, drag, origin, attraction, vortex, floor, bounce
                )
            else:
                self.device = "cpu"
                if attraction or vortex:
                    delta = p - origin
                    extra -= attraction * unit(delta)
                    extra[:, 0] -= vortex * delta[:, 1]
                    extra[:, 1] += vortex * delta[:, 0]
                vel = (v + (extra + acceleration) * dt) * np.float32(np.exp(-drag * dt))
                pos = p + vel * dt
                hit = pos[:, 2] < floor if floor is not None else np.zeros(len(p), bool)
                if hit.any():
                    pos[hit, 2] = floor
                    vel[hit, 2] = abs(vel[hit, 2]) * bounce
            if hit.any():
                self.events.append(("collision", self.ids[hit]))
            if trail:
                if self.trails.shape[1] == 0:
                    self.trails = p[:, None]
                self.trails = (
                    np.concatenate((self.trails[:, -(trail - 1) :], pos[:, None]), axis=1)
                    if trail > 1
                    else pos[:, None].copy()
                )
            else:
                self.trails = np.empty((0, 0, 3), np.float32)
            self.lifetime -= dt
            dead = self.lifetime <= 1e-12 * dt
            if dead.any():
                self.events.append(("death", self.ids[dead]))
                self.ids = self.ids[~dead]
                self.lifetime = self.lifetime[~dead]
                pos, vel = pos[~dead], vel[~dead]
                if trail:
                    self.trails = self.trails[~dead]
            self.positions, self.velocity = pos, vel
            self.time += dt
        return self.summary()

    def save_trails(self, name, color=(0.5, 0.7, 1.0), radius=0.001):
        """Publish the active trail polylines as a named renderable strand snapshot."""
        from .hair import Hair

        require(len(self.ids) and self.trails.shape[1] > 1, "No active trails")
        hair = Hair(self.root, name)
        hair._reset(self.trails.copy())
        return hair.material(color, radius).save()

    def export_instances(self, source, scale=0.01):
        """Write one GLB prototype and a translated node for every active particle."""
        from .glb_tools import write_scene_glb
        from .mesh_io import build_mat_dict
        from .mesh_stage import _MeshObj

        require(len(self.ids) and 0 < scale < np.inf, "Expected live particles and positive scale")
        vertices, faces, _ = mesh_data(self.root, source)
        material = build_mat_dict("particle", {"color": "#eeeeee"})
        prototype = _MeshObj("prototype", vertices.tolist(), faces.tolist(), material)
        objects = []
        for pid, position in zip(self.ids, self.positions):
            obj = copy(prototype)
            obj.name = f"particle_{pid}"
            obj.prototype = self.name
            obj.extras = {"instance_id": int(pid)}
            obj.translation = position.tolist()
            obj.scale = [scale] * 3
            objects.append(obj)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        dest = self.path.with_suffix(".glb")
        write_scene_glb(objects, dest)
        return str(dest)


def _compute(p, v, extra, dt, accel, drag, center, attraction, vortex, floor, bounce):
    from .gpu_photo import _gpu_artifacts

    shader, exe = _gpu_artifacts("particle_step")
    data = np.zeros((len(p), 3, 4), dtype="<f4")
    data[:, 0, :3], data[:, 1, :3], data[:, 2, :3] = p, v, extra
    header = struct.pack(
        "<I15f",
        len(p),
        dt,
        drag,
        bounce,
        *accel,
        vortex,
        *center,
        attraction,
        floor if floor is not None else 0.0,
        float(floor is not None),
        0.0,
        0.0,
    )
    proc = subprocess.run(
        [exe, shader], check=False, input=header + data.tobytes(), capture_output=True, timeout=120
    )
    if proc.returncode or len(proc.stdout) != data.nbytes:
        raise RuntimeError(proc.stderr.decode(errors="replace")[-800:] or "Vulkan step failed")
    out = np.frombuffer(proc.stdout, dtype="<f4").reshape(data.shape)
    return (
        out[:, 0, :3].copy(),
        out[:, 1, :3].copy(),
        out[:, 0, 3] > 0,
        proc.stderr.decode(errors="replace").strip().splitlines()[-1],
    )
