"""CPU liquid and gas simulation in an axis-aligned, closed, Z-up domain."""

from itertools import product
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from scipy.fft import dctn, idctn

from .desk import require
from .fiber_data import Effect, unit, xyz

SCALARS = ("density", "temperature", "fuel", "flame")
AXES = np.eye(3, dtype=int)


def _sample(field, coordinates):
    return ndi.map_coordinates(field, coordinates, order=1, mode="nearest")


def _splat(shape, coords, volume, values=None):
    """Trilinear particle transfer, accumulating weight and optional momentum."""
    lo = np.floor(coords).astype(int)
    frac = coords - lo
    mass = np.zeros(shape)
    momentum = np.zeros(shape) if values is not None else None
    for corner in product(range(2), repeat=3):
        indices = tuple(np.clip(lo + corner, 0, np.asarray(shape) - 1).T)
        w = volume * np.where(corner, frac, 1 - frac).prod(axis=1)
        np.add.at(mass, indices, w)
        if values is not None:
            np.add.at(momentum, indices, w * values)
    if values is None:
        return mass
    return np.divide(momentum, mass, out=momentum, where=mass > 0)


def _interior(axis):
    return tuple(slice(1, -1) if i == axis else slice(None) for i in range(3))


def _project(faces, wet=None):
    """Project MAC face velocities. Walls have zero flux. Air has zero pressure."""
    for axis, face in enumerate(faces):
        np.moveaxis(face, axis, 0)[[0, -1]] = 0
    div = sum(np.diff(f, axis=i) for i, f in enumerate(faces))
    if wet is None or wet.all():
        # Neumann Poisson solve, with the constant mode removed.
        eigen = sum(
            (2 * np.cos(np.pi * np.arange(n) / n) - 2).reshape(tuple(n if i == j else 1 for j in range(3)))
            for i, n in enumerate(div.shape)
        )
        eigen[0, 0, 0] = 1
        modes = dctn(div, norm="ortho") / eigen
        modes[0, 0, 0] = 0
        pressure = idctn(modes, norm="ortho")
    else:
        pressure = np.zeros_like(div)
        for _ in range(48):
            pressure += (ndi.laplace(pressure, mode="nearest") - div) / 7
            pressure[~wet] = 0
    for i, face in enumerate(faces):
        face[_interior(i)] -= np.diff(pressure, axis=i)


def _faces(field):
    faces = []
    for i in range(3):
        f = np.zeros(np.array(field.shape[:3]) + AXES[i])
        values = np.moveaxis(field[..., i], i, 0)
        np.moveaxis(f, i, 0)[1:-1] = (values[1:] + values[:-1]) * 0.5
        faces.append(f)
    return faces


def _curl(a):
    return np.stack(
        [
            np.gradient(a[..., k], axis=j) - np.gradient(a[..., j], axis=k)
            for j, k in ((1, 2), (2, 0), (0, 1))
        ],
        axis=-1,
    )


class Fluid(Effect):
    kind = "fluids"
    fields = (
        *SCALARS,
        "origin",
        "cell",
        "positions",
        "velocity",
        "volume",
        "wind",
        "foam",
        "spray",
        "time",
        "frame",
    )

    def __init__(self, root, name="default", seed=0, resolution=32, cell=0.05, origin=(0, 0, 0)):
        super().__init__(root, name, seed)
        shape = (resolution,) * 3 if isinstance(resolution, int) else resolution
        require(
            isinstance(shape, (tuple, list))
            and len(shape) == 3
            and all(type(n) is int and 4 <= n <= 128 for n in shape),
            "Expected three grid sizes in [4,128]",
        )
        require(np.isfinite(cell) and cell > 0, "Invalid cell size")
        self.cell = float(cell)
        self.origin = xyz(origin).astype(float)
        for key in SCALARS:
            setattr(self, key, np.zeros(shape, np.float32))
        self.wind = np.zeros((*shape, 3), np.float32)
        self.volume = np.empty(0)
        self.positions = np.empty((0, 3))
        self.velocity = np.empty((0, 3))
        # Secondary markers store XYZ, velocity and remaining lifetime.
        self.foam = np.empty((0, 7))
        self.spray = np.empty((0, 7))
        self.frame = 0
        self.time = 0.0

    @property
    def upper(self):
        return self.origin + np.array(self.density.shape) * self.cell

    def summary(self):
        return dict(
            name=self.name,
            frame=self.frame,
            time=self.time,
            resolution=list(self.density.shape),
            liquid=len(self.positions),
            foam=len(self.foam),
            spray=len(self.spray),
            **{k: float(getattr(self, k).sum(dtype=float)) for k in SCALARS},
        )

    def _box(self, center, size):
        c, s = xyz(center), xyz(size)
        lo, hi = c - s * 0.5, c + s * 0.5
        require(
            (s > 0).all() and (lo >= self.origin - 1e-7).all() and (hi <= self.upper + 1e-7).all(),
            "Emitter outside domain",
        )
        return lo, hi

    def emit_liquid(self, center, size, velocity=(0, 0, 0), *, spacing=0.5):
        """Seed a box with equal-weight markers spaced in cell units."""
        lo, hi = self._box(center, size)
        v = xyz(velocity)
        require(0.25 <= spacing <= 1, "Spacing must be 0.25..1 cells")
        counts = np.maximum(1, np.rint((hi - lo) / (self.cell * spacing)).astype(int))
        require(int(np.prod(counts)) + len(self.positions) <= 2000000, "Too many liquid markers")
        axes = [np.linspace(a, b, n, endpoint=False) + (b - a) / (2 * n) for a, b, n in zip(lo, hi, counts)]
        p = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
        self.volume = np.append(self.volume, np.full(len(p), np.prod((hi - lo) / self.cell / counts)))
        self.positions = np.concatenate([self.positions, p])
        self.velocity = np.concatenate([self.velocity, np.broadcast_to(v, p.shape)])
        return self

    def emit_gas(self, center, size, *, density=1.0, temperature=0.0, fuel=0.0, velocity=(0, 0, 0)):
        lo, hi = self._box(center, size)
        v = xyz(velocity)
        require(
            np.isfinite([density, temperature, fuel]).all() and min(density, temperature, fuel) >= 0,
            "Invalid gas",
        )
        start = np.maximum(0, np.floor((lo - self.origin) / self.cell + 1e-6).astype(int))
        end = np.maximum(start + 1, np.ceil((hi - self.origin) / self.cell - 1e-6).astype(int))
        region = tuple(slice(a, b) for a, b in zip(start, end))
        self.density[region] += density
        self.temperature[region] += temperature
        self.fuel[region] += fuel
        self.wind[region] = v
        return self

    def _liquid(self, dt, gravity, viscosity, tension, flip, foam, spray):
        q = (self.positions - self.origin) / self.cell - 0.5
        shape = self.density.shape
        mass = _splat(shape, q, self.volume)
        wet = mass > 0.05
        offsets = [q + axis * 0.5 for axis in AXES]
        old = [
            _splat(np.array(shape) + AXES[i], o, self.volume, self.velocity[:, i])
            for i, o in enumerate(offsets)
        ]
        faces = [f.copy() for f in old]
        if tension:
            # Continuum surface force from curvature of the smoothed marker fraction.
            fraction = ndi.gaussian_filter(np.minimum(mass, 1.0), 0.9)
            grad = np.stack(np.gradient(fraction), axis=-1)
            normal = unit(grad)
            curvature = -sum(np.gradient(normal[..., i], axis=i) for i in range(3))
            forces = _faces(grad * curvature[..., None] * tension / self.cell**2)
        for i, f in enumerate(faces):
            if viscosity:
                f[:] = ndi.gaussian_filter(f, np.sqrt(2 * viscosity * dt) / self.cell, mode="nearest")
            f += gravity[i] * dt
            if tension:
                f += forces[i] * dt
        _project(faces, wet)

        def gather(grid):
            return np.stack([_sample(f, o.T) for f, o in zip(grid, offsets)], axis=1)

        pic = gather(faces)
        self.velocity = pic + flip * (self.velocity - gather(old))
        self.positions += dt * pic
        low, high = self.origin + 0.05 * self.cell, self.upper - 0.05 * self.cell
        hits = (self.positions < low) | (self.positions > high)
        impact = np.linalg.norm(self.velocity * hits, axis=1)
        np.clip(self.positions, low, high, out=self.positions)
        self.velocity[hits] = 0
        # Pressure includes partially covered neighbor cells. Detect the free
        # surface from the dense core so the boundary actually contains markers.
        surface = ~ndi.binary_erosion(mass >= 0.5)
        exposed = surface[tuple(np.clip(np.rint(q).astype(int), 0, np.array(shape) - 1).T)]
        speed = np.linalg.norm(self.velocity, axis=1)
        energetic = (impact > 0.35) | (exposed & (speed > 0.6))
        for key, rate in (("foam", foam), ("spray", spray)):
            markers = getattr(self, key)
            if len(markers):
                if key == "spray":
                    markers[:, 3:6] += gravity * dt
                else:
                    loc = (markers[:, :3] - self.origin) / self.cell - 0.5
                    markers[:, 3:6] = np.stack(
                        [_sample(f, (loc + 0.5 * a).T) for f, a in zip(faces, AXES)], axis=1
                    )
                    markers[:, 5] += 0.08
                markers[:, :3] += markers[:, 3:6] * dt
                markers[:, 6] -= dt
                markers = markers[
                    (markers[:, 6] > 0)
                    & (markers[:, :3] >= self.origin).all(1)
                    & (markers[:, :3] <= self.upper).all(1)
                ]
            if rate:
                ids = np.flatnonzero(energetic & (self.rng.random(len(q)) < 1 - np.exp(-rate * dt)))
                v = self.velocity[ids].copy()
                if key == "spray":
                    v += self.rng.normal(0, 0.25, v.shape)
                    v[:, 2] += np.maximum(0.4, impact[ids] * 0.5)
                new = np.column_stack(
                    [self.positions[ids], v, np.full(len(ids), 1.5 if key == "foam" else 0.6)]
                )
                markers = np.concatenate([markers, new])
            setattr(self, key, markers)

    def secondary(self, kind, name):
        """Copy live foam or spray into an independent 3.2 particle system."""
        from .particles import Particles

        require(kind in ("foam", "spray"), "Expected foam or spray")
        markers = getattr(self, kind)
        system = Particles(self.root, name)
        if len(markers):
            system.emit(len(markers))
            system.positions[:] = markers[:, :3]
            system.velocity[:] = markers[:, 3:6]
            system.lifetime[:] = markers[:, 6]
        system.time = self.time
        return system

    def _gas(self, dt, buoyancy, turbulence, burn_rate, ignition, cooling, dissipation):
        grid = np.indices(self.density.shape, dtype=np.float32)

        def backtrace():
            return grid - np.moveaxis(self.wind, -1, 0) * (dt / self.cell)

        coords = backtrace()
        self.wind = np.stack([_sample(v, coords) for v in np.moveaxis(self.wind, -1, 0)], axis=-1)
        self.wind[..., 2] += buoyancy * dt * self.temperature
        if turbulence:
            noise = ndi.gaussian_filter(self.rng.standard_normal(self.wind.shape), (1, 1, 1, 0))
            curl = _curl(noise)
            self.wind += curl * (dt * turbulence / max(np.std(curl), 1e-10))
        faces = _faces(self.wind)
        _project(faces)
        for i, f in enumerate(faces):
            a = np.moveaxis(f, i, 0)
            self.wind[..., i] = np.moveaxis(0.5 * (a[1:] + a[:-1]), 0, i)
        coords = backtrace()
        for key in ("density", "temperature", "fuel"):
            setattr(self, key, _sample(getattr(self, key), coords))
        burned = np.minimum(self.fuel, dt * burn_rate) * (self.temperature >= ignition)
        self.flame = burned / dt
        self.fuel -= burned
        self.temperature += burned * 2
        self.density += burned * 0.4
        self.temperature *= np.exp(-cooling * dt)
        self.density *= np.exp(-dissipation * dt)

    def step(
        self,
        dt=1 / 60,
        steps=1,
        *,
        gravity=(0, 0, -9.81),
        viscosity=0.0,
        surface_tension=0.0,
        flip=0.95,
        foam=0.0,
        spray=0.0,
        buoyancy=1.0,
        turbulence=0.0,
        burn_rate=1.0,
        ignition=0.5,
        cooling=0.3,
        dissipation=0.05,
        cache=False,
    ):
        g = xyz(gravity)
        params = [
            viscosity,
            surface_tension,
            foam,
            spray,
            turbulence,
            burn_rate,
            ignition,
            cooling,
            dissipation,
        ]
        require(
            type(steps) is int
            and steps > 0
            and 0 < dt <= 1
            and 0 <= flip <= 1
            and min(params) >= 0
            and np.isfinite([*params, buoyancy]).all(),
            "Invalid fluid step",
        )
        for _ in range(steps):
            if len(self.positions):
                self._liquid(dt, g, viscosity, surface_tension, flip, foam, spray)
            if any(np.any(getattr(self, k)) for k in (*SCALARS, "wind")):
                self._gas(dt, buoyancy, turbulence, burn_rate, ignition, cooling, dissipation)
            self.frame += 1
            self.time += dt
            if cache:
                self.save_frame()
        return self.summary()

    def _frame_path(self, frame):
        require(type(frame) is int and frame >= 0, "Expected a nonnegative frame")
        return self.path.parent / (self.path.name + ".frames") / f"{frame}.npz"

    def save_frame(self):
        return self._save_to(self._frame_path(self.frame))

    def load_frame(self, frame):
        return self._load_from(self._frame_path(frame))

    def surface(self, level=0.45, smoothing=0.75):
        try:
            from skimage.measure import marching_cubes
        except ImportError as exc:
            raise RuntimeError("Liquid surfaces require scikit-image from agent3d[modeling]") from exc

        require(
            len(self.positions) and 0 < level < 1 and 0 <= smoothing <= 4,
            "Invalid surface settings or empty liquid",
        )
        grid = _splat(self.density.shape, (self.positions - self.origin) / self.cell - 0.5, self.volume)
        field = ndi.gaussian_filter(np.pad(np.minimum(grid, 1.0), 2), smoothing, mode="constant")
        require(field.max() > level, "No surface at this level")
        verts, faces, _, _ = marching_cubes(field, level, gradient_direction="ascent", allow_degenerate=False)
        return {"verts": (self.origin + (verts - 1.5) * self.cell).tolist(), "faces": faces.tolist()}

    def export_vdb(self, path, field="density"):
        from .openvdb_native import write_vdb_float_grid

        require(field in SCALARS, "Unknown scalar grid")
        grid = getattr(self, field)
        voxels = {tuple(i): grid[tuple(i)] for i in np.argwhere(grid != 0)}
        return str(
            write_vdb_float_grid(
                Path(path),
                voxels=voxels,
                origin=self.origin + 0.5 * self.cell,
                voxel_size=self.cell,
                grid_name=field,
            )
        )

    def import_vdb(self, path, field="density", *, grid_name=None):
        from .openvdb_native import read_vdb_float_grid

        require(field in SCALARS, "Unknown scalar field")
        origin, cell, voxels = read_vdb_float_grid(path, grid_name=grid_name or field)
        offset = (np.asarray(origin) - self.origin) / self.cell - 0.5
        require(
            np.isclose(cell, self.cell) and np.allclose(offset, np.rint(offset), atol=1e-5, rtol=0),
            "VDB voxel size and centers must match domain",
        )
        grid = np.zeros_like(self.density)
        if voxels:
            coords = np.asarray(list(voxels)) + np.rint(offset).astype(int)
            vals = np.asarray(list(voxels.values()))
            require(
                (coords >= 0).all()
                and (coords < grid.shape).all()
                and np.isfinite(vals).all()
                and (vals >= 0).all(),
                "VDB field outside domain or invalid values",
            )
            grid[tuple(coords.T)] = vals
        setattr(self, field, grid)
        return self

    def material(
        self,
        *,
        density="density",
        emission="flame",
        sigma_t=1.5,
        albedo=0.85,
        color=(1.0, 0.35, 0.04),
        strength=1.0,
    ):
        """Write aligned fields and return a render_v2.volumes entry."""
        rgb, sigma_t, albedo, strength = _material_values(density, emission, color, sigma_t, albedo, strength)
        self.save_frame()
        return {
            "fluid": self.name,
            "frame": self.frame,
            "density": density,
            "emission": emission,
            "sigma_t": sigma_t,
            "albedo": albedo,
            "color": rgb.tolist(),
            "strength": strength,
        }


def _material_values(density, emission, color, sigma_t, albedo, strength):
    rgb = xyz(color)
    require(
        density in SCALARS
        and emission in (*SCALARS, None)
        and (rgb >= 0).all()
        and np.isfinite([sigma_t, albedo, strength]).all()
        and min(sigma_t, strength) >= 0
        and 0 <= albedo <= 1,
        "Invalid volume material",
    )
    return rgb, float(sigma_t), float(albedo), float(strength)


def pack_volume(root, material, target):
    """Serialize x-fastest density and emission for the native CPU integrator."""
    domain = Fluid(root, material["fluid"]).load_frame(material["frame"])
    density = material.get("density", "density")
    emission = material.get("emission", "flame")
    color, sigma, albedo, strength = _material_values(
        density,
        emission,
        material.get("color", (1, 0.35, 0.04)),
        material.get("sigma_t", 1.5),
        material.get("albedo", 0.85),
        material.get("strength", 1),
    )
    with target.open("wb") as stream:
        for key in (density, emission):
            grid = getattr(domain, key) if key else np.zeros_like(domain.density)
            grid.T.astype(np.float32, copy=False).tofile(stream)
    params = (*domain.origin, *domain.upper, *domain.density.shape, sigma, albedo, 0, *(color * strength))
    return "fluid_box " + " ".join(map(str, params)) + " " + str(target.resolve())
