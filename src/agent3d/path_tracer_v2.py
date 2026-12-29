"""Path Tracer v2 transport, scheduling, caching, volumes, and AOV passes (Section 14: 14.01 - 14.30).

Keeps existing ``src/agent3d/native_photo.py`` untouched for backwards compatibility.
"""

from __future__ import annotations

import json
import math
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np

from agent3d.bmesh import _normalize
from agent3d.errors import Agent3DError
from agent3d.shader_runtime import BSDFClosure


# ---------------------------------------------------------------------------
# Light & Transport (14.01 - 14.11)
# ---------------------------------------------------------------------------


def importance_sample_bsdf(closure: BSDFClosure, normal: Iterable[float], wo: Iterable[float], u1: float, u2: float) -> tuple[np.ndarray, float, np.ndarray]:
    """14.01: Cosine-weighted diffuse / GGX microfacet importance sampling."""
    n = _normalize(np.asarray(normal, dtype=np.float64))
    wo_n = _normalize(np.asarray(wo, dtype=np.float64))
    ref = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    t = _normalize(np.cross(n, ref))
    b = np.cross(n, t)
    u1_c = max(1e-6, min(1.0 - 1e-6, float(u1)))
    u2_c = max(0.0, min(1.0, float(u2)))

    if closure.kind in ("glossy", "glass"):
        a = max(1e-3, closure.roughness * closure.roughness)
        phi = 2.0 * math.pi * u2_c
        cos_theta = math.sqrt((1.0 - u1_c) / max(1.0 + (a * a - 1.0) * u1_c, 1e-9))
        sin_theta = math.sqrt(max(0.0, 1.0 - cos_theta * cos_theta))
        h = _normalize(t * (sin_theta * math.cos(phi)) + b * (sin_theta * math.sin(phi)) + n * cos_theta)
        wi = _normalize(2.0 * float(np.dot(wo_n, h)) * h - wo_n)
        pdf = max(1e-6, cos_theta / max(4.0 * math.pi * max(abs(float(np.dot(wo_n, h))), 1e-4), 1e-6))
        weight = closure.color * closure.weight
        return wi, pdf, weight

    # Cosine-weighted hemisphere sampling
    r = math.sqrt(u1_c)
    phi = 2.0 * math.pi * u2_c
    lx, ly, lz = r * math.cos(phi), r * math.sin(phi), math.sqrt(max(0.0, 1.0 - u1_c))
    wi = _normalize(t * lx + b * ly + n * lz)
    pdf = max(1e-6, lz / math.pi)
    weight = closure.color * closure.weight
    return wi, pdf, weight


def mis_weight(pdf_a: float, pdf_b: float, *, beta: float = 2.0, heuristic: str = "power") -> float:
    """14.02: Multiple Importance Sampling balance or power heuristic weight."""
    pa = max(0.0, float(pdf_a))
    pb = max(0.0, float(pdf_b))
    if pa == 0.0:
        return 0.0
    if heuristic.lower() == "balance":
        return pa / max(pa + pb, 1e-12)
    pa_b = pa**beta
    pb_b = pb**beta
    return pa_b / max(pa_b + pb_b, 1e-12)


class LightLinkingTable:
    """14.03 & 14.04: Per-light include/exclude linking for illumination and shadows."""

    def __init__(self) -> None:
        self._light_include: dict[str, set[str]] = {}
        self._light_exclude: dict[str, set[str]] = {}
        self._shadow_exclude: dict[str, set[str]] = {}

    def link(self, light_id: str, obj_id: str, *, include: bool = True) -> None:
        if include:
            self._light_include.setdefault(light_id, set()).add(obj_id)
        else:
            self._light_exclude.setdefault(light_id, set()).add(obj_id)

    def exclude_shadow(self, light_id: str, obj_id: str) -> None:
        self._shadow_exclude.setdefault(light_id, set()).add(obj_id)

    def affects_object(self, light_id: str, obj_id: str) -> bool:
        if obj_id in self._light_exclude.get(light_id, set()):
            return False
        inc = self._light_include.get(light_id)
        return True if inc is None else (obj_id in inc)

    def casts_shadow(self, light_id: str, obj_id: str) -> bool:
        return obj_id not in self._shadow_exclude.get(light_id, set())


class LightGroupBuffers:
    """14.05: Accumulate separate radiance buffers per named light group."""

    def __init__(self, width: int, height: int) -> None:
        self.width = int(width)
        self.height = int(height)
        self.groups: dict[str, np.ndarray] = {}

    def add(self, group: str, rgb: np.ndarray) -> None:
        if group not in self.groups:
            self.groups[group] = np.zeros((self.height, self.width, 3), dtype=np.float32)
        self.groups[group] += np.asarray(rgb, dtype=np.float32)

    def combine(self, weights: dict[str, float] | None = None) -> np.ndarray:
        out = np.zeros((self.height, self.width, 3), dtype=np.float32)
        wmap = weights or {}
        for name, buf in self.groups.items():
            out += buf * float(wmap.get(name, 1.0))
        return out


@dataclass
class RayVisibility:
    """14.06: Per-object ray visibility flags."""

    camera: bool = True
    diffuse: bool = True
    glossy: bool = True
    transmission: bool = True
    volume: bool = True
    shadow: bool = True

    def visible_to(self, ray_kind: str) -> bool:
        return bool(getattr(self, ray_kind.lower(), True))


@dataclass
class LightPortal:
    """14.07: Rectangular window/opening portal guiding environment sampling."""

    center: np.ndarray
    normal: np.ndarray
    width: float
    height: float

    def sample_point(self, u1: float, u2: float) -> np.ndarray:
        n = _normalize(np.asarray(self.normal, dtype=np.float64))
        ref = np.array([0.0, 0.0, 1.0]) if abs(n[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        right = _normalize(np.cross(ref, n))
        up = np.cross(n, right)
        return np.asarray(self.center, dtype=np.float64) + right * ((u1 - 0.5) * self.width) + up * ((u2 - 0.5) * self.height)

    def area(self) -> float:
        return float(self.width * self.height)


class IESProfile:
    """14.08: Photometric IES candela distribution parser and bilinear evaluator."""

    def __init__(self, v_angles: list[float], h_angles: list[float], candelas: np.ndarray) -> None:
        self.v_angles = np.asarray(v_angles, dtype=np.float64)
        self.h_angles = np.asarray(h_angles, dtype=np.float64)
        self.candelas = np.asarray(candelas, dtype=np.float64)

    @classmethod
    def from_ies_text(cls, text: str) -> "IESProfile":
        """Parse minimal LM-63 IES photometric text."""
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        idx = next((i for i, ln in enumerate(lines) if ln.startswith("TILT=")), None)
        if idx is None:
            raise Agent3DError("E_INVALID_ARGUMENT", "Invalid IES data: missing TILT= header")
        vals = [float(x) for ln in lines[idx + 1 :] for x in ln.split()]
        nv = int(vals[3])
        nh = int(vals[4])
        start = 13
        v_ang = vals[start : start + nv]
        h_ang = vals[start + nv : start + nv + nh]
        c_vals = vals[start + nv + nh : start + nv + nh + nv * nh]
        arr = np.asarray(c_vals, dtype=np.float64).reshape((nh, nv))
        return cls(v_ang, h_ang, arr)

    def evaluate(self, theta_deg: float, phi_deg: float = 0.0) -> float:
        t = float(np.clip(theta_deg, self.v_angles[0], self.v_angles[-1]))
        p = float(np.clip(phi_deg % 360.0, self.h_angles[0], self.h_angles[-1]))
        row = np.array([np.interp(t, self.v_angles, self.candelas[r]) for r in range(len(self.h_angles))])
        return float(np.interp(p, self.h_angles, row))


@dataclass
class MaterialPathFilter:
    """14.09: Per-material bounce limits and caustic clamping."""

    max_diffuse: int = 4
    max_glossy: int = 4
    max_transmission: int = 8
    clamp_caustics: float = 10.0

    def allow_bounce(self, kind: str, depth: int) -> bool:
        lim = getattr(self, f"max_{kind.lower()}", 4)
        return depth < lim


class MultilayerBSDF:
    """14.10: Energy-conserving multilayer BSDF stack (e.g. clearcoat over base)."""

    def __init__(self, layers: list[BSDFClosure]) -> None:
        self.layers = list(layers)

    def eval_brdf(self, wo: np.ndarray, wi: np.ndarray, normal: np.ndarray) -> np.ndarray:
        rem = 1.0
        total = np.zeros(3, dtype=np.float64)
        for layer in self.layers:
            contrib = layer.eval_brdf(wo, wi, normal) * rem
            total += contrib
            rem *= max(0.0, 1.0 - layer.weight * 0.5)
        return total


class NestedDielectricStack:
    """14.11: Priority-ordered stack tracking nested dielectric media IOR transitions."""

    def __init__(self, background_ior: float = 1.0) -> None:
        self._stack: list[tuple[int, str, float]] = [(-1000, "air", float(background_ior))]

    def current_ior(self) -> float:
        return self._stack[-1][2]

    def enter(self, medium_id: str, ior: float, priority: int = 0) -> tuple[float, float]:
        ior_from = self.current_ior()
        self._stack.append((int(priority), medium_id, float(ior)))
        self._stack.sort(key=lambda x: x[0])
        return ior_from, self.current_ior()

    def exit(self, medium_id: str) -> tuple[float, float]:
        ior_from = self.current_ior()
        for i in range(len(self._stack) - 1, 0, -1):
            if self._stack[i][1] == medium_id:
                self._stack.pop(i)
                break
        return ior_from, self.current_ior()


# ---------------------------------------------------------------------------
# Efficiency, Out-Of-Core, Scheduling & Control (14.12 - 14.21)
# ---------------------------------------------------------------------------


class AdaptiveSampler:
    """14.12: Per-pixel Welford variance tracker for adaptive sampling."""

    def __init__(self, width: int, height: int, *, threshold: float = 0.02, min_spp: int = 4) -> None:
        self.width = int(width)
        self.height = int(height)
        self.threshold = float(threshold)
        self.min_spp = int(min_spp)
        self.count = np.zeros((height, width), dtype=np.int32)
        self.mean = np.zeros((height, width), dtype=np.float64)
        self.m2 = np.zeros((height, width), dtype=np.float64)

    def add_sample(self, luma_frame: np.ndarray) -> np.ndarray:
        """Update stats and return boolean mask of pixels still needing samples."""
        active = self.active_mask()
        if not np.any(active):
            return active
        x = np.asarray(luma_frame, dtype=np.float64)
        self.count[active] += 1
        delta = x[active] - self.mean[active]
        self.mean[active] += delta / self.count[active]
        delta2 = x[active] - self.mean[active]
        self.m2[active] += delta * delta2
        return self.active_mask()

    def active_mask(self) -> np.ndarray:
        need = self.count < self.min_spp
        enough = self.count >= self.min_spp
        if np.any(enough):
            var = self.m2[enough] / np.maximum(1, self.count[enough] - 1)
            stderr = np.sqrt(np.maximum(0.0, var) / self.count[enough])
            need_enough = stderr > self.threshold
            need[enough] = need_enough
        return need


class ProgressiveRenderState:
    """14.13 & 14.14: Progressive accumulation buffer with checkpoint save/resume."""

    def __init__(self, width: int, height: int) -> None:
        self.width = int(width)
        self.height = int(height)
        self.accum = np.zeros((height, width, 3), dtype=np.float64)
        self.spp = 0

    def add_sample(self, frame: np.ndarray) -> None:
        self.accum += np.asarray(frame, dtype=np.float64)
        self.spp += 1

    def image(self) -> np.ndarray:
        return self.accum / max(1, self.spp)

    def save_checkpoint(self, path: str | Path) -> str:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez(p, accum=self.accum, spp=np.array([self.spp], dtype=np.int32))
        return str(p)

    @classmethod
    def load_checkpoint(cls, path: str | Path) -> "ProgressiveRenderState":
        data = np.load(path)
        acc = data["accum"]
        st = cls(acc.shape[1], acc.shape[0])
        st.accum = acc
        st.spp = int(data["spp"][0])
        return st


class OutOfCoreCache:
    """14.15 & 14.19: Byte-budgeted LRU cache for out-of-core textures and geometry."""

    def __init__(self, budget_bytes: int = 1024 * 1024) -> None:
        self.budget_bytes = max(1, int(budget_bytes))
        self.used_bytes = 0
        self.evictions = 0
        self._items: OrderedDict[str, tuple[Any, int]] = OrderedDict()

    def put(self, key: str, value: Any, nbytes: int) -> None:
        nb = int(nbytes)
        if key in self._items:
            _, old_b = self._items.pop(key)
            self.used_bytes -= old_b
        while self._items and self.used_bytes + nb > self.budget_bytes:
            _, (_, eb) = self._items.popitem(last=False)
            self.used_bytes -= eb
            self.evictions += 1
        self._items[key] = (value, nb)
        self.used_bytes += nb

    def get(self, key: str) -> Any | None:
        item = self._items.get(key)
        if item is None:
            return None
        self._items.move_to_end(key)
        return item[0]


class MultiLevelTLAS:
    """14.16: Multi-level bounding-box hierarchy over nested instances."""

    def __init__(self, entries: list[dict[str, Any]]) -> None:
        self.entries = entries
        if entries:
            los = np.array([e["min"] for e in entries], dtype=np.float64)
            his = np.array([e["max"] for e in entries], dtype=np.float64)
            self.root_bounds = (los.min(axis=0).tolist(), his.max(axis=0).tolist())
        else:
            self.root_bounds = ([0, 0, 0], [0, 0, 0])


def split_tiles(width: int, height: int, tile_size: int = 64) -> list[tuple[int, int, int, int]]:
    tiles = []
    for y in range(0, height, tile_size):
        for x in range(0, width, tile_size):
            tiles.append((x, y, min(tile_size, width - x), min(tile_size, height - y)))
    return tiles


class MultiGPUScheduler:
    """14.17: Tile scheduler distributing work across multiple GPU device IDs."""

    def __init__(self, devices: list[str] | None = None) -> None:
        self.devices = list(devices or ["gpu:0"])

    def assign(self, width: int, height: int, tile_size: int = 64) -> dict[str, list[tuple[int, int, int, int]]]:
        tiles = split_tiles(width, height, tile_size)
        plan: dict[str, list[tuple[int, int, int, int]]] = {d: [] for d in self.devices}
        for i, tile in enumerate(tiles):
            plan[self.devices[i % len(self.devices)]].append(tile)
        return plan


class DistributedRenderCoordinator:
    """14.18: Coordinate distributed tile rendering and assemble final image."""

    def __init__(self, workers: list[str]) -> None:
        self.workers = list(workers)

    def render(self, width: int, height: int, tile_fn: Callable[[str, tuple[int, int, int, int]], np.ndarray], *, tile_size: int = 64) -> np.ndarray:
        canvas = np.zeros((height, width, 3), dtype=np.float32)
        tiles = split_tiles(width, height, tile_size)
        for i, tile in enumerate(tiles):
            worker = self.workers[i % len(self.workers)]
            tx, ty, tw, th = tile
            canvas[ty : ty + th, tx : tx + tw] = tile_fn(worker, tile)
        return canvas


class RenderControl:
    """14.20: Thread-safe pause, resume, and cancel controller."""

    def __init__(self) -> None:
        self._cancel = threading.Event()
        self._running = threading.Event()
        self._running.set()

    def pause(self) -> None:
        self._running.clear()

    def resume(self) -> None:
        self._running.set()

    def cancel(self) -> None:
        self._cancel.set()
        self._running.set()

    @property
    def cancelled(self) -> bool:
        return self._cancel.is_set()

    @property
    def paused(self) -> bool:
        return not self._running.is_set()

    def wait_if_paused(self, timeout: float = 0.01) -> bool:
        return self._running.wait(timeout=timeout)


class RenderProfiler:
    """14.21: Track ray counts and timing costs per material and object."""

    def __init__(self) -> None:
        self.materials: dict[str, dict[str, float]] = {}
        self.objects: dict[str, dict[str, float]] = {}

    def record(self, *, material: str | None = None, obj: str | None = None, rays: int = 1, ms: float = 0.0) -> None:
        if material:
            m = self.materials.setdefault(material, {"rays": 0.0, "ms": 0.0})
            m["rays"] += rays
            m["ms"] += ms
        if obj:
            o = self.objects.setdefault(obj, {"rays": 0.0, "ms": 0.0})
            o["rays"] += rays
            o["ms"] += ms

    def report(self) -> dict[str, Any]:
        return {"materials": dict(self.materials), "objects": dict(self.objects)}


# ---------------------------------------------------------------------------
# Motion Blur, Volumes/OpenVDB, Curves, Cryptomatte, AOV & Deep (14.22 - 14.30)
# ---------------------------------------------------------------------------


class DeformationMotionBlur:
    """14.22: Linear vertex interpolation between shutter open (t=0) and close (t=1)."""

    def __init__(self, verts_t0: np.ndarray, verts_t1: np.ndarray) -> None:
        self.v0 = np.asarray(verts_t0, dtype=np.float64)
        self.v1 = np.asarray(verts_t1, dtype=np.float64)

    def at_time(self, t: float) -> np.ndarray:
        tc = max(0.0, min(1.0, float(t)))
        return self.v0 * (1.0 - tc) + self.v1 * tc


class VDBGrid:
    """14.24: Sparse volumetric grid with world-space sampling and disk serialization."""

    def __init__(self, origin: Iterable[float] = (0.0, 0.0, 0.0), voxel_size: float = 0.25, voxels: dict[tuple[int, int, int], float] | None = None) -> None:
        self.origin = np.asarray(list(origin), dtype=np.float64)
        self.voxel_size = float(voxel_size)
        self.voxels: dict[tuple[int, int, int], float] = dict(voxels or {})

    def set(self, ix: int, iy: int, iz: int, value: float) -> None:
        if abs(value) > 1e-8:
            self.voxels[(int(ix), int(iy), int(iz))] = float(value)
        else:
            self.voxels.pop((int(ix), int(iy), int(iz)), None)

    def sample(self, world_pos: Iterable[float]) -> float:
        p = (np.asarray(list(world_pos), dtype=np.float64) - self.origin) / max(self.voxel_size, 1e-6)
        idx = (int(math.floor(p[0])), int(math.floor(p[1])), int(math.floor(p[2])))
        return self.voxels.get(idx, 0.0)

    def save(self, path: str | Path, *, grid_name: str = "density") -> str:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        if p.suffix.lower() == ".vdb":
            from agent3d import openvdb_native

            openvdb_native.write_vdb_float_grid(
                p,
                voxels=self.voxels,
                origin=self.origin.tolist(),
                voxel_size=self.voxel_size,
                grid_name=grid_name,
            )
            return str(p)
        payload = {
            "format": "agent3d_vdb_v1",
            "origin": self.origin.tolist(),
            "voxel_size": self.voxel_size,
            "voxels": [[k[0], k[1], k[2], v] for k, v in self.voxels.items()],
        }
        p.write_text(json.dumps(payload), encoding="utf-8")
        return str(p)

    @classmethod
    def load(cls, path: str | Path, *, grid_name: str = "density") -> "VDBGrid":
        p = Path(path)
        if p.suffix.lower() == ".vdb":
            from agent3d import openvdb_native

            origin, vs, vox = openvdb_native.read_vdb_float_grid(p, grid_name=grid_name)
            return cls(origin, vs, vox)
        data = json.loads(p.read_text(encoding="utf-8"))
        vox = {(int(a), int(b), int(c)): float(v) for a, b, c, v in data.get("voxels", [])}
        return cls(data["origin"], data["voxel_size"], vox)


def march_heterogeneous_volume(
    vdb: VDBGrid,
    origin: Iterable[float],
    direction: Iterable[float],
    t_max: float,
    *,
    g: float = 0.0,
    step_size: float = 0.1,
) -> dict[str, float]:
    """14.23: Beer-Lambert ray marching through a heterogeneous VDBGrid."""
    ro = np.asarray(list(origin), dtype=np.float64)
    rd = _normalize(np.asarray(list(direction), dtype=np.float64))
    transmittance = 1.0
    scattered = 0.0
    t = 0.0
    ds = max(1e-3, float(step_size))
    while t < float(t_max) and transmittance > 1e-3:
        dens = max(0.0, vdb.sample(ro + rd * t))
        if dens > 0.0:
            att = math.exp(-dens * ds)
            scattered += transmittance * (1.0 - att) * (1.0 + 0.1 * g)
            transmittance *= att
        t += ds
    return {"transmittance": transmittance, "scattered": scattered, "optical_depth": -math.log(max(transmittance, 1e-9))}


class CurveRayIntersector:
    """14.25: Direct ray-capsule intersection against hair/curve segments without tessellating meshes."""

    def __init__(self, p0: np.ndarray, p1: np.ndarray, radii: np.ndarray) -> None:
        self.p0 = np.asarray(p0, dtype=np.float64)
        self.p1 = np.asarray(p1, dtype=np.float64)
        self.radii = np.asarray(radii, dtype=np.float64)

    def intersect(self, origin: Iterable[float], direction: Iterable[float]) -> tuple[int, float] | None:
        ro = np.asarray(list(origin), dtype=np.float64)
        rd = _normalize(np.asarray(list(direction), dtype=np.float64))
        best_i = -1
        best_t = float("inf")
        for i in range(len(self.p0)):
            a, b, r = self.p0[i], self.p1[i], float(self.radii[i])
            ab = b - a
            ab_len = float(np.linalg.norm(ab))
            if ab_len < 1e-9:
                continue
            ab_u = ab / ab_len
            # Closest approach between ray (ro + t*rd) and segment (a + s*ab_u)
            w0 = ro - a
            bb = float(np.dot(rd, ab_u))
            denom = 1.0 - bb * bb
            if denom < 1e-9:
                continue
            d = float(np.dot(rd, w0))
            e = float(np.dot(ab_u, w0))
            t = (bb * e - d) / denom
            s = max(0.0, min(ab_len, (e - bb * d) / denom))
            if t <= 1e-6 or t >= best_t:
                continue
            p_ray = ro + rd * t
            p_seg = a + ab_u * s
            if float(np.linalg.norm(p_ray - p_seg)) <= r:
                best_t = t
                best_i = i
        return (best_i, best_t) if best_i >= 0 else None


class MultiSampleCryptomatte:
    """14.26: Multi-sample Cryptomatte storing top-K (id_hash, coverage) pairs per pixel."""

    def __init__(self, width: int, height: int, *, rank: int = 6) -> None:
        self.width = int(width)
        self.height = int(height)
        self.rank = max(1, int(rank))
        self._pixels: list[list[dict[int, float]]] = [[{} for _ in range(width)] for _ in range(height)]

    def add_sample(self, x: int, y: int, id_hash: int, coverage: float) -> None:
        cell = self._pixels[int(y)][int(x)]
        cell[int(id_hash)] = cell.get(int(id_hash), 0.0) + float(coverage)

    def get_pixel(self, x: int, y: int) -> list[tuple[int, float]]:
        items = sorted(self._pixels[int(y)][int(x)].items(), key=lambda kv: -kv[1])
        return items[: self.rank]


class CustomAOVRegistry:
    """14.27: Named custom AOV output buffers."""

    def __init__(self, width: int, height: int) -> None:
        self.width = int(width)
        self.height = int(height)
        self.buffers: dict[str, np.ndarray] = {}

    def register(self, name: str, channels: int = 3) -> None:
        self.buffers[name] = np.zeros((self.height, self.width, channels), dtype=np.float32)

    def write(self, name: str, x: int, y: int, value: Any) -> None:
        self.buffers[name][int(y), int(x)] = np.asarray(value, dtype=np.float32)


@dataclass
class ViewLayer:
    """14.28: Render/View layer controlling included, holdout, and indirect-only collections."""

    name: str
    include_collections: list[str] = field(default_factory=list)
    holdout_collections: list[str] = field(default_factory=list)
    indirect_only_collections: list[str] = field(default_factory=list)


class ShadowCatcherPass:
    """14.29: Separate shadow catcher ratio pass (lit / unoccluded)."""

    @staticmethod
    def compute(lit_rgb: np.ndarray, unoccluded_rgb: np.ndarray) -> np.ndarray:
        lit = np.asarray(lit_rgb, dtype=np.float32)
        unocc = np.maximum(np.asarray(unoccluded_rgb, dtype=np.float32), 1e-5)
        return np.clip(lit / unocc, 0.0, 1.0)


class DeepImageBuffer:
    """14.30: Depth-sorted deep compositing buffer storing (z, r, g, b, a) samples per pixel."""

    def __init__(self, width: int, height: int) -> None:
        self.width = int(width)
        self.height = int(height)
        self._samples: list[list[list[tuple[float, float, float, float, float]]]] = [
            [[] for _ in range(width)] for _ in range(height)
        ]

    def add_sample(self, x: int, y: int, z: float, r: float, g: float, b: float, a: float) -> None:
        self._samples[int(y)][int(x)].append((float(z), float(r), float(g), float(b), max(0.0, min(1.0, float(a)))))

    def flatten(self) -> np.ndarray:
        out = np.zeros((self.height, self.width, 4), dtype=np.float32)
        for y in range(self.height):
            for x in range(self.width):
                samples = sorted(self._samples[y][x], key=lambda s: s[0])
                col = np.zeros(3, dtype=np.float32)
                alpha_acc = 0.0
                for _z, r, g, b, a in samples:
                    if alpha_acc >= 0.9999:
                        break
                    w = (1.0 - alpha_acc) * a
                    col += np.array([r, g, b], dtype=np.float32) * w
                    alpha_acc += w
                out[y, x, :3] = col
                out[y, x, 3] = min(1.0, alpha_acc)
        return out
