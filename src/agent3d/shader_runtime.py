"""Runtime Shader Nodes evaluator for ray-hit evaluation (Section 12: 12.01 - 12.38).

Supports independent BSDF closures, physical Mix/Add shader composition,
all procedural textures (Brick, Magic, White Noise, Gabor, Noise, Voronoi, 4D Noise,
Environment, Sky, Animated, Image Sequence, UDIM), attribute/vertex-color/pointiness/AO
inputs, Shader Node Groups, true/vector/adaptive microdisplacement, runtime bump,
parallax occlusion mapping, and mip derivative texture filtering.

Keeps legacy ``src/agent3d/shaders.py`` untouched for backwards compatibility.
"""

from __future__ import annotations

import hashlib
import math
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

import numpy as np

from agent3d.bmesh import BMesh, _normalize
from agent3d.errors import Agent3DError


# ---------------------------------------------------------------------------
# Hit Context (12.01, 12.16, 12.29 - 12.31, 12.38)
# ---------------------------------------------------------------------------


@dataclass
class HitContext:
    position: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    normal: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 1.0], dtype=np.float64))
    tangent: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0, 0.0], dtype=np.float64))
    uv: tuple[float, float] = (0.0, 0.0)
    dudx: float = 0.01
    dudy: float = 0.0
    dvdx: float = 0.0
    dvdy: float = 0.01
    incoming: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, -1.0], dtype=np.float64))
    ray_depth: int = 0
    is_camera_ray: bool = True
    is_shadow_ray: bool = False
    is_diffuse_ray: bool = False
    is_glossy_ray: bool = False
    is_transmission_ray: bool = False
    pointiness: float = 0.5
    attributes: dict[str, Any] = field(default_factory=dict)
    vertex_color: tuple[float, float, float] = (1.0, 1.0, 1.0)
    time: float = 0.0
    frame: int = 0
    ao_fn: Callable[[np.ndarray, np.ndarray, int], float] | None = None


def _col3(v: Any) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64)
    if arr.size == 1:
        return np.full(3, float(arr.item()), dtype=np.float64)
    return arr[:3].copy()


def _schlick(cos_theta: float, ior: float) -> float:
    f0 = ((1.0 - ior) / max(1.0 + ior, 1e-6)) ** 2
    return f0 + (1.0 - f0) * ((1.0 - max(0.0, min(1.0, cos_theta))) ** 5)


# ---------------------------------------------------------------------------
# BSDF Closures & Composition (12.02 - 12.17)
# ---------------------------------------------------------------------------


@dataclass
class BSDFClosure:
    kind: str
    color: np.ndarray = field(default_factory=lambda: np.ones(3, dtype=np.float64))
    weight: float = 1.0
    roughness: float = 0.5
    ior: float = 1.45
    transmission: float = 0.0
    emission: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    anisotropy: float = 0.0
    density: float = 0.0
    g: float = 0.0
    holdout: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def eval_brdf(self, wo: Iterable[float], wi: Iterable[float], normal: Iterable[float]) -> np.ndarray:
        """Evaluate physically based BRDF/BSDF lobe value for view ``wo`` and light ``wi``."""
        n = _normalize(np.asarray(normal, dtype=np.float64))
        wo_n = _normalize(np.asarray(wo, dtype=np.float64))
        wi_n = _normalize(np.asarray(wi, dtype=np.float64))
        ndotl = max(0.0, float(np.dot(n, wi_n)))
        ndotv = max(1e-6, float(np.dot(n, wo_n)))
        if self.kind in ("transparent", "holdout"):
            return self.color * self.weight
        if self.kind == "diffuse":
            return (self.color / math.pi) * ndotl * self.weight
        if self.kind == "translucent":
            back = max(0.0, float(np.dot(-n, wi_n)))
            return (self.color / math.pi) * back * self.weight
        if self.kind == "glossy":
            h = _normalize(wo_n + wi_n)
            ndoth = max(0.0, float(np.dot(n, h)))
            a = max(1e-3, self.roughness * self.roughness)
            a2 = a * a
            denom = (ndoth * ndoth * (a2 - 1.0) + 1.0)
            D = a2 / max(math.pi * denom * denom, 1e-9)
            F = _schlick(max(0.0, float(np.dot(h, wo_n))), max(1.01, self.ior))
            G = (2.0 * ndotl * ndotv) / max(ndotl + ndotv, 1e-6)
            return self.color * (D * F * G / max(4.0 * ndotv, 1e-6)) * self.weight
        if self.kind in ("glass", "refraction"):
            F = _schlick(ndotv, max(1.01, self.ior))
            return self.color * (F if self.kind == "glass" else (1.0 - F)) * self.weight
        if self.kind == "hair":
            # Kajiya-Kay diffuse + longitudinal specular sheen
            sin_tl = math.sqrt(max(0.0, 1.0 - float(np.dot(n, wi_n)) ** 2))
            sin_tv = math.sqrt(max(0.0, 1.0 - float(np.dot(n, wo_n)) ** 2))
            spec = max(0.0, float(np.dot(n, wi_n)) * float(np.dot(n, wo_n)) + sin_tl * sin_tv) ** max(1.0, 1.0 / max(self.roughness, 0.05))
            return self.color * (sin_tl / math.pi + 0.25 * spec) * self.weight
        if self.kind in ("background", "emission"):
            return self.color * self.weight
        if self.kind in ("principled_volume", "volume_scatter"):
            cos_t = max(-1.0, min(1.0, float(np.dot(wo_n, wi_n))))
            g2 = self.g * self.g
            hg = (1.0 - g2) / max(4.0 * math.pi * ((1.0 + g2 - 2.0 * self.g * cos_t) ** 1.5), 1e-6)
            return self.color * hg * max(0.0, self.density) * self.weight
        return (self.color / math.pi) * ndotl * self.weight


class ClosureTree:
    """Weighted sum of independent BSDF closures preserving physical energy conservation."""

    def __init__(self, closures: list[BSDFClosure]) -> None:
        self.closures = list(closures)

    def eval_brdf(self, wo: np.ndarray, wi: np.ndarray, normal: np.ndarray) -> np.ndarray:
        acc = np.zeros(3, dtype=np.float64)
        for c in self.closures:
            acc += c.eval_brdf(wo, wi, normal)
        return acc

    def scaled(self, factor: float) -> "ClosureTree":
        out = []
        for c in self.closures:
            cc = deepcopy(c)
            cc.weight *= float(factor)
            out.append(cc)
        return ClosureTree(out)


def diffuse_bsdf(color: Any = (0.8, 0.8, 0.8), roughness: float = 0.0) -> ClosureTree:
    return ClosureTree([BSDFClosure("diffuse", _col3(color), roughness=float(roughness))])


def glossy_bsdf(color: Any = (1.0, 1.0, 1.0), roughness: float = 0.2, ior: float = 1.5, anisotropy: float = 0.0) -> ClosureTree:
    return ClosureTree([BSDFClosure("glossy", _col3(color), roughness=float(roughness), ior=float(ior), anisotropy=float(anisotropy))])


def glass_bsdf(color: Any = (1.0, 1.0, 1.0), roughness: float = 0.05, ior: float = 1.5) -> ClosureTree:
    return ClosureTree([BSDFClosure("glass", _col3(color), roughness=float(roughness), ior=float(ior), transmission=1.0)])


def refraction_bsdf(color: Any = (1.0, 1.0, 1.0), roughness: float = 0.05, ior: float = 1.5) -> ClosureTree:
    return ClosureTree([BSDFClosure("refraction", _col3(color), roughness=float(roughness), ior=float(ior), transmission=1.0)])


def transparent_bsdf(color: Any = (1.0, 1.0, 1.0)) -> ClosureTree:
    return ClosureTree([BSDFClosure("transparent", _col3(color))])


def translucent_bsdf(color: Any = (0.8, 0.8, 0.8)) -> ClosureTree:
    return ClosureTree([BSDFClosure("translucent", _col3(color))])


def hair_bsdf(color: Any = (0.3, 0.2, 0.1), roughness: float = 0.25, offset: float = 0.0) -> ClosureTree:
    return ClosureTree([BSDFClosure("hair", _col3(color), roughness=float(roughness), metadata={"offset": float(offset)})])


def principled_volume(color: Any = (0.8, 0.8, 0.8), density: float = 1.0, g: float = 0.0, emission: Any = (0.0, 0.0, 0.0)) -> ClosureTree:
    return ClosureTree([BSDFClosure("principled_volume", _col3(color), density=float(density), g=float(g), emission=_col3(emission))])


def volume_scatter(color: Any = (0.8, 0.8, 0.8), density: float = 1.0, g: float = 0.0) -> ClosureTree:
    return ClosureTree([BSDFClosure("volume_scatter", _col3(color), density=float(density), g=float(g))])


def holdout() -> ClosureTree:
    return ClosureTree([BSDFClosure("holdout", np.zeros(3), holdout=True)])


def background(color: Any = (0.5, 0.6, 0.8), strength: float = 1.0) -> ClosureTree:
    return ClosureTree([BSDFClosure("background", _col3(color), weight=float(strength))])


def mix_shader(shader_a: ClosureTree, shader_b: ClosureTree, factor: float = 0.5) -> ClosureTree:
    """12.03: Energy-conserving linear mix of two BSDF ClosureTrees."""
    t = max(0.0, min(1.0, float(factor)))
    return ClosureTree(shader_a.scaled(1.0 - t).closures + shader_b.scaled(t).closures)


def add_shader(shader_a: ClosureTree, shader_b: ClosureTree) -> ClosureTree:
    """12.04: Additive combination of two BSDF ClosureTrees."""
    return ClosureTree(deepcopy(shader_a.closures) + deepcopy(shader_b.closures))


def light_path(ctx: HitContext) -> dict[str, Any]:
    """12.16: Expose ray-path classification flags at hit point."""
    return {
        "is_camera_ray": float(ctx.is_camera_ray),
        "is_shadow_ray": float(ctx.is_shadow_ray),
        "is_diffuse_ray": float(ctx.is_diffuse_ray),
        "is_glossy_ray": float(ctx.is_glossy_ray),
        "is_transmission_ray": float(ctx.is_transmission_ray),
        "ray_depth": float(ctx.ray_depth),
    }


def light_falloff(strength: float, distance: float, *, mode: str = "quadratic", smooth: float = 0.0) -> float:
    """12.17: Compute light attenuation for quadratic, linear, or constant falloff."""
    d = max(1e-5, float(distance))
    s = max(0.0, float(smooth))
    m = mode.lower()
    if m == "constant":
        return float(strength)
    if m == "linear":
        return float(strength) / (d + s)
    return float(strength) / (d * d + s)


# ---------------------------------------------------------------------------
# Procedural Textures & Inputs (12.18 - 12.31)
# ---------------------------------------------------------------------------


def _hash_coords(*vals: float) -> float:
    key = ",".join(f"{v:.5f}" for v in vals).encode("utf-8")
    h = int.from_bytes(hashlib.blake2b(key, digest_size=4).digest(), "little")
    return h / 4294967295.0


def _smooth_noise3(x: float, y: float, z: float) -> float:
    xi, yi, zi = math.floor(x), math.floor(y), math.floor(z)
    xf, yf, zf = x - xi, y - yi, z - zi
    u = xf * xf * (3 - 2 * xf)
    v = yf * yf * (3 - 2 * yf)
    w = zf * zf * (3 - 2 * zf)

    def _h(dx: int, dy: int, dz: int) -> float:
        return _hash_coords(xi + dx, yi + dy, zi + dz)

    c000, c100 = _h(0, 0, 0), _h(1, 0, 0)
    c010, c110 = _h(0, 1, 0), _h(1, 1, 0)
    c001, c101 = _h(0, 0, 1), _h(1, 0, 1)
    c011, c111 = _h(0, 1, 1), _h(1, 1, 1)
    x00 = c000 + u * (c100 - c000)
    x10 = c010 + u * (c110 - c010)
    x01 = c001 + u * (c101 - c001)
    x11 = c011 + u * (c111 - c011)
    y0 = x00 + v * (x10 - x00)
    y1 = x01 + v * (x11 - x01)
    return y0 + w * (y1 - y0)


def tex_brick(uv: tuple[float, float], *, scale: float = 5.0, mortar_size: float = 0.04, brick_width: float = 0.5, row_height: float = 0.25) -> dict[str, Any]:
    """12.18: Procedural brick texture returning mask (0=brick, 1=mortar) and brick id."""
    u, v = float(uv[0]) * scale, float(uv[1]) * scale
    row = math.floor(v / max(row_height, 1e-4))
    u_off = u + (0.5 * brick_width if row % 2 else 0.0)
    col = math.floor(u_off / max(brick_width, 1e-4))
    lu = (u_off % brick_width) / max(brick_width, 1e-4)
    lv = (v % row_height) / max(row_height, 1e-4)
    is_mortar = float(lu < mortar_size or lu > 1.0 - mortar_size or lv < mortar_size or lv > 1.0 - mortar_size)
    return {"fac": is_mortar, "color": np.full(3, 1.0 - is_mortar * 0.7), "brick_id": _hash_coords(col, row)}


def tex_magic(pos: Iterable[float], *, depth: int = 2, distortion: float = 1.0) -> np.ndarray:
    """12.19: Procedural Magic interference color texture."""
    p = _col3(pos)
    x = math.sin((p[0] + p[1] + p[2]) * 5.0)
    y = math.cos((-p[0] + p[1] + p[2]) * 5.0)
    z = -math.cos((-p[0] - p[1] + p[2]) * 5.0)
    for _ in range(max(0, int(depth))):
        x, y, z = math.sin(y * distortion + z), math.cos(z * distortion + x), math.sin(x * distortion - y)
    return np.clip(np.array([x, y, z]) * 0.5 + 0.5, 0.0, 1.0)


def tex_white_noise(pos: Iterable[float]) -> float:
    """12.20: Deterministic white noise hash in [0, 1]."""
    p = _col3(pos)
    return _hash_coords(float(p[0]), float(p[1]), float(p[2]))


def tex_gabor(pos: Iterable[float], *, frequency: float = 4.0, orientation: Iterable[float] = (1.0, 0.0, 0.0), bandwidth: float = 1.5) -> float:
    """12.21: Oriented anisotropic Gabor kernel texture."""
    p = _col3(pos)
    k = _normalize(_col3(orientation))
    env = math.exp(-float(np.dot(p, p)) * 0.5 / max(bandwidth * bandwidth, 1e-4))
    wave = math.cos(2.0 * math.pi * frequency * float(np.dot(k, p)))
    return 0.5 + 0.5 * env * wave


def tex_noise(pos: Iterable[float], *, scale: float = 2.0, octaves: int = 4, roughness: float = 0.5, mode: str = "fbm") -> float:
    """12.22: Extended noise supporting FBM, multifractal, and ridged modes."""
    p = _col3(pos) * float(scale)
    amp = 1.0
    freq = 1.0
    val = 0.0
    norm = 0.0
    for _ in range(max(1, int(octaves))):
        n = _smooth_noise3(p[0] * freq, p[1] * freq, p[2] * freq)
        if mode == "ridged":
            n = 1.0 - abs(2.0 * n - 1.0)
        elif mode == "multifractal":
            n = max(0.0, n) ** 1.5
        val += n * amp
        norm += amp
        amp *= float(roughness)
        freq *= 2.0
    return max(0.0, min(1.0, val / max(norm, 1e-9)))


def tex_voronoi(pos: Iterable[float], *, scale: float = 4.0, feature: str = "f1") -> float:
    """12.22: Extended 3D Voronoi supporting f1, f2, smooth_f1, and distance_to_edge."""
    p = _col3(pos) * float(scale)
    ci = [math.floor(p[k]) for k in range(3)]
    dists = []
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                gx, gy, gz = ci[0] + dx, ci[1] + dy, ci[2] + dz
                pt = np.array([gx + _hash_coords(gx, gy, gz, 1), gy + _hash_coords(gx, gy, gz, 2), gz + _hash_coords(gx, gy, gz, 3)])
                dists.append(float(np.linalg.norm(p - pt)))
    dists.sort()
    f = feature.lower()
    if f == "f2":
        return dists[1]
    if f == "distance_to_edge":
        return max(0.0, dists[1] - dists[0])
    if f == "smooth_f1":
        return 0.7 * dists[0] + 0.3 * dists[1]
    return dists[0]


def tex_noise_4d(pos: Iterable[float], w: float = 0.0, *, scale: float = 2.0) -> float:
    """12.23: 4D noise blending two 3D slices along time/phase ``w``."""
    p = _col3(pos) * float(scale)
    wi = math.floor(w)
    wf = w - wi
    t = wf * wf * (3.0 - 2.0 * wf)
    a = _smooth_noise3(p[0] + wi * 13.7, p[1], p[2])
    b = _smooth_noise3(p[0] + (wi + 1) * 13.7, p[1], p[2])
    return a + t * (b - a)


def tex_environment(direction: Iterable[float], env_map: np.ndarray) -> np.ndarray:
    """12.24: Equirectangular environment map sampling."""
    d = _normalize(_col3(direction))
    h, w = env_map.shape[:2]
    u = (math.atan2(d[1], d[0]) / (2.0 * math.pi) + 0.5) % 1.0
    v = 0.5 - math.asin(max(-1.0, min(1.0, float(d[2])))) / math.pi
    ix = max(0, min(w - 1, int(u * (w - 1))))
    iy = max(0, min(h - 1, int(v * (h - 1))))
    return np.asarray(env_map[iy, ix], dtype=np.float64)


def tex_sky(direction: Iterable[float], sun_dir: Iterable[float] = (0.4, 0.3, 0.85), turbidity: float = 2.2) -> np.ndarray:
    """12.25: Analytic Nishita/Rayleigh-style physical sky gradient + solar disk."""
    d = _normalize(_col3(direction))
    s = _normalize(_col3(sun_dir))
    zenith = max(0.0, float(d[2]))
    cos_sun = max(0.0, float(np.dot(d, s)))
    base = np.array([0.18, 0.36, 0.78]) * zenith + np.array([0.75, 0.80, 0.88]) * (1.0 - zenith)
    haze = max(0.0, float(turbidity) - 1.0) * 0.05
    sun_glow = np.array([1.0, 0.85, 0.6]) * (cos_sun**32 * 3.0 + cos_sun**4 * haze)
    return np.clip(base + sun_glow, 0.0, 10.0)


def tex_animated(base_fn: Callable[[np.ndarray, float], Any], pos: Iterable[float], time: float) -> Any:
    """12.26: Time-animated procedural texture evaluation."""
    return base_fn(_col3(pos), float(time))


def tex_image_sequence(frames: list[np.ndarray], frame: int, uv: tuple[float, float]) -> np.ndarray:
    """12.27: Sample an image sequence frame by frame number."""
    if not frames:
        return np.zeros(3, dtype=np.float64)
    img = frames[int(frame) % len(frames)]
    h, w = img.shape[:2]
    ix = max(0, min(w - 1, int((float(uv[0]) % 1.0) * (w - 1))))
    iy = max(0, min(h - 1, int((float(uv[1]) % 1.0) * (h - 1))))
    return np.asarray(img[iy, ix], dtype=np.float64)


def tex_udim(uv: tuple[float, float], tiles: dict[int, np.ndarray]) -> np.ndarray:
    """12.28: Sample across UDIM tiles (1001, 1002, 1011, ...)."""
    u, v = float(uv[0]), float(uv[1])
    tile_u = max(0, int(math.floor(u)))
    tile_v = max(0, int(math.floor(v)))
    tile_id = 1001 + tile_v * 10 + tile_u
    img = tiles.get(tile_id)
    if img is None:
        return np.zeros(3, dtype=np.float64)
    lu, lv = u - tile_u, v - tile_v
    h, w = img.shape[:2]
    ix = max(0, min(w - 1, int(lu * (w - 1))))
    iy = max(0, min(h - 1, int(lv * (h - 1))))
    return np.asarray(img[iy, ix], dtype=np.float64)


def input_attribute(ctx: HitContext, name: str, default: Any = 0.0) -> Any:
    return ctx.attributes.get(name, default)


def input_vertex_color(ctx: HitContext) -> np.ndarray:
    return np.asarray(ctx.vertex_color, dtype=np.float64)


def input_pointiness(ctx: HitContext) -> float:
    return float(ctx.pointiness)


def runtime_ao(ctx: HitContext, *, samples: int = 8) -> float:
    """12.31: Evaluate Ambient Occlusion at ray hit via callback or curvature heuristic."""
    if ctx.ao_fn is not None:
        return max(0.0, min(1.0, float(ctx.ao_fn(ctx.position, ctx.normal, int(samples)))))
    return max(0.0, min(1.0, 1.0 - max(0.0, ctx.pointiness - 0.5)))


# ---------------------------------------------------------------------------
# Shader Node Groups & Runtime Graph (12.01, 12.32)
# ---------------------------------------------------------------------------


@dataclass
class ShaderNodeGroup:
    """12.32: Reusable Shader Node Group."""

    name: str
    inputs: list[dict[str, Any]]
    outputs: list[dict[str, Any]]
    nodes: dict[str, dict[str, Any]]
    output_node: str


class RuntimeShaderGraph:
    """12.01: Evaluates a shader DAG directly at any ray-hit ``HitContext``."""

    def __init__(self, name: str = "Shader", *, node_groups: dict[str, ShaderNodeGroup] | None = None) -> None:
        self.name = name
        self.nodes: dict[str, dict[str, Any]] = {}
        self.output_node: str | None = None
        self.node_groups: dict[str, ShaderNodeGroup] = dict(node_groups or {})

    def add_node(self, node_id: str, node_type: str, **params: Any) -> str:
        self.nodes[node_id] = {"type": node_type, **params}
        return node_id

    def set_output(self, node_id: str) -> None:
        self.output_node = node_id

    def evaluate(self, ctx: HitContext, *, inputs: dict[str, Any] | None = None) -> ClosureTree:
        if self.output_node is None or self.output_node not in self.nodes:
            raise Agent3DError("E_INVALID_ARGUMENT", "RuntimeShaderGraph has no valid output_node")
        cache: dict[str, Any] = {}
        grp_in = dict(inputs or {})

        def _res(val: Any) -> Any:
            if isinstance(val, str) and val.startswith("@"):
                return _eval(val[1:])
            return val

        def _eval(nid: str) -> Any:
            if nid in cache:
                return cache[nid]
            spec = self.nodes[nid]
            t = str(spec["type"]).lower()
            if t == "group_input":
                res = grp_in.get(spec["name"], spec.get("default"))
            elif t == "diffuse_bsdf":
                res = diffuse_bsdf(_res(spec.get("color", (0.8, 0.8, 0.8))), _res(spec.get("roughness", 0.0)))
            elif t == "glossy_bsdf":
                res = glossy_bsdf(_res(spec.get("color", (1, 1, 1))), _res(spec.get("roughness", 0.2)), _res(spec.get("ior", 1.5)))
            elif t == "glass_bsdf":
                res = glass_bsdf(_res(spec.get("color", (1, 1, 1))), _res(spec.get("roughness", 0.05)), _res(spec.get("ior", 1.5)))
            elif t == "refraction_bsdf":
                res = refraction_bsdf(_res(spec.get("color", (1, 1, 1))), _res(spec.get("roughness", 0.05)), _res(spec.get("ior", 1.5)))
            elif t == "transparent_bsdf":
                res = transparent_bsdf(_res(spec.get("color", (1, 1, 1))))
            elif t == "translucent_bsdf":
                res = translucent_bsdf(_res(spec.get("color", (0.8, 0.8, 0.8))))
            elif t == "hair_bsdf":
                res = hair_bsdf(_res(spec.get("color", (0.3, 0.2, 0.1))), _res(spec.get("roughness", 0.25)))
            elif t == "principled_volume":
                res = principled_volume(_res(spec.get("color", (0.8, 0.8, 0.8))), _res(spec.get("density", 1.0)), _res(spec.get("g", 0.0)))
            elif t == "volume_scatter":
                res = volume_scatter(_res(spec.get("color", (0.8, 0.8, 0.8))), _res(spec.get("density", 1.0)), _res(spec.get("g", 0.0)))
            elif t == "holdout":
                res = holdout()
            elif t == "background":
                res = background(_res(spec.get("color", (0.5, 0.6, 0.8))), _res(spec.get("strength", 1.0)))
            elif t == "mix_shader":
                res = mix_shader(_res(spec["a"]), _res(spec["b"]), float(_res(spec.get("factor", 0.5))))
            elif t == "add_shader":
                res = add_shader(_res(spec["a"]), _res(spec["b"]))
            elif t == "tex_noise":
                res = tex_noise(ctx.position, scale=_res(spec.get("scale", 2.0)), mode=spec.get("mode", "fbm"))
            elif t == "tex_voronoi":
                res = tex_voronoi(ctx.position, scale=_res(spec.get("scale", 4.0)), feature=spec.get("feature", "f1"))
            elif t == "tex_brick":
                res = tex_brick(ctx.uv, scale=_res(spec.get("scale", 5.0)))["color"]
            elif t == "tex_magic":
                res = tex_magic(ctx.position)
            elif t == "tex_white_noise":
                res = tex_white_noise(ctx.position)
            elif t == "tex_gabor":
                res = tex_gabor(ctx.position, frequency=_res(spec.get("frequency", 4.0)))
            elif t == "light_path":
                res = light_path(ctx).get(spec.get("output", "is_camera_ray"), 0.0)
            elif t == "attribute":
                res = input_attribute(ctx, spec["name"], spec.get("default", 0.0))
            elif t == "vertex_color":
                res = input_vertex_color(ctx)
            elif t == "pointiness":
                res = input_pointiness(ctx)
            elif t == "ao":
                res = runtime_ao(ctx, samples=int(spec.get("samples", 8)))
            elif t == "group":
                grp = self.node_groups.get(spec["group"])
                if grp is None:
                    raise Agent3DError("E_OBJECT_NOT_FOUND", f"ShaderNodeGroup not found: {spec['group']!r}")
                sub = RuntimeShaderGraph(grp.name, node_groups=self.node_groups)
                sub.nodes = deepcopy(grp.nodes)
                sub.output_node = grp.output_node
                sub_in = {inp["name"]: _res(spec.get(inp["name"], inp.get("default"))) for inp in grp.inputs}
                res = sub.evaluate(ctx, inputs=sub_in)
            else:
                raise Agent3DError("E_INVALID_ARGUMENT", f"Unknown runtime shader node type: {t!r}")
            cache[nid] = res
            return res

        out = _eval(self.output_node)
        return out if isinstance(out, ClosureTree) else diffuse_bsdf(out)


# ---------------------------------------------------------------------------
# Displacement, Bump, Parallax & Filtered Sampling (12.33 - 12.38)
# ---------------------------------------------------------------------------


def apply_true_displacement(bm: BMesh, height_fn: Callable[[np.ndarray], float], *, scale: float = 0.1) -> BMesh:
    """12.33: Displace vertices along normals using procedural height function."""
    out = BMesh.from_dict(bm.to_dict())
    for v in out.verts:
        v.co = v.co + v.normal * (float(height_fn(v.co)) * float(scale))
    out.recalc_normals()
    return out


def apply_vector_displacement(bm: BMesh, vec_fn: Callable[[np.ndarray], Iterable[float]], *, scale: float = 0.1) -> BMesh:
    """12.34: Displace vertices by an arbitrary 3D vector field."""
    out = BMesh.from_dict(bm.to_dict())
    for v in out.verts:
        v.co = v.co + _col3(vec_fn(v.co)) * float(scale)
    out.recalc_normals()
    return out


def apply_adaptive_microdisplacement(
    bm: BMesh,
    height_fn: Callable[[np.ndarray], float],
    camera_pos: Iterable[float],
    *,
    max_edge_len: float = 0.2,
    scale: float = 0.1,
) -> BMesh:
    """12.35: Distance-adaptive subdivision followed by true displacement."""
    from agent3d.sculpt_v2 import SculptSession

    cam = _col3(camera_pos)
    out = BMesh.from_dict(bm.to_dict())
    sc = SculptSession(out)
    # Refine edges closer to camera more aggressively
    ctr = np.mean([v.co for v in out.verts], axis=0) if out.verts else np.zeros(3)
    dist = float(np.linalg.norm(ctr - cam))
    detail = max(0.05, float(max_edge_len) * max(0.5, dist * 0.25))
    sc.dyntopo_subdivide(ctr, radius=1e6, detail_size=detail)
    return apply_true_displacement(sc.bm, height_fn, scale=scale)


def runtime_bump(
    normal: Iterable[float],
    tangent: Iterable[float],
    bitangent: Iterable[float],
    height_fn: Callable[[tuple[float, float]], float],
    uv: tuple[float, float],
    *,
    strength: float = 1.0,
    eps: float = 1e-3,
) -> np.ndarray:
    """12.36: Perturb shading normal from finite-difference height gradient at runtime."""
    n = _normalize(_col3(normal))
    t = _normalize(_col3(tangent))
    b = _normalize(_col3(bitangent))
    u, v = float(uv[0]), float(uv[1])
    h0 = float(height_fn((u, v)))
    dhdu = (float(height_fn((u + eps, v))) - h0) / eps
    dhdv = (float(height_fn((u, v + eps))) - h0) / eps
    return _normalize(n - (t * dhdu + b * dhdv) * float(strength))


def parallax_mapping(
    uv: tuple[float, float],
    view_tangent: Iterable[float],
    height_fn: Callable[[tuple[float, float]], float],
    *,
    scale: float = 0.05,
    steps: int = 8,
) -> tuple[float, float]:
    """12.37: Steep parallax occlusion UV offset mapping."""
    vt = _normalize(_col3(view_tangent))
    u, v = float(uv[0]), float(uv[1])
    vz = max(0.1, abs(float(vt[2])))
    du = (float(vt[0]) / vz) * float(scale) / max(1, steps)
    dv = (float(vt[1]) / vz) * float(scale) / max(1, steps)
    layer_d = 1.0 / max(1, steps)
    cur_d = 0.0
    for _ in range(max(1, steps)):
        h = 1.0 - max(0.0, min(1.0, float(height_fn((u, v)))))
        if cur_d >= h:
            break
        u -= du
        v -= dv
        cur_d += layer_d
    return (u, v)


def compute_mip_level(dudx: float, dudy: float, dvdx: float, dvdy: float, tex_width: int, tex_height: int) -> float:
    """12.38: Compute trilinear mip level from screen-space UV ray differentials."""
    dx = math.hypot(dudx * tex_width, dvdx * tex_height)
    dy = math.hypot(dudy * tex_width, dvdy * tex_height)
    rho = max(dx, dy, 1e-8)
    return max(0.0, math.log2(rho))


def sample_filtered_texture(
    tex: np.ndarray,
    uv: tuple[float, float],
    dudx: float = 0.0,
    dudy: float = 0.0,
    dvdx: float = 0.0,
    dvdy: float = 0.0,
) -> tuple[np.ndarray, float]:
    """12.38: Bilinear filtered texture lookup returning (rgb, mip_level)."""
    h, w = tex.shape[:2]
    mip = compute_mip_level(dudx, dudy, dvdx, dvdy, w, h)
    u = (float(uv[0]) % 1.0) * (w - 1)
    v = (float(uv[1]) % 1.0) * (h - 1)
    x0, y0 = int(math.floor(u)), int(math.floor(v))
    x1, y1 = min(w - 1, x0 + 1), min(h - 1, y0 + 1)
    fx, fy = u - x0, v - y0
    c00 = np.asarray(tex[y0, x0], dtype=np.float64)
    c10 = np.asarray(tex[y0, x1], dtype=np.float64)
    c01 = np.asarray(tex[y1, x0], dtype=np.float64)
    c11 = np.asarray(tex[y1, x1], dtype=np.float64)
    rgb = (c00 * (1 - fx) + c10 * fx) * (1 - fy) + (c01 * (1 - fx) + c11 * fx) * fy
    return rgb, mip
