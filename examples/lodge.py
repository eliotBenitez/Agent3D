"""Generate a lakeside cabin with embedded Poly Haven PBR materials (metres, Z up)."""

import argparse
import hashlib
import io
import json
import random
import tempfile
from functools import lru_cache
from math import atan2, cos, exp, hypot, pi, sin, tau
from pathlib import Path
from urllib.request import urlopen

from PIL import Image

from agent3d.assembly import execute_scene
from agent3d.glb_tools import extract_mesh_zup, write_scene_glb
from agent3d.hybrid import store_mesh_asset
from agent3d.mesh_io import build_mat_dict
from agent3d.mesh_stage import _MeshObj

CAMERA = {"at": [10, -19, 2.1], "look": [0, 0, 3.54], "fov": 33.83, "aperture": 0.0105, "focus": 20.7}
# Texture, linear tint, roughness multiplier and normal strength.
SURFACES = {
    "cedar": ("rough_wood", (1, 0.69, 0.43), 0.78, 0.65),
    "deck": ("weathered_brown_planks", (0.85, 0.85, 0.85), 0.48, 0.65),
    "lining": ("stained_pine", (1, 1, 1), 0.85, 0.56),
    "siding": ("black_painted_planks", (0.74, 0.78, 0.85), 0.74, 0.5),
    "bank": ("forest_ground_04", (0.55, 0.65, 0.51), 0.7, 1.2),
    "stone": ("mossy_rock", (0.4, 0.45, 0.43), 0.58, 1.2),
    "boulders": ("rock_moss_set_01", (0.84, 0.9, 0.89), 0.56, 0.95),
    "bark": ("pine_bark", (0.55, 0.58, 0.63), 0.87, 0.85),
    "ferns": ("fern_02", (0.48, 0.63, 0.4), 1, 0.8),
    "needles": ("fir_tree_01", (0.52, 0.73, 0.61), 1, 0.85),
}
FINISHES = {
    "zinc": ("#343b3c", 0.62, 0.39),
    "steel": ("#181c1d", 0.53, 0.32),
    "brass": ("#ba7543", 0.65, 0.36),
    "wool": ("#b6ab93", 0, 0.94),
    "leather": ("#663323", 0, 0.56),
    "glass": ("#f4fcff", 0, 0.044),
    "lake": ("#172c2a", 0.32, 0.08),
    "grass": ("#6f802f", 0, 0.74),
    "rushes": ("#a28a51", 0, 0.87),
    "lamp": ("#ffd19a", 0, 0.42),
    "pages": ("#d7c6a9", 0, 0.82),
}


def fetch_sources(folder):
    """Populate an optional build cache. Opening the demo never uses the network."""
    folder.mkdir(parents=True, exist_ok=True)
    files = json.loads(Path(__file__).with_name("lodge_sources.json").read_text())
    for name, (path, digest) in files.items():
        dest = folder / name
        if dest.exists():
            if hashlib.sha256(dest.read_bytes()).hexdigest() != digest:
                raise ValueError(f"{dest} differs from the original. Choose an empty cache.")
            continue
        with urlopen("https://dl.polyhaven.org/file/ph-assets/" + path, timeout=60) as response:
            data = response.read(16_000_001)
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Unexpected download for {name}")
        dest.write_bytes(data)


def encode(path, size, alpha=None):
    """Pack a glTF base colour/opacity, tangent normal or ORM texture."""
    buf = io.BytesIO()
    with Image.open(path) as src:
        bitmap = src.convert("RGB")
    if alpha:
        with Image.open(alpha) as mask:
            bitmap.putalpha(mask.convert("L"))
    bitmap.thumbnail((size, size), Image.Resampling.LANCZOS)
    if alpha:
        bitmap.save(buf, "PNG")
    else:
        bitmap.save(buf, "JPEG", quality=92, subsampling=0)
    return {"bytes": buf.getvalue(), "mimeType": "image/png" if alpha else "image/jpeg"}


def material(name, folder):
    if name in FINISHES:
        color, metal, rough = FINISHES[name]
        cfg = {"roughness": rough}
        if name == "glass":
            cfg.update(transmission=1, ior=1.48)
        if name == "lamp":
            cfg.update(emissive="#ffb05b", emission=8)
        item = {"color": color, "metallic": metal, "material": cfg}
        return build_mat_dict(name, item), None, item
    asset, tint, rough, strength = SURFACES[name]
    mask = None
    if name in ("ferns", "needles"):
        stem, k = ("fern_02", "1k") if name == "ferns" else ("fir_tree_01_twig", "2k")
        mask = folder / f"{stem}_alpha_{k}.png"
        diffuse = folder / f"{stem}_diff_{k}.jpg"
        normal = folder / f"{stem}_nor_gl_{k}.jpg"
    else:
        diffuse = folder / f"{asset}_Diffuse.jpg"
        normal = folder / f"{asset}_nor_gl.jpg"
    size = 1024 if name in ("lining", "bank", "bark") else 2048
    images = [encode(diffuse, size, mask), encode(normal, size)]
    pbr = {
        "baseColorFactor": [*tint, 1],
        "metallicFactor": 0,
        "roughnessFactor": rough,
        "baseColorTexture": {"index": 0},
    }
    mat = {
        "name": "m_" + name,
        "pbrMetallicRoughness": pbr,
        "normalTexture": {"index": 1, "scale": strength},
    }
    if mask:
        mat.update(doubleSided=True, alphaMode="MASK", alphaCutoff=0.39)
    else:
        images.append(encode(folder / f"{asset}_arm.jpg", 1024))
        pbr["metallicRoughnessTexture"] = {"index": 2}
        mat["occlusionTexture"] = {"index": 2, "strength": 0.85}
    return mat, {"images": images, "textures": [{"source": i} for i in range(len(images))]}, {}


def add(p, v, t=1):
    return tuple(x + t * y for x, y in zip(p, v))


def scaled(v, t):
    return tuple(x * t for x in v)


def cross(a, b):
    x, y, z = a
    u, v, w = b
    return (y * w - z * v, z * u - x * w, x * v - y * u)


class Mesh:
    def __init__(self):
        self.vertices = []
        self.uv = []
        self.faces = []

    def poly(self, vertices, uv):
        n = len(self.vertices)
        self.vertices.extend(vertices)
        self.uv.extend(uv)
        self.faces.extend((n, n + i, n + i + 1) for i in range(1, len(vertices) - 1))

    def grid(self, cols, rows, point):
        n = len(self.vertices)
        for j in range(rows + 1):
            for i in range(cols + 1):
                p, t = point(i / cols, j / rows)
                self.vertices.append(p)
                self.uv.append(t)
                if i and j:
                    v = n + j * (cols + 1) + i
                    self.faces.extend([(v - cols - 2, v - cols - 1, v), (v - cols - 2, v, v - 1)])


@lru_cache
def scans(folder, asset):
    gltf = json.loads((folder / f"{asset}_1k.gltf").read_bytes())
    raw = (folder / f"{asset}.bin").read_bytes()
    return [extract_mesh_zup(gltf, raw, i) for i in range(len(gltf["nodes"]))]


def shore(x):
    return -2.35 + 0.63 * sin(x * 0.72) + 0.26 * sin(x * 1.71) - 0.18 * abs(x)


def ground(x, y):
    d = y - shore(x)
    slope = 0.14 * sin(1.7 * x + 0.6 * y) + 0.115 * sin(1.7 * y - 0.7 * x) + 0.07 * sin(3.2 * x - 2 * y)
    return min(d * 0.52, 0.61) + slope + max(d, 0) * (0.035 + 0.021 * abs(x)) * (1 - exp(-0.015 * x * x))


class Lodge:
    def __init__(self, folder):
        self.folder = folder
        self.rng = random.Random(3561)
        self.m = {k: Mesh() for k in (*SURFACES, *FINISHES)}

    def panel(self, name, p, u, v):
        # Align the grain along the long axis of each board. Offsets vary per piece.
        a, b = hypot(*u), hypot(*v)
        s, t = self.rng.random(), self.rng.random()
        tile = {"lining": 2.4, "siding": 1.8, "deck": 2.1, "cedar": 2.8}.get(name, 1.5)
        uv = []
        for i, j in [(0, 0), (1, 0), (1, 1), (0, 1)]:
            x, y = a * i / tile, b * j / tile
            if (a > b) == (name in ("cedar", "siding")):
                x, y = -y, x
            uv.append((s + x, t + y))
        self.m[name].poly([p, add(p, u), add(add(p, u), v), add(p, v)], uv)

    def box(self, name, p, size, tilt=0, turn=0):
        c, s = cos(turn), sin(turn)
        x, y, z = size
        axes = [
            scaled((c * cos(tilt), s * cos(tilt), -sin(tilt)), x),
            (-s * y, c * y, 0),
            scaled((c * sin(tilt), s * sin(tilt), cos(tilt)), z),
        ]
        for i, w in enumerate(axes):
            u, v = axes[i - 2], axes[i - 1]
            corner = add(add(p, u, -0.5), v, -0.5)
            self.panel(name, add(corner, w, 0.5), u, v)
            self.panel(name, add(corner, w, -0.5), v, u)

    def pole(self, name, start, end, r, r2=None, n=12):
        axis = add(end, start, -1)
        length = hypot(*axis)
        z = scaled(axis, 1 / length)
        x = cross(z, (1, 0, 0) if abs(z[0]) < 0.9 else (0, 1, 0))
        x = scaled(x, 1 / hypot(*x))
        y = cross(z, x)
        t = self.rng.random()

        def point(u, v):
            rad = r + ((r2 if r2 is not None else r) - r) * v
            p = add(add(start, axis, v), x, rad * cos(u * tau))
            return add(p, y, rad * sin(u * tau)), (t + u, v * -length / 2.5)

        self.m[name].grid(n, 1, point)
        for side in (0, 1):
            cap = [point(i / n, side)[0] for i in range(n)]
            tex = [(t + r * cos(i * tau / n), t + r * sin(i * tau / n)) for i in range(n)]
            self.m[name].poly(cap if side else cap[::-1], tex if side else tex[::-1])

    def instance(self, name, index, x, y, z, size):
        src = scans(self.folder, SURFACES[name][0])[index]
        mesh = self.m[name]
        angle = self.rng.uniform(0, tau)
        c, s = cos(angle) * size, sin(angle) * size
        offset = len(mesh.vertices)
        mesh.vertices.extend(
            (x + c * u - s * v, y + s * u + c * v, z + w * size) for u, v, w in src["local_verts"]
        )
        mesh.uv.extend(src["uvs"])
        mesh.faces.extend(tuple(offset + i for i in f) for f in src["faces"])

    def cabin(self):
        b = self.box
        # The roof pitches at 51 degrees. The glazing is recessed under the eaves.
        angle = atan2(4.2, 3.4)
        b("stone", (0, 3.6, 0.6), (6.64, 7.36, 1.34))
        b("lining", (0, 3.64, 1.3), (6.85, 7.38, 0.15))
        b("siding", (0, 7.34, 2.77), (6.8, 0.2, 3.16))
        b("lining", (0, 7.21, 2.85), (6.6, 0.1, 3))
        for s in (-1, 1):
            for i in range(51):
                y = 0.035 + i * 0.145
                if 15 <= i < 28:
                    for low, high in [(1.26, 1.97), (3.86, 4.35)]:
                        b("siding", (s * 3.4, y, (low + high) / 2), (0.17, 0.138, high - low))
                else:
                    b("siding", (s * 3.4, y, 2.805), (0.17, 0.138, 3.09))
            b("glass", (s * 3.4, 3.08, 2.91), (0.018, 1.91, 1.91))
            for y in [2.14, 3.08, 4.02]:
                b("steel", (s * 3.417, y, 2.92), (0.21, 0.068, 1.96))
            for z in [1.94, 3.89]:
                b("steel", (s * 3.417, 3.08, z), (0.23, 2.02, 0.084))
            for lo, hi in [(0, 2.14), (4, 7.3)]:
                b("lining", (s * 3.27, (lo + hi) / 2, 2.83), (0.07, hi - lo, 3))
            for y in [-0.94, 0, 1.84, 4.25, 7.29]:
                b("cedar", (s * 3.31, y, 2.85), (0.205, 0.198, 3.16))
                b("steel", (s * 3.31, y, 1.43), (0.22, 0.216, 0.28))
            for y in [-0.97, 0.04, 1.93, 3.82, 5.71, 7.38]:
                b("cedar", (s * 1.815, y, 6.20), (5.85, 0.194, 0.23), s * angle)
            b("lining", (s * 1.865, 3.32, 6.3), (5.94, 8.94, 0.127), s * angle)
            b("zinc", (s * 1.944, 3.32, 6.39), (6.12, 9.04, 0.115), s * angle)
            for i in range(23):
                b("zinc", (s * 2.02, -1.2 + i * 0.41, 6.45), (6.08, 0.04, 0.108), s * angle)
            b("zinc", (s * 3.91, 3.31, 4), (0.126, 9.13, 0.263))
            b("cedar", (s * 1.88, -1.226, 6.21), (6.03, 0.15, 0.268), s * angle)
            b("steel", (s * 1.96, -1.315, 6.405), (6.19, 0.065, 0.132), s * angle)
            b("cedar", (s * 3.24, 3.29, 4.22), (0.26, 8.86, 0.237))
            self.pole("zinc", (s * 3.72, 6.9, 0.54), (s * 3.72, 6.9, 4), 0.065)
        b("cedar", (0, -1.22, 8.5), (0.212, 0.218, 0.314))
        self.pole("zinc", (0, -1.34, 8.8), (0, 7.9, 8.8), 0.112, n=20)
        self.pole("steel", (1.86, 5.74, 5.9), (1.86, 5.74, 8.37), 0.18, n=24)
        for z, r, h in [(6.6, 0.28, 0.18), (8.2, 0.22, 0.07), (8.42, 0.26, 0.074)]:
            self.pole("zinc", (1.86, 5.74, z), (1.86, 5.74, z + h), r, n=24)
        b("cedar", (0, -0.96, 4.18), (6.84, 0.184, 0.198))
        b("cedar", (0, 3.26, 8.31), (0.19, 8.75, 0.34))
        # Close the triangular pane so its two air/glass interfaces match the
        # rectangular glazing. End the base inside the horizontal mullion.
        def gable(y, base):
            return [(-3.4, y, base), (3.4, y, base), (0, y, 8.59)]

        uv = [(0, 2), (3, 2), (1.5, 0)]
        front, back = gable(-0.0105, 4.30), gable(0.0105, 4.30)
        glass = self.m["glass"]
        glass.poly(front, uv)
        glass.poly(back[::-1], uv[::-1])
        for i in range(3):
            glass.poly([front[i], front[i - 1], back[i - 1], back[i]], [(0, 0), (1, 0), (1, 1), (0, 1)])
        self.m["lining"].poly(gable(7.294, 4.25), uv)
        for i in range(-4, 5):
            x = i * 0.82
            top = 8.55 - abs(x) * 4.2 / 3.4
            b("steel", (x, -0.052, (1.31 + top) / 2), (0.075, 0.131, top - 1.31))
            if i % 2 == 0:
                b("cedar", (x, 0.087, (1.31 + top) / 2), (0.137, 0.162, top - 1.31))
            if i < 4:
                b("glass", (x + 0.41, 0, 2.8), (0.81, 0.021, 2.99))
        for z in [1.42, 3.78, 4.28]:
            b("steel", (0, -0.056, z), (6.7, 0.135, 0.087))
        for x in [-0.105, 0.105]:
            b("brass", (x, -0.16, 2.32), (0.03, 0.055, 0.56))
        for i in range(17):
            b("deck", (0, -0.083 - 0.145 * i, 1.26), (7.94, 0.14, 0.103))
        for x in [-3.8, -2, 0, 2, 3.8]:
            b("cedar", (x, -1.23, 1.115), (0.155, 2.57, 0.196))
            for y in [-2.27, -0.6]:
                b("steel", (x, y, 0.42), (0.18, 0.18, 1.36))
        b("cedar", (0, -2.455, 1.134), (8, 0.13, 0.24))
        for i in range(6):
            b("deck", (-0.75, -2.68 - 0.29 * i, 1.127 - 0.15 * i), (2.14, 0.303, 0.13))
        for x in [-1.62, 0.12]:
            b("cedar", (x, -3.38, 0.576), (2.09, 0.12, 0.19), 0.479, -pi / 2)
        for i in range(34):
            b("deck", (-0.75, -4.39 - i * 0.15, 0.265), (2.18, 0.142, 0.112))
        for x in [-1.64, 0.14]:
            b("cedar", (x, -6.84, 0.132), (0.15, 5.25, 0.18))
            for y in [-4.6, -7.12, -9.24]:
                self.pole("bark", (x, y, -0.6), (x, y, 0.54), 0.085, n=14)
                self.pole("steel", (x, y, 0.51), (x, y, 0.567), 0.092, n=14)
        self.interior()

    def interior(self):
        b = self.box
        b("lining", (0, 5.33, 4.36), (6.7, 4.3, 0.22))
        for i in range(19):
            b("steel", (-3.16 + i * 0.35, 3.16, 4.91), (0.035, 0.05, 1.02))
        b("cedar", (0, 3.16, 5.42), (6.56, 0.084, 0.085))
        for i in range(15):
            b("lining", (-2.51, 1.03 + 0.266 * i, 1.51 + 0.205 * i), (1.03, 0.283, 0.1))
        b("wool", (1.88, 1.78, 1.67), (2.24, 1.04, 0.41))
        b("wool", (1.88, 2.21, 2.04), (2.24, 0.26, 0.69))
        for i in range(3):
            b("leather" if i == 0 else "wool", (1.2 + i * 0.69, 2.01, 2.05), (0.62, 0.27, 0.54), 0.08)
        b("cedar", (1.89, 0.78, 1.775), (1.48, 0.57, 0.084))
        for x in (1.29, 2.49):
            for y in (0.63, 0.93):
                b("steel", (x, y, 1.564), (0.064, 0.064, 0.42))
        for z in (1.66, 2.13, 2.6, 3.07, 3.54, 4.01):
            b("cedar", (0.64, 6.95, z), (4.33, 0.42, 0.056))
            for i in range(45):
                h = self.rng.uniform(0.21, 0.386)
                b(
                    self.rng.choice(["leather", "lining", "pages", "wool", "steel"]),
                    (-1.39 + i * 0.091, 6.85, z + 0.026 + h / 2),
                    (0.081, 0.24, h),
                )
        for x, y, z in [
            (-0.75, 1, 4.78),
            (0.08, 1.02, 5.25),
            (0.68, 1.29, 5.98),
            (2.62, 1.54, 3.27),
            (-1.27, 4.1, 2.96),
        ]:
            self.pole("steel", (x, y, z), (x, y, 8.45 - abs(x) * 1.23), 0.012, n=6)
            self.pole("brass", (x, y, z + 0.095), (x, y, z + 0.355), 0.218, 0.08, 20)
            self.pole("lamp", (x, y, z), (x, y, z + 0.133), 0.162, 0.19, 20)
        for x in (-3.31, 3.31):
            b("steel", (x, -1.092, 2.82), (0.16, 0.16, 0.423))
            for z in (2.601, 3.034):
                b("lamp", (x, -1.092, z), (0.134, 0.13, 0.025))

    def terrace(self):
        b = self.box
        # A pair of slatted deck chairs and a low table.
        for x, y, angle in [(1.26, -1.34, 0.32), (2.93, -1.37, -0.29)]:

            def slat(dx, dy, z, size, tilt=0, material="cedar", x=x, y=y, angle=angle):
                px = x + dx * cos(angle) - dy * sin(angle)
                py = y + dx * sin(angle) + dy * cos(angle)
                b(material, (px, py, 1.31 + z), size, tilt, pi / 2 + angle)

            for s in (-1, 1):
                slat(s * 0.314, -0.21, 0.289, (0.065, 0.058, 0.58))
                slat(s * 0.314, 0.15, 0.218, (0.59, 0.055, 0.062), 0.73)
                slat(s * 0.314, 0, 0.574, (0.76, 0.116, 0.048))
                slat(s * 0.296, 0, 0.31, (0.75, 0.065, 0.063), 0.19)
            for i in range(7):
                slat(0.082 * (i - 3), 0.302, 0.679, (0.877 - 0.021 * (i - 3) ** 2, 0.074, 0.044), -1.26)
                slat(0, -0.309 + 0.079 * i, 0.35 - i * 0.014, (0.072, 0.592, 0.038), 0.19)
            slat(0, 0.41, 0.88, (0.053, 0.588, 0.059))
        self.pole("cedar", (2.09, -1.53, 1.31), (2.09, -1.53, 1.72), 0.102, 0.085)
        self.pole("cedar", (2.09, -1.53, 1.69), (2.09, -1.53, 1.75), 0.284, n=24)
        for x, y, z in [
            (2.1, -1.53, 1.75),
            (-1.32, -8.84, 0.32),
            (0.03, -4.97, 0.32),
            (-3.04, -1.42, 1.31),
        ]:
            for h in (0.026, 0.354):
                b("steel", (x, y, z + h), (0.201, 0.201, 0.052))
            for i in (-1, 1):
                for j in (-1, 1):
                    b("brass", (x + i * 0.084, y + j * 0.084, z + 0.19), (0.012, 0.012, 0.30))
            self.pole("lamp", (x, y, z + 0.052), (x, y, z + 0.298), 0.056, 0.035)
            self.pole("steel", (x, y, z + 0.373), (x, y, z + 0.434), 0.099, 0.043, 16)
            self.pole("brass", (x, y, z + 0.426), (x, y, z + 0.452), 0.041, 0.033)
            for i in range(14):
                a, b1 = pi * i / 14, pi * (i + 1) / 14
                self.pole(
                    "steel",
                    (x + 0.096 * cos(a), y, z + 0.358 + 0.169 * sin(a)),
                    (x + 0.096 * cos(b1), y, z + 0.358 + 0.169 * sin(b1)),
                    0.005,
                    n=6,
                )
            for h in (0.075, 0.313):
                b("brass", (x, y - 0.084, z + h), (0.178, 0.012, 0.008))
        for x in (-3.86, 3.86):
            for y in (-2.32, -1.16, 0):
                b("steel", (x, y, 1.76), (0.057, 0.057, 0.96))
            b("cedar", (x, -1.16, 2.25), (0.089, 2.43, 0.074))
            for i in range(6):
                self.pole("steel", (x, -2.36, 1.46 + i * 0.133), (x, 0.03, 1.46 + i * 0.133), 0.008, n=5)
        for i in range(34):
            for dx in (-0.94, -0.55, 0.55, 0.94):
                self.pole(
                    "steel",
                    (-0.75 + dx, -4.39 - i * 0.15, 0.316),
                    (-0.75 + dx, -4.39 - i * 0.15, 0.324),
                    0.008,
                    n=8,
                )
        # Stack of cut firewood in a steel cradle.
        b("steel", (-2.39, -0.63, 1.38), (1.4, 0.51, 0.08))
        for x in (-3.06, -1.72):
            b("steel", (x, -0.63, 1.81), (0.05, 0.46, 0.9))
        for i in range(6):
            for j in range(9 - i % 2):
                x = -2.95 + j * 0.14 + i % 2 * 0.058
                z = 1.472 + 0.119 * i
                endpoint = -0.91 + self.rng.uniform(-0.041, 0.033)
                self.pole("bark", (x, endpoint, z), (x, -0.41, z), 0.069, 0.072, 8)
                self.pole("cedar", (x, endpoint - 0.005, z), (x, endpoint, z), 0.062, n=8)

    def tree(self, x, y, h):
        r = self.rng.uniform
        z = ground(x, y) - 0.25
        radius = h * r(0.008, 0.014)
        self.pole("bark", (x, y, z), (x, y, z + h), radius, 0.029, 9)
        bottom = r(0.052, 0.37)
        steps = 18 if y < 10 else 11
        for layer in range(steps):
            v = layer / steps
            for j in range(6):
                a = j * tau / 6 + r(-0.42, 0.42) + layer * 2.17
                u = (cos(a), sin(a), 0)
                side = (-sin(a), cos(a), 0)
                p = (x, y, z + h * (bottom + (1 - bottom) * v + r(-0.02, 0.02)))
                length = h * (1.09 - v) ** 0.75 * r(0.083, 0.153)
                tip = add(add(p, u, length), (0, 0, 1), length * r(-0.34, 0.16))
                if y < 10:
                    self.pole("bark", p, tip, 0.027, 0.005, 4)
                for k in range(3):
                    # Three bent sprays on each radial branch, cut from the needle atlas.
                    dx, dy, w, ht = self.rng.choice(
                        [
                            (0.295, 0.397, 0.364, 0.39),
                            (0.638, 0.435, 0.317, 0.399),
                            (0.19, 0.035, 0.238, 0.273),
                            (0.65, 0.035, 0.291, 0.334),
                        ]
                    )
                    start = add(p, u, length * (0.08 + k * 0.22))
                    end = add(add(start, u, length * 0.80), side, (k - 1) * length * 0.29)
                    end = add(end, (0, 0, 1), length * r(-0.39, 0.26))
                    span = add(scaled(side, length * 0.50), (0, 0, 1), length * r(-0.43, 0.43))
                    self.m["needles"].poly(
                        [add(start, span, -1), add(end, span, -1), add(end, span), add(start, span)],
                        [(dx, dy + ht), (dx, dy), (dx + w, dy), (dx + w, dy + ht)],
                    )

    def forest(self):
        r = self.rng.uniform

        def soil(u, v):
            x, y = u * 46 - 23, v * 32 - 9
            return (x, y, ground(x, y)), (x * 0.38, -y * 0.38)

        self.m["bank"].grid(185, 140, soil)

        def lake(u, v):
            x, y = u * 49 - 24, v * 24 - 23
            z = (
                0.005 * sin(3 * x + 12 * y)
                + 0.003 * cos(6 * x - 7 * y)
                + 0.002 * sin(15 * y + sin(11 * x))
                + r(-0.002, 0.002)
            )
            return (x, y, z), (u, v)

        self.m["lake"].grid(280, 192, lake)
        trees = [(-5.4, -1.7, 15), (-7, 1, 18), (7.7, 0.58, 15.2), (8, -1.4, 19), (10.8, -3.3, 17)]
        for _ in range(360):
            x, y = r(-19, 18), r(-4.3, 21)
            if abs(x) < 5.35 and y < 9 or y < shore(x) + 0.9:
                continue
            if any(hypot(a - x, b - y) < 2.06 for a, b, h in trees):
                continue
            trees.append((x, y, r(9, 24)))
        for x, y, h in trees:
            self.tree(x, y, h)
        for i in range(22):
            x = r(-11, -2.46) if i % 2 else r(2.44, 12)
            y = shore(x) + r(-0.47, 0.72)
            self.instance("boulders", i % 6, x, y, max(0.05, ground(x, y)), r(0.21, 0.74))
        for i, (x, y, size) in enumerate(
            [
                (-4, -6, 0.43),
                (-4.74, -6.76, 0.52),
                (6.6, -10, 0.7),
                (7.7, -9.6, 0.79),
                (7.42, -10.65, 0.45),
                (-6.34, -5.1, 0.37),
            ]
        ):
            self.instance("boulders", i, x, y, -0.066, size)
        for i in range(54):
            x = r(-9, -3.68) if i % 2 else r(3.91, 12)
            y = shore(x) + r(0.52, 3.8)
            self.instance("ferns", i % 4, x, y, ground(x, y) - 0.042, r(0.76, 2.24))
        for i in range(1540):
            x = r(-12, 13)
            y = shore(x) + r(-0.15, 5.5)
            if abs(x) < 3.54 and y > -0.4 or -2 < x < 0.6 and y < 0:
                continue
            z = ground(x, y) - 0.05
            col = "rushes" if i % 5 == 1 else "grass"
            for j in range(9):
                a = r(0, tau)
                h = r(0.095, 0.46)
                p = (x + r(-0.083, 0.083), y + r(-0.083, 0.083), z)
                side = (0.014 * sin(a), -0.014 * cos(a), 0)
                mid = add(p, (0.09 * cos(a), 0.09 * sin(a), 0.69 * h))
                end = add(p, (h * 0.63 * cos(a), h * 0.63 * sin(a), h))
                self.m[col].poly([p, add(p, side), add(mid, side), mid], [(0, 0)] * 4)
                self.m[col].poly([mid, add(mid, side), end], [(0, 0)] * 3)

        # Small angular scree at the waterline breaks up the eroded bank.
        for _ in range(450):
            x = r(-11, 13)
            y = shore(x) + r(-0.46, 1.3)
            z = ground(x, y)
            radius = r(0.048, 0.243)
            if z < -0.21 or -2 < x < 0.5:
                continue

            def pebble(u, v, x=x, y=y, z=z, radius=radius):
                a = tau * u
                b = (v - 0.5) * pi
                d = radius * cos(b) * (1 + 0.12 * sin(3 * a + 5 * b) + 0.1 * cos(7 * a - 3 * b))
                return (x + d * cos(a), y + 0.72 * d * sin(a), z + 0.68 * radius * sin(b)), (
                    x + u * radius * 3,
                    y - v * radius * 2,
                )

            self.m["stone"].grid(7, 4, pebble)

    def objects(self):
        self.cabin()
        self.forest()
        self.terrace()
        for name, m in self.m.items():
            mat, bundle, item = material(name, self.folder)
            yield (
                name,
                _MeshObj("p_" + name, m.vertices, m.faces, mat, uvs=m.uv, pbr_bundle=bundle),
                item,
            )


def lodge_scene():
    lights = [
        {
            "kind": "area",
            "at": [3, -6, 13],
            "look": [0, 0, 2],
            "power": 1500,
            "size": 11,
            "color": "#deedff",
            "visible_glossy": False,
        },
    ]

    def lamp(at, power, size=0.5, color="#ffad6e"):
        lights.append(
            {
                "kind": "point",
                "at": at,
                "power": power,
                "size": size,
                "color": color,
                "visible_glossy": False,
                "visible_transmission": False,
            }
        )

    lamp([-0.46, 1.08, 4.54], 133.2)
    lamp([1.99, 1.32, 2.84], 92.5)
    lamp([-1.4, 4.94, 3.24], 162.8)
    lamp([1.3, 5.08, 5.98], 170.2)
    for at in ([2.1, -1.53, 1.95], [-1.32, -8.84, 0.51], [0.03, -4.97, 0.51], [-3.04, -1.42, 1.5]):
        lamp(at, 8.88, 0.104, "#ff994a")
    for x in (-3.31, 3.31):
        lamp([x, -1.23, 2.52], 26.64, 0.18)
        lamp([x, -1.24, 3.14], 21.46, 0.18)
    return {
        "camera": CAMERA,
        "world": {
            "environment": "misty_pines",
            "strength": 1.28,
            "mist": {
                "center": [0, 22, 10],
                "size": [84, 36, 32],
                "color": "#daecff",
                "density": 0.051,
                "anisotropy": 0.0,
            },
        },
        "lights": lights,
        "render": {
            "engine": "agent3d",
            "tonemap": "agx",
            "look": "AgX - Medium High Contrast",
            "exposure": 0.08,
            "volume_bounces": 0,
            "water_material": "m_lake",
            "bloom": 0.0,
            "spp": 48,
        },
    }


def build(root, folder):
    imports = {}
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td) / "material.glb"
        for name, mesh, settings in Lodge(folder).objects():
            write_scene_glb([mesh], tmp)
            src = store_mesh_asset(root, tmp.name, tmp.read_bytes())
            imports[name] = {"file": src["file"], "sha256": src["sha256"], **settings}
    return {
        "mode": "solid",
        "objects": {},
        "params": {},
        "imports": imports,
        "scene": lodge_scene(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("sources", type=Path)
    parser.add_argument(
        "--fetch", action="store_true", help="Download missing CC0 originals from Poly Haven"
    )
    args = parser.parse_args()
    if args.fetch:
        fetch_sources(args.sources)
    print(execute_scene(args.project, "apply", build(args.project, args.sources), expected=0)["file"])
