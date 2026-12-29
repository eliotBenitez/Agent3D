"""Vectorised evaluation of material graphs into portable glTF texture sets."""

import io

import numpy as np
import trimesh as tm
from PIL import Image
from scipy import ndimage

from .modeling import SHADERS


def noise(p, seed):
    # Smooth value noise on a periodic lattice.
    grid = np.random.default_rng(seed).random((64,) * 3, dtype=np.float32)
    return ndimage.map_coordinates(grid, p.T, order=3, mode="grid-wrap")[:, None]


def evaluate(m, uv, g, positions, normals, curvature, images, facing_override=None):
    nodes = g["nodes"]
    if not isinstance(nodes, dict) or not 1 <= len(nodes) <= 128:
        raise ValueError("Invalid shader graph")
    cache = {}
    active = set()
    generated = (positions - m.bounds[0]) / np.maximum(m.extents, 1e-8)

    def value(x):
        if isinstance(x, str):
            if x.startswith("#"):
                rgb = np.array(list(bytes.fromhex(x[1:])), float) / 255
                return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
            return node(x.removeprefix("@"))
        return np.asarray(x, float)

    def node(k):
        if k in cache:
            return cache[k]
        if k in active or k not in nodes:
            raise ValueError(f"Cyclic or missing shader node {k}")
        active.add(k)
        spec = nodes[k]
        kind = spec["type"]

        def get(key, default):
            return value(spec.get(key, default))

        if kind not in SHADERS:
            raise ValueError(f"Unknown shader {kind}")
        if kind == "principled":
            result = {
                key: get(key, d)
                for key, d in {
                    "color": [0.5] * 3,
                    "metallic": 0,
                    "roughness": 0.4,
                    "clearcoat": 0,
                    "coat_roughness": 0.12,
                    "anisotropy": 0,
                    "sheen": 0,
                    "subsurface": 0,
                    "subsurface_radius": 0.01,
                    "iridescence": 0,
                    "thickness": 400,
                    "transmission": 0,
                    "ior": 1.5,
                    "dispersion": 0,
                    "emission": [0] * 3,
                    "bump": 0,
                    "displacement": 0,
                }.items()
            }
            if "volume" in spec:
                result.update(value(spec["volume"]))
        elif kind == "volume_absorption":
            result = {"attenuation": get("color", [1] * 3), "distance": get("distance", 1)}
        elif kind in ("value", "color"):
            result = value(spec["value"])
        elif kind == "position":
            result = positions
        elif kind == "normal":
            result = normals
        elif kind == "uv":
            result = np.column_stack([uv, np.zeros(len(uv))])
        elif kind == "generated":
            result = generated
        elif kind == "object_info":
            result = m.extents
        elif kind == "curvature":
            result = curvature
        elif kind == "ao":
            rng = np.random.default_rng(42)
            samples = int(spec.get("samples", 8))
            if not 1 <= samples <= 64:
                raise ValueError("Invalid AO samples")
            hits = np.zeros(len(positions))
            for _ in range(samples):
                d = tm.unitize(normals + tm.unitize(rng.normal(size=positions.shape)))
                q, idx, _ = m.ray.intersects_location(
                    positions + normals * 1e-5, d, multiple_hits=False
                )
                hits[idx] += np.linalg.norm(q - positions[idx], axis=1) < spec.get("distance", 1)
            result = 1 - hits[:, None] / samples
        elif kind in ("mix", "mix_shader"):
            a, b = value(spec["a"]), value(spec["b"])
            t = np.clip(get("factor", 0.5), 0, 1)
            if kind == "mix_shader":
                if a.keys() != b.keys():
                    raise ValueError("Shader inputs require matching layers")
                result = {
                    key: a[key] if np.array_equal(a[key], b[key]) else (1 - t) * a[key] + t * b[key]
                    for key in a
                }
            else:
                result = (1 - t) * a + t * b
        elif kind == "math":
            a, b = value(spec["a"]), get("b", 0)
            result = {
                "add": np.add,
                "subtract": np.subtract,
                "multiply": np.multiply,
                "divide": np.divide,
                "power": np.power,
                "min": np.minimum,
                "max": np.maximum,
                "mod": np.mod,
                "sin": lambda x, y: np.sin(x),
                "cos": lambda x, y: np.cos(x),
                "abs": lambda x, y: abs(x),
            }[spec["operation"]](a, b)
        elif kind in ("bump", "displacement"):
            result = (value(spec["height"]) - get("midlevel", 0.5)) * get("strength", 0.01)
        elif kind in ("color_ramp", "curve"):
            t = value(spec["factor"])
            stops = spec["stops"]
            xs = np.array([p[0] for p in stops])
            if len(xs) < 2 or np.any(np.diff(xs) <= 0):
                raise ValueError("Invalid ramp stops")
            colors = np.array([np.atleast_1d(value(p[1])) for p in stops])
            result = np.stack([np.interp(t.reshape(-1), xs, c) for c in colors.T], axis=1)
        elif kind in ("fresnel", "layer_weight"):
            view = np.array(spec.get("view", [0, 0, 1]), float)
            facing = abs(normals @ (view / np.linalg.norm(view)))[:, None]
            if facing_override is not None and "view" not in spec:
                facing = facing_override
            f = ((get("ior", 1.5) - 1) / (get("ior", 1.5) + 1)) ** 2
            result = f + (1 - f) * (1 - facing) ** 5 if kind == "fresnel" else 1 - facing
        else:
            p = get("vector", generated) * get("scale", 1) + get("offset", [0, 0, 0])
            if kind == "mapping":
                result = (
                    p
                    @ tm.transformations.euler_matrix(*np.radians(spec.get("rotation", [0] * 3)))[
                        :3, :3
                    ].T
                )
            elif kind == "gradient":
                result = p[:, spec.get("axis", 0), None]
            elif kind == "checker":
                result = np.floor(p).sum(1, keepdims=True) % 2
            elif kind == "wave":
                result = 0.5 + 0.5 * np.sin(2 * np.pi * p[:, spec.get("axis", 0), None])
            elif kind == "noise":
                n = spec.get("detail", 4)
                if type(n) != int or not 1 <= n <= 10:
                    raise ValueError("Invalid noise detail")
                result = sum(
                    noise(p * 2**i, spec.get("seed", 0) + i) * 0.5**i for i in range(n)
                ) / (2 - 2 ** (1 - n))
            elif kind == "voronoi":
                rng = np.random.default_rng(spec.get("seed", 0))
                grid = rng.random((32, 32, 32, 3))
                result = np.full((len(p), 1), np.inf)
                for off in np.ndindex(3, 3, 3):
                    cell = np.floor(p).astype(int) + off - 1
                    result = np.minimum(
                        result,
                        np.linalg.norm(cell + grid[tuple(cell.T % 32)] - p, axis=1, keepdims=True),
                    )
            elif kind in ("image", "triplanar"):
                img = (
                    np.asarray(
                        Image.open(io.BytesIO(images[spec["index"]]["bytes"])).convert("RGB")
                    )
                    / 255
                )
                if spec.get("srgb", True):
                    img = np.where(img < 0.04045, img / 12.92, ((img + 0.055) / 1.055) ** 2.4)

                def sample(coords):
                    return np.stack(
                        [
                            ndimage.map_coordinates(
                                c, (coords[:, ::-1] * img.shape[:2]).T, order=1, mode="grid-wrap"
                            )
                            for c in img.transpose(2, 0, 1)
                        ],
                        1,
                    )

                if kind == "image":
                    result = sample(p[:, :2] if "vector" in spec else uv * get("scale", 1))
                else:
                    weights = normals**4
                    result = sum(
                        sample(np.delete(p, i, 1)) * weights[:, i, None] for i in range(3)
                    ) / weights.sum(1, keepdims=True)
        active.remove(k)
        cache[k] = result
        return result

    output = node(g["output"])
    for k in nodes:
        node(k)
    return output


def field(m, uv, g, images=()):
    if not uv.size:
        uv = np.zeros((len(m.vertices), 2))
    arr = evaluate(
        m, uv, g, m.vertices, m.vertex_normals, np.asarray(m.vertex_defects)[:, None], images
    )
    if isinstance(arr, dict):
        arr = arr["displacement"]
    return np.broadcast_to(arr, (len(m.vertices), 1))


def raster(uv, faces, size):
    from skimage.draw import polygon

    indices = np.full((size, size), -1, int)
    px = uv * size - 0.5
    for i, tri in enumerate(px[faces]):
        indices[polygon(tri[:, 1], tri[:, 0], indices.shape)] = i
    y, x = np.where(indices >= 0)
    if not len(x):
        raise ValueError("Empty UV atlas")
    ids = faces[indices[y, x]]
    xy = np.column_stack((x, y))

    def xyz(a):
        return np.pad(a, ((0, 0), (0, 1)))

    bary = tm.triangles.points_to_barycentric(xyz(px)[ids], xyz(xy))
    return (
        ids,
        bary,
        ndimage.distance_transform_edt(indices < 0, return_distances=False, return_indices=True),
        y,
        x,
    )


def bake(mo, g):
    import xatlas

    m = tm.Trimesh(mo.verts, mo.faces, process=False)
    images = (mo.pbr_bundle or {}).get("images", [])
    source_uv = np.asarray(mo.uvs) if mo.uvs else np.zeros((len(m.vertices), 2))
    spec = g["nodes"][g["output"]]
    if spec["type"] not in ("principled", "mix_shader"):
        raise ValueError("Expected shader output")
    if any("displacement" in n for n in g["nodes"].values()):
        m.vertices = m.vertices + m.vertex_normals * field(m, source_uv, g, images)
        mo.normals = None
    normals = np.asarray(mo.normals if getattr(mo, "normals", None) else m.vertex_normals)
    size = g.get("resolution", 256)
    if type(size) != int or not 16 <= size <= 1024:
        raise ValueError("Expected resolution 16..1024")
    # Constant shaders need neither chart seams nor a texture allocation.
    constant = all(
        node["type"]
        in ("principled", "value", "color", "volume_absorption", "mix_shader", "mix", "math")
        for node in g["nodes"].values()
    )
    if constant:
        mapping, faces, uv = np.arange(len(m.vertices)), m.faces, np.asarray(mo.uvs)
        x = y = np.zeros(1, int)
        arguments = (m, source_uv[:1], g, m.vertices[:1], normals[:1], np.zeros((1, 1)), images)
    else:
        if g.get("use_uv") and mo.uvs:
            mapping, faces, uv = np.arange(len(m.vertices)), m.faces, source_uv
        else:
            mapping, faces, uv = xatlas.parametrize(
                np.asarray(m.vertices, np.float32), np.asarray(m.faces, np.uint32)
            )
        ids, bary, nearest, y, x = raster(uv, faces, size)

        def interp(values):
            return np.einsum("ij,ijk->ik", bary, values[mapping[ids]])

        arguments = (
            m,
            interp(source_uv) if mo.uvs else np.column_stack((x + 0.5, y + 0.5)) / size,
            g,
            interp(m.vertices),
            tm.unitize(interp(normals)),
            interp(np.asarray(m.vertex_defects)[:, None]),
            images,
        )
    views = {
        n["type"]
        for n in g["nodes"].values()
        if n["type"] in ("fresnel", "layer_weight") and "view" not in n
    }
    if len(views) > 1:
        raise ValueError("Use one dynamic angular basis per graph or specify a fixed view")
    values = evaluate(*arguments, facing_override=1 if views else None)
    grazing = evaluate(*arguments, facing_override=0) if views else None
    for layer in [values] + ([grazing] if views else []):
        for key in ("ior", "thickness", "distance"):
            if key in layer:
                lo, hi = {"ior": (1, 3), "thickness": (0, 10000), "distance": (1e-9, 1e9)}[key]
                if not np.all((layer[key] >= lo) & (layer[key] <= hi)):
                    raise ValueError(f"Invalid {key}")
        for key in (
            "metallic",
            "roughness",
            "transmission",
            "clearcoat",
            "coat_roughness",
            "sheen",
            "anisotropy",
            "iridescence",
            "subsurface",
            "subsurface_radius",
            "dispersion",
        ):
            layer[key] = np.clip(layer[key], 0, 1)
    if not all(np.isfinite(v).all() for v in values.values()):
        raise ValueError("Nonfinite shader output")
    mo.verts, mo.faces, mo.uvs, mo.normals = (
        m.vertices[mapping].tolist(),
        faces.tolist(),
        uv.tolist(),
        normals[mapping].tolist(),
    )
    bundle = mo.pbr_bundle = {"images": [], "textures": []}

    def channel(key, n=1):
        return np.broadcast_to(values[key], (len(x), n))

    def pixels(arr):
        a = np.zeros((size, size, arr.shape[1]))
        a[y, x] = arr
        return a[tuple(nearest)]

    def texture(arr):
        stream = io.BytesIO()
        Image.fromarray(np.rint(np.clip(arr, 0, 1) * 255).astype("uint8")).save(stream, "PNG")
        i = len(bundle["images"])
        bundle["images"].append({"bytes": stream.getvalue(), "mimeType": "image/png"})
        bundle["textures"].append({"source": i})
        return {"index": i}

    rgb = np.clip(channel("color", 3), 0, 1)
    srgb = np.where(rgb <= 0.0031308, 12.92 * rgb, 1.055 * rgb ** (1 / 2.4) - 0.055)
    orm = np.column_stack((np.ones(len(x)), channel("roughness"), channel("metallic")))
    mat = mo.mat = {
        "name": mo.mat["name"],
        "pbrMetallicRoughness": {}
        if constant
        else {
            "baseColorTexture": texture(pixels(srgb)),
            "metallicRoughnessTexture": texture(pixels(orm)),
            "metallicFactor": 1,
            "roughnessFactor": 1,
        },
    }
    if constant:
        mat["pbrMetallicRoughness"] = {
            "baseColorFactor": [*rgb[0].tolist(), 1],
            "metallicFactor": float(orm[0, 2]),
            "roughnessFactor": float(orm[0, 1]),
        }
    if not constant and np.any(values["bump"]):
        dy, dx = np.gradient(pixels(channel("bump"))[:, :, 0] * size)
        normal = np.stack((-dx, -dy, np.ones_like(dx)), 2)
        mat["normalTexture"] = texture(
            0.5 + 0.5 * normal / np.linalg.norm(normal, axis=2, keepdims=True)
        )

    def scalar(key):
        if (
            key
            in (
                "anisotropy",
                "clearcoat",
                "coat_roughness",
                "sheen",
                "iridescence",
                "transmission",
                "subsurface",
            )
            and np.ptp(values[key]) > 1.0e-6
        ):
            return 1.0
        return uniform(key)

    def uniform(key):
        a = values[key]
        if np.ptp(a) > 1e-6:
            raise ValueError(f"{key} requires a uniform value")
        return float(a.flat[0])

    ext = mat["extensions"] = {}
    for key, extension, attr in [
        ("ior", "ior", "ior"),
        ("transmission", "transmission", "transmissionFactor"),
        ("dispersion", "dispersion", "dispersion"),
        ("anisotropy", "anisotropy", "anisotropyStrength"),
    ]:
        if scalar(key):
            ext["KHR_materials_" + extension] = {attr: scalar(key)}
    if scalar("clearcoat"):
        ext["KHR_materials_clearcoat"] = {
            "clearcoatFactor": scalar("clearcoat"),
            "clearcoatRoughnessFactor": scalar("coat_roughness"),
        }
    if scalar("sheen"):
        ext["KHR_materials_sheen"] = {
            "sheenColorFactor": [scalar("sheen")] * 3,
            "sheenRoughnessFactor": 0.5,
        }
    if scalar("iridescence"):
        ext["KHR_materials_iridescence"] = {
            "iridescenceFactor": scalar("iridescence"),
            "iridescenceThicknessMaximum": scalar("thickness"),
        }
    if "attenuation" in values:
        ext["KHR_materials_volume"] = {
            "thicknessFactor": 1,
            "attenuationColor": values["attenuation"].reshape(3).tolist(),
            "attenuationDistance": scalar("distance"),
        }
    mat["extras"] = {
        "subsurface": scalar("subsurface"),
        "subsurfaceRadius": scalar("subsurface_radius"),
    }

    def layer_map(key, extension, slot, rgb):
        if np.ptp(values[key]) > 1.0e-6:
            data = np.zeros((len(x), 3))
            data[:, rgb] = channel(key)[:, 0]
            ext.setdefault(extension, {})[slot] = texture(pixels(data))

    layer_map("clearcoat", "KHR_materials_clearcoat", "clearcoatTexture", 0)
    layer_map("coat_roughness", "KHR_materials_clearcoat", "clearcoatRoughnessTexture", 1)
    layer_map("transmission", "KHR_materials_transmission", "transmissionTexture", 0)
    layer_map("iridescence", "KHR_materials_iridescence", "iridescenceTexture", 0)
    layer_map("subsurface", "AGENT3D_layers", "subsurfaceTexture", 0)
    if np.ptp(values["anisotropy"]) > 1.0e-6:
        ext["KHR_materials_anisotropy"]["anisotropyTexture"] = texture(
            pixels(np.column_stack((np.ones(len(x)), np.full(len(x), 0.5), channel("anisotropy"))))
        )
    if np.ptp(values["sheen"]) > 1.0e-6:
        gray = np.clip(channel("sheen", 3), 0, 1)
        ext["KHR_materials_sheen"]["sheenColorTexture"] = texture(
            pixels(np.where(gray <= 0.0031308, 12.92 * gray, 1.055 * gray ** (1 / 2.4) - 0.055))
        )
    if views:
        # Store a second endpoint for the view-dependent BRDF evaluated at each path hit.
        def end(key, n=1):
            return np.broadcast_to(grazing[key], (len(x), n))

        angular = ext.setdefault("AGENT3D_layers", {})
        angular["exponent"] = 5 if "fresnel" in views else 1
        color = np.clip(end("color", 3), 0, 1)
        angular["grazingTexture"] = texture(
            pixels(np.where(color <= 0.0031308, 12.92 * color, 1.055 * color ** (1 / 2.4) - 0.055))
        )
        for slot, keys in (
            ("surfaceTexture", ("metallic", "roughness", "transmission")),
            ("coatTexture", ("clearcoat", "coat_roughness", "anisotropy")),
            ("fiberTexture", ("sheen", "subsurface", "iridescence")),
        ):
            angular[slot] = texture(pixels(np.column_stack([end(k) for k in keys])))
    emission = values["emission"].reshape(-1, 3)
    if np.any(np.ptp(emission, axis=0) > 1e-6):
        raise ValueError("Expected uniform emission")
    strength = max(1, float(emission.max()))
    mat["emissiveFactor"] = (emission[0] / strength).tolist()
    if strength > 1:
        ext["KHR_materials_emissive_strength"] = {"emissiveStrength": strength}
