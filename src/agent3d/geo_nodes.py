"""Deterministic, pure-Python Geometry Nodes DAG engine for Agent3D.

Compiles typed JSON node graphs (`doc["geo_nodes"]`) into verified Z-up
triangle meshes, curves, and scattered point instances with zero Blender or
Bob dependency. Supports procedural fields (`noise`, `voronoi`, `wave`,
`gradient`, `random`, `math`) and `$param` references everywhere.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import hashlib
import math
import random
from typing import Any

from agent3d.desk import require
from agent3d.graph import check_id
from agent3d.materials import resolve_material

GEO_NODE_TYPES = (
    # Primitives -> geometry
    "box",
    "grid",
    "uv_sphere",
    "icosphere",
    "cylinder",
    "cone",
    "torus",
    "object_info",
    # Curves -> curve / geometry
    "curve_line",
    "curve_circle",
    "curve_bezier",
    "curve_to_mesh",
    # Modifiers: geometry -> geometry
    "transform",
    "subdivide",
    "set_position",
    "solidify",
    "join_geometry",
    "array",
    # Points & instancing
    "distribute_points",
    "mesh_to_points",
    "instance_on_points",
)

FIELD_TYPES = ("noise", "voronoi", "wave", "gradient", "random", "math")

MATH_OPS = ("add", "sub", "mul", "div", "min", "max", "pow", "abs", "clamp", "smoothstep")

MAX_GRAPHS = 32
MAX_NODES = 64
MAX_TRIANGLES = 500_000
MAX_POINTS = 2000

_NODE_OUTPUT_SOCKET = {
    "box": "geometry",
    "grid": "geometry",
    "uv_sphere": "geometry",
    "icosphere": "geometry",
    "cylinder": "geometry",
    "cone": "geometry",
    "torus": "geometry",
    "object_info": "geometry",
    "curve_line": "curve",
    "curve_circle": "curve",
    "curve_bezier": "curve",
    "curve_to_mesh": "geometry",
    "transform": "geometry",
    "subdivide": "geometry",
    "set_position": "geometry",
    "solidify": "geometry",
    "join_geometry": "geometry",
    "array": "geometry",
    "distribute_points": "points",
    "mesh_to_points": "points",
    "instance_on_points": "geometry",
}

_NODE_INPUT_SOCKETS = {
    "curve_to_mesh": (("curve", "curve", True), ("profile", "curve", False)),
    "transform": (("geometry", "geometry", True),),
    "subdivide": (("geometry", "geometry", True),),
    "set_position": (("geometry", "geometry", True),),
    "solidify": (("geometry", "geometry", True),),
    "array": (("geometry", "geometry", True),),
    "distribute_points": (("geometry", "geometry", True),),
    "mesh_to_points": (("geometry", "geometry", True),),
    "instance_on_points": (("points", "points", True), ("instance", "geometry", True)),
}

_GRAPH_ALLOWED_KEYS = {
    "nodes",
    "output",
    "at",
    "rotate",
    "scale",
    "color",
    "metallic",
    "material",
    "group",
    "avoid",
}


@dataclass
class GeoMesh:
    verts: list[tuple[float, float, float]]
    faces: list[tuple[int, int, int]]
    uvs: list[tuple[float, float]]


@dataclass
class GeoCurve:
    points: list[tuple[float, float, float]]
    closed: bool = False


@dataclass
class GeoPoints:
    positions: list[tuple[float, float, float]]
    normals: list[tuple[float, float, float]]
    rotations: list[tuple[float, float, float]]


# ---------------------------------------------------------------------------
# Vector & matrix math helpers (Z-up right-handed)
# ---------------------------------------------------------------------------

def _v_add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _v_sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _v_scale(a, s):
    return (a[0] * s, a[1] * s, a[2] * s)


def _v_dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _v_cross(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _v_len(a):
    return math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])


def _v_norm(a, fallback=(0.0, 0.0, 1.0)):
    ln = _v_len(a)
    if ln < 1e-12:
        return fallback
    return (a[0] / ln, a[1] / ln, a[2] / ln)


def _quat_mul(a, b):
    w, x, y, z = a
    r, i, j, k = b
    return (
        w * r - x * i - y * j - z * k,
        w * i + x * r + y * k - z * j,
        w * j - x * k + y * r + z * i,
        w * k + x * j - y * i + z * r,
    )


def _quat_from_euler_xyz_deg(angles):
    rx, ry, rz = angles
    q = (1.0, 0.0, 0.0, 0.0)
    for idx, deg in enumerate((rx, ry, rz)):
        half = math.radians(deg) * 0.5
        a = [math.cos(half), 0.0, 0.0, 0.0]
        a[idx + 1] = math.sin(half)
        q = _quat_mul(tuple(a), q)
    return q


def _quat_rotate(q, v):
    w, x, y, z = q
    p = (0.0, v[0], v[1], v[2])
    qc = (w, -x, -y, -z)
    r = _quat_mul(_quat_mul(q, p), qc)
    return (r[1], r[2], r[3])


def _quat_align_z_to(normal):
    """Shortest-arc quaternion rotating +Z onto unit `normal`."""
    n = _v_norm(normal, (0.0, 0.0, 1.0))
    d = max(-1.0, min(1.0, n[2]))
    if d > 1.0 - 1e-6:
        return (1.0, 0.0, 0.0, 0.0)
    if d < -1.0 + 1e-6:
        return (0.0, 1.0, 0.0, 0.0)
    # cross((0,0,1), n) = (-n[1], n[0], 0)
    cx, cy = -n[1], n[0]
    w = 1.0 + d
    ln = math.sqrt(w * w + cx * cx + cy * cy)
    return (w / ln, cx / ln, cy / ln, 0.0)


def _vertex_normals(verts, faces):
    acc = [[0.0, 0.0, 0.0] for _ in verts]
    for i0, i1, i2 in faces:
        e1 = _v_sub(verts[i1], verts[i0])
        e2 = _v_sub(verts[i2], verts[i0])
        n = _v_cross(e1, e2)
        for idx in (i0, i1, i2):
            acc[idx][0] += n[0]
            acc[idx][1] += n[1]
            acc[idx][2] += n[2]
    return [_v_norm((a[0], a[1], a[2])) for a in acc]


def _check_tri_budget(count):
    require(count <= MAX_TRIANGLES, f"geo_nodes triangle budget exceeded ({count} > {MAX_TRIANGLES})")


def _hash_u32(x: int, y: int, z: int, seed: int) -> int:
    h = (x * 374761393 + y * 668265263 + z * 2147483647 + seed * 1274126177) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
    return h ^ (h >> 16)


def _hash_float01(x: int, y: int, z: int, seed: int) -> float:
    return _hash_u32(x, y, z, seed) / 4294967295.0


def _fade(t: float) -> float:
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def _value_noise3(x: float, y: float, z: float, seed: int) -> float:
    xi, yi, zi = math.floor(x), math.floor(y), math.floor(z)
    xf, yf, zf = x - xi, y - yi, z - zi
    u, v, w = _fade(xf), _fade(yf), _fade(zf)
    c000 = _hash_float01(xi, yi, zi, seed)
    c100 = _hash_float01(xi + 1, yi, zi, seed)
    c010 = _hash_float01(xi, yi + 1, zi, seed)
    c110 = _hash_float01(xi + 1, yi + 1, zi, seed)
    c001 = _hash_float01(xi, yi, zi + 1, seed)
    c101 = _hash_float01(xi + 1, yi, zi + 1, seed)
    c011 = _hash_float01(xi, yi + 1, zi + 1, seed)
    c111 = _hash_float01(xi + 1, yi + 1, zi + 1, seed)
    x00 = _lerp(c000, c100, u)
    x10 = _lerp(c010, c110, u)
    x01 = _lerp(c001, c101, u)
    x11 = _lerp(c011, c111, u)
    y0 = _lerp(x00, x10, v)
    y1 = _lerp(x01, x11, v)
    return _lerp(y0, y1, w) * 2.0 - 1.0


def _fbm3(x: float, y: float, z: float, octaves: int, lacunarity: float, gain: float, seed: int) -> float:
    total = 0.0
    amp = 1.0
    norm = 0.0
    freq = 1.0
    for i in range(octaves):
        total += _value_noise3(x * freq, y * freq, z * freq, seed + i * 31) * amp
        norm += amp
        freq *= lacunarity
        amp *= gain
    return total / (norm or 1.0)


def _voronoi_f1(x: float, y: float, z: float, seed: int) -> float:
    xi, yi, zi = math.floor(x), math.floor(y), math.floor(z)
    best = 1e9
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                cx, cy, cz = xi + dx, yi + dy, zi + dz
                px = cx + _hash_float01(cx, cy, cz, seed)
                py = cy + _hash_float01(cx, cy, cz, seed + 17)
                pz = cz + _hash_float01(cx, cy, cz, seed + 53)
                d2 = (x - px) ** 2 + (y - py) ** 2 + (z - pz) ** 2
                if d2 < best:
                    best = d2
    return math.sqrt(best)


# ---------------------------------------------------------------------------
# Field validation & evaluation
# ---------------------------------------------------------------------------

def _validate_field(spec, num_fn, vec_fn, depth=0):
    require(depth <= 8, "Field nesting too deep")
    if isinstance(spec, (int, float)) or (isinstance(spec, str) and spec.startswith("$")):
        num_fn(spec)
        return
    require(isinstance(spec, dict), "Field must be a dict or scalar")
    ftype = spec.get("field")
    require(ftype in FIELD_TYPES, f"Unknown field type: {ftype}")
    if ftype == "noise":
        require(
            set(spec) <= {"field", "scale", "octaves", "lacunarity", "gain", "seed", "amplitude", "axis"},
            "Unknown noise field parameter",
        )
        if "scale" in spec:
            require(num_fn(spec["scale"]) > 0, "noise scale must be > 0")
        if "octaves" in spec:
            octs = num_fn(spec["octaves"])
            require(type(octs) is int and 1 <= octs <= 6, "noise octaves must be int 1..6")
        for k in ("lacunarity", "gain", "amplitude"):
            if k in spec:
                num_fn(spec[k])
        if "seed" in spec:
            require(type(num_fn(spec["seed"])) is int, "noise seed must be int")
        if "axis" in spec:
            vec_fn(spec["axis"], 3)
    elif ftype == "voronoi":
        require(
            set(spec) <= {"field", "scale", "seed", "amplitude", "invert", "axis"},
            "Unknown voronoi field parameter",
        )
        if "scale" in spec:
            require(num_fn(spec["scale"]) > 0, "voronoi scale must be > 0")
        if "amplitude" in spec:
            num_fn(spec["amplitude"])
        if "seed" in spec:
            require(type(num_fn(spec["seed"])) is int, "voronoi seed must be int")
        if "invert" in spec:
            require(isinstance(spec["invert"], bool), "voronoi invert must be bool")
        if "axis" in spec:
            vec_fn(spec["axis"], 3)
    elif ftype == "wave":
        require(
            set(spec) <= {"field", "scale", "phase", "direction", "radial", "amplitude", "axis"},
            "Unknown wave field parameter",
        )
        for k in ("scale", "phase", "amplitude"):
            if k in spec:
                num_fn(spec[k])
        if "direction" in spec:
            vec_fn(spec["direction"], 3)
        if "radial" in spec:
            require(isinstance(spec["radial"], bool), "wave radial must be bool")
        if "axis" in spec:
            vec_fn(spec["axis"], 3)
    elif ftype == "gradient":
        require(
            set(spec) <= {"field", "axis", "min", "max", "from_value", "to_value"},
            "Unknown gradient field parameter",
        )
        if "axis" in spec:
            require(spec["axis"] in ("x", "y", "z", "radial"), "gradient axis must be x/y/z/radial")
        for k in ("min", "max", "from_value", "to_value"):
            if k in spec:
                num_fn(spec[k])
    elif ftype == "random":
        require(set(spec) <= {"field", "seed", "min", "max", "axis"}, "Unknown random field parameter")
        if "seed" in spec:
            require(type(num_fn(spec["seed"])) is int, "random seed must be int")
        for k in ("min", "max"):
            if k in spec:
                num_fn(spec[k])
        if "axis" in spec:
            vec_fn(spec["axis"], 3)
    elif ftype == "math":
        require(
            set(spec) <= {"field", "op", "a", "b", "min", "max"},
            "Unknown math field parameter",
        )
        require(spec.get("op") in MATH_OPS, f"Unknown math field op: {spec.get('op')}")
        require("a" in spec, "math field requires 'a'")
        _validate_field(spec["a"], num_fn, vec_fn, depth + 1)
        if "b" in spec:
            _validate_field(spec["b"], num_fn, vec_fn, depth + 1)
        for k in ("min", "max"):
            if k in spec:
                num_fn(spec[k])


def eval_field(spec, pos, normal, index, num_fn, vec_fn):
    """Evaluate a scalar field dict (or constant) at `(pos, normal, index)`."""
    if isinstance(spec, (int, float)) or (isinstance(spec, str) and spec.startswith("$")):
        return float(num_fn(spec))
    ftype = spec["field"]
    if ftype == "noise":
        scale = float(num_fn(spec.get("scale", 1.0)))
        octaves = int(num_fn(spec.get("octaves", 3)))
        lac = float(num_fn(spec.get("lacunarity", 2.0)))
        gain = float(num_fn(spec.get("gain", 0.5)))
        seed = int(num_fn(spec.get("seed", 0)))
        amp = float(num_fn(spec.get("amplitude", 1.0)))
        return _fbm3(pos[0] * scale, pos[1] * scale, pos[2] * scale, octaves, lac, gain, seed) * amp
    if ftype == "voronoi":
        scale = float(num_fn(spec.get("scale", 1.0)))
        seed = int(num_fn(spec.get("seed", 0)))
        amp = float(num_fn(spec.get("amplitude", 1.0)))
        d = _voronoi_f1(pos[0] * scale, pos[1] * scale, pos[2] * scale, seed)
        if spec.get("invert"):
            d = 1.0 - min(d, 1.0)
        return d * amp
    if ftype == "wave":
        scale = float(num_fn(spec.get("scale", 1.0)))
        phase = float(num_fn(spec.get("phase", 0.0)))
        amp = float(num_fn(spec.get("amplitude", 1.0)))
        if spec.get("radial"):
            t = math.hypot(pos[0], pos[1]) * scale + phase
        else:
            direction = _v_norm(vec_fn(spec.get("direction", [1, 0, 0]), 3), (1.0, 0.0, 0.0))
            t = _v_dot(pos, direction) * scale + phase
        return math.sin(t) * amp
    if ftype == "gradient":
        axis = spec.get("axis", "z")
        if axis == "x":
            v = pos[0]
        elif axis == "y":
            v = pos[1]
        elif axis == "radial":
            v = math.hypot(pos[0], pos[1])
        else:
            v = pos[2]
        lo = float(num_fn(spec.get("min", 0.0)))
        hi = float(num_fn(spec.get("max", 1.0)))
        fv = float(num_fn(spec.get("from_value", 0.0)))
        tv = float(num_fn(spec.get("to_value", 1.0)))
        denom = hi - lo
        t = 0.0 if abs(denom) < 1e-12 else max(0.0, min(1.0, (v - lo) / denom))
        return _lerp(fv, tv, t)
    if ftype == "random":
        seed = int(num_fn(spec.get("seed", 0)))
        lo = float(num_fn(spec.get("min", 0.0)))
        hi = float(num_fn(spec.get("max", 1.0)))
        t = _hash_float01(index, seed, index ^ 0x5A5A, seed)
        return _lerp(lo, hi, t)
    if ftype == "math":
        op = spec["op"]
        a = eval_field(spec["a"], pos, normal, index, num_fn, vec_fn)
        b = eval_field(spec["b"], pos, normal, index, num_fn, vec_fn) if "b" in spec else 0.0
        if op == "add":
            return a + b
        if op == "sub":
            return a - b
        if op == "mul":
            return a * b
        if op == "div":
            return a / b if abs(b) > 1e-12 else 0.0
        if op == "min":
            return min(a, b)
        if op == "max":
            return max(a, b)
        if op == "pow":
            return math.copysign(abs(a) ** b, a) if a != 0.0 or b >= 0 else 0.0
        if op == "abs":
            return abs(a)
        if op == "clamp":
            lo = float(num_fn(spec.get("min", 0.0)))
            hi = float(num_fn(spec.get("max", 1.0)))
            return max(lo, min(hi, a))
        if op == "smoothstep":
            lo = float(num_fn(spec.get("min", 0.0)))
            hi = float(num_fn(spec.get("max", 1.0)))
            denom = hi - lo
            t = 0.0 if abs(denom) < 1e-12 else max(0.0, min(1.0, (a - lo) / denom))
            return t * t * (3.0 - 2.0 * t)
    raise ValueError(f"Unsupported field type: {ftype}")


# ---------------------------------------------------------------------------
# Validation & topological sort
# ---------------------------------------------------------------------------

def _node_deps(node: dict[str, Any]) -> list[str]:
    ntype = node["type"]
    deps = []
    if ntype == "join_geometry":
        deps.extend(node.get("geometries") or [])
    else:
        for sock_name, _sock_type, _req in _NODE_INPUT_SOCKETS.get(ntype, ()):
            ref = node.get(sock_name)
            if ref is not None:
                deps.append(ref)
    return deps


def _topo_sort(nodes: dict[str, dict[str, Any]], output_id: str) -> list[str]:
    order: list[str] = []
    state: dict[str, int] = {}  # 0=unvisited, 1=visiting, 2=done

    def visit(nid: str):
        st = state.get(nid, 0)
        if st == 2:
            return
        if st == 1:
            raise ValueError(f"Cyclic geo_nodes graph detected at node '{nid}'")
        state[nid] = 1
        for dep in _node_deps(nodes[nid]):
            visit(dep)
        state[nid] = 2
        order.append(nid)

    visit(output_id)
    return order


def _validate_single_graph(name, spec, all_ids, source_ids, num_fn, vec_fn):
    require(isinstance(spec, dict), f"Invalid geo_nodes graph {name}")
    require(set(spec) <= _GRAPH_ALLOWED_KEYS, f"Unknown field in geo_nodes graph {name}")
    if "at" in spec:
        vec_fn(spec["at"], 3)
    if "rotate" in spec:
        vec_fn(spec["rotate"], 3)
    if "scale" in spec:
        sc = spec["scale"]
        if isinstance(sc, list):
            vals = vec_fn(sc, 3)
            require(all(v > 0 for v in vals), f"Nonpositive scale in geo_nodes {name}")
        else:
            require(num_fn(sc) > 0, f"Nonpositive scale in geo_nodes {name}")
    if "group" in spec:
        check_id(spec["group"])
    if "avoid" in spec:
        avoid = spec["avoid"]
        require(
            isinstance(avoid, list) and all(isinstance(n, str) and n in all_ids and n != name for n in avoid),
            f"Invalid avoid list in geo_nodes {name}",
        )
    resolve_material(spec, num_fn)

    nodes = spec.get("nodes")
    require(isinstance(nodes, dict) and 1 <= len(nodes) <= MAX_NODES, f"geo_nodes {name} must define 1..{MAX_NODES} nodes")
    output = spec.get("output")
    require(isinstance(output, str) and output in nodes, f"geo_nodes {name} output node missing: {output}")

    for nid, node in nodes.items():
        require(isinstance(nid, str) and bool(nid), f"Invalid node id in geo_nodes {name}")
        require(isinstance(node, dict), f"geo_nodes node '{nid}' must be a dict")
        ntype = node.get("type")
        require(ntype in GEO_NODE_TYPES, f"Unknown geo_nodes node type '{ntype}' in '{nid}'")

        # Check socket references & types
        if ntype == "join_geometry":
            geoms = node.get("geometries")
            require(isinstance(geoms, list) and 1 <= len(geoms) <= 32, f"join_geometry '{nid}' requires 1..32 geometries")
            for ref in geoms:
                require(isinstance(ref, str) and ref in nodes, f"Missing input node '{ref}' in '{nid}'")
                require(_NODE_OUTPUT_SOCKET[nodes[ref]["type"]] == "geometry", f"Socket mismatch in '{nid}': '{ref}' is not geometry")
        else:
            for sock_name, sock_type, required in _NODE_INPUT_SOCKETS.get(ntype, ()):
                if sock_name not in node or node[sock_name] is None:
                    require(not required, f"Node '{nid}' ({ntype}) missing required input '{sock_name}'")
                    continue
                ref = node[sock_name]
                require(isinstance(ref, str) and ref in nodes, f"Missing input node '{ref}' in '{nid}'")
                actual = _NODE_OUTPUT_SOCKET[nodes[ref]["type"]]
                require(actual == sock_type, f"Socket mismatch in '{nid}': '{ref}' outputs {actual}, expected {sock_type}")

        # Validate per-node parameters
        if ntype == "box":
            if "size" in node:
                vals = vec_fn(node["size"], 3)
                require(all(v > 0 for v in vals), f"box '{nid}' size must be > 0")
            if "segments" in node:
                seg = vec_fn(node["segments"], 3)
                require(all(type(v) is int and 1 <= v <= 32 for v in seg), f"box '{nid}' segments must be int 1..32")
        elif ntype == "grid":
            if "size" in node:
                vals = vec_fn(node["size"], 2)
                require(all(v > 0 for v in vals), f"grid '{nid}' size must be > 0")
            if "subdivisions" in node:
                sub = vec_fn(node["subdivisions"], 2)
                require(all(type(v) is int and 1 <= v <= 128 for v in sub), f"grid '{nid}' subdivisions must be int 1..128")
        elif ntype == "uv_sphere":
            if "radius" in node:
                require(num_fn(node["radius"]) > 0, f"uv_sphere '{nid}' radius must be > 0")
            if "segments" in node:
                s = num_fn(node["segments"])
                require(type(s) is int and 8 <= s <= 64, f"uv_sphere '{nid}' segments must be 8..64")
            if "rings" in node:
                r = num_fn(node["rings"])
                require(type(r) is int and 4 <= r <= 32, f"uv_sphere '{nid}' rings must be 4..32")
        elif ntype == "icosphere":
            if "radius" in node:
                require(num_fn(node["radius"]) > 0, f"icosphere '{nid}' radius must be > 0")
            if "subdivisions" in node:
                s = num_fn(node["subdivisions"])
                require(type(s) is int and 0 <= s <= 4, f"icosphere '{nid}' subdivisions must be 0..4")
        elif ntype == "cylinder":
            for k in ("radius", "radius_bottom", "radius_top"):
                if k in node:
                    require(num_fn(node[k]) >= 0, f"cylinder '{nid}' {k} must be >= 0")
            if "height" in node:
                require(num_fn(node["height"]) > 0, f"cylinder '{nid}' height must be > 0")
            if "segments" in node:
                s = num_fn(node["segments"])
                require(type(s) is int and 3 <= s <= 64, f"cylinder '{nid}' segments must be 3..64")
        elif ntype == "cone":
            if "radius" in node:
                require(num_fn(node["radius"]) > 0, f"cone '{nid}' radius must be > 0")
            if "height" in node:
                require(num_fn(node["height"]) > 0, f"cone '{nid}' height must be > 0")
            if "segments" in node:
                s = num_fn(node["segments"])
                require(type(s) is int and 3 <= s <= 64, f"cone '{nid}' segments must be 3..64")
        elif ntype == "torus":
            if "major_radius" in node:
                require(num_fn(node["major_radius"]) > 0, f"torus '{nid}' major_radius must be > 0")
            if "minor_radius" in node:
                require(num_fn(node["minor_radius"]) > 0, f"torus '{nid}' minor_radius must be > 0")
            for k, lo, hi in (("major_segments", 6, 64), ("minor_segments", 4, 32)):
                if k in node:
                    v = num_fn(node[k])
                    require(type(v) is int and lo <= v <= hi, f"torus '{nid}' {k} must be {lo}..{hi}")
        elif ntype == "object_info":
            oid = node.get("id")
            require(isinstance(oid, str) and oid in source_ids, f"object_info '{nid}' references unknown object '{oid}'")
        elif ntype == "curve_line":
            if "start" in node:
                vec_fn(node["start"], 3)
            if "end" in node:
                vec_fn(node["end"], 3)
            if "samples" in node:
                s = num_fn(node["samples"])
                require(type(s) is int and 2 <= s <= 256, f"curve_line '{nid}' samples must be 2..256")
        elif ntype == "curve_circle":
            if "radius" in node:
                require(num_fn(node["radius"]) > 0, f"curve_circle '{nid}' radius must be > 0")
            if "samples" in node:
                s = num_fn(node["samples"])
                require(type(s) is int and 3 <= s <= 128, f"curve_circle '{nid}' samples must be 3..128")
        elif ntype == "curve_bezier":
            pts = node.get("points")
            require(isinstance(pts, list) and 2 <= len(pts) <= 64, f"curve_bezier '{nid}' requires 2..64 points")
            for p in pts:
                vec_fn(p, 3)
            if "samples" in node:
                s = num_fn(node["samples"])
                require(type(s) is int and 4 <= s <= 256, f"curve_bezier '{nid}' samples must be 4..256")
        elif ntype == "curve_to_mesh":
            if "radius" in node:
                require(num_fn(node["radius"]) > 0, f"curve_to_mesh '{nid}' radius must be > 0")
            if "segments" in node:
                s = num_fn(node["segments"])
                require(type(s) is int and 3 <= s <= 32, f"curve_to_mesh '{nid}' segments must be 3..32")
        elif ntype == "transform":
            if "at" in node:
                vec_fn(node["at"], 3)
            if "rotate" in node:
                vec_fn(node["rotate"], 3)
            if "scale" in node:
                sc = node["scale"]
                if isinstance(sc, list):
                    vec_fn(sc, 3)
                else:
                    num_fn(sc)
        elif ntype == "subdivide":
            if "level" in node:
                lv = num_fn(node["level"])
                require(type(lv) is int and 1 <= lv <= 3, f"subdivide '{nid}' level must be 1..3")
        elif ntype == "set_position":
            if "offset" in node:
                off = node["offset"]
                if isinstance(off, list):
                    vec_fn(off, 3)
                else:
                    _validate_field(off, num_fn, vec_fn)
            if "selection" in node:
                _validate_field(node["selection"], num_fn, vec_fn)
            for k in ("selection_min", "selection_max"):
                if k in node:
                    num_fn(node[k])
        elif ntype == "solidify":
            if "thickness" in node:
                require(num_fn(node["thickness"]) > 0, f"solidify '{nid}' thickness must be > 0")
            if "mode" in node:
                require(node["mode"] in ("z", "normal"), f"solidify '{nid}' mode must be 'z' or 'normal'")
        elif ntype == "array":
            c = num_fn(node.get("count", 2))
            require(type(c) is int and 1 <= c <= 256, f"array '{nid}' count must be 1..256")
            if "offset" in node:
                vec_fn(node["offset"], 3)
            if "rotate" in node:
                vec_fn(node["rotate"], 3)
            if "scale" in node:
                sc = node["scale"]
                if isinstance(sc, list):
                    vec_fn(sc, 3)
                else:
                    num_fn(sc)
        elif ntype == "distribute_points":
            c = num_fn(node.get("count", 16))
            require(type(c) is int and 1 <= c <= MAX_POINTS, f"distribute_points '{nid}' count must be 1..{MAX_POINTS}")
            if "seed" in node:
                require(type(num_fn(node["seed"])) is int, f"distribute_points '{nid}' seed must be int")
            if "min_distance" in node:
                require(num_fn(node["min_distance"]) >= 0, f"distribute_points '{nid}' min_distance must be >= 0")
            if "selection" in node:
                _validate_field(node["selection"], num_fn, vec_fn)
            for k in ("selection_min", "selection_max"):
                if k in node:
                    num_fn(node[k])
        elif ntype == "mesh_to_points":
            if "mode" in node:
                require(node["mode"] in ("vertices", "faces"), f"mesh_to_points '{nid}' mode must be vertices/faces")
        elif ntype == "instance_on_points":
            if "scale" in node:
                sc = node["scale"]
                if isinstance(sc, list):
                    vec_fn(sc, 3)
                else:
                    _validate_field(sc, num_fn, vec_fn)
            if "rotate" in node:
                vec_fn(node["rotate"], 3)
            if "rotate_z" in node:
                _validate_field(node["rotate_z"], num_fn, vec_fn)

    require(
        _NODE_OUTPUT_SOCKET[nodes[output]["type"]] == "geometry",
        f"geo_nodes {name} output node '{output}' must output geometry",
    )
    _topo_sort(nodes, output)


def validate_geo_nodes(doc, num_fn, vec_fn) -> list[str]:
    """Validate optional `doc['geo_nodes']` block and return sorted graph IDs."""
    graphs = doc.get("geo_nodes")
    if graphs is None:
        return []
    require(isinstance(graphs, dict) and len(graphs) <= MAX_GRAPHS, f"Expected up to {MAX_GRAPHS} geo_nodes graphs")
    objects = doc.get("objects") or {}
    imports = doc.get("imports") or {}
    source_ids = set(objects) | set(imports)
    all_ids = source_ids | set(graphs)
    for name, spec in graphs.items():
        check_id(name)
        require(name not in source_ids, f"Duplicate id with geo_nodes: {name}")
        _validate_single_graph(name, spec, all_ids, source_ids, num_fn, vec_fn)
    return sorted(graphs)


# ---------------------------------------------------------------------------
# Geometry builders (Z-up, outward CCW triangles)
# ---------------------------------------------------------------------------

def _build_box(size, segments):
    sx, sy, sz = size
    nx, ny, nz = segments
    hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
    verts: list[tuple[float, float, float]] = []
    uvs: list[tuple[float, float]] = []
    faces: list[tuple[int, int, int]] = []

    def add_face(origin, du, dv, nu, nv):
        base = len(verts)
        for j in range(nv + 1):
            tv = j / nv
            for i in range(nu + 1):
                tu = i / nu
                p = (
                    origin[0] + du[0] * tu + dv[0] * tv,
                    origin[1] + du[1] * tu + dv[1] * tv,
                    origin[2] + du[2] * tu + dv[2] * tv,
                )
                verts.append(p)
                uvs.append((tu, tv))
        row = nu + 1
        for j in range(nv):
            for i in range(nu):
                a = base + j * row + i
                b = a + 1
                c = a + row + 1
                d = a + row
                faces.append((a, b, c))
                faces.append((a, c, d))

    # Each (origin, du, dv) satisfies (du x dv) pointing outward.
    add_face((-hx, -hy, hz), (sx, 0, 0), (0, sy, 0), nx, ny)     # +Z
    add_face((-hx, hy, -hz), (sx, 0, 0), (0, -sy, 0), nx, ny)    # -Z
    add_face((hx, -hy, -hz), (0, sy, 0), (0, 0, sz), ny, nz)     # +X
    add_face((-hx, hy, -hz), (0, -sy, 0), (0, 0, sz), ny, nz)    # -X
    add_face((hx, hy, -hz), (-sx, 0, 0), (0, 0, sz), nx, nz)     # +Y
    add_face((-hx, -hy, -hz), (sx, 0, 0), (0, 0, sz), nx, nz)    # -Y
    _check_tri_budget(len(faces))
    return GeoMesh(verts, faces, uvs)


def _build_grid(size, subdivisions):
    sx, sy = size
    nx, ny = subdivisions
    hx, hy = sx * 0.5, sy * 0.5
    verts = []
    uvs = []
    faces = []
    for j in range(ny + 1):
        tv = j / ny
        y = -hy + sy * tv
        for i in range(nx + 1):
            tu = i / nx
            x = -hx + sx * tu
            verts.append((x, y, 0.0))
            uvs.append((tu, tv))
    row = nx + 1
    for j in range(ny):
        for i in range(nx):
            a = j * row + i
            b = a + 1
            c = a + row + 1
            d = a + row
            faces.append((a, b, c))
            faces.append((a, c, d))
    _check_tri_budget(len(faces))
    return GeoMesh(verts, faces, uvs)


def _build_uv_sphere(radius, segments, rings):
    verts = []
    uvs = []
    faces = []
    # Top pole (+Z)
    verts.append((0.0, 0.0, radius))
    uvs.append((0.5, 1.0))
    # Intermediate rings
    for r in range(1, rings):
        phi = math.pi * r / rings
        sp, cp = math.sin(phi), math.cos(phi)
        tv = 1.0 - r / rings
        for s in range(segments):
            theta = 2.0 * math.pi * s / segments
            verts.append((radius * sp * math.cos(theta), radius * sp * math.sin(theta), radius * cp))
            uvs.append((s / segments, tv))
    # Bottom pole (-Z)
    bot_idx = len(verts)
    verts.append((0.0, 0.0, -radius))
    uvs.append((0.5, 0.0))
    # Top cap
    for s in range(segments):
        s_next = (s + 1) % segments
        faces.append((0, 1 + s, 1 + s_next))
    # Side quads
    for r in range(rings - 2):
        r0 = 1 + r * segments
        r1 = r0 + segments
        for s in range(segments):
            s_next = (s + 1) % segments
            a, b = r0 + s, r0 + s_next
            c, d = r1 + s_next, r1 + s
            faces.append((a, d, c))
            faces.append((a, c, b))
    # Bottom cap
    last_ring = 1 + (rings - 2) * segments
    for s in range(segments):
        s_next = (s + 1) % segments
        faces.append((bot_idx, last_ring + s_next, last_ring + s))
    _check_tri_budget(len(faces))
    return GeoMesh(verts, faces, uvs)


def _build_icosphere(radius, subdivisions):
    t = (1.0 + math.sqrt(5.0)) * 0.5
    raw_verts = [
        (-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0),
        (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
        (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1),
    ]
    verts = [_v_norm(v) for v in raw_verts]
    faces = [
        (0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11),
        (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
        (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9),
        (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1),
    ]
    for _ in range(subdivisions):
        cache: dict[tuple[int, int], int] = {}
        new_faces = []

        def midpoint(i0, i1):
            key = (i0, i1) if i0 < i1 else (i1, i0)
            if key not in cache:
                m = _v_norm(_v_scale(_v_add(verts[i0], verts[i1]), 0.5))
                cache[key] = len(verts)
                verts.append(m)
            return cache[key]

        for a, b, c in faces:
            ab = midpoint(a, b)
            bc = midpoint(b, c)
            ca = midpoint(c, a)
            new_faces.extend([(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)])
        faces = new_faces
        _check_tri_budget(len(faces))

    # Ensure outward winding (icosphere centered at origin).
    fixed_faces = []
    for a, b, c in faces:
        va, vb, vc = verts[a], verts[b], verts[c]
        n = _v_cross(_v_sub(vb, va), _v_sub(vc, va))
        ctr = _v_add(_v_add(va, vb), vc)
        fixed_faces.append((a, b, c) if _v_dot(n, ctr) >= 0 else (a, c, b))
    scaled = [_v_scale(v, radius) for v in verts]
    uvs = [
        (0.5 + math.atan2(v[1], v[0]) / (2.0 * math.pi), 0.5 - math.asin(max(-1.0, min(1.0, v[2]))) / math.pi)
        for v in verts
    ]
    return GeoMesh(scaled, fixed_faces, uvs)


def _build_cylinder(r_bot, r_top, height, segments, caps=True):
    hz = height * 0.5
    verts = []
    uvs = []
    faces = []
    if r_bot == 0.0 and r_top == 0.0:
        raise ValueError("cylinder cannot have both bottom and top radius equal to 0")
    bot_ring = []
    top_ring = []
    if r_bot > 0.0:
        for s in range(segments):
            th = 2.0 * math.pi * s / segments
            bot_ring.append(len(verts))
            verts.append((r_bot * math.cos(th), r_bot * math.sin(th), -hz))
            uvs.append((s / segments, 0.0))
    else:
        bot_pole = len(verts)
        verts.append((0.0, 0.0, -hz))
        uvs.append((0.5, 0.0))
    if r_top > 0.0:
        for s in range(segments):
            th = 2.0 * math.pi * s / segments
            top_ring.append(len(verts))
            verts.append((r_top * math.cos(th), r_top * math.sin(th), hz))
            uvs.append((s / segments, 1.0))
    else:
        top_pole = len(verts)
        verts.append((0.0, 0.0, hz))
        uvs.append((0.5, 1.0))

    if r_bot > 0.0 and r_top > 0.0:
        for s in range(segments):
            sn = (s + 1) % segments
            a, b = bot_ring[s], bot_ring[sn]
            c, d = top_ring[sn], top_ring[s]
            faces.append((a, b, c))
            faces.append((a, c, d))
    elif r_bot > 0.0:
        for s in range(segments):
            sn = (s + 1) % segments
            faces.append((bot_ring[s], bot_ring[sn], top_pole))
    else:
        for s in range(segments):
            sn = (s + 1) % segments
            faces.append((bot_pole, top_ring[sn], top_ring[s]))

    if caps:
        if r_bot > 0.0:
            bc = len(verts)
            verts.append((0.0, 0.0, -hz))
            uvs.append((0.5, 0.5))
            for s in range(segments):
                sn = (s + 1) % segments
                faces.append((bc, bot_ring[sn], bot_ring[s]))
        if r_top > 0.0:
            tc = len(verts)
            verts.append((0.0, 0.0, hz))
            uvs.append((0.5, 0.5))
            for s in range(segments):
                sn = (s + 1) % segments
                faces.append((tc, top_ring[s], top_ring[sn]))

    _check_tri_budget(len(faces))
    return GeoMesh(verts, faces, uvs)


def _build_torus(major_r, minor_r, major_seg, minor_seg):
    verts = []
    uvs = []
    faces = []
    for i in range(major_seg):
        u = 2.0 * math.pi * i / major_seg
        cu, su = math.cos(u), math.sin(u)
        for j in range(minor_seg):
            v = 2.0 * math.pi * j / minor_seg
            cv, sv = math.cos(v), math.sin(v)
            rr = major_r + minor_r * cv
            verts.append((rr * cu, rr * su, minor_r * sv))
            uvs.append((i / major_seg, j / minor_seg))
    for i in range(major_seg):
        i_next = (i + 1) % major_seg
        for j in range(minor_seg):
            j_next = (j + 1) % minor_seg
            a = i * minor_seg + j
            b = i_next * minor_seg + j
            c = i_next * minor_seg + j_next
            d = i * minor_seg + j_next
            faces.append((a, b, c))
            faces.append((a, c, d))
    _check_tri_budget(len(faces))
    return GeoMesh(verts, faces, uvs)


def _eval_bezier_or_spline(ctrl_pts, samples, closed=False):
    n = len(ctrl_pts)
    if n == 2:
        pts = []
        for i in range(samples):
            t = i / (samples - 1) if not closed else i / samples
            pts.append((
                _lerp(ctrl_pts[0][0], ctrl_pts[1][0], t),
                _lerp(ctrl_pts[0][1], ctrl_pts[1][1], t),
                _lerp(ctrl_pts[0][2], ctrl_pts[1][2], t),
            ))
        return GeoCurve(pts, closed=closed)
    # Use de Casteljau for 3..6 open points, Catmull-Rom for closed or >6 points
    if not closed and n <= 6:
        pts = []
        for i in range(samples):
            t = i / (samples - 1)
            work = list(ctrl_pts)
            while len(work) > 1:
                work = [
                    (
                        _lerp(work[k][0], work[k + 1][0], t),
                        _lerp(work[k][1], work[k + 1][1], t),
                        _lerp(work[k][2], work[k + 1][2], t),
                    )
                    for k in range(len(work) - 1)
                ]
            pts.append(work[0])
        return GeoCurve(pts, closed=False)

    def get_pt(idx):
        if closed:
            return ctrl_pts[idx % n]
        return ctrl_pts[max(0, min(n - 1, idx))]

    segs = n if closed else n - 1
    pts = []
    for i in range(samples):
        u = (i / samples if closed else i / (samples - 1)) * segs
        seg = min(segs - 1, int(u))
        t = u - seg
        t2, t3 = t * t, t * t * t
        p0, p1, p2, p3 = get_pt(seg - 1), get_pt(seg), get_pt(seg + 1), get_pt(seg + 2)
        out = []
        for c in range(3):
            out.append(
                0.5 * (
                    (2.0 * p1[c])
                    + (-p0[c] + p2[c]) * t
                    + (2.0 * p0[c] - 5.0 * p1[c] + 4.0 * p2[c] - p3[c]) * t2
                    + (-p0[c] + 3.0 * p1[c] - 3.0 * p2[c] + p3[c]) * t3
                )
            )
        pts.append((out[0], out[1], out[2]))
    return GeoCurve(pts, closed=closed)


def _sweep_curve(curve: GeoCurve, radius: float, segments: int, profile: GeoCurve | None, caps: bool):
    pts = curve.points
    n = len(pts)
    require(n >= 2, "curve_to_mesh needs at least 2 curve points")
    if profile is not None:
        prof_2d = [(p[0], p[1]) for p in profile.points]
        ring_len = len(prof_2d)
        prof_closed = profile.closed
    else:
        prof_2d = [
            (radius * math.cos(2.0 * math.pi * k / segments), radius * math.sin(2.0 * math.pi * k / segments))
            for k in range(segments)
        ]
        ring_len = segments
        prof_closed = True

    tangents = []
    for i in range(n):
        if curve.closed:
            t = _v_sub(pts[(i + 1) % n], pts[(i - 1) % n])
        elif i == 0:
            t = _v_sub(pts[1], pts[0])
        elif i == n - 1:
            t = _v_sub(pts[-1], pts[-2])
        else:
            t = _v_sub(pts[i + 1], pts[i - 1])
        tangents.append(_v_norm(t, (0.0, 0.0, 1.0)))

    # Parallel-transport (Bishop) frame along curve
    t0 = tangents[0]
    ref = (1.0, 0.0, 0.0) if abs(t0[0]) < 0.9 else (0.0, 1.0, 0.0)
    normal = _v_norm(_v_cross(t0, ref))
    verts = []
    uvs = []
    faces = []
    for i in range(n):
        ti = tangents[i]
        if i > 0:
            axis = _v_cross(tangents[i - 1], ti)
            ax_len = _v_len(axis)
            if ax_len > 1e-8:
                axis_n = _v_scale(axis, 1.0 / ax_len)
                dot = max(-1.0, min(1.0, _v_dot(tangents[i - 1], ti)))
                ang = math.acos(dot)
                # Rodrigues rotation of normal around axis_n by ang
                ca, sa = math.cos(ang), math.sin(ang)
                normal = _v_norm(_v_add(
                    _v_add(_v_scale(normal, ca), _v_scale(_v_cross(axis_n, normal), sa)),
                    _v_scale(axis_n, _v_dot(axis_n, normal) * (1.0 - ca)),
                ))
        binormal = _v_norm(_v_cross(ti, normal))
        p = pts[i]
        tv = i / max(1, n - 1)
        for j, (px, py) in enumerate(prof_2d):
            v = _v_add(p, _v_add(_v_scale(normal, px), _v_scale(binormal, py)))
            verts.append(v)
            uvs.append((j / max(1, ring_len), tv))

    ring_count = n if curve.closed else n - 1
    seg_count = ring_len if prof_closed else ring_len - 1
    for i in range(ring_count):
        i_next = (i + 1) % n
        for j in range(seg_count):
            j_next = (j + 1) % ring_len
            a = i * ring_len + j
            b = i * ring_len + j_next
            c = i_next * ring_len + j_next
            d = i_next * ring_len + j
            faces.append((a, b, c))
            faces.append((a, c, d))

    if caps and not curve.closed and prof_closed:
        c0 = len(verts)
        verts.append(pts[0])
        uvs.append((0.5, 0.5))
        for j in range(ring_len):
            jn = (j + 1) % ring_len
            faces.append((c0, jn, j))
        c1 = len(verts)
        verts.append(pts[-1])
        uvs.append((0.5, 0.5))
        last = (n - 1) * ring_len
        for j in range(ring_len):
            jn = (j + 1) % ring_len
            faces.append((c1, last + j, last + jn))

    _check_tri_budget(len(faces))
    return GeoMesh(verts, faces, uvs)


def _transform_mesh(mesh: GeoMesh, at=(0.0, 0.0, 0.0), rotate=(0.0, 0.0, 0.0), scale=(1.0, 1.0, 1.0)):
    sx, sy, sz = scale if isinstance(scale, (list, tuple)) else (scale, scale, scale)
    q = _quat_from_euler_xyz_deg(rotate)
    new_verts = []
    for v in mesh.verts:
        sv = (v[0] * sx, v[1] * sy, v[2] * sz)
        rv = _quat_rotate(q, sv)
        new_verts.append((rv[0] + at[0], rv[1] + at[1], rv[2] + at[2]))
    neg_det = (sx * sy * sz) < 0.0
    new_faces = [(c, b, a) for a, b, c in mesh.faces] if neg_det else list(mesh.faces)
    return GeoMesh(new_verts, new_faces, list(mesh.uvs))


def _subdivide_mesh(mesh: GeoMesh, level: int):
    verts = list(mesh.verts)
    uvs = list(mesh.uvs)
    faces = list(mesh.faces)
    for _ in range(level):
        _check_tri_budget(len(faces) * 4)
        cache: dict[tuple[int, int], int] = {}
        new_faces = []

        def mid(i0, i1):
            key = (i0, i1) if i0 < i1 else (i1, i0)
            if key not in cache:
                idx = len(verts)
                verts.append(_v_scale(_v_add(verts[i0], verts[i1]), 0.5))
                uvs.append(((uvs[i0][0] + uvs[i1][0]) * 0.5, (uvs[i0][1] + uvs[i1][1]) * 0.5))
                cache[key] = idx
            return cache[key]

        for a, b, c in faces:
            ab = mid(a, b)
            bc = mid(b, c)
            ca = mid(c, a)
            new_faces.extend([(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)])
        faces = new_faces
    return GeoMesh(verts, faces, uvs)


def _solidify_mesh(mesh: GeoMesh, thickness: float, mode: str = "z"):
    n_verts = len(mesh.verts)
    if mode == "normal":
        norms = _vertex_normals(mesh.verts, mesh.faces)
        bot_verts = [_v_sub(v, _v_scale(n, thickness)) for v, n in zip(mesh.verts, norms)]
    else:
        bot_verts = [(v[0], v[1], v[2] - thickness) for v in mesh.verts]

    verts = list(mesh.verts) + bot_verts
    uvs = list(mesh.uvs) + list(mesh.uvs)
    faces = list(mesh.faces) + [(c + n_verts, b + n_verts, a + n_verts) for a, b, c in mesh.faces]

    # Find directed boundary edges (edges whose reverse does not appear).
    edge_count: dict[tuple[int, int], int] = {}
    for a, b, c in mesh.faces:
        for u, v in ((a, b), (b, c), (c, a)):
            edge_count[(u, v)] = edge_count.get((u, v), 0) + 1
    for (u, v), cnt in edge_count.items():
        if cnt == 1 and edge_count.get((v, u), 0) == 0:
            # Side quad closing boundary edge (u -> v) down to bottom copy.
            faces.append((v, u, u + n_verts))
            faces.append((v, u + n_verts, v + n_verts))
    _check_tri_budget(len(faces))
    return GeoMesh(verts, faces, uvs)


def _join_meshes(meshes: list[GeoMesh]):
    verts = []
    uvs = []
    faces = []
    for m in meshes:
        offset = len(verts)
        verts.extend(m.verts)
        uvs.extend(m.uvs)
        faces.extend((a + offset, b + offset, c + offset) for a, b, c in m.faces)
    _check_tri_budget(len(faces))
    return GeoMesh(verts, faces, uvs)


def _distribute_points(mesh: GeoMesh, count: int, seed: int, min_distance: float, selection, sel_min: float, sel_max: float, num_fn, vec_fn):
    rng = random.Random(seed)
    tri_areas = []
    tri_normals = []
    for a, b, c in mesh.faces:
        e1 = _v_sub(mesh.verts[b], mesh.verts[a])
        e2 = _v_sub(mesh.verts[c], mesh.verts[a])
        cr = _v_cross(e1, e2)
        ln = _v_len(cr)
        tri_areas.append(ln * 0.5)
        tri_normals.append(_v_scale(cr, 1.0 / ln) if ln > 1e-12 else (0.0, 0.0, 1.0))
    total = sum(tri_areas)
    if total <= 1e-12:
        return GeoPoints([], [], [])
    cdf = []
    acc = 0.0
    for ar in tri_areas:
        acc += ar / total
        cdf.append(acc)

    def pick_tri():
        u = rng.random()
        lo, hi = 0, len(cdf) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if cdf[mid] < u:
                lo = mid + 1
            else:
                hi = mid
        return lo

    positions = []
    normals = []
    min_d2 = min_distance * min_distance
    max_attempts = max(count * 25, 200)
    idx = 0
    for _ in range(max_attempts):
        if len(positions) >= count:
            break
        ti = pick_tri()
        a, b, c = mesh.faces[ti]
        r1 = math.sqrt(rng.random())
        r2 = rng.random()
        wa = 1.0 - r1
        wb = r1 * (1.0 - r2)
        wc = r1 * r2
        va, vb, vc = mesh.verts[a], mesh.verts[b], mesh.verts[c]
        p = (
            va[0] * wa + vb[0] * wb + vc[0] * wc,
            va[1] * wa + vb[1] * wb + vc[1] * wc,
            va[2] * wa + vb[2] * wb + vc[2] * wc,
        )
        n = tri_normals[ti]
        if selection is not None:
            sv = eval_field(selection, p, n, idx, num_fn, vec_fn)
            if not (sel_min <= sv <= sel_max):
                continue
        if min_distance > 0.0:
            too_close = False
            for q in positions:
                if (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 + (p[2] - q[2]) ** 2 < min_d2:
                    too_close = True
                    break
            if too_close:
                continue
        positions.append(p)
        normals.append(n)
        idx += 1
    rotations = [(0.0, 0.0, 0.0) for _ in positions]
    return GeoPoints(positions, normals, rotations)


# ---------------------------------------------------------------------------
# Graph evaluator
# ---------------------------------------------------------------------------

def evaluate_geo_node_graph(spec, num_fn, vec_fn, scene_objs=None):
    """Evaluate a validated geo_nodes graph into `(verts, faces, uvs, stats)`."""
    nodes = spec["nodes"]
    output_id = spec["output"]
    order = _topo_sort(nodes, output_id)
    values: dict[str, Any] = {}
    scene_objs = scene_objs or {}

    for nid in order:
        node = nodes[nid]
        ntype = node["type"]
        if ntype == "box":
            size = vec_fn(node.get("size", [1.0, 1.0, 1.0]), 3)
            seg = [int(v) for v in vec_fn(node.get("segments", [1, 1, 1]), 3)]
            values[nid] = _build_box(size, seg)
        elif ntype == "grid":
            size = vec_fn(node.get("size", [2.0, 2.0]), 2)
            sub = [int(v) for v in vec_fn(node.get("subdivisions", [8, 8]), 2)]
            values[nid] = _build_grid(size, sub)
        elif ntype == "uv_sphere":
            values[nid] = _build_uv_sphere(
                float(num_fn(node.get("radius", 0.5))),
                int(num_fn(node.get("segments", 24))),
                int(num_fn(node.get("rings", 12))),
            )
        elif ntype == "icosphere":
            values[nid] = _build_icosphere(
                float(num_fn(node.get("radius", 0.5))),
                int(num_fn(node.get("subdivisions", 2))),
            )
        elif ntype == "cylinder":
            r = float(num_fn(node.get("radius", 0.5)))
            rb = float(num_fn(node.get("radius_bottom", r)))
            rt = float(num_fn(node.get("radius_top", r)))
            h = float(num_fn(node.get("height", 1.0)))
            seg = int(num_fn(node.get("segments", 24)))
            values[nid] = _build_cylinder(rb, rt, h, seg, caps=bool(node.get("caps", True)))
        elif ntype == "cone":
            r = float(num_fn(node.get("radius", 0.5)))
            h = float(num_fn(node.get("height", 1.0)))
            seg = int(num_fn(node.get("segments", 24)))
            values[nid] = _build_cylinder(r, 0.0, h, seg, caps=bool(node.get("caps", True)))
        elif ntype == "torus":
            values[nid] = _build_torus(
                float(num_fn(node.get("major_radius", 0.5))),
                float(num_fn(node.get("minor_radius", 0.15))),
                int(num_fn(node.get("major_segments", 24))),
                int(num_fn(node.get("minor_segments", 12))),
            )
        elif ntype == "object_info":
            src = scene_objs.get(node["id"])
            require(src is not None, f"object_info missing scene object '{node['id']}'")
            uvs = list(src.uvs) if src.uvs and len(src.uvs) == len(src.verts) else [(0.0, 0.0)] * len(src.verts)
            values[nid] = GeoMesh([tuple(v) for v in src.verts], [tuple(f) for f in src.faces], [tuple(u) for u in uvs])
        elif ntype == "curve_line":
            start = vec_fn(node.get("start", [0.0, 0.0, 0.0]), 3)
            end = vec_fn(node.get("end", [0.0, 0.0, 1.0]), 3)
            samples = int(num_fn(node.get("samples", 16)))
            pts = [
                (_lerp(start[0], end[0], i / (samples - 1)), _lerp(start[1], end[1], i / (samples - 1)), _lerp(start[2], end[2], i / (samples - 1)))
                for i in range(samples)
            ]
            values[nid] = GeoCurve(pts, closed=False)
        elif ntype == "curve_circle":
            r = float(num_fn(node.get("radius", 0.5)))
            samples = int(num_fn(node.get("samples", 24)))
            pts = [(r * math.cos(2.0 * math.pi * i / samples), r * math.sin(2.0 * math.pi * i / samples), 0.0) for i in range(samples)]
            values[nid] = GeoCurve(pts, closed=True)
        elif ntype == "curve_bezier":
            ctrl = [tuple(vec_fn(p, 3)) for p in node["points"]]
            samples = int(num_fn(node.get("samples", 24)))
            closed = bool(node.get("closed", False))
            values[nid] = _eval_bezier_or_spline(ctrl, samples, closed=closed)
        elif ntype == "curve_to_mesh":
            curve = values[node["curve"]]
            profile = values[node["profile"]] if node.get("profile") else None
            r = float(num_fn(node.get("radius", 0.05)))
            seg = int(num_fn(node.get("segments", 12)))
            caps = bool(node.get("caps", True))
            values[nid] = _sweep_curve(curve, r, seg, profile, caps)
        elif ntype == "transform":
            src = values[node["geometry"]]
            at = vec_fn(node.get("at", [0.0, 0.0, 0.0]), 3)
            rot = vec_fn(node.get("rotate", [0.0, 0.0, 0.0]), 3)
            sc = node.get("scale", 1.0)
            scale = vec_fn(sc, 3) if isinstance(sc, list) else (float(num_fn(sc)),) * 3
            values[nid] = _transform_mesh(src, at=at, rotate=rot, scale=scale)
        elif ntype == "subdivide":
            values[nid] = _subdivide_mesh(values[node["geometry"]], int(num_fn(node.get("level", 1))))
        elif ntype == "set_position":
            src = values[node["geometry"]]
            norms = _vertex_normals(src.verts, src.faces)
            off = node.get("offset", [0.0, 0.0, 0.0])
            along_normal = bool(node.get("along_normal", False))
            sel = node.get("selection")
            sel_min = float(num_fn(node["selection_min"])) if "selection_min" in node else 0.5
            sel_max = float(num_fn(node["selection_max"])) if "selection_max" in node else math.inf
            new_verts = []
            for idx, (v, n) in enumerate(zip(src.verts, norms)):
                if sel is not None:
                    sv = eval_field(sel, v, n, idx, num_fn, vec_fn)
                    if not (sel_min <= sv <= sel_max):
                        new_verts.append(v)
                        continue
                if isinstance(off, list):
                    d = vec_fn(off, 3)
                    new_verts.append((v[0] + d[0], v[1] + d[1], v[2] + d[2]))
                else:
                    val = eval_field(off, v, n, idx, num_fn, vec_fn)
                    if along_normal:
                        new_verts.append(_v_add(v, _v_scale(n, val)))
                    else:
                        new_verts.append((v[0], v[1], v[2] + val))
            values[nid] = GeoMesh(new_verts, list(src.faces), list(src.uvs))
        elif ntype == "solidify":
            src = values[node["geometry"]]
            thickness = float(num_fn(node.get("thickness", 0.1)))
            mode = node.get("mode", "z")
            values[nid] = _solidify_mesh(src, thickness, mode=mode)
        elif ntype == "join_geometry":
            values[nid] = _join_meshes([values[ref] for ref in node["geometries"]])
        elif ntype == "array":
            src = values[node["geometry"]]
            cnt = int(num_fn(node.get("count", 2)))
            off = vec_fn(node.get("offset", [1.0, 0.0, 0.0]), 3)
            rot = vec_fn(node.get("rotate", [0.0, 0.0, 0.0]), 3)
            sc = node.get("scale", 1.0)
            step_sc = vec_fn(sc, 3) if isinstance(sc, list) else (float(num_fn(sc)),) * 3
            copies = []
            for i in range(cnt):
                cur_at = (off[0] * i, off[1] * i, off[2] * i)
                cur_rot = (rot[0] * i, rot[1] * i, rot[2] * i)
                cur_sc = (step_sc[0] ** i, step_sc[1] ** i, step_sc[2] ** i)
                copies.append(_transform_mesh(src, at=cur_at, rotate=cur_rot, scale=cur_sc))
            values[nid] = _join_meshes(copies)
        elif ntype == "distribute_points":
            src = values[node["geometry"]]
            cnt = int(num_fn(node.get("count", 16)))
            seed = int(num_fn(node.get("seed", 0)))
            min_d = float(num_fn(node.get("min_distance", 0.0)))
            sel = node.get("selection")
            sel_min = float(num_fn(node["selection_min"])) if "selection_min" in node else 0.5
            sel_max = float(num_fn(node["selection_max"])) if "selection_max" in node else math.inf
            values[nid] = _distribute_points(src, cnt, seed, min_d, sel, sel_min, sel_max, num_fn, vec_fn)
        elif ntype == "mesh_to_points":
            src = values[node["geometry"]]
            mode = node.get("mode", "vertices")
            if mode == "faces":
                pos = []
                nrms = []
                for a, b, c in src.faces:
                    va, vb, vc = src.verts[a], src.verts[b], src.verts[c]
                    pos.append(((va[0] + vb[0] + vc[0]) / 3.0, (va[1] + vb[1] + vc[1]) / 3.0, (va[2] + vb[2] + vc[2]) / 3.0))
                    nrms.append(_v_norm(_v_cross(_v_sub(vb, va), _v_sub(vc, va))))
            else:
                pos = list(src.verts)
                nrms = _vertex_normals(src.verts, src.faces)
            values[nid] = GeoPoints(pos, nrms, [(0.0, 0.0, 0.0) for _ in pos])
        elif ntype == "instance_on_points":
            pts: GeoPoints = values[node["points"]]
            inst: GeoMesh = values[node["instance"]]
            align_normal = bool(node.get("align_normal", False))
            base_rot = vec_fn(node.get("rotate", [0.0, 0.0, 0.0]), 3)
            rz_spec = node.get("rotate_z")
            sc_spec = node.get("scale", 1.0)
            _check_tri_budget(len(pts.positions) * len(inst.faces))
            verts = []
            uvs = []
            faces = []
            for idx, (p, n) in enumerate(zip(pts.positions, pts.normals)):
                if isinstance(sc_spec, list):
                    sc = tuple(vec_fn(sc_spec, 3))
                else:
                    s = eval_field(sc_spec, p, n, idx, num_fn, vec_fn)
                    sc = (s, s, s)
                rz = base_rot[2] + (eval_field(rz_spec, p, n, idx, num_fn, vec_fn) if rz_spec is not None else 0.0)
                q_local = _quat_from_euler_xyz_deg((base_rot[0], base_rot[1], rz))
                q = _quat_mul(_quat_align_z_to(n), q_local) if align_normal else q_local
                offset = len(verts)
                for v in inst.verts:
                    sv = (v[0] * sc[0], v[1] * sc[1], v[2] * sc[2])
                    rv = _quat_rotate(q, sv)
                    verts.append((rv[0] + p[0], rv[1] + p[1], rv[2] + p[2]))
                uvs.extend(inst.uvs)
                neg_det = (sc[0] * sc[1] * sc[2]) < 0.0
                if neg_det:
                    faces.extend((c + offset, b + offset, a + offset) for a, b, c in inst.faces)
                else:
                    faces.extend((a + offset, b + offset, c + offset) for a, b, c in inst.faces)
            values[nid] = GeoMesh(verts, faces, uvs)

    out_mesh: GeoMesh = values[output_id]
    stats = {
        "nodes": len(order),
        "triangles": len(out_mesh.faces),
        "vertices": len(out_mesh.verts),
        "hash": hashlib.sha256(
            f"{len(out_mesh.verts)}:{len(out_mesh.faces)}".encode("utf-8")
        ).hexdigest()[:12],
    }
    return out_mesh.verts, out_mesh.faces, out_mesh.uvs, stats


# ---------------------------------------------------------------------------
# Transactional mutator
# ---------------------------------------------------------------------------

def apply_geo_nodes(doc, data):
    """Add, replace, or delete a `geo_nodes` graph in a `mode: 'solid'` document."""
    require(isinstance(doc, dict) and doc.get("mode") == "solid", "geo_nodes requires mode='solid'")
    require(isinstance(data, dict), "Expected geo_nodes payload dict")
    gid = data.get("id")
    check_id(gid)
    graphs = deepcopy(doc.get("geo_nodes") or {})
    if data.get("delete"):
        require(gid in graphs, f"Unknown geo_nodes graph: {gid}")
        del graphs[gid]
    else:
        entry = {k: deepcopy(v) for k, v in data.items() if k != "id"}
        graphs[gid] = entry
    out = dict(doc)
    if graphs:
        out["geo_nodes"] = graphs
    else:
        out.pop("geo_nodes", None)
    return out
