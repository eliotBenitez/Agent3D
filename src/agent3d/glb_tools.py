"""Pure-Python glTF 2.0 (.glb) parser, writer, geometry inspector, face selector, and OBJ exporter.

Zero Blender / Baku / numpy dependencies. All returned world coordinates use
Agent3D/Bob Z-up convention: gltf_to_zup(x, y, z) = (x, -z, y).
"""

import hashlib
import json
import math
import struct
from copy import deepcopy
from pathlib import Path

_COMP_FMT = {
    5120: ("b", 1),  # BYTE
    5121: ("B", 1),  # UNSIGNED_BYTE
    5122: ("h", 2),  # SHORT
    5123: ("H", 2),  # UNSIGNED_SHORT
    5125: ("I", 4),  # UNSIGNED_INT
    5126: ("f", 4),  # FLOAT
}
_TYPE_N = {
    "SCALAR": 1,
    "VEC2": 2,
    "VEC3": 3,
    "VEC4": 4,
    "MAT4": 16,
}


def gltf_to_zup(x, y, z):
    return (float(x), float(-z), float(y))


def zup_to_gltf(x, y, z):
    return (float(x), float(z), float(-y))


def quat_mul(a, b):
    """Multiply quaternions in (w, x, y, z) order."""
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    )


def quat_norm(q):
    n = math.sqrt(sum(c * c for c in q)) or 1.0
    return tuple(c / n for c in q)


def quat_rotate(q, v):
    """Rotate 3-vector v by unit quaternion q=(w, x, y, z)."""
    w, x, y, z = q
    vx, vy, vz = v
    tx = 2.0 * (y * vz - z * vy)
    ty = 2.0 * (z * vx - x * vz)
    tz = 2.0 * (x * vy - y * vx)
    return (
        vx + w * tx + (y * tz - z * ty),
        vy + w * ty + (z * tx - x * tz),
        vz + w * tz + (x * ty - y * tx),
    )


def quat_gltf_to_zup(q_xyzw):
    """Convert glTF Y-up quat (x, y, z, w) to Agent3D Z-up quat (w, x, y, z)."""
    x, y, z, w = q_xyzw
    # Basis change R: (x, y, z)_gltf -> (x, -z, y)_zup
    return quat_norm((w, x, -z, y))


def quat_zup_to_gltf(q_wxyz):
    """Convert Agent3D Z-up quat (w, x, y, z) to glTF Y-up quat (x, y, z, w)."""
    w, x, y, z = q_wxyz
    # Inverse basis change: (x, y, z)_zup -> (x, z, -y)_gltf
    qn = quat_norm((x, z, -y, w))
    return [qn[0], qn[1], qn[2], qn[3]]


def read_glb(path_or_bytes, *, mapped=False):
    """Return a zero-copy, file-backed BIN view when mapped=True for a path."""
    if isinstance(path_or_bytes, (bytes, bytearray)):
        raw = path_or_bytes
    elif mapped:
        import mmap

        with Path(path_or_bytes).open("rb") as stream:
            if stream.seek(0, 2) < 20:
                raise ValueError("Invalid GLB header")
            raw = memoryview(mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ))
    else:
        raw = Path(path_or_bytes).read_bytes()
    if len(raw) < 20 or raw[:4] != b"glTF":
        raise ValueError("Invalid GLB header")
    magic, ver, total = struct.unpack_from("<4sII", raw, 0)
    if ver != 2 or total > len(raw):
        raise ValueError("Unsupported or truncated GLB")
    pos = 12
    gltf = None
    bin_bytes = b""
    while pos + 8 <= total:
        clen, ctype = struct.unpack_from("<I4s", raw, pos)
        pos += 8
        chunk = raw[pos : pos + clen]
        pos += clen
        if ctype == b"JSON":
            gltf = json.loads(bytes(chunk).decode("utf-8"))
        elif ctype == b"BIN\x00":
            bin_bytes = chunk if mapped else bytes(chunk)
    if gltf is None:
        raise ValueError("GLB missing JSON chunk")
    return gltf, bin_bytes


def write_glb(gltf, bin_bytes=b"", out_path=None):
    j_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    j_pad = (4 - (len(j_bytes) % 4)) % 4
    j_bytes += b" " * j_pad
    b_bytes = bytes(bin_bytes)
    b_pad = (4 - (len(b_bytes) % 4)) % 4
    b_bytes += b"\x00" * b_pad
    has_bin = len(b_bytes) > 0
    total = 12 + 8 + len(j_bytes) + ((8 + len(b_bytes)) if has_bin else 0)
    parts = [
        struct.pack("<4sII", b"glTF", 2, total),
        struct.pack("<I4s", len(j_bytes), b"JSON"),
        j_bytes,
    ]
    if has_bin:
        parts.append(struct.pack("<I4s", len(b_bytes), b"BIN\x00"))
        parts.append(b_bytes)
    blob = b"".join(parts)
    if out_path is not None:
        Path(out_path).write_bytes(blob)
    return blob


def read_accessor(gltf, bin_bytes, acc_idx):
    accessors = gltf.get("accessors") or []
    bviews = gltf.get("bufferViews") or []
    if type(acc_idx) is not int or not (0 <= acc_idx < len(accessors)):
        raise ValueError(f"Invalid accessor index: {acc_idx}")
    acc = accessors[acc_idx]
    bv_idx = acc.get("bufferView")
    if type(bv_idx) is not int or not (0 <= bv_idx < len(bviews)):
        raise ValueError(f"Invalid bufferView index: {bv_idx}")
    ctype = acc.get("componentType")
    atype = acc.get("type")
    if ctype not in _COMP_FMT or atype not in _TYPE_N:
        raise ValueError(f"Unsupported accessor format: {ctype}/{atype}")
    bv = bviews[bv_idx]
    fmt_c, sz = _COMP_FMT[ctype]
    n_comp = _TYPE_N[atype]
    count = acc.get("count", 0)
    if type(count) is not int or not (0 <= count <= 12_000_000):
        raise ValueError(f"Accessor count out of bounds: {count}")
    base = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    item_sz = sz * n_comp
    stride = bv.get("byteStride") or item_sz
    if base < 0 or stride < item_sz:
        raise ValueError("Invalid accessor offset or stride")
    if count > 0 and base + (count - 1) * stride + item_sz > len(bin_bytes):
        raise ValueError("Accessor out of buffer bounds")
    fmt = "<" + fmt_c * n_comp
    out = []
    if stride == item_sz and count > 0:
        if n_comp == 1:
            return list(struct.unpack_from(f"<{count}{fmt_c}", bin_bytes, base))
        flat = struct.unpack_from(f"<{count * n_comp}{fmt_c}", bin_bytes, base)
        return [flat[i * n_comp : (i + 1) * n_comp] for i in range(count)]
    for i in range(count):
        vals = struct.unpack_from(fmt, bin_bytes, base + i * stride)
        out.append(vals[0] if n_comp == 1 else vals)
    return out


def _mat4_mul(a, b):
    # Column-major 4x4
    res = [0.0] * 16
    for col in range(4):
        for row in range(4):
            res[col * 4 + row] = sum(a[k * 4 + row] * b[col * 4 + k] for k in range(4))
    return res


def _node_local_mat4(node):
    if "matrix" in node:
        return list(node["matrix"])
    tx, ty, tz = node.get("translation", (0.0, 0.0, 0.0))
    qx, qy, qz, qw = node.get("rotation", (0.0, 0.0, 0.0, 1.0))
    sx, sy, sz = node.get("scale", (1.0, 1.0, 1.0))
    xx, yy, zz = qx * qx, qy * qy, qz * qz
    xy, xz, yz = qx * qy, qx * qz, qy * qz
    wx, wy, wz = qw * qx, qw * qy, qw * qz
    return [
        (1 - 2 * (yy + zz)) * sx, (2 * (xy + wz)) * sx, (2 * (xz - wy)) * sx, 0.0,
        (2 * (xy - wz)) * sy, (1 - 2 * (xx + zz)) * sy, (2 * (yz + wx)) * sy, 0.0,
        (2 * (xz + wy)) * sz, (2 * (yz - wx)) * sz, (1 - 2 * (xx + yy)) * sz, 0.0,
        tx, ty, tz, 1.0,
    ]


def _mat4_apply(m, v):
    x, y, z = v
    return (
        m[0] * x + m[4] * y + m[8] * z + m[12],
        m[1] * x + m[5] * y + m[9] * z + m[13],
        m[2] * x + m[6] * y + m[10] * z + m[14],
    )


def _world_matrices(gltf):
    nodes = gltf.get("nodes") or []
    n_nodes = len(nodes)
    parents = {}
    for i, n in enumerate(nodes):
        for c in n.get("children") or []:
            if type(c) is not int or not (0 <= c < n_nodes):
                raise ValueError(f"Invalid glTF child node index: {c}")
            parents[c] = i
    cache = {}
    visiting = set()

    def get_m(idx):
        if idx in cache:
            return cache[idx]
        if idx in visiting:
            raise ValueError("Cyclic glTF node hierarchy")
        visiting.add(idx)
        lm = _node_local_mat4(nodes[idx])
        if idx in parents:
            wm = _mat4_mul(get_m(parents[idx]), lm)
        else:
            wm = lm
        visiting.remove(idx)
        cache[idx] = wm
        return wm

    return [get_m(i) for i in range(n_nodes)]


def _decompose_mat4_trs_zup(m):
    t = gltf_to_zup(m[12], m[13], m[14])
    sx = math.sqrt(m[0] ** 2 + m[1] ** 2 + m[2] ** 2) or 1.0
    sy = math.sqrt(m[4] ** 2 + m[5] ** 2 + m[6] ** 2) or 1.0
    sz = math.sqrt(m[8] ** 2 + m[9] ** 2 + m[10] ** 2) or 1.0
    # Normalized 3x3 rotation matrix in glTF Y-up
    r00, r10, r20 = m[0] / sx, m[1] / sx, m[2] / sx
    r01, r11, r21 = m[4] / sy, m[5] / sy, m[6] / sy
    r02, r12, r22 = m[8] / sz, m[9] / sz, m[10] / sz
    tr = r00 + r11 + r22
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        qw = 0.25 * s
        qx = (r21 - r12) / s
        qy = (r02 - r20) / s
        qz = (r10 - r01) / s
    elif r00 > r11 and r00 > r22:
        s = math.sqrt(1.0 + r00 - r11 - r22) * 2
        qw = (r21 - r12) / s
        qx = 0.25 * s
        qy = (r01 + r10) / s
        qz = (r02 + r20) / s
    elif r11 > r22:
        s = math.sqrt(1.0 + r11 - r00 - r22) * 2
        qw = (r02 - r20) / s
        qx = (r01 + r10) / s
        qy = 0.25 * s
        qz = (r12 + r21) / s
    else:
        s = math.sqrt(1.0 + r22 - r00 - r11) * 2
        qw = (r10 - r01) / s
        qx = (r02 + r20) / s
        qy = (r12 + r21) / s
        qz = 0.25 * s
    # Scale mapped to Z-up: (sx, sz, sy)
    return list(t), list(quat_gltf_to_zup((qx, qy, qz, qw))), [sx, sz, sy]


def linear_to_srgb_hex(rgba):
    def ch(v):
        v = max(0.0, min(1.0, float(v)))
        s = v * 12.92 if v <= 0.0031308 else 1.055 * (v ** (1.0 / 2.4)) - 0.055
        return max(0, min(255, round(s * 255)))

    return f"#{ch(rgba[0]):02x}{ch(rgba[1]):02x}{ch(rgba[2]):02x}"


def extract_mesh_zup(gltf, bin_bytes, node_idx, wm=None):
    """Extract a node's merged mesh in world Z-up coordinates + material metadata."""
    node = gltf["nodes"][node_idx]
    mesh = gltf["meshes"][node["mesh"]]
    if wm is None:
        wm = _world_matrices(gltf)[node_idx]
    local_verts = []
    world_verts = []
    faces = []
    uvs = []
    has_uv = False
    mat_idx = None
    shape_keys = list((mesh.get("extras") or {}).get("targetNames") or [])
    for prim in mesh.get("primitives") or []:
        attrs = prim.get("attributes") or {}
        if "POSITION" not in attrs:
            continue
        off = len(world_verts)
        pos_data = read_accessor(gltf, bin_bytes, attrs["POSITION"])
        for p in pos_data:
            local_verts.append(gltf_to_zup(*p))
            wp = _mat4_apply(wm, p)
            world_verts.append(gltf_to_zup(*wp))
        if "TEXCOORD_0" in attrs:
            has_uv = True
            uvs.extend(read_accessor(gltf, bin_bytes, attrs["TEXCOORD_0"]))
        else:
            uvs.extend([(0.0, 0.0)] * len(pos_data))
        if "indices" in prim:
            inds = read_accessor(gltf, bin_bytes, prim["indices"])
            for k in range(0, len(inds) - 2, 3):
                faces.append((off + inds[k], off + inds[k + 1], off + inds[k + 2]))
        else:
            for k in range(0, len(pos_data) - 2, 3):
                faces.append((off + k, off + k + 1, off + k + 2))
        if mat_idx is None and "material" in prim:
            mat_idx = prim["material"]
        if not shape_keys and prim.get("targets"):
            shape_keys = [f"Key_{i}" for i in range(len(prim["targets"]))]

    mat_info = {"name": "", "rgba": [0.7, 0.7, 0.7, 1.0], "metallic": 0.0, "roughness": 0.5, "emissive": None, "emission": 0.0, "transmission": 0.0, "clearcoat": 0.0, "ior": 1.5}
    if mat_idx is not None and mat_idx < len(gltf.get("materials") or []):
        m = gltf["materials"][mat_idx]
        pbr = m.get("pbrMetallicRoughness") or {}
        exts = m.get("extensions") or {}
        mat_info["name"] = m.get("name", "")
        mat_info["rgba"] = list(pbr.get("baseColorFactor", [0.7, 0.7, 0.7, 1.0]))
        mat_info["metallic"] = float(pbr.get("metallicFactor", 0.0))
        mat_info["roughness"] = float(pbr.get("roughnessFactor", 0.5))
        ef = m.get("emissiveFactor")
        if ef and any(c > 1e-4 for c in ef):
            mat_info["emissive"] = linear_to_srgb_hex(ef)
            es = (exts.get("KHR_materials_emissive_strength") or {}).get("emissiveStrength", 1.0)
            mat_info["emission"] = float(es)
        if "KHR_materials_transmission" in exts:
            mat_info["transmission"] = float(exts["KHR_materials_transmission"].get("transmissionFactor", 0.0))
        if "KHR_materials_clearcoat" in exts:
            mat_info["clearcoat"] = float(exts["KHR_materials_clearcoat"].get("clearcoatFactor", 0.0))
        if "KHR_materials_ior" in exts:
            mat_info["ior"] = float(exts["KHR_materials_ior"].get("ior", 1.5))
    extras = dict(node.get("extras") or {})
    origin, q, scale = _decompose_mat4_trs_zup(wm)
    return {
        "name": node.get("name", f"node_{node_idx}"),
        "local_verts": local_verts,
        "verts": world_verts,
        "faces": faces,
        "uvs": uvs if has_uv else [],
        "mat": mat_info,
        "extras": extras,
        "origin": origin,
        "q": q,
        "scale": scale,
        "shape_keys": shape_keys,
    }


def _weld_mesh(verts, faces, tol=1e-6):
    inv = 1.0 / tol
    key_map = {}
    remap = []
    wverts = []
    for v in verts:
        k = (round(v[0] * inv), round(v[1] * inv), round(v[2] * inv))
        idx = key_map.get(k)
        if idx is None:
            idx = len(wverts)
            key_map[k] = idx
            wverts.append(v)
        remap.append(idx)
    wfaces = []
    for a, b, c in faces:
        ra, rb, rc = remap[a], remap[b], remap[c]
        if ra != rb and rb != rc and rc != ra:
            wfaces.append((ra, rb, rc))
    return wverts, wfaces


def _topology_stats(verts, faces):
    wverts, wfaces = _weld_mesh(verts, faces, tol=1e-5)
    if not wfaces:
        return True, 0, 0, 0.0, 0.0
    directed = {}
    undirected = {}
    adj = {}
    area = 0.0
    vol = 0.0
    for a, b, c in wfaces:
        for u, v in ((a, b), (b, c), (c, a)):
            directed[(u, v)] = directed.get((u, v), 0) + 1
            ek = (u, v) if u < v else (v, u)
            undirected[ek] = undirected.get(ek, 0) + 1
            adj.setdefault(u, set()).add(v)
            adj.setdefault(v, set()).add(u)
        ax, ay, az = wverts[a]
        bx, by, bz = wverts[b]
        cx, cy, cz = wverts[c]
        ux, uy, uz = bx - ax, by - ay, bz - az
        vx, vy, vz = cx - ax, cy - ay, cz - az
        nx = uy * vz - uz * vy
        ny = uz * vx - ux * vz
        nz = ux * vy - uy * vx
        area += 0.5 * math.sqrt(nx * nx + ny * ny + nz * nz)
        vol += (
            ax * (by * cz - bz * cy)
            + ay * (bz * cx - bx * cz)
            + az * (bx * cy - by * cx)
        ) / 6.0
    is_open = any(cnt != 2 for cnt in undirected.values()) or any(
        directed.get((v, u), 0) != 1 for (u, v), c in directed.items() if c == 1
    )
    if not is_open and any(c != 1 for c in directed.values()):
        is_open = True
    # Connected components
    used_verts = set(adj.keys())
    pending = set(used_verts)
    comps = 0
    while pending:
        comps += 1
        stack = [pending.pop()]
        while stack:
            cur = stack.pop()
            for nb in adj.get(cur, ()):
                if nb in pending:
                    pending.remove(nb)
                    stack.append(nb)
    genus = comps - (len(used_verts) - len(undirected) + len(wfaces)) // 2
    return is_open, comps, genus, vol, area


def _tri_aabb(verts, tri):
    a, b, c = verts[tri[0]], verts[tri[1]], verts[tri[2]]
    eps = 1e-6
    return (
        min(a[0], b[0], c[0]) - eps, max(a[0], b[0], c[0]) + eps,
        min(a[1], b[1], c[1]) - eps, max(a[1], b[1], c[1]) + eps,
        min(a[2], b[2], c[2]) - eps, max(a[2], b[2], c[2]) + eps,
    )


def _aabb_overlap(a, b):
    return (
        a[0] <= b[1] and a[1] >= b[0]
        and a[2] <= b[3] and a[3] >= b[2]
        and a[4] <= b[5] and a[5] >= b[4]
    )


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _cross(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _seg_tri_intersect(p0, p1, a, b, c, eps=1e-7):
    d = _sub(p1, p0)
    e1 = _sub(b, a)
    e2 = _sub(c, a)
    h = _cross(d, e2)
    det = _dot(e1, h)
    if abs(det) < 1e-12:
        return False
    inv_det = 1.0 / det
    s = _sub(p0, a)
    u = inv_det * _dot(s, h)
    if u < -eps or u > 1.0 + eps:
        return False
    q = _cross(s, e1)
    v = inv_det * _dot(d, q)
    if v < -eps or u + v > 1.0 + eps:
        return False
    t = inv_det * _dot(e2, q)
    return -eps <= t <= 1.0 + eps


def _cross2(o, a, b):
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def _point_in_tri_2d(p, a, b, c, eps=1e-7):
    c1 = _cross2(a, b, p)
    c2 = _cross2(b, c, p)
    c3 = _cross2(c, a, p)
    has_neg = (c1 < -eps) or (c2 < -eps) or (c3 < -eps)
    has_pos = (c1 > eps) or (c2 > eps) or (c3 > eps)
    return not (has_neg and has_pos)


def _on_seg_2d(a, b, p, eps=1e-7):
    return (
        min(a[0], b[0]) - eps <= p[0] <= max(a[0], b[0]) + eps
        and min(a[1], b[1]) - eps <= p[1] <= max(a[1], b[1]) + eps
    )


def _seg_intersect_2d(a, b, c, d, eps=1e-7):
    o1 = _cross2(a, b, c)
    o2 = _cross2(a, b, d)
    o3 = _cross2(c, d, a)
    o4 = _cross2(c, d, b)
    if ((o1 > eps and o2 < -eps) or (o1 < -eps and o2 > eps)) and (
        (o3 > eps and o4 < -eps) or (o3 < -eps and o4 > eps)
    ):
        return True
    if abs(o1) <= eps and _on_seg_2d(a, b, c, eps):
        return True
    if abs(o2) <= eps and _on_seg_2d(a, b, d, eps):
        return True
    if abs(o3) <= eps and _on_seg_2d(c, d, a, eps):
        return True
    if abs(o4) <= eps and _on_seg_2d(c, d, b, eps):
        return True
    return False


def _coplanar_tri_overlap(a0, a1, a2, b0, b1, b2, normal):
    ax, ay, az = abs(normal[0]), abs(normal[1]), abs(normal[2])
    if ax >= ay and ax >= az:
        proj = lambda p: (p[1], p[2])
    elif ay >= az:
        proj = lambda p: (p[0], p[2])
    else:
        proj = lambda p: (p[0], p[1])
    pa = (proj(a0), proj(a1), proj(a2))
    pb = (proj(b0), proj(b1), proj(b2))
    for p in pa:
        if _point_in_tri_2d(p, pb[0], pb[1], pb[2]):
            return True
    for p in pb:
        if _point_in_tri_2d(p, pa[0], pa[1], pa[2]):
            return True
    for i in range(3):
        for j in range(3):
            if _seg_intersect_2d(pa[i], pa[(i + 1) % 3], pb[j], pb[(j + 1) % 3]):
                return True
    return False


def _tri_tri_overlap(va, ta, vb, tb):
    a0, a1, a2 = va[ta[0]], va[ta[1]], va[ta[2]]
    b0, b1, b2 = vb[tb[0]], vb[tb[1]], vb[tb[2]]
    na = _cross(_sub(a1, a0), _sub(a2, a0))
    na_len2 = _dot(na, na)
    if na_len2 > 1e-18:
        ds = [_dot(na, _sub(p, a0)) for p in (b0, b1, b2)]
        eps_p = 1e-6 * math.sqrt(na_len2)
        if (ds[0] > eps_p and ds[1] > eps_p and ds[2] > eps_p) or (
            ds[0] < -eps_p and ds[1] < -eps_p and ds[2] < -eps_p
        ):
            return False
        if abs(ds[0]) <= eps_p and abs(ds[1]) <= eps_p and abs(ds[2]) <= eps_p:
            return _coplanar_tri_overlap(a0, a1, a2, b0, b1, b2, na)
    nb = _cross(_sub(b1, b0), _sub(b2, b0))
    nb_len2 = _dot(nb, nb)
    if nb_len2 > 1e-18:
        ds = [_dot(nb, _sub(p, b0)) for p in (a0, a1, a2)]
        eps_p = 1e-6 * math.sqrt(nb_len2)
        if (ds[0] > eps_p and ds[1] > eps_p and ds[2] > eps_p) or (
            ds[0] < -eps_p and ds[1] < -eps_p and ds[2] < -eps_p
        ):
            return False
        if abs(ds[0]) <= eps_p and abs(ds[1]) <= eps_p and abs(ds[2]) <= eps_p:
            return _coplanar_tri_overlap(a0, a1, a2, b0, b1, b2, nb)
    for p0, p1 in ((a0, a1), (a1, a2), (a2, a0)):
        if _seg_tri_intersect(p0, p1, b0, b1, b2):
            return True
    for p0, p1 in ((b0, b1), (b1, b2), (b2, b0)):
        if _seg_tri_intersect(p0, p1, a0, a1, a2):
            return True
    return False


def _meshes_overlap(va, fa, ba, vb, fb, bb):
    if not _aabb_overlap(ba, bb):
        return False
    cand_a = [(ta, ab) for ta in fa if _aabb_overlap(ab := _tri_aabb(va, ta), bb)]
    if not cand_a:
        return False
    cand_b = [(tb, ab) for tb in fb if _aabb_overlap(ab := _tri_aabb(vb, tb), ba)]
    if not cand_b:
        return False
    if len(cand_a) * len(cand_b) <= 256:
        for ta, aa in cand_a:
            for tb, ab in cand_b:
                if _aabb_overlap(aa, ab) and _tri_tri_overlap(va, ta, vb, tb):
                    return True
        return False
    # Uniform 8x8x8 spatial grid over intersection AABB
    n_g = 8
    ix0, ix1 = max(ba[0], bb[0]), min(ba[1], bb[1])
    iy0, iy1 = max(ba[2], bb[2]), min(ba[3], bb[3])
    iz0, iz1 = max(ba[4], bb[4]), min(ba[5], bb[5])
    dx = max(ix1 - ix0, 1e-6)
    dy = max(iy1 - iy0, 1e-6)
    dz = max(iz1 - iz0, 1e-6)

    def cell_range(aabb):
        cx0 = max(0, min(n_g - 1, int((aabb[0] - ix0) / dx * n_g)))
        cx1 = max(0, min(n_g - 1, int((aabb[1] - ix0) / dx * n_g)))
        cy0 = max(0, min(n_g - 1, int((aabb[2] - iy0) / dy * n_g)))
        cy1 = max(0, min(n_g - 1, int((aabb[3] - iy0) / dy * n_g)))
        cz0 = max(0, min(n_g - 1, int((aabb[4] - iz0) / dz * n_g)))
        cz1 = max(0, min(n_g - 1, int((aabb[5] - iz0) / dz * n_g)))
        return cx0, cx1, cy0, cy1, cz0, cz1

    grid = {}
    for bi, (_, ab) in enumerate(cand_b):
        cx0, cx1, cy0, cy1, cz0, cz1 = cell_range(ab)
        for cx in range(cx0, cx1 + 1):
            for cy in range(cy0, cy1 + 1):
                for cz in range(cz0, cz1 + 1):
                    grid.setdefault((cx, cy, cz), []).append(bi)
    for ta, aa in cand_a:
        cx0, cx1, cy0, cy1, cz0, cz1 = cell_range(aa)
        seen = set()
        for cx in range(cx0, cx1 + 1):
            for cy in range(cy0, cy1 + 1):
                for cz in range(cz0, cz1 + 1):
                    for bi in grid.get((cx, cy, cz), ()):
                        if bi in seen:
                            continue
                        seen.add(bi)
                        tb, ab = cand_b[bi]
                        if _aabb_overlap(aa, ab) and _tri_tri_overlap(va, ta, vb, tb):
                            return True
    return False


def inspect_glb(glb_path, solid=True):
    """Pure-Python replacement for check_solid.py (solid=True) and inspect_scene.py (solid=False)."""
    gltf, bin_bytes = read_glb(glb_path)
    wms = _world_matrices(gltf)
    nodes = gltf.get("nodes") or []
    result = {}
    mesh_data = {}

    if not solid:
        for ni, node in enumerate(nodes):
            if "mesh" not in node:
                continue
            info = extract_mesh_zup(gltf, bin_bytes, ni, wms[ni])
            name = info["name"]
            verts = info["verts"]
            xs, ys, zs = zip(*verts)
            m = info["mat"]
            materials = [
                [
                    m["name"],
                    m["rgba"],
                    [[m["name"] or "BSDF", m["rgba"], m["roughness"]]],
                ]
            ] if m["name"] or m["rgba"] else []
            topology = [list(f) for f in info["faces"]]
            mesh_hash = hashlib.sha256(
                json.dumps([topology, [list(v) for v in info["local_verts"]]]).encode()
            ).hexdigest()
            result[name] = {
                "identity": [info["extras"].get("agent_id"), info["extras"].get("supported_by")],
                "points": [list(v) for v in verts],
                "materials": materials,
                "mesh": mesh_hash,
                "bounds": [[min(xs), min(ys), min(zs)], [max(xs), max(ys), max(zs)]],
            }
        return result

    _inspect_mesh_cache = {}
    for ni, node in enumerate(nodes):
        if "mesh" not in node:
            continue
        name = node.get("name", "")
        if not name.startswith("p_"):
            continue
        mi = node["mesh"]
        info = extract_mesh_zup(gltf, bin_bytes, ni, wms[ni])
        verts = info["verts"]
        faces = info["faces"]
        if not faces:
            raise ValueError(name + " has no faces")
        allow_open = bool(info["extras"].get("a3d_open"))
        cached = _inspect_mesh_cache.get(mi)
        if cached is None:
            is_open, comps, genus, vol, area = _topology_stats(verts, faces)
            if not allow_open and is_open:
                raise ValueError(name + " not an oriented closed mesh")
            _inspect_mesh_cache[mi] = (is_open, comps, genus, vol, area)
        else:
            is_open, comps, genus, vol, area = cached
        xs, ys, zs = zip(*verts)
        aabb = (min(xs), max(xs), min(ys), max(ys), min(zs), max(zs))
        mesh_data[name] = (verts, faces, aabb)
        result[name] = {
            "bounds": [[aabb[0], aabb[2], aabb[4]], [aabb[1], aabb[3], aabb[5]]],
            "origin": info["origin"],
            "q": info["q"],
            "scale": info["scale"],
            "volume": vol,
            "area": area,
            "genus": genus,
            "components": comps,
            "faces": len(faces),
            "open": allow_open,
            "uv_layers": ["UVMap"] if info["uvs"] else [],
            "shape_keys": info["shape_keys"],
            **({"modifiers": info["extras"]["modifierHistory"]} if "modifierHistory" in info["extras"] else {}),
            "material": info["mat"]["name"],
        }

    names = list(result.keys())
    hits_map = {n: [] for n in names}
    if len(nodes) > 250:
        for nm in result:
            result[nm]["surface_hits"] = []
        return result
    for i in range(len(names)):
        na = names[i]
        va, fa, ba = mesh_data[na]
        for j in range(i + 1, len(names)):
            nb = names[j]
            vb, fb, bb = mesh_data[nb]
            if _meshes_overlap(va, fa, ba, vb, fb, bb):
                hits_map[na].append(nb[2:])
                hits_map[nb].append(na[2:])
    for n in names:
        result[n]["surface_hits"] = hits_map[n]

    result["_animation"] = {
        "actions": sorted(
            {a.get("name", f"Action_{i}") for i, a in enumerate(gltf.get("animations") or [])}
        ),
        "armatures": {
            f"Armature_{i}": len(s.get("joints") or [])
            for i, s in enumerate(gltf.get("skins") or [])
        },
    }
    return result


def select_faces(glb_path, args):
    """Pure-Python replacement for faces.py."""
    gltf, bin_bytes = read_glb(glb_path)
    wms = _world_matrices(gltf)
    target = "p_" + args["id"]
    found = None
    for ni, node in enumerate(gltf.get("nodes") or []):
        if "mesh" in node and node.get("name") == target:
            found = extract_mesh_zup(gltf, bin_bytes, ni, wms[ni])
            break
    if found is None:
        raise ValueError(f"Missing object {target}")
    axis = {
        "top": (0.0, 0.0, 1.0),
        "bottom": (0.0, 0.0, -1.0),
        "left": (-1.0, 0.0, 0.0),
        "right": (1.0, 0.0, 0.0),
        "front": (0.0, -1.0, 0.0),
        "back": (0.0, 1.0, 0.0),
    }[args["side"]]
    cos_thr = math.cos(math.radians(float(args.get("degrees", 1))))
    verts = found["verts"]
    faces = found["faces"]
    hits = []
    areas = {}
    for fi, (a, b, c) in enumerate(faces):
        pa, pb, pc = verts[a], verts[b], verts[c]
        n = _cross(_sub(pb, pa), _sub(pc, pa))
        ln = math.sqrt(_dot(n, n))
        if ln < 1e-12:
            continue
        nu = (n[0] / ln, n[1] / ln, n[2] / ln)
        if _dot(nu, axis) >= cos_thr:
            hits.append(fi)
            areas[fi] = 0.5 * ln
    if hits and args.get("outer"):
        extreme = max(_dot(v, axis) for v in verts)
        hits = [
            fi
            for fi in hits
            if all(abs(_dot(verts[vi], axis) - extreme) < 1e-4 for vi in faces[fi])
        ]
    return {
        "count": len(hits),
        "area_m2": sum(areas[fi] for fi in hits),
        "indices": hits[:128],
        "truncated": len(hits) > 128,
    }


def _export_glb_tex_to_png(gltf, bin_bytes, tex_idx, dest_path, channel=None):
    """Extract an embedded glTF texture to a PNG file for Bob path tracing."""
    import base64
    from io import BytesIO

    textures = gltf.get("textures") or []
    images = gltf.get("images") or []
    if not isinstance(tex_idx, int) or not (0 <= tex_idx < len(textures)):
        return None
    img_idx = textures[tex_idx].get("source")
    if not isinstance(img_idx, int) or not (0 <= img_idx < len(images)):
        return None
    img = images[img_idx]
    mime = str(img.get("mimeType") or "").lower()
    raw = None
    if "bufferView" in img:
        bvs = gltf.get("bufferViews") or []
        bv_idx = img["bufferView"]
        if not isinstance(bv_idx, int) or not (0 <= bv_idx < len(bvs)):
            return None
        bv = bvs[bv_idx]
        off = int(bv.get("byteOffset", 0))
        ln = int(bv.get("byteLength", 0))
        if off < 0 or ln <= 0 or off + ln > len(bin_bytes):
            return None
        raw = bytes(bin_bytes[off : off + ln])
    elif isinstance(img.get("uri"), str) and img["uri"].strip().startswith("data:"):
        uri = img["uri"].strip()
        if ";base64," not in uri:
            return None
        header, b64 = uri.split(";base64,", 1)
        mime = header[5:].split(";", 1)[0].lower() or mime
        try:
            raw = base64.b64decode(b64, validate=True)
        except ValueError:
            return None
    if not raw:
        return None

    dest_path = Path(dest_path)
    if channel is not None:
        from PIL import Image

        with Image.open(BytesIO(raw)) as im:
            ch = im.convert("RGB").split()[channel]
            ch.save(dest_path, format="PNG")
    elif mime == "image/png" and raw[:4] == b"\x89PNG":
        dest_path.write_bytes(raw)
    else:
        from PIL import Image

        with Image.open(BytesIO(raw)) as im:
            im.save(dest_path, format="PNG")
    return str(dest_path)


def export_glb_to_obj_dir(glb_path, out_dir, prefix=None):
    """Export mesh nodes from GLB to individual Z-up OBJ files with sanitized identifiers."""
    from agent3d.scene_common import sanitize_ident

    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    gltf, bin_bytes = read_glb(glb_path)
    wms = _world_matrices(gltf)
    meshes = gltf.get("meshes") or []
    mats = gltf.get("materials") or []
    meta = {}
    all_pts = []
    for ni, node in enumerate(gltf.get("nodes") or []):
        if "mesh" not in node:
            continue
        raw_nm = node.get("name", f"m_{ni}")
        if prefix and not raw_nm.startswith(prefix):
            continue
        info = extract_mesh_zup(gltf, bin_bytes, ni, wms[ni])
        verts = info["verts"]
        faces = info["faces"]
        if not verts or not faces:
            continue
        safe_nm = sanitize_ident(raw_nm, f"obj_{ni}")
        if safe_nm in meta:
            safe_nm = f"{safe_nm[:40]}_{ni}"
        obj_path = (out_dir / f"{safe_nm}.obj").resolve()
        if obj_path.parent != out_dir:
            raise ValueError("Unsafe OBJ export path")
        lines = [f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}" for v in verts]
        has_uv = bool(info["uvs"])
        if has_uv:
            lines.extend(f"vt {uv[0]:.6f} {uv[1]:.6f}" for uv in info["uvs"])
            lines.extend(f"f {a+1}/{a+1} {b+1}/{b+1} {c+1}/{c+1}" for a, b, c in faces)
        else:
            lines.extend(f"f {a+1} {b+1} {c+1}" for a, b, c in faces)
        obj_path.write_text("\n".join(lines) + "\n")
        xs, ys, zs = zip(*verts)
        all_pts.extend(verts)
        m = info["mat"]
        entry = {
            "obj": str(obj_path),
            "node_name": raw_nm,
            "color": linear_to_srgb_hex(m["rgba"]),
            "metallic": m["metallic"],
            "roughness": m["roughness"],
            "transmission": m["transmission"],
            "clearcoat": m["clearcoat"],
            "ior": m["ior"],
            "emissive": m["emissive"],
            "emission": m["emission"],
            "bounds": [[min(xs), min(ys), min(zs)], [max(xs), max(ys), max(zs)]],
            "node_idx": ni,
        }
        mi = node.get("mesh")
        if isinstance(mi, int) and 0 <= mi < len(meshes):
            prims = meshes[mi].get("primitives") or []
            mat_idx = prims[0].get("material") if prims else None
            if isinstance(mat_idx, int) and 0 <= mat_idx < len(mats):
                gmat = mats[mat_idx]
                pbr = gmat.get("pbrMetallicRoughness") or {}
                bc_tex = pbr.get("baseColorTexture")
                if isinstance(bc_tex, dict) and "index" in bc_tex:
                    tex_path = _export_glb_tex_to_png(
                        gltf, bin_bytes, bc_tex["index"], out_dir / f"{safe_nm}_albedo.png"
                    )
                    if tex_path:
                        entry["texture"] = tex_path
                nrm_tex = gmat.get("normalTexture")
                if isinstance(nrm_tex, dict) and "index" in nrm_tex:
                    nrm_path = _export_glb_tex_to_png(
                        gltf, bin_bytes, nrm_tex["index"], out_dir / f"{safe_nm}_normal.png"
                    )
                    if nrm_path:
                        entry["normal_tex"] = nrm_path
                mr_tex = pbr.get("metallicRoughnessTexture")
                if isinstance(mr_tex, dict) and "index" in mr_tex:
                    mr_path = _export_glb_tex_to_png(
                        gltf,
                        bin_bytes,
                        mr_tex["index"],
                        out_dir / f"{safe_nm}_rough.png",
                        channel=1,
                    )
                    if mr_path:
                        entry["rough_tex"] = mr_path
        meta[safe_nm] = entry
    return meta, all_pts, gltf, bin_bytes


def _compute_vertex_normals(verts, faces):
    acc = [[0.0, 0.0, 0.0] for _ in range(len(verts))]
    for a, b, c in faces:
        n = _cross(_sub(verts[b], verts[a]), _sub(verts[c], verts[a]))
        for idx in (a, b, c):
            acc[idx][0] += n[0]
            acc[idx][1] += n[1]
            acc[idx][2] += n[2]
    out = []
    for nx, ny, nz in acc:
        ln = math.sqrt(nx * nx + ny * ny + nz * nz)
        out.append((nx / ln, ny / ln, nz / ln) if ln > 1e-12 else (0.0, 0.0, 1.0))
    return out


def write_scene_glb(objs_list, out_glb, extra_gltf=None, extra_bin=b"", preserve_anims=None):
    """Serialize mesh objects (plus optional extra glTF nodes & preserved animations) to GLB 2.0."""
    gltf = {
        "asset": {"version": "2.0", "generator": "Agent3D"},
        "scene": 0,
        "scenes": [{"nodes": []}],
        "nodes": [],
        "meshes": [],
        "materials": [],
        "accessors": [],
        "bufferViews": [],
        "buffers": [{"byteLength": 0}],
    }
    animations = []
    images = []
    textures = []
    samplers = []
    node_idx_by_name = {}
    proto_mesh_idx = {}  # optional prototype key -> glTF mesh index for shared instancing
    _img_by_hash = {}  # sha256(bytes) -> global image index
    _tex_by_key = {}  # (source_idx, canonical sampler tuple) -> global texture index
    buf = bytearray()

    def pad4():
        rem = len(buf) % 4
        if rem:
            buf.extend(b"\x00" * (4 - rem))

    def add_bv(raw, target=None):
        pad4()
        off = len(buf)
        buf.extend(raw)
        bv = {"buffer": 0, "byteOffset": off, "byteLength": len(raw)}
        if target is not None:
            bv["target"] = target
        idx = len(gltf["bufferViews"])
        gltf["bufferViews"].append(bv)
        return idx

    def add_vec3_acc(pts, include_minmax=True, target=34962):
        flat = []
        for x, y, z in pts:
            flat.extend((float(x), float(y), float(z)))
        raw = struct.pack(f"<{len(flat)}f", *flat)
        bv_i = add_bv(raw, target=target)
        acc = {"bufferView": bv_i, "componentType": 5126, "count": len(pts), "type": "VEC3"}
        if include_minmax and pts:
            xs, ys, zs = zip(*pts)
            acc["min"] = [float(min(xs)), float(min(ys)), float(min(zs))]
            acc["max"] = [float(max(xs)), float(max(ys)), float(max(zs))]
        idx = len(gltf["accessors"])
        gltf["accessors"].append(acc)
        return idx

    def add_vec2_acc(pts):
        flat = []
        for u, v in pts:
            flat.extend((float(u), float(v)))
        raw = struct.pack(f"<{len(flat)}f", *flat)
        bv_i = add_bv(raw, target=34962)
        acc = {"bufferView": bv_i, "componentType": 5126, "count": len(pts), "type": "VEC2"}
        idx = len(gltf["accessors"])
        gltf["accessors"].append(acc)
        return idx

    def add_vec4_acc(pts, target=None):
        flat = []
        for x, y, z, w in pts:
            flat.extend((float(x), float(y), float(z), float(w)))
        raw = struct.pack(f"<{len(flat)}f", *flat)
        bv_i = add_bv(raw, target=target)
        acc = {"bufferView": bv_i, "componentType": 5126, "count": len(pts), "type": "VEC4"}
        idx = len(gltf["accessors"])
        gltf["accessors"].append(acc)
        return idx

    def add_joints_acc(pts):
        flat = [int(v) for j in pts for v in j]
        raw = struct.pack(f"<{len(flat)}H", *flat)
        bv_i = add_bv(raw, target=34962)
        acc = {"bufferView": bv_i, "componentType": 5123, "count": len(pts), "type": "VEC4"}
        idx = len(gltf["accessors"])
        gltf["accessors"].append(acc)
        return idx

    def add_weights_acc(pts):
        flat = [float(v) for w in pts for v in w]
        raw = struct.pack(f"<{len(flat)}f", *flat)
        bv_i = add_bv(raw, target=34962)
        acc = {"bufferView": bv_i, "componentType": 5126, "count": len(pts), "type": "VEC4"}
        idx = len(gltf["accessors"])
        gltf["accessors"].append(acc)
        return idx

    def add_mat4_acc(mats_col_major):
        flat = [float(v) for m in mats_col_major for v in m]
        raw = struct.pack(f"<{len(flat)}f", *flat)
        bv_i = add_bv(raw, target=None)
        acc = {"bufferView": bv_i, "componentType": 5126, "count": len(mats_col_major), "type": "MAT4"}
        idx = len(gltf["accessors"])
        gltf["accessors"].append(acc)
        return idx

    def add_scalar_f_acc(vals, include_minmax=False):
        raw = struct.pack(f"<{len(vals)}f", *(float(v) for v in vals))
        bv_i = add_bv(raw, target=None)
        acc = {"bufferView": bv_i, "componentType": 5126, "count": len(vals), "type": "SCALAR"}
        if include_minmax and vals:
            acc["min"] = [float(min(vals))]
            acc["max"] = [float(max(vals))]
        idx = len(gltf["accessors"])
        gltf["accessors"].append(acc)
        return idx

    def add_indices_acc(faces):
        flat = [i for tri in faces for i in tri]
        if max(flat, default=0) < 65536:
            raw = struct.pack(f"<{len(flat)}H", *flat)
            ctype = 5123
        else:
            raw = struct.pack(f"<{len(flat)}I", *flat)
            ctype = 5125
        bv_i = add_bv(raw, target=34963)
        acc = {"bufferView": bv_i, "componentType": ctype, "count": len(flat), "type": "SCALAR"}
        idx = len(gltf["accessors"])
        gltf["accessors"].append(acc)
        return idx

    for mo in objs_list:
        proto_key = getattr(mo, "prototype", None)
        skin_data = getattr(mo, "skin_data", None)
        sk_names = list(mo.shape_keys.keys())
        if proto_key is not None and proto_key in proto_mesh_idx:
            mesh_i = proto_mesh_idx[proto_key]
        else:
            normals_z = getattr(mo, "normals", None)
            if normals_z is None or len(normals_z) != len(mo.verts):
                normals_z = _compute_vertex_normals(mo.verts, mo.faces)
            pos_g = [zup_to_gltf(*v) for v in mo.verts]
            nrm_g = [zup_to_gltf(*n) for n in normals_z]
            attrs = {
                "POSITION": add_vec3_acc(pos_g, include_minmax=True),
                "NORMAL": add_vec3_acc(nrm_g, include_minmax=False),
            }
            if mo.uvs:
                attrs["TEXCOORD_0"] = add_vec2_acc(mo.uvs)
            elif "KHR_materials_anisotropy" in mo.mat.get("extensions", {}):
                # UV derivatives are undefined on untextured surfaces. Provide the
                # same reference tangent as the native integrator to glTF viewers.
                tangents = []
                for n in normals_z:
                    t = _cross((0, 0, 1) if abs(n[2]) < .9 else (0, 1, 0), n)
                    length = math.hypot(*t)
                    axis = zup_to_gltf(*(x / length for x in t)) if length else (1, 0, 0)
                    tangents.append((*axis, 1))
                attrs["TANGENT"] = add_vec4_acc(tangents, target=34962)
            if skin_data:
                attrs["JOINTS_0"] = add_joints_acc(skin_data["joints"])
                attrs["WEIGHTS_0"] = add_weights_acc(skin_data["weights"])
            idx_acc = add_indices_acc(mo.faces)
            mat_out = deepcopy(mo.mat)
            pbr_bundle = getattr(mo, "pbr_bundle", None)
            if pbr_bundle:
                sampler_base = len(samplers)
                local_smp_keys = {}
                for si, smp in enumerate(pbr_bundle.get("samplers") or []):
                    local_smp_keys[si] = tuple(sorted((k, v) for k, v in smp.items() if isinstance(v, (int, float, str, bool))))
                    samplers.append(deepcopy(smp))
                local_img_map = {}
                for ii, img in enumerate(pbr_bundle.get("images") or []):
                    ih = hashlib.sha256(img["bytes"]).digest()
                    if ih in _img_by_hash:
                        local_img_map[ii] = _img_by_hash[ih]
                    else:
                        bv_i = add_bv(img["bytes"], target=None)
                        g_ii = len(images)
                        images.append({"bufferView": bv_i, "mimeType": img["mimeType"]})
                        _img_by_hash[ih] = g_ii
                        local_img_map[ii] = g_ii
                local_tex_map = {}
                for ti, tex in enumerate(pbr_bundle.get("textures") or []):
                    nt = deepcopy(tex)
                    if "source" in nt:
                        nt["source"] = local_img_map[nt["source"]]
                    smp_key = None
                    if "sampler" in nt:
                        smp_key = local_smp_keys.get(nt["sampler"])
                        nt["sampler"] += sampler_base
                    tkey = (nt.get("source"), smp_key)
                    if tkey in _tex_by_key:
                        local_tex_map[ti] = _tex_by_key[tkey]
                    else:
                        g_ti = len(textures)
                        textures.append(nt)
                        _tex_by_key[tkey] = g_ti
                        local_tex_map[ti] = g_ti
                from .mesh_io import _iter_mat_texture_refs
                for slot in _iter_mat_texture_refs(mat_out):
                    if slot["index"] in local_tex_map:
                        slot["index"] = local_tex_map[slot["index"]]
            mat_i = len(gltf["materials"])
            gltf["materials"].append(mat_out)

            prim = {"attributes": attrs, "indices": idx_acc, "material": mat_i}
            mesh_dict = {"name": proto_key or mo.name, "primitives": [prim]}

            if sk_names:
                targets = []
                for skn in sk_names:
                    coords = mo.shape_keys[skn]
                    deltas_g = [zup_to_gltf(c[0] - b[0], c[1] - b[1], c[2] - b[2]) for b, c in zip(mo.verts, coords)]
                    targets.append({"POSITION": add_vec3_acc(deltas_g, include_minmax=True)})
                prim["targets"] = targets
                mesh_dict["weights"] = [float(mo.sk_values.get(skn, 0.0)) for skn in sk_names]
                mesh_dict["extras"] = {"targetNames": sk_names}

            mesh_i = len(gltf["meshes"])
            gltf["meshes"].append(mesh_dict)
            if proto_key is not None:
                proto_mesh_idx[proto_key] = mesh_i

        node_i = len(gltf["nodes"])
        node = {
            "name": mo.name,
            "mesh": mesh_i,
        }
        scale_z = getattr(mo, "scale", None)
        if scale_z is not None:
            # Z-up (sx, sy, sz) -> glTF Y-up (sx, sz, sy)
            node["translation"] = list(zup_to_gltf(*mo.translation))
            node["rotation"] = quat_zup_to_gltf(mo.rotation)
            node["scale"] = [float(scale_z[0]), float(scale_z[2]), float(scale_z[1])]
        else:
            node["translation"] = list(zup_to_gltf(*mo.translation))
            node["rotation"] = quat_zup_to_gltf(mo.rotation)
        extras = dict(mo.extras) if mo.extras else {}
        if proto_key is not None:
            extras.setdefault("prototype", proto_key)
        if extras:
            node["extras"] = extras
        gltf["nodes"].append(node)
        gltf["scenes"][0]["nodes"].append(node_i)
        node_idx_by_name[mo.name] = node_i

        if skin_data:
            joint_node_indices = []
            for bi, bone in enumerate(skin_data["bones"]):
                jn_i = len(gltf["nodes"])
                jn = {
                    "name": f"j_{mo.name}_{bone['name']}",
                    "translation": skin_data["rest_translations_gltf"][bi],
                    "rotation": [0.0, 0.0, 0.0, 1.0],
                }
                gltf["nodes"].append(jn)
                joint_node_indices.append(jn_i)
            for bi, ch_list in enumerate(skin_data["children"]):
                if ch_list:
                    gltf["nodes"][joint_node_indices[bi]]["children"] = [joint_node_indices[c] for c in ch_list]
            for ri in skin_data["root_indices"]:
                gltf["scenes"][0]["nodes"].append(joint_node_indices[ri])
            skins_list = gltf.setdefault("skins", [])
            skin_i = len(skins_list)
            skins_list.append({
                "name": skin_data["name"],
                "joints": joint_node_indices,
                "skeleton": joint_node_indices[skin_data["root_indices"][0]],
                "inverseBindMatrices": add_mat4_acc(skin_data["ibm_col_major"]),
            })
            node["skin"] = skin_i
            if skin_data.get("bone_anims"):
                skin_samplers, skin_channels = [], []
                for bi, track in sorted(skin_data["bone_anims"].items()):
                    if not track:
                        continue
                    ts = [t for t, _ in track]
                    vs = [quat_zup_to_gltf(q) for _, q in track]
                    si = len(skin_samplers)
                    skin_samplers.append({
                        "input": add_scalar_f_acc(ts, True),
                        "output": add_vec4_acc(vs),
                        "interpolation": "LINEAR",
                    })
                    skin_channels.append({
                        "sampler": si,
                        "target": {"node": joint_node_indices[bi], "path": "rotation"},
                    })
                if skin_channels:
                    animations.append({
                        "name": skin_data["clip"],
                        "samplers": skin_samplers,
                        "channels": skin_channels,
                    })

        if mo.anim_t or mo.anim_r:
            samplers, channels = [], []
            if mo.anim_t:
                ts = [t for t, _ in mo.anim_t]
                vs = [zup_to_gltf(*v) for _, v in mo.anim_t]
                si = len(samplers)
                samplers.append({"input": add_scalar_f_acc(ts, True), "output": add_vec3_acc(vs, False, target=None), "interpolation": "LINEAR"})
                channels.append({"sampler": si, "target": {"node": node_i, "path": "translation"}})
            if mo.anim_r:
                ts = [t for t, _ in mo.anim_r]
                vs = [quat_zup_to_gltf(q) for _, q in mo.anim_r]
                si = len(samplers)
                samplers.append({"input": add_scalar_f_acc(ts, True), "output": add_vec4_acc(vs), "interpolation": "LINEAR"})
                channels.append({"sampler": si, "target": {"node": node_i, "path": "rotation"}})
            animations.append({"name": f"{mo.name}_anim", "samplers": samplers, "channels": channels})

        if sk_names and any(k in mo.sk_anims for k in sk_names):
            all_ts = sorted({t for skn in sk_names for t, _ in mo.sk_anims.get(skn, [])})
            if len(all_ts) >= 2:
                flat_w = []
                for t in all_ts:
                    for skn in sk_names:
                        pts = mo.sk_anims.get(skn)
                        if not pts:
                            flat_w.append(float(mo.sk_values.get(skn, 0.0)))
                        elif t <= pts[0][0]:
                            flat_w.append(float(pts[0][1]))
                        elif t >= pts[-1][0]:
                            flat_w.append(float(pts[-1][1]))
                        else:
                            for k_i in range(len(pts) - 1):
                                t0, v0 = pts[k_i]
                                t1, v1 = pts[k_i + 1]
                                if t0 <= t <= t1:
                                    u = (t - t0) / max(1e-9, t1 - t0)
                                    flat_w.append(float(v0 + (v1 - v0) * u))
                                    break
                in_acc = add_scalar_f_acc(all_ts, True)
                out_acc = add_scalar_f_acc(flat_w, False)
                animations.append({
                    "name": f"{mo.name}_morph",
                    "samplers": [{"input": in_acc, "output": out_acc, "interpolation": "LINEAR"}],
                    "channels": [{"sampler": 0, "target": {"node": node_i, "path": "weights"}}],
                })

    if preserve_anims:
        grouped = {}
        for item in preserve_anims:
            ni = node_idx_by_name.get(item["node_name"])
            if ni is None:
                continue
            grouped.setdefault(item["name"], []).append((ni, item["path"], item["times"], item["values"]))
        for aname, tracks in grouped.items():
            samplers, channels = [], []
            for ni, path, ts, vs in tracks:
                if not ts:
                    continue
                si = len(samplers)
                in_acc = add_scalar_f_acc(ts, True)
                if path == "translation":
                    out_acc = add_vec3_acc(vs, False, target=None)
                elif path == "rotation":
                    out_acc = add_vec4_acc(vs)
                elif path == "scale":
                    out_acc = add_vec3_acc(vs, False, target=None)
                else:
                    continue
                samplers.append({"input": in_acc, "output": out_acc, "interpolation": "LINEAR"})
                channels.append({"sampler": si, "target": {"node": ni, "path": path}})
            if channels:
                animations.append({"name": aname, "samplers": samplers, "channels": channels})

    if extra_gltf is not None:
        pad4()
        bin_off = len(buf)
        buf.extend(extra_bin)
        bv_base = len(gltf["bufferViews"])
        for bv in extra_gltf.get("bufferViews") or []:
            nbv = dict(bv)
            nbv["byteOffset"] = bv.get("byteOffset", 0) + bin_off
            gltf["bufferViews"].append(nbv)
        acc_base = len(gltf["accessors"])
        for acc in extra_gltf.get("accessors") or []:
            nacc = dict(acc)
            if "bufferView" in nacc:
                nacc["bufferView"] += bv_base
            gltf["accessors"].append(nacc)
        mat_base = len(gltf["materials"])
        gltf["materials"].extend(extra_gltf.get("materials") or [])
        mesh_base = len(gltf["meshes"])
        for m in extra_gltf.get("meshes") or []:
            nm = dict(m)
            nprims = []
            for p in m.get("primitives") or []:
                np = dict(p)
                np["attributes"] = {k: v + acc_base for k, v in (p.get("attributes") or {}).items()}
                if "indices" in p:
                    np["indices"] = p["indices"] + acc_base
                if "material" in p:
                    np["material"] = p["material"] + mat_base
                nprims.append(np)
            nm["primitives"] = nprims
            gltf["meshes"].append(nm)
        node_base = len(gltf["nodes"])
        for n in extra_gltf.get("nodes") or []:
            nn = dict(n)
            if "mesh" in nn:
                nn["mesh"] += mesh_base
            if "children" in nn:
                nn["children"] = [c + node_base for c in nn["children"]]
            gltf["nodes"].append(nn)
        for root_n in (extra_gltf.get("scenes") or [{}])[0].get("nodes") or []:
            gltf["scenes"][0]["nodes"].append(root_n + node_base)
        for a in extra_gltf.get("animations") or []:
            animations.append({
                "name": a.get("name", "fx_anim"),
                "samplers": [
                    {
                        "input": s["input"] + acc_base,
                        "output": s["output"] + acc_base,
                        "interpolation": s.get("interpolation", "LINEAR"),
                    }
                    for s in a.get("samplers") or []
                ],
                "channels": [
                    {
                        "sampler": ch["sampler"],
                        "target": {
                            "node": ch["target"]["node"] + node_base,
                            "path": ch["target"]["path"],
                        },
                    }
                    for ch in a.get("channels") or []
                ],
            })

    if images:
        gltf["images"] = images
    if textures:
        gltf["textures"] = textures
    if samplers:
        gltf["samplers"] = samplers
    used_exts = sorted({
        ext_name
        for m in gltf.get("materials") or []
        for ext_name in (m.get("extensions") or {}).keys()
    })
    if used_exts:
        gltf["extensionsUsed"] = used_exts
    if animations:
        gltf["animations"] = animations
    gltf["buffers"][0]["byteLength"] = len(buf)
    write_glb(gltf, bytes(buf), out_path=out_glb)


def read_node_animations_zup(gltf, bin_bytes):
    """Extract glTF node translation/rotation animation tracks in Z-up for Bob playback."""
    nodes = gltf.get("nodes") or []
    tracks = {}
    for anim in gltf.get("animations") or []:
        samplers = anim.get("samplers") or []
        for ch in anim.get("channels") or []:
            tgt = ch.get("target") or {}
            ni = tgt.get("node")
            path = tgt.get("path")
            if ni is None or path not in ("translation", "rotation"):
                continue
            name = nodes[ni].get("name", f"node_{ni}")
            sp = samplers[ch["sampler"]]
            times = read_accessor(gltf, bin_bytes, sp["input"])
            vals = read_accessor(gltf, bin_bytes, sp["output"])
            entry = tracks.setdefault(name, {"translation": [], "rotation": []})
            if path == "translation":
                entry["translation"] = [
                    (float(t), gltf_to_zup(*v)) for t, v in zip(times, vals)
                ]
            elif path == "rotation":
                entry["rotation"] = [
                    (float(t), quat_gltf_to_zup(v)) for t, v in zip(times, vals)
                ]
    return tracks
