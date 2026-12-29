"""Pure-Python glTF 2.0 Skinning, IK & Bone Constraint solver for Agent3D.

Produces real glTF 2.0 `skins` (`JOINTS_0`, `WEIGHTS_0`, `inverseBindMatrices`,
joint node hierarchies, and skeletal animation channels) with zero Blender or
Bob dependency. Works on Bob solids, imported meshes, and `geo_nodes` outputs.
"""

from __future__ import annotations

import math
from typing import Any

from agent3d.desk import require
from agent3d.glb_tools import quat_zup_to_gltf, zup_to_gltf

RIG_PRESETS = ("biped", "quadruped", "arm", "tentacle")
SKIN_MODES = ("capsule", "rigid")
CONSTRAINT_TYPES = ("look_at", "limit_rotation", "copy_rotation")

MAX_BONES = 512
MAX_FRAMES = 100000


# ---------------------------------------------------------------------------
# Vector, quaternion & 4x4 matrix math (Z-up right-handed internal)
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


def _v_lerp(a, b, t):
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t)


def _q_norm(q):
    ln = math.sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3])
    if ln < 1e-12:
        return (1.0, 0.0, 0.0, 0.0)
    return (q[0] / ln, q[1] / ln, q[2] / ln, q[3] / ln)


def _q_conj(q):
    return (q[0], -q[1], -q[2], -q[3])


def _q_mul(a, b):
    w, x, y, z = a
    r, i, j, k = b
    return (
        w * r - x * i - y * j - z * k,
        w * i + x * r + y * k - z * j,
        w * j - x * k + y * r + z * i,
        w * k + x * j - y * i + z * r,
    )


def _q_rot(q, v):
    p = (0.0, v[0], v[1], v[2])
    r = _q_mul(_q_mul(q, p), _q_conj(q))
    return (r[1], r[2], r[3])


def _q_slerp(a, b, t):
    t = max(0.0, min(1.0, t))
    dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
    if dot < 0.0:
        b = (-b[0], -b[1], -b[2], -b[3])
        dot = -dot
    if dot > 0.9995:
        return _q_norm(tuple(a[i] + (b[i] - a[i]) * t for i in range(4)))
    theta0 = math.acos(max(-1.0, min(1.0, dot)))
    theta = theta0 * t
    sin0 = math.sin(theta0)
    s0 = math.cos(theta) - dot * math.sin(theta) / sin0
    s1 = math.sin(theta) / sin0
    return _q_norm(tuple(s0 * a[i] + s1 * b[i] for i in range(4)))


def _q_from_euler_xyz_deg(rx, ry, rz):
    ax, ay, az = math.radians(rx) * 0.5, math.radians(ry) * 0.5, math.radians(rz) * 0.5
    cx, sx = math.cos(ax), math.sin(ax)
    cy, sy = math.cos(ay), math.sin(ay)
    cz, sz = math.cos(az), math.sin(az)
    return _q_norm((
        cx * cy * cz + sx * sy * sz,
        sx * cy * cz - cx * sy * sz,
        cx * sy * cz + sx * cy * sz,
        cx * cy * sz - sx * sy * cz,
    ))


def _q_to_euler_xyz_deg(q):
    w, x, y, z = _q_norm(q)
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    rx = math.atan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (w * y - z * x)
    ry = math.copysign(math.pi * 0.5, sinp) if abs(sinp) >= 1.0 else math.asin(sinp)

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    rz = math.atan2(siny_cosp, cosy_cosp)
    return (math.degrees(rx), math.degrees(ry), math.degrees(rz))


def _q_from_two_vecs(v_from, v_to):
    """Shortest-arc quaternion rotating unit vector `v_from` onto `v_to`."""
    u = _v_norm(v_from)
    v = _v_norm(v_to)
    dot = max(-1.0, min(1.0, _v_dot(u, v)))
    if dot > 1.0 - 1e-6:
        return (1.0, 0.0, 0.0, 0.0)
    if dot < -1.0 + 1e-6:
        ref = (1.0, 0.0, 0.0) if abs(u[0]) < 0.9 else (0.0, 1.0, 0.0)
        axis = _v_norm(_v_cross(u, ref))
        return (0.0, axis[0], axis[1], axis[2])
    c = _v_cross(u, v)
    return _q_norm((1.0 + dot, c[0], c[1], c[2]))


def _mat4_from_tr_q(t, q):
    """Return row-major 4x4 matrix from translation `t` and quaternion `q=(w,x,y,z)`."""
    w, x, y, z = _q_norm(q)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return [
        [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy), t[0]],
        [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx), t[1]],
        [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy), t[2]],
        [0.0, 0.0, 0.0, 1.0],
    ]


def _mat4_rigid_inv(m):
    """Exact inverse for a rigid 4x4 matrix (orthonormal upper-left 3x3)."""
    tx, ty, tz = m[0][3], m[1][3], m[2][3]
    r = [[m[j][i] for j in range(3)] for i in range(3)]
    itx = -(r[0][0] * tx + r[0][1] * ty + r[0][2] * tz)
    ity = -(r[1][0] * tx + r[1][1] * ty + r[1][2] * tz)
    itz = -(r[2][0] * tx + r[2][1] * ty + r[2][2] * tz)
    return [
        [r[0][0], r[0][1], r[0][2], itx],
        [r[1][0], r[1][1], r[1][2], ity],
        [r[2][0], r[2][1], r[2][2], itz],
        [0.0, 0.0, 0.0, 1.0],
    ]


def _mat4_mul(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(4)) for j in range(4)] for i in range(4)]


def _mat4_to_col_major(m):
    return [float(m[r][c]) for c in range(4) for r in range(4)]


# ---------------------------------------------------------------------------
# Presets & bone hierarchy
# ---------------------------------------------------------------------------

def build_preset_bones(preset: str, size: float = 1.0) -> list[dict[str, Any]]:
    """Build ordered Z-up bone definitions for a named rig preset."""
    require(preset in RIG_PRESETS, f"Unknown skin_rig preset: {preset}")
    s = float(size)

    def b(name, head, tail, parent=None):
        return {
            "name": name,
            "head": [head[0] * s, head[1] * s, head[2] * s],
            "tail": [tail[0] * s, tail[1] * s, tail[2] * s],
            "parent": parent,
        }

    if preset == "arm":
        return [
            b("root", (0.0, 0.0, 0.0), (0.0, 0.0, 0.4), None),
            b("upper", (0.0, 0.0, 0.4), (0.0, 0.0, 0.8), "root"),
            b("lower", (0.0, 0.0, 0.8), (0.0, 0.0, 1.2), "upper"),
        ]
    if preset == "tentacle":
        n = 5
        step = 1.0 / n
        bones = []
        for i in range(n):
            bones.append(b(f"seg_{i}", (0.0, 0.0, i * step), (0.0, 0.0, (i + 1) * step), f"seg_{i - 1}" if i else None))
        return bones
    if preset == "biped":
        return [
            b("pelvis", (0.0, 0.0, 0.90), (0.0, 0.0, 1.05), None),
            b("spine", (0.0, 0.0, 1.05), (0.0, 0.0, 1.30), "pelvis"),
            b("chest", (0.0, 0.0, 1.30), (0.0, 0.0, 1.50), "spine"),
            b("head", (0.0, 0.0, 1.50), (0.0, 0.0, 1.75), "chest"),
            b("arm_l", (-0.18, 0.0, 1.45), (-0.42, 0.0, 1.45), "chest"),
            b("forearm_l", (-0.42, 0.0, 1.45), (-0.66, 0.0, 1.45), "arm_l"),
            b("arm_r", (0.18, 0.0, 1.45), (0.42, 0.0, 1.45), "chest"),
            b("forearm_r", (0.42, 0.0, 1.45), (0.66, 0.0, 1.45), "arm_r"),
            b("thigh_l", (-0.10, 0.0, 0.90), (-0.10, 0.0, 0.48), "pelvis"),
            b("shin_l", (-0.10, 0.0, 0.48), (-0.10, 0.0, 0.05), "thigh_l"),
            b("thigh_r", (0.10, 0.0, 0.90), (0.10, 0.0, 0.48), "pelvis"),
            b("shin_r", (0.10, 0.0, 0.48), (0.10, 0.0, 0.05), "thigh_r"),
        ]
    # quadruped
    return [
        b("pelvis", (0.0, -0.35, 0.55), (0.0, 0.0, 0.58), None),
        b("spine", (0.0, 0.0, 0.58), (0.0, 0.35, 0.60), "pelvis"),
        b("neck", (0.0, 0.35, 0.60), (0.0, 0.52, 0.78), "spine"),
        b("head", (0.0, 0.52, 0.78), (0.0, 0.72, 0.80), "neck"),
        b("leg_fl", (-0.16, 0.32, 0.55), (-0.16, 0.32, 0.0), "spine"),
        b("leg_fr", (0.16, 0.32, 0.55), (0.16, 0.32, 0.0), "spine"),
        b("leg_bl", (-0.16, -0.32, 0.55), (-0.16, -0.32, 0.0), "pelvis"),
        b("leg_br", (0.16, -0.32, 0.55), (0.16, -0.32, 0.0), "pelvis"),
        b("tail", (0.0, -0.35, 0.55), (0.0, -0.70, 0.65), "pelvis"),
    ]


def _order_bones(raw_bones: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_name = {}
    for b in raw_bones:
        name = b.get("name")
        require(isinstance(name, str) and bool(name), "Bone name must be a non-empty string")
        require(name not in by_name, f"Duplicate bone name: {name}")
        by_name[name] = b
    for b in raw_bones:
        p = b.get("parent")
        if p is not None:
            require(isinstance(p, str) and p in by_name, f"Unknown parent bone '{p}' for '{b['name']}'")

    ordered: list[dict[str, Any]] = []
    state: dict[str, int] = {}

    def visit(name: str):
        st = state.get(name, 0)
        if st == 2:
            return
        if st == 1:
            raise ValueError(f"Cyclic bone hierarchy at '{name}'")
        state[name] = 1
        p = by_name[name].get("parent")
        if p is not None:
            visit(p)
        state[name] = 2
        ordered.append(by_name[name])

    for b in raw_bones:
        visit(b["name"])
    return ordered


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate_skin_rig_op(op: dict[str, Any], all_ids: set[str], num_fn, vec_fn):
    allowed = {
        "op",
        "id",
        "preset",
        "bones",
        "size",
        "mode",
        "falloff",
        "frames",
        "fps",
        "clip",
        "keyframes",
        "ik",
        "constraints",
    }
    require(set(op) <= allowed, "Unknown skin_rig field")
    oid = op.get("id")
    require(isinstance(oid, str) and oid in all_ids, f"Unknown object id: {oid}")
    has_preset = "preset" in op and op["preset"] is not None
    has_bones = "bones" in op and op["bones"] is not None
    require(has_preset ^ has_bones, "skin_rig requires exactly one of 'preset' or 'bones'")

    if has_preset:
        require(op["preset"] in RIG_PRESETS, f"Unknown skin_rig preset: {op['preset']}")
        size = float(num_fn(op.get("size", 1.0)))
        require(0.05 <= size <= 20.0, "skin_rig size must be 0.05..20")
        ordered = build_preset_bones(op["preset"], size=size)
    else:
        raw_bones = op["bones"]
        require(isinstance(raw_bones, list) and 1 <= len(raw_bones) <= MAX_BONES, f"skin_rig bones must be 1..{MAX_BONES}")
        for b in raw_bones:
            require(isinstance(b, dict), "Bone entry must be a dict")
            require(set(b) <= {"name", "head", "tail", "parent"}, "Unknown bone field")
            vec_fn(b.get("head"), 3)
            vec_fn(b.get("tail"), 3)
        ordered = _order_bones(raw_bones)

    bone_names = {b["name"] for b in ordered}
    mode = op.get("mode", "capsule")
    require(mode in SKIN_MODES, f"Unknown skin_rig mode: {mode}")
    if "falloff" in op:
        fo = float(num_fn(op["falloff"]))
        require(1.0 <= fo <= 12.0, "skin_rig falloff must be 1..12")

    frames = op.get("frames", 24)
    fps = op.get("fps", 24)
    require(type(frames) is int and 1 <= frames <= MAX_FRAMES, f"skin_rig frames must be 1..{MAX_FRAMES}")
    require(type(fps) is int and 1 <= fps <= 60, "skin_rig fps must be 1..60")

    keyframes = op.get("keyframes") or {}
    require(isinstance(keyframes, dict), "skin_rig keyframes must be a dict")
    for bname, keys in keyframes.items():
        require(bname in bone_names, f"Unknown bone in keyframes: {bname}")
        require(isinstance(keys, list) and len(keys) >= 1, f"Empty keyframes for bone '{bname}'")
        for k in keys:
            require(isinstance(k, list) and len(k) == 2, f"Keyframe must be [frame, [rx,ry,rz]]")
            num_fn(k[0])
            vec_fn(k[1], 3)

    ik_list = op.get("ik") or []
    require(isinstance(ik_list, list) and len(ik_list) <= 16, "skin_rig ik must be up to 16 entries")
    for entry in ik_list:
        require(isinstance(entry, dict), "IK entry must be a dict")
        chain = entry.get("chain")
        require(isinstance(chain, list) and 2 <= len(chain) <= 8, "IK chain must list 2..8 bone names")
        for bn in chain:
            require(bn in bone_names, f"Unknown bone in IK chain: {bn}")
        tgt = entry.get("target")
        if isinstance(tgt, list) and tgt and isinstance(tgt[0], list):
            for k in tgt:
                require(isinstance(k, list) and len(k) == 2, "IK target key must be [frame, [x,y,z]]")
                num_fn(k[0])
                vec_fn(k[1], 3)
        else:
            vec_fn(tgt, 3)
        if "pole" in entry and entry["pole"] is not None:
            vec_fn(entry["pole"], 3)

    constraints = op.get("constraints") or []
    require(isinstance(constraints, list) and len(constraints) <= 32, "skin_rig constraints must be up to 32 entries")
    for c in constraints:
        require(isinstance(c, dict), "Constraint entry must be a dict")
        ctype = c.get("type")
        require(ctype in CONSTRAINT_TYPES, f"Unknown constraint type: {ctype}")
        require(c.get("bone") in bone_names, f"Unknown bone in constraint: {c.get('bone')}")
        if ctype == "look_at":
            vec_fn(c.get("target"), 3)
        elif ctype == "copy_rotation":
            require(c.get("source") in bone_names, f"Unknown source bone in copy_rotation: {c.get('source')}")
            if "influence" in c:
                inf = float(num_fn(c["influence"]))
                require(0.0 <= inf <= 1.0, "copy_rotation influence must be 0..1")
        elif ctype == "limit_rotation":
            if "min_deg" in c:
                vec_fn(c["min_deg"], 3)
            if "max_deg" in c:
                vec_fn(c["max_deg"], 3)

    is_animated = bool(keyframes or ik_list or constraints) and frames >= 2
    return oid, is_animated, fps, frames


# ---------------------------------------------------------------------------
# Automatic skin weights
# ---------------------------------------------------------------------------

def _point_segment_dist(p, a, b) -> float:
    ab = _v_sub(b, a)
    ab2 = _v_dot(ab, ab)
    if ab2 < 1e-12:
        return _v_len(_v_sub(p, a))
    t = max(0.0, min(1.0, _v_dot(_v_sub(p, a), ab) / ab2))
    proj = _v_add(a, _v_scale(ab, t))
    return _v_len(_v_sub(p, proj))


def compute_skin_weights(verts_zup, bones, mode="capsule", falloff=4.0):
    """Compute glTF `(JOINTS_0, WEIGHTS_0)` arrays (max 4 influences per vertex)."""
    joints_out = []
    weights_out = []
    n_bones = len(bones)
    for v in verts_zup:
        dists = [_point_segment_dist(v, tuple(b["head"]), tuple(b["tail"])) for b in bones]
        if mode == "rigid":
            best = min(range(n_bones), key=lambda i: dists[i])
            joints_out.append((best, 0, 0, 0))
            weights_out.append((1.0, 0.0, 0.0, 0.0))
        else:
            raw = [(i, 1.0 / (d ** falloff + 1e-6)) for i, d in enumerate(dists)]
            raw.sort(key=lambda item: item[1], reverse=True)
            top = raw[:4]
            total = sum(w for _, w in top) or 1.0
            j = [0, 0, 0, 0]
            w = [0.0, 0.0, 0.0, 0.0]
            for k, (idx, wt) in enumerate(top):
                j[k] = idx
                w[k] = wt / total
            joints_out.append((j[0], j[1], j[2], j[3]))
            weights_out.append((w[0], w[1], w[2], w[3]))
    return joints_out, weights_out


# ---------------------------------------------------------------------------
# IK & constraint solvers
# ---------------------------------------------------------------------------

def solve_two_bone_ik(root, mid, end, target, pole=None):
    """Analytical 3D law-of-cosines 2-bone IK preserving exact bone lengths."""
    r = tuple(root)
    m = tuple(mid)
    e = tuple(end)
    t = tuple(target)
    l1 = _v_len(_v_sub(m, r))
    l2 = _v_len(_v_sub(e, m))
    require(l1 > 1e-6 and l2 > 1e-6, "IK bone length must be > 0")

    to_t = _v_sub(t, r)
    raw_d = _v_len(to_t)
    axis = _v_norm(to_t, (0.0, 0.0, 1.0)) if raw_d > 1e-8 else (0.0, 0.0, 1.0)
    min_d = abs(l1 - l2) + 1e-5
    max_d = l1 + l2 - 1e-5
    d = max(min_d, min(max_d, raw_d))

    cos_a = max(-1.0, min(1.0, (l1 * l1 + d * d - l2 * l2) / (2.0 * l1 * d)))
    sin_a = math.sqrt(max(0.0, 1.0 - cos_a * cos_a))

    # Choose bend direction perpendicular to axis
    hint = _v_sub(tuple(pole), r) if pole is not None else _v_sub(m, r)
    proj = _v_sub(hint, _v_scale(axis, _v_dot(hint, axis)))
    if _v_len(proj) < 1e-6:
        ref = (0.0, 1.0, 0.0) if abs(axis[1]) < 0.9 else (1.0, 0.0, 0.0)
        proj = _v_sub(ref, _v_scale(axis, _v_dot(ref, axis)))
    bend_dir = _v_norm(proj, (0.0, 1.0, 0.0))

    new_mid = _v_add(r, _v_add(_v_scale(axis, l1 * cos_a), _v_scale(bend_dir, l1 * sin_a)))
    new_end = _v_add(r, _v_scale(axis, d))
    return r, new_mid, new_end


def solve_fabrik(points, target, iterations=16, tolerance=1e-4):
    """FABRIK solver for an N-bone chain anchored at `points[0]`."""
    pts = [tuple(p) for p in points]
    n = len(pts)
    if n < 2:
        return pts
    lengths = [_v_len(_v_sub(pts[i + 1], pts[i])) for i in range(n - 1)]
    root = pts[0]
    t = tuple(target)
    total_len = sum(lengths)
    if _v_len(_v_sub(t, root)) >= total_len - 1e-6:
        dir_v = _v_norm(_v_sub(t, root))
        out = [root]
        for ln in lengths:
            out.append(_v_add(out[-1], _v_scale(dir_v, ln)))
        return out

    for _ in range(iterations):
        if _v_len(_v_sub(pts[-1], t)) <= tolerance:
            break
        # Backward reaching
        pts[-1] = t
        for i in range(n - 2, -1, -1):
            d = _v_norm(_v_sub(pts[i], pts[i + 1]))
            pts[i] = _v_add(pts[i + 1], _v_scale(d, lengths[i]))
        # Forward reaching
        pts[0] = root
        for i in range(n - 1):
            d = _v_norm(_v_sub(pts[i + 1], pts[i]))
            pts[i + 1] = _v_add(pts[i], _v_scale(d, lengths[i]))
    return pts


def apply_constraints(local_rots_zup, world_heads, bones, constraints):
    """Apply `look_at`, `copy_rotation`, and `limit_rotation` constraints in-place."""
    if not constraints:
        return local_rots_zup
    idx_by_name = {b["name"]: i for i, b in enumerate(bones)}
    rots = list(local_rots_zup)
    for c in constraints:
        ctype = c["type"]
        bi = idx_by_name[c["bone"]]
        bone = bones[bi]
        if ctype == "look_at":
            rest_dir = _v_norm(_v_sub(tuple(bone["tail"]), tuple(bone["head"])))
            to_tgt = _v_norm(_v_sub(tuple(c["target"]), tuple(world_heads[bi])), rest_dir)
            rots[bi] = _q_from_two_vecs(rest_dir, to_tgt)
        elif ctype == "copy_rotation":
            si = idx_by_name[c["source"]]
            inf = float(c.get("influence", 1.0))
            rots[bi] = _q_slerp(rots[bi], rots[si], inf)
        elif ctype == "limit_rotation":
            rx, ry, rz = _q_to_euler_xyz_deg(rots[bi])
            lo = c.get("min_deg", [-180.0, -180.0, -180.0])
            hi = c.get("max_deg", [180.0, 180.0, 180.0])
            rx = max(float(lo[0]), min(float(hi[0]), rx))
            ry = max(float(lo[1]), min(float(hi[1]), ry))
            rz = max(float(lo[2]), min(float(hi[2]), rz))
            rots[bi] = _q_from_euler_xyz_deg(rx, ry, rz)
    return rots


# ---------------------------------------------------------------------------
# Keyframe sampling & glTF skin data builder
# ---------------------------------------------------------------------------

def _sample_vec3_track(keys, frame):
    if not keys:
        return (0.0, 0.0, 0.0)
    if len(keys) == 1 or frame <= keys[0][0]:
        return tuple(float(v) for v in keys[0][1])
    if frame >= keys[-1][0]:
        return tuple(float(v) for v in keys[-1][1])
    for i in range(len(keys) - 1):
        f0, v0 = keys[i]
        f1, v1 = keys[i + 1]
        if f0 <= frame <= f1:
            t = (frame - f0) / max(1e-9, f1 - f0)
            return _v_lerp(tuple(float(x) for x in v0), tuple(float(x) for x in v1), t)
    return tuple(float(v) for v in keys[-1][1])


def build_skin_rig_data(mo, op: dict[str, Any], num_fn, vec_fn) -> dict[str, Any]:
    """Compile a `skin_rig` op into glTF-ready skin & joint animation data."""
    if "preset" in op and op["preset"] is not None:
        size = float(num_fn(op.get("size", 1.0)))
        bones = build_preset_bones(op["preset"], size=size)
    else:
        bones = _order_bones([
            {
                "name": b["name"],
                "head": [float(v) for v in vec_fn(b["head"], 3)],
                "tail": [float(v) for v in vec_fn(b["tail"], 3)],
                "parent": b.get("parent"),
            }
            for b in op["bones"]
        ])

    mode = op.get("mode", "capsule")
    falloff = float(num_fn(op.get("falloff", 4.0)))
    frames = int(op.get("frames", 24))
    fps = int(op.get("fps", 24))
    clip = str(op.get("clip") or f"{mo.name}_rig")

    joints, weights = compute_skin_weights(mo.verts, bones, mode=mode, falloff=falloff)

    n_bones = len(bones)
    idx_by_name = {b["name"]: i for i, b in enumerate(bones)}
    children = [[] for _ in range(n_bones)]
    root_indices = []
    rest_translations_gltf = []
    ibm_col_major = []

    gq = quat_zup_to_gltf(mo.rotation)
    mesh_world_gltf = _mat4_from_tr_q(zup_to_gltf(*mo.translation), (gq[3], gq[0], gq[1], gq[2]))
    for i, b in enumerate(bones):
        parent_name = b.get("parent")
        head_z = tuple(b["head"])
        if parent_name is None:
            root_indices.append(i)
            local_t_z = head_z
        else:
            pi = idx_by_name[parent_name]
            children[pi].append(i)
            local_t_z = _v_sub(head_z, tuple(bones[pi]["head"]))
        rest_translations_gltf.append(list(zup_to_gltf(*local_t_z)))
        joint_world_gltf = _mat4_from_tr_q(zup_to_gltf(*head_z), (1.0, 0.0, 0.0, 0.0))
        ibm = _mat4_mul(_mat4_rigid_inv(joint_world_gltf), mesh_world_gltf)
        ibm_col_major.append(_mat4_to_col_major(ibm))

    keyframes = op.get("keyframes") or {}
    ik_list = op.get("ik") or []
    constraints = op.get("constraints") or []
    bone_anims: dict[int, list[tuple[float, tuple[float, float, float, float]]]] = {}

    if (keyframes or ik_list or constraints) and frames >= 2:
        anim_bones = set()
        for bname in keyframes:
            anim_bones.add(idx_by_name[bname])
        for entry in ik_list:
            for bn in entry["chain"]:
                anim_bones.add(idx_by_name[bn])
        for c in constraints:
            anim_bones.add(idx_by_name[c["bone"]])

        # Build resolved keyframe lists
        resolved_kf = {
            bn: [(float(num_fn(k[0])), [float(x) for x in vec_fn(k[1], 3)]) for k in keys]
            for bn, keys in keyframes.items()
        }
        resolved_ik = []
        for entry in ik_list:
            tgt = entry["target"]
            if isinstance(tgt, list) and tgt and isinstance(tgt[0], list):
                tgt_keys = [(float(num_fn(k[0])), [float(x) for x in vec_fn(k[1], 3)]) for k in tgt]
            else:
                tgt_keys = [(1.0, [float(x) for x in vec_fn(tgt, 3)])]
            pole = tuple(float(x) for x in vec_fn(entry["pole"], 3)) if entry.get("pole") is not None else None
            resolved_ik.append({"chain": list(entry["chain"]), "target_keys": tgt_keys, "pole": pole})

        for fr in range(1, frames + 1):
            t_sec = (fr - 1) / float(fps)
            local_rots = [(1.0, 0.0, 0.0, 0.0)] * n_bones

            # 1. Keyframes
            for bn, keys in resolved_kf.items():
                rx, ry, rz = _sample_vec3_track(keys, float(fr))
                local_rots[idx_by_name[bn]] = _q_from_euler_xyz_deg(rx, ry, rz)

            # 2. IK chains
            for entry in resolved_ik:
                chain_names = entry["chain"]
                chain_ids = [idx_by_name[bn] for bn in chain_names]
                pts = [tuple(bones[bi]["head"]) for bi in chain_ids] + [tuple(bones[chain_ids[-1]]["tail"])]
                target = _sample_vec3_track(entry["target_keys"], float(fr))
                if len(chain_ids) == 2:
                    r, m, e = solve_two_bone_ik(pts[0], pts[1], pts[2], target, pole=entry["pole"])
                    solved_pts = [r, m, e]
                else:
                    solved_pts = solve_fabrik(pts, target)

                parent_world_q = (1.0, 0.0, 0.0, 0.0)
                first_parent = bones[chain_ids[0]].get("parent")
                if first_parent is not None:
                    # Accumulate ancestor rotations
                    chain_up = []
                    cur = first_parent
                    while cur is not None:
                        ci = idx_by_name[cur]
                        chain_up.append(local_rots[ci])
                        cur = bones[ci].get("parent")
                    for aq in reversed(chain_up):
                        parent_world_q = _q_mul(parent_world_q, aq)

                for k, bi in enumerate(chain_ids):
                    rest_dir = _v_norm(_v_sub(tuple(bones[bi]["tail"]), tuple(bones[bi]["head"])))
                    desired_dir = _v_norm(_v_sub(solved_pts[k + 1], solved_pts[k]), rest_dir)
                    desired_world_q = _q_from_two_vecs(rest_dir, desired_dir)
                    local_q = _q_norm(_q_mul(_q_conj(parent_world_q), desired_world_q))
                    local_rots[bi] = local_q
                    parent_world_q = desired_world_q

            # 3. Compute world heads for constraints
            world_heads = [tuple(bones[i]["head"]) for i in range(n_bones)]
            local_rots = apply_constraints(local_rots, world_heads, bones, constraints)

            for bi in sorted(anim_bones):
                bone_anims.setdefault(bi, []).append((t_sec, local_rots[bi]))

    return {
        "name": f"{mo.name}_skin",
        "clip": clip,
        "bones": bones,
        "children": children,
        "root_indices": root_indices,
        "rest_translations_gltf": rest_translations_gltf,
        "ibm_col_major": ibm_col_major,
        "joints": joints,
        "weights": weights,
        "bone_anims": bone_anims,
    }
