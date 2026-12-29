"""Pure-Python / manifold3d CSG ops and GLB builder for mode=solid scenes (zero Bob)."""

from __future__ import annotations

import math
from types import SimpleNamespace

import manifold3d as m3d
import numpy as np
import trimesh as tm

from agent3d.glb_tools import (
    quat_zup_to_gltf,
    read_glb,
    write_glb,
    write_scene_glb,
    zup_to_gltf,
)
from agent3d.mesh_io import build_mat_dict
from agent3d.solid import make_resolvers
from agent3d.solid_shapes import (
    _box_mesh,
    _catmull_rom,
    _cyl_mesh,
    _manifold_to_vf,
    _parallel_transport_frames,
    _skin_rings,
    _vf_to_manifold,
    build_shape_manifold,
)


def _edge_selector_mask(t: tm.Trimesh, selector: str):
    """Return boolean mask over unique undirected edges of `t` matching selector."""
    edges_u = t.edges_unique
    if len(edges_u) == 0:
        return np.zeros(0, dtype=bool)
    e_adj = t.face_adjacency_edges
    f_adj = t.face_adjacency
    v = t.vertices
    z_max = float(v[:, 2].max())
    z_min = float(v[:, 2].min())
    z_tol = max(1e-4, (z_max - z_min) * 0.02)
    xy_ctr = np.mean(v[:, :2], axis=0)
    r_max = float(np.max(np.linalg.norm(v[:, :2] - xy_ctr, axis=1)))

    adj_map = {}
    for idx in range(len(e_adj)):
        a, b = int(e_adj[idx, 0]), int(e_adj[idx, 1])
        key = (a, b) if a < b else (b, a)
        adj_map[key] = (int(f_adj[idx, 0]), int(f_adj[idx, 1]))

    fn = t.face_normals
    fc = t.triangles_center
    mask = np.zeros(len(edges_u), dtype=bool)
    for ei, (a, b) in enumerate(edges_u):
        pa, pb = v[a], v[b]
        d = pb - pa
        ln = np.linalg.norm(d)
        if ln < 1e-12:
            continue
        du = d / ln
        key = (int(a), int(b)) if a < b else (int(b), int(a))
        pair = adj_map.get(key)
        if pair is None:
            continue
        n0, n1 = fn[pair[0]], fn[pair[1]]
        if float(np.dot(n0, n1)) > 0.995:
            continue
        if selector == "all":
            mask[ei] = True
        elif selector == "vertical":
            mask[ei] = abs(du[2]) > 0.85
        elif selector == "horizontal":
            mask[ei] = abs(du[2]) < 0.15
        elif selector == "top_rim":
            mask[ei] = abs(pa[2] - z_max) < z_tol and abs(pb[2] - z_max) < z_tol
        elif selector == "bottom_rim":
            mask[ei] = abs(pa[2] - z_min) < z_tol and abs(pb[2] - z_min) < z_tol
        elif selector == "rim":
            mask[ei] = (
                (abs(pa[2] - z_max) < z_tol and abs(pb[2] - z_max) < z_tol)
                or (abs(pa[2] - z_min) < z_tol and abs(pb[2] - z_min) < z_tol)
            )
        elif selector == "outer_rim":
            mid = 0.5 * (pa + pb)
            r = float(np.linalg.norm(mid[:2] - xy_ctr))
            mask[ei] = r > r_max * 0.7 and (abs(mid[2] - z_max) < z_tol or abs(mid[2] - z_min) < z_tol)
        elif selector == "convex":
            c0, c1 = fc[pair[0]], fc[pair[1]]
            mid = 0.5 * (pa + pb)
            mask[ei] = float(np.dot(c1 - mid, n0)) < -1e-6 or float(np.dot(c0 - mid, n1)) < -1e-6
    return mask


def _apply_bevel(man: m3d.Manifold, edges: str, width: float, segments: int) -> m3d.Manifold:
    """Apply chamfer/bevel to selected sharp edges while preserving watertightness."""
    v, f = _manifold_to_vf(man)
    t = tm.Trimesh(vertices=v, faces=f, process=True)
    if not t.is_volume or len(t.faces) == 0:
        return man

    mask = _edge_selector_mask(t, edges)
    if not np.any(mask):
        return man

    e_adj = t.face_adjacency_edges
    f_adj = t.face_adjacency
    fn = t.face_normals
    edges_u = t.edges_unique
    selected_keys = {(min(int(a), int(b)), max(int(a), int(b))) for a, b in edges_u[mask]}
    planes = []
    seen = set()
    for idx in range(len(e_adj)):
        a, b = int(e_adj[idx, 0]), int(e_adj[idx, 1])
        key = (min(a, b), max(a, b))
        if key not in selected_keys:
            continue
        f0, f1 = int(f_adj[idx, 0]), int(f_adj[idx, 1])
        n0, n1 = fn[f0], fn[f1]
        n_bis = n0 + n1
        ln = np.linalg.norm(n_bis)
        if ln < 1e-6:
            continue
        n_bis = n_bis / ln
        mid = 0.5 * (t.vertices[a] + t.vertices[b])
        dot = float(np.clip(np.dot(n0, n1), -0.999, 0.999))
        d = width * math.cos(math.acos(dot) * 0.5)
        pkey = (
            round(float(n_bis[0]), 4),
            round(float(n_bis[1]), 4),
            round(float(n_bis[2]), 4),
            round(float(np.dot(mid, n_bis) - d), 5),
        )
        if pkey in seen:
            continue
        seen.add(pkey)
        if segments <= 1:
            planes.append((n_bis, float(np.dot(mid, n_bis) - d)))
        else:
            ang_total = math.acos(dot)
            if ang_total < 1e-3:
                continue
            r = width / max(1e-4, math.tan(ang_total * 0.5))
            dist_edge = r / max(0.1, math.cos(ang_total * 0.5))
            for s in range(1, segments + 1):
                u = s / (segments + 1)
                a_vec = n0 * math.sin((1.0 - u) * ang_total) + n1 * math.sin(u * ang_total)
                a_ln = np.linalg.norm(a_vec)
                if a_ln < 1e-6:
                    continue
                nu = a_vec / a_ln
                center_proj = float(np.dot(mid - n_bis * dist_edge, nu))
                planes.append((nu, center_proj + r))

    if t.is_convex and planes:
        cur = man
        for n_vec, offset in planes:
            cur = cur.trim_by_plane([-float(n_vec[0]), -float(n_vec[1]), -float(n_vec[2])], -float(offset))
        if cur.volume() > 0:
            return cur

    try:
        from agent3d.modifiers import bevel as mod_bevel

        weights = {}
        for a, b in edges_u[mask]:
            weights[str(int(a))] = 1.0
            weights[str(int(b))] = 1.0
        bm = mod_bevel(t, width, max(1, min(32, segments)), 0.5, weights)
        cand = _vf_to_manifold(bm.vertices, bm.faces)
        if cand.volume() > 0:
            return cand
    except (ValueError, RuntimeError):
        return man
    return man


def _apply_shell(man: m3d.Manifold, thickness: float, open_top: bool) -> m3d.Manifold:
    v, _ = _manifold_to_vf(man)
    if len(v) == 0:
        return man
    lo = v.min(axis=0)
    hi = v.max(axis=0)
    ext = hi - lo
    ctr = 0.5 * (lo + hi)
    if np.any(ext <= 2.0 * thickness + 1e-6):
        return man
    sx = max(0.01, (ext[0] - 2.0 * thickness) / ext[0])
    sy = max(0.01, (ext[1] - 2.0 * thickness) / ext[1])
    if open_top:
        sz = max(0.01, (ext[2] - thickness + max(thickness, 0.01)) / ext[2])
        inner = man.translate([-float(ctr[0]), -float(ctr[1]), -float(lo[2])])
        inner = inner.scale([float(sx), float(sy), float(sz)])
        inner = inner.translate([float(ctr[0]), float(ctr[1]), float(lo[2] + thickness)])
    else:
        sz = max(0.01, (ext[2] - 2.0 * thickness) / ext[2])
        inner = man.translate([-float(ctr[0]), -float(ctr[1]), -float(ctr[2])])
        inner = inner.scale([float(sx), float(sy), float(sz)])
        inner = inner.translate([float(ctr[0]), float(ctr[1]), float(ctr[2])])
    return man - inner


def _apply_inset(man: m3d.Manifold, side: str, amount: float, depth: float) -> m3d.Manifold:
    from agent3d.solid import SIDE_NORMALS

    v, _ = _manifold_to_vf(man)
    if len(v) == 0 or abs(depth) < 1e-9:
        return man
    lo = v.min(axis=0)
    hi = v.max(axis=0)
    ext = hi - lo
    ctr = 0.5 * (lo + hi)
    sides = list(SIDE_NORMALS) if side == "all" else (["left", "right", "front", "back"] if side == "sides" else [side])
    cur = man
    for s in sides:
        nx, ny, nz = SIDE_NORMALS[s]
        ax = 0 if nx else (1 if ny else 2)
        u_ax, v_ax = (i for i in range(3) if i != ax)
        w0 = max(1e-4, float(ext[u_ax]))
        h0 = max(1e-4, float(ext[v_ax]))
        w1 = max(1e-4, w0 - 2.0 * amount)
        h1 = max(1e-4, h0 - 2.0 * amount)
        face_pos = float(hi[ax] if (nx + ny + nz) > 0 else lo[ax])
        sgn = float(nx + ny + nz)
        d_abs = abs(float(depth))
        sections = [
            (0.0, [(-w0 * 0.5, -h0 * 0.5), (w0 * 0.5, -h0 * 0.5), (w0 * 0.5, h0 * 0.5), (-w0 * 0.5, h0 * 0.5)]),
            (d_abs, [(-w1 * 0.5, -h1 * 0.5), (w1 * 0.5, -h1 * 0.5), (w1 * 0.5, h1 * 0.5), (-w1 * 0.5, h1 * 0.5)]),
        ]
        rings = [np.array([[x, y, z] for x, y in poly], dtype=np.float64) for z, poly in sections]
        frustum = _skin_rings(rings, closed=False, cap_ends=True)
        rot_map = {
            "top": None,
            "bottom": [180.0, 0.0, 0.0],
            "right": [0.0, 90.0, 0.0],
            "left": [0.0, -90.0, 0.0],
            "back": [-90.0, 0.0, 0.0],
            "front": [90.0, 0.0, 0.0],
        }
        if rot_map[s] is not None:
            frustum = frustum.rotate(rot_map[s])
        shift = [float(ctr[0]), float(ctr[1]), float(ctr[2])]
        if depth > 0:
            shift[ax] = face_pos
            cur = cur + frustum.translate(shift)
        else:
            shift[ax] = face_pos - sgn * d_abs
            flip_map = {
                "top": ([180.0, 0.0, 0.0], [0, 0, d_abs]),
                "bottom": ([180.0, 0.0, 0.0], [0, 0, -d_abs]),
                "right": ([0.0, 180.0, 0.0], [d_abs, 0, 0]),
                "left": ([0.0, 180.0, 0.0], [-d_abs, 0, 0]),
                "back": ([180.0, 0.0, 0.0], [0, d_abs, 0]),
                "front": ([180.0, 0.0, 0.0], [0, -d_abs, 0]),
            }
            r_ang, t_off = flip_map[s]
            frustum_in = frustum.rotate(r_ang).translate(t_off)
            cur = cur - frustum_in.translate(shift)
    return cur


def _apply_deform(man: m3d.Manifold, op: dict, num, vec) -> m3d.Manifold:
    v, f = _manifold_to_vf(man)
    if len(v) == 0:
        return man
    dkind = op["kind"]
    axis_name = op.get("axis", "z")
    ax = ("x", "y", "z").index(axis_name)
    lo = v.min(axis=0)
    hi = v.max(axis=0)
    span = max(1e-6, float(hi[ax] - lo[ax]))
    u = np.clip((v[:, ax] - lo[ax]) / span, 0.0, 1.0)
    if len(f) <= 64 and dkind in ("bend", "twist", "curve"):
        for _ in range(2):
            v, f = tm.remesh.subdivide(v, f)
        lo = v.min(axis=0)
        hi = v.max(axis=0)
        span = max(1e-6, float(hi[ax] - lo[ax]))
        u = np.clip((v[:, ax] - lo[ax]) / span, 0.0, 1.0)

    out = v.copy()
    i1, i2 = (ax + 1) % 3, (ax + 2) % 3
    if dkind == "taper":
        factor = float(num(op.get("factor", 0.5)))
        s = 1.0 + (factor - 1.0) * u
        c1 = 0.5 * (lo[i1] + hi[i1])
        c2 = 0.5 * (lo[i2] + hi[i2])
        out[:, i1] = c1 + (v[:, i1] - c1) * s
        out[:, i2] = c2 + (v[:, i2] - c2) * s
    elif dkind == "twist":
        ang = math.radians(float(num(op.get("angle", 45)))) * u
        c1 = 0.5 * (lo[i1] + hi[i1])
        c2 = 0.5 * (lo[i2] + hi[i2])
        dx = v[:, i1] - c1
        dy = v[:, i2] - c2
        ca, sa = np.cos(ang), np.sin(ang)
        out[:, i1] = c1 + dx * ca - dy * sa
        out[:, i2] = c2 + dx * sa + dy * ca
    elif dkind == "bend":
        ang_total = math.radians(float(num(op.get("angle", 45))))
        if abs(ang_total) > 1e-6:
            r = span / ang_total
            theta = (v[:, ax] - lo[ax]) / r
            rx = r - (v[:, i1] - 0.5 * (lo[i1] + hi[i1]))
            out[:, ax] = lo[ax] + rx * np.sin(theta)
            out[:, i1] = 0.5 * (lo[i1] + hi[i1]) + r - rx * np.cos(theta)
    elif dkind == "curve":
        path_pts = np.asarray([vec(p, 3) for p in op["path"]], dtype=np.float64)
        sample_pts, _, norms, binorms = _parallel_transport_frames(_catmull_rom(path_pts, 64))
        seg_lens = np.linalg.norm(np.diff(sample_pts, axis=0), axis=1)
        cum = np.r_[0.0, np.cumsum(seg_lens)]
        cum /= max(1e-9, cum[-1])
        c1 = 0.5 * (lo[i1] + hi[i1])
        c2 = 0.5 * (lo[i2] + hi[i2])
        for vi in range(len(v)):
            uu = float(u[vi])
            px = np.array([np.interp(uu, cum, sample_pts[:, k]) for k in range(3)])
            nv = np.array([np.interp(uu, cum, norms[:, k]) for k in range(3)])
            bv = np.array([np.interp(uu, cum, binorms[:, k]) for k in range(3)])
            nln = np.linalg.norm(nv)
            bln = np.linalg.norm(bv)
            if nln > 1e-9:
                nv /= nln
            if bln > 1e-9:
                bv /= bln
            out[vi] = px + nv * (v[vi, i1] - c1) + bv * (v[vi, i2] - c2)
    return _vf_to_manifold(out, f)


def build_solid_manifold(item: dict, num, vec) -> tuple[m3d.Manifold, np.ndarray | None]:
    """Compile a single solid recipe dict into a (Manifold, optional_smooth_normals) tuple."""
    man = build_shape_manifold(item["shape"], num, vec, build_solid_manifold)
    smooth_normals = None
    for op in item.get("ops") or []:
        k = op["op"]
        if k in ("cut", "add", "intersect"):
            tool = build_shape_manifold(op["shape"], num, vec, build_solid_manifold)
            if "rotate" in op:
                rx, ry, rz = (float(x) for x in vec(op["rotate"]))
                tool = tool.rotate([rx, ry, rz])
            a = [float(x) for x in vec(op.get("at", [0, 0, 0]))]
            if "ring" in op:
                n, r = vec(op["ring"], 2)
                n, r = int(n), float(r)
                tools = [
                    tool.translate([a[0] + r * math.cos(i * math.tau / n), a[1] + r * math.sin(i * math.tau / n), a[2]])
                    for i in range(n)
                ]
                combined = m3d.Manifold.batch_boolean(tools, m3d.OpType.Add) if len(tools) > 1 else tools[0]
            elif "line" in op:
                n, dx, dy, dz = vec(op["line"], 4)
                n = int(n)
                tools = [
                    tool.translate([a[0] + i * float(dx), a[1] + i * float(dy), a[2] + i * float(dz)])
                    for i in range(n)
                ]
                combined = m3d.Manifold.batch_boolean(tools, m3d.OpType.Add) if len(tools) > 1 else tools[0]
            else:
                combined = tool.translate(a)
            if k == "cut":
                man = man - combined
            elif k == "add":
                man = man + combined
            else:
                man = man ^ combined
        elif k == "move":
            man = man.translate([float(x) for x in vec(op["xyz"])])
        elif k == "rot":
            man = man.rotate([float(x) for x in vec(op["xyz"])])
        elif k == "scale":
            man = man.scale([float(x) for x in vec(op["xyz"])])
        elif k == "mirror":
            ax_vec = {"x": [1.0, 0.0, 0.0], "y": [0.0, 1.0, 0.0], "z": [0.0, 0.0, 1.0]}[op["axis"]]
            man = man + man.mirror(ax_vec)
        elif k == "array":
            n = int(num(op["count"]))
            sx, sy, sz = (float(x) for x in vec(op["step"]))
            copies = [man.translate([i * sx, i * sy, i * sz]) for i in range(n)]
            man = m3d.Manifold.batch_boolean(copies, m3d.OpType.Add)
        elif k == "bisect":
            nx, ny, nz = (float(x) for x in vec(op["normal"]))
            ln = math.sqrt(nx * nx + ny * ny + nz * nz) or 1.0
            off = float(num(op.get("offset", 0))) / ln
            man = man.trim_by_plane([-nx / ln, -ny / ln, -nz / ln], -off)
        elif k == "shell":
            man = _apply_shell(man, float(num(op["thickness"])), bool(op.get("open_top", True)))
        elif k == "inset":
            man = _apply_inset(man, op["side"], float(num(op["amount"])), float(num(op.get("depth", 0))))
        elif k == "bevel":
            man = _apply_bevel(man, op.get("edges", "all"), float(num(op["width"])), int(num(op.get("segments", 1))))
        elif k == "remesh":
            vs = float(num(op.get("voxel_size", 0)))
            v, f = _manifold_to_vf(man)
            t = tm.Trimesh(vertices=v, faces=f, process=True)
            pitch = vs if vs > 0 else float(t.extents.max()) / 24.0
            if pitch > 0 and float(np.prod(t.extents / pitch + 3)) <= 2000000:
                vox = t.voxelized(pitch).fill()
                rm = vox.marching_cubes.apply_transform(vox.transform)
                cand = _vf_to_manifold(rm.vertices, rm.faces)
                if cand.volume() > 0:
                    man = cand
        elif k == "smooth":
            ang = float(num(op.get("angle", 45)))
            v, f = _manifold_to_vf(man)
            t = tm.Trimesh(vertices=v, faces=f, process=False)
            smooth_normals = t.vertex_normals.tolist() if ang >= 1.0 else None
        elif k == "subsurf":
            from agent3d.modifiers import subdivide

            lvl = int(num(op.get("levels", 1)))
            v, f = _manifold_to_vf(man)
            t = tm.Trimesh(vertices=v, faces=f, process=True)
            sm = subdivide(t, lvl, 0.0)
            cand = _vf_to_manifold(sm.vertices, sm.faces)
            if cand.volume() > 0:
                man = cand
        elif k == "deform":
            man = _apply_deform(man, op, num, vec)
        else:
            raise ValueError(f"Unknown solid operation: {k}")
    return man, smooth_normals


def build_nodes_to_glb(nodes, out_glb, doc=None, cache=None):
    """Build local solid/primitive nodes natively with manifold3d and stamp TRS into GLB."""
    params = (doc or {}).get("params", {})
    num, vec = make_resolvers(params)
    objs = []
    cache_key_parts = []
    is_solid = False

    for name, o in nodes.items():
        if o.get("imported"):
            continue
        if "code" in o:
            is_solid = True
            cache_key_parts.append((name, o["code"], o.get("mat_expr", "")))
        else:
            cache_key_parts.append((name, o.get("shape", "box"), o.get("color", "#8fa4b8")))

    cache_key = tuple(cache_key_parts)
    reused = False
    if cache is not None and cache.get("key") == cache_key and cache.get("glb") and cache["glb"].exists():
        reused = True
        gltf, bin_bytes = read_glb(cache["glb"])
    else:
        for name, o in nodes.items():
            if o.get("imported"):
                continue
            if "code" in o:
                spec = o["solid_spec"]
                man, smooth_nrm = build_solid_manifold(spec, num, vec)
                verts_arr, faces_arr = _manifold_to_vf(man)
                mat_cfg = o.get("material_cfg") or {"color": o.get("color", "#8fa4b8"), "metallic": o.get("metallic", 0.1), "roughness": 0.36}
                mat_dict = build_mat_dict(name, mat_cfg, params)
            else:
                verts_arr, faces_arr = _box_mesh(1.0, 1.0, 1.0) if o["shape"] == "box" else _cyl_mesh(0.5, 1.0)
                smooth_nrm = None
                mat_dict = build_mat_dict(name, {"color": o.get("color", "#8fa4b8"), "metallic": 0.0, "roughness": 0.5}, params)
            objs.append(
                SimpleNamespace(
                    name=f"p_{name}",
                    verts=[tuple(float(x) for x in pt) for pt in verts_arr],
                    faces=[tuple(int(i) for i in tri) for tri in faces_arr],
                    normals=smooth_nrm,
                    mat=mat_dict,
                    uvs=[],
                    extras={},
                    shape_keys={},
                    sk_values={},
                    sk_anims={},
                    anim_t=[],
                    anim_r=[],
                    translation=(0.0, 0.0, 0.0),
                    rotation=(1.0, 0.0, 0.0, 0.0),
                )
            )
        target = cache["glb"] if (cache is not None and cache.get("glb")) else out_glb
        write_scene_glb(objs, target)
        if cache is not None:
            cache["key"] = cache_key
        gltf, bin_bytes = read_glb(target)

    for node in gltf.get("nodes") or []:
        nm = node.get("name", "")
        if not nm.startswith("p_"):
            continue
        oid = nm[2:]
        o = nodes.get(oid)
        if not o or o.get("imported"):
            continue
        node.pop("matrix", None)
        node["translation"] = list(zup_to_gltf(*o["center"]))
        if is_solid:
            node["rotation"] = quat_zup_to_gltf(o["q"])
            node["scale"] = [1.0, 1.0, 1.0]
        else:
            sx, sy, sz = o["size"]
            node["rotation"] = [0.0, 0.0, 0.0, 1.0]
            node["scale"] = [float(sx), float(sz), float(sy)]
    write_glb(gltf, bin_bytes, out_path=out_glb)
    return reused
