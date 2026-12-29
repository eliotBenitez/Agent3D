"""Pure-Python hybrid mesh & physics stage orchestrator (replaces blender_stage.py, zero Blender).

Delegates format I/O to mesh_io.py, physics simulation to physics.py,
and GLB serialization to glb_tools.write_scene_glb.
"""

import hashlib
import math
from pathlib import Path

from agent3d.desk import require
from agent3d.scene_common import FX_OPS
from agent3d.glb_tools import (
    _compute_vertex_normals,
    _cross,
    _dot,
    _sub,
    _topology_stats,
    _weld_mesh,
    _world_matrices,
    extract_mesh_zup,
    quat_norm,
    quat_rotate,
    read_accessor,
    read_glb,
    write_scene_glb,
)
from agent3d.mesh_io import (
    build_mat_dict,
    merge_imported_material,
    parse_glb_instanced,
    parse_glb_merged_with_pbr,
    parse_obj,
    parse_stl,
)
from agent3d.physics import run_cloth, run_rigid_body


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _euler_xyz_deg_to_quat(rx, ry, rz):
    ax, ay, az = math.radians(rx) * 0.5, math.radians(ry) * 0.5, math.radians(rz) * 0.5
    cx, sx = math.cos(ax), math.sin(ax)
    cy, sy = math.cos(ay), math.sin(ay)
    cz, sz = math.cos(az), math.sin(az)
    return quat_norm((
        cx * cy * cz + sx * sy * sz,
        sx * cy * cz - cx * sy * sz,
        cx * sy * cz + sx * cy * sz,
        cx * cy * sz - sx * sy * cz,
    ))


def _norm3(v):
    ln = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    return (v[0] / ln, v[1] / ln, v[2] / ln) if ln > 1e-12 else (0.0, 0.0, 1.0)


def _add3(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _scale3(a, s):
    return (a[0] * s, a[1] * s, a[2] * s)


def _dist(a, b):
    dx, dy, dz = a[0] - b[0], a[1] - b[1], a[2] - b[2]
    return math.sqrt(dx * dx + dy * dy + dz * dz)


def _lerp3(a, b, t):
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t)


def _neighbors(n_verts, faces):
    adj = [set() for _ in range(n_verts)]
    for a, b, c in faces:
        adj[a].add(b)
        adj[a].add(c)
        adj[b].add(a)
        adj[b].add(c)
        adj[c].add(a)
        adj[c].add(b)
    return [list(s) for s in adj]


class _MeshObj:
    def __init__(self, name, verts, faces, mat_dict, uvs=None, extras=None, shape_keys=None, pbr_bundle=None):
        self.name = name
        self.verts = [tuple(v) for v in verts]
        self.faces = [tuple(f) for f in faces]
        self.mat = mat_dict
        self.uvs = list(uvs) if uvs else []
        self.extras = dict(extras or {})
        self.shape_keys = dict(shape_keys or {})
        self.pbr_bundle = pbr_bundle
        self.sk_values = {}
        self.sk_anims = {}
        self.translation = (0.0, 0.0, 0.0)
        self.rotation = (1.0, 0.0, 0.0, 0.0)  # w, x, y, z in Z-up
        self.anim_t = []
        self.anim_r = []
        self.skin_data = None
        self.update_open()

    def update_open(self):
        is_open, _, _, _, _ = _topology_stats(self.verts, self.faces)
        if is_open:
            self.extras["a3d_open"] = True
        else:
            self.extras.pop("a3d_open", None)

    def recenter(self):
        if not self.verts:
            return (0.0, 0.0, 0.0)
        xs, ys, zs = zip(*self.verts)
        c = ((min(xs) + max(xs)) * 0.5, (min(ys) + max(ys)) * 0.5, (min(zs) + max(zs)) * 0.5)
        self.verts = [(v[0] - c[0], v[1] - c[1], v[2] - c[2]) for v in self.verts]
        for k in list(self.shape_keys):
            self.shape_keys[k] = [(v[0] - c[0], v[1] - c[1], v[2] - c[2]) for v in self.shape_keys[k]]
        # Rotate local centroid into world frame before adding to translation
        self.translation = _add3(self.translation, quat_rotate(self.rotation, c))
        return c


def _local_to_world(mo, pt):
    return _add3(quat_rotate(mo.rotation, pt), mo.translation)


def _world_to_local(mo, pt):
    dx, dy, dz = pt[0] - mo.translation[0], pt[1] - mo.translation[1], pt[2] - mo.translation[2]
    qw, qx, qy, qz = mo.rotation
    return quat_rotate((qw, -qx, -qy, -qz), (dx, dy, dz))


def _world_dir_to_local(mo, vec):
    qw, qx, qy, qz = mo.rotation
    return quat_rotate((qw, -qx, -qy, -qz), vec)


def _mesh_aabb(mo):
    ws = [_local_to_world(mo, v) for v in mo.verts]
    xs, ys, zs = zip(*ws)
    return (min(xs), max(xs), min(ys), max(ys), min(zs), max(zs))


def _falloff_weight(dist, radius, mode="smooth"):
    if dist >= radius or radius <= 1e-9:
        return 0.0
    t = dist / radius
    if mode == "sharp":
        return (1.0 - t) ** 2
    if mode == "sphere":
        return math.sqrt(max(0.0, 1.0 - t * t))
    return (1.0 - t * t) ** 2


def _apply_sculpt(coords, normals, adj, center, radius, brush, strength, delta=None, falloff="smooth"):
    indices = [i for i, co in enumerate(coords) if _dist(co, center) < radius]
    if not indices:
        return
    if brush == "flatten":
        w_sum = 0.0
        ap = [0.0, 0.0, 0.0]
        an = [0.0, 0.0, 0.0]
        for i in indices:
            w = _falloff_weight(_dist(coords[i], center), radius, falloff)
            for k in range(3):
                ap[k] += coords[i][k] * w
                an[k] += normals[i][k] * w
            w_sum += w
        if w_sum <= 1e-9:
            return
        avg_p = tuple(x / w_sum for x in ap)
        avg_n = _norm3(tuple(x for x in an))
        alpha = max(0.0, min(1.0, abs(strength)))
        for i in indices:
            w = _falloff_weight(_dist(coords[i], center), radius, falloff) * alpha
            proj = _dot(_sub(coords[i], avg_p), avg_n)
            coords[i] = _sub(coords[i], _scale3(avg_n, proj * w))
    elif brush == "smooth":
        alpha = max(0.0, min(1.0, abs(strength)))
        orig = list(coords)
        for i in indices:
            nbrs = adj[i]
            if not nbrs:
                continue
            avg = (
                sum(orig[j][0] for j in nbrs) / len(nbrs),
                sum(orig[j][1] for j in nbrs) / len(nbrs),
                sum(orig[j][2] for j in nbrs) / len(nbrs),
            )
            w = _falloff_weight(_dist(orig[i], center), radius, falloff) * alpha
            coords[i] = _lerp3(orig[i], avg, w)
    elif brush == "inflate":
        for i in indices:
            w = _falloff_weight(_dist(coords[i], center), radius, falloff)
            coords[i] = _add3(coords[i], _scale3(normals[i], w * strength * radius * 0.5))
    elif brush == "grab":
        for i in indices:
            w = _falloff_weight(_dist(coords[i], center), radius, falloff)
            mv = delta if delta is not None else _scale3(normals[i], strength * radius * 0.5)
            coords[i] = _add3(coords[i], _scale3(mv, w))
    elif brush == "pinch":
        for i in indices:
            w = _falloff_weight(_dist(coords[i], center), radius, falloff)
            t = max(-0.9, min(0.9, w * strength * 0.5))
            coords[i] = _lerp3(coords[i], center, t)


def _laplacian_relax(verts, faces, idxs, iters, factor):
    adj = _neighbors(len(verts), faces)
    out = list(verts)
    for _ in range(iters):
        orig = list(out)
        for i in idxs:
            nbrs = adj[i]
            if not nbrs:
                continue
            avg = (
                sum(orig[j][0] for j in nbrs) / len(nbrs),
                sum(orig[j][1] for j in nbrs) / len(nbrs),
                sum(orig[j][2] for j in nbrs) / len(nbrs),
            )
            out[i] = _lerp3(orig[i], avg, factor)
    return out


def _subdivide_mesh(verts, faces, cuts=1, smoothness=0.0):
    verts = list(verts)
    faces = list(faces)
    for _ in range(max(1, cuts)):
        edge_mid = {}

        def mid(a, b):
            k = (a, b) if a < b else (b, a)
            if k not in edge_mid:
                edge_mid[k] = len(verts)
                verts.append(_lerp3(verts[a], verts[b], 0.5))
            return edge_mid[k]

        new_faces = []
        for a, b, c in faces:
            ab = mid(a, b)
            bc = mid(b, c)
            ca = mid(c, a)
            new_faces.extend([(a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)])
        faces = new_faces
        if smoothness > 0.0:
            verts = _laplacian_relax(verts, faces, range(len(verts)), 1, smoothness * 0.45)
    return verts, faces


def _solidify_mesh(verts, faces, thickness, offset=0.0):
    verts = list(verts)
    faces = list(faces)
    normals = _compute_vertex_normals(verts, faces)
    n0 = len(verts)
    shift_out = thickness * (offset + 1.0) * 0.5
    shift_in = thickness * (offset - 1.0) * 0.5
    outer = [_add3(verts[i], _scale3(normals[i], shift_out)) for i in range(n0)]
    inner = [_add3(verts[i], _scale3(normals[i], shift_in)) for i in range(n0)]
    new_verts = outer + inner
    new_faces = list(faces) + [(c + n0, b + n0, a + n0) for a, b, c in faces]
    edge_cnt = {}
    for a, b, c in faces:
        for u, v in ((a, b), (b, c), (c, a)):
            k = (u, v) if u < v else (v, u)
            edge_cnt[k] = edge_cnt.get(k, 0) + 1
    for a, b, c in faces:
        for u, v in ((a, b), (b, c), (c, a)):
            k = (u, v) if u < v else (v, u)
            if edge_cnt[k] == 1:
                new_faces.append((v, u, u + n0))
                new_faces.append((v, u + n0, v + n0))
    return new_verts, new_faces


def _uv_unwrap(verts, faces, method="smart"):
    normals = _compute_vertex_normals(verts, faces)
    xs, ys, zs = zip(*verts)
    cx = (min(xs) + max(xs)) * 0.5
    cy = (min(ys) + max(ys)) * 0.5
    cz = (min(zs) + max(zs)) * 0.5
    sx = max(1e-6, max(xs) - min(xs))
    sy = max(1e-6, max(ys) - min(ys))
    sz = max(1e-6, max(zs) - min(zs))
    uvs = []
    for v, n in zip(verts, normals):
        dx, dy, dz = v[0] - cx, v[1] - cy, v[2] - cz
        if method == "sphere":
            ln = math.sqrt(dx * dx + dy * dy + dz * dz) or 1.0
            u = 0.5 + math.atan2(dy, dx) / (2.0 * math.pi)
            vv = 0.5 - math.asin(max(-1.0, min(1.0, dz / ln))) / math.pi
        elif method == "cylinder":
            u = 0.5 + math.atan2(dy, dx) / (2.0 * math.pi)
            vv = (v[2] - min(zs)) / sz
        else:
            ax, ay, az = abs(n[0]), abs(n[1]), abs(n[2])
            if az >= ax and az >= ay:
                u = (v[0] - min(xs)) / sx
                vv = (v[1] - min(ys)) / sy
            elif ax >= ay:
                u = (v[1] - min(ys)) / sy
                vv = (v[2] - min(zs)) / sz
            else:
                u = (v[0] - min(xs)) / sx
                vv = (v[2] - min(zs)) / sz
        uvs.append((float(u), float(vv)))
    return uvs


def _extract_preserved_anims(gltf, bin_bytes):
    """Extract raw glTF TRS animations from base_glb so non-overridden nodes keep their motion."""
    nodes = gltf.get("nodes") or []
    preserved = []
    for anim in gltf.get("animations") or []:
        aname = anim.get("name", "base_anim")
        samplers = anim.get("samplers") or []
        for ch in anim.get("channels") or []:
            tgt = ch.get("target") or {}
            ni = tgt.get("node")
            path = tgt.get("path")
            if ni is None or path not in ("translation", "rotation", "scale"):
                continue
            sp = samplers[ch["sampler"]]
            times = read_accessor(gltf, bin_bytes, sp["input"])
            vals = read_accessor(gltf, bin_bytes, sp["output"])
            preserved.append({
                "name": aname,
                "node_name": nodes[ni].get("name", f"node_{ni}"),
                "path": path,
                "times": times,
                "values": vals,
            })
    return preserved


_SIDE_VECTORS = {
    "top": (0.0, 0.0, 1.0),
    "bottom": (0.0, 0.0, -1.0),
    "front": (0.0, -1.0, 0.0),
    "back": (0.0, 1.0, 0.0),
    "left": (-1.0, 0.0, 0.0),
    "right": (1.0, 0.0, 0.0),
}


def run_mesh_stage(root, doc, base_glb, out_glb):
    """Execute imports and typed mesh/FX ops purely in Python (zero Blender, zero Bob)."""
    root = Path(root).resolve()
    ops = doc.get("blender_ops") or []
    fx_ops = [op for op in ops if op.get("op") in FX_OPS]
    mesh_ops = [op for op in ops if op.get("op") not in FX_OPS]

    objs = {}
    skinned_oids = set()
    preserved_anims = []
    if base_glb is not None and Path(base_glb).exists():
        gltf, bin_bytes = read_glb(base_glb)
        wms = _world_matrices(gltf)
        preserved_anims = _extract_preserved_anims(gltf, bin_bytes)
        for ni, node in enumerate(gltf.get("nodes") or []):
            if "mesh" not in node:
                continue
            name = node.get("name", "")
            if not name.startswith("p_"):
                continue
            oid = name[2:]
            if "skin" in node:
                skinned_oids.add(oid)
            info = extract_mesh_zup(gltf, bin_bytes, ni, wms[ni])
            item_cfg = (doc.get("objects") or {}).get(oid) or {}
            mat_d = build_mat_dict(oid, item_cfg, doc.get("params"))
            mo = _MeshObj(name, info["local_verts"], info["faces"], mat_d, uvs=info["uvs"], extras=info["extras"])
            mo.translation = tuple(info["origin"])
            mo.rotation = tuple(info["q"])
            objs[oid] = mo

    # Reject destructive mesh ops targeting skinned/rigged base nodes
    for op in mesh_ops:
        tgt_id = op.get("id")
        if tgt_id in skinned_oids:
            raise ValueError(f"Cannot apply mesh operation {op.get('op')} to rigged/skinned object {tgt_id}")

    # 1. External imports (.glb, .obj, .stl)
    assets_root = (root / "assets").resolve()
    for name, imp in (doc.get("imports") or {}).items():
        asset_path = (root / imp["file"]).resolve()
        require(asset_path.parent == assets_root and asset_path.exists(), f"Missing asset for import {name}")
        require(_sha256(asset_path) == imp["sha256"], f"Damaged asset for import {name}")
        ext = asset_path.suffix.lower()
        pbr_bundle = None
        if ext == ".obj":
            verts, faces, uvs = parse_obj(asset_path)
            mat_imp = build_mat_dict(name, imp, doc.get("params"))
        elif ext == ".stl":
            verts, faces, uvs = parse_stl(asset_path)
            mat_imp = build_mat_dict(name, imp, doc.get("params"))
        elif ext == ".glb":
            _g_hdr, _g_bin = read_glb(asset_path)
            _g_nodes = [nd for nd in (_g_hdr.get("nodes") or []) if "mesh" in nd]
            _g_meshes = _g_hdr.get("meshes") or []
            _has_anims = bool(_g_hdr.get("animations"))
            _is_instanced = (
                len(_g_nodes) > len(_g_meshes)
                or any("prototype" in (nd.get("extras") or {}) for nd in _g_nodes)
                or any("instance_id" in (nd.get("extras") or {}) for nd in _g_nodes)
            )
            if (_is_instanced or _has_anims) and not imp.get("flatten"):
                inst_items = parse_glb_instanced(asset_path)
                require(bool(inst_items), f"No mesh found in import {name}")
                pbr_seen = set()
                node_name_map = {}
                for ii, item in enumerate(inst_items):
                    pkey = item["prototype"]
                    bundle = item["pbr_bundle"] if pkey not in pbr_seen else None
                    pbr_seen.add(pkey)
                    mat_i = item["mat"] if item["mat"] else merge_imported_material(pkey, imp, item["pbr_bundle"])
                    orig_name = item.get("name") or str(ii)
                    out_node_name = f"p_{name}__{orig_name}" if _has_anims else f"p_{name}__{ii}"
                    if _has_anims and item.get("name"):
                        node_name_map[item["name"]] = out_node_name
                    mo_i = _MeshObj(
                        out_node_name,
                        item["verts"],
                        item["faces"],
                        mat_i,
                        uvs=item["uvs"],
                        extras=item["extras"],
                        pbr_bundle=bundle,
                    )
                    mo_i.prototype = pkey
                    mo_i.translation = item["translation"]
                    mo_i.rotation = item["rotation"]
                    if item["scale"] is not None:
                        mo_i.scale = item["scale"]
                    objs[f"{name}__{orig_name}" if _has_anims else f"{name}__{ii}"] = mo_i
                if _has_anims:
                    for _anim_item in _extract_preserved_anims(_g_hdr, _g_bin):
                        mapped = node_name_map.get(_anim_item["node_name"])
                        if mapped is not None:
                            _anim_item["node_name"] = mapped
                            preserved_anims.append(_anim_item)
                continue
            verts, faces, uvs, pbr_bundle = parse_glb_merged_with_pbr(asset_path)
            mat_imp = merge_imported_material(name, imp, pbr_bundle)
        else:
            raise ValueError(f"Unsupported format {ext}")
        require(bool(faces), f"No mesh found in import {name}")

        if "scale" in imp:
            sc = imp["scale"]
            sx, sy, sz = sc if isinstance(sc, list) else (sc, sc, sc)
            verts = [(v[0] * sx, v[1] * sy, v[2] * sz) for v in verts]
        rq = _euler_xyz_deg_to_quat(*imp["rotate"]) if "rotate" in imp else (1.0, 0.0, 0.0, 0.0)
        tr = tuple(imp["at"]) if "at" in imp else (0.0, 0.0, 0.0)
        mo_imp = _MeshObj("p_" + name, verts, faces, mat_imp, uvs=uvs, pbr_bundle=pbr_bundle)
        if imp.get("hidden"):
            mo_imp.extras["a3d_hidden"] = True
        mo_imp.translation = tr
        mo_imp.rotation = rq
        objs[name] = mo_imp

    # 1b. Procedural Geometry Nodes DAG graphs
    geo_graphs = doc.get("geo_nodes") or {}
    if geo_graphs:
        from agent3d.geo_nodes import evaluate_geo_node_graph
        from agent3d.solid import make_resolvers

        num_fn, vec_fn = make_resolvers(doc.get("params", {}))
        for name, spec in geo_graphs.items():
            verts, faces, uvs, _stats = evaluate_geo_node_graph(spec, num_fn, vec_fn, scene_objs=objs)
            require(bool(faces), f"geo_nodes graph '{name}' produced no triangles")
            if "scale" in spec:
                sc = spec["scale"]
                sx, sy, sz = vec_fn(sc, 3) if isinstance(sc, list) else (float(num_fn(sc)),) * 3
                verts = [(v[0] * sx, v[1] * sy, v[2] * sz) for v in verts]
            rot = vec_fn(spec["rotate"], 3) if "rotate" in spec else [0.0, 0.0, 0.0]
            tr = tuple(vec_fn(spec["at"], 3)) if "at" in spec else (0.0, 0.0, 0.0)
            rq = _euler_xyz_deg_to_quat(*rot)
            mat_geo = build_mat_dict(name, spec, doc.get("params"))
            mo_geo = _MeshObj("p_" + name, verts, faces, mat_geo, uvs=uvs)
            mo_geo.translation = tr
            mo_geo.rotation = rq
            objs[name] = mo_geo

    if doc.get("modifiers") or doc.get("shader_nodes"):
        from agent3d.modeling import evaluate

        try:
            evaluate(doc, objs, skinned_oids)
        except ImportError as exc:
            raise RuntimeError("Install modeling tools with uv pip install -e '.[modeling]'") from exc

    def req_obj(oid):
        if oid not in objs:
            raise ValueError(f"Missing mesh object p_{oid}")
        return objs[oid]

    # 2. Apply typed mesh & physics ops
    for op in mesh_ops:
        kind = op["op"]
        if kind == "uv_unwrap":
            mo = req_obj(op["id"])
            mo.uvs = _uv_unwrap(mo.verts, mo.faces, method=op.get("method", "smart"))

        elif kind == "edit":
            mo = req_obj(op["id"])
            ek = op["kind"]
            if ek == "subdivide":
                mo.verts, mo.faces = _subdivide_mesh(mo.verts, mo.faces, cuts=int(op.get("cuts", 1)), smoothness=float(op.get("smoothness", 0.0)))
                mo.uvs = []
            elif ek == "smooth":
                orig_basis = list(mo.verts)
                iters = int(op.get("iterations", 4))
                factor = float(op.get("factor", 0.5))
                if "at" in op:
                    ctr = _world_to_local(mo, tuple(op["at"]))
                    rad = float(op.get("radius", 0.15))
                    idxs = [i for i, v in enumerate(mo.verts) if _dist(v, ctr) < rad]
                else:
                    idxs = list(range(len(mo.verts)))
                mo.verts = _laplacian_relax(mo.verts, mo.faces, idxs, iters, factor)
                deltas = [_sub(mo.verts[i], orig_basis[i]) for i in range(len(mo.verts))]
                for skn in list(mo.shape_keys):
                    mo.shape_keys[skn] = [_add3(mo.shape_keys[skn][i], deltas[i]) for i in range(len(mo.verts))]
            elif ek == "bevel":
                segments = int(op.get("segments", 2))
                offset = abs(float(op.get("offset", 0.008)))
                cuts = 1 if segments <= 2 else 2
                smoothness = min(0.7, offset * 18.0)
                mo.verts, mo.faces = _subdivide_mesh(mo.verts, mo.faces, cuts=cuts, smoothness=smoothness)
                mo.verts = _laplacian_relax(mo.verts, mo.faces, range(len(mo.verts)), min(segments, 4), min(0.35, offset * 12.0))
                mo.uvs = []
            elif ek == "decimate":
                ratio = float(op.get("ratio", 0.5))
                xs, ys, zs = zip(*mo.verts)
                span = max(max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs), 1e-4)
                cells = max(3, round((len(mo.verts) * ratio) ** (1 / 3) * 1.5))
                mo.verts, mo.faces = _weld_mesh(mo.verts, mo.faces, tol=span / cells)
                mo.uvs = []
            elif ek == "remesh":
                vs = float(op.get("voxel_size", 0.03))
                edge_lens = [
                    _dist(mo.verts[u], mo.verts[v])
                    for a, b, c in mo.faces[:2000]
                    for u, v in ((a, b), (b, c), (c, a))
                ]
                mean_e = sum(edge_lens) / max(1, len(edge_lens))
                if mean_e > vs * 1.4:
                    cuts = 1 if mean_e <= vs * 2.8 else 2
                    mo.verts, mo.faces = _subdivide_mesh(mo.verts, mo.faces, cuts=cuts, smoothness=0.2)
                rv, rf = _weld_mesh(mo.verts, mo.faces, tol=vs)
                if len(rf) >= 4:
                    mo.verts, mo.faces = rv, rf
                else:
                    xs, ys, zs = zip(*mo.verts)
                    span = max(max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs), 1e-4)
                    mo.verts, mo.faces = _weld_mesh(mo.verts, mo.faces, tol=span / 6.0)
                mo.uvs = []
            elif ek == "solidify":
                mo.verts, mo.faces = _solidify_mesh(mo.verts, mo.faces, float(op.get("thickness", 0.01)), float(op.get("offset", 0.0)))
                mo.uvs = []
            elif ek == "extrude_region":
                depth = float(op.get("depth", 0.03))
                if "at" in op:
                    ctr = _world_to_local(mo, tuple(op["at"]))
                    rad = float(op.get("radius", 0.08))
                    sel = [
                        fi
                        for fi, (a, b, c) in enumerate(mo.faces)
                        if _dist(
                            (
                                (mo.verts[a][0] + mo.verts[b][0] + mo.verts[c][0]) / 3,
                                (mo.verts[a][1] + mo.verts[b][1] + mo.verts[c][1]) / 3,
                                (mo.verts[a][2] + mo.verts[b][2] + mo.verts[c][2]) / 3,
                            ),
                            ctr,
                        ) < rad
                    ]
                else:
                    tgt = _world_dir_to_local(mo, _SIDE_VECTORS[op.get("side", "top")])
                    sel = [
                        fi
                        for fi, (a, b, c) in enumerate(mo.faces)
                        if _dot(_norm3(_cross(_sub(mo.verts[b], mo.verts[a]), _sub(mo.verts[c], mo.verts[a]))), tgt) > 0.7
                    ]
                if sel:
                    avg_n = [0.0, 0.0, 0.0]
                    for fi in sel:
                        a, b, c = mo.faces[fi]
                        fn = _norm3(_cross(_sub(mo.verts[b], mo.verts[a]), _sub(mo.verts[c], mo.verts[a])))
                        avg_n = [avg_n[k] + fn[k] for k in range(3)]
                    avg_n = _norm3(tuple(avg_n))
                    sel_set = set(sel)
                    remap = {}
                    edge_cnt = {}
                    for fi in sel:
                        a, b, c = mo.faces[fi]
                        for u, v in ((a, b), (b, c), (c, a)):
                            ek_e = (u, v) if u < v else (v, u)
                            edge_cnt[ek_e] = edge_cnt.get(ek_e, 0) + 1
                            if u not in remap:
                                remap[u] = len(mo.verts)
                                mo.verts.append(_add3(mo.verts[u], _scale3(avg_n, depth)))
                    new_faces = [f for fi, f in enumerate(mo.faces) if fi not in sel_set]
                    for fi in sel:
                        a, b, c = mo.faces[fi]
                        new_faces.append((remap[a], remap[b], remap[c]))
                        for u, v in ((a, b), (b, c), (c, a)):
                            ek_e = (u, v) if u < v else (v, u)
                            if edge_cnt[ek_e] == 1:
                                new_faces.append((u, v, remap[v]))
                                new_faces.append((u, remap[v], remap[u]))
                    mo.faces = new_faces
                    mo.uvs = []
            mo.update_open()

        elif kind == "sculpt":
            from agent3d.sculpt import apply_sculpt_op

            mo = req_obj(op["id"])
            apply_sculpt_op(mo, op, _world_to_local, _world_dir_to_local)

        elif kind == "shape_key":
            mo = req_obj(op["id"])
            coords = list(mo.verts)
            normals = _compute_vertex_normals(coords, mo.faces)
            adj = _neighbors(len(coords), mo.faces)
            sk_kind = op.get("kind", "inflate")
            strength = float(op.get("strength", 0.4))
            radius = float(op.get("radius", 0.25))
            if sk_kind in ("inflate", "grab", "pinch"):
                if "at" in op:
                    ctr = _world_to_local(mo, tuple(op["at"]))
                else:
                    ctr = (
                        sum(c[0] for c in coords) / max(1, len(coords)),
                        sum(c[1] for c in coords) / max(1, len(coords)),
                        sum(c[2] for c in coords) / max(1, len(coords)),
                    )
                    if "radius" not in op:
                        radius = max((_dist(c, ctr) for c in coords), default=0.25) * 1.15
                delta = _world_dir_to_local(mo, tuple(op["delta"])) if "delta" in op else None
                _apply_sculpt(coords, normals, adj, ctr, radius, sk_kind, strength, delta=delta)
            elif sk_kind == "stretch":
                ai = {"x": 0, "y": 1, "z": 2}[op.get("axis", "z")]
                mid = sum(c[ai] for c in coords) / max(1, len(coords))
                coords = [tuple(mid + (c[k] - mid) * (1.0 + strength) if k == ai else c[k] for k in range(3)) for c in coords]
            elif sk_kind == "twist":
                ax = op.get("axis", "z")
                ai = {"x": 0, "y": 1, "z": 2}[ax]
                lo = min(c[ai] for c in coords)
                hi = max(c[ai] for c in coords)
                sp = max(hi - lo, 1e-6)
                out_c = []
                for c in coords:
                    ang = strength * (((c[ai] - lo) / sp) - 0.5) * math.pi
                    ca, sa = math.cos(ang), math.sin(ang)
                    if ax == "z":
                        out_c.append((c[0] * ca - c[1] * sa, c[0] * sa + c[1] * ca, c[2]))
                    elif ax == "y":
                        out_c.append((c[0] * ca + c[2] * sa, c[1], -c[0] * sa + c[2] * ca))
                    else:
                        out_c.append((c[0], c[1] * ca - c[2] * sa, c[1] * sa + c[2] * ca))
                coords = out_c
            skn = op["name"]
            mo.shape_keys[skn] = coords
            mo.sk_values[skn] = float(op.get("value", 0.0))
            if "animate" in op:
                fps = float(op.get("fps", 24))
                mo.sk_anims[skn] = [((float(fr) - 1.0) / fps, float(val)) for fr, val in op["animate"]]

        elif kind == "rigid_body":
            run_rigid_body(op, req_obj, _mesh_aabb)

        elif kind == "cloth":
            run_cloth(op, req_obj, _mesh_aabb, _local_to_world, _world_to_local, _subdivide_mesh, _solidify_mesh)

        elif kind == "skin_rig":
            from agent3d.rigging import build_skin_rig_data
            from agent3d.solid import make_resolvers

            num_fn, vec_fn = make_resolvers(doc.get("params", {}))
            mo = req_obj(op["id"])
            mo.skin_data = build_skin_rig_data(mo, op, num_fn, vec_fn)

    if fx_ops:
        from agent3d.fx_stage import apply_fx_ops
        from agent3d.solid import make_resolvers

        num_fn, vec_fn = make_resolvers(doc.get("params", {}))
        apply_fx_ops(doc, objs, _MeshObj, num_fn, vec_fn)

    # Filter preserved base_glb animations so nodes overridden by rigid_body/keyframe aren't duplicated
    overridden = {mo.name for mo in objs.values() if mo.anim_t or mo.anim_r}
    keep_anims = [a for a in preserved_anims if a["node_name"] not in overridden]

    Path(out_glb).parent.mkdir(parents=True, exist_ok=True)
    write_scene_glb(list(objs.values()), out_glb, preserve_anims=keep_anims)
