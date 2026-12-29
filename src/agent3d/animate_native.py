"""Pure-Python glTF 2.0 animation & skinning compiler (zero Bob dependency)."""

from __future__ import annotations

import math
import struct
from copy import deepcopy
from types import SimpleNamespace

import numpy as np

from agent3d.animate import validate_anim
from agent3d.desk import require
from agent3d.glb_tools import (
    quat_mul,
    quat_norm,
    quat_zup_to_gltf,
    write_glb,
    write_scene_glb,
    zup_to_gltf,
)
from agent3d.mesh_io import build_mat_dict
from agent3d.rigging import (
    _mat4_from_tr_q,
    _mat4_rigid_inv,
    _mat4_to_col_major,
    _order_bones,
    _q_from_euler_xyz_deg,
    build_preset_bones,
    compute_skin_weights,
)
from agent3d.solid import make_resolvers, orientation
from agent3d.solid_native import _manifold_to_vf, build_solid_manifold


def _ease_u(u: float, mode: str) -> float:
    u = max(0.0, min(1.0, u))
    if mode == "step":
        return 0.0
    if mode == "linear":
        return u
    if mode in ("smooth", "in_out"):
        return u * u * (3.0 - 2.0 * u)
    if mode == "in":
        return u * u
    if mode == "out":
        return 1.0 - (1.0 - u) * (1.0 - u)
    if mode == "bounce":
        n1, d1 = 7.5625, 2.75
        if u < 1.0 / d1:
            return n1 * u * u
        if u < 2.0 / d1:
            u -= 1.5 / d1
            return n1 * u * u + 0.75
        if u < 2.5 / d1:
            u -= 2.25 / d1
            return n1 * u * u + 0.9375
        u -= 2.625 / d1
        return n1 * u * u + 0.984375
    return u * u * (3.0 - 2.0 * u)


def _eval_keys(track: dict, t: float, num_fn, vec_fn, dim: int):
    raw_keys = track["keys"]
    default_ease = track.get("ease", "smooth")
    loop = bool(track.get("loop", False))
    parsed = []
    for entry in raw_keys:
        kt = float(num_fn(entry[0]))
        val = entry[1]
        if dim == 1:
            kv = [float(num_fn(val))]
        else:
            kv = [float(x) for x in (vec_fn(val, dim) if isinstance(val, list) else [num_fn(val)] * dim)]
        ease = entry[2] if len(entry) >= 3 else default_ease
        parsed.append((kt, kv, ease))
    if len(parsed) == 1:
        return parsed[0][1]
    t0, t_end = parsed[0][0], parsed[-1][0]
    if loop and t_end > t0:
        t = t0 + ((t - t0) % (t_end - t0))
    if t <= t0:
        return parsed[0][1]
    if t >= t_end:
        return parsed[-1][1]
    for i in range(len(parsed) - 1):
        a_t, a_v, _ = parsed[i]
        b_t, b_v, b_ease = parsed[i + 1]
        if a_t <= t <= b_t:
            u = _ease_u((t - a_t) / max(1e-9, b_t - a_t), b_ease)
            return [av + (bv - av) * u for av, bv in zip(a_v, b_v)]
    return parsed[-1][1]


def _eval_follow(fl: dict, t: float, num_fn, vec_fn):
    pts = [np.asarray([float(x) for x in vec_fn(p, 3)], dtype=np.float64) for p in fl["path"]]
    dur = max(1e-6, float(num_fn(fl.get("duration", 2.0))))
    off = float(num_fn(fl.get("offset", 0.0)))
    bank = float(num_fn(fl.get("bank", 0.0)))
    u = ((t / dur + off) % 1.0)
    seg_lens = [float(np.linalg.norm(pts[i + 1] - pts[i])) for i in range(len(pts) - 1)]
    total = sum(seg_lens) or 1.0
    dist = u * total
    acc = 0.0
    pos = pts[0]
    tangent = pts[1] - pts[0] if len(pts) > 1 else np.array([0.0, 1.0, 0.0])
    for i, sl in enumerate(seg_lens):
        if acc + sl >= dist or i == len(seg_lens) - 1:
            local_u = (dist - acc) / max(1e-9, sl)
            pos = pts[i] + (pts[i + 1] - pts[i]) * local_u
            tangent = pts[i + 1] - pts[i]
            break
        acc += sl
    yaw_deg = math.degrees(math.atan2(-float(tangent[0]), float(tangent[1])))
    return tuple(float(x) for x in pos), (0.0, bank, yaw_deg)


def _eval_bone_clip_rotation(bname: str, clip_pose: dict, t: float, dur: float, num_fn, vec_fn):
    phase = (t / max(1e-6, dur)) * math.tau
    cyc = clip_pose.get("cycle")
    rx, ry, rz = 0.0, 0.0, 0.0
    if cyc == "idle":
        if bname in ("spine", "chest"):
            rx = 1.8 * math.sin(phase)
        elif bname == "head":
            rx = 2.0 * math.sin(phase + 0.4)
            rz = 3.0 * math.sin(phase * 0.5)
        elif bname in ("arm_l", "arm_r"):
            ry = (4.0 if bname == "arm_l" else -4.0) * math.sin(phase)
    elif cyc == "walk":
        style = float(num_fn(clip_pose.get("style", 1.0)))
        if bname == "thigh_l":
            rx = 26.0 * style * math.sin(phase)
        elif bname == "thigh_r":
            rx = -26.0 * style * math.sin(phase)
        elif bname == "shin_l":
            rx = -22.0 * style * max(0.0, math.sin(phase + 0.6))
        elif bname == "shin_r":
            rx = -22.0 * style * max(0.0, -math.sin(phase + 0.6))
        elif bname == "arm_l":
            rx = -22.0 * style * math.sin(phase)
        elif bname == "arm_r":
            rx = 22.0 * style * math.sin(phase)
        elif bname == "spine":
            rz = 5.0 * style * math.sin(phase)
    # Explicit bone overrides (static angles or keyframe track)
    bones_cfg = clip_pose.get("bones") or {}
    if bname in bones_cfg:
        bspec = bones_cfg[bname]
        if isinstance(bspec, dict) and "keys" in bspec:
            rx, ry, rz = _eval_keys(bspec, t, num_fn, vec_fn, dim=3)
        elif isinstance(bspec, list):
            rx, ry, rz = (float(x) for x in vec_fn(bspec, 3))
    return _q_from_euler_xyz_deg(rx, ry, rz)


def _build_rig_skin_data(rid: str, rspec: dict, verts, num_fn, vec_fn, clip_names, fps: int, frames: int, bound_bones=None):
    if "preset" in rspec:
        raw_sz = float(num_fn(rspec.get("size", 1.7)))
        rig_scale = (raw_sz / 1.75) if rspec["preset"] == "biped" else raw_sz
        raw_bones = build_preset_bones(rspec["preset"], rig_scale)
        for b in rspec.get("add") or []:
            raw_bones.append(
                {
                    "name": b["name"],
                    "head": tuple(float(x) for x in vec_fn(b["head"], 3)),
                    "tail": tuple(float(x) for x in vec_fn(b["tail"], 3)),
                    "parent": b["parent"],
                }
            )
    else:
        raw_bones = []
        for b in rspec["bones"]:
            head = (0.0, 0.0, 0.0) if b["head"] == 0 else tuple(float(x) for x in vec_fn(b["head"], 3))
            tail = tuple(float(x) for x in vec_fn(b["tail"], 3))
            parent = None if b["parent"] in (0, None, "") else b["parent"]
            raw_bones.append({"name": b["name"], "head": head, "tail": tail, "parent": parent})

    bones = _order_bones(raw_bones)
    name_to_idx = {b["name"]: i for i, b in enumerate(bones)}
    children = [[] for _ in bones]
    root_indices = []
    rest_trans_gltf = []
    ibm_col_major = []
    for i, b in enumerate(bones):
        p = b.get("parent")
        if p and p in name_to_idx:
            pi = name_to_idx[p]
            children[pi].append(i)
            phead = bones[pi]["head"]
            rel = (b["head"][0] - phead[0], b["head"][1] - phead[1], b["head"][2] - phead[2])
        else:
            root_indices.append(i)
            rel = b["head"]
        rest_trans_gltf.append(list(zup_to_gltf(*rel)))
        # Inverse bind matrix in glTF Y-up space (translation only rest pose)
        world_m = _mat4_from_tr_q(zup_to_gltf(*b["head"]), (1.0, 0.0, 0.0, 0.0))
        ibm_col_major.append(_mat4_to_col_major(_mat4_rigid_inv(world_m)))

    if bound_bones:
        bset = [bound_bones] if isinstance(bound_bones, str) else list(bound_bones)
        allowed = [name_to_idx[bn] for bn in bset if bn in name_to_idx]
        if allowed:
            bi0 = allowed[0]
            joints = [(bi0, 0, 0, 0) for _ in verts]
            weights = [(1.0, 0.0, 0.0, 0.0) for _ in verts]
        else:
            joints, weights = compute_skin_weights(verts, bones)
    else:
        joints, weights = compute_skin_weights(verts, bones)

    # Build clip-keyed bone rotation tracks
    pose_spec = rspec.get("pose") or {}
    clip_poses = pose_spec.get("clips") or {}
    dur = max(1e-3, frames / float(max(1, fps)))
    sample_n = max(4, min(frames, 24))
    ts = [round(dur * k / (sample_n - 1), 6) for k in range(sample_n)]
    clips_tracks = {}
    for cname in clip_names:
        cpose = clip_poses.get(cname) or {k: v for k, v in pose_spec.items() if k != "clips"}
        b_tracks = {}
        for i, b in enumerate(bones):
            b_tracks[i] = [(t, _eval_bone_clip_rotation(b["name"], cpose, t, dur, num_fn, vec_fn)) for t in ts]
        clips_tracks[cname] = b_tracks

    return {
        "name": rid,
        "bones": bones,
        "children": children,
        "root_indices": root_indices,
        "rest_translations_gltf": rest_trans_gltf,
        "ibm_col_major": ibm_col_major,
        "joints": joints,
        "weights": weights,
        "clips_tracks": clips_tracks,
    }


def build_animated_scene_glb(doc, nodes, out_glb, clip_filter=None):
    """Build an animated/rigged solid scene directly into glTF 2.0 (zero Bob)."""
    params = (doc or {}).get("params", {})
    num_fn, vec_fn = make_resolvers(params)
    meta = validate_anim(doc, num_fn, vec_fn)
    if clip_filter is not None:
        require(isinstance(clip_filter, str), "Invalid clip name")
        require(clip_filter in (meta["clips"] or []), f"Unknown clip: {clip_filter}")

    fps = int(meta["fps"])
    frames = int(meta["frames"])
    dur = max(1e-3, frames / float(max(1, fps)))
    raw_clips = meta["clips"] or []
    export_clips = [clip_filter] if clip_filter else (list(raw_clips) if raw_clips else ["anim"])
    rigs_cfg = doc.get("rigs") or {}
    items = doc.get("objects") or {}

    objs = []
    # Keep track of rig clip animations to emit cleanly after write_scene_glb
    rig_skins = []
    obj_tracks = {}

    for name, o in nodes.items():
        if o.get("imported"):
            continue
        item = items[name]
        man, smooth_nrm = build_solid_manifold(o["solid_spec"], num_fn, vec_fn)
        verts_arr, faces_arr = _manifold_to_vf(man)
        verts = [tuple(float(x) for x in pt) for pt in verts_arr]
        faces = [tuple(int(i) for i in tri) for tri in faces_arr]
        mat_cfg = o.get("material_cfg") or {"color": o.get("color", "#8fa4b8"), "metallic": o.get("metallic", 0.1), "roughness": 0.36}
        mat_dict = build_mat_dict(name, mat_cfg, params)

        rig_bind = item.get("rig")
        base_pos = tuple(float(x) for x in (vec_fn(item.get("at", [0, 0, 0]), 3) if rig_bind else o["center"]))
        base_q = tuple(float(x) for x in (orientation(vec_fn(item.get("rotate", [0, 0, 0]), 3)) if rig_bind else o["q"]))
        anim = item.get("animate") or {}
        rid = rig_bind if isinstance(rig_bind, str) else (rig_bind or {}).get("id")
        skinned = bool(rig_bind and rid in rigs_cfg)
        # Placement precedes animated scale/rotation. Keep the local offset
        # inside the mesh so components rotate together about the same pivot,
        # including between keyframes. Skins likewise expect bind-space vertices.
        if skinned or "rotate" in anim or "scale" in anim:
            placement = np.asarray(_mat4_from_tr_q(base_pos, base_q))
            rotation = placement[:3, :3]
            verts = (verts_arr @ rotation.T + placement[:3, 3]).tolist()
            if smooth_nrm:
                smooth_nrm = (np.asarray(smooth_nrm) @ rotation.T).tolist()
            base_pos = (0.0, 0.0, 0.0)
            base_q = (1.0, 0.0, 0.0, 0.0)

        skin_data_for_obj = None
        if skinned:
            skin_data = _build_rig_skin_data(
                rid,
                rigs_cfg[rid],
                verts,
                num_fn,
                vec_fn,
                export_clips,
                fps,
                frames,
                bound_bones=rig_bind.get("bones") if isinstance(rig_bind, dict) else None,
            )
            rig_skins.append((f"p_{name}", rid, skin_data))
            if len([r_id for _, r_id, _ in rig_skins if r_id == rid]) == 1:
                skin_data_for_obj = dict(skin_data, bone_anims=None, clip=export_clips[0])
        if anim:
            sample_n = max(4, min(frames, 48))
            ts = [round(dur * k / (sample_n - 1), 6) for k in range(sample_n)]
            t_track = []
            r_track = []
            s_track = []
            for t in ts:
                px, py, pz = base_pos
                q_cur = base_q
                sc = (1.0, 1.0, 1.0)
                if "scale" in anim:
                    first = anim["scale"]["keys"][0][1]
                    dim = 3 if isinstance(first, list) else 1
                    sv = _eval_keys(anim["scale"], t, num_fn, vec_fn, dim)
                    sc = (sv[0], sv[0], sv[0]) if dim == 1 else tuple(sv)
                if "rotate" in anim:
                    rot = anim["rotate"]
                    if isinstance(rot, dict) and "spin" in rot:
                        sx, sy, sz = (float(x) for x in vec_fn(rot["spin"], 3))
                        dq = _q_from_euler_xyz_deg(sx * t, sy * t, sz * t)
                    else:
                        rx, ry, rz = _eval_keys(rot, t, num_fn, vec_fn, 3)
                        dq = _q_from_euler_xyz_deg(rx, ry, rz)
                    q_cur = quat_norm(quat_mul(dq, q_cur))
                if "move" in anim:
                    dx, dy, dz = _eval_keys(anim["move"], t, num_fn, vec_fn, 3)
                    px, py, pz = px + dx, py + dy, pz + dz
                if "follow" in anim:
                    fpos, feu = _eval_follow(anim["follow"], t, num_fn, vec_fn)
                    px, py, pz = fpos
                    q_cur = quat_norm(quat_mul(_q_from_euler_xyz_deg(*feu), base_q))
                t_track.append((t, (px, py, pz)))
                r_track.append((t, q_cur))
                if "scale" in anim:
                    s_track.append((t, sc))
            obj_tracks[f"p_{name}"] = {"t": t_track, "r": r_track, "s": s_track}

        objs.append(
            SimpleNamespace(
                name=f"p_{name}",
                verts=verts,
                faces=faces,
                normals=smooth_nrm,
                mat=mat_dict,
                uvs=[],
                extras={},
                shape_keys={},
                sk_values={},
                sk_anims={},
                anim_t=[],
                anim_r=[],
                skin_data=skin_data_for_obj,
                translation=base_pos,
                rotation=base_q,
            )
        )

    # First serialize base meshes + first skin per rig
    write_scene_glb(objs, out_glb)

    # Post-process GLB to attach clean multi-clip animations (both node tracks and shared rig skins)
    from agent3d.glb_tools import read_glb

    gltf, bin_bytes = read_glb(out_glb)
    buf = bytearray(bin_bytes)

    def pad4():
        rem = len(buf) % 4
        if rem:
            buf.extend(b"\x00" * (4 - rem))

    def add_acc(fmt, count, acc_type, comp_type, data, include_minmax=False):
        pad4()
        off = len(buf)
        raw = struct.pack(fmt, *data)
        buf.extend(raw)
        bv_i = len(gltf["bufferViews"])
        gltf["bufferViews"].append({"buffer": 0, "byteOffset": off, "byteLength": len(raw)})
        acc = {"bufferView": bv_i, "componentType": comp_type, "count": count, "type": acc_type}
        if include_minmax and data:
            acc["min"] = [float(min(data))]
            acc["max"] = [float(max(data))]
        idx = len(gltf["accessors"])
        gltf["accessors"].append(acc)
        return idx

    node_idx = {n.get("name"): i for i, n in enumerate(gltf.get("nodes") or [])}
    animations = gltf.setdefault("animations", [])

    # Emit one glTF animation per clip (merging rig bone tracks + object tracks)
    primary_rig_by_id = {}
    for obj_name, rid, sdata in rig_skins:
        if rid not in primary_rig_by_id:
            primary_rig_by_id[rid] = (obj_name, sdata)
        else:
            # Attach JOINTS_0/WEIGHTS_0 and share the primary rig's glTF skin index.
            p_obj_name, _ = primary_rig_by_id[rid]
            p_ni = node_idx.get(p_obj_name)
            cur_ni = node_idx.get(obj_name)
            if p_ni is None or cur_ni is None:
                continue
            skin_idx = gltf["nodes"][p_ni].get("skin")
            if skin_idx is None:
                continue
            cur_node = gltf["nodes"][cur_ni]
            cur_node["skin"] = skin_idx
            cur_node["translation"] = [0.0, 0.0, 0.0]
            cur_node["rotation"] = [0.0, 0.0, 0.0, 1.0]
            prim = gltf["meshes"][cur_node["mesh"]]["primitives"][0]
            j_flat = [int(v) for j in sdata["joints"] for v in j]
            w_flat = [float(v) for w in sdata["weights"] for v in w]
            prim["attributes"]["JOINTS_0"] = add_acc(f"<{len(j_flat)}H", len(sdata["joints"]), "VEC4", 5123, j_flat)
            prim["attributes"]["WEIGHTS_0"] = add_acc(f"<{len(w_flat)}f", len(sdata["weights"]), "VEC4", 5126, w_flat)

    for cname in export_clips:
        samplers = []
        channels = []
        # Rig bone channels
        for rid, (p_obj_name, sdata) in primary_rig_by_id.items():
            b_tracks = sdata["clips_tracks"].get(cname) or {}
            for bi, track in sorted(b_tracks.items()):
                bname = sdata["bones"][bi]["name"]
                jname = f"j_{p_obj_name}_{bname}"
                jni = node_idx.get(jname)
                if jni is None or not track:
                    continue
                ts = [float(t) for t, _ in track]
                qs = [float(c) for _, q in track for c in quat_zup_to_gltf(q)]
                in_acc = add_acc(f"<{len(ts)}f", len(ts), "SCALAR", 5126, ts, include_minmax=True)
                out_acc = add_acc(f"<{len(qs)}f", len(track), "VEC4", 5126, qs)
                si = len(samplers)
                samplers.append({"input": in_acc, "output": out_acc, "interpolation": "LINEAR"})
                channels.append({"sampler": si, "target": {"node": jni, "path": "rotation"}})

        # Object transform channels
        for obj_name, trk in obj_tracks.items():
            ni = node_idx.get(obj_name)
            if ni is None:
                continue
            # Static glTF consumers use node TRS without sampling the clip.
            node = gltf["nodes"][ni]
            if trk["t"]:
                ts = [float(t) for t, _ in trk["t"]]
                vs = [float(c) for _, v in trk["t"] for c in zup_to_gltf(*v)]
                node["translation"] = vs[:3]
                in_acc = add_acc(f"<{len(ts)}f", len(ts), "SCALAR", 5126, ts, include_minmax=True)
                out_acc = add_acc(f"<{len(vs)}f", len(trk["t"]), "VEC3", 5126, vs)
                si = len(samplers)
                samplers.append({"input": in_acc, "output": out_acc, "interpolation": "LINEAR"})
                channels.append({"sampler": si, "target": {"node": ni, "path": "translation"}})
            if trk["r"]:
                ts = [float(t) for t, _ in trk["r"]]
                qs = [float(c) for _, q in trk["r"] for c in quat_zup_to_gltf(q)]
                node["rotation"] = qs[:4]
                in_acc = add_acc(f"<{len(ts)}f", len(ts), "SCALAR", 5126, ts, include_minmax=True)
                out_acc = add_acc(f"<{len(qs)}f", len(trk["r"]), "VEC4", 5126, qs)
                si = len(samplers)
                samplers.append({"input": in_acc, "output": out_acc, "interpolation": "LINEAR"})
                channels.append({"sampler": si, "target": {"node": ni, "path": "rotation"}})
            if trk["s"]:
                ts = [float(t) for t, _ in trk["s"]]
                vs = [float(c) for _, v in trk["s"] for c in (v[0], v[2], v[1])]
                node["scale"] = vs[:3]
                in_acc = add_acc(f"<{len(ts)}f", len(ts), "SCALAR", 5126, ts, include_minmax=True)
                out_acc = add_acc(f"<{len(vs)}f", len(trk["s"]), "VEC3", 5126, vs)
                si = len(samplers)
                samplers.append({"input": in_acc, "output": out_acc, "interpolation": "LINEAR"})
                channels.append({"sampler": si, "target": {"node": ni, "path": "scale"}})

        if channels:
            animations.append({"name": cname, "samplers": samplers, "channels": channels})

    gltf["buffers"][0]["byteLength"] = len(buf)
    write_glb(gltf, bytes(buf), out_path=out_glb)
    return meta


def _interp_vec(track, t):
    if not track:
        return None
    if t <= track[0][0]:
        return track[0][1]
    if t >= track[-1][0]:
        return track[-1][1]
    for i in range(len(track) - 1):
        t0, v0 = track[i]
        t1, v1 = track[i + 1]
        if t0 <= t <= t1:
            u = (t - t0) / max(1e-9, t1 - t0)
            return tuple(a + (b - a) * u for a, b in zip(v0, v1))
    return track[-1][1]


def _interp_quat(track, t):
    if not track:
        return None
    if t <= track[0][0]:
        return track[0][1]
    if t >= track[-1][0]:
        return track[-1][1]
    for i in range(len(track) - 1):
        t0, q0 = track[i]
        t1, q1 = track[i + 1]
        if t0 <= t <= t1:
            u = (t - t0) / max(1e-9, t1 - t0)
            dot = sum(a * b for a, b in zip(q0, q1))
            if dot < 0.0:
                q1 = tuple(-b for b in q1)
            q = tuple(a + (b - a) * u for a, b in zip(q0, q1))
            ln = math.sqrt(sum(c * c for c in q)) or 1.0
            return tuple(c / ln for c in q)
    return track[-1][1]


def _apply_skinning_frame(gltf, base_bin):
    """Evaluate glTF linear blend skinning on CPU into a frame binary buffer."""
    skins = gltf.get("skins") or []
    if not skins:
        return base_bin
    from agent3d.glb_tools import _world_matrices, read_accessor

    nodes = gltf.get("nodes") or []
    has_skinned = any("skin" in nd and "mesh" in nd for nd in nodes)
    if not has_skinned:
        return base_bin

    wms = _world_matrices(gltf)
    buf = bytearray(base_bin)
    accessors = gltf.get("accessors") or []
    buffer_views = gltf.get("bufferViews") or []

    for nd in nodes:
        if "skin" not in nd or "mesh" not in nd:
            continue
        skin = skins[nd["skin"]]
        joint_ids = skin.get("joints") or []
        ibm_list = read_accessor(gltf, base_bin, skin["inverseBindMatrices"])
        j_mats = []
        for ji, ibm in zip(joint_ids, ibm_list):
            # glTF stores MAT4 in column-major order
            wm = np.asarray(wms[ji], dtype=np.float64).reshape(4, 4, order="F")
            im = np.asarray(ibm, dtype=np.float64).reshape(4, 4, order="F")
            j_mats.append(wm @ im)
        if not j_mats:
            continue
        j_mats = np.stack(j_mats, axis=0)

        for prim in gltf["meshes"][nd["mesh"]]["primitives"]:
            attrs = prim.get("attributes") or {}
            if "JOINTS_0" not in attrs or "WEIGHTS_0" not in attrs or "POSITION" not in attrs:
                continue
            pos = np.asarray(read_accessor(gltf, base_bin, attrs["POSITION"]), dtype=np.float64)
            joints = np.asarray(read_accessor(gltf, base_bin, attrs["JOINTS_0"]), dtype=np.int64)
            weights = np.asarray(read_accessor(gltf, base_bin, attrs["WEIGHTS_0"]), dtype=np.float64)
            # Compute blended 4x4 skinning matrix per vertex: (N, 4, 4)
            w_sum = np.maximum(weights.sum(axis=1, keepdims=True), 1e-8)
            wn = weights / w_sum
            skinned = np.zeros_like(pos)
            ones = np.ones((len(pos), 1), dtype=np.float64)
            pos_h = np.hstack([pos, ones])
            for k in range(4):
                wk = wn[:, k : k + 1]
                jk = np.clip(joints[:, k], 0, len(j_mats) - 1)
                mk = j_mats[jk]
                transformed = np.einsum("nij,nj->ni", mk, pos_h)[:, :3]
                skinned += wk * transformed

            pos_acc = accessors[attrs["POSITION"]]
            bv = buffer_views[pos_acc["bufferView"]]
            start = bv.get("byteOffset", 0) + pos_acc.get("byteOffset", 0)
            packed = np.asarray(skinned, dtype=np.float32).tobytes()
            if start + len(packed) <= len(buf):
                buf[start : start + len(packed)] = packed
    return bytes(buf)


def _read_exact(stream, nbytes):
    chunks = []
    remaining = nbytes
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            raise RuntimeError("native_photo worker closed stdout unexpectedly")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _node_prim_mats(gltf_doc):
    """Return list of 4x4 column-major world matrices in exact `_write_scene` primitive order."""
    from agent3d.glb_tools import _world_matrices

    # Native vertices are already in Z-up. Express both ends of each
    # transform in that basis before computing world-space frame deltas.
    z_up = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])
    wms = _world_matrices(gltf_doc)
    mats = []
    for i, node in enumerate(gltf_doc.get("nodes") or []):
        if "mesh" not in node:
            continue
        m = np.asarray(wms[i], dtype=np.float64).reshape(4, 4, order="F")
        m = z_up @ m @ z_up.T
        for _ in gltf_doc["meshes"][node["mesh"]]["primitives"]:
            mats.append(m)
    return mats


def render_glb_video(
    glb_path,
    doc,
    out_path,
    fmt="gif",
    frames=16,
    size="480x360",
    fps=16,
    spp=4,
    clip=None,
    timeout=600,
):
    """Render an animated GLB to GIF or MP4 natively via agent3d + Pillow/ffmpeg (zero Bob)."""
    import io
    import shutil
    import subprocess
    import tempfile
    from pathlib import Path

    from PIL import Image

    from agent3d.glb_tools import read_accessor, read_glb
    from agent3d.native_photo import (
        _agx_config,
        _auto_scene_from_glb,
        _executable,
        _write_scene,
        render_native,
    )
    from agent3d.scene_common import validate_render_size

    require(fmt in ("gif", "mp4"), "Format must be gif or mp4")
    w, h = validate_render_size(size, max_dim=1920)
    require(type(frames) == int and 2 <= frames <= 100000, "Frames must be 2..100000")
    require(type(fps) == int and 1 <= fps <= 60, "fps must be 1..60")
    require(type(spp) == int and 1 <= spp <= 128, "spp must be 1..128")
    if fmt == "mp4":
        require(shutil.which("ffmpeg") is not None, "ffmpeg не найден для экспорта MP4")

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    gltf, bin_bytes = read_glb(glb_path)
    base_nodes = deepcopy(gltf.get("nodes") or [])
    has_skinned = any("skin" in nd and "mesh" in nd for nd in base_nodes)

    tracks = {}
    for anim in gltf.get("animations") or []:
        if clip and anim.get("name") != clip:
            continue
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
            tracks.setdefault(ni, {})[path] = [(float(t), tuple(float(c) for c in v)) for t, v in zip(times, vals)]

    params = (doc or {}).get("params", {})
    num_fn, vec_fn = make_resolvers(params)
    cam_anim = ((doc or {}).get("animation") or {}).get("camera") or None
    raw_scene = dict((doc or {}).get("scene") or {})
    if "camera" not in raw_scene and not cam_anim:
        auto = _auto_scene_from_glb(glb_path)
        raw_scene = {**auto, **raw_scene}
        if not raw_scene.get("lights"):
            raw_scene["lights"] = auto["lights"]
        if not raw_scene.get("world"):
            raw_scene["world"] = auto["world"]
    doc_base = dict(doc or {}, scene=raw_scene)
    scene_cam = raw_scene.get("camera")
    render_cfg = raw_scene.get("render") or {}
    vulkan = render_cfg.get("engine") == "agent3d_gpu"
    render_spp = max(2, min(spp, 16))

    def eval_frame(fi):
        t = fi / float(fps)
        cur_nodes = deepcopy(base_nodes)
        for ni, ch_map in tracks.items():
            if ni >= len(cur_nodes):
                continue
            nd = cur_nodes[ni]
            if "translation" in ch_map:
                tv = _interp_vec(ch_map["translation"], t)
                if tv is not None:
                    nd["translation"] = list(tv)
            if "rotation" in ch_map:
                qv = _interp_quat(ch_map["rotation"], t)
                if qv is not None:
                    nd["rotation"] = list(qv)
            if "scale" in ch_map:
                sv = _interp_vec(ch_map["scale"], t)
                if sv is not None:
                    nd["scale"] = list(sv)
        if cam_anim:
            at_spec = cam_anim.get("at")
            lk_spec = cam_anim.get("look")
            at_v = _eval_keys(at_spec, t, num_fn, vec_fn, 3) if isinstance(at_spec, dict) and "keys" in at_spec else list(vec_fn(at_spec, 3))
            lk_v = _eval_keys(lk_spec, t, num_fn, vec_fn, 3) if isinstance(lk_spec, dict) and "keys" in lk_spec else list(vec_fn(lk_spec, 3))
            cam_ov = {"at": at_v, "look": lk_v, "fov": float(num_fn(cam_anim.get("fov", 36)))}
        else:
            cam_ov = scene_cam
        return dict(gltf, nodes=cur_nodes), cam_ov

    imgs = []
    if not has_skinned:
        # Persistent native_photo worker: build BVH and decode textures once, stream delta mat4 per frame.
        config = _agx_config(render_cfg)
        args = [str(_executable(ocio=config is not None, vulkan=vulkan)), "0", "0", "0"]
        if config:
            contrast = render_cfg["look"].partition(" - ")[2].strip().title()
            args.extend([str(config), f"AgX - {contrast}"])
        prev_mats = _node_prim_mats(gltf)
        frame_bytes = w * h * 3
        with tempfile.TemporaryFile() as packed, tempfile.TemporaryFile() as log_f:
            _write_scene(packed, glb_path, doc_base, scene_cam)
            packed.seek(0)
            proc = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log_f)
            try:
                proc.stdin.write(packed.read())
                proc.stdin.flush()
                for fi in range(frames):
                    cur_gltf, cam_ov = eval_frame(fi)
                    cur_mats = _node_prim_mats(cur_gltf)
                    pkt = io.BytesIO()
                    pkt.write(struct.pack("<8i", w, h, render_spp, 0, 0, w, h, 0))
                    _write_scene(pkt, None, doc_base, cam_ov, header_only=True)
                    updates = []
                    for pi, (pm, cm) in enumerate(zip(prev_mats, cur_mats)):
                        if not np.allclose(pm, cm, atol=1e-7):
                            try:
                                delta = cm @ np.linalg.inv(pm)
                            except np.linalg.LinAlgError:
                                continue
                            updates.append((pi, delta.astype(np.float32).reshape(16, order="F")))
                            prev_mats[pi] = cm
                    pkt.write(struct.pack("<I", len(updates)))
                    for pi, delta_col in updates:
                        pkt.write(struct.pack("<2I", pi, 1))
                        pkt.write(delta_col.tobytes())
                    proc.stdin.write(pkt.getvalue())
                    proc.stdin.flush()
                    rgb = _read_exact(proc.stdout, frame_bytes)
                    imgs.append(Image.frombytes("RGB", (w, h), rgb))
            finally:
                for s in (proc.stdin, proc.stdout):
                    if s:
                        s.close()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
    else:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            frame_glb = td_p / "frame.glb"
            frame_png = td_p / "frame.png"
            for fi in range(frames):
                cur_gltf, cam_ov = eval_frame(fi)
                frame_bin = _apply_skinning_frame(cur_gltf, bin_bytes)
                write_glb(cur_gltf, frame_bin, out_path=frame_glb)
                render_native(
                    frame_glb,
                    doc_base,
                    frame_png,
                    w,
                    h,
                    render_spp,
                    cam_ov,
                    max(30, timeout // max(1, frames)),
                    vulkan=vulkan,
                )
                with Image.open(frame_png) as im:
                    imgs.append(im.convert("RGB").copy())

    if fmt == "gif":
        imgs[0].save(
            out,
            format="GIF",
            save_all=True,
            append_images=imgs[1:],
            duration=max(20, int(round(1000.0 / fps))),
            loop=0,
        )
    else:
        raw_frames = b"".join(im.tobytes() for im in imgs)
        ff = subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                f"{w}x{h}",
                "-r",
                str(fps),
                "-i",
                "-",
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(out),
            ],
            input=raw_frames,
            capture_output=True,
            timeout=120,
            check=False,
        )
        if ff.returncode:
            raise RuntimeError(ff.stderr.decode(errors="replace")[-800:])

    raw = out.read_bytes()
    require(len(raw) > 16, "Empty rendered media")
    if fmt == "gif":
        require(raw[:4] == b"GIF8", "Invalid GIF header")
    else:
        require(b"ftyp" in raw[:32], "Invalid MP4 header")
    return {"file": str(out), "format": fmt, "bytes": len(raw)}
