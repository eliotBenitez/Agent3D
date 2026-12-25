"""Typed animation, rigging, IK, spring-physics compiler and video/GIF renderer."""

import math
import os
import re
import shutil
import subprocess
import tempfile
from copy import deepcopy
from pathlib import Path

from agent3d.desk import WORK, require
from agent3d.graph import check_id

EASE_MODES = ("smooth", "linear", "hold", "in", "out", "bounce", "spring")
CYCLE_MODES = ("walk", "run", "idle", "jump", "turn", "wave", "attack", "flap", "glide")
RIG_PRESETS = ("biped", "bird", "quadruped")
RIG_NAMES = ("humanoid", "mixamo", "unreal")


def _fmt_bool(val):
    return "true" if val else "false"


def _fmt_val(val):
    if isinstance(val, bool):
        return _fmt_bool(val)
    if isinstance(val, str):
        return f'"{val}"'
    if isinstance(val, (list, tuple)):
        return "(" + ",".join(str(x) for x in val) + ")"
    return str(val)


def compile_keys(spec, num_fn, vec_fn, dim=1):
    """Validate and compile a keyframe track dict into a Bob keys(t, ...) expression."""
    require(isinstance(spec, dict), "Expected keyframe object")
    require(
        set(spec) <= {"keys", "ease", "loop"},
        "Unknown keyframe field",
    )
    entries = spec.get("keys")
    # A sampled linear track may include both endpoints of a 480-frame clip.
    limit = 481 if spec.get("ease") == "linear" else 64
    require(
        isinstance(entries, list) and 2 <= len(entries) <= limit,
        f"Expected 2..{limit} keyframes",
    )
    ease = spec.get("ease", "smooth")
    require(ease in EASE_MODES, f"Unknown ease mode: {ease}")
    loop = spec.get("loop", False)
    require(loop in (False, True, "pingpong"), f"Invalid loop mode: {loop}")

    prev_t = -1.0
    compiled = []
    for entry in entries:
        require(
            isinstance(entry, list) and len(entry) in (2, 3),
            "Keyframe must be [t, value] or [t, value, ease]",
        )
        t = num_fn(entry[0])
        require(t >= 0 and t >= prev_t, "Keyframe times must be non-negative and non-decreasing")
        prev_t = t
        val = num_fn(entry[1]) if dim == 1 else tuple(vec_fn(entry[1], dim))
        if len(entry) == 3:
            k_ease = entry[2]
            require(k_ease in EASE_MODES, f"Unknown keyframe ease: {k_ease}")
            compiled.append(f"({t},{_fmt_val(val)},\"{k_ease}\")")
        else:
            compiled.append(f"({t},{_fmt_val(val)})")
    loop_expr = f'"{loop}"' if isinstance(loop, str) else _fmt_bool(loop)
    return f'keys(t,[{",".join(compiled)}],ease="{ease}",loop={loop_expr})'


def _compile_vec_or_keys(val, num_fn, vec_fn, dim=3):
    if isinstance(val, dict) and "keys" in val:
        return compile_keys(val, num_fn, vec_fn, dim=dim)
    if dim == 1:
        return str(num_fn(val))
    return str(tuple(vec_fn(val, dim)))


def _validate_pose(pose_spec, num_fn, vec_fn):
    require(isinstance(pose_spec, dict), "Expected pose object")
    allowed = {"cycle", "style", "stride", "travel", "path", "bones", "move", "reach", "jiggle", "clips"}
    require(set(pose_spec) <= allowed, "Unknown pose field")
    if "cycle" in pose_spec:
        c = pose_spec["cycle"]
        require(c in CYCLE_MODES or c == "$clip", f"Unknown cycle mode: {c}")
    if "style" in pose_spec:
        s = num_fn(pose_spec["style"])
        require(0.1 <= s <= 3.0, "Pose style out of range 0.1..3.0")
    if "stride" in pose_spec:
        st = num_fn(pose_spec["stride"])
        require(0.05 <= st <= 5.0, "Pose stride out of range 0.05..5.0")
    if "travel" in pose_spec:
        require(isinstance(pose_spec["travel"], bool), "Expected boolean travel")
    if "path" in pose_spec:
        path = pose_spec["path"]
        require(isinstance(path, list) and 2 <= len(path) <= 64, "Expected 2..64 path points")
        for p in path:
            vec_fn(p, 3)
    if "bones" in pose_spec:
        bones = pose_spec["bones"]
        require(isinstance(bones, dict) and len(bones) <= 64, "Expected bone map")
        for bname, bval in bones.items():
            check_id(bname)
            if isinstance(bval, dict) and "keys" in bval:
                # Detect scalar vs 3-tuple from first key
                first = bval["keys"][0][1] if bval.get("keys") and isinstance(bval["keys"][0], list) and len(bval["keys"][0]) >= 2 else 0
                dim = 3 if isinstance(first, list) else 1
                compile_keys(bval, num_fn, vec_fn, dim=dim)
            elif isinstance(bval, list):
                vec_fn(bval, 3)
            else:
                num_fn(bval)
    if "move" in pose_spec:
        _compile_vec_or_keys(pose_spec["move"], num_fn, vec_fn, dim=3)
    if "reach" in pose_spec:
        reaches = pose_spec["reach"]
        require(isinstance(reaches, list) and len(reaches) <= 16, "Expected up to 16 IK reach targets")
        for r in reaches:
            require(isinstance(r, dict) and set(r) <= {"bone", "at", "bend", "turn"}, "Invalid IK reach entry")
            check_id(r.get("bone", ""))
            _compile_vec_or_keys(r.get("at"), num_fn, vec_fn, dim=3)
            if "bend" in r:
                vec_fn(r["bend"], 3)
            if "turn" in r:
                _compile_vec_or_keys(r["turn"], num_fn, vec_fn, dim=3)
    if "jiggle" in pose_spec:
        jg = pose_spec["jiggle"]
        require(
            isinstance(jg, dict)
            and set(jg) <= {"bones", "stiffness", "damping", "gravity", "wind", "loop", "bend", "slide"},
            "Invalid jiggle spec",
        )
        jb = jg.get("bones")
        require(isinstance(jb, list) and 1 <= len(jb) <= 32, "Expected 1..32 jiggle bones")
        for bn in jb:
            check_id(bn)
        if "stiffness" in jg:
            require(0.1 <= num_fn(jg["stiffness"]) <= 50, "Jiggle stiffness out of range")
        if "damping" in jg:
            require(0.0 <= num_fn(jg["damping"]) <= 5, "Jiggle damping out of range")
        if "gravity" in jg:
            num_fn(jg["gravity"])
        if "wind" in jg:
            vec_fn(jg["wind"], 3)
        if "loop" in jg:
            require(num_fn(jg["loop"]) > 0, "Expected positive jiggle loop")
        if "bend" in jg:
            require(1 <= num_fn(jg["bend"]) <= 180, "Jiggle bend out of range")
        if "slide" in jg:
            require(isinstance(jg["slide"], bool), "Expected boolean jiggle slide")
    if "clips" in pose_spec:
        cmap = pose_spec["clips"]
        require(isinstance(cmap, dict) and 1 <= len(cmap) <= 12, "Expected 1..12 clip poses")
        for cname, cspec in cmap.items():
            check_id(cname)
            _validate_pose(cspec, num_fn, vec_fn)


def _validate_animate(anim, num_fn, vec_fn):
    require(isinstance(anim, dict), "Expected animate object")
    require(set(anim) <= {"move", "rotate", "scale", "follow"}, "Unknown animate field")
    if "move" in anim:
        compile_keys(anim["move"], num_fn, vec_fn, dim=3)
    if "rotate" in anim:
        rot = anim["rotate"]
        if isinstance(rot, dict) and "spin" in rot:
            require(set(rot) <= {"spin"}, "Unknown spin field")
            vec_fn(rot["spin"], 3)
        else:
            compile_keys(rot, num_fn, vec_fn, dim=3)
    if "scale" in anim:
        sc = anim["scale"]
        first = sc["keys"][0][1] if isinstance(sc, dict) and sc.get("keys") and isinstance(sc["keys"][0], list) and len(sc["keys"][0]) >= 2 else 1
        dim = 3 if isinstance(first, list) else 1
        compile_keys(sc, num_fn, vec_fn, dim=dim)
    if "follow" in anim:
        fl = anim["follow"]
        require(
            isinstance(fl, dict) and set(fl) <= {"path", "duration", "bank", "offset"},
            "Unknown follow field",
        )
        path = fl.get("path")
        require(isinstance(path, list) and 2 <= len(path) <= 64, "Expected 2..64 follow path points")
        for p in path:
            vec_fn(p, 3)
        dur = num_fn(fl.get("duration", 2.0))
        require(0.1 <= dur <= 120, "Follow duration out of range")
        if "bank" in fl:
            num_fn(fl["bank"])
        if "offset" in fl:
            num_fn(fl["offset"])


def validate_anim(doc, num_fn, vec_fn):
    """Validate animation, rigs, and per-object animate/rig blocks. Return meta summary."""
    anim_cfg = doc.get("animation")
    rigs_cfg = doc.get("rigs")
    items = doc.get("objects", {})
    has_obj_anim = any(
        isinstance(it, dict) and (it.get("animate") or it.get("rig"))
        for it in items.values()
    )
    if anim_cfg is None and rigs_cfg is None and not has_obj_anim:
        return {"animated": False, "fps": 24, "frames": 1, "clips": [], "rigs": []}

    fps = 24
    frames = 48
    clips = []
    if anim_cfg is not None:
        require(isinstance(anim_cfg, dict), "Expected animation object")
        require(
            set(anim_cfg) <= {"fps", "frames", "shutter", "clips", "camera"},
            "Unknown animation field",
        )
        fps = anim_cfg.get("fps", 24)
        require(type(fps) == int and 1 <= fps <= 60, "Expected fps 1..60")
        frames = anim_cfg.get("frames", 48)
        require(type(frames) == int and 2 <= frames <= 480, "Expected frames 2..480")
        if "shutter" in anim_cfg:
            sh = num_fn(anim_cfg["shutter"])
            require(0 <= sh <= 1, "Expected shutter 0..1")
        if "clips" in anim_cfg:
            raw_clips = anim_cfg["clips"]
            require(isinstance(raw_clips, list) and 1 <= len(raw_clips) <= 12, "Expected 1..12 clips")
            for c in raw_clips:
                if isinstance(c, str):
                    check_id(c)
                    clips.append(c)
                elif isinstance(c, dict):
                    require(set(c) <= {"name", "duration", "loop"}, "Invalid clip object")
                    cname = c.get("name", "")
                    check_id(cname)
                    dur = num_fn(c.get("duration", 2.0))
                    require(0.1 <= dur <= 30, "Clip duration out of range 0.1..30")
                    if "loop" in c:
                        require(isinstance(c["loop"], bool), "Expected boolean clip loop")
                    clips.append(cname)
                else:
                    raise ValueError("Invalid clip entry")
        if "camera" in anim_cfg:
            cam = anim_cfg["camera"]
            require(isinstance(cam, dict) and set(cam) <= {"at", "look", "fov"}, "Invalid camera config")
            _compile_vec_or_keys(cam.get("at"), num_fn, vec_fn, dim=3)
            _compile_vec_or_keys(cam.get("look"), num_fn, vec_fn, dim=3)
            if "fov" in cam:
                fov = num_fn(cam["fov"])
                require(10 <= fov <= 120, "Camera fov out of range 10..120")

    rig_ids = []
    if rigs_cfg is not None:
        require(isinstance(rigs_cfg, dict) and len(rigs_cfg) <= 8, "Expected up to 8 rigs")
        for rid, rspec in rigs_cfg.items():
            check_id(rid)
            require(isinstance(rspec, dict), f"Invalid rig {rid}")
            allowed_rig = {"preset", "size", "joints", "root", "names", "add", "bones", "pose"}
            require(set(rspec) <= allowed_rig, f"Unknown rig field in {rid}")
            has_preset = "preset" in rspec
            has_bones = "bones" in rspec
            require(has_preset ^ has_bones, f"Rig {rid} must specify either preset or bones")
            if has_preset:
                require(rspec["preset"] in RIG_PRESETS, f"Unknown rig preset: {rspec['preset']}")
                if "size" in rspec:
                    sz = num_fn(rspec["size"])
                    require(0.1 <= sz <= 20, "Rig size out of range")
                if "joints" in rspec:
                    require(isinstance(rspec["joints"], dict), "Expected joints dict")
                    for jn, jv in rspec["joints"].items():
                        check_id(jn)
                        vec_fn(jv, 3)
                if "root" in rspec:
                    require(isinstance(rspec["root"], bool), "Expected boolean root")
                if "names" in rspec:
                    require(rspec["names"] in RIG_NAMES, f"Unknown rig names scheme: {rspec['names']}")
                if "add" in rspec:
                    require(isinstance(rspec["add"], list) and len(rspec["add"]) <= 16, "Expected up to 16 extra bones")
                    for b in rspec["add"]:
                        require(isinstance(b, dict) and set(b) <= {"name", "head", "tail", "parent", "role"}, "Invalid added bone")
                        check_id(b.get("name", ""))
                        vec_fn(b.get("head"), 3)
                        vec_fn(b.get("tail"), 3)
                        check_id(b.get("parent", ""))
                        if "role" in b:
                            require(b["role"] in ("socket",), "Unknown bone role")
            else:
                bones = rspec["bones"]
                require(isinstance(bones, list) and 1 <= len(bones) <= 64, "Expected 1..64 custom bones")
                for b in bones:
                    require(isinstance(b, dict) and set(b) <= {"name", "head", "tail", "parent"}, "Invalid bone entry")
                    check_id(b.get("name", ""))
                    if b.get("head") != 0:
                        vec_fn(b.get("head"), 3)
                    vec_fn(b.get("tail"), 3)
                    if b.get("parent") != 0:
                        check_id(b.get("parent", ""))
            if "pose" in rspec:
                _validate_pose(rspec["pose"], num_fn, vec_fn)
            rig_ids.append(rid)

    for obj_name, item in items.items():
        if not isinstance(item, dict):
            continue
        if "animate" in item and item["animate"] is not None:
            _validate_animate(item["animate"], num_fn, vec_fn)
        if "rig" in item and item["rig"] is not None:
            rg = item["rig"]
            if isinstance(rg, str):
                require(rg in rig_ids, f"Object {obj_name} references unknown rig {rg}")
            elif isinstance(rg, dict):
                require(set(rg) <= {"id", "bones"}, f"Invalid rig binding on {obj_name}")
                require(rg.get("id") in rig_ids, f"Object {obj_name} references unknown rig {rg.get('id')}")
                bones = rg.get("bones")
                if bones is not None:
                    if isinstance(bones, str):
                        check_id(bones)
                    elif isinstance(bones, list) and 1 <= len(bones) <= 32:
                        for bn in bones:
                            check_id(bn)
                    else:
                        raise ValueError(f"Invalid rig bones on {obj_name}")
            else:
                raise ValueError(f"Invalid rig binding on {obj_name}")

    return {
        "animated": True,
        "fps": fps,
        "frames": frames,
        "clips": clips,
        "rigs": rig_ids,
    }


def _emit_pose(rig_var, pose_spec, num_fn, vec_fn):
    if not pose_spec:
        return f"pose({rig_var})"
    if "cycle" in pose_spec:
        c = pose_spec["cycle"]
        c_expr = "clip" if c == "$clip" else f'"{c}"'
        args = [rig_var, c_expr]
        if "style" in pose_spec:
            args.append(f"style={num_fn(pose_spec['style'])}")
        if "stride" in pose_spec:
            args.append(f"stride={num_fn(pose_spec['stride'])}")
        if pose_spec.get("travel"):
            args.append("travel=true")
        if "path" in pose_spec:
            pts = [tuple(vec_fn(p, 3)) for p in pose_spec["path"]]
            args.append(f"path={pts}")
        expr = f"cycle({','.join(args)})"
    else:
        expr = f"pose({rig_var})"

    if "bones" in pose_spec or "move" in pose_spec:
        kw = []
        for bname, bval in pose_spec.get("bones", {}).items():
            if isinstance(bval, dict) and "keys" in bval:
                first = bval["keys"][0][1]
                dim = 3 if isinstance(first, list) else 1
                kw.append(f"{bname}={compile_keys(bval, num_fn, vec_fn, dim=dim)}")
            elif isinstance(bval, list):
                kw.append(f"{bname}={tuple(vec_fn(bval, 3))}")
            else:
                kw.append(f"{bname}={num_fn(bval)}")
        if "move" in pose_spec:
            kw.append(f"move={_compile_vec_or_keys(pose_spec['move'], num_fn, vec_fn, dim=3)}")
        base = rig_var if expr == f"pose({rig_var})" else expr
        expr = f"pose({base},{','.join(kw)})"

    for r in pose_spec.get("reach", []):
        at_expr = _compile_vec_or_keys(r["at"], num_fn, vec_fn, dim=3)
        r_args = [expr, f'"{r["bone"]}"', at_expr]
        if "bend" in r:
            r_args.append(f"bend={tuple(vec_fn(r['bend'], 3))}")
        if "turn" in r:
            r_args.append(f"turn={_compile_vec_or_keys(r['turn'], num_fn, vec_fn, dim=3)}")
        expr = f"reach({','.join(r_args)})"

    if "jiggle" in pose_spec:
        jg = pose_spec["jiggle"]
        j_args = [expr, str(list(jg["bones"]))]
        for k in ("stiffness", "damping", "gravity", "loop", "bend"):
            if k in jg:
                j_args.append(f"{k}={num_fn(jg[k])}")
        if "wind" in jg:
            j_args.append(f"wind={tuple(vec_fn(jg['wind'], 3))}")
        if "slide" in jg:
            j_args.append(f"slide={_fmt_bool(jg['slide'])}")
        expr = f"jiggle({','.join(j_args)})"

    return expr


def _quat_to_euler_xyz(q):
    """Convert quaternion [w, x, y, z] matching orientation() (extrinsic XYZ) to degrees."""
    w, x, y, z = q
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    rx = math.atan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (w * y - z * x)
    ry = math.copysign(math.pi / 2, sinp) if abs(sinp) >= 1.0 else math.asin(sinp)

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    rz = math.atan2(siny_cosp, cosy_cosp)
    return (round(math.degrees(rx), 6), round(math.degrees(ry), 6), round(math.degrees(rz), 6))


def compile_scene_script(
    doc,
    nodes,
    num_fn,
    vec_fn,
    clip_filter=None,
    include_scene=False,
    include_fur=False,
    camera_override=None,
    render_override=None,
):
    """Compile a full solid scene document into a Bob-Pipe script string."""
    meta = validate_anim(doc, num_fn, vec_fn)
    if clip_filter is not None:
        require(isinstance(clip_filter, str), "Invalid clip name")
        check_id(clip_filter)
        if meta["clips"]:
            require(clip_filter in meta["clips"], f"Unknown clip: {clip_filter}")
        else:
            raise ValueError(f"Unknown clip: {clip_filter}")
    lines = []

    anim_cfg = doc.get("animation") or {}
    raw_clips = anim_cfg.get("clips") or []
    if raw_clips:
        clip_args = []
        once_list = []
        for c in raw_clips:
            cname = c if isinstance(c, str) else c["name"]
            if clip_filter and cname != clip_filter:
                continue
            if isinstance(c, dict) and "duration" in c:
                clip_args.append(f"{cname}={num_fn(c['duration'])}")
                if c.get("loop") is False:
                    once_list.append(cname)
            else:
                clip_args.append(f'"{cname}"')
        if clip_filter and not clip_args:
            clip_args = [f'"{clip_filter}"']
        if once_list:
            clip_args.append(f"once={once_list}")
        lines.append(f"clips({','.join(clip_args)})")
    elif clip_filter:
        lines.append(f'clips("{clip_filter}")')

    if meta["animated"] or not include_scene:
        fps = meta["fps"]
        frames = meta["frames"]
        shutter = num_fn(anim_cfg.get("shutter", 0))
        render_args = [f"frames={frames}", f"fps={fps}"]
        if shutter > 0:
            render_args.append(f"shutter={shutter}")
        lines.append(f"render({','.join(render_args)})")

    if "camera" in anim_cfg and not include_scene:
        cam = anim_cfg["camera"]
        at_e = _compile_vec_or_keys(cam["at"], num_fn, vec_fn, dim=3)
        look_e = _compile_vec_or_keys(cam["look"], num_fn, vec_fn, dim=3)
        fov_e = f",fov={num_fn(cam['fov'])}" if "fov" in cam else ""
        lines.append(f"camera({at_e},{look_e}{fov_e})")

    rigs_cfg = doc.get("rigs") or {}
    for rid, rspec in rigs_cfg.items():
        rvar = f"_rig_{rid}"
        pvar = f"_pose_{rid}"
        if "preset" in rspec:
            s_args = [f'"{rspec["preset"]}"', str(num_fn(rspec.get("size", 1.7)))]
            if rspec.get("root"):
                s_args.append("root=true")
            if "names" in rspec:
                s_args.append(f'names="{rspec["names"]}"')
            for jn, jv in rspec.get("joints", {}).items():
                s_args.append(f"{jn}={tuple(vec_fn(jv, 3))}")
            if rspec.get("add"):
                add_items = []
                for b in rspec["add"]:
                    tup = [f'"{b["name"]}"', str(tuple(vec_fn(b["head"], 3))), str(tuple(vec_fn(b["tail"], 3))), f'"{b["parent"]}"']
                    if "role" in b:
                        tup.append(f'"{b["role"]}"')
                    add_items.append("(" + ",".join(tup) + ")")
                s_args.append(f"add=[{','.join(add_items)}]")
            lines.append(f"{rvar} = skeleton({','.join(s_args)})")
        else:
            b_items = []
            for b in rspec["bones"]:
                head = "0" if b["head"] == 0 else str(tuple(vec_fn(b["head"], 3)))
                parent = "0" if b["parent"] == 0 else f'"{b["parent"]}"'
                b_items.append(f'("{b["name"]}",{head},{tuple(vec_fn(b["tail"], 3))},{parent})')
            lines.append(f"{rvar} = skeleton([{','.join(b_items)}])")

        pose_spec = rspec.get("pose") or {}
        clip_poses = pose_spec.get("clips")
        if clip_poses:
            if clip_filter and clip_filter in clip_poses:
                lines.append(f"{pvar} = {_emit_pose(rvar, clip_poses[clip_filter], num_fn, vec_fn)}")
            else:
                base_pose = {k: v for k, v in pose_spec.items() if k != "clips"}
                fallback = _emit_pose(rvar, base_pose if base_pose else next(iter(clip_poses.values())), num_fn, vec_fn)
                expr = fallback
                for cname, cspec in reversed(list(clip_poses.items())):
                    c_expr = _emit_pose(rvar, cspec, num_fn, vec_fn)
                    expr = f'({c_expr}) if clip == "{cname}" else ({expr})'
                lines.append(f"{pvar} = {expr}")
        else:
            lines.append(f"{pvar} = {_emit_pose(rvar, pose_spec, num_fn, vec_fn)}")

    items = doc.get("objects", {})
    for name, o in nodes.items():
        if o.get("imported"):
            continue
        item = items[name]
        expr = o["code"]
        rig_bind = item.get("rig")
        if rig_bind:
            if "rotate" in item:
                expr += f" | rot{tuple(vec_fn(item['rotate'], 3))}"
            if "at" in item:
                expr += f" | move{tuple(vec_fn(item['at'], 3))}"
        else:
            eu = _quat_to_euler_xyz(o["q"])
            if any(abs(a) > 1e-6 for a in eu):
                expr += f" | rot{eu}"
            ctr = tuple(round(c, 6) for c in o["center"])
            if any(abs(c) > 1e-6 for c in ctr):
                expr += f" | move{ctr}"

        anim = item.get("animate") or {}
        if "scale" in anim:
            sc = anim["scale"]
            first = sc["keys"][0][1]
            dim = 3 if isinstance(first, list) else 1
            expr += f" | scale({compile_keys(sc, num_fn, vec_fn, dim=dim)})"
        if "rotate" in anim:
            rot = anim["rotate"]
            if isinstance(rot, dict) and "spin" in rot:
                sx, sy, sz = vec_fn(rot["spin"], 3)
                expr += f" | rot({sx}*t,{sy}*t,{sz}*t)"
            else:
                expr += f" | rot({compile_keys(rot, num_fn, vec_fn, dim=3)})"
        if "move" in anim:
            expr += f" | move({compile_keys(anim['move'], num_fn, vec_fn, dim=3)})"
        if "follow" in anim:
            fl = anim["follow"]
            pts = [tuple(vec_fn(p, 3)) for p in fl["path"]]
            dur = num_fn(fl.get("duration", 2.0))
            off = num_fn(fl.get("offset", 0.0))
            bank = num_fn(fl.get("bank", 0.0))
            u_expr = f"((t/{dur}+{off})%1.0)"
            b_expr = f",bank={bank}" if abs(bank) > 1e-9 else ""
            expr += f" | follow({pts},{u_expr}{b_expr})"

        if rig_bind:
            rid = rig_bind if isinstance(rig_bind, str) else rig_bind["id"]
            bones = None if isinstance(rig_bind, str) else rig_bind.get("bones")
            if isinstance(bones, str):
                expr += f' | bind(_pose_{rid},"{bones}")'
            elif isinstance(bones, list):
                expr += f" | bind(_pose_{rid},{bones})"
            else:
                expr += f" | bind(_pose_{rid})"

        expr += " | " + o.get(
            "mat_expr",
            f'mat("m_{name}",color="{o["color"]}",metallic={o["metallic"]},roughness=0.36)',
        )
        if include_fur and o.get("fur_expr"):
            expr += " | " + o["fur_expr"]
        lines.append(f"p_{name} = {expr}")

    if include_scene:
        from agent3d.materials import emit_scene_cfg

        lines.extend(
            emit_scene_cfg(
                doc.get("scene"),
                num_fn,
                vec_fn,
                camera_override=camera_override,
                render_override=render_override,
            )
        )

    return "\n".join(lines) + "\n", meta


def apply_anim_op(doc, data):
    """Apply a high-level animation or rigging edit to a solid scene document."""
    require(
        isinstance(doc, dict) and doc.get("mode") == "solid",
        "Анимация и риггинг доступны только в режиме solid",
    )
    require(isinstance(data, dict), "Expected animation edit object")
    kind = data.get("kind")
    allowed_kinds = (
        "set_timeline",
        "spin",
        "bounce",
        "move_keys",
        "rotate_keys",
        "follow",
        "clear_anim",
        "set_rig_pose",
        "add_rig",
        "bind",
    )
    require(kind in allowed_kinds, f"Unknown animation operation: {kind}")
    updated = deepcopy(doc)

    def ensure_anim(frames=48, fps=24):
        if not isinstance(updated.get("animation"), dict):
            updated["animation"] = {"fps": fps, "frames": frames}

    if kind == "set_timeline":
        anim = dict(updated.get("animation") or {})
        for k in ("fps", "frames", "shutter", "clips", "camera"):
            if k in data:
                anim[k] = data[k]
        updated["animation"] = anim
    elif kind == "add_rig":
        rig_id = data.get("rig_id", "hero")
        check_id(rig_id)
        preset = data.get("preset", "biped")
        require(preset in RIG_PRESETS, f"Unknown rig preset: {preset}")
        size = float(data.get("size", 1.7))
        cycle = data.get("cycle", "idle")
        require(cycle in CYCLE_MODES, f"Unknown cycle: {cycle}")
        rigs = updated.setdefault("rigs", {})
        rigs[rig_id] = {"preset": preset, "size": size, "pose": {"cycle": cycle}}
        ensure_anim()
    elif kind == "set_rig_pose":
        rigs = updated.get("rigs") or {}
        rig_id = data.get("rig_id") or (next(iter(rigs)) if rigs else None)
        require(rig_id in rigs, f"Unknown rig: {rig_id}")
        pose = dict(rigs[rig_id].get("pose") or {})
        if "cycle" in data:
            pose = {"cycle": data["cycle"]}
        for k in ("style", "stride", "travel", "path", "bones", "move", "reach", "jiggle", "clips"):
            if k in data:
                pose[k] = data[k]
        rigs[rig_id]["pose"] = pose
        ensure_anim()
    elif kind == "bind":
        obj_id = data.get("id")
        require(obj_id in updated["objects"], "Provide valid object id")
        rig_id = data.get("rig_id")
        require(rig_id in (updated.get("rigs") or {}), f"Unknown rig: {rig_id}")
        if data.get("bones"):
            updated["objects"][obj_id]["rig"] = {"id": rig_id, "bones": data["bones"]}
        else:
            updated["objects"][obj_id]["rig"] = rig_id
        ensure_anim()
    else:
        obj_id = data.get("id")
        require(obj_id in updated["objects"], "Provide valid object id")
        item = updated["objects"][obj_id]
        if kind == "clear_anim":
            item.pop("animate", None)
            has_any = bool(updated.get("rigs")) or any(
                o.get("animate") or o.get("rig") for o in updated["objects"].values()
            )
            if not has_any:
                updated.pop("animation", None)
        elif kind == "spin":
            xyz = data.get("xyz", [0, 0, float(data.get("value", 180))])
            item.setdefault("animate", {})["rotate"] = {"spin": xyz}
            ensure_anim()
        elif kind == "bounce":
            amp = float(data.get("amplitude", data.get("value", 0.25)))
            dur = float(data.get("duration", 2.0))
            require(0.01 <= amp <= 20 and 0.2 <= dur <= 30, "Invalid bounce parameters")
            item.setdefault("animate", {})["move"] = {
                "keys": [[0, [0, 0, 0]], [round(dur / 2, 4), [0, 0, amp], "out"], [dur, [0, 0, 0], "bounce"]],
                "ease": "smooth",
                "loop": True,
            }
            ensure_anim()
        elif kind in ("move_keys", "rotate_keys"):
            field = "move" if kind == "move_keys" else "rotate"
            track = {"keys": data["keys"], "ease": data.get("ease", "smooth"), "loop": data.get("loop", False)}
            item.setdefault("animate", {})[field] = track
            ensure_anim()
        elif kind == "follow":
            dur = float(data.get("duration", 2.0))
            bank = float(data.get("bank", 1.5))
            if "path" in data:
                path = data["path"]
            else:
                r = float(data.get("radius", data.get("value", 0.5)))
                require(0.05 <= r <= 50, "Invalid follow radius")
                z = float(item.get("at", [0, 0, 0])[2]) if isinstance(item.get("at"), list) else 0.0
                path = [
                    [round(r, 4), 0, z],
                    [0, round(r, 4), z],
                    [round(-r, 4), 0, z],
                    [0, round(-r, 4), z],
                    [round(r, 4), 0, z],
                ]
            item.setdefault("animate", {})["follow"] = {"path": path, "duration": dur, "bank": bank}
            ensure_anim()

    from agent3d.solid import compile_doc

    compile_doc(updated)
    return updated


def render_media(doc, out_path, fmt="gif", clip=None, size="480x360", frames=24, preview=True):
    """Render an animated solid scene to GIF or MP4 using Bob (and ffmpeg for MP4)."""
    require(fmt in ("gif", "mp4"), "Format must be gif or mp4")
    require(bool(re.fullmatch(r"\d{3,4}x\d{3,4}", str(size))), "Invalid size WxH")
    w, h = (int(x) for x in size.split("x"))
    require(160 <= w <= 1280 and 120 <= h <= 1280, "Size out of range 160..1280")
    require(type(frames) == int and 2 <= frames <= 180, "Frames must be 2..180")
    if clip is not None:
        require(isinstance(clip, str), "Invalid clip name")
        check_id(clip)
    if fmt == "mp4":
        require(shutil.which("ffmpeg") is not None, "ffmpeg не найден для экспорта MP4")

    from agent3d.solid import compile_bob_scene

    script, _ = compile_bob_scene(doc, clip_filter=clip)
    bob = os.getenv("BOB", str(WORK / "bob/dist/bob-linux-x86_64"))
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        target = out if fmt == "gif" else Path(td) / "anim.y4m"
        cmd = [bob, "eval", "--strict"]
        if preview:
            cmd.append("--preview")
        cmd.extend(["--frames", str(frames), "--size", size, "--render", str(target)])
        proc = subprocess.run(cmd, input=script, text=True, capture_output=True, timeout=180, check=False)
        if proc.returncode:
            raise RuntimeError((proc.stderr + proc.stdout)[-800:])
        if fmt == "mp4":
            ff = subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    str(target),
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    str(out),
                ],
                text=True,
                capture_output=True,
                timeout=90,
                check=False,
            )
            if ff.returncode:
                raise RuntimeError((ff.stderr + ff.stdout)[-800:])
    raw = out.read_bytes()
    require(len(raw) > 16, "Empty rendered media")
    if fmt == "gif":
        require(raw[:4] == b"GIF8", "Invalid GIF header")
    else:
        require(b"ftyp" in raw[:32], "Invalid MP4 header")
    return {"file": str(out), "format": fmt, "bytes": len(raw)}


def _build_pure_bob_script(doc, asset_dir, spp=16, frames=1, fps=24, t_override=None):
    from agent3d.bob_common import merge_render_header
    from agent3d.bob_fx import compile_bob_fx
    from agent3d.materials import emit_scene_cfg
    from agent3d.solid import make_resolvers

    num_fn, vec_fn = make_resolvers(doc.get("params", {}))
    body = compile_bob_fx(doc, asset_dir, num_fn, vec_fn)
    scene_cfg = doc.get("scene") or {}
    # Force ground=false unless explicitly configured as a dict so valley/cutaway slabs never get cut by a default studio plane
    sc_copy = dict(scene_cfg)
    if "ground" not in sc_copy:
        sc_copy["ground"] = False
    sc_lines = emit_scene_cfg(
        sc_copy,
        num_fn,
        vec_fn,
        render_override={"spp": spp, "photo": False},
    )
    header, extra_lines = merge_render_header(sc_lines, frames=frames, fps=fps, spp=spp, t_override=t_override)
    return "\n".join(header + [body] + extra_lines) + "\n"


def render_bob_photo(doc, out_path, size="1280x720", spp=24, frame=None, fps=24, timeout=240):
    """Render a still PNG strictly via Bob's built-in path tracer (ZERO Blender calls)."""
    from agent3d.bob_common import validate_render_size

    w, h = validate_render_size(size, max_dim=1920)
    size = f"{w}x{h}"
    require(type(spp) == int and 2 <= spp <= 256, "spp must be 2..256")
    bob = os.getenv("BOB", str(WORK / "bob/dist/bob-linux-x86_64"))
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    t_ov = ((frame - 1) / float(fps)) if frame is not None else 2.2
    with tempfile.TemporaryDirectory() as td:
        script = _build_pure_bob_script(doc, Path(td), spp=spp, frames=1, fps=fps, t_override=t_ov)
        proc = subprocess.run(
            [bob, "eval", "--strict", "--size", size, "--spp", str(spp), "--render", str(out)],
            input=script,
            text=True,
            capture_output=True,
            timeout=timeout,
            cwd=td,
            check=False,
        )
        if proc.returncode:
            raise RuntimeError((proc.stderr + proc.stdout)[-1000:])
    raw = out.read_bytes()
    require(len(raw) > 100 and raw[:4] == b"\x89PNG", "Invalid rendered PNG")
    return {"file": str(out), "size": size, "spp": spp, "bytes": len(raw)}


def render_bob_cinema(doc, out_path, fmt="mp4", frames=96, fps=24, size="1280x720", spp=12, timeout=900):
    """Render a full procedural animation strictly via Bob + ffmpeg (ZERO Blender calls)."""
    from agent3d.bob_common import validate_render_size

    require(fmt in ("gif", "mp4"), "Format must be gif or mp4")
    w, h = validate_render_size(size, max_dim=1920)
    size = f"{w}x{h}"
    require(type(frames) == int and 2 <= frames <= 360, "Frames must be 2..360")
    require(type(fps) == int and 1 <= fps <= 60, "fps must be 1..60")
    require(type(spp) == int and 2 <= spp <= 128, "spp must be 2..128")
    if fmt == "mp4":
        require(shutil.which("ffmpeg") is not None, "ffmpeg не найден для экспорта MP4")
    bob = os.getenv("BOB", str(WORK / "bob/dist/bob-linux-x86_64"))
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        target = out if fmt == "gif" else Path(td) / "anim.y4m"
        script = _build_pure_bob_script(doc, Path(td), spp=spp, frames=frames, fps=fps, t_override=None)
        proc = subprocess.run(
            [bob, "eval", "--strict", "--frames", str(frames), "--fps", str(fps), "--size", size, "--spp", str(spp), "--render", str(target)],
            input=script,
            text=True,
            capture_output=True,
            timeout=timeout,
            cwd=td,
            check=False,
        )
        if proc.returncode:
            raise RuntimeError((proc.stderr + proc.stdout)[-1000:])
        if fmt == "mp4":
            ff = subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    str(target),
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
                text=True,
                capture_output=True,
                timeout=120,
                check=False,
            )
            if ff.returncode:
                raise RuntimeError((ff.stderr + ff.stdout)[-800:])
    raw = out.read_bytes()
    require(len(raw) > 16, "Empty rendered media")
    if fmt == "gif":
        require(raw[:4] == b"GIF8", "Invalid GIF header")
    else:
        require(b"ftyp" in raw[:32], "Invalid MP4 header")
    return {"file": str(out), "format": fmt, "bytes": len(raw)}
