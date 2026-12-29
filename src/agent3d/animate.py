"""Typed animation, rigging, IK, spring-physics compiler and video/GIF renderer."""

import math
import re
import shutil
import tempfile
from copy import deepcopy
from pathlib import Path

from agent3d.desk import require
from agent3d.graph import check_id

EASE_MODES = ("smooth", "linear", "hold", "in", "out", "bounce", "spring")
CYCLE_MODES = ("walk", "run", "idle", "jump", "turn", "wave", "attack", "flap", "glide")
RIG_PRESETS = ("biped", "bird", "quadruped")
RIG_NAMES = ("humanoid", "mixamo", "unreal")


def validate_keys(spec, num_fn, vec_fn, dim=1):
    """Validate a keyframe track dict (timestamps, bounds, ease, loop)."""
    require(isinstance(spec, dict), "Expected keyframe object")
    require(set(spec) <= {"keys", "ease", "loop"}, "Unknown keyframe field")
    entries = spec.get("keys")
    limit = 481 if spec.get("ease") == "linear" else 64
    require(isinstance(entries, list) and 2 <= len(entries) <= limit, f"Expected 2..{limit} keyframes")
    ease = spec.get("ease", "smooth")
    require(ease in EASE_MODES, f"Unknown ease mode: {ease}")
    loop = spec.get("loop", False)
    require(loop in (False, True, "pingpong"), f"Invalid loop mode: {loop}")
    prev_t = -1.0
    for entry in entries:
        require(isinstance(entry, list) and len(entry) in (2, 3), "Keyframe must be [t, value] or [t, value, ease]")
        t = num_fn(entry[0])
        require(t >= 0 and t >= prev_t, "Keyframe times must be non-negative and non-decreasing")
        prev_t = t
        _ = num_fn(entry[1]) if dim == 1 else tuple(vec_fn(entry[1], dim))
        if len(entry) == 3:
            require(entry[2] in EASE_MODES, f"Unknown keyframe ease: {entry[2]}")


def _validate_vec_or_keys(val, num_fn, vec_fn, dim=3):
    if isinstance(val, dict) and "keys" in val:
        validate_keys(val, num_fn, vec_fn, dim=dim)
    elif dim == 1:
        num_fn(val)
    else:
        vec_fn(val, dim)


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
                validate_keys(bval, num_fn, vec_fn, dim=dim)
            elif isinstance(bval, list):
                vec_fn(bval, 3)
            else:
                num_fn(bval)
    if "move" in pose_spec:
        _validate_vec_or_keys(pose_spec["move"], num_fn, vec_fn, dim=3)
    if "reach" in pose_spec:
        reaches = pose_spec["reach"]
        require(isinstance(reaches, list) and len(reaches) <= 16, "Expected up to 16 IK reach targets")
        for r in reaches:
            require(isinstance(r, dict) and set(r) <= {"bone", "at", "bend", "turn"}, "Invalid IK reach entry")
            check_id(r.get("bone", ""))
            _validate_vec_or_keys(r.get("at"), num_fn, vec_fn, dim=3)
            if "bend" in r:
                vec_fn(r["bend"], 3)
            if "turn" in r:
                _validate_vec_or_keys(r["turn"], num_fn, vec_fn, dim=3)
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
        require(isinstance(cmap, dict) and 1 <= len(cmap) <= 10000, "Expected 1..10000 clip poses")
        for cname, cspec in cmap.items():
            check_id(cname)
            _validate_pose(cspec, num_fn, vec_fn)


def _validate_animate(anim, num_fn, vec_fn):
    require(isinstance(anim, dict), "Expected animate object")
    require(set(anim) <= {"move", "rotate", "scale", "follow"}, "Unknown animate field")
    if "move" in anim:
        validate_keys(anim["move"], num_fn, vec_fn, dim=3)
    if "rotate" in anim:
        rot = anim["rotate"]
        if isinstance(rot, dict) and "spin" in rot:
            require(set(rot) <= {"spin"}, "Unknown spin field")
            vec_fn(rot["spin"], 3)
        else:
            validate_keys(rot, num_fn, vec_fn, dim=3)
    if "scale" in anim:
        sc = anim["scale"]
        first = sc["keys"][0][1] if isinstance(sc, dict) and sc.get("keys") and isinstance(sc["keys"][0], list) and len(sc["keys"][0]) >= 2 else 1
        dim = 3 if isinstance(first, list) else 1
        validate_keys(sc, num_fn, vec_fn, dim=dim)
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
        require(type(frames) == int and 2 <= frames <= 100000, "Expected frames 2..100000")
        if "shutter" in anim_cfg:
            sh = num_fn(anim_cfg["shutter"])
            require(0 <= sh <= 1, "Expected shutter 0..1")
        if "clips" in anim_cfg:
            raw_clips = anim_cfg["clips"]
            require(isinstance(raw_clips, list) and 1 <= len(raw_clips) <= 10000, "Expected 1..10000 clips")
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
            _validate_vec_or_keys(cam.get("at"), num_fn, vec_fn, dim=3)
            _validate_vec_or_keys(cam.get("look"), num_fn, vec_fn, dim=3)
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
    """Render an animated solid scene to GIF or MP4 natively via agent3d (zero Bob)."""
    require(fmt in ("gif", "mp4"), "Format must be gif or mp4")
    require(bool(re.fullmatch(r"\d{3,4}x\d{3,4}", str(size))), "Invalid size WxH")
    w, h = (int(x) for x in size.split("x"))
    require(160 <= w <= 1280 and 120 <= h <= 1280, "Size out of range 160..1280")
    require(type(frames) == int and 2 <= frames <= 100000, "Frames must be 2..100000")
    if clip is not None:
        require(isinstance(clip, str), "Invalid clip name")
        check_id(clip)
    if fmt == "mp4":
        require(shutil.which("ffmpeg") is not None, "ffmpeg не найден для экспорта MP4")

    from agent3d.animate_native import build_animated_scene_glb, render_glb_video
    from agent3d.solid import compile_doc, make_resolvers

    num_fn, vec_fn = make_resolvers(doc.get("params", {}))
    meta = validate_anim(doc, num_fn, vec_fn)
    if clip is not None:
        require(clip in (meta["clips"] or []), f"Unknown clip: {clip}")

    nodes = compile_doc(doc)
    with tempfile.TemporaryDirectory() as td:
        glb_path = Path(td) / "anim.glb"
        build_animated_scene_glb(doc, nodes, glb_path, clip_filter=clip)
        spp = 4 if preview else 8
        return render_glb_video(
            glb_path,
            doc,
            out_path,
            fmt=fmt,
            frames=frames,
            size=size,
            fps=int(meta["fps"]),
            spp=spp,
            clip=clip,
        )
