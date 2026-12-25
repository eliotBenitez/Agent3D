"""Typed validation, safe asset storage, and mutators for hybrid mesh/physics operations."""

import hashlib
import os
import re
import shutil
import subprocess
import tempfile
from copy import deepcopy
from pathlib import Path

from agent3d.desk import require
from agent3d.platform_utils import resolve_bob
from agent3d.bob_common import (
    FX_OPS,
    check_hex_color,
    check_safe_ident,
    format_bob_mat,
    merge_render_header,
    validate_render_size,
)
from agent3d.graph import check_id
from agent3d.materials import resolve_material
from agent3d.sculpt import SCULPT_BRUSHES, SCULPT_FALLOFFS

IMPORT_FORMATS = ("glb", "obj", "stl")
UV_METHODS = ("smart", "cube", "cylinder", "sphere")
EDIT_KINDS = (
    "subdivide",
    "smooth",
    "bevel",
    "decimate",
    "remesh",
    "solidify",
    "extrude_region",
)
SHAPE_KEY_KINDS = ("inflate", "grab", "pinch", "stretch", "twist")
RB_SHAPES = ("CONVEX_HULL", "MESH", "BOX", "SPHERE")
CLOTH_PINS = ("none", "corners", "top")
SIDE_NAMES = ("top", "bottom", "front", "back", "left", "right")

_ASSET_PATH_RE = re.compile(r"^assets/[a-f0-9]{16}\.(glb|obj|stl)$")
_SHA_RE = re.compile(r"^[a-f0-9]{64}$")


def store_mesh_asset(root, filename, raw_bytes):
    """Store an uploaded GLB/OBJ/STL mesh safely under root/assets/ keyed by SHA-256."""
    require(isinstance(filename, str) and filename, "Expected filename")
    ext = Path(filename).suffix.lower().lstrip(".")
    require(ext in IMPORT_FORMATS, f"Поддерживаются только форматы: {', '.join(IMPORT_FORMATS)}")
    require(
        isinstance(raw_bytes, (bytes, bytearray)) and 0 < len(raw_bytes) <= 16_000_000,
        "Размер файла меша должен быть от 1 байта до 16 МБ",
    )
    if ext == "glb":
        require(bytes(raw_bytes[:4]) == b"glTF", "Некорректный заголовок GLB")
    digest = hashlib.sha256(raw_bytes).hexdigest()
    assets_dir = Path(root).resolve() / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    rel = f"assets/{digest[:16]}.{ext}"
    dest = assets_dir / f"{digest[:16]}.{ext}"
    if not dest.exists():
        tmp = assets_dir / f".{digest[:16]}.{os.getpid()}.tmp"
        tmp.write_bytes(raw_bytes)
        tmp.replace(dest)
    return {"file": rel, "sha256": digest, "format": ext}


def validate_hybrid(doc, num_fn, vec_fn):
    """Validate optional imports and blender_ops blocks; return summary metadata."""
    objects = doc.get("objects") or {}
    imports = doc.get("imports")
    ops = doc.get("blender_ops")

    if imports is not None:
        require(isinstance(imports, dict) and len(imports) <= 32, "Expected up to 32 imports")
    else:
        imports = {}

    imported_ids = []
    for name, item in imports.items():
        check_id(name)
        require(name not in objects, f"Duplicate id between objects and imports: {name}")
        require(isinstance(item, dict), f"Invalid import {name}")
        allowed = {"file", "sha256", "at", "rotate", "scale", "color", "metallic", "material", "group", "avoid"}
        require(set(item) <= allowed, f"Unknown import field in {name}")
        f = item.get("file", "")
        require(isinstance(f, str) and bool(_ASSET_PATH_RE.fullmatch(f)), f"Invalid asset path in {name}")
        sha = item.get("sha256", "")
        require(isinstance(sha, str) and bool(_SHA_RE.fullmatch(sha)), f"Invalid asset sha256 in {name}")
        if "at" in item:
            vec_fn(item["at"], 3)
        if "rotate" in item:
            vec_fn(item["rotate"], 3)
        if "scale" in item:
            sc = item["scale"]
            if isinstance(sc, list):
                vals = vec_fn(sc, 3)
                require(all(v > 0 for v in vals), f"Nonpositive scale in {name}")
            else:
                require(num_fn(sc) > 0, f"Nonpositive scale in {name}")
        if "group" in item:
            check_id(item["group"])
        resolve_material(item, num_fn)
        imported_ids.append(name)

    all_ids = set(objects) | set(imports) | set(doc.get("geo_nodes") or {})
    for name, item in imports.items():
        avoid = item.get("avoid", [])
        require(
            isinstance(avoid, list) and all(isinstance(n, str) and n in all_ids and n != name for n in avoid),
            f"Invalid avoid list in {name}",
        )

    if ops is not None:
        require(isinstance(ops, list) and len(ops) <= 128, "Expected up to 128 blender_ops")
    else:
        ops = []

    modified = set()
    has_shape_key = set()
    animated = False
    fps = 24
    max_frames = 1

    def req_id(oid, label="id"):
        require(isinstance(oid, str) and oid in all_ids, f"Unknown object {label}: {oid}")
        return oid

    for idx, op in enumerate(ops):
        require(isinstance(op, dict), f"Expected blender_op object at index {idx}")
        kind = op.get("op")
        if kind == "uv_unwrap":
            require(
                set(op) <= {"op", "id", "method", "angle_deg", "margin"},
                "Unknown uv_unwrap field",
            )
            oid = req_id(op.get("id"))
            require(op.get("method", "smart") in UV_METHODS, "Unknown UV method")
            if "angle_deg" in op:
                require(1 <= num_fn(op["angle_deg"]) <= 89, "angle_deg out of range 1..89")
            if "margin" in op:
                require(0 <= num_fn(op["margin"]) <= 0.5, "margin out of range 0..0.5")
            modified.add(oid)
        elif kind == "edit":
            require(
                set(op)
                <= {
                    "op",
                    "id",
                    "kind",
                    "cuts",
                    "smoothness",
                    "iterations",
                    "factor",
                    "offset",
                    "segments",
                    "ratio",
                    "voxel_size",
                    "thickness",
                    "at",
                    "radius",
                    "side",
                    "depth",
                },
                "Unknown edit field",
            )
            oid = req_id(op.get("id"))
            ek = op.get("kind")
            require(ek in EDIT_KINDS, f"Unknown edit kind: {ek}")
            if ek != "smooth" and oid in has_shape_key:
                raise ValueError("Топологическую правку edit нужно выполнять до создания shape_key")
            if "cuts" in op:
                c = num_fn(op["cuts"])
                require(type(c) == int and 1 <= c <= 4, "cuts must be 1..4")
            if "smoothness" in op:
                require(0 <= num_fn(op["smoothness"]) <= 1, "smoothness out of range")
            if "iterations" in op:
                it = num_fn(op["iterations"])
                require(type(it) == int and 1 <= it <= 30, "iterations must be 1..30")
            if "factor" in op:
                require(0 <= num_fn(op["factor"]) <= 1, "factor out of range")
            if "offset" in op:
                require(-1 <= num_fn(op["offset"]) <= 1, "offset out of range")
            if "segments" in op:
                sg = num_fn(op["segments"])
                require(type(sg) == int and 1 <= sg <= 8, "segments must be 1..8")
            if "ratio" in op:
                require(0.05 <= num_fn(op["ratio"]) <= 0.95, "ratio out of range")
            if "voxel_size" in op:
                require(0.002 <= num_fn(op["voxel_size"]) <= 0.5, "voxel_size out of range")
            if "thickness" in op:
                require(0.0005 <= num_fn(op["thickness"]) <= 0.5, "thickness out of range")
            if "at" in op:
                vec_fn(op["at"], 3)
            if "radius" in op:
                require(0.005 <= num_fn(op["radius"]) <= 50, "radius out of range")
            if "side" in op:
                require(op["side"] in SIDE_NAMES, "Invalid edit side")
            if "depth" in op:
                require(-10 <= num_fn(op["depth"]) <= 10, "depth out of range")
            modified.add(oid)
        elif kind == "sculpt":
            require(
                set(op)
                <= {
                    "op",
                    "id",
                    "brush",
                    "at",
                    "radius",
                    "strength",
                    "delta",
                    "strokes",
                    "falloff",
                    "symmetry",
                    "mask",
                    "detail_size",
                    "spacing",
                },
                "Unknown sculpt field",
            )
            oid = req_id(op.get("id"))
            require(op.get("brush") in SCULPT_BRUSHES, f"Unknown sculpt brush: {op.get('brush')}")
            if "at" in op:
                vec_fn(op["at"], 3)
            if "strokes" in op:
                st = op["strokes"]
                require(isinstance(st, list) and 1 <= len(st) <= 128, "Expected 1..128 stroke points")
                for p in st:
                    vec_fn(p, 3)
            require("at" in op or "strokes" in op, "Sculpt requires at or strokes")
            if "radius" in op:
                require(0.005 <= num_fn(op["radius"]) <= 50, "radius out of range")
            if "strength" in op:
                require(-2 <= num_fn(op["strength"]) <= 2, "strength out of range -2..2")
            if "delta" in op:
                vec_fn(op["delta"], 3)
            if "falloff" in op:
                require(op["falloff"] in SCULPT_FALLOFFS, "Unknown sculpt falloff")
            if "symmetry" in op and op["symmetry"] is not None:
                sym = op["symmetry"]
                require(
                    isinstance(sym, list) and all(a in ("x", "y", "z") for a in sym) and len(set(sym)) == len(sym),
                    "sculpt symmetry must be a unique subset of ['x','y','z']",
                )
            if "detail_size" in op and op["detail_size"] is not None:
                require(oid not in has_shape_key, "Cannot use detail_size sculpt after creating shape_key")
                require(0.005 <= num_fn(op["detail_size"]) <= 2.0, "detail_size must be 0.005..2.0")
            if "spacing" in op and op["spacing"] is not None:
                require(0.05 <= num_fn(op["spacing"]) <= 2.0, "spacing must be 0.05..2.0")
            if "mask" in op and op["mask"] is not None:
                ms = op["mask"]
                require(isinstance(ms, dict), "sculpt mask must be a dict")
                require(set(ms) <= {"at", "radius", "axis", "min", "max", "invert"}, "Unknown sculpt mask field")
                if "at" in ms or "radius" in ms:
                    vec_fn(ms.get("at"), 3)
                    require(num_fn(ms.get("radius")) > 0, "mask radius must be > 0")
                else:
                    require(ms.get("axis") in ("x", "y", "z"), "mask requires at+radius or axis in x/y/z")
                    if "min" in ms:
                        num_fn(ms["min"])
                    if "max" in ms:
                        num_fn(ms["max"])
                if "invert" in ms:
                    require(isinstance(ms["invert"], bool), "mask invert must be bool")
            modified.add(oid)
        elif kind == "shape_key":
            require(
                set(op) <= {"op", "id", "name", "kind", "at", "radius", "strength", "delta", "axis", "value", "animate"},
                "Unknown shape_key field",
            )
            oid = req_id(op.get("id"))
            sk_name = op.get("name", "")
            require(isinstance(sk_name, str) and bool(re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,31}", sk_name)), "Invalid shape key name")
            require(op.get("kind", "inflate") in SHAPE_KEY_KINDS, f"Unknown shape_key kind: {op.get('kind')}")
            if "at" in op:
                vec_fn(op["at"], 3)
            if "radius" in op:
                require(0.005 <= num_fn(op["radius"]) <= 50, "radius out of range")
            if "strength" in op:
                require(-2 <= num_fn(op["strength"]) <= 2, "strength out of range -2..2")
            if "delta" in op:
                vec_fn(op["delta"], 3)
            if "axis" in op:
                require(op["axis"] in ("x", "y", "z"), "Invalid shape_key axis")
            if "value" in op:
                require(0 <= num_fn(op["value"]) <= 1, "shape_key value must be 0..1")
            if "animate" in op:
                anim_pts = op["animate"]
                require(isinstance(anim_pts, list) and 2 <= len(anim_pts) <= 64, "Expected 2..64 shape_key keyframes")
                for pair in anim_pts:
                    require(isinstance(pair, list) and len(pair) == 2, "Keyframe must be [frame, value]")
                    fr = num_fn(pair[0])
                    val = num_fn(pair[1])
                    require(type(fr) == int and 1 <= fr <= 600 and 0 <= val <= 1, "Invalid shape_key keyframe")
                    max_frames = max(max_frames, fr)
                animated = True
            has_shape_key.add(oid)
            modified.add(oid)
        elif kind == "rigid_body":
            require(
                set(op) <= {"op", "active", "passive", "frames", "fps", "gravity"},
                "Unknown rigid_body field",
            )
            active = op.get("active")
            require(isinstance(active, list) and 1 <= len(active) <= 32, "Expected 1..32 active bodies")
            for a in active:
                if isinstance(a, str):
                    modified.add(req_id(a, "active"))
                elif isinstance(a, dict):
                    require(set(a) <= {"id", "mass", "restitution", "friction", "shape"}, "Invalid active body spec")
                    modified.add(req_id(a.get("id"), "active"))
                    if "mass" in a:
                        require(0.01 <= num_fn(a["mass"]) <= 1000, "mass out of range")
                    if "restitution" in a:
                        require(0 <= num_fn(a["restitution"]) <= 1, "restitution out of range")
                    if "friction" in a:
                        require(0 <= num_fn(a["friction"]) <= 2, "friction out of range")
                    if "shape" in a:
                        require(a["shape"] in RB_SHAPES, "Unknown collision shape")
                else:
                    raise ValueError("Invalid active rigid body entry")
            for p in op.get("passive") or []:
                req_id(p, "passive")
            fr = op.get("frames", 48)
            require(type(fr) == int and 10 <= fr <= 240, "rigid_body frames must be 10..240")
            f_fps = op.get("fps", 24)
            require(type(f_fps) == int and 1 <= f_fps <= 60, "rigid_body fps must be 1..60")
            if "gravity" in op:
                require(-50 <= num_fn(op["gravity"]) <= 50, "gravity out of range")
            fps = f_fps
            max_frames = max(max_frames, fr)
            animated = True
        elif kind == "cloth":
            require(
                set(op)
                <= {
                    "op",
                    "id",
                    "colliders",
                    "frames",
                    "fps",
                    "subdivide",
                    "pin",
                    "mode",
                    "samples",
                    "thickness",
                    "mass",
                    "stiffness",
                },
                "Unknown cloth field",
            )
            oid = req_id(op.get("id"))
            for col in op.get("colliders") or []:
                req_id(col, "collider")
            fr = op.get("frames", 36)
            require(type(fr) == int and 10 <= fr <= 120, "cloth frames must be 10..120")
            f_fps = op.get("fps", 24)
            require(type(f_fps) == int and 1 <= f_fps <= 60, "cloth fps must be 1..60")
            if "subdivide" in op:
                sd = num_fn(op["subdivide"])
                require(type(sd) == int and 0 <= sd <= 24, "cloth subdivide must be 0..24")
            require(op.get("pin", "none") in CLOTH_PINS, "Unknown cloth pin mode")
            mode = op.get("mode", "animate")
            require(mode in ("animate", "drape"), "Unknown cloth mode")
            if "samples" in op:
                sm = num_fn(op["samples"])
                require(type(sm) == int and 4 <= sm <= 16, "cloth samples must be 4..16")
            if "thickness" in op:
                require(0 <= num_fn(op["thickness"]) <= 0.05, "cloth thickness out of range")
            if "mass" in op:
                require(0.05 <= num_fn(op["mass"]) <= 10, "cloth mass out of range")
            if "stiffness" in op:
                require(1 <= num_fn(op["stiffness"]) <= 100, "cloth stiffness out of range")
            modified.add(oid)
            if mode == "animate":
                fps = f_fps
                max_frames = max(max_frames, fr)
                animated = True
                has_shape_key.add(oid)
        elif kind == "terrain_slab":
            require(
                set(op) <= {
                    "op", "name", "preset", "bounds", "res", "seed", "height_scale",
                    "river", "strata", "towpath", "stones", "reeds", "contours", "palette", "floor_z",
                },
                "Unknown terrain_slab field",
            )
            require(op.get("preset", "valley") in ("valley", "ridge", "diorama"), "Unknown terrain preset")
            if "name" in op:
                check_safe_ident(op["name"], "terrain_slab.name")
            b = vec_fn(op.get("bounds"), 4)
            require(b[1] > b[0] and b[3] > b[2], "Invalid terrain bounds")
            if "res" in op:
                res = op["res"]
                require(isinstance(res, list) and len(res) == 2 and all(type(v) == int and 8 <= v <= 160 for v in res), "Invalid terrain res")
            if "seed" in op:
                require(type(op["seed"]) == int, "terrain seed must be int")
            if "height_scale" in op:
                require(0.05 <= num_fn(op["height_scale"]) <= 10, "height_scale out of range")
            if "river" in op and op["river"] is not None:
                rv = op["river"]
                require(isinstance(rv, dict) and set(rv) <= {"center_x", "amp", "freq", "width", "z", "ripple_frames", "axis", "center_y"}, "Invalid river spec")
                if "ripple_frames" in rv:
                    rf = rv["ripple_frames"]
                    require(type(rf) == int and 2 <= rf <= 360, "Invalid ripple_frames")
                    max_frames = max(max_frames, rf)
                    animated = True
            if "strata" in op:
                st = op["strata"]
                require(isinstance(st, list) and 1 <= len(st) <= 4 and all(num_fn(v) > 0 for v in st), "Invalid strata")
            if "stones" in op:
                require(type(op["stones"]) == int and 0 <= op["stones"] <= 600, "Invalid stones count")
            if "reeds" in op:
                require(type(op["reeds"]) == int and 0 <= op["reeds"] <= 1200, "Invalid reeds count")
            if "contours" in op:
                require(type(op["contours"]) == int and 0 <= op["contours"] <= 24, "Invalid contours count")
            if "palette" in op:
                pal = op["palette"]
                require(isinstance(pal, dict), "Invalid palette")
                for pk, pv in pal.items():
                    require(isinstance(pk, str) and bool(re.fullmatch(r"[a-z0-9_]{1,24}", pk)), f"Invalid palette key: {pk!r}")
                    check_hex_color(pv, f"palette.{pk}")
        elif kind == "foliage":
            require(
                set(op) <= {
                    "op", "name", "preset", "trees", "terrain_preset", "terrain_seed",
                    "terrain_params", "clear_boxes", "seed", "detail",
                },
                "Unknown foliage field",
            )
            require(op.get("preset", "twilight_forest") in ("twilight_forest", "diorama_trees", "canopy_hero"), "Unknown foliage preset")
            if "name" in op:
                check_safe_ident(op["name"], "foliage.name")
            trees = op.get("trees")
            require(isinstance(trees, list) and 1 <= len(trees) <= 80, "Expected 1..80 trees")
            for tr in trees:
                vec_fn(tr, 4)
            if "clear_boxes" in op:
                for cb in op["clear_boxes"]:
                    vec_fn(cb, 4)
            if "detail" in op:
                require(op["detail"] in ("low", "high"), "Invalid foliage detail")
            if "seed" in op:
                require(type(op["seed"]) == int, "foliage seed must be int")
        elif kind == "point_cloud":
            require(
                set(op) <= {"op", "name", "sources", "noise", "reveal", "frames", "fps", "seed", "bounds"},
                "Unknown point_cloud field",
            )
            if "name" in op:
                check_safe_ident(op["name"], "point_cloud.name")
            srcs = op.get("sources")
            require(isinstance(srcs, list) and 1 <= len(srcs) <= 12, "Expected 1..12 point_cloud sources")
            for s in srcs:
                require(isinstance(s, dict) and set(s) <= {"class", "targets", "color", "emission", "radius", "density_pitch", "max_points", "drop_prob", "ring_min", "ring_max", "center"}, "Invalid point_cloud source")
                check_safe_ident(s.get("class"), "point_cloud.class")
                if "color" in s:
                    check_hex_color(s["color"], "point_cloud.color")
                if "targets" in s:
                    require(isinstance(s["targets"], list) and len(s["targets"]) >= 1, "Invalid source targets")
                if "radius" in s:
                    require(0.004 <= num_fn(s["radius"]) <= 0.25, "Invalid point radius")
                if "max_points" in s:
                    require(type(s["max_points"]) == int and 1 <= s["max_points"] <= 8000, "Invalid max_points")
            if "noise" in op and op["noise"] is not None:
                ns = op["noise"]
                require(isinstance(ns, dict) and set(ns) <= {"count", "bounds", "color", "emission", "radius"}, "Invalid noise config")
                if "color" in ns:
                    check_hex_color(ns["color"], "point_cloud.noise.color")
            rev = op.get("reveal") or {"mode": "static"}
            require(isinstance(rev, dict) and rev.get("mode", "static") in ("sweep_x", "sweep_y", "drop", "radial", "static"), "Invalid point_cloud reveal mode")
            fr = op.get("frames", 48)
            f_fps = op.get("fps", 24)
            require(type(fr) == int and 2 <= fr <= 360, "point_cloud frames must be 2..360")
            require(type(f_fps) == int and 1 <= f_fps <= 60, "point_cloud fps must be 1..60")
            if rev.get("mode", "static") != "static":
                fps = f_fps
                max_frames = max(max_frames, fr)
                animated = True
        elif kind == "beam_sweep":
            require(
                set(op) <= {
                    "op", "name", "mode", "frames", "fps", "emitter_id", "emitter_pos",
                    "targets", "raycast_targets", "phases", "origin", "endpoints",
                    "radii", "hag_xs", "hag_y", "hag_z", "colors", "terrain_preset",
                    "terrain_params", "reveal", "center", "halo_scale",
                },
                "Unknown beam_sweep field",
            )
            mode = op.get("mode")
            require(mode in ("lidar_pulses", "conflict_arcs", "hag_gauges", "ring_contours"), "Unknown beam_sweep mode")
            if "name" in op:
                check_safe_ident(op["name"], "beam_sweep.name")
            if "colors" in op and op["colors"] is not None:
                require(isinstance(op["colors"], dict), "Invalid beam_sweep colors")
                for ck, cv in op["colors"].items():
                    require(isinstance(ck, str) and bool(re.fullmatch(r"[a-z0-9_]{1,24}", ck)), f"Invalid beam color key: {ck!r}")
                    check_hex_color(cv, f"beam_sweep.colors.{ck}")
            for rk in ("radii", "endpoints"):
                if rk in op and isinstance(op[rk], list):
                    for item in op[rk]:
                        if isinstance(item, dict) and "color" in item:
                            check_hex_color(item["color"], f"beam_sweep.{rk}.color")
            fr = op.get("frames", 48)
            f_fps = op.get("fps", 24)
            require(type(fr) == int and 2 <= fr <= 360, "beam_sweep frames must be 2..360")
            require(type(f_fps) == int and 1 <= f_fps <= 60, "beam_sweep fps must be 1..60")
            fps = f_fps
            max_frames = max(max_frames, fr)
            animated = True
        elif kind == "keyframe":
            require(
                set(op) <= {"op", "name", "targets", "parent_empty", "frames", "fps", "path", "spin", "keys"},
                "Unknown keyframe field",
            )
            fr = op.get("frames", 48)
            f_fps = op.get("fps", 24)
            require(type(fr) == int and 2 <= fr <= 360, "keyframe frames must be 2..360")
            require(type(f_fps) == int and 1 <= f_fps <= 60, "keyframe fps must be 1..60")
            if "name" in op:
                check_safe_ident(op["name"], "keyframe.name")
            if "parent_empty" in op:
                check_safe_ident(op["parent_empty"], "keyframe.parent_empty")
            if "targets" in op:
                tgs = op["targets"]
                require(isinstance(tgs, list) and 1 <= len(tgs) <= 32, "Expected 1..32 keyframe targets")
                for tg in tgs:
                    require(isinstance(tg, str) and (tg in all_ids or tg.startswith("fx_")), f"Unknown keyframe target: {tg}")
            if "spin" in op:
                sp = op["spin"]
                require(isinstance(sp, dict) and set(sp) <= {"id", "ids", "axis", "deg_per_sec"}, "Invalid spin spec")
                require(sp.get("axis", "z") in ("x", "y", "z"), "Invalid spin axis")
                dps = sp.get("deg_per_sec", 360)
                require(type(dps) in (int, float) and -7200 <= dps <= 7200, "Invalid deg_per_sec")
            if "path" in op:
                pth = op["path"]
                require(isinstance(pth, list) and 2 <= len(pth) <= 64, "Expected 2..64 keyframe path points")
                for pk in pth:
                    require(isinstance(pk, dict) and set(pk) <= {"t", "at", "look", "bank", "scale", "rot"}, "Invalid keyframe path entry")
                    num_fn(pk.get("t"))
                    vec_fn(pk.get("at"), 3)
            fps = f_fps
            max_frames = max(max_frames, fr)
            animated = True
        elif kind == "label_3d":
            require(
                set(op) <= {"op", "name", "text", "at", "rotate", "size", "extrude", "color", "emission", "reveal", "frames", "fps"},
                "Unknown label_3d field",
            )
            txt = op.get("text", "")
            require(isinstance(txt, str) and 1 <= len(txt) <= 64 and not any(ord(ch) < 32 for ch in txt), "Invalid label_3d text")
            if "name" in op:
                check_safe_ident(op["name"], "label_3d.name")
            if "color" in op:
                check_hex_color(op["color"], "label_3d.color")
            vec_fn(op.get("at"), 3)
            if "rotate" in op:
                vec_fn(op["rotate"], 3)
            if "size" in op:
                require(0.02 <= num_fn(op["size"]) <= 10, "Invalid label_3d size")
            if "reveal" in op:
                rv = vec_fn(op["reveal"], 2)
                require(rv[1] >= rv[0] >= 0, "Invalid label_3d reveal")
                fr = op.get("frames", 48)
                f_fps = op.get("fps", 24)
                fps = f_fps
                max_frames = max(max_frames, fr)
                animated = True
        elif kind == "skin_rig":
            from agent3d.rigging import validate_skin_rig_op

            oid, is_anim, op_fps, op_frames = validate_skin_rig_op(op, all_ids, num_fn, vec_fn)
            modified.add(oid)
            if is_anim:
                animated = True
                fps = op_fps
                max_frames = max(max_frames, op_frames)
        else:
            raise ValueError(f"Unknown blender_op: {kind}")

    return {
        "has_hybrid": bool(imports or ops or (doc.get("geo_nodes") or {})),
        "animated": animated,
        "fps": fps,
        "frames": max_frames,
        "imported": imported_ids,
        "geo_nodes": sorted((doc.get("geo_nodes") or {}).keys()),
        "modified": modified,
    }


def apply_blender_op(doc, data):
    """Append or remove a typed Blender operation on a solid scene document."""
    require(
        isinstance(doc, dict) and doc.get("mode") == "solid",
        "Гибридные операции Blender доступны только в режиме solid",
    )
    require(isinstance(data, dict), "Expected blender_op object")
    updated = deepcopy(doc)
    ops = updated.setdefault("blender_ops", [])

    if "remove_index" in data:
        idx = data["remove_index"]
        require(type(idx) == int and 0 <= idx < len(ops), "Invalid remove_index")
        ops.pop(idx)
        if not ops:
            updated.pop("blender_ops", None)
    else:
        op = {k: v for k, v in data.items() if k != "remove_index"}
        ops.append(op)
        kind = op.get("op")
        if kind in ("edit", "cloth", "sculpt"):
            oid = op.get("id")
            if oid in updated.get("objects", {}):
                updated["objects"][oid].pop("genus", None)

    from agent3d.solid import compile_doc

    compile_doc(updated)
    return updated


def _build_glb_bob_script(glb_path, doc, td_p, camera=None, spp=16, frames=1, fps=16):
    from agent3d.animate import _quat_to_euler_xyz
    from agent3d.glb_tools import export_glb_to_obj_dir, quat_mul, read_node_animations_zup
    from agent3d.materials import emit_scene_cfg, validate_scene_cfg
    from agent3d.solid import make_resolvers

    num_fn, vec_fn = make_resolvers(doc.get("params", {}))
    if camera is not None:
        validate_scene_cfg({"camera": camera}, num_fn, vec_fn)

    meta, all_pts, gltf, bin_bytes = export_glb_to_obj_dir(glb_path, td_p / "objs", prefix="p_")
    if not meta:
        meta, all_pts, gltf, bin_bytes = export_glb_to_obj_dir(glb_path, td_p / "objs", prefix=None)
    tracks = read_node_animations_zup(gltf, bin_bytes) if frames > 1 else {}

    lines = []
    for nm, info in meta.items():
        expr = f'load("{info["obj"]}")'
        tr = tracks.get(info["node_name"])
        if tr and tr.get("rotation") and len(tr["rotation"]) >= 2:
            q0 = tr["rotation"][0][1]
            q0_conj = (q0[0], -q0[1], -q0[2], -q0[3])
            b_lo, b_hi = info["bounds"]
            cx = (b_lo[0] + b_hi[0]) * 0.5
            cy = (b_lo[1] + b_hi[1]) * 0.5
            cz = (b_lo[2] + b_hi[2]) * 0.5
            r_keys = ",".join(
                f"({t:.4f},{_quat_to_euler_xyz(quat_mul(q, q0_conj))})"
                for t, q in tr["rotation"]
            )
            expr += f' | move({-cx:.4f},{-cy:.4f},{-cz:.4f}) | rot(keys(t,[{r_keys}],ease="linear")) | move({cx:.4f},{cy:.4f},{cz:.4f})'
        if tr and tr.get("translation"):
            t0 = tr["translation"][0][1]
            kstr = ",".join(
                f"({t:.4f},({p[0]-t0[0]:.4f},{p[1]-t0[1]:.4f},{p[2]-t0[2]:.4f}))"
                for t, p in tr["translation"]
            )
            expr += f' | move(keys(t,[{kstr}],ease="linear"))'
        expr += " | " + format_bob_mat(f"m_{nm}", info)
        lines.append(f"{nm} = {expr}")

    sc_cfg = dict(doc.get("scene") or {})
    if "world" not in sc_cfg:
        sc_cfg["world"] = {"top": "#2f3844", "horizon": "#525e6e", "bottom": "#1e232a", "strength": 0.9}
    if not sc_cfg.get("camera") and not sc_cfg.get("camera_track") and not camera and all_pts:
        xs, ys, zs = zip(*all_pts)
        ctr = ((min(xs) + max(xs)) * 0.5, (min(ys) + max(ys)) * 0.5, (min(zs) + max(zs)) * 0.5)
        span = max(max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs), 0.2)
        camera = {
            "at": [ctr[0] + span * 1.35, ctr[1] - span * 1.85, ctr[2] + span * 1.05],
            "look": list(ctr),
            "fov": 36,
        }
    sc_lines = emit_scene_cfg(sc_cfg, num_fn, vec_fn, camera_override=camera, render_override={"spp": spp, "photo": False})
    header, extra = merge_render_header(sc_lines, frames=frames, fps=fps, spp=spp)
    return "\n".join([*header, *lines, *extra]) + "\n"


def native_photo_enabled(doc):
    return (doc.get("scene") or {}).get("render", {}).get("engine") in ("agent3d", "agent3d_gpu")


def render_blend_photo(glb_path, doc, out_path, size="800x600", spp=32, camera=None, frame=None, timeout=None):
    """Render a still with the selected hybrid photo engine."""
    from agent3d.desk import WORK
    from agent3d.animate import render_bob_photo

    w, h = validate_render_size(size, max_dim=1920)
    require(type(spp) == int and 4 <= spp <= 256, "spp must be 4..256")
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    engine = (doc.get("scene") or {}).get("render", {}).get("engine")
    if engine == "agent3d_gpu":
        from agent3d.gpu_photo import render_gpu

        return render_gpu(glb_path, doc, out, w, h, spp, camera, 300 if timeout is None else timeout)
    if engine == "agent3d":
        from agent3d.native_photo import render_native

        # A full-resolution CPU still can exceed four minutes on a busy machine.
        return render_native(glb_path, doc, out, w, h, spp, camera, 600 if timeout is None else timeout)
    if timeout is None:
        timeout = 240
    ops = doc.get("blender_ops") or []
    if any(op.get("op") in FX_OPS for op in ops) and camera is None:
        return render_bob_photo(doc, out_path, size=size, spp=spp, frame=frame, timeout=timeout)
    bob = resolve_bob(WORK)
    with tempfile.TemporaryDirectory() as td:
        script = _build_glb_bob_script(glb_path, doc, Path(td), camera=camera, spp=spp, frames=1, fps=16)
        proc = subprocess.run(
            [bob, "eval", "--strict", "--size", f"{w}x{h}", "--spp", str(spp), "--render", str(out)],
            input=script,
            text=True,
            capture_output=True,
            timeout=timeout,
            cwd=td,
            check=False,
        )
        if proc.returncode:
            raise RuntimeError((proc.stderr + proc.stdout)[-800:])
    raw = out.read_bytes()
    require(len(raw) > 100 and raw[:4] == b"\x89PNG", "Invalid rendered PNG")
    return {"file": str(out), "size": size, "spp": spp, "bytes": len(raw)}


def render_blend_video(
    glb_path,
    doc,
    out_path,
    fmt="gif",
    frames=16,
    size="480x360",
    fps=16,
    spp=6,
    timeout=600,
):
    """Render an animated scene strictly via Bob + ffmpeg (zero Blender)."""
    from agent3d.desk import WORK
    from agent3d.animate import render_bob_cinema

    require(fmt in ("gif", "mp4"), "Format must be gif or mp4")
    w, h = validate_render_size(size, max_dim=1920)
    require(type(frames) == int and 2 <= frames <= 360, "Frames must be 2..360")
    require(type(fps) == int and 1 <= fps <= 60, "fps must be 1..60")
    require(type(spp) == int and 1 <= spp <= 128, "spp must be 1..128")
    ops = doc.get("blender_ops") or []
    if any(op.get("op") in FX_OPS for op in ops):
        return render_bob_cinema(doc, out_path, fmt=fmt, frames=frames, fps=fps, size=size, spp=max(2, spp), timeout=timeout)

    if fmt == "mp4":
        require(shutil.which("ffmpeg") is not None, "ffmpeg не найден для экспорта MP4")
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    bob = resolve_bob(WORK)
    with tempfile.TemporaryDirectory() as td:
        target = out if fmt == "gif" else Path(td) / "anim.y4m"
        script = _build_glb_bob_script(glb_path, doc, Path(td), camera=None, spp=spp, frames=frames, fps=fps)
        proc = subprocess.run(
            [bob, "eval", "--strict", "--frames", str(frames), "--fps", str(fps), "--size", f"{w}x{h}", "--spp", str(spp), "--render", str(target)],
            input=script,
            text=True,
            capture_output=True,
            timeout=timeout,
            cwd=td,
            check=False,
        )
        if proc.returncode:
            raise RuntimeError((proc.stderr + proc.stdout)[-800:])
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
