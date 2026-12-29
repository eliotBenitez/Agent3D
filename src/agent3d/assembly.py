import argparse
import base64
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from agent3d.desk import EPS, require, sha
from agent3d.platform_utils import file_lock
from agent3d.animate import apply_anim_op, render_media
from agent3d.views import render_views
from agent3d.glb_tools import inspect_glb, select_faces
from agent3d.graph import constraints, query
from agent3d.graph import solve as supports
from agent3d.hybrid import (
    apply_blender_op,
    native_photo_enabled,
    photo_backend,
    render_blend_photo,
    render_blend_video,
    store_mesh_asset,
    validate_hybrid,
)
from agent3d.assets import apply_add_asset, list_assets
from agent3d.modeling import affected, advanced_objects, edit_recipe, MODIFIERS, SHADERS
from agent3d.geo_nodes import FIELD_TYPES as GEO_FIELD_TYPES, GEO_NODE_TYPES, apply_geo_nodes
from agent3d.materials import apply_material_op, list_presets, render_photo
from agent3d.mesh_gateway import generate_mesh_bytes, list_mesh_generators
from agent3d.mesh_stage import run_mesh_stage
from agent3d.multiview import analyze_discrepancies, normalize_references
from agent3d.solid import apply_region_op, compile_doc, make_resolvers


def has_hybrid(doc):
    return (
        isinstance(doc, dict)
        and doc.get("mode") == "solid"
        and (any(doc.get(key) for key in ("imports", "blender_ops", "geo_nodes", "modifiers", "shader_nodes"))
             or any(advanced_objects(doc)))
    )


def _hybrid_meta(doc):
    if not has_hybrid(doc):
        return {"has_hybrid": False, "animated": False, "fps": 24, "frames": 1, "imported": [], "modified": set()}
    num, vec = make_resolvers(doc.get("params", {}))
    return validate_hybrid(doc, num, vec)


def has_animation(doc):
    return (
        isinstance(doc, dict)
        and doc.get("mode") == "solid"
        and bool(
            doc.get("animation")
            or doc.get("rigs")
            or any(
                isinstance(o, dict) and (o.get("animate") or o.get("rig"))
                for o in doc.get("objects", {}).values()
            )
        )
    )


def solve(doc):
    nodes = (
        compile_doc(doc)
        if isinstance(doc, dict) and doc.get("mode") == "solid"
        else supports(doc)
    )
    labels = doc.get("semantics", {})
    require(isinstance(labels, dict) and labels.keys() <= nodes.keys(), "Unknown semantic object")
    for label in labels.values():
        require(isinstance(label, dict) and set(label) == {"role", "tags"}
                and isinstance(label["tags"], list) and len(label["tags"]) <= 64
                and all(isinstance(t, str) and 0 < len(t) <= 128 for t in [label["role"], *label["tags"]]),
                "Invalid semantic role or tags")
    return nodes


def run(*cmd, **kwargs):
    p = subprocess.run(
        cmd, text=True, capture_output=True, timeout=60, check=False, **kwargs
    )
    if p.returncode:
        raise RuntimeError((p.stderr + p.stdout)[-1000:])
    return p.stdout


class Engine:
    """Native Python / manifold3d geometry engine (zero Blender / zero Bob)."""

    def __init__(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.sessions = {}
        self.job_managers = {}
        self.loaded = None
        self.cached_glb = self.root / "parts.glb"

    def close(self):
        for jm in self.job_managers.values():
            jm.close()
        self.job_managers.clear()
        for session in self.sessions.values():
            session.close()
        self.sessions.clear()
        self.temp.cleanup()

    def build(self, nodes, out, doc=None):
        if has_animation(doc):
            from agent3d.animate_native import build_animated_scene_glb

            self.loaded = None
            anim_meta = build_animated_scene_glb(doc, nodes, out)
            return {
                "pid": os.getpid(),
                "reused_geometry": False,
                "animation": anim_meta,
            }
        from agent3d.solid_native import build_nodes_to_glb

        cache = {"key": self.loaded, "glb": self.cached_glb}
        reuse = build_nodes_to_glb(nodes, out, doc=doc, cache=cache)
        self.loaded = cache["key"]
        return {
            "pid": os.getpid(),
            "reused_geometry": reuse,
        }


def inspect(path, nodes, tmp, anim_meta=None, hybrid_meta=None):
    solid = "code" in next(iter(nodes.values()))
    data = inspect_glb(path, solid=solid)
    anim_info = data.pop("_animation", None)
    expected_names = {"p_" + name for name in nodes}
    # For hybrid/import-only scenes, inspect_glb returns nodes prefixed with "p_" and may return early
    # when instanced node count exceeds 250. Validate instanced prefixes when present.
    instanced_prefixes = tuple(f"p_{n}__" for n in nodes)
    extra = set(data) - expected_names
    present = set(data) | {p[:-2] for p in instanced_prefixes if any(k.startswith(p) for k in extra)}
    if hybrid_meta and hybrid_meta.get("has_hybrid"):
        require(all(k.startswith(instanced_prefixes) for k in extra) or len(data) > 0, "Wrong exported objects")
    else:
        require(set(data) == expected_names, "Wrong exported objects")
    is_animated = bool(anim_meta and anim_meta.get("animated"))
    h_mod = (hybrid_meta or {}).get("modified") or set()
    if is_animated and not (hybrid_meta and hybrid_meta.get("has_hybrid")):
        require(anim_info is not None, "Missing animation report")
        if anim_meta.get("rigs"):
            require(
                bool(anim_info.get("armatures")),
                "Expected armature in rigged scene",
            )
        expected_clips = anim_meta.get("clips") or []
        actions = set(anim_info.get("actions") or [])
        if expected_clips:
            require(
                all(c in actions for c in expected_clips),
                f"Missing animation clips: {sorted(set(expected_clips) - actions)}",
            )
        else:
            require(bool(actions), "Expected animation clip in animated scene")
    actual = {}
    for name, obj in nodes.items():
        if "p_" + name not in data:
            if any(k.startswith(f"p_{name}__") for k in data):
                continue
        raw = data["p_" + name]
        if solid:
            if raw.get("open"):
                require(
                    raw["faces"] > 0 and raw["material"] == "m_" + name,
                    name + " open mesh faces or material",
                )
            else:
                require(
                    raw["volume"] > 0 and raw["material"] == "m_" + name,
                    name + " volume or material",
                )
            require(
                name in (hybrid_meta or {}).get("remeshed", ()) or obj["genus"] is None or raw.get("open") or raw["genus"] == obj["genus"],
                name + " wrong genus",
            )
            skip_xform = (
                is_animated
                or obj.get("animated")
                or obj.get("imported")
                or name in h_mod
            )
            if not skip_xform:
                require(
                    all(abs(a - b) < EPS for a, b in zip(raw["origin"], obj["center"]))
                    and all(abs(x - 1) < EPS for x in raw["scale"]),
                    name + " wrong transform",
                )
                sign = 1 if sum(a * b for a, b in zip(raw["q"], obj["q"])) >= 0 else -1
                require(
                    all(abs(a - sign * b) < EPS for a, b in zip(raw["q"], obj["q"])),
                    name + " wrong orientation",
                )
            require(
                not set(obj["avoid"]).intersection(raw["surface_hits"]),
                name + " forbidden surface intersection",
            )
            actual[name] = raw
            continue
        bounds = raw["bounds"]
        require(
            all(
                abs(a - b) < EPS
                for xs, ys in zip(bounds, obj["bounds"])
                for a, b in zip(xs, ys)
            ),
            name + " bounds mismatch",
        )
        require(
            raw["materials"] and raw["materials"][0][0] == "m_" + name,
            name + " material mismatch",
        )
        actual[name] = dict(obj, bounds=bounds)
    return actual if solid else constraints(actual)


def compute_diff(path, ref_map, geometry, tmp):
    """Render 4 draft orthographic views natively via agent3d and analyze discrepancies against refs."""
    render_views(path, tmp, draft=True)
    rendered_map = {
        key: (tmp / (key + ".png")).read_bytes()
        for key in ("iso", "top", "front", "side")
    }
    report, diff_images = analyze_discrepancies(ref_map, rendered_map, geometry=geometry)
    return report, rendered_map, diff_images


SIDECAR_NAMES = ("buildings.json", "interiors.json", "stats.json", "lamps.json")


def _encode_sidecar_bytes(value):
    if isinstance(value, (bytes, bytearray)):
        return bytes(value)
    if isinstance(value, str):
        return value.encode("utf-8")
    return json.dumps(value, indent=2).encode("utf-8")


def _store_sidecar_blob(root: Path, name: str, raw: bytes) -> dict:
    import hashlib
    safe_name = Path(name).name
    require(safe_name == name and safe_name.endswith(".json"), f"Invalid sidecar name: {name}")
    digest = hashlib.sha256(raw).hexdigest()
    sc_dir = root / "sidecars"
    sc_dir.mkdir(parents=True, exist_ok=True)
    rel = f"sidecars/{digest[:16]}_{safe_name}"
    dest = root / rel
    if not dest.exists() or sha(dest) != digest:
        tmp = sc_dir / f".{digest[:16]}_{safe_name}.tmp"
        tmp.write_bytes(raw)
        tmp.replace(dest)
    return {"file": rel, "sha256": digest}


def _sync_sidecars(root: Path, entry: dict) -> None:
    sidecars = entry.get("sidecars")
    if not isinstance(sidecars, dict) or not sidecars:
        return
    for name, meta in sidecars.items():
        if not isinstance(meta, dict) or "file" not in meta or "sha256" not in meta:
            continue
        blob_path = (root / meta["file"]).resolve()
        require(blob_path.is_file() and blob_path.is_relative_to(root.resolve()), f"Missing sidecar blob: {meta['file']}")
        raw = blob_path.read_bytes()
        import hashlib
        require(hashlib.sha256(raw).hexdigest() == meta["sha256"], f"Corrupted sidecar blob: {meta['file']}")
        dest = root / Path(name).name
        if dest.is_file() and sha(dest) == meta["sha256"]:
            continue
        tmp = root / f".{Path(name).name}.{os.getpid()}.tmp"
        tmp.write_bytes(raw)
        tmp.replace(dest)


def recover_sidecars(project) -> dict:
    """Crash-recovery helper: align working sidecar JSON files with the latest published revision."""
    root = Path(project).resolve()
    head = root / "assembly.json"
    if not head.is_file():
        return {"recovered": False, "revision": 0}
    with file_lock(root / ".lock"):
        hist = json.loads(head.read_text(encoding="utf-8"))
        if not hist:
            return {"recovered": False, "revision": 0}
        last = hist[-1]
        if last.get("sidecars"):
            _sync_sidecars(root, last)
            return {"recovered": True, "revision": last.get("revision", len(hist)), "sidecars": sorted(last["sidecars"])}
        return {"recovered": False, "revision": last.get("revision", len(hist))}


def execute_scene(project, action, data=None, expected=None, engine=None, actor="CLI", sidecars=None):
    if action == "catalog":
        from agent3d.api_registry import API_VERSION

        presets = list_presets()
        return {
            "api_version": API_VERSION,
            "materials": sorted(presets["materials"].keys()),
            "material_presets": presets["materials"],
            "scenes": sorted(presets["scenes"].keys()),
            "scene_presets": presets["scenes"],
            "assets": list_assets(),
            "modifier_types": list(MODIFIERS), "shader_node_types": list(SHADERS),
            "geo_node_types": list(GEO_NODE_TYPES),
            "geo_field_types": list(GEO_FIELD_TYPES),
            "mesh_generators": list_mesh_generators(),
            "import_formats": ["glb", "obj", "stl"],
            "pbr_textures_preserved": True,
        }
    root = Path(project).resolve()
    root.mkdir(exist_ok=True, parents=True)
    head = root / "assembly.json"
    with (
        file_lock(root / ".lock"),
        tempfile.TemporaryDirectory(dir=root) as td,
    ):
        tmp = Path(td)
        require(
            not (root / "history.json").exists(),
            "Use a separate directory for assemblies",
        )
        hist = json.loads(head.read_text(encoding="utf-8")) if head.exists() else []
        rev = len(hist)
        if expected is not None:
            require(expected == rev, "Stale revision")

        def source(entry):
            p = root / entry["file"]
            require(p.parent == root and sha(p) == entry["sha256"], "Damaged revision")
            return p

        old = {}
        if hist:
            last = hist[-1]
            if last.get("sidecars"):
                _sync_sidecars(root, last)
            path = source(last)
            doc = last["spec"]
            old = solve(doc)
        else:
            require(action == "apply", "No project")
        if action == "preview":
            render_views(path, tmp, draft=False)
            dest = root / f"views-{rev:03}"
            dest.mkdir(exist_ok=True)
            files = []
            for key in ("iso.png", "top.png", "front.png", "side.png"):
                (tmp / key).replace(dest / key)
                files.append(str(dest / key))
            return {"revision": rev, "files": files}
        if action == "diff":
            ref_map = normalize_references(data)
            require(ref_map, "Добавьте хотя бы одно эталонное изображение")
            geo = last.get("geometry") or {
                k: {"bounds": v["bounds"]} for k, v in old.items() if "bounds" in v
            }
            report, _, _ = compute_diff(path, ref_map, geo, tmp)
            return dict(revision=rev, **report)
        if action == "faces":
            require(
                isinstance(data, dict)
                and set(data) <= {"id", "side", "outer", "degrees", "expected_count"}
                and isinstance(data.get("id"), str)
                and data["id"] in old,
                "Provide valid object id",
            )
            require(
                data.get("side") in ("top", "bottom", "left", "right", "front", "back")
                and type(data.get("degrees", 1)) in (int, float)
                and 0 <= data.get("degrees", 1) < 90
                and type(data.get("outer", False)) == bool,
                "Invalid selector",
            )
            selected = select_faces(path, data)
            require(
                data.get("expected_count", selected["count"]) == selected["count"],
                f"Unexpected face count: {selected['count']}",
            )
            return dict(revision=rev, **selected)
        if action == "query" and "geometry" in last:
            old = {
                k: dict(v, bounds=last["geometry"][k]["bounds"]) for k, v in old.items()
            }
        if action == "query":
            return {
                "revision": rev,
                "params": doc.get("params", {}),
                "objects": query(old, {} if data is None else data),
            }
        if action == "render_photo":
            require(doc.get("mode") == "solid", "Фоторендер доступен только в режиме solid")
            cfg = data if isinstance(data, dict) else {}
            doc = photo_backend(doc, cfg.get("backend"))
            size = cfg.get("size", "800x600")
            spp = cfg.get("spp", 32)
            camera = cfg.get("camera")
            photo = cfg.get("photo")
            transparent = bool(cfg.get("transparent", False))
            render_v2 = cfg.get("render_v2")
            render_control = cfg.get("render_control")
            dest = root / f"photo-{rev:03}.png"
            if has_hybrid(doc) or native_photo_enabled(doc):
                info = render_blend_photo(
                    path,
                    doc,
                    dest,
                    size=size,
                    spp=spp,
                    camera=camera,
                    transparent=transparent,
                    render_v2=render_v2,
                    render_control=render_control,
                )
            else:
                info = render_photo(
                    doc,
                    dest,
                    size=size,
                    spp=spp,
                    camera=camera,
                    photo=photo,
                    transparent=transparent,
                )
            return dict(revision=rev, **info)
        if action == "render_video":
            h_meta_vid = _hybrid_meta(doc)
            require(has_animation(doc) or h_meta_vid["animated"], "Сцена не содержит анимации")
            cfg = data if isinstance(data, dict) else {}
            fmt = cfg.get("format", "gif")
            require(fmt in ("gif", "mp4"), "Format must be gif or mp4")
            clip = cfg.get("clip") or None
            frames = cfg.get("frames", min(24, (last.get("animation") or {}).get("frames", 24)))
            size = cfg.get("size", "480x360")
            dest = root / f"anim-{rev:03}.{fmt}"
            if has_hybrid(doc):
                info = render_blend_video(
                    path, doc, dest, fmt=fmt, frames=min(int(frames), 24), size=size
                )
            else:
                info = render_media(doc, dest, fmt=fmt, clip=clip, size=size, frames=frames, preview=True)
            return dict(revision=rev, **info)
        if action == "verify":
            return {
                "revision": rev,
                ("geometry" if "geometry" in last else "contacts"): inspect(
                    path,
                    old,
                    tmp,
                    anim_meta=last.get("animation"),
                    hybrid_meta=_hybrid_meta(doc),
                ),
            }
        require(expected == rev, "Provide current revision (0 for new project)")
        candidate = tmp / "new.glb"
        details = {}
        if action == "rollback":
            require(rev >= 2, "No previous revision")
            target = hist[-2]
            doc = target["spec"]
            shutil.copyfile(source(target), candidate)
            require(sha(candidate) == target["sha256"], "Restore mismatch")
            details["restored_from"] = target["revision"]
        elif action == "restore":
            target_rev = data["revision"] if isinstance(data, dict) else data
            require(type(target_rev) == int and 1 <= target_rev <= len(hist), f"Invalid revision number: {target_rev}")
            target = hist[target_rev - 1]
            doc = target["spec"]
            shutil.copyfile(source(target), candidate)
            require(sha(candidate) == target["sha256"], "Restore mismatch")
            details["restored_from"] = target["revision"]
        elif action == "publish":
            doc = data["spec"]
            require(data["base"] == rev, "Stale revision")
            shutil.copyfile(data["file"], candidate)
            require(sha(candidate) == data["sha256"], "Preview changed")
        elif action in ("apply", "session"):
            doc = data
        elif action == "patch":
            require(isinstance(data, dict) and data, "Expected object patch")
            items = doc["objects"].copy()
            imports = dict(doc.get("imports") or {})
            deleted = set()
            for name, fields in data.items():
                if fields is None:
                    if name in items:
                        del items[name]
                        deleted.add(name)
                    elif name in imports:
                        del imports[name]
                        deleted.add(name)
                    else:
                        raise ValueError("Missing node " + name)
                else:
                    require(isinstance(fields, dict), "Expected fields for " + name)
                    if name in imports:
                        imports[name] = {**imports[name], **fields}
                    else:
                        items[name] = {**items.get(name, {}), **fields}
            doc = dict(doc, objects=items)
            if imports:
                doc["imports"] = imports
            elif "imports" in doc:
                doc.pop("imports", None)
            if deleted and "semantics" in doc:
                doc["semantics"] = {k: v for k, v in doc["semantics"].items() if k not in deleted}
            for key in ("modifiers", "shader_nodes"):
                if deleted and key in doc:
                    doc[key] = {k:v for k,v in doc[key].items() if k not in deleted}
            if deleted and doc.get("blender_ops"):
                kept_ops = []
                for bop in doc["blender_ops"]:
                    if bop.get("id") in deleted:
                        continue
                    if bop.get("op") == "rigid_body":
                        active = [
                            a
                            for a in (bop.get("active") or [])
                            if (a if isinstance(a, str) else a.get("id")) not in deleted
                        ]
                        if not active:
                            continue
                        bop = dict(bop, active=active)
                        if bop.get("passive"):
                            bop["passive"] = [p for p in bop["passive"] if p not in deleted]
                    elif bop.get("op") == "cloth" and bop.get("colliders"):
                        bop = dict(bop, colliders=[c for c in bop["colliders"] if c not in deleted])
                    kept_ops.append(bop)
                if kept_ops:
                    doc["blender_ops"] = kept_ops
                else:
                    doc.pop("blender_ops", None)
        elif action == "region":
            doc = apply_region_op(doc, data, last.get("geometry"))
        elif action == "material":
            doc = apply_material_op(doc, data)
        elif action == "animate":
            doc = apply_anim_op(doc, data)
        elif action in ("mesh_op", "blender_op"):
            doc = apply_blender_op(doc, data)
        elif action == "import_mesh":
            require(
                isinstance(data, dict) and doc.get("mode") == "solid",
                "Импорт мешей доступен только в режиме solid",
            )
            p_str = data.get("path")
            if p_str is not None:
                require(isinstance(p_str, str) and bool(p_str.strip()), "Invalid path")
                mp = Path(p_str).expanduser().resolve()
                require(mp.is_file(), f"Mesh file not found: {mp}")
                size = mp.stat().st_size
                require(
                    0 < size <= 16_000_000,
                    "Размер файла меша должен быть от 1 байта до 16 МБ",
                )
                raw_bytes = mp.read_bytes()
                filename = data.get("filename") or mp.name
            else:
                raw_b64 = data.get("content", "")
                require(isinstance(raw_b64, str) and raw_b64, "Provide path or base64 content")
                raw_bytes = base64.b64decode(raw_b64, validate=True)
                filename = data.get("filename", "mesh.glb")
            asset = store_mesh_asset(root, filename, raw_bytes)
            existing = set(doc.get("objects") or {}) | set(doc.get("imports") or {})
            obj_id = data.get("id")
            if not obj_id:
                stem = Path(filename).stem.lower()
                stem = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in stem)
                if not stem or not stem[0].isalpha():
                    stem = "mesh_" + stem
                stem = stem[:28]
                obj_id = stem
                n = 1
                while obj_id in existing:
                    obj_id = f"{stem[:24]}_{n}"
                    n += 1
            entry_cfg = {"file": asset["file"], "sha256": asset["sha256"]}
            for k in ("at", "rotate", "scale", "color", "metallic", "material", "group"):
                if k in data and data[k] is not None:
                    entry_cfg[k] = data[k]
            imports = dict(doc.get("imports") or {})
            imports[obj_id] = entry_cfg
            doc = dict(doc, imports=imports)
        elif action == "add_asset":
            doc = apply_add_asset(doc, data)
        elif action in ("modifier", "shader_nodes"):
            doc = edit_recipe(doc, action, data)
        elif action == "geo_nodes":
            doc = apply_geo_nodes(doc, data)
        elif action == "generate_mesh":
            require(
                isinstance(data, dict) and doc.get("mode") == "solid",
                "Генерация мешей доступна только в режиме solid",
            )
            prompt = data.get("prompt", "")
            gen_provider = data.get("provider", "auto")
            gen_fmt = data.get("format", "obj")
            filename, raw_bytes, gen_meta = generate_mesh_bytes(
                prompt, provider=gen_provider, fmt=gen_fmt
            )
            asset = store_mesh_asset(root, filename, raw_bytes)
            existing = set(doc.get("objects") or {}) | set(doc.get("imports") or {})
            obj_id = data.get("id")
            if not obj_id:
                stem = Path(filename).stem.lower()
                stem = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in stem)
                if not stem or not stem[0].isalpha():
                    stem = "gen_" + stem
                stem = stem[:28]
                obj_id = stem
                n = 1
                while obj_id in existing:
                    obj_id = f"{stem[:24]}_{n}"
                    n += 1
            entry_cfg = {"file": asset["file"], "sha256": asset["sha256"]}
            for k in ("at", "rotate", "scale", "color", "metallic", "material", "group"):
                if k in data and data[k] is not None:
                    entry_cfg[k] = data[k]
            imports = dict(doc.get("imports") or {})
            imports[obj_id] = entry_cfg
            doc = dict(doc, imports=imports)
            details["generated_mesh"] = {"id": obj_id, **gen_meta}
        elif action == "set":
            require(
                isinstance(data, dict)
                and data
                and data.keys() <= doc.get("params", {}).keys(),
                "Unknown or empty parameters",
            )
            doc = dict(doc, params={**doc["params"], **data})
        else:
            raise ValueError(action)
        nodes = solve(doc)
        anim_meta = None
        h_meta = _hybrid_meta(doc)
        if action not in ("rollback", "restore", "publish"):
            has_bob = any(not o.get("imported") for o in nodes.values())
            base_glb = tmp / "base.glb" if h_meta["has_hybrid"] else candidate
            if has_bob:
                worker = engine or Engine()
                try:
                    details.update(worker.build(nodes, base_glb, doc=doc))
                    anim_meta = details.get("animation")
                finally:
                    if not engine:
                        worker.close()
            if h_meta["has_hybrid"]:
                run_mesh_stage(root, doc, base_glb if has_bob else None, candidate)
                if h_meta["animated"] and not anim_meta:
                    anim_meta = {
                        "animated": True,
                        "fps": h_meta["fps"],
                        "frames": h_meta["frames"],
                        "clips": [],
                        "rigs": [],
                    }
                    details["animation"] = anim_meta
        elif action in ("rollback", "restore"):
            anim_meta = target.get("animation")
        elif action == "publish":
            anim_meta = data.get("animation")
        contacts = inspect(
            candidate, nodes, tmp, anim_meta=anim_meta, hybrid_meta=h_meta
        )
        old_labels = last["spec"].get("semantics", {}) if hist else {}
        changed = sorted(
            k for k in old.keys() | nodes.keys()
            if old.get(k) != nodes.get(k) or old_labels.get(k) != doc.get("semantics", {}).get(k)
        )
        if doc.get("mode") == "solid":
            changed = affected(doc, last["spec"] if hist else {}, changed)
        if hist:
            source(last)
        name = f"assembly-{rev + 1:03}.glb"
        require(not (root / name).exists(), "Occupied revision path")
        result = dict(
            revision=rev + 1,
            file=name,
            sha256=sha(candidate),
            changed=changed,
            contacts=contacts,
            **details,
        )
        if doc.get("mode") == "solid":
            result["geometry"] = result.pop("contacts")
        memory = (
            data.get("memory", "")
            if action == "publish"
            else target.get("memory", "")
            if action in ("rollback", "restore")
            else last.get("memory", "")
            if hist and action != "apply"
            else ""
        )
        # Versioned sidecar metadata (buildings.json, interiors.json, stats.json, lamps.json)
        new_sidecars = {}
        if action in ("rollback", "restore"):
            new_sidecars = dict(target.get("sidecars") or {})
        elif hist and last.get("sidecars"):
            new_sidecars = dict(last["sidecars"])
        else:
            for sname in SIDECAR_NAMES:
                sp = root / sname
                if sp.is_file():
                    new_sidecars[sname] = _store_sidecar_blob(root, sname, sp.read_bytes())
        if isinstance(sidecars, dict):
            for sname, sval in sidecars.items():
                if sval is None:
                    new_sidecars.pop(sname, None)
                else:
                    new_sidecars[sname] = _store_sidecar_blob(root, sname, _encode_sidecar_bytes(sval))
        if new_sidecars:
            result["sidecars"] = new_sidecars
        hist.append(dict(result, spec=doc, action=action, actor=actor, memory=memory))
        meta = tmp / "manifest"
        meta.write_text(json.dumps(hist, indent=2), encoding="utf-8")
        candidate.replace(root / name)
        try:
            meta.replace(head)
        except OSError:
            (root / name).unlink()
            raise
        if new_sidecars:
            _sync_sidecars(root, result)
        return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("project")
    parser.add_argument(
        "action",
        choices=[
            "apply",
            "set",
            "patch",
            "region",
            "material",
            "animate",
            "modifier", "shader_nodes", "geo_nodes",
            "mesh_op",
            "blender_op",
            "import_mesh",
            "add_asset",
            "generate_mesh",
            "faces",
            "catalog",
            "diff",
            "preview",
            "render_video",
            "render_photo",
            "query",
            "verify",
            "rollback",
            "restore",
        ],
    )
    parser.add_argument("payload", nargs="?", default="{}")
    parser.add_argument("--expected", type=int)
    args = parser.parse_args()
    payload = json.loads(
        Path(args.payload).read_text() if args.action == "apply" else args.payload
    )
    if args.action == "diff" and isinstance(payload, dict):
        if isinstance(payload.get("references"), dict):
            payload["references"] = {
                k: (
                    base64.b64encode(Path(v).read_bytes()).decode()
                    if isinstance(v, str) and len(v) < 512 and Path(v).is_file()
                    else v
                )
                for k, v in payload["references"].items()
            }
        elif (
            isinstance(payload.get("reference"), str)
            and len(payload["reference"]) < 512
            and Path(payload["reference"]).is_file()
        ):
            payload["reference"] = base64.b64encode(
                Path(payload["reference"]).read_bytes()
            ).decode()
    if args.action == "import_mesh" and isinstance(payload, dict) and payload.get("path"):
        mp = Path(payload.pop("path"))
        payload.setdefault("filename", mp.name)
        payload["content"] = base64.b64encode(mp.read_bytes()).decode()
    print(
        json.dumps(
            execute_scene(args.project, args.action, payload, args.expected), indent=2
        )
    )


if __name__ == "__main__":
    main()
