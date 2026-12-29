"""Loopback-only viewer for trusted local Agent3D assemblies."""

import argparse
import json
import mimetypes
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import uuid
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit
import agent3d.visual as visual
from agent3d.desk import DEMOS, HERE, WEB, require, sha
from agent3d.animate import render_media
from agent3d.assembly import (
    Engine,
    _hybrid_meta,
    compute_diff,
    execute_scene,
    has_animation,
    has_hybrid,
    solve,
)
from agent3d.assets import list_assets
from agent3d.factory_live import factory_live, factory_sessions
from agent3d.graph import check_id
from agent3d.hybrid import native_photo_enabled, photo_backend, render_blend_photo, render_blend_video
from agent3d.materials import list_presets, render_photo
from agent3d.mesh_gateway import list_mesh_generators
from agent3d.multiview import normalize_references
from agent3d.planner import propose, providers

WEB = HERE / "web"
lock = threading.Lock()
render_sem = threading.Semaphore(2)
engine = None


def _cache_put(store, limit, key, value, on_evict=None):
    """Caller must hold lock."""
    while len(store) >= limit:
        old_key = next(iter(store))
        old_val = store.pop(old_key)
        if on_evict:
            on_evict(old_val)
    store[key] = value


def history(root):
    return json.loads((root / "assembly.json").read_text())


def export(root, entry):
    src = root / entry["file"]
    require(
        src.resolve().parent == root and sha(src) == entry["sha256"], "Damaged revision"
    )
    raw = src.read_bytes()
    require(raw[:4] == b"glTF", "Export failed")
    return raw


pending = {}
diffs = {}
media_cache = {}
_history_cache = {}
active_ops = {}


def _history_entry(root):
    manifest = root / "assembly.json"
    st = manifest.stat()
    stamp = (st.st_mtime_ns, st.st_size)
    with lock:
        cached = _history_cache.get(root)
        if cached and cached[:2] == stamp:
            return cached[2], cached[3]
    entries = json.loads(manifest.read_text())
    raw = json.dumps(entries).encode()
    etag = f'"{stamp[0]:x}-{stamp[1]:x}"'
    with lock:
        _cache_put(_history_cache, 32, root, (*stamp, raw, etag))
    return raw, etag


def remove(token):
    pending.pop(token)["tmp"].cleanup()


def plan(root, expected, data):
    entries = history(root)
    require(expected == len(entries), "Stale revision")
    kind = data["provider"]
    feedback = ""
    for attempt in range(1 if kind == "local" else 2):
        tmp = tempfile.TemporaryDirectory()
        folder = Path(tmp.name)
        try:
            doc, summary, changes = propose(
                kind,
                data["text"],
                entries[-1]["spec"],
                data["selected"],
                feedback,
                region=data.get("region"),
            )
            with lock:
                result = execute_scene(folder, "apply", doc, 0, engine)
                blob = export(folder, result)
            break
        except (
            ValueError,
            TypeError,
            RuntimeError,
            KeyError,
            AttributeError,
            IndexError,
        ) as exc:
            tmp.cleanup()
            if kind == "local" or attempt:
                raise ValueError(str(exc)) from exc
            feedback = str(exc).replace(str(folder), "preview")[-350:]
    token = uuid.uuid4().hex
    require(len(history(root)) == expected, "Stale revision")
    with lock:
        _cache_put(
            pending,
            12,
            token,
            {
                "root": root,
                "tmp": tmp,
                "base": expected,
                "file": folder / result["file"],
                "spec": doc,
                "sha256": result["sha256"],
                "blob": blob,
                "actor": kind,
            },
            on_evict=lambda item: item["tmp"].cleanup(),
        )
    return {
        "token": token,
        "summary": summary,
        "changed": changes,
        "attempts": attempt + 1,
        "removed": sorted(
            entries[-1]["spec"]["objects"].keys() - doc["objects"].keys()
        ),
    }


class Studio(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send(self, data, kind="application/json", code=200, headers=None):
        if code == 304:
            self.send_response(304)
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "no-store")
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if not isinstance(data, bytes):
            data = json.dumps(data).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store" if "json" in kind else "no-cache")
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def handle_api(self, write):
        host = f"127.0.0.1:{self.server.server_port}"
        require(
            self.headers.get("Host") == host
            and self.headers.get("Origin", "http://" + host) == "http://" + host,
            "Invalid origin",
        )
        path = urlsplit(self.path).path
        if not write:
            if path == "/providers":
                return self.send({**providers(), "silhouette": "Реконструкция · офлайн"})
            media = re.fullmatch(r"/media/([a-f0-9]{32})\.(gif|mp4|png)", path)
            if media:
                token = media[1]
                with lock:
                    item = media_cache.get(token)
                    require(item is not None, "Media expired")
                    data = item["bytes"]
                    mime = item["mime"]
                    fname = item["filename"]
                safe_fname = re.sub(r"[^a-zA-Z0-9._-]", "_", fname)
                self.send_response(200)
                self.send_header("Content-Type", mime)
                self.send_header(
                    "Content-Disposition",
                    f'attachment; filename="{safe_fname}"',
                )
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            view = re.fullmatch(r"/view/([a-f0-9]{32})/([a-z0-9_-]+)\.png", path)
            if view:
                token, key = view[1], view[2]
                with lock:
                    item = pending.get(token) or diffs.get(token)
                    require(item is not None, "Preview expired")
                    blob = (
                        item["images"][int(key)]
                        if key.isdigit()
                        else item["named_images"][key]
                    )
                return self.send(blob, "image/png")
            if path.startswith("/draft/"):
                token = path.split("/")[-1].removesuffix(".glb")
                with lock:
                    item = pending.get(token)
                    require(item is not None, "Preview expired")
                    blob = item["blob"]
                return self.send(blob, "model/gltf-binary")
            if path == "/api/presets":
                return self.send(
                    {
                        **list_presets(),
                        "assets": list_assets(),
                        "mesh_generators": list_mesh_generators(),
                    }
                )
            if path == "/projects":
                return self.send(list(self.server.projects))
            if re.fullmatch(r"/renders/material_lab/(?:index\.html|(?:[a-z]+-)?[a-z]+\.png|report\.json)", path):
                root = (HERE / "renders" / "material_lab").resolve()
                f = (root / Path(path).name).resolve()
                if f.parent == root and f.is_file():
                    return self.send(f.read_bytes(), mimetypes.guess_type(f.name)[0])
            if re.fullmatch(r"/renders/agent_diagnostics/(?:index\.html|[a-z_]+\.png)", path):
                root = (HERE / "renders" / "agent_diagnostics").resolve()
                f = (root / Path(path).name).resolve()
                if f.parent == root and f.is_file():
                    return self.send(f.read_bytes(), mimetypes.guess_type(f.name)[0])
            # Only the bundled comparison and its stills are public here.
            if path == "/renders/glass_caustic.png" or re.fullmatch(
                r"/renders/lodge(?:_compare\.html|(?:_deck|_dock|_dock_neutral|_interior_deck|"
                r"_(?:agent3d|optics|final|caustics|v4)_(?:lake|deck|dock))?\.png)",
                path,
            ):
                root = HERE / "renders"
                f = (root / Path(path).name).resolve()
                if f.parent == root and f.is_file():
                    return self.send(f.read_bytes(), mimetypes.guess_type(f.name)[0])
            f = (WEB / ("index.html" if path == "/" else path[1:])).resolve()
            if f.is_relative_to(WEB) and f.is_file():
                return self.send(f.read_bytes(), mimetypes.guess_type(f.name)[0])
        if path == "/create" and write:
            require(
                self.headers.get("X-Agent3D") == "studio"
                and 0 < int(self.headers["Content-Length"]) < 1024,
                "Invalid request",
            )
            name = json.loads(self.rfile.read(int(self.headers["Content-Length"])))[
                "name"
            ]
            require(
                re.fullmatch("[a-z][a-z0-9_-]{0,32}", name)
                and name not in self.server.projects,
                "Invalid or duplicate name",
            )
            root = self.server.workspace / name
            root.mkdir(parents=True, exist_ok=False)
            try:
                with lock:
                    execute_scene(
                        root,
                        "apply",
                        {
                            "mode": "solid",
                            "params": {},
                            "objects": {
                                "block": {
                                    "shape": ["box", 0.2, 0.2, 0.2],
                                    "color": "#579eb1",
                                }
                            },
                        },
                        0,
                        engine,
                        actor="Studio",
                    )
            except (ValueError, RuntimeError, OSError, subprocess.TimeoutExpired):
                shutil.rmtree(root)
                raise
            self.server.projects[name] = root
            return self.send({"project": name})
        m = re.fullmatch(r"/api/([a-z0-9_-]+)/(history|edit|[1-9][0-9]*\.glb)", path)
        require(m and m[1] in self.server.projects, "Unknown project")
        root = self.server.projects[m[1]]
        if write:
            require(
                m[2] == "edit"
                and self.headers.get("Content-Type") == "application/json"
                and self.headers.get("X-Agent3D") == "studio",
                "Invalid request",
            )
            size = int(self.headers.get("Content-Length", "0"))
            require(0 < size <= 24000000, "Invalid body size")
            command = json.loads(self.rfile.read(size))
            expected = command["expected"]
            require(type(expected) == int and expected > 0, "Missing revision")
            action = command["action"]
            if action == "factory_live":
                return self.send(factory_live(root, expected, command.get("data"), history_fn=history))
            if action == "diff":
                entries = history(root)
                require(expected == len(entries), "Stale revision")
                ref_map = normalize_references(command.get("data") or {})
                require(ref_map, "Добавьте хотя бы одно эталонное изображение")
                last = entries[-1]
                src = root / last["file"]
                require(
                    src.resolve().parent == root and sha(src) == last["sha256"],
                    "Damaged revision",
                )
                old = solve(last["spec"])
                geo = last.get("geometry") or {
                    k: {"bounds": v["bounds"]} for k, v in old.items() if "bounds" in v
                }
                with render_sem, tempfile.TemporaryDirectory(dir=root) as td:
                    report, rendered_map, diff_images = compute_diff(
                        src, ref_map, geo, Path(td)
                    )
                token = uuid.uuid4().hex
                with lock:
                    _cache_put(
                        diffs,
                        12,
                        token,
                        {
                            "images": [
                                rendered_map[k] for k in ("iso", "top", "front", "side")
                            ],
                            "named_images": {**rendered_map, **diff_images},
                        },
                    )
                return self.send(
                    {
                        "token": token,
                        "revision": expected,
                        "views": ["iso", "top", "front", "side"],
                        "diff_views": list(diff_images.keys()),
                        **report,
                    }
                )
            if action == "validate_scene":
                from agent3d.scene_validator import validate_project

                entries = history(root)
                require(expected == len(entries), "Stale revision")
                last = entries[-1]
                doc = last["spec"]
                stats_path = root / "stats.json"
                stats_data = json.loads(stats_path.read_text()) if stats_path.is_file() else None
                glb_path = root / last["file"] if last.get("file") else None
                interiors_path = root / "interiors.json"
                interiors_data = json.loads(interiors_path.read_text()) if interiors_path.is_file() else None
                return self.send(
                    validate_project(
                        root,
                        doc,
                        stats_data,
                        glb_path=glb_path if (glb_path is not None and glb_path.is_file()) else None,
                        interiors=interiors_data,
                    )
                )
            if action == "cancel_op":
                cfg = command.get("data") or {}
                op_id = cfg.get("op_id")
                cancelled = 0
                with lock:
                    for key, op in list(active_ops.items()):
                        if (op_id and key == op_id) or (not op_id and op.get("project") == m[1]):
                            op["event"].set()
                            proc = op.get("proc")
                            if proc is not None and proc.poll() is None:
                                try:
                                    proc.terminate()
                                except OSError:
                                    pass
                            cancelled += 1
                return self.send({"ok": True, "cancelled": cancelled})
            if action == "render_diagnostics":
                from agent3d.sdk import Scene

                entries = history(root)
                require(expected == len(entries), "Stale revision")
                cfg = command.get("data") or {}
                layer = str(cfg.get("layer", "albedo"))
                allowed_layers = ("beauty", "albedo", "normal", "depth", "primitive", "variance", "lod", "motion", "spp", "history_confidence")
                require(layer in allowed_layers, f"Unknown diagnostic layer: {layer}")
                sz_str = str(cfg.get("size", "480x270"))
                sw, sh = (int(v) for v in sz_str.lower().split("x"))
                spp = max(4, int(cfg.get("spp", 4)))
                cam = cfg.get("camera")
                op_id = str(cfg.get("op_id") or uuid.uuid4().hex)
                cancel_ev = threading.Event()
                with lock:
                    active_ops[op_id] = {"event": cancel_ev, "proc": None, "project": m[1]}
                try:
                    with render_sem, tempfile.TemporaryDirectory(dir=root) as td:
                        if cancel_ev.is_set():
                            return self.send({"ok": False, "cancelled": True})
                        with Scene(root) as sc:
                            res = sc.render_diagnostics(
                                td,
                                layers=[layer] if layer != "beauty" else ["beauty"],
                                size=(sw, sh),
                                spp=spp,
                                camera=cam,
                            )
                        if cancel_ev.is_set():
                            return self.send({"ok": False, "cancelled": True})
                        img_path = Path(res["files"][layer])
                        blob = img_path.read_bytes()
                    token = uuid.uuid4().hex
                    fname = re.sub(r"[^a-zA-Z0-9._-]", "_", f"{m[1]}-{layer}.png")
                    with lock:
                        _cache_put(
                            media_cache,
                            8,
                            token,
                            {"bytes": blob, "mime": "image/png", "filename": fname},
                        )
                    return self.send({
                        "ok": True,
                        "layer": layer,
                        "url": f"/media/{token}.png",
                        "metrics": res["metrics"],
                        "region": res["region"],
                    })
                finally:
                    with lock:
                        active_ops.pop(op_id, None)
            if action == "set_weather":
                from agent3d.terrain import apply_weather_to_doc

                entries = history(root)
                require(expected == len(entries), "Stale revision")
                cfg = command.get("data") or {}
                preset = cfg.get("preset", "rainy_dusk")
                doc = apply_weather_to_doc(
                    entries[-1]["spec"],
                    preset,
                    rain_intensity=cfg.get("rain_intensity"),
                    wind_strength=cfg.get("wind_strength"),
                    project_dir=root,
                )
                rev = execute_scene(root, "apply", doc, expected=expected, actor="Studio")
                return self.send({"ok": True, "revision": rev, "weather": doc["scene"]["weather"]})
            if action == "render_photo":
                entries = history(root)
                require(expected == len(entries), "Stale revision")
                last = entries[-1]
                doc = last["spec"]
                require(doc.get("mode") == "solid", "Фоторендер доступен только в режиме solid")
                cfg = command.get("data") or {}
                doc = photo_backend(doc, cfg.get("backend"))
                size = cfg.get("size", "800x600")
                spp = int(cfg.get("spp", 32))
                camera = cfg.get("camera")
                photo = cfg.get("photo")
                transparent = bool(cfg.get("transparent", False))
                with render_sem, tempfile.TemporaryDirectory(dir=root) as td:
                    out = Path(td) / "photo.png"
                    if has_hybrid(doc) or native_photo_enabled(doc):
                        src = root / last["file"]
                        require(
                            src.resolve().parent == root and sha(src) == last["sha256"],
                            "Damaged revision",
                        )
                        render_blend_photo(src, doc, out, size=size, spp=spp, camera=camera, transparent=transparent)
                    else:
                        render_photo(
                            doc,
                            out,
                            size=size,
                            spp=spp,
                            camera=camera,
                            photo=photo,
                            transparent=transparent,
                        )
                    blob = out.read_bytes()
                token = uuid.uuid4().hex
                fname = re.sub(r"[^a-zA-Z0-9._-]", "_", f"{m[1]}-v{expected}.png")
                with lock:
                    _cache_put(
                        media_cache,
                        8,
                        token,
                        {"bytes": blob, "mime": "image/png", "filename": fname},
                    )
                return self.send(
                    {
                        "token": token,
                        "url": f"/media/{token}.png",
                        "filename": fname,
                        "size": size,
                        "spp": spp,
                        "bytes": len(blob),
                    }
                )
            if action == "render_video":
                entries = history(root)
                require(expected == len(entries), "Stale revision")
                last = entries[-1]
                doc = last["spec"]
                h_meta_vid = _hybrid_meta(doc)
                require(has_animation(doc) or h_meta_vid["animated"], "Сцена не содержит анимации")
                cfg = command.get("data") or {}
                fmt = cfg.get("format", "gif")
                require(fmt in ("gif", "mp4"), "Format must be gif or mp4")
                clip = cfg.get("clip") or None
                if clip is not None:
                    require(isinstance(clip, str), "Invalid clip name")
                    check_id(clip)
                frames = int(cfg.get("frames", 24))
                size = cfg.get("size", "480x360")
                with render_sem, tempfile.TemporaryDirectory(dir=root) as td:
                    out = Path(td) / f"anim.{fmt}"
                    if has_hybrid(doc):
                        src = root / last["file"]
                        require(
                            src.resolve().parent == root and sha(src) == last["sha256"],
                            "Damaged revision",
                        )
                        render_blend_video(
                            src, doc, out, fmt=fmt, frames=min(frames, 24), size=size
                        )
                    else:
                        render_media(
                            doc, out, fmt=fmt, clip=clip, size=size, frames=frames, preview=True
                        )
                    blob = out.read_bytes()
                token = uuid.uuid4().hex
                mime = "image/gif" if fmt == "gif" else "video/mp4"
                fname = re.sub(
                    r"[^a-zA-Z0-9._-]",
                    "_",
                    f"{m[1]}-v{expected}{('-' + clip) if clip else ''}.{fmt}",
                )
                with lock:
                    _cache_put(
                        media_cache,
                        8,
                        token,
                        {"bytes": blob, "mime": mime, "filename": fname},
                    )
                return self.send(
                    {
                        "token": token,
                        "url": f"/media/{token}.{fmt}",
                        "format": fmt,
                        "filename": fname,
                        "bytes": len(blob),
                    }
                )
            if action in ("start", "progress", "stop"):
                return self.send(
                    visual.handle(
                        sys.modules[__name__], root, action, expected, command["data"]
                    )
                )
            if action == "plan":
                return self.send(plan(root, expected, command["data"]))
            if action in ("accept", "reject"):
                with lock:
                    token = command["data"]
                    item = pending.get(token)
                    require(item and item["root"] == root, "Preview expired")
                    result = {}
                    if action == "accept":
                        result = execute_scene(
                            root, "publish", item, expected, engine, actor=item["actor"]
                        )
                        _history_cache.pop(root, None)
                    remove(token)
                return self.send(result)
            require(
                action
                in (
                    "apply",
                    "set",
                    "patch",
                    "region",
                    "material",
                    "animate",
                    "modifier", "shader_nodes", "blender_op",
                    "import_mesh",
                    "add_asset",
                    "generate_mesh",
                    "faces",
                    "catalog",
                    "restore",
                    "verify",
                    "preview",
                ),
                "Unknown action",
            )
            with lock:
                data = command.get("data")
                if action == "restore":
                    entries = history(root)
                    require(
                        type(data) == int and 1 <= data < len(entries),
                        "Unknown revision",
                    )
                result = execute_scene(
                    root, action, data, expected, engine, actor="Studio"
                )
                _history_cache.pop(root, None)
            return self.send(result)
        if m[2] == "history":
            raw, etag = _history_entry(root)
            if self.headers.get("If-None-Match") == etag:
                return self.send(b"", code=304, headers={"ETag": etag})
            return self.send(raw, headers={"ETag": etag})
        entries = history(root)
        require(m[2].endswith(".glb"), "Missing model")
        with lock:
            blob = export(root, entries[int(m[2][:-4]) - 1])
        self.send(blob, "model/gltf-binary")

    def dispatch(self, write):
        try:
            self.handle_api(write)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except (
            ValueError,
            KeyError,
            TypeError,
            IndexError,
            OSError,
            RuntimeError,
            subprocess.TimeoutExpired,
        ) as exc:
            self.send({"error": str(exc)[-900:]}, code=400)

    def do_GET(self):
        self.dispatch(False)

    def do_POST(self):
        self.dispatch(True)


def main():
    global engine
    signal.signal(signal.SIGINT, signal.default_int_handler)
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8796)
    parser.add_argument("--workspace", type=Path, default=HERE / "projects")
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("paths", nargs="*", type=Path)
    args = parser.parse_args()
    roots = args.paths or [
        DEMOS / n
        for n in (
            "joint",
            "flange",
            "enclosure",
            "rack",
            "lamp",
            "character",
            "showcase",
            "factory",
            "valley",
            "lodge",
            "physics",
            "lidar_scan",
            "lidar_pointnet_hag",
            "lidar_diorama_conflict",
        )
    ]
    if not args.paths:
        roots.extend(sorted(p.parent for p in args.workspace.glob("*/assembly.json")))
    projects = {p.resolve().name: p.resolve() for p in roots}
    require(
        len(projects) == len(roots)
        and all(
            re.fullmatch("[a-z0-9_-]+", n) and history(p) for n, p in projects.items()
        ),
        "Expected unique assembly folders [a-z0-9_-]",
    )
    http = ThreadingHTTPServer(("127.0.0.1", args.port), Studio)
    http.projects = projects
    http.workspace = args.workspace.resolve()
    engine = Engine()
    url = f"http://127.0.0.1:{http.server_port}/"
    print(url, flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        http.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        for job in list(visual.jobs.values()):
            job.cancel.set()
        http.server_close()
        engine.close()


if __name__ == "__main__":
    main()
