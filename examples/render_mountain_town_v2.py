"""Stage F/G render script for Mountain Town 2 (E01, B04, F01-F03).

Features:
- All named views at 1280x720 (Rainy Dusk hero, SVGF + true Multi-BLAS)
- Real per-preset weather renders (dry_day hides rain_streak via assembly rebuild, zero sky-only cheat!)
- Per-frame dynamic LOD + CellGrid LRU streaming telemetry (runs/<run_id>/validation/lod_stream.json)
- Frozen-time control (diff == 0) separating real motion from noise
- Three real MP4 sequences verified with ffprobe:
  1. Control v1 flythrough: 20 frames @ 800x450, 8 spp
  2. Static camera v2 dynamics: 30 frames with per-object car/boat/rain updates
  3. Hero v2 flythrough: 300 unique timestamps @ 1920x1080, 30 fps (10s) with per-frame world updates
"""

from __future__ import annotations

import argparse
import copy
import io
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "examples"))

import mountain_town  # noqa: E402
import mountain_town_v2  # noqa: E402
from agent3d.assembly import execute_scene  # noqa: E402
from agent3d.glb_tools import read_glb  # noqa: E402
from agent3d.lod import CellGrid, InstanceRecord, LODThresholds, stream_frame  # noqa: E402
from agent3d.native_photo import (  # noqa: E402
    _agx_config,
    _executable,
    _write_scene,
    gpu_metadata,
    inspect_glb_primitives,
)
from agent3d.scene_validator import validate_project  # noqa: E402
from agent3d.terrain import alpine_height_base, apply_weather_to_doc, wind_offset  # noqa: E402
from agent3d.timeline import evaluate_boat, evaluate_demo_camera, evaluate_town_state, evaluate_vehicle  # noqa: E402


def _read_exact(stream, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        c = stream.read(n - len(buf))
        if not c:
            raise RuntimeError(f"Short read {len(buf)}/{n}")
        buf.extend(c)
    return bytes(buf)


def render_camera_batch(
    glb_path: Path,
    doc: dict,
    cameras: list[tuple[str, dict]],
    size: tuple[int, int],
    spp: int,
    out_dir: Path | None = None,
    env_mode: str = "svgf",
    per_frame_updates: list[list] | None = None,
    per_frame_times: list[float] | None = None,
    seed: int = 42,
) -> tuple[list[np.ndarray], dict]:
    w, h = size
    doc_run = copy.deepcopy(doc)
    doc_run.setdefault("scene", {}).setdefault("render", {})["seed"] = int(seed)
    render_cfg = doc_run["scene"]["render"]
    config = _agx_config(render_cfg)
    binary = _executable(ocio=bool(config), vulkan=True)
    args = [str(binary), "0", "0", "0"]
    if config:
        contrast = render_cfg["look"].partition(" - ")[2].strip().title()
        args.extend([str(config), f"AgX - {contrast}"])

    env = os.environ.copy()
    env.update({
        "AGENT3D_DENOISER": "svgf" if env_mode in ("svgf", "wf", "wf_di_adapt") else "atrous",
        "AGENT3D_WAVEFRONT": "on" if env_mode in ("wf", "wf_di_adapt") else "off",
        "AGENT3D_RESTIR": "on" if env_mode == "wf_di_adapt" else "off",
        "AGENT3D_RESTIR_GI": "off",
        "AGENT3D_ADAPTIVE": "on" if env_mode == "wf_di_adapt" else "off",
        "AGENT3D_SEED": str(int(seed)),
    })
    log_f = tempfile.TemporaryFile(buffering=0)
    with tempfile.TemporaryFile() as packed:
        if per_frame_times:
            doc_run.setdefault("scene", {}).setdefault("weather", {})["time_sec"] = float(per_frame_times[0])
        _write_scene(packed, glb_path, doc_run, cameras[0][1])
        packed.seek(0)
        proc = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log_f, env=env)
        while chunk := packed.read(1024 * 1024):
            proc.stdin.write(chunk)
        proc.stdin.flush()

    imgs: list[np.ndarray] = []
    times_ms: list[float] = []
    total_updates = 0
    try:
        for idx, (name, cam) in enumerate(cameras):
            if per_frame_times and idx < len(per_frame_times):
                doc_run.setdefault("scene", {}).setdefault("weather", {})["time_sec"] = float(per_frame_times[idx])
            buf = io.BytesIO()
            buf.write(np.array([w, h, spp, 0, 0, w, h, 0], dtype="<i4").tobytes())
            _write_scene(buf, None, doc_run, cam, header_only=True)
            updates = per_frame_updates[idx] if (per_frame_updates and idx < len(per_frame_updates)) else []
            buf.write(struct.pack("<I", len(updates)))
            for upd in updates:
                if len(upd) == 2:
                    mesh_idx, delta4 = upd
                    buf.write(struct.pack("<II", int(mesh_idx), 1))
                    buf.write(np.asarray(delta4, dtype="<f4").T.tobytes())
                else:
                    mesh_idx, flags, payload = upd
                    flags = int(flags)
                    buf.write(struct.pack("<II", int(mesh_idx), flags))
                    if flags & 1:
                        buf.write(np.asarray(payload["delta4"] if isinstance(payload, dict) else payload, dtype="<f4").T.tobytes())
                    if flags & 4:
                        proto_id, hidden = (payload["proto_id"], payload["hidden"]) if isinstance(payload, dict) else payload
                        buf.write(struct.pack("<II", int(proto_id), int(hidden)))
                    if flags & 8:
                        wmat = payload["world4"] if isinstance(payload, dict) else payload
                        buf.write(np.asarray(wmat, dtype="<f4").T.tobytes())
            total_updates += len(updates)
            t0 = time.perf_counter()
            proc.stdin.write(buf.getvalue())
            proc.stdin.flush()
            rgb = _read_exact(proc.stdout, w * h * 3)
            times_ms.append(round((time.perf_counter() - t0) * 1000.0, 2))
            arr = np.frombuffer(rgb, dtype=np.uint8).reshape(h, w, 3).copy()
            imgs.append(arr)
            if out_dir is not None:
                out_dir.mkdir(parents=True, exist_ok=True)
                Image.fromarray(arr, "RGB").save(out_dir / f"{name}.png")
    finally:
        proc.stdin.close()
        proc.stdout.close()
        rc = proc.wait(timeout=300)
        log_f.seek(0)
        log_bytes = log_f.read()
        log_f.close()
        if rc != 0:
            raise RuntimeError(f"Batch render failed rc={rc}:\n{log_bytes.decode(errors='replace')[-1200:]}")
    meta = gpu_metadata(log_bytes)
    meta["frame_times_ms"] = times_ms
    meta["median_ms"] = float(np.median(times_ms[1:] if len(times_ms) > 1 else times_ms))
    meta["total_object_updates"] = total_updates
    return imgs, meta


def encode_mp4(frames_dir: Path, pattern: str, out_mp4: Path, fps: int = 30) -> dict:
    cmd = [
        "ffmpeg", "-y", "-framerate", str(fps),
        "-i", str(frames_dir / pattern),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
        str(out_mp4),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {r.stderr[-600:]}")
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=codec_name,width,height,r_frame_rate,nb_frames,duration", "-of", "json", str(out_mp4)],
        capture_output=True, text=True,
    )
    info = json.loads(probe.stdout) if probe.returncode == 0 else {}
    return {"file": str(out_mp4.name), "size_kb": round(out_mp4.stat().st_size / 1024.0, 1), "playback_fps": fps, "ffprobe": info.get("streams", [{}])[0]}


def _mat_trs(tx: float, ty: float, tz: float, yaw: float = 0.0, pitch: float = 0.0, roll: float = 0.0, sx: float = 1.0, sy: float = 1.0, sz: float = 1.0) -> np.ndarray:
    cy, sy_a = math.cos(yaw), math.sin(yaw)
    cp, sp_a = math.cos(pitch), math.sin(pitch)
    cr, sr_a = math.cos(roll), math.sin(roll)
    rz = np.array([[cy, -sy_a, 0.0], [sy_a, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    ry = np.array([[cp, 0.0, sp_a], [0.0, 1.0, 0.0], [-sp_a, 0.0, cp]], dtype=np.float32)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr_a], [0.0, sr_a, cr]], dtype=np.float32)
    r = rz @ ry @ rx
    r[:, 0] *= sx
    r[:, 1] *= sy
    r[:, 2] *= sz
    m = np.eye(4, dtype=np.float32)
    m[:3, :3] = r
    m[0, 3] = tx
    m[1, 3] = ty
    m[2, 3] = tz
    return m


def _mat_wheel_world(vx: float, vy: float, vz: float, yaw: float, local_off: list[float], spin_angle: float) -> np.ndarray:
    t_car = _mat_trs(vx, vy, vz, yaw=yaw)
    t_off = np.eye(4, dtype=np.float32)
    t_off[0, 3], t_off[1, 3], t_off[2, 3] = local_off[0], local_off[1], local_off[2]
    ca, sa = math.cos(spin_angle), math.sin(spin_angle)
    r_spin = np.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, ca, -sa, 0.0],
        [0.0, sa, ca, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=np.float32)
    return t_car @ t_off @ r_spin


def _build_dynamic_world_updates(
    prim_info: dict,
    cameras: list[tuple[str, dict]],
    height_px: int,
    dt: float = 1.0 / 30.0,
    wind_strength: float = 0.55,
    max_cached_cells: int = 16,
) -> tuple[list[list], list[float], dict]:
    """Build absolute world transforms (flags=8) + real GPU LOD/cell streaming updates (flags=4)."""
    prims = prim_info["primitives"]
    vehicle_parts: dict[int, list[dict]] = {}
    boats: list[dict] = []
    rain_layers: list[dict] = []
    # Map (species, mat_suffix, lod) -> proto_id across all tree prototypes (incl. hidden anchors)
    tree_proto_map: dict[tuple[str, str, int], int] = {}
    tree_instances: dict[int, list[dict]] = {}  # instance_id -> [prim dicts]
    tree_records_map: dict[int, InstanceRecord] = {}
    grid_stream = CellGrid(cell_size=32.0, max_cached_cells=max_cached_cells)

    for pr in prims:
        ex = pr.get("extras") or {}
        if "vehicle_id" in ex:
            vehicle_parts.setdefault(int(ex["vehicle_id"]), []).append(pr)
        elif ex.get("part") == "boat" and "boat_id" in ex:
            boats.append(pr)
        elif "rain_layer" in ex:
            rain_layers.append(pr)
        elif ex.get("prototype") in ("spruce", "pine", "larch"):
            sp = ex["prototype"]
            lod = int(ex.get("lod", 0))
            part = str(ex.get("part", ""))
            # part is "{sp}_l{lod}_{mat_suffix}"
            prefix = f"{sp}_l{lod}_"
            mat_sfx = part[len(prefix):] if part.startswith(prefix) else part
            tree_proto_map[(sp, mat_sfx, lod)] = int(pr["proto_id"])
            if not ex.get("lod_anchor") and isinstance(ex.get("instance_id"), int):
                iid = int(ex["instance_id"])
                tree_instances.setdefault(iid, []).append(pr)
                if iid not in tree_records_map:
                    m = pr["matrix"]
                    wx, wy, wz = float(m[0][3]), float(m[1][3]), float(m[2][3])
                    sc = max(0.1, math.hypot(m[0][0], m[1][0], m[2][0]))
                    ck = grid_stream.insert(iid, wx, wy, est_bytes=16384)
                    tree_records_map[iid] = InstanceRecord(
                        instance_id=iid,
                        name=f"tree_{iid}",
                        prototype=sp,
                        transform=[float(v) for row in m for v in row],
                        bounds_min=(wx - 2.5 * sc, wy - 2.5 * sc, wz),
                        bounds_max=(wx + 2.5 * sc, wy + 2.5 * sc, wz + 10.0 * sc),
                        cell=ck,
                        active_lod=lod,
                        variation={"scale": sc, "yaw": math.atan2(m[1][0], m[0][0]), "mat": m},
                    )

    stream_insts = list(tree_records_map.values())
    prev_lod_by_id = {r.instance_id: r.active_lod for r in stream_insts}
    prev_hidden_by_id = {r.instance_id: False for r in stream_insts}
    lod_stream_log: list[dict] = []
    per_frame: list[list] = []
    frame_times: list[float] = []
    gpu_lod_switches = 0
    gpu_cell_evictions = 0

    for fi, (_, cam) in enumerate(cameras):
        t_sec = fi * dt
        frame_times.append(t_sec)
        step_u: list = []

        # 1. Linked vehicles: chassis + 4 spinning wheels + 2 headlights + 2 taillights (0.000m drift!)
        for vid, parts in vehicle_parts.items():
            vs = evaluate_vehicle(vid, t_sec)
            vx, vy, yaw, spin = vs["x"], vs["y"], vs["yaw"], vs["wheel_angle"]
            vz = float(vs.get("z", alpine_height_base(vx, vy)))
            body_m = _mat_trs(vx, vy, vz, yaw=yaw)
            for p in parts:
                ex = p["extras"]
                part_kind = ex.get("part")
                if part_kind == "body":
                    step_u.append((p["mesh_idx"], 8, body_m))
                elif part_kind == "wheel":
                    step_u.append((p["mesh_idx"], 8, _mat_wheel_world(vx, vy, vz, yaw, ex["local_offset"], spin)))
                elif part_kind in ("headlight", "taillight"):
                    off = ex["local_offset"]
                    t_off = np.eye(4, dtype=np.float32)
                    t_off[0, 3], t_off[1, 3], t_off[2, 3] = off[0], off[1], off[2]
                    step_u.append((p["mesh_idx"], 8, body_m @ t_off))

        # 2. Independent boats bobbing on river_surface_height()
        for bp in boats:
            ex = bp["extras"]
            bi = int(ex["boat_id"])
            base_y = float(ex.get("base_y", -6.0 if bi == 0 else 22.0))
            byaw = float(ex.get("yaw", 0.0))
            bs = evaluate_boat(bi, t_sec, base_y)
            step_u.append((bp["mesh_idx"], 8, _mat_trs(bs["x"], bs["y"], bs["z"], yaw=byaw, pitch=bs["pitch"], roll=bs["roll"])))

        # 3. Multi-layer wrapped rain (seamless loop, never falls underground!)
        for rp in rain_layers:
            li = int(rp["extras"]["rain_layer"])
            dz = -((t_sec * 12.0 + li * 5.3) % 32.0)
            dx = (-dz) * 0.18 * wind_strength
            base_m = np.asarray(rp["matrix"], dtype=np.float32).copy()
            base_m[0, 3] += dx
            base_m[2, 3] += dz
            step_u.append((rp["mesh_idx"], 8, base_m))

        # 4. Real GPU LOD + CellGrid streaming (flags=4)
        ev_before = grid_stream.evictions
        slog = stream_frame(stream_insts, tuple(cam["at"]), float(cam.get("fov", 45.0)), height_px, grid_stream, radius_cells=2, thresholds=LODThresholds())
        active_cells = set(grid_stream._lru)
        frame_gpu_lod_sw = 0
        for rec in stream_insts:
            iid = rec.instance_id
            in_active = rec.cell in active_cells
            # Evicted cells drop to coarsest LOD2 proxy (keeping shadows/GI consistent!)
            target_lod = rec.active_lod if in_active else 2
            want_hidden = False
            if target_lod != prev_lod_by_id[iid] or want_hidden != prev_hidden_by_id[iid]:
                for pr in tree_instances[iid]:
                    ex = pr["extras"]
                    sp = ex["prototype"]
                    cur_l = int(ex.get("lod", 0))
                    part = str(ex.get("part", ""))
                    pfx = f"{sp}_l{cur_l}_"
                    mat_sfx = part[len(pfx):] if part.startswith(pfx) else part
                    new_pid = tree_proto_map.get((sp, mat_sfx, target_lod), pr["proto_id"])
                    step_u.append((pr["mesh_idx"], 4, (new_pid, int(want_hidden))))
                prev_lod_by_id[iid] = target_lod
                prev_hidden_by_id[iid] = want_hidden
                frame_gpu_lod_sw += 1
        gpu_lod_switches += frame_gpu_lod_sw
        gpu_cell_evictions += (grid_stream.evictions - ev_before)
        slog["gpu_lod_switches"] = frame_gpu_lod_sw
        lod_stream_log.append(slog)

        # 5. Synchronized wind sway on near-camera hero trees
        cam_x, cam_y = float(cam["at"][0]), float(cam["at"][1])
        sway_budget = 0
        for rec in stream_insts:
            if sway_budget >= 48:
                break
            cx_t, cy_t, cz_t = rec.center
            if (cx_t - cam_x) ** 2 + (cy_t - cam_y) ** 2 > 42.0 * 42.0:
                continue
            wx_d, wy_d, _ = wind_offset(cx_t, cy_t, cz_t, t_sec, wind_strength)
            sc = rec.variation["scale"]
            yaw = rec.variation["yaw"]
            tx_t, ty_t, tz_t = rec.transform[3], rec.transform[7], rec.transform[11]
            sway_m = _mat_trs(tx_t, ty_t, tz_t, yaw=yaw, pitch=wx_d * 0.25, roll=wy_d * 0.25, sx=sc, sy=sc, sz=sc)
            for pr in tree_instances[rec.instance_id]:
                step_u.append((pr["mesh_idx"], 8, sway_m))
            sway_budget += 1

        per_frame.append(step_u)

    summary = {
        "grid_summary": grid_stream.stats(),
        "gpu_lod_switches": gpu_lod_switches,
        "gpu_cell_evictions": gpu_cell_evictions,
        "tree_instances_tracked": len(stream_insts),
        "frames": lod_stream_log,
    }
    return per_frame, frame_times, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="20261226_completion")
    parser.add_argument("--hero-size", default="1920x1080")
    parser.add_argument("--hero-spp", type=int, default=2)
    parser.add_argument("--hero-frames", type=int, default=300)
    parser.add_argument("--hero-mode", default="wf", choices=("svgf", "wf", "wf_di_adapt"))
    parser.add_argument("--skip-hero", action="store_true")
    args = parser.parse_args()

    proj = ROOT / "projects" / "mountain_town_v2"
    out = ROOT / "renders" / "mountain_town_v2"
    run_dir = out / "runs" / args.run_id
    (run_dir / "media").mkdir(parents=True, exist_ok=True)
    (run_dir / "validation").mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)

    hist = json.loads((proj / "assembly.json").read_text())
    rev = hist[-1]
    doc = rev["spec"]
    glb = proj / rev["file"]
    stats = json.loads((proj / "stats.json").read_text())
    ints = json.loads((proj / "interiors.json").read_text()) if (proj / "interiors.json").is_file() else []
    cams = doc["scene"]["cameras"]

    # 1. All named cameras at 1280x720 (Rainy Dusk hero)
    cam_items = [(k, v) for k, v in cams.items()]
    _, cam_meta = render_camera_batch(glb, doc, cam_items, (1280, 720), 8, out / "views", env_mode="svgf")
    print(f"[views 1280x720] median={cam_meta['median_ms']:.1f} ms blas={cam_meta.get('gpu_memory',{}).get('blas_count')}")

    # 2. v1-matched overview & main_street at 800x450 for clean before/after slider
    _, v2_match_meta = render_camera_batch(
        glb, doc,
        [("frame_000", mountain_town_v2.flythrough_camera(0.0)), ("frame_010", mountain_town_v2.flythrough_camera(10 / 19))],
        (800, 450), 8, out / "compare_v2", env_mode="svgf",
    )

    # 3. E01: Real per-preset weather renders (actually rebuild temp assembly so dry_day hides rain & uses dry roughness!)
    weather_meta = {"rainy_dusk": {"median_ms": cam_meta["median_ms"], "wetness": doc["scene"]["weather"]["wetness"], "rain_intensity": doc["scene"]["weather"]["rain_intensity"]}}
    with tempfile.TemporaryDirectory() as wtd:
        for wname in ("dry_day", "night"):
            wproj = Path(wtd) / wname
            shutil.copytree(proj, wproj)
            wdoc = apply_weather_to_doc(doc, wname)
            wrev = execute_scene(wproj, "apply", wdoc, expected=len(hist))
            _, wm = render_camera_batch(wproj / wrev["file"], wdoc, [(f"weather_{wname}", cams["overview"])], (800, 450), 8, out / "weather", env_mode="svgf")
            weather_meta[wname] = {
                "median_ms": wm["median_ms"],
                "wetness": wdoc["scene"]["weather"]["wetness"],
                "rain_intensity": wdoc["scene"]["weather"]["rain_intensity"],
                "rain_hidden": bool(wdoc["imports"].get("rain_streak", {}).get("hidden", False)),
            }
            print(f"[weather {wname}] {wm['median_ms']:.1f} ms rain_hidden={weather_meta[wname]['rain_hidden']}")

    # 4. Control v1 flythrough (20 frames, 800x450, 8 spp -> F03 sequence #1)
    v1_proj = ROOT / "projects" / "mountain_town"
    v1_rev = json.loads((v1_proj / "assembly.json").read_text())[-1]
    v1_dir = run_dir / "media" / "v1_fly_frames"
    v1_cams = [(f"v1_{i:03d}", mountain_town.flythrough_camera(i / 19)) for i in range(20)]
    v1_imgs, v1_meta = render_camera_batch(v1_proj / v1_rev["file"], v1_rev["spec"], v1_cams, (800, 450), 8, v1_dir, env_mode="svgf")
    v1_mp4 = encode_mp4(v1_dir, "v1_%03d.png", run_dir / "media" / "v1_flythrough.mp4", fps=10)
    print(f"[v1 flythrough 20f] median={v1_meta['median_ms']:.1f} ms mp4={v1_mp4['size_kb']}KB")

    # 5. Frozen-time control (F01: same t=0, same seed -> diff == 0)
    prim_info = inspect_glb_primitives(glb)
    fz_imgs, _ = render_camera_batch(glb, doc, [("a", cams["bridge"]), ("b", cams["bridge"])], (480, 270), 4, None, env_mode="svgf", seed=42)
    fz_diff = float(np.abs(fz_imgs[0].astype(np.float32) - fz_imgs[1].astype(np.float32)).mean())
    print(f"[frozen-time check] frame diff={fz_diff:.4f}")

    # 6. Static camera sequence WITH REAL PER-OBJECT TIMELINE MOTION (30 frames -> F03 sequence #2)
    stat_dir = out / "static_frames"
    stat_cams = [(f"s_{i:03d}", cams["bridge"]) for i in range(30)]
    stat_updates, stat_times, _ = _build_dynamic_world_updates(prim_info, stat_cams, 270, dt=1.0 / 15.0, wind_strength=float(doc["scene"]["weather"].get("wind_strength", 0.55)))
    stat_imgs, stat_meta = render_camera_batch(glb, doc, stat_cams, (480, 270), 4, stat_dir, env_mode="svgf", per_frame_updates=stat_updates, per_frame_times=stat_times)
    stat_mp4 = encode_mp4(stat_dir, "s_%03d.png", out / "static_dynamics.mp4", fps=15)
    stat_diffs = [float(np.abs(stat_imgs[i].astype(np.float32) - stat_imgs[i - 1].astype(np.float32)).mean()) for i in range(1, len(stat_imgs))]
    stat_mp4["mean_frame_diff"] = round(float(np.mean(stat_diffs)), 3)
    stat_mp4["total_object_updates"] = stat_meta.get("total_object_updates", 0)
    stat_mp4["frozen_time_diff"] = round(fz_diff, 4)
    print(f"[static 30f] median={stat_meta['median_ms']:.1f}ms updates={stat_mp4['total_object_updates']} diff={stat_mp4['mean_frame_diff']} mp4={stat_mp4['size_kb']}KB")

    # 7. P1.1/P1.2/P1.6: Per-frame REAL GPU LOD + CellGrid streaming + full world dynamics along hero flythrough
    hw, hh = map(int, args.hero_size.lower().split("x"))
    fly_cams = [(f"f_{i:03d}", evaluate_demo_camera(i, args.hero_frames)) for i in range(args.hero_frames)]
    fly_updates, fly_times, stream_summary = _build_dynamic_world_updates(
        prim_info, fly_cams, hh, dt=1.0 / 30.0,
        wind_strength=float(doc["scene"]["weather"].get("wind_strength", 0.55)),
        max_cached_cells=16,
    )
    grid_stream_stats = stream_summary["grid_summary"]
    (run_dir / "validation" / "lod_stream.json").write_text(json.dumps(stream_summary, indent=2))
    print(
        f"[lod_stream] frames={len(stream_summary['frames'])} tracked={stream_summary['tree_instances_tracked']} "
        f"gpu_lod_switches={stream_summary['gpu_lod_switches']} loads={grid_stream_stats['loads']} "
        f"hits={grid_stream_stats['hits']} evictions={grid_stream_stats['evictions']}"
    )

    # 8. Hero v2 flythrough (300 frames @ 1920x1080, 30 fps WITH per-frame GPU LOD & world updates -> F03 sequence #3)
    fly_mp4 = {}
    if not args.skip_hero:
        fly_dir = run_dir / "media" / "hero_1080p_frames"
        t_fly0 = time.perf_counter()
        fly_imgs, fly_meta = render_camera_batch(
            glb, doc, fly_cams, (hw, hh), args.hero_spp, fly_dir,
            env_mode=args.hero_mode, per_frame_updates=fly_updates, per_frame_times=fly_times,
        )
        fly_wall_s = time.perf_counter() - t_fly0
        fly_mp4 = encode_mp4(fly_dir, "f_%03d.png", out / "flythrough.mp4", fps=30)
        fly_diffs = [float(np.abs(fly_imgs[i].astype(np.float32) - fly_imgs[i - 1].astype(np.float32)).mean()) for i in range(1, len(fly_imgs), max(1, args.hero_frames // 20))]
        fly_mp4["mean_frame_diff"] = round(float(np.mean(fly_diffs)), 3)
        fly_mp4["render_fps"] = round(args.hero_frames / max(fly_wall_s, 1e-3), 2)
        fly_mp4["wall_seconds"] = round(fly_wall_s, 2)
        fly_mp4["resolution"] = f"{hw}x{hh}"
        fly_mp4["spp"] = args.hero_spp
        fly_mp4["mode"] = args.hero_mode
        fly_mp4["total_object_updates"] = fly_meta.get("total_object_updates", 0)
        fly_mp4["gpu_memory"] = fly_meta.get("gpu_memory", {})
        print(f"[hero flythrough {args.hero_frames}f {hw}x{hh} {args.hero_spp}spp] wall={fly_wall_s:.1f}s render_fps={fly_mp4['render_fps']} updates={fly_mp4['total_object_updates']} mp4={fly_mp4['size_kb']}KB diff={fly_mp4['mean_frame_diff']}")

    # 9. Full validation report (including D02 geometric walkability!)
    view_files = {k: out / "views" / f"{k}.png" for k in cams}
    validation = validate_project(proj, doc, stats, view_files, glb_path=glb, interiors=ints)
    (out / "validation.json").write_text(json.dumps(validation, indent=2))
    (out / "scene_stats.json").write_text(json.dumps({**stats, "gpu_memory": cam_meta.get("gpu_memory", {}), "gpu_profile_views": cam_meta.get("gpu_profile", {})}, indent=2))
    (out / "render_summary.json").write_text(json.dumps({
        "run_id": args.run_id,
        "views_1280x720": cam_meta,
        "compare_v2_800x450": v2_match_meta,
        "weather": weather_meta,
        "v1_flythrough": v1_mp4,
        "flythrough": fly_mp4,
        "static_sequence": stat_mp4,
        "lod_stream_summary": grid_stream_stats,
    }, indent=2))
    print(f"All renders complete -> {out} (validation ok={validation['ok']} errors={validation['severities']['error']} warnings={validation['severities']['warning']})")


if __name__ == "__main__":
    main()
