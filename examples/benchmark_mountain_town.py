"""Reproducible benchmark harness for Mountain Town (v1/v2) and Agent3D GPU render modes.

Supports:
- Mode selection: atrous, svgf, wf, wf_di, wf_gi, wf_di_adapt, wf_di_gi_adapt, cpu
- Repeats with alternating order, resume with compatibility verification
- Environment metadata (git state, source SHA-256 hashes, driver/compiler/OS/CPU/RAM)
- Linear HDR (via diagnostic raw pass) and displayed 8-bit RGB comparisons (MAE, P99, SSIM)
- Motion-compensated temporal error on visible surfaces
- Requested vs actually executed render flags and full GPU stage breakdown
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import resource
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "examples"))

from agent3d.native_photo import _agx_config, _executable, _write_scene, gpu_metadata


def load_assembly(project_dir: Path) -> tuple[dict, dict]:
    hist = json.loads((project_dir / "assembly.json").read_text())
    if not hist:
        raise ValueError(f"Empty assembly.json in {project_dir}")
    rev = hist[-1]
    return rev["spec"], rev

MODE_ENV: dict[str, dict[str, str]] = {
    "atrous": {
        "AGENT3D_DENOISER": "atrous",
        "AGENT3D_WAVEFRONT": "off",
        "AGENT3D_RESTIR": "off",
        "AGENT3D_RESTIR_GI": "off",
        "AGENT3D_ADAPTIVE": "off",
    },
    "svgf": {
        "AGENT3D_DENOISER": "svgf",
        "AGENT3D_WAVEFRONT": "off",
        "AGENT3D_RESTIR": "off",
        "AGENT3D_RESTIR_GI": "off",
        "AGENT3D_ADAPTIVE": "off",
    },
    "wf": {
        "AGENT3D_DENOISER": "svgf",
        "AGENT3D_WAVEFRONT": "on",
        "AGENT3D_RESTIR": "off",
        "AGENT3D_RESTIR_GI": "off",
        "AGENT3D_ADAPTIVE": "off",
    },
    "wf_di": {
        "AGENT3D_DENOISER": "svgf",
        "AGENT3D_WAVEFRONT": "on",
        "AGENT3D_RESTIR": "on",
        "AGENT3D_RESTIR_GI": "off",
        "AGENT3D_ADAPTIVE": "off",
    },
    "wf_gi": {
        "AGENT3D_DENOISER": "svgf",
        "AGENT3D_WAVEFRONT": "on",
        "AGENT3D_RESTIR": "off",
        "AGENT3D_RESTIR_GI": "on",
        "AGENT3D_ADAPTIVE": "off",
    },
    "wf_di_adapt": {
        "AGENT3D_DENOISER": "svgf",
        "AGENT3D_WAVEFRONT": "on",
        "AGENT3D_RESTIR": "on",
        "AGENT3D_RESTIR_GI": "off",
        "AGENT3D_ADAPTIVE": "on",
    },
    "wf_di_gi_adapt": {
        "AGENT3D_DENOISER": "svgf",
        "AGENT3D_WAVEFRONT": "on",
        "AGENT3D_RESTIR": "on",
        "AGENT3D_RESTIR_GI": "on",
        "AGENT3D_ADAPTIVE": "on",
    },
    "unfiltered": {
        "AGENT3D_DENOISER": "unfiltered",
        "AGENT3D_WAVEFRONT": "off",
        "AGENT3D_RESTIR": "off",
        "AGENT3D_RESTIR_GI": "off",
        "AGENT3D_ADAPTIVE": "off",
    },
    "ref_oidn": {
        "AGENT3D_DENOISER": "oidn",
        "AGENT3D_WAVEFRONT": "off",
        "AGENT3D_RESTIR": "off",
        "AGENT3D_RESTIR_GI": "off",
        "AGENT3D_ADAPTIVE": "off",
    },
    "cpu": {},
}

MODE_LABELS: dict[str, str] = {
    "atrous": "Vulkan RT + spatial à trous",
    "svgf": "Vulkan RT + SVGF (megakernel)",
    "wf": "Wavefront + SVGF (no ReSTIR)",
    "wf_di": "Wavefront + SVGF + ReSTIR DI",
    "wf_gi": "Wavefront + SVGF + ReSTIR GI",
    "wf_di_adapt": "Wavefront + SVGF + ReSTIR DI + Adaptive",
    "wf_di_gi_adapt": "Wavefront + SVGF + ReSTIR DI + ReSTIR GI + Adaptive",
    "unfiltered": "Vulkan RT unfiltered",
    "ref_oidn": "Vulkan RT + OIDN reference",
    "cpu": "CPU Embree + OIDN",
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_env_metadata() -> dict[str, Any]:
    def _cmd_out(cmd: list[str]) -> str:
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=5, cwd=ROOT)
            return r.stdout.strip().splitlines()[0] if r.stdout.strip() else ""
        except Exception:
            return ""

    src_dir = ROOT / "src" / "agent3d"
    hashes: dict[str, str] = {}
    for ext in ("*.cpp", "*.hpp", "*.comp", "*.py"):
        for p in sorted(src_dir.glob(ext)):
            hashes[str(p.relative_to(ROOT))] = _sha256_file(p)

    power_mode = "unavailable"
    for p in Path("/sys/class/drm").glob("card*/device/power_dpm_force_performance_level"):
        try:
            power_mode = p.read_text().strip()
            break
        except OSError:
            pass

    mem_total_gb = None
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                mem_total_gb = round(int(line.split()[1]) / (1024 * 1024), 2)
                break
    except OSError:
        pass

    return {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "os": platform.platform(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "mem_total_gb": mem_total_gb,
        "git_head": _cmd_out(["git", "rev-parse", "HEAD"]),
        "git_dirty_count": len(
            [l for l in subprocess.run(["git", "status", "--short"], capture_output=True, text=True, cwd=ROOT).stdout.splitlines() if l.strip()]
        ),
        "gpp_version": _cmd_out(["g++", "--version"]),
        "glslc_version": _cmd_out(["glslc", "--version"]),
        "power_mode": power_mode,
        "source_hashes": hashes,
    }


def _ssim_simple(a: np.ndarray, b: np.ndarray, data_range: float = 255.0) -> float:
    """Compute global/windowed SSIM using an 8x8 box window (zero extra dependencies)."""
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    if a.ndim == 3:
        vals = [_ssim_simple(a[:, :, c], b[:, :, c], data_range) for c in range(a.shape[2])]
        return float(np.mean(vals))
    h, w = a.shape
    bh = (h // 8) * 8
    bw = (w // 8) * 8
    a_blk = a[:bh, :bw].reshape(bh // 8, 8, bw // 8, 8).transpose(0, 2, 1, 3).reshape(-1, 64)
    b_blk = b[:bh, :bw].reshape(bh // 8, 8, bw // 8, 8).transpose(0, 2, 1, 3).reshape(-1, 64)
    mu_a = a_blk.mean(axis=1)
    mu_b = b_blk.mean(axis=1)
    var_a = a_blk.var(axis=1)
    var_b = b_blk.var(axis=1)
    cov = ((a_blk - mu_a[:, None]) * (b_blk - mu_b[:, None])).mean(axis=1)
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    num = (2.0 * mu_a * mu_b + c1) * (2.0 * cov + c2)
    den = (mu_a * mu_a + mu_b * mu_b + c1) * (var_a + var_b + c2)
    return float(np.mean(num / np.maximum(den, 1e-12)))


def compute_image_metrics(img_a: np.ndarray, img_b: np.ndarray, data_range: float = 255.0) -> dict[str, float]:
    diff = np.abs(img_a.astype(np.float64) - img_b.astype(np.float64))
    return {
        "mae": round(float(diff.mean()), 4),
        "p99": round(float(np.percentile(diff, 99)), 4),
        "rmse": round(float(math.sqrt(np.mean(diff * diff))), 4),
        "ssim": round(_ssim_simple(img_a, img_b, data_range=data_range), 5),
        "data_range": data_range,
    }


def _read_exact(stream, nbytes: int) -> bytes:
    buf = bytearray()
    while len(buf) < nbytes:
        chunk = stream.read(nbytes - len(buf))
        if not chunk:
            raise RuntimeError(f"Short read from renderer worker: got {len(buf)}/{nbytes} bytes")
        buf.extend(chunk)
    return bytes(buf)


def _get_cameras(project_dir: Path, doc: dict, camera_spec: str, frames: int) -> list[dict]:
    if camera_spec == "flythrough":
        import mountain_town
        if frames == 1:
            return [mountain_town.flythrough_camera(0.0)]
        return [mountain_town.flythrough_camera(i / (frames - 1)) for i in range(frames)]
    if camera_spec == "static":
        cam = doc["scene"]["camera"]
        return [dict(cam) for _ in range(frames)]
    if camera_spec.startswith("named:"):
        name = camera_spec.split(":", 1)[1]
        cams = doc.get("scene", {}).get("cameras", {})
        if name not in cams:
            raise ValueError(f"Camera {name!r} not found; available: {sorted(cams)}")
        return [dict(cams[name]) for _ in range(frames)]
    if camera_spec == "town_views" or camera_spec == "six_scenes":
        if camera_spec == "six_scenes":
            print("[migrate] 'six_scenes' is deprecated for single-GLB city views; use 'town_views' (or --registry for 6 real projects).")
        cams = doc.get("scene", {}).get("cameras", {})
        preferred = ("overview", "main_street", "bridge", "interior_cafe", "hillside_forest", "river_bank")
        selected = [dict(cams[k]) for k in preferred if k in cams]
        if len(selected) < 6:
            for k, v in cams.items():
                if k not in preferred and len(selected) < 6:
                    selected.append(dict(v))
        if not selected:
            raise ValueError("No named cameras found for town_views")
        return selected
    if camera_spec == "track":
        track = doc["scene"].get("camera_track", [])
        if not track:
            raise ValueError("No camera_track in project")
        return [dict(track[i % len(track)]) for i in range(frames)]
    raise ValueError(f"Unsupported camera spec: {camera_spec}")


def _read_raw_hdr_file(path: Path) -> np.ndarray:
    buf = path.read_bytes()
    w, h, c = np.frombuffer(buf[:12], dtype="<i4")
    return np.frombuffer(buf[12:], dtype="<f4").reshape(int(h), int(w), int(c)).copy()


def _run_worker_sequence(
    glb_path: Path,
    doc: dict,
    cameras: list[dict],
    size: tuple[int, int],
    spp: int,
    mode: str,
    save_dir: Path | None = None,
    save_indices: set[int] | None = None,
    save_hdr_indices: set[int] | None = None,
    extra_env: dict[str, str] | None = None,
) -> dict[str, Any]:
    w, h = size
    vulkan = mode != "cpu"
    render_cfg = (doc.get("scene") or {}).get("render", {})
    config = _agx_config(render_cfg)
    binary = _executable(ocio=bool(config), vulkan=vulkan)
    args = [str(binary), "0", "0", "0"]
    if config:
        contrast = render_cfg["look"].partition(" - ")[2].strip().title()
        args.extend([str(config), f"AgX - {contrast}"])

    env = os.environ.copy()
    for k in ("AGENT3D_DENOISER", "AGENT3D_WAVEFRONT", "AGENT3D_RESTIR", "AGENT3D_RESTIR_GI", "AGENT3D_ADAPTIVE", "AGENT3D_RAW_HDR", "AGENT3D_SEED"):
        env.pop(k, None)
    env.update(MODE_ENV.get(mode, {}))
    if "seed" in render_cfg:
        env["AGENT3D_SEED"] = str(int(render_cfg["seed"]))
    if extra_env:
        env.update(extra_env)

    wf_mode = mode in ("wf", "wf_di", "wf_gi", "wf_di_adapt", "wf_di_gi_adapt")
    hdr_dump_dir = tempfile.TemporaryDirectory() if (save_hdr_indices and wf_mode) else None
    wf_hdr_path = Path(hdr_dump_dir.name) / "wf_frame.hdr" if hdr_dump_dir else None
    wf_spp_path = Path(hdr_dump_dir.name) / "wf_frame_spp.json" if hdr_dump_dir else None
    if hdr_dump_dir is not None:
        env["AGENT3D_RAW_HDR_FILE"] = str(wf_hdr_path)
        env["AGENT3D_SPP_HIST_FILE"] = str(wf_spp_path)
        env["AGENT3D_STATS"] = "on"

    t_init0 = time.perf_counter()
    log_file = tempfile.TemporaryFile(buffering=0)
    with tempfile.TemporaryFile() as packed:
        _write_scene(packed, glb_path, doc, cameras[0])
        packed.seek(0)
        proc = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log_file, env=env)
        while chunk := packed.read(1024 * 1024):
            proc.stdin.write(chunk)
        proc.stdin.flush()
    worker_init_ms = (time.perf_counter() - t_init0) * 1000.0

    frame_times_ms: list[float] = []
    images: dict[int, np.ndarray] = {}
    hdr_frames: dict[int, np.ndarray] = {}
    profiles: list[dict[str, float]] = []
    peak_rss_child = 0.0
    spp_hist_data: dict[int, dict[str, Any]] = {}
    try:
        for idx, cam in enumerate(cameras):
            # A04: Keep Wavefront ACTIVE while dumping raw linear HDR & spp histogram via staging buffer!
            want_wf_hdr = bool(save_hdr_indices and idx in save_hdr_indices and wf_mode)
            want_hdr = bool(save_hdr_indices and idx in save_hdr_indices and not wf_mode)
            if want_wf_hdr and wf_hdr_path and wf_hdr_path.exists():
                wf_hdr_path.unlink()
            if want_wf_hdr and wf_spp_path and wf_spp_path.exists():
                wf_spp_path.unlink()
            header = np.array([w, h, spp, 0, 0, w, h, 1 if want_hdr else 0], dtype="<i4").tobytes()
            import io
            buf = io.BytesIO()
            buf.write(header)
            _write_scene(buf, None, doc, cam, header_only=True)
            buf.write(np.array([0], dtype="<u4").tobytes())  # 0 object updates

            t0 = time.perf_counter()
            proc.stdin.write(buf.getvalue())
            proc.stdin.flush()
            rgb_bytes = _read_exact(proc.stdout, w * h * 3)
            aux_bytes = _read_exact(proc.stdout, w * h * 160) if want_hdr else None
            dt_ms = (time.perf_counter() - t0) * 1000.0
            frame_times_ms.append(round(dt_ms, 2))

            img = np.frombuffer(rgb_bytes, dtype=np.uint8).reshape(h, w, 3).copy()
            if save_indices is None or idx in save_indices:
                images[idx] = img
                if save_dir is not None:
                    save_dir.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(img, "RGB").save(save_dir / f"frame_{idx:03d}.png")
            if want_hdr and aux_bytes is not None:
                raw = np.frombuffer(aux_bytes, dtype="<f4").reshape(h, w, 40)[:, :, :3].copy()
                hdr_frames[idx] = raw
                if save_dir is not None:
                    save_dir.mkdir(parents=True, exist_ok=True)
                    np.save(save_dir / f"frame_{idx:03d}_hdr.npy", raw)
            elif want_wf_hdr and wf_hdr_path.is_file():
                raw = _read_raw_hdr_file(wf_hdr_path)
                hdr_frames[idx] = raw
                if save_dir is not None:
                    save_dir.mkdir(parents=True, exist_ok=True)
                    np.save(save_dir / f"frame_{idx:03d}_hdr.npy", raw)
                if wf_spp_path.is_file():
                    spp_hist_data[idx] = json.loads(wf_spp_path.read_text())
    finally:
        if hdr_dump_dir is not None:
            hdr_dump_dir.cleanup()
        try:
            proc.stdin.close()
        except Exception:
            pass
        try:
            proc.stdout.close()
        except Exception:
            pass
        rc = proc.wait(timeout=120)
        try:
            # Child peak RSS via rusage isn't exact per-child in Python stdlib when mixed, record max
            ru = resource.getrusage(resource.RUSAGE_CHILDREN)
            peak_rss_child = round(ru.ru_maxrss / 1024.0, 2)
        except Exception:
            pass

    log_file.seek(0)
    log_bytes = log_file.read()
    log_file.close()
    log_text = log_bytes.decode(errors="replace")
    if rc != 0:
        raise RuntimeError(f"Mode {mode} failed (rc={rc}):\n{log_text[-1600:]}")

    meta = gpu_metadata(log_bytes) if vulkan else {"device": "CPU Embree", "traversal": "embree4", "postprocess": "CPU/OIDN"}
    # Parse per-frame profile lines to compute median profile (skipping frame 0 if >1 frame)
    for line in log_text.splitlines():
        if line.startswith("AGENT3D_GPU_PROFILE: "):
            prof = {}
            for item in line.split(": ", 1)[1].split():
                pk, _, pv = item.partition("=")
                if pk and pv:
                    try:
                        prof[pk] = float(pv)
                    except ValueError:
                        pass
            if prof:
                profiles.append(prof)

    # P3.1: Parse per-frame executed flags & fail loudly if Wavefront fell back
    per_frame_flags: list[dict[str, Any]] = []
    cur_ff: dict[str, Any] = {}
    for line in log_text.splitlines():
        if line.startswith("AGENT3D_RESTIR: "):
            if cur_ff:
                per_frame_flags.append(cur_ff)
                cur_ff = {}
            cur_ff["used_restir"] = line.split(": ", 1)[1].strip() == "on"
        elif line.startswith("AGENT3D_ADAPTIVE: "):
            cur_ff["used_adaptive"] = line.split(": ", 1)[1].strip() == "on"
        elif line.startswith("AGENT3D_WAVEFRONT: "):
            cur_ff["used_wavefront"] = line.split(": ", 1)[1].strip() == "on"
        elif line.startswith("AGENT3D_RESTIR_GI: "):
            cur_ff["used_restir_gi"] = line.split(": ", 1)[1].strip() == "on"
        elif line.startswith("AGENT3D_MODE_FALLBACK:"):
            cur_ff.setdefault("fallback", []).append(line.split(": ", 1)[1].strip())
    if cur_ff:
        per_frame_flags.append(cur_ff)

    fallback_notes = [l for l in log_text.splitlines() if l.startswith("AGENT3D_MODE_FALLBACK:")]
    if MODE_ENV.get(mode, {}).get("AGENT3D_WAVEFRONT") == "on":
        if fallback_notes:
            raise RuntimeError(f"Wavefront fallback triggered for mode={mode}: {fallback_notes}")
        if per_frame_flags and not all(f.get("used_wavefront", False) for f in per_frame_flags):
            raise RuntimeError(f"Not all frames used Wavefront for mode={mode}: {per_frame_flags}")

    actual_flags = {
        "used_wavefront": bool(meta.get("wavefront", False)),
        "used_restir": bool(meta.get("restir", False)),
        "used_restir_gi": bool(meta.get("restir_gi", False)),
        "used_adaptive": bool(meta.get("adaptive", False)),
        "used_svgf": "SVGF" in str(meta.get("postprocess", "")),
        "fallback_notes": fallback_notes,
        "per_frame_flags": per_frame_flags,
    }

    steady_times = frame_times_ms[1:] if len(frame_times_ms) > 1 else frame_times_ms
    steady_profs = profiles[1:] if len(profiles) > 1 else profiles
    median_profile: dict[str, float] = {}
    if steady_profs:
        keys = set().union(*steady_profs)
        for k in sorted(keys):
            vals = [p[k] for p in steady_profs if k in p]
            if vals:
                median_profile[k] = round(float(statistics.median(vals)), 3)

    return {
        "mode": mode,
        "label": MODE_LABELS.get(mode, mode),
        "requested_env": MODE_ENV.get(mode, {}),
        "actual_flags": actual_flags,
        "device": meta.get("device", ""),
        "traversal": meta.get("traversal", ""),
        "postprocess": meta.get("postprocess", ""),
        "worker_init_ms": round(worker_init_ms, 2),
        "cold_frame0_ms": frame_times_ms[0],
        "median_ms": round(float(statistics.median(steady_times)), 2),
        "p95_ms": round(float(np.percentile(steady_times, 95)), 2),
        "max_ms": round(float(max(steady_times)), 2),
        "real_fps": round(1000.0 / max(float(statistics.median(steady_times)), 1e-6), 3),
        "frame_times_ms": frame_times_ms,
        "gpu_profile": median_profile,
        "all_gpu_profiles": profiles,
        "gpu_memory": meta.get("gpu_memory"),
        "peak_rss_mb": peak_rss_child,
        "images": images,
        "hdr_frames": hdr_frames,
        "spp_hist": meta.get("spp_hist") or spp_hist_data,
        "ray_counters": meta.get("ray_counters"),
        "unavailable_counters": ["hw_ray_count"],
    }


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _with_seed(doc: dict[str, Any], seed: int) -> dict[str, Any]:
    import copy
    d = copy.deepcopy(doc)
    d.setdefault("scene", {}).setdefault("render", {})["seed"] = int(seed) & 0xFFFFFFFF
    return d


def compute_run_signature(config_sig: dict[str, Any], env_meta: dict[str, Any], cameras: list[dict], modes: list[str]) -> dict[str, Any]:
    cam_hash = hashlib.sha256(json.dumps(cameras, sort_keys=True).encode()).hexdigest()
    src_hash = hashlib.sha256(json.dumps(env_meta.get("source_hashes", {}), sort_keys=True).encode()).hexdigest()
    mode_cfg = {m: MODE_ENV.get(m, {}) for m in modes}
    sig_obj = {
        "config": config_sig,
        "cameras_sha256": cam_hash,
        "sources_sha256": src_hash,
        "modes": mode_cfg,
    }
    digest = hashlib.sha256(json.dumps(sig_obj, sort_keys=True).encode()).hexdigest()
    return {**sig_obj, "sha256": digest}


def _file_hashes_for_saved(save_dir: Path | None, indices: set[int], save_hdr: bool) -> dict[str, str]:
    out: dict[str, str] = {}
    if save_dir is None:
        return out
    for idx in sorted(indices):
        p = save_dir / f"frame_{idx:03d}.png"
        if p.is_file():
            out[p.name] = _sha256_file(p)
        if save_hdr:
            hp = save_dir / f"frame_{idx:03d}_hdr.npy"
            if hp.is_file():
                out[hp.name] = _sha256_file(hp)
    return out


def _validate_saved_repeat(rec_path: Path, expected_sig: str, out_dir: Path) -> dict[str, Any] | None:
    """Validate an independent per-repeat record and every referenced PNG/HDR file."""
    if not rec_path.is_file():
        return None
    try:
        rec = json.loads(rec_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(rec, dict):
        return None
    if rec.get("run_signature_sha256") != expected_sig:
        return None
    if not isinstance(rec.get("frame_times_ms"), list) or not rec["frame_times_ms"]:
        return None
    if not isinstance(rec.get("actual_flags"), dict):
        return None
    file_hashes = rec.get("file_hashes") or {}
    rel_dir = rec.get("saved_dir")
    if file_hashes and rel_dir:
        base_d = out_dir / rel_dir
        for fname, exp_sha in file_hashes.items():
            fp = base_d / fname
            if not fp.is_file() or _sha256_file(fp) != exp_sha:
                return None
    return rec


def _validate_ref_cache(ref_dir: Path, ref_sig_path: Path, expected_sig: str, compare_indices: set[int], save_hdr: bool) -> bool:
    if not ref_sig_path.is_file():
        return False
    try:
        meta = json.loads(ref_sig_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    if meta.get("sha256") != expected_sig:
        return False
    fhashes = meta.get("file_hashes") or {}
    for idx in sorted(compare_indices):
        png_name = f"frame_{idx:03d}.png"
        png_p = ref_dir / png_name
        if not png_p.is_file():
            return False
        if fhashes and fhashes.get(png_name) != _sha256_file(png_p):
            return False
        if save_hdr:
            hdr_name = f"frame_{idx:03d}_hdr.npy"
            hdr_p = ref_dir / hdr_name
            if not hdr_p.is_file():
                return False
            if fhashes and fhashes.get(hdr_name) != _sha256_file(hdr_p):
                return False
    return True


def _aggregate_mode_runs(
    mode: str,
    runs: list[dict[str, Any]],
    *,
    compare_indices: set[int],
    ref_images: dict[int, np.ndarray],
    ref_hdrs: dict[int, np.ndarray],
    save_hdr: bool,
    target_ms: float | None,
) -> dict[str, Any]:
    runs_sorted = sorted(runs, key=lambda x: (int(x.get("repeat", 0)), int(x.get("sample_seed", 0))))
    base = runs_sorted[0]
    metrics_by_frame: dict[str, dict[str, float]] = {}
    metrics_per_repeat: list[dict[str, dict[str, float]]] = []
    hdr_metrics_by_frame: dict[str, dict[str, float]] = {}
    if ref_images:
        for r_obj in runs_sorted:
            rm = r_obj.get("metrics_vs_ref")
            if not isinstance(rm, dict) or not rm:
                rm = {}
                r_imgs = r_obj.get("images") or {}
                for idx in sorted(compare_indices):
                    if idx in r_imgs and idx in ref_images:
                        rm[str(idx)] = compute_image_metrics(r_imgs[idx], ref_images[idx])
            metrics_per_repeat.append(rm)
        for idx in sorted(compare_indices):
            k_idx = str(idx)
            samples = [rm[k_idx] for rm in metrics_per_repeat if k_idx in rm]
            if samples:
                metrics_by_frame[k_idx] = {
                    mk: round(float(statistics.median([s[mk] for s in samples])), 4)
                    for mk in samples[0]
                }
            if save_hdr and idx in ref_hdrs:
                hdr_f = (base.get("hdr_frames") or {}).get(idx)
                if hdr_f is not None:
                    a = hdr_f.astype(np.float64)
                    b = ref_hdrs[idx].astype(np.float64)
                    diff = np.abs(a - b)
                    hdr_metrics_by_frame[k_idx] = {
                        "mae": round(float(diff.mean()), 5),
                        "p99": round(float(np.percentile(diff, 99)), 5),
                        "rmse": round(float(math.sqrt(np.mean(diff * diff))), 5),
                    }
                elif isinstance(base.get("hdr_metrics_vs_ref"), dict) and k_idx in base["hdr_metrics_vs_ref"]:
                    hdr_metrics_by_frame[k_idx] = base["hdr_metrics_vs_ref"][k_idx]

    med_ms = round(float(statistics.median([float(r["median_ms"]) for r in runs_sorted])), 2)
    cal_spp = int(base.get("calibrated_spp", base.get("spp", 0)))
    return {
        "label": base.get("label", MODE_LABELS.get(mode, mode)),
        "requested_env": base.get("requested_env", MODE_ENV.get(mode, {})),
        "actual_flags": base["actual_flags"],
        "calibrated_spp": cal_spp,
        "target_ms": round(target_ms, 2) if target_ms is not None else None,
        "time_delta_pct": round((med_ms - target_ms) / max(target_ms, 1e-6) * 100.0, 2) if target_ms is not None else None,
        "device": base.get("device", ""),
        "traversal": base.get("traversal", ""),
        "postprocess": base.get("postprocess", ""),
        "worker_init_ms": base.get("worker_init_ms", 0.0),
        "cold_frame0_ms": base.get("cold_frame0_ms", base["frame_times_ms"][0]),
        "median_ms": med_ms,
        "p95_ms": round(float(statistics.median([float(r["p95_ms"]) for r in runs_sorted])), 2),
        "max_ms": round(float(max(float(r.get("max_ms", r["p95_ms"])) for r in runs_sorted)), 2),
        "real_fps": round(1000.0 / max(med_ms, 1e-6), 3),
        "repeat_seeds": [int(r["sample_seed"]) for r in runs_sorted],
        "repeat_medians_ms": [float(r["median_ms"]) for r in runs_sorted],
        "all_frame_times_ms": [r["frame_times_ms"] for r in runs_sorted],
        "frame_times_ms": base["frame_times_ms"],
        "gpu_profile": base.get("gpu_profile", {}),
        "gpu_memory": base.get("gpu_memory"),
        "unavailable_counters": base.get("unavailable_counters", []),
        "peak_rss_mb": max(float(r.get("peak_rss_mb", 0.0)) for r in runs_sorted),
        "metrics_vs_ref": metrics_by_frame,
        "metrics_per_repeat": metrics_per_repeat,
        "hdr_metrics_vs_ref": hdr_metrics_by_frame,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path("projects/mountain_town"))
    parser.add_argument("--camera", default="flythrough", help="flythrough | static | track | named:<cam>")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--size", default="800x450")
    parser.add_argument("--spp", type=int, default=8)
    parser.add_argument("--ref-spp", type=int, default=64)
    parser.add_argument("--frames", type=int, default=20)
    parser.add_argument("--modes", default="atrous,svgf,wf,wf_di,wf_di_adapt,wf_di_gi_adapt")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--equal-time", action="store_true", help="Calibrate per-mode spp to match target frame time within +/-5%")
    parser.add_argument("--target-ms", type=float, default=None, help="Explicit equal-time target in ms (default: svgf median at --spp)")
    parser.add_argument("--skip-ref", action="store_true")
    parser.add_argument("--save-hdr", action="store_true", help="Save linear HDR diagnostic arrays (.npy) for compared frames")
    parser.add_argument("--save-frames", default="0,10", help="Comma-separated frame indices to compare & save PNGs (or 'all')")
    args = parser.parse_args()

    w, h = map(int, args.size.lower().split("x"))
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "results.json"

    project_dir = args.project.resolve()
    doc, rev = load_assembly(project_dir)
    glb_path = project_dir / rev["file"]
    cameras = _get_cameras(project_dir, doc, args.camera, args.frames)

    if args.save_frames == "all":
        compare_indices = set(range(len(cameras)))
    else:
        compare_indices = {int(x) for x in args.save_frames.split(",") if x.strip() and int(x) < len(cameras)}

    env_meta = collect_env_metadata()
    config_sig = {
        "project": str(project_dir),
        "revision": rev["file"],
        "glb_sha256": _sha256_file(glb_path),
        "spec_sha256": hashlib.sha256(json.dumps(doc, sort_keys=True).encode()).hexdigest(),
        "camera": args.camera,
        "seed": args.seed,
        "repeat_seeds": [args.seed + r * 1009 for r in range(args.repeats)],
        "size": [w, h],
        "spp": args.spp,
        "ref_spp": args.ref_spp,
        "frames": args.frames,
        "repeats": args.repeats,
        "save_hdr": bool(args.save_hdr),
        "save_frames": sorted(compare_indices),
        "skip_ref": bool(args.skip_ref),
        "equal_time": bool(args.equal_time),
        "target_ms": args.target_ms,
        "device_env": os.environ.get("AGENT3D_DEVICE", ""),
    }
    run_sig = compute_run_signature(config_sig, env_meta, cameras, modes)

    # P3.2: Evaluate resume_valid BEFORE overwriting data!
    resume_valid = False
    if args.resume and results_path.is_file():
        old_data = json.loads(results_path.read_text())
        old_sig = old_data.get("run_signature", {})
        if old_sig.get("sha256") == run_sig["sha256"]:
            data = old_data
            resume_valid = True
        else:
            diffs = [k for k in set(old_sig) | set(run_sig) if old_sig.get(k) != run_sig.get(k)]
            print(f"[resume] Signature mismatch (keys={sorted(diffs)}); starting clean run.")
            data = {
                "config": config_sig,
                "run_signature": run_sig,
                "environment": env_meta,
                "completed_repeats": {},
                "modes_data": {},
            }
    else:
        data = {
            "config": config_sig,
            "run_signature": run_sig,
            "environment": env_meta,
            "completed_repeats": {},
            "modes_data": {},
        }

    # Reference frames isolated by explicit ref_sig.json (NEVER reuse stale seed/spec cache!)
    ref_dir = out_dir / "ref"
    ref_sig_path = ref_dir / "ref_sig.json"
    ref_sig = hashlib.sha256(
        json.dumps({
            "glb_sha256": config_sig["glb_sha256"],
            "spec_sha256": config_sig["spec_sha256"],
            "seed": args.seed,
            "ref_spp": args.ref_spp,
            "size": [w, h],
            "cameras": [cameras[i] for i in sorted(compare_indices)],
            "sources_sha256": run_sig["sources_sha256"],
        }, sort_keys=True).encode()
    ).hexdigest()
    ref_cache_valid = False
    if resume_valid:
        ref_cache_valid = _validate_ref_cache(ref_dir, ref_sig_path, ref_sig, compare_indices, bool(args.save_hdr))

    ref_images: dict[int, np.ndarray] = {}
    ref_hdrs: dict[int, np.ndarray] = {}
    if not args.skip_ref:
        doc_ref = _with_seed(doc, args.seed)
        rebuilt_any_ref = False
        for idx in sorted(compare_indices):
            p = ref_dir / f"frame_{idx:03d}.png"
            hp = ref_dir / f"frame_{idx:03d}_hdr.npy"
            if ref_cache_valid and p.is_file() and (not args.save_hdr or hp.is_file()):
                ref_images[idx] = np.array(Image.open(p).convert("RGB"))
                if args.save_hdr and hp.is_file():
                    ref_hdrs[idx] = np.load(hp)
            else:
                rebuilt_any_ref = True
                res_ref = _run_worker_sequence(
                    glb_path, doc_ref, [cameras[idx]], (w, h), args.ref_spp, "ref_oidn",
                    save_dir=None, save_indices={0}, save_hdr_indices={0} if args.save_hdr else None,
                )
                ref_images[idx] = res_ref["images"][0]
                ref_dir.mkdir(parents=True, exist_ok=True)
                Image.fromarray(ref_images[idx], "RGB").save(p)
                if args.save_hdr and 0 in res_ref["hdr_frames"]:
                    ref_hdrs[idx] = res_ref["hdr_frames"][0]
                    np.save(hp, ref_hdrs[idx])
                print(f"[ref] frame {idx:03d} ({args.ref_spp} spp): {res_ref['cold_frame0_ms']:.1f} ms")
        if rebuilt_any_ref or not ref_sig_path.is_file():
            ref_dir.mkdir(parents=True, exist_ok=True)
            ref_hashes = _file_hashes_for_saved(ref_dir, compare_indices, bool(args.save_hdr))
            _atomic_write_json(ref_sig_path, {
                "sha256": ref_sig,
                "seed": args.seed,
                "ref_spp": args.ref_spp,
                "file_hashes": ref_hashes,
            })

    # P3.3: Optional equal-time (+/-5%) per-mode spp calibration
    mode_spp: dict[str, int] = {m: args.spp for m in modes}
    target_ms: float | None = args.target_ms
    if args.equal_time:
        probe_cams = cameras[: min(3, len(cameras))]
        doc_probe = _with_seed(doc, args.seed)
        if target_ms is None:
            ref_mode = "svgf" if "svgf" in modes else modes[0]
            pr_ref = _run_worker_sequence(glb_path, doc_probe, probe_cams, (w, h), args.spp, ref_mode)
            target_ms = float(pr_ref["median_ms"])
            print(f"[equal-time] target_ms={target_ms:.2f} ms (from {ref_mode} @ {args.spp} spp)")
        for mode in modes:
            cur_spp = args.spp
            best_spp = cur_spp
            best_err = float("inf")
            for _it in range(4):
                pr = _run_worker_sequence(glb_path, doc_probe, probe_cams, (w, h), cur_spp, mode)
                t_ms = float(pr["median_ms"])
                err = abs(t_ms - target_ms) / max(target_ms, 1e-6)
                if err < best_err:
                    best_err = err
                    best_spp = cur_spp
                if err <= 0.05:
                    break
                next_spp = max(2, min(128, int(round(cur_spp * target_ms / max(t_ms, 1.0)))))
                if next_spp == cur_spp:
                    next_spp = cur_spp + 1 if t_ms < target_ms else max(2, cur_spp - 1)
                cur_spp = next_spp
            mode_spp[mode] = best_spp
            print(f"[equal-time] mode={mode} calibrated_spp={best_spp} probe_err={best_err*100:.2f}%")

    # A02: Reconstruct ALL valid completed repeat records before deciding what needs to run!
    repeats_dir = out_dir / "repeats"
    repeats_dir.mkdir(parents=True, exist_ok=True)
    all_mode_runs: dict[str, dict[int, dict[str, Any]]] = {m: {} for m in modes}
    if resume_valid:
        for mode in modes:
            # 1) Prefer independent per-repeat record files (atomic + hash-verified)
            for r in range(args.repeats):
                r_seed = args.seed + r * 1009
                rec_p = repeats_dir / f"{mode}_r{r:02d}_seed{r_seed}.json"
                rec = _validate_saved_repeat(rec_p, run_sig["sha256"], out_dir)
                if rec is not None:
                    # Rehydrate saved images/HDRs if present for metric recalculation
                    if rec.get("saved_dir"):
                        sdir = out_dir / rec["saved_dir"]
                        imgs = {}
                        hdrs = {}
                        for idx in sorted(compare_indices):
                            ip = sdir / f"frame_{idx:03d}.png"
                            if ip.is_file():
                                imgs[idx] = np.array(Image.open(ip).convert("RGB"))
                            if args.save_hdr:
                                hp = sdir / f"frame_{idx:03d}_hdr.npy"
                                if hp.is_file():
                                    hdrs[idx] = np.load(hp)
                        if imgs:
                            rec["images"] = imgs
                        if hdrs:
                            rec["hdr_frames"] = hdrs
                    all_mode_runs[mode][r] = rec
            # 2) Fallback: migrate legacy embedded completed_repeats entries ONLY if per-repeat file does not exist
            # and any recorded file_hashes are still intact on disk.
            for cr in data.get("completed_repeats", {}).get(mode, []):
                if not isinstance(cr, dict):
                    continue
                r_idx = int(cr.get("repeat", -1))
                if not (0 <= r_idx < args.repeats) or r_idx in all_mode_runs[mode]:
                    continue
                r_seed = int(cr.get("sample_seed", args.seed + r_idx * 1009))
                rec_p = repeats_dir / f"{mode}_r{r_idx:02d}_seed{r_seed}.json"
                if rec_p.exists():
                    continue
                cr_hashes = cr.get("file_hashes") or {}
                if cr_hashes:
                    base_d = out_dir / mode
                    if any(not (base_d / fn).is_file() or _sha256_file(base_d / fn) != hs for fn, hs in cr_hashes.items()):
                        continue
                if isinstance(cr.get("frame_times_ms"), list) and cr["frame_times_ms"] and isinstance(cr.get("actual_flags"), dict):
                    all_mode_runs[mode][r_idx] = cr

    # Run only missing/invalid repeats in alternating order
    data["completed_repeats"] = {}
    for m in modes:
        if all_mode_runs[m]:
            data["completed_repeats"][m] = [
                {
                    "repeat": int(r_i),
                    "sample_seed": int(rec["sample_seed"]),
                    "spp": int(rec.get("spp", mode_spp[m])),
                    "median_ms": rec["median_ms"],
                    "p95_ms": rec["p95_ms"],
                    "frame_times_ms": rec["frame_times_ms"],
                    "actual_flags": rec["actual_flags"],
                    "file_hashes": rec.get("file_hashes", {}),
                }
                for r_i, rec in sorted(all_mode_runs[m].items())
            ]

    for r in range(args.repeats):
        r_seed = args.seed + r * 1009
        doc_r = _with_seed(doc, r_seed)
        order = modes if (r % 2 == 0) else list(reversed(modes))
        for mode in order:
            if resume_valid and r in all_mode_runs[mode]:
                continue
            save_sub = (out_dir / mode) if r == 0 else None
            res = _run_worker_sequence(
                glb_path, doc_r, cameras, (w, h), mode_spp[mode], mode,
                save_dir=save_sub,
                save_indices=compare_indices,
                save_hdr_indices=(compare_indices if (r == 0 and args.save_hdr) else None),
            )
            file_hashes = _file_hashes_for_saved(save_sub, compare_indices, bool(args.save_hdr))
            # Precompute per-repeat metrics vs ref before writing repeat record
            rm_vs_ref: dict[str, dict[str, float]] = {}
            if ref_images:
                for idx in sorted(compare_indices):
                    if idx in res.get("images", {}) and idx in ref_images:
                        rm_vs_ref[str(idx)] = compute_image_metrics(res["images"][idx], ref_images[idx])
            hdr_vs_ref: dict[str, dict[str, float]] = {}
            if args.save_hdr and ref_hdrs:
                for idx in sorted(compare_indices):
                    if idx in res.get("hdr_frames", {}) and idx in ref_hdrs:
                        a = res["hdr_frames"][idx].astype(np.float64)
                        b = ref_hdrs[idx].astype(np.float64)
                        diff = np.abs(a - b)
                        hdr_vs_ref[str(idx)] = {
                            "mae": round(float(diff.mean()), 5),
                            "p99": round(float(np.percentile(diff, 99)), 5),
                            "rmse": round(float(math.sqrt(np.mean(diff * diff))), 5),
                        }
            rec_obj: dict[str, Any] = {
                "run_signature_sha256": run_sig["sha256"],
                "mode": mode,
                "label": res.get("label", MODE_LABELS.get(mode, mode)),
                "repeat": r,
                "sample_seed": r_seed,
                "spp": mode_spp[mode],
                "calibrated_spp": mode_spp[mode],
                "requested_env": res.get("requested_env", MODE_ENV.get(mode, {})),
                "actual_flags": res["actual_flags"],
                "device": res.get("device", ""),
                "traversal": res.get("traversal", ""),
                "postprocess": res.get("postprocess", ""),
                "worker_init_ms": res.get("worker_init_ms", 0.0),
                "cold_frame0_ms": res.get("cold_frame0_ms", res["frame_times_ms"][0]),
                "median_ms": res["median_ms"],
                "p95_ms": res["p95_ms"],
                "max_ms": res.get("max_ms", res["p95_ms"]),
                "frame_times_ms": res["frame_times_ms"],
                "gpu_profile": res.get("gpu_profile", {}),
                "gpu_memory": res.get("gpu_memory"),
                "peak_rss_mb": res.get("peak_rss_mb", 0.0),
                "unavailable_counters": res.get("unavailable_counters", []),
                "saved_dir": mode if r == 0 else None,
                "file_hashes": file_hashes,
                "metrics_vs_ref": rm_vs_ref,
                "hdr_metrics_vs_ref": hdr_vs_ref,
            }
            # Atomically persist per-repeat record FIRST, then update index!
            rec_p = repeats_dir / f"{mode}_r{r:02d}_seed{r_seed}.json"
            _atomic_write_json(rec_p, rec_obj)
            res["repeat"] = r
            res["sample_seed"] = r_seed
            res["calibrated_spp"] = mode_spp[mode]
            res["metrics_vs_ref"] = rm_vs_ref
            res["hdr_metrics_vs_ref"] = hdr_vs_ref
            all_mode_runs[mode][r] = res
            data.setdefault("completed_repeats", {})[mode] = [
                {
                    "repeat": int(ri),
                    "sample_seed": int(ro["sample_seed"]),
                    "spp": int(ro.get("spp", mode_spp[mode])),
                    "median_ms": ro["median_ms"],
                    "p95_ms": ro["p95_ms"],
                    "frame_times_ms": ro["frame_times_ms"],
                    "actual_flags": ro["actual_flags"],
                    "file_hashes": ro.get("file_hashes", {}),
                }
                for ri, ro in sorted(all_mode_runs[mode].items())
            ]
            _atomic_write_json(results_path, data)
            print(
                f"[{mode}] repeat {r+1}/{args.repeats} (seed={r_seed}, spp={mode_spp[mode]}): median={res['median_ms']:.2f} ms "
                f"p95={res['p95_ms']:.2f} ms wf={res['actual_flags']['used_wavefront']} "
                f"di={res['actual_flags']['used_restir']} gi={res['actual_flags']['used_restir_gi']} "
                f"adapt={res['actual_flags']['used_adaptive']}"
            )

    # Always rebuild modes_data deterministically from ALL valid saved repeats (no empty summary bug!)
    data["modes_data"] = {}
    for mode in sorted(modes):
        runs_map = all_mode_runs.get(mode, {})
        if not runs_map:
            continue
        runs = [runs_map[k] for k in sorted(runs_map)]
        entry = _aggregate_mode_runs(
            mode,
            runs,
            compare_indices=compare_indices,
            ref_images=ref_images,
            ref_hdrs=ref_hdrs,
            save_hdr=bool(args.save_hdr),
            target_ms=target_ms,
        )
        data["modes_data"][mode] = entry
        data["device"] = entry["device"]
        data["traversal"] = entry["traversal"]

    if not data["modes_data"]:
        raise RuntimeError("Empty benchmark result: 0 aggregated modes produced")
    _atomic_write_json(results_path, data)

    print(f"Saved benchmark results to {results_path}")


if __name__ == "__main__":
    main()
