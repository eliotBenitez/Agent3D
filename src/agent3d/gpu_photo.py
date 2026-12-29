"""Vulkan Compute GPU path tracer driver for Agent3D (`render.engine = 'agent3d_gpu'`)."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile

from PIL import Image, ImageColor

from agent3d.desk import require
from agent3d.glb_tools import _compute_vertex_normals, _world_matrices, extract_mesh_zup, read_glb
from agent3d.materials import WORLD_ENVIRONMENTS, validate_scene_cfg
from agent3d.platform_utils import cache_dir
from agent3d.solid import make_resolvers

_TONEMAP_IDS = {"aces": 0, "agx": 1, "filmic": 2, "none": 3}
_AGX_LOOKS = {
    "agx - very low contrast": 0.7,
    "agx - low contrast": 0.8,
    "agx - medium low contrast": 0.9,
    "agx - base contrast": 1.0,
    "": 1.0,
    "none": 1.0,
    "agx - medium high contrast": 1.2,
    "agx - high contrast": 1.4,
    "agx - very high contrast": 1.6,
}


def _srgb_to_linear(v: float) -> float:
    return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4


def _hex_linear(color: str) -> list[float]:
    return [_srgb_to_linear(c / 255.0) for c in ImageColor.getrgb(color)]


def _compile_gpu_commands(cpp_src: Path, comp_src: Path, spv_out: Path, bin_out: Path, plat=None, which=shutil.which):
    p = (plat if plat is not None else sys.platform).lower()
    is_win = p.startswith("win")
    is_mac = p == "darwin"

    glslc = which("glslc")
    glslang = which("glslangValidator")
    deps = (
        "Для GPU-рендера agent3d_gpu нужны Vulkan SDK (заголовки + libvulkan), "
        "glslc или glslangValidator и компилятор C++17"
    )
    if glslc:
        spv_cmd = [glslc, str(comp_src), "-o", str(spv_out)]
    elif glslang:
        spv_cmd = [glslang, "-V", str(comp_src), "-o", str(spv_out)]
    else:
        raise ValueError(deps + " (glslc/glslangValidator не найден)")

    env_cxx = os.environ.get("CXX")
    extra_cxx = shlex.split(os.environ.get("AGENT3D_CXXFLAGS", ""), posix=not is_win)
    extra_ld = shlex.split(os.environ.get("AGENT3D_LDFLAGS", ""), posix=not is_win)
    sdk_root = os.environ.get("VULKAN_SDK")
    inc_dirs = []
    lib_dirs = []
    if sdk_root:
        sr = Path(sdk_root)
        inc_dirs.append(sr / ("Include" if is_win else "include"))
        lib_dirs.append(sr / ("Lib" if is_win else "lib"))

    if is_win:
        cxx = env_cxx or which("cl") or which("clang++") or which("g++")
    elif is_mac:
        cxx = env_cxx or which("clang++") or which("g++")
        for prefix in (Path("/opt/homebrew"), Path("/usr/local")):
            if (prefix / "include").is_dir():
                inc_dirs.append(prefix / "include")
            if (prefix / "lib").is_dir():
                lib_dirs.append(prefix / "lib")
    else:
        cxx = env_cxx or which("g++") or which("clang++")
    require(cxx, deps)
    cxx_name = Path(cxx).name.lower()

    if is_win and cxx_name in ("cl", "cl.exe"):
        inc_flags = [f"/I{d}" for d in inc_dirs]
        lib_flags = [f"/LIBPATH:{d}" for d in lib_dirs]
        cpp_cmd = [
            cxx,
            "/nologo",
            "/std:c++17",
            "/O2",
            "/EHsc",
            *extra_cxx,
            *inc_flags,
            str(cpp_src),
            f"/Fe:{bin_out}",
            "/link",
            *lib_flags,
            "vulkan-1.lib",
            *extra_ld,
        ]
    else:
        inc_flags = [f"-I{d}" for d in inc_dirs]
        lib_flags = [f"-L{d}" for d in lib_dirs]
        vk_lib = "-lvulkan-1" if is_win else "-lvulkan"
        cpp_cmd = [
            cxx,
            "-std=c++17",
            "-O3",
            *extra_cxx,
            *inc_flags,
            str(cpp_src),
            "-o",
            str(bin_out),
            *lib_flags,
            vk_lib,
            *extra_ld,
        ]
    return spv_cmd, cpp_cmd, deps


def _gpu_artifacts(kernel="gpu_photo") -> tuple[Path, Path]:
    here = Path(__file__).parent
    cpp_src = here / f"{kernel}.cpp"
    comp_src = here / f"{kernel}.comp"
    h = hashlib.sha256(cpp_src.read_bytes() + (here / "vulkan_common.hpp").read_bytes() + b"\0" + comp_src.read_bytes()).hexdigest()[:20]
    cache = cache_dir("agent3d")
    if sys.platform == "win32":
        cache.mkdir(parents=True, exist_ok=True)
    else:
        cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    suffix = ".exe" if sys.platform == "win32" else ""
    spv_target = cache / f"{kernel}-{h}.spv"
    bin_target = cache / f"{kernel}-{h}{suffix}"
    if spv_target.is_file() and bin_target.is_file():
        return spv_target, bin_target

    with tempfile.TemporaryDirectory(dir=cache) as td:
        tmp_spv = Path(td) / "gpu_photo.spv"
        tmp_bin = Path(td) / f"gpu_photo{suffix}"
        spv_cmd, cpp_cmd, deps = _compile_gpu_commands(cpp_src, comp_src, tmp_spv, tmp_bin)
        p1 = subprocess.run(spv_cmd, capture_output=True, text=True, timeout=60, check=False)
        if p1.returncode:
            raise RuntimeError(f"{deps}\n{p1.stderr[:800]}")
        p2 = subprocess.run(cpp_cmd, capture_output=True, text=True, timeout=90, check=False)
        if p2.returncode:
            raise RuntimeError(f"{deps}\n{p2.stderr[:800]}")
        os.replace(tmp_spv, spv_target)
        os.replace(tmp_bin, bin_target)
    return spv_target, bin_target


def _pack_gpu_scene(glb_path, doc, camera=None) -> bytes:
    num_fn, vec_fn = make_resolvers((doc or {}).get("params", {}))
    scene_cfg = (doc or {}).get("scene") or {}
    if scene_cfg:
        validate_scene_cfg(scene_cfg, num_fn, vec_fn)

    gltf, bin_bytes = read_glb(glb_path)
    wms = _world_matrices(gltf)
    raw_mats = gltf.get("materials") or []

    mats_out = []
    for m in raw_mats:
        pbr = m.get("pbrMetallicRoughness") or {}
        ext = m.get("extensions") or {}
        base = pbr.get("baseColorFactor", [0.8, 0.8, 0.8, 1.0])[:3]
        rough = float(pbr.get("roughnessFactor", 0.5))
        metal = float(pbr.get("metallicFactor", 0.0))
        trans = float((ext.get("KHR_materials_transmission") or {}).get("transmissionFactor", 0.0))
        ior = float((ext.get("KHR_materials_ior") or {}).get("ior", 1.5))
        emit_s = float((ext.get("KHR_materials_emissive_strength") or {}).get("emissiveStrength", 1.0))
        emit = [float(c) * emit_s for c in m.get("emissiveFactor", [0.0, 0.0, 0.0])]
        mats_out.append((base, rough, metal, trans, ior, emit))
    if not mats_out:
        mats_out.append(([0.8, 0.8, 0.8], 0.5, 0.0, 0.0, 1.5, [0.0, 0.0, 0.0]))

    tris_out = []
    all_pts = []
    for ni, node in enumerate(gltf.get("nodes") or []):
        if "mesh" not in node:
            continue
        mesh = gltf["meshes"][node["mesh"]]
        info = extract_mesh_zup(gltf, bin_bytes, ni, wms[ni])
        verts = info["verts"]
        faces = info["faces"]
        if not faces:
            continue
        normals = _compute_vertex_normals(verts, faces)
        prim = (mesh.get("primitives") or [{}])[0]
        mat_idx = int(prim.get("material", 0))
        if mat_idx < 0 or mat_idx >= len(mats_out):
            mat_idx = 0
        all_pts.extend(verts)
        for a, b, c in faces:
            tris_out.append((verts[a], verts[b], verts[c], normals[a], normals[b], normals[c], mat_idx))

    cam = camera or scene_cfg.get("camera") or {}
    if "at" in cam and "look" in cam:
        cam_at = [float(x) for x in vec_fn(cam["at"], 3)]
        cam_look = [float(x) for x in vec_fn(cam["look"], 3)]
    elif all_pts:
        xs, ys, zs = zip(*all_pts)
        ctr = [(min(xs) + max(xs)) * 0.5, (min(ys) + max(ys)) * 0.5, (min(zs) + max(zs)) * 0.5]
        span = max(max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs), 1.0)
        cam_at = [ctr[0] + span * 1.4, ctr[1] - span * 1.6, ctr[2] + span * 0.9]
        cam_look = ctr
    else:
        cam_at = [2.0, -2.5, 1.5]
        cam_look = [0.0, 0.0, 0.0]
    fov = float(num_fn(cam.get("fov", 45.0)))

    rd_cfg = scene_cfg.get("render") or {}
    exposure = float(num_fn(rd_cfg.get("exposure", 0.0)))
    tm_name = str(rd_cfg.get("tonemap", "aces")).lower()
    tm_id = _TONEMAP_IDS.get(tm_name, 0)
    look_name = str(rd_cfg.get("look", "")).lower()
    look_contrast = float(_AGX_LOOKS.get(look_name, 1.0))

    world = scene_cfg.get("world") or {}
    preset = world.get("environment") or world.get("preset")
    if preset in WORLD_ENVIRONMENTS:
        base_env = {}  # Fast preview has no HDR sampler.
        world_col = _hex_linear(world.get("color", base_env.get("color", "#dce8f5")))
        world_str = float(num_fn(world.get("strength", base_env.get("strength", 0.8))))
    else:
        world_col = _hex_linear(world.get("color", "#d8e2ee"))
        world_str = float(num_fn(world.get("strength", 0.5)))

    lights_out = []
    for lt in scene_cfg.get("lights") or []:
        kind_str = lt.get("kind", "point")
        kind = {"point": 0.0, "sun": 1.0, "area": 2.0}.get(kind_str, 0.0)
        pos = [float(x) for x in vec_fn(lt.get("at", lt.get("dir", [2.0, -2.0, 4.0])), 3)]
        col = _hex_linear(lt.get("color", "#ffffff"))
        power = float(num_fn(lt.get("power", lt.get("energy", 100.0 if kind == 0.0 else 3.0))))
        radius = float(num_fn(lt.get("size", 0.0))) if kind == 2.0 else 0.0
        lights_out.append((kind, pos, col, power, radius))

    buf = bytearray()
    buf.extend(b"A3DG")
    buf.extend(struct.pack("<I", 1))
    buf.extend(struct.pack("<3f3fffif", *cam_at, *cam_look, fov, exposure, tm_id, look_contrast))
    buf.extend(struct.pack("<3ff", *world_col, world_str))
    buf.extend(struct.pack("<3I", len(mats_out), len(lights_out), len(tris_out)))
    for base, rough, metal, trans, ior, emit in mats_out:
        buf.extend(struct.pack("<3fffff3f", *base, rough, metal, trans, ior, *emit))
    for kind, pos, col, power, radius in lights_out:
        buf.extend(struct.pack("<f3f3fff", kind, *pos, *col, power, radius))
    for v0, v1, v2, n0, n1, n2, mi in tris_out:
        buf.extend(struct.pack("<18fI", *v0, *v1, *v2, *n0, *n1, *n2, mi))
    return bytes(buf)


def render_gpu_fast(glb_path, doc, out_path, width, height, spp, camera=None, timeout=180):
    """Render a static GLB scene via the headless Vulkan Compute path tracer."""
    spv_path, bin_path = _gpu_artifacts()
    payload = _pack_gpu_scene(glb_path, doc, camera=camera)
    proc = subprocess.run(
        [str(bin_path), str(spv_path), str(width), str(height), str(spp)],
        input=payload,
        capture_output=True,
        timeout=timeout,
        check=False,
    )
    stderr_text = proc.stderr.decode(errors="replace")
    if proc.returncode:
        raise RuntimeError(stderr_text[-800:] or "Agent3D GPU render failed")
    expected_bytes = width * height * 3
    require(len(proc.stdout) == expected_bytes, f"GPU output size mismatch ({len(proc.stdout)} != {expected_bytes})")
    device_name = "unknown"
    for line in stderr_text.splitlines():
        if line.startswith("AGENT3D_GPU_DEVICE:"):
            device_name = line.split(":", 1)[1].strip()
            break
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.frombytes("RGB", (width, height), proc.stdout).save(out, format="PNG")
    return {
        "file": str(out),
        "size": f"{width}x{height}",
        "spp": spp,
        "bytes": out.stat().st_size,
        "engine": "agent3d_gpu",
        "device": device_name,
    }


def render_gpu(glb_path, doc, out_path, width, height, spp, camera=None, timeout=180, *, transparent=False,
               render_v2=None, render_control=None):
    from .native_photo import render_native

    return render_native(
        glb_path, doc, out_path, width, height, spp, camera, timeout, vulkan=True, transparent=transparent,
        render_v2=render_v2, render_control=render_control,
    )
