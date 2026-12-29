"""Pack Studio's static GLB primitives for the shared Agent3D path tracer."""

import array
import hashlib
import io
import math
import os
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageColor

from agent3d.desk import WEB, require
from agent3d.glb_tools import _world_matrices, read_glb
from agent3d.materials import WORLD_ENVIRONMENTS, validate_scene_cfg
from agent3d.platform_utils import cache_dir
from agent3d.solid import make_resolvers

DEFAULT_WATER_RIPPLE = 0.012


def _compile_command(source, binary, plat=None, which=shutil.which):
    p = (plat if plat is not None else sys.platform).lower()
    is_win = p.startswith("win")
    is_mac = p == "darwin"
    env_cxx = os.environ.get("CXX")
    extra_cxx = shlex.split(os.environ.get("AGENT3D_CXXFLAGS", ""), posix=not is_win)
    extra_ld = shlex.split(os.environ.get("AGENT3D_LDFLAGS", ""), posix=not is_win)
    if is_win:
        deps = (
            "Для рендера Agent3D на Windows нужны MSVC (cl.exe) или clang++/g++ (MSYS2/MinGW), "
            "GLM, Embree 4 и Open Image Denoise 2 (при необходимости задайте EMBREE_DIR и OIDN_DIR)"
        )
        cxx = env_cxx or which("cl") or which("clang++") or which("g++")
    elif is_mac:
        deps = (
            "Для рендера Agent3D на macOS нужны clang++/g++, libomp, glm, embree и open-image-denoise "
            "(например, brew install libomp glm embree open-image-denoise)"
        )
        cxx = env_cxx or which("clang++") or which("g++")
    else:
        deps = "Для рендера Agent3D нужны g++ с OpenMP, GLM, Embree 4 и Open Image Denoise 2"
        cxx = env_cxx or which("g++") or which("clang++")
    require(cxx, deps)
    cxx_name = Path(cxx).name.lower()

    include_dirs = []
    lib_dirs = []
    for env_key in ("EMBREE_DIR", "OIDN_DIR"):
        root = os.environ.get(env_key)
        if root:
            rp = Path(root)
            include_dirs.append(rp / "include")
            lib_dirs.append(rp / "lib")

    if is_win and cxx_name in ("cl", "cl.exe"):
        inc_flags = [f"/I{d}" for d in include_dirs]
        lib_flags = [f"/LIBPATH:{d}" for d in lib_dirs]
        cmd = [
            cxx,
            "/nologo",
            "/std:c++17",
            "/O2",
            "/EHsc",
            "/openmp",
            *extra_cxx,
            *inc_flags,
            str(source),
            f"/Fe:{binary}",
            "/link",
            *lib_flags,
            "embree4.lib",
            "OpenImageDenoise.lib",
            *extra_ld,
        ]
        return cmd, deps

    if is_mac:
        for prefix in (Path("/opt/homebrew"), Path("/usr/local")):
            if prefix.is_dir():
                inc = prefix / "include"
                lib = prefix / "lib"
                if inc.is_dir():
                    include_dirs.append(inc)
                if lib.is_dir():
                    lib_dirs.append(lib)
        if "clang" in cxx_name:
            omp_flags = ["-Xpreprocessor", "-fopenmp"]
            for prefix in (Path("/opt/homebrew"), Path("/usr/local")):
                omp_root = prefix / "opt" / "libomp"
                if omp_root.is_dir():
                    if (omp_root / "include").is_dir():
                        include_dirs.append(omp_root / "include")
                    if (omp_root / "lib").is_dir():
                        lib_dirs.append(omp_root / "lib")
            omp_libs = ["-lomp"]
        else:
            omp_flags = ["-fopenmp"]
            omp_libs = []
    else:
        omp_flags = ["-fopenmp"]
        omp_libs = []

    inc_flags = [f"-I{d}" for d in include_dirs]
    lib_flags = [f"-L{d}" for d in lib_dirs]
    cmd = [
        cxx,
        "-std=c++17",
        "-O3",
        *omp_flags,
        *extra_cxx,
        *inc_flags,
        str(source),
        "-o",
        str(binary),
        *lib_flags,
        "-lembree4",
        "-lOpenImageDenoise",
        *omp_libs,
        *extra_ld,
    ]
    return cmd, deps


def _agx_config(render):
    """Use a local OCIO v2 display transform when available, otherwise use native AgX."""
    look = str(render.get("look", "")).strip().lower()
    if render.get("tonemap") != "agx" or not look.startswith("agx - ") or look not in _AGX_LOOKS:
        return None
    explicit = os.environ.get("AGENT3D_OCIO")
    if explicit == "off":
        return None
    if explicit:
        require(Path(explicit).is_file(), "AGENT3D_OCIO must point to an OCIO config file")
        return Path(explicit)
    if (
        sys.platform.startswith("linux")
        and Path("/usr/include/OpenColorIO/OpenColorIO.h").is_file()
    ):
        configs = Path("/usr/share/blender").glob("*/datafiles/colormanagement/config.ocio")
        for path in sorted(configs, reverse=True):
            if (path.parent / "luts" / "AgX_Base_sRGB.cube").is_file():
                return path
    return None


def _executable(ocio=False, vulkan=False):
    source = Path(__file__).with_suffix(".cpp")
    digest = hashlib.sha256(source.read_bytes())
    # Embree's instance depth changes RTCHit layout. Never reuse a build
    # compiled against a different custom header/library configuration.
    for key in ("EMBREE_DIR", "AGENT3D_CXXFLAGS", "AGENT3D_LDFLAGS"):
        digest.update(os.environ.get(key, "").encode() + b"\0")
    embree_cfg = Path(os.environ.get("EMBREE_DIR", "/usr")) / "include/embree4/rtcore_config.h"
    if embree_cfg.is_file():
        digest.update(embree_cfg.read_bytes())
    if vulkan:
        for name in ("wavefront.hpp", "light_tree.hpp", "vulkan_common.hpp", "rays.comp", "ray_query.hpp", "gpu_post.hpp", "post.comp"):
            digest.update(source.with_name(name).read_bytes())
    key = digest.hexdigest()[:20]
    if ocio:
        key += "-ocio"
    cache = cache_dir("agent3d")
    if sys.platform == "win32":
        cache.mkdir(parents=True, exist_ok=True)
    else:
        cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    suffix = ".exe" if sys.platform == "win32" else ""
    target = cache / f"photo-{key}{suffix}"
    shaders = (".spv", ".spv.rt", ".spv.post") if vulkan else ()
    if target.is_file() and all(Path(str(target) + ext).is_file() for ext in shaders):
        return target
    with tempfile.TemporaryDirectory(dir=cache) as td:
        binary = Path(td) / f"photo{suffix}"
        cmd, deps = _compile_command(source, binary)
        if vulkan:
            from .gpu_photo import _compile_gpu_commands

            shader = Path(td) / "rays.spv"
            compile_shader, flags, gpu_deps = _compile_gpu_commands(
                source, source.with_name("rays.comp"), shader, binary
            )
            subprocess.run(compile_shader, check=True, timeout=60)
            rt_shader = Path(td) / "rt.spv"
            rt_cmd = [str(rt_shader) if v == str(shader) else v for v in compile_shader]
            env_flags = ["--target-env", "vulkan1.2"] if "glslang" in Path(rt_cmd[0]).name else ["--target-env=vulkan1.2"]
            rt_cmd[1:1] = [*env_flags, "-DHARDWARE_RT=1"]
            subprocess.run(rt_cmd, check=True, timeout=60)
            post_shader = Path(td) / "post.spv"
            post_cmd, _, _ = _compile_gpu_commands(source, source.with_name("post.comp"), post_shader, binary)
            subprocess.run(post_cmd, check=True, timeout=60)
            deps += " + " + gpu_deps
            if Path(cmd[0]).name.lower() in ("cl", "cl.exe"):
                cmd.insert(1, "/DAGENT3D_VULKAN")
            else:
                cmd.append("-DAGENT3D_VULKAN")
            cmd[1:1] = [flag for flag in flags if flag.startswith(("/I", "-I"))]
            cmd.extend(
                flag
                for flag in flags
                if flag.startswith(("-lvulkan", "-L", "/LIBPATH:", "vulkan-1.lib"))
            )

        if ocio:
            if Path(cmd[0]).name.lower() in ("cl", "cl.exe"):
                cmd.insert(1, "/DAGENT3D_OCIO")
                cmd.append("OpenColorIO.lib")
            else:
                cmd.extend(["-DAGENT3D_OCIO", "-lOpenColorIO"])
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=90,
            check=False,
        )
        if proc.returncode:
            raise RuntimeError(f"{deps}\n{proc.stderr[:800]}")
        if vulkan:
            os.replace(shader, str(target) + ".spv")
            os.replace(rt_shader, str(target) + ".spv.rt")
            os.replace(post_shader, str(target) + ".spv.post")
        os.replace(binary, target)
    return target


def _srgb_to_linear(v):
    return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4


def _linear(color):
    return [_srgb_to_linear(v / 255.0) for v in ImageColor.getrgb(color)]


_TONEMAP_IDS = {"aces": 0, "agx": 1, "filmic": 2, "none": 3}
_AGX_LOOKS = {
    "agx - very low contrast": (0.7, 1.0),
    "agx - low contrast": (0.8, 1.0),
    "agx - medium low contrast": (0.9, 1.05),
    "agx - base contrast": (1.0, 1.0),
    "": (1.0, 1.0),
    "none": (1.0, 1.0),
    "agx - medium high contrast": (1.2, 1.0),
    "agx - high contrast": (1.4, 0.95),
    "agx - very high contrast": (1.6, 0.90),
}
_SRGB_LUT = [_srgb_to_linear(i / 255.0) for i in range(256)]
_RGBE_EXP_TABLE = [0.0 if e == 0 else math.ldexp(1.0, e - 136) for e in range(256)]


def _load_hdr_rgb(path):
    """Decode a Radiance RGBE .hdr file into (width, height, linear float32 RGB bytes)."""
    data = Path(path).read_bytes()
    pos = data.find(b"\n\n")
    if pos < 0:
        pos = data.find(b"\r\n\r\n")
        require(pos >= 0, f"Malformed HDR header: {path.name}")
        pos += 4
    else:
        pos += 2
    end = data.find(b"\n", pos)
    require(end > pos, f"Missing HDR resolution line: {path.name}")
    parts = data[pos:end].decode("ascii", errors="strict").strip().split()
    require(
        len(parts) == 4 and parts[0] == "-Y" and parts[2] == "+X",
        f"Unsupported HDR orientation in {path.name}",
    )
    h, w = int(parts[1]), int(parts[3])
    require(0 < w <= 8192 and 0 < h <= 8192, f"HDR dimensions out of range: {w}x{h}")
    pos = end + 1
    out = array.array("f", [0.0]) * (w * h * 3)
    exp_tbl = _RGBE_EXP_TABLE
    mv = memoryview(data)
    r_row = bytearray(w)
    g_row = bytearray(w)
    b_row = bytearray(w)
    e_row = bytearray(w)
    channels = (r_row, g_row, b_row, e_row)
    for y in range(h):
        require(pos + 4 <= len(data), f"Truncated HDR scanline in {path.name}")
        if data[pos] == 2 and data[pos + 1] == 2 and ((data[pos + 2] << 8) | data[pos + 3]) == w:
            pos += 4
            for ch in channels:
                x = 0
                while x < w:
                    require(pos < len(data), f"Truncated HDR RLE data in {path.name}")
                    cnt = data[pos]
                    pos += 1
                    if cnt > 128:
                        run = cnt - 128
                        require(x + run <= w and pos < len(data), f"Bad HDR RLE run in {path.name}")
                        ch[x : x + run] = bytes((data[pos],)) * run
                        pos += 1
                        x += run
                    else:
                        require(
                            cnt > 0 and x + cnt <= w and pos + cnt <= len(data),
                            f"Bad HDR literal in {path.name}",
                        )
                        ch[x : x + cnt] = mv[pos : pos + cnt]
                        pos += cnt
                        x += cnt
        else:
            require(pos + 4 * w <= len(data), f"Truncated uncompressed HDR scanline in {path.name}")
            base_pos = pos
            for x in range(w):
                r_row[x] = data[base_pos]
                g_row[x] = data[base_pos + 1]
                b_row[x] = data[base_pos + 2]
                e_row[x] = data[base_pos + 3]
                base_pos += 4
            pos = base_pos
        row_off = y * w * 3
        for x in range(w):
            e = e_row[x]
            if e:
                s = exp_tbl[e]
                idx = row_off + x * 3
                out[idx] = r_row[x] * s
                out[idx + 1] = g_row[x] * s
                out[idx + 2] = b_row[x] * s
    if array.array("f").itemsize != 4:
        raise RuntimeError("Expected 32-bit float array")
    return w, h, out.tobytes()


def advanced_material(mat):
    extensions = mat.get("extensions", {})

    def layer(key):
        return extensions.get("KHR_materials_" + key, {})

    coat = layer("clearcoat")
    film = layer("iridescence")
    extras = mat.get("extras", {})
    fields = (
        coat.get("clearcoatFactor", 0),
        coat.get("clearcoatRoughnessFactor", 0.12),
        layer("anisotropy").get("anisotropyStrength", 0),
        max(layer("sheen").get("sheenColorFactor", [0] * 3)),
        extras.get("subsurface", 0),
        extras.get("subsurfaceRadius", 0.01),
        film.get("iridescenceFactor", 0),
        film.get("iridescenceThicknessMaximum", 400),
        layer("dispersion").get("dispersion", 0),
    )
    require(
        all(math.isfinite(x) and 0 <= x <= (10000 if i == 7 else 1) for i, x in enumerate(fields)),
        "Invalid advanced material",
    )
    return fields


def _auto_scene_from_glb(glb_path):
    """Compute a sensible perspective camera and 3-point studio lighting from GLB bounds."""
    model, data = read_glb(glb_path, mapped=True)
    wms = _world_matrices(model)
    xs, ys, zs = [], [], []
    for ni, node in enumerate(model.get("nodes") or []):
        if "mesh" not in node:
            continue
        m = wms[ni]
        for prim in model["meshes"][node["mesh"]]["primitives"]:
            pos_i = prim.get("attributes", {}).get("POSITION")
            if pos_i is None:
                continue
            acc = model["accessors"][pos_i]
            lo_g = acc.get("min")
            hi_g = acc.get("max")
            if isinstance(lo_g, list) and len(lo_g) == 3 and isinstance(hi_g, list) and len(hi_g) == 3:
                for gx in (lo_g[0], hi_g[0]):
                    for gy in (lo_g[1], hi_g[1]):
                        for gz in (lo_g[2], hi_g[2]):
                            wx = m[0] * gx + m[4] * gy + m[8] * gz + m[12]
                            wy = m[1] * gx + m[5] * gy + m[9] * gz + m[13]
                            wz = m[2] * gx + m[6] * gy + m[10] * gz + m[14]
                            xs.append(wx)
                            ys.append(wy)
                            zs.append(wz)
    if not xs:
        ctr, span = (0.0, 0.0, 0.2), 1.0
    else:
        lo = (min(xs), min(ys), min(zs))
        hi = (max(xs), max(ys), max(zs))
        ctr = ((lo[0] + hi[0]) * 0.5, (lo[1] + hi[1]) * 0.5, (lo[2] + hi[2]) * 0.5)
        span = max(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2], 0.1)
    return {
        "world": {"top": "#6d7b90", "horizon": "#a3afbf", "bottom": "#424a56", "strength": 0.85},
        "lights": [
            {"kind": "area", "at": [ctr[0] - span * 1.4, ctr[1] - span * 1.6, ctr[2] + span * 2.2], "look": list(ctr), "power": 170.0 * span * span, "size": span * 1.4, "color": "#fff8ee"},
            {"kind": "area", "at": [ctr[0] + span * 1.6, ctr[1] + span * 1.0, ctr[2] + span * 1.4], "look": list(ctr), "power": 120.0 * span * span, "size": span * 1.2, "color": "#e4f0ff"},
            {"kind": "area", "at": [ctr[0], ctr[1] - span * 1.4, ctr[2] + span * 0.5], "look": list(ctr), "power": 30.0 * span * span, "size": span * 1.1, "color": "#ffffff"},
        ],
        "camera": {"at": [ctr[0] + span * 1.45, ctr[1] - span * 2.1, ctr[2] + span * 1.15], "look": list(ctr), "fov": 36},
        "render": {"tonemap": "aces"},
    }


def _write_scene(stream, path, doc, camera, *, header_only=False, transparent=False):
    scene = doc.get("scene") or {}
    if not scene or ("camera" not in scene and camera is None):
        auto = _auto_scene_from_glb(path)
        scene = {**auto, **scene}
        if not scene.get("lights"):
            scene["lights"] = auto["lights"]
        if not scene.get("world"):
            scene["world"] = auto["world"]
    num, vec = make_resolvers(doc.get("params", {}))
    validate_scene_cfg(scene, num, vec)
    if camera is not None:
        validate_scene_cfg({"camera": camera}, num, vec)
    cam = camera or scene.get("camera")
    require(cam is not None, "Agent3D photo requires a camera")
    require(vec(cam["at"]) != vec(cam["look"]), "Camera and target must differ")
    world = scene.get("world", {})
    mist = world.get("mist", {})
    render = scene.get("render", {})

    def floats(count, *values):
        # Match the fixed layouts read by native_photo.cpp even for malformed assets.
        require(len(values) == count, "Invalid GLB vector length")
        stream.write(struct.pack(f"<{count}f", *values))

    def integer(value):
        stream.write(struct.pack("<I", value))

    floats(
        11,
        *vec(cam["at"], 3),
        *vec(cam["look"], 3),
        num(cam.get("fov", 36)),
        num(cam.get("aperture", 0)),
        num(cam.get("focus", 0)),
        num(render.get("exposure", 0)) + num(cam.get("exposure_bias", 0)),
        num(render.get("bloom", 0)),
    )
    tonemap_id = _TONEMAP_IDS[render.get("tonemap", "aces")]
    if cam.get("ortho"):
        tonemap_id |= 1 << 8
    if transparent:
        tonemap_id |= 1 << 9
    look_key = str(render.get("look", "")).strip().lower()
    look_contrast, look_saturation = _AGX_LOOKS.get(look_key, (1.0, 1.0))
    volume_bounces = int(render["volume_bounces"]) if "volume_bounces" in render else -1
    env_seed = os.environ.get("AGENT3D_SEED", "")
    raw_seed = render.get("seed", int(env_seed) if env_seed.strip().lstrip("-").isdigit() else 0)
    sample_seed = int(raw_seed) & 0xFFFFFFFF
    time_sec = float((scene.get("weather") or {}).get("time_sec", render.get("time_sec", 0.0)))
    stream.write(struct.pack("<IffiIf", tonemap_id, look_contrast, look_saturation, volume_bounces, sample_seed, time_sec))
    for field in ("top", "horizon", "bottom"):
        floats(3, *_linear(world.get(field, world.get("color", "#ffffff"))))
    floats(
        12,
        num(world.get("strength", 1)),
        *vec(mist.get("center", [0] * 3), 3),
        *vec(mist.get("size", [100] * 3), 3),
        *_linear(mist.get("color", "#ffffff")),
        num(mist.get("density", 0)),
        num(mist.get("anisotropy", 0)),
    )
    lights = scene.get("lights", [])
    integer(len(lights))
    _light_codes = {"point": 0.0, "area": 1.0, "sun": 2.0, "spot": 3.0}
    for light in lights:
        require(light["kind"] in _light_codes, "Agent3D photo supports point, area, sun, and spot lights")
        require("at" in light or light["kind"] == "sun", "Light requires 'at' position")
        at = vec(light["at"], 3) if "at" in light else [-d for d in vec(light.get("dir", [0, 0, -1]), 3)]
        look = vec(light.get("look", [0] * 3), 3) if "look" in light else ([0, 0, 0] if light["kind"] == "sun" else [0, 0, 0])
        floats(
            14,
            *at,
            *look,
            *_linear(light.get("color", "#ffffff")),
            light.get("power", 100),
            num(light.get("size", light.get("angle", 0.6 if light["kind"] == "spot" else 0.1))),
            _light_codes[light["kind"]],
            float(light.get("visible_glossy", True)),
            float(light.get("visible_transmission", True)),
        )

    if header_only:
        return
    integer(render.get("caustic_photons", 0))
    floats(1, num(render.get("caustic_radius", 0)))
    integer(int("environment" in world))
    if "environment" in world:
        env_file = WEB / WORLD_ENVIRONMENTS[world["environment"]]
        hdr_file = env_file.with_suffix(".hdr")
        if hdr_file.is_file():
            env_w, env_h, env_bytes = _load_hdr_rgb(hdr_file)
        else:
            require(env_file.is_file(), f"Missing environment map: {env_file.name}")
            with Image.open(env_file) as sky:
                sky_rgb = sky.convert("RGB")
                env_w, env_h = sky_rgb.size
                raw_rgb = sky_rgb.tobytes()
                lut = _SRGB_LUT
                env_arr = array.array("f", (lut[b] for b in raw_rgb))
                env_bytes = env_arr.tobytes()
        integer(env_w)
        integer(env_h)
        stream.write(env_bytes)

    model, data = read_glb(path, mapped=True)
    raw = memoryview(data)

    def buffer(index):
        views = model.get("bufferViews") or []
        require(type(index) is int and 0 <= index < len(views), "Invalid GLB bufferView index")
        view = views[index]
        start = view.get("byteOffset", 0)
        end = start + view["byteLength"]
        require(0 <= start <= end <= len(raw), "Invalid GLB buffer")
        return raw[start:end]

    def array(index, shape, count=None):
        accessors = model.get("accessors") or []
        require(type(index) is int and 0 <= index < len(accessors), "Invalid GLB accessor index")
        acc = accessors[index]
        require("bufferView" in acc, "GLB accessor missing bufferView")
        size = {"VEC3": 12, "VEC2": 8, "SCALAR": 4}[shape]
        if shape == "SCALAR" and acc["componentType"] == 5123:
            size = 2
        else:
            require(
                acc["componentType"] == (5125 if shape == "SCALAR" else 5126),
                "Expected float attributes and unsigned indices",
            )
        bv_idx = acc["bufferView"]
        block = buffer(bv_idx)
        view = model["bufferViews"][bv_idx]
        require(
            acc["type"] == shape
            and view.get("byteStride", size) == size
            and (count is None or count == acc["count"]),
            "Expected packed GLB attributes",
        )
        start = acc.get("byteOffset", 0)
        end = start + size * acc["count"]
        require(0 <= start < end <= len(block), "Invalid GLB accessor")
        return block[start:end]

    images = model.get("images", [])
    integer(len(images))
    total_pixels = 0
    for image in images:
        require("bufferView" in image, "Embedded GLB image bufferView required")
        with Image.open(io.BytesIO(buffer(image["bufferView"]))) as bitmap:
            total_pixels += bitmap.width * bitmap.height
            require(
                max(bitmap.size) <= 8192 and total_pixels <= 256 * 1024**2,
                "Texture budget exceeded",
            )
            integer(bitmap.width)
            integer(bitmap.height)
            stream.write(bitmap.convert("RGBA").tobytes())

    def texture(slot):
        if slot is None:
            integer(0)
            return
        textures = model.get("textures") or []
        idx = slot.get("index") if isinstance(slot, dict) else None
        require(type(idx) is int and 0 <= idx < len(textures), "Invalid GLB texture index")
        source = textures[idx].get("source")
        require(type(source) is int and 0 <= source < len(images), "Invalid GLB image source")
        integer(source + 1)

    matrices = _world_matrices(model)
    primitives = [
        (matrices[i], prim, bool(node.get("extras", {}).get("a3d_hidden")), node)
        for i, node in enumerate(model["nodes"])
        if "mesh" in node
        for prim in model["meshes"][node["mesh"]]["primitives"]
    ]
    require(primitives, "No mesh to render")

    # B01: Deduplicate unique local prototype geometry using FULL SHA-256 of ALL
    # vertex positions, normals, UVs, and triangle indices (never partial sampling).
    proto_list = []
    proto_by_hash = {}
    inst_proto_ids = []
    for _, prim, _, _ in primitives:
        require(prim.get("mode", 4) == 4, "Expected triangle mesh")
        attr = prim["attributes"]
        require("POSITION" in attr, "GLB primitive missing POSITION")
        pos = array(attr["POSITION"], "VEC3")
        count = len(pos) // 12
        has_norm = int("NORMAL" in attr)
        norm = array(attr["NORMAL"], "VEC3", count) if has_norm else b""
        has_uv = int("TEXCOORD_0" in attr)
        uv = array(attr["TEXCOORD_0"], "VEC2", count) if has_uv else b""
        require("indices" in prim, "Expected indexed GLB primitive")
        indices = array(prim["indices"], "SCALAR")
        n_idx = model["accessors"][prim["indices"]]["count"]
        require(n_idx % 3 == 0, "Invalid triangle count")
        tri_count = n_idx // 3
        idx_size = len(indices) // n_idx

        h = hashlib.sha256()
        h.update(struct.pack("<IIIII", count, has_norm, has_uv, tri_count, idx_size))
        h.update(pos)
        h.update(norm)
        h.update(uv)
        h.update(indices)
        digest = h.digest()
        pid = proto_by_hash.get(digest)
        if pid is None:
            pid = len(proto_list)
            proto_by_hash[digest] = pid
            proto_list.append((count, pos, has_norm, norm, has_uv, uv, tri_count, idx_size, indices))
        inst_proto_ids.append(pid)

    def _logical_id(node, fallback_idx):
        extras = node.get("extras") or {}
        if "instance_id" in extras and extras["instance_id"] is not None:
            raw_id = extras["instance_id"]
        else:
            raw_id = node.get("name") or f"inst_{fallback_idx}"
        val = 2166136261
        for b in str(raw_id).encode("utf-8"):
            val = ((val ^ b) * 16777619) & 0xFFFFFFFF
        return val

    integer(len(proto_list))
    for count, pos, has_norm, norm, has_uv, uv, tri_count, idx_size, indices in proto_list:
        integer(count)
        stream.write(pos)
        integer(has_norm)
        if has_norm:
            stream.write(norm)
        integer(has_uv)
        if has_uv:
            stream.write(uv)
        integer(tri_count)
        integer(idx_size)
        stream.write(indices)

    integer(len(primitives))
    for idx, (matrix, prim, hidden, node) in enumerate(primitives):
        integer(inst_proto_ids[idx])
        integer(_logical_id(node, idx))
        mat = model["materials"][prim["material"]] if "material" in prim else {}
        pbr = mat.get("pbrMetallicRoughness", {})
        normal = mat.get("normalTexture", {})
        ext = mat.get("extensions", {})
        cutoff = mat.get("alphaCutoff", 0.5) if mat.get("alphaMode") == "MASK" else -1
        water = "water_material" in render and render["water_material"] == mat.get("name")
        ior = ext.get("KHR_materials_ior", {}).get("ior", 1.333 if water else 1.5)
        transmission = ext.get("KHR_materials_transmission", {}).get("transmissionFactor", 0)
        require(1 <= ior < math.inf and 0 <= transmission <= 1, "Invalid dielectric material")
        volume = ext.get("KHR_materials_volume", {})
        distance = volume.get("attenuationDistance", math.inf)
        tint = volume.get("attenuationColor", [1, 1, 1])
        require(
            distance > 0 and len(tint) == 3 and all(0 <= c <= 1 for c in tint),
            "Invalid glass attenuation",
        )
        # Absorption coefficient per metre in linear RGB (Beer–Lambert).
        absorption = [-math.log(max(c, 1e-8)) / distance for c in tint]
        floats(
            35,
            *matrix,
            *pbr.get("baseColorFactor", [1] * 4),
            cutoff,
            pbr.get("roughnessFactor", 1),
            pbr.get("metallicFactor", 1),
            normal.get("scale", 1),
            mat.get("occlusionTexture", {}).get("strength", 1),
            transmission,
            ior,
            *absorption,
            DEFAULT_WATER_RIPPLE if water else 0,
            *mat.get("emissiveFactor", [0] * 3),
            ext.get("KHR_materials_emissive_strength", {}).get("emissiveStrength", 1),
        )
        floats(9, *advanced_material(mat))
        integer(int(hidden))
        for slot in (
            pbr.get("baseColorTexture"),
            mat.get("normalTexture"),
            pbr.get("metallicRoughnessTexture"),
            mat.get("occlusionTexture"),
        ):
            texture(slot)
        for extension, slot in (
            ("KHR_materials_clearcoat", "clearcoatTexture"),
            ("KHR_materials_clearcoat", "clearcoatRoughnessTexture"),
            ("KHR_materials_anisotropy", "anisotropyTexture"),
            ("KHR_materials_sheen", "sheenColorTexture"),
            ("KHR_materials_iridescence", "iridescenceTexture"),
            ("KHR_materials_transmission", "transmissionTexture"),
            ("AGENT3D_layers", "subsurfaceTexture"),
            ("AGENT3D_layers", "grazingTexture"),
            ("AGENT3D_layers", "surfaceTexture"),
            ("AGENT3D_layers", "coatTexture"),
            ("AGENT3D_layers", "fiberTexture"),
        ):
            texture(ext.get(extension, {}).get(slot))
        integer(ext.get("AGENT3D_layers", {}).get("exponent", 0))


def inspect_glb_primitives(path) -> dict:
    """Return exact GPU mesh_idx, proto_id, name, extras, and Z-up world matrix for each primitive."""
    model, data = read_glb(path)
    raw = memoryview(data)

    def _buf(index):
        view = model["bufferViews"][index]
        start = view.get("byteOffset", 0)
        return raw[start : start + view["byteLength"]]

    def _arr(index, shape, count=None):
        acc = model["accessors"][index]
        size = {"VEC3": 12, "VEC2": 8, "SCALAR": 4}[shape]
        if shape == "SCALAR" and acc["componentType"] == 5123:
            size = 2
        block = _buf(acc["bufferView"])
        start = acc.get("byteOffset", 0)
        return block[start : start + size * acc["count"]]

    zup = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]

    def _mat_mul_col_to_row_zup(col_m):
        # col_m is column-major 16 floats (glTF Y-up) -> row-major 4x4 Z-up
        g = [[col_m[c * 4 + r] for c in range(4)] for r in range(4)]
        out = [[0.0] * 4 for _ in range(4)]
        for r in range(4):
            for c in range(4):
                out[r][c] = sum(zup[r][k] * g[k][c] for k in range(4))
        return out

    matrices = _world_matrices(model)
    primitives = [
        (matrices[i], prim, bool((node.get("extras") or {}).get("a3d_hidden")), node)
        for i, node in enumerate(model["nodes"])
        if "mesh" in node
        for prim in model["meshes"][node["mesh"]]["primitives"]
    ]
    proto_by_hash = {}
    proto_count = 0
    out_prims = []
    for idx, (matrix, prim, hidden, node) in enumerate(primitives):
        attr = prim["attributes"]
        pos = bytes(_arr(attr["POSITION"], "VEC3"))
        count = len(pos) // 12
        has_norm = int("NORMAL" in attr)
        norm = bytes(_arr(attr["NORMAL"], "VEC3", count)) if has_norm else b""
        has_uv = int("TEXCOORD_0" in attr)
        uv = bytes(_arr(attr["TEXCOORD_0"], "VEC2", count)) if has_uv else b""
        indices = bytes(_arr(prim["indices"], "SCALAR"))
        n_idx = model["accessors"][prim["indices"]]["count"]
        tri_count = n_idx // 3
        idx_size = len(indices) // n_idx
        h = hashlib.sha256()
        h.update(struct.pack("<IIIII", count, has_norm, has_uv, tri_count, idx_size))
        h.update(pos)
        h.update(norm)
        h.update(uv)
        h.update(indices)
        digest = h.digest()
        pid = proto_by_hash.get(digest)
        if pid is None:
            pid = proto_count
            proto_by_hash[digest] = pid
            proto_count += 1
        out_prims.append({
            "mesh_idx": idx,
            "proto_id": pid,
            "name": node.get("name", ""),
            "hidden": hidden,
            "extras": dict(node.get("extras") or {}),
            "matrix": _mat_mul_col_to_row_zup(matrix),
        })
    return {"proto_count": proto_count, "primitives": out_prims}


def gpu_metadata(log):
    fields = {
        "AGENT3D_GPU_DEVICE": "device",
        "AGENT3D_GPU_UUID": "device_uuid",
        "AGENT3D_POST": "postprocess",
        "AGENT3D_TRAVERSAL": "traversal",
    }
    metadata = {"transport": "Vulkan path tracing + GPU shading"}
    for line in log.decode(errors="replace").splitlines():
        key, _, value = line.partition(": ")
        if key == "AGENT3D_EVICTED_BYTES":
            metadata["evicted_bytes"] = metadata.get("evicted_bytes", 0) + int(value)
        elif key == "AGENT3D_SVGF_FRAME":
            metadata["svgf_frame"] = int(value)
        elif key == "AGENT3D_RESTIR":
            metadata["restir"] = value == "on"
        elif key == "AGENT3D_ADAPTIVE":
            metadata["adaptive"] = value == "on"
        elif key == "AGENT3D_WAVEFRONT":
            metadata["wavefront"] = value == "on"
        elif key == "AGENT3D_RESTIR_GI":
            metadata["restir_gi"] = value == "on"
        elif key == "AGENT3D_GPU_PROFILE":
            prof = {}
            for item in value.split():
                pk, _, pv = item.partition("=")
                if pk and pv:
                    prof[pk] = float(pv)
            if prof:
                metadata["gpu_profile"] = prof
        elif key == "AGENT3D_LIGHT_TREE":
            lt = {}
            for item in value.split():
                lk, _, lv = item.partition("=")
                if lk and lv:
                    lt[lk] = int(lv)
            if lt:
                metadata["light_tree"] = lt
        elif key == "AGENT3D_GPU_MEM":
            mem = {}
            for item in value.split():
                mk, _, mv = item.partition("=")
                if mk and mv:
                    mem[mk] = float(mv)
            if mem:
                metadata["gpu_memory"] = mem
        elif key == "AGENT3D_SPP_HIST":
            sh = {}
            for item in value.split():
                sk, _, sv = item.partition("=")
                if sk and sv:
                    sh[sk] = float(sv)
            if sh:
                metadata["spp_hist"] = sh
        elif key == "AGENT3D_RAY_COUNTERS":
            rc = {}
            for item in value.split():
                rk, _, rv = item.partition("=")
                if rk and rv:
                    rc[rk] = rv if rv == "unavailable" else int(rv)
            if rc:
                metadata["ray_counters"] = rc
        elif key in fields:
            metadata[fields[key]] = value
    return metadata


def _parse_v2_stderr(stderr_bytes):
    meta = {}
    profile_objs = {}
    for raw in stderr_bytes.decode(errors="replace").splitlines():
        line = raw.strip()
        if line.startswith("AGENT3D_INSTANCE_LEVELS: "):
            meta["instance_levels"] = int(line.split(": ")[1])
        elif line.startswith("AGENT3D_CPU_ADAPTIVE:"):
            kv = {}
            for tok in line.split(":", 1)[1].split():
                k, _, v = tok.partition("=")
                if k and v:
                    kv[k] = float(v) if "." in v or "pct" in k else int(v)
            meta["adaptive"] = kv
        elif line.startswith("AGENT3D_PROFILE_OBJ:"):
            kv = {}
            for tok in line.split(":", 1)[1].split():
                k, _, v = tok.partition("=")
                if k and v:
                    kv[k] = int(v)
            if "idx" in kv:
                profile_objs[kv["idx"]] = kv
    if profile_objs:
        meta["profile_objects"] = profile_objs
    return meta


def _glb_mesh_name_map(glb_path):
    """Map logical GLB node names (with and without 'p_' prefix) to flat primitive indices."""
    gltf, _ = read_glb(glb_path, mapped=True)
    nodes = gltf.get("nodes") or []
    meshes = gltf.get("meshes") or []
    name_to_idxs = {}
    idx = 0
    for nd in nodes:
        if "mesh" not in nd:
            continue
        raw_name = nd.get("name") or f"node_{idx}"
        clean = raw_name[2:] if raw_name.startswith("p_") else raw_name
        m = meshes[nd["mesh"]]
        for _prim in m.get("primitives") or []:
            name_to_idxs.setdefault(raw_name, []).append(idx)
            if clean != raw_name:
                name_to_idxs.setdefault(clean, []).append(idx)
            idx += 1
    return name_to_idxs


def _build_v2_config(glb_path, render_v2, out_dir, *, tile=None, pass_dir=None):
    """Build AGENT3D_V2_CONFIG text file and record sidecar artifact paths."""
    import numpy as np

    artifact_dir = Path(pass_dir) if pass_dir is not None else Path(out_dir)
    cfg_lines = []
    artifacts = {}
    name_map = _glb_mesh_name_map(glb_path) if render_v2 else {}
    v2 = dict(render_v2 or {})

    def _resolve_idxs(obj_key):
        if isinstance(obj_key, int):
            return [obj_key]
        if obj_key in name_map:
            return name_map[obj_key]
        return [i for k, idxs in name_map.items() if k.startswith(f"{obj_key}__") for i in idxs]

    for name in ("bsdf_layers", "medium_priority"):
        require(isinstance(v2.get(name, {}), dict), f"Expected object mapping for {name}")
    require(isinstance(v2.get("instance_groups", []), list), "Expected list of instance groups")
    valid_ids = {i for group in name_map.values() for i in group}

    def targets(key):
        require(type(key) in (int, str), "Expected primitive index or name")
        ids = _resolve_idxs(key)
        require(ids and (type(key) is not int or key in valid_ids),
                f"Unknown render primitive: {key}")
        return sorted(set(ids))

    grouped = set()
    for group in v2.get("instance_groups", []):
        require(isinstance(group, list) and group, "Expected a list of instance names")
        members = [idx for key in group for idx in targets(key)]
        require(len(set(members)) == len(members) and grouped.isdisjoint(members),
                "A primitive can occur in only one instance group")
        grouped.update(members)
        cfg_lines.append("instance_group " + " ".join(map(str, members)))
    for key, priority in v2.get("medium_priority", {}).items():
        require(type(priority) is int and -(2**31) <= priority < 2**31, "Expected int32 priority")
        for idx in targets(key):
            cfg_lines.append(f"medium_priority {idx} {priority}")
    for key, stack in v2.get("bsdf_layers", {}).items():
        ids = targets(key)
        require(isinstance(stack, list), "Expected ordered list of BSDF layers")
        for layer in stack:
            require(isinstance(layer, dict) and set(layer) <= {
                "type", "coverage", "roughness", "metallic", "ior", "color"
            }, "Invalid BSDF layer fields")
            kind = layer.get("type", "surface")
            require(kind in ("surface", "coat"), "Expected surface or coat")
            color = layer.get("color", [1, 1, 1])
            require(isinstance(color, (list, tuple)) and len(color) == 3, "Expected linear RGB")
            params = [layer.get("coverage", 1), layer.get("roughness", 0.1),
                      layer.get("metallic", 0), *color]
            require(all(type(v) in (float, int) and 0 <= v <= 1 for v in params),
                    "Expected BSDF factors and RGB in [0,1]")
            ior = layer.get("ior", 1.5)
            require(type(ior) in (float, int) and 1 <= ior <= 10, "Expected IOR in [1,10]")
            values = " ".join(map(str, [*params[:3], ior, *color, int(kind == "coat")]))
            for idx in ids:
                cfg_lines.append(f"bsdf_layer {idx} {values}")
    if "adaptive_threshold" in v2:
        thr = float(v2["adaptive_threshold"])
        min_spp = int(v2.get("adaptive_min_spp", 4))
        cfg_lines.append(f"adaptive {thr} {min_spp}")
    if v2.get("checkpoint_in"):
        cfg_lines.append(f"checkpoint_in {Path(v2['checkpoint_in']).resolve()}")
    if v2.get("checkpoint_out"):
        cp_out = Path(v2["checkpoint_out"]).resolve()
        cp_out.parent.mkdir(parents=True, exist_ok=True)
        cfg_lines.append(f"checkpoint_out {cp_out}")
        artifacts["checkpoint_out"] = str(cp_out)
    if tile is not None:
        x0, y0, x1, y1 = tile
        cfg_lines.append(f"tile {int(x0)} {int(y0)} {int(x1)} {int(y1)}")
    for obj_key, mask_val in (v2.get("ray_visibility") or {}).items():
        if isinstance(mask_val, dict):
            bits = (
                (1 if mask_val.get("camera", True) else 0)
                | (2 if mask_val.get("diffuse", True) else 0)
                | (4 if mask_val.get("glossy", True) else 0)
                | (8 if mask_val.get("transmission", True) else 0)
                | (16 if mask_val.get("shadow", True) else 0)
            )
        else:
            bits = int(mask_val)
        for mid in _resolve_idxs(obj_key):
            cfg_lines.append(f"ray_vis {mid} {bits}")
    for obj_key, lmask in (v2.get("light_linking") or {}).items():
        for mid in _resolve_idxs(obj_key):
            cfg_lines.append(f"light_link {mid} {int(lmask)}")
    for obj_key, smask in (v2.get("shadow_linking") or {}).items():
        for mid in _resolve_idxs(obj_key):
            cfg_lines.append(f"shadow_link {mid} {int(smask)}")
    for lidx, profile in (v2.get("ies_profiles") or {}).items():
        if hasattr(profile, "sample"):
            samples = [float(profile.sample(deg)) for deg in range(181)]
        elif isinstance(profile, (list, tuple)) and len(profile) == 181:
            samples = [float(x) for x in profile]
        else:
            from agent3d.path_tracer_v2 import IESProfile

            ies_obj = IESProfile.from_lm63(str(profile))
            samples = [float(ies_obj.sample(deg)) for deg in range(181)]
        cfg_lines.append(f"ies {int(lidx)} " + " ".join(f"{v:.6f}" for v in samples))
    for pt in (v2.get("portals") or []):
        p, u, v = pt["origin"], pt["u"], pt["v"]
        cfg_lines.append(f"portal {p[0]} {p[1]} {p[2]} {u[0]} {u[1]} {u[2]} {v[0]} {v[1]} {v[2]}")
    for obj_key, mb in (v2.get("material_bounces") or {}).items():
        md, mg, mt = int(mb.get("diffuse", 16)), int(mb.get("glossy", 16)), int(mb.get("transmission", 16))
        for mid in _resolve_idxs(obj_key):
            cfg_lines.append(f"mat_bounces {mid} {md} {mg} {mt}")
    if v2.get("shadow_catchers"):
        for obj_key in v2["shadow_catchers"]:
            for mid in _resolve_idxs(obj_key):
                cfg_lines.append(f"shadow_catcher {mid}")
        sc_out = Path(v2.get("shadow_catcher_out") or (artifact_dir / "shadow_catcher.bin")).resolve()
        sc_out.parent.mkdir(parents=True, exist_ok=True)
        cfg_lines.append(f"shadow_catcher_out {sc_out}")
        artifacts["shadow_catcher_out"] = str(sc_out)
    if v2.get("profile"):
        cfg_lines.append("profile 1")
    if v2.get("cryptomatte"):
        cr_out = Path(v2["cryptomatte_out"] if v2.get("cryptomatte_out") else (artifact_dir / "cryptomatte.bin")).resolve()
        cr_out.parent.mkdir(parents=True, exist_ok=True)
        cfg_lines.append(f"cryptomatte_out {cr_out}")
        artifacts["cryptomatte_out"] = str(cr_out)
    if v2.get("aov"):
        av_out = Path(v2["aov_out"] if v2.get("aov_out") else (artifact_dir / "aov.bin")).resolve()
        av_out.parent.mkdir(parents=True, exist_ok=True)
        cfg_lines.append(f"aov_out {av_out}")
        artifacts["aov_out"] = str(av_out)
    if v2.get("deep"):
        dp_out = Path(v2["deep_out"] if v2.get("deep_out") else (artifact_dir / "deep.bin")).resolve()
        dp_out.parent.mkdir(parents=True, exist_ok=True)
        cfg_lines.append(f"deep_out {dp_out}")
        artifacts["deep_out"] = str(dp_out)
    if "hair" in v2:
        from .hair import pack_strands

        names = v2["hair"]
        require(isinstance(names, list) and names, "Expected saved hair names")
        for index, name in enumerate(names):
            binary = Path(out_dir) / f"hair-{index}.bin"
            count = pack_strands(Path(glb_path).parent, name, binary)
            cfg_lines.append(f"hair {count} {binary.resolve()}")
    for c in (v2.get("curves") or []):
        p0, p1 = c["p0"], c["p1"]
        r0, r1 = float(c.get("r0", 0.008)), float(c.get("r1", 0.005))
        col = c.get("color", [0.4, 0.25, 0.15])
        cfg_lines.append(
            f"curve {r0} {p0[0]} {p0[1]} {p0[2]} {r1} {p1[0]} {p1[1]} {p1[2]} {col[0]} {col[1]} {col[2]}"
        )
    for obj_key, delta in (v2.get("motion_blur") or {}).items():
        for mid in _resolve_idxs(obj_key):
            cfg_lines.append(f"motion_blur_delta {mid} {float(delta[0])} {float(delta[1])} {float(delta[2])}")
    for vi, vol in enumerate(v2.get("volumes") or []):
        if "fluid" in vol:
            from .fluid import pack_volume

            target = Path(out_dir) / f"fluid_{vi}.bin"
            cfg_lines.append(pack_volume(Path(glb_path).parent, vol, target))
        elif "vdb_path" in vol:
            from agent3d import openvdb_native

            orig, vs, vox = openvdb_native.read_vdb_float_grid(
                vol["vdb_path"], grid_name=vol.get("grid_name", "density")
            )
            if vox:
                xs = [k[0] for k in vox]
                ys = [k[1] for k in vox]
                zs = [k[2] for k in vox]
                x0, x1 = min(xs), max(xs)
                y0, y1 = min(ys), max(ys)
                z0, z1 = min(zs), max(zs)
                nx, ny, nz = (x1 - x0 + 1), (y1 - y0 + 1), (z1 - z0 + 1)
                grid = np.zeros((nz, ny, nx), dtype=np.float32)
                for (ix, iy, iz), val in vox.items():
                    grid[iz - z0, iy - y0, ix - x0] = float(val)
                bmin = (orig[0] + x0 * vs, orig[1] + y0 * vs, orig[2] + z0 * vs)
                bmax = (orig[0] + (x1 + 1) * vs, orig[1] + (y1 + 1) * vs, orig[2] + (z1 + 1) * vs)
                bin_p = Path(out_dir) / f"vdb_grid_{vi}.bin"
                bin_p.write_bytes(grid.tobytes())
                cfg_lines.append(
                    f"vdb_box {bmin[0]} {bmin[1]} {bmin[2]} {bmax[0]} {bmax[1]} {bmax[2]} "
                    f"{nx} {ny} {nz} {float(vol.get('sigma_t', 1.5))} {float(vol.get('albedo', 0.85))} "
                    f"{float(vol.get('g', 0.0))} {bin_p.resolve()}"
                )
    if not cfg_lines:
        return None, artifacts
    cfg_path = Path(out_dir) / "v2_config.txt"
    cfg_path.write_text("\n".join(cfg_lines) + "\n", encoding="utf-8")
    return cfg_path, artifacts


def _run_native_subprocess(args, packed_path, timeout, env, render_control=None):
    import signal
    import time

    # Each tile needs an independent file offset. Draining both pipes during
    # execution also prevents large frames blocking a cancellable worker.
    with packed_path.open("rb") as stream, subprocess.Popen(
        args, stdin=stream, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env,
    ) as proc:
        deadline = time.monotonic() + timeout
        paused = False
        try:
            while True:
                if getattr(render_control, "cancelled", False):
                    raise RuntimeError("Render cancelled via RenderControl")
                want_pause = bool(getattr(render_control, "paused", False))
                if want_pause != paused and hasattr(signal, "SIGSTOP"):
                    proc.send_signal(signal.SIGSTOP if want_pause else signal.SIGCONT)
                    paused = want_pause
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise subprocess.TimeoutExpired(args, timeout)
                try:
                    out, err = proc.communicate(timeout=min(remaining, 0.05) if render_control else remaining)
                    return proc.returncode, out, err
                except subprocess.TimeoutExpired:
                    if render_control is None:
                        raise
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()


def _device_env(v2, vulkan, height):
    devices = v2.get("gpu_devices")
    env = dict(os.environ)
    if "gpu_devices" in v2:
        require(vulkan and isinstance(devices, list) and 1 <= len(devices) <= height
                and all(type(d) is int and 0 <= d < 2**32 for d in devices)
                and len(set(devices)) == len(devices), "Expected distinct Vulkan GPU indices")
        env["AGENT3D_GPU_INDEX"] = str(devices[0])
    if vulkan:
        require(not (set(v2) & {"volumes", "hair", "out_of_core", "bsdf_layers", "medium_priority", "instance_groups"}),
                "Volumes, hair, paging, BSDF layers, instance groups and medium priorities require CPU")
    if "vram_budget_mb" in v2:
        mb = v2["vram_budget_mb"]
        require(vulkan and type(mb) is int and 0 < mb <= 2**30, "Expected positive Vulkan budget in MiB")
        env["AGENT3D_VRAM_MB"] = str(mb)
    require(type(v2.get("out_of_core", False)) is bool, "Expected out_of_core boolean")
    if v2.get("out_of_core"):
        require(sys.platform.startswith("linux"), "File-backed scene paging requires Linux")
        threshold = v2.get("page_threshold_bytes", 1048576)
        require(type(threshold) is int and 0 < threshold <= 2**63-1, "Invalid paging threshold")
        env["AGENT3D_PAGE_BYTES"] = str(threshold)
        # /tmp is often tmpfs. Keep paging files on the user cache filesystem.
        paging_dir = cache_dir("agent3d") / "paging"
        paging_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        env["AGENT3D_PAGE_DIR"] = str(paging_dir)
    return env


def render_native(
    path,
    doc,
    out,
    width,
    height,
    spp,
    camera,
    timeout,
    *,
    vulkan=False,
    transparent=False,
    render_v2=None,
    render_control=None,
):
    from concurrent.futures import ThreadPoolExecutor

    render = (doc.get("scene") or {}).get("render", {})
    config = _agx_config(render)
    binary = _executable(ocio=config is not None, vulkan=vulkan)
    args = [str(binary), str(width), str(height), str(spp)]
    if config:
        contrast = render["look"].partition(" - ")[2].strip().title()
        args.extend([str(config), f"AgX - {contrast}"])

    v2 = dict(render_v2 or {})
    base_env = _device_env(v2, vulkan, height)
    devices = v2.get("gpu_devices", [])
    workers = max(1, len(devices)) if vulkan else max(1, int(v2.get("workers", 1)))
    mode = "RGBA" if transparent else "RGB"
    channels = 4 if transparent else 3
    extra_meta = {}

    with tempfile.TemporaryDirectory(dir=base_env.get("AGENT3D_PAGE_DIR")) as work:
        packed_path = Path(work) / "scene.bin"
        with packed_path.open("wb") as stream:
            _write_scene(stream, path, doc, camera, transparent=transparent)

        if workers >= 2 and (vulkan or height >= workers * 4):
            # Overlap Vulkan strips so denoisers can sample across internal edges.
            rows_per = height // workers
            tiles = []
            for wi in range(workers):
                y0 = wi * rows_per
                y1 = height if wi == workers - 1 else (wi + 1) * rows_per
                tiles.append((0, y0, width, y1))

            def _render_tile(t_idx_rect):
                ti, core = t_idx_rect
                margin = min(32, rows_per // 4) if vulkan else 0
                rect = (0, max(0, core[1] - margin), width, min(height, core[3] + margin))
                with tempfile.TemporaryDirectory() as tdir:
                    tile_v2 = {} if vulkan else {k: v for k, v in v2.items() if k not in ("workers", "checkpoint_in", "checkpoint_out")}
                    cfg_p, _arts = _build_v2_config(path, tile_v2, tdir, tile=rect)
                    env = base_env.copy()
                    if vulkan:
                        env["AGENT3D_GPU_INDEX"] = str(devices[ti])
                    if cfg_p is not None:
                        env["AGENT3D_V2_CONFIG"] = str(cfg_p)
                    rc, stdout_b, stderr_b = _run_native_subprocess(args, packed_path, timeout, env, render_control=render_control)
                    if rc:
                        raise RuntimeError(stderr_b.decode(errors="replace")[-800:] or f"Agent3D tile {ti} failed")
                    tw, th = rect[2] - rect[0], rect[3] - rect[1]
                    require(len(stdout_b) == tw * th * channels, "Incorrect tile byte count")
                    meta = gpu_metadata(stderr_b) if vulkan else _parse_v2_stderr(stderr_b)
                    tile_image = Image.frombytes(mode, (tw, th), stdout_b)
                    if rect != core:
                        tile_image = tile_image.crop((0, core[1] - rect[1], width, core[3] - rect[1]))
                    return core, tile_image, meta

            stitched = Image.new(mode, (width, height))
            with ThreadPoolExecutor(max_workers=workers) as ex:
                results = list(ex.map(_render_tile, enumerate(tiles)))
            for rect, tile_img, tmeta in results:
                stitched.paste(tile_img, (rect[0], rect[1]))
                if "adaptive" in tmeta:
                    extra_meta.setdefault("tile_adaptive", []).append(tmeta["adaptive"])
            if vulkan:
                ids = [meta.get("device_uuid") for _, _, meta in results]
                require(all(ids) and len(set(ids)) == workers, "Expected distinct physical Vulkan devices")
                extra_meta["gpu_tiles"] = [dict(meta, index=d, rect=rect)
                                           for d, (rect, _, meta) in zip(devices, results)]
            stitched.save(out, format="PNG")
            extra_meta["workers"] = workers
            extra_meta["tiles_rendered"] = len(tiles)
            return {
                "file": str(out),
                "size": f"{width}x{height}",
                "spp": spp,
                "bytes": out.stat().st_size,
                "engine": "agent3d_gpu" if vulkan else "agent3d",
                **extra_meta,
            }

        # Single-pass native render (with optional V2Config sidecar)
        pass_dir = Path(out).parent / f"{Path(out).stem}_passes"
        with tempfile.TemporaryDirectory() as tdir:
            cfg_path, artifacts = _build_v2_config(path, v2, tdir, pass_dir=pass_dir) if (v2 and not vulkan) else (None, {})
            env = base_env.copy()
            if cfg_path is not None:
                env["AGENT3D_V2_CONFIG"] = str(cfg_path)
            rc, stdout_b, stderr_b = _run_native_subprocess(args, packed_path, timeout, env, render_control=render_control)
            if rc:
                raise RuntimeError(stderr_b.decode(errors="replace")[-800:] or "Agent3D render failed")
            if vulkan:
                extra_meta.update(gpu_metadata(stderr_b))
            else:
                extra_meta.update(_parse_v2_stderr(stderr_b))
            if artifacts:
                extra_meta["artifacts"] = artifacts
            expected_len = width * height * channels
            if len(stdout_b) != expected_len:
                raise RuntimeError(f"Unexpected render buffer size: got {len(stdout_b)}, expected {expected_len}")
            image = Image.frombytes(mode, (width, height), stdout_b)
            image.save(out, format="PNG")

    # Optional Light Groups pass rendering (14.05)
    if v2.get("light_groups") and not vulkan:
        lg_dir = Path(out).parent / f"{Path(out).stem}_light_groups"
        lg_dir.mkdir(parents=True, exist_ok=True)
        lg_outs = {}
        name_map = _glb_mesh_name_map(path)
        all_mids = sorted({mid for idxs in name_map.values() for mid in idxs})
        for gname, lidxs in v2["light_groups"].items():
            gmask = 0
            for li in lidxs:
                gmask |= 1 << int(li)
            gv2 = dict(v2)
            gv2.pop("light_groups", None)
            gv2["light_linking"] = {mid: gmask for mid in all_mids}
            g_out = lg_dir / f"{gname}.png"
            render_native(path, doc, g_out, width, height, spp, camera, timeout, transparent=transparent, render_v2=gv2)
            lg_outs[gname] = str(g_out)
        extra_meta["light_groups"] = lg_outs

    # Optional View Layers rendering (14.28)
    if v2.get("view_layers") and not vulkan:
        vl_dir = Path(out).parent / f"{Path(out).stem}_view_layers"
        vl_dir.mkdir(parents=True, exist_ok=True)
        vl_outs = {}
        name_map = _glb_mesh_name_map(path)
        for vname, include_names in v2["view_layers"].items():
            inc = set(include_names)
            vis = {}
            for k in name_map:
                vis[k] = 31 if (k in inc or k.split("__")[0] in inc) else 0
            vv2 = dict(v2)
            vv2.pop("view_layers", None)
            vv2["ray_visibility"] = vis
            v_out = vl_dir / f"{vname}.png"
            render_native(path, doc, v_out, width, height, spp, camera, timeout, transparent=transparent, render_v2=vv2)
            vl_outs[vname] = str(v_out)
        extra_meta["view_layers"] = vl_outs

    return {
        "file": str(out),
        "size": f"{width}x{height}",
        "spp": spp,
        "bytes": out.stat().st_size,
        "engine": "agent3d_gpu" if vulkan else "agent3d",
        **extra_meta,
    }
