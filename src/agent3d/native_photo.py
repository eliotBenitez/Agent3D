"""Pack Studio's static GLB primitives for the Agent3D CPU path tracer."""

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


def _executable():
    source = Path(__file__).with_suffix(".cpp")
    key = hashlib.sha256(source.read_bytes()).hexdigest()[:20]
    cache = cache_dir("agent3d")
    if sys.platform == "win32":
        cache.mkdir(parents=True, exist_ok=True)
    else:
        cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    suffix = ".exe" if sys.platform == "win32" else ""
    target = cache / f"photo-{key}{suffix}"
    if target.is_file():
        return target
    with tempfile.TemporaryDirectory(dir=cache) as td:
        binary = Path(td) / f"photo{suffix}"
        cmd, deps = _compile_command(source, binary)
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=90,
            check=False,
        )
        if proc.returncode:
            raise RuntimeError(f"{deps}\n{proc.stderr[:800]}")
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
        if (
            data[pos] == 2
            and data[pos + 1] == 2
            and ((data[pos + 2] << 8) | data[pos + 3]) == w
        ):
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
                        require(cnt > 0 and x + cnt <= w and pos + cnt <= len(data), f"Bad HDR literal in {path.name}")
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


def _write_scene(stream, path, doc, camera):
    scene = doc["scene"]
    num, vec = make_resolvers(doc.get("params", {}))
    validate_scene_cfg(scene, num, vec)
    if camera is not None:
        validate_scene_cfg({"camera": camera}, num, vec)
    cam = camera or scene.get("camera")
    require(cam and not cam.get("ortho"), "Agent3D photo requires a perspective camera")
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
    look_key = str(render.get("look", "")).strip().lower()
    look_contrast, look_saturation = _AGX_LOOKS.get(look_key, (1.0, 1.0))
    volume_bounces = int(render["volume_bounces"]) if "volume_bounces" in render else -1
    stream.write(struct.pack("<Iffi", tonemap_id, look_contrast, look_saturation, volume_bounces))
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
    for light in lights:
        require(light["kind"] in ("area", "point"), "Agent3D photo supports area and point lights")
        require("at" in light, "Light requires 'at' position")
        floats(
            14,
            *vec(light["at"], 3),
            *vec(light.get("look", [0] * 3), 3),
            *_linear(light.get("color", "#ffffff")),
            light.get("power", 100),
            num(light.get("size", 0.1)),
            float(light["kind"] == "area"),
            float(light.get("visible_glossy", True)),
            float(light.get("visible_transmission", True)),
        )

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

    model, data = read_glb(path)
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
        (matrices[i], prim)
        for i, node in enumerate(model["nodes"])
        if "mesh" in node
        for prim in model["meshes"][node["mesh"]]["primitives"]
    ]
    require(primitives, "No mesh to render")
    integer(len(primitives))
    for matrix, prim in primitives:
        require(prim.get("mode", 4) == 4, "Expected triangle mesh")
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
        for slot in (
            pbr.get("baseColorTexture"),
            mat.get("normalTexture"),
            pbr.get("metallicRoughnessTexture"),
            mat.get("occlusionTexture"),
        ):
            texture(slot)
        attr = prim["attributes"]
        require("POSITION" in attr, "GLB primitive missing POSITION")
        pos = array(attr["POSITION"], "VEC3")
        count = len(pos) // 12
        integer(count)
        stream.write(pos)
        for name, shape in (("NORMAL", "VEC3"), ("TEXCOORD_0", "VEC2")):
            integer(int(name in attr))
            if name in attr:
                stream.write(array(attr[name], shape, count))
        require("indices" in prim, "Expected indexed GLB primitive")
        indices = array(prim["indices"], "SCALAR")
        n = model["accessors"][prim["indices"]]["count"]
        require(n % 3 == 0, "Invalid triangle count")
        integer(n // 3)
        integer(len(indices) // n)
        stream.write(indices)


def render_native(path, doc, out, width, height, spp, camera, timeout):
    binary = _executable()
    with tempfile.TemporaryFile() as stream:
        _write_scene(stream, path, doc, camera)
        stream.seek(0)
        result = subprocess.run(
            [str(binary), str(width), str(height), str(spp)],
            stdin=stream,
            capture_output=True,
            timeout=timeout,
            check=False,
        )
    if result.returncode:
        raise RuntimeError(result.stderr.decode(errors="replace")[-800:] or "Agent3D render failed")
    image = Image.frombytes("RGB", (width, height), result.stdout)
    image.save(out, format="PNG")
    return {
        "file": str(out),
        "size": f"{width}x{height}",
        "spp": spp,
        "bytes": out.stat().st_size,
        "engine": "agent3d",
    }
