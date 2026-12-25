"""PBR materials, procedural shaders, fur, scene lighting, and path-traced photo renderer."""

import os
import re
import subprocess
from copy import deepcopy
from pathlib import Path

from agent3d.desk import WORK, require
from agent3d.platform_utils import resolve_bob

SHADERS = (
    "checker",
    "noise",
    "marble",
    "wood",
    "gradient",
    "brick",
    "voronoi",
    "wave",
    "stripes",
    "alpine",
    "windows",
    "ripple",
)
LIGHT_KINDS = ("area", "point", "spot", "sun")
TONEMAPS = ("aces", "filmic", "agx", "none")
WORLD_ENVIRONMENTS = {"misty_pines": "misty_pines.jpg"}

MATERIAL_PRESETS = {
    "steel": {"color": "#a8b8cb", "metallic": 0.9, "roughness": 0.28},
    "brushed_steel": {
        "color": "#b4c0ce",
        "metallic": 0.92,
        "roughness": 0.34,
        "aniso": 0.7,
    },
    "chrome": {"color": "#e6edf5", "metallic": 1.0, "roughness": 0.06},
    "gold": {"color": "#d4af37", "metallic": 0.98, "roughness": 0.18},
    "brass": {"color": "#c9a34d", "metallic": 0.92, "roughness": 0.26},
    "copper": {"color": "#bf7345", "metallic": 0.95, "roughness": 0.24},
    "glass": {
        "color": "#9ed8f0",
        "metallic": 0.0,
        "roughness": 0.04,
        "transmission": 0.92,
        "ior": 1.5,
    },
    "water": {
        "color": "#3d95b5",
        "metallic": 0.0,
        "roughness": 0.03,
        "transmission": 0.9,
        "ior": 1.33,
        "shader": "ripple",
        "scale": 3.0,
        "bump": 6.0,
    },
    "ceramic": {
        "color": "#f4ece0",
        "metallic": 0.0,
        "roughness": 0.18,
        "clearcoat": 0.65,
        "subsurface": 0.15,
    },
    "plastic": {
        "color": "#3b82f6",
        "metallic": 0.0,
        "roughness": 0.35,
        "clearcoat": 0.2,
    },
    "rubber": {"color": "#23272c", "metallic": 0.0, "roughness": 0.85},
    "wood": {
        "color": "#a67546",
        "color2": "#6b4423",
        "metallic": 0.0,
        "roughness": 0.52,
        "shader": "wood",
        "scale": 3.0,
        "bump": 0.25,
    },
    "walnut": {
        "color": "#6e472b",
        "color2": "#3a2110",
        "metallic": 0.0,
        "roughness": 0.42,
        "shader": "wood",
        "scale": 4.0,
        "bump": 0.3,
        "clearcoat": 0.15,
    },
    "marble": {
        "color": "#e8e6e1",
        "color2": "#6a7078",
        "metallic": 0.0,
        "roughness": 0.16,
        "shader": "marble",
        "scale": 2.5,
        "clearcoat": 0.35,
    },
    "concrete": {
        "color": "#8f9499",
        "color2": "#64696e",
        "metallic": 0.0,
        "roughness": 0.88,
        "shader": "noise",
        "scale": 5.0,
        "bump": 0.35,
        "dirt": 0.25,
    },
    "fabric": {
        "color": "#5f7388",
        "metallic": 0.0,
        "roughness": 0.92,
        "sheen": 0.65,
    },
    "leather": {
        "color": "#5b3a29",
        "metallic": 0.0,
        "roughness": 0.55,
        "clearcoat": 0.15,
        "wear": 0.2,
    },
    "brick": {
        "color": "#9c4a38",
        "color2": "#b8b0a6",
        "metallic": 0.0,
        "roughness": 0.86,
        "shader": "brick",
        "scale": 9.0,
        "bump": 0.5,
    },
    "clay": {
        "color": "#c47d5a",
        "metallic": 0.0,
        "roughness": 0.78,
        "subsurface": 0.1,
    },
    "neon": {
        "color": "#ff5733",
        "metallic": 0.0,
        "roughness": 0.2,
        "emissive": "#ff4020",
        "emission": 2.5,
    },
    "anodized_black": {
        "color": "#1f242b",
        "metallic": 0.88,
        "roughness": 0.32,
        "aniso": 0.45,
    },
    "titanium": {
        "color": "#9ca3ad",
        "metallic": 0.94,
        "roughness": 0.26,
        "aniso": 0.55,
    },
    "frosted_glass": {
        "color": "#d7e8f2",
        "metallic": 0.0,
        "roughness": 0.38,
        "transmission": 0.78,
        "ior": 1.48,
    },
    "carbon_fiber": {
        "color": "#1e2024",
        "color2": "#343940",
        "metallic": 0.25,
        "roughness": 0.28,
        "shader": "checker",
        "scale": 16.0,
        "bump": 0.15,
        "clearcoat": 0.65,
    },
    "matte_plastic": {
        "color": "#4f6478",
        "metallic": 0.0,
        "roughness": 0.72,
    },
    "velvet": {
        "color": "#5d2b4f",
        "metallic": 0.0,
        "roughness": 0.95,
        "sheen": 0.9,
    },
    "terracotta": {
        "color": "#c66a4b",
        "color2": "#9d4f37",
        "metallic": 0.0,
        "roughness": 0.82,
        "shader": "noise",
        "scale": 6.0,
        "bump": 0.22,
        "subsurface": 0.08,
    },
    "obsidian": {
        "color": "#12141a",
        "metallic": 0.08,
        "roughness": 0.07,
        "clearcoat": 0.95,
    },
    "emissive_cyan": {
        "color": "#1fe4ff",
        "metallic": 0.0,
        "roughness": 0.18,
        "emissive": "#14d8ff",
        "emission": 3.0,
    },
}

SCENE_PRESETS = {
    "studio": {
        "world": {"top": "#2f3844", "horizon": "#525e6e", "bottom": "#1e232a", "strength": 0.9},
        "lights": [
            {"kind": "area", "at": [-1.8, -2.0, 2.5], "look": [0, 0, 0.2], "power": 240, "size": 1.4, "color": "#fff5e6"},
            {"kind": "area", "at": [2.2, 1.4, 1.8], "look": [0, 0, 0.2], "power": 120, "size": 1.2, "color": "#dbeeff"},
        ],
        "render": {"photo": False, "tonemap": "aces", "spp": 32},
    },
    "daylight": {
        "world": {"physical": 2.0, "sun": [1.0, -0.9, 0.8], "fog": 0.002, "fog_height": 12.0},
        "lights": [],
        "render": {"photo": False, "tonemap": "agx", "spp": 32},
    },
    "sunset": {
        "world": {"physical": 4.5, "sun": [-1.2, 0.7, 0.18], "fog": 0.006, "fog_height": 8.0},
        "lights": [
            {"kind": "area", "at": [1.6, -1.8, 1.2], "look": [0, 0, 0.2], "power": 90, "size": 1.0, "color": "#ffcca0"},
        ],
        "render": {"photo": False, "tonemap": "filmic", "spp": 32},
    },
    "night": {
        "world": {"top": "#090d16", "horizon": "#172034", "bottom": "#05070c", "strength": 0.45},
        "lights": [
            {"kind": "spot", "at": [-1.6, -1.9, 2.2], "look": [0, 0, 0.2], "power": 300, "angle": 42, "blend": 0.35, "color": "#ffe2bd"},
            {"kind": "point", "at": [1.4, 1.2, 1.1], "power": 65, "color": "#7bb6ff"},
        ],
        "render": {"photo": False, "tonemap": "aces", "bloom": 0.35, "spp": 32},
    },
    "dramatic": {
        "world": {"color": "#111318", "strength": 0.22},
        "lights": [
            {"kind": "area", "at": [-2.2, -1.0, 2.0], "look": [0, 0, 0.2], "power": 360, "size": 0.7, "color": "#fff0dc"},
            {"kind": "area", "at": [2.0, 1.5, 0.9], "look": [0, 0, 0.2], "power": 110, "size": 0.8, "color": "#8cc6ff"},
        ],
        "render": {"photo": False, "tonemap": "agx", "bloom": 0.25, "lens": 0.2, "spp": 32},
    },
    "product_white": {
        "world": {"top": "#f4f6f9", "horizon": "#eef1f5", "bottom": "#e2e6ec", "strength": 1.15},
        "lights": [
            {"kind": "area", "at": [-1.8, -1.6, 2.6], "look": [0, 0, 0.15], "power": 280, "size": 1.8, "color": "#ffffff"},
            {"kind": "area", "at": [2.0, 1.2, 2.0], "look": [0, 0, 0.15], "power": 150, "size": 1.6, "color": "#f4f8ff"},
        ],
        "render": {"photo": False, "tonemap": "aces", "spp": 32},
    },
    "cyberpunk": {
        "world": {"top": "#0b0618", "horizon": "#1f0e36", "bottom": "#06040d", "strength": 0.35},
        "lights": [
            {"kind": "area", "at": [-2.0, -1.4, 1.8], "look": [0, 0, 0.2], "power": 260, "size": 0.9, "color": "#00e5ff"},
            {"kind": "area", "at": [2.0, 1.4, 1.4], "look": [0, 0, 0.2], "power": 240, "size": 0.9, "color": "#ff2ec4"},
        ],
        "render": {"photo": False, "tonemap": "agx", "bloom": 0.45, "spp": 32},
    },
    "gallery": {
        "world": {"top": "#d8d5ce", "horizon": "#e7e4de", "bottom": "#bcb8af", "strength": 0.72},
        "lights": [
            {"kind": "spot", "at": [-1.2, -1.8, 2.8], "look": [0, 0, 0.15], "power": 320, "angle": 38, "blend": 0.4, "color": "#fff4e2"},
            {"kind": "area", "at": [2.2, 1.6, 1.8], "look": [0, 0, 0.15], "power": 85, "size": 1.5, "color": "#eef4ff"},
        ],
        "render": {"photo": False, "tonemap": "filmic", "spp": 32},
    },
}


def list_presets():
    """Return structured catalogs of PBR material and studio lighting presets."""
    return {
        "materials": deepcopy(MATERIAL_PRESETS),
        "scenes": deepcopy(SCENE_PRESETS),
    }

_HEX_RE = re.compile(r"^#[0-9a-fA-F]{6}$")
_UNIT_FIELDS = (
    "metallic",
    "roughness",
    "transmission",
    "clearcoat",
    "sheen",
    "subsurface",
    "wear",
    "dirt",
    "grime",
    "aniso",
    "alpha",
)
_COLOR_FIELDS = ("color", "color2", "emissive")
_ALLOWED_MAT_FIELDS = (
    set(_UNIT_FIELDS)
    | set(_COLOR_FIELDS)
    | {"preset", "ior", "emission", "shader", "scale", "bump", "round", "fur"}
)


def _check_hex(val, label="color"):
    require(isinstance(val, str) and bool(_HEX_RE.fullmatch(val)), f"Expected #RRGGBB for {label}")
    return val


def resolve_material(item, num_fn):
    """Merge preset defaults, legacy color/metallic, and explicit material dict."""
    raw_mat = item.get("material")
    if raw_mat is not None:
        require(isinstance(raw_mat, dict), "Expected material object")
        require(set(raw_mat) <= _ALLOWED_MAT_FIELDS, "Unknown material field")
    else:
        raw_mat = {}

    merged = {}
    preset = raw_mat.get("preset")
    if preset is not None:
        require(preset in MATERIAL_PRESETS, f"Unknown material preset: {preset}")
        merged.update(MATERIAL_PRESETS[preset])

    # Top-level legacy color/metallic override preset only when not overridden inside material dict.
    if "color" in item and "color" not in raw_mat and preset is None:
        merged["color"] = item["color"]
    if "metallic" in item and "metallic" not in raw_mat and preset is None:
        merged["metallic"] = item["metallic"]

    for k, v in raw_mat.items():
        if k == "preset":
            continue
        if v is None:
            merged.pop(k, None)
        else:
            merged[k] = v

    merged.setdefault("color", "#ce853c")
    merged.setdefault("metallic", 0)
    merged.setdefault("roughness", 0.36)

    for cf in _COLOR_FIELDS:
        if cf in merged:
            _check_hex(merged[cf], cf)
    for uf in _UNIT_FIELDS:
        if uf in merged:
            v = num_fn(merged[uf])
            require(0.0 <= v <= 1.0, f"Invalid {uf}: expected 0..1")
            merged[uf] = v
    if "ior" in merged:
        v = num_fn(merged["ior"])
        require(1.0 <= v <= 3.0, "Invalid ior: expected 1..3")
        merged["ior"] = v
    if "emission" in merged:
        v = num_fn(merged["emission"])
        require(0.0 <= v <= 100.0, "Invalid emission: expected 0..100")
        merged["emission"] = v
    if "shader" in merged:
        require(merged["shader"] in SHADERS, f"Unknown shader: {merged['shader']}")
    if "scale" in merged:
        v = num_fn(merged["scale"])
        require(0.0 < v <= 500.0, "Invalid shader scale")
        merged["scale"] = v
    if "bump" in merged:
        v = num_fn(merged["bump"])
        require(0.0 <= v <= 20.0, "Invalid bump strength")
        merged["bump"] = v
    if "round" in merged:
        v = num_fn(merged["round"])
        require(0.0 <= v <= 0.1, "Invalid edge round radius")
        merged["round"] = v
    if "fur" in merged:
        fur = merged["fur"]
        require(isinstance(fur, dict), "Expected fur object")
        require(
            set(fur) <= {"length", "density", "thick", "lift", "clump", "curl", "color", "tip"},
            "Unknown fur field",
        )
        if "length" in fur:
            require(0.002 <= num_fn(fur["length"]) <= 0.5, "Invalid fur length")
        if "density" in fur:
            require(0.05 <= num_fn(fur["density"]) <= 10.0, "Invalid fur density")
        if "thick" in fur:
            require(0.0005 <= num_fn(fur["thick"]) <= 0.05, "Invalid fur thick")
        for fk in ("lift", "clump", "curl"):
            if fk in fur:
                require(0.0 <= num_fn(fur[fk]) <= 1.0, f"Invalid fur {fk}")
        for fc in ("color", "tip"):
            if fc in fur:
                _check_hex(fur[fc], f"fur.{fc}")
    return merged


def emit_material(name, item, num_fn):
    """Return (mat_expr, fur_expr, color_hex, metallic_float) for Bob-Pipe."""
    m = resolve_material(item, num_fn)
    parts = [
        f'"m_{name}"',
        f'color="{m["color"]}"',
        f'metallic={m["metallic"]}',
        f'roughness={m["roughness"]}',
    ]
    for key in (
        "color2",
        "emissive",
        "shader",
    ):
        if key in m:
            parts.append(f'{key}="{m[key]}"')
    for key in (
        "transmission",
        "ior",
        "clearcoat",
        "sheen",
        "subsurface",
        "emission",
        "alpha",
        "scale",
        "bump",
        "wear",
        "dirt",
        "grime",
        "aniso",
        "round",
    ):
        if key in m:
            parts.append(f"{key}={m[key]}")
    mat_expr = f"mat({','.join(parts)})"
    fur_expr = ""
    if "fur" in m:
        f = m["fur"]
        f_parts = []
        for k in ("length", "density", "thick", "lift", "clump", "curl"):
            if k in f:
                f_parts.append(f"{k}={num_fn(f[k])}")
        for k in ("color", "tip"):
            if k in f:
                f_parts.append(f'{k}="{f[k]}"')
        fur_expr = f"fur({','.join(f_parts)})"
    return mat_expr, fur_expr, m["color"], m["metallic"]


def validate_scene_cfg(scene_cfg, num_fn, vec_fn):
    """Validate optional top-level scene lighting/world/camera/render configuration."""
    if scene_cfg is None:
        return
    require(isinstance(scene_cfg, dict), "Expected scene object")
    require(
        set(scene_cfg) <= {"lights", "world", "camera", "camera_track", "ground", "render"},
        "Unknown scene field",
    )
    if "lights" in scene_cfg:
        lights = scene_cfg["lights"]
        require(isinstance(lights, list) and len(lights) <= 16, "Expected up to 16 lights")
        for lt in lights:
            require(isinstance(lt, dict), "Expected light object")
            require(
                set(lt)
                <= {
                    "kind",
                    "at",
                    "look",
                    "dir",
                    "color",
                    "power",
                    "size",
                    "angle",
                    "blend",
                    "visible_glossy",
                    "visible_transmission",
                },
                "Unknown light field",
            )
            require(lt.get("kind") in LIGHT_KINDS, f"Unknown light kind: {lt.get('kind')}")
            if "at" in lt:
                vec_fn(lt["at"], 3)
            if "look" in lt:
                vec_fn(lt["look"], 3)
            if "dir" in lt:
                vec_fn(lt["dir"], 3)
            if "color" in lt:
                _check_hex(lt["color"], "light.color")
            if "power" in lt:
                pv = lt["power"]
                require(type(pv) in (int, float) and 0.1 <= pv <= 50000, "Light power out of range")
            if "size" in lt:
                require(0.05 <= num_fn(lt["size"]) <= 50, "Light size out of range")
            if "angle" in lt:
                require(5 <= num_fn(lt["angle"]) <= 175, "Spot angle out of range")
            if "blend" in lt:
                require(0 <= num_fn(lt["blend"]) <= 1, "Spot blend out of range")
            for vis_key in ("visible_glossy", "visible_transmission"):
                if vis_key in lt:
                    require(isinstance(lt[vis_key], bool), f"Expected boolean light.{vis_key}")
    if "world" in scene_cfg:
        w = scene_cfg["world"]
        require(isinstance(w, dict), "Expected world object")
        require(
            set(w)
            <= {"physical", "sun", "sun_strength", "top", "horizon", "bottom", "color", "strength", "fog", "fog_height", "mist", "environment"},
            "Unknown world field",
        )
        if "environment" in w:
            require(w["environment"] in WORLD_ENVIRONMENTS, "Unknown world environment")
        if "mist" in w:
            mist = w["mist"]
            require(isinstance(mist, dict), "Expected world.mist object")
            require(
                set(mist) <= {"density", "color", "anisotropy", "center", "size"},
                "Unknown world.mist field",
            )
            if "density" in mist:
                require(0.0 <= num_fn(mist["density"]) <= 0.2, "Invalid mist density")
            if "color" in mist:
                _check_hex(mist["color"], "world.mist.color")
            if "anisotropy" in mist:
                require(-0.9 <= num_fn(mist["anisotropy"]) <= 0.9, "Invalid mist anisotropy")
            if "center" in mist:
                vec_fn(mist["center"], 3)
            if "size" in mist:
                sz = vec_fn(mist["size"], 3)
                require(all(v > 0 for v in sz), "mist size must be positive")
        if "physical" in w:
            require(1.0 <= num_fn(w["physical"]) <= 10.0, "World physical haze must be 1..10")
        if "sun" in w:
            vec_fn(w["sun"], 3)
        if "sun_strength" in w:
            require(0.0 <= num_fn(w["sun_strength"]) <= 20.0, "Invalid sun_strength")
        for ck in ("top", "horizon", "bottom", "color"):
            if ck in w:
                _check_hex(w[ck], f"world.{ck}")
        if "strength" in w:
            require(0.0 <= num_fn(w["strength"]) <= 10.0, "Invalid world strength")
        if "fog" in w:
            require(0.0 <= num_fn(w["fog"]) <= 1.0, "Invalid world fog")
        if "fog_height" in w:
            require(0.1 <= num_fn(w["fog_height"]) <= 200.0, "Invalid fog_height")
    if "camera" in scene_cfg:
        cam = scene_cfg["camera"]
        require(isinstance(cam, dict), "Expected camera object")
        require(
            set(cam) <= {"at", "look", "fov", "aperture", "focus", "ortho", "ortho_scale",
                         "shift_x", "shift_y", "exposure_bias"},
            "Unknown camera field",
        )
        vec_fn(cam.get("at"), 3)
        vec_fn(cam.get("look"), 3)
        if "fov" in cam:
            require(10 <= num_fn(cam["fov"]) <= 120, "Camera fov out of range 10..120")
        if "aperture" in cam:
            require(0 <= num_fn(cam["aperture"]) <= 0.2, "Camera aperture out of range")
        if "focus" in cam:
            require(0.05 <= num_fn(cam["focus"]) <= 100, "Camera focus out of range")
        if "exposure_bias" in cam:
            require(-6 <= num_fn(cam["exposure_bias"]) <= 6, "Camera exposure bias out of range")
        if "ortho" in cam:
            require(isinstance(cam["ortho"], bool), "Expected boolean camera.ortho")
        if "ortho_scale" in cam:
            require(0.1 <= num_fn(cam["ortho_scale"]) <= 100, "Camera ortho_scale out of range")
        if "shift_x" in cam:
            require(-0.5 <= num_fn(cam["shift_x"]) <= 0.5, "Camera shift_x out of range")
        if "shift_y" in cam:
            require(-0.5 <= num_fn(cam["shift_y"]) <= 0.5, "Camera shift_y out of range")
    if "camera_track" in scene_cfg:
        track = scene_cfg["camera_track"]
        require(isinstance(track, list) and 2 <= len(track) <= 64, "Expected 2..64 camera_track keys")
        prev_t = -1.0
        for kp in track:
            require(isinstance(kp, dict), "Expected camera_track keyframe object")
            require(
                set(kp) <= {"t", "at", "look", "fov", "ortho_scale", "shift_x", "shift_y", "aperture", "focus"},
                "Unknown camera_track field",
            )
            t = num_fn(kp.get("t"))
            require(t >= 0 and t >= prev_t, "camera_track times must be non-negative and non-decreasing")
            prev_t = t
            vec_fn(kp.get("at"), 3)
            vec_fn(kp.get("look"), 3)
            if "fov" in kp:
                require(10 <= num_fn(kp["fov"]) <= 120, "Camera fov out of range 10..120")
            if "ortho_scale" in kp:
                require(0.1 <= num_fn(kp["ortho_scale"]) <= 100, "Camera ortho_scale out of range")
            if "shift_x" in kp:
                require(-0.5 <= num_fn(kp["shift_x"]) <= 0.5, "Camera shift_x out of range")
            if "shift_y" in kp:
                require(-0.5 <= num_fn(kp["shift_y"]) <= 0.5, "Camera shift_y out of range")
            if "aperture" in kp:
                require(0 <= num_fn(kp["aperture"]) <= 0.2, "Camera aperture out of range")
            if "focus" in kp:
                require(0.05 <= num_fn(kp["focus"]) <= 100, "Camera focus out of range")
    if "ground" in scene_cfg:
        gr = scene_cfg["ground"]
        if not isinstance(gr, bool):
            require(isinstance(gr, dict) and set(gr) <= {"color", "roughness", "shader"}, "Invalid ground config")
            if "color" in gr:
                _check_hex(gr["color"], "ground.color")
            if "roughness" in gr:
                require(0 <= num_fn(gr["roughness"]) <= 1, "Invalid ground roughness")
            if "shader" in gr:
                require(gr["shader"] in SHADERS, f"Unknown ground shader: {gr['shader']}")
    if "render" in scene_cfg:
        rd = scene_cfg["render"]
        require(isinstance(rd, dict), "Expected render object")
        require(
            set(rd) <= {"photo", "spp", "tonemap", "exposure", "bloom", "lens", "round", "transparent", "engine", "look", "adaptive_threshold", "water_material",
                        "caustic_photons", "caustic_radius", "volume_bounces"},
            "Unknown render field",
        )
        if "volume_bounces" in rd:
            vb = rd["volume_bounces"]
            require(type(vb) is int and 0 <= vb <= 8, "Invalid volume_bounces: expected 0..8")
        if "caustic_photons" in rd:
            count = rd["caustic_photons"]
            require(type(count) is int and 10000 <= count <= 4000000, "Invalid caustic photon count")
        if "caustic_radius" in rd:
            require(0.001 <= num_fn(rd["caustic_radius"]) <= 2, "Invalid caustic radius in metres")
        if "water_material" in rd:
            require(isinstance(rd["water_material"], str) and 1 <= len(rd["water_material"]) <= 128,
                    "Expected water material name")
        if "engine" in rd:
            require(rd["engine"] in ("cycles", "eevee", "agent3d", "agent3d_gpu"), "Unknown render.engine")
        if "look" in rd:
            require(isinstance(rd["look"], str) and 1 <= len(rd["look"]) <= 48, "Invalid render.look")
        if "adaptive_threshold" in rd:
            require(0.005 <= num_fn(rd["adaptive_threshold"]) <= 0.2, "adaptive_threshold out of range")
        if "photo" in rd:
            require(isinstance(rd["photo"], bool), "Expected boolean render.photo")
        if "spp" in rd:
            s = num_fn(rd["spp"])
            require(type(s) == int and 4 <= s <= 256, "Expected spp 4..256")
        if "tonemap" in rd:
            require(rd["tonemap"] in TONEMAPS, f"Unknown tonemap: {rd['tonemap']}")
        if "exposure" in rd:
            require(-6 <= num_fn(rd["exposure"]) <= 6, "Exposure out of range -6..6")
        if "bloom" in rd:
            require(0 <= num_fn(rd["bloom"]) <= 1, "Bloom out of range 0..1")
        if "lens" in rd:
            require(0 <= num_fn(rd["lens"]) <= 1, "Lens out of range 0..1")
        if "round" in rd:
            require(0 <= num_fn(rd["round"]) <= 0.05, "Round out of range 0..0.05")
        if "transparent" in rd:
            require(isinstance(rd["transparent"], bool), "Expected boolean render.transparent")


def emit_scene_cfg(scene_cfg, num_fn, vec_fn, camera_override=None, render_override=None):
    """Emit Bob-Pipe world/light/camera/ground/render statements."""
    cfg = scene_cfg or {}
    lines = []
    if cfg.get("world"):
        w = cfg["world"]
        args = []
        for k in ("physical", "sun_strength", "strength", "fog", "fog_height"):
            if k in w:
                args.append(f"{k}={num_fn(w[k])}")
        if "sun" in w:
            args.append(f"sun={tuple(vec_fn(w['sun'], 3))}")
        for k in ("top", "horizon", "bottom", "color"):
            if k in w:
                args.append(f'{k}="{w[k]}"')
        lines.append(f"world({','.join(args)})")
        mist = w.get("mist")
        if isinstance(mist, dict) and float(mist.get("density", 0.0)) > 0:
            amt = min(0.04, float(mist["density"]) * 0.75)
            lines.append(f"fog(amount={amt:.4f},height=2.2)")
    for lt in cfg.get("lights") or []:
        args = [f'"{lt["kind"]}"']
        for k in ("at", "look", "dir"):
            if k in lt:
                args.append(f"{k}={tuple(vec_fn(lt[k], 3))}")
        if "color" in lt:
            args.append(f'color="{lt["color"]}"')
        if "power" in lt:
            args.append(f"power={float(lt['power'])}")
        for k in ("size", "angle", "blend"):
            if k in lt:
                args.append(f"{k}={num_fn(lt[k])}")
        lines.append(f"light({','.join(args)})")
    if camera_override is not None:
        validate_scene_cfg({"camera": camera_override}, num_fn, vec_fn)
    cam = camera_override or cfg.get("camera")
    cam_track = cfg.get("camera_track") if not camera_override else None
    if cam_track and len(cam_track) >= 2:
        at_k = ",".join(f'({float(k["t"]):.4f},{tuple(vec_fn(k["at"], 3))})' for k in cam_track)
        lk_k = ",".join(f'({float(k["t"]):.4f},{tuple(vec_fn(k["look"], 3))})' for k in cam_track)
        c_args = [f'keys(t,[{at_k}],ease="smooth")', f'keys(t,[{lk_k}],ease="smooth")']
        fovs = [float(k.get("fov", 40)) for k in cam_track]
        c_args.append(f"fov={round(sum(fovs)/len(fovs), 2)}")
        ap = max((float(k.get("aperture", 0)) for k in cam_track), default=0.0)
        if ap > 0:
            c_args.append(f"aperture={round(ap, 4)}")
        lines.append(f"camera({','.join(c_args)})")
    elif cam:
        at = tuple(round(v, 5) for v in vec_fn(cam["at"], 3))
        look = tuple(round(v, 5) for v in vec_fn(cam["look"], 3))
        c_args = [str(at), str(look)]
        if "fov" in cam:
            c_args.append(f"fov={round(num_fn(cam['fov']), 2)}")
        if "aperture" in cam:
            c_args.append(f"aperture={num_fn(cam['aperture'])}")
        if "focus" in cam:
            c_args.append(f"focus={num_fn(cam['focus'])}")
        if cam.get("ortho"):
            c_args.append("ortho=true")
        lines.append(f"camera({','.join(c_args)})")
    gr = cfg.get("ground")
    ground_false = gr is False
    if isinstance(gr, dict) and gr:
        g_args = []
        if "color" in gr:
            g_args.append(f'color="{gr["color"]}"')
        if "roughness" in gr:
            g_args.append(f"roughness={num_fn(gr['roughness'])}")
        if "shader" in gr:
            g_args.append(f'shader="{gr["shader"]}"')
        lines.append(f"ground({','.join(g_args)})")
    rd = {**(cfg.get("render") or {}), **(render_override or {})}
    if ground_false:
        rd["ground"] = False
    r_args = []
    use_photo = bool(rd.pop("photo", False))
    for k in ("spp", "exposure", "bloom", "lens", "round"):
        if k in rd and rd[k] is not None:
            r_args.append(f"{k}={num_fn(rd[k])}")
    if "tonemap" in rd:
        r_args.append(f'tonemap="{rd["tonemap"]}"')
    if "ground" in rd:
        r_args.append(f"ground={'true' if rd['ground'] else 'false'}")
    if rd.get("transparent"):
        r_args.append("transparent=true")
    if use_photo or r_args:
        fn = "photo" if use_photo else "render"
        lines.append(f"{fn}({','.join(r_args)})")
    return lines


def apply_material_op(doc, data):
    """Apply a PBR material preset/override and/or scene lighting preset to a solid doc."""
    require(
        isinstance(doc, dict) and doc.get("mode") == "solid",
        "Материалы PBR и свет доступны только в режиме solid",
    )
    require(isinstance(data, dict), "Expected material edit object")
    updated = deepcopy(doc)
    changed_any = False

    if "scene_preset" in data and data["scene_preset"]:
        sp = data["scene_preset"]
        require(sp in SCENE_PRESETS, f"Unknown scene preset: {sp}")
        base_scene = deepcopy(updated.get("scene") or {})
        preset_cfg = deepcopy(SCENE_PRESETS[sp])
        # Preserve explicit camera if already set.
        if "camera" in base_scene:
            preset_cfg["camera"] = base_scene["camera"]
        if "ground" in base_scene:
            preset_cfg["ground"] = base_scene["ground"]
        updated["scene"] = preset_cfg
        changed_any = True

    if "scene" in data and isinstance(data["scene"], dict):
        cur = deepcopy(updated.get("scene") or {})
        cur.update(deepcopy(data["scene"]))
        updated["scene"] = cur
        changed_any = True

    if "id" in data and data["id"]:
        obj_id = data["id"]
        if obj_id in updated.get("objects", {}):
            item = updated["objects"][obj_id]
        elif obj_id in (updated.get("imports") or {}):
            item = updated["imports"][obj_id]
        else:
            raise ValueError("Provide valid object id")
        mat = deepcopy(item.get("material") or {})
        if "preset" in data and data["preset"]:
            preset = data["preset"]
            require(preset in MATERIAL_PRESETS, f"Unknown material preset: {preset}")
            mat = {"preset": preset}
            p_def = MATERIAL_PRESETS[preset]
            item["color"] = p_def["color"]
            item["metallic"] = p_def.get("metallic", 0)
        if isinstance(data.get("material"), dict):
            for k, v in data["material"].items():
                if v is None or v == "":
                    mat.pop(k, None)
                else:
                    mat[k] = v
        for k in _ALLOWED_MAT_FIELDS - {"preset"}:
            if k in data:
                if data[k] is None or data[k] == "":
                    mat.pop(k, None)
                else:
                    mat[k] = data[k]
        item["material"] = mat
        if "color" in mat:
            item["color"] = mat["color"]
        if "metallic" in mat:
            item["metallic"] = mat["metallic"]
        changed_any = True

    require(changed_any, "Укажите id объекта, scene_preset или scene")
    from agent3d.solid import compile_doc

    compile_doc(updated)
    return updated


def render_photo(
    doc,
    out_path,
    size="800x600",
    spp=32,
    camera=None,
    photo=None,
    transparent=False,
):
    """Render a path-traced still PNG of any solid scene using Bob."""
    require(
        isinstance(doc, dict) and doc.get("mode") == "solid",
        "Фоторендер доступен только в режиме solid",
    )
    require(bool(re.fullmatch(r"\d{3,4}x\d{3,4}", str(size))), "Invalid size WxH")
    w, h = (int(x) for x in size.split("x"))
    require(160 <= w <= 1920 and 120 <= h <= 1920, "Size out of range 160..1920")
    require(type(spp) == int and 4 <= spp <= 256, "spp must be 4..256")

    from agent3d.solid import compile_bob_scene

    render_override = {"spp": spp}
    if photo is not None:
        render_override["photo"] = bool(photo)
    if transparent:
        render_override["transparent"] = True
    script, _ = compile_bob_scene(
        doc,
        include_scene=True,
        include_fur=True,
        camera_override=camera,
        render_override=render_override,
    )
    bob = resolve_bob(WORK)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [bob, "eval", "--strict", "--size", size, "--spp", str(spp), "--render", str(out)],
        input=script,
        text=True,
        capture_output=True,
        timeout=120,
        check=False,
    )
    if proc.returncode:
        raise RuntimeError((proc.stderr + proc.stdout)[-800:])
    raw = out.read_bytes()
    require(len(raw) > 100 and raw[:4] == b"\x89PNG", "Invalid rendered PNG")
    return {"file": str(out), "size": size, "spp": spp, "bytes": len(raw)}
