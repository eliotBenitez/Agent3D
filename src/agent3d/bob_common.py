"""Canonical shared constants, validators, and Bob-Pipe formatting helpers."""

import re

from agent3d.desk import require

FX_OPS = ("terrain_slab", "foliage", "point_cloud", "beam_sweep", "keyframe", "label_3d")

SAFE_IDENT_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,31}$")
HEX_COLOR_RE = re.compile(r"^#[0-9a-fA-F]{6}$")
_SAFE_STR_VALUE_RE = re.compile(r'^[A-Za-z0-9_./#-]+$')


def check_safe_ident(val, label="identifier"):
    require(isinstance(val, str) and bool(SAFE_IDENT_RE.fullmatch(val)), f"Invalid {label}: {val!r}")
    return val


def check_hex_color(val, label="color"):
    require(isinstance(val, str) and bool(HEX_COLOR_RE.fullmatch(val)), f"Invalid hex {label}: {val!r}")
    return val


def sanitize_bob_ident(raw, fallback="obj"):
    s = re.sub(r"[^A-Za-z0-9_]", "_", str(raw or "")).strip("_")
    if not s:
        s = fallback
    if s[0].isdigit():
        s = "m_" + s
    s = s[:48]
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,47}", s):
        return fallback
    return s


def validate_render_size(size, min_w=160, min_h=120, max_dim=1920):
    require(bool(re.fullmatch(r"\d{3,4}x\d{3,4}", str(size))), "Invalid size WxH")
    w, h = (int(x) for x in str(size).split("x"))
    require(min_w <= w <= max_dim and min_h <= h <= max_dim, f"Size out of range {min_w}x{min_h}..{max_dim}")
    return w, h


def format_bob_mat(name, cfg):
    """Emit a safe Bob-Pipe mat(...) expression from a material config dict."""
    require(isinstance(name, str) and bool(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,63}", name)), f"Invalid material name: {name!r}")
    parts = [f'"{name}"']
    for k in ("color", "color2", "emissive"):
        if k in cfg and cfg[k] is not None:
            v = str(cfg[k])
            require(bool(HEX_COLOR_RE.fullmatch(v)), f"Invalid {k} hex: {v!r}")
            parts.append(f'{k}="{v}"')
    for k in ("shader", "texture", "normal_tex", "rough_tex"):
        if k in cfg and cfg[k] is not None:
            v = str(cfg[k])
            require(bool(_SAFE_STR_VALUE_RE.fullmatch(v)), f"Unsafe characters in {k}: {v!r}")
            parts.append(f'{k}="{v}"')
    for k in ("metallic", "roughness", "scale", "bump", "clearcoat", "transmission", "ior", "emission", "vary", "tscale"):
        if k in cfg and cfg[k] is not None:
            val = float(cfg[k])
            if k == "transmission" and val <= 0:
                continue
            if k == "clearcoat" and val <= 0:
                continue
            parts.append(f"{k}={val}")
    return f"mat({','.join(parts)})"


def merge_render_header(sc_lines, frames=1, fps=24, spp=16, t_override=None):
    """Merge emit_scene_cfg render(...) flags with explicit (frames, fps, spp) without duplicating render()."""
    merged = [f"frames={int(frames)}", f"fps={int(fps)}", f"spp={int(spp)}"]
    extra = []
    for ln in sc_lines:
        if ln.startswith("render(") and ln.endswith(")"):
            inner = ln[len("render(") : -1]
            for part in inner.split(","):
                part = part.strip()
                if part and not part.startswith(("spp=", "frames=", "fps=")):
                    merged.append(part)
        else:
            extra.append(ln)
    header = [f"render({','.join(merged)})"]
    if t_override is not None:
        header.append(f"t = {float(t_override):.4f}")
    return header, extra
