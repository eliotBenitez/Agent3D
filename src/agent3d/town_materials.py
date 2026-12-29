"""Reusable physically-based procedural material generator for Agent3D towns & environments.

Generates deterministic, tileable linear-space PBR texture sets (base_color sRGB,
tangent-space normal map, ORM=AO/roughness/metalness, and height map) plus
alpha-cutout pine needle masks using pure NumPy + Pillow (zero external downloads).
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


def _hash_noise_2d(h: int, w: int, freq: int, seed: int) -> np.ndarray:
    """Tileable smooth value noise in [0, 1]."""
    rng = np.random.default_rng(seed)
    grid = rng.random((freq, freq), dtype=np.float32)
    yy = np.linspace(0, freq, h, endpoint=False, dtype=np.float32)
    xx = np.linspace(0, freq, w, endpoint=False, dtype=np.float32)
    y0 = np.floor(yy).astype(np.int32) % freq
    x0 = np.floor(xx).astype(np.int32) % freq
    y1 = (y0 + 1) % freq
    x1 = (x0 + 1) % freq
    fy = (yy - np.floor(yy)).astype(np.float32)
    fx = (xx - np.floor(xx)).astype(np.float32)
    fy = fy * fy * (3.0 - 2.0 * fy)
    fx = fx * fx * (3.0 - 2.0 * fx)
    g00 = grid[y0[:, None], x0[None, :]]
    g10 = grid[y0[:, None], x1[None, :]]
    g01 = grid[y1[:, None], x0[None, :]]
    g11 = grid[y1[:, None], x1[None, :]]
    nx0 = g00 * (1.0 - fx[None, :]) + g10 * fx[None, :]
    nx1 = g01 * (1.0 - fx[None, :]) + g11 * fx[None, :]
    return nx0 * (1.0 - fy[:, None]) + nx1 * fy[:, None]


def _fbm_tileable(size: int, octaves: int, base_freq: int, seed: int) -> np.ndarray:
    out = np.zeros((size, size), dtype=np.float32)
    amp = 0.5
    norm = 0.0
    freq = base_freq
    for i in range(octaves):
        out += amp * _hash_noise_2d(size, size, min(freq, size), seed + i * 97)
        norm += amp
        amp *= 0.5
        freq *= 2
    return out / max(norm, 1e-6)


def _height_to_normal(height: np.ndarray, strength: float = 2.0) -> np.ndarray:
    """Convert tileable height [0,1] to RGB uint8 tangent-space normal map."""
    dx = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) * 0.5 * strength
    dy = (np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)) * 0.5 * strength
    nx = -dx
    ny = -dy
    nz = np.ones_like(height)
    ln = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-8
    rgb = np.stack([(nx / ln) * 0.5 + 0.5, (ny / ln) * 0.5 + 0.5, (nz / ln) * 0.5 + 0.5], axis=-1)
    return np.clip(rgb * 255.0, 0, 255).astype(np.uint8)


def _srgb_from_rgb01(rgb: np.ndarray) -> np.ndarray:
    return np.clip(rgb * 255.0, 0, 255).astype(np.uint8)


def _apply_wetness(rgb: np.ndarray, rough: np.ndarray, wetness: float) -> tuple[np.ndarray, np.ndarray]:
    """Physically plausible rain darkening + roughness drop."""
    w = max(0.0, min(1.0, wetness))
    # Wet porous surfaces darken due to internal scattering inside thin water film
    dark = rgb * (1.0 - 0.34 * w)
    r_wet = np.clip(rough * (1.0 - 0.62 * w) + 0.04 * w, 0.04, 1.0)
    return dark, r_wet


def generate_pbr_set(
    out_dir: Path,
    kind: str,
    *,
    size: int = 256,
    seed: int = 42,
    wetness: float = 0.0,
) -> dict[str, Any]:
    """Generate a reusable tileable PBR map set and return local paths & metadata."""
    out_dir.mkdir(parents=True, exist_ok=True)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / size
    n1 = _fbm_tileable(size, 5, 4, seed)
    n2 = _fbm_tileable(size, 4, 8, seed + 1009)
    n3 = _fbm_tileable(size, 3, 16, seed + 2027)

    ao = np.ones((size, size), dtype=np.float32)
    metal = np.zeros((size, size), dtype=np.float32)
    normal_strength = 2.0
    alpha = None

    if kind == "wood_planks":
        plank_v = (yy * 6.0) % 1.0
        seam_h = np.minimum(plank_v, 1.0 - plank_v)
        seam_mask = np.clip(seam_h / 0.04, 0.0, 1.0)
        grain = 0.5 + 0.5 * np.sin((yy * 40.0 + n1 * 3.5 + n2 * 1.4) * math.tau)
        height = np.clip(0.35 + 0.45 * grain * seam_mask + 0.2 * n3, 0.0, 1.0)
        plank_id = np.floor(yy * 6.0).astype(np.int32)
        plank_tint = 0.85 + 0.3 * ((plank_id * 37 + seed) % 11) / 10.0
        base = np.stack([
            (0.38 + 0.14 * grain) * plank_tint,
            (0.24 + 0.10 * grain) * plank_tint,
            (0.14 + 0.06 * grain) * plank_tint,
        ], axis=-1)
        base *= (0.45 + 0.55 * seam_mask)[:, :, None]
        rough = np.clip(0.55 + 0.28 * (1.0 - grain) + 0.12 * n2, 0.15, 0.95)
        ao = 0.55 + 0.45 * seam_mask
        normal_strength = 2.8

    elif kind == "plaster":
        height = np.clip(0.5 + 0.35 * (n1 - 0.5) + 0.25 * (n2 - 0.5) + 0.1 * (n3 - 0.5), 0.0, 1.0)
        # Subtle grime streaks near top/bottom edges
        streak = np.clip(0.82 + 0.18 * n2 - 0.18 * (1.0 - yy) * n1, 0.55, 1.0)
        base = np.stack([
            0.78 * (0.9 + 0.12 * n1) * streak,
            0.73 * (0.9 + 0.12 * n1) * streak,
            0.66 * (0.9 + 0.10 * n1) * streak,
        ], axis=-1)
        rough = np.clip(0.72 + 0.2 * (n2 - 0.5), 0.45, 0.98)
        ao = 0.85 + 0.15 * height
        normal_strength = 1.6

    elif kind == "stone_masonry":
        rows = 6.0
        cols = 3.0
        r_idx = np.floor(yy * rows)
        shift = (r_idx % 2) * 0.5
        ry = (yy * rows) % 1.0
        rx = (xx * cols + shift) % 1.0
        mortar_y = np.clip(np.minimum(ry, 1.0 - ry) / 0.07, 0.0, 1.0)
        mortar_x = np.clip(np.minimum(rx, 1.0 - rx) / 0.045, 0.0, 1.0)
        block_mask = mortar_x * mortar_y
        height = np.clip(0.18 + 0.65 * block_mask * (0.7 + 0.3 * n1) + 0.17 * n2, 0.0, 1.0)
        moss = np.clip((n1 - 0.58) * 3.0 * (1.0 - block_mask + 0.25), 0.0, 0.7)
        stone_rgb = np.stack([
            0.34 + 0.16 * n2,
            0.35 + 0.15 * n2,
            0.37 + 0.14 * n2,
        ], axis=-1)
        moss_rgb = np.array([0.14, 0.26, 0.12], dtype=np.float32)
        base = stone_rgb * (1.0 - moss[:, :, None]) + moss_rgb * moss[:, :, None]
        base *= (0.58 + 0.42 * block_mask)[:, :, None]
        rough = np.clip(0.62 + 0.22 * (1.0 - block_mask) + 0.12 * n3, 0.25, 0.98)
        ao = 0.5 + 0.5 * block_mask
        normal_strength = 4.0

    elif kind == "roof_slate":
        rows = 8.0
        cols = 6.0
        r_idx = np.floor(yy * rows)
        ry = (yy * rows) % 1.0
        rx = (xx * cols + (r_idx % 2) * 0.5) % 1.0
        edge = np.clip(np.minimum(rx, 1.0 - rx) / 0.05, 0.0, 1.0)
        step = np.clip(ry / 0.12, 0.0, 1.0)
        height = np.clip(0.2 + 0.65 * step * edge + 0.15 * n2, 0.0, 1.0)
        tile_var = 0.8 + 0.35 * ((r_idx * 13 + np.floor(xx * cols) * 29 + seed) % 9) / 8.0
        base = np.stack([
            (0.16 + 0.08 * n1) * tile_var,
            (0.19 + 0.09 * n1) * tile_var,
            (0.24 + 0.10 * n1) * tile_var,
        ], axis=-1) * (0.65 + 0.35 * step)[:, :, None]
        rough = np.clip(0.32 + 0.22 * n2, 0.12, 0.72)
        ao = 0.58 + 0.42 * step * edge
        normal_strength = 3.2

    elif kind == "cobble_wet":
        rows = 8.0
        cols = 8.0
        r_idx = np.floor(yy * rows)
        ry = (yy * rows) % 1.0
        rx = (xx * cols + (r_idx % 2) * 0.5) % 1.0
        dome = np.clip(1.0 - 4.0 * ((rx - 0.5) ** 2 + (ry - 0.5) ** 2), 0.0, 1.0)
        puddle = np.clip((n1 - 0.54) * 4.5, 0.0, 1.0)
        height = np.clip(0.15 + 0.72 * dome + 0.13 * n3, 0.0, 1.0)
        height = height * (1.0 - 0.65 * puddle) + 0.18 * puddle
        base = np.stack([
            0.16 + 0.12 * dome * (0.8 + 0.4 * n2),
            0.17 + 0.12 * dome * (0.8 + 0.4 * n2),
            0.20 + 0.12 * dome * (0.8 + 0.4 * n2),
        ], axis=-1)
        rough = np.clip(0.55 - 0.32 * puddle + 0.14 * (1.0 - dome), 0.04, 0.92)
        ao = 0.45 + 0.55 * dome
        normal_strength = 3.8

    elif kind == "bark":
        furrows = 0.5 + 0.5 * np.sin((xx * 28.0 + n1 * 4.2) * math.tau)
        height = np.clip(0.25 + 0.55 * furrows + 0.2 * n2, 0.0, 1.0)
        base = np.stack([
            0.22 + 0.14 * furrows,
            0.15 + 0.09 * furrows,
            0.10 + 0.05 * furrows,
        ], axis=-1)
        rough = np.clip(0.78 + 0.18 * (1.0 - furrows), 0.5, 0.98)
        ao = 0.5 + 0.5 * furrows
        normal_strength = 4.2

    elif kind == "metal_aged":
        height = np.clip(0.5 + 0.3 * (n2 - 0.5) + 0.2 * (n3 - 0.5), 0.0, 1.0)
        wear = np.clip((n1 - 0.55) * 3.0, 0.0, 1.0)
        base = np.stack([
            0.14 + 0.22 * wear,
            0.16 + 0.16 * wear,
            0.19 + 0.12 * wear,
        ], axis=-1)
        rough = np.clip(0.28 + 0.45 * wear, 0.12, 0.88)
        metal = np.clip(0.92 - 0.55 * wear, 0.1, 0.98)
        normal_strength = 1.4

    elif kind == "pine_needles":
        # Procedural needle branch spray with alpha cutout mask
        dx = (xx - 0.5) * 2.0
        dy = (yy - 0.5) * 2.0
        ang = np.arctan2(dy, dx)
        dist = np.sqrt(dx * dx + dy * dy)
        spokes = np.abs(np.sin(ang * 9.0 + n2 * 2.8))
        tip = np.clip(1.0 - (dist / (0.62 + 0.32 * spokes)), 0.0, 1.0)
        mask = np.clip((tip + 0.32 * (n3 - 0.4)) * 2.8, 0.0, 1.0)
        alpha = np.where(mask > 0.32, 255, 0).astype(np.uint8)
        height = mask
        base = np.stack([
            0.09 + 0.08 * n1,
            0.20 + 0.16 * n2,
            0.11 + 0.08 * n1,
        ], axis=-1)
        rough = np.clip(0.56 + 0.2 * n3, 0.25, 0.9)
        normal_strength = 1.8

    else:
        raise ValueError(f"Unknown procedural material kind: {kind}")

    if wetness > 0.0 and alpha is None:
        base, rough = _apply_wetness(base, rough, wetness)

    base_u8 = _srgb_from_rgb01(base)
    if alpha is not None:
        rgba = np.dstack([base_u8, alpha])
        base_img = Image.fromarray(rgba, "RGBA")
    else:
        base_img = Image.fromarray(base_u8, "RGB")

    normal_img = Image.fromarray(_height_to_normal(height, normal_strength), "RGB")
    orm_u8 = np.clip(np.stack([ao, rough, metal], axis=-1) * 255.0, 0, 255).astype(np.uint8)
    orm_img = Image.fromarray(orm_u8, "RGB")
    height_img = Image.fromarray(np.clip(height * 255.0, 0, 255).astype(np.uint8), "L")

    prefix = f"{kind}_w{int(round(wetness * 100))}"
    paths = {
        "base_color": out_dir / f"{prefix}_base.png",
        "normal": out_dir / f"{prefix}_normal.png",
        "orm": out_dir / f"{prefix}_orm.png",
        "height": out_dir / f"{prefix}_height.png",
    }
    base_img.save(paths["base_color"])
    normal_img.save(paths["normal"])
    orm_img.save(paths["orm"])
    height_img.save(paths["height"])

    return {
        "kind": kind,
        "size": size,
        "wetness": wetness,
        "has_alpha_mask": alpha is not None,
        "files": {k: str(v) for k, v in paths.items()},
        "sha256": {k: hashlib.sha256(v.read_bytes()).hexdigest()[:16] for k, v in paths.items()},
    }


def generate_mipmaps(rgba: np.ndarray, *, is_srgb: bool = False, alpha_cutoff: float | None = None) -> list[np.ndarray]:
    """Build a mipmap chain preserving linear/sRGB energy and alpha-mask coverage (B05)."""
    cur = np.asarray(rgba, dtype=np.uint8)
    levels = [cur]
    ref_cov = float(np.mean(cur[:, :, 3] >= int(alpha_cutoff * 255))) if alpha_cutoff is not None else 0.0
    while cur.shape[0] > 1 and cur.shape[1] > 1:
        h, w = cur.shape[0] // 2, cur.shape[1] // 2
        if h == 0 or w == 0:
            break
        blk = cur[: h * 2, : w * 2].astype(np.float32)
        if is_srgb:
            rgb = np.power(np.clip(blk[:, :, :3] / 255.0, 0.0, 1.0), 2.2)
            rgb = 0.25 * (rgb[0::2, 0::2] + rgb[0::2, 1::2] + rgb[1::2, 0::2] + rgb[1::2, 1::2])
            rgb_u8 = np.clip(np.power(np.clip(rgb, 0.0, 1.0), 1.0 / 2.2) * 255.0, 0.0, 255.0)
        else:
            rgb_u8 = 0.25 * (blk[0::2, 0::2, :3] + blk[0::2, 1::2, :3] + blk[1::2, 0::2, :3] + blk[1::2, 1::2, :3])
        alp = 0.25 * (blk[0::2, 0::2, 3] + blk[0::2, 1::2, 3] + blk[1::2, 0::2, 3] + blk[1::2, 1::2, 3])
        if alpha_cutoff is not None and ref_cov > 1e-4:
            # Find exact quantile threshold matching ref_cov (handles discrete 2x2 averages cleanly)
            thresh_val = float(np.quantile(alp, max(0.0, min(1.0, 1.0 - ref_cov))))
            scale = (alpha_cutoff * 255.0) / max(thresh_val, 1.0)
            # Small deterministic dither breaks exact 2x2 ties (0.50 -> 0.49..0.51) for exact coverage preservation
            yy, xx = np.indices(alp.shape)
            tie_jitter = (((xx * 73856093) ^ (yy * 19349663)) & 31).astype(np.float32) * (1.0 / 32.0) - 0.5
            alp = np.clip(alp * scale + tie_jitter * 12.0, 0.0, 255.0)
        nxt = np.empty((h, w, 4), dtype=np.uint8)
        nxt[:, :, :3] = np.clip(np.round(rgb_u8), 0, 255).astype(np.uint8)
        nxt[:, :, 3] = np.clip(np.round(alp), 0, 255).astype(np.uint8)
        levels.append(nxt)
        cur = nxt
    return levels


def build_pbr_bundle(pbr_entry: dict[str, Any], mat_name: str, *, base_color: str = "#ffffff", roughness: float = 1.0, metallic: float = 1.0, clearcoat: float = 0.0, normal_scale: float = 1.0, alpha_cutoff: float = 0.42) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build a glTF PBR material dict + embedded PNG pbr_bundle from generate_pbr_set() output."""
    files = pbr_entry["files"]
    base_bytes = Path(files["base_color"]).read_bytes()
    norm_bytes = Path(files["normal"]).read_bytes()
    orm_bytes = Path(files["orm"]).read_bytes()

    images = [
        {"bytes": base_bytes, "mimeType": "image/png"},
        {"bytes": norm_bytes, "mimeType": "image/png"},
        {"bytes": orm_bytes, "mimeType": "image/png"},
    ]
    samplers = [{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}]
    textures = [
        {"source": 0, "sampler": 0},
        {"source": 1, "sampler": 0},
        {"source": 2, "sampler": 0},
    ]
    pbr_bundle = {"images": images, "samplers": samplers, "textures": textures}

    mat_dict: dict[str, Any] = {
        "name": mat_name,
        "doubleSided": bool(pbr_entry.get("has_alpha_mask")),
        "pbrMetallicRoughness": {
            "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
            "baseColorTexture": {"index": 0},
            "metallicFactor": float(metallic),
            "roughnessFactor": float(roughness),
            "metallicRoughnessTexture": {"index": 2},
        },
        "normalTexture": {"index": 1, "scale": float(normal_scale)},
        "occlusionTexture": {"index": 2, "strength": 1.0},
    }
    if pbr_entry.get("has_alpha_mask"):
        mat_dict["alphaMode"] = "MASK"
        mat_dict["alphaCutoff"] = float(alpha_cutoff)
    if clearcoat > 0.0:
        mat_dict["extensions"] = {
            "KHR_materials_clearcoat": {
                "clearcoatFactor": float(clearcoat),
                "clearcoatRoughnessFactor": 0.12,
            }
        }
    return mat_dict, pbr_bundle
