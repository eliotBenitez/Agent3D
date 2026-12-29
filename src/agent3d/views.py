"""Native orthographic & isometric view renderer (zero Bob, zero Blender)."""

import math
import subprocess
import tempfile
from pathlib import Path

from PIL import Image

from agent3d.glb_tools import _world_matrices, read_glb


def _cam_basis(direction):
    """Return (fwd, right, up) orthonormal basis matching camera(at, look)."""
    dx, dy, dz = direction
    ln = math.sqrt(dx * dx + dy * dy + dz * dz) or 1.0
    fwd = (-dx / ln, -dy / ln, -dz / ln)
    world_up = (0.0, 0.0, 1.0) if abs(fwd[2]) < 0.99 else (0.0, 1.0, 0.0)
    rx = fwd[1] * world_up[2] - fwd[2] * world_up[1]
    ry = fwd[2] * world_up[0] - fwd[0] * world_up[2]
    rz = fwd[0] * world_up[1] - fwd[1] * world_up[0]
    rln = math.sqrt(rx * rx + ry * ry + rz * rz) or 1.0
    right = (rx / rln, ry / rln, rz / rln)
    ux = right[1] * fwd[2] - right[2] * fwd[1]
    uy = right[2] * fwd[0] - right[0] * fwd[2]
    uz = right[0] * fwd[1] - right[1] * fwd[0]
    return fwd, right, (ux, uy, uz)


def _glb_world_points(glb_path):
    """Collect world-space Z-up vertex positions from a GLB file."""
    from agent3d.glb_tools import extract_mesh_zup

    model, data = read_glb(glb_path)
    wms = _world_matrices(model)
    pts = []
    for ni, node in enumerate(model.get("nodes") or []):
        if "mesh" not in node:
            continue
        info = extract_mesh_zup(model, data, ni, wms[ni])
        pts.extend(info["verts"])
    return pts


def _render_views_fallback(glb_path, out_dir, w, h, views, all_pts, ctr, span):
    """Fast pure-Python/embreex/numpy orthographic fallback if native C++ photo binary is unavailable."""
    import numpy as np
    import trimesh as tm
    from agent3d.glb_tools import _world_matrices, extract_mesh_zup, read_glb

    model, data = read_glb(glb_path)
    wms = _world_matrices(model)
    meshes = []
    colors = []
    for ni, node in enumerate(model.get("nodes") or []):
        if "mesh" not in node:
            continue
        info = extract_mesh_zup(model, data, ni, wms[ni])
        if not info["faces"]:
            continue
        meshes.append(tm.Trimesh(vertices=info["verts"], faces=info["faces"], process=False))
        bc = info["mat"].get("pbrMetallicRoughness", {}).get("baseColorFactor", [0.6, 0.65, 0.7, 1.0])
        colors.append(np.array(bc[:3], dtype=np.float32))
    scene = tm.util.concatenate(meshes)
    face_colors = np.vstack([np.repeat(c[None, :], len(m.faces), axis=0) for m, c in zip(meshes, colors)])
    intersector = tm.ray.ray_pyembree.RayMeshIntersector(scene)

    out_dir = Path(out_dir)
    for key, direction, _ in views:
        fwd, right, up = _cam_basis(direction)
        r_v = np.asarray(right, dtype=np.float64)
        u_v = np.asarray(up, dtype=np.float64)
        f_v = np.asarray(fwd, dtype=np.float64)
        pts_arr = np.asarray(all_pts, dtype=np.float64) - np.asarray(ctr, dtype=np.float64)
        us = pts_arr @ r_v
        vs = pts_arr @ u_v
        u_mid = 0.5 * (us.min() + us.max())
        v_mid = 0.5 * (vs.min() + vs.max())
        look = np.asarray(ctr, dtype=np.float64) + r_v * u_mid + u_v * v_mid
        dln = math.sqrt(sum(c * c for c in direction)) or 1.0
        dist = span * 3.2
        at = look + np.asarray(direction, dtype=np.float64) / dln * dist
        extent_w = float(us.max() - us.min())
        extent_h = float(vs.max() - vs.min())
        fit_h = max(extent_h, extent_w * h / w, span * 0.05) * 1.24
        fit_w = fit_h * w / h
        xs = np.linspace(-0.5 * fit_w, 0.5 * fit_w, w)
        ys = np.linspace(0.5 * fit_h, -0.5 * fit_h, h)
        gx, gy = np.meshgrid(xs, ys)
        origins = at[None, :] + gx.ravel()[:, None] * r_v[None, :] + gy.ravel()[:, None] * u_v[None, :]
        dirs = np.repeat(f_v[None, :], len(origins), axis=0)
        locs, ray_idx, tri_idx = intersector.intersects_location(origins, dirs, multiple_hits=False)
        img = np.full((h * w, 3), (58, 62, 68), dtype=np.uint8)
        if len(ray_idx):
            nrm = scene.face_normals[tri_idx]
            light_d = np.array([-0.4, -0.5, 0.77], dtype=np.float64)
            light_d /= np.linalg.norm(light_d)
            ndotl = np.clip(np.abs(nrm @ light_d), 0.25, 1.0)
            rgb = np.clip(face_colors[tri_idx] ** (1.0 / 2.2) * ndotl[:, None] * 255.0, 0, 255).astype(np.uint8)
            img[ray_idx] = rgb
        Image.fromarray(img.reshape(h, w, 3), mode="RGB").save(out_dir / f"{key}.png", format="PNG")
    return [str(out_dir / f"{k}.png") for k in ("iso", "top", "front", "side")]


def render_views(glb_path, out_dir, draft=False):
    """Render iso.png, top.png, front.png, side.png natively with agent3d (zero Bob, zero Blender)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    w, h = (416, 351) if draft else (640, 540)
    spp = 4 if draft else 8

    all_pts = _glb_world_points(glb_path)
    if not all_pts:
        raise ValueError("No mesh objects to render")

    xs, ys, zs = zip(*all_pts)
    lo = (min(xs), min(ys), min(zs))
    hi = (max(xs), max(ys), max(zs))
    ctr = ((lo[0] + hi[0]) * 0.5, (lo[1] + hi[1]) * 0.5, (lo[2] + hi[2]) * 0.5)
    span = max(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2], 0.05)

    lights = [
        {"kind": "area", "at": [ctr[0] - span * 1.2, ctr[1] - span * 1.4, ctr[2] + span * 2.2], "look": list(ctr), "power": 95.0 * span * span, "size": span * 1.4, "color": "#fff8ee"},
        {"kind": "area", "at": [ctr[0] + span * 1.6, ctr[1] + span * 1.0, ctr[2] + span * 1.4], "look": list(ctr), "power": 70.0 * span * span, "size": span * 1.2, "color": "#e4f0ff"},
        {"kind": "area", "at": [ctr[0], ctr[1] - span * 1.2, ctr[2] + span * 0.4], "look": list(ctr), "power": 24.0 * span * span, "size": span * 1.1, "color": "#ffffff"},
    ]
    views = [
        ("iso", (1.0, -2.0, 1.55), False),
        ("top", (0.0, 0.0, 1.0), True),
        ("front", (0.0, -1.0, 0.0), True),
        ("side", (1.0, 0.0, 0.0), True),
    ]

    try:
        from agent3d.native_photo import render_native
    except (ImportError, OSError):
        return _render_views_fallback(glb_path, out_dir, w, h, views, all_pts, ctr, span)

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        for key, direction, ortho in views:
            _, right, up = _cam_basis(direction)
            us = [(p[0] - ctr[0]) * right[0] + (p[1] - ctr[1]) * right[1] + (p[2] - ctr[2]) * right[2] for p in all_pts]
            vs = [(p[0] - ctr[0]) * up[0] + (p[1] - ctr[1]) * up[1] + (p[2] - ctr[2]) * up[2] for p in all_pts]
            u_mid = (min(us) + max(us)) * 0.5
            v_mid = (min(vs) + max(vs)) * 0.5
            shift = (
                right[0] * u_mid + up[0] * v_mid,
                right[1] * u_mid + up[1] * v_mid,
                right[2] * u_mid + up[2] * v_mid,
            )
            look = (ctr[0] + shift[0], ctr[1] + shift[1], ctr[2] + shift[2])
            dln = math.sqrt(sum(c * c for c in direction)) or 1.0
            dist = span * 3.2
            at = (
                look[0] + direction[0] / dln * dist,
                look[1] + direction[1] / dln * dist,
                look[2] + direction[2] / dln * dist,
            )
            extent_w = max(us) - min(us)
            extent_h = max(vs) - min(vs)
            fit_h = max(extent_h, extent_w * h / w, span * 0.05) * 1.24
            fov_deg = round(math.degrees(2.0 * math.atan((fit_h * 0.5) / dist)), 3)
            world = (
                {"color": "#b8c0cc", "strength": 0.72}
                if ortho
                else {"top": "#8a95a6", "horizon": "#b0b8c5", "bottom": "#667080", "strength": 0.72}
            )
            doc = {
                "mode": "solid",
                "params": {},
                "scene": {
                    "world": world,
                    "lights": lights,
                    "camera": {"at": list(at), "look": list(look), "fov": max(10.0, fov_deg), "ortho": True},
                    "render": {"tonemap": "aces"},
                },
            }
            tmp_png = td_p / f"{key}.png"
            try:
                render_native(glb_path, doc, tmp_png, w, h, spp, None, 90, transparent=True)
            except (RuntimeError, OSError, subprocess.SubprocessError):
                return _render_views_fallback(glb_path, out_dir, w, h, views, all_pts, ctr, span)
            fg = Image.open(tmp_png).convert("RGBA")
            # Snap subpixel edge coverage so stray 1-sample hits don't pad tight ortho bboxes.
            alpha = fg.getchannel("A").point(lambda a: 255 if a >= 128 else 0)
            fg.putalpha(alpha)
            bg = Image.new("RGBA", fg.size, (58, 62, 68, 255))
            bg.alpha_composite(fg)
            bg.convert("RGB").save(out_dir / f"{key}.png", format="PNG")
    return [str(out_dir / f"{k}.png") for k in ("iso", "top", "front", "side")]
