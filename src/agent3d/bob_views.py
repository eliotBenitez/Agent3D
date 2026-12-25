"""Pure-Bob orthographic & isometric view renderer (replaces views.py / preview.py)."""

import math
import os
import subprocess
import tempfile
from pathlib import Path

from PIL import Image

from agent3d.desk import WORK
from agent3d.bob_common import format_bob_mat
from agent3d.glb_tools import export_glb_to_obj_dir
from agent3d.platform_utils import resolve_bob


def _cam_basis(direction):
    """Return (fwd, right, up) orthonormal basis matching Bob camera(at, look)."""
    dx, dy, dz = direction
    ln = math.sqrt(dx * dx + dy * dy + dz * dz) or 1.0
    fwd = (-dx / ln, -dy / ln, -dz / ln)
    world_up = (0.0, 0.0, 1.0) if abs(fwd[2]) < 0.99 else (0.0, 1.0, 0.0)
    # right = fwd x world_up
    rx = fwd[1] * world_up[2] - fwd[2] * world_up[1]
    ry = fwd[2] * world_up[0] - fwd[0] * world_up[2]
    rz = fwd[0] * world_up[1] - fwd[1] * world_up[0]
    rln = math.sqrt(rx * rx + ry * ry + rz * rz) or 1.0
    right = (rx / rln, ry / rln, rz / rln)
    # up = right x fwd
    ux = right[1] * fwd[2] - right[2] * fwd[1]
    uy = right[2] * fwd[0] - right[0] * fwd[2]
    uz = right[0] * fwd[1] - right[1] * fwd[0]
    return fwd, right, (ux, uy, uz)


def render_views(glb_path, out_dir, draft=False):
    """Render iso.png, top.png, front.png, side.png strictly using Bob (zero Blender)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bob = resolve_bob(WORK)
    w, h = (416, 351) if draft else (640, 540)
    spp = 4 if draft else 8
    size_str = f"{w}x{h}"

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        meta, all_pts, _, _ = export_glb_to_obj_dir(glb_path, td_p / "objs", prefix="p_")
        if not meta:
            meta, all_pts, _, _ = export_glb_to_obj_dir(glb_path, td_p / "objs", prefix=None)
        if not meta:
            raise ValueError("No mesh objects to render")

        xs, ys, zs = zip(*all_pts)
        lo = (min(xs), min(ys), min(zs))
        hi = (max(xs), max(ys), max(zs))
        ctr = ((lo[0] + hi[0]) * 0.5, (lo[1] + hi[1]) * 0.5, (lo[2] + hi[2]) * 0.5)
        span = max(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2], 0.05)

        obj_lines = [
            f'{name} = load("{info["obj"]}") | {format_bob_mat("m_" + name, info)}'
            for name, info in meta.items()
        ]
        body = "\n".join(obj_lines)
        lights = [
            f'light("area",at=({ctr[0]-span*1.2:.4f},{ctr[1]-span*1.4:.4f},{ctr[2]+span*2.2:.4f}),look=({ctr[0]:.4f},{ctr[1]:.4f},{ctr[2]:.4f}),power={170*span*span:.2f},size={span*1.4:.4f},color="#fff8ee")',
            f'light("area",at=({ctr[0]+span*1.6:.4f},{ctr[1]+span*1.0:.4f},{ctr[2]+span*1.4:.4f}),look=({ctr[0]:.4f},{ctr[1]:.4f},{ctr[2]:.4f}),power={130*span*span:.2f},size={span*1.2:.4f},color="#e4f0ff")',
            f'light("area",at=({ctr[0]:.4f},{ctr[1]-span*1.2:.4f},{ctr[2]+span*0.4:.4f}),look=({ctr[0]:.4f},{ctr[1]:.4f},{ctr[2]:.4f}),power={28*span*span:.2f},size={span*1.1:.4f},color="#ffffff")',
        ]
        views = [
            ("iso", (1.0, -2.0, 1.55), False),
            ("top", (0.0, 0.0, 1.0), True),
            ("front", (0.0, -1.0, 0.0), True),
            ("side", (1.0, 0.0, 0.0), True),
        ]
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
            if ortho:
                fov_deg = round(math.degrees(2.0 * math.atan((fit_h * 0.5) / dist)), 3)
                cam_line = f"camera(({at[0]:.4f},{at[1]:.4f},{at[2]:.4f}),({look[0]:.4f},{look[1]:.4f},{look[2]:.4f}),fov={fov_deg},ortho=true)"
                world_line = 'world(color="#b8c0cc",strength=0.95)'
                ren_line = f'render(spp={spp},ground=false,transparent=true,tonemap="aces")'
            else:
                fov_deg = round(math.degrees(2.0 * math.atan((fit_h * 0.5) / dist)), 3)
                cam_line = f"camera(({at[0]:.4f},{at[1]:.4f},{at[2]:.4f}),({look[0]:.4f},{look[1]:.4f},{look[2]:.4f}),fov={fov_deg},ortho=true)"
                world_line = 'world(top="#8a95a6",horizon="#b0b8c5",bottom="#667080",strength=0.90)'
                ren_line = f'render(spp={spp},ground=false,transparent=true,tonemap="aces")'

            script = "\n".join([body, world_line, *lights, cam_line, ren_line]) + "\n"
            tmp_png = td_p / f"{key}.png"
            proc = subprocess.run(
                [bob, "eval", "--strict", "--size", size_str, "--spp", str(spp), "--render", str(tmp_png)],
                input=script,
                text=True,
                capture_output=True,
                timeout=90,
                cwd=td,
                check=False,
            )
            if proc.returncode:
                raise RuntimeError((proc.stderr + proc.stdout)[-800:])
            dst = out_dir / f"{key}.png"
            fg = Image.open(tmp_png).convert("RGBA")
            bg = Image.new("RGBA", fg.size, (58, 62, 68, 255))
            bg.alpha_composite(fg)
            bg.convert("RGB").save(dst, format="PNG")
    return [str(out_dir / f"{k}.png") for k in ("iso", "top", "front", "side")]
