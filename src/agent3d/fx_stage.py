"""Pure-Python FX operator stage (zero Bob dependency).

Executes typed FX `blender_ops` (terrain_slab, foliage, point_cloud, beam_sweep,
keyframe, label_3d) directly into MeshObj instances with embedded glTF textures
and animation tracks.
"""

from __future__ import annotations

import io
import math
import random
from math import cos, exp, sin, sqrt, tau
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from agent3d.mesh_io import build_mat_dict
from agent3d.scene_common import check_hex_color, check_safe_ident

FONT_PATH = Path("/usr/share/fonts/noto/NotoSans-Bold.ttf")


def _smooth_step(u):
    u = max(0.0, min(1.0, u))
    return u * u * (3.0 - 2.0 * u)


def _lerp(a, b, u):
    return a + (b - a) * u


def _river_center_valley(y, params=None):
    p = params or {}
    cx = float(p.get("center_x", 1.4))
    amp = float(p.get("amp", 1.35))
    freq = float(p.get("freq", 0.24))
    return cx + amp * sin(y * freq - 0.32) + 0.23 * sin(y * 0.86)


def make_height_fn(preset, params=None):
    p = params or {}
    hs = float(p.get("height_scale", 1.0))
    if preset == "valley":

        def h_valley(x, y):
            side = abs(x - _river_center_valley(y, p))
            terr = (
                0.20
                + 0.26 * sin(x * 0.48 + y * 0.27)
                + 0.14 * sin(0.42 * y - 0.52 * x)
                + 0.075 * sin(1.7 * x - 0.6 * y)
                + 2.35 * exp(-((x + 6.6) ** 2 * 0.055 + (y - 5.0) ** 2 * 0.055))
                + 1.64 * exp(-((x - 8.6) ** 2 * 0.049 + (y - 7.7) ** 2 * 0.038))
            )
            return hs * _lerp(-0.425 + 0.075 * cos(y * 0.39), terr, _smooth_step((side - 1.06) / 1.55))

        return h_valley
    if preset == "ridge":

        def h_ridge(x, y):
            ridge = 0.34 * exp(-((y + 0.47 - 0.14 * sin(x * 2.1)) ** 2) / 0.14)
            step_h = 0.78 / (1.0 + exp(-1.55 * (x + 0.25)))
            nv = 0.45 * sin(x * 3.1 + y * 1.9) * cos(y * 2.7 - x * 1.3) + 0.25 * sin(x * 6.3 - y * 4.7)
            return hs * (0.28 + step_h + 0.22 * sin(0.82 * x - 0.30 * y) + 0.55 * ridge + 0.045 * nv)

        return h_ridge
    s = float(p.get("scale", 1.14))
    z_off = float(p.get("z_off", 0.28))
    cy = float(p.get("center_y", 0.16))

    def h_diorama(x, y):
        u = x / s
        v = (y - cy) / s
        raw = 0.22 + 0.23 * sin(0.9 * u + 0.34 * v) + 0.36 * exp(-((u + 0.3) ** 2 + (v - 1.6) ** 2) / 3.2)
        return z_off + s * max(0.14, raw)

    return h_diorama


def _merge_vf(parts):
    """Merge a list of (verts_list, faces_list) into one (verts, faces) pair."""
    verts = []
    faces = []
    for v, f in parts:
        base = len(verts)
        verts.extend(v)
        faces.extend((a + base, b + base, c + base) for a, b, c in f)
    return verts, faces


def _sheet_vf(rows, thickness):
    arr = np.asarray(rows, dtype=np.float64)
    nr, nc, _ = arr.shape
    nrm = np.zeros_like(arr)
    for r in range(nr):
        r0, r1 = max(0, r - 1), min(nr - 1, r + 1)
        for c in range(nc):
            c0, c1 = max(0, c - 1), min(nc - 1, c + 1)
            nv = np.cross(arr[r1, c] - arr[r0, c], arr[r, c1] - arr[r, c0])
            ln = np.linalg.norm(nv)
            nrm[r, c] = nv / ln if ln > 1e-12 else (0.0, 0.0, 1.0)
    top = arr + nrm * (0.5 * thickness)
    bot = arr - nrm * (0.5 * thickness)
    ng = nr * nc
    v = np.vstack([top.reshape(-1, 3), bot.reshape(-1, 3)])
    f = []
    for r in range(nr - 1):
        for c in range(nc - 1):
            a = r * nc + c
            b = (r + 1) * nc + c
            d = (r + 1) * nc + (c + 1)
            e = r * nc + (c + 1)
            f.extend([(a, b, d), (a, d, e)])
            f.extend([(ng + a, ng + d, ng + b), (ng + a, ng + e, ng + d)])
    for r in range(nr - 1):
        a, b = r * nc, (r + 1) * nc
        f.extend([(a, ng + a, ng + b), (a, ng + b, b)])
        a2, b2 = r * nc + (nc - 1), (r + 1) * nc + (nc - 1)
        f.extend([(a2, b2, ng + b2), (a2, ng + b2, ng + a2)])
    for c in range(nc - 1):
        f.extend([(c, c + 1, ng + c + 1), (c, ng + c + 1, ng + c)])
        a2, e2 = (nr - 1) * nc + c, (nr - 1) * nc + c + 1
        f.extend([(a2, ng + a2, ng + e2), (a2, ng + e2, e2)])
    return [tuple(float(x) for x in pt) for pt in v], f


def _sphere_template(radius, segs=7, rings=5):
    verts = [(0.0, 0.0, radius)]
    for ri in range(1, rings):
        phi = math.pi * ri / rings
        sp, cp = math.sin(phi), math.cos(phi)
        for si in range(segs):
            th = tau * si / segs
            verts.append((radius * sp * math.cos(th), radius * sp * math.sin(th), radius * cp))
    bot_i = len(verts)
    verts.append((0.0, 0.0, -radius))
    faces = []
    for si in range(segs):
        sn = (si + 1) % segs
        faces.append((0, 1 + si, 1 + sn))
    for ri in range(rings - 2):
        r0 = 1 + ri * segs
        r1 = r0 + segs
        for si in range(segs):
            sn = (si + 1) % segs
            faces.append((r0 + si, r1 + si, r1 + sn))
            faces.append((r0 + si, r1 + sn, r0 + sn))
    last = 1 + (rings - 2) * segs
    for si in range(segs):
        sn = (si + 1) % segs
        faces.append((last + si, bot_i, last + sn))
    return verts, faces


def _instance_spheres(centers, radius, segs=7, rings=5):
    tv, tf = _sphere_template(radius, segs=segs, rings=rings)
    verts = []
    faces = []
    for cx, cy, cz in centers:
        base = len(verts)
        verts.extend((x + cx, y + cy, z + cz) for x, y, z in tv)
        faces.extend((a + base, b + base, c + base) for a, b, c in tf)
    return verts, faces


def _cone_vf(r0, r1, h, segs=5, center=(0.0, 0.0, 0.0)):
    cx, cy, cz = center
    hz = 0.5 * h
    verts = [(cx, cy, cz - hz), (cx, cy, cz + hz)]
    for i in range(segs):
        a = tau * i / segs
        verts.append((cx + r0 * math.cos(a), cy + r0 * math.sin(a), cz - hz))
    for i in range(segs):
        a = tau * i / segs
        verts.append((cx + r1 * math.cos(a), cy + r1 * math.sin(a), cz + hz))
    faces = []
    b0, b1 = 2, 2 + segs
    for i in range(segs):
        j = (i + 1) % segs
        faces.append((0, b0 + j, b0 + i))
        faces.append((1, b1 + i, b1 + j))
        faces.append((b0 + i, b0 + j, b1 + j))
        faces.append((b0 + i, b1 + j, b1 + i))
    return verts, faces


def _tube_vf(pts, radii, segs=6):
    p = np.asarray(pts, dtype=np.float64)
    n = len(p)
    if isinstance(radii, (int, float)):
        r_list = [float(radii)] * n
    else:
        r_list = [float(x) for x in radii]
    tang = np.zeros_like(p)
    for i in range(n):
        t = p[min(n - 1, i + 1)] - p[max(0, i - 1)]
        ln = np.linalg.norm(t)
        tang[i] = t / ln if ln > 1e-12 else (0.0, 0.0, 1.0)
    t0 = tang[0]
    ref = np.array([0.0, 0.0, 1.0]) if abs(t0[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    nrm = np.cross(t0, ref)
    nrm /= max(1e-12, np.linalg.norm(nrm))
    verts = []
    for i in range(n):
        if i > 0:
            v = np.cross(tang[i - 1], tang[i])
            if np.linalg.norm(v) > 1e-10:
                ax = v / np.linalg.norm(v)
                ang = math.acos(float(np.clip(np.dot(tang[i - 1], tang[i]), -1.0, 1.0)))
                nrm = nrm * math.cos(ang) + np.cross(ax, nrm) * math.sin(ang) + ax * np.dot(ax, nrm) * (1.0 - math.cos(ang))
                nrm /= max(1e-12, np.linalg.norm(nrm))
        bn = np.cross(tang[i], nrm)
        bn /= max(1e-12, np.linalg.norm(bn))
        rr = r_list[i]
        for j in range(segs):
            a = tau * j / segs
            pt = p[i] + (nrm * math.cos(a) + bn * math.sin(a)) * rr
            verts.append((float(pt[0]), float(pt[1]), float(pt[2])))
    faces = []
    for i in range(n - 1):
        b0, b1 = i * segs, (i + 1) * segs
        for j in range(segs):
            jn = (j + 1) % segs
            faces.append((b0 + j, b0 + jn, b1 + jn))
            faces.append((b0 + j, b1 + jn, b1 + j))
    c0 = len(verts)
    verts.append(tuple(float(x) for x in p[0]))
    c1 = len(verts)
    verts.append(tuple(float(x) for x in p[-1]))
    bl = (n - 1) * segs
    for j in range(segs):
        jn = (j + 1) % segs
        faces.append((c0, jn, j))
        faces.append((c1, bl + j, bl + jn))
    return verts, faces


def _torus_vf(major_r, minor_r, segs=24, rings=8, center=(0.0, 0.0, 0.0)):
    cx, cy, cz = center
    verts = []
    for i in range(segs):
        th = tau * i / segs
        ct, st = math.cos(th), math.sin(th)
        for j in range(rings):
            ph = tau * j / rings
            cp, sp = math.cos(ph), math.sin(ph)
            rr = major_r + minor_r * cp
            verts.append((cx + rr * ct, cy + rr * st, cz + minor_r * sp))
    faces = []
    for i in range(segs):
        in_ = (i + 1) % segs
        for j in range(rings):
            jn = (j + 1) % rings
            a = i * rings + j
            b = in_ * rings + j
            c = in_ * rings + jn
            d = i * rings + jn
            faces.extend([(a, b, c), (a, c, d)])
    return verts, faces


def _make_obj(mesh_cls, name, verts, faces, mat_cfg, params=None, uvs=None, pbr_bundle=None, translation=(0.0, 0.0, 0.0)):
    mat = build_mat_dict(name, mat_cfg, params or {})
    mo = mesh_cls(name, verts, faces, mat, uvs=uvs, pbr_bundle=pbr_bundle)
    mo.translation = translation
    return mo


def _build_terrain_slab(mesh_cls, op, idx, params):
    preset = op.get("preset", "valley")
    nm = check_safe_ident(op.get("name", f"t{idx}"), "terrain_slab.name")
    xmin, xmax, ymin, ymax = (float(v) for v in op["bounds"])
    rv = op.get("river") or {}
    h_fn = make_height_fn(preset, {"height_scale": op.get("height_scale", 1.0), **rv})
    pal = op.get("palette") or {}
    rng = random.Random(int(op.get("seed", 41831)))
    out = []

    if preset == "valley":
        nx, ny = 36, 36
        rows = [
            [(xmin + (xmax - xmin) * i / nx, ymin + (ymax - ymin) * j / ny, h_fn(xmin + (xmax - xmin) * i / nx, ymin + (ymax - ymin) * j / ny)) for i in range(nx + 1)]
            for j in range(ny + 1)
        ]
        v, f = _sheet_vf(rows, 0.45)
        out.append(_make_obj(mesh_cls, f"fx_terr_{nm}", v, f, {"color": pal.get("soil", "#1b232e"), "roughness": 0.86}, params))
        if op.get("river"):
            wz = float(rv.get("z", -0.035))
            hw = float(rv.get("width", 5.3)) * 0.5
            wrows = []
            for j in range(36):
                y = ymin + (ymax - ymin) * j / 35
                c = _river_center_valley(y, rv)
                wrows.append([(c - hw, y, wz), (c + hw, y, wz)])
            v, f = _sheet_vf(wrows, 0.06)
            out.append(_make_obj(mesh_cls, f"fx_river_{nm}", v, f, {"color": pal.get("water", "#0b2438"), "roughness": 0.06, "metallic": 0.14, "clearcoat": 0.88}, params))
        if op.get("towpath"):
            trows, lb, rb = [], [], []
            for j in range(32):
                y = ymin + 1.5 + (ymax - ymin - 3.0) * j / 31
                c = _river_center_valley(y, rv) - 3.55 + 0.17 * sin(y * 0.42 + 0.3)
                trows.append([(c - 0.44, y, h_fn(c - 0.44, y) + 0.25), (c + 0.44, y, h_fn(c + 0.44, y) + 0.25)])
                lb.append((c - 0.45, y, h_fn(c - 0.45, y) + 0.27))
                rb.append((c + 0.45, y, h_fn(c + 0.45, y) + 0.27))
            v, f = _sheet_vf(trows, 0.05)
            out.append(_make_obj(mesh_cls, f"fx_path_{nm}", v, f, {"color": "#2f3542", "roughness": 0.72}, params))
            v, f = _tube_vf(lb, 0.025, 6)
            out.append(_make_obj(mesh_cls, f"fx_curb_l_{nm}", v, f, {"color": "#505766", "roughness": 0.74}, params))
            v, f = _tube_vf(rb, 0.025, 6)
            out.append(_make_obj(mesh_cls, f"fx_curb_r_{nm}", v, f, {"color": "#505766", "roughness": 0.74}, params))
        n_st = min(80, int(op.get("stones", 0)))
        if n_st > 0:
            s_pts = []
            for _ in range(n_st):
                y = rng.uniform(ymin + 3.0, ymax - 3.0)
                side = rng.choice((-1, 1))
                x = _river_center_valley(y, rv) + side * rng.uniform(1.6, 2.55) + 0.14 * sin(y * 0.42)
                s_pts.append((x, y, h_fn(x, y) + 0.24))
            v, f = _instance_spheres(s_pts, 0.11, 7, 5)
            out.append(_make_obj(mesh_cls, f"fx_stones_{nm}", v, f, {"color": "#3d4352", "roughness": 0.74}, params))
        n_rd = min(140, int(op.get("reeds", 0)))
        if n_rd > 0:
            parts = []
            for _ in range(n_rd):
                y = rng.uniform(ymin + 3.5, ymax - 3.5)
                side = rng.choice((-1, 1))
                x = _river_center_valley(y, rv) + side * rng.uniform(1.52, 2.48) + 0.14 * sin(y * 0.42)
                z = h_fn(x, y) + 0.18
                if z < 0.0:
                    continue
                ln = rng.uniform(0.32, 0.68)
                parts.append(_cone_vf(0.022, 0.004, ln, 5, (x, y, z + ln * 0.48)))
            if parts:
                v, f = _merge_vf(parts)
                out.append(_make_obj(mesh_cls, f"fx_reeds_{nm}", v, f, {"color": "#6d654e", "roughness": 0.76}, params))
    else:
        nx, ny = (32, 24) if preset == "ridge" else (28, 20)
        floor_z = float(op.get("floor_z", -0.82 if preset == "ridge" else 0.14))
        rows = [
            [(xmin + (xmax - xmin) * i / nx, ymin + (ymax - ymin) * j / ny, h_fn(xmin + (xmax - xmin) * i / nx, ymin + (ymax - ymin) * j / ny)) for i in range(nx + 1)]
            for j in range(ny + 1)
        ]
        top_t = 0.20 if preset == "ridge" else 0.22
        top_c1 = pal.get("top", "#363b4e" if preset == "ridge" else "#c29162")
        v, f = _sheet_vf(rows, top_t)
        out.append(_make_obj(mesh_cls, f"fx_terr_{nm}", v, f, {"color": top_c1, "roughness": 0.78 if preset == "ridge" else 0.62}, params))
        edges_xy = [
            [(xmin + (xmax - xmin) * i / nx, ymin) for i in range(nx + 1)],
            [(xmin + (xmax - xmin) * i / nx, ymax) for i in range(nx + 1)],
            [(xmin, ymin + (ymax - ymin) * j / ny) for j in range(ny + 1)],
            [(xmax, ymin + (ymax - ymin) * j / ny) for j in range(ny + 1)],
        ]
        if preset == "ridge":
            s1_p, s2_p = [], []
            for e_pts in edges_xy:
                r1 = [[(x, y, h_fn(x, y) - 0.20) for x, y in e_pts], [(x, y, h_fn(x, y) - 0.02) for x, y in e_pts]]
                r2 = [[(x, y, floor_z) for x, y in e_pts], [(x, y, h_fn(x, y) - 0.20) for x, y in e_pts]]
                s1_p.append(_sheet_vf(r1, 0.05))
                s2_p.append(_sheet_vf(r2, 0.05))
            v, f = _merge_vf(s1_p)
            out.append(_make_obj(mesh_cls, f"fx_strata1_{nm}", v, f, {"color": "#6c4848", "roughness": 0.82}, params))
            v, f = _merge_vf(s2_p)
            out.append(_make_obj(mesh_cls, f"fx_strata2_{nm}", v, f, {"color": "#1d2233", "roughness": 0.80}, params))
        else:
            b_p = [
                _sheet_vf([[(x, y, floor_z) for x, y in e_pts], [(x, y, h_fn(x, y) - 0.02) for x, y in e_pts]], 0.06)
                for e_pts in edges_xy
            ]
            v, f = _merge_vf(b_p)
            out.append(_make_obj(mesh_cls, f"fx_base_{nm}", v, f, {"color": "#8f6b48", "roughness": 0.72}, params))
        n_cont = int(op.get("contours", 0))
        if n_cont > 0:
            c_p = []
            z_lift = top_t * 0.5 + 0.02
            for j in range(n_cont):
                yy = ymin + (ymax - ymin) * (j + 0.5) / n_cont
                pts = [(xmin + (xmax - xmin) * k / 24, yy, h_fn(xmin + (xmax - xmin) * k / 24, yy) + z_lift) for k in range(25)]
                c_p.append(_tube_vf(pts, 0.011, 5))
            v, f = _merge_vf(c_p)
            out.append(_make_obj(mesh_cls, f"fx_contours_{nm}", v, f, {"color": "#6e7a8f", "roughness": 0.45, "metallic": 0.35}, params))
        if op.get("river"):
            s_sc = 1.14
            cy_off = float(rv.get("center_y", 0.16))
            wrows = []
            for i in range(32):
                u = (xmin + (xmax - xmin) * i / 31) / s_sc
                wc = -0.78 + 0.21 * sin(u * 1.25)
                xx = u * s_sc
                y0, y1 = cy_off + (wc - 0.38) * s_sc, cy_off + (wc + 0.38) * s_sc
                wrows.append([(xx, y0, h_fn(xx, y0) + top_t * 0.5 + 0.03), (xx, y1, h_fn(xx, y1) + top_t * 0.5 + 0.03)])
            v, f = _sheet_vf(wrows, 0.04)
            out.append(_make_obj(mesh_cls, f"fx_river_{nm}", v, f, {"color": "#1a7fa6", "roughness": 0.22, "metallic": 0.08, "clearcoat": 0.35}, params))
        n_st = min(56, int(op.get("stones", 0)))
        if n_st > 0:
            s_pts = [(rng.uniform(xmin + 0.2, xmax - 0.2), rng.uniform(ymin + 0.2, ymax - 0.2)) for _ in range(n_st)]
            s_pts3 = [(x, y, h_fn(x, y) + top_t * 0.5 + 0.01) for x, y in s_pts]
            v, f = _instance_spheres(s_pts3, 0.062, 6, 4)
            out.append(_make_obj(mesh_cls, f"fx_stones_{nm}", v, f, {"color": "#3d4252", "roughness": 0.72}, params))
    return out


def _build_foliage(mesh_cls, op, idx, params):
    preset = op.get("preset", "twilight_forest")
    nm = check_safe_ident(op.get("name", f"fol{idx}"), "foliage.name")
    rng = random.Random(int(op.get("seed", 7721)))
    t_preset = op.get("terrain_preset", "valley" if preset == "twilight_forest" else "diorama")
    h_fn = make_height_fn(t_preset, op.get("terrain_params"))
    clear_boxes = op.get("clear_boxes") or []

    bark_parts = []
    leaf_a, leaf_b = [], []
    canopy_centers = []
    for ti, (tx, ty, th, tr) in enumerate(op["trees"]):
        if any(abs(tx - cx) < hx and abs(ty - cy) < hy for cx, cy, hx, hy in clear_boxes):
            continue
        tz = h_fn(tx, ty)
        trunk_pts = [
            (tx, ty, tz - 0.08),
            (tx - 0.03, ty - 0.02, tz + th * 0.36),
            (tx + 0.05, ty + 0.02, tz + th * 0.70),
            (tx + 0.07, ty - 0.02, tz + th * 0.92),
        ]
        bark_parts.append(_tube_vf(trunk_pts, [th * 0.07, th * 0.052, th * 0.034, th * 0.014], 6))
        n_limbs = 7 if preset == "twilight_forest" else 5
        for b in range(n_limbs):
            ang = tau * (b * 0.618 + ti * 0.29)
            kh = 0.44 + b * (0.44 / n_limbs)
            reach = tr * (0.42 + 0.14 * sin(b * 2.5))
            ctr = (tx + reach * cos(ang), ty + reach * sin(ang), tz + th * (kh + 0.22))
            start = (tx + 0.02, ty, tz + th * kh * 0.88)
            bark_parts.append(_tube_vf([start, ctr], [th * 0.025, th * 0.008], 5))
            canopy_centers.append((ctr[0], ctr[1], ctr[2], tr * 0.32, th * 0.16))
            n_cl = 12 if preset == "twilight_forest" else (16 if preset == "canopy_hero" else 9)
            for k in range(n_cl):
                a = rng.uniform(0, tau)
                rr = tr * 0.38 * sqrt(rng.random())
                dz = rng.uniform(-th * 0.14, th * 0.16)
                (leaf_a if (k + b) % 2 == 0 else leaf_b).append((ctr[0] + rr * cos(a), ctr[1] + rr * sin(a), ctr[2] + dz))
    out = []
    if bark_parts:
        v, f = _merge_vf(bark_parts)
        out.append(_make_obj(mesh_cls, f"fx_bark_{nm}", v, f, {"color": "#2c2325", "roughness": 0.84}, params))
    if preset == "twilight_forest":
        ra, rb, ca, cb = 0.145, 0.125, "#16382f", "#193529"
    elif preset == "canopy_hero":
        ra, rb, ca, cb = 0.125, 0.105, "#1c5a3e", "#267047"
    else:
        ra, rb, ca, cb = 0.13, 0.115, "#1b573c", "#256d45"
    if leaf_a:
        v, f = _instance_spheres(leaf_a, ra, 7, 5)
        out.append(_make_obj(mesh_cls, f"fx_leaf_a_{nm}", v, f, {"color": ca, "roughness": 0.58}, params))
    if leaf_b:
        v, f = _instance_spheres(leaf_b, rb, 7, 5)
        out.append(_make_obj(mesh_cls, f"fx_leaf_b_{nm}", v, f, {"color": cb, "roughness": 0.56}, params))
    return out, canopy_centers


def _build_label(mesh_cls, op, idx, params):
    nm = check_safe_ident(op.get("name", f"lbl{idx}"), "label_3d.name")
    text = op["text"]
    color_hex = check_hex_color(op.get("color", "#ffd565"), "label_3d.color")
    size = float(op.get("size", 0.18))
    w_px, h_px = 512, 192
    im = Image.new("RGB", (w_px, h_px), (22, 26, 44))
    dr = ImageDraw.Draw(im)
    fsize = 54 if len(text) > 10 else 78
    font = ImageFont.truetype(str(FONT_PATH), fsize) if FONT_PATH.exists() else ImageFont.load_default()
    hx = color_hex.lstrip("#")
    rgb = tuple(int(hx[i : i + 2], 16) for i in (0, 2, 4))
    dr.rectangle([16, 10, w_px - 16, 22], fill=rgb)
    dr.text((w_px // 2, h_px // 2 + 8), text, font=font, fill=rgb, anchor="mm")
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    png_bytes = buf.getvalue()

    hw = min(0.71, max(0.62, size * max(3.0, len(text) * 0.50)))
    hh = 0.23
    verts = [(-hw, -hh, 0.0), (hw, -hh, 0.0), (hw, hh, 0.0), (-hw, hh, 0.0)]
    faces = [(0, 1, 2), (0, 2, 3)]
    uvs = [(0.0, 1.0), (1.0, 1.0), (1.0, 0.0), (0.0, 0.0)]
    mat = build_mat_dict(f"lbl_{nm}", {"color": "#ffffff", "emissive": "#ffffff", "emission": 1.35, "roughness": 0.32}, params)
    mat["pbrMetallicRoughness"]["baseColorTexture"] = {"index": 0}
    mat["emissiveTexture"] = {"index": 0}
    pbr_bundle = {
        "images": [{"bytes": png_bytes, "mimeType": "image/png"}],
        "samplers": [{"magFilter": 9729, "minFilter": 9987}],
        "textures": [{"source": 0, "sampler": 0}],
    }
    at = op["at"]
    mo = mesh_cls(f"fx_lbl_{nm}", verts, faces, mat, uvs=uvs, pbr_bundle=pbr_bundle)
    mo.translation = (float(at[0]), float(at[1]), float(at[2]) + 0.008)
    return mo


def _euler_deg_to_quat_zup(rx, ry, rz):
    ax, ay, az = math.radians(rx) * 0.5, math.radians(ry) * 0.5, math.radians(rz) * 0.5
    cx, sx = math.cos(ax), math.sin(ax)
    cy, sy = math.cos(ay), math.sin(ay)
    cz, sz = math.cos(az), math.sin(az)
    return (
        cx * cy * cz + sx * sy * sz,
        sx * cy * cz - cx * sy * sz,
        cx * sy * cz + sx * cy * sz,
        cx * cy * sz - sx * sy * cz,
    )


def _resolve_params(val, num_fn):
    """Recursively resolve `$param` scalar references inside FX op dicts/lists."""
    if isinstance(val, list):
        return [_resolve_params(v, num_fn) for v in val]
    if isinstance(val, dict):
        return {k: _resolve_params(v, num_fn) for k, v in val.items()}
    if isinstance(val, str) and val.startswith("$"):
        return num_fn(val)
    return val


def apply_fx_ops(doc, objs, mesh_cls, num_fn, vec_fn):
    """Apply all FX_OPS from `doc["blender_ops"]` directly into `objs` (zero Bob)."""
    ops = [_resolve_params(op, num_fn) for op in (doc.get("blender_ops") or [])]
    params = doc.get("params", {})
    items = doc.get("objects") or {}

    # 1. Keyframe rigs & spin tracks attached to existing MeshObj targets
    for op in ops:
        if op.get("op") != "keyframe":
            continue
        pth = op.get("path") or []
        if pth:
            anim_t = [(float(k["t"]), tuple(float(x) for x in k["at"])) for k in pth]
            anim_r = []
            for k in pth:
                if "look" in k:
                    yaw = math.degrees(math.atan2(-(k["look"][0] - k["at"][0]), k["look"][1] - k["at"][1]))
                else:
                    yaw = 0.0
                bk = float(k.get("bank", 0.0))
                anim_r.append((float(k["t"]), _euler_deg_to_quat_zup(0.0, bk, yaw)))
            for tg in op.get("targets") or []:
                mo = objs.get(f"p_{tg}") or objs.get(tg)
                if mo is not None:
                    mo.anim_t = list(anim_t)
                    mo.anim_r = list(anim_r)
        if op.get("spin"):
            sp = op["spin"]
            axis = sp.get("axis", "z")
            dps = float(sp.get("deg_per_sec", 720.0))
            dur = float((doc.get("scene") or {}).get("duration", 4.0))
            steps = max(4, int(dur * 8))
            for sid in (sp.get("ids") or ([sp["id"]] if sp.get("id") else [])):
                mo = objs.get(f"p_{sid}") or objs.get(sid)
                if mo is None:
                    continue
                mo.anim_r = [
                    (
                        dur * k / steps,
                        _euler_deg_to_quat_zup(
                            dps * dur * k / steps if axis == "x" else 0.0,
                            dps * dur * k / steps if axis == "y" else 0.0,
                            dps * dur * k / steps if axis == "z" else 0.0,
                        ),
                    )
                    for k in range(steps + 1)
                ]

    terrain_preset = "valley"
    terrain_params = {}
    terrain_bounds = None
    canopy_centers = []
    fx_objs = []

    for idx, op in enumerate(ops):
        kind = op.get("op")
        if kind == "terrain_slab":
            terrain_preset = op.get("preset", "valley")
            terrain_params = {"height_scale": op.get("height_scale", 1.0), **(op.get("river") or {})}
            terrain_bounds = op["bounds"]
            fx_objs.extend(_build_terrain_slab(mesh_cls, op, idx, params))
        elif kind == "foliage":
            f_list, c_ctrs = _build_foliage(mesh_cls, op, idx, params)
            fx_objs.extend(f_list)
            canopy_centers.extend(c_ctrs)
        elif kind == "label_3d":
            fx_objs.append(_build_label(mesh_cls, op, idx, params))
        elif kind == "beam_sweep":
            nm = check_safe_ident(op.get("name", f"b{idx}"), "beam_sweep.name")
            mode = op["mode"]
            cols = op.get("colors") or {}
            if mode == "lidar_pulses":
                h_fn = make_height_fn(terrain_preset, terrain_params)
                em = tuple(float(x) for x in op.get("emitter_pos", [0.8, 1.2, 4.4]))
                for bi, (tg, _) in enumerate(zip(op["targets"], op["phases"])):
                    tx, ty, tz = float(tg[0]), float(tg[1]), float(tg[2])
                    pt = (tx, ty, max(tz, h_fn(tx, ty) + 0.08))
                    v, f = _tube_vf([em, pt], 0.014, 6)
                    fx_objs.append(_make_obj(mesh_cls, f"fx_guide_{nm}_{bi}", v, f, {"color": cols.get("out", "#7fd4ff"), "emissive": cols.get("out", "#6ec8ff"), "emission": 3.0}, params))
                    v, f = _instance_spheres([pt], 0.075, 8, 6)
                    fx_objs.append(_make_obj(mesh_cls, f"fx_hit_{nm}_{bi}", v, f, {"color": "#ffe2a6", "emissive": "#ffda85", "emission": 6.0}, params))
                    v, f = _torus_vf(0.32, 0.014, 24, 8, (pt[0], pt[1], pt[2] + 0.02))
                    fx_objs.append(_make_obj(mesh_cls, f"fx_rng_{nm}_{bi}", v, f, {"color": cols.get("ring", "#8cd8ff"), "emissive": cols.get("ring", "#8cd8ff"), "emission": 4.2}, params))
            elif mode == "hag_gauges":
                h_fn = make_height_fn(op.get("terrain_preset", "ridge"), op.get("terrain_params"))
                xs = op.get("hag_xs", [-1.85, 1.55])
                yy = float(op.get("hag_y", -1.15))
                zs = float(op.get("hag_z", 2.48))
                rcols = [cols.get("a", "#ffd565"), cols.get("b", "#a79cf8")]
                for i, xx in enumerate(xs):
                    gz = h_fn(xx, yy) + 0.04
                    v, f = _instance_spheres([(xx, yy, zs)], 0.095, 10, 8)
                    fx_objs.append(_make_obj(mesh_cls, f"fx_hag_top_{nm}_{i}", v, f, {"color": "#f4eeff", "emissive": "#f0e8ff", "emission": 5.0}, params))
                    v, f = _tube_vf([(xx, yy, zs), (xx, yy, gz)], 0.028, 8)
                    fx_objs.append(_make_obj(mesh_cls, f"fx_hag_rod_{nm}_{i}", v, f, {"color": rcols[i % 2], "emissive": rcols[i % 2], "emission": 4.5}, params))
                    v, f = _torus_vf(0.17, 0.016, 24, 8, (xx, yy, gz))
                    fx_objs.append(_make_obj(mesh_cls, f"fx_hag_ring_{nm}_{i}", v, f, {"color": rcols[i % 2], "emissive": rcols[i % 2], "emission": 4.0}, params))
            elif mode == "ring_contours":
                h_fn = make_height_fn(op.get("terrain_preset", "ridge"), op.get("terrain_params"))
                cx, cy = op.get("center", [-0.55, 0.35])[:2]
                v, f = _instance_spheres([(cx, cy, h_fn(cx, cy) + 0.11)], 0.095, 10, 8)
                fx_objs.append(_make_obj(mesh_cls, f"fx_anc_{nm}", v, f, {"color": cols.get("anchor", "#ffd565"), "emissive": cols.get("anchor", "#ffd565"), "emission": 6.0}, params))
                for ri, r_spec in enumerate(op["radii"]):
                    rad = float(r_spec["r"])
                    col = r_spec.get("color", "#bd9ef5")
                    pts = [(cx + rad * cos(tau * j / 36), cy + rad * sin(tau * j / 36), h_fn(cx + rad * cos(tau * j / 36), cy + rad * sin(tau * j / 36)) + 0.11) for j in range(37)]
                    v, f = _tube_vf(pts, 0.019, 6)
                    fx_objs.append(_make_obj(mesh_cls, f"fx_rc_{nm}_{ri}", v, f, {"color": col, "emissive": col, "emission": 4.4}, params))
            elif mode == "conflict_arcs":
                ox, oy, oz = (float(x) for x in op["origin"])
                v, f = _instance_spheres([(ox, oy, oz)], 0.095, 10, 8)
                fx_objs.append(_make_obj(mesh_cls, f"fx_cpt_{nm}", v, f, {"color": cols.get("origin", "#ffd565"), "emissive": cols.get("origin", "#ffd565"), "emission": 6.0}, params))
                for ei, ep in enumerate(op["endpoints"]):
                    ex, ey, ez = (float(x) for x in ep["at"])
                    col = ep["color"]
                    arc_pts = [(_lerp(ox, ex, k / 20), _lerp(oy, ey, k / 20), _lerp(oz, ez, k / 20) + 0.38 * sin(math.pi * k / 20)) for k in range(21)]
                    v, f = _tube_vf(arc_pts, 0.025, 7)
                    fx_objs.append(_make_obj(mesh_cls, f"fx_arc_{nm}_{ei}", v, f, {"color": col, "emissive": col, "emission": 5.0}, params))
                    v, f = _instance_spheres([(ex, ey, ez)], 0.125, 10, 8)
                    fx_objs.append(_make_obj(mesh_cls, f"fx_aend_{nm}_{ei}", v, f, {"color": col, "emissive": col, "emission": 5.5}, params))
        elif kind == "point_cloud":
            nm = check_safe_ident(op.get("name", f"pc{idx}"), "point_cloud.name")
            rng = random.Random(int(op.get("seed", 9913)))
            h_fn = make_height_fn(terrain_preset, terrain_params)
            bx0, bx1, by0, by1 = op.get("bounds") or terrain_bounds or [-3.5, 3.5, -2.5, 2.5]
            rev = op.get("reveal") or {}
            r_ctr = rev.get("center", [0.0, 0.0, 0.0])
            roof_boxes = []
            for oid, ospec in items.items():
                if any(k in oid for k in ("pump_roof", "house_roof", "pavilion_glass")):
                    at = ospec.get("at", [0, 0, 0])
                    sh = ospec.get("shape", [])
                    sx = float(sh[1]) if len(sh) > 1 and isinstance(sh[1], (int, float)) else 1.2
                    sy = float(sh[2]) if len(sh) > 2 and isinstance(sh[2], (int, float)) else 1.0
                    roof_boxes.append((at[0], at[1], sx * 0.45, sy * 0.45, at[2] + 0.14))
            for sc in op["sources"]:
                cls = check_safe_ident(sc["class"], "point_cloud.class")
                col = sc.get("color", "#8fde9f")
                emit = float(sc.get("emission", 2.4))
                rad = float(sc.get("radius", 0.032))
                max_p = min(240, int(sc.get("max_points", 180)))
                t_str = " ".join(sc.get("targets") or [])
                rmin = float(sc.get("ring_min", 0.0))
                rmax = float(sc.get("ring_max", 999.0))
                sc_ctr = sc.get("center", r_ctr)
                pts = []
                if "canopy" in t_str and canopy_centers:
                    for _ in range(max_p):
                        cx, cy, cz, cr, ch = rng.choice(canopy_centers)
                        a = rng.uniform(0, tau)
                        rr = cr * sqrt(rng.random())
                        pts.append((cx + rr * cos(a), cy + rr * sin(a), cz + rng.uniform(0, ch) + 0.10))
                elif ("pump" in t_str or "house_roof" in t_str or "pavilion" in t_str) and roof_boxes:
                    for _ in range(max_p):
                        rx, ry, hx, hy, rz = rng.choice(roof_boxes)
                        pts.append((rx + rng.uniform(-hx, hx), ry + rng.uniform(-hy, hy), rz + rng.uniform(0.02, 0.12)))
                elif "river" in t_str:
                    for _ in range(max_p):
                        yy = rng.uniform(by0, by1)
                        if terrain_preset == "valley":
                            xx = _river_center_valley(yy, terrain_params) + rng.uniform(-2.1, 2.1)
                            pts.append((xx, yy, float(terrain_params.get("z", -0.035)) + 0.06))
                        else:
                            u = rng.uniform(-3.2, 3.2)
                            wc = -0.78 + 0.21 * sin(u * 1.25)
                            xx = u * 1.14
                            yy = 0.16 + (wc + rng.uniform(-0.34, 0.34)) * 1.14
                            pts.append((xx, yy, h_fn(xx, yy) + 0.09))
                else:
                    attempts = 0
                    while len(pts) < max_p and attempts < max_p * 12:
                        attempts += 1
                        x = rng.uniform(bx0, bx1)
                        y = rng.uniform(by0, by1)
                        d_xy = math.hypot(x - sc_ctr[0], y - sc_ctr[1])
                        if d_xy < rmin or d_xy > rmax:
                            continue
                        z = h_fn(x, y) + 0.11
                        if terrain_preset == "valley" and abs(x - _river_center_valley(y, terrain_params)) < 2.2:
                            continue
                        pts.append((x, y, z))
                if pts:
                    v, f = _instance_spheres(pts, rad, 6, 4)
                    fx_objs.append(_make_obj(mesh_cls, f"fx_pc_{nm}_{cls}", v, f, {"color": col, "emissive": col, "emission": emit}, params))
            if op.get("noise"):
                ns = op["noise"]
                nc = min(100, int(ns.get("count", 60)))
                (x0, x1), (y0, y1), (z0, z1) = ns["bounds"]
                nr = float(ns.get("radius", 0.036))
                npts = [(rng.uniform(x0, x1), rng.uniform(y0, y1), rng.uniform(z0, z1)) for _ in range(nc)]
                ncol = ns.get("color", "#f8a1c7")
                nemit = float(ns.get("emission", 3.0))
                v, f = _instance_spheres(npts, nr, 6, 4)
                fx_objs.append(_make_obj(mesh_cls, f"fx_pc_{nm}_noise", v, f, {"color": ncol, "emissive": ncol, "emission": nemit}, params))

    for mo in fx_objs:
        objs[mo.name] = mo
    return fx_objs
