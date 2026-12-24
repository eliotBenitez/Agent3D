"""Pure-Bob procedural scene compiler (zero Blender dependency).

Compiles Agent3D typed `blender_ops` (terrain_slab, foliage, point_cloud,
beam_sweep, keyframe, label_3d) plus CAD objects and scene settings into
native Bob-Pipe code evaluated strictly by Bob's built-in path tracer.
"""

import math
import random
from math import cos, exp, sin, sqrt, tau
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from agent3d.bob_common import check_hex_color, check_safe_ident, format_bob_mat as _mat_str

FONT_PATH = Path("/usr/share/fonts/noto/NotoSans-Bold.ttf")


def _smooth_step(u):
    u = max(0.0, min(1.0, u))
    return u * u * (3.0 - 2.0 * u)


def _lerp(a, b, u):
    return a + (b - a) * u


def _r3(pt):
    return f"({pt[0]:.4f},{pt[1]:.4f},{pt[2]:.4f})"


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
            # Smooth deterministic ripple substituting Blender Perlin noise
            nv = 0.45 * sin(x * 3.1 + y * 1.9) * cos(y * 2.7 - x * 1.3) + 0.25 * sin(x * 6.3 - y * 4.7)
            return hs * (0.28 + step_h + 0.22 * sin(0.82 * x - 0.30 * y) + 0.55 * ridge + 0.045 * nv)
        return h_ridge
    # diorama
    s = float(p.get("scale", 1.14))
    z_off = float(p.get("z_off", 0.28))
    cy = float(p.get("center_y", 0.16))
    def h_diorama(x, y):
        u = x / s
        v = (y - cy) / s
        raw = 0.22 + 0.23 * sin(0.9 * u + 0.34 * v) + 0.36 * exp(-((u + 0.3) ** 2 + (v - 1.6) ** 2) / 3.2)
        return z_off + s * max(0.14, raw)
    return h_diorama


def _emit_terrain_slab(op, idx):
    preset = op.get("preset", "valley")
    nm = check_safe_ident(op.get("name", f"t{idx}"), "terrain_slab.name")
    xmin, xmax, ymin, ymax = (float(v) for v in op["bounds"])
    rv = op.get("river") or {}
    h_fn = make_height_fn(preset, {"height_scale": op.get("height_scale", 1.0), **rv})
    pal = op.get("palette") or {}
    rng = random.Random(int(op.get("seed", 41831)))
    lines = []

    if preset == "valley":
        nx, ny = 42, 42
        rows = []
        for j in range(ny + 1):
            y = ymin + (ymax - ymin) * j / ny
            row = []
            for i in range(nx + 1):
                x = xmin + (xmax - xmin) * i / nx
                row.append((x, y, h_fn(x, y)))
            rows.append(row)
        rows_expr = "[" + ",".join("[" + ",".join(_r3(p) for p in r) + "]" for r in rows) + "]"
        lines.append(
            f'fx_terr_{nm} = sheet({rows_expr},t=0.45) | '
            + _mat_str(f"m_{nm}_soil", {"color": pal.get("soil", "#1b232e"), "color2": pal.get("soil2", "#3b4442"), "shader": "noise", "scale": 3.2, "bump": 0.55, "roughness": 0.86})
        )
        if op.get("river"):
            wz = float(rv.get("z", -0.035))
            hw = float(rv.get("width", 5.3)) * 0.5
            wrows = []
            for j in range(44):
                y = ymin + (ymax - ymin) * j / 43
                c = _river_center_valley(y, rv)
                wrows.append([(c - hw, y, wz), (c + hw, y, wz)])
            w_expr = "[" + ",".join("[" + ",".join(_r3(p) for p in r) + "]" for r in wrows) + "]"
            lines.append(
                f'fx_river_{nm} = sheet({w_expr},t=0.06) | '
                + _mat_str(f"m_{nm}_water", {"color": pal.get("water", "#0b2438"), "color2": pal.get("water2", "#1c4d6b"), "shader": "ripple", "scale": 4.2, "bump": 7.5, "roughness": 0.06, "metallic": 0.14, "clearcoat": 0.88})
            )
        if op.get("towpath"):
            trows, lb, rb = [], [], []
            for j in range(42):
                y = ymin + 1.5 + (ymax - ymin - 3.0) * j / 41
                c = _river_center_valley(y, rv) - 3.55 + 0.17 * sin(y * 0.42 + 0.3)
                trows.append([(c - 0.44, y, h_fn(c - 0.44, y) + 0.25), (c + 0.44, y, h_fn(c + 0.44, y) + 0.25)])
                lb.append((c - 0.45, y, h_fn(c - 0.45, y) + 0.27))
                rb.append((c + 0.45, y, h_fn(c + 0.45, y) + 0.27))
            t_expr = "[" + ",".join("[" + ",".join(_r3(p) for p in r) + "]" for r in trows) + "]"
            lines.append(
                f'fx_path_{nm} = sheet({t_expr},t=0.05) | '
                + _mat_str(f"m_{nm}_grav", {"color": "#2f3542", "color2": "#5d6370", "shader": "noise", "scale": 10, "bump": 0.4, "roughness": 0.72})
            )
            lines.append(f'fx_curb_l_{nm} = tube([{",".join(_r3(p) for p in lb)}],r=0.025,segs=6) | ' + _mat_str(f"m_{nm}_curb", {"color": "#505766", "roughness": 0.74}))
            lines.append(f'fx_curb_r_{nm} = tube([{",".join(_r3(p) for p in rb)}],r=0.025,segs=6) | ' + _mat_str(f"m_{nm}_curb", {"color": "#505766", "roughness": 0.74}))
        n_st = min(80, int(op.get("stones", 0)))
        if n_st > 0:
            s_pts = []
            for _ in range(n_st):
                y = rng.uniform(ymin + 3.0, ymax - 3.0)
                side = rng.choice((-1, 1))
                x = _river_center_valley(y, rv) + side * rng.uniform(1.6, 2.55) + 0.14 * sin(y * 0.42)
                s_pts.append((x, y, h_fn(x, y) + 0.24))
            lines.append(f'fx_stones_{nm} = sphere(0.11,segs=8,rings=5,at=[{",".join(_r3(p) for p in s_pts)}]) | ' + _mat_str(f"m_{nm}_stone", {"color": "#3d4352", "color2": "#747d89", "shader": "noise", "scale": 8, "roughness": 0.74, "vary": 0.35}))
        n_rd = min(140, int(op.get("reeds", 0)))
        if n_rd > 0:
            r_parts = []
            for _ in range(n_rd):
                y = rng.uniform(ymin + 3.5, ymax - 3.5)
                side = rng.choice((-1, 1))
                x = _river_center_valley(y, rv) + side * rng.uniform(1.52, 2.48) + 0.14 * sin(y * 0.42)
                z = h_fn(x, y) + 0.18
                if z < 0.0:
                    continue
                ln = rng.uniform(0.32, 0.68)
                r_parts.append(f"cone(0.022,0.004,{ln:.3f},segs=5,at=({x:.3f},{y:.3f},{z+ln*0.48:.3f}))")
            if r_parts:
                lines.append(f'fx_reeds_{nm} = join({",".join(r_parts)}) | ' + _mat_str(f"m_{nm}_reed", {"color": "#6d654e", "color2": "#8d8263", "roughness": 0.76, "vary": 0.25}))
    else:
        nx, ny = (38, 28) if preset == "ridge" else (34, 24)
        floor_z = float(op.get("floor_z", -0.82 if preset == "ridge" else 0.14))
        rows = []
        for j in range(ny + 1):
            y = ymin + (ymax - ymin) * j / ny
            rows.append([(xmin + (xmax - xmin) * i / nx, y, h_fn(xmin + (xmax - xmin) * i / nx, y)) for i in range(nx + 1)])
        rows_expr = "[" + ",".join("[" + ",".join(_r3(p) for p in r) + "]" for r in rows) + "]"
        top_t = 0.20 if preset == "ridge" else 0.22
        top_c1 = pal.get("top", "#363b4e" if preset == "ridge" else "#c29162")
        top_c2 = pal.get("top2", "#68627a" if preset == "ridge" else "#e0ae7a")
        lines.append(
            f'fx_terr_{nm} = sheet({rows_expr},t={top_t}) | '
            + _mat_str(f"m_{nm}_top", {"color": top_c1, "color2": top_c2, "shader": "noise", "scale": 10.0, "bump": 0.36 if preset == "ridge" else 0.16, "roughness": 0.78 if preset == "ridge" else 0.62})
        )
        # Watertight curved geological cutaway skirts along all 4 edges (zero gap!)
        edges_xy = [
            [(xmin + (xmax - xmin) * i / nx, ymin) for i in range(nx + 1)],
            [(xmin + (xmax - xmin) * i / nx, ymax) for i in range(nx + 1)],
            [(xmin, ymin + (ymax - ymin) * j / ny) for j in range(ny + 1)],
            [(xmax, ymin + (ymax - ymin) * j / ny) for j in range(ny + 1)],
        ]
        if preset == "ridge":
            s1_parts, s2_parts = [], []
            for e_pts in edges_xy:
                r1 = [[(x, y, h_fn(x, y) - 0.20) for x, y in e_pts], [(x, y, h_fn(x, y) - 0.02) for x, y in e_pts]]
                r2 = [[(x, y, floor_z) for x, y in e_pts], [(x, y, h_fn(x, y) - 0.20) for x, y in e_pts]]
                s1_parts.append("sheet([" + ",".join("[" + ",".join(_r3(p) for p in r) + "]" for r in r1) + "],t=0.05)")
                s2_parts.append("sheet([" + ",".join("[" + ",".join(_r3(p) for p in r) + "]" for r in r2) + "],t=0.05)")
            lines.append(f'fx_strata1_{nm} = join({",".join(s1_parts)}) | ' + _mat_str(f"m_{nm}_s1", {"color": "#6c4848", "color2": "#8d615c", "shader": "noise", "scale": 9, "roughness": 0.82}))
            lines.append(f'fx_strata2_{nm} = join({",".join(s2_parts)}) | ' + _mat_str(f"m_{nm}_s2", {"color": "#1d2233", "color2": "#343b52", "shader": "noise", "scale": 10, "roughness": 0.80}))
        else:
            b_parts = []
            for e_pts in edges_xy:
                rb = [[(x, y, floor_z) for x, y in e_pts], [(x, y, h_fn(x, y) - 0.02) for x, y in e_pts]]
                b_parts.append("sheet([" + ",".join("[" + ",".join(_r3(p) for p in r) + "]" for r in rb) + "],t=0.06)")
            lines.append(f'fx_base_{nm} = join({",".join(b_parts)}) | ' + _mat_str(f"m_{nm}_base", {"color": "#8f6b48", "color2": "#ad845a", "shader": "noise", "scale": 6, "roughness": 0.72}))

        n_cont = int(op.get("contours", 0))
        if n_cont > 0:
            c_parts = []
            z_lift = top_t * 0.5 + 0.02
            for j in range(n_cont):
                yy = ymin + (ymax - ymin) * (j + 0.5) / n_cont
                pts = [(xmin + (xmax - xmin) * k / 28, yy, h_fn(xmin + (xmax - xmin) * k / 28, yy) + z_lift) for k in range(29)]
                c_parts.append(f'tube([{",".join(_r3(p) for p in pts)}],r=0.011,segs=5)')
            lines.append(f'fx_contours_{nm} = join({",".join(c_parts)}) | ' + _mat_str(f"m_{nm}_ct", {"color": "#6e7a8f", "roughness": 0.45, "metallic": 0.35}))

        if op.get("river"):
            s_sc = 1.14
            cy_off = float(rv.get("center_y", 0.16))
            wrows = []
            for i in range(36):
                u = (xmin + (xmax - xmin) * i / 35) / s_sc
                wc = -0.78 + 0.21 * sin(u * 1.25)
                xx = u * s_sc
                y0, y1 = cy_off + (wc - 0.38) * s_sc, cy_off + (wc + 0.38) * s_sc
                wrows.append([(xx, y0, h_fn(xx, y0) + top_t * 0.5 + 0.03), (xx, y1, h_fn(xx, y1) + top_t * 0.5 + 0.03)])
            w_expr = "[" + ",".join("[" + ",".join(_r3(p) for p in r) + "]" for r in wrows) + "]"
            lines.append(
                f'fx_river_{nm} = sheet({w_expr},t=0.04) | '
                + _mat_str(f"m_{nm}_water", {"color": "#1a7fa6", "color2": "#40c5e8", "shader": "ripple", "scale": 4.8, "bump": 5.5, "roughness": 0.22, "metallic": 0.08, "clearcoat": 0.35})
            )
        n_st = min(56, int(op.get("stones", 0)))
        if n_st > 0:
            s_pts = []
            for _ in range(n_st):
                x = rng.uniform(xmin + 0.2, xmax - 0.2)
                y = rng.uniform(ymin + 0.2, ymax - 0.2)
                s_pts.append((x, y, h_fn(x, y) + top_t * 0.5 + 0.01))
            lines.append(f'fx_stones_{nm} = sphere(0.062,segs=7,rings=5,at=[{",".join(_r3(p) for p in s_pts)}]) | ' + _mat_str(f"m_{nm}_chip", {"color": "#3d4252", "color2": "#79788b", "shader": "noise", "scale": 10, "roughness": 0.72, "vary": 0.35}))
    return lines


def _emit_foliage(op, idx):
    preset = op.get("preset", "twilight_forest")
    nm = check_safe_ident(op.get("name", f"fol{idx}"), "foliage.name")
    rng = random.Random(int(op.get("seed", 7721)))
    t_preset = op.get("terrain_preset", "valley" if preset == "twilight_forest" else "diorama")
    h_fn = make_height_fn(t_preset, op.get("terrain_params"))
    clear_boxes = op.get("clear_boxes") or []

    bark_parts = []
    leaf_pts_a, leaf_pts_b = [], []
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
        bark_parts.append(f'tube([{",".join(_r3(p) for p in trunk_pts)}],r=[{th*0.07:.3f},{th*0.052:.3f},{th*0.034:.3f},{th*0.014:.3f}],segs=7)')
        n_limbs = 7 if preset == "twilight_forest" else 5
        for b in range(n_limbs):
            ang = tau * (b * 0.618 + ti * 0.29)
            kh = 0.44 + b * (0.44 / n_limbs)
            reach = tr * (0.42 + 0.14 * sin(b * 2.5))
            ctr = (tx + reach * cos(ang), ty + reach * sin(ang), tz + th * (kh + 0.22))
            start = (tx + 0.02, ty, tz + th * kh * 0.88)
            bark_parts.append(f'tube([{_r3(start)},{_r3(ctr)}],r=[{th*0.025:.3f},{th*0.008:.3f}],segs=5)')
            canopy_centers.append((ctr[0], ctr[1], ctr[2], tr * 0.32, th * 0.16))
            n_cl = 15 if preset == "twilight_forest" else (22 if preset == "canopy_hero" else 11)
            for k in range(n_cl):
                a = rng.uniform(0, tau)
                rr = tr * 0.38 * sqrt(rng.random())
                dz = rng.uniform(-th * 0.14, th * 0.16)
                px, py, pz = ctr[0] + rr * cos(a), ctr[1] + rr * sin(a), ctr[2] + dz
                (leaf_pts_a if (k + b) % 2 == 0 else leaf_pts_b).append((px, py, pz))

    lines = []
    if bark_parts:
        lines.append(f'fx_bark_{nm} = join({",".join(bark_parts)}) | ' + _mat_str(f"m_{nm}_bark", {"color": "#2c2325", "color2": "#5f4c45", "shader": "noise", "scale": 8, "roughness": 0.84}))
    if preset == "twilight_forest":
        ra, rb = 0.145, 0.125
        ca1, ca2 = "#16382f", "#36735b"
        cb1, cb2 = "#193529", "#468057"
    elif preset == "canopy_hero":
        ra, rb = 0.125, 0.105
        ca1, ca2 = "#1c5a3e", "#4ab075"
        cb1, cb2 = "#267047", "#62c280"
    else:
        ra, rb = 0.13, 0.115
        ca1, ca2 = "#1b573c", "#429668"
        cb1, cb2 = "#256d45", "#5cb074"
    if leaf_pts_a:
        lines.append(f'fx_leaf_a_{nm} = sphere({ra},segs=9,rings=6,at=[{",".join(_r3(p) for p in leaf_pts_a)}]) | ' + _mat_str(f"m_{nm}_la", {"color": ca1, "color2": ca2, "shader": "noise", "scale": 6, "bump": 0.25, "roughness": 0.58, "vary": 0.35}))
    if leaf_pts_b:
        lines.append(f'fx_leaf_b_{nm} = sphere({rb},segs=9,rings=6,at=[{",".join(_r3(p) for p in leaf_pts_b)}]) | ' + _mat_str(f"m_{nm}_lb", {"color": cb1, "color2": cb2, "shader": "noise", "scale": 6, "bump": 0.22, "roughness": 0.56, "vary": 0.35}))
    return lines, canopy_centers


def _make_label_asset(asset_dir, nm, text, color_hex, size):
    """Write a UV-mapped 4-vertex OBJ quad + crisp Cyrillic PNG texture for Bob."""
    check_safe_ident(nm, "label_3d.name")
    check_hex_color(color_hex, "label_3d.color")
    asset_dir = Path(asset_dir).resolve()
    w_px, h_px = 512, 192
    im = Image.new("RGB", (w_px, h_px), (22, 26, 44))
    dr = ImageDraw.Draw(im)
    fsize = 54 if len(text) > 10 else 78
    font = ImageFont.truetype(str(FONT_PATH), fsize) if FONT_PATH.exists() else ImageFont.load_default()
    hx = color_hex.lstrip("#")
    rgb = tuple(int(hx[i : i + 2], 16) for i in (0, 2, 4))
    # Subtle LED accent bar along top edge
    dr.rectangle([16, 10, w_px - 16, 22], fill=rgb)
    dr.text((w_px // 2, h_px // 2 + 8), text, font=font, fill=rgb, anchor="mm")
    png_path = (asset_dir / f"{nm}.png").resolve()
    obj_path = (asset_dir / f"{nm}.obj").resolve()
    if png_path.parent != asset_dir or obj_path.parent != asset_dir:
        raise ValueError("Unsafe label asset path")
    im.save(png_path)

    hw = min(0.71, max(0.62, float(size) * max(3.0, len(text) * 0.50)))
    hh = 0.23
    obj_txt = (
        f"v {-hw:.4f} {-hh:.4f} 0.0\n"
        f"v {hw:.4f} {-hh:.4f} 0.0\n"
        f"v {hw:.4f} {hh:.4f} 0.0\n"
        f"v {-hw:.4f} {hh:.4f} 0.0\n"
        "vt 0.0 0.0\n"
        "vt 1.0 0.0\n"
        "vt 1.0 1.0\n"
        "vt 0.0 1.0\n"
        "vn 0.0 0.0 1.0\n"
        "f 1/1/1 2/2/1 3/3/1 4/4/1\n"
    )
    obj_path.write_text(obj_txt)
    return str(obj_path), str(png_path)


def compile_bob_fx(doc, asset_dir, num_fn, vec_fn):
    """Compile a full solid scene with v1.1 blender_ops into pure Bob-Pipe code (NO Blender)."""
    ops = doc.get("blender_ops") or []
    asset_dir = Path(asset_dir)
    asset_dir.mkdir(parents=True, exist_ok=True)
    lines = []

    # Track keyframe rig parenting so UAV parts fly together + rotors spin locally
    rig_by_target = {}
    spin_by_target = {}
    emitter_expr_map = {}

    for ki, op in enumerate(ops):
        if op["op"] != "keyframe":
            continue
        pth = op.get("path") or []
        rname = check_safe_ident(op.get("parent_empty") or f"rig{ki}", "keyframe.parent_empty")
        if pth:
            pos_keys = ",".join(f'({float(k["t"]):.4f},{_r3(k["at"])})' for k in pth)
            lines.append(f'def _rig_{rname}_pos(t) = keys(t,[{pos_keys}],ease="smooth")')
            rot_entries = []
            for k in pth:
                if "look" in k:
                    dx = k["look"][0] - k["at"][0]
                    dy = k["look"][1] - k["at"][1]
                    yaw = math.degrees(math.atan2(-dx, dy))
                else:
                    yaw = 0.0
                bk = float(k.get("bank", 0.0))
                rot_entries.append(f'({float(k["t"]):.4f},(0,{bk:.3f},{yaw:.3f}))')
            lines.append(f'def _rig_{rname}_rot(t) = keys(t,[{",".join(rot_entries)}],ease="smooth")')
            for tg in op.get("targets") or []:
                rig_by_target[tg] = rname
                emitter_expr_map[tg] = f"_rig_{rname}_pos(t)"
        if op.get("spin"):
            sp = op["spin"]
            axis = sp.get("axis", "z")
            dps = float(sp.get("deg_per_sec", 720))
            for sid in (sp.get("ids") or ([sp["id"]] if sp.get("id") else [])):
                spin_by_target[sid] = (axis, dps)

    # Emit CAD objects from doc["objects"] with full PBR/emission + rig/spin transforms
    from agent3d.materials import emit_material
    from agent3d.solid import compile_doc

    nodes = compile_doc(doc)
    items = doc.get("objects") or {}
    for name, o in nodes.items():
        if o.get("imported"):
            continue
        item = items[name]
        expr = o["code"]
        mat_expr, fur_expr, _, _ = emit_material(name, item, num_fn)
        if name in spin_by_target:
            ax, dps = spin_by_target[name]
            vec_rot = {"x": f"({dps}*t,0,0)", "y": f"(0,{dps}*t,0)", "z": f"(0,0,{dps}*t)"}[ax]
            expr += f" | rot{vec_rot}"
        # Apply static object rotation & placement
        if "rotate" in item:
            rx, ry, rz = vec_fn(item["rotate"], 3)
            expr += f" | rot({rx},{ry},{rz})"
        ctr = tuple(round(c, 5) for c in o["center"])
        if any(abs(c) > 1e-6 for c in ctr):
            expr += f" | move{ctr}"
        if name in rig_by_target:
            rn = rig_by_target[name]
            expr += f" | rot(_rig_{rn}_rot(t)) | move(_rig_{rn}_pos(t))"
            # Refine emitter exact offset for uav_lens
            if name == "uav_lens":
                emitter_expr_map[name] = f"_rig_{rn}_pos(t)"
        expr += " | " + mat_expr
        if fur_expr:
            expr += " | " + fur_expr
        lines.append(f"p_{name} = {expr}")

    # Collect terrain preset/params + canopy centers for analytical point cloud placement
    terrain_preset = "valley"
    terrain_params = {}
    canopy_centers = []
    terrain_bounds = None

    for idx, op in enumerate(ops):
        kind = op["op"]
        if kind == "terrain_slab":
            terrain_preset = op.get("preset", "valley")
            terrain_params = {"height_scale": op.get("height_scale", 1.0), **(op.get("river") or {})}
            terrain_bounds = op["bounds"]
            lines.extend(_emit_terrain_slab(op, idx))
        elif kind == "foliage":
            flines, c_ctrs = _emit_foliage(op, idx)
            lines.extend(flines)
            canopy_centers.extend(c_ctrs)
        elif kind == "label_3d":
            nm = check_safe_ident(op.get("name", f"lbl{idx}"), "label_3d.name")
            obj_p, _ = _make_label_asset(asset_dir, nm, op["text"], op.get("color", "#ffd565"), op.get("size", 0.18))
            at = op["at"]
            rev = op.get("reveal")
            s_expr = ""
            if rev:
                t0, t1 = float(rev[0]), float(rev[1])
                s_expr = f" | scale(clamp((t-{t0:.3f})/max(0.05,{t1-t0:.3f}),0.01,1.0))"
            lines.append(
                f'fx_lbl_{nm} = load("{obj_p}"){s_expr} | move({_r3((at[0], at[1], at[2] + 0.008))}) | '
                + _mat_str(f"m_lbl_{nm}", {"texture": f"{nm}.png", "emissive": "#ffffff", "emission": 1.35, "roughness": 0.32})
            )
        elif kind == "beam_sweep":
            mode = op["mode"]
            nm = check_safe_ident(op.get("name", f"b{idx}"), "beam_sweep.name")
            cols = op.get("colors") or {}
            if mode == "lidar_pulses":
                h_fn = make_height_fn(terrain_preset, terrain_params)
                em_id = op.get("emitter_id")
                em_fn = emitter_expr_map.get(em_id) or _r3(op.get("emitter_pos", [0.8, 1.2, 4.4]))
                for bi, (tg, (ta, tb)) in enumerate(zip(op["targets"], op["phases"])):
                    tx, ty, tz = float(tg[0]), float(tg[1]), float(tg[2])
                    # Snap to higher of ground/target hint (so bridge/roof hits stay above surface)
                    pt = (tx, ty, max(tz, h_fn(tx, ty) + 0.08))
                    dur = max(0.18, tb - ta)
                    # Guide ray visible during pulse window
                    lines.append(f'_em_{nm}_{bi} = {em_fn}')
                    lines.append(
                        f'fx_guide_{nm}_{bi} = tube([_em_{nm}_{bi},{_r3(pt)}],r=0.009,segs=6) '
                        f'| scale(1.0 if t>={ta:.3f} and t<={tb+0.25:.3f} else 0.001) '
                        f'| move(0,0,0 if t>={ta:.3f} and t<={tb+0.25:.3f} else -40) '
                        + '| ' + _mat_str(f"m_gd_{nm}_{bi}", {"color": "#7fd4ff", "emissive": "#6ec8ff", "emission": 2.0})
                    )
                    # Outbound gold packet sliding along [em -> pt]
                    u0 = f'clamp((t-{ta:.3f})/{dur*0.52:.3f}-0.30,0.0,0.92)'
                    u1 = f'clamp((t-{ta:.3f})/{dur*0.52:.3f},0.06,1.0)'
                    act_o = f'(t>={ta:.3f} and t<={ta+dur*0.75:.3f})'
                    lines.append(
                        f'fx_bo_{nm}_{bi} = tube([lerp(_em_{nm}_{bi},{_r3(pt)},{u0}),lerp(_em_{nm}_{bi},{_r3(pt)},{u1})],r=0.022,segs=8) '
                        f'| move(0,0,0 if {act_o} else -40) '
                        + '| ' + _mat_str(f"m_bo_{nm}_{bi}", {"color": cols.get("out", "#ffe2a6"), "emissive": cols.get("out", "#ffe2a6"), "emission": 8.0})
                    )
                    # Return cyan packet sliding [pt -> em]
                    tr0 = ta + dur * 0.45
                    v0 = f'clamp((t-{tr0:.3f})/{dur*0.52:.3f}-0.30,0.0,0.92)'
                    v1 = f'clamp((t-{tr0:.3f})/{dur*0.52:.3f},0.06,1.0)'
                    act_r = f'(t>={tr0:.3f} and t<={tb+0.28:.3f})'
                    lines.append(
                        f'fx_br_{nm}_{bi} = tube([lerp({_r3(pt)},_em_{nm}_{bi},{v0}),lerp({_r3(pt)},_em_{nm}_{bi},{v1})],r=0.019,segs=8) '
                        f'| move(0,0,0 if {act_r} else -40) '
                        + '| ' + _mat_str(f"m_br_{nm}_{bi}", {"color": cols.get("ret", "#72ecff"), "emissive": cols.get("ret", "#72ecff"), "emission": 7.0})
                    )
                    # Surface impact marker + footprint ring
                    thit = ta + dur * 0.46
                    lines.append(
                        f'fx_hit_{nm}_{bi} = sphere(0.075,segs=10,rings=8,at={_r3(pt)}) '
                        f'| move(0,0,0 if t>={thit:.3f} else -40) '
                        + '| ' + _mat_str(f"m_ht_{nm}_{bi}", {"color": "#ffe2a6", "emissive": "#ffda85", "emission": 6.0})
                    )
                    lines.append(
                        f'fx_rng_{nm}_{bi} = torus(0.32,0.014,segs=28,rings=8,at={_r3((pt[0], pt[1], pt[2]+0.02))}) '
                        f'| move(0,0,0 if t>={thit:.3f} and t<={tb+0.7:.3f} else -40) '
                        + '| ' + _mat_str(f"m_rg_{nm}_{bi}", {"color": cols.get("ring", "#8cd8ff"), "emissive": cols.get("ring", "#8cd8ff"), "emission": 4.2})
                    )
            elif mode == "hag_gauges":
                h_fn = make_height_fn(op.get("terrain_preset", "ridge"), op.get("terrain_params"))
                xs = op.get("hag_xs", [-1.85, 1.55])
                yy = float(op.get("hag_y", -1.15))
                zs = float(op.get("hag_z", 2.48))
                rcols = [cols.get("a", "#ffd565"), cols.get("b", "#a79cf8")]
                for i, xx in enumerate(xs):
                    gz = h_fn(xx, yy) + 0.04
                    t0, t1 = 0.8 + i * 0.25, 2.0 + i * 0.25
                    lines.append(
                        f'fx_hag_top_{nm}_{i} = sphere(0.095,segs=14,rings=10,at=({_r3((xx, yy, zs))})) | '
                        + _mat_str(f"m_htop_{nm}_{i}", {"color": "#f4eeff", "emissive": "#f0e8ff", "emission": 5.0})
                    )
                    # Vertical gauge growing from top down to exact terrain height
                    lines.append(
                        f'fx_hag_rod_{nm}_{i} = tube([({xx:.4f},{yy:.4f},{zs:.4f}),({xx:.4f},{yy:.4f},lerp({zs-0.02:.4f},{gz:.4f},clamp((t-{t0:.3f})/{t1-t0:.3f},0.0,1.0)))],r=0.028,segs=10) | '
                        + _mat_str(f"m_hrod_{nm}_{i}", {"color": rcols[i % 2], "emissive": rcols[i % 2], "emission": 4.5})
                    )
                    lines.append(
                        f'fx_hag_ring_{nm}_{i} = torus(0.17,0.016,segs=28,rings=8,at=({xx:.4f},{yy:.4f},{gz:.4f})) '
                        f'| move(0,0,0 if t>={t1-0.25:.3f} else -40) | '
                        + _mat_str(f"m_hrg_{nm}_{i}", {"color": rcols[i % 2], "emissive": rcols[i % 2], "emission": 4.0})
                    )
                dash_parts = []
                for k in range(16):
                    x0 = _lerp(xs[0], xs[1], k / 16)
                    x1 = _lerp(xs[0], xs[1], (k + 0.56) / 16)
                    dash_parts.append(f'tube([({x0:.4f},{yy:.4f},{zs:.4f}),({x1:.4f},{yy:.4f},{zs:.4f})],r=0.015,segs=6)')
                lines.append(f'fx_hag_z_{nm} = join({",".join(dash_parts)}) | ' + _mat_str(f"m_hz_{nm}", {"color": "#f4eeff", "emissive": "#f0e8ff", "emission": 4.5}))
            elif mode == "ring_contours":
                h_fn = make_height_fn(op.get("terrain_preset", "ridge"), op.get("terrain_params"))
                cx, cy = op.get("center", [-0.55, 0.35])[:2]
                lines.append(
                    f'fx_anc_{nm} = sphere(0.095,segs=14,rings=10,at={_r3((cx, cy, h_fn(cx, cy)+0.11))}) | '
                    + _mat_str(f"m_anc_{nm}", {"color": cols.get("anchor", "#ffd565"), "emissive": cols.get("anchor", "#ffd565"), "emission": 6.0})
                )
                for ri, r_spec in enumerate(op["radii"]):
                    rad = float(r_spec["r"])
                    t0 = float(r_spec["t0"])
                    col = r_spec.get("color", "#bd9ef5")
                    pts = [(cx + rad * cos(tau * j / 48), cy + rad * sin(tau * j / 48), h_fn(cx + rad * cos(tau * j / 48), cy + rad * sin(tau * j / 48)) + 0.11) for j in range(49)]
                    lines.append(
                        f'fx_rc_{nm}_{ri} = tube([{",".join(_r3(p) for p in pts)}],r=0.019,segs=7) '
                        f'| move(0,0,0 if t>={t0:.3f} else -40) | '
                        + _mat_str(f"m_rc_{nm}_{ri}", {"color": col, "emissive": col, "emission": 4.4})
                    )
            elif mode == "conflict_arcs":
                ox, oy, oz = (float(v) for v in op["origin"])
                lines.append(
                    f'fx_cpt_{nm} = sphere(0.095,segs=14,rings=10,at={_r3((ox, oy, oz))}) | '
                    + _mat_str(f"m_cpt_{nm}", {"color": cols.get("origin", "#ffd565"), "emissive": cols.get("origin", "#ffd565"), "emission": 6.0})
                )
                for ei, ep in enumerate(op["endpoints"]):
                    ex, ey, ez = (float(v) for v in ep["at"])
                    col = ep["color"]
                    t0 = 0.6 + ei * 0.28
                    arc_pts = []
                    for k in range(25):
                        u = k / 24
                        ux = _lerp(ox, ex, u)
                        uy = _lerp(oy, ey, u)
                        uz = _lerp(oz, ez, u) + 0.38 * sin(math.pi * u)
                        arc_pts.append((ux, uy, uz))
                    lines.append(
                        f'fx_arc_{nm}_{ei} = tube([{",".join(_r3(p) for p in arc_pts)}],r=0.025,segs=8) '
                        f'| move(0,0,0 if t>={t0:.3f} else -40) | '
                        + _mat_str(f"m_arc_{nm}_{ei}", {"color": col, "emissive": col, "emission": 5.0})
                    )
                    lines.append(
                        f'fx_aend_{nm}_{ei} = sphere(0.125,segs=14,rings=10,at={_r3((ex, ey, ez))}) '
                        f'| move(0,0,0 if t>={t0+0.6:.3f} else -40) | '
                        + _mat_str(f"m_aend_{nm}_{ei}", {"color": col, "emissive": col, "emission": 5.5})
                    )
        elif kind == "point_cloud":
            nm = check_safe_ident(op.get("name", f"pc{idx}"), "point_cloud.name")
            rng = random.Random(int(op.get("seed", 9913)))
            h_fn = make_height_fn(terrain_preset, terrain_params)
            rev = op.get("reveal") or {"mode": "static"}
            rmode = rev.get("mode", "static")
            t0 = float(rev.get("start_s", 0.3))
            t1 = float(rev.get("end_s", 3.1))
            drop_z = float(rev.get("drop_z", 1.6))
            r_ctr = rev.get("center", [0.0, 0.0, 0.0])
            bx0, bx1, by0, by1 = op.get("bounds") or terrain_bounds or [-3.5, 3.5, -2.5, 2.5]

            # Gather CAD roof tops for building point clouds
            roof_boxes = []
            for oid, ospec in items.items():
                if any(k in oid for k in ("pump_roof", "house_roof", "pavilion_glass")):
                    at = ospec.get("at", [0, 0, 0])
                    sh = ospec.get("shape", [])
                    sx = float(sh[1]) if len(sh) > 1 and isinstance(sh[1], (int, float)) else 1.2
                    sy = float(sh[2]) if len(sh) > 2 and isinstance(sh[2], (int, float)) else 1.0
                    roof_boxes.append((at[0], at[1], sx * 0.45, sy * 0.45, at[2] + 0.14))

            for si, sc in enumerate(op["sources"]):
                cls = check_safe_ident(sc["class"], "point_cloud.class")
                col = sc.get("color", "#8fde9f")
                emit = float(sc.get("emission", 2.4))
                rad = float(sc.get("radius", 0.032))
                max_p = min(320, int(sc.get("max_points", 240)))
                targets = sc.get("targets") or []
                t_str = " ".join(targets)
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
                if not pts:
                    continue
                if rmode == "static":
                    lines.append(f'fx_pc_{nm}_{cls} = sphere({rad:.3f},segs=7,rings=5,at=[{",".join(_r3(p) for p in pts)}]) | ' + _mat_str(f"m_pc_{nm}_{cls}", {"color": col, "emissive": col, "emission": emit}))
                elif rmode == "drop":
                    u_f = si / max(1, len(op["sources"]))
                    ti0 = _lerp(t0, t1, u_f * 0.55)
                    ti1 = ti0 + 0.85
                    lines.append(
                        f'fx_pc_{nm}_{cls} = sphere({rad:.3f},segs=7,rings=5,at=[{",".join(_r3(p) for p in pts)}]) '
                        f'| move(0,0,lerp({drop_z:.3f},0.0,clamp((t-{ti0:.3f})/{ti1-ti0:.3f},0.0,1.0))) | '
                        + _mat_str(f"m_pc_{nm}_{cls}", {"color": col, "emissive": col, "emission": emit})
                    )
                else:
                    # Batch reveal into 8 temporal waves for crisp scanning/radial motion
                    n_b = 8
                    if rmode == "sweep_x":
                        vals = [p[0] for p in pts]
                    elif rmode == "sweep_y":
                        vals = [p[1] for p in pts]
                    else:
                        vals = [math.hypot(p[0] - r_ctr[0], p[1] - r_ctr[1]) for p in pts]
                    vmin, vmax = min(vals), max(vals)
                    vspan = max(1e-4, vmax - vmin)
                    buckets = [[] for _ in range(n_b)]
                    for p, v in zip(pts, vals):
                        buckets[min(n_b - 1, int(((v - vmin) / vspan) * n_b))].append(p)
                    for bi_i, bpts in enumerate(buckets):
                        if not bpts:
                            continue
                        t_in = _lerp(t0, t1, bi_i / max(1, n_b - 1))
                        lines.append(
                            f'fx_pc_{nm}_{cls}_{bi_i} = sphere({rad:.3f},segs=7,rings=5,at=[{",".join(_r3(p) for p in bpts)}]) '
                            f'| move(0,0,0 if t>={t_in:.3f} else -40) | '
                            + _mat_str(f"m_pc_{nm}_{cls}", {"color": col, "emissive": col, "emission": emit})
                        )

            if op.get("noise"):
                ns = op["noise"]
                nc = min(100, int(ns.get("count", 60)))
                (x0, x1), (y0, y1), (z0, z1) = ns["bounds"]
                nr = float(ns.get("radius", 0.036))
                npts = [(rng.uniform(x0, x1), rng.uniform(y0, y1), rng.uniform(z0, z1)) for _ in range(nc)]
                ncol = ns.get("color", "#f8a1c7")
                nemit = float(ns.get("emission", 3.0))
                t_in = _lerp(t0, t1, 0.72) if rmode != "static" else 0.0
                mv = "" if rmode == "static" else f" | move(0,0,0 if t>={t_in:.3f} else -40)"
                lines.append(f'fx_pc_{nm}_noise = sphere({nr:.3f},segs=7,rings=5,at=[{",".join(_r3(p) for p in npts)}]){mv} | ' + _mat_str(f"m_pc_{nm}_n", {"color": ncol, "emissive": ncol, "emission": nemit}))

    return "\n".join(lines) + "\n"
