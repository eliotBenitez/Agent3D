"""Manifold3d primitive & constructor builders for mode=solid scenes."""

from __future__ import annotations

import math

import manifold3d as m3d
import numpy as np
import trimesh as tm
from shapely.geometry import Polygon as ShpPolygon


def _manifold_to_vf(man: m3d.Manifold):
    mesh = man.to_mesh()
    verts = np.asarray(mesh.vert_properties[:, :3], dtype=np.float64)
    faces = np.asarray(mesh.tri_verts, dtype=np.int64)
    return verts, faces


def _vf_to_manifold(verts, faces) -> m3d.Manifold:
    v = np.asarray(verts, dtype=np.float32)
    f = np.asarray(faces, dtype=np.uint32)
    if len(v) == 0 or len(f) == 0:
        return m3d.Manifold()
    m = m3d.Manifold(m3d.Mesh(vert_properties=v, tri_verts=f))
    if m.status() != m3d.Error.NoError:
        t = tm.Trimesh(vertices=np.asarray(verts, dtype=np.float64), faces=f, process=True)
        tm.repair.fix_normals(t)
        tm.repair.fix_winding(t)
        t.merge_vertices()
        m = m3d.Manifold(
            m3d.Mesh(
                vert_properties=np.asarray(t.vertices, dtype=np.float32),
                tri_verts=np.asarray(t.faces, dtype=np.uint32),
            )
        )
    return m


def _poly_area2d(pts):
    n = len(pts)
    return 0.5 * sum(
        pts[i][0] * pts[(i + 1) % n][1] - pts[(i + 1) % n][0] * pts[i][1]
        for i in range(n)
    )


def _ensure_ccw(pts):
    p = [(float(x), float(y)) for x, y in pts]
    if _poly_area2d(p) < 0:
        p.reverse()
    return p


def _cross_section(outer, holes=None) -> m3d.CrossSection:
    cs = m3d.CrossSection([_ensure_ccw(outer)])
    if holes:
        for h in holes:
            cs = cs - m3d.CrossSection([_ensure_ccw(h)])
    return cs


def _parallel_transport_frames(pts):
    n = len(pts)
    pts = np.asarray(pts, dtype=np.float64)
    tangents = np.zeros_like(pts)
    for i in range(n):
        if i == 0:
            t = pts[1] - pts[0]
        elif i == n - 1:
            t = pts[-1] - pts[-2]
        else:
            t = pts[i + 1] - pts[i - 1]
        ln = np.linalg.norm(t)
        tangents[i] = t / ln if ln > 1e-12 else np.array([0.0, 0.0, 1.0])

    t0 = tangents[0]
    ref = np.array([0.0, 0.0, 1.0]) if abs(t0[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    n0 = np.cross(t0, ref)
    n0 /= np.linalg.norm(n0)
    b0 = np.cross(t0, n0)
    normals = [n0]
    binormals = [b0]
    for i in range(1, n):
        t_prev = tangents[i - 1]
        t_curr = tangents[i]
        v = np.cross(t_prev, t_curr)
        c = float(np.clip(np.dot(t_prev, t_curr), -1.0, 1.0))
        if np.linalg.norm(v) < 1e-10:
            n_curr = normals[-1].copy()
        else:
            axis = v / np.linalg.norm(v)
            angle = math.acos(c)
            n_prev = normals[-1]
            n_curr = (
                n_prev * math.cos(angle)
                + np.cross(axis, n_prev) * math.sin(angle)
                + axis * np.dot(axis, n_prev) * (1.0 - math.cos(angle))
            )
            n_curr /= np.linalg.norm(n_curr)
        b_curr = np.cross(t_curr, n_curr)
        b_curr /= max(1e-12, np.linalg.norm(b_curr))
        normals.append(n_curr)
        binormals.append(b_curr)
    return pts, tangents, np.asarray(normals), np.asarray(binormals)


def _catmull_rom(pts, total_n):
    p = np.asarray(pts, dtype=np.float64)
    if len(p) < 2 or total_n <= len(p):
        return p
    if len(p) == 2:
        ts = np.linspace(0.0, 1.0, total_n)
        return p[0][None, :] * (1.0 - ts[:, None]) + p[1][None, :] * ts[:, None]
    ext = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    segs = len(p) - 1
    out = []
    for k in range(total_n):
        u = k / (total_n - 1) * segs
        i = min(int(u), segs - 1)
        t = u - i
        p0, p1, p2, p3 = ext[i], ext[i + 1], ext[i + 2], ext[i + 3]
        t2, t3 = t * t, t * t * t
        pt = 0.5 * (
            (2.0 * p1)
            + (-p0 + p2) * t
            + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
            + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
        )
        out.append(pt)
    return np.asarray(out, dtype=np.float64)


def _skin_rings(rings, closed=False, cap_ends=True):
    """Build a watertight triangle mesh from a sequence of equal-length 3D rings."""
    n_rings = len(rings)
    m = len(rings[0])
    verts = [tuple(p) for ring in rings for p in ring]
    faces = []
    seg_count = n_rings if closed else n_rings - 1
    for i in range(seg_count):
        ni = (i + 1) % n_rings
        b0 = i * m
        b1 = ni * m
        for j in range(m):
            nj = (j + 1) % m
            faces.append((b0 + j, b0 + nj, b1 + nj))
            faces.append((b0 + j, b1 + nj, b1 + j))
    if not closed and cap_ends:
        c0 = len(verts)
        verts.append(tuple(np.mean(rings[0], axis=0)))
        for j in range(m):
            nj = (j + 1) % m
            faces.append((c0, nj, j))
        c1 = len(verts)
        verts.append(tuple(np.mean(rings[-1], axis=0)))
        b_last = (n_rings - 1) * m
        for j in range(m):
            nj = (j + 1) % m
            faces.append((c1, b_last + j, b_last + nj))
    v = np.asarray(verts, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    t = tm.Trimesh(vertices=v, faces=f, process=False)
    if t.volume < 0:
        f = f[:, [0, 2, 1]]
    return _vf_to_manifold(v, f)


def _resample_poly_2d(pts, target_n):
    p = np.asarray(_ensure_ccw(pts), dtype=np.float64)
    closed = np.vstack([p, p[0]])
    lens = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    cum = np.r_[0.0, np.cumsum(lens)]
    total = cum[-1]
    if total < 1e-12:
        return np.repeat(p[:1], target_n, axis=0)
    ds = np.linspace(0.0, total, target_n, endpoint=False)
    xs = np.interp(ds, cum, closed[:, 0])
    ys = np.interp(ds, cum, closed[:, 1])
    return np.column_stack([xs, ys])


def _make_gear_manifold(teeth, module, h, bore=0.0):
    rp = 0.5 * teeth * module
    ra = rp + module
    rf = max(0.05 * module, rp - 1.25 * module)
    pitch_angle = math.tau / teeth
    pts = []
    for i in range(teeth):
        a0 = i * pitch_angle
        half_root = 0.30 * pitch_angle
        half_pitch = 0.24 * pitch_angle
        half_tip = 0.14 * pitch_angle
        for ang, r in (
            (a0 - half_root, rf),
            (a0 - half_pitch, rp),
            (a0 - half_tip, ra),
            (a0 + half_tip, ra),
            (a0 + half_pitch, rp),
            (a0 + half_root, rf),
        ):
            pts.append((r * math.cos(ang), r * math.sin(ang)))
    cs = m3d.CrossSection([_ensure_ccw(pts)])
    if bore > 0:
        cs = cs - m3d.CrossSection.circle(bore * 0.5, quality=64)
    return cs.extrude(h).translate([0.0, 0.0, -h * 0.5])


def _make_thread_manifold(r_minor, r_major, pitch, turns, segs=24):
    total_h = pitch * turns
    core = m3d.Manifold.cylinder(total_h, r_minor, r_minor, quality=segs, center=False)
    steps = max(8, int(round(turns * segs)))
    ri = r_minor * 0.92
    ro = r_major
    hz = pitch * 0.44
    rings = []
    for i in range(steps + 1):
        ang = (i / segs) * math.tau
        zc = (i / segs) * pitch
        ca, sa = math.cos(ang), math.sin(ang)
        z_bot = max(0.0, zc - hz)
        z_top = min(total_h, zc + hz)
        z_mid = 0.5 * (z_bot + z_top)
        rings.append(
            np.array(
                [
                    [ri * ca, ri * sa, z_bot],
                    [ro * ca, ro * sa, z_mid],
                    [ri * ca, ri * sa, z_top],
                ],
                dtype=np.float64,
            )
        )
    ridge = _skin_rings(rings, closed=False, cap_ends=True)
    return core + ridge


def _make_text3d_manifold(txt, size, depth):
    from PIL import Image, ImageDraw, ImageFont
    from skimage.measure import find_contours

    px_h = 96
    font = None
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
    ):
        try:
            font = ImageFont.truetype(path, px_h)
            break
        except OSError:
            pass
    if font is None:
        font = ImageFont.load_default()
    tmp = Image.new("L", (16, 16), 0)
    drw = ImageDraw.Draw(tmp)
    bbox = drw.textbbox((0, 0), txt, font=font)
    tw = max(8, bbox[2] - bbox[0] + 16)
    th = max(8, bbox[3] - bbox[1] + 16)
    img = Image.new("L", (tw, th), 0)
    drw = ImageDraw.Draw(img)
    drw.text((8 - bbox[0], 8 - bbox[1]), txt, fill=255, font=font)
    arr = np.asarray(img, dtype=np.float32)
    scale = size / max(1.0, float(bbox[3] - bbox[1]))
    contours = find_contours(arr, 127.0)
    polys = []
    for c in contours:
        if len(c) < 4:
            continue
        pts = [((col - tw * 0.5) * scale, (th * 0.5 - row) * scale) for row, col in c]
        if len(pts) >= 3:
            p = ShpPolygon(pts).buffer(0)
            if not p.is_empty and p.area > 1e-8:
                polys.append(p)
    if not polys:
        return m3d.Manifold.cube([size * max(1, len(txt)) * 0.5, size, depth], center=False).translate(
            [-size * max(1, len(txt)) * 0.25, -size * 0.5, 0.0]
        )
    merged = polys[0]
    for p in polys[1:]:
        merged = merged.symmetric_difference(p)
    merged = merged.buffer(0)
    parts = list(merged.geoms) if hasattr(merged, "geoms") else [merged]
    cs_list = []
    for poly in parts:
        if poly.geom_type != "Polygon" or poly.area < 1e-8:
            continue
        ext = list(poly.exterior.coords)[:-1]
        holes = [list(r.coords)[:-1] for r in poly.interiors]
        if len(ext) >= 3:
            cs_list.append(_cross_section(ext, holes))
    if not cs_list:
        return m3d.Manifold.cube([size, size, depth], center=False).translate([-size * 0.5, -size * 0.5, 0.0])
    cs = cs_list[0]
    for c in cs_list[1:]:
        cs = cs + c
    return cs.extrude(depth)


def _box_mesh(dx, dy, dz):
    man = m3d.Manifold.cube([float(dx), float(dy), float(dz)], center=True)
    return _manifold_to_vf(man)


def _cyl_mesh(r, h):
    man = m3d.Manifold.cylinder(float(h), float(r), float(r), quality=64, center=True)
    return _manifold_to_vf(man)


def build_shape_manifold(spec, num, vec, build_recipe_fn) -> m3d.Manifold:
    """Compile a shape AST list into a Z-up Manifold."""
    kind, *args = spec
    if kind == "box":
        dx, dy, dz = (float(x) for x in vec(args, 3))
        return m3d.Manifold.cube([dx, dy, dz], center=True)
    if kind == "cylinder":
        r, h = (float(x) for x in vec(args, 2))
        return m3d.Manifold.cylinder(h, r, r, quality=64, center=True)
    if kind == "cone":
        r0, r1, h = (float(x) for x in vec(args, 3))
        return m3d.Manifold.cylinder(h, r0, r1, quality=64, center=True)
    if kind == "sphere":
        (r,) = (float(x) for x in vec(args, 1))
        return m3d.Manifold.sphere(r, quality=64)
    if kind == "torus":
        R, r = (float(x) for x in vec(args, 2))
        cs = m3d.CrossSection.circle(r, quality=32).translate([R, 0.0])
        return cs.revolve(quality=64)
    if kind == "extrude":
        outer = [tuple(float(c) for c in vec(p, 2)) for p in args[0]]
        if isinstance(args[1], list):
            z0, z1 = (float(x) for x in vec(args[1], 2))
            h = z1 - z0
        else:
            z0 = 0.0
            h = float(num(args[1]))
        holes = None
        if len(args) == 3 and args[2]:
            holes = [[tuple(float(c) for c in vec(p, 2)) for p in hole] for hole in args[2]]
        cs = _cross_section(outer, holes)
        man = cs.extrude(h)
        if z0 != 0.0:
            man = man.translate([0.0, 0.0, z0])
        return man
    if kind == "revolve":
        pts = [tuple(float(c) for c in vec(p, 2)) for p in args[0]]
        cs = m3d.CrossSection([_ensure_ccw(pts)])
        return cs.revolve(quality=64)
    if kind == "loft":
        secs = [(float(num(s[0])), [tuple(float(c) for c in vec(p, 2)) for p in s[1]]) for s in args[0]]
        n_pts = max(16, max(len(poly) for _, poly in secs))
        rings = []
        for z, poly in secs:
            rp = _resample_poly_2d(poly, n_pts)
            rings.append(np.column_stack([rp[:, 0], rp[:, 1], np.full(n_pts, z)]))
        return _skin_rings(rings, closed=False, cap_ends=True)
    if kind == "tube":
        pts = [tuple(float(c) for c in vec(p, 3)) for p in args[0]]
        if isinstance(args[1], list):
            radii = [float(x) for x in vec(args[1], len(pts))]
        else:
            r = float(num(args[1]))
            radii = [r] * len(pts)
        p_arr, _, norms, binorms = _parallel_transport_frames(pts)
        segs = 16
        angles = np.linspace(0.0, math.tau, segs, endpoint=False)
        ca, sa = np.cos(angles), np.sin(angles)
        rings = [
            p_arr[i][None, :]
            + (norms[i][None, :] * ca[:, None] + binorms[i][None, :] * sa[:, None]) * radii[i]
            for i in range(len(p_arr))
        ]
        return _skin_rings(rings, closed=False, cap_ends=True)
    if kind == "arc_tube":
        ctr = np.asarray([float(x) for x in vec(args[0], 3)], dtype=np.float64)
        rx, rz, st, en, r = (float(num(args[i])) for i in range(1, 6))
        angs = np.linspace(math.radians(st), math.radians(en), 25)
        pts = [(float(ctr[0] + rx * math.cos(a)), float(ctr[1]), float(ctr[2] + rz * math.sin(a))) for a in angs]
        return build_shape_manifold(["tube", pts, r], num, vec, build_recipe_fn)
    if kind == "sweep":
        prof = np.asarray(_ensure_ccw([tuple(float(c) for c in vec(p, 2)) for p in args[0]]), dtype=np.float64)
        raw_path = [tuple(float(c) for c in vec(p, 3)) for p in args[1]]
        opts = args[2] if len(args) == 3 else {}
        path = _catmull_rom(raw_path, int(num(opts["spline"]))) if "spline" in opts else np.asarray(raw_path, dtype=np.float64)
        p_arr, _, norms, binorms = _parallel_transport_frames(path)
        scale_end = float(num(opts.get("scale_end", 1.0)))
        twist_deg = float(num(opts.get("twist", 0.0)))
        closed = bool(opts.get("closed", False))
        rings = []
        n_p = len(p_arr)
        for i in range(n_p):
            u = i / max(1, n_p - 1)
            sc = 1.0 + (scale_end - 1.0) * u
            tw = math.radians(twist_deg * u)
            ct, st = math.cos(tw), math.sin(tw)
            px = (prof[:, 0] * ct - prof[:, 1] * st) * sc
            py = (prof[:, 0] * st + prof[:, 1] * ct) * sc
            rings.append(p_arr[i][None, :] + norms[i][None, :] * px[:, None] + binorms[i][None, :] * py[:, None])
        return _skin_rings(rings, closed=closed, cap_ends=not closed)
    if kind == "sheet":
        rows = np.asarray([[[float(c) for c in vec(p, 3)] for p in row] for row in args[0]], dtype=np.float64)
        thick = float(num(args[1]))
        wrap_u = bool(args[2]) if len(args) == 3 else False
        nr, nc, _ = rows.shape
        nrm = np.zeros_like(rows)
        for r in range(nr):
            for c in range(nc):
                du = (rows[(r + 1) % nr, c] - rows[(r - 1) % nr, c]) if wrap_u else (
                    rows[min(nr - 1, r + 1), c] - rows[max(0, r - 1), c]
                )
                dv = rows[r, min(nc - 1, c + 1)] - rows[r, max(0, c - 1)]
                nv = np.cross(du, dv)
                ln = np.linalg.norm(nv)
                nrm[r, c] = nv / ln if ln > 1e-12 else np.array([0.0, 0.0, 1.0])
        top = rows + nrm * (0.5 * thick)
        bot = rows - nrm * (0.5 * thick)
        n_grid = nr * nc
        verts = np.vstack([top.reshape(-1, 3), bot.reshape(-1, 3)])
        faces = []
        r_max = nr if wrap_u else nr - 1
        for r in range(r_max):
            rn = (r + 1) % nr
            for c in range(nc - 1):
                a = r * nc + c
                b = rn * nc + c
                d = rn * nc + (c + 1)
                e = r * nc + (c + 1)
                faces.extend([(a, b, d), (a, d, e)])
                faces.extend([(n_grid + a, n_grid + d, n_grid + b), (n_grid + a, n_grid + e, n_grid + d)])
        for r in range(r_max):
            rn = (r + 1) % nr
            a, b = r * nc, rn * nc
            faces.extend([(a, n_grid + a, n_grid + b), (a, n_grid + b, b)])
            a2, b2 = r * nc + (nc - 1), rn * nc + (nc - 1)
            faces.extend([(a2, b2, n_grid + b2), (a2, n_grid + b2, n_grid + a2)])
        if not wrap_u:
            for c in range(nc - 1):
                a, e = c, c + 1
                faces.extend([(a, e, n_grid + e), (a, n_grid + e, n_grid + a)])
                a2, e2 = (nr - 1) * nc + c, (nr - 1) * nc + c + 1
                faces.extend([(a2, n_grid + a2, n_grid + e2), (a2, n_grid + e2, e2)])
        t = tm.Trimesh(vertices=verts, faces=np.asarray(faces, dtype=np.int64), process=False)
        if t.volume < 0:
            t.faces = t.faces[:, [0, 2, 1]]
        return _vf_to_manifold(t.vertices, t.faces)
    if kind == "gear":
        teeth = int(num(args[0]))
        mod = float(num(args[1]))
        h = float(num(args[2]))
        bore = float(num(args[3])) if len(args) == 4 else 0.0
        return _make_gear_manifold(teeth, mod, h, bore)
    if kind == "thread":
        r0, r1, pitch, turns = (float(num(args[i])) for i in range(4))
        return _make_thread_manifold(r0, r1, pitch, turns)
    if kind == "text3d":
        txt, size, depth = args
        return _make_text3d_manifold(txt, float(num(size)), float(num(depth)))
    if kind == "join":
        parts = []
        for sub in args[0]:
            if isinstance(sub, dict):
                pm, _ = build_recipe_fn(sub, num, vec)
                parts.append(pm)
            else:
                parts.append(build_shape_manifold(sub, num, vec, build_recipe_fn))
        return m3d.Manifold.batch_boolean(parts, m3d.OpType.Add)
    raise ValueError(f"Unknown solid shape: {kind}")
