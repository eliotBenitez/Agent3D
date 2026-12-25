"""Upgraded pure-Python sculpting engine for Agent3D.

Adds `draw`, `clay`, `crease`, `scrape`, and `snake_hook` brushes alongside
`inflate`, `grab`, `smooth`, `flatten`, and `pinch`, plus X/Y/Z symmetry,
region/axis vertex masking, polyline stroke interpolation, and conforming
watertight local subdivision (`detail_size` / zero T-junctions).
"""

from __future__ import annotations

import math

SCULPT_BRUSHES = (
    "inflate",
    "grab",
    "smooth",
    "flatten",
    "pinch",
    "draw",
    "clay",
    "crease",
    "scrape",
    "snake_hook",
)
SCULPT_FALLOFFS = ("smooth", "sharp", "sphere")
MAX_SCULPT_TRIS = 200_000


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _scale(a, s):
    return (a[0] * s, a[1] * s, a[2] * s)


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _dist(a, b):
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def _norm(v):
    ln = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    return (v[0] / ln, v[1] / ln, v[2] / ln) if ln > 1e-12 else (0.0, 0.0, 1.0)


def _lerp3(a, b, t):
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t)


def _falloff_weight(dist: float, radius: float, mode: str = "smooth") -> float:
    if radius <= 1e-9 or dist >= radius:
        return 0.0
    t = dist / radius
    if mode == "sharp":
        return (1.0 - t) ** 2
    if mode == "sphere":
        return math.sqrt(max(0.0, 1.0 - t * t))
    return (1.0 - t * t) ** 2


def _compute_normals(verts, faces):
    acc = [[0.0, 0.0, 0.0] for _ in verts]
    for a, b, c in faces:
        n = _cross(_sub(verts[b], verts[a]), _sub(verts[c], verts[a]))
        for i in (a, b, c):
            acc[i][0] += n[0]
            acc[i][1] += n[1]
            acc[i][2] += n[2]
    return [_norm(tuple(v)) for v in acc]


def _build_adj(n_verts, faces):
    adj = [set() for _ in range(n_verts)]
    for a, b, c in faces:
        adj[a].update((b, c))
        adj[b].update((a, c))
        adj[c].update((a, b))
    return [list(s) for s in adj]


def _weighted_plane(coords, normals, indices, center, radius, falloff, mask_w):
    w_sum = 0.0
    ap = [0.0, 0.0, 0.0]
    an = [0.0, 0.0, 0.0]
    for i in indices:
        w = _falloff_weight(_dist(coords[i], center), radius, falloff) * mask_w[i]
        if w <= 1e-9:
            continue
        for k in range(3):
            ap[k] += coords[i][k] * w
            an[k] += normals[i][k] * w
        w_sum += w
    if w_sum <= 1e-9:
        return None, None
    return tuple(x / w_sum for x in ap), _norm(tuple(an))


def local_subdivide(verts, faces, centers, radius: float, detail_size: float, uvs=None):
    """Conforming midpoint edge subdivision around `centers` (zero T-junctions)."""
    cur_v = [tuple(v) for v in verts]
    cur_f = [tuple(f) for f in faces]
    has_uvs = bool(uvs and len(uvs) == len(verts))
    cur_uv = [tuple(u) for u in uvs] if has_uvs else []
    zone_r = radius * 1.15
    detail_sq = detail_size * detail_size

    for _pass in range(2):
        if len(cur_f) >= MAX_SCULPT_TRIS:
            break
        split_edges: dict[tuple[int, int], int] = {}

        def mark_edge(u, v):
            key = (u, v) if u < v else (v, u)
            if key in split_edges:
                return
            vu, vv = cur_v[u], cur_v[v]
            d2 = (vu[0] - vv[0]) ** 2 + (vu[1] - vv[1]) ** 2 + (vu[2] - vv[2]) ** 2
            if d2 <= detail_sq:
                return
            idx = len(cur_v)
            cur_v.append(((vu[0] + vv[0]) * 0.5, (vu[1] + vv[1]) * 0.5, (vu[2] + vv[2]) * 0.5))
            if has_uvs:
                uu, uv_ = cur_uv[u], cur_uv[v]
                cur_uv.append(((uu[0] + uv_[0]) * 0.5, (uu[1] + uv_[1]) * 0.5))
            split_edges[key] = idx

        # Mark edges belonging to triangles touching the brush zone.
        for a, b, c in cur_f:
            near = False
            for ctr in centers:
                if (
                    _dist(cur_v[a], ctr) < zone_r
                    or _dist(cur_v[b], ctr) < zone_r
                    or _dist(cur_v[c], ctr) < zone_r
                ):
                    near = True
                    break
            if near:
                mark_edge(a, b)
                mark_edge(b, c)
                mark_edge(c, a)

        if not split_edges:
            break

        # Re-triangulate every face consistently (1, 2, or 3 split edges -> 2, 3, or 4 tris).
        new_f = []
        for a, b, c in cur_f:
            eab = split_edges.get((a, b) if a < b else (b, a))
            ebc = split_edges.get((b, c) if b < c else (c, b))
            eca = split_edges.get((c, a) if c < a else (a, c))
            count = (eab is not None) + (ebc is not None) + (eca is not None)
            if count == 0:
                new_f.append((a, b, c))
            elif count == 3:
                new_f.extend([(a, eab, eca), (b, ebc, eab), (c, eca, ebc), (eab, ebc, eca)])
            elif count == 1:
                if eab is not None:
                    new_f.extend([(a, eab, c), (eab, b, c)])
                elif ebc is not None:
                    new_f.extend([(a, b, ebc), (a, ebc, c)])
                else:
                    new_f.extend([(a, b, eca), (eca, b, c)])
            else:
                # 2 split edges: rotate cyclic order so the UNSPLIT edge is (v1, v2).
                if eab is None:
                    v0, v1, v2, m01, m20 = c, a, b, eca, ebc
                elif ebc is None:
                    v0, v1, v2, m01, m20 = a, b, c, eab, eca
                else:
                    v0, v1, v2, m01, m20 = b, c, a, ebc, eab
                new_f.extend([(v0, m01, m20), (m01, v1, v2), (m01, v2, m20)])
        if len(new_f) > MAX_SCULPT_TRIS:
            break
        cur_f = new_f

    return cur_v, cur_f, (cur_uv if has_uvs else [])


def build_mask_weights(coords, mask_spec) -> list[float]:
    """Return per-vertex sculpt weights (`1.0` = editable, `0.0` = protected)."""
    if not mask_spec:
        return [1.0] * len(coords)
    invert = bool(mask_spec.get("invert", False))
    out = []
    if "at" in mask_spec and "radius" in mask_spec:
        ctr = tuple(mask_spec["at"])
        rad = float(mask_spec["radius"])
        for v in coords:
            masked = _dist(v, ctr) <= rad
            if invert:
                masked = not masked
            out.append(0.0 if masked else 1.0)
    else:
        ai = {"x": 0, "y": 1, "z": 2}[mask_spec["axis"]]
        lo = float(mask_spec.get("min", -1e9))
        hi = float(mask_spec.get("max", 1e9))
        for v in coords:
            masked = lo <= v[ai] <= hi
            if invert:
                masked = not masked
            out.append(0.0 if masked else 1.0)
    return out


def expand_symmetry(pts, delta, symmetry):
    """Mirror `(point, delta)` pairs across all sign combinations of `symmetry` axes."""
    axes = [ax for ax in ("x", "y", "z") if ax in (symmetry or ())]
    if not axes:
        return [(p, delta) for p in pts]
    axis_idx = {"x": 0, "y": 1, "z": 2}
    signs = [()]
    for ax in axes:
        signs = [s + ((axis_idx[ax], 1.0),) for s in signs] + [s + ((axis_idx[ax], -1.0),) for s in signs]

    out = []
    for p in pts:
        seen = []
        for combo in signs:
            mp = list(p)
            md = list(delta) if delta is not None else None
            for idx, sg in combo:
                mp[idx] *= sg
                if md is not None:
                    md[idx] *= sg
            mpt = (mp[0], mp[1], mp[2])
            if any(_dist(mpt, prev) < 1e-6 for prev in seen):
                continue
            seen.append(mpt)
            out.append((mpt, tuple(md) if md is not None else None))
    return out


def interpolate_strokes(pts, spacing_dist: float, max_stamps: int = 512):
    """Insert intermediate stamps along stroke segments longer than `spacing_dist`."""
    if len(pts) < 2 or spacing_dist <= 1e-6:
        return list(pts)
    out = [tuple(pts[0])]
    for i in range(len(pts) - 1):
        a, b = tuple(pts[i]), tuple(pts[i + 1])
        d = _dist(a, b)
        steps = max(1, int(math.ceil(d / spacing_dist)))
        for k in range(1, steps + 1):
            if len(out) >= max_stamps:
                return out
            out.append(_lerp3(a, b, k / steps))
    return out


def apply_brush(
    coords,
    normals,
    adj,
    center,
    radius,
    brush,
    strength,
    delta=None,
    falloff="smooth",
    mask_weights=None,
):
    """Apply a single sculpt brush stamp in-place on `coords`."""
    n_verts = len(coords)
    mw = mask_weights if mask_weights is not None else [1.0] * n_verts
    indices = [i for i, co in enumerate(coords) if _dist(co, center) < radius and mw[i] > 1e-9]
    if not indices:
        return

    if brush == "flatten":
        avg_p, avg_n = _weighted_plane(coords, normals, indices, center, radius, falloff, mw)
        if avg_p is None:
            return
        alpha = max(0.0, min(1.0, abs(strength)))
        for i in indices:
            w = _falloff_weight(_dist(coords[i], center), radius, falloff) * alpha * mw[i]
            proj = _dot(_sub(coords[i], avg_p), avg_n)
            coords[i] = _sub(coords[i], _scale(avg_n, proj * w))
    elif brush == "scrape":
        avg_p, avg_n = _weighted_plane(coords, normals, indices, center, radius, falloff, mw)
        if avg_p is None:
            return
        alpha = max(0.0, min(1.0, abs(strength)))
        pos_side = strength >= 0.0
        for i in indices:
            proj = _dot(_sub(coords[i], avg_p), avg_n)
            if (pos_side and proj > 0.0) or (not pos_side and proj < 0.0):
                w = _falloff_weight(_dist(coords[i], center), radius, falloff) * alpha * mw[i]
                coords[i] = _sub(coords[i], _scale(avg_n, proj * w))
    elif brush == "smooth":
        alpha = max(0.0, min(1.0, abs(strength)))
        orig = list(coords)
        for i in indices:
            nbrs = adj[i]
            if not nbrs:
                continue
            avg = (
                sum(orig[j][0] for j in nbrs) / len(nbrs),
                sum(orig[j][1] for j in nbrs) / len(nbrs),
                sum(orig[j][2] for j in nbrs) / len(nbrs),
            )
            w = _falloff_weight(_dist(orig[i], center), radius, falloff) * alpha * mw[i]
            coords[i] = _lerp3(orig[i], avg, w)
    elif brush == "inflate":
        for i in indices:
            w = _falloff_weight(_dist(coords[i], center), radius, falloff) * mw[i]
            coords[i] = _add(coords[i], _scale(normals[i], w * strength * radius * 0.5))
    elif brush == "draw":
        _avg_p, avg_n = _weighted_plane(coords, normals, indices, center, radius, falloff, mw)
        if avg_n is None:
            return
        for i in indices:
            w = _falloff_weight(_dist(coords[i], center), radius, falloff) * mw[i]
            coords[i] = _add(coords[i], _scale(avg_n, w * strength * radius * 0.5))
    elif brush == "clay":
        avg_p, avg_n = _weighted_plane(coords, normals, indices, center, radius, falloff, mw)
        if avg_p is None:
            return
        target_p = _add(avg_p, _scale(avg_n, strength * radius * 0.35))
        raising = strength >= 0.0
        for i in indices:
            proj = _dot(_sub(coords[i], target_p), avg_n)
            if (raising and proj < 0.0) or (not raising and proj > 0.0):
                w = _falloff_weight(_dist(coords[i], center), radius, falloff) * mw[i]
                coords[i] = _sub(coords[i], _scale(avg_n, proj * min(1.0, w * max(0.35, abs(strength)))))
    elif brush == "crease":
        _avg_p, avg_n = _weighted_plane(coords, normals, indices, center, radius, falloff, mw)
        if avg_n is None:
            return
        for i in indices:
            w = _falloff_weight(_dist(coords[i], center), radius, falloff) * mw[i]
            p_moved = _sub(coords[i], _scale(avg_n, w * strength * radius * 0.4))
            pinch_t = min(0.6, abs(strength) * w * 0.35)
            coords[i] = _lerp3(p_moved, center, pinch_t)
    elif brush == "grab":
        for i in indices:
            w = _falloff_weight(_dist(coords[i], center), radius, falloff) * mw[i]
            mv = delta if delta is not None else _scale(normals[i], strength * radius * 0.5)
            coords[i] = _add(coords[i], _scale(mv, w))
    elif brush == "snake_hook":
        _avg_p, avg_n = _weighted_plane(coords, normals, indices, center, radius, falloff, mw)
        if avg_n is None:
            return
        mv = delta if delta is not None else _scale(avg_n, strength * radius * 0.6)
        mv_dir = _norm(mv)
        for i in indices:
            raw_w = _falloff_weight(_dist(coords[i], center), radius, falloff)
            w = (raw_w ** 0.75) * mw[i]
            moved = _add(coords[i], _scale(mv, w))
            # Mild perpendicular pinch keeps the pulled strand cohesive.
            rel = _sub(moved, center)
            perp = _sub(rel, _scale(mv_dir, _dot(rel, mv_dir)))
            coords[i] = _sub(moved, _scale(perp, min(0.35, 0.15 * w)))
    elif brush == "pinch":
        for i in indices:
            w = _falloff_weight(_dist(coords[i], center), radius, falloff) * mw[i]
            t = max(-0.9, min(0.9, w * strength * 0.5))
            coords[i] = _lerp3(coords[i], center, t)


def apply_sculpt_op(mo, op, world_to_local, world_dir_to_local):
    """Execute a full `sculpt` operation on `_MeshObj` `mo`."""
    brush = op.get("brush", "inflate")
    radius = float(op.get("radius", 0.15))
    strength = float(op.get("strength", 0.5))
    falloff = op.get("falloff", "smooth")
    symmetry = op.get("symmetry") or []
    delta = world_dir_to_local(mo, tuple(op["delta"])) if "delta" in op else None
    raw_pts = [world_to_local(mo, tuple(p)) for p in (op.get("strokes") or [op["at"]])]
    if "spacing" in op and len(raw_pts) >= 2:
        raw_pts = interpolate_strokes(raw_pts, float(op["spacing"]) * radius)
    stamps = expand_symmetry(raw_pts, delta, symmetry)

    # Optional conforming local subdivision before stamping.
    if "detail_size" in op and op["detail_size"] is not None:
        new_v, new_f, new_uv = local_subdivide(
            mo.verts,
            mo.faces,
            [p for p, _ in stamps],
            radius,
            float(op["detail_size"]),
            uvs=mo.uvs,
        )
        if len(new_f) != len(mo.faces):
            mo.verts = new_v
            mo.faces = new_f
            mo.uvs = new_uv

    orig_basis = list(mo.verts)
    coords = list(mo.verts)
    normals = _compute_normals(coords, mo.faces)
    adj = _build_adj(len(coords), mo.faces)

    mask_spec = op.get("mask")
    if isinstance(mask_spec, dict) and "at" in mask_spec:
        mask_spec = dict(mask_spec, at=world_to_local(mo, tuple(mask_spec["at"])))
    mask_w = build_mask_weights(coords, mask_spec)

    for pt, dlt in stamps:
        apply_brush(
            coords,
            normals,
            adj,
            pt,
            radius,
            brush,
            strength,
            delta=dlt,
            falloff=falloff,
            mask_weights=mask_w,
        )

    deltas = [_sub(coords[i], orig_basis[i]) for i in range(len(coords))]
    mo.verts = coords
    for skn in list(mo.shape_keys):
        mo.shape_keys[skn] = [_add(mo.shape_keys[skn][i], deltas[i]) for i in range(len(coords))]
    mo.update_open()
