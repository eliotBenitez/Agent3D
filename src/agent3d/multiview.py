"""Multi-view solid reconstruction and automatic discrepancy detection."""

import math
from collections import deque
from io import BytesIO
from statistics import median

from agent3d.desk import require
from agent3d.silhouette import image_lib, reference

VIEW_ORDER = ("front", "side", "top", "iso")
ORTHO_VIEWS = ("front", "side", "top")
VIEW_TITLES = {
    "front": "Фронт",
    "side": "Справа",
    "top": "Сверху",
    "iso": "Общий",
}


def normalize_references(data):
    """Return ordered {view: png_bytes} from references dict or legacy reference."""
    raw = {}
    if isinstance(data, dict):
        if data.get("references"):
            refs = data["references"]
            require(isinstance(refs, dict), "Expected references mapping")
            for k, v in refs.items():
                require(k in VIEW_ORDER, f"Unknown reference view: {k}")
                if v:
                    require(isinstance(v, str), f"Invalid reference for {k}")
                    raw[k] = v
        if not raw and data.get("reference"):
            require(isinstance(data["reference"], str), "Invalid reference")
            raw["front"] = data["reference"]
    return {k: reference(raw[k]) for k in VIEW_ORDER if k in raw}


def extract_mask(png_bytes, threshold=14):
    """Extract tight cropped foreground mask, RGB, aspect ratio, and median color."""
    Image, Chops, Filter, _ = image_lib()
    im = Image.open(BytesIO(png_bytes)).convert("RGB")
    w, h = im.size
    require(min(w, h) >= 40, "Размер изображения должен быть не меньше 40 пикселей")
    samples = [im.getpixel((x, y)) for x in (2, w - 3) for y in range(0, h, 4)]
    samples += [im.getpixel((x, y)) for y in (2, h - 3) for x in range(0, w, 4)]
    bg = tuple(int(median(ch)) for ch in zip(*samples))
    delta = Chops.difference(im, Image.new("RGB", im.size, bg))
    r, g, b = delta.split()
    mask = (
        Chops.lighter(Chops.lighter(r, g), b)
        .point(lambda v: 255 if v > threshold else 0)
        .filter(Filter.MedianFilter(3))
    )
    bbox = mask.getbbox()
    require(bbox is not None, "Не удалось выделить объект на однотонном фоне")
    x0, y0, x1, y1 = bbox
    cw, ch = x1 - x0, y1 - y0
    require(cw >= 16 and ch >= 16, "Объект на изображении слишком мал")
    crop_mask = mask.crop(bbox)
    crop_rgb = im.crop(bbox)
    m_data = crop_mask.tobytes()
    fg_count = m_data.count(255)
    require(fg_count >= 100, "Слишком мало пикселей объекта на изображении")
    step = max(1, fg_count // 400)
    rgb_data = crop_rgb.tobytes()
    rs, gs, bs = [], [], []
    seen = 0
    for i, val in enumerate(m_data):
        if val:
            if seen % step == 0:
                base = i * 3
                rs.append(rgb_data[base])
                gs.append(rgb_data[base + 1])
                bs.append(rgb_data[base + 2])
            seen += 1
    color_rgb = (int(median(rs)), int(median(gs)), int(median(bs)))
    hex_color = f"#{color_rgb[0]:02x}{color_rgb[1]:02x}{color_rgb[2]:02x}"
    return {
        "mask": crop_mask,
        "rgb": crop_rgb,
        "size": (cw, ch),
        "aspect": cw / ch,
        "color": hex_color,
        "color_rgb": color_rgb,
        "bg": bg,
    }


def _signed_area(pts):
    n = len(pts)
    return 0.5 * sum(
        pts[i][0] * pts[(i + 1) % n][1] - pts[(i + 1) % n][0] * pts[i][1]
        for i in range(n)
    )


def _prune_collinear(pts):
    if len(pts) < 3:
        return pts
    out = []
    n = len(pts)
    for i in range(n):
        a = pts[(i - 1) % n]
        b = pts[i]
        c = pts[(i + 1) % n]
        cross = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
        if abs(cross) > 1e-12:
            out.append(b)
    return out


def _point_to_seg_dist(pt, a, b):
    dx, dy = b[0] - a[0], b[1] - a[1]
    if dx == 0 and dy == 0:
        return math.hypot(pt[0] - a[0], pt[1] - a[1])
    t = max(0.0, min(1.0, ((pt[0] - a[0]) * dx + (pt[1] - a[1]) * dy) / (dx * dx + dy * dy)))
    return math.hypot(pt[0] - (a[0] + t * dx), pt[1] - (a[1] + t * dy))


def _orient(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _on_segment(a, b, p):
    return (
        min(a[0], b[0]) - 1e-9 <= p[0] <= max(a[0], b[0]) + 1e-9
        and min(a[1], b[1]) - 1e-9 <= p[1] <= max(a[1], b[1]) + 1e-9
    )


def _segments_intersect(a, b, c, d):
    o1 = _orient(a, b, c)
    o2 = _orient(a, b, d)
    o3 = _orient(c, d, a)
    o4 = _orient(c, d, b)
    if (o1 > 0) != (o2 > 0) and (o3 > 0) != (o4 > 0):
        return True
    if abs(o1) <= 1e-9 and _on_segment(a, b, c):
        return True
    if abs(o2) <= 1e-9 and _on_segment(a, b, d):
        return True
    if abs(o3) <= 1e-9 and _on_segment(c, d, a):
        return True
    if abs(o4) <= 1e-9 and _on_segment(c, d, b):
        return True
    return False


def is_simple_polygon(pts):
    n = len(pts)
    if n < 3:
        return False
    if abs(_signed_area(pts)) < 1e-9:
        return False
    if len(set((round(x, 6), round(y, 6)) for x, y in pts)) < n:
        return False
    for i in range(n):
        a, b = pts[i], pts[(i + 1) % n]
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            c, d = pts[j], pts[(j + 1) % n]
            if _segments_intersect(a, b, c, d):
                return False
    return True


def _point_in_polygon(pt, poly):
    x, y = pt
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y):
            x_int = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if x < x_int:
                inside = not inside
    return inside


def _dp_open(pts, eps):
    if len(pts) <= 2 or eps <= 0:
        return list(pts)
    a, b = pts[0], pts[-1]
    best_d = -1.0
    best_i = 0
    for i in range(1, len(pts) - 1):
        d = _point_to_seg_dist(pts[i], a, b)
        if d > best_d:
            best_d = d
            best_i = i
    if best_d > eps:
        left = _dp_open(pts[: best_i + 1], eps)
        right = _dp_open(pts[best_i:], eps)
        return left[:-1] + right
    return [a, b]


def _simplify_closed(pts, eps, max_verts=120):
    pts = _prune_collinear(pts)
    if len(pts) <= 3 or (eps <= 0 and len(pts) <= max_verts):
        return pts

    def run_dp(tol):
        n = len(pts)
        # Split closed loop at the two most distant vertices for balanced simplification.
        i0 = 0
        i1 = max(range(n), key=lambda i: (pts[i][0] - pts[0][0]) ** 2 + (pts[i][1] - pts[0][1]) ** 2)
        i0 = max(range(n), key=lambda i: (pts[i][0] - pts[i1][0]) ** 2 + (pts[i][1] - pts[i1][1]) ** 2)
        if i0 > i1:
            i0, i1 = i1, i0
        arc1 = pts[i0 : i1 + 1]
        arc2 = pts[i1:] + pts[: i0 + 1]
        s1 = _dp_open(arc1, tol)
        s2 = _dp_open(arc2, tol)
        return _prune_collinear(s1[:-1] + s2[:-1])

    cur_eps = eps
    for _ in range(10):
        cand = run_dp(cur_eps)
        if is_simple_polygon(cand) and len(cand) <= max_verts:
            return cand
        if len(cand) > max_verts:
            cur_eps = max(cur_eps * 1.45, 0.5)
        else:
            cur_eps *= 0.5
            if cur_eps < 0.05:
                break
    return pts if len(pts) <= max_verts and is_simple_polygon(pts) else run_dp(max(eps * 2, 1.5))


def _loops_overlap(poly_a, poly_b):
    na, nb = len(poly_a), len(poly_b)
    for i in range(na):
        a, b = poly_a[i], poly_a[(i + 1) % na]
        for j in range(nb):
            c, d = poly_b[j], poly_b[(j + 1) % nb]
            if _segments_intersect(a, b, c, d):
                return True
    return False


def _trace_grid_loops(mask_img, grid_max):
    Image, _, _, _ = image_lib()
    cw, ch = mask_img.size
    scale = min(1.0, grid_max / max(cw, ch))
    gw = max(8, round(cw * scale))
    gh = max(8, round(ch * scale))
    small = mask_img.resize((gw, gh), Image.NEAREST)
    raw = small.tobytes()
    # Pad by 1 zero pixel on all sides so every boundary edge is closed.
    pw, ph = gw + 2, gh + 2
    grid = [0] * (pw * ph)
    for y in range(gh):
        row_off = y * gw
        # Convert image Y-down to Y-up.
        up_y = gh - y
        dst_off = up_y * pw + 1
        for x in range(gw):
            if raw[row_off + x]:
                grid[dst_off + x] = 1

    outgoing = {}

    def add_edge(p0, p1):
        outgoing.setdefault(p0, []).append(p1)

    for y in range(1, ph - 1):
        for x in range(1, pw - 1):
            if not grid[y * pw + x]:
                continue
            if not grid[(y - 1) * pw + x]:
                add_edge((x, y), (x + 1, y))
            if not grid[y * pw + (x + 1)]:
                add_edge((x + 1, y), (x + 1, y + 1))
            if not grid[(y + 1) * pw + x]:
                add_edge((x + 1, y + 1), (x, y + 1))
            if not grid[y * pw + (x - 1)]:
                add_edge((x, y + 1), (x, y))

    loops = []
    while outgoing:
        start = next(iter(outgoing))
        first_next = outgoing[start].pop()
        if not outgoing[start]:
            del outgoing[start]
        loop = [start]
        prev = start
        curr = first_next
        while curr != start:
            loop.append(curr)
            cands = outgoing.get(curr)
            if not cands:
                break
            if len(cands) == 1:
                nxt = cands.pop()
            else:
                # At diagonal saddles, prefer the left turn to keep foreground loops separate.
                dx, dy = curr[0] - prev[0], curr[1] - prev[1]
                prefs = [(-dy, dx), (dx, dy), (dy, -dx)]
                best_idx = 0
                best_rank = 99
                for idx, cand in enumerate(cands):
                    step = (cand[0] - curr[0], cand[1] - curr[1])
                    rank = prefs.index(step) if step in prefs else 50
                    if rank < best_rank:
                        best_rank = rank
                        best_idx = idx
                nxt = cands.pop(best_idx)
            if not cands:
                del outgoing[curr]
            prev = curr
            curr = nxt
        if len(loop) >= 4:
            loops.append(loop)
    return loops, gw, gh


def count_holes(mask_img, grid_max=96, min_hole_ratio=0.006):
    """Fast hole count using raw grid loops without Douglas-Peucker simplification."""
    loops, gw, gh = _trace_grid_loops(mask_img, grid_max)
    total_area = gw * gh
    return sum(
        1
        for loop in loops
        if _signed_area(loop) < 0 and abs(_signed_area(loop)) / total_area >= min_hole_ratio
    )


def trace_loops(mask_img, eps_ratio=0.015, grid_max=112, min_hole_ratio=0.008):
    """Extract normalized simple outer and hole polygon loops in [-0.5, 0.5]^2."""
    loops, gw, gh = _trace_grid_loops(mask_img, grid_max)
    eps = eps_ratio * max(gw, gh)
    total_area = gw * gh
    outers = []
    holes = []
    for raw_loop in loops:
        area = _signed_area(raw_loop)
        if abs(area) / total_area < (min_hole_ratio if area < 0 else 0.01):
            continue
        simp = _simplify_closed(raw_loop, eps, max_verts=112)
        if len(simp) < 3 or not is_simple_polygon(simp):
            if grid_max > 64:
                return trace_loops(mask_img, eps_ratio=eps_ratio, grid_max=64, min_hole_ratio=min_hole_ratio)
            continue
        norm = [
            ((x - 1) / gw - 0.5, (y - 1) / gh - 0.5)
            for x, y in simp
        ]
        norm_area = _signed_area(norm)
        if norm_area > 0:
            outers.append((norm_area, norm))
        elif norm_area < 0:
            # Reverse hole loop to CCW for Bob extrude2d.
            holes.append((abs(norm_area), list(reversed(norm))))

    outers.sort(key=lambda item: item[0], reverse=True)
    holes.sort(key=lambda item: item[0], reverse=True)
    outer_polys = [p for _, p in outers]
    if not outer_polys:
        return [], []
    main = outer_polys[0]
    valid_holes = []
    for _, hole in holes:
        if len(valid_holes) >= 16:
            break
        if (
            all(_point_in_polygon(pt, main) for pt in hole)
            and not _loops_overlap(main, hole)
            and not any(_loops_overlap(hole, other) for other in valid_holes)
        ):
            # Ensure minimum clearance from outer boundary for clean booleans.
            min_dist = min(
                _point_to_seg_dist(pt, main[i], main[(i + 1) % len(main)])
                for pt in hole
                for i in range(len(main))
            )
            if min_dist > 0.008:
                valid_holes.append(hole)
    return outer_polys, valid_holes


def _scale_poly(poly, wu, wv):
    return [[round(x * wu, 6), round(y * wv, 6)] for x, y in poly]


def reconstruct_multiview(masks, height, eps_ratio=0.015, min_hole_ratio=0.008, scale_adj=None):
    """Build a mode=solid visual-hull model by intersecting orthographic silhouettes."""
    ortho = [v for v in ORTHO_VIEWS if v in masks]
    require(len(ortho) >= 2, "Для мульти-вида нужны минимум 2 ортогональных изображения")
    hz = float(height)
    adj = scale_adj or {}
    if "front" in masks and "side" in masks:
        wx = hz * masks["front"]["aspect"]
        wy = hz * masks["side"]["aspect"]
    elif "front" in masks and "top" in masks:
        wx = hz * masks["front"]["aspect"]
        wy = wx / max(masks["top"]["aspect"], 1e-4)
    else:
        wy = hz * masks["side"]["aspect"]
        wx = wy * masks["top"]["aspect"]

    wx *= max(0.75, min(1.35, float(adj.get("x", 1.0))))
    wy *= max(0.75, min(1.35, float(adj.get("y", 1.0))))
    hz *= max(0.75, min(1.35, float(adj.get("z", 1.0))))

    def view_shape(view_name, wu, wv, depth):
        outers, holes = trace_loops(
            masks[view_name]["mask"],
            eps_ratio=eps_ratio,
            min_hole_ratio=min_hole_ratio,
        )
        require(outers, f"Не удалось построить контур для вида {view_name}")
        outer_pts = _scale_poly(outers[0], wu, wv)
        hole_polys = [_scale_poly(h, wu, wv) for h in holes]
        z_range = [round(-depth / 2, 6), round(depth / 2, 6)]
        if hole_polys:
            return ["extrude", outer_pts, z_range, hole_polys], outers[1:]
        return ["extrude", outer_pts, z_range], outers[1:]

    primary = "front" if "front" in masks else "side"
    if primary == "front":
        p_shape, p_extras = view_shape("front", wx, hz, wy * 1.6)
        p_rot = [90, 0, 0]
        p_wu, p_wv, p_depth = wx, hz, wy * 1.6
    else:
        p_shape, p_extras = view_shape("side", wy, hz, wx * 1.6)
        p_rot = [90, 0, 90]
        p_wu, p_wv, p_depth = wy, hz, wx * 1.6

    ops = []
    for extra in p_extras[:4]:
        ops.append(
            {
                "op": "add",
                "shape": ["extrude", _scale_poly(extra, p_wu, p_wv), [round(-p_depth / 2, 6), round(p_depth / 2, 6)]],
            }
        )
    ops.append({"op": "rot", "xyz": p_rot})

    for view_name in ortho:
        if view_name == primary:
            continue
        if view_name == "side":
            s_shape, _ = view_shape("side", wy, hz, wx * 1.6)
            ops.append({"op": "intersect", "shape": s_shape, "rotate": [90, 0, 90]})
        elif view_name == "top":
            t_shape, _ = view_shape("top", wx, wy, hz * 1.6)
            ops.append({"op": "intersect", "shape": t_shape})

    rgbs = [masks[v]["color_rgb"] for v in ortho]
    avg_rgb = tuple(int(median(ch)) for ch in zip(*rgbs))
    color_hex = f"#{avg_rgb[0]:02x}{avg_rgb[1]:02x}{avg_rgb[2]:02x}"
    doc = {
        "mode": "solid",
        "params": {},
        "objects": {
            "body": {
                "shape": p_shape,
                "ops": ops,
                "at": [0, 0, round(hz / 2, 6)],
                "color": color_hex,
                "metallic": 0.25,
            }
        },
    }
    return doc, {"wx": round(wx, 4), "wy": round(wy, 4), "hz": round(hz, 4), "views": ortho}


def _zone_label(cu, cv):
    horiz = "слева" if cu < -0.16 else "справа" if cu > 0.16 else ""
    vert = "сверху" if cv > 0.16 else "снизу" if cv < -0.16 else ""
    if vert and horiz:
        return f"{vert} {horiz}"
    return vert or horiz or "в центре"


def _map_objects(view_name, bbox_norm, geometry):
    if not geometry or view_name == "iso":
        return []
    all_bounds = [g["bounds"] for g in geometry.values() if "bounds" in g]
    if not all_bounds:
        return []
    g_lo = [min(b[0][i] for b in all_bounds) for i in range(3)]
    g_hi = [max(b[1][i] for b in all_bounds) for i in range(3)]
    axis_map = {"front": (0, 2), "side": (1, 2), "top": (0, 1)}
    ax_u, ax_v = axis_map[view_name]
    span_u = max(g_hi[ax_u] - g_lo[ax_u], 1e-6)
    span_v = max(g_hi[ax_v] - g_lo[ax_v], 1e-6)
    u0, v0, u1, v1 = bbox_norm
    wu0 = g_lo[ax_u] + (u0 + 0.5) * span_u
    wu1 = g_lo[ax_u] + (u1 + 0.5) * span_u
    wv0 = g_lo[ax_v] + (v0 + 0.5) * span_v
    wv1 = g_lo[ax_v] + (v1 + 0.5) * span_v
    pad_u = span_u * 0.03
    pad_v = span_v * 0.03
    hits = []
    for name, g in geometry.items():
        if "bounds" not in g:
            continue
        lo, hi = g["bounds"]
        if (
            hi[ax_u] >= wu0 - pad_u
            and lo[ax_u] <= wu1 + pad_u
            and hi[ax_v] >= wv0 - pad_v
            and lo[ax_v] <= wv1 + pad_v
        ):
            hits.append(name)
    return sorted(hits)


def _find_clusters(bits, w, h, kind, view_name, union_count, geometry):
    seen = bytearray(w * h)
    min_area = max(18, int(0.005 * union_count))
    clusters = []
    for sy in range(h):
        for sx in range(w):
            idx = sy * w + sx
            if not bits[idx] or seen[idx]:
                continue
            seen[idx] = 1
            q = deque([(sx, sy)])
            area = 0
            x0 = x1 = sx
            y0 = y1 = sy
            while q:
                x, y = q.popleft()
                area += 1
                if x < x0:
                    x0 = x
                if x > x1:
                    x1 = x
                if y < y0:
                    y0 = y
                if y > y1:
                    y1 = y
                for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                    if 0 <= nx < w and 0 <= ny < h:
                        ni = ny * w + nx
                        if bits[ni] and not seen[ni]:
                            seen[ni] = 1
                            q.append((nx, ny))
            if area < min_area or (x1 - x0 + 1) < 3 or (y1 - y0 + 1) < 3:
                continue
            u0 = x0 / w - 0.5
            u1 = (x1 + 1) / w - 0.5
            # Image Y-down to normalized V-up.
            v0 = 1.0 - (y1 + 1) / h - 0.5
            v1 = 1.0 - y0 / h - 0.5
            bbox_norm = [round(u0, 3), round(v0, 3), round(u1, 3), round(v1, 3)]
            cu, cv = round((u0 + u1) / 2, 3), round((v0 + v1) / 2, 3)
            zone = _zone_label(cu, cv)
            area_pct = round(100.0 * area / max(1, union_count), 1)
            objs = _map_objects(view_name, bbox_norm, geometry)
            label = "не хватает геометрии" if kind == "missing" else "лишняя геометрия"
            part_hint = f" · {', '.join(objs[:3])}" if objs else ""
            clusters.append(
                {
                    "kind": kind,
                    "view": view_name,
                    "area_pct": area_pct,
                    "bbox_norm": bbox_norm,
                    "bbox_px": [x0, y0, x1, y1],
                    "center_norm": [cu, cv],
                    "zone": zone,
                    "objects": objs,
                    "summary": f"{VIEW_TITLES[view_name]} · {zone}: {label} ({area_pct}%){part_hint}",
                }
            )
    clusters.sort(key=lambda c: c["area_pct"], reverse=True)
    return clusters


def _place_on_canvas(info, scale, canvas_size):
    Image, _, _, _ = image_lib()
    cw, ch = info["size"]
    nw = max(1, round(cw * scale))
    nh = max(1, round(ch * scale))
    ox = (canvas_size - nw) // 2
    oy = (canvas_size - nh) // 2
    mask_c = Image.new("L", (canvas_size, canvas_size), 0)
    mask_c.paste(info["mask"].resize((nw, nh), Image.NEAREST), (ox, oy))
    rgb_c = Image.new("RGB", (canvas_size, canvas_size), (0, 0, 0))
    rgb_c.paste(info["rgb"].resize((nw, nh), Image.BILINEAR), (ox, oy))
    return mask_c, rgb_c


def render_diff_overlay(ref_bytes, ren_bytes, clusters, canvas_size=192):
    """Render cyan (missing) / coral-red (excess) overlay with cluster boxes."""
    Image, _, _, _ = image_lib()
    from PIL import ImageDraw

    n = canvas_size * canvas_size
    out = bytearray(n * 3)
    bg_r, bg_g, bg_b = 24, 28, 34
    for i in range(n):
        idx = i * 3
        r_on = ref_bytes[idx // 3] > 0
        q_on = ren_bytes[idx // 3] > 0
        if r_on and q_on:
            out[idx], out[idx + 1], out[idx + 2] = 154, 166, 180
        elif r_on:
            out[idx], out[idx + 1], out[idx + 2] = 56, 189, 248
        elif q_on:
            out[idx], out[idx + 1], out[idx + 2] = 255, 90, 79
        else:
            out[idx], out[idx + 1], out[idx + 2] = bg_r, bg_g, bg_b
    # Draw crisp white 1px reference silhouette outline.
    for y in range(1, canvas_size - 1):
        row = y * canvas_size
        for x in range(1, canvas_size - 1):
            p = row + x
            if ref_bytes[p] > 0 and (
                ref_bytes[p - 1] == 0
                or ref_bytes[p + 1] == 0
                or ref_bytes[p - canvas_size] == 0
                or ref_bytes[p + canvas_size] == 0
            ):
                o = p * 3
                out[o], out[o + 1], out[o + 2] = 242, 246, 250
    img = Image.frombytes("RGB", (canvas_size, canvas_size), bytes(out))
    draw = ImageDraw.Draw(img)
    for c in clusters[:4]:
        x0, y0, x1, y1 = c["bbox_px"]
        col = (125, 211, 252) if c["kind"] == "missing" else (255, 138, 128)
        draw.rectangle([max(0, x0 - 1), max(0, y0 - 1), min(canvas_size - 1, x1 + 1), min(canvas_size - 1, y1 + 1)], outline=col, width=1)
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def compare_view(ref_png, ren_png, view_name, geometry=None, canvas_size=192):
    """Compare a single reference view against a rendered view at common scale."""
    ref = extract_mask(ref_png)
    ren = extract_mask(ren_png)
    aspect_delta_pct = round(100.0 * (ren["aspect"] - ref["aspect"]) / max(ref["aspect"], 1e-6), 1)
    max_span = canvas_size - 20
    if view_name in ("front", "side"):
        # Normalize each image to unit height independently of pixel resolution
        # so draft vs full-res compares cleanly while preserving aspect drift.
        ref_scale = max_span / max(ref["size"][1], 1)
        ren_scale = max_span / max(ren["size"][1], 1)
        max_w = max(ref["size"][0] * ref_scale, ren["size"][0] * ren_scale)
        if max_w > max_span:
            shrink = max_span / max_w
            ref_scale *= shrink
            ren_scale *= shrink
    elif view_name == "top":
        ref_scale = max_span / max(ref["size"][0], 1)
        ren_scale = max_span / max(ren["size"][0], 1)
        max_h = max(ref["size"][1] * ref_scale, ren["size"][1] * ren_scale)
        if max_h > max_span:
            shrink = max_span / max_h
            ref_scale *= shrink
            ren_scale *= shrink
    else:
        ref_scale = max_span / max(ref["size"][0], ref["size"][1], 1)
        ren_scale = max_span / max(ren["size"][0], ren["size"][1], 1)

    ref_m, ref_rgb = _place_on_canvas(ref, ref_scale, canvas_size)
    ren_m, ren_rgb = _place_on_canvas(ren, ren_scale, canvas_size)
    rb = ref_m.tobytes()
    qb = ren_m.tobytes()
    rrgb = ref_rgb.tobytes()
    qrgb = ren_rgb.tobytes()

    total = canvas_size * canvas_size
    missing = bytearray(total)
    excess = bytearray(total)
    both_count = 0
    miss_count = 0
    exc_count = 0
    color_sum = 0.0
    for i in range(total):
        r_on = rb[i] > 0
        q_on = qb[i] > 0
        if r_on and q_on:
            both_count += 1
            b = i * 3
            color_sum += math.sqrt(
                (rrgb[b] - qrgb[b]) ** 2
                + (rrgb[b + 1] - qrgb[b + 1]) ** 2
                + (rrgb[b + 2] - qrgb[b + 2]) ** 2
            )
        elif r_on:
            missing[i] = 1
            miss_count += 1
        elif q_on:
            excess[i] = 1
            exc_count += 1

    union_count = max(1, both_count + miss_count + exc_count)
    iou = round(both_count / union_count, 5)
    missing_pct = round(100.0 * miss_count / union_count, 2)
    excess_pct = round(100.0 * exc_count / union_count, 2)
    color_delta = round(color_sum / max(1, both_count), 1)

    ref_holes = count_holes(ref["mask"], grid_max=96, min_hole_ratio=0.006)
    ren_holes = count_holes(ren["mask"], grid_max=96, min_hole_ratio=0.006)

    # Convert cluster coordinates from canvas space to the union silhouette bounding box for accurate 3D mapping.
    clusters = _find_clusters(missing, canvas_size, canvas_size, "missing", view_name, union_count, geometry)
    clusters += _find_clusters(excess, canvas_size, canvas_size, "excess", view_name, union_count, geometry)
    clusters.sort(key=lambda c: c["area_pct"], reverse=True)
    clusters = clusters[:6]

    overlay_png = render_diff_overlay(rb, qb, clusters, canvas_size=canvas_size)
    # Strip pixel-only boxes from JSON report.
    public_clusters = [
        {k: v for k, v in c.items() if k != "bbox_px"}
        for c in clusters
    ]
    report = {
        "view": view_name,
        "iou": iou,
        "missing_pct": missing_pct,
        "excess_pct": excess_pct,
        "aspect_delta_pct": aspect_delta_pct,
        "ref_holes": ref_holes,
        "ren_holes": ren_holes,
        "color_delta": color_delta,
        "ref_color": ref["color"],
        "ren_color": ren["color"],
        "clusters": public_clusters,
    }
    return report, overlay_png


def analyze_discrepancies(ref_map, rendered_map, geometry=None):
    """Analyze all overlapping reference/render views and rank discrepancies."""
    views_report = {}
    diff_images = {}
    issues = []
    affected = set()
    ious = []
    for v in VIEW_ORDER:
        if v not in ref_map or v not in rendered_map:
            continue
        vr, overlay = compare_view(ref_map[v], rendered_map[v], v, geometry=geometry)
        views_report[v] = vr
        diff_images[f"diff_{v}"] = overlay
        ious.append(vr["iou"])
        for c in vr["clusters"]:
            issues.append(
                {
                    "view": v,
                    "kind": c["kind"],
                    "zone": c["zone"],
                    "area_pct": c["area_pct"],
                    "objects": c["objects"],
                    "summary": c["summary"],
                }
            )
            affected.update(c["objects"])
        if abs(vr["aspect_delta_pct"]) >= 8.0:
            direction = "шире" if vr["aspect_delta_pct"] > 0 else "уже"
            issues.append(
                {
                    "view": v,
                    "kind": "proportion",
                    "zone": "общий габарит",
                    "area_pct": abs(vr["aspect_delta_pct"]),
                    "objects": [],
                    "summary": f"{VIEW_TITLES[v]} · пропорции: результат {direction} на {abs(vr['aspect_delta_pct']):.1f}%",
                }
            )
        if vr["ref_holes"] != vr["ren_holes"]:
            issues.append(
                {
                    "view": v,
                    "kind": "holes",
                    "zone": "внутренние контуры",
                    "area_pct": abs(vr["ref_holes"] - vr["ren_holes"]) * 10.0,
                    "objects": [],
                    "summary": f"{VIEW_TITLES[v]} · отверстия: в референсе {vr['ref_holes']}, в модели {vr['ren_holes']}",
                }
            )
        if vr["color_delta"] >= 45.0:
            issues.append(
                {
                    "view": v,
                    "kind": "color",
                    "zone": "материал",
                    "area_pct": round(vr["color_delta"] / 4.0, 1),
                    "objects": [],
                    "summary": f"{VIEW_TITLES[v]} · цвет: референс {vr['ref_color']}, модель {vr['ren_color']} (Δ {vr['color_delta']:.0f})",
                }
            )

    overall_iou = round(sum(ious) / len(ious), 5) if ious else 0.0
    issues.sort(key=lambda item: item["area_pct"], reverse=True)
    if not issues:
        summary = f"Совпадение {overall_iou:.1%} · заметных расхождений нет"
    else:
        summary = f"Совпадение {overall_iou:.1%} · {len(issues)} расхожд. · {issues[0]['summary']}"
    report = {
        "overall_iou": overall_iou,
        "views": views_report,
        "issues": issues[:12],
        "affected_objects": sorted(affected),
        "summary": summary,
    }
    return report, diff_images
