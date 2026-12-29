"""Evaluate modifier stacks in object space, in metres."""

from collections import defaultdict

import numpy as np
import trimesh as tm


def mesh(v, f):
    return tm.Trimesh(v, f, process=False)


def polygons(m):
    # Recover simple planar faces from the source triangulation. Keep holes triangulated.
    taken = set()
    for group in m.facets:
        edges = m.edges.reshape(-1, 3, 2)[group].reshape(-1, 2)
        border = edges[tm.grouping.group_rows(np.sort(edges, axis=1), require_count=1).reshape(-1)]
        links = dict(border.tolist())
        if len(links) != len(border) or not links:
            continue
        loop = [next(iter(links))]
        while loop[-1] in links:
            loop.append(links.pop(loop[-1]))
        if not links and loop[0] == loop[-1] and len(loop) > 3:
            yield loop[:-1]
            taken.update(group)
    for i, f in enumerate(m.faces):
        if i not in taken:
            yield f.tolist()


def edges(face):
    return zip(face, face[1:] + face[:1])


def subdivide(m, levels, crease):
    v = np.asarray(m.vertices)
    faces = list(polygons(m))
    for _ in range(levels):
        if sum(map(len, faces)) > 1000000:
            raise ValueError("Subdivision budget exceeded")
        centers = np.array([v[f].mean(0) for f in faces])
        adj = defaultdict(list)
        verts = defaultdict(list)
        for i, f in enumerate(faces):
            for a, b in edges(f):
                adj[min(a, b), max(a, b)].append(i)
                verts[a].append(i)
        points = list(v)
        mid = {}
        neighbors = defaultdict(list)
        boundary = defaultdict(list)
        for (a, b), ids in adj.items():
            p = (v[a] + v[b]) / 2
            neighbors[a].append(p)
            neighbors[b].append(p)
            if len(ids) == 2:
                p = crease * p + (1 - crease) * (2 * p + centers[ids].sum(0)) / 4
            else:
                boundary[a].append(b)
                boundary[b].append(a)
            mid[a, b] = mid[b, a] = len(points)
            points.append(p)
        for a, ids in verts.items():
            n = len(ids)
            p = (centers[ids].mean(0) + 2 * np.mean(neighbors[a], 0) + (n - 3) * v[a]) / n
            if boundary[a]:
                p = 0.75 * v[a] + 0.25 * v[boundary[a]].mean(0)
            points[a] = crease * v[a] + (1 - crease) * p
        base = len(points)
        v = np.vstack((points, centers))
        faces = [
            [a, mid[a, b], base + i, mid[f[j - 1], a]]
            for i, f in enumerate(faces)
            for j, (a, b) in enumerate(edges(f))
        ]
    result = mesh(v, [[a, b, c] for a, b, c, d in faces] + [[a, c, d] for a, b, c, d in faces])
    result.remove_unreferenced_vertices()
    return result


def bevel(m, width, segments, profile, weights):
    if not m.is_volume or width <= 0:
        raise ValueError("Bevel needs a closed mesh and positive width")
    v = np.asarray(m.vertices)
    pts = []
    tris = []
    sides = {}
    corners = defaultdict(list)

    def point(p):
        pts.append(p)
        return len(pts) - 1

    def fan(ring):
        center = point(np.mean([pts[i] for i in ring], 0))
        tris.extend([center, a, b] for a, b in edges(ring))

    for f in polygons(m):
        ring = []
        for j, (a, b) in enumerate(edges(f)):
            x, y = v[f[j - 1]] - v[a], v[b] - v[a]
            u, w = np.linalg.norm(x), np.linalg.norm(y)
            direction = x / u + y / w
            amount = min(
                0.45 * min(u, w),
                width * weights.get(str(a), 1) / max(1e-6, np.linalg.norm(np.cross(x / u, y / w))),
            )
            ring.append(point(v[a] + direction * amount))
        fan(ring)
        for (a, b), (i, j) in zip(edges(f), edges(ring)):
            sides[a, b] = i, j
    for (a, b), (i, j) in sides.items():
        if a > b:
            continue
        l, k = sides[b, a]
        p, q = i, j
        for s in range(1, segments + 1):
            t = s / segments

            def arc(start, end, origin, t=t):
                if t == 1:
                    return end
                return point(
                    (1 - t) * pts[start]
                    + t * pts[end]
                    + 2 * profile * t * (1 - t) * (2 * v[origin] - pts[start] - pts[end])
                )

            r, h = arc(i, k, a), arc(j, l, b)
            tris.extend([[q, p, r], [q, r, h]])
            corners[a].append((r, p))
            corners[b].append((q, h))
            p, q = r, h
    for a, links in corners.items():
        nxt = dict(links)
        ring = [next(iter(nxt))]
        while ring[-1] in nxt:
            ring.append(nxt.pop(ring[-1]))
        if nxt:
            raise ValueError("Non-manifold bevel corner")
        fan(ring[:-1])
    return mesh(pts, tris)


def transfer(old, new, values):
    chunks = []
    for points in np.array_split(new.vertices, 1 + len(new.vertices) // 2048):
        q, _, idx = tm.proximity.closest_point(old, points)
        weights = tm.triangles.points_to_barycentric(old.triangles[idx], q)
        chunks.append(np.einsum("ij,ijk->ik", weights, values[old.faces[idx]]))
    return np.vstack(chunks)


def simplify(m, count, uv):
    """Collapse indexed edges. Lock duplicated positions at UV seams and open borders."""
    import meshoptimizer as opt

    vertices = np.ascontiguousarray(m.vertices, np.float32)
    indices = np.ascontiguousarray(m.faces, np.uint32).ravel()
    dst = np.empty_like(indices)
    args = {
        "target_index_count": count * 3,
        "target_error": 1.0,
        "options": opt.SIMPLIFY_LOCK_BORDER,
    }
    if uv.size:
        if uv.shape != (len(vertices), 2):
            raise ValueError("Invalid UV buffer")
        _, inverse, counts = np.unique(vertices, axis=0, return_inverse=True, return_counts=True)
        # Exclude triangles incident to a seam. The remaining border is locked
        # by the indexed simplifier, so both sides retain exactly the same seam.
        seam = counts[inverse.ravel()] > 1
        protect = seam[m.faces].any(axis=1)
        fixed = indices.reshape(-1, 3)[protect].ravel()
        indices = indices.reshape(-1, 3)[~protect].ravel()
        args["target_index_count"] -= len(fixed)
        if args["target_index_count"] < 3 or not indices.size:
            return m, uv
    else:
        fixed = np.empty(0, np.uint32)
    n = opt.simplify(dst, indices, vertices, **args)
    dst[n : n + len(fixed)] = fixed
    n += len(fixed)
    keep, new = np.unique(dst[:n], return_inverse=True)
    result = mesh(m.vertices[keep], new.reshape(-1, 3))
    if m.is_watertight and not result.is_watertight:
        raise ValueError("Simplification would open a closed mesh")
    return result, uv[keep] if uv.size else uv


def integer(value, lo, hi):
    if type(value) != int or not lo <= value <= hi:
        raise ValueError(f"Expected integer {lo}..{hi}")
    return value


def apply_stack(mo, stack, objs):
    from .mesh_stage import _local_to_world, _solidify_mesh, _world_to_local
    from .shaders import field

    m = mesh(mo.verts, mo.faces)
    uv = np.asarray(mo.uvs)
    normals = None
    history = []
    for op in stack:
        if not op.get("enabled", True):
            continue
        kind = op["type"]
        old = m.copy()
        v = np.asarray(m.vertices).copy()
        axis = ("x", "y", "z").index(op.get("axis", "z"))
        for parameter in ("profile", "crease"):
            if parameter in op and not 0 <= op[parameter] <= 1:
                raise ValueError(f"{parameter} must be in [0,1]")
        if kind == "weighted_normal":
            face = m.face_normals * m.area_faces[:, None] ** op.get("power", 1)
            normals = np.zeros_like(v)
            np.add.at(normals, m.faces.ravel(), np.repeat(face, 3, 0))
            normals = tm.unitize(normals)
        elif kind == "subdivision":
            m.merge_vertices()
            m = subdivide(m, integer(op.get("levels", 1), 1, 5), op.get("crease", 0))
        elif kind == "bevel":
            m.merge_vertices()
            m = bevel(
                m,
                op.get("width", 0.01),
                integer(op.get("segments", 3), 1, 32),
                op.get("profile", 0.5),
                op.get("weights", {}),
            )
        elif kind == "mirror":
            plane = np.eye(3)[axis]
            origin = plane * op.get("offset", 0)
            if op.get("bisect"):
                m = m.slice_plane(origin, plane)
            mirror = m.copy().apply_transform(tm.transformations.reflection_matrix(origin, plane))
            m = tm.util.concatenate([m, mirror])
            if op.get("weld", True):
                m.merge_vertices(digits_vertex=integer(op.get("precision", 7), 1, 12))
                m.update_faces(m.unique_faces() & m.nondegenerate_faces())
        elif kind == "array":
            n = integer(op.get("count", 2), 1, 4096)
            if n * len(m.faces) > 2000000:
                raise ValueError("Array budget exceeded")
            copies = []
            if "curve" in op:
                path = np.asarray(op["curve"], float)
                length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
                if len(path) < 2 or np.any(np.diff(length) <= 0):
                    raise ValueError("Invalid curve")
                pos = np.array(
                    [np.interp(np.linspace(0, length[-1], n), length, a) for a in path.T]
                ).T
            else:
                pos = np.arange(n)[:, None] * op.get("offset", [1, 0, 0])
            for i, p in enumerate(pos):
                item = m.copy()
                if op.get("align") and n > 1:
                    item.apply_transform(
                        tm.geometry.align_vectors(
                            np.eye(3)[axis], pos[min(n - 1, i + 1)] - pos[max(0, i - 1)]
                        )
                    )
                copies.append(item.apply_translation(p))
            m = tm.util.concatenate(copies)
            if uv.size:
                uv = np.tile(uv, (n, 1))
        elif kind in ("boolean", "shrinkwrap", "surface_deform"):
            other = objs[op["target"]]
            target = mesh(
                [_world_to_local(mo, _local_to_world(other, p)) for p in other.verts], other.faces
            )
            if kind == "boolean":
                m.merge_vertices()
                target.merge_vertices()
                fn = {
                    "difference": tm.boolean.difference,
                    "union": tm.boolean.union,
                    "intersection": tm.boolean.intersection,
                }[op.get("operation", "difference")]
                m = fn([m, target], engine="manifold")
            else:
                bind = mesh(op["bind"], target.faces) if kind == "surface_deform" else target
                if kind == "surface_deform" and len(bind.vertices) != len(target.vertices):
                    raise ValueError("Bind topology changed")
                q, _, ids = tm.proximity.closest_point(bind, v)
                bary = tm.triangles.points_to_barycentric(bind.triangles[ids], q)
                dest = np.einsum("ij,ijk->ik", bary, target.triangles[ids])
                if kind == "surface_deform":
                    dest += v - q
                m.vertices = v + op.get("strength", 1) * (
                    dest + target.face_normals[ids] * op.get("offset", 0) - v
                )
        elif kind == "lattice":
            from scipy.ndimage import map_coordinates

            grid = np.asarray(op["offsets"], float)
            if grid.ndim != 4 or grid.shape[-1] != 3:
                raise ValueError("Expected X by Y by Z lattice of offsets")
            coords = (
                (v - m.bounds[0]) / np.maximum(m.extents, 1e-9) * (np.array(grid.shape[:3]) - 1)
            )
            m.vertices = v + np.stack(
                [
                    map_coordinates(g, coords.T, order=1, mode="nearest")
                    for g in grid.transpose(3, 0, 1, 2)
                ],
                1,
            )
        elif kind == "displace":
            values = field(m, uv, op["graph"], (mo.pbr_bundle or {}).get("images", []))
            m.vertices = v + m.vertex_normals * (values - op.get("midlevel", 0.5)) * op.get(
                "strength", 0.01
            )
        elif kind in ("decimate", "retopology", "voxel_remesh"):
            if kind != "decimate":
                pitch = op.get("pitch", m.extents.max() / 48)
                if pitch <= 0 or np.prod(m.extents / pitch + 3) > 4000000:
                    raise ValueError("Voxel budget exceeded")
                vox = m.voxelized(pitch).fill()
                m = vox.marching_cubes.apply_transform(vox.transform)
            if kind != "voxel_remesh":
                count = integer(
                    op.get("faces", int(len(m.faces) * op.get("ratio", 0.5))), 4, len(m.faces)
                )
                source = uv if kind == "decimate" else np.array([])
                m, mapped = simplify(m, count, source)
                if kind == "decimate":
                    uv = mapped
        elif kind == "smooth":
            tm.smoothing.filter_taubin(
                m, lamb=op.get("strength", 0.5), iterations=integer(op.get("iterations", 5), 1, 100)
            )
        elif kind == "solidify":
            m = mesh(*_solidify_mesh(m.vertices.tolist(), m.faces.tolist(), op["thickness"])[:2])
        elif kind in ("twist", "bend"):
            x, y = (axis + 1) % 3, (axis + 2) % 3
            angle = np.radians(op["angle"])
            if not angle or not m.extents[axis]:
                raise ValueError("Invalid bend or twist")
            radius = m.extents[axis] / angle
            t = v[:, axis] / radius
            a, b = (v[:, x], v[:, y]) if kind == "twist" else (radius + v[:, x], 0)
            v[:, x], v[:, y if kind == "twist" else axis] = (
                a * np.cos(t) - b * np.sin(t) - (radius if kind == "bend" else 0),
                a * np.sin(t) + b * np.cos(t),
            )
            m.vertices = v
        if not 0 < len(m.faces) <= 2000000 or not np.isfinite(m.vertices).all():
            raise ValueError("Invalid modifier output")
        if kind != "weighted_normal":
            normals = None
        if (
            uv.size
            and kind not in ("array", "decimate")
            and (len(uv) != len(m.vertices) or not np.array_equal(old.faces, m.faces))
        ):
            uv = transfer(old, m, uv)
        history.append({"key": op["key"], "faces": len(m.faces)})
    mo.verts, mo.faces, mo.uvs = m.vertices.tolist(), m.faces.tolist(), uv.tolist()
    mo.normals = normals.tolist() if normals is not None else None
    mo.extras["modifierHistory"] = history
