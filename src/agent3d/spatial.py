"""World-space triangle queries for Agent3D sessions. All lengths are metres."""

import io
from copy import deepcopy
from functools import cached_property
from itertools import combinations

import fcl
import numpy as np
import trimesh
from PIL import Image
from trimesh.ray.ray_pyembree import RayMeshIntersector

from agent3d.desk import require
from agent3d.glb_tools import _world_matrices, read_glb

SIDES = {
    "right": (1, 0, 0),
    "left": (-1, 0, 0),
    "front": (0, -1, 0),
    "back": (0, 1, 0),
    "top": (0, 0, 1),
    "bottom": (0, 0, -1),
}


def vector(data):
    v = np.asarray(data, dtype=float)
    require(v.shape == (3,) and np.isfinite(v).all(), "Expected finite xyz coordinates")
    return v


def unit(data):
    v = vector(data)
    length = np.linalg.norm(v)
    require(length > 1e-12, "Zero direction")
    return v / length


def camera_basis(cam):
    origin = vector(cam["at"])
    f = unit(vector(cam["look"]) - origin)
    right = np.cross(f, [0, 0, 1])
    right = unit(right) if np.linalg.norm(right) > 1e-7 else np.array([1.0, 0, 0])
    return (
        origin,
        np.stack([right, np.cross(right, f), f]),
        2 * np.tan(np.deg2rad(cam.get("fov", 36)) / 2),
    )


def resolve_id(value):
    return value.id if isinstance(value, ObjectRef) else value


class ObjectRef:
    def __init__(self, owner, name):
        self.owner = owner
        self.id = name

    def info(self):
        return self.owner.describe(self.id)

    def anchor(self, name):
        return self.owner.anchor(self.id, name)

    def surface(self, side="top"):
        require(side in SIDES, "Unknown side")
        return {"id": self.id, "side": side}

    def edge(self, side):
        return self.surface(side)


class Part:
    def __init__(self, name, mesh, mat, uv, alpha):
        self.name = name
        self.mesh = mesh
        self.mat = mat
        self.uv = uv
        self.hidden = False
        self.alpha = alpha
        self.transform = np.eye(4)

    def move(self, delta):
        self.mesh.apply_transform(delta)
        self.transform = delta @ self.transform
        for key in ("rays", "collider", "solid"):
            self.__dict__.pop(key, None)

    @cached_property
    def rays(self):
        return RayMeshIntersector(self.mesh)

    @cached_property
    def solid(self):
        mesh = self.mesh.copy()
        mesh.merge_vertices()
        return mesh

    @cached_property
    def components(self):
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components

        pairs = self.solid.face_adjacency
        n = len(self.mesh.faces)
        graph = coo_matrix((np.ones(len(pairs), np.uint8), pairs.T), shape=(n, n))
        return connected_components(graph, directed=False)[1]

    @cached_property
    def collider(self):
        model = fcl.BVHModel()
        model.beginModel(len(self.mesh.faces), len(self.mesh.vertices))
        model.addSubModel(
            np.asarray(self.mesh.vertices), np.asarray(self.mesh.faces, dtype=np.int32)
        )
        model.endModel()
        return fcl.CollisionObject(model)

    def material_info(self, deep=False):
        result = {
            "name": self.mat.get("name"),
            "uv": self.uv is not None,
            "texture_size": self.texture_size,
            "missing_uv": self.uv is None and bool(self.texture_size),
        }
        if self.uv is None:
            return result
        uv = self.uv[self.mesh.faces].astype(float)
        a, b = (uv[:, i] - uv[:, 0] for i in (1, 2))
        area = np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) * 0.5
        result.update(
            degenerate_uv=int((area < 1e-12).sum()),
            uv_area=float(area.sum()),
            outside_unit_tile=bool((uv < 0).any() or (uv > 1).any()),
        )
        if self.texture_size:
            density = np.sqrt(
                area * np.prod(self.texture_size) / np.maximum(self.mesh.area_faces, 1e-20)
            )
            result["texels_per_meter_p10_p50_p90"] = np.percentile(density, [10, 50, 90]).tolist()
        if deep:
            from shapely import polygons, union_all

            if area.sum() > 0:
                coverage = union_all(polygons(uv[area > 1e-12])).area
                result["uv_overlap_fraction"] = max(0.0, float(1 - coverage / area.sum()))
        return result

    def hits(self, origins, directions):
        # Alpha masked surfaces may have several cutouts before a solid hit.
        locations, rays, faces = self.rays.intersects_location(
            origins, directions, multiple_hits=self.alpha is not None
        )
        if len(rays) == 0:
            return
        if self.alpha is not None:
            weights = trimesh.triangles.points_to_barycentric(self.mesh.triangles[faces], locations)
            uv = (self.uv[self.mesh.faces[faces]] * weights[:, :, None]).sum(axis=1)
            h, w = self.alpha.shape
            from scipy.ndimage import map_coordinates

            a = map_coordinates(
                self.alpha, [uv[:, 1] * h - 0.5, uv[:, 0] * w - 0.5], order=1, mode="grid-wrap"
            )
            opacity = self.mat.get("pbrMetallicRoughness", {}).get("baseColorFactor", [1] * 4)[3]
            keep = a * opacity >= 255 * self.mat.get("alphaCutoff", 0.5)
            locations, rays, faces = locations[keep], rays[keep], faces[keep]
        dist = np.linalg.norm(locations - origins[rays], axis=1)
        if self.alpha is not None:
            order = np.argsort(dist)
            indices = order[np.unique(rays[order], return_index=True)[1]]
            rays, faces, dist = rays[indices], faces[indices], dist[indices]
        return rays, faces, dist


def load_parts(path):
    model, raw = read_glb(path)
    matrices = _world_matrices(model)

    def array(i, n):
        acc = model["accessors"][i]
        buf = model["bufferViews"][acc["bufferView"]]
        dtype = np.dtype({5126: "<f4", 5125: "<u4", 5123: "<u2", 5121: "u1"}[acc["componentType"]])
        stride = buf.get("byteStride", n * dtype.itemsize)
        return np.ndarray(
            (acc["count"], n),
            dtype,
            raw,
            buf.get("byteOffset", 0) + acc.get("byteOffset", 0),
            strides=(stride, dtype.itemsize),
        ).copy()

    for i, node in enumerate(model["nodes"]):
        if "mesh" not in node:
            continue
        name = node.get("name", str(i)).removeprefix("p_")
        world = np.asarray(matrices[i]).reshape(4, 4).T
        for prim in model["meshes"][node["mesh"]]["primitives"]:
            attributes = prim["attributes"]
            pos = array(attributes["POSITION"], 3) @ world[:3, :3].T + world[:3, 3]
            pos = pos[:, [0, 2, 1]] * [1, -1, 1]
            faces = array(prim["indices"], 1).reshape(-1, 3)
            if np.linalg.det(world[:3, :3]) < 0:
                faces = faces[:, ::-1]
            mesh = trimesh.Trimesh(pos, faces, process=False)
            uv = array(attributes["TEXCOORD_0"], 2) if "TEXCOORD_0" in attributes else None
            mat = deepcopy(model["materials"][prim["material"]]) if "material" in prim else {}
            alpha = None
            texture = mat.get("pbrMetallicRoughness", {}).get("baseColorTexture")
            size = None
            if texture:
                source = model["textures"][texture["index"]]["source"]
                view = model["bufferViews"][model["images"][source]["bufferView"]]
                start = view.get("byteOffset", 0)
                with Image.open(io.BytesIO(raw[start : start + view["byteLength"]])) as image:
                    size = image.size
                    if mat.get("alphaMode") == "MASK" and uv is not None:
                        alpha = np.asarray(image.convert("RGBA").getchannel("A"))
            part = Part(name, mesh, mat, uv, alpha)
            part.hidden = bool(node.get("extras", {}).get("a3d_hidden"))
            part.texture_size = size
            yield part


def proximity(p, q):
    result = fcl.DistanceResult()
    d = fcl.distance(
        p.collider, q.collider, fcl.DistanceRequest(enable_nearest_points=True), result
    )
    points = [v.tolist() for v in result.nearest_points]
    kind = "separated"
    if d <= 1e-7:
        kind = "contact"
        # FCL triangle contacts alone do not distinguish tangency from penetration.
        contact = fcl.CollisionResult()
        fcl.collide(
            p.collider,
            q.collider,
            fcl.CollisionRequest(num_max_contacts=64, enable_contact=True),
            contact,
        )
        if contact.contacts:
            points = [contact.contacts[0].pos.tolist()] * 2
        for a, b in ((p, q), (q, p)):
            if not b.solid.is_watertight:
                continue
            verts = a.mesh.vertices
            if len(verts) > 512:
                verts = verts[:: len(verts) // 512]
            inward = verts + (a.mesh.bounds.mean(axis=0) - verts) * 1e-5
            # Test the centres of candidate contact triangles as well, so
            # crossing bars are recognized even if all corners lie outside.
            indices = [c.b1 if a is p else c.b2 for c in contact.contacts]
            if indices:
                centers = a.mesh.triangles_center[indices]
                centers = centers + (a.mesh.bounds.mean(axis=0) - centers) * 1e-5
                inward = np.concatenate((inward, centers))
            if b.solid.contains(inward).any():
                kind = "overlap"
                break
    else:
        for a, b in ((p, q), (q, p)):
            if (
                (a.mesh.bounds[0] >= b.mesh.bounds[0]).all()
                and (a.mesh.bounds[1] <= b.mesh.bounds[1]).all()
                and b.solid.is_watertight
                and b.solid.contains(a.mesh.vertices[:1])[0]
            ):
                kind = "contained"
                break
    return {
        "a": p.name,
        "b": q.name,
        "distance": max(float(d), 0.0),
        "points": points,
        "relation": kind,
    }


class Spatial:
    def _indices(self, name):
        self._check()
        name = resolve_id(name)
        require(name in self.groups, f"Unknown object {name}")
        return self.groups[name]

    def _bounds(self, name):
        b = np.array([self.parts[i].mesh.bounds for i in self._indices(name)])
        return np.stack((b[:, 0].min(axis=0), b[:, 1].max(axis=0)))

    def describe(self, name):
        name = resolve_id(name)
        parts = [self.parts[i] for i in self._indices(name)]
        spec = self.doc.get("objects", {}).get(name) or self.doc.get("imports", {}).get(name, {})
        b = self._bounds(name)
        return dict(
            id=name,
            group=spec.get("group", "main"),
            shape=self.nodes.get(name, {}).get("shape"),
            parent=spec.get("parent"),
            on=spec.get("on", []),
            bounds=b.tolist(),
            center=b.mean(axis=0).tolist(),
            size=(b[1] - b[0]).tolist(),
            materials=[p.mat.get("name") for p in parts],
            faces=sum(len(p.mesh.faces) for p in parts),
            **self.labels.get(name, {}),
        )

    def graph(self, contacts=False):
        nodes = [self.describe(n) for n in self.groups]
        edges = []
        for n in nodes:
            if n["parent"]:
                edges.append([n["id"], "parent", n["parent"]])
            edges.extend([n["id"], "on", b] for b in n["on"])
        if contacts:
            edges.extend([r["a"], r["relation"], r["b"]] for r in self.collisions())
        return {"nodes": nodes, "edges": edges}

    def find(self, name=None, **filters):
        self._check()
        if name in self.groups and not filters:
            return ObjectRef(self, name)
        matches = []
        for key in self.groups:
            n = self.describe(key)
            if name and name not in (key, n.get("role"), *n.get("tags", [])):
                continue
            if all(n.get(k) == v for k, v in filters.items()):
                matches.append(key)
        require(len(matches) == 1, f"Expected one object, found {matches[:20]}")
        return ObjectRef(self, matches[0])

    def anchor(self, name, at="center"):
        bounds = self._bounds(name)
        p = bounds.mean(axis=0)
        if at != "center":
            for side in at.split("_"):
                require(side in SIDES, "Unknown anchor")
                a = np.array(SIDES[side])
                p = np.where(a > 0, bounds[1], np.where(a < 0, bounds[0], p))
        return p.tolist()

    def distance(self, a, b):
        require(resolve_id(a) != resolve_id(b), "Select two different objects")
        return min(
            (
                proximity(self.parts[i], self.parts[j])
                for i in self._indices(a)
                for j in self._indices(b)
            ),
            key=lambda r: (r["relation"] == "separated", r["distance"]),
        )

    def collisions(self, name=None, clearance=0):
        if name is not None:
            self._indices(name)
        names = list(self.groups)
        bounds = {k: self._bounds(k) for k in names}
        out = []
        for a, b in combinations(names, 2):
            if name is not None and resolve_id(name) not in (a, b):
                continue
            if np.any(
                np.maximum(bounds[a][0], bounds[b][0])
                > np.minimum(bounds[a][1], bounds[b][1]) + clearance
            ):
                continue
            r = self.distance(a, b)
            if r["relation"] != "separated" or r["distance"] <= clearance:
                out.append(r)
        return out

    def cast(self, origins, directions, only=None, exclude=(), max_distance=np.inf):
        self._check()
        ids = np.full(len(origins), -1, dtype=int)
        faces = ids.copy()
        distance = np.full(len(ids), np.inf)
        # Skip whole objects outside the ray segment before constructing
        # their per-mesh acceleration structure (especially for support probes).
        if len(origins) == 1:
            inv = 1 / np.where(np.abs(directions[0]) < 1e-30, 1e-30, directions[0])
        for i, p in enumerate(self.parts):
            if p.hidden and only is None:
                continue
            if (only is not None and p.name != resolve_id(only)) or p.name in exclude:
                continue
            if len(origins) == 1:
                lo, hi = (p.mesh.bounds - origins[0] + np.array([[-1e-9], [1e-9]])) * inv
                if max(0.0, np.minimum(lo, hi).max()) > min(
                    max_distance, distance[0], np.maximum(lo, hi).min()
                ):
                    continue
            hit = p.hits(origins, directions)
            if hit is None:
                continue
            idx, tri, d = hit
            keep = d < distance[idx]
            target = idx[keep]
            distance[target] = d[keep]
            ids[target] = i
            faces[target] = tri[keep]
        return ids, faces, distance

    def raycast(self, origin, direction, only=None, exclude=(), max_distance=np.inf):
        o = vector(origin)
        d = unit(direction)
        idx, face, dist = (
            a[0] for a in self.cast(o[None, :], d[None, :], only, exclude, max_distance)
        )
        if idx < 0 or dist > max_distance:
            return None
        p = self.parts[idx]
        return {
            "id": p.name,
            "primitive": int(idx),
            "face": int(face),
            "distance": float(dist),
            "point": (o + d * dist).tolist(),
            "normal": p.mesh.face_normals[face].tolist(),
            "material": p.mat.get("name"),
        }

    def sample_surface(self, name, count=1, side=None, seed=0):
        require(1 <= count <= 100000, "Invalid sample count")
        meshes = [self.parts[i].mesh for i in self._indices(name)]
        mesh = meshes[0] if len(meshes) == 1 else trimesh.util.concatenate(meshes)
        weights = mesh.area_faces.copy()
        if side:
            weights[mesh.face_normals @ unit(SIDES[side]) < 0.9] = 0
        require(weights.sum() > 0, "Empty surface")
        pts, index = trimesh.sample.sample_surface(mesh, count, face_weight=weights, seed=seed)
        return [
            {"point": p.tolist(), "normal": mesh.face_normals[f].tolist(), "face": int(f)}
            for p, f in zip(pts, index)
        ]

    def section(self, name, point, normal):
        lines = []
        for i in self._indices(name):
            segments = trimesh.intersections.mesh_plane(
                self.parts[i].mesh, unit(normal), vector(point)
            )
            lines.extend(segments.tolist())
        return lines

    def check_support(self, name, tolerance=0.001):
        b = self._bounds(name)
        hits = []
        # Sample only real bottom faces (e.g. chair legs, not the air between them).
        probes = []
        for i in self._indices(name):
            mesh = self.parts[i].mesh
            faces = np.flatnonzero(mesh.triangles_center[:, 2] <= b[0, 2] + tolerance)
            if len(faces):
                probes.extend(mesh.triangles_center[faces[:: max(1, len(faces) // 24)]])
            else:
                probes.append(mesh.vertices[np.argmin(mesh.vertices[:, 2])])
        for p in probes:
            p = p.copy()
            p[2] += tolerance
            hit = self.raycast(
                p, [0, 0, -1], exclude=[resolve_id(name)], max_distance=2 * tolerance
            )
            if hit:
                hits.append(hit["id"])
        return {
            "supported": bool(hits) or abs(b[0, 2]) <= tolerance,
            "by": sorted(set(hits)),
            "ground": bool(abs(b[0, 2]) <= tolerance),
        }

    def openings(self, name, side="top", tolerance=0.0001):
        """Return inner contour anchors of an axis-aligned near-surface section."""
        from shapely.geometry import Polygon

        normal = unit(SIDES[side])
        center = vector(self.anchor(name, side)) - normal * tolerance
        axes = np.flatnonzero(normal == 0)
        out = []
        for i in self._indices(name):
            section = self.parts[i].mesh.section(plane_normal=normal, plane_origin=center)
            if section is None:
                continue
            loops = [
                Polygon(loop[:, axes]).buffer(0)
                for loop in section.discrete
                if len(loop) > 3 and np.allclose(loop[0], loop[-1])
            ]
            for loop in loops:
                if loop.is_empty or not any(
                    other.contains(loop) and loop.area < other.area for other in loops
                ):
                    continue
                point = center + normal * tolerance
                point[axes] = loop.centroid.coords[0]
                out.append(
                    {
                        "center": point.tolist(),
                        "area": float(loop.area),
                        "perimeter": float(loop.length),
                    }
                )
        return out

    def closest_point(self, name, point):
        """Exact point-triangle distance using the cached triangle R-tree."""
        q = vector(point)
        candidates = []
        for i in self._indices(name):
            p = self.parts[i]
            pts, dist, face = trimesh.proximity.closest_point(p.mesh, q[None, :])
            candidates.append(
                {
                    "id": p.name,
                    "primitive": i,
                    "point": pts[0].tolist(),
                    "distance": float(dist[0]),
                    "face": int(face[0]),
                    "normal": p.mesh.face_normals[face[0]].tolist(),
                }
            )
        return min(candidates, key=lambda hit: hit["distance"])

    def component(self, primitive, face, mask=False):
        """Flood fill a picked triangle through welded shared edges."""
        require(type(primitive) is int and 0 <= primitive < len(self.parts), "Unknown primitive")
        part = self.parts[primitive]
        require(type(face) is int and 0 <= face < len(part.mesh.faces), "Unknown face")
        ids = np.flatnonzero(part.components == part.components[face])
        bounds = part.mesh.triangles[ids].reshape(-1, 3)
        info = {
            "id": part.name,
            "primitive": primitive,
            "seed": face,
            "faces": len(ids),
            "area": float(part.mesh.area_faces[ids].sum()),
            "bounds": [bounds.min(axis=0).tolist(), bounds.max(axis=0).tolist()],
        }
        if mask:
            require(
                self.last_frame and "primitive" in self.last_frame[0], "Render with passes first"
            )
            frames, folder, _ = self.last_frame
            selected = (frames["primitive"] == primitive + 1) & np.isin(frames["face"], ids + 1)
            path = folder / f"component-{primitive}-{face}.png"
            Image.fromarray(selected).save(path)
            info.update(file=str(path), pixels=int(selected.sum()))
        return info

    def self_intersections(self, name, limit=32):
        """Non-adjacent triangle contacts after welding seams, capped per query."""
        from agent3d.glb_tools import _tri_tri_overlap

        require(type(limit) is int and limit > 0, "Invalid contact limit")
        pairs = []
        for i in self._indices(name):
            mesh = self.parts[i].solid
            vertices = mesh.vertices.tolist()
            faces = mesh.faces.tolist()
            bounds = mesh.triangles_tree
            for j, tri in enumerate(mesh.triangles):
                box = np.concatenate((tri.min(axis=0), tri.max(axis=0)))
                for k in bounds.intersection(box):
                    if k <= j or not set(faces[j]).isdisjoint(faces[k]):
                        continue
                    if _tri_tri_overlap(vertices, faces[j], vertices, faces[k]):
                        pairs.append({"primitive": i, "faces": [j, k]})
                        if len(pairs) >= limit:
                            return pairs
        return pairs
