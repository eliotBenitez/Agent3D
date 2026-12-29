"""Persistent spatial pages and camera-relative instance batches for large worlds."""

import io
import json
import sqlite3
from collections import OrderedDict
from contextlib import closing, contextmanager
from itertools import product
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

from .desk import require
from .fiber_data import mesh_data
from .lod import LODThresholds, screen_space_radius
from .transactions import _validate_safe_name

_SCHEMA = """
CREATE TABLE IF NOT EXISTS prototypes(name TEXT PRIMARY KEY, spec TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS buffers(name TEXT, level INTEGER, data BLOB, PRIMARY KEY(name,level));
CREATE TABLE IF NOT EXISTS regions(name TEXT PRIMARY KEY, revision INTEGER, count INTEGER);
CREATE TABLE IF NOT EXISTS pages(id INTEGER PRIMARY KEY AUTOINCREMENT, region TEXT, prototype TEXT,
    bounds TEXT, count INTEGER, transforms BLOB);
CREATE INDEX IF NOT EXISTS by_region ON pages(region);
CREATE VIRTUAL TABLE IF NOT EXISTS spatial USING rtree(id,x0,x1,y0,y1,z0,z1);
CREATE TRIGGER IF NOT EXISTS clean AFTER DELETE ON pages BEGIN
    DELETE FROM spatial WHERE id=old.id;
END;
"""
_CORNERS = np.array(list(product((-1, 1), repeat=3)))
_PAGE_SIZE = 4096


def _xyz(value):
    p = np.asarray(value, dtype=np.float64)
    require(p.shape == (3,) and np.isfinite(p).all(), "Expected a finite XYZ vector")
    return p


def _placements(values):
    try:
        rows = np.asarray(values, dtype=np.float64)
    except ValueError:
        # JSON may omit the scale on individual placements.
        if not isinstance(values, (tuple, list)) or not all(
            isinstance(row, (tuple, list)) and len(row) in (3, 4) for row in values
        ):
            raise
        rows = np.asarray([(*row, 1.0) if len(row) == 3 else row for row in values], dtype=np.float64)
    require(
        rows.ndim == 2 and len(rows) > 0 and rows.shape[1] in (3, 4) and np.isfinite(rows).all(),
        "Expected rows of XYZ or XYZ and uniform scale",
    )
    if rows.shape[1] == 3:
        rows = np.column_stack((rows, np.ones(len(rows))))
    require((rows[:, 3] > 0).all(), "Scale must be positive")
    return rows


def _partition(rows):
    if len(rows) <= _PAGE_SIZE:
        yield rows
        return
    xyz = rows[:, :3]
    axis = np.ptp(xyz, axis=0).argmax()
    mid = len(rows) // 2
    order = np.argpartition(xyz[:, axis], mid)
    yield from _partition(rows[order[:mid]])
    yield from _partition(rows[order[mid:]])


def _bounds(rows, bounds):
    low, high = np.asarray(bounds)
    return np.array(
        [(rows[:, :3] + low * rows[:, 3:]).min(axis=0), (rows[:, :3] + high * rows[:, 3:]).max(axis=0)]
    )


def _box(bounds):
    low, high = np.asarray(bounds)
    mesh = trimesh.creation.box(extents=np.maximum(high - low, 1e-6))
    return np.asarray(mesh.vertices + (low + high) * 0.5, dtype="<f4"), np.asarray(mesh.faces, dtype="<u4")


def _levels(verts, faces, uv):
    from .modifiers import simplify

    yield verts, faces, uv
    if len(faces) > 24:
        try:
            reduced, coords = simplify(trimesh.Trimesh(verts, faces, process=False), len(faces) // 2, uv)
            if 0 < len(reduced.faces) < len(faces):
                yield reduced.vertices, reduced.faces, coords
        except (ImportError, ValueError):
            # A locked seam or the absence of the optional optimizer still permits a proxy.
            pass
    if len(faces) > 12:
        v, f = _box([verts.min(0), verts.max(0)])
        yield v, f, np.empty((0, 2))


def _unit(v):
    size = np.linalg.norm(v)
    require(size > 1e-10, "Camera direction cannot be zero")
    return v / size


class _Camera:
    def __init__(self, at, look, fov, aspect, near, far, height, occluders):
        self.at = _xyz(at)
        forward = _unit(_xyz(look) - self.at)
        right = np.cross(forward, [0, 0, 1])
        right = _unit(right) if np.linalg.norm(right) > 1e-7 else np.array([1.0, 0, 0])
        up = np.cross(right, forward)
        require(
            np.isfinite([fov, aspect, near, far, height]).all()
            and 0 < fov <= 170
            and aspect > 0
            and 0 <= near < far
            and height > 0,
            "Invalid perspective camera",
        )
        self.height, self.fov = height, fov
        h = np.tan(np.deg2rad(fov) * 0.5)
        w = h * aspect
        self.forward = forward
        self.planes = np.array(
            [forward, -forward, forward * w + right, forward * w - right, forward * h + up, forward * h - up]
        )
        self.limits = np.array([near, -far, 0, 0, 0, 0])
        corners = np.array(
            [
                self.at + z * (forward + x * w * right + y * h * up)
                for x, y, z in product((-1, 1), (-1, 1), (near, far))
            ]
        )
        self.bounds = corners.min(0), corners.max(0)
        self.blockers = []
        for a, b in occluders:
            low, high = _xyz(a) - self.at, _xyz(b) - self.at
            require((low < high).all(), "Expected solid occluder min and max corners")
            if (low > 0).any() or (high < 0).any():
                self.blockers.append((low, high))

    def visible(self, center, extent):
        # Box support along each inward plane. Coordinates here are eye-relative.
        mask = ((center @ self.planes.T + extent @ np.abs(self.planes).T) >= self.limits).all(axis=1)
        for low, high in self.blockers:
            ids = np.flatnonzero(mask)
            if not len(ids):
                break
            # A convex box casts a convex shadow. Cull only if every corner ray
            # enters the blocker strictly before the target, with no overlap.
            c, e = center[ids], extent[ids]
            hidden = ((c - e > high) | (c + e < low)).any(axis=1)
            for sign in _CORNERS:
                ray = c + sign * e
                parallel = ray == 0
                inv = np.divide(1.0, ray, where=~parallel, out=np.zeros_like(ray))
                a, b = low * inv, high * inv
                entry = np.where(parallel, -np.inf, np.minimum(a, b)).max(1)
                exit_ = np.where(parallel, np.inf, np.maximum(a, b)).min(1)
                hidden &= (
                    (entry < 1)
                    & (exit_ > np.maximum(0, entry))
                    & ~(parallel & ((low > 0) | (high < 0))).any(1)
                )
            mask[ids[hidden]] = False
        return mask


class WorldStream:
    """Immutable prototypes and revisioned, independently replaceable regions."""

    def __init__(self, root, name="default", budget_mb=64):
        self.root = Path(root)
        self.name = _validate_safe_name(name, "world")
        self.folder = self.root / ".agent3d" / "worlds" / self.name
        require(np.isfinite(budget_mb) and budget_mb > 0, "Expected a positive cache budget")
        self.budget = int(budget_mb * 1024**2)
        self.cache = OrderedDict()
        self.resident = 0
        self.metrics = {}
        self.folder.mkdir(parents=True, exist_ok=True)
        self.database = self.folder / "world.sqlite"
        with closing(sqlite3.connect(self.database, timeout=10)) as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(_SCHEMA)

    @contextmanager
    def _db(self, write=False):
        db = sqlite3.connect(self.database, timeout=10)
        try:
            with db:
                db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
                yield db
        finally:
            db.close()

    def _buffer(self, db, name, level):
        key = (name, level)
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        size = db.execute("SELECT length(data) FROM buffers WHERE name=? AND level=?", key).fetchone()[0]
        if size > self.budget:
            raise MemoryError(f"Buffer {key} needs {size} bytes, budget is {self.budget}")
        while self.resident + size > self.budget:
            self.resident -= len(self.cache.popitem(last=False)[1])
            self.metrics["evictions"] += 1
        data = db.execute("SELECT data FROM buffers WHERE name=? AND level=?", key).fetchone()[0]
        self.cache[key] = data
        self.resident += size
        self.metrics["read_bytes"] += size
        return data

    @staticmethod
    def _spec(db, name):
        row = db.execute("SELECT spec FROM prototypes WHERE name=?", (name,)).fetchone()
        require(row is not None, f"Unknown prototype {name}")
        return json.loads(row[0])

    def prototype(self, name, source, *, texture=None):
        """Freeze one mesh, optional base-color mip chain and reduced geometry."""
        _validate_safe_name(name, "prototype")
        v, f, uv = mesh_data(self.root, source)
        uv = np.asarray(uv, dtype=np.float32)
        require(not uv.size or (uv.shape == (len(v), 2) and np.isfinite(uv).all()), "Invalid UVs")
        spec = {"bounds": [v.min(0).tolist(), v.max(0).tolist()], "levels": [], "mips": [], "count": 1}
        with self._db(True) as db:
            for i, (verts, faces, coords) in enumerate(_levels(v, f, uv)):
                data = (
                    np.asarray(verts, "<f4").tobytes()
                    + np.asarray(faces, "<u4").tobytes()
                    + np.asarray(coords, "<f4").tobytes()
                )
                db.execute("INSERT INTO buffers VALUES(?,?,?)", (name, i, data))
                spec["levels"].append([len(verts), len(faces), bool(coords.size)])
            if texture is not None:
                require(uv.size, "Textured prototypes require UV coordinates")
                with Image.open(texture) as source_image:
                    image = source_image.convert("RGBA")
                while True:
                    spec["mips"].append(max(image.size))
                    stream = io.BytesIO()
                    image.save(stream, format="PNG")
                    db.execute(
                        "INSERT INTO buffers VALUES(?,?,?)", (name, -len(spec["mips"]), stream.getvalue())
                    )
                    if max(image.size) == 1:
                        break
                    image = image.resize(tuple(max(1, x // 2) for x in image.size), Image.Resampling.LANCZOS)
            db.execute("INSERT INTO prototypes VALUES(?,?)", (name, json.dumps(spec)))
        return spec

    def group(self, name, children):
        """Compose existing prototypes recursively using relative XYZ and scale."""
        _validate_safe_name(name, "group")
        require(isinstance(children, dict) and children, "Expected named child placements")
        bounds = []
        spec = {"children": {}, "count": 0}
        with self._db(True) as db:
            for child, values in children.items():
                rows = _placements(values)
                nested = self._spec(db, child)
                bounds.append(_bounds(rows, nested["bounds"]))
                spec["children"][child] = rows.tolist()
                spec["count"] += len(rows) * nested["count"]
            spec["bounds"] = [np.min(bounds, axis=(0, 1)).tolist(), np.max(bounds, axis=(0, 1)).tolist()]
            db.execute("INSERT INTO prototypes VALUES(?,?)", (name, json.dumps(spec)))
        return {"name": name, "instances": spec["count"]}

    def put(self, region, placements, *, expected=0):
        """Atomically replace a region. A new region starts at revision zero."""
        _validate_safe_name(region, "region")
        require(isinstance(placements, dict), "Expected a mapping from prototypes to transforms")
        with self._db(True) as db:
            row = db.execute("SELECT revision FROM regions WHERE name=?", (region,)).fetchone()
            revision = row[0] if row else 0
            require(expected == revision, f"Stale region {region}, current revision {revision}")
            db.execute("DELETE FROM pages WHERE region=?", (region,))
            count = 0
            for key, values in placements.items():
                spec = self._spec(db, key)
                for rows in _partition(_placements(values)):
                    bounds = _bounds(rows, spec["bounds"])
                    require(
                        np.isfinite(bounds).all() and np.abs(bounds).max() < 1e35, "Invalid spatial bounds"
                    )
                    cursor = db.execute(
                        "INSERT INTO pages(region,prototype,bounds,count,transforms) VALUES(?,?,?,?,?)",
                        (
                            region,
                            key,
                            json.dumps(bounds.tolist()),
                            len(rows),
                            rows.astype("<f8", copy=False).tobytes(),
                        ),
                    )
                    db.execute(
                        "INSERT INTO spatial VALUES(?,?,?,?,?,?,?)",
                        (cursor.lastrowid, *bounds.T.ravel().tolist()),
                    )
                    count += len(rows) * spec["count"]
            db.execute("INSERT OR REPLACE INTO regions VALUES(?,?,?)", (region, revision + 1, count))
        return {"region": region, "revision": revision + 1, "instances": count}

    def region(self, name):
        with self._db() as db:
            row = db.execute("SELECT revision FROM regions WHERE name=?", (name,)).fetchone()
            require(row is not None, "Unknown region")
            placements = {}
            for key, data in db.execute(
                "SELECT prototype,transforms FROM pages WHERE region=? ORDER BY id", (name,)
            ):
                placements.setdefault(key, []).extend(np.frombuffer(data, "<f8").reshape(-1, 4).tolist())
            return {"revision": row[0], "placements": placements}

    def summary(self):
        with self._db() as db:
            regions, count = db.execute(
                "SELECT count(*),coalesce(sum(count),0) FROM regions WHERE count>0"
            ).fetchone()
            pages = db.execute("SELECT count(*) FROM pages").fetchone()[0]
        return {
            "name": self.name,
            "regions": regions,
            "instances": count,
            "pages": pages,
            "cache_bytes": self.resident,
            "budget_bytes": self.budget,
        }

    def _leaves(self, db, key, rows):
        spec = self._spec(db, key)
        if "children" not in spec:
            yield key, spec, rows
            return
        for child, placements in spec["children"].items():
            for child_row in placements:
                composed = rows[:, 3:] * child_row
                composed[:, :3] += rows[:, :3]
                yield from self._leaves(db, child, composed)

    def _batch(self, db, name, spec, level, rows, mip):
        data = self._buffer(db, name, level)
        nv, nf, textured = spec["levels"][level]
        verts = np.frombuffer(data, "<f4", nv * 3).reshape(-1, 3)
        faces = np.frombuffer(data, "<u4", nf * 3, offset=nv * 12).reshape(-1, 3)
        uv = np.frombuffer(data, "<f4", offset=(nv + nf) * 12).reshape(-1, 2) if textured else None
        image = self._buffer(db, name, -mip - 1) if textured and spec["mips"] else None
        return {
            "name": name,
            "level": level,
            "transforms": rows,
            "verts": verts,
            "faces": faces,
            "uvs": uv,
            "texture": image,
            "mip": mip if image else None,
        }

    def _scan(self, db, cam, origin, region, lod, hlod_px):
        self.metrics = {
            "pages_read": 0,
            "read_bytes": 0,
            "evictions": 0,
            "draws": 0,
            "instances": 0,
            "triangles": 0,
            "hlod": 0,
        }
        sql = "SELECT p.id,p.prototype,p.bounds,p.count FROM pages p"
        args = []
        if cam:
            low, high = cam.bounds
            sql += (
                " JOIN spatial s ON s.id=p.id WHERE x0<=? AND x1>=? AND y0<=? AND y1>=? AND z0<=? AND z1>=?"
            )
            args = np.stack([high, low], axis=1).ravel().tolist()
        else:
            sql += " WHERE p.region=? ORDER BY p.id"
            args = [region]
        for page, key, bounds, count in db.execute(sql, args):
            low, high = np.asarray(json.loads(bounds)) - origin
            center, extent = (low + high) * 0.5, (high - low) * 0.5
            if cam:
                if not cam.visible(center[None, :], extent[None, :])[0]:
                    continue
                radius = np.linalg.norm(extent)
                depth = center @ cam.forward - radius
                if (
                    count > 1
                    and depth > 0
                    and hlod_px > 0
                    and screen_space_radius(radius, depth, cam.fov, cam.height) < hlod_px
                ):
                    verts, faces = _box([-extent, extent])
                    self.metrics["hlod"] += 1
                    yield {
                        "name": f"@{page}",
                        "level": 0,
                        "transforms": np.array([[*center, 1.0]]),
                        "verts": verts,
                        "faces": faces,
                        "uvs": None,
                        "texture": None,
                        "mip": None,
                    }
                    continue
            data = db.execute("SELECT transforms FROM pages WHERE id=?", (page,)).fetchone()[0]
            self.metrics["pages_read"] += 1
            self.metrics["read_bytes"] += len(data)
            rows = np.frombuffer(data, "<f8").reshape(-1, 4).copy()
            rows[:, :3] -= origin
            for name, spec, poses in self._leaves(db, key, rows):
                level = mip = 0
                if cam:
                    a, b = np.array(spec["bounds"])
                    centers = poses[:, :3] + poses[:, 3:] * (a + b) * 0.5
                    extents = poses[:, 3:] * (b - a) * 0.5
                    mask = cam.visible(centers, extents)
                    if not mask.any():
                        continue
                    poses = poses[mask]
                    if lod:
                        radii = np.linalg.norm(extents[mask], axis=1)
                        depths = centers[mask] @ cam.forward
                        px = (
                            radii
                            * screen_space_radius(1, 1, cam.fov, cam.height)
                            / np.maximum(depths - radii, 1e-6)
                        )
                        thresholds = LODThresholds()
                        levels = np.where(
                            px >= thresholds.lod0_min_px, 0, np.where(px >= thresholds.lod1_min_px, 1, 2)
                        )
                        levels = np.minimum(levels, len(spec["levels"]) - 1)
                        for level in np.unique(levels):
                            selected = levels == level
                            if spec["mips"]:
                                mip = max(
                                    (
                                        i
                                        for i, width in enumerate(spec["mips"])
                                        if width >= 2 * px[selected].max()
                                    ),
                                    default=0,
                                )
                            yield self._batch(db, name, spec, int(level), poses[selected], mip)
                        continue
                yield self._batch(db, name, spec, level, poses, mip)

    def stream(
        self,
        *,
        at,
        look,
        fov=60,
        aspect=16 / 9,
        near=0.01,
        far=1000,
        height=1080,
        occluders=(),
        lod=True,
        hlod_px=0,
    ):
        """Yield eye-relative XYZ/scale batches under a consistent read snapshot."""
        require(np.isfinite(hlod_px) and hlod_px >= 0, "Invalid HLOD threshold")
        cam = _Camera(at, look, fov, aspect, near, far, height, occluders)
        with self._db() as db:
            for batch in self._scan(db, cam, cam.at, None, lod, hlod_px):
                n = len(batch["transforms"])
                self.metrics["draws"] += 1
                self.metrics["instances"] += n
                self.metrics["triangles"] += n * len(batch["faces"])
                yield batch

    def view(self, **camera):
        for _ in self.stream(**camera):
            pass
        return {**self.metrics, "cache_bytes": self.resident}

    def compile(self):
        """Publish only changed region GLBs, then atomically replace their index."""
        from .platform_utils import file_lock
        from .transactions import _atomic_write_json

        folder = self.folder / "tiles"
        manifest = folder / "index.json"
        rebuilt = []
        tiles = {}
        with file_lock(folder / "compile.lock"), self._db() as db:
            for name, rev, count in db.execute(
                "SELECT name,revision,count FROM regions WHERE count>0 ORDER BY name"
            ):
                path = folder / f"{name}.{rev}.glb"
                bounds = np.array(
                    [json.loads(r[0]) for r in db.execute("SELECT bounds FROM pages WHERE region=?", (name,))]
                )
                low, high = bounds[:, 0].min(0), bounds[:, 1].max(0)
                origin = (high + low) * 0.5
                tiles[name] = {
                    "file": path.name,
                    "origin": origin.tolist(),
                    "instances": count,
                    "revision": rev,
                    "bounds": [low.tolist(), high.tolist()],
                }
                if not path.exists():
                    _write_batches(path, origin, self._scan(db, None, origin, name, False, 0))
                    rebuilt.append(name)
            _atomic_write_json(manifest, {"world": self.name, "regions": tiles})
        return {"manifest": str(manifest), "rebuilt": rebuilt, "regions": len(tiles)}

    def export_view(self, path, **camera):
        """Export the current camera selection as a single instanced GLB."""
        _write_batches(Path(path), _xyz(camera["at"]), self.stream(**camera))
        return {"file": str(path), **self.metrics}


def _gltf_xyz(xyz):
    result = xyz[:, [0, 2, 1]].astype("<f4")
    result[:, 2] *= -1
    return result


def _write_batches(path, origin, batches):
    import tempfile

    from .glb_tools import write_glb
    from .io_exchange import _append_accessor, _pad4

    ext = "EXT_mesh_gpu_instancing"
    doc = {
        "asset": {"version": "2.0"},
        "extras": {"originZup": origin.tolist()},
        "scenes": [{"nodes": []}],
        "scene": 0,
        "nodes": [],
        "meshes": [],
        "accessors": [],
        "bufferViews": [],
        "extensionsUsed": [ext],
        "extensionsRequired": [ext],
    }
    buf = bytearray()
    shared = {}

    def accessor(array, kind, bounds=False):
        return _append_accessor(
            doc, buf, array, acc_type=kind, comp_type=5125 if kind == "SCALAR" else 5126, with_bounds=bounds
        )

    for batch in batches:
        key = batch["name"], batch["level"], batch["mip"]
        if key not in shared:
            attrs = {"POSITION": accessor(_gltf_xyz(batch["verts"]), "VEC3", True)}
            prim = {"attributes": attrs, "indices": accessor(batch["faces"].ravel(), "SCALAR")}
            if batch["uvs"] is not None:
                attrs["TEXCOORD_0"] = accessor(batch["uvs"], "VEC2")
            if batch["texture"]:
                _pad4(buf)
                image = batch["texture"]
                view = len(doc["bufferViews"])
                doc["bufferViews"].append({"buffer": 0, "byteOffset": len(buf), "byteLength": len(image)})
                buf.extend(image)
                idx = len(doc.setdefault("images", []))
                doc["images"].append({"bufferView": view, "mimeType": "image/png"})
                doc.setdefault("textures", []).append({"source": idx})
                doc.setdefault("materials", []).append(
                    {"pbrMetallicRoughness": {"baseColorTexture": {"index": idx}, "metallicFactor": 0}}
                )
                prim["material"] = idx
            shared[key] = len(doc["meshes"])
            doc["meshes"].append({"name": f"{key[0]}:lod{key[1]}:mip{key[2]}", "primitives": [prim]})
        rows = batch["transforms"]
        attributes = {"TRANSLATION": accessor(_gltf_xyz(rows[:, :3]), "VEC3")}
        if not (rows[:, 3] == 1).all():
            attributes["SCALE"] = accessor(np.repeat(rows[:, 3:], 3, axis=1).astype("<f4"), "VEC3")
        doc["scenes"][0]["nodes"].append(len(doc["nodes"]))
        doc["nodes"].append({"mesh": shared[key], "extensions": {ext: {"attributes": attributes}}})
    require(doc["nodes"], "No visible geometry")
    doc["buffers"] = [{"byteLength": len(buf)}]
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / "tile.glb"
        write_glb(doc, buf, staged)
        staged.replace(path)
