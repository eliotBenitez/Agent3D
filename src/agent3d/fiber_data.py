"""Project-local simulation snapshots and deterministic surface sampling."""

import json
import tempfile
from pathlib import Path

import numpy as np

from .desk import require
from .glb_tools import extract_mesh_zup, read_glb
from .transactions import _read_history, _validate_safe_name


def snapshot(root, kind, name):
    key = _validate_safe_name(name, kind)
    return Path(root) / ".agent3d" / kind / f"{key}.npz"


class Effect:
    def __init__(self, root, name, seed):
        self.root, self.name = Path(root), name
        self.path = snapshot(root, self.kind, name)
        self.rng = np.random.default_rng(seed)

    def save(self):
        return self._save_to(self.path)

    def _save_to(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {k: getattr(self, k) for k in self.fields}
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            out = Path(tmp) / "state.npz"
            np.savez(out, rng=json.dumps(self.rng.bit_generator.state), **arrays)
            out.replace(path)
        return self.summary()

    def load(self):
        return self._load_from(self.path)

    def _load_from(self, path):
        with np.load(path, allow_pickle=False) as state:
            arrays = {k: state[k] for k in self.fields}
            self.rng.bit_generator.state = json.loads(str(state["rng"]))
        for key, value in arrays.items():
            setattr(self, key, value.item() if value.ndim == 0 else value)
        return self


def xyz(value):
    arr = np.asarray(value, dtype=np.float32)
    require(arr.shape == (3,) and np.isfinite(arr).all(), "Expected a finite XYZ vector")
    return arr


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def mesh_data(root, source):
    if hasattr(source, "evaluated"):
        mesh = source.evaluated().mesh
        require(mesh is not None, "Expected an evaluated mesh")
        tri = mesh.to_triangles()
        source = {"verts": tri["verts"], "faces": tri["triangles"], "uvs": tri["uvs"]}
    if isinstance(source, str):
        history = _read_history(root)
        require(history, "Apply a scene before sampling it")
        model, buf = read_glb(Path(root) / history[-1]["file"], mapped=True)
        ids = [
            i
            for i, n in enumerate(model["nodes"])
            if "mesh" in n and n.get("name") in (source, f"p_{source}")
        ]
        require(len(ids) == 1, f"Expected one mesh named {source}")
        source = extract_mesh_zup(model, buf, ids[0])
    require(
        isinstance(source, dict) and "verts" in source and "faces" in source,
        "Expected a mesh name or {verts, faces, uvs?}",
    )
    vertices = np.asarray(source["verts"], dtype=np.float32)
    faces = np.asarray(source["faces"])
    require(vertices.ndim == 2 and vertices.shape[1] == 3 and np.isfinite(vertices).all(), "Invalid vertices")
    require(
        faces.ndim == 2
        and faces.shape[1] == 3
        and faces.dtype.kind in "iu"
        and faces.size
        and faces.min() >= 0
        and faces.max() < len(vertices),
        "Invalid triangle indices",
    )
    return vertices, faces, source.get("uvs", [])


def sample_surface(root, source, count, rng, density=None, lengths=None):
    """Sample triangle area, optionally modulated by a UV or per-vertex map."""
    verts, faces, uv = mesh_data(root, source)
    tri = verts[faces]
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = np.linalg.norm(normals, axis=1).astype(float)
    require(area.sum() > 0, "Degenerate emitter")
    uv = np.asarray(uv, dtype=np.float32)
    if uv.size == 0:
        axes = np.argsort(-np.ptp(verts, axis=0), kind="stable")[:2]
        xy = verts[:, axes]
        uv = (xy - xy.min(axis=0)) / np.maximum(np.ptp(xy, axis=0), 1e-9)
    require(uv.shape == (len(verts), 2) and np.isfinite(uv).all(), "Invalid UVs")

    def mapping(values):
        if values is None:
            return None
        a = np.asarray(values, dtype=np.float32)
        require(
            a.size and np.isfinite(a).all() and (a >= 0).all() and (a.shape == (len(verts),) or a.ndim == 2),
            "Invalid surface map",
        )
        return a

    density, lengths = mapping(density), mapping(lengths)
    if density is not None:
        require(density.max() > 0, "Density is zero everywhere")
    normals = unit(normals)
    area /= area.sum()
    result = np.empty((count, 7), np.float32)

    def lookup(a, ids, weights):
        if a is None:
            return np.ones(len(ids), np.float32)
        if a.ndim == 1:
            return (a[faces[ids]] * weights).sum(axis=1)
        coords = (uv[faces[ids]] * weights[:, :, None]).sum(axis=1).clip(0, 1)
        y, x = a.shape
        return a[
            np.minimum((coords[:, 1] * y).astype(int), y - 1),
            np.minimum((coords[:, 0] * x).astype(int), x - 1),
        ]

    cursor = 0
    for _ in range(256):
        if cursor == count:
            break
        size = min(count - cursor, 262144)
        ids = rng.choice(len(area), size, p=area)
        u, v = rng.random((2, size), dtype=np.float32)
        u = np.sqrt(u)
        weights = np.stack((1 - u, u * (1 - v), u * v), axis=1)

        scale = lookup(lengths, ids, weights)
        keep = scale > 0
        if density is not None:
            keep &= rng.random(size) < lookup(density, ids, weights) / density.max()
        n = int(keep.sum())
        target = result[cursor : cursor + n]
        target[:, :3] = (tri[ids[keep]] * weights[keep, :, None]).sum(axis=1)
        target[:, 3:6] = normals[ids[keep]]
        target[:, 6] = scale[keep]
        cursor += n
    require(cursor == count, "Density or length mask has insufficient support")
    return result[:, :3], result[:, 3:6], result[:, 6]
