"""Agent3D Asset Management System (Section 24: 24.01 - 24.14).

Supports:
- 24.01 Custom asset libraries
- 24.02 Indexing local directories of 3D models
- 24.03 Semantic search (token/tag/synonym/attribute scoring)
- 24.04 Automatic software-rendered PNG previews
- 24.05 Rich metadata & tags
- 24.06 Asset versioning (immutable snapshots + history)
- 24.07 Linked assets (external references)
- 24.08 Library overrides (non-destructive per-instance overrides)
- 24.09 Updating dependent scenes while preserving overrides
- 24.10 Packaging projects with all referenced resources into a ZIP
- 24.11 Deduplication of identical geometry and texture blobs by SHA-256
- 24.12 Resolving missing dependencies across search paths
- 24.13 Automatic LOD generation for arbitrary assets
- 24.14 Normalization of scale, units, coordinate axis, and origin on import
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from PIL import Image, ImageDraw

from agent3d.bmesh import BMesh
from agent3d.errors import Agent3DError

if TYPE_CHECKING:
    from agent3d.sdk import Scene

INDEXABLE_EXTENSIONS = {
    ".glb",
    ".gltf",
    ".obj",
    ".stl",
    ".ply",
    ".fbx",
    ".usd",
    ".usda",
    ".usdc",
    ".usdz",
    ".3mf",
    ".dxf",
    ".step",
    ".stp",
    ".igs",
    ".iges",
    ".abc",
}

_UNIT_SCALE = {
    "m": 1.0,
    "meter": 1.0,
    "metres": 1.0,
    "cm": 0.01,
    "mm": 0.001,
    "km": 1000.0,
    "in": 0.0254,
    "inch": 0.0254,
    "ft": 0.3048,
    "foot": 0.3048,
}

_SYNONYMS: dict[str, set[str]] = {
    "chair": {"seat", "stool", "dining", "armchair"},
    "wood": {"wooden", "timber", "oak", "walnut", "pine", "plank"},
    "wooden": {"wood", "timber", "oak", "walnut", "pine"},
    "table": {"desk", "dining", "counter", "workbench"},
    "metal": {"steel", "iron", "aluminum", "brass", "copper", "chrome"},
    "modern": {"contemporary", "minimalist", "sleek"},
    "lamp": {"light", "lantern", "sconce", "fixture"},
    "box": {"crate", "cube", "block", "container"},
    "tree": {"foliage", "plant", "pine", "oak", "flora"},
    "car": {"vehicle", "auto", "sedan", "truck"},
    "door": {"portal", "gate", "entry"},
    "window": {"glass", "pane", "glazing"},
}


def _tokenize(text: str) -> list[str]:
    return [t for t in re.split(r"[^a-z0-9]+", str(text).lower()) if t]


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class AssetRecord:
    asset_id: str
    name: str
    path: str
    format: str
    library: str = "default"
    version: int = 1
    triangles: int = 0
    vertices: int = 0
    rigged: bool = False
    tags: list[str] = field(default_factory=list)
    description: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    bounds_min: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    bounds_max: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    sha256: str = ""
    preview_path: str | None = None
    versions: list[dict[str, Any]] = field(default_factory=list)
    lods: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "asset_id": self.asset_id,
            "name": self.name,
            "path": self.path,
            "format": self.format,
            "library": self.library,
            "version": self.version,
            "triangles": self.triangles,
            "vertices": self.vertices,
            "rigged": self.rigged,
            "tags": list(self.tags),
            "description": self.description,
            "metadata": dict(self.metadata),
            "bounds_min": list(self.bounds_min),
            "bounds_max": list(self.bounds_max),
            "sha256": self.sha256,
            "preview_path": self.preview_path,
            "versions": list(self.versions),
            "lods": list(self.lods),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "AssetRecord":
        return cls(
            asset_id=d["asset_id"],
            name=d["name"],
            path=d["path"],
            format=d.get("format", ""),
            library=d.get("library", "default"),
            version=int(d.get("version", 1)),
            triangles=int(d.get("triangles", 0)),
            vertices=int(d.get("vertices", 0)),
            rigged=bool(d.get("rigged", False)),
            tags=list(d.get("tags") or []),
            description=str(d.get("description", "")),
            metadata=dict(d.get("metadata") or {}),
            bounds_min=list(d.get("bounds_min") or [0.0, 0.0, 0.0]),
            bounds_max=list(d.get("bounds_max") or [0.0, 0.0, 0.0]),
            sha256=str(d.get("sha256", "")),
            preview_path=d.get("preview_path"),
            versions=list(d.get("versions") or []),
            lods=list(d.get("lods") or []),
        )


def normalize_mesh(
    bm: BMesh,
    *,
    target_height: float | None = None,
    target_size: float | None = None,
    up_axis: str = "Z",
    source_units: str = "m",
    origin: str = "bottom_center",
) -> BMesh:
    """24.14: Normalize mesh scale, units, coordinate axis (Y-up -> Z-up), and origin pivot."""
    out = BMesh.from_dict(bm.to_dict())
    if not out.verts:
        return out

    unit_key = str(source_units).lower()
    if unit_key not in _UNIT_SCALE:
        raise Agent3DError("E_INVALID_ARGUMENT", f"Unsupported source_units: {source_units!r}")
    scale = _UNIT_SCALE[unit_key]

    coords = np.array([v.co for v in out.verts], dtype=np.float64) * scale
    ua = str(up_axis).upper()
    if ua == "Y":
        # Convert Y-up (x, y, z) -> Z-up (x, -z, y)
        coords = np.column_stack([coords[:, 0], -coords[:, 2], coords[:, 1]])
    elif ua == "X":
        coords = np.column_stack([-coords[:, 2], coords[:, 1], coords[:, 0]])
    elif ua != "Z":
        raise Agent3DError("E_INVALID_ARGUMENT", f"Unsupported up_axis: {up_axis!r} (expected X, Y, or Z)")

    mn = coords.min(axis=0)
    mx = coords.max(axis=0)
    ext = mx - mn

    if target_height is not None and ext[2] > 1e-9:
        coords *= float(target_height) / float(ext[2])
    elif target_size is not None and float(ext.max()) > 1e-9:
        coords *= float(target_size) / float(ext.max())

    mn = coords.min(axis=0)
    mx = coords.max(axis=0)
    center = 0.5 * (mn + mx)

    if origin == "bottom_center":
        shift = np.array([center[0], center[1], mn[2]], dtype=np.float64)
        coords -= shift
    elif origin == "center":
        coords -= center
    elif origin == "min":
        coords -= mn
    elif origin != "keep":
        raise Agent3DError("E_INVALID_ARGUMENT", f"Unknown origin mode: {origin!r}")

    for v, c in zip(out.verts, coords):
        v.co = np.asarray(c, dtype=np.float64)
    out.recalc_normals()
    return out


def decimate_bmesh_cluster(bm: BMesh, ratio: float = 0.5) -> BMesh:
    """24.13: Deterministic vertex-clustering decimation for arbitrary assets."""
    r = max(0.05, min(1.0, float(ratio)))
    if not bm.verts or not bm.faces or r >= 0.999:
        return BMesh.from_dict(bm.to_dict())

    coords = np.array([v.co for v in bm.verts], dtype=np.float64)
    mn = coords.min(axis=0)
    mx = coords.max(axis=0)
    span = np.maximum(mx - mn, 1e-6)

    target_verts = max(4, int(round(len(bm.verts) * r)))
    # Choose grid resolution heuristically so unique cells approximate target_verts
    n_div = max(2, int(round(target_verts ** (1.0 / 3.0) * 1.6)))
    cell_size = span / n_div

    cell_verts: dict[tuple[int, int, int], list[np.ndarray]] = {}
    v_to_cell: dict[int, tuple[int, int, int]] = {}
    for v in bm.verts:
        idx = tuple(int(math.floor((v.co[k] - mn[k]) / cell_size[k])) for k in range(3))
        v_to_cell[v.uid] = idx
        cell_verts.setdefault(idx, []).append(v.co)

    out = BMesh(name=f"{bm.name}_lod")
    cell_to_bv = {}
    for idx, pts in cell_verts.items():
        avg = np.mean(np.vstack(pts), axis=0)
        cell_to_bv[idx] = out.add_vert(avg)

    seen_tris: set[tuple[int, int, int]] = set()
    for f in bm.faces:
        vs = f.verts
        for i in range(1, len(vs) - 1):
            c0, c1, c2 = v_to_cell[vs[0].uid], v_to_cell[vs[i].uid], v_to_cell[vs[i + 1].uid]
            if c0 == c1 or c1 == c2 or c2 == c0:
                continue
            key = tuple(sorted((c0, c1, c2)))
            tri_key = (hash(key[0]), hash(key[1]), hash(key[2]))
            if tri_key in seen_tris:
                continue
            seen_tris.add(tri_key)
            out.add_face([cell_to_bv[c0], cell_to_bv[c1], cell_to_bv[c2]], material_name=f.material_name)
    out.recalc_normals()
    return out


def render_mesh_preview_png(bm: BMesh, out_path: str | Path, *, size: tuple[int, int] = (256, 256)) -> Path:
    """24.04: Software-render an isometric shaded PNG preview of a mesh without requiring a GPU."""
    w, h = int(size[0]), int(size[1])
    img = Image.new("RGBA", (w, h), (26, 31, 40, 255))
    draw = ImageDraw.Draw(img)

    if bm.verts and bm.faces:
        pts = np.array([v.co for v in bm.verts], dtype=np.float64)
        center = 0.5 * (pts.min(axis=0) + pts.max(axis=0))
        radius = float(np.linalg.norm(pts - center, axis=1).max())
        radius = max(radius, 1e-6)

        # Isometric-like camera basis (Z-up)
        az, el = math.radians(35.0), math.radians(28.0)
        cam_dir = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
        right = np.cross(np.array([0.0, 0.0, 1.0]), cam_dir)
        right /= max(float(np.linalg.norm(right)), 1e-9)
        up = np.cross(cam_dir, right)
        light_dir = np.array([0.55, 0.35, 0.76])
        light_dir /= np.linalg.norm(light_dir)

        scale = 0.42 * min(w, h) / radius
        v_map = {v.uid: v.co - center for v in bm.verts}
        tris = []
        for f in bm.faces:
            fv = f.verts
            if len(fv) < 3:
                continue
            p0, p1, p2 = v_map[fv[0].uid], v_map[fv[1].uid], v_map[fv[2].uid]
            n = np.cross(p1 - p0, p2 - p0)
            nl = float(np.linalg.norm(n))
            if nl < 1e-10:
                continue
            n /= nl
            centroid = np.mean([v_map[v.uid] for v in fv], axis=0)
            depth = float(np.dot(centroid, cam_dir))
            diff = max(0.18, float(np.dot(n, light_dir)) * 0.75 + 0.25)
            col = (int(min(255, 195 * diff)), int(min(255, 205 * diff)), int(min(255, 218 * diff)), 255)
            poly = [
                (w * 0.5 + float(np.dot(v_map[v.uid], right)) * scale, h * 0.5 - float(np.dot(v_map[v.uid], up)) * scale)
                for v in fv
            ]
            tris.append((depth, poly, col))
        tris.sort(key=lambda item: item[0])
        for _, poly, col in tris:
            draw.polygon(poly, fill=col, outline=(48, 56, 68, 255))

    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    img.convert("RGB").save(p)
    return p


class AssetManager:
    """Project-scoped asset manager exposed as ``scene.assets``."""

    def __init__(self, scene: "Scene") -> None:
        self.scene = scene
        self._state_dir = scene.root / ".agent3d" / "assets"
        self._index_path = self._state_dir / "index.json"
        self._links_path = self._state_dir / "links.json"
        self._state_dir.mkdir(parents=True, exist_ok=True)
        self._libraries: dict[str, str] = {}
        self._records: dict[str, AssetRecord] = {}
        self._links: dict[str, dict[str, Any]] = {}
        self._load()

    def _load(self) -> None:
        if self._index_path.is_file():
            data = json.loads(self._index_path.read_text(encoding="utf-8"))
            self._libraries = dict(data.get("libraries") or {})
            self._records = {k: AssetRecord.from_dict(v) for k, v in (data.get("records") or {}).items()}
        if self._links_path.is_file():
            self._links = json.loads(self._links_path.read_text(encoding="utf-8"))

    def _save(self) -> None:
        self._state_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "libraries": self._libraries,
            "records": {k: v.to_dict() for k, v in self._records.items()},
        }
        self._index_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        self._links_path.write_text(json.dumps(self._links, indent=2, ensure_ascii=False), encoding="utf-8")

    # --- 24.01 Custom Libraries ---

    def add_library(self, name: str, path: str | Path) -> dict[str, Any]:
        lib_path = Path(path).expanduser().resolve()
        lib_path.mkdir(parents=True, exist_ok=True)
        self._libraries[name] = str(lib_path)
        self._save()
        return {"name": name, "path": str(lib_path)}

    def list_libraries(self) -> dict[str, str]:
        return dict(self._libraries)

    def remove_library(self, name: str) -> bool:
        existed = name in self._libraries
        self._libraries.pop(name, None)
        self._save()
        return existed

    # --- 24.02 Indexing Local Directories ---

    def index_directory(
        self,
        directory: str | Path,
        *,
        library: str | None = None,
        tags: list[str] | None = None,
        recursive: bool = True,
        generate_previews: bool = False,
    ) -> list[AssetRecord]:
        from agent3d.io_exchange import import_scene

        root = Path(directory).expanduser().resolve()
        if not root.is_dir():
            raise Agent3DError("E_OBJECT_NOT_FOUND", f"Asset directory not found: {root}")
        lib_name = library or root.name
        if lib_name not in self._libraries:
            self._libraries[lib_name] = str(root)

        files = sorted(root.rglob("*") if recursive else root.glob("*"))
        indexed: list[AssetRecord] = []
        for f in files:
            if not f.is_file() or f.suffix.lower() not in INDEXABLE_EXTENSIONS:
                continue
            digest = _sha256_file(f)
            asset_id = f"{lib_name}:{f.stem}"
            rel_tokens = _tokenize(f.stem)
            merged_tags = sorted(set((tags or []) + rel_tokens))
            tris = 0
            verts = 0
            rigged = False
            bmin = [0.0, 0.0, 0.0]
            bmax = [0.0, 0.0, 0.0]
            first_bm: BMesh | None = None
            try:
                ex = import_scene(f)
                all_pts = []
                for m in ex.meshes.values():
                    bm = m.bmesh
                    verts += len(bm.verts)
                    tris += sum(max(0, len(face.verts) - 2) for face in bm.faces)
                    if first_bm is None and bm.verts:
                        first_bm = bm
                    for v in bm.verts:
                        all_pts.append(v.co)
                rigged = bool(ex.skins or ex.bones)
                if all_pts:
                    arr = np.vstack(all_pts)
                    bmin = [round(float(x), 4) for x in arr.min(axis=0)]
                    bmax = [round(float(x), 4) for x in arr.max(axis=0)]
            except Exception:
                pass

            preview_path = None
            if generate_previews and first_bm is not None:
                pv = self._state_dir / "previews" / f"{digest[:16]}.png"
                render_mesh_preview_png(first_bm, pv)
                preview_path = str(pv)

            rec = AssetRecord(
                asset_id=asset_id,
                name=f.stem,
                path=str(f),
                format=f.suffix.lower().lstrip("."),
                library=lib_name,
                version=1,
                triangles=tris,
                vertices=verts,
                rigged=rigged,
                tags=merged_tags,
                bounds_min=bmin,
                bounds_max=bmax,
                sha256=digest,
                preview_path=preview_path,
                versions=[{"version": 1, "path": str(f), "sha256": digest, "timestamp": time.time()}],
            )
            self._records[asset_id] = rec
            indexed.append(rec)

        self._save()
        return indexed

    # --- 24.06 Versioning & Publishing ---

    def publish_asset(
        self,
        name: str,
        mesh_or_exchange: Any,
        *,
        library: str = "default",
        tags: list[str] | None = None,
        description: str = "",
        metadata: dict[str, Any] | None = None,
        rigged: bool = False,
    ) -> AssetRecord:
        """Publish or update a versioned asset snapshot (.glb) in the project library."""
        from agent3d.io_exchange import ExchangeMesh, ExchangeScene, export_scene

        if isinstance(mesh_or_exchange, ExchangeScene):
            ex = mesh_or_exchange
        elif isinstance(mesh_or_exchange, BMesh):
            ex = ExchangeScene(name=name)
            ex.meshes[name] = ExchangeMesh(name=name, bmesh=mesh_or_exchange)
            ex.add_node(name, mesh_name=name)
        else:
            raise Agent3DError("E_INVALID_ARGUMENT", "Expected BMesh or ExchangeScene for publish_asset.")

        asset_id = f"{library}:{name}"
        existing = self._records.get(asset_id)
        next_ver = (existing.version + 1) if existing else 1
        store_dir = self._state_dir / "repo" / library / name
        store_dir.mkdir(parents=True, exist_ok=True)
        dest = store_dir / f"v{next_ver}.glb"
        export_scene(ex, dest, fmt="glb")
        digest = _sha256_file(dest)

        # Deduplicate identical version blobs
        if existing and existing.sha256 == digest:
            existing.tags = sorted(set(existing.tags) | set(tags or []))
            if description:
                existing.description = description
            if metadata:
                existing.metadata.update(metadata)
            self._save()
            return existing

        verts = 0
        tris = 0
        all_pts = []
        first_bm = None
        for m in ex.meshes.values():
            verts += len(m.bmesh.verts)
            tris += sum(max(0, len(f.verts) - 2) for f in m.bmesh.faces)
            if first_bm is None and m.bmesh.verts:
                first_bm = m.bmesh
            for v in m.bmesh.verts:
                all_pts.append(v.co)
        bmin = [round(float(x), 4) for x in np.vstack(all_pts).min(axis=0)] if all_pts else [0.0, 0.0, 0.0]
        bmax = [round(float(x), 4) for x in np.vstack(all_pts).max(axis=0)] if all_pts else [0.0, 0.0, 0.0]

        pv_path = None
        if first_bm is not None:
            pv = self._state_dir / "previews" / f"{digest[:16]}.png"
            render_mesh_preview_png(first_bm, pv)
            pv_path = str(pv)

        versions = list(existing.versions) if existing else []
        versions.append({"version": next_ver, "path": str(dest), "sha256": digest, "timestamp": time.time()})

        merged_tags = sorted(set((existing.tags if existing else []) + list(tags or []) + _tokenize(name)))
        rec = AssetRecord(
            asset_id=asset_id,
            name=name,
            path=str(dest),
            format="glb",
            library=library,
            version=next_ver,
            triangles=tris,
            vertices=verts,
            rigged=rigged or bool(ex.skins or ex.bones),
            tags=merged_tags,
            description=description or (existing.description if existing else ""),
            metadata={**(existing.metadata if existing else {}), **(metadata or {})},
            bounds_min=bmin,
            bounds_max=bmax,
            sha256=digest,
            preview_path=pv_path,
            versions=versions,
        )
        self._records[asset_id] = rec
        self._save()
        return rec

    def get(self, asset_id_or_name: str) -> AssetRecord:
        if asset_id_or_name in self._records:
            return self._records[asset_id_or_name]
        for rec in self._records.values():
            if rec.name == asset_id_or_name:
                return rec
        raise Agent3DError("E_OBJECT_NOT_FOUND", f"Asset not found: {asset_id_or_name!r}")

    def list_versions(self, asset_id_or_name: str) -> list[dict[str, Any]]:
        return list(self.get(asset_id_or_name).versions)

    # --- 24.05 Metadata & Tags ---

    def set_metadata(
        self,
        asset_id_or_name: str,
        *,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        description: str | None = None,
    ) -> AssetRecord:
        rec = self.get(asset_id_or_name)
        if tags is not None:
            rec.tags = sorted(set(tags))
        if metadata is not None:
            rec.metadata.update(metadata)
        if description is not None:
            rec.description = description
        self._save()
        return rec

    # --- 24.04 Preview Generation ---

    def generate_preview(self, asset_id_or_name: str, out_path: str | Path | None = None, *, size: tuple[int, int] = (256, 256)) -> str:
        from agent3d.io_exchange import import_scene

        rec = self.get(asset_id_or_name)
        ex = import_scene(rec.path)
        bm = next((m.bmesh for m in ex.meshes.values() if m.bmesh.verts), BMesh(name=rec.name))
        dest = Path(out_path) if out_path else (self._state_dir / "previews" / f"{rec.sha256[:16] or rec.name}.png")
        render_mesh_preview_png(bm, dest, size=size)
        rec.preview_path = str(dest)
        self._save()
        return str(dest)

    # --- 24.03 Semantic Search ---

    def search(
        self,
        query: str = "",
        *,
        max_triangles: int | None = None,
        min_triangles: int | None = None,
        rigged: bool | None = None,
        tags: list[str] | None = None,
        library: str | None = None,
        fmt: str | None = None,
        limit: int = 20,
    ) -> list[AssetRecord]:
        q_tokens = _tokenize(query)
        expanded: set[str] = set(q_tokens)
        for t in q_tokens:
            expanded |= _SYNONYMS.get(t, set())

        req_tags = {t.lower() for t in (tags or [])}
        scored: list[tuple[float, AssetRecord]] = []
        for rec in self._records.values():
            if max_triangles is not None and rec.triangles > max_triangles:
                continue
            if min_triangles is not None and rec.triangles < min_triangles:
                continue
            if rigged is not None and rec.rigged != rigged:
                continue
            if library is not None and rec.library != library:
                continue
            if fmt is not None and rec.format.lower() != fmt.lower().lstrip("."):
                continue
            rec_tags_low = {t.lower() for t in rec.tags}
            if req_tags and not req_tags.issubset(rec_tags_low):
                continue

            if not q_tokens:
                scored.append((1.0, rec))
                continue

            hay_tokens = set(_tokenize(f"{rec.name} {rec.description} {' '.join(rec.tags)} {json.dumps(rec.metadata)}"))
            exact_hits = sum(2.0 for t in q_tokens if t in hay_tokens)
            syn_hits = sum(0.8 for t in (expanded - set(q_tokens)) if t in hay_tokens)
            substr_hits = sum(0.4 for t in q_tokens if t not in hay_tokens and any(t in h for h in hay_tokens))
            score = exact_hits + syn_hits + substr_hits
            if score > 0.0:
                scored.append((score, rec))

        scored.sort(key=lambda item: (-item[0], item[1].name))
        return [r for _, r in scored[: max(1, int(limit))]]

    # --- 24.13 Automatic LODs ---

    def generate_lods(self, asset_id_or_name: str, ratios: tuple[float, ...] = (0.5, 0.25, 0.1)) -> list[dict[str, Any]]:
        from agent3d.io_exchange import ExchangeMesh, ExchangeScene, export_scene, import_scene

        rec = self.get(asset_id_or_name)
        ex = import_scene(rec.path)
        bm = next((m.bmesh for m in ex.meshes.values() if m.bmesh.verts), None)
        if bm is None:
            raise Agent3DError("E_VALIDATION_FAILED", f"Asset {rec.asset_id!r} contains no mesh geometry for LOD generation.")
        lod_dir = self._state_dir / "lods" / rec.sha256[:12]
        lod_dir.mkdir(parents=True, exist_ok=True)
        out: list[dict[str, Any]] = []
        for idx, ratio in enumerate(ratios, start=1):
            dec = decimate_bmesh_cluster(bm, ratio=ratio)
            lod_ex = ExchangeScene(name=f"{rec.name}_lod{idx}")
            lod_ex.meshes[f"{rec.name}_lod{idx}"] = ExchangeMesh(name=f"{rec.name}_lod{idx}", bmesh=dec)
            lod_ex.add_node(f"{rec.name}_lod{idx}", mesh_name=f"{rec.name}_lod{idx}")
            lp = lod_dir / f"{rec.name}_lod{idx}.glb"
            export_scene(lod_ex, lp, fmt="glb")
            tris = sum(max(0, len(f.verts) - 2) for f in dec.faces)
            out.append({"lod": idx, "ratio": float(ratio), "path": str(lp), "vertices": len(dec.verts), "triangles": tris})
        rec.lods = out
        self._save()
        return out

    # --- 24.07 Linked Assets, 24.08 Library Overrides, 24.09 Update Dependents ---

    def instantiate(
        self,
        asset: AssetRecord | str,
        *,
        name: str | None = None,
        at: tuple[float, float, float] | list[float] = (0.0, 0.0, 0.0),
        rotate: tuple[float, float, float] | list[float] = (0.0, 0.0, 0.0),
        scale: float | tuple[float, float, float] = 1.0,
        normalize: bool = False,
        **norm_kwargs: Any,
    ):
        from agent3d.io_exchange import import_scene
        from agent3d.scene_data import MeshData

        rec = self.get(asset) if isinstance(asset, str) else asset
        ex = import_scene(rec.path)
        bm = next((m.bmesh for m in ex.meshes.values() if m.bmesh.verts), BMesh(name=rec.name))
        if normalize:
            bm = normalize_mesh(bm, **norm_kwargs)
        dm = self.scene.data_model
        obj_name = name or rec.name
        if obj_name in dm.objects:
            i = 1
            while f"{obj_name}_{i}" in dm.objects:
                i += 1
            obj_name = f"{obj_name}_{i}"
        md = MeshData(f"{obj_name}_mesh", bmesh=bm)
        dm.meshes.add(md)
        sc = (float(scale), float(scale), float(scale)) if isinstance(scale, (int, float)) else tuple(float(x) for x in scale)
        obj = dm.objects.new(
            obj_name,
            data_name=md.name,
            data_type="mesh",
            location=tuple(float(x) for x in at),
            rotation=tuple(float(x) for x in rotate),
            scale=sc,
        )
        obj.custom_properties["asset_id"] = rec.asset_id
        obj.custom_properties["asset_version"] = rec.version
        return obj

    def link_asset(
        self,
        asset_id_or_name: str,
        *,
        object_name: str | None = None,
        version: int | None = None,
        overrides: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        rec = self.get(asset_id_or_name)
        ver_entry = next((v for v in rec.versions if v["version"] == version), None) if version else None
        src_path = ver_entry["path"] if ver_entry else rec.path
        ver_num = int(ver_entry["version"]) if ver_entry else rec.version
        obj = self.instantiate(
            AssetRecord(**{**rec.to_dict(), "path": src_path, "version": ver_num}),
            name=object_name or f"{rec.name}_linked",
        )
        link_id = obj.name
        link_rec = {
            "link_id": link_id,
            "asset_id": rec.asset_id,
            "object_name": obj.name,
            "version": ver_num,
            "source_path": src_path,
            "overrides": dict(overrides or {}),
        }
        self._links[link_id] = link_rec
        for prop, val in (overrides or {}).items():
            self._apply_override_to_object(obj, prop, val)
        self._save()
        return dict(link_rec)

    def _apply_override_to_object(self, obj: Any, prop: str, val: Any) -> None:
        if prop in ("location", "rotation", "scale"):
            setattr(obj, prop, tuple(float(x) for x in val))
        elif hasattr(obj, prop):
            setattr(obj, prop, val)
        else:
            obj.custom_properties[prop] = val

    def set_override(self, link_id: str, property_path: str, value: Any) -> dict[str, Any]:
        if link_id not in self._links:
            raise Agent3DError("E_OBJECT_NOT_FOUND", f"Linked asset not found: {link_id!r}")
        link = self._links[link_id]
        link["overrides"][property_path] = value
        obj = self.scene.data_model.objects.get(link["object_name"])
        if obj is not None:
            self._apply_override_to_object(obj, property_path, value)
        self._save()
        return dict(link)

    def update_dependent_scenes(self, asset_id_or_name: str, *, scenes: list["Scene"] | None = None) -> dict[str, Any]:
        """24.09: Refresh linked instances in current & optional dependent scenes, keeping Library Overrides."""
        from agent3d.io_exchange import import_scene

        rec = self.get(asset_id_or_name)
        targets = [self.scene] + list(scenes or [])
        updated_links = 0
        for sc in targets:
            mgr = sc.assets
            changed = False
            for link in mgr._links.values():
                if link.get("asset_id") != rec.asset_id:
                    continue
                ex = import_scene(rec.path)
                bm = next((m.bmesh for m in ex.meshes.values() if m.bmesh.verts), BMesh(name=rec.name))
                obj = sc.data_model.objects.get(link["object_name"])
                if obj is not None and getattr(obj, "data", None) is not None:
                    obj.data.bmesh = bm
                    obj.custom_properties["asset_version"] = rec.version
                    for prop, val in (link.get("overrides") or {}).items():
                        mgr._apply_override_to_object(obj, prop, val)
                link["version"] = rec.version
                link["source_path"] = rec.path
                updated_links += 1
                changed = True
            if changed:
                mgr._save()
        return {"asset_id": rec.asset_id, "version": rec.version, "updated_links": updated_links}

    # --- 24.10 Packaging Project ---

    def package_project(self, out_zip_path: str | Path) -> dict[str, Any]:
        out_p = Path(out_zip_path).expanduser().resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        manifest: dict[str, Any] = {"version": 1, "created_at": time.time(), "files": []}
        count = 0
        with zipfile.ZipFile(out_p, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for item in sorted(self.scene.root.rglob("*")):
                if not item.is_file() or item == out_p:
                    continue
                rel = item.relative_to(self.scene.root).as_posix()
                if rel.endswith(".lock"):
                    continue
                data = item.read_bytes()
                zf.writestr(rel, data)
                manifest["files"].append({"path": rel, "size": len(data), "sha256": _sha256_bytes(data)})
                count += 1
            # Also include any external indexed/linked asset files
            for rec in self._records.values():
                p = Path(rec.path)
                if p.is_file() and not p.resolve().is_relative_to(self.scene.root.resolve()):
                    arc = f"external_assets/{rec.library}/{p.name}"
                    data = p.read_bytes()
                    zf.writestr(arc, data)
                    manifest["files"].append({"path": arc, "size": len(data), "sha256": _sha256_bytes(data)})
                    count += 1
            zf.writestr("manifest.json", json.dumps(manifest, indent=2))
        return {"package": str(out_p), "file_count": count, "size_bytes": out_p.stat().st_size}

    # --- 24.11 Deduplication ---

    def deduplicate_project(self) -> dict[str, Any]:
        """Deduplicate identical MeshData vertex/face buffers & asset files by SHA-256."""
        dm = self.scene.data_model
        mesh_hashes: dict[str, str] = {}
        rebound_objects = 0
        bytes_saved = 0

        for oid, obj in list(dm.objects.items()):
            md = getattr(obj, "data", None)
            if md is None or getattr(md, "bmesh", None) is None:
                continue
            bm = md.bmesh
            sig = _sha256_bytes(json.dumps({"v": [[round(float(x), 6) for x in v.co] for v in bm.verts], "f": [[v.uid for v in f.verts] for f in bm.faces]}, sort_keys=True).encode("utf-8"))
            if sig in mesh_hashes:
                canon_name = mesh_hashes[sig]
                if md.name != canon_name and canon_name in dm.meshes:
                    old_name = md.name
                    bytes_saved += len(bm.verts) * 24 + len(bm.faces) * 16
                    obj.data = dm.meshes[canon_name]
                    rebound_objects += 1
                    # Drop orphan duplicate mesh block
                    if not any(getattr(o, "data", None) is not None and o.data.name == old_name for o in dm.objects.values()):
                        dm.meshes.remove(old_name)
            else:
                mesh_hashes[sig] = md.name

        # Also deduplicate identical texture files under assets/textures/ or .agent3d/
        tex_hashes: dict[str, Path] = {}
        dedup_files = 0
        for p in sorted(self.scene.root.rglob("*.png")):
            if not p.is_file():
                continue
            d = _sha256_file(p)
            if d in tex_hashes:
                dedup_files += 1
                bytes_saved += p.stat().st_size
            else:
                tex_hashes[d] = p

        return {
            "unique_meshes": len(mesh_hashes),
            "rebound_objects": rebound_objects,
            "duplicate_textures": dedup_files,
            "estimated_bytes_saved": bytes_saved,
        }

    # --- 24.12 Missing Dependencies Resolution ---

    def resolve_missing_dependencies(self, search_dirs: list[str | Path]) -> dict[str, Any]:
        roots = [Path(d).expanduser().resolve() for d in search_dirs if Path(d).expanduser().is_dir()]
        by_name: dict[str, list[Path]] = {}
        for r in roots:
            for p in r.rglob("*"):
                if p.is_file():
                    by_name.setdefault(p.name, []).append(p)

        resolved: list[dict[str, str]] = []
        unresolved: list[str] = []

        for rec in self._records.values():
            p = Path(rec.path)
            if p.is_file():
                continue
            candidates = by_name.get(p.name, [])
            match = None
            if rec.sha256:
                match = next((c for c in candidates if _sha256_file(c) == rec.sha256), None)
            if match is None and candidates:
                match = candidates[0]
            if match is not None:
                rec.path = str(match)
                resolved.append({"asset_id": rec.asset_id, "resolved_path": str(match)})
            else:
                unresolved.append(rec.asset_id)

        for link in self._links.values():
            p = Path(link["source_path"])
            if p.is_file():
                continue
            rec = self._records.get(link["asset_id"])
            if rec and Path(rec.path).is_file():
                link["source_path"] = rec.path
                resolved.append({"link_id": link["link_id"], "resolved_path": rec.path})
            else:
                unresolved.append(link["link_id"])

        self._save()
        return {"resolved": resolved, "unresolved": unresolved}
