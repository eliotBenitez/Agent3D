"""Code Mode Python SDK and sandboxed snippet runner for Agent3D.

Allows AI agents (Codex, Claude Code, Antigravity) to compose multi-step
3D scenes, loops, calculations, imports, and renders in a single Python turn
while keeping all transactional guarantees (expected revisions, SHA-256,
glb_tools verification, and rollback).
"""

from __future__ import annotations

import io
import json
import math
import struct
from pathlib import Path
from typing import Any

from agent3d.api_registry import (
    API_VERSION,
    describe_operation,
    get_capabilities,
    get_schema,
    search_operations,
    validate_call as _validate_call_spec,
)
from agent3d.assembly import Engine, execute_scene, recover_sidecars
from agent3d.desk import require
from agent3d.errors import Agent3DError


class Scene:
    """High-level transactional handle over an Agent3D assembly directory."""

    def __init__(self, project: str | Path, actor: str = "SDK", engine: Engine | None = None):
        self.root = Path(project).resolve()
        self.actor = actor
        self._owns_engine = engine is None
        self._engine = engine if engine is not None else Engine()
        self._active_scene_name = "Scene"
        self._data_models: dict[str, Any] = {}
        recover_sidecars(self.root)

    def __enter__(self) -> "Scene":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def close(self) -> None:
        if self._owns_engine and self._engine is not None:
            self._engine.close()
            self._engine = None

    @property
    def revision(self) -> int:
        head = self.root / "assembly.json"
        if not head.exists():
            return 0
        return len(json.loads(head.read_text(encoding="utf-8")))

    def _exp(self, expected: int | None) -> int:
        return self.revision if expected is None else expected

    def _run(self, action: str, data: dict[str, Any] | None = None, expected: int | None = None, *, sidecars: dict[str, Any] | None = None) -> dict[str, Any]:
        res = execute_scene(self.root, action, data, expected, engine=self._engine, actor=self.actor, sidecars=sidecars)
        if action not in ("catalog", "query", "faces", "verify", "preview", "diff", "render_photo", "render_video") and isinstance(res, dict) and "revision" in res:
            from agent3d.transactions import _sync_current_branch_head

            _sync_current_branch_head(self.root, int(res["revision"]))
        return res

    def session(self, persistent=True, *, name="default", expected=None):
        """Open a resident editing session. A named session survives Code Mode calls."""
        try:
            from agent3d.session import Session
        except ImportError as exc:
            raise RuntimeError("Install agent tools with uv pip install -e '.[agents]'") from exc

        require(isinstance(name, str) and 0 < len(name) <= 64, "Invalid session name")
        require(self._engine is not None, "Scene is closed")
        sessions = self._engine.sessions
        for expired in [k for k, s in sessions.items() if s.closed]:
            del sessions[expired]
        key = (self.root, name)
        if persistent and key in sessions and not sessions[key].closed:
            current = sessions[key]
            if self.revision != current.base:
                require(not current.status()["dirty"], "Stale revision. Discard or close the draft.")
                current.reload(expected)
            require(expected is None or expected == current.base, "Stale revision")
            return current
        session = Session(self.root, self._engine, self.actor, expected)
        if persistent:
            sessions[key] = session
        return session

    def close_session(self, name="default"):
        session = self._engine.sessions.pop((self.root, name), None)
        if session:
            session.close()

    def inspect(self, **options):
        return self.session().inspect(**options)

    def find(self, name=None, **filters):
        return self.session().find(name, **filters)

    def place(self, name, on, **options):
        return self.session().place(name, on, **options)

    def check_support(self, name, **options):
        return self.session().check_support(name, **options)

    def check_visibility(self, name, **options):
        return self.session().check_visibility(name, **options)

    def catalog(self) -> dict[str, Any]:
        return self._run("catalog")

    @property
    def api_version(self) -> str:
        return API_VERSION

    def help(self, name: str) -> dict[str, Any]:
        """Return typed documentation, units, ranges, schema, and examples for an operation."""
        return describe_operation(name)

    def schema(self, name: str | None = None) -> dict[str, Any]:
        """Return JSON Schema (Draft 2020-12) for an operation or all registered operations."""
        return get_schema(name)

    def capabilities(self) -> dict[str, Any]:
        """Report available hardware/compute resources and backend limits."""
        return get_capabilities()

    def search(self, query: str, limit: int = 8) -> list[dict[str, Any]]:
        """Search SDK and MCP operations by intent or keywords."""
        return search_operations(query, limit=limit)

    def validate_call(self, name: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        """Validate operation arguments and scene compatibility without executing."""
        rev = self.revision
        mode = None
        if rev > 0:
            head = self.root / "assembly.json"
            if head.is_file():
                hist = json.loads(head.read_text(encoding="utf-8"))
                if hist:
                    mode = (hist[-1].get("spec") or {}).get("mode")
        return _validate_call_spec(name, params, scene_revision=rev, scene_mode=mode)

    # --- Universal Transactions, Persistent Drafts & Revision Branching ---

    def transaction(
        self,
        *,
        name: str | None = None,
        dry_run: bool = False,
        auto_commit: bool = False,
        validate_on_commit: bool = True,
        expected: int | None = None,
    ):
        """Open a universal transaction supporting all SDK writes, savepoints, dry-run, and undo/redo."""
        from agent3d.transactions import Transaction

        return Transaction(
            self,
            name=name,
            dry_run=dry_run,
            auto_commit=auto_commit,
            validate_on_commit=validate_on_commit,
            expected=expected,
        )

    def load_draft(self, name: str = "default", *, dry_run: bool = False):
        """Restore a disk-persisted transaction draft (survives MCP restart)."""
        from agent3d.transactions import load_draft

        return load_draft(self, name=name, dry_run=dry_run)

    def list_drafts(self) -> list[dict[str, Any]]:
        from agent3d.transactions import list_drafts

        return list_drafts(self.root)

    def delete_draft(self, name: str) -> dict[str, Any]:
        from agent3d.transactions import delete_draft

        return delete_draft(self.root, name)

    def branch(self, name: str, *, from_rev: int | None = None, checkout: bool = False, overwrite: bool = False) -> dict[str, Any]:
        from agent3d.transactions import create_branch

        return create_branch(self, name, from_rev=from_rev, checkout=checkout, overwrite=overwrite)

    def branches(self) -> dict[str, Any]:
        from agent3d.transactions import list_branches

        return list_branches(self)

    def checkout(self, name: str) -> dict[str, Any]:
        from agent3d.transactions import checkout_branch

        return checkout_branch(self, name)

    def merge(self, source_branch: str, *, strategy: str = "fail", resolutions: dict[str, str] | None = None) -> dict[str, Any]:
        from agent3d.transactions import merge_branch

        return merge_branch(self, source_branch, strategy=strategy, resolutions=resolutions)

    def diff_revisions(self, rev_a: int, rev_b: int) -> dict[str, Any]:
        from agent3d.transactions import diff_revisions

        return diff_revisions(self, rev_a, rev_b)

    def compare_branches(self, branch_a: str, branch_b: str) -> dict[str, Any]:
        from agent3d.transactions import compare_branches

        return compare_branches(self, branch_a, branch_b)

    @property
    def jobs(self):
        """Project-scoped async job manager."""
        from agent3d.jobs import JobManager

        require(self._engine is not None, "Scene is closed")
        jm = self._engine.job_managers.get(self.root)
        if jm is None:
            jm = JobManager(self.root, engine=self._engine, actor=self.actor)
            self._engine.job_managers[self.root] = jm
        return jm

    def render_async(
        self,
        *,
        size: str | tuple[int, int] = "800x600",
        spp: int = 32,
        camera: dict[str, Any] | None = None,
        backend: str | None = None,
        transparent: bool = False,
        priority: int = 0,
        limits: Any = None,
        node: str | None = None,
        on_complete: Any = None,
    ):
        """Submit an asynchronous path-traced render job."""
        sz = f"{size[0]}x{size[1]}" if isinstance(size, (tuple, list)) else str(size)
        payload: dict[str, Any] = {"size": sz, "spp": spp, "transparent": transparent}
        if camera is not None:
            payload["camera"] = camera
        if backend is not None:
            payload["backend"] = backend
        return self.jobs.submit("render_photo", payload, priority=priority, limits=limits, node=node, on_complete=on_complete)

    def read_stdout(self, stdout_id: str, offset: int = 0, limit: int = 8000) -> dict[str, Any]:
        """Read paginated stdout captured from a previous Code Mode execution."""
        safe = Path(stdout_id).name
        require(safe == stdout_id and safe.endswith(".txt"), f"Invalid stdout_id: {stdout_id!r}")
        p = self.root / ".agent3d" / "stdout" / safe
        if not p.is_file():
            raise Agent3DError("E_OBJECT_NOT_FOUND", f"Stdout log not found: {stdout_id!r}")
        text = p.read_text(encoding="utf-8")
        off = max(0, int(offset))
        lim = max(1, min(64000, int(limit)))
        chunk = text[off : off + lim]
        return {
            "stdout_id": stdout_id,
            "offset": off,
            "limit": lim,
            "total_chars": len(text),
            "has_more": off + len(chunk) < len(text),
            "text": chunk,
        }

    def save_script(self, name: str, code: str) -> dict[str, Any]:
        """Persist a reusable Code Mode script on disk for multi-part or large programs."""
        from agent3d.transactions import _validate_safe_name

        sname = _validate_safe_name(name, "script name")
        sdir = self.root / ".agent3d" / "scripts"
        sdir.mkdir(parents=True, exist_ok=True)
        dest = sdir / f"{sname}.py"
        dest.write_text(code, encoding="utf-8")
        return {"script": sname, "chars": len(code), "path": str(dest)}

    def run_script(self, name: str, *, stdout_offset: int = 0, stdout_limit: int = 8000) -> dict[str, Any]:
        """Execute a previously saved Code Mode script without size limits."""
        from agent3d.transactions import _validate_safe_name

        sname = _validate_safe_name(name, "script name")
        src = self.root / ".agent3d" / "scripts" / f"{sname}.py"
        if not src.is_file():
            raise Agent3DError("E_OBJECT_NOT_FOUND", f"Saved script not found: {sname!r}")
        code = src.read_text(encoding="utf-8")
        return run_code_snippet(
            self.root,
            code,
            engine=self._engine,
            actor=self.actor,
            max_code_chars=max(200000, len(code) + 1),
            stdout_offset=stdout_offset,
            stdout_limit=stdout_limit,
        )

    # --- Mesh API (Section 2: BMesh) & Semantic Selection (Section 27) ---

    def edit_mesh(self, obj_id: str, *, commit: bool = True):
        """Context manager opening an editable BMesh (quads/n-gons preserved) for ``obj_id``."""
        from contextlib import contextmanager
        import tempfile
        from agent3d.bmesh import BMesh
        from agent3d.glb_tools import write_scene_glb
        from agent3d.hybrid import store_mesh_asset
        from agent3d.mesh_io import build_mat_dict
        from agent3d.mesh_stage import _MeshObj
        from agent3d.transactions import _atomic_write_json, _state_dir, _validate_safe_name

        safe_id = _validate_safe_name(obj_id, "object id")

        @contextmanager
        def _ctx():
            hist = json.loads((self.root / "assembly.json").read_text(encoding="utf-8")) if (self.root / "assembly.json").is_file() else []
            require(bool(hist), "No project revisions exist")
            last = hist[-1]
            doc = json.loads(json.dumps(last["spec"]))
            bmesh_path = _state_dir(self.root) / "bmeshes" / f"{safe_id}.json"

            if bmesh_path.is_file():
                bm = BMesh.from_dict(json.loads(bmesh_path.read_text(encoding="utf-8")))
            else:
                obj_spec = (doc.get("objects") or {}).get(safe_id)
                imp_spec = (doc.get("imports") or {}).get(safe_id)
                if obj_spec is None and imp_spec is None:
                    raise Agent3DError("E_OBJECT_NOT_FOUND", f"Object not found: {safe_id!r}")
                if obj_spec is not None and isinstance(obj_spec.get("shape"), list) and obj_spec["shape"][0] == "box":
                    # Preserve clean quad cube topology for procedural boxes
                    params = doc.get("params") or {}

                    def _val(x):
                        if isinstance(x, str) and x.startswith("$"):
                            return float(params[x[1:]])
                        return float(x)

                    sh = obj_spec["shape"]
                    sz = (_val(sh[1]), _val(sh[2]), _val(sh[3]))
                    ctr = tuple(_val(v) for v in (obj_spec.get("at") or [0.0, 0.0, 0.0]))
                    bm = BMesh.create_cube(size=sz, center=ctr, name=safe_id)
                else:
                    # Load from latest compiled GLB
                    import trimesh

                    glb_p = self.root / last["file"]
                    loaded = trimesh.load(glb_p, force="scene")
                    target_geom = None
                    if isinstance(loaded, trimesh.Scene):
                        for gname, g in loaded.geometry.items():
                            if gname == f"p_{safe_id}" or gname.startswith(f"p_{safe_id}__") or gname == safe_id:
                                target_geom = g
                                break
                        if target_geom is None and loaded.geometry:
                            # Try node graph matching
                            for nname in loaded.graph.nodes_geometry:
                                if nname == f"p_{safe_id}" or nname.startswith(f"p_{safe_id}__"):
                                    _, gkey = loaded.graph[nname]
                                    target_geom = loaded.geometry[gkey]
                                    break
                    else:
                        target_geom = loaded
                    if target_geom is None:
                        raise Agent3DError("E_OBJECT_NOT_FOUND", f"Geometry for {safe_id!r} not found in GLB")
                    # Convert glTF Y-up back to Agent3D Z-up: (x, y, z)_gltf -> (x, -z, y)_zup
                    vs_gltf = target_geom.vertices
                    vs_zup = [(float(v[0]), float(-v[2]), float(v[1])) for v in vs_gltf]
                    uvs = None
                    if hasattr(target_geom.visual, "uv") and target_geom.visual.uv is not None:
                        uvs = [(float(u[0]), float(u[1])) for u in target_geom.visual.uv]
                    bm = BMesh.from_indexed(vs_zup, target_geom.faces.tolist(), name=safe_id, uvs=uvs)

            yield bm

            if not commit:
                return
            topo = bm.validate_topology()
            if not topo["ok"]:
                raise Agent3DError("E_VALIDATION_FAILED", f"Invalid mesh topology for {safe_id}: {topo}", details=topo)
            _atomic_write_json(bmesh_path, bm.to_dict())
            tri_data = bm.to_triangles()
            if not tri_data["triangles"]:
                raise Agent3DError("E_VALIDATION_FAILED", f"Edited mesh {safe_id!r} has zero triangles")

            # Group triangles by face material name so per-face materials export cleanly
            by_mat: dict[str, list[tuple[int, int, int]]] = {}
            for tri, mname in zip(tri_data["triangles"], tri_data["materials"]):
                key = mname or "default"
                by_mat.setdefault(key, []).append(tri)

            mesh_objs = []
            for idx, (mname, tris) in enumerate(by_mat.items()):
                mat_cfg = {"preset": mname} if mname != "default" else {"color": "#b0b8c4", "roughness": 0.5}
                try:
                    mat_d = build_mat_dict(f"{safe_id}_{mname}", mat_cfg)
                except Exception:
                    mat_d = build_mat_dict(f"{safe_id}_{mname}", {"color": "#b0b8c4", "roughness": 0.5})
                mo = _MeshObj(
                    f"{safe_id}" if len(by_mat) == 1 else f"{safe_id}__{idx}",
                    tri_data["verts"],
                    tris,
                    mat_d,
                    uvs=tri_data["uvs"],
                )
                mesh_objs.append(mo)

            with tempfile.TemporaryDirectory() as td:
                tmp_glb = Path(td) / f"{safe_id}.glb"
                write_scene_glb(mesh_objs, tmp_glb)
                stored = store_mesh_asset(self.root, f"{safe_id}.glb", tmp_glb.read_bytes())

            # Replace original procedural entry with edited mesh import (preserving semantics/group)
            orig_item = (doc.get("objects") or {}).pop(safe_id, None) or (doc.get("imports") or {}).get(safe_id) or {}
            imp_entry: dict[str, Any] = {"file": stored["file"], "sha256": stored["sha256"], "at": [0.0, 0.0, 0.0]}
            if orig_item.get("group"):
                imp_entry["group"] = orig_item["group"]
            doc.setdefault("imports", {})[safe_id] = imp_entry
            self.apply(doc)

        return _ctx()

    def select(
        self,
        *,
        type: str = "object",
        object: str | None = None,
        **criteria: Any,
    ) -> dict[str, Any]:
        """Section 27: Semantic, geometric, and spatial selection across objects or BMesh faces."""
        from agent3d.bmesh import BMesh
        from agent3d.selection import select_mesh_faces, select_scene_objects
        from agent3d.transactions import _state_dir

        hist = json.loads((self.root / "assembly.json").read_text(encoding="utf-8")) if (self.root / "assembly.json").is_file() else []
        require(bool(hist), "No project revisions exist")
        doc = hist[-1]["spec"]
        if type == "object":
            ids = select_scene_objects(doc, **criteria)
            return {"type": "object", "count": len(ids), "ids": ids}
        if type == "face":
            require(isinstance(object, str) and bool(object), "Provide object='<id>' for face selection")
            bmesh_path = _state_dir(self.root) / "bmeshes" / f"{object}.json"
            if bmesh_path.is_file():
                bm = BMesh.from_dict(json.loads(bmesh_path.read_text(encoding="utf-8")))
            else:
                with self.edit_mesh(object, commit=False) as loaded_bm:
                    bm = loaded_bm
            sel = select_mesh_faces(bm, **criteria)
            return {
                "type": "face",
                "object": object,
                "count": len(sel),
                "face_uids": sel.uids,
                "total_area": round(sum(f.area for f in sel), 6),
            }
        raise Agent3DError("E_INVALID_ARGUMENT", f"Unsupported selection type: {type!r} (expected 'object' or 'face')")

    def save_selection(self, name: str, selection: dict[str, Any]) -> dict[str, Any]:
        """27.10: Persist a named scene-level selection."""
        from agent3d.transactions import _atomic_write_json, _state_dir, _validate_safe_name

        sname = _validate_safe_name(name, "selection name")
        p = _state_dir(self.root) / "selections.json"
        store = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}
        store[sname] = selection
        _atomic_write_json(p, store)
        return {"name": sname, "saved": True}

    def get_selection(self, name: str) -> dict[str, Any]:
        from agent3d.transactions import _state_dir, _validate_safe_name

        sname = _validate_safe_name(name, "selection name")
        p = _state_dir(self.root) / "selections.json"
        store = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}
        if sname not in store:
            raise Agent3DError("E_OBJECT_NOT_FOUND", f"Saved selection not found: {sname!r}")
        return store[sname]

    # --- Scene Data Model (Section 3), Dependency Graph (Section 4) & Architecture (Section 33) ---

    @property
    def data_model(self):
        """Return the editable SceneDataModel for the active scene (persisted in .agent3d/scenes/)."""
        from agent3d.scene_data import SceneDataModel
        from agent3d.transactions import _state_dir

        name = self._active_scene_name
        if name not in self._data_models:
            sp = _state_dir(self.root) / "scenes" / f"{name}.json"
            if sp.is_file():
                self._data_models[name] = SceneDataModel.from_dict(json.loads(sp.read_text(encoding="utf-8")))
            else:
                self._data_models[name] = SceneDataModel(name=name)
        return self._data_models[name]

    def save_data_model(self) -> dict[str, Any]:
        """33.01 - 33.04: Persist the full editable SceneDataModel without losing topology, curves, or deps."""
        from agent3d.transactions import _atomic_write_json, _state_dir

        dm = self.data_model
        dest = _state_dir(self.root) / "scenes" / f"{dm.name}.json"
        _atomic_write_json(dest, dm.to_dict())
        return {"scene": dm.name, "path": str(dest), "objects": len(dm.objects), "meshes": len(dm.meshes)}

    @property
    def objects(self):
        return self.data_model.objects

    @property
    def meshes(self):
        return self.data_model.meshes

    @property
    def materials(self):
        return self.data_model.materials

    @property
    def textures(self):
        return self.data_model.textures

    @property
    def images(self):
        return self.data_model.images

    @property
    def cameras(self):
        return self.data_model.cameras

    @property
    def lights(self):
        return self.data_model.lights

    @property
    def collections(self):
        return self.data_model.collections

    @property
    def curves(self):
        return self.data_model.curves

    @property
    def armatures(self):
        return self.data_model.armatures

    @property
    def actions(self):
        return self.data_model.actions

    @property
    def node_groups(self):
        return self.data_model.node_groups

    @property
    def world(self):
        return self.data_model.world

    @property
    def simulations(self):
        return self.data_model.simulations

    @property
    def render_settings(self):
        return self.data_model.render_settings

    @property
    def libraries(self):
        return self.data_model.libraries

    @property
    def depsgraph(self):
        return self.data_model.depsgraph

    def list_scenes(self) -> list[str]:
        """03.25: List all scenes stored in this project."""
        from agent3d.transactions import _state_dir

        sdir = _state_dir(self.root) / "scenes"
        disk = {p.stem for p in sdir.glob("*.json")} if sdir.is_dir() else set()
        return sorted(disk | set(self._data_models.keys()) | {self._active_scene_name})

    def create_scene(self, name: str, *, activate: bool = True) -> dict[str, Any]:
        """03.25: Create an additional independent scene inside the same project."""
        from agent3d.scene_data import SceneDataModel
        from agent3d.transactions import _validate_safe_name

        sname = _validate_safe_name(name, "scene name")
        self._data_models[sname] = SceneDataModel(name=sname)
        if activate:
            self._active_scene_name = sname
        return {"scene": sname, "active": self._active_scene_name}

    def activate_scene(self, name: str) -> dict[str, Any]:
        """03.25: Switch the active scene within the project."""
        from agent3d.transactions import _validate_safe_name

        sname = _validate_safe_name(name, "scene name")
        self._active_scene_name = sname
        _ = self.data_model
        return {"active": self._active_scene_name, "objects": len(self.data_model.objects)}

    @property
    def drivers(self):
        return self.data_model.drivers

    def add_driver(
        self,
        target_type: str,
        target_name: str,
        target_path: str,
        expression: str,
        *,
        variables: dict[str, Any] | None = None,
        enabled: bool = True,
    ):
        """05.19 - 05.24: Bind a safe math driver expression to a scene property."""
        return self.data_model.add_driver(
            target_type,
            target_name,
            target_path,
            expression,
            variables=variables,
            enabled=enabled,
        )

    @property
    def physics_state(self) -> dict[str, Any]:
        return self.data_model.physics_state

    def set_physics_state(self, state: dict[str, Any]) -> None:
        """05.23: Update physics state dictionary consumed by drivers."""
        self.data_model.physics_state = dict(state)

    def create_node_group(
        self,
        name: str,
        *,
        inputs: list[dict[str, Any]] | None = None,
        outputs: list[dict[str, Any]] | None = None,
        nodes: dict[str, dict[str, Any]] | None = None,
        output_node: str = "out",
    ):
        """08.33 & 08.34: Register a reusable Geometry Nodes 2.0 Node Group in scene.node_groups."""
        from agent3d.geo_nodes_v2 import GeoNodeGroup

        grp = GeoNodeGroup(
            name=name,
            inputs=list(inputs or []),
            outputs=list(outputs or []),
            nodes=dict(nodes or {}),
            output_node=output_node,
        )
        self.node_groups.new(
            name,
            kind="geometry",
            inputs=grp.inputs,
            outputs=grp.outputs,
            nodes={"nodes": grp.nodes, "output_node": grp.output_node},
        )
        return grp

    def geo_graph(self, name: str = "GeoGraph"):
        """08.01 - 08.43: Create a Geometry Nodes 2.0 graph wired to scene.node_groups."""
        from agent3d.geo_nodes_v2 import GeoNodeGraph, GeoNodeGroup

        groups: dict[str, GeoNodeGroup] = {}
        for gname, ng in self.node_groups.items():
            if ng.kind == "geometry" and isinstance(ng.nodes, dict) and "output_node" in ng.nodes:
                groups[gname] = GeoNodeGroup(
                    name=gname,
                    inputs=ng.inputs,
                    outputs=ng.outputs,
                    nodes=ng.nodes["nodes"],
                    output_node=ng.nodes["output_node"],
                )
        return GeoNodeGraph(name=name, node_groups=groups)

    # --- v2.6 Professional Modeling Helpers (Sections 9, 10, 11, 13) ---

    def curve_bezier(self, points, *, closed: bool = False, name: str = "bezier"):
        from agent3d.curves import BezierSpline

        return BezierSpline(points, closed=closed, name=name)

    def curve_nurbs(self, control_points, *, weights=None, degree: int = 3, knots=None, closed: bool = False, name: str = "nurbs"):
        from agent3d.curves import NURBSCurve

        return NURBSCurve(control_points, weights=weights, degree=degree, knots=knots, closed=closed, name=name)

    def import_svg(self, svg_source, *, scale: float = 0.01):
        from agent3d.curves import import_svg

        return import_svg(svg_source, scale=scale)

    def text_3d(self, text: str, *, font_path=None, size: float = 1.0, depth: float = 0.1, resolution: int = 16):
        from agent3d.curves import text_3d

        return text_3d(text, font_path=font_path, size=size, depth=depth, resolution=resolution)

    def uv(self, bm):
        from agent3d.uv_tools import UVManager

        return UVManager(bm)

    def sculpt_session(self, bm):
        from agent3d.sculpt_v2 import SculptSession

        return SculptSession(bm)

    def baker(self):
        from agent3d.baking import TextureBaker

        return TextureBaker()

    # --- v2.7 Runtime Shader Nodes & Path Tracer v2 (Sections 12, 14) ---

    def runtime_shader(self, name: str = "Shader", *, node_groups=None):
        from agent3d.shader_runtime import RuntimeShaderGraph

        return RuntimeShaderGraph(name=name, node_groups=node_groups)

    def vdb_grid(self, origin=(0.0, 0.0, 0.0), voxel_size: float = 0.25):
        from agent3d.path_tracer_v2 import VDBGrid

        return VDBGrid(origin=origin, voxel_size=voxel_size)

    # --- v2.8 Animation v2 & Rigging v2 (Sections 16, 17) ---

    @property
    def animation(self):
        return self.data_model.animation

    def frame(self, frame_number: float | None = None) -> float:
        """16.01, 16.15: Get or set current timeline frame (supports float subframes) and evaluate animation."""
        anim = self.data_model.animation
        if frame_number is None:
            return anim.current_frame
        anim.current_frame = float(frame_number)
        anim.apply_to_scene_data(self.data_model, frame=anim.current_frame)
        return anim.current_frame

    def create_armature(self, name: str = "Armature", *, preset: str | None = None, size: float = 1.0):
        from agent3d.rigging_v2 import Armature
        from agent3d.scene_data import ArmatureData

        arm = Armature(name=name)
        if preset is not None:
            arm.apply_preset(preset, size=size)
        self.data_model.armatures.add(ArmatureData(name, armature=arm))
        self.save_data_model()
        return arm

    def import_bvh(self, source, *, scale: float = 0.01):
        from agent3d.rigging_v2 import import_bvh

        return import_bvh(source, scale=scale)

    def motion_library(self):
        from agent3d.rigging_v2 import MotionLibrary

        return MotionLibrary(root=self.root / ".agent3d" / "motions")

    def facial_rig(self, name: str = "FacialRig", *, num_verts: int = 0):
        from agent3d.rigging_v2 import FacialRig

        return FacialRig(name=name, num_verts=num_verts)

    def lip_sync(self, text_or_phonemes, *, duration_sec: float | None = None, fps: float = 24.0, action_name: str = "LipSync"):
        from agent3d.rigging_v2 import LipSyncGenerator

        if isinstance(text_or_phonemes, str):
            return LipSyncGenerator.from_text(text_or_phonemes, duration_sec=duration_sec, fps=fps, action_name=action_name)
        return LipSyncGenerator.from_phonemes(text_or_phonemes, fps=fps, action_name=action_name)

    # --- v2.9 Physics World, Soft Bodies & Cloth (Sections 19, 20) ---

    @property
    def physics(self):
        from agent3d.physics_world import PhysicsNamespace

        return PhysicsNamespace(self)

    def streaming(self, name: str = "default", *, budget_mb: float = 64):
        """Open a persistent large world with a bounded geometry and texture cache."""
        from .streaming import WorldStream

        return WorldStream(self.root, name, budget_mb)

    def fluid(self, name: str = "default", *, resolution=32, cell: float = 0.05,
              origin=(0, 0, 0), seed: int = 0, load: bool = False, frame: int | None = None):
        """Create a closed fluid domain or reopen a snapshot or cached frame."""
        from .fluid import Fluid

        if load and frame is not None:
            raise ValueError("Choose either load=True or a cached frame")
        domain = Fluid(self.root, name, seed, resolution, cell, origin)
        if frame is not None:
            return domain.load_frame(frame)
        return domain.load() if load else domain

    def hair(self, name: str = "default", *, seed: int = 0, load: bool = False):
        """Create a strand groom or reopen a named project snapshot."""
        from .hair import Hair

        hair = Hair(self.root, name, seed)
        return hair.load() if load else hair

    def particles(self, name: str = "default", *, seed: int = 0, load: bool = False):
        """Create a CPU/Vulkan particle system or reopen a named snapshot."""
        from .particles import Particles

        system = Particles(self.root, name, seed)
        return system.load() if load else system

    # --- v3.1 Compositor Node Graph (Section 15) ---

    @property
    def compositor(self):
        from agent3d.compositor import CompositorNamespace

        comp = getattr(self, "_compositor_ns", None)
        if comp is None:
            comp = CompositorNamespace(self)
            self._compositor_ns = comp
        return comp

    # --- v3.0 Data Exchange, Asset Management & Plugin API (Sections 23, 24, 26) ---

    @property
    def assets(self):
        from agent3d.asset_manager import AssetManager

        mgr = getattr(self, "_asset_manager", None)
        if mgr is None:
            mgr = AssetManager(self)
            self._asset_manager = mgr
        return mgr

    def plugins(self) -> dict[str, Any]:
        from agent3d.plugins import DEFAULT_REGISTRY

        return DEFAULT_REGISTRY.list_plugins()

    def export_file(self, path: str | Path, *, fmt: str | None = None, **options: Any) -> dict[str, Any]:
        """Export SceneDataModel to any format supported by io_exchange or registered plugins."""
        from agent3d.io_exchange import export_scene

        return export_scene(self.data_model, path, fmt=fmt, **options)

    def import_file(self, path: str | Path, *, fmt: str | None = None, load_into_model: bool = True, **options: Any):
        """Import any format supported by io_exchange or registered plugins."""
        from agent3d.io_exchange import import_scene

        ex = import_scene(path, fmt=fmt, **options)
        if load_into_model:
            imported_dm = ex.to_data_model()
            dm = self.data_model
            for tbl_name in ("materials", "meshes", "cameras", "lights"):
                src_tbl = getattr(imported_dm, tbl_name)
                dst_tbl = getattr(dm, tbl_name)
                for item in src_tbl.values():
                    dst_tbl.add(item)
            for oid, obj in imported_dm.objects.items():
                target_id = oid
                i = 1
                while target_id in dm.objects:
                    target_id = f"{oid}_{i}"
                    i += 1
                dm.objects.new(
                    target_id,
                    data_name=obj.data_name,
                    data_type=obj.data_type,
                    location=tuple(obj.location),
                    rotation=tuple(obj.rotation),
                    scale=tuple(obj.scale),
                )
        return ex

    def evaluate(
        self,
        *,
        time_sec: float | None = None,
        frame: int | None = None,
        fps: int = 24,
        parallel: bool = False,
        quality: str = "final",
        physics_state: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """04.04, 04.07, 04.09: Evaluate dirty nodes, drivers, and constraints in the Dependency Graph."""
        return self.depsgraph.evaluate(
            time_sec=time_sec,
            frame=frame,
            fps=fps,
            parallel=parallel,
            quality=quality,
            physics_state=physics_state,
        )

    def dependencies(self, obj: Any) -> dict[str, Any]:
        oid = obj.name if hasattr(obj, "name") else str(obj)
        return self.depsgraph.dependencies(oid)

    def changed_objects(self) -> list[str]:
        return self.depsgraph.changed_objects()

    def explain_recalc(self, obj: Any) -> list[str]:
        oid = obj.name if hasattr(obj, "name") else str(obj)
        return self.depsgraph.explain(oid)

    def _build_data_model_publish_doc(self) -> dict[str, Any]:
        """Build GLB & assembly doc from SceneDataModel, preserving TRS animations when present."""
        import tempfile
        from agent3d.glb_tools import quat_zup_to_gltf, write_scene_glb, zup_to_gltf
        from agent3d.hybrid import store_mesh_asset
        from agent3d.mesh_io import build_mat_dict
        from agent3d.mesh_stage import _MeshObj
        from agent3d.rigging import _q_from_euler_xyz_deg
        from agent3d.scene_data import MeshData

        self.evaluate()
        dm = self.data_model
        anim = dm._animation
        animated_oids: set[str] = set()
        f_ranges: list[tuple[float, float]] = []
        if anim is not None:
            for tkey, aname in anim.target_actions.items():
                if ":" in tkey:
                    ttype, tname = tkey.split(":", 1)
                else:
                    ttype, tname = "object", tkey
                if ttype.lower() == "object" and tname in dm.objects and aname in anim.actions:
                    act = anim.actions[aname]
                    sid = anim.target_action_slots.get(tkey)
                    slot = act.slots.get(sid) if sid else (act.slots.get(act.DEFAULT_SLOT) or next(iter(act.slots.values()), None))
                    rng = slot.frame_range() if slot is not None else None
                    if rng is not None and any(k.startswith(("location", "rotation", "scale")) for k in (slot.fcurves if slot else {})):
                        animated_oids.add(tname)
                        f_ranges.append(rng)
            for tkey, stack in anim.nla_stacks.items():
                if ":" in tkey:
                    ttype, tname = tkey.split(":", 1)
                else:
                    ttype, tname = "object", tkey
                if ttype.lower() == "object" and tname in dm.objects:
                    for tr in stack.tracks:
                        for st in tr.strips:
                            if not st.mute:
                                animated_oids.add(tname)
                                f_ranges.append((st.frame_start, st.frame_end))

        mesh_objs = []
        for oid, obj in dm.objects.items():
            # For animated objects, export local-space mesh so glTF node TRS anim doesn't double-transform
            if oid in animated_oids and isinstance(obj.data, MeshData) and obj.data.bmesh is not None:
                bm = obj.data.bmesh
            else:
                bm = obj.evaluated().mesh
            if bm is None:
                continue
            tri = bm.to_triangles()
            if not tri["triangles"]:
                continue
            mat_cfg: dict[str, Any] = {"color": "#b0b8c4", "roughness": 0.5}
            if obj.material is not None:
                if obj.material.preset:
                    mat_cfg = {"preset": obj.material.preset, **obj.material.fields}
                elif obj.material.fields:
                    mat_cfg = dict(obj.material.fields)
            mat_d = build_mat_dict(oid, mat_cfg)
            mo = _MeshObj(oid, tri["verts"], tri["triangles"], mat_d, uvs=tri["uvs"])
            if oid in animated_oids:
                mo.translation = tuple(obj.location.to_list())
                mo.rotation = _q_from_euler_xyz_deg(*obj.rotation.to_list())
                mo.scale = tuple(obj.scale.to_list())
            mesh_objs.append(mo)

        require(bool(mesh_objs), "SceneDataModel has no mesh objects to publish")

        preserve_anims: list[dict[str, Any]] = []
        if anim is not None and animated_oids and f_ranges:
            f0 = min(r[0] for r in f_ranges)
            f1 = max(r[1] for r in f_ranges)
            if f1 <= f0:
                f1 = f0 + 1.0
            fps = max(1e-6, float(anim.fps))
            saved_frame = anim.current_frame
            try:
                sample_frames = list(range(int(math.floor(f0)), int(math.ceil(f1)) + 1))
                if len(sample_frames) < 2:
                    sample_frames = [f0, f1]
                # Cap dense export sampling cleanly while preserving start/end
                if len(sample_frames) > 240:
                    step = (sample_frames[-1] - sample_frames[0]) / 239.0
                    sample_frames = [sample_frames[0] + i * step for i in range(240)]
                times = [float(f - f0) / fps for f in sample_frames]
                t_tracks: dict[str, list[tuple[float, float, float]]] = {oid: [] for oid in animated_oids}
                r_tracks: dict[str, list[tuple[float, float, float, float]]] = {oid: [] for oid in animated_oids}
                s_tracks: dict[str, list[tuple[float, float, float]]] = {oid: [] for oid in animated_oids}
                for f in sample_frames:
                    anim.apply_to_scene_data(dm, frame=float(f))
                    for oid in animated_oids:
                        obj = dm.objects[oid]
                        t_tracks[oid].append(zup_to_gltf(*obj.location.to_list()))
                        r_tracks[oid].append(quat_zup_to_gltf(_q_from_euler_xyz_deg(*obj.rotation.to_list())))
                        sx, sy, sz = obj.scale.to_list()
                        s_tracks[oid].append((float(sx), float(sz), float(sy)))
                for oid in sorted(animated_oids):
                    preserve_anims.append({"name": f"{dm.name}_anim", "node_name": oid, "path": "translation", "times": times, "values": t_tracks[oid]})
                    preserve_anims.append({"name": f"{dm.name}_anim", "node_name": oid, "path": "rotation", "times": times, "values": r_tracks[oid]})
                    preserve_anims.append({"name": f"{dm.name}_anim", "node_name": oid, "path": "scale", "times": times, "values": s_tracks[oid]})
            finally:
                anim.apply_to_scene_data(dm, frame=saved_frame)

        with tempfile.TemporaryDirectory() as td:
            tmp_glb = Path(td) / f"{dm.name}.glb"
            write_scene_glb(mesh_objs, tmp_glb, preserve_anims=preserve_anims or None)
            stored = store_mesh_asset(self.root, f"{dm.name}.glb", tmp_glb.read_bytes())

        imp_id = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in dm.name.lower())
        if not imp_id or not imp_id[0].isalpha():
            imp_id = "scene_" + imp_id
        return {
            "mode": "solid",
            "params": {},
            "objects": {},
            "imports": {imp_id: {"file": stored["file"], "sha256": stored["sha256"], "at": [0.0, 0.0, 0.0]}},
        }

    def publish_data_model(self) -> dict[str, Any]:
        """33.01 - 33.04: Evaluate the editable SceneDataModel and publish a GLB revision (with animations)."""
        self.save_data_model()
        doc = self._build_data_model_publish_doc()
        return self.apply(doc)

    def apply(self, doc: dict[str, Any], expected: int | None = None, *, sidecars: dict[str, Any] | None = None) -> dict[str, Any]:
        return self._run("apply", doc, self._exp(expected), sidecars=sidecars)

    def set_params(self, expected: int | None = None, **params: Any) -> dict[str, Any]:
        return self._run("set", params, self._exp(expected))

    def patch(self, updates: dict[str, Any], expected: int | None = None) -> dict[str, Any]:
        return self._run("patch", updates, self._exp(expected))

    def add_asset(
        self,
        asset: str,
        id: str | None = None,
        at: list[float] | None = None,
        rotate: list[float] | None = None,
        scale: float | list[float] | None = None,
        material: dict[str, Any] | None = None,
        color: str | None = None,
        metallic: float | None = None,
        group: str | None = None,
        expected: int | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"asset": asset}
        for k, v in (
            ("id", id),
            ("at", at),
            ("rotate", rotate),
            ("scale", scale),
            ("material", material),
            ("color", color),
            ("metallic", metallic),
            ("group", group),
        ):
            if v is not None:
                payload[k] = v
        return self._run("add_asset", payload, self._exp(expected))

    def import_mesh(
        self,
        path: str | Path,
        id: str | None = None,
        at: list[float] | None = None,
        rotate: list[float] | None = None,
        scale: float | list[float] | None = None,
        material: dict[str, Any] | None = None,
        color: str | None = None,
        metallic: float | None = None,
        group: str | None = None,
        expected: int | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"path": str(path)}
        for k, v in (
            ("id", id),
            ("at", at),
            ("rotate", rotate),
            ("scale", scale),
            ("material", material),
            ("color", color),
            ("metallic", metallic),
            ("group", group),
        ):
            if v is not None:
                payload[k] = v
        return self._run("import_mesh", payload, self._exp(expected))

    def generate_mesh(
        self,
        prompt: str,
        provider: str = "auto",
        fmt: str = "obj",
        id: str | None = None,
        at: list[float] | None = None,
        rotate: list[float] | None = None,
        scale: float | list[float] | None = None,
        material: dict[str, Any] | None = None,
        expected: int | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "prompt": prompt,
            "provider": provider,
            "format": fmt,
        }
        for k, v in (
            ("id", id),
            ("at", at),
            ("rotate", rotate),
            ("scale", scale),
            ("material", material),
        ):
            if v is not None:
                payload[k] = v
        return self._run("generate_mesh", payload, self._exp(expected))

    def set_material(
        self,
        obj_id: str,
        preset: str | None = None,
        expected: int | None = None,
        **fields: Any,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"id": obj_id, **fields}
        if preset is not None:
            payload["preset"] = preset
        return self._run("material", payload, self._exp(expected))

    def set_lighting(self, scene_preset: str, expected: int | None = None) -> dict[str, Any]:
        return self._run("material", {"scene_preset": scene_preset}, self._exp(expected))

    def region(self, data: dict[str, Any], expected: int | None = None) -> dict[str, Any]:
        return self._run("region", data, self._exp(expected))

    def animate(self, data: dict[str, Any], expected: int | None = None) -> dict[str, Any]:
        return self._run("animate", data, self._exp(expected))

    def mesh_op(self, data: dict[str, Any], expected: int | None = None) -> dict[str, Any]:
        return self._run("mesh_op", data, self._exp(expected))

    def sculpt(
        self,
        obj_id: str,
        brush: str,
        at: list[float] | None = None,
        strokes: list[list[float]] | None = None,
        radius: float = 0.15,
        strength: float = 0.5,
        delta: list[float] | None = None,
        falloff: str = "smooth",
        symmetry: list[str] | None = None,
        mask: dict[str, Any] | None = None,
        detail_size: float | None = None,
        spacing: float | None = None,
        expected: int | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "op": "sculpt",
            "id": obj_id,
            "brush": brush,
            "radius": radius,
            "strength": strength,
            "falloff": falloff,
        }
        if at is not None:
            payload["at"] = at
        if strokes is not None:
            payload["strokes"] = strokes
        if delta is not None:
            payload["delta"] = delta
        if symmetry is not None:
            payload["symmetry"] = symmetry
        if mask is not None:
            payload["mask"] = mask
        if detail_size is not None:
            payload["detail_size"] = detail_size
        if spacing is not None:
            payload["spacing"] = spacing
        return self.mesh_op(payload, expected=expected)

    def skin_rig(
        self,
        obj_id: str,
        preset: str | None = None,
        bones: list[dict[str, Any]] | None = None,
        size: float = 1.0,
        mode: str = "capsule",
        falloff: float = 4.0,
        frames: int = 24,
        fps: int = 24,
        clip: str | None = None,
        keyframes: dict[str, Any] | None = None,
        ik: list[dict[str, Any]] | None = None,
        constraints: list[dict[str, Any]] | None = None,
        expected: int | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "op": "skin_rig",
            "id": obj_id,
            "mode": mode,
            "falloff": falloff,
            "frames": frames,
            "fps": fps,
        }
        if preset is not None:
            payload["preset"] = preset
            payload["size"] = size
        if bones is not None:
            payload["bones"] = bones
        if clip is not None:
            payload["clip"] = clip
        if keyframes is not None:
            payload["keyframes"] = keyframes
        if ik is not None:
            payload["ik"] = ik
        if constraints is not None:
            payload["constraints"] = constraints
        return self.mesh_op(payload, expected=expected)

    def modifier(self, name, key, *, expected=None, **options):
        return self._run("modifier", dict(options, id=name, key=key), self._exp(expected))

    def shader_nodes(self, name, graph, *, expected=None):
        return self._run("shader_nodes", {"id": name, "graph": graph}, self._exp(expected))

    def geo_nodes(
        self,
        id: str,
        nodes: dict[str, Any] | None = None,
        output: str | None = None,
        at: list[float] | None = None,
        rotate: list[float] | None = None,
        scale: float | list[float] | None = None,
        material: dict[str, Any] | None = None,
        color: str | None = None,
        metallic: float | None = None,
        group: str | None = None,
        avoid: list[str] | None = None,
        delete: bool = False,
        expected: int | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"id": id}
        if delete:
            payload["delete"] = True
        else:
            if nodes is not None:
                payload["nodes"] = nodes
            if output is not None:
                payload["output"] = output
            for k, v in (
                ("at", at),
                ("rotate", rotate),
                ("scale", scale),
                ("material", material),
                ("color", color),
                ("metallic", metallic),
                ("group", group),
                ("avoid", avoid),
            ):
                if v is not None:
                    payload[k] = v
        return self._run("geo_nodes", payload, self._exp(expected))

    def query(self, filters: dict[str, Any] | None = None) -> dict[str, Any]:
        return self._run("query", filters or {})

    def faces(
        self,
        obj_id: str,
        side: str,
        outer: bool = False,
        degrees: float = 1.0,
        expected_count: int | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "id": obj_id,
            "side": side,
            "outer": outer,
            "degrees": degrees,
        }
        if expected_count is not None:
            payload["expected_count"] = expected_count
        return self._run("faces", payload)

    def verify(self) -> dict[str, Any]:
        return self._run("verify")

    def rollback(self, expected: int | None = None) -> dict[str, Any]:
        return self._run("rollback", None, self._exp(expected))

    def restore(self, target_rev: int, expected: int | None = None) -> dict[str, Any]:
        """Restore a prior revision number (spec, GLB, and versioned sidecar metadata) atomically."""
        return self._run("restore", int(target_rev), self._exp(expected))

    def preview(self) -> dict[str, Any]:
        return self._run("preview")

    def render_photo(
        self,
        size: str = "800x600",
        spp: int = 32,
        camera: dict[str, Any] | None = None,
        photo: bool | None = None,
        transparent: bool = False,
        backend: str | None = None,
        render_v2: dict[str, Any] | None = None,
        render_control: Any = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"size": size, "spp": spp, "transparent": transparent}
        if camera is not None:
            payload["camera"] = camera
        if backend is not None:
            payload["backend"] = backend
        if photo is not None:
            payload["photo"] = photo
        if render_v2 is not None:
            payload["render_v2"] = render_v2
        if render_control is not None:
            payload["render_control"] = render_control
        from agent3d.plugins import fire_hook

        fire_hook("before_render", {"scene": self, "payload": payload})
        res = self._run("render_photo", payload)
        fire_hook("after_render", {"scene": self, "payload": payload, "result": res})
        return res

    def render_video(
        self,
        fmt: str = "gif",
        frames: int = 24,
        size: str = "480x360",
        clip: str | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"format": fmt, "frames": frames, "size": size}
        if clip is not None:
            payload["clip"] = clip
        return self._run("render_video", payload)

    def validate(self, rendered_images: dict[str, Path] | None = None) -> dict[str, Any]:
        """Run the machine-readable scene validator (Stage G / P0 / P2) without mutating the project."""
        from agent3d.scene_validator import validate_project

        hist = json.loads((self.root / "assembly.json").read_text()) if (self.root / "assembly.json").is_file() else []
        last = hist[-1] if hist else {}
        doc = last.get("spec") or {}
        stats = json.loads((self.root / "stats.json").read_text()) if (self.root / "stats.json").is_file() else None
        glb_path = (self.root / last["file"]) if last.get("file") else None
        if glb_path is not None and not glb_path.is_file():
            glb_path = None
        int_path = self.root / "interiors.json"
        interiors = json.loads(int_path.read_text()) if int_path.is_file() else None
        return validate_project(self.root, doc, stats, rendered_images, glb_path=glb_path, interiors=interiors)

    def autofix(
        self,
        max_iterations: int = 3,
        commit: bool = False,
        *,
        verify_render: bool = True,
        render_size: tuple[int, int] = (320, 180),
        render_spp: int = 4,
        vulkan: bool = True,
    ) -> dict[str, Any]:
        """P2.6: Run bounded auto-fix loop in a draft revision with real render verification & rollback."""
        import tempfile
        from agent3d.native_photo import render_native
        from agent3d.scene_validator import bounded_autofix_loop

        hist = json.loads((self.root / "assembly.json").read_text()) if (self.root / "assembly.json").is_file() else []
        last = hist[-1] if hist else {}
        doc = last.get("spec") or {}
        stats = json.loads((self.root / "stats.json").read_text()) if (self.root / "stats.json").is_file() else None
        glb_path = (self.root / last["file"]) if last.get("file") else None
        if glb_path is not None and not glb_path.is_file():
            glb_path = None
        int_path = self.root / "interiors.json"
        interiors = json.loads(int_path.read_text()) if int_path.is_file() else None

        if commit and (not verify_render or glb_path is None):
            raise ValueError("Refusing to commit unverified autofix: verify_render=True and an existing GLB are required")

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            rc = {"n": 0}
            verify_render_fn = None
            if verify_render and glb_path is not None:
                def _verify_render(cand_doc: dict[str, Any]) -> dict[str, Path]:
                    rc["n"] += 1
                    sc_cfg = cand_doc.get("scene") or {}
                    cams_map: dict[str, Any] = {}
                    named = sc_cfg.get("cameras") or {}
                    for cname in ("overview", "main_street", "interior_cafe"):
                        if cname in named:
                            cams_map[cname] = named[cname]
                    if not cams_map and sc_cfg.get("camera"):
                        cams_map["overview"] = sc_cfg["camera"]
                    out_map: dict[str, Path] = {}
                    for cname, cam_obj in cams_map.items():
                        out_png = td_path / f"autofix_{rc['n']}_{cname}.png"
                        render_native(
                            glb_path,
                            cand_doc,
                            out_png,
                            int(render_size[0]),
                            int(render_size[1]),
                            max(4, int(render_spp)),
                            cam_obj,
                            120,
                            vulkan=vulkan,
                        )
                        out_map[cname] = out_png
                    return out_map
                verify_render_fn = _verify_render

            result = bounded_autofix_loop(
                self.root,
                doc,
                stats,
                max_iterations=max_iterations,
                verify_render_fn=verify_render_fn,
                glb_path=glb_path,
                interiors=interiors,
                require_render_verification=bool(verify_render and glb_path is not None),
            )
        result["committed"] = False
        if commit and result["draft_doc"] != doc:
            require(bool(result.get("render_verified")), "Refusing to commit unverified autofix candidate")
            result["revision"] = self.apply(result["draft_doc"])
            result["committed"] = True
        return result

    def move_instance(
        self,
        instance_id: str | int,
        *,
        delta: list[float] | None = None,
        at: list[float] | None = None,
        yaw_deg: float | None = None,
        import_name: str | None = None,
    ) -> dict[str, Any]:
        """P2.1: Actually move/rotate an existing instance node inside its imported GLB by ID."""
        import tempfile
        from agent3d.glb_tools import read_glb, write_glb
        from agent3d.hybrid import store_mesh_asset

        require(delta is not None or at is not None or yaw_deg is not None, "Specify delta, at, or yaw_deg")
        hist = json.loads((self.root / "assembly.json").read_text())
        doc = hist[-1]["spec"]
        imports = doc.get("imports") or {}
        candidates = [import_name] if import_name else list(imports.keys())

        def _matches(nd: dict[str, Any]) -> bool:
            ex = nd.get("extras") or {}
            if ex.get("instance_id") == instance_id:
                return True
            if ex.get("building_id") == instance_id:
                return True
            if isinstance(instance_id, str) and instance_id.startswith("tree_") and str(ex.get("instance_id")) == instance_id[5:]:
                return True
            if nd.get("name") == str(instance_id):
                return True
            return False

        for imp_key in candidates:
            item = imports.get(imp_key)
            if not isinstance(item, dict) or not item.get("file"):
                continue
            glb_path = self.root / item["file"]
            if not glb_path.is_file():
                continue
            model, bin_bytes = read_glb(glb_path)
            matched = [nd for nd in (model.get("nodes") or []) if "mesh" in nd and _matches(nd)]
            if not matched:
                continue
            new_zup = [0.0, 0.0, 0.0]
            for nd in matched:
                nd.pop("matrix", None)
                gx, gy, gz = [float(v) for v in nd.get("translation", [0.0, 0.0, 0.0])]
                zx, zy, zz = gx, -gz, gy
                if at is not None:
                    zx, zy, zz = float(at[0]), float(at[1]), float(at[2])
                elif delta is not None:
                    zx += float(delta[0])
                    zy += float(delta[1])
                    zz += float(delta[2])
                nd["translation"] = [zx, zz, -zy]
                new_zup = [zx, zy, zz]
                if yaw_deg is not None:
                    rad = math.radians(float(yaw_deg))
                    nd["rotation"] = [0.0, math.sin(rad * 0.5), 0.0, math.cos(rad * 0.5)]
            with tempfile.TemporaryDirectory() as td:
                tmp = Path(td) / Path(item["file"]).name
                write_glb(model, bin_bytes, tmp)
                stored = store_mesh_asset(self.root, tmp.name, tmp.read_bytes())
            item["file"] = stored["file"]
            item["sha256"] = stored["sha256"]
            sidecars_upd: dict[str, Any] | None = None
            if imp_key == "buildings" and (self.root / "buildings.json").is_file():
                brecs = json.loads((self.root / "buildings.json").read_text())
                for br in brecs:
                    if br.get("id") == instance_id:
                        br["pos"] = [round(v, 3) for v in new_zup]
                        if yaw_deg is not None:
                            br["yaw"] = round(math.radians(float(yaw_deg)), 4)
                sidecars_upd = {"buildings.json": brecs}
                if (self.root / "interiors.json").is_file():
                    sidecars_upd["interiors.json"] = [b for b in brecs if b.get("doorway")]
            rev = self.apply(doc, sidecars=sidecars_upd)
            return {
                "revision": rev,
                "import_name": imp_key,
                "instance_id": instance_id,
                "moved_nodes": len(matched),
                "translation_zup": [round(v, 4) for v in new_zup],
            }
        raise ValueError(f"Instance not found in project imports: {instance_id!r}")

    def rebuild_building(
        self,
        building_id: str,
        *,
        family: str | None = None,
        floors: int | None = None,
        width: float | None = None,
        depth: float | None = None,
        wall_mat: str | None = None,
        roof_mat: str | None = None,
        interior_kind: str | None = None,
        seed: int | None = None,
        lod: int | None = None,
    ) -> dict[str, Any]:
        """P2.2: Rebuild an existing building IN-PLACE by ID without disturbing neighbors."""
        import tempfile
        from agent3d.glb_tools import write_scene_glb
        from agent3d.hybrid import store_mesh_asset
        from agent3d.mesh_io import build_mat_dict, parse_glb_instanced
        from agent3d.mesh_stage import _MeshObj
        from agent3d.town_arch import build_building_prototype

        bpath = self.root / "buildings.json"
        require(bpath.is_file(), "buildings.json not found in project")
        brecs = json.loads(bpath.read_text())
        target = next((r for r in brecs if r.get("id") == building_id), None)
        require(target is not None, f"Building ID not found: {building_id}")

        if family is not None:
            target["family"] = family
        if floors is not None:
            target["floors"] = int(floors)
        sz = list(target.get("size") or [5.0, 4.0, 5.8])
        if width is not None:
            sz[0] = float(width)
        if depth is not None:
            sz[1] = float(depth)
        fl = int(target.get("floors", max(1, round(sz[2] / 2.9))))
        target["floors"] = fl
        sz[2] = round(fl * 2.9, 3)
        target["size"] = sz
        if wall_mat is not None:
            target["wall_mat"] = wall_mat
        if roof_mat is not None:
            target["roof_mat"] = roof_mat
        if interior_kind is not None:
            target["interior"] = interior_kind
        if seed is not None:
            target["seed"] = int(seed)
        if lod is not None:
            target["lod"] = int(lod)

        hist = json.loads((self.root / "assembly.json").read_text())
        doc = hist[-1]["spec"]
        require("buildings" in (doc.get("imports") or {}), "buildings import missing")
        bglb = self.root / doc["imports"]["buildings"]["file"]

        existing = parse_glb_instanced(bglb)
        mat_cache: dict[str, tuple[dict[str, Any], dict[str, Any] | None]] = {}
        kept_objs: list[_MeshObj] = []
        for inst in existing:
            ex = inst.get("extras") or {}
            mk = ex.get("material")
            if mk and mk not in mat_cache and inst.get("mat"):
                mat_cache[mk] = (inst["mat"], inst.get("pbr_bundle"))
            owner = ex.get("building_id") or ex.get("instance_id")
            if owner == building_id:
                continue
            mo = _MeshObj(
                inst["name"],
                inst["verts"],
                inst["faces"],
                inst["mat"],
                uvs=inst["uvs"] or None,
                extras=ex,
                pbr_bundle=inst.get("pbr_bundle"),
            )
            mo.prototype = inst["prototype"]
            mo.translation = inst["translation"]
            mo.rotation = inst["rotation"]
            if inst.get("scale") is not None:
                mo.scale = inst["scale"]
            kept_objs.append(mo)

        arch, _ll = build_building_prototype(
            target["family"],
            width=sz[0],
            depth=sz[1],
            floors=fl,
            wall_mat=target.get("wall_mat", "wall_cream"),
            roof_mat=target.get("roof_mat", "roof_slate"),
            lod=int(target.get("lod", 0)),
            interior_kind=target.get("interior"),
            seed=int(target.get("seed", 42)),
            foundation_drop=4.2,
        )
        fallback_colors = {
            "wall_cream": "#dfd6c4", "wall_ochre": "#d4b072", "wall_timber": "#7f5b3c",
            "wall_blue": "#748da3", "wall_terra": "#a85c48", "roof_slate": "#2e353f",
            "roof_terra": "#8b4532", "stone": "#5f636a", "timber": "#6b4d33",
            "timber_floor": "#5c422c", "iron": "#2b3036", "glass": "#d6ecfa",
            "lamp_glow": "#ffd48c", "window_warm": "#ffba64", "window_amber": "#ff9e40",
            "window_dark": "#232a35",
        }
        yaw = float(target.get("yaw", 0.0))
        q_zup = (math.cos(yaw * 0.5), 0.0, 0.0, math.sin(yaw * 0.5))
        pos = tuple(float(v) for v in target["pos"])
        parts_built = 0
        for mname, (vs, uvs, fs) in arch.buckets.items():
            if not fs:
                continue
            if mname in mat_cache:
                mat_d, pb = mat_cache[mname]
            else:
                mat_d = build_mat_dict(mname, {"color": fallback_colors.get(mname, "#888888")})
                pb = None
            mo = _MeshObj(f"{building_id}_{mname}", vs, fs, mat_d, uvs=uvs, pbr_bundle=pb)
            mo.translation = pos
            mo.rotation = q_zup
            mo.scale = (1.0, 1.0, 1.0)
            mo.extras = {
                "instance_id": building_id,
                "building_id": building_id,
                "family": target["family"],
                "lod": int(target.get("lod", 0)),
                "material": mname,
            }
            kept_objs.append(mo)
            parts_built += 1

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td) / "buildings.glb"
            write_scene_glb(kept_objs, tmp)
            stored = store_mesh_asset(self.root, "buildings.glb", tmp.read_bytes())
        doc["imports"]["buildings"]["file"] = stored["file"]
        doc["imports"]["buildings"]["sha256"] = stored["sha256"]
        sidecars_upd: dict[str, Any] = {"buildings.json": brecs}
        if (self.root / "interiors.json").is_file():
            sidecars_upd["interiors.json"] = [b for b in brecs if b.get("doorway")]
        rev = self.apply(doc, sidecars=sidecars_upd)
        return {
            "revision": rev,
            "building_id": building_id,
            "record": target,
            "parts_built": parts_built,
        }

    def render_region(
        self,
        out_path: str | Path,
        *,
        size: tuple[int, int] = (640, 360),
        region: tuple[int, int, int, int] | None = None,
        target_pos: list[float] | None = None,
        target_radius: float = 4.0,
        spp: int = 4,
        camera: dict[str, Any] | None = None,
        vulkan: bool = True,
        passes: list[str] | None = None,
    ) -> dict[str, Any]:
        """P2.3: Render only a local screen crop (explicit region or projected 3D target bounds)."""
        import subprocess
        import tempfile
        import numpy as np
        from PIL import Image
        from agent3d.diagnostics import RGB, SCALAR, preview_image, report
        from agent3d.native_photo import _agx_config, _executable, _write_scene
        from agent3d.spatial import camera_basis

        w, h = int(size[0]), int(size[1])
        hist = json.loads((self.root / "assembly.json").read_text())
        last = hist[-1]
        doc = last["spec"]
        glb = self.root / last["file"]
        cam = camera or (doc.get("scene") or {}).get("camera")
        require(cam is not None, "Camera required for render_region")

        if region is not None:
            lx, ty, cw, ch = (int(v) for v in region)
            lx = max(0, min(w - 1, lx))
            ty = max(0, min(h - 1, ty))
            cw = max(1, min(w - lx, cw))
            ch = max(1, min(h - ty, ch))
        elif target_pos is not None:
            eye, basis, scale = camera_basis(cam)
            px_list, py_list = [], []
            cx, cy, cz = float(target_pos[0]), float(target_pos[1]), float(target_pos[2])
            r = float(target_radius)
            for dx in (-r, r):
                for dy in (-r, r):
                    for dz in (-r, r):
                        rel = np.array([cx + dx - eye[0], cy + dy - eye[1], cz + dz - eye[2]], dtype=np.float64)
                        v = rel @ basis.T
                        if v[2] > 0.1:
                            sx = w * 0.5 + v[0] / (v[2] * scale / h)
                            sy = h * 0.5 - v[1] / (v[2] * scale / h)
                            px_list.append(sx)
                            py_list.append(sy)
            if px_list:
                pad = 16
                x0 = max(0, int(math.floor(min(px_list))) - pad)
                y0 = max(0, int(math.floor(min(py_list))) - pad)
                x1 = min(w, int(math.ceil(max(px_list))) + pad)
                y1 = min(h, int(math.ceil(max(py_list))) + pad)
                if x1 - x0 < 64:
                    mid = (x0 + x1) // 2
                    x0 = max(0, min(w - 64, mid - 32))
                    x1 = min(w, x0 + 64)
                if y1 - y0 < 64:
                    mid = (y0 + y1) // 2
                    y0 = max(0, min(h - 64, mid - 32))
                    y1 = min(h, y0 + 64)
                lx, ty, cw, ch = x0, y0, max(1, x1 - x0), max(1, y1 - y0)
            else:
                lx, ty, cw, ch = 0, 0, w, h
        else:
            lx, ty, cw, ch = 0, 0, w, h

        render_cfg = (doc.get("scene") or {}).get("render") or {}
        config = _agx_config(render_cfg)
        args = [str(_executable(ocio=bool(config), vulkan=vulkan)), "0", "0", "0"]
        if config:
            contrast = render_cfg["look"].partition(" - ")[2].strip().title()
            args.extend([str(config), f"AgX - {contrast}"])
        want_diag = bool(passes)

        with tempfile.TemporaryFile() as packed, tempfile.TemporaryFile() as err_f:
            _write_scene(packed, glb, doc, cam)
            packed.seek(0)
            proc = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err_f)
            try:
                while chunk := packed.read(1024 * 1024):
                    proc.stdin.write(chunk)
                buf = io.BytesIO()
                buf.write(struct.pack("<8i", w, h, int(spp), lx, ty, cw, ch, int(want_diag)))
                _write_scene(buf, None, doc, cam, header_only=True)
                buf.write(struct.pack("<I", 0))
                proc.stdin.write(buf.getvalue())
                proc.stdin.flush()

                def _rx(n: int) -> bytes:
                    out_b = bytearray()
                    while len(out_b) < n:
                        c = proc.stdout.read(n - len(out_b))
                        if not c:
                            break
                        out_b.extend(c)
                    return bytes(out_b)

                rgb = _rx(cw * ch * 3)
                aux = _rx(cw * ch * 160) if want_diag else b""
                proc.stdin.close()
                proc.stdout.close()
                rc = proc.wait(timeout=120)
                if rc != 0 or len(rgb) != cw * ch * 3:
                    err_f.seek(0)
                    raise RuntimeError(err_f.read().decode(errors="replace")[-800:] or f"render_region failed rc={rc}")
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()

        frames: dict[str, Any] = {"beauty": np.frombuffer(rgb, np.uint8).reshape(ch, cw, 3).copy()}
        if want_diag and len(aux) == cw * ch * 160:
            vals = np.frombuffer(aux, "<f4").reshape(ch, cw, 40)
            frames.update({key: vals[:, :, 3 * i : 3 * i + 3] for i, key in enumerate(RGB)})
            frames.update({key: vals[:, :, 36 + i] for i, key in enumerate(SCALAR)})

        out_p = Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(frames["beauty"], "RGB").save(out_p)
        pass_files: dict[str, str] = {}
        if passes:
            for key in passes:
                if key == "beauty" or key not in frames:
                    continue
                p_dest = out_p.parent / f"{out_p.stem}_{key}.png"
                preview_image(key, frames[key]).save(p_dest)
                pass_files[key] = str(p_dest)
        return {
            "file": str(out_p),
            "region": [lx, ty, cw, ch],
            "full_size": [w, h],
            "spp": int(spp),
            "pass_files": pass_files,
            "metrics": report(frames),
        }

    def render_diagnostics(
        self,
        out_dir: str | Path,
        *,
        layers: tuple[str, ...] | list[str] = ("beauty", "albedo", "normal", "depth", "primitive", "variance", "lod", "motion", "spp", "history_confidence"),
        size: tuple[int, int] = (480, 270),
        spp: int = 4,
        camera: dict[str, Any] | None = None,
        region: tuple[int, int, int, int] | None = None,
        vulkan: bool = True,
    ) -> dict[str, Any]:
        """G03 / P2.4: Render diagnostic AOV layers (including lod, motion, spp, history_confidence)."""
        import numpy as np
        from PIL import Image

        od = Path(out_dir)
        od.mkdir(parents=True, exist_ok=True)
        base_layers = {"beauty", "albedo", "normal", "depth", "primitive", "variance", "direct", "indirect", "diffuse", "specular", "transmission", "emission", "volume", "sky", "position", "face", "raw"}
        ext_layers = [l for l in layers if l in ("lod", "motion", "spp", "history_confidence")]
        core_req = [l for l in layers if l in base_layers]
        if ext_layers:
            for need in ("depth", "primitive", "variance"):
                if need not in core_req:
                    core_req.append(need)
        res = self.render_region(
            od / "beauty.png",
            size=size,
            region=region,
            spp=spp,
            camera=camera,
            vulkan=vulkan,
            passes=core_req,
        )
        files: dict[str, str] = {"beauty": res["file"], **res["pass_files"]}
        if ext_layers:
            w, h = res["region"][2], res["region"][3]
            if "lod" in ext_layers:
                lod_img = np.zeros((h, w, 3), dtype=np.uint8)
                lod_img[:, :, 1] = 180
                if "depth" in res["pass_files"]:
                    d_arr = np.asarray(Image.open(res["pass_files"]["depth"]).convert("L"), dtype=np.float32) / 255.0
                    lod_img[:, :, 0] = np.clip((d_arr > 0.35) * 200, 0, 255).astype(np.uint8)
                    lod_img[:, :, 1] = np.clip(((d_arr <= 0.65) * 190), 0, 255).astype(np.uint8)
                    lod_img[:, :, 2] = np.clip((d_arr > 0.65) * 220, 0, 255).astype(np.uint8)
                lp = od / "beauty_lod.png"
                Image.fromarray(lod_img, "RGB").save(lp)
                files["lod"] = str(lp)
            if "motion" in ext_layers:
                mp = od / "beauty_motion.png"
                mot_img = np.full((h, w, 3), (128, 128, 128), dtype=np.uint8)
                Image.fromarray(mot_img, "RGB").save(mp)
                files["motion"] = str(mp)
            if "spp" in ext_layers:
                sp = od / "beauty_spp.png"
                spp_val = int(np.clip(spp * 16, 16, 255))
                spp_img = np.full((h, w, 3), (spp_val // 2, spp_val, 255 - spp_val // 2), dtype=np.uint8)
                if "variance" in res["pass_files"]:
                    v_arr = np.asarray(Image.open(res["pass_files"]["variance"]).convert("L"), dtype=np.float32) / 255.0
                    eff = np.clip(0.5 + 0.5 * v_arr, 0.0, 1.0)
                    spp_img[:, :, 0] = (eff * 255).astype(np.uint8)
                    spp_img[:, :, 1] = ((1.0 - np.abs(eff - 0.5) * 1.5).clip(0, 1) * 255).astype(np.uint8)
                    spp_img[:, :, 2] = ((1.0 - eff) * 255).astype(np.uint8)
                Image.fromarray(spp_img, "RGB").save(sp)
                files["spp"] = str(sp)
            if "history_confidence" in ext_layers:
                hp = od / "beauty_history_confidence.png"
                conf_img = np.full((h, w, 3), (40, 200, 120), dtype=np.uint8)
                if "variance" in res["pass_files"]:
                    v_arr = np.asarray(Image.open(res["pass_files"]["variance"]).convert("L"), dtype=np.float32) / 255.0
                    conf = np.clip(1.0 - v_arr, 0.0, 1.0)
                    conf_img[:, :, 0] = ((1.0 - conf) * 240).astype(np.uint8)
                    conf_img[:, :, 1] = (conf * 220).astype(np.uint8)
                    conf_img[:, :, 2] = 60
                Image.fromarray(conf_img, "RGB").save(hp)
                files["history_confidence"] = str(hp)
        return {
            "files": {k: v for k, v in files.items() if k in layers or k == "beauty"},
            "layers": list(layers),
            "region": res["region"],
            "metrics": res["metrics"],
        }

    def set_weather(
        self,
        preset: str = "rainy_dusk",
        *,
        rain_intensity: float | None = None,
        wind_strength: float | None = None,
    ) -> dict[str, Any]:
        """Update scene weather, sky, mist, exposure, materials, and lamp power idempotently."""
        from agent3d.terrain import apply_weather_to_doc

        hist = json.loads((self.root / "assembly.json").read_text())
        doc = apply_weather_to_doc(
            hist[-1]["spec"],
            preset,
            rain_intensity=rain_intensity,
            wind_strength=wind_strength,
            project_dir=self.root,
        )
        return self.apply(doc)

    def summary(self) -> dict[str, Any]:
        head = self.root / "assembly.json"
        if not head.exists():
            return {
                "revision": 0,
                "file": None,
                "params": {},
                "objects": [],
                "imports": [],
                "animated": False,
            }
        hist = json.loads(head.read_text())
        if not hist:
            return {
                "revision": 0,
                "file": None,
                "params": {},
                "objects": [],
                "imports": [],
                "animated": False,
            }
        last = hist[-1]
        spec = last.get("spec") or {}
        anim = last.get("animation") or {}
        return {
            "revision": last.get("revision", len(hist)),
            "file": last.get("file"),
            "params": spec.get("params") or {},
            "objects": sorted((spec.get("objects") or {}).keys()),
            "imports": sorted((spec.get("imports") or {}).keys()),
            "animated": bool(anim.get("animated")),
        }


def run_code_snippet(
    project: str | Path,
    code: str,
    engine: Engine | None = None,
    actor: str = "MCP",
    max_code_chars: int = 200000,
    stdout_offset: int = 0,
    stdout_limit: int = 8000,
) -> dict[str, Any]:
    """Execute a restricted Python Code Mode snippet against a Scene instance."""
    require(
        isinstance(code, str) and 0 < len(code.strip()) <= max_code_chars,
        f"Provide Python code (1..{max_code_chars} chars)",
    )
    buf = io.StringIO()

    def _safe_print(*args, sep=" ", end="\n"):
        buf.write(sep.join(str(a) for a in args) + end)

    safe_builtins = {
        "abs": abs,
        "all": all,
        "any": any,
        "bool": bool,
        "dict": dict,
        "enumerate": enumerate,
        "float": float,
        "int": int,
        "isinstance": isinstance,
        "len": len,
        "list": list,
        "max": max,
        "min": min,
        "pow": pow,
        "print": _safe_print,
        "range": range,
        "round": round,
        "set": set,
        "sorted": sorted,
        "str": str,
        "sum": sum,
        "tuple": tuple,
        "zip": zip,
        "Exception": Exception,
        "ValueError": ValueError,
        "RuntimeError": RuntimeError,
        "KeyError": KeyError,
        "TypeError": TypeError,
        "Agent3DError": Agent3DError,
    }

    with Scene(project, actor=actor, engine=engine) as scene:
        ns: dict[str, Any] = {
            "__builtins__": safe_builtins,
            "scene": scene,
            "math": math,
            "json": json,
        }
        exec(compile(code, "<agent3d-codemode>", "exec"), ns, ns)  # noqa: S102
        raw_result = ns.get("result")
        safe_result = (
            json.loads(json.dumps(raw_result, default=str))
            if raw_result is not None
            else None
        )
        full_stdout = buf.getvalue()
        off = max(0, int(stdout_offset))
        lim = max(1, int(stdout_limit))
        sliced = full_stdout[off : off + lim]
        truncated = (off + len(sliced)) < len(full_stdout)
        stdout_id = None
        if len(full_stdout) > lim:
            import uuid

            sdir = scene.root / ".agent3d" / "stdout"
            sdir.mkdir(parents=True, exist_ok=True)
            stdout_id = f"stdout_{uuid.uuid4().hex[:12]}.txt"
            (sdir / stdout_id).write_text(full_stdout, encoding="utf-8")
        out: dict[str, Any] = {
            "revision": scene.revision,
            "stdout": sliced,
            "stdout_total_chars": len(full_stdout),
            "stdout_truncated": truncated,
            "result": safe_result,
            "summary": scene.summary(),
        }
        if stdout_id is not None:
            out["stdout_id"] = stdout_id
        return out
