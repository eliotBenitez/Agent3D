"""Universal SDK transactions, persistent drafts, and revision branching/merging.

Implements Section 28 of the Agent3D checklist:
- All SDK write operations inside a single atomic transaction
- Nested transactions and named savepoints
- Dry-run mode (full validation without disk writes)
- In-draft undo/redo and partial operation revert
- Atomic draft persistence to disk and recovery after MCP restart
- Revision branching, variant diffing, and 3-way object-level merge with conflict resolution
"""

from __future__ import annotations

import base64
import json
import os
import re
import time
from copy import deepcopy
from pathlib import Path
from typing import TYPE_CHECKING, Any

from agent3d.animate import apply_anim_op
from agent3d.assembly import _hybrid_meta, execute_scene, solve
from agent3d.assets import apply_add_asset
from agent3d.desk import require
from agent3d.errors import (
    Agent3DError,
    MergeConflictError,
    StaleRevisionError,
    TransactionError,
)
from agent3d.geo_nodes import apply_geo_nodes
from agent3d.hybrid import apply_blender_op, store_mesh_asset
from agent3d.materials import apply_material_op
from agent3d.modeling import edit_recipe
from agent3d.platform_utils import file_lock
from agent3d.solid import apply_region_op

if TYPE_CHECKING:
    from agent3d.sdk import Scene

_SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


def _validate_safe_name(name: str, kind: str = "name") -> str:
    if not isinstance(name, str) or not _SAFE_NAME_RE.fullmatch(name):
        raise Agent3DError(
            "E_INVALID_ARGUMENT",
            f"Invalid {kind}: {name!r}. Use 1..64 chars matching [A-Za-z0-9._-].",
        )
    return name


def _state_dir(root: Path) -> Path:
    d = root / ".agent3d"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _drafts_dir(root: Path) -> Path:
    d = _state_dir(root) / "drafts"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _branches_path(root: Path) -> Path:
    return _state_dir(root) / "branches.json"


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _read_history(root: Path) -> list[dict[str, Any]]:
    head = root / "assembly.json"
    if not head.is_file():
        return []
    return json.loads(head.read_text(encoding="utf-8"))


def _apply_doc_operation(root: Path, doc: dict[str, Any] | None, action: str, data: dict[str, Any]) -> dict[str, Any]:
    """Purely transform a scene document by applying one SDK write operation."""
    if action == "apply":
        require(isinstance(data, dict), "Expected scene document dict")
        new_doc = deepcopy(data)
    else:
        if not isinstance(doc, dict):
            raise Agent3DError("E_NO_PROJECT", "Initialize scene with apply() before other operations")
        cur = deepcopy(doc)
        if action == "set":
            require(
                isinstance(data, dict) and data and data.keys() <= cur.get("params", {}).keys(),
                "Unknown or empty parameters",
            )
            cur["params"] = {**cur["params"], **data}
            new_doc = cur
        elif action == "patch":
            require(isinstance(data, dict) and data, "Expected object patch")
            items = dict(cur.get("objects") or {})
            imports = dict(cur.get("imports") or {})
            deleted: set[str] = set()
            for name, fields in data.items():
                if fields is None:
                    if name in items:
                        del items[name]
                        deleted.add(name)
                    elif name in imports:
                        del imports[name]
                        deleted.add(name)
                    else:
                        raise Agent3DError("E_OBJECT_NOT_FOUND", f"Missing node {name}")
                else:
                    require(isinstance(fields, dict), f"Expected fields for {name}")
                    if name in imports:
                        imports[name] = {**imports[name], **fields}
                    else:
                        items[name] = {**items.get(name, {}), **fields}
            cur["objects"] = items
            if imports:
                cur["imports"] = imports
            else:
                cur.pop("imports", None)
            if deleted:
                if "semantics" in cur:
                    cur["semantics"] = {k: v for k, v in cur["semantics"].items() if k not in deleted}
                for key in ("modifiers", "shader_nodes"):
                    if key in cur:
                        cur[key] = {k: v for k, v in cur[key].items() if k not in deleted}
                if cur.get("blender_ops"):
                    kept = [b for b in cur["blender_ops"] if b.get("id") not in deleted]
                    if kept:
                        cur["blender_ops"] = kept
                    else:
                        cur.pop("blender_ops", None)
            new_doc = cur
        elif action == "add_asset":
            new_doc = apply_add_asset(cur, data)
        elif action == "material":
            new_doc = apply_material_op(cur, data)
        elif action == "region":
            new_doc = apply_region_op(cur, data, None)
        elif action == "animate":
            new_doc = apply_anim_op(cur, data)
        elif action in ("mesh_op", "blender_op"):
            new_doc = apply_blender_op(cur, data)
        elif action in ("modifier", "shader_nodes"):
            new_doc = edit_recipe(cur, action, data)
        elif action == "geo_nodes":
            new_doc = apply_geo_nodes(cur, data)
        elif action == "import_mesh":
            require(cur.get("mode") == "solid", "import_mesh requires mode='solid'")
            p_str = data.get("path")
            if p_str is not None:
                mp = Path(p_str).expanduser().resolve()
                require(mp.is_file(), f"Mesh file not found: {mp}")
                raw_bytes = mp.read_bytes()
                filename = data.get("filename") or mp.name
            else:
                raw_b64 = data.get("content", "")
                require(isinstance(raw_b64, str) and raw_b64, "Provide path or base64 content")
                raw_bytes = base64.b64decode(raw_b64, validate=True)
                filename = data.get("filename", "mesh.glb")
            asset = store_mesh_asset(root, filename, raw_bytes)
            existing = set(cur.get("objects") or {}) | set(cur.get("imports") or {})
            obj_id = data.get("id")
            if not obj_id:
                stem = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in Path(filename).stem.lower())
                if not stem or not stem[0].isalpha():
                    stem = "mesh_" + stem
                obj_id = stem[:28]
                n = 1
                while obj_id in existing:
                    obj_id = f"{stem[:24]}_{n}"
                    n += 1
            entry_cfg: dict[str, Any] = {"file": asset["file"], "sha256": asset["sha256"]}
            for k in ("at", "rotate", "scale", "color", "metallic", "material", "group"):
                if k in data and data[k] is not None:
                    entry_cfg[k] = data[k]
            imports = dict(cur.get("imports") or {})
            imports[obj_id] = entry_cfg
            cur["imports"] = imports
            new_doc = cur
        elif action == "generate_mesh":
            from agent3d.mesh_gateway import generate_mesh_bytes

            require(cur.get("mode") == "solid", "generate_mesh requires mode='solid'")
            filename, raw_bytes, _meta = generate_mesh_bytes(
                data.get("prompt", ""),
                provider=data.get("provider", "auto"),
                fmt=data.get("format", "obj"),
            )
            asset = store_mesh_asset(root, filename, raw_bytes)
            existing = set(cur.get("objects") or {}) | set(cur.get("imports") or {})
            obj_id = data.get("id")
            if not obj_id:
                stem = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in Path(filename).stem.lower())
                if not stem or not stem[0].isalpha():
                    stem = "gen_" + stem
                obj_id = stem[:28]
                n = 1
                while obj_id in existing:
                    obj_id = f"{stem[:24]}_{n}"
                    n += 1
            entry_cfg = {"file": asset["file"], "sha256": asset["sha256"]}
            for k in ("at", "rotate", "scale", "color", "metallic", "material", "group"):
                if k in data and data[k] is not None:
                    entry_cfg[k] = data[k]
            imports = dict(cur.get("imports") or {})
            imports[obj_id] = entry_cfg
            cur["imports"] = imports
            new_doc = cur
        elif action == "annotate":
            name = data["name"]
            role = data["role"]
            tags = list(data.get("tags") or [])
            cur.setdefault("semantics", {})[name] = {"role": role, "tags": tags}
            new_doc = cur
        elif action == "move":
            name = data["name"]
            target = (cur.get("objects") or {}).get(name) or (cur.get("imports") or {}).get(name)
            if target is None:
                raise Agent3DError("E_OBJECT_NOT_FOUND", f"Unknown object: {name}")
            if data.get("at") is not None:
                target["at"] = [float(v) for v in data["at"]]
            elif data.get("delta") is not None:
                base_at = list(target.get("at") or [0.0, 0.0, 0.0])
                d = data["delta"]
                target["at"] = [float(base_at[i]) + float(d[i]) for i in range(3)]
            if data.get("rotate") is not None:
                target["rotate"] = [float(v) for v in data["rotate"]]
            if data.get("scale") is not None:
                target["scale"] = data["scale"]
            new_doc = cur
        elif action == "move_light":
            idx = int(data["index"])
            lights = cur.setdefault("scene", {}).setdefault("lights", [])
            if not (0 <= idx < len(lights)):
                raise Agent3DError("E_OBJECT_NOT_FOUND", f"Unknown light index: {idx}")
            lamp = lights[idx]
            pos = list(data["at"] if data.get("at") is not None else lamp.get("at", [0.0, 0.0, 2.0]))
            fields = dict(data.get("fields") or {})
            for i, k in enumerate("xyz"):
                if k in fields:
                    pos[i] = float(fields.pop(k))
            lamp.update(fields)
            lamp["at"] = [float(v) for v in pos]
            new_doc = cur
        elif action == "camera":
            cur.setdefault("scene", {}).setdefault("camera", {}).update(data)
            new_doc = cur
        else:
            raise Agent3DError("E_UNKNOWN_OPERATION", f"Unsupported transaction action: {action!r}")

    # Validate eagerly so invalid operations never corrupt transaction state.
    solve(new_doc)
    _hybrid_meta(new_doc)
    return new_doc


class _NestedTransaction:
    """Nested transaction scope backed by an automatic savepoint on its parent."""

    def __init__(self, parent: "Transaction", name: str | None = None):
        self._parent = parent
        self._name = name or f"__nested_{len(parent._savepoints) + 1}_{time.time_ns()}"
        self._closed = False
        self._rolled_back = False
        parent.savepoint(self._name)

    def __enter__(self) -> "_NestedTransaction":
        return self

    def __exit__(self, exc_type, _exc, _tb) -> None:
        if not self._closed:
            if exc_type is not None:
                self.rollback()
            else:
                self._parent._drop_savepoint(self._name)
                self._closed = True

    def rollback(self) -> dict[str, Any]:
        if self._closed:
            raise TransactionError("Nested transaction is already closed")
        res = self._parent.rollback_to(self._name)
        self._parent._drop_savepoint(self._name)
        self._closed = True
        self._rolled_back = True
        return res

    def commit(self) -> dict[str, Any]:
        if self._closed:
            raise TransactionError("Nested transaction is already closed")
        self._parent._drop_savepoint(self._name)
        self._closed = True
        return {"nested_committed": True, "savepoint": self._name, "operations": len(self._parent._active_ops())}

    def __getattr__(self, item: str) -> Any:
        if self._closed:
            raise TransactionError("Nested transaction is already closed")
        return getattr(self._parent, item)


class Transaction:
    """Universal multi-step SDK transaction over an Agent3D Scene."""

    def __init__(
        self,
        scene: "Scene",
        *,
        name: str | None = None,
        dry_run: bool = False,
        auto_commit: bool = False,
        validate_on_commit: bool = True,
        expected: int | None = None,
    ) -> None:
        self.scene = scene
        self.name = _validate_safe_name(name, "draft name") if name is not None else None
        self.dry_run = bool(dry_run)
        self.auto_commit = bool(auto_commit) and not self.dry_run
        self.validate_on_commit = bool(validate_on_commit)
        hist = _read_history(scene.root)
        self.base_revision = len(hist)
        if expected is not None and expected != self.base_revision:
            raise StaleRevisionError(
                f"Expected revision {expected}, current revision is {self.base_revision}",
                details={"expected": expected, "current": self.base_revision},
            )
        self.base_doc: dict[str, Any] | None = deepcopy(hist[-1]["spec"]) if hist else None
        self.doc: dict[str, Any] | None = deepcopy(self.base_doc)
        self._ops: list[dict[str, Any]] = []
        self._cursor: int = 0  # number of active operations in self._ops
        self._next_op_id: int = 1
        self._savepoints: dict[str, dict[str, Any]] = {}
        self._base_dm_state: dict[str, Any] = deepcopy(scene.data_model.to_dict())
        self._dm_dirty: bool = False
        self._committed = False
        self._rolled_back = False

    def __enter__(self) -> "Transaction":
        return self

    def __exit__(self, exc_type, _exc, _tb) -> None:
        if self._committed or self._rolled_back:
            return
        if exc_type is not None:
            self.rollback()
            return
        if self.auto_commit and self.dirty:
            self.commit(validate=self.validate_on_commit)

    def _ensure_open(self) -> None:
        if self._committed:
            raise TransactionError("Transaction already committed")
        if self._rolled_back:
            raise TransactionError("Transaction already rolled back")

    def _active_ops(self) -> list[dict[str, Any]]:
        return self._ops[: self._cursor]

    @property
    def dirty(self) -> bool:
        return self.doc != self.base_doc or self._dm_dirty

    def status(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "base_revision": self.base_revision,
            "dry_run": self.dry_run,
            "dirty": self.dirty,
            "committed": self._committed,
            "rolled_back": self._rolled_back,
            "operations": self._cursor,
            "redo_available": len(self._ops) - self._cursor,
            "savepoints": sorted(k for k in self._savepoints if not k.startswith("__nested_")),
        }

    def operations(self) -> list[dict[str, Any]]:
        return [
            {"op_id": op["op_id"], "action": op["action"], "data": deepcopy(op["data"])}
            for op in self._active_ops()
        ]

    def _record(self, action: str, data: dict[str, Any]) -> dict[str, Any]:
        self._ensure_open()
        before = deepcopy(self.doc)
        after = _apply_doc_operation(self.scene.root, self.doc, action, data)
        op_id = self._next_op_id
        self._next_op_id += 1
        # Drop any redo tail when recording a new op
        if self._cursor < len(self._ops):
            self._ops = self._ops[: self._cursor]
        self._ops.append(
            {
                "op_id": op_id,
                "action": action,
                "data": deepcopy(data),
                "before": before,
                "after": deepcopy(after),
            }
        )
        self._cursor = len(self._ops)
        self.doc = after
        return {"op_id": op_id, "action": action, "dirty": self.dirty}

    # --- Nested Transactions & Savepoints ---

    def transaction(self, name: str | None = None) -> _NestedTransaction:
        self._ensure_open()
        return _NestedTransaction(self, name=name)

    def savepoint(self, name: str) -> str:
        self._ensure_open()
        if not name.startswith("__nested_"):
            _validate_safe_name(name, "savepoint name")
        self._savepoints[name] = {
            "cursor": self._cursor,
            "ops": deepcopy(self._ops[: self._cursor]),
            "doc": deepcopy(self.doc),
            "dm_state": deepcopy(self.scene.data_model.to_dict()),
            "dm_dirty": self._dm_dirty,
        }
        return name

    def savepoints(self) -> list[str]:
        return sorted(k for k in self._savepoints if not k.startswith("__nested_"))

    def _drop_savepoint(self, name: str) -> None:
        self._savepoints.pop(name, None)

    def rollback_to(self, name: str) -> dict[str, Any]:
        self._ensure_open()
        snap = self._savepoints.get(name)
        if snap is None:
            raise TransactionError(f"Savepoint not found: {name!r}", code="E_SAVEPOINT_NOT_FOUND")
        self._ops = deepcopy(snap["ops"])
        self._cursor = snap["cursor"]
        self.doc = deepcopy(snap["doc"])
        if "dm_state" in snap:
            from agent3d.scene_data import SceneDataModel

            self.scene._data_models[self.scene._active_scene_name] = SceneDataModel.from_dict(deepcopy(snap["dm_state"]))
            self._dm_dirty = bool(snap.get("dm_dirty", False))
        return {"rolled_back_to": name, "operations": self._cursor, "dirty": self.dirty}

    # --- Undo / Redo / Partial Revert ---

    def undo(self) -> dict[str, Any]:
        self._ensure_open()
        if self._cursor == 0:
            raise TransactionError("Nothing to undo", code="E_NOTHING_TO_UNDO")
        self._cursor -= 1
        op = self._ops[self._cursor]
        self.doc = deepcopy(op["before"])
        return {"undone": op["op_id"], "action": op["action"], "operations": self._cursor, "redo_available": len(self._ops) - self._cursor}

    def redo(self) -> dict[str, Any]:
        self._ensure_open()
        if self._cursor >= len(self._ops):
            raise TransactionError("Nothing to redo", code="E_NOTHING_TO_UNDO")
        op = self._ops[self._cursor]
        self.doc = deepcopy(op["after"])
        self._cursor += 1
        return {"redone": op["op_id"], "action": op["action"], "operations": self._cursor, "redo_available": len(self._ops) - self._cursor}

    def revert_operation(self, op_id: int) -> dict[str, Any]:
        """Selectively revert a single earlier operation by replaying remaining operations."""
        self._ensure_open()
        active = self._active_ops()
        idx = next((i for i, op in enumerate(active) if op["op_id"] == op_id), None)
        if idx is None:
            raise TransactionError(f"Operation {op_id} not found in active transaction", code="E_INVALID_ARGUMENT")
        remaining = [op for i, op in enumerate(active) if i != idx]
        replayed_doc = deepcopy(self.base_doc)
        new_ops: list[dict[str, Any]] = []
        try:
            for op in remaining:
                before = deepcopy(replayed_doc)
                after = _apply_doc_operation(self.scene.root, replayed_doc, op["action"], op["data"])
                new_ops.append(
                    {
                        "op_id": op["op_id"],
                        "action": op["action"],
                        "data": deepcopy(op["data"]),
                        "before": before,
                        "after": deepcopy(after),
                    }
                )
                replayed_doc = after
        except Exception as exc:
            raise TransactionError(
                f"Cannot selectively revert operation {op_id}: subsequent operation failed ({exc})",
                details={"op_id": op_id, "cause": str(exc)},
            ) from exc
        self._ops = new_ops
        self._cursor = len(new_ops)
        self.doc = replayed_doc
        return {"reverted_op_id": op_id, "remaining_operations": self._cursor, "dirty": self.dirty}

    def rollback(self) -> dict[str, Any]:
        from agent3d.scene_data import SceneDataModel

        self._ensure_open()
        self.doc = deepcopy(self.base_doc)
        self._ops.clear()
        self._cursor = 0
        self._savepoints.clear()
        self.scene._data_models[self.scene._active_scene_name] = SceneDataModel.from_dict(deepcopy(self._base_dm_state))
        self._dm_dirty = False
        self._rolled_back = True
        return {"rolled_back": True, "base_revision": self.base_revision}

    # --- All SDK Write Operations inside Transaction ---

    def apply(self, doc: dict[str, Any]) -> dict[str, Any]:
        return self._record("apply", doc)

    def set_params(self, **params: Any) -> dict[str, Any]:
        return self._record("set", params)

    def patch(self, updates: dict[str, Any]) -> dict[str, Any]:
        return self._record("patch", updates)

    def add_asset(self, asset: str, id: str | None = None, at: list[float] | None = None, rotate: list[float] | None = None, scale: float | list[float] | None = None, material: dict[str, Any] | None = None, color: str | None = None, metallic: float | None = None, group: str | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {"asset": asset}
        for k, v in (("id", id), ("at", at), ("rotate", rotate), ("scale", scale), ("material", material), ("color", color), ("metallic", metallic), ("group", group)):
            if v is not None:
                payload[k] = v
        return self._record("add_asset", payload)

    def import_mesh(self, path: str | Path, id: str | None = None, at: list[float] | None = None, rotate: list[float] | None = None, scale: float | list[float] | None = None, material: dict[str, Any] | None = None, color: str | None = None, metallic: float | None = None, group: str | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {"path": str(path)}
        for k, v in (("id", id), ("at", at), ("rotate", rotate), ("scale", scale), ("material", material), ("color", color), ("metallic", metallic), ("group", group)):
            if v is not None:
                payload[k] = v
        return self._record("import_mesh", payload)

    def generate_mesh(self, prompt: str, provider: str = "auto", fmt: str = "obj", id: str | None = None, at: list[float] | None = None, rotate: list[float] | None = None, scale: float | list[float] | None = None, material: dict[str, Any] | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {"prompt": prompt, "provider": provider, "format": fmt}
        for k, v in (("id", id), ("at", at), ("rotate", rotate), ("scale", scale), ("material", material)):
            if v is not None:
                payload[k] = v
        return self._record("generate_mesh", payload)

    def set_material(self, obj_id: str, preset: str | None = None, **fields: Any) -> dict[str, Any]:
        payload: dict[str, Any] = {"id": obj_id, **fields}
        if preset is not None:
            payload["preset"] = preset
        return self._record("material", payload)

    def set_lighting(self, scene_preset: str) -> dict[str, Any]:
        return self._record("material", {"scene_preset": scene_preset})

    def region(self, data: dict[str, Any]) -> dict[str, Any]:
        return self._record("region", data)

    def animate(self, data: dict[str, Any]) -> dict[str, Any]:
        return self._record("animate", data)

    def mesh_op(self, data: dict[str, Any]) -> dict[str, Any]:
        return self._record("mesh_op", data)

    def sculpt(self, obj_id: str, brush: str, **options: Any) -> dict[str, Any]:
        payload = {"op": "sculpt", "id": obj_id, "brush": brush, **options}
        return self._record("mesh_op", payload)

    def skin_rig(self, obj_id: str, **options: Any) -> dict[str, Any]:
        payload = {"op": "skin_rig", "id": obj_id, **options}
        return self._record("mesh_op", payload)

    def modifier(self, name: str, key: str, **options: Any) -> dict[str, Any]:
        return self._record("modifier", dict(options, id=name, key=key))

    def shader_nodes(self, name: str, graph: dict[str, Any] | None) -> dict[str, Any]:
        return self._record("shader_nodes", {"id": name, "graph": graph})

    def geo_nodes(self, id: str, **options: Any) -> dict[str, Any]:
        return self._record("geo_nodes", dict(options, id=id))

    def annotate(self, name: str, role: str, tags: list[str] | tuple[str, ...] = ()) -> dict[str, Any]:
        return self._record("annotate", {"name": name, "role": role, "tags": list(tags)})

    def move(self, name: str, *, at: list[float] | None = None, delta: list[float] | None = None, rotate: list[float] | None = None, scale: float | list[float] | None = None) -> dict[str, Any]:
        return self._record("move", {"name": name, "at": at, "delta": delta, "rotate": rotate, "scale": scale})

    def move_light(self, index: int, at: list[float] | None = None, **fields: Any) -> dict[str, Any]:
        return self._record("move_light", {"index": index, "at": at, "fields": fields})

    def camera(self, **fields: Any) -> dict[str, Any]:
        return self._record("camera", fields)

    # --- Full SDK Data Model, BMesh, Animation & Rigging Access inside Transaction ---

    @property
    def objects(self):
        self._dm_dirty = True
        return self.scene.data_model.objects

    @property
    def meshes(self):
        self._dm_dirty = True
        return self.scene.data_model.meshes

    @property
    def materials(self):
        self._dm_dirty = True
        return self.scene.data_model.materials

    @property
    def lights(self):
        self._dm_dirty = True
        return self.scene.data_model.lights

    @property
    def cameras(self):
        self._dm_dirty = True
        return self.scene.data_model.cameras

    @property
    def collections(self):
        self._dm_dirty = True
        return self.scene.data_model.collections

    @property
    def armatures(self):
        self._dm_dirty = True
        return self.scene.data_model.armatures

    @property
    def animation(self):
        self._dm_dirty = True
        return self.scene.data_model.animation

    def frame(self, frame_number: float | None = None) -> float:
        self._ensure_open()
        if frame_number is not None:
            self._dm_dirty = True
        return self.scene.frame(frame_number)

    def create_armature(self, name: str = "Armature", *, preset: str | None = None, size: float = 1.0):
        from agent3d.rigging_v2 import Armature
        from agent3d.scene_data import ArmatureData

        self._ensure_open()
        arm = Armature(name=name)
        if preset is not None:
            arm.apply_preset(preset, size=size)
        self.scene.data_model.armatures.add(ArmatureData(name, armature=arm))
        self._dm_dirty = True
        return arm

    def edit_mesh(self, obj_id: str):
        from contextlib import contextmanager
        from agent3d.scene_data import MeshData

        self._ensure_open()
        self._dm_dirty = True
        dm_obj = self.scene.data_model.objects.get(obj_id)
        if dm_obj is not None and isinstance(dm_obj.data, MeshData) and dm_obj.data.bmesh is not None:
            @contextmanager
            def _dm_mesh_ctx():
                yield dm_obj.data.bmesh
                dm_obj._notify_graph("GEOMETRY", "edit_mesh")

            return _dm_mesh_ctx()
        return self.scene.edit_mesh(obj_id)

    def select(self, *args: Any, **kwargs: Any):
        self._ensure_open()
        return self.scene.select(*args, **kwargs)

    def evaluate(self, *args: Any, **kwargs: Any):
        self._ensure_open()
        return self.scene.evaluate(*args, **kwargs)

    def runtime_shader(self, *args: Any, **kwargs: Any):
        self._ensure_open()
        return self.scene.runtime_shader(*args, **kwargs)

    def geo_graph(self, *args: Any, **kwargs: Any):
        self._ensure_open()
        return self.scene.geo_graph(*args, **kwargs)

    @property
    def physics(self):
        self._ensure_open()
        return self.scene.physics

    @property
    def assets(self):
        self._ensure_open()
        return self.scene.assets

    @property
    def compositor(self):
        self._ensure_open()
        return self.scene.compositor

    def export_file(self, path: str | Path, *, fmt: str | None = None, **options: Any) -> dict[str, Any]:
        self._ensure_open()
        return self.scene.export_file(path, fmt=fmt, **options)

    def import_file(self, path: str | Path, *, fmt: str | None = None, load_into_model: bool = True, **options: Any):
        self._ensure_open()
        self._dm_dirty = True
        return self.scene.import_file(path, fmt=fmt, load_into_model=load_into_model, **options)

    def publish_data_model(self) -> dict[str, Any]:
        """Stage evaluated SceneDataModel (with animations) into this transaction."""
        self._ensure_open()
        self._dm_dirty = True
        doc = self.scene._build_data_model_publish_doc()
        return self.apply(doc)

    # --- Persistence, Validation & Atomic Commit ---

    def save_draft(self, name: str | None = None) -> dict[str, Any]:
        self._ensure_open()
        draft_name = _validate_safe_name(name or self.name or "default", "draft name")
        self.name = draft_name
        payload = {
            "version": 1,
            "name": draft_name,
            "saved_at": time.time(),
            "base_revision": self.base_revision,
            "base_doc": self.base_doc,
            "doc": self.doc,
            "ops": self._ops,
            "cursor": self._cursor,
            "next_op_id": self._next_op_id,
            "savepoints": {k: v for k, v in self._savepoints.items() if not k.startswith("__nested_")},
        }
        dest = _drafts_dir(self.scene.root) / f"{draft_name}.json"
        with file_lock(self.scene.root / ".lock"):
            _atomic_write_json(dest, payload)
        return {"draft": draft_name, "path": str(dest), "base_revision": self.base_revision, "operations": self._cursor}

    def validate(self) -> dict[str, Any]:
        """Validate the staged document without committing to disk."""
        errors: list[str] = []
        warnings: list[str] = []
        nodes: dict[str, Any] = {}
        if self.doc is None:
            if not self._dm_dirty:
                errors.append("Transaction has no scene document (call apply() first).")
        else:
            try:
                nodes = solve(self.doc)
                _hybrid_meta(self.doc)
            except Exception as exc:
                errors.append(str(exc))
        diff = diff_specs(self.base_doc or {}, self.doc or {}) if self.doc is not None else {}
        return {
            "ok": len(errors) == 0,
            "dry_run": self.dry_run,
            "base_revision": self.base_revision,
            "operations": self._cursor,
            "object_count": len(nodes),
            "diff": diff,
            "errors": errors,
            "warnings": warnings,
        }

    def commit(self, *, validate: bool | None = None, sidecars: dict[str, Any] | None = None) -> dict[str, Any]:
        self._ensure_open()
        do_validate = self.validate_on_commit if validate is None else bool(validate)
        report = self.validate() if do_validate else {"ok": True}
        if not report["ok"]:
            raise Agent3DError(
                "E_VALIDATION_FAILED",
                f"Transaction validation failed: {'; '.join(report['errors'])}",
                details={"report": report},
            )
        if self.dry_run:
            return {
                "dry_run": True,
                "committed": False,
                "base_revision": self.base_revision,
                "operations": self._cursor,
                "validation": report,
            }
        if self.doc is None and self._dm_dirty:
            self.scene.save_data_model()
            self._committed = True
            self._dm_dirty = False
            self._base_dm_state = deepcopy(self.scene.data_model.to_dict())
            return {"committed": True, "revision": self.base_revision, "data_model_saved": True}
        if self.doc is None:
            raise TransactionError("Cannot commit empty transaction without scene document")
        if not self.dirty:
            self._committed = True
            return {"committed": False, "noop": True, "revision": self.base_revision}
        if self._dm_dirty:
            self.scene.save_data_model()
        action = "apply" if self.base_revision == 0 else "session"
        result = execute_scene(
            self.scene.root,
            action,
            deepcopy(self.doc),
            self.base_revision,
            engine=self.scene._engine,
            actor=self.scene.actor,
            sidecars=sidecars,
        )
        self._committed = True
        self._dm_dirty = False
        self._base_dm_state = deepcopy(self.scene.data_model.to_dict())
        self.base_revision = result["revision"]
        self.base_doc = deepcopy(self.doc)
        _sync_current_branch_head(self.scene.root, result["revision"])
        return {"committed": True, **result}


def load_draft(scene: "Scene", name: str = "default", *, dry_run: bool = False) -> Transaction:
    """Restore a disk-persisted draft into a live Transaction (survives MCP restart)."""
    draft_name = _validate_safe_name(name, "draft name")
    path = _drafts_dir(scene.root) / f"{draft_name}.json"
    if not path.is_file():
        raise Agent3DError("E_DRAFT_NOT_FOUND", f"Draft not found: {draft_name!r}")
    data = json.loads(path.read_text(encoding="utf-8"))
    tx = Transaction(scene, name=draft_name, dry_run=dry_run)
    tx.base_revision = int(data["base_revision"])
    tx.base_doc = data.get("base_doc")
    tx.doc = data.get("doc")
    tx._ops = data.get("ops") or []
    tx._cursor = int(data.get("cursor", len(tx._ops)))
    tx._next_op_id = int(data.get("next_op_id", len(tx._ops) + 1))
    tx._savepoints = data.get("savepoints") or {}
    return tx


def list_drafts(root: Path) -> list[dict[str, Any]]:
    d = _drafts_dir(root)
    out = []
    for p in sorted(d.glob("*.json")):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            out.append(
                {
                    "name": data.get("name", p.stem),
                    "base_revision": data.get("base_revision", 0),
                    "operations": data.get("cursor", 0),
                    "saved_at": data.get("saved_at"),
                }
            )
        except Exception:
            continue
    return out


def delete_draft(root: Path, name: str) -> dict[str, Any]:
    draft_name = _validate_safe_name(name, "draft name")
    path = _drafts_dir(root) / f"{draft_name}.json"
    if not path.is_file():
        raise Agent3DError("E_DRAFT_NOT_FOUND", f"Draft not found: {draft_name!r}")
    path.unlink()
    return {"deleted": True, "name": draft_name}


# ---------------------------------------------------------------------------
# Revision Branching, Variant Comparison & 3-Way Object-Level Merge
# ---------------------------------------------------------------------------


def _load_branches(root: Path) -> dict[str, Any]:
    hist = _read_history(root)
    head_rev = len(hist)
    p = _branches_path(root)
    if p.is_file():
        data = json.loads(p.read_text(encoding="utf-8"))
    else:
        data = {"current": "main", "branches": {}}
    if "main" not in data["branches"]:
        data["branches"]["main"] = {"head": head_rev, "base": head_rev, "parent": None, "created_at": time.time()}
    elif data["current"] == "main" and head_rev > data["branches"]["main"]["head"]:
        data["branches"]["main"]["head"] = head_rev
    return data


def _sync_current_branch_head(root: Path, rev: int) -> None:
    p = _branches_path(root)
    if not p.is_file():
        return
    data = json.loads(p.read_text(encoding="utf-8"))
    cur = data.get("current", "main")
    if cur in data.get("branches", {}):
        data["branches"][cur]["head"] = rev
        _atomic_write_json(p, data)


def create_branch(scene: "Scene", name: str, *, from_rev: int | None = None, checkout: bool = False, overwrite: bool = False) -> dict[str, Any]:
    bname = _validate_safe_name(name, "branch name")
    hist = _read_history(scene.root)
    if not hist:
        raise Agent3DError("E_NO_PROJECT", "Cannot create branch on empty project")
    rev = len(hist) if from_rev is None else int(from_rev)
    if not (1 <= rev <= len(hist)):
        raise Agent3DError("E_INVALID_ARGUMENT", f"Invalid from_rev: {rev} (valid: 1..{len(hist)})")
    with file_lock(scene.root / ".lock"):
        data = _load_branches(scene.root)
        if bname in data["branches"] and not overwrite:
            raise Agent3DError("E_BRANCH_EXISTS", f"Branch already exists: {bname!r}")
        parent_branch = data.get("current", "main")
        data["branches"][bname] = {
            "head": rev,
            "base": rev,
            "parent": parent_branch,
            "created_at": time.time(),
        }
        if checkout:
            data["current"] = bname
        _atomic_write_json(_branches_path(scene.root), data)
    restored = None
    if checkout and rev != len(hist):
        restored = scene.restore(rev)
        with file_lock(scene.root / ".lock"):
            data = _load_branches(scene.root)
            data["branches"][bname]["head"] = restored["revision"]
            _atomic_write_json(_branches_path(scene.root), data)
    return {
        "branch": bname,
        "head": data["branches"][bname]["head"],
        "base": rev,
        "current": data["current"],
        "restored": restored["revision"] if restored else None,
    }


def list_branches(scene: "Scene") -> dict[str, Any]:
    data = _load_branches(scene.root)
    return {"current": data["current"], "branches": deepcopy(data["branches"])}


def checkout_branch(scene: "Scene", name: str) -> dict[str, Any]:
    bname = _validate_safe_name(name, "branch name")
    hist = _read_history(scene.root)
    if not hist:
        raise Agent3DError("E_NO_PROJECT", "No project revisions exist")
    with file_lock(scene.root / ".lock"):
        data = _load_branches(scene.root)
        if bname not in data["branches"]:
            raise Agent3DError("E_BRANCH_NOT_FOUND", f"Branch not found: {bname!r}")
        target_head = int(data["branches"][bname]["head"])
        data["current"] = bname
        _atomic_write_json(_branches_path(scene.root), data)
    if target_head != len(hist):
        res = scene.restore(target_head)
        with file_lock(scene.root / ".lock"):
            data = _load_branches(scene.root)
            data["branches"][bname]["head"] = res["revision"]
            _atomic_write_json(_branches_path(scene.root), data)
        return {"branch": bname, "revision": res["revision"], "restored_from": target_head}
    return {"branch": bname, "revision": target_head, "restored_from": None}


def diff_specs(doc_a: dict[str, Any], doc_b: dict[str, Any]) -> dict[str, Any]:
    """Compare two scene specifications across objects, imports, params, modifiers, shaders, and scene settings."""
    sections = ("objects", "imports", "params", "modifiers", "shader_nodes", "geo_nodes", "semantics")
    diff: dict[str, Any] = {}
    for sec in sections:
        a_map = doc_a.get(sec) or {}
        b_map = doc_b.get(sec) or {}
        if not isinstance(a_map, dict) or not isinstance(b_map, dict):
            if a_map != b_map:
                diff[sec] = {"changed": True}
            continue
        added = sorted(set(b_map) - set(a_map))
        removed = sorted(set(a_map) - set(b_map))
        modified = sorted(k for k in (set(a_map) & set(b_map)) if a_map[k] != b_map[k])
        if added or removed or modified:
            diff[sec] = {"added": added, "removed": removed, "modified": modified}
    if (doc_a.get("scene") or {}) != (doc_b.get("scene") or {}):
        diff["scene"] = {"changed": True}
    if (doc_a.get("blender_ops") or []) != (doc_b.get("blender_ops") or []):
        diff["mesh_ops"] = {"changed": True}
    return diff


def diff_revisions(scene: "Scene", rev_a: int, rev_b: int) -> dict[str, Any]:
    hist = _read_history(scene.root)
    if not (1 <= rev_a <= len(hist)) or not (1 <= rev_b <= len(hist)):
        raise Agent3DError("E_INVALID_ARGUMENT", f"Revisions must be in 1..{len(hist)}")
    return {
        "rev_a": rev_a,
        "rev_b": rev_b,
        "diff": diff_specs(hist[rev_a - 1]["spec"], hist[rev_b - 1]["spec"]),
    }


def compare_branches(scene: "Scene", branch_a: str, branch_b: str) -> dict[str, Any]:
    data = _load_branches(scene.root)
    for b in (branch_a, branch_b):
        if b not in data["branches"]:
            raise Agent3DError("E_BRANCH_NOT_FOUND", f"Branch not found: {b!r}")
    ra = int(data["branches"][branch_a]["head"])
    rb = int(data["branches"][branch_b]["head"])
    res = diff_revisions(scene, ra, rb)
    return {"branch_a": branch_a, "branch_b": branch_b, **res}


def merge_branch(
    scene: "Scene",
    source_branch: str,
    *,
    strategy: str = "fail",
    resolutions: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Perform a 3-way object-level merge from source_branch into the current branch."""
    if strategy not in ("fail", "ours", "theirs"):
        raise Agent3DError("E_INVALID_ARGUMENT", f"Invalid merge strategy: {strategy!r} (expected 'fail', 'ours', or 'theirs')")
    bname = _validate_safe_name(source_branch, "branch name")
    hist = _read_history(scene.root)
    if not hist:
        raise Agent3DError("E_NO_PROJECT", "No project revisions exist")
    data = _load_branches(scene.root)
    if bname not in data["branches"]:
        raise Agent3DError("E_BRANCH_NOT_FOUND", f"Branch not found: {bname!r}")
    current_branch = data["current"]
    if bname == current_branch:
        raise Agent3DError("E_INVALID_ARGUMENT", f"Cannot merge branch {bname!r} into itself")

    src_info = data["branches"][bname]
    cur_info = data["branches"][current_branch]
    base_rev = int(src_info.get("base", 1))
    ours_rev = int(cur_info["head"])
    theirs_rev = int(src_info["head"])

    base_doc = deepcopy(hist[base_rev - 1]["spec"])
    ours_doc = deepcopy(hist[ours_rev - 1]["spec"])
    theirs_doc = deepcopy(hist[theirs_rev - 1]["spec"])
    merged = deepcopy(ours_doc)
    res_map = resolutions or {}

    conflicts: list[dict[str, Any]] = []
    merged_keys: list[str] = []

    for section in ("objects", "imports", "params", "modifiers", "shader_nodes", "geo_nodes", "semantics"):
        b_map = base_doc.get(section) or {}
        o_map = ours_doc.get(section) or {}
        t_map = theirs_doc.get(section) or {}
        if not isinstance(o_map, dict) or not isinstance(t_map, dict):
            continue
        out_map = deepcopy(o_map)
        all_keys = sorted(set(b_map) | set(o_map) | set(t_map))
        for k in all_keys:
            bv = b_map.get(k)
            ov = o_map.get(k)
            tv = t_map.get(k)
            if ov == tv:
                continue
            if ov == bv:
                # Only theirs changed
                if k in t_map:
                    out_map[k] = deepcopy(tv)
                else:
                    out_map.pop(k, None)
                merged_keys.append(f"{section}.{k}")
            elif tv == bv:
                # Only ours changed — keep ours
                continue
            else:
                # Both changed differently -> conflict!
                fq = f"{section}.{k}"
                choice = res_map.get(fq) or strategy
                if choice == "fail":
                    conflicts.append(
                        {
                            "key": fq,
                            "section": section,
                            "item": k,
                            "base": bv,
                            "ours": ov,
                            "theirs": tv,
                        }
                    )
                elif choice == "theirs":
                    if k in t_map:
                        out_map[k] = deepcopy(tv)
                    else:
                        out_map.pop(k, None)
                    merged_keys.append(fq)
                elif choice == "ours":
                    continue
                else:
                    raise Agent3DError("E_INVALID_ARGUMENT", f"Invalid resolution for {fq}: {choice!r}")
        if out_map:
            merged[section] = out_map
        elif section in merged and section != "objects":
            merged.pop(section, None)

    if conflicts:
        raise MergeConflictError(
            f"Merge conflict between '{current_branch}' and '{bname}' on {len(conflicts)} item(s): {[c['key'] for c in conflicts]}",
            conflicts=conflicts,
        )

    result = scene.apply(merged)
    _sync_current_branch_head(scene.root, result["revision"])
    return {
        "merged": True,
        "source": bname,
        "target": current_branch,
        "base_revision": base_rev,
        "revision": result["revision"],
        "merged_keys": merged_keys,
        "conflicts_resolved": len(res_map),
    }
