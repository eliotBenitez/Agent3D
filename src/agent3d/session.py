"""Optimistic, in-memory Agent3D editing sessions."""

import json
import tempfile
from copy import deepcopy
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from agent3d.assembly import execute_scene, has_hybrid, run_mesh_stage, solve
from agent3d.desk import require, sha
from agent3d.diagnostics import Diagnostics
from agent3d.materials import apply_material_op
from agent3d.mesh_io import build_mat_dict, merge_imported_material
from agent3d.spatial import SIDES, Spatial, load_parts, resolve_id, vector


def transform(node, item):
    matrix = np.eye(4)
    if "q" in node:
        matrix[:3, :3] = Rotation.from_quat(np.roll(node["q"], -1)).as_matrix()
    matrix[:3, :3] *= item.get("scale", node.get("size", 1))
    matrix[:3, 3] = node["center"]
    return matrix


def source_item(doc, name):
    return doc["objects"].get(name, doc.get("imports", {}).get(name, {}))


class Session(Spatial, Diagnostics):
    def __init__(self, root, engine, actor, expected=None):
        self.root = Path(root)
        self.engine = engine
        self.actor = actor
        self.closed = False
        self.gpu = None
        self.worker = None
        self.temp = tempfile.TemporaryDirectory()
        self.generation = 0
        self.last_frame = None
        self._previous = None
        self._undo_stack = []
        self._redo_stack = []
        self.reload(expected)

    def __enter__(self):
        self._check()
        return self

    def __exit__(self, *args):
        self.close()

    def _check(self):
        require(not self.closed, "Closed session")

    def close(self):
        if not self.closed:
            self._stop()
            self.temp.cleanup()
            self.last_frame = None
            self.simulation = None
            self.parts.clear()
            self.closed = True

    def _stop(self):
        if self.gpu:
            self.gpu.close()
            self.gpu = None
        if self.worker:
            self.worker.close()
            self.worker = None

    def _load(self, path, doc):
        parts = list(load_parts(path))
        require(parts, "No geometry")
        self._stop()
        self.simulation = None
        self.path = path
        self.parts = parts
        self.groups = {}
        for i, p in enumerate(parts):
            self.groups.setdefault(p.name, []).append(i)
        self.initial_mats = [deepcopy(p.mat) for p in parts]
        self.loaded_doc = deepcopy(doc)
        self._previous = None
        self.last_frame = None

    def reload(self, expected=None):
        self._check()
        history = json.loads((self.root / "assembly.json").read_text())
        require(history and expected in (None, len(history)), "Stale revision")
        entry = history[-1]
        path = (self.root / entry["file"]).resolve()
        require(path.parent == self.root and sha(path) == entry["sha256"], "Damaged revision")
        nodes = solve(entry["spec"])
        self._load(path, entry["spec"])
        self.base = len(history)
        self.original = entry["spec"]
        self.original_path = path
        self.doc = deepcopy(self.original)
        self.nodes = nodes
        self._undo_stack = []
        self._redo_stack = []
        self.generation += 1
        return self.status()

    @property
    def labels(self):
        return self.doc.get("semantics", {})

    def status(self):
        return {
            "revision": self.base,
            "generation": self.generation,
            "dirty": self.doc != self.original,
            "undo_available": len(self._undo_stack),
            "redo_available": len(self._redo_stack),
            "objects": len(self.groups),
            "triangles": sum(len(p.mesh.faces) for p in self.parts),
            "renderer_pid": self.worker.process.pid if self.worker else None,
            "gpu_pid": self.gpu.process.pid if self.gpu else None,
            "physics_step": self.simulation.step if self.simulation else None,
        }

    def select(self, name=None, **filters):
        return self.find(name, **filters).info()

    def annotate(self, name, role, tags=()):
        name = resolve_id(name)
        self._indices(name)
        doc = deepcopy(self.doc)
        doc.setdefault("semantics", {})[name] = {"role": role, "tags": list(tags)}
        self._edit(doc)
        return self.describe(name)

    def _edit(self, doc, *, _record_history=True):
        self._check()
        prev_doc = deepcopy(self.doc) if _record_history else None
        new = solve(doc)
        changed = [
            name
            for name in new
            if new[name] != self.nodes.get(name)
            or source_item(doc, name) != source_item(self.doc, name)
            or doc.get("semantics", {}).get(name) != self.labels.get(name)
        ]
        rebuild = set(new) != set(self.nodes) or any(
            new[k].get("code") != self.nodes.get(k, {}).get("code")
            or new[k].get("fur_expr") != self.nodes.get(k, {}).get("fur_expr")
            for k in changed
        )
        if doc.get("params") != self.doc.get("params") and (
            doc.get("geo_nodes") or doc.get("blender_ops")
        ):
            rebuild = True
        from .modeling import affected

        changed = affected(doc, self.doc, changed)
        for key in ("modifiers", "shader_nodes"):
            before, after = self.doc.get(key, {}), doc.get(key, {})
            if before != after or (after and doc.get("params") != self.doc.get("params")):
                rebuild = True
        for name, stack in doc.get("modifiers", {}).items():
            if name in changed and any(
                op.get("target") and op.get("enabled", True) for op in stack
            ):
                rebuild = True
        if rebuild:
            # Topology edits get a fresh GLB in a private staging directory.
            folder = Path(self.temp.name)
            path = folder / ("draft-1.glb" if self.path.name == "draft-0.glb" else "draft-0.glb")
            hybrid = has_hybrid(doc)
            base = folder / "base.glb" if hybrid else path
            bob = any(not item.get("imported") for item in new.values())
            if bob:
                self.engine.build(new, base, doc=doc)
            if hybrid:
                run_mesh_stage(self.root, doc, base if bob else None, path)
            self._load(path, doc)
        else:
            changes = []
            for name in changed:
                item = source_item(doc, name)
                old = source_item(self.doc, name)
                delta = transform(new[name], item) @ np.linalg.inv(transform(self.nodes[name], old))
                material = any(
                    item.get(k) != old.get(k) for k in ("color", "metallic", "material")
                ) or new[name].get("mat_expr") != self.nodes[name].get("mat_expr")
                for i in self._indices(name):
                    mat = None
                    if material and name not in doc.get("shader_nodes", {}):
                        if item == source_item(self.loaded_doc, name) and doc.get(
                            "params"
                        ) == self.loaded_doc.get("params"):
                            mat = deepcopy(self.initial_mats[i])
                        elif new[name].get("imported"):
                            mat = merge_imported_material(
                                name, item, {"material": self.initial_mats[i]}
                            )
                        else:
                            mat = build_mat_dict(name, item, doc.get("params"))
                    changes.append((i, delta, mat))
            for i, delta, mat in changes:
                if mat is not None:
                    self.parts[i].mat = mat
                if not np.allclose(delta, np.eye(4), rtol=0, atol=1e-12):
                    self.parts[i].move(delta)
        if self.simulation and any(
            new[k]["center"] != self.nodes[k]["center"] or new[k].get("q") != self.nodes[k].get("q")
            for k in changed
        ):
            # A different rest pose invalidates dynamical state.
            self._load(self.path, self.loaded_doc)
            self.doc = deepcopy(self.loaded_doc)
            self.nodes = solve(self.doc)
            return self._edit(doc)
        if _record_history and prev_doc is not None and prev_doc != doc:
            self._undo_stack.append(prev_doc)
            self._redo_stack.clear()
        self.doc, self.nodes = doc, new
        self.generation += 1
        self.last_frame = None
        return {"changed": changed, "rebuild": rebuild, "generation": self.generation}

    def undo(self):
        self._check()
        require(bool(self._undo_stack), "Nothing to undo")
        prev = self._undo_stack.pop()
        self._redo_stack.append(deepcopy(self.doc))
        return self._edit(prev, _record_history=False)

    def redo(self):
        self._check()
        require(bool(self._redo_stack), "Nothing to redo")
        nxt = self._redo_stack.pop()
        self._undo_stack.append(deepcopy(self.doc))
        return self._edit(nxt, _record_history=False)

    def save_draft(self, name="default"):
        from agent3d.transactions import _atomic_write_json, _drafts_dir, _validate_safe_name

        self._check()
        draft_name = _validate_safe_name(name, "draft name")
        dest = _drafts_dir(self.root) / f"session_{draft_name}.json"
        _atomic_write_json(
            dest,
            {
                "version": 1,
                "name": draft_name,
                "base_revision": self.base,
                "doc": self.doc,
                "undo_stack": self._undo_stack,
                "redo_stack": self._redo_stack,
            },
        )
        return {"draft": draft_name, "path": str(dest), "base_revision": self.base, "dirty": self.doc != self.original}

    def load_draft(self, name="default"):
        from agent3d.errors import Agent3DError
        from agent3d.transactions import _drafts_dir, _validate_safe_name

        self._check()
        draft_name = _validate_safe_name(name, "draft name")
        src = _drafts_dir(self.root) / f"session_{draft_name}.json"
        if not src.is_file():
            raise Agent3DError("E_DRAFT_NOT_FOUND", f"Session draft not found: {draft_name!r}")
        payload = json.loads(src.read_text(encoding="utf-8"))
        res = self._edit(payload["doc"], _record_history=False)
        self._undo_stack = payload.get("undo_stack") or []
        self._redo_stack = payload.get("redo_stack") or []
        return {"draft": draft_name, "loaded": True, **res}

    def patch(self, updates):
        from agent3d.transactions import _apply_doc_operation

        return self._edit(_apply_doc_operation(self.root, self.doc, "patch", updates))

    def add_asset(self, asset, **options):
        from agent3d.transactions import _apply_doc_operation

        return self._edit(_apply_doc_operation(self.root, self.doc, "add_asset", {"asset": asset, **options}))

    def mesh_op(self, data):
        from agent3d.transactions import _apply_doc_operation

        return self._edit(_apply_doc_operation(self.root, self.doc, "mesh_op", data))

    def geo_nodes(self, id, **options):
        from agent3d.transactions import _apply_doc_operation

        return self._edit(_apply_doc_operation(self.root, self.doc, "geo_nodes", {"id": id, **options}))

    def region(self, data):
        from agent3d.transactions import _apply_doc_operation

        return self._edit(_apply_doc_operation(self.root, self.doc, "region", data))

    def animate(self, data):
        from agent3d.transactions import _apply_doc_operation

        return self._edit(_apply_doc_operation(self.root, self.doc, "animate", data))

    def set_lighting(self, scene_preset):
        from agent3d.transactions import _apply_doc_operation

        return self._edit(_apply_doc_operation(self.root, self.doc, "material", {"scene_preset": scene_preset}))

    def recipes(self, name):
        name = resolve_id(name)
        self._indices(name)
        return deepcopy(
            {
                "modifiers": self.doc.get("modifiers", {}).get(name, []),
                "shader_nodes": self.doc.get("shader_nodes", {}).get(name),
            }
        )

    def modifier(self, name, key, **options):
        from .modeling import edit_recipe

        return self._edit(
            edit_recipe(self.doc, "modifier", dict(options, id=resolve_id(name), key=key))
        )

    def shader_nodes(self, name, graph):
        from .modeling import edit_recipe

        return self._edit(
            edit_recipe(self.doc, "shader_nodes", {"id": resolve_id(name), "graph": graph})
        )

    def set_params(self, **params):
        require(params and params.keys() <= self.doc.get("params", {}).keys(), "Unknown parameters")
        doc = deepcopy(self.doc)
        doc["params"].update(params)
        return self._edit(doc)

    def update_material(self, name, **fields):
        name = resolve_id(name)
        self._indices(name)
        require(
            fields
            and set(fields)
            <= {
                "color",
                "roughness",
                "metallic",
                "emissive",
                "emission",
                "ior",
                "transmission",
                "clearcoat",
                "coat_roughness",
                "aniso",
                "sheen",
                "subsurface",
                "subsurface_radius",
                "iridescence",
                "dispersion",
                "preset",
            },
            "Unsupported session material field",
        )
        return self._edit(apply_material_op(self.doc, {"id": name, **fields}))

    def move(self, name, *, at=None, delta=None, rotate=None, scale=None):
        name = resolve_id(name)
        self._indices(name)
        require(at is None or delta is None, "Choose at or delta")
        doc = deepcopy(self.doc)
        item = source_item(doc, name)
        require(item, "Generated geometry is controlled by its parameters")
        if at is not None or delta is not None:
            pos = (
                vector(at) if at is not None else vector(self.nodes[name]["center"]) + vector(delta)
            )
            if doc.get("mode") != "solid":
                require(
                    abs(pos[2] - self.nodes[name]["center"][2]) < 1e-6,
                    "Support graph determines height",
                )
                xy = pos[:2]
                if item.get("on"):
                    xy -= np.mean([self.nodes[p]["center"][:2] for p in item["on"]], axis=0)
                item["xy"] = xy.tolist()
            else:
                if item.get("parent"):
                    parent = self.nodes[item["parent"]]
                    pos = (
                        Rotation.from_quat(np.roll(parent["q"], -1))
                        .inv()
                        .apply(pos - parent["center"])
                    )
                item["at"] = pos.tolist()
        if rotate is not None:
            item["rotate"] = vector(rotate).tolist()
        if scale is not None:
            require(name in doc.get("imports", {}), "Use shape parameters for procedural objects")
            item["scale"] = scale
        return self._edit(doc)

    def move_light(self, index, at=None, **fields):
        doc = deepcopy(self.doc)
        lights = doc.get("scene", {}).get("lights", [])
        require(type(index) is int and 0 <= index < len(lights), "Unknown light index")
        lamp = lights[index]
        pos = vector(at if at is not None else lamp["at"])
        for i, k in enumerate("xyz"):
            if k in fields:
                pos[i] = fields.pop(k)
        lamp.update(fields, at=vector(pos).tolist())
        return self._edit(doc)

    def camera(self, **fields):
        doc = deepcopy(self.doc)
        doc.setdefault("scene", {}).setdefault("camera", {}).update(fields)
        return self._edit(doc)

    def place(self, name, on, near=None, margin=0, avoid_collisions=True, gap=0):
        name = resolve_id(name)
        if isinstance(on, dict):
            require(on["side"] == "top", "Placement needs an upward support")
            on = on["id"]
        on = resolve_id(on)
        require(name != on and gap >= 0 and margin >= 0, "Invalid placement")
        b = self._bounds(name)
        target = self._bounds(on)
        center = target.mean(axis=0)
        extent = (b[1] - b[0]) / 2
        room = (target[1] - target[0]) / 2 - extent - margin
        require(np.min(room[:2]) >= -1e-7, "Insufficient support area")
        if near:
            side = near["side"] if isinstance(near, dict) else near
            require(side in ("left", "right", "front", "back"), "Unknown edge")
            center += np.asarray(SIDES[side]) * room
        center[2] = target[1, 2] + 1
        hit = self.raycast(center, [0, 0, -1], only=on)
        require(hit is not None, "No support under proposed position")
        pos = np.asarray(hit["point"])
        pos[2] += extent[2] + gap
        snapshot = self.doc
        try:
            self.move(name, delta=pos - b.mean(axis=0))
            if avoid_collisions:
                bad = [
                    r for r in self.collisions(name) if r["relation"] in ("contained", "overlap")
                ]
                require(not bad, f"Placement blocked: {bad[:3]}")
        except Exception:
            self._edit(snapshot)
            raise
        return self.describe(name)

    def discard(self):
        self._check()
        self._load(self.original_path, self.original)
        self.doc = deepcopy(self.original)
        self.nodes = solve(self.doc)
        self._undo_stack.clear()
        self._redo_stack.clear()
        self.generation += 1
        return self.status()

    def commit(self):
        self._check()
        require(self.doc != self.original, "Nothing to commit")
        result = execute_scene(
            self.root, "session", deepcopy(self.doc), self.base, self.engine, self.actor
        )
        self.base = result["revision"]
        self.original = deepcopy(self.doc)
        self.original_path = self.root / result["file"]
        self._undo_stack.clear()
        self._redo_stack.clear()
        self.generation += 1
        return result

    def physics(
        self,
        steps=0,
        *,
        reset=False,
        grip=1.5,
        traction=1.2,
        gravity=9.81,
        drag=0,
        impulse=0,
        obstacle=None,
    ):
        """Keep the live factory solver resident and apply its poses to the draft only."""
        from agent3d.factory_physics import FactorySimulation, body_name

        self._check()
        require("line_pallet" in self.doc["objects"], "Expected the factory project")
        require(type(steps) is int and 0 <= steps <= 960, "Expected 0..960 physics steps")
        if self.simulation is None:
            self.simulation = FactorySimulation(self.doc)
            self.poses = self.simulation.poses()
        sim = self.simulation
        if reset:
            sim.reset(obstacle)
        sim.configure(grip, traction, gravity, drag)
        forces = (
            sim.advance(min(steps, sim.total - sim.step), impulse)
            if steps and sim.step < sim.total
            else {}
        )
        poses = sim.poses()
        for name, obj in self.doc["objects"].items():
            key = body_name(name) if obj.get("group") == "bot" else sim.drive_parts.get(name)
            if key not in poses or name not in self.groups:
                continue
            old, oldq = self.poses[key]
            new, newq = poses[key]
            delta = np.eye(4)
            delta[:3, :3] = (
                Rotation.from_quat(np.roll(newq, -1)) * Rotation.from_quat(np.roll(oldq, -1)).inv()
            ).as_matrix()
            delta[:3, 3] = new - delta[:3, :3] @ old
            if not np.allclose(delta, np.eye(4)):
                for i in self.groups[name]:
                    self.parts[i].move(delta)
        self.poses = poses
        self.last_frame = None
        self.generation += 1
        return {
            "step": sim.step,
            "total": sim.total,
            "hz": sim.hz,
            "forces": forces,
            "events": dict(sim.events),
            "stall": sim.stall,
            "drives": sim.drive_state(),
        }
