"""Incremental Dependency Graph with component dirty flags, modifier caching,
lazy geometry evaluation, parallel branch evaluation, time evaluation,
recalculation explanation, and cycle diagnostics.

Implements Section 4 (04.01 - 04.11).
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable

import numpy as np

from agent3d.bmesh import BMesh
from agent3d.errors import Agent3DError

if TYPE_CHECKING:
    from agent3d.scene_data import SceneDataModel, SceneObject

COMPONENTS = ("TRANSFORM", "GEOMETRY", "MATERIAL", "ANIMATION", "PHYSICS", "LIGHTING", "PARAMETERS")


@dataclass
class DependencyEdge:
    source_id: str
    source_prop: str
    target_id: str
    target_prop: str
    component: str = "PARAMETERS"
    kind: str = "property"  # property | parent | modifier | material | animation | physics
    expr: str | None = None
    fn: Callable[[Any], Any] | None = field(default=None, repr=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_id": self.source_id,
            "source_prop": self.source_prop,
            "target_id": self.target_id,
            "target_prop": self.target_prop,
            "component": self.component,
            "kind": self.kind,
            "expr": self.expr,
        }


class EvaluatedObject:
    """04.06 & 04.08: Lazy-evaluated view of a SceneObject (distinct from source SceneObject)."""

    def __init__(self, source: "SceneObject", dg: "DependencyGraph", *, time_sec: float = 0.0, quality: str = "final") -> None:
        self.source = source
        self._dg = dg
        self.time_sec = float(time_sec)
        self.quality = quality
        self.matrix_world: np.ndarray = source.matrix_world.copy()
        self._mesh_cache: BMesh | None = None
        self._bounds_cache: tuple[list[float], list[float]] | None = None

    @property
    def mesh(self) -> BMesh | None:
        """Lazily compute world-space mesh with cached modifier stack."""
        if self._mesh_cache is not None:
            return self._mesh_cache
        from agent3d.modifier_stack import EXTENDED_MODIFIER_TYPES, apply_single_modifier
        from agent3d.scene_data import MeshData

        md = self.source.data
        if not isinstance(md, MeshData) or md.bmesh is None:
            return None
        bm = BMesh.from_dict(md.bmesh.to_dict())
        # Apply modifiers with per-modifier cache (04.05)
        for idx, mod in enumerate(self.source.modifiers):
            if not mod.get("enabled", True):
                continue
            mod_key = f"{idx}:{mod.get('key', mod.get('type', 'mod'))}:{self.quality}"
            sig = hashlib.sha256(
                json.dumps({"mesh": bm.to_dict(), "mod": mod, "quality": self.quality}, sort_keys=True, default=str).encode("utf-8")
            ).hexdigest()
            cached = self._dg._modifier_cache.get((self.source.name, mod_key))
            if cached is not None and cached["sig"] == sig:
                bm = BMesh.from_dict(cached["bmesh"])
                self._dg._cache_hits += 1
            else:
                mtype = str(mod.get("type", "")).lower()
                if mtype in EXTENDED_MODIFIER_TYPES:
                    bm = apply_single_modifier(
                        bm,
                        mod,
                        model=self._dg._model,
                        quality=self.quality,
                        frame=self._dg._last_frame,
                    )
                else:
                    bm = _apply_bmesh_modifier(bm, mod)
                self._dg._modifier_cache[(self.source.name, mod_key)] = {"sig": sig, "bmesh": bm.to_dict()}
                self._dg._cache_misses += 1
        # Transform into world space
        mw = self.matrix_world
        for v in bm.verts:
            v.co = (mw @ np.array([v.co[0], v.co[1], v.co[2], 1.0]))[:3]
        bm.recalc_normals()
        self._mesh_cache = bm
        return bm

    @property
    def bounds(self) -> tuple[list[float], list[float]]:
        """World-space AABB [min_xyz, max_xyz], lazily evaluated."""
        if self._bounds_cache is not None:
            return self._bounds_cache
        bm = self.mesh
        if bm is not None and len(bm.verts) > 0:
            pts = np.array([v.co for v in bm.verts], dtype=np.float64)
            lo = [round(float(x), 6) for x in pts.min(axis=0)]
            hi = [round(float(x), 6) for x in pts.max(axis=0)]
        else:
            p = self.matrix_world[:3, 3]
            lo = [round(float(x), 6) for x in p]
            hi = [round(float(x), 6) for x in p]
        self._bounds_cache = (lo, hi)
        return self._bounds_cache


def _apply_bmesh_modifier(bm: BMesh, mod: dict[str, Any]) -> BMesh:
    """Apply supported BMesh-level modifier for incremental depsgraph evaluation."""
    mtype = str(mod.get("type", "")).lower()
    if mtype == "bevel":
        width = float(mod.get("width", 0.02))
        segs = int(mod.get("segments", 1))
        bm.bevel_edges(list(bm.edges), width=width, segments=segs)
    elif mtype == "scale":
        f = float(mod.get("factor", 1.0))
        for v in bm.verts:
            v.co = v.co * f
    elif mtype == "translate":
        d = np.asarray(mod.get("offset", [0.0, 0.0, 0.0]), dtype=np.float64)
        for v in bm.verts:
            v.co = v.co + d
    elif mtype == "poke":
        bm.poke_faces(list(bm.faces), offset=float(mod.get("offset", 0.0)))
    return bm


def _get_nested_attr(obj: Any, prop: str) -> Any:
    cur = obj
    for part in prop.split("."):
        if isinstance(cur, dict):
            cur = cur[part]
        elif hasattr(cur, part):
            cur = getattr(cur, part)
        elif hasattr(cur, "custom_properties") and part in cur.custom_properties:
            cur = cur.custom_properties[part]
        else:
            raise AttributeError(f"Property {prop!r} not found on {obj}")
    return cur


def _set_nested_attr(obj: Any, prop: str, value: Any) -> None:
    parts = prop.split(".")
    cur = obj
    for part in parts[:-1]:
        cur = getattr(cur, part)
    last = parts[-1]
    if hasattr(cur, last):
        setattr(cur, last, value)
    elif hasattr(cur, "custom_properties"):
        cur.custom_properties[last] = value
    else:
        raise AttributeError(f"Cannot set property {prop!r} on {obj}")


class DependencyGraph:
    """Directed dependency graph with incremental evaluation & diagnostics."""

    def __init__(self, model: "SceneDataModel") -> None:
        self._model = model
        self._edges: list[DependencyEdge] = []
        self._dirty: dict[str, set[str]] = defaultdict(set)
        self._reasons: dict[str, list[str]] = defaultdict(list)
        self._evaluated: dict[str, EvaluatedObject] = {}
        self._last_changed: list[str] = []
        self._last_time: float = 0.0
        self._last_frame: int = 0
        self._modifier_cache: dict[tuple[str, str], dict[str, Any]] = {}
        self._cache_hits: int = 0
        self._cache_misses: int = 0

    def link(
        self,
        source_id: str,
        source_prop: str,
        target_id: str,
        target_prop: str,
        *,
        component: str = "PARAMETERS",
        kind: str = "property",
        expr: str | None = None,
        fn: Callable[[Any], Any] | None = None,
    ) -> DependencyEdge:
        """04.01 & 04.02: Add a directed dependency between arbitrary object properties or subsystems."""
        if component not in COMPONENTS:
            raise Agent3DError("E_INVALID_ARGUMENT", f"Invalid component {component!r}; expected one of {COMPONENTS}")
        edge = DependencyEdge(
            source_id=source_id,
            source_prop=source_prop,
            target_id=target_id,
            target_prop=target_prop,
            component=component,
            kind=kind,
            expr=expr,
            fn=fn,
        )
        self._edges.append(edge)
        cycles = self.detect_cycles()
        if cycles:
            self._edges.pop()
            raise Agent3DError(
                "E_INVALID_ARGUMENT",
                f"Dependency cycle detected: {' -> '.join(cycles[0])}",
                details={"cycles": cycles},
            )
        self.mark_dirty(target_id, component, reason=f"linked from {source_id}.{source_prop}")
        return edge

    def dependencies(self, obj_id: str) -> dict[str, list[dict[str, Any]]]:
        """Return incoming (upstream) and outgoing (downstream) dependencies for ``obj_id``."""
        upstream = [e.to_dict() for e in self._edges if e.target_id == obj_id]
        downstream = [e.to_dict() for e in self._edges if e.source_id == obj_id]
        return {"object": obj_id, "upstream": upstream, "downstream": downstream}

    def mark_dirty(self, obj_id: str, component: str = "TRANSFORM", *, reason: str = "edited") -> None:
        """04.03: Mark a component dirty and propagate dirty flags downstream with explanations."""
        self._dirty[obj_id].add(component)
        if reason not in self._reasons[obj_id]:
            self._reasons[obj_id].append(reason)
        # Propagate downstream via BFS
        queue: deque[tuple[str, str]] = deque([(obj_id, reason)])
        visited = {obj_id}
        while queue:
            curr, src_reason = queue.popleft()
            for e in self._edges:
                if e.source_id == curr:
                    self._dirty[e.target_id].add(e.component)
                    r_msg = f"propagated from {curr} ({e.kind}: {e.source_prop}->{e.target_prop}) [{src_reason}]"
                    if r_msg not in self._reasons[e.target_id]:
                        self._reasons[e.target_id].append(r_msg)
                    if e.target_id not in visited:
                        visited.add(e.target_id)
                        queue.append((e.target_id, r_msg))

    def is_dirty(self, obj_id: str, component: str | None = None) -> bool:
        flags = self._dirty.get(obj_id, set())
        return bool(flags) if component is None else (component in flags)

    def detect_cycles(self) -> list[list[str]]:
        """04.11: Detect all directed cycles in the dependency graph."""
        adj: dict[str, list[str]] = defaultdict(list)
        nodes: set[str] = set()
        for e in self._edges:
            adj[e.source_id].append(e.target_id)
            nodes.add(e.source_id)
            nodes.add(e.target_id)
        color: dict[str, int] = {n: 0 for n in nodes}  # 0=white, 1=gray, 2=black
        path: list[str] = []
        cycles: list[list[str]] = []

        def _dfs(u: str) -> None:
            color[u] = 1
            path.append(u)
            for v in adj[u]:
                if color[v] == 1:
                    idx = path.index(v)
                    cycles.append(path[idx:] + [v])
                elif color[v] == 0:
                    _dfs(v)
            path.pop()
            color[u] = 2

        for n in sorted(nodes):
            if color[n] == 0:
                _dfs(n)
        return cycles

    def _topo_levels(self, target_nodes: set[str]) -> list[list[str]]:
        """Group target nodes into topological execution waves for parallel branch evaluation."""
        indeg: dict[str, int] = {n: 0 for n in target_nodes}
        adj: dict[str, list[str]] = defaultdict(list)
        for e in self._edges:
            if e.source_id in target_nodes and e.target_id in target_nodes:
                adj[e.source_id].append(e.target_id)
                indeg[e.target_id] += 1
        levels: list[list[str]] = []
        ready = sorted(n for n, d in indeg.items() if d == 0)
        while ready:
            levels.append(ready)
            nxt: list[str] = []
            for u in ready:
                for v in adj[u]:
                    indeg[v] -= 1
                    if indeg[v] == 0:
                        nxt.append(v)
            ready = sorted(nxt)
        return levels

    def evaluate(
        self,
        *,
        time_sec: float | None = None,
        frame: int | None = None,
        fps: int = 24,
        parallel: bool = False,
        max_workers: int = 4,
        quality: str = "final",
        physics_state: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """04.04, 04.07, 04.09: Incrementally evaluate only dirty/dependent objects (optionally in parallel)."""
        from agent3d.constraints import evaluate_constraints, evaluate_drivers
        from agent3d.plugins import fire_hook

        fire_hook("before_eval", {"model": self._model, "time_sec": time_sec, "frame": frame, "quality": quality})

        cycles = self.detect_cycles()
        if cycles:
            raise Agent3DError("E_INVALID_ARGUMENT", f"Dependency cycle: {' -> '.join(cycles[0])}", details={"cycles": cycles})

        t = float(time_sec) if time_sec is not None else (float(frame) / max(1, fps) if frame is not None else self._last_time)
        f_num = int(frame) if frame is not None else int(round(t * max(1, fps)))
        time_changed = abs(t - self._last_time) > 1e-9
        self._last_time = t
        self._last_frame = f_num

        if physics_state is not None:
            self._model.physics_state = dict(physics_state)

        driver_results: list[dict[str, Any]] = []
        if getattr(self._model, "drivers", None):
            driver_results = evaluate_drivers(
                self._model,
                self._model.drivers,
                time_sec=t,
                frame=f_num,
                fps=fps,
                physics_state=self._model.physics_state,
            )

        # Any object not yet evaluated or having time-based animation/actions is marked dirty
        for oid in self._model.objects:
            if oid not in self._evaluated:
                self._dirty[oid].add("TRANSFORM")
                self._reasons[oid].append("initial_evaluation")
            elif time_changed and any(e.kind == "animation" and e.target_id == oid for e in self._edges):
                self.mark_dirty(oid, "ANIMATION", reason=f"time={t:.4f}s")

        dirty_ids = {oid for oid, flags in self._dirty.items() if flags and oid in self._model.objects}
        levels = self._topo_levels(dirty_ids)
        evaluated_order: list[str] = []

        def _eval_one(oid: str) -> str:
            obj = self._model.objects[oid]
            # Apply incoming property/animation edges
            for e in self._edges:
                if e.target_id != oid:
                    continue
                if e.kind == "property" and e.source_id in self._model.objects:
                    src_obj = self._model.objects[e.source_id]
                    val = _get_nested_attr(src_obj, e.source_prop)
                    if e.fn is not None:
                        val = e.fn(val)
                    elif e.expr is not None:
                        val = eval(e.expr, {"__builtins__": {}}, {"x": val, "t": t})  # noqa: S307
                    _set_nested_attr(obj, e.target_prop, val)
                elif e.kind == "animation" and e.fn is not None:
                    val = e.fn(t)
                    _set_nested_attr(obj, e.target_prop, val)
            if getattr(obj, "constraints", None):
                evaluate_constraints(obj, self._model, obj.constraints)
            self._evaluated[oid] = EvaluatedObject(obj, self, time_sec=t, quality=quality)
            return oid

        for wave in levels:
            if parallel and len(wave) > 1:
                with ThreadPoolExecutor(max_workers=min(max_workers, len(wave))) as pool:
                    evaluated_order.extend(list(pool.map(_eval_one, wave)))
            else:
                for oid in wave:
                    evaluated_order.append(_eval_one(oid))

        self._last_changed = evaluated_order
        last_reasons = {oid: list(self._reasons.get(oid, ())) for oid in evaluated_order}
        for oid in evaluated_order:
            self._dirty[oid].clear()
        result = {
            "time_sec": t,
            "frame": f_num,
            "quality": quality,
            "evaluated": evaluated_order,
            "drivers": driver_results,
            "waves": len(levels),
            "parallel": parallel,
            "reasons": last_reasons,
            "modifier_cache_hits": self._cache_hits,
            "modifier_cache_misses": self._cache_misses,
        }
        fire_hook("after_eval", {"model": self._model, "result": result})
        return result

    def changed_objects(self) -> list[str]:
        return list(self._last_changed)

    def explain(self, obj_id: str) -> list[str]:
        """04.10: Explain why ``obj_id`` was (or will be) recalculated."""
        return list(self._reasons.get(obj_id, ()))

    def evaluated_object(self, obj_id: str) -> EvaluatedObject:
        if obj_id not in self._evaluated or self.is_dirty(obj_id):
            self.evaluate()
        if obj_id not in self._evaluated:
            raise Agent3DError("E_OBJECT_NOT_FOUND", f"Object not found in depsgraph: {obj_id!r}")
        return self._evaluated[obj_id]

    def to_dict(self) -> dict[str, Any]:
        return {"edges": [e.to_dict() for e in self._edges]}

    def load_dict(self, data: dict[str, Any]) -> None:
        self._edges.clear()
        for ed in data.get("edges") or []:
            self._edges.append(
                DependencyEdge(
                    source_id=ed["source_id"],
                    source_prop=ed["source_prop"],
                    target_id=ed["target_id"],
                    target_prop=ed["target_prop"],
                    component=ed.get("component", "PARAMETERS"),
                    kind=ed.get("kind", "property"),
                    expr=ed.get("expr"),
                )
            )
