"""Object Constraints and Drivers for Agent3D Scene Data Model.

Implements Section 5 (05.01 - 05.24):
- All 17 Object Constraints with influence blending and explicit evaluation order
- Safe AST math Driver evaluator supporting cross-object references, time,
  distance, physics state, and material/modifier parameter targets.
"""

from __future__ import annotations

import ast
import math
from copy import deepcopy
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.spatial.transform import Rotation

from agent3d.bmesh import _normalize
from agent3d.errors import Agent3DError

if TYPE_CHECKING:
    from agent3d.scene_data import SceneDataModel, SceneObject


CONSTRAINT_TYPES = (
    "copy_location",
    "copy_rotation",
    "copy_scale",
    "copy_transforms",
    "track_to",
    "damped_track",
    "locked_track",
    "child_of",
    "follow_path",
    "clamp_to",
    "limit_location",
    "limit_rotation",
    "limit_scale",
    "maintain_distance",
    "floor",
    "shrinkwrap",
    "transformation",
)


@dataclass
class ObjectConstraint:
    name: str
    type: str
    target: str | None = None
    influence: float = 1.0
    enabled: bool = True
    params: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.type = str(self.type).lower()
        if self.type not in CONSTRAINT_TYPES:
            raise Agent3DError("E_INVALID_ARGUMENT", f"Unknown constraint type: {self.type!r}")
        self.influence = max(0.0, min(1.0, float(self.influence)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "type": self.type,
            "target": self.target,
            "influence": self.influence,
            "enabled": self.enabled,
            "params": deepcopy(self.params),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ObjectConstraint":
        return cls(
            name=d["name"],
            type=d["type"],
            target=d.get("target"),
            influence=float(d.get("influence", 1.0)),
            enabled=bool(d.get("enabled", True)),
            params=deepcopy(d.get("params") or {}),
        )


def _lerp_vec(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    return a * (1.0 - t) + b * t


def _sample_polyline(points: list[list[float]], factor: float) -> tuple[np.ndarray, np.ndarray]:
    """Sample point and unit tangent along a polyline at normalized parameter factor in [0, 1]."""
    pts = [np.asarray(p, dtype=np.float64) for p in points]
    if len(pts) == 1:
        return pts[0], np.array([1.0, 0.0, 0.0])
    segs = [float(np.linalg.norm(pts[i + 1] - pts[i])) for i in range(len(pts) - 1)]
    total = sum(segs)
    if total < 1e-12:
        return pts[0], np.array([1.0, 0.0, 0.0])
    target_d = max(0.0, min(1.0, float(factor))) * total
    acc = 0.0
    for i, sl in enumerate(segs):
        if acc + sl >= target_d or i == len(segs) - 1:
            local_t = (target_d - acc) / max(sl, 1e-12)
            p = pts[i] + local_t * (pts[i + 1] - pts[i])
            tan = _normalize(pts[i + 1] - pts[i])
            return p, tan
        acc += sl
    return pts[-1], _normalize(pts[-1] - pts[-2])


def _closest_on_polyline(points: list[list[float]], query: np.ndarray) -> np.ndarray:
    pts = [np.asarray(p, dtype=np.float64) for p in points]
    if len(pts) == 1:
        return pts[0]
    best_p = pts[0]
    best_d = float("inf")
    for i in range(len(pts) - 1):
        a, b = pts[i], pts[i + 1]
        ab = b - a
        denom = float(np.dot(ab, ab))
        t = 0.0 if denom < 1e-12 else max(0.0, min(1.0, float(np.dot(query - a, ab) / denom)))
        cand = a + t * ab
        d = float(np.linalg.norm(query - cand))
        if d < best_d:
            best_d = d
            best_p = cand
    return best_p


def _curve_points(model: "SceneDataModel", target_name: str | None) -> list[list[float]]:
    if not target_name:
        return [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]
    curve = model.curves.get(target_name)
    if curve is not None and curve.splines:
        pts = curve.splines[0].get("points") or []
        if pts:
            return pts
    obj = model.objects.get(target_name)
    if obj is not None and obj.data_type == "curve" and obj.data_name:
        curve = model.curves.get(obj.data_name)
        if curve is not None and curve.splines:
            pts = curve.splines[0].get("points") or []
            if pts:
                return pts
    return [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]


def _look_rotation_euler(direction: np.ndarray, up_ref: np.ndarray = np.array([0.0, 0.0, 1.0])) -> np.ndarray:
    """Compute XYZ Euler degrees aligning object +Y forward toward ``direction``."""
    fwd = _normalize(direction)
    up = up_ref.copy()
    if abs(float(np.dot(fwd, up))) > 0.999:
        up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    right = _normalize(np.cross(fwd, up))
    true_up = np.cross(right, fwd)
    rot_m = np.column_stack([right, fwd, true_up])
    return Rotation.from_matrix(rot_m).as_euler("xyz", degrees=True)


def evaluate_constraints(obj: "SceneObject", model: "SceneDataModel", constraints: list[ObjectConstraint]) -> dict[str, list[float]]:
    """Evaluate an ordered list of ObjectConstraints on ``obj`` and apply resulting transform."""
    loc = obj.location.to_numpy()
    rot = obj.rotation.to_numpy()
    scl = obj.scale.to_numpy()

    for c in constraints:
        if not c.enabled or c.influence <= 0.0:
            continue
        inf = c.influence
        p = c.params
        tgt = model.objects.get(c.target) if c.target else None

        if c.type == "copy_location" and tgt is not None:
            t_loc = tgt.location.to_numpy()
            new_loc = loc.copy()
            for i, ax in enumerate("xyz"):
                if p.get(f"use_{ax}", True):
                    val = -t_loc[i] if p.get(f"invert_{ax}", False) else t_loc[i]
                    new_loc[i] = (loc[i] + val) if p.get("offset", False) else val
            loc = _lerp_vec(loc, new_loc, inf)

        elif c.type == "copy_rotation" and tgt is not None:
            t_rot = tgt.rotation.to_numpy()
            new_rot = rot.copy()
            for i, ax in enumerate("xyz"):
                if p.get(f"use_{ax}", True):
                    val = -t_rot[i] if p.get(f"invert_{ax}", False) else t_rot[i]
                    new_rot[i] = (rot[i] + val) if p.get("offset", False) else val
            rot = _lerp_vec(rot, new_rot, inf)

        elif c.type == "copy_scale" and tgt is not None:
            t_scl = tgt.scale.to_numpy()
            power = float(p.get("power", 1.0))
            new_scl = scl.copy()
            for i, ax in enumerate("xyz"):
                if p.get(f"use_{ax}", True):
                    val = abs(t_scl[i]) ** power
                    new_scl[i] = (scl[i] * val) if p.get("offset", False) else val
            scl = _lerp_vec(scl, new_scl, inf)

        elif c.type == "copy_transforms" and tgt is not None:
            loc = _lerp_vec(loc, tgt.location.to_numpy(), inf)
            rot = _lerp_vec(rot, tgt.rotation.to_numpy(), inf)
            scl = _lerp_vec(scl, tgt.scale.to_numpy(), inf)

        elif c.type in ("track_to", "damped_track") and tgt is not None:
            d = tgt.location.to_numpy() - loc
            if float(np.linalg.norm(d)) > 1e-9:
                target_euler = _look_rotation_euler(d)
                rot = _lerp_vec(rot, target_euler, inf)

        elif c.type == "locked_track" and tgt is not None:
            lock_ax = str(p.get("lock_axis", "Z")).upper()
            d = tgt.location.to_numpy() - loc
            new_rot = rot.copy()
            if lock_ax == "Z":
                yaw = math.degrees(math.atan2(d[1], d[0])) - 90.0
                new_rot[2] = yaw
            elif lock_ax == "X":
                pitch = math.degrees(math.atan2(d[2], d[1]))
                new_rot[0] = pitch
            else:
                roll = math.degrees(math.atan2(d[2], d[0]))
                new_rot[1] = roll
            rot = _lerp_vec(rot, new_rot, inf)

        elif c.type == "child_of" and tgt is not None:
            mw = tgt.matrix_world
            world_pt = (mw @ np.array([loc[0], loc[1], loc[2], 1.0]))[:3]
            loc = _lerp_vec(loc, world_pt, inf)
            rot = _lerp_vec(rot, rot + tgt.rotation.to_numpy(), inf)

        elif c.type == "follow_path":
            pts = _curve_points(model, c.target)
            pos, tan = _sample_polyline(pts, float(p.get("offset_factor", 0.0)))
            loc = _lerp_vec(loc, pos, inf)
            if p.get("follow_curve", False):
                rot = _lerp_vec(rot, _look_rotation_euler(tan), inf)

        elif c.type == "clamp_to":
            pts = _curve_points(model, c.target)
            closest = _closest_on_polyline(pts, loc)
            loc = _lerp_vec(loc, closest, inf)

        elif c.type == "limit_location":
            new_loc = loc.copy()
            for i, ax in enumerate("xyz"):
                if f"min_{ax}" in p:
                    new_loc[i] = max(new_loc[i], float(p[f"min_{ax}"]))
                if f"max_{ax}" in p:
                    new_loc[i] = min(new_loc[i], float(p[f"max_{ax}"]))
            loc = _lerp_vec(loc, new_loc, inf)

        elif c.type == "limit_rotation":
            new_rot = rot.copy()
            for i, ax in enumerate("xyz"):
                if f"min_{ax}" in p:
                    new_rot[i] = max(new_rot[i], float(p[f"min_{ax}"]))
                if f"max_{ax}" in p:
                    new_rot[i] = min(new_rot[i], float(p[f"max_{ax}"]))
            rot = _lerp_vec(rot, new_rot, inf)

        elif c.type == "limit_scale":
            new_scl = scl.copy()
            for i, ax in enumerate("xyz"):
                if f"min_{ax}" in p:
                    new_scl[i] = max(new_scl[i], float(p[f"min_{ax}"]))
                if f"max_{ax}" in p:
                    new_scl[i] = min(new_scl[i], float(p[f"max_{ax}"]))
            scl = _lerp_vec(scl, new_scl, inf)

        elif c.type == "maintain_distance" and tgt is not None:
            t_loc = tgt.location.to_numpy()
            dist_req = float(p.get("distance", 1.0))
            mode = str(p.get("mode", "on_surface")).lower()
            vec = loc - t_loc
            cur_d = float(np.linalg.norm(vec))
            u = _normalize(vec) if cur_d > 1e-9 else np.array([1.0, 0.0, 0.0])
            new_loc = loc.copy()
            if mode == "on_surface" or (mode == "inside" and cur_d > dist_req) or (mode == "outside" and cur_d < dist_req):
                new_loc = t_loc + u * dist_req
            loc = _lerp_vec(loc, new_loc, inf)

        elif c.type == "floor":
            floor_z = float(tgt.location.z) if tgt is not None else float(p.get("floor_z", 0.0))
            offset = float(p.get("offset", 0.0))
            side = str(p.get("floor_location", "Z_MIN")).upper()
            new_loc = loc.copy()
            if side == "Z_MIN":
                new_loc[2] = max(new_loc[2], floor_z + offset)
            elif side == "Z_MAX":
                new_loc[2] = min(new_loc[2], floor_z + offset)
            loc = _lerp_vec(loc, new_loc, inf)

        elif c.type == "shrinkwrap" and tgt is not None:
            ev = tgt.evaluated()
            if ev.mesh is not None and len(ev.mesh.verts) > 0:
                pts = np.array([v.co for v in ev.mesh.verts], dtype=np.float64)
                dists = np.linalg.norm(pts - loc, axis=1)
                idx = int(np.argmin(dists))
                surf_pt = pts[idx]
                offset = float(p.get("offset", 0.0))
                nrm = _normalize(ev.mesh.verts[idx].normal)
                loc = _lerp_vec(loc, surf_pt + nrm * offset, inf)

        elif c.type == "transformation" and tgt is not None:
            src_ch = str(p.get("from_channel", "location")).lower()
            dst_ch = str(p.get("to_channel", "location")).lower()
            src_ax = int({"x": 0, "y": 1, "z": 2}.get(str(p.get("from_axis", "x")).lower(), 0))
            dst_ax = int({"x": 0, "y": 1, "z": 2}.get(str(p.get("to_axis", "x")).lower(), 0))
            fmin, fmax = float(p.get("from_min", 0.0)), float(p.get("from_max", 1.0))
            tmin, tmax = float(p.get("to_min", 0.0)), float(p.get("to_max", 1.0))
            src_vec = getattr(tgt, src_ch).to_numpy()
            sval = float(src_vec[src_ax])
            ratio = (sval - fmin) / max(fmax - fmin, 1e-12)
            if not p.get("extrapolate", False):
                ratio = max(0.0, min(1.0, ratio))
            mapped = tmin + ratio * (tmax - tmin)
            if dst_ch == "location":
                new_v = loc.copy()
                new_v[dst_ax] = mapped
                loc = _lerp_vec(loc, new_v, inf)
            elif dst_ch == "rotation":
                new_v = rot.copy()
                new_v[dst_ax] = mapped
                rot = _lerp_vec(rot, new_v, inf)
            elif dst_ch == "scale":
                new_v = scl.copy()
                new_v[dst_ax] = mapped
                scl = _lerp_vec(scl, new_v, inf)

    # Write directly to underlying vectors so depsgraph evaluation doesn't re-dirty itself
    obj.location._v[:] = loc.tolist()
    obj.rotation._v[:] = rot.tolist()
    obj.scale._v[:] = scl.tolist()
    return {"location": loc.tolist(), "rotation": rot.tolist(), "scale": scl.tolist()}


# ---------------------------------------------------------------------------
# Safe AST Driver Evaluator (05.19 - 05.24)
# ---------------------------------------------------------------------------

_SAFE_FUNCS: dict[str, Any] = {
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "asin": math.asin,
    "acos": math.acos,
    "atan": math.atan,
    "atan2": math.atan2,
    "sqrt": math.sqrt,
    "abs": abs,
    "min": min,
    "max": max,
    "pow": pow,
    "floor": math.floor,
    "ceil": math.ceil,
    "round": round,
    "radians": math.radians,
    "degrees": math.degrees,
    "clamp": lambda x, lo, hi: max(lo, min(hi, x)),
    "lerp": lambda a, b, t: a + (b - a) * t,
}

_SAFE_CONSTS: dict[str, float] = {"pi": math.pi, "e": math.e, "tau": math.tau}


def eval_driver_expression(expression: str, env: dict[str, Any]) -> float:
    """Safely evaluate a math driver expression via AST (zero arbitrary code execution)."""
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise Agent3DError("E_INVALID_ARGUMENT", f"Invalid driver syntax: {exc}") from exc

    def _eval(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
                return float(node.value)
            if isinstance(node.value, str):
                return node.value
            raise Agent3DError("E_INVALID_ARGUMENT", f"Unsupported constant in driver: {node.value!r}")
        if isinstance(node, ast.Name):
            if node.id in env:
                return env[node.id]
            if node.id in _SAFE_CONSTS:
                return _SAFE_CONSTS[node.id]
            raise Agent3DError("E_INVALID_ARGUMENT", f"Unknown driver variable: {node.id!r}")
        if isinstance(node, ast.UnaryOp):
            v = _eval(node.operand)
            if isinstance(node.op, ast.USub):
                return -v
            if isinstance(node.op, ast.UAdd):
                return +v
            raise Agent3DError("E_INVALID_ARGUMENT", "Unsupported unary op in driver")
        if isinstance(node, ast.BinOp):
            a, b = _eval(node.left), _eval(node.right)
            if isinstance(node.op, ast.Add):
                return a + b
            if isinstance(node.op, ast.Sub):
                return a - b
            if isinstance(node.op, ast.Mult):
                return a * b
            if isinstance(node.op, ast.Div):
                return a / b
            if isinstance(node.op, ast.FloorDiv):
                return a // b
            if isinstance(node.op, ast.Mod):
                return a % b
            if isinstance(node.op, ast.Pow):
                return a**b
            raise Agent3DError("E_INVALID_ARGUMENT", "Unsupported binary op in driver")
        if isinstance(node, ast.Compare):
            left = _eval(node.left)
            for op, comp in zip(node.ops, node.comparators):
                right = _eval(comp)
                ok = (
                    (left < right) if isinstance(op, ast.Lt)
                    else (left <= right) if isinstance(op, ast.LtE)
                    else (left > right) if isinstance(op, ast.Gt)
                    else (left >= right) if isinstance(op, ast.GtE)
                    else (left == right) if isinstance(op, ast.Eq)
                    else (left != right) if isinstance(op, ast.NotEq)
                    else False
                )
                if not ok:
                    return 0.0
                left = right
            return 1.0
        if isinstance(node, ast.IfExp):
            return _eval(node.body) if _eval(node.test) else _eval(node.orelse)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            fn = env.get(node.func.id) if callable(env.get(node.func.id)) else _SAFE_FUNCS.get(node.func.id)
            if fn is None:
                raise Agent3DError("E_INVALID_ARGUMENT", f"Disallowed driver function: {node.func.id!r}")
            args = [_eval(a) for a in node.args]
            return fn(*args)
        raise Agent3DError("E_INVALID_ARGUMENT", f"Unsupported syntax in driver expression: {type(node).__name__}")

    return float(_eval(tree))


@dataclass
class PropertyDriver:
    """Driver binding a mathematical expression to any object, light, material, or modifier property."""

    target_type: str  # "object" | "light" | "material" | "modifier"
    target_name: str
    target_path: str  # e.g. "rotation.x", "energy", "roughness", "twist1.angle"
    expression: str
    variables: dict[str, Any] = field(default_factory=dict)
    enabled: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_type": self.target_type,
            "target_name": self.target_name,
            "target_path": self.target_path,
            "expression": self.expression,
            "variables": deepcopy(self.variables),
            "enabled": self.enabled,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "PropertyDriver":
        return cls(
            target_type=d["target_type"],
            target_name=d["target_name"],
            target_path=d["target_path"],
            expression=d["expression"],
            variables=deepcopy(d.get("variables") or {}),
            enabled=bool(d.get("enabled", True)),
        )


def _resolve_var(spec: Any, model: "SceneDataModel", physics_state: dict[str, Any]) -> float:
    if isinstance(spec, (int, float)):
        return float(spec)
    if isinstance(spec, dict):
        kind = spec.get("kind", "property")
        if kind == "distance":
            a = model.objects[spec["a"]].location.to_numpy()
            b = model.objects[spec["b"]].location.to_numpy()
            return float(np.linalg.norm(a - b))
        if kind == "physics":
            return float(physics_state.get(spec["key"], 0.0))
        if kind == "property":
            obj = model.objects[spec["object"]]
            cur: Any = obj
            for part in str(spec["path"]).split("."):
                if hasattr(cur, part):
                    cur = getattr(cur, part)
                elif hasattr(cur, "custom_properties") and part in cur.custom_properties:
                    cur = cur.custom_properties[part]
                else:
                    raise Agent3DError("E_INVALID_ARGUMENT", f"Driver source path {spec['path']!r} not found")
            return float(cur)
    return 0.0


def evaluate_drivers(
    model: "SceneDataModel",
    drivers: list[PropertyDriver],
    *,
    time_sec: float = 0.0,
    frame: int = 0,
    fps: int = 24,
    physics_state: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Evaluate all enabled drivers and write results to target objects/materials/lights/modifiers."""
    phys = physics_state if physics_state is not None else getattr(model, "physics_state", {})
    results: list[dict[str, Any]] = []

    def _dist_fn(a_name: str, b_name: str) -> float:
        pa = model.objects[a_name].location.to_numpy()
        pb = model.objects[b_name].location.to_numpy()
        return float(np.linalg.norm(pa - pb))

    for drv in drivers:
        if not drv.enabled:
            continue
        env: dict[str, Any] = {
            "t": float(time_sec),
            "time": float(time_sec),
            "frame": float(frame),
            "fps": float(fps),
            "dist": _dist_fn,
            **{k: float(v) for k, v in phys.items() if isinstance(v, (int, float))},
        }
        for vname, vspec in drv.variables.items():
            env[vname] = _resolve_var(vspec, model, phys)
        val = eval_driver_expression(drv.expression, env)

        if drv.target_type == "object":
            obj = model.objects[drv.target_name]
            parts = drv.target_path.split(".")
            if len(parts) == 2 and parts[0] in ("location", "rotation", "scale", "origin", "pivot"):
                setattr(getattr(obj, parts[0]), parts[1], val)
            elif hasattr(obj, drv.target_path):
                setattr(obj, drv.target_path, val)
            else:
                obj[drv.target_path] = val
        elif drv.target_type == "light":
            light = model.lights[drv.target_name]
            setattr(light, drv.target_path, val)
        elif drv.target_type == "material":
            mat = model.materials[drv.target_name]
            mat.fields[drv.target_path] = val
        elif drv.target_type == "modifier":
            obj = model.objects[drv.target_name]
            mod_key, _, param_name = drv.target_path.partition(".")
            for mod in obj.modifiers:
                if mod.get("key") == mod_key:
                    mod[param_name] = val
                    obj._notify_graph("GEOMETRY", f"driver:{mod_key}.{param_name}")
                    break
        results.append({"target": f"{drv.target_type}:{drv.target_name}.{drv.target_path}", "value": val})
    return results
