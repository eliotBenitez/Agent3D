"""Universal Physics World for Agent3D (Section 19: 19.01 - 19.32).

Pure-Python/NumPy/SciPy rigid-body & mechanism solver with zero Blender/Bob dependency:
- Rigid bodies, compound colliders, PCA convex decomposition
- Continuous Collision Detection (CCD) sub-stepping
- Collision groups & bitmasks
- Center of mass, analytical 3x3 inertia tensor, friction, restitution, sleeping
- Breakable joints & mechanisms: fixed, hinge, slider, ball_socket, piston, spring,
  generic_6dof, motor, gear, servo, PID controller
- Step, simulate, reset, snapshot, restore, bake, replay, contacts, forces/impulses
- Deterministic replay, commit to revision, animation & Geometry Nodes linking
"""

from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Iterable

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from agent3d.errors import Agent3DError

VALID_COLLIDER_KINDS = ("box", "sphere", "capsule", "plane", "convex_hull", "compound")
VALID_JOINT_KINDS = (
    "fixed",
    "hinge",
    "slider",
    "ball_socket",
    "piston",
    "spring",
    "generic_6dof",
    "motor",
    "gear",
    "servo",
    "pid",
)


def _norm_vec(v: Iterable[float], fallback: tuple[float, float, float] = (0.0, 0.0, 1.0)) -> np.ndarray:
    a = np.asarray(list(v), dtype=np.float64)
    n = float(np.linalg.norm(a))
    if n < 1e-12:
        return np.asarray(fallback, dtype=np.float64)
    return a / n


def _q_norm(q: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(q))
    if n < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return q / n


def _q_mul_wxyz(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], dtype=np.float64)


def _q_to_euler_xyz_deg(q_wxyz: np.ndarray) -> list[float]:
    w, x, y, z = _q_norm(q_wxyz)
    return [float(v) for v in Rotation.from_quat([x, y, z, w]).as_euler("xyz", degrees=True)]


def _q_from_euler_xyz_deg(euler_deg: Iterable[float]) -> np.ndarray:
    x, y, z, w = Rotation.from_euler("xyz", list(euler_deg), degrees=True).as_quat()
    return _q_norm(np.array([w, x, y, z], dtype=np.float64))


@dataclass
class CollisionFilter:
    """19.05: Collision group/mask bitfield."""

    group: int = 1
    mask: int = 0xFFFFFFFF

    def collides_with(self, other: "CollisionFilter") -> bool:
        return bool((self.group & other.mask) and (other.group & self.mask))

    def to_dict(self) -> dict[str, int]:
        return {"group": int(self.group), "mask": int(self.mask)}


@dataclass
class ColliderShape:
    """19.02: Primitive, convex hull, or compound collider shape."""

    kind: str = "box"
    half_extents: np.ndarray = field(default_factory=lambda: np.array([0.5, 0.5, 0.5], dtype=np.float64))
    radius: float = 0.5
    height: float = 1.0
    normal: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 1.0], dtype=np.float64))
    offset: float = 0.0
    hull_verts: np.ndarray | None = None
    children: list[tuple[np.ndarray, "ColliderShape"]] = field(default_factory=list)  # (local_offset, shape)

    def __post_init__(self) -> None:
        self.kind = str(self.kind).lower()
        if self.kind not in VALID_COLLIDER_KINDS:
            raise Agent3DError("E_INVALID_ARGUMENT", f"Unknown collider kind: {self.kind!r}")
        self.half_extents = np.asarray(self.half_extents, dtype=np.float64)
        self.normal = _norm_vec(self.normal)
        if self.hull_verts is not None:
            self.hull_verts = np.asarray(self.hull_verts, dtype=np.float64)

    def bounding_radius(self) -> float:
        if self.kind == "sphere":
            return float(self.radius)
        if self.kind == "box":
            return float(np.linalg.norm(self.half_extents))
        if self.kind == "capsule":
            return float(0.5 * self.height + self.radius)
        if self.kind == "plane":
            return float("inf")
        if self.kind == "convex_hull" and self.hull_verts is not None and len(self.hull_verts):
            return float(np.max(np.linalg.norm(self.hull_verts, axis=1)))
        if self.kind == "compound" and self.children:
            return max(float(np.linalg.norm(off)) + ch.bounding_radius() for off, ch in self.children)
        return 0.5

    def compute_inertia(self, mass: float) -> np.ndarray:
        """19.07: Analytical 3x3 inertia tensor for standard primitives and compound shapes."""
        m = max(1e-8, float(mass))
        if self.kind == "sphere":
            i_val = 0.4 * m * self.radius * self.radius
            return np.diag([i_val, i_val, i_val])
        if self.kind == "box":
            w, d, h = self.half_extents * 2.0
            return np.diag([
                m * (d * d + h * h) / 12.0,
                m * (w * w + h * h) / 12.0,
                m * (w * w + d * d) / 12.0,
            ])
        if self.kind == "capsule":
            r, h = self.radius, self.height
            ix = m * (3.0 * r * r + h * h) / 12.0
            iz = 0.5 * m * r * r
            return np.diag([ix, ix, iz])
        if self.kind == "compound" and self.children:
            per_m = m / len(self.children)
            total = np.zeros((3, 3), dtype=np.float64)
            for off, ch in self.children:
                r2 = float(np.dot(off, off))
                parallel = per_m * (r2 * np.eye(3) - np.outer(off, off))
                total += ch.compute_inertia(per_m) + parallel
            return total
        r = self.bounding_radius()
        r = 0.5 if not math.isfinite(r) else r
        i_val = 0.4 * m * r * r
        return np.diag([i_val, i_val, i_val])


def convex_decomposition(
    verts: Iterable[Iterable[float]],
    faces: Iterable[Iterable[int]] | None = None,
    *,
    max_parts: int = 8,
    min_verts_per_part: int = 4,
) -> list[dict[str, Any]]:
    """19.03: Hierarchical PCA-plane convex decomposition returning convex hull parts."""
    del faces  # reserved for future surface-concavity weighting
    arr = np.asarray(list(verts), dtype=np.float64)
    if len(arr) < 4:
        return [{"vertices": arr.tolist(), "faces": [], "center": np.mean(arr, axis=0).tolist() if len(arr) else [0, 0, 0]}]

    clusters: list[np.ndarray] = [arr]
    while len(clusters) < max(1, int(max_parts)):
        # Split the cluster with the largest variance along its principal axis
        best_i = -1
        best_var = -1.0
        best_axis = np.array([1.0, 0.0, 0.0])
        for ci, pts in enumerate(clusters):
            if len(pts) < max(8, min_verts_per_part * 2):
                continue
            centered = pts - np.mean(pts, axis=0)
            cov = (centered.T @ centered) / max(1, len(pts))
            eigvals, eigvecs = np.linalg.eigh(cov)
            top = float(eigvals[-1])
            if top > best_var:
                best_var = top
                best_i = ci
                best_axis = eigvecs[:, -1]
        if best_i < 0:
            break
        pts = clusters.pop(best_i)
        ctr = np.mean(pts, axis=0)
        proj = (pts - ctr) @ best_axis
        med = float(np.median(proj))
        left = pts[proj <= med]
        right = pts[proj > med]
        if len(left) < min_verts_per_part or len(right) < min_verts_per_part:
            clusters.append(pts)
            break
        clusters.append(left)
        clusters.append(right)

    parts: list[dict[str, Any]] = []
    for pts in clusters:
        try:
            hull = ConvexHull(pts)
            h_verts = pts[hull.vertices]
            remap = {int(old): idx for idx, old in enumerate(hull.vertices)}
            h_faces = [[remap[int(a)], remap[int(b)], remap[int(c)]] for a, b, c in hull.simplices]
        except Exception:
            h_verts = pts
            h_faces = []
        parts.append({
            "vertices": h_verts.tolist(),
            "faces": h_faces,
            "center": np.mean(h_verts, axis=0).tolist(),
        })
    return parts


@dataclass
class ContactPoint:
    """19.28, 19.29: Contact geometry and impulse readout."""

    body_a: str
    body_b: str
    position: list[float]
    normal: list[float]
    penetration: float
    normal_impulse: float = 0.0
    tangent_impulse: float = 0.0


@dataclass
class RigidBody:
    """19.01, 19.04 - 19.09: Rigid body physical state & properties."""

    name: str
    shape: ColliderShape
    mass: float = 1.0
    position: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    orientation: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64))
    angular_velocity: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    center_of_mass: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    inertia_tensor: np.ndarray | None = None
    friction: float = 0.5
    restitution: float = 0.2
    linear_damping: float = 0.02
    angular_damping: float = 0.04
    ccd: bool = False
    is_static: bool = False
    is_kinematic: bool = False
    sleeping: bool = False
    sleep_timer: float = 0.0
    collision_filter: CollisionFilter = field(default_factory=CollisionFilter)
    force_accum: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    torque_accum: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    last_force: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    last_impulse: float = 0.0

    def __post_init__(self) -> None:
        self.position = np.asarray(self.position, dtype=np.float64)
        self.velocity = np.asarray(self.velocity, dtype=np.float64)
        self.orientation = _q_norm(np.asarray(self.orientation, dtype=np.float64))
        self.angular_velocity = np.asarray(self.angular_velocity, dtype=np.float64)
        self.center_of_mass = np.asarray(self.center_of_mass, dtype=np.float64)
        if self.mass <= 0.0:
            self.is_static = True
            self.mass = 0.0
        if self.inertia_tensor is None:
            self.inertia_tensor = (
                np.zeros((3, 3), dtype=np.float64)
                if self.is_static
                else self.shape.compute_inertia(self.mass)
            )
        else:
            self.inertia_tensor = np.asarray(self.inertia_tensor, dtype=np.float64)

    @property
    def inv_mass(self) -> float:
        if self.is_static or self.is_kinematic or self.mass <= 0.0:
            return 0.0
        return 1.0 / self.mass

    @property
    def inv_inertia(self) -> np.ndarray:
        if self.is_static or self.is_kinematic or self.mass <= 0.0:
            return np.zeros((3, 3), dtype=np.float64)
        try:
            return np.linalg.inv(self.inertia_tensor)
        except np.linalg.LinAlgError:
            return np.zeros((3, 3), dtype=np.float64)

    def wake(self) -> None:
        self.sleeping = False
        self.sleep_timer = 0.0

    def world_com(self) -> np.ndarray:
        w, x, y, z = _q_norm(self.orientation)
        r = Rotation.from_quat([x, y, z, w]).as_matrix()
        return self.position + r @ self.center_of_mass

    def snapshot(self) -> dict[str, Any]:
        return {
            "position": self.position.tolist(),
            "velocity": self.velocity.tolist(),
            "orientation": self.orientation.tolist(),
            "angular_velocity": self.angular_velocity.tolist(),
            "sleeping": self.sleeping,
            "sleep_timer": self.sleep_timer,
            "last_impulse": self.last_impulse,
        }

    def restore(self, snap: dict[str, Any]) -> None:
        self.position = np.asarray(snap["position"], dtype=np.float64)
        self.velocity = np.asarray(snap["velocity"], dtype=np.float64)
        self.orientation = _q_norm(np.asarray(snap["orientation"], dtype=np.float64))
        self.angular_velocity = np.asarray(snap["angular_velocity"], dtype=np.float64)
        self.sleeping = bool(snap.get("sleeping", False))
        self.sleep_timer = float(snap.get("sleep_timer", 0.0))
        self.last_impulse = float(snap.get("last_impulse", 0.0))
        self.force_accum[:] = 0.0
        self.torque_accum[:] = 0.0


@dataclass
class PhysicsJoint:
    """19.10 - 19.21: Breakable constraints & mechanical joints."""

    name: str
    kind: str
    body_a: str
    body_b: str
    anchor: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    axis: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 1.0], dtype=np.float64))
    rest_length: float = 1.0
    stiffness: float = 100.0
    damping: float = 5.0
    target_velocity: float = 0.0
    target_angle: float = 0.0
    max_torque: float = 100.0
    gear_ratio: float = 1.0
    pid_gains: tuple[float, float, float] = (12.0, 0.5, 2.0)
    limits: dict[str, float] = field(default_factory=dict)
    break_force: float | None = None
    break_torque: float | None = None
    broken: bool = False
    applied_force: float = 0.0
    applied_torque: float = 0.0
    _pid_integral: float = 0.0
    _pid_prev_error: float = 0.0

    def __post_init__(self) -> None:
        self.kind = str(self.kind).lower()
        if self.kind not in VALID_JOINT_KINDS:
            raise Agent3DError("E_INVALID_ARGUMENT", f"Unknown joint kind: {self.kind!r}")
        self.anchor = np.asarray(self.anchor, dtype=np.float64)
        self.axis = _norm_vec(self.axis)

    def snapshot(self) -> dict[str, Any]:
        return {
            "broken": self.broken,
            "applied_force": self.applied_force,
            "applied_torque": self.applied_torque,
            "_pid_integral": self._pid_integral,
            "_pid_prev_error": self._pid_prev_error,
        }

    def restore(self, snap: dict[str, Any]) -> None:
        self.broken = bool(snap["broken"])
        self.applied_force = float(snap["applied_force"])
        self.applied_torque = float(snap["applied_torque"])
        self._pid_integral = float(snap["_pid_integral"])
        self._pid_prev_error = float(snap["_pid_prev_error"])


class PhysicsWorld:
    """Universal deterministic rigid-body & mechanism physics world (Section 19)."""

    def __init__(
        self,
        *,
        scene: Any = None,
        gravity: Iterable[float] = (0.0, 0.0, -9.81),
        timestep: float = 1.0 / 240.0,
        solver_iterations: int = 8,
        sleep_linear_threshold: float = 0.02,
        sleep_angular_threshold: float = 0.02,
        sleep_delay: float = 0.5,
    ) -> None:
        self.scene = scene
        self.gravity = np.asarray(list(gravity), dtype=np.float64)
        self.timestep = max(1e-5, float(timestep))
        self.solver_iterations = max(1, int(solver_iterations))
        self.sleep_linear_threshold = float(sleep_linear_threshold)
        self.sleep_angular_threshold = float(sleep_angular_threshold)
        self.sleep_delay = float(sleep_delay)
        self.bodies: dict[str, RigidBody] = {}
        self.joints: dict[str, PhysicsJoint] = {}
        self.contacts: list[ContactPoint] = []
        self.time: float = 0.0
        self.step_count: int = 0
        self._initial_snapshot: dict[str, Any] | None = None
        self._baked_frames: list[dict[str, Any]] = []
        self._linked_geo_graphs: list[tuple[Any, str]] = []
        self._joint_rest_offsets: dict[str, np.ndarray] = {}

    # --- Body & Collider builders ---

    def _infer_body_defaults(self, name: str) -> tuple[np.ndarray, ColliderShape]:
        pos = np.zeros(3, dtype=np.float64)
        shape = ColliderShape("box", half_extents=np.array([0.5, 0.5, 0.5]))
        if self.scene is not None and hasattr(self.scene, "data_model") and name in self.scene.data_model.objects:
            obj = self.scene.data_model.objects[name]
            pos = obj.location.to_numpy()
            sx, sy, sz = obj.scale.to_list()
            shape = ColliderShape("box", half_extents=np.array([max(0.05, abs(sx) * 0.5), max(0.05, abs(sy) * 0.5), max(0.05, abs(sz) * 0.5)]))
        return pos, shape

    def rigid_body(
        self,
        name: str,
        *,
        mass: float = 1.0,
        position: Iterable[float] | None = None,
        velocity: Iterable[float] = (0.0, 0.0, 0.0),
        shape: ColliderShape | None = None,
        center_of_mass: Iterable[float] = (0.0, 0.0, 0.0),
        inertia_tensor: Iterable[Iterable[float]] | None = None,
        friction: float = 0.5,
        restitution: float = 0.2,
        ccd: bool = False,
        collision_filter: CollisionFilter | None = None,
        is_kinematic: bool = False,
    ) -> RigidBody:
        def_pos, def_shape = self._infer_body_defaults(name)
        rb = RigidBody(
            name=name,
            shape=shape if shape is not None else def_shape,
            mass=float(mass),
            position=np.asarray(list(position), dtype=np.float64) if position is not None else def_pos,
            velocity=np.asarray(list(velocity), dtype=np.float64),
            center_of_mass=np.asarray(list(center_of_mass), dtype=np.float64),
            inertia_tensor=np.asarray(list(inertia_tensor), dtype=np.float64) if inertia_tensor is not None else None,
            friction=float(friction),
            restitution=float(restitution),
            ccd=bool(ccd),
            is_static=(float(mass) <= 0.0),
            is_kinematic=bool(is_kinematic),
            collision_filter=collision_filter if collision_filter is not None else CollisionFilter(),
        )
        self.bodies[name] = rb
        return rb

    def collider(
        self,
        name: str,
        *,
        shape: ColliderShape | None = None,
        position: Iterable[float] | None = None,
        normal: Iterable[float] = (0.0, 0.0, 1.0),
        offset: float = 0.0,
        friction: float = 0.6,
        restitution: float = 0.1,
        collision_filter: CollisionFilter | None = None,
    ) -> RigidBody:
        def_pos, _def_shape = self._infer_body_defaults(name)
        col_shape = shape if shape is not None else ColliderShape("plane", normal=normal, offset=float(offset))
        return self.rigid_body(
            name,
            mass=0.0,
            position=position if position is not None else def_pos,
            shape=col_shape,
            friction=friction,
            restitution=restitution,
            collision_filter=collision_filter,
        )

    # --- Joint & Mechanism builders (19.11 - 19.21) ---

    def _add_joint(
        self,
        kind: str,
        body_a: str,
        body_b: str,
        *,
        name: str | None = None,
        anchor: Iterable[float] | None = None,
        axis: Iterable[float] = (0.0, 0.0, 1.0),
        **kw: Any,
    ) -> PhysicsJoint:
        if body_a not in self.bodies:
            self.rigid_body(body_a, mass=1.0)
        if body_b not in self.bodies:
            self.collider(body_b)
        jname = name or f"{kind}_{body_a}_{body_b}_{len(self.joints)}"
        if anchor is None:
            anc = 0.5 * (self.bodies[body_a].position + self.bodies[body_b].position)
        else:
            anc = np.asarray(list(anchor), dtype=np.float64)
        j = PhysicsJoint(name=jname, kind=kind, body_a=body_a, body_b=body_b, anchor=anc, axis=np.asarray(list(axis), dtype=np.float64), **kw)
        self.joints[jname] = j
        self._joint_rest_offsets[jname] = (self.bodies[body_a].position - self.bodies[body_b].position).copy()
        return j

    def fixed(self, body_a: str, body_b: str, **kw: Any) -> PhysicsJoint:
        return self._add_joint("fixed", body_a, body_b, **kw)

    def hinge(self, body_a: str, body_b: str, *, axis: Iterable[float] = (0.0, 0.0, 1.0), **kw: Any) -> PhysicsJoint:
        return self._add_joint("hinge", body_a, body_b, axis=axis, **kw)

    def slider(self, body_a: str, body_b: str, *, axis: Iterable[float] = (1.0, 0.0, 0.0), **kw: Any) -> PhysicsJoint:
        return self._add_joint("slider", body_a, body_b, axis=axis, **kw)

    def ball_socket(self, body_a: str, body_b: str, **kw: Any) -> PhysicsJoint:
        return self._add_joint("ball_socket", body_a, body_b, **kw)

    def piston(self, body_a: str, body_b: str, *, axis: Iterable[float] = (0.0, 0.0, 1.0), **kw: Any) -> PhysicsJoint:
        return self._add_joint("piston", body_a, body_b, axis=axis, **kw)

    def spring(self, body_a: str, body_b: str, *, rest_length: float = 1.0, stiffness: float = 50.0, damping: float = 3.0, **kw: Any) -> PhysicsJoint:
        return self._add_joint("spring", body_a, body_b, rest_length=rest_length, stiffness=stiffness, damping=damping, **kw)

    def generic_6dof(self, body_a: str, body_b: str, *, limits: dict[str, float] | None = None, **kw: Any) -> PhysicsJoint:
        return self._add_joint("generic_6dof", body_a, body_b, limits=limits or {}, **kw)

    def motor(self, body_a: str, body_b: str, *, axis: Iterable[float] = (0.0, 0.0, 1.0), target_velocity: float = 2.0, max_torque: float = 50.0, **kw: Any) -> PhysicsJoint:
        return self._add_joint("motor", body_a, body_b, axis=axis, target_velocity=target_velocity, max_torque=max_torque, **kw)

    def gear(self, body_a: str, body_b: str, *, axis: Iterable[float] = (0.0, 0.0, 1.0), gear_ratio: float = 2.0, **kw: Any) -> PhysicsJoint:
        return self._add_joint("gear", body_a, body_b, axis=axis, gear_ratio=gear_ratio, **kw)

    def servo(self, body_a: str, body_b: str, *, axis: Iterable[float] = (0.0, 0.0, 1.0), target_angle: float = 1.0, max_torque: float = 80.0, **kw: Any) -> PhysicsJoint:
        return self._add_joint("servo", body_a, body_b, axis=axis, target_angle=target_angle, max_torque=max_torque, **kw)

    def pid(
        self,
        body_a: str,
        body_b: str,
        *,
        axis: Iterable[float] = (0.0, 0.0, 1.0),
        target_angle: float = 1.0,
        kp: float = 18.0,
        ki: float = 0.5,
        kd: float = 3.0,
        max_torque: float = 120.0,
        **kw: Any,
    ) -> PhysicsJoint:
        return self._add_joint("pid", body_a, body_b, axis=axis, target_angle=target_angle, pid_gains=(kp, ki, kd), max_torque=max_torque, **kw)

    # --- External forces & impulses (19.29) ---

    def apply_force(self, name: str, force: Iterable[float]) -> None:
        rb = self.bodies[name]
        rb.wake()
        rb.force_accum += np.asarray(list(force), dtype=np.float64)

    def apply_impulse(self, name: str, impulse: Iterable[float]) -> None:
        rb = self.bodies[name]
        if rb.inv_mass <= 0.0:
            return
        rb.wake()
        imp = np.asarray(list(impulse), dtype=np.float64)
        rb.velocity += imp * rb.inv_mass
        rb.last_impulse = float(np.linalg.norm(imp))

    def get_forces(self, name: str) -> dict[str, Any]:
        rb = self.bodies[name]
        return {
            "last_force": rb.last_force.tolist(),
            "last_impulse": rb.last_impulse,
            "joint_forces": {
                jn: {"force": j.applied_force, "torque": j.applied_torque, "broken": j.broken}
                for jn, j in self.joints.items()
                if j.body_a == name or j.body_b == name
            },
        }

    def get_contacts(self) -> list[ContactPoint]:
        return list(self.contacts)

    # --- Simulation stepping & solver ---

    def _effective_radius_along(self, shape: ColliderShape, normal: np.ndarray) -> float:
        if shape.kind == "sphere":
            return float(shape.radius)
        if shape.kind == "box":
            return float(np.sum(np.abs(normal) * shape.half_extents))
        if shape.kind == "capsule":
            return float(shape.radius + 0.5 * shape.height * abs(float(normal[2])))
        if shape.kind == "compound" and shape.children:
            return max(
                float(np.dot(off, normal)) + self._effective_radius_along(ch, normal)
                for off, ch in shape.children
            )
        r = shape.bounding_radius()
        return 0.5 if not math.isfinite(r) else r

    def _solve_collisions(self) -> None:
        self.contacts.clear()
        names = sorted(self.bodies.keys())
        n = len(names)
        for i in range(n):
            a = self.bodies[names[i]]
            for j in range(i + 1, n):
                b = self.bodies[names[j]]
                if a.inv_mass == 0.0 and b.inv_mass == 0.0:
                    continue
                if not a.collision_filter.collides_with(b.collision_filter):
                    continue
                if a.sleeping and b.sleeping:
                    continue

                # Plane vs dynamic body
                if b.shape.kind == "plane" and a.shape.kind != "plane":
                    self._resolve_plane(a, b)
                elif a.shape.kind == "plane" and b.shape.kind != "plane":
                    self._resolve_plane(b, a)
                elif a.shape.kind != "plane" and b.shape.kind != "plane":
                    self._resolve_pair(a, b)

    def _resolve_plane(self, body: RigidBody, plane: RigidBody) -> None:
        n = plane.shape.normal
        # Support offset from plane
        d = float(np.dot(body.position - plane.position, n)) - plane.shape.offset
        rad = self._effective_radius_along(body.shape, n)
        pen = rad - d
        if pen < -1e-6:
            return
        vn = float(np.dot(body.velocity, n))
        if vn < -0.05:
            body.wake()
        # Positional correction
        if pen > 0.0:
            body.position += n * pen
        j_n = 0.0
        j_t = 0.0
        if vn < 0.0:
            e = min(body.restitution, plane.restitution)
            # Zero restitution below resting threshold so resting objects settle cleanly
            if abs(vn) < 0.15:
                e = 0.0
            j_n = -(1.0 + e) * vn * body.mass
            body.velocity += (j_n * body.inv_mass) * n
            body.last_impulse = max(body.last_impulse, abs(j_n))
            # Coulomb friction using post-normal-impulse velocity
            vt = body.velocity - float(np.dot(body.velocity, n)) * n
            vt_len = float(np.linalg.norm(vt))
            if vt_len > 1e-8:
                mu = math.sqrt(max(0.0, body.friction * plane.friction))
                j_t = min(vt_len * body.mass, mu * abs(j_n))
                body.velocity -= (j_t * body.inv_mass) * (vt / vt_len)
        cp = body.position - n * rad
        self.contacts.append(ContactPoint(body.name, plane.name, cp.tolist(), n.tolist(), float(pen), float(j_n), float(j_t)))

    def _resolve_pair(self, a: RigidBody, b: RigidBody) -> None:
        delta = b.position - a.position
        dist = float(np.linalg.norm(delta))
        ra = a.shape.bounding_radius()
        rb = b.shape.bounding_radius()
        if dist >= ra + rb:
            return
        n = delta / dist if dist > 1e-8 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
        pen = (ra + rb) - dist
        inv_sum = a.inv_mass + b.inv_mass
        if inv_sum <= 0.0:
            return
        a.wake()
        b.wake()
        corr = n * (pen / inv_sum)
        a.position -= corr * a.inv_mass
        b.position += corr * b.inv_mass
        rv = b.velocity - a.velocity
        vn = float(np.dot(rv, n))
        j_n = 0.0
        if vn < 0.0:
            e = min(a.restitution, b.restitution)
            j_n = -(1.0 + e) * vn / inv_sum
            a.velocity -= (j_n * a.inv_mass) * n
            b.velocity += (j_n * b.inv_mass) * n
            a.last_impulse = max(a.last_impulse, abs(j_n))
            b.last_impulse = max(b.last_impulse, abs(j_n))
        cp = a.position + n * ra
        self.contacts.append(ContactPoint(a.name, b.name, cp.tolist(), n.tolist(), float(pen), float(j_n), 0.0))

    def _solve_joints(self, dt: float) -> None:
        for j in self.joints.values():
            if j.broken:
                continue
            a = self.bodies.get(j.body_a)
            b = self.bodies.get(j.body_b)
            if a is None or b is None:
                continue
            inv_sum = a.inv_mass + b.inv_mass
            if inv_sum <= 0.0:
                continue

            err = np.zeros(3, dtype=np.float64)
            force_mag = 0.0
            torque_mag = 0.0
            axis = j.axis

            if j.kind == "fixed":
                rest_off = self._joint_rest_offsets.get(j.name, np.zeros(3))
                err = (a.position - b.position) - rest_off
                force_mag = float(np.linalg.norm(err) / max(dt, 1e-6) / max(inv_sum, 1e-6))
                if j.break_force is not None and force_mag > j.break_force:
                    j.broken = True
                    j.applied_force = force_mag
                    continue
                a.position -= err * (a.inv_mass / inv_sum)
                b.position += err * (b.inv_mass / inv_sum)
                rv = a.velocity - b.velocity
                a.velocity -= rv * (a.inv_mass / inv_sum)
                b.velocity += rv * (b.inv_mass / inv_sum)
            elif j.kind == "ball_socket":
                dist_a = np.linalg.norm(a.position - j.anchor)
                rest_r = float(np.linalg.norm(self._joint_rest_offsets.get(j.name, np.zeros(3))))
                if rest_r > 1e-6 and dist_a > 1e-6:
                    dir_v = (a.position - j.anchor) / dist_a
                    d_err = dist_a - rest_r
                    force_mag = abs(d_err) / max(dt, 1e-6) / max(inv_sum, 1e-6)
                    if j.break_force is not None and force_mag > j.break_force:
                        j.broken = True
                        j.applied_force = force_mag
                        continue
                    a.position -= dir_v * d_err * (a.inv_mass / inv_sum)
                    rv_n = float(np.dot(a.velocity - b.velocity, dir_v))
                    a.velocity -= dir_v * rv_n * (a.inv_mass / inv_sum)
            elif j.kind == "spring":
                d = a.position - b.position
                dist = float(np.linalg.norm(d))
                if dist > 1e-8:
                    dir_v = d / dist
                    stretch = dist - j.rest_length
                    rv_n = float(np.dot(a.velocity - b.velocity, dir_v))
                    f_val = -j.stiffness * stretch - j.damping * rv_n
                    force_mag = abs(f_val)
                    if j.break_force is not None and force_mag > j.break_force:
                        j.broken = True
                        j.applied_force = force_mag
                        continue
                    f_vec = f_val * dir_v
                    a.velocity += f_vec * (a.inv_mass * dt)
                    b.velocity -= f_vec * (b.inv_mass * dt)
            elif j.kind in ("slider", "piston"):
                rest_off = self._joint_rest_offsets.get(j.name, np.zeros(3))
                rel = (a.position - b.position) - rest_off
                along = float(np.dot(rel, axis))
                perp = rel - along * axis
                a.position -= perp * (a.inv_mass / inv_sum)
                b.position += perp * (b.inv_mass / inv_sum)
                if j.kind == "piston" and abs(j.target_velocity) > 0.0:
                    cur_v = float(np.dot(a.velocity, axis))
                    a.velocity += (j.target_velocity - cur_v) * min(1.0, dt * 8.0) * axis
                if "min" in j.limits and along < j.limits["min"]:
                    a.position += (j.limits["min"] - along) * axis * (a.inv_mass / inv_sum)
                if "max" in j.limits and along > j.limits["max"]:
                    a.position += (j.limits["max"] - along) * axis * (a.inv_mass / inv_sum)
                force_mag = float(np.linalg.norm(perp) / max(dt, 1e-6))
            elif j.kind == "hinge":
                # Keep angular motion constrained around hinge axis
                ang_a = a.angular_velocity
                a.angular_velocity = axis * float(np.dot(ang_a, axis))
                torque_mag = float(np.linalg.norm(ang_a - a.angular_velocity))
            elif j.kind == "motor":
                cur_w = float(np.dot(a.angular_velocity, axis))
                dw = j.target_velocity - cur_w
                torque = max(-j.max_torque, min(j.max_torque, dw * 10.0))
                a.angular_velocity += axis * (torque * dt)
                torque_mag = abs(torque)
            elif j.kind == "gear":
                wa = float(np.dot(a.angular_velocity, axis))
                desired_wb = -wa * j.gear_ratio
                if b.inv_mass > 0.0:
                    b.angular_velocity = axis * desired_wb
                torque_mag = abs(desired_wb)
            elif j.kind in ("servo", "pid"):
                w, x, y, z = _q_norm(a.orientation)
                ang = float(np.dot(Rotation.from_quat([x, y, z, w]).as_rotvec(), axis))
                err_ang = j.target_angle - ang
                if j.kind == "pid":
                    kp, ki, kd = j.pid_gains
                    j._pid_integral += err_ang * dt
                    deriv = (err_ang - j._pid_prev_error) / max(dt, 1e-6)
                    j._pid_prev_error = err_ang
                    torque = kp * err_ang + ki * j._pid_integral + kd * deriv
                else:
                    cur_w = float(np.dot(a.angular_velocity, axis))
                    torque = 20.0 * err_ang - 4.0 * cur_w
                torque = max(-j.max_torque, min(j.max_torque, torque))
                a.angular_velocity += axis * (torque * dt)
                torque_mag = abs(torque)
            elif j.kind == "generic_6dof":
                rest_off = self._joint_rest_offsets.get(j.name, np.zeros(3))
                rel = (a.position - b.position) - rest_off
                for idx, ax in enumerate(("x", "y", "z")):
                    if f"min_{ax}" in j.limits and rel[idx] < j.limits[f"min_{ax}"]:
                        a.position[idx] += j.limits[f"min_{ax}"] - rel[idx]
                    if f"max_{ax}" in j.limits and rel[idx] > j.limits[f"max_{ax}"]:
                        a.position[idx] += j.limits[f"max_{ax}"] - rel[idx]

            j.applied_force = force_mag
            j.applied_torque = torque_mag
            if j.break_torque is not None and torque_mag > j.break_torque:
                j.broken = True

    def step(self, dt: float | None = None) -> dict[str, Any]:
        """19.22: Advance physics world by one deterministic timestep (with CCD sub-stepping)."""
        if self._initial_snapshot is None:
            self._initial_snapshot = self.snapshot()
        h = self.timestep if dt is None else max(1e-6, float(dt))

        # CCD sub-step calculation: keep per-substep travel <= 0.5 * min radius of CCD bodies
        substeps = 1
        for rb in self.bodies.values():
            if rb.ccd and rb.inv_mass > 0.0:
                speed = float(np.linalg.norm(rb.velocity))
                rad = max(0.02, rb.shape.bounding_radius())
                need = int(math.ceil((speed * h) / (0.5 * rad)))
                substeps = max(substeps, min(32, need))
        sub_dt = h / float(substeps)

        for _ in range(substeps):
            for rb in self.bodies.values():
                if rb.inv_mass <= 0.0 or rb.sleeping:
                    continue
                total_f = self.gravity * rb.mass + rb.force_accum
                rb.last_force = total_f.copy()
                rb.velocity += (total_f * rb.inv_mass) * sub_dt
                rb.velocity *= max(0.0, 1.0 - rb.linear_damping * sub_dt)
                rb.position += rb.velocity * sub_dt

                inv_i = rb.inv_inertia
                if np.any(rb.torque_accum):
                    rb.angular_velocity += (inv_i @ rb.torque_accum) * sub_dt
                rb.angular_velocity *= max(0.0, 1.0 - rb.angular_damping * sub_dt)
                omega = rb.angular_velocity
                dq = _q_mul_wxyz(np.array([0.0, omega[0], omega[1], omega[2]]), rb.orientation) * (0.5 * sub_dt)
                rb.orientation = _q_norm(rb.orientation + dq)

                rb.force_accum[:] = 0.0
                rb.torque_accum[:] = 0.0

            for _it in range(self.solver_iterations):
                self._solve_joints(sub_dt)
            self._solve_collisions()

            # Sleep check (19.09)
            for rb in self.bodies.values():
                if rb.inv_mass <= 0.0:
                    continue
                if float(np.linalg.norm(rb.velocity)) < self.sleep_linear_threshold and float(np.linalg.norm(rb.angular_velocity)) < self.sleep_angular_threshold:
                    rb.sleep_timer += sub_dt
                    if rb.sleep_timer >= self.sleep_delay:
                        rb.sleeping = True
                        rb.velocity[:] = 0.0
                        rb.angular_velocity[:] = 0.0
                else:
                    rb.sleep_timer = 0.0

        self.time += h
        self.step_count += 1
        return {"time": self.time, "step": self.step_count, "substeps": substeps, "contacts": len(self.contacts)}

    def simulate(self, *, seconds: float | None = None, steps: int | None = None, record_every: int = 0) -> dict[str, Any]:
        if steps is None:
            dur = 1.0 if seconds is None else max(0.0, float(seconds))
            steps = max(1, int(round(dur / self.timestep)))
        last = {}
        for si in range(int(steps)):
            last = self.step(self.timestep)
            if record_every > 0 and (si % record_every == 0 or si == int(steps) - 1):
                self._baked_frames.append(self.snapshot())
        return {**last, "simulated_steps": int(steps)}

    def reset(self) -> None:
        """19.23: Reset simulation back to initial snapshot."""
        if self._initial_snapshot is not None:
            self.restore(self._initial_snapshot)
        self._baked_frames.clear()

    def snapshot(self) -> dict[str, Any]:
        """19.24: Capture complete deterministic simulation state."""
        return {
            "time": self.time,
            "step_count": self.step_count,
            "bodies": {k: v.snapshot() for k, v in self.bodies.items()},
            "joints": {k: v.snapshot() for k, v in self.joints.items()},
        }

    def restore(self, snap: dict[str, Any]) -> None:
        """19.25: Restore complete deterministic simulation state."""
        self.time = float(snap["time"])
        self.step_count = int(snap["step_count"])
        for k, bsnap in snap["bodies"].items():
            if k in self.bodies:
                self.bodies[k].restore(bsnap)
        for k, jsnap in snap["joints"].items():
            if k in self.joints:
                self.joints[k].restore(jsnap)

    def bake(self, *, fps: int = 24, seconds: float | None = None) -> dict[str, Any]:
        """19.26: Bake simulated transforms into keyframes (and internal replay cache)."""
        if seconds is not None:
            self.reset()
            steps_per_frame = max(1, int(round((1.0 / max(1, fps)) / self.timestep)))
            total_frames = max(1, int(round(float(seconds) * fps)))
            self._baked_frames = [self.snapshot()]
            for _ in range(total_frames):
                for _ in range(steps_per_frame):
                    self.step(self.timestep)
                self._baked_frames.append(self.snapshot())
        elif not self._baked_frames:
            self._baked_frames = [self.snapshot()]

        if self.scene is not None and hasattr(self.scene, "data_model"):
            anim = self.scene.data_model.animation
            anim.fps = float(fps)
            for fi, snap in enumerate(self._baked_frames):
                for bname, bsnap in snap["bodies"].items():
                    px, py, pz = bsnap["position"]
                    anim.keyframe(f"object:{bname}", "location.x", px, frame=fi, interpolation="LINEAR")
                    anim.keyframe(f"object:{bname}", "location.y", py, frame=fi, interpolation="LINEAR")
                    anim.keyframe(f"object:{bname}", "location.z", pz, frame=fi, interpolation="LINEAR")
                    rx, ry, rz = _q_to_euler_xyz_deg(np.asarray(bsnap["orientation"], dtype=np.float64))
                    anim.keyframe(f"object:{bname}", "rotation.x", rx, frame=fi, interpolation="LINEAR")
                    anim.keyframe(f"object:{bname}", "rotation.y", ry, frame=fi, interpolation="LINEAR")
                    anim.keyframe(f"object:{bname}", "rotation.z", rz, frame=fi, interpolation="LINEAR")
        return {"frames": len(self._baked_frames), "fps": int(fps), "bodies": sorted(self.bodies.keys())}

    def replay(self, frame_index: int) -> dict[str, Any]:
        """19.27: Seek simulation state to a baked frame index."""
        if not self._baked_frames:
            raise Agent3DError("E_INVALID_ARGUMENT", "No baked frames available; call bake() first.")
        idx = max(0, min(len(self._baked_frames) - 1, int(frame_index)))
        self.restore(self._baked_frames[idx])
        self.sync_to_scene()
        return {"frame": idx, "time": self.time}

    def link_geo_graph(self, graph: Any, node_id: str) -> None:
        """19.32: Publish rigid-body positions into a Geometry Nodes 2.0 graph parameter."""
        self._linked_geo_graphs.append((graph, node_id))

    def sync_to_scene(self) -> None:
        if self.scene is None or not hasattr(self.scene, "data_model"):
            return
        dm = self.scene.data_model
        for bname, rb in self.bodies.items():
            if bname in dm.objects:
                obj = dm.objects[bname]
                obj.location.set(rb.position.tolist())
                obj.rotation.set(_q_to_euler_xyz_deg(rb.orientation))
        state = {k: v.position.tolist() for k, v in self.bodies.items()}
        dm.physics_state = state
        for graph, nid in self._linked_geo_graphs:
            if hasattr(graph, "update_node") and nid in getattr(graph, "nodes", {}):
                graph.update_node(nid, physics_positions=state)

    def commit(self, *, fps: int = 24) -> dict[str, Any]:
        """19.31: Bake simulation into Scene animation and publish a versioned GLB revision."""
        if self.scene is None:
            raise Agent3DError("E_INVALID_ARGUMENT", "PhysicsWorld is not attached to a Scene.")
        bake_info = self.bake(fps=fps)
        self.sync_to_scene()
        pub = self.scene.publish_data_model()
        return {"bake": bake_info, "publish": pub}


class PhysicsNamespace:
    """Facade exposed at ``scene.physics`` matching checklist syntax."""

    def __init__(self, scene: Any = None) -> None:
        self.scene = scene

    def create(
        self,
        *,
        gravity: Iterable[float] = (0.0, 0.0, -9.81),
        timestep: float = 1.0 / 240.0,
        solver_iterations: int = 8,
    ) -> PhysicsWorld:
        return PhysicsWorld(scene=self.scene, gravity=gravity, timestep=timestep, solver_iterations=solver_iterations)

    def soft_body(self, *args: Any, **kwargs: Any):
        from agent3d.soft_body import SoftBody

        return SoftBody(*args, **kwargs)

    def cloth(self, *args: Any, **kwargs: Any):
        from agent3d.soft_body import ClothSimulation

        return ClothSimulation(*args, **kwargs)

    def rope(self, *args: Any, **kwargs: Any):
        from agent3d.soft_body import RopeSimulation

        return RopeSimulation(*args, **kwargs)

    def cable(self, *args: Any, **kwargs: Any):
        from agent3d.soft_body import CableSimulation

        return CableSimulation(*args, **kwargs)
