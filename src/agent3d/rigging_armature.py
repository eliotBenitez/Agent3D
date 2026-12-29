"""Armature, Bones, Bendy Bones & Bone Constraints for Agent3D Rigging v2 (17.01 - 17.09)."""

from __future__ import annotations

import math
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Iterable, Iterator

import numpy as np
from scipy.spatial.transform import Rotation

from agent3d.errors import Agent3DError
from agent3d.rigging import (
    _q_from_euler_xyz_deg,
    _q_from_two_vecs,
    _q_mul,
    _q_norm,
    _q_slerp,
    _q_to_euler_xyz_deg,
    _v_norm,
    solve_fabrik,
    solve_two_bone_ik,
)

VALID_BONE_CONSTRAINTS = (
    "copy_location",
    "copy_rotation",
    "copy_scale",
    "copy_transforms",
    "limit_location",
    "limit_rotation",
    "limit_scale",
    "damped_track",
    "track_to",
    "locked_track",
    "ik",
    "spline_ik",
    "stretch_to",
    "floor",
    "child_of",
    "clamp_to",
)


def _mat4_trs(t: Iterable[float], q_wxyz: Iterable[float], s: Iterable[float] = (1.0, 1.0, 1.0)) -> np.ndarray:
    tv = np.asarray(list(t), dtype=np.float64)
    sv = np.asarray(list(s), dtype=np.float64)
    w, x, y, z = _q_norm(tuple(float(v) for v in q_wxyz))
    rmat = Rotation.from_quat([x, y, z, w]).as_matrix()
    m = np.eye(4, dtype=np.float64)
    m[:3, :3] = rmat @ np.diag(sv)
    m[:3, 3] = tv
    return m


def _mat4_to_quat_wxyz(m: np.ndarray) -> tuple[float, float, float, float]:
    r = m[:3, :3].copy()
    for i in range(3):
        n = np.linalg.norm(r[:, i])
        if n > 1e-12:
            r[:, i] /= n
    x, y, z, w = Rotation.from_matrix(r).as_quat()
    return _q_norm((float(w), float(x), float(y), float(z)))


def _mat4_to_trs(m: np.ndarray) -> tuple[np.ndarray, tuple[float, float, float, float], np.ndarray]:
    t = m[:3, 3].copy()
    s = np.array([max(1e-12, float(np.linalg.norm(m[:3, i]))) for i in range(3)], dtype=np.float64)
    q = _mat4_to_quat_wxyz(m)
    return t, q, s


def _bone_rest_quat(head: np.ndarray, tail: np.ndarray, roll_deg: float = 0.0) -> tuple[float, float, float, float]:
    d = tail - head
    ln = float(np.linalg.norm(d))
    if ln < 1e-12:
        return (1.0, 0.0, 0.0, 0.0)
    y_axis = d / ln
    q_align = _q_from_two_vecs((0.0, 1.0, 0.0), tuple(y_axis.tolist()))
    if abs(roll_deg) > 1e-9:
        half = math.radians(roll_deg) * 0.5
        q_roll = (math.cos(half), y_axis[0] * math.sin(half), y_axis[1] * math.sin(half), y_axis[2] * math.sin(half))
        return _q_norm(_q_mul(q_roll, q_align))
    return q_align


@dataclass
class BoneCollection:
    name: str
    bones: list[str] = field(default_factory=list)
    visible: bool = True
    color_tag: str = "default"

    def add(self, bone_name: str) -> None:
        if bone_name not in self.bones:
            self.bones.append(bone_name)

    def remove(self, bone_name: str) -> None:
        if bone_name in self.bones:
            self.bones.remove(bone_name)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "bones": list(self.bones),
            "visible": self.visible,
            "color_tag": self.color_tag,
        }


@dataclass
class BoneConstraint:
    """Full Bone Constraint specification (17.03, 17.05, 17.06)."""

    name: str
    constraint_type: str
    target_bone: str | None = None
    target_point: list[float] | None = None
    pole_point: list[float] | None = None
    chain_count: int = 2
    influence: float = 1.0
    mute: bool = False
    params: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.constraint_type = str(self.constraint_type).lower()
        if self.constraint_type not in VALID_BONE_CONSTRAINTS:
            raise Agent3DError("E_INVALID_ARGUMENT", f"Unknown bone constraint: {self.constraint_type!r}")
        self.influence = max(0.0, min(1.0, float(self.influence)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "constraint_type": self.constraint_type,
            "target_bone": self.target_bone,
            "target_point": list(self.target_point) if self.target_point is not None else None,
            "pole_point": list(self.pole_point) if self.pole_point is not None else None,
            "chain_count": self.chain_count,
            "influence": self.influence,
            "mute": self.mute,
            "params": dict(self.params),
        }


@dataclass
class EditBone:
    """Editable bone definition used inside ``with armature.edit_mode():`` (17.01, 17.02)."""

    name: str
    head: np.ndarray
    tail: np.ndarray
    parent: str | None = None
    roll: float = 0.0
    use_connect: bool = False
    bbone_segments: int = 1
    bbone_easein: float = 1.0
    bbone_easeout: float = 1.0
    bbone_curveinx: float = 0.0
    bbone_curveiny: float = 0.0
    bbone_curveoutx: float = 0.0
    bbone_curveouty: float = 0.0
    collections: list[str] = field(default_factory=list)
    custom_properties: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.head = np.asarray(self.head, dtype=np.float64)
        self.tail = np.asarray(self.tail, dtype=np.float64)

    @property
    def length(self) -> float:
        return float(np.linalg.norm(self.tail - self.head))

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "head": self.head.tolist(),
            "tail": self.tail.tolist(),
            "parent": self.parent,
            "roll": self.roll,
            "use_connect": self.use_connect,
            "bbone_segments": self.bbone_segments,
            "bbone_easein": self.bbone_easein,
            "bbone_easeout": self.bbone_easeout,
            "bbone_curveinx": self.bbone_curveinx,
            "bbone_curveiny": self.bbone_curveiny,
            "bbone_curveoutx": self.bbone_curveoutx,
            "bbone_curveouty": self.bbone_curveouty,
            "collections": list(self.collections),
            "custom_properties": dict(self.custom_properties),
        }


@dataclass
class PoseBone:
    """Runtime pose state of a bone (local transform delta, constraints, IK/FK blend, custom props)."""

    name: str
    location: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    rotation_euler: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))  # XYZ deg
    rotation_quaternion: tuple[float, float, float, float] | None = None
    scale: np.ndarray = field(default_factory=lambda: np.ones(3, dtype=np.float64))
    constraints: list[BoneConstraint] = field(default_factory=list)
    ik_fk_blend: float = 1.0  # 0.0 = pure FK, 1.0 = pure IK
    custom_properties: dict[str, Any] = field(default_factory=dict)
    matrix_world: np.ndarray = field(default_factory=lambda: np.eye(4, dtype=np.float64))
    tail_world: np.ndarray = field(default_factory=lambda: np.array([0.0, 1.0, 0.0], dtype=np.float64))

    def __getitem__(self, key: str) -> Any:
        return self.custom_properties[key]

    def __setitem__(self, key: str, value: Any) -> None:
        self.custom_properties[key] = value

    def add_constraint(
        self,
        name: str,
        constraint_type: str,
        *,
        target_bone: str | None = None,
        target_point: Iterable[float] | None = None,
        pole_point: Iterable[float] | None = None,
        chain_count: int = 2,
        influence: float = 1.0,
        **params: Any,
    ) -> BoneConstraint:
        c = BoneConstraint(
            name=name,
            constraint_type=constraint_type,
            target_bone=target_bone,
            target_point=[float(v) for v in target_point] if target_point is not None else None,
            pole_point=[float(v) for v in pole_point] if pole_point is not None else None,
            chain_count=int(chain_count),
            influence=float(influence),
            params=params,
        )
        self.constraints.append(c)
        return c

    def get_local_quat(self) -> tuple[float, float, float, float]:
        if self.rotation_quaternion is not None:
            return _q_norm(self.rotation_quaternion)
        return _q_from_euler_xyz_deg(
            float(self.rotation_euler[0]),
            float(self.rotation_euler[1]),
            float(self.rotation_euler[2]),
        )

    def reset_pose(self) -> None:
        self.location[:] = 0.0
        self.rotation_euler[:] = 0.0
        self.rotation_quaternion = None
        self.scale[:] = 1.0


def evaluate_bendy_bone(
    rest_bone: EditBone,
    pose_matrix_world: np.ndarray,
    *,
    handle_start: np.ndarray | None = None,
    handle_end: np.ndarray | None = None,
) -> list[np.ndarray]:
    """17.07: Evaluate curved Bendy Bone into ``bbone_segments`` smooth 4x4 matrices."""
    segs = max(1, int(rest_bone.bbone_segments))
    length = max(1e-6, rest_bone.length)
    p0 = pose_matrix_world[:3, 3].copy()
    axis_y = pose_matrix_world[:3, 1] / max(1e-12, np.linalg.norm(pose_matrix_world[:3, 1]))
    axis_x = pose_matrix_world[:3, 0] / max(1e-12, np.linalg.norm(pose_matrix_world[:3, 0]))
    axis_z = pose_matrix_world[:3, 2] / max(1e-12, np.linalg.norm(pose_matrix_world[:3, 2]))
    p3 = p0 + axis_y * length

    if handle_start is not None:
        t0 = np.asarray(handle_start, dtype=np.float64)
    else:
        t0 = (
            axis_y * rest_bone.bbone_easein
            + axis_x * rest_bone.bbone_curveinx
            + axis_z * rest_bone.bbone_curveiny
        ) * (length / 3.0)
    if handle_end is not None:
        t1 = np.asarray(handle_end, dtype=np.float64)
    else:
        t1 = (
            axis_y * rest_bone.bbone_easeout
            + axis_x * rest_bone.bbone_curveoutx
            + axis_z * rest_bone.bbone_curveouty
        ) * (length / 3.0)

    p1 = p0 + t0
    p2 = p3 - t1

    mats: list[np.ndarray] = []
    for i in range(segs):
        t = (i + 0.5) / segs
        u = 1.0 - t
        pos = u**3 * p0 + 3 * u**2 * t * p1 + 3 * u * t**2 * p2 + t**3 * p3
        tan = 3 * u**2 * (p1 - p0) + 6 * u * t * (p2 - p1) + 3 * t**2 * (p3 - p2)
        tn = float(np.linalg.norm(tan))
        y_s = tan / tn if tn > 1e-12 else axis_y
        x_s = axis_x - y_s * float(np.dot(axis_x, y_s))
        xn = float(np.linalg.norm(x_s))
        x_s = x_s / xn if xn > 1e-12 else axis_x
        z_s = np.cross(x_s, y_s)
        zn = float(np.linalg.norm(z_s))
        if zn > 1e-12:
            z_s /= zn
        m = np.eye(4, dtype=np.float64)
        m[:3, 0] = x_s
        m[:3, 1] = y_s
        m[:3, 2] = z_s
        m[:3, 3] = pos
        mats.append(m)
    return mats


def _eval_catmull_rom_chain(points: list[np.ndarray], t: float) -> np.ndarray:
    """Evaluate open Catmull-Rom curve for Spline IK."""
    n = len(points)
    if n == 0:
        return np.zeros(3, dtype=np.float64)
    if n == 1:
        return points[0].copy()
    t = max(0.0, min(1.0, float(t)))
    if n == 2:
        return points[0] * (1.0 - t) + points[1] * t
    scaled = t * (n - 1)
    idx = min(n - 2, int(math.floor(scaled)))
    u = scaled - idx
    p0 = points[max(0, idx - 1)]
    p1 = points[idx]
    p2 = points[min(n - 1, idx + 1)]
    p3 = points[min(n - 1, idx + 2)]
    u2, u3 = u * u, u * u * u
    return 0.5 * (
        (2.0 * p1)
        + (-p0 + p2) * u
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * u2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * u3
    )


class Armature:
    """Editable Armature with Edit Pose, Rest Pose, Pose Mode, Constraints & IK/FK switching."""

    def __init__(self, name: str = "Armature") -> None:
        self.name = str(name)
        self.edit_bones: dict[str, EditBone] = {}
        self.pose_bones: dict[str, PoseBone] = {}
        self.collections: dict[str, BoneCollection] = {}
        self.rest_matrices: dict[str, np.ndarray] = {}
        self.rest_local_matrices: dict[str, np.ndarray] = {}
        self._ordered_names: list[str] = []
        self._in_edit_mode: bool = False
        self.custom_properties: dict[str, Any] = {}

    @contextmanager
    def edit_mode(self) -> Iterator["Armature"]:
        """17.01, 17.02: Enter Edit Mode to add/reparent/edit bones; commits Rest Pose on exit."""
        self._in_edit_mode = True
        try:
            yield self
        finally:
            self._in_edit_mode = False
            self.rebuild_rest_pose()

    def add_bone(
        self,
        name: str,
        head: Iterable[float],
        tail: Iterable[float],
        *,
        parent: str | None = None,
        roll: float = 0.0,
        use_connect: bool = False,
        bbone_segments: int = 1,
        collections: Iterable[str] = (),
        custom_properties: dict[str, Any] | None = None,
    ) -> EditBone:
        eb = EditBone(
            name=name,
            head=np.asarray(list(head), dtype=np.float64),
            tail=np.asarray(list(tail), dtype=np.float64),
            parent=parent,
            roll=float(roll),
            use_connect=bool(use_connect),
            bbone_segments=int(bbone_segments),
            collections=list(collections),
            custom_properties=dict(custom_properties or {}),
        )
        self.edit_bones[name] = eb
        if name not in self.pose_bones:
            self.pose_bones[name] = PoseBone(name=name, custom_properties=dict(eb.custom_properties))
        for cname in eb.collections:
            self.create_collection(cname).add(name)
        if not self._in_edit_mode:
            self.rebuild_rest_pose()
        return eb

    def remove_bone(self, name: str) -> bool:
        if name not in self.edit_bones:
            return False
        del self.edit_bones[name]
        self.pose_bones.pop(name, None)
        for eb in self.edit_bones.values():
            if eb.parent == name:
                eb.parent = None
        for col in self.collections.values():
            col.remove(name)
        if not self._in_edit_mode:
            self.rebuild_rest_pose()
        return True

    def create_collection(self, name: str, *, color_tag: str = "default") -> BoneCollection:
        if name not in self.collections:
            self.collections[name] = BoneCollection(name=name, color_tag=color_tag)
        return self.collections[name]

    def assign_bone_to_collection(self, bone_name: str, collection_name: str) -> BoneCollection:
        if bone_name not in self.edit_bones:
            raise Agent3DError("E_OBJECT_NOT_FOUND", f"Unknown bone: {bone_name!r}")
        col = self.create_collection(collection_name)
        col.add(bone_name)
        if collection_name not in self.edit_bones[bone_name].collections:
            self.edit_bones[bone_name].collections.append(collection_name)
        return col

    def bones_in_collection(self, collection_name: str) -> list[str]:
        col = self.collections.get(collection_name)
        return list(col.bones) if col is not None else []

    def _compute_order(self) -> list[str]:
        ordered: list[str] = []
        state: dict[str, int] = {}

        def visit(n: str) -> None:
            st = state.get(n, 0)
            if st == 2:
                return
            if st == 1:
                raise Agent3DError("E_CYCLE_DETECTED", f"Cyclic bone hierarchy at {n!r}")
            state[n] = 1
            eb = self.edit_bones[n]
            if eb.parent is not None and eb.parent in self.edit_bones:
                visit(eb.parent)
            state[n] = 2
            ordered.append(n)

        for name in self.edit_bones:
            visit(name)
        return ordered

    def _descendants(self, root_name: str, *, exclude: set[str] | None = None) -> list[str]:
        excl = exclude or set()
        children_map: dict[str, list[str]] = {}
        for bn in self._ordered_names:
            p = self.edit_bones[bn].parent
            if p is not None:
                children_map.setdefault(p, []).append(bn)
        out: list[str] = []
        stack = list(children_map.get(root_name, ()))
        seen: set[str] = {root_name}
        while stack:
            cur = stack.pop()
            if cur in seen:
                continue
            seen.add(cur)
            if cur not in excl:
                out.append(cur)
            stack.extend(children_map.get(cur, ()))
        return out

    def _propagate_delta(
        self,
        root_name: str,
        old_mat: np.ndarray,
        new_mat: np.ndarray,
        world: dict[str, np.ndarray],
        *,
        exclude: set[str] | None = None,
    ) -> None:
        if np.allclose(old_mat, new_mat, atol=1e-12):
            return
        try:
            delta = new_mat @ np.linalg.inv(old_mat)
        except np.linalg.LinAlgError:
            return
        for desc in self._descendants(root_name, exclude=exclude):
            world[desc] = delta @ world[desc]

    def rebuild_rest_pose(self) -> None:
        self._ordered_names = self._compute_order()
        self.rest_matrices.clear()
        self.rest_local_matrices.clear()
        for name in self._ordered_names:
            eb = self.edit_bones[name]
            # Enforce use_connect: snap connected bone head to parent tail
            if eb.use_connect and eb.parent and eb.parent in self.edit_bones:
                eb.head = self.edit_bones[eb.parent].tail.copy()
            q = _bone_rest_quat(eb.head, eb.tail, eb.roll)
            m_world = _mat4_trs(eb.head, q, (1.0, 1.0, 1.0))
            self.rest_matrices[name] = m_world
            if eb.parent and eb.parent in self.rest_matrices:
                m_parent_inv = np.linalg.inv(self.rest_matrices[eb.parent])
                self.rest_local_matrices[name] = m_parent_inv @ m_world
            else:
                self.rest_local_matrices[name] = m_world.copy()
            pb = self.pose_bones.get(name)
            if pb is None:
                pb = PoseBone(name=name, custom_properties=dict(eb.custom_properties))
                self.pose_bones[name] = pb
            pb.matrix_world = m_world.copy()
            pb.tail_world = eb.tail.copy()

    def get_chain(self, tip_bone: str, chain_count: int) -> list[str]:
        """Return ordered bone names from chain root down to ``tip_bone``."""
        chain: list[str] = []
        cur: str | None = tip_bone
        for _ in range(max(1, int(chain_count))):
            if cur is None or cur not in self.edit_bones:
                break
            chain.append(cur)
            cur = self.edit_bones[cur].parent
        chain.reverse()
        return chain

    def reset_pose(self) -> None:
        for pb in self.pose_bones.values():
            pb.reset_pose()

    def evaluate_pose(self, *, apply_constraints: bool = True) -> dict[str, np.ndarray]:
        """Evaluate FK hierarchy + full Bone Constraints + IK/FK blending with child propagation."""
        if not self._ordered_names and self.edit_bones:
            self.rebuild_rest_pose()

        fk_world: dict[str, np.ndarray] = {}
        world: dict[str, np.ndarray] = {}

        # Pass 1: Pure FK evaluation
        for name in self._ordered_names:
            eb = self.edit_bones[name]
            pb = self.pose_bones[name]
            m_local = self.rest_local_matrices[name] @ _mat4_trs(pb.location, pb.get_local_quat(), pb.scale)
            if eb.parent and eb.parent in world:
                m_w = world[eb.parent] @ m_local
            else:
                m_w = m_local
            fk_world[name] = m_w.copy()
            world[name] = m_w.copy()

        # Pass 2: Bone constraints (propagating deltas to descendants)
        if apply_constraints:
            for name in self._ordered_names:
                pb = self.pose_bones[name]
                eb = self.edit_bones[name]
                for c in pb.constraints:
                    if c.mute or c.influence <= 0.0:
                        continue
                    self._apply_constraint(name, eb, pb, c, world, fk_world)

        # Finalize world matrices & tails
        for name in self._ordered_names:
            eb = self.edit_bones[name]
            pb = self.pose_bones[name]
            pb.matrix_world = world[name].copy()
            axis_y = world[name][:3, 1]
            pb.tail_world = world[name][:3, 3] + axis_y * eb.length
        return world

    def _apply_constraint(
        self,
        name: str,
        eb: EditBone,
        pb: PoseBone,
        c: BoneConstraint,
        world: dict[str, np.ndarray],
        fk_world: dict[str, np.ndarray],
    ) -> None:
        m = world[name]
        old_m = m.copy()
        t, q, s = _mat4_to_trs(m)
        inf = c.influence
        ctype = c.constraint_type
        tgt_m = world.get(c.target_bone) if c.target_bone else None
        tgt_pt = (
            np.asarray(c.target_point, dtype=np.float64)
            if c.target_point is not None
            else (tgt_m[:3, 3].copy() if tgt_m is not None else None)
        )

        if ctype == "copy_location" and tgt_pt is not None:
            t_new = t * (1.0 - inf) + tgt_pt * inf
            world[name] = _mat4_trs(t_new, q, s)
            self._propagate_delta(name, old_m, world[name], world)
        elif ctype == "copy_rotation" and tgt_m is not None:
            _, tq, _ = _mat4_to_trs(tgt_m)
            world[name] = _mat4_trs(t, _q_slerp(q, tq, inf), s)
            self._propagate_delta(name, old_m, world[name], world)
        elif ctype == "copy_scale" and tgt_m is not None:
            _, _, ts = _mat4_to_trs(tgt_m)
            world[name] = _mat4_trs(t, q, s * (1.0 - inf) + ts * inf)
            self._propagate_delta(name, old_m, world[name], world)
        elif ctype == "copy_transforms" and tgt_m is not None:
            tt, tq, ts = _mat4_to_trs(tgt_m)
            world[name] = _mat4_trs(t * (1.0 - inf) + tt * inf, _q_slerp(q, tq, inf), s * (1.0 - inf) + ts * inf)
            self._propagate_delta(name, old_m, world[name], world)
        elif ctype == "child_of" and tgt_m is not None:
            child_m = tgt_m @ self.rest_local_matrices[name] @ _mat4_trs(pb.location, pb.get_local_quat(), pb.scale)
            ct, cq, cs = _mat4_to_trs(child_m)
            world[name] = _mat4_trs(t * (1.0 - inf) + ct * inf, _q_slerp(q, cq, inf), s * (1.0 - inf) + cs * inf)
            self._propagate_delta(name, old_m, world[name], world)
        elif ctype == "limit_location":
            tn = t.copy()
            for i, ax in enumerate(("x", "y", "z")):
                if f"min_{ax}" in c.params:
                    tn[i] = max(float(c.params[f"min_{ax}"]), tn[i])
                if f"max_{ax}" in c.params:
                    tn[i] = min(float(c.params[f"max_{ax}"]), tn[i])
            world[name] = _mat4_trs(t * (1.0 - inf) + tn * inf, q, s)
            self._propagate_delta(name, old_m, world[name], world)
        elif ctype == "limit_rotation":
            rx, ry, rz = _q_to_euler_xyz_deg(q)
            e = [rx, ry, rz]
            for i, ax in enumerate(("x", "y", "z")):
                if f"min_{ax}" in c.params:
                    e[i] = max(float(c.params[f"min_{ax}"]), e[i])
                if f"max_{ax}" in c.params:
                    e[i] = min(float(c.params[f"max_{ax}"]), e[i])
            ql = _q_from_euler_xyz_deg(e[0], e[1], e[2])
            world[name] = _mat4_trs(t, _q_slerp(q, ql, inf), s)
            self._propagate_delta(name, old_m, world[name], world)
        elif ctype == "limit_scale":
            sn = s.copy()
            for i, ax in enumerate(("x", "y", "z")):
                if f"min_{ax}" in c.params:
                    sn[i] = max(float(c.params[f"min_{ax}"]), sn[i])
                if f"max_{ax}" in c.params:
                    sn[i] = min(float(c.params[f"max_{ax}"]), sn[i])
            world[name] = _mat4_trs(t, q, s * (1.0 - inf) + sn * inf)
            self._propagate_delta(name, old_m, world[name], world)
        elif ctype in ("damped_track", "track_to", "locked_track") and tgt_pt is not None:
            vec = tgt_pt - t
            if float(np.linalg.norm(vec)) > 1e-8:
                cur_y = _v_norm(tuple((m[:3, 1]).tolist()))
                desired_y = _v_norm(tuple(vec.tolist()))
                if ctype == "locked_track":
                    lock_axis = str(c.params.get("lock_axis", "z")).lower()
                    idx = {"x": 0, "y": 1, "z": 2}.get(lock_axis, 2)
                    ax_v = m[:3, idx]
                    proj = vec - ax_v * float(np.dot(vec, ax_v))
                    if float(np.linalg.norm(proj)) > 1e-8:
                        desired_y = _v_norm(tuple(proj.tolist()))
                dq = _q_from_two_vecs(cur_y, desired_y)
                q_new = _q_norm(_q_mul(dq, q))
                world[name] = _mat4_trs(t, _q_slerp(q, q_new, inf), s)
                self._propagate_delta(name, old_m, world[name], world)
        elif ctype == "stretch_to" and tgt_pt is not None:
            vec = tgt_pt - t
            dist = float(np.linalg.norm(vec))
            rest_len = max(1e-6, eb.length)
            if dist > 1e-8:
                cur_y = _v_norm(tuple((m[:3, 1]).tolist()))
                desired_y = _v_norm(tuple(vec.tolist()))
                dq = _q_from_two_vecs(cur_y, desired_y)
                q_new = _q_norm(_q_mul(dq, q))
                sy = dist / rest_len
                vol_mode = str(c.params.get("volume", "VOLUME_XZX")).upper()
                if vol_mode == "NO_VOLUME":
                    sx = sz = 1.0
                else:
                    sx = sz = 1.0 / math.sqrt(max(1e-6, sy))
                s_new = np.array([sx, sy, sz], dtype=np.float64)
                world[name] = _mat4_trs(t, _q_slerp(q, q_new, inf), s * (1.0 - inf) + s_new * inf)
                self._propagate_delta(name, old_m, world[name], world)
        elif ctype == "floor":
            floor_z = float(c.params.get("offset", 0.0))
            if t[2] < floor_z:
                t_new = t.copy()
                t_new[2] = floor_z
                world[name] = _mat4_trs(t * (1.0 - inf) + t_new * inf, q, s)
                self._propagate_delta(name, old_m, world[name], world)
        elif ctype == "clamp_to":
            pts = c.params.get("curve_points") or []
            if pts:
                arr = [np.asarray(p, dtype=np.float64) for p in pts]
                best = min((_eval_catmull_rom_chain(arr, i / 64.0) for i in range(65)), key=lambda p: float(np.linalg.norm(p - t)))
                world[name] = _mat4_trs(t * (1.0 - inf) + best * inf, q, s)
                self._propagate_delta(name, old_m, world[name], world)
        elif ctype == "spline_ik":
            pts = [np.asarray(p, dtype=np.float64) for p in (c.params.get("curve_points") or [])]
            if len(pts) >= 2:
                chain = self.get_chain(name, c.chain_count)
                chain_set = set(chain)
                old_tip_m = world[chain[-1]].copy()
                k = len(chain)
                for ci, bname in enumerate(chain):
                    p_head = _eval_catmull_rom_chain(pts, ci / k)
                    p_tail = _eval_catmull_rom_chain(pts, (ci + 1) / k)
                    d = p_tail - p_head
                    dl = float(np.linalg.norm(d))
                    if dl < 1e-8:
                        continue
                    q_seg = _q_from_two_vecs((0.0, 1.0, 0.0), tuple((d / dl).tolist()))
                    bt, bq, bs = _mat4_to_trs(world[bname])
                    sy = dl / max(1e-6, self.edit_bones[bname].length) if c.params.get("y_stretch", True) else bs[1]
                    bs_new = np.array([bs[0], sy, bs[2]], dtype=np.float64)
                    world[bname] = _mat4_trs(
                        bt * (1.0 - inf) + p_head * inf,
                        _q_slerp(bq, q_seg, inf),
                        bs * (1.0 - inf) + bs_new * inf,
                    )
                self._propagate_delta(chain[-1], old_tip_m, world[chain[-1]], world, exclude=chain_set)
        elif ctype == "ik" and tgt_pt is not None:
            blend = inf * pb.ik_fk_blend
            if blend <= 1e-9:
                return
            chain = self.get_chain(name, c.chain_count)
            if len(chain) < 2:
                return
            chain_set = set(chain)
            old_tip_m = world[chain[-1]].copy()
            pts_list: list[tuple[float, float, float]] = [tuple(world[bn][:3, 3].tolist()) for bn in chain]
            last_eb = self.edit_bones[chain[-1]]
            last_m = world[chain[-1]]
            tip = tuple((last_m[:3, 3] + last_m[:3, 1] * last_eb.length).tolist())
            pts_list.append(tip)

            pole = tuple(float(v) for v in c.pole_point) if c.pole_point is not None else None
            if len(chain) == 2:
                p0, p1, p2 = solve_two_bone_ik(pts_list[0], pts_list[1], pts_list[2], tuple(tgt_pt.tolist()), pole=pole)
                solved = [p0, p1, p2]
            else:
                solved = solve_fabrik(pts_list, tuple(tgt_pt.tolist()), iterations=int(c.params.get("iterations", 16)))

            for ci, bname in enumerate(chain):
                h_new = np.asarray(solved[ci], dtype=np.float64)
                t_new = np.asarray(solved[ci + 1], dtype=np.float64)
                d = t_new - h_new
                dl = float(np.linalg.norm(d))
                if dl < 1e-8:
                    continue
                _cur_t, cur_q, _cur_s = _mat4_to_trs(world[bname])
                fk_t, fk_q, fk_s = _mat4_to_trs(fk_world[bname])
                cur_y = _v_norm(tuple((world[bname][:3, 1]).tolist()))
                des_y = _v_norm(tuple((d / dl).tolist()))
                dq = _q_from_two_vecs(cur_y, des_y)
                ik_q = _q_norm(_q_mul(dq, cur_q))
                world[bname] = _mat4_trs(
                    fk_t * (1.0 - blend) + h_new * blend,
                    _q_slerp(fk_q, ik_q, blend),
                    fk_s,
                )
            self._propagate_delta(chain[-1], old_tip_m, world[chain[-1]], world, exclude=chain_set)

    def snap_ik_to_fk(self, tip_bone: str) -> dict[str, Any]:
        """17.04: Snap an IK constraint target to the bone's current FK tail position."""
        fk_world = self.evaluate_pose(apply_constraints=False)
        pb = self.pose_bones[tip_bone]
        eb = self.edit_bones[tip_bone]
        m = fk_world[tip_bone]
        tail_pt = (m[:3, 3] + m[:3, 1] * eb.length).tolist()
        for c in pb.constraints:
            if c.constraint_type == "ik":
                c.target_point = tail_pt
        return {"tip_bone": tip_bone, "target_point": tail_pt}

    def snap_fk_to_ik(self, tip_bone: str) -> dict[str, Any]:
        """17.04: Bake the current IK-solved world orientation into FK pose bones."""
        pb = self.pose_bones[tip_bone]
        ik_world = self.evaluate_pose(apply_constraints=True)
        snapped: list[str] = []
        for c in pb.constraints:
            if c.constraint_type != "ik":
                continue
            chain = self.get_chain(tip_bone, c.chain_count)
            for bname in chain:
                eb = self.edit_bones[bname]
                bpb = self.pose_bones[bname]
                if eb.parent and eb.parent in ik_world:
                    m_local = np.linalg.inv(ik_world[eb.parent]) @ ik_world[bname]
                else:
                    m_local = ik_world[bname]
                m_delta = np.linalg.inv(self.rest_local_matrices[bname]) @ m_local
                dt, dq, ds = _mat4_to_trs(m_delta)
                bpb.location = dt
                bpb.rotation_quaternion = dq
                bpb.rotation_euler = np.asarray(_q_to_euler_xyz_deg(dq), dtype=np.float64)
                bpb.scale = ds
                snapped.append(bname)
        return {"snapped_bones": snapped}

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "edit_bones": {k: v.to_dict() for k, v in self.edit_bones.items()},
            "collections": {k: v.to_dict() for k, v in self.collections.items()},
            "custom_properties": dict(self.custom_properties),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Armature":
        arm = cls(name=data.get("name", "Armature"))
        arm.custom_properties = dict(data.get("custom_properties") or {})
        with arm.edit_mode():
            for bname, bd in (data.get("edit_bones") or {}).items():
                eb = arm.add_bone(
                    bname,
                    bd["head"],
                    bd["tail"],
                    parent=bd.get("parent"),
                    roll=bd.get("roll", 0.0),
                    use_connect=bd.get("use_connect", False),
                    bbone_segments=bd.get("bbone_segments", 1),
                    collections=bd.get("collections", ()),
                    custom_properties=bd.get("custom_properties"),
                )
                eb.bbone_easein = float(bd.get("bbone_easein", 1.0))
                eb.bbone_easeout = float(bd.get("bbone_easeout", 1.0))
                eb.bbone_curveinx = float(bd.get("bbone_curveinx", 0.0))
                eb.bbone_curveiny = float(bd.get("bbone_curveiny", 0.0))
                eb.bbone_curveoutx = float(bd.get("bbone_curveoutx", 0.0))
                eb.bbone_curveouty = float(bd.get("bbone_curveouty", 0.0))
        for cname, cd in (data.get("collections") or {}).items():
            col = arm.create_collection(cname, color_tag=cd.get("color_tag", "default"))
            col.visible = bool(cd.get("visible", True))
            for bn in cd.get("bones", ()):
                col.add(bn)
        return arm

    def apply_preset(self, preset: str, size: float = 1.0) -> "Armature":
        from agent3d.rigging import build_preset_bones

        with self.edit_mode():
            self.edit_bones.clear()
            for bd in build_preset_bones(preset, size=size):
                self.add_bone(bd["name"], bd["head"], bd["tail"], parent=bd.get("parent"))
        return self
