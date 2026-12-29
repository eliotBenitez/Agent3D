"""Skinning, Weighting, Corrective Shape Keys & PSD for Agent3D Rigging v2 (17.10 - 17.16)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
from scipy.spatial import cKDTree

from agent3d.rigging import _q_conj, _q_mul, _q_rot
from agent3d.rigging_armature import Armature, _mat4_to_trs


class WeightMap:
    """Editable vertex-to-bone skin weight map with normalize, smooth & transfer."""

    def __init__(self, num_verts: int, bone_names: list[str]) -> None:
        self.num_verts = int(num_verts)
        self.bone_names = list(bone_names)
        self._bone_idx = {b: i for i, b in enumerate(self.bone_names)}
        self.weights: list[dict[str, float]] = [{} for _ in range(self.num_verts)]

    def set_weight(self, vert_idx: int, bone_name: str, weight: float) -> None:
        w = max(0.0, float(weight))
        if w <= 1e-12:
            self.weights[vert_idx].pop(bone_name, None)
        else:
            self.weights[vert_idx][bone_name] = w

    def get_weight(self, vert_idx: int, bone_name: str) -> float:
        return float(self.weights[vert_idx].get(bone_name, 0.0))

    def add_weight(self, vert_idx: int, bone_name: str, delta: float) -> None:
        self.set_weight(vert_idx, bone_name, self.get_weight(vert_idx, bone_name) + float(delta))

    def remove_weight(self, vert_idx: int, bone_name: str) -> None:
        self.weights[vert_idx].pop(bone_name, None)

    def normalize(self, *, max_influences: int | None = None) -> None:
        """17.13: Normalize per-vertex weights to sum to 1.0 (optionally capping bone influences)."""
        for vi in range(self.num_verts):
            row = self.weights[vi]
            if not row:
                continue
            items = sorted(row.items(), key=lambda kv: -kv[1])
            if max_influences is not None and len(items) > max_influences:
                items = items[: int(max_influences)]
            total = sum(v for _, v in items)
            if total > 1e-12:
                self.weights[vi] = {k: v / total for k, v in items if v > 1e-12}
            else:
                self.weights[vi] = {}

    def smooth(
        self,
        faces_or_edges: Iterable[Iterable[int]],
        *,
        iterations: int = 2,
        factor: float = 0.5,
    ) -> None:
        """17.13: Laplacian weight smoothing across mesh adjacency."""
        adj: list[set[int]] = [set() for _ in range(self.num_verts)]
        for elem in faces_or_edges:
            ids = list(elem)
            m = len(ids)
            for i in range(m):
                a, b = ids[i], ids[(i + 1) % m]
                if 0 <= a < self.num_verts and 0 <= b < self.num_verts and a != b:
                    adj[a].add(b)
                    adj[b].add(a)
        fac = max(0.0, min(1.0, float(factor)))
        for _ in range(max(1, int(iterations))):
            next_w: list[dict[str, float]] = [dict(r) for r in self.weights]
            for vi in range(self.num_verts):
                nbrs = adj[vi]
                if not nbrs:
                    continue
                keys = set(self.weights[vi].keys())
                for nb in nbrs:
                    keys.update(self.weights[nb].keys())
                updated: dict[str, float] = {}
                for bn in keys:
                    cur = self.weights[vi].get(bn, 0.0)
                    avg = sum(self.weights[nb].get(bn, 0.0) for nb in nbrs) / len(nbrs)
                    val = cur * (1.0 - fac) + avg * fac
                    if val > 1e-6:
                        updated[bn] = val
                next_w[vi] = updated
            self.weights = next_w
        self.normalize()

    def to_dense(self) -> np.ndarray:
        mat = np.zeros((self.num_verts, len(self.bone_names)), dtype=np.float64)
        for vi, row in enumerate(self.weights):
            for bn, w in row.items():
                if bn in self._bone_idx:
                    mat[vi, self._bone_idx[bn]] = w
        return mat

    @classmethod
    def from_dense(cls, mat: np.ndarray, bone_names: list[str], *, threshold: float = 1e-5) -> "WeightMap":
        wm = cls(mat.shape[0], bone_names)
        for vi in range(mat.shape[0]):
            for bi, bn in enumerate(bone_names):
                v = float(mat[vi, bi])
                if v > threshold:
                    wm.weights[vi][bn] = v
        wm.normalize()
        return wm

    def transfer_to(
        self,
        src_verts: np.ndarray,
        dst_verts: np.ndarray,
        *,
        k: int = 4,
    ) -> "WeightMap":
        """17.14: Transfer weights onto a different topology via inverse-distance kNN (cKDTree)."""
        sv = np.asarray(src_verts, dtype=np.float64)
        dv = np.asarray(dst_verts, dtype=np.float64)
        tree = cKDTree(sv)
        k_eff = min(max(1, int(k)), len(sv))
        dists, idxs = tree.query(dv, k=k_eff)
        if k_eff == 1:
            dists = dists[:, None]
            idxs = idxs[:, None]
        out = WeightMap(len(dv), self.bone_names)
        for vi in range(len(dv)):
            inv_d = 1.0 / np.maximum(dists[vi], 1e-6)
            inv_d /= np.sum(inv_d)
            acc: dict[str, float] = {}
            for j in range(k_eff):
                s_idx = int(idxs[vi, j])
                sw = float(inv_d[j])
                for bn, bw in self.weights[s_idx].items():
                    acc[bn] = acc.get(bn, 0.0) + bw * sw
            out.weights[vi] = acc
        out.normalize()
        return out


def compute_heat_diffusion_weights(
    verts: Iterable[Iterable[float]],
    faces: Iterable[Iterable[int]],
    armature: Armature,
    *,
    diffusion_strength: float = 1.0,
) -> WeightMap:
    """17.11: Bone Heat Diffusion Weighting solving ``(L + H) W = H P`` via sparse Laplacian."""
    v_arr = np.asarray(list(verts), dtype=np.float64)
    n = len(v_arr)
    bone_names = list(armature.edit_bones.keys())
    m = len(bone_names)
    if n == 0 or m == 0:
        return WeightMap(n, bone_names)

    adj: list[set[int]] = [set() for _ in range(n)]
    for f in faces:
        ids = list(f)
        k = len(ids)
        for i in range(k):
            a, b = ids[i], ids[(i + 1) % k]
            if a != b and 0 <= a < n and 0 <= b < n:
                adj[a].add(b)
                adj[b].add(a)

    # Vectorized vertex-to-bone segment distance: (N, M)
    heads = np.stack([armature.edit_bones[bn].head for bn in bone_names], axis=0)  # (M, 3)
    tails = np.stack([armature.edit_bones[bn].tail for bn in bone_names], axis=0)  # (M, 3)
    ab = tails - heads  # (M, 3)
    denom = np.sum(ab * ab, axis=1)  # (M,)
    safe_denom = np.where(denom > 1e-12, denom, 1.0)
    ap = v_arr[:, None, :] - heads[None, :, :]  # (N, M, 3)
    t = np.clip(np.sum(ap * ab[None, :, :], axis=2) / safe_denom[None, :], 0.0, 1.0)
    t = np.where(denom[None, :] > 1e-12, t, 0.0)
    closest = heads[None, :, :] + t[:, :, None] * ab[None, :, :]
    dists = np.linalg.norm(v_arr[:, None, :] - closest, axis=2)

    min_d = np.min(dists, axis=1)
    nearest_b = np.argmin(dists, axis=1)
    sigma = max(1e-4, float(np.median(min_d) + 1e-3))
    h_diag = diffusion_strength / np.maximum((min_d / sigma) ** 2, 1e-3)
    p_mat = np.zeros((n, m), dtype=np.float64)
    p_mat[np.arange(n), nearest_b] = 1.0
    rhs = h_diag[:, None] * p_mat

    try:
        import scipy.sparse as sp
        import scipy.sparse.linalg as spla

        rows: list[int] = []
        cols: list[int] = []
        vals: list[float] = []
        for i in range(n):
            deg = float(len(adj[i]))
            rows.append(i)
            cols.append(i)
            vals.append(deg + float(h_diag[i]))
            for j in adj[i]:
                rows.append(i)
                cols.append(j)
                vals.append(-1.0)
        a_mat = sp.csc_matrix((vals, (rows, cols)), shape=(n, n))
        w_mat = spla.spsolve(a_mat, rhs)
        if w_mat.ndim == 1:
            w_mat = w_mat[:, None]
        w_mat = np.maximum(w_mat, 0.0)
    except Exception:
        w_mat = p_mat.copy()
        for _ in range(30):
            nxt = np.zeros_like(w_mat)
            for i in range(n):
                nbr_sum = np.sum(w_mat[list(adj[i])], axis=0) if adj[i] else np.zeros(m)
                denom_i = float(len(adj[i])) + float(h_diag[i])
                nxt[i] = (nbr_sum + rhs[i]) / max(1e-12, denom_i)
            w_mat = np.maximum(nxt, 0.0)

    return WeightMap.from_dense(w_mat, bone_names)


def _dq_from_mat4(m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert rigid 4x4 matrix to unit dual quaternion ``(q_real, q_dual)`` in (w,x,y,z)."""
    t, q, _ = _mat4_to_trs(m)
    qr = np.array(q, dtype=np.float64)
    qt = np.array([0.0, t[0], t[1], t[2]], dtype=np.float64)
    qd = 0.5 * np.array(_q_mul(tuple(qt.tolist()), tuple(qr.tolist())), dtype=np.float64)
    return qr, qd


def _dq_transform_point(qr: np.ndarray, qd: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Apply unit dual quaternion to 3D point."""
    qr_n = np.linalg.norm(qr)
    if qr_n < 1e-12:
        return p.copy()
    q0 = qr / qr_n
    q1 = qd / qr_n
    t = 2.0 * np.array(_q_mul(tuple(q1.tolist()), _q_conj(tuple(q0.tolist()))), dtype=np.float64)[1:]
    rot_p = np.array(_q_rot(tuple(q0.tolist()), tuple(p.tolist())), dtype=np.float64)
    return rot_p + t


def skin_mesh_dual_quaternion(
    verts: Iterable[Iterable[float]],
    rest_matrices: dict[str, np.ndarray],
    pose_matrices: dict[str, np.ndarray],
    weight_map: WeightMap,
    *,
    normals: Iterable[Iterable[float]] | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """17.10: Dual Quaternion Skinning (DQS) eliminating candy-wrapper volume collapse."""
    v_arr = np.asarray(list(verts), dtype=np.float64)
    n_arr = np.asarray(list(normals), dtype=np.float64) if normals is not None else None
    out_v = np.zeros_like(v_arr)
    out_n = np.zeros_like(n_arr) if n_arr is not None else None

    bone_dqs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for bn, rm in rest_matrices.items():
        if bn in pose_matrices:
            delta = pose_matrices[bn] @ np.linalg.inv(rm)
            bone_dqs[bn] = _dq_from_mat4(delta)

    for vi in range(len(v_arr)):
        row = weight_map.weights[vi]
        if not row:
            out_v[vi] = v_arr[vi]
            if out_n is not None and n_arr is not None:
                out_n[vi] = n_arr[vi]
            continue
        qr_acc = np.zeros(4, dtype=np.float64)
        qd_acc = np.zeros(4, dtype=np.float64)
        ref_q: np.ndarray | None = None
        for bn, w in row.items():
            if bn not in bone_dqs or w <= 0.0:
                continue
            qr, qd = bone_dqs[bn]
            if ref_q is None:
                ref_q = qr
            sign = -1.0 if float(np.dot(ref_q, qr)) < 0.0 else 1.0
            qr_acc += (w * sign) * qr
            qd_acc += (w * sign) * qd
        out_v[vi] = _dq_transform_point(qr_acc, qd_acc, v_arr[vi])
        if out_n is not None and n_arr is not None:
            qn = np.linalg.norm(qr_acc)
            q_unit = tuple((qr_acc / qn).tolist()) if qn > 1e-12 else (1.0, 0.0, 0.0, 0.0)
            rn = np.array(_q_rot(q_unit, tuple(n_arr[vi].tolist())), dtype=np.float64)
            rln = float(np.linalg.norm(rn))
            out_n[vi] = rn / rln if rln > 1e-12 else n_arr[vi]
    return out_v, out_n


def skin_mesh_lbs(
    verts: Iterable[Iterable[float]],
    rest_matrices: dict[str, np.ndarray],
    pose_matrices: dict[str, np.ndarray],
    weight_map: WeightMap,
) -> np.ndarray:
    """Linear Blend Skinning (LBS) for comparison and rigid/fast deformation."""
    v_arr = np.asarray(list(verts), dtype=np.float64)
    out_v = np.zeros_like(v_arr)
    deltas = {
        bn: pose_matrices[bn] @ np.linalg.inv(rm)
        for bn, rm in rest_matrices.items()
        if bn in pose_matrices
    }
    for vi in range(len(v_arr)):
        row = weight_map.weights[vi]
        if not row:
            out_v[vi] = v_arr[vi]
            continue
        vh = np.array([v_arr[vi, 0], v_arr[vi, 1], v_arr[vi, 2], 1.0], dtype=np.float64)
        acc = np.zeros(3, dtype=np.float64)
        wsum = 0.0
        for bn, w in row.items():
            if bn in deltas:
                acc += w * (deltas[bn] @ vh)[:3]
                wsum += w
        out_v[vi] = acc / wsum if wsum > 1e-12 else v_arr[vi]
    return out_v


@dataclass
class ShapeKey:
    name: str
    deltas: np.ndarray  # (N, 3) vertex offsets
    value: float = 0.0

    def __post_init__(self) -> None:
        self.deltas = np.asarray(self.deltas, dtype=np.float64)


@dataclass
class CorrectiveShapeKey(ShapeKey):
    """17.15: Shape key automatically driven by a bone bend angle (degrees)."""

    bone_name: str = ""
    axis: str = "x"
    angle_min_deg: float = 0.0
    angle_max_deg: float = 90.0

    def evaluate_weight(self, armature: Armature) -> float:
        pb = armature.pose_bones.get(self.bone_name)
        if pb is None:
            return 0.0
        idx = {"x": 0, "y": 1, "z": 2}.get(self.axis.lower(), 0)
        ang = float(pb.rotation_euler[idx])
        span = self.angle_max_deg - self.angle_min_deg
        if abs(span) < 1e-9:
            return 0.0
        return max(0.0, min(1.0, (ang - self.angle_min_deg) / span))


class PoseSpaceDeformer:
    """17.16: RBF Pose Space Deformation with cached Gram matrix factorization."""

    def __init__(self, *, sigma: float = 30.0) -> None:
        self.sigma = max(1e-6, float(sigma))
        self.samples: list[tuple[np.ndarray, np.ndarray]] = []
        self._centers: np.ndarray | None = None
        self._deltas: np.ndarray | None = None
        self._phi_inv: np.ndarray | None = None

    def add_sample(self, pose_vector: Iterable[float], vertex_deltas: Iterable[Iterable[float]]) -> None:
        self.samples.append((
            np.asarray(list(pose_vector), dtype=np.float64),
            np.asarray(list(vertex_deltas), dtype=np.float64),
        ))
        self._centers = None
        self._deltas = None
        self._phi_inv = None

    def _ensure_cache(self) -> None:
        if self._phi_inv is not None:
            return
        k = len(self.samples)
        centers = np.stack([s[0] for s in self.samples], axis=0)
        deltas = np.stack([s[1] for s in self.samples], axis=0)
        diff = centers[:, None, :] - centers[None, :, :]
        dist2 = np.sum(diff * diff, axis=-1)
        phi = np.exp(-dist2 / (2.0 * self.sigma * self.sigma)) + np.eye(k) * 1e-6
        self._centers = centers
        self._deltas = deltas
        self._phi_inv = np.linalg.inv(phi)

    def evaluate(self, pose_vector: Iterable[float]) -> np.ndarray | None:
        if not self.samples:
            return None
        self._ensure_cache()
        assert self._centers is not None and self._deltas is not None and self._phi_inv is not None
        pv = np.asarray(list(pose_vector), dtype=np.float64)
        q_dist2 = np.sum((self._centers - pv[None, :]) ** 2, axis=-1)
        k_vec = np.exp(-q_dist2 / (2.0 * self.sigma * self.sigma))
        weights = self._phi_inv @ k_vec
        return np.tensordot(weights, self._deltas, axes=(0, 0))
