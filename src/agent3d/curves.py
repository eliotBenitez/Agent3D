"""Curves, Splines, NURBS, Surfaces, SVG Import, and 3D Text for Agent3D.

Implements Section 9 (09.01 - 09.17).
"""

from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from scipy.spatial import cKDTree

from agent3d.bmesh import BMesh, _normalize, _rodrigues, _vec3
from agent3d.errors import Agent3DError


def _open_uniform_knots(n_ctrl: int, degree: int) -> np.ndarray:
    p = min(degree, max(1, n_ctrl - 1))
    m = n_ctrl + p + 1
    knots = np.zeros(m, dtype=np.float64)
    inner = n_ctrl - p - 1
    if inner > 0:
        knots[p + 1 : p + 1 + inner] = np.linspace(0.0, 1.0, inner + 2)[1:-1]
    knots[p + 1 + inner :] = 1.0
    return knots


def _bspline_basis(i: int, p: int, u: float, knots: np.ndarray) -> float:
    """Exact Cox-de Boor B-spline basis function N_{i,p}(u)."""
    if p == 0:
        if knots[i] <= u < knots[i + 1]:
            return 1.0
        if abs(u - knots[-1]) < 1e-12 and abs(knots[i + 1] - knots[-1]) < 1e-12 and knots[i] < knots[i + 1]:
            return 1.0
        return 0.0
    d1 = knots[i + p] - knots[i]
    d2 = knots[i + p + 1] - knots[i + 1]
    a = ((u - knots[i]) / d1) * _bspline_basis(i, p - 1, u, knots) if d1 > 1e-12 else 0.0
    b = ((knots[i + p + 1] - u) / d2) * _bspline_basis(i + 1, p - 1, u, knots) if d2 > 1e-12 else 0.0
    return a + b


def _parallel_transport_frames(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute smooth (T, N, B) parallel transport frames along a polyline."""
    n = len(points)
    T = np.zeros((n, 3), dtype=np.float64)
    N = np.zeros((n, 3), dtype=np.float64)
    B = np.zeros((n, 3), dtype=np.float64)
    if n == 0:
        return T, N, B
    if n == 1:
        T[0], N[0], B[0] = [1, 0, 0], [0, 1, 0], [0, 0, 1]
        return T, N, B
    T[0] = _normalize(points[1] - points[0])
    T[-1] = _normalize(points[-1] - points[-2])
    for i in range(1, n - 1):
        T[i] = _normalize(points[i + 1] - points[i - 1])
    ref = np.array([0.0, 0.0, 1.0]) if abs(T[0, 2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    N[0] = _normalize(np.cross(ref, T[0]))
    B[0] = _normalize(np.cross(T[0], N[0]))
    for i in range(1, n):
        v = np.cross(T[i - 1], T[i])
        vn = float(np.linalg.norm(v))
        if vn < 1e-9:
            N[i] = N[i - 1]
        else:
            axis = v / vn
            ang = math.acos(max(-1.0, min(1.0, float(np.dot(T[i - 1], T[i])))))
            N[i] = _normalize(_rodrigues(N[i - 1], np.zeros(3), axis, ang))
        B[i] = _normalize(np.cross(T[i], N[i]))
    return T, N, B


class CurveObject:
    """Base Curve API providing uniform resampling, trim, sweep, bevel, loft, revolve, and deform."""

    def __init__(self, *, closed: bool = False, name: str = "curve") -> None:
        self.closed = bool(closed)
        self.name = name

    def sample(self, count: int = 32) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (points[N,3], radii[N], tilts[N]) in parameter space."""
        raise NotImplementedError

    def sample_uniform(self, count: int = 32) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """09.15: Uniform arc-length discretization."""
        dense_n = max(count * 4, 64)
        pts, rads, tilts = self.sample(dense_n)
        if len(pts) < 2:
            return pts, rads, tilts
        p_ext = np.vstack([pts, pts[:1]]) if self.closed else pts
        r_ext = np.concatenate([rads, rads[:1]]) if self.closed else rads
        t_ext = np.concatenate([tilts, tilts[:1]]) if self.closed else tilts
        segs = np.linalg.norm(p_ext[1:] - p_ext[:-1], axis=1)
        cum = np.concatenate([[0.0], np.cumsum(segs)])
        total = float(cum[-1])
        if total < 1e-12:
            return pts[:1], rads[:1], tilts[:1]
        targets = np.linspace(0.0, total, max(2, int(count)), endpoint=not self.closed)
        out_p = np.column_stack([np.interp(targets, cum, p_ext[:, c]) for c in range(3)])
        out_r = np.interp(targets, cum, r_ext)
        out_t = np.interp(targets, cum, t_ext)
        return out_p, out_r, out_t

    def trim(self, t0: float = 0.0, t1: float = 1.0, samples: int = 64) -> "PolylineCurve":
        """09.14: Trim curve to normalized arc-length interval [t0, t1]."""
        s = max(0.0, min(1.0, float(t0)))
        e = max(s, min(1.0, float(t1)))
        pts, rads, tilts = self.sample_uniform(samples)
        p_ext = np.vstack([pts, pts[:1]]) if self.closed else pts
        r_ext = np.concatenate([rads, rads[:1]]) if self.closed else rads
        t_ext = np.concatenate([tilts, tilts[:1]]) if self.closed else tilts
        segs = np.linalg.norm(p_ext[1:] - p_ext[:-1], axis=1)
        cum = np.concatenate([[0.0], np.cumsum(segs)])
        total = max(float(cum[-1]), 1e-12)
        d0, d1 = s * total, e * total
        mask = (cum > d0) & (cum < d1)
        p0 = np.array([np.interp(d0, cum, p_ext[:, c]) for c in range(3)])
        p1 = np.array([np.interp(d1, cum, p_ext[:, c]) for c in range(3)])
        r0, r1 = float(np.interp(d0, cum, r_ext)), float(np.interp(d1, cum, r_ext))
        tl0, tl1 = float(np.interp(d0, cum, t_ext)), float(np.interp(d1, cum, t_ext))
        out_p = np.vstack([p0, p_ext[mask], p1]) if np.any(mask) else np.vstack([p0, p1])
        out_r = np.concatenate([[r0], r_ext[mask], [r1]]) if np.any(mask) else np.array([r0, r1])
        out_t = np.concatenate([[tl0], t_ext[mask], [tl1]]) if np.any(mask) else np.array([tl0, tl1])
        return PolylineCurve(out_p, radii=out_r, tilts=out_t, closed=False, name=f"{self.name}_trim")

    def sweep(
        self,
        profile_points: Iterable[Iterable[float]],
        *,
        steps: int = 24,
        twist_deg: float = 0.0,
        profile_closed: bool = True,
        cap: bool = False,
    ) -> BMesh:
        """09.07 - 09.10: Sweep a 2D profile [(x, y), ...] along curve with variable radius, tilt, and twist."""
        prof = np.asarray(list(profile_points), dtype=np.float64)
        if prof.ndim != 2 or prof.shape[0] < 2:
            raise Agent3DError("E_INVALID_ARGUMENT", "Sweep profile requires at least 2 points")
        pts, rads, tilts = self.sample_uniform(steps)
        T, N, B = _parallel_transport_frames(pts)
        bm = BMesh(name=f"{self.name}_sweep")
        n_rings = len(pts)
        m = len(prof)
        rings = []
        for i in range(n_rings):
            frac = i / max(1, n_rings - 1)
            ang = tilts[i] + math.radians(float(twist_deg) * frac)
            ca, sa = math.cos(ang), math.sin(ang)
            ni = N[i] * ca + B[i] * sa
            bi = -N[i] * sa + B[i] * ca
            r = rads[i]
            ring = []
            for px, py in prof[:, :2]:
                world_p = pts[i] + (ni * float(px) + bi * float(py)) * r
                ring.append(bm.add_vert(world_p))
            rings.append(ring)
        ring_steps = n_rings if self.closed else n_rings - 1
        prof_steps = m if profile_closed else m - 1
        for i in range(ring_steps):
            ni_idx = (i + 1) % n_rings
            for j in range(prof_steps):
                nj_idx = (j + 1) % m
                bm.add_face([rings[i][j], rings[i][nj_idx], rings[ni_idx][nj_idx], rings[ni_idx][j]])
        if cap and not self.closed and profile_closed and m >= 3:
            bm.add_face(list(reversed(rings[0])))
            bm.add_face(rings[-1])
        bm.recalc_normals()
        return bm

    def bevel_profile(self, radius: float = 0.05, *, segments: int = 8, steps: int = 24, twist_deg: float = 0.0) -> BMesh:
        """09.09: Sweep a circular bevel profile along the curve."""
        segs = max(3, int(segments))
        angs = np.linspace(0.0, 2.0 * np.pi, segs, endpoint=False)
        prof = np.column_stack([np.cos(angs) * float(radius), np.sin(angs) * float(radius)])
        return self.sweep(prof, steps=steps, twist_deg=twist_deg, profile_closed=True, cap=not self.closed)

    def revolve(
        self,
        *,
        axis: Iterable[float] = (0.0, 0.0, 1.0),
        center: Iterable[float] = (0.0, 0.0, 0.0),
        angle_deg: float = 360.0,
        steps: int = 16,
        samples: int = 16,
    ) -> BMesh:
        """09.12: Revolve (lathe) curve around an axis."""
        pts, _, _ = self.sample_uniform(samples)
        bm = BMesh(name=f"{self.name}_revolve")
        pvs = [bm.add_vert(p) for p in pts]
        bm.spin(pvs, axis=axis, center=center, angle_deg=angle_deg, steps=steps)
        bm.recalc_normals()
        return bm

    def deform_mesh(self, bm: BMesh, *, axis: int = 0, samples: int = 64) -> BMesh:
        """09.13: Deform a BMesh along this curve along the specified local axis (0=X, 1=Y, 2=Z)."""
        pts, rads, tilts = self.sample_uniform(samples)
        _, N, B = _parallel_transport_frames(pts)
        out = BMesh.from_dict(bm.to_dict())
        if not out.verts:
            return out
        coords = np.array([v.co for v in out.verts], dtype=np.float64)
        vmin, vmax = float(coords[:, axis].min()), float(coords[:, axis].max())
        span = max(vmax - vmin, 1e-6)
        other_axes = [i for i in (0, 1, 2) if i != axis]
        ts = np.linspace(0.0, 1.0, len(pts))
        for v in out.verts:
            t = max(0.0, min(1.0, (float(v.co[axis]) - vmin) / span))
            p = np.array([np.interp(t, ts, pts[:, c]) for c in range(3)])
            nv = np.array([np.interp(t, ts, N[:, c]) for c in range(3)])
            bv = np.array([np.interp(t, ts, B[:, c]) for c in range(3)])
            r = float(np.interp(t, ts, rads))
            v.co = p + (_normalize(nv) * float(v.co[other_axes[0]]) + _normalize(bv) * float(v.co[other_axes[1]])) * r
        out.recalc_normals()
        return out


class PolylineCurve(CurveObject):
    def __init__(
        self,
        points: Iterable[Iterable[float]],
        *,
        radii: Iterable[float] | None = None,
        tilts: Iterable[float] | None = None,
        closed: bool = False,
        name: str = "polyline",
    ) -> None:
        super().__init__(closed=closed, name=name)
        self.points = np.asarray(list(points), dtype=np.float64)
        if self.points.ndim != 2 or self.points.shape[1] != 3:
            raise Agent3DError("E_INVALID_ARGUMENT", "Polyline points must have shape (N, 3)")
        n = len(self.points)
        self.radii = np.ones(n, dtype=np.float64) if radii is None else np.asarray(list(radii), dtype=np.float64)
        self.tilts = np.zeros(n, dtype=np.float64) if tilts is None else np.asarray(list(tilts), dtype=np.float64)

    def sample(self, count: int = 32) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n = len(self.points)
        if n <= 1:
            return self.points.copy(), self.radii.copy(), self.tilts.copy()
        ts = np.linspace(0.0, 1.0, n)
        uq = np.linspace(0.0, 1.0, max(2, int(count)), endpoint=not self.closed)
        out_p = np.column_stack([np.interp(uq, ts, self.points[:, c]) for c in range(3)])
        return out_p, np.interp(uq, ts, self.radii), np.interp(uq, ts, self.tilts)


@dataclass
class BezierPoint:
    co: np.ndarray
    handle_left: np.ndarray
    handle_right: np.ndarray
    radius: float = 1.0
    tilt: float = 0.0

    @classmethod
    def from_co(
        cls,
        co: Iterable[float],
        handle_left: Iterable[float] | None = None,
        handle_right: Iterable[float] | None = None,
        *,
        radius: float = 1.0,
        tilt: float = 0.0,
    ) -> "BezierPoint":
        p = _vec3(co)
        hl = _vec3(handle_left) if handle_left is not None else p.copy()
        hr = _vec3(handle_right) if handle_right is not None else p.copy()
        return cls(p, hl, hr, radius=float(radius), tilt=float(tilt))


class BezierSpline(CurveObject):
    """09.01: Cubic Bézier spline with editable left/right handles, radius, and tilt."""

    def __init__(self, points: list[BezierPoint | Iterable[float]], *, closed: bool = False, name: str = "bezier") -> None:
        super().__init__(closed=closed, name=name)
        pts: list[BezierPoint] = []
        for it in points:
            pts.append(it if isinstance(it, BezierPoint) else BezierPoint.from_co(it))
        if len(pts) < 2:
            raise Agent3DError("E_INVALID_ARGUMENT", "BezierSpline requires at least 2 points")
        # Auto-smooth zero-length handles
        n = len(pts)
        for i, bp in enumerate(pts):
            if np.allclose(bp.handle_left, bp.co) and np.allclose(bp.handle_right, bp.co):
                prev_p = pts[(i - 1) % n].co if (i > 0 or closed) else bp.co
                next_p = pts[(i + 1) % n].co if (i < n - 1 or closed) else bp.co
                tangent = (next_p - prev_p) * 0.25
                bp.handle_left = bp.co - tangent
                bp.handle_right = bp.co + tangent
        self.points = pts

    def sample(self, count: int = 32) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n_segs = len(self.points) if self.closed else len(self.points) - 1
        per_seg = max(2, int(math.ceil(count / max(1, n_segs))))
        out_p, out_r, out_t = [], [], []
        for s in range(n_segs):
            a = self.points[s]
            b = self.points[(s + 1) % len(self.points)]
            ts = np.linspace(0.0, 1.0, per_seg, endpoint=(s == n_segs - 1 and not self.closed))
            for t in ts:
                u = 1.0 - t
                p = (u**3) * a.co + 3 * (u**2) * t * a.handle_right + 3 * u * (t**2) * b.handle_left + (t**3) * b.co
                out_p.append(p)
                out_r.append(u * a.radius + t * b.radius)
                out_t.append(u * a.tilt + t * b.tilt)
        return np.array(out_p, dtype=np.float64), np.array(out_r, dtype=np.float64), np.array(out_t, dtype=np.float64)


class BSpline(CurveObject):
    """09.02: Uniform/clamped B-Spline curve using Cox-de Boor basis."""

    def __init__(self, control_points: Iterable[Iterable[float]], *, degree: int = 3, closed: bool = False, name: str = "bspline") -> None:
        super().__init__(closed=closed, name=name)
        pts = np.asarray(list(control_points), dtype=np.float64)
        if len(pts) < 2:
            raise Agent3DError("E_INVALID_ARGUMENT", "BSpline requires at least 2 control points")
        self.control_points = pts
        self.degree = min(int(degree), len(pts) - 1)

    def sample(self, count: int = 32) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        pts = np.vstack([self.control_points, self.control_points[: self.degree]]) if self.closed else self.control_points
        n = len(pts)
        knots = _open_uniform_knots(n, self.degree)
        us = np.linspace(0.0, 1.0, max(2, int(count)), endpoint=not self.closed)
        out = np.zeros((len(us), 3), dtype=np.float64)
        for k, u in enumerate(us):
            total = np.zeros(3, dtype=np.float64)
            for i in range(n):
                total += _bspline_basis(i, self.degree, float(u), knots) * pts[i]
            out[k] = total
        return out, np.ones(len(us), dtype=np.float64), np.zeros(len(us), dtype=np.float64)


class NURBSCurve(CurveObject):
    """09.03: Rational NURBS curve with per-control-point weights and custom knots."""

    def __init__(
        self,
        control_points: Iterable[Iterable[float]],
        *,
        weights: Iterable[float] | None = None,
        degree: int = 3,
        knots: Iterable[float] | None = None,
        closed: bool = False,
        name: str = "nurbs",
    ) -> None:
        super().__init__(closed=closed, name=name)
        pts = np.asarray(list(control_points), dtype=np.float64)
        if len(pts) < 2:
            raise Agent3DError("E_INVALID_ARGUMENT", "NURBSCurve requires at least 2 control points")
        self.control_points = pts
        self.degree = min(int(degree), len(pts) - 1)
        self.weights = np.ones(len(pts), dtype=np.float64) if weights is None else np.asarray(list(weights), dtype=np.float64)
        self.knots = np.asarray(list(knots), dtype=np.float64) if knots is not None else _open_uniform_knots(len(pts), self.degree)

    def sample(self, count: int = 32) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n = len(self.control_points)
        u0, u1 = float(self.knots[self.degree]), float(self.knots[n])
        us = np.linspace(u0, u1, max(2, int(count)), endpoint=not self.closed)
        out = np.zeros((len(us), 3), dtype=np.float64)
        for k, u in enumerate(us):
            num = np.zeros(3, dtype=np.float64)
            den = 0.0
            for i in range(n):
                bw = _bspline_basis(i, self.degree, float(u), self.knots) * self.weights[i]
                num += bw * self.control_points[i]
                den += bw
            out[k] = num / max(den, 1e-12)
        return out, np.ones(len(us), dtype=np.float64), np.zeros(len(us), dtype=np.float64)


class NURBSSurface:
    """09.04: Tensor-product rational NURBS surface converting cleanly to a pure-quad BMesh."""

    def __init__(
        self,
        grid_points: Iterable[Iterable[Iterable[float]]],
        *,
        weights: np.ndarray | None = None,
        degree_u: int = 2,
        degree_v: int = 2,
        name: str = "nurbs_surface",
    ) -> None:
        self.grid = np.asarray(list(grid_points), dtype=np.float64)
        if self.grid.ndim != 3 or self.grid.shape[2] != 3:
            raise Agent3DError("E_INVALID_ARGUMENT", "NURBSSurface grid must have shape (Nu, Nv, 3)")
        nu, nv, _ = self.grid.shape
        self.degree_u = min(int(degree_u), nu - 1)
        self.degree_v = min(int(degree_v), nv - 1)
        self.weights = np.ones((nu, nv), dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
        self.knots_u = _open_uniform_knots(nu, self.degree_u)
        self.knots_v = _open_uniform_knots(nv, self.degree_v)
        self.name = name

    def evaluate(self, u: float, v: float) -> np.ndarray:
        nu, nv, _ = self.grid.shape
        bu = np.array([_bspline_basis(i, self.degree_u, u, self.knots_u) for i in range(nu)])
        bv = np.array([_bspline_basis(j, self.degree_v, v, self.knots_v) for j in range(nv)])
        num = np.zeros(3, dtype=np.float64)
        den = 0.0
        for i in range(nu):
            if bu[i] == 0.0:
                continue
            for j in range(nv):
                if bv[j] == 0.0:
                    continue
                bw = bu[i] * bv[j] * self.weights[i, j]
                num += bw * self.grid[i, j]
                den += bw
        return num / max(den, 1e-12)

    def to_bmesh(self, res_u: int = 12, res_v: int = 12) -> BMesh:
        us = np.linspace(0.0, 1.0, max(2, int(res_u)))
        vs = np.linspace(0.0, 1.0, max(2, int(res_v)))
        bm = BMesh(name=self.name)
        vgrid = [[bm.add_vert(self.evaluate(float(u), float(v))) for v in vs] for u in us]
        for i in range(len(us) - 1):
            for j in range(len(vs) - 1):
                bm.add_face(
                    [vgrid[i][j], vgrid[i + 1][j], vgrid[i + 1][j + 1], vgrid[i][j + 1]],
                    uvs=[(i / (len(us) - 1), j / (len(vs) - 1)), ((i + 1) / (len(us) - 1), j / (len(vs) - 1)), ((i + 1) / (len(us) - 1), (j + 1) / (len(vs) - 1)), (i / (len(us) - 1), (j + 1) / (len(vs) - 1))],
                )
        bm.recalc_normals()
        return bm


class CatmullRomSpline(CurveObject):
    """09.05: Centripetal Catmull-Rom interpolating spline."""

    def __init__(self, points: Iterable[Iterable[float]], *, closed: bool = False, alpha: float = 0.5, name: str = "catmull_rom") -> None:
        super().__init__(closed=closed, name=name)
        self.points = np.asarray(list(points), dtype=np.float64)
        if len(self.points) < 2:
            raise Agent3DError("E_INVALID_ARGUMENT", "CatmullRomSpline requires at least 2 points")
        self.alpha = float(alpha)

    def sample(self, count: int = 32) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        pts = self.points
        n = len(pts)
        n_segs = n if self.closed else n - 1
        per_seg = max(2, int(math.ceil(count / max(1, n_segs))))
        out: list[np.ndarray] = []

        def _get(idx: int) -> np.ndarray:
            if self.closed:
                return pts[idx % n]
            return pts[max(0, min(n - 1, idx))]

        for s in range(n_segs):
            p0, p1, p2, p3 = _get(s - 1), _get(s), _get(s + 1), _get(s + 2)
            ts = np.linspace(0.0, 1.0, per_seg, endpoint=(s == n_segs - 1 and not self.closed))
            for t in ts:
                t2, t3 = t * t, t * t * t
                pt = 0.5 * (
                    (2 * p1)
                    + (-p0 + p2) * t
                    + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2
                    + (-p0 + 3 * p1 - 3 * p2 + p3) * t3
                )
                out.append(pt)
        arr = np.array(out, dtype=np.float64)
        return arr, np.ones(len(arr), dtype=np.float64), np.zeros(len(arr), dtype=np.float64)


def loft_curves(curves: list[CurveObject], *, steps: int = 16, closed_v: bool = False, name: str = "loft") -> BMesh:
    """09.11: Loft a quad surface across two or more curves."""
    if len(curves) < 2:
        raise Agent3DError("E_INVALID_ARGUMENT", "loft_curves requires at least 2 curves")
    bm = BMesh(name=name)
    rings = []
    for c in curves:
        pts, _, _ = c.sample_uniform(steps)
        rings.append([bm.add_vert(p) for p in pts])
    m = len(rings[0])
    n_c = len(rings)
    for i in range(n_c - 1):
        for j in range(m - 1):
            bm.add_face([rings[i][j], rings[i][j + 1], rings[i + 1][j + 1], rings[i + 1][j]])
        if closed_v and m >= 3:
            bm.add_face([rings[i][-1], rings[i][0], rings[i + 1][0], rings[i + 1][-1]])
    bm.recalc_normals()
    return bm


def _closest_segment_pair(p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, p4: np.ndarray) -> tuple[np.ndarray, float]:
    d1 = p2 - p1
    d2 = p4 - p3
    r = p1 - p3
    a = float(np.dot(d1, d1))
    e = float(np.dot(d2, d2))
    f = float(np.dot(d2, r))
    if a <= 1e-12 and e <= 1e-12:
        return 0.5 * (p1 + p3), float(np.linalg.norm(p1 - p3))
    if a <= 1e-12:
        s = 0.0
        t = max(0.0, min(1.0, f / e))
    else:
        c = float(np.dot(d1, r))
        if e <= 1e-12:
            t = 0.0
            s = max(0.0, min(1.0, -c / a))
        else:
            b = float(np.dot(d1, d2))
            denom = a * e - b * b
            s = max(0.0, min(1.0, (b * f - c * e) / denom)) if abs(denom) > 1e-12 else 0.0
            t = (b * s + f) / e
            if t < 0.0:
                t = 0.0
                s = max(0.0, min(1.0, -c / a))
            elif t > 1.0:
                t = 1.0
                s = max(0.0, min(1.0, (b - c) / a))
    c1 = p1 + d1 * s
    c2 = p3 + d2 * t
    return 0.5 * (c1 + c2), float(np.linalg.norm(c1 - c2))


def intersect_curves(curve_a: CurveObject, curve_b: CurveObject, *, tolerance: float = 0.05, samples: int = 128) -> list[list[float]]:
    """09.14: Find intersection points between two 3D curves with segment-pair refinement."""
    pa, _, _ = curve_a.sample_uniform(samples)
    pb, _, _ = curve_b.sample_uniform(samples)
    tree = cKDTree(pb)
    dists, idxs = tree.query(pa, k=1)
    hits = np.where(dists <= float(tolerance))[0]
    clusters: list[tuple[float, list[float]]] = []
    for hi in hits:
        bj = int(idxs[hi])
        ia0, ia1 = max(0, hi - 1), min(len(pa) - 1, hi + 1)
        ib0, ib1 = max(0, bj - 1), min(len(pb) - 1, bj + 1)
        best_mid = 0.5 * (pa[hi] + pb[bj])
        best_d = float(dists[hi])
        for s_a in ((ia0, hi), (hi, ia1)):
            if s_a[0] == s_a[1]:
                continue
            for s_b in ((ib0, bj), (bj, ib1)):
                if s_b[0] == s_b[1]:
                    continue
                mid, d = _closest_segment_pair(pa[s_a[0]], pa[s_a[1]], pb[s_b[0]], pb[s_b[1]])
                if d < best_d:
                    best_d = d
                    best_mid = mid
        if best_d <= float(tolerance):
            pt_list = [round(float(x), 6) for x in best_mid]
            if not clusters or float(np.linalg.norm(best_mid - np.asarray(clusters[-1][1]))) > float(tolerance) * 2.0:
                clusters.append((best_d, pt_list))
            elif best_d < clusters[-1][0]:
                clusters[-1] = (best_d, pt_list)
    return [pt for _, pt in clusters]


def circle_curve(radius: float = 0.05, *, segments: int = 16, z: float = 0.0) -> PolylineCurve:
    ang = np.linspace(0.0, 2.0 * np.pi, max(3, int(segments)), endpoint=False)
    pts = np.column_stack([np.cos(ang) * radius, np.sin(ang) * radius, np.full_like(ang, z)])
    return PolylineCurve(pts, closed=True, name="circle")


# ---------------------------------------------------------------------------
# SVG Import (09.16)
# ---------------------------------------------------------------------------

_PATH_TOKEN_RE = re.compile(r"[MmLlHhVvCcQqZz]|[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def import_svg(svg_source: str | Path, *, scale: float = 0.01) -> list[CurveObject]:
    """09.16: Parse SVG XML string or file path into CurveObject primitives."""
    if isinstance(svg_source, Path) or (isinstance(svg_source, str) and not svg_source.lstrip().startswith("<") and Path(svg_source).is_file()):
        xml_text = Path(svg_source).read_text(encoding="utf-8")
    else:
        xml_text = str(svg_source)
    root = ET.fromstring(xml_text)
    curves: list[CurveObject] = []

    for elem in root.iter():
        tag = elem.tag.split("}")[-1].lower()
        if tag == "path" and elem.attrib.get("d"):
            tokens = _PATH_TOKEN_RE.findall(elem.attrib["d"])
            idx = 0
            cmd = "M"
            cur = np.zeros(2, dtype=np.float64)
            start = cur.copy()
            pts: list[np.ndarray] = []
            closed = False
            while idx < len(tokens):
                tok = tokens[idx]
                if tok.isalpha():
                    cmd = tok
                    idx += 1
                    if cmd in ("Z", "z"):
                        closed = True
                        cur = start.copy()
                    continue
                if cmd in ("M", "m", "L", "l"):
                    x, y = float(tokens[idx]), float(tokens[idx + 1])
                    idx += 2
                    nxt = np.array([x, y]) if cmd.isupper() else cur + np.array([x, y])
                    if cmd in ("M", "m"):
                        if len(pts) >= 2:
                            curves.append(PolylineCurve(np.array([[p[0] * scale, -p[1] * scale, 0.0] for p in pts]), closed=closed))
                            pts = []
                            closed = False
                        start = nxt.copy()
                        cmd = "L" if cmd == "M" else "l"
                    cur = nxt
                    pts.append(cur.copy())
                elif cmd in ("H", "h"):
                    x = float(tokens[idx])
                    idx += 1
                    cur = np.array([x if cmd.isupper() else cur[0] + x, cur[1]])
                    pts.append(cur.copy())
                elif cmd in ("V", "v"):
                    y = float(tokens[idx])
                    idx += 1
                    cur = np.array([cur[0], y if cmd.isupper() else cur[1] + y])
                    pts.append(cur.copy())
                elif cmd in ("C", "c"):
                    nums = [float(tokens[idx + k]) for k in range(6)]
                    idx += 6
                    p1 = np.array(nums[0:2]) if cmd.isupper() else cur + np.array(nums[0:2])
                    p2 = np.array(nums[2:4]) if cmd.isupper() else cur + np.array(nums[2:4])
                    p3 = np.array(nums[4:6]) if cmd.isupper() else cur + np.array(nums[4:6])
                    for t in np.linspace(0.0, 1.0, 8)[1:]:
                        u = 1.0 - t
                        pts.append((u**3) * cur + 3 * (u**2) * t * p1 + 3 * u * (t**2) * p2 + (t**3) * p3)
                    cur = p3
                elif cmd in ("Q", "q"):
                    nums = [float(tokens[idx + k]) for k in range(4)]
                    idx += 4
                    p1 = np.array(nums[0:2]) if cmd.isupper() else cur + np.array(nums[0:2])
                    p2 = np.array(nums[2:4]) if cmd.isupper() else cur + np.array(nums[2:4])
                    for t in np.linspace(0.0, 1.0, 6)[1:]:
                        u = 1.0 - t
                        pts.append((u**2) * cur + 2 * u * t * p1 + (t**2) * p2)
                    cur = p2
                else:
                    idx += 1
            if len(pts) >= 2:
                curves.append(PolylineCurve(np.array([[p[0] * scale, -p[1] * scale, 0.0] for p in pts]), closed=closed))

        elif tag in ("polyline", "polygon") and elem.attrib.get("points"):
            vals = [float(v) for v in re.findall(r"[-+]?(?:\d+\.?\d*|\.\d+)", elem.attrib["points"])]
            pts3 = [[vals[i] * scale, -vals[i + 1] * scale, 0.0] for i in range(0, len(vals) - 1, 2)]
            if len(pts3) >= 2:
                curves.append(PolylineCurve(pts3, closed=(tag == "polygon")))

        elif tag == "rect":
            x, y = float(elem.attrib.get("x", 0)), float(elem.attrib.get("y", 0))
            w, h = float(elem.attrib.get("width", 1)), float(elem.attrib.get("height", 1))
            pts3 = [[x * scale, -y * scale, 0], [(x + w) * scale, -y * scale, 0], [(x + w) * scale, -(y + h) * scale, 0], [x * scale, -(y + h) * scale, 0]]
            curves.append(PolylineCurve(pts3, closed=True))

        elif tag == "circle":
            cx, cy = float(elem.attrib.get("cx", 0)), float(elem.attrib.get("cy", 0))
            r = float(elem.attrib.get("r", 1))
            ang = np.linspace(0, 2 * np.pi, 24, endpoint=False)
            pts3 = np.column_stack([(cx + np.cos(ang) * r) * scale, -(cy + np.sin(ang) * r) * scale, np.zeros_like(ang)])
            curves.append(PolylineCurve(pts3, closed=True))
    return curves


# ---------------------------------------------------------------------------
# 3D Text Geometry (09.17)
# ---------------------------------------------------------------------------

def _bitmap_to_3d_bmesh(mask: np.ndarray, *, pixel_size: float = 0.04, depth: float = 0.1, name: str = "text3d") -> BMesh:
    """Convert a 2D boolean glyph mask into clean extruded voxel-free front/back/side quad geometry."""
    bm = BMesh(name=name)
    h, w = mask.shape
    half_d = float(depth) * 0.5
    for r in range(h):
        for c in range(w):
            if not mask[r, c]:
                continue
            x0, x1 = c * pixel_size, (c + 1) * pixel_size
            y0, y1 = (h - r - 1) * pixel_size, (h - r) * pixel_size
            v00f = bm.add_vert((x0, y0, half_d))
            v10f = bm.add_vert((x1, y0, half_d))
            v11f = bm.add_vert((x1, y1, half_d))
            v01f = bm.add_vert((x0, y1, half_d))
            v00b = bm.add_vert((x0, y0, -half_d))
            v10b = bm.add_vert((x1, y0, -half_d))
            v11b = bm.add_vert((x1, y1, -half_d))
            v01b = bm.add_vert((x0, y1, -half_d))
            bm.add_face([v00f, v10f, v11f, v01f])
            bm.add_face([v01b, v11b, v10b, v00b])
            if r == 0 or not mask[r - 1, c]:
                bm.add_face([v01f, v11f, v11b, v01b])
            if r == h - 1 or not mask[r + 1, c]:
                bm.add_face([v00b, v10b, v10f, v00f])
            if c == 0 or not mask[r, c - 1]:
                bm.add_face([v00b, v00f, v01f, v01b])
            if c == w - 1 or not mask[r, c + 1]:
                bm.add_face([v10f, v10b, v11b, v11f])
    bm.merge_by_distance(1e-6)
    bm.recalc_normals()
    return bm


def text_3d(text: str, *, font_path: str | Path | None = None, size: float = 1.0, depth: float = 0.1, resolution: int = 16) -> BMesh:
    """09.17: Generate extruded 3D text geometry using PIL ImageFont (with deterministic built-in fallback)."""
    from PIL import Image, ImageDraw, ImageFont

    if not text:
        raise Agent3DError("E_INVALID_ARGUMENT", "text_3d requires non-empty text")
    px_h = max(8, min(32, int(resolution)))
    font = None
    if font_path is not None:
        font = ImageFont.truetype(str(font_path), size=px_h)
    else:
        for cand in (
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        ):
            if Path(cand).is_file():
                font = ImageFont.truetype(cand, size=px_h)
                break
        if font is None:
            font = ImageFont.load_default()
    tmp = Image.new("L", (max(16, px_h * len(text) + 8), px_h + 8), 0)
    draw = ImageDraw.Draw(tmp)
    draw.text((2, 2), text, fill=255, font=font)
    arr = np.asarray(tmp) > 100
    rows = np.any(arr, axis=1)
    cols = np.any(arr, axis=0)
    if not np.any(rows) or not np.any(cols):
        return BMesh.create_cube((size, size * 0.2, depth), name="text3d")
    r0, r1 = np.where(rows)[0][[0, -1]]
    c0, c1 = np.where(cols)[0][[0, -1]]
    cropped = arr[r0 : r1 + 1, c0 : c1 + 1]
    pixel_sz = float(size) / max(1, cropped.shape[0])
    return _bitmap_to_3d_bmesh(cropped, pixel_size=pixel_sz, depth=depth, name=f"text_{text[:12]}")
