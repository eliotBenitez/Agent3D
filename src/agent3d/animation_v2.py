"""Animation Engine v2 for Agent3D (Section 16: 16.01 - 16.23).

Provides arbitrary numeric property animation, F-Curves with exact cubic Bézier
handles (AUTO, AUTO_CLAMPED, ALIGNED, VECTOR, FREE), interpolation/extrapolation,
F-Curve Modifiers (Noise, Cycles, Generator, Limits), multi-slot Actions,
NLA Tracks/Strips (Override/Additive/Subtract/Multiply blending), Time Remapping,
Motion Paths, Subframe Evaluation, Timeline Markers & Camera Cuts, Animation
Baking, and lifted duration/clip limits. Zero Blender/Bob dependency.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable

from agent3d.errors import Agent3DError

ANIMATION_MAX_FRAMES = 10_000_000
ANIMATION_MAX_CLIPS = 10_000

VALID_INTERPOLATIONS = ("CONSTANT", "LINEAR", "BEZIER", "EASE_IN", "EASE_OUT", "EASE_IN_OUT")
VALID_EXTRAPOLATIONS = ("CONSTANT", "LINEAR")
VALID_HANDLE_TYPES = ("AUTO", "AUTO_CLAMPED", "ALIGNED", "VECTOR", "FREE")
VALID_MODIFIER_KINDS = ("noise", "cycles", "generator", "limits")
VALID_CYCLE_MODES = ("NONE", "REPEAT", "REPEAT_OFFSET", "MIRROR")
VALID_BLEND_TYPES = ("REPLACE", "ADD", "SUBTRACT", "MULTIPLY")
VALID_TARGET_TYPES = ("object", "material", "geo_nodes", "modifier", "light", "world", "camera", "armature", "custom")


# ---------------------------------------------------------------------------
# Deterministic value noise for F-Curve Noise modifier
# ---------------------------------------------------------------------------

def _hash_1d(i: int, seed: int = 0) -> float:
    n = (i * 374761393 + seed * 668265263) & 0xFFFFFFFF
    n = ((n ^ (n >> 13)) * 1274126177) & 0xFFFFFFFF
    n = n ^ (n >> 16)
    return (n / 2147483647.5) - 1.0  # [-1, 1]


def _smooth_noise_1d(x: float, seed: int = 0) -> float:
    i0 = math.floor(x)
    f = x - i0
    u = f * f * (3.0 - 2.0 * f)
    return _hash_1d(i0, seed) * (1.0 - u) + _hash_1d(i0 + 1, seed) * u


def _fbm_1d(x: float, depth: int = 1, seed: int = 0) -> float:
    total = 0.0
    amp = 1.0
    freq = 1.0
    norm = 0.0
    for oct_idx in range(max(1, int(depth))):
        total += amp * _smooth_noise_1d(x * freq, seed=seed + oct_idx * 31)
        norm += amp
        amp *= 0.5
        freq *= 2.0
    return total / norm if norm > 0 else 0.0


# ---------------------------------------------------------------------------
# Cubic Bézier solver (exact X(t) = frame root finding)
# ---------------------------------------------------------------------------

def _bezier_eval(p0: float, p1: float, p2: float, p3: float, t: float) -> float:
    u = 1.0 - t
    return u * u * u * p0 + 3.0 * u * u * t * p1 + 3.0 * u * t * t * p2 + t * t * t * p3


def _bezier_deriv(p0: float, p1: float, p2: float, p3: float, t: float) -> float:
    u = 1.0 - t
    return 3.0 * u * u * (p1 - p0) + 6.0 * u * t * (p2 - p1) + 3.0 * t * t * (p3 - p2)


def _solve_bezier_t(x0: float, x1: float, x2: float, x3: float, x: float) -> float:
    """Solve B_x(t) = x on t in [0, 1] using clamped Newton-Raphson + bisection fallback."""
    if x <= x0:
        return 0.0
    if x >= x3:
        return 1.0
    # Clamp interior control points for monotonicity (standard Blender/glTF behavior)
    span = max(1e-12, x3 - x0)
    cx1 = max(x0, min(x3, x1))
    cx2 = max(x0, min(x3, x2))
    t = (x - x0) / span
    for _ in range(10):
        err = _bezier_eval(x0, cx1, cx2, x3, t) - x
        if abs(err) < 1e-9:
            return max(0.0, min(1.0, t))
        d = _bezier_deriv(x0, cx1, cx2, x3, t)
        if abs(d) < 1e-9:
            break
        t = max(0.0, min(1.0, t - err / d))
    # Bisection fallback guarantees convergence
    lo, hi = 0.0, 1.0
    for _ in range(32):
        mid = 0.5 * (lo + hi)
        if _bezier_eval(x0, cx1, cx2, x3, mid) < x:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# ---------------------------------------------------------------------------
# Keyframe & F-Curve Modifiers
# ---------------------------------------------------------------------------

@dataclass
class Keyframe:
    """Single keyframe point on an F-Curve (16.02 - 16.05)."""

    frame: float
    value: float
    interpolation: str = "BEZIER"
    handle_left: tuple[float, float] | None = None
    handle_right: tuple[float, float] | None = None
    handle_left_type: str = "AUTO"
    handle_right_type: str = "AUTO"

    def __post_init__(self) -> None:
        self.frame = float(self.frame)
        self.value = float(self.value)
        self.interpolation = str(self.interpolation).upper()
        if self.interpolation not in VALID_INTERPOLATIONS:
            raise Agent3DError("E_INVALID_ARGUMENT", f"Invalid interpolation: {self.interpolation!r}")
        self.handle_left_type = str(self.handle_left_type).upper()
        self.handle_right_type = str(self.handle_right_type).upper()
        if self.handle_left_type not in VALID_HANDLE_TYPES:
            raise Agent3DError("E_INVALID_ARGUMENT", f"Invalid handle_left_type: {self.handle_left_type!r}")
        if self.handle_right_type not in VALID_HANDLE_TYPES:
            raise Agent3DError("E_INVALID_ARGUMENT", f"Invalid handle_right_type: {self.handle_right_type!r}")
        if self.handle_left is not None:
            self.handle_left = (float(self.handle_left[0]), float(self.handle_left[1]))
        if self.handle_right is not None:
            self.handle_right = (float(self.handle_right[0]), float(self.handle_right[1]))

    def set_handles(
        self,
        *,
        left: tuple[float, float] | None = None,
        right: tuple[float, float] | None = None,
        left_type: str | None = None,
        right_type: str | None = None,
    ) -> None:
        """Explicitly set handle coordinates, maintaining ALIGNED colinearity when requested."""
        if left_type is not None:
            lt = left_type.upper()
            if lt not in VALID_HANDLE_TYPES:
                raise Agent3DError("E_INVALID_ARGUMENT", f"Invalid handle type: {lt!r}")
            self.handle_left_type = lt
        if right_type is not None:
            rt = right_type.upper()
            if rt not in VALID_HANDLE_TYPES:
                raise Agent3DError("E_INVALID_ARGUMENT", f"Invalid handle type: {rt!r}")
            self.handle_right_type = rt
        if left is not None:
            self.handle_left = (float(left[0]), float(left[1]))
            if self.handle_left_type == "ALIGNED" and self.handle_right is not None:
                dx = self.frame - self.handle_left[0]
                dy = self.value - self.handle_left[1]
                ln = math.hypot(dx, dy)
                rln = math.hypot(self.handle_right[0] - self.frame, self.handle_right[1] - self.value)
                if ln > 1e-12:
                    self.handle_right = (self.frame + dx / ln * rln, self.value + dy / ln * rln)
        if right is not None:
            self.handle_right = (float(right[0]), float(right[1]))
            if self.handle_right_type == "ALIGNED" and self.handle_left is not None:
                dx = self.handle_right[0] - self.frame
                dy = self.handle_right[1] - self.value
                ln = math.hypot(dx, dy)
                lln = math.hypot(self.frame - self.handle_left[0], self.value - self.handle_left[1])
                if ln > 1e-12:
                    self.handle_left = (self.frame - dx / ln * lln, self.value - dy / ln * lln)

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame": self.frame,
            "value": self.value,
            "interpolation": self.interpolation,
            "handle_left": list(self.handle_left) if self.handle_left is not None else None,
            "handle_right": list(self.handle_right) if self.handle_right is not None else None,
            "handle_left_type": self.handle_left_type,
            "handle_right_type": self.handle_right_type,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Keyframe":
        return cls(
            frame=data["frame"],
            value=data["value"],
            interpolation=data.get("interpolation", "BEZIER"),
            handle_left=tuple(data["handle_left"]) if data.get("handle_left") is not None else None,
            handle_right=tuple(data["handle_right"]) if data.get("handle_right") is not None else None,
            handle_left_type=data.get("handle_left_type", "AUTO"),
            handle_right_type=data.get("handle_right_type", "AUTO"),
        )


@dataclass
class FCurveModifier:
    """Procedural F-Curve modifier (16.06, 16.07): noise, cycles, generator, limits."""

    kind: str
    params: dict[str, Any] = field(default_factory=dict)
    mute: bool = False
    influence: float = 1.0

    def __post_init__(self) -> None:
        self.kind = str(self.kind).lower()
        if self.kind not in VALID_MODIFIER_KINDS:
            raise Agent3DError("E_INVALID_ARGUMENT", f"Unknown F-Curve modifier kind: {self.kind!r}")
        if self.kind == "cycles":
            for mk in ("mode", "mode_before", "mode_after"):
                if mk in self.params and self.params[mk] is not None:
                    mode_val = str(self.params[mk]).upper()
                    if mode_val not in VALID_CYCLE_MODES:
                        raise Agent3DError(
                            "E_INVALID_ARGUMENT",
                            f"Invalid cycle {mk}: {self.params[mk]!r}. Expected one of {VALID_CYCLE_MODES}",
                        )
                    self.params[mk] = mode_val
        self.influence = max(0.0, min(1.0, float(self.influence)))

    def apply_value(self, frame: float, value: float, *, base_eval: Callable[[float], float] | None = None) -> float:
        if self.mute or self.influence <= 0.0:
            return value
        out = value
        p = self.params
        if self.kind == "noise":
            scale = max(1e-6, float(p.get("scale", 10.0)))
            strength = float(p.get("strength", 1.0))
            phase = float(p.get("phase", 0.0))
            offset = float(p.get("offset", 0.0))
            depth = int(p.get("depth", 1))
            seed = int(p.get("seed", 0))
            blend = str(p.get("blend_type", "REPLACE")).upper()
            n = _fbm_1d((frame + phase) / scale, depth=depth, seed=seed) * strength + offset
            if blend == "MULTIPLY":
                out = value * (1.0 + n)
            else:
                out = value + n
        elif self.kind == "generator":
            coeffs = p.get("coefficients", [0.0, 1.0])
            poly = sum(float(c) * (frame ** idx) for idx, c in enumerate(coeffs))
            if p.get("additive", False):
                out = value + poly
            else:
                out = poly
        elif self.kind == "limits":
            min_x = p.get("min_x")
            max_x = p.get("max_x")
            if min_x is not None and frame < float(min_x) and base_eval is not None:
                out = base_eval(float(min_x))
            elif max_x is not None and frame > float(max_x) and base_eval is not None:
                out = base_eval(float(max_x))
            min_y = p.get("min_y")
            max_y = p.get("max_y")
            if min_y is not None:
                out = max(float(min_y), out)
            if max_y is not None:
                out = min(float(max_y), out)
        return value + (out - value) * self.influence

    def remap_cycle_frame(self, frame: float, f0: float, f1: float, v0: float, v1: float) -> tuple[float, float]:
        """Return (remapped_frame, value_offset) for a 'cycles' modifier."""
        if self.mute or self.kind != "cycles":
            return frame, 0.0
        span = f1 - f0
        if span <= 1e-12:
            return frame, 0.0
        p = self.params
        if frame < f0:
            mode = str(p.get("mode_before", p.get("mode", "REPEAT"))).upper()
            if mode == "NONE":
                return frame, 0.0
            rel = frame - f0
            cyc = math.floor(rel / span)  # negative integer
            pos = rel - cyc * span
            if mode == "MIRROR" and (abs(cyc) % 2 == 1):
                return f1 - pos, 0.0
            if mode == "REPEAT_OFFSET":
                return f0 + pos, cyc * (v1 - v0)
            return f0 + pos, 0.0
        if frame > f1:
            mode = str(p.get("mode_after", p.get("mode", "REPEAT"))).upper()
            if mode == "NONE":
                return frame, 0.0
            rel = frame - f0
            cyc = math.floor(rel / span)
            pos = rel - cyc * span
            if mode == "MIRROR" and (cyc % 2 == 1):
                return f1 - pos, 0.0
            if mode == "REPEAT_OFFSET":
                return f0 + pos, cyc * (v1 - v0)
            return f0 + pos, 0.0
        return frame, 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "params": dict(self.params),
            "mute": self.mute,
            "influence": self.influence,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "FCurveModifier":
        return cls(
            kind=data["kind"],
            params=dict(data.get("params") or {}),
            mute=bool(data.get("mute", False)),
            influence=float(data.get("influence", 1.0)),
        )


# ---------------------------------------------------------------------------
# F-Curve
# ---------------------------------------------------------------------------

class FCurve:
    """Single scalar animation curve with keyframes, handles, extrapolation, and modifiers."""

    def __init__(
        self,
        data_path: str,
        *,
        array_index: int | None = None,
        extrapolation: str = "CONSTANT",
    ) -> None:
        self.data_path = str(data_path)
        self.array_index = array_index
        ext = str(extrapolation).upper()
        if ext not in VALID_EXTRAPOLATIONS:
            raise Agent3DError("E_INVALID_ARGUMENT", f"Invalid extrapolation: {ext!r}")
        self.extrapolation = ext
        self.keyframes: list[Keyframe] = []
        self.modifiers: list[FCurveModifier] = []
        self.mute: bool = False

    @property
    def interpolation(self) -> str:
        if not self.keyframes:
            return "BEZIER"
        return self.keyframes[0].interpolation

    @interpolation.setter
    def interpolation(self, mode: str) -> None:
        m = str(mode).upper()
        if m not in VALID_INTERPOLATIONS:
            raise Agent3DError("E_INVALID_ARGUMENT", f"Invalid interpolation: {m!r}")
        for kf in self.keyframes:
            kf.interpolation = m
        self.recompute_handles()

    def insert(
        self,
        frame: float,
        value: float,
        *,
        interpolation: str = "BEZIER",
        handle_type: str = "AUTO",
    ) -> Keyframe:
        f = float(frame)
        v = float(value)
        for kf in self.keyframes:
            if abs(kf.frame - f) < 1e-9:
                kf.value = v
                kf.interpolation = interpolation.upper()
                kf.handle_left_type = handle_type.upper()
                kf.handle_right_type = handle_type.upper()
                self.recompute_handles()
                return kf
        kf = Keyframe(
            frame=f,
            value=v,
            interpolation=interpolation,
            handle_left_type=handle_type,
            handle_right_type=handle_type,
        )
        self.keyframes.append(kf)
        self.keyframes.sort(key=lambda k: k.frame)
        self.recompute_handles()
        return kf

    def remove(self, frame: float, *, tolerance: float = 1e-6) -> bool:
        for idx, kf in enumerate(self.keyframes):
            if abs(kf.frame - float(frame)) <= tolerance:
                del self.keyframes[idx]
                self.recompute_handles()
                return True
        return False

    def add_modifier(
        self,
        kind: str,
        *,
        mute: bool = False,
        influence: float = 1.0,
        **params: Any,
    ) -> FCurveModifier:
        mod = FCurveModifier(kind=kind, params=params, mute=mute, influence=influence)
        self.modifiers.append(mod)
        return mod

    def recompute_handles(self) -> None:
        """Compute AUTO, AUTO_CLAMPED, VECTOR, and ALIGNED handles (16.04)."""
        n = len(self.keyframes)
        if n == 0:
            return
        for i, kf in enumerate(self.keyframes):
            prev_kf = self.keyframes[i - 1] if i > 0 else None
            next_kf = self.keyframes[i + 1] if i + 1 < n else None
            dt_l = (kf.frame - prev_kf.frame) / 3.0 if prev_kf is not None else ((next_kf.frame - kf.frame) / 3.0 if next_kf is not None else 1.0)
            dt_r = (next_kf.frame - kf.frame) / 3.0 if next_kf is not None else ((kf.frame - prev_kf.frame) / 3.0 if prev_kf is not None else 1.0)

            # Determine tangent slope for AUTO / AUTO_CLAMPED
            if prev_kf is not None and next_kf is not None:
                df = next_kf.frame - prev_kf.frame
                slope_auto = (next_kf.value - prev_kf.value) / df if df > 1e-12 else 0.0
                s_prev = (kf.value - prev_kf.value) / max(1e-12, kf.frame - prev_kf.frame)
                s_next = (next_kf.value - kf.value) / max(1e-12, next_kf.frame - kf.frame)
                # Clamp tangent at local extrema or sign reversals
                if s_prev * s_next <= 0.0:
                    slope_clamped = 0.0
                else:
                    slope_clamped = slope_auto
                    max_s = 2.0 * min(abs(s_prev), abs(s_next))
                    if abs(slope_clamped) > max_s:
                        slope_clamped = math.copysign(max_s, slope_clamped)
            else:
                slope_auto = 0.0
                slope_clamped = 0.0

            if kf.handle_left_type == "AUTO":
                kf.handle_left = (kf.frame - dt_l, kf.value - slope_auto * dt_l)
            elif kf.handle_left_type == "AUTO_CLAMPED":
                kf.handle_left = (kf.frame - dt_l, kf.value - slope_clamped * dt_l)
            elif kf.handle_left_type == "VECTOR":
                if prev_kf is not None:
                    kf.handle_left = (
                        kf.frame - (kf.frame - prev_kf.frame) / 3.0,
                        kf.value - (kf.value - prev_kf.value) / 3.0,
                    )
                else:
                    kf.handle_left = (kf.frame - dt_l, kf.value)
            elif kf.handle_left_type in ("FREE", "ALIGNED") and kf.handle_left is None:
                kf.handle_left = (kf.frame - dt_l, kf.value - slope_auto * dt_l)

            if kf.handle_right_type == "AUTO":
                kf.handle_right = (kf.frame + dt_r, kf.value + slope_auto * dt_r)
            elif kf.handle_right_type == "AUTO_CLAMPED":
                kf.handle_right = (kf.frame + dt_r, kf.value + slope_clamped * dt_r)
            elif kf.handle_right_type == "VECTOR":
                if next_kf is not None:
                    kf.handle_right = (
                        kf.frame + (next_kf.frame - kf.frame) / 3.0,
                        kf.value + (next_kf.value - kf.value) / 3.0,
                    )
                else:
                    kf.handle_right = (kf.frame + dt_r, kf.value)
            elif kf.handle_right_type in ("FREE", "ALIGNED") and kf.handle_right is None:
                kf.handle_right = (kf.frame + dt_r, kf.value + slope_auto * dt_r)

    def _eval_raw(self, frame: float) -> float:
        kfs = self.keyframes
        n = len(kfs)
        if n == 0:
            return 0.0
        if n == 1:
            return kfs[0].value

        # Extrapolation before first key
        if frame <= kfs[0].frame:
            if self.extrapolation == "LINEAR" and abs(frame - kfs[0].frame) > 1e-12:
                k0, k1 = kfs[0], kfs[1]
                df = k1.frame - k0.frame
                slope = (k1.value - k0.value) / df if df > 1e-12 else 0.0
                return k0.value + slope * (frame - k0.frame)
            return kfs[0].value

        # Extrapolation after last key
        if frame >= kfs[-1].frame:
            if self.extrapolation == "LINEAR" and abs(frame - kfs[-1].frame) > 1e-12:
                k0, k1 = kfs[-2], kfs[-1]
                df = k1.frame - k0.frame
                slope = (k1.value - k0.value) / df if df > 1e-12 else 0.0
                return k1.value + slope * (frame - k1.frame)
            return kfs[-1].value

        # Find segment [k0, k1]
        lo, hi = 0, n - 1
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if kfs[mid].frame <= frame:
                lo = mid
            else:
                hi = mid
        k0, k1 = kfs[lo], kfs[hi]
        span = k1.frame - k0.frame
        if span <= 1e-12:
            return k1.value
        u = (frame - k0.frame) / span
        interp = k0.interpolation

        if interp == "CONSTANT":
            return k0.value
        if interp == "LINEAR":
            return k0.value + (k1.value - k0.value) * u
        if interp == "EASE_IN":
            s = u * u
            return k0.value + (k1.value - k0.value) * s
        if interp == "EASE_OUT":
            s = 1.0 - (1.0 - u) * (1.0 - u)
            return k0.value + (k1.value - k0.value) * s
        if interp == "EASE_IN_OUT":
            s = u * u * (3.0 - 2.0 * u)
            return k0.value + (k1.value - k0.value) * s
        # BEZIER
        hl = k0.handle_right if k0.handle_right is not None else (k0.frame + span / 3.0, k0.value)
        hr = k1.handle_left if k1.handle_left is not None else (k1.frame - span / 3.0, k1.value)
        t = _solve_bezier_t(k0.frame, hl[0], hr[0], k1.frame, frame)
        return _bezier_eval(k0.value, hl[1], hr[1], k1.value, t)

    def evaluate(self, frame: float) -> float:
        """Evaluate F-Curve at arbitrary float subframe (16.15)."""
        if self.mute:
            return 0.0
        f = float(frame)
        val_offset = 0.0
        # Apply cycle modifiers first (frame remapping)
        if len(self.keyframes) >= 2:
            f0, f1 = self.keyframes[0].frame, self.keyframes[-1].frame
            v0, v1 = self.keyframes[0].value, self.keyframes[-1].value
            for mod in self.modifiers:
                if mod.kind == "cycles" and not mod.mute:
                    f, off = mod.remap_cycle_frame(f, f0, f1, v0, v1)
                    val_offset += off
        val = self._eval_raw(f) + val_offset
        for mod in self.modifiers:
            if mod.kind != "cycles":
                val = mod.apply_value(float(frame), val, base_eval=self._eval_raw)
        return float(val)

    def frame_range(self) -> tuple[float, float]:
        if not self.keyframes:
            return (0.0, 0.0)
        return (self.keyframes[0].frame, self.keyframes[-1].frame)

    def bake(self, start_frame: float, end_frame: float, *, step: float = 1.0) -> "FCurve":
        step = max(1e-4, float(step))
        baked = FCurve(self.data_path, array_index=self.array_index, extrapolation=self.extrapolation)
        f = float(start_frame)
        end = float(end_frame)
        while f <= end + 1e-9:
            baked.insert(f, self.evaluate(f), interpolation="LINEAR", handle_type="VECTOR")
            f += step
        return baked

    def to_dict(self) -> dict[str, Any]:
        return {
            "data_path": self.data_path,
            "array_index": self.array_index,
            "extrapolation": self.extrapolation,
            "mute": self.mute,
            "keyframes": [k.to_dict() for k in self.keyframes],
            "modifiers": [m.to_dict() for m in self.modifiers],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "FCurve":
        fc = cls(
            data_path=data["data_path"],
            array_index=data.get("array_index"),
            extrapolation=data.get("extrapolation", "CONSTANT"),
        )
        fc.mute = bool(data.get("mute", False))
        fc.keyframes = [Keyframe.from_dict(k) for k in data.get("keyframes", [])]
        fc.modifiers = [FCurveModifier.from_dict(m) for m in data.get("modifiers", [])]
        return fc


# ---------------------------------------------------------------------------
# Action & Action Slots (16.08, 16.09)
# ---------------------------------------------------------------------------

@dataclass
class ActionSlot:
    """Named slot binding a group of F-Curves to a target type inside a multi-slot Action."""

    slot_id: str
    target_type: str = "object"
    name: str = ""
    fcurves: dict[str, FCurve] = field(default_factory=dict)

    def get_or_create_fcurve(self, data_path: str, *, extrapolation: str = "CONSTANT") -> FCurve:
        fc = self.fcurves.get(data_path)
        if fc is None:
            fc = FCurve(data_path, extrapolation=extrapolation)
            self.fcurves[data_path] = fc
        return fc

    def evaluate(self, frame: float) -> dict[str, float]:
        return {path: fc.evaluate(frame) for path, fc in self.fcurves.items() if not fc.mute}

    def frame_range(self) -> tuple[float, float] | None:
        ranges = [fc.frame_range() for fc in self.fcurves.values() if fc.keyframes]
        if not ranges:
            return None
        return (min(r[0] for r in ranges), max(r[1] for r in ranges))

    def to_dict(self) -> dict[str, Any]:
        return {
            "slot_id": self.slot_id,
            "target_type": self.target_type,
            "name": self.name,
            "fcurves": {k: v.to_dict() for k, v in self.fcurves.items()},
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ActionSlot":
        slot = cls(
            slot_id=data["slot_id"],
            target_type=data.get("target_type", "object"),
            name=data.get("name", ""),
        )
        slot.fcurves = {k: FCurve.from_dict(v) for k, v in (data.get("fcurves") or {}).items()}
        return slot


class Action:
    """Reusable animation clip container supporting multiple Action Slots (16.08, 16.09)."""

    DEFAULT_SLOT = "default"

    def __init__(self, name: str, *, metadata: dict[str, Any] | None = None) -> None:
        self.name = str(name)
        self.slots: dict[str, ActionSlot] = {}
        self.metadata: dict[str, Any] = dict(metadata or {})

    def create_slot(self, slot_id: str, *, target_type: str = "object", name: str = "") -> ActionSlot:
        tt = str(target_type).lower()
        if tt not in VALID_TARGET_TYPES:
            raise Agent3DError("E_INVALID_ARGUMENT", f"Invalid target_type: {tt!r}")
        if slot_id in self.slots:
            return self.slots[slot_id]
        slot = ActionSlot(slot_id=slot_id, target_type=tt, name=name or slot_id)
        self.slots[slot_id] = slot
        return slot

    def get_slot(self, slot_id: str | None = None) -> ActionSlot:
        sid = slot_id or self.DEFAULT_SLOT
        if sid not in self.slots:
            return self.create_slot(sid)
        return self.slots[sid]

    def fcurve(self, data_path: str, *, slot_id: str | None = None, create: bool = True) -> FCurve | None:
        sid = slot_id or self.DEFAULT_SLOT
        if sid not in self.slots:
            if not create:
                return None
            self.create_slot(sid)
        slot = self.slots[sid]
        if create:
            return slot.get_or_create_fcurve(data_path)
        return slot.fcurves.get(data_path)

    def keyframe(
        self,
        data_path: str,
        frame: float,
        value: float,
        *,
        slot_id: str | None = None,
        interpolation: str = "BEZIER",
        handle_type: str = "AUTO",
    ) -> Keyframe:
        fc = self.fcurve(data_path, slot_id=slot_id, create=True)
        assert fc is not None
        return fc.insert(frame, value, interpolation=interpolation, handle_type=handle_type)

    def evaluate(self, frame: float, *, slot_id: str | None = None) -> dict[str, float]:
        if slot_id is not None:
            slot = self.slots.get(slot_id)
            return slot.evaluate(frame) if slot is not None else {}
        if self.DEFAULT_SLOT in self.slots and len(self.slots) == 1:
            return self.slots[self.DEFAULT_SLOT].evaluate(frame)
        out: dict[str, float] = {}
        for slot in self.slots.values():
            out.update(slot.evaluate(frame))
        return out

    def frame_range(self) -> tuple[float, float]:
        ranges = [r for slot in self.slots.values() if (r := slot.frame_range()) is not None]
        if not ranges:
            return (0.0, 0.0)
        return (min(r[0] for r in ranges), max(r[1] for r in ranges))

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "metadata": dict(self.metadata),
            "slots": {k: v.to_dict() for k, v in self.slots.items()},
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Action":
        act = cls(data["name"], metadata=data.get("metadata"))
        act.slots = {k: ActionSlot.from_dict(v) for k, v in (data.get("slots") or {}).items()}
        return act


# ---------------------------------------------------------------------------
# NLA Tracks, Strips & Blending (16.10 - 16.12)
# ---------------------------------------------------------------------------

@dataclass
class NLAStrip:
    """Action instance placed on an NLA Track with blending, scaling, and looping."""

    name: str
    action: Action | str
    frame_start: float
    frame_end: float | None = None
    blend_type: str = "REPLACE"
    influence: float = 1.0
    scale: float = 1.0
    repeat: float = 1.0
    blend_in: float = 0.0
    blend_out: float = 0.0
    reversed: bool = False
    mute: bool = False
    slot_id: str | None = None

    def __post_init__(self) -> None:
        self.blend_type = str(self.blend_type).upper()
        if self.blend_type not in VALID_BLEND_TYPES:
            raise Agent3DError("E_INVALID_ARGUMENT", f"Invalid NLA blend_type: {self.blend_type!r}")
        self.frame_start = float(self.frame_start)
        self.scale = max(1e-6, float(self.scale))
        self.repeat = max(1e-6, float(self.repeat))
        self.influence = max(0.0, min(1.0, float(self.influence)))
        if self.frame_end is None:
            if isinstance(self.action, Action):
                a0, a1 = self.action.frame_range()
                dur = max(1.0, a1 - a0)
            else:
                dur = 1.0
            self.frame_end = self.frame_start + dur * self.scale * self.repeat
        else:
            self.frame_end = float(self.frame_end)

    def effective_influence(self, frame: float) -> float:
        if self.mute or frame < self.frame_start or frame > self.frame_end:
            return 0.0
        w = self.influence
        if self.blend_in > 0.0 and frame < self.frame_start + self.blend_in:
            w *= max(0.0, (frame - self.frame_start) / self.blend_in)
        if self.blend_out > 0.0 and frame > self.frame_end - self.blend_out:
            w *= max(0.0, (self.frame_end - frame) / self.blend_out)
        return max(0.0, min(1.0, w))

    def map_frame(self, frame: float, action: Action) -> float:
        a0, a1 = action.frame_range()
        dur = a1 - a0
        if dur <= 1e-12:
            return a0
        local = (frame - self.frame_start) / self.scale
        wrapped = local % dur if local >= dur else local
        if abs(frame - self.frame_end) < 1e-9 and local > 0 and abs(local % dur) < 1e-9:
            wrapped = dur
        if self.reversed:
            return a1 - wrapped
        return a0 + wrapped

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "action": self.action.name if isinstance(self.action, Action) else self.action,
            "frame_start": self.frame_start,
            "frame_end": self.frame_end,
            "blend_type": self.blend_type,
            "influence": self.influence,
            "scale": self.scale,
            "repeat": self.repeat,
            "blend_in": self.blend_in,
            "blend_out": self.blend_out,
            "reversed": self.reversed,
            "mute": self.mute,
            "slot_id": self.slot_id,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any], actions: dict[str, Action]) -> "NLAStrip":
        aname = data["action"]
        act = actions.get(aname, aname)
        return cls(
            name=data["name"],
            action=act,
            frame_start=data["frame_start"],
            frame_end=data.get("frame_end"),
            blend_type=data.get("blend_type", "REPLACE"),
            influence=data.get("influence", 1.0),
            scale=data.get("scale", 1.0),
            repeat=data.get("repeat", 1.0),
            blend_in=data.get("blend_in", 0.0),
            blend_out=data.get("blend_out", 0.0),
            reversed=bool(data.get("reversed", False)),
            mute=bool(data.get("mute", False)),
            slot_id=data.get("slot_id"),
        )


@dataclass
class NLATrack:
    name: str
    strips: list[NLAStrip] = field(default_factory=list)
    mute: bool = False
    solo: bool = False

    def add_strip(self, strip: NLAStrip) -> NLAStrip:
        self.strips.append(strip)
        self.strips.sort(key=lambda s: s.frame_start)
        return strip

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "mute": self.mute,
            "solo": self.solo,
            "strips": [s.to_dict() for s in self.strips],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any], actions: dict[str, Action]) -> "NLATrack":
        tr = cls(name=data["name"], mute=bool(data.get("mute", False)), solo=bool(data.get("solo", False)))
        tr.strips = [NLAStrip.from_dict(s, actions) for s in data.get("strips", [])]
        return tr


class NLAStack:
    """Evaluates layered NLA Tracks with REPLACE (Override), ADD (Additive), SUBTRACT, MULTIPLY."""

    def __init__(self) -> None:
        self.tracks: list[NLATrack] = []

    def add_track(self, name: str, *, mute: bool = False, solo: bool = False) -> NLATrack:
        tr = NLATrack(name=name, mute=mute, solo=solo)
        self.tracks.append(tr)
        return tr

    def get_track(self, name: str) -> NLATrack | None:
        for tr in self.tracks:
            if tr.name == name:
                return tr
        return None

    def evaluate(
        self,
        frame: float,
        actions: dict[str, Action],
        *,
        base_values: dict[str, float] | None = None,
    ) -> dict[str, float]:
        out: dict[str, float] = dict(base_values or {})
        has_solo = any(tr.solo for tr in self.tracks)
        for tr in self.tracks:
            if tr.mute or (has_solo and not tr.solo):
                continue
            for strip in tr.strips:
                w = strip.effective_influence(frame)
                if w <= 0.0:
                    continue
                act = strip.action if isinstance(strip.action, Action) else actions.get(strip.action)
                if act is None:
                    continue
                local_frame = strip.map_frame(frame, act)
                vals = act.evaluate(local_frame, slot_id=strip.slot_id)
                for path, v in vals.items():
                    base = out.get(path, 0.0)
                    if strip.blend_type == "REPLACE":
                        out[path] = base + (v - base) * w
                    elif strip.blend_type == "ADD":
                        out[path] = base + v * w
                    elif strip.blend_type == "SUBTRACT":
                        out[path] = base - v * w
                    elif strip.blend_type == "MULTIPLY":
                        out[path] = base * (1.0 + (v - 1.0) * w)
        return out

    def to_dict(self) -> dict[str, Any]:
        return {"tracks": [t.to_dict() for t in self.tracks]}

    @classmethod
    def from_dict(cls, data: dict[str, Any], actions: dict[str, Action]) -> "NLAStack":
        st = cls()
        st.tracks = [NLATrack.from_dict(t, actions) for t in data.get("tracks", [])]
        return st


# ---------------------------------------------------------------------------
# Time Remapping & Timeline Markers / Camera Cuts (16.13, 16.16, 16.17)
# ---------------------------------------------------------------------------

@dataclass
class TimeRemapping:
    """Global time remapping (linear old_length -> new_length or custom warp F-Curve)."""

    old_length: float = 100.0
    new_length: float = 100.0
    warp_curve: FCurve | None = None

    def remap(self, frame: float) -> float:
        f = float(frame)
        if self.warp_curve is not None and self.warp_curve.keyframes:
            return self.warp_curve.evaluate(f)
        if self.new_length <= 1e-12:
            return f
        return f * (self.old_length / self.new_length)

    def to_dict(self) -> dict[str, Any]:
        return {
            "old_length": self.old_length,
            "new_length": self.new_length,
            "warp_curve": self.warp_curve.to_dict() if self.warp_curve is not None else None,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TimeRemapping":
        wc = FCurve.from_dict(data["warp_curve"]) if data.get("warp_curve") else None
        return cls(
            old_length=float(data.get("old_length", 100.0)),
            new_length=float(data.get("new_length", 100.0)),
            warp_curve=wc,
        )


@dataclass
class TimelineMarker:
    """Timeline marker optionally bound to a camera for automatic Camera Cuts (16.16, 16.17)."""

    name: str
    frame: float
    camera: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "frame": self.frame,
            "camera": self.camera,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TimelineMarker":
        return cls(
            name=data["name"],
            frame=float(data["frame"]),
            camera=data.get("camera"),
            metadata=dict(data.get("metadata") or {}),
        )


# ---------------------------------------------------------------------------
# AnimationSystem (unified orchestrator across all scene targets)
# ---------------------------------------------------------------------------

def _read_dotted(obj: Any, path: str) -> Any:
    cur = obj
    for part in path.split("."):
        if isinstance(cur, dict):
            cur = cur[part]
        elif hasattr(cur, part):
            cur = getattr(cur, part)
        elif hasattr(cur, "custom_properties") and part in cur.custom_properties:
            cur = cur.custom_properties[part]
        else:
            raise Agent3DError("E_INVALID_ARGUMENT", f"Property path {path!r} not found on {type(obj).__name__}")
    return cur


def _write_dotted(obj: Any, path: str, value: float) -> bool:
    parts = path.split(".")
    cur = obj
    for part in parts[:-1]:
        if isinstance(cur, dict):
            if part not in cur:
                cur[part] = {}
            cur = cur[part]
        elif hasattr(cur, part):
            cur = getattr(cur, part)
        elif hasattr(cur, "custom_properties") and part in cur.custom_properties:
            cur = cur.custom_properties[part]
        else:
            return False
    leaf = parts[-1]
    if isinstance(cur, dict):
        cur[leaf] = float(value)
        return True
    if hasattr(cur, leaf):
        setattr(cur, leaf, float(value))
        return True
    if hasattr(cur, "custom_properties") and leaf in cur.custom_properties:
        cur.custom_properties[leaf] = float(value)
        return True
    return False


class AnimationSystem:
    """Unified animation system managing F-Curves, Actions, NLA, Markers & multi-target binding."""

    def __init__(self, *, fps: float = 24.0) -> None:
        self.fps: float = float(fps)
        self.current_frame: float = 1.0
        self.time_remap: TimeRemapping = TimeRemapping()
        self.actions: dict[str, Action] = {}
        self.target_actions: dict[str, str] = {}
        self.target_action_slots: dict[str, str] = {}
        self.nla_stacks: dict[str, NLAStack] = {}
        self.markers: list[TimelineMarker] = []
        self.geo_graphs: dict[str, Any] = {}  # runtime registry for geo_nodes targets
        self.last_unapplied_paths: list[str] = []

    def create_action(self, name: str, *, metadata: dict[str, Any] | None = None) -> Action:
        if len(self.actions) >= ANIMATION_MAX_CLIPS and name not in self.actions:
            raise Agent3DError("E_LIMIT_EXCEEDED", f"Exceeded maximum clip count {ANIMATION_MAX_CLIPS}")
        if name in self.actions:
            return self.actions[name]
        act = Action(name, metadata=metadata)
        self.actions[name] = act
        return act

    def get_action(self, name: str) -> Action | None:
        return self.actions.get(name)

    def bind_action(self, target_key: str, action: Action | str, *, slot_id: str | None = None) -> Action:
        if isinstance(action, Action):
            self.actions[action.name] = action
            self.target_actions[target_key] = action.name
            if slot_id is not None:
                self.target_action_slots[target_key] = slot_id
            else:
                self.target_action_slots.pop(target_key, None)
            return action
        if action not in self.actions:
            raise Agent3DError("E_OBJECT_NOT_FOUND", f"Unknown action: {action!r}")
        self.target_actions[target_key] = action
        if slot_id is not None:
            self.target_action_slots[target_key] = slot_id
        else:
            self.target_action_slots.pop(target_key, None)
        return self.actions[action]

    def get_or_create_nla(self, target_key: str) -> NLAStack:
        if target_key not in self.nla_stacks:
            self.nla_stacks[target_key] = NLAStack()
        return self.nla_stacks[target_key]

    def _ensure_action_for_target(self, target_key: str, action_name: str | None = None) -> Action:
        if action_name is not None:
            act = self.create_action(action_name)
            self.target_actions[target_key] = act.name
            return act
        existing = self.target_actions.get(target_key)
        if existing and existing in self.actions:
            return self.actions[existing]
        safe_name = f"Action_{target_key.replace(':', '_')}"
        act = self.create_action(safe_name)
        self.target_actions[target_key] = act.name
        return act

    def keyframe(
        self,
        target_key: str,
        data_path: str,
        value: float,
        *,
        frame: float | None = None,
        interpolation: str = "BEZIER",
        handle_type: str = "AUTO",
        action_name: str | None = None,
        slot_id: str | None = None,
    ) -> Keyframe:
        f = self.current_frame if frame is None else float(frame)
        if abs(f) > ANIMATION_MAX_FRAMES:
            raise Agent3DError("E_LIMIT_EXCEEDED", f"Frame {f} exceeds ±{ANIMATION_MAX_FRAMES}")
        act = self._ensure_action_for_target(target_key, action_name=action_name)
        if slot_id is not None:
            self.target_action_slots[target_key] = slot_id
        effective_slot = slot_id if slot_id is not None else self.target_action_slots.get(target_key)
        return act.keyframe(
            data_path,
            f,
            float(value),
            slot_id=effective_slot,
            interpolation=interpolation,
            handle_type=handle_type,
        )

    def get_fcurve(
        self,
        target_key: str,
        data_path: str,
        *,
        action_name: str | None = None,
        slot_id: str | None = None,
        create: bool = True,
    ) -> FCurve | None:
        if create:
            act = self._ensure_action_for_target(target_key, action_name=action_name)
            if slot_id is not None:
                self.target_action_slots[target_key] = slot_id
            return act.fcurve(data_path, slot_id=slot_id or self.target_action_slots.get(target_key), create=True)
        aname = action_name or self.target_actions.get(target_key)
        if not aname or aname not in self.actions:
            return None
        return self.actions[aname].fcurve(data_path, slot_id=slot_id or self.target_action_slots.get(target_key), create=False)

    def add_marker(
        self,
        name: str,
        frame: float,
        *,
        camera: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> TimelineMarker:
        m = TimelineMarker(name=name, frame=float(frame), camera=camera, metadata=metadata or {})
        self.markers.append(m)
        self.markers.sort(key=lambda mk: mk.frame)
        return m

    def active_camera(self, frame: float | None = None) -> str | None:
        """16.17: Return the active camera from the latest marker at or before ``frame``."""
        f = self.current_frame if frame is None else float(frame)
        active: str | None = None
        for m in self.markers:
            if m.frame <= f + 1e-9 and m.camera is not None:
                active = m.camera
        return active

    def effective_frame(self, frame: float | None = None) -> float:
        f = self.current_frame if frame is None else float(frame)
        return self.time_remap.remap(f)

    def evaluate_target(
        self,
        target_key: str,
        frame: float | None = None,
        *,
        base_values: dict[str, float] | None = None,
    ) -> dict[str, float]:
        ef = self.effective_frame(frame)
        out: dict[str, float] = dict(base_values or {})
        aname = self.target_actions.get(target_key)
        if aname and aname in self.actions:
            out.update(self.actions[aname].evaluate(ef, slot_id=self.target_action_slots.get(target_key)))
        nla = self.nla_stacks.get(target_key)
        if nla is not None:
            out = nla.evaluate(ef, self.actions, base_values=out)
        return out

    def register_geo_graph(self, name: str, graph: Any) -> None:
        self.geo_graphs[name] = graph

    def apply_to_scene_data(self, scene_data: Any, frame: float | None = None) -> dict[str, dict[str, float]]:
        """Evaluate and push animated values into objects, materials, lights, world, cameras, modifiers, geo_nodes."""
        if frame is not None:
            self.current_frame = float(frame)
        ef = self.effective_frame(self.current_frame)
        targets = set(self.target_actions.keys()) | set(self.nla_stacks.keys())
        applied: dict[str, dict[str, float]] = {}
        unapplied: list[str] = []

        for tkey in sorted(targets):
            vals = self.evaluate_target(tkey, self.current_frame)
            if not vals:
                continue
            applied[tkey] = vals
            if ":" in tkey:
                ttype, tname = tkey.split(":", 1)
            else:
                ttype, tname = "object", tkey
            ttype = ttype.lower()

            if ttype == "object" and tname in scene_data.objects:
                obj = scene_data.objects[tname]
                for path, val in vals.items():
                    if path.startswith("modifiers."):
                        # e.g. modifiers.twist1.angle
                        parts = path.split(".", 2)
                        matched = False
                        if len(parts) == 3:
                            _, mname, mparam = parts
                            for md in obj.modifiers:
                                if md.get("name") == mname or md.get("id") == mname:
                                    md[mparam] = float(val)
                                    obj._notify_graph("GEOMETRY", f"anim_mod:{mname}.{mparam}")
                                    matched = True
                        if not matched:
                            unapplied.append(f"{tkey}:{path}")
                    else:
                        if not _write_dotted(obj, path, val):
                            unapplied.append(f"{tkey}:{path}")
            elif ttype == "material" and tname in scene_data.materials:
                mat = scene_data.materials[tname]
                for path, val in vals.items():
                    if not _write_dotted(mat, path, val):
                        unapplied.append(f"{tkey}:{path}")
            elif ttype == "light" and tname in scene_data.lights:
                light = scene_data.lights[tname]
                for path, val in vals.items():
                    if not _write_dotted(light, path, val):
                        unapplied.append(f"{tkey}:{path}")
            elif ttype == "world":
                for path, val in vals.items():
                    if not _write_dotted(scene_data.world, path, val):
                        unapplied.append(f"{tkey}:{path}")
            elif ttype == "camera" and tname in scene_data.cameras:
                cam = scene_data.cameras[tname]
                for path, val in vals.items():
                    if not _write_dotted(cam, path, val):
                        unapplied.append(f"{tkey}:{path}")
            elif ttype == "modifier":
                # Format modifier:<obj_name>.<mod_name>
                matched_mod = False
                if "." in tname:
                    oname, mname = tname.split(".", 1)
                    if oname in scene_data.objects:
                        obj = scene_data.objects[oname]
                        for md in obj.modifiers:
                            if md.get("name") == mname or md.get("id") == mname:
                                for path, val in vals.items():
                                    md[path] = float(val)
                                obj._notify_graph("GEOMETRY", f"anim_mod:{mname}")
                                matched_mod = True
                if not matched_mod:
                    for path in vals:
                        unapplied.append(f"{tkey}:{path}")
            elif ttype == "geo_nodes" and tname in self.geo_graphs:
                graph = self.geo_graphs[tname]
                for path, val in vals.items():
                    if "." in path and hasattr(graph, "nodes"):
                        nid, param = path.split(".", 1)
                        node = graph.nodes.get(nid)
                        if node is not None:
                            if hasattr(graph, "update_node"):
                                graph.update_node(nid, **{param: float(val)})
                            elif isinstance(node, dict):
                                node[param] = float(val)
                            else:
                                node.params[param] = float(val)
                            if hasattr(graph, "node_cache"):
                                graph.node_cache.pop(nid, None)
                            if hasattr(graph, "_cache"):
                                graph._cache.pop(nid, None)
                        else:
                            unapplied.append(f"{tkey}:{path}")
                    elif hasattr(graph, "set_param"):
                        graph.set_param(path, float(val))
                    else:
                        unapplied.append(f"{tkey}:{path}")
            else:
                for path in vals:
                    unapplied.append(f"{tkey}:{path}")

        self.last_unapplied_paths = unapplied

        # Camera cut tracking
        cam_name = self.active_camera(self.current_frame)
        if cam_name is not None and hasattr(scene_data, "render_settings"):
            scene_data.render_settings.custom_properties["active_camera"] = cam_name
        scene_data.render_settings.custom_properties["evaluated_frame"] = ef
        return applied

    def compute_motion_path(
        self,
        scene_data: Any,
        obj_name: str,
        start_frame: float,
        end_frame: float,
        *,
        step: float = 1.0,
    ) -> list[dict[str, Any]]:
        """16.14: Compute sampled motion path (position, velocity, speed, arc_length)."""
        if obj_name not in scene_data.objects:
            raise Agent3DError("E_OBJECT_NOT_FOUND", f"Unknown object: {obj_name!r}")
        step = max(1e-4, float(step))
        dt_sec = step / max(1e-6, self.fps)
        saved = self.current_frame
        points: list[dict[str, Any]] = []
        arc = 0.0
        prev_pos: list[float] | None = None
        f = float(start_frame)
        end = float(end_frame)
        try:
            while f <= end + 1e-9:
                self.apply_to_scene_data(scene_data, frame=f)
                m = scene_data.objects[obj_name].matrix_world
                pos = [float(m[0, 3]), float(m[1, 3]), float(m[2, 3])]
                if prev_pos is None:
                    vel = [0.0, 0.0, 0.0]
                    speed = 0.0
                else:
                    vel = [(pos[i] - prev_pos[i]) / dt_sec for i in range(3)]
                    dist = math.sqrt(sum((pos[i] - prev_pos[i]) ** 2 for i in range(3)))
                    arc += dist
                    speed = dist / dt_sec
                points.append({
                    "frame": float(f),
                    "position": pos,
                    "velocity": vel,
                    "speed": speed,
                    "arc_length": arc,
                })
                prev_pos = pos
                f += step
        finally:
            self.apply_to_scene_data(scene_data, frame=saved)
        return points

    def bake_action(
        self,
        target_key: str,
        start_frame: float,
        end_frame: float,
        *,
        step: float = 1.0,
        action_name: str | None = None,
    ) -> Action:
        """16.18: Bake evaluated F-Curves + modifiers + NLA + time remapping into a standalone Action."""
        step = max(1e-4, float(step))
        bname = action_name or f"{target_key.replace(':', '_')}_baked"
        baked = Action(bname, metadata={"baked_from": target_key, "start": float(start_frame), "end": float(end_frame)})
        f = float(start_frame)
        end = float(end_frame)
        while f <= end + 1e-9:
            vals = self.evaluate_target(target_key, f)
            for path, v in vals.items():
                baked.keyframe(path, f, v, interpolation="LINEAR", handle_type="VECTOR")
            f += step
        self.actions[baked.name] = baked
        return baked

    def to_dict(self) -> dict[str, Any]:
        return {
            "fps": self.fps,
            "current_frame": self.current_frame,
            "time_remap": self.time_remap.to_dict(),
            "actions": {k: v.to_dict() for k, v in self.actions.items()},
            "target_actions": dict(self.target_actions),
            "target_action_slots": dict(self.target_action_slots),
            "nla_stacks": {k: v.to_dict() for k, v in self.nla_stacks.items()},
            "markers": [m.to_dict() for m in self.markers],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AnimationSystem":
        sys_obj = cls(fps=float(data.get("fps", 24.0)))
        sys_obj.current_frame = float(data.get("current_frame", 1.0))
        if data.get("time_remap"):
            sys_obj.time_remap = TimeRemapping.from_dict(data["time_remap"])
        sys_obj.actions = {k: Action.from_dict(v) for k, v in (data.get("actions") or {}).items()}
        sys_obj.target_actions = dict(data.get("target_actions") or {})
        sys_obj.target_action_slots = dict(data.get("target_action_slots") or {})
        sys_obj.nla_stacks = {
            k: NLAStack.from_dict(v, sys_obj.actions)
            for k, v in (data.get("nla_stacks") or {}).items()
        }
        sys_obj.markers = [TimelineMarker.from_dict(m) for m in (data.get("markers") or [])]
        return sys_obj
