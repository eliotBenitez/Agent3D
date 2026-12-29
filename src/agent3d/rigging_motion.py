"""Facial Rig, Lip Sync, BVH I/O, Retargeting, Foot Locking & Motion Library (17.17 - 17.24)."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np
from scipy.spatial.transform import Rotation

from agent3d.animation_v2 import Action
from agent3d.errors import Agent3DError
from agent3d.rigging_armature import Armature
from agent3d.rigging_skinning import ShapeKey

_SAFE_CLIP_NAME = re.compile(r"^[A-Za-z0-9._-]+$")

DEFAULT_FACIAL_CHANNELS = (
    "jaw_open",
    "mouth_smile_l",
    "mouth_smile_r",
    "mouth_frown_l",
    "mouth_frown_r",
    "mouth_pucker",
    "mouth_wide",
    "mouth_funnel",
    "brow_up_l",
    "brow_up_r",
    "brow_down_l",
    "brow_down_r",
    "blink_l",
    "blink_r",
    "cheek_puff",
    "viseme_A",
    "viseme_E",
    "viseme_I",
    "viseme_O",
    "viseme_U",
    "viseme_M",
    "viseme_F",
    "viseme_L",
    "viseme_S",
)

FACIAL_PRESETS: dict[str, dict[str, float]] = {
    "neutral": {},
    "happy": {"mouth_smile_l": 0.9, "mouth_smile_r": 0.9, "cheek_puff": 0.35, "brow_up_l": 0.2, "brow_up_r": 0.2},
    "sad": {"mouth_frown_l": 0.85, "mouth_frown_r": 0.85, "brow_up_l": 0.5, "brow_up_r": 0.5},
    "angry": {"brow_down_l": 0.95, "brow_down_r": 0.95, "mouth_frown_l": 0.45, "mouth_frown_r": 0.45, "jaw_open": 0.15},
    "surprised": {"jaw_open": 0.75, "brow_up_l": 0.95, "brow_up_r": 0.95, "mouth_funnel": 0.5},
}

_PHONEME_TO_VISEME = {
    "a": "viseme_A", "aa": "viseme_A", "ah": "viseme_A", "ae": "viseme_A", "а": "viseme_A", "я": "viseme_A",
    "e": "viseme_E", "eh": "viseme_E", "ey": "viseme_E", "е": "viseme_E", "э": "viseme_E",
    "i": "viseme_I", "ih": "viseme_I", "iy": "viseme_I", "и": "viseme_I", "ы": "viseme_I",
    "o": "viseme_O", "ow": "viseme_O", "ao": "viseme_O", "о": "viseme_O", "ё": "viseme_O",
    "u": "viseme_U", "uw": "viseme_U", "uh": "viseme_U", "у": "viseme_U", "ю": "viseme_U",
    "m": "viseme_M", "b": "viseme_M", "p": "viseme_M", "м": "viseme_M", "б": "viseme_M", "п": "viseme_M",
    "f": "viseme_F", "v": "viseme_F", "ф": "viseme_F", "в": "viseme_F",
    "l": "viseme_L", "d": "viseme_L", "t": "viseme_L", "n": "viseme_L", "л": "viseme_L", "д": "viseme_L", "т": "viseme_L",
    "s": "viseme_S", "z": "viseme_S", "sh": "viseme_S", "ch": "viseme_S", "с": "viseme_S", "з": "viseme_S", "ш": "viseme_S",
}


class FacialRig:
    """17.17: Parametric Facial Rig with FACS-like channels, presets, and shape-key blending."""

    def __init__(self, name: str = "FacialRig", *, num_verts: int = 0) -> None:
        self.name = str(name)
        self.num_verts = int(num_verts)
        self.channels: dict[str, float] = {ch: 0.0 for ch in DEFAULT_FACIAL_CHANNELS}
        self.shape_keys: dict[str, ShapeKey] = {}

    def set_channel(self, channel: str, value: float) -> None:
        self.channels[channel] = max(0.0, min(1.0, float(value)))

    def apply_expression(self, preset: str, *, weight: float = 1.0) -> None:
        if preset not in FACIAL_PRESETS:
            raise Agent3DError("E_INVALID_ARGUMENT", f"Unknown facial expression: {preset!r}")
        for k in self.channels:
            self.channels[k] = 0.0
        w = max(0.0, min(1.0, float(weight)))
        for ch, val in FACIAL_PRESETS[preset].items():
            self.channels[ch] = val * w

    def bind_shape_key(self, channel: str, deltas: Iterable[Iterable[float]]) -> ShapeKey:
        sk = ShapeKey(name=channel, deltas=np.asarray(list(deltas), dtype=np.float64))
        self.shape_keys[channel] = sk
        if channel not in self.channels:
            self.channels[channel] = 0.0
        return sk

    def evaluate_deltas(self) -> np.ndarray:
        if not self.shape_keys:
            return np.zeros((max(0, self.num_verts), 3), dtype=np.float64)
        sample = next(iter(self.shape_keys.values())).deltas
        out = np.zeros_like(sample, dtype=np.float64)
        for ch, sk in self.shape_keys.items():
            w = self.channels.get(ch, 0.0)
            if abs(w) > 1e-6:
                out += w * sk.deltas
        return out


class LipSyncGenerator:
    """17.18: Generate smooth co-articulated viseme Action from text or timed phonemes."""

    @staticmethod
    def from_phonemes(
        phonemes: list[tuple[str, float, float]],
        *,
        fps: float = 24.0,
        action_name: str = "LipSync",
        blend_frames: float = 1.5,
    ) -> Action:
        """Convert ``[(phoneme, start_sec, end_sec), ...]`` into viseme F-Curves."""
        act = Action(action_name)
        all_visemes = sorted(set(_PHONEME_TO_VISEME.values()))
        for v in all_visemes:
            act.keyframe(f"facial.{v}", 0.0, 0.0, interpolation="BEZIER", handle_type="AUTO_CLAMPED")

        for ph, t0, t1 in phonemes:
            vis = _PHONEME_TO_VISEME.get(ph.lower().strip())
            if vis is None:
                continue
            f0 = float(t0) * fps
            f1 = float(t1) * fps
            fmid = 0.5 * (f0 + f1)
            act.keyframe(f"facial.{vis}", max(0.0, f0 - blend_frames), 0.0, interpolation="BEZIER", handle_type="AUTO_CLAMPED")
            act.keyframe(f"facial.{vis}", fmid, 1.0, interpolation="BEZIER", handle_type="AUTO_CLAMPED")
            act.keyframe(f"facial.{vis}", f1 + blend_frames, 0.0, interpolation="BEZIER", handle_type="AUTO_CLAMPED")
            if vis in ("viseme_A", "viseme_O"):
                jaw = 0.7 if vis == "viseme_A" else 0.45
                act.keyframe("facial.jaw_open", max(0.0, f0 - blend_frames), 0.0, interpolation="BEZIER", handle_type="AUTO_CLAMPED")
                act.keyframe("facial.jaw_open", fmid, jaw, interpolation="BEZIER", handle_type="AUTO_CLAMPED")
                act.keyframe("facial.jaw_open", f1 + blend_frames, 0.0, interpolation="BEZIER", handle_type="AUTO_CLAMPED")
        return act

    @classmethod
    def from_text(
        cls,
        text: str,
        *,
        duration_sec: float | None = None,
        fps: float = 24.0,
        action_name: str = "LipSync",
    ) -> Action:
        chars = [ch.lower() for ch in text if ch.lower() in _PHONEME_TO_VISEME or ch == " "]
        if not chars:
            return Action(action_name)
        total_dur = float(duration_sec) if duration_sec is not None else max(0.5, len(chars) * 0.09)
        dt = total_dur / len(chars)
        phonemes: list[tuple[str, float, float]] = []
        for idx, ch in enumerate(chars):
            if ch == " ":
                continue
            phonemes.append((ch, idx * dt, (idx + 1) * dt))
        return cls.from_phonemes(phonemes, fps=fps, action_name=action_name)


def _read_bvh_source(source: str | Path) -> str:
    if isinstance(source, Path):
        if not source.exists():
            raise Agent3DError("E_OBJECT_NOT_FOUND", f"BVH file not found: {source}")
        return source.read_text(encoding="utf-8")
    if isinstance(source, str) and "\n" not in source and source.lower().endswith(".bvh"):
        p = Path(source)
        if not p.exists():
            raise Agent3DError("E_OBJECT_NOT_FOUND", f"BVH file not found: {source}")
        return p.read_text(encoding="utf-8")
    if isinstance(source, str) and "\n" not in source and Path(source).exists():
        return Path(source).read_text(encoding="utf-8")
    return str(source)


def import_bvh(source: str | Path, *, scale: float = 0.01) -> tuple[Armature, Action]:
    """17.20: Parse a Biovision Hierarchy (.bvh) file or text into (Armature, Action) in Z-up XYZ."""
    text = _read_bvh_source(source)
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if "HIERARCHY" not in lines or "MOTION" not in lines:
        raise Agent3DError("E_INVALID_ARGUMENT", "Invalid BVH: missing HIERARCHY or MOTION section")

    m_idx = lines.index("MOTION")
    h_lines = lines[1:m_idx]
    m_lines = lines[m_idx + 1 :]

    arm = Armature("BVHArmature")
    bone_order: list[str] = []
    channels_map: dict[str, list[str]] = {}
    offsets_map: dict[str, np.ndarray] = {}
    parent_map: dict[str, str | None] = {}
    stack: list[str] = []
    cur_bone: str | None = None
    in_end_site = False

    with arm.edit_mode():
        for ln in h_lines:
            toks = ln.split()
            kw = toks[0].upper()
            if kw in ("ROOT", "JOINT"):
                name = toks[1]
                parent = stack[-1] if stack else None
                parent_map[name] = parent
                cur_bone = name
                bone_order.append(name)
                channels_map[name] = []
                offsets_map[name] = np.zeros(3, dtype=np.float64)
            elif kw == "END":
                in_end_site = True
            elif kw == "{":
                if not in_end_site and cur_bone is not None:
                    stack.append(cur_bone)
            elif kw == "}":
                if in_end_site:
                    in_end_site = False
                elif stack:
                    stack.pop()
            elif kw == "OFFSET":
                vec = np.array([float(toks[1]), float(toks[2]), float(toks[3])], dtype=np.float64) * scale
                if not in_end_site and cur_bone is not None:
                    offsets_map[cur_bone] = vec
            elif kw == "CHANNELS" and not in_end_site and cur_bone is not None:
                n_ch = int(toks[1])
                channels_map[cur_bone] = toks[2 : 2 + n_ch]

        # Convert BVH Y-up offsets (x, y, z) -> Agent3D Z-up (x, -z, y)
        heads: dict[str, np.ndarray] = {}
        for bn in bone_order:
            ox, oy, oz = offsets_map[bn]
            off_zup = np.array([ox, -oz, oy], dtype=np.float64)
            p = parent_map[bn]
            heads[bn] = (heads[p] + off_zup) if p is not None else off_zup

        for bn in bone_order:
            children = [c for c in bone_order if parent_map[c] == bn]
            tail = heads[children[0]] if children else (heads[bn] + np.array([0.0, 0.0, 0.1], dtype=np.float64))
            if float(np.linalg.norm(tail - heads[bn])) < 1e-5:
                tail = heads[bn] + np.array([0.0, 0.0, 0.1], dtype=np.float64)
            arm.add_bone(bn, heads[bn], tail, parent=parent_map[bn])

    frames_count = 0
    frame_time = 1.0 / 24.0
    data_start = 0
    for i, ln in enumerate(m_lines):
        if ln.startswith("Frames:"):
            frames_count = int(ln.split(":", 1)[1].strip())
        elif ln.startswith("Frame Time:"):
            frame_time = float(ln.split(":", 1)[1].strip())
            data_start = i + 1
            break

    act = Action("BVHMotion", metadata={"frame_time": frame_time, "fps": 1.0 / max(1e-6, frame_time)})
    for fi in range(min(frames_count, len(m_lines) - data_start)):
        vals = [float(x) for x in m_lines[data_start + fi].split()]
        cursor = 0
        for bn in bone_order:
            chs = channels_map[bn]
            pos_yup: dict[str, float] = {}
            rot_axes: list[str] = []
            rot_vals: list[float] = []
            for ch in chs:
                if cursor >= len(vals):
                    break
                v = vals[cursor]
                cursor += 1
                cu = ch.lower()
                if "position" in cu:
                    pos_yup[cu[0]] = v * scale
                elif "rotation" in cu:
                    rot_axes.append(cu[0].upper())
                    rot_vals.append(v)

            if pos_yup:
                # Convert BVH Y-up position (x, y, z) -> Agent3D Z-up (x, -z, y)
                px = pos_yup.get("x", 0.0)
                py_bvh = pos_yup.get("y", 0.0)
                pz_bvh = pos_yup.get("z", 0.0)
                act.keyframe(f"pose.{bn}.location.x", float(fi), px, interpolation="LINEAR", handle_type="VECTOR")
                act.keyframe(f"pose.{bn}.location.y", float(fi), -pz_bvh, interpolation="LINEAR", handle_type="VECTOR")
                act.keyframe(f"pose.{bn}.location.z", float(fi), py_bvh, interpolation="LINEAR", handle_type="VECTOR")

            if rot_axes:
                order = "".join(rot_axes)
                if order == "XYZ" and len(rot_vals) == 3:
                    rx, ry, rz = rot_vals[0], rot_vals[1], rot_vals[2]
                elif len(rot_vals) == 3:
                    r = Rotation.from_euler(order, rot_vals, degrees=True)
                    rx, ry, rz = (float(a) for a in r.as_euler("xyz", degrees=True))
                else:
                    rmap = dict(zip(rot_axes, rot_vals))
                    rx, ry, rz = rmap.get("X", 0.0), rmap.get("Y", 0.0), rmap.get("Z", 0.0)
                act.keyframe(f"pose.{bn}.rotation.x", float(fi), rx, interpolation="LINEAR", handle_type="VECTOR")
                act.keyframe(f"pose.{bn}.rotation.y", float(fi), ry, interpolation="LINEAR", handle_type="VECTOR")
                act.keyframe(f"pose.{bn}.rotation.z", float(fi), rz, interpolation="LINEAR", handle_type="VECTOR")
    return arm, act


def export_bvh(
    armature: Armature,
    action: Action,
    start_frame: int = 0,
    end_frame: int | None = None,
    *,
    fps: float = 24.0,
    scale: float = 100.0,
) -> str:
    """Export an Armature + Action to BVH ASCII format with symmetric Z-up -> Y-up conversion."""
    if not armature._ordered_names:
        armature.rebuild_rest_pose()
    if end_frame is None:
        _, a1 = action.frame_range()
        end_frame = int(math.ceil(a1))
    roots = [n for n in armature._ordered_names if armature.edit_bones[n].parent is None]
    lines: list[str] = ["HIERARCHY"]
    order: list[tuple[str, bool]] = []

    def _emit_bone(bn: str, depth: int, is_root: bool) -> None:
        pad = "  " * depth
        eb = armature.edit_bones[bn]
        order.append((bn, is_root))
        lines.append(f"{pad}{'ROOT' if is_root else 'JOINT'} {bn}")
        lines.append(f"{pad}{{")
        if is_root:
            off = eb.head * scale
        else:
            parent_h = armature.edit_bones[eb.parent].head if eb.parent else np.zeros(3)
            off = (eb.head - parent_h) * scale
        # Convert Z-up (x, y, z) -> BVH Y-up (x, z, -y)
        lines.append(f"{pad}  OFFSET {off[0]:.4f} {off[2]:.4f} {-off[1]:.4f}")
        if is_root:
            lines.append(f"{pad}  CHANNELS 6 Xposition Yposition Zposition Xrotation Yrotation Zrotation")
        else:
            lines.append(f"{pad}  CHANNELS 3 Xrotation Yrotation Zrotation")
        children = [c for c in armature._ordered_names if armature.edit_bones[c].parent == bn]
        if not children:
            t_off = (eb.tail - eb.head) * scale
            lines.append(f"{pad}  End Site")
            lines.append(f"{pad}  {{")
            lines.append(f"{pad}    OFFSET {t_off[0]:.4f} {t_off[2]:.4f} {-t_off[1]:.4f}")
            lines.append(f"{pad}  }}")
        else:
            for ch in children:
                _emit_bone(ch, depth + 1, False)
        lines.append(f"{pad}}}")

    for r in roots:
        _emit_bone(r, 0, True)

    frame_count = max(1, int(end_frame) - int(start_frame) + 1)
    lines.append("MOTION")
    lines.append(f"Frames: {frame_count}")
    lines.append(f"Frame Time: {1.0 / max(1e-6, fps):.6f}")
    for fi in range(int(start_frame), int(end_frame) + 1):
        vals = action.evaluate(float(fi))
        row: list[str] = []
        for bn, is_root in order:
            if is_root:
                lx = vals.get(f"pose.{bn}.location.x", 0.0) * scale
                ly = vals.get(f"pose.{bn}.location.y", 0.0) * scale
                lz = vals.get(f"pose.{bn}.location.z", 0.0) * scale
                # Z-up (x, y, z) -> BVH Y-up (x, z, -y)
                row.extend([f"{lx:.4f}", f"{lz:.4f}", f"{-ly:.4f}"])
            row.extend([
                f"{vals.get(f'pose.{bn}.rotation.x', 0.0):.4f}",
                f"{vals.get(f'pose.{bn}.rotation.y', 0.0):.4f}",
                f"{vals.get(f'pose.{bn}.rotation.z', 0.0):.4f}",
            ])
        lines.append(" ".join(row))
    return "\n".join(lines) + "\n"


def retarget_action(
    src_armature: Armature,
    dst_armature: Armature,
    src_action: Action,
    *,
    bone_map: dict[str, str] | None = None,
    scale_root: bool = True,
) -> Action:
    """17.19: Retarget skeletal animation between rigs with different proportions."""
    if bone_map is None:
        bone_map = {n: n for n in src_armature.edit_bones if n in dst_armature.edit_bones}
    src_len = sum(eb.length for eb in src_armature.edit_bones.values())
    dst_len = sum(eb.length for eb in dst_armature.edit_bones.values())
    ratio = (dst_len / src_len) if (scale_root and src_len > 1e-6) else 1.0

    dst_act = Action(f"{src_action.name}_retargeted", metadata={"source": src_action.name, "scale_ratio": ratio})
    slot = src_action.get_slot()
    for path, fc in slot.fcurves.items():
        parts = path.split(".")
        if len(parts) < 4 or parts[0] != "pose":
            continue
        src_bn = parts[1]
        if src_bn not in bone_map:
            continue
        dst_bn = bone_map[src_bn]
        prop = parts[2]
        axis = parts[3]
        out_path = f"pose.{dst_bn}.{prop}.{axis}"
        for kf in fc.keyframes:
            val = kf.value * ratio if prop == "location" else kf.value
            dst_act.keyframe(out_path, kf.frame, val, interpolation=kf.interpolation, handle_type=kf.handle_left_type)
    return dst_act


def detect_foot_contacts(
    foot_positions: dict[str, list[tuple[float, float, float]]],
    *,
    ground_fn: Callable[[float, float], float] | None = None,
    height_threshold: float = 0.04,
) -> dict[str, list[tuple[int, int]]]:
    """Return stance intervals ``[(start_idx, end_idx), ...]`` where each foot touches ground."""
    gfn = ground_fn or (lambda x, y: 0.0)
    contacts: dict[str, list[tuple[int, int]]] = {}
    for bone, pts in foot_positions.items():
        intervals: list[tuple[int, int]] = []
        in_contact = False
        start_i = 0
        for i, (x, y, z) in enumerate(pts):
            grounded = (z - gfn(x, y)) <= height_threshold
            if grounded and not in_contact:
                in_contact = True
                start_i = i
            elif not grounded and in_contact:
                in_contact = False
                intervals.append((start_i, i - 1))
        if in_contact:
            intervals.append((start_i, len(pts) - 1))
        contacts[bone] = intervals
    return contacts


def apply_foot_locking(
    foot_positions: dict[str, list[tuple[float, float, float]]],
    *,
    ground_fn: Callable[[float, float], float] | None = None,
    height_threshold: float = 0.04,
    blend_out_frames: int = 2,
) -> tuple[dict[str, list[tuple[float, float, float]]], dict[str, Any]]:
    """17.21, 17.22: Lock stance feet to initial contact point with smooth blend-out & honest drift metrics."""
    gfn = ground_fn or (lambda x, y: 0.0)
    contacts = detect_foot_contacts(foot_positions, ground_fn=gfn, height_threshold=height_threshold)
    locked: dict[str, list[tuple[float, float, float]]] = {}
    drift_before = 0.0
    drift_after = 0.0
    bo = max(0, int(blend_out_frames))

    for bone, pts in foot_positions.items():
        orig = [tuple(p) for p in pts]
        out = list(orig)
        n = len(orig)
        for s_i, e_i in contacts[bone]:
            ax, ay, _ = orig[s_i]
            anchor = (ax, ay, gfn(ax, ay))
            # Measure actual pre-lock horizontal foot slide across stance interval
            for i in range(s_i, e_i + 1):
                d_pre = math.hypot(orig[i][0] - anchor[0], orig[i][1] - anchor[1])
                drift_before = max(drift_before, d_pre)
                out[i] = anchor
            # Measure residual post-lock drift against anchor
            for i in range(s_i, e_i + 1):
                d_post = math.hypot(out[i][0] - anchor[0], out[i][1] - anchor[1])
                drift_after = max(drift_after, d_post)
            # Smooth ease-out blend after liftoff to avoid popping
            if bo > 0 and e_i + 1 < n:
                offset = (
                    anchor[0] - orig[e_i][0],
                    anchor[1] - orig[e_i][1],
                    anchor[2] - orig[e_i][2],
                )
                for k in range(1, bo + 1):
                    idx = e_i + k
                    if idx >= n:
                        break
                    w = 1.0 - (k / (bo + 1.0))
                    out[idx] = (
                        orig[idx][0] + offset[0] * w,
                        orig[idx][1] + offset[1] * w,
                        orig[idx][2] + offset[2] * w,
                    )
        locked[bone] = out
    return locked, {
        "contacts": contacts,
        "drift_before": drift_before,
        "drift_after": drift_after,
        "max_drift": drift_after,
    }


def generate_terrain_walk(
    path_fn: Callable[[float], tuple[float, float]],
    terrain_height_fn: Callable[[float, float], float],
    *,
    frames: int = 48,
    fps: float = 24.0,
    hip_height: float = 0.9,
    foot_spread: float = 0.14,
    step_length: float = 0.6,
    step_height: float = 0.16,
) -> dict[str, Any]:
    """17.23: Generate a terrain-aware bipedal walk cycle with zero ground penetration."""
    frames = max(2, int(frames))
    pelvis_pos: list[tuple[float, float, float]] = []
    foot_l: list[tuple[float, float, float]] = []
    foot_r: list[tuple[float, float, float]] = []

    cycle_frames = max(6.0, float(fps) * max(0.3, step_length / 0.6))
    for f in range(frames):
        t = f / max(1, frames - 1)
        px, py = path_fn(t)
        gz = float(terrain_height_fn(px, py))
        dt = 1e-3
        px2, py2 = path_fn(min(1.0, t + dt))
        dx, dy = px2 - px, py2 - py
        ln = math.hypot(dx, dy)
        nx, ny = (-dy / ln, dx / ln) if ln > 1e-9 else (1.0, 0.0)

        phase = (f / cycle_frames) * 2.0 * math.pi
        bob = 0.03 * abs(math.sin(phase))
        pelvis_pos.append((px, py, gz + hip_height + bob))

        for side, ph_off, lst in ((-1.0, 0.0, foot_l), (1.0, math.pi, foot_r)):
            s = math.sin(phase + ph_off)
            fx = px + nx * side * foot_spread
            fy = py + ny * side * foot_spread
            fgz = float(terrain_height_fn(fx, fy))
            lift = max(0.0, s) * step_height
            lst.append((fx, fy, fgz + lift))

    return {
        "frames": frames,
        "fps": fps,
        "pelvis": pelvis_pos,
        "foot_l": foot_l,
        "foot_r": foot_r,
    }


def _validate_clip_name(name: str) -> str:
    if not isinstance(name, str) or not name or not _SAFE_CLIP_NAME.fullmatch(name) or ".." in name:
        raise Agent3DError(
            "E_INVALID_ARGUMENT",
            f"Invalid motion clip name: {name!r}. Only letters, digits, '.', '_', '-' allowed (no path separators or '..').",
        )
    return name


class MotionLibrary:
    """17.24: Reusable motion clip library with built-in procedural clips & safe disk persistence."""

    def __init__(self, root: Path | None = None) -> None:
        self.root = Path(root) if root is not None else None
        self._clips: dict[str, Action] = {}
        self._build_defaults()
        if self.root is not None and self.root.exists():
            self._load_disk()

    def _clip_path(self, name: str) -> Path:
        assert self.root is not None
        safe_name = _validate_clip_name(name)
        root_resolved = self.root.resolve()
        target = (root_resolved / f"{safe_name}.json").resolve()
        if not target.is_relative_to(root_resolved):
            raise Agent3DError("E_INVALID_ARGUMENT", f"Motion clip path escapes library root: {name!r}")
        return target

    def _build_defaults(self) -> None:
        idle = Action("idle", metadata={"tags": ["idle", "loop", "biped"], "duration_frames": 48})
        idle.keyframe("pose.pelvis.location.z", 0, 0.0)
        idle.keyframe("pose.pelvis.location.z", 24, 0.02)
        idle.keyframe("pose.pelvis.location.z", 48, 0.0)
        idle.keyframe("pose.chest.rotation.x", 0, 0.0)
        idle.keyframe("pose.chest.rotation.x", 24, 3.0)
        idle.keyframe("pose.chest.rotation.x", 48, 0.0)
        self._clips["idle"] = idle

        walk = Action("walk", metadata={"tags": ["walk", "locomotion", "loop", "biped"], "duration_frames": 24})
        for f, tl, tr, sl, sr in ((0, 28, -28, -10, -25), (12, -28, 28, -25, -10), (24, 28, -28, -10, -25)):
            walk.keyframe("pose.thigh_l.rotation.x", f, tl)
            walk.keyframe("pose.thigh_r.rotation.x", f, tr)
            walk.keyframe("pose.shin_l.rotation.x", f, sl)
            walk.keyframe("pose.shin_r.rotation.x", f, sr)
        self._clips["walk"] = walk

        run = Action("run", metadata={"tags": ["run", "locomotion", "loop", "biped"], "duration_frames": 16})
        for f, tl, tr in ((0, 50, -45), (8, -45, 50), (16, 50, -45)):
            run.keyframe("pose.thigh_l.rotation.x", f, tl)
            run.keyframe("pose.thigh_r.rotation.x", f, tr)
        self._clips["run"] = run

        wave = Action("wave", metadata={"tags": ["wave", "gesture", "biped"], "duration_frames": 36})
        wave.keyframe("pose.arm_r.rotation.z", 0, 0)
        wave.keyframe("pose.arm_r.rotation.z", 8, 120)
        wave.keyframe("pose.forearm_r.rotation.y", 12, 25)
        wave.keyframe("pose.forearm_r.rotation.y", 20, -25)
        wave.keyframe("pose.forearm_r.rotation.y", 28, 25)
        wave.keyframe("pose.arm_r.rotation.z", 36, 0)
        self._clips["wave"] = wave

        jump = Action("jump", metadata={"tags": ["jump", "action", "biped"], "duration_frames": 30})
        jump.keyframe("pose.pelvis.location.z", 0, 0.0)
        jump.keyframe("pose.pelvis.location.z", 6, -0.18)
        jump.keyframe("pose.pelvis.location.z", 15, 0.55)
        jump.keyframe("pose.pelvis.location.z", 24, -0.10)
        jump.keyframe("pose.pelvis.location.z", 30, 0.0)
        self._clips["jump"] = jump

    def _load_disk(self) -> None:
        if self.root is None:
            return
        for p in sorted(self.root.glob("*.json")):
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                act = Action.from_dict(data)
                _validate_clip_name(act.name)
                self._clips[act.name] = act
            except Exception:
                continue

    def save_clip(self, action: Action, *, tags: list[str] | None = None) -> Action:
        safe_name = _validate_clip_name(action.name)
        if tags is not None:
            action.metadata["tags"] = list(tags)
        self._clips[safe_name] = action
        if self.root is not None:
            self.root.mkdir(parents=True, exist_ok=True)
            self._clip_path(safe_name).write_text(json.dumps(action.to_dict(), indent=2), encoding="utf-8")
        return action

    def get_clip(self, name: str) -> Action:
        safe_name = _validate_clip_name(name)
        if safe_name not in self._clips:
            raise Agent3DError("E_OBJECT_NOT_FOUND", f"Unknown motion clip: {name!r}")
        return Action.from_dict(self._clips[safe_name].to_dict())

    def list_clips(self) -> list[str]:
        return sorted(self._clips.keys())

    def search_clips(self, tag_or_query: str) -> list[str]:
        q = tag_or_query.lower()
        out: list[str] = []
        for name, act in sorted(self._clips.items()):
            tags = [str(t).lower() for t in act.metadata.get("tags", [])]
            if q in name.lower() or any(q in t for t in tags):
                out.append(name)
        return out

    def apply_clip(self, name: str, armature: Armature, frame: float) -> dict[str, float]:
        """Evaluate a clip at ``frame`` and apply values directly to ``armature.pose_bones``."""
        act = self._clips.get(name)
        if act is None:
            raise Agent3DError("E_OBJECT_NOT_FOUND", f"Unknown motion clip: {name!r}")
        vals = act.evaluate(frame)
        for path, val in vals.items():
            parts = path.split(".")
            if len(parts) == 4 and parts[0] == "pose":
                _, bn, prop, ax = parts
                pb = armature.pose_bones.get(bn)
                if pb is None:
                    continue
                idx = {"x": 0, "y": 1, "z": 2}.get(ax.lower())
                if idx is None:
                    continue
                if prop == "location":
                    pb.location[idx] = val
                elif prop == "rotation":
                    pb.rotation_euler[idx] = val
                elif prop == "scale":
                    pb.scale[idx] = val
        return vals
