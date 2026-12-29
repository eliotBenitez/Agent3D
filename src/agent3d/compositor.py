"""Programmable Compositor Node Graph for Agent3D (Section 15: 15.01 - 15.23).

All image buffers are float32 NumPy arrays:
- Color / RGBA: shape ``(H, W, 4)`` in linear scene-referred space.
- Scalar / Mask / Depth: shape ``(H, W)`` float32.
- Motion vectors: shape ``(H, W, 2)`` (dx, dy) in pixels.
"""

from __future__ import annotations

import json
import math
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

import numpy as np
from PIL import Image
from scipy import ndimage

from agent3d.errors import Agent3DError

if TYPE_CHECKING:
    from agent3d.sdk import Scene


# ---------------------------------------------------------------------------
# Array conversion & IO helpers
# ---------------------------------------------------------------------------


def _as_rgba(arr: Any) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float32)
    if a.ndim == 2:
        out = np.empty((a.shape[0], a.shape[1], 4), dtype=np.float32)
        out[..., 0] = a
        out[..., 1] = a
        out[..., 2] = a
        out[..., 3] = 1.0
        return out
    if a.ndim == 3 and a.shape[2] == 3:
        alpha = np.ones((a.shape[0], a.shape[1], 1), dtype=np.float32)
        return np.concatenate([a, alpha], axis=2)
    if a.ndim == 3 and a.shape[2] >= 4:
        return a[..., :4].copy()
    raise Agent3DError("E_INVALID_ARGUMENT", f"Expected image array (H,W), (H,W,3), or (H,W,4), got shape {a.shape}.")


def _as_scalar(arr: Any) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float32)
    if a.ndim == 2:
        return a.copy()
    if a.ndim == 3:
        return (0.2126 * a[..., 0] + 0.7152 * a[..., 1] + 0.0722 * a[..., 2]).astype(np.float32)
    raise Agent3DError("E_INVALID_ARGUMENT", f"Expected scalar/mask array, got shape {a.shape}.")


def _read_image_file(path: Path) -> np.ndarray:
    ext = path.suffix.lower()
    if ext == ".npy":
        return np.asarray(np.load(path), dtype=np.float32)
    if ext == ".exr":
        try:
            import Imath
            import OpenEXR

            exr = OpenEXR.InputFile(str(path))
            dw = exr.header()["dataWindow"]
            w = dw.max.x - dw.min.x + 1
            h = dw.max.y - dw.min.y + 1
            pt = Imath.PixelType(Imath.PixelType.FLOAT)
            chans = list(exr.header()["channels"].keys())
            if all(c in chans for c in ("R", "G", "B")):
                r = np.frombuffer(exr.channel("R", pt), dtype=np.float32).reshape(h, w)
                g = np.frombuffer(exr.channel("G", pt), dtype=np.float32).reshape(h, w)
                b = np.frombuffer(exr.channel("B", pt), dtype=np.float32).reshape(h, w)
                a = np.frombuffer(exr.channel("A", pt), dtype=np.float32).reshape(h, w) if "A" in chans else np.ones((h, w), dtype=np.float32)
                return np.stack([r, g, b, a], axis=2)
            c0 = np.frombuffer(exr.channel(chans[0], pt), dtype=np.float32).reshape(h, w)
            return c0
        except Exception as exc:
            raise Agent3DError("E_VALIDATION_FAILED", f"Failed to read EXR {path}: {exc}") from exc
    im = Image.open(path).convert("RGBA")
    return np.asarray(im, dtype=np.float32) / 255.0


def _write_image_file(arr: np.ndarray, path: Path, *, fmt: str | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = f".{fmt.lstrip('.').lower()}" if fmt else path.suffix.lower()
    if ext == ".npy":
        np.save(path, np.asarray(arr, dtype=np.float32))
        return path
    rgba = _as_rgba(arr)
    if ext == ".exr":
        try:
            import Imath
            import OpenEXR

            h, w, _ = rgba.shape
            hdr = OpenEXR.Header(w, h)
            pt = Imath.PixelType(Imath.PixelType.FLOAT)
            hdr["channels"] = {c: Imath.Channel(pt) for c in ("R", "G", "B", "A")}
            out = OpenEXR.OutputFile(str(path), hdr)
            out.writePixels({
                "R": np.ascontiguousarray(rgba[..., 0], dtype=np.float32).tobytes(),
                "G": np.ascontiguousarray(rgba[..., 1], dtype=np.float32).tobytes(),
                "B": np.ascontiguousarray(rgba[..., 2], dtype=np.float32).tobytes(),
                "A": np.ascontiguousarray(rgba[..., 3], dtype=np.float32).tobytes(),
            })
            out.close()
            return path
        except ImportError:
            np.save(path.with_suffix(".npy"), rgba)
            return path.with_suffix(".npy")
    # PNG / JPEG / WebP via Pillow (sRGB clip)
    rgb_u8 = np.clip(rgba * 255.0, 0.0, 255.0).astype(np.uint8)
    mode = "RGBA" if ext == ".png" else "RGB"
    img = Image.fromarray(rgb_u8 if mode == "RGBA" else rgb_u8[..., :3], mode=mode)
    img.save(path)
    return path


def _broadcast_rgba(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if a.shape[:2] == b.shape[:2]:
        return a, b
    th, tw = max(a.shape[0], b.shape[0]), max(a.shape[1], b.shape[1])

    def _fit(x: np.ndarray) -> np.ndarray:
        if x.shape[:2] == (th, tw):
            return x
        sy, sx = th / max(1, x.shape[0]), tw / max(1, x.shape[1])
        return ndimage.zoom(x, (sy, sx, 1.0), order=1).astype(np.float32)

    return _fit(a), _fit(b)


# ---------------------------------------------------------------------------
# Node Graph Core (15.01)
# ---------------------------------------------------------------------------


@dataclass
class CompositorNode:
    node_id: str
    op: str
    inputs: list[str] = field(default_factory=list)
    params: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "op": self.op,
            "inputs": list(self.inputs),
            "params": {k: v for k, v in self.params.items() if not isinstance(v, np.ndarray)},
        }


class CompositorHandle:
    """Fluent handle referencing a node inside a ``CompositorGraph``."""

    def __init__(self, graph: "CompositorGraph", node_id: str) -> None:
        self.graph = graph
        self.node_id = node_id

    def evaluate(self) -> np.ndarray:
        return self.graph.evaluate(self.node_id)

    def __repr__(self) -> str:
        return f"CompositorHandle({self.node_id!r})"


class CompositorGraph:
    """DAG-based float32 image compositor with topological evaluation and caching."""

    def __init__(self, name: str = "Compositor") -> None:
        self.name = name
        self.nodes: dict[str, CompositorNode] = {}
        self._cache: dict[str, np.ndarray] = {}
        self._buffers: dict[str, np.ndarray] = {}
        self._seq = 0

    def _next_id(self, prefix: str) -> str:
        self._seq += 1
        return f"{prefix}_{self._seq}"

    def set_buffer(self, name: str, data: np.ndarray) -> None:
        self._buffers[name] = np.asarray(data, dtype=np.float32)
        self._cache.clear()

    def clear_cache(self) -> None:
        self._cache.clear()

    def add_node(self, op: str, inputs: list[str | CompositorHandle] | None = None, *, node_id: str | None = None, **params: Any) -> CompositorHandle:
        nid = node_id or self._next_id(op)
        in_ids = [x.node_id if isinstance(x, CompositorHandle) else str(x) for x in (inputs or [])]
        self.nodes[nid] = CompositorNode(node_id=nid, op=op, inputs=in_ids, params=params)
        self._cache.pop(nid, None)
        return CompositorHandle(self, nid)

    def link(self, src: str | CompositorHandle, dst: str | CompositorHandle) -> None:
        sid = src.node_id if isinstance(src, CompositorHandle) else str(src)
        did = dst.node_id if isinstance(dst, CompositorHandle) else str(dst)
        if did not in self.nodes:
            raise Agent3DError("E_OBJECT_NOT_FOUND", f"Compositor node not found: {did!r}")
        if sid not in self.nodes[did].inputs:
            self.nodes[did].inputs.append(sid)
        self._cache.clear()

    def evaluate(self, target: str | CompositorHandle | None = None) -> np.ndarray:
        if target is None:
            if not self.nodes:
                raise Agent3DError("E_INVALID_ARGUMENT", "CompositorGraph has no nodes.")
            nid = next(reversed(self.nodes))
        else:
            nid = target.node_id if isinstance(target, CompositorHandle) else str(target)
        visiting: set[str] = set()
        return self._eval_node(nid, visiting)

    def _eval_node(self, nid: str, visiting: set[str]) -> np.ndarray:
        if nid in self._cache:
            return self._cache[nid]
        if nid not in self.nodes:
            raise Agent3DError("E_OBJECT_NOT_FOUND", f"Compositor node not found: {nid!r}")
        if nid in visiting:
            raise Agent3DError("E_CYCLE_DETECTED", f"Cycle in compositor graph involving {nid!r}")
        visiting.add(nid)
        node = self.nodes[nid]
        in_vals = [self._eval_node(i, visiting) for i in node.inputs]
        visiting.remove(nid)
        out = _exec_op(node.op, in_vals, node.params, self._buffers)
        self._cache[nid] = out
        return out

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "nodes": [n.to_dict() for n in self.nodes.values()]}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CompositorGraph":
        g = cls(name=data.get("name", "Compositor"))
        for nd in data.get("nodes") or []:
            g.nodes[nd["node_id"]] = CompositorNode(
                node_id=nd["node_id"],
                op=nd["op"],
                inputs=list(nd.get("inputs") or []),
                params=dict(nd.get("params") or {}),
            )
        return g


# ---------------------------------------------------------------------------
# Pure Node Implementations (15.02 - 15.22)
# ---------------------------------------------------------------------------


def _eval_curve(x: np.ndarray, pts: list[tuple[float, float]] | None) -> np.ndarray:
    if not pts:
        return x
    ordered = sorted((float(p[0]), float(p[1])) for p in pts)
    xs = np.array([p[0] for p in ordered], dtype=np.float32)
    ys = np.array([p[1] for p in ordered], dtype=np.float32)
    return np.interp(x, xs, ys).astype(np.float32)


def _rgb_to_hsv(rgb: np.ndarray) -> np.ndarray:
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    delta = cmax - cmin
    h = np.zeros_like(cmax)
    mask = delta > 1e-8
    mr = mask & (cmax == r)
    mg = mask & (cmax == g) & ~mr
    mb = mask & ~mr & ~mg
    h[mr] = ((g[mr] - b[mr]) / delta[mr]) % 6.0
    h[mg] = ((b[mg] - r[mg]) / delta[mg]) + 2.0
    h[mb] = ((r[mb] - g[mb]) / delta[mb]) + 4.0
    h /= 6.0
    s = np.where(cmax > 1e-8, delta / np.maximum(cmax, 1e-8), 0.0)
    return np.stack([h, s, cmax], axis=2).astype(np.float32)


def _hsv_to_rgb(hsv: np.ndarray) -> np.ndarray:
    h, s, v = (hsv[..., 0] % 1.0) * 6.0, np.clip(hsv[..., 1], 0.0, 1.0), hsv[..., 2]
    c = v * s
    x = c * (1.0 - np.abs((h % 2.0) - 1.0))
    m = v - c
    z = np.zeros_like(c)
    hi = np.floor(h).astype(np.int32) % 6
    rgb = np.zeros(hsv.shape, dtype=np.float32)
    table = [(c, x, z), (x, c, z), (z, c, x), (z, x, c), (x, z, c), (c, z, x)]
    for i, (cr, cg, cb) in enumerate(table):
        sel = hi == i
        rgb[sel, 0] = cr[sel]
        rgb[sel, 1] = cg[sel]
        rgb[sel, 2] = cb[sel]
    return (rgb + m[..., None]).astype(np.float32)


def _disk_kernel(radius: float, shape: str = "disk") -> np.ndarray:
    r = max(1, int(round(radius)))
    yy, xx = np.mgrid[-r : r + 1, -r : r + 1].astype(np.float32)
    if shape == "hex":
        dist = np.maximum(np.abs(yy), np.abs(xx) * 0.8660254 + np.abs(yy) * 0.5)
        k = (dist <= r).astype(np.float32)
    else:
        k = ((xx * xx + yy * yy) <= r * r).astype(np.float32)
    s = float(k.sum())
    return k / max(s, 1e-8)


def _parse_a3cr(raw: bytes) -> tuple[np.ndarray, np.ndarray]:
    """Parse rank-3 A3CR binary cryptomatte buffer written by Agent3D native_photo.cpp."""
    if len(raw) < 16 or raw[:4] != b"A3CR":
        raise Agent3DError("E_VALIDATION_FAILED", "Invalid A3CR cryptomatte magic header.")
    w, h, ranks = struct.unpack_from("<III", raw, 4)
    count = w * h * ranks
    ids = np.frombuffer(raw, dtype="<u4", count=count, offset=16).reshape(h, w, ranks)
    cov = np.frombuffer(raw, dtype="<f4", count=count, offset=16 + count * 4).reshape(h, w, ranks)
    return ids, cov


def _exec_op(op: str, inputs: list[np.ndarray], params: dict[str, Any], buffers: dict[str, np.ndarray]) -> np.ndarray:
    if op == "render_layer":
        if params.get("data") is not None:
            return np.asarray(params["data"], dtype=np.float32)
        key = f"{params.get('layer', 'default')}:{params.get('pass_name', 'beauty')}"
        if key in buffers:
            return buffers[key]
        pname = str(params.get("pass_name", "beauty"))
        if pname in buffers:
            return buffers[pname]
        if params.get("path"):
            return _read_image_file(Path(params["path"]))
        h, w = int(params.get("height", 64)), int(params.get("width", 64))
        return np.zeros((h, w, 4), dtype=np.float32)

    if op == "depth_fog":
        dist = max(1e-3, float(params.get("distance", 150.0)))
        dens = max(0.0, float(params.get("density", 0.2)))
        col = np.array(params.get("color", (0.75, 0.82, 0.9, 1.0)), dtype=np.float32)
        if inputs:
            z = _as_scalar(inputs[0])
        elif "depth" in buffers:
            z = _as_scalar(buffers["depth"])
        else:
            ref_buf = next((b for b in buffers.values() if isinstance(b, np.ndarray) and b.ndim >= 2), None)
            if params.get("height") is not None and params.get("width") is not None:
                h, w = int(params["height"]), int(params["width"])
            elif ref_buf is not None:
                h, w = int(ref_buf.shape[0]), int(ref_buf.shape[1])
            else:
                h, w = 64, 64
            z = np.linspace(0.0, dist, h, dtype=np.float32)[:, None] * np.ones((1, w), dtype=np.float32)
        fog = (1.0 - np.exp(-dens * (np.clip(z, 0.0, None) / dist))).astype(np.float32)
        out = np.empty((z.shape[0], z.shape[1], 4), dtype=np.float32)
        out[..., :3] = col[:3]
        out[..., 3] = np.clip(fog, 0.0, 1.0)
        return out

    if op == "alpha_over":
        bg, fg = _broadcast_rgba(_as_rgba(inputs[0]), _as_rgba(inputs[1]))
        fac = float(params.get("factor", 1.0))
        fa = np.clip(fg[..., 3:4] * fac, 0.0, 1.0)
        ba = bg[..., 3:4]
        out_a = fa + ba * (1.0 - fa)
        out_rgb = (fg[..., :3] * fa + bg[..., :3] * ba * (1.0 - fa)) / np.maximum(out_a, 1e-8)
        return np.concatenate([out_rgb, out_a], axis=2).astype(np.float32)

    if op == "mix":
        a, b = _broadcast_rgba(_as_rgba(inputs[0]), _as_rgba(inputs[1]))
        fac = float(params.get("factor", 0.5))
        mode = str(params.get("mode", "mix")).lower()
        ar, br = a[..., :3], b[..., :3]
        if mode == "mix":
            blended = br
        elif mode == "add":
            blended = ar + br
        elif mode == "subtract":
            blended = ar - br
        elif mode == "multiply":
            blended = ar * br
        elif mode == "screen":
            blended = 1.0 - (1.0 - np.clip(ar, 0, 1)) * (1.0 - np.clip(br, 0, 1))
        elif mode == "overlay":
            blended = np.where(ar <= 0.5, 2.0 * ar * br, 1.0 - 2.0 * (1.0 - ar) * (1.0 - br))
        elif mode == "darken":
            blended = np.minimum(ar, br)
        elif mode == "lighten":
            blended = np.maximum(ar, br)
        elif mode == "divide":
            blended = ar / np.maximum(br, 1e-6)
        elif mode == "difference":
            blended = np.abs(ar - br)
        else:
            raise Agent3DError("E_INVALID_ARGUMENT", f"Unknown blend mode: {mode!r}")
        out = a.copy()
        out[..., :3] = ar * (1.0 - fac) + blended * fac
        out[..., 3] = np.clip(a[..., 3] * (1.0 - fac) + b[..., 3] * fac, 0.0, 1.0)
        return out.astype(np.float32)

    if op == "color_balance":
        img = _as_rgba(inputs[0])
        lift = np.array(params.get("lift", (1.0, 1.0, 1.0)), dtype=np.float32)
        gamma = np.maximum(np.array(params.get("gamma", (1.0, 1.0, 1.0)), dtype=np.float32), 1e-4)
        gain = np.array(params.get("gain", (1.0, 1.0, 1.0)), dtype=np.float32)
        rgb = np.maximum(0.0, gain * (img[..., :3] + (lift - 1.0) * (1.0 - np.clip(img[..., :3], 0.0, 1.0))))
        img[..., :3] = np.power(rgb, 1.0 / gamma)
        return img.astype(np.float32)

    if op == "rgb_curves":
        img = _as_rgba(inputs[0])
        master = params.get("master")
        for ci, key in enumerate(("r", "g", "b")):
            ch = img[..., ci]
            if master is not None:
                ch = _eval_curve(ch, master)
            if params.get(key) is not None:
                ch = _eval_curve(ch, params[key])
            img[..., ci] = ch
        return img.astype(np.float32)

    if op == "hue_saturation":
        img = _as_rgba(inputs[0])
        hsv = _rgb_to_hsv(np.maximum(0.0, img[..., :3]))
        hsv[..., 0] = (hsv[..., 0] + float(params.get("hue", 0.0))) % 1.0
        hsv[..., 1] = np.clip(hsv[..., 1] * float(params.get("saturation", 1.0)), 0.0, 1.0)
        hsv[..., 2] = np.maximum(0.0, hsv[..., 2] * float(params.get("value", 1.0)))
        img[..., :3] = _hsv_to_rgb(hsv)
        return img.astype(np.float32)

    if op == "exposure":
        img = _as_rgba(inputs[0])
        stops = float(params.get("stops", 0.0))
        offset = float(params.get("offset", 0.0))
        gamma = max(1e-4, float(params.get("gamma", 1.0)))
        rgb = np.maximum(0.0, img[..., :3] * (2.0**stops) + offset)
        img[..., :3] = np.power(rgb, 1.0 / gamma)
        return img.astype(np.float32)

    if op in ("glare", "bloom"):
        img = _as_rgba(inputs[0])
        thresh = float(params.get("threshold", 1.0))
        luma = 0.2126 * img[..., 0] + 0.7152 * img[..., 1] + 0.0722 * img[..., 2]
        bright = np.where((luma > thresh)[..., None], img[..., :3] - thresh * (img[..., :3] / np.maximum(luma[..., None], 1e-6)), 0.0)
        bright = np.maximum(0.0, bright)
        if op == "bloom":
            rad = float(params.get("radius", 5.0))
            intensity = float(params.get("intensity", 0.5))
            glow = np.stack([ndimage.gaussian_filter(bright[..., c], sigma=rad) for c in range(3)], axis=2)
            img[..., :3] += glow * intensity
        else:
            mode = str(params.get("mode", "fog_glow")).lower()
            mix_amt = float(params.get("mix", 0.5))
            size = max(1.0, float(params.get("size", 7.0)))
            if mode == "streaks":
                n_streaks = max(2, int(params.get("streaks", 4)))
                acc = np.zeros_like(bright)
                for s in range(n_streaks):
                    ang = s * (180.0 / n_streaks)
                    rot = ndimage.rotate(bright, ang, reshape=False, order=1)
                    blurred = ndimage.gaussian_filter1d(rot, sigma=size, axis=1)
                    acc += ndimage.rotate(blurred, -ang, reshape=False, order=1)
                glow = acc / n_streaks
            else:
                glow = np.stack([ndimage.gaussian_filter(bright[..., c], sigma=size) for c in range(3)], axis=2)
            img[..., :3] = img[..., :3] + glow * mix_amt
        return img.astype(np.float32)

    if op == "lens_distortion":
        img = _as_rgba(inputs[0])
        k1 = float(params.get("k1", 0.0))
        k2 = float(params.get("k2", 0.0))
        h, w, _ = img.shape
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        nx = (xx - (w - 1) * 0.5) / max(1.0, (w - 1) * 0.5)
        ny = (yy - (h - 1) * 0.5) / max(1.0, (h - 1) * 0.5)
        r2 = nx * nx + ny * ny
        factor = 1.0 + k1 * r2 + k2 * r2 * r2
        sx = nx * factor * (w - 1) * 0.5 + (w - 1) * 0.5
        sy = ny * factor * (h - 1) * 0.5 + (h - 1) * 0.5
        out = np.empty_like(img)
        for c in range(4):
            out[..., c] = ndimage.map_coordinates(img[..., c], [sy, sx], order=1, mode="nearest")
        return out.astype(np.float32)

    if op == "chromatic_aberration":
        img = _as_rgba(inputs[0])
        disp = float(params.get("dispersion", 0.01))
        h, w, _ = img.shape
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        cx, cy = (w - 1) * 0.5, (h - 1) * 0.5
        out = img.copy()
        for c, scale in ((0, 1.0 + disp), (1, 1.0), (2, 1.0 - disp)):
            sx = (xx - cx) * scale + cx
            sy = (yy - cy) * scale + cy
            out[..., c] = ndimage.map_coordinates(img[..., c], [sy, sx], order=1, mode="nearest")
        return out.astype(np.float32)

    if op == "depth_of_field":
        img = _as_rgba(inputs[0])
        depth = _as_scalar(inputs[1])
        focus = float(params.get("focus_distance", 5.0))
        aperture = max(0.5, float(params.get("aperture", 2.8)))
        max_blur = max(0.5, float(params.get("max_blur", 8.0)))
        coc = np.clip(np.abs(depth - focus) / aperture, 0.0, max_blur)
        # Layered bokeh blend across 4 blur radii
        levels = [0.0, max_blur * 0.33, max_blur * 0.66, max_blur]
        blurred = [img] + [
            np.stack([ndimage.gaussian_filter(img[..., c], sigma=max(0.5, rad)) for c in range(4)], axis=2)
            for rad in levels[1:]
        ]
        out = np.zeros_like(img)
        w_sum = np.zeros(img.shape[:2], dtype=np.float32)
        for rad, bimg in zip(levels, blurred):
            wgt = np.exp(-0.5 * ((coc - rad) / max(0.8, max_blur * 0.28)) ** 2).astype(np.float32)
            out += bimg * wgt[..., None]
            w_sum += wgt
        return (out / np.maximum(w_sum[..., None], 1e-6)).astype(np.float32)

    if op == "vector_blur":
        img = _as_rgba(inputs[0])
        mv = np.asarray(inputs[1], dtype=np.float32)
        samples = max(2, int(params.get("samples", 8)))
        scale = float(params.get("scale", 1.0))
        h, w, _ = img.shape
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        acc = np.zeros_like(img)
        for s in range(samples):
            t = (s / (samples - 1) - 0.5) * scale
            sx = xx + mv[..., 0] * t
            sy = yy + mv[..., 1] * t
            for c in range(4):
                acc[..., c] += ndimage.map_coordinates(img[..., c], [sy, sx], order=1, mode="nearest")
        return (acc / samples).astype(np.float32)

    if op == "defocus":
        img = _as_rgba(inputs[0])
        rad = float(params.get("radius", 4.0))
        shape = str(params.get("shape", "disk")).lower()
        k = _disk_kernel(rad, shape=shape)
        out = np.stack([ndimage.convolve(img[..., c], k, mode="nearest") for c in range(4)], axis=2)
        return out.astype(np.float32)

    if op == "denoise":
        img = _as_rgba(inputs[0])
        strength = max(0.1, float(params.get("strength", 1.0)))
        guide_parts = []
        if len(inputs) >= 2 and inputs[1] is not None:
            guide_parts.append(_as_rgba(inputs[1])[..., :3])
        if len(inputs) >= 3 and inputs[2] is not None:
            guide_parts.append(_as_rgba(inputs[2])[..., :3])
        guide = np.concatenate(guide_parts, axis=2) if guide_parts else img[..., :3]
        return _bilateral_rgba(img, guide=guide, sigma_spatial=1.8 * strength, sigma_range=0.18 * strength)

    if op == "bilateral_blur":
        img = _as_rgba(inputs[0])
        return _bilateral_rgba(
            img,
            guide=img[..., :3],
            sigma_spatial=float(params.get("sigma_spatial", 2.0)),
            sigma_range=float(params.get("sigma_range", 0.1)),
        )

    if op == "cryptomatte_select":
        crypto_src = params.get("crypto")
        if isinstance(crypto_src, (str, Path)):
            ids, cov = _parse_a3cr(Path(crypto_src).read_bytes())
        elif isinstance(crypto_src, (bytes, bytearray)):
            ids, cov = _parse_a3cr(bytes(crypto_src))
        else:
            arr = np.asarray(inputs[0] if inputs else crypto_src)
            if arr.ndim == 3 and arr.shape[2] >= 6 and arr.shape[2] % 2 == 0:
                ranks = arr.shape[2] // 2
                ids = arr[..., 0::2].astype(np.uint32)
                cov = arr[..., 1::2].astype(np.float32)
            else:
                raise Agent3DError("E_INVALID_ARGUMENT", "cryptomatte_select expects A3CR bytes/path or (H,W,2*R) array.")
        target_ids = {int(i) for i in (params.get("ids") or [])}
        mask = np.zeros(ids.shape[:2], dtype=np.float32)
        for r in range(ids.shape[2]):
            for tid in target_ids:
                mask += np.where(ids[..., r] == tid, cov[..., r], 0.0)
        return np.clip(mask, 0.0, 1.0).astype(np.float32)

    if op == "id_mask":
        buf = np.asarray(inputs[0])
        target_id = int(params.get("target_id", 1))
        mask = (buf.astype(np.int64) == target_id).astype(np.float32)
        if params.get("anti_alias", True):
            mask = ndimage.gaussian_filter(mask, sigma=0.6)
        return np.clip(mask, 0.0, 1.0).astype(np.float32)

    if op == "dilate_erode":
        mask = _as_scalar(inputs[0])
        dist = int(params.get("distance", 1))
        if dist == 0:
            return mask
        sz = abs(dist) * 2 + 1
        if dist > 0:
            return ndimage.grey_dilation(mask, size=(sz, sz)).astype(np.float32)
        return ndimage.grey_erosion(mask, size=(sz, sz)).astype(np.float32)

    if op == "z_combine":
        img_a, img_b = _broadcast_rgba(_as_rgba(inputs[0]), _as_rgba(inputs[2]))
        z_a = _as_scalar(inputs[1])
        z_b = _as_scalar(inputs[3])
        if params.get("anti_alias", True):
            diff = (z_b - z_a) * 20.0
            sel = (1.0 / (1.0 + np.exp(-np.clip(diff, -30.0, 30.0)))).astype(np.float32)[..., None]
            return (img_a * sel + img_b * (1.0 - sel)).astype(np.float32)
        use_a = (z_a <= z_b)[..., None]
        return np.where(use_a, img_a, img_b).astype(np.float32)

    if op == "output":
        arr = inputs[0]
        if params.get("path"):
            _write_image_file(arr, Path(params["path"]), fmt=params.get("fmt"))
        return arr

    raise Agent3DError("E_INVALID_ARGUMENT", f"Unknown compositor op: {op!r}")


def _bilateral_rgba(img: np.ndarray, *, guide: np.ndarray, sigma_spatial: float, sigma_range: float) -> np.ndarray:
    rad = max(1, min(4, int(round(sigma_spatial))))
    h, w, _ = img.shape
    num = np.zeros_like(img, dtype=np.float32)
    den = np.zeros((h, w, 1), dtype=np.float32)
    inv_2s2 = 1.0 / max(2.0 * sigma_spatial * sigma_spatial, 1e-6)
    inv_2r2 = 1.0 / max(2.0 * sigma_range * sigma_range, 1e-6)
    pad_i = np.pad(img, ((rad, rad), (rad, rad), (0, 0)), mode="edge")
    pad_g = np.pad(guide, ((rad, rad), (rad, rad), (0, 0)), mode="edge")
    for dy in range(-rad, rad + 1):
        for dx in range(-rad, rad + 1):
            ws = math.exp(-(dx * dx + dy * dy) * inv_2s2)
            shifted_g = pad_g[rad + dy : rad + dy + h, rad + dx : rad + dx + w]
            shifted_i = pad_i[rad + dy : rad + dy + h, rad + dx : rad + dx + w]
            d2 = np.sum((shifted_g - guide) ** 2, axis=2, keepdims=True)
            wr = np.exp(-d2 * inv_2r2) * ws
            num += shifted_i * wr
            den += wr
    return (num / np.maximum(den, 1e-8)).astype(np.float32)


# ---------------------------------------------------------------------------
# Public Fluent Namespace (scene.compositor)
# ---------------------------------------------------------------------------


class CompositorNamespace:
    """Fluent API for building, evaluating, and executing compositor graphs across frame sequences."""

    def __init__(self, scene: "Scene | None" = None, graph: CompositorGraph | None = None) -> None:
        self.scene = scene
        self.graph = graph if graph is not None else CompositorGraph()

    def set_buffer(self, name: str, data: np.ndarray) -> None:
        self.graph.set_buffer(name, data)

    def render_layer(self, pass_name: str = "beauty", *, layer: str = "default", data: np.ndarray | None = None, path: str | Path | None = None, width: int = 64, height: int = 64) -> CompositorHandle:
        if data is not None:
            self.graph.set_buffer(f"{layer}:{pass_name}", data)
        return self.graph.add_node("render_layer", [], pass_name=pass_name, layer=layer, path=str(path) if path else None, width=width, height=height)

    def depth_fog(self, depth: CompositorHandle | None = None, *, distance: float = 150.0, density: float = 0.2, color: tuple[float, float, float, float] = (0.75, 0.82, 0.9, 1.0)) -> CompositorHandle:
        ins = [depth] if depth is not None else []
        return self.graph.add_node("depth_fog", ins, distance=distance, density=density, color=color)

    def alpha_over(self, bg: CompositorHandle, fg: CompositorHandle, *, factor: float = 1.0) -> CompositorHandle:
        return self.graph.add_node("alpha_over", [bg, fg], factor=factor)

    def mix(self, a: CompositorHandle, b: CompositorHandle, *, factor: float = 0.5, mode: str = "mix") -> CompositorHandle:
        return self.graph.add_node("mix", [a, b], factor=factor, mode=mode)

    def color_balance(self, img: CompositorHandle, *, lift=(1.0, 1.0, 1.0), gamma=(1.0, 1.0, 1.0), gain=(1.0, 1.0, 1.0)) -> CompositorHandle:
        return self.graph.add_node("color_balance", [img], lift=lift, gamma=gamma, gain=gain)

    def rgb_curves(self, img: CompositorHandle, *, master=None, r=None, g=None, b=None) -> CompositorHandle:
        return self.graph.add_node("rgb_curves", [img], master=master, r=r, g=g, b=b)

    def hue_saturation(self, img: CompositorHandle, *, hue: float = 0.0, saturation: float = 1.0, value: float = 1.0) -> CompositorHandle:
        return self.graph.add_node("hue_saturation", [img], hue=hue, saturation=saturation, value=value)

    def exposure(self, img: CompositorHandle, *, stops: float = 0.0, offset: float = 0.0, gamma: float = 1.0) -> CompositorHandle:
        return self.graph.add_node("exposure", [img], stops=stops, offset=offset, gamma=gamma)

    def glare(self, img: CompositorHandle, *, threshold: float = 1.0, mix: float = 0.5, mode: str = "fog_glow", size: float = 7.0, streaks: int = 4) -> CompositorHandle:
        return self.graph.add_node("glare", [img], threshold=threshold, mix=mix, mode=mode, size=size, streaks=streaks)

    def bloom(self, img: CompositorHandle, *, threshold: float = 1.0, intensity: float = 0.5, radius: float = 5.0) -> CompositorHandle:
        return self.graph.add_node("bloom", [img], threshold=threshold, intensity=intensity, radius=radius)

    def lens_distortion(self, img: CompositorHandle, *, k1: float = 0.0, k2: float = 0.0) -> CompositorHandle:
        return self.graph.add_node("lens_distortion", [img], k1=k1, k2=k2)

    def chromatic_aberration(self, img: CompositorHandle, *, dispersion: float = 0.01) -> CompositorHandle:
        return self.graph.add_node("chromatic_aberration", [img], dispersion=dispersion)

    def depth_of_field(self, img: CompositorHandle, depth: CompositorHandle, *, focus_distance: float = 5.0, aperture: float = 2.8, max_blur: float = 8.0) -> CompositorHandle:
        return self.graph.add_node("depth_of_field", [img, depth], focus_distance=focus_distance, aperture=aperture, max_blur=max_blur)

    def vector_blur(self, img: CompositorHandle, motion_vectors: CompositorHandle, *, samples: int = 8, scale: float = 1.0) -> CompositorHandle:
        return self.graph.add_node("vector_blur", [img, motion_vectors], samples=samples, scale=scale)

    def defocus(self, img: CompositorHandle, *, radius: float = 4.0, shape: str = "disk") -> CompositorHandle:
        return self.graph.add_node("defocus", [img], radius=radius, shape=shape)

    def denoise(self, img: CompositorHandle, *, albedo: CompositorHandle | None = None, normal: CompositorHandle | None = None, strength: float = 1.0) -> CompositorHandle:
        ins = [img] + ([albedo] if albedo is not None else []) + ([normal] if normal is not None else [])
        return self.graph.add_node("denoise", ins, strength=strength)

    def cryptomatte_select(self, crypto: CompositorHandle | bytes | str | Path, ids: list[int]) -> CompositorHandle:
        if isinstance(crypto, CompositorHandle):
            return self.graph.add_node("cryptomatte_select", [crypto], ids=list(ids))
        return self.graph.add_node("cryptomatte_select", [], crypto=crypto, ids=list(ids))

    def id_mask(self, id_buffer: CompositorHandle, target_id: int, *, anti_alias: bool = True) -> CompositorHandle:
        return self.graph.add_node("id_mask", [id_buffer], target_id=target_id, anti_alias=anti_alias)

    def dilate_erode(self, mask: CompositorHandle, *, distance: int = 1) -> CompositorHandle:
        return self.graph.add_node("dilate_erode", [mask], distance=distance)

    def bilateral_blur(self, img: CompositorHandle, *, sigma_spatial: float = 2.0, sigma_range: float = 0.1) -> CompositorHandle:
        return self.graph.add_node("bilateral_blur", [img], sigma_spatial=sigma_spatial, sigma_range=sigma_range)

    def z_combine(self, img_a: CompositorHandle, z_a: CompositorHandle, img_b: CompositorHandle, z_b: CompositorHandle, *, anti_alias: bool = True) -> CompositorHandle:
        return self.graph.add_node("z_combine", [img_a, z_a, img_b, z_b], anti_alias=anti_alias)

    def output(self, node: CompositorHandle, path: str | Path, *, fmt: str | None = None) -> dict[str, Any]:
        dest = Path(path)
        if not dest.is_absolute() and self.scene is not None:
            dest = self.scene.root / dest
        arr = self.graph.evaluate(node)
        written = _write_image_file(arr, dest, fmt=fmt)
        return {
            "path": str(written),
            "shape": list(arr.shape),
            "dtype": str(arr.dtype),
            "min": float(np.min(arr)),
            "max": float(np.max(arr)),
        }

    def render_sequence(
        self,
        frames: list[int] | range,
        out_pattern: str,
        *,
        target: CompositorHandle | None = None,
        frame_provider: Callable[[int], dict[str, np.ndarray]] | None = None,
        fmt: str | None = None,
    ) -> list[dict[str, Any]]:
        """15.23: Evaluate the compositor graph across a sequence of frame numbers."""
        results: list[dict[str, Any]] = []
        for fr in frames:
            if frame_provider is not None:
                for key, buf in (frame_provider(int(fr)) or {}).items():
                    self.graph.set_buffer(key, buf)
            else:
                self.graph.clear_cache()
            arr = self.graph.evaluate(target)
            out_path = Path(out_pattern.format(frame=int(fr)))
            if not out_path.is_absolute() and self.scene is not None:
                out_path = self.scene.root / out_path
            written = _write_image_file(arr, out_path, fmt=fmt)
            results.append({"frame": int(fr), "path": str(written), "shape": list(arr.shape), "mean": float(np.mean(arr))})
        return results

    def to_dict(self) -> dict[str, Any]:
        return self.graph.to_dict()
