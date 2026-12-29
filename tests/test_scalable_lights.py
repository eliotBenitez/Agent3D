"""Integration tests for scalable analytic lights and Light BVH (Stage C)."""

from __future__ import annotations

import io
import math
import os
import subprocess
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

from agent3d.glb_tools import write_scene_glb
from agent3d.materials import validate_scene_cfg
from agent3d.mesh_io import build_mat_dict
from agent3d.mesh_stage import _MeshObj
from agent3d.native_photo import _executable, _write_scene


def _box_mesh(name: str, cx: float, cy: float, cz: float, sx: float, sy: float, sz: float, mat_item: dict) -> _MeshObj:
    hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
    verts = [
        (cx - hx, cy - hy, cz - hz), (cx + hx, cy - hy, cz - hz),
        (cx + hx, cy + hy, cz - hz), (cx - hx, cy + hy, cz - hz),
        (cx - hx, cy - hy, cz + hz), (cx + hx, cy - hy, cz + hz),
        (cx + hx, cy + hy, cz + hz), (cx - hx, cy + hy, cz + hz),
    ]
    faces = [
        (0, 3, 2), (0, 2, 1),
        (4, 5, 6), (4, 6, 7),
        (0, 1, 5), (0, 5, 4),
        (2, 3, 7), (2, 7, 6),
        (1, 2, 6), (1, 6, 5),
        (3, 0, 4), (3, 4, 7),
    ]
    return _MeshObj(name, verts, faces, build_mat_dict(name, mat_item))


def _render_scene(meshes, lights, camera, size=(96, 64), spp=4, env_overrides=None):
    w, h = size
    doc = {
        "mode": "solid",
        "objects": {},
        "params": {},
        "scene": {
            "camera": camera,
            "world": {"top": "#000000", "horizon": "#000000", "bottom": "#000000", "strength": 0.0},
            "lights": lights,
            "render": {"engine": "agent3d_gpu", "tonemap": "agx", "exposure": 0.0, "bloom": 0.0, "spp": spp},
        },
    }
    env = os.environ.copy()
    for k in ("AGENT3D_DENOISER", "AGENT3D_WAVEFRONT", "AGENT3D_RESTIR", "AGENT3D_RESTIR_GI", "AGENT3D_ADAPTIVE"):
        env.pop(k, None)
    if env_overrides:
        env.update(env_overrides)
    binary = _executable(ocio=False, vulkan=True)
    with tempfile.TemporaryDirectory() as td:
        glb = Path(td) / "scene.glb"
        write_scene_glb(meshes, glb)
        with tempfile.TemporaryFile() as packed:
            _write_scene(packed, glb, doc, camera)
            packed.seek(0)
            t0 = time.perf_counter()
            proc = subprocess.Popen(
                [str(binary), "0", "0", "0"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=env,
            )
            while chunk := packed.read(1024 * 1024):
                proc.stdin.write(chunk)
            proc.stdin.flush()
            buf = io.BytesIO()
            buf.write(np.array([w, h, spp, 0, 0, w, h, 1], dtype="<i4").tobytes())
            _write_scene(buf, None, doc, camera, header_only=True)
            buf.write(np.array([0], dtype="<u4").tobytes())
            proc.stdin.write(buf.getvalue())
            proc.stdin.flush()
            _ = proc.stdout.read(w * h * 3)
            aux = proc.stdout.read(w * h * 160)
            proc.stdin.close()
            proc.stdout.close()
            err = proc.stderr.read().decode(errors="replace")
            proc.stderr.close()
            rc = proc.wait(timeout=60)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            if rc != 0 or len(aux) != w * h * 160:
                raise RuntimeError(f"Render failed rc={rc} len={len(aux)}:\n{err}")
            return np.frombuffer(aux, dtype="<f4").reshape(h, w, 40)[:, :, :3].copy(), dt_ms


def _num(x):
    if not isinstance(x, (int, float)):
        raise ValueError("Expected number")
    return x


def _vec(x, n):
    if not isinstance(x, list) or len(x) != n:
        raise ValueError("Expected vec")
    return x


class ScalableLightsTests(unittest.TestCase):
    def test_validation_legacy_vs_scalable_profile(self) -> None:
        lights_64 = [{"kind": "point", "at": [float(i), 0.0, 2.0], "power": 10.0} for i in range(64)]
        # Scalable profile accepts 64+ lights
        validate_scene_cfg({"lights": lights_64, "light_profile": "scalable"}, _num, _vec)
        validate_scene_cfg({"lights": lights_64}, _num, _vec)
        # Legacy profile still enforces 16-light limit
        with self.assertRaises(ValueError):
            validate_scene_cfg({"lights": lights_64, "light_profile": "legacy"}, _num, _vec)

    def test_empty_and_zero_power_lights(self) -> None:
        floor = _box_mesh("floor", 0, 0, -0.05, 8, 8, 0.1, {"color": "#808080", "material": {"roughness": 0.7}})
        cam = {"at": [0.0, -4.0, 2.0], "look": [0.0, 0.0, 0.0], "fov": 45.0}
        hdr0, _ = _render_scene([floor], [], cam, size=(64, 48), spp=4)
        self.assertTrue(np.isfinite(hdr0).all())
        self.assertLess(float(hdr0.max()), 1e-4)

        zeros = [{"kind": "point", "at": [float(i), 0.0, 2.0], "power": 0.0} for i in range(8)]
        hdr_z, _ = _render_scene([floor], zeros, cam, size=(64, 48), spp=4)
        self.assertTrue(np.isfinite(hdr_z).all())
        self.assertLess(float(hdr_z.max()), 1e-4)

    def test_lights_beyond_index_15_illuminate_scene(self) -> None:
        floor = _box_mesh("floor", 0, 0, -0.05, 16, 16, 0.1, {"color": "#b0b0b0", "material": {"roughness": 0.8}})
        cam = {"at": [0.0, -7.0, 3.5], "look": [0.0, 0.0, 0.0], "fov": 50.0}
        # First 16 lights are zero power; light index 20 is bright
        lights = [{"kind": "point", "at": [-5.0 + 0.2 * i, 0.0, 2.5], "power": 0.0} for i in range(20)]
        lights.append({"kind": "point", "at": [0.0, 0.0, 2.5], "power": 250.0, "color": "#ffcc88", "size": 0.2})
        hdr, _ = _render_scene([floor], lights, cam, size=(96, 64), spp=8, env_overrides={"AGENT3D_DENOISER": "off", "AGENT3D_WAVEFRONT": "off", "AGENT3D_RESTIR": "off"})
        self.assertGreater(float(hdr.mean()), 0.02, f"Light index > 15 failed to illuminate frame: mean={hdr.mean():.5f}")

    def test_light_counts_1_16_64_128_512(self) -> None:
        floor = _box_mesh("floor", 0, 0, -0.05, 32, 32, 0.1, {"color": "#999999", "material": {"roughness": 0.75}})
        cam = {"at": [0.0, -12.0, 6.0], "look": [0.0, 0.0, 0.0], "fov": 52.0}
        for count in (1, 16, 64, 128, 512):
            lights = []
            for i in range(count):
                ang = (2.0 * math.pi * i) / max(count, 1)
                rad = 2.0 + 8.0 * ((i % 7) / 6.0)
                lights.append({
                    "kind": "point",
                    "at": [rad * math.cos(ang), rad * math.sin(ang), 2.5],
                    "power": 300.0 / count,
                    "color": "#ffd9a8",
                    "size": 0.15,
                })
            hdr, dt_ms = _render_scene(
                [floor], lights, cam, size=(96, 64), spp=4,
                env_overrides={"AGENT3D_DENOISER": "off", "AGENT3D_WAVEFRONT": "off", "AGENT3D_RESTIR": "off"},
            )
            self.assertTrue(np.isfinite(hdr).all(), f"Non-finite HDR with {count} lights")
            self.assertGreater(float(hdr.mean()), 0.005, f"Too dark with {count} lights: {hdr.mean():.5f}")
            print(f"[lights={count:3d}] mean_hdr={hdr.mean():.4f} time_ms={dt_ms:.1f}")


if __name__ == "__main__":
    unittest.main()
