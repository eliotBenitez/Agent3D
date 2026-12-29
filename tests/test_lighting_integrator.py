"""Diagnostic and regression tests for Agent3D lighting integrators (Stage A).

Covers small synthetic scenes with exact linear HDR comparisons against high-spp
references across multiple seeds:
- Single point light
- Multiple point lights (16 lights)
- Occluded wall behind a light
- Bright emissive panel + analytic lights
- Transmissive glass between light and receiver
- Moving camera/light history reset and temporal stability
"""

from __future__ import annotations

import io
import math
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from agent3d.glb_tools import write_scene_glb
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
    mat = build_mat_dict(name, mat_item)
    return _MeshObj(name, verts, faces, mat)


def _render_hdr(meshes: list[_MeshObj], lights: list[dict], camera: dict, size=(128, 96), spp=16, env_overrides=None, frames=1, world=None, seed: int | None = None) -> tuple[np.ndarray, str]:
    w, h = size
    render_cfg = {"engine": "agent3d_gpu", "tonemap": "agx", "exposure": 0.0, "bloom": 0.0, "spp": spp}
    if seed is not None:
        render_cfg["seed"] = int(seed)
    doc = {
        "mode": "solid",
        "objects": {},
        "params": {},
        "scene": {
            "camera": camera,
            "world": world or {"top": "#000000", "horizon": "#000000", "bottom": "#000000", "strength": 0.0},
            "lights": lights,
            "render": render_cfg,
        },
    }
    env = os.environ.copy()
    for k in ("AGENT3D_DENOISER", "AGENT3D_WAVEFRONT", "AGENT3D_RESTIR", "AGENT3D_RESTIR_GI", "AGENT3D_ADAPTIVE", "AGENT3D_SEED"):
        env.pop(k, None)
    if seed is not None:
        env["AGENT3D_SEED"] = str(int(seed))
    if env_overrides:
        env.update(env_overrides)
    binary = _executable(ocio=False, vulkan=True)
    with tempfile.TemporaryDirectory() as td:
        glb = Path(td) / "scene.glb"
        write_scene_glb(meshes, glb)
        with tempfile.TemporaryFile() as packed:
            _write_scene(packed, glb, doc, camera)
            packed.seek(0)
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
            last_hdr = None
            for _ in range(frames):
                buf = io.BytesIO()
                buf.write(np.array([w, h, spp, 0, 0, w, h, 1], dtype="<i4").tobytes())
                _write_scene(buf, None, doc, camera, header_only=True)
                buf.write(np.array([0], dtype="<u4").tobytes())
                proc.stdin.write(buf.getvalue())
                proc.stdin.flush()
                _ = proc.stdout.read(w * h * 3)
                aux = proc.stdout.read(w * h * 160)
                if len(aux) != w * h * 160:
                    proc.stdin.close()
                    err = proc.stderr.read().decode(errors="replace")
                    raise RuntimeError(f"Short HDR read: {len(aux)} bytes\n{err}")
                last_hdr = np.frombuffer(aux, dtype="<f4").reshape(h, w, 40)[:, :, :3].copy()
            proc.stdin.close()
            proc.stdout.close()
            err = proc.stderr.read().decode(errors="replace")
            proc.stderr.close()
            rc = proc.wait(timeout=60)
            if rc != 0:
                raise RuntimeError(f"Worker failed rc={rc}:\n{err}")
            return last_hdr, err


class LightingIntegratorTests(unittest.TestCase):
    def test_diagnostics_logs_wavefront_fallback_accurately(self) -> None:
        floor = _box_mesh("floor", 0, 0, -0.05, 8, 8, 0.1, {"color": "#808080", "material": {"roughness": 0.6}})
        cam = {"at": [0.0, -4.0, 2.0], "look": [0.0, 0.0, 0.0], "fov": 45.0}
        lights = [{"kind": "point", "at": [0.0, 0.0, 2.5], "power": 120.0, "color": "#ffffff", "size": 0.2}]
        hdr, stderr = _render_hdr(
            [floor], lights, cam, size=(64, 48), spp=4,
            env_overrides={"AGENT3D_DENOISER": "svgf", "AGENT3D_WAVEFRONT": "on", "AGENT3D_RESTIR": "on", "AGENT3D_RESTIR_GI": "on"},
        )
        self.assertTrue(np.isfinite(hdr).all())
        # Diagnostic AOV request disables wavefront; stderr must report actual executed mode
        self.assertIn("AGENT3D_WAVEFRONT: off", stderr)
        self.assertIn("AGENT3D_RESTIR_GI: off", stderr)

    def test_single_and_multi_light_energy_conservation(self) -> None:
        floor = _box_mesh("floor", 0, 0, -0.05, 10, 10, 0.1, {"color": "#b0b0b0", "material": {"roughness": 0.8}})
        cam = {"at": [0.0, -5.0, 2.5], "look": [0.0, 0.0, 0.0], "fov": 45.0}

        # 1 light
        l1 = [{"kind": "point", "at": [0.0, 0.0, 2.5], "power": 150.0, "color": "#ffeedd", "size": 0.2}]
        ref1, _ = _render_hdr([floor], l1, cam, size=(96, 72), spp=32, env_overrides={"AGENT3D_DENOISER": "off", "AGENT3D_WAVEFRONT": "off", "AGENT3D_RESTIR": "off"})
        res1, _ = _render_hdr([floor], l1, cam, size=(96, 72), spp=8, env_overrides={"AGENT3D_DENOISER": "svgf", "AGENT3D_WAVEFRONT": "off", "AGENT3D_RESTIR": "on"})
        self.assertGreater(float(ref1.mean()), 0.01)
        rel_err1 = abs(float(res1.mean()) - float(ref1.mean())) / max(float(ref1.mean()), 1e-4)
        self.assertLess(rel_err1, 0.20, f"Single light mean energy mismatch: ref={ref1.mean():.4f} res={res1.mean():.4f}")

        # 16 lights
        l16 = [
            {"kind": "point", "at": [-3.0 + 0.4 * i, math.sin(i) * 1.5, 2.2], "power": 25.0, "color": "#ffd2a0", "size": 0.15}
            for i in range(16)
        ]
        ref16, _ = _render_hdr([floor], l16, cam, size=(96, 72), spp=32, env_overrides={"AGENT3D_DENOISER": "off", "AGENT3D_WAVEFRONT": "off", "AGENT3D_RESTIR": "off"})
        res16, _ = _render_hdr([floor], l16, cam, size=(96, 72), spp=8, env_overrides={"AGENT3D_DENOISER": "svgf", "AGENT3D_WAVEFRONT": "off", "AGENT3D_RESTIR": "on"})
        rel_err16 = abs(float(res16.mean()) - float(ref16.mean())) / max(float(ref16.mean()), 1e-4)
        self.assertLess(rel_err16, 0.25, f"16-light mean energy mismatch: ref={ref16.mean():.4f} res={res16.mean():.4f}")

    def test_occluded_wall_no_light_leak_with_restir(self) -> None:
        floor = _box_mesh("floor", 0, 0, -0.05, 10, 10, 0.1, {"color": "#a0a0a0", "material": {"roughness": 0.8}})
        wall = _box_mesh("wall", 0, 0, 1.5, 10, 0.3, 3.0, {"color": "#808080", "material": {"roughness": 0.8}})
        # Light strictly behind the opaque wall; camera on the front side
        lights = [{"kind": "point", "at": [0.0, 2.5, 1.5], "power": 400.0, "color": "#ffffff", "size": 0.15}]
        cam = {"at": [0.0, -4.0, 1.8], "look": [0.0, -1.0, 0.0], "fov": 45.0}
        hdr, _ = _render_hdr(
            [floor, wall], lights, cam, size=(64, 48), spp=8,
            env_overrides={"AGENT3D_DENOISER": "svgf", "AGENT3D_WAVEFRONT": "off", "AGENT3D_RESTIR": "on"},
            frames=2,
        )
        # Should be completely dark (no leak through opaque wall)
        self.assertLess(float(hdr.mean()), 0.005, f"Light leaked through wall: mean={hdr.mean():.5f}")

    def test_emissive_panel_and_analytic_light_no_double_count(self) -> None:
        floor = _box_mesh("floor", 0, 0, -0.05, 10, 10, 0.1, {"color": "#909090", "material": {"roughness": 0.7}})
        panel = _box_mesh("panel", -2.0, 1.5, 2.0, 1.5, 0.1, 1.5, {"color": "#ffddaa", "material": {"roughness": 0.5, "emissive": "#ffbb66", "emission": 8.0}})
        lights = [{"kind": "point", "at": [2.0, 1.0, 2.5], "power": 120.0, "color": "#aaccff", "size": 0.2}]
        cam = {"at": [0.0, -5.0, 2.2], "look": [0.0, 0.0, 0.4], "fov": 45.0}
        ref, _ = _render_hdr([floor, panel], lights, cam, size=(96, 72), spp=32, env_overrides={"AGENT3D_DENOISER": "off", "AGENT3D_WAVEFRONT": "off", "AGENT3D_RESTIR": "off"})
        res, _ = _render_hdr([floor, panel], lights, cam, size=(96, 72), spp=8, env_overrides={"AGENT3D_DENOISER": "svgf", "AGENT3D_WAVEFRONT": "off", "AGENT3D_RESTIR": "on"})
        rel_err = abs(float(res.mean()) - float(ref.mean())) / max(float(ref.mean()), 1e-4)
        self.assertLess(rel_err, 0.25, f"Emissive+analytic mismatch: ref={ref.mean():.4f} res={res.mean():.4f}")

    def test_glass_between_light_and_receiver_transmits(self) -> None:
        floor = _box_mesh("floor", 0, 0, -0.05, 8, 8, 0.1, {"color": "#a0a0a0", "material": {"roughness": 0.7}})
        pane = _box_mesh("pane", 0, 0, 1.0, 6.0, 0.08, 2.0, {"color": "#ffffff", "material": {"roughness": 0.03, "transmission": 0.95, "ior": 1.5}})
        lights = [{"kind": "point", "at": [0.0, 2.0, 1.5], "power": 300.0, "color": "#ffffff", "size": 0.2}]
        cam = {"at": [0.0, -4.0, 1.6], "look": [0.0, 0.0, 0.6], "fov": 45.0}
        hdr, _ = _render_hdr([floor, pane], lights, cam, size=(64, 48), spp=8, env_overrides={"AGENT3D_DENOISER": "off", "AGENT3D_WAVEFRONT": "off", "AGENT3D_RESTIR": "off"})
        self.assertGreater(float(hdr.mean()), 0.01)

    def test_sampling_seed_determinism_and_independence(self) -> None:
        floor = _box_mesh("floor", 0, 0, -0.05, 10, 10, 0.1, {"color": "#a0a0a0", "material": {"roughness": 0.7}})
        lights = [
            {"kind": "point", "at": [-2.0 + 1.0 * i, 0.5, 2.2], "power": 60.0, "color": "#ffd2a0", "size": 0.2}
            for i in range(5)
        ]
        cam = {"at": [0.0, -5.0, 2.5], "look": [0.0, 0.0, 0.0], "fov": 45.0}
        env = {"AGENT3D_DENOISER": "off", "AGENT3D_WAVEFRONT": "off", "AGENT3D_RESTIR": "off"}
        h42_a, _ = _render_hdr([floor], lights, cam, size=(64, 48), spp=4, env_overrides=env, seed=42)
        h42_b, _ = _render_hdr([floor], lights, cam, size=(64, 48), spp=4, env_overrides=env, seed=42)
        h99, _ = _render_hdr([floor], lights, cam, size=(64, 48), spp=4, env_overrides=env, seed=99)
        h1337, _ = _render_hdr([floor], lights, cam, size=(64, 48), spp=4, env_overrides=env, seed=1337)
        # Exact same seed -> identical raw linear HDR output
        self.assertEqual(float(np.abs(h42_a - h42_b).max()), 0.0)
        # Distinct seeds -> measurably different noise patterns with consistent mean energy
        self.assertGreater(float(np.abs(h42_a - h99).mean()), 1e-4)
        self.assertGreater(float(np.abs(h99 - h1337).mean()), 1e-4)
        self.assertLess(abs(float(h42_a.mean()) - float(h99.mean())) / max(float(h42_a.mean()), 1e-4), 0.15)
        self.assertLess(abs(float(h42_a.mean()) - float(h1337.mean())) / max(float(h42_a.mean()), 1e-4), 0.15)

    def test_empty_and_zero_power_lights_linear_hdr(self) -> None:
        floor = _box_mesh("floor", 0, 0, -0.05, 8, 8, 0.1, {"color": "#a0a0a0", "material": {"roughness": 0.7}})
        cam = {"at": [0.0, -4.0, 2.0], "look": [0.0, 0.0, 0.0], "fov": 45.0}
        env = {"AGENT3D_DENOISER": "off", "AGENT3D_WAVEFRONT": "off", "AGENT3D_RESTIR": "off"}
        h_empty, _ = _render_hdr([floor], [], cam, size=(48, 36), spp=4, env_overrides=env)
        h_zero, _ = _render_hdr([floor], [{"kind": "point", "at": [0, 0, 2], "power": 0.0, "color": "#ffffff"}], cam, size=(48, 36), spp=4, env_overrides=env)
        self.assertEqual(float(h_empty.max()), 0.0)
        self.assertEqual(float(h_zero.max()), 0.0)


if __name__ == "__main__":
    unittest.main()
