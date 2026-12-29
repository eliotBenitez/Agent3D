"""End-to-end native verification tests for Section 14 (Path Tracer v2 wired into native_photo.cpp + libopenvdb)."""

from __future__ import annotations

import struct
import tempfile
import threading
import time
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from agent3d import Scene
from agent3d.openvdb_native import is_available as openvdb_available, sample_vdb_world
from agent3d.path_tracer_v2 import RenderControl, VDBGrid


def _make_scene(proj_dir: Path) -> Scene:
    scene = Scene(proj_dir)
    scene.apply(
        {
            "mode": "solid",
            "params": {},
            "objects": {
                "floor": {
                    "shape": ["box", 6.0, 6.0, 0.2],
                    "at": [0.0, 0.0, -0.1],
                    "material": {"color": "#c8c8c8", "roughness": 0.85},
                },
                "box": {
                    "shape": ["box", 0.8, 0.8, 0.8],
                    "at": [0.0, 0.0, 0.4],
                    "material": {"color": "#d44b3e", "roughness": 0.35},
                },
            },
            "scene": {
                "render": {"engine": "agent3d", "exposure": 0.0, "tonemap": "aces"},
                "camera": {"at": [2.2, -2.6, 1.8], "look": [0.0, 0.0, 0.4], "fov": 45},
                "lights": [
                    {"kind": "point", "at": [1.5, -1.5, 2.8], "power": 220, "color": "#ffffff"},
                ],
                "world": {"color": "#202835", "strength": 0.15},
            },
        }
    )
    return scene


class TestNativeSection14(unittest.TestCase):
    def test_real_openvdb_binary_and_volume_render(self) -> None:
        """14.23, 14.24: True OpenVDB (.vdb) binary header, round-trip, world sampling, and native volume render."""
        self.assertTrue(openvdb_available(), "libopenvdb must be available on this host")
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            vdb_path = td / "cloud.vdb"
            grid = VDBGrid(origin=(-0.5, -0.5, 0.2), voxel_size=0.25)
            for ix in range(4):
                for iy in range(4):
                    for iz in range(4):
                        grid.set(ix, iy, iz, 2.0)
            grid.save(vdb_path)

            # Verify genuine OpenVDB magic header (' BDV\x00\x00\x00\x00')
            self.assertEqual(vdb_path.read_bytes()[:8], b" BDV\x00\x00\x00\x00")
            loaded = VDBGrid.load(vdb_path)
            self.assertEqual(len(loaded.voxels), 64)
            self.assertAlmostEqual(loaded.voxels[(1, 1, 1)], 2.0, places=5)
            vals = sample_vdb_world(vdb_path, [(0.0, 0.0, 0.5), (5.0, 5.0, 5.0)])
            self.assertGreater(float(vals[0]), 1.5)
            self.assertAlmostEqual(float(vals[1]), 0.0, places=5)

            scene = _make_scene(td / "proj")
            base = scene.render_photo(size="160x120", spp=8, backend="cpu")
            arr_base = np.asarray(Image.open(base["file"]), dtype=np.float32).copy()
            vol = scene.render_photo(
                size="160x120",
                spp=8,
                backend="cpu",
                render_v2={"volumes": [{"vdb_path": str(vdb_path), "sigma_t": 2.5, "albedo": 0.9, "g": 0.2}]},
            )
            arr_vol = np.asarray(Image.open(vol["file"]), dtype=np.float32).copy()
            # Volume must visibly alter rendered pixels
            self.assertGreater(float(np.mean(np.abs(arr_vol - arr_base))), 0.5)

    def test_adaptive_checkpoint_tiles_linking_visibility_and_buffers(self) -> None:
        """14.03-14.09, 14.12-14.14, 14.18, 14.21-14.22, 14.25-14.30: Real native render_photo() integration."""
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            scene = _make_scene(td / "proj")
            cp_file = td / "ckpt.bin"

            # Adaptive sampling + checkpoint out + profile + cryptomatte + aov + deep + shadow_catcher + curves + motion blur
            r1 = scene.render_photo(
                size="160x120",
                spp=8,
                backend="cpu",
                render_v2={
                    "adaptive_threshold": 0.15,
                    "adaptive_min_spp": 4,
                    "checkpoint_out": str(cp_file),
                    "profile": True,
                    "cryptomatte": True,
                    "aov": True,
                    "deep": True,
                    "shadow_catchers": ["floor"],
                    "curves": [
                        {"p0": [-0.5, -0.5, 0.8], "p1": [0.5, -0.5, 1.4], "r0": 0.04, "r1": 0.02, "color": [0.9, 0.7, 0.1]}
                    ],
                    "motion_blur": {"box": [0.3, 0.0, 0.0]},
                    "ies_profiles": {0: [1.0] * 60 + [0.2] * 121},
                    "portals": [{"origin": [-1.0, -1.0, 2.0], "u": [2.0, 0.0, 0.0], "v": [0.0, 2.0, 0.0]}],
                    "material_bounces": {"box": {"diffuse": 2, "glossy": 2, "transmission": 2}},
                },
            )
            self.assertIn("adaptive", r1)
            self.assertGreater(r1["adaptive"]["saved_pct"], 0.0)
            self.assertIn("profile_objects", r1)
            self.assertTrue(cp_file.is_file())
            self.assertEqual(cp_file.read_bytes()[:4], b"A3DC")

            arts = r1["artifacts"]
            cr_data = Path(arts["cryptomatte_out"]).read_bytes()
            self.assertEqual(cr_data[:4], b"A3CR")
            av_data = Path(arts["aov_out"]).read_bytes()
            self.assertEqual(av_data[:4], b"A3AV")
            sc_data = Path(arts["shadow_catcher_out"]).read_bytes()
            self.assertEqual(sc_data[:4], b"A3SC")
            dp_data = Path(arts["deep_out"]).read_bytes()
            self.assertEqual(dp_data[:4], b"A3DP")

            # Verify AOV depth buffer has real positive depths
            cw, ch, nch = struct.unpack("<iii", av_data[4:16])
            self.assertEqual((cw, ch, nch), (160, 120, 11))
            av_arr = np.frombuffer(av_data[16:], dtype=np.float32).reshape(ch, cw, nch)
            self.assertGreater(float(np.max(av_arr[:, :, 0])), 1.0)

            # Progressive checkpoint resume (14.13, 14.14)
            r2 = scene.render_photo(
                size="160x120",
                spp=4,
                backend="cpu",
                render_v2={"checkpoint_in": str(cp_file), "checkpoint_out": str(cp_file)},
            )
            self.assertTrue(Path(r2["file"]).is_file())

            # Light linking visibly darkens scene when light 0 unlinked (14.03)
            r_lit = scene.render_photo(size="160x120", spp=4, backend="cpu", render_v2={"light_linking": {"floor": 1, "box": 1}})
            arr_lit = np.asarray(Image.open(r_lit["file"]), dtype=np.float32).copy()
            r_dark = scene.render_photo(size="160x120", spp=4, backend="cpu", render_v2={"light_linking": {"floor": 0, "box": 0}})
            arr_dark = np.asarray(Image.open(r_dark["file"]), dtype=np.float32).copy()
            m_lit = float(np.mean(arr_lit))
            m_dark = float(np.mean(arr_dark))
            self.assertGreater(m_lit, m_dark + 5.0)

            # Ray visibility camera=False hides box (14.06)
            r_vis = scene.render_photo(size="160x120", spp=4, backend="cpu", render_v2={"ray_visibility": {"box": {"camera": False, "shadow": True}}})
            arr_vis = np.asarray(Image.open(r_vis["file"]), dtype=np.float32).copy()
            red_lit = int(np.sum((arr_lit[:, :, 0] - arr_lit[:, :, 2]) > 50))
            red_vis = int(np.sum((arr_vis[:, :, 0] - arr_vis[:, :, 2]) > 50))
            self.assertGreater(red_lit, 50)
            self.assertLess(red_vis, red_lit // 4)

            # Parallel tile rendering (14.18)
            r_tile = scene.render_photo(size="160x120", spp=4, backend="cpu", render_v2={"workers": 2})
            self.assertEqual(r_tile["workers"], 2)
            self.assertEqual(r_tile["tiles_rendered"], 2)
            self.assertEqual(Image.open(r_tile["file"]).size, (160, 120))

            # Light groups & View layers (14.05, 14.28)
            r_passes = scene.render_photo(
                size="160x120",
                spp=4,
                backend="cpu",
                render_v2={"light_groups": {"key": [0]}, "view_layers": {"only_box": ["box"]}},
            )
            self.assertTrue(Path(r_passes["light_groups"]["key"]).is_file())
            self.assertTrue(Path(r_passes["view_layers"]["only_box"]).is_file())

    def test_render_control_cancel_native_subprocess(self) -> None:
        """14.20: Cancelling RenderControl terminates an active native render subprocess."""
        with tempfile.TemporaryDirectory() as tmp:
            scene = _make_scene(Path(tmp) / "proj")
            ctrl = RenderControl()

            def _cancel_soon():
                time.sleep(0.05)
                ctrl.cancel()

            t = threading.Thread(target=_cancel_soon, daemon=True)
            t.start()
            with self.assertRaises(RuntimeError) as ctx:
                scene.render_photo(size="640x480", spp=64, backend="cpu", render_control=ctrl)
            t.join(timeout=2.0)
            self.assertIn("cancelled", str(ctx.exception).lower())


if __name__ == "__main__":
    unittest.main()
