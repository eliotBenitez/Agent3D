"""Smoke tests for the Mountain Town stress-test scene generator."""

from __future__ import annotations

import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "examples"))

import mountain_town  # noqa: E402
from agent3d.assembly import execute_scene  # noqa: E402


class MountainTownTests(unittest.TestCase):
    def test_build_and_validate_scene(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            project_dir = Path(td) / "town"
            project_dir.mkdir()
            doc, stats = mountain_town.build(project_dir)
            rev = execute_scene(project_dir, "apply", doc, expected=0)
            self.assertTrue((project_dir / rev["file"]).is_file())
            self.assertGreaterEqual(stats["buildings"], 50)
            self.assertLessEqual(stats["analytic_lights"], 16)
            self.assertLessEqual(stats["mesh_buckets"], 32)
            self.assertGreater(stats["total_triangles"], 10_000)
            # Indexed terrain/river should keep vertex count substantially below 2.5x triangles
            self.assertLess(stats["total_vertices"], stats["total_triangles"] * 2)

    def test_light_limit_raises_instead_of_dropping(self) -> None:
        town = mountain_town.MountainTown(seed=1)
        for i in range(16):
            town._add_light([float(i), 0.0, 2.0], 100.0)
        with self.assertRaises(ValueError):
            town._add_light([99.0, 0.0, 2.0], 100.0)

    def test_hero_foundation_clears_all_corners_and_road_yaw_matches_tangent(self) -> None:
        h1_y = -21.0
        h1_x = mountain_town.west_road_x(h1_y) - 6.2
        z_min, z_max = mountain_town.MountainTown._foundation_bounds(h1_x, h1_y, 6.4, 5.2, 0.14)
        self.assertGreaterEqual(z_max, z_min)
        z_floor = z_max + 0.15
        c, s = math.cos(0.14), math.sin(0.14)
        for lx in (-3.2, 3.2):
            for ly in (-2.6, 2.6):
                wx = h1_x + lx * c - ly * s
                wy = h1_y + lx * s + ly * c
                self.assertGreater(z_floor, mountain_town.terrain_height(wx, wy))

        # Local +Y rotated by road_yaw(y) must point along (+river_dx_dy(y), +1)
        yaw = mountain_town.road_yaw(10.0)
        tx, ty = -math.sin(yaw), math.cos(yaw)
        slope = mountain_town.river_dx_dy(10.0)
        self.assertAlmostEqual(tx / ty, slope, places=6)

    def test_flythrough_camera_valid(self) -> None:
        for t in (0.0, 0.25, 0.5, 0.75, 1.0):
            cam = mountain_town.flythrough_camera(t)
            for key in ("at", "look"):
                self.assertEqual(len(cam[key]), 3)
                self.assertTrue(all(math.isfinite(v) for v in cam[key]))
            self.assertTrue(10.0 <= cam["fov"] <= 120.0)

    def test_cli_refuses_non_project_dir_even_with_force(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sentinel = Path(td) / "keep.txt"
            sentinel.write_text("important")
            res = subprocess.run(
                [sys.executable, str(ROOT / "examples" / "mountain_town.py"), td, "--force"],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(res.returncode, 0)
            self.assertTrue(sentinel.is_file())
            self.assertEqual(sentinel.read_text(), "important")

    def test_cli_refuses_existing_project_without_force(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            marker = Path(td) / "assembly.json"
            marker.write_text("[]")
            res = subprocess.run(
                [sys.executable, str(ROOT / "examples" / "mountain_town.py"), td],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(res.returncode, 0)
            self.assertTrue(marker.is_file())


if __name__ == "__main__":
    unittest.main()
