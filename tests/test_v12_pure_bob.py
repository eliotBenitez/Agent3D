"""Tests proving Agent3D Pure-Bob procedural LiDAR pipeline runs with ZERO Blender calls."""

import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agent3d.animate import render_bob_cinema, render_bob_photo

from agent3d import DEMOS, HERE


def _no_blender_wrapper(real_run):
    def wrapped(cmd, *args, **kwargs):
        cmd_list = cmd if isinstance(cmd, (list, tuple)) else [str(cmd)]
        for part in cmd_list:
            assert "blender" not in Path(str(part)).name.lower(), (
                f"Forbidden Blender invocation detected in pure-Bob path: {cmd_list}"
            )
        return real_run(cmd, *args, **kwargs)

    return wrapped


class TestPureBobZeroBlender(unittest.TestCase):
    def test_pure_bob_photo_and_mp4_never_call_blender(self):
        real_run = subprocess.run
        doc = json.loads((HERE / "examples" / "lidar_pointnet_hag.json").read_text())
        with patch("agent3d.animate.subprocess.run", side_effect=_no_blender_wrapper(real_run)):
            with tempfile.TemporaryDirectory() as td:
                png = Path(td) / "hero.png"
                info = render_bob_photo(doc, png, size="320x240", spp=4, frame=48, fps=24)
                self.assertGreater(info["bytes"], 1000)

                mp4 = Path(td) / "anim.mp4"
                vinfo = render_bob_cinema(
                    doc, mp4, fmt="mp4", frames=6, fps=12, size="320x240", spp=4, timeout=120
                )
                self.assertGreater(vinfo["bytes"], 1000)

    def test_all_three_lidar_examples_render_pure_bob_zero_blender(self):
        real_run = subprocess.run
        with patch("agent3d.animate.subprocess.run", side_effect=_no_blender_wrapper(real_run)):
            with tempfile.TemporaryDirectory() as td:
                for name in ("lidar_scan", "lidar_pointnet_hag", "lidar_diorama_conflict"):
                    doc = json.loads((HERE / "examples" / f"{name}.json").read_text())
                    png = Path(td) / f"{name}.png"
                    info = render_bob_photo(doc, png, size="320x240", spp=4, frame=52, fps=24)
                    self.assertGreater(info["bytes"], 1000)

    def test_full_pipeline_with_poisoned_blender_and_ba_in_path(self):
        import os

        from agent3d.assembly import Engine, execute_scene
        from agent3d.bob_views import render_views
        from agent3d.hybrid import render_blend_photo

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            shim_dir = td_p / "poison_bin"
            shim_dir.mkdir()
            for tool in ("blender", "ba", "ba-daemon"):
                sh = shim_dir / tool
                sh.write_text("#!/bin/sh\nexit 99\n")
                sh.chmod(0o755)
            old_path = os.environ.get("PATH", "")
            os.environ["PATH"] = f"{shim_dir}:{old_path}"
            try:
                engine = Engine()
                try:
                    phys = json.loads((HERE / "examples" / "physics.json").read_text())
                    proj = td_p / "phys_proj"
                    res = execute_scene(proj, "apply", phys, 0, engine)
                    glb = proj / res["file"]
                    views = render_views(glb, td_p / "views", draft=True)
                    self.assertEqual(len(views), 4)
                    photo = render_blend_photo(glb, phys, td_p / "photo.png", size="320x240", spp=4)
                    self.assertGreater(photo["bytes"], 1000)
                finally:
                    engine.close()
            finally:
                os.environ["PATH"] = old_path


if __name__ == "__main__":
    unittest.main()
