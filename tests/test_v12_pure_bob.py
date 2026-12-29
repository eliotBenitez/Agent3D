"""Tests proving Agent3D procedural LiDAR and physics pipelines run with ZERO Blender and ZERO Bob."""

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agent3d import HERE
from agent3d.assembly import Engine, execute_scene
from agent3d.hybrid import render_blend_photo, render_blend_video
from agent3d.materials import render_photo
from agent3d.views import render_views


def _no_external_engines(real_run):
    def wrapped(cmd, *args, **kwargs):
        cmd_list = cmd if isinstance(cmd, (list, tuple)) else [str(cmd)]
        for part in cmd_list:
            nm = Path(str(part)).name.lower()
            assert "blender" not in nm and not nm.startswith("bob"), (
                f"Forbidden external engine invocation detected: {cmd_list}"
            )
        return real_run(cmd, *args, **kwargs)

    return wrapped


class TestPureBobZeroBlender(unittest.TestCase):
    def test_pure_bob_photo_and_mp4_never_call_blender(self):
        real_run = subprocess.run
        doc = json.loads((HERE / "examples" / "lidar_pointnet_hag.json").read_text())
        with patch("subprocess.run", side_effect=_no_external_engines(real_run)):
            with tempfile.TemporaryDirectory() as td:
                td_p = Path(td)
                png = td_p / "hero.png"
                info = render_photo(doc, png, size="320x240", spp=4)
                self.assertGreater(info["bytes"], 1000)

                proj = td_p / "proj"
                res = execute_scene(proj, "apply", doc, 0)
                mp4 = td_p / "anim.mp4"
                vinfo = render_blend_video(
                    proj / res["file"], doc, mp4, fmt="mp4", frames=6, fps=12, size="320x240", spp=4, timeout=120
                )
                self.assertGreater(vinfo["bytes"], 1000)

    def test_all_three_lidar_examples_render_pure_bob_zero_blender(self):
        real_run = subprocess.run
        with patch("subprocess.run", side_effect=_no_external_engines(real_run)):
            with tempfile.TemporaryDirectory() as td:
                for name in ("lidar_scan", "lidar_pointnet_hag", "lidar_diorama_conflict"):
                    doc = json.loads((HERE / "examples" / f"{name}.json").read_text())
                    png = Path(td) / f"{name}.png"
                    info = render_photo(doc, png, size="320x240", spp=4)
                    self.assertGreater(info["bytes"], 1000)

    def test_full_pipeline_with_poisoned_blender_and_ba_in_path(self):
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            shim_dir = td_p / "poison_bin"
            shim_dir.mkdir()
            for tool in ("blender", "ba", "ba-daemon", "bob"):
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
