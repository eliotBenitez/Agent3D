"""Regression tests for the static and animated native scene transforms."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from agent3d.animate_native import _node_prim_mats
from agent3d.glb_tools import extract_mesh_zup, read_accessor, read_glb
from agent3d.sdk import Scene
from agent3d.views import render_views


class NativeTransformTests(unittest.TestCase):
    def test_glb_pose_matches_first_sample_and_z_up_video(self):
        doc = {
            "mode": "solid",
            "params": {},
            "animation": {"fps": 24, "frames": 24},
            "objects": {
                "arm": {
                    "shape": ["box", 0.1, 0.2, 0.3],
                    "at": [1, 0, 0],
                    "animate": {
                        "move": {"keys": [[0, [1, 2, 3]], [1, [4, 5, 6]]]},
                        "rotate": {"keys": [[0, [0, 0, 90]], [1, [0, 0, 0]]]},
                        "scale": {"keys": [[0, [2, 3, 4]], [1, [1, 1, 1]]]},
                    },
                }
            },
        }
        with tempfile.TemporaryDirectory() as td, Scene(td) as scene:
            entry = scene.apply(doc)
            model, data = read_glb(Path(td) / entry["file"])
        clip = model["animations"][0]
        self.assertEqual(len(clip["channels"]), 3)
        for channel in clip["channels"]:
            target = channel["target"]
            sampler = clip["samplers"][channel["sampler"]]
            first = read_accessor(model, data, sampler["output"])[0]
            np.testing.assert_allclose(model["nodes"][target["node"]][target["path"]], first)
        # The local offset scales by two, then rotates onto the Y axis.
        verts = np.asarray(extract_mesh_zup(model, data, 0)["verts"])
        center = (verts.min(axis=0) + verts.max(axis=0)) / 2
        np.testing.assert_allclose(center, [1, 4, 3], atol=1e-6)
        (matrix,) = _node_prim_mats(model)
        np.testing.assert_allclose(matrix[:3, 3], [1, 2, 3], atol=1e-6)
        np.testing.assert_allclose(matrix[:3, :3], [[0, -3, 0], [2, 0, 0], [0, 0, 4]], atol=1e-6)

    def test_tall_object_orthographic_camera(self):
        def capture(path, doc, out, w, h, *args, **kwargs):
            camera = doc["scene"]["camera"]
            self.assertTrue(camera["ortho"])
            self.assertGreaterEqual(camera["fov"], 10)
            Image.new("RGBA", (w, h)).save(out)

        points = [(-0.1, -0.1, 0), (0.1, 0.1, 5)]
        with tempfile.TemporaryDirectory() as td, patch(
            "agent3d.views._glb_world_points", return_value=points
        ), patch("agent3d.native_photo.render_native", side_effect=capture) as render:
            render_views("test.glb", td, draft=True)
            self.assertEqual(render.call_count, 4)
