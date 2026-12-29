"""Non-rendering checks for the three synthetic LiDAR scenes."""

import io
import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

import numpy as np

from agent3d.glb_tools import read_accessor, read_glb
from agent3d.native_photo import _write_scene


@unittest.skipUnless(find_spec("embreex"), "Install Agent3D[agents] for LiDAR")
class TestLidarTrilogy(unittest.TestCase):
    def test_first_return_uses_highest_visible_surface(self):
        from examples.lidar_trilogy import box, survey

        world = {
            "moss": box((0, 0, 0), (12, 8, 1)),
            "zinc": box((3, 0, 2), (6, 8, 0.2)),
        }
        points = survey(world, 500)
        self.assertEqual(len(points["ground"]) + len(points["building"]), 500)
        for label, height in (("ground", 0.5), ("building", 2.1)):
            self.assertGreater(len(points[label]), 0)
            np.testing.assert_allclose(points[label][:, 2], height)
        self.assertTrue((points["building"][:, 0] > 0).all())
        self.assertTrue((points["ground"][:, 0] < 0).all())

    def test_trilogy_animation_and_native_packing(self):
        from examples.lidar_trilogy import SHOTS, build

        required = {
            "valley": {"rotor0", "scanner", "beam0", "swath47"},
            "conflict": {"halo", "return", "vegetation_vote", "building_vote"},
            "reconstruction": {"ground", "vegetation", "building", "water", "noise"},
        }
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            report = build(out, count=6000)
            self.assertEqual(sum(report["counts"].values()), 6025)
            self.assertGreater(report["roof_return"][2], 1.7)
            for name in SHOTS:
                with self.subTest(name=name):
                    doc = json.loads((out / f"{name}.json").read_text())
                    self.assertEqual(doc["scene"]["render"]["engine"], "agent3d_gpu")
                    path = out / f"{name}.glb"
                    gltf, data = read_glb(path)
                    self.assertEqual(len(gltf["animations"]), 1)
                    clip = gltf["animations"][0]
                    self.assertEqual(clip["name"], name)
                    animated = set()
                    for channel in clip["channels"]:
                        target = channel["target"]
                        animated.add(gltf["nodes"][target["node"]]["name"])
                        sampler = clip["samplers"][channel["sampler"]]
                        times = read_accessor(gltf, data, sampler["input"])
                        values = read_accessor(gltf, data, sampler["output"])
                        self.assertEqual(len(times), len(values))
                        self.assertTrue(np.all(np.diff(times) > 0))
                        self.assertTrue(np.isfinite(values).all())
                    self.assertTrue(required[name] <= animated)
                    packed = io.BytesIO()
                    _write_scene(packed, path, doc, None)
                    self.assertGreater(packed.tell(), 0)
