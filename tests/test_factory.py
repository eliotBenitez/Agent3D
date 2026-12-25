import json
import math
import unittest

from agent3d import DEMOS, sha
from agent3d.glb_tools import read_accessor, read_glb
from agent3d.solid import compile_doc
from examples.factory import build


class FactoryTests(unittest.TestCase):
    def test_demo_matches_generator(self):
        root = DEMOS / "factory"
        first = json.loads((root / "assembly.json").read_text())[0]
        doc = build()
        self.assertEqual(first["spec"], doc)
        self.assertEqual(sha(root / first["file"]), first["sha256"])
        self.assertEqual(set(compile_doc(doc)), set(first["geometry"]))

    def test_production_loop(self):
        gltf, data = read_glb(DEMOS / "factory" / "assembly-001.glb")
        (clip,) = gltf["animations"]
        self.assertEqual(clip["name"], "production")
        moving = set()
        for channel in clip["channels"]:
            target = channel["target"]
            name = gltf["nodes"][target["node"]]["name"]
            sampler = clip["samplers"][channel["sampler"]]
            times = read_accessor(gltf, data, sampler["input"])
            values = read_accessor(gltf, data, sampler["output"])
            self.assertEqual((times[0], times[-1]), (0, 20), name)
            start, end = values[0], values[-1]
            # Opposite quaternion signs represent the same orientation.
            if target["path"] == "rotation" and math.dist(start, end) > 1:
                end = tuple(-v for v in end)
            self.assertLess(math.dist(start, end), 1e-4, name)
            if any(math.dist(start, v) > 0.01 for v in values):
                moving.add(name)
        self.assertTrue(
            {
                "p_loader_jaw_0",
                "p_press_die",
                "p_installer_tip",
                "p_bot_head",
                "p_bot_aerial",
                "p_bot_boot_0",
                "p_shuttle_tray",
                "p_plant_blade_0_0",
            }
            <= moving
        )

    def test_large_scene_limits(self):
        doc = {
            "objects": {f"part_{i}": {"shape": ["box", 1, 1, 1]} for i in range(1024)},
            "animation": {"frames": 480},
        }
        self.assertEqual(len(compile_doc(doc)), 1024)
        with self.assertRaisesRegex(ValueError, "frames"):
            compile_doc(dict(doc, animation={"frames": 481}))
        doc["objects"]["extra"] = {"shape": ["sphere", 1]}
        with self.assertRaisesRegex(ValueError, "solids"):
            compile_doc(doc)
